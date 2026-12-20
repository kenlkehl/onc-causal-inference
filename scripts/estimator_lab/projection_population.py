"""New study populations for checking a residual calibration learned within a study.

All variables are unnamed. The observations, true means and assignment laws
are generated here. Only observations leave the scoring layer for inference.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv, expit

from .reader_trials import Draw, intercept

SITES = 24
FAMILIES = ("bend", "corner", "parity", "diffuse")
LAWS = ("zero", "common", "aligned", "separate", "cross", "smooth")
CONTEXT = (3072, 6144)
TEST = 1024


@dataclass(frozen=True)
class Population:
    n: int
    index: int
    family: str
    covariates: dict
    shared: np.ndarray
    prevalence: float
    rate: float
    chance: np.ndarray
    prognosis: np.ndarray
    directions: dict


def surface(family, z):
    a, b, c = z[:, :3].T
    if family == "bend":
        return np.tanh(1.3 * a + 0.65 * np.sin(2.0 * b) - 0.9 * a * b)
    if family == "corner":
        # A curved boundary with a mild slope near one side.
        return np.minimum(a - 0.4 * np.tanh(0.7 * b), b + 0.12) > 0.12
    if family == "parity":
        return np.where((np.sign(a) * np.sign(b) * np.sign(c)) > 0.0, 1.0, -1.0)
    if family == "diffuse":
        return np.tanh((z[:, 2:14] @ np.cos(1.8 * np.arange(12))) / 2.5)
    raise ValueError("unknown selection relationship")


def standardized(x, n):
    return (x - x[:n].mean(0)) / np.maximum(1.0e-6, x[:n].std(0))


def generate(i):
    # Four structures crossed with two sample sizes and three dimensions.
    if not 0 <= i < SITES:
        raise ValueError("unknown population")
    family = FAMILIES[i % len(FAMILIES)]
    n = CONTEXT[(i // 4) % 2]
    d = (48, 96, 128)[i // 8]
    rng = np.random.default_rng([199785, i])
    u = rng.normal(size=(n + TEST, 9))
    matrix = rng.normal(size=(n + TEST, d))
    rho = rng.uniform(-0.68, 0.68, d)
    x = matrix * np.sqrt(1.0 - rho**2) + u[:, np.arange(d) % 9] * rho
    x[:, 7::4] = x[:, 7::4] > rng.uniform(-1.4, 1.4, x[:, 7::4].shape[1])
    x[:, 5::4] = np.sinh(0.65 * x[:, 5::4])
    z = standardized(x, n)
    shared = surface(family, z).astype(float)
    a = standardized(shared, n)
    common = standardized(0.6 * np.sin(z[:, 19]) + z[:, 20] * np.tanh(z[:, 21]), n)
    risk = standardized(
        rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.25) * a
        + rng.uniform(0.25, 0.85) * common
        + 0.25 * z[:, 22]
        + 0.25 * np.tanh(z[:, 23] * z[:, 24] * z[:, 27]),
        n,
    )
    h = (
        rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.7) * a[:n]
        + rng.choice([-1.0, 1.0]) * 0.57 * common[:n]
        - 0.4 * z[:n, 26]
    )
    rate = rng.uniform(0.22, 0.78)
    floor = rng.uniform(0.025, 0.075)
    chance = floor + (1.0 - 2.0 * floor) * expit(h + intercept(h, rate, floor))
    # Vary the positive region for a new independent subgroup.
    k = rng.uniform(0.1, 1.05, 2)
    separate = ((z[:, 14] > k[0]) & (z[:, 16] < -k[1])).astype(float)
    hard = np.sign(z[:, 28] * z[:, 30] * z[:, 32])
    smooth = np.tanh(0.6 * z[:, 33] + 0.9 * np.cos(1.7 * z[:, 35]) * z[:, 36])
    directions = {
        "aligned": shared,
        "separate": separate,
        "cross": hard,
        "smooth": smooth,
    }
    order = rng.permutation(d)
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    views = {"table": x[:, order], "rotation": z @ rotation}
    return Population(
        n,
        i,
        family,
        views,
        a,
        float(separate[:n].mean()),
        rate,
        chance,
        risk,
        directions,
    )


def targets(pop, ot, law):
    if law not in LAWS or ot not in ("binary", "continuous", "rmst"):
        raise ValueError("unknown effect or outcome")
    n = pop.n
    rng = np.random.default_rng([35629, pop.index])
    # Share signs and magnitudes between response laws. No answer-dependent
    # rejection of hard cases, centering uses the context distribution only.
    sign = rng.choice([-1.0, 1.0])
    bias = rng.uniform(-0.07, 0.07)
    scale = rng.uniform(0.065, 0.255)
    change = np.zeros_like(pop.shared)
    if law == "common":
        change[:] = sign * scale * 0.52
    elif law != "zero":
        f = pop.directions[law]
        width = (
            1.0
            if law == "separate" or (law == "aligned" and pop.family == "corner")
            else 2.0
        )
        change = bias + sign * scale * (f - f[:n].mean()) / width
    if ot == "continuous":
        unit = float(np.exp(rng.uniform(-1.2, 1.2)))
        middle = rng.uniform(-3.0, 3.0) + rng.uniform(0.3, 1.5) * pop.prognosis
        change *= rng.uniform(2.5, 5.2)
    else:
        unit = 1.0
        middle = 0.18 + 0.64 * expit(
            rng.uniform(-2.0, 2.0) + rng.uniform(0.7, 2.2) * pop.prognosis
        )
    arms = (middle[:, None] + change[:, None] * np.array([-0.5, 0.5])) * unit
    if ot != "continuous" and (arms.min() <= 0.0 or arms.max() >= 1.0):
        raise ArithmeticError("invalid bounded means")
    return arms, unit


def followup(mu, shape, concentration, uniform, late):
    """Return restricted time: mass shape*mu at one and beta times below it."""
    survivor = mu * shape
    early = (mu - survivor) / (1.0 - survivor)
    value = betaincinv(concentration * early, concentration * (1.0 - early), uniform)
    time = np.where(late < survivor, 1.0, value)
    return np.clip(time, 0.0, 1.0)


def observe(pop, ot, law, policy):
    if policy not in ("observed", "random"):
        raise ValueError("unknown assignment")
    n = pop.n
    rng = np.random.default_rng([140611, pop.index])
    chance = pop.chance if policy == "observed" else np.full(n, pop.rate)
    a = (rng.random(n) < chance).astype(float)
    means, unit = targets(pop, ot, law)
    mu = means[np.arange(n), a.astype(int)]
    target = means[n:]
    event = horizon = None
    status = "none"
    z = pop.shared[:n]
    if ot == "continuous":
        sigma = np.exp(rng.uniform(-0.36, 0.36) * np.tanh(z))
        sigma /= np.sqrt(np.mean(sigma**2))
        error = (
            rng.standard_t(6, n) / np.sqrt(1.5)
            if rng.random() < 0.5
            else rng.normal(size=n)
        )
        y = mu + unit * error * sigma
    elif ot == "binary":
        y = (rng.random(n) < mu).astype(float)
    else:
        horizon = float(rng.choice([270, 548, 1095, 1825]))
        unit = horizon
        target = target * horizon
        # A continuous distribution of earlier events plus an administrative
        # horizon. Shapes change with prognosis. No hazard-ratio parameter.
        shape = 0.2 + 0.56 * expit(rng.uniform(-1.7, 1.7) + 0.7 * z)
        concentration = rng.uniform(4.0, 14.0) + 0.85 * np.tanh(pop.prognosis[:n])
        restricted = followup(mu, shape, concentration, rng.random(n), rng.random(n))
        if (pop.index // 4) % 2 == pop.index % 2:
            stop = rng.exponential(rng.uniform(1.1, 7.0), n)
            status = "independent"
        else:
            rate = 0.07 + 1.57 * expit(
                rng.uniform(-1.9, -0.15)
                + 0.85 * z
                + rng.choice([-1.0, 1.0]) * (2.0 * a - 1.0)
            )
            stop = rng.exponential(size=n) / rate
            status = "differential"
        y = horizon * np.minimum(stop, restricted)
        event = ((restricted < 1.0) & (restricted <= stop)).astype(float)
    return Draw(a, y, event, horizon, target, unit, {"censor": status})
