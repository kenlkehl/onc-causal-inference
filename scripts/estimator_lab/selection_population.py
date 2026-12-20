"""Independent simulations for confounding by incompletely separated interactions.

Only an observed Study goes to the estimator. Latent features define the new
study questions, survival distributions and scores in this module alone.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import betaincinv, expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example

KINDS = ("smooth", "mixed", "distorted")
BLOCKS = tuple(product(KINDS, range(4)))
SIZES = (5000, 20000)
P = 500
QUERY = 768
LAWS = ("pair", "triple", "two_weak", "single", "separate", "mixture", "modifier")
POLICIES = ("randomized", "selected")


@dataclass(frozen=True)
class Population:
    block: int
    limit: int
    features: np.ndarray
    leading: np.ndarray
    other: np.ndarray


def patients(block, *, n=SIZES[-1], p=P, q=QUERY):
    if block not in range(len(BLOCKS)) or n < 64 or p < 40 or q < 1:
        raise ValueError("invalid population")
    rng = np.random.default_rng([913456, block])
    family, rep = BLOCKS[block]
    k = (12, 17, 24, 20)[rep]
    x = rng.normal(size=(n + q, p))
    leading = x[:, :k].copy()
    if family == "mixed":
        # Low-entropy and continuous traits in the same patient.
        count = k // 2
        b = rng.uniform(-0.7, 0.7, size=count)
        x0 = leading[:, :count]
        flag = x0 > b
        z = (flag.astype(float) - flag[:n].mean(0)) / np.maximum(0.1, flag[:n].std(0))
        leading[:, :count] = 0.9 * z + 0.15 * x0
        # A different kurtosis in the other block.
        x[:, k:] = rng.standard_t(8, size=(n + q, p - k)) * np.sqrt(6.0 / 8.0)
    elif family == "distorted":
        first = leading.copy()
        leading[:, 1:] = 0.90 * first[:, 1:] + np.sqrt(1 - 0.90**2) * first[:, :-1]
        x[:, k : k + 8] = 0.94 * x[:, k : k + 8] + np.sqrt(1.0 - 0.94**2) * first[:, :8]
    other = x[:, k : k + 8].copy()
    rotated = leading @ np.linalg.qr(rng.normal(size=(k, k)))[0]
    x[:, :k] = rotated * rng.uniform(1.95, 4.0, size=k)
    z = x @ np.linalg.qr(rng.normal(size=(p, p)))[0]
    if family == "distorted":
        z = 2.35 * np.tanh(z / 2.35) + rng.normal(0.0, 0.08, size=z.shape)
    return Population(block, n, np.ascontiguousarray(z), leading, other)


@dataclass(frozen=True)
class Effect:
    mechanism: str
    mu: np.ndarray
    propensity: np.ndarray
    randomized: np.ndarray
    observed: np.ndarray
    shape: np.ndarray
    strength: float


def location(score, rate):
    lo, hi = -20.0, 20.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if (0.055 + 0.89 * expit(score + mid)).mean() > rate:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def surface(data, law):
    if law not in LAWS:
        raise ValueError("unknown selection question")
    i = LAWS.index(law)
    rng = np.random.default_rng([822413, data.block, i])
    n = data.limit
    h = data.leading[:, rng.choice(data.leading.shape[1], 9, replace=False)]
    w = data.other[:, rng.permutation(data.other.shape[1])]

    def shape(a):
        # Random direction, location and sharpness. The simulator alone
        # chooses between continuous and step effects.
        cut = rng.uniform(-0.45, 0.45)
        shifted = a - cut
        if rng.random() < 0.30:
            t = np.sign(shifted)
        else:
            t = np.tanh(shifted * rng.uniform(0.7, 2.7))
        return t * rng.choice([-1.0, 1.0])

    u, v, f, j, b, d, c, e, g = [shape(x) for x in h.T]
    z, a, l, m, other = [shape(x) for x in w[:, :5].T]
    common = u * z
    if law == "triple":
        common = u * v * z
    elif law == "two_weak":
        common = z * a
    elif law == "single":
        common = z
    elif law == "mixture":
        common = 0.75 * u * z + 0.6 * v * a + 0.35 * l
    prognosis = common if law != "separate" else v * a
    risk = (
        prognosis
        + rng.uniform(0.15, 0.55) * f
        + rng.uniform(0.15, 0.55) * e * g
        + 0.16 * m
    )
    sign = rng.choice([-1.0, 1.0])
    # Each population type includes milder and stronger selection. Both
    # positivity and balance are properties of the design here.
    strength = (
        rng.uniform(0.75, 1.35) if (i + data.block) % 2 == 0 else rng.uniform(1.6, 2.55)
    )
    tilt = (
        sign * strength * common + 0.55 * j + 0.29 * e * g + rng.uniform(-0.3, 0.3) * z
    )[:n]
    rate = (0.22, 0.37, 0.58, 0.76)[(i + data.block) % 4]
    pi = 0.055 + 0.89 * expit(tilt + location(tilt, rate))
    draw = rng.random(n)
    base = rng.uniform(-1.7, 1.7) + rng.uniform(0.7, 1.7) * risk
    if law == "mixture":
        treatment = rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 1.15)
        means = np.column_stack([expit(base), expit(base + treatment)])
    else:
        constant = amplitude = 0.0
        effect = 0.0
        if law in ("single", "modifier"):
            constant = rng.choice([-1.0, 1.0]) * rng.uniform(0.01, 0.12)
        if law == "modifier":
            amplitude = rng.choice([-1.0, 1.0]) * rng.uniform(0.07, 0.26)
            effect = 0.60 * common + 0.40 * b * d * other
        bound = 0.5 * (abs(constant) + abs(amplitude)) + 0.012
        middle = bound + (1.0 - 2.0 * bound) * expit(base)
        tau = constant + amplitude * effect
        means = np.column_stack([middle - 0.5 * tau, middle + 0.5 * tau])
    if not np.all((means > 0.0) & (means < 1.0)):
        raise ValueError("risk outside support")
    return Effect(
        law,
        means,
        pi,
        (draw < pi.mean()).astype(float),
        (draw < pi).astype(float),
        c,
        strength,
    )


def study(data, truth, policy, ot, n):
    if not 64 <= n <= data.limit or ot not in ENDPOINTS or policy not in POLICIES:
        raise ValueError("unknown study")
    law = truth.mechanism
    rng = np.random.default_rng(
        [160840, data.block, LAWS.index(law), ENDPOINTS.index(ot)]
    )
    selected = truth.observed if policy == "selected" else truth.randomized
    total = data.limit
    p = truth.mu[np.arange(total), selected.astype(int)]
    surface = truth.mu
    unit = 1.0
    horizon = event = None
    if ot == "binary":
        response = (rng.random(total) < p).astype(float)
    elif ot == "continuous":
        unit = rng.uniform(0.4, 6.0)
        intercept = rng.uniform(-6.0, 8.0)
        coefficient = rng.uniform(3.0, 6.0)
        shock = (
            rng.standard_t(7, total) * np.sqrt(5.0 / 7.0)
            if rng.random() < 0.5
            else rng.normal(size=total)
        )
        residual = shock * np.sqrt(1.0 + 0.55 * truth.shape[:total])
        surface = unit * (intercept + coefficient * (surface - 0.5))
        response = unit * (intercept + coefficient * (p - 0.5) + residual)
    else:
        horizon = unit = float(rng.choice([180, 365, 730, 1825]))
        # Event times before the horizon have a beta distribution with a
        # common mean and a patient- and arm-dependent concentration.
        early = rng.uniform(0.12, 0.5)
        concentration = np.exp(
            1.9 + 0.52 * truth.shape[:total] + rng.uniform(-0.5, 0.5) * selected
        )
        event_time = betaincinv(
            early * concentration, (1 - early) * concentration, rng.random(total)
        )
        time = np.where(rng.random(total) < p, 1.2, event_time)
        chance = rng.uniform(0.10, 0.48, 2)[selected.astype(int)]
        stop = np.where(rng.random(total) < chance, rng.uniform(0.04, 0.98, total), 1.0)
        response = unit * np.minimum(stop, time)
        event = (time[:n] <= stop[:n]).astype(float)
        surface = unit * (early + (1.0 - early) * surface)
    # The response simulator's random draws have a fixed maximum length,
    # so the small study reuses the exact same observations.
    s = Study(
        data.features[:n],
        selected[:n],
        response[:n],
        data.features[total:],
        ot,
        event,
        horizon,
        data.features.shape[1],
    )
    target = surface[total:]
    effect = np.diff(target, axis=1)[:, 0] / unit
    e = truth.propensity[:n]
    bias = (
        np.average(surface[:n, 1], weights=e)
        - np.average(surface[:n, 0], weights=1.0 - e)
        - np.diff(surface[:n].mean(0))[0]
    ) / unit
    kind, trial = BLOCKS[data.block]
    details = {
        "ot": ot,
        "block": data.block,
        "kind": kind,
        "trial": trial,
        "policy": policy,
        "law": law,
        "n": n,
        "bias_expected": float(bias),
        "selection_strength": float(truth.strength),
        "selected_mean": float(e.mean()),
        "selected_sd": float(e.std()),
        "effect_sd": float(effect.std()),
        "effect_mean": float(effect.mean()),
        "horizon": float(horizon or 0.0),
    }
    return Example(s, target, unit, details)
