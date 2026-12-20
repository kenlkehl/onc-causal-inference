"""Scoring design for studies with an unknown uncommon treatment response.

No function here is available to the fitted estimator. Use the same
uniforms, prognosis, policy and people across all corresponding laws.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit

from . import reader_trials as sim

LAWS = ("zero", "common", "one", "two", "three", "parity", "smooth")
CELLS = ("one", "two", "three")
SIZES = (4096, 16384)
SOURCES = ("binary", "graded")
SITES = 12
TEST = 1024


def synthetic(index):
    rng = np.random.default_rng([761720, index])
    # Correlations of different sizes, treatment-blind rotation.
    n = SIZES[-1]
    x = rng.normal(size=(n + TEST, 78))
    z = rng.normal(size=(len(x), 10))
    rho = rng.uniform(-0.55, 0.55, x.shape[1])
    x = x * np.sqrt(1 - rho**2) + z[:, np.arange(x.shape[1]) % 10] * rho
    x[:, :40] = x[:, :40] > rng.uniform(-1.65, 1.65, 40)
    standard = (x - x[: SIZES[0]].mean(0)) / x[: SIZES[0]].std(0)
    rot = np.linalg.qr(rng.normal(size=(78, 78)))[0]
    return x, standard @ rot


def pool(u, n, source):
    counts = np.array([len(np.unique(v)) for v in u[:n].T])
    active = u[:n].std(0) > 0.10
    keep = counts == 2 if source == "binary" else counts >= 8
    ids = np.flatnonzero(active & keep)
    if len(ids) < 8 or source not in SOURCES:
        raise ValueError("not enough varied factors")
    return ids


def cell(u, ids, n, rng, order):
    # Vary both orientation and cut points. Require support for each factor
    # and a substantial change in membership if any one factor is removed.
    for _ in range(3000):
        indices = rng.choice(ids, order, replace=False)
        side = rng.choice([False, True], size=order)
        v = np.where(side, u[:, indices], 1 - u[:, indices])
        prob = rng.uniform(0.04, 0.17) ** (1 / order)
        threshold = 1 - np.clip(prob * rng.uniform(0.75, 1.25, order), 0.025, 0.84)
        parts = v > threshold
        subgroup = parts.all(axis=1)
        f = subgroup[:n].mean()
        if not 0.04 <= f <= 0.17:
            continue
        if order > 1 and (np.mean(parts[:n], axis=0) > 0.82).any():
            continue
        failures = (~parts[:n]).sum(1) == 1
        # The last bound excludes conjunctions with a redundant input.
        if np.min(np.sum((~parts[:n]) & failures[:, None], axis=0)) >= 0.025 * n:
            return subgroup, indices
    raise ArithmeticError("could not form an uncommon intersection")


@dataclass(frozen=True)
class Design:
    n: int
    seed: tuple
    levels: dict
    risk: np.ndarray
    shared: np.ndarray
    rate: float
    propensity: np.ndarray


def design(x, n, index, source, clinical):
    seed = (529160, int(clinical), index, SOURCES.index(source))
    rng = np.random.default_rng(seed)
    u = sim.ranks(x, n)
    ids = pool(u, n, source)
    groups = {}
    for j, name in enumerate(CELLS, 1):
        groups[name], idx = cell(u, ids, n, rng, j)
        if j == 2:
            common_idx = idx
    # A product of three signs can involve large groups on either side
    # and is not a single conjunction. Also include a continuous surface.
    for _ in range(300):
        j = rng.choice(ids, 3, replace=False)
        v = (u[:, j] > 0.5).sum(1) % 2
        if 0.23 < v[:n].mean() < 0.77:
            groups["parity"] = v.astype(bool)
            break
    else:
        raise ArithmeticError("no supported parity")
    multi = pool(u, n, "graded")
    for _ in range(100):
        j = rng.choice(multi, 3, replace=False)
        a, b, c = (u[:, j] - 0.5).T
        f = 0.5 + 0.5 * np.tanh(2.5 * (a + 2.7 * b * c))
        if f[:n].std() > 0.20:
            groups["smooth"] = f
            break
    else:
        raise ArithmeticError("no smooth function")
    groups["zero"] = groups["common"] = np.zeros(len(x))
    # The rare pair is also a common cause of assignment and prognosis.
    # Its membership stays the same even in the zero-effect condition.
    shared = sim.normalize(groups["two"].astype(float), n)
    p = sim.Population(u, n, rng)
    a = p.component(p.choose(exclude=common_idx))
    b = p.component(p.choose(exclude=common_idx))
    c = p.product(2)
    sign = rng.choice([-1.0, 1.0], 4)
    risk = sim.normalize(
        sign[0] * rng.uniform(0.4, 1.2) * shared + 0.7 * a + 0.4 * b + 0.35 * c, n
    )
    rate = rng.uniform(0.20, 0.80)
    h = rng.uniform(0.65, 1.6) * (
        sign[1] * 0.72 * shared + sign[2] * 0.6 * a + sign[3] * 0.35 * c
    )
    shift = sim.intercept(h[:n], rate, 0.04)
    prob = 0.04 + 0.92 * expit(shift + h[:n])
    return Design(n, seed, groups, risk, shared, rate, prob)


def conditions():
    for law, scale in product(LAWS, ("small", "large")):
        if law == "zero" and scale == "large":
            continue
        yield law, ("zero" if law == "zero" else scale)


def risks(plan, law, scale, ot):
    if (law, scale) not in conditions() or ot not in sim.ENDPOINTS:
        raise ValueError("unrecognized design")
    rng = np.random.default_rng((*plan.seed, 203, sim.ENDPOINTS.index(ot)))
    large = scale == "large"
    signed = rng.choice([-1.0, 1.0])
    step = signed * rng.uniform(*((0.25, 0.38) if large else (0.09, 0.19)))
    center = rng.uniform(-0.075, 0.075)
    level = plan.levels[law].astype(float)
    if law in ("parity", "smooth"):
        level = level * min(1.0, 0.30 / level[: plan.n].std())
    d = step * (level - level[: plan.n].mean()) + center
    if law == "zero":
        d[:] = 0.0
    elif law == "common":
        d[:] = 0.38 * step
    # A fixed corridor per design keeps the difference exactly as requested.
    # Use the large-effect bound for both strengths and for the controls.
    if ot == "continuous":
        unit = float(np.exp(rng.uniform(-1.1, 1.1)))
        middle = rng.uniform(-2, 2) + rng.uniform(0.25, 1.10) * plan.risk
        d *= 3.4
    else:
        unit = 1.0
        f = expit(rng.uniform(-1.7, 1.7) + rng.uniform(0.65, 1.9) * plan.risk)
        middle = 0.24 + 0.52 * f
    means = unit * (middle[:, None] + d[:, None] * np.array([-0.5, 0.5]))
    if ot != "continuous" and (means.min() <= 0 or means.max() >= 1):
        raise ArithmeticError("invalid risk")
    return means, unit


def observe(plan, law, scale, ot, policy):
    n = plan.n
    rng = np.random.default_rng((*plan.seed, 102))
    if policy not in sim.POLICIES:
        raise ValueError("unrecognized assignment")
    e = plan.propensity if policy == "observed" else np.full(n, plan.rate)
    arm = (rng.random(n) < e).astype(float)
    # Keep the shape and noise process fixed across the contrasts wherever
    # possible. In zero studies even the survival distributions agree.
    state = sim.Surface(
        n,
        plan.seed,
        plan.risk,
        np.zeros_like(plan.risk),
        plan.propensity,
        plan.rate,
        plan.shared,
        law,
        scale,
    )
    means, unit = risks(plan, law, scale, ot)
    y, event, horizon, target, unit, censor = sim.realized(state, arm, ot, means, unit)
    return sim.Draw(arm, y, event, horizon, target, unit, {"censor": censor}), e
