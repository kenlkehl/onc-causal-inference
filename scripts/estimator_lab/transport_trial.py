"""Evaluation mechanisms for new cohorts. No prediction or training code here.

Use corresponding clinical fields across populations only to define simulations.
All measurement choices and cut points are determined by context patients.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from oci.estimator_lab.study import ENDPOINTS

LAWS = ("zero", "constant", "step1", "surface1", "step2", "surface2", "step3", "surface3")


def fractions(x, n):
    """Context mid-distributions with ties and a fixed midpoint for missing values."""
    if x.ndim != 2 or not 10 <= n < len(x):
        raise ValueError("need a table of context and query patients")
    columns = []
    scores = []
    for j, v in enumerate(x.T):
        base = np.sort(v[:n])
        if not np.isfinite(base).all() or np.unique(base, return_counts=True)[1].max() > 0.78 * n:
            continue
        t = (np.searchsorted(base, v, side="left") + np.searchsorted(base, v, side="right")) / (
            2.0 * n
        )
        t[~np.isfinite(v)] = 0.5
        columns.append(j)
        scores.append(t)
    if len(columns) < 12:
        raise ValueError("need sufficient distinct, varying measurements")
    return np.column_stack(scores), np.array(columns)


def interpolate(z, knots, heights):
    """Multilinear interpolation on a product grid with clipped boundaries."""
    if (
        z.ndim != 2
        or not 1 <= z.shape[1] <= 3
        or knots.shape != (z.shape[1], 3)
        or heights.shape != (3,) * z.shape[1]
        or np.any(np.diff(knots, axis=1) <= 0)
    ):
        raise ValueError("expected 3 ordered knots on each of at most 3 axes")
    left = (z >= knots[:, 1]).astype(int)
    low = knots[np.arange(z.shape[1]), left]
    high = knots[np.arange(z.shape[1]), left + 1]
    weight = np.clip((z - low) / (high - low), 0.0, 1.0)
    out = np.zeros(len(z), dtype=float)
    for corner in product((0, 1), repeat=z.shape[1]):
        coef = np.where(corner, weight, 1.0 - weight).prod(axis=1)
        out += coef * heights[tuple((left + corner).T)]
    return out


def draw_term(z, n, rng, order, step, exclude=()):
    """An interaction of at most three measured features, using no query moments."""
    eligible = np.setdiff1d(np.arange(z.shape[1]), exclude)
    if not 1 <= order <= 3 or order > len(eligible):
        raise ValueError("unavailable interaction")
    for _ in range(128):
        indices = rng.choice(eligible, size=order, replace=False)
        tx = z[:, indices]
        if step:
            cut = rng.uniform(0.35, 0.65, order)
            term = np.where(tx < cut, -1.0, 1.0).prod(axis=1) * rng.choice([-1, 1])
        else:
            knots = rng.uniform((0.02, 0.32, 0.78), (0.22, 0.68, 0.98), size=(order, 3))
            heights = rng.choice([-1, 1], size=(3,) * order) * rng.uniform(
                0.35, 1, size=(3,) * order
            )
            term = interpolate(tx, knots, heights)
        if np.std(term[:n]) >= 0.28:
            return term, indices
    raise ArithmeticError("no variable term")


@dataclass(frozen=True)
class Mechanism:
    means: np.ndarray
    probability: np.ndarray
    common: np.ndarray
    labels: dict


def make(x, n, i, law):
    if law not in LAWS:
        raise ValueError("unknown mechanism")
    z, active = fractions(x, n)
    rng = np.random.default_rng([428664140, i, LAWS.index(law)])

    def draw():
        return draw_term(z, n, rng, int(rng.integers(1, 4)), rng.random() < 0.5)

    shared, common = draw()
    treatment, other = draw()
    main, prognostic = draw()
    extra, secondary = draw()
    mixed = rng.uniform(0.40, 0.85)
    prevalence = rng.uniform(0.2, 0.8)
    strength = rng.uniform(0.45, 1.0) * min(prevalence - 0.055, 0.945 - prevalence)
    propensity = prevalence + strength * (mixed * shared + (1.0 - mixed) * treatment)
    center = rng.uniform(0.22, 0.78)
    width = rng.uniform(0.60, 1.0) * min(center - 0.16, 0.84 - center)
    weight = rng.uniform(0.30, 0.77)
    sign = int(rng.choice([-1, 1]))
    balance = rng.uniform(0.25, 0.75)
    risk = center + width * (
        sign * weight * shared + (1.0 - weight) * (balance * main + (1.0 - balance) * extra)
    )
    modifiers = np.array([], dtype=int)
    if law == "zero":
        offset = amplitude = 0.0
        change = np.zeros(len(z))
    elif law == "constant":
        offset = float(rng.choice([-1, 1]) * rng.uniform(0.02, 0.19))
        amplitude = 0.0
        change = np.full(len(z), offset)
    else:
        term, modifiers = draw_term(z, n, rng, int(law[-1]), law.startswith("step"))
        offset = rng.uniform(-0.07, 0.07)
        amplitude = rng.uniform(0.05, 0.17)
        change = offset + amplitude * term
    means = risk[:, None] + change[:, None] * np.array([-0.5, 0.5])
    if not (
        means.min() >= 0.04 - 1.0e-12
        and means.max() <= 0.96 + 1.0e-12
        and propensity.min() >= 0.055 - 1.0e-12
        and propensity.max() <= 0.945 + 1.0e-12
    ):
        raise ArithmeticError("construction outside support")
    return Mechanism(
        means,
        propensity,
        shared,
        {
            "law": law,
            "order": len(modifiers),
            "offset": float(offset),
            "amplitude": float(amplitude),
            "common": active[common].tolist(),
            "treatment": active[other].tolist(),
            "prognostic": active[prognostic].tolist(),
            "additional": active[secondary].tolist(),
            "modifiers": active[modifiers].tolist(),
            "location": float(center),
            "scale": float(width),
            "sign": sign,
            "rate": float(prevalence),
            "strength": float(strength),
            "pmin": float(propensity[:n].min()),
            "pmax": float(propensity[:n].max()),
            "psmean": float(propensity[:n].mean()),
            "pssd": float(propensity[:n].std()),
            "risksd": float(risk[:n].std()),
            "effects": float(change[:n].std()),
        },
    )


@dataclass(frozen=True)
class Observation:
    a: np.ndarray
    y: np.ndarray
    event: np.ndarray | None
    horizon: float | None
    unit: float
    target: np.ndarray
    labels: dict


def survival(means, kappa, concentration, rng):
    """Return restricted event times in [0,1] with means equal to means."""
    long = means * kappa
    conditional = (means - long) / (1.0 - long)
    t = rng.beta(concentration * conditional, concentration * (1.0 - conditional))
    return np.where(rng.random(means.shape) < long, 1.25, t)


def observe(law, n, i, ot, selected):
    """Only observed treatment and response in context. Query targets for scoring."""
    code = LAWS.index(law.labels["law"])
    assignment = np.random.default_rng([821269, i, code])
    rate = assignment.uniform(0.22, 0.78)
    p = law.probability[:n] if selected else rate
    a = (assignment.random(n) < p).astype(int)
    rng = np.random.default_rng([1305901, i, code, ENDPOINTS.index(ot)])
    idx = (np.arange(n), a)
    truth = law.means
    observed = truth[idx]
    event = h = None
    censor_mode = "none"
    if ot == "binary":
        unit = 1.0
        y = (rng.random(n) < observed).astype(float)
    elif ot == "continuous":
        unit = float(np.exp(rng.uniform(-2, 4)))
        truth = rng.uniform(-80, 80) + unit * rng.uniform(2.0, 6.0) * (truth - 0.5)
        df = int(rng.integers(4, 11))
        noise = rng.standard_t(df, size=n) * np.sqrt((df - 2) / df) * (0.6 + 0.8 * observed)
        y = truth[idx] + unit * noise
    elif ot == "rmst":
        unit = h = float(rng.choice([365, 730, 1095, 1460, 1825]))
        kappa = rng.uniform(0.2, 0.8, 2)
        concentration = rng.uniform(5.0, 24.0, 2)
        t = survival(truth[:n], kappa, concentration, rng)[idx]
        rate = rng.uniform(0.25, 1.15, 2)[a]
        if (i + code) % 2:
            # Independent conditional on arm and the common pretreatment signal.
            rate = rate * (1.0 + 0.39 * law.common[:n])
            censor_mode = "arm and covariates"
        else:
            censor_mode = "arm"
        c = np.minimum(1.0, rng.exponential(size=n) / rate)
        y = h * np.minimum(t, c)
        event = t <= c
        truth = truth * h
    else:
        raise ValueError("unknown endpoint")
    return Observation(
        a,
        y,
        event,
        h,
        unit,
        truth[n:].copy(),
        {
            "ot": ot,
            "assignment": "selected" if selected else "randomized",
            "fraction": float(a.mean()),
            "censor": censor_mode,
            "horizon": h,
            "unit": unit,
        },
    )
