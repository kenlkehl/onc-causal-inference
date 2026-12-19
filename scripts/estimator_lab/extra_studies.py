"""Evaluation-only randomized and confounded studies for new patients.

Controls the maximum number of inputs to any additive term, including on
the native treatment difference scale. Factual studies are the only input
to a model. This module must never be imported by the estimators.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .extra_histories import N, Q

LAWS = ("null", "constant", "single", "pair", "triple")


def factors(table, n):
    """Context-only scaling of varying recorded measurements."""
    active = np.isfinite(table[:n]).all(0)
    active[active] = table[:n, active].std(0) > 1.0e-5
    keys = np.flatnonzero(active)
    same = keys[keys < 70]
    local = keys[keys >= 70]
    if len(same) < 10 or len(local) < 4:
        raise ValueError("too few varying measurements")
    # Missing data are excluded by column in the context. A query can
    # have a measurement missing, in which case its centered value is 0.
    z = np.zeros_like(table, dtype=np.float64)
    u = table[:, active]
    z[:, active] = np.nan_to_num((u - u[:n].mean(0)) / u[:n].std(0)).clip(-4, 4)
    return z, same, local


def contrast_part(v, n, rng):
    """A bounded component, indexed by a single recorded variable."""
    # A threshold is chosen between distinct observed context values.
    x, counts = np.unique(v[:n], return_counts=True)
    if len(x) < 2:
        raise ValueError("constant component")
    j = np.argmin(abs(np.cumsum(counts)[:-1] / n - rng.uniform(0.3, 0.7)))
    threshold = 0.5 * (x[j] + x[j + 1])
    if rng.random() < 0.5:
        ans = np.where(v > threshold, 1.0, -1.0)
    else:
        scale = max(0.08, np.quantile(np.abs(v[:n] - threshold), 0.6))
        ans = np.tanh(1.6 * (v - threshold) / scale)
    return rng.choice([-1.0, 1.0]) * ans


def mechanism(table, cohort, law, n):
    """Two bounded conditional means with a known absolute contrast."""
    z, same, local = factors(table, n)
    idx = LAWS.index(law)
    rng = np.random.default_rng([180355, cohort, idx])
    a, b, c, d, e, f, g, h, i, j = rng.choice(same, 10, replace=False)
    s, t, u, v = rng.choice(local, 4, replace=False)
    x = np.tanh(z)
    w = rng.dirichlet([1.0, 1.0, 1.0, 1.0])
    risk = (
        w[0] * np.sin(x[:, a] + 1.5 * x[:, s])
        - w[1] * x[:, b]
        + w[2] * np.tanh(x[:, c] + x[:, t] - x[:, d])
        + w[3] * x[:, e] * x[:, f]
    )
    # Three-way selection is permitted. Some confounding can arise
    # solely from terms with no strong univariate coefficient.
    score = (
        0.78 * x[:, a]
        - 0.64 * x[:, b]
        + 0.57 * x[:, g]
        + 0.82 * x[:, s]
        + 0.75 * x[:, c] * x[:, t]
        - 0.5 * x[:, e] * x[:, f] * x[:, h]
    )
    p = 0.055 + 0.89 * expit(rng.uniform(-0.9, 0.9) + rng.uniform(0.55, 1.65) * score)
    center = rng.uniform(0.235, 0.77)
    margin = min(center - 0.09, 0.93 - center)
    weight = rng.uniform(0.31, 0.62)
    baseline = center + weight * margin * risk
    # The two arms are symmetric about baseline on the outcome scale.
    # This avoids manufacturing heterogeneity from a changing baseline.
    width = 2.0 * (1 - weight) * margin
    if idx == 0:
        delta = np.zeros(len(z))
    elif idx == 1:
        delta = np.full(len(z), rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.85) * width)
    else:
        main = u if cohort % 2 == 0 else i
        second = j if cohort % 2 == 0 else u
        third = v if cohort % 4 < 2 else b
        var = np.ones(len(z))
        for col in [main, second, third][: idx - 1]:
            var *= contrast_part(z[:, col], n, rng)
        magnitude = np.exp(rng.uniform(np.log(0.125), np.log(0.90)))
        offset = rng.uniform(-min(0.32, 1.0 - magnitude), min(0.32, 1.0 - magnitude))
        delta = width * (offset + magnitude * var)
    mean = baseline[:, None] + delta[:, None] * np.array([-0.5, 0.5])
    if mean.min() < 0.09 - 1.0e-10 or mean.max() > 0.93 + 1.0e-10:
        raise ArithmeticError("mean outside restricted support")
    return mean, p


@dataclass(frozen=True)
class Observation:
    truth: np.ndarray
    y: np.ndarray
    unit: float
    event: np.ndarray | None = None
    horizon: float | None = None


def observe(mean, a, ot, rng):
    n = len(a)
    m = mean[np.arange(n), a.astype(int)]
    if ot == "binary":
        return Observation(mean, (rng.random(n) < m).astype(float), 1.0)
    if ot == "continuous":
        unit = float(np.exp(rng.uniform(-0.7, 1.5)))
        truth = rng.uniform(-6.0, 24.0) + unit * 6.0 * (mean - 0.5)
        noise = rng.standard_t(5, size=n) * np.sqrt(0.6) * (0.6 + 0.7 * m)
        y = truth[np.arange(n), a.astype(int)] + unit * noise
        return Observation(truth, y, unit)
    if ot != "rmst":
        raise ValueError("unknown outcome")
    horizon = float(rng.choice([365, 1095, 1825]))
    # E[min(T/h,1)|early] = .08. Late survival to the horizon is
    # 70% and the event time otherwise has mean .8h, giving .94.
    # Shapes can differ by treatment for the same conditional mean.
    k = rng.uniform(6, 18, size=2)
    early = rng.beta(0.08 * k, 0.92 * k, size=(n, 2))
    late = rng.beta(0.80 * k, 0.20 * k, size=(n, 2))
    late[rng.random((n, 2)) < 0.7] = 1.25
    select = np.arange(n), a.astype(int)
    t = np.where(rng.random(n) < (m - 0.08) / 0.86, late[select], early[select])
    # Censoring is independent of potential event times given arm.
    rate = rng.uniform(0.15, 1.20, size=2)
    censor = np.minimum(1.0, rng.exponential(size=n) / rate[a.astype(int)])
    return Observation(
        mean * horizon, horizon * np.minimum(t, censor), horizon, t <= censor, horizon
    )


def cases(i, table, representations, *, n=N, q=Q):
    if (
        table.ndim != 2
        or len(table) != n + q
        or n < 100
        or q < 2
        or any(v.ndim != 2 or len(v) != n + q for v in representations.values())
    ):
        raise ValueError("unexpected patient counts")
    for j, law in enumerate(LAWS):
        mean, ps = mechanism(table, i, law, n)
        rng = np.random.default_rng([303228, i, j])
        uniforms = rng.random(n)
        for confounded, p in [(False, rng.uniform(0.25, 0.75)), (True, ps[:n])]:
            a = (uniforms < p).astype(int)
            for h, ot in enumerate(ENDPOINTS):
                obs = observe(mean, a, ot, np.random.default_rng([80319, i, j, h]))
                for tag, x in representations.items():
                    study = Study(x[:n], a, obs.y, x[n:], ot, obs.event, obs.horizon)
                    meta = {
                        "index": i,
                        "method": tag,
                        "law": law,
                        "ot": ot,
                        "confounded": int(confounded),
                    }
                    yield Example(study, obs.truth[n:].copy(), obs.unit, meta)
