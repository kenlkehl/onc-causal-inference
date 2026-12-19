"""Development-only nested studies on precomputed representations.

Use the same patients, treatments, responses and held patients at the
two sample sizes. All effects have a fixed maximum interaction order on
the native outcome scale. No target statistics enter an estimator.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example


@dataclass
class Design:
    common: np.ndarray
    modifiers: np.ndarray
    exposure: np.ndarray
    propensity: np.ndarray
    risk: np.ndarray
    offset: float
    strength: float
    trial_rate: float


def design(table, n, index):
    """Sample without regard to how visible each factor is in the notes."""
    if table.ndim != 2 or not 100 <= n < len(table) or index < 0:
        raise ValueError("invalid design")
    rng = np.random.default_rng([431072, index])
    candidates = []
    for col in range(table.shape[1]):
        x = table[:n, col]
        if np.isfinite(x).all():
            values, counts = np.unique(x, return_counts=True)
            if len(values) > 1 and counts.max() <= 0.83 * n:
                candidates.append(col)
    if len(candidates) < 11:
        raise ValueError("too few common baseline variables")
    keys = rng.choice(candidates, 11, replace=False)
    u = table[:, keys]
    raw = np.nan_to_num((u - u[:n].mean(0)) / u[:n].std(0)).clip(-5, 5)
    x = np.tanh(raw)
    # Provide terms of matched size for comparisons, without making every
    # treatment mechanism a product of fair binary inputs.
    measures = []
    for v in raw[:, :3].T:
        val, count = np.unique(v[:n], return_counts=True)
        t = np.argmin(np.abs(np.cumsum(count)[:-1] / n - rng.uniform(0.35, 0.65)))
        threshold = 0.5 * (val[t] + val[t + 1])
        k = rng.uniform(0.65, 2.0)
        z = (
            np.where(v > threshold, 1.0, -1.0)
            if rng.random() < 0.42
            else np.tanh(k * (v - threshold))
        )
        measures.append(rng.choice([-1.0, 1.0]) * z)
    var = np.column_stack(measures)
    # Require a heterogeneous outcome for each of the three product orders.
    # The design is rejected before any model predictions are available.
    if np.min(np.cumprod(var[:n], axis=1).std(0)) < 0.08:
        raise ValueError("degenerate effect, review fixed replication")
    mix = rng.dirichlet([1.8, 1.4, 1.0, 0.8])
    h = (
        mix[0] * x[:, 3]
        + mix[1] * x[:, 4]
        + mix[2] * x[:, 5] * x[:, 6]
        + mix[3] * np.sin(x[:, 7] - x[:, 8] + x[:, 4])
    )
    r = rng.uniform(0.275, 0.725) + rng.uniform(0.095, 0.158) * h
    propensity = 0.045 + 0.91 * expit(
        rng.uniform(-1.0, 1.0)
        + rng.uniform(0.9, 1.85)
        * (
            x[:, 3]
            + 0.75 * x[:, 4]
            + 0.6 * x[:, 9]
            + x[:, 5] * x[:, 6]
            - 0.62 * x[:, 7] * x[:, 8] * x[:, 10]
        )
    )
    strength = rng.uniform(0.039, 0.074) if index % 2 == 0 else rng.uniform(0.11, 0.168)
    return Design(
        keys,
        var,
        rng.random(len(table)),
        propensity,
        r,
        rng.uniform(-0.048, 0.048),
        strength,
        rng.uniform(0.23, 0.77),
    )


def targets(d, degree):
    if degree not in (-1, 0, 1, 2, 3):
        raise ValueError("invalid interaction")
    v = np.zeros(len(d.risk))
    if degree == 0:
        v.fill(0.04 if d.offset >= 0 else -0.04)
        v += d.offset
    elif degree > 0:
        v = d.offset + d.strength * d.modifiers[:, :degree].prod(1)
    m = d.risk[:, None] + v[:, None] * np.array([-0.5, 0.5])
    if m.min() <= 0 or m.max() >= 1:
        raise ValueError("invalid arm means")
    return m


def response(mean, a, endpoint, rng):
    n = len(a)
    m = mean[np.arange(n), a.astype(int)]
    if endpoint == "binary":
        return mean, (rng.random(n) < m).astype(float), None, None, 1.0
    if endpoint == "continuous":
        scale = np.exp(rng.uniform(-1.0, 1.6))
        target = rng.uniform(-4.0, 22.0) + scale * (mean - 0.5) * rng.uniform(3.2, 6.0)
        noise = (0.55 + 0.8 * m) * rng.standard_t(5, size=n) * np.sqrt(0.6)
        return target, target[np.arange(n), a.astype(int)] + scale * noise, None, None, scale
    if endpoint != "rmst":
        raise ValueError("invalid outcome")
    horizon = float(rng.choice([180, 365, 1095, 1825, 3650]))
    # A fraction m^2 survive beyond the horizon. Otherwise, time to
    # a failure has mean m/(1+m) in horizon units. The RMST is m.
    k = rng.uniform(5.0, 20.0, 2)[a.astype(int)]
    t = np.where(rng.random(n) < m * m, 1.5, rng.beta(k * m, k))
    rate = rng.uniform(0.06, 1.0, 2)[a.astype(int)]
    c = np.minimum(1.0, rng.exponential(size=n) / rate)
    return horizon * mean, horizon * np.minimum(t, c), t <= c, horizon, horizon


def cases(i, table, features, small, large):
    if not 100 <= small < large < len(table) or any(
        x.ndim != 2 or len(x) != len(table) for x in features.values()
    ):
        raise ValueError("misaligned representations")
    d = design(table, large, i)
    for j in (-1, 0, 1, 2, 3):
        mean = targets(d, j)
        for observational, prop in enumerate([d.trial_rate, d.propensity]):
            a = (d.exposure < prop).astype(float)[:large]
            for k, ot in enumerate(ENDPOINTS):
                rng = np.random.default_rng([3218569, i, j + 1, k])
                truth, y, event, horizon, unit = response(mean, a, ot, rng)
                for n in (small, large):
                    for view, raw in features.items():
                        x = raw[:n]
                        query = raw[large:]
                        s = Study(
                            x,
                            a[:n],
                            y[:n],
                            query,
                            ot,
                            None if event is None else event[:n],
                            horizon,
                        )
                        labels = {
                            "i": i,
                            "degree": j,
                            "obs": observational,
                            "ot": ot,
                            "size": n,
                            "reader": view,
                            "scale": ("lower" if i % 2 == 0 else "upper"),
                        }
                        yield Example(s, truth[large:].copy(), unit, labels)
