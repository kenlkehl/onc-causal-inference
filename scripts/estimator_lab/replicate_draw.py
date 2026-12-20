"""Independent factual draws and paired, study-level error moments.

These operations belong to the synthetic evaluator. None of the response
parameters, oracle measurements or error moments are inputs to prediction.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from . import reader_trials as sim

SEED = 259904


def outcomes(s, endpoint, means, unit, arm, *, fresh):
    """Keep all distributional parameters fixed, including censoring rates.

    Replay the original random stream exactly to recover study-level
    parameters. The second draw takes only the patient-level random
    variates from the new, independent stream.
    """
    n = s.n
    ix = sim.ENDPOINTS.index(endpoint)
    setup = np.random.default_rng((*s.seed, 4810, ix))
    noise = np.random.default_rng((*s.seed, SEED, 2, ix)) if fresh else setup
    idx = np.arange(n), arm.astype(int)
    level = means[idx]
    if endpoint == "binary":
        return (noise.random(n) < level).astype(float), None, None
    if endpoint == "continuous":
        h = np.exp(setup.uniform(-0.32, 0.32) * s.common[:n])
        h /= np.sqrt(np.mean(h**2))
        eps = (
            noise.standard_t(5, size=n) * np.sqrt(3.0 / 5.0)
            if setup.random() < 0.5
            else noise.normal(size=n)
        )
        return level + unit * eps * h, None, None
    horizon = float(setup.choice([180, 365, 730, 1825]))
    early, late, cut = sim.survival(s, means, setup)
    # Advance the original stream past all the event variates before
    # deriving the loss parameters for this same simulated trial.
    first = setup.exponential(size=n)
    u = noise.exponential(size=n) if fresh else first
    t = (
        np.minimum(u / early[idx], cut)
        + np.maximum(0.0, u - cut * early[idx]) / late[idx]
    )
    if (s.seed[-1] + 2 * s.seed[1] + s.seed[2]) % 4 in (0, 3):
        rate = np.full(n, setup.uniform(0.04, 0.33))
    else:
        direction = setup.choice([-1.0, 1.0])
        rate = 0.08 + 1.75 * expit(
            setup.uniform(-1.8, -0.2)
            + direction * (2.0 * arm - 1.0)
            + setup.uniform(-1.4, 1.4) * s.common[:n]
        )
    stop = noise.exponential(size=n) / rate
    return (
        horizon * np.minimum(np.minimum(t, 1.0), stop),
        ((t <= stop) & (t <= 1.0)).astype(float),
        horizon,
    )


def paired(s, endpoint, policy):
    """Reproduce the primary records before drawing a second realization."""
    base = sim.observe(s, endpoint, policy)
    means, unit = sim.scaled_means(s, endpoint)
    y, d, h = outcomes(s, endpoint, means, unit, base.treatment, fresh=False)
    if (
        not np.array_equal(y, base.response)
        or not np.array_equal(d, base.event)
        or h != base.horizon
    ):
        raise ValueError("cannot reproduce the initial observation law")
    prob = s.policy if policy == "observed" else np.full(s.n, s.rate)
    arm = (np.random.default_rng((*s.seed, SEED, 1)).random(s.n) < prob).astype(float)
    y2, d2, h2 = outcomes(s, endpoint, means, unit, arm, fresh=True)
    if h2 != h:
        raise ValueError("changed restricted survival horizon")
    summary = {
        **base.description,
        "treated": float(arm.mean()),
        "incomplete": float(((d2 == 0) & (y2 < h2)).mean()) if h2 is not None else 0.0,
    }
    return base, replace(
        base, treatment=arm, response=y2, event=d2, description=summary
    )


def two(first, second, true, unit):
    """Decompose each study's mean and variation before any pooling."""
    if (
        first.shape != second.shape
        or first.shape != true.shape
        or first.ndim != 2
        or first.shape[1] != 2
        or len(first) < 2
        or not unit > 0
        or not np.isfinite(unit)
        or not all(np.isfinite(x).all() for x in (first, second, true))
    ):
        raise ValueError("expected two forecasts and a common target")

    def unpack(z):
        c, t = np.asarray(z, dtype=np.float64).T / unit
        return (c, t, t - c)

    result = {}
    for channel, a, b, t in zip(
        ("c", "t", "d"), unpack(first), unpack(second), unpack(true), strict=True
    ):
        x, y = a - t, b - t
        mean = np.array([x.mean(), y.mean()])
        area = float(mean @ mean / 2.0)
        spread = 0.5 * (x.var() + y.var())
        repeat = float((mean[0] - mean[1]) ** 2 / 2.0)
        unstable = float(0.5 * (x - y).var())
        fixed = float(np.mean((x - x.mean()) * (y - y.mean())))
        systematic = float(mean[0] * mean[1])
        average = 0.5 * (a + b)
        products = {
            "mse": float(area + spread),
            "noise": repeat + unstable,
            "persistent": systematic + fixed,
            "mean_mse": area,
            "mean_noise": repeat,
            "mean_persistent": systematic,
            "within_mse": float(spread),
            "within_noise": unstable,
            "within_persistent": fixed,
            "bias": float(mean.mean()),
            "variation": float(t.var()),
            "forecast": float(0.5 * (a.var() + b.var())),
            "shared": float(((a - a.mean()) * (b - b.mean())).mean()),
            "alignment": float(((t - t.mean()) * (average - average.mean())).mean()),
        }
        result[channel] = products
        check(products)
    return result


def check(row):
    if not all(np.isfinite(v) for v in row.values()):
        raise ValueError("nonfinite moment")
    for k in ("", "mean_", "within_"):
        if not np.isclose(
            row[k + "mse"],
            row[k + "noise"] + row[k + "persistent"],
            rtol=1.0e-8,
            atol=1.0e-10,
        ):
            raise ValueError("wrong replication decomposition")
    if not np.isclose(
        row["forecast"], row["shared"] + row["within_noise"], rtol=1.0e-8, atol=1.0e-10
    ) or not np.isclose(
        row["within_persistent"],
        row["shared"] + row["variation"] - 2.0 * row["alignment"],
        rtol=1.0e-8,
        atol=1.0e-10,
    ):
        raise ValueError("inconsistent covariance")


def summary(records, ot):
    if ot not in sim.ENDPOINTS or not len(records):
        raise ValueError("need one endpoint")
    unit = 1.0 if ot == "continuous" else 100.0
    s = records.mean(numeric_only=True)

    def ratio(n, d):
        return n / d if d > 1.0e-10 else np.nan

    result = {
        "cases": len(records),
        "truth": unit * np.sqrt(s.variation),
        "pred": unit * np.sqrt(s.forecast),
        "bias": unit * s.bias,
        "gain": 100.0 * (1.0 - ratio(s.within_mse, s.variation)),
        "gain_repeat": 100.0 * (1.0 - ratio(s.within_persistent, s.variation)),
        "fractional_response": ratio(s.alignment, s.variation),
        "slope": ratio(s.alignment, s.forecast),
        "reliability": ratio(s.shared, s.forecast),
    }
    for part in ("", "mean_", "within_"):
        total = s[part + "mse"]
        v = s[part + "noise"]
        result.update(
            {
                part + "error": unit * np.sqrt(total),
                part + "variable": unit * np.sqrt(v),
                part + "fraction": ratio(v, total),
                part + "systematic_mse": unit**2 * s[part + "persistent"],
            }
        )
    return result
