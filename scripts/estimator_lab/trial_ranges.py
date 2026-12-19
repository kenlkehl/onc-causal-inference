"""Sensitivity checks without assumptions on censoring in a randomized trial.

Each realized restricted time belongs to an observed interval. For a linear
score of the otherwise complete responses, take the smallest and largest
possible contributions separately, respecting signs. Simultaneous Hoeffding
bands then also allow for the independent randomization and outcome draws.
The predictors and assignment probabilities must be fixed independently of
these trial assignments and responses.
"""

import numpy as np


def interval(lo, hi, width, tests):
    lower = float(np.mean(lo))
    upper = float(np.mean(hi))
    radius = float(np.sqrt(0.5 * np.log(2 * tests / 0.05)) * np.linalg.norm(width) / len(lo))
    result = np.array([lower, upper, radius])
    if lower > upper or not np.isfinite(result).all():
        raise ValueError("invalid or unbounded score")
    return {"completion": [lower, upper], "simultaneous95": [lower - radius, upper + radius]}


def population(pred, lo, hi, span, ref, bins, tests):
    """lo and hi bound the complete assignment-weighted residual."""

    def score(b, w):
        x = w * lo
        y = w * hi
        return interval(b + np.minimum(x, y), b + np.maximum(x, y), np.abs(w) * span, tests)

    out = {"prediction": float(np.mean(pred)), "error": score(0.0, -1.0), "mean": score(pred, 1.0)}
    d = pred - pred.mean()
    v = float(np.mean(d * d))
    out["slope"] = score(1.0, d / v) if v > 1.0e-14 else None
    for key, weight in [
        ("gain_over_constant", d),
        ("gain_over_reference", None if ref is None else pred - ref),
    ]:
        if weight is not None:
            out[key] = score(weight * weight, 2.0 * weight)
    cut = np.unique(np.quantile(pred, np.arange(1, bins) / bins)) if bins > 1 else []
    group = np.searchsorted(cut, pred)
    out["groups"] = []
    for j in np.unique(group):
        use = group == j
        out["groups"].append(
            {
                "n": int(use.sum()),
                "predicted": float(pred[use].mean()),
                "error": interval(-hi[use], -lo[use], span[use], tests),
            }
        )
    return out


def ranges(pred, a, time, event, p, unit, ref, bins, spans):
    """Arguments have been checked by trial_check.evaluate."""
    # The mean and error checks are equivalent given fixed predictions.
    # Count one for them, one for slope, one or two gain checks, plus
    # at most the requested number of prediction groups.
    tests = 3 * (3 + int(ref is not None) + bins)
    lower = np.minimum(time, unit)
    upper = np.where(event, lower, unit)
    weights = np.column_stack([(1.0 - a) / (1.0 - p), a / p])
    lo = weights * (lower[:, None] - pred)
    hi = weights * (upper[:, None] - pred)
    out = {
        "n": len(lower),
        "counts": np.bincount(a.astype(int), minlength=2).tolist(),
        "endpoint": "rmst",
        "horizon": unit,
        "probability_range": [float(p.min()), float(p.max())],
        "incomplete": int((upper > lower).sum()),
        "mode": "unrestricted_censoring",
        "simultaneous_tests_upper_bound": tests,
    }
    for i, name in enumerate(("mu0", "mu1", "effect")):
        if i < 2:
            level = pred[:, i]
            x, y = lo[:, i], hi[:, i]
            compare = None if ref is None else ref[:, i]
        else:
            level = pred[:, 1] - pred[:, 0]
            x, y = lo[:, 1] - hi[:, 0], hi[:, 1] - lo[:, 0]
            compare = None if ref is None else ref[:, 1] - ref[:, 0]
        out[name] = population(level, x, y, spans[i], compare, bins, tests)
    return out
