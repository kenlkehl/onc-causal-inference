"""Post-prediction scoring on synthetic patient outcomes.

This is evaluation code. Nothing defined here participates in fitting, model
selection, or predictions. Scores supply no examples to any estimator.
"""

import numpy as np

FRACTIONS = (0.2, 0.5)


def centered(x):
    """Remove numerical noise on a constant surface."""
    y = x - x.mean()
    return np.zeros_like(x) if np.ptp(x) <= 1.0e-12 * max(1.0, np.max(np.abs(x))) else y


def lift(score, truth):
    """Score a ranking, including fractional allocations inside ties.

    All calculations are per person. The signed sum over unordered pairs
    divided by n**2 is twice the area under the allocation gain curve.
    """
    n = len(score)
    _, rev, size = np.unique(score, return_inverse=True, return_counts=True)
    end = np.cumsum(size)
    rank = end[rev] - 0.5 * (1 + size[rev])  # zero-based midrank
    y = centered(truth)
    pair = float((2 * rank - (n - 1)) @ y) / (n * n)
    high = n - end[rev]
    low = (end - size)[rev]
    gains = []
    for q in FRACTIONS:
        best = np.clip((n * q - high) / size[rev], 0.0, 1.0)
        worst = np.clip((n * q - low) / size[rev], 0.0, 1.0)
        # Symmetric gain over both possible signs of the endpoint.
        gains.append(float((best - worst) @ y / (2 * n)))
    return np.array([pair, *gains])


def monotone_energy(score, y):
    """Per-study ceiling for any calibration preserving predicted order.

    Ties cannot be broken. This calculation is allowed access to the truth
    solely for computing the oracle bound. Never return fitted values.
    """
    from scipy.optimize import isotonic_regression

    if not np.ptp(y) or not np.ptp(score):
        return 0.0
    _, group, size = np.unique(score, return_inverse=True, return_counts=True)
    means = np.bincount(group, weights=y) / size
    levels = isotonic_regression(means, weights=size.astype(float)).x
    return float((levels * levels) @ size) / len(y)


def allocation(score):
    return (1.0 + np.sign(score)) * 0.5


def measure(pred, true, *, effect=False):
    """Numbers in any fixed unit for a single target in one study."""
    x, y = (np.asarray(z, dtype=float) for z in (pred, true))
    if not (
        x.shape == y.shape
        and x.ndim == 1
        and len(x) > 1
        and np.isfinite(x).all()
        and np.isfinite(y).all()
    ):
        raise ValueError("expected paired numeric predictions and conditional means")
    a, b = centered(x), centered(y)
    vx, vy = float(np.mean(a * a)), float(np.mean(b * b))
    c = float(np.mean(a * b))
    m = float((x.mean() - y.mean()) ** 2)
    answer = {
        "err": float(np.mean((x - y) ** 2)),
        "monotone": monotone_energy(a, b),
        "level": m,
        "pred_var": vx,
        "real_var": vy,
        "cross": c,
        "adapt": max(0.0, c) ** 2 / vx if vx else 0.0,
    }
    result = lift(a, b)
    upper = lift(b, b)
    for k, p, t in zip(("pairs", "fifth", "half"), result, upper, strict=True):
        if abs(p) > t + 1e-10 * max(1.0, t):
            raise ArithmeticError("ranking gain exceeded the perfect ranking")
        answer[k] = float(p)
        answer[k + "_potential"] = float(max(t, 0.0))
    if effect:
        perfect = np.maximum(y, 0.0).mean()
        uniform = max(y.mean(), 0.0)
        achieved = (allocation(x) * y).mean()
        fixed = allocation(x.mean()) * y.mean()
        answer.update(
            {
                "opportunity": float(max(0.0, perfect - uniform)),
                "loss": float(max(0.0, perfect - achieved)),
                "uniform_loss": float(max(0.0, uniform - fixed)),
                "switch": float((y.min() < -1.0e-12) and (y.max() > 1.0e-12)),
            }
        )
    return answer


def ratio(num, den, *, root=False):
    if den <= 0:
        return np.nan
    return num / (np.sqrt(den) if root else den)


def summary(row):
    """Aggregate moments *before* computing all ratios and root errors."""
    v, p, c, l = (float(row[k]) for k in ("real_var", "pred_var", "cross", "level"))
    mse = float(row["err"])
    if not np.isclose(mse, l + v + p - 2 * c, rtol=1.0e-8, atol=1.0e-10):
        raise ArithmeticError("inconsistent errors")
    shared = max(c, 0.0) ** 2 / p if p > 0 else 0.0
    best = float(row["adapt"])
    ordered = float(row["monotone"])
    if shared > best + 1.0e-9 or best > ordered + 1.0e-9 or ordered > v + 1.0e-9:
        raise ArithmeticError("inconsistent linear correction")
    result = {
        "error": np.sqrt(mse),
        "change_error": np.sqrt(max(0.0, mse - l)),
        "average_error": np.sqrt(l),
        "sd": np.sqrt(v),
        "pred_sd": np.sqrt(p),
        "gain": 100 * ratio(2 * c - p, v),
        "slope": ratio(c, p),
        "correlation": ratio(c, p * v, root=True),
        "best_shared": 100 * ratio(shared, v),
        "best_separate": 100 * ratio(best, v),
        "best_monotone": 100 * ratio(ordered, v),
        "error_monotone": np.sqrt(max(0.0, l + v - ordered)),
        "error_shared": np.sqrt(max(0.0, l + v - shared)),
        "error_separate": np.sqrt(max(0.0, l + v - best)),
    }
    for k in ("pairs", "fifth", "half"):
        u, t = row[k], row[k + "_potential"]
        result.update({k: 100 * ratio(u, t), k + "_gain": u, k + "_potential": t})
    if "opportunity" in row and np.isfinite(row["opportunity"]):
        potential = row["opportunity"]
        value = potential - row["loss"]
        result.update(
            {
                "value": value,
                "potential": potential,
                "regret": row["loss"],
                "achieved": 100 * ratio(value, potential),
                "crossings": 100 * row["switch"],
                "constant_loss": row["uniform_loss"],
                "lift_over_constant": value + row["uniform_loss"],
            }
        )
    return result
