"""Ties, outcome contrasts and finite-sample bounds for randomized rankings.

Assume independent Bernoulli allocation with prespecified probabilities and a
fixed score for every patient. Neither treatment data nor outcomes are used to
choose the scores, ordering, cut points or hypotheses.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


def positions(score):
    """For each score, return the number strictly above it and its tie size."""
    s = np.asarray(score, dtype=float)
    if s.ndim != 1 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError("invalid ranking scores")
    ordered = np.sort(s)
    lo = np.searchsorted(ordered, s, "left")
    hi = np.searchsorted(ordered, s, "right")
    return (len(s) - hi).astype(float), (hi - lo).astype(float)


def high(rank, q):
    """Fractional tie assignment spends exactly the specified quota."""
    higher, ties = rank
    if not 0 < q <= 1:
        raise ValueError("invalid quota")
    return np.clip((q * len(higher) - higher) / ties, 0.0, 1.0)


def weights(score, cutoff=None):
    """Positive values correspond to favoring higher predicted utility."""
    top = positions(score)
    bottom = positions(-np.asarray(score, dtype=float))
    n = len(score)
    # This rank equals the average sign of the comparison with every patient.
    w = {"rank": (bottom[0] - top[0]) / n}
    for name, q in (("fifth", 0.2), ("half", 0.5)):
        h = high(top, q)
        low = high(bottom, q)
        w[name + "_contrast"] = (h - low) / q
        w[name + "_allocation"] = h - q
    if cutoff is not None:
        if not np.isfinite(cutoff):
            raise ValueError("invalid treatment threshold")
        selected = np.asarray(score) > cutoff
        w["threshold_allocation"] = selected.astype(float) - selected.mean()
    for v in w.values():
        v[np.abs(v) < 1.0e-14] = 0.0
        if abs(np.mean(v)) > 1.0e-12:
            raise ArithmeticError("unbalanced contrast")
    return w


def lower(values, limit, delta):
    """Lower confidence bound for the average of independent expectations.

    values can be conservative lower completions. Each actual summand must
    exceed -limit and limit must be determined without the observed data.
    The exponential proof also allows heterogeneous means across patients.
    """
    if not 0 < delta < 1 or not np.isfinite(limit) or limit < 0:
        raise ValueError("invalid confidence level or support")
    if not np.isfinite(values).all() or np.min(values) < -limit - 1.0e-8 * (1 + limit):
        raise ValueError("outcome inconsistent with assumed lower bound")
    if limit == 0.0:
        # All possible summands are nonnegative. This is still a valid
        # deterministic bound when all observed summands happen to be zero.
        return 0.0
    n = len(values)
    lam = np.geomspace(0.4 / np.sqrt(n), 0.9, 13)
    scaled = values / limit
    stats = np.array([np.log1p(c * scaled).sum() for c in lam])
    cutoff = np.log(len(lam) / delta)

    def log_ratio(total):
        return logsumexp(stats - lam * total) - cutoff

    # At min((stat-cutoff)/lambda), at least one term already meets
    # the entire threshold. A strict upper bracket follows by summing
    # the n_grid separate upper bounds.
    lo = np.min((stats - cutoff) / lam) - 1
    hi = np.max((stats - np.log(1 / delta)) / lam) + 1
    return float((brentq(log_ratio, lo, hi) - 1.0e-7) * limit / n)


def limits(a, b, low, high, delta):
    """Use both product and bounded-difference bounds with split error."""
    if not 0 < delta < 1:
        raise ValueError("invalid error budget")
    if any(v.shape != a.shape for v in [b, low, high]) or a.ndim != 1 or len(a) < 2:
        raise ValueError("invalid summands")
    if (
        (a > b).any()
        or (low > high).any()
        or (a < low - 1.0e-9 * (1 + np.abs(low))).any()
        or (b > high + 1.0e-9 * (1 + np.abs(high))).any()
    ):
        raise ValueError("invalid completion bounds")
    radius = np.linalg.norm(high - low) * np.sqrt(0.5 * np.log(4 / delta)) / len(a)
    left = lower(a, max(0.0, float(-low.min())), delta / 4)
    right = -lower(-b, max(0.0, float(high.max())), delta / 4)
    return [
        float(max(left, a.mean() - radius, low.mean())),
        float(min(right, b.mean() + radius, high.mean())),
    ]
