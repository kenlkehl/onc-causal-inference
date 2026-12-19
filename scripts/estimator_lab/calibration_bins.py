"""Aggregate only. Summarize the selected model's ranked predictions.

Within each study make ten equal-mass groups with fractional boundary
weights. A tie occupies one interval of probability mass uniformly. This
supports a decile plot even with flat predictions. The primary scalar
calibration score still uses intact ties and up to ten nonempty groups.
"""

import numpy as np


def groups(pred, truth, k=10):
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if (
        pred.ndim != 1
        or len(pred) < 1
        or truth.shape != pred.shape
        or not (np.isfinite(pred).all() and np.isfinite(truth).all())
    ):
        raise ValueError("invalid predicted values or targets")
    if not isinstance(k, int) or not 1 <= k <= 100:
        raise ValueError("invalid number of groups")
    level, index, size = np.unique(pred, return_inverse=True, return_counts=True)
    index = index.ravel()
    avg = np.bincount(index, weights=truth) / size
    end = np.cumsum(size) / len(pred)
    start = np.r_[0.0, end[:-1]]
    p = np.arange(1, k + 1)[:, None] / k
    weights = k * np.maximum(0, np.minimum(end, p) - np.maximum(start, p - 1.0 / k))
    return np.column_stack((weights @ level, weights @ avg))


def profiles(arms, ex):
    u = np.asarray(arms, dtype=float) / ex.unit
    v = np.asarray(ex.target, dtype=float) / ex.unit
    if u.shape != v.shape or u.ndim != 2 or u.shape[1] != 2:
        raise ValueError("expected both estimates per patient")
    return {
        label: groups(p, t).tolist()
        for label, p, t in (
            ("c", u[:, 0], v[:, 0]),
            ("t", u[:, 1], v[:, 1]),
            ("d", u[:, 1] - u[:, 0], v[:, 1] - v[:, 0]),
        )
    }


def validate(profiles, stats):
    if set(profiles) != set("ctd"):
        raise ValueError("missing curve")
    for key, raw in profiles.items():
        x = np.asarray(raw)
        if x.shape != (10, 2) or not np.isfinite(x).all() or np.min(np.diff(x[:, 0])) < -1e-9:
            raise ValueError("invalid ranked group")
        gap = x[:, 0] - x[:, 1]
        scale = max(1.0, stats[key + "mse"]) * 1e-8
        if (
            abs(gap.mean() - stats[key + "bias"]) > scale
            or np.mean(gap**2) > stats[key + "mse"] + scale
        ):
            raise ValueError("inconsistent grouped calibration")
