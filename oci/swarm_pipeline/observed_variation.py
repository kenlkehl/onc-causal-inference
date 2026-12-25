"""Identify training columns with at least two distinct finite observations."""

from __future__ import annotations

import numpy as np


def observed_variation(x: np.ndarray) -> np.ndarray:
    """Exclude constants before floating-point centering can create false spread.

    Missingness may still be predictive. Its indicator has a separate
    training selection rule in each caller.
    """
    x = np.asarray(x, dtype=np.float64)
    present = np.isfinite(x)
    low = np.min(x, axis=0, where=present, initial=np.inf)
    high = np.max(x, axis=0, where=present, initial=-np.inf)
    varying: np.ndarray = high > low
    return varying


def scale_observed(
    training: np.ndarray,
    *evaluation: np.ndarray | None,
    clip: float = 6.0,
    indicators: bool = True,
) -> tuple[np.ndarray | None, ...]:
    """Fit means and population scales among the observed training entries.

    Transform missing values to the training mean (standardized zero).
    A centered missingness indicator is a separate column whenever both
    observed and missing entries occurred during training. The phrase
    caller supplies explicit indicators and disables their duplication.
    """
    x = np.asarray(training, dtype=float)
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected a nonempty training matrix")
    if np.isinf(x).any():
        raise ValueError("Infinite measurement")
    present = ~np.isnan(x)
    count = present.sum(axis=0)
    divisor = np.maximum(count, 1)
    center = np.where(present, x, 0.0).sum(axis=0) / divisor
    residual = np.where(present, x - center, 0.0)
    sd = np.sqrt(np.sum(residual**2, axis=0) / divisor)
    keep = observed_variation(x) & (sd > 0.0) & np.isfinite(sd)
    partial = (count > 0) & (count < len(x))
    rate = (~present[:, partial]).mean(axis=0)

    def apply(raw):
        if raw is None:
            return None
        values = np.asarray(raw, dtype=float)
        if values.ndim != 2 or values.shape[1] != x.shape[1]:
            raise ValueError("Training and evaluation measurements must align")
        if np.isinf(values).any():
            raise ValueError("Infinite measurement")
        mask = np.isnan(values)
        z = np.where(mask[:, keep], 0.0, values[:, keep] - center[keep]) / sd[keep]
        z = np.clip(z, -clip, clip)
        if indicators and rate.size:
            return np.column_stack((z, mask[:, partial] - rate))
        return z

    return tuple(apply(rows) for rows in (training, *evaluation))
