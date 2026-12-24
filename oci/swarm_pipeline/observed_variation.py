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
