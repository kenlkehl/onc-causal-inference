"""Training-local nonlinear corrections for the phrase adjustment candidate.

All arrays are training rows followed by evaluation rows. A product correction
reuses the pair chosen by a raw score. Assignment curvature is fitted after
those corrections. Neither step searches the outcome for assignment features.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def _scaled(z: np.ndarray, n: int) -> np.ndarray:
    """Scale nonconstant columns with the existing five-SD extrapolation cap."""
    centered = z - z[:n].mean(axis=0)
    sd = np.sqrt((centered[:n] ** 2).mean(axis=0))
    keep = sd > 1e-8
    scaled: np.ndarray = np.clip(centered[:, keep] / sd[keep], -5.0, 5.0)
    return scaled


def bounded_products(base: np.ndarray, pairs: np.ndarray, n: int) -> np.ndarray:
    """Allow saturation of the factors of previously selected compact pairs.

    Apply the odd transform to the original zero-imputed inputs. This leaves
    zero neutral before interaction. Incidence-only products, including those
    involving a member of the wider lexical dictionary, keep their raw form.
    """
    valid = (pairs[:, 0] >= 0) & (pairs[:, 1] < base.shape[1])
    if not valid.any():
        return np.zeros((len(base), 0))
    i, j = pairs[valid].T
    # tanh(2x) is close to linear near zero and levels off by one SD.
    unique, inverse = np.unique(np.concatenate([i, j]), return_inverse=True)
    x = base[:, unique]
    sd = x[:n].std(axis=0)
    bounded = 2.0 * expit(4.0 * x / np.maximum(sd, 1e-8)) - 1.0
    left, right = np.split(inverse, 2)
    prod = bounded[:, left] * bounded[:, right]
    # A two-level contrast can generate a copy of its own product. Avoid
    # implicitly giving such a term a weaker ridge penalty through duplication.
    raw = base[:n, i] * base[:n, j]
    raw -= raw.mean(axis=0)
    z = prod[:n] - prod[:n].mean(axis=0)
    coeff = (z * raw).sum(axis=0) / np.maximum((raw * raw).sum(axis=0), 1e-12)
    distinct = ((z - coeff * raw) ** 2).mean(axis=0) > 1e-12
    return _scaled(prod[:, distinct], n)


def assignment_curvature(log_odds: np.ndarray, n: int) -> np.ndarray:
    """Two penalized departures from linear log odds, orthogonal on training.

    A saturating odd curve and an absolute-value hinge allow asymmetric
    calibration in the tails. Remove their intercept and slope components
    before refitting so they cannot simply dilute the pilot ridge penalty.
    """
    z = _scaled(log_odds[:, None], n)
    if z.shape[1] == 0:
        return z
    u = z[:, 0]
    curves = _scaled(np.column_stack((2.0 * expit(3.0 * u) - 1.0, np.abs(u))), n)
    centered = u - u[:n].mean()
    denom = max(float((centered[:n] ** 2).sum()), 1e-12)
    slope = (centered[:n, None] * curves[:n]).sum(axis=0) / denom
    residual: np.ndarray = curves - curves[:n].mean(axis=0) - centered[:, None] * slope
    return residual
