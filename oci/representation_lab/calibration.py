"""Penalize detectable residual patterns using *observed* randomized outcomes.

For each fixed study and target, the columns of F are query predictions from
the context. The learner combines them as F w. Let G be F'F / n and H the
outer product of column means. The covariance C = G - H uses no outcomes
from query patients. A direction fixed from these columns can therefore
be used to audit calibration without fitting an extra outcome model.

We add squared residual covariance along each standardized column.
Constants independent of w are dropped. The adjustment to the linear term
remains linear in the randomized pseudo-response. The estimator stays
unbiased for *differences* in the chosen objective for fixed weights.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Penalty:
    strength: float = 1.0
    floor: float = 0.03
    mode: str = "directions"

    def __post_init__(self):
        if (
            not np.isfinite([self.strength, self.floor]).all()
            or self.strength < 0
            or self.floor < 1e-6
            or self.mode not in {"directions", "variation"}
        ):
            raise ValueError("invalid auxiliary loss")


DEFAULT = Penalty()


def moments(gram, rhs, config=DEFAULT):
    """Transform the prior factual moments, preserving their indexing.

    Input shape is study × {midpoint, difference} × {patient, mean} ×
    2k × 2k for gram. The first k design features are constants and
    the last k are centered on the anchor sample. Recenter on the
    randomized sample before measuring a covariance.
    """
    g, c = np.asarray(gram, np.float64), np.asarray(rhs, np.float64)
    if (
        g.ndim != 5
        or g.shape[1:3] != (2, 2)
        or 0 in g.shape
        or g.shape[-1] % 2 != 0
        or g.shape[-1] != g.shape[-2]
        or c.shape != g.shape[:-1]
        or not np.isfinite(g).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("invalid factual moments")
    k = g.shape[-1] // 2
    cov = g[:, :, 0] - g[:, :, 1]
    b = c[:, :, 0] - c[:, :, 1]
    if (
        not np.allclose(cov, np.swapaxes(cov, -2, -1), atol=1e-7)
        or np.abs(cov[..., :k, :]).max() > 1e-6
        or np.abs(b[..., :k]).max() > 1e-6
    ):
        raise ValueError("invalid intercept or covariance indexing")
    cov = cov[..., k:, k:]
    b = b[..., k:]
    var = np.diagonal(cov, axis1=-2, axis2=-1)
    if var.min() < -1e-6:
        raise ValueError("negative variance")
    out, linear = g.copy(), c.copy()
    if config.mode == "directions":
        # Idealized objective is the mean of squared projections.
        # The small floor avoids large penalties on nearly tied columns.
        left = cov / (k * (np.maximum(0, var) + config.floor**2))[..., None, :]
        q = left @ cov
        r = (left @ b[..., None])[..., 0]
    else:
        q, r = cov, b
    out[:, :, 0, k:, k:] += config.strength * q
    linear[:, :, 0, k:] += config.strength * r
    if not np.isfinite(out).all() or not np.isfinite(linear).all():
        raise ValueError("nonfinite penalty")
    return out, linear
