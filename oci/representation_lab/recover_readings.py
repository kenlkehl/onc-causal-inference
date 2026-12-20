"""Use historical paired measurements to orient an embedding before treatment fitting."""

from dataclasses import dataclass

import numpy as np


def matrix(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.all(np.isfinite(x)):
        raise ValueError("expected a finite matrix")
    return x


@dataclass(frozen=True)
class ReadingMap:
    center: np.ndarray
    level: np.ndarray
    slope: np.ndarray
    penalty: float
    df: float

    def __call__(self, x):
        x = matrix(x)
        if x.shape[1] != self.center.size:
            raise ValueError("different representation")
        return (self.level + (x - self.center) @ self.slope).clip(-1, 1)


def estimate(x, signs):
    """Joint ridge regression with a single penalty, by generalized cross-validation.

    Targets may include a neutral value for absent measurements. All targets
    have the same scale. The input is centered but retains relative scales
    to allow arbitrary orthogonal re-expression of the representation.
    """
    x, signs = matrix(x), matrix(signs)
    n, p = x.shape
    if n != len(signs) or n < 8 or not np.isin(signs, [-1, 0, 1]).all():
        raise ValueError("need paired signed measurements")
    center = x.mean(0)
    level = signs.mean(0)
    z, t = x - center, signs - level
    val, u = np.linalg.eigh(z.T @ z)
    val = np.maximum(val, 0)
    base = val.mean()
    if base <= 0:
        return ReadingMap(center, level, np.zeros((p, t.shape[1])), 0.0, 1.0)
    grid = base * np.logspace(-5, 4, 37)
    den = val[:, None] + grid
    df = 1 + (val[:, None] / den).sum(0)
    score = u.T @ (z.T @ t)
    explained = (score**2).sum(1) @ ((val[:, None] + 2 * grid) / den**2)
    rss = np.maximum((t * t).sum() - explained, 0.0)
    loss = rss / np.maximum(n - df, 1.0e-8) ** 2
    best = loss.argmin()
    return ReadingMap(
        center,
        level,
        u @ (score / den[:, best, None]),
        float(grid[best] / base),
        float(df[best]),
    )


def permute(signs, site, seed):
    """Control with destroyed patient linkage but preserved site distributions."""
    signs, site = matrix(signs), np.asarray(site)
    if site.shape != (len(signs),) or site.dtype.kind not in "iu":
        raise ValueError("one site per person required")
    out = signs.copy()
    rng = np.random.default_rng(seed)
    for k in np.unique(site):
        ix = np.flatnonzero(site == k)
        out[ix] = signs[rng.permutation(ix)]
    return out
