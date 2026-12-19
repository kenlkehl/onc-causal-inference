"""Estimate reproducible patient directions from two sets of factual trials.

No clinical variables, texts, outcomes of new patients, or design labels
are inputs to the downstream measurement function. A training patient has
one observed value in each of many *different* randomized studies.
"""

from dataclasses import dataclass

import torch


@dataclass
class Projection:
    left: torch.Tensor
    right: torch.Tensor
    strength: torch.Tensor
    scale: torch.Tensor

    def apply(self, x, y):
        a = x @ self.left
        b = y @ self.right
        return (a + b) * self.scale


def corr(a, b):
    """Column correlations. Zero for a constant measurement."""
    x = a - a.mean(0)
    y = b - b.mean(0)
    return (x * y).sum(0) / (x.norm(dim=0) * y.norm(dim=0)).clamp_min(1.0e-8)


@torch.no_grad()
def canonical(x, y, *, count=160, penalty=0.45):
    """Symmetric regularized CCA with small batch-independent state."""
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not 1 <= count <= min(len(x) - 1, x.size(1), y.size(1))
        or penalty <= 0
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("expected two finite centered patient views and positive ridge")
    n = len(x)

    def factor(x):
        c = (x.T @ x) / n
        c.diagonal().add_(penalty)
        return torch.linalg.cholesky(c)

    fx, fy = factor(x), factor(y)
    s = torch.linalg.solve_triangular(fx, (x.T @ y) / n, upper=False)
    t = torch.linalg.solve_triangular(fy, s.T, upper=False)
    values, vectors = torch.linalg.eigh(t.T @ t)
    d = values[-count:].flip(0).clamp_min(0).sqrt()
    if d.min() < 1.0e-6:
        raise ValueError("insufficient shared rank")
    u = vectors[:, -count:].flip(1)
    v = t @ u / d
    l = torch.linalg.solve_triangular(fx.T, u, upper=True)
    r = torch.linalg.solve_triangular(fy.T, v, upper=True)
    scale = ((x @ l + y @ r).square().mean(0)).clamp_min(1.0e-6).rsqrt()
    return Projection(l, r, d, scale)


def groups(z, site, fit):
    """Subtract within-cohort means fitted on training patients only."""
    if (
        z.ndim != 2
        or site.ndim != 1
        or len(z) != len(site)
        or fit.ndim != 1
        or not len(fit)
        or site.min() < 0
    ):
        raise ValueError("invalid study partitions")
    k = int(site.max()) + 1
    idx = site[fit]
    count = torch.bincount(idx, minlength=k)
    if count.min() < 2:
        raise ValueError("need at least two training patients per population")
    center = z.new_zeros((k, z.size(1)))
    center.index_add_(0, idx, z[fit])
    return z - (center / count[:, None])[site]


def separate(z):
    """Keep the mean and contrast of each trial together on the same side."""
    if z.ndim != 3 or z.size(1) != 2 or z.size(2) % 2 or z.size(2) < 4:
        raise ValueError("expected an even number of paired trial channels")
    return tuple(torch.cat([s[:, 0], s[:, 1] * 0.5], dim=1) for s in z.chunk(2, dim=2))


@torch.no_grad()
def paired_targets(z, site, train, *, count=160, penalty=0.45):
    x, y = (groups(a, site, train) for a in separate(z))
    p = canonical(x[train], y[train], count=count, penalty=penalty)
    a = x @ p.left
    b = y @ p.right
    return (a + b) * p.scale, a, b, p
