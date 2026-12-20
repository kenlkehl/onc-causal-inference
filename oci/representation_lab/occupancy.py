"""Learn possible one-time documentation signals, without named features.

The working count is a Bernoulli indicator plus a Poisson background.
A dispersed record need not follow this model. Only contexts enter fitting.
"""

from dataclasses import dataclass

import torch

from oci.note_learning.volume import pivots


def counts(raw):
    # The text measurement codec stores log(1 + count) rounded to fp16.
    if (
        raw.ndim != 2
        or not torch.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 18.0
    ):
        raise ValueError("expected nonnegative finite log counts")
    return torch.expm1(raw.float()).round()


def separation(mean, zeros, var, n, *, discount):
    """Estimate Bernoulli prevalence from the zero frequency and mean.

    A sampling discount on the gap can reduce accidental selection. This
    score is for ranking, not for a hypothesis test.
    """
    if discount < 0 or n <= 1 or torch.any(zeros <= 0) or torch.any(zeros >= 1):
        raise ValueError("need valid frequencies")
    gap = -zeros.log() - mean
    error = ((1.0 / zeros - 1.0 + var - 2.0 * mean).clamp_min(0.0) / n).sqrt()
    score = (gap - discount * error).clamp_min(0.0)
    lo = torch.zeros_like(mean)
    hi = mean.clamp_max(1.0 - 1.0e-8)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        low = -torch.log1p(-mid) - mid < score
        lo = torch.where(low, mid, lo)
        hi = torch.where(low, hi, mid)
    return torch.where(score > 0.0, 0.5 * (lo + hi), 0.0)


def posterior(x, p, background):
    """Probability of the Bernoulli observation given a nonnegative count."""
    v = p * x
    return v / (v + (1.0 - p) * background).clamp_min(1.0e-10)


@dataclass
class Reader:
    width: int
    selected: torch.Tensor
    p: torch.Tensor
    background: torch.Tensor
    active: int

    @torch.no_grad()
    def transform(self, raw):
        if raw.ndim != 2 or raw.shape[1] != self.width:
            raise ValueError("different expression vocabulary")
        x = counts(raw.index_select(1, self.selected))
        return posterior(x, self.p, self.background)


@torch.no_grad()
def fit(raw, *, rank=80, minimum=20, discount=2.0, mask=None):
    """Choose distinct signals by their residual variance given earlier ones.

    If a representation of the same context is available, its span can be
    removed from consideration during selection. The new values themselves
    are computed directly from term counts.
    """
    x = counts(raw)
    n, d = x.shape
    if not 1 <= rank < n or not 1 <= minimum < n / 2:
        raise ValueError("invalid count dimensions")
    hits = (x > 0).sum(0)
    indices = torch.where((hits >= minimum) & (hits <= n - minimum))[0]
    x = x.index_select(1, indices)
    var, mean = torch.var_mean(x, dim=0, correction=0)
    f0 = 1.0 - hits[indices].double() / n
    p = separation(mean.double(), f0, var.double(), n, discount=discount).float()
    active = torch.where(p > 0.0)[0]
    if len(active) < rank:
        raise ValueError("too few isolated signals")
    use = indices[active]
    b = (mean[active] - p[active]).clamp_min(0.0)
    prob = p[active]
    z = posterior(x.index_select(1, active), prob, b)
    z -= z.mean(0)
    if mask is not None:
        if mask.ndim != 2 or mask.shape[0] != n or not torch.isfinite(mask).all():
            raise ValueError("inconsistent existing context")
        u, s, _ = torch.linalg.svd(
            mask.float() - mask.float().mean(0), full_matrices=False
        )
        keep = s > s.max() * 1.0e-5
        q = u[:, keep]
        z -= q @ (q.T @ z)
    top, _ = pivots(z, rank)
    if len(top) != rank:
        raise ValueError("too few independent expressions")
    return Reader(d, use[top], prob[top], b[top], len(use))
