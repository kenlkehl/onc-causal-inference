"""Choose study coordinates by conditional volume under a learned metric.

Selecting the largest residual column norm is pivoted QR. At each step the
squared value gives the ratio of Gram determinants for adding a candidate.
Unlike principal coordinates the returned measurements have a specific
anchor in the original vocabulary. Only the weights and covariance matter.
"""

from dataclasses import dataclass

import torch

from .similarity import FittedLanguage
from .utility import loadings


@torch.no_grad()
def pivots(x, rank):
    """Indices and gains, with only O(p k + n k) additional storage."""
    if (
        x.ndim != 2
        or not 1 <= rank <= min(x.shape[0] - 1, x.shape[1])
        or not torch.isfinite(x).all()
    ):
        raise ValueError("expected finite centered measurements and valid rank")
    norms = torch.einsum("ij,ij->j", x, x)
    if norms.max() <= 0:
        raise ValueError("no variable measurements")
    # Each new basis vector is explicitly reorthogonalized. Update every
    # remaining column's squared residual norm by the new squared loading.
    floor = norms.max() * 1.0e-6
    q = x.new_empty((rank, len(x)))
    selected = []
    gain = []
    while len(selected) < rank:
        choice = norms.argmax()
        if norms[choice] <= floor:
            break
        v = x.index_select(1, choice[None]).flatten()
        for _ in range(2):
            if selected:
                used = q[: len(selected)]
                v = v - used.T @ (used @ v)
        size = v @ v
        if size <= floor:
            # Cancellation can make the residual norm estimate optimistic.
            norms[choice] = 0
            continue
        q[len(selected)] = v / size.sqrt()
        proj = q[len(selected)] @ x
        norms -= proj.square()
        norms[choice] = 0.0
        selected.append(choice)
        gain.append(size)
    return torch.stack(selected), torch.stack(gain)


@dataclass
class Coordinates:
    read: FittedLanguage
    center: torch.Tensor
    scale: torch.Tensor
    indices: torch.Tensor
    smooth: torch.Tensor
    gain: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, ctx, prior, x, *, rank=128, power=2.0):
        matrices = prior.predict(ctx.profile)
        w = loadings(matrices, ctx.stats.active, power=power)
        read = FittedLanguage(ctx.stats, w)
        a = read.transform(x)
        center = a.mean(0)
        a -= center
        sd = a.std(0, correction=0)
        scale = sd.clamp_min(1.0e-10)
        idx, gain = pivots(a, min(rank, a.shape[1]))
        # Build a smoother for the selected columns by kernel ridge on
        # all the learned measurements in the context, including weak ones.
        # Solve in patient space. A tiny sample may be lower rank than
        # requested. Rank does not depend on a new patient's history.
        u = a[:, idx] / scale[idx]
        k = a @ a.T
        k.diagonal().add_(k.diagonal().mean().clamp_min(1.0e-6))
        beta = torch.linalg.solve(k, u)
        return cls(read, center, scale, idx, a.T @ beta, gain)

    @torch.no_grad()
    def apply(self, x, *, smooth=False):
        raw = self.read.transform(x) - self.center
        if smooth:
            values = raw @ self.smooth
        else:
            values = raw[:, self.indices] / self.scale[self.indices]
        values[(x[:, :, 0] == 0).all(1)] = torch.nan
        return values
