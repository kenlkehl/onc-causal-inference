"""Recover individual phrase patterns from their replicated co-occurrences.

Inputs are counts (or any monotone transform preserving zero). Column
identities, textual rules, treatment and example labels are not required.
"""

from dataclasses import dataclass

import numpy as np
import torch

from oci.note_learning.volume import pivots


def correlation(z):
    y = z - z.mean(0)
    return y / y.norm(dim=0).clamp_min(1.0e-5)


def weights(a, b, idx, threshold):
    """Cross-products of two estimates of an off-diagonal association."""
    r = a.index_select(1, idx).T @ a
    s = b.index_select(1, idx).T @ b
    v = (r * s - threshold).clamp_min_(0.0) * torch.sign(r + s)
    v.scatter_(1, idx[:, None], 0.0)
    return v


def encode(raw):
    if raw.ndim != 2 or not torch.isfinite(raw).all() or raw.min() < 0.0:
        raise ValueError("need complete expression counts")
    return (raw > 0).float()


@dataclass
class Representation:
    width: int
    terms: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    directions: torch.Tensor
    norm: torch.Tensor
    selected: torch.Tensor
    loadings: torch.Tensor

    @torch.no_grad()
    def transform(self, raw):
        if raw.ndim != 2 or raw.shape[1] != self.width:
            raise ValueError("incompatible vocabulary")
        b = encode(raw).index_select(1, self.terms)
        z = (b - self.center) / self.scale
        if self.directions.shape[1]:
            z = z - (z @ self.directions) @ self.directions.T
        z = z / self.norm
        return {"pivot": z.index_select(1, self.selected), "grouped": z @ self.loadings}


@torch.no_grad()
def fit(raw, *, rank=64, background=6, minimum=24, seed=3149201, step=512):
    b = encode(raw)
    n, width = b.shape
    if not (
        1 <= rank < n
        and 0 <= background < n - rank
        and 1 <= minimum < n / 2
        and step > 0
    ):
        raise ValueError("invalid language model settings")
    count = b.sum(0)
    use = torch.where((count >= minimum) & (n - count >= minimum))[0]
    if len(use) < rank + background:
        raise ValueError("too few expressions")
    b = b.index_select(1, use)
    center = b.mean(0)
    scale = b.std(0, correction=0).clamp_min(0.10)
    z = (b - center) / scale
    if background:
        # Remove common usage patterns. Future patients receive the same linear map.
        devices = [] if z.device.type == "cpu" else [z.device.index or 0]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(z.device):
                    torch.cuda.manual_seed(seed)
            _, _, matrix = torch.pca_lowrank(
                z, q=min(min(z.shape), background + 24), center=False, niter=4
            )
        directions = matrix[:, :background]
        z = z - (z @ directions) @ directions.T
    else:
        directions = z.new_empty((len(use), 0))
    norm = z.std(0, correction=0).clamp_min(0.30)
    z = z / norm
    rng = np.random.default_rng(seed)
    perm = torch.as_tensor(rng.permutation(n), device=z.device)
    first, second = (correlation(z.index_select(0, t)) for t in perm.chunk(2))
    d = z.shape[1]
    threshold = 2 * np.log(d) / min(len(first), len(second))
    indices = torch.arange(d, device=z.device)
    strength = torch.cat(
        [weights(first, second, k, threshold).abs().sum(1) for k in indices.split(step)]
    )
    priority = strength / (0.5 + strength)
    chosen, _ = pivots(z * priority.sqrt(), rank)
    if len(chosen) != rank:
        raise ValueError("insufficient replicated variation")
    # Load on the anchor and its neighborhood, giving neither side more
    # than half the total mass if evidence for the neighbors is strong.
    co = weights(first, second, chosen, threshold)
    co = co / co.abs().sum(1, keepdim=True).clamp_min(0.5)
    co.scatter_(1, chosen[:, None], 1.0)
    co = co / co.abs().sum(1, keepdim=True)
    return Representation(
        width, use, center, scale, directions, norm, chosen, co.T.contiguous()
    )
