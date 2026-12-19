"""Learn a finite-dimensional distribution of note vectors for each patient.

The multi-note representation is an additive residual encoding of vectors
relative to learned prototypes. It accepts arbitrary dated embeddings.
No sentence boundaries, structured patient data or outcomes are supplied.
"""

from dataclasses import dataclass

import numpy as np
import torch

from oci.estimator_lab.orient import rotate

from .events import EventStore
from .full_text import segment_sum


@torch.no_grad()
def components(x, rank, seed, *, iterations=4):
    k = min(rank + 16, min(x.shape))
    devices = [x.device.index or 0] if x.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(x.device):
                torch.cuda.manual_seed(seed)
        _, s, v = torch.pca_lowrank(x, q=k, center=False, niter=iterations)
    active = min(rank, int((s > s.max() * 1.0e-4).sum()))
    if active < 1:
        raise ValueError("all directions are constant")
    return v[:, :active]


def distances(x, c):
    return x.square().sum(1)[:, None] + c.square().sum(1)[None, :] - 2 * (x @ c.T)


def cluster(x, k, seed):
    """Context-only prototypes with farthest-first initialization."""
    if not 1 <= k < len(x):
        raise ValueError("invalid prototype count")
    center = [x[seed % len(x)]]
    score = (x - center[0]).square().sum(1)
    for _ in range(1, k):
        rank = score.argmax()
        center.append(x[rank])
        score = torch.minimum(score, (x - center[-1]).square().sum(1))
    c = torch.stack(center)
    for _ in range(30):
        a = distances(x, c).argmin(1)
        count = segment_sum(torch.ones_like(x[:, :1]), a, k)
        sums = segment_sum(x, a, k)
        c = torch.where(count > 0, sums / count.clamp_min(1.0), c)
    return c


@dataclass
class Distribution:
    center: torch.Tensor
    basis: torch.Tensor
    prototypes: torch.Tensor
    clock: torch.Tensor
    scale: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, store, n, *, rank=96, k=16, sample=32768, seed=2901):
        if (
            not isinstance(store, EventStore)
            or not 1 <= n <= len(store.n)
            or min(sample, rank, k) < 1
        ):
            raise ValueError("invalid note sample")
        stop = store.ptr[n]
        if stop <= k:
            raise ValueError("insufficient context histories")
        rng = np.random.default_rng(seed)
        indices = rng.choice(stop, min(stop, sample), replace=False)
        rows = torch.as_tensor(indices, device=store.device)
        raw = store.X.index_select(0, rows).float()
        age = torch.log1p(-store.days.index_select(0, rows))
        center = raw.mean(0)
        basis = components(raw - center, rank, seed)
        notes = (raw - center) @ basis
        centers = cluster(notes, k, seed)
        return cls(center, basis, centers, age.mean(), age.std(correction=0).clamp_min(0.1))

    def summarize(self, x, days, owner, n):
        z = (x - self.center) @ self.basis
        t = (torch.log1p(-days) - self.clock) / self.scale
        code = distances(z, self.prototypes).argmin(1)
        residual = z - self.prototypes[code]
        k = len(self.prototypes)
        index = owner * k + code
        mass = segment_sum(torch.ones_like(t[:, None]), index, n * k)
        avg = segment_sum(x, owner, n) / segment_sum(torch.ones_like(t[:, None]), owner, n)
        # Sums divided by sqrt(count) have fixed conditional noise
        # variance for independent residuals with a common variance.
        scale = mass.clamp_min(1.0).rsqrt()
        r = segment_sum(residual, index, n * k) * scale
        slope = segment_sum(t[:, None] * residual, index, n * k) * scale
        age = segment_sum(t[:, None], index, n * k) / mass.clamp_min(1.0)
        cov = segment_sum((t * t)[:, None], index, n * k) / mass.clamp_min(1.0) - age.square()
        timing = torch.cat([mass.log1p(), age, cov], 1)
        return avg, r.reshape(n, -1), slope.reshape(n, -1), timing.reshape(n, -1)

    @torch.no_grad()
    def transform(self, store, batch=128):
        if batch < 1 or np.any(store.n < 1):
            raise ValueError("complete histories required")
        result = []
        for start in range(0, len(store.n), batch):
            ids = np.arange(start, min(start + batch, len(store.n)))
            result.append(self.summarize(*store.select(ids)))
        return tuple(torch.cat(blocks) for blocks in zip(*result, strict=True))


@dataclass
class Axes:
    center: torch.Tensor
    weight: torch.Tensor
    basis: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x, rank=96, *, seed=4319):
        if x.ndim != 2 or not 1 <= rank < len(x) or not torch.isfinite(x).all():
            raise ValueError("expected a complete context")
        center = x.mean(0)
        sd = x.std(0, correction=0)
        floor = sd.median().clamp_min(1.0e-5) * 0.25
        weight = torch.rsqrt(sd.square() + floor.square())
        a = (x - center) * weight
        axes = components(a, rank, seed)
        pc = a @ axes
        cov = (pc.T @ pc / len(pc)).double().cpu().numpy()
        ev, vec = np.linalg.eigh(cov)
        ok = ev > ev.max() * 1.0e-6
        v = vec[:, ok] / np.sqrt(ev[ok])
        rotation = rotate(pc.cpu().numpy() @ v, metric="logcosh", iterations=55, seed=seed)
        return cls(
            center, weight, axes @ torch.as_tensor(v @ rotation, device=x.device, dtype=x.dtype)
        )

    def apply(self, x):
        return ((x - self.center) * self.weight) @ self.basis
