"""Extract learned coordinates once per study, before any patient outcomes."""

from dataclasses import dataclass

import numpy as np
import torch

from oci.estimator_lab.orient import rotate

from .similarity import FittedLanguage


@dataclass
class StudySpace:
    read: FittedLanguage
    center: torch.Tensor
    axes: torch.Tensor
    aligned: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, model, x, units, *, rank=128, seed=66503, reference=None):
        if rank < 1 or rank >= len(x):
            raise ValueError("rank must be smaller than the number of context patients")
        if units.min() < 0 or units.max() >= model.config.vocab:
            raise ValueError("unexpected vocabulary identifier")
        active = (x[:, :, 0] > 0).any(1)
        if active.sum() <= rank:
            raise ValueError("too few complete records")
        read = FittedLanguage.fit(model, x[active], units, reference)
        return cls.from_measurements(read, x[active], rank=rank, seed=seed)

    @classmethod
    @torch.no_grad()
    def from_measurements(cls, read, x, *, rank=128, seed=66503):
        if rank < 1 or rank >= len(x) or not ((x[:, :, 0] > 0).any(1)).all():
            raise ValueError("need complete and sufficient training histories")
        measurements = read.transform(x)
        center = measurements.mean(0)
        values = measurements - center
        which = [x.device.index or 0] if x.device.type == "cuda" else []
        with torch.random.fork_rng(devices=which):
            torch.random.default_generator.manual_seed(seed)
            if which:
                with torch.cuda.device(x.device):
                    torch.cuda.manual_seed(seed)
            _, s, v = torch.pca_lowrank(
                values, q=min(rank + 16, min(values.shape)), center=False, niter=4
            )
        k = min(rank, int((s > s.max() * 1.0e-4).sum().item()))
        if k < 1:
            raise ValueError("no variable directions")
        axes = v[:, :k]
        pc = values @ axes
        # Whiten using the realized principal coordinates. Randomized
        # singular values alone need not give exact unit covariance.
        cov = (pc.T @ pc / len(pc)).double().cpu().numpy()
        d, w = np.linalg.eigh(cov)
        valid = d > d.max() * 1.0e-6
        basis = w[:, valid] / np.sqrt(d[valid])
        whitened = pc.cpu().numpy() @ basis
        rotation = rotate(whitened, iterations=55, seed=4002, metric="logcosh")
        aligned = axes @ torch.as_tensor(basis @ rotation, dtype=axes.dtype, device=axes.device)
        return cls(read, center, axes, aligned)

    @torch.no_grad()
    def apply(self, x, *, rotated=True, batch=256):
        basis = self.aligned if rotated else self.axes
        if x.ndim != 3 or x.shape[1:] != (len(basis), 2) or batch < 1:
            raise ValueError("wrong measurement shape")
        out = torch.empty((len(x), basis.shape[1]), device=x.device)
        for start in range(0, len(x), batch):
            z = x[start : start + batch]
            values = (self.read.transform(z) - self.center) @ basis
            values[(z[:, :, 0] == 0).all(1)] = torch.nan
            out[start : start + batch] = values
        return out
