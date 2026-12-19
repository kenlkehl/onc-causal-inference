"""A neighborhood is a set of measurements across people in one population.

All features and the entire graph are determined by notes and times alone.
The auxiliary randomized responses supply a separate training loss.
"""

from dataclasses import dataclass

import torch

from oci.note_learning.utility import WIDTH, loadings
from oci.note_learning.volume import pivots

INPUT = WIDTH + 6


@dataclass
class Neighborhoods:
    indices: torch.Tensor
    features: torch.Tensor
    corr: torch.Tensor
    orientation: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    load: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, z, profile, active, prior, *, rank=160, neighbors=32, power=2.0):
        """Use QR of all the weighted measurements to spread the anchors."""
        if (
            z.ndim != 3
            or profile.shape != (z.size(1), WIDTH)
            or z.size(2) != 3
            or len(z) < 4
            or rank < 1
            or neighbors < 2
        ):
            raise ValueError("invalid context or neighborhood")
        w = loadings(prior.predict(profile), active, power=power)
        x = torch.einsum("npc,pc->np", z, w)
        center = x.mean(0)
        x -= center
        scale = x.square().mean(0).sqrt()
        eligible = (scale > scale.max() * 1.0e-5).nonzero(as_tuple=True)[0]
        if len(eligible) < 2:
            raise ValueError("need two varying measurements")
        chosen, _ = pivots(x[:, eligible], min(rank, len(x) - 1, len(eligible)))
        anchor = eligible[chosen]
        scale = scale.clamp_min(1.0e-12)
        x /= scale
        rel = x[:, anchor].T @ x[:, eligible] / len(x)
        # Include the anchor exactly once. An invertible change of sign of
        # any non-anchor measurement should leave the output unchanged.
        strength = rel.abs()
        strength[torch.arange(len(chosen), device=z.device), chosen] = -1.0
        near = strength.topk(min(neighbors - 1, len(eligible) - 1)).indices
        ix = torch.cat([anchor[:, None], eligible[near]], dim=1)
        signs = torch.where(rel.gather(1, near) < 0, -1.0, 1.0).to(x)
        orient = torch.cat([x.new_ones((len(ix), 1)), signs], dim=1)
        cols = x.T[ix] * orient[:, :, None]
        corr = (cols @ cols.mT) / len(x)
        stats = ((profile - prior.center) / prior.scale).clamp(-6.0, 6.0)
        direction = w.norm(dim=1).clamp_min(1.0e-12)
        # No subword identities, roles, responses, or cohort indicators.
        node = torch.cat(
            [
                stats,
                w.abs() / direction[:, None],
                (scale / scale.max()).log().clamp(min=-8.0)[:, None],
                (scale / direction).log().clamp(-8.0, 8.0)[:, None],
            ],
            dim=1,
        )
        feat = torch.cat([node[ix], corr[:, :, :1]], dim=2)
        if not torch.isfinite(feat).all() or not torch.isfinite(corr).all():
            raise ValueError("nonfinite context")
        return cls(ix, feat, corr, orient, center, scale, w), x

    def transform(self, z, weights, *, chunk=256):
        """Keep the orientation and scaling learned on the context alone."""
        if (
            chunk < 1
            or z.ndim != 3
            or z.shape[1:] != self.load.shape
            or weights.shape != self.indices.shape
        ):
            raise ValueError("measurement shape mismatch")
        mix = weights * self.orientation
        outputs = []
        for block in z.split(chunk):
            x = torch.einsum("npc,pc->np", block, self.load)
            x = (x - self.center) / self.scale
            outputs.append((x[:, self.indices] * mix).sum(-1))
        return torch.cat(outputs)
