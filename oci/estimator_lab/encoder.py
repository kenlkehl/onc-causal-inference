"""Learn features of pretreatment notes from patient histories.

All fitted information is in the buffers and weights. No cohort identity,
specific clinical concept or treatment metadata is an input at inference.
"""

from pathlib import Path

import torch
from torch import nn


class NoteEncoder(nn.Module):
    def __init__(self, width=384, hidden=128, output=32):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.local = nn.Sequential(nn.Linear(width + 4, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.content = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.select = nn.Linear(hidden, hidden)
        self.combine = nn.Sequential(
            nn.Linear(3 * hidden + 1, 2 * hidden),
            nn.LayerNorm(2 * hidden),
            nn.SiLU(),
            nn.Linear(2 * hidden, output),
        )

    def forward(self, notes, day, valid):
        """Expects finite, padded note vectors, signed days and Boolean mask.

        Training and inference wrappers validate observed inputs once before
        batching to keep the inner loop free of device synchronization.
        """
        clean = notes.masked_fill(~valid.unsqueeze(-1), 0).float()
        x = ((clean - self.center) / self.scale).clamp(-8, 8)
        age = -day.masked_fill(~valid, 0).float()
        date = torch.stack(
            [
                torch.log1p(age) / 5,
                torch.exp(-age / 10),
                torch.exp(-age / 120),
                torch.exp(-age / 540),
            ],
            dim=-1,
        )
        h = self.local(torch.cat([x, date], dim=-1))
        z = h + self.content(h)
        count = valid.sum(1, keepdim=True).float()
        w = self.select(h).masked_fill(~valid.unsqueeze(-1), -torch.inf).softmax(1)
        pooled = (z * w).sum(1)
        mean = (z * valid.unsqueeze(-1)).sum(1) / count
        var = ((z - mean.unsqueeze(1)).square() * valid.unsqueeze(-1)).sum(1) / count
        return self.combine(torch.cat([mean, (var + 1e-5).sqrt(), pooled, torch.log1p(count)], -1))

    @torch.inference_mode()
    def encode(self, notes, day, valid):
        if self.training:
            raise ValueError("switch to eval mode before encoding a patient")
        if (
            notes.ndim != 3
            or day.shape != notes.shape[:2]
            or valid.shape != day.shape
            or valid.dtype != torch.bool
            or notes.shape[-1] != len(self.center)
        ):
            raise ValueError("invalid record shapes")
        if (
            not valid.any(1).all()
            or not torch.isfinite(notes[valid]).all()
            or not torch.isfinite(day[valid]).all()
            or (day[valid] > 0).any()
        ):
            raise ValueError("empty, non-finite or post-index history")
        return self(notes, day, valid)

    def save(self, path):
        sizes = (len(self.center), self.select.out_features, self.combine[-1].out_features)
        torch.save({"version": 1, "sizes": sizes, "weights": self.state_dict()}, Path(path))

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["version"] != 1:
            raise ValueError("unrecognized encoder")
        model = cls(*checkpoint["sizes"])
        model.load_state_dict(checkpoint["weights"])
        return model.to(device).eval()
