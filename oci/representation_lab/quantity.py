"""Attend to numerical measurements using learned context and dates.

No clinical labels, record codes, treatment, outcomes or absolute calendar
identifiers enter the representation. Only the extra scalar channel is
disabled in the ablation. Account for records without any parsed amounts.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .readers import pool


class Store:
    def __init__(self, windows, vocabulary, device):
        windows.validate(vocabulary)
        self.words = torch.as_tensor(windows.words, dtype=torch.int16, device=device)
        self.day = torch.as_tensor(windows.day, dtype=torch.float32, device=device)
        self.amount = torch.as_tensor(
            windows.amount, dtype=torch.float32, device=device
        )
        self.offset = windows.patient.astype(np.int64)
        self.device = torch.device(device)

    def batch(self, rows):
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not len(rows)
            or rows.min() < 0
            or rows.max() >= len(self.offset) - 1
        ):
            raise ValueError("invalid window batch")
        starts = self.offset[rows]
        lengths = self.offset[rows + 1] - starts
        prefix = np.cumsum(lengths) - lengths
        owner = torch.as_tensor(
            np.repeat(np.arange(len(starts)), lengths), device=self.device
        )
        shifts = torch.as_tensor(starts - prefix, device=self.device)
        ix = torch.arange(len(owner), device=self.device) + shifts.index_select(
            0, owner
        )
        return (
            self.words.index_select(0, ix).int(),
            self.amount.index_select(0, ix),
            self.day.index_select(0, ix),
            owner,
            len(starts),
        )


@dataclass(frozen=True)
class Shape:
    vocab: int
    numeric: bool
    dim: int = 48
    radius: int = 6
    slots: int = 64
    width: int = 128
    targets: int = 96
    drop: float = 0.12


def readings(amount, day, numeric):
    # For a multi-digit value the surrounding words are already independent
    # of how many pieces the tokenization required.
    a = torch.log1p(amount if numeric else torch.zeros_like(amount))
    t = torch.log1p(-day) / 6.0
    f = torch.stack(
        [a / 4.0, (a * 2).sin(), (a * 2).cos(), (a * 8).sin(), (a * 8).cos()], dim=1
    )
    return f, t[:, None]


class Quantities(nn.Module):
    def __init__(self, s):
        super().__init__()
        if (
            not 3 <= s.vocab <= 32768
            or min(s.dim, s.radius, s.slots, s.width, s.targets) < 1
            or not 0 <= s.drop < 1
            or type(s.numeric) is not bool
        ):
            raise ValueError("invalid quantity reader")
        self.config = s
        self.tokens = nn.Embedding(s.vocab, s.dim, padding_idx=0)
        self.meaning = nn.Sequential(
            nn.Linear(2 * s.radius * s.dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 2 * s.slots),
        )
        self.clock = nn.Linear(2, s.slots, bias=False)
        self.values = nn.Sequential(
            nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, s.slots, bias=False)
        )
        self.patient = nn.Sequential(
            nn.LayerNorm(13 * s.slots),
            nn.Linear(13 * s.slots, 384),
            nn.SiLU(),
            nn.Linear(384, s.width),
            nn.LayerNorm(s.width),
        )

    def initialize(self, embedding):
        if (
            self.tokens.weight.shape != embedding.shape
            or not torch.isfinite(embedding).all()
        ):
            raise ValueError("unexpected starting embeddings")
        with torch.no_grad():
            self.tokens.weight.copy_(embedding)
            self.tokens.weight[0].zero_()

    def forward(self, b):
        words, amount, day, owner, n = b
        inputs = self.tokens(words).flatten(1)
        keys, reading = self.meaning(inputs).float().chunk(2, -1)
        f, t = readings(amount, day, self.config.numeric)
        clock = self.clock(torch.column_stack((t, t.square()))).float()
        weights = keys + clock
        h = reading + self.values(f).float()
        v, lo, lc, hi, hc = f.split(1, dim=1)
        z, m, m2, recent, t2, c, r, r2, u, b1, b2, b3 = pool(
            weights, (v, v * v, t, t * t, t * v, h, h * h, lo, lc, hi, hc), owner, n
        )
        disp = (m2 - m * m).clamp_min(0)
        variation = (t2 - recent * recent).clamp_min(0)
        slope = (c - m * recent) / (variation + 0.015)
        spread = (r2 - r * r).clamp_min(0)
        state = torch.cat(
            (z / 5.0, m, disp, recent, variation, c, slope, r, spread, u, b1, b2, b3), 1
        )
        return self.patient(state).float()


class Supervised(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.reader = Quantities(s)
        self.head = nn.Sequential(
            nn.Dropout(s.drop), nn.Linear(s.width, s.targets, bias=False)
        )
        nn.init.normal_(self.head[-1].weight, std=0.004)

    def forward(self, b):
        return self.head(self.reader(b)).float()


@torch.no_grad()
def predict(reader, store, indices, batch):
    if reader.training or batch < 1 or not len(indices):
        raise ValueError("need a frozen reader and at least one patient")
    out = torch.cat(
        [
            reader(store.batch(indices[i : i + batch]))
            for i in range(0, len(indices), batch)
        ]
    )
    if not torch.isfinite(out).all():
        raise ValueError("invalid patient features")
    return out
