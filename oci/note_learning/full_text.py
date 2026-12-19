"""Hierarchical convolutional attention over complete dated patient records.

The window is a compute tile. Neighboring tokens across a tile boundary
remain available to the convolutions. Each token votes once, and no token
from a different note is included in the receptive field.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .records import Histories

HALO = 4


@dataclass(frozen=True)
class Architecture:
    vocab: int
    dim: int = 48
    width: int = 128
    drop: float = 0.12

    def __post_init__(self):
        if not 3 <= self.vocab <= 32768 or self.dim < 8 or self.width < 2 or not 0 <= self.drop < 1:
            raise ValueError("invalid sequence configuration")


@dataclass
class Packed:
    tokens: torch.Tensor
    segment: torch.Tensor
    owner: torch.Tensor
    days: torch.Tensor
    n: int


class SequenceStore:
    """Store the text once. No information about treatment or endpoints."""

    def __init__(self, histories: Histories, vocab: int, *, device="cpu", cache=False):
        histories.validate()
        if (
            not 3 <= vocab <= 32768
            or not len(histories.tokens)
            or histories.tokens.max() >= vocab
            or histories.tokens.min() < 2
        ):
            raise ValueError("unknown vocabulary")
        self.device = torch.device(device)
        self.ptr = histories.ptr.astype(np.int64)
        self.patient = histories.patient.astype(np.int64)
        self.days = histories.dates.astype(np.float32)
        self.cache = cache
        if cache:
            self.values = torch.as_tensor(histories.tokens.astype(np.int16), device=self.device)
        else:
            self.values = histories.tokens

    def sizes(self, length):
        if length < 1:
            raise ValueError("positive tile size required")
        n = (np.diff(self.ptr) + length - 1) // length
        return np.diff(np.r_[0, n.cumsum()][self.patient])

    def pack(self, rows, length=128):
        rows = np.asarray(rows)
        if (
            rows.ndim != 1
            or not len(rows)
            or rows.dtype.kind not in "iu"
            or rows.min() < 0
            or rows.max() >= len(self.patient) - 1
            or length < 1
        ):
            raise ValueError("invalid patient rows")
        counts = self.patient[rows + 1] - self.patient[rows]
        if np.any(counts == 0):
            raise ValueError("no observations for a requested patient")
        owner = np.repeat(np.arange(len(rows)), counts)
        docs = self.patient[rows[owner]] + np.arange(len(owner)) - (counts.cumsum() - counts)[owner]
        starts = self.ptr[docs]
        ends = self.ptr[docs + 1]
        n = (ends - starts + length - 1) // length
        segment = np.repeat(np.arange(len(docs)), n)
        index = np.arange(len(segment)) - (n.cumsum() - n)[segment]
        begin = starts[segment]
        end = ends[segment]
        first = begin + index * length
        device = self.device
        if self.cache:
            blocks = torch.as_tensor(np.stack([first, begin, end]), device=device)
            ix = blocks[0, :, None] + torch.arange(-HALO, length + HALO, device=device)
            valid = (ix >= blocks[1, :, None]) & (ix < blocks[2, :, None])
            ids = self.values[torch.where(valid, ix, 0)].int().masked_fill_(~valid, 0)
        else:
            ix = first[:, None] + np.arange(-HALO, length + HALO)
            valid = (ix >= begin[:, None]) & (ix < end[:, None])
            ids = np.where(valid, self.values[np.where(valid, ix, 0)], 0)
            ids = torch.as_tensor(ids.astype(np.int32), device=device)
        return Packed(
            ids,
            torch.as_tensor(segment, device=device),
            torch.as_tensor(owner, device=device),
            torch.as_tensor(self.days[docs], device=device),
            len(rows),
        )


def batches(order, sizes, *, patients=32, tiles=6400):
    """Keep each whole patient in exactly one batch."""
    if tiles < 1 or patients < 1:
        raise ValueError("positive limits required")
    buf = []
    total = 0
    for idx in order:
        if sizes[idx] <= 0:
            raise ValueError("empty patient")
        if buf and (total + sizes[idx] > tiles or len(buf) == patients):
            yield np.asarray(buf)
            buf = []
            total = 0
        total += sizes[idx]
        buf.append(idx)
    if buf:
        yield np.asarray(buf)


def segment_sum(x, ids, rows):
    # Accumulate long lists in FP32 even when the token reader uses BF16.
    return torch.zeros((rows, x.shape[1]), dtype=torch.float32, device=x.device).index_add_(
        0, ids, x.float()
    )


def statistics(sums):
    total, moment = sums.chunk(2, dim=-1)
    norm = total.clamp_min(1.0e-12)
    return torch.cat([moment / norm, norm.log()], dim=-1)


class Convolution(nn.Module):
    """A local sequence operation with four neighbors on each side."""

    def __init__(self, d):
        super().__init__()
        self.first = nn.Conv2d(d, d, (1, 5), padding=0)
        self.second = nn.Conv2d(d, d, (1, 5), padding=0)
        self.mix = nn.Linear(d, d)
        self.read = nn.Linear(d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, valid):
        # x has channels last in memory. A single row contains a complete
        # tile plus enough context to compute its boundary responses.
        z = x.permute(0, 2, 1).unsqueeze(2)
        z = F.gelu(self.first(z), approximate="tanh")
        z = self.second(z).squeeze(2).transpose(1, 2)
        center = x[:, HALO:-HALO]
        z = self.norm(z + self.mix(center))
        logits, value = self.read(z).chunk(2, -1)
        weight = logits.clamp(-9.0, 9.0).exp()
        weight = weight * valid[:, HALO:-HALO, None]
        a = weight.sum(1, dtype=torch.float32)
        b = (weight * value).sum(1, dtype=torch.float32)
        return torch.cat([a, b], dim=1)


class FullReader(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        d = c.dim
        self.tokens = nn.Embedding(c.vocab, d, padding_idx=0)
        self.local = Convolution(d)
        self.window_norm = nn.LayerNorm(2 * d)
        self.notes = nn.Sequential(
            nn.Linear(2 * d + 1, 2 * d), nn.SiLU(), nn.Linear(2 * d, 2 * c.width)
        )
        self.patient = nn.Sequential(
            nn.LayerNorm(2 * c.width), nn.Linear(2 * c.width, c.width), nn.LayerNorm(c.width)
        )

    def tiles(self, ids):
        return self.local(self.tokens(ids), ids.ne(0))

    def forward(self, batch, limit=None):
        if limit is None:
            summed = self.tiles(batch.tokens)
        else:
            if limit < 1:
                raise ValueError("positive maximum number of tiles required")
            summed = torch.cat([self.tiles(ids) for ids in batch.tokens.split(limit)])
        by_note = segment_sum(summed, batch.segment, len(batch.days))
        features = self.window_norm(statistics(by_note))
        clock = torch.log1p(-batch.days)[:, None]
        logits, values = self.notes(torch.cat([features, clock], dim=1)).float().chunk(2, dim=-1)
        weight = logits.clamp(-9.0, 9.0).exp()
        by_patient = segment_sum(torch.cat([weight, weight * values], dim=-1), batch.owner, batch.n)
        return self.patient(statistics(by_patient))

    @torch.no_grad()
    def predict(self, store, *, rows=None, length=128, limit=1024, patients=24, bf16=False):
        if self.training or limit < 1:
            raise ValueError("need an evaluation-mode reader and a positive batch limit")
        sizes = store.sizes(length)
        if rows is None:
            rows = np.arange(len(sizes))
        out = np.full((len(rows), self.config.width), np.nan, dtype=np.float32)
        eligible = np.flatnonzero(sizes[rows] > 0)
        with torch.autocast(store.device.type, dtype=torch.bfloat16, enabled=bf16):
            for ix in batches(eligible, sizes[rows], patients=patients, tiles=2 * limit):
                batch = store.pack(np.asarray(rows)[ix], length)
                out[ix] = self(batch, limit=limit).float().cpu().numpy()
        return out


class OutcomeReader(nn.Module):
    def __init__(self, config, tasks):
        super().__init__()
        self.reader = FullReader(config)
        self.drop = nn.Dropout(config.drop)
        self.heads = nn.Linear(config.width, 2 * tasks)
        nn.init.normal_(self.heads.weight, std=0.006)
        nn.init.zeros_(self.heads.bias)

    def forward(self, batch, limit=None):
        z = self.drop(self.reader(batch, limit))
        return self.heads(z).float().reshape(batch.n, 2, -1)
