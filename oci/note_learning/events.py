"""Reconstruct a patient from a set of irregularly dated neural observations.

A small network learns soft measurements and temporal windows jointly. No
note types or clinical concepts are supplied. Windows are continuous and
learned on the same observation scale as training.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .full_text import batches, segment_sum, statistics


@dataclass
class Observations:
    X: np.ndarray
    days: np.ndarray
    ptr: np.ndarray

    def check(self):
        if (
            self.X.ndim != 2
            or not self.X.shape[1]
            or self.days.shape != (len(self.X),)
            or self.ptr.ndim != 1
            or len(self.ptr) < 2
            or self.ptr.dtype.kind not in "iu"
            or self.ptr[0] != 0
            or self.ptr[-1] != len(self.X)
            or np.any(self.ptr[1:] < self.ptr[:-1])
            or not np.isfinite(self.days).all()
            or np.max(self.days, initial=0) > 0
            or not np.isfinite(self.X).all()
        ):
            raise ValueError("expected finite pre-index neural observations")

    @classmethod
    def concatenate(cls, blocks):
        if not blocks:
            raise ValueError("empty set")
        for b in blocks:
            b.check()
        return cls(
            np.concatenate([b.X for b in blocks]),
            np.concatenate([b.days for b in blocks]),
            np.r_[0, np.cumsum(np.concatenate([np.diff(b.ptr) for b in blocks]), dtype=np.int64)],
        )


@torch.no_grad()
def read_notes(net, store, *, limit=4096, patients=64, bf16=False, length=128):
    """Use the CNN features of every note immediately before temporal pooling."""
    if net.training or min(limit, patients, length) < 1:
        raise ValueError("use a frozen note encoder")
    sizes = store.sizes(length)
    buf = np.empty((len(store.days), 2 * net.config.dim), dtype=np.float16 if bf16 else np.float32)
    rows = np.flatnonzero(sizes > 0)
    with torch.autocast(store.device.type, dtype=torch.bfloat16, enabled=bf16):
        for ix in batches(rows, sizes, patients=patients, tiles=limit):
            batch = store.pack(ix, length)
            parts = torch.cat([net.tiles(chunk) for chunk in batch.tokens.split(limit)])
            note = segment_sum(parts, batch.segment, len(batch.days))
            v = net.window_norm(statistics(note))
            positions = np.concatenate(
                [np.arange(store.patient[j], store.patient[j + 1]) for j in ix]
            )
            buf[positions] = v.float().cpu().numpy()
    data = Observations(buf, store.days.copy(), store.patient.copy())
    data.check()
    return data


class EventStore:
    def __init__(self, data, device):
        data.check()
        self.device = torch.device(device)
        self.X = torch.as_tensor(data.X, device=device)
        self.days = torch.as_tensor(data.days, device=device, dtype=torch.float32)
        self.ptr = data.ptr.astype(np.int64)
        self.n = np.diff(self.ptr)

    def select(self, ix):
        ix = np.asarray(ix)
        if (
            ix.ndim != 1
            or not len(ix)
            or ix.dtype.kind not in "iu"
            or ix.min() < 0
            or ix.max() >= len(self.n)
            or self.n[ix].min() < 1
        ):
            raise ValueError("need one or more observations per patient")
        counts = self.n[ix]
        members = np.repeat(np.arange(len(ix)), counts)
        ids = self.ptr[ix[members]] + np.arange(len(members)) - (counts.cumsum() - counts)[members]
        rows = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        return (
            self.X.index_select(0, rows).float(),
            self.days.index_select(0, rows),
            torch.as_tensor(members, device=self.device),
            len(ix),
        )


@dataclass(frozen=True)
class EventConfig:
    inputs: int
    width: int = 128
    units: int = 96
    clocks: int = 12
    dropout: float = 0.10
    dates: bool = True

    def __post_init__(self):
        if min(self.inputs, self.units, self.width, self.clocks) < 1 or not 0 <= self.dropout < 1.0:
            raise ValueError("invalid event model")


def moments(logits, value, time, owner, n):
    """Per-person sufficient statistics of learned soft observations."""
    # Each head selects a context-dependent temporal sample. Form
    # covariances in floating point even with lower precision attention.
    weight = logits.float().clip(-9.0, 9.0).exp()
    x = value.float()
    t = time.float().expand_as(x)
    joint = torch.cat(
        [weight, weight * x, weight * t, weight * x.square(), weight * t.square(), weight * x * t],
        dim=1,
    )
    m, s, u, ss, uu, su = segment_sum(joint, owner, n).chunk(6, dim=1)
    mu = s / m
    tau = u / m
    return torch.cat(
        [
            m.log(),
            mu,
            tau,
            (ss / m - mu.square()).clamp_min(0.0),
            (uu / m - tau.square()).clamp_min(0.0),
            su / m - mu * tau,
        ],
        dim=1,
    )


class EventReader(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        # Geometrically spaced starting periods in log time. Learned
        # frequencies and phases are shared across all observations.
        self.omega = nn.Parameter(torch.logspace(-0.3, 1.2, c.clocks))
        self.phase = nn.Parameter(torch.zeros(c.clocks))
        self.events = nn.Sequential(
            nn.Linear(c.inputs + 2 * c.clocks + 1, c.width),
            nn.SiLU(),
            nn.Linear(c.width, c.width),
            nn.SiLU(),
            nn.Linear(c.width, 2 * c.units),
        )
        self.norm = nn.LayerNorm(6 * c.units)
        self.person = nn.Sequential(
            nn.Linear(6 * c.units, 2 * c.width),
            nn.SiLU(),
            nn.Linear(2 * c.width, c.width),
            nn.LayerNorm(c.width),
        )

    def forward(self, x, days, owner, n):
        t = torch.log1p(-days)[:, None] if self.config.dates else torch.zeros_like(days)[:, None]
        phase = self.omega * t + self.phase
        features = torch.cat([x, t, phase.sin(), phase.cos()], dim=1)
        logit, value = self.events(features).chunk(2, dim=-1)
        return self.person(self.norm(moments(logit, value, t, owner, n)))

    @torch.no_grad()
    def predict(self, store, batch=128):
        if self.training or batch < 1:
            raise ValueError("use a frozen event reader")
        out = np.full((len(store.n), self.config.width), np.nan, np.float32)
        rows = np.flatnonzero(store.n > 0)
        for j in range(0, len(rows), batch):
            ids = rows[j : j + batch]
            out[ids] = self(*store.select(ids)).float().cpu().numpy()
        return out


class EventTasks(nn.Module):
    def __init__(self, config, tasks):
        super().__init__()
        self.reader = EventReader(config)
        self.drop = nn.Dropout(config.dropout)
        self.heads = nn.Linear(config.width, 2 * tasks)
        nn.init.normal_(self.heads.weight, std=0.006)
        nn.init.zeros_(self.heads.bias)

    def forward(self, store, rows):
        z = self.reader(*store.select(rows))
        return self.heads(self.drop(z)).view(len(rows), 2, -1)
