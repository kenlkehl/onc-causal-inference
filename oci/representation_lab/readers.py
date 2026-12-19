"""Factual-only auxiliary training of measurement and visit representations.

The estimators see no treatment, outcome or study identity at prediction time.
All operations pool within one patient's pre-index record.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from oci.longitudinal.model import EventTransformer, ModelConfig
from oci.longitudinal.multimodal_pfn import StructuredTemporalEncoder
from oci.models.htr_number_summary import ChunkNumberSummary


@dataclass(frozen=True)
class Config:
    kind: str
    width: int = 128
    targets: int = 96
    slots: int = 64
    dropout: float = 0.12


def times(days, lengths):
    """The same three clocks as the PFN, resetting deltas at patient boundaries."""
    start = np.r_[0, np.cumsum(lengths)[:-1]]
    gap = np.diff(days, prepend=days[0])
    gap[start] = 0.0
    if not np.isfinite(days).all() or (days > 0.0).any() or (gap < 0).any():
        raise ValueError("require ordered pretreatment dates")
    first = np.zeros_like(days)
    first[start] = 1
    return np.column_stack((np.log1p(-days), np.log1p(gap), first)).astype(np.float32)


class PFNReader(nn.Module):
    """PFN within-note pooling, number summary and dated note transformer.

    Use the text branch alone. Each note has one time stamp, all retained
    chunks and the exact measurement values with their masked anchor vectors.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.note_chunk_pool = nn.Linear(384, 1)
        nn.init.zeros_(self.note_chunk_pool.weight)
        nn.init.zeros_(self.note_chunk_pool.bias)
        self.note_proj = nn.Linear(384, cfg.width)
        self.summary = ChunkNumberSummary(
            hidden_dim=384, model_dim=cfg.width, num_queries=8
        )
        self.temporal = EventTransformer(
            ModelConfig(event_width=cfg.width, event_layers=2, heads=4), num_queries=1
        )

    def forward(self, b):
        dev = b.values.device
        n = len(b.days)
        fallback = torch.zeros((n, 384), device=dev)
        ns = SimpleNamespace(chunk_embs=b.chunks, chunk_note_idx=b.chunk_note)
        x = StructuredTemporalEncoder._pool_note_chunks(self, ns, n, fallback)
        # Zeroing just this stream leaves the original prose and the
        # mention locations intact. The context already had numbers masked.
        v = torch.zeros_like(b.values) if self.cfg.kind == "masked" else b.values
        y = self.summary(b.anchors, v, b.mention_note, n)
        x = self.note_proj(x) + y
        clock = times(b.days, b.lengths)
        return self.temporal(x.float(), clock.tolist(), b.lengths.tolist())[
            :, 0
        ].float()


def pool(weights, values, index, size):
    """Independent softmax for each patient and column, stable in float32."""
    a = weights.float()
    ids = index[:, None].expand_as(a)
    peak = a.new_full((size, a.shape[1]), -torch.inf)
    peak.scatter_reduce_(0, ids, a.detach(), "amax", include_self=True)
    e = (a - peak[index]).exp()
    z = e.new_zeros(peak.shape).index_add_(0, index, e)
    normal = z.clamp_min(1.0e-12)
    log_size = torch.where(z > 0, peak + normal.log(), 0.0)
    return (
        log_size,
        *(
            e.new_zeros(peak.shape).index_add_(0, index, e * x.float()) / normal
            for x in values
        ),
    )


class MomentReader(nn.Module):
    """Time-indexed soft measurement groups, fitted without measurement names.

    Weight a numerical reading by what surrounds it and when it appeared.
    Magnitudes enter separate value channels. A plain neural encoder over
    chunk embeddings can retain useful findings that contain no number.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        s = cfg.slots
        self.num = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 128), nn.GELU(), nn.Linear(128, s)
        )
        self.recency = nn.Linear(3, s, bias=False)
        self.text = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 2 * s)
        )
        self.text_time = nn.Linear(3, s, bias=False)
        self.out = nn.Sequential(
            nn.LayerNorm(11 * s),
            nn.Linear(11 * s, 384),
            nn.GELU(),
            nn.Linear(384, cfg.width),
            nn.LayerNorm(cfg.width),
        )

    def forward(self, b):
        dev = b.values.device
        clock = torch.from_numpy(times(b.days, b.lengths)).to(dev)
        row = torch.as_tensor(
            np.repeat(np.arange(len(b.lengths)), b.lengths), device=dev
        )
        i = b.mention_note.to(dev)
        day = clock[i, :1] / 6.0
        logit = self.num(b.anchors.float()) + self.recency(clock[i])
        v = b.values[:, None]
        v = v.sign() * torch.log1p(v.abs()) / 4.0
        u, m, m2, t, t2, mt = pool(
            logit, (v, v * v, day, day * day, day * v), row[i], len(b.lengths)
        )
        # Conditional covariance and variance. Roundoff can give a
        # small negative variance for a single observation.
        vv = (m2 - m * m).clamp_min(0.0)
        tv = (t2 - t * t).clamp_min(0.0)
        cv = mt - m * t
        num = torch.cat((u / 5.0, m, vv, t, tv, cv, cv / (tv + 0.015)), dim=1)
        j = b.chunk_note
        a, w = self.text(b.chunks.float()).chunk(2, dim=1)
        a = a + self.text_time(clock[j])
        l, h, h2, dt = pool(a, (w, w * w, clock[j, :1] / 6.0), row[j], len(b.lengths))
        return self.out(
            torch.cat((num, l / 5.0, h, (h2 - h * h).clamp_min(0.0), dt), dim=1)
        ).float()


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if (
            cfg.kind not in {"pfn", "masked", "moments"}
            or min(cfg.width, cfg.targets, cfg.slots) < 1
        ):
            raise ValueError("unknown reader configuration")
        self.cfg = cfg
        self.reader = MomentReader(cfg) if cfg.kind == "moments" else PFNReader(cfg)
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(cfg.width, cfg.targets, bias=False)
        )
        nn.init.normal_(self.head[-1].weight, std=0.004)

    def forward(self, data):
        return self.head(self.reader(data)).float()
