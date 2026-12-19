"""Patient vectors trained by predicting independent factual trial outcomes.

The representation uses the vocabulary of the raw subword encoder.
Each input word has a frequency and a continuous temporal moment. No
clinical information extraction, outcome type or label names are used.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def moments(data, vocab):
    """All observations contribute. No temporal cutoff is learned from labels."""
    data.validate()
    if vocab < 3 or (data.tokens.size and (data.tokens.max() >= vocab or data.tokens.min() < 2)):
        raise ValueError("invalid token")
    offsets = data.ptr[data.patient]
    times = np.log1p(-data.dates.astype(np.float64))
    result = np.zeros((data.n, 2, vocab), np.float16)
    for i in range(data.n):
        start, end = data.patient[i : i + 2]
        ages = np.repeat(times[start:end], np.diff(data.ptr[start : end + 1]))
        ids = data.tokens[offsets[i] : offsets[i + 1]]
        c = np.bincount(ids, minlength=vocab)
        result[i, 0] = np.log1p(c)
        result[i, 1] = np.bincount(ids, weights=ages, minlength=vocab) / np.maximum(c, 1)
    return result


def labels(a, y, ref):
    """Two unbiased working targets after an independent affine transform."""
    if (
        y.ndim != 2
        or a.shape != y.shape
        or not np.isin(a, [0, 1]).all()
        or not np.isfinite(y).all()
        or np.ndim(ref) != 1
        or len(ref) < 2
        or len(np.unique(ref)) != len(ref)
        or np.min(ref) < 0
        or np.max(ref) >= len(y)
    ):
        raise ValueError("aligned random assignments, responses and reference required")
    loc = y[ref].mean(0, dtype=np.float64)
    sd = y[ref].std(0, dtype=np.float64)
    if sd.min() <= 1.0e-8:
        raise ValueError("constant endpoint in independent reference")
    z = ((y - loc) / sd).astype(np.float32)
    return np.stack([z, 2.0 * (2.0 * a.astype(np.float32) - 1.0) * z], axis=1)


@dataclass(frozen=True)
class Shape:
    vocab: int
    features: int = 2
    width: int = 128
    hidden: int = 256
    dropout: float = 0.24

    def __post_init__(self):
        if (
            self.vocab < 3
            or self.features not in (1, 2)
            or self.width < 2
            or self.hidden < 0
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("invalid encoder configuration")


class HistoryEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("avg", torch.zeros(config.features, config.vocab))
        self.register_buffer("scale", torch.ones_like(self.avg))
        self.drop = nn.Dropout(config.dropout)
        first = config.features * config.vocab
        if config.hidden:
            self.encoder = nn.Sequential(
                nn.Linear(first, config.hidden),
                nn.LayerNorm(config.hidden),
                nn.GELU(approximate="tanh"),
                nn.Linear(config.hidden, config.width),
            )
        else:
            self.encoder = nn.Linear(first, config.width)
        self.norm = nn.LayerNorm(config.width)

    @torch.no_grad()
    def normalize(self, train):
        if (
            train.ndim != 3
            or train.size(2) != self.config.vocab
            or train.size(1) < self.config.features
            or len(train) < 2
        ):
            raise ValueError("invalid moment matrix")
        # Accumulate over patients without copying the whole input in FP32.
        loc = torch.zeros_like(self.avg)
        sq = torch.zeros_like(loc)
        for xb in train.split(512):
            part = xb[:, : self.config.features].float()
            loc += part.sum(0)
            sq += part.square().sum(0)
        loc /= len(train)
        var = (sq / len(train) - loc.square()).clamp_min(0.0)
        if not torch.isfinite(var).all():
            raise ValueError("non-finite training moments")
        self.avg.copy_(loc)
        self.scale.copy_(torch.where(var > 1.0e-7, torch.rsqrt(var + 0.01), 0.0))

    def forward(self, x):
        x = (x[:, : self.config.features].float() - self.avg) * self.scale
        x = x.clamp(-8, 8)
        if self.training:
            x = x * self.drop(torch.ones_like(x[:, :1]))
        return self.norm(self.encoder(x.flatten(1)))

    @torch.no_grad()
    def predict(self, x, batch=512):
        if self.training or batch < 1:
            raise ValueError("activate evaluation mode before prediction")
        if x.ndim != 3 or x.shape[2] != self.config.vocab or x.shape[1] < self.config.features:
            raise ValueError("unexpected representation")
        if not np.isfinite(x).all():
            raise ValueError("non-finite input")
        out = []
        for start in range(0, len(x), batch):
            raw = x[start : start + batch]
            v = self(torch.as_tensor(raw, device=self.avg.device)).cpu().numpy()
            v[np.all(raw[:, 0] == 0, axis=-1)] = np.nan
            out.append(v)
        return np.concatenate(out)


class Multitask(nn.Module):
    """Training heads are discarded before the next cohort is read."""

    def __init__(self, config, count):
        super().__init__()
        self.patient = HistoryEncoder(config)
        self.heads = nn.Linear(config.width, 2 * count)
        nn.init.normal_(self.heads.weight, std=0.006)
        nn.init.zeros_(self.heads.bias)

    def forward(self, x):
        return self.heads(self.patient(x)).reshape(len(x), 2, -1).float()


def objective(pred, y, weight=0.5):
    if pred.shape != y.shape or pred.ndim != 3 or pred.shape[1] != 2 or weight < 0:
        raise ValueError("expected trial-specific midpoint and contrast")
    # Subtracting the constant y^2 improves numerical scale at validation.
    changes = (pred.square() - 2 * pred * y).mean((0, 2))
    return changes[0] + weight * changes[1], changes.detach()
