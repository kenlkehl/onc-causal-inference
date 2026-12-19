"""Use trial-trained attention to combine related language measurements."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .context import INPUT


@dataclass(frozen=True)
class Config:
    width: int = 32
    heads: int = 4
    limit: float = 0.75
    dropout: float = 0.08


def quadratic(c, v):
    return ((c @ v.unsqueeze(-1)).squeeze(-1) * v).sum(-1)


def align(b, cov, limit):
    """Move at most arctan(limit) away from the central coordinate.

    A direction with perfect collinearity adds no information. Keeping a
    positive denominator in that case is also important for gradients.
    """
    a = torch.zeros_like(b)
    a[:, 0] = 1.0
    proj = (cov[:, 0] * b).sum(-1, keepdim=True) / cov[:, 0, 0:1].clamp_min(1.0e-6)
    innovation = b - proj * a
    v = quadratic(cov, innovation).clamp_min(0.0)
    raw = a + innovation * (limit / (v + limit**2).sqrt())[:, None]
    return raw / torch.sqrt(quadratic(cov, raw).clamp_min(1.0e-6))[:, None]


class Axis(nn.Module):
    def __init__(self, config=None):
        config = config or Config()
        super().__init__()
        d, h = config.width, config.heads
        if min(d, h) < 1 or not 0 < config.limit <= 2 or not 0 <= config.dropout < 1:
            raise ValueError("invalid graph model")
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(INPUT, d), nn.SiLU(), nn.Dropout(config.dropout), nn.Linear(d, d)
        )
        # The first node defines the anchor. Other nodes have no fixed
        # positions. Aggregate one message along the covariance graph.
        self.message = nn.Sequential(
            nn.Linear(d * 3, d), nn.SiLU(), nn.Dropout(config.dropout), nn.Linear(d, h * 2)
        )
        self.size = nn.Linear(d, h)
        nn.init.zeros_(self.size.bias)

    def forward(self, features, corr):
        if (
            features.ndim != 3
            or features.shape[-1] != INPUT
            or corr.shape != (*features.shape[:2], features.size(1))
            or features.size(1) < 2
        ):
            raise ValueError("expected neighborhoods of at least two units")
        x = self.encoder(features)
        anchor = x[:, :1].expand_as(x)
        pooled = (corr @ x) / corr.abs().sum(-1, keepdim=True).clamp_min(1.0)
        logits, val = self.message(torch.cat((x, anchor, pooled), -1)[:, 1:]).chunk(2, -1)
        # Positive attention can be offset by learned negative values.
        importance = torch.softmax(logits, 1) * torch.tanh(val)
        scale = 2 * torch.tanh(self.size(x[:, 0]))
        b = (importance * scale[:, None, :]).sum(-1)
        weights = torch.cat([b.new_zeros((len(b), 1)), b], 1)
        return align(weights, corr, self.config.limit)

    def record(self, info):
        return {"config": asdict(self.config), "info": info, "weights": self.state_dict()}

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        f = cls(Config(**checkpoint["config"]))
        f.load_state_dict(checkpoint["weights"], strict=True)
        return f.to(device).eval(), checkpoint["info"]


def value(weights, moments):
    """Factual alignment of variance-normalized directions for both tasks."""
    if moments.shape != (len(weights), 2, weights.shape[1], weights.shape[1]):
        raise ValueError("unexpected randomized moments")
    return quadratic(moments, weights[:, None, :])
