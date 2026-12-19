"""Learning patient similarity without a list of characteristics.

One model is shared across entire study vocabularies. Its input for a
subword includes empirical distributions of how often and when it is
used in this study. Its supervision consists entirely of factual outcomes
from independent fair randomization in auxiliary patients.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

BINS = 24


def centered(g):
    """Off-diagonal U-centering. Remove any additive row and column terms."""
    n = len(g)
    if g.ndim != 2 or g.shape[1] != n or n < 4:
        raise ValueError("need a square matrix for at least four patients")
    g = g - torch.diag_embed(torch.diagonal(g))
    r = g.sum(1) / (n - 2)
    value = g - r[None, :] - r[:, None] + r.sum() / (n - 1)
    return value - torch.diag_embed(torch.diagonal(value))


def align(x, target):
    """Cosine of centered off-diagonal similarities, including neither diagonal."""
    if x.ndim != 2 or len(target) != len(x) or target.ndim != 2:
        raise ValueError("unaligned study and response matrices")
    gx = centered((x @ x.T).float())
    gy = centered((target @ target.T).float())
    return F.cosine_similarity(gx.flatten(), gy.flatten(), dim=0, eps=1.0e-8)


def trial_targets(a, y, ref):
    """Reference location and scale computed on other auxiliary patients."""
    if (
        a.ndim != 2
        or a.shape != y.shape
        or ref.ndim != 2
        or ref.size(1) != y.size(1)
        or len(ref) < 2
        or not torch.isfinite(y).all()
        or not torch.isfinite(ref).all()
        or not ((a == 0) | (a == 1)).all()
    ):
        raise ValueError("expected an observed randomized panel and reference")
    sd = ref.std(0, correction=0)
    if torch.min(sd) <= 1.0e-7:
        raise ValueError("zero response variance")
    r = (y - ref.mean(0)) / sd
    return torch.cat((r, (2 * a.float() - 1) * r), 1)


@dataclass(frozen=True)
class SimilarityConfig:
    vocab: int
    dim: int = 48
    identity: bool = False
    dropout: float = 0.1
    novelty: bool = False

    def __post_init__(self):
        if self.vocab < 3 or self.dim < 4 or not 0 <= self.dropout < 1:
            raise ValueError("invalid language kernel settings")


class Similarity(nn.Module):
    """Choose a weight and linear measurement in each local subword."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        d = c.dim
        extra = 0
        if c.identity:
            self.tokens = nn.Embedding(c.vocab, d, padding_idx=0)
            extra = d
        self.block = nn.Sequential(
            nn.Linear(2 * BINS + 1 + extra + 3 * int(c.novelty), d),
            nn.SiLU(),
            nn.Dropout(c.dropout),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 4),
        )
        nn.init.normal_(self.block[-1].weight, std=0.015)
        with torch.no_grad():
            self.block[-1].bias.copy_(torch.tensor([0.0, 1.0, 0.0, 0.0]))

    def forward(self, profile, units, active):
        base = profile[:, -1] if self.config.novelty else 0.0
        if self.config.identity:
            words = self.tokens(units)
            emb = words.sum(1) / units.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
            profile = torch.cat((profile, emb), 1)
        u = self.block(profile).float()
        s = F.normalize(u[:, 1:], dim=1, eps=1.0e-5)
        log_weight = u[:, 0].clamp(-10.0, 10.0) + base
        # Work in log space. A term constant in context cannot supply
        # information. Always use the same weights on new patients.
        offset = log_weight.masked_fill(~active, -1.0e5).logsumexp(0)
        coef = ((log_weight - offset).clamp(-25.0, 0.0) * 0.5).exp() * active
        return s * coef[:, None]


def histogram(x, keep, scale):
    buckets = (x * scale).long().clamp_(0, BINS - 1)
    a = x.new_zeros((BINS, x.size(1))).scatter_add_(0, buckets, keep)
    freq = a / keep.sum(0).clamp_min(1)
    return freq.T.sqrt()


def channels(x, mu):
    a = x[:, :, 0]
    hit = (a > 0).float()
    age = (x[:, :, 1] - mu) * hit
    return torch.stack([a, hit, age], -1)


@dataclass
class Statistics:
    age: torch.Tensor
    location: torch.Tensor
    scale: torch.Tensor
    profile: torch.Tensor
    active: torch.Tensor

    @classmethod
    def fit(cls, train, units, reference=None):
        if (
            train.ndim != 3
            or train.size(2) != 2
            or len(train) < 2
            or units.ndim != 2
            or units.size(0) != train.size(1)
            or not torch.isfinite(train).all()
            or train.min() < 0
        ):
            raise ValueError("expected complete token counts and ages")
        x = train.float()
        hit = (x[:, :, 0] > 0).float()
        mu = (x[:, :, 1] * hit).sum(0) / hit.sum(0).clamp_min(1.0)
        z = channels(x, mu)
        variance, loc = torch.var_mean(z, 0, correction=0)
        scale = (variance + 1.0e-3).rsqrt()
        active = variance.max(-1).values > 1.0e-8
        if not active.any():
            raise ValueError("no variation across context patients")
        length = units.ne(0).sum(1, keepdim=True).float().log1p()
        shape = histogram(x[:, :, 0], torch.ones_like(hit), 4.0)
        time = histogram(x[:, :, 1], hit, 2.5)
        profile = torch.cat([shape, time, length], 1)
        if reference is not None:
            if (
                reference.shape != (len(units), 2)
                or not torch.isfinite(reference).all()
                or reference.min() < 0
            ):
                raise ValueError("invalid background statistics")
            mean, spread = reference.unbind(-1)
            logvar = (spread + 0.01).log()
            contrast = (variance[:, 0] + 0.001).log() - logvar
            profile = torch.cat(
                [profile, mean[:, None], logvar[:, None], contrast[:, None]], dim=-1
            )
        return cls(mu, loc, scale, profile, active)

    def apply(self, raw):
        values = channels(raw.float(), self.age)
        return (values - self.location) * self.scale


@dataclass
class FittedLanguage:
    """Context-only estimates. A new patient cannot change them."""

    statistics: Statistics
    coefficients: torch.Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, model, train, units, reference=None):
        if model.training:
            raise ValueError("need a frozen language model")
        if model.config.novelty != (reference is not None):
            raise ValueError("the reference must match this fitted network")
        stats = Statistics.fit(train, units, reference)
        w = model(stats.profile, units, stats.active)
        return cls(stats, w)

    @torch.no_grad()
    def transform(self, x, batch=256):
        if batch < 1 or not len(x) or not torch.isfinite(x).all() or x.min() < 0:
            raise ValueError("invalid query records")
        out = []
        for values in x.split(batch):
            z = self.statistics.apply(values)
            out.append((z * self.coefficients).sum(-1))
        return torch.cat(out)
