"""Amortize the prior and noise calibration of a sum of single effects.

Each update reallocates one component over the candidate terms, possible
two-arm coefficient patterns, and the null. Normal observation likelihoods
are a working approximation. This is an optimization architecture, not a
guarantee of calibrated posterior probabilities or confidence intervals.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .network import Learner, asinh, difference, dot, mlp, mul, pooling, stats


@dataclass(frozen=True)
class Architecture:
    components: int = 8
    steps: int = 3
    width: int = 32
    refine: bool = False
    truncate: bool = False

    def __post_init__(self):
        if min(self.components, self.steps, self.width) < 1:
            raise ValueError("positive width and step counts required")


DEFAULT = Architecture()


def components():
    """Rows contain the two variances, covariance and log prior weight."""
    priors = []
    mapping = []
    for size in (0.052, 0.165, 0.46):
        k = size * size
        for j, (a, b, c, m) in enumerate(
            (
                (k, k, k, 0.66),
                (k, 0.0, 0.0, 0.055),
                (0.0, k, 0.0, 0.055),
                (0.25 * k, 0.25 * k, -0.25 * k, 0.08),
                (k + 0.0025, k + 0.0025, k - 0.0025, 0.08),
                (k + 0.0196, k + 0.0196, k - 0.0196, 0.07),
            )
        ):
            priors.append([a, b, c, math.log(m / 3)])
            mapping.append([0, 1, 1, 2, 3, 3][j])
    return torch.tensor(priors), torch.tensor(mapping)


def coefficients(prior, precision, log_weight):
    """Covariance of a two-dimensional Gaussian under diagonal precision.

    Uses (I + V J)^(-1)V, valid with rank-one or singular priors V. The
    term dimension precedes the finite mixture dimension in every tensor.
    """
    v0, v1, c, base = prior.unbind(1)
    p, q = precision.unbind(1)
    p, q = p.unsqueeze(-1), q.unsqueeze(-1)
    minor = (v0 * v1 - c * c).clamp_min(0.0)
    det = 1.0 + p * v0 + q * v1 + p * q * minor
    return (
        (v0 + q * minor) / det,
        (v1 + p * minor) / det,
        c / det,
        base + log_weight - 0.5 * det.log(),
    )


def update(post, score):
    """One fully normalized update. The final softmax item is the null."""
    a, b, c, bias = post
    l, r = score.unbind(1)
    l, r = l.unsqueeze(-1), r.unsqueeze(-1)
    first = a * l + c * r
    second = c * l + b * r
    logits = bias + 0.5 * (first * l + second * r)
    weights = torch.nn.functional.pad(logits.flatten(1), (0, 1)).softmax(-1)
    mass = weights[:, :-1].reshape_as(logits)
    slopes = torch.stack([dot(mass, first), dot(mass, second)], 1)
    return slopes, 1 - weights[:, -1]


class Components(Learner):
    def __init__(self, config=DEFAULT):
        nn.Module.__init__(self)
        self.config = config
        v, ids = components()
        self.register_buffer("prior", v)
        self.register_buffer("pattern", ids)
        w = config.width
        self.token = nn.Sequential(nn.Linear(29 + 6, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.mode = mlp(3 * w, w, 6)
        self.adjust = mlp(2 * w + 15 + 8, w, 3)

    def forward(self, c):
        n, v, d, g, u, ok, mu, imb, stable, summaries, raw, search = stats(c)
        n = n[:, :, None]
        # A rough marginal estimate helps adjust for covariate imbalance
        # and differences in residual variability across terms.
        p = n / v[:, :, None]
        info = p * d
        scores = p * u
        zm = scores.sum(1) / info.sum(1).sqrt()
        zd = difference(u / d) / (1 / info).sum(1).sqrt()
        additional = torch.stack(
            [
                asinh(zm.abs()),
                asinh(zd.abs()),
                asinh(zd * imb),
                asinh(zm * imb * raw[:, None]),
                asinh(zm * zd * difference(info) / info.sum(1)),
                asinh((scores / info.sqrt()).abs().amin(1)),
            ],
            2,
        )
        x = self.token(torch.cat([stable, additional], 2))
        model = pooling(x, ok)
        prediction = self.mode(torch.cat((x, model[:, None].expand(-1, x.size(1), -1)), 2))
        # Coefficients calibrate study-specific odds, relative odds of
        # response patterns, and precision. Unknown masses stay finite.
        logits = 4 * torch.tanh(prediction[:, :, :4] * 0.25)
        cost = -search.clamp_min(0) - math.log(4.0)
        adjustment = imb.abs() - (2 * search.clamp_min(0) + 2).sqrt()
        cost = cost + 0.50 * adjustment.clamp(0, 5)
        relative = logits.index_select(2, self.pattern)
        prior = (relative + cost[:, :, None]).masked_fill(~ok[:, :, None], -torch.inf)
        leverage = 0.80 + 0.42 * torch.tanh(prediction[:, :, 4])
        phi = 0.30 * torch.tanh(prediction[:, :, 5])
        dispersion = (c["robust"] / (d * v[:, :, None])).clamp(0.4, 3.0)
        modulation = leverage[:, None] * torch.exp(phi[:, None] * dispersion.log())
        b = torch.zeros_like(u)
        parts = [torch.zeros_like(u) for _ in range(self.config.components)]
        hit = 0.0
        # Simultaneous series updates across studies, cyclic across components.
        for pass_no in range(self.config.steps):
            if pass_no and self.config.truncate:
                b = b.detach()
                parts = [z.detach() for z in parts]
            noise = (v - dot(b, 2 * u - mul(g, b))).clamp_min(0.055)
            noise = noise.maximum(0.27 * noise.mean(1, keepdim=True))
            eff = n * modulation / noise[:, :, None]
            post = coefficients(self.prior, eff * g.diagonal(dim1=-2, dim2=-1).clamp_min(0), prior)
            hit = 0.0
            for k in range(self.config.components):
                other = b - parts[k]
                score = eff * (u - mul(g, other))
                slopes, mass = update(post, score)
                parts[k] = slopes
                b = other + slopes
                hit = hit + mass

        # Differentiate between variation captured by the available terms
        # and uncertainty in the marginal arm means.
        uncertainty = noise / n.squeeze(-1)
        avg = dot(b, mu)
        contrast = difference(c["level"] - avg)
        z = contrast / uncertainty.sum(1).sqrt()
        disp = difference(b)
        spread = dot(disp, mul(g.mean(1), disp)).clamp_min(0)
        details = torch.stack(
            [
                contrast.abs(),
                asinh(z.abs()),
                contrast * raw,
                (raw - contrast).abs(),
                hit / self.config.components,
                spread,
                noise.mean(1),
                noise.amin(1),
            ],
            1,
        )
        l, m, h = self.adjust(torch.cat([model, summaries, details], 1)).unbind(1)
        common = b.mean(1) * (1 + 0.3 * torch.tanh(m)[:, None])
        change = 0.5 * disp * (1 + 0.5 * torch.tanh(h)[:, None])
        b = torch.stack([common - change, common + change], 1)
        level = c["level"] - dot(b, mu)
        keep = torch.sigmoid(l + (0.65 * z.abs() - 0.35).clamp_max(4.0))
        shifts = torch.stack([uncertainty[:, 0], -uncertainty[:, 1]], 1) / uncertainty.sum(
            1, keepdim=True
        )
        return level + shifts * ((1 - keep) * difference(level))[:, None], b
