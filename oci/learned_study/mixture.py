"""Two-dimensional conditional mixtures for whole-study response learning.

A term can have an effect on either or both arms. Score those alternatives
in the same two-dimensional conditional likelihood. Replace the mixture
by a Gaussian penalty preserving its conditional mean and solve all terms
together. This agrees with the exact mixture mean for a block-diagonal
likelihood and fixed mixture weights and scale. With correlated terms the
iterations exchange approximate information.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .coupling import system
from .network import Learner, asinh, dot, mlp, mul, pooling, stats


@dataclass(frozen=True)
class Architecture:
    steps: int = 3
    width: int = 48
    refine: bool = True
    truncate: bool = False
    paired_mixture: bool = True

    def __post_init__(self):
        if self.steps < 1 or self.width < 4 or not self.paired_mixture:
            raise ValueError("invalid conditional mixture configuration")


def inverse(p):
    """2 by 2 symmetric matrices stored as two diagonals then the cross term."""
    a, b, c = p.unbind(-1)
    det = a * b - c.square()
    return torch.stack([b, a, -c], -1) / det[..., None], det


def expand(d):
    """Install 2 by 2 blocks in midpoint-major order."""
    u, v, w = d.unbind(-1)
    u, v, w = map(torch.diag_embed, (u, v, w))
    return torch.cat((torch.cat((u, w), -1), torch.cat((w, v), -1)), -2)


def diagonal(h):
    d = h.size(-1) // 2
    return torch.stack(
        (
            h[:, :d, :d].diagonal(dim1=-2, dim2=-1),
            h[:, d:, d:].diagonal(dim1=-2, dim2=-1),
            h[:, :d, d:].diagonal(dim1=-2, dim2=-1),
        ),
        dim=-1,
    )


def action(matrix, x):
    u, v, w = matrix.unbind(-1)
    x0, x1 = x.chunk(2, -1)
    return torch.cat((x0 * u + x1 * w, x0 * w + x1 * v), -1)


def update(k, score, precision, *, last=False):
    """Joint posterior mean and marginalized two-arm likelihood per term."""
    b = k + expand(precision)
    l, fail = torch.linalg.cholesky_ex(b)
    y = score.unsqueeze(-1)
    if last:
        right = torch.linalg.solve_triangular(l, y, upper=False)
        mean = torch.linalg.solve_triangular(l.transpose(-2, -1), right, upper=True)
    else:
        ident = torch.eye(l.size(-1), device=l.device, dtype=l.dtype)
        inv = torch.linalg.solve_triangular(l, ident.expand_as(l), upper=False)
        mean = inv.transpose(-2, -1) @ (inv @ y)
    mean = mean.squeeze(-1).masked_fill(fail[:, None] != 0, float("nan"))
    if last:
        return mean, None, None
    s, t = inv.chunk(2, dim=2)
    blocks = torch.stack(
        [
            dot(s.transpose(1, 2), s.transpose(1, 2)),
            dot(t.transpose(1, 2), t.transpose(1, 2)),
            (s * t).sum(1),
        ],
        2,
    )
    post, _ = inverse(blocks)
    return mean, action(post, mean), post - precision


def catalog():
    """Covariances of midpoint and half difference in standardized units."""
    banks = []
    patterns = []
    for width in (0.045, 0.145, 0.44):
        k = width**2
        for j, (scale, mass) in enumerate(
            (
                ((k, 0.0, 0.0), 0.68),  # common
                ((0.0, 0.25 * k, 0.0), 0.075),  # opposing
                ((0.25 * k, 0.25 * k, -0.25 * k), 0.06),  # first arm
                ((0.25 * k, 0.25 * k, 0.25 * k), 0.06),  # second arm
                ((k, 0.06 * k, 0.0), 0.125),  # related
            )
        ):
            banks.append([*scale, math.log(mass / 3)])
            patterns.append([0, 1, 2, 2, 3][j])
    banks.append([0.0, 0.0, 0.0, 0.0])
    patterns.append(4)
    return torch.tensor(banks), torch.tensor(patterns)


def variances(catalog, scale):
    """Positive matrices for every mode. The null is a narrow ridge prior."""
    # Scale all modes of a given size equally, preserving rank-one
    # directions even if the likelihood has very high precision.
    template = catalog[:, :3]
    trace = template[:, :2].sum(-1)
    factor = scale.square()[..., None]
    factor = factor / (1.0 + factor * trace / 96.0)
    return factor[..., None] * template + template.new_tensor([0.005, 0.005, 0.0])


def local(info, score, cov, log_prior, temperature, noise):
    """A Gaussian penalty reproducing the local model-averaged mean.

    info and score describe the joint likelihood after integrating all
    other terms. Within each mode, posterior covariance equals noise
    times gain, and posterior mean is gain times score. The weighted
    gain therefore matches the posterior mean exactly for this score.
    """
    prec, volume = inverse(cov)
    gain, energy = inverse(info[:, :, None] + prec)
    a, b, c = gain.unbind(-1)
    u, v = (z[..., None] for z in score.chunk(2, dim=1))
    shift = a * u.square() + b * v.square() + 2 * c * u * v
    evidence = 0.5 * (shift / noise[:, None, None] - (volume * energy).log())
    weights = torch.softmax(log_prior + temperature[..., None] * evidence, dim=-1)
    combined = (weights[..., None] * gain).sum(-2)
    fixed, _ = inverse(combined)
    return fixed - info, weights


DEFAULT = Architecture()


class Paired(Learner):
    def __init__(self, config=DEFAULT):
        nn.Module.__init__(self)
        self.config = config
        w = config.width
        priors, patterns = catalog()
        self.register_buffer("catalog", priors)
        self.register_buffer("patterns", patterns)
        self.encode = nn.Sequential(nn.Linear(29 + 18, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.gates = mlp(3 * w, w, 5)
        self.offset = mlp(2 * w + 15 + 8, w, 1)

    def forward(self, c):
        n, v, d, g, u, ok, mu, imb, stable, global_features, raw, logm = stats(c)
        k, a, scale = system(n, v, d, g, u)
        s = scale[:, : u.size(-1)]
        cov = variances(self.catalog, s)
        info = diagonal(k)
        q = a
        m0, h0 = q.chunk(2, dim=1)
        noise = torch.ones_like(raw)
        past = torch.zeros_like(a)
        for turn in range(self.config.steps):
            jm, jh, jx = info.unbind(-1)
            zm, zh = (
                z / (r.clamp_min(0.01) * noise[:, None]).sqrt()
                for z, r in zip(q.chunk(2, dim=1), (jm, jh), strict=True)
            )
            oldm, oldh = past.chunk(2, dim=1)
            t = turn / max(self.config.steps - 1, 1)
            feats = torch.stack(
                [
                    asinh(m0.abs()),
                    asinh(h0.abs()),
                    asinh(zm.abs()),
                    asinh(zh.abs()),
                    asinh(zm * zh * jx),
                    asinh(zh * imb),
                    asinh(zm * imb * raw[:, None]),
                    asinh(zm * m0),
                    asinh(zh * h0),
                    jm,
                    jh,
                    jx.abs(),
                    asinh(oldm.abs()),
                    asinh(oldh.abs()),
                    asinh(zm * oldm),
                    asinh(zh * oldh),
                    noise.log()[:, None].expand_as(logm),
                    torch.full_like(logm, t),
                ],
                2,
            )
            tokens = self.encode(torch.cat((stable, feats), 2))
            pool = pooling(tokens, ok)
            bias = self.gates(torch.cat((tokens, pool[:, None].expand(-1, logm.size(1), -1)), 2))
            odds = (bias[:, :, :4] - logm.clamp_min(0)[..., None]).masked_fill(
                ~ok[..., None], -60.0
            )
            offsets = torch.cat((odds, torch.zeros_like(logm[..., None])), 2)
            # Paired directions have identical odds under an exchange
            # of treatment arms. A temperature of one gives the ordinary
            # working marginal likelihood before learning.
            log_prior = offsets.index_select(2, self.patterns) + self.catalog[:, 3]
            temperature = 2 * torch.sigmoid(bias[:, :, 4])
            reg, _ = local(info, q, cov, log_prior, temperature, noise)
            last = turn + 1 == self.config.steps
            past, q, info = update(k, a, reg, last=last)
            if not last and self.config.truncate:
                past, q, info = past.detach(), q.detach(), info.detach()
            m, h = (past / scale).chunk(2, dim=1)
            b = torch.stack([m - 0.5 * h, m + 0.5 * h], 1) * ok[:, None]
            gb = mul(g, b)
            if not last:
                rss = (v - dot(b, 2 * u - gb)).clamp_min(0.04)
                noise = ((rss / v * n).sum(1) / n.sum(1)).clamp(0.05, 2.0)
        return self.finish(c, b, gb, n, v, g, u, mu, raw, pool, global_features)
