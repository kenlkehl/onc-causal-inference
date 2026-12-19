"""Learn a joint solve with evidence from conditional regressions.

A network sets the prior precision of every midpoint and contrast term.
For fixed precisions the working Gaussian regression has an exact solution.
Its inverse diagonal also gives the evidence for each term when the others
have their current priors. This is a fitting procedure. The adaptive
precisions and in-sample term selection preclude an interpretation of its
inverse as a calibrated sampling or posterior uncertainty.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .network import Learner, asinh, difference, dot, mlp, mul, pooling, stats


@dataclass(frozen=True)
class Architecture:
    steps: int = 3
    width: int = 48
    refine: bool = True
    truncate: bool = False
    joint_system: bool = True

    def __post_init__(self):
        if self.steps < 1 or self.width < 4 or not self.joint_system:
            raise ValueError("invalid joint regression configuration")


def system(n, v, d, gram, rhs):
    """Normalized information and score for midpoint and arm difference.

    Slopes in the two arms are m - delta/2 and m + delta/2. Arm intercepts
    are profiled out. d is the floored diagonal of each raw Gram matrix,
    used only in choosing numerical scales.
    """
    w = (n / v).unsqueeze(-1)
    gw = gram * w.unsqueeze(-1)
    g = gw.sum(1)
    off = difference(gw) * 0.5
    h = torch.cat([torch.cat([g, off], -1), torch.cat([off, g * 0.25], -1)], -2)
    uw = rhs * w
    r = torch.cat([uw.sum(1), difference(uw) * 0.5], 1)
    s = (w * d).sum(1).sqrt()
    scale = torch.cat([s, s * 0.5], 1)
    return h / scale[:, :, None] / scale[:, None, :], r / scale, scale


def solve(k, a, logits, *, conditional=True):
    """Mean and each coefficient's marginalized likelihood score and precision.

    K is a positive semidefinite information matrix in scaled coordinates.
    The prior covariance in these coordinates is diag(exp(logits)).
    Use a diagonally preconditioned solve and one triangular inverse. With
    bounded logits the system is SPD even with repeated or absent terms.
    """
    gate = torch.sigmoid(logits.clamp(-7.0, 5.0))
    root = gate.sqrt()
    eye = torch.eye(k.shape[-1], device=k.device, dtype=k.dtype)
    matrix = eye + root[:, :, None] * (k - eye) * root[:, None, :]
    chol, info = torch.linalg.cholesky_ex(matrix)
    # Keep GPU scoring asynchronous. A failed factorization has no valid
    # predictions. Make sure downstream finite checks also see that.
    right = (root * a).unsqueeze(-1)
    if conditional:
        inv = torch.linalg.solve_triangular(chol, eye.expand_as(k), upper=False)
        solution = inv.transpose(-2, -1) @ (inv @ right)
    else:
        b = torch.linalg.solve_triangular(chol, right, upper=False)
        solution = torch.linalg.solve_triangular(chol.transpose(-2, -1), b, upper=True)
    mean = (root * solution.squeeze(-1)).masked_fill(info[:, None] != 0, float("nan"))
    if not conditional:
        return mean, None, None
    diag = inv.square().sum(-2)
    # S_jj = gate_j * diag_j. Divide the posterior mean by S_jj
    # to obtain the leave-one-term likelihood score. Subtract the prior
    # precision from 1/S_jj, delaying division to limit cancellation.
    score = mean / (gate * diag)
    info = (diag.reciprocal() - 1.0) / gate + 1.0
    return mean, score, info


DEFAULT = Architecture()


class Joint(Learner):
    def __init__(self, config=DEFAULT):
        nn.Module.__init__(self)
        self.config = config
        w = config.width
        self.encode = nn.Sequential(nn.Linear(29 + 21, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.gates = mlp(3 * w, w, 2)
        self.offset = mlp(2 * w + 15 + 8, w, 1)

    def forward(self, c):
        n, v, d, g, u, ok, mu, imb, stable, global_features, raw, logm = stats(c)
        k, a, scale = system(n, v, d, g, u)
        # Interpretable univariate summaries, including a contrast allowing
        # an unpenalized midpoint at that coordinate.
        precision = n[:, :, None] * d / v[:, :, None]
        balance = difference(precision) / precision.sum(1)
        marginal = (u / d) * precision.sqrt()
        between = difference(u / d) / (1 / precision).sum(1).sqrt()
        base_m, base_d = a.chunk(2, dim=1)
        limit = (2 * logm.clamp_min(0) + 2).sqrt()
        q = a
        j = k.diagonal(dim1=-2, dim2=-1).clamp(0.01, 1.0)
        noise = torch.ones_like(raw)
        past = torch.zeros_like(a)
        for turn in range(self.config.steps):
            zm, zd = (q / (j * noise[:, None]).sqrt()).chunk(2, dim=1)
            jm, jd = j.chunk(2, dim=1)
            oldm, oldd = past.chunk(2, dim=1)
            # Common shrinkage decision for both possible arm labelings.
            t = turn / max(self.config.steps - 1, 1)
            feats = torch.stack(
                [
                    asinh(base_m.abs()),
                    asinh(base_d.abs()),
                    asinh(between.abs()),
                    asinh(marginal.abs().amax(1)),
                    asinh(marginal[:, 0] * marginal[:, 1]),
                    asinh(zm.abs()),
                    asinh(zd.abs()),
                    asinh(zd * imb),
                    asinh(zm * imb * raw[:, None]),
                    asinh(zm * zd * balance),
                    asinh(zm * base_m),
                    asinh(zd * between),
                    balance.abs(),
                    jm.log(),
                    jd.log(),
                    asinh(oldm.abs()),
                    asinh(oldd.abs()),
                    (zm.abs() - limit).clamp(-6, 6) / 3,
                    (zd.abs() - limit).clamp(-6, 6) / 3,
                    noise.log()[:, None].expand_as(limit),
                    torch.full_like(limit, t),
                ],
                2,
            )
            tokens = self.encode(torch.cat([stable, feats], 2))
            pool = pooling(tokens, ok)
            bias = self.gates(torch.cat([tokens, pool[:, None].expand(-1, limit.size(1), -1)], 2))
            shared, distinct = bias.unbind(2)
            logits = torch.cat(
                [
                    shared + 1.45 * (zm.abs() - limit).clamp(-6, 5),
                    distinct + 1.45 * (zd.abs() - limit - 0.45).clamp(-6, 5),
                ],
                1,
            ).masked_fill(~torch.cat([ok, ok], 1), -7.0)
            last = turn + 1 == self.config.steps
            past, q, j = solve(k, a, logits, conditional=not last)
            if not last and self.config.truncate:
                past, q, j = past.detach(), q.detach(), j.detach()
            m, h = (past / scale).chunk(2, dim=1)
            b = torch.stack([m - 0.5 * h, m + 0.5 * h], 1) * ok[:, None]
            gb = mul(g, b)
            if not last:
                # Adjust the scale of all subsequent scores by the same
                # pooled residual SD. Keep the relative arm weights fixed.
                rss = (v - dot(b, 2 * u - gb)).clamp_min(0.04)
                noise = ((rss / v * n).sum(1) / n.sum(1)).clamp(0.05, 2.0)
                j = j.clamp(0.01, 1.0)
        return self.finish(c, b, gb, n, v, g, u, mu, raw, pool, global_features)
