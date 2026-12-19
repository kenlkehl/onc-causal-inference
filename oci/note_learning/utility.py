"""Learn which local chart measurements add information across trials.

The input to this network is a matrix of patient distributions, one row
per subword. There are no clinical names, token identities or outcomes
among its inputs. Learning targets come from randomized trial outcomes.
"""

import torch
from torch import nn

from .similarity import BINS, centered

# The three standardized candidate channels are log frequency, presence
# and relative date. Only the training loss receives response products.
TERMS = 3
RANKS = (1, 4, 16, 64)
WIDTH = 2 * BINS + 4 + 6 + 2 * len(RANKS) * TERMS


def structural_profile(z, stats, *, chunk=1024):
    """Distribution and covariance features of a word in a new population."""
    if (
        z.ndim != 3
        or z.shape[2] != TERMS
        or z.shape[1] != len(stats.active)
        or stats.profile.size(1) != 2 * BINS + 4
        or len(z) < 4
        or chunk < 1
    ):
        raise ValueError("expected standardized context with reference moments")
    profile = [stats.profile]
    gram = torch.einsum("npc,npd->pcd", z, z) / len(z)
    idx = torch.triu_indices(TERMS, TERMS, device=z.device)
    profile.append(gram[:, idx[0], idx[1]])
    # Relate each measurement to all other units without clinical labels.
    # Exclude itself. Retain several order statistics of both signs.
    k = min(max(RANKS), z.size(1))
    ranks = torch.tensor(RANKS, device=z.device).clip(max=k) - 1
    for c in range(TERMS):
        x = z[:, :, c].T.contiguous()
        summaries = []
        for start in range(0, len(x), chunk):
            block = x[start : start + chunk]
            corr = (block @ x.T) / len(z)
            diag = torch.arange(len(block), device=z.device)
            corr[diag, diag + start] = 0.0
            low = (-corr.topk(k, largest=False).values[:, ranks]).clamp_min(0.0)
            high = corr.topk(k).values[:, ranks].clamp_min(0.0)
            summaries.append(torch.cat([low, high], dim=1))
        profile.append(torch.cat(summaries))
    return torch.cat(profile, dim=-1)


def residual_basis(h, penalty):
    """Partial out the shared representation, with a fixed ridge penalty."""
    if h.ndim != 2 or len(h) < 4 or penalty <= 0 or not torch.isfinite(h).all():
        raise ValueError("incomplete shared representation")
    # Form the linear operator only from covariates. Trial observations
    # are absent from the shared basis and from this projection.
    z = h - h.mean(0)
    z = z / (z.square().mean(0) + 1.0e-4).sqrt()
    a = z.T @ z + torch.eye(z.size(1), device=z.device, dtype=z.dtype) * penalty * len(h)
    return z, torch.linalg.solve(a, z.T)


def outcome_moments(x, w, shared=None, *, penalty=0.08, chunk=2048):
    """One symmetric 3x3 matrix per unit and randomized response type.

    Only products for different patients are used. Universal centering of
    the off-diagonal kernel removes population and arm offsets. The target
    is a conditional measurement alignment, not a marginal causal effect.
    """
    if (
        x.ndim != 3
        or x.size(2) != TERMS
        or len(x) < 4
        or w.ndim != 2
        or len(x) != len(w)
        or w.size(1) % 2
        or w.size(1) == 0
        or chunk < 1
        or (shared is not None and len(shared) != len(w))
    ):
        raise ValueError("misaligned trial data")
    n = len(x)
    if shared is not None:
        u, v = residual_basis(shared, penalty)
    targets = []
    for block in w.chunk(2, dim=1):
        g = centered((block @ block.T) / block.size(1))
        # Tr(M K_j M G) = Tr(K_j M G M), leaving the channel arrays intact.
        # M = I - U V, with a symmetric U V. G already has zero row sums.
        if shared is not None:
            g = g - u @ (v @ g)
            g = g - (g @ u) @ v
        targets.append(g)
    outs = []
    for part in x.split(chunk, dim=1):
        vals = part.reshape(n, -1).contiguous()
        scores = []
        for g in targets:
            raw = (g @ vals).reshape(n, -1, TERMS)
            scores.append(torch.einsum("npc,npd->pcd", part, raw))
        outs.append(torch.stack(scores, dim=1) / (n * (n - 3)))
    out = torch.cat(outs)
    return 0.5 * (out + out.transpose(-1, -2))


class Utility(nn.Module):
    """Estimate the expected matrix of trial associations for a new unit."""

    def __init__(self, width=64, dropout=0.12, inputs=WIDTH):
        super().__init__()
        if width < 4 or not 0 <= dropout < 1 or inputs < 1:
            raise ValueError("invalid utility model")
        self.inputs = inputs
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, TERMS**2 * 2),
        )

    def forward(self, profile):
        x = self.net(profile[:, : self.inputs]).reshape(len(profile), 2, TERMS, TERMS)
        return 0.5 * (x + x.transpose(-1, -2))


def loadings(association, active, *, effect=2.0, power=1.0):
    """Best unit-norm combination of three measurement channels per term."""
    if (
        association.shape != (len(active), 2, TERMS, TERMS)
        or power <= 0.0
        or effect < 0.0
        or active.dtype != torch.bool
        or not active.any()
        or not torch.isfinite(association).all()
    ):
        raise ValueError("invalid predicted trial matrix")
    a = association[:, 0] + effect * association[:, 1]
    # Small symmetric eigensystems run faster on the host. The result
    # defines a frozen transformation, so no derivatives are needed.
    import numpy as np

    w, v = np.linalg.eigh(a.detach().cpu().double().numpy())
    direction = torch.as_tensor(v[:, :, -1], device=a.device, dtype=a.dtype)
    values = torch.as_tensor(w[:, -1], device=a.device, dtype=a.dtype)
    # Negative expected alignment is evidence against using a term.
    score = values.clamp_min(0.0) * active
    if score.max() <= 0:
        raise ValueError("no positively aligned measurements")
    weight = (score / score.max()).pow(power)
    return direction * (weight / weight.sum()).sqrt()[:, None]


def pair_inverse(residual):
    """For each pair, return the diagonal and off-diagonal of R_CC^(-1)."""
    n = len(residual)
    eye = torch.eye(n, dtype=torch.bool, device=residual.device)
    diag = residual.diag()
    det = (diag[:, None] * diag[None, :] - residual.square()).masked_fill_(eye, 1.0)
    if det.min() <= 0.0:
        raise ArithmeticError("singular leave-pair-out regression")
    inv = det.reciprocal().masked_fill_(eye, 0.0)
    return inv * diag[None, :], -inv * residual


def pair_product(g, a, b):
    """Dot products between the two deleted rows after refitting."""
    d = g.diag()
    shift = (a * b) * d[:, None]
    return (a * a.T + b.square()) * g + shift + shift.T


def pair_moments(x, w, shared, *, penalty=0.08, chunk=2048):
    """Predict each pair from the remaining patients, for both X and W.

    The penalty is held fixed by the complete input design. The same
    pair is omitted in both predictions. Only a 2x2 inverse differs
    between pairs, so there is no full refit in the loop.
    """
    if (
        x.ndim != 3
        or x.size(2) != TERMS
        or len(x) < 4
        or w.ndim != 2
        or len(x) != len(w)
        or w.size(1) % 2
        or w.size(1) == 0
        or chunk < 1
        or len(shared) != len(w)
    ):
        raise ValueError("expected aligned randomized panels")
    n = len(x)
    u, v = residual_basis(shared, penalty)
    r = torch.eye(n, device=x.device, dtype=x.dtype) - 1.0 / n - u @ v
    r = (r + r.T) * 0.5
    a, b = pair_inverse(r)
    targets = []
    for block in w.chunk(2, dim=1):
        # Fit an intercept by construction. Explicit centering controls
        # roundoff in the presence of a large trial offset.
        y = r @ (block - block.mean(0))
        g = pair_product((y @ y.T) / y.size(1), a, b)
        # Express all paired products on the original row residuals.
        # The off-diagonal entries are the cross terms, the diagonal
        # sums over coefficients of squared residuals from every pair.
        t = (a * a.T + b.square()) * g
        t.diagonal().copy_(2.0 * (g * a * b).sum(1))
        targets.append(r @ t @ r)
    del a, b, r
    result = []
    for part in x.split(chunk, dim=1):
        z = part.reshape(n, -1).contiguous()
        acc = []
        for g in targets:
            raw = (g @ z).reshape(n, -1, TERMS)
            acc.append(torch.einsum("npc,npd->pcd", part, raw))
        result.append(torch.stack(acc, dim=1) / (n * (n - 1)))
    out = torch.cat(result)
    return 0.5 * (out + out.transpose(-1, -2))
