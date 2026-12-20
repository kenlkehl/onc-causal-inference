"""Integrate arbitrary axes inside empirically ambiguous two-dimensional spaces.

A shift in second moments may identify a subspace without revealing the
measurements within it. Fit its possible orientations jointly with the
treatment contrast. No named variables or prespecified modifier indices.
"""

from dataclasses import dataclass
from math import comb, log

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import chi2

from . import guided
from . import uncertain_axes as axes


def planes(hist, group):
    """Find isolated pairs with similar historical variance profiles.

    Use the ratio of geometric to arithmetic mean variances. The chi-square
    reference only sets a scale, since the axes were estimated. Ambiguity
    among more than two axes is outside this local model.
    """
    hist = np.asarray(hist, dtype=float)
    groups = np.asarray(group)
    if (
        hist.ndim != 2
        or hist.shape[1] < 2
        or not np.isfinite(hist).all()
        or groups.shape != (len(hist),)
        or len(np.unique(groups)) < 2
    ):
        raise ValueError("need historical population labels and finite vectors")
    total = np.zeros((hist.shape[1], hist.shape[1]))
    for g in np.unique(groups):
        y = hist[groups == g]
        if len(y) < 10:
            raise ValueError("insufficient observations")
        v = np.var(y, axis=0)
        if v.min() <= 1e-12:
            raise ValueError("degenerate variance profile")
        total += (len(y) - 1) * (
            2 * np.log(0.5 * (v[:, None] + v[None, :]))
            - np.log(v[:, None])
            - np.log(v[None, :])
        )
    local = total < chi2.ppf(0.999, len(np.unique(groups)) - 1)
    np.fill_diagonal(local, False)
    one = local.sum(0) == 1
    i, j = np.where(np.triu(local & one[:, None] & one[None, :], 1))
    return tuple(zip(i.tolist(), j.tolist(), strict=True))


@dataclass(frozen=True)
class Grid:
    width: int
    lines: np.ndarray
    log_weight: np.ndarray
    log_pair: np.ndarray

    @classmethod
    def fit(cls, d, pairs, q):
        """Equally spaced orientations. A single angle applies to both axes."""
        used = [v for pair in pairs for v in pair]
        if (
            not isinstance(q, int)
            or q < 1
            or d < 3
            or len(set(used)) != len(used)
            or any(v < 0 or v >= d for v in used)
        ):
            raise ValueError("need disjoint valid pairs and a positive grid size")
        partner = {}
        for i, j in pairs:
            partner[i] = (j, 1.0)
            partner[j] = (i, -1.0)
        eye = np.eye(d)
        original = []
        turn = []
        mass = []
        design = []
        for i in range(d):
            j, sign = partner.get(i, (i, 0.0))
            count = q if i in partner else 1
            for r in range(count):
                a = r * np.pi / (2 * count)
                design.append(eye[i] * np.cos(a) + eye[j] * sign * np.sin(a))
                original.append(i)
                turn.append(r)
                mass.append(-log(count))
        origin = np.asarray(original)
        angle = np.asarray(turn)
        extra = np.zeros((len(origin), len(origin)))
        extra[origin[:, None] == origin[None, :]] = -np.inf
        for i, j in pairs:
            left = (origin == i)[:, None]
            right = (origin == j)[None, :]
            same = angle[:, None] == angle[None, :]
            pair = left & right
            here = pair | pair.T
            extra[here & same] = log(q)
            extra[here & ~same] = -np.inf
        return cls(d, np.stack(design, axis=1), np.asarray(mass), extra)

    def signs(self, z, n):
        if (
            z.ndim != 2
            or z.shape[1] != self.width
            or not 2 <= n < len(z)
            or not np.isfinite(z).all()
        ):
            raise ValueError("need matching finite columns and separate queries")
        readings = z @ self.lines
        return np.where(readings >= np.median(readings[:n], axis=0), 1.0, -1.0)


@torch.no_grad()
def angular(grid, signs, score, weight, degree, *, device="cpu", block=512, fp64=False):
    """Marginalize the signed-product working likelihood over all grid angles.

    Two products that involve the same ambiguous pair share one angle when
    computing prior mass. Axes from distinct pairs vary independently.
    """
    n = len(score)
    d = grid.width
    k = len(grid.log_weight)
    if (
        degree not in (1, 2, 3)
        or weight.shape != (n,)
        or score.shape != (n,)
        or signs.ndim != 2
        or signs.shape[1] != k
        or not 2 <= n < len(signs)
        or block <= 0
        or not np.all(np.abs(signs) == 1.0)
        or not np.isfinite([score, weight]).all()
        or weight.min() < 0
        or weight.sum() <= 0
    ):
        raise ValueError("invalid contrast search")
    residual = score - weight * (score.sum() / weight.sum())
    scale = np.sqrt((residual @ residual) / weight.sum())
    if scale < 1e-12:
        return guided.Search(np.zeros(len(signs)), 0.0, 0.0, comb(d, degree))
    dtype = torch.float64 if fp64 else torch.float32

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=dtype)

    x = tensor(signs)
    xt = x.T.contiguous()
    u = tensor(residual / scale)
    w = tensor(weight)
    s = u.square()
    total = w.sum()
    # Every product has square 1. Three cross products suffice.
    one = torch.cat([x[:n] * v[:, None] for v in (u, w, s)], dim=1)
    single = tensor(grid.log_weight)
    pair = tensor(grid.log_pair)
    ends = torch.arange(k, device=device)
    if degree == 1:
        stack = torch.tensor([[-1]], device=device)
    elif degree == 2:
        stack = ends[:, None]
    else:
        ii, jj = np.where(np.triu(np.isfinite(grid.log_pair), 1))
        stack = torch.as_tensor(np.stack([ii, jj], axis=1), device=device)
    g = tensor([1.5, 4.0, 10.0]).square() * (n / 4096.0)
    factor = g / (1.0 + g)
    margin = -0.5 * torch.log1p(g)
    normalizer = log(comb(d, degree)) + log(len(g))
    masses = []
    curves = []
    peaks = []
    for ids in stack.split(block):
        active = ends > ids[:, -1, None]
        if degree == 1:
            a = x.new_ones((1, len(x)))
            prior = single[None, :]
        else:
            i = ids[:, 0]
            a = xt.index_select(0, i)
            prior = single[None, :] + single[i, None] + pair[i]
            if degree == 3:
                j = ids[:, 1]
                a = a * xt.index_select(0, j)
                prior = prior + single[j, None] + pair[j] + pair[i, j, None]
        raw, first, noise = (a[:, :n] @ one).chunk(3, 1)
        center = first / total
        info = (total - first * center).clamp_min(0.0)
        var = torch.maximum(
            s.sum() * (1.0 + center.square()) - 2.0 * center * noise, 0.65 * info
        )
        keep = active & torch.isfinite(prior) & (info > 0.025 * total)
        z2 = torch.where(keep, raw.square() / var.clamp_min(1e-12), 0.0)
        peaks.append(z2.max())
        score_grid = torch.where(
            keep[..., None], margin + 0.5 * z2[..., None] * factor, 0.0
        )
        joint = (prior[..., None] + score_grid).masked_fill(
            ~active[..., None], -torch.inf
        )
        # Empty triangular tails contribute zero posterior mass.
        peak = joint.amax().clamp_min(-1e30)
        relative = torch.exp(joint - peak)
        norm = relative.sum().clamp_min(1e-30)
        beta = (
            torch.where(keep, raw / info.clamp_min(1e-12), 0.0)
            * (relative * factor).sum(-1)
            / norm
        )

        def apply(subset, prefix, beta=beta):
            return ((subset @ beta.T) * prefix.T).sum(1)

        delta = torch.cat((apply(x[:n], a[:, :n]), apply(x[n:], a[:, n:])))
        masses.append(peak + torch.log(norm))
        curves.append(delta - (beta * center).sum())
    m = torch.stack(masses)
    evidence = float(m.logsumexp(0)) - normalizer
    values = scale * (m.softmax(0) @ torch.stack(curves)).cpu().double().numpy()
    if not np.isfinite(evidence) or not np.isfinite(values).all():
        raise ArithmeticError("invalid orientation integration")
    return guided.Search(
        values, evidence, float(torch.stack(peaks).amax().sqrt()), comb(d, degree)
    )


def estimate(study, pairs, *, grids=(1, 4), device="cpu"):
    """Randomized binary study. Direction and magnitude of benefit unknown."""
    if study.outcome != "binary":
        raise ValueError("binary comparison only")
    n = study.n
    x = np.vstack([study.x, study.query])
    mean = np.array([study.y[study.a == k].mean() for k in [0, 1]])
    r = study.a - study.a.mean()
    weight = r * r
    score = r * (study.y - mean[study.a.astype(int)])
    z = axes.unit(x, n)
    base = axes.posterior(axes.unit(np.clip(z, -2.5, 2.5), n), score, weight, device)
    out = {}
    for q in grids:
        grid = Grid.fit(z.shape[1], pairs, q)
        signs = grid.signs(z, n)
        alt = guided.mix(
            [
                angular(grid, signs, score, weight, degree, device=device)
                for degree in (1, 2, 3)
            ],
            [0.25, 0.4, 0.35],
        )
        fit = guided.mix([base, alt], [0.5, 0.5])
        gain = expit(fit.evidence - np.log(4.0))
        effect = gain * (fit.delta[n:] - fit.delta[:n].mean())
        out[q] = (mean + effect[:, None] * np.array([-0.5, 0.5])).clip(0.0, 1.0)
    return out
