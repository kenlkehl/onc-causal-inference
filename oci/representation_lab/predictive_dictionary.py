"""Learn correlated measurements by sparse prediction across factual trials.

This module operates on a historical training population. A new patient
only needs a fixed matrix multiplication. The learned measurements have
no assigned clinical names or roles in any future trial.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .response_axes import remove_means, shrink


def supports(groups, like):
    """Orthonormal indicator columns representing population intercepts."""
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if groups.shape != (len(like),) or len(counts) < 1 or min(counts) < 2:
        raise ValueError("require multiple observations in each population")
    v = torch.zeros((len(like), len(counts)), device=like.device, dtype=like.dtype)
    v.scatter_(1, torch.as_tensor(inv[:, None], device=v.device), 1.0)
    v /= torch.as_tensor(counts, dtype=v.dtype, device=v.device).sqrt()
    return v


def project_out(x, nuisance):
    return x.addmm(nuisance, nuisance.T @ x, alpha=-1.0)


def normalized(x, eps=1.0e-8):
    lengths = x.norm(dim=0, keepdim=True)
    return x / lengths.clamp_min(eps)


def working(y, group):
    z = remove_means(y, group)
    scale = z.square().mean(0).clamp_min(1.0e-10).sqrt()
    z /= scale
    return z, scale


def indices(width, pairs, dev):
    if not pairs:
        return torch.empty((2, 0), device=dev, dtype=torch.long)
    return torch.triu_indices(width, width, device=dev)


def expand(x, index, block=2048):
    if not index.numel():
        return x
    i, j = index
    out = x.new_empty((len(x), x.shape[1] + len(i)))
    out[:, : x.shape[1]] = x
    for k in range(0, len(x), block):
        t = x[k : k + block]
        out[k : k + block, x.shape[1] :] = t.index_select(1, i) * t.index_select(1, j)
    return out


@dataclass(frozen=True)
class Design:
    data: Tensor
    norms: Tensor
    index: Tensor
    features: Tensor
    means: Tensor


def design(x, d, means, *, pairs=True):
    """Center and scale each product empirically on fitting patients."""
    z = x @ d
    ix = indices(d.shape[1], pairs, d.device)
    f = expand(z, ix) if pairs else z.clone()
    f.addmm_(means, means.T @ f, alpha=-1.0)
    norms = f.square().mean(0).sqrt().clamp_min(0.05)
    f /= norms
    return Design(f, norms, ix, z, means)


def evaluate_design(x, d, means, cache):
    return project_out(expand(x @ d, cache.index), means) / cache.norms


def safe_step(gram):
    """A spectral upper bound from repeated matrix squaring.

    For symmetric G and k=8, ||G^k||_infinity^(1/k) >= ||G||_2.
    Normalize after each step so that the bound is useful in single precision.
    """
    q = gram
    bound = gram.new_ones(())
    for j in range(4):
        scale = q.abs().sum(1).max().clamp_min(1.0e-25)
        bound = bound * scale.pow(1.0 / (2**j))
        if j < 3:
            q = q / scale
            q = q @ q
    return 0.9999 / bound.clamp_min(1.0e-8)


def penalty(width, dim, like, level):
    if not math.isfinite(level) or level <= 0.0 or not 1 <= width <= dim:
        raise ValueError("invalid sparsity penalty")
    scale = like.new_full((dim, 1), 1.25 * level)
    scale[:width] = level
    return scale


def solve(g, c, penalty, *, start=None, iterations=50):
    """Accelerated proximal iterations with a fixed step and warm start."""
    if (
        g.shape != (len(c), len(c))
        or penalty.shape != (len(c), 1)
        or iterations < 1
        or (start is not None and start.shape != c.shape)
    ):
        raise ValueError("inconsistent code dimensions")
    step = safe_step(g)
    smooth = torch.eye(len(g), device=g.device, dtype=g.dtype) - step * g
    move = step * c
    level = step * penalty
    x = torch.zeros_like(c) if start is None else start
    z = x
    clock = 1.0
    for _ in range(iterations):
        next_x = shrink(torch.addmm(move, smooth, z), level)
        t = 0.5 * (1 + math.sqrt(1 + 4 * clock * clock))
        z = next_x + (clock - 1) / t * (next_x - x)
        x = next_x
        clock = t
    return x


def polish(gram, c, penalty, warm, *, tol=0.0001, steps=160):
    """Update the most violated coordinate per column, dropping solved tasks.

    Every update is an exact one-coordinate minimizer for its trial,
    marginalizing over neither treatment nor the response columns. A cap
    guards against nearly duplicate product columns. Check the remaining
    error independently at exit.
    """
    if tol <= 0 or steps < 0 or warm.shape != c.shape:
        raise ValueError("invalid coordinate updates")
    out = warm.clone()
    diagonal = gram.diagonal().clamp_min(1.0e-8)
    diff = (c - gram @ warm).T.contiguous()
    x = warm.T.contiguous()
    current = torch.arange(len(x), device=x.device)
    for k in range(steps):
        delta = shrink(diff + diagonal * x, penalty.T) - diagonal * x
        top, j = delta.abs().max(1)
        if k % 8 == 0:
            keep = torch.nonzero(top > tol).flatten()
            if not len(keep):
                break
            if len(keep) < len(current):
                current = current.index_select(0, keep)
                x = x.index_select(0, keep)
                diff = diff.index_select(0, keep)
                j = j[keep]
                delta = delta.index_select(0, keep)
        step = delta.gather(1, j[:, None]) / diagonal[j, None]
        x.scatter_add_(1, j[:, None], step)
        diff.addcmul_(step, gram.index_select(0, j), value=-1.0)
        out[j, current] = x.gather(1, j[:, None]).flatten()
    return out


def fit_codes(cache, y, level, *, start=None, iterations=50):
    f = cache.data
    g = (f.T @ f) / len(y)
    c = (f.T @ y) / len(y)
    reg = penalty(cache.features.shape[1], len(c), y, level)
    coef = solve(g, c, reg, start=start, iterations=iterations)
    coef = polish(g, c, reg, coef)
    partial = g @ coef - c
    check = shrink(coef - partial, reg) - coef
    loss = (coef * ((partial - c) * 0.5) + coef.abs() * reg).sum() / y.shape[1]
    info = {
        "loss": loss.item(),
        "stationarity": check.abs().max().item(),
        "nonzero": (coef.count_nonzero() / y.shape[1]).item(),
    }
    if not np.isfinite(list(info.values())).all():
        raise ValueError("unstable code estimation")
    return coef, info


def gradient(x, cache, y, coef, block=2048):
    """Derivative through centering, standardization and the pair products.

    The fitted code is held fixed for this dictionary update. No derivative
    through the choice of initial dictionary or fitting of codes is needed.
    """
    f = cache.data
    r = f @ coef
    r -= y
    g = r @ coef.T
    del r
    g.addmm_(cache.means, cache.means.T @ g, alpha=-1.0)
    beta = (g * f).mean(0)
    g -= f * (beta * (cache.norms > 0.05))
    g /= cache.norms
    d = cache.features.shape[1]
    z = g[:, :d].clone()
    if cache.index.numel():
        i, j = cache.index
        for k in range(0, len(x), block):
            a = slice(k, k + block)
            pair = g[a, d:]
            for p, q in ((i, j), (j, i)):
                z[a].index_add_(1, p, pair * cache.features[a].index_select(1, q))
    return (x.T @ z) / (len(x) * y.shape[1])


def utility(pred, truth):
    if pred.shape != truth.shape or truth.shape[1] % 2:
        raise ValueError("missing trial channels")
    v = ((2 * truth - pred) * pred).reshape(len(truth), -1, 2).mean((0, 1))
    return {"mid": v[0].item(), "contrast": v[1].item()}


def normalized_update(d, g, rate):
    tangent = g - d * (g * d).sum(0)
    norm = tangent.norm(dim=0)
    # Bound each angular step, discounting weakly supported columns.
    floor = norm.mean().clamp_min(1.0e-10)
    return normalized(d - rate * tangent / norm.clamp_min(floor))


@torch.no_grad()
def train(
    x, y, groups, initial, holdout, *, pairs, level=0.034, steps=24, rate=0.04, log=None
):
    """Alternate empirical sparse regression and constrained dictionary updates.

    The number of steps is fixed. Monitoring on different historical patients
    does not feed gradients, change steps or select a checkpoint.
    """
    xv, yv, gv = holdout
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or len(xv) != len(yv)
        or x.shape[1] != xv.shape[1]
        or y.shape[1] != yv.shape[1]
        or not initial.ndim == 2
        or x.shape[1] != len(initial)
        or not 1 <= initial.shape[1] <= x.shape[1]
        or not 0.0 < rate < 1.0
        or steps < 1
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or not torch.isfinite(initial).all()
        or (initial.norm(dim=0) < 1.0e-6).any()
    ):
        raise ValueError("inconsistent training observations")
    means = supports(groups, x)
    test_means = supports(gv, xv)
    d = normalized(initial)
    target, scale = working(y, groups)
    truth = remove_means(yv, gv) / scale
    coef = None
    path = []
    for i in range(steps + 1):
        cache = design(x, d, means, pairs=pairs)
        coef, info = fit_codes(
            cache, target, level, start=coef, iterations=80 if i in (0, steps) else 24
        )
        validate = evaluate_design(xv, d, test_means, cache) @ coef
        record = {"step": i, **info, **utility(validate, truth)}
        path.append(record)
        if log:
            log(record)
        if i == steps:
            break
        g = gradient(x, cache, target, coef)
        d = normalized_update(d, g, rate * (0.15 + 0.85 * (1.0 - i / steps)))
        del cache
    return d, path


@torch.no_grad()
def audit(x, y, group, context, valid, d, *, pairs, level):
    """Observed-response risk on other patients and newly assigned trials."""
    if (
        len(np.intersect1d(context, valid))
        or min(context.min(), valid.min()) < 0
        or max(context.max(), valid.max()) >= len(x)
    ):
        raise ValueError("need disjoint historical observations")
    rows = torch.as_tensor(context, device=x.device)
    val = torch.as_tensor(valid, device=x.device)
    target, scale = working(y.index_select(0, rows), group[context])
    truth = remove_means(y.index_select(0, val), group[valid]) / scale
    features = x.index_select(0, rows)
    seen = supports(group[context], features)
    held = supports(group[valid], truth)
    cache = design(features, d, seen, pairs=pairs)
    coef, diag = fit_codes(cache, target, level, iterations=100)
    valdata = evaluate_design(x.index_select(0, val), d, held, cache)
    return {**diag, **utility(valdata @ coef, truth)}
