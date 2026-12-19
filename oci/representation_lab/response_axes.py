"""Choose orthogonal coordinates by stability of sparse predictive moments.

Only for auxiliary studies with independent fair treatment. The input to a
new cohort is an ordinary linear map of a frozen, pretreatment representation.
No within-cohort measurement labels or trial observations are needed to apply it.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from oci.estimator_lab.orient import mixture_rotation, residualize, whitening


def responses(assignment, outcome, reference):
    """One outcome per individual and study. Keep the two views together."""
    if (
        assignment.ndim != 2
        or assignment.shape != outcome.shape
        or reference.dtype != np.bool_
        or reference.shape != (len(assignment),)
        or not 0 < reference.sum() < len(reference)
        or not outcome.shape[1]
        or not np.isin(assignment, (0, 1)).all()
        or not np.isfinite(outcome).all()
    ):
        raise ValueError("expected a complete panel of randomized outcomes")
    centered = outcome.astype(np.float32) - outcome[reference].mean(
        0, dtype=np.float64
    ).astype(np.float32)
    sign = assignment.astype(np.float32) * 2 - 1
    return np.stack((centered, sign * centered), axis=2).reshape(len(assignment), -1)


def halves(site, seed):
    """Random split inside each population, given only the population IDs."""
    if site.ndim != 1 or not len(site):
        raise ValueError("need population labels")
    rng = np.random.default_rng(seed)
    a = np.zeros(len(site), bool)
    for k in np.unique(site):
        p = rng.permutation(np.flatnonzero(site == k))
        if len(p) < 4:
            raise ValueError("too few historical patients")
        a[p[: len(p) // 2]] = True
    return a


def remove_means(z: Tensor, site):
    if z.ndim != 2 or site.shape != (len(z),):
        raise ValueError("expected one site per patient")
    # Sort-free centering, valid even when the rows are interleaved.
    out = torch.empty_like(z)
    for k in np.unique(site):
        rows = torch.as_tensor(np.flatnonzero(site == k), device=z.device)
        part = z.index_select(0, rows)
        out.index_copy_(0, rows, part - part.mean(0))
    return out


def subspace(x, y: Tensor, site, rank):
    """Use a fixed signal-bearing space for every candidate rotation."""
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or y.ndim != 2
        or len(x) != len(y)
        or site.shape != (len(x),)
        or not 0 < rank <= min(x.shape[1], y.shape[1])
    ):
        raise ValueError("invalid feature or response dimensions")
    features = residualize(x, site)
    w = whitening(features)
    z = torch.as_tensor(features @ w, device=y.device, dtype=y.dtype)
    now = remove_means(y, site)
    now = now / torch.clamp_min(now.square().mean(0).sqrt(), 1e-6)
    c = (now.T @ z / len(z)).cpu().double().numpy()
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    if rank > int((s > max(1e-8, 1e-6 * s.max())).sum()):
        raise ValueError("not enough response directions")
    return w @ vt[:rank].T, mixture_rotation(u[:, :rank] * s[:rank])


def clip_norm(x: Tensor, scale=1.8):
    """Bound row leverage without choosing favored axes."""
    limit = (x.shape[1] ** 0.5) * scale
    return x * (limit / x.norm(dim=1, keepdim=True).clamp_min(limit))


@dataclass(frozen=True)
class Moments:
    slope: Tensor
    second: Tensor

    def rotated(self, r):
        return Moments(self.slope @ r, r.T @ (self.second @ r))

    def subset(self, s):
        return Moments(self.slope[s], self.second[s])


def quadratic(x: Tensor):
    return (x[:, :, None] * x[:, None, :]).flatten(1)


def moments(x: Tensor, y: Tensor, site, *, block=4096):
    """Estimate slopes and a quadratic association after removing slopes.

    y contains both working responses with the same unsplit trial index.
    Feature scale comes from training patients only. Intercepts and outcome
    standardization are estimated independently in each half.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not x.shape[1]
        or block < 1
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or not x.shape[1] + len(np.unique(site)) < len(x)
    ):
        raise ValueError("invalid auxiliary observations")
    n, p = x.shape
    x = clip_norm(remove_means(x, site))
    x = remove_means(x, site)
    w = remove_means(y, site)
    w /= w.square().mean(0).clamp_min(1.0e-12).sqrt()
    slope = torch.linalg.solve(x.T @ x, x.T @ w)
    w -= x @ slope
    out = x.new_zeros((w.shape[1], p * p))
    # Never create a patient x p x p x trial tensor.
    for start in range(0, n, block):
        k = slice(start, start + block)
        out.addmm_(w[k].T, quadratic(x[k]), alpha=1.0 / n)
    return Moments(slope.T.contiguous(), out.view(-1, p, p))


def shrink(x, level):
    return (x - level).relu() - (-x - level).relu()


def agreement(x, y, level):
    """Mean cross-half improvement in a squared coefficient error proxy."""
    hx, hy = shrink(x, level), shrink(y, level)
    return (hx * (y - 0.5 * hx) + hy * (x - 0.5 * hy)).sum() / len(x)


def objective(a: Moments, b: Moments, r, *, level=0.036, pairs=2.0):
    """For standardized independent Gaussians, scale diagonals by sqrt(2).

    The half squared Frobenius norm counts each cross product once and gives
    the correct squared norm for the normalized (x_j**2-1)/sqrt(2) terms.
    For general inputs this is a working criterion only.
    """
    v = agreement(a.slope @ r, b.slope @ r, level)
    if pairs:
        t = level * (
            1 + (np.sqrt(2.0) - 1.0) * torch.eye(len(r), device=r.device, dtype=r.dtype)
        )
        qa = r.T @ (a.second @ r)
        qb = r.T @ (b.second @ r)
        v = v + 0.5 * pairs * agreement(qa, qb, t)
    return v


def rotate(a, b, initial, *, steps=45, level=0.036, pairs=2.0):
    """Ascent by Cayley steps on the orthogonal group with backtracking."""
    if (
        initial.ndim != 2
        or initial.shape[0] != initial.shape[1]
        or a.slope.shape != b.slope.shape
        or a.slope.shape[1] != len(initial)
        or a.second.shape != b.second.shape
        or a.second.shape != (*a.slope.shape, len(initial))
        or not len(a.slope)
        or steps < 0
        or level <= 0
        or pairs < 0
    ):
        raise ValueError("invalid moment or optimization arguments")
    return maximize(
        lambda r: objective(a, b, r, level=level, pairs=pairs), initial, steps
    )


def contracted(a, b):
    """Cross-half estimates of the span of a trial's slopes and interactions.

    For a single product of two orthogonal factors, the squared second
    moment is proportional to the projector onto their two-dimensional
    span. Cross-products of independent halves reduce sampling noise bias.
    Normalize each trial's influence while keeping weak trials downweighted.
    """
    if (
        a.slope.shape != b.slope.shape
        or a.second.shape != b.second.shape
        or a.second.shape != (*a.slope.shape, a.slope.shape[-1])
    ):
        raise ValueError("inconsistent dimensions")
    one = a.slope[:, :, None] * b.slope[:, None, :]
    two = a.second @ b.second

    def balance(q):
        q = (q + q.transpose(1, 2)) * 0.5
        scale = q.square().sum((1, 2), keepdim=True).mean().clamp_min(1e-16).sqrt()
        return q / (q.square().sum((1, 2), keepdim=True).sqrt() + scale)

    return balance(one), balance(two)


def diagonalize(a, b, initial, *, steps=45):
    """Jointly diagonalize moment contractions using a fourth-order objective."""
    linear, pair = contracted(a, b)
    if len(initial) != a.slope.shape[1] or steps < 0 or not len(a.slope):
        raise ValueError("invalid diagonalization dimensions")

    def score(r):
        def align(h):
            v = ((h @ r) * r).sum(1)
            return v.square().sum() / len(v)

        return align(linear) + align(pair)

    return maximize(score, initial, steps)


def maximize(score, initial, steps):
    r = initial.detach().clone()
    eye = torch.eye(len(r), device=r.device, dtype=r.dtype)
    if not torch.allclose(r.T @ r, eye, rtol=1e-5, atol=1e-5):
        raise ValueError("need an orthogonal initialization")
    trace = []
    maximum = 0.3
    for i in range(steps + 1):
        r = r.detach().requires_grad_()
        value = score(r)
        base = value.item()
        if not np.isfinite(base):
            raise ValueError("nonfinite criterion")
        trace.append(base)
        if i == steps:
            break
        (grad,) = torch.autograd.grad(value, r)
        with torch.no_grad():
            tangent = r.T @ grad
            skew = 0.5 * (tangent - tangent.T)
            length = torch.linalg.matrix_norm(skew, ord=2).item()
            if length <= 1.0e-10:
                break
            while maximum > 1.0e-5:
                move = (0.5 * maximum / length) * skew
                proposal = r @ torch.linalg.solve(eye - move, eye + move)
                # One polar iteration suppresses cumulative single-precision drift.
                proposal = 0.5 * proposal @ (3.0 * eye - proposal.T @ proposal)
                gain = score(proposal).item()
                if gain > base + 1.0e-9:
                    maximum = min(0.45, maximum * 1.4)
                    r = proposal
                    break
                maximum *= 0.5
            else:
                break
    return r.detach(), trace


def product_predictions(x, centered_y, site, x_new, *, level):
    """Sparse moment rule used solely to audit historical validation.

    Apply to one small training study per column. Standardize the trial
    outcomes on those patients. The validation outcomes are never used here.
    """
    c = moments(x, centered_y, site)
    p = x.shape[1]
    diag = torch.eye(p, device=x.device, dtype=x.dtype)
    mask = level * (1 + (2.0**0.5 - 1) * diag)
    pairs = shrink(c.second, mask)
    main = x_new @ shrink(c.slope, level).T
    curves = 0.5 * (quadratic(x_new) @ pairs.flatten(1).T)
    return main, curves


@torch.no_grad()
def predictive_audit(x, y, site, select, held, *, level=0.05):
    """Reduction in within-site working outcome error from each dictionary.

    Use the same patients and new response columns for all representations.
    Center each group's prediction and response only for measuring errors.
    """
    if (
        len(np.intersect1d(select, held))
        or len(np.unique(held)) != len(held)
        or len(np.unique(select)) != len(select)
        or min(len(held), len(select)) < 2
        or min(select.min(), held.min()) < 0
        or max(select.max(), held.max()) >= len(x)
        or len(y) != len(x)
        or len(site) != len(x)
        or y.shape[1] % 2
        or level <= 0
    ):
        raise ValueError("need disjoint historical context and validation")
    train = torch.as_tensor(select, device=x.device)
    test = torch.as_tensor(held, device=x.device)
    val_site = site[held]
    z = x[train]
    site_train = site[select]
    valid = x[test].clone()
    for k in np.unique(val_site):
        if k not in site_train:
            raise ValueError("unknown historical site")
        valid[val_site == k] -= z[site_train == k].mean(0)
    valid = clip_norm(valid)
    mean, squared = product_predictions(z, y[train], site_train, valid, level=level)
    scale = (
        remove_means(y[train], site_train).square().mean(0).clamp_min(1.0e-12).sqrt()
    )
    truth = remove_means(y[test], val_site) / scale
    out = {}
    for name, pred in (("main", mean), ("joint", mean + squared)):
        pred = remove_means(pred, val_site)
        improvement = pred * (2 * truth - pred)
        g = improvement.reshape(len(pred), -1, 2).mean((0, 1))
        out[name + "_mid"], out[name + "_contrast"] = g.cpu().tolist()
    return out
