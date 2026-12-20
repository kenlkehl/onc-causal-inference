"""Tensor implementation of the two-arm single-effect working regressions.

The model, priors and update order follow oci.estimator_lab.joint. All
large training arrays remain on the requested device through the fit.
Use double precision to isolate compute changes from precision changes.
"""

import numpy as np
import torch
from scipy.special import logit

from oci.estimator_lab.joint import DEFAULT
from oci.estimator_lab.sparse import patterns


def covariance(info, prior, weights, cov):
    """Conditional covariance for shared, one-sided and differing predictors."""
    a, b, c = cov.T.unsqueeze(2)
    i, j = info.T.unsqueeze(1)
    cross = (a * b - c * c).clamp_min(0.0)
    det = 1.0 + i * a + j * b + i * j * cross
    offset = weights[:, None] + prior[None, :] - 0.5 * torch.log(det)
    return (a + j * cross) / det, (b + i * cross) / det, c / det, offset


def update(stats, score, background):
    a, b, c, offset = stats
    x, y = score.T
    mx = x * a + y * c
    my = y * b + x * c
    logw = offset + 0.5 * (mx * x + my * y)
    peak = logw.amax().clamp_min(0)
    w = (logw - peak).exp()
    w /= w.sum() + background * (-peak).exp()
    return torch.stack(((mx * w).sum(0), (my * w).sum(0)), dim=1)


def array(v, device):
    item = np.asarray(v, dtype=np.float64, order="C")
    if not item.flags.writeable:
        item = item.copy()
    return torch.as_tensor(item, device=device)


@torch.no_grad()
def mean_prediction(lib, t, y, opt=DEFAULT, *, device="cuda"):
    """Mirror the factual regression. Returns a NumPy matrix on the CPU."""
    n = len(t)
    membership = np.column_stack((1.0 - t, t))
    counts = membership.sum(0)
    if not np.all((t == 0) | (t == 1)) or not np.all(counts > 0) or y.shape != (n,):
        raise ValueError("expected a factual study with both treatments")
    level = membership.T @ y / counts
    if not lib.terms.shape[1]:
        return np.broadcast_to(level, (len(lib.terms) - n, 2)).copy()
    scale = max(1.0e-6, np.std(y - membership @ level))
    linear = not opt.nonlinear
    initial = (
        level if linear else logit((level.clip(0, 1) * counts + 0.5) / (counts + 1.0))
    )
    normal, cov = patterns(
        scale if linear else 1.8, opt.effect_scale, opt.effect_odds == 0.0
    )
    logweight = np.log(normal)
    if opt.effect_odds > 0.0 and opt.effect_odds != 1.0:
        multiplier = np.full(len(normal), opt.effect_odds, dtype=float)
        multiplier[:: len(multiplier) // 3] = 1.0
        logweight += np.log(multiplier)
    weights = array(logweight, device)
    variances = array(cov, device)
    values = array(lib.terms, device)
    x, q = values[:n], values[n:]
    m = array(initial, device)
    group = array(membership, device)
    y = array(y, device)
    count = array(counts, device)
    mass = array(lib.prior, device)
    treatment = group[:, 1]
    u = treatment - treatment.mean()
    strength = (x.T @ u).abs() / torch.linalg.vector_norm(u).clamp_min(1.0e-8)
    favor = (
        1.0
        - (
            -(strength - (2.0 * torch.log(1.0 / mass)).sqrt()).clamp_min(0.0).square()
        ).exp()
    )
    mass = 0.78 * mass + 0.22 * favor / favor.sum().clamp_min(1.0)
    background = 0.85 + (1.0 - mass.sum())
    prior = torch.log(mass)
    pieces = values.new_zeros((opt.effects, n))
    beta = values.new_zeros((opt.effects, x.shape[1], 2))
    balance = values.new_tensor([1.0, -1.0])
    for _ in range(opt.sweeps):
        offset = pieces.sum(0)
        eta = offset + group @ m
        if linear:
            var = group.T @ ((y - eta).square()) / count
            pooled = var @ count / n
            var = (count * var + 20.0 * pooled) / (count + 20.0)
            w = group / torch.maximum(var.clamp_min(0.08 * scale**2), 0.35 * pooled)
            work = y
        else:
            expected = eta.sigmoid()
            variance = (expected * (1.0 - expected)).clamp_min(0.035)
            w = group * variance[:, None]
            work = eta + ((y - expected) / variance).clamp(-15.0, 15.0)
        size = w.sum(0)
        center = w.T @ x / size[:, None]
        x0 = x - group @ center
        info = x0.square().T @ w
        post = covariance(info / opt.temper, prior, weights, variances)
        r = work - offset
        for j in range(opt.effects):
            r.add_(pieces[j])
            mu = w.T @ r / size
            score = x0.T @ (w * (r - group @ mu)[:, None]) / opt.temper
            proposal = update(post, score, background)
            beta[j].copy_(proposal)
            pieces[j].copy_(((x @ proposal) * group).sum(1))
            r.sub_(pieces[j])
        m = w.T @ r / size
        if opt.prior_precision > 0:
            shrink = (scale**2 if linear else 4.0) / opt.prior_precision
            change = (m[1] - m[0]) / (shrink + (1.0 / size).sum())
            m += balance * change / size
        if not linear:
            m.clamp_(-7.0, 7.0)
    finish = q @ beta.sum(0) + m
    out = (finish if linear else finish.sigmoid()).cpu().numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid arm regression")
    return out
