"""Correct the component of a hybrid treatment forecast along a supported product.

Fit an approximate one-product model using cross-fitted residuals. For each
product, keep the hybrid forecast orthogonal to that product and replace only
its slope. Average the resulting changes under the same prior for every study.
All studies include an explicit no-update model.
"""

from dataclasses import dataclass, replace
from math import comb, log

import numpy as np
import torch

from oci.estimator_lab import adaptive, adjustment, network

from .threshold_products import layout

SCALES = (0.025, 0.075, 0.2, 0.5, 1.0)
CUTS = (0.25, 0.5, 0.75)
PROBS = (0.25, 0.5, 0.25)
METHODS = ("hybrid", "project", "half", "products", "fixed")


def cut_scores(x, query):
    """Signed threshold contrasts, with boundaries and tie mass fitted on x."""
    x = np.asarray(x, float)
    query = np.asarray(query, float)
    if (
        x.ndim != 2
        or x.shape[0] < 2
        or x.shape[1] == 0
        or query.ndim != 2
        or x.shape[1] != query.shape[1]
        or not len(query)
        or np.isinf(x).any()
        or np.isinf(query).any()
    ):
        raise ValueError("inconsistent covariates")
    z = np.concatenate([x, query])
    out = np.zeros((*z.shape, len(CUTS)))
    for j, col in enumerate(x.T):
        known = np.sort(col[np.isfinite(col)])
        if not known.size or known[0] == known[-1]:
            continue
        mask = np.isfinite(z[:, j])
        a = z[mask, j]
        if not ((known > known[0]) & (known < known[-1])).any():
            out[mask, j] = np.sign(a - (0.5 * known[0] + 0.5 * known[-1]))[:, None]
            continue
        left = np.searchsorted(known, a) / len(known)
        right = np.searchsorted(known, a, side="right") / len(known)
        # If the test value is absent from training, its empirical percentile
        # interval is a point. The value at an exact threshold is neutral.
        for k, cut in enumerate(CUTS):
            lower = np.maximum(0.0, cut - left)
            frac = np.divide(
                lower, right - left, out=np.zeros_like(lower), where=right > left
            )
            out[mask, j, k] = np.where(
                right > left, 1 - 2 * frac.clip(0.0, 1.0), np.sign(left - cut)
            )
    return out[: len(x)], out[len(x) :]


@dataclass(frozen=True)
class Changes:
    increment: np.ndarray
    product: np.ndarray
    mass: np.ndarray
    terms: int


def _inputs(r, u, hybrid):
    """Build the sufficient-statistic weights once, in the response's units."""
    r, u, h = (np.asarray(a, dtype=float) for a in (r, u, hybrid))
    if (
        r.ndim != 1
        or r.shape != u.shape
        or r.shape != h.shape
        or not np.isfinite([r, u, h]).all()
        or np.abs(r).max() > 1.0
        or float(r @ r) < 1.0e-10
    ):
        raise ValueError("invalid nuisance residuals")
    w = r * r
    s = r * (u - r * ((r @ u) / w.sum()))
    c = w * (h - (w @ h) / w.sum())
    # Global reference variance and per-feature sandwich estimates are
    # conditional approximations. The search does not use the query labels.
    v = max((s @ s) / w.sum(), 1.0e-6)
    return (
        np.column_stack([np.ones_like(w), w, s, c, s * s]),
        np.column_stack([w, s * s]),
        v,
    )


def _slopes(m, q, totals, variance, log_prior):
    """Log evidence and slope per term, integrated over the prior widths."""
    mean = m[0] / totals[0]
    center = m[1] / totals[1]
    energy = q[0] - center * m[1]
    # The mean of the residualized score is zero by construction.
    sandwich = q[1] + center * (center * totals[4] - 2 * m[4])
    # In near-constant columns an apparent tiny positive energy can come
    # from roundoff. Such a product supplies no evidence or correction.
    active = energy > 64 * torch.finfo(energy.dtype).eps * totals[1]
    safe = torch.where(active, energy, 1.0)
    v = torch.clamp(sandwich / safe, min=0.5 * variance)
    energy = torch.where(active, energy, 0.0)
    score = torch.where(active, m[2], 0.0)
    old = torch.where(active, m[3] / safe, 0.0)
    mass = None
    for width in SCALES:
        a = width**2
        slope = score * (a / (v + energy * a))
        ev = 0.5 * (score * slope / v - torch.log1p(energy * (a / v)))
        if mass is None:
            mass = ev
            coef = slope
        else:
            coef = torch.lerp(coef, slope, torch.sigmoid(ev - mass))
            mass = torch.logaddexp(mass, ev)
    return mass + log_prior - log(len(SCALES)), torch.stack([coef - old, coef]), mean


class _Sum:
    """Running normalization over models. Never allocate a patient by triple array."""

    def __init__(self, rows, options, total, variance):
        self.total = total
        self.variance = variance
        self.high = torch.tensor(-log(2), **options)
        self.mass = torch.tensor([1.0, 0.0, 0.0, 0.0], **options)
        self.offset = torch.zeros(2, **options)
        self.pred = torch.zeros((2, rows), **options)

    def add(self, order, moments, squares, prior, z, left=None):
        value, slopes, mean = _slopes(
            moments, squares, self.total, self.variance, prior
        )
        high = torch.maximum(self.high, value.max())
        change = torch.exp(self.high - high)
        self.high = high
        weights = torch.exp(value - high)
        self.mass.mul_(change)
        self.mass[order].add_(weights.sum())
        slopes.mul_(weights)
        self.offset.mul_(change).add_((slopes * mean).flatten(1).sum(-1))
        self.pred.mul_(change)
        if left is None:
            self.pred.addmm_(slopes, z.T)
        else:
            for dst, coef in zip(self.pred, slopes, strict=True):
                dst.add_((z * (left @ coef.T)).sum(1))

    def finish(self, terms):
        scale = self.mass.sum()
        y = ((self.pred - self.offset[:, None]) / scale).cpu().numpy()
        prob = (self.mass / scale).cpu().numpy()
        if not np.isfinite(y).all() or not np.isclose(prob.sum(), 1, atol=1.0e-5):
            raise ArithmeticError("invalid product evidence")
        return Changes(*y, prob, terms)


@torch.no_grad()
def search(
    x, query, r, u, hybrid, *, prior=PROBS, device="cpu", dtype=torch.float64, batch=512
):
    """Average all signed products without preselecting measurements.

    x and query are shaped people by measurement by alternative threshold.
    The units of u and hybrid must be the same (typically response SDs).
    r is observed treatment minus its predicted probability.
    """
    first, second, variance = _inputs(r, u, hybrid)
    prior = np.asarray(prior, dtype=float)
    if (
        dtype not in (torch.float32, torch.float64)
        or prior.ndim != 1
        or not prior.size
        or not (prior > 0).all()
        or not np.isclose(prior.sum(), 1.0, atol=1.0e-10, rtol=0)
    ):
        raise ValueError("bad prior or precision")
    opts = {"device": device, "dtype": dtype}
    choices = len(prior)
    a, z = (np.asarray(t) for t in (x, query))
    if (
        a.ndim != 3
        or z.ndim != 3
        or a.shape[1:] != z.shape[1:]
        or not len(z)
        or len(a) != len(first)
        or len(a) < 2
        or a.shape[2] != choices
        or not a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(z).all()
        or np.abs(a).max() > 1.000001
        or np.abs(z).max() > 1.000001
    ):
        raise ValueError("invalid product feature arrays")
    n, p, _ = a.shape
    obs = torch.as_tensor(a.reshape(n, -1), **opts)
    new = torch.as_tensor(z.reshape(len(z), -1), **opts)
    weights = torch.as_tensor(first.T.copy(), **opts)
    squares = torch.as_tensor(second.T.copy(), **opts)
    b, c, blocks, _ = layout(p, choices, batch)
    b, c = (torch.as_tensor(v, device=device) for v in (b, c))
    logw = torch.as_tensor(np.log(prior), **opts).repeat(p)
    output = _Sum(len(z), opts, weights.sum(1), variance)
    num = min(p, 3)

    def intercept(k):
        return -log(2 * num * comb(p, k))

    def pairs(X, sl):
        return X.index_select(1, b[sl]) * X.index_select(1, c[sl])

    def single(k, f, g, log_prior):
        output.add(k, weights @ f, squares @ f.square(), log_prior, g)

    single(1, obs, new, logw + intercept(1))
    pair_mass = logw[b] + logw[c]
    for start in range(0, len(b), batch):
        sl = slice(start, start + batch)
        single(2, pairs(obs, sl), pairs(new, sl), pair_mass[sl] + intercept(2))
    if blocks:
        # All moments are GEMMs on the same batch of pairs. Ineligible
        # triple entries within each rectangular block have zero prior.
        col = torch.arange(p * choices, device=device) // choices
        linear = weights[:, :, None] * obs
        quad = squares[:, :, None] * obs.square()
        for t in blocks:
            sl = slice(t.start, t.end)
            size = t.width
            f = pairs(obs, sl)
            mass = pair_mass[sl, None] + logw[None, :size] + intercept(3)
            mass.masked_fill_(col[None, :size] >= b[sl, None] // choices, -torch.inf)
            output.add(
                3,
                f.T @ linear[:, :, :size],
                f.square().T @ quad[:, :, :size],
                mass,
                pairs(new, sl),
                new[:, :size],
            )
    terms = sum(comb(p, k) * choices**k for k in range(1, num + 1))
    return output.finish(terms)


def revise(level, difference, *, bounded):
    """Leave mean prognosis fixed, constraining both risks if necessary."""
    mid = level.mean(1)
    raw = np.asarray(difference)
    if bounded:
        limit = 2 * np.minimum(mid, 1 - mid)
        raw = np.clip(raw, -limit, limit)
    return np.column_stack([mid - 0.5 * raw, mid + 0.5 * raw])


def predict(study, model, *, device="cpu", dtype=torch.float64, batch=512):
    """Use only the original factual study. No policy flag or true propensity."""
    # Predictions on the context are used only to describe the function
    # being corrected. They are not held-out evaluations of accuracy.
    all_rows = replace(study, query=np.vstack((study.x, study.query)))
    result = network.predict(all_rows, model)
    full = np.column_stack([result["mu0"], result["mu1"]]) / study.unit
    delta = full[:, 1] - full[:, 0]
    level = full[study.n :]
    h = delta[study.n :]
    avg = float(delta[: study.n].mean())
    y, support, _ = adaptive._signal(study)
    if not all(support):
        raise ValueError("unsupported time horizon")
    fit = adjustment.crossfit(study, y)
    scale = max(float(y.std()), 1.0e-8)
    x, q = cut_scores(study.x, study.query)
    changes = search(
        x,
        q,
        fit.r,
        fit.u / scale,
        delta[: study.n] / scale,
        device=device,
        dtype=dtype,
        batch=batch,
    )
    correction = changes.increment.astype(float) * scale
    alt = {
        "project": h + correction,
        "half": h + 0.5 * correction,
        "products": avg + changes.product.astype(float) * scale,
        "fixed": np.broadcast_to(avg, h.shape),
    }
    bounded = study.outcome != "continuous"
    methods = {"hybrid": level * study.unit}
    methods.update(
        {k: revise(level, v, bounded=bounded) * study.unit for k, v in alt.items()}
    )
    return methods, changes
