"""Borrow only the direction a product search has evidence for.

The regression has already predicted both arms. Its mean and the component of
the contrast perpendicular to the product forecast on the reference patients
should survive a one-term correction. Bounded outcomes additionally require
projection to the valid range. This file has no simulator dependencies.
"""

from math import log

import numpy as np
from scipy.special import expit

from oci.estimator_lab import adaptive
from oci.estimator_lab.adjustment import crossfit
from oci.estimator_lab.basis import basis

from . import guided

METHODS = (
    "locked",
    "mixture",
    "all_direction",
    "third",
    "third_direction",
    "additional",
)
PROBABILITIES = (0.25, 0.4, 0.35)


def product_orders(study, *, device="cpu", block=768):
    """Keep predictions conditional on product order from the original search."""
    y, supported, _ = adaptive._signal(study)
    if not all(supported):
        raise ValueError("insufficient follow-up")
    view = basis(study)
    x = np.column_stack((view.raw, view.sources, view.missing))
    if not x.shape[1]:
        empty = guided.Search(np.zeros(len(x)), 0.0, 0.0, 0)
        return [empty for _ in PROBABILITIES]
    adjustment = crossfit(study, y)
    score = adjustment.u * adjustment.r
    weight = adjustment.r**2
    mean = score.sum() / weight.sum()
    by_order = [[] for _ in PROBABILITIES]
    for _, transformed in guided.transformations(x, study.n):
        q = guided.main_prior(transformed[: study.n], study.a, y - study.a * mean)
        for j, terms in enumerate(by_order):
            answer = guided.integrate(
                transformed, score, weight, q, j + 1, device=device, block=block
            )
            terms.append(guided.mix([answer[k] for k in guided.PRIORS], [0.5, 0.5]))
    return [guided.mix(v, [0.4, 0.4, 0.2]) for v in by_order]


def changes(t, s, size):
    """Return full replacement, projected replacement and orthogonal addition.

    For centered forecasts t and s the projected replacement changes only P_s t.
    Addition uses (I - P_t)s, leaving the linear projection onto t unchanged.
    Learn the two scalar coefficients on the reference rows only.
    """
    if (
        t.ndim != 1
        or t.shape != s.shape
        or not 0 < size < len(t)
        or not np.isfinite(t).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("invalid directions")
    t = t - t[:size].mean()
    s = s - s[:size].mean()
    a, b = t[:size], s[:size]
    ta, sb, same = a @ a, b @ b, a @ b
    scale = 64 * np.finfo(float).eps * max(ta, sb, np.finfo(float).tiny)
    if sb <= scale:
        return s - t, np.zeros_like(s), np.zeros_like(s)
    return s - t, (1.0 - same / sb) * s, s - (same / ta) * t if ta > scale else s


def update(reference, fit, indices, study, scale):
    upper = None if study.outcome == "continuous" else study.unit
    size = len(indices)
    proposal = np.r_[fit.delta[indices], fit.delta[study.n :]] * study.unit
    diff = reference[:, 1] - reference[:, 0]
    variations = changes(diff, proposal, size)
    return [
        guided.recenter(reference, scale * delta, size, upper=upper)[size:]
        if scale and fit.size
        else reference[size:]
        for delta in variations
    ]


def evidence(orders):
    if len(orders) != 3 or not all(np.isfinite(f.evidence) for f in orders):
        raise ValueError("need three evidence scores")
    all_terms = guided.mix(orders, PROBABILITIES)
    positive = expit(all_terms.evidence - log(9.0))
    strength = float(max(0.0, (positive - 0.1) / 0.9))
    post = np.exp([v.evidence - all_terms.evidence for v in orders]) * PROBABILITIES
    return all_terms, strength, post


def predict(study, model, *, device="cpu", block=768):
    ref, ids = guided.anchor_predictions(study, model)
    orders = product_orders(study, device=device, block=block)
    all_terms, strength, post = evidence(orders)
    thirds = float(strength * post[2]) if orders[2].size else 0.0
    full, full_projected, _ = update(ref, all_terms, ids, study, strength)
    third, projected, orthogonal = update(ref, orders[2], ids, study, thirds)
    results = dict(
        zip(
            METHODS,
            (ref[len(ids) :], full, full_projected, third, projected, orthogonal),
            strict=True,
        )
    )
    info = {
        "common_mass": strength,
        "triple_mass": thirds,
        **{f"order{d}": float(x) for d, x in enumerate(post, 1)},
        **{f"log{d}": v.evidence for d, v in enumerate(orders, 1)},
    }
    return results, info
