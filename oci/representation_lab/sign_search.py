"""A diagnostic effect estimator for a fair randomized trial on binary traits.

Use only measured signs, treatment and factual binary outcomes. The reference
law contains a null, different product orders and different nonzero strengths.
There is no adjustment for confounding. This deliberately narrow illustration
is separate from the estimator for clinical histories.
"""

from math import comb

import numpy as np
from scipy.special import expit, logsumexp

GRID = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)


def log_weight(s, n, a):
    """Log average of the likelihood ratios for the two directions."""
    g = s * np.arctanh(a)
    return n * 0.5 * np.log1p(-a * a) + np.logaddexp(g, -g) - np.log(2.0)


def weights(s, n, p):
    """Marginal shrinkage for all possible candidate orders at each score."""
    orders = range(1, min(3, p) + 1)
    grid = np.asarray(GRID, float)
    scores = np.asarray(s, dtype=float)[..., None]
    available = np.asarray(n, dtype=float)[..., None]
    if (
        p < 1
        or (available < 0).any()
        or not np.isfinite(available).all()
        or not np.isfinite(scores).all()
        or (np.abs(scores) > available).any()
    ):
        raise ValueError("invalid trial or score")
    log_bf = log_weight(scores, available, grid)
    norm = logsumexp(log_bf, axis=-1, keepdims=True)
    direction = grid * np.tanh(scores * np.arctanh(grid))
    mean = (np.exp(log_bf - norm) * direction).sum(-1)
    odds = norm[..., 0] - np.log(len(grid))
    # Half the prior mass is the null. Split the rest uniformly first
    # across orders, then across products of that order.
    return {
        k: mean * expit(odds - np.log(2 * len(orders) * comb(p, k) - 1)) for k in orders
    }


def predict(x, treatment, outcome, query, *, clip=True):
    """Unadjusted diagnostic for {-1,1} arrays. Work is cubic in the width.

    Unknown signs can be marked by NaN. A candidate product is then scored
    on complete records for that candidate. No column selection is required.
    Each coefficient receives a marginal shrinkage factor. A joint
    posterior conditioned on all scores would give different weights.
    """
    x, a, y, q = [np.asarray(v, float) for v in (x, treatment, outcome, query)]
    if (
        x.ndim != 2
        or q.ndim != 2
        or not len(q)
        or x.shape[1] != q.shape[1]
        or min(x.shape) < 1
    ):
        raise ValueError("incompatible sign matrices")
    n, p = x.shape
    if (
        a.shape != (n,)
        or y.shape != (n,)
        or any(not np.isin(v, [0.0, 1.0]).all() for v in (a, y))
    ):
        raise ValueError("need observed binary arms and responses")
    if any(not (np.equal(np.abs(v), 1) | np.isnan(v)).all() for v in (x, q)):
        raise ValueError("binary traits must be -1, +1 or missing")
    incomplete = np.isnan(x).any()
    x = np.nan_to_num(x)
    q = np.nan_to_num(q)
    r = (2 * a - 1) * (2 * y - 1)
    table = weights(np.arange(-n, n + 1, 2, dtype=float), n, p)

    def lookup(scores, order):
        return table[order][(scores.astype(np.int64) + n) // 2]

    def pairs(features, rows, score, order):
        products = features.T @ (features * score[:, None])
        if incomplete:
            available = np.abs(features)
            count = available.T @ (available * np.abs(score)[:, None])
            raw = weights(products, count, p)[order]
        else:
            raw = lookup(products, order)
        coeff = np.triu(raw, k=1)
        return np.einsum("ij,ij->i", rows @ coeff, rows)

    single = (
        weights(x.T @ r, np.abs(x).sum(0), p)[1] if incomplete else lookup(x.T @ r, 1)
    )
    z = q @ single
    if p > 1:
        z += pairs(x, q, r, 2)
    for j in range(p - 2):
        z += q[:, j] * pairs(x[:, j + 1 :], q[:, j + 1 :], r * x[:, j], 3)
    return z.clip(-1.0, 1.0) if clip else z
