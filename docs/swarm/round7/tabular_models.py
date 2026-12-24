"""Optional sparse adjustment candidates on baseline measurements.

The Gaussian regression is a working prediction model. A continuous column
contributes its standardized value and a split around its training median.
Their products can enter without a detectable individual association.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from oci.swarm_pipeline.sparse_prior import _fit_adaptive
from oci.swarm_pipeline.sparse_score import _score_dictionary


def _basis(x, n):
    """Use fitting rows only for standardization, missingness and cut points."""
    good = np.isfinite(x)
    count = good[:n].sum(axis=0)
    mean = np.where(good[:n], x[:n], 0.0).sum(axis=0) / np.maximum(count, 1)
    centered = np.where(good, x - mean, 0.0)
    scale = np.sqrt((centered[:n] ** 2).mean(axis=0))
    keep = scale > 1e-10
    z = np.clip(centered[:, keep] / scale[keep], -6.0, 6.0)
    # A two-level variable already gives a split. Keep ties neutral.
    train = x[:n, keep]
    lo = np.where(good[:n, keep], train, np.inf).min(axis=0)
    hi = np.where(good[:n, keep], train, -np.inf).max(axis=0)
    split = np.any((train > lo) & (train < hi), axis=0)
    observed = np.where(good[:, keep][:, split], x[:, keep][:, split], np.nan)
    cut = np.nanmedian(observed[:n], axis=0)
    step = np.sign(np.where(np.isfinite(observed), observed - cut, 0.0))
    missing = (~good[:, (count > 0) & (count < n)]).astype(float)
    extra = np.column_stack((step, missing))
    extra -= extra[:n].mean(axis=0)
    return np.column_stack((z, extra))


def _predict(x, target, groups, binary):
    """Leave one unpenalized intercept per group, sharing all slopes."""
    n = len(target)
    means = np.array([target[g].mean() for g in groups])
    residual = target.copy()
    for g, value in zip(groups, means, strict=True):
        residual[g] -= value
    f = np.zeros(len(x))
    if n >= 24 and x.shape[1] and np.linalg.norm(residual) > 1e-10:
        # Give a measured column and its quantile contrast the same total
        # scan budget as two copies of the ordinary sparse dictionary.
        main, i, j, mass = _score_dictionary(x[:n], np.ones(n), residual, main_cap=768)
        z = np.column_stack((x[:, main], x[:, i] * x[:, j]))
        design = z[:n].copy()
        for g in groups:
            design[g] -= design[g].mean(axis=0)
        norms = np.linalg.norm(design, axis=0)
        valid = norms > 1e-8 * np.sqrt(n)
        beta = _fit_adaptive(design[:, valid] / norms[valid], residual, mass[valid])
        f = np.einsum("ij,j->i", z[:, valid], beta / norms[valid])
    for g, value in zip(groups, means, strict=True):
        delta = f[n:] - f[:n][g].mean()
        if binary:
            # Use a one-step logistic link, matching value and derivative at
            # the training group mean. The stack still fits its own weights.
            p = np.clip(value, 1e-4, 1.0 - 1e-4)
            if value in (0.0, 1.0):
                yield np.full(len(delta), p)
            else:
                yield np.clip(
                    expit(logit(p) + delta / (p * (1.0 - p))), 1e-6, 1.0 - 1e-6
                )
        else:
            yield value + delta


def sparse_nuisance(x_train, x_eval, treatment, outcome=None, *, binary=False):
    """Return assignment and, if requested, two pooled outcome predictions."""
    a = np.asarray(treatment, dtype=float)
    if not len(a) or a.shape != (len(x_train),) or not np.isin(a, (0, 1)).all():
        raise ValueError("Expected one binary assignment per training row")
    x = _basis(np.vstack((x_train, x_eval)).astype(float, copy=False), len(a))
    all_rows = np.ones(len(a), dtype=bool)
    (q,) = _predict(x, a, (all_rows,), True)
    if outcome is None:
        return q, None, None
    y = np.asarray(outcome, dtype=float)
    if (
        y.shape != a.shape
        or not np.isfinite(y).all()
        or (binary and not np.isin(y, (0, 1)).all())
    ):
        raise ValueError(
            "Expected one finite outcome per training row matching its type"
        )
    if np.ptp(a) == 0:
        (m,) = _predict(x, y, (all_rows,), binary)
        return q, m, m.copy()
    mu0, mu1 = _predict(x, y, (a < 0.5, a >= 0.5), binary)
    return q, mu0, mu1
