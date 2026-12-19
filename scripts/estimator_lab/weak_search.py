"""Working sparse regression on randomized outcomes and anonymous indicators.

All columns of an input outcome matrix represent distinct fits. No fitted
parameters cross between them. Nominal treatment fractions are estimated
from observations. This experiment assumes independent randomization.
"""

import numpy as np
from scipy.special import expit, logsumexp

from oci.estimator_lab.posterior import products


def shrinkage(x, z, observed, levels):
    """Fit each projection with hard and soft evidence rules.

    In orthogonal coordinates with a normal error model of known variance
    the soft fit is a mixture posterior mean. In a real binary study we
    use the empirical score variance and ignore correlation among products.
    """
    energy = (x * x).sum(0)
    covariance = x.T @ observed
    estimate = covariance / np.maximum(energy[:, None], 1.0e-9)
    var = ((x * x).T @ (observed**2)) / np.maximum(energy[:, None] ** 2, 1.0e-16)
    z2 = estimate**2 / np.maximum(var, 1.0e-12)
    nterms = np.bincount(levels, minlength=4)[levels]
    hard = estimate * np.where(z2 > 2 * np.log(20.0 * nterms[:, None]), 1.0, 0.0)
    # Independent spike plus a mixture of coefficient scales, expressed
    # in units of the variability of a single response score.
    weights = []
    multipliers = []
    for r in (0.008, 0.023, 0.065, 0.18, 0.50):
        prior = np.maximum(1.0e-12, r * r * (observed**2).mean(0, keepdims=True))
        fraction = prior / (np.maximum(var, 1.0e-12) + prior)
        weights.append(0.5 * (np.log(np.maximum(1.0 - fraction, 1.0e-14)) + z2 * fraction))
        multipliers.append(fraction)
    average = logsumexp(weights, axis=0)
    slab = np.sum(np.exp(np.asarray(weights) - average) * np.asarray(multipliers), axis=0)
    active = expit(average - np.log(5.0 * nterms[:, None]))
    soft = estimate * slab * active
    valid = energy >= 0.002 * len(x)
    return z[:, valid] @ hard[valid], z[:, valid] @ soft[valid]


def fit(prepared, q, assignment, response):
    q = np.asarray(q, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != prepared.values.shape[1]
        or not np.isfinite(q).all()
        or (abs(q) > 1).any()
    ):
        raise ValueError("invalid query means")
    y = np.asarray(response, dtype=float)
    a = np.asarray(assignment, dtype=float)
    if (
        y.ndim != 2
        or y.shape != a.shape
        or len(y) != len(prepared.values)
        or not np.isin(a, [0, 1]).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("expected a binary randomized study in each column")
    rate = a.mean(0)
    if np.any((rate <= 0) | (rate >= 1)):
        raise ValueError("missing arm")
    # Use all products, including products with zero marginal or
    # pairwise predictive power.
    raw = prepared.dictionary
    col = raw.mean(0)
    t = raw - col
    z = products(q, prepared.terms) - col
    levels = np.asarray([len(s) for s in prepared.terms], dtype=int)
    center = y.mean(0)
    delta = (a - rate) * (y - center) / (rate * (1.0 - rate))
    overall = delta.mean(0)
    d0, d1 = shrinkage(t, z, delta - overall, levels)
    _, m = shrinkage(t, z, y - center, levels)
    midpoint = center + m
    out = {}
    for model, key in [(0.0, "constant"), (d0, "hard"), (d1, "soft")]:
        tau = overall + model
        baseline = midpoint - rate * tau
        if key == "constant":
            baseline = np.clip(baseline, np.maximum(0.0, -tau), np.minimum(1.0, 1.0 - tau))
        out[key] = np.stack([baseline, baseline + tau], axis=-1).clip(0.0, 1.0)
    return out
