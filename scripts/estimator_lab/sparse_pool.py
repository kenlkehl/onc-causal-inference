"""Hierarchical selection of signed products from factual observations.

This module is for the binary randomized diagnostic. The normal approximation
treats centred projections as independent. Correlated proxies and poorly
measured coordinates can violate that assumption.
"""

import numpy as np
from scipy.special import expit, logsumexp

from oci.estimator_lab.posterior import products

from .weak_search import shrinkage

SPARSITY = (0.10, 0.45, 1.5, 4.0)
WEIGHTS = (0.20, 0.40, 0.30, 0.10)
NULL = (0.5, 0.9, 0.99)


def shrink(b, var, scale):
    """Conditional mean given a nonzero coefficient and marginal log evidence."""
    z2 = b * b / var
    fraction = []
    logratio = []
    for tau in (0.008, 0.023, 0.065, 0.18, 0.50):
        prior = np.maximum(1.0e-12, scale * tau**2)
        w = prior / (prior + var)
        fraction.append(w)
        logratio.append(0.5 * (np.log(np.maximum(1.0e-14, 1.0 - w)) + z2 * w))
    den = logsumexp(logratio, axis=0)
    weight = (np.exp(np.asarray(logratio) - den) * np.asarray(fraction)).sum(0)
    return weight * b, den - np.log(len(fraction))


def inclusions(logbf, order, *, null=NULL, sparsity=SPARSITY, weights=WEIGHTS):
    """Marginal inclusion probabilities for a mixture with a point mass on no terms."""
    if (
        len(sparsity) != len(weights)
        or not np.isclose(sum(weights), 1.0)
        or min(weights) <= 0
        or min(sparsity) <= 0
    ):
        raise ValueError("invalid active prior")
    if min(null) <= 0 or max(null) >= 1:
        raise ValueError("invalid null prior")
    if not len(order):
        return [np.zeros_like(logbf) for _ in null]
    n = np.bincount(order, minlength=4)
    cost = np.log(n[order] * np.sum(n > 0))[:, None]
    evidence = []
    probability = []
    for s, p in zip(sparsity, weights, strict=True):
        lo = np.log(s) - cost
        evidence.append(np.log(p) + (np.logaddexp(0.0, lo + logbf) - np.logaddexp(0.0, lo)).sum(0))
        probability.append(expit(lo + logbf))
    marginal = logsumexp(evidence, axis=0)
    conditional = np.sum(np.exp(np.asarray(evidence) - marginal)[:, None, :] * probability, axis=0)
    return [conditional * expit(marginal + np.log1p(-p0) - np.log(p0)) for p0 in null]


def fit(prepared, query, a, y):
    """Separate randomized studies in columns. No information passes between fits."""
    a = np.asarray(a, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        a.ndim != 2
        or y.shape != a.shape
        or len(y) != len(prepared.values)
        or not np.isin(a, [0.0, 1.0]).all()
        or not np.isin(y, [0.0, 1.0]).all()
    ):
        raise ValueError("expected binary outcomes and assignments")
    p = a.mean(0)
    if np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("missing arm")
    t = prepared.dictionary
    center = t.mean(0)
    z = products(query, prepared.terms) - center
    x = t - center
    levels = np.array([len(s) for s in prepared.terms], int)
    yy = y - y.mean(0)
    response = (a - p) * yy / (p * (1.0 - p))
    delta = response - response.mean(0)
    energy = np.sum(x * x, axis=0)
    eligible = energy >= 0.002 * len(x)
    xx = x[:, eligible]
    den = energy[eligible, None]
    slope = (xx.T @ delta) / den
    var = np.maximum(((xx * xx).T @ (delta * delta)) / (den**2), 1.0e-12)
    coefficient, logbf = shrink(slope, var, (delta * delta).mean(0)[None, :])
    _, baseline = shrinkage(x, z, yy, levels)
    baseline += y.mean(0)
    results = {}
    for p0, inc in zip(NULL, inclusions(logbf, levels[eligible]), strict=True):
        tau = response.mean(0) + z[:, eligible] @ (inc * coefficient)
        results["pool_" + str(round(p0 * 100))] = np.stack(
            [baseline - p * tau, baseline + (1.0 - p) * tau], axis=-1
        ).clip(0.0, 1.0)
    return results
