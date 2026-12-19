"""Soft interaction search on a randomized binary trial.

The signs of unknown factors are uncertain when patient histories contain
measurement error. Integrate a range of transition widths, subsets and
effect magnitudes. No simulator import and no target-study roles or truths.
"""

from itertools import combinations

import numpy as np
from scipy.special import erf, logsumexp


def warps(x, query, width):
    if width == 0:
        return np.where(x >= 0.0, 1.0, -1.0).astype(np.float32), np.where(
            query >= 0.0, 1.0, -1.0
        ).astype(np.float32)
    return erf(x / (np.sqrt(2.0) * width)).astype(np.float32), erf(
        query / (np.sqrt(2.0) * width)
    ).astype(np.float32)


def rules(p, order=3):
    if not 1 <= order <= 3 or not 1 <= p <= 64:
        raise ValueError("pilot covers up to 64 variables and third order")
    return np.array(
        [(p,) * (3 - k) + ix for k in range(1, order + 1) for ix in combinations(range(p), k)],
        dtype=np.int32,
    )


def moments(x, h, terms):
    """Only need the linear and quadratic moments of each centered product.

    Contract features using ordinary matrix multiplication. No need for a
    patient by all triples tensor and no prior univariate screen.
    """
    n = len(x)
    p = x.shape[1]
    t = np.ones((p + 1, n), np.float32)
    t[:-1, :] = x.T
    ij, u = np.unique(terms[:, :2], axis=0, return_inverse=True)
    r = t[ij[:, 0]] * t[ij[:, 1]]
    # h has independent columns, one per trial. Use a float64 sum for
    # the treatment mean and float32 batched matrix products for the search.
    values = np.ones((len(h), 1 + h.shape[1]), np.float32)
    values[:, 1:] = h - h.mean(0)
    final = (t.T[:, :, None] * values[:, None, :]).reshape(n, -1)
    totals = (r @ final).reshape(len(ij), p + 1, -1)[u, terms[:, 2]].astype(float)
    sec = ((r * r) @ (t * t).T)[u, terms[:, 2]].astype(float)
    center = totals[:, 0] / n
    return totals[:, 1:], np.maximum(0.0, sec - center**2 * n), center


def evidence(dot, energy, scales):
    """Mixture of one-dimensional sub-Gaussian likelihood bounds."""
    r = scales[:, None, None] ** 2
    div = 1.0 + r * energy[None, :, None]
    coef = r * dot[None, :, :] / div
    log_score = 0.5 * (coef * dot[None, :, :] - np.log(div))
    log_weight = logsumexp(log_score, axis=0)
    tab = np.sum(coef * np.exp(log_score - log_weight), axis=0)
    return log_weight - np.log(len(scales)), tab


def project(z, terms, center, coef):
    # Evaluate the weighted average without ever selecting a single winner.
    input = np.ones((z.shape[1] + 1, len(z)), np.float32)
    input[:-1] = z.T
    pred = np.zeros((len(z), coef.shape[1]))
    for start in range(0, len(terms), 384):
        subset = slice(start, start + 384)
        a, b, c = terms[subset].T
        v = input[a] * input[b] * input[c]
        pred += v.T @ coef[subset].astype(np.float32)
    return pred - center @ coef


def fit(
    x,
    h,
    query,
    *,
    widths=(0.0, 0.18, 0.43, 1.0),
    amplitudes=(0.012, 0.032, 0.085, 0.22),
    order=3,
    odds=1.0,
    intercept=True,
):
    """One independent fit per column.

    h=(2A-1)(2Y-1) for assignment probability one half. The mean of
    h estimates the average effect. With intercept=False the patient
    deviations are reported about zero, for the centered benchmark only.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float).reshape(len(x), -1)
    query = np.asarray(query, dtype=float)
    if (
        len(x) < 4
        or x.ndim != 2
        or x.shape[1] != query.shape[1]
        or not np.isin(h, [-1.0, 1.0]).all()
    ):
        raise ValueError("expected a design and sign responses")
    if not (np.isfinite(x).all() and np.isfinite(query).all() and np.isfinite(odds) and odds > 0.0):
        raise ValueError("nonfinite input")
    if not len(widths) or min(widths) < 0.0 or not len(amplitudes) or min(amplitudes) <= 0:
        raise ValueError("invalid scales")
    terms = rules(x.shape[1], order)
    base = x.mean(0)
    unit = x.std(0)
    raw = (x - base) / np.maximum(unit, 1.0e-12)
    new = (query - base) / np.maximum(unit, 1.0e-12)
    scale = np.asarray(amplitudes)
    all_scores = []
    all_vectors = []
    for w in widths:
        feature, other = warps(raw, new, w)
        dot, energy, ex = moments(feature, h, terms)
        logw, v = evidence(dot, energy, scale)
        all_scores.append(logw)
        all_vectors.append((other, ex, v))
    mass = np.stack(all_scores) - np.log(len(widths) * len(terms))
    log_e = logsumexp(mass, axis=(0, 1))
    normalizer = np.logaddexp(-np.log(odds), log_e)
    result = np.zeros((len(query), h.shape[1]))
    for (z, center, coef), weight in zip(all_vectors, mass, strict=True):
        result += project(z, terms, center, coef * np.exp(weight - normalizer))
    if intercept:
        result += h.mean(0)
    return result.clip(-1.0, 1.0), log_e
