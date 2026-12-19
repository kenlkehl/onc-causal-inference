"""Link isolated groups of wordings by comparing learned directions in meaning.

This is an optional strong-shift correction. In disconnected wordings, even
perfect recovery within each stratum leaves a permutation and sign ambiguity.
The alignment uses a frozen external sentence embedding, or literal language
overlap when that is the only source of information.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .incidence import Incidence
from .shared_language import conditioned


def strata(x):
    """Identify an unusually strong, broad partition in the patient-word matrix."""
    n, m = x.shape
    if n < 200 or m < 40:
        return None
    p = x.mean(0)
    z = (x - p) / np.sqrt(np.maximum(0.0025, p * (1.0 - p)))
    value, v = np.linalg.eigh(z.T @ z / len(z))
    if value[-1] < 4.0 * (1.0 + np.sqrt(m / n)) ** 2:
        return None
    score = z @ v[:, -1]
    side = score > np.median(score)
    for _ in range(10):
        if min(side.mean(), 1.0 - side.mean()) < 0.12:
            return None
        cut = 0.5 * (score[side].mean() + score[~side].mean())
        new = score > cut
        if np.array_equal(side, new):
            break
        side = new
    if min(side.mean(), 1.0 - side.mean()) < 0.12:
        return None
    a = x[side].mean(0)
    b = x[~side].mean(0)
    mask = np.minimum(a, b) <= 0.075 * np.maximum(a, b)
    if mask.mean() < 0.64:
        return None
    pairs = []
    for s, usage, other in [(side, a, b), (~side, b, a)]:
        col = (usage >= 0.02) & (usage <= 0.98) & (other < usage)
        if col.sum() < 16:
            return None
        pairs.append((s, col))
    return pairs


def unit(x):
    return x / np.maximum(1.0e-9, np.linalg.norm(x, axis=1, keepdims=True))


def signatures(v, b):
    v = unit(v - v.mean(0))
    pos = np.maximum(b.T, 0)
    neg = np.maximum(-b.T, 0)
    plus = pos @ v / np.maximum(1.0e-9, pos.sum(1, keepdims=True))
    minus = neg @ v / np.maximum(1.0e-9, neg.sum(1, keepdims=True))
    return unit(plus + minus), unit(plus - minus)


def map_groups(first, second, threshold=0.18):
    topic = first[0] @ second[0].T
    direction = first[1] @ second[1].T
    similarity = topic + np.abs(direction)
    left, right = linear_sum_assignment(-similarity)
    use = (similarity[left, right] >= threshold) & (np.abs(direction[left, right]) > 1.0e-7)
    return left[use], right[use], np.sign(direction[left[use], right[use]])


def bridge(x, vectors, *, limit=32):
    """Align recurring alternatives across two very different language groups.

    If evidence for a split is weak, decline. Use no words from queries to
    learn the two vocabularies or their alignment. Keep unmatched factors
    separate. The language model can still orient a factor incorrectly.
    """
    x = np.asarray(x, dtype=float)
    if (
        vectors.ndim != 2
        or x.ndim != 2
        or len(vectors) != x.shape[1]
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("misaligned language inputs")
    split = strata(x)
    if split is None:
        return None
    blocks = []
    for side, col in split:
        local = x[side][:, col]
        model, _ = conditioned(local, estimator="pool", limit=limit)
        if not model.axes.shape[1]:
            return None
        sig = signatures(vectors[col], model.axes)
        coeff = np.zeros((x.shape[1], model.axes.shape[1]))
        coeff[col] = model.axes
        bias = model.bias - model.center @ model.axes
        blocks.append((sig, coeff, bias, side.mean(), model.noise))
    (s, a, b, alpha, noise), (t, c, d, beta, alt) = blocks
    left, right, sign = map_groups(s, t)
    if not len(left):
        return None
    independent = np.setdiff1d(np.arange(c.shape[1]), right)
    coeff = a.copy()
    coeff[:, left] += sign * c[:, right]
    offset = b.copy()
    offset[left] = alpha * b[left] + beta * sign * d[right]
    coeff = np.column_stack([coeff, c[:, independent]])[:, :limit]
    p = x.mean(0)
    bias = np.r_[offset, d[independent]][:limit] + p @ coeff
    w = np.ones_like(bias)
    return Incidence(p, coeff, w, w * 0.5, max(noise, alt), bias)
