"""All-triples search over thresholded context variables with bounded memory."""

from math import comb

import numpy as np
from numba import njit

from .signs import bits, population


@njit(cache=True)
def _scan(x, targets, n, fraction, limit):
    p, w = x.shape
    winners = np.full((3, limit, 3), -1, np.int64)
    best = np.full((3, limit), -1.0, np.float64)
    last = np.zeros(3, np.int64)
    pair = np.empty(w, np.uint64)
    scale = n / np.maximum(0.005, fraction * (1.0 - fraction))
    counts = np.empty(3, np.int64)
    for i in range(p - 2):
        for j in range(i + 1, p - 1):
            for b in range(w):
                pair[b] = x[i, b] ^ x[j, b]
            for k in range(j + 1, p):
                negative = 0
                u = 0
                v = 0
                wgt = 0
                for b in range(w):
                    a = pair[b] ^ x[k, b]
                    negative += population(a)
                    u += population(a & targets[0, b])
                    v += population(a & targets[1, b])
                    wgt += population(a & targets[2, b])
                counts[0] = u
                counts[1] = v
                counts[2] = wgt
                if min(negative, n - negative) < max(3, n // 200):
                    continue
                denom = negative * (n - negative)
                for h in range(3):
                    value = (counts[h] - negative * fraction[h]) ** 2 * scale[h] / denom
                    j0 = last[h]
                    if value > best[h, j0]:
                        best[h, j0] = value
                        winners[h, j0, 0] = i
                        winners[h, j0, 1] = j
                        winners[h, j0, 2] = k
                        last[h] = best[h].argmin()
    return winners, best


def cutpoints(z):
    cut = np.median(z, axis=0)
    low, high = z.min(0), z.max(0)
    # In a 0/1 variable, the median can coincide with either endpoint.
    cut = np.where((cut == low) | (cut == high), low + 0.5 * (high - low), cut)
    return cut


def triples(negative, target, limit=24):
    """Return high context correlations for each of three binary scores.

    The squared score is n times squared Pearson correlation, with variance
    floors. This ranking is a computational device and is not a p-value.
    """
    n, p = negative.shape
    if target.shape != (n, 3) or n < 3 or limit < 1:
        raise ValueError("invalid search")
    if negative.dtype != np.bool_ or target.dtype != np.bool_:
        raise ValueError("Boolean columns required")
    m = min(limit, comb(p, 3))
    if not m:
        return np.empty((0, 3), int)
    choices, score = _scan(bits(negative), bits(target), n, target.mean(0), m)
    return np.unique(choices[score >= 0.0], axis=0)


def supplement(lib, a, y, r, u, limit=24, mass=0.06):
    from .interaction import augment, scores

    p = lib.scanned[0]
    n = len(a)
    x = lib.terms[:, :p]
    if p < 3:
        return lib
    signal = scores(r, u)
    labels = np.column_stack([a > 0.5, y > cutpoints(y), signal > 0])
    sign = x < cutpoints(x[:n])
    found = triples(sign[:n], labels, limit)
    if not len(found):
        return lib
    values = []
    for mat in (np.where(sign, -1.0, 1.0), x):
        values.append(mat[:, found[:, 0]] * mat[:, found[:, 1]] * mat[:, found[:, 2]])
    count = len(found) * 2
    return augment(lib, values, [np.full(count, 0.5 / comb(p, 3))], [np.full(count, 3)], n, mass)
