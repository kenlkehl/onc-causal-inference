"""Exhaustive search for sign products of up to three variables.

Store signs as bits, so a product of clinical directions becomes XOR. Score
a whole batch of sign labels against all products in a single pass. The
method has no marginal screen. Only use this special search where sign
coding makes sense, preserving real-valued features elsewhere.
"""

from math import comb

import numpy as np
from numba import njit
from scipy.stats import binom


def bits(negative):
    if negative.ndim != 2 or negative.dtype != np.bool_:
        raise ValueError("expected rows and Boolean columns")
    out = np.zeros((negative.shape[1], (len(negative) + 63) // 64), np.uint64)
    packed = np.packbits(negative.T, axis=1, bitorder="little")
    out.view(np.uint8)[:, : packed.shape[1]] = packed
    return out


@njit(cache=True, inline="always")
def population(z):
    # SWAR popcount. LLVM can contract this to a hardware instruction.
    z = z - ((z >> np.uint64(1)) & np.uint64(0x5555555555555555))
    z = (z & np.uint64(0x3333333333333333)) + ((z >> np.uint64(2)) & np.uint64(0x3333333333333333))
    z = (z + (z >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((z * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _best(x, h, n, max_order):
    p, w = x.shape
    k = len(h)
    score = np.zeros(k, np.int64)
    winners = np.full((k, 3), -1, np.int64)
    # Two virtual +1 columns allow all orders in the same inner loop.
    a = np.empty(w, np.uint64)
    for j in range(k):
        for b in range(-1, p - 1):
            if max_order == 1 and b != -1:
                break
            for i in range(-1, max(0, b) if max_order >= 3 else 0):
                for r in range(w):
                    a[r] = h[j, r]
                    if b >= 0:
                        a[r] ^= x[b, r]
                    if i >= 0:
                        a[r] ^= x[i, r]
                for c in range(b + 1, p):
                    mismatch = 0
                    for r in range(w):
                        mismatch += population(a[r] ^ x[c, r])
                    s = n - 2 * mismatch
                    if abs(s) > abs(score[j]) or winners[j, 2] < 0:
                        score[j] = s
                        winners[j, 0] = i
                        winners[j, 1] = b
                        winners[j, 2] = c
    return score, winners


def screen(x, h, order=3):
    if x.ndim != 2 or not len(x) or not x.shape[1] or order not in (1, 2, 3):
        raise ValueError("invalid design")
    if h.shape[0] != len(x) or not np.isin(h, [-1, 1]).all() or not np.isfinite(x).all():
        raise ValueError("invalid data, expecting sign responses")
    return _best(bits(x < 0), bits(h.reshape(len(x), -1) < 0), len(x), order)


def estimate(x, h, query, alpha=0.01, order=3):
    """Idealized balanced randomized binary designs with independent fair signs."""
    if not 0 < alpha < 1 or not np.isfinite(query).all() or query.shape[1] != x.shape[1]:
        raise ValueError("invalid query or cutoff")
    score, winners = screen(x, h, order)
    total = sum(comb(x.shape[1], d) for d in range(1, order + 1))
    threshold = binom.isf(alpha / (2 * total), len(x), 0.5) + 1
    predicted = np.zeros((len(query), len(score)))
    for j in range(len(score)):
        if len(x) + abs(score[j]) >= 2 * threshold:
            ix = winners[j][winners[j] >= 0]
            parity = np.where(query[:, ix] < 0, -1.0, 1.0).prod(1)
            predicted[:, j] = parity * (score[j] / len(x))
    return predicted
