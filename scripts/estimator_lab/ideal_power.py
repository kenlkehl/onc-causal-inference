"""Finite-sample diagnostic for an unknown sign interaction.

Only for the ideal observer in a symmetric binary randomized study.
No fitted features, treatment responses or learned model are read.
"""

import argparse
from itertools import product
from math import comb

import numpy as np


def evidence(clues, strength):
    """Return the support and masses of |E[Z|clues]| for one fair sign."""
    if not isinstance(clues, int) or not 1 <= clues <= 40 or not 0.0 <= strength <= 1.0:
        raise ValueError("invalid emission parameters")
    if strength == 1.0:
        return np.array([1.0]), np.array([1.0])
    p = 0.5 * (1.0 + strength)
    k = np.arange(clues + 1)
    # Given the + sign, count the positive clues. Reflecting for a
    # negative sign gives exactly the same distribution of magnitudes.
    weights = np.asarray([comb(clues, int(i)) for i in k]) * p**k * (1.0 - p) ** (clues - k)
    values = np.abs(np.tanh((2 * k - clues) * np.arctanh(strength)))
    unique, index = np.unique(values, return_inverse=True)
    return unique, np.bincount(index, weights=weights)


def law(order, clues, strength):
    x, p = evidence(clues, strength)
    a, b = np.ones(1), np.ones(1)
    for _ in range(order):
        a = np.multiply.outer(a, x).ravel()
        b = np.multiply.outer(b, p).ravel()
    return a, b


def bracket(n, k, order, clues, strength, h):
    """Bounds on Bayes fractions of record-predictable and latent effect variance."""
    if not (isinstance(n, int) and n >= 1 and 0 < h < 1 and 1 <= order <= min(k, 3)):
        raise ValueError("invalid interaction design")
    x, p = law(order, clues, strength)
    if not np.allclose(p.sum(), 1.0):
        raise ArithmeticError("invalid mass")
    count = comb(k, order)
    q = float(np.sum(x**2 * p))
    info = h * h * q
    if not info:
        raise ValueError("no predictable variation")
    linear = n * info / (count + (n - 1) * info)
    aff = float(np.sum(np.sqrt(1.0 - h * h * x**2) * p))
    lower = max(linear, 1.0 - aff**n - (count - 1) * ((1.0 + aff) * 0.5) ** n)
    # Cauchy-Schwarz for the signed likelihood gaps, in log space
    diff = n * np.log1p(info)
    scale = n * np.log1p(-info)
    upper_signed = np.exp(
        min(0.0, 0.5 * (diff + np.log(-np.expm1(scale - diff)) - np.log(2.0 * count)))
    )
    # A grid of valid Holder exponents only weakens the inequality.
    t = 1.0 + np.geomspace(0.01, 60.0, 96)
    m = np.sum(0.5 * p * ((1.0 + h * x) ** t[:, None] + (1.0 - h * x) ** t[:, None]), axis=1)
    upper_moment = np.exp(min(0.0, np.min(((1.0 - t) * np.log(count) + n * np.log(m)) / t)))
    upper = min(upper_signed, upper_moment)
    if upper < lower - 1.0e-9:
        raise ArithmeticError("inverted bounds")
    return {
        "n": n,
        "k": k,
        "order": order,
        "clues": clues,
        "strength": strength,
        "h": h,
        "terms": count,
        "observable": q,
        "n_info": n * info,
        "lower": lower,
        "upper": upper,
        "latent_lower": lower * q,
        "latent_upper": upper * q,
    }


if __name__ == "__main__":
    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("out")
    opt = p.parse_args()
    results = (
        bracket(n, k, d, 10, s, h)
        for n, k, d, s, h in product(
            (4096, 20000),
            (12, 32, 500),
            (1, 2, 3),
            (0.34, 0.48, 0.64, 1.0),
            (0.01, 0.025, 0.05, 0.10),
        )
    )
    pd.DataFrame(results).to_csv(opt.out, index=False, mode="x")
