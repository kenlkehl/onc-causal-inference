"""Finite-sample comparison for a single unknown signed interaction.

This is a probability calculation, independent of the text experiments.
Only the evaluator receives the true order, strength and measurement quality.
The fixed diagnostic estimator in sign_search has none of those inputs.
"""

import argparse
import csv
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import binom

from oci.representation_lab import sign_search as search


@lru_cache(maxsize=4)
def fair(n):
    """Fold the sign of the score. Count the middle value only once."""
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= 200000:
        raise ValueError("sample size outside numerical grid")
    hits = np.arange((n + 1) // 2, n + 1)
    score = 2 * hits - n
    mass = binom.logpmf(hits, n, 0.5) + np.where(score == 0, 0.0, np.log(2.0))
    return score, mass - logsumexp(mass)


def tilted(n, effective):
    score, lp = fair(n)
    log_w = search.log_weight(score, n, effective)
    z = logsumexp(lp + log_w)
    if abs(z) > 1.0e-8:
        raise ArithmeticError("normalization failure")
    # The distribution with an unknown fair direction is tilted by W.
    log_w = log_w - z
    true = np.exp(lp + log_w)
    orientation = np.tanh(np.arctanh(effective) * score)
    return log_w, true, orientation


def threshold(log_w, p, logq, other):
    """Solve h = N E min(W,h) with E W = 1, using the full support."""
    if other <= 1:
        raise ValueError("single competitor requires no threshold")
    nlog = np.log(other)
    # For log W <= t use the likelihood-tilted CDF. For log W > t use a
    # reverse sum under the fair law to avoid cancellation in the tail.
    tail = np.r_[np.cumsum(p[::-1])[::-1][1:], 0.0]
    cumulative = np.logaddexp.accumulate(logq)
    good = 1.0 - other * tail
    possible = np.flatnonzero(good > 0.0)
    roots = nlog + cumulative[possible] - np.log(good[possible])
    ok = np.flatnonzero(roots <= log_w[possible])
    # At a breakpoint log_w[j], if the root with that piece is already
    # smaller, the crossing happened just before that breakpoint.
    if not len(ok):
        return nlog
    i = possible[ok[0]]
    if i == 0:
        raise ArithmeticError("invalid positive threshold")
    t = nlog + cumulative[i - 1] - np.log(good[i - 1])
    if not log_w[i - 1] - 1.0e-7 <= t <= log_w[i] + 1.0e-7:
        raise ArithmeticError("threshold bracket failed")
    return t


def fraction_bounds(c, log_w, logp, other):
    """Bounds on E[c/(c+sum W)] given log(c). W are pairwise independent."""
    c = np.asarray(c, float)
    p = np.exp(logp)
    logq = logp + log_w
    if not other:
        return np.ones_like(c), np.ones_like(c)
    if other == 1:
        h = -np.inf
        tail = 1.0
        below = 0.0
    else:
        h = threshold(log_w, p, logq, other)
        tail = other * p[log_w > h].sum()
        below = other * np.exp(logsumexp(logq[log_w <= h]) - h)
        if not np.isclose(tail + below, 1.0, rtol=2.0e-8, atol=2.0e-9):
            raise ArithmeticError("threshold not matched")
    # Omitted mass can only loosen the two inequalities. For the upper
    # bound, removing a positive term from m increases the result. For
    # the lower, omit positive contributions from the far upper tail.
    keep = p >= 1.0e-31
    pm = p[keep]
    log = log_w[keep]
    lo = np.empty_like(c)
    hi = np.empty_like(c)
    for start in range(0, len(c), 128):
        sl = slice(start, start + 128)
        a = c[sl]
        z = log[None, :] - a[:, None]
        by = expit(z)
        m = np.clip(by @ pm, 0.0, 1.0)
        hi[sl] = (1.0 - m) / (1.0 + (other - 1) * m)
        large = log > h
        surplus = other * (expit(-z[:, large]) @ pm[large])
        g = expit(a - h)
        low = (1.0 - tail) * g * (2.0 - g) - below * g * (1.0 - g) + surplus
        lo[sl] = np.maximum(low, expit(a - np.log(other)))
    if np.any(lo > hi + 5.0e-10):
        raise ArithmeticError("crossing conditional bounds")
    return lo, hi


def optimal(n, count, effective):
    """Fraction of the *observable* contrast variance recoverable in this model."""
    if (
        not isinstance(count, (int, np.integer))
        or count < 1
        or not 0.0 <= effective < 1.0
    ):
        raise ValueError("invalid likelihood experiment")
    _, lp = fair(n)
    log_w, prob, direction = tilted(n, effective)
    include = prob > 1.0e-23
    lo, hi = fraction_bounds(log_w[include], log_w, lp, count - 1)
    load = prob[include] * direction[include] ** 2
    return float(load @ lo), min(1.0, float(load @ hi + prob[~include].sum()))


@lru_cache(maxsize=8)
def working_rule(n, p):
    score, logp = fair(n)
    coefficients = search.weights(score, n, p)
    false = {k: float(np.exp(logp) @ (v * v)) for k, v in coefficients.items()}
    return coefficients, false


def performance(n, p, degree, strength, error):
    if (
        not 1 <= degree <= min(3, p)
        or not 0.0 < strength < 1.0
        or not 0.0 <= error <= 0.5
    ):
        raise ValueError("invalid sign experiment")
    rho = (1.0 - 2.0 * error) ** degree
    observed = strength * rho
    members = comb(p, degree)
    lo, hi = optimal(n, members, observed)
    _, q, align = tilted(n, observed)
    coefficients, risk = working_rule(n, p)
    v = coefficients[degree]
    noise = sum(comb(p, k) * value for k, value in risk.items())
    predicted = float(q @ (v * v)) + noise - risk[degree]
    cross = observed * float(q @ (align * v))
    gain = (2.0 * cross - predicted) / strength**2
    if gain > rho * rho * hi + 1.0e-8:
        raise ArithmeticError("constructive comparison above upper bound")
    return {
        "n": n,
        "p": p,
        "degree": degree,
        "candidates": members,
        "strength": strength,
        "error": error,
        "retained": rho**2,
        "lower": rho**2 * lo,
        "upper": rho**2 * hi,
        "fixed": gain,
        "rmse": strength * np.sqrt(max(1.0 - gain, 0.0)),
        "null_sd": np.sqrt(noise),
        "predicted_sd": np.sqrt(predicted),
        "attenuation": cross / strength**2,
        "calibration": cross / predicted if predicted else None,
    }


def rows():
    for args in product(
        (4096, 20000),
        (32, 500),
        (1, 2, 3),
        (0.025, 0.05, 0.10),
        (0.0, 0.025, 0.05, 0.10, 0.15),
    ):
        yield performance(*args)


def main(a):
    entries = list(rows())
    with a.output.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(entries[0]))
        out.writeheader()
        out.writerows(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args())
