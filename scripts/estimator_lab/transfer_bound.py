"""How well must an independently learned basis approximate a treatment rule?

Finite-sample comparison for a balanced randomized binary experiment. Supply
a lower bound on the best absolute correlation among orthonormal sign
products. No orientation or sign matching is needed in the actual search.
"""

import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binom


def truncated(n, delta, k, r):
    """Two-sided probability and first two absolute moments on selection.

    Let B have distribution Bin(n, (1+delta*r)/2). The selected score
    is |2B-n|/(n*delta), zero between the two tails. The first entry
    counts the selection even without multiplying by the score.
    """
    if n < 3 or not (0 < delta < 1) or not n / 2 < k <= n + 1 or np.max(abs(np.asarray(r))) > 1:
        raise ValueError("invalid binomial experiment")

    def upper(p):
        zeroth = binom.sf(k - 1, n, p)
        first = n * p * binom.sf(k - 2, n - 1, p)
        second = first + n * (n - 1) * p**2 * binom.sf(k - 3, n - 2, p)
        return np.stack(
            [
                zeroth,
                (2 * first - n * zeroth) / (n * delta),
                (4 * second - 4 * n * first + n**2 * zeroth) / (n * delta) ** 2,
            ]
        )

    r = np.asarray(r, dtype=float)
    return upper((1 + delta * r) / 2) + upper((1 - delta * r) / 2)


def envelope(n, delta, k, r_min, m, steps=4096, *, coherence=0.0, spectral=1.0):
    """An upper envelope using monotonicity on each mesh interval.

    For h(t) the expected false selection charge at absolute correlation
    t, choose A,B with h(t) <= A + B*t**2 over [0,upper]. A frame
    inequality bounds the sum of t**2 over all competitors.
    """
    if not 0 <= coherence <= 1 or not spectral >= 1 or steps < 1 or not 0 <= r_min <= 1:
        raise ValueError("invalid geometry or resolution")
    budget = spectral - r_min**2
    upper = min(1.0 - r_min + coherence, np.sqrt(budget), 1.0)
    if upper == 0.0 or m == 1:
        a, _, b = truncated(n, delta, k, 0.0)
        return (m - 1) * (a + b)
    x = np.linspace(0.0, upper, steps + 1)
    a, b, c = truncated(n, delta, k, x)
    h = a + 2 * x * b + c
    # Each interval uses its right endpoint for the function, the
    # left endpoint for t squared. Several envelope choices are valid.
    results = []
    for start in (1, 4, 16, 64, 256, steps):
        if start > steps:
            continue
        A = h[start]
        B = (
            0.0
            if start == steps
            else max(0.0, float(np.max((h[start + 1 :] - A) / x[start:-1] ** 2)))
        )
        results.append((m - 1) * A + B * budget)
    return min(results)


def guarantee(n, d, delta, r_min, order=3, alpha=0.01, *, coherence=0.0, spectral=1.0):
    if not 0 <= r_min <= 1 or not 1 <= order <= 3 or d < order or not 0 < alpha < 1:
        raise ValueError("invalid design")
    m = sum(comb(d, j) for j in range(1, order + 1))
    cutoff = int(binom.isf(alpha / (2 * m), n, 0.5)) + 1
    prob = truncated(n, delta, cutoff, r_min)[0]
    charge = envelope(n, delta, cutoff, r_min, m, coherence=coherence, spectral=spectral)
    floor = r_min**2 * prob - 1.0 / (n * delta**2) - charge
    return {
        "n": n,
        "d": d,
        "delta": delta,
        "r": r_min,
        "coherence": coherence,
        "spectral": spectral,
        "m": m,
        "k": cutoff,
        "pass_min": prob,
        "charge": charge,
        "gain_min": floor,
    }


def table(path):
    with path.open("x", newline="") as f:
        writer = None
        for d in (32, 500):
            for n in (5000, 20000):
                for delta in (0.05, 0.1):
                    for r in (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
                        row = guarantee(n, d, delta, r)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    table(p.parse_args().path)
