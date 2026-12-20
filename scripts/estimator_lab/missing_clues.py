"""What if missing measurements were flagged instead of filled with guesses?

A single random study can have different complete-patient counts for
different candidate products. Orthogonality on an independent patient
permits marginalizing each included coefficient over its own count.
"""

import argparse
import csv
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom

from oci.representation_lab import sign_search

# Hoeffding bounds the omitted probability by this amount in each
# marginal binomial expectation, before floating point roundoff.
TAIL = 1.0e-26


@lru_cache(maxsize=64)
def integrate(n, p, order, present, strength):
    """For a product of this order, average the first two score moments."""
    if present <= 0.0:
        return 0.0, 0.0
    seen = present**order
    span = int(np.ceil(np.sqrt(0.5 * n * np.log(2.0 / TAIL))))
    if present == 1.0:
        counts = np.array([n])
    else:
        counts = np.arange(
            max(0, int(n * seen) - span), min(n, int(np.ceil(n * seen)) + span) + 1
        )
    pm = binom.pmf(counts, n, seen)
    if abs(pm.sum() - 1.0) > 1.0e-9:
        raise ArithmeticError("missing mass in count distribution")
    pm /= pm.sum()
    sd = 0.0
    mu = 0.0
    for i in range(0, len(counts), 32):
        m = counts[i : i + 32, None]
        mmax = m[-1, 0]
        clip = int(np.ceil(mmax * strength + np.sqrt(2.0 * mmax * np.log(2.0 / TAIL))))
        s = 2 * np.arange(min(mmax, clip) // 2 + 1)[None, :] + m % 2
        # For an odd count an alignment of zero is impossible. For an even
        # count the folded distribution should include a tie exactly once.
        valid = s <= m
        s = np.where(valid, s, 0)
        hits = (m + s) // 2
        lp = (
            gammaln(m + 1.0)
            - gammaln(hits + 1.0)
            - gammaln(m - hits + 1.0)
            - m * np.log(2.0)
        )
        if strength:
            lp = lp + sign_search.log_weight(s, m, strength)
        prob = np.where(valid, np.exp(lp) * np.where(s == 0, 1.0, 2.0), 0.0)
        if np.max(np.abs(prob.sum(1) - 1.0)) > 1.0e-8:
            raise ArithmeticError("invalid folded sign probabilities")
        prob /= prob.sum(1, keepdims=True)
        coef = sign_search.weights(s, m, p)[order]
        ww = pm[i : i + len(m)]
        mu += ww @ (prob * coef * np.tanh(np.arctanh(strength) * s)).sum(1)
        sd += ww @ (prob * coef**2).sum(1)
    return float(mu), float(sd)


def expected(n, p, order, strength, error):
    if (
        not 1 <= n <= 20000
        or not 1 <= order <= min(3, p)
        or p > 500
        or not 0.0 < strength < 1.0
        or not 0.0 <= error <= 0.5
    ):
        raise ValueError("invalid sign experiment")
    available = 1.0 - 2.0 * error
    moments = {
        k: available**k * integrate(n, p, k, available, 0.0)[1]
        for k in range(1, min(3, p) + 1)
    }
    noise = sum(comb(p, k) * v for k, v in moments.items())
    signal, var = integrate(n, p, order, available, strength)
    usable = available**order
    pred = usable * var + noise - moments[order]
    cross = strength * signal * usable
    gain = (2.0 * cross - pred) / strength**2
    if gain > usable + 1.0e-9:
        raise ArithmeticError("impossible variation")
    return {
        "n": n,
        "p": p,
        "degree": order,
        "strength": strength,
        "error": error,
        "retained": usable,
        "fixed": gain,
        "null_sd": np.sqrt(noise),
        "rmse": strength * np.sqrt(max(0.0, 1.0 - gain)),
        "predicted_sd": np.sqrt(pred),
        "calibration": cross / pred if pred else None,
    }


def main(a):
    rows = [
        expected(n, 500, k, 0.05, error)
        for n, error, k in product(
            (4096, 20000), (0.0, 0.025, 0.05, 0.10, 0.15), (1, 2, 3)
        )
    ]
    with a.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
