"""Finite-sample ceilings for recovering unknown, rotated modifiers.

All means are population quantities averaged over the hidden signal. The
second-moment calculation uses a favorable disclosure of orthogonal subspaces,
never a simulator supplied to the estimator. See the accompanying derivation.
"""

import argparse
import csv
from functools import lru_cache
from math import comb, e
from pathlib import Path

import numpy as np
from scipy.special import betainc, gammaln, logsumexp
from scipy.stats import binom


def harmonics(d, r):
    if d < 3 or r < 0:
        raise ValueError("at least three block dimensions are required")
    return comb(d + r - 1, r) - (comb(d + r - 3, r - 2) if r >= 2 else 0)


def leading(d, r):
    """Spectral radius and second-moment bounds for a Haar contrast."""
    if not r:
        return 1.0, 1.0, 1.0
    if d < 3 or not 1 <= r <= d:
        raise ValueError("unexpected block")
    w = np.exp(
        2 * (gammaln(0.5 * d) - gammaln(0.5 * (d + r)))
        - r * np.log(np.pi)
        + np.log(d + 2 * np.arange(r)).sum()
    )
    radius = max(w / harmonics(d, r), (1.0 - w) / harmonics(d, r + 2))
    second = w * w / harmonics(d, r) + (1.0 - w) ** 2 / harmonics(d, r + 2)
    return float(w), float(radius), float(second)


def linear_bound(n, p, d, structured, dense, amplitude, *, sharpen=True):
    dim = comb(p, structured) * harmonics(d, dense)
    if sharpen:
        return min(1.0, n * amplitude**2 * leading(d, dense)[1] / comb(p, structured))
    return min(1.0, n * amplitude**2 / dim)


@lru_cache(maxsize=30)
def angular_moments(d, limit=1024, bins=8192):
    """Upper Riemann bounds on E[(2/pi arcsin |U_1|)^(2j)], j=1,...,limit.

    U is uniform on the unit sphere in dimension d. Round correlations
    upward. Use survival probabilities to avoid subtracting near-one CDFs.
    """
    if d == 1:
        return np.ones(limit)
    u = np.arange(bins + 1, dtype=float) / bins
    survival = betainc((d - 1) * 0.5, 0.5, np.cos(0.5 * np.pi * u[:-1]) ** 2)
    result = np.empty(limit)
    x = u * u
    power = x.copy()
    for i in range(limit):
        result[i] = np.diff(power) @ survival
        power *= x
    return result


def information_bound(n, p, d, structured, dense, amplitude, bins=8192, *, sharpen=True):
    """Upper bounds on the best possible relative gain and 5% test power.

    Rounds up angular moments. Truncates the positive series with a
    geometric tail bound. Values clipped at one are inconclusive.
    """
    if (
        not n >= 1
        or not 1 <= structured + dense <= 3
        or not 0 <= structured <= p
        or not 0 <= dense <= d
        or not 0 < amplitude < 1
    ):
        raise ValueError("invalid design")
    q = amplitude**2
    m = comb(p, structured)
    limit = min(n, int(np.ceil(e * n * q)) + 80)
    terms = np.arange(1, limit + 1, dtype=float)
    j = (np.arange(1, limit + 1) + 1) // 2
    log_moment = np.zeros(limit)
    if dense:
        for i in range(dense):
            width = d // dense + int(i < d % dense)
            moment = angular_moments(width, max(1024, int(j[-1])), bins)
            log_moment += np.log(moment[j - 1])
    if sharpen and dense:
        # Revealing the split increases all even moments by Jensen.
        # For the first nonconstant one use harmonic orthogonality directly.
        log_moment[j == 1] = np.minimum(log_moment[j == 1], np.log(leading(d, dense)[2]))
    lt = (
        gammaln(n + 1)
        - gammaln(terms + 1)
        - gammaln(n - terms + 1)
        + terms * np.log(q)
        + log_moment
    )
    tail = -np.inf
    if limit < n:
        k = limit + 1
        tail = k * np.log(n * q) - gammaln(k + 1) - np.log1p(-n * q / (k + 1))
    first, second = [np.logaddexp(logsumexp(lt[i::2]), tail) - np.log(m) for i in [0, 1]]
    log_gain = min(0.5 * first, np.logaddexp(first, 0.5 * (first + second)))
    gain = float(np.exp(min(0.0, log_gain)))
    # Sharpen by applying Cauchy both to the recoverable fraction and its complement.
    if first < 0.0 and second < 300.0:
        av, bv = np.exp(first), np.exp(second)
        if av < 1.0:
            gain = min(gain, (av + np.sqrt(av * bv * (1.0 + bv - av))) / (1.0 + bv))
    power = min(1.0, 0.05 + np.sqrt(0.05 * 0.95) * np.exp(min(2.0, 0.5 * second)))
    return gain, float(power)


def identifiable(n, p, delta, alpha=0.01):
    """Conservative achievable gain, unknown location, sign, order and size.

    Exhaustively consider all products of at most three independent fair signs.
    Compute actual error for true scores, charging every competitor tail to the
    lower bound whether or not it wins. No independence across false terms needed.
    """
    if p < 3 or n < 1 or not 0 < delta < 1 or not 0 < alpha < 1:
        raise ValueError("invalid case")
    total = sum(comb(p, i) for i in (1, 2, 3))
    t = int(binom.isf(alpha / (2 * total), n, 0.5)) + 1
    k = np.arange(t, n + 1)
    null = 2.0 * binom.pmf(k, n, 0.5)
    assert total * null.sum() <= alpha + 1.0e-8
    s = 2.0 * k / n - 1.0
    # Probability of selecting a wrong term is no greater than the
    # sum of their tail probabilities. A wrong term has zero covariance.
    prob = binom.pmf(k, n, 0.5 + 0.5 * delta) + binom.pmf(n - k, n, 0.5 + 0.5 * delta)
    result = (
        prob.sum()
        - (1.0 - delta * delta) / (n * delta * delta)
        - (total - 1) * np.sum(null * (1.0 + (s / delta) ** 2))
    )
    return float(max(0.0, result)), t, total


def concept_table(out):
    rows = []
    for n in (1280, 2048, 5000, 20000):
        for delta in (0.025, 0.036, 0.05, 0.08, 0.12):
            for p in (8, 32, 70, 500):
                for eps in (0.0, 0.025, 0.05, 0.10):
                    r = (1.0 - 2.0 * eps) ** 3
                    gain, t, total = identifiable(n, p, delta * r)
                    rows.append(
                        {
                            "n": n,
                            "delta": delta,
                            "p": p,
                            "terms": total,
                            "readout_error": eps,
                            "critical_count": t,
                            "guaranteed": r * r * gain,
                        }
                    )
    save(out / "recoverable.csv", rows)


def misread(order, epsilon, alpha=0.3, b=0.135, delta=0.12):
    """Population limit when every true factor is independently misrecorded."""
    r = (1.0 - 2.0 * epsilon) ** order
    denominator = 1.0 - 4.0 * alpha**2 * r**2
    return {
        "order": order,
        "error": epsilon,
        "visible_fraction": r * r,
        "visible_magnitude": delta * r,
        "apparent_ate": 4.0 * alpha * b * (1.0 - r * r) / denominator,
        "apparent_magnitude": delta * r * (1.0 - 4.0 * alpha**2) / denominator,
    }


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def table(out):
    out.mkdir(exist_ok=True, parents=True)
    concept_table(out)
    rows = []
    for n in (1280, 2048, 5000, 20000):
        for delta in (0.025, 0.036, 0.05, 0.08, 0.12):
            for order in (1, 2, 3):
                for r in range(order + 1):
                    j = order - r
                    upper, power = information_bound(n, 500, 32, j, r, delta)
                    rows.append(
                        {
                            "n": n,
                            "delta": delta,
                            "structured": j,
                            "dense": r,
                            "dimensions": comb(500, j) * harmonics(32, r),
                            "linear_gain": linear_bound(n, 500, 32, j, r, delta),
                            "any_gain": upper,
                            "any_power": power,
                        }
                    )
    save(out / "ceilings.csv", rows)
    save(
        out / "measurement.csv",
        [misread(k, x) for x in (0.0, 0.01, 0.05, 0.10, 0.20) for k in (1, 2, 3)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    table(p.parse_args().out)
