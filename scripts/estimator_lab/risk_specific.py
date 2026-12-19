"""Risk under a fixed unknown effect for a predictor averaging over many laws.

The learner receives only the prior. The evaluating cell may differ from
any point in its support. Only the analysis uses the true parameters.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from .risk_limits import Model, counts, evidence, inclusion, interval, tails


def wrong_terms(logtotal, logp, sizes, mass, weight, coefficient):
    """Bound the aggregate squared magnitude assigned to false coordinates.

    A particular false term with likelihood D contributes b² D² divided by
    (T+D+Z_rest)². Given the true score and D, the remaining competitors
    still have their original means, by conditional pairwise independence.
    """
    mean = sum(sizes[j] * mass[j] for j in sizes)
    penalty = np.zeros((2, len(logtotal)))
    keep = logp > np.log(1.0e-35)
    for j, number in sizes.items():
        if not number:
            continue
        other = mean - mass[j] if sum(sizes.values()) > 1 else 0.0
        larger = np.logaddexp(logtotal, np.log(other)) if other > 0.0 else logtotal
        w = number * coefficient[j] ** 2 * np.exp(logp)
        for row, den in enumerate((larger, logtotal)):
            penalty[row] += (expit(weight[j][keep][None, :] - den[:, None]) ** 2) @ w[keep]
        # Account for excluded numerical tails even in the upper bound.
        penalty[1] += w[~keep].sum()
    return penalty


def robust(n, prior, order, delta, error, *, limit=768):
    """Per-condition bounds with unknown number, strength and direction."""
    if order not in prior.orders or not 0 < delta < 1 or not 0 <= error < 0.5:
        raise ValueError("invalid truth for the sign experiment")
    score, lp = counts(n)
    w = {}
    b = {}
    mass = {}
    for j in prior.orders:
        ll, b[j] = evidence(n, score, prior.effective(j))
        mass[j] = prior.mass(j)
        w[j] = np.log(mass[j]) + ll
    sizes = {k: prior.count(k) - int(k == order) for k in prior.orders}
    alpha = delta * (1 - 2 * error) ** order
    truth, true_coef = evidence(n, score, np.array([alpha]))
    law = np.exp(lp + truth)
    np.testing.assert_allclose(law.sum(), 1.0, rtol=1e-8)
    truth_log = w[order]
    logz = np.logaddexp(truth_log, np.log(prior.null) if prior.null else -np.inf)
    many = sum(sizes.values()) > 0
    if many:
        t = tails(lp, w, sizes, limit=limit)
    active = np.flatnonzero(law > 1e-20)
    cap = max(float(np.max(prior.effective(j))) for j in prior.orders)
    omission = law[law <= 1e-20].sum() * (2 * alpha * cap + cap**2)
    lower, upper = -omission, omission
    for start in range(0, len(active), 128):
        ix = active[start : start + 128]
        # P is posterior probability on the correct support. Given the
        # absolute score, D/(D+null) bounds P deterministically.
        maxp = np.exp(truth_log[ix] - logz[ix])
        if many:
            low, high = inclusion(truth_log[ix], logz[ix], t)
            l, u = wrong_terms(logz[ix], lp, sizes, mass, w, b)
        else:
            low = high = maxp
            l = u = np.zeros(len(ix))
        z = b[order][ix]
        true = true_coef[ix]
        # E[P]^2 <= E[P²] <= maxp*E[P].
        gain = 2 * true * z - maxp * z * z
        lo = np.minimum(low * gain, high * gain) - u
        best = np.clip(np.divide(true, z, out=np.zeros_like(z), where=z > 0), low, high)
        hi = true**2 - (true - best * z) ** 2 - l
        lower += law[ix] @ lo
        upper += law[ix] @ hi
    if not np.isfinite(lower + upper) or lower > upper + 1.0e-10:
        raise ArithmeticError("inconsistent risk range")
    return lower / delta**2 - 1.0e-9, upper / delta**2 + 1.0e-9


def table(path):
    with path.open("x") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["n", "p", "order", "delta", "error", "low", "high", "optimal_low", "optimal_high"]
        )
        for p in (500, 64):
            m = Model(p)
            for n in (20000, 4096, 10000, 1280):
                for r in (3, 2, 1):
                    for d in (0.03, 0.05, 0.08, 0.12, 0.16):
                        for e in (0.0, 0.05, 0.1):
                            low, high = robust(n, m, r, d, e)
                            a, b, _ = interval(n, Model(p, (r,), (d,), (e,), 0.0))
                            if low > b + 1e-8:
                                raise ArithmeticError("cannot beat Bayes limit")
                            writer.writerow([n, p, r, d, e, low, min(high, b), a, b])
                print(p, n, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    table(p.parse_args().out)
