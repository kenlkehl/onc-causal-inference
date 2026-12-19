"""Finite randomized-study bounds with an unknown interacting subset.

These are calculations for a statistical experiment. No trial, chart or
evaluation files are read. The mixture also specifies a feasible estimator
that does not learn the true magnitude, direction or order from a simulator.
"""

import argparse
import csv
from dataclasses import dataclass
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import binom


@dataclass(frozen=True)
class Model:
    """Uniform over listed orders, listed magnitudes and error rates.

    Within each order all subsets are equally likely. Clinical readings have
    independent symmetric sign errors conditional on a study's error rate.
    """

    p: int
    orders: tuple[int, ...] = (1, 2, 3)
    effects: tuple[float, ...] = (0.02, 0.05, 0.08, 0.12, 0.16)
    errors: tuple[float, ...] = (0.0, 0.05, 0.1)
    null: float = 0.25

    def __post_init__(self):
        if (
            not isinstance(self.p, int)
            or len(set(self.orders)) != len(self.orders)
            or not all(self.orders)
            or not self.orders
            or not all(isinstance(j, int) and 1 <= j <= min(3, self.p) for j in self.orders)
            or not 0 <= self.null < 1
            or not self.effects
            or not self.errors
            or not all(0 < d < 1 for d in self.effects)
            or not all(0 <= e < 0.5 for e in self.errors)
        ):
            raise ValueError("invalid prior on unknown interactions")

    def effective(self, order):
        return (
            np.asarray(self.effects)[:, None] * (1.0 - 2.0 * np.array(self.errors)) ** order
        ).ravel()

    @property
    def energy(self):
        return (1.0 - self.null) * np.mean(np.square(self.effects))

    def count(self, order):
        return comb(self.p, order)

    def mass(self, order):
        return (1 - self.null) / len(self.orders) / self.count(order)


def evidence(n, score, effect):
    """Log density ratio to fair signs and conditional mean coefficient.

    Magnitude is latent. The two orientations are equally likely. Assumes
    the product's subset is given, before comparing alternative subsets.
    """
    u = np.asarray(score)[..., None] * np.arctanh(effect)
    ll = n / 2 * np.log1p(-(effect**2)) + np.logaddexp(u, -u) - np.log(2.0)
    norm = logsumexp(ll, axis=-1, keepdims=True)
    posterior = np.exp(ll - norm)
    value = np.sum(posterior * effect * np.tanh(u), axis=-1)
    return norm[..., 0] - np.log(len(effect)), value


def counts(n):
    """Null distribution of the absolute sum of n independent fair signs."""
    values = np.arange((n + 1) // 2, n + 1)
    logp = binom.logpmf(values, n, 0.5) + np.log(np.where(2 * values == n, 1.0, 2.0))
    return 2 * values - n, logp - logsumexp(logp)


def tails(logp, weights, sizes, *, limit=768):
    """Construct lower and upper bounds for each common threshold.

    Enumerating more thresholds can only tighten the bounds. No interpolation
    is needed. Aggregations take place in log space for strong signals.
    """
    positive = [j for j in sizes if sizes[j] > 0]
    levels = np.unique(np.concatenate([weights[j] for j in positive]))
    if len(levels) > limit:
        # Include the entire range needed to bound appreciable competitors.
        # The total first moment before truncation is at most one.
        levels = levels[(levels >= -70) & (levels <= 35)]
        if len(levels) > limit:
            levels = levels[np.linspace(0, len(levels) - 1, limit).astype(int)]
    cuts = np.r_[-np.inf, levels, np.inf]
    tail = np.r_[np.logaddexp.accumulate(logp[::-1])[::-1], -np.inf]
    q = np.ones(len(cuts))
    mean = np.full_like(q, -np.inf)
    second = mean.copy()
    for j in positive:
        odds = weights[j]
        i = np.searchsorted(odds, cuts, side="right")
        q -= sizes[j] * np.exp(tail[i])

        def moment(r, odds=odds, i=i):
            return np.r_[-np.inf, np.logaddexp.accumulate(logp + r * odds)][i]

        mu = moment(1)
        mean = np.logaddexp(mean, np.log(sizes[j]) + mu)
        # The second raw moment upper bounds the variance.
        second = np.logaddexp(second, np.log(sizes[j]) + moment(2))
    return q, mean, second


def inclusion(logsignal, logtotal, limits):
    """Enclose expected posterior mass on the true subset given its score."""
    q, mean, second = limits
    positive = q > 0
    good = np.isfinite(mean)
    lq = np.log(q[positive])
    logcut = mean[positive] - lq
    # Probability of seeing no larger competitor, then conditional Jensen.
    lo = np.max(q[positive] * expit(logtotal[:, None] - logcut), axis=1)
    # Cauchy on the sum of the truncated competitors. No mutual
    # independence of all the other candidates is assumed.
    ratio = second[good] - 2 * mean[good]
    hi = np.min(expit(np.logaddexp(logtotal[:, None] - mean[good], ratio)), axis=1)
    fraction = np.exp(logsignal - logtotal)
    return lo * fraction, hi * fraction


def interval(n, model, *, limit=768):
    """Bounds on expected squared-error reduction vs. knowing the zero mean.

    The upper bound allows access to all observed assignments and responses
    for the .5-midpoint experiment. At arbitrary feasible midpoints the same
    bounds describe the predictor which only uses assignment times outcome.
    """
    if not isinstance(n, int) or n < 1 or limit < 1:
        raise ValueError("need positive integer sample size and threshold budget")
    score, logp = counts(n)
    weights = {}
    coeff = {}
    for j in model.orders:
        lr, coeff[j] = evidence(n, score, model.effective(j))
        weights[j] = np.log(model.mass(j)) + lr
    baseline = np.log(model.null) if model.null else -np.inf
    exact = lower = upper = 0.0
    for j in model.orders:
        sizes = {k: model.count(k) - int(k == j) for k in model.orders}
        # True-subset probability times the truth-conditioned score law.
        mass = np.exp(logp + weights[j] + np.log(model.count(j)))
        np.testing.assert_allclose(mass.sum(), (1 - model.null) / len(model.orders), rtol=1e-8)
        value = mass * coeff[j] ** 2
        total = np.logaddexp(baseline, weights[j])
        if sum(sizes.values()) == 0:
            lo = hi = np.exp(weights[j] - total)
            lower += lo @ value
            upper += hi @ value
        else:
            thresholds = tails(logp, weights, sizes, limit=limit)
            # Limit peak memory even with millions of candidate subsets.
            active = np.flatnonzero(mass > 1.0e-20)
            upper += value[mass <= 1.0e-20].sum()
            for start in range(0, len(active), 256):
                ix = active[start : start + 256]
                lo, hi = inclusion(weights[j][ix], total[ix], thresholds)
                lower += lo @ value[ix]
                upper += hi @ value[ix]
        exact += np.mean(model.effective(j) ** 2) * (1 - model.null) / len(model.orders)
    out = np.array([lower, upper, exact]) / model.energy
    if not np.isfinite(out).all() or out[0] < 0 or np.diff(out).min() < -1e-8 or out[2] > 1 + 1e-8:
        raise ArithmeticError("incorrect information bounds")
    # Round the bound outward at the precision used in the report. This
    # absorbs tiny pmf summation error and respects the analytic ceiling.
    ceiling = min(1.0, float(out[2]))
    return np.array([max(0.0, out[0] - 1e-10), min(ceiling, out[1] + 1e-10), ceiling])


def table(path):
    with path.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "p", "order", "delta", "error", "lower", "upper", "measurement"])
        for n in (1280, 4096, 10000, 20000):
            for p in (64, 500):
                for order in (1, 2, 3):
                    for delta in (0.03, 0.05, 0.08, 0.12, 0.16):
                        for error in (0.0, 0.05, 0.1):
                            m = Model(p, (order,), (delta,), (error,), 0.0)
                            writer.writerow([n, p, order, delta, error, *interval(n, m)])
                mix = interval(n, Model(p))
                writer.writerow([n, p, "mixture", "", "", *mix])
                print(n, p, "mixture", mix, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    table(p.parse_args().out)
