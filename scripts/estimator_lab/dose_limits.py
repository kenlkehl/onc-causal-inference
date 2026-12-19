"""Scoring-only information calculations for the sign-reversal exercise.

This program has access to the synthetic designs. It has no estimator,
model weights, treatment fits or exported patient features. It writes only
population summaries to quantify the cost of missingness and limited signal.
"""

import argparse
from math import comb, log
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, xlogy

from oci.tabular_pfn.unified_challenge import clinical_studies

from .dose import BLOCKS, SIZES, WIDTHS


def conditional_sign(observed):
    """Moments of a balanced +/-1 column given its visible entries.

    The positions of the mask and number of positive entries are fixed.
    Missing signs are sampled without replacement, so they are dependent.
    """
    n = len(observed)
    if (
        observed.shape != (n,)
        or not n
        or n % 2
        or np.isinf(observed).any()
        or not np.isin(observed[~np.isnan(observed)], [-1.0, 1.0]).all()
    ):
        raise ValueError("expected balanced binary column and optional missing values")
    hidden = np.isnan(observed)
    m = int(hidden.sum())
    total = -float(np.nansum(observed))
    if abs(total) > m:
        raise ValueError("unbalanced observed signs")
    mean = np.where(hidden, total / max(1, m), observed)
    moment = np.outer(mean, mean)
    if m > 1:
        moment[np.ix_(hidden, hidden)] = (total**2 - m) / (m * (m - 1))
    np.fill_diagonal(moment, 1.0)
    return mean, moment


def irreducible(a, b, first, second=None):
    """Minimum expected loss of any rule ignoring the hidden query signs.

    a and b, including all nonbinary measurements, are given to the ideal
    observer. In the two-sign case the masks may be correlated, but the
    unobserved signs are independent across columns conditional on the masks.
    """
    n = len(first)
    if a.shape != (n,) or b.shape != (n,) or not np.isfinite(a + b).all():
        raise ValueError("incorrect design")
    mean, outer = conditional_sign(first)
    if second is not None:
        if second.shape != (n,):
            raise ValueError("unpaired indicators")
        m, v = conditional_sign(second)
        mean *= m
        outer *= v
    variance = (outer - np.outer(mean, mean)) * np.outer(b, b)
    individual = float(variance.trace() / n)
    average = float(variance.mean())
    centered = individual - average
    reducible = float(np.var(a + b * mean))
    for value in (average, centered, individual):
        if value < -1e-12:
            raise ArithmeticError("indefinite conditional variance")
    return {
        "individual": max(0.0, individual),
        "average": max(0.0, average),
        "centered": max(0.0, centered),
        "reducible": reducible,
        "total": max(0.0, centered) + reducible,
    }


def sign_information(lo, hi):
    """Mean binary KL divergence to the sign mixture, in nats per treated patient."""
    if (
        lo.shape != hi.shape
        or not np.isfinite(lo + hi).all()
        or np.any(np.minimum(lo, hi) < 0)
        or np.any(np.maximum(lo, hi) > 1)
    ):
        raise ValueError("invalid risks")

    def entropy(p):
        return -xlogy(p, p) - xlogy(1 - p, 1 - p)

    return np.maximum(0, entropy((lo + hi) * 0.5) - 0.5 * (entropy(lo) + entropy(hi)))


def success_upper(info, count):
    """Invert the entropy form of Fano's inequality for exact identification."""
    if not isinstance(count, int) or count < 2 or info < 0 or not np.isfinite(info):
        raise ValueError("invalid search")
    if info >= log(count):
        return 1.0
    if info == 0:
        return 1 / count
    left, right = 0.0, 1 - 1 / count
    for _ in range(70):
        e = 0.5 * (left + right)
        h = -xlogy(e, e) - xlogy(1 - e, 1 - e) + e * log(count - 1)
        if h < log(count) - info:
            left = e
        else:
            right = e
    return 1.0 - left


def mirror(zero, treated, link):
    """Reverse only the sign of an additive, excess risk ratio or log-odds shift."""
    if link in ("rd", "rr"):
        return 2 * zero - treated
    if link == "odds":
        return expit(2 * logit(zero) - logit(treated))
    raise ValueError("unknown effect scale")


def assigned(seed, total, t):
    rng = np.random.default_rng([704198, seed])
    draw = rng.random(total)
    rate = expit((-2.8, 0.0, 2.8)[seed % 3])
    return {
        "observed": t[:total].astype(bool),
        "balanced": draw < 0.5,
        "randomized": draw < rate,
    }


def signs(seed, row, n, q):
    # Reconstruct the independent permutations only within this diagnostic.
    # The observed table must contain each corresponding masked indicator.
    rng = np.random.default_rng([seed, 0xC11])
    rng.normal(size=(n + q, 8))
    matrix = row["X"]
    out = []
    for _ in range(2):
        v = np.arange(n + q) % 2
        rng.shuffle(v[:n])
        rng.shuffle(v[n:])
        consistent = (matrix == v[:, None]) | np.isnan(matrix)
        col = np.flatnonzero(consistent.all(0))
        if len(col) != 1:
            raise ValueError("cannot establish masking of exchangeable indicator")
        out.append((2.0 * v - 1, 2.0 * matrix[:, col[0]].astype(float) - 1))
    np.testing.assert_array_equal(out[0][0], 2.0 * row["group"] - 1)
    return out


def design(i, q=512):
    seed = 745240 + i
    n = max(SIZES)
    row = next(
        r
        for r in clinical_studies(seed, n, q, sign=(-1.0) ** i, widths=(8,))
        if r["law"] == "reversal" and r["endpoint"] == "binary"
    )
    first, second = signs(seed, row, n, q)
    pair = row["modifier_form"] == "pair"
    y0 = row["true_y0"]
    y1 = y0 + row["true_ite"]
    opposite = mirror(y0, y1, row["binary_link"])
    multiplier = first[0] * (second[0] if pair else 1.0)
    a = (y1 + opposite) * 0.5 - y0
    b = (y1 - opposite) * 0.5 * multiplier
    if (np.minimum(y1, opposite) <= 0).any() or (np.maximum(y1, opposite) >= 1).any():
        raise ValueError("invalid symmetric risks")
    state = irreducible(a[n:], b[n:], first[1][n:], second[1][n:] if pair else None)
    meta = {"seed": seed, "form": row["modifier_form"], "link": row["binary_link"]}
    summary = {
        **meta,
        **state,
        "hidden": float(np.isnan(first[1][n:]).mean()),
        "realized": float(np.var(row["true_ite"][n:])),
    }
    amount = sign_information(y1[:n], opposite[:n])
    info = []
    for policy, arm in assigned(seed, n, row["t"]).items():
        for size in SIZES:
            value = float(amount[:size] @ arm[:size])
            for p in WIDTHS:
                binary = 3 + len(range(0, p - 8, 4))
                choices = comb(binary, 2 if pair else 1)
                info.append(
                    {
                        **meta,
                        "p": p,
                        "n": size,
                        "policy": policy,
                        "treated": int(arm[:size].sum()),
                        "choices": choices,
                        "information_upper": value,
                        "entropy": log(choices),
                        "success_upper": success_upper(value, choices),
                    }
                )
    return summary, info


def summarize(states):
    total = states.total.mean()
    return {
        "designs": len(states),
        "hidden": states.hidden.mean(),
        "floor": 100 * np.sqrt(states.individual.mean()),
        "floor_mean": 100 * np.sqrt(states.average.mean()),
        "expected_sd": 100 * np.sqrt(total),
        "actual_sd": 100 * np.sqrt(states.realized.mean()),
        "gain_upper": 100 * states.reducible.mean() / total if total > 0 else np.nan,
    }


def run(out):
    states, cells = [], []
    for i in range(BLOCKS):
        s, v = design(i)
        states.append(s)
        cells.extend(v)
    state = pd.DataFrame(states)
    info = pd.DataFrame(cells)
    totals = [{"form": "all", **summarize(state)}]
    for name, part in state.groupby("form"):
        totals.append({"form": name, **summarize(part)})
    by = ["p", "n", "policy"]
    groups = info.groupby(by)
    power = groups.agg(
        designs=("seed", "size"),
        mean_upper=("success_upper", "mean"),
        below_half=("success_upper", lambda x: int((x < 0.5).sum())),
        below_80=("success_upper", lambda x: int((x < 0.8).sum())),
        uninformative=("success_upper", lambda x: int((x >= 1.0).sum())),
    )
    if not power.designs.eq(BLOCKS).all() or len(power) != len(WIDTHS) * len(SIZES) * 3:
        raise ValueError("incomplete design")
    out.mkdir(exist_ok=False, parents=True)
    pd.DataFrame(totals).to_csv(out / "limits.csv", index=False)
    state.to_csv(out / "designs.csv", index=False)
    info.to_csv(out / "information.csv", index=False)
    power.to_csv(out / "power.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
