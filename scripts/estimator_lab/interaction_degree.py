"""Audit the algebraic order of simulated outcomes on a product reference.

Only the simulator is called. There is no estimator or trained model here.
Cubes contain alternative combinations of measurement values, not patients
whose outcomes are passed to a learner.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import reader_holdout as holdout
from . import reader_trials as trial

DOMAINS = np.repeat([0, 1, 2], [40, 30, 8])
SIMPLE = ("single", "rare", "pair", "triple", "boundary", "hierarchy")
RANDOM = "independent_fields"
CLINICAL = "independent_domains"


def full_probability(k, d=4):
    """Chance k independent colors include all d, via inclusion-exclusion."""
    if k < 0 or d < 1:
        raise ValueError("invalid order")
    return sum((-1) ** j * math.comb(d, j) * (d - j) ** k for j in range(d + 1)) / d**k


def cube(data, draws, rng, mode):
    """Each block draws two independent values. Index its corners by bit masks."""
    n, p = data.shape
    if n < 2 or p != len(DOMAINS) or draws < 2 or not np.isfinite(data).all():
        raise ValueError("expected context with 78 clinical attributes")
    if mode == CLINICAL:
        colors = np.broadcast_to(DOMAINS, (draws, p))
        u = rng.integers(n, size=(2, draws, 3))
        i = u[:, :, DOMAINS]
        d = 3
    elif mode == RANDOM:
        colors = rng.integers(4, size=(draws, p))
        i = rng.integers(n, size=(2, draws, p))
        d = 4
    else:
        raise ValueError("unknown reference")
    a, b = data[i, np.arange(p)]
    out = np.empty((1 << d, draws, p), float)
    for j, v in enumerate(out):
        v[:] = np.where((j >> colors) & 1, b, a)
    return out


def parts(x):
    """Unbiased estimates of each order, independent row by row.

    The final dimension indexes distinct functions on the identical inputs.
    Rows of the returned vector may contain negative estimates at lower orders.
    The full-order estimate uses an exact squared contrast for stability.
    """
    if (
        x.ndim != 3
        or len(x) < 2
        or len(x) & (len(x) - 1)
        or x.shape[1] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid function cube")
    count = len(x)
    all_bits = count - 1
    d = all_bits.bit_length()
    k = np.arange(count)

    def paired(mask):
        return ((x - x[k ^ mask]) ** 2).mean(0) * 0.5

    total = paired(all_bits)
    if d == 1:
        return total[None]
    value = {}
    levels = np.zeros((d, *total.shape))
    for s in range(1, all_bits):
        left = total - paired(all_bits ^ s)
        sub = (s - 1) & s
        while sub:
            left -= value[sub]
            sub = (sub - 1) & s
        value[s] = left
        levels[s.bit_count() - 1] += left
    # The order-d mixed difference cancels every lower-order term.
    signs = np.array([(-1) ** j.bit_count() for j in range(count)])
    levels[-1] = np.einsum("i,ijk->jk", signs, x) ** 2 / count
    np.testing.assert_allclose(levels.sum(0), total, atol=1.0e-10, rtol=1.0e-10)
    return levels


def quantities(a):
    """One summary for a single arm or the difference in a single study."""
    total = a.sum(0)
    var = float(total.mean())
    info = {"variance": var}
    for order, x in enumerate(a, 1):
        value = error = np.nan
        if var > 1.0e-14:
            value = float(x.mean() / var)
            error = float((x - value * total).std(ddof=1) / np.sqrt(len(total)) / var)
        info[f"fraction_{order}"] = value
        info[f"mcse_{order}"] = error
    if len(a) == 4:
        # Only meaningful under independent-column randomized block assignment.
        q = info["fraction_4"]
        info["higher_lower"] = q
        info["higher_upper"] = (
            min(q / full_probability(4), 1.0) if np.isfinite(q) else np.nan
        )
    return info


def evaluate(ranks, n, site, r, law, draws, seed, reference):
    """Append artificial rows. Verify the original simulation is unchanged."""
    rng = np.random.default_rng(
        [seed, site, r, trial.LAWS.index(law), int(reference == RANDOM)]
    )
    grid = cube(ranks[:n], draws, rng, reference)
    old = trial.mechanism(ranks, n, site, law, r)
    test = trial.mechanism(
        np.vstack([ranks, grid.reshape(-1, grid.shape[-1])]), n, site, law, r
    )
    for key in ("risk", "signal", "policy", "common"):
        x = getattr(old, key)
        np.testing.assert_array_equal(x, getattr(test, key)[: len(x)])
    values = []
    for ot in trial.ENDPOINTS:
        expected, unit = trial.scaled_means(old, ot)
        y, scale = trial.scaled_means(test, ot)
        if unit != scale:
            raise ValueError("changed endpoint scale")
        np.testing.assert_array_equal(expected, y[: len(expected)])
        arms = y[len(expected) :] / scale
        values.append(np.column_stack([arms, arms[:, 1] - arms[:, 0]]))
    raw = np.column_stack(values).reshape(len(grid), draws, -1)
    agg = parts(raw)
    for j, ot in enumerate(trial.ENDPOINTS):
        for k, name in enumerate(("arm0", "arm1", "effect")):
            summary = quantities(agg[:, :, 3 * j + k])
            if (
                reference == RANDOM
                and name == "effect"
                and law in SIMPLE
                and summary["variance"] > 1.0e-14
                and summary["higher_lower"] > 1.0e-12
            ):
                raise ValueError("higher dependence in a declared low-order function")
            yield {
                "reference": reference,
                "law": law,
                "ot": ot,
                "channel": name,
                "repeat": r,
                "draws": draws,
                **summary,
            }


def summarize(frame):
    results = []
    for scope, sub in (("eligible", frame[frame.eligible]), ("all", frame)):
        for keys, rows in sub.groupby(["reference", "law", "ot", "channel"]):
            ref, law, ot, channel = keys
            result = {
                "scope": scope,
                "reference": ref,
                "law": law,
                "ot": ot,
                "channel": channel,
                "studies": len(rows),
                "active": int((rows.variance > 1.0e-14).sum()),
            }
            for j in range(1, 4 + (ref == RANDOM)):
                good = rows.dropna(subset=[f"fraction_{j}"])
                m = len(good)
                result[f"fraction_{j}"] = good[f"fraction_{j}"].mean()
                result[f"mcse_{j}"] = (
                    np.linalg.norm(good[f"mcse_{j}"]) / m if m else np.nan
                )
            if ref == RANDOM:
                result["higher_lower"] = rows.higher_lower.mean()
                result["higher_upper"] = rows.higher_upper.mean()
            results.append(result)
    return pd.DataFrame(results)


def main(a):
    population = holdout.select(a.root)
    table = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    n = holdout.CONTEXT
    start = time.monotonic()
    reports = []
    for i, (site, people) in enumerate(population):
        u = trial.ranks(table[people], n)
        for r in range(trial.REPEATS):
            for law in trial.LAWS:
                for ref in (CLINICAL, RANDOM):
                    for row in evaluate(u, n, i, r, law, a.draws, a.seed, ref):
                        reports.append(
                            {
                                **row,
                                "cohort": site,
                                "eligible": site.startswith(("kidney", "melanoma")),
                            }
                        )
            print(site, r, round(time.monotonic() - start, 1), flush=True)
    scores = pd.DataFrame(reports)
    if (
        len(scores) != 3 * trial.REPEATS * len(trial.LAWS) * 2 * 9
        or scores[scores.eligible].cohort.nunique() != 2
    ):
        raise ValueError("inconsistent study selection")
    a.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(a.out / "draws.csv", index=False)
    summarize(scores).to_csv(a.out / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--draws", type=int, default=4096)
    p.add_argument("--seed", type=int, default=3213954)
    main(p.parse_args())
