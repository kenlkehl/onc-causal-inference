"""Scoring only. How far did population predictions move with clinical selection?

Use paired assignments and the simulator's *post hoc* expected shift in the
unadjusted contrast. No parameter computed here is used by the estimator.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import reader_eval, reader_summary
from . import reader_trials as sim


def expected_shift(mean, propensity):
    """Oracle means among the assigned vs among all context patients.

    This is an expected-mass ratio. It need not equal the expectation of the
    sample ratio of a random numerator and a random treatment count.
    """
    n = len(mean)
    if (
        mean.shape != (n, 2)
        or propensity.shape != (n,)
        or not n
        or not np.isfinite(mean).all()
        or not ((propensity > 0) & (propensity < 1)).all()
    ):
        raise ValueError("invalid selection model")
    assigned = np.column_stack([1 - propensity, propensity])
    shift = np.sum((mean - mean.mean(0)) * assigned, 0) / assigned.sum(0)
    return {"c": shift[0], "t": shift[1], "d": shift[1] - shift[0]}


def references(a, protocol, samples):
    frame = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    n = protocol["n"]
    for i, (key, rows, _) in enumerate(samples):
        rank = sim.ranks(frame[rows], n)
        for r, law in product(range(sim.REPEATS), sim.LAWS):
            surface = sim.mechanism(rank, n, i, law, r)
            for ot in sim.ENDPOINTS:
                y, unit = sim.scaled_means(surface, ot)
                truth = expected_shift(y[:n] / unit, surface.policy)
                query = (y[n:, 1] - y[n:, 0]) / unit
                yield {
                    "cohort": key,
                    "law": law,
                    "repeat": r,
                    "ot": ot,
                    **truth,
                    "center": query.mean(),
                    "sd": query.std(),
                }


def paired(derived, results):
    keys = ["cohort", "law", "repeat", "ot"]
    if set(results.policy) != {"observed", "random"} or not results.supported.all():
        raise ValueError("need paired supported assignments")
    exact = pd.DataFrame(derived)
    q = results.merge(exact, how="left", on=keys, validate="many_to_one")
    if (
        q.center.isna().any()
        or not np.allclose(q.center, q.ate, atol=1e-12, rtol=1e-12)
        or not np.allclose(q.sd, q.variation, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("comparator does not match the simulated outcomes")
    base = [*keys, "method", "censor", "oracle", "c", "t", "d"]
    cols = base + ["cbias", "tbias", "dbias", "dmse", "dcmse"]
    x, y = [q[q.policy == pol][cols] for pol in ("random", "observed")]
    both = x.merge(y, on=base, validate="one_to_one", suffixes=("_random", "_observed"))
    if len(both) * 2 != len(q):
        raise ValueError("broken observation pairing")
    return both.drop(columns="oracle")


def summary(frame, by=()):
    rows = []
    keys = ["ot", "method", *by]
    for values, x in frame.groupby(keys, dropna=False):
        unit = 1 if values[0] == "continuous" else 100
        info = dict(zip(keys, values, strict=True))
        info.update(pairs=len(x))
        for tag in ("c", "t", "d"):
            shift = x[tag].to_numpy()
            before = x[tag + "bias_random"].to_numpy()
            after = x[tag + "bias_observed"].to_numpy()
            delta = after - before
            den = shift @ shift

            def rms(v, unit=unit):
                return unit * np.sqrt(np.mean(v**2))

            def fraction(v, shift=shift, den=den):
                return np.nan if den < 1.0e-12 else (shift @ v) / den

            info.update(
                {
                    tag + "expected": rms(shift),
                    tag + "actual": rms(delta),
                    tag + "residual": fraction(delta),
                    tag + "pre": fraction(before),
                    tag + "post": fraction(after),
                    tag + "error_random": rms(before),
                    tag + "error_observed": rms(after),
                }
            )
        for policy in ("random", "observed"):
            info["cate_" + policy] = unit * np.sqrt(np.mean(x["dmse_" + policy]))
            info["within_" + policy] = unit * np.sqrt(np.mean(x["dcmse_" + policy]))
        rows.append(info)
    return pd.DataFrame(rows)


def run(a):
    if not a.frozen:
        raise ValueError("expected the original comparison digest")
    protocol, samples = reader_eval.check(a)
    coverage, scores = reader_summary.score_frame(a, protocol, reader_eval.path_for)
    population = ["cohort", "ot", "law", "repeat"]
    keep = coverage.groupby(population).supported.transform("all")
    paired_keys = coverage[keep][[*population, "policy"]]
    accepted = scores.merge(paired_keys, validate="many_to_one")
    comparisons = paired(references(a, protocol, samples), accepted)
    a.report.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(a.report / "pairs.csv", index=False)
    for key in (None, "cohort", "law", "censor"):
        summary(comparisons, [key] if key else []).to_csv(
            a.report / ((key or "overall") + ".csv"), index=False
        )
    omitted = [
        summary(comparisons[comparisons.cohort != key]).assign(omit=key)
        for key in protocol["groups"]
    ]
    pd.concat(omitted, ignore_index=True).to_csv(a.report / "omit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument(
        "--compare-weights", type=Path, default=Path("lab/reader_work/calibration")
    )
    p.add_argument("--group-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--frozen", required=True)
    p.set_defaults(retain_predictions=True)
    run(p.parse_args())
