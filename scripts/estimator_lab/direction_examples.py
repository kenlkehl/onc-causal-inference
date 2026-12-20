"""Reproduce the direction ceilings and check a scale estimate from observed data.

The practical rule sees only the known sign product, treatment, observable
response, missingness, and patient representation. The mathematical lower
bracket uses a different, fixed linear scale in an analytic risk calculation.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import direction_bound as theory


def transformed(sign_treatment, observed):
    """Use empirical complete fraction and mean. Missing outcomes are recorded as NaN."""
    if (
        sign_treatment.shape != observed.shape
        or sign_treatment.ndim != 2
        or np.isinf(observed).any()
        or not np.isin(sign_treatment, [-1, 1]).all()
    ):
        raise ValueError("invalid factual observations")
    seen = np.isfinite(observed)
    count = seen.sum(1, keepdims=True)
    if (count < 1).any():
        raise ValueError("no observations")
    mu = np.nansum(observed, axis=1, keepdims=True) / count
    return np.where(
        seen, sign_treatment * (observed - mu) * observed.shape[1] / count, 0.0
    )


def scale(n, p, power, squares):
    """Estimate squared correlation from the squared length and observed response scale."""
    if (
        n < 2
        or p < 2
        or not np.isfinite([power, squares]).all()
        or min(np.min(power), np.min(squares)) < 0.0
    ):
        raise ValueError("invalid moments")
    noise = p * squares
    signal = np.maximum(0.0, power - noise)
    return (2.0 / (n - 1)) * signal / np.maximum(1.0e-14, signal + noise)


def linear_fit(x, treatment, modifier, response):
    """A concrete estimator. The sign modifier is given in this favorable experiment."""
    x = np.asarray(x, dtype=float)
    a, h, y = (np.asarray(v, dtype=float) for v in (treatment, modifier, response))
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or any(v.shape != (len(x),) for v in (a, h, y))
        or not np.isin([a, h], [-1.0, 1.0]).all()
    ):
        raise ValueError("missing observations or signs")
    z = transformed((a * h)[None, :], y[None, :])[0]
    direction = x.T @ z
    return direction * scale(*x.shape, direction @ direction, z @ z)


def check(law, n, p, repetitions, rng, *, batch=30):
    """Draw the exact sufficient statistics in a rotated frame, scoring on fresh records.

    Rotational symmetry permits U=e1 for simulation. Conditional on the labels
    and the observed first coordinate, each remaining score coordinate is
    independent Gaussian noise with variance sum(z_i^2). The estimator receives
    their combined squared length, never the name of the first component.
    """
    samples = []
    for i in range(0, repetitions, batch):
        m = min(batch, repetitions - i)
        hidden = rng.standard_normal((m, n))
        measured = hidden * np.sqrt(law.retained)
        measured += np.sqrt(1.0 - law.retained) * rng.standard_normal((m, n))
        factor = 2 * rng.integers(2, size=(m, n), dtype=np.int8) - 1
        if law.ot == "continuous":
            response = law.coefficient * factor * hidden + rng.normal(size=(m, n))
        else:
            prob = expit(law.intercept + 2 * law.coefficient * factor * hidden)
            response = (rng.random(prob.shape) < prob).astype(float)
            if law.ot == "rmst":
                response = np.where(
                    rng.random(prob.shape) < law.observed, 0.2 + 0.8 * response, np.nan
                )
        z = transformed(factor, response)
        first = (z * measured).sum(1)
        squares = (z * z).sum(1)
        total = first**2 + squares * rng.chisquare(p - 1, size=m)
        weight = scale(n, p, total, squares)
        gain = (2 * law.linear * weight * first - weight**2 * total) / law.spread**2
        samples.extend(gain)
    return float(np.mean(samples)), float(
        np.std(samples, ddof=1) / np.sqrt(repetitions)
    )


def panels():
    for k, sd in (
        ("binary", 0.05),
        ("binary", 0.10),
        ("continuous", 0.30),
        ("rmst", 0.10),
    ):
        for r in (1.0, 0.6):
            law = theory.law(k, sd, r, observed=0.7 if k == "rmst" else 1.0)
            for n, p in ((4096, 500), (20000, 500), (20000, 20)):
                yield law, n, p


def simulate(args):
    rows = []
    prefix = args.out / "parts"
    prefix.mkdir(exist_ok=True, parents=True)
    if args.repetitions < 2:
        raise ValueError("need multiple draws")
    for i, (law, n, p) in enumerate(panels()):
        f = prefix / f"{i}.csv"
        info = {
            **asdict(law),
            "n": n,
            "p": p,
            "draws": args.repetitions,
            "seed": args.seed,
        }
        if not f.exists():
            value, se = check(
                law, n, p, args.repetitions, np.random.default_rng([args.seed, i])
            )
            record = {
                **info,
                "estimate": value,
                "se": se,
                "fixed": law.attainable(n, p),
                "ceiling": law.ceiling(n, p),
            }
            temp = f.with_suffix(".part")
            pd.DataFrame([record]).to_csv(temp, index=False)
            temp.replace(f)
        block = pd.read_csv(f, float_precision="round_trip")
        record = block.iloc[0].to_dict()
        if (
            len(block) != 1
            or any(record[k] != v for k, v in info.items())
            or record["fixed"] != law.attainable(n, p)
            or record["ceiling"] != law.ceiling(n, p)
            or record["se"] <= 0.0
            or record["estimate"] > record["ceiling"] + 6 * record["se"]
        ):
            raise ValueError("different simulation or inconsistent risk")
        rows.append(record)
        print(
            i,
            law.ot,
            law.spread,
            n,
            p,
            round(record["estimate"], 4),
            round(record["se"], 4),
            flush=True,
        )
    return pd.DataFrame(rows)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    laws = list(theory.catalog())
    pd.DataFrame([asdict(t) for t in laws]).to_csv(args.out / "laws.csv", index=False)
    amounts = []
    for j, t in enumerate(laws):
        for p in (20, 100, 500):
            needed = t.necessary(p)
            for n in (1024, 4096, 5000, 20000, 100000):
                amounts.append(
                    {
                        **asdict(t),
                        "index": j,
                        "p": p,
                        "n": n,
                        "upper": t.ceiling(n, p),
                        "fixed": t.attainable(n, p),
                        "minimum": int(np.ceil(needed))
                        if np.isfinite(needed)
                        else None,
                    }
                )
    pd.DataFrame(amounts).to_csv(args.out / "limits.csv", index=False)
    simulate(args).to_csv(args.out / "observations.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repetitions", type=int, default=2000)
    p.add_argument("--seed", type=int, default=117120)
    main(p.parse_args())
