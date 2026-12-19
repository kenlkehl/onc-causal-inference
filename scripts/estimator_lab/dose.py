"""Nested, independent development challenge for binary effects of either sign.

Generate the same patients, response surface and random draws for all study
sizes and measurement widths. Only the simulator can see the response laws.
Policies change assignment, without changing future patients' potential means.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.tabular_pfn.unified_challenge import clinical_studies

from .development import Example
from .metrics import long, summary

WIDTHS = (8, 32, 500)
SIZES = (1280, 5000, 20000)
BLOCKS = 24
POLICIES = ("observed", "randomized", "balanced")


def studies(i, widths=WIDTHS, sizes=SIZES, q=512):
    seed = 745240 + i
    total = max(sizes)
    rng = np.random.default_rng([704198, seed])
    draw = rng.random(total)
    noise = rng.random(total)
    natural = expit((-2.8, 0.0, 2.8)[seed % 3])
    for row in clinical_studies(seed, total, q, randomized=False, sign=(-1.0) ** i, widths=widths):
        if row["endpoint"] != "binary" or row["law"] not in ("zero", "reversal"):
            continue
        x = row["X"]
        y0 = row["true_y0"]
        y1 = y0 + row["true_ite"]
        ref = np.column_stack((y0[total:], y1[total:]))
        # If the randomization is already balanced the two randomized
        # policies coincide. Score it once and explicitly reuse the result.
        policies = {"observed": row["t"][:total], "randomized": draw < natural}
        if natural != 0.5:
            policies["balanced"] = draw < 0.5
        for policy, a in policies.items():
            y = noise < np.where(a, y1[:total], y0[:total])
            for n in sizes:
                s = Study(x[:n], a[:n].astype(float), y[:n].astype(float), x[total:], "binary")
                labels = {
                    "ot": "binary",
                    "seed": seed,
                    "law": row["law"],
                    "form": row["modifier_form"],
                    "link": row["binary_link"],
                    "policy": policy,
                    "p": row["width"],
                    "n": n,
                    "rate": float(s.a.mean()),
                    "prevalence": float(s.y.mean()),
                    "design": "even" if natural == 0.5 else ("low" if natural < 0.5 else "high"),
                }
                yield Example(s, ref, 1.0, labels)


def equalize(f):
    """Scores on identical inputs are reused solely for comparing policies."""
    also = f[(f.policy == "randomized") & (f.design == "even")]
    if ((f.design == "even") & (f.policy == "balanced")).any():
        raise ValueError("duplicate balanced observations")
    return pd.concat((f, also.assign(policy="balanced")), ignore_index=True)


def describe(a):
    f = long(sorted(a.scores.glob("block_*.jsonl")))
    df = f[f.method.isin(a.method)]
    frame = equalize(df)
    keys = ["method", "seed", "n", "p", "law", "policy"]
    count = BLOCKS * len(SIZES) * len(WIDTHS) * len(POLICIES) * 2 * len(a.method)
    if (
        len(frame) != count
        or frame.duplicated(keys).any()
        or frame.groupby(["seed", "law"]).dvar.std().max() > 1e-8
    ):
        raise ValueError("unexpected comparison")
    a.out.mkdir(exist_ok=False, parents=True)
    for label, groups in [
        ("all", []),
        ("condition", ["policy", "p"]),
        ("balance", ["policy", "design"]),
        ("source", ["policy", "p", "design"]),
        ("form", ["policy", "form"]),
    ]:
        result = summary(frame, ["ot", "method", "n", "law", *groups])
        result.to_csv(a.out / (label + ".csv"), index=False)
    frame.to_csv(a.out / "details.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", nargs="+")
    p.add_argument("--scores", type=Path, default=Path("lab/dose_bfull"))
    p.add_argument("--out", type=Path, default=Path("lab/dose_final"))
    describe(p.parse_args())
