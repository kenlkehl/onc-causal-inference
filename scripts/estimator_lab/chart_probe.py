"""Measure information about recorded characteristics after the locked test.

These diagnostic fits use context labels from the synthetic record table.
They are fitted after assessment and never enter a treatment estimator.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import assess, confirm
from .chart_check import N, records
from .history import CHECK, cohorts
from .validate_representations import observed


def evaluate(x, y, columns, context=N):
    if len(x) != len(y) or context >= len(x) or len(columns) != y.shape[1]:
        raise ValueError("mismatched rows or columns")
    x = np.array(x, dtype=float)
    if np.isinf(x).any():
        raise ValueError("invalid input")
    # Impute missing histories using only the context.
    usable = np.isfinite(x[:context]).any(0)
    x = x[:, usable]
    if not x.shape[1]:
        raise ValueError("no usable measurements")
    x = np.where(np.isfinite(x), x, np.nanmean(x[:context], 0))
    finite = np.isfinite(y)
    for mask in np.unique(finite, axis=1).T:
        c = np.flatnonzero(mask[:context])
        q = context + np.flatnonzero(mask[context:])
        if min(len(c), len(q)) < 100:
            continue
        ids = np.flatnonzero((finite == mask[:, None]).all(0))
        active = ids[(y[c][:, ids].std(0) > 1e-6) & (y[q][:, ids].std(0) > 1e-6)]
        if not len(active):
            continue
        value, corr = observed(x, y[:, active], c, q)
        for j, k in enumerate(active):
            yield {
                "name": columns[k],
                "domain": "shared" if k < 70 else "disease",
                "r2": value[j],
                "corr": corr[j],
                "n_context": len(c),
                "n_query": len(q),
            }


def run(a):
    conf = json.loads((a.results / "manifest.json").read_text())
    if confirm.describe(conf) != a.frozen:
        raise ValueError("wrong run")
    # Do not open the clinical labels until *all* predictions are final.
    for family in ("external", "chart"):
        assess.load(a.results, family, a.frozen, alternative=bool(conf["alternative"]))
    meta, *_ = cohorts(a.root)
    columns = meta["documented_columns"]
    raw = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    sections = []
    for i, expected in enumerate(CHECK):
        name, ids = records(a.root, i)
        if name != expected:
            raise ValueError("unexpected patients")
        confirm.verify_features(a.features, name, conf, confirm.VIEWS)
        bank = {}
        for view in ("text", "vocabulary", "indirect", "semantic", "short"):
            with np.load(a.features / name / (view + ".npz"), allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], ids)
                bank.update({k: f[k] for k in f.files if k != "rows"})
        np.testing.assert_allclose(
            bank["adapted"][:, : bank["indirect"].shape[1]], bank["indirect"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            bank["vocabulary"][:, : bank["text"].shape[1]], bank["text"], rtol=0, atol=1e-6
        )
        if set(bank) != {
            "text",
            "vocabulary",
            "indirect",
            "adapted",
            "neural",
            "short",
            "semantic",
        }:
            raise ValueError("missing registered features")
        for view, x in sorted(bank.items()):
            for obs in evaluate(x, raw[ids], columns):
                sections.append(dict(cohort=name, view=view, **obs))
    d = pd.DataFrame(sections)
    count = d.groupby(["cohort", "name"]).size()
    if count.min() != 7 or count.max() != 7 or len(d.cohort.unique()) != len(CHECK):
        raise ValueError("unpaired diagnostic")
    a.out.mkdir(exist_ok=False, parents=True)
    d.to_csv(a.out / "measurements.csv", index=False)
    cohort = d.groupby(["domain", "view", "cohort"])[["r2", "corr"]].mean().reset_index()
    cohort.to_csv(a.out / "cohorts.csv", index=False)
    summary = cohort.groupby(["domain", "view"])[["r2", "corr"]].mean()
    summary.to_csv(a.out / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/confirm_features"))
    run(p.parse_args())
