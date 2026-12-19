"""Measure dependence on exact wording after the synthetic summary is gone."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .clean_panel import inputs, probes
from .clean_panel import studies as generate
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .metrics import long, summary


def remainder(i, folder=Path("lab/remainder")):
    key = DEVELOP[i]
    raw, names, values = inputs(i)
    _, _, _, groups = cohorts(Path("lab/rich_arrays"))
    with np.load(folder / (key + ".npz")) as z:
        if not np.array_equal(z["rows"], selection(groups[key], i)):
            raise ValueError("misaligned histories")
        with np.load(Path("lab/clean") / (key + ".npz")) as r:
            np.testing.assert_array_equal(z["rows"], r["rows"])
        values["remaining"] = z["x"]
    return raw, names, values


def studies(i):
    yield from generate(i, reader=remainder, views=("remaining", "remaining+table"))


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    feature = []
    diagnostic = []
    for i, key in enumerate(DEVELOP):
        raw, names, values = remainder(i)
        diagnostic.extend(
            probes(
                i,
                raw,
                names,
                values,
                ("remaining", "large+pairs+visits", "remaining+table", "large+pairs+visits+table"),
            )
        )
        with np.load(Path("lab/remainder") / (key + ".npz")) as f:
            feature.append(
                {
                    "cohort": key,
                    "notes": int(f["totals"][0]),
                    "kept": int(f["totals"][1]),
                    "sentences": int(f["totals"][2]),
                }
            )
    pd.DataFrame(feature).to_csv(a.out / "notes.csv", index=False)
    d = pd.DataFrame(diagnostic)
    d.to_csv(a.out / "probe.csv", index=False)
    d.groupby(["generic", "view"])[["r2", "corr"]].mean().to_csv(a.out / "availability.csv")
    rows = []
    for folder, views in [
        ("clean", ["large+pairs+visits", "large+pairs+visits+table"]),
        ("remainder", ["remaining", "remaining+table"]),
    ]:
        records = long(
            [a.root / f"{folder}_b{a.tag}" / f"block_{i}.jsonl" for i in range(len(DEVELOP))]
        )
        part = records[(records.method == a.model) & (records.view.isin(views))]
        rows.append(part)
    h = pd.concat(rows, ignore_index=True)
    k = ["cohort", "ot", "law"]
    if len(h) != 4 * 6 * 15 or h.duplicated(k + ["view"]).any() or h.groupby(k).size().min() != 4:
        raise ValueError("unpaired studies")
    np.testing.assert_allclose(h.groupby(k).dvar.std(), 0, atol=1e-8)
    h["new"] = h.law.isin(["new", "mixed"])
    for key, extra in [("overall", []), ("disease", ["new"]), ("cases", ["cohort", "law"])]:
        summary(h, keys=["ot", "view", *extra]).to_csv(a.out / (key + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab"))
    p.add_argument("--tag", default="full")
    run(p.parse_args())
