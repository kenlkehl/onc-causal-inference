"""Discover reproducible quantitative observations in the development corpus.

Use only dated note strings to fit the transformation. Store local row
indices and lexical hashes for replay of the controlled additions. Never
commit these arrays. Probe with separate labels only in --diagnose mode.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.quantities import Quantities, extract

from .chart_probe import evaluate
from .clean_panel import N, inputs
from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records


def cached(file):
    with np.load(file) as z:
        ptr = z["ptr"]
        ids = z["keys"]
        obs = z["trace"]
        if not (len(ids) == 4 * len(obs) == 4 * ptr[-1]):
            raise ValueError("misaligned lexical observations")
        return z["rows"], [(ids[4 * s : 4 * t], obs[s:t]) for s, t in itertools.pairwise(ptr)]


def learn(a):
    _, _, _, groups = cohorts(a.root)
    patients = json.loads((a.root / "train/patient_ids.json").read_text())
    a.base.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        key = DEVELOP[i]
        path = a.base / (key + ".npz")
        if path.exists():
            raise FileExistsError(path)
        start = time.monotonic()
        ids = selection(groups[key], i)
        data = {
            j: extract(remove_summary(v), phrases=a.phrases)
            for j, v in read_records(a.corpus, key, patients, ids)
        }
        rows = [data[j] for j in ids]
        ptr = np.cumsum([0] + [len(y) for _, y in rows])
        print(key, "measurements", ptr[-1], round(time.monotonic() - start, 1), flush=True)
        q, x = Quantities.learn(rows[:N], phrases=a.phrases)
        y = q.read(rows[N:])
        print(
            key, np.bincount(q.parts, minlength=3), round(time.monotonic() - start, 1), flush=True
        )
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez(
                f,
                rows=ids,
                keys=np.concatenate([k for k, v in rows]),
                trace=np.vstack([v for k, v in rows]),
                ptr=ptr,
                features=np.vstack([x, y]),
                parts=q.parts,
                quality=q.quality,
            )
        tmp.replace(path)


def diagnose(a):
    records = []
    for i in a.indices:
        name = DEVELOP[i]
        with np.load(a.base / (name + ".npz")) as f:
            with np.load(Path("lab/clean") / (name + ".npz")) as r:
                np.testing.assert_array_equal(f["rows"], r["rows"])
            columns = f["features"]
        actual, names, views = inputs(i)
        common = np.column_stack([views[k] for k in ("large", "pairs", "visits")])
        for v, x in (
            ("base", common),
            ("additional", columns),
            ("together", np.column_stack([common, columns])),
        ):
            records.extend(dict(cohort=name, reader=v, **row) for row in evaluate(x, actual, names))
    d = pd.DataFrame(records)
    d.to_csv(a.diagnose, index=False, mode="x")
    print(d.groupby(["reader", "domain"])[["r2", "corr"]].mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--base", type=Path, default=Path("lab/numbers"))
    p.add_argument("--diagnose", type=Path)
    p.add_argument("--phrases", action="store_true")
    a = p.parse_args()
    diagnose(a) if a.diagnose else learn(a)
