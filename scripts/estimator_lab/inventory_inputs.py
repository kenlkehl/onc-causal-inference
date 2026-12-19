"""Unigram inputs from unlabeled clinical histories. No external dictionary."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.inventory import candidates, extract, table

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .mixed_inputs import N, added
from .text_inputs import read_records


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    for i in a.indices:
        key = DEVELOP[i]
        rows = selection(groups[key], i)
        raw = {
            j: extract(remove_summary(notes)) for j, notes in read_records(a.corpus, key, ids, rows)
        }
        original = [raw[j] for j in rows]
        additional = [extract(item) for item in added(i).notes]
        mixed = [np.union1d(x, y) for x, y in zip(original, additional, strict=True)]
        for label, entries in (("combined", mixed), ("ordinary", original)):
            keys = candidates(entries[:N])
            x = table(keys, entries)
            p = x[:N].mean(0)
            path = a.out / (key + "_" + label + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(
                    f, keys=keys, rows=rows, x=x[:N].astype(np.uint8), q=x[N:].astype(np.uint8)
                )
            print(
                i,
                label,
                len(keys),
                np.round([min(p[: min(k, len(keys))]) for k in [768, 1536, 3072, len(keys)]], 3),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/inventory"))
    run(p.parse_args())
