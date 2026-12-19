"""Extract features from indirect narratives. No labels, alignment or gold measurements."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .mixed_inputs import N, fingerprint
from .oblique import simulate
from .prose_dev import Cached
from .text_inputs import read_records


def histories(i, root, corpus):
    rec = simulate(i, N)
    all_notes = rec.context + rec.usual + rec.changed
    if root is None:
        return np.arange(len(all_notes)), all_notes
    _, _, _, groups = cohorts(root)
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    key = DEVELOP[i % len(DEVELOP)]
    rows = selection(groups[key], i % len(DEVELOP))
    prior = {j: remove_summary(notes) for j, notes in read_records(corpus, key, ids, rows)}
    repeated = np.r_[rows, rows[N:]]
    full = [
        sorted(prior[j] + r, key=lambda x: x["day_from_index"])
        for j, r in zip(repeated, all_notes, strict=True)
    ]
    return repeated, full


def read(reader, notes):
    left, right, stats = reader.read(notes[:N], notes[N:])
    size = stats["factor_columns"]
    z = np.vstack((left, right))
    if size < 1 or not np.isfinite(z).all():
        raise ValueError("no features or nonfinite values")
    return z[:, :-size], z[:, -size:]


def run(a):
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    api = Estimator.load(a.model).with_report_factors(alternatives=not a.all_statements)
    digest = fingerprint(a.model)
    if a.whole and a.encoders:
        raise ValueError("cached embeddings only cover short histories")
    for i in a.indices:
        path = a.out / f"input_{i}.npz"
        if path.exists():
            raise FileExistsError(path)
        rows, notes = histories(i, a.root if a.whole else None, a.corpus)
        print(i, "read", round(time.monotonic() - start, 2), flush=True)
        main, extra = read(api.reader, notes)
        values = {
            "default": main,
            "phrases": extra,
            "rows": rows,
            "digest": digest,
            "whole": a.whole,
        }
        print(i, "readout", main.shape, extra.shape, round(time.monotonic() - start, 2), flush=True)
        for key in a.encoders:
            second = replace(api.reader, report_encoder=Cached(a.cache / (key + ".npz")))
            # Apply the identical public path, replacing only the frozen
            # sentence encoder with its cached per-string outputs.
            base, factors = read(second, notes)
            np.testing.assert_allclose(base, main, atol=1.0e-7)
            np.testing.assert_allclose(factors[:N], extra[:N], atol=1.0e-7)
            values[key] = factors
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **values)
        tmp.replace(path)
        print(i, "complete", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--whole", action="store_true")
    p.add_argument("--all-statements", action="store_true")
    p.add_argument("--encoders", nargs="*", default=[])
    p.add_argument("--cache", type=Path, default=Path("lab/prose"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    run(p.parse_args())
