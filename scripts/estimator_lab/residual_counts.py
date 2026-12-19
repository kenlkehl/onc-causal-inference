"""Cache unlabeled word counts from the sentence deletion challenge.

The writer sheet is used only by scrub() to prepare the ablation. The
matrix records every frequent lexical key. There is no patient table,
role, list of possible concepts or label among the reader's inputs.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from oci.estimator_lab.tokens import BINS, tokenize

from .clean_panel import N
from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .residual_notes import phrases, scrub
from .text_inputs import read_records


def run(a):
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        key = DEVELOP[i]
        dst = a.out / f"{i}.npz"
        if dst.exists():
            raise FileExistsError(dst)
        rows = selection(groups[key], i)
        terms = (
            phrases(json.loads((a.design / key / "cohort.json").read_text())["disease_features"])
            if not a.intact
            else None
        )
        counts = {}
        total = np.zeros(4, dtype=int)
        for j, notes in read_records(a.corpus, key, ids, rows):
            if a.intact:
                records = remove_summary(notes)
            else:
                records, stats = scrub(notes, terms)
                total += stats
            words = tokenize(records)[0][0]
            counts[j] = np.unique(words, return_counts=True)
        if not a.intact:
            with np.load(a.ablation / (key + ".npz")) as z:
                np.testing.assert_array_equal(total, z["totals"])
                np.testing.assert_array_equal(rows, z["rows"])
        print(i, "parsed", round(time.monotonic() - start, 1), flush=True)
        keys, values = zip(*(counts[j] for j in rows), strict=True)
        ptr = np.cumsum([0] + [len(v) for v in values])
        x = sparse.csr_matrix(
            (np.concatenate(values).astype(np.int32), np.concatenate(keys), ptr),
            shape=(len(rows), BINS),
        )
        seen = np.bincount(x[:N].indices, minlength=BINS)
        keep = np.flatnonzero(seen >= 8)
        z = x[:, keep]
        if z.data.max() > 65535:
            raise ValueError("too many repetitions")
        tmp = dst.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez(
                f,
                keys=keep.astype(np.int32),
                indptr=z.indptr,
                indices=z.indices,
                value=z.data.astype(np.uint16),
                n=N,
                rows=rows,
                intact=a.intact,
            )
        tmp.replace(dst)
        print(i, z.shape, z.nnz, round(time.monotonic() - start, 1), flush=True)


def read(file):
    with np.load(file) as f:
        keys = f["keys"]
        x = sparse.csr_matrix(
            (f["value"].astype(np.float32), f["indices"], f["indptr"]),
            shape=(len(f["rows"]), len(keys)),
        )
        return x, keys, int(f["n"]), f["rows"], bool(f["intact"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--ablation", type=Path, default=Path("lab/remainder"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--intact", action="store_true")
    p.add_argument("--out", type=Path, default=Path("lab/residual_counts"))
    run(p.parse_args())
