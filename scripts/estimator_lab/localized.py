"""Evaluate vocabulary selection for anonymous cues in long development histories.

The input layer stores occurrence matrices without clinical labels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrases import Background, Reader, local_terms, presence

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .mixed_inputs import N, added
from .text_inputs import read_records


def collect(a):
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    ref = Background.load(a.background)
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    scan = Reader()
    start = time.monotonic()
    for i in a.indices:
        key = DEVELOP[i]
        rows = selection(groups[key], i)
        original = {j: scan(remove_summary(r)) for j, r in read_records(a.corpus, key, ids, rows)}
        raw = [original[j] for j in rows]
        print(i, "read", round(time.monotonic() - start, 2), flush=True)
        extras = [scan(row) for row in added(i).notes]
        # The token scanner restarts at note boundaries. The union of
        # document presence and repetition masks respects this property.
        both = []
        for (s, m), (t, v) in zip(raw, extras, strict=True):
            allkeys, idx, counts = np.unique(np.r_[s, t], return_inverse=True, return_counts=True)
            reps = counts > 1
            reps[idx[np.r_[m, v]]] = True
            both.append((allkeys, reps))
        for name, items in [("combined", both), ("ordinary", raw)]:
            keys, x, quality, repeated = local_terms(items[:N], ref, limit=1536)
            q = presence(keys, [v[0] for v in items[N:]])
            path = root / (key + "_" + name + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(
                    f,
                    rows=rows,
                    x=x.astype(np.uint8),
                    q=q.astype(np.uint8),
                    keys=keys,
                    ref=ref.count[keys],
                    size=ref.size,
                    quality=quality,
                    repeated=repeated,
                )
            print(i, name, x.shape, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/enrichment"))
    p.add_argument("--background", type=Path, default=Path("lab/local/base.npz"))
    collect(p.parse_args())
