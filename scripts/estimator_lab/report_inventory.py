"""Cache exact context-learned phrase occurrences for full-chart stress tests only.
Use local, protected storage. The case identifiers and words remain private.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import indicators, vocabulary

from .report_inputs import N, histories


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        path = a.out / f"input_{i}.npz"
        if path.exists():
            raise FileExistsError(path)
        rows, notes = histories(i, a.root, a.corpus)
        records = [clauses(item) for item in notes]
        terms = vocabulary(records[:N], limit=4096, minimum=0.01)
        x = indicators(records, terms).toarray().astype(np.uint8)
        sizes = np.percentile(x[:N].mean(0), [0, 25, 50, 75, 100])
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(f, rows=rows, words=terms, x=x)
        tmp.replace(path)
        print(i, x.shape, np.round(sizes, 3), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/report_inventory"))
    run(p.parse_args())
