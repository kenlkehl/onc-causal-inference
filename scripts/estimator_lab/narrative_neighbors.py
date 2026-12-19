"""Context-only co-occurrence of learned terms within a single document."""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.phrase_groups import indicators

from .narrative_language import read
from .report_inputs import N, histories
from .reports_local import observed


def run(a):
    start = time.monotonic()
    for i in a.indices:
        outfile = a.out / f"neighbors_{i}.npz"
        if outfile.exists():
            raise FileExistsError(outfile)
        names, _ = read(a.out, i)
        _, records = histories(i, a.root, a.corpus)
        context = records[:N]
        lookup = set(names)
        by_patient = []
        running = np.zeros((len(names), len(names)))
        total = 0
        for j in range(0, N, 256):
            rows = []
            for notes in context[j : j + 256]:
                contents = [clauses([d]).intersection(lookup) for d in notes]
                by_patient.append(set().union(*contents))
                rows.extend(contents)
            counts = indicators(rows, names).astype(float)
            running += (counts.T @ counts).toarray()
            total += len(rows)
        x, keys = observed(i, a.raw)
        order = {w: j for j, w in enumerate(keys)}
        np.testing.assert_array_equal(
            x[:N, [order[k] for k in names]], indicators(by_patient, names).toarray()
        )
        with outfile.open("xb") as out:
            np.savez_compressed(out, names=names, cov=running, total=total)
        print(i, total, len(names), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--raw", type=Path, default=Path("lab/report_inventory"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/narrative_language"))
    run(p.parse_args())
