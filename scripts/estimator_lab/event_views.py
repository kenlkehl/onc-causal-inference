"""Learn additional views of auxiliary records from co-occurring raw events.

The disease, assignment and outcomes are unavailable. Only event measurements
prior to the decision can supply an additional training view.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from oci.estimator_lab.events import describe

from .history import CHECK, DEVELOP, cohorts


def read(corpus, ids, name, rows):
    expected = {int(ids[i].split(":")[1]): int(i) for i in rows}
    if len(expected) != len(rows) or any(ids[i].split(":")[0] != name for i in rows):
        raise ValueError("invalid patient list")
    for file in sorted((corpus / name / "records").glob("*.parquet")):
        data = pq.ParquetFile(file).read(
            columns=["patient_id", "vitals", "pros", "labs", "encounters"], use_threads=False
        )
        for row in data.to_pylist():
            i = expected.pop(row["patient_id"])
            yield i, describe(row)
    if expected:
        raise ValueError("incomplete source charts")


def extract(root, corpus, out, include_assessment=False):
    meta, ix, keep, groups = cohorts(root)
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    train = {meta["cohorts"][i]["cohort"]: np.flatnonzero(ix == i) for i in np.unique(ix[keep])}
    out.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    if not include_assessment:
        # Index the open-ended channel names as new measurement codes appear.
        import array

        values = {}
        for key, rows in train.items():
            for i, series in read(corpus, ids, key, rows):
                for k, v in series.items():
                    if k not in values:
                        values[k] = (array.array("i"), array.array("f"))
                    values[k][0].append(i)
                    values[k][1].append(v)
            print(key, len(rows), round(time.monotonic() - started, 1), flush=True)
        names = [k for k in sorted(values) if len(values[k][0]) >= min(500, keep.sum() // 20)]
        matrix = np.full((len(ids), len(names)), np.nan, np.float32)
        for j, k in enumerate(names):
            matrix[np.asarray(values[k][0]), j] = np.asarray(values[k][1])
        (out / "keys.json").write_text(json.dumps(names) + "\n")
    else:
        names = [tuple(k) for k in json.loads((out / "keys.json").read_text())]
        matrix = np.load(out / "auxiliary.npy")
        lookup = {name: j for j, name in enumerate(names)}
        for key in DEVELOP + CHECK:
            for i, series in read(corpus, ids, key, groups[key]):
                for k, v in series.items():
                    if k in lookup:
                        matrix[i, lookup[k]] = v
            print(key, round(time.monotonic() - started, 1), flush=True)
    # Missingness of a count corresponds to zero occurrences. Absence
    # of a continuous measurement remains an unknown value.
    selected = (
        np.flatnonzero(keep) if not include_assessment else np.concatenate(list(groups.values()))
    )
    for j, k in enumerate(names):
        if k[-1] in ("count", "recent"):
            matrix[selected, j] = np.nan_to_num(matrix[selected, j])
    file = "all.npy" if include_assessment else "auxiliary.npy"
    print(matrix.shape, file, flush=True)
    np.save(out / file, matrix)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/events"))
    p.add_argument("--assessment-inputs", action="store_true")
    a = p.parse_args()
    extract(a.root, a.corpus, a.out, a.assessment_inputs)
