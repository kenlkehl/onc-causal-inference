"""Can a single, unnamed-feature reader find new signals in a long record?

The reader gets the whole (synthetic) oncology history and two documents
containing weak, individually unreliable indicators. It gets no key linking
words to measurements, outcomes or phenotypes. No simulated treatment law
or named clinical field is read during this step.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.incidence import WordFactors

from .coverage import remove_summary
from .discovery_inputs import selection
from .hints import histories
from .history import DEVELOP, cohorts
from .text_inputs import read_records

N = 4096


def added(i):
    # Each experiment uses a fresh vocabulary and a fresh mapping.
    rng = np.random.default_rng([768416, i])
    return histories(
        672208 + i,
        N,
        strength=(0.41, 0.53, 0.65)[i % 3],
        q=512,
        themes=int(rng.integers(9, 13)),
        clues=int(rng.integers(8, 11)),
        width=320,
        ragged=i >= 3,
    )


def fingerprint(directory):
    manifest = json.loads((directory / "model.json").read_text())
    return hashlib.sha256(
        json.dumps(
            [
                manifest["reader"],
                {k: v for k, v in manifest["sha256"].items() if k != manifest["regression"]},
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()


def run(a):
    start = time.monotonic()
    a.out.mkdir(exist_ok=True, parents=True)
    api = Estimator.load(a.model).with_word_factors(method="frequency")
    digest = fingerprint(a.model)
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    for i in a.indices:
        key = DEVELOP[i]
        path = a.out / (key + ".npz")
        if path.exists():
            raise FileExistsError(path)
        rows = selection(groups[key], i)
        source = {j: remove_summary(group) for j, group in read_records(a.corpus, key, ids, rows)}
        raw = [source[j] for j in rows]
        t = added(i).notes
        if len(raw) != N + 512 or len(raw) != len(t):
            raise ValueError("misaligned patients")
        combined = [
            sorted(u + v, key=lambda a: a["day_from_index"]) for u, v in zip(raw, t, strict=True)
        ]
        print(i, "read", round(time.monotonic() - start, 2), flush=True)
        left, right, stats = api.reader.read(combined[:N], combined[N:])
        width = stats["factor_columns"]
        if not width:
            raise ValueError("no factors found")
        matrix = np.vstack([left, right])
        if not np.isfinite(matrix).all():
            raise ArithmeticError("invalid features")
        print(i, "combined", matrix.shape, width, round(time.monotonic() - start, 2), flush=True)
        base = WordFactors.fit(raw[:N], method="categorical", allow_empty=True)
        plain = base.transform(raw) if base is not None else np.empty((len(raw), 0))
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            np.savez_compressed(
                f, rows=rows, matrix=matrix, width=width, plain=plain, digest=digest
            )
        tmp.replace(path)
        print(i, "complete", plain.shape, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--out", type=Path, default=Path("lab/mixed_words"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    run(p.parse_args())
