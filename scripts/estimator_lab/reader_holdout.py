"""Fresh rows of familiar synthetic training cohorts. No outcome generation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories, encode_histories
from oci.trajectory_learning.observations import Records

from . import chart_check, series_inputs
from .confirm_models import digest
from .coverage import remove_summary
from .history import CHECK, cohorts
from .raw_histories import split
from .text_inputs import read_records

CONTEXT = 4096
QUERY = 1024
NAMES = ("ovary_q01", "kidney_q04", "melanoma_q03")


def select(root):
    _, _, trained, groups = cohorts(root)
    prior = dict(split(root, "develop"))
    prior.update(dict(chart_check.records(root, i) for i in range(len(CHECK))))
    result = []
    for i, name in enumerate(NAMES):
        available = np.setdiff1d(groups[name], prior[name])
        rows = np.random.default_rng([610897, i]).permutation(available)[
            : CONTEXT + QUERY
        ]
        if (
            len(rows) != CONTEXT + QUERY
            or trained[rows].any()
            or np.intersect1d(prior[name], rows).size
        ):
            raise ValueError("not enough separate patients")
        result.append((name, rows))
    return result


def run(a):
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    token = vocabulary(a.tokenizer)
    ver = digest(a.tokenizer)
    start = time.perf_counter()
    for name, rows in select(a.root):
        if name not in a.cohorts:
            continue
        base = a.out / name
        base.mkdir(exist_ok=True, parents=True)
        source = digest(a.root / "manifest.json")
        numbers = base / "numeric.npz"
        if not numbers.exists():
            stream = series_inputs.cohort(a.corpus / name, ids, rows)
            stream.save(numbers, rows, source)
        Records.load(numbers, rows, source)
        print(name, "series", time.perf_counter() - start, flush=True)
        if not (base / "records.npz").exists():
            notes = {
                k: remove_summary(items)
                for k, items in read_records(a.corpus, name, ids, rows)
            }
            h = encode_histories([notes[k] for k in rows], token)
            if (np.diff(h.patient) == 0).any():
                raise ValueError("absent notes")
            h.tokens.astype("<u2").tofile(base / "tokens.bin")
            with (base / "records.npz").open("xb") as f:
                np.savez(
                    f,
                    patients=rows,
                    sha=ver,
                    split="extra",
                    tokens=h.ptr,
                    notes=h.patient,
                    days=h.dates,
                )
        h, idx = Histories.load(base, ver, "extra")
        np.testing.assert_array_equal(idx, rows)
        print(
            name,
            h.n,
            len(h.dates),
            len(h.tokens),
            round(time.perf_counter() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("cohorts", nargs="+", choices=NAMES)
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument(
        "--tokenizer", type=Path, default=Path("lab/raw_notes/tokenizer.json")
    )
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
