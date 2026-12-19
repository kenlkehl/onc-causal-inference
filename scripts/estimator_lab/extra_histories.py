"""Extract factual histories from eight more training cohorts.

These are reserved for evaluating readers selected on other patients.
No patient table, simulated assignments or responses are opened in this step.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator
from oci.note_learning.reader import vocabulary
from oci.note_learning.records import Histories, encode_histories

from .coverage import remove_summary
from .history import CHECK, DEVELOP, cohorts
from .text_inputs import read_records

FRESH = (
    "breast_q03",
    "breast_q05",
    "liver_q03",
    "lung_q04",
    "lung_q05",
    "rectum_q01",
    "rectum_q05",
    "testis_q01",
)
N = 1200
Q = 288


def locate(root):
    meta, index, mask, prior = cohorts(root)
    if set(FRESH) & set(DEVELOP + CHECK) or len(set(FRESH)) != len(FRESH):
        raise ValueError("used elsewhere")
    controls = [c["cohort"] for c in meta["cohorts"]]
    cancers = {meta["cohorts"][controls.index(k)]["cancer"] for k in DEVELOP}
    held = {meta["cohorts"][controls.index(k)]["cancer"] for k in CHECK}
    taken = np.concatenate(list(prior.values()))
    groups = []
    for i, key in enumerate(FRESH):
        if controls.count(key) != 1:
            raise ValueError("cohort absent or ambiguous")
        code = controls.index(key)
        entry = meta["cohorts"][code]
        if entry["split"] != "train" or entry["cancer"] not in cancers - held:
            raise ValueError("outside the unsealed development families")
        rows = np.flatnonzero(index == code)
        if len(rows) < N + Q or mask[rows].any() or np.intersect1d(rows, taken).size:
            raise ValueError("overlap with the auxiliary data or prior tests")
        rng = np.random.default_rng([87993524, i])
        groups.append((key, rng.permutation(rows)[: N + Q]))
    return groups


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(a):
    import torch

    torch.set_num_threads(1)
    studies = locate(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    model = Estimator.load(a.reader)
    tokenizer = vocabulary(a.tokenizer)
    sha = digest(a.tokenizer)
    identity = digest(a.reader / "model.json")
    start = time.monotonic()
    for i in a.indices:
        name, rows = studies[i]
        folder = a.out / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "records.npz"
        if path.exists():
            _, r = Histories.load(folder, sha, "extra")
            np.testing.assert_array_equal(r, rows)
            with np.load(path) as f:
                if str(f["reader"]) != identity or int(f["n"]) != N:
                    raise ValueError("different comparison reader")
            continue
        notes = {j: remove_summary(hist) for j, hist in read_records(a.corpus, name, ids, rows)}
        records = [notes[j] for j in rows]
        if any(len(x) == 0 for x in records):
            raise ValueError("empty chart")
        print(name, "read", len(records), round(time.monotonic() - start, 1), flush=True)
        docs = encode_histories(records, tokenizer)
        print(name, "tokens", len(docs.tokens), round(time.monotonic() - start, 1), flush=True)
        x, q, _metrics = model.reader.read(records[:N], records[N:])
        print(name, "reference", x.shape, q.shape, round(time.monotonic() - start, 1), flush=True)
        docpath = folder / "tokens.bin"
        tmp = docpath.with_suffix(".partial")
        docs.tokens.astype("<u2").tofile(tmp)
        tmp.replace(docpath)
        temp = path.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez(
                f,
                patients=rows,
                sha=sha,
                split="extra",
                tokens=docs.ptr,
                notes=docs.patient,
                days=docs.dates,
                reader=identity,
                n=N,
                comparator=np.vstack([x, q]),
            )
        temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, choices=range(len(FRESH)), nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--out", type=Path, default=Path("lab/extra"))
    p.add_argument("--tokenizer", type=Path, default=Path("lab/raw_notes/tokenizer.json"))
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--reader", type=Path, default=Path("research_models/study_effects"))
    build(p.parse_args())
