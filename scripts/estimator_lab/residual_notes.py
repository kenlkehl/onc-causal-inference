"""Development ablation. Drop sentences with literal study-specific findings.

This intervention uses the *writer's* instruction sheet in preparing the
experiment. It removes both polarities uniformly. A model receives neither
the sheet nor the deletion indicators. This is a stress test for the other
evidence remaining in a synthetic chart, not a clinical text normalizer.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.api import Estimator

from .coverage import remove_summary
from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records

N = 4096


def phrases(features):
    terms = []
    for f in features:
        v = f["definition"]
        pairs = v.removeprefix("1 = ").split(" 0 = ")
        if not v.startswith("1 = ") or len(pairs) != 2:
            raise ValueError("unknown form")
        for w in pairs:
            s = " ".join(w.lower().rstrip(".").split())
            if len(s) < 6 or "." in s:
                raise ValueError("unexpected rendering")
            terms.append(s)
    if not terms or len(terms) != len(set(terms)):
        raise ValueError("ambiguous description")
    return tuple(terms)


def scrub(notes, terms):
    out = []
    removed = pieces = 0
    clean = remove_summary(notes)
    for d in clean:
        keep = []
        text = d["text"]
        normalized = " ".join(text.lower().split())
        if not any(t in normalized for t in terms):
            out.append(d)
            continue
        for w in re.split(r"(?<=[.!?])\s+|[\n\r]+", text):
            s = " ".join(w.lower().split())
            if s:
                pieces += 1
                if any(t in s for t in terms):
                    removed += 1
                else:
                    keep.append(w)
        if keep:
            text = "\n".join(keep)
            if any(t in " ".join(text.lower().split()) for t in terms):
                raise ValueError("phrase crosses a split")
            out.append({"day_from_index": d["day_from_index"], "text": text})
    return out, (len(clean), len(out), removed, pieces)


def build(a):
    import torch

    torch.set_num_threads(1)
    reader = Estimator.load(a.bundle).reader
    start = time.monotonic()
    _, _, _, groups = cohorts(a.root)
    ids = json.loads((a.root / "train" / "patient_ids.json").read_text())
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        key = DEVELOP[i]
        dst = a.out / (key + ".npz")
        if dst.exists():
            raise FileExistsError(dst)
        rows = selection(groups[key], i)
        features = json.loads((a.design / key / "cohort.json").read_text())["disease_features"]
        terms = phrases(features)
        changed = {}
        totals = []
        for j, records in read_records(a.corpus, key, ids, rows):
            changed[j], info = scrub(records, terms)
            totals.append(info)
        if len(rows) != N + 512:
            raise ValueError("incomplete cohort")
        histories = [changed[j] for j in rows]
        print(i, "cleaned", np.sum(totals, axis=0), round(time.monotonic() - start, 1), flush=True)
        c, q, stats = reader.read(histories[:N], histories[N:])
        print(i, "read", stats, round(time.monotonic() - start, 1), flush=True)
        with dst.open("xb") as f:
            np.savez_compressed(
                f, rows=rows, x=np.vstack([c, q]), totals=np.sum(totals, axis=0), **stats
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/remainder"))
    build(p.parse_args())
