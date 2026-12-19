"""Construct development inputs for studying new clinical vocabulary.

Only pretreatment text, relative dates and alignment IDs can be read here.
Even vocabulary selection within a disease is fitted on context only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrases import Background, Reader, local_terms, presence

from .history import DEVELOP, cohorts
from .text_inputs import read_records


def background(root, corpus, per=224):
    meta, ix, keep, _ = cohorts(root)
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    rng = np.random.default_rng(90464)

    def notes():
        for i in np.unique(ix[keep]):
            key = meta["cohorts"][i]["cohort"]
            rows = np.flatnonzero(ix == i)
            rows = rng.choice(rows, min(per, len(rows)), replace=False)
            if not keep[rows].all():
                raise ValueError("unexpected population")
            for _, items in read_records(corpus, key, ids, rows):
                yield items
            print(key, len(rows), flush=True)

    return Background.learn(notes())


def selection(rows, i, n=4096, q=512):
    if len(rows) < n + q:
        raise ValueError("insufficient patients")
    return np.random.default_rng([960188, i]).permutation(rows)[: n + q]


def extract(root, corpus, out, key, rows, ref, n=4096):
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    read = Reader()
    docs = {j: read(notes) for j, notes in read_records(corpus, key, ids, rows)}
    keys, x, score, repetition = local_terms([docs[j] for j in rows[:n]], ref)
    q = presence(keys, [docs[j][0] for j in rows[n:]])
    np.savez_compressed(
        out / (key + ".npz"),
        rows=rows,
        keys=keys,
        context=x.astype(bool),
        query=q.astype(bool),
        quality=score,
        multiple=repetition,
    )
    print(key, n, len(q), len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/local"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bg = a.out / "base.npz"
    t0 = time.monotonic()
    if a.part == -1:
        result = background(a.root, a.corpus)
        result.save(bg)
        print("background", result.size, round(time.monotonic() - t0, 1), flush=True)
    elif 0 <= a.part < a.parts:
        ref = Background.load(bg)
        _, _, _, groups = cohorts(a.root)
        for i in range(a.part, len(DEVELOP), a.parts):
            key = DEVELOP[i]
            extract(a.root, a.corpus, a.out, key, selection(groups[key], i), ref)
            print(round(time.monotonic() - t0, 1), flush=True)
    else:
        p.error("bad worker index")
