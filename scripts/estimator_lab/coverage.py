"""Evaluate new terminology under coverage and writer shift on development cases.

Reader fitting and application are unsupervised. The writer identity is only
used to define populations, and the disease measurements only for scoring.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrases import (
    Background,
    PhraseBasis,
    Reader,
    local_terms,
    presence,
)

from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .text_inputs import read_records
from .validate_representations import observed


def writer(identity, pid):
    if identity["kind"] != "patient_mixture_v1":
        raise ValueError("need a two-writer corpus")
    # Reproduce the writer.for_patient routing hash on patient identifiers only.
    msg = f"rich_records_request:writer:{identity['seed']}:{int(pid)}"
    z = int.from_bytes(hashlib.sha256(msg.encode()).digest()[:4], "little") & 0x7FFFFFFF
    return "gemma" if z / (1 << 31) < identity["gemma_share"] else "nemotron"


def remove_summary(notes):
    changed = []
    for n in notes:
        z = re.sub(r"(?im)^[ \t]*documented findings:[^\n\r]*", "", n["text"])
        if z.strip():
            changed.append({"day_from_index": n["day_from_index"], "text": z})
    if not changed:
        raise ValueError("no text remains")
    return changed


def variants(notes, seed):
    rng = np.random.default_rng([470392, seed])
    reduced = remove_summary(notes)
    ix = rng.permutation(len(reduced))
    yield "original", notes
    yield "cleaned", reduced
    yield "quarter", [reduced[i] for i in np.sort(ix[: max(1, round(len(ix) / 4))])]
    yield "one_random", [reduced[ix[0]]]
    yield "one_long", [max(reduced, key=lambda x: len(x["text"]))]


def project(ctx, qry, ref, width=24):
    keys, x, s, r = local_terms(ctx, ref)
    basis = PhraseBasis.learn(keys, x, s, r, width=width, method="contrast")
    a = basis.project(x, keys)
    b = basis.project(presence(basis.keys, [r[0] for r in qry]))
    return np.vstack([a, b])


def read_views(root, corpus, i, styles=variants):
    _, _, _, groups = cohorts(root)
    ids = json.loads((root / "train" / "patient_ids.json").read_text())
    key = DEVELOP[i]
    rows = selection(groups[key], i)
    scan = Reader()
    out = {}
    for j, notes in read_records(corpus, key, ids, rows):
        for label, d in styles(notes, j):
            out.setdefault(label, {})[j] = scan(d)
    patients = [int(ids[j].split(":")[1]) for j in rows]
    return rows, patients, {label: [v[j] for j in rows] for label, v in out.items()}


def views(records, ref, pop, n=4096):
    c = np.arange(n)
    q = np.arange(n, len(pop))
    a = records["original"]
    for label, items in records.items():
        yield label, c, q, project(items[:n], items[n:], ref)
    for label in ["quarter", "one_random"]:
        yield "query_" + label, c, q, project(a[:n], records[label][n:], ref)
    for left, right in [("gemma", "nemotron"), ("nemotron", "gemma")]:
        c = np.flatnonzero(pop == left)
        q = np.flatnonzero(pop == right)
        yield left + "_to_" + right, c, q, project([a[j] for j in c], [a[j] for j in q], ref)


def diagnostic(z, c, q, target):
    y = target[np.r_[c, q]]
    good = np.isfinite(y).all(0) & (y[: len(c)].std(0) > 0.01) & (y[len(c) :].std(0) > 0.01)
    if z.shape[1] == 0:
        return np.zeros((2, int(good.sum())))
    return np.array(observed(z, y[:, good], np.arange(len(c)), np.arange(len(c), len(z))))


def run(a):
    start = time.monotonic()
    ref = Background.load(a.source / "base.npz")
    run = json.loads(a.run.read_text())["writer"]
    target = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    a.out.mkdir(exist_ok=True, parents=True)
    for i in range(a.part, len(DEVELOP), a.parts):
        key = DEVELOP[i]
        dest = a.out / (key + ".json")
        if dest.exists():
            continue
        rows, ids, records = read_views(a.root, a.corpus, i)
        pop = np.array([writer(run, j) for j in ids])
        result = {}
        mats = {}
        for name, c, q, z in views(records, ref, pop):
            stats = diagnostic(z, c, q, target[rows, 70:])
            result[name] = {
                "n": len(c),
                "q": len(q),
                "r2": stats[0].tolist(),
                "coordinate": stats[1].tolist(),
            }
            print(
                key,
                name,
                stats.shape[1],
                np.round(stats.mean(1), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if len(c) == 4096:
                mats[name] = z.astype(np.float32)
        np.savez_compressed(a.out / (key + ".npz"), rows=rows, **mats)
        dest.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--source", type=Path, default=Path("lab/local"))
    p.add_argument("--out", type=Path, default=Path("lab/coverage"))
    p.add_argument("--run", type=Path, default=Path("lab/text/../run.json"))
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    run(a)
