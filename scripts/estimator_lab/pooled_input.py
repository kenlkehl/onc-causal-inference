"""One learned representation across disjoint families of development charts.

Learn a single vocabulary on 4,096 randomly selected histories. Freeze it
for all remaining patients so the two sample sizes add observations
without changing any patient's features. Never open the outcome table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.inference import load
from oci.note_learning.records import Histories

from .confirm_models import digest
from .raw_histories import split

SMALL = 4096
LARGE = 20480
Q = 3072


def combine(groups):
    ptr = np.cumsum(np.concatenate([np.diff(t.ptr) for t in groups]))
    patient = np.cumsum(np.concatenate([np.diff(t.patient) for t in groups]))
    histories = Histories(
        np.concatenate([t.tokens for t in groups]),
        np.r_[0, ptr],
        np.concatenate([t.dates for t in groups]),
        np.r_[0, patient],
    )
    histories.validate()
    return histories


def partition(spec):
    ctx = []
    query = []
    for key, rows in spec:
        if len(rows) != 4096 + 512:
            raise ValueError("wrong chart selection")
        ctx.extend(rows[:4096])
        query.extend(rows[4096:])
    rng = np.random.default_rng(8100231)
    ids = np.concatenate([rng.permutation(ctx)[:LARGE], rng.permutation(query)])
    if len(ids) != LARGE + Q or len(np.unique(ids)) != len(ids):
        raise ValueError("repeated or missing records")
    return ids


def apply(reader, docs, start):
    state, ctx = reader.fit_context(docs.subset(np.arange(SMALL)))
    print("adapt", state.diagnostics(), round(time.monotonic() - start, 1), flush=True)
    parts = [ctx]
    for i in range(SMALL, docs.n, 1024):
        part = docs.subset(np.arange(i, min(i + 1024, docs.n)))
        parts.append(state.transform(part))
        print(i, round(time.monotonic() - start, 1), flush=True)
    features = np.vstack(parts)
    if not np.isfinite(features).all() or state.local is None:
        raise ValueError("missing data")
    return features, len(reader.basis.singular)


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    start = time.monotonic()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise ValueError("use fresh file")
    path = a.bundle / "model.json"
    tokenizer = digest(a.bundle / "tokenizer.json")
    reader = load(a.bundle, device=a.device).reader
    study = split(a.root, a.group)
    ids = partition(study)
    groups = []
    rows = []
    for key, expected in study:
        sample, orig = Histories.load(a.charts / a.group / key, tokenizer, a.group)
        np.testing.assert_array_equal(np.sort(expected), np.sort(orig))
        groups.append(sample)
        rows.extend(orig)
    positions = {j: t for t, j in enumerate(rows)}
    order = np.array([positions[i] for i in ids])
    np.testing.assert_array_equal(np.asarray(rows)[order], ids)
    docs = combine(groups).subset(order)
    print("input", docs.n, len(docs.tokens), round(time.monotonic() - start, 1), flush=True)
    data, w = apply(reader, docs, start)
    meta = {
        "sha": digest(path),
        "tokenizer": tokenizer,
        "w": w,
        "group": a.group,
        "small": SMALL,
        "large": LARGE,
        "q": Q,
        "script": digest(Path(__file__)),
    }
    tmp = a.out.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, features=data, ids=ids, meta=json.dumps(meta, sort_keys=True))
    tmp.replace(a.out)
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--charts", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--group", choices=["develop", "indirect"], default="develop")
    run(p.parse_args())
