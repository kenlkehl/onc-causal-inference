"""Check how much of the factual auxiliary objective can be solved with intercepts.

Use exactly the patient assignments of the sequence experiments. No histories or
hidden patient variables are read. Do not use these intercepts at inference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def split(index, selected):
    rng = np.random.default_rng(19351)
    ref, train, valid = [], [], []
    for i in selected:
        part = rng.permutation(np.flatnonzero(index == i))
        u, v = round(0.05 * len(part)), round(0.15 * len(part))
        if u < 2 or v <= u:
            raise ValueError("too few patients")
        ref.append(part[:u])
        valid.append(part[u:v])
        train.append(part[v:])
    return list(map(np.concatenate, (ref, train, valid)))


def scores(z, group, train, valid):
    pred = np.empty(z[valid].shape)
    if np.intersect1d(train, valid).size:
        raise ValueError("partitions overlap")
    for k in np.unique(group[valid]):
        where = train[group[train] == k]
        if not len(where):
            raise ValueError("no training data in cohort")
        pred[group[valid] == k] = z[where].mean(0)
    return (pred * pred - 2 * z[valid] * pred).mean(axis=(0, 2))


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def calculate(a):
    meta = json.loads((a.root / "manifest.json").read_text())
    index = np.load(a.root / "train" / "cohort_index.int32.npy")
    # Reproduce the auxiliary assignment without opening chart data.
    from .history import cohorts

    _, _, allowed, _ = cohorts(a.root)
    ids = np.flatnonzero(allowed)
    group = index[ids]
    choices = np.unique(group)
    selected = choices[a.indices] if a.indices else choices
    r, t, v = split(group, selected)
    if not set(selected).issubset(range(len(meta["cohorts"]))) or len(set(selected)) != len(
        selected
    ):
        raise ValueError("invalid cohorts")
    with np.load(a.trials) as f:
        if str(f["identity"]) != digest(ids):
            raise ValueError("row mismatch")
        treatment = f["treatment"].astype(np.float32)
        y = f["response"]
    if (
        y.shape != treatment.shape
        or len(y) != len(ids)
        or not np.isin(treatment, [0, 1]).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid observations")
    sd = y[r].std(axis=0, dtype=np.float64)
    if np.any(sd <= 1.0e-8):
        raise ValueError("degenerate outcome")
    y = (y - y[r].mean(axis=0, dtype=np.float64)) / sd
    z = np.stack([y, 2 * (2 * treatment - 1) * y], axis=1)
    for k, w in (("ref", r), ("train", t), ("valid", v)):
        print(k, len(w), digest(ids[w]))
    for name, ident in (("global", np.zeros_like(group)), ("cohort", group)):
        pair = scores(z, ident, t, v)
        print(name, *np.round(pair, 7), round(pair[0] + 0.5 * pair[1], 7))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    calculate(p.parse_args())
