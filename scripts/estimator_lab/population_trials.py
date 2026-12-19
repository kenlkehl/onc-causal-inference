"""Generate randomized, factual trial batches within auxiliary populations.

Every population gets a new set of independently generated studies. The
same column index can describe different interventions and outcomes in
two populations. A column must only be interpreted within a population.
"""

import argparse
from pathlib import Path

import numpy as np

from .chart_trials import create, design
from .raw_histories import split


def build(table, groups, *, tasks, seed):
    patients = np.sort(np.concatenate(groups))
    if (
        len(patients) != len(np.unique(patients))
        or patients.min() < 0
        or patients.max() >= len(table)
    ):
        raise ValueError("expected disjoint auxiliary patients")
    a = np.empty((len(patients), tasks), np.uint8)
    y = np.empty((len(patients), tasks), np.float32)
    for j, rows in enumerate(groups):
        target = np.searchsorted(patients, rows)
        sub = int(np.random.SeedSequence([seed, j]).generate_state(1)[0])
        a[target], y[target] = create(table[rows], tasks=tasks, seed=sub)
        print("completed", j, len(target), tasks, flush=True)
    return {
        "identity": design(patients),
        "treatment": a,
        "response": y,
        "populations": np.asarray([design(rows) for rows in groups]),
    }


def run(a):
    groups = [rows for _, rows in split(a.root, "auxiliary")]
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    facts = build(table, groups, tasks=a.tasks, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        np.savez(f, **facts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--tasks", type=int, default=1024)
    p.add_argument("--seed", type=int, default=859451)
    run(p.parse_args())
