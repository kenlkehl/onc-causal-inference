"""Estimate a reusable basis from notes paired with observed pre-index events.

Use only auxiliary diseases and unlabelled, recurring event channels. Once
fitted no events, event vocabulary or aligned patients are needed at use.
"""

import argparse
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import Orientation

from .cross_stream import event_targets
from .history import cohorts


def run(root, out, events, models, metrics):
    _, pop, keep, _ = cohorts(root)
    rows = np.flatnonzero(keep)
    group = pop[keep]
    vals, _ = event_targets(events, rows)
    tasks = np.nan_to_num(vals.astype(np.float32))
    if not tasks.shape[1]:
        raise ValueError("need some observed event fields")
    for model in models:
        x = np.load(out / (model + ".npy"), allow_pickle=False)
        if len(x) != len(keep):
            raise ValueError("encoder row count changed")
        for metric in metrics:
            direction = Orientation.learn(x[rows], tasks, group, metric=metric)
            name = model + "_events_" + metric
            direction.save(out / (name + ".npz"))
            np.save(out / (name + ".npy"), direction.apply(x).astype(np.float32))
            print(name, direction.matrix.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--out", type=Path, default=Path("lab/history"))
    p.add_argument("--events", type=Path, default=Path("lab/events/auxiliary.npy"))
    p.add_argument("--metrics", nargs="+", default=["fourth", "logcosh"])
    a = p.parse_args()
    run(a.root, a.out, a.events, a.models, a.metrics)
