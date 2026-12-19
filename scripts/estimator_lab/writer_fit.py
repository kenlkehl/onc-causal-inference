"""Fit matched neural language readers with writer-specific supervision."""

import argparse
from pathlib import Path

import numpy as np

from . import parallel_fit
from . import writer_populations as distribution
from .raw_histories import split


def inspect(a):
    writers = distribution.origin(a.root, a.corpus)
    for a.writer in distribution.SOURCES:
        _groups, _used, _all_ids, rows, _site, r, tr, va = distribution.spec(a)
        print(
            a.writer,
            len(rows),
            len(r),
            len(tr),
            len(va),
            np.unique(writers[rows], return_counts=True),
        )
    for key, rows in split(a.root, "develop"):
        print(
            key,
            [
                (
                    w,
                    int((writers[rows[:4096]] == w).sum()),
                    int((writers[rows[4096:]] == w).sum()),
                )
                for w in distribution.WRITERS
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("writer", choices=[*distribution.SOURCES, "counts"])
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--partition", type=int, default=571903)
    p.add_argument("--epochs", type=int, default=21)
    p.add_argument("--seed", type=int, default=3413703)
    p.set_defaults(
        initial=None,
        lr=0.00145,
        boost=2.0,
        tiles=6144,
        batch=32,
        count=96,
        width=128,
        dim=48,
        dropout=0.12,
        length=128,
        log=300,
        patience=5,
    )
    a = p.parse_args()
    if a.writer == "counts":
        inspect(a)
    else:
        parallel_fit.run(a, loader=distribution.observations)
