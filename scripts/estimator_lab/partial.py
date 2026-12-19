"""Development challenge for applying a fixed dictionary to partial records."""

import argparse
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.opposition import Opposition
from oci.estimator_lab.phrases import presence

from .coverage import diagnostic, read_views, variants
from .history import DEVELOP


def shorten(notes, j):
    for name, d in variants(notes, j):
        if name in {"quarter", "one_random", "one_long"}:
            yield name, d


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for i in range(a.part, len(DEVELOP), a.parts):
        key = DEVELOP[i]
        output = a.out / (key + ".npz")
        if output.exists():
            continue
        with np.load(a.source / (key + ".npz"), allow_pickle=False) as data:
            keys = data["keys"]
            x = data["context"].astype(np.float32)
            fitted = Opposition.learn(keys, x, data["quality"], data["multiple"])
            n = len(x)
            calc = fitted.project(x, keys)
            orig = data["query"].astype(np.float32)
            rows = data["rows"].copy()
        order, _, panels = read_views(a.root, a.corpus, i, shorten)
        if not np.array_equal(order, rows):
            raise ValueError("bad alignment")
        target = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, 70:]
        stash = dict(
            original=orig,
            **{k: presence(keys, [r[0] for r in group]) for k, group in panels.items()},
        )
        for name, table in stash.items():
            z = np.vstack([calc, fitted.project(table[-len(orig) :], keys)])
            b = diagnostic(z, np.arange(n), np.arange(n, len(z)), target)
            print(
                key,
                name,
                int(fitted.paired.sum()),
                np.round(b.mean(1), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        np.savez_compressed(
            output, rows=rows, keys=keys, **{k: v.astype(bool) for k, v in stash.items()}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--source", type=Path, default=Path("lab/local"))
    p.add_argument("--out", type=Path, default=Path("lab/partial"))
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    run(a)
