"""Readout tests for unsupervised statement features on development notes.

The file with the disease findings is loaded only for the held-out linear
probes. No causal outcome is used, and the fitted probe coefficients are
never returned, saved, or supplied to any candidate.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from oci.estimator_lab.meaning import polarity
from oci.estimator_lab.semantic import Neighborhood

from .coverage import diagnostic
from .language_shift import SELECTED


def data(root, key, style):
    base = root / key
    x = load_npz(base / (style + "_design.npz"))
    with np.load(base / (style + ".npz"), allow_pickle=False) as a:
        z = np.load(base / "embeddings.npy")[a["index"]]
        return x, z, int(a["width"]), a["quality"], a["rows"]


def representations(x, z, k, quality, cues, n, methods, width, thresholds):
    for t in thresholds:
        for name in methods:
            tag = f"{name}_{width}_{round(100 * t)}"
            model = Neighborhood.fit(
                x[:n, :k], z[:k], quality[:k], method=name, polarity=cues, threshold=t, width=width
            )
            yield tag, np.vstack([model.transform(x[:n, :k], z[:k]), model.transform(x[n:], z)])


def run(a):
    start = time.monotonic()
    cues = tuple(
        v.astype(np.float32)
        for v in polarity(
            np.load(a.source / ("polarity2.npy" if a.expanded else "polarity.npy")),
            expanded=a.expanded,
        )
    )
    n = 4096
    for key in a.groups[a.part :: a.parts]:
        base = a.out / key
        base.mkdir(parents=True, exist_ok=True)
        for style in a.variants:
            target_file = base / (style + ".json")
            if target_file.exists():
                raise FileExistsError(target_file)
            x, z, k, quality, rows = data(a.source, key, style)
            if x.shape[0] != len(rows) or x[:n, k:].nnz:
                raise ValueError("invalid incidence")
            results = {}
            features = {}
            for tag, values in representations(
                x, z, k, quality, cues, n, a.methods, a.width, a.thresholds
            ):
                if not np.isfinite(values).all():
                    raise ValueError("non-finite features")
                target = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, 70:]
                stats = diagnostic(values, np.arange(n), np.arange(n, len(rows)), target)
                print(
                    key,
                    style,
                    tag,
                    np.round(stats.mean(1), 3),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                results[tag] = {"r2": stats[0].tolist(), "coordinate": stats[1].tolist()}
                features[tag] = values.astype(np.float32)
            np.savez_compressed(base / (style + ".npz"), rows=rows, **features)
            target_file.write_text(json.dumps(results, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--source", type=Path, default=Path("lab/clauses"))
    p.add_argument("--out", type=Path, default=Path("lab/meaning"))
    p.add_argument("--variants", nargs="+", default=["varied", "single", "new_site"])
    p.add_argument("--groups", nargs="+", choices=SELECTED, default=SELECTED)
    p.add_argument("--methods", nargs="+", default=["direction", "topic"])
    p.add_argument("--expanded", action="store_true")
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.22, 0.34, 0.48])
    p.add_argument("--width", type=int, default=48)
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    run(a)
