"""How well can an unnamed disease-specific property be read on new patients?

Diagnostics only. These label-based regressions and their coefficients must
never be inputs to the estimator or text transformation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oci.estimator_lab.phrases import PhraseBasis

from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .validate_representations import observed


def local(source, i, rows, options):
    data = np.load(source / (DEVELOP[i] + ".npz"), allow_pickle=False)
    if not np.array_equal(data["rows"], rows):
        raise ValueError("input order")
    x = data["context"].astype(np.float32)
    q = data["query"].astype(np.float32)
    keys = data["keys"]
    z = np.vstack([x, q])
    out = {}
    for method, k in options:
        basis = PhraseBasis.learn(
            keys, x, data["quality"], data["multiple"], width=k, method=method
        )
        out[method + "_" + str(k)] = basis.project(z, keys)
    return out


def run(root, features, source, encoders, options):
    _, _, _, groups = cohorts(root)
    raw = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")
    for i, key in enumerate(DEVELOP):
        rows = selection(groups[key], i)
        h = local(source, i, rows, options)
        y = raw[rows, 70:].copy()
        for name in encoders:
            x = np.load(features / (name + ".npy"), mmap_mode="r")
            h[name] = x[rows].astype(float)
        c, q = np.arange(4096), np.arange(4096, len(rows))
        keep = np.isfinite(y).all(0) & (y[c].std(0) > 1.0e-6) & (y[q].std(0) > 1.0e-6)
        out = {name: np.asarray(observed(x, y[:, keep], c, q)).tolist() for name, x in h.items()}
        yield key, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("models", nargs="*")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/history"))
    p.add_argument("--source", type=Path, default=Path("lab/local"))
    a = p.parse_args()
    options = [(m, k) for k in (24, 48, 96) for m in ("cluster", "contrast", "terms")]
    scores = {}
    for key, out in run(a.root, a.features, a.source, a.models, options):
        scores[key] = out
        print(key, {m: round(float(np.median(vals[0])), 3) for m, vals in out.items()}, flush=True)
    a.dest.write_text(json.dumps(scores, allow_nan=False) + "\n")
    for k in out:
        stats = np.hstack([s[k] for s in scores.values()])
        print(k, np.round(np.median(stats, axis=1), 3), np.round(np.mean(stats, axis=1), 3))
