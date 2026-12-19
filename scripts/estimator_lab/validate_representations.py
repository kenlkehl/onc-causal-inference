"""Linear probes of frozen representations, for diagnosis only.

These fits must never feed predictions back to a causal study or the
encoder. Check whether a development measurement is readable from a frozen
representation on disjoint patients in the same disease.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .history import DEVELOP, cohorts


def probe(x, y, seed=49753):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    c, q = np.split(order, [int(0.7 * len(x))])
    result = np.full((2, y.shape[1]), np.nan)
    present = np.isfinite(y)
    for mask in np.unique(present, axis=1).T:
        idx = np.flatnonzero((present == mask[:, None]).all(0))
        train, test = c[mask[c]], q[mask[q]]
        if min(len(train), len(test)) < 100:
            continue
        idx = idx[(y[train][:, idx].std(0) > 1.0e-6) & (y[test][:, idx].std(0) > 1.0e-6)]
        if idx.size:
            result[:, idx] = observed(x, y[:, idx], train, test)
    return result


def observed(x, y, c, q):
    z = ((x - x[c].mean(0)) / np.maximum(x[c].std(0), 1.0e-6)).clip(-7.0, 7.0)
    target = (y - y[c].mean(0)) / np.maximum(y[c].std(0), 1.0e-6)
    cov = z[c].T @ z[c]
    cov.flat[:: len(cov) + 1] += 0.002 * len(c)
    pred = z[q] @ solve(cov, z[c].T @ target[c], assume_a="pos")
    err = ((pred - target[q]) ** 2).mean(0)
    denom = (target[q] ** 2).mean(0)
    # Best single-coordinate correlation on independent patients.
    j = np.abs(z[c].T @ target[c]).argmax(0)
    single_x = z[q][:, j] - z[q][:, j].mean(0)
    single_y = target[q] - target[q].mean(0)
    single = single_x * single_y
    return 1.0 - err / np.maximum(denom, 1.0e-10), np.abs(single.mean(0)) / np.sqrt(
        np.maximum(1.0e-10, (single_y**2).mean(0) * (single_x**2).mean(0))
    )


def run(root, features, names):
    meta, _, _, groups = cohorts(root)
    cols = meta["documented_columns"][:70]
    raw = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[:, :70]
    result = {}
    for k in names:
        x = np.load(features / (k + ".npy"), mmap_mode="r")
        values = []
        for key in DEVELOP:
            rows = groups[key]
            scores = probe(x[rows].astype(float), raw[rows])
            values.append(scores)
        with np.errstate(invalid="ignore"):
            out = np.ma.median(np.ma.masked_invalid(values), axis=0).filled(np.nan)
        result[k] = {
            col: [float(z) for z in out[:, j]]
            for j, col in enumerate(cols)
            if np.isfinite(out[:, j]).all()
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--features", type=Path, default=Path("lab/history"))
    a = p.parse_args()
    values = run(a.root, a.features, a.models)
    a.out.write_text(json.dumps(values, indent=1, allow_nan=False) + "\n")
    for k, v in values.items():
        print(k, np.round(np.median(list(v.values()), axis=0), 3))
