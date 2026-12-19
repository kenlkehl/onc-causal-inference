"""Development comparison of unsupervised axes on unprescribed language."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.lexical_axes import TermBasis
from oci.estimator_lab.phrases import Background

from .clean_panel import N, probes
from .history import DEVELOP
from .remainder_panel import remainder
from .residual_counts import read


def learn(i, a, ref):
    file = a.out / f"{i}.npz"
    if file.exists():
        raise FileExistsError(file)
    x, keys, n, rows, intact = read(a.source / f"{i}.npz")
    if n != N or intact:
        raise ValueError("incorrect language challenge")
    with np.load(a.ablation / (DEVELOP[i] + ".npz")) as f:
        np.testing.assert_array_equal(rows, f["rows"])
        h = f["x"]
    prior = (ref.count[keys] + 1.0) / (ref.size + 2.0)
    values = {}
    start = time.monotonic()
    for policy in a.policies:
        mode, method, width, background, weight = policy.split("_")
        shared = h if int(background) else None
        params = TermBasis.learn(
            x[:n],
            keys,
            prior,
            mode=mode,
            method=method,
            width=int(width),
            background=None if shared is None else shared[:n],
            weight=float(weight),
        )
        if params is None:
            raise ValueError("no terms selected")
        matrix = params.project(x, keys, shared)
        if not np.isfinite(matrix).all():
            raise ValueError("invalid learned coordinates")
        values[policy] = matrix
        print(
            i,
            policy,
            len(params.keys),
            matrix.shape,
            round(time.monotonic() - start, 1),
            flush=True,
        )
    with file.open("xb") as f:
        np.savez(f, **values, rows=rows)


def measurement(i, a):
    raw, columns, d = remainder(i)
    with np.load(a.out / f"{i}.npz") as f:
        with np.load(a.ablation / (DEVELOP[i] + ".npz")) as src:
            np.testing.assert_array_equal(f["rows"], src["rows"])
        d.update({k: f[k] for k in f.files if k != "rows"})
    views = ["remaining", *a.policies, *(f"remaining+{p}" for p in a.policies)]
    # These labels are evaluation-only. No individual prediction leaves.
    return pd.DataFrame(probes(i, raw, columns, d, views))


def run(a):
    if a.evaluate:
        df = pd.concat([measurement(i, a) for i in a.indices], ignore_index=True)
        df.to_csv(a.evaluate, index=False, mode="x")
        print(
            df.query("generic==0")
            .groupby("view")[["r2", "corr"]]
            .mean()
            .sort_values("r2", ascending=False)
            .round(3)
            .to_string()
        )
    else:
        ref = Background.load(a.reference)
        a.out.mkdir(exist_ok=True, parents=True)
        for i in a.indices:
            learn(i, a, ref)


POLICIES = [
    "presence_direct_64_0_1",
    "presence_pivot_64_1_1",
    "count_direct_64_0_1",
    "count_pivot_64_1_1",
    "count_pivot_128_1_1",
    "presence_pca_64_1_1",
    "count_pca_64_1_1",
    "count_pca_128_1_1",
    "count_pca_64_0_1",
    "count_rotated_64_1_1",
]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--out", type=Path, default=Path("lab/residual_options"))
    p.add_argument("--ablation", type=Path, default=Path("lab/remainder"))
    p.add_argument("--source", type=Path, default=Path("lab/residual_counts"))
    p.add_argument("--reference", type=Path, default=Path("lab/local/base.npz"))
    p.add_argument("--evaluate", type=Path)
    p.add_argument("--policies", nargs="+", default=POLICIES)
    run(p.parse_args())
