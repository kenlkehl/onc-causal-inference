"""Analyze recovery of pre-index trajectories with a linear or monotone readout.

Standalone diagnostic. The readouts are fitted to every summary simultaneously,
never a selected treatment rule. Only aggregate errors are saved. No readout,
label, score or original series is shared with a study estimator.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import isotonic_regression

from oci.trajectory_learning.observations import Records

from . import history_products as diag
from . import path_study, reader_panel
from .history import DEVELOP

VIEWS = {"notes_curve": "view_temporal", "records_curve": "view_longitudinal"}
for src in ("notes", "records"):
    for clock in ("both", "visit"):
        for suffix in ("", "_wide"):
            name = src + "_" + clock + suffix
            VIEWS[name] = "view_" + name


def ridge(x, y, n):
    """Match the original pooled ridge probe and obtain leave-one-out scores.

    Centering, clipping, scale and the ridge penalty are common unsupervised
    transformations of the context. The deleted case contributes no response.
    """
    if (
        x.ndim != 2
        or y.ndim != 2
        or n != len(y)
        or not 2 <= n < len(x)
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid diagnostic inputs")
    mu = y.mean(0)
    train = x[:n]
    mean = train.mean(0)
    train = train - mean
    l = np.linalg.cholesky(train.T @ train + 0.03 * n * np.eye(x.shape[1]))
    r = solve_triangular(l, train.T, lower=True)
    beta = solve_triangular(l.T, r @ (y - mu), lower=False)
    fit = mu + train @ beta
    h = 1 / n + np.sum(r * r, axis=0)
    if h.max() >= 1 - 1.0e-8:
        raise ValueError("unstable leave-one-out diagnostic")
    omitted = y + (fit - y) / (1 - h[:, None])
    return mu + (x[n:] - mean) @ beta, omitted


def recover(train, y, query, bins=48):
    """Learn a monotone posterior mean from held-out scores, one output at a time."""
    if (
        train.shape != y.shape
        or train.ndim != 2
        or train.shape[1] != query.shape[1]
        or bins < 2
    ):
        raise ValueError("unaligned score and response")
    cuts = np.quantile(train, np.arange(1, bins) / bins, axis=0)
    out = np.empty_like(query, dtype=float)
    for j, s in enumerate(train.T):
        i = np.searchsorted(cuts[:, j], s)
        count = np.bincount(i, minlength=bins)
        keep = count > 0
        axis = np.bincount(i, weights=s, minlength=bins)[keep] / count[keep]
        target = np.bincount(i, weights=y[:, j], minlength=bins)[keep] / count[keep]
        if len(axis) == 1:
            out[:, j] = target[0]
        else:
            mean = isotonic_regression(target, weights=count[keep].astype(float)).x
            out[:, j] = np.interp(query[:, j], axis, mean)
    return out


def readouts(features, targets, n):
    y = np.column_stack([v[:n].reshape(n, -1) for v in targets.values()])
    x = reader_panel.canonical(features, n)
    scale = x[:n].std(0)
    keep = scale > 1.0e-8
    x = ((x[:, keep] - x[:n, keep].mean(0)) / scale[keep]).clip(-6, 6)
    raw, loo = ridge(x, y, n)
    linear = {}
    calibrated = {}
    i = 0
    for key, a in targets.items():
        if len(a) != len(features):
            raise ValueError("unmatched patients")
        k = a.shape[1] * a.shape[2]
        u = slice(i, i + k)
        linear[key] = raw[:, u].reshape(a[n:].shape)
        if key.endswith("_step"):
            scores = recover(loo[:, u], y[:, u], raw[:, u])
            calibrated[key] = scores.reshape(a[n:].shape)
        else:
            calibrated[key] = linear[key]
        i += k
    return {"linear": linear, "monotone": calibrated}


def run(a):
    start = time.monotonic()
    n = reader_panel.N
    pieces = []
    for i, key in enumerate(DEVELOP):
        paths = [
            a.work / "recorded/develop",
            a.work / "pathway/inputs",
            a.root / "inputs",
        ]
        vals, _ = reader_panel.payload(
            i, paths, ["view_large+" + v for v in VIEWS.values()]
        )
        with np.load(paths[0] / (key + ".npz"), allow_pickle=False) as f:
            rows = f["rows"]
        records = Records.load(a.series / (key + ".npz"), rows)
        z = path_study.Paths.collect(records, n).z
        targets = diag.definitions(z, n)
        actual = {k: v[n:] for k, v in targets.items()}
        for label, s in VIEWS.items():
            x = vals["view_large+" + s]
            for kind, forecast in readouts(x, targets, n).items():
                for values in diag.study(actual, forecast):
                    pieces.append(
                        {
                            "cohort": key,
                            "reader": label,
                            "decoder": kind,
                            "channels": z.shape[1],
                            **values,
                        }
                    )
            print(i, label, round(time.monotonic() - start, 2), flush=True)
    df = pd.DataFrame(pieces)
    if df.duplicated(["reader", "cohort", "decoder", "measure"]).any():
        raise ValueError("duplicate comparison")
    ref = pd.read_csv(a.work / "products/site.csv")
    for name, key in (
        ("notes_curve", "note_curves"),
        ("records_curve", "series_curves"),
    ):

        def pick(tab, name):
            return tab[tab.reader == name].set_index(["cohort", "measure"]).sort_index()

        u = pick(ref, key)
        v = pick(df[df.decoder == "linear"], name)
        if not u.index.equals(v.index):
            raise ValueError("comparison changed")
        np.testing.assert_allclose(
            u.select_dtypes("number"),
            v[u.select_dtypes("number").columns],
            rtol=1.0e-6,
            atol=1.0e-7,
        )
    dest = a.root / "recovery"
    dest.mkdir(exist_ok=False, parents=True)
    df.to_csv(dest / "site.csv", index=False)
    df.groupby(["reader", "decoder", "measure"]).mean(numeric_only=True).to_csv(
        dest / "averages.csv"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    run(p.parse_args())
