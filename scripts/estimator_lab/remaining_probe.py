"""Scoring diagnostic only. Predict removed chart findings from residual language.

Privileged measurement labels are used *only* here in the evaluator. No
treatment, outcome, law or role data are used. No probes, selected words
or individual predictions are stored or exported to the causal model.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from oci.estimator_lab.tokens import BINS, tokenize

from .discovery_inputs import selection
from .history import DEVELOP, cohorts
from .residual_notes import phrases, scrub
from .text_inputs import read_records

N = 4096


def terms(a, key, rows, patients):
    feature = json.loads((a.design / key / "cohort.json").read_text())["disease_features"]
    remove = phrases(feature)
    lookup = {}
    totals = np.zeros(4, dtype=int)
    for j, notes in read_records(a.corpus, key, patients, rows):
        residual, counts = scrub(notes, remove)
        totals += counts
        raw = tokenize(residual)[0][0] if residual else np.empty(0, dtype=int)
        lookup[j] = np.unique(raw, return_counts=True)
    with np.load(a.ablation / (key + ".npz")) as data:
        np.testing.assert_array_equal(data["rows"], rows)
        np.testing.assert_array_equal(totals, data["totals"])
    ind, val = zip(*(lookup[j] for j in rows), strict=True)
    ptr = np.cumsum([0] + list(map(len, ind)))
    x = sparse.csr_matrix(
        (np.log1p(np.concatenate(val)).astype(np.float32), np.concatenate(ind), ptr),
        shape=(len(rows), BINS),
    )
    # Require measured occurrence in 8 context patients. The inner train
    # set alone determines eligibility for all internally tested models.
    count = np.bincount(x[: N // 2].indices, minlength=BINS)
    return x[:, count >= 8]


def candidates(x, labels, n):
    y = labels[:n].astype(float)
    m = y.mean(0)
    yield "constant", np.tile(m, (x.shape[0] - n, 1))
    for style in ("present", "count"):
        u = x.copy()
        if style == "present":
            u.data.fill(1.0)
        z = u[:n]
        # Standardized covariance ranking, no access to test labels.
        bar = np.asarray(z.mean(0), float).ravel()
        var = np.maximum(0.0, np.asarray(z.power(2).mean(0), float).ravel() - bar**2)
        sd = np.sqrt(var).clip(0.025)
        importance = (z.T @ (y - m)) / sd[:, None]
        rank = np.argsort(-abs(importance), axis=0, kind="stable")
        for k in (1, 12, 64, 256):
            est = np.zeros((x.shape[0] - n, y.shape[1]))
            for j in range(y.shape[1]):
                ix = rank[:k, j]
                w = (u[:, ix].toarray() - bar[ix]) / sd[ix]
                h = w[:n]
                reg = 0.002 if k == 1 else 0.05 if k == 12 else 0.25 if k == 64 else 0.6
                b = np.linalg.solve(h.T @ h + n * reg * np.eye(len(ix)), h.T @ (y[:, j] - m[j]))
                est[:, j] = m[j] + w[n:] @ b
            yield f"{style}_{k}", est.clip(0.0, 1.0)


def measure(x, y):
    if y.shape[0] != N:
        raise ValueError("only context labels are allowed")
    first = N // 2
    raw = list(candidates(x[:N], y, first))
    loss = np.stack([np.mean((p - y[first:]) ** 2, axis=0) for _, p in raw])
    use = np.argmin(loss, axis=0)
    out = list(candidates(x, y, N))
    assert [k for k, _ in raw] == [k for k, _ in out]
    q = np.column_stack([out[i][1][:, j] for j, i in enumerate(use)])
    return q, [out[i][0] for i in use]


def run(a):
    start = time.monotonic()
    meta, _, _, groups = cohorts(a.root)
    patients = json.loads((a.root / "train" / "patient_ids.json").read_text())
    a.out.mkdir(exist_ok=True, parents=True)
    for i in a.indices:
        key = DEVELOP[i]
        rows = selection(groups[key], i)
        x = terms(a, key, rows, patients)
        print(key, x.shape, x.nnz, round(time.monotonic() - start, 1), flush=True)
        table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows, 70:]
        valid = np.isfinite(table[:N]).all(0) & (np.nan_to_num(table[:N]).std(0) > 0.01)
        y = table[:, valid]
        pred, choices = measure(x, y[:N])
        labels = np.asarray(meta["documented_columns"][70:])[valid]
        truth = y[N:]
        r = 1.0 - np.mean((pred - truth) ** 2, axis=0) / truth.var(0)
        if not np.isfinite(r).all():
            raise ValueError("unavailable evaluation")
        print(key, len(r), round(r.mean(), 3), round(time.monotonic() - start, 1), flush=True)
        pd.DataFrame({"cohort": key, "name": labels, "diagnostic": r, "fit": choices}).to_csv(
            a.out / (key + ".csv"), index=False, mode="x"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--design", type=Path, default=Path("lab/text"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--ablation", type=Path, default=Path("lab/remainder"))
    p.add_argument("--corpus", type=Path, default=Path("lab/text"))
    p.add_argument("--out", type=Path, default=Path("lab/diagnostic_remainder"))
    run(p.parse_args())
