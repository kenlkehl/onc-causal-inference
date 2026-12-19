"""Compute sufficient statistics for cross-study fitting with single-arm outcomes."""

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np

from oci.estimator_lab.experts import NAMES, predict_all
from oci.estimator_lab.study import ENDPOINTS

from .training_data import make_episode


def moments(prediction, study, a, y):
    """Unbiased linear terms of expected squared error, conditional on X.

    The separate sample was assigned by independent fair coins. Only the
    assigned endpoint is observed. Baseline predictions for both arms come
    from the context, never from the randomized outcomes. This control
    variate reduces the variance of the contrast score.
    """
    n = len(y)
    if (
        n != len(study.query)
        or y.shape != (n,)
        or a.shape != (n,)
        or not np.isin(a, [0.0, 1.0]).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected one recorded randomized outcome per patient")
    center = study.y.mean()
    unit = max(1.0e-5, study.y.std()) if study.outcome == "continuous" else study.unit * 0.4
    basis = prediction.design()
    basis[:, 0] -= center
    basis /= unit
    model = prediction.output[:, :, [2, 3, 5, 7]].mean(2)
    err = (y - model[np.arange(n), a.astype(int)]) / unit
    mid = (model.mean(axis=1) - center) / unit + err
    delta = (model[:, 1] - model[:, 0]) / unit + 2 * (2 * a - 1) * err
    gram = []
    rhs = []
    for k, label in [(0, mid), (2, delta)]:
        m = basis[:, k : k + 2].reshape(n, -1)
        mass = m.mean(0)
        gram.append([m.T @ m / n, np.outer(mass, mass)])
        rhs.append([m.T @ label / n, mass * label.mean()])
    return np.array(gram), np.array(rhs)


def simulate(i):
    ex = make_episode(i)
    s = ex.context
    # No query response or treatment in the estimator boundary.
    pred = predict_all(s)
    g, c = moments(pred, s, ex.assigned, ex.response)
    return {
        "features": pred.features,
        "gram": g,
        "rhs": c,
        "index": i,
        "info": [
            ENDPOINTS.index(s.outcome),
            s.n,
            s.x.shape[1],
            s.embedded,
            s.a.mean(),
            ex.assigned.mean(),
            s.y.mean(),
            float(all(pred.support)),
        ],
    }


def fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), Path(__file__).with_name("training_data.py")]
    for name in (
        "__init__",
        "study",
        "basis",
        "candidates",
        "joint",
        "pseudo",
        "sparse",
        "projections",
        "pursuit",
        "orthogonal",
        "experts",
    ):
        files.append(root / "oci" / "estimator_lab" / (name + ".py"))
    return hashlib.sha256(b"".join(x.read_bytes() for x in files)).hexdigest()


def run(out, part, parts, count, batch):
    out.mkdir(exist_ok=True, parents=True)
    sha = fingerprint()
    start = time.monotonic()
    for i in range(part * batch, count, parts * batch):
        path = out / f"block_{i:06}.npz"
        ix = np.arange(i, min(i + batch, count))
        if path.exists():
            with np.load(path) as data:
                if not np.array_equal(data["index"], ix) or str(data["digest"]) != sha:
                    raise ValueError("training configuration changed")
            continue
        rows = []
        for j in ix:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                rows.append(simulate(int(j)))
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("invalid statistics")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data, digest=sha, names=np.array(NAMES))
        tmp.replace(path)
        print(i, len(rows), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=6)
    p.add_argument("--count", type=int, default=12288)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("lab/factual"))
    a = p.parse_args()
    if not 0 <= a.part < a.parts:
        p.error("part out of bounds")
    run(a.out, a.part, a.parts, a.count, a.batch)
