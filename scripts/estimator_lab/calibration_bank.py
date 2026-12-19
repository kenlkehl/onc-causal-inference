"""Context-only teacher predictions for multiple source-side chart redactions."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from oci.estimator_lab import network

from . import (
    clean_panel,
    extra_panel,
    metrics,
    partial_compare,
    partial_export,
    visibility_eval,
)
from .confirm_models import digest
from .history import DEVELOP
from .partial_export import MODES
from .reader_panel import atomic
from .transport_eval import PROJECTION
from .visibility_eval import REGRESSION


def forecast(study, paired, model, *, predict=extra_panel.predict):
    if (
        set(paired) != set(MODES)
        or len(study.query) < 5
        or any(v.shape != study.query.shape for v in paired.values())
        or not np.array_equal(study.query, paired["full"], equal_nan=True)
    ):
        raise ValueError("expected the training-only pairs, starting with intact")
    q = np.vstack([paired[k] for k in MODES])
    pred = predict(replace(study, query=q), model)
    if pred.shape != (len(q), 2) or not np.isfinite(pred).all():
        raise ValueError("invalid paired calibration forecasts")
    return dict(zip(MODES, np.split(pred, len(MODES)), strict=True))


def cases(a, i):
    name = DEVELOP[i] + ".npz"
    with np.load(a.clean / name, allow_pickle=False) as f:
        rows = f["rows"]
    path = a.destination / name
    matrices, counts = partial_export.read(path, partial_export.version(a, i), rows)
    full = matrices["full"]["identity"]
    raw, cols, _ = clean_panel.inputs(i, folder=a.clean, root=a.root)

    def read(j):
        if j != i:
            raise ValueError("wrong cohort")
        return raw, cols, {"rich": full}

    previous = SimpleNamespace(
        features=a.visible, history=a.bundle, root=a.root, clean=a.clean
    )
    key = {
        "archive": digest(path),
        "reference": visibility_eval.identity(previous, i),
        "code": digest(Path(partial_compare.__file__)),
    }
    return (
        rows,
        matrices,
        counts,
        key,
        clean_panel.studies(i, views=("rich",), reader=read),
    )


def record(a, i, spec, item, matrices, *, model=None):
    kind = item.labels["law"] + "_" + item.labels["ot"]
    path = a.bank / DEVELOP[i] / (kind + ".json")
    binary = path.with_suffix(".npz")
    identity = {
        "archive": spec,
        "example": metrics.fingerprint(item),
        "implementation": digest(Path(__file__)),
    }
    if model is not None and not path.exists():
        base = visibility_eval.training(item.study, REGRESSION)
        paired = {
            k: m["identity"][REGRESSION : clean_panel.N] for k, m in matrices.items()
        }
        forecasts = forecast(base, paired, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = binary.with_suffix(".writing")
        with tmp.open("wb") as f:
            np.savez(f, **forecasts)
        tmp.replace(binary)
        atomic(path, {"inputs": identity, "sha": digest(binary)})
    data = json.loads(path.read_text())
    if identity != data["inputs"] or digest(binary) != data["sha"]:
        raise ValueError("unmatched paired predictions")
    with np.load(binary, allow_pickle=False) as d:
        forecasts = {k: d[k] for k in MODES}
    if any(
        v.shape != (clean_panel.N - REGRESSION, 2) or not np.isfinite(v).all()
        for v in forecasts.values()
    ):
        raise ValueError("wrong paired records")
    return forecasts


def run(a):
    if digest(a.bundle / "regression.npz") != PROJECTION:
        raise ValueError("treatment model changed")
    model = network.load(a.bundle / "regression.npz")
    start = time.monotonic()
    for i in a.indices:
        _, matrices, _, spec, items = cases(a, i)
        for item in items:
            record(a, i, spec, item, matrices, model=model)
            print(
                i,
                item.labels["law"],
                item.labels["ot"],
                round(time.monotonic() - start, 2),
                flush=True,
            )


def paths(p):
    partial_export.paths(p)
    p.add_argument("bank", type=Path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    paths(p)
    p.add_argument("--indices", type=int, nargs="+", default=range(6), choices=range(6))
    run(p.parse_args())
