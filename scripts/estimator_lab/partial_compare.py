"""Matched treatment forecasts with and without corrections to the chart reader."""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS

from . import (
    clean_panel,
    extra_panel,
    metrics,
    partial_export,
    visibility,
    visibility_eval,
)
from .confirm_models import digest
from .extra_panel import checksum
from .history import DEVELOP
from .partial_export import METHODS, MODES, name
from .reader_panel import atomic
from .transport_eval import PROJECTION
from .visibility_eval import REGRESSION


def forecast(training, matrices, model, *, predict=extra_panel.predict):
    """No labels, paired records, or missing histories from the query population."""
    keys = list(product(MODES, METHODS))
    if set(matrices) != set(MODES) or any(
        set(z) != set(METHODS) for z in matrices.values()
    ):
        raise ValueError("incomplete comparisons")
    q = len(matrices["full"]["identity"])
    if q < 1 or any(matrices[k][m].shape != (q, training.x.shape[1]) for k, m in keys):
        raise ValueError("unaligned queries")
    # Keep the full-history positive control in its own call. The estimator
    # operates row by row within any block, also for wholly missing charts.
    result = {}
    for modes in (("full",), MODES[1:]):
        pairs = list(product(modes, METHODS))
        query = np.vstack([matrices[k][m] for k, m in pairs])
        estimates = predict(replace(training, query=query), model)
        if estimates.shape != (len(query), 2) or not np.isfinite(estimates).all():
            raise ValueError("missing predictions")
        for (k, m), z in zip(pairs, np.split(estimates, len(pairs)), strict=True):
            result[name(k, m)] = z
    return result


def archive(a, i, key, spec, item, matrices, model):
    relative = Path(DEVELOP[i]) / (key[1] + "_" + key[2] + ".json")
    path = a.scores / relative
    binary = path.with_suffix(".npz")
    observed = metrics.fingerprint(item)
    if not path.exists() and not a.report:
        base = visibility_eval.training(item.study, REGRESSION)
        queries = {
            k: {m: x[clean_panel.N :] for m, x in group.items()}
            for k, group in matrices.items()
        }
        results = forecast(base, queries, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = binary.with_suffix(".writing")
        with tmp.open("wb") as f:
            np.savez(f, **results)
        tmp.replace(binary)
        payload = {
            "inputs": spec,
            "example": observed,
            "key": list(key),
            "forecast": digest(binary),
        }
        atomic(path, {"payload": payload, "check": checksum(payload)})
    record = json.loads(path.read_text())
    meta = record["payload"]
    if (
        checksum(meta) != record["check"]
        or meta["inputs"] != spec
        or meta["example"] != observed
        or meta["forecast"] != digest(binary)
        or meta["key"] != list(key)
    ):
        raise ValueError("changed histories or models")
    if not a.report:
        return []
    original = a.baseline / relative
    visibility_eval.scores(
        original, key, spec["reference"], item, None, None, summarize=False
    )
    rows = []
    with (
        np.load(binary, allow_pickle=False) as d,
        np.load(original.with_suffix(".npz"), allow_pickle=False) as previous,
    ):
        for k, m in product(MODES, METHODS):
            x = d[name(k, m)]
            if m == "identity" and k in visibility.MODES:
                before = previous[
                    "lag_complete" if k == "full" else name(k, "observed")
                ]
                np.testing.assert_allclose(
                    x, before, atol=2.0e-6 * item.unit, rtol=2.0e-6
                )
            rows.append(
                {
                    **item.labels,
                    "visibility": k,
                    "method": m,
                    "n": REGRESSION,
                    **metrics.score(x, item),
                }
            )
    return rows


def report(folder, scores):
    import pandas as pd

    data = pd.DataFrame(scores)
    expected = set(product(DEVELOP, visibility_eval.LAWS, ENDPOINTS, MODES, METHODS))
    keys = ["cohort", "law", "ot", "visibility", "method"]
    if (
        len(data) != len(expected)
        or set(data[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("missing comparisons")
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "cases.csv.gz", index=False)
    primary = ["ot", "visibility", "method"]
    for k, other in (("overall", []), ("law", ["law"]), ("cohort", ["cohort"])):
        metrics.summary(data, primary + other).to_csv(
            folder / (k + ".csv"), index=False
        )
    reduced = [
        metrics.summary(data[data.cohort != j], primary).assign(omit=j) for j in DEVELOP
    ]
    pd.concat(reduced).to_csv(folder / "omit.csv", index=False)


def run(a):
    if bool(a.indices) == bool(a.report):
        raise ValueError("fit some populations or summarize all")
    if digest(a.bundle / "regression.npz") != PROJECTION:
        raise ValueError("treatment model changed")
    model = network.load(a.bundle / "regression.npz")
    start = time.perf_counter()
    results = []
    for i in a.indices or range(len(DEVELOP)):
        old = SimpleNamespace(
            features=a.visible, history=a.bundle, root=a.root, clean=a.clean
        )
        path = a.destination / (DEVELOP[i] + ".npz")
        with np.load(a.clean / path.name, allow_pickle=False) as f:
            rows = f["rows"]
        matrices, _ = partial_export.read(path, partial_export.version(a, i), rows)
        spec = {
            "archive": digest(path),
            "reference": visibility_eval.identity(old, i),
            "code": digest(Path(__file__)),
        }
        raw, columns, _ = clean_panel.inputs(i, folder=a.clean, root=a.root)

        def design(j, i=i, raw=raw, columns=columns, full=matrices["full"]["identity"]):
            if i != j:
                raise ValueError("wrong study")
            return raw, columns, {"rich": full}

        for item in clean_panel.studies(i, views=("rich",), reader=design):
            key = (i, item.labels["law"], item.labels["ot"])
            results.extend(archive(a, i, key, spec, item, matrices, model))
            print(*key, round(time.perf_counter() - start, 2), flush=True)
    if a.report:
        report(a.report, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    partial_export.paths(p)
    p.add_argument("scores", type=Path)
    p.add_argument("--baseline", type=Path, default=Path("lab/reader_work/support"))
    p.add_argument("--indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--report", type=Path)
    run(p.parse_args())
