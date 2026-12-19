"""Masked predictors and paired external and internal comparisons on fresh people.

Freeze all feature matrices and the treatment model before simulating cases.
One fit produces all query predictions. Only the scorer sees the two target
means, and only the scorer knows which queries came from the external cohort.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS, Study

from . import (
    extra_panel,
    metrics,
    transport_features,
    transport_records,
    transport_trial,
)
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, means, predict, put
from .notes_panel import BASIC

REPEATS = 2
CONDITIONS = ("routine", "compact", "large", "numeric", "both", "all_inputs", "structured")
METHODS = (*CONDITIONS, "means")
SPLITS = ("internal", "external")
TASKS = len(ENDPOINTS) * len(transport_trial.LAWS) * 2
PROJECTION = "7ebceb89c071a2d8c696c8f1a874d084c7f185c784337a6bb74052e3e62c9137"


def projection(models):
    files = [models / transport_features.NAMES[k] / "regression.npz" for k in ("large", "compact")]
    if any(digest(f) != PROJECTION for f in files):
        raise ValueError("regression weights differ")
    return files[0]


def read(a, i, split, identity):
    path = a.home / "inputs" / f"{i}.npz"
    return transport_features.verify(
        path, split, digest(a.home / "data" / str(i) / "source.json"), identity
    )


def protocol(a, groups):
    root = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__),
        Path(metrics.__file__),
        Path(__file__).with_name("transport_report.py"),
        Path(extra_panel.__file__),
        Path(transport_trial.__file__),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    data = a.root / "train" / "documented.fp64.npy"
    export = transport_features.identity()
    features = [read(a, i, s, export)[1] for i, s in enumerate(groups)]
    return {
        "format": "transport-v1",
        "cohorts": [s.profile() for s in groups],
        "features": [checksum(f) for f in features],
        "representation": export,
        "weights": digest(projection(a.models)),
        "source": {"patient_table": digest(data), "schema": digest(a.root / "manifest.json")},
        "analysis": {str(p.resolve().relative_to(root)): digest(p) for p in files},
        "fields": list(BASIC),
        "conditions": list(METHODS),
        "trials": list(transport_trial.LAWS),
        "replicates": REPEATS,
        "targets": list(ENDPOINTS),
        "queries": list(SPLITS),
    }


def views(raw, columns, features, i):
    if len(columns) != 70 or len(columns) != raw.shape[1] or len(set(columns)) != len(columns):
        raise ValueError("expected the 70 common measurements")
    table = raw[:, [columns.index(k) for k in BASIC]]
    compact, large, numeric = (features[k] for k in ("compact", "large", "numeric"))
    return {
        "routine": table,
        "compact": compact,
        "large": large,
        "numeric": numeric,
        "both": np.column_stack((large, numeric)),
        "all_inputs": np.column_stack((table, large, numeric)),
        "structured": raw[:, np.random.default_rng([997267, i]).permutation(len(columns))],
    }


def factual(x, n, obs, ot):
    return Study(x[:n], obs.a, obs.y, x[n:], ot, obs.event, obs.horizon)


def evaluate(obs, ot, inputs, n, internal, model, *, estimator=predict):
    if not 0 < internal < len(obs.target) or set(inputs) != set(CONDITIONS):
        raise ValueError("unexpected trial")
    # All methods see the identical shuffle. Query position cannot identify the cohort.
    rng = np.random.default_rng([201015, n, len(obs.target)])
    order = rng.permutation(len(obs.target))
    undo = np.argsort(order)
    predictions = {}
    for k in CONDITIONS:
        s = factual(inputs[k], n, obs, ot)
        if len(s.query) != len(order):
            raise ValueError("mismatched patients")
        unordered = replace(s, query=s.query[order])
        predictions[k] = estimator(unordered, model)[undo]
        if k == "routine":
            predictions["means"] = means(unordered)[undo]
            reference = s
    result = []
    for source, idx in zip(SPLITS, (slice(None, internal), slice(internal, None)), strict=True):
        example = Example(
            replace(reference, query=reference.query[idx]), obs.target[idx], obs.unit, {}
        )
        for method in METHODS:
            stats = metrics.score(predictions[method][idx], example)
            if ot == "rmst":
                stats.update(
                    {
                        f"{k}_days2": stats[k] * obs.unit**2
                        for k in ("dave", "dmse", "cmse", "tmse", "ccalsq", "tcalsq")
                    }
                )
            result.append({"origin": source, "method": method, **stats})
    return result


def validated(data, frozen, index, rep):
    if data["protocol"] != frozen or data["index"] != index or data["replicate"] != rep:
        raise ValueError("different run")
    expected = {
        (law, ot, a)
        for law in transport_trial.LAWS
        for ot in ENDPOINTS
        for a in ("selected", "randomized")
    }
    scores = data["cases"]
    seen = set()
    for case in scores:
        seen.add((case["design"]["law"], case["sample"]["ot"], case["sample"]["assignment"]))
        vals = case["values"]
        if len(vals) != len(METHODS) * 2 or {(r["origin"], r["method"]) for r in vals} != {
            (s, m) for s in SPLITS for m in METHODS
        }:
            raise ValueError("incomplete methods")
    if seen != expected or len(scores) != len(expected):
        raise ValueError("incomplete study block")
    return data


def run(a):
    groups = transport_records.populations(a.root)
    params = protocol(a, groups)
    lock = a.home / "protocol.json"
    if a.frozen is None:
        if a.indices or a.report:
            raise ValueError("freeze first without requesting predictions")
        put(lock, params)
        print(checksum(params), flush=True)
        return
    if checksum(params) != a.frozen or json.loads(lock.read_text()) != params:
        raise ValueError("experiment differs from frozen protocol")
    if a.report:
        from .transport_report import summarize

        if a.indices:
            raise ValueError("reports require all completed blocks")
        return summarize(a, groups)
    if not a.indices:
        raise ValueError("supply group indices")
    weights = network.load(projection(a.models))
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    names = json.loads((a.root / "manifest.json").read_text())["documented_columns"][:70]
    start = time.monotonic()
    for i in a.indices:
        split = groups[i]
        features, info = read(a, i, split, params["representation"])
        if checksum(info) != params["features"][i]:
            raise ValueError("changed inputs")
        raw = matrix[split.rows, :70]
        inputs = views(raw, names, features, i)
        for rep in a.repeats:
            dest = a.home / f"block_{i}_{rep}.json"
            if dest.exists():
                validated(json.loads(dest.read_text()), a.frozen, i, rep)
                continue
            data = {"protocol": a.frozen, "index": i, "replicate": rep, "cases": []}
            seed = rep * len(groups) + i
            for law in transport_trial.LAWS:
                design = transport_trial.make(raw, split.n, seed, law)
                for selected in (False, True):
                    for ot in ENDPOINTS:
                        obs = transport_trial.observe(design, split.n, seed, ot, selected)
                        result = evaluate(obs, ot, inputs, split.n, split.internal, weights)
                        data["cases"].append(
                            {"design": design.labels, "sample": obs.labels, "values": result}
                        )
                print(i, rep, len(data["cases"]), round(time.monotonic() - start, 1), flush=True)
            tmp = dest.with_suffix(".partial")
            put(tmp, validated(data, a.frozen, i, rep))
            tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument(
        "--repeats", nargs="+", type=int, choices=range(REPEATS), default=list(range(REPEATS))
    )
    p.add_argument("--report", type=Path)
    run(p.parse_args())
