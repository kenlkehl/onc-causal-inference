"""Evaluate follow-up calibration on the fixed external and internal populations."""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oci.estimator_lab import censor
from oci.representation_lab import followup, product_spaces, space_fit

from . import metrics, transport_records, update_transfer
from . import space_transfer as space
from . import transport_eval as base
from . import transport_trial as trial
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, put
from .reader_panel import atomic
from .transport_replay import HISTORICAL

SPACE = "75df36ea692f0b88f8c1fb6e99df2e64b60640d640a6507a6de080c7f9f354ab"
PARTS = tuple(product(followup.MODES, space.NAMES))
METHODS = tuple(k + "_" + v for k, v in PARTS)


def protocol(a, cohorts):
    original, source = space.spec(a, cohorts)
    if checksum(original) != SPACE:
        raise ValueError("input panel changed")
    files = [Path(__file__), Path(followup.__file__), Path(censor.__file__)]
    return {
        "parent": SPACE,
        "views": list(space.SOURCES),
        "methods": list(METHODS),
        "responses": list(followup.MODES),
        "digest": {p.name: digest(p) for p in files},
    }, source


def fit_once(study, signal, device):
    groups = product_spaces.library(study, signal, device=device, keep=12)
    out = {}
    for name in space.NAMES:
        if groups:
            value = space_fit.regress(groups, study.a, signal, wide=name == "curved")
        else:
            level = [signal[study.a == i].mean() for i in (0, 1)]
            value = np.tile(level, (len(study.query), 1))
        out[name] = study.unit * value.clip(0.0, 1.0)
    return out


def forecast(study, device, *, solver=fit_once):
    # Identical random query order for every approach, matching the original.
    size = len(study.query)
    perm = np.random.default_rng([201015, study.n, size]).permutation(size)
    inv = np.argsort(perm)
    mixed = replace(study, query=study.query[perm])
    response, shrink = followup.signals(mixed)
    outputs = {}
    info = {}
    for label, model in response.items():
        y = model.signal
        if np.shape(y) != (study.n,) or not np.isfinite(y).all():
            raise ValueError("invalid pseudo-outcome")
        fitted = solver(mixed, y, device)
        for family, pred in fitted.items():
            outputs[label + "_" + family] = pred[inv]
        info[label] = {
            "gain_slope": float(shrink.mean())
            if label == "calibrated"
            else float(label != "marginal"),
            "low": model.low_followup,
            "largest_weight": model.max_weight,
            "min_signal": float(y.min()),
            "max_signal": float(y.max()),
            "out_of_range": float(np.mean((y < 0) | (y > 1))),
            "extreme": float(np.max(np.abs(y - 0.5))),
        }
    if set(outputs) != set(METHODS) or any(
        p.shape != (size, 2) or not np.isfinite(p).all() for p in outputs.values()
    ):
        raise ValueError("incomplete estimates")
    return outputs, info


def freeze(path, key, lock, pred, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = path.with_suffix(".npz")
    with archive.open("wb") as f:
        np.savez(f, **pred)
    record = {"id": lock, "key": list(key), "sha": digest(archive), "info": info}
    atomic(path, {"record": record, "check": checksum(record)})


def verify(path, key, lock, original):
    payload = json.loads(path.read_text())
    record = payload["record"]
    binary = path.with_suffix(".npz")
    if (
        checksum(record) != payload["check"]
        or record["id"] != lock
        or record["key"] != list(key)
        or digest(binary) != record["sha"]
        or set(record["info"]) != set(followup.MODES)
    ):
        raise ValueError("changed case or estimator")
    with np.load(binary, allow_pickle=False) as src:
        if set(src.files) != set(METHODS):
            raise ValueError("incomplete fits")
        values = {k: src[k] for k in METHODS}
    for family in space.NAMES:
        np.testing.assert_allclose(
            values["original_" + family], original[family], rtol=1e-6, atol=1.0e-7
        )
    return values, record["info"]


def process(a, s, i, r, raw, views):
    archived = base.validated(
        json.loads((a.home / f"block_{i}_{r}.json").read_text()), HISTORICAL, i, r
    )
    seed = i + 6 * r
    start = time.perf_counter()
    j = 0
    cases = []
    for case in archived["cases"]:
        law, policy = case["design"]["law"], case["sample"]["assignment"]
        if case["sample"]["ot"] != "rmst":
            continue
        source = trial.make(raw, s.n, seed, law)
        obs = trial.observe(source, s.n, seed, "rmst", policy == "selected")
        if checksum(case["design"]) != checksum(source.labels) or checksum(
            case["sample"]
        ) != checksum(obs.labels):
            raise ValueError("changed clinical case")
        for view in space.SOURCES:
            key = (i, r, view, law, policy, "rmst")
            path = update_transfer.target(a, key)
            study = base.factual(views[view], s.n, obs, "rmst")
            if not a.report and not path.exists():
                freeze(path, key, a.frozen, *forecast(study, a.device))
            old = update_transfer.target(SimpleNamespace(out=a.groups), key)
            predictions, meta = verify(path, key, a.frozen, space.read(old, key, SPACE))
            j += 1
            if not a.report:
                print(i, r, j, round(time.perf_counter() - start, 2), flush=True)
                continue
            for where, sl in zip(
                base.SPLITS,
                (slice(None, s.internal), slice(s.internal, None)),
                strict=True,
            ):
                ex = Example(
                    replace(study, query=study.query[sl]), obs.target[sl], obs.unit, {}
                )
                tags = {
                    "index_family": i,
                    "family": s.family,
                    "rep": r,
                    "view": view,
                    "law": law,
                    "variation": "flat" if law in trial.LAWS[:2] else "variable",
                    "origin": where,
                    "assignment": policy,
                    "ot": "rmst",
                    "horizon": obs.unit,
                    "censor": obs.labels["censor"],
                }
                for mode, family in PARTS:
                    score = metrics.score(predictions[mode + "_" + family][sl], ex)
                    cases.append(
                        {
                            **tags,
                            "regression": family,
                            "method": mode,
                            **score,
                            **meta[mode],
                        }
                    )
                (original,) = [
                    z
                    for z in case["values"]
                    if z["method"] == view and z["origin"] == where
                ]
                cases.extend(
                    {**tags, **original, "method": "hybrid", "regression": family}
                    for family in space.NAMES
                )
    return cases


def report(a, records):
    import pandas as pd

    x = pd.DataFrame(records)
    keys = [
        "index_family",
        "rep",
        "view",
        "law",
        "assignment",
        "origin",
        "method",
        "regression",
    ]
    expected = set(
        product(
            range(6),
            range(2),
            space.SOURCES,
            trial.LAWS,
            space.ASGN,
            base.SPLITS,
            followup.MODES + ("hybrid",),
            space.NAMES,
        )
    )
    if (
        len(x) != len(expected)
        or set(x[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("wrong number or identities of studies")
    a.report.mkdir(parents=True, exist_ok=True)
    x.to_csv(a.report / "cases.csv.gz", index=False)
    primary = ["view", "origin", "regression", "method"]
    for label, extra in [
        ("overall", []),
        ("censor", ["censor"]),
        ("law", ["law"]),
        ("variation", ["variation"]),
        ("policy", ["assignment"]),
        ("family", ["family"]),
    ]:
        metrics.summary(x, primary + extra).to_csv(
            a.report / (label + ".csv"), index=False
        )
    omit = [
        metrics.summary(x[x.index_family != i], primary).assign(omit=i)
        for i in range(6)
    ]
    pd.concat(omit).to_csv(a.report / "omit.csv", index=False)
    single = x[
        (x.regression == "curved") & (x.origin == "external") & (x.method != "hybrid")
    ]
    single.groupby(["view", "censor", "method"]).agg(
        cases=("low", "size"),
        mean_shrink=("gain_slope", "mean"),
        mean_unstable=("low", "mean"),
        largest=("largest_weight", "max"),
        median_maximum=("largest_weight", "median"),
        peak=("extreme", "max"),
        mean_outside=("out_of_range", "mean"),
    ).to_csv(a.report / "support.csv")


def run(a):
    people = transport_records.populations(a.root)
    spec, old = protocol(a, people)
    path = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("save comparison first")
        a.out.mkdir(exist_ok=True, parents=True)
        put(path, spec)
        print(checksum(spec), flush=True)
        return
    if checksum(spec) != a.frozen or json.loads(path.read_text()) != spec:
        raise ValueError("different inputs")
    if bool(a.indices) == bool(a.report):
        raise ValueError("fit part or report all")
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    names = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not a.report:
        torch.cuda.set_per_process_memory_fraction(0.17)
    records = []
    for i in a.indices or range(6):
        s = people[i]
        inputs, meta = base.read(a, i, s, old["representation"])
        if checksum(meta) != old["features"][i]:
            raise ValueError("reader changed")
        raw = table[s.rows, :70]
        views = base.views(raw, names, inputs, i)
        for r in range(2):
            records.extend(process(a, s, i, r, raw, views))
    if a.report:
        report(a, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--groups", type=Path, default=Path("lab/reader_work/groups"))
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--report", type=Path)
    p.set_defaults(device="cuda")
    run(p.parse_args())
