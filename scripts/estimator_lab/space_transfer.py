"""Evaluate grouped responses after fitting on factual context patients only."""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import product_spaces, space_fit

from . import metrics, transport_records, update_transfer
from . import transport_eval as base
from . import transport_trial as trial
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, put
from .reader_panel import atomic
from .transport_replay import HISTORICAL

NAMES = ("narrow", "curved")
SOURCES = update_transfer.READERS
ASGN = update_transfer.POLICIES
BASE_LOCK = "2cef68b703416e6a832e0f14f9e4ab4a80d5843e730a21a316648f81516f3d68"


def spec(a, groups):
    comparison, old = update_transfer.protocol(a, groups)
    if checksum(comparison) != BASE_LOCK:
        raise ValueError("changed original fits")
    files = [Path(__file__), Path(product_spaces.__file__), Path(space_fit.__file__)]
    return {
        "source": BASE_LOCK,
        "modes": list(NAMES),
        "views": list(SOURCES),
        "code": {p.name: digest(p) for p in files},
        "keep": 12,
    }, old


def compute(study, device, *, fit=space_fit.predict):
    order = np.random.default_rng([201015, study.n, len(study.query)]).permutation(
        len(study.query)
    )
    estimates = fit(replace(study, query=study.query[order]), device=device)
    if set(estimates) != set(NAMES) or any(
        v.shape != (len(order), 2) or not np.isfinite(v).all()
        for v in estimates.values()
    ):
        raise ValueError("missing predictions")
    return {key: v[np.argsort(order)] for key, v in estimates.items()}


def paired(original, s, study, view, obs, values, reference=None):
    if set(values) != set(NAMES):
        raise ValueError("missing estimator")
    estimates = values.copy()
    if reference is not None:
        estimates["reference"] = reference
        estimates.update(
            {key + "_half": (p + reference) / 2.0 for key, p in values.items()}
        )
    rows = []
    for location, idx in zip(
        base.SPLITS, (slice(None, s.internal), slice(s.internal, None)), strict=True
    ):
        ex = Example(
            replace(study, query=study.query[idx]), obs.target[idx], obs.unit, {}
        )
        (ref,) = [
            r for r in original if r["method"] == view and r["origin"] == location
        ]
        if reference is None:
            rows.append({**ref, "method": "reference"})
        for name, v in estimates.items():
            score = metrics.score(v[idx], ex)
            if name == "reference":
                np.testing.assert_allclose(
                    list(score.values()),
                    [ref[k] for k in score],
                    atol=2.0e-7,
                    rtol=1e-5,
                )
            if study.outcome == "rmst":
                for k in ("dave", "dmse", "cmse", "tmse", "ccalsq", "tcalsq"):
                    score[k + "_days2"] = score[k] * obs.unit**2
            rows.append({"method": name, "origin": location, **score})
    return rows


def store(path, key, frozen, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    binary = path.with_suffix(".npz")
    with binary.open("wb") as f:
        np.savez(f, **values)
    atomic(path, {"key": list(key), "id": frozen, "output": digest(binary)})


def read(path, key, frozen):
    source = path.with_suffix(".npz")
    info = json.loads(path.read_text())
    if (info["key"], info["id"], info["output"]) != (list(key), frozen, digest(source)):
        raise ValueError("corrupt or different fits")
    with np.load(source, allow_pickle=False) as src:
        if set(src.files) != set(NAMES):
            raise ValueError("wrong output bank")
        return {k: src[k] for k in NAMES}


def run_part(a, s, i, rep, raw, views):
    archive = base.validated(
        json.loads((a.home / f"block_{i}_{rep}.json").read_text()), HISTORICAL, i, rep
    )
    records = []
    seed = 6 * rep + i
    start = time.perf_counter()
    for j, case in enumerate(archive["cases"]):
        law = case["design"]["law"]
        policy, ot = case["sample"]["assignment"], case["sample"]["ot"]
        mech = trial.make(raw, s.n, seed, law)
        obs = trial.observe(mech, s.n, seed, ot, policy == "selected")
        if checksum(case["design"]) != checksum(mech.labels) or checksum(
            case["sample"]
        ) != checksum(obs.labels):
            raise ValueError("simulation changed")
        for view in SOURCES:
            study = base.factual(views[view], s.n, obs, ot)
            key = (i, rep, view, law, policy, ot)
            path = update_transfer.target(a, key)
            if not a.report and not path.exists():
                store(path, key, a.frozen, compute(study, a.device))
            predictions = read(path, key, a.frozen)
            if a.report:
                reference = None
                if a.with_reference:
                    parent = update_transfer.target(
                        SimpleNamespace(out=a.with_reference), key
                    )
                    update_transfer.validate(parent, BASE_LOCK, key)
                    with np.load(parent.with_suffix(".npz"), allow_pickle=False) as fp:
                        reference = fp["reference"]
                scores = paired(
                    case["values"], s, study, view, obs, predictions, reference
                )
                for score in scores:
                    records.append(
                        {
                            "family": s.family,
                            "index_family": i,
                            "rep": rep,
                            "view": view,
                            "n_common": len(mech.labels["common"]),
                            **mech.labels,
                            **obs.labels,
                            **score,
                        }
                    )
        if not a.report:
            print(i, rep, j + 1, round(time.perf_counter() - start, 2), flush=True)
    return records


def report(a, records):
    import pandas as pd

    x = pd.DataFrame(records)
    methods = NAMES + ("reference",)
    if a.with_reference:
        methods += tuple(k + "_half" for k in NAMES)
    keys = [
        "index_family",
        "rep",
        "view",
        "law",
        "assignment",
        "ot",
        "origin",
        "method",
    ]
    expected = set(
        product(
            range(6),
            range(2),
            SOURCES,
            trial.LAWS,
            ASGN,
            ENDPOINTS,
            base.SPLITS,
            methods,
        )
    )
    if set(x[keys].itertuples(index=False, name=None)) != expected or len(x) != len(
        expected
    ):
        raise ValueError("incomplete results")
    a.report.mkdir(parents=True, exist_ok=True)
    x.to_csv(a.report / "cases.csv", index=False)
    primary = ["ot", "view", "origin", "method"]
    for table, extra in [
        ("overall", []),
        ("law", ["law"]),
        ("order", ["order"]),
        ("family", ["family"]),
        ("assignment", ["assignment"]),
        ("confounding", ["assignment", "n_common"]),
    ]:
        metrics.summary(x, primary + extra).to_csv(
            a.report / f"{table}.csv", index=False
        )
    omit = [
        metrics.summary(x[x.index_family != i], primary).assign(omit=i)
        for i in range(6)
    ]
    pd.concat(omit).to_csv(a.report / "omit.csv", index=False)


def run(a):
    groups = transport_records.populations(a.root)
    protocol, old = spec(a, groups)
    path = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report or a.with_reference:
            raise ValueError("freeze first")
        a.out.mkdir(parents=True, exist_ok=True)
        put(path, protocol)
        print(checksum(protocol), flush=True)
        return
    if not a.frozen == checksum(protocol) or protocol != json.loads(path.read_text()):
        raise ValueError("changed estimator")
    if bool(a.report) == bool(a.indices) or (a.with_reference and not a.report):
        raise ValueError("fit specific populations or score all")
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    columns = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not a.report:
        torch.cuda.set_per_process_memory_fraction(0.16)
    records = []
    for i in a.indices or range(6):
        s = groups[i]
        inputs, meta = base.read(a, i, s, old["representation"])
        if checksum(meta) != old["features"][i]:
            raise ValueError("changed reader")
        raw = table[s.rows, :70]
        views = base.views(raw, columns, inputs, i)
        for rep in range(2):
            records.extend(run_part(a, s, i, rep, raw, views))
    if a.report:
        report(a, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--device", choices=("cuda",), default="cuda")
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--with-reference", type=Path)
    p.add_argument("--report", type=Path)
    run(p.parse_args())
