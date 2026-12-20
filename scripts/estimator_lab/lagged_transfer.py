"""Assess pre-index readers across different cohorts and time-response functions."""

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import tensor_arms
from oci.trajectory_learning.observations import Records

from . import (
    device_subgroups,
    extra_panel,
    lagged_inputs,
    lagged_laws,
    metrics,
    reader_eval,
    reader_trials,
    transport_curves,
    transport_eval,
    transport_mixed,
    transport_records,
)
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, means, predict, put

METHODS = (
    "text_base",
    "text_curve",
    "text_modes",
    "both_base",
    "both_curve",
    "both_modes",
)
SAMPLES = ("external", "internal")


def protocol(a, groups):
    baseline = copy.copy(a)
    baseline.out = a.source
    old, basic = transport_mixed.protocol(baseline, groups)
    if old != json.loads((a.source / "forecast_protocol.json").read_text()):
        raise ValueError("primary transport task changed")
    panels = [
        lagged_inputs.checked(a, i, s, old["features"][i])[1]
        for i, s in enumerate(groups)
    ]
    code = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                extra_panel,
                lagged_inputs,
                lagged_laws,
                reader_trials,
                reader_eval,
                metrics,
                transport_eval,
                transport_mixed,
                transport_records,
                device_subgroups,
                tensor_arms,
            )
        ),
    ]
    return {
        "parent": checksum(old),
        "inputs": panels,
        "device": a.device,
        "methods": list(METHODS),
        "analysis": {p.name: digest(p) for p in code},
        "design": [list(q) for q in lagged_laws.DESIGNS],
    }, basic


def features(a, i, s, reference):
    signals, meta = transport_eval.read(a, i, s, reference["representation"])
    if checksum(meta) != reference["features"][i]:
        raise ValueError("record mismatch")
    curves, info = transport_curves.checked(a.source / "features", i, s, a.home)
    modes, _ = lagged_inputs.checked(a, i, s, info)
    text = np.column_stack([signals["large"], curves["pfn"]])
    both = np.column_stack([text, signals["numeric"]])
    reps = {}
    for group, base, key in [("text", text, "text"), ("both", both, "recorded")]:
        if curves[key].shape != modes[key].shape:
            raise ValueError("unequal measurement counts")
        reps[group + "_base"] = base
        reps[group + "_curve"] = np.column_stack([base, curves[key]])
        reps[group + "_modes"] = np.column_stack([base, modes[key]])
    return reps


def forecast(data, study, model, estimator=predict):
    """Blind to labels, the internal/external split and site characteristics."""
    if tuple(data) != METHODS or any(
        x.ndim != 2 or len(x) != study.n + len(study.query) for x in data.values()
    ):
        raise ValueError("misaligned study")
    q = len(study.query)
    order = np.random.default_rng([9113625, study.n, q]).permutation(q)
    undo = np.argsort(order)
    values = {"means": means(study)}
    for method, x in data.items():
        blind = replace(study, x=x[: study.n], query=x[study.n :][order])
        y = estimator(blind, model)
        if y.shape != (q, 2) or not np.isfinite(y).all():
            raise ValueError("invalid arm mean")
        values[method] = y[undo]
    return values


def assess(data, n, internal, ot, obs, model, estimator=predict):
    if not reader_eval.supported(obs):
        return []
    z = data["text_base"]
    study = Study(z[:n], obs.treatment, obs.response, z[n:], ot, obs.event, obs.horizon)
    values = forecast(data, study, model, estimator)
    if not 0 < internal < len(study.query) or len(obs.target) != len(study.query):
        raise ValueError("invalid site partition")
    rows = []
    for origin, h in (
        ("external", slice(internal, None)),
        ("internal", slice(None, internal)),
    ):
        ex = Example(replace(study, query=study.query[h]), obs.target[h], obs.unit, {})
        for k, v in values.items():
            rows.append({"origin": origin, "method": k, **metrics.score(v[h], ex)})
    return rows


def histories(a, i, s):
    return lagged_laws.Histories.collect(
        Records.load(a.home / "data" / str(i) / "numeric.npz", s.rows), s.n
    )


def marker(a, i, shared, case):
    d = case.description
    file = "_".join(str(d[k]) for k in ("law", "repeat", "ot", "policy")) + ".json"
    spec = {
        "site": i,
        "hash": a.frozen,
        "shared": shared,
        "supported": reader_eval.supported(case),
        "sample": reader_eval.study_id(case),
        "details": d,
    }
    return a.out / "forecasts" / str(i) / file, spec


def verify(data, spec):
    if data["meta"] != spec:
        raise ValueError("different mechanism or study records")
    expected = (
        {(q, k) for q in SAMPLES for k in ("means", *METHODS)}
        if spec["supported"]
        else set()
    )
    rows = data["rows"]
    if (
        len(rows) != len(expected)
        or {(v["origin"], v["method"]) for v in rows} != expected
    ):
        raise ValueError("missing or duplicated arms")
    scalars = {
        k + metric
        for k in "ctd"
        for metric in ("mse", "bias", "pvar", "var", "cov", "calsq", "cmse", "ave")
    }
    for v in rows:
        if (
            set(v) != {"origin", "method", *scalars}
            or not np.isfinite([v[k] for k in scalars]).all()
        ):
            raise ValueError("invalid summary")
    return rows


def run(a, groups, reference):
    start = time.monotonic()
    model = network.load(transport_eval.projection(a.models))
    for i in a.indices:
        s = groups[i]
        data = features(a, i, s, reference)
        history = histories(a, i, s)
        for j, (shared, obs) in enumerate(lagged_laws.generate(history, i)):
            if j % a.parts != a.part:
                continue
            target, spec = marker(a, i, shared, obs)
            if target.is_file():
                verify(json.loads(target.read_text()), spec)
                continue
            d = obs.description
            rows = assess(data, s.n, s.internal, d["ot"], obs, model)
            result = {"meta": spec, "rows": rows}
            verify(result, spec)
            reader_eval.write(target, result)
            print(
                i,
                j,
                d["law"],
                d["ot"],
                d["policy"],
                round(time.monotonic() - start, 2),
                flush=True,
            )


def summarize(frame):
    by = ["ot", "origin", "method"]
    if frame.duplicated(by + ["law", "repeat", "policy", "site"]).any():
        raise ValueError("duplicate design")
    for label, extra in [
        ("overall", []),
        ("site", ["site"]),
        ("law", ["law"]),
        ("policy", ["policy"]),
        ("size", ["size"]),
        ("shared", ["shared", "varying"]),
        ("censor", ["censor"]),
        ("variation", ["varying"]),
    ]:
        yield label, metrics.summary(frame, by + extra)
    yield (
        "omit",
        pd.concat(
            [
                metrics.summary(frame[frame.site != site], by).assign(omit=site)
                for site in sorted(frame.site.unique())
            ],
            ignore_index=True,
        ),
    )


def report(a, groups):
    data = []
    support = []
    for i, s in enumerate(groups):
        for shared, case in lagged_laws.generate(histories(a, i, s), i):
            f, spec = marker(a, i, shared, case)
            scores = verify(json.loads(f.read_text()), spec)
            d = case.description
            info = {
                **d,
                "site": s.family,
                "shared": shared,
                "n": s.n,
                "varying": d["law"] in lagged_laws.ALTERNATIVES,
            }
            support.append(
                {**info, "supported": spec["supported"], "sample": spec["sample"]}
            )
            data.extend({**info, **r} for r in scores)
    cov = pd.DataFrame(support)
    if (
        len(cov) != len(groups) * len(lagged_laws.DESIGNS) * 6
        or cov["sample"].duplicated().any()
        or len(data) != cov.supported.sum() * len(SAMPLES) * (len(METHODS) + 1)
    ):
        raise ValueError("repeated or incomplete trials")
    dest = a.out / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    cov.drop(columns="sample").to_csv(dest / "coverage.csv", index=False)
    for name, t in summarize(pd.DataFrame(data)):
        t.to_csv(dest / (name + ".csv"), index=False)


def main(a):
    groups = transport_records.populations(a.root)
    doc, reference = protocol(a, groups)
    marker = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("supply the locked hash")
        if not marker.exists():
            put(marker, doc)
        if json.loads(marker.read_text()) != doc:
            raise ValueError("lock changed")
        print(checksum(doc))
        return
    if json.loads(marker.read_text()) != doc or checksum(doc) != a.frozen:
        raise ValueError("frozen settings changed")
    if bool(a.indices) == a.report or not 0 <= a.part < a.parts:
        raise ValueError("specify site indices or a report")
    if a.report:
        report(a, groups)
    else:
        torch.set_num_threads(1)
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.10)
        with device_subgroups.isolated_solver(a.device):
            run(a, groups, reference)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path("lab/reader_work/transport_paths")
    )
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    main(p.parse_args())
