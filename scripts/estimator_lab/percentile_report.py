"""Verify and compare visits, smoothed time trends and the unexpanded inputs."""

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from . import (
    crossover_summary,
    lagged_transfer,
    metrics,
    transport_mixed,
    transport_records,
)
from . import percentile_transfer as run
from .development import Example


def reference(a, previous, tag, i, design, case, shared, spec):
    if design[0] == "windows":
        file, old = lagged_transfer.marker(previous, i, shared, case)
        reference = lagged_transfer.verify(json.loads(file.read_text()), old)
        rows = [r for r in reference if r["method"].endswith(("_base", "_curve"))]
        return rows, {}
    file = transport_mixed.destination(a.source, i, design, spec["ot"], spec["policy"])
    source = json.loads(file.read_text())
    want = {k: v for k, v in spec.items() if k not in ("supported", "control")}
    want["lock"] = tag
    crossover_summary.validate(source, want, file=file)
    if source["supported"] != spec["supported"]:
        raise ValueError("mismatched support")
    if not source["supported"]:
        return [], {}
    rows = []
    base = {}
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as f:
        if set(f.files) != set(crossover_summary.METHODS):
            raise ValueError("missing original forecast")
        for kind, old in zip(run.KINDS, ("text", "combined"), strict=True):
            base[kind] = f[old + "_base"]
            for r in source["rows"]:
                if r["method"] in {
                    old + "_" + name for name in ("base", "curves", "half")
                }:
                    method = (
                        r["method"]
                        .replace("combined", "both")
                        .replace("curves", "curve")
                    )
                    rows.append({**r, "method": method})
    return rows, base


def compare(previous, predictions, base, case, study, internal, check):
    """Keep the exact earlier study means and compare new forecasts at patient level."""
    q = len(study.query)
    if len(case.target) != q or not 0 < internal < q:
        raise ValueError("wrong number of patients")
    lookup = {(r["origin"], r["method"]): r for r in previous}
    if len(lookup) != len(previous):
        raise ValueError("duplicated control")
    current = dict(predictions)
    if base:
        if set(base) != set(run.KINDS):
            raise ValueError("missing base")
        for kind in run.KINDS:
            if base[kind].shape != (q, 2):
                raise ValueError("wrong control arm shape")
            current[kind + "_rankhalf"] = 0.5 * (
                base[kind] + predictions[kind + "_rank"]
            )
            current[kind + "_base"] = base[kind]
    gap = 0.0
    rows = list(previous)
    for origin, ix in (
        ("internal", slice(None, internal)),
        ("external", slice(internal, None)),
    ):
        ex = Example(
            replace(study, query=study.query[ix]), case.target[ix], case.unit, {}
        )
        for name, value in current.items():
            results = metrics.score(value[ix], ex)
            if not np.isfinite(list(results.values())).all():
                raise ValueError("nonfinite comparison")
            key = (origin, name.split("_")[0] + "_curve")
            if key not in lookup or any(
                results[k] != lookup[key][k] for k in ("dvar", "tvar", "cvar")
            ):
                raise ValueError("different target")
            if (origin, name) in lookup:
                diffs = [abs(v - lookup[origin, name][k]) for k, v in results.items()]
                gap = max(gap, *diffs)
                if gap > 1.0e-7:
                    raise ValueError("replay of reference predictions failed")
            else:
                rows.append({"origin": origin, "method": name, **results})
    if check != (set(predictions) >= set(run.CONTROL)):
        raise ValueError("unmatched replay")
    labels = {"base", "curve", "rank"} | ({"half", "rankhalf"} if base else set())
    expected = {
        (origin, kind + "_" + v)
        for origin in lagged_transfer.SAMPLES
        for kind in run.KINDS
        for v in labels
    }
    if (
        len(rows) != len(expected)
        or {(r["origin"], r["method"]) for r in rows} != expected
    ):
        raise ValueError("missing comparison")
    return rows, gap


def report(a):
    sites = transport_records.populations(a.root)
    prior, source, current = run.verified(a, sites)
    coverage = []
    complete = []
    for i, site in enumerate(sites):
        views = run.views(a, prior, source, site, i)
        q = len(site.rows) - site.n
        for design, case, shared, check in run.cases(a, site, i):
            file, spec = run.marker(a, i, design, case, check)
            forecasts = run.read(file, spec, q)
            older, base = reference(
                a, prior, current["earlier"], i, design, case, shared, spec
            )
            if bool(forecasts) != bool(older):
                raise ValueError("different follow-up")
            info = {k: spec[k] for k in ("setting", "law", "repeat", "ot", "policy")}
            info.update(site=site.family, n=site.n)
            rows, gap = [], 0.0
            if forecasts:
                study = run.observed(views[run.NEW[0]], site.n, case)
                rows, gap = compare(
                    older, forecasts, base, case, study, site.internal, check
                )
            coverage.append(
                {
                    **info,
                    "sample": spec["sample"],
                    "supported": bool(forecasts),
                    "control": check,
                    "gap": gap,
                }
            )
            complete.extend({**info, **r} for r in rows)
        print(i, site.family, len(coverage), flush=True)
    samples = pd.DataFrame(coverage)
    results = pd.DataFrame(complete)
    by = ["setting", "ot", "origin", "method"]
    if (
        len(samples) != 1548
        or samples["sample"].duplicated().any()
        or samples.duplicated(
            ["setting", "site", "law", "repeat", "ot", "policy"]
        ).any()
        or results.duplicated(by + ["site", "law", "repeat", "policy"]).any()
        or not (
            samples[samples.control & samples.supported]
            .groupby("site")
            .size()
            .reindex([s.family for s in sites], fill_value=0)
            > 0
        ).all()
    ):
        raise ValueError("incomplete panel")
    out = a.out / "summary"
    out.mkdir(parents=True, exist_ok=True)
    samples.drop(columns="sample").to_csv(out / "coverage.csv", index=False)
    for name, keys in (
        ("overall", []),
        ("law", ["law"]),
        ("policy", ["policy"]),
        ("site", ["site"]),
    ):
        metrics.summary(results, by + keys).to_csv(out / (name + ".csv"), index=False)
    print(
        "eligible",
        samples.supported.sum(),
        "control",
        (samples.control & samples.supported).sum(),
        "gap",
        samples.gap.max(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    run.options(p)
    report(p.parse_args())
