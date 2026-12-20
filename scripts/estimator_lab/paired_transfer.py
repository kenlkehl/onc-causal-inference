"""Transfer of numerical readers with and without historical outcome supervision."""

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network

from . import (
    device_subgroups,
    distribution_comparison,
    distribution_inputs,
    extra_panel,
    lagged_transfer,
    metrics,
    paired_transfer_inputs,
    percentile_report,
    reader_eval,
    transport_curves,
    transport_eval,
    transport_records,
)
from . import (
    percentile_transfer as trials,
)
from .confirm_models import digest
from .development import Example

PAIRS = ("amount", "masked")
DISTRIBUTIONS = ("text_distribution", "both_distribution")


def protocol(a, sites):
    freq = copy.copy(a)
    freq.out = a.distribution
    spec, source, previous = distribution_comparison.protocol(freq, sites)
    if json.loads((freq.out / "protocol.json").read_text()) != spec:
        raise ValueError("different earlier features")
    controls = json.loads((previous.out / "protocol.json").read_text())
    identity = {
        "inputs": [
            paired_transfer_inputs.checked(a, i, s)[1] for i, s in enumerate(sites)
        ],
        "reference": extra_panel.checksum(spec),
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(trials.__file__),
                Path(percentile_report.__file__),
            ]
        },
        "methods": [*PAIRS, *DISTRIBUTIONS],
        "device": a.device,
    }
    return identity, source, previous, freq, controls["parent"]


def combination(original, trajectories, paired, distribution):
    """Keep the background language features and estimated number trajectories fixed."""
    text = original["text_base"]
    if text.shape[1] != 224:
        raise ValueError("unexpected background")
    np.testing.assert_array_equal(text[:, 144:], trajectories["pfn"])
    x = text[:, :144]
    out = {}
    for k, name in zip(PAIRS, paired_transfer_inputs.KEYS, strict=True):
        if (
            paired[name].shape != (len(text), 128)
            or not np.isfinite(paired[name]).all()
        ):
            raise ValueError("invalid predicted summaries")
        out[k] = np.column_stack((x, paired[name], trajectories["text"]))
    for key in trials.KINDS:
        out[key + "_distribution"] = np.column_stack(
            [original[key + "_base"], distribution[key + "_raw"]]
        )
        if not np.array_equal(
            np.isnan(out[key + "_distribution"]), np.isnan(original[key + "_curve"])
        ):
            raise ValueError("different coverage")
    out["text_curve"] = original["text_curve"]
    return out


def inputs(a, source, previous, freq, site, i):
    initial = lagged_transfer.features(previous, i, site, source)
    paths, info = transport_curves.checked(a.source / "features", i, site, a.home)
    paired, _ = paired_transfer_inputs.checked(a, i, site)
    raw, _ = distribution_inputs.checked(freq, i, site, info)
    return combination(initial, paths, paired, raw)


def expected(spec):
    if not spec["supported"]:
        return set()
    return {
        *PAIRS,
        *(DISTRIBUTIONS if spec["setting"] != "windows" else ()),
        *(("text_curve",) if spec["control"] else ()),
    }


def matched(previous, predictions, s, case, internal, check):
    result = []
    gap = 0.0
    indexed = {(z["origin"], z["method"]): z for z in previous}
    if (
        len(indexed) != len(previous)
        or len(s.query) != len(case.target)
        or not 0 < internal < len(s.query)
    ):
        raise ValueError("invalid paired sample")
    for origin, ix in (
        ("internal", slice(None, internal)),
        ("external", slice(internal, None)),
    ):
        ref = Example(replace(s, query=s.query[ix]), case.target[ix], case.unit, {})
        for name in trials.CONTROL:
            result.append(indexed[origin, name])
        for key, p in predictions.items():
            if p.shape != (len(s.query), 2):
                raise ValueError("wrong forecast size")
            stats = metrics.score(p[ix], ref)
            old = indexed[origin, "text_curve"]
            if not np.isfinite(list(stats.values())).all() or any(
                old[k] != stats[k] for k in ("cvar", "tvar", "dvar")
            ):
                raise ValueError("incompatible scores")
            if key == "text_curve":
                gap = max(gap, max(abs(v - old[k]) for k, v in stats.items()))
                if gap > 1e-7:
                    raise ValueError("replay differs")
            else:
                result.append({"method": key, "origin": origin, **stats})
    if check != ("text_curve" in predictions):
        raise ValueError("missing replay")
    return result, gap


def score(a, i, site, prior, tag, design, case, shared, file, spec, q, all_views):
    old, _ = percentile_report.reference(a, prior, tag, i, design, case, shared, spec)
    meta = json.loads(file.read_text())
    payload = file.with_suffix(".npz")
    if (
        meta["spec"] != spec
        or meta["data"] != digest(payload)
        or bool(old) != spec["supported"]
    ):
        raise ValueError("study identity or eligibility changed")
    with np.load(payload, allow_pickle=False) as f:
        preds = dict(f)
    if set(preds) != expected(spec):
        raise ValueError("different comparisons")
    if not preds:
        return [], 0.0
    observed = trials.observed(all_views["text_curve"], site.n, case)
    if len(observed.query) != q:
        raise ValueError("changed query count")
    return matched(old, preds, observed, case, site.internal, spec["control"])


def save(file, values, spec, q):
    if set(values) != expected(spec) or any(
        v.shape != (q, 2) or not np.isfinite(v).all() for v in values.values()
    ):
        raise ValueError("invalid forecasts")
    file.parent.mkdir(exist_ok=True, parents=True)
    temp = file.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez(f, **values)
    path = file.with_suffix(".npz")
    temp.replace(path)
    reader_eval.write(file, {"spec": spec, "data": digest(path)})


def run(a, sites, source, prior, freq, tag):
    model = network.load(transport_eval.projection(a.models)) if not a.report else None
    start = monotonic()
    samples = []
    summaries = []
    for i in range(len(sites)) if a.report else a.indices:
        s = sites[i]
        q = len(s.rows) - s.n
        data = inputs(a, source, prior, freq, s, i)
        for j, (design, case, shared, replay) in enumerate(trials.cases(a, s, i)):
            if j % a.parts != a.part:
                continue
            file, spec = trials.marker(a, i, design, case, replay)
            if a.report:
                rows, gap = score(
                    a, i, s, prior, tag, design, case, shared, file, spec, q, data
                )
                group = {
                    k: spec[k] for k in ("setting", "ot", "policy", "repeat", "law")
                }
                group["site"] = s.family
                samples.append(
                    {
                        **group,
                        "supported": bool(rows),
                        "control": replay,
                        "gap": gap,
                        "sample": spec["sample"],
                    }
                )
                summaries.extend({**group, **r} for r in rows)
                continue
            if file.exists():
                stored = json.loads(file.read_text())
                if (
                    stored["spec"] != spec
                    or digest(file.with_suffix(".npz")) != stored["data"]
                ):
                    raise ValueError("modified results")
                continue
            now = {}
            if spec["supported"]:
                obs = trials.observed(data["text_curve"], s.n, case)
                seed = 9113625 if design[0] == "windows" else 201015
                perm = np.random.default_rng([seed, s.n, q]).permutation(q)
                selected = {k: v for k, v in data.items() if k in expected(spec)}
                now = trials.forecast(obs, selected, perm, model)
            save(file, now, spec, q)
            print(
                i,
                j,
                *design,
                spec["ot"],
                spec["policy"],
                round(monotonic() - start, 1),
                flush=True,
            )
    if a.report:
        by = ["setting", "origin", "ot", "method"]
        rows = pd.DataFrame(summaries)
        check = pd.DataFrame(samples)
        if (
            len(check) != 1548
            or check["sample"].duplicated().any()
            or check.duplicated(
                ["setting", "site", "law", "ot", "policy", "repeat"]
            ).any()
            or rows.duplicated(by + ["site", "policy", "law", "repeat"]).any()
            or check[check.control & check.supported].site.nunique() != len(sites)
        ):
            raise ValueError("invalid complete panel")
        out = a.out / "summary"
        out.mkdir(parents=True, exist_ok=True)
        check.drop(columns="sample").to_csv(out / "coverage.csv", index=False)
        print(
            "eligible",
            check.supported.sum(),
            "replayed",
            (check.control & check.supported).sum(),
            "largest difference",
            check.gap.max(),
            flush=True,
        )
        for table, keys in (
            ("overall", []),
            ("site", ["site"]),
            ("law", ["law"]),
            ("policy", ["policy"]),
        ):
            metrics.summary(rows, by + keys).to_csv(out / (table + ".csv"), index=False)


def main(a):
    sites = transport_records.populations(a.root)
    spec, source, prior, freq, tag = protocol(a, sites)
    path = a.out / "protocol.json"
    lock = extra_panel.checksum(spec)
    if not a.frozen:
        if a.report or a.indices:
            raise ValueError("lock inputs before running")
        if not path.exists():
            extra_panel.put(path, spec)
        if json.loads(path.read_text()) != spec:
            raise ValueError("changed specification")
        print(lock)
        return
    if a.frozen != lock or json.loads(path.read_text()) != spec:
        raise ValueError("unexpected design")
    if (
        bool(a.report) == bool(a.indices)
        or not 0 <= a.part < a.parts
        or (a.report and a.parts != 1)
    ):
        raise ValueError("select indices or aggregate all")
    if a.report:
        return run(a, sites, source, prior, freq, tag)
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    with device_subgroups.isolated_solver(a.device):
        run(a, sites, source, prior, freq, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    trials.options(p)
    p.add_argument(
        "--paired", type=Path, default=Path("lab/reader_work/paired_numbers")
    )
    p.add_argument(
        "--distribution",
        type=Path,
        default=Path("lab/reader_work/history_distribution"),
    )
    p.add_argument("--report", action="store_true")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    main(p.parse_args())
