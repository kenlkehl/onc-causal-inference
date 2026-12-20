"""Compare compact temporal representations under paired treatment and follow-up draws."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study

from . import (
    device_subgroups,
    extra_panel,
    lagged_laws,
    metrics,
    reader_eval,
    transport_curves,
    transport_eval,
    transport_records,
)
from . import distribution_inputs as read
from . import lagged_transfer as prior
from .confirm_models import digest
from .development import Example

REFERENCES = ("text_curve", "both_curve")


def protocol(a, groups):
    old = read.parent(a)
    earlier, source = prior.protocol(old, groups)
    if earlier != json.loads((a.previous / "protocol.json").read_text()):
        raise ValueError("reference comparison has changed")
    old.frozen = extra_panel.checksum(earlier)
    meta = [
        read.checked(
            a, i, s, transport_curves.checked(a.source / "features", i, s, a.home)[1]
        )[1]
        for i, s in enumerate(groups)
    ]
    return (
        {
            "previous": old.frozen,
            "sources": meta,
            "comparison": digest(Path(__file__)),
            "methods": list(read.FEATURES),
            "device": a.device,
        },
        source,
        old,
    )


def panel(a, i, s, source, old):
    original = prior.features(old, i, s, source)
    values, _ = read.checked(
        a, i, s, transport_curves.checked(a.source / "features", i, s, a.home)[1]
    )
    out = {}
    for label, x in values.items():
        key = label.split("_")[0]
        out[label] = np.column_stack((original[key + "_base"], x))
        expected = original[key + "_modes"]
        if not np.array_equal(np.isnan(out[label]), np.isnan(expected)):
            raise ValueError("changed measurement coverage")
    return out, {k: original[k] for k in REFERENCES}


def infer(study, views, model, estimator=extra_panel.predict):
    """Only factual observations and shuffled queries are available to a predictor."""
    q = len(study.query)
    order = np.random.default_rng([9113625, study.n, q]).permutation(q)
    revert = np.argsort(order)
    predictions = {}
    for name, x in views.items():
        if x.ndim != 2 or x.shape[0] != study.n + q or np.isinf(x).any():
            raise ValueError("unmatched input")
        blind = replace(study, x=x[: study.n], query=x[study.n :][order])
        value = estimator(blind, model)
        if value.shape != (q, 2) or not np.isfinite(value).all():
            raise ValueError("unexpected arm means")
        predictions[name] = value[revert]
    return predictions


def measure(views, n, internal, case, model, estimator=extra_panel.predict):
    if not reader_eval.supported(case):
        return []
    x = next(iter(views.values()))
    s = Study(
        x[:n],
        case.treatment,
        case.response,
        x[n:],
        case.description["ot"],
        case.event,
        case.horizon,
    )
    predictions = infer(s, views, model, estimator)
    if not 0 < internal < len(s.query) or len(s.query) != len(case.target):
        raise ValueError("missing query group")
    rows = []
    for label, h in (
        ("external", slice(internal, None)),
        ("internal", slice(internal)),
    ):
        ref = Example(replace(s, query=s.query[h]), case.target[h], case.unit, {})
        for k, v in predictions.items():
            rows.append({"origin": label, "method": k, **metrics.score(v[h], ref)})
    return rows


def check(result, spec, prior_rows, controls):
    if result["meta"] != spec:
        raise ValueError("unexpected study, simulation or forecast")
    base = {(r["origin"], r["method"]): r for r in prior_rows}
    expected = {
        (origin, k)
        for origin in prior.SAMPLES
        for k in (*read.FEATURES, *(REFERENCES if controls else ()))
        if spec["supported"]
    }
    rows = result["rows"]
    if (
        len(rows) != len(expected)
        or {(r["origin"], r["method"]) for r in rows} != expected
        or bool(rows) != bool(prior_rows)
    ):
        raise ValueError("missing comparison")
    gap = 0.0
    use = []
    for r in rows:
        old = base[
            r["origin"], r["method"] if r["method"] in REFERENCES else "text_base"
        ]
        if set(old) != set(r):
            raise ValueError("unmatched summary fields")
        sample = ["dvar", "cvar", "tvar"]
        all_keys = set(r) - {"origin", "method"}
        if not np.isfinite([r[k] for k in all_keys]).all() or any(
            r[k] != old[k] for k in sample
        ):
            raise ValueError("different targets or nonfinite results")
        if r["method"] in REFERENCES:
            gap = max(gap, max(abs(old[k] - r[k]) for k in all_keys))
            if gap > 1.0e-7:
                raise ValueError("unmatched control")
        else:
            use.append(r)
    return use, gap


def run(a, groups, source, old):
    start = time.monotonic()
    summaries = []
    meta = []
    model = network.load(transport_eval.projection(a.models))
    for i in range(len(groups)) if a.report else a.indices:
        site = groups[i]
        if not a.report:
            data, control = panel(a, i, site, source, old)
        raw = prior.histories(old, i, site)
        for j, (shared, case) in enumerate(lagged_laws.generate(raw, i)):
            prior_file, source_spec = prior.marker(old, i, shared, case)
            previous = prior.verify(json.loads(prior_file.read_text()), source_spec)
            check_control = j < 6
            dest, spec = prior.marker(a, i, shared, case)
            if not dest.is_file() and not a.report:
                views = {**data, **(control if check_control else {})}
                rows = measure(views, site.n, site.internal, case, model)
                block = {"meta": spec, "rows": rows}
                check(block, spec, previous, check_control)
                reader_eval.write(dest, block)
                print(
                    i,
                    j,
                    case.description["ot"],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
            rows, gap = check(
                json.loads(dest.read_text()), spec, previous, check_control
            )
            if a.report:
                info = {
                    **case.description,
                    "site": site.family,
                    "shared": shared,
                    "n": site.n,
                    "varying": case.description["law"] in lagged_laws.ALTERNATIVES,
                }
                meta.append(
                    {
                        **info,
                        "sample": spec["sample"],
                        "control": check_control,
                        "gap": gap,
                        "supported": spec["supported"],
                    }
                )
                summaries.extend({**info, **r} for r in [*previous, *rows])
    if not a.report:
        return
    checks = pd.DataFrame(meta)
    if (
        len(checks) != len(groups) * len(lagged_laws.DESIGNS) * 6
        or checks["sample"].duplicated().any()
        or len(summaries)
        != checks.supported.sum()
        * len(prior.SAMPLES)
        * (1 + len(prior.METHODS) + len(read.FEATURES))
    ):
        raise ValueError("incomplete simulation")
    path = a.out / "summary"
    path.mkdir(parents=True, exist_ok=True)
    checks.drop(columns="sample").to_csv(path / "coverage.csv", index=False)
    for name, values in prior.summarize(pd.DataFrame(summaries)):
        values.to_csv(path / (name + ".csv"), index=False)
    print(
        "cases",
        len(checks),
        "controls",
        checks.control.sum(),
        "largest difference",
        checks.gap.max(),
    )


def main(a):
    groups = transport_records.populations(a.root)
    setup, source, old = protocol(a, groups)
    key = extra_panel.checksum(setup)
    marker = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("lock comparison first")
        if not marker.exists():
            extra_panel.put(marker, setup)
        if json.loads(marker.read_text()) != setup:
            raise ValueError("different input matrices")
        print(key)
        return
    if a.frozen != key or json.loads(marker.read_text()) != setup:
        raise ValueError("different experiment")
    if a.report:
        run(a, groups, source, old)
    else:
        torch.set_num_threads(1)
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.10)
        with device_subgroups.isolated_solver(a.device):
            run(a, groups, source, old)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    read.options(p)
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--indices", nargs="+", type=int, choices=range(6))
    group.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.frozen and not args.indices and not args.report:
        p.error("select sites or --report")
    main(args)
