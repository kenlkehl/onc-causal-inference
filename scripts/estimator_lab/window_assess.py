"""Measure extraction and treatment prediction after imprecise historical linkage."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.representation_lab import tensor_arms
from oci.trajectory_learning.observations import Records

from . import (
    device_subgroups,
    extra_panel,
    path_panel,
    path_study,
    reader_eval,
    reader_panel,
    reader_trials,
    sequence_studies,
    window_inputs,
)
from . import temporal_sources as ref
from .confirm_models import digest
from .history import DEVELOP

METHODS = window_inputs.METHODS


def lock(a):
    prepared = {}
    code = [
        Path(p.__file__)
        for p in (
            device_subgroups,
            tensor_arms,
            reader_eval,
            ref,
            reader_trials,
            sequence_studies,
            window_inputs,
        )
    ] + [Path(__file__)]
    models = None
    for site in DEVELOP:
        file = a.out / "inputs" / (site + ".npz")
        info = json.loads(file.with_suffix(".json").read_text())
        setup = info["setup"]
        if models is None:
            models = setup["models"]
        if (
            setup["cohort"] != site
            or setup["models"] != models
            or set(models) != set(METHODS) | {"curves"}
            or setup["script"] != digest(Path(window_inputs.__file__))
            or setup["record"] != digest(a.series / file.name)
            or setup["population"] != digest(a.work / "recorded/develop" / file.name)
            or setup["reference"] != digest(a.work / "pathway/inputs" / file.name)
            or info["data"] != digest(file)
        ):
            raise ValueError("different historical pairing inputs")
        prepared[site] = extra_panel.checksum(info)
    spec = {
        "original": ref.reference(a),
        "inputs": prepared,
        "models": models,
        "solver": a.device,
        "code": {
            p.name: digest(p)
            for p in code + sorted(Path(network.__file__).parent.glob("*.py"))
        },
    }
    key = extra_panel.checksum(spec)
    file = a.out / "study.json"
    if not file.exists() and not a.frozen:
        extra_panel.put(file, spec)
    if (a.frozen and a.frozen != key) or json.loads(file.read_text()) != spec:
        raise ValueError("different treatment protocol")
    return key, spec


def validate(z, base, info):
    if (
        z.shape != (len(base), base.shape[1] + info["columns"])
        or not 0 <= info["channels"] <= 32
        or info["columns"] != 4 * info["channels"]
        or np.isinf(z).any()
        or not np.array_equal(z[:, : base.shape[1]], base, equal_nan=True)
        or (
            info["columns"]
            and not np.isfinite(z[: reader_panel.N, base.shape[1] :]).any(0).all()
        )
    ):
        raise ValueError("invalid study time features")


def inputs(a, site):
    file = a.out / "inputs" / (site + ".npz")
    info = json.loads(file.with_suffix(".json").read_text())["info"]
    with (
        np.load(file, allow_pickle=False) as source,
        np.load(a.work / "recorded/develop" / file.name, allow_pickle=False) as ref,
    ):
        base, rows = ref["view_large"], ref["rows"]
        if base.shape != (reader_panel.N + 512, 144) or set(source.files) != set(
            METHODS
        ) | {"rows"}:
            raise ValueError("wrong reader or splits")
        np.testing.assert_array_equal(rows, source["rows"])
        out = {key: source[key] for key in METHODS}
        for k, z in out.items():
            validate(z, base, info[k])
    return rows, out


def run(a, spec):
    start = monotonic()
    model = network.load(a.model)
    for i in a.indices:
        site = DEVELOP[i]
        rows, x = inputs(a, site)
        path = path_study.Paths.collect(
            Records.load(a.series / (site + ".npz"), rows), reader_panel.N
        )
        for law, ot, policy in ref.SCENARIOS:
            file = f"{law}_{ot}_{policy}.json"
            target = a.out / "forecast" / site / file
            case = reader_trials.observe(path_study.mechanism(path, i, law), ot, policy)
            context = ref.identity(case, site, a.frozen)
            ref.checked(
                sequence_studies.reference(a, site, file),
                {**context, "frozen": spec["original"]},
                case.description,
                {"means", *path_panel.VIEWS},
            )
            if target.exists():
                ref.checked(
                    json.loads(target.read_text()), context, case.description, METHODS
                )
                continue
            scores = {}
            if context["supported"]:
                # The treatment fit is permitted only its representation,
                # recorded assignments and one factual outcome per person.
                for name, matrix in x.items():
                    scores[name] = reader_eval.estimate(matrix, case, ot, model, False)
            item = {"spec": context, "scores": scores, "details": case.description}
            ref.checked(item, context, case.description, METHODS)
            reader_eval.write(target, item)
            print(site, law, ot, policy, round(monotonic() - start, 2), flush=True)


def events(site, info):
    rows = []
    for name in (*METHODS, "curves"):
        entry = info["check"][name]
        observed, placed, hits = (entry[k] for k in ("eligible", "reported", "correct"))
        if (
            not observed
            or not 0 <= hits <= min(observed, placed)
            or any(observed != v["eligible"] for v in info["check"].values())
        ):
            raise ValueError("wrong reference inventory")
        row = info["info"][name]
        rows.append(
            {
                "cohort": site,
                "method": name,
                **entry,
                "channels": row["channels"],
                "context": row["context"]["with_data"],
                "query": row["query"]["with_data"],
                "threshold": info["setup"]["models"][name]["threshold"],
            }
        )
    return rows


def event_metrics(table):
    t = table.copy()
    t["precision"] = t.correct / t.reported.where(t.reported > 0)
    t["recall"] = t.correct / t.eligible
    return t


def report(a, spec):
    data = []
    inventory = []
    for site in DEVELOP:
        info = json.loads((a.out / "inputs" / (site + ".json")).read_text())
        inventory.extend(events(site, info))
        for law, ot, policy in ref.SCENARIOS:
            file = f"{law}_{ot}_{policy}.json"
            result = json.loads((a.out / "forecast" / site / file).read_text())
            original = sequence_studies.reference(a, site, file)
            details = original["details"]
            if (
                details["law"],
                details["ot"],
                details["policy"],
                original["spec"]["cohort"],
            ) != (law, ot, policy, site):
                raise ValueError("wrong original sample")
            want = original["spec"]
            before = ref.checked(
                original,
                {**want, "frozen": spec["original"]},
                details,
                {"means", *path_panel.VIEWS},
            )
            after = ref.checked(result, {**want, "frozen": a.frozen}, details, METHODS)
            for name, values in {**before, **after}.items():
                data.append(
                    {
                        "cohort": site,
                        "method": name,
                        "family": "single" if law in path_study.LAWS[:4] else law,
                        **details,
                        **values,
                    }
                )
    dest = a.out / "summary"
    dest.mkdir(exist_ok=True)
    for name, result in ref.comparisons(pd.DataFrame(data)):
        result.to_csv(dest / (name + ".csv"), index=False)
    table = pd.DataFrame(inventory)
    event_metrics(table).to_csv(dest / "events.csv", index=False)
    totals = table.groupby("method", as_index=False)[
        ["eligible", "reported", "correct", "context", "query"]
    ].sum()
    event_metrics(totals).to_csv(dest / "counts.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    p.add_argument("--report", action="store_true")
    p.add_argument("--frozen")
    args = p.parse_args()
    key, protocol = lock(args)
    if not args.frozen:
        if args.indices or args.report:
            p.error("supply the saved protocol digest first")
        print(key)
    elif bool(args.indices) == args.report:
        p.error("choose either report or studies")
    elif args.report:
        report(args, protocol)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.09)
        with device_subgroups.isolated_solver(args.device):
            run(args, protocol)
