"""Compare confidence from the text alone on fixed factual treatment studies."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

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
    reader_trials,
)
from . import (
    sequence_studies as seq,
)
from . import (
    temporal_sources as ref,
)
from . import (
    trajectory_project as project,
)
from .confirm_models import digest
from .history import DEVELOP


def lock(a):
    # Reuse the same cohort, study identities, base text features and
    # pre-existing eight-coordinate comparison on these patients.
    b = SimpleNamespace(**vars(a))
    b.out = a.work / "sequence"
    b.frozen = extra_panel.checksum(json.loads((b.out / "trial.json").read_text()))
    old, spec = seq.protocol(b)
    code = [
        Path(m.__file__)
        for m in (device_subgroups, tensor_arms, ref, seq, project, reader_eval)
    ] + [Path(__file__)]
    protocol = {
        "original": spec["original"],
        "benchmark": old,
        "device": a.device,
        "methods": list(project.METHODS),
        "data": {k: digest(a.out / "predicted" / k / "full.json") for k in DEVELOP},
        "estimator": digest(a.model),
        "script": {f.name: digest(f) for f in code},
    }
    key = extra_panel.checksum(protocol)
    dest = a.out / "treatments.json"
    if not a.frozen and not dest.exists():
        extra_panel.put(dest, protocol)
    if json.loads(dest.read_text()) != protocol or a.frozen and a.frozen != key:
        raise ValueError("treatment comparison has changed")
    return key, protocol


def features(a, i, proto):
    site = DEVELOP[i]
    rows, keys, signals = project.forecasts(a.out, site, "full")
    if digest(a.out / "predicted" / site / "full.json") != proto["data"][site]:
        raise ValueError("different text-only projections")
    b = SimpleNamespace(**vars(a))
    b.out = a.work / "sequence"
    spec = json.loads((b.out / "trial.json").read_text())
    if extra_panel.checksum(spec) != proto["benchmark"]:
        raise ValueError("wrong comparator")
    refdata, _, ids = seq.features(b, i, spec)
    np.testing.assert_array_equal(rows, ids)
    with np.load(
        a.work / "pathway/inputs" / (site + ".npz"), allow_pickle=False
    ) as reg:
        np.testing.assert_array_equal(reg["inferred"], keys)
        np.testing.assert_array_equal(reg["rows"], rows)
    baseline = refdata["notes_wide"]
    if baseline.shape != (len(rows), 144 + 8 * len(keys)):
        raise ValueError("different input size")
    # The final columns of baseline are the alternate representation.
    # Hold fixed only its shared/local language features.
    x = {
        name: np.column_stack([baseline[:, :144], v.reshape(len(rows), -1)])
        for name, v in signals.items()
    }
    return rows, x, baseline


def previous(a, protocol, site, file, stamp, details):
    first = seq.reference(a, site, file)
    second = json.loads((a.work / "sequence/forecast" / site / file).read_text())
    left = ref.checked(
        first,
        {**stamp, "frozen": protocol["original"]},
        details,
        {"means", *path_panel.VIEWS},
    )
    right = ref.checked(
        second, {**stamp, "frozen": protocol["benchmark"]}, details, seq.METHODS
    )
    return (
        {"curves": left["curves"], "notes_wide": right["notes_wide"]}
        if stamp["supported"]
        else {}
    )


def run(a, protocol):
    begin = monotonic()
    model = network.load(a.model)
    for i in a.indices:
        site = DEVELOP[i]
        rows, matrices, standard = features(a, i, protocol)
        obs = Records.load(a.series / (site + ".npz"), rows)
        paths = path_study.Paths.collect(obs, project.fit.N)
        for law, ot, policy in ref.SCENARIOS:
            file = f"{law}_{ot}_{policy}.json"
            target = a.out / "forecast" / site / file
            case = reader_trials.observe(
                path_study.mechanism(paths, i, law), ot, policy
            )
            setup = ref.identity(case, site, a.frozen)
            base = previous(a, protocol, site, file, setup, case.description)
            if target.exists():
                ref.checked(
                    json.loads(target.read_text()),
                    setup,
                    case.description,
                    project.METHODS,
                )
                continue
            results = {}
            agreement = None
            if setup["supported"]:
                if law == "level":
                    score = reader_eval.estimate(standard, case, ot, model, False)
                    agreement = seq.discrepancy(base["notes_wide"], score)
                for method, x in matrices.items():
                    results[method] = reader_eval.estimate(x, case, ot, model, False)
            item = {
                "scores": results,
                "spec": setup,
                "details": case.description,
                "check": agreement,
            }
            ref.checked(item, setup, case.description, project.METHODS)
            reader_eval.write(target, item)
            print(site, law, ot, policy, round(monotonic() - begin, 1), flush=True)


def report(a, protocol):
    scores = []
    checks = []
    for site in DEVELOP:
        project.forecasts(a.out, site, "full")
        for law, ot, policy in ref.SCENARIOS:
            file = f"{law}_{ot}_{policy}.json"
            raw = json.loads((a.out / "forecast" / site / file).read_text())
            details = raw["details"]
            stamp = raw["spec"]
            if (
                details["law"],
                details["ot"],
                details["policy"],
                stamp["frozen"],
                stamp["cohort"],
            ) != (law, ot, policy, a.frozen, site):
                raise ValueError("different comparison")
            base = previous(a, protocol, site, file, stamp, details)
            new = ref.checked(raw, stamp, details, project.METHODS)
            if not stamp["supported"]:
                continue
            if law == "level":
                discrepancy = raw["check"]
                if discrepancy is None or not 0 <= discrepancy <= 1e-7:
                    raise ValueError("unconfirmed control")
                checks.append(
                    {"cohort": site, "ot": ot, "policy": policy, "maximum": discrepancy}
                )
            for key, value in {**base, **new}.items():
                scores.append(
                    {
                        "method": key,
                        "cohort": site,
                        "family": "single" if law in path_study.LAWS[:4] else law,
                        **details,
                        **value,
                    }
                )
    dest = a.out / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    for k, v in ref.comparisons(pd.DataFrame(scores)):
        v.to_csv(dest / (k + ".csv"), index=False)
    pd.DataFrame(checks).to_csv(dest / "agreement.csv", index=False)
    print(len(scores), len(checks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    key, spec = lock(a)
    if not a.frozen:
        if a.indices or a.report:
            p.error("first freeze the study")
        print(key)
    elif a.report == bool(a.indices):
        p.error("select either study indices or a report")
    elif a.report:
        report(a, spec)
    else:
        torch.set_num_threads(1)
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.10)
        with device_subgroups.isolated_solver(a.device):
            run(a, spec)
