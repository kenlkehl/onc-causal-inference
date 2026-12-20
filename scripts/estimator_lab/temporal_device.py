"""Evaluate historical objectives with tensor arm fits in an isolated worker.

Keep the separate CPU protocol for all patient matrices. Every forecast
references a second digest that also describes how the fits were computed.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from oci.representation_lab import tensor_arms
from oci.trajectory_learning.observations import Records

from . import device_subgroups, extra_panel, sequence_studies
from . import temporal_sources as study
from .confirm_models import digest


def protocol(a):
    # Source signatures are distinct from the tensor experiment, even on CPU.
    params = SimpleNamespace(**{**vars(a), "out": a.out / "inputs", "frozen": None})
    original, spec = study.lock(params)
    plan = {
        "study": original,
        "device": a.device,
        "wrapper": digest(Path(__file__)),
        "tensor": digest(Path(tensor_arms.__file__)),
        "switch": digest(Path(device_subgroups.__file__)),
        "validation": digest(Path(sequence_studies.__file__)),
    }
    stamp = extra_panel.checksum(plan)
    path = a.out / "protocol.json"
    if not path.exists() and not a.frozen:
        extra_panel.put(path, plan)
    if (a.frozen and a.frozen != stamp) or json.loads(path.read_text()) != plan:
        raise ValueError("different readers or numerical procedure")
    return stamp, spec


def controls(i):
    """One CPU comparison per site and an extra one for the seventh reading."""
    pairs = tuple(range(i, len(study.READINGS), len(study.DEVELOP)))
    return [(tuple(study.READINGS)[j], study.SCENARIOS[j % 6]) for j in pairs]


def original(a, i, spec):
    """Called after leaving the solver replacement context."""
    key = study.DEVELOP[i]
    weights = study.network.load(a.model)
    folder = a.out / "forecasts" / key
    x = study.matrices(a, i, spec)
    with np.load(study.folders(a.work)[0] / (key + ".npz"), allow_pickle=False) as f:
        rows = f["rows"]
    paths = study.path_study.Paths.collect(
        Records.load(a.series / (key + ".npz"), rows), study.reader_panel.N
    )
    checks = []
    for method, (law, ot, policy) in controls(i):
        file = folder / f"{law}_{ot}_{policy}.json"
        case = study.reader_trials.observe(
            study.path_study.mechanism(paths, i, law), ot, policy
        )
        after = study.checked(
            json.loads(file.read_text()),
            study.identity(case, key, a.frozen),
            case.description,
            x,
        )
        if not study.reader_eval.supported(case):
            raise ValueError("CPU comparison requires follow-up support")
        before = study.reader_eval.estimate(x[method], case, ot, weights, False)
        deviation = sequence_studies.discrepancy(before, after[method])
        checks.append(
            {
                "cohort": key,
                "law": law,
                "ot": ot,
                "policy": policy,
                "method": method,
                "largest": deviation,
            }
        )
    study.reader_eval.write(
        folder / "numerics.json", {"hash": a.frozen, "checks": checks}
    )


def compare(a):
    result = []
    for i, site in enumerate(study.DEVELOP):
        path = a.out / "forecasts" / site / "numerics.json"
        info = json.loads(path.read_text())
        expected = controls(i)
        if info["hash"] != a.frozen or len(info["checks"]) != len(expected):
            raise ValueError("wrong numerical check")
        for x, (method, (law, ot, policy)) in zip(
            info["checks"], expected, strict=True
        ):
            if [x[k] for k in ("cohort", "method", "law", "ot", "policy")] != [
                site,
                method,
                law,
                ot,
                policy,
            ] or not 0.0 <= x["largest"] <= 1.0e-7:
                raise ValueError("inconsistent control")
            result.append(x)
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--indices", nargs="+", type=int, choices=range(len(study.DEVELOP)))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    version, data = protocol(args)
    if not args.frozen:
        if args.indices or args.report:
            p.error("lock a protocol first")
        print(version)
    elif bool(args.indices) == args.report:
        p.error("select a report or cohort indices")
    elif args.report:
        result = compare(args)
        study.report(args, data)
        result.to_csv(args.out / "summary" / "numerics.csv", index=False)
        print(result.to_string(index=False))
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.115)
        with device_subgroups.isolated_solver(args.device):
            study.run(args, data)
        for i in args.indices:
            original(args, i, data)
