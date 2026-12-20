"""Paired treatment comparison of two compressed paths at two capacities.

Require the same clinical records and observational studies as the reference.
The tensor arm solver runs only in an isolated worker. Re-evaluate a subset
of the earlier curves to check agreement at each endpoint and policy.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.representation_lab import irregular_basis, tensor_arms
from oci.trajectory_learning.observations import Records

from . import (
    device_subgroups,
    extra_panel,
    path_panel,
    path_study,
    reader_eval,
    reader_panel,
    reader_trials,
    sequence_inputs,
)
from . import (
    temporal_sources as ref,
)
from .confirm_models import digest
from .history import DEVELOP

METHODS = {
    side + suffix: "view_" + side + "_both" + suffix
    for side in ("notes", "records")
    for suffix in ("", "_wide")
}


def protocol(a):
    code = [
        Path(m.__file__)
        for m in (device_subgroups, irregular_basis, tensor_arms, sequence_inputs, ref)
    ] + [Path(__file__)]
    spec = {
        "original": ref.reference(a),
        "features": METHODS,
        "solver": a.device,
        "inputs": {k: digest(a.out / "inputs" / (k + ".npz")) for k in DEVELOP},
        "code": {
            p.name: digest(p)
            for p in code + sorted(Path(network.__file__).parent.glob("*.py"))
        },
    }
    new = extra_panel.checksum(spec)
    dest = a.out / "trial.json"
    if not dest.exists() and not a.frozen:
        extra_panel.put(dest, spec)
    if (a.frozen and a.frozen != new) or json.loads(dest.read_text()) != spec:
        raise ValueError("different study definition")
    return new, spec


def features(a, i, spec):
    files = [a.work / "recorded/develop", a.out / "inputs", a.work / "pathway/inputs"]
    x, tags = reader_panel.load(i, files)
    with np.load(files[0] / (DEVELOP[i] + ".npz"), allow_pickle=False) as f:
        rows = f["rows"]
    matrices = {}
    if x["view_large"].shape != (len(rows), 144):
        raise ValueError("wrong base")
    base = x["view_large"]
    for k, v in METHODS.items():
        label = k.removesuffix("_wide")
        old = x["view_temporal" if label == "notes" else "view_longitudinal"]
        width = old.shape[1]
        if not 4 <= width <= 128 or width % 4:
            raise ValueError("wrong channel count")
        wide = k.endswith("_wide")
        if tags[v] != spec["inputs"][DEVELOP[i]] or x[v].shape != (
            len(rows),
            width * (2 if wide else 1),
        ):
            raise ValueError("wrong representation")
        if wide:
            subset = x[v].reshape(len(rows), -1, 8)[:, :, [0, 1, 2, 6]]
            np.testing.assert_array_equal(
                subset.reshape(len(rows), -1), x[METHODS[label]]
            )
        elif not np.array_equal(np.isnan(x[v]), np.isnan(old)):
            raise ValueError("different patient coverage")
        matrices[k] = np.column_stack((base, x[v]))
    original = np.column_stack((base, x["view_temporal"]))
    return matrices, original, rows


def discrepancy(before, now):
    if before.keys() != now.keys() or not before:
        raise ValueError("incomplete solver comparison")
    d = max(abs(float(now[k]) - v) for k, v in before.items())
    if (
        d > 1.0e-7
        or not np.isfinite(list(now.values())).all()
        or not np.isfinite(list(before.values())).all()
    ):
        raise ValueError("solver comparison failed")
    return float(d)


def reference(a, site, path):
    return json.loads((a.work / "pathway/studies" / site / path).read_text())


def run(a, spec):
    start = time.monotonic()
    model = network.load(a.model)
    for i in a.indices:
        key = DEVELOP[i]
        matrices, original, rows = features(a, i, spec)
        paths = path_study.Paths.collect(
            Records.load(a.series / (key + ".npz"), rows), reader_panel.N
        )
        for law, ot, policy in ref.SCENARIOS:
            filename = f"{law}_{ot}_{policy}.json"
            dest = a.out / "forecast" / key / filename
            case = reader_trials.observe(
                path_study.mechanism(paths, i, law), ot, policy
            )
            current = ref.identity(case, key, a.frozen)
            old = reference(a, key, filename)
            previous = ref.checked(
                old,
                {**current, "frozen": spec["original"]},
                case.description,
                {"means", *path_panel.VIEWS},
            )
            if dest.exists():
                ref.checked(
                    json.loads(dest.read_text()), current, case.description, METHODS
                )
                continue
            scores = {}
            delta = None
            if current["supported"]:
                if i == 0 and law in ("level", "triple"):
                    check = reader_eval.estimate(original, case, ot, model, False)
                    delta = discrepancy(previous["curves"], check)
                for who, x in matrices.items():
                    scores[who] = reader_eval.estimate(x, case, ot, model, False)
            result = {
                "spec": current,
                "scores": scores,
                "details": case.description,
                "agreement": delta,
            }
            ref.checked(result, current, case.description, METHODS)
            reader_eval.write(dest, result)
            print(
                i,
                law,
                ot,
                policy,
                delta,
                round(time.monotonic() - start, 1),
                flush=True,
            )


def report(a, spec):
    pairs = []
    checks = []
    for i, site in enumerate(DEVELOP):
        for law, ot, policy in ref.SCENARIOS:
            file = f"{law}_{ot}_{policy}.json"
            old = reference(a, site, file)
            new = json.loads((a.out / "forecast" / site / file).read_text())
            details = old["details"]
            if (
                details["law"],
                details["ot"],
                details["policy"],
                old["spec"]["cohort"],
            ) != (law, ot, policy, site):
                raise ValueError("misplaced reference")
            want = old["spec"]
            base = ref.checked(
                old,
                {**want, "frozen": spec["original"]},
                details,
                {"means", *path_panel.VIEWS},
            )
            fitted = ref.checked(new, {**want, "frozen": a.frozen}, details, METHODS)
            if not want["supported"]:
                continue
            if i == 0 and law in ("level", "triple"):
                delta = new["agreement"]
                if delta is None or not 0 <= delta <= 1.0e-7:
                    raise ValueError("missing comparison")
                checks.append(
                    {"ot": ot, "law": law, "policy": policy, "maximum": delta}
                )
            for k, v in {**base, **fitted}.items():
                pairs.append(
                    {
                        "cohort": site,
                        "method": k,
                        "family": "single" if law in path_study.LAWS[:4] else law,
                        **details,
                        **v,
                    }
                )
    check = pd.DataFrame(checks)
    if {row["ot"] for row in checks} != set(reader_trials.ENDPOINTS):
        raise ValueError("incomplete solver check")
    dest = a.out / "summary"
    dest.mkdir(exist_ok=True, parents=True)
    for name, t in ref.comparisons(pd.DataFrame(pairs)):
        t.to_csv(dest / (name + ".csv"), index=False)
    check.to_csv(dest / "agreement.csv", index=False)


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
    p.add_argument("--indices", type=int, choices=range(6), nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    key, info = protocol(args)
    if not args.frozen:
        if args.indices or args.report:
            p.error("specify the saved hash")
        print(key)
    elif bool(args.indices) == args.report:
        p.error("select either report or studies")
    elif args.report:
        report(args, info)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.09)
        with device_subgroups.isolated_solver(args.device):
            run(args, info)
