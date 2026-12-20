"""Check estimated treatment arm means under selection on unknown interactions."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import pseudo
from oci.representation_lab import moment_balance as fit

from . import clinical_check as clinical
from . import (
    clinical_selection,
    extra_panel,
    metrics,
    reader_eval,
    reader_panel,
    reader_trials,
)
from . import selection_experiment as reference
from . import selection_population as vector
from .development import Example

PANELS = ("vectors", "histories")
CLINICAL = "79198eef6bbdb83ef8af19ed21d5ce178ce3c0eb8428c578fb806b8f0fb5e06d"
VECTORS = "0f33e5c120c5c6594d5167f3a41642c0094887f92965ee6927116da8cd3e2845"
HEAD = 24


def check_inputs(a):
    for folder, name, stamp in (
        ("clinical_adjust", "plan", CLINICAL),
        ("selection", "protocol", VECTORS),
    ):
        file = a.work / folder / f"{name}.json"
        if extra_panel.checksum(json.loads(file.read_text())) != stamp:
            raise ValueError("changed clinical or embedded comparison")
    # Check the current measurement files as well as the stored plans. The
    # original comparison ran on CUDA even when this replay uses the CPU.
    prior = argparse.Namespace(
        work=a.work,
        root=a.root,
        device="cuda",
        model=Path("research_models/learned_history_large/regression.npz"),
    )
    if extra_panel.checksum(clinical.signature(prior)) != CLINICAL:
        raise ValueError("changed clinical inputs")
    prior.frozen, prior.out = VECTORS, a.work / "selection"
    reference.protocol(prior)


def protocol(a):
    check_inputs(a)
    files = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                clinical,
                clinical_selection,
                reference,
                vector,
                fit,
                pseudo,
                reader_eval,
                reader_panel,
                metrics,
                extra_panel,
                reader_trials,
            )
        ],
    ]
    spec = {
        "source": reader_eval.file_sha(files),
        "device": a.device,
        "kernel": list(fit.NAMES),
        "method": list(fit.METHODS),
        "vectors": VECTORS,
        "clinical": CLINICAL,
        "width": HEAD,
        "outcomes": list(reader_trials.ENDPOINTS),
        "populations": {k: sites(k) for k in PANELS},
    }
    key = extra_panel.checksum(spec)
    file = a.out / "protocol.json"
    if not file.exists() and not a.frozen:
        reader_eval.write(file, spec)
    if (a.frozen and key != a.frozen) or json.loads(file.read_text()) != spec:
        raise ValueError("different moment study")
    return key


def sites(panel):
    return len(vector.BLOCKS) if panel == "vectors" else len(clinical.DEVELOP)


def groups(panel):
    if panel == "vectors":
        return [("vector", k) for k in vector.SIZES]
    return [(v, clinical.N) for v in clinical.VIEWS]


@dataclass(frozen=True)
class Scenario:
    key: tuple
    example: Example
    signature: str


def simulated(i, data, n):
    out = []
    for law in vector.LAWS:
        original = vector.surface(data, law)
        for policy, ot in product(vector.POLICIES, reader_trials.ENDPOINTS):
            sample = vector.study(data, original, policy, ot, n)
            key = (i, n, law, policy, ot)
            out.append(Scenario(key, sample, metrics.fingerprint(sample)))
    return out


def chart_cases(a, i, u, x):
    arm = argparse.Namespace(out=a.work / "clinical_adjust", frozen=CLINICAL)
    out = []
    for index in clinical.cases(i):
        path, meta, draws = clinical.scenario(arm, index, u)
        clinical.verify(json.loads(path.read_text()), meta)
        for ot, c in draws.items():
            study = reader_eval.observed(x, c, ot)
            sample = Example(study, c.target, c.unit, {})
            key = (*index, ot)
            out.append(Scenario(key, sample, extra_panel.checksum(meta)))
    return out


def observed(studies, *, standardize, device):
    """Never supplies a target, an outcome scale or a policy to the estimator."""
    x = studies[0].x
    columns = []
    for s in studies:
        if not np.array_equal(s.x, x, equal_nan=True):
            raise ValueError("different patient matrices")
        y, support = pseudo.working_response(s)
        if all(support):
            columns.append(y)
        else:
            columns.append(None)
    eligible = [j for j, v in enumerate(columns) if v is not None]
    if not eligible:
        raise ValueError("all conditions lack follow-up")
    match = fit.estimate(
        x,
        np.column_stack([studies[i].a for i in eligible]),
        np.column_stack([columns[i] for i in eligible]),
        head=HEAD,
        device=device,
        standardize=standardize,
    )
    result = [None] * len(studies)
    for j, i in enumerate(eligible):
        means = {k: v[j].copy() for k, v in match.arms.items()}
        if studies[i].outcome != "continuous":
            means = {k: v.clip(0.0, 1.0) for k, v in means.items()}
        # The RMST regression works in fractions of the specified horizon.
        if studies[i].outcome == "rmst":
            means = {k: v * studies[i].unit for k, v in means.items()}
        info = {
            "test": match.test[:, j].tolist(),
            "weight": match.weight[:, j].tolist(),
            "limited": match.limited[:, j].astype(int).tolist(),
        }
        result[i] = (means, info)
    return result


def evaluate(cases, panel, device):
    forecasts = observed(
        [v.example.study for v in cases],
        standardize=panel == "histories",
        device=device,
    )
    result = []
    for v, forecast in zip(cases, forecasts, strict=True):
        entry = {"key": list(v.key), "signature": v.signature, "errors": {}}
        if forecast is not None:
            means, entry["diagnostic"] = forecast
            target = v.example.target.mean(0)
            entry["errors"] = {
                k: ((t - target) / v.example.unit).tolist() for k, t in means.items()
            }
        result.append(entry)
    return result


def path(a, panel, index, view, n):
    return a.out / panel / f"{index}_{view}_{n}.json"


def header(a, panel, index, view, n):
    return [a.frozen, panel, index, view, n]


def validate(blob, want):
    _, panel, i, _, n = want
    if panel == "histories":
        keys = [(*u, ot) for u in clinical.cases(i) for ot in reader_trials.ENDPOINTS]
    else:
        keys = list(
            product([i], [n], vector.LAWS, vector.POLICIES, reader_trials.ENDPOINTS)
        )
    if blob["id"] != want or [tuple(v["key"]) for v in blob["rows"]] != keys:
        raise ValueError("unexpected studies")
    for item in blob["rows"]:
        values = item["errors"]
        if not item["signature"] or (not values and item["key"][-1] != "rmst"):
            raise ValueError("missing observations")
        if not values:
            continue
        if set(values) != set(fit.METHODS) or any(
            len(x) != 2 or not np.isfinite(x).all() for x in values.values()
        ):
            raise ValueError("different methods or nonfinite arm errors")
        d = item["diagnostic"]
        w = np.asarray(d["weight"])
        if (
            len(w) != 2
            or not 0.0 <= w[1] <= w[0] <= 1.0
            or len(d["test"]) != 2
            or not np.isfinite(d["test"]).all()
            or len(d["limited"]) != 3
        ):
            raise ValueError("invalid diagnostics")
    return blob["rows"]


def run(a, panel):
    start = monotonic()
    for index in a.indices:
        if not 0 <= index < sites(panel):
            raise ValueError("invalid site")
        if panel == "histories":
            u, views = clinical.patients(a, index)
        else:
            data = vector.patients(index)
        for view, n in groups(panel):
            file = path(a, panel, index, view, n)
            identity = header(a, panel, index, view, n)
            if file.exists():
                validate(json.loads(file.read_text()), identity)
                continue
            if panel == "histories":
                samples = chart_cases(a, index, u, views[view])
            else:
                samples = simulated(index, data, n)
            rows = evaluate(samples, panel, a.device)
            blob = {"id": identity, "rows": rows}
            validate(blob, identity)
            reader_eval.write(file, blob)
            print(
                panel,
                index,
                view,
                n,
                len(rows),
                round(monotonic() - start, 1),
                flush=True,
            )
            del samples


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--panel", choices=PANELS)
    p.add_argument("--indices", type=int, nargs="+")
    args = p.parse_args()
    if bool(args.frozen) != bool(args.panel) or bool(args.panel) != bool(args.indices):
        p.error("supply the frozen digest, panel and indices together")
    key = protocol(args)
    if not args.frozen:
        print(key)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.11)
        run(args, args.panel)
