"""Record controlled and shifted studies for a calibration based on clinical observations.

The outcome model is frozen before evaluation. Fit inputs contain neither the
data-generating functions nor the new patients' outcomes. Replays must agree
with earlier study predictions.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from sklearn.model_selection import KFold

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import working_response
from oci.representation_lab import residual_projection as learner
from oci.representation_lab import tensor_arms

from . import (
    clean_panel,
    device_subgroups,
    extra_panel,
    group_design,
    group_studies,
    metrics,
    reader_eval,
    reader_panel,
    reader_trials,
)
from . import (
    projection_population as new,
)
from .confirm_models import digest
from .development import Example
from .history import DEVELOP
from .transport_eval import PROJECTION

CLINICAL = (
    ("zero", "zero"),
    ("common", "small"),
    ("one", "large"),
    ("two", "small"),
    ("two", "large"),
    ("three", "large"),
    ("parity", "large"),
    ("smooth", "large"),
)
OUTCOMES = ("continuous", "binary", "rmst")
POLICIES = ("observed", "random")
COUNTS = {"clinical": len(DEVELOP), "new": new.SITES}
VIEWS = {"clinical": ("table", "amount"), "new": ("table", "rotation")}


def reference(work):
    path = work / "group_clinical/protocol.json"
    spec = json.loads(path.read_text())
    if (
        spec["panel"] != "clinical"
        or spec["model"] != PROJECTION
        or spec["views_clinical"] != group_studies.VIEWS
    ):
        raise ValueError("different clinical reference")
    return spec


def protocol(a):
    if digest(a.model) != PROJECTION:
        raise ValueError("different hybrid")
    entries = [
        clean_panel,
        device_subgroups,
        extra_panel,
        group_design,
        group_studies,
        learner,
        metrics,
        new,
        reader_eval,
        reader_panel,
        reader_trials,
        tensor_arms,
    ]
    paths = [
        Path(__file__),
        *[Path(m.__file__) for m in entries],
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    info = {
        "populations": COUNTS,
        "views": {k: list(v) for k, v in VIEWS.items()},
        "model": PROJECTION,
        "sources": reader_eval.file_sha(paths),
        "device": a.device,
        "replay": extra_panel.checksum(reference(a.work)),
        "targets": list(OUTCOMES),
        "policies": list(POLICIES),
        "estimators": list(learner.METHODS),
        "mechanisms": {
            "clinical": [list(row) for row in CLINICAL],
            "new": list(new.LAWS),
        },
    }
    path = a.out / "protocol.json"
    key = extra_panel.checksum(info)
    if not a.frozen and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        extra_panel.put(path, info)
    if (a.frozen and key != a.frozen) or json.loads(path.read_text()) != info:
        raise ValueError("different frozen projection design")
    return key


def patient_inputs(a, i):
    if not 0 <= i < COUNTS[a.panel]:
        raise ValueError("unknown population")
    if a.panel == "clinical":
        x, n, v = group_studies.load(a, i, reference(a.work))
        plans = {
            src: group_design.design(x, n, i, src, True) for src in group_design.SOURCES
        }
        return plans, {k: v[k] for k in VIEWS[a.panel]}
    site = new.generate(i)
    return {site.family: site}, site.covariates


def identities(panel, i, outcomes=OUTCOMES):
    if not 0 <= i < COUNTS[panel]:
        raise ValueError("unknown population")
    if panel == "clinical":
        site = DEVELOP[i]
        families = group_design.SOURCES
        choices = CLINICAL
    else:
        site = f"test{i:02d}"
        families = (new.FAMILIES[i % len(new.FAMILIES)],)
        choices = [(k, "varied") for k in new.LAWS]
    for ot in outcomes:
        for source in families:
            for law, step in choices:
                for policy in POLICIES:
                    yield {
                        "panel": panel,
                        "site": site,
                        "ot": ot,
                        "family": source,
                        "law": law,
                        "step": step,
                        "policy": policy,
                    }


def path(folder, q):
    return (
        folder
        / "cases"
        / q["panel"]
        / q["site"]
        / q["ot"]
        / q["family"]
        / f"{q['law']}-{q['step']}-{q['policy']}.json"
    )


def generate(plans, q, work):
    s = plans[q["family"]]
    ot, law, step, policy = (q[k] for k in ("ot", "law", "step", "policy"))
    reference = None
    if q["panel"] == "clinical":
        case, e = group_design.observe(s, law, step, ot, policy)
        location = (
            work
            / "group_clinical/device/conditions"
            / q["site"]
            / q["family"]
            / ot
            / f"{law}-{step}-{policy}.json"
        )
        reference = json.loads(location.read_text())
        if reference["header"]["case"] != group_studies.case_hash(case):
            raise ValueError("different simulated patients")
        rare = s.levels["two"][s.n :].astype(bool)
    else:
        case = new.observe(s, ot, law, policy)
        e = s.chance if policy == "observed" else np.full(s.n, s.rate)
        rare = s.directions["separate"][s.n :].astype(bool)
    return case, e, rare, reference


def support(s):
    if s.outcome != "rmst":
        return True
    if not all(working_response(s)[1]):
        return False
    for train, held in KFold(3, shuffle=True, random_state=918261).split(s.x):
        if not all(working_response(s.split(train, held))[1]):
            return False
    return True


def score(pred, ex, member):
    row = metrics.score(pred, ex)
    estimate = np.diff(pred, axis=1).ravel() / ex.unit
    truth = np.diff(ex.target, axis=1).ravel() / ex.unit
    if member.dtype != np.bool_ or member.shape != truth.shape:
        raise ValueError("different membership rows")
    row["local_n"] = int(member.sum())
    row["local_total"] = float(np.sum((estimate[member] - truth[member]) ** 2))
    row["others_n"] = int((~member).sum())
    row["others_total"] = float(np.sum((estimate[~member] - truth[~member]) ** 2))
    return row


def compare(rep, features, stats, view):
    existing = next(row for row in rep["fits"][0]["reports"] if row["view"] == view)
    if existing["features"] != features:
        raise ValueError("different outcome or predictors")
    expected = existing["scores"]["reference"]
    error = max(
        abs(expected[name] - value) for name, value in stats.items() if name in expected
    )
    if not error < 1.0e-7:
        raise ArithmeticError("baseline did not replicate")
    return error


def analyze(model, q, observations, views):
    case, e, member, rep = observations
    n = len(e)
    info = {
        "condition": group_studies.case_hash(case),
        "n": n,
        "query": len(case.target),
        "censor": case.description["censor"],
        "selection_sd": float(e.std()),
        "min_arm": float(np.minimum(e, 1.0 - e).min()),
        "estimates": {},
    }
    for key, x in views.items():
        study = group_studies.fit_inputs(x, n, case, q["ot"])
        info["eligible"] = support(study)
        if not info["eligible"]:
            return info
        # Factual interface. Simulation labels stay outside this function call.
        fits, details = learner.predict(study, model)
        ex = Example(study, case.target, case.unit, {})
        fingerprint = metrics.fingerprint(ex)
        stats = {k: score(pred, ex, member) for k, pred in fits.items()}
        error = (
            0.0 if rep is None else compare(rep, fingerprint, stats["reference"], key)
        )
        info["estimates"][key] = {
            "features": fingerprint,
            "scores": stats,
            "details": details,
            "error": error,
        }
    return info


def validate(record, q, frozen):
    if record["labels"] != q or record["protocol"] != frozen:
        raise ValueError("stale study")
    result = record["result"]
    expected = set(VIEWS[q["panel"]]) if result["eligible"] else set()
    if set(result["estimates"]) != expected or not result["condition"]:
        raise ValueError("missing feature comparison")
    for z in result["estimates"].values():
        if set(z["scores"]) != set(learner.METHODS) or not z["error"] < 1.0e-7:
            raise ValueError("missing treatment estimator")
        ref = next(iter(z["scores"].values()))
        for d in z["scores"].values():
            if (
                not np.isfinite(list(d.values())).all()
                or d["local_n"] + d["others_n"] != result["query"]
                or not np.isclose(
                    d["dmse"] * result["query"], d["local_total"] + d["others_total"]
                )
            ):
                raise ValueError("invalid estimates")
            if any(
                d[k] != ref[k] for k in ("local_n", "others_n", "cvar", "tvar", "dvar")
            ):
                raise ValueError("inconsistent patients")


def run(a):
    start = monotonic()
    model = network.load(a.model)
    for i in a.indices:
        plans, views = patient_inputs(a, i)
        for q in identities(a.panel, i, a.outcomes):
            dest = path(a.out, q)
            args = generate(plans, q, a.work)
            if dest.exists():
                record = json.loads(dest.read_text())
                validate(record, q, a.frozen)
                if record["result"]["condition"] != group_studies.case_hash(args[0]):
                    raise ValueError("different conditions")
                continue
            item = {
                "protocol": a.frozen,
                "labels": q,
                "result": analyze(model, q, args, views),
            }
            validate(item, q, a.frozen)
            reader_eval.write(dest, item)
            print(
                i,
                q["ot"],
                q["family"],
                q["law"],
                q["step"],
                q["policy"],
                round(monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--panel", choices=tuple(COUNTS))
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=OUTCOMES)
    p.add_argument("--frozen")
    args = p.parse_args()
    if bool(args.indices) != bool(args.panel) or bool(args.panel) != bool(args.frozen):
        p.error("use --indices --panel and --frozen together")
    signature = protocol(args)
    if not args.frozen:
        print(signature)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.075)
        with device_subgroups.isolated_solver(args.device):
            run(args)
