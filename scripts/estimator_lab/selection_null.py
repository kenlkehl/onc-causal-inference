"""Decompose the large false continuous effects in a completed null comparison.

No model or feature weights are learned from simulator labels. Both the
variance decomposition and the residual audit follow the frozen fits.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab import adaptive, adjustment, network

from . import (
    device_subgroups,
    extra_panel,
    group_design,
    metrics,
    reader_eval,
)
from . import (
    group_studies as trial,
)
from .confirm_models import digest
from .development import Example
from .history import DEVELOP

VIEWS = ("amount", "table")
POLICIES = ("random", "observed")


def reference(a):
    path = a.work / "group_clinical/protocol.json"
    info = json.loads(path.read_text())
    if (
        info["panel"] != "clinical"
        or info["model"] != digest(a.model)
        or info["views_clinical"] != trial.VIEWS
    ):
        raise ValueError("different reference model or patient data")
    return info


def trees(s):
    """A fixed comparator for held-fold assignment and outcome errors."""
    e, m = (np.empty(s.n) for _ in range(2))
    options = {
        "max_iter": 80,
        "max_leaf_nodes": 7,
        "learning_rate": 0.08,
        "min_samples_leaf": 25,
        "l2_regularization": 4.0,
        "early_stopping": False,
        "random_state": 21,
    }
    for train, test in StratifiedKFold(3, shuffle=True, random_state=5012).split(
        s.x, s.a
    ):
        x = s.x[train]
        e[test] = (
            HistGradientBoostingClassifier(**options)
            .fit(x, s.a[train])
            .predict_proba(s.x[test])[:, 1]
        )
        m[test] = (
            HistGradientBoostingRegressor(**options)
            .fit(x, s.y[train])
            .predict(s.x[test])
        )
    return e.clip(0.035, 0.965), m


def estimates(s, model):
    """Reproduce the frozen hybrid and unpack its learned mixture."""
    if s.outcome != "continuous":
        raise ValueError("expected continuous observations")
    bank = adaptive.candidates(s)
    weights = network.channel_weights(bank.features, model)
    arms = network.combine(s, bank, weights)
    tau = arms[:, 1] - arms[:, 0]
    individual = bank.output[:, 1] - bank.output[:, 0]
    centered = individual - individual.mean(0)
    np.testing.assert_allclose(centered @ weights[3], tau - tau.mean(), atol=1e-9)
    adj = adjustment.crossfit(s, s.y)
    nuisance = {"original": (adj.assignment, adj.response), "trees": trees(s)}
    return arms, weights, centered, nuisance


def components(arms, weights, centered, unit):
    """Euler allocation of variance. Contributions can be negative."""
    tau = np.diff(arms, axis=1).ravel() / unit
    total = tau.var()
    effect = centered / unit
    cov = (tau - tau.mean()) @ effect / len(tau)
    shares = weights[3] * cov
    if not np.isclose(shares.sum(), total, rtol=1.0e-8, atol=1.0e-10):
        raise ArithmeticError("variation does not decompose")
    return [
        {
            "method": name,
            "weight": weights[3, j],
            "own": float(np.mean(effect[:, j] ** 2)),
            "contribution": shares[j],
            "total": total,
        }
        for j, name in enumerate(adaptive.NAMES)
    ]


def partition(z, member):
    """Project onto the two group means, using a label only during scoring."""
    if member.dtype != np.bool_ or not member.any() or member.all():
        raise ValueError("expect an observable group with a complement")
    inside = z[member].mean()
    outside = z[~member].mean()
    fraction = member.mean()
    return {
        "variance": z.var(),
        "location": z.mean() ** 2,
        "inside": np.mean(z[member] ** 2),
        "outside": np.mean(z[~member] ** 2),
        "between": fraction * (1 - fraction) * (inside - outside) ** 2,
    }


def leakage(s, truth, prob, unit, estimated, member):
    """Nuisance-product component of a residual regression under a true null."""
    out = []
    for name, (e, m) in estimated.items():
        if e.shape != (s.n,) or m.shape != (s.n,):
            raise ValueError("different patients")
        r = prob - e
        u = (truth - m) / unit
        variance = prob * (1 - prob) + r**2
        expected = r * u
        actual = (s.a - e) * (s.y - m) / unit
        for key, keep in (
            ("all", np.ones(s.n, bool)),
            ("group", member),
            ("others", ~member),
        ):
            product = expected[keep].mean()
            den = variance[keep].mean()
            value = actual[keep].mean()
            out.append(
                {
                    "nuisance": name,
                    "subset": key,
                    "rate": keep.mean(),
                    "assignment": np.mean(r[keep] ** 2),
                    "response": np.mean(u[keep] ** 2),
                    "expected_square": (product / den) ** 2,
                    "actual_square": (value / den) ** 2,
                    "quantity": np.mean(expected[keep] ** 2),
                    "denominator": den,
                }
            )
    return out


def analyze(a, spec, model, index, src, plan, views, policy):
    # Replay the selected trial. Both policies use the identical true null,
    # outcome noise and prognosis for every context patient.
    site = DEVELOP[index]
    info = {
        "site": site,
        "source": src,
        "ot": "continuous",
        "step": "zero",
        "law": "zero",
        "policy": policy,
    }
    case, e = group_design.observe(plan, "zero", "zero", "continuous", policy)
    path = (
        a.work
        / "group_clinical/device/conditions"
        / site
        / src
        / "continuous"
        / f"zero-zero-{policy}.json"
    )
    old = json.loads(path.read_text())
    if old["header"]["labels"] != info or old["header"]["case"] != trial.case_hash(
        case
    ):
        raise ValueError("different observations")
    targets = {r["view"]: r for r in old["fits"][0]["reports"]}
    report = {}
    for name in VIEWS:
        s = trial.fit_inputs(views[name], plan.n, case, "continuous")
        arms, w, delta, nuisance = estimates(s, model)
        ex = Example(s, case.target, case.unit, {})
        if metrics.fingerprint(ex) != targets[name]["features"]:
            raise ValueError("different observations and forecasts")
        prior = targets[name]["scores"]["reference"]
        scores = metrics.score(arms, ex)
        max_error = max(abs(prior[k] - v) for k, v in scores.items())
        if not max_error <= 1.0e-7:
            raise ValueError("different prediction statistics")
        means, unit = group_design.risks(plan, "zero", "zero", "continuous")
        if not np.array_equal(means[:, 0], means[:, 1]) or unit != case.unit:
            raise ValueError("not a null")
        member = plan.levels["two"].astype(bool)
        report[name] = {
            "error": max_error,
            "components": components(arms, w, delta, case.unit),
            "partition": partition(
                np.diff(arms, axis=1).ravel() / case.unit, member[plan.n :]
            ),
            "nuisance": leakage(
                s, means[: plan.n, 0], e, unit, nuisance, member[: plan.n]
            ),
        }
    return {
        "reference": extra_panel.checksum(spec),
        "source": digest(path),
        "labels": info,
        "results": report,
    }


def run(a):
    start = monotonic()
    spec = reference(a)
    model = network.load(a.model)
    for i in a.indices:
        x, n, views = trial.load(a, i, spec)
        for src in group_design.SOURCES:
            plan = group_design.design(x, n, i, src, True)
            for policy in POLICIES:
                dest = a.out / "cases" / f"{i}_{src}_{policy}.json"
                if dest.exists():
                    continue
                result = analyze(a, spec, model, i, src, plan, views, policy)
                reader_eval.write(dest, result)
                print(i, src, policy, round(monotonic() - start, 1), flush=True)


def report(a):
    base = extra_panel.checksum(reference(a))
    entries = {k: [] for k in ("components", "partition", "nuisance")}
    for i, site in enumerate(DEVELOP):
        for src in group_design.SOURCES:
            for policy in POLICIES:
                item = json.loads(
                    (a.out / "cases" / f"{i}_{src}_{policy}.json").read_text()
                )
                path = (
                    a.work
                    / "group_clinical/device/conditions"
                    / site
                    / src
                    / "continuous"
                    / f"zero-zero-{policy}.json"
                )
                if (
                    item["reference"] != base
                    or item["source"] != digest(path)
                    or item["labels"]
                    != {
                        "site": site,
                        "source": src,
                        "ot": "continuous",
                        "step": "zero",
                        "law": "zero",
                        "policy": policy,
                    }
                    or set(item["results"]) != set(VIEWS)
                ):
                    raise ValueError("different input study")
                for view, payload in item["results"].items():
                    ids = {"site": site, "source": src, "policy": policy, "view": view}
                    for kind, rows in entries.items():
                        part = payload[kind]
                        terms = (
                            [{**part, "error": payload["error"]}]
                            if kind == "partition"
                            else part
                        )
                        rows.extend({**ids, **v} for v in terms)
    folder = a.out / "summary"
    folder.mkdir(exist_ok=True, parents=True)
    for k, rows in entries.items():
        frame = pd.DataFrame(rows).rename(
            columns={"assignment": "assignment_mse", "response": "response_mse"}
        )
        unique = ["policy", "view"] + {
            "components": ["method"],
            "partition": [],
            "nuisance": ["nuisance", "subset"],
        }[k]
        if (
            frame.duplicated(unique + ["site", "source"]).any()
            or frame.groupby(unique).size().min() != 12
        ):
            raise ValueError("incomplete analysis")
        frame.to_csv(folder / (k + ".csv"), index=False)
        print(k, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--report", action="store_true")
    p.set_defaults(panel="clinical")
    args = p.parse_args()
    if bool(args.indices) == args.report:
        p.error("select populations or the complete report")
    if args.report:
        report(args)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.08)
        with device_subgroups.isolated_solver(args.device):
            run(args)
