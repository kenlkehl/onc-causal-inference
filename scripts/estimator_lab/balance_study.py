"""On the existing transport development suite, separate balance from sampling noise.

These estimates target treatment effects in context patients, not the external
query estimands in the original experiment. The regression, selection and weight
calculations receive only the observed study. No oracle enters the estimator.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import balancing

from . import transport_eval, transport_records, transport_trial
from .confirm_models import digest
from .extra_panel import checksum

READERS = ("structured", "both")
ESTIMATES = ("naive", "regression", "equal", "inverse", "balance", "tilt")
SCORING = ("ate", "arm", "covariates", "noise", "cross", "oriented")


def context_target(law, n, seed, endpoint, selected, sample):
    # Generate the exact same observation with the *same* context as its own
    # query sample. Used strictly in scoring after all blind estimates exist.
    mirror = replace(law, means=np.tile(law.means[:n], (2, 1)))
    duplicate = transport_trial.observe(mirror, n, seed, endpoint, selected)
    for key in ("a", "y", "event", "unit", "labels", "horizon"):
        np.testing.assert_equal(getattr(duplicate, key), getattr(sample, key))
    return duplicate.target


def score(estimate, arm, truth, unit, sign):
    """B is the residual imbalance under true conditional means.

    B can include training error and held-sample imbalance under randomization.
    The remainder also contains errors from censoring adjustment for RMST.
    """
    n = len(arm)
    group = np.column_stack((1.0 - arm, arm))
    if truth.shape != (n, 2) or not np.isfinite(truth).all() or unit <= 0:
        raise ValueError("wrong scoring records")
    weights = {**estimate.weights, "naive": group / group.sum(0)}
    values = {**estimate.levels, "naive": estimate.responses @ weights["naive"]}
    rows = []
    for method in ESTIMATES:
        w = weights[method]
        m = estimate.predictions if method != "naive" else np.zeros_like(truth)
        if (w < 0.0).any() or np.any(w[group == 0] != 0.0):
            raise ValueError("invalid factual weights")
        np.testing.assert_allclose(
            w.sum(0), 0.0 if method == "regression" else 1.0, atol=1.0e-8
        )
        target = truth.mean(0)
        imbalance = (m.mean(0) + (w * (truth - m)).sum(0) - target) / unit
        noise = (w * (estimate.responses[:, None] - truth)).sum(0) / unit
        error = (values[method] - target) / unit
        np.testing.assert_allclose(imbalance + noise, error, atol=1.0e-9)
        d, b, r = (float(v[1] - v[0]) for v in (error, imbalance, noise))
        stats = estimate.diagnostics
        detail = {}
        if method in ("balance", "inverse", "tilt", "equal"):
            for name in ("ess", "gap", "max"):
                detail[name] = float(
                    np.mean([stats[f"{method}_{a}_{name}"] for a in range(2)])
                )
        rows.append(
            {
                "method": method,
                "ate": d * d,
                "arm": float(np.mean(error**2)),
                "covariates": b * b,
                "noise": r * r,
                "cross": 2 * b * r,
                "oriented": b * sign,
                "signed": d,
                "total_oriented": d * sign,
                "bias0": float(error[0]),
                "bias1": float(error[1]),
                **detail,
            }
        )
    return rows


def evaluate(raw, n, inputs, seed, law, endpoint, selected):
    designed = transport_trial.make(raw, n, seed, law)
    observation = transport_trial.observe(designed, n, seed, endpoint, selected)
    methods = {}
    for key in READERS:
        study = transport_eval.factual(inputs[key], n, observation, endpoint)
        methods[key] = balancing.estimate(study)
    truth = context_target(designed, n, seed, endpoint, selected, observation)
    common = designed.labels["common"]
    rows = []
    for reader, estimate in methods.items():
        scores = score(
            estimate, observation.a, truth, observation.unit, designed.labels["sign"]
        )
        for result in scores:
            rows.append(
                {
                    "reader": reader,
                    "law": law,
                    "endpoint": endpoint,
                    "policy": observation.labels["assignment"],
                    "common": len(common),
                    "censor": observation.labels["censor"],
                    **result,
                }
            )
    return rows


def specification(a, groups):
    plan = transport_eval.protocol(a, groups)
    if plan != json.loads((a.home / "protocol.json").read_text()):
        raise ValueError("different underlying experiment")
    return {
        "transport": checksum(plan),
        "method": digest(Path(balancing.__file__)),
        "script": digest(Path(__file__)),
        "readers": list(READERS),
        "comparisons": list(ESTIMATES),
        "patients": "context",
        "analysis": "observed-transport-replay-1",
    }


def tasks():
    for law in transport_trial.LAWS:
        for endpoint in ENDPOINTS:
            for selected in (False, True):
                yield law, endpoint, selected


def summary(frame, group):
    tables = []
    for key, x in frame.groupby(group):
        row = dict(zip(group, key, strict=True))
        unit = 1.0 if row["endpoint"] == "continuous" else 100.0
        scores = x[list(SCORING)].mean()
        np.testing.assert_allclose(
            scores.ate, scores.covariates + scores.noise + scores.cross, atol=1.0e-9
        )
        for col in ("ate", "arm", "covariates", "noise"):
            row[col] = float(np.sqrt(scores[col]) * unit)
        for col in ("signed", "oriented", "total_oriented", "bias0", "bias1"):
            row[col] = float(x[col].mean() * unit)
        row["cross"] = float(scores.cross * unit**2)
        for col in ("gap", "ess", "max"):
            row[col] = float(x[col].mean())
        row["studies"] = len(x)
        tables.append(row)
    import pandas as pd

    return pd.DataFrame(tables)


def file(a, i, r):
    return a.out / f"part_{i}_{r}.json"


def validate(info, frozen, i, r):
    if (info["id"], info["cohort"], info["repeat"]) != (frozen, i, r):
        raise ValueError("wrong study block")
    fields = ("law", "endpoint", "policy", "reader", "method")
    expected = {
        (law, t, "selected" if s else "randomized", reader, m)
        for law, t, s in tasks()
        for reader in READERS
        for m in ESTIMATES
    }
    actual = {tuple(o[k] for k in fields) for o in info["cases"]}
    if len(info["cases"]) != len(expected) or actual != expected:
        raise ValueError("incomplete or duplicate conditions")
    return info


def report(a, groups):
    import pandas as pd

    data = []
    for i, group in enumerate(groups):
        for repeat in range(transport_eval.REPEATS):
            obj = validate(
                json.loads(file(a, i, repeat).read_text()), a.frozen, i, repeat
            )
            data.extend(
                {"population": group.family, "repeat": repeat, **x}
                for x in obj["cases"]
            )
    frame = pd.DataFrame(data)
    a.report.mkdir(exist_ok=True, parents=True)
    frame.to_csv(a.report / "cases.csv", index=False)
    pooled = ["endpoint", "reader", "policy", "method"]
    for category in (None, "population", "common", "censor"):
        keys = pooled + ([category] if category else [])
        summary(frame, keys).to_csv(
            a.report / ((category or "overall") + ".csv"), index=False
        )
    skip = []
    for group in groups:
        rest = frame[frame.population != group.family]
        skip.append(summary(rest, pooled).assign(omitted=group.family))
    pd.concat(skip).to_csv(a.report / "omit.csv", index=False)


def run(a):
    groups = transport_records.populations(a.root)
    spec = specification(a, groups)
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("record the plan first")
        if protocol.exists() and json.loads(protocol.read_text()) != spec:
            raise ValueError("target holds a different experiment")
        protocol.write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
        print(checksum(spec))
        return
    if checksum(spec) != a.frozen or json.loads(protocol.read_text()) != spec:
        raise ValueError("changed analysis or inputs")
    if a.report:
        return report(a, groups)
    if not a.indices:
        raise ValueError("expected cohort indices")
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    schema = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    identity = json.loads((a.home / "protocol.json").read_text())["representation"]
    start = time.monotonic()
    for i in a.indices:
        group = groups[i]
        inputs, _ = transport_eval.read(a, i, group, identity)
        raw = matrix[group.rows, :70]
        x = transport_eval.views(raw, schema, inputs, i)
        for r in a.repeats:
            target = file(a, i, r)
            if target.exists():
                validate(json.loads(target.read_text()), a.frozen, i, r)
                continue
            rows = []
            for law, t, s in tasks():
                rows += evaluate(raw, group.n, x, len(groups) * r + i, law, t, s)
                if len(rows) % (len(ESTIMATES) * len(READERS) * 6) == 0:
                    print(
                        i,
                        r,
                        law,
                        len(rows),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
            obj = {"id": a.frozen, "cohort": i, "repeat": r, "cases": rows}
            temp = target.with_suffix(".tmp")
            temp.write_text(
                json.dumps(
                    validate(obj, a.frozen, i, r), allow_nan=False, sort_keys=True
                )
                + "\n"
            )
            temp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument(
        "--repeats",
        nargs="+",
        type=int,
        choices=range(transport_eval.REPEATS),
        default=list(range(transport_eval.REPEATS)),
    )
    p.add_argument("--report", type=Path)
    run(p.parse_args())
