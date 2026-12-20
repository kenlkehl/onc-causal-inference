"""Estimate how patient-level and study-level errors change with the assignment rule.

Scoring only. For each outcome mechanism keep both estimates under each policy
or omit the complete block. Each cross product uses independent replications.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import extra_panel, reader_eval, reader_outputs, reader_summary
from . import reader_replication as rep
from . import reader_trials as sim
from .reader_holdout import NAMES, QUERY

TAGS = ("cohort", "law", "repeat", "ot", "size", "censor")
FIELDS = (
    "random_mse",
    "selected_mse",
    "random_systematic",
    "shift_systematic",
    "reinforcement",
    "random_variance",
    "selected_variance",
    "shift_mse",
    "shift_variance",
)


def attribute(random, selected):
    """Two independent rows of standardized errors on the same targets."""
    a = np.asarray(random, dtype=float)
    b = np.asarray(selected, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[0] != 2
        or not a.size
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("need two finite and paired repetitions per policy")
    d = b - a
    result = {
        "random_mse": (a * a).mean(),
        "selected_mse": (b * b).mean(),
        "random_systematic": (a[0] * a[1]).mean(),
        "shift_systematic": (d[0] * d[1]).mean(),
        "reinforcement": (a[0] * d[1] + a[1] * d[0]).mean(),
        "random_variance": ((a[0] - a[1]) ** 2).mean() / 2,
        "selected_variance": ((b[0] - b[1]) ** 2).mean() / 2,
        "shift_mse": (d * d).mean(),
        "shift_variance": ((d[0] - d[1]) ** 2).mean() / 2,
    }
    base = result["random_systematic"]
    shift = result["shift_systematic"]
    check = [
        base + result["random_variance"],
        base + shift + result["reinforcement"] + result["selected_variance"],
        shift + result["shift_variance"],
    ]
    if not np.allclose(
        check,
        [result["random_mse"], result["selected_mse"], result["shift_mse"]],
        rtol=1.0e-9,
        atol=1.0e-11,
    ):
        raise ValueError("inconsistent error decomposition")
    return result


def decompose(random, selected):
    """Use a common contrast of paired treatment means before center/average."""
    a, b = (np.asarray(x, dtype=float) for x in (random, selected))
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 2:
        raise ValueError("need control and treated responses")
    for k, v in (
        ("c", lambda x: x[:, :, 0]),
        ("t", lambda x: x[:, :, 1]),
        ("d", lambda x: x[:, :, 1] - x[:, :, 0]),
    ):
        x, y = v(a), v(b)
        u, w = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        all_rows = attribute(x, y)
        mean = attribute(u, w)
        centered = attribute(x - u, y - w)
        if any(
            not np.isclose(
                all_rows[name], mean[name] + centered[name], rtol=1.0e-9, atol=1.0e-11
            )
            for name in FIELDS
        ):
            raise ValueError("inconsistent centering")
        for part, values in (
            ("patient", all_rows),
            ("mean", mean),
            ("within", centered),
        ):
            yield {"channel": k, "part": part, **values}


def pair(a, protocol, plan, record):
    first, second, cohort, _, x, y = record
    if (
        not np.array_equal(x.target, y.target)
        or x.unit != y.unit
        or x.horizon != y.horizon
        or x.unit <= 0
    ):
        raise ValueError("different targets in repeated study")
    labels = {**x.description, "cohort": cohort}
    keys = {k: labels[k] for k in (*TAGS, "policy", "horizon")}
    if any(keys[k] != y.description[k] for k in keys if k != "cohort"):
        raise ValueError("different design in repeated study")
    old = rep.check(
        first,
        rep.stamp(a.frozen, cohort, x),
        [*protocol["plan"]["methods"], *reader_eval.BASELINES],
    )
    new = rep.check(second, rep.stamp(a.replication, cohort, y), plan["readers"])
    flags = tuple(bool(d["spec"]["labels"]["supported"]) for d in (old, new))
    errors = {}
    if all(flags):
        for reader in plan["readers"]:
            original = (
                protocol["secondary"]["methods"] if reader != "means" else ["reference"]
            )
            extra = keys["ot"] == "rmst" and reader == plan["followup"]
            alternate = ["reference", *(plan["alternates"] if extra else [])]
            p = reader_outputs.read(
                first, reader, old["forecasts"][reader], QUERY, original
            )["reference"]
            q = reader_outputs.read(
                second, reader, new["forecasts"][reader], QUERY, alternate
            )["reference"]
            errors[reader] = (np.stack((p, q)) - x.target) / x.unit
    return keys, flags, errors, x.target, x.unit


def matched(left, right, readers):
    k, u, x, t, h = left
    j, v, y, s, g = right
    labels = {a: k[a] for a in TAGS}
    if (
        k["policy"] != "random"
        or j["policy"] != "observed"
        or any(k[a] != j[a] for a in (*TAGS, "horizon"))
        or h != g
        or not np.array_equal(t, s)
        or len(u) != 2
        or len(v) != 2
    ):
        raise ValueError("need a paired policy comparison")
    keep = all(u) and all(v)
    support = {
        **labels,
        "r1": int(u[0]),
        "r2": int(u[1]),
        "s1": int(v[0]),
        "s2": int(v[1]),
        "both": int(keep),
    }
    rows = []
    if keep:
        if set(x) != set(readers) or set(y) != set(readers):
            raise ValueError("missing forecasts")
        for method in readers:
            for row in decompose(x[method], y[method]):
                rows.append({**labels, "method": method, **row})
    return support, rows


def collect(a, protocol, samples, plan):
    if tuple(sim.POLICIES) != ("random", "observed"):
        raise ValueError("unexpected policy order")
    coverage = []
    results = []
    stream = iter(rep.designs(a, samples))
    for site, r, law, ot in product(NAMES, range(sim.REPEATS), sim.LAWS, sim.ENDPOINTS):
        x, y = [pair(a, protocol, plan, next(stream)) for _ in range(2)]
        info, rows = matched(x, y, plan["readers"])
        if tuple(info[k] for k in ("cohort", "repeat", "law", "ot")) != (
            site,
            r,
            law,
            ot,
        ):
            raise ValueError("unexpected design order")
        coverage.append(info)
        results.extend(rows)
    if next(stream, None) is not None:
        raise ValueError("unexpected design")
    return pd.DataFrame(coverage), pd.DataFrame(results)


def summarize(df, fields):
    keys = ["ot", "method", "channel", "part", *fields]
    grouped = df.groupby(keys, sort=True)
    table = grouped[list(FIELDS)].mean()
    scale = np.where(table.index.get_level_values("ot") == "continuous", 1.0, 1.0e4)
    table = table.mul(scale, axis=0)
    table.insert(0, "cases", grouped.size())
    table["random_rmse"] = np.sqrt(table.random_mse)
    table["selected_rmse"] = np.sqrt(table.selected_mse)
    return table.reset_index()


def score(a):
    protocol, samples = reader_eval.check(a)
    plan = rep.settings(a, protocol)
    path = a.out / "replicate/protocol.json"
    if (
        extra_panel.checksum(plan) != a.replication
        or json.loads(path.read_text()) != plan
    ):
        raise ValueError("missing or different repeated trial plan")
    support, df = collect(a, protocol, samples, plan)
    for label, select in (("", lambda x: x), ("eligible", reader_summary.eligible)):
        root = a.out / "replicate/summary" / label
        root.mkdir(exist_ok=True, parents=True)
        counts = select(support)
        use = select(df)
        if len(use) != int(counts.both.sum()) * len(plan["readers"]) * 9:
            raise ValueError("missing rows")
        counts.to_csv(root / "shift_support.csv", index=False)
        for name, terms in (
            ("overall", []),
            ("site", ["cohort"]),
            ("law", ["law"]),
            ("censor", ["censor"]),
        ):
            summarize(use, terms).to_csv(root / f"shift_{name}.csv", index=False)
        print(
            label or "all", int(counts.both.sum()), "of", len(counts), "complete blocks"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--replication", required=True)
    p.add_argument("--inputs", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument(
        "--compare-weights", type=Path, default=Path("lab/reader_work/calibration")
    )
    p.add_argument("--group-device", choices=("cpu", "cuda"), default="cuda")
    p.set_defaults(
        retain_predictions=True,
        indices=list(range(len(NAMES))),
        repeats=list(range(sim.REPEATS)),
    )
    score(p.parse_args())
