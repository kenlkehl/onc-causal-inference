"""Evaluate ordering and calibration limits after a frozen study is complete.

The study forecasts have already been written. This code cannot make a
forecast, edit patient predictions or export a fitted calibration function.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import ordering_metrics as order
from . import reader_eval as study
from . import reader_outputs as stored
from . import reader_summary as summaries
from . import reader_trials as sim
from .reader_diagnostics import decisions

TABLES = {
    "overall": [],
    "population": ["cohort"],
    "law": ["law"],
    "policy": ["policy"],
    "strength": ["size"],
    "variation": ["variable"],
}
FIELDS = {
    "err": "mse",
    "level": "ave",
    "pred_var": "pvar",
    "real_var": "var",
    "cross": "cov",
}


def checked(forecast, target, values, unit, ot):
    if (
        ot not in sim.ENDPOINTS
        or unit <= 0
        or forecast.shape != target.shape
        or target.shape[1:] != (2,)
    ):
        raise ValueError("unknown endpoint, units or patients")
    scale = 1.0 if ot == "continuous" else 100.0
    for k in "ctd":
        if k == "d":
            x = forecast[:, 1] - forecast[:, 0]
            y = target[:, 1] - target[:, 0]
        else:
            j = 0 if k == "c" else 1
            x, y = forecast[:, j], target[:, j]
        stats = order.measure(x / unit * scale, y / unit * scale, effect=k == "d")
        for field, name in FIELDS.items():
            if not np.isclose(
                stats[field], values[k + name] * scale**2, rtol=1e-8, atol=1e-9
            ):
                raise ValueError("does not recover primary analysis")
        if k == "d":
            policy = decisions(x / unit, y / unit)
            for field, original in (("loss", "regret"), ("opportunity", "headroom")):
                if not np.isclose(
                    stats[field], policy[original] * scale, rtol=1e-8, atol=1e-9
                ):
                    raise ValueError("threshold exercise failed earlier regret check")
        yield {"target": k, **stats}


def scoring(a, protocol, source):
    # Checks all readers, support conditions, study identities and forecasts
    # before computing any ranking statistics.
    _, primary = summaries.score_frame(a, protocol, study.path_for)
    clinical = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    rows = []
    for i, (label, ids, _) in enumerate(source):
        ranks = sim.ranks(clinical[ids], protocol["n"])
        for rep, law in product(range(sim.REPEATS), sim.LAWS):
            design = sim.mechanism(ranks, protocol["n"], i, law, rep)
            for ot, policy in product(sim.ENDPOINTS, sim.POLICIES):
                path = study.path_for(a, i, rep, law, policy, ot)
                data = json.loads(path.read_text())
                observed = sim.observe(design, ot, policy)
                expected = {
                    "cohort": label,
                    "digest": study.study_id(observed),
                    "oracle": study.oracle_id(observed),
                    "frozen": a.frozen,
                    "labels": {
                        **observed.description,
                        "supported": study.supported(observed),
                    },
                }
                if expected != data["spec"]:
                    raise ValueError("changed study")
                fields = expected["labels"]
                for reader, values in data["scores"].items():
                    with np.load(
                        stored.name_for(path, reader), allow_pickle=False
                    ) as f:
                        forecast = f["reference"]
                    for stats in checked(
                        forecast, observed.target, values, observed.unit, ot
                    ):
                        rows.append(
                            {
                                "cohort": label,
                                "law": law,
                                "repeat": rep,
                                "ot": ot,
                                "policy": policy,
                                "variable": int(fields["variation"] >= 1e-7),
                                "size": fields["size"],
                                "method": reader,
                                **stats,
                            }
                        )
            print(label, rep, law, len(rows), flush=True)
    result = pd.DataFrame(rows)
    keys = ["cohort", "law", "repeat", "ot", "policy", "method", "target"]
    if result.duplicated(keys).any() or len(result) != 3 * len(primary):
        raise ValueError("incomplete replay")
    return result


def table(frame, by):
    groups = ["ot", "method", "target", *by]
    rows = []
    for values, part in frame.groupby(groups, dropna=False):
        agg = part.mean(numeric_only=True)
        row = dict(zip(groups, values, strict=True))
        rows.append({**row, "cases": len(part), **order.summary(agg)})
    return pd.DataFrame(rows)


def export(result, report):
    for sub, path in (
        (result, report),
        (summaries.eligible(result), report / "eligible"),
    ):
        root = path / "order"
        root.mkdir(exist_ok=True, parents=True)
        for name, columns in TABLES.items():
            summary = table(sub, columns)
            if name == "overall":
                ref = pd.read_csv(path / "overall.csv").set_index(["ot", "method"])
                for r in summary.itertuples():
                    base = ref.loc[(r.ot, r.method)]
                    key = {"d": "cate", "c": "cerr", "t": "terr"}[r.target]
                    if base.cases != r.cases or not np.isclose(
                        r.error, base[key], rtol=1e-8, atol=1e-9
                    ):
                        raise ValueError("inconsistent primary table")
                    if r.target == "d" and not np.isclose(
                        r.average_error, base.avg, rtol=1e-8, atol=1e-9
                    ):
                        raise ValueError("inconsistent effect means")
            summary.to_csv(root / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--inputs", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--compare-weights", type=Path, default=Path("lab/reader_work/calibration")
    )
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    # Match the hash of the frozen design. Scoring runs on the CPU.
    p.set_defaults(group_device="cuda", retain_predictions=True)
    a = p.parse_args()
    a.plan = a.out / "plan.json"
    a.report = a.out / "summary"
    if not (a.report / "eligible/overall.csv").exists():
        p.error("finish the primary summaries first")
    spec, patients = study.check(a)
    result = scoring(a, spec, patients)
    export(result, a.report)
