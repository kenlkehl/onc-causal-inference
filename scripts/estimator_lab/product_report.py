"""Check every planned product-search trial and aggregate paired results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import extra_panel, metrics
from . import product_population as sim
from . import product_records as inputs
from . import product_trials as trial

SHIFTS = ("progression", "smooth", "offset", "mixed")
KEY = ["n", "view", "method"]


def category(law):
    if law in sim.MATCHED:
        return "matched"
    if law in SHIFTS:
        return "shifted"
    if law in ("zero", "constant"):
        return "constant"
    raise ValueError("unknown contrast")


def read(out, frozen, control=True):
    meta = json.loads((out / "protocol.json").read_text())
    if extra_panel.checksum(meta) != frozen or meta["reader"] != extra_panel.checksum(
        inputs.verify(out / "inputs")
    ):
        raise ValueError("different inputs")
    identity = {}
    rows = []
    for others in [False, True] if control else [False]:
        for n in inputs.CONTEXT:
            for view in trial.HYBRID if others else inputs.VIEWS:
                for i in range(trial.UNITS if others else sim.NUM):
                    path = trial.path(out, view, n, i, others)
                    data = json.loads(path.read_text())
                    verify = trial.header(frozen, view, n, i, others)
                    trial.validate(data, verify)
                    for law, row in data["items"].items():
                        k = (n, view, i, law)
                        if others and identity[k] != row["feature"]:
                            raise ValueError("hybrid saw different observations")
                        identity[k] = row["feature"]
                        for method, stats in row["stats"].items():
                            aux = row["details"].get(method, {})
                            rows.append(
                                {
                                    **row["labels"],
                                    "n": n,
                                    "view": view,
                                    "method": method,
                                    **stats,
                                    **aux,
                                    **row["alignment"],
                                    "category": category(law),
                                    "ot": "binary",
                                }
                            )
    frame = pd.DataFrame(rows)
    if (
        frame.duplicated([*KEY, "seed", "law"]).any()
        or frame.groupby(["seed", "law"])[
            ["dvar", "cvar", "tvar", "amplitude", "baseline"]
        ]
        .nunique()
        .max()
        .max()
        != 1
    ):
        raise ValueError("different target or repeated fit")
    return frame


def describe(frame, groups):
    return metrics.summary(frame, tuple(KEY + groups))


def boot_counts(seeds=4000):
    rng = np.random.default_rng(950017)
    result = np.zeros((seeds, sim.NUM))
    for j in range(len(sim.BANDS)):
        n = sim.NUM // len(sim.BANDS)
        result[:, j :: len(sim.BANDS)] = rng.multinomial(n, np.ones(n) / n, size=seeds)
    return result


def aggregate(block):
    values = block.copy()
    values["arms"] = 0.5 * (values.cmse + values.tmse)
    values["cal"] = 0.5 * (values.ccalsq + values.tcalsq)
    cols = ["dmse", "dave", "dcmse", "arms", "cal", "dvar"]
    grouped = values.groupby("seed")[cols].mean().sort_index()
    if (
        not np.array_equal(grouped.index, np.arange(sim.NUM))
        or block.groupby("seed").size().nunique() != 1
    ):
        raise ValueError("unpaired contrasts")
    return grouped.to_numpy()


def resample(frame, weights):
    m = weights @ aggregate(frame)
    x = m[:, :5]
    data = {
        k: 100.0 * np.sqrt(x[:, j])
        for j, k in enumerate(("cate", "avg", "within", "arm", "cal"))
    }
    if m[:, 5].min() > 1.0e-12:
        data["gain"] = 100.0 * (1.0 - m[:, 2] / m[:, 5])
    return data


def paired(data, by):
    mass = np.vstack([np.ones(sim.NUM), boot_counts()]) / sim.NUM
    rows = []
    alternatives = (
        ("soft", "raw"),
        ("soft", "same"),
        ("rank", "adjusted"),
        ("hard", "adjusted"),
        ("rotate", "adjusted"),
        ("record", "adjusted"),
    )
    for key, group in data.groupby(["n", by]):
        options = {(v, k): g for (v, k), g in group.groupby(["view", "method"])}
        proposed = resample(options["soft", "adjusted"], mass)
        for v, k in alternatives:
            reference = resample(options[v, k], mass)
            for metric, u in proposed.items():
                diff = u - reference[metric]
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                rows.append(
                    {
                        "n": key[0],
                        by: key[1],
                        "other_view": v,
                        "other_method": k,
                        "metric": metric,
                        "change": diff[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def summarize(out, frozen, folder, control=True):
    data = read(out, frozen, control)
    folder.mkdir(exist_ok=True, parents=True)

    def emit(name, frame):
        print(name, len(frame), flush=True)
        frame.to_csv(folder / (name + ".csv"), index=False)

    full = data[data.method != "hybrid"]
    for name, groups in (
        ("overall", []),
        ("setting", ["category"]),
        ("law", ["law"]),
        ("strength", ["law", "band"]),
    ):
        emit(name, describe(full, groups))
    mass = full.loc[full.method.isin(["raw", "adjusted"])]
    emit(
        "weights",
        mass.groupby([*KEY, "law", "band"], as_index=False)[
            ["prob0", "prob1", "prob2", "prob3", "scale", "clipped"]
        ].mean(),
    )
    common = full[
        (full.method == "adjusted")
        & (full.view != "rotate")
        & (full.n == max(inputs.CONTEXT))
        & (full.category == "matched")
    ]
    if common.rho2.isna().any():
        raise ValueError("missing measurement assessment")
    emit(
        "alignment",
        common.groupby(["law", "view"], as_index=False).agg(
            cases=("seed", "size"), average=("rho2", "mean"), median=("rho2", "median")
        ),
    )
    emit("paired", paired(full, "category"))
    emit("paired_law", paired(full, "law"))
    if control:
        sub = data[(data.seed < trial.UNITS) & (data.view.isin(trial.HYBRID))]
        emit("comparison", describe(sub, ["category"]))
        emit("control_law", describe(sub, ["law"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument("--search-only", action="store_true")
    a = p.parse_args()
    summarize(
        a.out,
        a.frozen,
        a.out / ("preliminary" if a.search_only else "summary"),
        control=not a.search_only,
    )
