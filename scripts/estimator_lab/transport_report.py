"""Paired summaries of the externally frozen comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .transport_eval import METHODS, REPEATS, TASKS, validated


def by(a, keys):
    return metrics.summary(a, ["origin", "ot", *keys, "method"])


def sensitivity(df):
    """Keep endpoints separate and paired within families. No row-wise bootstrap."""
    rows = []
    for (origin, ot), d in df.groupby(["origin", "ot"]):
        ids = sorted(set(d.index_family))
        if len(ids) != 6:
            raise ValueError("incomplete families")
        f = by(d, ["index_family"]).set_index(["method", "index_family"])
        cuts = pd.concat([by(d[d.index_family != i], []).assign(omitted=i) for i in ids]).set_index(
            ["method", "omitted"]
        )
        for alt in ("large", "numeric", "routine", "structured", "all_inputs"):
            for metric in ("cate", "avg", "arm", "cal", "cerr", "terr", "ccal", "tcal"):
                pairs = f.loc["both", metric] - f.loc[alt, metric]
                changes = cuts.loc["both", metric] - cuts.loc[alt, metric]
                rows.append(
                    {
                        "ot": ot,
                        "origin": origin,
                        "comparison": alt,
                        "metric": metric,
                        "improved": int((pairs < 0).sum()),
                        "minimum": float(changes.min()),
                        "maximum": float(changes.max()),
                    }
                )
    return pd.DataFrame(rows)


def summarize(a, groups):
    rows = []
    designs = []
    for i, s in enumerate(groups):
        for rep in range(REPEATS):
            results = validated(
                json.loads((a.home / f"block_{i}_{rep}.json").read_text()), a.frozen, i, rep
            )
            for case in results["cases"]:
                common = {
                    "index_family": i,
                    "family": s.family,
                    "rep": rep,
                    "n": s.n,
                    **case["sample"],
                    **case["design"],
                }
                designs.append(common)
                for v in case["values"]:
                    rows.append({**common, **v})
    if len(rows) != 2 * len(METHODS) * TASKS * REPEATS * len(groups):
        raise ValueError("unexpected number of results")
    directory = Path(a.report)
    directory.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(directory / "cases.csv", index=False)
    pd.DataFrame(designs).to_csv(directory / "designs.csv", index=False)
    for name, keys in (
        ("overall", []),
        ("law", ["law"]),
        ("order", ["order"]),
        ("family", ["family"]),
        ("assignment", ["assignment"]),
        ("by_order", ["order", "assignment"]),
        ("by_law", ["law", "assignment"]),
    ):
        by(data, keys).to_csv(directory / (name + ".csv"), index=False)
    sensitivity(data).to_csv(directory / "sensitivity.csv", index=False)
    rmst = data[data.ot == "rmst"]
    by(rmst, ["censor", "assignment"]).to_csv(directory / "followup.csv", index=False)
    unit = rmst.groupby(["origin", "method"])[[k for k in rmst if k.endswith("_days2")]].mean()
    np.sqrt(unit).rename(columns=lambda k: k.removesuffix("2")).to_csv(directory / "days.csv")
    print(a.frozen, len(groups), len(designs), len(rows), flush=True)
