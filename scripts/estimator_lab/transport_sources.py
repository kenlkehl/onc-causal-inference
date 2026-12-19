"""Post-hoc scoring by availability of patient reports in the simulator.

This analysis receives completed predictions only in the form of aggregate
study errors. Source categories are invisible to every learned model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics


def classify(data, names):
    out = data.loc[data.origin == "external"].copy()
    if (
        len(names) != 70
        or len(set(names)) != 70
        or set(out.assignment) != {"selected", "randomized"}
    ):
        raise ValueError("invalid field list or assignment policies")

    def reported(ix):
        idx = json.loads(ix)
        if not all(isinstance(i, int) and 0 <= i < len(names) for i in idx):
            raise ValueError("unknown column")
        return any(
            names[i].startswith("pro_") or names[i] == "has_pro_modality" for i in idx
        )

    for key in ("common", "modifiers"):
        out["report_" + key] = out[key].map(reported)
    return out


def standardized(g):
    """Match the law distribution of the group with a report-based modifier."""
    f = g.loc[g.order > 0]
    strata = ["report_modifiers", "ot", "method", "law"]
    keys = ["report_modifiers", "ot", "method"]
    counts = f.groupby(strata).size()
    laws = sorted(f.law.unique())
    if not f.groupby(keys).law.nunique().eq(len(laws)).all():
        raise ValueError("no comparison in a mechanism stratum")
    rows = []
    for k, x in f.groupby(keys):
        ref = counts[True, k[1], k[2]].reindex(laws)
        cols = ["dmse", "dave", "dcmse", "dvar", "cmse", "tmse"]
        group = x.groupby("law")[cols].mean().reindex(laws)
        q = group.T @ (ref / ref.sum())
        unit = 1 if k[1] == "continuous" else 100
        rows.append(
            {
                **dict(zip(keys, k, strict=True)),
                "cate": unit * np.sqrt(q.dmse),
                "avg": unit * np.sqrt(q.dave),
                "gain": 100 * (1 - q.dcmse / q.dvar),
                "arm": unit * np.sqrt((q.cmse + q.tmse) * 0.5),
            }
        )
    return pd.DataFrame(rows)


def residual(g):
    """Orient paired shifts by the sign of the shared coefficient."""
    key = ["family", "rep", "law", "ot", "method", "sign", "report_common"]
    d = g.pivot(index=key, columns="assignment", values="dbias").reset_index()
    if d.isna().any().any() or not d.sign.isin([-1, 1]).all():
        raise ValueError("missing policy or invalid orientation")
    d["aligned"] = (
        d.sign * (d.selected - d.randomized) * np.where(d.ot == "continuous", 1, 100)
    )
    rows = []
    for s, h in d.groupby(["report_common", "ot", "method"]):
        omit = [h.loc[h.family != k, "aligned"].mean() for k in h.family.unique()]
        rows.append(
            {
                "uses_report": s[0],
                "ot": s[1],
                "method": s[2],
                "pairs": len(h),
                "aligned": h.aligned.mean(),
                "low": min(omit),
                "high": max(omit),
            }
        )
    return pd.DataFrame(rows)


def execute(a):
    data = pd.read_csv(a.scores)
    names = json.loads(a.manifest.read_text())["documented_columns"][:70]
    target = classify(data, names)
    if len(target) != 4608 or target.family.nunique() != 6:
        raise ValueError("not the full external experiment")
    shifted = residual(target)
    matched = standardized(target)
    d = target.loc[target.order > 0]
    a.out.mkdir(exist_ok=False, parents=True)
    metrics.summary(d, ["report_modifiers", "ot", "method"]).to_csv(
        a.out / "overall.csv", index=False
    )
    metrics.summary(d, ["report_modifiers", "order", "ot", "method"]).to_csv(
        a.out / "orders.csv", index=False
    )
    metrics.summary(target, ["report_common", "assignment", "ot", "method"]).to_csv(
        a.out / "shared.csv", index=False
    )
    shifted.to_csv(a.out / "aligned.csv", index=False)
    matched.to_csv(a.out / "matched.csv", index=False)
    h = d.drop_duplicates(["family", "rep", "law"])
    pd.crosstab(h.law, h.report_modifiers).to_csv(a.out / "composition.csv")
    print("distinct varying designs", len(h), int(h.report_modifiers.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--scores", type=Path, default=Path("lab/transport/summary/cases.csv")
    )
    p.add_argument(
        "--manifest", type=Path, default=Path("lab/rich_arrays/manifest.json")
    )
    execute(p.parse_args())
