"""Summarize the development tradeoffs before freezing the new comparison.

All component fits are fixed. Study-level effects can be used here to
choose designs, never as input to training or an individual predictor.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import summary

PANELS = {
    "clinical": (24, 576, {"table": None}),
    "cancel": (24, 72, {"confounding": None}),
    "clean": (6, 450, {"notes": "large+pairs+visits", "combined": "large+pairs+visits+table"}),
    "trajectory": (32, 288, {"time": "temporal"}),
    "hard": (12, 648, {"distributed": None}),
}
METHODS = {
    "full": "robust_16384_6144_or100_0_0",
    "lighter": "robust_16384_6144_or80_0_0",
    "width": "robust_16384_6144_wor100_0_0",
    "unconditional": "robust_16384_6144_r100_0_0",
    "unrestricted": "robust_16384_6144",
    "broad": "gate_16384",
    "intermediate": "robust_8192_2048_or100_0_0",
    "early": "robust_2048_512_r100_0_0",
    "common": "common",
    "unadjusted": "unadjusted",
}
SCORES = ("cate", "avg", "cerr", "terr")


def gather(root, tag):
    records = []
    for panel, (blocks, total, views) in PANELS.items():
        rows = []
        directory = root / (panel + "_b" + tag)
        for k in range(blocks):
            with (directory / f"block_{k}.jsonl").open() as file:
                rows.extend(json.loads(line) for line in file)
        if len(rows) != total or len({v["sha"] for v in rows}) != total:
            raise ValueError(f"unexpected number of studies for {panel}")
        for name, view in views.items():
            for row in rows:
                if view is not None and row["labels"]["view"] != view:
                    continue
                for label, key in METHODS.items():
                    records.append(
                        dict(
                            panel=name,
                            ot=row["labels"]["ot"],
                            method=label,
                            law=row["labels"]["law"],
                            supported=row["supported"],
                            sha=row["sha"],
                            **row["scores"][key],
                        )
                    )
    return pd.DataFrame(records)


def compare(result):
    metrics = list(SCORES) + ["cal"]
    cols = ["panel", "ot"]
    ratio = result.copy().set_index(cols)
    reference = ratio[ratio.method == "intermediate"][metrics]
    if (reference <= 0).any().any():
        raise ValueError("reference cannot have zero error")
    ratio[metrics] = ratio[metrics] / reference.reindex(ratio.index)
    ratio["index"] = np.exp(np.log(ratio[list(SCORES)]).mean(axis=1))
    avg = ratio.groupby("method")[metrics + ["index"]].agg(lambda x: np.exp(np.log(x).mean()))
    avg["worst_index"] = ratio.groupby("method")["index"].max()
    return ratio.reset_index(), avg


def run(a):
    data = gather(a.root, a.tag)
    good = data[data.supported]
    keys = ["panel", "ot", "method"]
    values = summary(good, keys)
    ratio, reference = compare(values)
    null = summary(good[good.dvar < 1e-14], keys)
    a.out.mkdir(exist_ok=False, parents=True)
    for name, df in (
        ("values", values),
        ("ratio", ratio),
        ("null", null),
        ("allocation", data.groupby([*keys, "supported"]).size().rename("count").reset_index()),
        ("average", reference.reset_index()),
    ):
        df.to_csv(a.out / (name + ".csv"), index=False)
    print(reference.round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("lab"))
    p.add_argument("--tag", default="full")
    p.add_argument("--out", type=Path, default=Path("lab/choice"))
    run(p.parse_args())
