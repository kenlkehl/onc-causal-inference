"""Describe the cost of extra covariates on exactly the same public patients.

Read the published width_check CSV and write one row per shape and draw.
No estimator imports. A missing release leaves the four-way comparison blank.
"""

from __future__ import annotations

import csv
import sys
from itertools import product
from pathlib import Path

FAMILIES = ("dense", "product", "sparse", "zero")
METHODS = ("reference", "candidate")
WIDTHS = (18, 178)
DRAWS = range(3000, 3008)
METRICS = ("abs_ate", "pehe", "centered_pehe", "prop_rmse", "arm_rmse")


def compare_widths(rows):
    index = {}
    for row in rows:
        family, width = row["law"].rsplit("_", 1)
        key = family, int(row["draw"]), row["method"], int(width)
        if (
            row["family"] != family
            or key in index
            or row["group"] != "width_check"
            or row["joint_eligible"] not in ("True", "False")
        ):
            raise ValueError("Changed width roster")
        index[key] = row
    if set(index) != set(product(FAMILIES, DRAWS, METHODS, WIDTHS)):
        raise ValueError("Incomplete width study")
    for family, draw in product(FAMILIES, DRAWS):
        matched = {
            (m, w): index[family, draw, m, w] for m, w in product(METHODS, WIDTHS)
        }
        for field in (
            "ate_target",
            "query_ate_target",
            "true_sd",
            "scale",
            "n",
            "q",
            "outcome",
        ):
            if len({r[field] for r in matched.values()}) != 1:
                raise ValueError(f"Changed {field} in width pair")
        eligible = all(r["joint_eligible"] == "True" for r in matched.values())
        out = {"family": family, "draw": draw, "complete": eligible}
        for metric in METRICS:
            costs = {}
            for m in METHODS:
                for width in WIDTHS:
                    cell = matched[m, width]
                    v = cell.get(metric)
                    out[f"{metric}_{m}_{width}"] = float(v) if v else None
                cost = (
                    (out[f"{metric}_{m}_178"] - out[f"{metric}_{m}_18"])
                    if eligible
                    else None
                )
                costs[m] = cost
                out[f"{metric}_cost_{m}"] = cost
            out[f"{metric}_cost_change"] = (
                costs["candidate"] - costs["reference"] if eligible else None
            )
        yield out


if __name__ == "__main__":
    with Path(sys.argv[1]).open(newline="") as src:
        rows = list(compare_widths(csv.DictReader(src)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
