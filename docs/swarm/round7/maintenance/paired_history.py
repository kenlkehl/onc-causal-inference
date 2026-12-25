"""Reproduce the retrospective development summary without a model or generator."""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path, method=None):
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if method is None or r["method"] == method]
    data = {(r["law"], int(r["draw"])): r for r in rows}
    if len(data) != 18 or len(data) != len(rows):
        raise ValueError("Expected all 18 public development studies")
    return data


def summarize(earlier, methods):
    for data in methods.values():
        for k, r in earlier.items():
            if any(
                data[k][name] != r[name]
                for name in (
                    "key",
                    "scale",
                    "ate_target",
                    "identifiable",
                    "unsupported",
                    "null",
                    "n",
                    "q",
                )
            ):
                raise ValueError("Public comparison changed populations")
    ident = [k for k, r in earlier.items() if r["identifiable"] == "True"]
    groups = {
        "identified": ident,
        "null": [k for k in ident if earlier[k]["null"] == "True"],
        "other_identified": [k for k in ident if earlier[k]["null"] == "False"],
        "structural": [k for k in earlier if k not in ident],
    }
    if list(map(len, groups.values())) != [14, 6, 8, 4]:
        raise ValueError("Unexpected study composition")
    for group, cases in groups.items():
        pairs = [
            k
            for k in cases
            if group != "structural"
            and all(
                m[k]["released"] == "True" and m[k]["advisory"] == "False"
                for m in methods.values()
            )
        ]
        for name, data in methods.items():
            r = {
                "group": group,
                "method": name,
                "studies": len(cases),
                "paired": len(pairs),
                "withheld": sum(data[k]["withheld"] == "True" for k in cases),
                "advisories": sum(data[k]["advisory"] == "True" for k in cases),
                "hits": sum(data[k]["hit"] == "True" for k in pairs) if pairs else None,
                "openings": sum(data[k]["opened"] == "True" for k in pairs)
                if pairs
                else None,
            }
            for field in (
                "scaled_abs_ate",
                "scaled_signed",
                "scaled_width",
                "scaled_pehe",
                "scaled_gain_vs_flat",
                "prop_rmse",
            ):
                r[field] = (
                    st.mean(float(data[k][field]) for k in pairs) if pairs else None
                )
            for loss in ("scaled_abs_ate", "scaled_pehe"):
                r[loss + "_wins_vs_start"] = (
                    sum(float(data[k][loss]) < float(earlier[k][loss]) for k in pairs)
                    if pairs and name != "start"
                    else None
                )
            for field in ("tp", "fn", "fp", "tn", "forest_fallbacks"):
                r[field] = sum(int(data[k][field]) for k in cases)
            yield r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, default=HERE.parent / "public")
    p.add_argument("--after", type=Path, default=HERE)
    args = p.parse_args()
    start = read(args.after / "baseline.csv")
    methods = {"start": start}
    for tag, root in [("trial", args.before), ("maintenance", args.after)]:
        for method in ("reference", "candidate"):
            methods[tag + "_" + method] = read(root / "development.csv", method)
    summary = list(summarize(start, methods))
    writer = csv.DictWriter(sys.stdout, list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
