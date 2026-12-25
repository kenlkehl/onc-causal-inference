"""What changed on draw zero between the Round 7 lock and the audit fixes?

Run only after separate archive verification. No models, truth generator or
access to any independent job. Compare the original two configurations.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent / "round7"
spec = importlib.util.spec_from_file_location(
    "check", ROUND / "maintenance" / "check.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
LABEL = {"reference": "reference", "candidate": "combined"}


def records(folder, original):
    by_job = {}
    for name, (meta, arrays) in check.data(folder):
        tag = name.split("/")[1].split("_", 1)[1]
        if tag not in (LABEL if original else LABEL.values()):
            continue
        pair = meta["input"], LABEL[tag] if original else tag
        check.require(pair not in by_job, "Duplicate job")
        by_job[pair] = meta, arrays
    check.require(
        len(by_job) == (36 if original else 18), "Wrong number of predictions"
    )
    rows = check.table(
        folder / "development.csv", "key", "method" if original else "variant"
    )
    out = {}
    for root, row in rows.items():
        if row["draw"] != "0" or root[1] not in (LABEL if original else LABEL.values()):
            continue
        case = (root[0], LABEL[root[1]] if original else root[1])
        meta, arrays = by_job[case]
        check.require(
            meta["prediction"] == row["prediction"]
            and meta["method"] == row["method"]
            and case not in out,
            "Unbound prediction",
        )
        out[case] = (row, meta, arrays)
    check.require(len(out) == 18, "Wrong comparison roster")
    return out


def count(changed, key):
    return changed.get(key, 0)


def compare(old, current):
    check.require(old.keys() == current.keys(), "Unmatched cases")
    for key in sorted(old, key=lambda x: (old[x][0]["law"], x[1])):
        a, m1, x = old[key]
        b, m2, y = current[key]
        for field in (
            "law",
            "method",
            "n",
            "q",
            "scale",
            "identifiable",
            "ate_target",
            "unsupported",
            "null",
            "outcome",
        ):
            check.require(a[field] == b[field], f"Unmatched {field}")
        check.require(
            m1["settings"] == m2["settings"] and m1["seed"] == m2["seed"] == 0,
            "Unmatched settings",
        )
        changes = check.changes(x, y)
        n = int(a["q"])
        first, last = (check.masks(m["extra"], n) for m in (m1, m2))
        warning_changes = check.changes(first, last)
        pair = a["released"] == b["released"] == "True" and a["identifiable"] == "True"
        row = {
            "law": a["law"],
            "variant": key[1],
            "key": key[0],
            "q": n,
            "identifiable": a["identifiable"],
            "point_pair": pair,
            "different_arrays": " ".join(sorted(changes)),
            "different_cates": count(changes, "cate"),
            "different_assignment": count(warning_changes, "assignment"),
            "different_followup": count(warning_changes, "followup"),
            "added_warnings": int(np.sum(last["any_warning"] & ~first["any_warning"])),
            "removed_warnings": int(
                np.sum(first["any_warning"] & ~last["any_warning"])
            ),
        }
        for side, data in (("trial", a), ("audit", b)):
            for k in (
                "released",
                "advisory",
                "tp",
                "fn",
                "fp",
                "tn",
                "contains_range",
                "hit",
                "scaled_abs_ate",
                "scaled_pehe",
            ):
                row[f"{side}_{k}"] = (
                    data[k]
                    if k not in ("hit", "scaled_abs_ate", "scaled_pehe") or pair
                    else None
                )
        for k in ("scaled_abs_ate", "scaled_pehe"):
            row["change_" + k] = float(b[k]) - float(a[k]) if pair else None
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=HERE)
    d = p.parse_args().root
    result = list(compare(records(ROUND / "public", True), records(d, False)))
    writer = csv.DictWriter(sys.stdout, list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
