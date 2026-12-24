"""Compare the published tables with a completed, independent JSON recount.

This step knows both output layouts. The calculation in recount.py has no
access to the main scoring implementation or its outputs.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

DIFFERENCE_NAMES = {
    "lost_combined": "new_misses",
    "recovered": "recovered",
    "lost_correct": "new_cause_misses",
    "recovered_correct": "recovered_cause",
    "new_false": "new_false_flags",
    "cleared_false": "cleared_false_flags",
    "lost_hit": "lost_hit",
    "new_structural_release": "new_support_release",
    "new_advisory": "new_advisory",
    "new_suppression": "new_suppression",
    "new_null_miss": "new_null_miss",
    "new_null_open": "new_null_open",
}
ENDPOINT_NAMES = {
    "pairs": "paired",
    "planned": "eligible",
    "reference": "reference",
    "candidate": "candidate",
    "change": "delta",
}


def compare(a, b, label):
    if a is None:
        ok = b is None or b == ""
    elif type(a) is float:
        ok = (
            b is not None
            and b != ""
            and math.isclose(a, float(b), rel_tol=1e-12, abs_tol=1e-13)
        )
    elif type(a) is bool:
        ok = a is b or str(a) == b
    else:
        ok = a == b or str(a) == b
    if not ok:
        raise ValueError(f"{label} differs ({a!r}, {b!r})")


def mapped(raw, public, names, label):
    for a, b in names.items():
        compare(raw[a], public[b], (label, a))


def load(path, *fields):
    with path.open(newline="") as stream:
        index = {}
        for x in csv.DictReader(stream):
            key = tuple(x[f] for f in fields)
            if key in index:
                raise ValueError(f"Duplicate {key}")
            index[key] = x
    return index


def confirm(folder, independent):
    data = json.loads(independent.read_text())
    s = json.loads((folder / "summary.json").read_text())
    cells = load(folder / "cells.csv", "key", "method")
    pairs = load(folder / "paired.csv", "key")
    compare(len(data["draws"]), 50, "draw count")
    for row in data["draws"]:
        key = row["key"]
        pair = pairs.pop((key,))
        mapped(row["paired"], pair, DIFFERENCE_NAMES, key)
        for method in ("reference", "candidate"):
            x = row[method]
            y = cells.pop((key, method))
            where = (key, method)
            for f in ("law", "draw", "group", "null", "identifiable", "scale"):
                compare(row[f], y[f], (where, f))
            compare(row["target"], y["ate_target"], (where, "target"))
            mapped(
                x,
                y,
                {
                    **{
                        k: k
                        for k in (
                            "released",
                            "advisory",
                            "tp",
                            "fn",
                            "fp",
                            "tn",
                            "ambiguous",
                        )
                    },
                    "suppressed": "withheld",
                    "correct_tp": "correct_cause_tp",
                    "assignment": "assignment_flags",
                    "followup": "followup_flags",
                },
                where,
            )
            compare(
                row["identifiable"] and x["eligible"],
                y["joint_eligible"],
                (where, "eligible"),
            )
            if x["released"]:
                mapped(
                    x,
                    y,
                    {
                        "point": "ate",
                        "hit": "hit",
                        "ate_error": "abs_ate",
                        "ate": "scaled_abs_ate",
                        "pehe_raw": "pehe",
                        "pehe": "scaled_pehe",
                        "alpha": "alpha",
                        "cate_sd": "pred_sd",
                    },
                    where,
                )
                for limit, b in zip(x["interval"], ("low", "high"), strict=True):
                    compare(limit, y[b], (where, b))
                if row["null"]:
                    compare(
                        not x["null_miss"], y["zero_in_interval"], (where, "null hit")
                    )
                    compare(x["null_open"], y["opened"], (where, "opening"))
            if not row["identifiable"]:
                compare(x["contains_range"], y["contains_range"], (where, "range"))
                # An absent range fails the gate but has no truth inclusion result.
                bounds = x["bounds"]
                for z, column in zip(
                    bounds if bounds is not None else (None, None),
                    ("bound_lo", "bound_hi"),
                    strict=True,
                ):
                    compare(z, y[column], (where, column))
                truth = x["contains_truth"] if bounds is not None else None
                compare(truth, y["bound_covers_truth"], (where, "bound truth"))
    if pairs or cells:
        raise ValueError("Extra scored records")
    mapped(data["totals"]["all"]["paired"], s["changes"], DIFFERENCE_NAMES, "total")
    for loss, code in (("ate", "adjustment"), ("pehe", "heterogeneity")):
        a, b = data["primary"][loss], s["endpoints"][code]
        mapped(
            a,
            b,
            {
                **ENDPOINT_NAMES,
                "represented": "represented_laws",
                "complete": "complete",
                "improved": "strictly_lower",
                "mcse": "conditional_mcse",
            },
            code,
        )
        for law in b["laws"]:
            r = a["laws"][law["law"]]
            for field, tab in {**ENDPOINT_NAMES, "sd": "sd"}.items():
                compare(r.get(field), law[tab], (code, law["law"], field))
    for m, fails in data["public_failed"].items():
        compare(sorted(fails), sorted(s["public"][m]["failed"]), m)
    compare(
        data["original_pass"], s["switch_under_combined_warning_rule"], "combined rule"
    )
    compare(data["strict_pass"], s["provisional_switch"], "strict rule")
    veto_map = {
        "adjustment": {"ate_not_improved", "ate_incomplete"},
        "heterogeneity": {"pehe_not_improved", "pehe_incomplete"},
        "no_new_null_open": {"new_null_open"},
        "no_new_null_miss": {"new_null_miss"},
        "no_lost_hit": {"lost_hit"},
        "no_new_false_suppression": {"new_suppression", "new_advisory"},
        "no_added_support_misses": {"lost_combined", "new_structural_release"},
        "no_lost_correct_cause": {"lost_correct"},
        "no_new_false_flags": {"new_false"},
        "structural_withholding": {"structural_suppressed"},
        "compatible_ranges": {"structural_contains_range"},
        "public_checks": {"public_checks"},
    }
    if set(s["gates"]) != set(veto_map) or set(data["strict_vetoes"]) - set().union(
        *veto_map.values()
    ):
        raise ValueError("Unknown decisions")
    for gate, flags in veto_map.items():
        compare(not flags.intersection(data["strict_vetoes"]), s["gates"][gate], gate)
    print(
        "Matched 100 cells, 50 comparisons, both primary endpoints, paired MCSEs and every gate."
    )


if __name__ == "__main__":
    confirm(Path(sys.argv[1]), Path(sys.argv[2]))
