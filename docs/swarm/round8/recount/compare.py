"""Reconcile the separate raw-file calculation with published unrounded cells.

The official summary averages only represented laws for incomplete endpoints.
The independent calculation leaves that mean undefined if a whole law is
absent. Compare surviving strata individually and require an incomplete flag.
"""

import csv
import json
import math
import sys
from pathlib import Path


def same(label, left, right):
    if left != right:
        raise ValueError(f"{label} differs ({left!r}, {right!r})")


def number(label, left, right):
    if right is None:
        same(label, left in (None, ""), True)
    elif left in (None, "") or not math.isclose(
        float(left), float(right), abs_tol=2e-12, rel_tol=2e-12
    ):
        raise ValueError(f"{label} differs ({left!r}, {right!r})")


def read_table(path, columns):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[k] for k in columns): row for row in rows}
    same("unique row keys", len(rows), len(index))
    return index


def count(label, value):
    if value == "True":
        return 1
    if value == "False":
        return 0
    if value == "":
        raise ValueError("Missing " + label)
    return int(value)


def compare_cell(row, reference):
    c = reference["counts"]
    for name, key in {
        "released": "released",
        "withheld": "withheld",
        "advisory": "advisory_release",
        "null": "null",
        "tp": "affected_either",
        "fp": "supported_either",
        "unsupported": "affected",
        "correct_cause_tp": "affected_correct_cause",
    }.items():
        same(name, count(name, row[name]), c[key])
    for mode in ("assignment", "followup"):
        same(
            mode,
            int(row[mode + "_flags"]),
            c["affected_" + mode] + c["supported_" + mode],
        )
    if c["structural"]:
        same(
            "compatible range",
            count("contains_range", row["contains_range"]),
            c["covers_range"],
        )
        if c["structural_bound"]:
            same(
                "bound at truth",
                count("bound_covers_truth", row["bound_covers_truth"]),
                c["covers_truth"],
            )
        else:
            same("no released bound", row["bound_covers_truth"], "")
            same("no range coverage", c["covers_truth"], 0)
    for name, key in (
        ("ate", "ate"),
        ("ate_se", "se"),
        ("alpha", "alpha"),
        ("pred_sd", "fitted_sd"),
    ):
        number(name, row.get(name), reference[key])
    if c["released"]:
        for name, value in zip(("low", "high"), reference["interval"], strict=True):
            number(name, row[name], value)
        same("gate", count("opened", row["opened"]), c["open"])
        if c["identified"]:
            same("coverage", count("hit", row["hit"]), c["hit"])
    loss = reference["loss"]
    same(
        "eligibility",
        count("joint_eligible", row["joint_eligible"]),
        int(loss is not None),
    )
    if loss:
        for name, key in {
            "scaled_abs_ate": "adjustment",
            "scaled_pehe": "heterogeneity",
            "ate_error": "signed_error",
            "pehe": "pehe",
            "flat_pehe": "constant_pehe",
            "centered_pehe": "centered_pehe",
            "arm0_rmse": "mu0_rmse",
            "arm1_rmse": "mu1_rmse",
        }.items():
            number(name, row[name], loss[key])
        oof = reference["oof_rmse"]
        if oof:
            number("propensity", row["oof_prop_rmse"], oof["e_oof"])
            number(
                "response",
                row["oof_arm_rmse"],
                math.hypot(oof["mu0_oof"], oof["mu1_oof"]) / math.sqrt(2.0),
            )


def compare_pair(row, transition, previous, added):
    for name, key in {
        "new_null_open": "gained_null_open",
        "new_null_miss": "gained_null_miss",
        "new_suppression": "gained_identified_withheld",
        "new_advisory": "gained_identified_advisory_release",
        "new_support_release": "gained_structural_release",
        "new_misses": "lost_affected_either",
        "new_cause_misses": "lost_affected_correct_cause",
        "recovered_cause": "gained_affected_correct_cause",
        "recovered": "gained_affected_either",
        "new_false_flags": "gained_supported_either",
        "cleared_false_flags": "lost_supported_either",
    }.items():
        same(name, count(name, row[name]), transition.get(key, 0))
    # The official interval comparison requires two points. Loss of a
    # release is separately counted even if the old interval was a hit.
    same(
        "lost_hit",
        count("lost_hit", row["lost_hit"]),
        previous["counts"]["hit"] * added["counts"]["miss"],
    )
    eligible = previous["loss"] is not None and added["loss"] is not None
    same("comparable", count("comparable", row["comparable"]), int(eligible))
    for k, loss in (("scaled_pehe", "heterogeneity"), ("scaled_abs_ate", "adjustment")):
        number(
            k,
            row["delta_" + k],
            added["loss"][loss] - previous["loss"][loss] if eligible else None,
        )


def compare_endpoints(official, ref):
    for label, item in official["endpoints"].items():
        k = label.removeprefix("control_")
        for entry in item["laws"]:
            bylaw = ref["by_law"][entry["law"]]
            same("denominator", entry["paired"], bylaw["pairs"])
            for name, key in {
                "candidate": "added",
                "reference": "reference",
                "delta": "change",
                "better": "lower",
                "equal": "tied",
                "worse": "higher",
            }.items():
                number(name, entry[name], bylaw[k][key])
        if label.startswith("control_"):
            continue
        overall = ref["co_primary"][k]
        same("paired", item["paired"], overall["pairs"])
        same("missing", item["eligible"] - item["paired"], overall["missing"])
        same("complete", item["complete"], overall["missing"] == 0)
        number("mcse", item["conditional_mcse"], overall["mcse"])
        if overall["change"] is not None:
            number(k, item["delta"], overall["change"])
            number("reference", item["reference"], overall["reference"])
            number("added", item["candidate"], overall["added"])
        for r in official["sensitivity"][k]:
            change = overall["leave_one_out_change"][r["omitted"]]
            if change is not None:
                number("leave-one-out", r["delta"], change)


def compare(directory, recount):
    raw = json.loads(recount.read_bytes())
    cells = read_table(directory / "cells.csv", ("law", "draw", "method"))
    pairs = read_table(directory / "paired.csv", ("law", "draw", "added", "base"))
    summary = json.loads((directory / "summary.json").read_bytes())
    same("case count", len(raw["cases"]), summary["cases"])
    same("job count", len(cells), summary["jobs"])
    n_pairs = len(pairs)
    for case in raw["cases"]:
        i = (case["law"], str(case["draw"]))
        for method, record in case["methods"].items():
            compare_cell(cells.pop((*i, method)), record)
        for contrast, record in case["changes"].items():
            added, base = contrast.split("-")
            compare_pair(
                pairs.pop((*i, added, base)),
                record,
                case["methods"][base],
                case["methods"][added],
            )
    same("unmatched rows", (len(cells), len(pairs)), (0, 0))
    contrasts = summary["contrasts"].copy()
    for label, record in raw["comparisons"].items():
        compare_endpoints(contrasts.pop(label.replace("-", "_vs_")), record)
    same("unmatched contrasts", len(contrasts), 0)
    print(
        f"Reconciled {summary['cases']} studies, {summary['jobs']} fits and {n_pairs} paired comparisons."
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
