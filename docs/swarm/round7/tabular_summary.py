#!/usr/bin/env python3
"""Summarize all paired synthetic nuisance checks and fail on incomplete cells."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

METHODS = ("base", "q", "m", "both")
CASES = (
    "additive_null",
    "random_null",
    "smooth_null",
    "off_center_null",
    "sparse",
    "dense",
    "noisy",
    "dense_assignment",
    "binary_null",
    "binary_effect",
    "three_way_null",
    "omitted_null",
    "public_aligned",
)
INITIAL = ("public_aligned", "smooth_null", "sparse", "binary_effect")


def summarize(source, *, initial=False, plain=False):
    cases, widths, draws = (
        (INITIAL, (200,), range(3120, 3122))
        if initial
        else (CASES, (0, 200), range(3300, 3332))
    )
    methods = METHODS
    if plain:
        cases, widths, draws = CASES, (200,), range(4700, 4716)
        methods = ("base", "q")
    measured = {}
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row.pop("case"),
                int(row.pop("extra")),
                int(row.pop("draw")),
                row.pop("method"),
            )
            if key in measured:
                raise ValueError(f"Duplicate row {key}")
            result = {name: float(x) for name, x in row.items()}
            if not all(math.isfinite(x) for x in result.values()):
                raise ValueError(f"Nonfinite metric {key}")
            if result["opened"] != int(result["alpha"] > 0):
                raise ValueError(f"Inconsistent gate {key}")
            measured[key] = result
    expected = {
        (c, w, d, m) for c in cases for w in widths for d in draws for m in methods
    }
    if set(measured) != expected:
        raise ValueError(f"Unexpected keys {set(measured) ^ expected}")
    for c in cases:
        for w in widths:
            base = [measured[c, w, d, "base"] for d in draws]
            for method in methods:
                vals = [measured[c, w, d, method] for d in draws]
                paired = list(zip(base, vals, strict=True))
                for before, after in paired:
                    if not math.isclose(
                        before["true_sd"], after["true_sd"], abs_tol=1e-12
                    ):
                        raise ValueError("Inconsistent truth")
                    if method == "m" and before["qrmse"] != after["qrmse"]:
                        raise ValueError("Outcome-only change altered propensity")
                    if not after["opened"] and not math.isclose(
                        after["gated"], after["true_sd"], abs_tol=1e-10
                    ):
                        raise ValueError("Closed gate has variable deployed effect")
                row = {"case": c, "extra": w, "method": method, "n": len(vals)}
                for key in vals[0]:
                    row[key] = mean(r[key] for r in vals)
                for key in (
                    "qrmse",
                    "mrmse",
                    "bias_sd",
                    "abs_aipw",
                    "raw",
                    "gated",
                    "opened",
                ):
                    delta = [after[key] - before[key] for before, after in paired]
                    row[key + "_delta"] = mean(delta)
                    row[key + "_se"] = stdev(delta) / math.sqrt(len(delta))
                row["open_n"] = int(sum(r["opened"] for r in vals))
                row["new_open"] = sum(
                    after["opened"] > before["opened"] for before, after in paired
                )
                row["new_closed"] = sum(
                    after["opened"] < before["opened"] for before, after in paired
                )
                yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--initial", action="store_true")
    mode.add_argument("--plain", action="store_true")
    a = ap.parse_args()
    rows = list(summarize(a.source, initial=a.initial, plain=a.plain))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "case/width, arm models, q and m errors, AIPW error, gates, raw and deployed centered error"
    )
    for r in rows:
        print(
            r["case"],
            r["extra"],
            r["method"],
            *(f"{r[k]:.3f}" for k in ("qrmse", "mrmse", "abs_aipw")),
            r["open_n"],
            *(f"{r[k]:.3f}" for k in ("raw", "gated", "gated_se")),
        )


if __name__ == "__main__":
    main()
