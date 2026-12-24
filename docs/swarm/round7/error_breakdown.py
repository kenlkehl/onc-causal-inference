"""Descriptive post-score identities on Round 7 cells. No fitting or new decision.

Read the committed CSV only. Average squared errors within each identifiable
scenario in original outcome units squared. Keep the protocol's mean PEHE
separate. It averages roots, not squares.
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def check(value, reason):
    if not value:
        raise ValueError(reason)


def components(row):
    """Resolve squared contrast error into level, dispersion and alignment."""
    actual = float(row["true_sd"])
    fitted = float(row["pred_sd"])
    offset = float(row["query_mean_error"])
    centered = float(row["centered_pehe"])
    total = float(row["pehe"]) ** 2
    check(min(actual, fitted, centered) >= 0, "Negative scale")
    spread = (actual - fitted) ** 2
    # This form remains defined when a correlation is unavailable.
    alignment = centered**2 - spread
    tol = 1e-11 * max(1, actual**2, fitted**2, total)
    check(-tol <= alignment <= 4 * actual * fitted + tol, "Inconsistent centered error")
    check(abs(total - offset**2 - centered**2) <= tol, "Inconsistent total error")
    if min(actual, fitted) > 1e-10:
        check(
            abs(alignment - 2 * actual * fitted * (1 - float(row["pearson"]))) <= tol,
            "Inconsistent covariance",
        )
    else:
        check(row["pearson"] == "", "Unexpected correlation on a flat draw")
    check(
        math.isclose(
            float(row["flat_pehe"]) ** 2,
            actual**2 + (float(row["ate"]) - float(row["query_ate_target"])) ** 2,
            abs_tol=tol,
            rel_tol=1e-11,
        ),
        "Inconsistent own-flat comparison",
    )
    return {
        "pehe_squared": total,
        "mean_shift_squared": offset**2,
        "sd_gap_squared": spread,
        "misalignment": max(0.0, alignment),
        "flat_squared": float(row["flat_pehe"]) ** 2,
    }


def read(path):
    grouped = defaultdict(list)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(
        len(rows) == 100 and len({(r["key"], r["method"]) for r in rows}) == 100,
        "Expected 100 distinct records",
    )
    for r in rows:
        if r["identifiable"] == "True":
            check(r["joint_eligible"] == "True", "Identifiable draw missing")
            grouped[r["law"], r["method"]].append(r)
        else:
            check(
                r["withheld"] == "True" and not r["pehe"],
                "Expected structural suppression",
            )
    check(len(grouped) == 16, "Unexpected number of method and scenario groups")
    for law in sorted({k[0] for k in grouped}):
        a, b = (grouped[law, m] for m in ("reference", "candidate"))
        check(
            len(a) == len(b) == 5
            and {r["draw"] for r in a} == set("01234")
            and {(r["key"], r["draw"]) for r in a}
            == {(r["key"], r["draw"]) for r in b},
            "Unpaired draws",
        )
        for group in (a, b):
            terms = [components(r) for r in group]
            mean = statistics.mean
            yield {
                "law": law,
                "method": group[0]["method"],
                "n": len(group),
                "mean_pehe": mean(float(r["pehe"]) for r in group),
                "mean_centered_pehe": mean(float(r["centered_pehe"]) for r in group),
                "mean_flat_pehe": mean(float(r["flat_pehe"]) for r in group),
                "nonflat_draws": sum(r["nonflat"] == "True" for r in group),
                "nonflat_beats_flat": sum(
                    r["nonflat"] == "True" and float(r["pehe"]) < float(r["flat_pehe"])
                    for r in group
                ),
                **{k: mean(v[k] for v in terms) for k in terms[0]},
            }


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if sys.argv[1:]
        else Path(__file__).parent / "results/cells.csv"
    )
    summary = list(read(path))
    file = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator="\n")
    file.writeheader()
    file.writerows(summary)
