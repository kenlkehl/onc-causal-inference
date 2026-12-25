"""Summaries of public development ablations and veto probes. No fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

# Selection at f1f37267. Hash sorted filenames joined with a newline, no trailing newline.
TESTS = "96c10381f6db616ad2bf73f0cde2dde31d51afa976c260fc76177faa1f0c1a47"
SOURCE = "9674bcba589b0863430ed6e2be9bb3fa9ea2b02f1edc0c790d85ee42d1239bae"
LAWS = {"r4_01"} | {f"r5_{i:02d}" for i in range(1, 9)}
PROBES = {"swap", "affine", "coding", "batch", "null", "text", "small", "rmst"} | {
    f"noise_{i}" for i in range(5)
}
LABELS = (
    "reference",
    "phrase",
    "transport",
    "propensity",
    "effect",
    "joint",
    "followup",
    "combined",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def flag(row, key):
    check(row[key] in ("False", "True"), f"Expected explicit flag {key}")
    return row[key] == "True"


def compare(data):
    base = {}
    rows = {}
    for r in data:
        tag, case = r["variant"], r["law"]
        check(
            tag in LABELS and (tag, case) not in rows and r["draw"] == "0", "Bad roster"
        )
        check(
            r["method"] == ("reference" if tag == "reference" else "candidate"),
            "Bad method",
        )
        rows[tag, case] = r
        if tag == "reference":
            base[case] = r
    check(
        set(base) == LAWS and len({r["key"] for r in base.values()}) == 9,
        "Wrong development laws",
    )
    check(
        {k for k, r in base.items() if r["outcome"] == "rmst"} == {"r5_03", "r5_04"},
        "Wrong RMST laws",
    )
    expected = {
        (k, j)
        for k in LABELS
        for j in LAWS
        if k != "followup" or base[j]["outcome"] == "rmst"
    }
    check(len(expected) == 65 and set(rows) == expected, "Expected 65 development jobs")
    for r in rows.values():
        check(
            flag(r, "withheld") != flag(r, "released")
            and (not flag(r, "advisory") or flag(r, "released")),
            "Inconsistent point status",
        )
        tp, fn, fp, tn = [int(r[k]) for k in ("tp", "fn", "fp", "tn")]
        check(
            min(tp, fn, fp, tn) >= 0
            and tp + fn + fp + tn == int(r["q"])
            and tp + fn == int(r["unsupported"]),
            "Invalid patient counts",
        )
        if flag(r, "identifiable") and flag(r, "released"):
            for k in ("scaled_abs_ate", "scaled_pehe"):
                x = float(r[k])
                check(math.isfinite(x) and x >= 0, "Invalid paired loss")
    result = {}
    for variant in LABELS:
        benchmark = "phrase" if variant == "transport" else "reference"
        cases = [
            k
            for k in sorted(base)
            if variant != "followup" or base[k]["outcome"] == "rmst"
        ]
        paired = []
        for case in cases:
            r = rows[variant, case]
            a = rows[benchmark, case]
            for field in (
                "key",
                "group",
                "outcome",
                "n",
                "q",
                "scale",
                "null",
                "identifiable",
                "unsupported",
            ):
                check(r[field] == a[field] == base[case][field], "Unmatched inputs")
            paired.append((r, a))
        comparable = [
            (r, a)
            for r, a in paired
            if flag(r, "identifiable") and flag(r, "released") and flag(a, "released")
        ]
        allrows = [r for r, a in paired]
        released = [
            r for r in allrows if flag(r, "identifiable") and flag(r, "released")
        ]
        null = [r for r in released if flag(r, "null")]
        result[variant] = {
            "comparator": benchmark,
            "fits": len(cases),
            "point_pairs": len(comparable),
            "eligible_pairs": sum(
                flag(r, "joint_eligible") and flag(a, "joint_eligible")
                for r, a in comparable
            ),
            "identified": sum(flag(r, "identifiable") for r in allrows),
            "returned": len(released),
            "advisory_points": sum(flag(r, "advisory") for r in released),
            "suppressed_structural": sum(
                not flag(r, "identifiable") and flag(r, "withheld") for r in allrows
            ),
            "ci_hits": sum(flag(r, "hit") for r in released),
            "null_intervals": len(null),
            "null_hits": sum(flag(r, "hit") for r in null),
            "matched_laws": [r["law"] for r, a in comparable],
            "totals": {
                k: sum(
                    flag(r, k)
                    if k in {"followup_trigger", "assignment_trigger"}
                    else int(r[k])
                    for r in allrows
                )
                for k in (
                    "tp",
                    "fn",
                    "fp",
                    "tn",
                    "joint_advisory",
                    "followup_advisory",
                    "transport_query",
                    "transport_validation",
                    "assignment_trigger",
                    "followup_timing_tests",
                    "followup_trigger",
                )
            },
        }
        for k in ("scaled_abs_ate", "scaled_pehe"):
            diffs = [float(r[k]) - float(a[k]) for r, a in comparable]
            result[variant][k] = {
                "mean": fmean(float(r[k]) for r, a in comparable)
                if comparable
                else None,
                "change": fmean(diffs) if comparable else None,
                "wins": sum(d < -1e-10 for d in diffs),
                "ties": sum(abs(d) <= 1e-10 for d in diffs),
                "delta_by_law": dict(
                    zip(result[variant]["matched_laws"], diffs, strict=True)
                ),
            }
    return result


def probes(p):
    check(p["source"] == SOURCE, "Wrong estimator fingerprint")
    study = {"source": p["source"]}
    check(len(p["results"]) == 26, "Expected 26 checks")
    for tag in ("reference", "candidate"):
        group = [r for r in p["results"] if r["job"].split(".")[0] == tag]
        check(
            len(group) == 13
            and {r["job"] for r in group} == {f"{tag}.{suffix}" for suffix in PROBES},
            "Incorrect probe identity",
        )
        noise = {}
        for r in group:
            check(
                r["settings"] == p["settings"][tag] and r["source"] == p["source"],
                "Changed settings",
            )
            check(type(r["passed"]) is bool, "Invalid decision")
            if ".noise_" in r["job"]:
                (record,) = r["details"]["per_seed"]
                seed = record["seed"]
                check(r["job"] == f"{tag}.noise_{seed}", "Wrong noise seed")
                noise[seed] = record
        check(sorted(noise) == list(range(5)), "Wrong noise roster")
        ratios = [noise[j]["pehe_degradation_ratio"] for j in range(5)]
        study[tag] = {
            "failed": [r["job"] for r in group if not r["passed"]],
            "median_ratio": median(ratios),
            "ratios": ratios,
            "noisy_pehe": [noise[j]["pehe_noisy"] for j in range(5)],
            "clean_pehe": [noise[j]["pehe_clean"] for j in range(5)],
        }
    return study


def regression(rows):
    rows = list(rows)
    check(
        len({r["file"] for r in rows}) == len(rows) == 59
        and hashlib.sha256(
            "\n".join(sorted(r["file"] for r in rows)).encode()
        ).hexdigest()
        == TESTS,
        "Incorrect test roster",
    )
    fields = ["passed", "failed", "skipped", "errors"]
    for r in rows:
        check(
            int(r["cases"]) == sum(int(r[k]) for k in fields) > 0
            and min(int(r[k]) for k in fields) >= 0,
            "Bad test totals",
        )
    return {
        **{k: sum(int(r[k]) for r in rows) for k in ["cases", *fields]},
        "files": len(rows),
        "exceptions": [r for r in rows if r["cases"] != r["passed"]],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    d = ap.parse_args().root
    with (d / "development.csv").open(newline="") as f:
        summary = {"development": compare(csv.DictReader(f))}
    with (d / "tests.csv").open(newline="") as f:
        summary["regression"] = regression(csv.DictReader(f))
    summary["probes"] = probes(json.loads((d / "probes.json").read_bytes()))
    print(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True))
