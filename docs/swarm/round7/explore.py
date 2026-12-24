"""Build a standalone, read-only description from already scored Round 7 tables.

Run after both scoring and verification only. No imports from the project.
Use stdout so the renderer cannot change the locked results directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from html import escape
from pathlib import Path

METHODS = ("reference", "candidate")
GROUPS = {
    "null": "Confounded null",
    "powered": "Powered",
    "weak": "Weak signal",
    "structural": "Support gap",
    "control": "Tabular control",
}
ENDPOINTS = {
    "adjustment": (
        "Population effect",
        "scaled_abs_ate",
        "Absolute error in the population ATE",
    ),
    "heterogeneity": (
        "Patient effects",
        "scaled_pehe",
        "PEHE on the powered scenarios",
    ),
}
GATES = {
    "adjustment": "Lower ATE error on all required pairs in aggregate",
    "heterogeneity": "Lower PEHE on all required pairs in aggregate",
    "no_new_null_open": "No new null opening",
    "no_new_null_miss": "No new null interval miss",
    "no_lost_hit": "No lost interval hit",
    "no_new_false_suppression": "No new withholding or advisory on identifiable studies",
    "no_added_support_misses": "No new support miss or release in a support gap",
    "no_lost_correct_cause": "No loss of a correct warning mechanism",
    "no_new_false_flags": "No new false patient warning",
    "structural_withholding": "Withhold on every support gap",
    "compatible_ranges": "Cover every compatible range",
    "public_checks": "Pass every public acceptance check",
}


def read_table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def load(folder):
    report = json.loads((folder / "summary.json").read_bytes())
    pairs = read_table(folder / "paired.csv")
    cells = read_table(folder / "cells.csv")
    if len(cells) != 100 or len(pairs) != 50 or set(report["gates"]) != set(GATES):
        raise ValueError("Expected complete Round 7 tables")
    if all(report["gates"].values()) != report["provisional_switch"]:
        raise ValueError("Inconsistent switch rule")
    lookup = {(x["key"], x["method"]): x for x in cells}
    cases = defaultdict(list)
    for pair in pairs:
        both = [lookup.pop((pair["key"], m)) for m in METHODS]
        for row in both:
            if any(
                row[k] != pair[k] for k in ("law", "group", "draw", "family", "null")
            ):
                raise ValueError("Changed roster")
        if all(x["joint_eligible"] == "True" for x in both) != (
            pair["comparable"] == "True"
        ):
            raise ValueError("Changed pair release")
        cases[pair["law"]].append((pair, *both))
    if len(cases) != 10 or lookup:
        raise ValueError("Missing scenarios")
    for data in cases.values():
        data.sort(key=lambda rows: int(rows[0]["draw"]))
        if [x[0]["draw"] for x in data] != list("01234"):
            raise ValueError("Missing or duplicate draw")
    if Counter(x[0][0]["group"] for x in cases.values()) != {
        "structural": 2,
        "control": 2,
        "powered": 3,
        "weak": 1,
        "null": 2,
    }:
        raise ValueError("Incorrect group counts")
    return report, cases


def num(v, signed=False):
    if v is None or v == "":
        return "—"
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("Nonfinite value")
    fmt = ".2g" if x and abs(x) < 0.0001 else ".4f"
    return format(x, ("+" if signed and x else "") + fmt).replace("-", "−")


def yes(v):
    return {"True": "Yes", "False": "No", "": "—", None: "—"}[v]


def mean(xs):
    return sum(xs, Fraction()) / len(xs) if xs else None


def matched(cases, metric):
    ref = []
    cand = []
    diff = []
    for pair, a, b in cases:
        if pair["comparable"] == "True":
            r, c = Fraction(float(a[metric])), Fraction(float(b[metric]))
            if float(c - r) != float(pair["delta_" + metric]):
                raise ValueError("Inconsistent displayed change")
            ref.append(r)
            cand.append(c)
            diff.append(c - r)
    return mean(ref), mean(cand), mean(diff), diff


def table(labels, rows):
    header = "".join('<th scope="col">' + x + "</th>" for x in labels)
    body = []
    for row in rows:
        if len(row) != len(labels):
            raise ValueError("Incomplete display row")
        body.append(
            '<tr><th scope="row">'
            + row[0]
            + "</th>"
            + "".join("<td>" + x + "</td>" for x in row[1:])
            + "</tr>"
        )
    return (
        '<div class="scroll" tabindex="0"><table><thead><tr>'
        + header
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def plot(points, avg, limit):
    if avg is None:
        return "—"

    def position(d):
        return f"{50 + 46 * float(d) / limit:.6f}%"

    dots = "".join(
        f'<i style="left:{position(x)};top:{4 + j * 6}px"></i>'
        for j, x in enumerate(points)
    )
    return f'<div class="plot" aria-hidden="true">{dots}<b style="left:{position(avg)}"></b></div>'


def endpoint(k, report, cases):
    title, metric, detail = ENDPOINTS[k]
    result = report["endpoints"][k]
    expected = {"powered", "weak", "null"} if k == "adjustment" else {"powered"}
    data = {
        law: matched(cases[law], metric)
        for law in sorted(cases)
        if cases[law][0][0]["group"] in expected
    }
    means = {law: v[2] for law, v in data.items() if v[2] is not None}
    total = mean(list(means.values()))
    paired = sum(len(v[3]) for v in data.values())
    if (
        (float(total) if total is not None else None) != result["delta"]
        or paired != result["paired"]
        or 5 * len(data) != result["eligible"]
    ):
        raise ValueError("Inconsistent primary summary")
    limit = max([abs(float(d)) for v in data.values() for d in v[3]], default=0) or 1
    rows = []
    for law, (ref, cand, delta, d) in data.items():
        leave = (
            mean([v for other, v in means.items() if law != other])
            if delta is not None
            else None
        )
        rows.append(
            [
                escape(law),
                f"{len(d)}/5",
                num(ref),
                num(cand),
                plot(d, delta, limit),
                num(delta, True),
                num(leave, True),
            ]
        )
    head = f'<span class="pair">{paired} of {result["eligible"]} pairs</span>'
    status = "Complete" if result["complete"] else "Incomplete · descriptive only"
    summary = f"""<section>{head}<h2>{title}</h2><p>{detail} divided by the outcome scale. {status}.</p>
    <div class="numbers"><div>Reference<strong>{num(result["reference"])}</strong></div>
    <div>Candidate<strong>{num(result["candidate"])}</strong></div>
    <div>Change<strong>{num(result["delta"], True)}</strong></div>
    <div>Monte Carlo SE<strong>{num(result["conditional_mcse"])}</strong></div></div>"""
    return (
        summary
        + table(
            [
                "Scenario",
                "Pairs",
                "Reference",
                "Candidate",
                "Lower ← 0 → Higher",
                "Change",
                "If omitted",
            ],
            rows,
        )
        + f'<p class="note">The change axis spans ±{num(limit)}. Each row has its own mean. “If omitted” gives the equal-weight change on the remaining represented scenarios.</p></section>'
    )


def safety(r):
    a, b = [r["summary"][m] for m in METHODS]

    def ratio(x, y):
        return f"{x:,} / {y:,}" if y else "—"

    fields = [
        (
            "Identifiable estimates withheld",
            lambda x: ratio(x["false_suppression"], x["identifiable"]),
        ),
        (
            "Identifiable advisories",
            lambda x: ratio(x["identifiable_advisories"], x["identifiable"]),
        ),
        (
            "Identifiable intervals covering truth",
            lambda x: ratio(x["all_identifiable_hits"], x["identifiable_releases"]),
        ),
        (
            "Null estimates showing variation or an open gate",
            lambda x: ratio(x["null_opens"], x["nulls"]),
        ),
        (
            "Null intervals missing zero",
            lambda x: ratio(x["nulls"] - x["null_hits"], x["nulls"]),
        ),
        (
            "Powered estimates beating own constant ATE",
            lambda x: ratio(x["powered_beats_flat"], x["powered"]),
        ),
        (
            "Support gaps with estimates withheld",
            lambda x: ratio(x["structural_held"], x["structural"]),
        ),
        (
            "Compatible ranges covered",
            lambda x: ratio(x["compatible_hits"], x["structural"]),
        ),
        ("Unsupported patients warned", lambda x: ratio(x["tp"], x["tp"] + x["fn"])),
        (
            "Unsupported patients warned for the right reason",
            lambda x: ratio(x["correct_cause_tp"], x["tp"] + x["fn"]),
        ),
        (
            "Supported patients warned in error",
            lambda x: ratio(x["fp"], x["fp"] + x["tn"]),
        ),
    ]
    comparisons = table(
        ["Measure", "Reference", "Candidate"],
        [[label, fn(a), fn(b)] for label, fn in fields],
    )
    decisions = "".join(
        ('<li class="ok">Pass' if r["gates"][k] else '<li class="bad">Fail')
        + f"<span>{label}</span></li>"
        for k, label in GATES.items()
    )
    return (
        "<section><h2>Release and support</h2><p>Counts pool studies, including tabular controls. Interval and null counts include any returned point. The powered comparison requires an unqualified release.</p>"
        + comparisons
        + "<details><summary>Review all 12 decision criteria</summary><ul>"
        + decisions
        + "</ul></details></section>"
    )


def individual(rows):
    paired, first, _ = rows[0]
    group = paired["group"]
    law = escape(paired["law"])
    outcome = escape(
        first["outcome"].upper()
        if first["outcome"] == "rmst"
        else first["outcome"].capitalize()
    )
    status = []
    gaps = group == "structural"
    flags = []
    for pair, a, b in rows:
        for m, x in zip(("Ref", "Cand"), (a, b), strict=True):
            label = pair["draw"] + " · " + m
            state = (
                "Withheld"
                if x["withheld"] == "True"
                else "Advisory"
                if x["advisory"] == "True"
                else "Released"
            )

            def interval(lo, hi, x=x):
                if not x.get(lo):
                    return "—"
                return f"[{num(x[lo])}, {num(x[hi])}]"

            if gaps:
                status.append(
                    [
                        label,
                        state,
                        escape(x.get("reason", "")),
                        interval("compatible_lo", "compatible_hi"),
                        interval("bound_lo", "bound_hi"),
                        yes(x["contains_range"]),
                    ]
                )
            else:
                status.append(
                    [
                        label,
                        state,
                        num(x.get("ate")),
                        interval("low", "high"),
                        yes(x.get("hit")),
                        num(x.get("pehe")),
                        num(x.get("flat_pehe")),
                        yes(x.get("opened")),
                    ]
                )
            flags.append(
                [label]
                + [
                    str(int(x[f]))
                    for f in (
                        "tp",
                        "fn",
                        "fp",
                        "tn",
                        "correct_cause_tp",
                        "ambiguous_tp",
                        "ambiguous_fp",
                    )
                ]
            )
    names = (
        ["Draw", "Status", "Reason", "Compatible", "Returned", "Covers"]
        if gaps
        else ["Draw", "Status", "ATE", "Interval", "Hit", "PEHE", "Flat PEHE", "Open"]
    )
    details = (
        "Gap in " + escape(first["gap"]) + ". Compare ranges only."
        if gaps
        else "Population ATE "
        + num(first["ate_target"])
        + ". Effects and errors below use original outcome units."
    )
    group_name = GROUPS[group] + (
        " · null" if group == "control" and first["null"] == "True" else ""
    )
    return (
        f"""<details><summary>{law} <small>{group_name} · {outcome}</small></summary><p>{details} Outcome scale {num(first["scale"])}.</p>"""
        + table(names, status)
        + "<h3>Patient warnings</h3>"
        + table(
            [
                "Draw",
                "True",
                "Missed",
                "False",
                "Correctly clear",
                "Right cause",
                "Ambiguous true",
                "Ambiguous false",
            ],
            flags,
        )
        + "</details>"
    )


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f4f5f3;color:#102a38;font:16px/1.55 system-ui,sans-serif}
main{max-width:1090px;padding:48px 24px;margin:auto}
h1,h2,h3,p,ul{margin:0}
h1{font:600 clamp(2rem,5vw,3.8rem)/1.06 Georgia,serif;color:#123c42;margin:12px 0 18px;letter-spacing:-.035em}
h2{font:600 1.65rem/1.3 Georgia,serif;margin:2px 0 8px}
h3{font-size:.95rem;margin-top:20px}
a{color:#006961}
p{max-width:80ch;margin:8px 0 12px}
nav{display:flex;gap:24px;flex-wrap:wrap;margin-top:24px;font-size:.92rem}
summary{padding:16px 0;font-weight:650;cursor:pointer;overflow-wrap:anywhere}
summary small{float:right;color:#495f68;font-weight:500}
details{border-top:1px solid #dae1e0;margin-top:8px}
details[open]{padding-bottom:12px}
section{border:1px solid #dce4e2;border-radius:12px;margin-top:20px;padding:24px 28px;background:white}
small,.note,footer{color:#495f68;font-size:.875rem}
footer{margin-top:28px;overflow-wrap:anywhere}
.kicker{font-weight:700;color:#006961;font-size:.84rem;letter-spacing:.1em;text-transform:uppercase}
.pair{float:right;background:#e6f3f0;color:#005e57;border-radius:16px;padding:4px 12px;font-size:.85rem;font-weight:600}
.numbers{display:grid;grid-template-columns:repeat(4,1fr);gap:.9rem;padding:16px 0;margin:16px 0}
.numbers div{border-left:3px solid #c6dedb;padding-left:14px;color:#3b5764;font-size:14px}
strong{display:block;font-size:1.6rem;color:#143d48;font-weight:600;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto;margin-bottom:14px}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
th,td{padding:10px;border-bottom:1px solid #dee5e5}
th{font-weight:600}
th:first-child{text-align:left}
thead{color:#3b5764;background:#f3f7f6;font-size:13px}
tbody tr:hover{background:#f4fafa}
tbody tr:nth-child(odd):not(:first-child) th{border-top:1px solid #c9d4d8}
ul{list-style:none;padding:0}
li{font-size:14px;font-weight:700;padding:5px 0}
li span{margin-left:14px;color:#102a38;font-weight:400}
.ok{color:#00665c}.bad{color:#9a3822}
.plot{position:relative;min-width:162px;height:32px;background:linear-gradient(to right,#edf5f3 50%,#fff4ed 50%)}
.plot:before{content:"";position:absolute;top:0;left:50%;height:100%;width:1px;background:#7b8e95}
.plot i,.plot b{position:absolute;transform:translate(-50%,-50%);background:#126f71}
.plot i{border-radius:50%;height:5px;width:5px}
.plot b{top:50%;height:10px;width:10px;transform:translate(-50%,-50%) rotate(45deg);border:1px solid white;background:#102a38}
@media(max-width:760px){main{padding:22px 12px}section{padding:18px 14px}.pair,summary small{float:none;display:block;width:fit-content;margin-bottom:8px}.numbers{grid-template-columns:repeat(2,1fr)}strong{font-size:1.3rem}nav{gap:12px}}
@media print{body{background:white}main{padding:0}section{padding:10px}nav{display:none}.numbers{grid-template-columns:repeat(4,1fr)}.scroll{overflow:visible}th,td,thead{font-size:9px;padding:4px}.plot{min-width:95px}tr,.numbers,details{break-inside:avoid}}
"""


def render(report, cases):
    passing = sum(report["gates"].values())
    title = (
        "Provisional switch criteria met"
        if report["provisional_switch"]
        else "Keep the research reference"
    )
    panels = "".join(endpoint(k, report, cases) for k in ENDPOINTS)

    def order(law):
        return list(GROUPS).index(cases[law][0][0]["group"]), law

    studies = "".join(individual(cases[k]) for k in sorted(cases, key=order))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Round 7 | Paired synthetic studies</title><style>{STYLE}</style></head>
<body><main><header><div class="kicker">Round 7 · V3.5 · Synthetic evidence</div>
<h1>{title}</h1>
<p>Two estimators on the same 50 synthetic studies. The candidate passed {passing} of {len(GATES)} criteria. A switch requires all of them. The reference includes shared repairs. Neither method has been validated here on real patients.</p>
<nav><a href="#effects">Main comparisons</a><a href="#support">Safety and decision</a><a href="#cases">Explore every draw</a></nav></header>
<div id="effects"><section><h2>Reading the figures</h2><p>Changes are candidate minus reference. Left of zero means lower error. Each dot is a paired draw. The diamond is the scenario mean. The two panels use separate axes.</p>
<p>We average the paired draws within each scenario, then give represented scenarios equal weight. The Monte Carlo standard error describes variation across draws of those fixed scenarios. Withheld and advisory estimates leave gaps in the comparison. A dash means unavailable.</p></section>{panels}</div>
<div id="support">{safety(report)}</div>
<section id="cases"><h2>All 50 studies</h2><p>Expand a scenario for five matched draws. Ref is the reference and Cand is the candidate. A hit means that the interval includes the true population effect. Open means a positive gate coefficient or nonconstant predicted effects. PEHE measures root mean squared error in patient effects. Flat PEHE uses the method’s own ATE for every query.</p>
<p>Warnings count patients once per draw and method. An ambiguous match counts as a warning. “Right cause” counts unsupported patients flagged for their actual support gap.</p>{studies}</section>
<footer>Frozen prediction commit <code>{escape(report["prediction_commit"])}</code><br>
Source commit <code>{escape(report["source_commit"])}</code></footer>
</main></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(render(*load(args.results)))
