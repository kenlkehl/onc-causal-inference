"""Render an offline companion to the prespecified Round 8 comparison.

Run with python -I -B contrast_view.py RESULTS_DIRECTORY > compare.html.
The view contains no learner imports and uses no external resources.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import fmean

ORDER = (
    "sequence_vs_off",
    "presence_vs_off",
    "bag_vs_presence",
    "sequence_vs_bag",
    "bag_vs_off",
    "wide_vs_off",
)
TITLES = (
    "All encounter information",
    "Observation and utilization",
    "Unordered coded content",
    "Content in time",
    "Capture plus unordered content",
    "Manual screening on the controls",
)
NAMES = {
    "off": "Off",
    "presence": "Presence",
    "bag": "Bag",
    "sequence": "Sequence",
    "wide": "Wide",
}
GROUPS = ("null", "powered", "weak", "structural", "control")
LABELS = {
    "null": "Null",
    "powered": "Powered",
    "weak": "Weak",
    "structural": "Structural",
    "control": "Control",
}
GATES = {
    "adjustment": "Population effect error",
    "heterogeneity": "Conditional effect error",
    "no_new_null_open": "Null openings",
    "no_new_null_miss": "Null interval misses",
    "no_lost_hit": "Lost interval hits",
    "no_new_false_suppression": "New withdrawals or advisories",
    "no_added_support_misses": "Missed warnings or structural releases",
    "no_lost_correct_cause": "Warnings by cause",
    "no_new_false_flags": "False warnings",
    "structural_withholding": "Structural withdrawals",
    "compatible_ranges": "Compatible ranges",
    "public_checks": "Public robustness checks",
    "identical_controls": "Control invariance",
    "additional_checks": "Safeguard checks",
    "sequence_activation": "Chronology activation",
}


def fmt(value, prec=4, signed=False):
    if value is None or value == "":
        return "—"
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Unexpected nonfinite entry")
    if 0 < abs(x) < 0.5 * 10 ** (-prec):
        return format(x, "+.2g" if signed else ".2g").replace("-", "−")
    return format(x, ("+" if signed and x != 0 else "") + f".{prec}f").replace("-", "−")


def change(value):
    if value is None or value == "":
        return "—"
    v = float(value)
    kind = "gain" if v < 0 else "loss" if v > 0 else ""
    return f'<span class="{kind}">{fmt(v, signed=True)}</span>'


def yes(record, k):
    x = record[k]
    if x not in ("True", "False"):
        raise ValueError(f"Unexpected boolean {k}")
    return x == "True"


def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def endpoint(detail, what):
    pairs = detail["paired"]
    expected = detail["eligible"]
    laws = detail["laws"]
    a, b = fmt(detail["reference"]), fmt(detail["candidate"])
    title = f"<h3>{what}</h3><b>{change(detail['delta'])}</b>"
    count = f"{pairs} / {expected} pairs"
    box = f'<div class="top">{title}<p>{a} → {b}</p><small>{count} · MCSE {fmt(detail["conditional_mcse"])}</small></div>'
    vals = [abs(d["delta"]) for d in laws if d["delta"] is not None]
    maxval = max(vals, default=0.0) or 1.0
    rows = []
    for d in laws:
        delta = d["delta"]
        point = ""
        if delta is not None:
            pos = 50 + 46 * delta / maxval
            color = "blue" if delta < 0 else "orange" if delta > 0 else "gray"
            point = (
                f'<span class="stick {color}" style="left:{min(50, pos):.5f}%;width:{abs(pos - 50):.5f}%"></span>'
                f'<span class="dot {color}" style="left:{pos:.5f}%"></span>'
            )
        rows.append(
            f'<tr><th scope="row">{escape(d["law"])}</th><td>{d["paired"]}/{d["eligible"]}</td>'
            f"<td>{d['better']}/{d['equal']}/{d['worse']}</td><td>{fmt(d['reference'])}</td>"
            f'<td>{fmt(d["candidate"])}</td><td>{change(delta)}</td><td class="graph"><div class="axis">{point}</div></td></tr>'
        )
    table = (
        f'<h3>{what} by law</h3><div class="scroll"><table><thead><tr><th>Law</th><th>Pairs</th><th>Lower / Tie / Higher</th>'
        '<th>Base</th><th>Added</th><th>Change</th><th class="graph">← Lower &nbsp; 0 &nbsp; Higher →</th></tr></thead>'
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    return box, table


def status(row):
    if yes(row, "withheld"):
        return "Withheld"
    state = "Advisory" if yes(row, "advisory") else "Released"
    if not yes(row, "identifiable"):
        return state
    return state + (" · hit" if yes(row, "hit") else " · miss")


def item(row):
    if yes(row, "withheld"):
        return (
            "[" + fmt(row["bound_lo"], 3) + ", " + fmt(row["bound_hi"], 3) + "]"
            if row["bound_lo"]
            else "—"
        )
    return (
        fmt(row["ate"], 3)
        + " ["
        + fmt(row["low"], 3)
        + ", "
        + fmt(row["high"], 3)
        + "]"
    )


def support_text(row):
    if not int(row["unsupported"]):
        return f"{int(row['fp'])} false flags"
    return (
        f"{int(row['tp'])}/{int(row['unsupported'])} flagged · "
        f"{int(row['correct_cause_tp'])} correct cause · {int(row['fp'])} false"
    )


def details(rows, cells):
    group = rows[0]["group"]
    law = rows[0]["law"]
    ordered = sorted(rows, key=lambda r: int(r["draw"]))
    if [int(r["draw"]) for r in ordered] != list(range(8)):
        raise ValueError("Incomplete draw roster")
    pair_count = 0
    tr = []
    for p in ordered:
        left, right = (cells[p["key"], p[q]] for q in ("base", "added"))
        if any(
            (r["law"], r["draw"], r["group"]) != (law, p["draw"], group)
            for r in (left, right)
        ):
            raise ValueError("Mismatched pair")
        pair_count += yes(p, "comparable")
        notices = []
        for field, desc in (
            ("new_null_open", "new null opening"),
            ("lost_hit", "lost interval hit"),
            ("new_null_miss", "new null miss"),
            ("new_advisory", "new advisory"),
            ("new_suppression", "new withdrawal"),
            ("new_support_release", "new structural release"),
        ):
            if yes(p, field):
                notices.append(desc)
        if p["changed_effect"] == "True":
            notices.append("effect changed")
        flags = " / ".join(
            str(int(p[k]))
            for k in ("new_misses", "new_cause_misses", "new_false_flags")
        )
        for label, r in (("base", left), ("added", right)):
            if r["reason"]:
                notices.append(label + " · " + escape(r["reason"]))
            if r["contains_range"] == "True":
                notices.append(label + " range covered")
        tr.append(
            f'<tr><th scope="row">{int(p["draw"])}</th><td>{status(left)}<br>{item(left)}<br><small>{support_text(left)}</small></td>'
            f"<td>{status(right)}<br>{item(right)}<br><small>{support_text(right)}</small></td><td>{change(p['delta_scaled_abs_ate'])}</td>"
            f'<td>{change(p["delta_scaled_pehe"])}</td><td>{flags}</td><td class="wrap">{", ".join(notices) or "—"}</td></tr>'
        )
    note = (
        "No identifiable loss" if group == "structural" else f"{pair_count} of 8 paired"
    )
    target = (
        "compatible range ["
        + fmt(left["compatible_lo"], 3)
        + ", "
        + fmt(left["compatible_hi"], 3)
        + "]"
        if group == "structural"
        else "target " + fmt(left["ate_target"], 3)
    )
    return (
        f'<details class="law"><summary><strong>{escape(law)}</strong> <span>{LABELS[group]} · {escape(left["outcome"])} · {note}</span></summary>'
        f"<p>Original units for ATE and intervals or bounds · {target} · scale {fmt(left['scale'], 3)}</p>"
        '<div class="scroll"><table><thead><tr><th>Draw</th><th>Base ATE</th><th>Added ATE</th><th>Δ error</th><th>Δ PEHE</th>'
        "<th>New support errors</th><th>Selected changes</th></tr></thead><tbody>"
        + "".join(tr)
        + "</tbody></table></div></details>"
    )


def render_contrast(ordinal, key, d, rows, cells):
    base, added = d["base"], d["added"]
    prefix = "control_" if added == "wide" else ""
    mean, table = endpoint(
        d["endpoints"][prefix + "adjustment"], "Absolute population ATE error"
    )
    pehe, other = endpoint(
        d["endpoints"][prefix + "heterogeneity"], "Conditional effect RMSE (PEHE)"
    )
    by_law = defaultdict(list)
    for r in rows:
        by_law[r["law"]].append(r)
        if r["base"] != base or r["added"] != added:
            raise ValueError("Wrong comparison")
    if len(rows) != d["paired_studies"]:
        raise ValueError("Wrong roster size")
    for endpoint_name in (prefix + "adjustment", prefix + "heterogeneity"):
        measure = (
            "delta_scaled_pehe"
            if "heterogeneity" in endpoint_name
            else "delta_scaled_abs_ate"
        )
        for law in d["endpoints"][endpoint_name]["laws"]:
            vals = [
                float(r[measure]) for r in by_law[law["law"]] if yes(r, "comparable")
            ]
            if (
                len(vals) != law["paired"]
                or (
                    vals
                    and not math.isclose(
                        fmean(vals), law["delta"], abs_tol=1.0e-12, rel_tol=1.0e-12
                    )
                )
                or (not vals and law["delta"] is not None)
            ):
                raise ValueError("Law mean mismatch")
    safety = []
    for f, label in (
        ("lost_hit", "Lost interval hits"),
        ("new_null_open", "New null openings"),
        ("new_suppression", "New withdrawals"),
        ("new_advisory", "New advisories"),
    ):
        n = sum(yes(r, f) for r in rows)
        safety.append(f"<div><b>{n}</b>{label}</div>")
    for f, label in (
        ("new_misses", "Lost warnings"),
        ("new_cause_misses", "Lost cause flags"),
        ("new_false_flags", "New false flags"),
    ):
        n = sum(int(r[f]) for r in rows)
        safety.append(f"<div><b>{n}</b>{label}</div>")
    families = "".join(
        details(g, cells)
        for g in sorted(
            by_law.values(), key=lambda g: (GROUPS.index(g[0]["group"]), g[0]["law"])
        )
    )
    label = (
        "Primary" if ordinal == 0 else "Exploratory" if added == "wide" else "Secondary"
    )
    return (
        f'<details class="comparison" id="{key}" {"open" if ordinal == 0 else ""}><summary><span class="number">{ordinal + 1:02d}</span>'
        f'<strong>{NAMES[base]} → {NAMES[added]}</strong><span>{TITLES[ordinal]}</span><span class="tag">{label}</span></summary>'
        '<div class="body"><div class="metrics">'
        + mean
        + pehe
        + "</div>"
        + table
        + other
        + '<h3>Changes in safety</h3><div class="safety">'
        + "".join(safety)
        + "</div>"
        "<p>First four counts are studies. Last three are patient flags. The same failure can appear in more than one count. An unassessed mechanism cannot establish support.</p>"
        "<h3>All draws</h3><p>Select a law to inspect its eight pairs. A dash means no value. The two changes are scaled errors on joint releases. The three support counts give lost warnings, lost correct-cause warnings and new false flags, in order.</p>"
        + families
        + "</div></details>"
    )


STYLE = """
:root{color-scheme:light;background:#f3f4ef;color:#182f3c;font:16px/1.5 system-ui,sans-serif}
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:42px 28px 72px}
h1,h2,h3,p{margin:0}h1{font:600 clamp(32px,5vw,57px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:10px 0 18px}
h2{font-size:21px}h3{font-size:16px;margin:24px 0 8px}p{max-width:89ch;margin:8px 0 18px;color:#41545c}
header{border-top:4px solid #223b47;padding-top:18px}.eyebrow,.tag{letter-spacing:.095em;text-transform:uppercase;font-size:12px;font-weight:650}
header section{border-left:4px solid #bb5c22;padding:14px 20px;background:#fff9ed;margin:18px 0}section p{margin-bottom:0}
a{color:#025d77}details>summary{list-style:none;cursor:pointer;position:relative;padding:18px 38px 18px 20px;align-items:center;gap:16px;display:flex}
summary::-webkit-details-marker{display:none}summary:after{content:'+';position:absolute;right:15px;top:50%;transform:translateY(-50%);font-size:23px}
details[open]>summary:after{content:'−'}summary:hover{background:#edf5f5}summary:focus-visible{outline:3px solid #00789a}
.comparison{background:#fff;border:1px solid #d1dadd;margin:12px 0;border-radius:8px}
.comparison>summary>strong{font-size:18px;min-width:199px}.tag{margin-left:auto}.number{color:#647681;font-variant-numeric:tabular-nums}
.body{padding:0 24px 23px}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.top{padding:15px 20px;background:#f1f6f5;border-top:2px solid #29566b}.top h3{margin-top:0}
.top b{font-size:30px}.top p{margin:2px 0}.top b,table,.safety{font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
td,th{text-align:right;padding:8px 11px;border-bottom:1px solid #e0e6e8}th:first-child{text-align:left;padding-left:0}
thead th{font-size:13px;color:#485e68}tbody th{font-weight:550}tr:hover{background:#f5f7f7}
.graph{min-width:180px;width:26%;text-align:center}.axis{position:relative;height:18px;background:linear-gradient(to right,#edf6fa 49.7%,#8a979f 49.7%,#8a979f 50.3%,#fdf4e9 50.3%)}
.dot,.stick{position:absolute;display:block;top:7px;height:4px}.dot{width:8px;height:8px;border-radius:50%;margin-left:-4px;top:5px}
.blue{background:#046e8a}.orange{background:#b94c16}.gray{background:#34464e}.gain{color:#006581}.loss{color:#a13c08}
.safety{display:flex;flex-wrap:wrap;gap:18px;border-top:1px solid #dbe3e6;padding:10px 0}
.safety div{min-width:117px;flex:1;font-size:12px;color:#385161}.safety b{font-size:22px;display:block;color:#142e3c}
.law{border-top:1px solid #dbe3e6}.law summary{padding:12px 30px 12px 0}.law summary span{font-size:14px;color:#435961;margin-left:auto}
.law p,footer,small{font-size:14px;color:#53666d}.law table{margin-bottom:18px}.wrap{white-space:normal;min-width:160px;text-align:left}footer{margin-top:32px}
@media(max-width:760px){body{padding:16px 10px 36px}details>summary{gap:6px 10px;flex-wrap:wrap;padding-left:12px}
.comparison>summary>strong{min-width:0}.metrics{grid-template-columns:1fr;gap:10px}.tag{margin-left:0}.body{padding:0 12px 16px}
.law summary span{margin-left:0}.graph{min-width:135px}.number{display:none}}
@media print{body{padding:0;color:black;background:#fff}.scroll{overflow:visible}tr,.metrics,.safety{break-inside:avoid}table{font-size:9px}td,th{padding:3px}}
"""


def main(directory):
    scores = json.loads((directory / "summary.json").read_bytes())
    cells = records(directory / "cells.csv")
    pairs = records(directory / "paired.csv")
    lookup = {(r["key"], r["method"]): r for r in cells}
    if (
        len(lookup) != len(cells)
        or len(cells) != scores["jobs"]
        or scores["primary"] != ORDER[0]
    ):
        raise ValueError("Invalid score cells")
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["added"] + "_vs_" + pair["base"]].append(pair)
    if set(groups) != set(ORDER) or set(groups) != set(scores["contrasts"]):
        raise ValueError("Missing comparison")
    reason = " · ".join(GATES[k] for k in scores["failed_gates"])
    headline = (
        "All required gates passed"
        if scores["provisional_switch"]
        else "Retain the off comparator"
    )
    print(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Encounter histories · Round 8</title><style>{STYLE}</style></head><body>
<header><div class="eyebrow">Round 8 &nbsp; / &nbsp; V3.5 &nbsp; / &nbsp; Synthetic studies</div>
<h1>What did encounter histories add?</h1>
<p>{scores["cases"]} studies across 12 laws · {scores["jobs"]} fits · {len(pairs)} paired comparisons</p>
<section><h2>{headline}</h2><p>{"Failed gates include " + reason if reason else "The decision concerns this simulation panel only."}</p></section></header>
<p><strong>Read each comparison from left to right.</strong> Negative changes favor the added input.
Losses are divided by each law’s outcome scale. The first panel compares sequence against off. Each law has eight draws.
Presence captures observation and timing, bag adds codes and settings, and sequence adds their placement in time.
Wide is a separate tabular experiment.</p>
<p>Means give equal weight to laws, using joint releases within each. MCSE describes uncertainty across draws conditional on these laws and joint release.
Each chart uses its own symmetric scale. Counts show how often the second method had lower, identical or higher loss than the first. See <a href="report.md">the report</a> for safety and missing pairs.</p>
<main>""")
    for i, key in enumerate(ORDER):
        print(render_contrast(i, key, scores["contrasts"][key], groups[key], lookup))
    print(
        "<"
        + '/main><footer><a href="protocol.md">Plan</a> · <a href="public_tables.md">Public checks</a> · <a href="results/summary.json">Machine-readable results</a> · <a href="results/paired.csv">All pairs</a> · <a href="use.md">Use the encounter input</a></footer></body></html>'
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
