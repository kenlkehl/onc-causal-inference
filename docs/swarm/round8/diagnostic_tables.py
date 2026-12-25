"""Render supplemental summaries of Round 8 stored scores. Never train or score.

Inputs are the published results directory and the JSON from weight_diagnostics.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, stdev

MODES = ("off", "presence", "bag", "sequence")
METHODS = (*MODES, "wide")
DISTANCES = ("capture", "recent", "words", "capture_words", "recent_words")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def yes(row, field):
    return {"True": True, "False": False}[row[field]]


def key(r):
    return r["law"], int(r["draw"]), r["method"]


def short(law):
    return law.removeprefix("r8_")


def show(v):
    if v is None:
        return "—"
    if type(v) is not float:
        return str(v)
    require(isfinite(v), "Non-finite diagnostic")
    if abs(v) < 1e-12:
        return "0"
    if abs(v) < 0.0005:
        return f"{v:.2g}"
    return f"{v:.3f}"


def line(*fields):
    print("| " + " | ".join(map(show, fields)) + " |")


def header(*fields):
    print()
    line(*fields)
    line("---", *(["---:"] * (len(fields) - 1)))


def mean(seq):
    v = list(seq)
    return fmean(v) if v else None


def avg(rows, field):
    return mean(float(r[field]) for r in rows if r.get(field) not in (None, ""))


def add(rows, field):
    return sum(int(r[field]) for r in rows)


def datasets(folder, weights_path):
    all_rows = read(folder / "cells.csv")
    states = read(folder / "query_feed.csv")
    diagnostics = json.loads(weights_path.read_text(encoding="utf-8"))
    data = {key(r): r for r in all_rows}
    weights = {key(w): w for w in diagnostics}
    require(
        len(all_rows) == len(data) == len(weights) == len(diagnostics) == 400,
        "Cell count",
    )
    require(data.keys() == weights.keys(), "Missing weight record")
    for k, r in data.items():
        w = weights[k]
        expected = (
            "withheld"
            if yes(r, "withheld")
            else "advisory"
            if yes(r, "advisory")
            else "released"
        )
        require(
            w["status"] == expected
            and r["group"] == w["group"]
            and w["outcome"] == r["outcome"],
            "Cell mismatch",
        )
        require(
            yes(r, "joint_eligible")
            == (expected == "released" and yes(r, "identifiable")),
            "Eligibility",
        )
        if yes(r, "identifiable") and yes(r, "released"):
            if "missing" in w:
                continue
            require(
                isclose(
                    w["standardized_error"], float(r["scaled_signed"]), abs_tol=1e-12
                ),
                "ATE mismatch",
            )
            require([a["arm"] for a in w["arms"]] == [0, 1], "Arm mismatch")
            for a in w["arms"]:
                arm = a["arm"]
                require(
                    isclose(
                        a["target"]["ess"],
                        float(r[f"effective_arm{arm}"]),
                        abs_tol=1e-8,
                    ),
                    "ESS mismatch",
                )
                require(
                    isclose(
                        a["target"]["mass"],
                        1 + float(r[f"mass_error{arm}"]),
                        abs_tol=1e-9,
                    ),
                    "Mass mismatch",
                )
                require(
                    set(a["target"]["distances"]).issubset(DISTANCES),
                    "Unexpected distance",
                )
    n = Counter()
    for r in states:
        cell = data[key(r)]
        require(
            r["group"] == cell["group"]
            and yes(r, "eligible") == yes(cell, "joint_eligible"),
            "Feed status",
        )
        require(int(r["n"]) == int(cell["query_" + r["feed"]]), "Feed count")
        n[key(r)] += int(r["n"])
    for k, r in data.items():
        require(
            n[k] == (0 if r["group"] == "control" else int(r["q"])), "Feed denominator"
        )
    return data, weights, states


def grouped(data):
    laws = list(dict.fromkeys(law for law, _, _ in data))
    for law in laws:
        for method in METHODS:
            subset = [r for (l, _, m), r in data.items() if l == law and m == method]
            if not subset:
                continue
            require(len(subset) == 8, "Unexpected number of draws")
            yield short(law), method, subset


def intervals(data):
    print("## Population effects and intervals\n")
    print(
        "Each row covers eight scheduled draws of one identifiable law. Include all returned points, even advisories. Held counts withdrawals. Hits use the population target. Open counts a positive gate coefficient or a nonconstant predicted effect. Bias is the mean signed ATE error. SD is its sample standard deviation. SE is the average reported standard error. Units are probabilities, score points or days. Eight draws give little precision for estimating coverage."
    )
    header(
        "Law",
        "Mode",
        "Held",
        "Advisory",
        "Hits / returned",
        "Open",
        "Truth",
        "Bias",
        "SD",
        "SE",
        "Width",
    )
    for law, method, rows in grouped(data):
        if not yes(rows[0], "identifiable"):
            continue
        returned = [r for r in rows if yes(r, "released")]
        hits = sum(yes(r, "hit") for r in returned)
        line(
            law,
            method,
            len(rows) - len(returned),
            sum(yes(r, "advisory") for r in returned),
            f"{hits}/{len(returned)}",
            sum(yes(r, "opened") for r in returned),
            float(rows[0]["ate_target"]),
            avg(returned, "ate_error"),
            stdev(float(r["ate_error"]) for r in returned)
            if len(returned) >= 2
            else None,
            avg(returned, "ate_se"),
            avg(returned, "interval_width"),
        )


def effects(data):
    print("\n## Individual contrasts\n")
    print(
        "For non-null identifiable studies, use each mode’s own releases without advisories. Compare PEHE to always predicting that fit’s ATE. Win counts strict improvements over this constant. Centered PEHE removes the mean query error. SDs use query patients. Correlation is averaged only over draws where both vectors vary. Nuisance columns show query arm and propensity RMSE. For comparing modes, use the [paired results](compare.html) whenever denominators differ."
    )
    header(
        "Law",
        "Mode",
        "N",
        "Win",
        "PEHE",
        "Constant",
        "Centered",
        "True SD",
        "Pred. SD",
        "Correlation",
        "Defined",
        "Arm",
        "Propensity",
    )
    for law, method, rows in grouped(data):
        if yes(rows[0], "null") or not yes(rows[0], "identifiable"):
            continue
        selected = [r for r in rows if yes(r, "joint_eligible")]
        line(
            law,
            method,
            len(selected),
            sum(float(r["scaled_gain_vs_flat"]) > 0 for r in selected),
            *(
                avg(selected, f)
                for f in (
                    "pehe",
                    "flat_pehe",
                    "centered_pehe",
                    "true_sd",
                    "pred_sd",
                    "pearson",
                )
            ),
            sum(bool(r["pearson"]) for r in selected),
            avg(selected, "arm_rmse"),
            avg(selected, "prop_rmse"),
        )


def support(data):
    print("\n## Partial identification\n")
    print(
        "Each row covers all eight structural requests. Range counts reports containing the whole compatible population interval. Truth counts returned identification bounds containing the chosen completion. Ordinary confidence intervals earn no credit here. For localization, Correct counts warnings of the relevant kind on affected query patients. Either also counts the other warning. False counts any warning on supported patients. Ambiguous flags are counted separately and can coexist with warnings."
    )
    header(
        "Law",
        "Mode",
        "Held",
        "Range",
        "Truth",
        "Affected",
        "Correct",
        "Either",
        "Supported",
        "False",
        "Ambiguous on affected",
        "Ambiguous on supported",
    )
    for law, method, rows in grouped(data):
        if yes(rows[0], "identifiable"):
            continue
        line(
            law,
            method,
            sum(yes(r, "withheld") for r in rows),
            sum(r["contains_range"] == "True" for r in rows),
            sum(r["bound_covers_truth"] == "True" for r in rows),
            add(rows, "unsupported"),
            add(rows, "correct_cause_tp"),
            add(rows, "tp"),
            add(rows, "q") - add(rows, "unsupported"),
            add(rows, "fp"),
            add(rows, "ambiguous_tp"),
            add(rows, "ambiguous_fp"),
        )


def feed_table(states):
    print("\n## Query patients by observation state\n")
    print(
        "Pool eligible patients within each group and feed state across draws. Each patient has equal weight here. Require a regular release in all four modes. Denominators differ from the primary law-weighted comparison. PEHE is the square root of pooled squared errors after dividing each error by its law’s outcome SD. Missing means no feed access. Empty means access with no recorded visits. Patients in these categories differ across and within laws. The table cannot identify the effect of changing availability for a given patient."
    )
    groups = defaultdict(dict)
    for r in states:
        if r["group"] != "structural":
            groups[(r["group"], r["feed"], r["law"], r["draw"])][r["method"]] = r
    header(
        "Group",
        "Feed",
        "All patients",
        "Common patients",
        "Common draws",
        "Off",
        "Presence",
        "Bag",
        "Sequence",
    )
    for g in ("null", "powered", "weak"):
        for feed in ("missing", "empty", "populated"):
            matches = [d for k, d in groups.items() if k[:2] == (g, feed)]
            for d in matches:
                require(
                    set(d) == set(MODES) and len({r["n"] for r in d.values()}) == 1,
                    "Feed mismatch",
                )
            selected = [
                d for d in matches if all(yes(r, "eligible") for r in d.values())
            ]
            n = sum(int(d["off"]["n"]) for d in selected)
            vals = [
                sqrt(
                    sum(
                        int(d[m]["n"]) * float(d[m]["scaled_pehe"]) ** 2
                        for d in selected
                    )
                    / n
                )
                if n
                else None
                for m in MODES
            ]
            line(
                g,
                feed,
                sum(int(d["off"]["n"]) for d in matches),
                n,
                len(selected),
                *vals,
            )


def balance(data, weights):
    print("\n## What the targeting weights balance\n")
    print(
        "Use context records only. The [method note](balance.md) gives the equations. The targets are the update weights reconstructed from out-of-fold arrays and checked against saved mass and effective sample size (ESS). Inverse uses clipped inverse propensities. Unweighted uses the empirical arm. The latter two are diagnostic comparisons. No alternative estimate has been fitted."
    )
    print(
        "\nEach number is a mean over arms and draws. Mass error is the absolute difference between the arm weight sum divided by context size and one. The unweighted mass is the empirical arm proportion. Distances to context means are normalized by the root mean squared distance from the context mean. Lower values mean closer balance on that feature map. Such balance cannot establish exchangeability. Constant and numerically unstable maps are excluded. Counts give the number of available distances for each map in column order."
    )
    header(
        "Group",
        "Mode",
        "Weights",
        "Arms",
        "Mass error",
        "ESS",
        "Capture",
        "Recent",
        "Words",
        "Capture × words",
        "Recent × words",
        "Counts",
    )
    for group in ("null", "powered", "weak", "control"):
        methods = ("off", "wide") if group == "control" else MODES
        cases = [
            (law, d)
            for (law, d, m), r in data.items()
            if m == "off" and r["group"] == group
        ]
        common = [
            (law, d)
            for law, d in cases
            if all(
                weights[law, d, m]["status"] == "released"
                and "arms" in weights[law, d, m]
                for m in methods
            )
        ]
        for method in methods:
            records = [weights[law, d, method] for law, d in common]
            arms = [a for w in records for a in w["arms"]]
            for action in ("unweighted", "inverse", "target"):
                if action == "unweighted" and method != "off":
                    continue
                items = [a[action] for a in arms]
                distances = [x["distances"] for x in items]
                counts = "/".join(
                    str(sum(k in row for row in distances)) for k in DISTANCES
                )
                line(
                    group,
                    "all" if action == "unweighted" else method,
                    action,
                    len(items),
                    mean(abs(x["mass"] - 1) for x in items),
                    avg(items, "ess"),
                    *(avg(distances, k) for k in DISTANCES),
                    counts,
                )
    used = [a for w in weights.values() for a in w.get("arms", [])]
    missing = Counter(w["missing"] for w in weights.values() if "missing" in w)
    fallback = sum(a["source"] == "inverse fallback" for a in used)
    print(
        "\nThe distance table requires an ordinary release with verified weights for all four encounter modes, or for off and wide on controls. Structural cases are excluded. All modes in a group use the same rows."
    )
    print(
        f"\nAcross all identifiable releases including advisories, {len(used)} arm records passed the weight checks. Of those, {fallback} required an inverse fallback to match the recorded update. Unverified releases totaled {sum(missing.values())}."
    )
    for reason, count in sorted(missing.items()):
        print(f"\n- {reason} in {count} fits.")
    print("\n### Components of signed error\n")
    print(
        "The following means include each mode’s own identifiable releases with verified weights, including advisories. The denominator includes all returned points on that law. Units are outcome SDs. Mix is the context effect minus the population effect. Residual is the weighted imbalance of arm regression error, treated minus control. Noise is the arm difference in normalized weighted deviations of responses from true arm means. Remainder captures departures from the continuous identity, including the binary targeting link. For RMST, noise and remainder are omitted because observed follow-up time is not a complete response. Components can cancel. They do not identify the effect of changing the weight model."
    )
    header(
        "Law",
        "Mode",
        "Verified / returned",
        "Error",
        "Mix",
        "Residual",
        "Noise",
        "Remainder",
    )
    for law, method, rows in grouped(data):
        if not yes(rows[0], "identifiable"):
            continue
        selected = [weights[key(r)] for r in rows if "arms" in weights[key(r)]]
        line(
            law,
            method,
            f"{len(selected)}/{sum(yes(r, 'released') for r in rows)}",
            *(
                avg(selected, k)
                for k in (
                    "standardized_error",
                    "composition",
                    "residual_imbalance",
                    "weighted_noise",
                    "nonlinear_remainder",
                )
            ),
        )


def concentration(data):
    """Descriptive checks only, specified after seeing the official results."""
    print("\n## Where the differences come from\n")
    print(
        "These post hoc summaries restrict all four encounter modes to the same regular releases. The ATE table shows mean scaled absolute error. Each law has equal weight in the first aggregate row, even where only some draws qualify. Equal family weight first averages laws in the same family, so the two knee laws together count once. The last row excludes both. The protocol’s full denominators and decision stand. Lower error is better."
    )
    common = defaultdict(list)
    family = {}
    for (law, d, m), r in data.items():
        if m != "off" or r["group"] not in ("null", "powered", "weak"):
            continue
        rows = {mode: data[law, d, mode] for mode in MODES}
        if all(yes(row, "joint_eligible") for row in rows.values()):
            common[law].append(rows)
            family[law] = r["family"]
    require(len(common) == 8, "Missing common laws")
    summaries = {}
    header(
        "Study",
        "Draws",
        "Off",
        "Presence",
        "Bag",
        "Sequence",
        "Sequence − off",
        "Sequence − bag",
    )

    def display(label, n, a):
        line(
            label,
            n,
            *(a[m] for m in MODES),
            a["sequence"] - a["off"],
            a["sequence"] - a["bag"],
        )

    for law, samples in common.items():
        a = {
            m: fmean(float(values[m]["scaled_abs_ate"]) for values in samples)
            for m in MODES
        }
        summaries[law] = a
        display(short(law), len(samples), a)
    families = sorted(set(family.values()))
    require(
        len(families) == 7 and list(family.values()).count("knee") == 2,
        "Unexpected families",
    )
    n = sum(map(len, common.values()))
    display(
        "Equal laws", n, {m: fmean(a[m] for a in summaries.values()) for m in MODES}
    )
    display(
        "Equal families",
        n,
        {
            m: fmean(
                fmean(a[m] for law, a in summaries.items() if family[law] == f)
                for f in families
            )
            for m in MODES
        },
    )
    others = [law for law in common if family[law] != "knee"]
    display(
        "Without knee",
        sum(len(common[l]) for l in others),
        {m: fmean(summaries[l][m] for l in others) for m in MODES},
    )

    print("\n### Error around the query mean\n")
    print(
        "Mean squared error for predicted conditional effects splits into two terms. Centered error describes the pattern across patients after removing each vector’s mean. The other term is squared error in the query mean, which may differ from error in the population effect. Divide each square by the outcome variance and average across draws. These are mean squares, so the numbers differ from mean PEHE. The final two groups summarize all four powered laws and the one weak law."
    )
    header("Study or group", "Mode", "Draws", "Total", "Centered", "Query mean")
    samples = [
        (short(law), v)
        for law, v in common.items()
        if v[0]["off"]["group"] in ("powered", "weak")
    ]
    for label, rows in samples + [
        (g, [a for _, r in samples for a in r if a["off"]["group"] == g])
        for g in ("powered", "weak")
    ]:
        for mode in ("off", "sequence"):
            r = [x[mode] for x in rows]
            total = fmean(float(x["scaled_pehe"]) ** 2 for x in r)
            centered = fmean(
                (float(x["centered_pehe"]) / float(x["scale"])) ** 2 for x in r
            )
            level = fmean(
                (float(x["query_mean_error"]) / float(x["scale"])) ** 2 for x in r
            )
            require(
                isclose(total, centered + level, abs_tol=1e-10),
                "Inconsistent effect decomposition",
            )
            line(
                label, mode, len(rows), *(f"{z:.6f}" for z in (total, centered, level))
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    data, weights, states = datasets(args.results, args.weights)
    print("# Round 8 supplementary diagnostics")
    print(
        "\nRead the [decision](report.md) and [paired comparisons](compare.html) first. This supplement describes outcomes, patient groups and calibration using the fixed [scores](results/summary.json) and [weight diagnostics](weights.json). Denominators are specific to each table. A dash means undefined or unavailable. Values below 1e−12 in absolute magnitude display as zero.\n"
    )
    intervals(data)
    effects(data)
    concentration(data)
    support(data)
    feed_table(states)
    balance(data, weights)


if __name__ == "__main__":
    main()
