"""Build an offline comparison from aggregate results. Reads no patient rows."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

OUTCOMES = ("binary", "continuous", "rmst")
FIELDS = (
    "cate",
    "avg",
    "within",
    "gain",
    "cerr",
    "terr",
    "ccal",
    "tcal",
    "pred",
    "sd",
    "cbias",
    "tbias",
    "slope",
    "cslope",
    "tslope",
)
TEMPLATE = Path(__file__).with_suffix(".html.in")


def rows(file):
    with file.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def summary(row):
    v = {}
    for k in FIELDS:
        if row[k] == "" and k in ("gain", "slope", "cslope", "tslope"):
            v[k] = None
        else:
            x = float(row[k])
            if not math.isfinite(x):
                raise ValueError("nonfinite metric")
            v[k] = round(x, 7)
    n = int(row["cases"])
    if (
        n <= 0
        or min(
            v[k]
            for k in (
                "cate",
                "avg",
                "within",
                "ccal",
                "tcal",
                "cerr",
                "terr",
                "pred",
                "sd",
            )
        )
        < 0
    ):
        raise ValueError("invalid errors or counts")
    if not math.isclose(
        v["cate"] ** 2, v["avg"] ** 2 + v["within"] ** 2, rel_tol=2.0e-5, abs_tol=1.0e-7
    ):
        raise ValueError("effects not decomposed on the same patients")
    v["cases"] = n
    return v


def tables(sources, subsets, methods):
    """Map (subset,endpoint) to named, fully paired summaries."""
    data = defaultdict(lambda: defaultdict(dict))
    for folder, choose in sources:
        for file, axis in subsets:
            for r in rows(folder / (file + ".csv")):
                tag = choose(r)
                if tag is None:
                    continue
                if tag not in methods or r["ot"] not in OUTCOMES:
                    raise ValueError("unknown series")
                key = axis + "=" + r[axis] if axis else "all"
                cell = data[key][r["ot"]]
                if tag in cell:
                    raise ValueError("ambiguous series")
                cell[tag] = summary(r)
    if "all" not in data:
        raise ValueError("missing overall comparison")
    for item in data.values():
        if set(item) != set(OUTCOMES):
            raise ValueError("incomplete outcome set")
        for cell in item.values():
            if (
                set(cell) != set(methods)
                or len({v["cases"] for v in cell.values()}) != 1
                or len({v["sd"] for v in cell.values()}) != 1
            ):
                raise ValueError("unpaired summaries")
    return data


def development(root, *, full=False):
    methods = {
        "large": "Note reader",
        "blank": "Notes + PFN, amounts hidden",
        "amount": "Notes + PFN, amounts supplied",
        "both": "Notes + dated measurements",
    }

    def select(mapping):
        return lambda r: mapping.get(r["view"]) if r["method"] == "selected" else None

    sources = [
        (
            root / "width15/added",
            select(
                {
                    "learned_fusion": "large",
                    "view_large+view_masked": "blank",
                    "view_large+view_pfn": "amount",
                }
            ),
        ),
        (root / "dev6", select({"learned_fusion+view_series": "both"})),
    ]
    if full:
        methods.update(
            {
                "full_blank": "Notes + larger PFN, amounts hidden",
                "full_value": "Notes + larger PFN, amounts supplied",
                "all_blank": "Both + larger PFN, amounts hidden",
                "all_value": "Both + larger PFN, amounts supplied",
            }
        )
        sources.append(
            (
                root / "whole/summary",
                select(
                    {
                        "view_large+view_masked": "full_blank",
                        "view_large+view_pfn": "full_value",
                        "view_large+view_masked+view_series": "all_blank",
                        "view_large+view_pfn+view_series": "all_value",
                    }
                ),
            )
        )
    data = tables(
        sources, [("overall", ""), ("law", "law"), ("cohort", "cohort")], methods
    )
    return {
        "title": "Development",
        "heading": "What does the explicit number add?",
        "text": "Six cancer cohorts. Each simulated study has 4,096 patients with an observed treatment and outcome, plus 512 new patients. Hiding the amounts removes a numerical input to the PFN reader. Its text, dates and locations of numbers remain available. The original note reader stays in place."
        + (
            " Larger PFN here means training on about four times as many histories, with the same architecture."
            if full
            else ""
        ),
        "methods": methods,
        "base": "blank",
        "focus": "amount",
        "data": data,
        "source": "pfn_numeric_transfer_2026-12-19.md",
    }


def external(root):
    methods = {
        "means": "Study arm means",
        "large": "Note reader",
        "masked": "Notes + PFN, amounts hidden",
        "matched": "Notes + PFN, amounts supplied",
        "amounts": "Notes + PFN, alternate projection",
        "numeric": "Dated measurements",
        "both": "Notes + dated measurements",
        "series_amounts": "Both + PFN, alternate projection",
        "structured": "All 70 documented fields",
    }
    data = tables(
        [
            (
                root / "transport/summary",
                lambda r: r["method"] if r["origin"] == "external" else None,
            )
        ],
        [
            ("overall", ""),
            ("assignment", "assignment"),
            ("law", "law"),
            ("family", "family"),
        ],
        methods,
    )
    return {
        "title": "New cohorts",
        "heading": "Can the reader transfer to different patients?",
        "text": "22 cohorts across six cancers absent from reader training. Fit the treatment model on source cohorts, then score 499 or 500 other people from one different cohort within each cancer. Effects and treatment rules vary. The alternate projection changes how the 80 features are chosen.",
        "methods": methods,
        "base": "large",
        "focus": "matched",
        "data": data,
        "source": "pfn_numeric_transfer_cohorts_2026-12-19.md",
    }


def pathways(root):
    methods = {
        "means": "Study arm means",
        "text": "Note reader",
        "pfn": "Notes + PFN with amounts",
        "lines": "Notes + levels and slopes from text",
        "curves": "Notes + curves from text",
        "series": "Notes + dated measurements",
        "recorded": "Notes + curves from dated measurements",
        "combined": "Notes + both measurement readers",
    }
    data = tables(
        [(root / "pathway/summary", lambda r: r["method"])],
        [("overall", ""), ("law", "law"), ("policy", "policy"), ("cohort", "cohort")],
        methods,
    )
    data = {("law=joint" if k == "law=pair" else k): v for k, v in data.items()}
    return {
        "title": "New trajectories",
        "heading": "What if a different pattern of change matters?",
        "text": "On the six development populations, a separate simulator draws the causes of treatment and outcome directly from repeated measurements. No reader knows which ones. The curves estimate level, trend, bend and scatter from each series. The text version learns measurement types from historical note and measurement pairs. Each study has 4,096 labeled patients and 512 new ones.",
        "methods": methods,
        "base": "pfn",
        "focus": "curves",
        "data": data,
        "source": "pfn_unseen_trajectories_2026-12-19.md",
    }


def unknown_rule(root):
    methods = {
        "direct": "Use the available notes",
        "historical": "Historical adjustment",
        "mixture": "Local calibration",
        "both": "Both adjustments",
        "known": "Known recording rule",
    }
    store = {}
    labels = {"uniform": "uniform", "selected": "volume", "short": "short"}
    for source in ("sensitivity/overall.csv", "calibrated_reader/summary/overall.csv"):
        for r in rows(root / source):
            if r["visibility"] not in labels:
                continue
            if source.startswith("sensitivity"):
                if r["method"] == "projected" and r["budget"] == "1024":
                    tag = "known"
                elif r["method"] in ("direct", "historical", "mixture"):
                    tag = r["method"]
                else:
                    continue
            elif r["method"] == "projected_mixed":
                tag = "both"
            else:
                continue
            cell = store.setdefault(
                "visibility=" + labels[r["visibility"]], {}
            ).setdefault(r["ot"], {})
            if tag in cell:
                raise ValueError("duplicate rule")
            cell[tag] = summary(r)
    if set(store) != {"visibility=" + name for name in labels.values()}:
        raise ValueError("missing recording rules")
    for cases in store.values():
        if set(cases) != set(OUTCOMES):
            raise ValueError("missing recording outcome")
        for block in cases.values():
            if (
                set(block) != set(methods)
                or len({r["sd"] for r in block.values()}) != 1
                or {r["cases"] for r in block.values()} != {30}
            ):
                raise ValueError("unmatched mixed comparison")
    return {
        "title": "Unknown coverage",
        "heading": "What if a different set of notes is missing for each patient?",
        "text": "The recording rule varies among new patients. A classifier estimates which of four familiar rules best describes each chart. Favoring short notes is an unseen fifth rule. Local calibration uses 1,024 paired histories per site. The final reference knows which rule applied and can recreate it for calibration.",
        "methods": methods,
        "data": store,
        "base": "direct",
        "focus": "both",
        "start": "visibility=short",
        "source": "pfn_incomplete_histories_2026-12-19.md",
    }


def incomplete(root):
    methods = {
        "full": "Complete histories",
        "direct": "Use the available notes",
        "refit": "Refit on similar records",
        "ridge": "Calibrate using 1,024 pairs",
        "aggregate": "Historical adjustment",
        "notes": "Historical adjustment with attention",
        "local": "Attention and local calibration",
    }
    store = {}
    for folder, selected in [
        (
            "support",
            {
                "complete": "full",
                "observed": "direct",
                "reduced": "refit",
                "projected": "ridge",
            },
        ),
        ("coverage_cases", {"aggregate": "aggregate", "notes": "notes"}),
        ("calibrated_reader", {"projected": "local"}),
    ]:
        for r in rows(root / folder / "summary/overall.csv"):
            if (
                r["visibility"] not in ("recent", "lag", "fragment")
                or r["method"] not in selected
            ):
                continue
            key = "visibility=" + r["visibility"]
            group = store.setdefault(key, {}).setdefault(r["ot"], {})
            if selected[r["method"]] in group:
                raise ValueError("duplicate forecast")
            group[selected[r["method"]]] = summary(r)
    if set(store) != {"visibility=" + t for t in ("recent", "lag", "fragment")}:
        raise ValueError("missing coverage scenarios")
    for item in store.values():
        for ot in OUTCOMES:
            if (
                len({v["sd"] for v in item[ot].values()}) != 1
                or set(item[ot]) != set(methods)
                or any(z["cases"] != 30 for z in item[ot].values())
            ):
                raise ValueError("incomplete coverage study")
    return {
        "title": "Missing notes",
        "heading": "What if fewer notes reach the new clinic?",
        "text": "The six development sites provide 3,072 labeled patients and 512 new patients each. Full histories give a reference for information loss. Calibration uses 1,024 additional source patients with two versions of the same chart and no labels. Historical adjustments alone use other cohorts. The last row combines the attention adjustment and local calibration.",
        "methods": methods,
        "base": "direct",
        "focus": "local",
        "data": store,
        "start": "visibility=lag",
        "source": "pfn_incomplete_histories_2026-12-19.md",
    }


def profiles(directory, methods):
    info = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows(directory / "profiles/deciles.csv"):
        if (
            r["method"] != "reference"
            or r["set"] != "all"
            or r["reader"] not in methods
        ):
            continue
        series = info[r["reader"]][r["ot"]][r["target"]]
        if int(r["decile"]) != len(series) + 1:
            raise ValueError("unordered profile")
        pair = [
            float(r[k])
            for k in [
                "predicted",
                "actual",
                "predicted_centered",
                "actual_centered",
                "gap_rms",
            ]
        ]
        if not all(map(math.isfinite, pair)):
            raise ValueError("invalid profile")
        series.append([round(v, 7) for v in pair])
    for item in info.values():
        for ot in OUTCOMES:
            if any(len(item[ot][key]) != 10 for key in ("c", "t", "d")):
                raise ValueError("missing deciles")
    return info


def learning(root):
    methods = {
        "phrases": "Distinctive phrases",
        "timing": "Phrases + visit counts",
        "values": "Phrases + trajectories",
        "together": "Phrases, visits and trajectories",
        "language": "Also use grouped expressions",
        "occupancy": "Also use one-time mentions",
        "both": "All five sources",
        "reference": "Historical trial supervision",
    }
    initial = "view_unlabeled_phrase"
    visits = initial + "+view_clock"
    raw = visits + "+view_cut"
    grouped = raw + "+view_graph_grouped"

    def match(mapping):
        return lambda r: mapping.get(r["view"]) if r["method"] == "selected" else None

    sources = [
        (
            root / "anonymous/summary",
            match(
                {
                    initial: "phrases",
                    visits: "timing",
                    initial + "+view_cut": "values",
                    raw: "together",
                }
            ),
        ),
        (root / "language/summary", match({grouped: "language"})),
        (
            root / "language/occupancy/summary",
            match(
                {
                    raw + "+view_frequent": "occupancy",
                    grouped + "+view_uncovered": "both",
                }
            ),
        ),
        (root / "dev6", match({"learned_fusion": "reference"})),
    ]
    data = tables(
        sources, [("overall", ""), ("law", "law"), ("cohort", "cohort")], methods
    )
    return {
        "title": "Learning from notes alone",
        "heading": "What can the reader learn from notes without treatment labels?",
        "text": "The first seven readers learn from pretreatment notes and dates. They see no named findings or historical treatment outcomes. The last learned from thousands of simulated trials on other patients. All use the same treatment model and 4,096 observed responses in each development study. Both additions start from phrases, visits and trajectories. Extra measurements increase the number of features.",
        "methods": methods,
        "base": "together",
        "focus": "both",
        "data": data,
        "source": "pfn_context_language_2026-12-20.md",
    }


def repeated(path, profiles):
    data = defaultdict(lambda: defaultdict(dict))
    count = {}
    for r in rows(path):
        key = r["method"]
        if key not in profiles:
            continue
        channel = r["channel"]
        ot = r["ot"]
        cases = int(r["cases"])
        if (
            ot not in OUTCOMES
            or channel not in ("c", "t", "d")
            or cases <= 0
            or count.setdefault(ot, cases) != cases
            or channel in data[key][ot]
        ):
            raise ValueError("inconsistent repeated study")
        out = {"cases": cases}
        for prefix in ("", "mean_", "within_"):
            size = float(r[prefix + "error"])
            variable = float(r[prefix + "variable"])
            fixed = float(r[prefix + "systematic_mse"])
            if (
                not all(map(math.isfinite, [size, variable, fixed]))
                or min(size, variable) < 0
                or not math.isclose(
                    size**2, variable**2 + fixed, abs_tol=1e-8, rel_tol=1e-6
                )
            ):
                raise ValueError("inconsistent error partition")
            out[prefix + "error"] = size
            out[prefix + "variable"] = variable
            out[prefix + "persistent"] = fixed
        if not math.isclose(
            out["mean_error"] ** 2 + out["within_error"] ** 2,
            out["error"] ** 2,
            abs_tol=1.0e-8,
            rel_tol=1.0e-6,
        ):
            raise ValueError("mismatched mean and within errors")
        data[key][ot][channel] = out
    if set(data) != set(profiles) or any(
        set(d[ot]) != {"c", "t", "d"} for d in data.values() for ot in OUTCOMES
    ):
        raise ValueError("missing repeated study")
    return data


def reserved(folder, plan, labels):
    methods = {
        "means": "Study arm means",
        "routine": "Eight routine measurements",
        **labels,
        "both_routine": "Notes, series and eight fields",
        "documented": "All documented fields",
    }
    if set(labels) != set(plan["methods"]):
        raise ValueError("give every frozen reader a label")
    data = tables(
        [(folder / "eligible", lambda r: r["method"])],
        [("overall", ""), ("assignment", "policy"), ("law", "law"), ("site", "cohort")],
        methods,
    )
    wider = tables(
        [(folder, lambda r: r["method"])],
        [("overall", ""), ("site", "cohort")],
        methods,
    )
    if set(data["all"]) != set(wider["all"]) or any(
        data["cohort=" + name] != wider["cohort=" + name]
        for name in ("kidney_q04", "melanoma_q03")
    ):
        raise ValueError("different studies in the population subsets")
    data["additional=ovarian"] = wider["cohort=ovary_q01"]
    data["additional=three"] = wider["all"]
    deciles = profiles(folder / "eligible", methods)
    if not {"large", "both", plan["text"], plan["combined"]} <= set(deciles):
        raise ValueError("missing primary reader profile")
    return {
        "title": "Reserved patients",
        "heading": "What held up in the reserved comparison?",
        "text": "The primary comparison uses new kidney cancer and melanoma patients. Most ovarian histories occurred in an earlier exploratory study. The last two choices under Population show this additional cohort alone and with the other two. Each study uses 4,096 observed responses and 1,024 separate patients for prediction. Readers were chosen before simulating the treatments or outcomes.",
        "methods": methods,
        "base": "both",
        "focus": plan["combined"] if plan["combined"] != "both" else plan["text"],
        "data": data,
        "profiles": deciles,
        "repeated": repeated(
            folder.parent / "replicate/summary/eligible/overall.csv",
            {"means", "large", "both", "documented", plan["text"], plan["combined"]},
        ),
        "source": "pfn_reserved_histories_2026-12-19.md",
    }


def render(sections):
    if not sections:
        raise ValueError("need a comparison")
    text = TEMPLATE.read_text(encoding="utf-8")
    if text.count("__PAYLOAD__") != 1:
        raise ValueError("invalid template")
    value = json.dumps(
        sections, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return text.replace("__PAYLOAD__", value)


def main(a):
    studies = []
    if a.reserved:
        if a.partial or not a.plan or not a.labels:
            raise ValueError("expected completed study, plan and labels")
        studies.append(
            reserved(
                a.reserved,
                json.loads(a.plan.read_text()),
                json.loads(a.labels.read_text()),
            )
        )
    if not a.partial:
        studies.append(external(a.root))
    studies.append(development(a.root, full=not a.partial))
    if not a.partial:
        studies.extend(
            (
                pathways(a.root),
                learning(a.root),
                incomplete(a.root),
                unknown_rule(a.root),
            )
        )
    a.output.write_text(render(studies), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--reserved", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--labels", type=Path)
    main(p.parse_args())
