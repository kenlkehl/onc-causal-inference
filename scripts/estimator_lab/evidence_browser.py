"""Build an offline comparison from aggregate results. Reads no patient rows."""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import pairwise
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
    return validate(data, methods)


def validate(data, methods, *, expected=OUTCOMES):
    if "all" not in data:
        raise ValueError("missing overall comparison")
    for item in data.values():
        if set(item) != set(expected):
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


def time_comparison(root):
    """External patients only. The pooled target equally weights three design families."""
    folder = root / "transport_paths/summary"
    methods = {"means": "Study arm means"}
    for label, base in (("text", "Text"), ("combined", "Text + series")):
        for rule, version in (
            ("base", "base"),
            ("curves", "added trajectories"),
            ("half", "50–50 blend"),
            ("adaptive", "study weight"),
        ):
            methods[label + "_" + rule] = base + " · " + version

    settings = {
        "table": "Clinical attributes",
        "series": "Repeated measurements",
        "mixed": "Both sources",
    }
    terms = {"all": "Equal weight for the three settings"}
    for key, name in settings.items():
        terms[key] = name + " · Both policies"
        terms[key + "_random"] = name + " · Randomized"
        terms[key + "_observed"] = name + " · Clinical selection"

    data = {key: defaultdict(dict) for key in terms}
    for src in ("balanced", "setting", "policy"):
        for r in rows(folder / (src + ".csv")):
            if r["origin"] != "external":
                continue
            key = "all" if src == "balanced" else r["setting"]
            if src == "policy":
                key += "_" + r["policy"]
            if key not in data or r["method"] in data[key][r["ot"]]:
                raise ValueError("unmatched treatment studies")
            data[key][r["ot"]][r["method"]] = summary(r)
    validate(data, methods)
    for ot in OUTCOMES:
        for method in methods:

            def query(setting, metric, endpoint=ot, reader=method):
                return data[setting][endpoint][reader][metric]

            if sum(query(s, "cases") for s in settings) != query("all", "cases"):
                raise ValueError("missing settings for treatment comparison")
            for s in settings:
                if sum(
                    query(s + "_" + p, "cases") for p in ("random", "observed")
                ) != query(s, "cases"):
                    raise ValueError("missing policy")
            for m in ("cate", "avg", "within", "cerr", "terr", "ccal", "tcal"):
                combined = sum(query(s, m) ** 2 for s in settings) / len(settings)
                if not math.isclose(
                    combined, query("all", m) ** 2, rel_tol=1.0e-5, abs_tol=2.0e-7
                ):
                    raise ValueError("mismatched balanced analysis")
        for sub in data.values():
            for prefix in ("text", "combined"):
                low, mid, high = [
                    sub[ot][prefix + "_" + k] for k in ("base", "half", "curves")
                ]
                for name in ("cate", "avg", "within", "cerr", "terr"):
                    if (
                        not abs(low[name] - high[name]) - 3.0e-7
                        <= 2 * mid[name]
                        <= low[name] + high[name] + 3.0e-7
                    ):
                        raise ValueError("inconsistent mixture of forecasts")
    return {
        "title": "Using trajectories",
        "heading": "When do repeated measurements help?",
        "text": "Each study predicts outcomes in a different cohort within the same cancer. The base includes PFN numbers. Text uses the notes to estimate trajectories. Text + series uses separate dated measurements as well and fits trajectories to those. Each setting has both randomized and clinically selected treatment. The default gives the three settings equal importance. This exploratory comparison uses six cancers and 22 cohorts.",
        "methods": methods,
        "data": data,
        "terms": terms,
        "base": "text_base",
        "focus": "text_half",
        "blend": True,
        "source": "pfn_transporting_curves_2026-12-20.md",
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


def logging(root):
    methods = {
        "text": "Note reader alone",
        "complete": "Clean measurements, exact labels",
        "exact": "Noisy measurements, exact labels",
        "sparse": "Noisy measurements, rare matches",
        "window": "Noisy measurements, wider window",
        "excess": "Window, adjusted for chance matches",
        "held_window": "Fixed vocabulary, wider window",
        "held_excess": "Fixed vocabulary, chance adjustment",
    }

    def matched(row):
        m = "held_" + row["method"]
        return m if m in methods else None

    data = tables(
        [
            (
                root / "jitter/summary",
                lambda r: r["method"] if r["method"] in methods else None,
            ),
            (root / "jitter_common/summary", matched),
        ],
        [("overall", ""), ("law", "law"), ("policy", "policy"), ("cohort", "cohort")],
        methods,
    )
    data = {("law=joint" if k == "law=pair" else k): v for k, v in data.items()}
    return {
        "title": "Noisy measurements",
        "heading": "How precise must historical records be?",
        "text": "A classifier learns measurement types by looking for the same event in two systems. The noisy version drops a quarter of structured readings and changes the dates and amounts slightly. It admits 62 possible types. The fixed list holds these to the initial 38. Each new study supplies text only. All comparisons use the same six development populations and the same observed responses.",
        "methods": methods,
        "base": "complete",
        "focus": "window",
        "data": data,
        "source": "pfn_imprecise_pairing_2026-12-20.md",
    }


def changing(root):
    methods = {"means": "Study arm means"}
    for k, s in [("text", "Notes"), ("combined", "Notes and measurements")]:
        methods.update(
            {
                k + "_base": s + " · base",
                k + "_curves": s + " · add curves",
                k + "_half": s + " · average the two fits",
                k + "_adaptive": s + " · estimate weights",
            }
        )
    data = tables(
        [
            (
                root / "transport_paths/summary",
                lambda r: r["method"] if r["origin"] == "external" else None,
            )
        ],
        [("overall", ""), ("setting", "setting")],
        methods,
    )
    return {
        "title": "Transferring trajectories",
        "heading": "Should the reader always add trajectories?",
        "text": "Fit in source cohorts across six cancer types and score new patients from another cohort of each type. The simulator can rely on summary fields, on dated series, or on both. Curves use only text when separate records are unavailable. The adaptive model estimates the value of adding curves using observed study responses.",
        "methods": methods,
        "base": "text_base",
        "focus": "text_curves",
        "data": data,
        "terms": {
            "setting=table": "Summary fields",
            "setting=series": "Dated trajectories",
            "setting=mixed": "Fields and trajectories",
        },
        "source": "pfn_transporting_curves_2026-12-20.md",
    }


def confounding(root):
    methods = {
        "notes_reference": "Text · original",
        "notes_shift": "Text · shift",
        "notes_repeat": "Text · repeated pattern",
        "notes_prognosis": "Text · shift and prognosis",
        "measured_reference": "All documented fields · original",
        "measured_shift": "All fields · shift",
        "measured_repeat": "All fields · repeated pattern",
        "measured_prognosis": "All fields · shift and prognosis",
    }
    # Pool by policy or vary the mechanism with selection held fixed.
    data = defaultdict(lambda: defaultdict(dict))
    terms = {
        "pair": "Shared pair, zero effect",
        "triple": "Shared triple, zero effect",
        "separate": "Separate pairs, zero effect",
        "one": "Single shared factor",
        "modifier": "Effect modification",
        "link": "Constant relative effect",
    }
    folder = root / "clinical_adjust/summary"
    for name in ("overall", "policy", "conditional"):
        for r in rows(folder / (name + ".csv")):
            key = r["view"] + "_" + r["method"]
            if key not in methods or (
                name == "conditional" and r["policy"] != "observed"
            ):
                continue
            group = "all"
            if name == "conditional":
                group = "cause=" + r["interaction"]
            elif name == "policy":
                group = "policy=" + r["policy"]
            entries = data[group][r["ot"]]
            if key in entries:
                raise ValueError("multiple clinical comparisons")
            entries[key] = summary(r)
    if set(data) != {
        "all",
        "policy=observed",
        "policy=random",
        *("cause=" + k for k in terms),
    }:
        raise ValueError("missing assignment or clinical comparison")
    validate(data, methods)
    return {
        "title": "Confounding",
        "heading": "Could a treatment pattern explain an apparent benefit?",
        "text": "In the shared pair and triple studies, treatment does nothing. The same interaction influences both who is treated and their expected outcome. Shift adjusts for a pattern in treatment choice. Repeat first tests whether a pattern learned in one group predicts treatment in another. Each mechanism listed below uses selective assignment. The six populations were used for development.",
        "base": "notes_reference",
        "focus": "notes_repeat",
        "methods": methods,
        "data": data,
        "terms": {"cause=" + k: "Treatment selection · " + v for k, v in terms.items()},
        "start": "cause=pair",
        "source": "pfn_adjusting_text_predictions_2026-12-20.md",
    }


def numerical_training(root):
    methods = {
        "text": "Shared and local text",
        "trial": "Add PFN trained on simulated trials",
        "trial_without": "Simulated trials, amounts hidden",
        "paired": "Add PFN trained on paired records",
        "paired_without": "Paired records, amounts hidden",
        "dates": "Add PFN trained on hidden visits",
        "dates_without": "Hidden visits, amounts hidden",
        "separate": "Fit separate trends from text",
        "curves": "Fit curves using matched channel types",
        "recorded": "Fit curves from the original series",
    }
    data = tables(
        [
            (
                root / "temporal_sources/summary",
                lambda r: r["method"] if r["method"] in methods else None,
            )
        ],
        [("overall", ""), ("law", "law"), ("policy", "policy"), ("cohort", "cohort")],
        methods,
    )
    data = {("law=joint" if k == "law=pair" else k): v for k, v in data.items()}
    return {
        "title": "Training the numeric reader",
        "heading": "What taught the reader to use numbers?",
        "text": "Compare three training tasks in the same studies of changing measurements. All readers start with the same 144 features from notes. Each pair of PFN readers differs in whether the network sees the exact amounts in the numeric input. The tasks use different training sample sizes and output widths. Only the final reference receives a separate measurement series at prediction time.",
        "methods": methods,
        "base": "trial",
        "focus": "dates",
        "data": data,
        "source": "pfn_predicting_hidden_dates_2026-12-20.md",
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


def ranking(path, profiles, estimates):
    """Link aggregate errors to upper bounds from *the same* frozen forecasts."""
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows(path):
        reader = r["method"]
        if reader not in profiles:
            continue
        t, k = r["ot"], r["target"]
        dest = data[reader][t]
        if t not in OUTCOMES or k not in ("c", "t", "d") or k in dest:
            raise ValueError("invalid or repeated ranking result")
        y = {
            field: float(r[field])
            for field in (
                "error",
                "average_error",
                "sd",
                "pred_sd",
                "best_shared",
                "best_separate",
                "best_monotone",
                "error_shared",
                "error_separate",
                "error_monotone",
                "gain",
                "pairs",
                "fifth",
                "half",
            )
        }
        ref = estimates[t][reader]
        if not all(map(math.isfinite, y.values())) or int(r["cases"]) != ref["cases"]:
            raise ValueError("inconsistent number or score in ranking")
        metric = {"c": "cerr", "t": "terr", "d": "cate"}[k]
        if (
            not math.isclose(y["error"], ref[metric], abs_tol=1.0e-6)
            or k == "d"
            and not math.isclose(y["average_error"], ref["avg"], abs_tol=1.0e-6)
        ):
            raise ValueError("different studies underlying errors")
        if (
            min(y[x] for x in ("sd", "pred_sd", "average_error")) < 0
            or y["sd"] == 0
            or max(abs(y[x]) for x in ("pairs", "fifth", "half")) > 100.000001
        ):
            raise ValueError("invalid score range")
        previous = y["gain"]
        variance = y["sd"] ** 2
        location = y["average_error"] ** 2
        for term in ("", "shared", "separate", "monotone"):
            gain = y["best_" + term] if term else y["gain"]
            error = y["error_" + term] if term else y["error"]
            if (
                gain + 1.0e-6 < previous
                or gain > 100.000001
                or error < 0
                or not math.isclose(
                    error**2,
                    location + variance * (1.0 - gain / 100.0),
                    abs_tol=1.0e-7,
                    rel_tol=1.0e-6,
                )
            ):
                raise ValueError("inconsistent bounds on prediction error")
            previous = gain
        dest[k] = y
    if set(data) != set(profiles) or any(
        set(v[t]) != {"c", "t", "d"} for v in data.values() for t in OUTCOMES
    ):
        raise ValueError("missing ranking result")
    return data


def mixture(folder, plan):
    """Worst-case reweighting, with a second outcome draw for checking."""
    pairs = {
        (
            "both",
            plan["combined"],
        ): "Numbers in notes when a separate series is available",
        ("large", plan["text"]): "Numbers in notes alone",
        (
            plan["text"],
            plan["combined"],
        ): "Add separate measurements to the complete note reader",
        (
            "documented",
            plan["combined"],
        ): "Compare the combined reader with documented fields",
    }
    out = []
    shifts = [0, 10, 25, 50, 100]
    expected = {"cate", "ate", "centered", "arm0", "arm1"}
    methods = {p: {} for p in pairs}
    for r in rows(folder / "study_mix/changes.csv"):
        if r["learn_on"] != "first" or r["policy"] != "both":
            continue
        pair = r["baseline"], r["candidate"]
        k = r["metric"]
        t = r["ot"]
        budget = round(100.0 * float(r["budget"]), 6)
        if (
            pair not in methods
            or k not in expected
            or t not in OUTCOMES
            or budget not in shifts
        ):
            raise ValueError("different study mix comparison")
        subset = methods[pair].setdefault(t, {}).setdefault(k, {})
        if int(budget) in subset:
            raise ValueError("duplicate mixture")
        values = [
            float(r[j])
            for j in ("opt_base", "opt_candidate", "check_base", "check_candidate")
        ]
        if min(values) < 0 or not all(map(math.isfinite, values)):
            raise ValueError("invalid study mix errors")
        radius = None if not r["tie"] else float(r["tie"])
        if radius is not None and not 0.0 <= radius <= 1.0 + 1.0e-9:
            raise ValueError("invalid mixture break point")
        subset[int(budget)] = [*(round(x, 9) for x in values), radius, r["worst"]]
    for p, data in methods.items():
        if set(data) != set(OUTCOMES) or any(set(d) != expected for d in data.values()):
            raise ValueError("missing study mix endpoint")
        for d in data.values():
            for cell in d.values():
                if sorted(cell) != shifts or any(
                    v[4:] != cell[0][4:] for v in cell.values()
                ):
                    raise ValueError("incomplete reweighting path")
                # The worst improvement on the first draw can only decrease
                # with budget. The independent check can move either way.
                gains = [cell[x][0] ** 2 - cell[x][1] ** 2 for x in shifts]
                if any(b > a + 1.0e-5 for a, b in pairwise(gains)):
                    raise ValueError("invalid least favorable profile")
        out.append(
            {
                "id": p[0] + "_" + p[1],
                "before": p[0],
                "after": p[1],
                "description": pairs[p],
                "values": data,
            }
        )
    return out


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
        "mix": mixture(folder.parent.parent, plan),
        "ranking": ranking(folder / "eligible/order/overall.csv", deciles, data["all"]),
        "repeated": repeated(
            folder.parent / "replicate/summary/eligible/overall.csv",
            {"means", "large", "both", "documented", plan["text"], plan["combined"]},
        ),
        "source": "pfn_reserved_histories_2026-12-19.md",
    }


def comparisons(methods, panels, heading, description, page, *, outcome=None):
    """Build named comparisons. Each condition must have every fitted estimator."""
    display = defaultdict(lambda: defaultdict(dict))
    labels = {}
    for tag, caption, method, r in panels:
        if method not in methods:
            continue
        if not tag or not caption or labels.setdefault(tag, caption) != caption:
            raise ValueError("ambiguous condition label")
        if outcome and r.get("ot", outcome) != outcome:
            raise ValueError("different endpoint")
        row = display[tag][outcome or r["ot"]]
        if method in row:
            raise ValueError("duplicate estimator and condition")
        values = summary(r)
        if "inside" in r:
            extra = {
                k: float(r[k]) for k in ("inside", "outside", "proportion", "fraction")
            }
            if (
                not all(math.isfinite(v) for v in extra.values())
                or min(extra["inside"], extra["outside"]) < 0
                or not 0.0 < extra["proportion"] < 1.0
            ):
                raise ValueError("invalid subgroup measurements")
            values.update(extra)
        row[method] = values
    validate(display, methods, expected=OUTCOMES if not outcome else (outcome,))
    for conditions in display.values():
        for entries in conditions.values():
            if len({v.get("proportion") for v in entries.values()}) != 1:
                raise ValueError("unpaired subgroup rates")
    return {
        "heading": heading,
        "text": description,
        "terms": labels,
        "data": display,
        "source": page,
        "methods": methods,
        "only": outcome,
    }


def subgroups(root):
    methods = {
        "reference": "Hybrid",
        "guarded": "Guarded search",
        "partition": "Full subgroup search",
        "half": "Equal blend",
        "common": "Common difference",
    }
    info = {"observed": "Selected", "random": "Randomized"}
    views = {
        ("clinical", "table"): "Clinical records · table",
        ("clinical", "amount"): "Clinical records · text",
        ("vectors", "rotation"): "Artificial features · rotated",
        ("vectors", "table"): "Artificial features · original",
    }

    def groups():
        for panel in ("clinical", "vectors"):
            folder = root / f"group_{panel}" / "summary"
            for file in ("overall", "assignment"):
                for r in rows(folder / (file + ".csv")):
                    view = panel, r["view"]
                    if view not in views:
                        continue
                    source = views[view]
                    cohort = f"{source} · {int(r['n']):,}"
                    if file == "assignment":
                        cohort += f" · {info[r['policy']]} · {r['step']} effect"
                    key = (
                        "all"
                        if view == ("clinical", "amount") and file == "overall"
                        else "group=" + cohort
                    )
                    yield key, cohort, r["method"], r

    section = comparisons(
        methods,
        groups(),
        "How well does the model find an uncommon response?",
        "Each study has a group defined by one, two or three conditions. Only 4% to 17% of context patients meet them all. Compare the hybrid with a method that looks for an unusual treatment response. The guard requires stronger evidence before changing an estimate. Check the errors inside and outside the group separately.",
        "pfn_uncommon_benefit_2026-12-20.md",
    )
    if len(section["data"]) != 30:
        raise ValueError("incomplete subgroup design")
    return {
        **section,
        "title": "Uncommon responses",
        "base": "reference",
        "focus": "guarded",
    }


def numeric_transfer(root):
    """Matched numeric supervision and timing contrasts in different cohorts."""
    methods = {
        "text_curve": "Notes · smooth curves",
        "text_rank": "Notes · visit percentiles",
        "text_distribution": "Notes · dates and values",
        "amount": "Notes · paired PFN with amounts",
        "masked": "Notes · paired PFN with amounts hidden",
        "text_base": "Notes · background alone",
        "both_base": "Both sources · background alone",
        "both_curve": "Both sources · smooth curves",
        "both_rank": "Both sources · visit percentiles",
        "both_distribution": "Both sources · dates and values",
    }
    families = {
        "series": "Trajectory",
        "windows": "Time window",
        "mixed": "Mixed",
        "table": "Table",
    }

    def entries():
        repeats = {}
        for file in ("overall", "policy"):
            for source in ("visit_shapes", "numeric_transfer", "history_distribution"):
                for r in rows(root / source / "summary" / (file + ".csv")):
                    if r["origin"] != "external":
                        continue
                    key = r["method"]
                    if source == "history_distribution":
                        setting = "windows"
                        if key not in ("text_raw", "both_raw"):
                            continue
                        key = key.removesuffix("_raw") + "_distribution"
                    else:
                        setting = r["setting"]
                    if key not in methods:
                        continue
                    label = families[setting]
                    if file == "policy":
                        label += (
                            " · "
                            + {"observed": "Selected", "random": "Randomized"}[
                                r["policy"]
                            ]
                        )
                    part = "all" if label == "Trajectory" else "numeric=" + label
                    if key in ("text_curve", "both_curve"):
                        token = part, r["ot"], key
                        if source == "numeric_transfer":
                            if summary(r) != repeats.pop(token, None):
                                raise ValueError("different reference predictions")
                            continue
                        repeats[token] = summary(r)
                    yield part, label, key, r
        if repeats:
            raise ValueError("missing reference comparison")

    view = comparisons(
        methods,
        entries(),
        "Which number reader transfers to new patients?",
        "Each group shares the same patients, assigned treatments and outcomes. Compare new patients in a separate cohort for each of six cancers. The notes background includes words and a numeric PFN trained on randomized responses. The two paired PFNs replace that component while retaining the same smooth curves. Hiding amounts only affects the paired PFN. Models using both sources also see a separate dated record. The option labeled ‘dates and values’ summarizes their joint distribution within each patient.",
        "pfn_pairing_transfer_2026-12-20.md",
    )
    if len(view["data"]) != 12:
        raise ValueError("missing treatment or time setting")
    return {
        **view,
        "title": "Numbers across cohorts",
        "base": "text_curve",
        "focus": "text_rank",
    }


def history_controls(root):
    """Compare estimators using exactly the same chart features and studies."""
    methods = {
        "sparse_soft": "Sparse interaction regression",
        "hybrid": "Hybrid",
        "mean": "Study arm means",
        "separate": "Independent arm models",
        "ridge_r": "Ridge R-learner",
        "sparse_constant": "Sparse constant effect",
    }
    sources = {"full": "Notes", "all": "Notes and series"}
    subgroups = {
        "overall": ("", {"": "All studies"}),
        "policy": ("policy", {"observed": "Selected", "random": "Randomized"}),
        "population": ("cohort", {"kidney_q04": "Kidney", "melanoma_q03": "Melanoma"}),
        "draw": ("draw", {"first": "First draw", "second": "Second draw"}),
        "law": (
            "law",
            {
                "zero": "Zero effect",
                "common": "Constant difference",
                "link": "Common multiplier",
                "single": "One factor",
                "rare": "Rare subgroup",
                "pair": "Pair product",
                "triple": "Three-factor product",
                "boundary": "Smooth boundary",
                "hierarchy": "Shared factors",
                "many": "Six components",
            },
        ),
    }

    def conditions():
        folder = root / "reader_controls/summary"
        for source, caption in sources.items():
            for file, (field, labels) in subgroups.items():
                for r in rows(folder / (file + ".csv")):
                    if r["reader"] not in sources or r["method"] not in methods:
                        raise ValueError("unknown reader or estimator")
                    if r["reader"] != source:
                        continue
                    value = r[field] if field else ""
                    key = (
                        "all"
                        if source == "all" and not field
                        else f"regression={source}_{file}_{value}"
                    )
                    yield key, caption + " · " + labels[value], r["method"], r

    section = comparisons(
        methods,
        conditions(),
        "What does the hybrid add after reading the notes?",
        "Every method sees identical learned features and study outcomes. The notes include numeric mentions. The series adds separately recorded measurements. Both factual draws reuse the same patients in kidney cancer and melanoma. Use the study arm means to see how far each fit moves beyond a constant prediction.",
        "pfn_same_reader_2026-12-20.md",
    )
    if len(section["data"]) != len(sources) * sum(
        len(v) for _, v in subgroups.values()
    ):
        raise ValueError("incomplete study breakdown")
    return {
        **section,
        "title": "Same features",
        "base": "sparse_soft",
        "focus": "hybrid",
    }


def projection(root):
    methods = {
        "reference": "Hybrid · full sample",
        "project": "Calibrated combination",
        "bag": "Hybrid · average of folds",
        "trees": "Separate treatment trees",
        "fixed": "Constant effect",
        "shift": "Shift only",
        "scale": "Shift and scale",
        "overlap": "Overlap weighting",
        "half": "Equal blend with hybrid",
    }
    names = {
        ("clinical", "table"): "Replay · table",
        ("clinical", "amount"): "Replay · text",
        ("new", "table"): "New · table",
        ("new", "rotation"): "New · rotated",
    }

    def conditions():
        folder = root / "projection/summary"
        for file in ("overall", "policy", "heterogeneity", "law"):
            for r in rows(folder / (file + ".csv")):
                if file == "law" and r["law"] != "zero":
                    continue
                pair = r["panel"], r["view"]
                label = names[pair]
                if file != "overall":
                    label += (
                        " · "
                        + {"observed": "Selected", "random": "Randomized"}[r["policy"]]
                    )
                if file == "heterogeneity":
                    label += (
                        " · "
                        + {"constant": "Constant effect", "varied": "Varying effects"}[
                            r["effect"]
                        ]
                    )
                if file == "law":
                    label += " · Zero effect"
                key = (
                    "all"
                    if pair == ("new", "table") and file == "overall"
                    else "projection=" + label
                )
                yield key, label, r["method"], r

    section = comparisons(
        methods,
        conditions(),
        "Can the observed outcomes correct spurious differences?",
        "Use each patient's observed response to calibrate estimates made without that patient. The replays use six synthetic oncology populations where errors under selection prompted this experiment. The new studies use 24 different populations with four patterns of treatment choice and prognosis. Check constant and varying effects to see whether a correction hides true variation.",
        "pfn_calibrating_contrasts_2026-12-20.md",
    )
    if len(section["data"]) != 36:
        raise ValueError("incomplete projection design")
    return {
        **section,
        "title": "Correcting false effects",
        "base": "reference",
        "focus": "project",
    }


def trial_search(root):
    methods = {
        "hard_adjusted": "Notes · yes or no",
        "soft_adjusted": "Notes · individual confidence",
        "rank_adjusted": "Notes · percentile",
        "rotate_adjusted": "Confidence after rotation",
        "soft_raw": "Confidence without adjusting for prognosis",
        "soft_same": "Common difference",
        "record_adjusted": "Separate structured signs",
    }
    labels = {
        "zero": "Zero effect",
        "constant": "Constant effect",
        "single": "One factor",
        "pair": "Two factors",
        "triple": "Three factors",
        "offset": "Shifted cutoffs",
        "progression": "Change over time",
        "smooth": "Smooth interaction",
        "mixed": "Two interactions",
    }

    def conditions():
        folder = root / "product_trials/summary"
        for file in ("overall", "law", "strength"):
            for r in rows(folder / (file + ".csv")):
                if file == "strength" and r["law"] != "triple":
                    continue
                n = int(r["n"])
                label = f"{n:,} patients · "
                label += "All settings" if file == "overall" else labels[r["law"]]
                if file == "strength":
                    label += (
                        " · ±"
                        + {
                            "low": "2–4",
                            "five": "5",
                            "moderate": "7–9.5",
                            "strong": "12–15.5",
                        }[r["band"]]
                        + " points"
                    )
                key = "all" if file == "overall" and n == 20480 else "trial=" + label
                yield key, label, r["view"] + "_" + r["method"], r

    section = comparisons(
        methods,
        conditions(),
        "Does uncertainty help a search over 1.68 million terms?",
        "A reader estimates whether a measurement is above its median and how certain it is. In these simulated randomized trials, the search considers every single coordinate, pair and triple. Both study sizes predict for the same 3,072 people. The one-, two- and three-factor rows deliberately match the form of the search. The shifted and more complex settings test what happens when that assumption fails.",
        "pfn_interactions_in_notes_2026-12-20.md",
        outcome="binary",
    )
    if len(section["data"]) != 28:
        raise ValueError("incomplete trial search")
    return {
        **section,
        "title": "Searching interactions",
        "base": "hard_adjusted",
        "focus": "soft_adjusted",
    }


def reading_limits(root):
    """Read only aggregate entries of the independent sign experiment."""
    bucket = root / "sign_value"
    values = {}
    for row in rows(bucket / "bounds.csv"):
        s = "_".join(row[k] for k in ("n", "p", "degree", "strength"))
        item = {
            k: float(row[k]) for k in ("error", "retained", "lower", "upper", "fixed")
        }
        item["candidates"] = int(row["candidates"])
        if (
            not all(math.isfinite(v) for v in item.values())
            or not -1.0e-8
            <= item["lower"]
            <= item["upper"] + 1.0e-8
            <= item["retained"] + 2.0e-8
            <= 1.0 + 3.0e-8
            or item["fixed"] > item["upper"] + 1.0e-8
            or item["candidates"] != math.comb(int(row["p"]), int(row["degree"]))
            or not math.isclose(
                item["retained"],
                (1.0 - 2.0 * item["error"]) ** (2 * int(row["degree"])),
                abs_tol=1.0e-8,
            )
        ):
            raise ValueError("invalid theoretical limit")
        values.setdefault(s, []).append(item)
    if set(values) != {
        f"{n}_{p}_{k}_{a}"
        for n in ("4096", "20000")
        for p in ("32", "500")
        for k in ("1", "2", "3")
        for a in ("0.025", "0.05", "0.1")
    }:
        raise ValueError("incomplete theoretical grid")
    rates = [0.15, 0.10, 0.05, 0.025, 0.0]
    for v in values.values():
        v.sort(key=lambda x: -x["error"])
        if [x["error"] for x in v] != rates:
            raise ValueError("unexpected error rates")
    flagged = 0
    for row in rows(bucket / "flagged.csv"):
        s = "_".join(row[k] for k in ("n", "p", "degree", "strength"))
        rate = float(row["error"])
        if s not in values or rate not in rates:
            raise ValueError("unmatched guess flags")
        item = values[s][rates.index(rate)]
        gain = float(row["fixed"])
        if (
            row["p"] != "500"
            or row["strength"] != "0.05"
            or "flagged" in item
            or not math.isfinite(gain)
            or not math.isclose(
                float(row["retained"]), math.sqrt(item["retained"]), abs_tol=1.0e-8
            )
            or gain > math.sqrt(item["retained"]) + 1.0e-8
            or (
                not item["error"]
                and not math.isclose(item["fixed"], gain, abs_tol=1.0e-8)
            )
        ):
            raise ValueError("unmatched guess flags")
        item["flagged"] = gain
        flagged += 1
    if flagged != 30:
        raise ValueError("incomplete flag experiment")
    return values


def render(sections, limits=None):
    if not sections:
        raise ValueError("need a comparison")
    text = TEMPLATE.read_text(encoding="utf-8")
    if text.count("__PAYLOAD__") != 1:
        raise ValueError("invalid template")
    value = json.dumps(
        sections, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    model = json.dumps(limits, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return text.replace("__LIMITS__", model).replace("__PAYLOAD__", value)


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
        studies.extend((external(a.root), time_comparison(a.root)))
        if a.reserved:
            studies.append(history_controls(a.root))
    studies.append(development(a.root, full=not a.partial))
    if not a.partial:
        studies.extend(
            (
                pathways(a.root),
                numerical_training(a.root),
                numeric_transfer(a.root),
                changing(a.root),
                logging(a.root),
                confounding(a.root),
                subgroups(a.root),
                projection(a.root),
                trial_search(a.root),
                learning(a.root),
                incomplete(a.root),
                unknown_rule(a.root),
            )
        )
    a.output.write_text(
        render(studies, None if a.partial else reading_limits(a.root)), encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--partial", action="store_true")
    p.add_argument("--reserved", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--labels", type=Path)
    main(p.parse_args())
