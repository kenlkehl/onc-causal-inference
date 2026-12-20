import csv
import json

import pytest

from scripts.estimator_lab import evidence_browser as evidence


def row(k="a", ot="binary"):
    return {
        **dict.fromkeys(evidence.FIELDS, "1"),
        "cate": "5",
        "avg": "3",
        "within": "4",
        "cases": "5",
        "ot": ot,
        "method": k,
    }


def test_display_units_and_missing_variation():
    line = dict(row(), gain="")
    values = evidence.summary(line)
    assert values["gain"] is None and values["avg"] == 3
    for update in [{"avg": "2"}, {"cate": "nan"}, {"sd": "-7"}, {"cases": "0"}]:
        with pytest.raises(ValueError):
            evidence.summary({**line, **update})


def test_only_complete_matching_scores(tmp_path):
    p = tmp_path / "overall.csv"
    original = [row(m, ot) for m in ("a", "b") for ot in evidence.OUTCOMES]

    def run(data):
        with p.open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(row()))
            w.writeheader()
            w.writerows(data)
        return evidence.tables(
            [(tmp_path, lambda r: r["method"])], [("overall", "")], ["a", "b"]
        )

    assert run(original)["all"]["rmst"]["b"]["cases"] == 5
    for bad in [
        original[:-1],
        original + original[:1],
        [dict(original[0], sd="7"), *original[1:]],
        [dict(original[0], cases="1"), *original[1:]],
    ]:
        with pytest.raises(ValueError):
            run(bad)


def test_report_is_local_and_data_is_quoted():
    name = "x</script><b>β"
    raw = evidence.render([{"title": name}])
    data = raw.split('id="data" type="application/json">')[1].split("</script>")[0]
    assert "<" not in data and json.loads(data) == [{"title": name}]
    assert "<script src=" not in raw
    assert "fetch(" not in raw
    assert 'href="https:' not in raw


def test_mixed_scores_require_every_rule_and_method(tmp_path):
    def stub(directory, methods):
        directory.mkdir(parents=True)
        table = [
            dict(row(method, ot), cases="30", budget=budget, visibility=choice)
            for method, budget in methods
            for choice in ("uniform", "selected", "short")
            for ot in evidence.OUTCOMES
        ]
        with (directory / "overall.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)

    stub(
        tmp_path / "sensitivity",
        [
            ("direct", 0),
            ("historical", 0),
            ("mixture", 1024),
            ("projected", 32),
            ("projected", 1024),
        ],
    )
    stub(tmp_path / "calibrated_reader" / "summary", [("projected_mixed", 1024)])
    panel = evidence.unknown_rule(tmp_path)
    assert panel["data"]["visibility=short"]["continuous"]["both"]["cases"] == 30
    bad = tmp_path / "calibrated_reader" / "summary" / "overall.csv"
    bad.write_text("\n".join(bad.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError):
        evidence.unknown_rule(tmp_path)


def test_repetition_error_decomposition(tmp_path):
    file = tmp_path / "repeated.csv"

    def write(rows):
        with file.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    records = []
    for ot in evidence.OUTCOMES:
        for channel in "ctd":
            # Negative estimated persistent error can occur with two draws.
            records.append(
                {
                    "ot": ot,
                    "cases": 12,
                    "method": "a",
                    "channel": channel,
                    "error": 5,
                    "variable": 5,
                    "systematic_mse": 0,
                    "mean_error": 3,
                    "mean_variable": 0,
                    "mean_systematic_mse": 9,
                    "within_error": 4,
                    "within_variable": 5,
                    "within_systematic_mse": -9,
                }
            )
    write(records)
    info = evidence.repeated(file, {"a"})
    assert info["a"]["rmst"]["c"]["within_persistent"] == -9
    for wrong in [
        records[:-1],
        records + records[:1],
        [dict(records[0], error=3), *records[1:]],
        [dict(records[0], cases=24), *records[1:]],
    ]:
        write(wrong)
        with pytest.raises(ValueError):
            evidence.repeated(file, {"a"})


def test_link_ranking_results_to_the_same_patients(tmp_path):
    columns = {
        "method": "sample",
        "cases": 8,
        "error": 5.0,
        "average_error": 3.0,
        "sd": 5.0,
        "pred_sd": 4.0,
        "gain": 36.0,
        "best_shared": 37.0,
        "best_separate": 50.0,
        "best_monotone": 75.0,
        "pairs": 0.4,
        "fifth": 100,
        "half": -50,
        "error_shared": (9 + 25 * 0.63) ** 0.5,
        "error_separate": (9 + 25 * 0.5) ** 0.5,
        "error_monotone": (9 + 25 * 0.25) ** 0.5,
    }
    data = [
        {**columns, "target": channel, "ot": outcome}
        for channel in "ctd"
        for outcome in evidence.OUTCOMES
    ]
    summary = {
        ot: {"sample": {"cerr": 5, "terr": 5, "cate": 5, "avg": 3, "cases": 8}}
        for ot in evidence.OUTCOMES
    }

    def test_case(rows):
        target = tmp_path / "order.csv"
        with target.open("w") as f:
            writer = csv.DictWriter(f, list(data[0]))
            writer.writeheader()
            writer.writerows(rows)
        return evidence.ranking(target, ["sample"], summary)

    info = test_case(data)
    assert info["sample"]["binary"]["d"]["error"] == 5.0
    for change in [
        {"cases": 9},
        {"average_error": 4.0},
        {"gain": 37.0},
        {"best_monotone": 42.0},
        {"half": 102.0},
        {"pairs": float("inf")},
        {"error_shared": 4.0},
        {"target": "other"},
        {"pred_sd": -1},
    ]:
        with pytest.raises(ValueError):
            test_case(data[:-1] + [{**data[-1], **change}])
    with pytest.raises(ValueError):
        test_case(data[1:])
    with pytest.raises(ValueError):
        test_case(data * 2)


def test_causal_comparisons_hold_assignment_constant(tmp_path):
    from itertools import product

    def write(folder, key, records):
        place = tmp_path / folder / "summary"
        place.mkdir(parents=True, exist_ok=True)
        with (place / (key + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)

    methods = ("reference", "shift", "repeat", "prognosis", "ignored")
    base = [
        dict(row(m, ot), view=v)
        for m, ot, v in product(methods, evidence.OUTCOMES, ("notes", "measured"))
    ]
    write("clinical_adjust", "overall", base)
    policies = [
        dict(
            r,
            policy=k,
            avg="0" if k == "random" else "3",
            cate="4" if k == "random" else "5",
        )
        for r in base
        for k in ("observed", "random")
    ]
    write("clinical_adjust", "policy", policies)
    cells = [
        dict(r, interaction=g)
        for r in policies
        for g in ("pair", "triple", "separate", "one", "modifier", "link")
    ]
    write("clinical_adjust", "conditional", cells)
    panel = evidence.confounding(tmp_path)
    assert panel["data"][panel["start"]]["binary"]["notes_repeat"]["avg"] == 3
    assert panel["data"]["policy=random"]["binary"]["notes_repeat"]["avg"] == 0
    cells[0]["cases"] = "9"
    write("clinical_adjust", "conditional", cells)
    with pytest.raises(ValueError, match="unpaired"):
        evidence.confounding(tmp_path)

    links = [
        "means",
        *(
            a + "_" + m
            for a, m in product(
                ("text", "combined"), ("base", "curves", "half", "adaptive")
            )
        ),
    ]
    remote = [
        dict(row(m, ot), origin="external")
        for m, ot in product(links, evidence.OUTCOMES)
    ]
    write("transport_paths", "overall", remote)
    write(
        "transport_paths",
        "setting",
        [dict(r, setting=k) for k in ["table", "series", "mixed"] for r in remote],
    )
    changing = evidence.changing(tmp_path)
    assert set(changing["data"]) == {"all", *changing["terms"]}

    numbers = [
        row(m, ot)
        for m, ot in product(
            ("text", "complete", "exact", "sparse", "window", "excess"),
            evidence.OUTCOMES,
        )
    ]
    for name in ("jitter", "jitter_common"):
        for file, extra in (
            ("overall", {}),
            ("law", {"law": "pair"}),
            ("policy", {"policy": "observed"}),
            ("cohort", {"cohort": "study"}),
        ):
            write(name, file, [dict(r, **extra) for r in numbers])
    panel = evidence.logging(tmp_path)
    assert "law=joint" in panel["data"]
    assert "held_window" in panel["methods"]


def test_same_control_for_external_number_comparison(tmp_path):
    for file in ("overall", "policy"):
        for folder in ("visit_shapes", "numeric_transfer", "history_distribution"):
            path = tmp_path / folder / "summary" / (file + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            data = []
            for setting in ("table", "series", "mixed", "windows"):
                groups = {
                    "visit_shapes": [
                        "text_curve",
                        "both_curve",
                        "text_rank",
                        "both_rank",
                        "text_base",
                        "both_base",
                    ],
                    "numeric_transfer": [
                        "text_curve",
                        "both_curve",
                        "amount",
                        "masked",
                        *(
                            ("text_distribution", "both_distribution")
                            if setting != "windows"
                            else ()
                        ),
                    ],
                    "history_distribution": ["text_raw", "both_raw"]
                    if setting == "windows"
                    else [],
                }
                for policy in ("random", "observed") if file == "policy" else ("",):
                    for ot in evidence.OUTCOMES:
                        for k in groups[folder]:
                            data.append(
                                {
                                    **row(k, ot),
                                    "setting": setting,
                                    "policy": policy,
                                    "origin": "external",
                                }
                            )
            with path.open("w") as f:
                writer = csv.DictWriter(f, fieldnames=data[0])
                writer.writeheader()
                writer.writerows(data)
    result = evidence.numeric_transfer(tmp_path)
    assert len(result["methods"]) == 10 and len(result["terms"]) == 12
    assert "both_distribution" in result["data"]["numeric=Time window"]["binary"]
    path = tmp_path / "numeric_transfer/summary/overall.csv"
    path.write_text(path.read_text().replace("text_curve", "missing", 1))
    with pytest.raises(ValueError, match="missing reference"):
        evidence.numeric_transfer(tmp_path)


def test_classical_controls_keep_the_same_patients(tmp_path):
    folder = tmp_path / "reader_controls/summary"
    folder.mkdir(parents=True)
    groups = {
        "overall": ("none", ("overall",)),
        "policy": ("policy", ("observed", "random")),
        "draw": ("draw", ("first", "second")),
        "population": ("cohort", ("kidney_q04", "melanoma_q03")),
        "law": (
            "law",
            [
                "zero",
                "common",
                "link",
                "single",
                "rare",
                "pair",
                "triple",
                "boundary",
                "hierarchy",
                "many",
            ],
        ),
    }
    methods = [
        "hybrid",
        "mean",
        "ridge_r",
        "sparse_constant",
        "sparse_soft",
        "separate",
    ]
    for file, (key, labels) in groups.items():
        records = [
            {**row(m, ot), key: label, "reader": reader}
            for reader in ("all", "full")
            for label in labels
            for ot in evidence.OUTCOMES
            for m in methods
        ]
        with (folder / (file + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    page = evidence.history_controls(tmp_path)
    assert len(page["data"]) == 34
    assert page["terms"]["all"] == "Notes and series · All studies"
    assert set(page["data"]["regression=full_law_rare"]["rmst"]) == set(methods)
    assert page["base"] == "sparse_soft" and page["focus"] == "hybrid"
    path = folder / "draw.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError):
        evidence.history_controls(tmp_path)
    path.write_text("\n".join(lines[:-18]))
    with pytest.raises(ValueError, match="incomplete study breakdown"):
        evidence.history_controls(tmp_path)
