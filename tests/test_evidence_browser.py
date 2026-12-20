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
