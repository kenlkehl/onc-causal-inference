"""Regression tests of the audit summary. No private source or fitting."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "round7" / "public"
spec = importlib.util.spec_from_file_location("summary", HERE / "summarize.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def fixture():
    rows = []
    with (PUBLIC / "development.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] != "reference" or row["draw"] != "0":
                continue
            for tag in summary.LABELS:
                if tag == "followup" and row["outcome"] != "rmst":
                    continue
                method = "reference" if tag == "reference" else "candidate"
                rows.append(
                    dict(
                        row,
                        variant=tag,
                        method=method,
                        joint_advisory="0",
                        followup_advisory="0",
                    )
                )
    return rows


def test_matching_and_required_parent():
    rows = fixture()
    x = next(r for r in rows if r["law"] == "r4_01" and r["variant"] == "phrase")
    x["scaled_pehe"] = str(0.7 + float(x["scaled_pehe"]))
    results = summary.compare(iter(rows))
    assert results["reference"]["point_pairs"] == 7
    assert results["phrase"]["scaled_pehe"]["change"] == pytest.approx(0.1)
    assert results["transport"]["scaled_pehe"]["change"] == pytest.approx(-0.1)
    assert results["transport"]["scaled_pehe"]["wins"] == 1
    assert results["followup"]["fits"] == 2
    assert results["followup"]["point_pairs"] == 1
    assert results["followup"]["totals"]["fn"] == 86


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("law", "wrong_law"),
        ("key", "wrong"),
        ("scaled_abs_ate", "nan"),
        ("tp", "1"),
        ("released", "False"),
        ("method", "reference"),
    ],
)
def test_malformed_pair(key, value):
    rows = fixture()
    rows[1][key] = value
    with pytest.raises(ValueError):
        summary.compare(rows)


def test_drop_unmatched_point_even_when_number_survives():
    rows = fixture()
    rows[1].update(released="False", withheld="True", scaled_abs_ate="123")
    result = summary.compare(rows)
    assert result["phrase"]["point_pairs"] == 6
    assert result["transport"]["point_pairs"] == 6
    assert result["transport"]["returned"] == 7
    assert result["phrase"]["scaled_abs_ate"]["change"] == 0
    assert result["combined"]["point_pairs"] == 7


def test_probe_roster():
    p = json.loads((PUBLIC / "probes.json").read_text())
    with pytest.raises(ValueError, match="fingerprint"):
        summary.probes(p)
    # Same job names and parameters as the verified retired public records.
    p["source"] = summary.SOURCE
    for r in p["results"]:
        r["source"] = summary.SOURCE
    assert len(summary.probes(p)["reference"]["ratios"]) == 5
    p["results"][0]["job"] = "reference.invalid"
    with pytest.raises(ValueError, match="identity"):
        summary.probes(p)


def test_matching_predictions_must_use_same_settings_and_patients():
    spec = importlib.util.spec_from_file_location("versions", HERE / "versions.py")
    versions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(versions)
    baseline = versions.records(PUBLIC, True)
    rows = list(versions.compare(baseline, baseline))
    assert len(rows) == 18
    assert not any(
        item["different_arrays"] or item["added_warnings"] or item["removed_warnings"]
        for item in rows
    )
    assert sum(item["point_pair"] for item in rows) == 14
    key = next(iter(baseline))
    modified = dict(baseline)
    r, m, d = baseline[key]
    modified[key] = (r, {**m, "seed": 1}, d)
    with pytest.raises(ValueError, match="settings"):
        list(versions.compare(baseline, modified))
    changed = d["cate"].copy()
    changed[0] += 0.8
    modified[key] = (r, m, {**d, "cate": changed})
    assert (
        sum(item["different_cates"] for item in versions.compare(baseline, modified))
        == 1
    )
