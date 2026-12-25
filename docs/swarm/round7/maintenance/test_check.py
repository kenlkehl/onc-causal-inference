"""Paired public comparisons must preserve patient identity and masks."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "comparison", Path(__file__).with_name("check.py")
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_equal_warning_counts_do_not_establish_equal_warnings():
    common = {"followup_unsupported_query_mask": [True, True, False]}
    first = {**common, "query_positivity_supported": [False, True, True]}
    second = {**common, "query_positivity_supported": [True, False, True]}
    assert check.changes(check.masks(first, 3), check.masks(second, 3)) == {
        "assignment": 2
    }
    assert check.changes(
        check.masks(first, 3),
        check.masks({"query_positivity_supported": [False, True, True]}, 3),
    ) == {"followup": 2, "any_warning": 1}


def test_repeated_ambiguous_patient():
    extra = {"query_ambiguous": [True, False]}
    first = {
        "support_screen": {"lexical": extra, "factors": extra},
        "followup_support": extra,
    }
    assert check.changes(check.masks(first, 2), check.masks({}, 2)) == {"ambiguous": 1}
    with pytest.raises(ValueError):
        check.masks(first, 1)


def test_undefined_withheld_elements_and_small_differences():
    x = np.array([np.nan, 3.0])
    y = np.array([np.nan, np.nextafter(3.0, 4.0)])
    assert check.changes({"pred": x, "aux": x}, {"pred": y}) == {
        "pred": 1,
        "aux": "availability",
    }
    assert not check.changes({"pred": x}, {"pred": x.copy()})
    assert check.different({"x": None, "y": 0}, {"z": None, "y": 0}) == ["x", "z"]


history_spec = importlib.util.spec_from_file_location(
    "history", Path(__file__).with_name("paired_history.py")
)
history = importlib.util.module_from_spec(history_spec)
history_spec.loader.exec_module(history)
DATA = Path(__file__).resolve().parents[1] / "public" / "development.csv"


def test_historical_summary_requires_exact_pairs():
    early = history.read(DATA, "reference")
    later = history.read(DATA, "candidate")
    results = list(history.summarize(early, {"start": early, "m": later}))
    assert [r["paired"] for r in results[::2]] == [14, 6, 8, 0]
    assert all(r["hits"] is None and r["scaled_pehe"] is None for r in results[-2:])
    a, b = list(later)[:2]
    later[a]["key"], later[b]["key"] = later[b]["key"], later[a]["key"]
    with pytest.raises(ValueError, match="changed populations"):
        list(history.summarize(early, {"start": early, "m": later}))


def test_shared_eligibility_and_separate_safety_denominators():
    early = history.read(DATA, "reference")
    later = history.read(DATA, "reference")
    a, b = [k for k, r in later.items() if r["null"] == "True"][:2]
    later[a].update(advisory="True", scaled_abs_ate="123")
    later[b].update(withheld="True", released="False", scaled_abs_ate="", fp="1234")
    results = list(history.summarize(early, {"start": early, "m": later}))
    assert [r["paired"] for r in results[::2]] == [12, 4, 8, 0]
    assert results[0]["scaled_abs_ate"] == results[1]["scaled_abs_ate"]
    assert results[1]["scaled_abs_ate_wins_vs_start"] == 0
    assert results[1]["fp"] >= 1234
    assert results[1]["advisories"] == results[1]["withheld"] == 1


def test_changed_diagnostics_include_nested_type_changes():
    a = {"x": {"old": None, "array": [1, 2], "numeric": 0, "same": 1.2}}
    b = {"x": {"new": None, "array": [2, 1], "numeric": False, "same": 1.2}}
    assert list(check.paths(a, b)) == [
        ("edited", "/x/array"),
        ("added", "/x/new"),
        ("type_changed", "/x/numeric"),
        ("removed", "/x/old"),
    ]
