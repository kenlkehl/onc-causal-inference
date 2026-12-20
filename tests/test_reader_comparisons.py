"""Check the comparative panels against their paired aggregate table layouts."""

from itertools import product

import pytest

from scripts.estimator_lab import evidence_browser as report


def values(**overrides):
    return {
        **dict.fromkeys(report.FIELDS, "0.1"),
        "cases": "12",
        "avg": "3",
        "cate": "5",
        "within": "4",
        **overrides,
    }


def trials(path):
    laws = [
        "zero",
        "constant",
        "single",
        "pair",
        "triple",
        "offset",
        "progression",
        "smooth",
        "mixed",
    ]
    cells = {
        "overall": [("", "")],
        "law": product(laws, [""]),
        "strength": product(laws, ["low", "five", "moderate", "strong"]),
    }
    for n, (law, band), name in product(
        (4096, 20480),
        cells[path.stem],
        (
            "hard_adjusted",
            "soft_adjusted",
            "rank_adjusted",
            "rotate_adjusted",
            "soft_raw",
            "soft_same",
            "record_adjusted",
            "hard_same",
        ),
    ):
        view, method = name.split("_")
        yield values(n=str(n), method=method, view=view, law=law, band=band)


def projected(path):
    pairs = (
        ("clinical", "table"),
        ("clinical", "amount"),
        ("new", "table"),
        ("new", "rotation"),
    )
    policies = ["random", "observed"]
    cells = {
        "overall": [("", "", "")],
        "policy": product(policies, [""], [""]),
        "law": product(policies, ["zero", "parity"], [""]),
        "heterogeneity": product(policies, [""], ["constant", "varied"]),
    }
    methods = [
        "reference",
        "project",
        "bag",
        "trees",
        "fixed",
        "shift",
        "scale",
        "overlap",
        "half",
    ]
    for (panel, view), (policy, law, effect), method, ot in product(
        pairs, cells[path.stem], methods, report.OUTCOMES
    ):
        yield values(
            panel=panel,
            view=view,
            policy=policy,
            law=law,
            effect=effect,
            method=method,
            ot=ot,
        )


def subgroups(path):
    if path.parent.parent.name == "group_vectors":
        ns, views = (4096, 16384), ("rotation", "table")
    else:
        ns, views = (4096,), ("table", "amount")
    methods = ["reference", "guarded", "partition", "half", "common"]
    cells = {
        "overall": [("", "")],
        "assignment": product(["random", "observed"], ["small", "large"]),
    }
    for n, view, method, ot, (policy, step) in product(
        ns, views, methods, report.OUTCOMES, cells[path.stem]
    ):
        yield values(
            n=str(n),
            view=view,
            method=method,
            ot=ot,
            policy=policy,
            step=step,
            inside="13",
            outside="3.45",
            proportion="0.091",
            fraction="-0.1",
        )


@pytest.mark.parametrize(
    ("source", "display", "num"),
    [
        (trials, report.trial_search, 28),
        (projected, report.projection, 36),
        (subgroups, report.subgroups, 30),
    ],
)
def test_complete_tables(monkeypatch, tmp_path, source, display, num):
    monkeypatch.setattr(report, "rows", source)
    panel = display(tmp_path)
    assert len(panel["data"]) == len(panel["terms"]) == num
    expected = ("binary",) if source == trials else report.OUTCOMES
    for cell in panel["data"].values():
        assert set(cell) == set(expected)
        for r in cell.values():
            assert set(r) == set(panel["methods"])
            if source == subgroups:
                assert r[panel["base"]]["fraction"] == -0.1
                assert r[panel["base"]]["proportion"] == 0.091
    assert panel["only"] == ("binary" if source == trials else None)
    # A missing strength, assignment or entire view invalidates the panel.
    monkeypatch.setattr(
        report,
        "rows",
        lambda path: (
            r
            for r in source(path)
            if r["view"] != ("hard" if source == trials else "table")
        ),
    )
    with pytest.raises(ValueError):
        display(tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        {"fraction": "nan"},
        {"inside": "-2"},
        {"proportion": "1"},
        {"proportion": "0.08"},
    ],
)
def test_subgroup_comparisons_must_match(tmp_path, monkeypatch, bad):
    def changed(path):
        for j, row in enumerate(subgroups(path)):
            yield row if j else {**row, **bad}

    monkeypatch.setattr(report, "rows", changed)
    with pytest.raises(ValueError, match="subgroup"):
        report.subgroups(tmp_path)


def test_trial_source_rejects_unknown_outcomes_and_duplicate_records(
    tmp_path, monkeypatch
):
    def changed(path, duplicate):
        for j, row in enumerate(trials(path)):
            if j == 0:
                yield row if duplicate else {**row, "ot": "rmst"}
            yield row

    for d in (False, True):
        monkeypatch.setattr(report, "rows", lambda p, dupe=d: changed(p, dupe))
        with pytest.raises(ValueError, match="duplicate|different endpoint"):
            report.trial_search(tmp_path)
