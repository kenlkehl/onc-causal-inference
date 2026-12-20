"""Predictions use factual observations and preserve the horizon and archives."""

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import history_classical as check


@pytest.mark.parametrize(
    "outcome,horizon", [("binary", None), ("continuous", None), ("rmst", 153.0)]
)
def test_unit_and_arguments(outcome, horizon, monkeypatch):
    rng = np.random.default_rng(154)
    t = np.arange(44) % 2
    y = (np.arange(44) % 3 == 1).astype(float)
    c, e = y, y if horizon else None
    if horizon:
        c = y * horizon
    s = Study(
        rng.normal(size=(44, 6)), t, c, rng.normal(size=(11, 6)), outcome, e, horizon
    )

    def predict(x, a, v, d, query, endpoint):
        assert d is s.event and query is s.query
        np.testing.assert_equal(y, v)
        assert x is s.x and a is s.a and endpoint == s.outcome
        return {k: np.tile([0.05, 0.1], (11, 1)) for k in check.classical.METHODS}

    monkeypatch.setattr(check.classical, "predict", predict)
    actual = check.predict(s)
    assert set(actual) == set(check.NAMES)
    for value in actual.values():
        np.testing.assert_allclose(value / s.unit, np.tile([0.05, 0.1], (11, 1)))


def test_match_both_readers(tmp_path):
    path = tmp_path / "test.json"
    meta = {"spec": {"labels": {"supported": True}}}
    method = {k: np.zeros((check.repeat.QUERY, 2)) for k in check.NAMES}
    out = {
        name: check.archive.save(path, name, method, check.repeat.QUERY)
        for name in check.READERS
    }
    check.primary.write(path, {"meta": meta, "output": out})
    assert set(check.read(path, meta)) == set(check.READERS)
    with pytest.raises(ValueError):
        check.read(path, {**meta, "unknown": 0})
    with check.archive.name_for(path, "all").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError):
        check.read(path, meta)


def test_matched_bootstrap_preserves_case_repetitions():
    import pandas as pd

    from scripts.estimator_lab import history_classical_report as analysis

    rows = []
    for ot in ("binary", "continuous"):
        for j in range(4):
            for name in ["hybrid", *check.classical.METHODS]:
                for k in range(2):
                    scale = 1.0 if name == "hybrid" else 4.0
                    rows.append(
                        {
                            "ot": ot,
                            "reader": "all",
                            "cohort": "example",
                            "repeat": j,
                            "law": "pair",
                            "size": "small",
                            "method": name,
                            "draw": k,
                            **dict.fromkeys(analysis.STATS, scale * (1.0 + k)),
                        }
                    )
    q = pd.DataFrame(rows)
    paired = analysis.paired(q, n=10)
    expected = np.where(paired.ot == "continuous", 1.0, 100.0) * (-np.sqrt(1.5))
    for column in ["difference", "lo", "hi"]:
        np.testing.assert_allclose(paired[column], expected)
    with pytest.raises(ValueError):
        analysis.paired(q.iloc[:-1], n=10)


def test_second_draw_followup_forecasts(tmp_path):
    from scripts.estimator_lab.history_classical_report import forecast_names

    plan = {"followup": "all", "alternates": ["calibrated", "limited", "mean"]}
    spec = {"secondary": {"methods": ["reference", "groups"]}}
    assert (
        forecast_names(True, spec, plan, "all", "rmst") == spec["secondary"]["methods"]
    )
    for reader, outcome in (("full", "rmst"), ("all", "binary"), ("all", "continuous")):
        assert forecast_names(False, spec, plan, reader, outcome) == ["reference"]

    names = forecast_names(False, spec, plan, "all", "rmst")
    dst = tmp_path / "predictions.json"
    data = {
        k: np.full((5, 2), float(i))
        for i, k in enumerate(["reference", *plan["alternates"]])
    }
    checksum = check.archive.save(dst, "all", data, 5)
    values = check.archive.read(dst, "all", checksum, 5, names)
    np.testing.assert_array_equal(values["reference"], data["reference"])
    del data["limited"]
    checksum = check.archive.save(dst, "all", data, 5)
    with pytest.raises(ValueError, match="different forecasts"):
        check.archive.read(dst, "all", checksum, 5, names)
