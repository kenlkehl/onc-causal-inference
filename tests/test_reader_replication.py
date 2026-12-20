"""Test the scoring replay with artificial independent covariates."""

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import reader_eval as first
from scripts.estimator_lab import reader_evidence
from scripts.estimator_lab import reader_replication as rep
from scripts.estimator_lab import reader_trials as sim
from scripts.estimator_lab import replicate_draw as draw


def data(n=550, q=128):
    x = np.random.default_rng(9113).normal(size=(n + q, 78))
    return x, sim.ranks(x, n)


@pytest.mark.parametrize("law", sim.LAWS)
def test_all_parameters_fixed_under_repeated_observations(law):
    _, u = data()
    for j in range(sim.REPEATS):
        surface = sim.mechanism(u, 550, j % 3, law, j)
        for ot in sim.ENDPOINTS:
            by_policy = []
            for policy in sim.POLICIES:
                a, b = draw.paired(surface, ot, policy)
                c = sim.observe(surface, ot, policy)
                assert first.study_id(a) == first.study_id(c)
                assert first.oracle_id(a) == first.oracle_id(b)
                assert not np.array_equal(a.response, b.response)
                assert not np.array_equal(a.treatment, b.treatment)
                assert (a.unit, a.horizon, a.description["censor"]) == (
                    b.unit,
                    b.horizon,
                    b.description["censor"],
                )
                by_policy.append(b)
            r, o = by_policy
            same = r.treatment == o.treatment
            np.testing.assert_array_equal(r.response[same], o.response[same])
            if ot == "rmst":
                np.testing.assert_array_equal(r.event[same], o.event[same])


def test_orthogonal_error_addition_and_interpretation():
    rng = np.random.default_rng(95415)
    truth = rng.normal(size=(180000, 2))
    predictions = [
        0.5 * truth + 0.4 * rng.normal(size=truth.shape) + np.array([-0.1, 0.2])
        for _ in range(2)
    ]
    result = draw.two(*predictions, truth, 1.0)
    for values in result.values():
        draw.check(values)
    report = draw.summary(pd.DataFrame([result["d"]]), "continuous")
    assert report["mean_error"] == pytest.approx(0.3, abs=0.01)
    assert report["fractional_response"] == pytest.approx(0.5, abs=0.005)
    assert report["within_systematic_mse"] == pytest.approx(0.5, abs=0.01)
    assert report["within_variable"] ** 2 == pytest.approx(0.32, abs=0.007)
    assert report["gain_repeat"] == pytest.approx(75.0, abs=0.4)
    assert report["gain"] == pytest.approx(59.0, abs=0.8)
    assert report["slope"] == pytest.approx(0.5 / 0.41, abs=0.015)
    np.testing.assert_allclose(
        draw.summary(pd.DataFrame([result["c"]]), "binary")["error"],
        100.0 * np.sqrt(0.42),
        rtol=0.01,
    )
    # Negative estimates are possible in a finite sample, retain them.
    sign = draw.two(truth + 1.0, truth - 1.0, truth, 1.0)["c"]
    assert sign["mean_persistent"] < 0.0
    with pytest.raises(ValueError, match="decomposition"):
        draw.check({**sign, "noise": 0.0})


def test_zero_variation_and_nonfinite():
    x = np.ones((7, 2))
    s = draw.summary(pd.DataFrame([draw.two(x, x, x, 10.0)["d"]]), "rmst")
    assert s["error"] == s["variable"] == 0.0
    assert all(np.isnan(s[k]) for k in ["gain", "gain_repeat", "reliability", "slope"])
    with pytest.raises(ValueError, match="forecast"):
        draw.two(x, x * x, np.full_like(x, np.nan), 10.0)
    with pytest.raises(ValueError, match="forecast"):
        draw.two(x, x[:-1], x, 10.0)


def test_run_and_recover_all_scores(tmp_path, monkeypatch):
    n, q = 280, 80
    for obj in (first, rep):
        monkeypatch.setattr(obj, "CONTEXT", n)
        monkeypatch.setattr(obj, "QUERY", q)
        monkeypatch.setattr(obj, "NAMES", ("demo",))
    monkeypatch.setattr(rep.reader_summary, "NEW_PATIENTS", ("demo",))
    monkeypatch.setattr(sim, "LAWS", ("common",))
    monkeypatch.setattr(sim, "REPEATS", 1)
    protocol = {
        "plan": {"methods": first.REQUIRED, "text": "large", "combined": "both"},
        "forecasts": True,
        "secondary": {
            "readers": ["both", "documented", "large"],
            "methods": ["reference"],
        },
    }
    x, _ = data(n, q)
    frame = tmp_path / "train"
    frame.mkdir()
    np.save(frame / "documented.fp64.npy", x)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"documented_columns": [*first.BASIC, *[str(j) for j in range(70)]]})
    )
    a = SimpleNamespace(
        frozen="a",
        replication="b",
        indices=[0],
        repeats=[0],
        root=tmp_path,
        out=tmp_path / "out",
        model=Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz",
        retain_predictions=True,
    )
    sample = [("demo", np.arange(n + q), {k: x[:, :6] for k in first.REQUIRED})]
    spec = rep.settings(a, protocol)
    # Fits can proceed in either order, without sharing query predictions.
    rep.run(a, sample, spec)
    first.run(a, sample)
    rep.run(a, sample, spec)
    rep.report(a, protocol, sample, spec)
    dest = a.out / "replicate/summary"
    out = pd.read_csv(dest / "overall.csv")
    pd.testing.assert_frame_equal(out, pd.read_csv(dest / "eligible/overall.csv"))
    assert len(out) == 3 * len(spec["readers"]) * 3
    assert len(pd.read_csv(dest / "followup_overall.csv")) == 4
    released = {
        **protocol,
        "outcomes": list(sim.ENDPOINTS),
        "groups": ["demo"],
        "draws": 1,
        "scenarios": list(sim.LAWS),
        "policies": list(sim.POLICIES),
    }
    audit = {**spec, "primary": rep.extra_panel.checksum(released)}
    with gzip.open(dest / "study_moments.csv.gz", "rt") as f:
        moments = list(csv.DictReader(f))
    with (dest / "support.csv").open() as f:
        support = list(csv.DictReader(f))
    with (dest / "overall.csv").open() as f:
        summary = list(csv.DictReader(f))
    reader_evidence.check_replication(released, audit, support, moments, summary)
    with pytest.raises(ValueError, match="replicated scores"):
        reader_evidence.check_replication(
            released, audit, support, moments[:-1], summary
        )
    changed = next((a.out / "replicate/scores").rglob("means.npz"))
    changed.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="forecast"):
        rep.collect(a, protocol, sample, spec)


def test_alternatives_do_not_modify_the_original():
    n, q = 264, 64
    x, u = data(n, q)
    surface = sim.mechanism(u, n, 1, "triple", 1)
    _, case = draw.paired(surface, "rmst", "random")
    from oci.estimator_lab.study import Study

    s = Study(
        x[:n, :7],
        case.treatment,
        case.response,
        x[n:, :7],
        "rmst",
        case.event,
        case.horizon,
    )
    net = rep.network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    result = rep.forecast(s, net, compare=True)
    usual = rep.forecast(s, net)
    np.testing.assert_array_equal(result["reference"], usual["reference"])
    assert set(result) == {"reference", "calibrated", "limited", "mean"}
