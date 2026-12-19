"""Measurement study checks using stand-in covariates, never reserved histories."""

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import reader_trials as trials


def columns(n, w=78):
    rng = np.random.default_rng(788)
    x = rng.normal(size=(n, w))
    x[:, ::4] = rng.binomial(1, 0.18, size=x[:, ::4].shape)
    x[:, ::9] = rng.poisson(1.1, size=x[:, ::9].shape)
    x[::3, 2::7] = np.nan
    return x


def test_unseen_patients_do_not_define_the_study():
    n = 650
    x = columns(800)
    y = x.copy()
    y[-100:] = 10_000.0
    u = trials.ranks(x, n)
    v = trials.ranks(y, n)
    for law in trials.LAWS:
        f = trials.mechanism(u, n, 1, law, 2)
        g = trials.mechanism(v, n, 1, law, 2)
        np.testing.assert_allclose(f.policy, g.policy)
        assert f.policy.mean() == pytest.approx(f.rate, abs=1.0e-8)
        assert f.policy.min() >= 0.035 and f.policy.max() <= 0.965
        for endpoint in trials.ENDPOINTS:
            a = trials.observe(f, endpoint, "observed")
            b = trials.observe(g, endpoint, "observed")
            np.testing.assert_array_equal(a.treatment, b.treatment)
            np.testing.assert_allclose(a.response, b.response, rtol=1.0e-8)
            np.testing.assert_allclose(a.target[:50], b.target[:50], rtol=1.0e-8)
            if endpoint == "rmst":
                np.testing.assert_array_equal(a.event, b.event)


def test_paired_interventions_scales_and_variation():
    n = 600
    x = columns(810)
    u = trials.ranks(x, n)
    check = []
    for j, law in enumerate(trials.LAWS):
        for r in range(trials.REPEATS):
            f = trials.mechanism(u, n, 2, law, r)
            for endpoint in trials.ENDPOINTS:
                a, b = [trials.observe(f, endpoint, p) for p in trials.POLICIES]
                assert a.description["size"] == b.description["size"]
                assert a.horizon == b.horizon
                np.testing.assert_array_equal(a.target, b.target)
                same = a.treatment == b.treatment
                np.testing.assert_allclose(a.response[same], b.response[same])
                if endpoint == "rmst":
                    np.testing.assert_array_equal(a.event[same], b.event[same])
                    check.append((a.description["size"], a.description["censor"]))
                Study(
                    x[:n], a.treatment, a.response, x[n:], endpoint, a.event, a.horizon
                )
                if endpoint != "continuous":
                    assert np.all((a.target >= 0.0) & (a.target <= a.unit))
                diff = np.diff(a.target, axis=1)
                if law == "zero":
                    assert np.all(diff == 0.0)
                elif law == "common":
                    assert diff.std() < 1.0e-8 and abs(diff.mean()) > 1.0e-5
                else:
                    assert diff.std() > 1.0e-6
    assert set(check) == {
        (size, c)
        for size in ("small", "large", "zero")
        for c in ("independent", "differential")
    }


def test_integrated_survival_and_nonproportional_rates():
    rng = np.random.default_rng(17)
    target = np.array([[0.0005, 0.999], [0.05, 0.95], [0.2, 0.7], [0.55, 0.61]])
    ratio = rng.uniform(0.08, 9.0, size=target.shape)
    cut = 0.34
    early, late = trials.rates(target, ratio, cut)
    np.testing.assert_allclose(trials.mean_time(early, late, cut), target, atol=1.0e-11)
    assert np.all(abs(early[:, 0] / early[:, 1] - late[:, 0] / late[:, 1]) > 1.0e-3)
    t = rng.exponential(size=(200000, *target.shape))
    time = np.minimum(t / early, cut) + np.maximum(0.0, t - cut * early) / late
    np.testing.assert_allclose(np.minimum(1.0, time).mean(0), target, atol=0.003)
    with pytest.raises(ValueError):
        trials.rates(target * 0.0, ratio, cut)


def test_rate_cannot_be_driven_by_prediction_rows():
    rng = np.random.default_rng(757)
    h = rng.normal(size=500)
    a = trials.intercept(h, 0.29, 0.035)
    assert 0.035 + 0.93 * (1.0 / (1.0 + np.exp(-h - a))).mean() == pytest.approx(0.29)
    with pytest.raises(ValueError):
        trials.ranks(np.full((1000, 78), np.nan), 800)


def test_frozen_inputs_need_exact_patient_and_model_alignment(tmp_path):
    from scripts.estimator_lab.reader_eval import REQUIRED, batch, check_plan

    plan = {
        "methods": REQUIRED.copy(),
        "text": "large",
        "combined": "both",
        "rationale": "controls",
    }
    check_plan(plan)
    plan["methods"]["means"] = REQUIRED["large"]
    with pytest.raises(ValueError):
        check_plan(plan)
    folder = tmp_path / "recorded" / "extra"
    folder.mkdir(parents=True)
    ids = np.arange(8)
    np.savez(
        folder / "demo.npz",
        group="extra",
        rows=ids,
        view_z=np.ones((8, 2)),
        private=np.zeros((8, 2)),
    )
    study, d = batch(tmp_path, "demo", "recorded", "view_z", ids)
    assert study.shape == (8, 2) and len(d) == 64
    with pytest.raises(AssertionError):
        batch(tmp_path, "demo", "recorded", "view_z", ids[::-1])
    with pytest.raises(ValueError):
        batch(tmp_path, "demo", "recorded", "private", ids)


def test_protocol_enforces_exact_pairing_in_scoring(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from oci.estimator_lab import network
    from scripts.estimator_lab import reader_eval, reader_summary

    monkeypatch.setattr(reader_eval, "CONTEXT", 256)
    monkeypatch.setattr(trials, "REPEATS", 1)
    monkeypatch.setattr(trials, "LAWS", ("zero",))
    model = network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    conf = SimpleNamespace(frozen="abc", out=tmp_path)
    protocol = {"plan": {"methods": reader_eval.REQUIRED}, "groups": ["a", "b"]}
    x = columns(300)
    phases = trials.ranks(x, 256)
    for site, group in enumerate(protocol["groups"]):
        design = trials.mechanism(phases, 256, site, "zero", 0)
        for endpoint in trials.ENDPOINTS:
            for treatment in trials.POLICIES:
                d = trials.observe(design, endpoint, treatment)
                if d.event is not None:
                    # Force no support in one policy. Other cells end at
                    # the horizon or a known failure in both arms.
                    absent = site == 0 and treatment == "random"
                    d.response[:] = d.horizon * (0.25 if absent else 1.0)
                    d.event[:] = 0.0
                path = reader_eval.path_for(conf, site, 0, "zero", treatment, endpoint)
                spec = {
                    "cohort": group,
                    "frozen": "abc",
                    "digest": reader_eval.study_id(d),
                    "oracle": reader_eval.oracle_id(d),
                    "labels": {**d.description, "supported": reader_eval.supported(d)},
                }
                if not spec["labels"]["supported"]:
                    reader_eval.write(path, {"spec": spec, "scores": {}})
                    continue
                estimate = reader_eval.estimate(x[:, :3], d, endpoint, model, False)
                avg = reader_eval.estimate(x[:, :3], d, endpoint, model, True)
                scores = {
                    k: estimate for k in [*reader_eval.REQUIRED, *reader_eval.BASELINES]
                }
                scores["means"] = avg
                reader_eval.write(path, {"spec": spec, "scores": scores})
    labels, table = reader_summary.score_frame(conf, protocol, reader_eval.path_for)
    assert len(labels) == 12 and len(table) == 77 and labels.supported.sum() == 11
    paired = reader_summary.paired(table, "large")
    assert paired.loc[paired.method == "both", "cate"].abs().max() == 0
    # Swap patient order without changing the marginal oracle distribution.
    d.target[:] = d.target[::-1].copy()
    changed = {**spec, "oracle": reader_eval.oracle_id(d)}
    reader_eval.write(path, {"spec": changed, "scores": scores})
    with pytest.raises(ValueError, match="same target population"):
        reader_summary.score_frame(conf, protocol, reader_eval.path_for)
    scores.pop("numeric")
    reader_eval.write(path, {"spec": spec, "scores": scores})
    with pytest.raises(ValueError):
        reader_summary.score_frame(conf, protocol, reader_eval.path_for)


def test_exposing_secondary_combinations_keeps_the_primary_and_target_blindness(
    monkeypatch,
):
    from pathlib import Path

    from oci.estimator_lab import network
    from scripts.estimator_lab import reader_eval, reader_weights

    monkeypatch.setattr(reader_eval, "CONTEXT", 256)
    ref = network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    x = columns(298)
    item = trials.observe(
        trials.mechanism(trials.ranks(x, 256), 256, 0, "zero", 0), "binary", "random"
    )
    descriptors = x[:, 1:5]
    observation = reader_eval.observed(descriptors, item, "binary")
    original = reader_eval.estimate(descriptors, item, "binary", ref, False)
    models = {"reference": ref, "second": ref}
    scores = reader_weights.results(observation, models, item.target, item.unit)
    assert scores["reference"] == original
    assert scores["second"] == original
    assert set(ref["names"]) <= set(scores)
    assert len(scores) == len(ref["names"]) + 4
    meta = {"methods": list(scores), "readers": ["both", "large"]}
    reader_weights.verify({"both": original}, {"both": scores}, meta)
    with pytest.raises(ValueError, match="missing secondary"):
        reader_weights.verify({"both": original}, {}, meta)
    with pytest.raises(ValueError, match="different study target"):
        bad = {**scores, "second": {**scores["second"], "dvar": 2.0}}
        reader_weights.verify({"both": original}, {"both": bad}, meta)
    before = reader_weights.predict(observation, models)
    item.target[:] = 0.333
    after = reader_weights.predict(
        reader_eval.observed(descriptors, item, "binary"), models
    )
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])
