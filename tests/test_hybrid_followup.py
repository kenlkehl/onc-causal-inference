from dataclasses import replace

import numpy as np
import pytest

from scripts.estimator_lab import hybrid_followup as hf


def test_original_reproduces_existing_fit_and_stays_isolated():
    ex = hf.bank.generate(51, 180, "selected", "pair", nq=20, p=10).query
    model = hf.network.load(hf.base.projection(hf.Path("research_models")))
    s = ex.study
    old = hf.adaptive.conditional
    f = old(s)
    expected = hf.predict(s, model)
    actual = hf.intervene(s, model, f)
    assert old is hf.adaptive.conditional
    np.testing.assert_allclose(expected, actual)
    results, _ = hf.forecast(s, model)
    np.testing.assert_allclose(results["original"], expected, rtol=1.0e-6, atol=1.0e-6)
    with pytest.raises((ValueError, KeyError)):
        hf.intervene(s, {}, f)
    assert old is hf.adaptive.conditional
    with pytest.raises(ValueError):
        hf.intervene(s, model, replace(f, signal=s.y[:-1]))


def test_complete_and_absent_followup():
    ex = hf.bank.generate(97, 215, "randomized", "observed", nq=14, p=9).query
    s = ex.study
    baseline = hf.responses(s)
    for v in baseline.values():
        np.testing.assert_allclose(v.signal, s.y / s.unit)
    bad = replace(s, y=np.full(s.n, 0.04 * s.unit), event=np.zeros(s.n))
    assert hf.forecast(bad, None) is None


def test_arm_mean_adjustment_and_no_query_response(monkeypatch):
    s = hf.bank.generate(52, 500, "selected", "weak", nq=20, p=10).query.study
    previous = hf.responses(s)

    def dummy(study, weights):
        assert study.outcome == "rmst"
        v = hf.adaptive.conditional(study).signal
        return np.tile(
            [v[study.a == a].mean() * study.unit for a in (0, 1)], (len(study.query), 1)
        )

    monkeypatch.setattr(hf, "predict", dummy)
    expected = previous["calibrated"].signal - previous["limited"].signal
    values, stats = hf.forecast(s, None)
    shift = np.array([expected[s.a == a].mean() * s.unit for a in (0, 1)])
    np.testing.assert_allclose(
        values["mean"], np.clip(values["limited"] + shift, 0, s.unit)
    )
    assert set(stats) == set(hf.METHODS)
    assert stats["limited"]["weight"] <= 5.000001
