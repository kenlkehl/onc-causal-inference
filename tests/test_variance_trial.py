import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import variance_trial as trial


def test_no_coordinate_or_outcome_leakage():
    z, g, history, raw, encoder, scale = trial.make_population(
        3, "varying", m=8000, p=8, n=800, q=64
    )
    np.testing.assert_allclose(scale.mean(0), 1.0)
    np.testing.assert_allclose(raw @ encoder, history)
    maps, _ = trial.changes(z, g)
    a, y, t = trial.labels(3, raw, 0.1, 800)
    scores = trial.overlap(encoder, maps["historical"])
    assert scores["axis"] > 0.9
    formed = history @ maps["historical"]
    s = Study(formed[:800], a, y, formed[800:], "binary")
    pred = trial.predict(s)
    assert np.isfinite(pred).all()
    raw[:] = 0.0
    t[:] = np.nan
    isolated = trial.predict(Study(s.x, a, y, s.query[:3], "binary"))
    np.testing.assert_allclose(pred[:3], isolated, atol=2.0e-6)


def test_shared_clinical_context_across_measurement_experiments():
    observed = []
    matrices = []
    for kind in trial.SETTINGS:
        _z, _g, x, u, w, shift = trial.make_population(
            4, kind, p=12, m=3008, n=800, q=20
        )
        np.testing.assert_allclose(shift.mean(0), 1.0)
        if kind == "ties":
            np.testing.assert_allclose(shift[:, ::2], shift[:, 1::2])
        if kind == "same":
            assert np.all(shift == 1.0)
        matrices.append(w)
        a, y, truth = trial.labels(4, u, 0.05, 800)
        observed.append((a, y, truth))
        assert truth.shape == (20, 2)
        assert x.shape == (820, 12)
        np.testing.assert_allclose(abs(truth[:, 1] - truth[:, 0]), 0.05)
    for t in observed[1:]:
        for a, b in zip(t, observed[0], strict=True):
            np.testing.assert_array_equal(a, b)
    assert not np.allclose(matrices[0], matrices[-2])
    with pytest.raises(ValueError, match="population"):
        trial.make_population(4, "test")


def test_balanced_equal_noise_risk_matches_stated_scale():
    x = np.random.default_rng(3871).normal(size=(8000, 8))
    a, y, truth = trial.labels(2, x, 0.05, 4000)
    assert set(np.unique(truth)) == {0.475, 0.525}
    assert a.mean() == pytest.approx(0.5, abs=0.03)
    assert y.mean() == pytest.approx(0.5, abs=0.03)
