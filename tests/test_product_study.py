"""End-to-end controls for a frozen treatment-only interaction search."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import product_study as estimator
from scripts.estimator_lab import metrics
from scripts.estimator_lab import selection_experiment as runner
from scripts.estimator_lab import selection_population as sim


@pytest.mark.parametrize("block", [1, 6, 11])
def test_selection_population_is_nested_and_paired(block):
    data = sim.patients(block, n=720, p=70, q=40)
    for law in sim.LAWS:
        truth = sim.surface(data, law)
        assert np.all((truth.propensity > 0.055) & (truth.propensity < 0.945))
        assert np.all((truth.mu > 0.0) & (truth.mu < 1.0))
        for ot in ENDPOINTS:
            s = sim.study(data, truth, "selected", ot, 400)
            t = sim.study(data, truth, "selected", ot, 720)
            u = sim.study(data, truth, "randomized", ot, 720)
            assert t.labels["bias_expected"] == u.labels["bias_expected"]
            assert t.unit == u.unit == s.unit
            for obs in ("a", "x", "y", "event"):
                if getattr(t.study, obs) is not None:
                    np.testing.assert_array_equal(
                        getattr(s.study, obs), getattr(t.study, obs)[:400]
                    )
            np.testing.assert_array_equal(s.target, t.target)
            np.testing.assert_array_equal(s.target, u.target)
            np.testing.assert_array_equal(t.study.query, u.study.query)
            assert s.study.query.shape == (40, 70)
            assert s.labels["effect_sd"] == pytest.approx(
                np.diff(t.target, axis=1).std() / t.unit
            )
            if law in ("pair", "triple", "two_weak", "separate"):
                np.testing.assert_array_equal(s.target[:, 0], s.target[:, 1])
            if ot != "continuous":
                assert np.all((s.target > 0.0) & (s.target < s.unit))
            if ot == "rmst":
                assert s.unit == s.study.horizon
                np.testing.assert_array_equal(s.study.event[s.study.y == s.unit], 0.0)


def test_fitted_search_and_scores_are_separate():
    data = sim.patients(0, n=1200, p=72, q=40)
    truth = sim.surface(data, "modifier")
    examples = [sim.study(data, truth, "selected", ot, 1200) for ot in ENDPOINTS]
    x = examples[0].study
    context = estimator.earlier.Context.fit(x.x, x.query)
    model = estimator.Model.fit(context, x.a)
    weights = network.load(Path("research_models/learned_history_large/regression.npz"))
    accepted = []
    for ex in examples:
        s = ex.study
        pred, info = model.estimate(s, weights)
        assert set(pred) == set(runner.METHODS)
        assert set(ex.labels).isdisjoint(info)
        accepted.append((info["basis"], info["criterion"], info["degree"]))
        record = {
            "scores": {key: metrics.score(value, ex) for key, value in pred.items()},
            "labels": ex.labels,
            "info": info,
            "sample": metrics.fingerprint(ex),
            "version": "test",
        }
        key = (0, 1200, "modifier", "selected", s.outcome)
        assert runner.verify(record, key, "test") is record
        with pytest.raises(ValueError, match="unmatched patient targets"):
            runner.verify(
                {**record, "labels": {**ex.labels, "effect_sd": 1.0}}, key, "test"
            )
        with pytest.raises(ValueError, match="comparison"):
            runner.verify({**record, "version": "old"}, key, "test")
        for value in pred.values():
            assert value.shape == (40, 2)
            if s.outcome != "continuous":
                assert np.all((value >= 0.0) & (value <= s.unit))
    assert len(set(accepted)) == 1
    # Cached fits are invalid for different assignments or query covariates.
    for changed in (replace(x, a=1.0 - x.a), replace(x, query=-x.query)):
        with pytest.raises(ValueError):
            model.estimate(changed, weights)
