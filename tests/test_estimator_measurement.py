"""Confounding ambiguity from otherwise well-measured, pre-index factors."""

import pytest

from scripts.estimator_lab.measurement import experiment


def test_identical_observation_worlds():
    a = experiment(1, 0.1)
    assert a["apparent_ate"] == pytest.approx(0.06428571428571428)
    assert a["spurious_sd"] < 1.0e-12
    b = experiment(2, 0.1)
    assert b["apparent_ate"] < a["apparent_ate"] and b["spurious_sd"] > 0.05
    assert experiment(5, 0.1, copy=1.0)["apparent_ate"] == pytest.approx(a["apparent_ate"])
    assert 0.005 < experiment(5, 0.1)["apparent_ate"] < 0.006
    for err, params in [(0.0, {}), (0.05, {"selection": 0.0}), (0.4, {"risk": 0.0})]:
        assert abs(experiment(3, err, **params)["apparent_ate"]) < 1.0e-12
    with pytest.raises(ValueError):
        experiment(3, 0.1, selection=0.5)
