from types import SimpleNamespace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import metrics, update_transfer
from scripts.estimator_lab.transport_trial import Observation


def example():
    rng = np.random.default_rng(72)
    x = rng.uniform(size=(75, 3))
    s = Study(x[:55], np.arange(55) % 2, rng.integers(2, size=55), x[55:], "binary")
    return s, Observation(
        s.a, s.y, None, None, 1.0, x[55:, 1:], {"gold_label": "hidden"}
    )


def test_visibility_and_shuffle():
    s, obs = example()

    def estimated(study, weights, device):
        assert weights == 1 and device == "cpu"
        assert isinstance(study, Study)
        assert not hasattr(study, "target") and not hasattr(study, "labels")
        assert not np.array_equal(study.query, s.query)
        np.testing.assert_array_equal(study.y, obs.y)
        return {key: study.query[:, :2] for key in update_transfer.METHODS}, {}

    estimates, _ = update_transfer.forecast(s, 1, "cpu", estimate=estimated)
    for pred in estimates.values():
        np.testing.assert_array_equal(pred, s.query[:, :2])
    refs = []
    for key, sub in zip(
        update_transfer.base.SPLITS, (slice(9), slice(9, None)), strict=True
    ):
        e = SimpleNamespace(
            study=SimpleNamespace(query=s.query[sub], outcome="binary", unit=1.0),
            unit=1.0,
            target=obs.target[sub],
        )
        refs.append(
            {"method": "both", "origin": key, **metrics.score(s.query[sub, :2], e)}
        )
    rows = update_transfer.paired(s, obs, 9, "both", estimates, refs)
    assert len(rows) == 2 * len(update_transfer.METHODS)
    refs[1]["dbias"] -= 0.1
    with pytest.raises(AssertionError):
        update_transfer.paired(s, obs, 9, "both", estimates, refs)


def test_invalid_estimator_bank():
    s, _ = example()
    with pytest.raises(ValueError):
        update_transfer.forecast(s, 1, "cpu", estimate=lambda *a, **kw: ({}, {}))
