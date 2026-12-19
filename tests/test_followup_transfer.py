from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import followup_transfer as panel


def simple():
    rng = np.random.default_rng(37192)
    x = rng.normal(size=(115, 5))
    y = rng.uniform(1.0, 300.0, size=115)
    return Study(x, np.arange(115) % 2, y, x[:22], "rmst", np.ones(115), 365.0)


def test_factual_forecast_undo_and_checksums(tmp_path):
    s = simple()

    def solver(study, signal, device):
        np.testing.assert_allclose(signal, s.y / s.unit)
        return {k: study.query[:, :2] for k in panel.space.NAMES}

    pred, info = panel.forecast(s, "cpu", solver=solver)
    for p in pred.values():
        np.testing.assert_array_equal(p, s.query[:, :2])
    key = (2, 1, "both", "zero", "selected", "rmst")
    path = tmp_path / "case.json"
    panel.freeze(path, key, "id", pred, info)
    ref = {k: s.query[:, :2] for k in panel.space.NAMES}
    x, t = panel.verify(path, key, "id", ref)
    assert t == info and set(x) == set(panel.METHODS)
    with pytest.raises(ValueError):
        panel.verify(path, key, "other", ref)
    with pytest.raises(AssertionError):
        panel.verify(path, key, "id", {k: a + 1 for k, a in ref.items()})
    with path.with_suffix(".npz").open("ab") as fp:
        fp.write(b"changed")
    with pytest.raises(ValueError):
        panel.verify(path, key, "id", ref)


def test_matches_reference_regression_without_censoring():
    s = simple()
    pred, _ = panel.forecast(s, "cpu")
    old = panel.space.compute(s, "cpu")
    for mode in panel.followup.MODES:
        for key, x in old.items():
            np.testing.assert_allclose(pred[mode + "_" + key], x)
    with pytest.raises(ValueError):
        panel.forecast(
            replace(s, outcome="continuous", event=None, horizon=None), "cpu"
        )
