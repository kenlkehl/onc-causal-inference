"""Extra views are distinguished before scoring and cannot replace the primary."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import chart_inputs, confirm


def test_additional_inputs_are_explicit_and_nested(monkeypatch, tmp_path):
    monkeypatch.setattr(chart_inputs, "N", 3)

    def read(c, q):
        assert list(c) == [0, 1, 2] and q == [3, 4]
        return np.ones((3, 8)), 2 * np.ones((2, 8)), {"factor_columns": 3, "neural_columns": 2}

    m = SimpleNamespace(reader=SimpleNamespace(read=read))
    data, _stats = chart_inputs.encode(m, list(range(5)), "indirect")
    assert set(data) == {"indirect", "adapted"}
    assert data["adapted"].shape == (5, 8)
    np.testing.assert_array_equal(data["adapted"][:, :5], data["indirect"])
    data, _ = chart_inputs.encode(m, list(range(5)), "vocabulary")
    assert set(data) == {"vocabulary"}
    data, _ = chart_inputs.encode(m, list(range(5)), "text")
    assert set(data) == {"text", "neural"} and data["neural"].shape == (5, 2)
    assert not set(confirm.CLINICAL) & {"vocabulary", "adapted", "indirect"}


def test_reader_ablation_cannot_silently_supply_another_condition(tmp_path):
    dest = tmp_path / "site"
    dest.mkdir()
    path = dest / "indirect.npz"
    path.write_bytes(b"synthetic measure test")
    info = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bundle_sha256": "ok",
        "short": False,
        "language_model": False,
        "mode": "indirect",
    }

    def verify():
        path.with_suffix(".json").write_text(json.dumps(info))
        confirm.verify_features(tmp_path, "site", {"study": "ok"}, ("adapted",))

    with pytest.raises(ValueError):
        verify()
    info["auxiliary"] = "indirect"
    verify()
    path.write_bytes(b"different bytes")
    with pytest.raises(ValueError):
        verify()


def test_probes_drop_unavailable_labels_and_mask_missing_histories():
    from scripts.estimator_lab.chart_probe import evaluate

    rng = np.random.default_rng(188)
    x = rng.normal(size=(302, 3))
    y = x.copy()
    x[20:24] = np.nan
    x[181] = np.nan
    x[:, 2] = np.nan
    y[:98, 2] = np.nan
    y[2, 0] = np.nan
    observations = list(evaluate(x, y, ["a", "b", "c"], context=170))
    assert {f["name"] for f in observations} == {"a", "b"}
    assert min(f["r2"] for f in observations) > 0.9
    assert min(f["n_context"] for f in observations) == 169
    assert min(f["n_query"] for f in observations) == 132
    with pytest.raises(ValueError, match="no usable"):
        list(evaluate(x[:, 2:], y, ["a", "b", "c"], context=170))
    with pytest.raises(ValueError, match="mismatched"):
        list(evaluate(x, y[:-1], ["a", "b", "c"], context=170))
