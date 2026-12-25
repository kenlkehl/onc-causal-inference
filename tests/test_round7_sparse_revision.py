"""Public examples isolating scale, treatment residual and model link."""

import numpy as np
import pytest

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline import sparse_prior as sp
from oci.swarm_pipeline.sparse_propensity import sparse_propensity


def test_rare_treatment_calibrated_subgroups():
    # Exactly 10.7% treated, with prevalences of 3% and 50% respectively.
    x = np.repeat([0.0, 1.0], [39300, 7700])[:, None]
    a = np.zeros(len(x))
    a[:1179] = 1.0
    a[-3850:] = 1.0
    pred = sparse_propensity(x, np.array([[0.0], [1.0]]), a)
    np.testing.assert_allclose(pred, [0.03, 0.50], atol=0.003)
    np.testing.assert_allclose(
        1.0 - pred, sparse_propensity(x, np.array([[0.0], [1.0]]), 1.0 - a), atol=1e-11
    )


def test_observed_scale_does_not_count_missing_rows():
    x = np.array([[1.0], [3.0], [5.0], [7.0], [9.0]])
    expected = pa._standardize(x, len(x))
    extra = np.vstack([x, np.full((15, 1), np.nan), np.array([[1e12]])])
    scaled = pa._standardize(extra, 20)
    np.testing.assert_array_equal(scaled[:5], expected)
    np.testing.assert_array_equal(scaled[5:20], 0.0)
    assert scaled[-1, 0] == 5.0


def _fixture():
    rng = np.random.default_rng(184237)
    raw = rng.normal(size=(640, 8))
    a = rng.binomial(1, 0.5 + 0.35 * np.tanh(raw[:400, 1])).astype(float)
    q = np.clip(
        0.5 + 0.15 * np.tanh(raw[:400, 1]) + rng.normal(scale=0.21, size=len(a)),
        0.05,
        0.95,
    )
    w = a - q
    y = 3.0 * w * raw[:400, 0] + 0.03 * rng.normal(size=len(a))
    return raw[:400], raw[400:], a, q, y


def _run(x, v, a, q, y):
    return sp.sparse_prior_effect(
        x, v, v[:2], a - q, y, np.ones(len(y)), treatment=a, outcome=y
    )


def test_missing_modifier_keeps_value_and_missing_indicator():
    x, v, a, q, y = _fixture()
    x[0, 0] = np.nan
    _, out, _ = _run(x, v, a, q, y)
    assert np.corrcoef(out, v[:, 0])[0, 1] > 0.98
    z = v.copy()
    z[0, 0] = np.nan
    _, more, qpred = _run(x, z, a, q, y)
    assert np.isfinite(qpred).all()
    np.testing.assert_allclose(more[1:], out[1:], atol=1e-11)
    mask = x[:, 2] < 0
    y2 = (a - q) * np.where(mask, 2.0, -2.0)
    tr = np.where(mask, np.nan, 4.0)[:, None]
    val = np.array([[4.0], [np.nan]])
    _, changed, _ = _run(tr, val, a, q, y2)
    assert changed[1] - changed[0] > 3.0


def test_score_uses_supplied_residual_only(monkeypatch):
    x, v, a, q, y = _fixture()
    original = sp._score_dictionary
    seen = []

    def spy(data, w, r):
        seen.append(w.copy())
        return original(data, w, r)

    monkeypatch.setattr(sp, "_score_dictionary", spy)
    _run(x, v, a, q, y)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], a - q)


@pytest.mark.parametrize("path", ["sparse", "phrase"])
def test_inf_does_not_become_a_measurement_or_missing_value(path):
    x, v, a, q, y = _fixture()
    x[3, 4] = np.inf
    with pytest.raises(ValueError, match="nfinite"):
        _run(x, v, a, q, y) if path == "sparse" else pa._standardize(x, len(x))
