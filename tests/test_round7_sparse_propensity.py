"""Focused checks for the optional sparse assignment candidate."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline.sparse_propensity import (
    sparse_propensity,
    sparse_propensity_fold,
)


def _sample():
    rng = np.random.default_rng(610571)
    x = rng.normal(size=(620, 73))
    x[:, 5:8] = rng.integers(0, 2, size=(len(x), 3))
    x[rng.random(len(x)) < 0.12, 9] = np.nan
    e = 0.5 + 0.35 * np.tanh(1.3 * x[:, 0] * x[:, 1])
    a = rng.binomial(1, e).astype(float)
    return x[:-100], x[-100:], a[:-100], e[-100:]


def test_recovery_assignment_reversal_and_coding():
    x, v, a, e = _sample()
    q = sparse_propensity(x, v, a)
    assert np.corrcoef(e, q)[0, 1] > 0.7
    assert np.all((q > 0) & (q < 1))
    np.testing.assert_allclose(1 - q, sparse_propensity(x, v, 1 - a), atol=1e-12)
    rng = np.random.default_rng(5235)
    rows, cols = rng.permutation(len(a)), rng.permutation(x.shape[1])
    scale = rng.choice([-1.5, 2.0], size=x.shape[1])
    changed = sparse_propensity(
        x[rows][:, cols] * scale + 3, v[:, cols] * scale + 3, a[rows]
    )
    np.testing.assert_allclose(q, changed, atol=1e-11, rtol=1e-11)


def test_training_and_individual_query_isolation():
    x, v, a, _ = _sample()
    before = [d.copy() for d in (x, v, a)]
    q = sparse_propensity(x, v, a)
    changed = v.copy()
    changed[1:] *= -40.0
    changed[2:] = np.nan
    np.testing.assert_array_equal(q[:1], sparse_propensity(x, changed, a)[:1])
    np.testing.assert_array_equal(q[[0, 8, 0]], sparse_propensity(x, v[[0, 8, 0]], a))
    np.testing.assert_array_equal(q[:1], sparse_propensity(x, v[:1], a))
    # An entirely missing and a constant column on fit rows can vary in evaluation.
    xx = np.column_stack((x, np.full(len(x), np.nan), np.ones(len(x))))
    vv = np.column_stack((v, v[:, :2]))
    np.testing.assert_allclose(q, sparse_propensity(xx, vv, a), atol=1e-12)
    for copy, actual in zip(before, (x, v, a), strict=True):
        np.testing.assert_array_equal(copy, actual)


def test_fold_predictions_exclude_held_assignments_and_preserve_order():
    x, v, a, _ = _sample()
    data = x, v[:18], v[18:]
    indices = np.arange(len(a))
    rows, hold = indices[::2], indices[1::2]
    fitted, query = sparse_propensity_fold(data, a, rows, hold)
    assert query is None
    altered = a.copy()
    altered[hold] = 1 - a[hold]
    reversed_hold, _ = sparse_propensity_fold(data, altered, rows, hold[::-1])
    np.testing.assert_array_equal(fitted, reversed_hold[::-1])
    valid, query = sparse_propensity_fold(data, a, indices, None)
    direct = sparse_propensity(x, v, a)
    np.testing.assert_array_equal(valid, direct[:18])
    np.testing.assert_array_equal(query, direct[18:])


def test_constant_tiny_and_oversized_tie_cases():
    x, v, a, _ = _sample()
    for tr, ev in (
        (x[:, :0], v[:, :0]),
        (np.ones_like(x), v),
        (np.full_like(x, np.nan), v),
        (np.repeat(x[:, 5:6], 385, axis=1), np.repeat(v[:, 5:6], 385, axis=1)),
    ):
        np.testing.assert_allclose(sparse_propensity(tr, ev, a), a.mean())
    np.testing.assert_allclose(sparse_propensity(x[:15], v, a[:15]), a[:15].mean())
    np.testing.assert_allclose(sparse_propensity(x, v, np.zeros_like(a)), 1e-4)
    np.testing.assert_allclose(sparse_propensity(x, v, np.ones_like(a)), 1 - 1e-4)


@pytest.mark.parametrize("bad", ["length", "empty", "fractional", "nan"])
def test_reject_invalid_assignments(bad):
    x, v, a, _ = _sample()
    if bad == "length":
        a = a[:-1]
    elif bad == "empty":
        x, a = x[:0], a[:0]
    elif bad == "fractional":
        a[3] = 0.01
    else:
        a[3] = np.nan
    with pytest.raises(ValueError):
        sparse_propensity(x, v, a)


def test_v35_defaults_preserved():
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    base = UnifiedCausalPipelineV35()
    opt = UnifiedCausalPipelineV35(use_sparse_propensity=True)
    assert not base.use_sparse_propensity and opt.use_sparse_propensity
    assert opt._oof_gate_margin(500) == base._oof_gate_margin(500)
    assert opt._alpha_grid == base._alpha_grid
