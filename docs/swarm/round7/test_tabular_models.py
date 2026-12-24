"""Checks for training-only adjustment on baseline measurements."""

from __future__ import annotations

import numpy as np
import pytest

from docs.swarm.round7.tabular_models import sparse_nuisance


def _sample():
    rng = np.random.default_rng(610552)
    x = rng.normal(size=(550, 37))
    x[:, 5:8] = rng.integers(0, 2, size=(len(x), 3))
    q = 0.5 + 0.32 * np.tanh(1.5 * x[:, 0] * x[:, 1])
    a = rng.binomial(1, q).astype(float)
    midpoint = x[:, 2] * x[:, 3] + 0.6 * x[:, 4]
    y = midpoint + (a - 0.5) * 0.8 + rng.normal(size=len(a)) * 0.45
    x[rng.random(len(x)) < 0.15, 9] = np.nan
    x[:, 10] = 1.0
    x[:, 11] = np.nan
    return x[:-80], x[-80:], a[:-80], y[:-80], q[-80:], midpoint[-80:]


def _close(first, other, atol=2e-10):
    for v, w in zip(first, other, strict=True):
        np.testing.assert_allclose(v, w, atol=atol, rtol=atol)


def test_recovery_and_equivariance():
    x, xv, a, y, truth, midpoint = _sample()
    q, m0, m1 = sparse_nuisance(x, xv, a, y)
    assert np.corrcoef(q, truth)[0, 1] > 0.8
    assert np.corrcoef((m0 + m1) / 2, midpoint)[0, 1] > 0.95
    _close((1 - q, m1, m0), sparse_nuisance(x, xv, 1 - a, y))
    _close((q, 3 - 2 * m0, 3 - 2 * m1), sparse_nuisance(x, xv, a, 3 - 2 * y))
    _close((q, m0, m1 + 1.4), sparse_nuisance(x, xv, a, y + 1.4 * a))
    # Reflect the effect about the midpoint without changing the assignments.
    _close((q, m0 + 0.8, m1 - 0.8), sparse_nuisance(x, xv, a, y - 1.6 * (a - 0.5)))
    rng = np.random.default_rng(5338)
    rows, cols = rng.permutation(len(x)), rng.permutation(x.shape[1])
    scale = rng.choice([-2.0, 0.5], len(cols))
    xt = x[rows][:, cols] * scale + 4.0
    vt = xv[:, cols] * scale + 4.0
    _close((q, m0, m1), sparse_nuisance(xt, vt, a[rows], y[rows]))


def test_binary_reversal_and_assignment_only():
    x, xv, a, y, _, _ = _sample()
    y = (y > 0.15).astype(float)
    q, m0, m1 = sparse_nuisance(x, xv, a, y, binary=True)
    for prediction in (q, m0, m1):
        assert np.all((0 < prediction) & (prediction < 1))
    _close((1 - q, m1, m0), sparse_nuisance(x, xv, 1 - a, y, binary=True))
    _close((q, 1 - m0, 1 - m1), sparse_nuisance(x, xv, a, 1 - y, binary=True))
    q_only, null0, null1 = sparse_nuisance(x, xv, a)
    np.testing.assert_array_equal(q, q_only)
    assert null0 is null1 is None
    fixed = np.where(a > 0, y, 1.0)
    _, p0, _ = sparse_nuisance(x, xv, a, fixed, binary=True)
    np.testing.assert_allclose(p0, 0.9999)


def test_evaluation_isolation():
    x, xv, a, y, _, _ = _sample()
    before = [v.copy() for v in (x, xv, a, y)]
    full = sparse_nuisance(x, xv, a, y)
    changed = xv.copy()
    changed[1:] *= -500
    changed[2:] = np.nan
    one = sparse_nuisance(x, xv[:1], a, y)
    subset = sparse_nuisance(x, xv[[0, 7, 0]], a, y)
    perturbed = sparse_nuisance(x, changed, a, y)
    for old, small, indexed, with_changes in zip(
        full, one, subset, perturbed, strict=True
    ):
        np.testing.assert_allclose(small, old[:1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(indexed, old[[0, 7, 0]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(with_changes[:1], old[:1], rtol=0, atol=1e-12)
    for orig, after in zip(before, (x, xv, a, y), strict=True):
        np.testing.assert_array_equal(orig, after)


def test_ties_and_empty_dictionary():
    x, xv, a, y, _, _ = _sample()
    for w in (0, 1):
        tr = np.ones((len(a), w))
        ev = np.ones((len(xv), w))
        q, m0, m1 = sparse_nuisance(tr, ev, a, y)
        np.testing.assert_allclose(q, a.mean())
        np.testing.assert_allclose(m0, y[a == 0].mean())
        np.testing.assert_allclose(m1, y[a == 1].mean())
    tr = np.repeat(x[:, 5:6], 770, axis=1)
    ev = np.repeat(xv[:, 5:6], 770, axis=1)
    ev[0, :400] = 1 - ev[0, :400]
    # No arbitrary representative when a tied group spans the scan budget.
    first = sparse_nuisance(tr, ev, a, y)
    second = sparse_nuisance(tr[:, ::-1], ev[:, ::-1], a, y)
    _close(first, second)
    np.testing.assert_allclose(first[0], a.mean())
    q, m0, m1 = sparse_nuisance(x[:8], xv, np.ones(8), y[:8])
    np.testing.assert_allclose(q, 0.9999)
    np.testing.assert_allclose(m0, y[:8].mean())
    np.testing.assert_array_equal(m0, m1)


@pytest.mark.parametrize("bad", ["empty", "length", "assignment", "binary", "nan"])
def test_invalid_training_inputs(bad):
    x, xv, a, y, _, _ = _sample()
    if bad == "empty":
        x, a, y = x[:0], a[:0], y[:0]
    elif bad == "length":
        y = y[:-1]
    elif bad == "assignment":
        a[0] = 0.05
    elif bad == "nan":
        y[0] = np.nan
    with pytest.raises(ValueError):
        sparse_nuisance(x, xv, a, y, binary=bad == "binary")


def test_plain_ablation_matches_final_model_on_complete_draws():
    from docs.swarm.round7.tabular_models import _basis, _predict
    from oci.swarm_pipeline.sparse_propensity import sparse_propensity

    rng = np.random.default_rng(931290)
    x = rng.normal(size=(610, 224))
    a = rng.binomial(1, 0.5 + 0.32 * np.tanh(x[:512, 1] * x[:512, 2])).astype(float)
    full = _basis(x, len(a))
    (ablated,) = _predict(full[:, :224], a, (np.ones(len(a), dtype=bool),), True)
    np.testing.assert_array_equal(ablated, sparse_propensity(x[:512], x[512:], a))
