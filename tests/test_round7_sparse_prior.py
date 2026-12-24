"""Standalone checks for the training-only sparse effect prior."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline.sparse_prior import (
    _auxiliary_support,
    _prior,
    _residual_weight,
    sparse_prior_effect,
)


def _data():
    rng = np.random.default_rng(73101)
    x = rng.normal(size=(288, 53))
    a = (rng.random(len(x)) < 0.5 + 0.2 * np.tanh(x[:, 0])).astype(float)
    q = 0.5 + 0.16 * np.tanh(x[:, 0])
    y = x[:, 0] + (a - 0.5) * (1.2 * x[:, 2] - 0.9 * x[:, 3] * x[:, 4])
    y += 0.25 * rng.normal(size=len(a))
    m = 0.8 * x[:, 0]
    precision = rng.uniform(0.5, 2.0, len(a))
    return x, rng.normal(size=(34, x.shape[1])), a, y, q, m, precision


def _run(x, xv, xq, a, y, q, m, prec):
    return sparse_prior_effect(x, xv, xq, a - q, y - m, prec, treatment=a, outcome=y)


def _same(first, second, factor=1.0):
    for old, new in zip(first, second, strict=True):
        np.testing.assert_allclose(new, old * factor, rtol=2e-9, atol=2e-9)


def test_sparse_prior_effect_equivariance_and_recovery():
    x, xv, a, y, q, m, prec = _data()
    out = _run(x, xv, xv[:3], a, y, q, m, prec)
    assert abs(out[0].mean()) < 1e-12
    oracle = 1.2 * xv[:, 2] - 0.9 * xv[:, 3] * xv[:, 4]
    assert np.corrcoef(oracle, out[1])[0, 1] > 0.90
    _same(out, _run(x, xv, xv[:3], 1 - a, y, 1 - q, m, prec), -1.0)
    _same(out, _run(x, xv, xv[:3], a, 2.5 * y + 7, q, 2.5 * m + 7, prec), 2.5)
    rng = np.random.default_rng(1248)
    ids = rng.permutation(x.shape[1])
    scale = rng.choice([-2.0, 1.5], size=x.shape[1])
    x1, xv1 = x[:, ids] * scale + 5, xv[:, ids] * scale + 5
    _same(out, _run(x1, xv1, xv1[:3], a, y, q, m, prec))


def test_sparse_prior_query_and_validation_isolation():
    x, xv, a, y, q, m, prec = _data()
    tr, va, query = _run(x, xv, xv[:3], a, y, q, m, prec)
    tr2, va2, q2 = _run(x, xv[[0]], xv[[0]], a, y, q, m, prec)
    np.testing.assert_allclose(va2, va[:1], atol=1e-12)
    np.testing.assert_allclose(q2, query[:1], atol=1e-12)
    np.testing.assert_allclose(tr2, tr, atol=1e-12)
    tr3, va3, q3 = _run(x, xv, None, a, y, q, m, prec)
    assert q3 is None
    np.testing.assert_allclose(tr3, tr, atol=1e-12)
    np.testing.assert_allclose(va3, va, atol=1e-12)
    tr4, _, q4 = _run(x, xv + 200, xv[[1, 0, 0]], a, y, q, m, prec)
    np.testing.assert_allclose(tr4, tr, atol=1e-12)
    np.testing.assert_allclose(q4, query[[1, 0, 0]], atol=1e-12)


@pytest.mark.parametrize(
    "case", ["constant", "tiny", "empty", "perfect", "zero_weight", "one_arm"]
)
def test_sparse_prior_inactive_cases(case):
    x, xv, a, y, q, m, prec = _data()
    if case == "constant":
        x = np.ones_like(x)
    elif case == "tiny":
        x, a, y, q, m, prec = (v[:20] for v in (x, a, y, q, m, prec))
    elif case == "empty":
        x = x[:, :0]
        xv = xv[:, :0]
    elif case == "perfect":
        q = a.copy()
    elif case == "zero_weight":
        prec = np.zeros_like(a)
    elif case == "one_arm":
        a = np.zeros_like(a)
    outputs = _run(x, xv, xv[:1], a, y, q, m, prec)
    for pred, size in zip(outputs, (len(x), len(xv), 1), strict=True):
        assert pred.shape == (size,)
        np.testing.assert_array_equal(pred, 0.0)


def test_sparse_prior_full_prior_and_partial_dictionary():
    x, _, a, y, q, _, _ = _data()
    z, side, strength = _auxiliary_support(x, a, y)
    assert side[0] > side.mean()
    assert 0 <= strength <= 0.5
    assert 0 <= _residual_weight(z, a, q) <= 1
    p = len(side)
    main = np.arange(p)
    i, j = np.triu_indices(p)
    masses = np.r_[np.full(p, 2 / (3 * p)), np.full(len(i), 2 / (3 * p * (p + 1)))]
    full = _prior(main, i, j, masses, side, strength)
    sub = _prior(main, i[:6], j[:6], masses[: p + 6], side, strength)
    np.testing.assert_allclose(full[: p + 6], sub, atol=1e-12)
    assert (full > 0).all()
    assert 0 < 0.55 * sub.sum() < 0.55 * full.sum() < 1


def test_sparse_prior_ties_and_constant_columns():
    x, xv, a, y, q, m, prec = _data()
    # Extra columns tie at the scan limit. All equal-score columns on the
    # boundary must be treated alike, including after a coding reversal.
    xw = np.column_stack((x[:, :8], np.tile(x[:, 12:13], (1, 385))))
    xvw = np.column_stack((xv[:, :8], np.tile(xv[:, 12:13], (1, 385))))
    out = _run(xw, xvw, xvw[:3], a, y, q, m, prec)
    rng = np.random.default_rng(521)
    ids = rng.permutation(xw.shape[1])
    perm = _run(-xw[:, ids], -xvw[:, ids], -xvw[:3, ids], a, y, q, m, prec)
    _same(out, perm)
    const = np.column_stack((xw, np.ones(len(xw))))
    const_v = np.column_stack((xvw, np.ones(len(xvw))))
    _same(out, _run(const, const_v, const_v[:3], a, y, q, m, prec))
