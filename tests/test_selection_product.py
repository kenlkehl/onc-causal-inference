"""Check the product-space extension without requiring the clinical simulator."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import betainc, expit

from oci.estimator_lab.study import Study
from oci.representation_lab import residual_block as base
from oci.representation_lab import selection_product as sel


def setup(n=1400, d=34, q=89):
    rng = np.random.default_rng(225)
    x = rng.normal(size=(n + q, 5))
    raw = rng.normal(size=(n + q, d))
    z = base.Remainder.fit(x[:n], raw[:n]).apply(x, raw)
    signal = np.sign(x[:, 1]) * raw[:, 2]
    a = rng.random(n) < expit(1.8 * signal[:n] + 0.4 * x[:n, 3])
    y = 0.85 * signal[:n] + 0.5 * x[:n, 0] + 0.2 * a + rng.normal(scale=0.5, size=n)
    return x, z, a.astype(float), y, signal


def test_known_common_cause_and_regression_identity():
    x, z, a, y, signal = setup()
    proj = sel.Projection.fit(x, z, a)
    info = proj.adjust(y)
    assert proj.choice.tail <= sel.DEFAULT_LIMIT and proj.choice.degree == 2
    n = len(y)
    full = np.column_stack([a, proj.design[:n], proj.product[:n]])
    old = full[:, : -proj.product.shape[1]]
    c = np.linalg.lstsq(full, y, rcond=None)[0]
    ref = np.linalg.lstsq(old, y, rcond=None)[0]
    assert abs(c[0] - 0.2) < 0.12 and abs(ref[0] - 0.2) > 0.5
    assert info.crude == pytest.approx(c[0] - ref[0], abs=1.0e-10)
    noise = np.sum((y - full @ c) ** 2) / (n - len(c))
    refvar = np.linalg.inv(full.T @ full)[0, 0] - np.linalg.inv(old.T @ old)[0, 0]
    assert info.standard**2 == pytest.approx(noise * refvar, rel=1.0e-9)
    assert np.corrcoef(info.prognosis, signal[n:])[0, 1] > 0.9
    # Adding a treatment coefficient, a location or lower order terms to the
    # response does not alter the incremental treatment adjustment.
    other = proj.adjust(y + 2 * x[:n, 3] + 0.2 * z[:n, 0] + 4.0 + a * 0.75)
    assert other.regular == pytest.approx(info.regular, abs=1.0e-10)


def test_rotation_and_other_query_histories():
    x, z, a, y, _ = setup()
    p = sel.Projection.fit(x, z, a)
    x2, z2 = x.copy(), z.copy()
    x2[-3:] *= -900
    z2[-3:] += 500
    matrix = np.linalg.qr(np.random.default_rng(742).normal(size=(z.shape[1],) * 2))[0]
    other = sel.Projection.fit(x2, z2 @ matrix, a)
    assert p.choice.source == other.choice.source
    assert p.choice.score == pytest.approx(other.choice.score, rel=1.0e-9)
    left = p.adjust(y)
    right = other.adjust(y)
    assert left.crude == pytest.approx(right.crude, abs=1.0e-9)
    np.testing.assert_allclose(left.prognosis[:-3], right.prognosis[:-3], atol=1.0e-9)


def test_reference_for_a_fixed_vector():
    roots = sel.largest_roots(1, 14, 100, 4095)
    p = betainc(7, 43, roots)
    np.testing.assert_allclose(
        np.quantile(p, [0.1, 0.5, 0.9]), [0.1, 0.5, 0.9], atol=0.03
    )
    assert sel.largest_roots(1, 14, 100, 4095) is roots
    with pytest.raises(ValueError):
        sel.largest_roots(20, 10, 99)
    with pytest.raises(ValueError):
        roots[0] = 0.0


def test_dense_solution_invariant_to_change_of_basis():
    x, z, a, _, _ = setup()
    n = len(a)
    rng = np.random.default_rng(910)
    u = np.column_stack([np.ones(n), x[:n]])
    r = a - u @ np.linalg.lstsq(u, a, rcond=None)[0]
    q = np.linalg.qr(np.column_stack([u, r]))[0]
    total = n - u.shape[1]
    lhs = sel.dense(x, q, z, r, total, "test")
    rhs = sel.dense(x @ rng.normal(size=(x.shape[1],) * 2), q, z, r, total, "test")
    assert lhs.score == pytest.approx(rhs.score, abs=1.0e-9)
    assert abs(np.corrcoef(lhs.modulation, rhs.modulation)[0, 1]) > 0.999999


def test_estimator_scope_and_units():
    x, z, a, y, _ = setup()
    n = len(a)
    projection = sel.Projection.fit(x, z, a)
    s = Study(x[:n], a, y, x[n:], "continuous")
    reference = np.zeros((len(x) - n, 2))
    out, info = sel.alternatives(s, reference, projection)
    assert info["selected"] and set(out) == set(sel.METHODS)
    assert np.diff(out["shift"], axis=1).mean() == pytest.approx(info["shift_after"])
    np.testing.assert_allclose(
        np.diff(out["prognosis"], axis=1), np.diff(out["shift"], axis=1)
    )
    identity = replace(projection, choice=replace(projection.choice, tail=0.9))
    safe, d = sel.alternatives(s, reference, identity)
    assert not d["selected"]
    np.testing.assert_equal(safe["prognosis"], reference)
    # Test identical follow-up expressed in two time units, no loss to follow-up.
    obs = 10.0 * expit(y)
    predictions = []
    for t in [1.0, 12.0]:
        surv = Study(x[:n], a, obs * t, x[n:], "rmst", np.ones(n), 10.0 * t)
        forecasts, _ = sel.alternatives(surv, reference + 5.0 * t, projection)
        predictions.append(forecasts["prognosis"] / t)
    np.testing.assert_allclose(*predictions, atol=1.0e-8)
    with pytest.raises(ValueError, match="mismatched"):
        sel.alternatives(replace(s, a=1.0 - a), reference, projection)
    with pytest.raises(ValueError):
        sel.Projection.fit(x, z + 1.0, a)
    with pytest.raises(ValueError):
        projection.adjust(y[1:])
