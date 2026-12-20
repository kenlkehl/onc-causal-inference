from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.representation_lab import residual_block as rb


def sample(n=1400, p=32, q=200):
    rng = np.random.default_rng(4125)
    h = rng.normal(size=(n + q, 6))
    z = rng.normal(size=(n + q, p))
    z += h @ rng.normal(size=(6, p))
    a = (rng.uniform(size=n) < expit(z[:n, 0] * 0.7)).astype(float)
    m = rb.Remainder.fit(h[:n], z[:n])
    return rng, h, z, a, m.apply(h, z)


def test_projection_keeps_information_beyond_the_leading_measurements():
    rng, h, b, a, z = sample()
    n = len(a)
    np.testing.assert_allclose(z[:n].T @ z[:n] / n, np.eye(z.shape[1]), atol=1.0e-9)
    np.testing.assert_allclose(h[:n].T @ z[:n] / n, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(z[:n].mean(0), 0.0, atol=1.0e-9)
    with pytest.raises(ValueError, match="residual"):
        rb.Remainder.fit(h, h @ rng.normal(size=(h.shape[1], 8)))
    padded = np.column_stack([b, h])
    w = rb.Remainder.fit(h[:n], padded[:n]).apply(h, padded)
    np.testing.assert_allclose(w[n:] @ w[:n].T, z[n:] @ z[:n].T, atol=1.0e-8)


def test_mean_adjustment_has_correct_sign_even_with_correlated_features():
    rng, _h, _b, a, z = sample()
    n = len(a)
    a = (rng.uniform(size=n) < expit(z[:n, 4] * 1.6)).astype(float)
    base = z[:n, 4] + 0.5 * z[:n, 2]
    y = base + a * 0.25
    measured = y[a == 1].mean() - y[a == 0].mean()
    assert measured > 0.9
    model = rb.TailRegression.fit(z, a)
    plain, shrunk, patient, _ = model.correct(y)
    for update in (plain, shrunk):
        assert measured + update[1] - update[0] == pytest.approx(0.25, abs=1.0e-5)
    assert np.mean((patient[:, 0] - z[n:, 4] - 0.5 * z[n:, 2]) ** 2) < 0.01
    assert np.std(patient[:, 1] - patient[:, 0]) < 0.01
    # No adjustment can be justified for an intercept alone.
    full, reg, var, _ = model.correct(1.0 + a)
    for v in (full, reg, var):
        np.testing.assert_allclose(v, 0.0, atol=1.0e-9)


def test_rotation_invariance_and_group_support():
    rng, _h, _b, a, z = sample()
    n = len(a)
    turn = np.linalg.qr(rng.normal(size=(z.shape[1], z.shape[1])))[0]
    y = z[:n, 0] + a * z[:n, 1] + rng.normal(size=n)
    one = rb.TailRegression.fit(z, a)
    two = rb.TailRegression.fit(z @ turn, a)
    for u, v in zip(one.correct(y)[:3], two.correct(y)[:3], strict=True):
        np.testing.assert_allclose(u, v, atol=1.0e-10)
    with pytest.raises(ValueError, match="centered"):
        rb.TailRegression.fit(z + 1, a)
    with pytest.raises(ValueError, match="insufficient"):
        rb.TailRegression.fit(z, (np.arange(n) > 10).astype(float))
    with pytest.raises(ValueError, match="residual"):
        one.correct(np.r_[y, 1.0])


@pytest.mark.parametrize("order", [1, 2])
def test_unknown_linear_combination_can_interact_with_one_or_two_visible_traits(order):
    rng, h, _b, a, z = sample(n=3800)
    n = len(a)
    truth = np.prod(np.sign(h[:, :order]), axis=1) * (z[:, 1] - z[:, 0])
    s = truth[:n] + rng.normal(size=n)
    out, stats = rb.interacting(h, z, s, np.ones_like(s), chunk=4)
    assert stats["pair_mass" if order == 1 else "triple_mass"] > 0.99
    assert np.mean((truth[n:] - out) ** 2) / np.var(truth[n:]) < 0.15
    turn = np.linalg.qr(rng.normal(size=(z.shape[1], z.shape[1])))[0]
    alt, _ = rb.interacting(-h[:, ::-1].copy(), z @ turn, s, np.ones_like(s), chunk=128)
    np.testing.assert_allclose(out, alt, atol=1.0e-9)
    alone, _ = rb.interacting(h[: n + 1], z[: n + 1], s, np.ones_like(s))
    assert out[0] == pytest.approx(alone[0])
    assert np.max(np.abs(rb.interacting(h, z, np.ones(n), np.ones(n))[0])) == 0.0


def test_reference_preservation_rmst_units_and_rows(monkeypatch):
    _rng, h, _b, a, z = sample()
    n = len(a)
    signal = 0.4 + 0.1 * z[:n, 1]

    def stub(study, y):
        return SimpleNamespace(out_of_fold=np.full((n, 2), 0.4), r=a - 0.5)

    monkeypatch.setattr(rb, "crossfit", stub)
    monkeypatch.setattr(rb.adaptive, "_signal", lambda s: (signal, [True, True], []))
    study = Study(
        h[:n], a, 365 * signal.clip(0.02, 0.9), h[n:], "rmst", np.ones(n), 365.0
    )
    tail = rb.TailRegression.fit(z, a)
    ref = np.full((len(z) - n, 2), 146.0)
    out, _d = rb.compare(study, tail, ref)
    assert tuple(out) == rb.VARIANTS
    np.testing.assert_allclose(out["core"], ref)
    assert all((v >= 0.0).all() and (v <= 365).all() for v in out.values())
    assert 28 < np.std(out["arms"][:, 0]) < 48
    with pytest.raises(ValueError, match="misaligned"):
        rb.compare(study, rb.TailRegression.fit(z, 1 - a), ref)
