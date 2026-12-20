from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab.embedding import Reduction
from oci.estimator_lab.study import Study
from oci.representation_lab import uncertain_axes as axes


def test_uncertainty_scales_and_rotations():
    c = axes.Coordinates(np.eye(5), np.zeros(5), np.array([1.0, 9.0, 9.0, 7.0, 1.0]), 1)
    s = c.variances(500)
    assert not s[0].any() and not s.diagonal().any()
    assert s[1, 2] == 0.25 and s[1, 3] > s[1, 4]
    np.testing.assert_allclose(s, replace(c, scales=c.scales * 11).variances(500))
    z = np.random.default_rng(789).normal(size=(71, 5))
    soft = c.softened(z, 500)
    assert np.max(abs(soft)) <= 1 and np.any(abs(soft) < 0.6)
    np.testing.assert_allclose(soft[:, 0], np.sign(z[:, 0]))
    for m in c.rotations(500):
        np.testing.assert_allclose(m[:, 0], [1.0, 0, 0, 0, 0], atol=1e-12)
        q = m / np.sqrt(c.scales[:, None])
        q /= np.linalg.norm(q, axis=0)
        np.testing.assert_allclose(q.T @ q, np.eye(5), atol=1.0e-12)
    with pytest.raises(ValueError):
        list(c.rotations(20, reps=3))


def test_subspaces_preserve_original_covariates_without_queries():
    rng = np.random.default_rng(18255)
    x = rng.normal(size=(2048, 20))
    x[:, :2] = np.sign(x[:, :2]) + 0.05 * rng.normal(size=(2048, 2))
    x[:, :6] *= 4
    x = x @ np.linalg.qr(rng.normal(size=(20, 20)))[0]
    group = Reduction.fit(x, 6)
    h = group.transform(x)
    tail = axes.ResidualSpace.fit(x, group)
    b = tail.apply(x)
    assert 12 < tail.dimension < 15
    np.testing.assert_allclose(h.T @ b / len(h), 0.0, atol=1.0e-10)
    np.testing.assert_allclose(
        h @ group.directions.T + b * tail.scale + group.center, x, atol=1.0e-10
    )
    c = axes.Coordinates.fit(h)
    z = c.apply(h)
    assert 0 < c.fixed < 6
    np.testing.assert_allclose(z.T @ z / len(z), np.eye(6), atol=0.05)
    with pytest.raises(ValueError):
        axes.ResidualSpace.fit(x, Reduction.fit(x, 20))


def test_remainder_invariant_and_detects_weak_direction():
    rng = np.random.default_rng(55210)
    x = rng.normal(size=(3000, 30))
    y = x[:2500, 1] + rng.normal(size=2500)
    w = np.ones_like(y)
    args = (y, w, 29.0)
    est, a, h = axes.remainder(x, *args)
    assert a > 0.7 and h >= 25
    q = np.linalg.qr(rng.normal(size=(30, 30)))[0]
    other, b, j = axes.remainder(x @ q, *args)
    np.testing.assert_allclose(est, other, atol=1.0e-10)
    np.testing.assert_allclose((a, h), (b, j))
    np.testing.assert_allclose(axes.remainder(x[:2600], *args)[0], est[:2600])
    assert np.corrcoef(est[2500:], x[2500:, 1])[0, 1] > 0.95
    assert axes.shrink(1.0, 400) < 0.03
    assert axes.shrink(2.0, 400) > 0.3
    assert not np.any(axes.remainder(x, y * 0, w, 29.0)[0])


def test_product_predictions_are_isolated_and_bounded():
    rng = np.random.default_rng(98525)
    n = 600
    x = rng.normal(size=(n + 14, 4))
    arm = rng.integers(0, 2, n)
    v = np.sign(x[:, :3].prod(1))
    y = ((arm * 2 - 1) * v[:n] > 0).astype(float)
    study = Study(x[:n], arm, y, x[n:], "binary", embedded=4)
    c = axes.Coordinates(np.eye(4), np.zeros(4), np.array([4.0, 3.0, 2.0, 1.0]), 0)
    design = axes.Design(None, c, axes.ResidualSpace(None, None, 1.0, 6.0))
    t = rng.normal(size=(n + 14, 6))

    def estimates(s):
        m = len(s.query)
        ref = np.full((1 + m, 2), 0.5)
        ix = np.linspace(0, n - 1, 100, dtype=int)
        return axes.compare(s, design, x[: n + m], t[: n + m], (ref, ix), reps=2)[0]

    f = estimates(study)
    g = estimates(replace(study, query=x[n : n + 2]))
    assert tuple(f) == axes.MODELS
    for mode, out in f.items():
        assert out.shape == (14, 2) and out.min() >= 0 and out.max() <= 1.0
        np.testing.assert_allclose(out[:2], g[mode], atol=3.0e-5)
    assert np.mean(v[n:] * (f["integrated"][:, 1] - f["integrated"][:, 0])) > 0.80


def test_no_false_information_with_zero_score():
    x = np.random.default_rng(10552).normal(size=(102, 4))
    c = axes.Coordinates(np.eye(4), np.zeros(4), np.ones(4), 0)
    output = axes.candidates(c, x, np.zeros(100), np.ones(100), reps=2)
    for m in output.values():
        assert abs(m.evidence) < 1.0e-8
        assert not np.any(m.delta)
