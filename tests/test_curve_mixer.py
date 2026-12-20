from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from oci.estimator_lab.study import Study
from oci.representation_lab.curve_mixer import Support, blend, mixture, span


def sample():
    rng = np.random.default_rng(101)
    x = rng.standard_normal((700, 22))
    z = rng.standard_normal((700, 30))
    x[::7, 1] = np.nan
    z[::5, 4] = np.nan
    a = (rng.random(700) < 0.4).astype(float)
    y = rng.standard_normal(700)
    return Study(x, a, y, x[:20], "continuous"), z


def test_scalar_density_ratio():
    z = np.array([0, 0.3, 1.0, -3.0, 1.8])
    odds = np.mean(norm.pdf(z, scale=np.sqrt(17)) / norm.pdf(z))
    assert mixture(z) == pytest.approx(odds / (1 + odds))
    assert mixture(np.array([])) == 0.5
    assert mixture(2 * z) > mixture(z)
    assert mixture(np.repeat(z, 4)) == pytest.approx(mixture(z))
    with pytest.raises(ValueError):
        mixture(np.array([np.nan]))


def test_incremental_support():
    s, z = sample()
    rule = Support.fit(s.x, z)
    assert 0 < rule.weight(s) < 0.8
    for condition in [
        replace(s, a=(z[:, 0] > 0).astype(float)),
        replace(s, y=s.y + z[:, 0]),
        replace(s, y=s.y + z[:, 0] * (2 * s.a - 1)),
    ]:
        assert rule.weight(condition) > 0.99
    # Neither training nor application takes a query summary.
    assert rule.weight(s) == rule.weight(replace(s, query=np.ones((3, s.x.shape[1]))))
    assert Support.fit(s.x, s.x).weight(s) == 0.5
    assert Support.fit(s.x, np.full((s.n, 3), np.nan)).weight(s) == 0.5
    assert Support.fit(s.x, z[:, ::-1]).weight(s) == pytest.approx(rule.weight(s))


def test_working_scale_and_row_order():
    s, z = sample()
    r = Support.fit(s.x, z).weight(s)
    p = np.random.default_rng(22).permutation(s.n)
    q = replace(s, x=s.x[p], a=s.a[p], y=s.y[p])
    assert Support.fit(q.x, z[p]).weight(q) == pytest.approx(r)
    assert Support.fit(s.x, z).weight(replace(s, y=-122 * s.y + 3.8)) == pytest.approx(
        r
    )
    assert Support.fit(s.x, -1.5 * z + 6).weight(s) == pytest.approx(r)
    with pytest.raises(ValueError):
        Support.fit(s.x, z[:-1])


def test_span_and_small_studies():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(40, 20))
    for z in [x, np.tile(x, 3)]:
        b = span(z)
        np.testing.assert_allclose(b.T @ b, np.eye(21), atol=1.0e-9)
        np.testing.assert_allclose(b @ b.T @ x, x, atol=1.0e-9)
    t = Study(x, np.arange(40) % 2, rng.random(40), x[:4], "continuous")
    assert Support.fit(x, x[:, 1:] ** 2).weight(t) == 0.5


def test_shared_weight_preserves_contrasts():
    l = np.array([[0.3, 0.5], [0.1, 0.5]])
    r = np.array([[0.6, 0.2], [0.6, 0.4]])
    result = blend(l, r, 0.2)
    np.testing.assert_allclose(np.diff(result), 0.8 * np.diff(l) + 0.2 * np.diff(r))
    assert np.all((result >= 0) & (result <= 1))
    with pytest.raises(ValueError):
        blend(l, r, 1.2)
