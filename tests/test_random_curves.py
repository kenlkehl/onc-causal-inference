import numpy as np
import pytest

from oci.representation_lab import random_curves as rc
from oci.trajectory_learning.observations import Records


def population(n=180):
    rng = np.random.default_rng(733)
    row = np.repeat(np.arange(n), 10)
    day = np.tile(np.arange(-10, 0), n).astype(float)
    h = rng.normal(size=(n, 3))
    t = 1 + (day + 0.5) / 5.0
    polynomial = np.column_stack([np.ones(len(day)), t, (3 * t**2 - 1) * 0.5])
    val = (polynomial * h[row]).sum(1) + rng.normal(scale=0.06, size=len(day))
    return Records(n + 1, ("q", "r"), row, np.zeros_like(row), day, val), h


def test_estimate_coefficients_and_invariance():
    obs, b = population()
    x, keys = rc.features(obs, 120)
    assert keys == ("q",)
    assert np.isnan(x[-1]).all()
    for j in range(3):
        assert np.corrcoef(x[120:-1, j], b[120:, j])[0, 1] > 0.99
    y, k = rc.features(
        Records(
            obs.n,
            obs.keys,
            obs.row[::-1],
            obs.channel[::-1],
            obs.day[::-1] * 3.14,
            obs.value[::-1] * 7 + 2,
        ),
        120,
    )
    np.testing.assert_allclose(x, y, atol=1.0e-11)
    assert k == keys


def test_no_query_fitted_directions_or_scale():
    obs, _ = population()
    x, k = rc.features(obs, 80)
    i = obs.row >= 100
    obs.channel[i] = 1
    obs.value[i] *= 1.0e4
    obs.day[i] -= 400
    z, k2 = rc.features(obs, 80)
    assert k == k2
    np.testing.assert_allclose(x[:100], z[:100], atol=1e-13)
    assert np.isnan(z[100:]).all()


def test_dates_and_confidence():
    obs = Records.from_series(
        [{"A": [(-20, 4), (-20, 5), (-20, 7), (-2, 2)]}, {"A": [(-20, 9)]}, None]
    )
    out = rc.by_day(obs, [0.9, 0.8, 0.9, 0.8, 0.9])
    np.testing.assert_array_equal(out.row, [0, 0, 1])
    np.testing.assert_allclose(out.value, [5.5, 2, 9])
    with pytest.raises(ValueError):
        rc.by_day(obs, [0.9, 1.1, 0.8, 0.8, 0.9])
    with pytest.raises(ValueError):
        rc.features(obs, 2)
    with pytest.raises(ValueError):
        rc.features(Records.from_series([None, None]), 2)


def test_moments_and_posterior():
    rng = np.random.default_rng(120)
    design = rng.normal(size=(6, 3))
    y = rng.normal(size=6)
    gram, rhs, total = rc.moments(np.zeros(6, int), design, y, 2)
    np.testing.assert_allclose(gram[0], design.T @ design)
    np.testing.assert_allclose(rhs[0], design.T @ y)
    np.testing.assert_allclose(total, [y @ y, 0])
    h = rng.normal(size=3)
    a = rng.normal(size=(3, 3))
    sigma = a.T @ a + np.eye(3)
    mu, cov, err = rc.posterior(gram, rhs, total, h, sigma, 0.2)
    kernel = design @ sigma @ design.T + 0.2 * np.eye(6)
    update = sigma @ design.T @ np.linalg.inv(kernel)
    np.testing.assert_allclose(mu[0], h + update @ (y - design @ h))
    np.testing.assert_allclose(cov[0], sigma - update @ design @ sigma)
    np.testing.assert_allclose(
        err[0],
        np.linalg.norm(y - design @ mu[0]) ** 2 + np.trace(design @ cov[0] @ design.T),
    )
    np.testing.assert_allclose(mu[1], h)
    np.testing.assert_allclose(cov[1], sigma)
    assert err[1] == 0
