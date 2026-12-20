from itertools import product

import numpy as np
import pytest

from scripts.estimator_lab.rank_bounds import high, limits, lower, positions, weights


def test_fractions_and_rank_identity():
    s = np.array([3.0, 3.0, 5.0, 3.0, 5.0, 5.0, 6.0, 3.0, 1.0, 1.0, 1.0])
    w = weights(s, 0.25)
    hi = high(positions(s), 0.2)
    assert np.sum(hi) == pytest.approx(0.2 * len(s))
    np.testing.assert_allclose(hi[s == 5], 0.4)
    assert hi[6] == 1.0
    np.testing.assert_allclose(w["rank"], np.sign(s[:, None] - s[None, :]).mean(1))
    assert max(abs(v.mean()) for v in w.values()) < 1.0e-10
    for v in weights(np.ones(10), 1.0).values():
        np.testing.assert_allclose(v, 0.0, atol=1.0e-14)


def test_betting_threshold_and_scale():
    rng = np.random.default_rng(455)
    n = 700
    x = rng.uniform(-2, 1, n)
    delta = 0.001
    v = lower(x, 2.0, delta)
    lam = np.geomspace(0.4 / np.sqrt(n), 0.9, 13) / 2.0
    factors = np.log1p(lam[:, None] * x).sum(1) - n * lam * v
    assert np.exp(factors).mean() == pytest.approx(1 / delta, rel=1.0e-6)
    assert lower(x * 15, 30.0, delta) == pytest.approx(15 * v)
    assert lower(np.ones(10), 0.0, delta) == 0.0
    assert limits(x, x, np.full(n, -2.0), np.ones(n), delta)[0] <= x.mean()
    with pytest.raises(ValueError):
        lower(x, 0.0, delta)


def test_enumerated_independent_ranges():
    p = np.array([0.075, 0.93, 0.32, 0.11, 0.62, 0.65])
    low = np.array([-2.0, -0.4, -1.0, 0.2, -0.65, -0.5])
    high = np.array([1.2, 0.4, 0.0, 2.0, 1.0, 2.0])
    true = (low + p * (high - low)).mean()
    cover = 0.0
    for t in product([0, 1], repeat=len(p)):
        x = np.where(t, high, low)
        weight = np.prod(np.where(t, p, 1.0 - p))
        lo, hi = limits(x, x, low, high, 0.05)
        cover += weight * (lo <= true <= hi)
    assert cover >= 0.95


def test_widening_completed_outcome_intervals_cannot_narrow_bounds():
    g = np.random.default_rng(41)
    z = g.normal(size=700).clip(-2, 2)
    l, h = limits(z, z, -2 + np.zeros_like(z), 2 + np.zeros_like(z), 0.01)
    u, v = limits(
        np.minimum(z, -0.1),
        np.maximum(z, 0.1),
        -2 + np.zeros_like(z),
        2 + np.zeros_like(z),
        0.01,
    )
    assert u <= l <= h <= v
