from itertools import product
from math import log

import numpy as np
import pytest

from scripts.estimator_lab import dose_limits as limits


def possible(x):
    return np.array(
        [
            z
            for z in product([-1.0, 1.0], repeat=len(x))
            if sum(z) == 0.0 and np.all((z == x) | np.isnan(x))
        ]
    )


@pytest.mark.parametrize("pair", [True, False])
def test_sign_moments_exact_enumeration(pair):
    g = np.array([1.0, np.nan, -1.0, np.nan, np.nan, 1.0, -1.0, np.nan])
    w = np.array([np.nan, 1.0, np.nan, np.nan, 1.0, np.nan, np.nan, -1.0])
    a = np.arange(len(g)) * 0.04
    b = np.array([1.0, 2.0, 1.0, -3.0, -0.5, -2.0, 1.0, 3.0])
    state = limits.irreducible(a, b, g, w if pair else None)
    factors = possible(w) if pair else [np.ones_like(g)]
    u = np.stack([a + b * left * right for left in possible(g) for right in factors])
    assert state["individual"] == pytest.approx(u.var(0).mean())
    assert state["total"] == pytest.approx(u.var(1).mean())
    assert state["centered"] == pytest.approx((u - u.mean(0)).var(1).mean())
    assert state["reducible"] == pytest.approx(u.mean(0).var())
    assert state["average"] == pytest.approx(u.mean(1).var())


def test_mask_and_reversal():
    valid = np.array([-1.0, 1.0, 1.0, -1.0])
    visible = limits.irreducible(np.zeros(4), np.ones(4), valid)
    assert visible["individual"] == 0 and visible["total"] == 1
    hidden = limits.irreducible(np.zeros(4), np.ones(4), np.full(4, np.nan))
    assert hidden["average"] == pytest.approx(0.0)
    assert hidden["centered"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        limits.conditional_sign(np.array([1.0, 1.0, 1.0, np.nan]))
    a = np.array([0.1, 0.5, 0.8])
    b = np.array([0.13, 0.45, 0.85])
    for sign in ["rd", "rr", "odds"]:
        np.testing.assert_allclose(limits.mirror(a, limits.mirror(a, b, sign), sign), b)


def test_information_limits():
    p = np.array([0.3, 0.5, 0.8])
    np.testing.assert_allclose(limits.sign_information(p, p), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(
        limits.sign_information(np.zeros(3), np.ones(3)), [log(2)] * 3
    )
    for n in [2, 3, 128, 8128]:
        assert limits.success_upper(0.0, n) == 1 / n
        assert limits.success_upper(log(n), n) == 1.0
        for s in [0.55, 0.67, 0.8, 0.9]:
            h = -s * log(s) - (1 - s) * log((1 - s) / (n - 1))
            assert limits.success_upper(log(n) - h, n) == pytest.approx(s)


def test_named_study_is_covered():
    state, info = limits.design(0)
    assert len(info) == 27
    assert 0 <= state["centered"] <= state["total"]
    assert len([r for r in info if r["p"] == 500]) == 9
    assert {r["policy"] for r in info} == {"randomized", "observed", "balanced"}
