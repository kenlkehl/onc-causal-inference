"""Tests use algebra and finite enumerations, independently of study results."""

from itertools import combinations, permutations

import numpy as np
import pytest

from scripts.estimator_lab.ordering_metrics import lift, measure, summary


def test_pair_total_and_quota_ties_against_enumeration():
    y = np.array([0.4, -0.1, 0.3, 0.9, 0.3])
    x = np.array([0.5, 0.2, 0.2, 0.2, 0.8])
    pair, fifth, half = lift(x, y)
    brute = (
        sum((y[i] - y[j]) * np.sign(x[i] - x[j]) for i, j in combinations(range(5), 2))
        / 25
    )
    assert pair == pytest.approx(brute)
    lo = np.mean(y[1:4])
    assert fifth == pytest.approx((y[4] - lo) / 10)
    assert half == pytest.approx((y[0] + y[4] - 2 * lo) / 10)

    # Average over every valid ordering of the exact ties.
    def gain(order, q):
        row = y[list(order)]
        t = np.clip(q * len(y) - np.arange(len(y)), 0.0, 1.0)
        return 0.5 * np.mean((row - row[::-1]) * t)

    for q, v in [(0.2, fifth), (0.5, half)]:
        assert np.mean(
            [gain([4, 0, *p], q) for p in permutations((1, 2, 3))]
        ) == pytest.approx(v)
    # Piecewise linear allocation gain integrated with trapezoids.
    fractions = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    area = (
        sum(
            gain([4, 0, *p], q) * 0.2
            for q in fractions
            for p in permutations((1, 2, 3))
        )
        / 6.0
    )
    assert 2 * area == pytest.approx(pair)


def test_ordering_distinct_from_risk_variation():
    y = np.linspace(-1.0, 2.0, 31)
    for slope in (0.05, 0.6, 2.0, 3.0):
        a = summary(measure(slope * y + 1, y, effect=True))
        assert a["pairs"] == pytest.approx(100.0)
        assert a["fifth"] == pytest.approx(100.0)
        assert a["half"] == pytest.approx(100.0)
        assert a["best_shared"] == pytest.approx(100.0)
        assert a["gain"] == pytest.approx(100 * (1 - (slope - 1) ** 2))
        assert a["slope"] == pytest.approx(1 / slope)
    opposite = summary(measure(-y, y))
    assert opposite["best_shared"] == 0.0 and opposite["pairs"] == pytest.approx(-100.0)
    assert opposite["best_separate"] == 0.0
    mean = summary(measure(np.full_like(y, 0.2), y))
    assert mean["pairs"] == 0 and mean["best_separate"] == 0
    ties = summary(measure(y, np.ones_like(y)))
    assert np.isnan(ties["pairs"]) and np.isnan(ties["gain"])


def test_threshold_is_sign_symmetric_uses_half_inside_exact_ties_and_keeps_errors_under_constant_truth():
    y = np.array([0.4, -0.2, 0.4, -0.8])
    x = np.array([0.5, 0.0, -0.5, -0.8])
    s = summary(measure(x, y, effect=True))
    same = summary(measure(-x, -y, effect=True))
    assert s == pytest.approx(same)
    assert s["potential"] == pytest.approx(0.2)
    assert s["value"] == pytest.approx(0.075)
    assert s["regret"] == pytest.approx(0.125)
    flat = summary(measure(x, np.ones(4), effect=True))
    assert flat["potential"] == 0.0 and flat["regret"] == 0.625
    assert np.isnan(flat["achieved"])
    assert flat["value"] == -0.625


def test_constant_multipliers_have_less_scope_than_oracle_per_study():
    rng = np.random.default_rng(737)
    y = rng.normal(size=(9, 96))
    x = y * np.arange(1, 10)[:, None] + rng.normal(size=y.shape)
    items = [measure(p, t) for p, t in zip(x, y, strict=True)]
    pooled = {k: np.mean([d[k] for d in items]) for k in items[0]}
    a = summary(pooled)

    def loss(d):
        pred = x.mean(1, keepdims=True) + d * (x - x.mean(1, keepdims=True))
        return np.mean((pred - y) ** 2) ** 0.5

    assert a["error_shared"] == pytest.approx(loss(a["slope"]))
    slope = np.array([summary(z)["slope"] for z in items])
    assert a["error_separate"] == pytest.approx(loss(slope[:, None]))
    assert a["error_separate"] < a["error_shared"] < a["error"]
    assert a["gain"] < a["best_shared"] < a["best_separate"]
    with pytest.raises(ArithmeticError):
        summary({**pooled, "err": -1.0})
    with pytest.raises(ValueError):
        measure([0.0, 1.0], [0.0, np.nan])
    with pytest.raises(ValueError):
        measure([0.0], [0.0])


def test_non_linear_oracle_cannot_break_ties():
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 0.1, 0.3, 0.1, 1.0])
    oracle = np.array([0.0, 1 / 6, 1 / 6, 1 / 6, 1.0])
    r = summary(measure(x, y))
    assert r["best_monotone"] == pytest.approx(100 * np.var(oracle) / np.var(y))
    assert r["best_separate"] < r["best_monotone"] < 100
    pct = np.array([0.0, 0.5, 1.0, 1.0, 1.0])
    curved = summary(measure(pct, pct**3))
    assert curved["best_monotone"] == pytest.approx(100)
    assert curved["best_separate"] < 100
