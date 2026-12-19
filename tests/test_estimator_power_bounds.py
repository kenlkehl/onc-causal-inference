"""Small exact enumerations under the all-fair predictive law."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.estimator_lab.ideal_power import bracket, evidence


def exact(n, k, d, s, h):
    # Under the no-effect law, each clue and each R is a fair sign. Use
    # one clue per trait, which gives E[Z|clue] = strength * clue.
    choices = np.array(list(combinations(range(k), d)))
    values = np.array(list(product([-1.0, 1.0], repeat=n * (k + 1)))).reshape((-1, n, k + 1))
    phi = np.prod(s * values[:, :, choices], axis=-1)
    score = values[:, :, -1, None] * h * phi
    plus = np.prod(1.0 + score, axis=1)
    minus = np.prod(1.0 - score, axis=1)
    marginal = np.mean(0.5 * (plus + minus), axis=-1)
    difference = (plus - minus) / (2.0 * len(choices) * marginal[:, None])
    return np.mean(marginal * (difference**2).sum(-1))


@pytest.mark.parametrize(
    "n,k,d,s,h",
    [
        (1, 4, 2, 0.9, 0.35),
        (3, 3, 3, 0.72, 0.99),
        (4, 2, 1, 0.83, 0.45),
        (5, 1, 1, 0.94, 0.67),
        (2, 5, 3, 1.0, 0.94),
    ],
)
def test_exact_predictive_value(n, k, d, s, h):
    gain = exact(n, k, d, s, h)
    b = bracket(n, k, d, 1, s, h)
    assert b["lower"] - 1.0e-12 <= gain <= b["upper"] + 1.0e-12
    assert b["observable"] == pytest.approx(s ** (2 * d))
    if n == 1:
        assert gain == pytest.approx(b["lower"])


def test_reliability_from_independent_clues():
    prob = 0.67
    p = np.array(list(product([0, 1], repeat=5)))
    positive = prob ** p.sum(1) * (1.0 - prob) ** (5 - p.sum(1))
    negative = positive[::-1]
    q = 0.5 * np.sum((positive - negative) ** 2 / (positive + negative))
    x, a = evidence(5, 0.34)
    assert np.sum(x**2 * a) == pytest.approx(q)
    with pytest.raises(ValueError):
        bracket(20000, 12, 3, 10, 0.0, 0.01)
