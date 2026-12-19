"""Compare the bounds with exact posterior calculations in small experiments."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.estimator_lab.risk_limits import Model, counts, evidence, interval


def enumerate_risk(model, n):
    """Integrate over all observed datasets and signed functions explicitly."""
    p = model.p
    subsets = [s for j in model.orders for s in combinations(range(p), j)]
    # All odds below are relative to the flat distribution of factors and H.
    cases = np.array(list(product([-1.0, 1.0], repeat=(p + 1) * n))).reshape(-1, n, p + 1)
    h = cases[:, :, -1]
    weights = np.full(len(h), model.null)
    coefficients = np.zeros((len(h), len(subsets)))
    for j, s in enumerate(subsets):
        z = h * cases[:, :, s].prod(axis=2)
        d = model.effective(len(s))
        for value in [*d, *(-d)]:
            likelihood = (1 + value * z).prod(1)
            joint = model.mass(len(s)) * likelihood / (2 * len(d))
            weights += joint
            coefficients[:, j] += value * joint
    assert weights.mean() == pytest.approx(1.0)
    return np.mean(np.sum(coefficients**2, axis=1) / weights) / model.energy


@pytest.mark.parametrize(
    "m,n",
    [
        (Model(3), 3),
        (Model(1, (1,), (0.15, 0.35), (0.02,), 0.45), 6),
        (Model(3, (1, 2, 3), (0.18, 0.52, 0.71), (0.0, 0.15), 0.18), 3),
        (Model(3, (2,), (0.7,), (0.05,), 0.0), 4),
        (Model(2, (2,), (0.58,), (0.15,), 0.0), 4),
    ],
)
def test_risk_encloses_exact_small_experiments(m, n):
    exact = enumerate_risk(m, n)
    low, high, ceiling = interval(n, m)
    assert 0 <= low <= exact + 1e-10
    assert exact - 1e-10 <= high <= ceiling + 1e-10
    if len(m.orders) == 1 and m.count(m.orders[0]) == 1:
        assert high == pytest.approx(low)


def test_uniform_null_and_conditional_likelihood():
    for n in (3, 4, 100, 1001):
        q, lp = counts(n)
        alpha = np.array([0.03, 0.08, 0.19])
        ll, m = evidence(n, q, alpha)
        neg, v = evidence(n, -q, alpha)
        np.testing.assert_allclose(ll, neg)
        np.testing.assert_allclose(v, -m)
        assert np.exp(lp).sum() == pytest.approx(1.0)
        assert np.exp(lp + ll).sum() == pytest.approx(1.0)
        assert np.abs(m).max() <= max(alpha) + 1e-12


def test_larger_interaction_calculation_and_measurement_limit():
    one = interval(20_000, Model(500, (3,), (0.03,), (0.0,), 0.0))
    two = interval(20_000, Model(500, (3,), (0.05,), (0.0,), 0.0))
    lossy = interval(20_000, Model(500, (3,), (0.05,), (0.1,), 0.0))
    assert one[1] < 0.05 and two[0] > 0.85
    assert lossy[-1] == pytest.approx(0.8**6)
    assert lossy[1] < one[1]
    for args in [{"orders": (3, 3)}, {"null": 1.0}, {"effects": (0.0,)}, {"errors": (0.6,)}]:
        with pytest.raises(ValueError):
            Model(3, **args)
