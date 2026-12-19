"""Direct summation under mixtures and mechanisms outside their support."""

from itertools import combinations, product

import numpy as np
import pytest

from scripts.estimator_lab.risk_limits import Model, interval
from scripts.estimator_lab.risk_specific import robust


def risk(m, n, order, delta, error):
    p = m.p
    support = tuple(range(order))
    allsets = [k for j in m.orders for k in combinations(range(p), j)]
    ix = allsets.index(support)
    u = np.array(list(product([-1, 1], repeat=(p + 1) * n))).reshape(-1, n, p + 1)
    factors = u[:, :, :p]
    observed = u[:, :, p]
    baseline = np.full(len(u), m.null, dtype=float)
    beta = np.zeros((len(u), len(allsets)))
    effective = delta * (1.0 - 2 * error) ** order
    for j, s in enumerate(allsets):
        orients = factors[:, :, s].prod(axis=2) * observed
        effects = m.effective(len(s))
        for amp in np.r_[effects, -effects]:
            prob = np.prod(1 + amp * orients, axis=1) * m.mass(len(s)) / (2 * len(effects))
            beta[:, j] += prob * amp
            baseline += prob
        if j == ix:
            truth = np.prod(1 + effective * orients, axis=1)
    estimate = beta / baseline[:, None]
    gain = 2 * effective * estimate[:, ix] - np.sum(estimate**2, axis=1)
    return np.mean(gain * truth) / delta**2


@pytest.mark.parametrize(
    "n,m,k,d,e",
    [
        (4, Model(2, (1, 2)), 1, 0.4, 0.05),
        (4, Model(2, (1, 2), (0.25, 0.57), (0.02,), 0.45), 2, 0.09, 0.12),
        (3, Model(3, (1, 2, 3), (0.19, 0.62), (0.04, 0.2), 0.05), 1, 0.78, 0.21),
        (3, Model(3), 3, 0.11, 0.02),
        (3, Model(3, (3,), (0.13,), (0.0,), 0.0), 3, 0.13, 0.0),
        (3, Model(3, (1, 2, 3), (0.6,), (0.0,), 0.0), 2, 0.35, 0.04),
    ],
)
def test_condition_specific_risk_bounds(n, m, k, d, e):
    lo, hi = robust(n, m, k, d, e)
    exact = risk(m, n, k, d, e)
    assert lo <= exact <= hi
    best = interval(n, Model(m.p, (k,), (d,), (e,), 0.0))[1]
    assert exact <= best
