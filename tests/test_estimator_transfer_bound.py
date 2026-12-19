"""Exact checks for the imperfect-representation guarantee."""

import numpy as np
import pytest
from scipy.stats import binom

from scripts.estimator_lab.trajectory_search import run_one
from scripts.estimator_lab.transfer_bound import envelope, guarantee, truncated


@pytest.mark.parametrize("n,k", [(17, 12), (32, 24), (53, 54)])
def test_tail_moments(n, k):
    delta = 0.37
    j = np.arange(n + 1)
    z = abs(2 * j - n) / (n * delta)
    r = np.linspace(0.0, 1.0, 101)
    prob = binom.pmf(j[None, :], n, (1 + delta * r[:, None]) / 2)
    mask = (j >= k) | (j <= n - k)
    direct = np.array([prob[:, mask] @ z[mask] ** a for a in range(3)])
    actual = truncated(n, delta, k, r)
    np.testing.assert_allclose(direct, actual, rtol=1.0e-8, atol=1.0e-12)
    assert np.diff(actual).min() > -1.0e-12


def test_false_selection_budget():
    rng = np.random.default_rng(395589)
    for r in (0.45, 0.68, 0.89, 1.0):
        n, m = 320, 572
        v = rng.normal(size=m - 1) ** 7
        z = np.minimum(abs(v) * np.sqrt(1 - r * r) / np.linalg.norm(v), 1 - r)
        a, b, c = truncated(n, 0.3, 198, z)
        assert (a + 2 * z * b + c).sum() <= envelope(n, 0.3, 198, r, m) + 1.0e-8
    result = guarantee(20000, 32, 0.05, 0.85)
    assert result["k"] == 10338 and 0.6075 < result["gain_min"] < 0.608


def test_disjoint_study_interface():
    row = list(run_one(4265, "spread", 5, n=512, d=8, q=32, reps=3))
    assert len(row) == 6 and len({v["view"] for v in row}) == 3
    assert {v["amplitude"] for v in row} == {0.0, 0.05}
