import numpy as np
import pytest

from scripts.estimator_lab import crossover_trial as cases
from scripts.estimator_lab.path_study import Paths


def population():
    g = np.random.default_rng(6685)
    return g.normal(size=(672, 70)), Paths(g.uniform(-1.7, 1.7, (672, 24, 4)), 512)


def test_design_and_paired_means():
    x, path = population()
    design = cases.design()
    assert len(design) == len(set(design)) == 31
    for name, rep, law in design:
        results = list(cases.generate(name, rep, law, 0, x, path))
        assert len(results) == 6
        for ot, _, case in results:
            assert case.target.shape == (160, 2)
            assert case.description["law"] == law
            if ot != "continuous":
                assert case.target.min() > 0 and case.target.max() < case.unit
            if law == "zero":
                np.testing.assert_array_equal(*case.target.T)
            if law in ("constant", "common"):
                assert np.std(np.diff(case.target)) < 1.0e-10


@pytest.mark.parametrize("law", cases.MIXED)
def test_baseline_and_times_only_take_context_moments(law):
    x, path = population()
    n = path.n
    a = cases.mixed(x, path, 2, law)
    x[n:] += 300
    path.z[n:] *= -2
    b = cases.mixed(x, path, 2, law)
    np.testing.assert_allclose(a.policy, b.policy)
    np.testing.assert_allclose(a.policy.mean(), a.rate, atol=1.0e-8)
    for u, v in [(a.risk, b.risk), (a.signal, b.signal), (a.common, b.common)]:
        np.testing.assert_allclose(u[:n], v[:n])
    if law not in ("zero", "link"):
        assert np.std(a.signal[:n]) > 0.9
    assert a.risk[:n].std() > 0.9
    assert 0.035 <= np.min(a.policy) < np.max(a.policy) <= 0.965
