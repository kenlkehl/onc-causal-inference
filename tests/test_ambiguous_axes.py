from itertools import product

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import ambiguity as m
from oci.representation_lab import guided
from scripts.estimator_lab import variance_trial


def test_profile_matching_learns_only_isolated_directions():
    rng = np.random.default_rng(1882)
    groups = np.repeat(np.arange(8), 256)
    x = rng.normal(size=(len(groups), 7))
    scale = rng.normal(size=(8, 4))
    ids = [0, 1, 0, 2, 2, 2, 3]
    x = (
        x
        / np.array([x[groups == g].std(0) for g in groups])
        * np.exp(0.5 * scale[groups][:, ids])
    )
    assert m.planes(x, groups) == ((0, 2),)
    with pytest.raises(ValueError):
        m.planes(x, np.zeros(len(groups)))


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_integral_equals_explicit_rotation_enumeration(degree):
    rng = np.random.default_rng(415)
    d, q, n = 5, 3, 384
    pairs = [(0, 4), (2, 3)]
    grid = m.Grid.fit(d, pairs, q)
    z = rng.normal(size=(n + 8, d))
    signs = grid.signs(z, n)
    score = 0.1 * np.prod(signs[:n, [2, 3, 6]], axis=1) + rng.normal(size=n)
    weight = rng.uniform(0.2, 1.0, n)
    fit = m.angular(grid, signs, score, weight, degree, block=3, fp64=True)
    refs = []
    for a, b in product(range(q), repeat=2):
        x = signs[:, [a, q, q + 1 + b, 2 * q + 1 + b, 3 * q + 1 + a]]
        refs.append(
            guided.integrate(
                x, score, weight, np.full(d, 1.0 / d), degree, block=4, fp64=True
            )["uniform"]
        )
    exact = guided.mix(refs, [1.0 / q**2] * q**2)
    assert fit.evidence == pytest.approx(exact.evidence, abs=1e-10)
    np.testing.assert_allclose(fit.delta, exact.delta, atol=1e-10)
    assert fit.peak == pytest.approx(exact.peak)


def test_equivalence_at_one_orientation_and_query_isolation():
    rng = np.random.default_rng(667)
    x = rng.normal(size=(400, 6))
    a = rng.integers(2, size=len(x))
    y = (x[:, 0] * x[:, 1] > (0.2 - a)).astype(float)
    r = rng.normal(size=(9, 6))
    s = Study(x, a, y, r, "binary")
    result = m.estimate(s, ((1, 4),))
    reference = variance_trial.predict(s)
    np.testing.assert_allclose(result[1], reference, atol=2e-5)
    other = m.estimate(Study(x, a, y, r[:1], "binary"), ((1, 4),))
    for k, z in result.items():
        np.testing.assert_allclose(other[k], z[:1], atol=1e-6)
        assert z.max() <= 1 and z.min() >= 0


def test_disjoint_and_zero_score():
    with pytest.raises(ValueError):
        m.Grid.fit(5, [(0, 2), (2, 3)], 4)
    grid = m.Grid.fit(3, [(0, 1)], 2)
    fit = m.angular(grid, np.ones((22, 5)), np.zeros(20), np.ones(20), 3)
    assert not fit.delta.any()
    assert fit.evidence == 0
