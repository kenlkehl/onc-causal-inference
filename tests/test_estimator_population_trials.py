import numpy as np
import pytest
import torch

from scripts.estimator_lab.fit_similarity import local_targets
from scripts.estimator_lab.input_signal import best
from scripts.estimator_lab.population_trials import build


def test_independent_mechanisms_and_partitions():
    rng = np.random.default_rng(219)
    a, b = np.arange(350), np.arange(350, 810)
    table = rng.normal(size=(810, 8))
    original = build(table, [a, b], tasks=16, seed=838)
    table[b] = np.roll(table[b], 1, axis=0)
    alt = build(table, [a, b], tasks=16, seed=838)
    assert set(original) == {"identity", "populations", "treatment", "response"}
    np.testing.assert_array_equal(original["response"][a], alt["response"][a])
    assert not np.array_equal(original["response"][b], alt["response"][b])
    np.testing.assert_array_equal(original["treatment"][a], alt["treatment"][a])
    with pytest.raises(ValueError):
        build(table, [a, a], tasks=2, seed=49)


def test_reference_depends_on_local_study_only():
    rng = np.random.default_rng(412)
    a = rng.integers(0, 2, size=(300, 4))
    y = rng.normal(size=(300, 4))
    y[:50, 1] = 0.0
    ref = np.arange(50)
    people = np.arange(50, 200)
    z = local_targets(a, y, people, ref)
    assert z.shape == (150, 6)
    y[200:] = 1e4
    torch.testing.assert_close(local_targets(a, y, people, ref), z)
    y[199, 0] += 1
    c = local_targets(a, y, people, ref)
    torch.testing.assert_close(c[:-1], z[:-1])
    assert c[-1, 0] != z[-1, 0]
    with pytest.raises(ValueError):
        local_targets(a, y, people, ref + 5)


def test_measurement_test_selects_on_context():
    rng = np.random.default_rng(139)
    x = torch.tensor(rng.normal(size=(1000, 35)), dtype=torch.float)
    y = 1 - 2 * x[:, [4, 2, 15]]
    value, selected = best(x, y, 500)
    assert selected.tolist() == [4, 2, 15]
    torch.testing.assert_close(value, torch.ones_like(value))
    y[500:] = x[500:, [20, 6, 1]]
    damaged, ix = best(x, y, 500)
    torch.testing.assert_close(ix, selected)
    assert damaged.max() < 0.0
