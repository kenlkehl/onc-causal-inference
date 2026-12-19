import numpy as np
import pytest

from oci.learned_axes import limited
from scripts.estimator_lab import history_exposure as audit


def test_nested_random_allocation_and_mask():
    n = 560
    rng = np.random.default_rng(873250)
    g = np.arange(n) % 5
    ref = np.arange(n) < 110
    a = rng.integers(0, 2, (n, 32))
    y = rng.normal(size=(n, 32))
    sets = list(audit.designs(g, ref, 32, blocks=2, width=16))
    assert not np.intersect1d(sets[0][0], sets[1][0]).size
    for cols, order in sets:
        last = np.zeros((n, len(cols)), bool)
        for b in (1, 4, 16):
            treatment, response = audit.mask(a, y, cols, order, b)
            observed = np.isfinite(treatment)
            np.testing.assert_array_equal(observed, np.isfinite(response))
            assert np.all(observed.sum(1) == b) and not np.any(last & ~observed)
            for side in (ref, ~ref):
                assert np.all(observed[side].sum(0) >= 2)
            a2 = np.full_like(a, 19)
            y2 = np.full_like(y, -99)
            row, c = np.nonzero(observed)
            a2[row, cols[c]] = a[row, cols[c]]
            y2[row, cols[c]] = y[row, cols[c]]
            masked = audit.mask(a2, y2, cols, order, b)
            np.testing.assert_array_equal(masked[0], treatment)
            np.testing.assert_array_equal(masked[1], response)
            last = observed
    with pytest.raises(ValueError):
        list(audit.designs(g, ref, 2, width=19))


def test_exposure_is_total_observations_and_common_width():
    rng = np.random.default_rng(1985)
    n = 800
    x = rng.normal(size=(n, 11))
    g = np.arange(n) % 4
    ref = np.arange(n) < 180
    a = rng.integers(0, 2, (n, 18))
    y = x @ rng.normal(size=(11, 18)) + rng.normal(size=(n, 18))
    subset, alloc = next(audit.designs(g, ref, 18, width=18, blocks=1))
    assigned, outcomes = audit.mask(a, y, subset, alloc, 1)
    first = limited.History.prepare(x[~ref], g[~ref])
    second = limited.History.prepare(x[~ref][:, ::-1], g[~ref])
    maps, info = audit.learn(
        {"a": first, "b": second}, assigned, outcomes, ref, count=4
    )
    for k, m in maps.items():
        assert info["fits"][k]["responses"] == (~ref).sum()
        assert m.transform(x).shape == (n, 4)
