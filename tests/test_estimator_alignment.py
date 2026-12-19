import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab.align_means import align, location


def test_bounded_arm_targets_achieved_and_ranks_preserved():
    x = np.random.default_rng(501).uniform(0.0, 1.0, (400, 2))
    for t in ([0.0, 1.0], [0.15, 0.86], [0.65, 0.35], [-0.2, 0.35]):
        offset = location(x, t, 1.0)
        result = np.clip(x + offset, 0.0, 1.0)
        np.testing.assert_allclose(result.mean(0), np.clip(t, 0.0, 1.0), atol=1.0e-11)
        for j in range(2):
            assert np.all(np.diff(result[np.argsort(x[:, j]), j]) >= 0)
    with pytest.raises(ValueError):
        location(x, [0.0, np.nan], 1.0)


def test_alignment_uses_context_only_and_preserves_units():
    rng = np.random.default_rng(5)
    n = 100
    x = rng.uniform(0.0, 1.0, (n, 2))
    s = Study(x, np.arange(n) % 2, np.zeros(n), x, "rmst", np.ones(n), 180.0)
    target = np.array([100.0, 140.0])
    full = x * s.unit
    aligned = align(s, full, full, target)
    np.testing.assert_allclose(aligned.mean(0), target)
    q = full.copy()
    q[1:] = 0.0
    np.testing.assert_allclose(align(s, full, q, target)[0], aligned[0])
    half = align(s, full, full, target, strength=0.5)
    np.testing.assert_allclose(half.mean(0), 0.5 * (target + full.mean(0)))
    np.testing.assert_allclose(location(x, target), target - x.mean(0))
