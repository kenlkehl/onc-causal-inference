"""Factual path, separate fits, calibration targets and bounded predictions."""

import numpy as np
import pytest

from oci.estimator_lab.posterior import Observations
from scripts.estimator_lab.hint_power import samples
from scripts.estimator_lab.hints import histories
from scripts.estimator_lab.weak_search import fit


def test_weak_fits_separate_even_for_unrelated_treatment_rates():
    rng = np.random.default_rng(627)
    n = 512
    x = rng.choice([-1.0, 1.0], (n + 32, 7))
    p = Observations.from_means(x[:n])
    a = (rng.random((n, 4)) < np.array([0.85, 0.5, 0.08, 0.7])).astype(float)
    y = (rng.random((n, 4)) < np.array([0.85, 0.1, 0.01, 0.85])).astype(float)
    y[:, 1] = 0.5 + 0.5 * (2 * a[:, 1] - 1) * x[:n, :3].prod(1)
    y[:, 3] = a[:, 3]
    q = x[n:]
    combined = fit(p, q, a, y)
    for j in range(4):
        single = fit(p, q[:1], a[:, j : j + 1], y[:, j : j + 1])
        for m, u in combined.items():
            assert u.shape == (len(q), 4, 2)
            assert np.all((u >= 0) & (u <= 1))
            np.testing.assert_allclose(u[0, j], single[m][0, 0], atol=2.0e-12)
    d = np.diff(combined["constant"], axis=-1).squeeze(-1)
    assert np.max(np.std(d, axis=0)) < 1.0e-12
    expected = np.prod(q[:, :3], axis=1)
    for name in ("hard", "soft"):
        assert np.mean((np.diff(combined[name][:, 1], axis=1).ravel() - expected) ** 2) < 0.05
    with pytest.raises(ValueError, match="query"):
        fit(p, q[:, :-1], a, y)
    with pytest.raises(ValueError, match="arm"):
        fit(p, q, np.zeros_like(a), y)


def test_query_truth_never_enters_context_observations():
    data = histories(100, 256, 0.37, themes=9, clues=7, q=32)
    _, a, y, t, z = samples(data, 256, 70, 2)
    assert a.shape == y.shape == (256, 34)
    assert all(np.all((v >= 0) & (v <= 1)) for v in t)
    assert np.std(z[0]) < 1.0e-12
    data.mean[256:] = 0
    data.truth[256:] *= -1
    _, a2, y2, t2, z2 = samples(data, 256, 70, 2)
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(y, y2)
    assert np.std(np.diff(t2[-1], axis=1)) < 1.0e-12
    assert not np.allclose(z[1], z2[1])
    assert not np.allclose(t[-1], t2[-1])


def test_degenerate_no_clue():
    x = np.zeros((16, 1))
    a = np.zeros((16, 1))
    a[:8] = 1
    y = 1 - a
    for pred in fit(Observations.from_means(x), x[:3], a, y).values():
        np.testing.assert_allclose(pred[:, :, 0], 1.0)
        np.testing.assert_allclose(pred[:, :, 1], 0.0)
