import itertools

import numpy as np
import pytest

from scripts.estimator_lab.score_information import explained, gram_matrix


def test_score_equals_explicit_disjoint_pairs():
    rng = np.random.default_rng(186)
    for n in (6, 8):
        z = rng.normal(size=(n, 4))
        z[:, 2] *= 2.0
        y = z[:, 0] + rng.normal(size=n)
        k = z @ z.T
        result = explained(k, y)
        a, b, c, d, e, f = np.array(list(itertools.permutations(range(n), 6))).T
        v = (z[a] - z[b]) * (y[a] - y[b])[:, None] / 2.0
        w = (z[c] - z[d]) * (y[c] - y[d])[:, None] / 2.0
        extra = z[e] - z[f]
        energy = np.mean((v * w).sum(1))
        variance = np.mean((v * extra).sum(1) * (w * extra).sum(1)) * 0.5
        assert result["covariance"] == pytest.approx(energy, abs=1.0e-11)
        assert result["fitted"] == pytest.approx(variance, abs=1.0e-11)
        assert result["improvement"] == pytest.approx(2 * energy - variance, abs=1.0e-11)
        shifted = z + np.array([3.0, -17.0, 5.0, 0.4])
        assert explained(shifted @ shifted.T, 33 - y) == pytest.approx(result, rel=1.0e-9)


def test_alignment_separates_hidden_information_from_an_unknown_subset():
    rng = np.random.default_rng(170)
    x = rng.normal(size=(2000, 25))
    q = rng.normal(size=(500, 25))
    y = q[:, 3]
    k = gram_matrix(x, q)
    full = explained(k, y)
    missing = explained(gram_matrix(x[:, 4:], q[:, 4:]), y)
    assert 0.80 < full["fraction"] < 1.15
    assert abs(missing["fraction"]) < 0.05
    assert np.isnan(explained(k, np.ones(len(q)))["fraction"])


def test_context_covariance_and_complete_cases_only():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(200, 8))
    q = rng.normal(size=(20, 8))
    x[::2, 0] = np.nan
    k = gram_matrix(x, q)
    np.testing.assert_allclose(k[:15, :15], gram_matrix(x, q[:15]), atol=1e-8)
    with pytest.raises(ValueError):
        explained(k[:3, :3], np.zeros(3))
    with pytest.raises(ValueError):
        gram_matrix(x, q, 0.0)
