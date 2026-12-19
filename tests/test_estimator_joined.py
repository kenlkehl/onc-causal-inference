"""Controlled checks on the alignment and theory of the joint measurement fit."""

import numpy as np
import pytest

from scripts.estimator_lab.joined_read import join
from scripts.estimator_lab.series_read import axes


def test_rows_are_aligned_without_exposing_identifier():
    u = np.array([91, 87, 123, 7])
    t = np.arange(8).reshape(4, 2)
    s = np.arange(12).reshape(4, 3)
    perm = [2, 0, 3, 1]
    np.testing.assert_array_equal(join(t, s[perm], u, u[perm]), np.column_stack((t, s)))
    for bad in (np.array([4, 1, 2, 3]), np.array([91, 87, 123, 91])):
        with pytest.raises(ValueError):
            join(t, s, u, bad)
    with pytest.raises(ValueError):
        join(t, s, u[:-1], u[:-1])


def test_randomized_tasks_recover_complementary_measurements_without_trait_labels():
    rng = np.random.default_rng(846128)
    m = 3500
    z = rng.normal(size=(m, 2))
    # Each reader carries a different observation of two underlying quantities.
    t = z + rng.normal(size=z.shape)
    s = z + rng.normal(size=z.shape)
    x = np.column_stack(
        (t @ np.array([[0.8, -0.6], [0.6, 0.8]]), s @ np.array([[0.6, 0.8], [-0.8, 0.6]]))
    )
    a = rng.integers(2, size=(m, 80))
    ids = rng.permutation(80) % 2
    slope = rng.choice([-1, 1], len(ids))
    # Factual responses for independent auxiliary experiments, one per patient per task.
    y = (2 * a - 1) * slope * z[:, ids] + 0.7 * rng.normal(size=a.shape)
    ref = np.zeros(2700, bool)
    ref[:200] = True
    p, _ = axes(x[:2700], a[:2700], y[:2700], np.zeros(2700), ref, count=2, penalty=0.25)
    q = p.transform(x[2700:])
    agreement = np.corrcoef(q.T, z[2700:].T)[:2, 2:] ** 2
    # Bayes R² under measurements of variance 1 is 2/3 for either quantity.
    assert min(agreement.max(0)) > 0.60
    pred = np.prod(q, axis=1)
    target = np.prod(z[2700:], axis=1)
    assert np.corrcoef(pred, target)[0, 1] ** 2 > 0.34


def test_conditional_means_of_third_order_terms_allow_correlated_errors():
    rng = np.random.default_rng(81312)
    v = np.array([[0.4, -0.1, 0.17], [-0.1, 0.28, 0.03], [0.17, 0.03, 0.39]])
    mean = np.array([0.4, -0.25, 0.3])
    errors = rng.multivariate_normal(np.zeros(3), v, size=200000)
    expected = np.prod(mean) + mean @ [v[1, 2], v[0, 2], v[0, 1]]
    assert (errors + mean).prod(1).mean() == pytest.approx(expected, abs=0.003)
    assert abs(np.prod(mean) - expected) > 0.05


def test_precision_gain_and_redundant_modality():
    # Joint posterior-mean variance with equal error SDs and correlation rho.
    # Compare against the same Gaussian conditional moment calculated by inversion.
    r = 0.7
    for rho in [-0.5, 0, 0.8, 0.99]:
        c = (1.0 - r) / r * np.array([[1.0, rho], [rho, 1.0]])
        q = 2.0 * r / (1.0 - r) / (1.0 + rho)
        joint = np.ones(2) @ np.linalg.solve(c + np.ones((2, 2)), np.ones(2))
        assert joint == pytest.approx(q / (q + 1.0))
        assert joint > r
