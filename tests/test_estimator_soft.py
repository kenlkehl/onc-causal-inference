"""Check smooth searches against explicit terms and an exact null law."""

from itertools import product

import numpy as np

from scripts.estimator_lab import soft_search as smooth


def test_all_centered_products_including_singletons_and_pairs():
    rng = np.random.default_rng(876)
    x = rng.uniform(-1.0, 1.0, size=(300, 7))
    h = rng.choice([-1.0, 1.0], size=(len(x), 5))
    terms = smooth.rules(7)
    assert terms.shape == (7 + 21 + 35, 3)
    z = np.column_stack([x, np.ones(len(x))])[:, terms].prod(axis=2)
    coef = rng.normal(size=(len(terms), h.shape[1]))
    dot, energy, center = smooth.moments(x, h, terms)
    np.testing.assert_allclose(center, z.mean(0), atol=1.0e-6)
    z -= z.mean(0)
    np.testing.assert_allclose(dot, z.T @ h, atol=2.0e-5)
    np.testing.assert_allclose(energy, (z * z).sum(0), atol=6.0e-5)
    np.testing.assert_allclose(smooth.project(x, terms, center, coef), z @ coef, atol=1.0e-5)


def test_small_finite_e_values_under_constant_effect():
    # Sign outcomes with mean .20, independent across patients.
    n = 8
    h = np.array(list(product((-1.0, 1.0), repeat=n))).T
    x = np.random.default_rng(17).normal(size=(n, 4))
    weight = np.prod(0.5 + 0.1 * h, axis=0)
    estimates, score = smooth.fit(x, h, x[:2])
    assert 0.95 < weight @ np.exp(score) <= 1.0 + 1.0e-6
    alone, alone_score = smooth.fit(x, h[:, 17], x[:1])
    np.testing.assert_allclose(estimates[:1, 17], alone[:, 0], atol=5.0e-7)
    np.testing.assert_allclose(score[17], alone_score[0], atol=5.0e-7)


def test_predicts_nonzero_average_and_interaction_with_no_given_location():
    rng = np.random.default_rng(92)
    x = rng.normal(size=(5000, 8))
    tau = 0.12 + 0.21 * np.sign(x[:, [2, 4, 6]].prod(1))
    h = np.where(rng.random(len(x)) < 0.5 + 0.5 * tau, 1.0, -1.0)
    pred, score = smooth.fit(x, h, x[:120])
    assert np.mean((pred[:, 0] - tau[:120]) ** 2) < 0.02
    assert score[0] > np.log(100.0)
