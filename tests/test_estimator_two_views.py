"""Algebraic and observational-boundary checks for the two-report pilot."""

import numpy as np
import pytest

from scripts.estimator_lab import two_views as views


def laws(seed=2):
    rng = np.random.default_rng(seed)
    left = views.normalize(rng.random((6, 3)))
    right = views.normalize(rng.random((4, 3)))
    prevalence = np.array([0.15, 0.55, 0.30])
    assignment = np.array([0.4, 0.13, 0.78])

    def mix(x):
        return (left * (prevalence * x)) @ right.T

    return mix, assignment


def test_counterfactual_matrix_in_rectangular_unknown_measurement_problem():
    mix, e = laws()
    mean = np.array([0.19, 0.66, 0.27])
    observed = mix(mean * e)
    target = mix(mean)
    result = views.matrix_response(mix(1.0), [(mix(e), observed, None)], amount=0.0)
    np.testing.assert_allclose(result, target, rtol=1.0e-12)
    # The direct adjustment has nonvanishing bias at population moments.
    assert np.max(np.abs(result / mix(1.0) - observed / mix(e))) > 0.01
    np.testing.assert_allclose(result.sum(), 0.15 * 0.19 + 0.55 * 0.66 + 0.30 * 0.27, rtol=1.0e-12)


def test_product_integral_conditional_censoring_with_different_time_profiles():
    mix, e = laws(54)
    # 4 observation times with a mass at the beginning and differential
    # censoring. An event tied with censoring is counted first.
    hazards = np.array(
        [[0.18, 0.05, 0.61], [0.3, 0.28, 0.05], [0.06, 0.56, 0.28], [0.02, 0.10, 0.44]]
    )
    drop = np.array([[0.31, 0.08, 0.12], [0.17, 0.21, 0.18], [0.22, 0.04, 0.4], [0.0, 0.0, 0.0]])
    times = [0.2, 0.25, 0.48, 1.0]
    survival = np.ones(3)
    censor = np.ones(3)
    target = np.zeros(3)
    pieces = []
    for failure, lost, dt in zip(hazards, drop, times, strict=True):
        risk = e * survival * censor
        pieces.append((mix(risk), mix(risk * failure), dt))
        survival *= 1.0 - failure
        censor *= 1.0 - lost
        target += dt * survival
    np.testing.assert_allclose(
        views.matrix_response(mix(1.0), pieces, amount=0.0), mix(target), atol=1.0e-13, rtol=1.0e-12
    )


def test_features_only_learn_from_context():
    rng = np.random.default_rng(2264)
    a = rng.normal(size=(1200, 6))
    a[:, 0] = rng.choice([-1, 1], size=len(a))
    b = rng.normal(size=a.shape)
    b[:, 4] = a[:, 0] * rng.choice([-1.0, 1.0], size=len(a), p=[0.12, 0.88])
    first = views.clusters(a, b, a[:8], b[:8])
    second = views.clusters(a, b, a[:1], b[:1])
    assert first[2:] == second[2:] == (2, 1)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1][:1], second[1])
    assert np.abs(np.corrcoef(first[0][:, 0], a[:, 0])[0, 1]) > 0.95
    assert np.abs(np.corrcoef(first[0][:, 1], b[:, 4])[0, 1]) > 0.95


def test_report_permutation_and_assignment_reversal():
    rng = np.random.default_rng(892)
    n = 3200
    z = rng.integers(2, size=n)
    pair = np.column_stack([z ^ (rng.random(n) < 0.12), z ^ (rng.random(n) < 0.09)])
    a = (rng.random(n) < 0.21 + 0.55 * z).astype(int)
    y = (rng.random(n) < 0.25 + 0.19 * z + 0.1 * a).astype(float)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    z1, _ = views.predict(pair, 2, x, a, y, outcome="binary")
    z2, _ = views.predict(1 - pair, 2, 1 - x, 1 - a, y, outcome="binary")
    for key, v in z1.items():
        np.testing.assert_allclose(v, z2[key][:, ::-1], atol=1.0e-9)
        assert ((v >= 0) & (v <= 1)).all()


def test_degenerate_state_and_support_boundary():
    p = np.zeros((160, 2), int)
    a = np.arange(160) % 2
    pred, _ = views.predict(p, 1, p[:2], a, a, outcome="binary")
    for v in pred.values():
        np.testing.assert_allclose(v, [[0.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="ends before"):
        views.predict(
            p, 1, p[:2], a, np.ones(len(a)), outcome="rmst", event=np.zeros(len(a)), horizon=2.0
        )
    with pytest.raises(ValueError, match="no arm"):
        views.transport(np.eye(2), np.zeros((2, 2)), np.zeros((2, 2)))
