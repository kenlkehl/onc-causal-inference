import numpy as np
import pytest

from scripts.estimator_lab.decision_views import response
from scripts.estimator_lab.decision_worlds import check
from scripts.estimator_lab.two_views import matrix_response


def test_ambiguous_decision_mechanism_is_observationally_identical():
    result = check()
    assert result["left"]["ate"] == pytest.approx(0.23)
    assert result["right"]["ate"] == pytest.approx(0.0)


def test_one_sided_matrix_integral_when_both_assignment_and_censoring_use_first_stream():
    # Conditional on the latent state the first measurement can influence
    # which arm a patient enters and how much follow-up is available.
    f = np.array([[0.62, 0.14], [0.30, 0.23], [0.08, 0.63]])
    g = np.array([[0.75, 0.23], [0.25, 0.77]])
    p = np.array([0.6, 0.4])
    at_risk = f * p * np.array([[0.8, 0.4], [0.6, 0.5], [0.21, 0.85]])
    base = (f * p) @ g.T
    alive = p.copy()
    target = np.zeros_like(base)
    grid = []
    for h in (np.array([0.05, 0.58]), np.array([0.34, 0.15]), np.array([0.24, 0.27])):
        grid.append((at_risk @ g.T, (at_risk * h) @ g.T, 1.0))
        alive *= 1.0 - h
        at_risk = at_risk * (1.0 - h) * np.array([[0.6, 0.8], [0.95, 0.72], [0.25, 0.9]])
        target += (f * alive) @ g.T
    answer = response(base, grid, decision="left", amount=0.0)
    np.testing.assert_allclose(answer, target, atol=1.0e-13, rtol=1.0e-12)
    reverse = [(r.T, d.T, t) for r, d, t in grid]
    np.testing.assert_allclose(
        response(base.T, reverse, decision="right", amount=0.0), answer.T, atol=1.0e-13
    )
    assert np.max(np.abs(response(base, grid, decision="right", amount=0.0) - target)) > 0.01
    np.testing.assert_allclose(
        response(base, grid, decision="neither"), matrix_response(base, grid), atol=1.0e-13
    )
