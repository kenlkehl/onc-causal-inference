import numpy as np
import pytest
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.representation_lab import oriented_trial as trial


def cohort():
    rng = np.random.default_rng(998)
    x = rng.normal(size=(3400, 5))
    a = rng.integers(2, size=3200)
    prob = expit(0.7 * x[:, 0] - 0.45 * x[:, 1])
    y = rng.random(len(a)) < prob[: len(a)]
    return Study(x[:3200], a, y, x[3200:], "binary"), prob[3200:]


def test_trend_recovery_and_no_residual_means():
    s, t = cohort()
    r = trial.trend(s)
    assert np.mean((r.level + r.mean.mean() - t) ** 2) < 0.004
    for k in (0, 1):
        assert abs(r.residual[s.a == k].mean()) < 1e-12
    with pytest.raises(ValueError):
        trial.trend(Study(s.x, s.a, s.y, s.query, "continuous"))


def test_query_isolation_and_reversal():
    s, _ = cohort()
    x = trial.estimate(s, [(1, 2)], grids=(4,))
    flip = Study(s.x, 1.0 - s.a, s.y, s.query[:3], "binary")
    y = trial.estimate(flip, [(1, 2)], grids=(4,))
    for k in ("common", "q4"):
        assert np.all((x[k] >= 0.0) & (x[k] <= 1.0))
        np.testing.assert_allclose(x[k][:3, ::-1], y[k], atol=1e-5)


def test_arm_shift_excluded():
    rng = np.random.default_rng(858)
    x = rng.normal(size=(210, 5))
    a = rng.integers(2, size=200)
    s = Study(x[:200], a, a, x[200:], "binary")
    out = trial.estimate(s, (), grids=(1,))
    np.testing.assert_allclose(out["q1"], np.tile([[0.0, 1.0]], (10, 1)))
