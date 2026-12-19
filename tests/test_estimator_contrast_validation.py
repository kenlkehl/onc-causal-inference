import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import contrast_validation as cv


def trial(n=3000, alternative=True):
    g = np.random.default_rng(611)
    fold = np.arange(n) % 3
    r = g.normal(size=n)
    d = g.normal(size=(n, 2))
    u = r * (3.0 * fold + d[:, int(alternative)]) + g.normal(size=n)
    return u, r, d, fold


def test_fold_specific_intercepts():
    u, r, d, f = trial(150)
    v, x = cv.orthogonal(u, r, d, f)
    a, b = cv.orthogonal(u - 12 * r * f, r, d - f[:, None], f)
    np.testing.assert_allclose(v, a, atol=1.0e-10)
    np.testing.assert_allclose(x, b, atol=1.0e-10)
    for j in range(3):
        rows = f == j
        assert v[rows] @ r[rows] == pytest.approx(0.0)
        np.testing.assert_allclose(r[rows] @ x[rows], 0.0, atol=1.0e-10)
    with pytest.raises(ValueError):
        cv.orthogonal(u, r * 0, d, f)


@pytest.mark.parametrize("alt", [True, False])
def test_choose_better_factual_contrast(alt):
    u, r, d, f = trial(alternative=alt)
    v, x = cv.orthogonal(u, r, d, f)
    weights = np.array([1.0 - alt, float(alt)])
    np.testing.assert_allclose(cv.blend(v, x), weights, atol=0.01)
    w = cv.slope(v, x, d)
    np.testing.assert_allclose(w, weights, atol=0.1)
    np.testing.assert_allclose(cv.slope(v * 32, x * 32, 32 * d), w, atol=1.0e-9)


def test_prediction_independent_of_other_queries():
    n = 60
    u, r, d, fold = trial(n)
    rng = np.random.default_rng(337)
    cond = rng.normal(size=(n + 10, 2))
    full = Study(d, np.tile([0.0, 1.0], n // 2), (u > 2).astype(int), cond[n:], "binary")
    base = rng.uniform(0.1, 0.9, size=cond.shape)
    t = cv.Trial(base, cond, d, r, u, fold)
    before = list(cv.predict(full, t))
    np.testing.assert_array_equal(before[0][1], base[n:])
    cond[-5:] *= 3
    for (name, a, w), (name2, b, v) in zip(before, cv.predict(full, t), strict=True):
        assert name == name2
        np.testing.assert_allclose(a[:5], b[:5])
        np.testing.assert_allclose(v, w)
        assert np.all((a >= 0) & (a <= 1))
