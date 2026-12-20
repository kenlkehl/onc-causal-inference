import numpy as np
import pytest
from scipy.special import expit

from oci.estimator_lab.study import Study
from oci.representation_lab import repeatable_selection as repeat


def scenario(n=3000, p=40, q=88):
    g = np.random.default_rng(71)
    common = g.normal(size=n + q)
    x = g.normal(size=(n + q, p))
    # Recoverable high-variance factor even after standardizing columns.
    x[:, :8] = common[:, None] + 0.16 * x[:, :8]
    a = (g.random(n) < expit(3.0 * common[:n] * x[:n, 9])).astype(float)
    y = common[:n] * x[:n, 9] + 0.35 * a + g.normal(size=n)
    x[g.random(n + q) < 0.1, 16] = np.nan
    x[:, -1] = x[:, 13]
    x[:, -2] = np.nan
    return Study(x[:n], a, y, x[n:], "continuous")


def test_held_assignment_only_enters_confirmation():
    s = scenario()
    context = repeat.Consistency.fit(s.x, s.query, width=4)
    for half in context.halves:
        a = s.a.copy()
        score = half.score(a)
        assert len(score) == len(half.hold) and np.linalg.norm(score) > 0.0
        np.testing.assert_allclose(half.main.T @ score, 0.0, atol=1.0e-8)
        a[half.hold] = 1 - a[half.hold]
        np.testing.assert_allclose(score, half.score(a))
        assert half.test(s.a, 19) < 0.01
        assert half.test(a, 19) > 0.99


def test_confirmation_independent_of_query_and_response():
    s = scenario()
    base = repeat.Consistency.fit(s.x, s.query, width=4)
    result = base.search(s.a)
    changed = repeat.Consistency.fit(s.x, 2.0 * s.query + 5, width=4).search(s.a)
    np.testing.assert_allclose(result.projection.r, changed.projection.r, atol=1.0e-8)
    assert (result.first, result.second) == (changed.first, changed.second)
    mu = np.broadcast_to([0.0, 0.35], (len(s.query), 2))
    first, diag = result.alternatives(s, mu)
    assert diag["checked"] == diag["selected"] == 1
    np.testing.assert_array_equal(first["shift"], first["repeat"])
    np.testing.assert_array_equal(first["shift"], first["intersect"])
    np.testing.assert_array_equal(first["prognosis"], first["repeat_prognosis"])
    assert np.std(first["repeat_prognosis"] - first["repeat"]) > 0.0
    second, info = result.alternatives(
        Study(s.x, s.a, 1.0 - s.y, s.query, s.outcome), mu
    )
    assert diag["test"] == info["test"] and diag["criterion"] == info["criterion"]
    assert diag["regular"] == pytest.approx(-info["regular"])
    for field in [first, second]:
        assert tuple(field) == repeat.METHODS
    with pytest.raises(ValueError, match="different patients"):
        changed.alternatives(s, mu)


def test_zero_information_and_ties():
    a = np.r_[np.zeros(10), np.ones(10)]
    assert repeat.assignment_test(np.ones(len(a)), a, seed=1) == 1.0
    assert repeat.assignment_test(a, a, seed=1, repetitions=39) == 1.0 / 40.0
    assert repeat.assignment_test(-a, a, seed=1, repetitions=39) == 1.0
    with pytest.raises(ValueError, match="invalid test"):
        repeat.assignment_test(a[:-1], a, seed=1)
    with pytest.raises(ValueError, match="too few"):
        repeat.Space.fit(np.ones((50, 10)), 40, width=2)
