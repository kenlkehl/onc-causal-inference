import numpy as np
import pytest
from scipy.linalg import eigh

from oci.representation_lab import channel
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale


def test_generic_series_respects_patient_identity_date_ties_and_unknown_codes():
    scale = Scale(("r", "b"), (0.0, 5.0), (1.0, 2.0), 10.0)
    events = [
        {"r": [(-5, 3), (-5, 2), (-12, 1)], "b": [(0, 6)]},
        {"c": [(-100, 100)]},
        None,
    ]
    x = channel.basis(Records.from_series(events), scale)
    assert np.isfinite(x).all() and x.shape == (3, 2, 18)
    np.testing.assert_allclose(x[1:], 0.0)
    assert x[0, 0, 10] == pytest.approx(np.arcsinh([2.0, 3.0]).mean())
    assert x[0, 1, 10] == pytest.approx(np.arcsinh(0.5))
    assert x[0, 0, 12] > 0
    other = {"b": [(0, 6)], "r": list(reversed(events[0]["r"]))}
    y = channel.basis(Records.from_series([None, other]), scale)
    np.testing.assert_allclose(x[0], y[1], atol=1.0e-7)
    np.testing.assert_allclose(
        channel.basis(Records.from_series([None, None]), scale), 0.0
    )


def test_moments_equal_explicit_distinct_patient_product():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(8, 5))
    y = rng.normal(size=(8, 4))
    stats = channel.Moments.observe(x, y)
    expected = np.mean(
        [
            np.outer(x[i], x[j]) * (y[i] @ y[j])
            for i in range(8)
            for j in range(8)
            if i != j
        ],
        axis=0,
    )
    np.testing.assert_allclose(stats.agreement, expected, atol=1.0e-12)
    # No agreement at all if there is a signal in just one person, even if huge.
    y[1:] = 0.0
    np.testing.assert_allclose(
        channel.Moments.observe(x, y).agreement, 0.0, atol=1.0e-13
    )


def test_rank_one_updates_match_full_recalculation():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(122, 25))
    y = rng.normal(size=(122, 8))
    basis = x[:, :5]
    stats = channel.Moments.observe(x, y)
    for penalty in (0.0, 0.01):
        post = stats.remove(5, penalty)
        values = x[:, 5:]
        remainder = values - basis @ np.linalg.solve(
            basis.T @ basis + penalty * len(x) * np.eye(5), basis.T @ values
        )
        for j in (0, 3, 12):
            direct = channel.Moments.observe(remainder, y)
            np.testing.assert_allclose(post.gram, direct.gram, atol=1.0e-12)
            np.testing.assert_allclose(post.agreement, direct.agreement, atol=1.0e-12)
            ix = j + np.arange(5)
            w = rng.normal(size=5)
            g = remainder[:, ix] @ w
            remainder -= np.outer(g, (g @ remainder) / (g @ g))
            before = post
            post = post.remove_one(ix, w)
            np.testing.assert_allclose(before.gram, direct.gram, atol=1.0e-12)
            np.testing.assert_allclose(before.agreement, direct.agreement, atol=1.0e-12)
        np.testing.assert_allclose(
            post.agreement,
            channel.Moments.observe(remainder, y).agreement,
            atol=1.0e-12,
        )


def test_greedy_search_matches_generalized_eigenproblem():
    rng = np.random.default_rng(581)
    x = rng.normal(size=(2000, 4, 3))
    useful = x[:, 2, 1] - 1.2 * x[:, 2, 0]
    other = 0.4 * x[:, 0, 2]
    y = rng.normal(size=(len(x), 3)) + np.stack([useful, other, -useful], axis=1)
    m = channel.Moments.observe(x.reshape(len(x), -1), y)
    chosen = channel.choose(m, 3, 2)
    assert chosen.group.tolist() == [2, 0]
    z = chosen.transform(x)
    assert abs(np.corrcoef(z[:, 0], useful)[0, 1]) > 0.995
    assert abs(np.corrcoef(z[:, 1], other)[0, 1]) > 0.99
    g = slice(6, 9)
    vals = eigh(
        m.agreement[g, g], m.gram[g, g] * 1.08 + np.eye(3) * 0.045, eigvals_only=True
    )
    assert chosen.score[0] == pytest.approx(vals[-1], abs=1.0e-11)
    np.testing.assert_allclose(np.mean(z**2, axis=0), 1.0, atol=1.0e-11)


def test_failure_on_empty_or_inconsistent_input():
    with pytest.raises(ValueError):
        channel.Moments.observe(np.ones((4, 2)), np.ones((5, 2)))
    with pytest.raises(ValueError):
        channel.choose(channel.Moments(np.eye(4), -np.eye(4)), 2, 2)


def test_accelerated_gram_agrees_with_explicit_products():
    from scripts.estimator_lab.channel_fit import gram

    rng = np.random.default_rng(784)
    x = rng.normal(size=(90, 17))
    y = rng.normal(size=(90, 35))
    actual = gram(x, y, "cpu")
    exact = channel.Moments.observe(x, y)
    np.testing.assert_allclose(actual.gram, exact.gram, atol=1.0e-6)
    np.testing.assert_allclose(actual.agreement, exact.agreement, atol=1.0e-6)


def test_factual_outcome_transform_is_fixed_by_reference():
    from scripts.estimator_lab.channel_fit import label

    rng = np.random.default_rng(124)
    y = rng.normal(size=(32, 7))
    a = rng.integers(2, size=(32, 7)).astype(np.uint8)
    result = label(y, a, np.arange(15), np.arange(15, 31))
    assert result.shape == (16, 14)
    m, t = np.split(result, 2, axis=1)
    np.testing.assert_allclose(t, m * (2 * a[15:31].astype(float) - 1))
    y[-1] += 10
    np.testing.assert_array_equal(label(y, a, np.arange(15), np.arange(15, 31)), result)
