from itertools import permutations

import numpy as np
import pytest

from oci.representation_lab import distribution_history as history
from oci.representation_lab import irregular_basis, random_curves
from oci.trajectory_learning.observations import Records


def test_unbiased_cross_day_before_psd_projection():
    # Average over distinct pairs within person minus cross-person product.
    rng = np.random.default_rng(9301)
    x = rng.normal(size=(14, 1, 3)) + 0.25 * rng.normal(size=(14, 5, 3))
    fit = history.Components.fit(x.reshape(-1, 3), np.full(len(x), 5))
    same = np.mean(
        [x[:, i].T @ x[:, j] / len(x) for i, j in permutations(range(5), 2)], axis=0
    )
    mu = x.mean(1)
    cross = np.mean(
        [np.outer(mu[i], mu[j]) for i, j in permutations(range(len(x)), 2)], axis=0
    )
    assert np.linalg.eigvalsh(same - cross).min() > 0
    np.testing.assert_allclose(fit.between, same - cross, atol=1.0e-13)
    np.testing.assert_allclose(fit.mean, x.mean((0, 1)))
    np.testing.assert_allclose(
        fit.within, np.mean([np.cov(row.T) for row in x], axis=0)
    )


def test_adjustment_depends_on_number_of_visits():
    fit = history.Components(
        np.array([5.0]), np.array([[4.0]]), np.array([[2.0]]), 0.03
    )
    values = np.full((3, 1), 6.0)
    m = np.array([20, 1, 4])
    np.testing.assert_allclose(
        fit.reduce_noise(values, m)[:, 0], 2.0 / (2.03 + 4.0 / m)
    )
    with pytest.raises(ValueError):
        fit.reduce_noise(values, np.array([1, 0, 1]))


def test_risk_in_the_working_model():
    rng = np.random.default_rng(806)
    true = rng.normal(size=(2800, 2))
    train = true[:1800, None, :] + 2 * rng.normal(size=(1800, 6, 2))
    fit = history.Components.fit(train.reshape(-1, 2), np.full(1800, 6))
    observed = true[1800:] + 2 * rng.normal(size=(1000, 2))
    guess = fit.mean + fit.reduce_noise(observed, np.ones(1000, dtype=int))
    assert ((guess - true[1800:]) ** 2).mean() < 0.28 * (
        (observed - true[1800:]) ** 2
    ).mean()


def test_independent_queries_units_ties_and_consistent_features():
    rng = np.random.default_rng(73091)
    x = rng.normal(size=(56, 8))
    rows = [
        {
            "a": [(-19 + i, float(y)) for i, y in enumerate(row)],
            "b": [(-25 + 2 * i, round(float(y), 1)) for i, y in enumerate(row[:5])],
        }
        for row in x
    ]
    rows[7]["a"].append((-19, 3.0))
    rows.extend([{}, {"b": [(-4, 9.0)]}, {"z": [(-3, 28.0), (-2, 29.0)]}])
    obs = Records.from_series(rows)
    n = 42
    curves, names = random_curves.features(obs, n)
    modes = irregular_basis.Basis.fit(obs, n).transform(obs)
    answers = history.features(obs, n, names)
    assert not np.allclose(answers[0][:n, :3], answers[1][:n, :3])
    indexes = [*range(n), -2, 49, -3, 50]
    solo = history.features(Records.from_series([rows[i] for i in indexes]), n, names)
    changed = Records(
        obs.n,
        obs.keys,
        obs.row,
        obs.channel,
        2 * obs.day - 2,
        3.2 * obs.value.astype(float) + 5,
    )
    perm = rng.permutation(len(obs.row))
    unordered = Records(
        obs.n,
        obs.keys,
        obs.row[perm],
        obs.channel[perm],
        obs.day[perm],
        obs.value[perm],
    )
    for j, view in enumerate(answers):
        np.testing.assert_array_equal(np.isnan(view), np.isnan(curves))
        np.testing.assert_allclose(view[:, 3::4], modes[:, 3::4], atol=1.0e-12)
        np.testing.assert_allclose(view[indexes], solo[j], atol=1.0e-12)
        np.testing.assert_allclose(
            view, history.features(changed, n, names)[j], atol=1.0e-10
        )
        np.testing.assert_allclose(
            view, history.features(unordered, n, names)[j], atol=1.0e-12
        )
        assert np.isnan(view[-3]).all() and np.isfinite(view[-2]).sum() == 3


def test_confidence_and_variable_repeats():
    data = [{"a": [(-6, i), (-3, i + 3), (-2, i + 4)]} for i in range(7)]
    obs = Records.from_series(data)
    expected = history.features(obs, 4, ["a"])
    data[3]["a"].append((-6, 10.0))
    extra = Records.from_series(data)
    p = np.ones(len(extra.row))
    p[extra.value == 10.0] = 0.1
    np.testing.assert_allclose(
        history.features(extra, 4, ["a"], p), expected, atol=1.0e-12
    )
    for names in [[], ["no"], ["a", "a"]]:
        with pytest.raises(ValueError):
            history.features(extra, 4, names)


def test_reject_repeat_and_incomplete_values():
    for t in (
        np.array([-2, 0, -2, 3]),
        np.array([-2, -2, -2, 0]),
        np.array([-2, np.nan, -2, 0]),
    ):
        with pytest.raises(ValueError):
            history.channel(np.array([0, 0, 1, 1]), t, np.arange(4.0), 2)
    with pytest.raises(ValueError):
        history.Components.fit(np.ones((4, 3)), np.ones(4, dtype=int))
    np.testing.assert_allclose(
        history.percentile(np.arange(6), np.array([1, 2, 2, 4])),
        [0.0, 0.125, 0.5, 0.75, 0.875, 1.0],
    )
