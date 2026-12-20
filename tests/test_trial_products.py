from itertools import combinations
from math import comb

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from oci.representation_lab import trial_products as terms


def explicit(x):
    return np.column_stack(
        [
            np.prod(x[:, idx], axis=1)
            for k in (1, 2, 3)
            for idx in combinations(range(x.shape[1]), k)
        ]
    )


@pytest.mark.parametrize("p,chunk", [(1, 12), (2, 2), (3, 1), (8, 5), (13, 63)])
def test_moments_and_predictions_match_explicit_design(p, chunk):
    rng = np.random.default_rng(918)
    x = rng.normal(size=(64, p))
    x[:, 0] = 1.0
    query = rng.uniform(-1, 1, (15, p))
    op = terms.Dictionary(x, chunk=chunk)
    M = explicit(x)
    np.testing.assert_allclose(op.mean.numpy(), M.mean(0), atol=1.0e-12)
    np.testing.assert_allclose(op.energy.numpy(), 64 * M.var(0), atol=1.0e-10)
    y = rng.normal(size=64)
    np.testing.assert_allclose(
        op.project(torch.tensor(y)).numpy(), M.T @ y, atol=1.0e-11
    )
    b = rng.normal(size=M.shape[1])
    np.testing.assert_allclose(
        op.evaluate(query, torch.tensor(b)).numpy(), explicit(query) @ b, atol=1.0e-11
    )
    fit = op.regress(y)
    assert fit.mass.sum().item() == pytest.approx(1.0)
    np.testing.assert_allclose(op.predict(fit, x).mean(), y.mean(), atol=1.0e-10)


def test_mixture_agrees_with_explicit_gaussian_marginalization():
    rng = np.random.default_rng(91931)
    n, p = 512, 5
    x = rng.uniform(-1, 1, size=(n, p))
    q = rng.normal(size=(10, p))
    y = 1.2 + 0.27 * x[:, 0] * x[:, 1] * x[:, 3] + rng.normal(size=n) * 0.21
    variance = 0.25**2
    op = terms.Dictionary(x)
    fit = op.regress(y, variance=variance)
    logw = []
    pred = []
    for features in (1, 2, 3):
        for idx in combinations(range(p), features):
            column = np.prod(x[:, idx], axis=1)
            mean = column.mean()
            h0 = column - mean
            for width in terms.WIDTHS:
                var = 1.0 / (1.0 / width**2 + h0 @ h0 / variance)
                coef = var * (h0 @ (y - y.mean())) / variance
                logw.append(
                    0.5 * np.log(var / width**2)
                    + 0.5 * coef**2 / var
                    - np.log(2.0 * 3.0 * comb(p, features) * len(terms.WIDTHS))
                )
                pred.append(coef * (np.prod(q[:, idx], axis=1) - mean))
    prob = np.exp(logw - logsumexp([np.log(0.5), *logw]))
    forecast = y.mean() + prob @ np.stack(pred)
    np.testing.assert_allclose(op.predict(fit, q), forecast, atol=1.0e-11)


def test_order_three_is_recoverable_without_a_single_feature_effect():
    rng = np.random.default_rng(134)
    x = rng.choice([-1.0, 1.0], size=(4500, 14))
    q = rng.choice([-1.0, 1.0], size=(450, 14))

    def curve(v):
        return 0.13 * v[:, 0] * v[:, 4] * v[:, 7]

    y = 0.02 + curve(x) + rng.normal(size=len(x)) * 0.45
    baseline = terms.Dictionary(x)
    solution = baseline.regress(y)
    assert solution.mass[3] > 0.999
    p = baseline.predict(solution, q)
    assert np.corrcoef(p, curve(q))[0, 1] > 0.999
    perm = rng.permutation(x.shape[1])
    other = terms.Dictionary(x[:, perm], chunk=12)
    np.testing.assert_allclose(
        other.predict(other.regress(y), q[:12, perm]), p[:12], atol=1.0e-10
    )


def test_cross_fitted_score_and_arm_geometry():
    rng = np.random.default_rng(8855)
    x = rng.normal(size=(512, 15))
    y = rng.integers(0, 2, size=len(x))
    q = rng.normal(size=(25, 15))
    pool = terms.Pool(x)
    held, forecast = pool.predict(y, q)
    alt = y.copy()
    alt[5] = 1 - y[5]
    check, _ = pool.predict(alt, q)
    assert held[5] == check[5]
    np.testing.assert_allclose(pool.predict(y, q[:7])[1], forecast[:7], atol=1.0e-10)
    a = np.tile([1.0, 0.0], 12)
    treated = np.tile([1.0, 1.0, 0.0], 4)
    control = np.tile([1.0, 0.0, 0.0], 4)
    u = np.column_stack([treated, control]).ravel()
    for score in terms.scores(a, u, np.repeat(rng.uniform(size=12), 2)):
        np.testing.assert_allclose(
            score.reshape(-1, 2).mean(1), treated - control, atol=1.0e-12
        )
    t = np.linspace(-1.6, 1.6, len(q))
    arms = terms.arms(forecast, t)
    assert np.min(arms) >= 0 and np.max(arms) <= 1
    np.testing.assert_allclose(
        arms[:, 1] - arms[:, 0], np.clip(t, -1.0, 1.0), atol=1.0e-11
    )


def test_invalid_products_rejected():
    with pytest.raises(ValueError):
        terms.Dictionary([[np.nan]])
    with pytest.raises(ValueError):
        terms.Dictionary(np.eye(5), dtype=torch.float16)
    with pytest.raises(ValueError):
        terms.scores([1], [0, 1], [0.5])
    op = terms.Dictionary(np.zeros((50, 4)))
    with pytest.raises(ValueError):
        op.regress(np.zeros(45))
    y = np.full(50, 0.6)
    pred = op.regress(y)
    np.testing.assert_allclose(op.predict(pred, np.ones((8, 4))), 0.6)
    assert pred.mass[0].item() == pytest.approx(0.5)
