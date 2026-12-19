"""The prediction dictionary uses empirical products, including their correlations."""

import numpy as np
import pytest
import torch

from oci.representation_lab import predictive_dictionary as lab
from scripts.estimator_lab.predictive_dictionary import location


def draw(seed=47, n=361):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=gen, dtype=torch.float64)
    site = np.arange(n) % 4
    y = torch.cat((x[:, :4], x[:, :4] * x[:, 4:]), dim=1)
    d = lab.normalized(torch.randn(8, 6, generator=gen, dtype=x.dtype))
    return x, y, site, d


@pytest.mark.parametrize("pairs", [True, False])
def test_full_derivative_including_scales_means_and_self_products(pairs):
    x, y, site, d = draw()
    intercepts = lab.supports(site, y)
    cache = lab.design(x, d, intercepts, pairs=pairs)
    np.testing.assert_allclose(cache.data.square().mean(0).numpy(), 1.0)
    torch.testing.assert_close(x @ d, cache.features)
    choices = cache.data.shape[1]
    coef = torch.randn(choices, y.shape[1], dtype=x.dtype)
    actual = lab.gradient(x, cache, y, coef, block=17)
    weights = d.clone().requires_grad_()
    f = x @ weights
    if pairs:
        j, k = torch.triu_indices(f.shape[1], f.shape[1])
        f = torch.cat((f, f[:, j] * f[:, k]), dim=1)
    f = f - intercepts @ (intercepts.T @ f)
    f = f / f.square().mean(0).sqrt()
    loss = 0.5 * (f @ coef - y).square().mean()
    (true,) = torch.autograd.grad(loss, weights)
    torch.testing.assert_close(actual, true, rtol=1.0e-10, atol=1.0e-10)


def test_step_bound_and_lasso_optimum():
    x, y, site, d = draw()
    f = lab.design(x, d, lab.supports(site, x), pairs=True)
    gram = f.data.T @ f.data / len(y)
    size = lab.safe_step(gram)
    assert 0 < size * torch.linalg.eigvalsh(gram).max().item() <= 1
    b, result = lab.fit_codes(f, y, 0.034, iterations=1100)
    assert result["stationarity"] < 0.00001
    assert 0 < result["nonzero"] < len(b)
    penalty = lab.penalty(6, len(b), b, 0.034)
    val = ((f.data @ b - y).square() - y.square()).mean() * 0.5 + (
        penalty * b.abs()
    ).sum() / y.shape[1]
    assert result["loss"] == pytest.approx(val.item())


def test_holdout_is_monitoring_only():
    x, y, g, d = draw()
    held = x[300:], y[300:], g[300:]
    delta = x[300:], -y[300:], g[300:]

    def run(monitor):
        return lab.train(x[:300], y[:300], g[:300], d, monitor, pairs=True, steps=5)

    one, first = run(held)
    two, second = run(delta)
    torch.testing.assert_close(one, two)
    assert first[-1]["loss"] < first[0]["loss"]
    assert first[-1]["mid"] != second[-1]["mid"]
    assert first[-1]["loss"] == second[-1]["loss"]
    with pytest.raises(ValueError):
        lab.audit(x, y, g, np.arange(100), np.arange(99, 361), d, pairs=True, level=0.1)


def test_holdout_feature_values_do_not_change_train_offsets():
    x, _y, group, _ = draw()
    rows = np.arange(300)
    val = np.arange(300, len(x))
    before = location(x.numpy(), group, rows, val)
    x[val] += 23000
    after = location(x.numpy(), group, rows, val)
    np.testing.assert_array_equal(before[rows], after[rows])
    np.testing.assert_allclose(before[val] + 23000, after[val])


def test_empirical_trial_product_fit_improves_predictive_risk():
    x, y, group, _ = draw(n=2400)
    d = torch.eye(8, dtype=x.dtype)

    def risks(p):
        return lab.audit(
            x,
            y,
            group,
            np.arange(1600),
            np.arange(1600, len(x)),
            d,
            pairs=p,
            level=0.07,
        )

    f, g = risks(True), risks(False)
    assert f["mid"] > g["mid"] + 0.4 and f["contrast"] > g["contrast"] + 0.4


def test_coordinate_updates_converge_with_mixed_easy_and_dense_targets():
    x, y, _group, _ = draw(n=550)
    x = x[:, :6]
    y = torch.column_stack((y, torch.zeros_like(y), x[:, 0]))
    gram = x.T @ x / len(x)
    c = x.T @ y / len(x)
    level = lab.penalty(3, 6, x, 0.02)
    warm = lab.solve(gram, c, level, iterations=1)
    b = lab.polish(gram, c, level, warm, tol=1.0e-10)
    ref = lab.solve(gram, c, level, iterations=500)
    torch.testing.assert_close(ref, b, rtol=1.0e-8, atol=1.0e-8)
    assert (b[:, 8:16] == 0).all()
    with pytest.raises(ValueError):
        lab.polish(gram, c, level, warm, steps=-1)
