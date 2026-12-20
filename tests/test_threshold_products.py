from itertools import combinations, product
from math import comb

import numpy as np
import pytest
import torch
from scipy.special import softmax

from oci.representation_lab import threshold_products as t
from oci.representation_lab import trial_products as old


def explicit(x, q, y, p):
    """Enumerate every model on a small example, including coefficient scales."""
    _, d, h = x.shape
    v = max(0.01, y.var())
    prediction = [np.full(len(q), y.mean())]
    logit = [np.log(0.5)]
    order = [0]
    for k in range(1, min(3, d) + 1):
        for features in combinations(range(d), k):
            for cuts in product(range(h), repeat=k):
                prior = np.prod(p[list(cuts)]) / (2 * min(3, d) * comb(d, k))
                raw = x[:, features, cuts].prod(1)
                new = q[:, features, cuts].prod(1) - raw.mean()
                z = raw - raw.mean()
                s = z @ (y - y.mean())
                for scale in old.WIDTHS:
                    # Scalar conditional normal and marginal density ratio.
                    precision = 1 / scale**2 + (z @ z) / v
                    b = s / v / precision
                    ratio = 0.5 * (b**2 * precision - np.log(precision * scale**2))
                    logit.append(np.log(prior / len(old.WIDTHS)) + ratio)
                    prediction.append(y.mean() + new * b)
                    order.append(k)
    mass = softmax(np.array(logit))
    return mass @ np.array(prediction), np.bincount(order, weights=mass, minlength=4)


@pytest.mark.parametrize("p,batch", [(1, 1), (2, 17), (3, 1), (5, 512), (6, 11)])
def test_complete_distribution(p, batch):
    rng = np.random.default_rng(60832)
    x = rng.uniform(-1, 1, (104, p, 3))
    q = rng.uniform(-1, 1, (25, p, 3))
    y = x[:, 0, 2] + rng.normal(size=len(x))
    prior = np.array([0.2, 0.5, 0.3])
    d = t.Terms(x, prior=prior, batch=batch, pack=27)
    pred = d.posterior(y)
    assert d.log_prior.exp().sum().item() == pytest.approx(0.5)
    assert np.isfinite(d.log_prior.numpy()).sum() == sum(
        comb(p, k) * 3**k for k in (1, 2, 3)
    )
    got = d.predict(pred, q)
    ref, prob = explicit(x, q, y, prior)
    np.testing.assert_allclose(got, ref, atol=3e-12)
    np.testing.assert_allclose(pred.probabilities.numpy(), prob, atol=3e-12)


def test_constant_center_and_signal_sign():
    rng = np.random.default_rng(81281)
    x = rng.choice([1.0, -0.5, 0.0], size=(50, 5, 3))
    x[:, 0] = 1
    d = t.Terms(x, batch=6)
    y = rng.normal(size=len(x))
    first = d.predict(d.posterior(y), x)
    second = d.predict(d.posterior(3 - y), x)
    np.testing.assert_allclose(second, 3 - first, atol=1.0e-12)
    assert first.mean() == pytest.approx(y.mean())
    z = d.predict(d.posterior(np.ones(len(x))), x)
    np.testing.assert_allclose(z, 1)
    with pytest.raises(ValueError):
        d.posterior(y[:-1])
    with pytest.raises(ValueError):
        d.predict(d.posterior(y), x[:, 1:])


@pytest.mark.parametrize("size", [1, 6, 16])
def test_match_existing_median_estimator(size):
    rng = np.random.default_rng(18381)
    x, q = rng.uniform(-1, 1, (2, 218, size))
    y = rng.normal(size=len(x))
    y += x[:, :3].prod(axis=1)
    model = old.Dictionary(x)
    bank = t.Terms(x[..., None], prior=(1.0,), batch=13, pack=97)
    ref = model.regress(y)
    one = bank.posterior(y)
    np.testing.assert_allclose(
        bank.predict(one, q[..., None]), model.predict(ref, q), atol=1e-10
    )
    np.testing.assert_allclose(one.probabilities.numpy(), ref.mass.numpy(), atol=1e-10)


def test_quantile_uncertainty_and_single_precision():
    rng = np.random.default_rng(64299)
    z = rng.choice([0.17, -0.33, 0.74], size=(1024, 11, 3))
    r = z[:, 3, 0] * z[:, 7, 1] * z[:, 10, 2] + rng.normal(size=len(z)) * 0.3
    ref, _ = explicit(z, z, r, np.array([0.25, 0.5, 0.25]))
    bank = t.Terms(z, dtype=torch.float32, batch=24)
    fit = bank.posterior(r)
    assert fit.probabilities[3].item() > 0.999
    np.testing.assert_allclose(bank.predict(fit, z), ref, atol=2e-5)
    with pytest.raises(ValueError):
        t.Terms(z * 10.0)
    with pytest.raises(ValueError):
        t.Terms(z, prior=(0.1, 0.2, 0.3))
