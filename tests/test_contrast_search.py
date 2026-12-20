import itertools
from math import comb

import numpy as np
import pytest
import torch

from oci.representation_lab import contrast_search as model


def explicit(x, q, r, u, h, prior):
    """Enumerate all terms including scales and solve each two-column fit."""
    _, p, c = x.shape
    w = r**2
    signal = r * (u - r * ((r @ u) / w.sum()))
    weights = [0.5]
    order = [0]
    changes = [np.zeros((2, len(q)))]
    noise = max(signal @ signal / w.sum(), 1.0e-6)
    for k in range(1, min(3, p) + 1):
        for selection in itertools.combinations(range(p), k):
            for cuts in itertools.product(range(c), repeat=k):
                baseline = np.prod(prior[list(cuts)]) / (2 * min(p, 3) * comb(p, k))
                v = x[:, selection, cuts].prod(1)
                z = q[:, selection, cuts].prod(1) - v.mean()
                v = v - np.average(v, weights=w)
                g = w @ (v * v)
                assert g > 1.0e-6
                s = signal @ v
                previous = (w * v) @ h / g
                sigma = max(0.5 * noise, ((signal * v) ** 2).sum() / g)
                for width in model.SCALES:
                    precision = g / sigma + 1 / width**2
                    mean = s / (sigma * precision)
                    likelihood = np.exp(0.5 * precision * mean**2) / (
                        width * np.sqrt(precision)
                    )
                    weights.append(baseline * likelihood / len(model.SCALES))
                    changes.append(np.outer([mean - previous, mean], z))
                    order.append(k)
    wgt = np.asarray(weights) / np.sum(weights)
    return (
        np.tensordot(wgt, np.array(changes), axes=1),
        np.bincount(order, weights=wgt, minlength=4),
    )


def sample(p=5, c=3):
    rng = np.random.default_rng(421)
    x = rng.uniform(-1, 1, size=(99, p, c))
    v = rng.uniform(0.1, 0.9, size=len(x))
    r = rng.binomial(1, v) - v
    h = 0.5 + 0.3 * x[:, 0, 0]
    return x[:80], x[80:], r[:80], rng.normal(size=80), h[:80]


@pytest.mark.parametrize(
    "p,c,batch", [(1, 1, 2), (2, 3, 19), (3, 1, 1), (4, 3, 1), (5, 2, 4), (5, 3, 1000)]
)
def test_streaming_matches_every_slope_and_cutoff(p, c, batch):
    args = sample(p, c)
    prior = np.arange(c) + 1.0
    prior /= prior.sum()
    (delta, direct), mass = explicit(*args, prior)
    out = model.search(*args, prior=prior, batch=batch)
    assert out.terms == sum(comb(p, k) * c**k for k in range(1, 4))
    np.testing.assert_allclose(out.increment, delta, atol=1e-12)
    np.testing.assert_allclose(out.product, direct, atol=1e-12)
    np.testing.assert_allclose(out.mass, mass, atol=1e-12)


def test_cut_scores_do_not_use_other_query_patients():
    x = np.array(
        [
            [1, 0, 1, np.nan],
            [1, 5, 1, np.nan],
            [3, 0, 1, np.nan],
            [np.nan, 0, 1, np.nan],
        ]
    )
    q = np.array([[1.5, 2.0, -3.0, 3.0], [4, 5, 10, 20]])
    a, b = model.cut_scores(x, q)
    c, d = model.cut_scores(x, q[:1])
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b[:1], d)
    np.testing.assert_array_equal(a[0, 1], -1)
    np.testing.assert_array_equal(a[1, 1], 1)
    np.testing.assert_array_equal(a[:, :2].shape, (4, 2, 3))
    np.testing.assert_array_equal(
        b[:, :, 1], [[-1.0, -1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(a[:, 2:], 0.0)
    z = np.arange(4.0)[:, None]
    e, f = model.cut_scores(z, [[1.5]])
    np.testing.assert_array_equal(e[:, 0, 1], [-1, -1, 1, 1])
    np.testing.assert_array_equal(f[0, 0], [1, 0, -1])


def test_removing_only_projection_leaves_unrelated_signals():
    x = np.tile(np.array(list(itertools.product((-1.0, 1.0), repeat=4))), (64, 1))[
        :, :, None
    ]
    r = np.tile(np.array([0.5, -0.5]), len(x) // 2)
    y = x[:, :3, 0].prod(1)
    other = x[:, 3, 0]
    initial = 0.2 * y + 0.3 * other + 0.4
    # Signal is certain here. The product prediction should recover y.
    result = model.search(x, x, r, r * y, initial, prior=[1.0], batch=3)
    assert result.mass[3] > 0.9999
    np.testing.assert_allclose(result.product, y, atol=0.006)
    np.testing.assert_allclose(
        initial + result.increment, 0.4 + y + 0.3 * other, atol=0.006
    )
    assert abs(result.increment.mean()) < 1.0e-13


def test_symmetry_centering_and_query_split():
    x, q, r, u, h = sample()
    out = model.search(x, x, r, u, h)
    assert abs(out.increment.mean()) < 1.0e-12
    assert abs(out.product.mean()) < 1.0e-12
    point = model.search(x, q, r, u, h)
    perm = model.search(x[:, ::-1].copy(), q[:3, ::-1].copy(), -r, u, -h, batch=10)
    np.testing.assert_allclose(perm.increment, -point.increment[:3], atol=1.0e-13)
    np.testing.assert_allclose(perm.product, -point.product[:3], atol=1.0e-13)
    np.testing.assert_allclose(perm.mass, point.mass, atol=1.0e-13)
    single = model.search(x, q, r, u, h, dtype=torch.float32)
    np.testing.assert_allclose(single.increment, point.increment, atol=1.0e-5)


def test_zero_signal_and_bounded_forecasts():
    x, q, r, u, h = sample(4, 1)
    out = model.search(np.ones_like(x), q, r, u, h, prior=[1.0])
    np.testing.assert_allclose(out.increment, 0)
    np.testing.assert_allclose(out.mass, [0.5, 1 / 6, 1 / 6, 1 / 6])
    mu = np.array([[0.1, 0.2], [0.4, 0.5], [0.9, 0.9]])
    revised = model.revise(mu, np.array([-2.0, 0.2, 2.0]), bounded=True)
    assert revised.min() >= 0.0 and revised.max() <= 1.0
    np.testing.assert_allclose(revised.mean(1), mu.mean(1))


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_observed_study_end_to_end(endpoint):
    from oci.estimator_lab import network
    from oci.estimator_lab.study import Study

    rng = np.random.default_rng(9191)
    x = rng.normal(size=(312, 7))
    a = rng.integers(2, size=300)
    y = x[:300, 1] + 0.7 * a * x[:300, 0] + rng.normal(size=300)
    event, horizon = None, None
    if endpoint == "binary":
        y = (y > 0.0).astype(float)
    if endpoint == "rmst":
        horizon = 15.0
        failure = 10 * np.exp(y)
        censor = rng.uniform(5.0, 26.0, size=300)
        y = np.minimum(failure, censor)
        event = (failure <= censor).astype(float)
    study = Study(x[:300], a, y, x[300:], endpoint, event, horizon)
    weights = network.load("research_models/learned_history_large/regression.npz")
    original = network.predict(study, weights)
    pred, stats = model.predict(study, weights)
    assert set(pred) == set(model.METHODS)
    assert stats.terms == 21 + 21 * 9 + 35 * 27
    np.testing.assert_allclose(
        pred["hybrid"], np.column_stack([original["mu0"], original["mu1"]]), atol=2.0e-7
    )
    for v in pred.values():
        assert v.shape == (12, 2) and np.isfinite(v).all()
        np.testing.assert_allclose(v.mean(1), pred["hybrid"].mean(1), atol=1.0e-10)
        if endpoint != "continuous":
            assert v.min() >= -1.0e-10 and v.max() <= study.unit + 1.0e-10
