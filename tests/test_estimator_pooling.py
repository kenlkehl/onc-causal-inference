"""Checks of the sparse study-level prior by enumeration of active subsets."""

from itertools import product

import numpy as np

from oci.estimator_lab.posterior import Observations
from scripts.estimator_lab.sparse_pool import fit, inclusions


def test_pool_exact():
    n = np.array([1, 2, 2, 3], int)
    bf = np.array([[0.2, 0.7], [13.0, 11.0], [1.7, 1.8], [0.2, 0.8]])
    p0 = 0.8
    spans = [0.2, 1.5]
    mass = [0.4, 0.6]
    result = inclusions(np.log(bf), n, null=(p0,), sparsity=spans, weights=mass)[0]
    num = np.zeros_like(bf)
    den = np.ones(2) * p0
    for s, p in zip(spans, mass, strict=True):
        v = s / (s + 3 * np.array([1.0, 2.0, 2.0, 1.0]))
        for bits in product([0, 1], repeat=4):
            u = np.array(bits, dtype=bool)
            prior = np.prod(np.where(u, v, 1.0 - v))
            w = (1.0 - p0) * p * prior * np.prod(bf[u], axis=0)
            den += w
            num[u] += w
    np.testing.assert_allclose(result, num / den, rtol=1.0e-12)


def test_pool_columns_and_null_weights():
    rng = np.random.default_rng(38197)
    x = rng.uniform(-1, 1, (1000, 6))
    q = rng.uniform(-1, 1, (136, 6))
    a = rng.integers(0, 2, (1000, 3))
    y = rng.integers(0, 2, a.shape)
    z = Observations.from_means(x)
    out = fit(z, q, a, y)
    variations = []
    for key in ("pool_50", "pool_90", "pool_99"):
        for j in range(3):
            pred = fit(z, q, a[:, j : j + 1], y[:, j : j + 1])[key][:, 0]
            np.testing.assert_allclose(pred, out[key][:, j], atol=1.0e-12)
        variations.append(np.std(np.diff(out[key], axis=2), axis=0))
    assert (np.diff(variations, axis=0) < 0).all()


def test_pool_marginal_irrelevance():
    rng = np.random.default_rng(18)
    x = rng.choice([-1.0, 1.0], (6000, 10))
    a = rng.integers(0, 2, (6000, 2))
    signal = 0.25 * np.prod(x[:, :3], axis=1)
    y = (rng.random(a.shape) < 0.5 + (a - 0.5) * signal[:, None]).astype(float)
    z = Observations.from_means(x)
    out = fit(z, x, a, y)
    for pred in out.values():
        assert np.mean((np.diff(pred, axis=2).squeeze(2) - signal[:, None]) ** 2) < 0.003
