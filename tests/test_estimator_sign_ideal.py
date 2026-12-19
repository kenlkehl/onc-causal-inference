from itertools import combinations, product

import numpy as np
import pytest

from scripts.estimator_lab.risk_limits import Model
from scripts.estimator_lab.sign_ideal import fit


@pytest.mark.parametrize("n", [32, 64, 65, 117])
def test_exhaustive_sign_posterior(n):
    rng = np.random.default_rng(2761)
    p = 5
    x = rng.choice([-1, 1], (n, p))
    y, a = rng.integers(0, 2, (2, n))
    m = Model(p)
    f = fit(x, a, y)
    h = (2 * a - 1) * (2 * y - 1)
    ref = {}
    total = m.null
    for k in m.orders:
        d = m.effective(k)
        for support in combinations(range(p), k):
            w = x[:, support].prod(1) * h
            ref[support] = 0.0
            for u in [*d, *(-d)]:
                prob = m.mass(k) / (2 * len(d)) * np.prod(1 + w * u)
                ref[support] += prob * u
                total += prob
    assert f.null == pytest.approx(m.null / total)
    assert f.null + sum(f.posterior.values()) == pytest.approx(1.0)
    q = np.array(list(product([-1, 1], repeat=p)))
    expect = np.zeros(len(q))
    for support, value in ref.items():
        assert f.component(support) == pytest.approx(value / total)
        expect += q[:, support].prod(axis=1) * value / total
    v, loss = f.predict(q)
    np.testing.assert_allclose(v, expect, atol=1e-12)
    assert loss == 0.0
    assert f.variation() == pytest.approx(expect.var())
    rough, loss = f.predict(q, tolerance=0.005)
    assert loss <= 0.005 and np.max(abs(v - rough)) <= loss + 1.0e-13
    np.testing.assert_allclose(-v, fit(x, 1 - a, y).predict(q)[0], atol=1e-12)


def test_point_model_without_null_and_input_validation():
    rng = np.random.default_rng(2775)
    x = rng.choice([-1, 1], (251, 7))
    a = rng.integers(2, size=251)
    y = (x[:, [1, 3, 4]].prod(1) * (2 * a - 1) > 0).astype(int)
    f = fit(x, a, y, prior=Model(7, (3,), (0.71,), (0.0,), 0.0))
    assert f.component([1, 3, 4]) == pytest.approx(0.71)
    assert f.component([2]) == 0.0
    with pytest.raises(ValueError):
        fit(x * 0, a, y)
    with pytest.raises(ValueError):
        fit(x, a, y - 0.01)
    with pytest.raises(ValueError):
        f.predict(x[:, :3])
    with pytest.raises(ValueError):
        f.component([1, 1])
