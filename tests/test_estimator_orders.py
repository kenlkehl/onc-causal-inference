import numpy as np
import pytest

from scripts.estimator_lab.order_sources import decomposition


@pytest.mark.parametrize("fixed", ["patient", "weight", "neither", "bound"])
def test_variability_accounting(fixed):
    rng = np.random.default_rng(16)
    d = rng.normal(size=(5, 22, 3, 6))
    w = rng.normal(size=(5, 3, 6))
    if fixed == "patient":
        d[1:] = d[0]
    if fixed == "weight":
        w[1:] = w[0]
    coef = np.array([1, -0.5, 0.0])
    y = np.einsum("npck,nck,c->np", d, w, coef)
    if fixed == "bound":
        y = y.clip(0, 1)
    v, a, b, r = decomposition(d, w, y, coef)
    assert v == pytest.approx(y.var(0).mean())
    assert v == pytest.approx(a.sum() + b.sum() + r)
    np.testing.assert_allclose(a[2], 0.0)
    if fixed == "patient":
        np.testing.assert_allclose(a, 0.0)
    if fixed == "weight":
        np.testing.assert_allclose(b, 0.0)
    if fixed != "bound":
        assert abs(r) < 1.0e-13
    else:
        assert abs(r) > 1.0e-3
    order = rng.permutation(5)
    z, p, q, h = decomposition(d[order], w[order], y[order], coef)
    np.testing.assert_allclose(p, a, atol=1.0e-13)
    np.testing.assert_allclose(q, b, atol=1.0e-13)
    assert z == pytest.approx(v) and h == pytest.approx(r)
    with pytest.raises(ValueError):
        decomposition(d[:1], w[:1], y[:1], coef)
