import numpy as np
import pytest
from scipy.linalg import null_space
from scipy.special import logsumexp

from oci.estimator_lab.study import Study
from scripts.estimator_lab.contrast_kernel import (
    Projection,
    _features,
    dense,
    fit,
    one_axis,
    update,
)


def direct(x, r, u, scale):
    # Integrate over the treatment main effect by working in the
    # orthogonal complement of the residualized assignment.
    n, _p = x.shape
    q = null_space(r[None, :])
    y = q.T @ u
    d = q.T @ (r[:, None] * x)
    prior = scale**2 / np.sum(np.mean(x * x, axis=0))
    v = np.eye(n - 1) + prior * d @ d.T
    w = np.linalg.solve(v, y)
    factor = -0.5 * (np.linalg.slogdet(v)[1] + (n - 1) * np.log((y @ w) / (y @ y)))
    return factor, prior * d.T @ w


@pytest.mark.parametrize("n,p", [(54, 8), (23, 50)])
def test_evidence_integral(n, p):
    g = np.random.default_rng(484)
    x = g.normal(size=(n, p))
    x -= x.mean(0)
    r = g.uniform(-0.9, 0.9, size=n)
    u = r * (x[:, 1] + 0.3) + g.normal(size=n)
    scales = np.array([0.12, 0.44, 0.86])
    d = dense(x, r, u, scales)
    factors, coefficients = zip(*(direct(x, r, u, s) for s in scales))
    l = logsumexp(factors)
    assert d.log_ratio == pytest.approx(l - np.log(len(scales)))
    np.testing.assert_allclose(d.coefficient, np.exp(factors - l) @ coefficients, atol=1.0e-10)
    terms = one_axis(x, r, u, scales)
    axes = [(i, *direct(x[:, i : i + 1], r, u, s)) for i in range(p) for s in scales]
    ll = logsumexp([a[1] for a in axes])
    assert terms.log_ratio == pytest.approx(ll - np.log(len(axes)))
    out = np.zeros(p)
    for i, z, b in axes:
        out[i] += np.exp(z - ll) * b[0]
    np.testing.assert_allclose(out, terms.coefficient, atol=1.0e-10)


def test_orthogonal_invariance_and_multisource():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(600, 9))
    v = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    r = rng.uniform(-0.85, 0.85, size=len(x))
    u = r * (x[:, 0] - 0.8 * x[:, 1]) + rng.normal(size=len(x))
    a = fit(x, r, u)
    b = fit(x @ v, r, u)
    for k in ("dense", "whitened", "dense_source"):
        assert a[k].log_ratio == pytest.approx(b[k].log_ratio)
        np.testing.assert_allclose(x @ a[k].coefficient, x @ v @ b[k].coefficient, atol=1e-9)
    groups = np.arange(x.shape[1]) // 3
    c = fit(x, r, u, groups)["source"]
    large = fit(x, r, 3 * u + r * 2, groups)["source"]
    assert c.log_ratio > 5.0
    assert large.log_ratio == pytest.approx(c.log_ratio)
    np.testing.assert_allclose(c.coefficient * 3, large.coefficient, atol=1.0e-10)
    assert np.corrcoef(x @ c.coefficient, x[:, 0] - 0.8 * x[:, 1])[0, 1] > 0.9


def test_context_center_and_assignment_projection():
    rng = np.random.default_rng(518)
    x = rng.normal(size=(160, 8))
    x[:, 0] = 1.0
    x[:16, 2] = np.nan
    a = np.tile([0.0, 1.0], 50)
    s = Study(x[:100], a, rng.normal(size=100), x[100:], "continuous")
    z, g = _features(s.x, s.query, np.arange(8))
    short, h = _features(s.x, s.query[:5], np.arange(8))
    np.testing.assert_array_equal(g, h)
    assert 0 not in g and np.sum(g == 2) == 2
    np.testing.assert_allclose(z[:105], short, atol=1e-10)
    base = rng.normal(size=(160, 2))
    rev = Projection(1.8, z[:, 0], 0.4)
    e = rng.uniform(0.1, 0.9, len(x))
    alt, prob = update(s, base, rev, assignment=e)
    assert 0 < prob < 1
    np.testing.assert_allclose(
        (alt[:100] - base[:100]).mean(0) @ np.array([-1, 1]), 0.0, atol=1e-10
    )
    np.testing.assert_allclose(((alt - base) * np.column_stack([1 - e, e])).sum(1), 0.0, atol=1e-10)
    with pytest.raises(ValueError):
        update(s, base, rev, odds=-1.0)


def test_zero_pattern():
    x = np.ones((20, 4))
    r = np.tile([-0.5, 0.5], 10)
    z, g = _features(x, x, None)
    assert z.shape == (40, 0)
    for f in fit(z[:20], r, np.zeros(20), g).values():
        assert f.log_ratio == pytest.approx(0.0)
        assert f.coefficient.shape == (0,)
