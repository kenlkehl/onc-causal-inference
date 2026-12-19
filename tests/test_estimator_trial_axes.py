import numpy as np
import pytest

from oci.note_learning.directions import Projection, covariance, fit


def design(seed=578):
    rng = np.random.default_rng(seed)
    n, k, p, r = 4096, 5, 16, 90
    src = rng.normal(size=(n, p))
    site = np.repeat(np.arange(4), n // 4)
    matrix = np.linalg.qr(rng.normal(size=(p, p)))[0]
    x = src @ matrix + rng.normal(size=(4, p))[site]
    t = rng.integers(2, size=(n, r), dtype=np.uint8)
    # One observation. For half of the trials the prognostic midpoint is zero.
    term = src[:, np.arange(r) % k]
    y = term * np.where(np.arange(r) % 2, 2.0 * t - 1.0, 1.0) + rng.normal(size=(n, r)) * 0.7
    ref = (np.arange(n) % 15) == 0
    return x, t, y, site, ref, src[:, :k]


def test_factor_directions_recovered_for_independent_gaussians(tmp_path):
    x, t, y, site, ref, truth = design()
    k = truth.shape[1]
    proj = fit(x, t, y, site, ref, rank=k)
    h = proj.transform(x)
    for c in np.unique(site):
        h[site == c] -= h[site == c].mean(0)
    corr = np.abs(np.corrcoef(h.T, truth.T)[:k, k:])
    assert corr.max(0).min() > 0.92, corr
    # Each subject's application is independent of all other rows.
    np.testing.assert_allclose(proj.transform(x)[14], proj.transform(x[14:15])[0])
    raw = proj.transform(x, rotate=False)
    np.testing.assert_allclose(raw @ proj.rotation, proj.transform(x))
    proj.save(tmp_path / "fit.npz", "identity")
    with pytest.raises(ValueError):
        Projection.load(tmp_path / "fit.npz", "other")
    loaded = Projection.load(tmp_path / "fit.npz", "identity")
    np.testing.assert_allclose(loaded.transform(x), proj.transform(x))


def test_only_nonreference_histories_enter_directions():
    x, t, y, site, ref, _ = design()
    p = fit(x, t, y, site, ref, rank=5)
    x[ref] += 1000.0
    q = fit(x, t, y, site, ref, rank=5)
    np.testing.assert_allclose(p.transform(x[~ref]), q.transform(x[~ref]))
    t[0, 0] = 2
    with pytest.raises(ValueError):
        fit(x, t, y, site, ref)
    with pytest.raises(ValueError):
        covariance(x, t, y, site, ref)
    with pytest.raises(ValueError):
        fit(x, t, y, site, ref, rank=5)


def test_observed_assignment_defines_the_sign_only():
    x, t, y, site, ref, _ = design()
    g = covariance(x, t, y, site, ref, block=1000)
    alt = covariance(x, 1 - t, y, site, ref, block=1000)
    k = t.shape[1]
    np.testing.assert_allclose(g[:k], alt[:k])
    np.testing.assert_allclose(g[k:], -alt[k:])
