"""Public unit checks for the experimental residual-regression path."""

import numpy as np
import pytest

from oci.swarm_pipeline.sparse_score import _strongest, sparse_effect
from oci.swarm_pipeline.unified_v3 import _residual_midpoints


def _problem():
    rng = np.random.default_rng(551)
    n = 540
    z = rng.choice([-1.0, 1.0], size=(n + 45, 123))
    v = rng.choice([-0.5, 0.5], size=n)
    tau = z[:, 48] * z[:, 85]
    r = v * (0.32 + tau[:n]) + rng.normal(size=n) * 0.42
    return z[:n], z[n : n + 20], z[n + 20 :], v, r, np.ones(n), tau[n + 20 :]


def test_pure_interaction_and_shift():
    x, z, q, v, r, p, tau = _problem()
    pt, pv, pq = sparse_effect(x, z, q, v, r, p)
    assert np.abs(pt.mean()) < 1e-12
    assert np.std(pq - tau) < 0.12
    assert np.max(np.abs(pv)) < 1.5
    xi, vi, qi = sparse_effect(x, z, q[:1], v, 2.6 * r - 1.8 * v, p)
    for a, b in [(xi, pt), (vi, pv), (qi, pq[:1])]:
        np.testing.assert_allclose(a, 2.6 * b, atol=1e-9, rtol=0.0)


def test_equivariance_and_no_batch_coupling():
    x, z, q, v, r, p, _ = _problem()
    result = sparse_effect(x, z, q, v, r, p)

    def change(a):
        return -2 * a[:, ::-1] + 4

    for a, b in zip(
        result, sparse_effect(change(x), change(z), change(q), -v, r, p), strict=True
    ):
        np.testing.assert_allclose(a, -b, atol=1e-10)
    z[1:] = 4e6
    q[1:] = -3e6
    for a, b in zip(result, sparse_effect(x, z, q, v, r, p), strict=True):
        np.testing.assert_allclose(a[0], b[0], atol=1e-12)
    assert _strongest(np.array([3.0, 1.0, 1.0]), 2).tolist() == [0]


def test_degenerate_context_returns_zero():
    x, z, _q, v, r, p, _ = _problem()
    for xx, vv, rr in ((x * 0, v, r), (x, v * 0, r), (x, v, v)):
        tr, va, qr = sparse_effect(xx, z, None, vv, rr, p)
        assert not tr.any() and not va.any() and qr is None


@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0])
def test_residual_midpoint_baseline_symmetry(alpha):
    z = np.linspace(-1, 1, 22)
    m = (z, z[:4], z[4:])
    d = tuple(x**2 + 0.1 for x in m)
    e = tuple(0.4 + 0.2 * x for x in m)
    out = _residual_midpoints(m, d, e, alpha)
    alt = _residual_midpoints(
        m, tuple(4 - x for x in d), tuple(1 - x for x in e), alpha
    )
    for x, b, p, t, y in zip(m, out, e, d, alt, strict=True):
        np.testing.assert_allclose(b, y, atol=1e-14)
        np.testing.assert_allclose(
            b + (p - 0.5) * alpha * (t - d[0].mean()), x, atol=1e-14
        )
