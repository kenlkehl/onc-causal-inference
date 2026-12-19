import numpy as np

from scripts.estimator_lab.measurement_probe import estimates, visit


def test_known_constituents_can_survive_lossless_rotation():
    rng = np.random.default_rng(653)
    n = 3500
    z = rng.normal(size=(4000, 32))
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    x = z @ q
    data = {key: z[:, :k] for k, key in enumerate(("one", "two", "three"), 1)}
    a, b, c = visit(x, data, n)
    assert a["linear"] > 0.95
    assert b["linear"] < 0.1 and c["linear"] < 0.1
    for row in (a, b, c):
        assert row["composed"] > 0.99
        assert row["coordinates"] < 0.5
        assert row["placebo"] < 0.1
    d = list(visit(x[:, 0:2], data, n))
    assert d[2]["composed"] < 0.1


def test_probe_fits_exclude_query_and_neighboring_queries():
    rng = np.random.default_rng(8397)
    z = rng.normal(size=(200, 6))
    x = rng.normal(size=(200, 10))
    p, q = estimates(x, z, 160)
    x[161:] *= 100
    z[160:] = 0
    u, v = estimates(x, z, 160)
    np.testing.assert_allclose(u[0], p[0])
    np.testing.assert_allclose(v[0], q[0])
