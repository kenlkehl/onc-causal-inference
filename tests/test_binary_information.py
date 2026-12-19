from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import minimize

from scripts.estimator_lab import binary_information as info


def test_closest_null_nonzero_constant_and_symmetry():
    rng = np.random.default_rng(1718)
    p0 = rng.uniform(0.03, 0.65, size=600)
    p = np.column_stack([p0, p0 + 0.3])
    e = rng.uniform(0.02, 0.98, size=len(p))
    val, c = info.distance(p, e)
    assert c == pytest.approx(0.30)
    assert val < 1e-10
    p[:, 1] = rng.uniform(0.01, 0.99, size=len(p))
    val, c = info.distance(p, e)
    assert val > 2
    for alt, ps in [(p[:, ::-1], 1 - e), (1 - p, e)]:
        a, b = info.distance(alt, ps)
        assert a == pytest.approx(val)
        assert b == pytest.approx(-c)
    a, b = info.distance(np.tile(p, (3, 1)), np.tile(e, 3))
    assert a == pytest.approx(3 * val) and b == pytest.approx(c)


def test_joint_optimization_vs_generic_solver():
    rng = np.random.default_rng(123)
    n = 7
    p = rng.uniform(0.28, 0.71, size=(n, 2))
    e = rng.uniform(0.12, 0.88, n)
    w = np.column_stack((1 - e, e))

    def objective(z):
        q = np.column_stack((z[:-1], z[:-1] + z[-1]))
        return info.loss(p, w, q)

    result = minimize(
        objective,
        np.r_[np.full(n, 0.5), 0.0],
        method="L-BFGS-B",
        bounds=[(0.25, 0.75)] * n + [(-0.22, 0.22)],
        tol=1e-11,
    )
    assert result.success
    assert (
        result.x.min() > -0.2 and result.x[:-1].min() > 0.251 and result.x.max() < 0.749
    )
    val, c = info.distance(p, e)
    assert val == pytest.approx(result.fun, abs=1e-9)
    assert c == pytest.approx(result.x[-1], abs=1e-6)


def test_curvature_and_support():
    rng = np.random.default_rng(43)
    p0 = rng.uniform(0.15, 0.81, 300)
    e = rng.uniform(0.03, 0.97, len(p0))
    p = np.column_stack((p0, p0 + 0.05 + 1.0e-5 * rng.normal(size=len(p0))))
    score, resid = info.local(p, e)
    dev, c = info.distance(p, e)
    assert 2 * dev == pytest.approx(score @ resid**2, rel=2e-4)
    assert abs(c - 0.05) < 1.0e-5
    with pytest.raises(ValueError):
        info.distance(p, np.ones(len(p)))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dictionary_diagnostics_match_direct_scan(dtype):
    rng = np.random.default_rng(12)
    n = 320
    designs = {"x": rng.normal(size=(n + 20, 9)), "other": rng.normal(size=(n + 20, 7))}
    weights = np.exp(rng.normal(size=n))
    z = designs["x"][:, [0, 3, 7]].prod(1)
    targets = np.column_stack([z[:n], rng.normal(size=(n, 2))])
    fit = info.scan(designs, n, weights, targets, batch=3, dtype=dtype)
    assert fit[3, 0].indices == (0, 3, 7)
    np.testing.assert_allclose(fit[3, 0].apply(designs), z)
    for (k, j), entry in fit.items():
        vals = []
        for design in designs.values():
            for ids in combinations(range(design.shape[1]), k):
                col = info.center(design[:n, ids].prod(1), weights)
                scale = np.sqrt(weights @ col**2)
                vals.append(abs((weights * col) @ targets[:, j]) / scale)
        assert entry.normalized == pytest.approx(max(vals), rel=2e-5)
        assert info.cosine(entry.apply(designs)[:n], targets[:, j], weights) > 0


def test_simulation_facts_and_scoring_only_local_evidence():
    from types import SimpleNamespace

    from scripts.estimator_lab import transfer_information as study
    from scripts.estimator_lab import transport_trial as trial

    rng = np.random.default_rng(485)
    x = rng.normal(size=(680, 16))
    n = 480
    s = SimpleNamespace(n=n, internal=100)
    z = study.design(x, n)
    for law in ("step3", "constant"):
        mechanism = trial.make(x, n, 613, law)
        for chosen in [True, False]:
            obs = trial.observe(mechanism, n, 613, "binary", chosen)
            desc, w, t, signals = study.describe(mechanism, 613, n, chosen, obs)
            if law == "constant":
                assert desc["nats"] < 1e-9 and desc["sigma"] < 1e-8
                continue
            assert desc["nats"] > 0
            record = study.diagnostics(z, s, w, t, signals, "cpu")
            assert record["best"] == pytest.approx(
                desc["sigma"] * record["context"], rel=2e-5
            )
            assert abs(record["external"]) <= 1.0
            assert set(record) == {
                "best",
                "noise",
                "k",
                "k1",
                "k2",
                "k3",
                "context",
                "external",
                "internal",
            }


def test_diagnostic_constant_and_no_valid_columns():
    rng = np.random.default_rng(72)
    n = 20
    x = rng.normal(size=(n, 6))
    w = np.ones(n)
    sig = np.zeros((n, 1))
    for (order, _), candidate in info.scan({"a": x}, n, w, sig).items():
        assert len(set(candidate.indices)) == order
    assert not info.scan({"a": x * 0}, n, w, sig)
