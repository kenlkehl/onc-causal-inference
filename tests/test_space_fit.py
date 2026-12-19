from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import space_fit


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_integrated_gaussian_kernel(idx):
    rng = np.random.default_rng(650)
    n = 60
    d = 4
    a = rng.choice((0, 1), size=n)
    x = rng.normal(size=(n, d))
    g = np.column_stack([x * (a[:, None] == j) for j in range(2)])
    gram = np.stack([x[a == k].T @ x[a == k] for k in range(2)])[None]
    arm = space_fit.PRIOR_MODES[idx][2]
    b = np.kron(arm, np.eye(d)) * (0.33 / np.sqrt(3.5))
    cov = np.eye(n) + (g @ b) @ (g @ b).T
    var = b @ b.T - b @ b.T @ g.T @ np.linalg.inv(cov) @ g @ b @ b.T
    V, logp = space_fit.kernels(gram, arm, np.array([3.5]), (0.33,))
    np.testing.assert_allclose(V[0, 0], var, atol=1.0e-10)
    assert logp[0, 0] == pytest.approx(-0.5 * np.linalg.slogdet(cov)[1])
    y = rng.normal(size=n)
    score = g.T @ y
    expected = (
        -0.5 * y @ np.linalg.solve(cov, y)
        + 0.5 * (y @ y)
        - 0.5 * np.linalg.slogdet(cov)[1]
    )
    assert logp[0, 0] + 0.5 * (score @ V[0, 0] @ score) == pytest.approx(expected)
    eta = V[0, 0] @ score
    np.testing.assert_allclose(
        eta, b @ b.T @ g.T @ np.linalg.solve(cov, y), atol=1.0e-10
    )


def artificial(ot):
    rng = np.random.default_rng(172)
    n = 960
    x = rng.normal(size=(n + 80, 9))
    a = rng.choice((0, 1), size=n)
    u = 2 * (np.abs(x[:, 1]) < 0.7).astype(float) - 1.0
    interaction = np.tanh(x[:, 3]) * u * np.tanh(x[:, 4])
    y = 0.5 + 0.1 * np.tanh(x[:n, 7]) + (a - 0.5) * 0.5 * interaction[:n]
    if ot == "binary":
        outcome = rng.binomial(1, y)
    else:
        outcome = y + 0.16 * rng.normal(size=n)
    if ot == "rmst":
        H = 1095.0
        t = H * outcome.clip(0.01, 1.0)
        return Study(x[:n], a, t, x[n:], ot, t < H, H), interaction[n:]
    return Study(x[:n], a, outcome, x[n:], ot), interaction[n:]


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_group_fit_factual_and_independent_query(ot):
    study, truth = artificial(ot)
    fits = space_fit.predict(study)
    less = space_fit.predict(replace(study, query=study.query[:5]))
    assert set(fits) == {"curved", "narrow"}
    for key, values in fits.items():
        assert values.shape == (len(truth), 2)
        np.testing.assert_allclose(less[key], values[:5], rtol=1.0e-6, atol=1.0e-6)
        if ot != "continuous":
            assert values.min() >= 0 and values.max() <= study.unit
    if ot == "continuous":
        d = fits["curved"][:, 1] - fits["curved"][:, 0]
        assert np.corrcoef(truth, d)[0, 1] > 0.62
        reverse = space_fit.predict(replace(study, a=1.0 - study.a))
        scaled = space_fit.predict(replace(study, y=7 + 5 * study.y))
        for k in fits:
            np.testing.assert_allclose(fits[k][:, ::-1], reverse[k], atol=1e-8)
            np.testing.assert_allclose(scaled[k], 7 + fits[k] * 5, atol=1e-8)


def test_constant_and_no_columns():
    study, _ = artificial("continuous")
    x = replace(study, x=np.ones_like(study.x))
    for v in space_fit.predict(x).values():
        np.testing.assert_allclose(v[0], [x.y[x.a == t].mean() for t in range(2)])
    y = replace(study, y=4 + study.a)
    for v in space_fit.predict(y).values():
        np.testing.assert_allclose(v[:, 0], 4.0)
        np.testing.assert_allclose(v[:, 1], 5.0)
