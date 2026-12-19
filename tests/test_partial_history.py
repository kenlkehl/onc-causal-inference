import numpy as np
import pytest

from oci.representation_lab import partial_history as model


def test_surface_gcv_and_ridge_equal_full_hat_matrix():
    rng = np.random.default_rng(107586)
    x = rng.normal(size=(36, 6))
    score = x[:, 2] + rng.normal(size=len(x))
    y = 0.54 * score + x[:, 1] - x[:, 0] + rng.normal(size=len(x))
    grid = (0.002, 0.03, 0.1, 1.0, 5.0, 100.0)
    fitted = model.fit_surface(x, score, y, grid=grid)
    mat = np.column_stack((np.ones(len(x)), score, x))
    mask = np.eye(mat.shape[1])
    mask[:2, :2] = 0.0
    trials = []
    for penalty in grid:
        hat = mat @ np.linalg.solve(mat.T @ mat + len(x) * penalty * mask, mat.T)
        risk = np.mean((y - hat @ y) ** 2) / (1 - np.trace(hat) / len(x)) ** 2
        trials.append((risk, penalty, np.trace(hat), hat @ y))
    _, chosen, df, result = min(trials)
    assert chosen == fitted.scale
    np.testing.assert_allclose(fitted.complexity, df)
    np.testing.assert_allclose(fitted.apply(x, score), result)


def test_affine_relationship_and_constant_difference():
    rng = np.random.default_rng(5516)
    x = rng.normal(size=(100, 20))
    u = rng.uniform(0.2, 0.8, size=(len(x), 2))
    midpoint, effect = model.split(u)
    target = model.join(0.25 + 0.4 * midpoint, 0.1 + 0.7 * effect)
    bridge = model.Bridge.fit(x[:87], target[:87], u[:87])
    estimates = bridge.apply(x[87:], u[87:])
    np.testing.assert_allclose(estimates["affine"], target[87:], atol=1.0e-12)
    np.testing.assert_allclose(estimates["projected"], target[87:], atol=1.0e-12)
    np.testing.assert_array_equal(estimates["observed"], u[87:])
    for v in bridge.apply(x[:87], u[:87]).values():
        assert v.shape == target[:87].shape
    const = model.Bridge.fit(x, np.ones_like(u) * 0.55, np.ones_like(u) * 0.1)
    predicted = const.apply(x, u)
    np.testing.assert_allclose(predicted["affine"], 0.55)


def test_identity_missing_and_query_independence():
    rng = np.random.default_rng(570)
    x = rng.normal(size=(120, 13))
    x[:4] = np.nan
    x[:, 2] = np.nan
    u = rng.normal(size=(len(x), 2))
    bridge = model.Bridge.fit(x, u, u)
    for v in bridge.apply(x, u).values():
        np.testing.assert_allclose(u, v, atol=1.0e-9)
    other = model.Bridge.fit(x, rng.normal(size=u.shape), u)
    q = rng.normal(size=(18, 13))
    q[3, :] = np.nan
    y = rng.normal(size=(18, 2))
    all_rows = other.apply(q, y, upper=1.0)
    for k, v in all_rows.items():
        assert v.min() >= 0.0 and v.max() <= 1.0
        single = np.vstack(
            [
                other.apply(row[None], f[None], upper=1.0)[k]
                for row, f in zip(q, y, strict=True)
            ]
        )
        np.testing.assert_allclose(single, v, atol=1.0e-12)
    with pytest.raises(ValueError):
        model.Bridge.fit(x[:2], u[:2], u[:2])
    with pytest.raises(ValueError):
        bridge.apply(q[:, :-1], y)
