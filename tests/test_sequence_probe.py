import numpy as np
import pytest

from scripts.estimator_lab import history_products, sequence_probe


def test_leave_one_out_response_independence():
    rng = np.random.default_rng(251)
    x = rng.normal(size=(64, 16))
    y = rng.normal(size=(54, 5))
    _, loo = sequence_probe.ridge(x, y, 54)
    for i in (0, 1, 25, 53):
        j = np.arange(54) != i
        z = x[:54][j]
        v = y[j]
        mu = z.mean(0)
        z = z - mu
        w = np.linalg.solve(z.T @ z + 0.03 * 54 * np.eye(16), z.T @ (v - v.mean(0)))
        np.testing.assert_allclose(
            loo[i], v.mean(0) + (x[i] - mu) @ w, rtol=1.0e-9, atol=1.0e-10
        )


def test_readout_matches_reference_and_does_not_use_held_labels():
    rng = np.random.default_rng(252)
    n = 170
    x = rng.normal(size=(300, 17))
    x[::7, :2] = np.nan
    shapes = rng.normal(size=(300, 5, 4))
    targets = history_products.definitions(shapes, n)
    base = history_products.decode(x, targets, n)
    new = sequence_probe.readouts(x, targets, n)
    for k in targets:
        np.testing.assert_allclose(new["linear"][k], base[k], atol=1.0e-9)
    for t in targets.values():
        t[n:] = np.nan
    x[n + 1 :] = rng.normal(size=x[n + 1 :].shape) * 3
    repl = sequence_probe.readouts(x, targets, n)
    for which in new:
        for k in targets:
            np.testing.assert_allclose(repl[which][k][0], new[which][k][0], atol=1.0e-9)


def test_isotonic_scores_ties_and_edge_cases():
    p = np.arange(40)
    s = np.column_stack([p, p * 0, p])
    y = np.column_stack([np.sign(p - 12), p % 2, -p])
    res = sequence_probe.recover(s, y, s, 20)
    assert np.all(np.diff(res, axis=0) >= 0)
    np.testing.assert_allclose(res[:, 1], 0.5)
    np.testing.assert_allclose(res[:, 2], -19.5)
    assert res[10, 0] < -0.5 and res[19, 0] > 0.5
    with pytest.raises(ValueError):
        sequence_probe.recover(s, y, s[:, :1])
    with pytest.raises(ValueError):
        sequence_probe.ridge(s, y, 35)
