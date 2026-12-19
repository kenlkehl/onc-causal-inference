"""Check the calibration loss with complete and single-arm observations."""

from itertools import product

import numpy as np
import pytest

from oci.estimator_lab.experts import Predictions
from oci.estimator_lab.study import Study
from oci.representation_lab.calibration import Penalty, moments
from scripts.estimator_lab import factual


def risks(g, b, weights):
    v = weights.reshape(2, -1)
    return np.array([v[j] @ g[j, 0] @ v[j] - 2 * v[j] @ b[j, 0] for j in range(2)])


def center(z):
    return z - z.mean(axis=0)


def manual(x, truth, weights, config):
    residual = np.einsum("nij,ij->ni", x, weights) - truth
    if config.mode == "variation":
        penalty = (center(residual) ** 2).mean(0)
    else:
        directions = center(x[:, :, x.shape[2] // 2 :])
        cov = (directions * residual[..., None]).mean(0)
        penalty = (cov**2 / (directions.var(0) + config.floor**2)).mean(1)
    return (residual**2).mean(0) + config.strength * penalty


@pytest.mark.parametrize("mode", ["directions", "variation"])
def test_all_random_assignments_agree_with_complete_data(mode):
    rng = np.random.default_rng(808)
    n, k = 5, 9
    s = Study(
        rng.normal(size=(10, 2)),
        np.arange(10) % 2,
        rng.normal(size=10),
        rng.normal(size=(n, 2)),
        "continuous",
    )
    # Deliberately different anchor means and singular prediction covariance.
    pred = Predictions(
        None,
        rng.normal(size=(n, 2, k)),
        3 + rng.normal(size=(7, 2, k)),
        (True, True),
        (),
    )
    pred.output[:, :, 2] = 0.2
    pred.output[:, :, 4] = pred.output[:, :, 5]
    raw = rng.normal(size=(n, 2))
    y = (raw - s.y.mean()) / s.y.std()
    x = pred.design()
    x[:, 0] -= s.y.mean()
    x = x.reshape(n, 2, 2 * k) / s.y.std()
    full = np.column_stack([y.mean(axis=1), y[:, 1] - y[:, 0]])
    alpha, beta = rng.dirichlet(np.ones(k), size=(2, 4)).reshape(2, 2, -1)
    cfg = Penalty(2.5, 0.04, mode)
    delta = manual(x, full, alpha, cfg) - manual(x, full, beta, cfg)
    gs, bs = [], []
    for a in product([0, 1], repeat=n):
        g, b = factual.moments(pred, s, np.array(a), raw[np.arange(n), list(a)])
        gs.append(g)
        bs.append(b)
    adjusted, linear = moments(gs, bs, cfg)
    empirical = np.mean(
        [
            risks(g, b, alpha) - risks(g, b, beta)
            for g, b in zip(adjusted, linear, strict=True)
        ],
        axis=0,
    )
    np.testing.assert_allclose(empirical, delta, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(adjusted[:, :, 1], np.array(gs)[:, :, 1])
    np.testing.assert_array_equal(linear[:, :, 1], np.array(bs)[:, :, 1])
    untouched, u = moments(gs, bs, Penalty(0))
    np.testing.assert_array_equal(untouched, gs)
    np.testing.assert_array_equal(u, bs)


def test_bad_inputs():
    for kw in [
        {"strength": -1},
        {"floor": 0},
        {"mode": "auto"},
        {"strength": float("inf")},
    ]:
        with pytest.raises(ValueError):
            Penalty(**kw)
    x = np.zeros((1, 2, 2, 4, 4))
    y = x[..., 0].copy()
    for data in [x[:, :1], x[:, :, :, :3, :3], x[0]]:
        with pytest.raises(ValueError, match="invalid"):
            moments(data, data[..., 0])
    x[0, 0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="intercept"):
        moments(x, y)
    x.fill(0)
    x[0, 0, 0, 3, 3] = -1
    with pytest.raises(ValueError, match="negative"):
        moments(x, y)


def test_aggregate_does_not_let_larger_suites_set_all_weights(tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from scripts.estimator_lab.metrics import score
    from scripts.estimator_lab.projection_check import tables

    cases = []
    for panel, delta, size in (("A", 1.0, 2), ("B", 3.0, 1)):
        s = Study(
            np.ones((8, 1)),
            np.arange(8) % 2,
            np.ones(8),
            np.zeros((6, 1)),
            "continuous",
        )
        truth = np.zeros((6, 2))
        example = SimpleNamespace(study=s, target=truth, unit=1.0)
        pred = truth.copy()
        pred[:, 1] = delta
        for i in range(size):
            cases.append(
                dict(
                    ot="continuous",
                    constant=True,
                    method="reference",
                    panel=panel,
                    block=i,
                    case=str(i),
                    **score(pred, example),
                )
            )
    tables(pd.DataFrame(cases), tmp_path)
    aggregate = pd.read_csv(tmp_path / "panel_weighted.csv")
    direct = pd.read_csv(tmp_path / "case_weighted.csv")
    assert aggregate.cate.item() == pytest.approx(np.sqrt(5))
    assert direct.cate.item() == pytest.approx(np.sqrt(11 / 3))
    assert aggregate.panels.item() == 2 and direct.cases.item() == 3
    with pytest.raises(ValueError, match="repeated"):
        tables(pd.DataFrame([*cases, cases[-1]]), tmp_path)
