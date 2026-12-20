from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import group_effect as ge
from oci.representation_lab.thresholds import Result


@pytest.mark.parametrize("bounded", [False, True])
def test_guard_behavior(bounded):
    rng = np.random.default_rng(2)
    raw = rng.uniform(size=(400, 2))
    for prob in (0.6, 0.82, 0.9, 1.0):
        result = Result(
            rng.normal(size=len(raw)), np.r_[1 - prob, prob, 0.0, 0.0], 2, 2
        )
        out, w = ge.forecasts(raw, result, 320, bounded)
        assert w == pytest.approx(np.clip(5 * prob - 4, 0.0, 1.0))
        np.testing.assert_allclose(
            out["guarded"], w * out["partition"] + (1 - w) * out["reference"]
        )
        assert not bounded or all(
            (v >= 0).all() and (v <= 1).all() for v in out.values()
        )
        assert np.ptp(out["common"][:, 1] - out["common"][:, 0]) < 1.0e-9


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_full_match(ot):
    rng = np.random.default_rng(127)
    x = rng.normal(size=(480, 8))
    n = 440
    a = rng.integers(0, 2, n)
    y = rng.normal(size=n) + a * (x[:n, 0] < 0)
    horizon = 220.0 if ot == "rmst" else None
    ev = np.ones(n) if horizon else None
    if horizon:
        y = horizon * np.exp(0.7 * y - 0.45)
    if ot == "binary":
        y = y > 0.3
    s = Study(x[:n], a, y, x[n:], ot, ev, horizon)
    model = network.load(Path("research_models/learned_history_large/regression.npz"))
    out, info = ge.predict(s, model)
    assert tuple(out) == ge.METHODS and info["scanned"] > 0
    base = network.predict(s, model)
    np.testing.assert_allclose(
        out["reference"], np.column_stack((base["mu0"], base["mu1"]))
    )
    if ot == "rmst":
        res, _ = ge.predict(replace(s, y=s.y / 220, horizon=1.0), model)
        for k in out:
            np.testing.assert_allclose(out[k] / 220, res[k], atol=3.0e-5)
    else:
        res, _ = ge.predict(replace(s, query=s.query[:1]), model)
        for k in out:
            np.testing.assert_allclose(out[k][:1], res[k], atol=2.0e-6)
