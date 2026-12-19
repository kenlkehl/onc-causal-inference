"""Verify the sensitivity envelope at a known law and at all latent completions."""

from itertools import product

import numpy as np
import pytest

from scripts.estimator_lab.sensitivity_check import stress
from scripts.estimator_lab.trial_check import evaluate


def data(n=18):
    rng = np.random.default_rng(723)
    pred = rng.uniform(0.05, 0.9, (n, 2))
    ref = rng.uniform(0.12, 0.92, (n, 2))
    a = (rng.random(n) < 0.51).astype(int)
    p = rng.uniform(0.2, 0.84, n)
    y = (rng.random(n) < pred[np.arange(n), a]).astype(float)
    return pred, a, y, p, ref


@pytest.mark.parametrize("kind", ["binary", "rmst"])
def test_matching_independent_trial(kind):
    x, a, y, p, r = data()
    option = {"endpoint": kind, "reference": r}
    if kind == "rmst":
        option.update(event=np.ones(len(a)), horizon=6.0)
    base = evaluate(x, a, y, p, **option)
    check = stress(x, a, y, p, odds=1.0, **option)
    for k in ("mu0", "mu1", "effect"):
        for score in ("error", "gain_over_constant", "gain_over_reference", "slope"):
            np.testing.assert_allclose(
                check[k][score]["interval"], base[k][score]["bound95"], atol=1e-12
            )
            np.testing.assert_allclose(
                check[k][score]["score_range"], [base[k][score]["estimate"]] * 2, atol=1e-12
            )


def test_sharp_score_bounds_for_all_missing_values_and_probability_choices():
    x, _, y, p, ref = data(4)
    a = np.array([1, 0, 1, 0])
    e = np.array([0, 0, 0, 1])
    y = 1 + y * 0.5
    gamma = 1.8
    opt = {"endpoint": "rmst", "reference": ref, "horizon": 2.0, "bins": 2}
    result = stress(x, a, y, p, odds=gamma, event=e, **opt)
    trials = []
    for highs in product([False, True], repeat=len(a)):
        actual = np.where(highs, gamma * p / (1 - p + gamma * p), p / (p + gamma * (1 - p)))
        for late in product([False, True], repeat=int((1 - e).sum())):
            t = y.copy()
            t[e == 0] = np.where(late, 2.0, y[e == 0])
            trials.append(evaluate(x, a, t, actual, event=np.ones(len(a)), **opt))
    assert result["incomplete"] == 3
    for k in ("mu0", "mu1", "effect"):
        for score in ("error", "gain_over_constant", "gain_over_reference", "slope"):
            points = np.asarray([u[k][score]["estimate"] for u in trials])
            np.testing.assert_allclose(
                result[k][score]["score_range"], [points.min(), points.max()], atol=1e-12
            )
            lo, hi = result[k][score]["interval"]
            for trial in trials:
                l, h = trial[k][score]["bound95"]
                assert lo <= l + 1e-10 and h <= hi + 1e-10


def test_limits_and_support():
    x, a, y, p, _r = data()
    opts = {"odds": 1.2, "endpoint": "continuous"}
    with pytest.raises(ValueError):
        stress(x, a, y, p, **opts)
    result = stress(2 * x - 1, a, 2 * y - 1, p, bounds=(-1, 1), **opts)
    ref = stress(x, a, y, p, endpoint="binary", odds=1.2)
    for k in ("mu0", "mu1", "effect"):
        for s, scale in (("error", 2), ("gain_over_constant", 4), ("slope", 1)):
            np.testing.assert_allclose(
                result[k][s]["interval"], scale * np.array(ref[k][s]["interval"])
            )
    for invalid in ({"odds": 0.98}, {"odds": float("inf")}, {"bounds": (0.0, 0.2)}, {"alpha": 0.0}):
        with pytest.raises(ValueError):
            stress(x, a, y, p, **{**opts, "bounds": (0.0, 1.0), **invalid})
    flat = stress(np.zeros_like(x), a, y, p, odds=2.0, endpoint="binary")
    assert flat["effect"]["slope"] is None
    assert flat["effect"]["gain_over_constant"]["interval"] == [0.0, 0.0]
