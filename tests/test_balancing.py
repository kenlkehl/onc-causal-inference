from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from oci.estimator_lab.study import Study
from oci.representation_lab import balancing as bal


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("n,p", [(8, 3), (6, 23)])
def test_weights_match_primal_program(reference, n, p):
    rng = np.random.default_rng(4191)
    f = rng.normal(size=(n, p))
    mean = rng.normal(size=p)
    q0 = rng.uniform(0.01, 1, n) if reference else np.ones(n)
    q = q0 / q0.sum()
    radius = 1.4
    got = bal.calibrate(f, mean, radius, q0 if reference else None)

    def loss(w):
        return np.sum((w - q) ** 2) + radius**2 * np.sum((w @ f - mean) ** 2)

    brute = minimize(
        loss,
        q,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},),
        options={"ftol": 1.0e-11},
    )
    assert brute.success
    np.testing.assert_allclose(got.values, brute.x, atol=2.0e-6)
    np.testing.assert_allclose(got.loss, brute.fun, atol=1.0e-9)
    assert got.effective >= 1.0 - 1.0e-8
    assert (got.values >= 0).all()


def test_balance_is_target_relative_and_preserves_identical_rows():
    rng = np.random.default_rng(360)
    x = rng.normal(size=(32, 6))
    x[1] = x[0]
    tgt = x[12:18].mean(0)
    start = bal.calibrate(x, tgt, 0.0)
    fit = bal.calibrate(x, tgt, 0.6)
    shift = rng.normal(size=len(tgt)) * 20
    repeat = bal.calibrate(x + shift, tgt + shift, 0.6)
    assert fit.imbalance < start.imbalance and fit.effective < start.effective
    np.testing.assert_allclose(fit.values, repeat.values, atol=1.0e-7)
    assert fit.values[1] == pytest.approx(fit.values[0])
    np.testing.assert_allclose(start.values, np.full(32, 1.0 / 32))
    none = bal.calibrate(np.empty((4, 0)), np.empty(0), 1.0, np.array([2, 3, 0, 0]))
    np.testing.assert_allclose(none.values, [0.4, 0.6, 0.0, 0.0])


@pytest.mark.parametrize(
    "x,y,r,q",
    [
        ([[1], [2]], [0], -1.0, None),
        ([[1], [2]], [0], 1.0, [1.0, -1.0]),
        ([[1], [2]], [0], 1.0, [0.0, 0.0]),
        ([[1], [np.nan]], [0], 0.5, None),
        ([[1], [2]], [0, 1], 0.5, None),
    ],
)
def test_invalid_moments(x, y, r, q):
    with pytest.raises(ValueError):
        bal.calibrate(x, y, r, q)


def data():
    rng = np.random.default_rng(482)
    x = rng.normal(size=(240, 9))
    x[::5, 3] = np.nan
    z = x[:, 1] * x[:, 2]
    a = (z + rng.normal(size=len(x)) > 0.0).astype(float)
    return Study(x, a, z + 0.40 * a + rng.normal(size=len(x)), x[:24], "continuous")


def test_fold_never_reads_responses_or_assignments_of_scored_patients():
    original = data()
    train = np.arange(160)
    h = np.arange(160, 240)
    alt = replace(
        original,
        y=original.y + 1000.0 * (np.arange(240) >= 160),
        a=np.r_[original.a[:160], 1.0 - original.a[160:]],
    )
    first = bal.held_fold(original, train, h)
    second = bal.held_fold(alt, train, h)
    for k in ("p", "mu", "features"):
        np.testing.assert_array_equal(getattr(first, k), getattr(second, k))
    before, stats = bal.fold_targets(original.a[h], original.y[h], first)
    after, _ = bal.fold_targets(original.a[h], original.y[h] + 11.0, first)
    np.testing.assert_allclose(after["balance"], before["balance"] + 11.0)
    assert stats["balance_0_gap"] <= stats["equal_0_gap"]


@pytest.mark.parametrize("outcome", ["continuous", "binary", "rmst"])
def test_estimated_levels_invariant_to_query_content(outcome):
    s = data()
    if outcome == "binary":
        s = replace(s, outcome=outcome, y=(s.y > 0.0).astype(float))
    if outcome == "rmst":
        s = replace(
            s,
            outcome=outcome,
            y=np.exp(0.3 * s.y) * 100,
            horizon=120.0,
            event=(np.arange(s.n) % 5 != 0).astype(float),
        )
    fit, d = bal.targets(s)
    other = replace(s, query=s.x[11:12] * 200)
    second, _ = bal.targets(other)
    assert set(fit) == {"equal", "inverse", "regression", "tilt", "balance"}
    for k, v in fit.items():
        assert np.isfinite(v).all() and v.shape == (2,)
        np.testing.assert_array_equal(v, second[k])
        if outcome == "rmst":
            assert v.min() > 10.0
    assert d["balance_0_ess"] > 0.0
    if outcome == "rmst":
        scaled = replace(s, y=s.y * 3, horizon=s.horizon * 3)
        alt, _ = bal.targets(scaled)
        np.testing.assert_allclose(alt["balance"], 3 * fit["balance"], atol=1.0e-5)
