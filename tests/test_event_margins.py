"""Counterfactual arms are used only as model outputs in the estimator."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logit

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import incidence as inc


def demo():
    rng = np.random.default_rng(930262)
    a = np.array([0.0, 1.0, 1.0, 1.0] * 16)
    y = (rng.random(len(a)) < 0.41).astype(float)
    arms = rng.uniform(0.27, 0.54, size=(len(a) + 31, 2))
    return arms, a, y


def test_matches_each_moment_and_preserves_contrast_when_interior():
    x, a, y = demo()
    n = len(a)
    out, diag = inc.alternatives(np.vstack([x[:n], x]), a, y)
    idx = np.arange(n), a.astype(int)
    avg = inc.smooth(n, y.sum())
    assert tuple(out) == inc.METHODS
    assert diag["events"] == y.sum()
    assert diag["reported"] == pytest.approx(x[idx].sum())
    for key in ("log_odds", "probability", "pooled"):
        assert np.mean(out[key][idx]) == pytest.approx(avg, abs=1e-12)
    np.testing.assert_allclose(
        np.diff(logit(out["log_odds"])), np.diff(logit(x)), atol=1.0e-13
    )
    np.testing.assert_allclose(np.diff(out["probability"]), np.diff(x), atol=1.0e-13)
    assert np.array_equal(out["boundary"], out["baseline"])
    for j in range(2):
        mask = a == j
        assert out["arm_odds"][:n][mask, j].mean() == pytest.approx(
            inc.smooth(mask.sum(), y[mask].sum())
        )
    np.testing.assert_allclose(
        out["band"], out["log_odds" if diag["shifted"] else "baseline"]
    )


@pytest.mark.parametrize("ones", [None, True, False])
def test_symmetric_to_names_and_binary_coding_and_query_order(ones):
    x, a, y = demo()
    x[::4, 0] = 0.0
    x[::5, 1] = 1.0
    n = len(a)
    if ones is not None:
        y[:] = float(ones)
    out, info = inc.alternatives(x, a, y)
    inv, _ = inc.alternatives(x[:, ::-1], 1.0 - a, y)
    flip, _ = inc.alternatives(1.0 - x, a, 1.0 - y)
    edited = x.copy()
    edited[:n][np.arange(n), 1 - a.astype(int)] = 0.4
    alt, _ = inc.alternatives(np.vstack([edited[:n], edited[n:][::-1], x[-1]]), a, y)
    for k, b in out.items():
        assert b.shape == (31, 2) and np.all((0.0 <= b) & (b <= 1.0))
        np.testing.assert_allclose(inv[k][:, ::-1], b, atol=1.0e-13)
        np.testing.assert_allclose(1.0 - flip[k], b, atol=1.0e-12)
        np.testing.assert_allclose(alt[k][:-1][::-1], b, atol=1.0e-13)
    if ones is not None:
        assert info["shifted"]
        np.testing.assert_array_equal(out["boundary"], out["pooled"])
        assert np.ptp(out["boundary"]) == 0.0


def test_probability_boundary():
    obs = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    for goal in (0.011, 0.98):
        for link in ("log_odds", "probability"):
            p = inc.calibrator(obs, goal, link, n=6)(obs)
            assert p.mean() == pytest.approx(goal, abs=1.0e-12)
            assert np.all(np.diff(p) >= 0.0)
    assert inc.calibrator(obs, 0.01, "probability", n=6)(obs).min() == 0
    for link, goal in [("bad", 0.72), ("log_odds", 0.0), ("probability", 1.5)]:
        with pytest.raises(ValueError):
            inc.calibrator(obs, goal, link, n=len(obs))


def test_cannot_use_nonbinary_observations_or_bad_predictions():
    x, a, y = demo()
    for bad in (np.nan, -1.0, 2.0):
        b = x.copy()
        b[1, 0] = bad
        with pytest.raises(ValueError):
            inc.alternatives(b, a, y)
    with pytest.raises(ValueError):
        inc.alternatives(x, a, y * 0.4)
    with pytest.raises(ValueError):
        inc.alternatives(x[: len(a)], a, y)


def test_learner_outputs_equal_with_context_also_in_queries():
    g = np.random.default_rng(720296)
    s = Study(
        g.normal(size=(160, 10)),
        np.tile([0.0, 0.0, 1.0, 1.0], 40),
        g.binomial(1, 0.15, 160),
        g.normal(size=(37, 10)),
        "binary",
    )
    m = network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    lab = network.predict(s, m)
    b, diag = inc.predict(s, m)
    np.testing.assert_allclose(
        b["baseline"], np.column_stack([lab["mu0"], lab["mu1"]]), rtol=0.0, atol=2.0e-12
    )
    alt, check = inc.predict(replace(s, query=s.query[:5]), m)
    assert check["reported"] == pytest.approx(diag["reported"], abs=1.0e-10)
    for k, v in b.items():
        np.testing.assert_allclose(alt[k], v[:5], atol=2.0e-12)
    with pytest.raises(ValueError):
        inc.predict(replace(s, outcome="continuous"), m)
