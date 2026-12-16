"""Numerical and provenance checks for the validation-only comparators."""
from types import SimpleNamespace

import numpy as np
import pytest

from oci.evaluation import continuous, rmst
from oci.evaluation.reference_features import reference_matrices


def test_cox_skips_unstable_folds_and_retries_final_fit(monkeypatch):
    rng = np.random.default_rng(19)
    n, p = 48, 8
    x = rng.normal(size=(n, p))
    d = np.ones(n)
    u = rng.uniform(.1, .9, size=n)
    attempts = []

    def solve(x, u, d, lam, init=None):
        attempts.append((len(u), lam))
        if lam == min(rmst._COX_LAM_GRID) or (len(u) == n and lam == max(rmst._COX_LAM_GRID)):
            raise RuntimeError("did not converge")
        return np.zeros(p)

    monkeypatch.setattr(rmst, "_fit_cox_l2", solve)
    out = rmst._predict_cox_rmst_arm(x, u, d, x[:5], 1., None)
    assert (len(u) * 2 // 3, min(rmst._COX_LAM_GRID)) in attempts
    assert [lam for count, lam in attempts if count == n] == list(reversed(rmst._COX_LAM_GRID[-2:]))
    assert np.isfinite(out).all() and np.all((out > 0.) & (out < 1.))
    with pytest.raises(RuntimeError, match="did not converge"):
        rmst._predict_cox_rmst_arm(x, u, d, x[:5], 1., min(rmst._COX_LAM_GRID))

    def fail(*args, **kwargs):
        raise RuntimeError("did not converge")

    monkeypatch.setattr(rmst, "_fit_cox_l2", fail)
    with pytest.raises(RuntimeError, match="every penalty"):
        rmst._predict_cox_rmst_arm(x, u, d, x[:5], 1., None)


def test_identity_includes_featurizer_and_penalties(monkeypatch):
    for module, name, model in (
        (rmst, "_COX_LAM_GRID", rmst.RMSTReference("c", model="cox")),
        (rmst, "_EXP_LAM_GRID", rmst.RMSTReference("e", model="exponential")),
        (continuous, "_ALPHAS", continuous.ContinuousReference("r", model="ridge_r")),
    ):
        old = model.identity()
        assert old["features"]["multimodal"]["structured"]
        assert old["features"]["post_transform_clip"] == 10.
        assert "cate_baselines.py" in old["features"]["sha256"]
        monkeypatch.setattr(module, name, (3.,))
        assert model.identity() != old


def test_clips_rare_observation_flags_and_recovers_continuous_interaction():
    x = np.zeros((20_000, 1))
    x[0] = np.nan
    ctx, query = reference_matrices(x, x[:1], 10.)
    assert abs(ctx).max() == abs(query).max() == 10.
    rng = np.random.default_rng(17)
    x = rng.normal(size=(2_000, 8))
    q = rng.normal(size=(50, 8))
    t = (rng.random(len(x)) < 1. / (1. + np.exp(-.6 * x[:, 1]))).astype(float)
    y = 1.5 * x[:, 1] + t * (1. + .8 * x[:, 0]) + rng.normal(0., .1, len(t))
    spec = SimpleNamespace(cohort_id="c", query_ids=range(len(q)), cluster_key="c", dgp_key="d")
    inputs = SimpleNamespace(X_ctx=x, X_q=q, t_ctx=t, y_ctx=y, outcome_type="continuous", spec=spec)
    ref = continuous.ContinuousReference("r", model="ridge_r")
    estimate = ref.predict(inputs)[0].cate
    assert np.sqrt(np.mean((estimate - (1. + .8 * q[:, 0])) ** 2)) < .1
    inputs.X_q = np.vstack([q, np.full((10, 8), 1.e8)])
    np.testing.assert_allclose(ref.predict(inputs)[0].cate[:len(q)], estimate)
