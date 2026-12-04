"""Tests for cross-fitted inference around in-context models (oci/evaluation/pfn_inference.py)."""

from __future__ import annotations

import numpy as np
import pytest

from oci.evaluation.pfn_inference import (
    aipw_scores,
    crossfit_pfn_nuisances,
    pfn_aipw_ate,
    pfn_blp,
    pfn_cohort_prediction,
    tabular_pfn_predictor,
)


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _truth(X):
    e = _expit(0.7 * X[:, 0])
    mu0 = _expit(-0.4 + 0.6 * X[:, 0])
    mu1 = _expit(-0.4 + 0.6 * X[:, 0] + 0.9 * X[:, 1])
    return mu0, mu1, e


def _oracle_predictor(X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None):
    mu0, mu1, e = _truth(X_q)
    return {"mu0": mu0, "mu1": mu1, "prop": e}


def _cohort(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    mu0, mu1, e = _truth(X)
    t = rng.binomial(1, e).astype(float)
    y = rng.binomial(1, np.where(t == 1, mu1, mu0)).astype(float)
    return X, t, y, mu1 - mu0


def test_crossfit_never_predicts_a_row_from_a_context_containing_it():
    X, t, y, _ = _cohort(200, 0)
    X = np.column_stack([np.arange(200.0), X])  # first column is a row identifier
    seen = []

    def predictor(X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None):
        ctx_ids = set(X_ctx[:, 0].astype(int))
        q_ids = set(X_q[:, 0].astype(int))
        assert not ctx_ids & q_ids
        seen.extend(q_ids)
        return {"mu0": np.zeros(len(X_q)), "mu1": np.ones(len(X_q)) * 0.1,
                "prop": np.full(len(X_q), 0.5)}

    out = crossfit_pfn_nuisances(predictor, X, t, y, folds=5, seed=1)
    assert sorted(seen) == list(range(200))
    assert np.allclose(out["cate"], 0.1)
    assert set(np.unique(out["fold"])) == set(range(5))


def test_crossfit_passes_missingness_rows_consistently():
    X, t, y, _ = _cohort(120, 2)
    M = np.arange(120.0)[:, None]

    def predictor(X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None):
        assert M_ctx.shape[0] == X_ctx.shape[0] and M_q.shape[0] == X_q.shape[0]
        return {"mu0": M_q[:, 0] * 0, "mu1": M_q[:, 0] * 0, "prop": np.full(len(X_q), 0.5)}

    crossfit_pfn_nuisances(predictor, X, t, y, M=M, folds=3, seed=0)


def test_aipw_with_oracle_nuisances_covers_the_ate():
    covered = 0
    sims = 200
    for s in range(sims):
        X, t, y, tau = _cohort(500, 100 + s)
        nuis = crossfit_pfn_nuisances(_oracle_predictor, X, t, y, folds=5, seed=s)
        out = pfn_aipw_ate(t, y, nuis)
        covered += int(out["ate_ci_lower"] <= tau.mean() <= out["ate_ci_upper"])
    assert covered / sims >= 0.9


def test_aipw_scores_formula():
    t = np.array([1.0, 0.0])
    y = np.array([1.0, 0.0])
    psi = aipw_scores(t, y, np.array([0.2, 0.2]), np.array([0.6, 0.6]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(psi, [0.4 + (1 - 0.6) / 0.5, 0.4 - (0 - 0.2) / 0.5])


def test_blp_detects_heterogeneity_with_oracle_cate():
    X, t, y, tau = _cohort(3000, 7)
    nuis = crossfit_pfn_nuisances(_oracle_predictor, X, t, y, folds=5, seed=0)
    out = pfn_aipw_ate(t, y, nuis)
    blp = pfn_blp(out["scores"], nuis["cate"])
    assert blp["status"] == "ok"
    assert blp["beta2_heterogeneity"] == pytest.approx(1.0, abs=0.35)
    assert blp["beta2_p_value_one_sided_greater_than_0"] < 0.01


def test_cohort_prediction_carries_ate_interval_and_sd():
    X, t, y, tau = _cohort(400, 9)

    def predictor(X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None):
        out = _oracle_predictor(X_ctx, t_ctx, y_ctx, X_q)
        out["mu0_sd"] = np.full(len(X_q), 0.01)
        out["mu1_sd"] = np.full(len(X_q), 0.02)
        return out

    pred, details = pfn_cohort_prediction(
        predictor, X[:300], t[:300], y[:300], X[300:], cohort_id="c", method="pfn"
    )
    assert pred.ate_lo <= pred.ate <= pred.ate_hi
    assert np.allclose(pred.mu1_sd, 0.02)
    assert details["blp"]["status"] in {"ok", "unavailable"}
    bare, details = pfn_cohort_prediction(
        predictor, X[:300], t[:300], y[:300], X[300:], cohort_id="c", method="pfn",
        crossfit_folds=0,
    )
    assert bare.ate is None and details == {}


def test_tabular_pfn_adapter_runs_on_cpu():
    torch = pytest.importorskip("torch")
    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig

    torch.manual_seed(0)
    cfg = TabularModelConfig(col_dim=32, study_width=32, study_layers=1, col_attn_layers=1,
                             heads=4, bins=17, top_k_nuis=8, top_k_cate=8, attn_slots=4,
                             ridge_grid_size=4)
    model = SparseTabularCausalPFN(cfg).eval()
    X, t, y, _ = _cohort(140, 3)
    predict = tabular_pfn_predictor(model, "cpu")
    out = predict(X[:100], t[:100], y[:100], X[100:])
    assert out["mu0"].shape == (40,) and out["mu1_sd"].shape == (40,)
    assert np.all((out["prop"] > 0) & (out["prop"] < 1))
