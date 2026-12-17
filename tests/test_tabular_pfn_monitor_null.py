"""Risk-difference null-heterogeneity diagnostics of the SparseTabularCausalPFN training monitor.

The prior's structural ``is_null_hte`` flag means a constant effect on the link scale; a
constant log odds ratio still gives risk differences that vary with baseline risk. The
monitor's historical keys keep the structural grouping, and the additive ``rd_*`` keys group
studies by the query true-ITE SD exactly as ``oci.evaluation.cate_metrics`` does.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import expit

from oci.evaluation.cate_metrics import (
    COLLAPSE_TOL,
    NULL_TOL,
    CohortPrediction,
    CohortTruth,
    cohort_metrics,
)
from oci.tabular_pfn import training
from oci.tabular_pfn.training import risk_difference_heterogeneity_metrics

N_QUERY = 64


def _baseline_logit(n: int = N_QUERY) -> np.ndarray:
    return np.linspace(-2.5, 1.5, n)


def _constant_log_odds_ratio_ite(log_or: float = -0.8) -> np.ndarray:
    lp0 = _baseline_logit()
    return (expit(lp0 + log_or) - expit(lp0)).astype(np.float64)


def _record(cohort: str, cate: np.ndarray, true_ite: np.ndarray) -> dict:
    return cohort_metrics(
        CohortPrediction(cohort_id=cohort, method="tabular_pfn", cate=np.asarray(cate, dtype=np.float64)),
        CohortTruth(cohort_id=cohort, true_ite=np.asarray(true_ite, dtype=np.float64)),
    )


def test_constant_log_odds_ratio_is_structurally_null_but_varies_on_risk_difference_scale():
    ite = _constant_log_odds_ratio_ite()
    assert ite.std() > 100 * NULL_TOL
    rng = np.random.default_rng(0)
    pred = ite + rng.normal(0.0, 0.005, ite.shape)
    rec = _record("logor", pred, ite)
    out = risk_difference_heterogeneity_metrics([rec], {"logor": True})
    assert out["null_hte_studies"] == 1
    assert out["null_hte_rd_varying_studies"] == 1
    assert out["rd_null_studies"] == 0
    assert math.isnan(out["rd_null_cate_rmse"]) and math.isnan(out["rd_null_false_het_sd"])
    # Scored for within-study correlation, as the harness scores it.
    assert out["rd_within_study_cate_pearson"] == pytest.approx(rec["pearson"])
    assert out["rd_within_study_cate_pearson"] > 0.9
    assert out["rd_non_null_cate_rmse"] == pytest.approx(np.sqrt(np.mean((pred - ite) ** 2)))


def test_constant_risk_difference_and_zero_effect_are_null():
    const_rd = np.full(N_QUERY, -0.05)
    zero = np.zeros(N_QUERY)
    pred_rd = np.linspace(-0.07, -0.03, N_QUERY)
    pred_zero = np.full(N_QUERY, 0.01)
    records = [_record("rd", pred_rd, const_rd), _record("zero", pred_zero, zero)]
    out = risk_difference_heterogeneity_metrics(records, {"rd": True, "zero": True})
    assert out["rd_null_studies"] == 2
    assert out["null_hte_studies"] == 2
    assert out["null_hte_rd_varying_studies"] == 0
    expected_rmse = np.sqrt(np.mean(np.concatenate([(pred_rd - const_rd) ** 2, (pred_zero - zero) ** 2])))
    assert out["rd_null_cate_rmse"] == pytest.approx(expected_rmse)
    assert out["rd_null_false_het_sd"] == pytest.approx(np.mean([pred_rd.std(), 0.0]))
    assert math.isnan(out["rd_non_null_cate_rmse"])
    assert out["rd_within_study_cate_pearson"] is None
    assert out["rd_collapsed_studies"] == 0


def test_null_threshold_matches_cate_metrics():
    unit = np.linspace(-1.0, 1.0, N_QUERY)
    unit = unit / unit.std()
    below, above = 0.9 * NULL_TOL * unit, 1.1 * NULL_TOL * unit
    pred = np.linspace(0.0, 1.0, N_QUERY)
    out = risk_difference_heterogeneity_metrics([_record("a", pred, below), _record("b", pred, above)])
    assert out["rd_null_studies"] == 1
    assert "null_hte_studies" not in out


def test_collapsed_prediction_on_varying_study_scores_zero_correlation():
    ite = _constant_log_odds_ratio_ite()
    collapsed = np.full(N_QUERY, ite.mean()) + np.linspace(0.0, 0.1 * COLLAPSE_TOL, N_QUERY)
    good = ite.copy()
    records = [_record("collapsed", collapsed, ite), _record("good", good, ite)]
    out = risk_difference_heterogeneity_metrics(records, {"collapsed": True, "good": False})
    assert out["rd_collapsed_studies"] == 1
    # Collapsed scored 0 (not dropped, as the structural within-study key drops it); good scores 1.
    assert out["rd_within_study_cate_pearson"] == pytest.approx(0.5)
    assert out["null_hte_rd_varying_studies"] == 1


def _episode(seed: int, kind: str, n_total: int) -> dict:
    """A real prior study's covariates and treatment with a replaced outcome mechanism."""

    from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study

    ep = sample_tabular_study(seed, n_total, num_features=6, prior=PriorConfig(), family="sparse_oci")
    rng = np.random.default_rng(seed)
    lp0 = np.linspace(-2.5, 1.5, n_total)
    rng.shuffle(lp0)
    p0 = expit(lp0)
    if kind == "log_or":
        p1, is_null = expit(lp0 - 0.8), True
    elif kind == "const_rd":
        p1, is_null = p0 - 0.05, True
    elif kind == "zero":
        p1, is_null = p0.copy(), True
    else:
        p1, is_null = expit(lp0 - 0.8 * (1.0 + np.sign(lp0))), False
    ep = dict(ep)
    ep["true_y0"] = p0.astype(np.float32)
    ep["true_y1"] = p1.astype(np.float32)
    ep["true_ite"] = (ep["true_y1"] - ep["true_y0"]).astype(np.float32)
    ep["y"] = (rng.random(n_total) < np.where(ep["t"] > 0.5, p1, p0)).astype(np.float32)
    ep["meta"] = {**ep["meta"], "is_null_hte": is_null, "family": "sparse_oci"}
    return ep


def test_evaluate_tabular_keeps_structural_keys_and_adds_risk_difference_keys(monkeypatch):
    import torch

    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig

    context, query = 120, 48
    kinds = {11: "log_or", 13: "const_rd", 15: "zero", 17: "hetero", 19: "log_or"}

    def fake_worker(args):
        seed, n_ctx, n_q = args[0], args[1], args[2]
        return _episode(seed, kinds[seed], n_ctx + n_q)

    captured: list[dict] = []
    real_score = training.score_cohorts

    def spy_score(preds, truths, **kwargs):
        rows = real_score(preds, truths, **kwargs)
        captured.extend(rows)
        return rows

    monkeypatch.setattr(training, "_sample_episode_worker", fake_worker)
    monkeypatch.setattr(training, "score_cohorts", spy_score)
    torch.manual_seed(0)
    cfg = TabularModelConfig(col_dim=32, study_width=32, study_layers=1, col_attn_layers=1,
                             heads=4, bins=17, top_k_nuis=8, top_k_cate=8, attn_slots=4,
                             ridge_grid_size=4)
    model = SparseTabularCausalPFN(cfg)
    ev = training.evaluate_tabular(model, context_size=context, query_size=query,
                                   episode_seeds=list(kinds), compute_baselines=False)

    rows = {r["cohort_id"]: r for r in captured if r["method"] == "tabular_pfn"}
    cohorts = sorted(rows)
    structural = {c: kinds[s] != "hetero" for c, s in zip(cohorts, kinds, strict=True)}

    def pooled(ids):
        return float(np.sqrt(np.mean([rows[c]["cate_mse"] for c in ids])))

    # Structural grouping uses the common scaled thresholds for ranking.
    assert ev["null_hte_cate_rmse"] == pytest.approx(pooled([c for c in cohorts if structural[c]]), rel=1e-5)
    assert ev["non_null_cate_rmse"] == pytest.approx(pooled([c for c in cohorts if not structural[c]]), rel=1e-5)
    assert ev["cate_rmse"] == pytest.approx(pooled(cohorts), rel=1e-5)
    hetero = [c for c in cohorts if not structural[c]]
    assert ev["within_study_cate_pearson"] == pytest.approx(rows[hetero[0]]["pearson"], rel=1e-5)

    # Additive keys: risk-difference grouping.
    assert ev["null_hte_studies"] == 4
    assert ev["rd_null_studies"] == 2  # constant risk difference and zero effect
    scores = ev["study_diagnostics"]
    assert [s["seed"] for s in scores] == list(kinds)
    assert sum(s["null_cohort"] for s in scores) == 2
    for s in scores:
        assert s["gain_vs_constant"] == pytest.approx(s["constant_mse"] - s["cate_mse"])
    assert ev["norm_gain_vs_constant"] == pytest.approx(np.mean([s["gain_vs_constant"] for s in scores]))
    assert ev["norm_constant_cate_rmse"]**2 == pytest.approx(np.mean([s["constant_mse"] for s in scores]))
    assert ev["by_outcome_type"]["binary"]["propensity_rmse"] == pytest.approx(ev["propensity_rmse"])
    assert ev["by_outcome_type"]["binary"]["norm_baseline_rmse"] > 0.
    assert ev["by_outcome_type"]["binary"]["norm_baseline_gain_vs_constant"] == pytest.approx(
        np.mean([s["baseline_gain_vs_constant"] for s in scores])
    )
    assert ev["by_outcome_type"]["binary"]["propensity_gain_vs_constant"] == pytest.approx(
        np.mean([s["propensity_gain_vs_constant"] for s in scores])
    )
    assert ev["null_hte_rd_varying_studies"] == 2  # the two constant log odds ratio studies
    rd_null = [c for c in cohorts if rows[c]["null_cohort"]]
    rd_varying = [c for c in cohorts if not rows[c]["null_cohort"]]
    assert ev["rd_null_cate_rmse"] == pytest.approx(pooled(rd_null), rel=1e-5)
    assert ev["rd_non_null_cate_rmse"] == pytest.approx(pooled(rd_varying), rel=1e-5)
    assert ev["rd_within_study_cate_pearson"] == pytest.approx(
        np.mean([rows[c]["pearson"] for c in rd_varying]), rel=1e-5
    )
    assert ev["by_family"]["sparse_oci"]["rd_within_study_cate_pearson"] == pytest.approx(
        ev["rd_within_study_cate_pearson"]
    )
    flat = training.flatten_eval_metrics(ev, "eval_")
    for key in ("eval_rd_null_cate_rmse", "eval_rd_within_study_cate_pearson",
                "eval_null_hte_rd_varying_studies", "eval_by_family/sparse_oci/rd_within_study_cate_pearson",
                "eval_null_hte_cate_rmse", "eval_within_study_cate_pearson"):
        assert key in flat
    # The harness summary is computed from the same scored records.
    assert ev["harness"]["tabular_pfn"]["null_cohorts"] == 2
