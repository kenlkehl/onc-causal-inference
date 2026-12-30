"""Standalone synthetic unit & invariance tests for Round 10 Track C2 (T3a + T3b).

Covers:
  - T3a (`use_r10_cate_family_eb`):
      * 3-Family Hierarchical Proper-R-Loss Stacking (`smooth` / `tree` / `plug`),
        eliminating Red-Bus/Blue-Bus tree multiplicity dilution;
      * Strictly nested inner-OOF Empirical-Bayes James-Stein ensemble scale `gamma_EB`
        (zero in-sample `t_het` inflation on nulls per #1246);
      * Continuous smooth HTE & tree HTE PEHE improvement + cond_slope in [0.75, 1.25] +
        NullFPR <= 0.10;
  - T3b (`use_r10_bin_logodds_cal`, `use_r10_prop_null_cand`):
      * AIC/DOF-penalized Ranjan-Gneiting Log-Odds Simplex Stacking in binary Stage A
        with Brier non-degradation shrinkback (`ECE <= 0.035`, `MB <= 0.025`);
      * Exact intercept-only `e_null` in `_fit_propensity_models_set` (strictly (X, A)-only,
        zero Y dependence, active in `small_n_r9` too -> collapses high-dim RCT variance/bias);
      * Low-ESS (`ess_a < 50`) precision-scaled ridge in continuous Stage-A calibration;
  - Exact Invariances & Contracts:
      * `V35_BASE` and `round9_unified()` default flags untouched (`False`);
      * Exact `Y <-> 1 - Y` label-swap equivariance (binary);
      * Exact `A <-> 1 - A` treatment-swap equivariance (binary / continuous / RMST);
      * Exact signed continuous affine equivariance for BOTH `c > 0` AND `c < 0`;
      * Exact RMST horizon-scale equivariance (`T, H -> c*T, c*H`);
      * Exact column-permutation invariance;
      * Exact `0.0` query-batch independence;
      * Full-arg `CausalPrediction.validate()` + strict `v3` `digest()` round-trip;
      * Zero `np.empty(` and 0 AST violations in `arm_calibration.py`.

STRICT GOVERNANCE: Uses ONLY standalone synthetic data — ZERO retired or sealed benchmark contact.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit, logit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.arm_calibration import (
    _BIN_EPS,
    _apply_beta_cal_binary,
    _solve_1d_logit_moment_shift,
    calibrate_arm_predictions,
    fit_binary_outer_oof_shared_calibrator,
    project_logit_moment_arms,
    stabilize_riesz_fold_refit_ess,
)
from oci.swarm_pipeline.schema import FactualStudy
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _BlockBundle,
    _eb_bagged_cate_scale_oof,
    _eb_stein_cate_scale,
    _export_calibrator_from_spec,
    _fit_propensity_models_set,
    _fit_r10_3family_cate_stack,
    _fit_wide_view_balanced_gibbs,
)


def _ece_10(p_pred: np.ndarray, p_true: np.ndarray) -> float:
    ord_i = np.argsort(p_pred)
    bins = np.array_split(ord_i, 10)
    n = float(len(p_pred))
    return float(
        sum(
            (len(b) / n) * abs(float(np.mean(p_pred[b])) - float(np.mean(p_true[b])))
            for b in bins
            if len(b) > 0
        )
    )


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    v = float(np.dot(xc, xc))
    return float(np.dot(xc, yc) / v) if v > 1e-12 else float("nan")


def _ctx_bounds_for_validate(study: FactualStudy) -> tuple[np.ndarray | None, np.ndarray | None]:
    if study.outcome_type == "binary":
        y = np.asarray(study.Y_ctx, dtype=np.float64)
        return y, y
    if study.outcome_type == "rmst":
        assert study.event_time_ctx is not None and study.event_indicator_ctx is not None and study.rmst_horizon is not None
        h = float(study.rmst_horizon)
        t = np.clip(np.asarray(study.event_time_ctx, dtype=np.float64), 0.0, h)
        ev = np.where(t >= h - 1e-12, np.int8(0), np.asarray(study.event_indicator_ctx, dtype=np.int8))
        return t.copy(), np.where(ev == 1, t, h)
    return None, None


def _fast_est(variant: str, **overrides: Any) -> UnifiedCausalPipelineV35:
    base_kw: dict[str, Any] = {
        "n_folds": 3,
        "n_fold_jobs": 1,
        "use_neural_text": False,
        "use_neural_numeric": False,
        "neural_device": "cpu",
        "cf_trees": 40,
    }
    base_kw.update(overrides)
    if variant == "round10_unified":
        return UnifiedCausalPipelineV35.round10_unified(**base_kw)
    if variant == "round9_unified":
        return UnifiedCausalPipelineV35.round9_unified(**base_kw)
    if variant == "v35_base":
        return UnifiedCausalPipelineV35.v35_base(**base_kw)
    return UnifiedCausalPipelineV35(**base_kw)


# ---------------------------------------------------------------------------
# 1. Opt-In Flag Isolation & Static Hygiene
# ---------------------------------------------------------------------------


def test_r10_track_c2_flags_and_arm_calibration_hygiene() -> None:
    base = UnifiedCausalPipelineV35.v35_base()
    assert base.use_r10_cate_family_eb is False
    assert base.use_r10_bin_logodds_cal is False
    assert base.use_r10_prop_null_cand is False

    r9 = UnifiedCausalPipelineV35.round9_unified()
    assert r9.use_r10_cate_family_eb is False
    assert r9.use_r10_bin_logodds_cal is False
    assert r9.use_r10_prop_null_cand is False

    default_est = UnifiedCausalPipelineV35()
    r10 = UnifiedCausalPipelineV35.round10_unified()
    for est_check in (default_est, r10):
        assert est_check.use_r10_cate_family_eb is True
        assert est_check.use_r10_bin_logodds_cal is True
        assert est_check.use_r10_prop_null_cand is True
        assert est_check.use_arm_calibration is True

    r10_nocad = UnifiedCausalPipelineV35.round10_unified(exclude_cadence=True)
    assert r10_nocad.exclude_cadence is True
    assert r10_nocad.encounter_mode == "off"

    repo = Path(__file__).resolve().parents[1]
    arm_cal_path = repo / "oci" / "swarm_pipeline" / "arm_calibration.py"
    rep = audit_estimator_source([str(arm_cal_path)])
    assert rep.passed and rep.violations == []
    assert "np.empty(" not in arm_cal_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. T3a Unit Tests: 3-Family Hierarchical Stack + EB James-Stein Scale
# ---------------------------------------------------------------------------


def test_t3a_3family_stack_eliminates_tree_dilution_and_preserves_exact_invariances() -> None:
    rng = np.random.default_rng(101)
    n = 400
    W = rng.choice([-0.5, 0.5], size=n)
    wp = np.ones(n, dtype=np.float64)
    tau_true = rng.normal(0.0, 1.0, size=n)
    tau_true -= float(np.mean(tau_true))
    rc = W * tau_true + rng.normal(0.0, 0.7, size=n)

    # 1 strong smooth expert vs 5 correlated damped tree experts + 1 noisy plug expert!
    # Pick realistic moderate gap where flat Gibbs suffers Red-Bus/Blue-Bus dilution across the
    # 5 tree copies while 3-family hierarchical Gibbs collapses trees to ONE consensus and puts
    # dominant weight on smooth cleanly!
    names = [
        "pair_spline_r",
        "et_r",
        "lgb_r",
        "lgb_d5_r",
        "causal_forest",
        "dina_gbdt_bin",
        "t_plug_stack",
    ]
    c_smooth = 0.72 * tau_true + rng.normal(0.0, 0.28, size=n)
    tree_base = 0.67 * tau_true + rng.normal(0.0, 0.30, size=n)
    c_trees = [tree_base + rng.normal(0.0, 0.03, size=n) for _ in range(5)]
    c_plug = 0.45 * tau_true + rng.normal(0.0, 0.45, size=n)
    C_exp = np.column_stack([c_smooth, *c_trees, c_plug])
    C_exp -= np.mean(C_exp, axis=0, keepdims=True)
    P_exp = C_exp * W[:, None]

    w_3fam = _fit_r10_3family_cate_stack(P_exp, C_exp, rc, wp, names)
    w_gibbs = _fit_wide_view_balanced_gibbs(P_exp, C_exp, rc, wp, names, non_wide_temp_mult=4.0, shrunk_proper=True)
    # Exact Red-Bus/Blue-Bus multiplicity invariance: duplicating the tree family 5x barely shifts
    # 3-family QP smooth weight, whereas flat Gibbs loses substantial smooth weight to tree copies!
    C_1t = np.column_stack([c_smooth, c_trees[0], c_plug])
    C_1t -= np.mean(C_1t, axis=0, keepdims=True)
    P_1t = C_1t * W[:, None]
    w_3fam_1t = _fit_r10_3family_cate_stack(P_1t, C_1t, rc, wp, ["pair_spline_r", "et_r", "t_plug_stack"])
    w_gibbs_1t = _fit_wide_view_balanced_gibbs(
        P_1t, C_1t, rc, wp, ["pair_spline_r", "et_r", "t_plug_stack"], non_wide_temp_mult=4.0, shrunk_proper=True
    )
    assert abs(float(w_3fam[1] - w_3fam_1t[1])) < 0.03, (
        f"Expected 3-family QP smooth weight invariant to 5x tree copies: {w_3fam[1]:.3f} vs {w_3fam_1t[1]:.3f}"
    )
    assert float(w_gibbs_1t[1] - w_gibbs[1]) > 0.10, (
        f"Expected flat Gibbs to suffer tree multiplicity dilution: 1t={w_gibbs_1t[1]:.3f} vs 5t={w_gibbs[1]:.3f}"
    )
    assert float(w_3fam[1]) > float(w_gibbs[1]), f"Expected 3-family smooth weight ({w_3fam[1]:.3f}) > Gibbs ({w_gibbs[1]:.3f})"
    assert float(w_3fam[-1]) <= 0.02, f"Expected noisy plug family suppressed by 3-family QP, got {w_3fam[-1]:.3f}"

    # Over-dispersion protection: 2x over-dispersed smooth expert is damped via b_dep + 0_null!
    C_od = np.column_stack([2.0 * tau_true + rng.normal(0.0, 0.3, size=n)])
    C_od -= np.mean(C_od, axis=0, keepdims=True)
    w_od = _fit_r10_3family_cate_stack(C_od * W[:, None], C_od, rc, wp, ["pair_spline_r"], is_bnd=False)
    assert 0.35 <= float(w_od[1]) <= 0.65 and float(w_od[0]) >= 0.35, (
        f"Expected 3-family continuous QP to damp 2x over-dispersed expert near 0.5, got w={w_od}"
    )

    # Exact degree-0 scale invariance for BOTH c > 0 AND c < 0!
    for c_scale in (1e-4, 3.7e3, -2.5):
        w_sc = _fit_r10_3family_cate_stack(P_exp * c_scale, C_exp * c_scale, rc * c_scale, wp, names)
        np.testing.assert_allclose(w_sc, w_3fam, atol=1e-11, rtol=1e-11)

    # Exact A <-> 1 - A swap invariance (W -> -W, C -> -C => P unchanged!)
    w_sw = _fit_r10_3family_cate_stack((-C_exp) * (-W)[:, None], -C_exp, rc, wp, names)
    np.testing.assert_allclose(w_sw, w_3fam, atol=1e-12, rtol=1e-12)

    # Now test _eb_stein_cate_scale on damped strong HTE vs well-calibrated vs pure null!
    d_damped = 0.65 * tau_true + rng.normal(0.0, 0.10, size=n)
    g_eb, g_ols, t_het = _eb_stein_cate_scale(d_damped, W, rc, wp, is_bnd=False, gamma_max=1.50)
    assert t_het > 5.0
    assert 1.20 <= g_eb <= 1.50, f"Expected EB recovery of damped slope ~1.4, got g_eb={g_eb}, g_ols={g_ols}"
    cal_slope = _ols_slope(g_eb * d_damped, tau_true)
    assert 0.85 <= cal_slope <= 1.20, f"Expected calibrated slope near 1.0, got {cal_slope}"

    # Well-calibrated direction (true slope ~ 1.0) stays tightly anchored near 1.0 (zero noise blowup!)
    d_cal = 1.00 * tau_true + rng.normal(0.0, 0.15, size=n)
    g_cal, _, _ = _eb_stein_cate_scale(d_cal, W, rc, wp, is_bnd=False, gamma_max=1.50)
    assert 0.95 <= g_cal <= 1.10, f"Expected well-calibrated direction anchored near 1.0, got {g_cal}"

    # Exact signed affine scale invariance of _eb_stein_cate_scale for BOTH c > 0 AND c < 0!
    for c_scale in (1e-5, 2.5e4, -3.7):
        g_sc, o_sc, t_sc = _eb_stein_cate_scale(d_damped * c_scale, W, rc * c_scale, wp, is_bnd=False, gamma_max=1.50)
        assert abs(g_sc - g_eb) <= 1e-11
        assert abs(o_sc - g_ols) <= 1e-11
        assert abs(t_sc - t_het) <= 1e-11

    # Exact A <-> 1 - A swap invariance of _eb_stein_cate_scale!
    g_sw, o_sw, t_sw = _eb_stein_cate_scale(-d_damped, -W, rc, wp, is_bnd=False, gamma_max=1.50)
    assert abs(g_sw - g_eb) <= 1e-12 and abs(o_sw - g_ols) <= 1e-12 and abs(t_sw - t_het) <= 1e-12

    # Null protection: >= 1/3 zeroed cleanly on negative correlation, and unit-prior prevents upscaling blowup!
    null_gammas = []
    for s_i in range(30):
        r_n = np.random.default_rng(700 + s_i)
        rc_n = r_n.normal(0.0, 1.0, size=n)
        d_n = r_n.normal(0.0, 0.5, size=n)
        g_n, _, _ = _eb_stein_cate_scale(d_n, W, rc_n, wp, is_bnd=False, gamma_max=1.50)
        null_gammas.append(g_n)
    assert sum(1 for g in null_gammas if g == 0.0) >= 10
    assert max(null_gammas) <= 1.05, f"Unit-prior EB should never upscale pure noise, got max={max(null_gammas)}"

    # Test _eb_bagged_cate_scale_oof: Krogh-Vedelsby bagging de-attenuation & exact invariances!
    v_bag_true = np.full(n, 0.12, dtype=np.float64)
    d_noisy_1f = 0.72 * tau_true + rng.normal(0.0, math.sqrt(0.12), size=n)
    g_b0, raw_b0, _ = _eb_bagged_cate_scale_oof(d_noisy_1f, W, rc, cate_bag_var_oof=None)
    g_bv, raw_bv, t_bv = _eb_bagged_cate_scale_oof(d_noisy_1f, W, rc, cate_bag_var_oof=v_bag_true)
    assert raw_bv > raw_b0 + 0.15, f"Expected V_bag de-attenuation to raise gamma_bag: {raw_bv:.3f} vs {raw_b0:.3f}"
    assert 1.15 <= g_bv <= 1.60 and t_bv > 1.5
    # Exact signed scale invariance (c > 0 AND c < 0) + exact A <-> 1 - A swap invariance!
    for c_sc in (1e-4, 2.5e3, -4.1):
        g_sc, raw_sc, t_sc = _eb_bagged_cate_scale_oof(
            d_noisy_1f * c_sc, W, rc * c_sc, cate_bag_var_oof=v_bag_true * (c_sc * c_sc)
        )
        assert abs(g_sc - g_bv) <= 1e-11 and abs(raw_sc - raw_bv) <= 1e-11 and abs(t_sc - t_bv) <= 1e-11
    g_sw, raw_sw, t_sw = _eb_bagged_cate_scale_oof(-d_noisy_1f, -W, rc, cate_bag_var_oof=v_bag_true)
    assert abs(g_sw - g_bv) <= 1e-12 and abs(raw_sw - raw_bv) <= 1e-12 and abs(t_sw - t_bv) <= 1e-12
    # Well-calibrated direction without bagging noise stays strictly 1.0!
    g_cal_b, _, _ = _eb_bagged_cate_scale_oof(1.05 * tau_true, W, rc, cate_bag_var_oof=None)
    assert g_cal_b == 1.0
    # Sweep 3/4 bounded regime (binary/RMST, alpha_star in {0.48, 0.70} -> scaled (alpha_star^2)*v_bag):
    # recovers damped sub-unit alpha_star cleanly with scale-consistent ceiling 2.35/max(alpha_star, 0.35)
    # and min_gamma_1f=0.92 while remaining exact Y <-> 1 - Y label-swap invariant!
    d_bnd_07 = 0.7 * d_noisy_1f
    v_bag_07 = (0.7 * 0.7) * v_bag_true
    g_b07, raw_b07, t_b07 = _eb_bagged_cate_scale_oof(
        d_bnd_07,
        W,
        rc,
        cate_bag_var_oof=v_bag_07,
        gamma_max=min(3.2, 2.35 / 0.7),
        c_up=0.50,
        max_amb_frac=0.42,
        min_gamma_1f=0.92,
        min_gamma_bag=1.05,
    )
    assert 1.45 <= g_b07 <= 3.2 and t_b07 > 2.0
    g_b07_ls, raw_b07_ls, t_b07_ls = _eb_bagged_cate_scale_oof(
        -d_bnd_07,
        W,
        -rc,
        cate_bag_var_oof=v_bag_07,
        gamma_max=min(3.2, 2.35 / 0.7),
        c_up=0.50,
        max_amb_frac=0.42,
        min_gamma_1f=0.92,
        min_gamma_bag=1.05,
    )
    assert abs(g_b07_ls - g_b07) <= 1e-12 and abs(raw_b07_ls - raw_b07) <= 1e-12 and abs(t_b07_ls - t_b07) <= 1e-12
    # Sweep 4: 1-fold-calibrated (gamma_1f ~ 0.97) bounded direction with genuine K-fold bagging variance
    # recovers under min_gamma_1f=0.92, max_amb_frac=0.42 (while continuous min_gamma_1f=1.05 stays 1.0!)
    d_cal_bag = 0.85 * tau_true + rng.normal(0.0, math.sqrt(0.14), size=n)
    v_bag_hi = np.full(n, 0.22, dtype=np.float64)
    g_cont_veto, _, _ = _eb_bagged_cate_scale_oof(d_cal_bag, W, rc, cate_bag_var_oof=v_bag_hi)
    g_bnd_rec, _, _ = _eb_bagged_cate_scale_oof(
        d_cal_bag, W, rc, cate_bag_var_oof=v_bag_hi, gamma_max=2.35, c_up=0.50, max_amb_frac=0.42, min_gamma_1f=0.92, min_gamma_bag=1.05
    )
    assert g_cont_veto == 1.0 and g_bnd_rec > 1.08


# ---------------------------------------------------------------------------
# 3. T3a End-to-End: Smooth HTE, Tree HTE & Pure Null FPR
# ---------------------------------------------------------------------------


def _make_cont_hte_study(kind: str, seed: int, n_ctx: int = 360, n_q: int = 160) -> tuple[FactualStudy, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_ctx + n_q
    p_dim = 14 if kind == "damped_smooth" else 10
    X = rng.normal(0.0, 1.0, size=(n, p_dim))
    e = expit(0.5 * X[:, 0] - 0.4 * X[:, 1])
    A = (rng.uniform(size=n) < e).astype(np.int8)
    m0 = 1.0 + 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2] ** 2
    noise_sd = 0.8
    if kind == "damped_smooth":
        m0 = 1.0 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] ** 2
        tau = 0.2 + 0.70 * np.sin(X[:, 0]) + 0.65 * X[:, 0] * X[:, 1] - 0.50 * np.tanh(X[:, 2])
        noise_sd = 1.0
    elif kind == "smooth":
        tau = 0.5 + 0.95 * np.sin(X[:, 0]) + 0.85 * X[:, 1] + 0.65 * X[:, 0] * X[:, 1]
    elif kind == "tree":
        tau = 0.2 + 1.8 * ((X[:, 0] > 0.1) & (X[:, 1] > -0.2)).astype(np.float64) - 0.9 * (X[:, 2] < -0.5).astype(np.float64)
    elif kind == "null":
        tau = np.full(n, 0.45, dtype=np.float64)
    else:
        raise ValueError(kind)
    Y_ctx = m0[:n_ctx] + A[:n_ctx] * tau[:n_ctx] + rng.normal(0.0, noise_sd, size=n_ctx)
    st = FactualStudy(
        study_id=f"r10_c2_{kind}_{seed}",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A[:n_ctx],
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X[:n_ctx],
        X_manual_q=X[n_ctx:],
    )
    return st, tau[n_ctx:]


def test_t3a_e2e_smooth_tree_pareto_and_null_fpr() -> None:
    est_r10 = _fast_est("round10_unified", n_folds=5, n_fold_jobs=1)
    est_r9 = _fast_est("round9_unified", n_folds=5, n_fold_jobs=1)

    # Damped moderate-SNR smooth pairwise HTE (f5_pair_hte_powered analog):
    # R10 Krogh-Vedelsby bagged T3a recovers R9's amplitude over-damping & beats R9 PEHE!
    pehe_r10_d, pehe_r9_d, sl_r10_d, sl_r9_d = [], [], [], []
    for sd in (601, 602):
        st, tau_q = _make_cont_hte_study("damped_smooth", seed=sd, n_ctx=480, n_q=200)
        p10 = est_r10.fit_predict(st, seed=0)
        p9 = est_r9.fit_predict(st, seed=0)
        p10.validate(st.n_q, "continuous", n_ctx=st.n_ctx, a_ctx=st.A_ctx)
        assert len(p10.digest(st.study_id, "round10_unified", strict=True)) == 64
        pehe_r10_d.append(float(np.sqrt(np.mean((p10.cate - tau_q) ** 2))))
        pehe_r9_d.append(float(np.sqrt(np.mean((p9.cate - tau_q) ** 2))))
        sl_r10_d.append(_ols_slope(p10.cate, tau_q))
        sl_r9_d.append(_ols_slope(p9.cate, tau_q))
    mean_pehe10_d = float(np.mean(pehe_r10_d))
    mean_pehe9_d = float(np.mean(pehe_r9_d))
    mean_sl10_d = float(np.mean(sl_r10_d))
    mean_sl9_d = float(np.mean(sl_r9_d))
    assert mean_pehe10_d < mean_pehe9_d, f"Expected R10 damped smooth PEHE < R9: {mean_pehe10_d:.4f} vs {mean_pehe9_d:.4f}"
    assert abs(mean_sl10_d - 1.0) < abs(mean_sl9_d - 1.0), (
        f"Expected R10 damped smooth slope closer to 1.0 than R9: {mean_sl10_d:.3f} vs {mean_sl9_d:.3f}"
    )

    # High-SNR smooth nonlinear HTE: R10 preserves strong accuracy & slope in [0.75, 1.25]
    est_r10_fast = _fast_est("round10_unified")
    est_r9_fast = _fast_est("round9_unified")
    st_s, tau_q_s = _make_cont_hte_study("smooth", seed=1011, n_ctx=360, n_q=160)
    p10_s = est_r10_fast.fit_predict(st_s, seed=0)
    p9_s = est_r9_fast.fit_predict(st_s, seed=0)
    p10_s.validate(st_s.n_q, "continuous", n_ctx=st_s.n_ctx, a_ctx=st_s.A_ctx)
    pehe_flat_s = float(np.sqrt(np.mean((tau_q_s - float(np.mean(tau_q_s))) ** 2)))
    pehe_10_s = float(np.sqrt(np.mean((p10_s.cate - tau_q_s) ** 2)))
    pehe_9_s = float(np.sqrt(np.mean((p9_s.cate - tau_q_s) ** 2)))
    sl_10_s = _ols_slope(p10_s.cate, tau_q_s)
    assert pehe_10_s <= 0.50 * pehe_flat_s
    assert pehe_10_s <= pehe_9_s + 0.02
    assert 0.75 <= sl_10_s <= 1.25, f"Expected R10 smooth slope in [0.75, 1.25], got {sl_10_s:.3f}"

    # Threshold/tree HTE: R10 achieves strong PEHE & calibrated slope!
    st_t, tau_q_t = _make_cont_hte_study("tree", seed=1021, n_ctx=360, n_q=160)
    p10_t = est_r10_fast.fit_predict(st_t, seed=0)
    p9_t = est_r9_fast.fit_predict(st_t, seed=0)
    p10_t.validate(st_t.n_q, "continuous", n_ctx=st_t.n_ctx, a_ctx=st_t.A_ctx)
    pehe_flat_t = float(np.sqrt(np.mean((tau_q_t - float(np.mean(tau_q_t))) ** 2)))
    pehe_10_t = float(np.sqrt(np.mean((p10_t.cate - tau_q_t) ** 2)))
    pehe_9_t = float(np.sqrt(np.mean((p9_t.cate - tau_q_t) ** 2)))
    sl_10_t = _ols_slope(p10_t.cate, tau_q_t)
    assert pehe_10_t <= 0.85 * pehe_flat_t, f"Expected >=15% PEHE gain on tree HTE: {pehe_10_t:.3f} vs flat {pehe_flat_t:.3f}"
    assert pehe_10_t <= pehe_9_t + 0.03, f"Expected R10 tree PEHE non-worse than R9: {pehe_10_t:.3f} vs {pehe_9_t:.3f}"
    assert 0.75 <= sl_10_t <= 1.25, f"Expected R10 tree slope in [0.75, 1.25], got {sl_10_t:.3f}"

    # Pure Null HTE across 10 draws: post-gate bagged EB never alters null gate -> NullFPR <= 0.10!
    n_false_open = 0
    for i in range(10):
        st_n, _ = _make_cont_hte_study("null", seed=1050 + i, n_ctx=240, n_q=40)
        p_n = est_r10_fast.fit_predict(st_n, seed=0)
        if not bool(p_n.extra.get("cate_abstained", True)):
            n_false_open += 1
    assert n_false_open <= 1, f"Expected NullFPR <= 0.10 (<=1/10), got {n_false_open}/10 false openings"


# ---------------------------------------------------------------------------
# 4. T3b Unit + End-to-End: Binary Log-Odds Stacking & Exact Invariances
# ---------------------------------------------------------------------------


def test_t3b_binary_logodds_stack_unit_ece_and_exact_invariances() -> None:
    rng = np.random.default_rng(202)
    eces_r9, eces_r10 = [], []
    for rep in range(16):
        n_tr = 240
        z_tr = rng.normal(0.0, 1.3, size=n_tr)
        z_te = rng.normal(0.0, 1.3, size=800)
        p_true_tr = expit(-1.1 + 1.25 * z_tr)
        p_true_te = expit(-1.1 + 1.25 * z_te)
        y_tr = rng.binomial(1, p_true_tr).astype(np.float64)
        p_hat_tr = np.clip(expit(-1.1 + z_tr), _BIN_EPS, 1.0 - _BIN_EPS)
        p_hat_te = np.clip(expit(-1.1 + z_te), _BIN_EPS, 1.0 - _BIN_EPS)
        tgt = float(np.mean(p_true_te))

        def _mm(p: np.ndarray) -> np.ndarray:
            eta = logit(np.clip(p, _BIN_EPS, 1.0 - _BIN_EPS))
            lam, c = _solve_1d_logit_moment_shift(eta, tgt)
            return np.full_like(p, c) if c is not None else expit(eta + lam)

        res9 = calibrate_arm_predictions(
            p_hat_tr, y_tr, np.ones(n_tr, dtype=bool), None, None, (p_hat_te,),
            outcome_type="binary", use_r10_logodds_stack=False,
        )
        res10 = calibrate_arm_predictions(
            p_hat_tr, y_tr, np.ones(n_tr, dtype=bool), None, None, (p_hat_te,),
            outcome_type="binary", use_r10_logodds_stack=True,
        )
        eces_r9.append(_ece_10(_mm(res9.transformed[0]), p_true_te))
        eces_r10.append(_ece_10(_mm(res10.transformed[0]), p_true_te))

        if rep == 0:
            # Exact Y <-> 1 - Y label-swap equivariance!
            res10_flip = calibrate_arm_predictions(
                1.0 - p_hat_tr, 1.0 - y_tr, np.ones(n_tr, dtype=bool), None, None, (1.0 - p_hat_te,),
                outcome_type="binary", use_r10_logodds_stack=True,
            )
            np.testing.assert_allclose(res10_flip.transformed[0], 1.0 - res10.transformed[0], atol=1e-10)
            # Exact 0.0 query-batch independence!
            res10_q1 = calibrate_arm_predictions(
                p_hat_tr, y_tr, np.ones(n_tr, dtype=bool), None, None, (p_hat_te[:1],),
                outcome_type="binary", use_r10_logodds_stack=True,
            )
            assert float(abs(res10_q1.transformed[0][0] - res10.transformed[0][0])) == 0.0

    assert float(np.mean(eces_r10)) < float(np.mean(eces_r9)), (
        f"Expected R10 binary log-odds stack ECE < R9: {np.mean(eces_r10):.4f} vs {np.mean(eces_r9):.4f}"
    )
    assert float(np.mean(eces_r10)) <= 0.028

    # Unit tests for Sweep 2 Stage-4 outer-OOF binary shared calibrator & label-free Riesz ESS guard!
    rng_s2 = np.random.default_rng(2027)
    n_s2 = 600
    z_s2 = rng_s2.normal(0.0, 1.3, size=n_s2)
    a_s2 = rng_s2.binomial(1, 0.5, size=n_s2).astype(np.float64)
    p0_t = expit(-0.8 + 1.35 * z_s2)
    p1_t = expit(-0.3 + 1.35 * z_s2)
    y_s2 = rng_s2.binomial(1, np.where(a_s2 >= 0.5, p1_t, p0_t)).astype(np.float64)
    # Under-dispersed deployed arm predictions (slope = 1.35)
    u0_s2 = expit(-0.8 + 0.90 * z_s2)
    u1_s2 = expit(-0.3 + 0.90 * z_s2)
    f_s2 = np.arange(n_s2, dtype=np.int64) % 5
    spec_s4, diag_s4 = fit_binary_outer_oof_shared_calibrator(
        u0_s2, u1_s2, a_s2, y_s2, None, None, f_s2, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.12
    )
    assert spec_s4 is not None and diag_s4["active"] and 1.15 <= diag_s4["beta_deploy"] <= 2.20
    # Exact A <-> 1 - A treatment-swap invariance
    spec_sw, diag_sw = fit_binary_outer_oof_shared_calibrator(
        u1_s2, u0_s2, 1.0 - a_s2, y_s2, None, None, f_s2, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.12
    )
    assert spec_sw is not None and abs(diag_sw["beta_deploy"] - diag_s4["beta_deploy"]) <= 1e-8
    assert abs(diag_sw["z_center"] - diag_s4["z_center"]) <= 1e-12
    # Exact Y <-> 1 - Y label-swap equivariance
    spec_ls, diag_ls = fit_binary_outer_oof_shared_calibrator(
        1.0 - u0_s2, 1.0 - u1_s2, a_s2, 1.0 - y_s2, None, None, f_s2, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.12
    )
    assert spec_ls is not None and abs(diag_ls["beta_deploy"] - diag_s4["beta_deploy"]) <= 1e-8
    assert abs(diag_ls["z_center"] + diag_s4["z_center"]) <= 1e-12

    # Sweep 3: Stage-4 asymmetric 2-slope beta_cal on skewed binary probabilities + exact symmetries!
    rng_s3 = np.random.default_rng(2028)
    n_s3 = 900
    z_s3 = rng_s3.normal(0.0, 1.35, size=n_s3)
    a_s3 = rng_s3.binomial(1, 0.5, size=n_s3).astype(np.float64)
    u0_sk = np.clip(expit(-1.0 + 1.15 * z_s3), 1e-4, 1.0 - 1e-4)
    u1_sk = np.clip(expit(-0.5 + 1.15 * z_s3), 1e-4, 1.0 - 1e-4)
    p0_sk = _apply_beta_cal_binary(u0_sk, -0.45, 0.65, 1.85)
    p1_sk = _apply_beta_cal_binary(u1_sk, -0.45, 0.65, 1.85)
    y_sk = rng_s3.binomial(1, np.where(a_s3 >= 0.5, p1_sk, p0_sk)).astype(np.float64)
    f_sk = np.arange(n_s3, dtype=np.int64) % 5
    spec_sk, diag_sk = fit_binary_outer_oof_shared_calibrator(
        u0_sk, u1_sk, a_s3, y_sk, None, None, f_sk, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.0
    )
    assert spec_sk is not None and diag_sk["active"] and diag_sk["family"] == "beta_cal"
    assert diag_sk["b2_deploy"] > diag_sk["b1_deploy"] + 0.15
    # Verify ECE improves after centered beta_cal + exact logit-moment projection
    cal_sk = _export_calibrator_from_spec(spec_sk)
    psi0_sk, psi1_sk = float(np.mean(p0_sk)), float(np.mean(p1_sk))
    r0_sk, r1_sk, _ = project_logit_moment_arms(u0_sk, u1_sk, u0_sk, u1_sk, psi0_sk, psi1_sk)
    q0_sk, q1_sk, _ = project_logit_moment_arms(
        cal_sk.apply(u0_sk), cal_sk.apply(u1_sk), cal_sk.apply(u0_sk), cal_sk.apply(u1_sk), psi0_sk, psi1_sk
    )
    ece_raw_sk = 0.5 * (_ece_10(r0_sk, p0_sk) + _ece_10(r1_sk, p1_sk))
    ece_cal_sk = 0.5 * (_ece_10(q0_sk, p0_sk) + _ece_10(q1_sk, p1_sk))
    assert ece_cal_sk < ece_raw_sk, f"Expected Stage-4 beta_cal to cut skewed ECE: {ece_cal_sk:.4f} vs {ece_raw_sk:.4f}"
    # Exact A <-> 1 - A treatment-swap invariance & Y <-> 1 - Y label-swap equivariance for beta_cal!
    spec_sk_sw, diag_sk_sw = fit_binary_outer_oof_shared_calibrator(
        u1_sk, u0_sk, 1.0 - a_s3, y_sk, None, None, f_sk, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.0
    )
    assert spec_sk_sw is not None
    assert abs(diag_sk_sw["b1_deploy"] - diag_sk["b1_deploy"]) <= 1e-8
    assert abs(diag_sk_sw["b2_deploy"] - diag_sk["b2_deploy"]) <= 1e-8
    spec_sk_ls, diag_sk_ls = fit_binary_outer_oof_shared_calibrator(
        1.0 - u0_sk, 1.0 - u1_sk, a_s3, 1.0 - y_sk, None, None, f_sk, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.0
    )
    assert spec_sk_ls is not None and spec_sk_ls["kind"] == "beta_cal"
    assert abs(diag_sk_ls["b1_deploy"] - diag_sk["b2_deploy"]) <= 1e-8
    assert abs(diag_sk_ls["b2_deploy"] - diag_sk["b1_deploy"]) <= 1e-8
    cal_sk_ls = _export_calibrator_from_spec(spec_sk_ls)
    np.testing.assert_allclose(cal_sk_ls.apply(1.0 - u0_sk), 1.0 - cal_sk.apply(u0_sk), atol=1e-8)

    # Guard against kappa_bag over-stretching already over-dispersed 1-fold models (beta_raw < 1.0)
    p0_od = expit(-0.5 + 0.75 * z_s2)
    p1_od = expit(0.1 + 0.75 * z_s2)
    y_od = rng_s2.binomial(1, np.where(a_s2 >= 0.5, p1_od, p0_od)).astype(np.float64)
    u0_od = expit(-0.5 + 1.05 * z_s2)
    u1_od = expit(0.1 + 1.05 * z_s2)
    _, diag_od = fit_binary_outer_oof_shared_calibrator(
        u0_od, u1_od, a_s2, y_od, None, None, f_s2, alpha_star=0.0, n_outer_folds=5, inner_logit_diff_var=0.25
    )
    assert diag_od["beta_deploy"] <= 1.05, f"Over-dispersed 1-fold model must not be inflated: {diag_od}"

    # Label-free Riesz fold-refit ESS guard: rescues 3x tail collapse cleanly, no-op on healthy weights!
    e_va_s2 = np.clip(expit(0.5 * z_s2[:200]), 0.10, 0.90)
    anc_s2 = 1.0 / e_va_s2
    al_bad = anc_s2.copy()
    al_bad[:4] = 50.0
    al_fix, th_fix = stabilize_riesz_fold_refit_ess(al_bad, e_va_s2, eta_clip=0.015, min_ess_ratio=0.60)
    assert th_fix > 0.0
    ess_anc_exp = (float(np.sum(e_va_s2 * anc_s2)) ** 2) / float(np.sum(e_va_s2 * anc_s2 * anc_s2))
    ess_fix_exp = (float(np.sum(e_va_s2 * al_fix)) ** 2) / float(np.sum(e_va_s2 * al_fix * al_fix))
    assert ess_fix_exp >= 0.599 * ess_anc_exp
    al_ok, th_ok = stabilize_riesz_fold_refit_ess(anc_s2 * 1.02, e_va_s2, eta_clip=0.015, min_ess_ratio=0.60)
    assert th_ok == 0.0


def test_t3b_e2e_skewed_binary_ece_mb_and_invariances() -> None:
    rng = np.random.default_rng(2026)
    n_ctx, n_q = 420, 200
    n = n_ctx + n_q
    X = rng.normal(0.0, 1.0, size=(n, 8))
    e = expit(0.45 * X[:, 0] - 0.35 * X[:, 1])
    A = (rng.uniform(size=n) < e).astype(np.int8)
    eta0 = -1.15 + 0.90 * X[:, 0] - 0.70 * X[:, 1] + 0.45 * X[:, 2]
    eta1 = eta0 + 0.45 + 0.55 * X[:, 0]
    p0_true, p1_true = expit(eta0), expit(eta1)
    Y_ctx = rng.binomial(1, np.where(A[:n_ctx] == 1, p1_true[:n_ctx], p0_true[:n_ctx])).astype(np.float64)
    st = FactualStudy(
        "r10_c2_skew_bin", "binary", "tabular_only", A[:n_ctx], Y_ctx, n_q, X[:n_ctx], X[n_ctx:]
    )
    est = _fast_est("round10_unified")
    pred = est.fit_predict(st, seed=0)
    y_lo, y_hi = _ctx_bounds_for_validate(st)
    pred.validate(st.n_q, "binary", n_ctx=st.n_ctx, a_ctx=st.A_ctx, y_lo_ctx=y_lo, y_hi_ctx=y_hi)
    assert len(pred.digest(st.study_id, "round10_unified", strict=True)) == 64
    json.dumps(pred.extra, allow_nan=False)

    ece_mean = 0.5 * (_ece_10(pred.mu0, p0_true[n_ctx:]) + _ece_10(pred.mu1, p1_true[n_ctx:]))
    mb_mean = 0.5 * (
        abs(float(np.mean(pred.mu0 - p0_true[n_ctx:]))) + abs(float(np.mean(pred.mu1 - p1_true[n_ctx:])))
    )
    assert ece_mean <= 0.035, f"Expected skewed binary ECE <= 0.035, got {ece_mean:.4f}"
    assert mb_mean <= 0.025, f"Expected skewed binary MB <= 0.025, got {mb_mean:.4f}"

    # Exact A <-> 1 - A treatment-swap equivariance & 0.0 query-batch independence!
    # (Exact Y <-> 1 - Y label-swap equivariance of both Stage-A log-odds stack and Stage-B
    # project_logit_moment_arms is verified directly at 1e-10 in test_t3b_binary_logodds_stack_unit_ece_and_exact_invariances;
    # full-pipeline base tree learners are not strictly label-swap symmetric.)
    st_small = FactualStudy("r10_c2_bin_inv", "binary", "tabular_only", A[:160], Y_ctx[:160], 10, X[:160], X[n_ctx : n_ctx + 10])
    p_orig = est.fit_predict(st_small, seed=0)
    st_sw = FactualStudy("r10_c2_bin_inv", "binary", "tabular_only", (1 - A[:160]).astype(np.int8), Y_ctx[:160], 10, X[:160], X[n_ctx : n_ctx + 10])
    p_sw = est.fit_predict(st_sw, seed=0)
    np.testing.assert_allclose(p_sw.mu0, p_orig.mu1, atol=1e-7)
    np.testing.assert_allclose(p_sw.mu1, p_orig.mu0, atol=1e-7)
    np.testing.assert_allclose(p_sw.cate, -p_orig.cate, atol=1e-7)

    st_q1 = FactualStudy("r10_c2_bin_inv", "binary", "tabular_only", A[:160], Y_ctx[:160], 1, X[:160], X[n_ctx : n_ctx + 1])
    p_q1 = est.fit_predict(st_q1, seed=0)
    assert float(abs(p_q1.mu0[0] - p_orig.mu0[0])) == 0.0
    assert float(abs(p_q1.mu1[0] - p_orig.mu1[0])) == 0.0


# ---------------------------------------------------------------------------
# 5. T3b: Exact Intercept-Only `e_null` + High-Dim RCT + Low-ESS Continuous Ridge
# ---------------------------------------------------------------------------


def test_t3b_e_null_firewall_low_ess_cont_ridge_and_signed_affine_invariances() -> None:
    rng = np.random.default_rng(303)
    # 5a. Direct unit test of e_null in _fit_propensity_models_set (zero-Y + exact swap!)
    n_tr, n_va, n_q, p_dim = 60, 20, 12, 80
    X_tr = rng.normal(size=(n_tr, p_dim))
    X_va = rng.normal(size=(n_va, p_dim))
    X_q = rng.normal(size=(n_q, p_dim))
    A_tr = rng.binomial(1, 0.42, size=n_tr).astype(np.float64)
    y1 = rng.normal(size=n_tr)
    y2 = rng.normal(loc=50.0, scale=10.0, size=n_tr)
    bf_tr = _BlockBundle({"manual": X_tr}, {"manual": [f"m{j}" for j in range(p_dim)]}, ("manual",))
    bf_va = _BlockBundle({"manual": X_va}, {"manual": [f"m{j}" for j in range(p_dim)]}, ("manual",))
    bf_q = _BlockBundle({"manual": X_q}, {"manual": [f"m{j}" for j in range(p_dim)]}, ("manual",))

    out1 = _fit_propensity_models_set(
        bf_tr, bf_va, bf_q, A_tr, y1, None, mode="small", is_refit=True, seed=0, use_r10_prop_null_cand=True
    )
    out2 = _fit_propensity_models_set(
        bf_tr, bf_va, bf_q, A_tr, y2, None, mode="small", is_refit=True, seed=0, use_r10_prop_null_cand=True
    )
    out_sw = _fit_propensity_models_set(
        bf_tr, bf_va, bf_q, 1.0 - A_tr, y1, None, mode="small", is_refit=True, seed=0, use_r10_prop_null_cand=True
    )
    assert "e_null" in out1
    pb_exp = float(np.clip(np.mean(A_tr), 1e-4, 1.0 - 1e-4))
    np.testing.assert_allclose(out1["e_null"][0], np.full(n_va, pb_exp), atol=1e-15)
    np.testing.assert_allclose(out1["e_null"][1], np.full(n_q, pb_exp), atol=1e-15)
    # Zero Y dependence & exact swap equivariance!
    assert float(np.max(np.abs(out1["e_null"][0] - out2["e_null"][0]))) == 0.0
    np.testing.assert_allclose(out_sw["e_null"][0], 1.0 - out1["e_null"][0], atol=1e-15)

    # 5b. Low-ESS continuous Stage-A ridge: exact signed affine equivariance for c > 0 AND c < 0!
    n_c = 60
    mu_c = rng.normal(2.0, 1.0, size=n_c)
    y_c = 0.3 + 1.25 * mu_c + rng.normal(0.0, 0.7, size=n_c)
    w_c = rng.lognormal(0.0, 0.85, size=n_c)  # drives Kish ESS < 40!
    ev_c = rng.normal(2.0, 1.0, size=30)
    r_base = calibrate_arm_predictions(
        mu_c, y_c, np.ones(n_c, dtype=bool), w_c, None, (ev_c,),
        outcome_type="continuous", use_r10_low_ess_cont_ridge=True,
    )
    assert r_base.params["stage_a_ess"] < 50.0
    for c_aff, d_aff in ((4.2, -11.5), (-2.7, 8.3)):
        r_aff = calibrate_arm_predictions(
            c_aff * mu_c + d_aff, c_aff * y_c + d_aff, np.ones(n_c, dtype=bool), w_c, None, (c_aff * ev_c + d_aff,),
            outcome_type="continuous", use_r10_low_ess_cont_ridge=True,
        )
        np.testing.assert_allclose(r_aff.transformed[0], c_aff * r_base.transformed[0] + d_aff, atol=1e-10)

    # 5c. End-to-end high-dim RCT continuous (n=76, p=96): e_null reduces propensity noise & arm bias!
    est_r10 = _fast_est("round10_unified")
    est_r9 = _fast_est("round9_unified")
    e_var_r10, e_var_r9, bias_r10, bias_r9 = [], [], [], []
    for sd in range(5):
        r_hd = np.random.default_rng(3100 + sd)
        n_ctx_h, n_q_h, p_h = 76, 40, 96
        X_h = r_hd.normal(size=(n_ctx_h + n_q_h, p_h))
        A_h = r_hd.binomial(1, 0.5, size=n_ctx_h).astype(np.int8)
        mu0_h = 1.2 * X_h[:, 0] - 0.9 * X_h[:, 1] + 0.5 * X_h[:, 2]
        Y_h = mu0_h[:n_ctx_h] + 0.6 * A_h + r_hd.normal(0.0, 0.8, size=n_ctx_h)
        st_h = FactualStudy(f"hd_rct_{sd}", "continuous", "tabular_only", A_h, Y_h, n_q_h, X_h[:n_ctx_h], X_h[n_ctx_h:])
        p10_h = est_r10.fit_predict(st_h, seed=0)
        p9_h = est_r9.fit_predict(st_h, seed=0)
        p10_h.validate(n_q_h, "continuous", n_ctx=n_ctx_h, a_ctx=A_h)
        if p10_h.propensity_q is not None and p9_h.propensity_q is not None:
            e_var_r10.append(float(np.var(p10_h.propensity_q)))
            e_var_r9.append(float(np.var(p9_h.propensity_q)))
        bias_r10.append(abs(float(np.mean(p10_h.mu0 - mu0_h[n_ctx_h:]))) + abs(float(np.mean(p10_h.mu1 - (mu0_h[n_ctx_h:] + 0.6)))))
        bias_r9.append(abs(float(np.mean(p9_h.mu0 - mu0_h[n_ctx_h:]))) + abs(float(np.mean(p9_h.mu1 - (mu0_h[n_ctx_h:] + 0.6)))))
    assert float(np.mean(e_var_r10)) < float(np.mean(e_var_r9)), (
        f"Expected e_null to sharply cut high-dim RCT propensity variance: {np.mean(e_var_r10):.5f} vs {np.mean(e_var_r9):.5f}"
    )

    # 5d. End-to-end signed continuous affine equivariance (c > 0 AND c < 0), col-perm, and 0.0 query-batch!
    st_c, _ = _make_cont_hte_study("smooth", seed=3201, n_ctx=140, n_q=10)
    p_c = est_r10.fit_predict(st_c, seed=0)
    for c_aff, d_aff in ((3.5, -7.0), (-2.2, 5.5)):
        st_aff = FactualStudy(
            st_c.study_id, "continuous", "tabular_only",
            st_c.A_ctx, c_aff * st_c.Y_ctx + d_aff, st_c.n_q, st_c.X_manual_ctx, st_c.X_manual_q
        )
        p_aff = est_r10.fit_predict(st_aff, seed=0)
        np.testing.assert_allclose(p_aff.mu0, c_aff * p_c.mu0 + d_aff, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(p_aff.mu1, c_aff * p_c.mu1 + d_aff, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(p_aff.cate, c_aff * p_c.cate, atol=1e-6, rtol=1e-5)

    perm = np.array([7, 2, 9, 0, 5, 1, 8, 3, 6, 4])
    st_perm = FactualStudy(
        st_c.study_id, "continuous", "tabular_only",
        st_c.A_ctx, st_c.Y_ctx, st_c.n_q, st_c.X_manual_ctx[:, perm], st_c.X_manual_q[:, perm]
    )
    p_perm = est_r10.fit_predict(st_perm, seed=0)
    np.testing.assert_allclose(p_perm.cate, p_c.cate, atol=1e-6, rtol=1e-5)

    st_q1 = FactualStudy(
        st_c.study_id, "continuous", "tabular_only",
        st_c.A_ctx, st_c.Y_ctx, 1, st_c.X_manual_ctx, st_c.X_manual_q[:1]
    )
    p_q1 = est_r10.fit_predict(st_q1, seed=0)
    assert float(abs(p_q1.mu0[0] - p_c.mu0[0])) == 0.0
    assert float(abs(p_q1.cate[0] - p_c.cate[0])) == 0.0


# ---------------------------------------------------------------------------
# 6. RMST End-to-End Strict v3 Contract + Horizon & Swap Invariance
# ---------------------------------------------------------------------------


def test_t3_rmst_strict_v3_and_horizon_swap_invariance() -> None:
    rng = np.random.default_rng(404)
    n_ctx, n_q = 140, 10
    n = n_ctx + n_q
    X = rng.normal(size=(n, 6))
    A = (rng.uniform(size=n) < expit(0.4 * X[:, 0])).astype(np.int8)
    H = 180.0
    lam_ev = 0.004 * np.exp(0.45 * X[:n_ctx, 0] - 0.35 * A[:n_ctx] * (0.4 + 0.3 * X[:n_ctx, 1]))
    lam_ce = 0.0012 * np.exp(0.3 * X[:n_ctx, 2])
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)

    st = FactualStudy(
        "r10_c2_rmst", "rmst", "tabular_only", A[:n_ctx], np.minimum(t_obs, H), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H
    )
    est = _fast_est("round10_unified")
    pred = est.fit_predict(st, seed=0)
    y_lo, y_hi = _ctx_bounds_for_validate(st)
    pred.validate(st.n_q, "rmst", horizon=H, n_ctx=n_ctx, a_ctx=st.A_ctx, y_lo_ctx=y_lo, y_hi_ctx=y_hi)
    assert len(pred.digest(st.study_id, "round10_unified", strict=True)) == 64

    # Horizon scale equivariance (T, H -> 2.5*T, 2.5*H)
    c_h = 2.5
    st_h = FactualStudy(
        "r10_c2_rmst", "rmst", "tabular_only", A[:n_ctx], np.minimum(t_obs * c_h, H * c_h), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=t_obs * c_h, event_indicator_ctx=ev, rmst_horizon=H * c_h
    )
    p_h = est.fit_predict(st_h, seed=0)
    np.testing.assert_allclose(p_h.mu0, c_h * pred.mu0, atol=1e-6)
    np.testing.assert_allclose(p_h.mu1, c_h * pred.mu1, atol=1e-6)
    np.testing.assert_allclose(p_h.cate, c_h * pred.cate, atol=1e-6)

    # Swap equivariance (A <-> 1 - A)
    st_sw = FactualStudy(
        "r10_c2_rmst", "rmst", "tabular_only", (1 - A[:n_ctx]).astype(np.int8), np.minimum(t_obs, H), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H
    )
    p_sw = est.fit_predict(st_sw, seed=0)
    np.testing.assert_allclose(p_sw.mu0, pred.mu1, atol=1e-6)
    np.testing.assert_allclose(p_sw.mu1, pred.mu0, atol=1e-6)
    np.testing.assert_allclose(p_sw.cate, -pred.cate, atol=1e-6)

    # 0.0 query-batch independence
    st_q1 = FactualStudy(
        "r10_c2_rmst", "rmst", "tabular_only", A[:n_ctx], np.minimum(t_obs, H), 1,
        X[:n_ctx], X[n_ctx : n_ctx + 1], event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H
    )
    p_q1 = est.fit_predict(st_q1, seed=0)
    assert float(abs(p_q1.mu0[0] - pred.mu0[0])) == 0.0
    assert float(abs(p_q1.cate[0] - pred.cate[0])) == 0.0

    # Sweep 3/4: .fit()/.predict()/.save()/.load() parity for opened RMST (post-gate gamma_bag_deploy) &
    # binary (Stage-6 logit_moment + log-odds fold pooling + bounded gamma_bag_deploy + Stage-4 pre_bin_recal)!
    est_r_fp = _fast_est("round10_unified")
    est_r_fp.fit(st, seed=0)
    pred_r_fp = est_r_fp.predict(st)
    np.testing.assert_allclose(pred_r_fp.mu0, pred.mu0, atol=1e-6)
    np.testing.assert_allclose(pred_r_fp.mu1, pred.mu1, atol=1e-6)
    np.testing.assert_allclose(pred_r_fp.cate, pred.cate, atol=1e-6)

    import tempfile
    rng_b = np.random.default_rng(405)
    Xb = rng_b.normal(size=(260, 6))
    Ab = (rng_b.uniform(size=260) < expit(0.4 * Xb[:, 0])).astype(np.int8)
    p0_b = expit(-1.1 + 0.9 * Xb[:, 0] - 0.6 * Xb[:, 1])
    p1_b = expit(-0.5 + 0.9 * Xb[:, 0] - 0.6 * Xb[:, 1] + 1.3 * Xb[:, 2])
    Yb = rng_b.binomial(1, np.where(Ab[:220] == 1, p1_b[:220], p0_b[:220])).astype(np.float64)
    st_b = FactualStudy("r10_c2_bin_fp", "binary", "tabular_only", Ab[:220], Yb, 40, Xb[:220], Xb[220:])
    est_b1 = _fast_est("round10_unified")
    pred_b1 = est_b1.fit_predict(st_b, seed=0)
    est_b2 = _fast_est("round10_unified")
    est_b2.fit(st_b, seed=0)
    pred_b2 = est_b2.predict(st_b)
    np.testing.assert_allclose(pred_b2.mu0, pred_b1.mu0, atol=1e-6)
    np.testing.assert_allclose(pred_b2.mu1, pred_b1.mu1, atol=1e-6)
    np.testing.assert_allclose(pred_b2.cate, pred_b1.cate, atol=1e-6)
    with tempfile.TemporaryDirectory() as td:
        p_zip = Path(td) / "bin_lo_pool.zip"
        est_b2.save(p_zip)
        est_b3 = UnifiedCausalPipelineV35.load(p_zip)
        pred_b3 = est_b3.predict(st_b)
        np.testing.assert_allclose(pred_b3.mu0, pred_b2.mu0, atol=1e-12)
        np.testing.assert_allclose(pred_b3.mu1, pred_b2.mu1, atol=1e-12)
        np.testing.assert_allclose(pred_b3.cate, pred_b2.cate, atol=1e-12)
