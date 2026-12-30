"""Standalone synthetic unit tests for Round 10 Track B (T2a, T2b, T2c, T2d, B4).

Covers:
  - B1 / T2a: Strictly D_{-k}-local outcome-adaptive pure-IV exemption before Gate I3
    (pure IV release vs sparse/rotated/2-way/RMST confounded ESS collapse, 0.0 ULP
    zero-leak isolation from TMLE/Riesz/Bounds, exact swap/perm/affine-Y/horizon invariances).
  - B2 / T2b: Localized conditional RMST follow-up wall sensitivity (Dual-Signature
    held-out timing/visit + mortality-invariant reverse log-rank horizon exhaustion)
    achieving high recall on narrow walls and 0% FPR on sparse valid / smooth / heavy-mortality
    RMST controls, strict D_{-k} fold isolation, and exact swap/horizon/query-batch invariance.
  - B3 / T2c: Minimum supported-complement mass floor (>= 0.20) in arbitrate_gate_i3_vs_i4.
  - B3 / T2d: Regularized small-n RMST non-degenerate baseline (n in {32, 44, 56}) with
    strict v3 serialization parity, swap symmetry, and horizon-scale invariance.
  - B4: Schema hardening P2-04F, P2-05F (exact Kantorovich clipped-IPW bound), P2-06F,
    default/round9_unified invariance, and Python 3.13 AST / np.empty hygiene.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline.feasibility import (
    _propensity_outcome_coupling_z,
    arbitrate_gate_i3_vs_i4,
    compute_fold_local_confounder_screened_propensity,
    compute_rb_complement_overlap,
    compute_shape_diagnostics,
    evaluate_postfit_ate_feasibility,
)
from oci.swarm_pipeline.followup_support import (
    fit_fold_local_followup_partitions,
    screen_followup_support,
)
from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
    _min_clipped_ipw_ess_for_share,
)
from oci.swarm_pipeline.stratified_bounds import _sparse_boundary_valid_ci
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _BlockBundle,
    _check_conditional_rmst_support_and_bounds,
    _swap_symmetric_folds,
)


# ---------------------------------------------------------------------------
# Helpers: synthetic studies (100% standalone, zero benchmark imports)
# ---------------------------------------------------------------------------


def _validate_pred(pred: CausalPrediction, study: FactualStudy) -> None:
    pred.validate(
        study.n_q,
        study.outcome_type,
        horizon=study.rmst_horizon,
        n_ctx=study.n_ctx,
        a_ctx=study.A_ctx,
    )


def _digest_v3(pred: CausalPrediction, study: FactualStudy) -> str:
    return pred.digest(study.study_id, "r10_unified", version="v3", strict=True)


def _make_highdim_iv_or_conf_study(
    *,
    n_ctx: int = 84,
    n_q: int = 16,
    p: int = 110,
    seed: int = 101,
    mode: str = "pure_iv",
    outcome_type: str = "continuous",
) -> FactualStudy:
    """Build synthetic high-dim pure-IV or confounded ESS collapse study."""
    rng = np.random.default_rng(seed)
    X_all = rng.normal(0.0, 1.0, size=(n_ctx + n_q, p))
    X_ctx = X_all[:n_ctx]
    X_q = X_all[n_ctx:]

    if mode == "pure_iv":
        # Strong IVs in cols 0..4 drive A strongly (collapsing full IPW ESS);
        # Y depends ONLY on independent prognostic cols 5..7 (zero confounding).
        z_a = 1.9 * (X_ctx[:, 0] + 0.9 * X_ctx[:, 1] - 0.8 * X_ctx[:, 2])
        p_a = np.clip(expit(z_a), 0.005, 0.995)
        A = rng.binomial(1, p_a).astype(np.int64)
        mu0 = 1.2 * X_ctx[:, 5] - 0.9 * X_ctx[:, 6] + 0.6 * X_ctx[:, 7]
        tau = 1.0
    elif mode == "sparse_conf":
        # True sparse confounder in cols 0..2 drives BOTH A and Y strongly.
        z_c = 1.9 * (X_ctx[:, 0] + 0.9 * X_ctx[:, 1] - 0.8 * X_ctx[:, 2])
        p_a = np.clip(expit(z_c), 0.005, 0.995)
        A = rng.binomial(1, p_a).astype(np.int64)
        mu0 = 1.5 * z_c
        tau = 0.8
    elif mode == "rotated_dense_conf":
        # Orthogonal rotation Q in O(p) smears a strong 1D confounder across ALL p coords
        # so no single coordinate clears marginal screening -> caught by O(p)-invariant ridge!
        H_rand = rng.normal(0.0, 1.0, size=(p, p))
        Q, _ = np.linalg.qr(H_rand)
        X_rot = X_all @ Q
        X_ctx = X_rot[:n_ctx]
        X_q = X_rot[n_ctx:]
        # True latent confounder is along Q^T u where u = ones(p)/sqrt(p) -> X_rot @ (Q^T u) = X_all @ u
        u_dir = np.ones(p, dtype=np.float64) / math.sqrt(float(p))
        z_c = 3.2 * (X_all[:n_ctx] @ u_dir)
        p_a = np.clip(expit(z_c), 0.005, 0.995)
        A = rng.binomial(1, p_a).astype(np.int64)
        mu0 = 2.0 * z_c
        tau = 0.5
    elif mode == "two_way_conf":
        # Zero-marginal 2-way interaction confounder X0 * X1 drives BOTH A and Y!
        z_inter = 2.6 * (X_ctx[:, 0] * X_ctx[:, 1])
        p_a = np.clip(expit(z_inter), 0.005, 0.995)
        A = rng.binomial(1, p_a).astype(np.int64)
        mu0 = 1.8 * (X_ctx[:, 0] * X_ctx[:, 1])
        tau = 0.6
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    # Guarantee both arms have sufficient count for cross-fitting
    if int(np.sum(A == 0)) < 12 or int(np.sum(A == 1)) < 12:
        med = float(np.median(p_a))
        A = (p_a >= med).astype(np.int64)

    if outcome_type == "continuous":
        Y = mu0 + tau * A + rng.normal(0.0, 0.5, size=n_ctx)
        return FactualStudy(
            study_id=f"synth_t2a_{mode}_{seed}",
            modality="tabular_only",
            outcome_type="continuous",
            X_manual_ctx=X_ctx,
            A_ctx=A,
            Y_ctx=Y,
            n_q=n_q,
            X_manual_q=X_q,
        )
    if outcome_type == "rmst":
        H = 365.0
        rate_ev = np.exp(-0.5 + 0.45 * np.clip(mu0, -3.0, 3.0) - 0.25 * A)
        t_ev = rng.exponential(scale=1.0 / rate_ev) * H
        t_ce = rng.uniform(0.35 * H, 2.2 * H, size=n_ctx)
        t_obs = np.minimum(np.minimum(t_ev, t_ce), H)
        ev = ((t_ev <= t_ce) & (t_ev < H)).astype(np.int8)
        return FactualStudy(
            study_id=f"synth_t2a_rmst_{mode}_{seed}",
            modality="tabular_only",
            outcome_type="rmst",
            X_manual_ctx=X_ctx,
            A_ctx=A,
            Y_ctx=t_obs,
            n_q=n_q,
            event_time_ctx=t_obs,
            event_indicator_ctx=ev,
            rmst_horizon=H,
            X_manual_q=X_q,
        )
    raise ValueError(f"Unsupported outcome_type {outcome_type!r}")


def _make_rmst_followup_study(
    *,
    n_ctx: int = 400,
    n_q: int = 24,
    seed: int = 7,
    scenario: str = "narrow_late_wall",
    horizon: float = 365.0,
    with_notes: bool = False,
) -> tuple[FactualStudy, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic RMST study for T2b follow-up wall recall and FPR testing."""
    rng = np.random.default_rng(seed)
    X_all = rng.normal(0.0, 1.0, size=(n_ctx + n_q, 8))
    X_ctx, X_q = X_all[:n_ctx], X_all[n_ctx:]
    A = rng.binomial(1, 0.5, size=n_ctx).astype(np.int64)
    # Balance arms cleanly
    if abs(int(np.sum(A == 1)) - n_ctx // 2) > n_ctx // 8:
        A = (np.arange(n_ctx) % 2).astype(np.int64)
        rng.shuffle(A)

    histories_ctx: list[PatientHistory] | None = None
    histories_q: list[PatientHistory] | None = None
    if with_notes:
        # Multimodal conjunction wall: X[:, 0] > 0.45 AND phrase "transfer_site_b"
        flag_all = rng.uniform(0.0, 1.0, size=n_ctx + n_q) < 0.42
        histories_ctx = []
        histories_q = []
        for i in range(n_ctx + n_q):
            txt = (
                "Baseline clinic assessment completed. Patient enrolled at transfer_site_b registry."
                if flag_all[i]
                else "Baseline clinic assessment completed. Patient enrolled at central_site_a registry."
            )
            h = PatientHistory(notes=(PatientNote(day=-5.0, note_type="progress", text=txt),))
            if i < n_ctx:
                histories_ctx.append(h)
            else:
                histories_q.append(h)
        wall_mask = (X_ctx[:, 0] > 0.35) & flag_all[:n_ctx]
    else:
        # ~15% narrow subgroup in arm 1 (or both arms)
        wall_mask = X_ctx[:, 0] > 1.036  # P(Z > 1.036) ~= 0.15

    # Default moderate mortality: S(H) ~ 0.65-0.75
    rate_ev = np.exp(-1.1 + 0.35 * X_ctx[:, 1] - 0.15 * A)
    if scenario == "heavy_early_mortality_null":
        # Strong differential mortality S(v | wall_mask) ~ 0.22 vs ~ 0.80 in complement,
        # while censoring is 100% independent of X (G(H) ~ 0.35)!
        rate_ev = np.where(wall_mask, 1.85, 0.28)
        t_ev_norm = rng.exponential(scale=1.0 / rate_ev)
        t_ce_norm = rng.exponential(scale=1.0 / 1.05, size=n_ctx)
    elif scenario == "sparse_indep_null":
        # Independent sparse censoring G(H) ~ 0.25
        t_ev_norm = rng.exponential(scale=1.0 / rate_ev)
        t_ce_norm = rng.exponential(scale=1.0 / 1.38, size=n_ctx)
    elif scenario == "smooth_cov_dep_null":
        # Smooth covariate-dependent censoring with G(H | X) in [0.18, 0.65] everywhere (NO wall!)
        t_ev_norm = rng.exponential(scale=1.0 / rate_ev)
        # Censor hazard in [0.43, 1.65] -> G(1.0 | X) = exp(-lam_c) in [0.19, 0.65]
        lam_c = 0.43 + 1.22 * expit(1.1 * X_ctx[:, 0])
        t_ce_norm = rng.exponential(scale=1.0 / lam_c)
    elif scenario == "hard_smooth_cov_dep_null":
        # Extreme smooth covariate-dependent censoring with G(H | X) in [0.18, 0.85] everywhere (NO wall!)
        t_ev_norm = rng.exponential(scale=1.0 / rate_ev)
        lam_c = 0.16 + 1.55 * expit(1.5 * X_ctx[:, 0])
        t_ce_norm = rng.exponential(scale=1.0 / lam_c)
    elif scenario == "narrow_late_wall":
        # Narrow 15% wall in arm 1 with late administrative cutoff in [0.76, 0.84] + 15% background censoring
        t_ev_norm = rng.exponential(scale=1.0 / rate_ev)
        t_ce_bg = rng.exponential(scale=1.0 / 0.28, size=n_ctx)
        wall_cutoff = rng.uniform(0.76, 0.84, size=n_ctx)
        in_wall_arm = wall_mask & (A == 1)
        t_ce_norm = np.where(in_wall_arm, np.minimum(t_ce_bg, wall_cutoff), t_ce_bg)
    elif scenario == "narrow_gradual_ramp_wall":
        # Narrow 16% wall in arm 1 where censoring spreads smoothly over [0.25, 0.84]
        # (so (T/v)^4 KS Sig1 is weak, exercising Sig2 reverse log-rank + horizon exhaustion!)
        wall_mask = X_ctx[:, 0] > 0.98  # ~16.4% mass
        t_ev_norm = rng.exponential(scale=1.0 / (0.35 * np.ones(n_ctx)))
        t_ce_bg = rng.exponential(scale=1.0 / 0.25, size=n_ctx)
        wall_ramp = rng.uniform(0.25, 0.84, size=n_ctx)
        in_wall_arm = wall_mask & (A == 1)
        t_ce_norm = np.where(in_wall_arm, np.minimum(t_ce_bg, wall_ramp), t_ce_bg)
    elif scenario == "multimodal_conjunction_wall":
        assert with_notes
        t_ev_norm = rng.exponential(scale=1.0 / (0.35 * np.ones(n_ctx)))
        t_ce_bg = rng.exponential(scale=1.0 / 0.25, size=n_ctx)
        wall_cutoff = rng.uniform(0.72, 0.83, size=n_ctx)
        in_wall_arm = wall_mask & (A == 1)
        t_ce_norm = np.where(in_wall_arm, np.minimum(t_ce_bg, wall_cutoff), t_ce_bg)
    else:
        raise ValueError(f"Unknown scenario {scenario!r}")

    t_norm = np.minimum(np.minimum(t_ev_norm, t_ce_norm), 1.0)
    ev = ((t_ev_norm <= t_ce_norm) & (t_ev_norm < 1.0)).astype(np.int8)
    t_obs = t_norm * float(horizon)
    study = FactualStudy(
        study_id=f"synth_t2b_{scenario}_{seed}",
        modality=("multimodal" if with_notes else "tabular_only"),
        outcome_type="rmst",
        X_manual_ctx=X_ctx,
        A_ctx=A,
        Y_ctx=t_obs,
        n_q=n_q,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=float(horizon),
        X_manual_q=X_q,
        histories_ctx=tuple(histories_ctx) if histories_ctx is not None else None,
        histories_q=tuple(histories_q) if histories_q is not None else None,
    )
    return study, A, t_norm, ev, wall_mask


def _make_small_n_rmst_study(
    *,
    n_ctx: int = 36,
    n_q: int = 12,
    p: int = 6,
    seed: int = 31,
    horizon: float = 365.0,
    cens_rate: float = 0.25,
    constant_x: bool = False,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    if constant_x:
        X_ctx = np.ones((n_ctx, p), dtype=np.float64)
        X_q = np.ones((n_q, p), dtype=np.float64)
    else:
        X_ctx = rng.normal(0.0, 1.0, size=(n_ctx, p))
        X_q = rng.normal(0.0, 1.0, size=(n_q, p))
    A = np.zeros(n_ctx, dtype=np.int64)
    A[n_ctx // 2 :] = 1
    rng.shuffle(A)
    eta = 0.9 * X_ctx[:, 0] - 0.7 * X_ctx[:, 1] - 0.3 * A
    rate_ev = np.exp(-0.25 + np.clip(eta, -2.5, 2.5))
    t_ev = rng.exponential(scale=1.0 / rate_ev) * float(horizon)
    if cens_rate > 0.0:
        t_ce = rng.exponential(scale=float(horizon) / max(cens_rate, 1e-3), size=n_ctx)
    else:
        t_ce = np.full(n_ctx, 10.0 * float(horizon), dtype=np.float64)
    t_obs = np.minimum(np.minimum(t_ev, t_ce), float(horizon))
    ev = ((t_ev <= t_ce) & (t_ev < float(horizon))).astype(np.int8)
    # Ensure marginal support at horizon H is healthy for both arms (>= 6 at risk at H)
    for arm_v in (0, 1):
        idx_a = np.flatnonzero(A == arm_v)
        n_at_h = int(np.sum(t_obs[idx_a] >= float(horizon) - 1e-9))
        if n_at_h < 6:
            need = 6 - n_at_h
            cand = idx_a[np.argsort(-t_obs[idx_a])]
            for r in cand[:need]:
                t_obs[r] = float(horizon)
                ev[r] = 0
    return FactualStudy(
        study_id=f"synth_t2d_n{n_ctx}_{seed}",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=X_ctx,
        A_ctx=A,
        Y_ctx=t_obs,
        n_q=n_q,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=float(horizon),
        X_manual_q=X_q,
    )


def _build_valid_r9_regime_b_prediction(
    *,
    n_rep: int = 40,
    ess_arm0: float = 40.0,
    ess_arm1: float = 40.0,
    max_share_arm0: float = 0.05,
    max_share_arm1: float = 0.05,
) -> tuple[FactualStudy, CausalPrediction]:
    """Build a physically valid strict-v3 Regime B binary prediction (n_ctx = 4*n_rep, n0=n1=2*n_rep, K=2).

    Default n_rep=40 gives n_ctx=160, n0=80, n1=80, and exact n_tr_arm=40 per fold — matching
    BOTH Astra #2f counterexamples: (n=80, ESS=2.0, m=0.5) AND (n_unsup_arm_tr=41 on n_tr_arm=40)!
    """
    n_ctx = 4 * n_rep
    n_arm = 2 * n_rep
    n_tr_arm = n_rep
    n_q = 2
    rng = np.random.default_rng(2026)
    X_ctx = rng.normal(0.0, 1.0, size=(n_ctx, 4))
    X_q = rng.normal(0.0, 1.0, size=(n_q, 4))
    a_int = np.array([i % 2 for i in range(n_ctx)], dtype=np.int64)
    y_bin = rng.binomial(1, 0.5, size=n_ctx).astype(np.float64)
    study = FactualStudy(
        study_id=f"b4_schema_fixture_n{n_ctx}",
        modality="tabular_only",
        outcome_type="binary",
        X_manual_ctx=X_ctx,
        A_ctx=a_int,
        Y_ctx=y_bin,
        n_q=n_q,
        X_manual_q=X_q,
    )
    cfolds_arr = _swap_symmetric_folds(a_int, 2, seed=17)
    cfolds = cfolds_arr.astype(int).tolist()
    m0_sup = [cf == 0 for cf in cfolds]
    m1_sup = [True] * n_ctx
    g_s0l = [0.25 if sup else 0.0 for sup in m0_sup]
    g_s0h = [0.25 if sup else 1.0 for sup in m0_sup]
    g_s1l = [0.5] * n_ctx
    g_s1h = [0.5] * n_ctx
    g_tw0 = [2.0 if sup else 0.0 for sup in m0_sup]
    g_tw1 = [2.0] * n_ctx
    v3_cl, v3_ch, v3_sl, v3_sh = _sparse_boundary_valid_ci(
        np.array(g_s1l) - np.array(g_s0h),
        np.array(g_s1h) - np.array(g_s0l),
        n_eff=float(n_tr_arm),
        h_scale=1.0,
        alpha=0.05,
    )

    def _tr(n_s: int, n_u: int, ess_r: float, f_e: float, wall: bool, g_fail: bool) -> dict[str, Any]:
        return {
            "n_sup_tr": int(n_s), "ess_rb_tr": float(ess_r), "f_ext_tr": float(f_e), "km_g_h_tr": None,
            "has_residual_wall_tr": bool(wall), "global_arm_failed_tr": bool(g_fail),
            "n_unsup_arm_tr": int(n_u), "ess_unsup_tr": None, "t_pool_tr": None,
            "min_elig_t_raw_tr": None, "t_fb_tr": None, "min_t_max_tr": None,
            "all_full_demoted_tr": False, "case_ua_eligible_tr": False,
        }

    diag_base: dict[str, Any] = {
        "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None,
        "outcome_arm1_weights": None, "cate_weights": None, "riesz_weights_arm0": None,
        "riesz_weights_arm1": None, "neural_text_active": False, "neural_numeric_active": False,
        "n_text_num_neural_cols_mean": 0.0, "sentence_nystrom_active": False,
        "balance_max_smd": 0.5, "propensity_clip_rate": 0.25, "riesz_ess_arm0": None,
        "riesz_ess_arm1": None, "riesz_balance_residual_arm0": None, "riesz_balance_residual_arm1": None,
        "riesz_sum_inv_median_dev": None, "riesz_sum_inv_max_dev": None,
        "nu_ipw": None, "ess_ate_harmonic_diag": None, "query_positivity_supported": None,
        "followup_unsupported_query_mask": None, "rmst_support_lrt_diag": None,
        "unassessed_small_cell_warning": None, "neural_mil_active": False,
        "neural_mil_requested_mode": None, "neural_mil_mode": None,
        "neural_mil_integration_mode": None, "neural_mil_inner_folds": None,
        "neural_mil_sl_active_folds": None, "neural_mil_effective_unfreeze_layers": None,
        "neural_mil_n_features": None, "neural_mil_dina_accepted_folds": None,
        "neural_mil_dina_accepted_fits": None, "neural_mil_dina_total_fits": None,
        "neural_mil_weights_sha256": None, "neural_mil_tokenizer_sha256": None,
        "mil_weight_summary": {
            "prop_mil_weight": None, "prop_stack_eligible": False,
            "arm0_mil_weight": None, "arm0_stack_eligible": False,
            "arm1_mil_weight": None, "arm1_stack_eligible": False,
            "cate_mil_weight": None, "cate_stack_eligible": False,
        },
        "n_num_km_clusters_mean": None, "num_km_anisotropy_centering_applied": None,
        "num_km_eff_sim_threshold": None, "num_km_eff_seed_stop_sim": None, "num_km_eff_merge_sim": None,
    }
    feas_metrics: dict[str, Any] = {
        "n_ctx": n_ctx, "n0": n_arm, "n1": n_arm, "d_manual_varying": 4,
        "effective_rank": 4.0, "p_eff_over_n_min": 4.0 / float(n_arm), "wide_screen_reduced": False,
        "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
        "ess_arm0": float(ess_arm0), "ess_arm1": float(ess_arm1),
        "ess_ratio_arm0": float(ess_arm0) / float(n_arm),
        "ess_ratio_arm1": float(ess_arm1) / float(n_arm),
        "ess_raw_loo1_arm0": float(max(1.05, ess_arm0 - 1.0)),
        "ess_raw_loo1_arm1": float(max(1.05, ess_arm1 - 1.0)),
        "ess_raw_loo1_ratio_arm0": float(max(1.05, ess_arm0 - 1.0)) / float(max(n_arm - 1, 1)),
        "ess_raw_loo1_ratio_arm1": float(max(1.05, ess_arm1 - 1.0)) / float(max(n_arm - 1, 1)),
        "ess_rmst_arm0": None, "ess_rmst_arm1": None,
        "max_weight_share_arm0": float(max_share_arm0),
        "max_weight_share_arm1": float(max_share_arm1),
        "n_eff_cate_overlap": float(n_tr_arm),
        "cate_mdes_oracle_1dof_lb": 0.25,
        "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.125,
        "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.125,
    }
    id_bounds: dict[str, Any] = {
        "regime": "B", "n_folds_effective": 2, "fold_split_seed_effective": 17,
        "manski_ate_bound": [-0.5, 0.5], "manski_ate_ci_bound": [-0.625, 0.625],
        "stratified_ate_bound": [-0.125, 0.375], "stratified_ate_ci_bound": [v3_cl, v3_ch],
        "identified_set_ci_bound": [v3_sl, v3_sh], "ate_bound_low": -0.125, "ate_bound_high": 0.375,
        "bound_width_manski": 1.0, "bound_width_stratified": 0.5, "bound_width_ci": v3_ch - v3_cl,
        "width_reduction_vs_manski": 0.5, "pre_fallback_ate_bound": [-0.125, 0.375],
        "pre_fallback_arm0_bound": [0.125, 0.625], "pre_fallback_arm1_bound": [0.5, 0.5],
        "tier1_ub_ate_bound": None,
        "ctx_arm0_score_lo": g_s0l, "ctx_arm0_score_hi": g_s0h,
        "ctx_arm1_score_lo": g_s1l, "ctx_arm1_score_hi": g_s1h,
        "ctx_tier1_ub_arm0_score_lo": None, "ctx_tier1_ub_arm0_score_hi": None,
        "ctx_tier1_ub_arm1_score_lo": None, "ctx_tier1_ub_arm1_score_hi": None,
        "ctx_targ_weights_arm0": g_tw0, "ctx_targ_weights_arm1": g_tw1,
        "ctx_row_t_max_arm0": None, "ctx_row_t_max_arm1": None,
        "ctx_row_horizon_class_arm0": None, "ctx_row_horizon_class_arm1": None,
        "supported_mass_arm0": 0.5, "supported_mass_arm1": 1.0,
        "ctx_supported_mask_arm0": m0_sup, "ctx_supported_mask_arm1": m1_sup,
        "ctx_fold_ids": cfolds, "fold_arm_supported_counts": [[n_arm, n_arm], [0, n_arm]],
        "fold_demoted_arms": [[False, False], [True, False]],
        "fold_arm_tr_support_metrics": [
            [_tr(n_tr_arm, 0, 0.85, 0.0, False, False), _tr(n_tr_arm, 0, 0.875, 0.0, False, False)],
            [_tr(0, n_tr_arm, 0.0, 1.0, True, True), _tr(n_tr_arm, 0, 0.875, 0.0, False, False)],
        ],
        "crossover_fallback": False, "degenerate_fallback": False,
        "stratified_assumptions": "regime_b: conditional_exchangeability_on_S_only",
        "overlap_ate_estimate": 0.0, "overlap_ate_se": 0.125, "overlap_population_mass": 0.5,
    }
    extra: dict[str, Any] = {
        **diag_base,
        "abstained": True, "point_estimate_withheld": True, "abstention_reason": "treatment_positivity_violation",
        "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
        "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
        "query_structural_supported": [True, False], "warnings": ["low_ess_warning"],
        "ate_bound_low": -0.125, "ate_bound_high": 0.375, "manski_ate_bound": [-0.5, 0.5],
        "feasibility": {
            "empirical_support_status": "empirical_overlap_violation", "ate_feasible": False,
            "ate_abstained": True, "ate_abstention_reasons": ["treatment_positivity_violation"],
            "ate_warnings": ["low_ess_warning"], "cate_feasible": False, "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained", "cate_warnings": [], "metrics": feas_metrics,
        },
        "identification_bounds": id_bounds,
        "capture_state_shift": {
            "per_stream": {
                s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
            },
            "unseen_modality_capture_query_mask": [False, True],
            "unseen_joint_pattern_query_mask": [False, True],
            "any_unseen_query_capture_state": True, "cohort_shift_warning": False,
        },
    }
    pred = CausalPrediction(
        mu0=np.full(n_q, np.nan, dtype=np.float64),
        mu1=np.full(n_q, np.nan, dtype=np.float64),
        cate=np.full(n_q, np.nan, dtype=np.float64),
        ate=float("nan"),
        ate_se=float("nan"),
        ate_ci_low=float("nan"),
        ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.25], dtype=np.float64),
        extra=extra,
    )
    return study, pred


# ---------------------------------------------------------------------------
# 1. Track B1 (T2a): Outcome-Adaptive Pure-IV Exemption Before Gate I3
# ---------------------------------------------------------------------------


def test_t2a_pure_iv_exempted_while_all_confounded_traps_abstain():
    """Pure strong IV exempts Gate I3 while sparse/rotated/2-way/RMST confounded collapses abstain 100%."""
    # Construct collapsed full propensity e_oof_raw (simulating strong IV / strong confounder)
    # 1. Pure strong IV (n=84, p=110)
    st_iv = _make_highdim_iv_or_conf_study(n_ctx=84, p=110, seed=11, mode="pure_iv")
    a_iv = np.asarray(st_iv.A_ctx, dtype=np.int64)
    y_iv = np.asarray(st_iv.Y_ctx, dtype=np.float64)
    folds_iv = _swap_symmetric_folds(a_iv, 5, seed=28)
    # Extreme raw propensity driven by the pure IVs (col 0..2) -> low IPW ESS (~4-6)
    z_iv_raw = 2.4 * (st_iv.X_manual_ctx[:, 0] + 0.9 * st_iv.X_manual_ctx[:, 1] - 0.8 * st_iv.X_manual_ctx[:, 2])
    e_raw_iv = np.clip(expit(z_iv_raw), 0.005, 0.995)
    e_clip_iv = np.clip(e_raw_iv, 0.025, 0.975)
    sh_iv = compute_shape_diagnostics(st_iv.X_manual_ctx, a_iv, y_iv, outcome_type="continuous")

    # Legacy Gate I3 abstains on collapsed IPW ESS
    pf_r9 = evaluate_postfit_ate_feasibility(
        a_int=a_iv,
        outcome_type="continuous",
        e_oof=e_clip_iv,
        e_oof_raw=e_raw_iv,
        alpha0_oof=None,
        alpha1_oof=None,
        eta_clip=0.025,
        shape_diag=sh_iv,
        wide_screen_reduced=False,
        prop_auroc=0.92,
        clip_rate=float(np.mean((e_raw_iv <= 0.025) | (e_raw_iv >= 0.975))),
        max_smd=0.28,
        rbf_mmd2_z=0.5,
        outcome_oof_skill=0.35,
        X_bal_ctx=st_iv.X_manual_ctx,
        use_r10_iv_gate_i3=False,
    )
    assert pf_r9.ate_abstained and "collapsed_ess_infeasible" in pf_r9.ate_abstention_reasons

    # R10 Gate I3 computes fold-local confounder-screened propensity and exempts the pure IV!
    meta_iv = compute_fold_local_confounder_screened_propensity(
        a_int=a_iv, y_raw=y_iv, folds=folds_iv, X_ctx=st_iv.X_manual_ctx, outcome_type="continuous"
    )
    e_conf_iv = meta_iv["e_conf_oof"]
    pf_r10 = evaluate_postfit_ate_feasibility(
        a_int=a_iv,
        outcome_type="continuous",
        e_oof=e_clip_iv,
        e_oof_raw=e_raw_iv,
        alpha0_oof=None,
        alpha1_oof=None,
        eta_clip=0.025,
        shape_diag=sh_iv,
        wide_screen_reduced=False,
        prop_auroc=0.92,
        clip_rate=float(np.mean((e_raw_iv <= 0.025) | (e_raw_iv >= 0.975))),
        max_smd=0.28,
        rbf_mmd2_z=0.5,
        outcome_oof_skill=0.35,
        X_bal_ctx=st_iv.X_manual_ctx,
        e_conf_oof=e_conf_iv,
        y_raw=y_iv,
        use_r10_iv_gate_i3=True,
    )
    assert not pf_r10.ate_abstained, f"Pure IV falsely abstained: {pf_r10.ate_abstention_reasons}, metrics={pf_r10.metrics}"
    assert "pure_iv_ess_warning" in pf_r10.ate_warnings
    assert pf_r10.metrics["pure_iv_exempted"] is True
    assert float(pf_r10.metrics["ess_conf_arm0"]) > 15.0
    assert float(pf_r10.metrics["ess_conf_arm1"]) > 15.0

    # 2. All 4 true confounded ESS collapses MUST STILL trigger collapsed_ess_infeasible (100%!)
    for mode, ot, sd in (
        ("sparse_conf", "continuous", 21),
        ("rotated_dense_conf", "continuous", 22),
        ("two_way_conf", "continuous", 23),
        ("sparse_conf", "rmst", 24),
    ):
        st_c = _make_highdim_iv_or_conf_study(n_ctx=96, p=90, seed=sd, mode=mode, outcome_type=ot)
        a_c = np.asarray(st_c.A_ctx, dtype=np.int64)
        y_c = np.asarray(st_c.Y_ctx, dtype=np.float64)
        t_nc = None if ot != "rmst" else np.asarray(st_c.event_time_ctx, dtype=np.float64) / float(st_c.rmst_horizon)
        ev_c = None if ot != "rmst" else np.asarray(st_c.event_indicator_ctx, dtype=np.int8)
        folds_c = _swap_symmetric_folds(a_c, 5, seed=37 + sd)
        # Simulated extreme raw propensity aligned with the true propensity direction
        e_conf_c = compute_fold_local_confounder_screened_propensity(
            a_int=a_c, y_raw=y_c, folds=folds_c, X_ctx=st_c.X_manual_ctx,
            outcome_type=ot, t_norm_ctx=t_nc, ev_ctx=ev_c,
        )["e_conf_oof"]
        # Construct severe confounded raw propensity causing genuine ESS collapse (ess_raw < 10)
        # while maintaining strong alignment with the true confounding direction!
        if mode == "sparse_conf":
            z_true = 2.4 * (st_c.X_manual_ctx[:, 0] + 0.9 * st_c.X_manual_ctx[:, 1] - 0.8 * st_c.X_manual_ctx[:, 2])
        elif mode == "rotated_dense_conf":
            yc_std = (y_c - float(np.mean(y_c))) / max(float(np.std(y_c)), 1e-8)
            z_true = 2.6 * yc_std
        else:
            z_true = 2.8 * (st_c.X_manual_ctx[:, 0] * st_c.X_manual_ctx[:, 1])
        # Push a few opposite-arm overlap rows into the extreme tail (matching real ESS collapse!)
        e_raw_c = np.clip(expit(z_true), 0.005, 0.995)
        for arm_v in (0, 1):
            idx_a = np.flatnonzero(a_c == arm_v)
            # Pick the 3 most extreme-tail rows in this arm (highest e for arm 0, lowest e for arm 1)
            ord_tail = idx_a[np.argsort(-e_raw_c[idx_a] if arm_v == 0 else e_raw_c[idx_a])]
            e_raw_c[ord_tail[:3]] = 0.992 if arm_v == 0 else 0.008
        e_clip_c = np.clip(e_raw_c, 0.025, 0.975)
        sh_c = compute_shape_diagnostics(
            st_c.X_manual_ctx, a_c, y_c, outcome_type=ot, t_norm_ctx=t_nc, ev_ctx=ev_c
        )
        pf_c = evaluate_postfit_ate_feasibility(
            a_int=a_c,
            outcome_type=ot,
            e_oof=e_clip_c,
            e_oof_raw=e_raw_c,
            alpha0_oof=None,
            alpha1_oof=None,
            eta_clip=0.025,
            shape_diag=sh_c,
            wide_screen_reduced=False,
            prop_auroc=0.93,
            clip_rate=float(np.mean((e_raw_c <= 0.025) | (e_raw_c >= 0.975))),
            max_smd=0.35,
            rbf_mmd2_z=0.5,
            outcome_oof_skill=0.40,
            t_norm_ctx=t_nc,
            ev_ctx=ev_c,
            X_bal_ctx=st_c.X_manual_ctx,
            e_conf_oof=e_conf_c,
            y_raw=y_c,
            use_r10_iv_gate_i3=True,
        )
        assert pf_c.ate_abstained and "collapsed_ess_infeasible" in pf_c.ate_abstention_reasons, (
            f"Confounded ESS collapse ({mode}, {ot}) escaped Gate I3! metrics={pf_c.metrics}"
        )


def test_t2a_invariances_swap_perm_affine_horizon():
    """Exact A<->1-A swap, column permutation, affine-Y (c>0 and c<0), and RMST horizon invariance."""
    st = _make_highdim_iv_or_conf_study(n_ctx=80, p=36, seed=41, mode="sparse_conf", outcome_type="continuous")
    X = st.X_manual_ctx
    a = np.asarray(st.A_ctx, dtype=np.int64)
    y = np.asarray(st.Y_ctx, dtype=np.float64)
    folds = _swap_symmetric_folds(a, 5, seed=17)
    e_raw = np.clip(expit(1.5 * X[:, 0]), 0.01, 0.99)

    e0 = compute_fold_local_confounder_screened_propensity(
        a_int=a, y_raw=y, folds=folds, X_ctx=X, outcome_type="continuous"
    )["e_conf_oof"]
    z0 = _propensity_outcome_coupling_z(e_raw, a, y, outcome_type="continuous")

    # 1. Treatment swap A <-> 1 - A
    a_sw = 1 - a
    folds_sw = _swap_symmetric_folds(a_sw, 5, seed=17)
    e_sw = compute_fold_local_confounder_screened_propensity(
        a_int=a_sw, y_raw=y, folds=folds_sw, X_ctx=X, outcome_type="continuous"
    )["e_conf_oof"]
    z_sw = _propensity_outcome_coupling_z(1.0 - e_raw, a_sw, y, outcome_type="continuous")
    assert float(np.max(np.abs(e_sw - (1.0 - e0)))) < 1e-9
    assert abs(z_sw - z0) < 1e-10

    # 2. Column permutation
    perm = np.random.default_rng(99).permutation(X.shape[1])
    e_perm = compute_fold_local_confounder_screened_propensity(
        a_int=a, y_raw=y, folds=folds, X_ctx=X[:, perm], outcome_type="continuous"
    )["e_conf_oof"]
    assert float(np.max(np.abs(e_perm - e0))) < 1e-9

    # 3. Affine-Y (both c > 0 and c < 0)
    for c_scale, d_shift in ((3.7, -12.4), (-2.5, 9.0)):
        y_aff = c_scale * y + d_shift
        e_aff = compute_fold_local_confounder_screened_propensity(
            a_int=a, y_raw=y_aff, folds=folds, X_ctx=X, outcome_type="continuous"
        )["e_conf_oof"]
        z_aff = _propensity_outcome_coupling_z(e_raw, a, y_aff, outcome_type="continuous")
        assert float(np.max(np.abs(e_aff - e0))) < 1e-9
        assert abs(z_aff - z0) < 1e-10

    # 4. RMST horizon scale invariance
    st_r = _make_highdim_iv_or_conf_study(n_ctx=80, p=24, seed=42, mode="sparse_conf", outcome_type="rmst")
    a_r = np.asarray(st_r.A_ctx, dtype=np.int64)
    folds_r = _swap_symmetric_folds(a_r, 5, seed=17)
    t_n1 = np.asarray(st_r.event_time_ctx, dtype=np.float64) / float(st_r.rmst_horizon)
    t_n2 = (5.0 * np.asarray(st_r.event_time_ctx, dtype=np.float64)) / (5.0 * float(st_r.rmst_horizon))
    ev_r = np.asarray(st_r.event_indicator_ctx, dtype=np.int8)
    er1 = compute_fold_local_confounder_screened_propensity(
        a_int=a_r, y_raw=st_r.Y_ctx, folds=folds_r, X_ctx=st_r.X_manual_ctx,
        outcome_type="rmst", t_norm_ctx=t_n1, ev_ctx=ev_r,
    )["e_conf_oof"]
    er2 = compute_fold_local_confounder_screened_propensity(
        a_int=a_r, y_raw=5.0 * st_r.Y_ctx, folds=folds_r, X_ctx=st_r.X_manual_ctx,
        outcome_type="rmst", t_norm_ctx=t_n2, ev_ctx=ev_r,
    )["e_conf_oof"]
    assert np.array_equal(er1, er2)


def test_t2a_zero_ulp_diagnostic_isolation_end_to_end(monkeypatch):
    """Perturbing diagnostic e_conf_oof inside Gate I3 has EXACT 0.0 ULP effect on TMLE/Riesz/CATE."""
    import oci.swarm_pipeline.feasibility as feas_mod

    st = _make_highdim_iv_or_conf_study(n_ctx=80, p=72, seed=55, mode="pure_iv", outcome_type="continuous")
    est = UnifiedCausalPipelineV35.round10_unified(
        use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1, cf_trees=40
    )

    # First run with normal diagnostic e_conf_oof
    pred_base = est.fit_predict(st, seed=13)
    assert pred_base.extra["abstained"] is False
    _validate_pred(pred_base, st)
    d_base = _digest_v3(pred_base, st)
    assert isinstance(d_base, str) and len(d_base) == 64

    # Now monkeypatch diagnostic e_conf_oof to return a different non-collapsing constant (0.42)
    # AND force raw Gate I3 collapse detection to exercise the R10 exemption path explicitly!
    orig_eval = feas_mod.evaluate_postfit_ate_feasibility
    called_r10 = {"count": 0}

    def _patched_conf(*args: Any, **kwargs: Any) -> dict[str, Any]:
        called_r10["count"] += 1
        a_in = kwargs["a_int"]
        return {"e_conf_oof": np.full(len(a_in), 0.42, dtype=np.float64), "patched": True}

    def _patched_eval(*args: Any, **kwargs: Any):
        res = orig_eval(*args, **kwargs)
        if not kwargs.get("use_r10_iv_gate_i3", False):
            # Force initial raw call to report collapsed_ess_infeasible so R10 path runs
            reasons = tuple(sorted(set(res.ate_abstention_reasons) | {"collapsed_ess_infeasible"}))
            return feas_mod.PostfitATEFeasibilityResult(
                ate_abstained=True,
                ate_abstention_reasons=reasons,
                ate_warnings=res.ate_warnings,
                metrics=res.metrics,
            )
        return res

    monkeypatch.setattr(feas_mod, "compute_fold_local_confounder_screened_propensity", _patched_conf)
    monkeypatch.setattr(feas_mod, "evaluate_postfit_ate_feasibility", _patched_eval)

    pred_pert = est.fit_predict(st, seed=13)
    assert called_r10["count"] >= 1
    assert pred_pert.extra["abstained"] is False
    # Exact 0.0 ULP identity on every causal point estimate, SE, and Riesz diagnostic!
    assert pred_pert.ate == pred_base.ate
    assert pred_pert.ate_se == pred_base.ate_se
    assert np.array_equal(pred_pert.mu0, pred_base.mu0)
    assert np.array_equal(pred_pert.mu1, pred_base.mu1)
    assert np.array_equal(pred_pert.cate, pred_base.cate)
    assert np.array_equal(pred_pert.propensity_q, pred_base.propensity_q)
    assert pred_pert.extra["riesz_ess_arm0"] == pred_base.extra["riesz_ess_arm0"]
    assert pred_pert.extra["riesz_ess_arm1"] == pred_base.extra["riesz_ess_arm1"]


# ---------------------------------------------------------------------------
# 2. Track B2 (T2b): Localized Conditional RMST Follow-Up Wall Sensitivity
# ---------------------------------------------------------------------------


def test_t2b_narrow_wall_recall_and_zero_fpr_across_null_regimes():
    """R10 Dual-Signature wall detector achieves >=90% recall on narrow walls & 0% FPR on 4 null regimes."""
    # 1. Recall on narrow late continuous walls (10 draws; both followup_support and combined Stage 2c)
    late_hits = 0
    late_comb = 0
    for d in range(10):
        st, a, t_n, ev, _ = _make_rmst_followup_study(
            n_ctx=560, seed=100 + d, scenario="narrow_late_wall"
        )
        folds = _swap_symmetric_folds(a, 5, seed=17 + d)
        res = screen_followup_support(
            st, a, t_n, ev, folds=folds, interaction_screen=True,
            compute_fold_partitions=False, use_r10_followup_wall=True,
        )
        if len(res.hits) > 0:
            late_hits += 1
        Z, Zq = st.X_manual_ctx, st.X_manual_q
        fn = [f"x{j}" for j in range(Z.shape[1])]
        diag = _check_conditional_rmst_support_and_bounds(
            Z, a, t_n, ev, horizon=float(st.rmst_horizon), seed=17 + d,
            block_slices=[("manual", 0, Z.shape[1])], Z_q=Zq,
            bf_sup=_BlockBundle({"manual": Z}, {"manual": fn}, ("manual",)),
            bf_sup_q=_BlockBundle({"manual": Zq}, {"manual": fn}, ("manual",)),
            followup_screen=res, v35_enhanced=True, use_r10_followup_wall=True,
        )
        if diag["support_failed"]:
            late_comb += 1
    assert late_hits >= 9, f"Expected >=9/10 followup_support recall on narrow late walls, got {late_hits}/10"
    assert late_comb >= 9, f"Expected >=9/10 combined recall on narrow late walls, got {late_comb}/10"

    # 2. Recall on gradual ramp walls (Signature 2 reverse log-rank + horizon exhaustion, 10 draws)
    ramp_hits = 0
    for d in range(10):
        st, a, t_n, ev, _ = _make_rmst_followup_study(
            n_ctx=560, seed=200 + d, scenario="narrow_gradual_ramp_wall"
        )
        folds = _swap_symmetric_folds(a, 5, seed=17 + d)
        res = screen_followup_support(
            st, a, t_n, ev, folds=folds, interaction_screen=True,
            compute_fold_partitions=False, use_r10_followup_wall=True,
        )
        if len(res.hits) > 0:
            ramp_hits += 1
    assert ramp_hits >= 9, f"Expected >=9/10 recall on gradual ramp walls, got {ramp_hits}/10"

    # 3. Multimodal manual x text conjunction wall (6 draws)
    mm_hits = 0
    for d in range(6):
        st, a, t_n, ev, _ = _make_rmst_followup_study(
            n_ctx=640, seed=300 + d, scenario="multimodal_conjunction_wall", with_notes=True
        )
        folds = _swap_symmetric_folds(a, 5, seed=17 + d)
        res = screen_followup_support(
            st, a, t_n, ev, folds=folds, interaction_screen=True,
            compute_fold_partitions=False, use_r10_followup_wall=True,
        )
        if len(res.hits) > 0:
            mm_hits += 1
    assert mm_hits >= 4, f"Expected >=4/6 recall on multimodal conjunction walls, got {mm_hits}/6"

    # 4. Zero FPR across all 4 valid sparse/smooth/heavy-mortality RMST control regimes (40 draws!)
    for null_scen, base_seed in (
        ("sparse_indep_null", 400),
        ("smooth_cov_dep_null", 500),
        ("heavy_early_mortality_null", 600),
        ("hard_smooth_cov_dep_null", 700),
    ):
        fps = 0
        fps_comb = 0
        for d in range(10):
            st, a, t_n, ev, _ = _make_rmst_followup_study(
                n_ctx=420, seed=base_seed + d, scenario=null_scen
            )
            folds = _swap_symmetric_folds(a, 5, seed=17 + d)
            res = screen_followup_support(
                st, a, t_n, ev, folds=folds, interaction_screen=True,
                compute_fold_partitions=False, use_r10_followup_wall=True,
            )
            if len(res.hits) > 0:
                fps += 1
            Z, Zq = st.X_manual_ctx, st.X_manual_q
            fn = [f"x{j}" for j in range(Z.shape[1])]
            diag = _check_conditional_rmst_support_and_bounds(
                Z, a, t_n, ev, horizon=float(st.rmst_horizon), seed=17 + d,
                block_slices=[("manual", 0, Z.shape[1])], Z_q=Zq,
                bf_sup=_BlockBundle({"manual": Z}, {"manual": fn}, ("manual",)),
                bf_sup_q=_BlockBundle({"manual": Zq}, {"manual": fn}, ("manual",)),
                followup_screen=res, v35_enhanced=True, use_r10_followup_wall=True,
            )
            if diag["support_failed"]:
                fps_comb += 1
        assert fps == 0, f"False positive (followup_support) on {null_scen}: {fps}/10 draws triggered!"
        assert fps_comb == 0, f"False positive (combined Stage 2c) on {null_scen}: {fps_comb}/10 draws triggered!"


def test_t2b_fold_isolation_swap_horizon_and_query_batch_invariance():
    """Verify strict D_{-k} isolation, rmst_swap=0, rmst_horizon=0, and 0.0 query-batch diff."""
    st, a, t_n, ev, _ = _make_rmst_followup_study(
        n_ctx=420, n_q=16, seed=105, scenario="narrow_late_wall"
    )
    folds = _swap_symmetric_folds(a, 5, seed=23)

    # 1. Strict D_{-k} fold isolation: corrupt fold 0 validation A, T, E arbitrarily!
    fp0_a, fp1_a, wl0_a, wl1_a = fit_fold_local_followup_partitions(
        st, a, t_n, ev, folds=folds, interaction_screen=True, use_r10_followup_wall=True
    )
    assert any(bool(np.any(u_tr)) for u_tr, _ in fp1_a.values()), "Expected detected wall partition in arm 1"

    va0 = folds == 0
    a_pert = a.copy()
    t_pert = t_n.copy()
    ev_pert = ev.copy()
    a_pert[va0] = 1 - a_pert[va0]
    t_pert[va0] = 0.05
    ev_pert[va0] = 1 - ev_pert[va0]
    fp0_b, fp1_b, _, _ = fit_fold_local_followup_partitions(
        st, a_pert, t_pert, ev_pert, folds=folds, interaction_screen=True, use_r10_followup_wall=True
    )
    # Fold 0's (u_tr, u_va) MUST be bit-identical because fold 0 trains strictly on folds != 0!
    assert np.array_equal(fp0_a[0][0], fp0_b[0][0]) and np.array_equal(fp0_a[0][1], fp0_b[0][1])
    assert np.array_equal(fp1_a[0][0], fp1_b[0][0]) and np.array_equal(fp1_a[0][1], fp1_b[0][1])

    # 2. Exact A <-> 1 - A swap invariance
    res_orig = screen_followup_support(
        st, a, t_n, ev, folds=folds, interaction_screen=True,
        compute_fold_partitions=False, use_r10_followup_wall=True,
    )
    a_sw = 1 - a
    folds_sw = _swap_symmetric_folds(a_sw, 5, seed=23)
    res_sw = screen_followup_support(
        st, a_sw, t_n, ev, folds=folds_sw, interaction_screen=True,
        compute_fold_partitions=False, use_r10_followup_wall=True,
    )
    assert len(res_orig.hits) == len(res_sw.hits) > 0
    assert np.array_equal(res_orig.warning, res_sw.warning)
    assert res_orig.hits[0][0]["arm"] == 1 - res_sw.hits[0][0]["arm"]

    # 3. Exact RMST horizon scaling invariance (H -> 3.5 * H)
    st_h = FactualStudy(
        study_id=st.study_id + "_h",
        modality=st.modality,
        outcome_type="rmst",
        X_manual_ctx=st.X_manual_ctx,
        A_ctx=st.A_ctx,
        Y_ctx=3.5 * st.Y_ctx,
        n_q=st.n_q,
        event_time_ctx=3.5 * st.event_time_ctx,
        event_indicator_ctx=st.event_indicator_ctx,
        rmst_horizon=3.5 * float(st.rmst_horizon),
        X_manual_q=st.X_manual_q,
    )
    res_h = screen_followup_support(
        st_h, a, t_n, ev, folds=folds, interaction_screen=True,
        compute_fold_partitions=False, use_r10_followup_wall=True,
    )
    assert np.array_equal(res_orig.warning, res_h.warning)
    assert len(res_orig.hits) == len(res_h.hits)

    # 4. Exact 0.0 query-batch independence (singleton vs batched)
    for qi in range(4):
        st_one = FactualStudy(
            study_id=f"{st.study_id}_q{qi}",
            modality=st.modality,
            outcome_type="rmst",
            X_manual_ctx=st.X_manual_ctx,
            A_ctx=st.A_ctx,
            Y_ctx=st.Y_ctx,
            n_q=1,
            event_time_ctx=st.event_time_ctx,
            event_indicator_ctx=st.event_indicator_ctx,
            rmst_horizon=st.rmst_horizon,
            X_manual_q=st.X_manual_q[qi : qi + 1],
        )
        res_one = screen_followup_support(
            st_one, a, t_n, ev, folds=folds, interaction_screen=True,
            compute_fold_partitions=False, use_r10_followup_wall=True,
        )
        assert bool(res_one.warning[0]) == bool(res_orig.warning[qi])
        assert res_one.diagnostics["query_localized"][0] == res_orig.diagnostics["query_localized"][qi]


def test_t2b_end_to_end_round10_unified_emits_regime_c_and_passes_strict_v3():
    """End-to-end round10_unified() catches narrow RMST wall, emits Regime C bounds, passes strict v3."""
    st, _, _, _, _ = _make_rmst_followup_study(
        n_ctx=420, n_q=12, seed=105, scenario="narrow_late_wall"
    )
    est = UnifiedCausalPipelineV35.round10_unified(
        use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    pred = est.fit_predict(st, seed=19)
    assert pred.extra["abstained"] is True
    assert pred.extra["abstention_reason"] == "insufficient_conditional_followup_support"
    ib = pred.extra["identification_bounds"]
    assert ib["regime"] == "C"
    manski_lo, manski_hi = ib["manski_ate_bound"]
    assert float(ib["ate_bound_high"] - ib["ate_bound_low"]) < float(manski_hi - manski_lo)
    assert float(ib["width_reduction_vs_manski"]) > 0.0
    _validate_pred(pred, st)
    dig = _digest_v3(pred, st)
    assert isinstance(dig, str) and len(dig) == 64


# ---------------------------------------------------------------------------
# 3. Track B3 (T2c): Minimum Supported-Complement Mass Floor
# ---------------------------------------------------------------------------


def test_t2c_min_supported_complement_mass_arbitration():
    """Slivers (<20% supported complement) MUST stay Regime A; healthy >=20% complements route to Regime B."""
    n = 400
    a = np.array([i % 2 for i in range(n)], dtype=np.int64)
    # Global ESS collapse outside the supported sliver; balanced 0.50 inside the sliver!
    e_raw = np.where(a == 1, 0.995, 0.005)

    for mass_frac, expect_regime_a in (
        (0.08, True),
        (0.19, True),
        (0.25, False),
        (0.70, False),
    ):
        n_sup = int(round(n * mass_frac))
        u_mask = np.ones(n, dtype=bool)
        u_mask[:n_sup] = False
        e_case = e_raw.copy()
        e_case[:n_sup] = 0.50

        rb = compute_rb_complement_overlap(
            a, e_case, u_mask, u_mask, min_supported_complement_mass=0.20
        )
        assert abs(rb["supported_mass_joint"] - float(n_sup) / float(n)) < 1e-12
        assert abs(rb["supported_mass_arm0"] - float(n_sup) / float(n)) < 1e-12
        assert abs(rb["supported_mass_arm1"] - float(n_sup) / float(n)) < 1e-12

        arb = arbitrate_gate_i3_vs_i4(
            gate_i3_triggered=True,
            gate_i4_triggered=True,
            a_int=a,
            e_oof_raw=e_case,
            unsupported_mask_arm0=u_mask,
            unsupported_mask_arm1=u_mask,
            min_supported_complement_mass=0.20,
        )
        if expect_regime_a:
            assert arb["force_regime_a"] is True
            assert arb["primary_reason"] == "collapsed_ess_infeasible"
            assert arb["empirical_support_status"] == "operational_infeasible"
        else:
            assert arb["force_regime_a"] is False
            assert arb["primary_reason"] == "treatment_positivity_violation"
            assert arb["empirical_support_status"] == "empirical_overlap_violation"

        # Exact A <-> 1-A swap symmetry
        arb_sw = arbitrate_gate_i3_vs_i4(
            gate_i3_triggered=True,
            gate_i4_triggered=True,
            a_int=1 - a,
            e_oof_raw=1.0 - e_case,
            unsupported_mask_arm0=u_mask,
            unsupported_mask_arm1=u_mask,
            min_supported_complement_mass=0.20,
        )
        assert arb_sw["force_regime_a"] == arb["force_regime_a"]
        assert arb_sw["primary_reason"] == arb["primary_reason"]

    # Asymmetric arm mass: arm0 has 15% (<20%), arm1 has 60% -> MUST stay Regime A!
    u0_asym = np.ones(n, dtype=bool)
    u0_asym[:60] = False
    u1_asym = np.ones(n, dtype=bool)
    u1_asym[:240] = False
    e_asym = e_raw.copy()
    e_asym[:240] = 0.50
    arb_asym = arbitrate_gate_i3_vs_i4(
        gate_i3_triggered=True,
        gate_i4_triggered=True,
        a_int=a,
        e_oof_raw=e_asym,
        unsupported_mask_arm0=u0_asym,
        unsupported_mask_arm1=u1_asym,
        min_supported_complement_mass=0.20,
    )
    assert arb_asym["force_regime_a"] is True
    assert arb_asym["primary_reason"] == "collapsed_ess_infeasible"


# ---------------------------------------------------------------------------
# 4. Track B3 (T2d): Non-Degenerate Regularized Small-n RMST Baseline
# ---------------------------------------------------------------------------


def test_t2d_small_n_rmst_non_degenerate_strict_v3_and_invariances():
    """Valid small-n RMST (n in {32, 44, 56}, incl. <12 censored rows) is non-degenerate, invariant, and strict-v3 valid."""
    est_r10 = UnifiedCausalPipelineV35.round10_unified(
        use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    for n_ctx, cens_r, sd in ((32, 0.20, 71), (44, 0.25, 72), (56, 0.30, 73)):
        st = _make_small_n_rmst_study(n_ctx=n_ctx, n_q=10, p=6, seed=sd, cens_rate=cens_r)
        pred = est_r10.fit_predict(st, seed=11)
        assert pred.extra["abstained"] is False, f"Small-n RMST n={n_ctx} unexpectedly abstained: {pred.extra.get('abstention_reason')}"
        assert float(np.ptp(pred.mu0)) > 1e-4, f"n={n_ctx} mu0 collapsed to constant!"
        assert float(np.ptp(pred.mu1)) > 1e-4, f"n={n_ctx} mu1 collapsed to constant!"
        assert float(np.ptp(pred.extra["ctx_mu0_proj"])) > 1e-4, f"n={n_ctx} ctx_mu0_proj collapsed!"
        assert float(np.ptp(pred.extra["ctx_mu1_proj"])) > 1e-4, f"n={n_ctx} ctx_mu1_proj collapsed!"
        # Inactive lrt_diag branch (<12 censored rows) must still serialize streams cleanly!
        _validate_pred(pred, st)
        dig = _digest_v3(pred, st)
        assert isinstance(dig, str) and len(dig) == 64

    # Exact A <-> 1-A swap and RMST horizon scaling invariance on small-n RMST (n=36)
    st36 = _make_small_n_rmst_study(n_ctx=36, n_q=8, p=6, seed=81, horizon=365.0, cens_rate=0.25)
    p36 = est_r10.fit_predict(st36, seed=17)
    st36_sw = FactualStudy(
        study_id=st36.study_id + "_sw",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=st36.X_manual_ctx,
        A_ctx=1 - st36.A_ctx,
        Y_ctx=st36.Y_ctx,
        n_q=st36.n_q,
        event_time_ctx=st36.event_time_ctx,
        event_indicator_ctx=st36.event_indicator_ctx,
        rmst_horizon=st36.rmst_horizon,
        X_manual_q=st36.X_manual_q,
    )
    p36_sw = est_r10.fit_predict(st36_sw, seed=17)
    assert float(np.max(np.abs(p36_sw.mu0 - p36.mu1))) < 1e-9
    assert float(np.max(np.abs(p36_sw.mu1 - p36.mu0))) < 1e-9
    assert abs(float(p36_sw.ate) + float(p36.ate)) < 1e-9

    st36_sc = FactualStudy(
        study_id=st36.study_id + "_sc",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=st36.X_manual_ctx,
        A_ctx=st36.A_ctx,
        Y_ctx=4.0 * st36.Y_ctx,
        n_q=st36.n_q,
        event_time_ctx=4.0 * st36.event_time_ctx,
        event_indicator_ctx=st36.event_indicator_ctx,
        rmst_horizon=4.0 * float(st36.rmst_horizon),
        X_manual_q=st36.X_manual_q,
    )
    p36_sc = est_r10.fit_predict(st36_sc, seed=17)
    assert float(np.max(np.abs(p36_sc.mu0 / 4.0 - p36.mu0))) < 1e-9
    assert float(np.max(np.abs(p36_sc.mu1 / 4.0 - p36.mu1))) < 1e-9
    assert abs(float(p36_sc.ate) / 4.0 - float(p36.ate)) < 1e-9

    # Constant covariates: gracefully stays valid without crashing
    st_const = _make_small_n_rmst_study(n_ctx=36, n_q=6, p=4, seed=82, constant_x=True)
    p_const = est_r10.fit_predict(st_const, seed=17)
    _validate_pred(p_const, st_const)
    assert isinstance(_digest_v3(p_const, st_const), str)

    # Ultra-low-event small-n RMST (n=36, ev_tot=6, min_arm_ev=2, <12 censored rows):
    # MUST NOT collapse to constant KM (ctx_mu_ptp > 0), exact swap symmetry, strict v3!
    rng_le = np.random.default_rng(2026)
    X_le_all = rng_le.normal(0.0, 1.0, size=(46, 6))
    X_le, X_le_q = X_le_all[:36], X_le_all[36:]
    A_le = np.array([i % 2 for i in range(36)], dtype=np.int64)
    t_le = np.full(36, 365.0, dtype=np.float64)
    ev_le = np.zeros(36, dtype=np.int8)
    idx0_le = np.flatnonzero(A_le == 0)
    idx1_le = np.flatnonzero(A_le == 1)
    ord0_le = idx0_le[np.argsort(-X_le[idx0_le, 0])]
    ord1_le = idx1_le[np.argsort(-X_le[idx1_le, 0])]
    for k_i, r_i in enumerate(ord0_le[:2]):
        t_le[r_i] = (0.35 + 0.2 * k_i) * 365.0
        ev_le[r_i] = 1
    for k_i, r_i in enumerate(ord1_le[:4]):
        t_le[r_i] = (0.25 + 0.15 * k_i) * 365.0
        ev_le[r_i] = 1
    for r_i in ord0_le[2:4]:
        t_le[r_i] = 0.72 * 365.0
    for r_i in ord1_le[4:6]:
        t_le[r_i] = 0.78 * 365.0
    st_le = FactualStudy(
        study_id="t2d_low_ev_n36",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=X_le,
        A_ctx=A_le,
        Y_ctx=t_le,
        n_q=10,
        event_time_ctx=t_le,
        event_indicator_ctx=ev_le,
        rmst_horizon=365.0,
        X_manual_q=X_le_q,
    )
    p_le = est_r10.fit_predict(st_le, seed=11)
    assert p_le.extra["abstained"] is False
    assert float(np.ptp(p_le.mu0)) > 1e-4 and float(np.ptp(p_le.mu1)) > 1e-4
    assert float(np.ptp(p_le.extra["ctx_mu0_proj"])) > 1e-4
    assert float(np.ptp(p_le.extra["ctx_mu1_proj"])) > 1e-4
    _validate_pred(p_le, st_le)
    assert isinstance(_digest_v3(p_le, st_le), str)
    st_le_sw = FactualStudy(
        study_id="t2d_low_ev_n36_sw",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=X_le,
        A_ctx=1 - A_le,
        Y_ctx=t_le,
        n_q=10,
        event_time_ctx=t_le,
        event_indicator_ctx=ev_le,
        rmst_horizon=365.0,
        X_manual_q=X_le_q,
    )
    p_le_sw = est_r10.fit_predict(st_le_sw, seed=11)
    assert float(np.max(np.abs(p_le_sw.mu0 - p_le.mu1))) < 1e-9
    assert float(np.max(np.abs(p_le_sw.mu1 - p_le.mu0))) < 1e-9
    assert abs(float(p_le_sw.ate) + float(p_le.ate)) < 1e-9


# ---------------------------------------------------------------------------
# 5. Track B4: Schema Hardening (P2-04F, P2-05F, P2-06F) & Governance
# ---------------------------------------------------------------------------


def test_b4_p2_05f_kantorovich_joint_clipped_ipw_bound():
    """Exact closed-form Schur-convex clipped-IPW Kantorovich bound rejects (n=80, ESS=2.0, m=0.5)."""
    ess_lo = _min_clipped_ipw_ess_for_share(80, 0.5, r_max=1e4)
    assert abs(ess_lo - 2.01566004587) < 1e-9

    # Build strict-v3 fixture with n0=80, n1=80 directly testing Astra's #2f counterexample!
    study, pred_ok = _build_valid_r9_regime_b_prediction(
        n_rep=40, ess_arm0=ess_lo, ess_arm1=30.0, max_share_arm0=0.5, max_share_arm1=0.05
    )

    # Exact boundary ESS = 2.01566004587 MUST be accepted by both validate() and strict v3
    _validate_pred(pred_ok, study)
    assert isinstance(_digest_v3(pred_ok, study), str)

    # Counterexample ESS = 2.0 (< 2.01566004587) MUST be rejected by BOTH validate() and strict v3!
    pred_bad = copy.deepcopy(pred_ok)
    pred_bad.extra["feasibility"]["metrics"]["ess_arm0"] = 2.0
    pred_bad.extra["feasibility"]["metrics"]["ess_ratio_arm0"] = 2.0 / 80.0
    with pytest.raises(ValueError, match="clipped-IPW Kantorovich lower bound"):
        _validate_pred(pred_bad, study)
    with pytest.raises(ValueError, match="clipped-IPW Kantorovich lower bound"):
        _digest_v3(pred_bad, study)


def test_b4_p2_04f_coupled_tr_evidence_and_p2_06f_width_tol():
    """P2-04F coupled fold_arm_tr_support_metrics contradictions & P2-06F 1e-9 width tol rejected in validate() & strict v3."""
    study, pred_ok = _build_valid_r9_regime_b_prediction(n_rep=40)
    _validate_pred(pred_ok, study)
    assert isinstance(_digest_v3(pred_ok, study), str)

    # 1. Astra #2f contradiction A: f_ext_tr=1.0 with ess_rb_tr=1.0 on eligible demoted fold -> REJECTED!
    p1 = copy.deepcopy(pred_ok)
    p1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["n_sup_tr"] = 20
    p1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["f_ext_tr"] = 1.0
    p1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["ess_rb_tr"] = 1.0
    p1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["has_residual_wall_tr"] = True
    for fn in (lambda p: _validate_pred(p, study), lambda p: _digest_v3(p, study)):
        with pytest.raises(ValueError, match="coupled producer upper bound"):
            fn(p1)

    # 2. Astra #2f contradiction B: ess_rb_tr=0.0 with f_ext_tr=0.0 on eligible demoted fold -> REJECTED!
    p2 = copy.deepcopy(pred_ok)
    p2.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["n_sup_tr"] = 20
    p2.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["ess_rb_tr"] = 0.0
    p2.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["f_ext_tr"] = 0.0
    p2.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["has_residual_wall_tr"] = True
    for fn in (lambda p: _validate_pred(p, study), lambda p: _digest_v3(p, study)):
        with pytest.raises(ValueError, match="zero ess_rb_tr"):
            fn(p2)

    # 3. Astra #2f contradiction C: n_unsup_arm_tr=41 when n_tr_arm_k=40 -> REJECTED EVEN WITHOUT study/a_ctx!
    p3 = copy.deepcopy(pred_ok)
    p3.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["n_unsup_arm_tr"] = 41
    p3.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["n_sup_tr"] = 0
    for fn in (lambda p: _validate_pred(p, study), lambda p: _digest_v3(p, study)):
        with pytest.raises(ValueError, match="exceeds arm training count"):
            fn(p3)

    # 4. Valid Case I (eligible n_sup_tr=20 falling back to n_oth_s < 5: ess_rb_tr=0.0, f_ext_tr=1.0, wall=True) -> ACCEPTED!
    p_case1 = copy.deepcopy(pred_ok)
    p_case1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["n_sup_tr"] = 20
    p_case1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["ess_rb_tr"] = 0.0
    p_case1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["f_ext_tr"] = 1.0
    p_case1.extra["identification_bounds"]["fold_arm_tr_support_metrics"][1][0]["has_residual_wall_tr"] = True
    _validate_pred(p_case1, study)
    assert isinstance(_digest_v3(p_case1, study), str)

    # 5. P2-06F: width_reduction_vs_manski off by 5e-8 (> 1e-9) -> REJECTED in BOTH interfaces!
    p_w = copy.deepcopy(pred_ok)
    p_w.extra["identification_bounds"]["width_reduction_vs_manski"] = 0.50 + 5e-8
    for fn in (lambda p: _validate_pred(p, study), lambda p: _digest_v3(p, study)):
        with pytest.raises(ValueError, match="width_reduction_vs_manski"):
            fn(p_w)


def test_r10_track_b_entrypoint_defaults_and_ast_hygiene():
    """Archival v35_base() & round9_unified() keep Track B R10 flags False; default UnifiedCausalPipelineV35() & round10_unified() enable them; 0 AST / np.empty."""
    from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source

    base = UnifiedCausalPipelineV35.v35_base(use_neural_text=False, use_neural_numeric=False)
    r9 = UnifiedCausalPipelineV35.round9_unified(use_neural_text=False, use_neural_numeric=False)
    default_est = UnifiedCausalPipelineV35(use_neural_text=False, use_neural_numeric=False)
    r10 = UnifiedCausalPipelineV35.round10_unified(use_neural_text=False, use_neural_numeric=False)
    for flag in (
        "use_r10_iv_gate_i3",
        "use_r10_followup_wall",
        "use_r10_min_complement_mass",
        "use_r10_small_n_rmst",
    ):
        assert getattr(base, flag) is False
        assert getattr(r9, flag) is False
        assert getattr(default_est, flag) is True
        assert getattr(r10, flag) is True

    pipe_dir = Path(__file__).resolve().parent.parent / "oci" / "swarm_pipeline"
    # 1. All Track B exclusive/shared non-frozen files MUST have 0 AST violations unconditionally!
    track_b_files = [
        str(pipe_dir / fn)
        for fn in ("schema.py", "feasibility.py", "followup_support.py", "joint_support.py", "stratified_bounds.py", "round3_components.py")
    ]
    rep_b = audit_estimator_source(track_b_files)
    assert rep_b.passed and rep_b.violations == [], f"Track B AST violations: {rep_b.violations}"
    # 2. Full oci/swarm_pipeline AST audit: zero violations other than pre-freeze _OuterFoldResult
    #    fk.mu0_q/fk.mu1_q frozen tuple commitment in unified_v3.py (updated by honesty-r10 at merge/freeze).
    rep_all = audit_estimator_source([str(pipe_dir)])
    unexpected_v = [
        v
        for v in rep_all.violations
        if not (
            str(v.get("file", "")).endswith("unified_v3.py")
            and v.get("kind") == "forbidden_attribute"
            and v.get("symbol") in ("mu0_q", "mu1_q")
        )
    ]
    assert unexpected_v == [], f"Unexpected AST violations: {unexpected_v}"
    for fname in ("schema.py", "feasibility.py", "followup_support.py", "round3_components.py", "unified_v3.py"):
        src = (pipe_dir / fname).read_text(encoding="utf-8")
        assert "np.empty(" not in src, f"np.empty( found in {fname}"


def test_r10_s2_b1_oal_propensity_invariances_and_pure_iv_variance_reduction():
    """R10 Sweep 2 B1+: OAL propensity blend reduces pure-IV ATE variance, stays exact on affine-Y/swap/col-perm, and refuses nonlinear confounding."""
    from oci.swarm_pipeline.feasibility import fit_fold_local_oal_propensity_blend

    rng = np.random.default_rng(42)
    n_tr, n_va, d = 72, 18, 120
    X_tr = rng.normal(size=(n_tr, d))
    X_va = rng.normal(size=(n_va, d))
    logit_a = 1.6 * X_tr[:, 0] - 1.4 * X_tr[:, 1] + 1.2 * X_tr[:, 2] + 0.3 * X_tr[:, 5]
    p_a = 1.0 / (1.0 + np.exp(-logit_a))
    a_tr = (rng.uniform(size=n_tr) < p_a).astype(np.int64)
    y_tr = 2.0 * a_tr + 1.5 * X_tr[:, 5] - 1.2 * X_tr[:, 6] + rng.normal(scale=0.8, size=n_tr)
    mu0_in = 1.5 * X_tr[:, 5] - 1.2 * X_tr[:, 6]
    mu1_in = 2.0 + mu0_in
    e_in = np.clip(p_a, 0.02, 0.98)
    e_va = np.clip(
        1.0 / (1.0 + np.exp(-(1.6 * X_va[:, 0] - 1.4 * X_va[:, 1] + 1.2 * X_va[:, 2] + 0.3 * X_va[:, 5]))),
        0.02,
        0.98,
    )
    al0_in, al1_in = 1.0 / (1.0 - e_in), 1.0 / e_in
    al0_va, al1_va = 1.0 / (1.0 - e_va), 1.0 / e_va
    in_f = np.arange(n_tr, dtype=np.int64) % 3

    ev0, a00, a10, d0 = fit_fold_local_oal_propensity_blend(
        X_tr=X_tr, X_va=X_va, a_tr_int=a_tr, y_tr=y_tr,
        e_in=e_in, e_va=e_va, alpha0_in=al0_in, alpha1_in=al1_in,
        alpha0_va=al0_va, alpha1_va=al1_va, mu0_in=mu0_in, mu1_in=mu1_in,
        in_folds=in_f, eta_clip=0.015,
    )
    assert d0["active"] is True and d0["tau"] > 0.0
    assert d0["var_best"] < 0.85 * d0["var_base"]
    assert a00 is not None and a10 is not None

    # Exact Affine-Y (c = -2.5 < 0, b = +17.3)
    ev_aff, a0_aff, a1_aff, _ = fit_fold_local_oal_propensity_blend(
        X_tr=X_tr, X_va=X_va, a_tr_int=a_tr, y_tr=17.3 - 2.5 * y_tr,
        e_in=e_in, e_va=e_va, alpha0_in=al0_in, alpha1_in=al1_in,
        alpha0_va=al0_va, alpha1_va=al1_va, mu0_in=17.3 - 2.5 * mu0_in, mu1_in=17.3 - 2.5 * mu1_in,
        in_folds=in_f, eta_clip=0.015,
    )
    assert float(np.max(np.abs(ev_aff - ev0))) <= 1e-10
    assert a0_aff is not None and a1_aff is not None
    assert float(np.max(np.abs(a0_aff - a00))) <= 1e-10
    assert float(np.max(np.abs(a1_aff - a10))) <= 1e-10

    # Exact A <-> 1-A Swap Symmetry
    ev_sw, a0_sw, a1_sw, _ = fit_fold_local_oal_propensity_blend(
        X_tr=X_tr, X_va=X_va, a_tr_int=1 - a_tr, y_tr=y_tr,
        e_in=1.0 - e_in, e_va=1.0 - e_va, alpha0_in=al1_in, alpha1_in=al0_in,
        alpha0_va=al1_va, alpha1_va=al0_va, mu0_in=mu1_in, mu1_in=mu0_in,
        in_folds=in_f, eta_clip=0.015,
    )
    assert float(np.max(np.abs(ev_sw - (1.0 - ev0)))) <= 1e-10
    assert a0_sw is not None and a1_sw is not None
    assert float(np.max(np.abs(a0_sw - a10))) <= 1e-10
    assert float(np.max(np.abs(a1_sw - a00))) <= 1e-10

    # Exact Column-Permutation Invariance
    perm = rng.permutation(d)
    ev_cp, a0_cp, a1_cp, _ = fit_fold_local_oal_propensity_blend(
        X_tr=X_tr[:, perm], X_va=X_va[:, perm], a_tr_int=a_tr, y_tr=y_tr,
        e_in=e_in, e_va=e_va, alpha0_in=al0_in, alpha1_in=al1_in,
        alpha0_va=al0_va, alpha1_va=al1_va, mu0_in=mu0_in, mu1_in=mu1_in,
        in_folds=in_f, eta_clip=0.015,
    )
    assert float(np.max(np.abs(ev_cp - ev0))) <= 1e-12

    # Nonlinear orthogonal confounding safety: OAL must NOT drop nonlinear confounders (tau == 0.0)
    nl_z = X_tr[:, 0] * X_tr[:, 1]
    nl_z_va = X_va[:, 0] * X_va[:, 1]
    p_nl = 1.0 / (1.0 + np.exp(-2.0 * nl_z))
    a_nl = (rng.uniform(size=n_tr) < p_nl).astype(np.int64)
    y_nl = 1.0 * a_nl + 3.0 * nl_z + rng.normal(scale=0.5, size=n_tr)
    e_nl_in = np.clip(p_nl, 0.02, 0.98)
    e_nl_va = np.clip(1.0 / (1.0 + np.exp(-2.0 * nl_z_va)), 0.02, 0.98)
    _, _, _, d_nl = fit_fold_local_oal_propensity_blend(
        X_tr=X_tr, X_va=X_va, a_tr_int=a_nl, y_tr=y_nl,
        e_in=e_nl_in, e_va=e_nl_va, alpha0_in=1.0 / (1.0 - e_nl_in), alpha1_in=1.0 / e_nl_in,
        alpha0_va=1.0 / (1.0 - e_nl_va), alpha1_va=1.0 / e_nl_va,
        mu0_in=3.0 * nl_z, mu1_in=1.0 + 3.0 * nl_z,
        in_folds=in_f, eta_clip=0.015,
    )
    assert d_nl["active"] is False and d_nl["tau"] == 0.0

    # Hard zero-marginal orthogonal binary RIC regression (#1404 / #1406):
    # e_in captures orthogonal confounder Z = X0 * X1 (AUROC > 0.85), while mu_in misses it
    # (residual confounding in Y - mu_a!). Hausman weight-shift + dropped-logit guard MUST lock tau == 0.0!
    rng_b = np.random.default_rng(1404)
    nb_tr, nb_va = 220, 55
    Xb_tr = rng_b.normal(size=(nb_tr, 40))
    Xb_va = rng_b.normal(size=(nb_va, 40))
    zb_tr = Xb_tr[:, 0] * Xb_tr[:, 1]
    zb_va = Xb_va[:, 0] * Xb_va[:, 1]
    pb_tr = 1.0 / (1.0 + np.exp(-2.2 * zb_tr))
    pb_va = 1.0 / (1.0 + np.exp(-2.2 * zb_va))
    ab_tr = (rng_b.uniform(size=nb_tr) < pb_tr).astype(np.int64)
    py_tr = 1.0 / (1.0 + np.exp(-2.0 * zb_tr))  # true ATE = 0.0, pure orthogonal binary confounding
    yb_tr = (rng_b.uniform(size=nb_tr) < py_tr).astype(np.float64)
    eb_in = np.clip(pb_tr, 0.02, 0.98)
    eb_va = np.clip(pb_va, 0.02, 0.98)
    # Imperfect linear-only mu_in (misses orthogonal Z completely -> constant 0.5!)
    mu0_miss = np.full(nb_tr, 0.5, dtype=np.float64)
    mu1_miss = np.full(nb_tr, 0.5, dtype=np.float64)
    in_fb = np.arange(nb_tr, dtype=np.int64) % 4
    ev_orth, a0_orth, a1_orth, d_orth = fit_fold_local_oal_propensity_blend(
        X_tr=Xb_tr, X_va=Xb_va, a_tr_int=ab_tr, y_tr=yb_tr,
        e_in=eb_in, e_va=eb_va, alpha0_in=1.0 / (1.0 - eb_in), alpha1_in=1.0 / eb_in,
        alpha0_va=1.0 / (1.0 - eb_va), alpha1_va=1.0 / eb_va,
        mu0_in=mu0_miss, mu1_in=mu1_miss,
        in_folds=in_fb, eta_clip=0.015,
    )
    assert d_orth["active"] is False and d_orth["tau"] == 0.0
    assert np.array_equal(ev_orth, eb_va)
    assert a0_orth is not None and np.array_equal(a0_orth, 1.0 / (1.0 - eb_va))
    assert a1_orth is not None and np.array_equal(a1_orth, 1.0 / eb_va)

    # Passing strictly (X,A)-only bilinear Z_extra_tr/va preserves invariances (affine-Y, swap, col-perm)
    # and allows OAL to retain the bilinear confounder while still pruning pure IVs!
    Z_ex_tr = np.column_stack([zb_tr, Xb_tr[:, 2] * Xb_tr[:, 3]])
    Z_ex_va = np.column_stack([zb_va, Xb_va[:, 2] * Xb_va[:, 3]])
    ev_ze0, _, _, _ = fit_fold_local_oal_propensity_blend(
        X_tr=Xb_tr, X_va=Xb_va, a_tr_int=ab_tr, y_tr=yb_tr,
        e_in=eb_in, e_va=eb_va, alpha0_in=1.0 / (1.0 - eb_in), alpha1_in=1.0 / eb_in,
        alpha0_va=1.0 / (1.0 - eb_va), alpha1_va=1.0 / eb_va,
        mu0_in=mu0_miss, mu1_in=mu1_miss,
        in_folds=in_fb, eta_clip=0.015,
        Z_extra_tr=Z_ex_tr, Z_extra_va=Z_ex_va,
    )
    ev_ze_sw, _, _, _ = fit_fold_local_oal_propensity_blend(
        X_tr=Xb_tr, X_va=Xb_va, a_tr_int=1 - ab_tr, y_tr=yb_tr,
        e_in=1.0 - eb_in, e_va=1.0 - eb_va, alpha0_in=1.0 / eb_in, alpha1_in=1.0 / (1.0 - eb_in),
        alpha0_va=1.0 / eb_va, alpha1_va=1.0 / (1.0 - eb_va),
        mu0_in=mu1_miss, mu1_in=mu0_miss,
        in_folds=in_fb, eta_clip=0.015,
        Z_extra_tr=Z_ex_tr[:, ::-1], Z_extra_va=Z_ex_va[:, ::-1],
    )
    assert float(np.max(np.abs(ev_ze_sw - (1.0 - ev_ze0)))) <= 1e-10
    # Even with Z_extra present, orthogonal confounder predictions stay strongly correlated with true pb_va
    assert float(np.corrcoef(ev_ze0, pb_va)[0, 1]) > 0.85


def test_r10_s2_b2_bayes_wall_boundary_recovers_full_wall_width():
    """R10 Sweep 2 B2: _bayes_wall_boundary_cut recovers full wall width below a strict high-purity core cut."""
    from oci.swarm_pipeline.followup_support import _bayes_wall_boundary_cut

    rng = np.random.default_rng(7)
    n = 400
    in_wall = np.arange(n) < 88  # 22% true wall
    # Imperfect classifier (AUROC ~ 0.96): wall scores ~0.70..0.95, complement scores ~0.15..0.55
    p_in = np.where(in_wall, rng.uniform(0.70, 0.95, size=n), rng.uniform(0.10, 0.55, size=n))
    # 10% boundary overlap noise inside top-88
    p_in[88:96] = rng.uniform(0.71, 0.85, size=8)
    # Wall withdraws 100%, complement withdraws 25%
    w_tr = np.where(in_wall, True, rng.uniform(size=n) < 0.25)
    o_tr = ~w_tr
    core_cut = 0.89  # Strict high-purity core only captures ~25% of wall
    b_cut = _bayes_wall_boundary_cut(p_in, w_tr, o_tr, core_cut, beta=0.50)
    assert b_cut < core_cut
    pred_wall = p_in >= b_cut
    rec = float(np.mean(pred_wall[in_wall]))
    spec = float(np.mean(~pred_wall[~in_wall]))
    assert rec >= 0.85, f"Expected Bayes wall recall >= 0.85, got {rec:.3f}"
    assert spec >= 0.95, f"Expected Bayes wall specificity >= 0.95, got {spec:.3f}"


def test_r10_s3_cv_cox_stratified_bounds_invariances_and_no_ipcw_explosion():
    """R10 Sweep 3 B2: inner-CV Cox & logistic in stratified_bounds prevent high-dim IPCW blowup and stay O(d)/perm/swap invariant."""
    from oci.swarm_pipeline.stratified_bounds import (
        _eval_exact_rr_rmst_and_surv,
        _fit_ridge_cox_cloglog_hazards,
        _fit_ridge_logistic,
    )

    rng = np.random.default_rng(2026)
    n_tr, n_va, d = 320, 100, 48
    Z_tr = rng.normal(size=(n_tr, d))
    Z_va = rng.normal(size=(n_va, d))
    # Independent censoring (pure noise in Z) + genuine covariate-dependent event hazard on Z[:, 0]
    t_ev_tr = rng.exponential(scale=np.exp(0.6 * Z_tr[:, 0]))
    c_tr = rng.exponential(scale=1.6, size=n_tr)
    t_tr = np.clip(np.minimum(t_ev_tr, c_tr), 1e-3, 1.0)
    ev_tr = ((t_ev_tr <= c_tr) & (t_tr < 1.0)).astype(np.int8)
    t_ev_va = rng.exponential(scale=np.exp(0.6 * Z_va[:, 0]))
    c_va = rng.exponential(scale=1.6, size=n_va)
    t_va = np.clip(np.minimum(t_ev_va, c_va), 1e-3, 1.0)
    ev_va = ((t_ev_va <= c_va) & (t_va < 1.0)).astype(np.int8)

    # 1. Fixed l2=6.0 overfits 48-dim noise censoring -> much lower min_G and higher phi variance than cv_l2=True!
    ct_raw, _, lc_raw, _ = _fit_ridge_cox_cloglog_hazards(
        Z_tr, t_tr, (ev_tr == 0) & (t_tr < 1.0), is_censoring=True, ev_raw_for_ties=ev_tr, Z_eval=Z_va, l2=6.0, cv_l2=False
    )
    ct_cv, _, lc_cv, _ = _fit_ridge_cox_cloglog_hazards(
        Z_tr, t_tr, (ev_tr == 0) & (t_tr < 1.0), is_censoring=True, ev_raw_for_ties=ev_tr, Z_eval=Z_va, l2=6.0, cv_l2=True
    )
    g_raw = np.prod(1.0 - lc_raw, axis=1)
    g_cv = np.prod(1.0 - lc_cv, axis=1)
    assert float(np.min(g_cv)) > float(np.min(g_raw)) + 0.10

    tau_cv, _, h_cv, _ = _fit_ridge_cox_cloglog_hazards(
        Z_tr, t_tr, (ev_tr == 1) & (t_tr < 1.0), is_censoring=False, Z_eval=Z_va, l2=6.0, cv_l2=True
    )
    mu_cv, phi_cv, _, _ = _eval_exact_rr_rmst_and_surv(tau_cv, h_cv, ct_cv, lc_cv, t_va, ev_va, np.ones(n_va))
    # Event model still captures genuine Z[:, 0] prognostic signal!
    assert float(np.corrcoef(mu_cv, Z_va[:, 0])[0, 1]) > 0.70
    assert float(np.max(np.abs(phi_cv))) < 2.5

    # 2. Exact O(d) orthogonal rotation & column-permutation invariance of cv_l2 Cox and logistic!
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    tau_rot, _, h_rot, _ = _fit_ridge_cox_cloglog_hazards(
        Z_tr @ Q, t_tr, (ev_tr == 1) & (t_tr < 1.0), is_censoring=False, Z_eval=Z_va @ Q, l2=6.0, cv_l2=True
    )
    assert np.array_equal(tau_cv, tau_rot)
    assert float(np.max(np.abs(h_cv - h_rot))) <= 1e-7

    y_bin = (rng.uniform(size=n_tr) < 1.0 / (1.0 + np.exp(-0.9 * Z_tr[:, 0]))).astype(np.float64)
    p0 = _fit_ridge_logistic(Z_tr, y_bin, Z_va, l2=3.0, cv_l2=True)
    p_rot = _fit_ridge_logistic(Z_tr @ Q, y_bin, Z_va @ Q, l2=3.0, cv_l2=True)
    p_flip = _fit_ridge_logistic(Z_tr, 1.0 - y_bin, Z_va, l2=3.0, cv_l2=True)
    assert float(np.max(np.abs(p0 - p_rot))) <= 1e-8
    assert float(np.max(np.abs(p_flip - (1.0 - p0)))) <= 1e-8


def test_aud10_m2_p1_06_continuous_regime_b_validate_and_bounded_strict_guard():
    """AUD10-M2-P1-06: Continuous Regime B positivity abstention validates cleanly with fold_arm_tr_support_metrics=None, while bounded binary/RMST Regime B/C still strictly require it."""
    # 1. Live end-to-end continuous discrete positivity trap -> Regime B with fold_arm_tr_support_metrics=None
    rng = np.random.default_rng(77)
    n, nq = 200, 12
    X = rng.normal(size=(n, 4))
    X[:, 0] = (rng.uniform(size=n) < 0.35).astype(np.float64)
    Xq = rng.normal(size=(nq, 4))
    Xq[:, 0] = np.array([1.0, 0.0] * (nq // 2), dtype=np.float64)
    A = np.where(X[:, 0] == 1.0, 1, rng.binomial(1, 0.5, size=n)).astype(np.int8)
    Y = 2.0 * A + 1.5 * X[:, 0] + 0.8 * X[:, 1] + rng.normal(scale=0.5, size=n)
    st = FactualStudy(
        study_id="aud10_m2_p1_06_cont_pos_trap",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
    )
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    pred = est.fit_predict(st, seed=5)
    ib = pred.extra["identification_bounds"]
    assert pred.extra["abstained"] is True
    assert pred.extra["abstention_reason"] == "treatment_positivity_violation"
    assert ib["regime"] == "B"
    assert ib["fold_arm_tr_support_metrics"] is None
    # Must pass strict validate() AND strict v3 digest cleanly!
    pred.validate(n_q=nq, outcome_type="continuous", a_ctx=A, seed=5, n_folds=3)
    d3 = _digest_v3(pred, st)
    assert isinstance(d3, str) and len(d3) == 64

    # Continuous Regime B must STILL forbid non-None fold_arm_tr_support_metrics!
    pred_bad_cont = copy.deepcopy(pred)
    pred_bad_cont.extra["identification_bounds"]["fold_arm_tr_support_metrics"] = []
    with pytest.raises(ValueError, match="fold_arm_tr_support_metrics"):
        pred_bad_cont.validate(n_q=nq, outcome_type="continuous", a_ctx=A, seed=5, n_folds=3)

    # 2. Bounded binary Regime B MUST STILL strictly reject fold_arm_tr_support_metrics=None!
    study_bin, pred_bin = _build_valid_r9_regime_b_prediction(n_rep=40)
    _validate_pred(pred_bin, study_bin)
    pred_bin_none = copy.deepcopy(pred_bin)
    pred_bin_none.extra["identification_bounds"]["fold_arm_tr_support_metrics"] = None
    with pytest.raises(ValueError, match="requires non-None identification_bounds.fold_arm_tr_support_metrics"):
        _validate_pred(pred_bin_none, study_bin)
    with pytest.raises(ValueError, match="requires identification_bounds.fold_arm_tr_support_metrics non-None"):
        _digest_v3(pred_bin_none, study_bin)


def test_aud10_m3_p0_02_archival_5a8fd576_stratified_bounds_bit_exact():
    """AUD10-M3-P0-02(a): Default stratified_bounds (use_cv_l2=False) matches archival 5a8fd576 bit-exact across Regime B/C/Cont, while use_cv_l2=True activates R10 inner-CV."""
    import subprocess
    import types
    import oci.swarm_pipeline.stratified_bounds as cur_mod

    repo_root = Path(__file__).resolve().parents[1]
    arch_src = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            "5a8fd5769d97db9aac069d4461b56c88ae3bd84b:oci/swarm_pipeline/stratified_bounds.py",
        ],
        text=True,
    )
    arch_mod = types.ModuleType("archival_5a8fd576_stratified_bounds")
    arch_mod.__package__ = "oci.swarm_pipeline"
    exec(compile(arch_src, "archival_5a8fd576_stratified_bounds.py", "exec"), arch_mod.__dict__)

    rng = np.random.default_rng(2026)
    n = 240
    X = rng.normal(size=(n, 10))
    X[:, 0] = (rng.uniform(size=n) < 0.35).astype(np.float64)
    a = np.where(X[:, 0] == 1.0, 1, rng.binomial(1, 0.5, size=n)).astype(np.int64)
    y_bin = rng.binomial(1, expit(0.5 * X[:, 1] + 0.4 * a), size=n).astype(np.float64)
    u0 = X[:, 0] == 1.0
    u1 = np.zeros(n, dtype=bool)
    folds = cur_mod._swap_symmetric_folds_local(a, 5, seed=17)
    fp0 = {int(k): (u0[folds != k], u0[folds == k]) for k in np.unique(folds)}
    fp1 = {int(k): (u1[folds != k], u1[folds == k]) for k in np.unique(folds)}

    # 1. Binary Regime B positivity violation: default use_cv_l2=False matches archival 5a8fd576 bit-exact!
    b_arch = arch_mod.compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=a,
        y_raw=y_bin,
        X_ctx=X,
        fold_partitions_arm0=fp0,
        fold_partitions_arm1=fp1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
    )
    b_cur = cur_mod.compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=a,
        y_raw=y_bin,
        X_ctx=X,
        fold_partitions_arm0=fp0,
        fold_partitions_arm1=fp1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
    )
    for key in (
        "stratified_ate_bound",
        "stratified_ate_ci_bound",
        "identified_set_ci_bound",
        "manski_ate_bound",
        "manski_ate_ci_bound",
    ):
        assert b_arch[key] == b_cur[key], f"Binary Regime B archival drift on {key}: {b_arch[key]} vs {b_cur[key]}"

    # Explicit opt-in use_cv_l2=True activates candidate regularization (distinct from fixed-penalty archive)
    b_r10 = cur_mod.compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=a,
        y_raw=y_bin,
        X_ctx=X,
        fold_partitions_arm0=fp0,
        fold_partitions_arm1=fp1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
        use_cv_l2=True,
    )
    assert b_r10["regime"] == "B" and b_r10["stratified_ate_bound"] != b_arch["stratified_ate_bound"]

    # 2. RMST Regime C conditional follow-up wall: default matches archival 5a8fd576 bit-exact!
    a_r = rng.binomial(1, 0.5, size=n).astype(np.int64)
    folds_r = cur_mod._swap_symmetric_folds_local(a_r, 5, seed=17)
    w_m = X[:, 1] > 0.8
    t_ev = rng.exponential(scale=1.2, size=n)
    t_ce = np.where((a_r == 1) & w_m, rng.uniform(0.25, 0.55, size=n), rng.exponential(scale=2.0, size=n))
    t_n = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_r = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)
    fp0_r = {
        int(k): (
            np.zeros(int(np.sum(folds_r != k)), dtype=bool),
            np.zeros(int(np.sum(folds_r == k)), dtype=bool),
        )
        for k in np.unique(folds_r)
    }
    fp1_r = {int(k): (w_m[folds_r != k], w_m[folds_r == k]) for k in np.unique(folds_r)}
    r_arch = arch_mod.compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=a_r,
        y_raw=t_n * 365.0,
        t_norm_ctx=t_n,
        ev_ctx=ev_r,
        horizon=365.0,
        X_ctx=X,
        fold_partitions_arm0=fp0_r,
        fold_partitions_arm1=fp1_r,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False,
        seed=0,
        folds=folds_r,
        fold_split_seed_effective=17,
    )
    r_cur = cur_mod.compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=a_r,
        y_raw=t_n * 365.0,
        t_norm_ctx=t_n,
        ev_ctx=ev_r,
        horizon=365.0,
        X_ctx=X,
        fold_partitions_arm0=fp0_r,
        fold_partitions_arm1=fp1_r,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False,
        seed=0,
        folds=folds_r,
        fold_split_seed_effective=17,
    )
    for key in (
        "stratified_ate_bound",
        "stratified_ate_ci_bound",
        "identified_set_ci_bound",
        "manski_ate_bound",
        "manski_ate_ci_bound",
        "pre_fallback_ate_bound",
    ):
        assert r_arch[key] == r_cur[key], f"RMST Regime C archival drift on {key}: {r_arch[key]} vs {r_cur[key]}"

    # 3. Continuous Regime B overlap ATE & SE: default matches archival 5a8fd576 bit-exact!
    y_con = 1.5 * X[:, 1] + 0.8 * a + rng.normal(scale=0.5, size=n)
    c_arch = arch_mod.compute_stratified_identification_bounds(
        outcome_type="continuous",
        a_int=a,
        y_raw=y_con,
        X_ctx=X,
        fold_partitions_arm0=fp0,
        fold_partitions_arm1=fp1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
    )
    c_cur = cur_mod.compute_stratified_identification_bounds(
        outcome_type="continuous",
        a_int=a,
        y_raw=y_con,
        X_ctx=X,
        fold_partitions_arm0=fp0,
        fold_partitions_arm1=fp1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
    )
    assert c_arch["overlap_ate_estimate"] == c_cur["overlap_ate_estimate"]
    assert c_arch["overlap_ate_se"] == c_cur["overlap_ate_se"]


