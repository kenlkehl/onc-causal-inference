"""Standalone synthetic unit tests for Round 11 Track B (R11-06 Follow-Up & Positivity Walls).

Covers (100% standalone synthetic studies, ZERO benchmark imports):
  1. Off-grid RMST follow-up wall (c1 = 0.43 * H) & 1-outlier interior contamination recall via
     adaptive censoring-quantile landmarks, CUSUM boundary cut, and Clause-2 corroboration
     (_r11_adaptive_landmarks, _cusum_wall_boundary_cut, _corroborate_wall_withhold).
  2. Sparse-but-supported RMST negative control (0% false ATE abstentions).
  3. Cross-modal / partial-observation & nonlinear positivity wall sharpness recovery
     (use_r11_positivity_wall_sharp=True in joint_support.fit_fold_local_positivity_partitions_full)
     with exact A <-> 1-A swap equivariance, column-permutation invariance, and D_{-k} isolation.
  4. High-dimensional block-scaled FISTA Elastic-Net sparse confounder + wall indicator
     (_fit_fista_block_enet_logistic, _prep_r11_rmst_sparse_confounder_blocks) exact swap
     equivariance, col-perm invariance, horizon scaling, and D_{-k} fold isolation.
  5. End-to-end UnifiedCausalPipelineV35.round11_unified() .fit()/.predict()/.save()/.load()
     parity, strict v3 digest, full-arg validate(), query-batch independence, and 0.0 ULP
     legacy preset / canonical SHA-256 preservation.
"""

from __future__ import annotations

import ast
from dataclasses import replace as dc_replace
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline.followup_support import (
    _corroborate_wall_withhold,
    _cusum_wall_boundary_cut,
    _r11_adaptive_landmarks,
    evaluate_followup_query_spec,
    fit_fold_local_followup_partitions,
    screen_followup_support,
)
from oci.swarm_pipeline.joint_support import (
    _step6_fold_local_sym_pos_tree,
    fit_fold_local_positivity_partitions_full,
)
from oci.swarm_pipeline.persistence import compute_saved_state_digest
from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
    QueryCohort,
)
from oci.swarm_pipeline.stratified_bounds import (
    _fit_fista_block_enet_logistic,
    _swap_symmetric_folds_local,
    compute_stratified_identification_bounds,
)
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


# ---------------------------------------------------------------------------
# Standalone Synthetic Generators
# ---------------------------------------------------------------------------


def _validate_pred(pred: CausalPrediction, study: FactualStudy) -> None:
    pred.validate(
        study.n_q,
        study.outcome_type,
        horizon=study.rmst_horizon,
        n_ctx=study.n_ctx,
        a_ctx=study.A_ctx,
    )


def _make_offgrid_rmst_wall_study(
    *,
    n_ctx: int = 440,
    n_q: int = 32,
    seed: int = 101,
    horizon: float = 365.0,
    wall_c_frac: float = 0.43,
    n_contaminants: int = 0,
    supported_control: bool = False,
) -> tuple[FactualStudy, np.ndarray, np.ndarray]:
    """Synthetic RMST study with an off-grid arm-0 follow-up wall (or sparse supported control)."""
    rng = np.random.default_rng(seed)
    X_all = rng.normal(0.0, 1.0, size=(n_ctx + n_q, 10))
    X_ctx, X_q = X_all[:n_ctx].copy(), X_all[n_ctx:].copy()
    # Confounder driving both A and survival
    z_conf = 0.55 * X_ctx[:, 2] - 0.45 * X_ctx[:, 3]
    p_a = np.clip(expit(0.6 * z_conf), 0.15, 0.85)
    A = rng.binomial(1, p_a).astype(np.int64)
    if abs(int(np.sum(A == 1)) - n_ctx // 2) > n_ctx // 5:
        A = (np.arange(n_ctx) % 2).astype(np.int64)
        rng.shuffle(A)

    wall_ctx = X_ctx[:, 0] > 0.72  # ~23.5% wall mass
    wall_q = X_q[:, 0] > 0.72

    rate_ev = np.exp(-0.65 - 0.45 * z_conf - 0.20 * A)
    t_ev = rng.exponential(scale=1.0 / rate_ev) * horizon
    if supported_control:
        # Sparse-but-supported everywhere: G(H^- | x) >= 0.20
        t_ce = np.where(
            rng.uniform(0.0, 1.0, size=n_ctx) < 0.72,
            rng.uniform(0.25 * horizon, 0.96 * horizon, size=n_ctx),
            1.5 * horizon,
        )
    else:
        # Complement has healthy follow-up; wall on arm 0 truncates strictly at wall_c_frac * H
        t_ce = np.where(
            rng.uniform(0.0, 1.0, size=n_ctx) < 0.28,
            rng.uniform(0.20 * horizon, 0.95 * horizon, size=n_ctx),
            1.5 * horizon,
        )
        in_wall_a0 = wall_ctx & (A == 0)
        t_ce[in_wall_a0] = rng.uniform(0.18 * horizon, wall_c_frac * horizon, size=int(np.sum(in_wall_a0)))
        if n_contaminants > 0:
            # Inject exact interior boundary contaminants reaching resolved post-landmark event
            w_idx = np.flatnonzero(in_wall_a0)
            ord_hi = w_idx[np.argsort(-X_ctx[w_idx, 0])]
            for c_i in ord_hi[: min(n_contaminants, len(ord_hi))]:
                t_ce[c_i] = 0.90 * horizon
                t_ev[c_i] = min(0.82 * horizon, (wall_c_frac + 0.30) * horizon)

    t_obs = np.minimum(np.minimum(t_ev, t_ce), horizon)
    ev = ((t_ev <= t_ce) & (t_ev < horizon)).astype(np.int8)
    study = FactualStudy(
        study_id=f"synth_r11_rmst_{seed}_{wall_c_frac:.2f}_{n_contaminants}_{int(supported_control)}",
        modality="tabular_only",
        outcome_type="rmst",
        X_manual_ctx=X_ctx,
        A_ctx=A,
        Y_ctx=t_obs,
        n_q=n_q,
        X_manual_q=X_q,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=horizon,
    )
    return study, wall_ctx, wall_q


def _make_cross_modal_positivity_wall_study(
    *,
    n_ctx: int = 560,
    n_q: int = 32,
    seed: int = 77,
) -> tuple[FactualStudy, np.ndarray, np.ndarray]:
    """Synthetic binary study with a cross-modal partial-observation positivity wall (missing labs & X0 > 0)."""
    rng = np.random.default_rng(seed)
    X_all = rng.normal(0.0, 1.0, size=(n_ctx + n_q, 8))
    X_ctx, X_q = X_all[:n_ctx].copy(), X_all[n_ctx:].copy()
    has_labs_all = rng.uniform(0.0, 1.0, size=n_ctx + n_q) < 0.50
    has_labs_ctx, has_labs_q = has_labs_all[:n_ctx], has_labs_all[n_ctx:]

    # Structural arm-0 wall (~25%): labs missing AND X0 > 0.0 -> A = 1 deterministically!
    wall_ctx = (~has_labs_ctx) & (X_ctx[:, 0] > 0.0)
    wall_q = (~has_labs_q) & (X_q[:, 0] > 0.0)
    p_a = np.clip(expit(0.35 * X_ctx[:, 1] - 0.25 * X_ctx[:, 2]), 0.25, 0.75)
    A = rng.binomial(1, p_a).astype(np.int64)
    A[wall_ctx] = 1

    p_y = expit(-0.2 + 0.5 * X_ctx[:, 1] + 0.9 * A)
    Y = rng.binomial(1, p_y).astype(np.float64)

    def _mk_hists(has_l: np.ndarray, X_m: np.ndarray) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for i in range(len(has_l)):
            labs_d = {"lab_a": [(0.0, float(X_m[i, 1]))]} if bool(has_l[i]) else {}
            notes_l = [PatientNote(day=0.0, note_type="progress", text="Routine oncology clinic assessment completed.")]
            out.append(PatientHistory(notes=notes_l, labs=labs_d))
        return tuple(out)

    study = FactualStudy(
        study_id=f"synth_r11_xmodal_pos_{seed}",
        modality="multimodal",
        outcome_type="binary",
        X_manual_ctx=X_ctx,
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_q=X_q,
        histories_ctx=_mk_hists(has_labs_ctx, X_ctx),
        histories_q=_mk_hists(has_labs_q, X_q),
    )
    return study, wall_ctx, wall_q


# ---------------------------------------------------------------------------
# 1. R11-06 Unit Primitives: Adaptive Landmarks, CUSUM Cut, Clause-2 Corroboration
# ---------------------------------------------------------------------------


def test_r11_adaptive_landmarks_cardinality_and_scale_invariance() -> None:
    rng = np.random.default_rng(11)
    t_offgrid = np.concatenate([rng.uniform(0.38, 0.44, 60), rng.uniform(0.15, 0.92, 40)])
    lms = _r11_adaptive_landmarks(t_offgrid)
    assert len(lms) == 8
    assert lms == tuple(sorted(set(lms)))
    # Must contain all 4 structural anchors AND at least one off-grid landmark in (0.37, 0.46)
    for anc in (0.25, 0.50, 0.75, 0.9375):
        assert anc in lms
    assert any(0.37 <= v <= 0.46 for v in lms)
    # Empty / degenerate censoring array still yields exact cardinality 8
    lms_empty = _r11_adaptive_landmarks(np.zeros(0, dtype=np.float64))
    assert len(lms_empty) == 8


def test_r11_cusum_wall_boundary_cut_monotone_and_bounded() -> None:
    # 120 wall rows (withdrawn=1) + 280 supported rows (observed=1) with clean score separation
    n = 400
    p_in = np.concatenate([np.linspace(0.99, 0.78, 120), np.linspace(0.45, 0.05, 280)])
    w_tr = np.zeros(n, dtype=bool)
    w_tr[:120] = True
    o_tr = ~w_tr
    core_cut = 0.90
    cut = _cusum_wall_boundary_cut(p_in, w_tr, o_tr, core_cut)
    assert cut <= core_cut
    assert 0.70 <= cut <= 0.85
    # Strict monotone transform of p_in preserves exact selected row set!
    p_in_mon = np.sqrt(p_in)
    cut_mon = _cusum_wall_boundary_cut(p_in_mon, w_tr, o_tr, math.sqrt(core_cut))
    assert np.array_equal(p_in >= cut, p_in_mon >= cut_mon)


def test_r11_clause2_corroboration_contamination_and_fail_closed_guards() -> None:
    # Interior of 40 wall rows: 39 censored at 0.30..0.44, 1 boundary outlier resolved at 0.75 (0 reaching H=1.0)
    t_int = np.concatenate([np.linspace(0.28, 0.44, 39), np.array([0.75])])
    ev_int = np.concatenate([np.zeros(39, dtype=np.int8), np.array([1], dtype=np.int8)])
    # Healthy complement: 200 rows, 160 reaching H=1.0, 40 events/censors
    t_comp = np.concatenate([np.ones(160), np.linspace(0.20, 0.90, 40)])
    ev_comp = np.concatenate([np.zeros(160, dtype=np.int8), np.ones(40, dtype=np.int8)])

    # R10 (r11_active=False) vetoes on the single resolved outlier (n_res_int=1)
    wh_r10, _ = _corroborate_wall_withhold(
        t_int=t_int, ev_int=ev_int, n_elig_int=40, n_rem_int=1, n_res_int=1,
        t_det=t_int, ev_det=ev_int, n_elig_det=40, n_res_det=1,
        t_comp=t_comp, ev_comp=ev_comp, n_elig_comp=200, k_obs_comp=175,
        fraction=0.50, p_strong_adj=1e-5, r10_active=True, r11_active=False,
    )
    assert wh_r10 is False

    # R11 Clause 2 catches the contaminated wall cleanly!
    wh_r11, g_end = _corroborate_wall_withhold(
        t_int=t_int, ev_int=ev_int, n_elig_int=40, n_rem_int=1, n_res_int=1,
        t_det=t_int, ev_det=ev_int, n_elig_det=40, n_res_det=1,
        t_comp=t_comp, ev_comp=ev_comp, n_elig_comp=200, k_obs_comp=175,
        fraction=0.50, p_strong_adj=1e-5, r10_active=True, r11_active=True,
    )
    assert wh_r11 is True
    assert g_end < 0.06

    # Fail-closed guard 1: a single patient reaching H=1.0 in interior vetoes Clause 2!
    t_int_h = t_int.copy()
    t_int_h[-1] = 1.0
    ev_int_h = ev_int.copy()
    ev_int_h[-1] = 0
    wh_h, _ = _corroborate_wall_withhold(
        t_int=t_int_h, ev_int=ev_int_h, n_elig_int=40, n_rem_int=1, n_res_int=1,
        t_det=t_int_h, ev_det=ev_int_h, n_elig_det=40, n_res_det=1,
        t_comp=t_comp, ev_comp=ev_comp, n_elig_comp=200, k_obs_comp=175,
        fraction=0.50, p_strong_adj=1e-5, r10_active=True, r11_active=True,
    )
    assert wh_h is False

    # Fail-closed guard 2: weak p_strong_adj >= 0.01 vetoes Clause 2!
    wh_weak, _ = _corroborate_wall_withhold(
        t_int=t_int, ev_int=ev_int, n_elig_int=40, n_rem_int=1, n_res_int=1,
        t_det=t_int, ev_det=ev_int, n_elig_det=40, n_res_det=1,
        t_comp=t_comp, ev_comp=ev_comp, n_elig_comp=200, k_obs_comp=175,
        fraction=0.50, p_strong_adj=0.02, r10_active=True, r11_active=True,
    )
    assert wh_weak is False

    # Fail-closed guard 3: poor complement support (G_KM(H^-|comp) < 0.25) vetoes Clause 2!
    t_comp_bad = np.linspace(0.10, 0.85, 200)
    ev_comp_bad = np.zeros(200, dtype=np.int8)
    wh_comp, _ = _corroborate_wall_withhold(
        t_int=t_int, ev_int=ev_int, n_elig_int=40, n_rem_int=1, n_res_int=1,
        t_det=t_int, ev_det=ev_int, n_elig_det=40, n_res_det=1,
        t_comp=t_comp_bad, ev_comp=ev_comp_bad, n_elig_comp=200, k_obs_comp=175,
        fraction=0.50, p_strong_adj=1e-5, r10_active=True, r11_active=True,
    )
    assert wh_comp is False


# ---------------------------------------------------------------------------
# 2. Off-Grid & Contaminated RMST Wall Recall + Sparse Negative Control 0% FPR
# ---------------------------------------------------------------------------


def test_r11_offgrid_contaminated_rmst_wall_recall_and_sparse_ctrl_zero_fpr() -> None:
    # A. Off-grid wall with 1 boundary contaminant -> R11 catches it cleanly!
    st_wall, _, wall_q = _make_offgrid_rmst_wall_study(
        n_ctx=480, n_q=40, seed=202, wall_c_frac=0.43, n_contaminants=1, supported_control=False
    )
    a_w = np.asarray(st_wall.A_ctx, dtype=np.int64)
    H = float(st_wall.rmst_horizon)
    t_w = np.clip(np.asarray(st_wall.event_time_ctx, dtype=np.float64) / H, 0.0, 1.0)
    ev_w = np.asarray(st_wall.event_indicator_ctx, dtype=np.int8)
    folds_w = _swap_symmetric_folds_local(a_w, 5, seed=17)

    fs_r11 = screen_followup_support(
        st_wall, a_w, t_w, ev_w,
        folds=folds_w, interaction_screen=True, compute_fold_partitions=False,
        use_r10_followup_wall=True, use_r11_followup_wall_sharp=True,
        capture_query_spec=True,
    )
    assert len(fs_r11.hits) > 0
    assert fs_r11.query_spec is not None
    # Query model export parity: evaluate_followup_query_spec == fs_r11.warning bit-exact!
    warn_re = evaluate_followup_query_spec(fs_r11.query_spec, st_wall.X_manual_q, st_wall.histories_q, st_wall.n_q)
    assert np.array_equal(warn_re, np.asarray(fs_r11.warning, dtype=bool))
    # High query localization accuracy on the true wall
    assert float(np.mean(warn_re[wall_q])) >= 0.70
    assert float(np.mean(~warn_re[~wall_q])) >= 0.85

    # B. Sparse-but-supported negative control across 3 seeds -> 0/3 false hits!
    for s_ctrl in (301, 302, 303):
        st_c, _, _ = _make_offgrid_rmst_wall_study(
            n_ctx=380, n_q=16, seed=s_ctrl, supported_control=True
        )
        a_c = np.asarray(st_c.A_ctx, dtype=np.int64)
        t_c = np.clip(np.asarray(st_c.event_time_ctx, dtype=np.float64) / float(st_c.rmst_horizon), 0.0, 1.0)
        ev_c = np.asarray(st_c.event_indicator_ctx, dtype=np.int8)
        fs_c = screen_followup_support(
            st_c, a_c, t_c, ev_c,
            folds=_swap_symmetric_folds_local(a_c, 5, seed=17),
            interaction_screen=True, compute_fold_partitions=False,
            use_r10_followup_wall=True, use_r11_followup_wall_sharp=True,
        )
        assert len(fs_c.hits) == 0, f"False RMST wall abstention on sparse control seed={s_ctrl}"


# ---------------------------------------------------------------------------
# 3. Exact Invariances: Swap Equivariance, Col-Perm, Horizon Scaling, D_{-k} Fold Isolation
# ---------------------------------------------------------------------------


def test_r11_fista_and_stratified_bounds_exact_invariances_and_zero_fold_leakage() -> None:
    rng = np.random.default_rng(42)
    # A. Direct FISTA exact sign-flip & col-perm symmetry
    X = rng.normal(size=(240, 36))
    s_y = rng.choice([-1.0, 1.0], size=240)
    w_col = np.linspace(0.8, 1.4, 36)
    b0_a, bt_a = _fit_fista_block_enet_logistic(X, s_y, 0.04 * w_col, 0.001)
    b0_b, bt_b = _fit_fista_block_enet_logistic(X, -s_y, 0.04 * w_col, 0.001)
    perm = rng.permutation(36)
    b0_p, bt_p = _fit_fista_block_enet_logistic(X[:, perm], s_y, 0.04 * w_col[perm], 0.001)
    assert abs(b0_a + b0_b) < 1e-13
    assert float(np.max(np.abs(bt_a + bt_b))) < 1e-13
    assert abs(b0_a - b0_p) < 1e-13
    assert float(np.max(np.abs(bt_a[perm] - bt_p))) < 1e-13

    # B. High-dim RMST stratified_bounds with use_r11_cross_arm_wall_strat=True:
    #    (1) Exact A <-> 1-A swap equivariance: [L', U'] == [-U, -L]
    #    (2) Exact RMST horizon scaling: H -> 2.5*H scales [L, U] by exact 2.5x
    #    (3) Strict D_{-k} fold isolation: mutating validation fold 0 labels leaves fold 0 metrics & tr predictions bit-identical!
    n = 360
    X_hd = rng.normal(size=(n, 48))
    z_c = 0.7 * X_hd[:, 0] - 0.6 * X_hd[:, 16] + 0.5 * X_hd[:, 32]
    A = rng.binomial(1, np.clip(expit(z_c), 0.15, 0.85)).astype(np.int64)
    wall = X_hd[:, 1] > 0.85
    H = 365.0
    t_ev = rng.exponential(scale=1.0 / np.exp(-0.5 - 0.4 * z_c - 0.25 * A)) * H
    t_ce = np.where(rng.uniform(size=n) < 0.25, rng.uniform(0.2 * H, 0.9 * H, size=n), 1.5 * H)
    t_ce[wall & (A == 0)] = rng.uniform(0.15 * H, 0.35 * H, size=int(np.sum(wall & (A == 0))))
    t_obs = np.minimum(np.minimum(t_ev, t_ce), H)
    t_norm = np.clip(t_obs / H, 0.0, 1.0)
    ev = ((t_ev <= t_ce) & (t_ev < H)).astype(np.int8)
    folds = _swap_symmetric_folds_local(A, 5, seed=17)

    bs = {"b0": slice(0, 16), "b1": slice(16, 32), "b2": slice(32, 48)}
    fxb = {}
    fp0, fp1 = {}, {}
    for kf in range(5):
        tr = np.flatnonzero(folds != kf)
        va = np.flatnonzero(folds == kf)
        fxb[kf] = (X_hd[tr], X_hd[va], bs)
        fp0[kf] = (wall[tr].copy(), wall[va].copy())
        fp1[kf] = (np.zeros(tr.size, dtype=bool), np.zeros(va.size, dtype=bool))

    sb_orig = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=A, y_raw=t_obs, t_norm_ctx=t_norm, ev_ctx=ev, horizon=H,
        X_ctx=None, fold_partitions_arm0=fp0, fold_partitions_arm1=fp1,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds, fold_split_seed_effective=17,
        fold_x_blocks=fxb, require_explicit_fold_partitions=True,
        use_cv_l2=True, use_r11_cross_arm_wall_strat=True,
    )
    # Swap A <-> 1 - A (and swap fp0 <-> fp1)
    folds_sw = _swap_symmetric_folds_local(1 - A, 5, seed=17)
    assert np.array_equal(folds, folds_sw)
    sb_swap = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=1 - A, y_raw=t_obs, t_norm_ctx=t_norm, ev_ctx=ev, horizon=H,
        X_ctx=None, fold_partitions_arm0=fp1, fold_partitions_arm1=fp0,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds, fold_split_seed_effective=17,
        fold_x_blocks=fxb, require_explicit_fold_partitions=True,
        use_cv_l2=True, use_r11_cross_arm_wall_strat=True,
    )
    lo_o, hi_o = sb_orig["stratified_ate_bound"]
    lo_s, hi_s = sb_swap["stratified_ate_bound"]
    assert abs(lo_s - (-hi_o)) < 1e-11
    assert abs(hi_s - (-lo_o)) < 1e-11

    # Horizon scale 2.5x
    sb_sc = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=A, y_raw=2.5 * t_obs, t_norm_ctx=t_norm, ev_ctx=ev, horizon=2.5 * H,
        X_ctx=None, fold_partitions_arm0=fp0, fold_partitions_arm1=fp1,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds, fold_split_seed_effective=17,
        fold_x_blocks=fxb, require_explicit_fold_partitions=True,
        use_cv_l2=True, use_r11_cross_arm_wall_strat=True,
    )
    assert abs(sb_sc["stratified_ate_bound"][0] - 2.5 * lo_o) < 1e-10
    assert abs(sb_sc["stratified_ate_bound"][1] - 2.5 * hi_o) < 1e-10

    # Strict D_{-k} fold isolation: mutate fold 0 validation A, T, E -> fold 0 training support metrics bit-identical!
    A_mut = A.copy()
    t_mut = t_norm.copy()
    ev_mut = ev.copy()
    va0 = np.flatnonzero(folds == 0)
    A_mut[va0] = 1 - A_mut[va0]
    t_mut[va0] = 0.05
    ev_mut[va0] = 1
    sb_mut = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=A_mut, y_raw=t_mut * H, t_norm_ctx=t_mut, ev_ctx=ev_mut, horizon=H,
        X_ctx=None, fold_partitions_arm0=fp0, fold_partitions_arm1=fp1,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds, fold_split_seed_effective=17,
        fold_x_blocks=fxb, require_explicit_fold_partitions=True,
        use_cv_l2=True, use_r11_cross_arm_wall_strat=True,
    )
    assert sb_mut["fold_arm_tr_support_metrics"][0] == sb_orig["fold_arm_tr_support_metrics"][0]


def test_r11_followup_partition_strict_fold_isolation_and_swap_symmetry() -> None:
    st, _, _ = _make_offgrid_rmst_wall_study(n_ctx=360, n_q=16, seed=404, wall_c_frac=0.43)
    a = np.asarray(st.A_ctx, dtype=np.int64)
    H = float(st.rmst_horizon)
    t_n = np.clip(np.asarray(st.event_time_ctx, dtype=np.float64) / H, 0.0, 1.0)
    ev = np.asarray(st.event_indicator_ctx, dtype=np.int8)
    folds = _swap_symmetric_folds_local(a, 5, seed=17)

    fp0, fp1, _, _ = fit_fold_local_followup_partitions(
        st, a, t_n, ev, folds=folds, interaction_screen=True,
        use_r10_followup_wall=True, use_r11_followup_wall_sharp=True,
    )
    # Swap symmetry: A <-> 1 - A swaps fp0 <-> fp1 bit-identically!
    st_sw = dc_replace(st, A_ctx=(1 - a).astype(np.int64))
    fp0_s, fp1_s, _, _ = fit_fold_local_followup_partitions(
        st_sw, 1 - a, t_n, ev, folds=folds, interaction_screen=True,
        use_r10_followup_wall=True, use_r11_followup_wall_sharp=True,
    )
    for k in range(5):
        assert np.array_equal(fp0[k][0], fp1_s[k][0])
        assert np.array_equal(fp0[k][1], fp1_s[k][1])
        assert np.array_equal(fp1[k][0], fp0_s[k][0])
        assert np.array_equal(fp1[k][1], fp0_s[k][1])

    # D_{-k} fold isolation: mutate fold 0 validation labels -> fold 0 partition (u_tr, u_va) bit-identical!
    a_mut = a.copy()
    t_mut = t_n.copy()
    ev_mut = ev.copy()
    va0 = np.flatnonzero(folds == 0)
    a_mut[va0] = 1 - a_mut[va0]
    t_mut[va0] = 0.02
    ev_mut[va0] = 0
    st_m = dc_replace(st, A_ctx=a_mut, Y_ctx=t_mut * H, event_time_ctx=t_mut * H, event_indicator_ctx=ev_mut)
    fp0_m, fp1_m, _, _ = fit_fold_local_followup_partitions(
        st_m, a_mut, t_mut, ev_mut, folds=folds, interaction_screen=True,
        use_r10_followup_wall=True, use_r11_followup_wall_sharp=True,
    )
    assert np.array_equal(fp0[0][0], fp0_m[0][0])
    assert np.array_equal(fp0[0][1], fp0_m[0][1])
    assert np.array_equal(fp1[0][0], fp1_m[0][0])
    assert np.array_equal(fp1[0][1], fp1_m[0][1])


# ---------------------------------------------------------------------------
# 4. Cross-Modal / Nonlinear Positivity Wall (use_r11_positivity_wall_sharp=True)
# ---------------------------------------------------------------------------


def test_r11_positivity_wall_exact_sym_tree_and_cross_modal_recovery() -> None:
    # A. Direct exact symmetry & col-perm check on _step6_fold_local_sym_pos_tree
    rng = np.random.default_rng(77)
    Xtr = rng.normal(size=(500, 28))
    Xva = rng.normal(size=(120, 28))
    wall = (Xtr[:, 0] > 0.1) & (Xtr[:, 1] > 0.1)  # ~21% nonlinear 2D wall
    a = rng.binomial(1, 0.5, size=500).astype(np.int64)
    a[wall] = 1
    u0t, u0v, u1t, u1v = _step6_fold_local_sym_pos_tree(Xtr, Xva, a)
    assert int(u0t.sum()) >= 50
    assert int(u1t.sum()) == 0
    s0t, s0v, s1t, s1v = _step6_fold_local_sym_pos_tree(Xtr, Xva, 1 - a)
    assert np.array_equal(u0t, s1t) and np.array_equal(u0v, s1v)
    assert np.array_equal(u1t, s0t) and np.array_equal(u1v, s0v)
    perm = rng.permutation(28)
    p0t, p0v, p1t, p1v = _step6_fold_local_sym_pos_tree(Xtr[:, perm], Xva[:, perm], a)
    assert np.array_equal(u0t, p0t) and np.array_equal(u0v, p0v)

    # B. Cross-modal partial-observation positivity wall: R11 recovers supported_mass_arm0 > 0.55!
    st_xm, _, _ = _make_cross_modal_positivity_wall_study(n_ctx=560, n_q=24, seed=88)
    a_xm = np.asarray(st_xm.A_ctx, dtype=np.int64)
    folds_xm = _swap_symmetric_folds_local(a_xm, 5, seed=17)
    has_l = np.array([1.0 if h.labs else 0.0 for h in st_xm.histories_ctx], dtype=np.float64)
    X_comb = np.column_stack([st_xm.X_manual_ctx, has_l])
    fxb_xm = {
        kf: (X_comb[folds_xm != kf], X_comb[folds_xm == kf], {"all": slice(0, X_comb.shape[1])})
        for kf in range(5)
    }
    fp0_r11, fp1_r11 = fit_fold_local_positivity_partitions_full(
        st_xm, None, folds_xm, fold_x_blocks=fxb_xm, ov_margin=0.025,
        use_r11_positivity_wall_sharp=True,
    )
    sb_r11 = compute_stratified_identification_bounds(
        outcome_type="binary", a_int=a_xm, y_raw=np.asarray(st_xm.Y_ctx, dtype=np.float64),
        X_ctx=None, fold_partitions_arm0=fp0_r11, fold_partitions_arm1=fp1_r11,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True, seed=0, folds=folds_xm, fold_split_seed_effective=17,
        fold_x_blocks=fxb_xm, require_explicit_fold_partitions=True, use_cv_l2=True,
    )
    assert sb_r11["supported_mass_arm0"] >= 0.55
    assert sb_r11["supported_mass_arm1"] == 1.0
    assert sb_r11["bound_width_stratified"] < 0.45 * sb_r11["bound_width_manski"]

    # Strict D_{-k} fold isolation on fold 0
    va0 = np.flatnonzero(folds_xm == 0)
    a_mut = a_xm.copy()
    a_mut[va0] = 1 - a_mut[va0]
    st_xm_mut = dc_replace(st_xm, A_ctx=a_mut)
    fp0_m, fp1_m = fit_fold_local_positivity_partitions_full(
        st_xm_mut, None, folds_xm, fold_x_blocks=fxb_xm, ov_margin=0.025,
        use_r11_positivity_wall_sharp=True,
    )
    assert np.array_equal(fp0_r11[0][0], fp0_m[0][0])
    assert np.array_equal(fp0_r11[0][1], fp0_m[0][1])
    assert np.array_equal(fp1_r11[0][0], fp1_m[0][0])
    assert np.array_equal(fp1_r11[0][1], fp1_m[0][1])


# ---------------------------------------------------------------------------
# 5. End-to-End round11_unified() Persistence, Query-Batch Independence & Legacy Parity
# ---------------------------------------------------------------------------


def test_r11_round11_unified_end_to_end_persistence_and_query_independence(tmp_path: Path) -> None:
    st_rmst, _, _ = _make_offgrid_rmst_wall_study(
        n_ctx=420, n_q=20, seed=505, wall_c_frac=0.43, n_contaminants=1
    )
    est = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    assert est.use_r11_followup_wall_sharp is True
    assert est.use_r11_positivity_wall_sharp is True

    pred_fp = est.fit_predict(st_rmst, seed=0)
    _validate_pred(pred_fp, st_rmst)
    assert pred_fp.extra.get("abstained") is True
    assert pred_fp.extra.get("abstention_reason") == "insufficient_conditional_followup_support"
    dig_fp = pred_fp.digest(st_rmst.study_id, "round11_unified", version="v3", strict=True)

    # .fit() -> .save() -> .load() -> .predict() exact parity!
    est2 = UnifiedCausalPipelineV35.round11_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_rmst, seed=0)
    zp = tmp_path / "r11_rmst_wall.zip"
    est2.save(zp)
    arch_dig = compute_saved_state_digest(zp)
    est_ld = UnifiedCausalPipelineV35.load(zp, expected_digest=arch_dig)
    assert est_ld.use_r11_followup_wall_sharp is True
    assert est_ld.use_r11_positivity_wall_sharp is True

    q_full = QueryCohort.from_study(st_rmst)
    pred_mem = est2.predict(q_full)
    pred_ld = est_ld.predict(q_full)
    pred_ld.validate(
        st_rmst.n_q,
        st_rmst.outcome_type,
        horizon=st_rmst.rmst_horizon,
        n_ctx=st_rmst.n_ctx,
        a_ctx=st_rmst.A_ctx,
        allow_saved_model_summary=True,
    )
    # Exact bit-identical .fit().predict() <-> .load().predict() <-> .fit_predict() parity!
    assert pred_ld.extra.get("abstained") is True
    assert pred_ld.extra.get("abstention_reason") == pred_fp.extra.get("abstention_reason")
    ib_fp = pred_fp.extra["identification_bounds"]
    ib_mem = pred_mem.extra["identification_bounds"]
    ib_ld = pred_ld.extra["identification_bounds"]
    assert np.allclose(ib_ld["stratified_ate_bound"], ib_fp["stratified_ate_bound"], atol=0.0, rtol=0.0)
    assert np.allclose(ib_ld["manski_ate_bound"], ib_fp["manski_ate_bound"], atol=0.0, rtol=0.0)
    assert np.allclose(ib_ld["stratified_ate_bound"], ib_mem["stratified_ate_bound"], atol=0.0, rtol=0.0)
    assert list(pred_ld.extra["query_structural_supported"]) == list(pred_fp.extra["query_structural_supported"])
    assert list(pred_ld.extra["query_structural_supported"]) == list(pred_mem.extra["query_structural_supported"])

    # Exact query-batch independence: singleton row 0 == row 0 of full batch!
    pred_q0 = est_ld.predict(st_rmst.X_manual_q[:1].copy())
    qsup0 = pred_q0.extra.get("query_structural_supported")
    qsup_all = pred_ld.extra.get("query_structural_supported")
    assert qsup0 is not None and qsup_all is not None
    assert bool(qsup0[0]) == bool(qsup_all[0])


def test_r11_astra_p0_03_adaptive_screening_exact_fold_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """ASTRA11-M2-P0-03 exact regression: adaptive landmarks, eligibility & scores strictly D_{-k}-local."""
    import oci.swarm_pipeline.followup_support as fs_mod

    st, _, _ = _make_offgrid_rmst_wall_study(
        n_ctx=480, n_q=40, seed=202, wall_c_frac=0.43, n_contaminants=1, supported_control=False
    )
    a = np.asarray(st.A_ctx, dtype=np.int64)
    H = float(st.rmst_horizon)
    t_base = np.clip(np.asarray(st.event_time_ctx, dtype=np.float64) / H, 0.0, 1.0)
    ev = np.asarray(st.event_indicator_ctx, dtype=np.int8)
    folds = _swap_symmetric_folds_local(a, 5, seed=17)

    orig_lin = fs_mod._fit_eval_fold_linear_candidate
    orig_gbdt = fs_mod._fit_eval_fold_block_index_gbdt_candidate

    def _run_and_capture(t_in: np.ndarray, target_fold: int) -> tuple[fs_mod.FollowupScreen, dict[tuple[str, int], dict[str, object]]]:
        captured: dict[tuple[str, int], dict[str, object]] = {}
        call_idx = {"linear": 0, "gbdt": 0}

        def _wrap_lin(f, w_tr, o_tr, elig_tr, *args, **kwargs):
            out = orig_lin(f, w_tr, o_tr, elig_tr, *args, **kwargs)
            k_id = int(folds[f.valid[0]])
            if k_id == target_fold:
                idx_c = call_idx["linear"]
                call_idx["linear"] += 1
                captured[("linear", idx_c)] = {
                    "w_tr": w_tr.copy(),
                    "o_tr": o_tr.copy(),
                    "elig_tr": elig_tr.copy(),
                    "cut_k": out[0],
                    "p_va_k": out[2].copy(),
                    "p_q_lo_k": out[3].copy(),
                    "p_q_hi_k": out[4].copy(),
                    "core_cut_k": out[5],
                    "det_cut_k": out[6],
                }
            return out

        def _wrap_gbdt(f, w_tr, o_tr, elig_tr, *args, **kwargs):
            out = orig_gbdt(f, w_tr, o_tr, elig_tr, *args, **kwargs)
            k_id = int(folds[f.valid[0]])
            if k_id == target_fold:
                idx_c = call_idx["gbdt"]
                call_idx["gbdt"] += 1
                captured[("gbdt", idx_c)] = {
                    "w_tr": w_tr.copy(),
                    "o_tr": o_tr.copy(),
                    "elig_tr": elig_tr.copy(),
                    "cut_k": out[0],
                    "p_va_k": out[2].copy(),
                    "p_q_lo_k": out[3].copy(),
                    "p_q_hi_k": out[4].copy(),
                    "core_cut_k": out[5],
                    "det_cut_k": out[6],
                }
            return out

        monkeypatch.setattr(fs_mod, "_fit_eval_fold_linear_candidate", _wrap_lin)
        monkeypatch.setattr(fs_mod, "_fit_eval_fold_block_index_gbdt_candidate", _wrap_gbdt)
        st_run = dc_replace(st, Y_ctx=t_in * H, event_time_ctx=t_in * H)
        res = screen_followup_support(
            st_run,
            a,
            t_in,
            ev,
            folds=folds,
            interaction_screen=True,
            compute_fold_partitions=False,
            use_r10_followup_wall=True,
            use_r11_followup_wall_sharp=True,
            capture_query_spec=False,
        )
        return res, captured

    # Test Astra's exact fold-0 perturbation AND fold-3 perturbation (verifying fold-order symmetry!)
    for target_fold in (0, 3):
        t_pert = t_base.copy()
        pert_mask = (folds == target_fold) & (a == 0) & (ev == 0) & (t_base < 1.0)
        assert int(pert_mask.sum()) >= 10
        t_pert[pert_mask] = np.clip(0.8 + 0.15 * t_base[pert_mask], 0.0, 0.999)
        # Non-vacuous check: perturbation DOES shift full-arm adaptive landmarks, yet target_fold slots stay 0.0 identical!
        assert _r11_adaptive_landmarks(t_base[(a == 0) & (ev == 0) & (t_base < 1.0)]) != _r11_adaptive_landmarks(
            t_pert[(a == 0) & (ev == 0) & (t_pert < 1.0)]
        )
        tr_m = folds != target_fold
        assert fs_mod._r11_adaptive_landmark_slots(
            t_base[tr_m][(a[tr_m] == 0) & (ev[tr_m] == 0) & (t_base[tr_m] < 1.0)]
        ) == fs_mod._r11_adaptive_landmark_slots(
            t_pert[tr_m][(a[tr_m] == 0) & (ev[tr_m] == 0) & (t_pert[tr_m] < 1.0)]
        )

        fs1, cap1 = _run_and_capture(t_base, target_fold)
        fs2, cap2 = _run_and_capture(t_pert, target_fold)

        # Non-vacuous wall detection + explicit slot correspondence
        assert len(fs1.hits) > 0 and len(fs2.hits) > 0
        hit0 = fs1.hits[0][0]
        assert "landmark_slot" in hit0 and "fold_landmark_fractions" in hit0
        assert len(hit0["fold_landmark_fractions"]) == 5

        for fam in ("linear", "gbdt"):
            keys1 = sorted(k for k in cap1 if k[0] == fam)
            keys2 = sorted(k for k in cap2 if k[0] == fam)
            assert len(keys1) >= 8 and len(keys1) == len(keys2)
            max_va_diff = 0.0
            for i_c in range(len(keys1)):
                c1 = cap1[(fam, i_c)]
                c2 = cap2[(fam, i_c)]
                assert np.array_equal(c1["w_tr"], c2["w_tr"]), f"fold {target_fold} {fam} call {i_c} w_tr changed"
                assert np.array_equal(c1["o_tr"], c2["o_tr"]), f"fold {target_fold} {fam} call {i_c} o_tr changed"
                assert np.array_equal(c1["elig_tr"], c2["elig_tr"]), f"fold {target_fold} {fam} call {i_c} elig_tr changed"
                assert c1["cut_k"] == c2["cut_k"]
                assert c1["core_cut_k"] == c2["core_cut_k"]
                assert c1["det_cut_k"] == c2["det_cut_k"]
                max_va_diff = max(max_va_diff, float(np.max(np.abs(c1["p_va_k"] - c2["p_va_k"]))))
                assert np.array_equal(c1["p_va_k"], c2["p_va_k"])
                assert np.array_equal(c1["p_q_lo_k"], c2["p_q_lo_k"])
                assert np.array_equal(c1["p_q_hi_k"], c2["p_q_hi_k"])
            assert max_va_diff == 0.0

    # Also verify bit-exact query export parity on the unperturbed study
    monkeypatch.setattr(fs_mod, "_fit_eval_fold_linear_candidate", orig_lin)
    monkeypatch.setattr(fs_mod, "_fit_eval_fold_block_index_gbdt_candidate", orig_gbdt)
    fs_q = screen_followup_support(
        st,
        a,
        t_base,
        ev,
        folds=folds,
        interaction_screen=True,
        compute_fold_partitions=False,
        use_r10_followup_wall=True,
        use_r11_followup_wall_sharp=True,
        capture_query_spec=True,
    )
    assert len(fs_q.hits) > 0 and fs_q.query_spec is not None
    assert np.array_equal(
        evaluate_followup_query_spec(fs_q.query_spec, st.X_manual_q, st.histories_q, st.n_q),
        np.asarray(fs_q.warning, dtype=bool),
    )


def test_r11_legacy_presets_exact_config_digests_and_ast_hygiene() -> None:
    from scripts.swarm import run_r11_dev_sweep as dev

    est_def = UnifiedCausalPipelineV35()
    est_r10 = UnifiedCausalPipelineV35.round10_unified()
    est_r9 = UnifiedCausalPipelineV35.round9_unified()
    est_v35 = UnifiedCausalPipelineV35.v35_base()
    est_r11 = UnifiedCausalPipelineV35.round11_unified()

    # Legacy presets default False and omit use_r11_* from _export_estimator_config
    for e in (est_def, est_r10, est_r9, est_v35):
        assert e.use_r11_followup_wall_sharp is False
        assert e.use_r11_positivity_wall_sharp is False
        cfg = e._export_estimator_config()
        assert "use_r11_followup_wall_sharp" not in cfg
        assert "use_r11_positivity_wall_sharp" not in cfg

    # Canonical SHA-256s unchanged to the exact hex digit!
    assert (
        dev._compute_estimator_config_sha256(est_v35, "v35_base")
        == "3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3"
    )
    assert (
        dev._compute_estimator_config_sha256(est_r9, "round9_unified")
        == "dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3"
    )
    r10_hex = "c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8"
    assert dev._compute_estimator_config_sha256(est_def, "round10_unified") == r10_hex
    assert dev._compute_estimator_config_sha256(est_r10, "round10_unified") == r10_hex
    assert dev._compute_estimator_config_sha256(est_r11, "round11_unified") != r10_hex

    # Zero np.empty( AST check across all Track B modified files
    repo = Path(__file__).resolve().parent.parent
    for rel in (
        "oci/swarm_pipeline/followup_support.py",
        "oci/swarm_pipeline/joint_support.py",
        "oci/swarm_pipeline/stratified_bounds.py",
        "oci/swarm_pipeline/unified_v3.py",
        "oci/swarm_pipeline/persistence.py",
    ):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("empty", "empty_like") and isinstance(node.func.value, ast.Name):
                    if node.func.value.id in ("np", "numpy"):
                        raise AssertionError(f"Disallowed np.{node.func.attr} in {rel}:{node.lineno}")
