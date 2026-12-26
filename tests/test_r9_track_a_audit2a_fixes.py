"""Permanent Round 9 Track A Iter-3 regression tests covering External Astra Audit #2a (#919) & M2b (#920).

Covers:
  - P0-04 / HG9-G2-1b/c: Exact bare V35_BASE M1j (c8370880) multimodal & helper parity.
  - P0-05: Tied orthogonal (Hadamard) column-permutation invariance across wide-2way boost,
    _CanonicalFeatureAdapter, additive multi-scale 1D RKHS, and cross-modal Riesz pools.
  - P1-01: Exact 0.0 Y_va isolation & null-ATE unbiasedness under nested outcome-adaptive screening.
  - P1-02: Zero post-selection query-only CATE amplification & exact query-batch invariance.
  - P1-03: Exact box-KKT optimality & complement symmetry for Beta calibration + constant-Y fallback.
  - P1-04: Outcome-specific Stage B projection (binary midpoint-preserving [1e-5, 1-1e-5],
    RMST logit-moment eps=1e-4) + inner-CV-gated _calibrate_binary_midpoint_r9.
  - P1-07: Sparse-anchor wide-range known-unit routing & all-mention scale-relative c_tight guard.
  - P1-08: Weighted Schur-complement harmonic CATE Rao, F-calibrated quantile-bin marginal test,
    2-direction Bonferroni cross-modal Riesz, and 1/(n-1) centered sphericity reference.
  - P2-01: Guaranteed try/finally reset of _R9_CANON_GRAM_TIEBREAK ContextVar on exception.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import hadamard
from scipy.special import expit

from oci.swarm_pipeline import schema
from oci.swarm_pipeline.arm_calibration import (
    _BIN_EPS,
    _fit_beta_calibration_binary,
    calibrate_arm_predictions,
    calibrate_continuous_midpoint_once,
)
from oci.swarm_pipeline.neural_numeric import (
    EncodedMentionSet,
    fit_transform_fold_num_km,
)
from oci.swarm_pipeline.phrase_adjustment import prepare_phrase_inputs
from oci.swarm_pipeline.round3_components import _build_multipool_cross_modal_riesz_blocks
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _BlockBundle,
    _CanonicalFeatureAdapter,
    _R9_CANON_GRAM_TIEBREAK,
    _calibrate_binary_midpoint_r9,
    _fast_wide_2way_chi2_boost,
    _fit_additive_multiscale_1d_rkhs_model,
    _harmonic_1d_cate_rao_scores,
    _modality_balanced_screen_cols,
    _quantile_bin_1d_marginal_scores,
    _reconstruct_deployed_arms_fold,
    _swap_symmetric_folds,
    _with_r9_canon_tiebreak,
)
from oci.swarm_pipeline.wide_screen import select_columns


# ---------------------------------------------------------------------------
# P0-04 / HG9-G2-1b/c: Bare V35_BASE Historical Parity vs M1j (c8370880)
# ---------------------------------------------------------------------------


def test_p0_04_bare_v35_base_helper_and_phrase_parity() -> None:
    """Bare V35_BASE helpers reproduce M1j c8370880 exactly when R9 toggles are off."""
    r3 = np.random.default_rng(3)
    X80 = r3.normal(size=(128, 80))
    bf80 = _BlockBundle(
        {"manual": X80[:, :18], "longitudinal_ts": X80[:, 18:]},
        {"manual": [f"m{i}" for i in range(18)], "longitudinal_ts": [f"t{i}" for i in range(62)]},
        ("manual", "longitudinal_ts"),
    )
    assert _R9_CANON_GRAM_TIEBREAK.get() is False
    sel = _modality_balanced_screen_cols(bf80, X80, np.zeros(80), max_k=32).tolist()
    assert sel == [1, 9, 59, 69]

    # phrase_adjustment bare default disables copy-forward deduplication (HG9-G2-1c)
    pi = prepare_phrase_inputs(
        [
            schema.PatientHistory(
                notes=(
                    schema.PatientNote(day=-10, note_type="progress", text="Section A stable. Line 1."),
                    schema.PatientNote(day=-1, note_type="progress", text="Section A stable. Line 1. New acute finding."),
                )
            )
        ],
        manual=None,
    )
    assert pi.use_copy_forward_dedup is False
    assert pi.rows[0].novel == frozenset()


def test_p0_04_bare_v35_base_end_to_end_multimodal_parity() -> None:
    """Bare UnifiedCausalPipelineV35() matches frozen M1j (c8370880) on p>64 multimodal fixture."""
    r = np.random.default_rng(43)
    x = r.normal(size=(88, 10))
    q = r.normal(size=(9, 10))
    a_tr = r.binomial(1, expit(0.4 * x[:, 0])).astype(np.int64)
    y_tr = x[:, 0] + a_tr * (0.7 + 2.0 * x[:, 1]) + r.normal(size=88) * 0.3

    r777 = np.random.default_rng(777)

    def _mk_histories(n: int) -> list[schema.PatientHistory]:
        out: list[schema.PatientHistory] = []
        for _ in range(n):
            ts = {}
            for ch in range(28):
                v, w_val = r777.normal(size=2)
                ts[f"ch_{ch:02d}"] = [(-10.0, float(v)), (-1.0, float(v + w_val))]
            out.append(schema.PatientHistory(vitals=ts))
        return out

    study = schema.FactualStudy(
        study_id="p0_04_m1j_parity",
        outcome_type="continuous",
        modality="multimodal",
        n_q=9,
        histories_ctx=_mk_histories(88),
        histories_q=_mk_histories(9),
        X_manual_ctx=x,
        X_manual_q=q,
        A_ctx=a_tr,
        Y_ctx=y_tr,
    )
    pred = UnifiedCausalPipelineV35().fit_predict(study, seed=0)
    # Frozen M1j c8370880 exact synthetic parity vector (verified bit-exact to 12 decimals)
    assert abs(float(pred.ate) - 0.695323279611) <= 1e-8
    assert abs(float(pred.ate_se) - 0.210674397471) <= 1e-8
    assert abs(float(np.ptp(pred.cate)) - 5.836809703530) <= 1e-8
    assert abs(float(pred.mu0[0]) - (-0.641210098998)) <= 1e-8
    assert abs(float(pred.mu1[0]) - 0.182892279538) <= 1e-8


# ---------------------------------------------------------------------------
# P0-05: Complete Tied-Equivalence-Class Column-Permutation Invariance
# ---------------------------------------------------------------------------


def test_p0_05_hadamard_column_reversal_invariance() -> None:
    """Orthogonal tied designs yield exact 0.0 discrepancy under column reversal across Track A."""
    X = hadamard(512).astype(float)[:, 1:258]
    y = X[:, 0] * X[:, 1]
    a = np.zeros(257, dtype=np.float64)
    b = np.zeros(257, dtype=np.float64)
    tok = _R9_CANON_GRAM_TIEBREAK.set(True)
    try:
        _fast_wide_2way_chi2_boost(X, a, y)
        _fast_wide_2way_chi2_boost(X[:, ::-1], b, y)
        assert float(np.max(np.abs(a - b[::-1]))) == 0.0

        # _CanonicalFeatureAdapter on a tied Hadamard block never splits a tied equivalence class
        X64 = hadamard(64).astype(float)[:, 1:49]
        ad1 = _CanonicalFeatureAdapter(max_cols=32)
        ad2 = _CanonicalFeatureAdapter(max_cols=32)
        Z1 = ad1.fit_transform(X64, scores=np.zeros(48))
        Z2 = ad2.fit_transform(X64[:, ::-1], scores=np.zeros(48))
        assert Z1.shape == Z2.shape
        if Z1.shape[1] > 0:
            assert float(np.max(np.abs(Z1 @ Z1.T - Z2 @ Z2.T))) <= 1e-10
    finally:
        _R9_CANON_GRAM_TIEBREAK.reset(tok)

    # _fit_additive_multiscale_1d_rkhs_model on tied symmetric continuous columns
    rng = np.random.default_rng(19)
    base = rng.normal(size=(96, 1))
    # Create 20 exchangeable columns by cyclic row shifts of a common distribution
    Xc = np.column_stack([np.roll(base[:, 0], shift=k * 4) for k in range(20)])
    yc = np.sin(Xc[:, 0]) + 0.2 * rng.normal(size=96)
    sc = np.zeros(20, dtype=np.float64)  # force exact score tie
    _, va1, _ = _fit_additive_multiscale_1d_rkhs_model(
        Xc[:72], Xc[72:], None, yc[:72], None, is_binary=False, rel_scores=sc, max_cols=8
    )
    _, va2, _ = _fit_additive_multiscale_1d_rkhs_model(
        Xc[:72, ::-1], Xc[72:, ::-1], None, yc[:72], None, is_binary=False, rel_scores=sc[::-1], max_cols=8
    )
    assert float(np.max(np.abs(va1 - va2))) <= 1e-10

    # Cross-modal Riesz pool builder on tied Hadamard blocks
    H_a = hadamard(64).astype(float)[:, 1:17]
    H_b = hadamard(64).astype(float)[:, 17:33]
    X_m1 = np.hstack([H_a, H_b])
    X_m2 = np.hstack([H_a[:, ::-1], H_b[:, ::-1]])
    t_bin = (H_a[:, 0] * H_b[:, 0] > 0).astype(np.float64)
    Zf1, _, nf1, Zb1, _, nb1 = _build_multipool_cross_modal_riesz_blocks(
        X_m1, X_m1[:8], [("manual", 0, 16), ("labs", 16, 32)], None, None, t_bin
    )
    Zf2, _, nf2, Zb2, _, nb2 = _build_multipool_cross_modal_riesz_blocks(
        X_m2, X_m2[:8], [("manual", 0, 16), ("labs", 16, 32)], None, None, t_bin
    )
    assert nf1 == nf2 and nb1 == nb2
    if Zf1.shape[1] > 0:
        assert float(np.max(np.abs(Zf1 @ Zf1.T - Zf2 @ Zf2.T))) <= 1e-9


# ---------------------------------------------------------------------------
# P1-01: Outer/Inner Y_va Isolation & Null-ATE Unbiasedness
# ---------------------------------------------------------------------------


def test_p1_01_y_va_isolation_and_null_ate_unbiasedness() -> None:
    """Strictly nested outcome-adaptive screening preserves 0.0 Y_va isolation and null unbiasedness."""
    rng = np.random.default_rng(101)
    n, p = 180, 90
    X = rng.normal(size=(n, p))
    Xq = rng.normal(size=(24, p))
    # Pure null ATE (tau == 0) with strong confounding on X[:, 0] and pure prognostic X[:, 1..3]
    A = rng.binomial(1, expit(0.7 * X[:, 0] - 0.5 * X[:, 1])).astype(np.int64)
    Y = 1.5 * X[:, 0] + 1.2 * X[:, 1] - 0.8 * X[:, 2] + 0.5 * rng.normal(size=n)

    st_base = schema.FactualStudy(
        study_id="p1_01_null",
        outcome_type="continuous",
        modality="tabular_only",
        n_q=24,
        X_manual_ctx=X,
        X_manual_q=Xq,
        A_ctx=A,
        Y_ctx=Y,
    )
    est = UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=5)
    pred = est.fit_predict(st_base, seed=0)
    assert not bool(pred.extra.get("abstained", False))
    # Null ATE unbiasedness check (within 3 SE of 0.0)
    assert abs(float(pred.ate)) <= 3.0 * float(pred.ate_se)

    # Outer fold-0 Y_va isolation: perturbing Y on fold 0 by +1e5 MUST leave fold-0 e_oof exact 0.0 diff
    K_eff = int(pred.extra.get("effective_n_folds", 5))
    folds = _swap_symmetric_folds(A, K_eff, seed=17)
    e_oof_orig = np.asarray(pred.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    Y_pert = Y.copy()
    Y_pert[folds == 0] += 1e5
    st_pert = schema.FactualStudy(
        study_id="p1_01_null",
        outcome_type="continuous",
        modality="tabular_only",
        n_q=24,
        X_manual_ctx=X,
        X_manual_q=Xq,
        A_ctx=A,
        Y_ctx=Y_pert,
    )
    pred_p = est.fit_predict(st_pert, seed=0)
    e_oof_pert = np.asarray(pred_p.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    assert float(np.max(np.abs(e_oof_orig[folds == 0] - e_oof_pert[folds == 0]))) == 0.0


# ---------------------------------------------------------------------------
# P1-02: Zero Post-Selection Query-Only CATE Amplification
# ---------------------------------------------------------------------------


def test_p1_02_no_post_selection_query_cate_amplification() -> None:
    """Deployed CATE has zero query-only bag-variance multiplier and exact batch independence."""
    rng = np.random.default_rng(202)
    n = 160
    X = rng.normal(size=(n, 8))
    A = rng.binomial(1, expit(0.5 * X[:, 0])).astype(np.int64)
    Y = X[:, 0] + A * (0.5 + 1.8 * X[:, 1]) + 0.3 * rng.normal(size=n)
    Xq = X[:12].copy()

    st_full = schema.FactualStudy(
        study_id="p1_02_no_amp",
        outcome_type="continuous",
        modality="tabular_only",
        n_q=12,
        X_manual_ctx=X,
        X_manual_q=Xq,
        A_ctx=A,
        Y_ctx=Y,
    )
    est = UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=5)
    pred = est.fit_predict(st_full, seed=0)
    assert "cate_bag_kappa_est" not in pred.extra
    assert "cate_bag_kappa_est" not in (pred.extra.get("oof_selection") or {})

    # Singleton and reversed query batches must agree bit-for-bit
    st_one = schema.FactualStudy(
        study_id="p1_02_no_amp",
        outcome_type="continuous",
        modality="tabular_only",
        n_q=1,
        X_manual_ctx=X,
        X_manual_q=Xq[:1],
        A_ctx=A,
        Y_ctx=Y,
    )
    st_rev = schema.FactualStudy(
        study_id="p1_02_no_amp",
        outcome_type="continuous",
        modality="tabular_only",
        n_q=12,
        X_manual_ctx=X,
        X_manual_q=Xq[::-1].copy(),
        A_ctx=A,
        Y_ctx=Y,
    )
    p_one = est.fit_predict(st_one, seed=0)
    p_rev = est.fit_predict(st_rev, seed=0)
    assert float(abs(p_one.cate[0] - pred.cate[0])) == 0.0
    assert float(np.max(np.abs(p_rev.cate[::-1] - pred.cate))) == 0.0
    assert float(np.max(np.abs(p_rev.mu0[::-1] - pred.mu0))) == 0.0
    assert float(np.max(np.abs(p_rev.mu1[::-1] - pred.mu1))) == 0.0


# ---------------------------------------------------------------------------
# P1-03: Beta Calibration Exact Box-KKT & Constant Continuous Outcome
# ---------------------------------------------------------------------------


def test_p1_03_beta_kkt_and_constant_continuous_outcome() -> None:
    """Beta calibration satisfies exact box KKT & complement symmetry; constant Y returns exact constant."""
    p = np.linspace(0.001, 0.999, 200)
    yb = (p > 0.2).astype(np.float64)
    w = np.ones_like(p)
    a_f, b1_f, b2_f = _fit_beta_calibration_binary(p, yb, w)
    pc = np.clip(p, _BIN_EPS, 1.0 - _BIN_EPS)
    lp, lq = np.log(pc), np.log1p(-pc)
    th = a_f + b1_f * lp - b2_f * lq
    ph = expit(th)
    b_mid = 0.5 * (b1_f + b2_f)
    b_diff = b1_f - b2_f
    obj_f = (
        float(np.mean(np.logaddexp(0.0, th) - yb * th))
        + 0.5 * 1e-4 * a_f * a_f
        + 0.5 * 1e-3 * (b_mid - 1.0) ** 2
        + 0.5 * 2e-3 * b_diff * b_diff
    )
    g_a = float(np.mean(ph - yb)) + 1e-4 * a_f
    assert obj_f < 0.088
    assert abs(g_a) < 1e-7
    assert 0.25 <= b1_f <= 3.0 and 0.25 <= b2_f <= 3.0

    # Complement swap symmetry (p, y) -> (1 - p, 1 - y) maps (a, b1, b2) -> (-a, b2, b1)
    a_r, b1_r, b2_r = _fit_beta_calibration_binary(1.0 - p, 1.0 - yb, w)
    assert max(abs(a_f + a_r), abs(b1_f - b2_r), abs(b2_f - b1_r)) < 1e-7

    # Constant continuous outcome Y == 17.0 returns exact 17.0
    y_const = np.full(80, 17.0, dtype=np.float64)
    pred_arb = np.linspace(0.001, 5.0, 80)
    a_mask = np.ones(80, dtype=bool)
    w_c = np.ones(80, dtype=np.float64)
    folds_c = np.arange(80) % 3
    res_arm = calibrate_arm_predictions(
        pred_arb, y_const, a_mask, w_c, folds_c, (pred_arb[:5],), outcome_type="continuous"
    )
    assert res_arm.chosen == "constant_outcome"
    assert np.all(res_arm.transformed[0] == 17.0)

    a_bin = (np.arange(80) % 2).astype(np.float64)
    bc_tr, bc_va, bc_q, diag_mid = calibrate_continuous_midpoint_once(
        pred_arb, pred_arb[:6], pred_arb[:4], np.zeros(80), a_bin, y_const, np.full(80, 0.5), folds_c
    )
    assert diag_mid["chosen"] == "constant_outcome"
    assert np.all(bc_tr == 17.0) and np.all(bc_va == 17.0) and np.all(bc_q == 17.0)


# ---------------------------------------------------------------------------
# P1-04: Outcome-Specific Stage B Projection & Gated Binary Midpoint
# ---------------------------------------------------------------------------


def test_p1_04_stage_b_projection_and_gated_binary_midpoint() -> None:
    """Binary positive-alpha uses midpoint-preserving [1e-5, 1-1e-5]; RMST uses logit-moment eps=1e-4."""
    rng = np.random.default_rng(404)
    n = 120
    b_in = rng.uniform(0.15, 0.85, size=n)
    b_va = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    b_q = b_va.copy()
    tau_in = rng.uniform(-0.15, 0.15, size=n)
    tau_va = np.array([0.04, 0.10, -0.08, 0.12, -0.04])
    tau_q = tau_va.copy()
    A_tr = (np.arange(n) % 2).astype(np.float64)
    e_in = np.full(n, 0.5)
    p_true = np.clip(b_in + (A_tr - 0.5) * tau_in, 0.02, 0.98)
    Y_bin = rng.binomial(1, p_true).astype(np.float64)

    # Binary R9 Stage B bounds are [1e-5, 1 - 1e-5] with exact contrast preservation
    m0v, m1v, m0q, m1q = _reconstruct_deployed_arms_fold(
        b_in, b_va, b_q, tau_in, tau_va, tau_q,
        A_tr, Y_bin, e_in, float(np.mean(b_in - 0.5 * tau_in)),
        float(np.mean(b_in + 0.5 * tau_in)),
        outcome_type="binary", force_constant_contrast=False, skip_binary_recal=True,
        midpoint_preserving_proj=True,
    )
    assert np.all((m0v >= 1e-5 - 1e-12) & (m0v <= 1.0 - 1e-5 + 1e-12))
    assert np.all((m1v >= 1e-5 - 1e-12) & (m1v <= 1.0 - 1e-5 + 1e-12))
    assert float(np.max(np.abs((m1v - m0v) - tau_va))) <= 1e-7
    assert float(np.max(np.abs(m0q - m0v))) == 0.0 and float(np.max(np.abs(m1q - m1v))) == 0.0

    # Inner-CV-gated binary midpoint calibration rejects noise on well-calibrated probabilities
    # and is exact swap-symmetric under A <-> 1 - A
    in_folds = np.arange(n) % 3
    bc_tr, bc_va, bc_q, diag_f = _calibrate_binary_midpoint_r9(
        b_in, b_va, b_q, tau_in, A_tr, Y_bin, e_in, in_folds
    )
    bc_tr_s, bc_va_s, bc_q_s, diag_s = _calibrate_binary_midpoint_r9(
        b_in, b_va, b_q, -tau_in, 1.0 - A_tr, Y_bin, 1.0 - e_in, in_folds
    )
    assert diag_f["chosen"] == diag_s["chosen"]
    if "beta" in diag_f:
        assert 0.50 <= float(diag_f["beta"]) <= 1.50
    assert float(np.max(np.abs(bc_va - bc_va_s))) <= 1e-12
    assert float(np.max(np.abs(bc_q - bc_q_s))) <= 1e-12


# ---------------------------------------------------------------------------
# P1-07: Sparse-Anchor Wide-Range Known-Unit Routing & All-Mention c_tight
# ---------------------------------------------------------------------------


def test_p1_07_sparse_anchor_wide_range_and_all_mention_c_tight() -> None:
    """Sparse-anchor known-unit routing accepts 100x-1000x values; same-day variation is preserved."""
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(1, 32))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    anchor = (("biomarker_x = [MASK] mg/dl", 0, "mass_conc"),)

    # 40 training patients with values in [9, 11] + 5 missing; 5 validation patients at [10, 100, 1000, 10000, 0]
    tr_vals = np.linspace(9.0, 11.0, 40)
    va_vals = np.array([10.0, 100.0, 1000.0, 10000.0, 0.0])
    all_pids = np.concatenate([np.arange(40, dtype=np.int64), np.arange(45, 50, dtype=np.int64)])
    all_vals = np.concatenate([tr_vals, va_vals])
    mset_ctx = EncodedMentionSet(
        unique_anchors=anchor,
        unique_embs=emb.copy(),
        patient_ids=all_pids,
        anchor_ids=np.zeros(len(all_pids), dtype=np.int64),
        values=all_vals,
        note_days=np.full(len(all_pids), -5.0, dtype=np.float64),
        note_pos=np.full(len(all_pids), 0.5, dtype=np.float64),
        n_patients=50,
        embed_dim=32,
        n_unique_templates=1,
    )
    mset_q = EncodedMentionSet(
        unique_anchors=anchor,
        unique_embs=emb.copy(),
        patient_ids=np.arange(5, dtype=np.int64),
        anchor_ids=np.zeros(5, dtype=np.int64),
        values=va_vals,
        note_days=np.full(5, -5.0, dtype=np.float64),
        note_pos=np.full(5, 0.5, dtype=np.float64),
        n_patients=5,
        embed_dim=32,
        n_unique_templates=1,
    )
    res = fit_transform_fold_num_km(
        mset_ctx, mset_q, np.arange(45, dtype=np.int64), np.arange(45, 50, dtype=np.int64),
        use_paraphrase_numkm=True,
    )
    # All 5 wide-range known-unit mentions must route cleanly (zero dropped to missing!)
    assert res.Z_va[1, 0] > 3.0 and res.Z_va[2, 0] > 3.0 and res.Z_va[3, 0] > 3.0
    assert res.Z_va[4, 0] < -3.0
    assert np.all(res.cad_va[:, 0] < 0.0)  # standardized missing indicator negative -> NOT missing
    assert np.all(res.cad_va[:, 1] > 0.0)  # standardized count indicator positive -> PRESENT

    # Same-day all-mention & scale-relative c_tight test:
    # 1) Tiny-scale true variation (1e-5..5e-5 -> var ~ 1.3e-10 < old 1e-9 absolute floor) on day -1
    #    paired with a same-day constant mention (2e-5 at pos 0.2, varying at pos 0.8) must survive!
    # 2) Also verify same-day varying mention at pos 0.2 + constant at pos 0.8 + varying on day -2
    #    is never collapsed as constant boilerplate.
    n_p = 40
    pids_sd = np.repeat(np.arange(n_p, dtype=np.int64), 2)
    vals_sd = np.zeros(2 * n_p, dtype=np.float64)
    vals_sd[0::2] = 2e-5
    vals_sd[1::2] = np.linspace(1e-5, 5e-5, n_p)
    mset_sd = EncodedMentionSet(
        unique_anchors=anchor,
        unique_embs=emb.copy(),
        patient_ids=pids_sd,
        anchor_ids=np.zeros(2 * n_p, dtype=np.int64),
        values=vals_sd,
        note_days=np.full(2 * n_p, -1.0, dtype=np.float64),
        note_pos=np.tile(np.array([0.2, 0.8]), n_p),
        n_patients=n_p,
        embed_dim=32,
        n_unique_templates=1,
    )
    res_sd = fit_transform_fold_num_km(
        mset_sd, mset_sd.subset_patients(np.arange(5)), np.arange(35, dtype=np.int64), np.arange(35, 40, dtype=np.int64),
        use_paraphrase_numkm=True,
    )
    assert res_sd.n_clusters_kept == 1
    assert res_sd.Z_va.shape[1] >= 1
    assert float(np.std(res_sd.Z_va[:, 0])) > 1e-3


# ---------------------------------------------------------------------------
# P1-08: Harmonic Weighted Schur Rao, Exact F-Mapping, 1/(n-1) Sphericity
# ---------------------------------------------------------------------------


def test_p1_08_weighted_schur_harmonic_rao_and_sphericity() -> None:
    """Weighted Schur-complement harmonic CATE Rao, F-calibrated quantile bins, and 1/(n-1) sphericity."""
    rng = np.random.default_rng(808)
    n, p = 180, 12
    X = rng.normal(size=(n, p))
    w_prec = rng.uniform(0.5, 4.0, size=n)
    W = rng.choice([-0.8, 0.2], size=n)  # imbalanced weights so H^T D 1 != 0 under unweighted centering
    # Pure constant contrast + heteroskedastic noise -> weighted Schur residualization invariant to constant shift
    eps = rng.normal(size=n) * 0.5
    R1 = 2.0 * W + eps
    R2 = 200.0 * W + eps  # shifting constant contrast must leave Rao score invariant!
    s1 = _harmonic_1d_cate_rao_scores(X, W, R1, w_prec)
    s2 = _harmonic_1d_cate_rao_scores(X, W, R2, w_prec)
    assert float(np.max(np.abs(s1 - s2))) <= 1e-9
    # Scaling W -> -3*W must also leave Rao score invariant
    s3 = _harmonic_1d_cate_rao_scores(X, -3.0 * W, -3.0 * (2.0 * W) + eps, w_prec)
    assert float(np.max(np.abs(s1 - s3))) <= 1e-9

    # Quantile-bin marginal score F-calibrated under small-n Gaussian null (no massive inflation)
    X_sm = rng.normal(size=(48, 20))
    y_sm = rng.normal(size=48)
    q_sc = _quantile_bin_1d_marginal_scores(X_sm, y_sm)
    assert np.all(np.isfinite(q_sc))
    assert float(np.median(q_sc)) < 3.0

    # Centered sphericity guard on isotropic Gaussian matrix uses 1/(n-1) -> does not false-trigger wide corr
    X_iso = rng.normal(size=(256, 128))
    A_iso = rng.binomial(1, 0.5, size=256)
    y_iso = rng.normal(size=256)
    keep_iso, reason_iso = select_columns(
        X_iso, A_iso, y_iso, use_correlated_screen=True
    )
    assert "corr" not in str(reason_iso)
    assert keep_iso.shape == (128,)


# ---------------------------------------------------------------------------
# P2-01: Guaranteed try/finally Reset of _R9_CANON_GRAM_TIEBREAK
# ---------------------------------------------------------------------------


def test_p2_01_canon_gram_tiebreak_resets_after_exception() -> None:
    """A raised exception inside a decorated helper never leaves _R9_CANON_GRAM_TIEBREAK leaked."""
    assert _R9_CANON_GRAM_TIEBREAK.get() is False

    @_with_r9_canon_tiebreak
    def _failing_fit(use_r9_nonlinear_screen: bool = False) -> None:
        assert _R9_CANON_GRAM_TIEBREAK.get() is True
        raise RuntimeError("simulated fold failure")

    with pytest.raises(RuntimeError, match="simulated fold failure"):
        _failing_fit(use_r9_nonlinear_screen=True)
    assert _R9_CANON_GRAM_TIEBREAK.get() is False
