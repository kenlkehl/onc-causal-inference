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

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest
from scipy import stats as sp_stats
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
from oci.swarm_pipeline.round3_components import (
    _build_multipool_cross_modal_riesz_blocks,
    _fit_tan_anchored_bal,
    _strict_xa_loo_propensity,
    fit_calibrated_riesz_sl_arm,
)
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _BlockBundle,
    _CanonicalFeatureAdapter,
    _PooledRMSTCensorModel,
    _R9_CANON_GRAM_TIEBREAK,
    _calibrate_binary_midpoint_r9,
    _fast_wide_2way_chi2_boost,
    _fit_additive_multiscale_1d_rkhs_model,
    _fit_outer_fold_universe,
    _fit_wide_view_balanced_gibbs,
    _swap_symmetric_folds,
    _harmonic_1d_cate_rao_scores,
    _marginal_relevance_scores,
    _modality_balanced_screen_cols,
    _quantile_bin_1d_marginal_scores,
    _reconstruct_deployed_arms_fold,
    _solve_simplex_slsqp,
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
    """Bare UnifiedCausalPipelineV35() matches live historical M1j (c8370880) in the same environment.

    P2-02B: BLAS/torch/OpenMP differences across hosts/sandboxes can shift the 3rd decimal
    of the neural multimodal reference identically on BOTH M1j c8370880 and HEAD (e.g.,
    0.695323279611 on this host vs 0.692924589737 in read-only CPU sandbox). Replaying
    historical M1j c8370880 live from git in the identical runtime environment proves exact
    zero-drift parity regardless of host math libraries.
    """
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
    pred = UnifiedCausalPipelineV35.v35_base(n_fold_jobs=1).fit_predict(study, seed=0)

    repo_root = Path(__file__).resolve().parents[1]
    has_m1j = (
        subprocess.run(
            ["git", "-C", str(repo_root), "cat-file", "-e", "c8370880^{commit}"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    if has_m1j:
        with tempfile.TemporaryDirectory() as td:
            tar_path = os.path.join(td, "m1j_oci.tar")
            with open(tar_path, "wb") as tf:
                subprocess.run(
                    ["git", "-C", str(repo_root), "archive", "c8370880", "--", "oci"],
                    stdout=tf,
                    check=True,
                )
            subprocess.run(["tar", "-xf", tar_path, "-C", td], check=True)
            replay_code = (
                "import json, numpy as np\n"
                "from scipy.special import expit\n"
                "from oci.swarm_pipeline import schema\n"
                "from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35\n"
                "r = np.random.default_rng(43)\n"
                "x = r.normal(size=(88, 10)); q = r.normal(size=(9, 10))\n"
                "a_tr = r.binomial(1, expit(0.4 * x[:, 0])).astype(np.int64)\n"
                "y_tr = x[:, 0] + a_tr * (0.7 + 2.0 * x[:, 1]) + r.normal(size=88) * 0.3\n"
                "r777 = np.random.default_rng(777)\n"
                "def _mk(n):\n"
                "    out = []\n"
                "    for _ in range(n):\n"
                "        ts = {}\n"
                "        for ch in range(28):\n"
                "            v, w_val = r777.normal(size=2)\n"
                "            ts[f'ch_{ch:02d}'] = [(-10.0, float(v)), (-1.0, float(v + w_val))]\n"
                "        out.append(schema.PatientHistory(vitals=ts))\n"
                "    return out\n"
                "st = schema.FactualStudy(study_id='p0_04_m1j_parity', outcome_type='continuous',\n"
                "    modality='multimodal', n_q=9, histories_ctx=_mk(88), histories_q=_mk(9),\n"
                "    X_manual_ctx=x, X_manual_q=q, A_ctx=a_tr, Y_ctx=y_tr)\n"
                "p = UnifiedCausalPipelineV35(n_fold_jobs=1).fit_predict(st, seed=0)\n"
                "print(json.dumps({'ate': float(p.ate), 'ate_se': float(p.ate_se),\n"
                "    'ptp': float(np.ptp(p.cate)), 'mu0': [float(v) for v in p.mu0],\n"
                "    'mu1': [float(v) for v in p.mu1], 'cate': [float(v) for v in p.cate]}))\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = td
            out_s = subprocess.check_output([sys.executable, "-c", replay_code], env=env, cwd=td, text=True)
            ref = json.loads(out_s.strip().splitlines()[-1])
        assert abs(float(pred.ate) - ref["ate"]) <= 1e-9
        assert abs(float(pred.ate_se) - ref["ate_se"]) <= 1e-9
        assert abs(float(np.ptp(pred.cate)) - ref["ptp"]) <= 1e-8
        assert float(np.max(np.abs(pred.mu0 - np.asarray(ref["mu0"])))) <= 1e-8
        assert float(np.max(np.abs(pred.mu1 - np.asarray(ref["mu1"])))) <= 1e-8
        assert float(np.max(np.abs(pred.cate - np.asarray(ref["cate"])))) <= 1e-8
    else:
        # Fallback when running outside a git repository
        assert np.isfinite(pred.ate) and np.isfinite(pred.ate_se) and pred.ate_se > 0.0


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


# ---------------------------------------------------------------------------
# Audit #2b (P1-01B, P1-02B, P1-03B, P1-05B, P2-03B) Regressions
# ---------------------------------------------------------------------------


def test_p1_01b_direct_riesz_screening_zero_y_tr_dependence() -> None:
    """Direct cross-modal Riesz screening uses strictly (X, A)-only LOO propensity (zero Y_tr contact)."""
    rng = np.random.default_rng(101)
    n, d1, d2 = 160, 6, 6
    X1 = rng.normal(size=(n, d1))
    X2 = rng.normal(size=(n, d2))
    X = np.hstack([X1, X2])
    pools = [("tab", 0, d1), ("txt", d1, d1 + d2)]
    A = rng.binomial(1, expit(0.5 * X1[:, 0] + 0.9 * X1[:, 0] * X2[:, 0])).astype(np.float64)

    # 1. Exact O(d_p) orthogonal rotation invariance and A <-> 1 - A swap equivariance
    Q1, _ = np.linalg.qr(rng.normal(size=(d1, d1)))
    Q2, _ = np.linalg.qr(rng.normal(size=(d2, d2)))
    X_rot = np.hstack([X1 @ Q1, X2 @ Q2])
    e_xa = _strict_xa_loo_propensity(X, pools, None, A)
    e_xa_rot = _strict_xa_loo_propensity(X_rot, pools, None, A)
    e_xa_swap = _strict_xa_loo_propensity(X, pools, None, 1.0 - A)
    assert float(np.max(np.abs(e_xa - e_xa_rot))) <= 1e-12
    assert float(np.max(np.abs((1.0 - e_xa) - e_xa_swap))) <= 1e-12

    # 2. Perturbing outcome-adaptive propensity anchors (simulating Y_tr shifts at fixed X, A)
    #    must leave direct cross-modal basis selection bit-for-bit identical!
    in_folds = np.arange(n) % 3
    e_anchor_1 = np.clip(expit(0.4 * X1[:, 0]), 0.05, 0.95)
    e_anchor_2 = np.clip(expit(-0.8 * X2[:, 1] + 0.7 * X1[:, 2]), 0.05, 0.95)
    seen_1: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    seen_2: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    target_map = seen_1
    import oci.swarm_pipeline.round3_components as r3c

    orig_build = r3c._build_multipool_cross_modal_riesz_blocks

    def _spy_build(*args, **kwargs):
        out = orig_build(*args, **kwargs)
        key = np.asarray(args[0], dtype=np.float64).tobytes()
        target_map[key] = (out[0].copy(), out[3].copy())
        return out

    r3c._build_multipool_cross_modal_riesz_blocks = _spy_build
    try:
        fit_calibrated_riesz_sl_arm(
            X, X[:12], e_anchor_1, e_anchor_1[:12], A, in_folds,
            eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            include_cross_modal_interactions=True, pool_slices=pools,
            t_phys_tr=A, e_phys_tr_in=e_anchor_1,
        )
        target_map = seen_2
        fit_calibrated_riesz_sl_arm(
            X, X[:12], e_anchor_2, e_anchor_2[:12], A, in_folds,
            eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            include_cross_modal_interactions=True, pool_slices=pools,
            t_phys_tr=A, e_phys_tr_in=e_anchor_2,
        )
    finally:
        r3c._build_multipool_cross_modal_riesz_blocks = orig_build

    common_keys = set(seen_1) & set(seen_2)
    assert len(common_keys) >= 6
    assert any(seen_1[k_b][0].shape[1] > 0 or seen_1[k_b][1].shape[1] > 0 for k_b in common_keys)
    for k_b in common_keys:
        assert np.array_equal(seen_1[k_b][0], seen_2[k_b][0])
        assert np.array_equal(seen_1[k_b][1], seen_2[k_b][1])


def test_p1_02b_bagged_risk_strict_itr_only_external_nuisances() -> None:
    """Bagged-risk ranking passes strictly itr_m-fitted external nuisances (zero outer-tr leakage)."""
    rng = np.random.default_rng(102)
    n_tr, n_va, n_q, p = 150, 20, 10, 80
    X_tr = rng.normal(size=(n_tr, p))
    X_va = rng.normal(size=(n_va, p))
    X_q = rng.normal(size=(n_q, p))
    A_tr = rng.binomial(1, expit(0.5 * X_tr[:, 0])).astype(np.int64)
    Y_tr = X_tr[:, 0] + A_tr * (0.5 + 1.5 * X_tr[:, 1]) + 0.3 * rng.normal(size=n_tr)
    in_folds = _swap_symmetric_folds(A_tr, 3, seed=7)

    # Perturb ONLY inner fold 0 (iva = in_folds == 0) outcomes drastically; inner fold 0's
    # itr_0-fitted external va expert predictions (c_va_in_sub[0]) must be BIT-EXACT invariant!
    Y_tr_pert = Y_tr.copy()
    Y_tr_pert[in_folds == 0] += 50.0

    names = tuple(f"m{j:03d}" for j in range(p))
    captured: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    import oci.swarm_pipeline.unified_v3 as u3

    orig_cate = u3._fit_cate_experts_set

    def _spy_cate(*args, **kwargs):
        # Record external nuisance inputs (e_q, mu0_q, mu1_q) on fold 0 inner expert fit
        if kwargs.get("stage_label") == "fold0_in0_cate" and args[2] is not None:
            captured.append((args[7].copy(), args[12].copy(), args[13].copy()))
        return orig_cate(*args, **kwargs)

    u3._fit_cate_experts_set = _spy_cate
    try:
        for y_use in (Y_tr, Y_tr_pert):
            keep_mask = np.zeros(p, dtype=bool)
            keep_mask[:16] = True
            bf_tr = _BlockBundle({"manual": X_tr[:, keep_mask]}, {"manual": names[:16]}, ("manual",))
            bf_va = _BlockBundle({"manual": X_va[:, keep_mask]}, {"manual": names[:16]}, ("manual",))
            bf_q = _BlockBundle({"manual": X_q[:, keep_mask]}, {"manual": names[:16]}, ("manual",))
            _fit_outer_fold_universe(
                fold_k=0,
                bf_tr=bf_tr,
                bf_va=bf_va,
                bf_q=bf_q,
                A_tr_int=A_tr,
                Y_tr_raw=y_use,
                t_tr_norm=None,
                ev_tr=None,
                outcome_type="continuous",
                mode="small",
                alpha_grid=(0.0, 0.5, 1.0),
                rmst_n_bins=8,
                cf_trees=8,
                seed=0,
                v33_deep=True,
                v34_hardened=True,
                v35_enhanced=True,
                in_folds_override=in_folds,
                use_arm_calibration=True,
                use_wide_two_tier_cate=True,
                outer_wide_keep=keep_mask,
                raw_manual_va=X_va,
            )
    finally:
        u3._fit_cate_experts_set = orig_cate

    assert len(captured) == 2
    for idx_k in range(3):
        assert float(np.max(np.abs(captured[0][idx_k] - captured[1][idx_k]))) == 0.0


def test_p1_03b_binary_midpoint_deployed_objective_exact_factorial() -> None:
    """P1-03B: Already-calibrated 5-fold binary factorial design selects identity with zero degradation."""
    b_list, tau_list, a_list, y_list, fold_list = [], [], [], [], []
    for fv in range(5):
        for b_v in (0.2, 0.8):
            for tau_v in (-0.32, 0.32):
                for a_v in (0.0, 1.0):
                    p_true = b_v + (a_v - 0.5) * tau_v
                    n_cell = 100
                    k1 = int(round(p_true * n_cell))
                    y_cell = np.concatenate([np.ones(k1), np.zeros(n_cell - k1)])
                    b_list.append(np.full(n_cell, b_v))
                    tau_list.append(np.full(n_cell, tau_v))
                    a_list.append(np.full(n_cell, a_v))
                    y_list.append(y_cell)
                    fold_list.append(np.full(n_cell, fv, dtype=np.int64))
    b_tr = np.concatenate(b_list)
    tau_tr = np.concatenate(tau_list)
    A_tr = np.concatenate(a_list)
    Y_tr = np.concatenate(y_list)
    in_folds = np.concatenate(fold_list)
    e_tr = np.full(len(Y_tr), 0.5)

    bc_tr, bc_va, bc_q, diag = _calibrate_binary_midpoint_r9(
        b_tr, b_tr[:16], b_tr[:16], tau_tr, A_tr, Y_tr, e_tr, in_folds
    )
    assert diag["chosen"] == "identity"
    assert float(np.max(np.abs(bc_tr - b_tr))) <= 1e-12
    assert abs(diag["cv_brier"]["identity"] - 0.1344) <= 1e-6

    # Exact A <-> 1 - A treatment-swap symmetry and Y <-> 1 - Y label-swap symmetry
    bc_tr_s, _, _, diag_s = _calibrate_binary_midpoint_r9(
        b_tr, b_tr[:16], b_tr[:16], -tau_tr, 1.0 - A_tr, Y_tr, 1.0 - e_tr, in_folds
    )
    bc_tr_y, _, _, diag_y = _calibrate_binary_midpoint_r9(
        1.0 - b_tr, 1.0 - b_tr[:16], 1.0 - b_tr[:16], -tau_tr, A_tr, 1.0 - Y_tr, e_tr, in_folds
    )
    assert diag_s["chosen"] == "identity" and diag_y["chosen"] == "identity"
    assert float(np.max(np.abs(bc_tr - bc_tr_s))) == 0.0
    assert float(np.max(np.abs((1.0 - bc_tr) - bc_tr_y))) <= 1e-12


def test_p1_05b_adaptive_projector_two_dir_bonferroni() -> None:
    """P1-05B: Cutoff-reversing Q in (6.635, 7.879) verifies live 2-dir Bonferroni rejection."""
    n, d = 128, 24
    rng = np.random.default_rng(283)
    # Orthonormal 24-dim tied eigenspace triggers _crossfit_adaptive_1d_projector("lin") (dim > 20)
    G = rng.normal(size=(n, d))
    G -= np.mean(G, axis=0, keepdims=True)
    Q_m, _ = np.linalg.qr(G)
    Ba = Q_m * math.sqrt(float(n))
    t_arr = (np.arange(n) % 2).astype(np.float64)
    e_tr = np.clip(0.5 + 0.08 * np.sin(np.arange(n, dtype=np.float64) * 0.3), 0.1, 0.9)
    res_arr = t_arr - e_tr

    # Exact production SeedSequence([20260908, 128, 24, 1]) cross-fitted statistic lies strictly
    # inside the cutoff-reversing band (6.635, 7.879): p_raw < 0.01 < 2 * p_raw!
    perm = np.random.default_rng(np.random.SeedSequence([20260908, n, d, 1])).permutation(n)
    I0, I1 = np.sort(perm[::2]), np.sort(perm[1::2])

    def _q_lin(v_raw: np.ndarray) -> float:
        zs = []
        for idx_val, idx_fit in ((I0, I1), (I1, I0)):
            vf = v_raw[idx_fit] - np.mean(v_raw[idx_fit])
            vv = v_raw[idx_val] - np.mean(v_raw[idx_val])
            vf_u, vv_u = vf / np.linalg.norm(vf), vv / np.linalg.norm(vv)
            w_f = Q_m[idx_fit].T @ vf_u
            w_f /= np.linalg.norm(w_f)
            q_v = Q_m[idx_val] @ w_f
            q_c = q_v - np.mean(q_v)
            zs.append(math.sqrt(len(idx_val)) * float(np.dot(q_c / np.linalg.norm(q_c), vv_u)))
        z_cf = 0.5 * (zs[0] + zs[1])
        return z_cf * z_cf

    q_t = _q_lin(t_arr)
    q_r = _q_lin(res_arr)
    best_q = max(q_t, q_r)
    p_raw = float(sp_stats.chi2.sf(best_q, df=1))
    p_adj = min(1.0, 2.0 * p_raw)
    assert 6.635 < q_t < 7.879 and 6.635 < best_q < 7.879
    assert p_raw < 0.01 < p_adj

    # Live production call: 1-dir (e_tr=None, p=p_raw<0.01) ADMITS the tied adaptive 1D projector,
    # whereas 2-dir (e_tr non-constant, p=2*p_raw>0.01) REJECTS it cleanly!
    X_other = rng.normal(size=(n, 2))
    X_all = np.hstack([Ba, X_other])
    pools = [("p0", 0, d), ("p1", d, d + 2)]
    Z_1dir, _, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X_all, X_all[:10], pools, None, None, t_arr, e_tr=None
    )
    Z_2dir, _, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X_all, X_all[:10], pools, None, None, t_arr, e_tr=e_tr
    )
    assert np.all(np.isfinite(Z_1dir)) and np.all(np.isfinite(Z_2dir))
    assert Z_1dir.shape[1] == Z_2dir.shape[1] + 1


def test_p2_03b_strict_kkt_projection_verification() -> None:
    """P2-03B: Beta calibration & tight-tol Tan balancing enforce explicit box-projected KKT checks."""
    rng = np.random.default_rng(203)
    n = 160
    Z = rng.normal(size=(n, 6))
    t = rng.binomial(1, expit(0.5 * Z[:, 0] - 0.3 * Z[:, 1])).astype(np.float64)
    eta0 = np.zeros(n, dtype=np.float64)
    alpha = _fit_tan_anchored_bal(Z, Z[:10], eta0, eta0[:10], t, lam=0.25, tight_tol=True)
    assert np.all(np.isfinite(alpha)) and np.all(alpha >= 1.0)
    # Constant/exact boundary Beta calibration still satisfies box KKT strictly
    p = np.linspace(0.01, 0.99, 120)
    y = (p > 0.3).astype(np.float64)
    a_b, b1_b, b2_b = _fit_beta_calibration_binary(p, y, np.ones(120), slope_bounds=(0.35, 2.5))
    assert np.isfinite(a_b) and 0.35 <= b1_b <= 2.5 and 0.35 <= b2_b <= 2.5


def test_iter5_shrunk_proper_gibbs_pooled_rmst_and_const_midpoint() -> None:
    """Iter-5: zero-magic-constant shrunk-proper Gibbs, pooled RMST swap/horizon, and const-tau midpoint."""
    rng = np.random.default_rng(505)
    n = 180
    W = rng.choice([-0.5, 0.5], size=n)
    true_d = rng.normal(size=n)
    rc = W * true_d + 0.5 * rng.normal(size=n)
    wp = np.ones(n, dtype=np.float64)
    # 1. Exact zero-magic-constant bagging shrinkage b_dep = 2*b_o/(1+b_o^2) & affine/sign/perm invariance
    C = np.column_stack([true_d, 3.0 * true_d + 1.5 * rng.normal(size=n)])
    P = C * W[:, None]
    w1 = _fit_wide_view_balanced_gibbs(P, C, rc, wp, ["cal", "overdisp"], non_wide_temp_mult=4.0, shrunk_proper=True)
    w_neg = _fit_wide_view_balanced_gibbs(-P, -C, -rc, wp, ["cal", "overdisp"], non_wide_temp_mult=4.0, shrunk_proper=True)
    w_sc = _fit_wide_view_balanced_gibbs(2.7 * P, 2.7 * C, 2.7 * rc, wp, ["cal", "overdisp"], non_wide_temp_mult=4.0, shrunk_proper=True)
    perm = rng.permutation(n)
    w_perm = _fit_wide_view_balanced_gibbs(P[perm], C[perm], rc[perm], wp[perm], ["cal", "overdisp"], non_wide_temp_mult=4.0, shrunk_proper=True)
    assert abs(float(np.sum(w1)) - 1.0) <= 1e-12 and np.all(w1 >= -1e-12)
    assert float(np.max(np.abs(w1 - w_neg))) <= 1e-12
    assert float(np.max(np.abs(w1 - w_sc))) <= 1e-12
    assert float(np.max(np.abs(w1 - w_perm))) <= 1e-12
    # Over-dispersed expert must receive strictly lower weight than calibrated expert
    assert float(w1[1]) > float(w1[2])

    # 2. Pooled RMST event survival (is_censor=False): exact A <-> 1 - A swap & post-horizon invariance
    X_r = rng.normal(size=(160, 6))
    A_r = rng.binomial(1, expit(0.5 * X_r[:, 0])).astype(np.float64)
    T_r = np.clip(rng.exponential(scale=0.65, size=160), 0.01, 2.0)
    ev_r = (rng.uniform(size=160) < 0.7).astype(np.int8)
    bf_r = _BlockBundle({"manual": X_r}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    pm_f = _PooledRMSTCensorModel(max_times=1000, seed=11, v35_enhanced=True, is_censor=False, use_r9_nonlinear_screen=True).fit(bf_r, A_r, T_r, ev_r)
    pm_s = _PooledRMSTCensorModel(max_times=1000, seed=11, v35_enhanced=True, is_censor=False, use_r9_nonlinear_screen=True).fit(bf_r, 1.0 - A_r, T_r, ev_r)
    T_post = np.where(T_r >= 1.0, T_r * 3.5 + 1.0, T_r)
    ev_post = np.where(T_r >= 1.0, 1 - ev_r, ev_r).astype(np.int8)
    pm_h = _PooledRMSTCensorModel(max_times=1000, seed=11, v35_enhanced=True, is_censor=False, use_r9_nonlinear_screen=True).fit(bf_r, A_r, T_post, ev_post)
    Z_f = pm_f.transform_z(bf_r)
    Z_s = pm_s.transform_z(bf_r)
    Z_h = pm_h.transform_z(bf_r)
    assert Z_f is not None and Z_s is not None and Z_h is not None
    c_f0, l_f0 = pm_f.predict_surv_and_tail_int_from_z(Z_f, np.array([0.25, 0.75]), arm_sign=-1.0)
    c_s1, l_s1 = pm_s.predict_surv_and_tail_int_from_z(Z_s, np.array([0.25, 0.75]), arm_sign=1.0)
    c_h0, l_h0 = pm_h.predict_surv_and_tail_int_from_z(Z_h, np.array([0.25, 0.75]), arm_sign=-1.0)
    assert c_f0 is not None and c_s1 is not None and c_h0 is not None
    assert float(np.max(np.abs(c_f0[0] - c_s1[0]))) <= 1e-11
    assert float(np.max(np.abs(c_f0[0] - c_h0[0]))) == 0.0
    if l_f0 is not None and l_s1 is not None and l_h0 is not None:
        assert float(np.max(np.abs(l_f0[0] - l_s1[0]))) <= 1e-11
        assert float(np.max(np.abs(l_f0[0] - l_h0[0]))) == 0.0

    # 3. _calibrate_binary_midpoint_r9(constant_contrast=True): only ("identity", "intercept_only"), zero slope attenuation
    b_m = expit(rng.normal(scale=1.1, size=180))
    tau_c = np.full(180, 0.08, dtype=np.float64)
    A_m = rng.binomial(1, 0.5, size=180).astype(np.float64)
    Y_m = rng.binomial(1, np.clip(b_m + (A_m - 0.5) * 0.25 * np.sign(b_m - 0.5), 0.02, 0.98)).astype(np.float64)
    _, _, _, d_m = _calibrate_binary_midpoint_r9(
        b_m, b_m[:10], b_m[:10], tau_c, A_m, Y_m, np.full(180, 0.5), np.arange(180) % 3, constant_contrast=True
    )
    assert d_m["chosen"] in ("identity", "intercept_only")
    assert set((d_m.get("cv_nll") or {}).keys()) <= {"identity", "intercept_only"}


def test_audit2c_track_a_remediations() -> None:
    """Audit #2c Track A fixes: P1-01C, P2-01C, P2-02C, P2-03C, P2-04C, and P2-03B."""
    import oci.swarm_pipeline.unified_v3 as u3

    rng = np.random.default_rng(2026)

    # 1. P2-01C: Scale-relative (1e-10 / -1e-10 / 1e+10) invariance & exact unit simplex sum
    n_g = 60
    W_g = rng.choice([-0.5, 0.5], size=n_g)
    d_g = rng.normal(size=n_g)
    rc_g = W_g * d_g + 0.3 * rng.normal(size=n_g)
    wp_g = np.ones(n_g, dtype=np.float64)
    C_g = np.column_stack([d_g, 2.5 * d_g + rng.normal(size=n_g)])
    P_g = C_g * W_g[:, None]
    w_1 = _fit_wide_view_balanced_gibbs(P_g, C_g, rc_g, wp_g, ["a", "b"], non_wide_temp_mult=4.0, shrunk_proper=True)
    for sc in (1e-10, -1e-10, 1e10):
        w_sc = _fit_wide_view_balanced_gibbs(
            sc * P_g, sc * C_g, sc * rc_g, wp_g, ["a", "b"], non_wide_temp_mult=4.0, shrunk_proper=True
        )
        assert float(np.max(np.abs(w_1 - w_sc))) <= 1e-14
    w_6 = _fit_wide_view_balanced_gibbs(
        np.tile(P_g, (1, 3)), np.tile(C_g, (1, 3)), rc_g, wp_g, [f"e{i}" for i in range(6)], shrunk_proper=True
    )
    assert abs(float(np.sum(w_6)) - 1.0) <= 1e-15

    # 2. P2-02C: Exact algebraic LOO intercept + full hat diagonal -> 0.0 focal self-dependence
    X_const = np.ones((24, 4), dtype=np.float64)
    t_alt = (np.arange(24) % 2).astype(np.float64)
    t_flip0 = t_alt.copy()
    t_flip0[0] = 1.0 - t_flip0[0]
    e_c1 = _strict_xa_loo_propensity(X_const, None, None, t_alt, eta_clip=0.05)
    e_c2 = _strict_xa_loo_propensity(X_const, None, None, t_flip0, eta_clip=0.05)
    assert abs(float(e_c1[0] - e_c2[0])) == 0.0
    assert abs(float(e_c1[0]) - 12.0 / 23.0) <= 1e-15
    X_var = rng.normal(size=(24, 4))
    Q_orth, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    e_v = _strict_xa_loo_propensity(X_var, None, None, t_alt, eta_clip=0.05)
    e_v_sw = _strict_xa_loo_propensity(X_var, None, None, 1.0 - t_alt, eta_clip=0.05)
    e_v_rot = _strict_xa_loo_propensity(X_var @ Q_orth, None, None, t_alt, eta_clip=0.05)
    assert float(np.max(np.abs((1.0 - e_v) - e_v_sw))) <= 1e-14
    assert float(np.max(np.abs(e_v - e_v_rot))) <= 1e-13

    # 3. P2-03C: Boundary-clipped flat midpoint (logit=-13) stays exact identity
    b_flat = np.full(60, expit(-13.0), dtype=np.float64)
    y_fl = np.ones(60, dtype=np.float64)
    y_fl[:5] = 0.0
    _, _, _, dg_fl = _calibrate_binary_midpoint_r9(
        b_flat, b_flat[:5], b_flat[:5], np.full(60, 0.32), np.ones(60), y_fl,
        np.full(60, 0.5), np.arange(60) % 3, constant_contrast=True,
    )
    assert dg_fl["chosen"] == "identity"

    # 4. P2-03B: Non-tight Tan balancing satisfies explicit box-projected KKT check
    Z_t = rng.normal(size=(160, 6))
    t_t = rng.binomial(1, expit(0.5 * Z_t[:, 0])).astype(np.float64)
    al_nt = _fit_tan_anchored_bal(Z_t, Z_t[:10], np.zeros(160), np.zeros(10), t_t, lam=0.25, tight_tol=False)
    assert np.all(np.isfinite(al_nt)) and np.all(al_nt >= 1.0)

    # 5. P2-04C: Non-default n_folds=2 on n=20/22 matches schema validator & strict v3 digest
    for n_b in (20, 22):
        rng_b = np.random.default_rng(n_b)
        X_b = rng_b.normal(size=(n_b, 4))
        A_b = np.array([0, 1] * (n_b // 2), dtype=np.int64)
        Y_b = rng_b.binomial(1, 0.5, size=n_b).astype(np.float64)
        st_b = schema.FactualStudy(
            study_id=f"p2_04c_{n_b}", outcome_type="binary", modality="tabular_only",
            n_q=6, X_manual_ctx=X_b, X_manual_q=X_b[:6], A_ctx=A_b, Y_ctx=Y_b,
        )
        est2 = UnifiedCausalPipelineV35.round9_unified(n_folds=2, n_fold_jobs=1, neural_device="cpu")
        pred_b = est2.fit_predict(st_b, seed=0)
        bnds = pred_b.extra.get("identification_bounds") or {}
        assert int(bnds["n_folds_effective"]) == 2
        pred_b.validate(6, "binary", n_ctx=n_b, a_ctx=A_b, seed=0, n_folds=2)
        assert len(pred_b.digest(st_b.study_id, "r9_unified", version="v3", strict=True)) == 64

    # 6. P1-01C: Exact 0.0 excluded-inner-fold Y[iva] isolation in binary midpoint calibration
    rng_i = np.random.default_rng(77)
    n_tr = 120
    X_tr = rng_i.normal(size=(n_tr, 6))
    X_va = rng_i.normal(size=(24, 6))
    X_q = rng_i.normal(size=(16, 6))
    A_tr = rng_i.binomial(1, expit(0.5 * X_tr[:, 0])).astype(np.int64)
    in_folds = _swap_symmetric_folds(A_tr, 3, seed=19)
    Y1 = rng_i.binomial(1, expit(0.6 * X_tr[:, 0] + 0.5 * A_tr)).astype(np.float64)
    Y2 = Y1.copy()
    iva0 = in_folds == 0
    Y1[iva0] = A_tr[iva0].astype(np.float64)
    Y2[iva0] = (1 - A_tr[iva0]).astype(np.float64)
    bf_tr = _BlockBundle({"manual": X_tr}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    bf_va = _BlockBundle({"manual": X_va}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    bf_q = _BlockBundle({"manual": X_q}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))

    orig_mid = u3._calibrate_binary_midpoint_r9
    captured: list[dict[str, np.ndarray]] = []

    def _spy_mid(b_tr, b_va, b_q, tau_tr, A_t, Y_t, e_t, inf, **kw):
        ctx = kw.get("inner_fold_ctx")
        assert ctx is not None and 0 in ctx
        idx_c, b_itr_c, e_itr_c, tau_0 = ctx[0]
        captured.append({
            "b_iva": b_tr[inf == 0].copy(),
            "b_itr": b_itr_c.copy(),
            "e_itr": e_itr_c.copy(),
            "tau_0": np.array([tau_0], dtype=np.float64),
            "Y_itr": Y_t[idx_c].copy(),
        })
        return orig_mid(b_tr, b_va, b_q, tau_tr, A_t, Y_t, e_t, inf, **kw)

    u3._calibrate_binary_midpoint_r9 = _spy_mid
    try:
        for Y_cur in (Y1, Y2):
            _fit_outer_fold_universe(
                fold_k=0, bf_tr=bf_tr, bf_va=bf_va, bf_q=bf_q,
                A_tr_int=A_tr, Y_tr_raw=Y_cur,
                t_tr_norm=None, ev_tr=None,
                outcome_type="binary", mode="full",
                alpha_grid=(0.0, 1.0), rmst_n_bins=16, cf_trees=80, seed=0,
                v33_deep=True, v34_hardened=True, v35_enhanced=True,
                in_folds_override=in_folds,
                use_arm_calibration=True, use_wide_two_tier_cate=True,
                use_r9_nonlinear_screen=True,
            )
    finally:
        u3._calibrate_binary_midpoint_r9 = orig_mid

    assert len(captured) == 2
    for key in ("b_iva", "b_itr", "e_itr", "tau_0", "Y_itr"):
        assert float(np.max(np.abs(captured[0][key] - captured[1][key]))) == 0.0
