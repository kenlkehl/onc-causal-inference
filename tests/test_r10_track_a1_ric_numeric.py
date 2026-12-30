"""Standalone synthetic unit & end-to-end tests for Round 10 Track A1 (T1a Cross-Modal RIC & T1b Scale-Aware Numeric/DINA)."""
from __future__ import annotations

import ast
from pathlib import Path
import re

import numpy as np
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.neural_numeric import (
    EncodedMentionSet,
    fit_transform_fold_num_km,
)
from oci.swarm_pipeline.round3_components import (
    fit_calibrated_riesz_sl_arm,
    fit_crossfit_xmodal_bilinear_features,
)
from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
    QueryCohort,
)
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _marginal_relevance_scores,
    _solve_simplex_slsqp,
)


def _rand_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    s = np.sign(np.diag(R))
    s[s == 0.0] = 1.0
    return np.ascontiguousarray(Q * s[None, :], dtype=np.float64)


def _auroc_binary(y: np.ndarray, scores: np.ndarray) -> float:
    y_b = np.asarray(y, dtype=np.float64) >= 0.5
    pos = scores[y_b]
    neg = scores[~y_b]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    return float(np.mean(cmp))


# ---------------------------------------------------------------------------
# 1. Hygiene, Backward Parity, Entrypoint Contract, & Probe-6 Exact No-Op
# ---------------------------------------------------------------------------


def test_r10_track_a1_hygiene_and_backward_parity() -> None:
    repo = Path(__file__).resolve().parents[1]
    # 1. Full swarm_pipeline AST lint: 0 violations in round3_components/neural_numeric/all other files;
    #    in unified_v3.py, allow ONLY the 2 pre-registration _FROZEN_UNIFIED_V3_TRUSTED_REGION_TUPLES
    #    lines (fk.mu0_q / fk.mu1_q) until @honesty-r10 registers the merged R10 AST SHA-256 tuple!
    rep = audit_estimator_source([str(repo / "oci" / "swarm_pipeline")])
    unexpected_v = [
        v for v in rep.violations
        if not (
            str(v.get("file", "")).endswith("unified_v3.py")
            and v.get("kind") == "forbidden_attribute"
            and v.get("symbol") in ("mu0_q", "mu1_q")
        )
    ]
    assert unexpected_v == [], f"Unexpected AST violations: {unexpected_v}"
    rep_a1 = audit_estimator_source([
        str(repo / "oci" / "swarm_pipeline" / "round3_components.py"),
        str(repo / "oci" / "swarm_pipeline" / "neural_numeric.py"),
    ])
    assert rep_a1.passed and rep_a1.violations == [], f"AST violations in A1 modules: {rep_a1.violations}"

    for rel in (
        "oci/swarm_pipeline/round3_components.py",
        "oci/swarm_pipeline/neural_numeric.py",
        "oci/swarm_pipeline/unified_v3.py",
    ):
        src = (repo / rel).read_text(encoding="utf-8")
        assert "np.empty(" not in src, f"Forbidden np.empty( in {rel}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("benchmarks"), f"Forbidden benchmarks import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("benchmarks"), f"Forbidden benchmarks import in {rel}"

    # 2. Entrypoint flag parity: archival v35_base() and round9_unified() preserved;
    #    default UnifiedCausalPipelineV35() matches promoted round10_unified()
    base = UnifiedCausalPipelineV35.v35_base()
    assert base.use_r10_xmodal_bilin is False
    assert base.use_r10_scale_aware_numkm is False
    assert base.use_r10_logit_dina_cate is False
    assert base.use_arm_calibration is False
    assert base.encounter_mode == "off"

    r9 = UnifiedCausalPipelineV35.round9_unified()
    assert r9.use_r10_xmodal_bilin is False
    assert r9.use_r10_scale_aware_numkm is False
    assert r9.use_r10_logit_dina_cate is False

    default_est = UnifiedCausalPipelineV35()
    r10 = UnifiedCausalPipelineV35.round10_unified()
    for est_check in (default_est, r10):
        assert est_check.use_r10_xmodal_bilin is True
        assert est_check.use_r10_scale_aware_numkm is True
        assert est_check.use_r10_logit_dina_cate is True
        assert est_check.use_r10_iv_gate_i3 is True
        assert est_check.use_r10_followup_wall is True
        assert est_check.use_r10_min_complement_mass is True
        assert est_check.use_r10_small_n_rmst is True
        assert est_check.use_r10_cate_family_eb is True
        assert est_check.use_r10_bin_logodds_cal is True
        assert est_check.use_r10_prop_null_cand is True
        # Inherits all Round 9 flags cleanly
        assert est_check.use_arm_calibration is True
        assert est_check.use_modality_presence is True
        assert est_check.encounter_mode == "sequence"
        assert est_check.use_cross_modal_riesz is True
        assert est_check.use_paraphrase_numkm is True
        assert est_check.use_r9_nonlinear_screen is True
        assert est_check.use_feasibility_gates is True

    r10_nocad = UnifiedCausalPipelineV35.round10_unified(exclude_cadence=True)
    assert r10_nocad.exclude_cadence is True
    assert r10_nocad.encounter_mode == "off"

    # 3. Probe-6 style single-modality tabular_only continuous control:
    #    Track A1 flags in isolation MUST be an exact mathematical no-op (bit-exact parity with round9_unified),
    #    and the integrated 10-flag round10_unified() entrypoint must validate cleanly!
    rng = np.random.default_rng(1006)
    n_ctx, n_q = 150, 12
    X = rng.normal(size=(n_ctx + n_q, 10))
    A = (rng.uniform(size=n_ctx) < expit(0.5 * X[:n_ctx, 0] - 0.4 * X[:n_ctx, 1])).astype(np.int8)
    Y = 1.2 + 0.8 * X[:n_ctx, 0] - 0.6 * X[:n_ctx, 1] + A * (0.4 + 0.5 * X[:n_ctx, 2]) + rng.normal(0.0, 0.7, size=n_ctx)
    st_tab = FactualStudy(
        "r10_probe6_clean_parity",
        "continuous",
        "tabular_only",
        A,
        Y,
        n_q,
        X[:n_ctx],
        X[n_ctx:],
    )
    kw = dict(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu")
    p_r9 = UnifiedCausalPipelineV35.round9_unified(**kw).fit_predict(st_tab, seed=0)
    p_r9.validate(n_q, "continuous")
    p_r10_full = UnifiedCausalPipelineV35.round10_unified(**kw).fit_predict(st_tab, seed=0)
    p_r10_full.validate(n_q, "continuous")
    # Track A1 flags in isolation MUST be an exact mathematical 0.0 no-op on single-modality
    # continuous tabular_only (holding R10 inner-local isolation fixed on both sides!).
    p_r10_no_a1 = UnifiedCausalPipelineV35.round10_unified(
        use_r10_xmodal_bilin=False,
        use_r10_scale_aware_numkm=False,
        use_r10_logit_dina_cate=False,
        **kw,
    ).fit_predict(st_tab, seed=0)
    p_r10_no_a1.validate(n_q, "continuous")
    assert abs(float(p_r10_full.ate) - float(p_r10_no_a1.ate)) == 0.0
    assert float(np.max(np.abs(p_r10_full.cate - p_r10_no_a1.cate))) == 0.0
    assert float(np.max(np.abs(p_r10_full.mu0 - p_r10_no_a1.mu0))) == 0.0
    assert float(np.max(np.abs(p_r10_full.mu1 - p_r10_no_a1.mu1))) == 0.0


# ---------------------------------------------------------------------------
# 2. T1a Unit Tests: 4 Hard Zero-Marginal Cross-Modal Regimes + Invariances
# ---------------------------------------------------------------------------


def test_t1a_crossfit_bilinear_four_hard_regimes_and_exact_invariances() -> None:
    rng = np.random.default_rng(1010)
    n_tr, n_va, n_q = 520, 200, 16
    n = n_tr + n_va + n_q

    # --- Regime (i): Dense rotated concept buried in PCs 9..20 (invisible to top-5 PCs!) ---
    # 8 huge-variance decoys (sd=3.5) + unit-variance latent u on axis 9; Pool B has 4 huge decoys + v on axis 5
    Xa_raw = np.hstack([3.5 * rng.normal(size=(n, 8)), rng.normal(size=(n, 16))])
    Xb_raw = np.hstack([3.5 * rng.normal(size=(n, 4)), rng.normal(size=(n, 8))])
    u_lat = rng.choice([-1.0, 1.0], size=n)
    v_lat = rng.choice([-1.0, 1.0], size=n)
    Xa_raw[:, 9] = u_lat
    Xb_raw[:, 5] = v_lat
    Qa = _rand_orthogonal(rng, 24)
    Qb = _rand_orthogonal(rng, 12)
    Xa = Xa_raw @ Qa
    Xb = Xb_raw @ Qb
    true_uv = u_lat * v_lat
    A = (rng.uniform(size=n) < expit(2.2 * true_uv)).astype(np.float64)
    t_tr = A[:n_tr] - float(np.mean(A[:n_tr]))

    pools_tr = [("txt_sem", Xa[:n_tr]), ("ts", Xb[:n_tr])]
    pools_va = [("txt_sem", Xa[n_tr : n_tr + n_va]), ("ts", Xb[n_tr : n_tr + n_va])]
    pools_q = [("txt_sem", Xa[n_tr + n_va :]), ("ts", Xb[n_tr + n_va :])]
    Z_tr, [Z_va, Z_q], P_tr, [P_va, P_q], diag = fit_crossfit_xmodal_bilinear_features(
        pools_tr, [pools_va, pools_q], [t_tr], return_parents=True
    )
    assert diag["n_passed"] >= 1 and diag["n_lin_pass"] >= 1, f"Failed dense rotated regime: {diag}"
    corr_va = abs(float(np.corrcoef(Z_va[:, 0], true_uv[n_tr : n_tr + n_va])[0, 1]))
    assert corr_va >= 0.72, f"Expected strong held-out recovery on buried rotated concept, got r={corr_va:.3f}"

    # Frozen model transform matches eager evaluation bit-close & satisfies exact 0.0 query-batch independence
    mod = diag["model"]
    Z_va_m, P_va_m = mod.transform(pools_va)
    Z_q_m, P_q_m = mod.transform(pools_q)
    assert float(np.max(np.abs(Z_va_m - Z_va))) < 1e-12
    assert float(np.max(np.abs(Z_q_m - Z_q))) < 1e-12
    if P_tr.shape[1] > 0:
        assert float(np.max(np.abs(P_va_m - P_va))) < 1e-12
        assert float(np.max(np.abs(P_q_m - P_q))) < 1e-12
    Z_q_one, _ = mod.transform([("txt_sem", Xa[n_tr + n_va : n_tr + n_va + 1]), ("ts", Xb[n_tr + n_va : n_tr + n_va + 1])])
    assert float(np.max(np.abs(Z_q_one - Z_q[:1]))) == 0.0

    # Exact O(d_a) x O(d_b) orthogonal-rotation invariance!
    Qa2 = _rand_orthogonal(rng, 24)
    Qb2 = _rand_orthogonal(rng, 12)
    Z_tr_rot, [Z_va_rot], _, _, d_rot = fit_crossfit_xmodal_bilinear_features(
        [("txt_sem", Xa[:n_tr] @ Qa2), ("ts", Xb[:n_tr] @ Qb2)],
        [[("txt_sem", Xa[n_tr : n_tr + n_va] @ Qa2), ("ts", Xb[n_tr : n_tr + n_va] @ Qb2)]],
        [t_tr],
    )
    assert d_rot["n_passed"] == diag["n_passed"]
    assert float(np.max(np.abs(Z_tr_rot - Z_tr))) < 1e-9
    assert float(np.max(np.abs(Z_va_rot - Z_va))) < 1e-9

    # Exact column-permutation invariance!
    pa = rng.permutation(24)
    pb = rng.permutation(12)
    Z_tr_pm, [Z_va_pm], _, _, _ = fit_crossfit_xmodal_bilinear_features(
        [("txt_sem", Xa[:n_tr][:, pa]), ("ts", Xb[:n_tr][:, pb])],
        [[("txt_sem", Xa[n_tr : n_tr + n_va][:, pa]), ("ts", Xb[n_tr : n_tr + n_va][:, pb])]],
        [t_tr],
    )
    assert float(np.max(np.abs(Z_tr_pm - Z_tr))) < 1e-9
    assert float(np.max(np.abs(Z_va_pm - Z_va))) < 1e-9

    # Exact A <-> 1 - A / target sign-flip invariance!
    Z_tr_sw, [Z_va_sw], _, _, _ = fit_crossfit_xmodal_bilinear_features(
        pools_tr, [pools_va], [-t_tr]
    )
    assert float(np.max(np.abs(Z_tr_sw - Z_tr))) < 1e-12
    assert float(np.max(np.abs(Z_va_sw - Z_va))) < 1e-12

    # --- Regime (ii): Sparse rare lexical token x lab ---
    X_lex = (rng.uniform(size=(n, 140)) < 0.15).astype(np.float64)
    X_lab = rng.normal(size=(n, 8))
    sp_sig = (X_lex[:, 97] - float(np.mean(X_lex[:, 97]))) * X_lab[:, 3]
    A_sp = (rng.uniform(size=n) < expit(3.0 * sp_sig)).astype(np.float64)
    _, [Z_va_sp], _, _, d_sp = fit_crossfit_xmodal_bilinear_features(
        [("txt_lex", X_lex[:n_tr]), ("ts", X_lab[:n_tr])],
        [[("txt_lex", X_lex[n_tr : n_tr + n_va]), ("ts", X_lab[n_tr : n_tr + n_va])]],
        [A_sp[:n_tr] - float(np.mean(A_sp[:n_tr]))],
    )
    assert d_sp["n_sp_pass"] >= 1, f"Sparse lexical x lab must fire sparse view: {d_sp}"
    assert abs(float(np.corrcoef(Z_va_sp[:, 0], sp_sig[n_tr : n_tr + n_va])[0, 1])) >= 0.70

    # --- Regime (iii): Nonlinear symmetric threshold (|L_0| > 0.85) * g_note (zero linear cov!) ---
    Xn_nl = rng.normal(size=(n, 8))
    Xl_nl = rng.normal(size=(n, 6))
    g_n = Xn_nl[:, 0]
    g_l = ((np.abs(Xl_nl[:, 0]) > 0.85).astype(np.float64) - 0.395) * 2.0  # symmetric in L_0 -> E[L_0 * g_l] == 0!
    A_nl = (rng.uniform(size=n) < expit(2.0 * g_n * g_l)).astype(np.float64)
    _, [Z_va_nl], _, _, d_nl = fit_crossfit_xmodal_bilinear_features(
        [("txt_sem", Xn_nl[:n_tr]), ("ts", Xl_nl[:n_tr])],
        [[("txt_sem", Xn_nl[n_tr : n_tr + n_va]), ("ts", Xl_nl[n_tr : n_tr + n_va])]],
        [A_nl[:n_tr] - float(np.mean(A_nl[:n_tr]))],
    )
    assert d_nl["n_rbf_pass"] >= 1, f"Nonlinear symmetric lab threshold must fire nonlinear Sym^2 view: {d_nl}"
    assert abs(float(np.corrcoef(Z_va_nl[:, 0], (g_n * g_l)[n_tr : n_tr + n_va])[0, 1])) >= 0.50
    # Verify exact O(d_a) x O(d_b) rotation invariance on the nonlinear Sym^2 view too!
    Qn_nl = _rand_orthogonal(rng, 8)
    Ql_nl = _rand_orthogonal(rng, 6)
    _, [Z_va_nl_rot], _, _, d_nl_rot = fit_crossfit_xmodal_bilinear_features(
        [("txt_sem", Xn_nl[:n_tr] @ Qn_nl), ("ts", Xl_nl[:n_tr] @ Ql_nl)],
        [[("txt_sem", Xn_nl[n_tr : n_tr + n_va] @ Qn_nl), ("ts", Xl_nl[n_tr : n_tr + n_va] @ Ql_nl)]],
        [A_nl[:n_tr] - float(np.mean(A_nl[:n_tr]))],
    )
    assert d_nl_rot["n_rbf_pass"] == d_nl["n_rbf_pass"]
    assert float(np.max(np.abs(Z_va_nl_rot - Z_va_nl))) < 1e-9

    # --- Regime (iv): modality_presence x lab ---
    X_mod = (rng.uniform(size=(n, 4)) < 0.5).astype(np.float64)
    X_tsm = rng.normal(size=(n, 6))
    mod_int = (2.0 * X_mod[:, 1] - 1.0) * X_tsm[:, 2]
    A_mod = (rng.uniform(size=n) < expit(2.0 * mod_int)).astype(np.float64)
    _, [Z_va_mod], _, _, d_mod = fit_crossfit_xmodal_bilinear_features(
        [("mod", X_mod[:n_tr]), ("ts", X_tsm[:n_tr])],
        [[("mod", X_mod[n_tr : n_tr + n_va]), ("ts", X_tsm[n_tr : n_tr + n_va])]],
        [A_mod[:n_tr] - float(np.mean(A_mod[:n_tr]))],
    )
    assert d_mod["n_passed"] >= 1
    assert abs(float(np.corrcoef(Z_va_mod[:, 0], mod_int[n_tr : n_tr + n_va])[0, 1])) >= 0.70

    # --- Additive null control: ZERO spurious cross-modal features fired ---
    A_add = (rng.uniform(size=n) < expit(1.0 * Xa_raw[:, 0] / 3.5 - 1.0 * Xb_raw[:, 0] / 3.5)).astype(np.float64)
    _, _, _, _, d_add = fit_crossfit_xmodal_bilinear_features(
        pools_tr, [pools_va], [A_add[:n_tr] - float(np.mean(A_add[:n_tr]))]
    )
    assert d_add["n_passed"] == 0, f"Spurious cross-modal feature fired on additive control: {d_add}"

    # --- Calibrated Riesz SL with use_r10_xmodal_bilin=True on buried rotated Regime (i) ---
    X_comb = np.hstack([Xa, Xb])
    p_slices = [("txt", 0, 24), ("ts", 24, 36)]
    e_null = np.full(n_tr + n_va, float(np.mean(A[:n_tr])), dtype=np.float64)
    in_f = np.arange(n_tr, dtype=np.int64) % 3

    a_r9, _, _, _ = fit_calibrated_riesz_sl_arm(
        X_comb[:n_tr], X_comb[n_tr : n_tr + n_va], e_null[:n_tr], e_null[n_tr:], A[:n_tr], in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=p_slices, use_r10_xmodal_bilin=False,
    )
    a_r10, a_in_r10, w_r10, _ = fit_calibrated_riesz_sl_arm(
        X_comb[:n_tr], X_comb[n_tr : n_tr + n_va], e_null[:n_tr], e_null[n_tr:], A[:n_tr], in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=p_slices, use_r10_xmodal_bilin=True,
    )
    uv_va = true_uv[n_tr : n_tr + n_va] - float(np.mean(true_uv[n_tr : n_tr + n_va]))
    bal_r9 = abs(float(np.mean(A[n_tr : n_tr + n_va] * a_r9 * uv_va)))
    bal_r10 = abs(float(np.mean(A[n_tr : n_tr + n_va] * a_r10 * uv_va)))
    assert "riesz_cal_cross" in w_r10 and w_r10["riesz_cal_cross"] > 0.25, f"Expected R10 cross weight: {w_r10}"
    assert bal_r10 < 0.55 * bal_r9, f"Expected R10 Riesz to slash buried rotated RIC imbalance: {bal_r10:.4f} vs {bal_r9:.4f}"

    # Exact 0.0 inner-fold I_m isolation on R10 Riesz!
    A_pert = A[:n_tr].copy()
    A_pert[in_f == 0] = 1.0 - A_pert[in_f == 0]
    _, a_in_pert, _, _ = fit_calibrated_riesz_sl_arm(
        X_comb[:n_tr], X_comb[n_tr : n_tr + n_va], e_null[:n_tr], e_null[n_tr:], A_pert, in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=p_slices, use_r10_xmodal_bilin=True,
    )
    assert float(np.max(np.abs(a_in_r10[in_f == 0] - a_in_pert[in_f == 0]))) == 0.0


# ---------------------------------------------------------------------------
# 3. T1a End-to-End Hard Zero-Marginal Note x Lab RIC (Binary, Continuous, RMST)
# ---------------------------------------------------------------------------


def _make_hard_orthog_ric_study(
    outcome_type: str,
    *,
    seed: int = 1020,
    n_ctx: int = 420,
    n_q: int = 12,
) -> tuple[FactualStudy, np.ndarray]:
    """Fresh synthetic multimodal study with pure zero-marginal note x lab RIC buried behind 8 high-variance topics."""
    rng = np.random.default_rng(seed)
    n = n_ctx + n_q

    # 10 independent Rademacher note topics (topics 0..7 are high-frequency distractors; topic 8 is the subtle RIC factor!)
    topics = rng.choice([-1.0, 1.0], size=(n, 10))
    g_note = topics[:, 8]  # orthogonal to dominant PCs 0..7!
    # 8 lab channels; lab 0..4 are noisy distractors, lab 5 is the zero-marginal RIC partner!
    labs_z = rng.normal(size=(n, 8))
    g_lab = np.where(labs_z[:, 5] >= 0.0, 1.0, -1.0)
    inter = g_note * g_lab  # E[inter | note] == 0, E[inter | lab] == 0!

    # Pure zero-marginal confounding in BOTH A and Y (true ATE == 0.0!)
    A = (rng.uniform(size=n) < expit(1.9 * inter)).astype(np.int8)
    X_man = rng.normal(size=(n, 6))

    # Build rich multi-topic notes so the RIC lexical marker sits outside top-5 SVD components
    topic_vocab = [
        ("ambulatory clinic visit review routine stable", "inpatient consultation telemetry monitoring observation"),
        ("cardiopulmonary auscultation clear bilateral lungs", "musculoskeletal joint examination mobility preserved"),
        ("gastrointestinal appetite normal weight maintained", "neurologic cranial nerves intact alert oriented"),
        ("dermatologic skin integrity normal without rash", "endocrine metabolic screening routine follow up"),
        ("hematologic peripheral smear morphology unremarkable", "renal electrolyte balance hydration adequate"),
        ("nutritional counseling dietary fiber intake discussed", "preventive vaccination immunization schedule reviewed"),
        ("ophthalmologic visual acuity baseline unchanged", "audiologic auditory screening normal bilateral"),
        ("rehabilitation physical therapy exercise tolerance", "sleep hygiene circadian routine restorative"),
        ("sentinel_alpha_phenotype concordant marker present", "sentinel_beta_phenotype discordant marker absent"),
        ("social support family caregiver transportation confirmed", "medication adherence pharmacy refill verified"),
    ]
    hists: list[PatientHistory] = []
    for i in range(n):
        clauses = []
        # Repeat distractor topics 0..7 heavily (dominating top-8 SVD / lexical variance!)
        for t_j in range(8):
            phrase = topic_vocab[t_j][0] if topics[i, t_j] > 0 else topic_vocab[t_j][1]
            rep = 3 if t_j < 4 else 2
            clauses.extend([phrase] * rep)
        # Single subtle mention of the true RIC note concept (topic 8) + distractor topic 9
        clauses.append(topic_vocab[8][0] if topics[i, 8] > 0 else topic_vocab[8][1])
        clauses.append(topic_vocab[9][0] if topics[i, 9] > 0 else topic_vocab[9][1])
        txt = ". ".join(clauses) + "."
        labs_d = {f"lab_{j}": ((-5.0, float(10.0 + 2.0 * labs_z[i, j])),) for j in range(8)}
        hists.append(PatientHistory(notes=(PatientNote(-4.0, "progress", txt),), labs=labs_d))
    hists_t = tuple(hists)
    mnames = tuple(f"m{j}" for j in range(6))

    if outcome_type == "binary":
        p_y = expit(2.0 * inter)  # pure null ATE = 0.0, huge confounding bias ~ +0.34 if inter is missed!
        Y = (rng.uniform(size=n_ctx) < p_y[:n_ctx]).astype(np.float64)
        st = FactualStudy(
            f"r10_orthog_ric_bin_{seed}", "binary", "multimodal",
            A[:n_ctx], Y, n_q, X_man[:n_ctx], X_man[n_ctx:],
            histories_ctx=hists_t[:n_ctx], histories_q=hists_t[n_ctx:],
            manual_feature_names=mnames,
        )
        return st, inter[:n_ctx]
    if outcome_type == "continuous":
        Y = 2.0 * inter[:n_ctx] + rng.normal(0.0, 0.7, size=n_ctx)  # true ATE = 0.0!
        st = FactualStudy(
            f"r10_orthog_ric_cont_{seed}", "continuous", "multimodal",
            A[:n_ctx], Y, n_q, X_man[:n_ctx], X_man[n_ctx:],
            histories_ctx=hists_t[:n_ctx], histories_q=hists_t[n_ctx:],
            manual_feature_names=mnames,
        )
        return st, inter[:n_ctx]

    H = 180.0
    lam_ev = 0.0055 * np.exp(1.15 * inter[:n_ctx])  # true ATE = 0.0!
    lam_ce = np.full(n_ctx, 0.0012, dtype=np.float64)
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)
    st = FactualStudy(
        f"r10_orthog_ric_rmst_{seed}", "rmst", "multimodal",
        A[:n_ctx], np.minimum(t_obs, H), n_q, X_man[:n_ctx], X_man[n_ctx:],
        histories_ctx=hists_t[:n_ctx], histories_q=hists_t[n_ctx:],
        manual_feature_names=mnames,
        event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H,
    )
    return st, inter[:n_ctx]


def test_t1a_end_to_end_orthog_ric_binary_continuous_rmst_and_gate6() -> None:
    fast_kw = dict(
        n_folds=3,
        n_fold_jobs=3,
        use_neural_text=False,
        use_neural_numeric=False,
        neural_device="cpu",
        cf_trees=40,
    )

    # 1. Binary hard zero-marginal note x lab RIC: R10 breaks R9's 0.50 AUROC / ~0.34 bias wall!
    st_bin, _ = _make_hard_orthog_ric_study("binary", seed=1021, n_ctx=390, n_q=10)
    pred_r9_b = UnifiedCausalPipelineV35.round9_unified(**fast_kw).fit_predict(st_bin, seed=0)
    pred_r10_b = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_bin, seed=0)
    pred_r10_b.validate(st_bin.n_q, "binary")
    assert pred_r10_b.digest(st_bin.study_id, "round10_unified", version="v3", strict=True)

    e_oof_r9_b = np.asarray(pred_r9_b.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    e_oof_r10_b = np.asarray(pred_r10_b.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    auroc_r9 = _auroc_binary(st_bin.A_ctx, e_oof_r9_b)
    auroc_r10 = _auroc_binary(st_bin.A_ctx, e_oof_r10_b)
    print(
        f"\n[A1a Binary Hard RIC] R9: auroc={auroc_r9:.3f} ate={pred_r9_b.ate:.4f} (se={pred_r9_b.ate_se:.4f}) | "
        f"R10: auroc={auroc_r10:.3f} ate={pred_r10_b.ate:.4f} (se={pred_r10_b.ate_se:.4f})",
        flush=True,
    )
    assert auroc_r10 >= 0.72, f"Expected R10 OOF propensity AUROC >= 0.72 on hard zero-marginal RIC, got {auroc_r10:.3f} (R9={auroc_r9:.3f})"
    assert abs(float(pred_r10_b.ate)) < max(0.09, 2.5 * float(pred_r10_b.ate_se)), (
        f"Expected R10 near-zero binary RIC ATE, got {pred_r10_b.ate:.4f} (SE={pred_r10_b.ate_se:.4f}, R9={pred_r9_b.ate:.4f})"
    )
    assert abs(float(pred_r10_b.ate)) < 0.55 * abs(float(pred_r9_b.ate)) + 0.03

    # Gate 6 invariance checks on binary multimodal R10:
    # (a) Exact 0.0 query-batch independence
    st_bin_1q = FactualStudy(
        st_bin.study_id, st_bin.outcome_type, st_bin.modality,
        st_bin.A_ctx, st_bin.Y_ctx, 1,
        st_bin.X_manual_ctx, st_bin.X_manual_q[:1],
        histories_ctx=st_bin.histories_ctx, histories_q=st_bin.histories_q[:1],
        manual_feature_names=st_bin.manual_feature_names,
    )
    pred_r10_1q = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_bin_1q, seed=0)
    assert float(np.max(np.abs(pred_r10_1q.mu0 - pred_r10_b.mu0[:1]))) == 0.0
    assert float(np.max(np.abs(pred_r10_1q.mu1 - pred_r10_b.mu1[:1]))) == 0.0
    assert float(np.max(np.abs(pred_r10_1q.cate - pred_r10_b.cate[:1]))) == 0.0

    # (b) Exact A <-> 1 - A treatment-swap equivariance
    st_bin_sw = FactualStudy(
        st_bin.study_id, st_bin.outcome_type, st_bin.modality,
        (1 - st_bin.A_ctx).astype(np.int8), st_bin.Y_ctx, st_bin.n_q,
        st_bin.X_manual_ctx, st_bin.X_manual_q,
        histories_ctx=st_bin.histories_ctx, histories_q=st_bin.histories_q,
        manual_feature_names=st_bin.manual_feature_names,
    )
    pred_r10_sw = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_bin_sw, seed=0)
    assert abs(float(pred_r10_sw.ate) + float(pred_r10_b.ate)) < 1e-4, (
        f"Binary swap asymmetry: {pred_r10_b.ate:.6f} vs {pred_r10_sw.ate:.6f}"
    )

    # 2. Continuous hard zero-marginal note x lab RIC + exact affine (c < 0!) equivariance
    st_cont, _ = _make_hard_orthog_ric_study("continuous", seed=1022, n_ctx=330, n_q=8)
    pred_r10_c = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_cont, seed=0)
    pred_r10_c.validate(st_cont.n_q, "continuous")
    e_oof_r10_c = np.asarray(pred_r10_c.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    auroc_r10_c = _auroc_binary(st_cont.A_ctx, e_oof_r10_c)
    print(f"[A1a Cont Hard RIC] R10: auroc={auroc_r10_c:.3f} ate={pred_r10_c.ate:.4f} (se={pred_r10_c.ate_se:.4f})", flush=True)
    assert auroc_r10_c >= 0.72
    assert abs(float(pred_r10_c.ate)) < max(0.18, 2.5 * float(pred_r10_c.ate_se))

    # Negative affine scale Y -> -1.7 * Y + 5.0
    st_cont_neg = FactualStudy(
        st_cont.study_id, st_cont.outcome_type, st_cont.modality,
        st_cont.A_ctx, -1.7 * st_cont.Y_ctx + 5.0, st_cont.n_q,
        st_cont.X_manual_ctx, st_cont.X_manual_q,
        histories_ctx=st_cont.histories_ctx, histories_q=st_cont.histories_q,
        manual_feature_names=st_cont.manual_feature_names,
    )
    pred_r10_cn = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_cont_neg, seed=0)
    assert abs(float(pred_r10_cn.ate) - (-1.7 * float(pred_r10_c.ate))) < 5e-3, (
        f"Negative affine asymmetry: {pred_r10_cn.ate:.5f} vs {-1.7 * pred_r10_c.ate:.5f}"
    )

    # 3. RMST hard zero-marginal note x lab RIC + exact horizon-scale equivariance
    st_rmst, _ = _make_hard_orthog_ric_study("rmst", seed=1023, n_ctx=330, n_q=8)
    pred_r10_r = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_rmst, seed=0)
    pred_r10_r.validate(st_rmst.n_q, "rmst", horizon=st_rmst.rmst_horizon)
    e_oof_r10_r = np.asarray(pred_r10_r.extra["_oof_audit_arrays"]["e_oof"], dtype=np.float64)
    auroc_r10_r = _auroc_binary(st_rmst.A_ctx, e_oof_r10_r)
    print(f"[A1a RMST Hard RIC] R10: auroc={auroc_r10_r:.3f} ate={pred_r10_r.ate:.4f} (se={pred_r10_r.ate_se:.4f})", flush=True)
    assert auroc_r10_r >= 0.72
    assert abs(float(pred_r10_r.ate)) < max(12.0, 2.5 * float(pred_r10_r.ate_se))

    st_rmst_2x = FactualStudy(
        st_rmst.study_id, st_rmst.outcome_type, st_rmst.modality,
        st_rmst.A_ctx, 2.0 * st_rmst.Y_ctx, st_rmst.n_q,
        st_rmst.X_manual_ctx, st_rmst.X_manual_q,
        histories_ctx=st_rmst.histories_ctx, histories_q=st_rmst.histories_q,
        manual_feature_names=st_rmst.manual_feature_names,
        event_time_ctx=2.0 * st_rmst.event_time_ctx,
        event_indicator_ctx=st_rmst.event_indicator_ctx,
        rmst_horizon=2.0 * float(st_rmst.rmst_horizon),
    )
    pred_r10_r2 = UnifiedCausalPipelineV35.round10_unified(**fast_kw).fit_predict(st_rmst_2x, seed=0)
    assert abs(float(pred_r10_r2.ate) - 2.0 * float(pred_r10_r.ate)) < 1e-3


# ---------------------------------------------------------------------------
# 4. T1b Unit + End-to-End: Scale-Aware NumKM Purity, ECDF Hinges, & Logit DINA
# ---------------------------------------------------------------------------


def test_t1b_scale_aware_numkm_purity_ecdf_and_leakage() -> None:
    """8 distinct same-unit-family biomarkers with non-co-occurring notes must NOT collapse under R10."""
    rng = np.random.default_rng(1040)
    n_ctx, n_q = 180, 12
    n_tot = n_ctx + n_q
    d_emb = 64

    # Anisotropic BERT-like cone: shared mean direction with ||mu|| ~ 0.88 + distinct concept axes
    cone = rng.normal(size=d_emb)
    cone /= float(np.linalg.norm(cone))
    # 8 distinct concepts, concept 0 has a genuine cross-visit paraphrase with matching distribution!
    concept_scales = [
        (0.5, 0.12),
        (3.5, 0.6),
        (14.0, 2.0),
        (55.0, 10.0),
        (220.0, 40.0),
        (900.0, 150.0),
        (4200.0, 700.0),
        (28000.0, 5000.0),
    ]
    base_dirs = _rand_orthogonal(rng, d_emb)[:8]
    # Anchor 0..7 are 8 distinct biomarkers; Anchor 8 is a close paraphrase of Anchor 0!
    raw_vecs = []
    anchors = []
    for k in range(8):
        # Mix cone + mild shared bias so raw cosines are > 0.78 and centered cosines between distinct concepts ~ 0.15
        v = 0.88 * cone + 0.14 * base_dirs[0] + 0.44 * base_dirs[k]
        v /= float(np.linalg.norm(v))
        raw_vecs.append(v)
        anchors.append((f"marker_{k:02d} value [MASK]", 0, "concentration"))
    # Anchor 8: genuine paraphrase of Anchor 0 (high centered cosine ~ 0.78, SAME value distribution)
    v_para = 0.88 * cone + 0.50 * base_dirs[0] + 0.18 * base_dirs[1]
    v_para /= float(np.linalg.norm(v_para))
    raw_vecs.append(v_para)
    anchors.append(("marker_00_alt assay [MASK]", 0, "concentration"))
    U_embs = np.ascontiguousarray(np.stack(raw_vecs, axis=0), dtype=np.float64)

    # Deliberately emit each biomarker on a DIFFERENT day so same-note co-occurrence veto is blind!
    p_ids: list[int] = []
    a_ids: list[int] = []
    vals: list[float] = []
    days: list[float] = []
    npos: list[float] = []
    for p in range(n_tot):
        for k, (mu_k, sd_k) in enumerate(concept_scales):
            v_pk = float(max(mu_k * 0.2, rng.normal(mu_k, sd_k)))
            # Concept 0 alternates between Anchor 0 (day -20) and Paraphrase Anchor 8 (day -5)
            if k == 0:
                p_ids.extend([p, p])
                a_ids.extend([0, 8])
                vals.extend([v_pk, float(max(0.1, v_pk + rng.normal(0.0, 0.04)))])
                days.extend([-20.0, -5.0])
                npos.extend([0.2, 0.9])
            else:
                p_ids.append(p)
                a_ids.append(k)
                vals.append(v_pk)
                days.append(-float(10 + 3 * k))
                npos.append(0.5)

    ctx_m = EncodedMentionSet(
        unique_anchors=tuple(anchors),
        unique_embs=U_embs,
        patient_ids=np.asarray([p for p in p_ids if p < n_ctx], dtype=np.int64),
        anchor_ids=np.asarray([a for p, a in zip(p_ids, a_ids, strict=True) if p < n_ctx], dtype=np.int64),
        values=np.asarray([v for p, v in zip(p_ids, vals, strict=True) if p < n_ctx], dtype=np.float64),
        note_days=np.asarray([d for p, d in zip(p_ids, days, strict=True) if p < n_ctx], dtype=np.float64),
        note_pos=np.asarray([s for p, s in zip(p_ids, npos, strict=True) if p < n_ctx], dtype=np.float64),
        n_patients=n_ctx,
        embed_dim=d_emb,
        n_unique_templates=len(anchors),
    )
    q_m = EncodedMentionSet(
        unique_anchors=tuple(anchors),
        unique_embs=U_embs,
        patient_ids=np.asarray([p - n_ctx for p in p_ids if p >= n_ctx], dtype=np.int64),
        anchor_ids=np.asarray([a for p, a in zip(p_ids, a_ids, strict=True) if p >= n_ctx], dtype=np.int64),
        values=np.asarray([v for p, v in zip(p_ids, vals, strict=True) if p >= n_ctx], dtype=np.float64),
        note_days=np.asarray([d for p, d in zip(p_ids, days, strict=True) if p >= n_ctx], dtype=np.float64),
        note_pos=np.asarray([s for p, s in zip(p_ids, npos, strict=True) if p >= n_ctx], dtype=np.float64),
        n_patients=n_q,
        embed_dim=d_emb,
        n_unique_templates=len(anchors),
    )
    tr_idx = np.arange(0, 140, dtype=np.int64)
    va_idx = np.arange(140, n_ctx, dtype=np.int64)

    res_r9 = fit_transform_fold_num_km(
        ctx_m, q_m, tr_idx, va_idx, use_paraphrase_numkm=True, use_r10_scale_aware_numkm=False
    )
    res_r10 = fit_transform_fold_num_km(
        ctx_m, q_m, tr_idx, va_idx, use_paraphrase_numkm=True, use_r10_scale_aware_numkm=True
    )
    # R9's loose sim_c>=0.05 + s_min_tol=4.5 over-merges distinct concentration scales; R10 keeps all 8 distinct biomarkers
    # while STILL merging genuine cross-visit paraphrase Anchor 0 + Anchor 8 into 1 cluster (so exactly 8)!
    assert res_r9.n_clusters_kept < 8, f"Expected R9 baseline collapse on non-co-occurring same-unit scales, got {res_r9.n_clusters_kept}"
    assert res_r10.n_clusters_kept == 8, f"Expected R10 to preserve all 8 concepts & merge paraphrase, got {res_r10.n_clusters_kept}"
    assert any("__ecdf" in nm for nm in res_r10.val_names), f"Missing ECDF rank cols: {res_r10.val_names}"
    assert any("__hinge_q50" in nm for nm in res_r10.val_names), f"Missing quantile hinge cols: {res_r10.val_names}"

    # Exact 0.0 query-batch independence & exact 0.0 va/q leakage into Z_tr!
    q_m_one = q_m.subset_patients(np.array([0], dtype=np.int64))
    res_r10_one = fit_transform_fold_num_km(
        ctx_m, q_m_one, tr_idx, va_idx, use_paraphrase_numkm=True, use_r10_scale_aware_numkm=True
    )
    assert float(np.max(np.abs(res_r10_one.Z_tr - res_r10.Z_tr))) == 0.0
    assert float(np.max(np.abs(res_r10_one.Z_q - res_r10.Z_q[:1]))) == 0.0


def test_t1b_end_to_end_steep_binary_numeric_threshold_and_logit_dina() -> None:
    """Steep binary numeric-threshold prose: R10 activates dina_spline_bin/dina_gbdt_bin, beats digit-blind, & keeps exact swap/Y-flip symmetry."""
    rng = np.random.default_rng(1050)
    n_ctx, n_q = 360, 24
    n = n_ctx + n_q

    # Continuous biomarker v0 drives a sharp binary logit-scale threshold CATE at v0 > 45.0 mg/dL!
    v0 = np.exp(rng.normal(np.log(45.0), 0.55, size=n))
    v1 = rng.normal(12.0, 2.0, size=n)
    X_man = rng.normal(size=(n, 4))

    z_hi = (v0 > 45.0).astype(np.float64)
    e_true = expit(0.45 * X_man[:, 0] + 0.65 * (z_hi - 0.5))
    A = (rng.uniform(size=n) < e_true).astype(np.int8)
    # Sharp binary log-odds threshold CATE: +2.6 log-OR above threshold, -1.8 below threshold!
    mu0_true = expit(-0.4 + 0.6 * X_man[:, 0] + 0.9 * (z_hi - 0.5))
    mu1_true = expit(-0.4 + 0.6 * X_man[:, 0] + 0.9 * (z_hi - 0.5) + np.where(v0 > 45.0, 2.6, -1.8))
    cate_true = mu1_true - mu0_true
    Y = (rng.uniform(size=n_ctx) < np.where(A[:n_ctx] == 1, mu1_true[:n_ctx], mu0_true[:n_ctx])).astype(np.float64)

    def _build_study(values_0: np.ndarray, *, mask_digits: bool = False) -> FactualStudy:
        hists: list[PatientHistory] = []
        for i in range(n):
            if mask_digits:
                txt = "Biomarker assay concentration measured mg/dL. Baseline panel level recorded g/dL."
            else:
                txt = f"Biomarker assay concentration {values_0[i]:.1f} mg/dL. Baseline panel level {v1[i]:.1f} g/dL."
            hists.append(PatientHistory(notes=(PatientNote(-3.0, "clinic", txt),)))
        return FactualStudy(
            "r10_steep_num_bin",
            "binary",
            "multimodal",
            A[:n_ctx],
            Y,
            n_q,
            X_man[:n_ctx],
            X_man[n_ctx:],
            histories_ctx=tuple(hists[:n_ctx]),
            histories_q=tuple(hists[n_ctx:]),
        )

    st_fact = _build_study(v0, mask_digits=False)
    st_blind = _build_study(v0, mask_digits=True)
    v0_shuf = rng.permutation(v0)
    st_rand = _build_study(v0_shuf, mask_digits=False)

    fast_kw = dict(
        n_folds=3,
        n_fold_jobs=3,
        use_neural_text=False,
        use_neural_numeric=False,
        neural_device="cpu",
        cf_trees=40,
    )
    est = UnifiedCausalPipelineV35.round10_unified(**fast_kw)
    p_fact = est.fit_predict(st_fact, seed=0)
    p_blind = est.fit_predict(st_blind, seed=0)
    p_rand = est.fit_predict(st_rand, seed=0)
    p_fact.validate(n_q, "binary")

    # Verify new logit-scale DINA experts ran & produced finite predictions
    cate_w = p_fact.extra.get("cate_weights", {})
    assert "dina_spline_bin" in cate_w and "dina_gbdt_bin" in cate_w, f"Missing R10 DINA experts in cate_weights: {cate_w}"

    pehe_fact = float(np.sqrt(np.mean((p_fact.cate - cate_true[n_ctx:]) ** 2)))
    pehe_blind = float(np.sqrt(np.mean((p_blind.cate - cate_true[n_ctx:]) ** 2)))
    pehe_rand = float(np.sqrt(np.mean((p_rand.cate - cate_true[n_ctx:]) ** 2)))
    print(
        f"\n[A1b Steep Num Bin] PEHE fact={pehe_fact:.4f} vs blind={pehe_blind:.4f} vs rand={pehe_rand:.4f} | "
        f"dina_spline_w={cate_w.get('dina_spline_bin', 0.0):.3f} dina_gbdt_w={cate_w.get('dina_gbdt_bin', 0.0):.3f}",
        flush=True,
    )
    assert pehe_fact < 0.78 * pehe_blind, f"Factual should crush digit-blind on steep threshold: {pehe_fact:.4f} vs {pehe_blind:.4f}"
    assert pehe_fact < 0.78 * pehe_rand, f"Factual should crush value-randomized on steep threshold: {pehe_fact:.4f} vs {pehe_rand:.4f}"

    # Verify exact A <-> 1 - A treatment-swap equivariance end-to-end & close Y <-> 1 - Y symmetry!
    st_sw = FactualStudy(
        st_fact.study_id, "binary", "multimodal",
        (1 - A[:n_ctx]).astype(np.int8), Y, n_q,
        X_man[:n_ctx], X_man[n_ctx:],
        histories_ctx=st_fact.histories_ctx, histories_q=st_fact.histories_q,
    )
    p_sw = est.fit_predict(st_sw, seed=0)
    assert abs(float(p_sw.ate) + float(p_fact.ate)) < 1e-4
    assert float(np.max(np.abs(p_sw.cate + p_fact.cate))) < 2e-3

    # Exact 0.0 query-batch independence on steep binary threshold study!
    st_1q = FactualStudy(
        st_fact.study_id, "binary", "multimodal",
        A[:n_ctx], Y, 1,
        X_man[:n_ctx], X_man[n_ctx : n_ctx + 1],
        histories_ctx=st_fact.histories_ctx, histories_q=st_fact.histories_q[:1],
    )
    p_1q = est.fit_predict(st_1q, seed=0)
    assert float(np.max(np.abs(p_1q.cate - p_fact.cate[:1]))) == 0.0
    assert float(np.max(np.abs(p_1q.mu0 - p_fact.mu0[:1]))) == 0.0
    assert float(np.max(np.abs(p_1q.mu1 - p_fact.mu1[:1]))) == 0.0

    # Direct expert-level exact A <-> 1 - A AND Y <-> 1 - Y equivariance of dina_spline_bin & dina_gbdt_bin!
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _fit_cate_experts_set

    bf_tr_u = _BlockBundle({"manual": np.column_stack([X_man[:n_ctx], np.log(v0[:n_ctx])])}, {"manual": ["x0", "x1", "x2", "x3", "lv0"]}, ("manual",))
    bf_va_u = _BlockBundle({"manual": np.column_stack([X_man[n_ctx:], np.log(v0[n_ctx:])])}, {"manual": ["x0", "x1", "x2", "x3", "lv0"]}, ("manual",))
    e_tr_u = np.clip(e_true[:n_ctx], 0.05, 0.95)
    e_va_u = np.clip(e_true[n_ctx:], 0.05, 0.95)
    m0_t, m1_t = np.clip(mu0_true[:n_ctx], 0.02, 0.98), np.clip(mu1_true[:n_ctx], 0.02, 0.98)
    m0_v, m1_v = np.clip(mu0_true[n_ctx:], 0.02, 0.98), np.clip(mu1_true[n_ctx:], 0.02, 0.98)
    in_f_u = np.arange(n_ctx, dtype=np.int64) % 3

    def _run_dina_experts(a_arr: np.ndarray, y_arr: np.ndarray, et: np.ndarray, ev: np.ndarray, u0t: np.ndarray, u1t: np.ndarray, u0v: np.ndarray, u1v: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        mt = (1.0 - et) * u0t + et * u1t
        wt = a_arr - et
        rt = y_arr - mt
        wp = 1.0 / np.clip(mt * (1.0 - mt), 0.025, 0.25)
        wp /= float(np.mean(wp))
        phi = (u1t - u0t) + (a_arr / et) * (y_arr - u1t) - ((1.0 - a_arr) / (1.0 - et)) * (y_arr - u0t)
        return _fit_cate_experts_set(
            bf_tr_u, bf_va_u, bf_va_u, a_arr, y_arr, et, ev, ev, u0t, u1t, u0v, u1v, u0v, u1v,
            wt, rt, wp, phi, in_f_u, outcome_type="binary", mode="full", is_refit=True, cf_trees=20,
            seed=17, fallbacks=[], stage_label="unit_dina", v33_deep=True, v35_enhanced=True,
            use_r9_nonlinear_screen=True, use_r10_logit_dina_cate=True,
        )

    res_orig = _run_dina_experts(A[:n_ctx].astype(float), Y, e_tr_u, e_va_u, m0_t, m1_t, m0_v, m1_v)
    res_asw = _run_dina_experts(1.0 - A[:n_ctx].astype(float), Y, 1.0 - e_tr_u, 1.0 - e_va_u, m1_t, m0_t, m1_v, m0_v)
    res_yfl = _run_dina_experts(A[:n_ctx].astype(float), 1.0 - Y, e_tr_u, e_va_u, 1.0 - m0_t, 1.0 - m1_t, 1.0 - m0_v, 1.0 - m1_v)
    for k_d in ("dina_spline_bin", "dina_gbdt_bin"):
        v_o, q_o = res_orig[k_d]
        v_a, q_a = res_asw[k_d]
        v_y, q_y = res_yfl[k_d]
        assert q_o is not None and q_a is not None and q_y is not None
        assert float(np.max(np.abs(v_o + v_a))) < 1e-6, f"{k_d} A-swap asymmetry: {np.max(np.abs(v_o + v_a))}"
        assert float(np.max(np.abs(q_o + q_a))) < 1e-6, f"{k_d} query A-swap asymmetry: {np.max(np.abs(q_o + q_a))}"
        assert float(np.max(np.abs(v_o + v_y))) < 1e-6, f"{k_d} Y-flip asymmetry: {np.max(np.abs(v_o + v_y))}"
        assert float(np.max(np.abs(q_o + q_y))) < 1e-6, f"{k_d} query Y-flip asymmetry: {np.max(np.abs(q_o + q_y))}"


def test_r10_sweep2_si_compositional_sink_rbf_and_xmodal_sp_tanh(tmp_path: Path) -> None:
    """Verify Sweep 2 A1b (compositional SI, natural-log tiny scale, constant sink, 1D RBF) & A1a (sp_tanh + split TS)."""
    from oci.swarm_pipeline.neural_numeric import _parse_trailing_unit
    from oci.swarm_pipeline.fitted_predict import CrossModalBilinearSpec, EvalBlockBundle
    from oci.swarm_pipeline.persistence import _ArrayStoreWriter, _dec_num_km, _dec_xmodal, _enc_num_km, _enc_xmodal

    # 1. Compositional SI physical unit canonicalization (including fixed [:24] mEq/L, mmol/L, umol/L, mmHg + unseen SI)
    cases = [
        (" 1000 umol/L", "molar_conc", 1.0, 1e-3),
        (" 1 mmol/L", "molar_conc", 1.0, 1.0),
        (" 1000 nmol/L", "molar_conc", 1e-3, 1e-6),
        (" 1000 pmol/L", "molar_conc", 1e-6, 1e-9),
        (" 1000 pg/mL", "mass_conc", 1e-7, 1e-10),
        (" 1 ng/mL", "mass_conc", 1e-7, 1e-7),
        (" 1 ug/L", "mass_conc", 1e-7, 1e-7),
        (" 1000 fg/mL", "mass_conc", 1e-10, 1e-13),
        (" 1 mIU/mL", "activity_per_vol", 1.0, 1.0),
        (" 1 ukat/L", "activity_per_vol", 60.0, 60.0),
        (" 140 mEq/L", "equiv_conc", 140.0, 1.0),
        (" 120 mmHg", "pressure", 120.0, 1.0),
        (" 13.3322368421 kPa", "pressure", 100.0, 1000.0 / 133.32236842105263),
        (" 1000 fL", "volume", 1e-9, 1e-12),
    ]
    for s_raw, exp_fam, _exp_prod, exp_mult in cases:
        num_str, tail_start = s_raw.strip().split(" ", 1)
        tail = " " + tail_start
        end_p, fam, mult, _canon = _parse_trailing_unit(
            tail, 0, extended_units=True, compositional_units=True
        )
        assert end_p > 0 and fam == exp_fam, f"Unit parse mismatch for {s_raw!r}: got ({fam}, {mult})"
        assert abs(mult - exp_mult) / max(abs(exp_mult), 1e-30) < 1e-9, f"Mult mismatch for {s_raw!r}: {mult} vs {exp_mult}"
        assert abs(float(num_str) * mult - _exp_prod) / max(abs(_exp_prod), 1e-30) < 1e-6

    # 2. Tiny positive SI scale (1e-11..1e-8) + tr-only constant sink + 1D RBF + FittedNumKMSpec persistence parity
    rng = np.random.default_rng(1099)
    n_ctx, n_q = 160, 16
    n_tot = n_ctx + n_q
    d_emb = 64
    cone = rng.normal(size=d_emb); cone /= float(np.linalg.norm(cone))
    dirs = _rand_orthogonal(rng, d_emb)
    # 2 clinical paraphrases (anchors 0,1) + 1 constant calibration sink (anchor 2) on ctx; unseen query templates (3,4)
    e0 = 0.85 * cone + 0.48 * dirs[0] + 0.20 * dirs[1]; e0 /= float(np.linalg.norm(e0))
    e1 = 0.85 * cone + 0.44 * dirs[0] - 0.24 * dirs[1]; e1 /= float(np.linalg.norm(e1))
    e_sink = 0.85 * cone + 0.50 * dirs[2]; e_sink /= float(np.linalg.norm(e_sink))
    e_q_clin = 0.85 * cone + 0.47 * dirs[0] + 0.19 * dirs[1]; e_q_clin /= float(np.linalg.norm(e_q_clin))
    e_q_sink = 0.85 * cone + 0.49 * dirs[2] + 0.10 * dirs[3]; e_q_sink /= float(np.linalg.norm(e_q_sink))
    # Add 3 other dummy unit anchors so anisotropy centering triggers (n_pool >= 6)
    e_aux = []
    for k in range(3):
        v = 0.85 * cone + 0.50 * dirs[4 + k]; v /= float(np.linalg.norm(v))
        e_aux.append(v)

    ctx_anchors = (
        ("trace peptide assay [MASK]", 0, "mass"),
        ("venous peptide tally [MASK]", 0, "mass"),
        ("calibration check vial [MASK]", 0, "mass"),
        ("aux pressure [MASK]", 0, "pressure"),
        ("aux length [MASK]", 0, "length"),
        ("aux vol [MASK]", 0, "volume"),
    )
    ctx_embs = np.ascontiguousarray(np.stack([e0, e1, e_sink, *e_aux], axis=0), dtype=np.float64)
    q_anchors = (
        ("unseen peptide measure [MASK]", 0, "mass"),
        ("unseen calibration tube [MASK]", 0, "mass"),
    )
    q_embs = np.ascontiguousarray(np.stack([e_q_clin, e_q_sink], axis=0), dtype=np.float64)

    p_c, a_c, v_c, d_c, s_c = [], [], [], [], []
    for p in range(n_ctx):
        v1 = float(np.exp(rng.uniform(-25.0, -19.0)))  # ~1e-11..5e-9 g (tiny SI!)
        v2 = float(v1 * np.exp(rng.normal(0.0, 1.2)))
        p_c.extend([p, p, p, p, p, p])
        a_c.extend([0, 1, 2, 3, 4, 5])
        v_c.extend([v1, v2, 8.5e-9, float(rng.normal(120, 10)), float(rng.normal(3.0, 0.5)), float(rng.normal(50, 8))])
        d_c.extend([-20.0, -5.0, -12.0, -10.0, -8.0, -6.0])
        s_c.extend([0.2, 0.8, 0.5, 0.5, 0.5, 0.5])

    p_q, a_q, v_q, d_q, s_q = [], [], [], [], []
    for p in range(n_q):
        v1 = float(np.exp(rng.uniform(-25.0, -19.0)))
        v2 = float(v1 * np.exp(rng.normal(0.0, 1.2)))
        p_q.extend([p, p, p])
        a_q.extend([0, 0, 1])
        v_q.extend([v1, v2, 9.0e-9])
        d_q.extend([-20.0, -5.0, -12.0])
        s_q.extend([0.2, 0.8, 0.5])

    ctx_m = EncodedMentionSet(ctx_anchors, ctx_embs, np.asarray(p_c, dtype=np.int64), np.asarray(a_c, dtype=np.int64),
                              np.asarray(v_c, dtype=np.float64), np.asarray(d_c, dtype=np.float64), np.asarray(s_c, dtype=np.float64),
                              n_ctx, d_emb, len(ctx_anchors))
    q_m = EncodedMentionSet(q_anchors, q_embs, np.asarray(p_q, dtype=np.int64), np.asarray(a_q, dtype=np.int64),
                            np.asarray(v_q, dtype=np.float64), np.asarray(d_q, dtype=np.float64), np.asarray(s_q, dtype=np.float64),
                            n_q, d_emb, len(q_anchors))
    tr_idx = np.arange(0, 120, dtype=np.int64)
    va_idx = np.arange(120, n_ctx, dtype=np.int64)
    res = fit_transform_fold_num_km(
        ctx_m, q_m, tr_idx, va_idx, use_paraphrase_numkm=True, use_r10_scale_aware_numkm=True, return_model=True
    )
    assert res.n_clusters_kept == 4, f"Expected 1 merged mass cluster + 3 aux (constant sink discarded!), got {res.n_clusters_kept}"
    assert any("__abs_log_ratio" in nm for nm in res.val_names), f"Missing abs_log_ratio: {res.val_names}"
    assert any("__rbf_" in nm for nm in res.val_names), f"Missing 1D RBF basis: {res.val_names}"
    assert res.fitted_model is not None
    # Persistence round-trip & exact 0.0 parity with eager Z_q + exact 0.0 query-batch independence!
    aw = _ArrayStoreWriter()
    enc_nk = _enc_num_km(res.fitted_model, aw)
    dec_nk = _dec_num_km(enc_nk, aw.arrays)
    assert dec_nk is not None
    Zq_rt, nms_rt, cq_rt, _ = dec_nk.transform(q_m, n_q)
    assert nms_rt == res.val_names
    assert float(np.max(np.abs(Zq_rt - res.Z_q))) == 0.0
    assert cq_rt.shape == res.cad_q.shape and (cq_rt.size == 0 or float(np.max(np.abs(cq_rt - res.cad_q))) == 0.0)
    Zq_1, _, _, _ = dec_nk.transform(q_m.subset_patients(np.array([0], dtype=np.int64)), 1)
    assert float(np.max(np.abs(Zq_1 - res.Z_q[:1]))) == 0.0

    # 3. A1a sp_tanh on split ts_labs x enc with exact col_perm, A-swap, and persistence round-trip parity!
    n_tr2, n_va2 = 420, 120
    n2 = n_tr2 + n_va2
    X_labs = rng.standard_t(df=4, size=(n2, 18))  # heavy-tailed labs -> tanh beats raw linear!
    X_enc = rng.poisson(0.8, size=(n2, 12)).astype(np.float64)
    sig_th = np.tanh(X_labs[:, 7]) * np.tanh((X_enc[:, 4] - float(np.mean(X_enc[:, 4]))) / max(float(np.std(X_enc[:, 4])), 1e-6))
    A2 = (rng.uniform(size=n2) < expit(2.8 * sig_th)).astype(np.float64)
    t2 = A2[:n_tr2] - float(np.mean(A2[:n_tr2]))
    p_tr2 = [("ts_labs", X_labs[:n_tr2]), ("enc", X_enc[:n_tr2])]
    p_va2 = [("ts_labs", X_labs[n_tr2:]), ("enc", X_enc[n_tr2:])]
    Z_t2, [Z_v2], _, _, d2 = fit_crossfit_xmodal_bilinear_features(p_tr2, [p_va2], [t2])
    assert d2["n_passed"] >= 1 and d2["n_sp_pass"] >= 1, f"Expected sp/sp_tanh hit on ts_labs x enc: {d2}"
    assert abs(float(np.corrcoef(Z_v2[:, 0], sig_th[n_tr2:])[0, 1])) >= 0.75
    # Exact col_perm & target sign-flip invariance
    pl, pe = rng.permutation(18), rng.permutation(12)
    Z_t2p, [Z_v2p], _, _, _ = fit_crossfit_xmodal_bilinear_features(
        [("ts_labs", X_labs[:n_tr2][:, pl]), ("enc", X_enc[:n_tr2][:, pe])],
        [[("ts_labs", X_labs[n_tr2:][:, pl]), ("enc", X_enc[n_tr2:][:, pe])]],
        [-t2],
    )
    assert float(np.max(np.abs(Z_t2p - Z_t2))) < 1e-10
    assert float(np.max(np.abs(Z_v2p - Z_v2))) < 1e-10
    # CrossModalBilinearSpec prefix-split + sp_tanh persistence round-trip!
    pool_map = {"ts_labs": ["longitudinal_ts::ts__labs__"], "enc": ["encounter"]}
    xm_spec = CrossModalBilinearSpec.from_model(d2["model"], pool_map)
    aw2 = _ArrayStoreWriter()
    xm_dec = _dec_xmodal(_enc_xmodal(xm_spec, aw2), aw2.arrays)
    assert xm_dec is not None
    bf_ev2 = EvalBlockBundle(
        blocks={"longitudinal_ts": np.hstack([X_labs[n_tr2:], rng.normal(size=(n_va2, 4))]), "encounter": X_enc[n_tr2:]},
        feature_names={
            "longitudinal_ts": [f"ts__labs__l{j}__last" for j in range(18)] + [f"ts__vitals__v{j}__last" for j in range(4)],
            "encounter": [f"enc__{j}" for j in range(12)],
        },
        block_order=("longitudinal_ts", "encounter"),
    )
    Z_v2_rt, _ = xm_dec.transform_bundle(bf_ev2)
    assert float(np.max(np.abs(Z_v2_rt - Z_v2))) == 0.0


def test_r10_sweep3_audit_closures_and_rmst_gam_lowdof_riesz_mod(tmp_path: Path) -> None:
    """Verify Sweep 3 Track A1 upgrades + all #1414 audit closures (P1-01/02/04, P2-01/02)."""
    import pytest
    from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
    from oci.swarm_pipeline.neural_numeric import _parse_trailing_unit
    from oci.swarm_pipeline.persistence import _strict_json_loads, load_fitted_state
    from oci.swarm_pipeline.round3_components import fit_calibrated_riesz_sl_arm
    from oci.swarm_pipeline.unified_v3 import (
        UnifiedCausalPipelineV35,
        _canonical_col_keys,
        _marginal_relevance_scores,
        _solve_simplex_slsqp,
    )

    # 1. AUD10-M2-P1-01: reject float overflow literals (1e500 -> inf) in _strict_json_loads
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        _strict_json_loads(b'{"eta_clip_eff": 1e500}', "manifest.json")
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        _strict_json_loads(b'{"nested": [{"x": -1e400}]}', "manifest.json")

    # 2. AUD10-M2-P2-02: bare clock-time shorthands ("am"/"pm") must NOT parse as SI length
    for clk in (" pm", " am", " pm.", " am,"):
        end_p, fam, _, _ = _parse_trailing_unit(
            clk, 0, extended_units=True, compositional_units=True
        )
        assert end_p == 0 and fam == "unknown", f"Clock shorthand misparsed: {clk!r} -> {fam}"
    end_pm, fam_pm, mult_pm, _ = _parse_trailing_unit(
        " pmol/L", 0, extended_units=True, compositional_units=True
    )
    assert end_pm > 0 and fam_pm == "molar_conc" and abs(mult_pm - 1e-9) < 1e-18

    # 3. AUD10-M2-P1-04: 0 AST violations across all of oci/swarm_pipeline
    repo_oci = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_ast = audit_estimator_source([str(repo_oci)])
    assert len(rep_ast.violations) == 0, f"Expected 0 AST violations, got: {rep_ast.violations}"

    # 4. Direct Riesz low-penalty mod_bilin_anc balances strong modality_presence confounding
    rng = np.random.default_rng(1107)
    n_tr_r, n_va_r = 480, 1200
    n_r = n_tr_r + n_va_r
    X_noise = rng.normal(size=(n_r, 32))
    X_mod = (rng.uniform(size=(n_r, 6)) < 0.45).astype(np.float64)
    p_true = expit(1.4 * (X_mod[:, 0] - 0.5) - 1.2 * (X_mod[:, 1] - 0.5) + 0.9 * (X_mod[:, 2] - 0.5))
    A_r = (rng.uniform(size=n_r) < p_true).astype(np.float64)
    # Base propensity anchor misses the modality_presence shift (mimicking MNAR shrinkage on mod)
    e_anc = np.full(n_r, 0.5, dtype=np.float64)
    X_all = np.hstack([X_noise, X_mod])
    p_slices = [("tab", 0, 32), ("mod", 32, 38)]
    in_f = np.arange(n_tr_r, dtype=np.int64) % 3
    al1_va, _, w1, _ = fit_calibrated_riesz_sl_arm(
        X_all[:n_tr_r], X_all[n_tr_r:], e_anc[:n_tr_r], e_anc[n_tr_r:], A_r[:n_tr_r], in_f,
        eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_canonical_col_keys, include_cross_modal_interactions=True,
        pool_slices=p_slices, use_r10_xmodal_bilin=True,
    )
    al0_va, _, w0, _ = fit_calibrated_riesz_sl_arm(
        X_all[:n_tr_r], X_all[n_tr_r:], 1.0 - e_anc[:n_tr_r], 1.0 - e_anc[n_tr_r:], 1.0 - A_r[:n_tr_r], in_f,
        eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_canonical_col_keys, include_cross_modal_interactions=True,
        pool_slices=p_slices, use_r10_xmodal_bilin=True,
    )
    # Mirror symmetry check + mod SMD reduction vs raw 1/e_anc
    m1_va = A_r[n_tr_r:] > 0.5
    raw_w1 = 1.0 / e_anc[n_tr_r:]
    smd_raw = float(np.max(np.abs((raw_w1[m1_va] @ X_mod[n_tr_r:][m1_va]) / np.sum(raw_w1[m1_va]) - np.mean(X_mod[n_tr_r:], axis=0))))
    smd_cal = float(np.max(np.abs((al1_va[m1_va] @ X_mod[n_tr_r:][m1_va]) / np.sum(al1_va[m1_va]) - np.mean(X_mod[n_tr_r:], axis=0))))
    assert smd_cal < 0.45 * smd_raw and w1.get("riesz_cal_cross", 0.0) > 0.20, f"Expected mod_bilin_anc Riesz to slash mod SMD: raw={smd_raw:.3f} cal={smd_cal:.3f} w1={w1}"
    assert np.all(np.isfinite(al0_va)) and w0.get("riesz_cal_cross", 0.0) >= 0.0

    # 5. RMST add_gam + lowdof slots 7/8 fit/predict/save/load parity + AUD10-M2-P2-01 hidden dotfile rejection
    n_c_rm, n_q_rm = 180, 12
    X_rm = rng.normal(size=(n_c_rm + n_q_rm, 20))
    # Steep non-monotonic threshold signal on X_rm[:, 0] (tests RMST add_gam + lowdof!)
    z_nl = (np.abs(X_rm[:, 0]) > 1.05).astype(np.float64)
    A_rm = (rng.uniform(size=n_c_rm) < expit(1.0 * (z_nl[:n_c_rm] - 0.3))).astype(np.int8)
    rate_ev = 0.0025 * np.exp(1.6 * z_nl[:n_c_rm] - 0.4 * A_rm)
    t_ev = rng.exponential(1.0 / rate_ev)
    t_ce = rng.exponential(1.0 / 0.0012, size=n_c_rm)
    H_rm = 365.0
    t_obs = np.minimum(np.minimum(t_ev, t_ce), H_rm)
    ev_obs = ((t_ev <= t_ce) & (t_ev < H_rm)).astype(np.int8)
    st_rm = FactualStudy(
        "r10_s3_rmst_gam_parity", "rmst", "tabular_only",
        A_rm, t_obs, n_q_rm, X_rm[:n_c_rm], X_rm[n_c_rm:],
        event_time_ctx=t_obs, event_indicator_ctx=ev_obs, rmst_horizon=H_rm,
        manual_feature_names=tuple(f"x{j}" for j in range(20)),
    )
    est_rm = UnifiedCausalPipelineV35.round10_unified(
        n_folds=2, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu", cf_trees=20
    )
    p_fp = est_rm.fit_predict(st_rm, seed=0)
    est_fit = UnifiedCausalPipelineV35.round10_unified(
        n_folds=2, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu", cf_trees=20
    ).fit(st_rm, seed=0)
    q_rm = QueryCohort.from_study(st_rm)
    p_pr = est_fit.predict(q_rm)
    assert float(np.max(np.abs(p_pr.mu0 - p_fp.mu0))) < 1e-5 * H_rm
    assert float(np.max(np.abs(p_pr.mu1 - p_fp.mu1))) < 1e-5 * H_rm
    assert float(np.max(np.abs(p_pr.cate - p_fp.cate))) < 1e-5 * H_rm

    save_dir = tmp_path / "rmst_model_dir"
    est_fit.save(save_dir, as_directory=True)
    loaded = UnifiedCausalPipelineV35.load(save_dir)
    p_ld = loaded.predict(q_rm)
    assert float(np.max(np.abs(p_ld.mu0 - p_pr.mu0))) == 0.0
    assert float(np.max(np.abs(p_ld.mu1 - p_pr.mu1))) == 0.0
    # AUD10-M2-P2-01: hidden dotfile inside directory archive must be rejected fail-closed!
    (save_dir / ".hidden_extra").write_text("tamper", encoding="utf-8")
    with pytest.raises(ValueError, match="Directory member whitelist mismatch"):
        load_fitted_state(save_dir)

    # 5. AUD10-M2-P1-05: verify OAL propensity blend has zero Z_extra_tr inner-CV leakage in unified_v3
    #    and exact 0.0 inner-fold A_tr[iva] isolation on fit_fold_local_oal_propensity_blend.
    from oci.swarm_pipeline.feasibility import _fit_arm_sym_oal_weights, fit_fold_local_oal_propensity_blend

    u3_src = (Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline" / "unified_v3.py").read_text(encoding="utf-8")
    assert "Z_extra_tr=prop_xb_ref" not in u3_src
    rng_oal = np.random.default_rng(1405)
    n_oal = 240
    X_oal = rng_oal.normal(size=(n_oal, 12))
    A_oal = (rng_oal.uniform(size=n_oal) < expit(1.4 * X_oal[:, 0] - 0.9 * X_oal[:, 1])).astype(np.int64)
    Y_oal = 0.6 * X_oal[:, 1] + rng_oal.normal(scale=0.5, size=n_oal)
    f_oal = np.arange(n_oal, dtype=np.int64) % 4
    w_base, _ = _fit_arm_sym_oal_weights(X_oal[f_oal != 0], A_oal[f_oal != 0], Y_oal[f_oal != 0])
    A_pert = A_oal.copy()
    A_pert[f_oal == 0] = 1 - A_pert[f_oal == 0]
    w_pert, _ = _fit_arm_sym_oal_weights(X_oal[f_oal != 0], A_pert[f_oal != 0], Y_oal[f_oal != 0])
    assert float(np.max(np.abs(w_base - w_pert))) == 0.0
    e_oal_a = np.clip(expit(1.2 * X_oal[:, 0]), 0.05, 0.95)
    e_va_out, _, _, _ = fit_fold_local_oal_propensity_blend(
        X_tr=X_oal, X_va=X_oal[:20], a_tr_int=A_oal, y_tr=Y_oal,
        e_in=e_oal_a, e_va=e_oal_a[:20], alpha0_in=1.0 / (1.0 - e_oal_a), alpha1_in=1.0 / e_oal_a,
        alpha0_va=1.0 / (1.0 - e_oal_a[:20]), alpha1_va=1.0 / e_oal_a[:20],
        mu0_in=np.zeros(n_oal), mu1_in=np.zeros(n_oal), in_folds=f_oal, eta_clip=0.05,
    )
    assert np.all(np.isfinite(e_va_out))


def test_r10_aud10_m3_p0_01_inner_fold_isolation_and_p0_02b_p2_01(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Closure regressions for AUD10-M3-P0-01, AUD10-M3-P0-02 (neural_numeric R9 parity), and AUD10-M3-P2-01."""
    import ast

    from oci.swarm_pipeline import feasibility as feas_mod
    from oci.swarm_pipeline.neural_numeric import (
        _UNIT_SPECS_R9,
        _UNIT_SPECS_R10,
        _parse_trailing_unit,
        canonicalize_note_units_text,
    )
    from oci.swarm_pipeline.unified_v3 import (
        UnifiedCausalPipelineV35,
        _BlockBundle,
        _fit_outer_fold_universe,
    )

    # ------------------------------------------------------------------
    # 1. AUD10-M3-P0-01 (Part A): fixed-partition small_n_r9 boundary
    #    crossing (21 -> 19 treated in outer tr) on BOTH M_in=3 and M_in=5,
    #    verifying EXACT 0.0 diff on e_in, alpha0_in, alpha1_in, mu0_in, mu1_in!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20260301)
    n_tr, n_va, n_q = 72, 18, 6
    X_all = rng.normal(size=(n_tr + n_va + n_q, 8))
    bf_tr = _BlockBundle(
        {"manual": X_all[:n_tr]}, {"manual": [f"x{j}" for j in range(8)]}, ("manual",)
    )
    bf_va = _BlockBundle(
        {"manual": X_all[n_tr : n_tr + n_va]}, {"manual": [f"x{j}" for j in range(8)]}, ("manual",)
    )
    bf_q = _BlockBundle(
        {"manual": X_all[n_tr + n_va :]}, {"manual": [f"x{j}" for j in range(8)]}, ("manual",)
    )
    Y_cont = 1.2 * X_all[:n_tr, 0] - 0.7 * X_all[:n_tr, 1] + rng.normal(scale=0.5, size=n_tr)

    captured_oal: list[dict[str, np.ndarray]] = []
    orig_oal = feas_mod.fit_fold_local_oal_propensity_blend

    def _spy_oal(**kwargs: Any) -> Any:
        captured_oal.append(
            {
                "e_in": np.asarray(kwargs["e_in"], dtype=np.float64).copy(),
                "alpha0_in": np.asarray(kwargs["alpha0_in"], dtype=np.float64).copy(),
                "alpha1_in": np.asarray(kwargs["alpha1_in"], dtype=np.float64).copy(),
                "mu0_in": np.asarray(kwargs["mu0_in"], dtype=np.float64).copy(),
                "mu1_in": np.asarray(kwargs["mu1_in"], dtype=np.float64).copy(),
                "eta_clip": float(kwargs["eta_clip"]),
                "eta_clip_by_fold": dict(kwargs.get("eta_clip_by_fold") or {}),
            }
        )
        return orig_oal(**kwargs)

    monkeypatch.setattr(feas_mod, "fit_fold_local_oal_propensity_blend", _spy_oal)

    for m_in in (3, 5):
        in_f = np.repeat(np.arange(m_in, dtype=np.int64), n_tr // m_in + 1)[:n_tr]
        iva0 = np.where(in_f == 0)[0]
        itr0 = np.where(in_f != 0)[0]
        # Build A_21 with 17 treated in itr0 and 4 treated in iva0 (total 21 >= 20),
        # then flip 2 treated rows inside iva0 -> A_19 has 19 < 20 (crosses small_n_r9!).
        A_21 = np.zeros(n_tr, dtype=np.int8)
        A_21[itr0[:17]] = 1
        A_21[iva0[:4]] = 1
        A_19 = A_21.copy()
        A_19[iva0[:2]] = 0
        assert int(np.sum(A_21)) == 21 and int(np.sum(A_19)) == 19
        assert np.array_equal(A_21[itr0], A_19[itr0])

        common_kw = dict(
            bf_tr=bf_tr,
            bf_va=bf_va,
            bf_q=bf_q,
            Y_tr_raw=Y_cont,
            t_tr_norm=None,
            ev_tr=None,
            outcome_type="continuous",
            fold_k=0,
            mode="full",
            alpha_grid=(0.0, 0.5, 1.0),
            rmst_n_bins=12,
            cf_trees=16,
            seed=19,
            v33_deep=True,
            v34_hardened=True,
            v35_enhanced=True,
            use_arm_calibration=True,
            use_cross_modal_riesz=True,
            use_r9_nonlinear_screen=True,
            use_r10_xmodal_bilin=True,
            use_r10_prop_null_cand=True,
            use_r10_oal_propensity=True,
            in_folds_override=in_f,
        )
        captured_oal.clear()
        _fit_outer_fold_universe(A_tr_int=A_21, **common_kw)
        cap_21 = captured_oal[-1]
        captured_oal.clear()
        _fit_outer_fold_universe(A_tr_int=A_19, **common_kw)
        cap_19 = captured_oal[-1]
        for k_arr in ("e_in", "alpha0_in", "alpha1_in", "mu0_in", "mu1_in"):
            diff_m = float(np.max(np.abs(cap_21[k_arr][iva0] - cap_19[k_arr][iva0])))
            assert diff_m == 0.0, f"AUD10-M3-P0-01 leak (M_in={m_in}) on {k_arr}[iva0]: {diff_m}"
        # Verify inner OAL clipping uses strictly itr-local eta_clip_by_fold[0] (exact 0.0 diff even
        # when outer eta_clip jumps from 0.015 to ~0.11875 across the 21 -> 19 boundary!).
        assert cap_21["eta_clip"] != cap_19["eta_clip"]
        assert cap_21["eta_clip_by_fold"][0] == cap_19["eta_clip_by_fold"][0]
        seen_oal_21_19: list[list[np.ndarray]] = []
        orig_z_b = feas_mod._dropped_propensity_resid_coupling_z

        def _spy_z_b(e_in_c: np.ndarray, e_o_in: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            seen_oal_21_19[-1].append(np.asarray(e_o_in, dtype=np.float64).copy())
            return orig_z_b(e_in_c, e_o_in, *args, **kwargs)

        monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", _spy_z_b)
        e_hi_21 = np.clip(expit(3.0 * X_all[:n_tr, 1]), 0.02, 0.98)
        for a_cur_b, cap_cur_b in ((A_21, cap_21), (A_19, cap_19)):
            seen_oal_21_19.append([])
            orig_oal(
                X_tr=X_all[:n_tr],
                X_va=X_all[n_tr : n_tr + n_va],
                a_tr_int=a_cur_b,
                y_tr=Y_cont,
                e_in=e_hi_21,
                e_va=e_hi_21[:n_va],
                alpha0_in=1.0 / (1.0 - e_hi_21),
                alpha1_in=1.0 / e_hi_21,
                alpha0_va=1.0 / (1.0 - e_hi_21[:n_va]),
                alpha1_va=1.0 / e_hi_21[:n_va],
                mu0_in=cap_cur_b["mu0_in"],
                mu1_in=cap_cur_b["mu1_in"],
                in_folds=in_f,
                eta_clip=cap_cur_b["eta_clip"],
                eta_clip_by_fold=cap_cur_b["eta_clip_by_fold"],
            )
        monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", orig_z_b)
        assert len(seen_oal_21_19[0]) == 4 and len(seen_oal_21_19[1]) == 4
        for arr_21, arr_19 in zip(seen_oal_21_19[0], seen_oal_21_19[1], strict=True):
            diff_oal_clip = float(np.max(np.abs(arr_21[iva0] - arr_19[iva0])))
            assert diff_oal_clip == 0.0, f"AUD10-M3-P0-01 OAL inner clip leak (M_in={m_in}): {diff_oal_clip}"

    # ------------------------------------------------------------------
    # 2. AUD10-M3-P0-01 (Part B): A_tr[0] flip when row 0 is in held-out
    #    iva0 with cross-modal Riesz active, PLUS exact A <-> 1-A swap!
    # ------------------------------------------------------------------
    n_tr2, n_va2 = 90, 18
    X_tab2 = rng.normal(size=(n_tr2 + n_va2, 6))
    X_ts2 = rng.normal(size=(n_tr2 + n_va2, 6))
    bf_tr2 = _BlockBundle(
        {"manual": X_tab2[:n_tr2], "longitudinal_ts": X_ts2[:n_tr2]},
        {"manual": [f"m{j}" for j in range(6)], "longitudinal_ts": [f"ts__labs__l{j}__last" for j in range(6)]},
        ("manual", "longitudinal_ts"),
    )
    bf_va2 = _BlockBundle(
        {"manual": X_tab2[n_tr2:], "longitudinal_ts": X_ts2[n_tr2:]},
        {"manual": [f"m{j}" for j in range(6)], "longitudinal_ts": [f"ts__labs__l{j}__last" for j in range(6)]},
        ("manual", "longitudinal_ts"),
    )
    bf_q2 = _BlockBundle(
        {"manual": np.zeros((0, 6), dtype=np.float64), "longitudinal_ts": np.zeros((0, 6), dtype=np.float64)},
        {"manual": [f"m{j}" for j in range(6)], "longitudinal_ts": [f"ts__labs__l{j}__last" for j in range(6)]},
        ("manual", "longitudinal_ts"),
    )
    in_f2 = np.arange(n_tr2, dtype=np.int64) % 3
    iva0_2 = np.where(in_f2 == 0)[0]
    assert 0 in iva0_2
    A_base2 = (rng.uniform(size=n_tr2) < expit(0.7 * X_tab2[:n_tr2, 0] * X_ts2[:n_tr2, 0])).astype(np.int8)
    A_base2[0] = 0
    A_flip0 = A_base2.copy()
    A_flip0[0] = 1  # Flips A_tr[0] inside held-out fold 0!
    Y_bin2 = (rng.uniform(size=n_tr2) < expit(0.8 * X_tab2[:n_tr2, 0] + 0.5 * A_base2)).astype(np.float64)
    kw2 = dict(
        bf_tr=bf_tr2,
        bf_va=bf_va2,
        bf_q=bf_q2,
        Y_tr_raw=Y_bin2,
        t_tr_norm=None,
        ev_tr=None,
        outcome_type="binary",
        fold_k=0,
        mode="full",
        alpha_grid=(0.0, 0.5, 1.0),
        rmst_n_bins=12,
        cf_trees=16,
        seed=23,
        v33_deep=True,
        v34_hardened=True,
        v35_enhanced=True,
        use_arm_calibration=True,
        use_cross_modal_riesz=True,
        use_r9_nonlinear_screen=True,
        use_r10_xmodal_bilin=True,
        use_r10_prop_null_cand=True,
        use_r10_bin_logodds_cal=True,
        use_r10_oal_propensity=True,
        in_folds_override=in_f2,
    )
    captured_oal.clear()
    _fit_outer_fold_universe(A_tr_int=A_base2, **kw2)
    cap_b2 = captured_oal[-1]
    captured_oal.clear()
    _fit_outer_fold_universe(A_tr_int=A_flip0, **kw2)
    cap_f0 = captured_oal[-1]
    for k_arr in ("e_in", "alpha0_in", "alpha1_in", "mu0_in", "mu1_in"):
        diff_0 = float(np.max(np.abs(cap_b2[k_arr][iva0_2] - cap_f0[k_arr][iva0_2])))
        assert diff_0 == 0.0, f"AUD10-M3-P0-01 A_tr[0] flip leak on {k_arr}[iva0]: {diff_0}"

    # Verify exact A <-> 1 - A treatment-swap equivariance preserved under local arm orientation!
    captured_oal.clear()
    _fit_outer_fold_universe(A_tr_int=(1 - A_base2).astype(np.int8), **kw2)
    cap_sw = captured_oal[-1]
    assert float(np.max(np.abs(cap_sw["e_in"] - (1.0 - cap_b2["e_in"])))) <= 1e-12
    assert float(np.max(np.abs(cap_sw["alpha1_in"] - cap_b2["alpha0_in"]))) <= 1e-11
    assert float(np.max(np.abs(cap_sw["alpha0_in"] - cap_b2["alpha1_in"]))) <= 1e-11

    monkeypatch.setattr(feas_mod, "fit_fold_local_oal_propensity_blend", orig_oal)

    # ------------------------------------------------------------------
    # 3. AUD10-M3-P0-01 (Part C): feasibility.py sparse-fold OAL fallback
    #    must NEVER initialize from full-tr mean(a_tr) or leak a_tr[iva]!
    # ------------------------------------------------------------------
    n_sp = 60
    X_sp = rng.normal(size=(n_sp, 8))
    Y_sp = 1.5 * X_sp[:, 0] + rng.normal(scale=0.3, size=n_sp)
    f_sp = np.repeat(np.array([0, 1, 2], dtype=np.int64), 20)
    # Fold 0's itr (rows 20..59) has only 2 treated (< 3 -> skipped); iva (rows 0..19) has 8 treated.
    a_sp1 = np.zeros(n_sp, dtype=np.int64)
    a_sp1[0:8] = 1
    a_sp1[20:22] = 1
    a_sp2 = a_sp1.copy()
    a_sp2[0:10] = 1  # Perturbs fold 0 ONLY; itr (rows 20..59) unchanged!
    # Spy _dropped_propensity_resid_coupling_z to observe exact e_oal_in[f == 0]
    seen_e_oal: list[np.ndarray] = []
    orig_z = feas_mod._dropped_propensity_resid_coupling_z

    def _spy_z(e_in_c: np.ndarray, e_o_in: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        seen_e_oal.append(np.asarray(e_o_in, dtype=np.float64).copy())
        return orig_z(e_in_c, e_o_in, *args, **kwargs)

    monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", _spy_z)
    e_hi_var = np.clip(expit(3.0 * X_sp[:, 1]), 0.02, 0.98)
    for a_cur in (a_sp1, a_sp2):
        seen_e_oal.clear()
        orig_oal(
            X_tr=X_sp,
            X_va=X_sp[:10],
            a_tr_int=a_cur,
            y_tr=Y_sp,
            e_in=e_hi_var,
            e_va=e_hi_var[:10],
            alpha0_in=1.0 / (1.0 - e_hi_var),
            alpha1_in=1.0 / e_hi_var,
            alpha0_va=1.0 / (1.0 - e_hi_var[:10]),
            alpha1_va=1.0 / e_hi_var[:10],
            mu0_in=np.zeros(n_sp),
            mu1_in=np.zeros(n_sp),
            in_folds=f_sp,
            eta_clip=0.05,
        )
        assert len(seen_e_oal) > 0
        # Fold 0's itr has 2/40 = 0.05 treated -> must equal exact 0.05 (NOT mean(a_tr) = 10/60 or 12/60!)
        for arr_e in seen_e_oal:
            assert float(np.max(np.abs(arr_e[f_sp == 0] - 0.05))) == 0.0
    monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", orig_z)

    # ------------------------------------------------------------------
    # 4. AUD10-M3-P0-02 (Part B): neural_numeric.py archival R9 parity
    #    (_UNIT_SPECS_R9 restores [:19]; compositional SI strictly R10-only!)
    # ------------------------------------------------------------------
    assert len(_UNIT_SPECS_R10) - len(_UNIT_SPECS_R9) == 5
    sample_r10_note = "panel 140 mEq/L, trace 1000 pmol/L, pressure 120 mmHg, dose 200 cGy"
    # Archival R9 (extended_units=True, compositional_units=False): cGy -> Gy, but mEq/L, pmol/L, mmHg unchanged!
    canon_r9 = canonicalize_note_units_text(
        sample_r10_note, extended_units=True, allow_kv_ratios=True, compositional_units=False
    )
    assert "140 mEq/L" in canon_r9 and "1000 pmol/L" in canon_r9 and "120 mmHg" in canon_r9
    assert "2 Gy" in canon_r9
    # R10 (compositional_units=True): canonicalizes all three!
    canon_r10 = canonicalize_note_units_text(
        sample_r10_note, extended_units=True, allow_kv_ratios=True, compositional_units=True
    )
    assert "1e-06 mmol/L" in canon_r10 and "140 mEq/L" in canon_r10 and "120 mmHg" in canon_r10
    _, fam_r9_pm, _, _ = _parse_trailing_unit(" pmol/L", 0, extended_units=True, compositional_units=False)
    _, fam_r10_pm, _, _ = _parse_trailing_unit(" pmol/L", 0, extended_units=True, compositional_units=True)
    assert fam_r9_pm == "unknown" and fam_r10_pm == "molar_conc"
    _, fam_r9_meq, _, _ = _parse_trailing_unit(" mEq/L", 0, extended_units=True, compositional_units=False)
    _, fam_r10_meq, _, _ = _parse_trailing_unit(" mEq/L", 0, extended_units=True, compositional_units=True)
    assert fam_r9_meq == "unknown" and fam_r10_meq == "equiv_conc"

    # Verify round9_unified() vs round10_unified() .fit()/.predict()/.save()/.load() parity with notes!
    h_notes = tuple(
        PatientHistory(
            notes=(
                PatientNote(
                    day=-5.0,
                    note_type="progress",
                    text=f"trace assay {100.0 + 50.0 * (i % 7):.1f} pmol/L, pressure {110 + (i % 20)} mmHg",
                ),
            )
        )
        for i in range(60)
    )
    X_mn = rng.normal(size=(60, 4))
    A_mn = (rng.uniform(size=52) < 0.5).astype(np.int8)
    Y_mn = 0.5 * X_mn[:52, 0] + 0.4 * A_mn + rng.normal(scale=0.3, size=52)
    st_mn = FactualStudy(
        "r10_m3_p0_02b_parity",
        "continuous",
        "multimodal",
        A_mn,
        Y_mn,
        8,
        X_mn[:52],
        X_mn[52:],
        histories_ctx=h_notes[:52],
        histories_q=h_notes[52:],
    )
    for label_e, est_ctor in (
        ("r9", UnifiedCausalPipelineV35.round9_unified),
        ("r10", UnifiedCausalPipelineV35.round10_unified),
    ):
        kw_e = dict(n_folds=2, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, cf_trees=12)
        p_fp = est_ctor(**kw_e).fit_predict(st_mn, seed=0)
        m_fit = est_ctor(**kw_e).fit(st_mn, seed=0)
        q_c = QueryCohort.from_study(st_mn)
        p_pr = m_fit.predict(q_c)
        assert float(np.max(np.abs(p_pr.cate - p_fp.cate))) < 1e-5, f"{label_e} fit/predict mismatch"
        d_sv = tmp_path / f"sv_{label_e}"
        m_fit.save(d_sv, as_directory=True)
        p_ld = UnifiedCausalPipelineV35.load(d_sv).predict(q_c)
        assert float(np.max(np.abs(p_ld.cate - p_pr.cate))) == 0.0, f"{label_e} save/load mismatch"

    # ------------------------------------------------------------------
    # 5. AUD10-M3-P2-01: zero duplicate method definitions in featurizer_v2.py
    # ------------------------------------------------------------------
    f2_path = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline" / "featurizer_v2.py"
    f2_tree = ast.parse(f2_path.read_text(encoding="utf-8"), filename=str(f2_path))
    for node in ast.walk(f2_tree):
        if isinstance(node, ast.ClassDef):
            mnames = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            dups = sorted({m for m in mnames if mnames.count(m) > 1})
            assert not dups, f"Duplicate methods on {node.name} in featurizer_v2.py: {dups}"


def test_r10_aud10_m3_c2_level2_nested_and_oal_ref_feature_isolation(monkeypatch: Any) -> None:
    """Cycle-2 closure regressions for AUD10-M3-P0-01 (level-2 nested isolation) & AUD10-M2-P1-05 (OAL ref clip & inner std)."""
    from oci.swarm_pipeline import feasibility as feas_mod
    from oci.swarm_pipeline import round3_components as r3c_mod
    from oci.swarm_pipeline import unified_v3 as uv3_mod
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _fit_outer_fold_universe

    # ------------------------------------------------------------------
    # 1. AUD10-M2-P1-05: OAL reference propensity/Riesz clipping (fold-local
    #    eta_clip_by_fold) + per-fold inner feature standardization (0.0
    #    same-fold feature cross-dependence) + exact col_perm/swap/affine_Y.
    # ------------------------------------------------------------------
    rng_o = np.random.default_rng(20260302)
    n_o, n_vo, d_o = 90, 20, 8
    X_tr_o = rng_o.normal(size=(n_o, d_o))
    X_va_o = rng_o.normal(size=(n_vo, d_o))
    f_o = np.repeat(np.arange(3, dtype=np.int64), n_o // 3)
    a_o = (rng_o.random(n_o) < 0.35).astype(np.int64)
    e_in_o = expit(2.2 * X_tr_o[:, 0] - 1.8 * X_tr_o[:, 1])
    e_va_o = expit(2.2 * X_va_o[:, 0] - 1.8 * X_va_o[:, 1])
    al0_in_o = np.clip(1.0 / np.clip(1.0 - e_in_o, 1e-3, 1.0), 1.0, 45.0)
    al1_in_o = np.clip(1.0 / np.clip(e_in_o, 1e-3, 1.0), 1.0, 45.0)
    al0_va_o = np.clip(1.0 / np.clip(1.0 - e_va_o, 1e-3, 1.0), 1.0, 45.0)
    al1_va_o = np.clip(1.0 / np.clip(e_va_o, 1e-3, 1.0), 1.0, 45.0)
    mu0_o = 1.5 * X_tr_o[:, 2] - 1.0 * X_tr_o[:, 3]
    mu1_o = mu0_o + 0.5
    y_o = np.where(a_o == 1, mu1_o, mu0_o) + rng_o.normal(scale=0.5, size=n_o)
    eta_map_o = {0: 0.10, 1: 0.10, 2: 0.10}

    orig_guard = feas_mod._dropped_propensity_resid_coupling_z
    orig_ess = feas_mod._within_arm_ess_and_leverage

    def _run_oal_spy(**kw: Any) -> tuple[Any, list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
        g_calls: list[tuple[np.ndarray, np.ndarray]] = []
        e_calls: list[np.ndarray] = []

        def _spy_g(e_ref: np.ndarray, e_cand: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            g_calls.append((np.asarray(e_ref, dtype=np.float64).copy(), np.asarray(e_cand, dtype=np.float64).copy()))
            return orig_guard(e_ref, e_cand, *args, **kwargs)

        def _spy_e(w_arm: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            e_calls.append(np.asarray(w_arm, dtype=np.float64).copy())
            return orig_ess(w_arm, *args, **kwargs)

        monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", _spy_g)
        monkeypatch.setattr(feas_mod, "_within_arm_ess_and_leverage", _spy_e)
        try:
            out_o = feas_mod.fit_fold_local_oal_propensity_blend(**kw)
        finally:
            monkeypatch.setattr(feas_mod, "_dropped_propensity_resid_coupling_z", orig_guard)
            monkeypatch.setattr(feas_mod, "_within_arm_ess_and_leverage", orig_ess)
        return out_o, g_calls, e_calls

    base_oal_kw = dict(
        X_tr=X_tr_o,
        X_va=X_va_o,
        a_tr_int=a_o,
        y_tr=y_o,
        e_in=e_in_o,
        e_va=e_va_o,
        alpha0_in=al0_in_o,
        alpha1_in=al1_in_o,
        alpha0_va=al0_va_o,
        alpha1_va=al1_va_o,
        mu0_in=mu0_o,
        mu1_in=mu1_o,
        in_folds=f_o,
        eta_clip=0.015,
        eta_clip_by_fold=eta_map_o,
    )
    out_eta1, g_eta1, ess_eta1 = _run_oal_spy(**base_oal_kw)
    _, g_eta2, ess_eta2 = _run_oal_spy(**dict(base_oal_kw, eta_clip=0.11875))
    assert len(g_eta1) == 4 and len(g_eta2) == 4
    for (r1, c1), (r2, c2) in zip(g_eta1, g_eta2, strict=True):
        assert float(np.max(np.abs(r1 - r2))) == 0.0, "OAL reference propensity leaked outer eta_clip!"
        assert float(np.max(np.abs(c1 - c2))) == 0.0, "OAL candidate propensity leaked outer eta_clip!"
    assert len(ess_eta1) >= 2 and len(ess_eta2) >= 2
    for w1, w2 in zip(ess_eta1[:2], ess_eta2[:2], strict=True):
        assert float(np.max(np.abs(w1 - w2))) == 0.0, "OAL reference Riesz weights leaked outer eta_clip!"

    # Same-fold single-row feature perturbation: X_tr[iva0[0]] += 50.0 -> 0.0 shift on all other fold-0 rows!
    X_tr_fp = X_tr_o.copy()
    X_tr_fp[0, :] += 50.0
    _, g_fp, _ = _run_oal_spy(**dict(base_oal_kw, X_tr=X_tr_fp))
    assert len(g_fp) == 4
    iva0_rest = np.flatnonzero(f_o == 0)[1:]
    for (_, c1), (_, c_fp) in zip(g_eta1, g_fp, strict=True):
        assert float(np.max(np.abs(c1[iva0_rest] - c_fp[iva0_rest]))) == 0.0

    # Exact col_perm, A <-> 1 - A swap, and affine-Y invariance under per-fold standardization
    perm_o = rng_o.permutation(d_o)
    out_perm, _, _ = _run_oal_spy(**dict(base_oal_kw, X_tr=X_tr_o[:, perm_o], X_va=X_va_o[:, perm_o]))
    assert float(np.max(np.abs(out_eta1[0] - out_perm[0]))) == 0.0
    out_sw, _, _ = _run_oal_spy(
        **dict(
            base_oal_kw,
            a_tr_int=1 - a_o,
            e_in=1.0 - e_in_o,
            e_va=1.0 - e_va_o,
            alpha0_in=al1_in_o,
            alpha1_in=al0_in_o,
            alpha0_va=al1_va_o,
            alpha1_va=al0_va_o,
            mu0_in=mu1_o,
            mu1_in=mu0_o,
        )
    )
    assert float(np.max(np.abs(out_eta1[0] - (1.0 - out_sw[0])))) <= 1e-12
    out_aff, _, _ = _run_oal_spy(
        **dict(base_oal_kw, y_tr=3.7 * y_o - 11.2, mu0_in=3.7 * mu0_o - 11.2, mu1_in=3.7 * mu1_o - 11.2)
    )
    assert float(np.max(np.abs(out_eta1[0] - out_aff[0]))) <= 1e-12

    # ------------------------------------------------------------------
    # 2. AUD10-M3-P0-01: Level-2 nested candidate-mask & clipping isolation
    #    on BOTH M_in=3 (seed 9807, 33/32/31, 21 -> 19) AND M_in=5 (76 parent,
    #    21 -> 19), plus _auxiliary_propensities (src len 60, 21 -> 19).
    # ------------------------------------------------------------------
    def _build_nested_bundle(seed_b: int, n_tr_b: int, n_va_b: int = 24, n_q_b: int = 6, d_b: int = 8) -> tuple[Any, ...]:
        rg = np.random.default_rng(seed_b)
        Xb = rg.normal(size=(n_tr_b + n_va_b + n_q_b, d_b))
        b_tr = _BlockBundle({"manual": Xb[:n_tr_b]}, {"manual": [f"x{j}" for j in range(d_b)]}, ("manual",))
        b_va = _BlockBundle(
            {"manual": Xb[n_tr_b : n_tr_b + n_va_b]}, {"manual": [f"x{j}" for j in range(d_b)]}, ("manual",)
        )
        b_q = _BlockBundle({"manual": Xb[n_tr_b + n_va_b :]}, {"manual": [f"x{j}" for j in range(d_b)]}, ("manual",))
        yb = (rg.random(n_tr_b) < expit(-0.2 + 0.6 * Xb[:n_tr_b, 0] - 0.5 * Xb[:n_tr_b, 2])).astype(np.float64)
        return b_tr, b_va, b_q, yb

    def _r10_nested_kw(b_tr: Any, b_va: Any, b_q: Any, yb: np.ndarray, in_f: np.ndarray, seed_r: int) -> dict[str, Any]:
        return dict(
            bf_tr=b_tr,
            bf_va=b_va,
            bf_q=b_q,
            Y_tr_raw=yb,
            t_tr_norm=None,
            ev_tr=None,
            outcome_type="binary",
            fold_k=0,
            mode="full",
            alpha_grid=(0.0, 0.5, 1.0),
            rmst_n_bins=12,
            cf_trees=16,
            seed=seed_r,
            v33_deep=True,
            v34_hardened=True,
            v35_enhanced=True,
            use_arm_calibration=True,
            use_cross_modal_riesz=True,
            use_r9_nonlinear_screen=True,
            use_r10_xmodal_bilin=True,
            use_r10_prop_null_cand=True,
            use_r10_bin_logodds_cal=True,
            use_r10_oal_propensity=True,
            in_folds_override=in_f,
        )

    orig_riesz = uv3_mod.fit_calibrated_riesz_sl_arm
    orig_cal = uv3_mod.calibrate_arm_predictions
    orig_temp = r3c_mod._fit_tan_temp_anti_shrink
    orig_bal = r3c_mod._fit_tan_anchored_bal
    orig_tan_smp = r3c_mod.solve_tan_cal_simplex
    orig_swap = uv3_mod._swap_symmetric_folds

    def _run_nested_capture(
        A_vec: np.ndarray, kw_run: dict[str, Any], fixed_2fold: np.ndarray | None = None
    ) -> dict[str, list[Any]]:
        cap: dict[str, list[Any]] = {"riesz": [], "cal": [], "temp": [], "bal": [], "simplex": []}

        def _p_swap(a_i: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
            if fixed_2fold is not None and len(a_i) == len(fixed_2fold) and k == 2:
                return fixed_2fold.copy()
            return orig_swap(a_i, k, seed=seed)

        def _s_riesz(*args: Any, **kwargs: Any) -> Any:
            e_mj = kwargs.get("e_arm_mj_by_fold")
            sub_cal = kwargs.get("sub_calibration")
            cap["riesz"].append(
                {
                    "e_mj_0": (e_mj[0][0].copy(), e_mj[0][1].copy()) if (e_mj and 0 in e_mj) else None,
                    "sub_cal_0": (
                        {int(k): v.copy() for k, v in sub_cal[0].training.items()}
                        if (sub_cal and 0 in sub_cal)
                        else None
                    ),
                }
            )
            return orig_riesz(*args, **kwargs)

        def _s_cal(mu_in: np.ndarray, y: np.ndarray, arm_mask: np.ndarray, w: Any, folds: Any, evals: Any, **kwargs: Any) -> Any:
            cap["cal"].append(
                {
                    "len": len(mu_in),
                    "mu_in": np.asarray(mu_in, dtype=np.float64).copy(),
                    "w": np.asarray(w, dtype=np.float64).copy() if w is not None else None,
                }
            )
            return orig_cal(mu_in, y, arm_mask, w, folds, evals, **kwargs)

        def _s_temp(eta0_tr: np.ndarray, eta0_va: np.ndarray, t_tr: np.ndarray, *args: Any, **kw: Any) -> Any:
            out_t = orig_temp(eta0_tr, eta0_va, t_tr, *args, **kw)
            pred_t = out_t[0] if isinstance(out_t, tuple) else out_t
            cap["temp"].append(
                (len(eta0_tr), len(eta0_va), np.asarray(eta0_va, dtype=np.float64).copy(), np.asarray(pred_t, dtype=np.float64).copy())
            )
            return out_t

        def _s_bal(Z_tr: np.ndarray, Z_va: np.ndarray, eta0_tr: np.ndarray, eta0_va: np.ndarray, t_tr: np.ndarray, *args: Any, **kw: Any) -> Any:
            out_b = orig_bal(Z_tr, Z_va, eta0_tr, eta0_va, t_tr, *args, **kw)
            cap["bal"].append(
                (len(eta0_tr), len(eta0_va), np.asarray(eta0_va, dtype=np.float64).copy(), np.asarray(out_b, dtype=np.float64).copy())
            )
            return out_b

        def _s_smp(in_mat_s: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            cap["simplex"].append(np.asarray(in_mat_s, dtype=np.float64).copy())
            return orig_tan_smp(in_mat_s, *args, **kwargs)

        monkeypatch.setattr(uv3_mod, "fit_calibrated_riesz_sl_arm", _s_riesz)
        monkeypatch.setattr(uv3_mod, "calibrate_arm_predictions", _s_cal)
        monkeypatch.setattr(r3c_mod, "_fit_tan_temp_anti_shrink", _s_temp)
        monkeypatch.setattr(r3c_mod, "_fit_tan_anchored_bal", _s_bal)
        monkeypatch.setattr(r3c_mod, "solve_tan_cal_simplex", _s_smp)
        monkeypatch.setattr(uv3_mod, "_swap_symmetric_folds", _p_swap)
        try:
            _fit_outer_fold_universe(A_tr_int=A_vec, **kw_run)
        finally:
            monkeypatch.setattr(uv3_mod, "fit_calibrated_riesz_sl_arm", orig_riesz)
            monkeypatch.setattr(uv3_mod, "calibrate_arm_predictions", orig_cal)
            monkeypatch.setattr(r3c_mod, "_fit_tan_temp_anti_shrink", orig_temp)
            monkeypatch.setattr(r3c_mod, "_fit_tan_anchored_bal", orig_bal)
            monkeypatch.setattr(r3c_mod, "solve_tan_cal_simplex", orig_tan_smp)
            monkeypatch.setattr(uv3_mod, "_swap_symmetric_folds", orig_swap)
        return cap

    # 2a. 3-fold level-2 counterexample (96 rows: 33/32/31; treated 11/11/10 -> 11/9/10; parent 21 -> 19)
    b3_tr, b3_va, b3_q, y3 = _build_nested_bundle(9807, 96)
    in_f3 = np.concatenate([np.zeros(33, dtype=np.int64), np.ones(32, dtype=np.int64), np.full(31, 2, dtype=np.int64)])
    A3_21 = np.zeros(96, dtype=np.int8)
    A3_21[np.where(in_f3 == 0)[0][:11]] = 1
    A3_21[np.where(in_f3 == 1)[0][:11]] = 1
    A3_21[np.where(in_f3 == 2)[0][:10]] = 1
    A3_19 = A3_21.copy()
    A3_19[np.where(in_f3 == 1)[0][:2]] = 0
    kw3 = _r10_nested_kw(b3_tr, b3_va, b3_q, y3, in_f3, seed_r=19)
    c3_21 = _run_nested_capture(A3_21, kw3)
    c3_19 = _run_nested_capture(A3_19, kw3)
    for arm_i in (0, 1):
        ix0, e0 = c3_21["riesz"][arm_i]["e_mj_0"]
        ix1, e1 = c3_19["riesz"][arm_i]["e_mj_0"]
        assert np.array_equal(ix0, ix1)
        assert float(np.max(np.abs(e0[in_f3[ix0] == 1] - e1[in_f3[ix0] == 1]))) == 0.0
    for k_cal in (2, 3):
        assert float(np.max(np.abs(c3_21["cal"][k_cal]["mu_in"][:32] - c3_19["cal"][k_cal]["mu_in"][:32]))) == 0.0
        assert float(np.max(np.abs(c3_21["cal"][k_cal]["w"][:32] - c3_19["cal"][k_cal]["w"][:32]))) == 0.0
    t_hits = 0
    for t0, t1 in zip(c3_21["temp"], c3_19["temp"], strict=True):
        if t0[0] == 31 and t0[1] == 32:
            t_hits += 1
            assert float(np.max(np.abs(t0[2] - t1[2]))) == 0.0
            assert float(np.max(np.abs(t0[3] - t1[3]))) == 0.0
    assert t_hits >= 2
    b_hits = 0
    for b0, b1 in zip(c3_21["bal"], c3_19["bal"], strict=True):
        if b0[0] == 31 and b0[1] == 32:
            b_hits += 1
            assert float(np.max(np.abs(b0[2] - b1[2]))) == 0.0
            assert float(np.max(np.abs(b0[3] - b1[3]))) == 0.0
    assert b_hits >= 4
    idx_mj3 = np.where(in_f3 != 0)[0]
    m_f1_3 = in_f3[idx_mj3] == 1
    s_hits = 0
    for p0, p1 in zip(c3_21["simplex"], c3_19["simplex"], strict=True):
        if p0.shape == p1.shape and p0.shape[0] == len(idx_mj3) and p0.shape[1] >= 4:
            s_hits += 1
            assert float(np.max(np.abs(p0[m_f1_3, :4] - p1[m_f1_3, :4]))) == 0.0
    assert s_hits >= 2

    # 2b. 5-fold level-2 counterexample (76-row parent, 2 halves: 11+10=21 -> 9+10=19)
    in_f5 = np.concatenate(
        [np.zeros(20, dtype=np.int64)] + [np.full(19, k, dtype=np.int64) for k in range(1, 5)]
    )
    idx_mj5 = np.where(in_f5 != 0)[0]
    sf5 = (np.arange(len(idx_mj5)) % 2).astype(np.int64)
    A5_21 = np.zeros(96, dtype=np.int8)
    A5_21[np.where(in_f5 == 0)[0][:6]] = 1
    A5_21[idx_mj5[sf5 == 0][:11]] = 1
    A5_21[idx_mj5[sf5 == 1][:10]] = 1
    A5_19 = A5_21.copy()
    A5_19[idx_mj5[sf5 == 0][:2]] = 0
    kw5 = _r10_nested_kw(b3_tr, b3_va, b3_q, y3, in_f5, seed_r=19)
    c5_21 = _run_nested_capture(A5_21, kw5, fixed_2fold=sf5)
    c5_19 = _run_nested_capture(A5_19, kw5, fixed_2fold=sf5)
    for arm_i in (0, 1):
        ix0, e0 = c5_21["riesz"][arm_i]["e_mj_0"]
        ix1, e1 = c5_19["riesz"][arm_i]["e_mj_0"]
        assert np.array_equal(ix0, ix1)
        assert float(np.max(np.abs(e0[sf5 == 0] - e1[sf5 == 0]))) == 0.0
    for k_cal in (2, 3):
        assert float(np.max(np.abs(c5_21["cal"][k_cal]["mu_in"][sf5 == 0] - c5_19["cal"][k_cal]["mu_in"][sf5 == 0]))) == 0.0
        assert float(np.max(np.abs(c5_21["cal"][k_cal]["w"][sf5 == 0] - c5_19["cal"][k_cal]["w"][sf5 == 0]))) == 0.0

    # 2c. _auxiliary_propensities level-2 counterexample (src len 60: 11+10=21 -> 9+10=19)
    ba_tr, ba_va, ba_q, ya = _build_nested_bundle(7771, 180)
    in_fa = np.concatenate([np.zeros(60, dtype=np.int64), np.ones(60, dtype=np.int64), np.full(60, 2, dtype=np.int64)])
    sf_a = (np.arange(60) % 2).astype(np.int64)
    Aa_21 = np.zeros(180, dtype=np.int8)
    Aa_21[np.where(in_fa == 0)[0][:22]] = 1
    Aa_21[np.where(in_fa == 2)[0][:22]] = 1
    Aa_21[np.where(in_fa == 1)[0][sf_a == 0][:11]] = 1
    Aa_21[np.where(in_fa == 1)[0][sf_a == 1][:10]] = 1
    Aa_19 = Aa_21.copy()
    Aa_19[np.where(in_fa == 1)[0][sf_a == 0][:2]] = 0
    kwa = _r10_nested_kw(ba_tr, ba_va, ba_q, ya, in_fa, seed_r=29)
    ca_21 = _run_nested_capture(Aa_21, kwa, fixed_2fold=sf_a)
    ca_19 = _run_nested_capture(Aa_19, kwa, fixed_2fold=sf_a)
    for arm_i in (0, 1):
        es0 = ca_21["riesz"][arm_i]["sub_cal_0"][2]
        es1 = ca_19["riesz"][arm_i]["sub_cal_0"][2]
        assert float(np.max(np.abs(es0[sf_a == 0] - es1[sf_a == 0]))) == 0.0
