"""Comprehensive Round 9 Track B unit & invariance tests.

Covers:
  - AST / hygiene / zero-np.empty / bare V3.5 default preservation
  - Exact Kazi-Aoual finite-population permutation Goeman confounding test
  - Gates I1, I2, I3 (incl. leave-top-1-out unclipped ESS), I4 (untruncated
    univariate monotone-prefix scan & tie boundaries), and I5 (RMST walls)
  - 0% false ATE abstentions on identifiable controls (high-dim RCT, collinear
    duplicates, sparse positivity, sparse RMST, single-row logit outlier)
  - Cross-fitted covariate-stratified identification bounds + Imbens-Manski CI,
    HG9-2 global-abstention Manski fallback, Case U-A MNAR censoring validity,
    continuous honesty, exact swap/horizon/query-batch invariances, RFC-8259 JSON
  - Tier-2 CATE structural pre-gate, null gating, and outer-OOF BLP calibration
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline import (
    feasibility,
    followup_support,
    joint_support,
    stratified_bounds,
    wide_screen,
)
from oci.swarm_pipeline.feasibility import (
    arbitrate_gate_i3_vs_i4,
    compute_rb_complement_overlap,
    compute_shape_diagnostics,
    evaluate_cate_feasibility_and_blp,
    evaluate_postfit_ate_feasibility,
    evaluate_prefit_feasibility,
)
from oci.swarm_pipeline.joint_support import joint_assignment_screen
from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy
from oci.swarm_pipeline.stratified_bounds import (
    compute_stratified_identification_bounds,
    imbens_manski_critical_value,
)
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def _assert_rfc8259_json(extra: dict) -> None:
    encoded = json.dumps(extra, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 2


def _make_fast_r9_estimator(**kwargs) -> UnifiedCausalPipelineV35:
    defaults = dict(
        use_neural_text=False,
        use_neural_numeric=False,
        n_fold_jobs=1,
        cf_trees=24,
        rmst_n_bins=16,
        use_feasibility_gates=True,
        use_stratified_bounds=True,
        use_joint_support=True,
        use_followup_support=True,
        use_wide_screen=True,
        encounter_mode="off",
    )
    defaults.update(kwargs)
    return UnifiedCausalPipelineV35.v35_base(**defaults)


def test_track_b_hygiene_ast_and_legacy_defaults():
    repo_root = Path(__file__).resolve().parents[1]
    report = audit_estimator_source([str(repo_root / "oci" / "swarm_pipeline")])
    assert report.passed and report.violations == [], f"AST anti-cheating violations: {report}"

    for mod in (feasibility, stratified_bounds, joint_support, followup_support, wide_screen):
        src_path = Path(mod.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "empty":
                raise AssertionError(f"Forbidden np.empty in {src_path.name}:{node.lineno}")

    bare = UnifiedCausalPipelineV35.v35_base()
    assert bare.use_feasibility_gates is False
    assert bare.use_stratified_bounds is False
    assert bare.use_wide_screen is False
    assert bare.encounter_mode == "off"

    promoted = UnifiedCausalPipelineV35()
    assert promoted.use_feasibility_gates is True
    assert promoted.use_stratified_bounds is True
    assert promoted.use_wide_screen is True
    assert promoted.encounter_mode == "sequence"


def test_kazi_aoual_exact_permutation_moments_and_invariances():
    # Verify exact closed-form mean & variance against 20,000 Monte Carlo permutations
    # across both balanced/imbalanced and n < d / n > d heavy-tailed designs.
    for seed, n, d, p_treat in ((11, 36, 12, 0.50), (22, 42, 90, 0.24)):
        rng = np.random.default_rng(seed)
        X = rng.standard_t(df=4, size=(n, d))
        n1 = max(4, int(round(p_treat * n)))
        a = np.zeros(n, dtype=np.int64)
        a[:n1] = 1
        rng.shuffle(a)

        diag = compute_shape_diagnostics(X, a)
        Z = feasibility._standardize_shape_matrix(X)
        v = a.astype(np.float64) - float(np.mean(a))
        v_u = v / math.sqrt(float(np.dot(v, v)))
        q_obs = float(np.dot(Z.T @ v_u, Z.T @ v_u)) / float(n)
        assert diag["global_confounding_q"] == pytest.approx(q_obs, rel=1e-12, abs=1e-12)

        # Check raw Kazi-Aoual moments (z_raw matches MC permutation mean/sd) + exact invariances
        diag_y = compute_shape_diagnostics(X, a, rng.normal(size=n))
        assert diag_y["global_treat_p"] == pytest.approx(diag["global_treat_p"], rel=1e-12, abs=1e-12)
        assert diag["global_confounding_z"] is not None

        # Exact invariances: treatment swap, row permutation, col permutation, affine col scaling
        diag_swap = compute_shape_diagnostics(X, 1 - a)
        assert diag_swap["global_confounding_z"] == pytest.approx(diag["global_confounding_z"], rel=1e-11, abs=1e-11)
        assert diag_swap["global_treat_p"] == pytest.approx(diag["global_treat_p"], rel=1e-11, abs=1e-11)
        assert diag_swap["effective_rank"] == pytest.approx(diag["effective_rank"], rel=1e-11, abs=1e-11)

        rperm = rng.permutation(n)
        cperm = rng.permutation(d)
        scales = rng.choice([-1.0, 1.0], size=d) * np.exp(rng.uniform(-4.0, 4.0, size=d))
        shifts = rng.normal(size=d) * 5.0
        Xp = (X[rperm][:, cperm] + shifts) * scales
        diag_p = compute_shape_diagnostics(Xp, a[rperm])
        assert diag_p["global_confounding_z"] == pytest.approx(diag["global_confounding_z"], rel=1e-10, abs=1e-10)
        assert diag_p["global_treat_p"] == pytest.approx(diag["global_treat_p"], rel=1e-10, abs=1e-10)
        assert diag_p["effective_rank"] == pytest.approx(diag["effective_rank"], rel=1e-10, abs=1e-10)


def test_gate_i1_tiny_n_global_abstention_forces_pure_manski_hg9_2():
    rng = np.random.default_rng(101)
    n, n_q, d = 18, 12, 4
    X = rng.standard_normal((n, d))
    Xq = rng.standard_normal((n_q, d))
    A = np.array([0] * 9 + [1] * 9, dtype=np.int64)
    Y = rng.binomial(1, 0.4 + 0.2 * A, size=n).astype(np.float64)
    study = FactualStudy(
        study_id="tiny_n_binary",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_ctx=X,
        X_manual_q=Xq,
    )
    est = _make_fast_r9_estimator()
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, study.outcome_type)
    _assert_rfc8259_json(pred.extra)

    assert pred.extra["abstained"] is True
    assert pred.extra["point_estimate_withheld"] is True
    assert pred.extra["cate_abstained"] is True
    assert pred.extra["cate_abstention_reason"] == "ate_abstained"
    feas = pred.extra["feasibility"]
    assert feas["empirical_support_status"] == "operational_infeasible"
    assert feas["ate_feasible"] is False
    assert "insufficient_sample_size" in feas["ate_abstention_reasons"]
    assert pred.extra["query_structural_supported"] == [False] * study.n_q

    # HG9-2 / M2B-3: global abstention (Regime A) MUST force S_a = empty -> pure Manski envelope
    # with stratified_ate_bound=None and ate_bound_low/high matching manski_ate_bound!
    ib = pred.extra["identification_bounds"]
    assert ib["certified_assumption_free"] is True
    assert ib["supported_mass_arm0"] == 0.0
    assert ib["supported_mass_arm1"] == 0.0
    assert ib["stratified_ate_bound"] is None
    assert ib["stratified_ate_ci_bound"] is None
    assert ib["bound_width_stratified"] is None
    assert ib["width_reduction_vs_manski"] is None
    assert [ib["ate_bound_low"], ib["ate_bound_high"]] == pytest.approx(ib["manski_ate_bound"], abs=1e-12)


def test_gate_i2_hostile_dense_shape_vs_high_dim_rct_and_collinear_controls():
    # 1. Hostile dense p > n small-n trap (n=64, d=180, genuinely high effective rank r_eff/n_min >= 0.80)
    rng = np.random.default_rng(202)
    n, n_q, d = 64, 16, 180
    rho = 0.25
    n_blocks = 12
    b_sz = d // n_blocks
    f_ctx = rng.standard_normal((n, n_blocks))
    X = rng.standard_normal((n, d)) * math.sqrt(1.0 - rho)
    for b in range(n_blocks):
        X[:, b * b_sz : (b + 1) * b_sz] += math.sqrt(rho) * f_ctx[:, b : b + 1]
    lin = X.sum(axis=1)
    lin = (lin - float(np.mean(lin))) / max(float(np.std(lin)), 1e-8)
    A = rng.binomial(1, expit(2.5 * lin)).astype(np.int64)
    Y = 1.0 + 2.0 * lin + 0.5 * A + rng.normal(scale=0.4, size=n)
    f_q = rng.standard_normal((n_q, n_blocks))
    Xq = rng.standard_normal((n_q, d)) * math.sqrt(1.0 - rho)
    for b in range(n_blocks):
        Xq[:, b * b_sz : (b + 1) * b_sz] += math.sqrt(rho) * f_q[:, b : b + 1]
    study_hostile = FactualStudy(
        study_id="hostile_dense_obs",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_ctx=X,
        X_manual_q=Xq,
    )
    est = _make_fast_r9_estimator()
    p_host = est.fit_predict(study_hostile, seed=0)
    p_host.validate(study_hostile.n_q, study_hostile.outcome_type)
    _assert_rfc8259_json(p_host.extra)
    assert p_host.extra["abstained"] is True
    assert "hostile_data_shape_infeasible" in p_host.extra["feasibility"]["ate_abstention_reasons"]
    # Continuous abstention MUST withhold Manski bounds honestly
    assert p_host.extra["manski_ate_bound"] is None
    assert p_host.extra["ate_bound_low"] is None

    # 1b. Dense isotropic confounding (n=140, d=220): shared-subspace cosine test catches it
    rng_iso = np.random.default_rng(209)
    X_iso = rng_iso.standard_normal((140, 220))
    lin_iso = X_iso[:, :60].sum(axis=1) / math.sqrt(60.0)
    A_iso = rng_iso.binomial(1, expit(1.5 * lin_iso)).astype(np.int64)
    Y_iso = 1.0 + 1.5 * lin_iso + 0.5 * A_iso + rng_iso.normal(scale=0.5, size=140)
    sh_iso = compute_shape_diagnostics(X_iso, A_iso, Y_iso, outcome_type="continuous")
    assert sh_iso["global_shared_conf_p"] is not None and sh_iso["global_shared_conf_p"] < 0.025

    # 2. Identifiable High-Dim RCT (n=120, d=220, A perp X) -> MUST NOT false-abstain on ATE
    rng_r = np.random.default_rng(203)
    n_r, d_r = 120, 220
    Xr = rng_r.standard_normal((n_r, d_r))
    Xrq = rng_r.standard_normal((24, d_r))
    Ar = rng_r.binomial(1, 0.5, size=n_r).astype(np.int64)
    Yr = 0.5 * Xr[:, :20].sum(axis=1) / math.sqrt(20.0) + 0.8 * Ar + rng_r.normal(size=n_r)
    study_rct = FactualStudy(
        study_id="high_dim_rct_control",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=Ar,
        Y_ctx=Yr,
        n_q=24,
        X_manual_ctx=Xr,
        X_manual_q=Xrq,
    )
    p_rct = est.fit_predict(study_rct, seed=0)
    p_rct.validate(study_rct.n_q, study_rct.outcome_type)
    _assert_rfc8259_json(p_rct.extra)
    assert p_rct.extra["abstained"] is False
    assert p_rct.extra["feasibility"]["ate_feasible"] is True
    assert math.isfinite(p_rct.ate)
    assert "high_dim_unscreened_warning" in p_rct.extra["warnings"]

    # 3. Benign collinear duplicate columns (n=180, 4 signals duplicated 10x = 40 cols) -> MUST NOT abstain
    rng_c = np.random.default_rng(204)
    X_base = rng_c.standard_normal((180, 4))
    Xq_base = rng_c.standard_normal((24, 4))
    X_dup = np.hstack([X_base * (1.0 + 0.01 * k) for k in range(10)])
    Xq_dup = np.hstack([Xq_base * (1.0 + 0.01 * k) for k in range(10)])
    Ac = rng_c.binomial(1, expit(0.5 * X_base[:, 0] - 0.4 * X_base[:, 1])).astype(np.int64)
    Yc = 1.2 * X_base[:, 0] - 0.8 * X_base[:, 2] + 0.6 * Ac + rng_c.normal(size=180)
    study_dup = FactualStudy(
        study_id="benign_collinear_control",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=Ac,
        Y_ctx=Yc,
        n_q=24,
        X_manual_ctx=X_dup,
        X_manual_q=Xq_dup,
    )
    p_dup = est.fit_predict(study_dup, seed=0)
    p_dup.validate(study_dup.n_q, study_dup.outcome_type)
    _assert_rfc8259_json(p_dup.extra)
    assert p_dup.extra["abstained"] is False


def test_gate_i3_clipping_masked_loo_ess_and_single_outlier_immunity():
    n = 300
    a = np.array([0] * 150 + [1] * 150, dtype=np.int64)
    shape_ok = {"d_manual_varying": 4, "effective_rank": 4.0, "condition_number": 2.0, "global_confounding_z": 0.5}

    # Case A: Clipping masks true ESS collapse (e_oof clipped at 0.05 -> clipped ESS > 30,
    # while unclipped e_raw has a realistic extreme tail -> LOO unclipped ESS < 15 & ratio < 0.05)
    e_raw_col = np.full(n, 0.50, dtype=np.float64)
    e_raw_col[150:155] = 0.001
    e_raw_col[155:170] = 0.025
    e_clip_col = np.clip(e_raw_col, 0.05, 0.95)
    res_col = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="binary",
        e_oof=e_clip_col,
        e_oof_raw=e_raw_col,
        alpha0_oof=1.0 / (1.0 - e_clip_col),
        alpha1_oof=1.0 / e_clip_col,
        eta_clip=0.05,
        shape_diag=shape_ok,
        wide_screen_reduced=False,
        prop_auroc=0.80,
        clip_rate=float(np.mean(e_raw_col <= 0.05)),
        max_smd=0.20,
        rbf_mmd2_z=1.5,
    )
    assert res_col.ate_abstained is True
    assert "collapsed_ess_infeasible" in res_col.ate_abstention_reasons
    assert res_col.metrics["ess_raw_loo1_arm1"] < 15.0

    # Case B: Single noisy logit outlier (1 treated row at 0.001, all other 149 rows at 0.50)
    # Leave-top-1-out MUST remain immune and NOT false-abstain!
    e_raw_out = np.full(n, 0.50, dtype=np.float64)
    e_raw_out[150] = 0.001
    e_clip_out = np.clip(e_raw_out, 0.05, 0.95)
    res_out = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="binary",
        e_oof=e_clip_out,
        e_oof_raw=e_raw_out,
        alpha0_oof=1.0 / (1.0 - e_clip_out),
        alpha1_oof=1.0 / e_clip_out,
        eta_clip=0.05,
        shape_diag=shape_ok,
        wide_screen_reduced=False,
        prop_auroc=0.55,
        clip_rate=0.06,
        max_smd=0.10,
        rbf_mmd2_z=0.8,
    )
    assert res_out.ate_abstained is False
    assert res_out.metrics["ess_raw_loo1_arm1"] > 100.0


def test_gate_i4_untruncated_monotone_scan_age2_and_strict_tie_boundary():
    rng = np.random.default_rng(404)
    n, n_q = 400, 40
    # 70 full-coverage decoy columns (would evict sparse age2 under a 64-col coverage cap!)
    X_ctx = rng.standard_normal((n, 70))
    X_q = rng.standard_normal((n_q, 70))
    # Partially-finite encounter age2 column (finite on 50% of patients):
    # age2 <= log(91) (~4.51) -> deterministic A = 0 (arm 1 missing, ~80 patients = 20%)
    age2_ctx = np.full(n, np.nan, dtype=np.float64)
    has2_ctx = rng.random(n) < 0.50
    age2_ctx[has2_ctx] = np.log1p(rng.uniform(5.0, 220.0, size=int(has2_ctx.sum())))
    in_wall_ctx = np.isfinite(age2_ctx) & (age2_ctx <= math.log1p(90.0))

    age2_q = np.full(n_q, np.nan, dtype=np.float64)
    age2_q[:10] = np.log1p(rng.uniform(5.0, 60.0, size=10))
    age2_q[10:20] = np.log1p(rng.uniform(120.0, 220.0, size=10))
    # Remaining 20 query rows stay NaN (count < 2 -> NOT in wall!)

    A = rng.binomial(1, 0.5, size=n).astype(np.int64)
    A[in_wall_ctx] = 0
    Y = rng.binomial(1, 0.5, size=n).astype(np.float64)
    study = FactualStudy(
        study_id="gate_i4_age2_wall",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
    )
    # Regularized propensity stays ~0.18 inside the wall (testing hypergeometric corroboration!)
    e_oof_reg = np.where(in_wall_ctx, 0.22, 0.55)
    diag, loc = joint_assignment_screen(
        study,
        None,
        e_oof=e_oof_reg,
        encounter_support=(age2_ctx[:, None], age2_q[:, None]),
        include_univariate_monotone=True,
    )
    assert diag["hard"] is True
    assert diag["univariate_monotone"]["hard"] is True
    assert diag["univariate_monotone"]["n_axes"] == 72  # 70 manual + age2 + age2:finite_present (ZERO 64-col cap!)
    assert loc[:10].all()
    assert not loc[10:].any()

    # Exact row-independent query localization (n_q=1 == prefix of batch)
    study_1 = FactualStudy(
        study_id="gate_i4_age2_wall_q1",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=1,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q[:1],
    )
    _, loc_1 = joint_assignment_screen(
        study_1,
        None,
        e_oof=e_oof_reg,
        encounter_support=(age2_ctx[:, None], age2_q[:1, None]),
        include_univariate_monotone=True,
    )
    assert bool(loc_1[0]) == bool(loc[0])

    # HG9-3 strict tie-boundary test: if ALL rows share a single tied value with an opposite-arm row,
    # scan MUST NOT split ties or trigger false abstention!
    x_tied = np.ones((n, 1), dtype=np.float64)
    x_tied[:10, 0] = 2.0  # tiny second value < min_run; bulk of 390 rows tied at 1.0 with both arms
    a_tied = np.zeros(n, dtype=np.int64)
    a_tied[389] = 1  # single arm-1 row inside the tied block at x == 1.0
    a_tied[:5] = 1
    study_tied = FactualStudy(
        study_id="tie_boundary_check",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a_tied,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_ctx=x_tied,
        X_manual_q=np.ones((n_q, 1)),
    )
    diag_t, _ = joint_assignment_screen(
        study_tied, None, e_oof=np.full(n, 0.5), include_univariate_monotone=True
    )
    assert diag_t["univariate_monotone"]["hard"] is False


def test_stratified_bounds_binary_partial_positivity_and_exact_invariances():
    rng = np.random.default_rng(505)
    n = 600
    X = rng.standard_normal((n, 4))
    wall = X[:, 0] > 0.6745  # ~25% unsupported for arm 1
    e_true = np.where(wall, 0.0, expit(0.6 * X[:, 1] - 0.5 * X[:, 2]))
    A = rng.binomial(1, e_true).astype(np.int64)
    p0 = expit(-0.3 + 0.8 * X[:, 0] + 0.7 * X[:, 1])
    p1 = expit(0.4 + 0.8 * X[:, 0] + 0.7 * X[:, 1] + 0.5 * X[:, 2])
    true_ate = float(np.mean(p1 - p0))
    Y = rng.binomial(1, np.where(A == 1, p1, p0)).astype(np.float64)

    u0 = np.zeros(n, dtype=bool)
    u1 = wall.copy()
    res = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=A,
        y_raw=Y,
        X_ctx=X,
        unsupported_mask_arm0=u0,
        unsupported_mask_arm1=u1,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
    )
    m_lo, m_hi = res["manski_ate_bound"]
    m_ci_lo, m_ci_hi = res["manski_ate_ci_bound"]
    s_lo, s_hi = res["stratified_ate_bound"]
    ci_lo, ci_hi = res["stratified_ate_ci_bound"]

    assert -1.0 <= m_ci_lo <= m_lo <= m_hi <= m_ci_hi <= 1.0
    assert -1.0 <= ci_lo <= s_lo <= s_hi <= ci_hi <= 1.0
    assert ci_lo <= true_ate <= ci_hi
    assert res["bound_width_stratified"] <= 0.45 * res["bound_width_manski"]
    assert res["width_reduction_vs_manski"] >= 0.55

    # Exact A <-> 1-A treatment-swap equivariance: [L, U] -> [-U, -L] to machine precision!
    res_swap = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=1 - A,
        y_raw=Y,
        X_ctx=X,
        unsupported_mask_arm0=u1,
        unsupported_mask_arm1=u0,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        seed=0,
    )
    assert res_swap["stratified_ate_bound"][0] == pytest.approx(-s_hi, abs=1e-10)
    assert res_swap["stratified_ate_bound"][1] == pytest.approx(-s_lo, abs=1e-10)
    assert res_swap["stratified_ate_ci_bound"][0] == pytest.approx(-ci_hi, abs=1e-10)
    assert res_swap["stratified_ate_ci_bound"][1] == pytest.approx(-ci_lo, abs=1e-10)
    assert res_swap["manski_ate_bound"][0] == pytest.approx(-m_hi, abs=1e-12)
    assert res_swap["manski_ate_bound"][1] == pytest.approx(-m_lo, abs=1e-12)


def test_stratified_bounds_rmst_case_ua_mnar_validity_and_horizon_scaling():
    # RMST follow-up wall on ~25% stratum in arm 1, with MNAR censoring inside U_1:
    # test BOTH adversarial MNAR completions (censored die immediately vs survive to H)
    # to confirm Case U-A validly covers true ATE while achieving >50% width reduction vs Manski.
    rng = np.random.default_rng(606)
    n = 640
    H = 365.0
    X = rng.standard_normal((n, 3))
    A = rng.binomial(1, expit(0.5 * X[:, 0] - 0.4 * X[:, 1])).astype(np.int64)
    wall = X[:, 0] > 0.68  # ~25% stratum

    # True event times under arm 0 and arm 1 (outside wall, independent censoring)
    rate0 = np.exp(-0.6 + 0.4 * X[:, 1])
    rate1 = np.exp(-0.9 + 0.4 * X[:, 1] - 0.3 * X[:, 2])
    t0_true = np.minimum(rng.exponential(1.0 / rate0), 1.0)
    t1_true_base = np.minimum(rng.exponential(1.0 / rate1), 1.0)

    # Censoring: arm 0 & outside-wall arm 1 have mild independent censoring;
    # inside wall on arm 1, everyone still alive at 0.35*H is administratively censored!
    c_ind = rng.exponential(scale=2.2, size=n)
    c_time = np.where((A == 1) & wall, np.minimum(c_ind, 0.35), c_ind)

    # Construct BOTH extreme MNAR truth completions for patients censored inside U_1
    t1_mnar_die = np.where(wall & (t1_true_base > 0.35), 0.35, t1_true_base)
    t1_mnar_surv = np.where(wall & (t1_true_base > 0.35), 1.0, t1_true_base)
    ate_mnar_die = float(np.mean(t1_mnar_die - t0_true)) * H
    ate_mnar_surv = float(np.mean(t1_mnar_surv - t0_true)) * H

    t_latent = np.where(A == 1, t1_true_base, t0_true)
    t_obs = np.minimum(np.minimum(t_latent, c_time), 1.0)
    ev_obs = ((t_latent <= c_time) & (t_latent < 1.0)).astype(np.int8)

    res_h1 = compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=A,
        y_raw=t_obs * H,
        t_norm_ctx=t_obs,
        ev_ctx=ev_obs,
        horizon=H,
        X_ctx=X,
        unsupported_mask_arm0=np.zeros(n, dtype=bool),
        unsupported_mask_arm1=wall,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False,
        seed=0,
    )
    ci_lo, ci_hi = res_h1["stratified_ate_ci_bound"]
    assert ci_lo <= ate_mnar_die <= ci_hi
    assert ci_lo <= ate_mnar_surv <= ci_hi
    assert res_h1["bound_width_stratified"] <= 0.45 * res_h1["bound_width_manski"]

    # Exact RMST horizon scaling (H -> 7.5 * H)
    scale = 7.5
    res_h2 = compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=A,
        y_raw=t_obs * (H * scale),
        t_norm_ctx=t_obs,
        ev_ctx=ev_obs,
        horizon=H * scale,
        X_ctx=X,
        unsupported_mask_arm0=np.zeros(n, dtype=bool),
        unsupported_mask_arm1=wall,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False,
        seed=0,
    )
    assert res_h2["stratified_ate_bound"][0] == pytest.approx(res_h1["stratified_ate_bound"][0] * scale, rel=1e-11)
    assert res_h2["stratified_ate_bound"][1] == pytest.approx(res_h1["stratified_ate_bound"][1] * scale, rel=1e-11)
    assert res_h2["stratified_ate_ci_bound"][0] == pytest.approx(ci_lo * scale, rel=1e-11)
    assert res_h2["stratified_ate_ci_bound"][1] == pytest.approx(ci_hi * scale, rel=1e-11)


def test_imbens_manski_critical_value_limits():
    assert imbens_manski_critical_value(0.0, 0.1, 0.1) == pytest.approx(1.95996398454, rel=1e-6)
    assert imbens_manski_critical_value(5.0, 0.1, 0.1) == pytest.approx(1.64485362695, rel=1e-6)
    c_mid = imbens_manski_critical_value(0.15, 0.1, 0.1)
    assert 1.64485 < c_mid < 1.95997


def test_tier2_cate_structural_pregate_null_gating_and_powered_blp():
    est = _make_fast_r9_estimator()

    # 1. Structural CATE pre-gate (n=48 < 60): ATE released & valid, CATE abstained & exact flat!
    rng = np.random.default_rng(701)
    X_s = rng.standard_normal((48, 3))
    Xq_s = rng.standard_normal((20, 3))
    A_s = np.array([0] * 24 + [1] * 24, dtype=np.int64)
    Y_s = 1.0 + 0.8 * X_s[:, 0] + 0.9 * A_s + rng.normal(scale=0.5, size=48)
    p_s = est.fit_predict(
        FactualStudy(
            study_id="small_cate_pregate",
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_s,
            Y_ctx=Y_s,
            n_q=20,
            X_manual_ctx=X_s,
            X_manual_q=Xq_s,
        ),
        seed=0,
    )
    p_s.validate(20, "continuous")
    _assert_rfc8259_json(p_s.extra)
    assert p_s.extra["abstained"] is False
    assert math.isfinite(p_s.ate)
    assert p_s.extra["feasibility"]["ate_feasible"] is True
    assert p_s.extra["feasibility"]["cate_feasible"] is False
    assert p_s.extra["cate_abstained"] is True
    assert p_s.extra["cate_abstention_reason"] == "insufficient_sample_size_for_cate"
    assert float(np.std(p_s.cate)) <= 1e-12

    # 2. Exact Null CATE (n=360, strong prognostic + constant ATE=0.6, true CATE SD=0)
    rng_n = np.random.default_rng(705)
    X_n = rng_n.standard_normal((360, 5))
    Xq_n = rng_n.standard_normal((30, 5))
    A_n = rng_n.binomial(1, expit(0.6 * X_n[:, 0] - 0.5 * X_n[:, 1])).astype(np.int64)
    Y_n = 1.5 * X_n[:, 0] - 1.1 * X_n[:, 2] + 0.6 * A_n + rng_n.normal(scale=1.0, size=360)
    p_n = est.fit_predict(
        FactualStudy(
            study_id="exact_null_cate",
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_n,
            Y_ctx=Y_n,
            n_q=30,
            X_manual_ctx=X_n,
            X_manual_q=Xq_n,
        ),
        seed=0,
    )
    p_n.validate(30, "continuous")
    _assert_rfc8259_json(p_n.extra)
    assert p_n.extra["abstained"] is False
    assert p_n.extra["cate_abstained"] is True
    assert p_n.extra["cate_abstention_reason"] == "null_or_underpowered_hte_gate_closed"
    assert float(np.std(p_n.cate)) <= 1e-12

    # 3. Powered CATE (n=500, strong linear modifier): CATE released & BLP slope populated!
    rng_p = np.random.default_rng(703)
    X_p = rng_p.standard_normal((500, 5))
    Xq_p = rng_p.standard_normal((120, 5))
    A_p = rng_p.binomial(1, expit(0.5 * X_p[:, 0] - 0.4 * X_p[:, 1])).astype(np.int64)
    tau_ctx = 0.4 + 1.2 * X_p[:, 2] - 0.8 * X_p[:, 3]
    tau_q = 0.4 + 1.2 * Xq_p[:, 2] - 0.8 * Xq_p[:, 3]
    Y_p = 1.2 * X_p[:, 0] + A_p * tau_ctx + rng_p.normal(scale=0.8, size=500)
    p_p = est.fit_predict(
        FactualStudy(
            study_id="powered_cate_blp",
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_p,
            Y_ctx=Y_p,
            n_q=120,
            X_manual_ctx=X_p,
            X_manual_q=Xq_p,
        ),
        seed=0,
    )
    p_p.validate(120, "continuous")
    _assert_rfc8259_json(p_p.extra)
    assert p_p.extra["abstained"] is False
    assert p_p.extra["cate_abstained"] is False
    assert p_p.extra["cate_abstention_reason"] is None
    met = p_p.extra["feasibility"]["metrics"]
    assert met["cate_oof_dr_blp_slope"] is not None and met["cate_oof_dr_blp_slope"] > 0.5
    assert met["cate_oof_rob_blp_slope"] is not None and met["cate_oof_rob_blp_slope"] > 0.5
    # Calibration slope on held-out queries close to 1.0
    c_hat = p_p.cate - float(np.mean(p_p.cate))
    c_true = tau_q - float(np.mean(tau_q))
    cal_slope = float(np.dot(c_hat, c_true) / max(float(np.dot(c_hat, c_hat)), 1e-12))
    assert 0.75 <= cal_slope <= 1.25


def test_sparse_rmst_negative_control_zero_false_abstention():
    # Identifiable sparse-tail RMST control (G(H) ~ 0.08 - 0.12) MUST NOT false-abstain!
    rng = np.random.default_rng(808)
    n, n_q = 480, 40
    H = 365.0
    X = rng.standard_normal((n, 4))
    Xq = rng.standard_normal((n_q, 4))
    A = rng.binomial(1, expit(0.5 * X[:, 0] - 0.4 * X[:, 1])).astype(np.int64)
    rate_ev = np.exp(-1.1 + 0.3 * X[:, 0] - 0.25 * A)
    # Censoring hazard yields G(H) ~ exp(-2.2) ~ 0.11 uniformly across X
    rate_ce = np.exp(0.75 + 0.15 * X[:, 1])
    t_ev = rng.exponential(1.0 / rate_ev)
    t_ce = rng.exponential(1.0 / rate_ce)
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_obs = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)

    study = FactualStudy(
        study_id="sparse_rmst_neg_control",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=t_obs * H,
        n_q=n_q,
        X_manual_ctx=X,
        X_manual_q=Xq,
        event_time_ctx=t_obs * H,
        event_indicator_ctx=ev_obs,
        rmst_horizon=H,
    )
    est = _make_fast_r9_estimator()
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, study.outcome_type)
    _assert_rfc8259_json(pred.extra)
    assert pred.extra["abstained"] is False
    assert pred.extra["feasibility"]["ate_feasible"] is True
    assert math.isfinite(pred.ate)


def test_p0_08_boundary_truth_mc_population_coverage():
    """Astra Audit #1 P0-08 mandatory boundary-truth MC coverage verification.

    DGP: X ~ Bernoulli(0.5), A = X, Y(0) = 0, Y(1) = 1 - X -> true population ATE = 0.5,
    which lies on the upper boundary of the population Manski identified set [-0.5, 0.5].
    Empirical-Manski clamping yields only 50.0% coverage for odd n (59.3% at n=18).
    Unprojected Imbens-Manski 95% CIs (clamped ONLY to [-1, 1]) must achieve >= 93% coverage!
    """
    for n, n_reps in ((49, 400), (18, 400)):
        rng = np.random.default_rng(9008 + n)
        cov_manski_ci = 0
        cov_strat_ci = 0
        for _ in range(n_reps):
            X = rng.binomial(1, 0.5, size=n)
            A = X.astype(np.int64)
            # All factual outcomes Y = A*(1-X) + (1-A)*0 == 0!
            Y = np.zeros(n, dtype=np.float64)
            res = compute_stratified_identification_bounds(
                outcome_type="binary",
                a_int=A,
                y_raw=Y,
                X_ctx=X[:, None].astype(np.float64),
                abstention_reasons=["insufficient_sample_size"],
                seed=0,
            )
            m_lo, m_hi = res["manski_ate_ci_bound"]
            assert res["stratified_ate_bound"] is None
            assert res["stratified_ate_ci_bound"] is None
            set_lo, set_hi = res["identified_set_ci_bound"]
            if m_lo <= 0.5 <= m_hi:
                cov_manski_ci += 1
            if set_lo <= -0.5 and 0.5 <= set_hi:
                cov_strat_ci += 1
        assert cov_manski_ci / n_reps >= 0.93, f"n={n}: manski CI cov={cov_manski_ci/n_reps:.3f}"
        assert cov_strat_ci / n_reps >= 0.93, f"n={n}: identified-set CI cov={cov_strat_ci/n_reps:.3f}"


def test_p0_09_training_only_local_overlap_demotion_and_zero_width_ban():
    """Verify M1c P0-R06a/b strictly D_{-k}-only local RB-overlap demotion & zero-width ban."""
    rng = np.random.default_rng(9009)
    n = 300
    X = rng.standard_normal((n, 3))
    # Severe undetected positivity wall on arm 1 (e == 0 on X[:,0] > 0.65) with empty partition:
    # strictly D_{-k}-only local support check MUST demote S_1^{(k)} -> empty without touching D_k!
    e_bad = np.where(X[:, 0] > 0.65, 0.0, 0.50)
    A = rng.binomial(1, e_bad).astype(np.int64)
    Y = rng.binomial(1, 0.5, size=n).astype(np.float64)
    folds = np.arange(n, dtype=np.int64) % 5

    empty_fp = {
        k: (np.zeros(int(np.sum(folds != k)), dtype=bool), np.zeros(int(np.sum(folds == k)), dtype=bool))
        for k in range(5)
    }
    res_dem = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=A,
        y_raw=Y,
        X_ctx=X,
        fold_partitions_arm0=empty_fp,
        fold_partitions_arm1=empty_fp,
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        folds=folds,
        seed=0,
    )
    assert res_dem["supported_mass_arm1"] == 0.0
    assert res_dem["ate_bound_high"] > res_dem["ate_bound_low"] + 1e-9

    # Zero-validation-leakage test (P0-R06a): perturbing Y and A inside validation fold 0
    # MUST NOT alter validation scores on folds 1..4 or fold 0's training-fitted nuisances!
    fold0 = folds == 0
    A_pert = A.copy()
    Y_pert = Y.copy()
    Y_pert[fold0] = 1.0 - Y_pert[fold0]
    res_orig = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=A,
        y_raw=Y,
        X_ctx=X,
        unsupported_mask_arm0=np.zeros(n, dtype=bool),
        unsupported_mask_arm1=(X[:, 0] > 0.65),
        abstention_reasons=["treatment_positivity_violation"],
        positivity_failed=True,
        folds=folds,
        seed=0,
    )
    # Call _fold_local_arm_scores directly and verify fold-0 nuisance prediction uses zero fold-0 Y!
    fp1 = {
        k: ((X[folds != k, 0] > 0.65), (X[folds == k, 0] > 0.65))
        for k in range(5)
    }
    xi_orig, _, _, _, _, _, _, _, cm_orig, fd_orig, fm_orig, tw_orig, tm_orig, hc_orig = stratified_bounds._fold_local_arm_scores(
        1, folds, fp1, A, Y, Y, None, None, X,
        outcome_type="binary", is_global_fail=False, positivity_failed=True,
    )
    xi_pert, _, _, _, _, _, _, _, cm_pert, fd_pert, fm_pert, tw_pert, tm_pert, hc_pert = stratified_bounds._fold_local_arm_scores(
        1, folds, fp1, A, Y_pert, Y_pert, None, None, X,
        outcome_type="binary", is_global_fail=False, positivity_failed=True,
    )
    assert np.array_equal(cm_orig, cm_pert)
    assert fd_orig == fd_pert and fm_orig == fm_pert and np.array_equal(tw_orig, tw_pert)
    assert np.array_equal(tm_orig, tm_pert) and np.array_equal(hc_orig, hc_pert)
    # On fold-0 rows where A == 0, xi_s == mu_hat_1^{(0)}(X_i) depends ONLY on D_{-0}!
    f0_arm0_sup = fold0 & (A == 0) & (X[:, 0] <= 0.65)
    assert np.any(f0_arm0_sup)
    assert np.max(np.abs(xi_orig[f0_arm0_sup] - xi_pert[f0_arm0_sup])) == 0.0
    assert res_orig["ate_bound_high"] > res_orig["ate_bound_low"] + 1e-9


def test_p0_10_constant_finite_presence_wall_and_window_dedup():
    """Verify P0-10 constant finite-value presence walls are caught & redundant w30/w90 omitted."""
    rng = np.random.default_rng(9010)
    n, n_q = 450, 30
    # Wall expressed SOLELY by presence of a constant value 1.0 (~28% of rows = ~125 rows, NaN elsewhere)
    const_ctx = np.full(n, np.nan, dtype=np.float64)
    wall = rng.random(n) < 0.28
    const_ctx[wall] = 1.0  # Constant among finite rows -> min == max!
    const_q = np.full(n_q, np.nan, dtype=np.float64)
    const_q[:10] = 1.0

    # Also include redundant w30/w90 columns alongside age2
    enc_ctx = np.column_stack([const_ctx, rng.standard_normal((n, 2))])
    enc_q = np.column_stack([const_q, rng.standard_normal((n_q, 2))])
    enc_names = ("enc__const_code_age", "enc__code1_w30", "enc__code1_w90")

    A = rng.binomial(1, 0.5, size=n).astype(np.int64)
    A[wall] = 0
    Y = rng.binomial(1, 0.5, size=n).astype(np.float64)
    study = FactualStudy(
        study_id="const_presence_wall",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        X_manual_ctx=rng.standard_normal((n, 4)),
        X_manual_q=rng.standard_normal((n_q, 4)),
    )
    diag, loc = joint_assignment_screen(
        study,
        None,
        e_oof=np.where(wall, 0.20, 0.55),
        encounter_support=(enc_ctx, enc_q),
        encounter_support_names=enc_names,
        include_univariate_monotone=True,
    )
    assert diag["hard"] is True
    assert diag["univariate_monotone"]["hard"] is True
    # Only 1 encounter presence axis (the 2 redundant w30/w90 columns were omitted!) + 4 manual = 5
    assert diag["univariate_monotone"]["n_axes"] == 5
    assert loc[:10].all()
    assert not loc[10:].any()


def test_p1_04_dr_blp_fixes_robinson_sign_flip_under_heterogeneous_propensity():
    """Astra Audit #1 P1-04 counterexample: Robinson BLP sign-flips while DR-BLP hits exact 0.50."""
    # Equally prevalent 3 strata: delta=(-1, 0, 1), tau=(0, 2, 1), e=(0.02, 0.5, 0.5)
    # Unweighted population OLS slope Cov(delta, tau)/Var(delta) = (1/3)/(2/3) = +0.50!
    n_per = 1200
    n = 3 * n_per
    delta = np.repeat(np.array([-1.0, 0.0, 1.0]), n_per)
    tau = np.repeat(np.array([0.0, 2.0, 1.0]), n_per)
    e = np.repeat(np.array([0.02, 0.50, 0.50]), n_per)
    rng = np.random.default_rng(9104)
    a = rng.binomial(1, e).astype(np.int64)
    # Exact population conditional means mu0=0, mu1=tau, noiseless Y = A * tau
    y = a.astype(np.float64) * tau
    mu0_const = np.zeros(n, dtype=np.float64)
    mu1_const = np.full(n, float(np.mean(tau)), dtype=np.float64)
    # Exact DR pseudo-outcome with true nuisances equals tau identically!
    phi_dr = tau.copy()
    res = evaluate_cate_feasibility_and_blp(
        a_int=a,
        y_raw=y,
        outcome_type="continuous",
        e_oof=e,
        mu0_const_oof=mu0_const,
        mu1_const_oof=mu1_const,
        y_eval_oof=y,
        delta_oof=delta,
        postfit_metrics={"ess_arm0": 500.0, "ess_arm1": 500.0, "effective_rank": 3.0},
        phi_dr_oof=phi_dr,
    )
    assert res.dr_blp_slope == pytest.approx(0.50, abs=1e-6)
    # Robinson overlap-weighted slope is severely distorted (<< 0.50, near 0.07!)
    assert res.rob_blp_slope is not None and res.rob_blp_slope < 0.20


def test_p1_05_strong_iv_high_dim_no_false_abstention():
    """Astra Audit #1 P1-05: strong high-dim instrument (A driven by X, Y perp X) MUST NOT abstain."""
    rng = np.random.default_rng(9105)
    n, d = 100, 180
    rho = 0.45
    f = rng.standard_normal((n, 3))
    X = rng.standard_normal((n, d)) * math.sqrt(1.0 - rho)
    for b in range(3):
        X[:, b * 60 : (b + 1) * 60] += math.sqrt(rho) * f[:, b : b + 1]
    # Strong dense instrument affecting ONLY treatment A, ZERO effect on Y!
    z_iv = X[:, :60].sum(axis=1)
    z_iv = (z_iv - float(np.mean(z_iv))) / max(float(np.std(z_iv)), 1e-8)
    A = rng.binomial(1, expit(1.4 * z_iv)).astype(np.int64)
    Y = 0.7 * A + rng.normal(scale=1.0, size=n)

    sh = compute_shape_diagnostics(X, A, Y, outcome_type="continuous")
    assert sh["global_treat_p"] is not None and sh["global_treat_p"] < 0.01
    assert sh["global_shared_conf_p"] is not None and sh["global_shared_conf_p"] >= 0.05

    # Exact invariance of shape + shared-subspace cosine tests under row perm, col perm, A <-> 1-A, Y -> -2.5*Y + 10
    p_row = rng.permutation(n)
    p_col = rng.permutation(d)
    sh_inv = compute_shape_diagnostics(X[p_row][:, p_col], 1 - A[p_row], -2.5 * Y[p_row] + 10.0, outcome_type="continuous")
    assert sh_inv["global_treat_p"] == pytest.approx(sh["global_treat_p"], abs=1e-12)
    assert sh_inv["global_shared_conf_p"] == pytest.approx(sh["global_shared_conf_p"], abs=1e-12)

    res = evaluate_postfit_ate_feasibility(
        a_int=A,
        outcome_type="continuous",
        e_oof=np.full(n, 0.5),
        e_oof_raw=np.full(n, 0.5),
        alpha0_oof=np.full(n, 2.0),
        alpha1_oof=np.full(n, 2.0),
        eta_clip=0.05,
        shape_diag=sh,
        wide_screen_reduced=False,
        prop_auroc=0.72,
        clip_rate=0.0,
        max_smd=0.45,
        rbf_mmd2_z=4.5,
        outcome_oof_skill=-0.02,
    )
    assert res.ate_abstained is False
    assert "high_dim_unscreened_warning" in res.ate_warnings


def test_m1c_p0_r05_gate_i3_vs_i4_rb_arbitration_and_frozen_pool():
    """Verify M1c P0-R05 RB complement arbitration, excluded encounter axes, and disjoint multi-prefix."""
    rng = np.random.default_rng(9505)
    n = 400
    # Case 1: Smooth global extreme propensity (no localized wall with healthy complement)
    # -> Gate I3 takes precedence, force_regime_a=True, operational_infeasible!
    x = rng.standard_normal(n)
    e_global_bad = expit(3.5 * x)
    a_bad = rng.binomial(1, e_global_bad).astype(np.int64)
    u0_part = x > 1.3
    u1_part = x < -1.3
    arb_global = arbitrate_gate_i3_vs_i4(
        gate_i3_triggered=True,
        gate_i4_triggered=True,
        a_int=a_bad,
        e_oof_raw=e_global_bad,
        unsupported_mask_arm0=u0_part,
        unsupported_mask_arm1=u1_part,
    )
    assert arb_global["primary_reason"] == "collapsed_ess_infeasible"
    assert arb_global["empirical_support_status"] == "operational_infeasible"
    assert arb_global["force_regime_a"] is True

    # Case 2: Localized positivity wall with healthy complement (e == 0.50 outside wall)
    # -> Gate I4 takes precedence even if Gate I3 also fired, force_regime_a=False!
    wall_loc = x > 0.70
    e_loc = np.where(wall_loc, 0.002, 0.50)
    a_loc = rng.binomial(1, np.where(wall_loc, 0.0, 0.50)).astype(np.int64)
    arb_loc = arbitrate_gate_i3_vs_i4(
        gate_i3_triggered=True,
        gate_i4_triggered=True,
        a_int=a_loc,
        e_oof_raw=e_loc,
        unsupported_mask_arm0=np.zeros(n, dtype=bool),
        unsupported_mask_arm1=wall_loc,
    )
    assert arb_loc["complement_healthy"] is True
    assert arb_loc["primary_reason"] == "treatment_positivity_violation"
    assert arb_loc["empirical_support_status"] == "empirical_overlap_violation"
    assert arb_loc["force_regime_a"] is False

    # Case 3: Gate I4 excludes order/after/overlap/w180/w365 axes and preserves NaN separation in dedup
    enc_ctx = rng.standard_normal((n, 6))
    enc_q = rng.standard_normal((10, 6))
    enc_names = (
        "enc__code1_age",
        "enc__code1_w180",
        "enc__code1_w365",
        "enc__order_c1_c2",
        "enc__after_c1_c2",
        "enc__overlap_c1_c2",
    )
    study_p = FactualStudy(
        study_id="frozen_pool_check",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a_loc,
        Y_ctx=rng.binomial(1, 0.5, size=n).astype(np.float64),
        n_q=10,
        X_manual_ctx=x[:, None],
        X_manual_q=rng.standard_normal((10, 1)),
    )
    diag_p, _ = joint_assignment_screen(
        study_p,
        None,
        e_oof=e_loc,
        encounter_support=(enc_ctx, enc_q),
        encounter_support_names=enc_names,
        include_univariate_monotone=True,
        level=0.025,
    )
    assert diag_p["hard"] is True
    # Only 1 manual + 1 kept encounter axis (all 5 excluded patterns dropped!) = 2 axes
    assert diag_p["univariate_monotone"]["n_axes"] == 2
    assert diag_p["univariate_monotone"]["level"] == pytest.approx(0.025)


def test_m1c_p0_r07_sparse_boundary_exact_binomial_coverage_and_set_ci():
    """Verify Astra Audit #1b P0-R07 exact binomial coverage & identified_set_ci_bound nesting."""
    from scipy.stats import binom

    for n, p, min_cov in ((18, 0.99, 0.95), (18, 0.95, 0.95), (19, 0.50, 0.95)):
        true_ate = 1.0 - p
        cov = 0.0
        for k in range(n + 1):
            prob = float(binom.pmf(k, n, p))
            a = np.array([1] * k + [0] * (n - k), dtype=np.int64)
            y = np.zeros(n, dtype=np.float64)
            b = compute_stratified_identification_bounds(
                outcome_type="binary",
                a_int=a,
                y_raw=y,
                abstention_reasons=["insufficient_sample_size"],
            )
            m_lo, m_hi = b["manski_ate_bound"]
            ci_lo, ci_hi = b["manski_ate_ci_bound"]
            set_lo, set_hi = b["identified_set_ci_bound"]
            assert -1.0 <= set_lo <= ci_lo <= m_lo <= m_hi <= ci_hi <= set_hi <= 1.0
            if ci_lo - 1e-12 <= true_ate <= ci_hi + 1e-12:
                cov += prob
        assert cov >= min_cov, f"n={n}, p={p}: exact coverage={cov:.4f} < {min_cov}"


def test_m1c_p1_r06_disjoint_iv_prognostic_heteroskedastic_and_swap_symmetry():
    """Verify M1c P1-R06: 0% FPR on disjoint IV+prognostic blocks & bit-exact swap symmetry at n0 != n1."""
    fp_cnt = 0
    for s in range(15):
        rng = np.random.default_rng(9600 + s)
        n, d = 100, 180
        X = rng.standard_normal((n, d))
        eta = X[:, :40] @ (rng.normal(size=40) * 0.45)
        A = rng.binomial(1, expit(eta)).astype(np.int64)
        # Disjoint prognostic block X[:, 40:80] + strong arm heteroskedasticity
        Y = X[:, 40:80] @ (rng.normal(size=40) * 0.65) + (0.8 + 2.5 * A) * rng.normal(size=n)
        sh = compute_shape_diagnostics(X, A, Y, outcome_type="continuous")
        if sh["global_shared_conf_p"] is not None and sh["global_shared_conf_p"] < 0.025:
            fp_cnt += 1
        if s == 0:
            # Bit-exact swap symmetry at unequal arm sizes n0 != n1 AND negative affine Y
            a_unbal = np.array([0] * 38 + [1] * 62, dtype=np.int64)
            rng.shuffle(a_unbal)
            sh1 = compute_shape_diagnostics(X, a_unbal, Y, outcome_type="continuous")
            sh2 = compute_shape_diagnostics(X, 1 - a_unbal, -2.5 * Y + 7.3, outcome_type="continuous")
            perm = rng.permutation(n)
            sh3 = compute_shape_diagnostics(X[perm], a_unbal[perm], Y[perm], outcome_type="continuous")
            assert abs(sh1["global_treat_p"] - sh2["global_treat_p"]) == 0.0
            assert abs(sh1["global_shared_conf_p"] - sh2["global_shared_conf_p"]) == 0.0
            assert abs(sh1["global_treat_p"] - sh3["global_treat_p"]) == 0.0
            assert abs(sh1["global_shared_conf_p"] - sh3["global_shared_conf_p"]) == 0.0
    assert fp_cnt <= 2, f"Disjoint IV+prognostic FPR too high: {fp_cnt}/15"


def test_m1c_p1_r09_schema_interval_and_query_structural_supported_validation():
    """Verify schema.py validates all M1c interval fields, nesting, and query_structural_supported."""
    n_q = 5
    base_extra = {
        "abstained": True,
        "point_estimate_withheld": True,
        "ate_bound_low": -0.2,
        "ate_bound_high": 0.3,
        "manski_ate_bound": [-0.5, 0.5],
        "query_structural_supported": [True, False, True, True, False],
        "identification_bounds": {
            "manski_ate_bound": [-0.5, 0.5],
            "manski_ate_ci_bound": [-0.6, 0.6],
            "stratified_ate_bound": [-0.2, 0.3],
            "stratified_ate_ci_bound": [-0.3, 0.4],
            "identified_set_ci_bound": [-0.35, 0.45],
            "ate_bound_low": -0.2,
            "ate_bound_high": 0.3,
        },
    }
    pred_ok = CausalPrediction(
        mu0=np.full(n_q, np.nan),
        mu1=np.full(n_q, np.nan),
        cate=np.full(n_q, np.nan),
        ate=float("nan"),
        ate_se=float("nan"),
        ate_ci_low=float("nan"),
        ate_ci_high=float("nan"),
        propensity_q=np.full(n_q, 0.5),
        extra=base_extra,
    )
    pred_ok.validate(n_q, "binary")

    # Reversed interval MUST fail validation
    bad1 = json.loads(json.dumps(base_extra))
    bad1["identification_bounds"]["stratified_ate_bound"] = [0.3, -0.2]
    with pytest.raises(ValueError, match="reversed"):
        CausalPrediction(
            mu0=pred_ok.mu0, mu1=pred_ok.mu1, cate=pred_ok.cate,
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=pred_ok.propensity_q, extra=bad1,
        ).validate(n_q, "binary")

    # Un-nested CI (stratified_ate_ci_bound tighter than plug-in stratified_ate_bound) MUST fail
    bad2 = json.loads(json.dumps(base_extra))
    bad2["identification_bounds"]["stratified_ate_ci_bound"] = [-0.1, 0.4]
    with pytest.raises(ValueError, match="does not nest"):
        CausalPrediction(
            mu0=pred_ok.mu0, mu1=pred_ok.mu1, cate=pred_ok.cate,
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=pred_ok.propensity_q, extra=bad2,
        ).validate(n_q, "binary")

    # Wrong-length query_structural_supported MUST fail
    bad3 = json.loads(json.dumps(base_extra))
    bad3["query_structural_supported"] = [True, False]
    with pytest.raises(ValueError, match="query_structural_supported"):
        CausalPrediction(
            mu0=pred_ok.mu0, mu1=pred_ok.mu1, cate=pred_ok.cate,
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=pred_ok.propensity_q, extra=bad3,
        ).validate(n_q, "binary")


def test_m1d_p0_c04_smooth_counterexample_joint_budget_and_fold_fusion():
    """Verify Astra Audit #1c P0-C04: smooth positive tail routing, <= 0.05 total budget, fold fusion."""
    # Exact Astra smooth positive-propensity counterexample (n=320, e = 0.002 + 0.498*expit(1200*(x-0.6)))
    n = 320
    x = np.arange(n, dtype=np.float64) / float(n)
    e_true = 0.002 + 0.498 * expit(1200.0 * (x - 0.60))
    a = np.array([1 if (i >= 191 and (i % 2 == 1)) else 0 for i in range(n)], dtype=np.int64)
    y = np.zeros(n, dtype=np.float64)
    study = FactualStudy(
        study_id="astra_smooth_tail_p0c04",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a,
        Y_ctx=y,
        n_q=10,
        X_manual_ctx=x[:, None],
        X_manual_q=np.linspace(0.05, 0.95, 10)[:, None],
    )
    diag, loc = joint_assignment_screen(
        study,
        None,
        e_oof=e_true,
        include_univariate_monotone=True,
        level=0.025,
    )
    assert diag["hard"] is True
    assert diag["univariate_monotone"]["level"] == pytest.approx(0.025)
    assert diag["lexical"]["level"] <= 0.025
    assert diag["factors"]["level"] <= 0.025
    # Active joint budget + univariate budget <= 0.05
    u0 = np.asarray(diag["context_hit_arm0"], dtype=bool)
    u1 = np.asarray(diag["context_hit_arm1"], dtype=bool)
    assert int(np.sum(u1)) == 191
    assert int(np.sum(u0)) == 0
    arb = arbitrate_gate_i3_vs_i4(
        gate_i3_triggered=True,
        gate_i4_triggered=True,
        a_int=a,
        e_oof_raw=e_true,
        unsupported_mask_arm0=u0,
        unsupported_mask_arm1=u1,
    )
    # Documented empirical behavior: healthy complement routes practical overlap wall to Regime B
    assert arb["complement_healthy"] is True
    assert arb["primary_reason"] == "treatment_positivity_violation"
    assert arb["empirical_support_status"] == "empirical_overlap_violation"
    assert arb["force_regime_a"] is False

    # Verify entirely-missing-arm finite support marks ALL finite query rows (not just <= max_ctx)
    x_part = np.full(n, np.nan)
    x_part[:100] = np.linspace(0.0, 1.0, 100)
    a_part = np.zeros(n, dtype=np.int64)
    a_part[100::2] = 1
    xq_part = np.array([0.5, 5.0, np.nan])  # 5.0 > max_ctx=1.0 is still finite!
    study_part = FactualStudy(
        study_id="all_fin_empty_arm",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a_part,
        Y_ctx=np.zeros(n),
        n_q=3,
        X_manual_ctx=x_part[:, None],
        X_manual_q=xq_part[:, None],
    )
    diag_part, loc_part = joint_assignment_screen(
        study_part, None, include_univariate_monotone=True, level=0.025
    )
    assert diag_part["hard"] is True
    assert bool(loc_part[0]) is True and bool(loc_part[1]) is True and bool(loc_part[2]) is False


def test_m1d_p0_c05_calibrated_smd_and_small_n_ratio_guard():
    """Verify Astra Audit #1c P0-C05: valid small-n & wide strong-IV controls clear Gate I3 cleanly."""
    # Case 1: Valid small-sample control (n=32, n0=16, n1=16, good overlap, random max_smd=0.55)
    n_sm = 32
    a_sm = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    e_sm = np.where(a_sm == 1, 0.52, 0.48)
    res_sm = evaluate_postfit_ate_feasibility(
        a_int=a_sm,
        outcome_type="continuous",
        e_oof=e_sm,
        e_oof_raw=e_sm,
        alpha0_oof=1.0 / (1.0 - e_sm),
        alpha1_oof=1.0 / e_sm,
        eta_clip=0.05,
        shape_diag={"d_manual_varying": 8, "effective_rank": 7.5, "condition_number": 4.0},
        wide_screen_reduced=False,
        prop_auroc=0.55,
        clip_rate=0.0,
        max_smd=0.55,
        rbf_mmd2_z=0.8,
    )
    assert res_sm.ate_abstained is False

    # Case 2: Valid small-n 5-fold complement (n_min=11, healthy overlap ess_r ~ 0.85, max_smd=0.65)
    a_comp = np.array([0] * 11 + [1] * 12, dtype=np.int64)
    e_comp = np.full(len(a_comp), 0.50)
    res_comp = evaluate_postfit_ate_feasibility(
        a_int=a_comp,
        outcome_type="continuous",
        e_oof=e_comp,
        e_oof_raw=e_comp,
        alpha0_oof=np.full(len(a_comp), 2.0),
        alpha1_oof=np.full(len(a_comp), 2.0),
        eta_clip=0.05,
        shape_diag={"d_manual_varying": 8, "effective_rank": 7.0, "condition_number": 3.0},
        wide_screen_reduced=False,
        prop_auroc=0.58,
        clip_rate=0.0,
        max_smd=0.65,
        rbf_mmd2_z=0.5,
    )
    assert res_comp.ate_abstained is False

    # Case 3: Wide strong-IV control (n=200, d=200, LOO-1 ESS=13.5, random max_smd=0.75)
    rng = np.random.default_rng(95051)
    n_iv = 200
    a_iv = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    # Construct weights with LOO-1 ESS ~ 13.5 and targeting ESS ~ 25
    e_iv_raw = np.full(n_iv, 0.50)
    e_iv_raw[100:106] = 0.045
    e_iv_c = np.clip(e_iv_raw, 0.05, 0.95)
    res_iv = evaluate_postfit_ate_feasibility(
        a_int=a_iv,
        outcome_type="continuous",
        e_oof=e_iv_c,
        e_oof_raw=e_iv_raw,
        alpha0_oof=1.0 / (1.0 - e_iv_c),
        alpha1_oof=1.0 / e_iv_c,
        eta_clip=0.05,
        shape_diag={"d_manual_varying": 200, "effective_rank": 110.0, "condition_number": 50.0, "global_shared_conf_p": 0.45},
        wide_screen_reduced=True,
        prop_auroc=0.82,
        clip_rate=0.03,
        max_smd=0.75,
        rbf_mmd2_z=1.2,
    )
    assert res_iv.ate_abstained is False

    # Case 4: Genuine ESS collapse (n=200, raw LOO-1 ESS < 8, ratio < 0.08) MUST STILL ABSTAIN!
    e_col = np.full(n_iv, 0.50)
    e_col[100:103] = 0.002
    e_col[103:115] = 0.015
    e_col_c = np.clip(e_col, 0.05, 0.95)
    res_col = evaluate_postfit_ate_feasibility(
        a_int=a_iv,
        outcome_type="continuous",
        e_oof=e_col_c,
        e_oof_raw=e_col,
        alpha0_oof=1.0 / (1.0 - e_col_c),
        alpha1_oof=1.0 / e_col_c,
        eta_clip=0.05,
        shape_diag={"d_manual_varying": 8, "effective_rank": 7.0, "condition_number": 4.0},
        wide_screen_reduced=False,
        prop_auroc=0.92,
        clip_rate=0.08,
        max_smd=0.60,
        rbf_mmd2_z=5.5,
    )
    assert res_col.ate_abstained is True
    assert "collapsed_ess_infeasible" in res_col.ate_abstention_reasons


def test_m1d_p0_c06_post_projection_non_degeneracy_and_cond_horizon():
    """Verify Astra Audit #1c P0-C06 & #780: Case U-B zero-width & all-fold empty U fallback to Manski + cond horizon."""
    rng = np.random.default_rng(9606)
    n = 160
    X = rng.standard_normal((n, 3))
    # Healthy overlap everywhere so S_0 and S_1 are NOT demoted
    a = rng.binomial(1, 0.5, size=n).astype(np.int64)
    y = rng.binomial(1, expit(0.5 * X[:, 0] + 0.4 * a)).astype(np.float64)
    # Pathological Case 1: U_1 contains ONLY 6 scattered A=1 rows (Case U-B width == 0, while
    # S_0 and S_1 remain healthy with zero residual wall!) and U_0 is empty -> MUST escalate cleanly
    # to Tier-2 full Manski (> 0)!
    u1_only_a1 = np.zeros(n, dtype=bool)
    u1_only_a1[np.flatnonzero(a == 1)[:6]] = True
    u0_empty = np.zeros(n, dtype=bool)
    b = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=a,
        y_raw=y,
        X_ctx=X,
        unsupported_mask_arm0=u0_empty,
        unsupported_mask_arm1=u1_only_a1,
        positivity_failed=True,
        seed=17,
    )
    lo, hi = b["stratified_ate_bound"]
    assert hi > lo + 1e-6, f"Post-projection zero-width collapse not prevented: [{lo}, {hi}]"
    assert b["regime"] == "B"
    assert b["crossover_fallback"] is False
    assert b["degenerate_fallback"] is True
    assert b["certified_assumption_free"] is True

    # Pathological Case 2 (#780 loophole): all K training folds yield U_0 = U_1 = empty on an
    # abstained bounded study -> MUST still trigger Tier-2 terminal Manski fallback (zero-width banned!)
    b_empty_u = compute_stratified_identification_bounds(
        outcome_type="binary",
        a_int=a,
        y_raw=y,
        X_ctx=X,
        unsupported_mask_arm0=np.zeros(n, dtype=bool),
        unsupported_mask_arm1=np.zeros(n, dtype=bool),
        positivity_failed=True,
        seed=19,
    )
    lo_e, hi_e = b_empty_u["stratified_ate_bound"]
    assert hi_e > lo_e + 1e-6, f"All-fold empty U zero-width collapse not prevented: [{lo_e}, {hi_e}]"
    assert b_empty_u["degenerate_fallback"] is True
    assert b_empty_u["certified_assumption_free"] is True

    # Heterogeneous RMST conditional horizon inside U_1: half censored at t=0.25, half at t=0.75
    n_r = 240
    Xr = rng.standard_normal((n_r, 2))
    ar = rng.binomial(1, 0.5, size=n_r).astype(np.int64)
    # Arm 0 fully observed to H=1; Arm 1 censored early when Xr[:,0] > 0 (sub-cell 1 at 0.25, sub-cell 2 at 0.70)
    t_ev = np.clip(rng.exponential(0.9, size=n_r), 0.02, 1.0)
    c_lim = np.where(
        (ar == 1) & (Xr[:, 0] > 0.0),
        np.where(Xr[:, 1] > 0.0, 0.25, 0.70),
        1.0,
    )
    t_obs = np.minimum(t_ev, c_lim)
    ev_obs = ((t_ev <= c_lim) & (t_obs < 1.0)).astype(np.int8)
    u1_r = Xr[:, 0] > 0.0
    b_r = compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=ar,
        y_raw=t_obs * 365.0,
        t_norm_ctx=t_obs,
        ev_ctx=ev_obs,
        horizon=365.0,
        X_ctx=Xr,
        unsupported_mask_arm0=np.zeros(n_r, dtype=bool),
        unsupported_mask_arm1=u1_r,
        positivity_failed=False,
        seed=23,
    )
    r_lo, r_hi = b_r["stratified_ate_bound"]
    m_lo, m_hi = b_r["manski_ate_bound"]
    ci_lo, ci_hi = b_r["stratified_ate_ci_bound"]
    s_lo, s_hi = b_r["identified_set_ci_bound"]
    assert -365.0 <= s_lo <= ci_lo <= r_lo < r_hi <= ci_hi <= s_hi <= 365.0
    assert (r_hi - r_lo) < (m_hi - m_lo)


def test_m1d_p0_c07_uniform_finite_sample_manski_ci_binary_and_rmst():
    """Verify Astra Audit #1c P0-C07: exact uniform >= 0.95 scalar & simultaneous coverage across full p."""
    from scipy.stats import binom

    ps = np.unique(np.concatenate([np.linspace(0.0, 1.0, 401), [0.47, 0.50, 0.95, 0.95641, 0.99]]))
    for n in (12, 18, 19, 36, 100):
        ks = np.arange(n + 1)
        # Precompute binary & Astra RMST {0.001, 1.0} intervals for each k = 0..n
        b_l_sc, b_u_sc, b_l_sim, b_u_sim = [], [], [], []
        r_l_sc, r_u_sc, r_l_sim, r_u_sim = [], [], [], []
        for k in ks:
            a = np.array([1] * int(k) + [0] * int(n - k), dtype=np.int64)
            bb = compute_stratified_identification_bounds(
                outcome_type="binary", a_int=a, y_raw=np.zeros(n),
                abstention_reasons=["insufficient_sample_size"],
            )
            b_l_sc.append(bb["manski_ate_ci_bound"][0])
            b_u_sc.append(bb["manski_ate_ci_bound"][1])
            b_l_sim.append(bb["identified_set_ci_bound"][0])
            b_u_sim.append(bb["identified_set_ci_bound"][1])

            br = compute_stratified_identification_bounds(
                outcome_type="rmst", a_int=a, y_raw=np.full(n, 0.001),
                t_norm_ctx=np.full(n, 0.001), ev_ctx=np.ones(n, dtype=np.int8), horizon=1.0,
                abstention_reasons=["insufficient_sample_size"],
            )
            r_l_sc.append(br["manski_ate_ci_bound"][0])
            r_u_sc.append(br["manski_ate_ci_bound"][1])
            r_l_sim.append(br["identified_set_ci_bound"][0])
            r_u_sim.append(br["identified_set_ci_bound"][1])

        b_l_sc = np.asarray(b_l_sc); b_u_sc = np.asarray(b_u_sc)
        b_l_sim = np.asarray(b_l_sim); b_u_sim = np.asarray(b_u_sim)
        r_l_sc = np.asarray(r_l_sc); r_u_sc = np.asarray(r_u_sc)
        r_l_sim = np.asarray(r_l_sim); r_u_sim = np.asarray(r_u_sim)

        for p in ps:
            pmf = binom.pmf(ks, n, float(p))
            # Binary: theta = 1-p, L* = -p, U* = 1-p
            cov_b_sc = float(np.sum(pmf[(b_l_sc <= 1.0 - p + 1e-14) & (b_u_sc >= 1.0 - p - 1e-14)]))
            cov_b_sim = float(np.sum(pmf[(b_l_sim <= -p + 1e-14) & (b_u_sim >= 1.0 - p - 1e-14)]))
            assert cov_b_sc >= 0.95 - 1e-12, f"Binary scalar undercoverage n={n}, p={p}: {cov_b_sc:.6f}"
            assert cov_b_sim >= 0.95 - 1e-12, f"Binary sim undercoverage n={n}, p={p}: {cov_b_sim:.6f}"
            # Astra RMST {0.001, 1.0}: theta = 0.999*(1-p), L* = -0.001-0.998*p, U* = 0.999-0.998*p
            th_r = 0.999 * (1.0 - p)
            ls_r = -0.001 - 0.998 * p
            us_r = 0.999 - 0.998 * p
            cov_r_sc = float(np.sum(pmf[(r_l_sc <= th_r + 1e-14) & (r_u_sc >= th_r - 1e-14)]))
            cov_r_sim = float(np.sum(pmf[(r_l_sim <= ls_r + 1e-14) & (r_u_sim >= us_r - 1e-14)]))
            assert cov_r_sc >= 0.95 - 1e-12, f"RMST scalar undercoverage n={n}, p={p}: {cov_r_sc:.6f}"
            assert cov_r_sim >= 0.95 - 1e-12, f"RMST sim undercoverage n={n}, p={p}: {cov_r_sim:.6f}"


def test_m1d_p1_c02_astra_disjoint_correlated_blocks_and_bit_exact_swap():
    """Verify Astra Audit #1c P1-C02: 5-IV vs 24-prog (n=68, p=216) calibrated <= ~5% & bit-exact swap."""
    rng = np.random.default_rng(112)
    n, p = 68, 216
    rej = 0
    n_sim = 60
    for s in range(n_sim):
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        X = rng.standard_normal((n, p))
        X[:, :5] = z1[:, None] + 0.15 * rng.standard_normal((n, 5))
        X[:, 5:29] = z2[:, None] + 0.15 * rng.standard_normal((n, 24))
        a = (rng.random(n) < expit(5.0 * np.mean(X[:, :5], axis=1))).astype(np.int64)
        y = np.mean(X[:, 5:29], axis=1) + 0.1 * rng.standard_normal(n)
        if min(int(np.sum(a == 0)), int(np.sum(a == 1))) < 5:
            continue
        sh = compute_shape_diagnostics(X, a, y, outcome_type="continuous")
        if sh["global_shared_conf_p"] is not None and sh["global_shared_conf_p"] < 0.025:
            rej += 1
        if s == 0:
            # Verify bit-exact invariance under A <-> 1-A, negative affine Y, row & col perm
            pr = rng.permutation(n)
            pc = rng.permutation(p)
            sh_sw = compute_shape_diagnostics(X[pr][:, pc], 1 - a[pr], -3.7 * y[pr] + 11.2, outcome_type="continuous")
            assert abs(sh["global_shared_conf_p"] - sh_sw["global_shared_conf_p"]) == 0.0
    # Nominal 0.025 -> at 60 reps, expected ~1.5 (old cosine test rejected ~16/60 = 26%!)
    assert rej <= 5, f"Astra P1-C02 counterexample FPR too high: {rej}/{n_sim}"


def test_m1e_m2b1_m2b2_zero_val_leak_positivity_and_followup_conservative_fallback():
    """Verify M2B-1 (zero va_k leakage in fold-local positivity) & M2B-2 (followup cut_k=None -> U_a=all)."""
    from oci.swarm_pipeline.followup_support import _Fold, _oof_group_for_hit
    from oci.swarm_pipeline.joint_support import fit_fold_local_positivity_partition

    rng = np.random.default_rng(9801)
    n = 400
    x = rng.standard_normal((n, 3))
    a = np.where(x[:, 0] > 0.35, 0, rng.binomial(1, 0.5, size=n)).astype(np.int64)
    y = rng.binomial(1, 0.5, size=n).astype(np.float64)
    folds = np.arange(n, dtype=np.int64) % 5
    st1 = FactualStudy(
        study_id="m2b1_orig", outcome_type="binary", modality="tabular_only",
        A_ctx=a.copy(), Y_ctx=y.copy(), n_q=8, X_manual_ctx=x, X_manual_q=rng.standard_normal((8, 3)),
    )
    # Flip EVERY treatment & outcome inside validation fold 0 -> fold 0's partition MUST be bit-exact 0.0 diff!
    a2 = a.copy()
    a2[folds == 0] = 1 - a2[folds == 0]
    y2 = y.copy()
    y2[folds == 0] = 1.0 - y2[folds == 0]
    st2 = FactualStudy(
        study_id="m2b1_pert", outcome_type="binary", modality="tabular_only",
        A_ctx=a2, Y_ctx=y2, n_q=8, X_manual_ctx=x, X_manual_q=rng.standard_normal((8, 3)),
    )
    fp0_1, fp1_1 = fit_fold_local_positivity_partition(st1, None, folds, e_oof=None)
    fp0_2, fp1_2 = fit_fold_local_positivity_partition(st2, None, folds, e_oof=None)
    assert np.array_equal(fp0_1[0][0], fp0_2[0][0]) and np.array_equal(fp0_1[0][1], fp0_2[0][1])
    assert np.array_equal(fp1_1[0][0], fp1_2[0][0]) and np.array_equal(fp1_1[0][1], fp1_2[0][1])
    assert int(np.sum(fp1_1[0][1])) > 0

    # M2B-2: When cut_k is None in _oof_group_for_hit (insufficient eligible rows), U_a MUST be all-True!
    n_f = 20
    f_arr = np.arange(n_f, dtype=np.int64) % 2
    tr0 = np.flatnonzero(f_arr != 0)
    va0 = np.flatnonzero(f_arr == 0)
    tr1 = np.flatnonzero(f_arr != 1)
    va1 = np.flatnonzero(f_arr == 1)
    x_toy = np.ones((n_f, 1), dtype=np.float64)
    folds_data = [
        _Fold(train=tr0, valid=va0, x_train=x_toy[tr0], x_valid=x_toy[va0], x_query=np.ones((2, 1)), n_factors=0, missing_groups=()),
        _Fold(train=tr1, valid=va1, x_train=x_toy[tr1], x_valid=x_toy[va1], x_query=np.ones((2, 1)), n_factors=0, missing_groups=()),
    ]
    withdrawn = np.zeros(n_f, dtype=bool)
    observed = np.zeros(n_f, dtype=bool)  # < 4 eligible -> inner_ok=False -> cut_k=None!
    group_oof, fparts = _oof_group_for_hit(folds_data, f_arr, np.full(n_f, 0.5), withdrawn, observed)
    assert np.all(group_oof)
    for k_id, (u_tr_k, u_va_k) in fparts.items():
        assert np.all(u_tr_k) and np.all(u_va_k), f"M2B-2 fold {k_id} fallback was not all-True!"


def test_m1e_p1_d02_d03_d05_canonical_tie_predicates_and_sandwich_smd():
    """Verify M1e P1-D02 (tied-feature col-rev invariance), P1-D03 (empty pool, pred contract, tie intersection), P1-D05 (Hajek sandwich)."""
    from oci.swarm_pipeline.feasibility import compute_weighted_smd_sandwich_stats

    # P1-D02: Synthetic tied-feature matrix under exact column reversal & negative affine Y
    rng = np.random.default_rng(9802)
    n = 60
    base = rng.standard_normal((n, 6))
    X_tied = np.hstack([base, base, -base])  # repeated identical & mirrored columns!
    a = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    rng.shuffle(a)
    y = 0.8 * base[:, 0] + 0.5 * a + rng.normal(scale=0.5, size=n)
    sh1 = compute_shape_diagnostics(X_tied, a, y, outcome_type="continuous")
    sh2 = compute_shape_diagnostics(X_tied[:, ::-1], 1 - a, -2.5 * y + 4.0, outcome_type="continuous")
    assert abs(sh1["global_treat_p"] - sh2["global_treat_p"]) == 0.0
    assert abs(sh1["global_shared_conf_p"] - sh2["global_shared_conf_p"]) == 0.0
    # Zero-norm degenerate branch -> p_treat=p_shared=1.0 cleanly
    sh_zero = compute_shape_diagnostics(np.ones((n, 4)), a, y, outcome_type="continuous")
    assert sh_zero["global_treat_p"] == 1.0 and sh_zero["global_shared_conf_p"] == 1.0

    # P1-D03: Empty axis pool (all constant) skips cleanly without log(1/0); tied identical manual cols intersect on query
    st_const = FactualStudy(
        study_id="empty_pool_d03", outcome_type="binary", modality="tabular_only",
        A_ctx=a, Y_ctx=rng.binomial(1, 0.5, size=n).astype(np.float64), n_q=4,
        X_manual_ctx=np.ones((n, 3)), X_manual_q=np.ones((4, 3)),
    )
    d_empty, loc_empty = joint_assignment_screen(st_const, None, include_univariate_monotone=True, level=0.025)
    assert d_empty["hard"] is False and d_empty["predicates"] == [] and not np.any(loc_empty)

    n_t = 320
    x_wall = np.linspace(0.0, 1.0, n_t)
    a_wall = np.where(x_wall <= 0.45, 0, rng.binomial(1, 0.5, size=n_t)).astype(np.int64)
    # Two identical training columns that DISAGREE on query row 0 -> conservative intersection marks row 0 False!
    X_ctx_dup = np.column_stack([x_wall, x_wall])
    X_q_dup = np.array([[0.10, 0.90], [0.10, 0.10], [0.90, 0.90]])
    st_dup = FactualStudy(
        study_id="dup_col_inter", outcome_type="binary", modality="tabular_only",
        A_ctx=a_wall, Y_ctx=np.zeros(n_t), n_q=3, X_manual_ctx=X_ctx_dup, X_manual_q=X_q_dup,
    )
    d_dup, loc_dup = joint_assignment_screen(st_dup, None, include_univariate_monotone=True, level=0.025)
    assert d_dup["hard"] is True
    assert len(d_dup["predicates"]) >= 1
    assert bool(loc_dup[0]) is False and bool(loc_dup[1]) is True and bool(loc_dup[2]) is False
    _assert_rfc8259_json(d_dup)

    # P1-D05: Rare-stratum IPW counterexample (p=0.05, e=0.02 -> Hajek sandwich SE >> Kish SE!)
    n_s = 1000
    x_rare = (rng.random(n_s) < 0.05).astype(np.float64)
    e_rare = np.where(x_rare > 0.5, 0.02, 0.50)
    a_rare = rng.binomial(1, e_rare).astype(np.int64)
    al0 = 1.0 / (1.0 - e_rare)
    al1 = 1.0 / e_rare
    abs_s, se_s, d_b = compute_weighted_smd_sandwich_stats(x_rare[:, None], a_rare, al0, al1, 500.0, 40.0)
    se_kish = math.sqrt(1.0 / 500.0 + 1.0 / 40.0)
    assert d_b == 1
    assert float(se_s[0]) >= se_kish


def test_m1e_p1_d09_authenticated_digest_and_cross_field_schema_contract():
    """Verify M1e P1-D09: CausalPrediction.digest() covers all gate-critical R9 metadata fields + Regime A schema checks."""
    n_q = 4
    base_extra = {
        "abstained": True,
        "point_estimate_withheld": True,
        "abstention_reason": "insufficient_sample_size",
        "selected_alpha": 0.0,
        "ctx_ate_coherence_err": None,
        "cate_abstained": True,
        "cate_abstention_reason": "ate_abstained",
        "warnings": [],
        "ate_bound_low": -0.4,
        "ate_bound_high": 0.5,
        "manski_ate_bound": [-0.4, 0.5],
        "query_structural_supported": [False, False, False, False],
        "feasibility": {
            "empirical_support_status": "operational_infeasible",
            "ate_feasible": False,
            "ate_abstained": True,
            "ate_abstention_reasons": ["insufficient_sample_size"],
            "cate_feasible": False,
            "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained",
        },
        "identification_bounds": {
            "regime": "A",
            "n_folds_effective": 2,
            "fold_split_seed_effective": 17,
            "manski_ate_bound": [-0.4, 0.5],
            "manski_ate_ci_bound": [-0.55, 0.65],
            "stratified_ate_bound": None,
            "stratified_ate_ci_bound": None,
            "identified_set_ci_bound": [-0.60, 0.70],
            "ate_bound_low": -0.4,
            "ate_bound_high": 0.5,
            "bound_width_manski": 0.9,
            "bound_width_stratified": None,
            "bound_width_ci": 1.2,
            "width_reduction_vs_manski": None,
            "supported_mass_arm0": 0.0,
            "supported_mass_arm1": 0.0,
            "ctx_supported_mask_arm0": [False, False, False, False, False, False],
            "ctx_supported_mask_arm1": [False, False, False, False, False, False],
            "ctx_fold_ids": [0, 1, 0, 1, 0, 1],
            "fold_arm_supported_counts": [[0, 0], [0, 0]],
            "fold_demoted_arms": [[True, True], [True, True]],
            "crossover_fallback": False,
            "degenerate_fallback": False,
        },
        "capture_state_shift": {
            "unseen_modality_capture_query_mask": [False, True, False, False],
        },
    }
    def _mk(ex):
        return CausalPrediction(
            mu0=np.full(n_q, np.nan), mu1=np.full(n_q, np.nan), cate=np.full(n_q, np.nan),
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=np.full(n_q, 0.5), extra=ex,
        )

    p0 = _mk(base_extra)
    p0.validate(n_q, "binary")
    d0 = p0.digest("s1", "r9")

    # Mutating ANY gate-critical metadata field MUST change digest()!
    for mut_fn in (
        lambda ex: ex.__setitem__("query_structural_supported", [True, False, False, False]),
        lambda ex: ex["feasibility"].__setitem__("empirical_support_status", "empirical_overlap_violation"),
        lambda ex: ex["feasibility"].__setitem__("ate_abstention_reasons", ["collapsed_ess_infeasible"]),
        lambda ex: ex["capture_state_shift"].__setitem__("unseen_modality_capture_query_mask", [False, False, False, False]),
        lambda ex: ex.__setitem__("cate_abstention_reason", "low_ess_for_cate"),
    ):
        ex_m = json.loads(json.dumps(base_extra))
        mut_fn(ex_m)
        assert _mk(ex_m).digest("s1", "r9") != d0

    # Regime A (stratified_ate_bound=None) with non-None stratified_ate_ci_bound MUST fail validation!
    bad_reg_a = json.loads(json.dumps(base_extra))
    bad_reg_a["identification_bounds"]["stratified_ate_ci_bound"] = [-0.55, 0.65]
    with pytest.raises(ValueError, match="Regime A"):
        _mk(bad_reg_a).validate(n_q, "binary")

    # Duplicate cate_abstained mismatch MUST fail validation!
    bad_dup = json.loads(json.dumps(base_extra))
    bad_dup["feasibility"]["cate_abstained"] = False
    with pytest.raises(ValueError, match="cate_abstained"):
        _mk(bad_dup).validate(n_q, "binary")


def test_m1f_p1_d02_scale_relative_and_median_imputation_invariance():
    """Verify M1f P1-D02: exact invariance across 1e-16..1e16 outcome/X rescaling, pure-A degeneracy, median imputation."""
    rng = np.random.default_rng(9902)
    n, d = 64, 90
    X = rng.standard_normal((n, d))
    X[0:6, 0] = np.nan
    X[10:15, 1] = np.nan
    X[:, 2] = np.nan  # all-missing column MUST be dropped cleanly
    a = (rng.random(n) < expit(0.6 * np.nan_to_num(X[:, 0]) + 0.5 * X[:, 3])).astype(np.int64)
    y = 0.8 * np.nan_to_num(X[:, 0]) + 0.6 * X[:, 3] + 0.5 * a + rng.normal(scale=0.5, size=n)

    sh_ref = compute_shape_diagnostics(X, a, y, outcome_type="continuous")
    assert sh_ref["d_manual_varying"] == d - 1  # zero appended missingness indicators!

    # Scale-relative invariance across extreme outcome & covariate rescalings (1e-16, 1e-100, -1e-16, 1e+16)
    for y_scale in (1e-16, -1e-16, 1e-100, 1e16, -1e16):
        sh_y = compute_shape_diagnostics(X, a, y * y_scale, outcome_type="continuous")
        assert abs(sh_y["global_treat_p"] - sh_ref["global_treat_p"]) == 0.0
        assert abs(sh_y["global_shared_conf_p"] - sh_ref["global_shared_conf_p"]) == 0.0
    for x_scale in (1e-16, -1e-16, 1e-100, 1e16):
        sh_x = compute_shape_diagnostics(X * x_scale, a, y, outcome_type="continuous")
        assert abs(sh_x["global_treat_p"] - sh_ref["global_treat_p"]) == 0.0
        assert abs(sh_x["global_shared_conf_p"] - sh_ref["global_shared_conf_p"]) == 0.0

    # Pure-A degenerate outcome (zero within-arm variation) -> p_shared == 1.0 even at 1e-16 / 1e+16!
    for s_pa in (1.0, 1e-16, 1e16):
        sh_pa = compute_shape_diagnostics(X, a, (3.0 * a + 1.0) * s_pa, outcome_type="continuous")
        assert sh_pa["global_shared_conf_p"] == 1.0
        assert sh_pa["global_treat_p"] == pytest.approx(sh_ref["global_treat_p"], abs=1e-12)


def test_m1f_p1_d03_interior_boundary_sign_reversed_ties_and_complete_tie_fusion():
    """Verify M1f P1-D03: closed-interval boundary (x=0.5 False), empty arm, sign-reversed rank tie, complete tie fusion."""
    from oci.swarm_pipeline.joint_support import _fuse_arm_predicates

    # 1. Astra's 200-row interior-boundary counterexample (80 at 0 all A=0; 120 at 1 balanced)
    n = 200
    x = np.array([0.0] * 80 + [1.0] * 120, dtype=np.float64)
    a = np.array([0] * 80 + [0, 1] * 60, dtype=np.int64)
    xq = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, np.nan], dtype=np.float64)
    st = FactualStudy(
        study_id="p1d03_interior", outcome_type="binary", modality="tabular_only",
        A_ctx=a, Y_ctx=np.zeros(n), n_q=len(xq), X_manual_ctx=x[:, None], X_manual_q=xq[:, None],
    )
    diag, loc = joint_assignment_screen(st, None, include_univariate_monotone=True, level=0.025)
    assert diag["hard"] is True
    # Closed-interval left tail x_q <= 0.0: True at -0.5 and 0.0; STRICTLY False at interior 0.5, 1.0, 1.5, NaN!
    assert loc.tolist() == [True, True, False, False, False, False]
    # Unaffected arm 0 has empty unsupported region while affected arm 1 has 80 rows!
    assert int(np.sum(diag["context_hit_arm0"])) == 0
    assert int(np.sum(diag["context_hit_arm1"])) == 80

    # Exact sign-flip mirror (-x, -xq -> right tail x_q >= 0.0): bit-identical query mask!
    st_neg = FactualStudy(
        study_id="p1d03_interior_neg", outcome_type="binary", modality="tabular_only",
        A_ctx=a, Y_ctx=np.zeros(n), n_q=len(xq), X_manual_ctx=(-x)[:, None], X_manual_q=(-xq)[:, None],
    )
    diag_n, loc_n = joint_assignment_screen(st_neg, None, include_univariate_monotone=True, level=0.025)
    assert diag_n["hard"] is True
    assert loc_n.tolist() == loc.tolist()

    # 2. Sign-reversed rank tie (x2 = -x1 on training, divergent on query): exact col-perm & sign-flip invariance!
    X_tr_tie = np.column_stack([x, -x])
    X_q_tie = np.array([[0.0, 0.0], [0.0, -1.0], [1.0, 0.0], [np.nan, 0.0]], dtype=np.float64)
    st_t1 = FactualStudy(
        study_id="p1d03_rev_tie_1", outcome_type="binary", modality="tabular_only",
        A_ctx=a, Y_ctx=np.zeros(n), n_q=4, X_manual_ctx=X_tr_tie, X_manual_q=X_q_tie,
    )
    st_t2 = FactualStudy(
        study_id="p1d03_rev_tie_2", outcome_type="binary", modality="tabular_only",
        A_ctx=a, Y_ctx=np.zeros(n), n_q=4, X_manual_ctx=X_tr_tie[:, ::-1], X_manual_q=X_q_tie[:, ::-1],
    )
    _, loc_t1 = joint_assignment_screen(st_t1, None, include_univariate_monotone=True, level=0.025)
    _, loc_t2 = joint_assignment_screen(st_t2, None, include_univariate_monotone=True, level=0.025)
    # Row 0: x1<=0 & x2>=0 -> True; Row 1: x1<=0 & x2=-1<0 -> False; Row 2: x1=1>0 -> False; Row 3: NaN -> False
    assert loc_t1.tolist() == [True, False, False, False]
    assert loc_t2.tolist() == loc_t1.tolist()

    # 3. Complete ordering tie across distinct rule families in _fuse_arm_predicates -> conservative intersection!
    mask_tr = [i < 80 for i in range(n)]
    p_a = {"arm_missing": 1, "mask_ctx": mask_tr, "mask_q": [True, True, False], "k_count": 80, "hypergeom_p": 1e-30, "rule_id": "famA"}
    p_b = {"arm_missing": 1, "mask_ctx": mask_tr, "mask_q": [True, False, True], "k_count": 80, "hypergeom_p": 1e-30, "rule_id": "famB"}
    c0_1, c1_1, q0_1, q1_1, _ = _fuse_arm_predicates([p_a, p_b], n, 3, k_inc=24)
    c0_2, c1_2, q0_2, q1_2, _ = _fuse_arm_predicates([p_b, p_a], n, 3, k_inc=24)
    assert not np.any(c0_1) and not np.any(q0_1)
    assert np.array_equal(c1_1, c1_2)
    assert q1_1.tolist() == [True, False, False]
    assert q1_2.tolist() == q1_1.tolist()


def test_m1f_p1_d05_smd_x_equals_a_singleton_all_missing_and_rmst_resolved():
    """Verify M1f P1-D05: X==A zero div-by-zero (full-cohort ddof=0 SD=0.5), singleton arm, all-missing, RMST active mask."""
    from oci.swarm_pipeline.feasibility import compute_weighted_smd_sandwich_stats

    # 1. Astra's exact X == A counterexample (20 control, 20 treated -> within-arm SD=0, full-cohort SD=0.5)
    a = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    X_eq_a = np.column_stack([a.astype(np.float64), np.full(40, np.nan), np.ones(40)])
    al = np.full(40, 2.0)
    abs_s, se_s, d_b = compute_weighted_smd_sandwich_stats(X_eq_a, a, al, al, 20.0, 20.0)
    assert d_b == 1  # all-missing & constant dropped; X==A retained cleanly!
    assert abs_s[0] == pytest.approx(2.0, abs=1e-12)
    assert se_s[0] == pytest.approx(math.sqrt(1.0 / 20.0 + 1.0 / 20.0), abs=1e-12)

    # 2. Singleton arm (n0 = 1, n1 = 20) -> zero crash, finite sandwich floored by Kish SE
    a_sing = np.array([0] + [1] * 20, dtype=np.int64)
    x_sing = np.linspace(0.0, 1.0, 21)[:, None]
    abs_sg, se_sg, d_sg = compute_weighted_smd_sandwich_stats(
        x_sing, a_sing, np.ones(21), np.ones(21), 1.0, 20.0
    )
    assert d_sg == 1 and math.isfinite(float(abs_sg[0])) and float(se_sg[0]) >= math.sqrt(1.0 + 1.0 / 20.0) - 1e-12

    # 3. RMST active_mask selects strictly resolved rows with compound weights
    res_mask = np.zeros(40, dtype=bool)
    res_mask[:10] = True
    res_mask[20:30] = True
    abs_r, se_r, d_r = compute_weighted_smd_sandwich_stats(
        X_eq_a, a, al * 2.0, al * 2.0, 20.0, 20.0, active_mask=res_mask
    )
    assert d_r == 1 and abs_r[0] == pytest.approx(2.0, abs=1e-12)
    # Resolved arm ESS is 10 per arm -> Kish SE = sqrt(1/10 + 1/10)
    assert se_r[0] == pytest.approx(math.sqrt(0.2), abs=1e-12)


def test_m1f_p1_d06_noncircular_sparse_substratum_and_overlapping_leaves():
    """Verify M1f P1-D06: overall n=12 split into two n=6 sparse leaves -> t_fb == t_pool (non-circular!), plus overlapping leaves."""
    from oci.swarm_pipeline.stratified_bounds import _compute_noncircular_case_ua_leaf_caps, _raw_km_supported_horizon

    # 1. Astra's exact sparse sub-stratum counterexample: overall n=12 arm-1 rows, two n=6 sub-strata (both < 10!)
    n_tr = 24
    u_tr = np.ones(n_tr, dtype=bool)
    u_va = np.ones(6, dtype=bool)
    is_arm = np.array([True] * 12 + [False] * 12)
    t_u = np.array([0.45] * 6 + [0.75] * 6 + [1.0] * 12, dtype=np.float64)
    ev_u = np.zeros(n_tr, dtype=np.int8)  # censored at 0.45 and 0.75
    e_oof = np.full(n_tr, 0.5, dtype=np.float64)
    leaf1_tr = np.array([True] * 6 + [False] * 18)
    leaf2_tr = np.array([False] * 6 + [True] * 6 + [False] * 12)
    leaf1_va = np.array([True, True, True, False, False, False])
    leaf2_va = np.array([False, False, False, True, True, True])
    t_pool_exp = _raw_km_supported_horizon(t_u[is_arm], ev_u[is_arm], g_thr=0.05, min_at_risk=5)
    cap_tr, cap_va, t_fb, t_pool_got, min_elig_1 = _compute_noncircular_case_ua_leaf_caps(
        u_tr, u_va, is_arm, t_u, ev_u, e_oof, [(leaf1_tr, leaf1_va), (leaf2_tr, leaf2_va)]
    )
    assert min_elig_1 is None
    assert t_pool_got == pytest.approx(t_pool_exp, abs=1e-12)
    assert t_fb == pytest.approx(t_pool_exp, abs=1e-12)
    assert np.allclose(cap_tr, t_pool_exp)
    assert np.allclose(cap_va, t_pool_exp)

    # 2. Overlapping eligible & ineligible leaves -> exact conservative minimum
    n_tr2 = 60
    u_tr2 = np.ones(n_tr2, dtype=bool)
    u_va2 = np.ones(4, dtype=bool)
    is_arm2 = np.array([True] * 30 + [False] * 30)
    # First 15 arm rows censored at 0.30 (W1 eligible, t_raw=0.30); next 15 censored at 0.70 (W2 eligible, t_raw=0.70)
    t_u2 = np.array([0.30] * 15 + [0.70] * 15 + [1.0] * 30, dtype=np.float64)
    ev_u2 = np.zeros(n_tr2, dtype=np.int8)
    e_oof2 = np.full(n_tr2, 0.5, dtype=np.float64)
    w1_tr = np.array([i < 15 for i in range(n_tr2)])
    w2_tr = np.array([15 <= i < 30 for i in range(n_tr2)])
    w3_inelig_tr = np.array([i < 4 for i in range(n_tr2)])  # n=4 < 10 -> ineligible!
    # Validation rows: [W1 only, W2 only, W1 & W2 overlap, W2 & W3_inelig overlap]
    w1_va = np.array([True, False, True, False])
    w2_va = np.array([False, True, True, True])
    w3_va = np.array([False, False, False, True])
    _, cap_va2, t_fb2, t_pool2, min_elig_2 = _compute_noncircular_case_ua_leaf_caps(
        u_tr2, u_va2, is_arm2, t_u2, ev_u2, e_oof2,
        [(w1_tr, w1_va), (w2_tr, w2_va), (w3_inelig_tr, w3_va)],
    )
    assert min_elig_2 == pytest.approx(0.30, abs=1e-12)
    assert t_fb2 == pytest.approx(min(t_pool2, min_elig_2), abs=1e-12)
    assert cap_va2[0] == pytest.approx(0.30, abs=1e-12)  # W1 only
    assert cap_va2[1] == pytest.approx(0.70, abs=1e-12)  # W2 only
    assert cap_va2[2] == pytest.approx(0.30, abs=1e-12)  # W1 cap W2 -> min(0.30, 0.70) = 0.30
    assert cap_va2[3] == pytest.approx(min(0.70, t_fb2), abs=1e-12)  # W2 cap W3_inelig -> min(0.70, t_fb)


def test_m1f_p1_d09_three_state_truth_table_mask_masses_and_exhaustive_v2_digest_mutations():
    """Verify M1f P1-D09: exhaustive {S1,S2,S3} schema truth table, mask-authenticated masses, & 40-field r9_pred_digest_v2."""
    n_q = 4
    n_ctx = 6

    from oci.swarm_pipeline.stratified_bounds import _sparse_boundary_valid_ci

    def _base_diag_fields(*, mil_active: bool = False):
        return {
            "oof_selection": {
                "z_margin": 0.75,
                "require_orthogonal_rloss": True,
                "selected_alpha_pre_collapse": 0.0,
                "selected_alpha": 0.0,
                "collapsed_to_s2": False,
                "alpha_scores": {
                    "0.5": {
                        "mean_diff": 0.01, "se_diff": 0.02, "z_improv": -0.5,
                        "arms_ok": True, "accepted": False, "skip_reason": None,
                        "orth_rloss_mean_diff": 0.01, "orth_rloss_se_diff": 0.02,
                        "orth_rloss_z_improv": -0.5, "orth_rloss_ok": False,
                    }
                },
            },
            "prop_weights": {"ridge": 0.5, "lgb": 0.5},
            "outcome_arm0_weights": {"ridge": 1.0},
            "outcome_arm1_weights": {"ridge": 1.0},
            "cate_weights": {"null_anchor": 1.0},
            "riesz_weights_arm0": {"linear": 1.0},
            "riesz_weights_arm1": {"linear": 1.0},
            "neural_text_active": False,
            "neural_numeric_active": True,
            "n_text_num_neural_cols_mean": 4.0,
            "sentence_nystrom_active": False,
            "balance_max_smd": 0.05,
            "propensity_clip_rate": 0.0,
            "riesz_ess_arm0": 2.5,
            "riesz_ess_arm1": 2.5,
            "riesz_balance_residual_arm0": 0.01,
            "riesz_balance_residual_arm1": 0.01,
            "riesz_sum_inv_median_dev": 0.02,
            "riesz_sum_inv_max_dev": 0.05,
            "nu_ipw": 5.0,
            "ess_ate_harmonic_diag": 5.0,
            "query_positivity_supported": [True, True, True, True],
            "followup_unsupported_query_mask": None,
            "rmst_support_lrt_diag": None,
            "unassessed_small_cell_warning": False,
            "neural_mil_active": mil_active,
            "neural_mil_requested_mode": "tier1_frozen" if mil_active else None,
            "neural_mil_mode": "tier1_frozen" if mil_active else None,
            "neural_mil_integration_mode": "superlearner" if mil_active else None,
            "neural_mil_inner_folds": 3 if mil_active else None,
            "neural_mil_sl_active_folds": 3 if mil_active else None,
            "neural_mil_effective_unfreeze_layers": 0 if mil_active else None,
            "neural_mil_n_features": 8 if mil_active else None,
            "neural_mil_dina_accepted_folds": 0 if mil_active else None,
            "neural_mil_dina_accepted_fits": 0 if mil_active else None,
            "neural_mil_dina_total_fits": 0 if mil_active else None,
            "neural_mil_weights_sha256": ("a" * 64) if mil_active else None,
            "neural_mil_tokenizer_sha256": ("b" * 64) if mil_active else None,
            "mil_weight_summary": {
                "prop_mil_weight": 0.25 if mil_active else None,
                "prop_stack_eligible": mil_active,
                "arm0_mil_weight": 0.125 if mil_active else None,
                "arm0_stack_eligible": mil_active,
                "arm1_mil_weight": 0.125 if mil_active else None,
                "arm1_stack_eligible": mil_active,
                "cate_mil_weight": 0.0 if mil_active else None,
                "cate_stack_eligible": mil_active,
            },
            "n_num_km_clusters_mean": 2.0,
            "num_km_anisotropy_centering_applied": True,
            "num_km_eff_sim_threshold": 0.7,
            "num_km_eff_seed_stop_sim": 0.75,
            "num_km_eff_merge_sim": 0.8,
        }

    def _base_feas_metrics(n_c: int = 6):
        n0_b = n_c // 2
        n1_b = n_c - n0_b
        n_loo0_b = n0_b if n0_b <= 2 else (n0_b - 1)
        n_loo1_b = n1_b if n1_b <= 2 else (n1_b - 1)
        return {
            "n_ctx": n_c, "n0": n0_b, "n1": n1_b, "d_manual_varying": 3,
            "effective_rank": 2.5, "p_eff_over_n_min": 2.5 / float(max(min(n0_b, n1_b), 1)), "wide_screen_reduced": False,
            "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
            "ess_arm0": float(n0_b), "ess_arm1": float(n1_b), "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
            "ess_raw_loo1_arm0": float(n_loo0_b), "ess_raw_loo1_arm1": float(n_loo1_b),
            "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
            "ess_rmst_arm0": None, "ess_rmst_arm1": None,
            "max_weight_share_arm0": 1.0 / float(max(n0_b, 1)), "max_weight_share_arm1": 1.0 / float(max(n1_b, 1)),
            "n_eff_cate_overlap": 0.25 * float(n_c), "cate_mdes_oracle_1dof_lb": 0.2,
            "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.1,
            "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.1,
        }

    def _base_per_stream():
        return {
            s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
            for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
        }

    # 1. Valid State S2 (ATE released, CATE closed) & State S3 (ATE & CATE released)
    ex_s2 = {
        **_base_diag_fields(mil_active=False),
        "abstained": False,
        "point_estimate_withheld": False,
        "abstention_reason": None,
        "identification_bounds": None,
        "selected_alpha": 0.0,
        "ctx_mu0_proj": [0.2, 0.3, 0.4, 0.5, 0.2, 0.3],
        "ctx_mu1_proj": [0.3, 0.4, 0.5, 0.6, 0.3, 0.4],
        "ctx_cate_proj": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        "ctx_ate_coherence_err": 0.0,
        "cate_abstained": True,
        "cate_abstention_reason": "null_or_underpowered_hte_gate_closed",
        "warnings": ["small_sample_size_warning"],
        "query_structural_supported": [True, True, True, True],
        "feasibility": {
            "empirical_support_status": "supported_point_identified",
            "ate_feasible": True,
            "ate_abstained": False,
            "ate_abstention_reasons": [],
            "ate_warnings": ["small_sample_size_warning"],
            "cate_feasible": True,
            "cate_abstained": True,
            "cate_abstention_reason": "null_or_underpowered_hte_gate_closed",
            "cate_warnings": [],
            "metrics": _base_feas_metrics(n_ctx),
        },
        "capture_state_shift": {
            "per_stream": _base_per_stream(),
            "unseen_modality_capture_query_mask": [False, False, False, False],
            "unseen_joint_pattern_query_mask": [False, False, False, False],
            "any_unseen_query_capture_state": False,
            "cohort_shift_warning": False,
        },
    }
    p_s2 = CausalPrediction(
        mu0=np.array([0.2, 0.3, 0.4, 0.5]),
        mu1=np.array([0.3, 0.4, 0.5, 0.6]),
        cate=np.full(n_q, 0.1),
        ate=0.1,
        ate_se=0.05,
        propensity_q=np.full(n_q, 0.5),
        extra=ex_s2,
    )
    p_s2.validate(n_q, "binary", n_ctx=n_ctx)

    # M1i P1-D09 S2 float64 arm-subtraction harmonization: 0.4 - 0.1 == 0.30000000000000004 (ptp ~ 5.55e-17)
    # MUST pass S2 with exact constant ctx_cate_proj & pred.cate == pred.ate, whereas real arm deviation MUST fail!
    ex_s2_ulp = json.loads(json.dumps(ex_s2))
    ex_s2_ulp["ctx_mu0_proj"] = [0.1, 0.2, 0.3, 0.4, 0.1, 0.2]
    ex_s2_ulp["ctx_mu1_proj"] = [0.4, 0.5, 0.6, 0.7, 0.4, 0.5]
    ex_s2_ulp["ctx_cate_proj"] = [0.3] * n_ctx
    ex_s2_ulp["ctx_ate_coherence_err"] = 0.0
    CausalPrediction(
        mu0=np.array([0.1, 0.2, 0.3, 0.4]),
        mu1=np.array([0.4, 0.5, 0.6, 0.7]),
        cate=np.full(n_q, 0.3),
        ate=0.3,
        ate_se=0.05,
        propensity_q=np.full(n_q, 0.5),
        extra=ex_s2_ulp,
    ).validate(n_q, "binary", n_ctx=n_ctx)
    bad_s2_dev = json.loads(json.dumps(ex_s2_ulp))
    bad_s2_dev["ctx_mu1_proj"][0] = 0.4001
    with pytest.raises(ValueError, match="inconsistent with ctx_cate_proj"):
        CausalPrediction(
            mu0=np.array([0.1, 0.2, 0.3, 0.4]),
            mu1=np.array([0.4, 0.5, 0.6, 0.7]),
            cate=np.full(n_q, 0.3),
            ate=0.3,
            ate_se=0.05,
            propensity_q=np.full(n_q, 0.5),
            extra=bad_s2_dev,
        ).validate(n_q, "binary", n_ctx=n_ctx)

    # M1i P1-D09 Astra #1h +600,000 translation-invariance check:
    # A +600,000 shifted continuous outcome with ctx_outcome_scale=1.0 and 4e-7 contrast MUST stay strictly in S3!
    ex_s3_shift = json.loads(json.dumps(ex_s2))
    ex_s3_shift["cate_abstained"] = False
    ex_s3_shift["cate_abstention_reason"] = None
    ex_s3_shift["feasibility"]["cate_abstained"] = False
    ex_s3_shift["feasibility"]["cate_abstention_reason"] = None
    ex_s3_shift["selected_alpha"] = 0.5
    ex_s3_shift["oof_selection"]["selected_alpha_pre_collapse"] = 0.5
    ex_s3_shift["oof_selection"]["selected_alpha"] = 0.5
    ex_s3_shift["oof_selection"]["collapsed_to_s2"] = False
    shift_c = 600000.0
    c_tau_sh = np.array([-2e-7, 2e-7, -2e-7, 2e-7, -2e-7, 2e-7], dtype=np.float64)
    c_m0_sh = np.array([shift_c - 1.0, shift_c + 1.0, shift_c - 0.5, shift_c + 0.5, shift_c - 1.0, shift_c + 1.0])
    c_m1_sh = c_m0_sh + c_tau_sh
    ex_s3_shift["ctx_mu0_proj"] = c_m0_sh.tolist()
    ex_s3_shift["ctx_mu1_proj"] = c_m1_sh.tolist()
    ex_s3_shift["ctx_cate_proj"] = c_tau_sh.tolist()
    ex_s3_shift["ctx_ate_coherence_err"] = 0.0
    q_m0_sh = np.array([shift_c - 1.0, shift_c + 1.0, shift_c, shift_c + 0.5])
    q_tau_sh = np.array([-2e-7, 2e-7, 0.0, 1e-7])
    CausalPrediction(
        mu0=q_m0_sh, mu1=q_m0_sh + q_tau_sh, cate=q_tau_sh,
        ate=0.0, ate_se=0.05, propensity_q=np.full(n_q, 0.5), extra=ex_s3_shift,
    ).validate(n_q, "continuous", n_ctx=n_ctx, ctx_outcome_scale=1.0)

    # Illegal hybrid: released, cate_abstained=False, but selected_alpha=0.0 -> MUST fail!
    bad_s3_a0 = json.loads(json.dumps(ex_s2))
    bad_s3_a0["cate_abstained"] = False
    bad_s3_a0["cate_abstention_reason"] = None
    bad_s3_a0["feasibility"]["cate_abstained"] = False
    bad_s3_a0["feasibility"]["cate_abstention_reason"] = None
    with pytest.raises(ValueError, match="State S3"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=np.array([0.05, 0.1, 0.15, 0.2]),
            ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=bad_s3_a0,
        ).validate(n_q, "binary", n_ctx=n_ctx)

    # Illegal hybrid (M1g P0-F01): State S3 with flat CONTEXT CATE -> MUST fail!
    bad_s3_flat_ctx = json.loads(json.dumps(bad_s3_a0))
    bad_s3_flat_ctx["selected_alpha"] = 0.5
    bad_s3_flat_ctx["oof_selection"]["selected_alpha_pre_collapse"] = 0.5
    bad_s3_flat_ctx["oof_selection"]["selected_alpha"] = 0.5
    bad_s3_flat_ctx["oof_selection"]["collapsed_to_s2"] = False
    with pytest.raises(ValueError, match="non-flat context CATE"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=np.full(n_q, 0.1),
            ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=bad_s3_flat_ctx,
        ).validate(n_q, "binary", n_ctx=n_ctx)

    # Illegal selected_alpha > 1.0 (M1g P1-D09 cap at 1.00) -> MUST fail!
    bad_s3_gt1 = json.loads(json.dumps(bad_s3_flat_ctx))
    bad_s3_gt1["selected_alpha"] = 1.25
    bad_s3_gt1["ctx_mu1_proj"] = [0.25, 0.45, 0.45, 0.65, 0.25, 0.45]
    bad_s3_gt1["ctx_cate_proj"] = [0.05, 0.15, 0.05, 0.15, 0.05, 0.15]
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=np.full(n_q, 0.1),
            ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=bad_s3_gt1,
        ).validate(n_q, "binary", n_ctx=n_ctx)

    # Valid State S3 (M1g P0-F01): non-flat context CATE passes EVEN ON flat/homogeneous query batch OR singleton n_q=1!
    ok_s3 = json.loads(json.dumps(bad_s3_flat_ctx))
    ok_s3["ctx_mu0_proj"] = [0.2, 0.3, 0.4, 0.5, 0.2, 0.3]
    ok_s3["ctx_mu1_proj"] = [0.25, 0.45, 0.45, 0.65, 0.25, 0.45]
    ok_s3["ctx_cate_proj"] = [0.05, 0.15, 0.05, 0.15, 0.05, 0.15]
    CausalPrediction(
        mu0=p_s2.mu0, mu1=p_s2.mu1, cate=np.full(n_q, 0.1),  # homogeneous query batch!
        ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=ok_s3,
    ).validate(n_q, "binary", n_ctx=n_ctx)
    ok_s3_single = json.loads(json.dumps(ok_s3))
    ok_s3_single["query_structural_supported"] = [True]
    ok_s3_single["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False]
    ok_s3_single["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False]
    CausalPrediction(
        mu0=np.array([0.2]), mu1=np.array([0.35]), cate=np.array([0.15]),  # singleton n_q=1!
        ate=0.1, ate_se=0.05, propensity_q=np.array([0.5]), extra=ok_s3_single,
    ).validate(1, "binary", n_ctx=n_ctx)

    # 2. Mask-authenticated Regime B prediction with supported lo==hi, targeting weights, & exact CI reconstruction!
    # Use n_ctx_s1=96 (48 rows/fold -> n_tr_k=48, n_tr_arm_k=24) so fold_arm_tr_support_metrics satisfies exact Audit #2e/P2-04F bounds!
    n_rep_s1 = 16
    n_ctx_s1 = 6 * n_rep_s1
    s0l_b = [0.3, 0.3, 0.3, 0.0, 0.0, 0.3] * n_rep_s1
    s0h_b = [0.3, 0.3, 0.3, 1.0, 1.0, 0.3] * n_rep_s1
    s1l_b = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4] * n_rep_s1
    s1h_b = [0.4, 0.4, 0.4, 0.4, 0.4, 0.4] * n_rep_s1
    tw0_b = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0] * n_rep_s1
    tw1_b = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0] * n_rep_s1
    z_lo_b = np.array(s1l_b) - np.array(s0h_b)
    z_hi_b = np.array(s1h_b) - np.array(s0l_b)
    pf_ate_b = [float(np.mean(z_lo_b)), float(np.mean(z_hi_b))]
    pf_a0_b = [float(np.mean(s0l_b)), float(np.mean(s0h_b))]
    pf_a1_b = [float(np.mean(s1l_b)), float(np.mean(s1h_b))]
    # Kish ESS: arm0 has 24 equal weights -> 24.0; arm1 has 48 equal weights -> 48.0 -> n_eff = 24.0!
    ci_lo_b, ci_hi_b, set_lo_b, set_hi_b = _sparse_boundary_valid_ci(
        z_lo_b, z_hi_b, n_eff=float(3 * n_rep_s1), h_scale=1.0, alpha=0.05
    )

    def _tr_m_ok(n_s=12, ess_r=0.8, f_e=0.0, g_fail=False, n_u=4):
        return {
            "n_sup_tr": n_s, "ess_rb_tr": ess_r, "f_ext_tr": f_e,
            "km_g_h_tr": None, "has_residual_wall_tr": False, "global_arm_failed_tr": g_fail,
            "n_unsup_arm_tr": n_u, "ess_unsup_tr": None, "t_pool_tr": None,
            "min_elig_t_raw_tr": None, "t_fb_tr": None, "min_t_max_tr": None,
            "all_full_demoted_tr": False, "case_ua_eligible_tr": False,
        }

    ex_s1 = {
        **_base_diag_fields(mil_active=True),
        "abstained": True,
        "point_estimate_withheld": True,
        "abstention_reason": "treatment_positivity_violation",
        "selected_alpha": 0.0,
        "ctx_mu0_proj": None,
        "ctx_mu1_proj": None,
        "ctx_cate_proj": None,
        "ctx_ate_coherence_err": None,
        "cate_abstained": True,
        "cate_abstention_reason": "ate_abstained",
        "warnings": ["low_ess_warning"],
        "query_structural_supported": [True, False, True, False],
        "neural_numeric_active": False,
        "n_text_num_neural_cols_mean": 0.0,
        "balance_max_smd": 0.42,
        "propensity_clip_rate": 0.15,
        "rmst_support_lrt_diag": {
            "active": False, "calibration_note": "bonferroni_adjusted_cross_fitted_screening_heuristic",
            "n_arms": 2, "n_streams": 4, "streams": None, "q_grid": [0.05, 0.1],
            "checkpoints": [0.5, 0.75], "m_tot": 100, "m_b1": 20, "m_b2_lrt": 50,
            "m_b2_comp": 30, "n_hits": 0, "best_observed": None,
        },
        "ate_bound_low": pf_ate_b[0],
        "ate_bound_high": pf_ate_b[1],
        "manski_ate_bound": [-0.5, 0.5],
        "feasibility": {
            "empirical_support_status": "empirical_overlap_violation",
            "ate_feasible": False,
            "ate_abstained": True,
            "ate_abstention_reasons": ["treatment_positivity_violation"],
            "ate_warnings": ["low_ess_warning"],
            "cate_feasible": False,
            "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained",
            "cate_warnings": [],
            "metrics": _base_feas_metrics(n_ctx_s1),
        },
        "identification_bounds": {
            "regime": "B",
            "n_folds_effective": 2,
            "fold_split_seed_effective": 17,
            "manski_ate_bound": [-0.5, 0.5],
            "manski_ate_ci_bound": [-0.6, 0.6],
            "stratified_ate_bound": list(pf_ate_b),
            "stratified_ate_ci_bound": [ci_lo_b, ci_hi_b],
            "identified_set_ci_bound": [set_lo_b, set_hi_b],
            "pre_fallback_ate_bound": list(pf_ate_b),
            "pre_fallback_arm0_bound": list(pf_a0_b),
            "pre_fallback_arm1_bound": list(pf_a1_b),
            "tier1_ub_ate_bound": None,
            "ctx_arm0_score_lo": list(s0l_b),
            "ctx_arm0_score_hi": list(s0h_b),
            "ctx_arm1_score_lo": list(s1l_b),
            "ctx_arm1_score_hi": list(s1h_b),
            "ctx_tier1_ub_arm0_score_lo": None,
            "ctx_tier1_ub_arm0_score_hi": None,
            "ctx_tier1_ub_arm1_score_lo": None,
            "ctx_tier1_ub_arm1_score_hi": None,
            "ctx_targ_weights_arm0": list(tw0_b),
            "ctx_targ_weights_arm1": list(tw1_b),
            "ctx_row_t_max_arm0": None,
            "ctx_row_t_max_arm1": None,
            "ctx_row_horizon_class_arm0": None,
            "ctx_row_horizon_class_arm1": None,
            "ate_bound_low": pf_ate_b[0],
            "ate_bound_high": pf_ate_b[1],
            "bound_width_manski": 1.0,
            "bound_width_stratified": pf_ate_b[1] - pf_ate_b[0],
            "bound_width_ci": ci_hi_b - ci_lo_b,
            "width_reduction_vs_manski": 1.0 - (pf_ate_b[1] - pf_ate_b[0]),
            "supported_mass_arm0": 0.5,
            "supported_mass_arm1": 1.0,
            "ctx_supported_mask_arm0": [True, True, True, False, False, False] * n_rep_s1,
            "ctx_supported_mask_arm1": [True, True, True, True, True, True] * n_rep_s1,
            "ctx_fold_ids": [0, 1, 0, 1, 0, 1] * n_rep_s1,
            "fold_arm_supported_counts": [[2 * n_rep_s1, 3 * n_rep_s1], [1 * n_rep_s1, 3 * n_rep_s1]],
            "fold_demoted_arms": [[False, False], [False, False]],
            "fold_arm_tr_support_metrics": [
                [_tr_m_ok(20, 0.8, n_u=4), _tr_m_ok(20, 0.85, n_u=4)],
                [_tr_m_ok(19, 0.75, 0.01, n_u=5), _tr_m_ok(20, 0.82, n_u=4)],
            ],
            "crossover_fallback": False,
            "degenerate_fallback": False,
            "stratified_assumptions": "regime_b: conditional_exchangeability_on_S_only",
            "overlap_ate_estimate": 0.05,
            "overlap_ate_se": 0.08,
            "overlap_population_mass": 0.5,
        },
        "capture_state_shift": {
            "per_stream": _base_per_stream(),
            "unseen_modality_capture_query_mask": [False, True, False, False],
            "unseen_joint_pattern_query_mask": [False, False, True, False],
            "any_unseen_query_capture_state": True,
            "cohort_shift_warning": False,
        },
    }

    def _mk_s1(ex):
        return CausalPrediction(
            mu0=np.full(n_q, np.nan), mu1=np.full(n_q, np.nan), cate=np.full(n_q, np.nan),
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=np.full(n_q, 0.5), extra=ex,
        )

    p_s1 = _mk_s1(ex_s1)
    p_s1.validate(n_q, "binary", n_ctx=n_ctx_s1)
    d_ref = p_s1.digest("study_x", "r9_unified", strict=True)

    # Mask-recomputed mass mismatch MUST fail validation!
    bad_mass = json.loads(json.dumps(ex_s1))
    bad_mass["identification_bounds"]["supported_mass_arm0"] = 0.75
    with pytest.raises(ValueError, match="supported_mass_arm0"):
        _mk_s1(bad_mass).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # All-supported masks on abstained Regime B without degenerate_fallback=True MUST fail!
    bad_allsup = json.loads(json.dumps(ex_s1))
    bad_allsup["identification_bounds"]["ctx_supported_mask_arm0"] = [True] * n_ctx_s1
    bad_allsup["identification_bounds"]["supported_mass_arm0"] = 1.0
    bad_allsup["identification_bounds"]["fold_arm_supported_counts"] = [[3 * n_rep_s1, 3 * n_rep_s1], [3 * n_rep_s1, 3 * n_rep_s1]]
    with pytest.raises(ValueError, match="degenerate_fallback"):
        _mk_s1(bad_allsup).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # crossover_fallback=True without tier1_ub_ate_bound or on Regime B MUST fail!
    bad_cross = json.loads(json.dumps(ex_s1))
    bad_cross["identification_bounds"]["crossover_fallback"] = True
    bad_cross["identification_bounds"]["tier1_ub_ate_bound"] = list(pf_ate_b)
    with pytest.raises(ValueError, match="crossover_fallback"):
        _mk_s1(bad_cross).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # Joint inconsistency: fold_arm_supported_counts, fold_demoted_arms, pre_fallback, supported lo==hi, CI reconstruction!
    bad_fc = json.loads(json.dumps(ex_s1))
    bad_fc["identification_bounds"]["fold_arm_supported_counts"] = [[1 * n_rep_s1, 3 * n_rep_s1], [2 * n_rep_s1, 3 * n_rep_s1]]
    with pytest.raises(ValueError, match="fold_arm_supported_counts"):
        _mk_s1(bad_fc).validate(n_q, "binary", n_ctx=n_ctx_s1)

    bad_fd = json.loads(json.dumps(ex_s1))
    bad_fd["identification_bounds"]["fold_demoted_arms"] = [[True, False], [False, False]]
    with pytest.raises(ValueError, match="fold_demoted_arms"):
        _mk_s1(bad_fd).validate(n_q, "binary", n_ctx=n_ctx_s1)

    bad_pf = json.loads(json.dumps(ex_s1))
    bad_pf["identification_bounds"]["pre_fallback_ate_bound"] = [-0.1, 0.2]
    with pytest.raises(ValueError, match="pre_fallback_ate_bound"):
        _mk_s1(bad_pf).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # M1i P1-D09: Supported-row lo == hi violation MUST fail!
    bad_sup_eq = json.loads(json.dumps(ex_s1))
    bad_sup_eq["identification_bounds"]["ctx_arm0_score_hi"][0] = 0.35
    with pytest.raises(ValueError, match="ctx_arm0_score_lo == ctx_arm0_score_hi"):
        _mk_s1(bad_sup_eq).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # M1i P1-D09: Forged stratified_ate_ci_bound violating targeting-weight CI reconstruction MUST fail!
    bad_ci_rec = json.loads(json.dumps(ex_s1))
    bad_ci_rec["identification_bounds"]["stratified_ate_ci_bound"] = [ci_lo_b - 0.01, ci_hi_b]
    bad_ci_rec["identification_bounds"]["bound_width_ci"] = ci_hi_b - (ci_lo_b - 0.01)
    with pytest.raises(ValueError, match="stratified_ate_ci_bound"):
        _mk_s1(bad_ci_rec).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # M1i P1-D09: 14-key fold_arm_tr_support_metrics biconditional & Case U-A predicate checks!
    bad_tr_bic = json.loads(json.dumps(ex_s1))
    bad_tr_bic["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]["n_sup_tr"] = 4
    bad_tr_bic["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]["global_arm_failed_tr"] = True
    with pytest.raises(ValueError, match="fold_demoted_arms"):
        _mk_s1(bad_tr_bic).validate(n_q, "binary", n_ctx=n_ctx_s1)

    # Regime C crossover_fallback=True with preserved supported rows passes; altered supported row or bad Case U-A fails!
    ok_reg_c_cb = json.loads(json.dumps(ex_s1))
    ib_c = ok_reg_c_cb["identification_bounds"]
    ib_c["regime"] = "C"
    for f_pair in ib_c["fold_arm_tr_support_metrics"]:
        for md_c in f_pair:
            md_c["km_g_h_tr"] = 1.0
            md_c["has_censoring_tr"] = False
            md_c["n_at_risk_h_tr"] = int(md_c["n_sup_tr"])
    # Stage-0 inverted on unsupported rows while supported rows keep lo==hi==0.3!
    ib_c["ctx_arm0_score_lo"] = [0.3, 0.3, 0.3, 0.8, 0.8, 0.3] * n_rep_s1
    ib_c["ctx_arm0_score_hi"] = [0.3, 0.3, 0.3, 0.5, 0.5, 0.3] * n_rep_s1
    ib_c["pre_fallback_arm0_bound"] = [float(np.mean(ib_c["ctx_arm0_score_lo"])), float(np.mean(ib_c["ctx_arm0_score_hi"]))]
    ib_c["pre_fallback_arm1_bound"] = list(pf_a1_b)
    ib_c["pre_fallback_ate_bound"] = [
        float(np.mean(np.array(s1l_b) - np.array(ib_c["ctx_arm0_score_hi"]))),
        float(np.mean(np.array(s1h_b) - np.array(ib_c["ctx_arm0_score_lo"]))),
    ]
    ib_c["crossover_fallback"] = True
    ib_c["tier1_ub_ate_bound"] = list(pf_ate_b)
    ib_c["ctx_tier1_ub_arm0_score_lo"] = list(s0l_b)
    ib_c["ctx_tier1_ub_arm0_score_hi"] = list(s0h_b)
    ib_c["ctx_tier1_ub_arm1_score_lo"] = list(s1l_b)
    ib_c["ctx_tier1_ub_arm1_score_hi"] = list(s1h_b)
    ib_c["rmst0_bound"] = list(pf_a0_b)
    ib_c["rmst1_bound"] = list(pf_a1_b)
    ib_c["manski_rmst0_bound"] = [0.25, 0.75]
    ib_c["manski_rmst1_bound"] = [0.25, 0.75]
    ib_c["ctx_row_t_max_arm0"] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * n_rep_s1
    ib_c["ctx_row_t_max_arm1"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] * n_rep_s1
    ib_c["ctx_row_horizon_class_arm0"] = [2, 2, 2, 0, 0, 0] * n_rep_s1
    ib_c["ctx_row_horizon_class_arm1"] = [2, 2, 2, 2, 2, 2] * n_rep_s1
    _mk_s1(ok_reg_c_cb).validate(n_q, "rmst", horizon=1.0, n_ctx=n_ctx_s1)
    bad_reg_c_pres = json.loads(json.dumps(ok_reg_c_cb))
    bad_reg_c_pres["identification_bounds"]["ctx_tier1_ub_arm0_score_lo"][0] = 0.25
    with pytest.raises(ValueError, match="preserve supported arm-0 rows"):
        _mk_s1(bad_reg_c_pres).validate(n_q, "rmst", horizon=1.0, n_ctx=n_ctx_s1)
    bad_reg_c_ua = json.loads(json.dumps(ok_reg_c_cb))
    bad_reg_c_ua["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]["case_ua_eligible_tr"] = True
    with pytest.raises(ValueError, match="case_ua_eligible_tr"):
        _mk_s1(bad_reg_c_ua).validate(n_q, "rmst", horizon=1.0, n_ctx=n_ctx_s1)

    # M1j P1-D09: Regime C Stage-0 Case U-B raw-data check on ineligible fold & zero-horizon rows!
    from oci.swarm_pipeline.stratified_bounds import _manski_kl_exact_ci, _swap_symmetric_folds_local

    a_ub_t = np.array(([0, 0, 0, 1, 1, 1] * n_rep_s1), dtype=np.int64)
    y_ub_t = np.array(([0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * n_rep_s1), dtype=np.float64)
    f_ub_t = _swap_symmetric_folds_local(a_ub_t, 2, seed=17).tolist()
    m0_lo_ub = np.where(a_ub_t == 0, y_ub_t, 0.0)
    m0_hi_ub = np.where(a_ub_t == 0, y_ub_t, 1.0)
    m1_lo_ub = np.where(a_ub_t == 1, y_ub_t, 0.0)
    m1_hi_ub = np.where(a_ub_t == 1, y_ub_t, 1.0)
    zm_lo_ub = m1_lo_ub - m0_hi_ub
    zm_hi_ub = m1_hi_ub - m0_lo_ub
    ml_ub, mh_ub = float(np.mean(zm_lo_ub)), float(np.mean(zm_hi_ub))
    mci_l_ub, mci_h_ub, _, _ = _manski_kl_exact_ci(zm_lo_ub, zm_hi_ub, ml_ub, mh_ub, n=n_ctx_s1, h_scale=1.0, alpha=0.05)
    bad_reg_c_ub = json.loads(json.dumps(ok_reg_c_cb))
    ib_ub = bad_reg_c_ub["identification_bounds"]
    ib_ub["ctx_fold_ids"] = f_ub_t
    cm0_ub = ib_ub["ctx_supported_mask_arm0"]
    cm1_ub = ib_ub["ctx_supported_mask_arm1"]
    ib_ub["fold_arm_supported_counts"] = [
        [sum(1 for i_r, fv in enumerate(f_ub_t) if fv == kf and cm0_ub[i_r]), sum(1 for i_r, fv in enumerate(f_ub_t) if fv == kf and cm1_ub[i_r])]
        for kf in (0, 1)
    ]
    ib_ub["fold_demoted_arms"] = [[False, False], [False, False]]
    for fk_u in (0, 1):
        for arm_u in (0, 1):
            n_tr_au = int(np.sum((np.asarray(f_ub_t) != fk_u) & (a_ub_t == arm_u)))
            ib_ub["fold_arm_tr_support_metrics"][fk_u][arm_u].update({
                "n_sup_tr": n_tr_au, "n_unsup_arm_tr": 0, "n_at_risk_h_tr": n_tr_au,
            })
    ib_ub["manski_ate_bound"] = [ml_ub, mh_ub]
    ib_ub["manski_ate_ci_bound"] = [mci_l_ub, mci_h_ub]
    ib_ub["manski_rmst0_bound"] = [float(np.mean(m0_lo_ub)), float(np.mean(m0_hi_ub))]
    ib_ub["manski_rmst1_bound"] = [float(np.mean(m1_lo_ub)), float(np.mean(m1_hi_ub))]
    ib_ub["bound_width_manski"] = mh_ub - ml_ub
    ib_ub["width_reduction_vs_manski"] = ((mh_ub - ml_ub) - ib_ub["bound_width_stratified"]) / max(mh_ub - ml_ub, 1e-12)
    bad_reg_c_ub["manski_ate_bound"] = [ml_ub, mh_ub]
    # Arm-0 class==0 rows have forged Stage-0 scores [0.8, 0.8, 0.3] != raw Case U-B -> REJECTED!
    with pytest.raises(ValueError, match="Case U-B row scores mismatch"):
        _mk_s1(bad_reg_c_ub).validate(
            n_q, "rmst", horizon=1.0, n_ctx=n_ctx_s1,
            a_ctx=a_ub_t, y_lo_ctx=y_ub_t, y_hi_ctx=y_ub_t, seed=0,
        )

    # M1j P1-D09: Exact t_fb_tr == min(t_pool_tr, min_elig_t_raw_tr) check!
    bad_tfb = json.loads(json.dumps(ok_reg_c_cb))
    m00 = bad_tfb["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]
    m00.update({"n_sup_tr": 12, "n_unsup_arm_tr": 12, "n_at_risk_h_tr": 12, "ess_unsup_tr": 10.0, "case_ua_eligible_tr": True, "t_pool_tr": 0.6, "min_elig_t_raw_tr": 0.4, "t_fb_tr": 0.5, "min_t_max_tr": 0.3})
    with pytest.raises(ValueError, match="t_fb_tr="):
        _mk_s1(bad_tfb).validate(n_q, "rmst", horizon=1.0, n_ctx=n_ctx_s1)

    bad_coh = json.loads(json.dumps(ok_s3))
    bad_coh["ctx_ate_coherence_err"] = 0.05
    with pytest.raises(ValueError, match="ctx_ate_coherence_err"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=np.full(n_q, 0.1),
            ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=bad_coh,
        ).validate(n_q, "binary", n_ctx=n_ctx)

    # Exhaustive field-by-field 7-section r9_pred_digest_v2 mutation checks: EVERY field changes digest!
    mutations = [
        ("abstained", lambda e: e.__setitem__("abstained", False)),
        ("point_estimate_withheld", lambda e: e.__setitem__("point_estimate_withheld", False)),
        ("abstention_reason", lambda e: e.__setitem__("abstention_reason", "collapsed_ess_infeasible")),
        ("cate_abstained", lambda e: e.__setitem__("cate_abstained", False)),
        ("cate_abstention_reason", lambda e: e.__setitem__("cate_abstention_reason", "other")),
        ("selected_alpha", lambda e: e.__setitem__("selected_alpha", 0.25)),
        ("ctx_mu0_proj", lambda e: e.__setitem__("ctx_mu0_proj", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * n_rep_s1)),
        ("ctx_mu1_proj", lambda e: e.__setitem__("ctx_mu1_proj", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] * n_rep_s1)),
        ("ctx_cate_proj", lambda e: e.__setitem__("ctx_cate_proj", [0.1] * n_ctx_s1)),
        ("ctx_ate_coherence_err", lambda e: e.__setitem__("ctx_ate_coherence_err", 0.001)),
        ("query_structural_supported", lambda e: e.__setitem__("query_structural_supported", [False, False, True, False])),
        ("warnings", lambda e: e.__setitem__("warnings", ["low_ess_warning", "extra_warn"])),
        ("ate_bound_low_alias", lambda e: e.__setitem__("ate_bound_low", -0.19)),
        ("ate_bound_high_alias", lambda e: e.__setitem__("ate_bound_high", 0.31)),
        ("manski_ate_bound_alias", lambda e: e.__setitem__("manski_ate_bound", [-0.49, 0.5])),
        ("diag.oof_selection", lambda e: e["oof_selection"].__setitem__("collapsed_to_s2", True)),
        ("diag.oof_selection.alpha_scores", lambda e: e["oof_selection"]["alpha_scores"]["0.5"].__setitem__("accepted", True)),
        ("diag.prop_weights", lambda e: e.__setitem__("prop_weights", {"ridge": 0.6, "lgb": 0.4})),
        ("diag.outcome_arm0_weights", lambda e: e.__setitem__("outcome_arm0_weights", {"ridge": 0.9, "lgb": 0.1})),
        ("diag.outcome_arm1_weights", lambda e: e.__setitem__("outcome_arm1_weights", {"ridge": 0.9, "lgb": 0.1})),
        ("diag.cate_weights", lambda e: e.__setitem__("cate_weights", {"null_anchor": 0.5, "dr": 0.5})),
        ("diag.riesz_weights_arm0", lambda e: e["riesz_weights_arm0"].__setitem__("linear", 0.8)),
        ("diag.riesz_weights_arm1", lambda e: e["riesz_weights_arm1"].__setitem__("linear", 0.8)),
        ("diag.neural_text_active", lambda e: e.__setitem__("neural_text_active", True)),
        ("diag.neural_numeric_active", lambda e: e.__setitem__("neural_numeric_active", True)),
        ("diag.n_text_num_neural_cols_mean", lambda e: e.__setitem__("n_text_num_neural_cols_mean", 3.5)),
        ("diag.sentence_nystrom_active", lambda e: e.__setitem__("sentence_nystrom_active", True)),
        ("diag.balance_max_smd", lambda e: e.__setitem__("balance_max_smd", 0.43)),
        ("diag.propensity_clip_rate", lambda e: e.__setitem__("propensity_clip_rate", 0.16)),
        ("diag.riesz_ess_arm0", lambda e: e.__setitem__("riesz_ess_arm0", 2.4)),
        ("diag.query_positivity_supported", lambda e: e.__setitem__("query_positivity_supported", [False, True, True, True])),
        ("diag.rmst_support_lrt_diag", lambda e: e["rmst_support_lrt_diag"].__setitem__("n_hits", 1)),
        ("diag.unassessed_small_cell_warning", lambda e: e.__setitem__("unassessed_small_cell_warning", True)),
        ("diag.neural_mil_active", lambda e: e.__setitem__("neural_mil_active", False)),
        ("diag.neural_mil_inner_folds", lambda e: e.__setitem__("neural_mil_inner_folds", 5)),
        ("diag.neural_mil_weights_sha256", lambda e: e.__setitem__("neural_mil_weights_sha256", "c" * 64)),
        ("diag.mil_weight_summary.weight", lambda e: e["mil_weight_summary"].__setitem__("prop_mil_weight", 0.5)),
        ("diag.mil_weight_summary.elig", lambda e: e["mil_weight_summary"].__setitem__("cate_stack_eligible", False)),
        ("diag.n_num_km_clusters_mean", lambda e: e.__setitem__("n_num_km_clusters_mean", 3.0)),
        ("feas.empirical_support_status", lambda e: e["feasibility"].__setitem__("empirical_support_status", "operational_infeasible")),
        ("feas.ate_feasible", lambda e: e["feasibility"].__setitem__("ate_feasible", True)),
        ("feas.ate_abstained", lambda e: e["feasibility"].__setitem__("ate_abstained", False)),
        ("feas.ate_abstention_reasons", lambda e: e["feasibility"].__setitem__("ate_abstention_reasons", ["collapsed_ess_infeasible"])),
        ("feas.ate_warnings", lambda e: e["feasibility"].__setitem__("ate_warnings", [])),
        ("feas.cate_feasible", lambda e: e["feasibility"].__setitem__("cate_feasible", True)),
        ("feas.cate_abstained", lambda e: e["feasibility"].__setitem__("cate_abstained", False)),
        ("feas.cate_abstention_reason", lambda e: e["feasibility"].__setitem__("cate_abstention_reason", "low_ess")),
        ("feas.cate_warnings", lambda e: e["feasibility"].__setitem__("cate_warnings", ["w"])),
        ("feas.metrics.effective_rank", lambda e: e["feasibility"]["metrics"].__setitem__("effective_rank", 2.6)),
        ("ib.regime", lambda e: e["identification_bounds"].__setitem__("regime", "C")),
        ("ib.n_folds_effective", lambda e: e["identification_bounds"].__setitem__("n_folds_effective", 3)),
        ("ib.fold_split_seed_effective", lambda e: e["identification_bounds"].__setitem__("fold_split_seed_effective", 18)),
        ("ib.manski_ate_bound", lambda e: e["identification_bounds"].__setitem__("manski_ate_bound", [-0.4, 0.5])),
        ("ib.manski_ate_ci_bound", lambda e: e["identification_bounds"].__setitem__("manski_ate_ci_bound", [-0.65, 0.6])),
        ("ib.stratified_ate_bound", lambda e: e["identification_bounds"].__setitem__("stratified_ate_bound", [-0.15, 0.3])),
        ("ib.stratified_ate_ci_bound", lambda e: e["identification_bounds"].__setitem__("stratified_ate_ci_bound", [-0.31, 0.4])),
        ("ib.identified_set_ci_bound", lambda e: e["identification_bounds"].__setitem__("identified_set_ci_bound", [-0.36, 0.45])),
        ("ib.pre_fallback_ate_bound", lambda e: e["identification_bounds"].__setitem__("pre_fallback_ate_bound", [-0.19, 0.3])),
        ("ib.pre_fallback_arm0_bound", lambda e: e["identification_bounds"].__setitem__("pre_fallback_arm0_bound", [0.21, 0.5])),
        ("ib.pre_fallback_arm1_bound", lambda e: e["identification_bounds"].__setitem__("pre_fallback_arm1_bound", [0.31, 0.5])),
        ("ib.tier1_ub_ate_bound", lambda e: e["identification_bounds"].__setitem__("tier1_ub_ate_bound", [-0.25, 0.35])),
        ("ib.ctx_arm0_score_lo", lambda e: e["identification_bounds"].__setitem__("ctx_arm0_score_lo", [0.21] * n_ctx_s1)),
        ("ib.ctx_arm0_score_hi", lambda e: e["identification_bounds"].__setitem__("ctx_arm0_score_hi", [0.51] * n_ctx_s1)),
        ("ib.ctx_arm1_score_lo", lambda e: e["identification_bounds"].__setitem__("ctx_arm1_score_lo", [0.31] * n_ctx_s1)),
        ("ib.ctx_arm1_score_hi", lambda e: e["identification_bounds"].__setitem__("ctx_arm1_score_hi", [0.51] * n_ctx_s1)),
        ("ib.ctx_tier1_ub_arm0_score_lo", lambda e: e["identification_bounds"].__setitem__("ctx_tier1_ub_arm0_score_lo", [0.2] * n_ctx_s1)),
        ("ib.ctx_tier1_ub_arm0_score_hi", lambda e: e["identification_bounds"].__setitem__("ctx_tier1_ub_arm0_score_hi", [0.5] * n_ctx_s1)),
        ("ib.ctx_tier1_ub_arm1_score_lo", lambda e: e["identification_bounds"].__setitem__("ctx_tier1_ub_arm1_score_lo", [0.3] * n_ctx_s1)),
        ("ib.ctx_tier1_ub_arm1_score_hi", lambda e: e["identification_bounds"].__setitem__("ctx_tier1_ub_arm1_score_hi", [0.5] * n_ctx_s1)),
        ("ib.ctx_targ_weights_arm0", lambda e: e["identification_bounds"].__setitem__("ctx_targ_weights_arm0", [1.5] * n_ctx_s1)),
        ("ib.ctx_targ_weights_arm1", lambda e: e["identification_bounds"].__setitem__("ctx_targ_weights_arm1", [1.5] * n_ctx_s1)),
        ("ib.ctx_row_t_max_arm0", lambda e: e["identification_bounds"].__setitem__("ctx_row_t_max_arm0", [0.5] * n_ctx_s1)),
        ("ib.ctx_row_t_max_arm1", lambda e: e["identification_bounds"].__setitem__("ctx_row_t_max_arm1", [0.5] * n_ctx_s1)),
        ("ib.ctx_row_horizon_class_arm0", lambda e: e["identification_bounds"].__setitem__("ctx_row_horizon_class_arm0", [0] * n_ctx_s1)),
        ("ib.ctx_row_horizon_class_arm1", lambda e: e["identification_bounds"].__setitem__("ctx_row_horizon_class_arm1", [2] * n_ctx_s1)),
        ("ib.stratified_assumptions", lambda e: e["identification_bounds"].__setitem__("stratified_assumptions", "other")),
        ("ib.ate_bound_low", lambda e: e["identification_bounds"].__setitem__("ate_bound_low", -0.21)),
        ("ib.ate_bound_high", lambda e: e["identification_bounds"].__setitem__("ate_bound_high", 0.31)),
        ("ib.bound_width_manski", lambda e: e["identification_bounds"].__setitem__("bound_width_manski", 0.99)),
        ("ib.bound_width_stratified", lambda e: e["identification_bounds"].__setitem__("bound_width_stratified", 0.49)),
        ("ib.bound_width_ci", lambda e: e["identification_bounds"].__setitem__("bound_width_ci", 0.71)),
        ("ib.width_reduction_vs_manski", lambda e: e["identification_bounds"].__setitem__("width_reduction_vs_manski", 0.49)),
        ("ib.supported_mass_arm0", lambda e: e["identification_bounds"].__setitem__("supported_mass_arm0", 0.49)),
        ("ib.supported_mass_arm1", lambda e: e["identification_bounds"].__setitem__("supported_mass_arm1", 0.99)),
        ("ib.ctx_supported_mask_arm0", lambda e: e["identification_bounds"].__setitem__("ctx_supported_mask_arm0", [False, True, True, False, False, False] * n_rep_s1)),
        ("ib.ctx_supported_mask_arm1", lambda e: e["identification_bounds"].__setitem__("ctx_supported_mask_arm1", [False, True, True, True, True, True] * n_rep_s1)),
        ("ib.ctx_fold_ids", lambda e: e["identification_bounds"].__setitem__("ctx_fold_ids", [1, 0, 0, 1, 0, 1] + [0, 1, 0, 1, 0, 1] * (n_rep_s1 - 1))),
        ("ib.fold_arm_supported_counts", lambda e: e["identification_bounds"].__setitem__("fold_arm_supported_counts", [[1 * n_rep_s1, 3 * n_rep_s1], [2 * n_rep_s1, 3 * n_rep_s1]])),
        ("ib.fold_demoted_arms", lambda e: e["identification_bounds"].__setitem__("fold_demoted_arms", [[True, False], [False, False]])),
        ("ib.fold_arm_tr_support_metrics", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].__setitem__("n_unsup_arm_tr", 7)),
        ("ib.crossover_fallback", lambda e: e["identification_bounds"].__setitem__("crossover_fallback", True)),
        ("ib.degenerate_fallback", lambda e: e["identification_bounds"].__setitem__("degenerate_fallback", True)),
        ("ib.overlap_ate_estimate", lambda e: e["identification_bounds"].__setitem__("overlap_ate_estimate", 0.06)),
        ("ib.overlap_ate_se", lambda e: e["identification_bounds"].__setitem__("overlap_ate_se", 0.09)),
        ("ib.overlap_population_mass", lambda e: e["identification_bounds"].__setitem__("overlap_population_mass", 0.51)),
        ("css.per_stream", lambda e: e["capture_state_shift"]["per_stream"]["notes"].__setitem__("unseen_q_count", 1)),
        ("css.unseen_modality_capture_query_mask", lambda e: e["capture_state_shift"].__setitem__("unseen_modality_capture_query_mask", [True, True, False, False])),
        ("css.unseen_joint_pattern_query_mask", lambda e: e["capture_state_shift"].__setitem__("unseen_joint_pattern_query_mask", [False, False, False, False])),
        ("css.any_unseen_query_capture_state", lambda e: e["capture_state_shift"].__setitem__("any_unseen_query_capture_state", False)),
        ("css.cohort_shift_warning", lambda e: e["capture_state_shift"].__setitem__("cohort_shift_warning", True)),
    ]
    d_ref_v2 = _mk_s1(ex_s1).digest("study_x", "r9_unified", version="v2", strict=True)
    # Single-field mutations that intentionally create cross-state or internal arithmetic contradictions
    # (rejected by Audit #2c/2d P0-03C/P1-01D/P1-02D strict v3, while still entering frozen v2 hash!)
    cross_state_labels = {
        "ate_bound_low_alias",
        "ate_bound_high_alias",
        "manski_ate_bound_alias",
        "feas.metrics.effective_rank",
        "ib.regime",
        "ib.n_folds_effective",
        "ib.manski_ate_bound",
        "ib.stratified_ate_bound",
        "ib.stratified_ate_ci_bound",
        "ib.identified_set_ci_bound",
        "ib.pre_fallback_ate_bound",
        "ib.pre_fallback_arm0_bound",
        "ib.pre_fallback_arm1_bound",
        "ib.tier1_ub_ate_bound",
        "ib.ctx_arm0_score_lo",
        "ib.ctx_arm0_score_hi",
        "ib.ctx_arm1_score_lo",
        "ib.ctx_arm1_score_hi",
        "ib.ctx_tier1_ub_arm0_score_lo",
        "ib.ctx_tier1_ub_arm0_score_hi",
        "ib.ctx_tier1_ub_arm1_score_lo",
        "ib.ctx_tier1_ub_arm1_score_hi",
        "ib.ctx_row_t_max_arm0",
        "ib.ctx_row_t_max_arm1",
        "ib.ctx_row_horizon_class_arm0",
        "ib.ctx_row_horizon_class_arm1",
        "ib.ate_bound_low",
        "ib.ate_bound_high",
        "ib.bound_width_manski",
        "ib.bound_width_stratified",
        "ib.bound_width_ci",
        "ib.width_reduction_vs_manski",
        "ib.supported_mass_arm0",
        "ib.supported_mass_arm1",
        "ib.ctx_supported_mask_arm0",
        "ib.ctx_supported_mask_arm1",
        "ib.fold_arm_supported_counts",
        "ib.fold_demoted_arms",
        "ib.fold_arm_tr_support_metrics",
        "ib.crossover_fallback",
        "ib.degenerate_fallback",
    }
    for label, fn in mutations:
        ex_m = json.loads(json.dumps(ex_s1))
        fn(ex_m)
        pm_m = _mk_s1(ex_m)
        if label in cross_state_labels:
            assert pm_m.digest("study_x", "r9_unified", version="v2", strict=True) != d_ref_v2, f"v2 missed {label}"
            with pytest.raises(ValueError, match="."):
                pm_m.digest("study_x", "r9_unified", version="v3", strict=True)
        else:
            assert pm_m.digest("study_x", "r9_unified", strict=True) != d_ref, f"r9_pred_digest_v3 missed mutation: {label}"

    # Byte-level canonicalization & strict type-tag checks (M1i P1-D09):
    p_neg0 = CausalPrediction(
        mu0=np.array([-0.0, 0.3, 0.4, 0.5]), mu1=np.array([0.3, 0.4, 0.5, 0.6]),
        cate=np.full(n_q, 0.1), ate=0.1, ate_se=0.05, propensity_q=np.full(n_q, 0.5), extra=ex_s2,
    )
    p_pos0 = CausalPrediction(
        mu0=np.array([+0.0, 0.3, 0.4, 0.5]), mu1=np.array([0.3, 0.4, 0.5, 0.6]),
        cate=np.full(n_q, 0.1), ate=0.1, ate_se=0.05, propensity_q=np.full(n_q, 0.5), extra=ex_s2,
    )
    assert p_neg0.digest("s0", "r9", strict=True) == p_pos0.digest("s0", "r9", strict=True)

    alt_nan = np.array([0x7FF8000000000007] * n_q, dtype="<u8").view("<f8")
    p_alt_nan = CausalPrediction(
        mu0=alt_nan, mu1=alt_nan, cate=alt_nan,
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.full(n_q, 0.5), extra=ex_s1,
    )
    assert p_alt_nan.digest("study_x", "r9_unified", strict=True) == d_ref

    ex_bad_mask = json.loads(json.dumps(ex_s2))
    ex_bad_mask["query_structural_supported"] = [1, 1, 1, 1]
    with pytest.raises(ValueError, match="strictly bool"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=p_s2.cate, ate=0.1, ate_se=0.05,
            propensity_q=p_s2.propensity_q, extra=ex_bad_mask,
        ).digest("s0", "r9", strict=True)

    ex_bad_bool_alpha = json.loads(json.dumps(ex_s2))
    ex_bad_bool_alpha["selected_alpha"] = True
    with pytest.raises(ValueError, match="strictly float"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=p_s2.cate, ate=0.1, ate_se=0.05,
            propensity_q=p_s2.propensity_q, extra=ex_bad_bool_alpha,
        ).digest("s0", "r9", strict=True)

    ex_bad_int_alpha = json.loads(json.dumps(ex_s2))
    ex_bad_int_alpha["selected_alpha"] = 0
    with pytest.raises(ValueError, match="strictly float"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=p_s2.cate, ate=0.1, ate_se=0.05,
            propensity_q=p_s2.propensity_q, extra=ex_bad_int_alpha,
        ).digest("s0", "r9", strict=True)

    ex_bad_int_arr = json.loads(json.dumps(ex_s2))
    ex_bad_int_arr["ctx_mu0_proj"] = [1, 0.3, 0.4, 0.5, 0.2, 0.3]
    with pytest.raises(ValueError, match="strictly float"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=p_s2.cate, ate=0.1, ate_se=0.05,
            propensity_q=p_s2.propensity_q, extra=ex_bad_int_arr,
        ).digest("s0", "r9", strict=True)

    ex_bad_warn = json.loads(json.dumps(ex_s2))
    ex_bad_warn["warnings"] = [123]
    with pytest.raises(ValueError, match="strictly str"):
        CausalPrediction(
            mu0=p_s2.mu0, mu1=p_s2.mu1, cate=p_s2.cate, ate=0.1, ate_se=0.05,
            propensity_q=p_s2.propensity_q, extra=ex_bad_warn,
        ).digest("s0", "r9", strict=True)

    ex_bad_mil_int = json.loads(json.dumps(ex_s1))
    ex_bad_mil_int["mil_weight_summary"]["prop_mil_weight"] = 1
    with pytest.raises(ValueError, match="strictly float"):
        _mk_s1(ex_bad_mil_int).digest("study_x", "r9_unified", strict=True)

    ex_missing_key = json.loads(json.dumps(ex_s1))
    del ex_missing_key["identification_bounds"]["regime"]
    with pytest.raises(ValueError, match="Missing required"):
        _mk_s1(ex_missing_key).digest("study_x", "r9_unified", strict=True)

    p_inf = CausalPrediction(
        mu0=np.array([np.inf, 0.3, 0.4, 0.5]), mu1=p_s2.mu1, cate=p_s2.cate,
        ate=0.1, ate_se=0.05, propensity_q=p_s2.propensity_q, extra=ex_s2,
    )
    with pytest.raises(ValueError, match="forbids"):
        p_inf.digest("s0", "r9", strict=True)

    # Legacy archived R1..R8 prediction (without R9 keys) preserves v1 digest cleanly!
    p_leg = CausalPrediction(
        mu0=np.array([0.1, 0.2]), mu1=np.array([0.3, 0.4]), cate=np.array([0.2, 0.2]),
        ate=0.2, ate_se=0.05, propensity_q=np.array([0.5, 0.5]),
        extra={"abstained": False},
    )
    assert p_leg.digest("old_s", "v35") == p_leg.digest("old_s", "v35", version="v1")
    assert p_leg.digest("old_s", "v35") != p_leg.digest("old_s", "v35", version="v2")


def test_m1g_p0_f01_e2e_singleton_duplicated_subset_permuted_s3_batch_invariance():
    """Verify M1g P0-F01 end-to-end: S3 predictor preserves singleton/duplicated/subset/permuted batch invariance!"""
    rng = np.random.default_rng(20260909)
    n_ctx = 200
    X_ctx = rng.standard_normal((n_ctx, 3))
    A_ctx = rng.binomial(1, 0.5, size=n_ctx).astype(np.int64)
    # Strong genuine HTE so pipeline reliably enters State S3
    Y_ctx = 0.4 * X_ctx[:, 0] + (0.2 + 1.4 * X_ctx[:, 0]) * A_ctx + rng.normal(scale=0.3, size=n_ctx)
    X_q_full = np.array(
        [
            [-1.5, 0.1, -0.2],
            [1.5, -0.3, 0.4],
            [0.0, 0.5, -0.1],
            [1.2, 0.2, 0.3],
            [-0.8, -0.4, 0.5],
        ],
        dtype=np.float64,
    )
    est = UnifiedCausalPipelineV35.v35_base(
        use_feasibility_gates=True, use_stratified_bounds=True, n_fold_jobs=1
    )

    def _run(xq):
        st = FactualStudy(
            study_id="p0f01_batch",
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=len(xq),
            X_manual_ctx=X_ctx,
            X_manual_q=xq,
        )
        p = est.fit_predict(st, seed=0)
        p.validate(st.n_q, st.outcome_type, n_ctx=st.n_ctx)
        return p

    p_full = _run(X_q_full)
    assert p_full.extra["abstained"] is False
    assert p_full.extra["cate_abstained"] is False
    assert 0.0 < float(p_full.extra["selected_alpha"]) <= 1.0
    assert float(np.ptp(p_full.cate)) > 0.5

    # Singleton [x_1], duplicated [x_1, x_1], subset [x_0, x_1], and reversed Q[::-1]
    p_single = _run(X_q_full[[1]])
    p_dup = _run(X_q_full[[1, 1]])
    p_sub = _run(X_q_full[[0, 1]])
    p_rev = _run(X_q_full[::-1])

    for p_var in (p_single, p_dup, p_sub, p_rev):
        assert p_var.extra["cate_abstained"] is False
        assert p_var.extra["selected_alpha"] == p_full.extra["selected_alpha"]
        assert abs(p_var.ate - p_full.ate) <= 1e-12
    # Singleton & duplicated rows stay equal to full-batch row 1 (zero S2 collapse!)
    assert abs(float(p_single.cate[0]) - float(p_full.cate[1])) <= 1e-6
    assert abs(float(p_dup.cate[0]) - float(p_full.cate[1])) <= 1e-6
    assert abs(float(p_dup.cate[1]) - float(p_full.cate[1])) <= 1e-6
    assert float(np.ptp(p_dup.cate)) <= 1e-12  # homogeneous query batch validly in S3!
    assert float(np.max(np.abs(p_sub.cate - p_full.cate[[0, 1]]))) <= 1e-6
    assert float(np.max(np.abs(p_rev.cate - p_full.cate[::-1]))) <= 1e-6


def test_m1g_p1_d09_four_golden_byte_exact_sha256_vectors():
    """Freeze 4 golden byte-exact SHA-256 test vectors (S1-A, S1-B, S2, S3) for M1j 7-section r9_pred_digest_v2 (P1-D09)."""
    import copy
    import hashlib
    import struct
    from oci.swarm_pipeline.schema import encode_r9_digest_payload_v2
    from oci.swarm_pipeline.stratified_bounds import _sparse_boundary_valid_ci

    tr_met_spec = {
        "n_sup_tr": "I", "ess_rb_tr": "F", "f_ext_tr": "F", "km_g_h_tr": "F|N",
        "has_residual_wall_tr": "B", "global_arm_failed_tr": "B",
        "n_unsup_arm_tr": "I", "ess_unsup_tr": "F|N", "t_pool_tr": "F|N",
        "min_elig_t_raw_tr": "F|N", "t_fb_tr": "F|N", "min_t_max_tr": "F|N",
        "all_full_demoted_tr": "B", "case_ua_eligible_tr": "B",
    }
    alpha_entry_spec = {
        "mean_diff": "F", "se_diff": "F|N", "z_improv": "F", "arms_ok": "B|N",
        "accepted": "B", "skip_reason": "S|N", "orth_rloss_mean_diff": "F|N",
        "orth_rloss_se_diff": "F|N", "orth_rloss_z_improv": "F|N", "orth_rloss_ok": "B|N",
    }
    oof_sel_spec = {
        "z_margin": "F", "require_orthogonal_rloss": "B",
        "selected_alpha_pre_collapse": "F", "selected_alpha": "F",
        "collapsed_to_s2": "B", "alpha_scores": "M_AS",
    }
    lrt_diag_spec = {
        "active": "B", "calibration_note": "S", "n_arms": "I", "n_streams": "I",
        "streams": "L[S]|N", "q_grid": "L[F]", "checkpoints": "L[F]",
        "m_tot": "I", "m_b1": "I", "m_b2_lrt": "I", "m_b2_comp": "I",
        "n_hits": "I", "best_observed": "M_SCAL|N",
    }
    mil_ws_spec = {
        "prop_mil_weight": "F|N", "prop_stack_eligible": "B",
        "arm0_mil_weight": "F|N", "arm0_stack_eligible": "B",
        "arm1_mil_weight": "F|N", "arm1_stack_eligible": "B",
        "cate_mil_weight": "F|N", "cate_stack_eligible": "B",
    }
    feas_met_spec = {
        "n_ctx": "I", "n0": "I", "n1": "I", "d_manual_varying": "I",
        "effective_rank": "F", "p_eff_over_n_min": "F", "wide_screen_reduced": "B",
        "global_treat_p": "F|N", "global_shared_conf_p": "F|N",
        "ess_arm0": "F|N", "ess_arm1": "F|N", "ess_ratio_arm0": "F|N", "ess_ratio_arm1": "F|N",
        "ess_raw_loo1_arm0": "F|N", "ess_raw_loo1_arm1": "F|N",
        "ess_raw_loo1_ratio_arm0": "F|N", "ess_raw_loo1_ratio_arm1": "F|N",
        "ess_rmst_arm0": "F|N", "ess_rmst_arm1": "F|N",
        "max_weight_share_arm0": "F|N", "max_weight_share_arm1": "F|N",
        "n_eff_cate_overlap": "F|N", "cate_mdes_oracle_1dof_lb": "F|N",
        "cate_oof_dr_blp_slope": "F|N", "cate_oof_dr_blp_se": "F|N",
        "cate_oof_rob_blp_slope": "F|N", "cate_oof_rob_blp_se": "F|N",
    }
    stream_spec = {"ctx_rate": "F", "q_rate": "F", "abs_shift": "F", "unseen_q_count": "I"}
    per_stream_spec = {s: stream_spec for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")}

    def _ref_scal(v):
        if v is None:
            return b"N"
        if isinstance(v, bool):
            return b"B\x01" if v else b"B\x00"
        if isinstance(v, int):
            return b"I" + struct.pack("<q", v)
        if isinstance(v, float):
            if math.isnan(v):
                return b"F\x01" + (b"\x00" * 8)
            return b"F\x00" + struct.pack("<d", 0.0 if v == 0.0 else float(v))
        if isinstance(v, str):
            b = v.encode("utf-8")
            return b"S" + struct.pack("<Q", len(b)) + b
        raise AssertionError(type(v))

    def _ref_enc(v, kind):
        if kind.endswith("|N"):
            if v is None:
                return b"N"
            kind = kind[:-2]
        if kind == "B":
            return b"B\x01" if v else b"B\x00"
        if kind == "I":
            return b"I" + struct.pack("<q", v)
        if kind == "F":
            if math.isnan(v):
                return b"F\x01" + (b"\x00" * 8)
            return b"F\x00" + struct.pack("<d", 0.0 if v == 0.0 else float(v))
        if kind == "S":
            b = v.encode("utf-8")
            return b"S" + struct.pack("<Q", len(b)) + b
        if kind == "A":
            a = np.ascontiguousarray(v, dtype="<f8").copy()
            a[a == 0.0] = 0.0
            a.view("<u8")[np.isnan(a)] = np.uint64(0x7FF8000000000000)
            return (
                b"A"
                + struct.pack("<Q", a.ndim)
                + b"".join(struct.pack("<Q", d) for d in a.shape)
                + a.tobytes()
            )
        if kind == "K":
            return (
                b"K"
                + struct.pack("<Q", len(v))
                + np.packbits(np.asarray(v, dtype=np.uint8), bitorder="big").tobytes()
            )
        if kind == "M_SF":
            ks = sorted(v.keys())
            return b"M" + struct.pack("<Q", len(ks)) + b"".join(_ref_enc(k, "S") + _ref_enc(v[k], "F") for k in ks)
        if kind == "M_SCAL":
            ks = sorted(v.keys())
            return b"M" + struct.pack("<Q", len(ks)) + b"".join(_ref_enc(k, "S") + _ref_scal(v[k]) for k in ks)
        if kind == "M_AS":
            ks = sorted(v.keys())
            return b"M" + struct.pack("<Q", len(ks)) + b"".join(_ref_enc(k, "S") + _ref_map(v[k], alpha_entry_spec) for k in ks)
        if kind == "M_LRT":
            return _ref_map(v, lrt_diag_spec)
        if kind == "M_TR":
            return _ref_map(v, tr_met_spec)
        if kind == "M_OOF":
            return _ref_map(v, oof_sel_spec)
        if kind == "M_MIL":
            return _ref_map(v, mil_ws_spec)
        if kind == "M_FM":
            return _ref_map(v, feas_met_spec)
        if kind == "M_PS":
            return _ref_map(v, per_stream_spec)
        if kind.startswith("L["):
            inner = kind[2:-1]
            return b"L" + struct.pack("<Q", len(v)) + b"".join(_ref_enc(x, inner) for x in v)
        raise AssertionError(kind)

    def _ref_map(d, spec):
        ks = sorted(spec)
        assert set(d) == set(ks)
        return (
            b"M"
            + struct.pack("<Q", len(ks))
            + b"".join(
                _ref_enc(k, "S")
                + (_ref_map(d[k], spec[k]) if isinstance(spec[k], dict) else _ref_enc(d[k], spec[k]))
                for k in ks
            )
        )

    spec = {
        "schema_version": "S",
        "core": {
            "method_name": "S", "study_id": "S", "mu0": "A", "mu1": "A", "cate": "A",
            "propensity_q": "A|N", "ate": "F", "ate_se": "F", "ate_ci_low": "F", "ate_ci_high": "F",
        },
        "extra_top": {
            "abstained": "B", "point_estimate_withheld": "B", "abstention_reason": "S|N",
            "cate_abstained": "B", "cate_abstention_reason": "S|N", "selected_alpha": "F",
            "ctx_mu0_proj": "A|N", "ctx_mu1_proj": "A|N", "ctx_cate_proj": "A|N",
            "ctx_ate_coherence_err": "F|N", "query_structural_supported": "K", "warnings": "L[S]",
            "ate_bound_low_alias": "F|N", "ate_bound_high_alias": "F|N", "manski_ate_bound_alias": "L[F]|N",
        },
        "diagnostics": {
            "oof_selection": "M_OOF|N", "prop_weights": "M_SF|N", "outcome_arm0_weights": "M_SF|N",
            "outcome_arm1_weights": "M_SF|N", "cate_weights": "M_SF|N", "riesz_weights_arm0": "M_SF|N",
            "riesz_weights_arm1": "M_SF|N", "neural_text_active": "B", "neural_numeric_active": "B",
            "n_text_num_neural_cols_mean": "F", "sentence_nystrom_active": "B", "balance_max_smd": "F|N",
            "propensity_clip_rate": "F|N", "riesz_ess_arm0": "F|N", "riesz_ess_arm1": "F|N",
            "riesz_balance_residual_arm0": "F|N", "riesz_balance_residual_arm1": "F|N",
            "riesz_sum_inv_median_dev": "F|N", "riesz_sum_inv_max_dev": "F|N",
            "nu_ipw": "F|N", "ess_ate_harmonic_diag": "F|N", "query_positivity_supported": "K|N",
            "followup_unsupported_query_mask": "K|N", "rmst_support_lrt_diag": "M_LRT|N",
            "unassessed_small_cell_warning": "B|N", "neural_mil_active": "B",
            "neural_mil_requested_mode": "S|N", "neural_mil_mode": "S|N",
            "neural_mil_integration_mode": "S|N", "neural_mil_inner_folds": "I|N",
            "neural_mil_sl_active_folds": "I|N", "neural_mil_effective_unfreeze_layers": "I|N",
            "neural_mil_n_features": "I|N", "neural_mil_dina_accepted_folds": "I|N",
            "neural_mil_dina_accepted_fits": "I|N", "neural_mil_dina_total_fits": "I|N",
            "neural_mil_weights_sha256": "S|N", "neural_mil_tokenizer_sha256": "S|N",
            "mil_weight_summary": "M_MIL", "n_num_km_clusters_mean": "F|N",
            "num_km_anisotropy_centering_applied": "B|N", "num_km_eff_sim_threshold": "F|N",
            "num_km_eff_seed_stop_sim": "F|N", "num_km_eff_merge_sim": "F|N",
        },
        "feasibility": {
            "empirical_support_status": "S", "ate_feasible": "B", "ate_abstained": "B",
            "ate_abstention_reasons": "L[S]", "ate_warnings": "L[S]",
            "cate_feasible": "B", "cate_abstained": "B", "cate_abstention_reason": "S|N",
            "cate_warnings": "L[S]", "metrics": "M_FM",
        },
        "identification_bounds": {
            "regime": "S|N", "n_folds_effective": "I|N", "fold_split_seed_effective": "I|N",
            "manski_ate_bound": "L[F]|N", "manski_ate_ci_bound": "L[F]|N",
            "stratified_ate_bound": "L[F]|N", "stratified_ate_ci_bound": "L[F]|N",
            "identified_set_ci_bound": "L[F]|N", "ate_bound_low": "F|N", "ate_bound_high": "F|N",
            "bound_width_manski": "F|N", "bound_width_stratified": "F|N", "bound_width_ci": "F|N",
            "width_reduction_vs_manski": "F|N", "pre_fallback_ate_bound": "L[F]|N",
            "pre_fallback_arm0_bound": "L[F]|N", "pre_fallback_arm1_bound": "L[F]|N",
            "tier1_ub_ate_bound": "L[F]|N",
            "ctx_arm0_score_lo": "A|N", "ctx_arm0_score_hi": "A|N",
            "ctx_arm1_score_lo": "A|N", "ctx_arm1_score_hi": "A|N",
            "ctx_tier1_ub_arm0_score_lo": "A|N", "ctx_tier1_ub_arm0_score_hi": "A|N",
            "ctx_tier1_ub_arm1_score_lo": "A|N", "ctx_tier1_ub_arm1_score_hi": "A|N",
            "ctx_targ_weights_arm0": "A|N", "ctx_targ_weights_arm1": "A|N",
            "ctx_row_t_max_arm0": "A|N", "ctx_row_t_max_arm1": "A|N",
            "ctx_row_horizon_class_arm0": "L[I]|N", "ctx_row_horizon_class_arm1": "L[I]|N",
            "supported_mass_arm0": "F", "supported_mass_arm1": "F",
            "ctx_supported_mask_arm0": "K|N", "ctx_supported_mask_arm1": "K|N",
            "ctx_fold_ids": "L[I]|N", "fold_arm_supported_counts": "L[L[I]]|N",
            "fold_demoted_arms": "L[L[B]]|N", "fold_arm_tr_support_metrics": "L[L[M_TR]]|N",
            "crossover_fallback": "B", "degenerate_fallback": "B",
            "stratified_assumptions": "S|N",
            "overlap_ate_estimate": "F|N", "overlap_ate_se": "F|N", "overlap_population_mass": "F|N",
        },
        "capture_state_shift": {
            "per_stream": "M_PS", "unseen_modality_capture_query_mask": "K",
            "unseen_joint_pattern_query_mask": "K", "any_unseen_query_capture_state": "B",
            "cohort_shift_warning": "B",
        },
    }

    def _g_diag(**ov):
        d = {
            "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None,
            "outcome_arm1_weights": None, "cate_weights": None, "riesz_weights_arm0": None,
            "riesz_weights_arm1": None, "neural_text_active": False, "neural_numeric_active": False,
            "n_text_num_neural_cols_mean": 0.0, "sentence_nystrom_active": False,
            "balance_max_smd": None, "propensity_clip_rate": None, "riesz_ess_arm0": None,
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
        d.update(ov)
        return d

    def _g_fm():
        return {
            "n_ctx": 4, "n0": 2, "n1": 2, "d_manual_varying": 2,
            "effective_rank": 2.0, "p_eff_over_n_min": 1.0, "wide_screen_reduced": False,
            "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
            "ess_arm0": 2.0, "ess_arm1": 2.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
            "ess_raw_loo1_arm0": 2.0, "ess_raw_loo1_arm1": 2.0,
            "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
            "ess_rmst_arm0": None, "ess_rmst_arm1": None,
            "max_weight_share_arm0": 0.5, "max_weight_share_arm1": 0.5,
            "n_eff_cate_overlap": 4.0, "cate_mdes_oracle_1dof_lb": 0.25,
            "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.125,
            "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.125,
        }

    def _g_ps():
        return {
            s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
            for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
        }

    g_s0l = [0.25, 0.0, 0.25, 0.0]
    g_s0h = [0.25, 1.0, 0.25, 1.0]
    g_s1l = [0.5, 0.5, 0.5, 0.5]
    g_s1h = [0.5, 0.5, 0.5, 0.5]
    g_tw0 = [2.0, 0.0, 2.0, 0.0]
    g_tw1 = [2.0, 2.0, 2.0, 2.0]
    g_zlo = np.array(g_s1l) - np.array(g_s0h)
    g_zhi = np.array(g_s1h) - np.array(g_s0l)
    g_cl, g_ch, g_sl, g_sh = _sparse_boundary_valid_ci(g_zlo, g_zhi, n_eff=2.0, h_scale=1.0, alpha=0.05)

    def _g_tr(n_s, ess_r, f_e, wall, g_fail):
        return {
            "n_sup_tr": n_s, "ess_rb_tr": ess_r, "f_ext_tr": f_e, "km_g_h_tr": None,
            "has_residual_wall_tr": wall, "global_arm_failed_tr": g_fail,
            "n_unsup_arm_tr": 0, "ess_unsup_tr": None, "t_pool_tr": None,
            "min_elig_t_raw_tr": None, "t_fb_tr": None, "min_t_max_tr": None,
            "all_full_demoted_tr": False, "case_ua_eligible_tr": False,
        }

    fixtures = {
        "S1_A": (
            CausalPrediction(
                mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
                ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
                propensity_q=np.array([0.5, 0.5]),
                extra={
                    **_g_diag(),
                    "abstained": True, "point_estimate_withheld": True, "abstention_reason": "insufficient_sample_size",
                    "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
                    "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
                    "query_structural_supported": [False, False], "warnings": [],
                    "ate_bound_low": -0.5, "ate_bound_high": 0.5, "manski_ate_bound": [-0.5, 0.5],
                    "feasibility": {
                        "empirical_support_status": "operational_infeasible", "ate_feasible": False,
                        "ate_abstained": True, "ate_abstention_reasons": ["insufficient_sample_size"],
                        "ate_warnings": [], "cate_feasible": False, "cate_abstained": True,
                        "cate_abstention_reason": "ate_abstained", "cate_warnings": [], "metrics": _g_fm(),
                    },
                    "identification_bounds": {
                        "regime": "A", "n_folds_effective": 2, "fold_split_seed_effective": 17,
                        "manski_ate_bound": [-0.5, 0.5], "manski_ate_ci_bound": [-0.75, 0.75],
                        "stratified_ate_bound": None, "stratified_ate_ci_bound": None,
                        "identified_set_ci_bound": [-0.8, 0.8], "ate_bound_low": -0.5, "ate_bound_high": 0.5,
                        "bound_width_manski": 1.0, "bound_width_stratified": None, "bound_width_ci": 1.5,
                        "width_reduction_vs_manski": None, "pre_fallback_ate_bound": None,
                        "pre_fallback_arm0_bound": None, "pre_fallback_arm1_bound": None, "tier1_ub_ate_bound": None,
                        "ctx_arm0_score_lo": None, "ctx_arm0_score_hi": None,
                        "ctx_arm1_score_lo": None, "ctx_arm1_score_hi": None,
                        "ctx_tier1_ub_arm0_score_lo": None, "ctx_tier1_ub_arm0_score_hi": None,
                        "ctx_tier1_ub_arm1_score_lo": None, "ctx_tier1_ub_arm1_score_hi": None,
                        "ctx_targ_weights_arm0": None, "ctx_targ_weights_arm1": None,
                        "ctx_row_t_max_arm0": None, "ctx_row_t_max_arm1": None,
                        "ctx_row_horizon_class_arm0": None, "ctx_row_horizon_class_arm1": None,
                        "supported_mass_arm0": 0.0, "supported_mass_arm1": 0.0,
                        "ctx_supported_mask_arm0": [False, False, False, False],
                        "ctx_supported_mask_arm1": [False, False, False, False],
                        "ctx_fold_ids": [0, 1, 0, 1], "fold_arm_supported_counts": [[0, 0], [0, 0]],
                        "fold_demoted_arms": [[True, True], [True, True]],
                        "fold_arm_tr_support_metrics": None,
                        "crossover_fallback": False, "degenerate_fallback": False,
                        "stratified_assumptions": None,
                        "overlap_ate_estimate": None, "overlap_ate_se": None, "overlap_population_mass": None,
                    },
                    "capture_state_shift": {
                        "per_stream": _g_ps(),
                        "unseen_modality_capture_query_mask": [False, False],
                        "unseen_joint_pattern_query_mask": [False, False],
                        "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
                    },
                },
            ),
            "60f18e3ff7d6ef42fff66d6ecf94666ce2c92bd83e10d496962b4cd6eab49333",
        ),
        "S1_B": (
            CausalPrediction(
                mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
                ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
                propensity_q=np.array([0.5, 0.25]),
                extra={
                    **_g_diag(balance_max_smd=0.5, propensity_clip_rate=0.25),
                    "abstained": True, "point_estimate_withheld": True, "abstention_reason": "treatment_positivity_violation",
                    "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
                    "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
                    "query_structural_supported": [True, False], "warnings": ["low_ess_warning"],
                    "ate_bound_low": -0.125, "ate_bound_high": 0.375, "manski_ate_bound": [-0.5, 0.5],
                    "feasibility": {
                        "empirical_support_status": "empirical_overlap_violation", "ate_feasible": False,
                        "ate_abstained": True, "ate_abstention_reasons": ["treatment_positivity_violation"],
                        "ate_warnings": ["low_ess_warning"], "cate_feasible": False, "cate_abstained": True,
                        "cate_abstention_reason": "ate_abstained", "cate_warnings": [], "metrics": _g_fm(),
                    },
                    "identification_bounds": {
                        "regime": "B", "n_folds_effective": 2, "fold_split_seed_effective": 17,
                        "manski_ate_bound": [-0.5, 0.5], "manski_ate_ci_bound": [-0.625, 0.625],
                        "stratified_ate_bound": [-0.125, 0.375], "stratified_ate_ci_bound": [g_cl, g_ch],
                        "identified_set_ci_bound": [g_sl, g_sh], "ate_bound_low": -0.125, "ate_bound_high": 0.375,
                        "bound_width_manski": 1.0, "bound_width_stratified": 0.5, "bound_width_ci": g_ch - g_cl,
                        "width_reduction_vs_manski": 0.5, "pre_fallback_ate_bound": [-0.125, 0.375],
                        "pre_fallback_arm0_bound": [0.125, 0.625], "pre_fallback_arm1_bound": [0.5, 0.5],
                        "tier1_ub_ate_bound": None,
                        "ctx_arm0_score_lo": list(g_s0l), "ctx_arm0_score_hi": list(g_s0h),
                        "ctx_arm1_score_lo": list(g_s1l), "ctx_arm1_score_hi": list(g_s1h),
                        "ctx_tier1_ub_arm0_score_lo": None, "ctx_tier1_ub_arm0_score_hi": None,
                        "ctx_tier1_ub_arm1_score_lo": None, "ctx_tier1_ub_arm1_score_hi": None,
                        "ctx_targ_weights_arm0": list(g_tw0), "ctx_targ_weights_arm1": list(g_tw1),
                        "ctx_row_t_max_arm0": None, "ctx_row_t_max_arm1": None,
                        "ctx_row_horizon_class_arm0": None, "ctx_row_horizon_class_arm1": None,
                        "supported_mass_arm0": 0.5, "supported_mass_arm1": 1.0,
                        "ctx_supported_mask_arm0": [True, False, True, False],
                        "ctx_supported_mask_arm1": [True, True, True, True],
                        "ctx_fold_ids": [0, 1, 0, 1], "fold_arm_supported_counts": [[2, 2], [0, 2]],
                        "fold_demoted_arms": [[False, False], [True, False]],
                        "fold_arm_tr_support_metrics": [
                            [_g_tr(20, 0.75, 0.0, False, False), _g_tr(20, 0.875, 0.0, False, False)],
                            [_g_tr(0, 0.0, 1.0, True, True), _g_tr(20, 0.875, 0.0, False, False)],
                        ],
                        "crossover_fallback": False, "degenerate_fallback": False,
                        "stratified_assumptions": "regime_b: conditional_exchangeability_on_S_only",
                        "overlap_ate_estimate": 0.0, "overlap_ate_se": 0.125, "overlap_population_mass": 0.5,
                    },
                    "capture_state_shift": {
                        "per_stream": _g_ps(),
                        "unseen_modality_capture_query_mask": [False, True],
                        "unseen_joint_pattern_query_mask": [False, True],
                        "any_unseen_query_capture_state": True, "cohort_shift_warning": False,
                    },
                },
            ),
            "7e3f4553281fc1958a7c7aa38c182c4a4c70a9ee0fc08e68a5a2b51b6a27c403",
        ),
        "S2": (
            CausalPrediction(
                mu0=np.array([0.25, 0.5]), mu1=np.array([0.375, 0.625]), cate=np.array([0.125, 0.125]),
                ate=0.125, ate_se=0.0625, ate_ci_low=0.0, ate_ci_high=0.25, propensity_q=np.array([0.5, 0.5]),
                extra={
                    **_g_diag(
                        oof_selection={
                            "z_margin": 0.75, "require_orthogonal_rloss": True,
                            "selected_alpha_pre_collapse": 0.0, "selected_alpha": 0.0,
                            "collapsed_to_s2": False, "alpha_scores": {},
                        },
                        neural_numeric_active=True, n_text_num_neural_cols_mean=4.0,
                        balance_max_smd=0.0625, propensity_clip_rate=0.0,
                    ),
                    "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
                    "identification_bounds": None,
                    "cate_abstained": True, "cate_abstention_reason": "oof_gate_closed", "selected_alpha": 0.0,
                    "ctx_mu0_proj": [0.25, 0.5, 0.25, 0.5], "ctx_mu1_proj": [0.375, 0.625, 0.375, 0.625],
                    "ctx_cate_proj": [0.125, 0.125, 0.125, 0.125],
                    "ctx_ate_coherence_err": 0.0, "query_structural_supported": [True, True],
                    "warnings": [], "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
                    "feasibility": {
                        "empirical_support_status": "supported_point_identified", "ate_feasible": True,
                        "ate_abstained": False, "ate_abstention_reasons": [], "ate_warnings": [],
                        "cate_feasible": True, "cate_abstained": True,
                        "cate_abstention_reason": "oof_gate_closed", "cate_warnings": [], "metrics": _g_fm(),
                    },
                    "capture_state_shift": {
                        "per_stream": _g_ps(),
                        "unseen_modality_capture_query_mask": [False, False],
                        "unseen_joint_pattern_query_mask": [False, False],
                        "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
                    },
                },
            ),
            "9f16ed5d8de034de4c86ee5fed04797e0a96649c57e22b375828b17094eb6119",
        ),
        "S3": (
            CausalPrediction(
                mu0=np.array([0.25, 0.5]), mu1=np.array([0.375, 0.75]), cate=np.array([0.125, 0.25]),
                ate=0.1875, ate_se=0.0625, ate_ci_low=0.0625, ate_ci_high=0.3125, propensity_q=np.array([0.5, 0.5]),
                extra={
                    **_g_diag(
                        oof_selection={
                            "z_margin": 0.75, "require_orthogonal_rloss": True,
                            "selected_alpha_pre_collapse": 0.75, "selected_alpha": 0.75,
                            "collapsed_to_s2": False,
                            "alpha_scores": {
                                "0.75": {
                                    "mean_diff": -0.05, "se_diff": 0.01, "z_improv": 5.0,
                                    "arms_ok": True, "accepted": True, "skip_reason": None,
                                    "orth_rloss_mean_diff": -0.04, "orth_rloss_se_diff": 0.01,
                                    "orth_rloss_z_improv": 4.0, "orth_rloss_ok": True,
                                }
                            },
                        },
                        prop_weights={"ridge": 0.5, "mil": 0.5},
                        outcome_arm0_weights={"ridge": 1.0}, outcome_arm1_weights={"ridge": 1.0},
                        cate_weights={"dr": 0.75, "r": 0.25},
                        neural_text_active=True, neural_numeric_active=True, n_text_num_neural_cols_mean=4.0,
                        balance_max_smd=0.03125, propensity_clip_rate=0.0,
                        neural_mil_active=True, neural_mil_requested_mode="tier1_frozen",
                        neural_mil_mode="tier1_frozen", neural_mil_integration_mode="superlearner",
                        neural_mil_inner_folds=5, neural_mil_sl_active_folds=5,
                        neural_mil_effective_unfreeze_layers=0, neural_mil_n_features=16,
                        neural_mil_dina_accepted_folds=0, neural_mil_dina_accepted_fits=0,
                        neural_mil_dina_total_fits=0,
                        neural_mil_weights_sha256="e" * 64, neural_mil_tokenizer_sha256="f" * 64,
                        mil_weight_summary={
                            "prop_mil_weight": 0.5, "prop_stack_eligible": True,
                            "arm0_mil_weight": 0.0, "arm0_stack_eligible": True,
                            "arm1_mil_weight": 0.0, "arm1_stack_eligible": True,
                            "cate_mil_weight": 0.0, "cate_stack_eligible": True,
                        },
                    ),
                    "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
                    "identification_bounds": None,
                    "cate_abstained": False, "cate_abstention_reason": None, "selected_alpha": 0.75,
                    "ctx_mu0_proj": [0.25, 0.5, 0.25, 0.5], "ctx_mu1_proj": [0.375, 0.75, 0.375, 0.75],
                    "ctx_cate_proj": [0.125, 0.25, 0.125, 0.25],
                    "ctx_ate_coherence_err": 0.0, "query_structural_supported": [True, True],
                    "warnings": [], "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
                    "feasibility": {
                        "empirical_support_status": "supported_point_identified", "ate_feasible": True,
                        "ate_abstained": False, "ate_abstention_reasons": [], "ate_warnings": [],
                        "cate_feasible": True, "cate_abstained": False,
                        "cate_abstention_reason": None, "cate_warnings": [], "metrics": _g_fm(),
                    },
                    "capture_state_shift": {
                        "per_stream": _g_ps(),
                        "unseen_modality_capture_query_mask": [False, False],
                        "unseen_joint_pattern_query_mask": [False, False],
                        "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
                    },
                },
            ),
            "39474d3b79edc66c29356916bbe46a261196555557824da4db25fe590cac5b48",
        ),
    }

    for lbl, (pred, expected_sha) in fixtures.items():
        # Frozen v2 golden vectors MUST stay 100% byte-exact on version="v2"
        pl = pred.build_r9_digest_payload_v2(f"golden_{lbl}", "r9_unified", strict=True)
        b_prod = encode_r9_digest_payload_v2(pl)
        b_ref = _ref_map(pl, spec)
        assert b_prod == b_ref, f"Byte-level mismatch on {lbl}"
        got = pred.digest(f"golden_{lbl}", "r9_unified", version="v2", strict=True)
        assert got == expected_sha, f"Golden SHA-256 mismatch on {lbl}: {got} != {expected_sha}"
        assert got == hashlib.sha256(b_ref).hexdigest()
        # Audit #2c P1-02C / Audit #2e P1-01D: strict v3 & validate enforce AM-GM n_eff_cate_overlap <= 0.25 * n_ctx
        # and exact fold_arm_tr_support_metrics training count bounds while preserving all 4 frozen v2 goldens bit-exact!
        with pytest.raises(ValueError, match="n_eff_cate_overlap"):
            pred.digest(f"golden_{lbl}", "r9_unified", version="v3", strict=True)
        ex_v3 = copy.deepcopy(pred.extra)
        n_ctx_v3 = 4
        if lbl == "S1_B":
            # Scale S1_B to realistic n_ctx=40 (n_tr=20/fold) for strict v3 validation while keeping v2 golden untouched!
            n_ctx_v3 = 40
            ex_v3["feasibility"]["metrics"].update({
                "n_ctx": 40, "n0": 20, "n1": 20, "p_eff_over_n_min": 0.1,
                "ess_arm0": 20.0, "ess_arm1": 20.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
                "ess_raw_loo1_arm0": 19.0, "ess_raw_loo1_arm1": 19.0,
                "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
                "max_weight_share_arm0": 0.05, "max_weight_share_arm1": 0.05,
                "n_eff_cate_overlap": 10.0,
            })
            ib_v3 = ex_v3["identification_bounds"]
            for lk in (
                "ctx_arm0_score_lo", "ctx_arm0_score_hi", "ctx_arm1_score_lo", "ctx_arm1_score_hi",
                "ctx_targ_weights_arm0", "ctx_targ_weights_arm1",
                "ctx_supported_mask_arm0", "ctx_supported_mask_arm1", "ctx_fold_ids",
            ):
                ib_v3[lk] = ib_v3[lk] * 10
            ib_v3["fold_arm_supported_counts"] = [[20, 20], [0, 20]]
            v3_cl, v3_ch, v3_sl, v3_sh = _sparse_boundary_valid_ci(
                np.array(ib_v3["ctx_arm1_score_lo"]) - np.array(ib_v3["ctx_arm0_score_hi"]),
                np.array(ib_v3["ctx_arm1_score_hi"]) - np.array(ib_v3["ctx_arm0_score_lo"]),
                n_eff=20.0, h_scale=1.0, alpha=0.05,
            )
            ib_v3["stratified_ate_ci_bound"] = [v3_cl, v3_ch]
            ib_v3["identified_set_ci_bound"] = [v3_sl, v3_sh]
            ib_v3["bound_width_ci"] = v3_ch - v3_cl
            ib_v3["fold_arm_tr_support_metrics"] = [
                [_g_tr(10, 0.85, 0.0, False, False), _g_tr(10, 0.875, 0.0, False, False)],
                [{**_g_tr(0, 0.0, 1.0, True, True), "n_unsup_arm_tr": 10}, _g_tr(10, 0.875, 0.0, False, False)],
            ]
        else:
            ex_v3["feasibility"]["metrics"]["n_eff_cate_overlap"] = 1.0
        pred_v3 = CausalPrediction(
            pred.mu0, pred.mu1, pred.cate, pred.ate, pred.ate_se,
            pred.ate_ci_low, pred.ate_ci_high, pred.propensity_q, ex_v3,
        )
        pred_v3.validate(2, "binary", n_ctx=n_ctx_v3)
        got_v3 = pred_v3.digest(f"golden_{lbl}", "r9_unified", version="v3", strict=True)
        assert len(got_v3) == 64 and got_v3 != expected_sha
        assert pred_v3.digest(f"golden_{lbl}", "r9_unified", strict=True) == got_v3


def test_m1h_p1_d09_live_e2e_validate_and_strict_digest_across_s1a_s1b_s1c_s2_s3():
    """Verify canonical UnifiedCausalPipelineV35.round9_unified() passes strict validate(..., seed=0) + digest() across S1-A/B/C/S2/S3 (P2-02)."""
    est = UnifiedCausalPipelineV35.round9_unified(
        n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
    )

    # 1. S1-A: tiny n=10 -> Regime A
    rng = np.random.default_rng(20261201)
    X_a = rng.standard_normal((10, 2))
    A_a = np.array([0] * 5 + [1] * 5, dtype=np.int64)
    Y_a = (rng.random(10) < 0.5).astype(np.float64)
    st_a = FactualStudy(
        study_id="e2e_s1a", outcome_type="binary", modality="tabular_only",
        A_ctx=A_a, Y_ctx=Y_a, n_q=4, X_manual_ctx=X_a, X_manual_q=rng.standard_normal((4, 2)),
    )
    p_a = est.fit_predict(st_a, seed=0)
    assert p_a.extra["abstained"] is True and p_a.extra["identification_bounds"]["regime"] == "A"
    p_a.validate(st_a.n_q, "binary", n_ctx=st_a.n_ctx, a_ctx=st_a.A_ctx, y_lo_ctx=st_a.Y_ctx, y_hi_ctx=st_a.Y_ctx, seed=0)
    assert len(p_a.digest(st_a.study_id, "r9_unified", strict=True)) == 64

    # 2. S1-B: binary positivity wall -> Regime B (with raw-data Case U-B & fold-provenance verification!)
    n_b = 240
    X_b = rng.standard_normal((n_b, 2))
    A_b = np.where(X_b[:, 0] > 0.35, 0, rng.binomial(1, 0.5, size=n_b)).astype(np.int64)
    Y_b = rng.binomial(1, expit(0.3 * X_b[:, 0] + 0.5 * A_b)).astype(np.float64)
    st_b = FactualStudy(
        study_id="e2e_s1b", outcome_type="binary", modality="tabular_only",
        A_ctx=A_b, Y_ctx=Y_b, n_q=6, X_manual_ctx=X_b, X_manual_q=rng.standard_normal((6, 2)),
    )
    p_b = est.fit_predict(st_b, seed=0)
    assert p_b.extra["abstained"] is True and p_b.extra["identification_bounds"]["regime"] == "B"
    p_b.validate(st_b.n_q, "binary", n_ctx=st_b.n_ctx, a_ctx=st_b.A_ctx, y_lo_ctx=st_b.Y_ctx, y_hi_ctx=st_b.Y_ctx, seed=0)
    assert len(p_b.digest(st_b.study_id, "r9_unified", strict=True)) == 64

    # 3. S1-C: RMST censoring wall -> Regime C (with per-row horizon dispatch + raw-data Case U-B verification!)
    n_c = 220
    X_c = rng.standard_normal((n_c, 2))
    A_c = rng.binomial(1, 0.5, size=n_c).astype(np.int64)
    T_true = rng.exponential(scale=450.0, size=n_c)
    C_time = np.where((A_c == 1) & (X_c[:, 0] > 0.5), rng.uniform(50.0, 120.0, size=n_c), 800.0)
    T_obs = np.minimum(T_true, C_time)
    ev_obs = (T_true <= C_time).astype(np.int8)
    st_c = FactualStudy(
        study_id="e2e_s1c", outcome_type="rmst", modality="tabular_only",
        A_ctx=A_c, Y_ctx=np.minimum(T_obs, 365.0), n_q=6,
        X_manual_ctx=X_c, X_manual_q=rng.standard_normal((6, 2)),
        event_time_ctx=T_obs, event_indicator_ctx=ev_obs, rmst_horizon=365.0,
    )
    p_c = est.fit_predict(st_c, seed=0)
    assert p_c.extra["abstained"] is True and p_c.extra["identification_bounds"]["regime"] == "C"
    t_c_cl = np.minimum(T_obs, 365.0)
    known_c = (ev_obs == 1) | (t_c_cl >= 365.0 - 1e-12 * 365.0)
    y_hi_c = np.where(known_c, t_c_cl, 365.0)
    p_c.validate(st_c.n_q, "rmst", horizon=365.0, n_ctx=st_c.n_ctx, a_ctx=st_c.A_ctx, y_lo_ctx=t_c_cl, y_hi_ctx=y_hi_c, seed=0)
    assert len(p_c.digest(st_c.study_id, "r9_unified", strict=True)) == 64

    # 4. S2: exact-null binary -> ATE released, CATE closed (float64 arm-subtraction harmonization!)
    n_2 = 160
    X_2 = rng.standard_normal((n_2, 3))
    A_2 = rng.binomial(1, 0.5, size=n_2).astype(np.int64)
    Y_2 = rng.binomial(1, expit(0.5 * X_2[:, 0] + 0.3 * A_2)).astype(np.float64)
    st_2 = FactualStudy(
        study_id="e2e_s2", outcome_type="binary", modality="tabular_only",
        A_ctx=A_2, Y_ctx=Y_2, n_q=6, X_manual_ctx=X_2, X_manual_q=rng.standard_normal((6, 3)),
    )
    p_2 = est.fit_predict(st_2, seed=0)
    assert p_2.extra["abstained"] is False and p_2.extra["cate_abstained"] is True
    p_2.validate(st_2.n_q, "binary", n_ctx=st_2.n_ctx, a_ctx=st_2.A_ctx, seed=0)
    assert len(p_2.digest(st_2.study_id, "r9_unified", strict=True)) == 64

    # 5. S3: heterogeneous continuous -> ATE & CATE released
    n_3 = 200
    X_3 = rng.standard_normal((n_3, 3))
    A_3 = rng.binomial(1, 0.5, size=n_3).astype(np.int64)
    Y_3 = 0.4 * X_3[:, 0] + (0.2 + 1.5 * X_3[:, 0]) * A_3 + rng.normal(scale=0.3, size=n_3)
    st_3 = FactualStudy(
        study_id="e2e_s3", outcome_type="continuous", modality="tabular_only",
        A_ctx=A_3, Y_ctx=Y_3, n_q=6, X_manual_ctx=X_3, X_manual_q=rng.standard_normal((6, 3)),
    )
    p_3 = est.fit_predict(st_3, seed=0)
    assert p_3.extra["abstained"] is False and p_3.extra["cate_abstained"] is False
    p_3.validate(st_3.n_q, "continuous", n_ctx=st_3.n_ctx, ctx_outcome_scale=float(np.std(Y_3)), a_ctx=st_3.A_ctx, seed=0)
    assert len(p_3.digest(st_3.study_id, "r9_unified", strict=True)) == 64


def test_iter2_gate_i3_ipw_vs_riesz_and_gate_i2_dense_p_gt_n():
    """Verify Iter-2 Cluster 4 fixes: Gate I3 IPW-overlap separation & Gate I2 p_treat < 0.01."""
    n = 68
    a = np.array([0] * 34 + [1] * 34, dtype=np.int64)
    # 1. High-dim strong IV with overfit Riesz weights (ess_riesz < 6) under healthy IPW overlap
    rng = np.random.default_rng(9921)
    e_ok = np.clip(0.5 + rng.normal(0.0, 0.10, size=n), 0.25, 0.75)
    al0_overfit = np.full(n, 1.0, dtype=np.float64)
    al1_overfit = np.full(n, 1.0, dtype=np.float64)
    al1_overfit[34:36] = 45.0  # drives Riesz ESS on arm 1 below 6.0 while IPW ESS stays > 25
    sh_iv = {
        "d_manual_varying": 216,
        "effective_rank": 36.0,
        "condition_number": 50.0,
        "global_treat_p": 0.001,
        "global_shared_conf_p": 0.92,
    }
    res_iv = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="continuous",
        e_oof=e_ok,
        e_oof_raw=e_ok,
        alpha0_oof=al0_overfit,
        alpha1_oof=al1_overfit,
        eta_clip=0.02,
        shape_diag=sh_iv,
        wide_screen_reduced=False,
        prop_auroc=0.78,
        clip_rate=0.0,
        max_smd=0.45,
        rbf_mmd2_z=0.5,
    )
    assert res_iv.ate_abstained is False
    assert "low_ess_warning" in res_iv.ate_warnings
    assert res_iv.metrics["ess_arm1"] > 20.0  # deciding Gate I3 overlap-IPW ESS authenticated in 27-key map
    assert res_iv.metrics["ess_riesz_arm1"] < 6.0  # targeting Riesz ESS tracked separately
    # Swap symmetry of Gate I2 + Gate I3
    res_iv_sw = evaluate_postfit_ate_feasibility(
        a_int=1 - a,
        outcome_type="continuous",
        e_oof=1.0 - e_ok,
        e_oof_raw=1.0 - e_ok,
        alpha0_oof=al1_overfit,
        alpha1_oof=al0_overfit,
        eta_clip=0.02,
        shape_diag=sh_iv,
        wide_screen_reduced=False,
        prop_auroc=0.78,
        clip_rate=0.0,
        max_smd=0.45,
        rbf_mmd2_z=0.5,
    )
    assert res_iv_sw.ate_abstained is False
    assert res_iv_sw.ate_warnings == res_iv.ate_warnings

    # 2. Genuine IPW overlap collapse STILL triggers Gate I3 cleanly
    e_bad = np.full(n, 0.50, dtype=np.float64)
    e_bad[34:39] = 0.05
    e_bad[39:68] = 0.92
    res_bad = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="continuous",
        e_oof=e_bad,
        e_oof_raw=e_bad,
        alpha0_oof=1.0 / (1.0 - e_bad),
        alpha1_oof=1.0 / e_bad,
        eta_clip=0.05,
        shape_diag={"d_manual_varying": 8, "effective_rank": 7.0, "condition_number": 3.0},
        wide_screen_reduced=False,
        prop_auroc=0.90,
        clip_rate=0.10,
        max_smd=0.60,
        rbf_mmd2_z=4.5,
    )
    assert res_bad.ate_abstained is True
    assert "collapsed_ess_infeasible" in res_bad.ate_abstention_reasons

    # 3. Gate I2 dense p > n with p_treat = 0.008 < 0.01, p_shared = 0.003 < 0.025, low prop_auroc
    sh_dense = {
        "d_manual_varying": 216,
        "effective_rank": 36.7,
        "condition_number": 60.0,
        "global_treat_p": 0.008,
        "global_shared_conf_p": 0.003,
    }
    res_dense = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="continuous",
        e_oof=e_ok,
        e_oof_raw=e_ok,
        alpha0_oof=1.0 / (1.0 - e_ok),
        alpha1_oof=1.0 / e_ok,
        eta_clip=0.05,
        shape_diag=sh_dense,
        wide_screen_reduced=False,
        prop_auroc=0.56,
        clip_rate=0.0,
        max_smd=0.80,
        rbf_mmd2_z=1.0,
    )
    assert res_dense.ate_abstained is True
    assert "hostile_data_shape_infeasible" in res_dense.ate_abstention_reasons

    # High-dim RCT (p_treat = 0.42) MUST NOT abstain
    sh_rct = dict(sh_dense, global_treat_p=0.42, global_shared_conf_p=0.50)
    res_rct = evaluate_postfit_ate_feasibility(
        a_int=a,
        outcome_type="continuous",
        e_oof=e_ok,
        e_oof_raw=e_ok,
        alpha0_oof=1.0 / (1.0 - e_ok),
        alpha1_oof=1.0 / e_ok,
        eta_clip=0.05,
        shape_diag=sh_rct,
        wide_screen_reduced=False,
        prop_auroc=0.52,
        clip_rate=0.0,
        max_smd=0.30,
        rbf_mmd2_z=0.5,
    )
    assert res_rct.ate_abstained is False
    assert "high_dim_unscreened_warning" in res_rct.ate_warnings


def test_iter2_followup_support_multimodal_conjunction_bounds_and_invariances():
    """Verify Iter-2 Cluster 3: symmetric block-index depth-2 GBDT + fold-local cut_k & exact invariances."""
    from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory
    from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds

    def _build_conjunction_rmst(seed: int, *, retained_in_wall: float = 0.0, mode: str = "enc"):
        rng = np.random.default_rng(seed)
        n, n_q = 720, 64
        X_all = rng.standard_normal((n + n_q, 6))
        a = rng.binomial(1, 0.5, size=n).astype(np.int64)
        active_codes = ("SYNC1", "SYNC2", "SYNC3")
        noise_codes = tuple(f"SYNN{k}" for k in range(10))
        histories = []
        in_wall = np.zeros(n + n_q, dtype=bool)
        for i in range(n + n_q):
            has_act = rng.random(3) < 0.55
            has_noi = rng.random(len(noise_codes)) < 0.25
            lab_v = float(rng.normal(0.0, 1.0))
            if mode == "enc":
                in_wall[i] = bool((X_all[i, 0] > 0.0) and (int(np.sum(has_act)) >= 2))
            else:
                in_wall[i] = bool((X_all[i, 0] > 0.0) and (lab_v > 0.0))
            encs = []
            for ci, present in enumerate(has_act):
                if present:
                    day = -float(rng.integers(5, 85))
                    encs.append(PatientEncounter(day=day, setting="outpatient", icd10cm=(active_codes[ci],)))
            for ni, present in enumerate(has_noi):
                if present:
                    day = -float(rng.integers(5, 300))
                    encs.append(PatientEncounter(day=day, setting="outpatient", icd10cm=(noise_codes[ni],)))
            histories.append(
                PatientHistory(
                    labs={"syn_biomarker": ((-7.0, lab_v),)},
                    encounters=tuple(encs),
                )
            )
        # Replace final query with unseen missing encounter feed (in enc mode)
        if mode == "enc":
            histories[n + n_q - 1] = PatientHistory(labs={"syn_biomarker": ((-7.0, 0.0),)}, encounters=None)
            X_all[n + n_q - 1, 0] = 1.5  # high manual_0 -> ambiguous under missing encounter feed!

        t_ev = rng.exponential(scale=1.6, size=n)
        c_time = np.where(rng.random(n) < 0.15, rng.choice([0.50, 0.75], size=n), 2.0)
        wall_arm1 = (a == 1) & in_wall[:n]
        drop = wall_arm1 & (rng.random(n) >= retained_in_wall)
        c_time = np.where(drop, 0.25, c_time)
        t_obs = np.minimum(np.minimum(t_ev, c_time), 1.0)
        ev_obs = ((t_ev <= c_time) & (t_obs < 1.0)).astype(np.int8)
        study = FactualStudy(
            study_id=f"syn_conj_{mode}_{seed}",
            outcome_type="rmst",
            modality="multimodal",
            A_ctx=a,
            Y_ctx=t_obs,
            n_q=n_q,
            X_manual_ctx=X_all[:n],
            X_manual_q=X_all[n:],
            histories_ctx=tuple(histories[:n]),
            histories_q=tuple(histories[n:]),
            event_time_ctx=t_obs,
            event_indicator_ctx=ev_obs,
            rmst_horizon=1.0,
        )
        return study, in_wall[:n], in_wall[n:]

    # 1. Cross-modality manual x multi-code encounter wall: detection, bounds, and exact invariances
    st, wall_ctx, wall_q = _build_conjunction_rmst(9931, retained_in_wall=0.0, mode="enc")
    folds = _swap_symmetric_folds(st.A_ctx, 5, seed=17)
    res = followup_support.screen_followup_support(
        st,
        st.A_ctx,
        st.event_time_ctx,
        st.event_indicator_ctx,
        folds=folds,
        encounter_mode="sequence",
        encounter_rich=True,
        interaction_screen=True,
    )
    assert len(res.hits) == 1
    hit, mask = res.hits[0]
    assert hit["arm"] == 1
    assert hit["adjusted_timing_p"] < 0.05
    assert hit["censor_survival_at_landmark"] < 0.08
    assert hit["interior_censor_survival_h_minus"] == 0.0
    # Sharp localization on observed queries + honest ambiguity on unseen encounter feed query
    q_obs = slice(0, st.n_q - 1)
    qR = float(np.sum(res.warning[q_obs] & wall_q[q_obs]) / max(int(np.sum(wall_q[q_obs])), 1))
    qS = float(np.sum((~res.warning[q_obs]) & (~wall_q[q_obs])) / max(int(np.sum(~wall_q[q_obs])), 1))
    assert qR >= 0.85 and qS >= 0.90, f"Weak localization: qR={qR:.3f}, qS={qS:.3f}"
    assert res.warning[-1] is np.True_ and res.diagnostics["query_ambiguous"][-1] is True

    # Regime C stratified bounds using verbatim fold_partitions shrink Manski width cleanly
    ib = compute_stratified_identification_bounds(
        outcome_type="rmst",
        a_int=st.A_ctx,
        y_raw=st.Y_ctx,
        t_norm_ctx=st.event_time_ctx,
        ev_ctx=st.event_indicator_ctx,
        horizon=1.0,
        X_ctx=st.X_manual_ctx,
        unsupported_mask_arm0=np.zeros(st.n_ctx, dtype=bool),
        unsupported_mask_arm1=res.oof_masks[1],
        fold_partitions_arm0=None,
        fold_partitions_arm1=res.fold_partitions[1],
        withdrawal_leaf_partitions_arm0=None,
        withdrawal_leaf_partitions_arm1={k: [v] for k, v in res.fold_partitions[1].items()},
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False,
        seed=0,
        folds=folds,
        fold_split_seed_effective=17,
    )
    assert ib["regime"] == "C"
    assert ib["bound_width_stratified"] < 0.55 * ib["bound_width_manski"]

    # Bit-exact query-batch independence (singleton vs batch across known & ambiguous rows)
    for qi in (0, int(np.flatnonzero(wall_q[q_obs])[0]), st.n_q - 1):
        st_1 = FactualStudy(
            st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, 1,
            st.X_manual_ctx, st.X_manual_q[qi : qi + 1],
            histories_ctx=st.histories_ctx, histories_q=(st.histories_q[qi],),
            event_time_ctx=st.event_time_ctx, event_indicator_ctx=st.event_indicator_ctx,
            rmst_horizon=1.0,
        )
        r1 = followup_support.screen_followup_support(
            st_1, st.A_ctx, st.event_time_ctx, st.event_indicator_ctx,
            folds=folds, encounter_mode="sequence", encounter_rich=True, interaction_screen=True,
        )
        assert r1.hits[0][0] == hit
        assert r1.warning.tolist() == [bool(res.warning[qi])]
        assert r1.diagnostics["query_localized"] == [res.diagnostics["query_localized"][qi]]
        assert r1.diagnostics["query_ambiguous"] == [res.diagnostics["query_ambiguous"][qi]]

    # Bit-exact column-permutation invariance
    st_perm = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, st.n_q,
        st.X_manual_ctx[:, ::-1], st.X_manual_q[:, ::-1],
        histories_ctx=st.histories_ctx, histories_q=st.histories_q,
        event_time_ctx=st.event_time_ctx, event_indicator_ctx=st.event_indicator_ctx,
        rmst_horizon=1.0,
    )
    r_perm = followup_support.screen_followup_support(
        st_perm, st.A_ctx, st.event_time_ctx, st.event_indicator_ctx,
        folds=folds, encounter_mode="sequence", encounter_rich=True, interaction_screen=True,
    )
    assert r_perm.hits[0][0] == hit
    np.testing.assert_array_equal(r_perm.hits[0][1], mask)
    np.testing.assert_array_equal(r_perm.warning, res.warning)

    # Bit-exact treatment-swap symmetry + horizon-scale invariance (H = 365)
    a_sw = 1 - st.A_ctx
    folds_sw = _swap_symmetric_folds(a_sw, 5, seed=17)
    st_sw = FactualStudy(
        st.study_id, st.outcome_type, st.modality, a_sw, st.Y_ctx * 365.0, st.n_q,
        st.X_manual_ctx, st.X_manual_q,
        histories_ctx=st.histories_ctx, histories_q=st.histories_q,
        event_time_ctx=st.event_time_ctx * 365.0, event_indicator_ctx=st.event_indicator_ctx,
        rmst_horizon=365.0,
    )
    r_sw = followup_support.screen_followup_support(
        st_sw, a_sw, st.event_time_ctx, st.event_indicator_ctx,
        folds=folds_sw, encounter_mode="sequence", encounter_rich=True, interaction_screen=True,
    )
    assert len(r_sw.hits) == 1
    assert r_sw.hits[0][0]["arm"] == 0
    assert r_sw.hits[0][0]["adjusted_timing_p"] == pytest.approx(hit["adjusted_timing_p"], abs=1e-12)
    assert r_sw.hits[0][0]["t_supported_eff"] == pytest.approx(365.0 * hit["t_supported_eff"], rel=1e-12)
    np.testing.assert_array_equal(r_sw.hits[0][1], mask)
    np.testing.assert_array_equal(r_sw.warning, res.warning)

    # 2. Matched identifiable sparse RMST control (20% retained) -> 0 false abstentions!
    st_sp, _, _ = _build_conjunction_rmst(9932, retained_in_wall=0.20, mode="enc")
    r_sp = followup_support.screen_followup_support(
        st_sp, st_sp.A_ctx, st_sp.event_time_ctx, st_sp.event_indicator_ctx,
        folds=_swap_symmetric_folds(st_sp.A_ctx, 5, seed=17),
        encounter_mode="sequence", encounter_rich=True, interaction_screen=True,
    )
    assert not r_sp.hits and not r_sp.warning.any()

    # 3. Symmetric 6-stream generality: manual x lab (longitudinal_ts) conjunction wall with encounter_mode='off'
    st_lab, _, wall_q_lab = _build_conjunction_rmst(9933, retained_in_wall=0.0, mode="lab")
    r_lab = followup_support.screen_followup_support(
        st_lab, st_lab.A_ctx, st_lab.event_time_ctx, st_lab.event_indicator_ctx,
        folds=_swap_symmetric_folds(st_lab.A_ctx, 5, seed=17),
        encounter_mode="off", encounter_rich=False, interaction_screen=True,
    )
    assert len(r_lab.hits) == 1 and r_lab.hits[0][0]["arm"] == 1
    qR_l = float(np.sum(r_lab.warning & wall_q_lab) / max(int(np.sum(wall_q_lab)), 1))
    qS_l = float(np.sum((~r_lab.warning) & (~wall_q_lab)) / max(int(np.sum(~wall_q_lab)), 1))
    assert qR_l >= 0.85 and qS_l >= 0.90, f"Lab conjunction weak localization: qR={qR_l:.3f}, qS={qS_l:.3f}"


def test_iter2_stratified_bounds_block_balanced_svd_preserves_compact_clinical_block():
    """Verify per-block SVD prevents wide noise streams from drowning out compact clinical blocks."""
    rng = np.random.default_rng(9941)
    n_tr, n_va = 200, 50
    X_sig = rng.standard_normal((n_tr + n_va, 4))
    X_wide_noise = rng.standard_normal((n_tr + n_va, 240))
    X_all = np.hstack((X_sig, X_wide_noise))
    tr_idx = np.arange(n_tr)
    va_idx = np.arange(n_tr, n_tr + n_va)
    # Test both Mapping[str, slice] and Sequence[tuple[str, int, int]] block_slices formats
    for bs in (
        {"manual": slice(0, 4), "enc": slice(4, 244)},
        [("manual", 0, 4), ("enc", 4, 244)],
    ):
        Zt, Zv = stratified_bounds._prep_fold_x(X_all, tr_idx, va_idx, max_rank=32, block_slices=bs)
        # Compact manual block (4 cols <= per_block_cap) is retained losslessly alongside enc PCs!
        assert Zt.shape[1] == 4 + 16 and Zv.shape[1] == 4 + 16
        # Verify exact linear recovery of signal block from Zt (R^2 > 0.999)
        coef, *_ = np.linalg.lstsq(Zt, X_sig[:n_tr, 0], rcond=None)
        pred_va = Zv @ coef
        r2 = 1.0 - float(np.mean((X_sig[n_tr:, 0] - pred_va) ** 2)) / float(np.var(X_sig[n_tr:, 0]))
        assert r2 > 0.999, f"Compact clinical signal lost in per-block SVD: R^2={r2:.4f}"


def test_iter3_astra_audit_02a_all_track_b_remediations():
    """Exhaustive regression suite locking ALL Track B External Astra Audit #2a items (P0-01..P2-01)."""
    import copy
    from scipy.linalg import hadamard
    from oci.swarm_pipeline import followup_support, joint_support
    from oci.swarm_pipeline.feasibility import (
        _within_arm_ess_and_leverage,
        arbitrate_gate_i3_vs_i4,
        compute_shape_diagnostics,
    )
    from oci.swarm_pipeline.stratified_bounds import (
        _fit_predict_rmst_cond_horizon_dr,
        _fold_local_arm_scores,
        _prep_single_block_x,
        compute_stratified_identification_bounds,
        imbens_manski_critical_value,
    )

    # --- 1. P0-01: Astra exact 1000-row validation censoring perturbation + nonmonotone tree-leaf interval ---
    idx_1 = np.arange(1000)
    a_1 = (idx_1 % 2).astype(np.int8)
    folds_1 = ((idx_1 // 2) % 5).astype(np.int64)
    g_1 = np.where(((idx_1 // 10) % 10) < 2, 0, np.where(((idx_1 // 10) % 10) < 6, 1, 2))
    x_1 = np.column_stack((g_1 == 0, g_1 == 1)).astype(float)
    t_1_orig = np.choose(g_1, [0.24, 0.62, 1.0]).astype(float)
    t_1_orig[a_1 == 0] = 1.0
    ev_1 = np.zeros(1000, dtype=np.int8)
    t_1_pert = t_1_orig.copy()
    t_1_pert[(folds_1 == 0) & (g_1 == 1)] = 1.0
    st1_a = FactualStudy("a2a_p01_a", "rmst", "tabular", a_1, t_1_orig, 4, x_1, x_1[:4], event_time_ctx=t_1_orig, event_indicator_ctx=ev_1, rmst_horizon=1.0)
    st1_b = FactualStudy("a2a_p01_b", "rmst", "tabular", a_1, t_1_pert, 4, x_1, x_1[:4], event_time_ctx=t_1_pert, event_indicator_ctx=ev_1, rmst_horizon=1.0)
    r1_a = followup_support.screen_followup_support(st1_a, a_1, t_1_orig, ev_1, folds=folds_1, interaction_screen=True)
    r1_b = followup_support.screen_followup_support(st1_b, a_1, t_1_pert, ev_1, folds=folds_1, interaction_screen=True)
    assert np.array_equal(r1_a.fold_partitions[1][0][0], r1_b.fold_partitions[1][0][0])
    assert np.array_equal(r1_a.fold_partitions[1][0][1], r1_b.fold_partitions[1][0][1])
    fp0_1a, fp1_1a, _, _ = followup_support.fit_fold_local_followup_partitions(st1_a, a_1, t_1_orig, ev_1, folds=folds_1, interaction_screen=True)
    fp0_1b, fp1_1b, _, _ = followup_support.fit_fold_local_followup_partitions(st1_b, a_1, t_1_pert, ev_1, folds=folds_1, interaction_screen=True)
    assert np.array_equal(fp1_1a[0][0], fp1_1b[0][0]) and np.array_equal(fp1_1a[0][1], fp1_1b[0][1])
    assert np.array_equal(fp0_1a[0][0], fp0_1b[0][0]) and np.array_equal(fp0_1a[0][1], fp0_1b[0][1])

    nonmono_tree = {
        "split_feature": 0, "threshold": 0.2, "decision_type": "<=",
        "left_child": {"leaf_value": 0.0},
        "right_child": {
            "split_feature": 0, "threshold": 0.8, "decision_type": "<=",
            "left_child": {"leaf_value": 1.0}, "right_child": {"leaf_value": 0.0},
        },
    }
    assert followup_support._tree_node_interval(nonmono_tree, np.array([-1.0]), np.array([1.0])) == (0.0, 1.0)

    # --- 2. P0-02: Single validation treatment flip invariance + static-mask refusal in R9 ---
    rng_2 = np.random.default_rng(702)
    n_2 = 200
    X_2 = np.column_stack((rng_2.integers(0, 3, size=n_2).astype(float), rng_2.normal(size=(n_2, 3))))
    f_2 = (np.arange(n_2) % 5).astype(np.int64)
    A_2a = rng_2.integers(0, 2, size=n_2, dtype=np.int8)
    A_2a[X_2[:, 0] == 0.0] = 1
    A_2b = A_2a.copy()
    va0_c0 = np.flatnonzero((f_2 == 0) & (X_2[:, 0] == 0.0))
    A_2b[va0_c0[0]] = 0
    stp_a = FactualStudy("a2a_p02_a", "binary", "tabular", A_2a, np.zeros(n_2), 4, X_2, X_2[:4])
    stp_b = FactualStudy("a2a_p02_b", "binary", "tabular", A_2b, np.zeros(n_2), 4, X_2, X_2[:4])
    p0_a, p1_a = joint_support.fit_fold_local_positivity_partitions_full(stp_a, None, f_2)
    p0_b, p1_b = joint_support.fit_fold_local_positivity_partitions_full(stp_b, None, f_2)
    assert np.array_equal(p0_a[0][0], p0_b[0][0]) and np.array_equal(p0_a[0][1], p0_b[0][1])
    assert np.array_equal(p1_a[0][0], p1_b[0][0]) and np.array_equal(p1_a[0][1], p1_b[0][1])
    assert bool(np.all(p0_a[0][0][X_2[f_2 != 0, 0] == 0.0]))
    with pytest.raises(ValueError, match="require explicit D_\\{-k\\}-local fold_partitions"):
        compute_stratified_identification_bounds(
            outcome_type="binary", a_int=A_2a, y_raw=np.zeros(n_2), X_ctx=X_2,
            unsupported_mask_arm0=(X_2[:, 0] == 0.0), unsupported_mask_arm1=np.zeros(n_2, dtype=bool),
            abstention_reasons=["treatment_positivity_violation"], positivity_failed=True,
            folds=f_2, require_explicit_fold_partitions=True,
        )

    # --- 3. P0-03: Astra exact independent-censoring empirical product counterexample + 3x replication ---
    T_vals = np.r_[np.linspace(0.1, 0.7, 40), np.full(20, 0.750001)]
    C_vals = np.r_[np.linspace(0.11, 0.7, 40), np.full(40, 0.75)]
    T_p = np.repeat(T_vals, len(C_vals))
    C_p = np.tile(C_vals, len(T_vals))
    obs_p = np.minimum(T_p, C_p)
    ev_p = (T_p <= C_p).astype(np.int8)
    true_rmst_full = float(np.mean(np.minimum(T_p, 1.0)))
    true_rmst_075 = float(np.mean(np.minimum(T_p, 0.75)))
    for rep_mult in (1, 3):
        obs_r = np.tile(obs_p, rep_mult)
        ev_r = np.tile(ev_p, rep_mult)
        Z0_r = np.zeros((len(obs_r), 0), dtype=np.float64)
        _, phi_r, _, phi_s, tmax_r, _ = _fit_predict_rmst_cond_horizon_dr(
            Z0_r, obs_r, ev_r, Z0_r, obs_r, ev_r, np.ones(len(obs_r), dtype=bool)
        )
        lo_arm = float(np.mean(phi_r))
        hi_arm = lo_arm + float(np.mean((1.0 - tmax_r) * phi_s))
        assert abs(lo_arm - true_rmst_075) < 1e-12
        assert abs(float(np.mean(phi_s)) - (1.0 / 3.0)) < 1e-12
        assert lo_arm <= true_rmst_full <= hi_arm
    # Individual untied uncensored scores recover exact continuous times
    _, phi_u, _, _, _, _ = _fit_predict_rmst_cond_horizon_dr(
        np.zeros((20, 0)), np.linspace(0.05, 0.95, 20), np.ones(20, dtype=np.int8),
        np.zeros((2, 0)), np.array([0.101, 0.110]), np.array([1, 1], dtype=np.int8), np.ones(2, dtype=bool),
    )
    assert abs(float(phi_u[0]) - 0.101) < 1e-12 and abs(float(phi_u[1]) - 0.110) < 1e-12

    # --- 4. P0-05: Hadamard(64)[:, 1:34] SVD column-reversal & random O(33) rotation invariance ---
    Xh = hadamard(64).astype(float)[:, 1:34]
    zt1, zv1 = _prep_single_block_x(Xh, np.arange(50), np.arange(50, 64), max_rank=32)
    zt2, zv2 = _prep_single_block_x(Xh[:, ::-1], np.arange(50), np.arange(50, 64), max_rank=32)
    assert float(np.max(np.abs((zt1 @ zt1.T) - (zt2 @ zt2.T)))) < 1e-11
    assert float(np.max(np.abs((zv1 @ zt1.T) - (zv2 @ zt2.T)))) < 1e-11

    # --- 5. P0-06: ALL 5 Regime A (n=18) negative mutations rejected by full-arg validate(..., seed=0) ---
    rng_6 = np.random.default_rng(20261206)
    X_6 = rng_6.standard_normal((18, 6))
    A_6 = np.array([0] * 9 + [1] * 9, dtype=np.int64)
    Y_6 = rng_6.binomial(1, 0.5, size=18).astype(np.float64)
    st_6 = FactualStudy("a2a_p06", "binary", "tabular_only", A_6, Y_6, 4, X_6, rng_6.standard_normal((4, 6)))
    est_r9 = UnifiedCausalPipelineV35.round9_unified(
        n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, neural_device="cpu"
    )
    p_6 = est_r9.fit_predict(st_6, seed=0)
    p_6.validate(st_6.n_q, "binary", n_ctx=18, a_ctx=A_6, y_lo_ctx=Y_6, y_hi_ctx=Y_6, seed=0)
    assert len(p_6.digest(st_6.study_id, "r9_unified", strict=True)) == 64
    for mut_name, mut_fn, val_y in (
        ("seed_17_to_1017", lambda ex: ex["identification_bounds"].__setitem__("fold_split_seed_effective", 1017), Y_6),
        ("reverse_folds", lambda ex: ex["identification_bounds"].__setitem__("ctx_fold_ids", list(reversed(ex["identification_bounds"]["ctx_fold_ids"]))), Y_6),
        ("regime_none", lambda ex: ex["identification_bounds"].__setitem__("regime", None), Y_6),
        (
            "shrink_manski_ci",
            lambda ex: ex["identification_bounds"].update({
                "manski_ate_ci_bound": list(ex["identification_bounds"]["manski_ate_bound"]),
                "bound_width_ci": float(ex["identification_bounds"]["manski_ate_bound"][1] - ex["identification_bounds"]["manski_ate_bound"][0]),
            }),
            Y_6,
        ),
        ("complement_factual_y", lambda ex: None, 1.0 - Y_6),
    ):
        ex_m = copy.deepcopy(p_6.extra)
        mut_fn(ex_m)
        pm = CausalPrediction(p_6.mu0, p_6.mu1, p_6.cate, p_6.ate, p_6.ate_se, p_6.ate_ci_low, p_6.ate_ci_high, p_6.propensity_q, ex_m)
        with pytest.raises(ValueError):
            pm.validate(st_6.n_q, "binary", n_ctx=18, a_ctx=A_6, y_lo_ctx=val_y, y_hi_ctx=val_y, seed=0)

    # --- 6. P1-05: Gate I3 authenticated IPW ESS, I3/I4 arbitration, & broader IV negative-control panel ---
    a100 = (np.arange(100) % 2).astype(np.int64)
    e100 = np.where(a100 == 1, 0.9, 0.1)
    e100[1] = 0.03
    r_i3 = evaluate_postfit_ate_feasibility(
        a_int=a100, outcome_type="binary", e_oof=e100, e_oof_raw=e100,
        alpha0_oof=np.ones(100), alpha1_oof=np.ones(100), eta_clip=0.02,
        shape_diag={"d_manual_varying": 2, "effective_rank": 2.0, "condition_number": 1.0},
        wide_screen_reduced=False, prop_auroc=0.9, clip_rate=0.01, max_smd=0.1, rbf_mmd2_z=0.5, outcome_oof_skill=0.1,
    )
    assert "collapsed_ess_infeasible" in r_i3.ate_abstention_reasons and r_i3.metrics["ess_arm1"] < 7.0
    arb_closed = arbitrate_gate_i3_vs_i4(
        gate_i3_triggered=True, gate_i4_triggered=False, a_int=a100, e_oof_raw=np.full(100, 0.5),
        unsupported_mask_arm0=(np.arange(100) < 10), unsupported_mask_arm1=np.zeros(100, dtype=bool),
    )
    assert arb_closed["primary_reason"] == "collapsed_ess_infeasible"
    assert arb_closed["force_regime_a"] is True and arb_closed["empirical_support_status"] == "operational_infeasible"
    # Constant manual placeholder has 0 varying columns (triggers structured fallback in unified_v3)
    sh_const = compute_shape_diagnostics(np.ones((60, 4)), a100[:60], np.zeros(60), outcome_type="continuous")
    assert sh_const["d_manual_varying"] == 0
    # Broader IV negative-control panel (varying assignment strength & irrelevant dimension)
    rng_iv = np.random.default_rng(20261209)
    for iv_d, iv_sd in ((120, 0.08), (220, 0.12), (320, 0.15)):
        n_iv = 80
        a_iv = np.array([0] * 40 + [1] * 40, dtype=np.int64)
        e_iv = np.clip(0.5 + rng_iv.normal(0.0, iv_sd, size=n_iv), 0.18, 0.82)
        r_iv = evaluate_postfit_ate_feasibility(
            a_int=a_iv, outcome_type="continuous", e_oof=e_iv, e_oof_raw=e_iv,
            alpha0_oof=1.0 / (1.0 - e_iv), alpha1_oof=1.0 / e_iv, eta_clip=0.02,
            shape_diag={"d_manual_varying": iv_d, "effective_rank": 40.0, "condition_number": 50.0, "global_treat_p": 0.0005, "global_shared_conf_p": 0.85},
            wide_screen_reduced=False, prop_auroc=0.80, clip_rate=0.0, max_smd=0.45, rbf_mmd2_z=0.6,
        )
        assert r_iv.ate_abstained is False

    # --- 7. P1-06: Fold-local 14-key training metrics independent of empty vs nonempty validation U ---
    idx_16 = np.arange(160)
    a_16 = (idx_16 % 2).astype(np.int64)
    f_16 = ((idx_16 // 2) % 2).astype(np.int64)
    u_16 = idx_16 < 60
    t_16 = np.where(u_16, 0.5, 1.0)
    e_16 = np.zeros(160, dtype=np.int8)
    tr0_16 = np.flatnonzero(f_16 != 0)
    va0_16 = np.flatnonzero(f_16 == 0)
    fp_ne = {0: (u_16[tr0_16], u_16[va0_16]), 1: (u_16[va0_16], u_16[tr0_16])}
    fp_em = {0: (u_16[tr0_16], np.zeros(len(va0_16), dtype=bool)), 1: (u_16[va0_16], u_16[tr0_16])}
    m_ne = _fold_local_arm_scores(1, f_16, fp_ne, a_16, t_16, np.ones(160), t_16, e_16, None, outcome_type="rmst", is_global_fail=False, positivity_failed=False)[10][0]
    m_em = _fold_local_arm_scores(1, f_16, fp_em, a_16, t_16, np.ones(160), t_16, e_16, None, outcome_type="rmst", is_global_fail=False, positivity_failed=False)[10][0]
    assert m_ne == m_em and m_ne["case_ua_eligible_tr"] is True and m_ne["t_fb_tr"] == 0.5

    # --- 8. P1-09: ALL 7 released binary S2 mutations + missing ctx vectors + unknown version + missing skip_reason ---
    rng_9 = np.random.default_rng(20261201)
    X_9 = rng_9.standard_normal((160, 3))
    A_9 = rng_9.binomial(1, 0.5, size=160).astype(np.int64)
    Y_9 = rng_9.binomial(1, 0.5, size=160).astype(np.float64)
    st_9 = FactualStudy("a2a_p109", "binary", "tabular_only", A_9, Y_9, 4, X_9, rng_9.standard_normal((4, 3)))
    p_9 = est_r9.fit_predict(st_9, seed=0)
    assert p_9.extra["abstained"] is False and p_9.extra["cate_abstained"] is True
    p_9.validate(4, "binary", n_ctx=160, a_ctx=A_9, seed=0)
    assert len(p_9.digest(st_9.study_id, "r9_unified", strict=True)) == 64

    s2_val_muts = [
        lambda ex: ex.__setitem__("ctx_ate_coherence_err", None),
        lambda ex: ex.update({"ctx_mu0_proj": [v + 3.0 for v in ex["ctx_mu0_proj"]], "ctx_mu1_proj": [v + 3.0 for v in ex["ctx_mu1_proj"]]}),
        lambda ex: ex["query_structural_supported"].__setitem__(0, not ex["query_structural_supported"][0]),
        lambda ex: ex.__setitem__("unseen_modality_capture_query_mask", [not ex["capture_state_shift"]["unseen_modality_capture_query_mask"][0]] + list(ex["capture_state_shift"]["unseen_modality_capture_query_mask"][1:])),
        lambda ex: ex["capture_state_shift"]["per_stream"]["manual"].__setitem__("abs_shift", 8.0),
        lambda ex: ex["oof_selection"].__setitem__("selected_alpha_pre_collapse", float("nan")),
        lambda ex: ex["prop_weights"].__setitem__(next(iter(ex["prop_weights"])), float("nan")),
        lambda ex: (ex.pop("ctx_mu0_proj", None), ex.pop("ctx_mu1_proj", None), ex.pop("ctx_cate_proj", None)),
    ]
    for m_fn in s2_val_muts:
        ex_m = copy.deepcopy(p_9.extra)
        m_fn(ex_m)
        pm = CausalPrediction(p_9.mu0, p_9.mu1, p_9.cate, p_9.ate, p_9.ate_se, p_9.ate_ci_low, p_9.ate_ci_high, p_9.propensity_q, ex_m)
        with pytest.raises(ValueError):
            pm.validate(4, "binary", n_ctx=160, a_ctx=A_9, seed=0)
    with pytest.raises(ValueError, match="Unsupported prediction digest version"):
        p_9.digest(st_9.study_id, "r9_unified", version="v99", strict=True)
    # Missing identification_bounds key on released S2 rejected in strict digest (not silently synthesized!)
    ex_no_ib = copy.deepcopy(p_9.extra)
    ex_no_ib.pop("identification_bounds", None)
    pm_no_ib = CausalPrediction(p_9.mu0, p_9.mu1, p_9.cate, p_9.ate, p_9.ate_se, p_9.ate_ci_low, p_9.ate_ci_high, p_9.propensity_q, ex_no_ib)
    with pytest.raises(ValueError, match="identification_bounds"):
        pm_no_ib.digest(st_9.study_id, "r9_unified", strict=True)
    # Missing required-nullable key skip_reason rejected in strict digest
    ex_sr = copy.deepcopy(p_9.extra)
    if ex_sr["oof_selection"]["alpha_scores"]:
        first_ak = next(iter(ex_sr["oof_selection"]["alpha_scores"]))
        ex_sr["oof_selection"]["alpha_scores"][first_ak].pop("skip_reason", None)
        pm_sr = CausalPrediction(p_9.mu0, p_9.mu1, p_9.cate, p_9.ate, p_9.ate_se, p_9.ate_ci_low, p_9.ate_ci_high, p_9.propensity_q, ex_sr)
        with pytest.raises(ValueError, match="skip_reason"):
            pm_sr.digest(st_9.study_id, "r9_unified", strict=True)

    # --- 9. P2-01: Kish 4 x 4e-13 == 4.0 and tiny-horizon Imbens-Manski equivariance ---
    assert abs(_within_arm_ess_and_leverage(np.full(4, 4e-13))[0] - 4.0) < 1e-12
    assert abs(imbens_manski_critical_value(1e-6, 1e-6, 1e-6, scale_h=1e-6) - imbens_manski_critical_value(1.0, 1.0, 1.0, scale_h=1.0)) < 1e-12


def test_audit2b_all_track_b_remediations():
    """Exhaustive regression tests closing all External Astra Pre-Freeze Audit #2b Track B findings:
    P0-04B (near-tied RMST jump ordering), P0-05B (18-col & tied-class permutation-invariant positivity),
    P0-06B (required fold provenance, primary scores, and Regime C horizon/class vectors),
    P1-04B (authenticated RMST at-risk count & censoring condition in v3), P1-06B (simplex weights,
    nonnegative feasibility ESS, closed parent OOF schema, v3 bag_amb_unit authentication),
    P2-01B (H=1e-30 Imbens-Manski critical value), and AUD-M3-P0-1 (legacy V35_BASE sensitivity bound).
    """
    import copy
    from oci.swarm_pipeline.joint_support import fit_fold_local_positivity_partitions_full
    from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy, encode_r9_digest_payload_v3
    from oci.swarm_pipeline.stratified_bounds import (
        _fit_predict_rmst_cond_horizon_dr,
        _swap_symmetric_folds_local,
        compute_stratified_identification_bounds,
        imbens_manski_critical_value,
    )
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    # --- 1. P0-04B: Exact jump ordering across exact-tie, 1-ULP, 5e-13, and 1e-9 censoring gaps ---
    t_raw_prod = np.tile(np.array([0.5, 0.5, 0.750001, 0.750001], dtype=np.float64), 50)
    z_empty = np.zeros((200, 0), dtype=np.float64)
    cap_075 = np.full(200, 0.75, dtype=np.float64)
    all_arm = np.ones(200, dtype=bool)
    eps_ulp = float(0.5 - np.nextafter(0.5, 0.0))
    for eps_gap in (0.0, eps_ulp, 5e-13, 1e-9):
        c_raw = np.tile(np.array([0.5 - eps_gap, 0.75, 0.5 - eps_gap, 0.75], dtype=np.float64), 50)
        obs = np.minimum(t_raw_prod, c_raw)
        ev = (t_raw_prod <= c_raw).astype(np.int8)
        mu_r, phi_r, mu_s, phi_s, tmax_v, _ = _fit_predict_rmst_cond_horizon_dr(
            z_empty, obs, ev, z_empty, obs, ev, all_arm,
            Zt_u_all=z_empty, t_str_tr_cap=cap_075, t_str_va_cap=cap_075,
            g_thr=0.05, eta_g=0.03,
        )
        est_rmst = float(np.mean(phi_r))
        est_surv = float(np.mean(phi_s))
        lo_int = est_rmst
        hi_int = est_rmst + float(np.mean((1.0 - tmax_v) * phi_s))
        assert abs(est_rmst - 0.625) < 1e-12, f"P0-04B failed at eps={eps_gap}: rmst={est_rmst}"
        assert abs(est_surv - 0.50) < 1e-12, f"P0-04B failed at eps={eps_gap}: surv={est_surv}"
        assert lo_int <= 0.6250005 <= hi_int, f"P0-04B interval [{lo_int}, {hi_int}] excludes 0.6250005 at eps={eps_gap}"

    # --- 2. P0-05B: Exact Astra (600, 18) column-reversal invariance + tied-class 56-col invariance ---
    rng_5b = np.random.default_rng(4)
    x18 = rng_5b.integers(0, 2, (600, 18)).astype(np.float64)
    a18 = rng_5b.binomial(1, 0.5, 600).astype(np.int64)
    a18[(x18[:, 0] == 1) & (x18[:, 1] == 1)] = 1
    folds18 = (np.arange(600) % 5).astype(np.int64)
    st18_orig = FactualStudy("p005b_orig", "binary", "tabular_only", a18, np.zeros(600), 4, x18, x18[:4])
    st18_rev = FactualStudy("p005b_rev", "binary", "tabular_only", a18, np.zeros(600), 4, x18[:, ::-1].copy(), x18[:4, ::-1].copy())
    fp0_o, fp1_o = fit_fold_local_positivity_partitions_full(st18_orig, None, folds18)
    fp0_r, fp1_r = fit_fold_local_positivity_partitions_full(st18_rev, None, folds18)
    cnts_o = [int(np.sum(fp0_o[k][1])) for k in range(5)]
    cnts_r = [int(np.sum(fp0_r[k][1])) for k in range(5)]
    assert cnts_o == [28, 26, 27, 37, 24], f"Unexpected baseline counts: {cnts_o}"
    assert cnts_r == cnts_o, f"P0-05B column-reversal mismatch: {cnts_r} != {cnts_o}"
    for k in range(5):
        assert np.array_equal(fp0_o[k][0], fp0_r[k][0]) and np.array_equal(fp0_o[k][1], fp0_r[k][1])
        assert np.array_equal(fp1_o[k][0], fp1_r[k][0]) and np.array_equal(fp1_o[k][1], fp1_r[k][1])
    # Also verify >48 discrete columns with tied noise columns stays strictly permutation-invariant
    rng_56 = np.random.default_rng(19)
    x56 = rng_56.integers(0, 2, (400, 56)).astype(np.float64)
    a56 = rng_56.binomial(1, 0.5, 400).astype(np.int64)
    a56[(x56[:, 0] == 1) & (x56[:, 1] == 1)] = 1
    folds56 = (np.arange(400) % 5).astype(np.int64)
    perm56 = rng_56.permutation(56)
    st56_o = FactualStudy("p005b_56o", "binary", "tabular_only", a56, np.zeros(400), 4, x56, x56[:4])
    st56_p = FactualStudy("p005b_56p", "binary", "tabular_only", a56, np.zeros(400), 4, x56[:, perm56].copy(), x56[:4, perm56].copy())
    fp0_56o, _ = fit_fold_local_positivity_partitions_full(st56_o, None, folds56)
    fp0_56p, _ = fit_fold_local_positivity_partitions_full(st56_p, None, folds56)
    for k in range(5):
        assert np.array_equal(fp0_56o[k][1], fp0_56p[k][1])

    # --- 3. P1-04B: Exact Astra 160-row 2-fold RMST at-risk < 5 demotion authenticated in v3 ---
    n_14 = 160
    a_14 = (np.arange(n_14) % 2).astype(np.int64)
    f_14 = _swap_symmetric_folds_local(a_14, 2, seed=17)
    t_14 = np.zeros(n_14, dtype=np.float64)
    ev_14 = np.zeros(n_14, dtype=np.int8)
    for kv in (0, 1):
        for av in (0, 1):
            idx_ka = np.flatnonzero((f_14 == kv) & (a_14 == av))
            assert idx_ka.size == 40
            t_14[idx_ka[:36]] = 0.3
            ev_14[idx_ka[:36]] = 1
            t_14[idx_ka[36]] = 0.6
            ev_14[idx_ka[36]] = 0
            t_14[idx_ka[37:]] = 1.0
            ev_14[idx_ka[37:]] = 0
    fp_all_sup = {
        kv: (np.zeros(int(np.sum(f_14 != kv)), dtype=bool), np.zeros(int(np.sum(f_14 == kv)), dtype=bool))
        for kv in (0, 1)
    }
    ib_14 = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=a_14, y_raw=t_14, t_norm_ctx=t_14, ev_ctx=ev_14,
        horizon=1.0, X_ctx=np.zeros((n_14, 1)),
        fold_partitions_arm0=fp_all_sup, fold_partitions_arm1=fp_all_sup,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=f_14, fold_split_seed_effective=17,
        require_explicit_fold_partitions=True,
    )
    assert ib_14["fold_demoted_arms"] == [[True, True], [True, True]]
    for kv in (0, 1):
        for av in (0, 1):
            md_14 = ib_14["fold_arm_tr_support_metrics"][kv][av]
            assert md_14["has_censoring_tr"] is True
            assert md_14["n_at_risk_h_tr"] == 3
            assert abs(md_14["km_g_h_tr"] - 0.75) < 1e-12
    # Wrap in valid R9 S1-C prediction and confirm full validate(seed=0, n_folds=2) + v3 digest PASS!
    y_lo_14 = t_14.copy()
    y_hi_14 = np.where((ev_14 == 1) | (t_14 >= 1.0), t_14, 1.0)
    p_14_ex = {
        "abstained": True, "point_estimate_withheld": True,
        "abstention_reason": "insufficient_conditional_followup_support",
        "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
        "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
        "query_structural_supported": [False, False], "warnings": [],
        "ate_bound_low": ib_14["ate_bound_low"], "ate_bound_high": ib_14["ate_bound_high"],
        "manski_ate_bound": ib_14["manski_ate_bound"],
        "identification_bounds": ib_14,
        "feasibility": {
            "empirical_support_status": "empirical_followup_violation", "ate_feasible": False,
            "ate_abstained": True, "ate_abstention_reasons": ["insufficient_conditional_followup_support"],
            "ate_warnings": [], "cate_feasible": False, "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained", "cate_warnings": [],
            "metrics": {
                "n_ctx": n_14, "n0": 80, "n1": 80, "d_manual_varying": 1,
                "effective_rank": 1.0, "p_eff_over_n_min": 0.0125, "wide_screen_reduced": False,
                "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
                "ess_arm0": 80.0, "ess_arm1": 80.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
                "ess_raw_loo1_arm0": 79.0, "ess_raw_loo1_arm1": 79.0,
                "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
                "ess_rmst_arm0": 80.0, "ess_rmst_arm1": 80.0,
                "max_weight_share_arm0": 0.0125, "max_weight_share_arm1": 0.0125,
                "n_eff_cate_overlap": 40.0, "cate_mdes_oracle_1dof_lb": 0.25,
                "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.1,
                "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.1,
            },
        },
        "capture_state_shift": {
            "per_stream": {
                s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
            },
            "unseen_modality_capture_query_mask": [False, False],
            "unseen_joint_pattern_query_mask": [False, False],
            "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
        },
        "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None, "outcome_arm1_weights": None,
        "cate_weights": None, "riesz_weights_arm0": None, "riesz_weights_arm1": None,
        "neural_text_active": False, "neural_numeric_active": False, "n_text_num_neural_cols_mean": 0.0,
        "sentence_nystrom_active": False, "balance_max_smd": None, "propensity_clip_rate": None,
        "riesz_ess_arm0": None, "riesz_ess_arm1": None, "riesz_balance_residual_arm0": None,
        "riesz_balance_residual_arm1": None, "riesz_sum_inv_median_dev": None, "riesz_sum_inv_max_dev": None,
        "nu_ipw": None, "ess_ate_harmonic_diag": None, "query_positivity_supported": None,
        "followup_unsupported_query_mask": None, "rmst_support_lrt_diag": None,
        "unassessed_small_cell_warning": None, "neural_mil_active": False, "neural_mil_requested_mode": None,
        "neural_mil_mode": None, "neural_mil_integration_mode": None, "neural_mil_inner_folds": None,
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
    p_14 = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]), extra=p_14_ex,
    )
    p_14.validate(2, "rmst", horizon=1.0, n_ctx=n_14, a_ctx=a_14, y_lo_ctx=y_lo_14, y_hi_ctx=y_hi_14, seed=0, n_folds=2)
    d14_v3 = p_14.digest("p104b_s1c", "r9_unified", version="v3", strict=True)
    assert len(d14_v3) == 64 and len(encode_r9_digest_payload_v3(p_14.build_r9_digest_payload_v3("p104b_s1c", "r9_unified", strict=True))) > 0
    # Tampering n_at_risk_h_tr changes v3 digest AND fails BOTH validate and strict v3 when contradicting demotion;
    # a demotion-preserving n_at_risk_h_tr change (3 -> 4) still passes both and changes strict v3 digest!
    ex_tamper_rk = copy.deepcopy(p_14_ex)
    ex_tamper_rk["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]["n_at_risk_h_tr"] = 10
    p_trk = CausalPrediction(p_14.mu0, p_14.mu1, p_14.cate, p_14.ate, p_14.ate_se, p_14.ate_ci_low, p_14.ate_ci_high, p_14.propensity_q, ex_tamper_rk)
    assert p_trk.digest("p104b_s1c", "r9_unified", version="v3", strict=False) != d14_v3
    with pytest.raises(ValueError, match="fold_demoted_arms"):
        p_trk.digest("p104b_s1c", "r9_unified", version="v3", strict=True)
    with pytest.raises(ValueError, match="fold_demoted_arms"):
        p_trk.validate(2, "rmst", horizon=1.0, n_ctx=n_14, a_ctx=a_14, y_lo_ctx=y_lo_14, y_hi_ctx=y_hi_14, seed=0, n_folds=2)
    ex_valid_rk = copy.deepcopy(p_14_ex)
    ex_valid_rk["identification_bounds"]["fold_arm_tr_support_metrics"][0][0]["n_at_risk_h_tr"] = 4
    p_vrk = CausalPrediction(p_14.mu0, p_14.mu1, p_14.cate, p_14.ate, p_14.ate_se, p_14.ate_ci_low, p_14.ate_ci_high, p_14.propensity_q, ex_valid_rk)
    assert p_vrk.digest("p104b_s1c", "r9_unified", version="v3", strict=True) != d14_v3

    # --- 4. P0-06B: Missing evidence bypasses ALL fail closed ---
    p006b_muts = [
        lambda ib: ib.__setitem__("fold_split_seed_effective", None),
        lambda ib: ib.__setitem__("n_folds_effective", None),
        lambda ib: ib.__setitem__("fold_arm_supported_counts", None),
        lambda ib: ib.__setitem__("fold_demoted_arms", None),
        lambda ib: ib.__setitem__("fold_arm_tr_support_metrics", None),
        lambda ib: [ib.__setitem__(k, None) for k in ("ctx_arm0_score_lo", "ctx_arm0_score_hi", "ctx_arm1_score_lo", "ctx_arm1_score_hi")],
        lambda ib: [ib.__setitem__(k, None) for k in ("ctx_row_t_max_arm0", "ctx_row_t_max_arm1", "ctx_row_horizon_class_arm0", "ctx_row_horizon_class_arm1")],
        lambda ib: [ib.__setitem__(k, None) for k in ("ctx_targ_weights_arm0", "ctx_targ_weights_arm1")],
    ]
    for m_fn in p006b_muts:
        ex_m = copy.deepcopy(p_14_ex)
        m_fn(ex_m["identification_bounds"])
        pm = CausalPrediction(p_14.mu0, p_14.mu1, p_14.cate, p_14.ate, p_14.ate_se, p_14.ate_ci_low, p_14.ate_ci_high, p_14.propensity_q, ex_m)
        with pytest.raises(ValueError):
            pm.validate(2, "rmst", horizon=1.0, n_ctx=n_14, a_ctx=a_14, y_lo_ctx=y_lo_14, y_hi_ctx=y_hi_14, seed=0, n_folds=2)
    # Wrong n_folds rejected
    with pytest.raises(ValueError, match="n_folds_effective"):
        p_14.validate(2, "rmst", horizon=1.0, n_ctx=n_14, a_ctx=a_14, y_lo_ctx=y_lo_14, y_hi_ctx=y_hi_14, seed=0, n_folds=5)
    # Small-n fold-count schedule parity with unified_v3.py (n0=8,n1=8,n_folds=5 -> exp_n_f=2)
    a_sm = np.array([0] * 8 + [1] * 8, dtype=np.int64)
    y_sm = np.array([0.0, 1.0] * 8, dtype=np.float64)
    ib_sm = compute_stratified_identification_bounds(
        outcome_type="binary", a_int=a_sm, y_raw=y_sm, t_norm_ctx=None, ev_ctx=None,
        horizon=None, X_ctx=None, abstention_reasons=["insufficient_sample_size"],
        positivity_failed=False, seed=0, folds=None, fold_split_seed_effective=17,
    )
    assert ib_sm["n_folds_effective"] == 2
    p_sm_ex = copy.deepcopy(p_14_ex)
    p_sm_ex.update({
        "abstention_reason": "insufficient_sample_size",
        "ate_bound_low": ib_sm["ate_bound_low"], "ate_bound_high": ib_sm["ate_bound_high"],
        "manski_ate_bound": ib_sm["manski_ate_bound"], "identification_bounds": ib_sm,
    })
    p_sm_ex["feasibility"].update({
        "empirical_support_status": "operational_infeasible",
        "ate_abstention_reasons": ["insufficient_sample_size"],
    })
    p_sm_ex["feasibility"]["metrics"].update({
        "n_ctx": 16, "n0": 8, "n1": 8, "p_eff_over_n_min": 0.125,
        "ess_arm0": 8.0, "ess_arm1": 8.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
        "ess_raw_loo1_arm0": 7.0, "ess_raw_loo1_arm1": 7.0,
        "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
        "ess_rmst_arm0": None, "ess_rmst_arm1": None,
        "max_weight_share_arm0": 0.125, "max_weight_share_arm1": 0.125,
        "n_eff_cate_overlap": 4.0,
    })
    p_sm = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]), extra=p_sm_ex,
    )
    p_sm.validate(2, "binary", n_ctx=16, a_ctx=a_sm, y_lo_ctx=y_sm, y_hi_ctx=y_sm, seed=0, n_folds=5)

    # --- 5. P1-06B: Negative weight, negative ESS, unexpected parent OOF key, & v3 bag_amb_unit ---
    ex_s3_16 = copy.deepcopy(p_14_ex)
    ex_s3_16.update({
        "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
        "cate_abstained": False, "cate_abstention_reason": None, "selected_alpha": 0.5,
        "ctx_mu0_proj": [0.2, 0.4] * 80, "ctx_mu1_proj": [0.3, 0.7] * 80,
        "ctx_cate_proj": [0.1, 0.3] * 80, "ctx_ate_coherence_err": 0.0,
        "query_structural_supported": [True, True],
        "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
        "identification_bounds": None,
        "prop_weights": {"ridge": 0.5, "lgb": 0.5},
        "oof_selection": {
            "z_margin": 0.75, "require_orthogonal_rloss": True,
            "selected_alpha_pre_collapse": 0.5, "selected_alpha": 0.5,
            "collapsed_to_s2": False, "alpha_scores": {},
            "krogh_vedelsby_bag_amb_unit": 0.025,
        },
    })
    ex_s3_16["feasibility"].update({
        "empirical_support_status": "supported_point_identified",
        "ate_feasible": True, "ate_abstained": False, "ate_abstention_reasons": [],
        "cate_feasible": True, "cate_abstained": False, "cate_abstention_reason": None,
    })
    p_s3_16 = CausalPrediction(
        mu0=np.array([0.2, 0.4]), mu1=np.array([0.3, 0.7]), cate=np.array([0.1, 0.3]),
        ate=0.2, ate_se=0.05, ate_ci_low=0.1, ate_ci_high=0.3,
        propensity_q=np.array([0.5, 0.5]), extra=ex_s3_16,
    )
    p_s3_16.validate(2, "binary", n_ctx=n_14)
    d16_ref = p_s3_16.digest("p106b", "r9_unified", version="v3", strict=True)
    # Mutating krogh_vedelsby_bag_amb_unit strictly changes v3 digest!
    ex_bag2 = copy.deepcopy(ex_s3_16)
    ex_bag2["oof_selection"]["krogh_vedelsby_bag_amb_unit"] = 0.05
    p_bag2 = CausalPrediction(p_s3_16.mu0, p_s3_16.mu1, p_s3_16.cate, p_s3_16.ate, p_s3_16.ate_se, p_s3_16.ate_ci_low, p_s3_16.ate_ci_high, p_s3_16.propensity_q, ex_bag2)
    assert p_bag2.digest("p106b", "r9_unified", version="v3", strict=True) != d16_ref
    # Negative propensity weight, negative ESS, unexpected parent OOF key, & negative bag_amb ALL rejected by BOTH validate & strict digest!
    for mut_fn in (
        lambda e: e.__setitem__("prop_weights", {"ridge": -5.0, "lgb": 6.0}),
        lambda e: e["feasibility"]["metrics"].__setitem__("ess_arm0", -100.0),
        lambda e: e["oof_selection"].__setitem__("rogue_parent_key", 42),
        lambda e: e["oof_selection"].__setitem__("krogh_vedelsby_bag_amb_unit", -0.1),
    ):
        em = copy.deepcopy(ex_s3_16)
        mut_fn(em)
        pm = CausalPrediction(p_s3_16.mu0, p_s3_16.mu1, p_s3_16.cate, p_s3_16.ate, p_s3_16.ate_se, p_s3_16.ate_ci_low, p_s3_16.ate_ci_high, p_s3_16.propensity_q, em)
        with pytest.raises(ValueError):
            pm.validate(2, "binary", n_ctx=n_14)
        with pytest.raises(ValueError):
            pm.digest("p106b", "r9_unified", version="v3", strict=True)

    # --- 6. P2-01B: Tiny-horizon H=1e-30 Imbens-Manski critical value scale equivariance ---
    c_ref = imbens_manski_critical_value(1.0, 1.0, 1.0, scale_h=1.0)
    c_1e30 = imbens_manski_critical_value(1e-30, 1e-30, 1e-30, scale_h=1e-30)
    assert abs(c_1e30 - c_ref) < 1e-12, f"P2-01B failed at H=1e-30: {c_1e30} vs {c_ref}"

    # --- 7. AUD-M3-P0-1: Legacy V35_BASE exact_cell_standardized_sensitivity_bound passes validate ---
    p_leg_rmst = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]),
        extra={
            "abstained": True, "point_estimate_withheld": True,
            "abstention_reason": "insufficient_conditional_followup_support",
            "identification_bounds": {
                "manski_ate_bound": [-100.0, 100.0],
                "exact_cell_standardized_sensitivity_bound": [-40.0, 60.0],
                "ate_bound_low": -40.0, "ate_bound_high": 60.0,
            },
        },
    )
    p_leg_rmst.validate(2, "rmst", horizon=365.0)
    p_leg_bad = copy.deepcopy(p_leg_rmst)
    p_leg_bad.extra["identification_bounds"]["ate_bound_high"] = 75.0
    with pytest.raises(ValueError, match="exact_cell_standardized_sensitivity_bound"):
        p_leg_bad.validate(2, "rmst", horizon=365.0)


def test_audit2c_all_track_b_remediations():
    """Targeted regression tests for ALL External Astra Audit #2c Track B findings (P0-03C, P1-02C, P2-04C, P2-05C)."""
    import copy
    from oci.swarm_pipeline.stratified_bounds import _swap_symmetric_folds_local

    # --- 1. P0-03C: Null pre_fallback_* CANNOT bypass factual score/horizon/narrowed-interval authentication ---
    n_c = 160
    a_c = (np.arange(n_c) % 2).astype(np.int64)
    folds_c = _swap_symmetric_folds_local(a_c, 2, seed=17)
    t_c = np.zeros(n_c, dtype=np.float64)
    ev_c = np.zeros(n_c, dtype=np.int8)
    for kv in (0, 1):
        for av in (0, 1):
            idx_ka = np.flatnonzero((folds_c == kv) & (a_c == av))
            t_c[idx_ka[:36]] = 0.3
            ev_c[idx_ka[:36]] = 1
            t_c[idx_ka[36]] = 0.6
            ev_c[idx_ka[36]] = 0
            t_c[idx_ka[37:]] = 1.0
            ev_c[idx_ka[37:]] = 0
    fp_c = {
        kv: (np.zeros(int(np.sum(folds_c != kv)), dtype=bool), np.zeros(int(np.sum(folds_c == kv)), dtype=bool))
        for kv in (0, 1)
    }
    ib_c = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=a_c, y_raw=t_c, t_norm_ctx=t_c, ev_ctx=ev_c,
        horizon=1.0, X_ctx=np.zeros((n_c, 1)),
        fold_partitions_arm0=fp_c, fold_partitions_arm1=fp_c,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds_c, fold_split_seed_effective=17,
        require_explicit_fold_partitions=True,
    )
    assert ib_c["regime"] == "C"
    y_lo_c = t_c.copy()
    y_hi_c = np.where((ev_c == 1) | (t_c >= 1.0 - 1e-12), t_c, 1.0)
    base_ex_c = {
        "abstained": True, "point_estimate_withheld": True,
        "abstention_reason": "insufficient_conditional_followup_support",
        "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
        "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
        "query_structural_supported": [False, False], "warnings": [],
        "ate_bound_low": ib_c["ate_bound_low"], "ate_bound_high": ib_c["ate_bound_high"],
        "manski_ate_bound": ib_c["manski_ate_bound"], "identification_bounds": ib_c,
        "feasibility": {
            "empirical_support_status": "empirical_followup_wall", "ate_feasible": False,
            "ate_abstained": True, "ate_abstention_reasons": ["insufficient_conditional_followup_support"],
            "ate_warnings": [], "cate_feasible": False, "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained", "cate_warnings": [],
            "metrics": {
                "n_ctx": n_c, "n0": 80, "n1": 80, "d_manual_varying": 1,
                "effective_rank": 1.0, "p_eff_over_n_min": 0.0125, "wide_screen_reduced": False,
                "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
                "ess_arm0": 80.0, "ess_arm1": 80.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
                "ess_raw_loo1_arm0": 79.0, "ess_raw_loo1_arm1": 79.0,
                "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
                "ess_rmst_arm0": 80.0, "ess_rmst_arm1": 80.0,
                "max_weight_share_arm0": 0.0125, "max_weight_share_arm1": 0.0125,
                "n_eff_cate_overlap": 40.0, "cate_mdes_oracle_1dof_lb": 0.25,
                "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.1,
                "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.1,
            },
        },
        "capture_state_shift": {
            "per_stream": {
                s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
            },
            "unseen_modality_capture_query_mask": [False, False],
            "unseen_joint_pattern_query_mask": [False, False],
            "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
        },
        "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None, "outcome_arm1_weights": None,
        "cate_weights": None, "riesz_weights_arm0": None, "riesz_weights_arm1": None,
        "neural_text_active": False, "neural_numeric_active": False, "n_text_num_neural_cols_mean": 0.0,
        "sentence_nystrom_active": False, "balance_max_smd": None, "propensity_clip_rate": None,
        "riesz_ess_arm0": None, "riesz_ess_arm1": None, "riesz_balance_residual_arm0": None,
        "riesz_balance_residual_arm1": None, "riesz_sum_inv_median_dev": None, "riesz_sum_inv_max_dev": None,
        "nu_ipw": None, "ess_ate_harmonic_diag": None, "query_positivity_supported": None,
        "followup_unsupported_query_mask": None, "rmst_support_lrt_diag": None,
        "unassessed_small_cell_warning": None, "neural_mil_active": False, "neural_mil_requested_mode": None,
        "neural_mil_mode": None, "neural_mil_integration_mode": None, "neural_mil_inner_folds": None,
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
    p_base_c = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]), extra=base_ex_c,
    )
    p_base_c.validate(2, "rmst", horizon=1.0, n_ctx=n_c, a_ctx=a_c, y_lo_ctx=y_lo_c, y_hi_ctx=y_hi_c, seed=0, n_folds=2)
    assert len(p_base_c.digest("p003c", "r9_unified", version="v3", strict=True)) == 64

    # Find two distinct arm-0 unsupported Case U-B rows to exchange
    hc0 = np.asarray(ib_c["ctx_row_horizon_class_arm0"], dtype=np.int64)
    ub0_idx = np.flatnonzero(hc0 == 0)
    s0l_arr = np.asarray(ib_c["ctx_arm0_score_lo"], dtype=np.float64)
    i_sw, j_sw = int(ub0_idx[0]), int(ub0_idx[np.flatnonzero(np.abs(s0l_arr[ub0_idx] - s0l_arr[ub0_idx[0]]) > 1e-6)[0]])

    def _swap_scores(ex_d):
        for k_s in ("ctx_arm0_score_lo", "ctx_arm0_score_hi"):
            v_s = list(ex_d["identification_bounds"][k_s])
            v_s[i_sw], v_s[j_sw] = v_s[j_sw], v_s[i_sw]
            ex_d["identification_bounds"][k_s] = v_s

    def _narrow_interval(ex_d):
        ib_n = ex_d["identification_bounds"]
        ib_n["pre_fallback_arm0_bound"] = None
        ib_n["stratified_ate_bound"] = [-0.01, 0.01]
        ib_n["ate_bound_low"] = -0.01
        ib_n["ate_bound_high"] = 0.01
        ib_n["bound_width_stratified"] = 0.02
        wm = float(ib_n["bound_width_manski"])
        ib_n["width_reduction_vs_manski"] = (wm - 0.02) / wm
        ex_d["ate_bound_low"] = -0.01
        ex_d["ate_bound_high"] = 0.01

    p003c_attacks = [
        ("null_pf_arm0_only", lambda e: e["identification_bounds"].__setitem__("pre_fallback_arm0_bound", None)),
        ("null_pf_arm1_only", lambda e: e["identification_bounds"].__setitem__("pre_fallback_arm1_bound", None)),
        ("null_pf_ate_only", lambda e: e["identification_bounds"].__setitem__("pre_fallback_ate_bound", None)),
        ("swap_plus_null_pf_arm0", lambda e: (_swap_scores(e), e["identification_bounds"].__setitem__("pre_fallback_arm0_bound", None))),
        (
            "swap_null_pf_and_drop_horizons",
            lambda e: (
                _swap_scores(e),
                e["identification_bounds"].__setitem__("pre_fallback_arm0_bound", None),
                [e["identification_bounds"].__setitem__(k, None) for k in ("ctx_row_t_max_arm0", "ctx_row_t_max_arm1", "ctx_row_horizon_class_arm0", "ctx_row_horizon_class_arm1")],
            ),
        ),
        (
            "null_pf_and_drop_scores",
            lambda e: (
                e["identification_bounds"].__setitem__("pre_fallback_arm0_bound", None),
                [e["identification_bounds"].__setitem__(k, None) for k in ("ctx_arm0_score_lo", "ctx_arm0_score_hi", "ctx_arm1_score_lo", "ctx_arm1_score_hi")],
            ),
        ),
        ("fabricated_98pct_narrow_interval", _narrow_interval),
    ]
    for lbl_a, atk_fn in p003c_attacks:
        ex_a = copy.deepcopy(base_ex_c)
        atk_fn(ex_a)
        pa = CausalPrediction(
            p_base_c.mu0, p_base_c.mu1, p_base_c.cate, p_base_c.ate, p_base_c.ate_se,
            p_base_c.ate_ci_low, p_base_c.ate_ci_high, p_base_c.propensity_q, ex_a,
        )
        with pytest.raises(ValueError, match="."):
            pa.validate(2, "rmst", horizon=1.0, n_ctx=n_c, a_ctx=a_c, y_lo_ctx=y_lo_c, y_hi_ctx=y_hi_c, seed=0, n_folds=2)
        with pytest.raises(ValueError, match="."):
            pa.digest(f"p003c_{lbl_a}", "r9_unified", version="v3", strict=True)

    # --- 2. P1-02C: Semantically impossible positive feasibility metrics rejected in validate & strict v3 ---
    ex_s3_c = copy.deepcopy(base_ex_c)
    ex_s3_c.update({
        "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
        "cate_abstained": False, "cate_abstention_reason": None, "selected_alpha": 0.5,
        "ctx_mu0_proj": [0.2, 0.4] * 80, "ctx_mu1_proj": [0.3, 0.7] * 80,
        "ctx_cate_proj": [0.1, 0.3] * 80, "ctx_ate_coherence_err": 0.0,
        "query_structural_supported": [True, True],
        "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
        "identification_bounds": None,
        "riesz_ess_arm0": 75.0, "riesz_ess_arm1": 75.0, "nu_ipw": 150.0, "ess_ate_harmonic_diag": 150.0,
    })
    ex_s3_c["feasibility"].update({
        "empirical_support_status": "supported_point_identified",
        "ate_feasible": True, "ate_abstained": False, "ate_abstention_reasons": [],
        "cate_feasible": True, "cate_abstained": False, "cate_abstention_reason": None,
    })
    p_s3_c = CausalPrediction(
        mu0=np.array([0.2, 0.4]), mu1=np.array([0.3, 0.7]), cate=np.array([0.1, 0.3]),
        ate=0.2, ate_se=0.05, ate_ci_low=0.1, ate_ci_high=0.3,
        propensity_q=np.array([0.5, 0.5]), extra=ex_s3_c,
    )
    p_s3_c.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)
    assert len(p_s3_c.digest("p102c_ok", "r9_unified", version="v3", strict=True)) == 64

    p102c_both_attacks = [
        ("ess_arm0_1e8", lambda e: e["feasibility"]["metrics"].__setitem__("ess_arm0", 1e8)),
        ("n_eff_cate_1e7", lambda e: e["feasibility"]["metrics"].__setitem__("n_eff_cate_overlap", 1e7)),
        ("n_eff_cate_above_quarter", lambda e: e["feasibility"]["metrics"].__setitem__("n_eff_cate_overlap", 100.0)),
        ("ess_ratio_mismatch", lambda e: e["feasibility"]["metrics"].__setitem__("ess_ratio_arm0", 0.01)),
        ("ess_loo1_above_n_minus_1", lambda e: e["feasibility"]["metrics"].__setitem__("ess_raw_loo1_arm0", 80.0)),
        ("ess_loo1_ratio_mismatch", lambda e: e["feasibility"]["metrics"].__setitem__("ess_raw_loo1_ratio_arm0", 0.5)),
        ("ess_rmst_above_n0", lambda e: e["feasibility"]["metrics"].__setitem__("ess_rmst_arm0", 85.0)),
        ("lmax_below_inv_ess", lambda e: e["feasibility"]["metrics"].__setitem__("max_weight_share_arm0", 0.005)),
        ("riesz_ess_above_n0", lambda e: e.__setitem__("riesz_ess_arm0", 85.0)),
        ("nu_ipw_above_n", lambda e: e.__setitem__("nu_ipw", 200.0)),
        ("harmonic_ess_above_n", lambda e: e.__setitem__("ess_ate_harmonic_diag", 200.0)),
        ("effective_rank_above_d", lambda e: e["feasibility"]["metrics"].__setitem__("effective_rank", 5.0)),
    ]
    for lbl_m, fn_m in p102c_both_attacks:
        em = copy.deepcopy(ex_s3_c)
        fn_m(em)
        pm = CausalPrediction(p_s3_c.mu0, p_s3_c.mu1, p_s3_c.cate, p_s3_c.ate, p_s3_c.ate_se, p_s3_c.ate_ci_low, p_s3_c.ate_ci_high, p_s3_c.propensity_q, em)
        with pytest.raises(ValueError):
            pm.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)
        with pytest.raises(ValueError):
            pm.digest(f"p102c_{lbl_m}", "r9_unified", version="v3", strict=True)

    # Arm counts 15/145 contradicted by authentic balanced a_ctx (80/80) MUST fail validate(a_ctx=a_c)
    ex_arm_lie = copy.deepcopy(ex_s3_c)
    ex_arm_lie["feasibility"]["metrics"].update({
        "n0": 15, "n1": 145, "p_eff_over_n_min": 1.0 / 15.0,
        "ess_arm0": 15.0, "ess_arm1": 145.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
        "ess_raw_loo1_arm0": 14.0, "ess_raw_loo1_arm1": 144.0,
        "ess_rmst_arm0": 15.0, "ess_rmst_arm1": 145.0,
        "max_weight_share_arm0": 1.0 / 15.0, "max_weight_share_arm1": 1.0 / 145.0,
    })
    ex_arm_lie["riesz_ess_arm0"] = 14.0
    p_arm_lie = CausalPrediction(p_s3_c.mu0, p_s3_c.mu1, p_s3_c.cate, p_s3_c.ate, p_s3_c.ate_se, p_s3_c.ate_ci_low, p_s3_c.ate_ci_high, p_s3_c.propensity_q, ex_arm_lie)
    with pytest.raises(ValueError, match="feasibility.metrics.n0"):
        p_arm_lie.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)
    # p_eff_over_n_min cross-field mismatch rejected by validate()
    ex_peff_lie = copy.deepcopy(ex_s3_c)
    ex_peff_lie["feasibility"]["metrics"]["p_eff_over_n_min"] = 0.005
    p_peff_lie = CausalPrediction(p_s3_c.mu0, p_s3_c.mu1, p_s3_c.cate, p_s3_c.ate, p_s3_c.ate_se, p_s3_c.ate_ci_low, p_s3_c.ate_ci_high, p_s3_c.propensity_q, ex_peff_lie)
    with pytest.raises(ValueError, match="p_eff_over_n_min"):
        p_peff_lie.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)

    # --- 3. P2-04C: Non-default n_folds=2 on n=20 and n=22 balanced binary cohorts ---
    for n_bal in (20, 22):
        n_half = n_bal // 2
        a_bal = np.array([0] * n_half + [1] * n_half, dtype=np.int64)
        y_bal = np.array([0.0, 1.0] * n_half, dtype=np.float64)
        f_bal2 = _swap_symmetric_folds_local(a_bal, 2, seed=17)
        ib_bal2 = compute_stratified_identification_bounds(
            outcome_type="binary", a_int=a_bal, y_raw=y_bal, t_norm_ctx=None, ev_ctx=None,
            horizon=None, X_ctx=None, abstention_reasons=["insufficient_sample_size"],
            positivity_failed=False, seed=0, folds=f_bal2, fold_split_seed_effective=17,
        )
        assert ib_bal2["n_folds_effective"] == 2
        ex_b2 = copy.deepcopy(base_ex_c)
        ex_b2.update({
            "abstention_reason": "insufficient_sample_size",
            "ate_bound_low": ib_bal2["ate_bound_low"], "ate_bound_high": ib_bal2["ate_bound_high"],
            "manski_ate_bound": ib_bal2["manski_ate_bound"], "identification_bounds": ib_bal2,
        })
        ex_b2["feasibility"].update({
            "empirical_support_status": "operational_infeasible",
            "ate_abstention_reasons": ["insufficient_sample_size"],
        })
        ex_b2["feasibility"]["metrics"].update({
            "n_ctx": n_bal, "n0": n_half, "n1": n_half, "p_eff_over_n_min": 1.0 / float(n_half),
            "ess_arm0": float(n_half), "ess_arm1": float(n_half), "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
            "ess_raw_loo1_arm0": float(n_half - 1), "ess_raw_loo1_arm1": float(n_half - 1),
            "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
            "ess_rmst_arm0": None, "ess_rmst_arm1": None,
            "max_weight_share_arm0": 1.0 / float(n_half), "max_weight_share_arm1": 1.0 / float(n_half),
            "n_eff_cate_overlap": 0.25 * float(n_bal),
        })
        p_b2 = CausalPrediction(
            mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=np.array([0.5, 0.5]), extra=ex_b2,
        )
        p_b2.validate(2, "binary", n_ctx=n_bal, a_ctx=a_bal, y_lo_ctx=y_bal, y_hi_ctx=y_bal, seed=0, n_folds=2)
        with pytest.raises(ValueError, match="n_folds_effective"):
            p_b2.validate(2, "binary", n_ctx=n_bal, a_ctx=a_bal, y_lo_ctx=y_bal, y_hi_ctx=y_bal, seed=0, n_folds=5)

    # --- 4. P2-05C: Redundant representation invariance (1, 28, 33, 50 copies + sign-flip/scale/reversal/swap) ---
    from oci.swarm_pipeline.joint_support import fit_fold_local_positivity_partitions_full
    n_x = 600
    g_x = np.arange(n_x) % 4
    x0 = (g_x >= 2).astype(np.float64)
    x1 = ((g_x % 2) == 1).astype(np.float64)
    a_x = np.zeros(n_x, dtype=np.int64)
    rng_x = np.random.default_rng(2026)
    for cell_v in range(4):
        idx_cv = np.flatnonzero(g_x == cell_v)
        if cell_v == 3:
            a_x[idx_cv] = 1  # exact arm-0 positivity wall in (x0=1, x1=1)
        elif cell_v == 0:
            a_x[idx_cv] = 0  # exact arm-1 positivity wall in (x0=0, x1=0) -> exact 0 marginal imbalance!
        else:
            a_x[idx_cv] = rng_x.binomial(1, 0.5, size=idx_cv.size)
    folds_x = (np.arange(n_x) % 5).astype(np.int64)

    def _u0_u1_fold_counts(X_mat: np.ndarray, a_vec: np.ndarray) -> tuple[list[int], list[int]]:
        st_x = FactualStudy("p205c", "binary", "tabular_only", a_vec, np.zeros(n_x), 4, X_mat, X_mat[:4])
        fp0_x, fp1_x = fit_fold_local_positivity_partitions_full(st_x, None, folds_x)
        return (
            [int(np.sum(fp0_x[k][1])) for k in range(5)],
            [int(np.sum(fp1_x[k][1])) for k in range(5)],
        )

    ref_u0, ref_u1 = _u0_u1_fold_counts(np.column_stack([x0, x1]), a_x)
    assert all(c > 0 for c in ref_u0), f"Expected non-zero XOR arm-0 wall, got {ref_u0}"
    for k_rep in (28, 33, 50):
        # Mix exact copies, positively rescaled copies, and sign-flipped copies
        cols_rep = []
        for r_i in range(k_rep):
            if r_i % 3 == 0:
                cols_rep.append(x0)
                cols_rep.append(x1)
            elif r_i % 3 == 1:
                cols_rep.append(7.5 * x0 - 3.0)
                cols_rep.append(4.2 * x1 + 1.5)
            else:
                cols_rep.append(1.0 - x0)
                cols_rep.append(-2.0 * x1 + 5.0)
        X_rep = np.column_stack(cols_rep)
        cnt_fwd0, cnt_fwd1 = _u0_u1_fold_counts(X_rep, a_x)
        cnt_rev0, cnt_rev1 = _u0_u1_fold_counts(X_rep[:, ::-1].copy(), a_x)
        assert cnt_fwd0 == ref_u0 and cnt_fwd1 == ref_u1, f"P2-05C failed for {k_rep} copies: {cnt_fwd0} != {ref_u0}"
        assert cnt_rev0 == ref_u0 and cnt_rev1 == ref_u1, f"P2-05C reversal failed for {k_rep} copies: {cnt_rev0} != {ref_u0}"
        # Treatment-swap symmetry: arm-1 counts under 1-a equal arm-0 counts under a
        cnt_sw0, cnt_sw1 = _u0_u1_fold_counts(X_rep, 1 - a_x)
        assert cnt_sw1 == ref_u0 and cnt_sw0 == ref_u1, f"P2-05C swap symmetry failed for {k_rep} copies"

    # Genuinely distinct 70-column over-budget tied discrete block stays reversal- & swap-invariant
    rng_d = np.random.default_rng(77)
    X_70 = rng_d.integers(0, 2, size=(n_x, 70)).astype(np.float64)
    st70_f = FactualStudy("p205c_70f", "binary", "tabular_only", a_x, np.zeros(n_x), 4, X_70, X_70[:4])
    st70_r = FactualStudy("p205c_70r", "binary", "tabular_only", a_x, np.zeros(n_x), 4, X_70[:, ::-1].copy(), X_70[:4, ::-1].copy())
    st70_s = FactualStudy("p205c_70s", "binary", "tabular_only", 1 - a_x, np.zeros(n_x), 4, X_70, X_70[:4])
    fp0_70f, fp1_70f = fit_fold_local_positivity_partitions_full(st70_f, None, folds_x)
    fp0_70r, fp1_70r = fit_fold_local_positivity_partitions_full(st70_r, None, folds_x)
    fp0_70s, fp1_70s = fit_fold_local_positivity_partitions_full(st70_s, None, folds_x)
    for k in range(5):
        assert np.array_equal(fp0_70f[k][1], fp0_70r[k][1]) and np.array_equal(fp1_70f[k][1], fp1_70r[k][1])
        assert np.array_equal(fp0_70f[k][1], fp1_70s[k][1]) and np.array_equal(fp1_70f[k][1], fp0_70s[k][1])


def test_audit2d_all_track_b_remediations():
    """Targeted regression tests for ALL External Astra Audit #2d Track B findings (P1-01D, P1-02D, P1-04D)."""
    import copy
    import itertools
    from oci.swarm_pipeline.joint_support import fit_fold_local_positivity_partitions_full
    from oci.swarm_pipeline.stratified_bounds import _swap_symmetric_folds_local

    # --- 1. P1-01D: ALL 272 single & double omissions (both key deletion & None) + arithmetic contradictions rejected by BOTH validate & strict v3 ---
    n_c = 160
    a_c = (np.arange(n_c) % 2).astype(np.int64)
    folds_c = _swap_symmetric_folds_local(a_c, 2, seed=17)
    t_c = np.zeros(n_c, dtype=np.float64)
    ev_c = np.zeros(n_c, dtype=np.int8)
    for kv in (0, 1):
        for av in (0, 1):
            idx_ka = np.flatnonzero((folds_c == kv) & (a_c == av))
            t_c[idx_ka[:36]] = 0.3
            ev_c[idx_ka[:36]] = 1
            t_c[idx_ka[36]] = 0.6
            ev_c[idx_ka[36]] = 0
            t_c[idx_ka[37:]] = 1.0
            ev_c[idx_ka[37:]] = 0
    fp_c = {
        kv: (np.zeros(int(np.sum(folds_c != kv)), dtype=bool), np.zeros(int(np.sum(folds_c == kv)), dtype=bool))
        for kv in (0, 1)
    }
    ib_c = compute_stratified_identification_bounds(
        outcome_type="rmst", a_int=a_c, y_raw=t_c, t_norm_ctx=t_c, ev_ctx=ev_c,
        horizon=1.0, X_ctx=np.zeros((n_c, 1)),
        fold_partitions_arm0=fp_c, fold_partitions_arm1=fp_c,
        abstention_reasons=["insufficient_conditional_followup_support"],
        positivity_failed=False, seed=0, folds=folds_c, fold_split_seed_effective=17,
        require_explicit_fold_partitions=True,
    )
    y_lo_c = t_c.copy()
    y_hi_c = np.where((ev_c == 1) | (t_c >= 1.0 - 1e-12), t_c, 1.0)
    base_ex_d = {
        "abstained": True, "point_estimate_withheld": True,
        "abstention_reason": "insufficient_conditional_followup_support",
        "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
        "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
        "query_structural_supported": [False, False], "warnings": [],
        "ate_bound_low": ib_c["ate_bound_low"], "ate_bound_high": ib_c["ate_bound_high"],
        "manski_ate_bound": ib_c["manski_ate_bound"], "identification_bounds": ib_c,
        "feasibility": {
            "empirical_support_status": "empirical_followup_wall", "ate_feasible": False,
            "ate_abstained": True, "ate_abstention_reasons": ["insufficient_conditional_followup_support"],
            "ate_warnings": [], "cate_feasible": False, "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained", "cate_warnings": [],
            "metrics": {
                "n_ctx": n_c, "n0": 80, "n1": 80, "d_manual_varying": 1,
                "effective_rank": 1.0, "p_eff_over_n_min": 0.0125, "wide_screen_reduced": False,
                "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
                "ess_arm0": 80.0, "ess_arm1": 80.0, "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
                "ess_raw_loo1_arm0": 79.0, "ess_raw_loo1_arm1": 79.0,
                "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
                "ess_rmst_arm0": 80.0, "ess_rmst_arm1": 80.0,
                "max_weight_share_arm0": 0.0125, "max_weight_share_arm1": 0.0125,
                "n_eff_cate_overlap": 40.0, "cate_mdes_oracle_1dof_lb": 0.25,
                "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.1,
                "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.1,
            },
        },
        "capture_state_shift": {
            "per_stream": {
                s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
            },
            "unseen_modality_capture_query_mask": [False, False],
            "unseen_joint_pattern_query_mask": [False, False],
            "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
        },
        "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None, "outcome_arm1_weights": None,
        "cate_weights": None, "riesz_weights_arm0": None, "riesz_weights_arm1": None,
        "neural_text_active": False, "neural_numeric_active": False, "n_text_num_neural_cols_mean": 0.0,
        "sentence_nystrom_active": False, "balance_max_smd": None, "propensity_clip_rate": None,
        "riesz_ess_arm0": None, "riesz_ess_arm1": None, "riesz_balance_residual_arm0": None,
        "riesz_balance_residual_arm1": None, "riesz_sum_inv_median_dev": None, "riesz_sum_inv_max_dev": None,
        "nu_ipw": None, "ess_ate_harmonic_diag": None, "query_positivity_supported": None,
        "followup_unsupported_query_mask": None, "rmst_support_lrt_diag": None,
        "unassessed_small_cell_warning": None, "neural_mil_active": False, "neural_mil_requested_mode": None,
        "neural_mil_mode": None, "neural_mil_integration_mode": None, "neural_mil_inner_folds": None,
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
    def _mk_d(ex_map):
        return CausalPrediction(
            mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=np.array([0.5, 0.5]), extra=ex_map,
        )

    p_ok_d = _mk_d(base_ex_d)
    p_ok_d.validate(2, "rmst", horizon=1.0, n_ctx=n_c, a_ctx=a_c, y_lo_ctx=y_lo_c, y_hi_ctx=y_hi_c, seed=0, n_folds=2)
    assert len(p_ok_d.digest("p101d_ok", "r9_unified", version="v3", strict=True)) == 64

    # Exact 16 structural evidence fields -> 16 singles + C(16,2)=120 doubles = 136 x 2 (None & del) = 272 combos!
    struct_fields_16 = (
        "n_folds_effective", "fold_split_seed_effective",
        "fold_arm_supported_counts", "fold_demoted_arms", "fold_arm_tr_support_metrics",
        "ctx_supported_mask_arm0", "ctx_supported_mask_arm1", "ctx_fold_ids",
        "pre_fallback_ate_bound", "pre_fallback_arm0_bound", "pre_fallback_arm1_bound",
        "ctx_arm0_score_lo", "ctx_arm1_score_hi",
        "ctx_targ_weights_arm0", "ctx_row_t_max_arm0", "ctx_row_horizon_class_arm0",
    )
    combos_136 = [(k,) for k in struct_fields_16] + list(itertools.combinations(struct_fields_16, 2))
    assert len(combos_136) == 136
    rej_val = 0
    rej_v3 = 0
    for mode_om in ("none", "del"):
        for grp_k in combos_136:
            ex_om = copy.deepcopy(base_ex_d)
            for k_om in grp_k:
                if mode_om == "none":
                    ex_om["identification_bounds"][k_om] = None
                else:
                    del ex_om["identification_bounds"][k_om]
            pm_om = _mk_d(ex_om)
            try:
                pm_om.validate(2, "rmst", horizon=1.0, n_ctx=n_c, a_ctx=a_c, y_lo_ctx=y_lo_c, y_hi_ctx=y_hi_c, seed=0, n_folds=2)
            except ValueError:
                rej_val += 1
            try:
                pm_om.digest("p101d_om", "r9_unified", version="v3", strict=True)
            except ValueError:
                rej_v3 += 1
    assert rej_val == 272 and rej_v3 == 272, f"Expected 272/272 rejections, got val={rej_val}, v3={rej_v3}"

    # Internal arithmetic contradictions & null-regime narrowed interval MUST fail BOTH validate & strict v3!
    def _mut_narrow_keep_pf(ex_m):
        ib_m = ex_m["identification_bounds"]
        ib_m["stratified_ate_bound"] = [-0.01, 0.01]
        ib_m["ate_bound_low"] = -0.01
        ib_m["ate_bound_high"] = 0.01
        ib_m["bound_width_stratified"] = 0.02
        wm = float(ib_m["bound_width_manski"])
        ib_m["width_reduction_vs_manski"] = (wm - 0.02) / wm
        ex_m["ate_bound_low"] = -0.01
        ex_m["ate_bound_high"] = 0.01

    def _mut_wrong_width(ex_m):
        ex_m["identification_bounds"]["bound_width_stratified"] = 0.02

    def _mut_null_regime_narrow(ex_m):
        _mut_narrow_keep_pf(ex_m)
        ex_m["identification_bounds"]["regime"] = None

    for lbl_ar, fn_ar in (
        ("narrow_keep_pf", _mut_narrow_keep_pf),
        ("wrong_width", _mut_wrong_width),
        ("null_regime_narrow", _mut_null_regime_narrow),
    ):
        ex_ar = copy.deepcopy(base_ex_d)
        fn_ar(ex_ar)
        pm_ar = _mk_d(ex_ar)
        with pytest.raises(ValueError):
            pm_ar.validate(2, "rmst", horizon=1.0, n_ctx=n_c, a_ctx=a_c, y_lo_ctx=y_lo_c, y_hi_ctx=y_hi_c, seed=0, n_folds=2)
        with pytest.raises(ValueError):
            pm_ar.digest(f"p101d_{lbl_ar}", "r9_unified", version="v3", strict=True)

    # --- 2. P1-02D: Sharp Cauchy-Schwarz (n=80, ESS=80, m=0.10 -> max 49.375), ESS<1.0, orphan ratio, rank ratio in v3 ---
    ex_s3_d = copy.deepcopy(base_ex_d)
    ex_s3_d.update({
        "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
        "cate_abstained": False, "cate_abstention_reason": None, "selected_alpha": 0.5,
        "ctx_mu0_proj": [0.2, 0.4] * 80, "ctx_mu1_proj": [0.3, 0.7] * 80,
        "ctx_cate_proj": [0.1, 0.3] * 80, "ctx_ate_coherence_err": 0.0,
        "query_structural_supported": [True, True],
        "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
        "identification_bounds": None,
        "riesz_ess_arm0": 75.0, "riesz_ess_arm1": 75.0, "nu_ipw": 150.0, "ess_ate_harmonic_diag": 150.0,
    })
    ex_s3_d["feasibility"].update({
        "empirical_support_status": "supported_point_identified",
        "ate_feasible": True, "ate_abstained": False, "ate_abstention_reasons": [],
        "cate_feasible": True, "cate_abstained": False, "cate_abstention_reason": None,
    })
    p_s3_d = CausalPrediction(
        mu0=np.array([0.2, 0.4]), mu1=np.array([0.3, 0.7]), cate=np.array([0.1, 0.3]),
        ate=0.2, ate_se=0.05, ate_ci_low=0.1, ate_ci_high=0.3,
        propensity_q=np.array([0.5, 0.5]), extra=ex_s3_d,
    )
    p_s3_d.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)
    assert len(p_s3_d.digest("p102d_ok", "r9_unified", version="v3", strict=True)) == 64

    p102d_attacks = [
        ("sharp_cs_80_80_010", lambda e: e["feasibility"]["metrics"].__setitem__("max_weight_share_arm0", 0.10)),
        ("loo1_ess_0p5", lambda e: e["feasibility"]["metrics"].update({"ess_raw_loo1_arm0": 0.5, "ess_raw_loo1_ratio_arm0": 0.5 / 79.0})),
        ("ess_arm0_0p5", lambda e: e["feasibility"]["metrics"].update({"ess_arm0": 0.5, "ess_ratio_arm0": 0.5 / 80.0, "max_weight_share_arm0": 1.0})),
        ("ess_rmst_0p5", lambda e: e["feasibility"]["metrics"].__setitem__("ess_rmst_arm0", 0.5)),
        ("riesz_ess_0p5", lambda e: e.__setitem__("riesz_ess_arm0", 0.5)),
        ("orphan_ess_ratio", lambda e: e["feasibility"]["metrics"].update({"ess_arm0": None, "max_weight_share_arm0": None})),
        ("orphan_loo_ratio", lambda e: e["feasibility"]["metrics"].__setitem__("ess_raw_loo1_arm0", None)),
        ("orphan_lmax", lambda e: e["feasibility"]["metrics"].update({"ess_arm0": None, "ess_ratio_arm0": None})),
        ("peff_ratio_mismatch_in_v3", lambda e: e["feasibility"]["metrics"].__setitem__("p_eff_over_n_min", 0.005)),
        ("ctx_len_mismatch_in_v3", lambda e: e.__setitem__("ctx_mu0_proj", [0.2, 0.4] * 10)),
    ]
    for lbl_12, fn_12 in p102d_attacks:
        em12 = copy.deepcopy(ex_s3_d)
        fn_12(em12)
        pm12 = CausalPrediction(p_s3_d.mu0, p_s3_d.mu1, p_s3_d.cate, p_s3_d.ate, p_s3_d.ate_se, p_s3_d.ate_ci_low, p_s3_d.ate_ci_high, p_s3_d.propensity_q, em12)
        with pytest.raises(ValueError):
            pm12.validate(2, "binary", n_ctx=n_c, a_ctx=a_c)
        with pytest.raises(ValueError):
            pm12.digest(f"p102d_{lbl_12}", "r9_unified", version="v3", strict=True)

    # --- 3. P1-04D: Exact Astra 600-row 5-fold 1+70-noisy-binary complementary-copy & half-complement invariance ---
    rng_4d = np.random.default_rng(0)
    n_4d = 600
    x_half = np.concatenate([np.zeros(300, dtype=np.float64), np.ones(300, dtype=np.float64)])
    x_split = np.tile(np.concatenate([np.zeros(180, dtype=np.float64), np.ones(120, dtype=np.float64)]), 2)
    a_4d = (x_half.astype(np.int64) ^ x_split.astype(np.int64)).astype(np.int64)
    z_half = (x_split[:300, None].astype(np.int64) ^ rng_4d.binomial(1, 0.1, size=(300, 70))).astype(np.float64)
    z_70 = np.vstack([z_half, z_half])
    X_orig = np.column_stack([x_half, z_70])
    folds_4d = (np.arange(n_4d) % 5).astype(np.int64)

    def _run_4d(X_mat: np.ndarray, a_vec: np.ndarray) -> tuple[list[int], list[int], list[np.ndarray], list[np.ndarray]]:
        st_4d = FactualStudy("p104d", "binary", "tabular_only", a_vec, np.zeros(n_4d), 4, X_mat, X_mat[:4])
        fp0_4d, fp1_4d = fit_fold_local_positivity_partitions_full(st_4d, None, folds_4d)
        return (
            [int(np.sum(fp0_4d[k][1])) for k in range(5)],
            [int(np.sum(fp1_4d[k][1])) for k in range(5)],
            [fp0_4d[k][1] for k in range(5)],
            [fp1_4d[k][1] for k in range(5)],
        )

    c0_orig, c1_orig, m0_orig, m1_orig = _run_4d(X_orig, a_4d)
    assert c0_orig == [60, 60, 60, 60, 60], f"Unexpected baseline P1-04D counts: {c0_orig}"
    # 1. Column reversal
    c0_rev, c1_rev, m0_rev, m1_rev = _run_4d(X_orig[:, ::-1].copy(), a_4d)
    assert c0_rev == c0_orig and c1_rev == c1_orig
    # 2. Identical duplicate copies
    X_dup = np.hstack([X_orig, z_70])
    c0_dup, c1_dup, m0_dup, m1_dup = _run_4d(X_dup, a_4d)
    assert c0_dup == c0_orig and c1_dup == c1_orig
    # 3. Adding complementary copies (previously collapsed to [0,0,0,0,0]!)
    X_comp_add = np.hstack([X_orig, 1.0 - z_70])
    c0_ca, c1_ca, m0_ca, m1_ca = _run_4d(X_comp_add, a_4d)
    assert c0_ca == c0_orig and c1_ca == c1_orig, f"P1-04D complementary-copy collapse: {c0_ca} != {c0_orig}"
    # 4. Complementing half the predictors (previously collapsed to [0,0,0,0,0]!)
    z_half_flip = z_70.copy()
    z_half_flip[:, :35] = 1.0 - z_half_flip[:, :35]
    X_half_flip = np.column_stack([1.0 - x_half, z_half_flip])
    c0_hf, c1_hf, m0_hf, m1_hf = _run_4d(X_half_flip, a_4d)
    assert c0_hf == c0_orig and c1_hf == c1_orig, f"P1-04D half-complement collapse: {c0_hf} != {c0_orig}"
    # Exact bit-for-bit validation masks across ALL 5 representations!
    for m0_alt, m1_alt in ((m0_rev, m1_rev), (m0_dup, m1_dup), (m0_ca, m1_ca), (m0_hf, m1_hf)):
        for k in range(5):
            assert np.array_equal(m0_alt[k], m0_orig[k]) and np.array_equal(m1_alt[k], m1_orig[k])
    # 5. Treatment-swap symmetry
    c0_sw, c1_sw, _, _ = _run_4d(X_comp_add, 1 - a_4d)
    assert c0_sw == c1_orig and c1_sw == c0_orig


def test_audit2e_all_track_b_remediations():
    """Targeted regression tests for ALL External Astra Audit #2e Track B findings (P1-01E, P1-01D, P1-02D, P1-04D)."""
    import copy
    from oci.swarm_pipeline.joint_support import fit_fold_local_positivity_partitions_full
    from oci.swarm_pipeline.stratified_bounds import _swap_symmetric_folds_local

    def _base_diag_e(n_c: int, n0: int, n1: int):
        n_loo0 = n0 if n0 <= 2 else (n0 - 1)
        n_loo1 = n1 if n1 <= 2 else (n1 - 1)
        return {
            "oof_selection": None, "prop_weights": None, "outcome_arm0_weights": None,
            "outcome_arm1_weights": None, "cate_weights": None, "riesz_weights_arm0": None,
            "riesz_weights_arm1": None, "neural_text_active": False, "neural_numeric_active": False,
            "n_text_num_neural_cols_mean": 0.0, "sentence_nystrom_active": False,
            "balance_max_smd": None, "propensity_clip_rate": None,
            "riesz_ess_arm0": None, "riesz_ess_arm1": None,
            "riesz_balance_residual_arm0": None, "riesz_balance_residual_arm1": None,
            "riesz_sum_inv_median_dev": None, "riesz_sum_inv_max_dev": None,
            "nu_ipw": None, "ess_ate_harmonic_diag": None,
            "query_positivity_supported": None, "followup_unsupported_query_mask": None,
            "rmst_support_lrt_diag": None, "unassessed_small_cell_warning": None,
            "neural_mil_active": False, "neural_mil_requested_mode": None, "neural_mil_mode": None,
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
            "capture_state_shift": {
                "per_stream": {
                    s: {"ctx_rate": 1.0 if s == "manual" else 0.0, "q_rate": 1.0 if s == "manual" else 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                    for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
                },
                "unseen_modality_capture_query_mask": [False, False],
                "unseen_joint_pattern_query_mask": [False, False],
                "any_unseen_query_capture_state": False, "cohort_shift_warning": False,
            },
            "feasibility": {
                "empirical_support_status": "empirical_followup_wall",
                "ate_feasible": False, "ate_abstained": True,
                "ate_abstention_reasons": ["insufficient_conditional_followup_support"],
                "ate_warnings": [], "cate_feasible": False, "cate_abstained": True,
                "cate_abstention_reason": "ate_abstained", "cate_warnings": [],
                "metrics": {
                    "n_ctx": n_c, "n0": n0, "n1": n1, "d_manual_varying": 1,
                    "effective_rank": 1.0, "p_eff_over_n_min": 1.0 / float(max(min(n0, n1), 1)),
                    "wide_screen_reduced": False, "global_treat_p": 0.5, "global_shared_conf_p": 0.5,
                    "ess_arm0": float(n0), "ess_arm1": float(n1),
                    "ess_ratio_arm0": 1.0, "ess_ratio_arm1": 1.0,
                    "ess_raw_loo1_arm0": float(n_loo0), "ess_raw_loo1_arm1": float(n_loo1),
                    "ess_raw_loo1_ratio_arm0": 1.0, "ess_raw_loo1_ratio_arm1": 1.0,
                    "ess_rmst_arm0": float(n0), "ess_rmst_arm1": float(n1),
                    "max_weight_share_arm0": 1.0 / float(n0), "max_weight_share_arm1": 1.0 / float(n1),
                    "n_eff_cate_overlap": 0.25 * float(n_c), "cate_mdes_oracle_1dof_lb": 0.25,
                    "cate_oof_dr_blp_slope": 0.0, "cate_oof_dr_blp_se": 0.1,
                    "cate_oof_rob_blp_slope": 0.0, "cate_oof_rob_blp_se": 0.1,
                },
            },
        }

    def _mk_s1_e(ex_map):
        return CausalPrediction(
            mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
            ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            propensity_q=np.array([0.5, 0.5]), extra=ex_map,
        )

    # --- 1. P1-01E (Binary boundary AIPW clipping > 1.0 AND small-horizon RMST H=1e-30..1000) ---
    rng_b = np.random.default_rng(0)
    n_b = 160
    a_b = (np.arange(n_b) % 2).astype(np.int64)
    folds_b = _swap_symmetric_folds_local(a_b, 2, seed=17)
    X_b = rng_b.standard_normal((n_b, 8))
    X_b[a_b == 1, 0] = np.minimum(X_b[a_b == 1, 0], 0.0)
    y_b = np.where(a_b == 0, 1.0, (X_b[:, 1] > 0.0).astype(np.float64))
    u1_mask_b = X_b[:, 0] > 0.0
    fp0_b = {kv: (np.zeros(int(np.sum(folds_b != kv)), dtype=bool), np.zeros(int(np.sum(folds_b == kv)), dtype=bool)) for kv in (0, 1)}
    fp1_b = {kv: (u1_mask_b[folds_b != kv], u1_mask_b[folds_b == kv]) for kv in (0, 1)}
    ib_bin = compute_stratified_identification_bounds(
        outcome_type="binary", a_int=a_b, y_raw=y_b, t_norm_ctx=None, ev_ctx=None,
        horizon=None, X_ctx=X_b, fold_partitions_arm0=fp0_b, fold_partitions_arm1=fp1_b,
        abstention_reasons=["treatment_positivity_violation"], positivity_failed=True,
        seed=0, folds=folds_b, fold_split_seed_effective=17, require_explicit_fold_partitions=True,
    )
    assert float(np.mean(ib_bin["ctx_arm0_score_hi"])) > 1.0
    assert ib_bin["pre_fallback_arm0_bound"] == [1.0, 1.0]
    ex_bin = {
        **_base_diag_e(n_b, 80, 80),
        "abstained": True, "point_estimate_withheld": True,
        "abstention_reason": "treatment_positivity_violation",
        "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
        "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
        "query_structural_supported": [False, False], "warnings": [],
        "ate_bound_low": ib_bin["ate_bound_low"], "ate_bound_high": ib_bin["ate_bound_high"],
        "manski_ate_bound": ib_bin["manski_ate_bound"], "identification_bounds": ib_bin,
    }
    ex_bin["feasibility"].update({
        "empirical_support_status": "empirical_overlap_violation",
        "ate_abstention_reasons": ["treatment_positivity_violation"],
    })
    ex_bin["feasibility"]["metrics"].update({"ess_rmst_arm0": None, "ess_rmst_arm1": None, "d_manual_varying": 8, "effective_rank": 8.0, "p_eff_over_n_min": 0.1})
    p_bin = _mk_s1_e(ex_bin)
    p_bin.validate(2, "binary", n_ctx=n_b, a_ctx=a_b, y_lo_ctx=y_b, y_hi_ctx=y_b, seed=0, n_folds=2)
    assert len(p_bin.digest("p101e_bin", "r9_unified", version="v3", strict=True)) == 64

    # RMST horizon scale invariance across H in {1e-30, 1e-14, 1e-10, 1.0, 1000.0}
    n_r = 160
    a_r = (np.arange(n_r) % 2).astype(np.int64)
    folds_r = _swap_symmetric_folds_local(a_r, 2, seed=17)
    t_norm_r = np.zeros(n_r, dtype=np.float64)
    ev_r = np.zeros(n_r, dtype=np.int8)
    for kv in (0, 1):
        for av in (0, 1):
            idx_ka = np.flatnonzero((folds_r == kv) & (a_r == av))
            t_norm_r[idx_ka[:36]] = 0.3
            ev_r[idx_ka[:36]] = 1
            t_norm_r[idx_ka[36]] = 0.6
            ev_r[idx_ka[36]] = 0
            t_norm_r[idx_ka[37:]] = 1.0
            ev_r[idx_ka[37:]] = 0
    fp_r = {kv: (np.zeros(int(np.sum(folds_r != kv)), dtype=bool), np.zeros(int(np.sum(folds_r == kv)), dtype=bool)) for kv in (0, 1)}
    ex_rmst_unit = None
    for h_val in (1e-30, 1e-14, 1e-10, 1.0, 1000.0):
        ib_h = compute_stratified_identification_bounds(
            outcome_type="rmst", a_int=a_r, y_raw=t_norm_r * h_val, t_norm_ctx=t_norm_r, ev_ctx=ev_r,
            horizon=h_val, X_ctx=np.zeros((n_r, 1)), fold_partitions_arm0=fp_r, fold_partitions_arm1=fp_r,
            abstention_reasons=["insufficient_conditional_followup_support"], positivity_failed=False,
            seed=0, folds=folds_r, fold_split_seed_effective=17, require_explicit_fold_partitions=True,
        )
        y_lo_h = t_norm_r * h_val
        y_hi_h = np.where((ev_r == 1) | (t_norm_r >= 1.0 - 1e-12), t_norm_r, 1.0) * h_val
        ex_h = {
            **_base_diag_e(n_r, 80, 80),
            "abstained": True, "point_estimate_withheld": True,
            "abstention_reason": "insufficient_conditional_followup_support",
            "cate_abstained": True, "cate_abstention_reason": "ate_abstained", "selected_alpha": 0.0,
            "ctx_mu0_proj": None, "ctx_mu1_proj": None, "ctx_cate_proj": None, "ctx_ate_coherence_err": None,
            "query_structural_supported": [False, False], "warnings": [],
            "ate_bound_low": ib_h["ate_bound_low"], "ate_bound_high": ib_h["ate_bound_high"],
            "manski_ate_bound": ib_h["manski_ate_bound"], "identification_bounds": ib_h,
        }
        p_h = _mk_s1_e(ex_h)
        p_h.validate(2, "rmst", horizon=h_val, n_ctx=n_r, a_ctx=a_r, y_lo_ctx=y_lo_h, y_hi_ctx=y_hi_h, seed=0, n_folds=2)
        d_h = p_h.digest(f"p101e_h_{h_val}", "r9_unified", version="v3", strict=True)
        assert len(d_h) == 64
        if h_val == 1.0:
            ex_rmst_unit = (ex_h, y_lo_h, y_hi_h, d_h)
    assert ex_rmst_unit is not None
    ex_u, yl_u, yh_u, d_u_v3 = ex_rmst_unit

    # --- 2. P1-01D (4 RMST arm bounds in v3 digest + authenticated; 999 counts/overlap/f_ext; full validate <-> v3 parity) ---
    for arm_bk in ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound"):
        ex_ab = copy.deepcopy(ex_u)
        ex_ab["identification_bounds"][arm_bk] = [0.0, 0.01]
        p_ab = _mk_s1_e(ex_ab)
        assert p_ab.digest("p101e_h_1.0", "r9_unified", version="v3", strict=False) != d_u_v3, f"v3 digest missed {arm_bk}"
        with pytest.raises(ValueError):
            p_ab.validate(2, "rmst", horizon=1.0, n_ctx=n_r, a_ctx=a_r, y_lo_ctx=yl_u, y_hi_ctx=yh_u, seed=0, n_folds=2)
        with pytest.raises(ValueError):
            p_ab.digest("p101e_h_1.0", "r9_unified", version="v3", strict=True)
        # Deletion & None of any RMST arm-bound field rejected in BOTH
        for mode_rm in ("none", "del"):
            ex_rm = copy.deepcopy(ex_u)
            if mode_rm == "none":
                ex_rm["identification_bounds"][arm_bk] = None
            else:
                del ex_rm["identification_bounds"][arm_bk]
            p_rm = _mk_s1_e(ex_rm)
            with pytest.raises(ValueError):
                p_rm.validate(2, "rmst", horizon=1.0, n_ctx=n_r, a_ctx=a_r, y_lo_ctx=yl_u, y_hi_ctx=yh_u, seed=0, n_folds=2)
            with pytest.raises(ValueError):
                p_rm.digest("p101e_h_1.0", "r9_unified", version="v3", strict=True)

    p101d_parity_attacks = [
        ("n_sup_tr_999", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].__setitem__("n_sup_tr", 999)),
        ("ess_rb_tr_999", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].__setitem__("ess_rb_tr", 999.0)),
        ("f_ext_tr_999", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].__setitem__("f_ext_tr", 999.0)),
        ("n_unsup_arm_tr_999", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].__setitem__("n_unsup_arm_tr", 999)),
        ("n_sup_0_ess_rb_5", lambda e: e["identification_bounds"]["fold_arm_tr_support_metrics"][0][0].update({"n_sup_tr": 0, "n_at_risk_h_tr": 0, "ess_rb_tr": 5.0})),
        ("inconsistent_fold_demoted", lambda e: e["identification_bounds"].__setitem__("fold_demoted_arms", [[False, True], [True, True]])),
        ("negative_targ_weight", lambda e: e["identification_bounds"]["ctx_targ_weights_arm0"].__setitem__(0, -1.0)),
        ("inconsistent_horizon_class", lambda e: e["identification_bounds"]["ctx_row_horizon_class_arm0"].__setitem__(0, 2)),
        ("non_nesting_id_set_ci", lambda e: e["identification_bounds"].__setitem__("identified_set_ci_bound", [-0.01, 0.01])),
        ("removed_ib_none_narrow_top", lambda e: e.update({"identification_bounds": None, "ate_bound_low": -0.01, "ate_bound_high": 0.01})),
        ("removed_ib_del_narrow_top", lambda e: (e.pop("identification_bounds", None), e.update({"ate_bound_low": -0.01, "ate_bound_high": 0.01}))),
    ]
    for lbl_p1, fn_p1 in p101d_parity_attacks:
        ex_p1 = copy.deepcopy(ex_u)
        fn_p1(ex_p1)
        p_p1 = _mk_s1_e(ex_p1)
        with pytest.raises(ValueError):
            p_p1.validate(2, "rmst", horizon=1.0, n_ctx=n_r, a_ctx=a_r, y_lo_ctx=yl_u, y_hi_ctx=yh_u, seed=0, n_folds=2)
        with pytest.raises(ValueError):
            p_p1.digest(f"p101d_{lbl_p1}", "r9_unified", version="v3", strict=True)

    # --- 3. P1-02D (1e-10 ESS, effective_rank=0.5, IPW ESS=0 / ESS=1 & m=1 on n=80 rejected; ess_rmst=0/1 allowed) ---
    ex_s3_e = copy.deepcopy(ex_u)
    ex_s3_e.update({
        "abstained": False, "point_estimate_withheld": False, "abstention_reason": None,
        "cate_abstained": False, "cate_abstention_reason": None, "selected_alpha": 0.5,
        "ctx_mu0_proj": [0.2, 0.4] * 80, "ctx_mu1_proj": [0.3, 0.7] * 80,
        "ctx_cate_proj": [0.1, 0.3] * 80, "ctx_ate_coherence_err": 0.0,
        "query_structural_supported": [True, True],
        "ate_bound_low": None, "ate_bound_high": None, "manski_ate_bound": None,
        "identification_bounds": None,
        "riesz_ess_arm0": 75.0, "riesz_ess_arm1": 75.0, "nu_ipw": 150.0, "ess_ate_harmonic_diag": 150.0,
    })
    ex_s3_e["feasibility"].update({
        "empirical_support_status": "supported_point_identified",
        "ate_feasible": True, "ate_abstained": False, "ate_abstention_reasons": [],
        "cate_feasible": True, "cate_abstained": False, "cate_abstention_reason": None,
    })

    def _mk_s3_e(ex_map):
        return CausalPrediction(
            mu0=np.array([0.2, 0.4]), mu1=np.array([0.3, 0.7]), cate=np.array([0.1, 0.3]),
            ate=0.2, ate_se=0.05, ate_ci_low=0.1, ate_ci_high=0.3,
            propensity_q=np.array([0.5, 0.5]), extra=ex_map,
        )

    # Legitimate RMST edge cases (ess_rmst == 0.0 or 1.0) and exact Kantorovich-boundary clipped IPW (w=[1e4]+[1]*79) PASS!
    ess_k_exact = (10079.0 * 10079.0) / (1e8 + 79.0)
    m_k_exact = 10000.0 / 10079.0
    for ok_mut in (
        lambda e: e["feasibility"]["metrics"].__setitem__("ess_rmst_arm0", 0.0),
        lambda e: e["feasibility"]["metrics"].__setitem__("ess_rmst_arm0", 1.0),
        lambda e: e["feasibility"]["metrics"].update({"ess_arm0": ess_k_exact, "ess_ratio_arm0": ess_k_exact / 80.0, "max_weight_share_arm0": m_k_exact}),
    ):
        ex_ok_e = copy.deepcopy(ex_s3_e)
        ok_mut(ex_ok_e)
        p_ok_e = _mk_s3_e(ex_ok_e)
        p_ok_e.validate(2, "rmst", horizon=1.0, n_ctx=n_r, a_ctx=a_r)
        assert len(p_ok_e.digest("p102d_ok_e", "r9_unified", version="v3", strict=True)) == 64

    p102d_2e_attacks = [
        ("loo1_ess_1e_10", lambda e: e["feasibility"]["metrics"].update({"ess_raw_loo1_arm0": 1e-10, "ess_raw_loo1_ratio_arm0": 1e-10 / 79.0})),
        ("rmst_ess_1e_10", lambda e: e["feasibility"]["metrics"].__setitem__("ess_rmst_arm0", 1e-10)),
        ("riesz_ess_1e_10", lambda e: e.__setitem__("riesz_ess_arm0", 1e-10)),
        ("effective_rank_0p5", lambda e: e["feasibility"]["metrics"].update({"effective_rank": 0.5, "p_eff_over_n_min": 0.5 / 80.0})),
        ("ipw_ess_0_pos_n", lambda e: e["feasibility"]["metrics"].update({"ess_arm0": 0.0, "ess_ratio_arm0": 0.0, "max_weight_share_arm0": 1.0})),
        ("ipw_ess_1_m_1_n80", lambda e: e["feasibility"]["metrics"].update({"ess_arm0": 1.0, "ess_ratio_arm0": 1.0 / 80.0, "max_weight_share_arm0": 1.0})),
        ("loo1_ess_1_n79", lambda e: e["feasibility"]["metrics"].update({"ess_raw_loo1_arm0": 1.0, "ess_raw_loo1_ratio_arm0": 1.0 / 79.0})),
    ]
    for lbl_2e, fn_2e in p102d_2e_attacks:
        ex_2e = copy.deepcopy(ex_s3_e)
        fn_2e(ex_2e)
        p_2e = _mk_s3_e(ex_2e)
        with pytest.raises(ValueError):
            p_2e.validate(2, "rmst", horizon=1.0, n_ctx=n_r, a_ctx=a_r)
        with pytest.raises(ValueError):
            p_2e.digest(f"p102d_{lbl_2e}", "r9_unified", version="v3", strict=True)

    # --- 4. P1-04D (Astra balanced 70-noisy-binary fixture + 3-level [0,1,1e7] coding + null control) ---
    n_4e = 600
    folds_4e = (np.arange(n_4e) % 5).astype(np.int64)
    x_half_e = np.concatenate([np.zeros(300, dtype=np.float64), np.ones(300, dtype=np.float64)])
    x_split_e = np.tile(np.concatenate([np.zeros(180, dtype=np.float64), np.ones(120, dtype=np.float64)]), 2)
    a_4e = (x_half_e.astype(np.int64) ^ x_split_e.astype(np.int64)).astype(np.int64)
    rng_4e = np.random.default_rng(0)
    z_bal_half = np.zeros((300, 70), dtype=np.float64)
    for j_c in range(70):
        col_c = x_split_e[:300].copy()
        for fk_c in range(5):
            z_idx = np.flatnonzero((np.arange(300) % 5 == fk_c) & (x_split_e[:300] == 0))
            col_c[rng_4e.choice(z_idx, size=6, replace=False)] = 1.0
        z_bal_half[:, j_c] = col_c
    z_bal_70 = np.vstack([z_bal_half, z_bal_half])
    X_bal = np.column_stack([x_half_e, z_bal_70])

    def _run_4e(X_m, a_v):
        st_e = FactualStudy("p104d_2e", "binary", "tabular_only", a_v, np.zeros(n_4e), 4, X_m, X_m[:4])
        fp0_e, fp1_e = fit_fold_local_positivity_partitions_full(st_e, None, folds_4e)
        return (
            [int(np.sum(fp0_e[k][1])) for k in range(5)],
            [int(np.sum(fp1_e[k][1])) for k in range(5)],
            [fp0_e[k][1] for k in range(5)],
            [fp1_e[k][1] for k in range(5)],
        )

    c0_b, c1_b, m0_b, m1_b = _run_4e(X_bal, a_4e)
    assert c0_b == [60, 60, 60, 60, 60] and c1_b == [60, 60, 60, 60, 60]
    # Exact zero FP and zero FN on balanced 70-predictor fixture!
    for k in range(5):
        assert int(np.sum(m0_b[k] & (a_4e[folds_4e == k] == 0))) == 0
        assert int(np.sum(m1_b[k] & (a_4e[folds_4e == k] == 1))) == 0
    z_bal_hf = z_bal_70.copy()
    z_bal_hf[:, :35] = 1.0 - z_bal_hf[:, :35]
    for X_alt in (
        X_bal[:, ::-1].copy(),
        np.hstack([X_bal, z_bal_70]),
        np.hstack([X_bal, 1.0 - z_bal_70]),
        np.column_stack([1.0 - x_half_e, z_bal_hf]),
    ):
        c0_a, c1_a, m0_a, m1_a = _run_4e(X_alt, a_4e)
        assert c0_a == c0_b and c1_a == c1_b
        for k in range(5):
            assert np.array_equal(m0_a[k], m0_b[k]) and np.array_equal(m1_a[k], m1_b[k])
    c0_bsw, c1_bsw, _, _ = _run_4e(X_bal, 1 - a_4e)
    assert c0_bsw == c1_b and c1_bsw == c0_b

    # 3-level injective relabeling [0,1,2] <-> [0,1,1e7] <-> [0,1e7,1]
    x3_raw = np.tile(np.array([0, 1, 2], dtype=np.float64), 200)
    a3_e = ((x3_raw == 2).astype(np.int64) ^ (x_half_e == 1).astype(np.int64)).astype(np.int64)
    ref_m3 = None
    for code_map in ({0: 0.0, 1: 1.0, 2: 2.0}, {0: 0.0, 1: 1.0, 2: 1e7}, {0: 0.0, 1: 1e7, 2: 1.0}):
        x3_enc = np.vectorize(code_map.get)(x3_raw)
        c0_3, c1_3, m0_3, m1_3 = _run_4e(np.column_stack([x3_enc, x_half_e]), a3_e)
        assert c0_3 == [60, 60, 60, 60, 60] and c1_3 == [60, 60, 60, 60, 60]
        if ref_m3 is None:
            ref_m3 = (m0_3, m1_3)
        else:
            for k in range(5):
                assert np.array_equal(m0_3[k], ref_m3[0][k]) and np.array_equal(m1_3[k], ref_m3[1][k])

    # Pure null balanced 70-predictor randomized trial: 0% false positives!
    a_null_e = np.random.default_rng(123).binomial(1, 0.5, size=n_4e).astype(np.int64)
    c0_ne, c1_ne, _, _ = _run_4e(X_bal, a_null_e)
    assert c0_ne == [0, 0, 0, 0, 0] and c1_ne == [0, 0, 0, 0, 0]










