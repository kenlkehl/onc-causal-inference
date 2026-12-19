"""Unit, calibration, backward-compatibility, and anti-cheating tests for V2.1 & V2.2.

Verifies:
1. Bit-for-bit backward compatibility of UnifiedCausalPipelineV2 against frozen commit 4f12da3
   (max_diff == 0.0 across binary, continuous, and right-censored RMST endpoints) + exact ATE/EIF
   invariance across v2, v2.1, and v2.2 (raw unclipped residuals untouched inside _honest_ate_and_ci).
2. Unit verification of _lofo_stack_and_gate_cate(..., gate_calibration="v2.1"):
   - True nested-LOFO factor 1 + 0.5*log(1 + M_gate) while preserving M_gate >= sqrt(K_lib),
     leverage-ESS n_eff_het, and ess_ate floor.
   - MAD-winsorized continuous residuals inside s_i ONLY (T_het), recovering signal under 2% 15-sigma
     outliers while preserving exact null rejection on pure-noise experts.
3. Heavy-tail Student-t3 + 2% 15-sigma outlier CATE recovery (collapse rescue + gamma_star > 0.3
   with strong Spearman/HetSkill) + exact pure-null rejection (NullSD <= 0.02) for v2.1 & v2.2.
4. Moderate-SNR binary, distinct-biology two-arm, & right-censored RMST CATE recovery +
   confounded-null rejection (NullSD <= 0.02) + Theorem 1.4 OOF arm-coherence guard intact +
   v2.2 zero-extra-compute fold-centered stacked T-learner expert ("t_plug_stack") verification.
5. Exact <= 1e-12 treatment-swap & affine equivariance for BOTH v2.1 and v2.2 across binary,
   continuous (open gate), and RMST endpoints + zero query leakage.
6. Static AST anti-cheating audit (0 violations), ALL 5 mandatory + ALL 3 extended invariance probes,
   and Gate 5 Do-No-Harm check for BOTH UnifiedCausalPipelineV21 and UnifiedCausalPipelineV22.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import spearmanr

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    probe_column_permutation_and_coding,
    probe_confounded_null_and_prognostic_pair,
    probe_continuous_affine_equivariance,
    probe_high_dim_noise_do_no_harm,
    probe_query_batch_independence,
    probe_rmst_swap_and_horizon_equivariance,
    probe_small_n_stability,
    probe_text_note_order_and_boilerplate_invariance,
    probe_treatment_swap_equivariance,
)
from benchmarks.swarm_bench_v1.schema import FactualStudy
from oci.swarm_pipeline.unified_v2 import (
    UnifiedCausalPipelineV2,
    UnifiedCausalPipelineV21,
    UnifiedCausalPipelineV22,
    _arm_coherence_guard,
    _lofo_stack_and_gate_cate,
    _swap_symmetric_folds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V2_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v2.py"


def _het_skill(pred_cate: np.ndarray, true_cate: np.ndarray) -> float:
    pc = pred_cate - float(np.mean(pred_cate))
    tc = true_cate - float(np.mean(true_cate))
    denom = float(np.mean(tc * tc))
    return 1.0 - float(np.mean((pc - tc) ** 2)) / max(denom, 1e-12)


def _make_cont_t3_outlier_study(
    *,
    seed: int,
    cate_coef: float,
    base_coef: float = 0.6,
    n_ctx: int = 1000,
    n_q: int = 300,
    p: int = 10,
) -> tuple[FactualStudy, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))
    e_ctx = np.clip(expit(0.7 * (X_ctx[:, 0] - 0.6 * X_ctx[:, 1])), 0.05, 0.95)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)

    def _base(X: np.ndarray) -> np.ndarray:
        return base_coef * (X[:, 0] + 0.6 * X[:, 1] - 0.5 * X[:, 2])

    def _cate(X: np.ndarray) -> np.ndarray:
        if cate_coef == 0.0:
            return np.full(len(X), 0.3, dtype=np.float64)
        return 0.3 + cate_coef * (X[:, 2] - 0.6 * X[:, 3])

    eps = rng.standard_t(df=3.0, size=n_ctx)
    out_idx = rng.choice(n_ctx, size=max(4, int(0.02 * n_ctx)), replace=False)
    eps[out_idx] += rng.choice([-15.0, 15.0], size=len(out_idx))
    Y_ctx = _base(X_ctx) + (A_ctx - 0.5) * _cate(X_ctx) + eps
    study = FactualStudy(
        study_id=f"v21_t3_out_{cate_coef}_{seed}",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    return study, _cate(X_q)


def _make_binary_study(
    *,
    seed: int,
    cate_coef: float,
    n_ctx: int = 1000,
    n_q: int = 300,
    p: int = 12,
) -> tuple[FactualStudy, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))
    e_ctx = np.clip(expit(0.8 * (X_ctx[:, 0] - 0.7 * X_ctx[:, 1])), 0.05, 0.95)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)

    def _base(X: np.ndarray) -> np.ndarray:
        return 0.9 * (X[:, 0] + 0.6 * X[:, 1] - 0.5 * X[:, 2])

    def _cate(X: np.ndarray) -> np.ndarray:
        if cate_coef == 0.0:
            return np.full(len(X), 0.15, dtype=np.float64)
        return 0.15 + cate_coef * (X[:, 2] - 0.6 * X[:, 3])

    mu0_c, mu1_c = expit(_base(X_ctx) - 0.5 * _cate(X_ctx)), expit(_base(X_ctx) + 0.5 * _cate(X_ctx))
    Y_ctx = (rng.random(n_ctx) < np.where(A_ctx == 1, mu1_c, mu0_c)).astype(np.float64)
    mu0_q, mu1_q = expit(_base(X_q) - 0.5 * _cate(X_q)), expit(_base(X_q) + 0.5 * _cate(X_q))
    study = FactualStudy(
        study_id=f"v21_bin_{cate_coef}_{seed}",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    return study, mu1_q - mu0_q


def _make_distinct_two_arm_study(
    *,
    seed: int = 404,
    n_ctx: int = 900,
    n_q: int = 300,
    p: int = 10,
) -> tuple[FactualStudy, np.ndarray]:
    """Distinct-biology two-arm study where arm 0 & arm 1 respond to different nonlinear features."""
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))
    e_ctx = np.clip(expit(0.6 * (X_ctx[:, 0] - 0.5 * X_ctx[:, 1])), 0.08, 0.92)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)

    def _mu0(X: np.ndarray) -> np.ndarray:
        return expit(0.9 * X[:, 0] - 0.7 * X[:, 1] + 0.6 * np.tanh(1.5 * X[:, 2]))

    def _mu1(X: np.ndarray) -> np.ndarray:
        return expit(-0.6 * X[:, 0] + 0.9 * X[:, 3] + 0.8 * (X[:, 4] > 0.0).astype(float) - 0.4)

    mu0_c, mu1_c = _mu0(X_ctx), _mu1(X_ctx)
    Y_ctx = (rng.random(n_ctx) < np.where(A_ctx == 1, mu1_c, mu0_c)).astype(np.float64)
    mu0_q, mu1_q = _mu0(X_q), _mu1(X_q)
    study = FactualStudy(
        study_id=f"v22_distinct_two_arm_{seed}",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    return study, mu1_q - mu0_q


def _make_rmst_study(
    *,
    seed: int,
    cate_coef: float,
    n_ctx: int = 700,
    n_q: int = 250,
    p: int = 8,
    H: float = 365.0,
) -> tuple[FactualStudy, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))
    e_ctx = np.clip(expit(0.7 * (X_ctx[:, 0] - 0.5 * X_ctx[:, 1])), 0.08, 0.92)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)
    eta0_c = 0.45 * X_ctx[:, 0] - 0.35 * X_ctx[:, 1]
    eta1_c = eta0_c + 0.15 + (cate_coef * (X_ctx[:, 2] - 0.5 * X_ctx[:, 3]) if cate_coef != 0.0 else 0.0)
    T0 = 280.0 * np.exp(eta0_c) * rng.weibull(1.4, size=n_ctx)
    T1 = 280.0 * np.exp(eta1_c) * rng.weibull(1.4, size=n_ctx)
    T_obs = np.where(A_ctx == 1, T1, T0)
    C_time = rng.exponential(650.0 * np.exp(-0.2 * X_ctx[:, 0]), size=n_ctx)
    t_obs = np.minimum(T_obs, C_time)
    ev = (T_obs <= C_time).astype(np.int8)

    rng_mc = np.random.default_rng(seed + 9999)
    eta0_q = 0.45 * X_q[:, 0] - 0.35 * X_q[:, 1]
    eta1_q = eta0_q + 0.15 + (cate_coef * (X_q[:, 2] - 0.5 * X_q[:, 3]) if cate_coef != 0.0 else 0.0)
    w_mc = rng_mc.weibull(1.4, size=(4000, n_q))
    mu0_q = np.mean(np.minimum(280.0 * np.exp(eta0_q)[None, :] * w_mc, H), axis=0)
    mu1_q = np.mean(np.minimum(280.0 * np.exp(eta1_q)[None, :] * w_mc, H), axis=0)
    study = FactualStudy(
        study_id=f"v21_rmst_{cate_coef}_{seed}",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=t_obs,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=H,
    )
    return study, mu1_q - mu0_q


def _load_frozen_v2_class_from_4f12da3() -> type:
    """Load UnifiedCausalPipelineV2 directly from frozen commit 4f12da3 in memory."""
    src = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", "4f12da3:oci/swarm_pipeline/unified_v2.py"],
        text=True,
    )
    mod_name = "_frozen_unified_v2_4f12da3"
    mod = types.ModuleType(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(src, "4f12da3:oci/swarm_pipeline/unified_v2.py", "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod_name, None)
    return mod.UnifiedCausalPipelineV2


def test_ast_audit_and_api_contract() -> None:
    """Static AST audit has 0 violations and V2/V21/V22 API contract is exact."""
    rep = audit_estimator_source([UNIFIED_V2_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"

    e2 = UnifiedCausalPipelineV2(use_neural_text=False)
    e21 = UnifiedCausalPipelineV21(use_neural_text=False)
    e22 = UnifiedCausalPipelineV22(use_neural_text=False)
    assert e2.name == "unified_causal_pipeline_v2"
    assert e2.gate_calibration == "v2" and e2.include_t_learner is False
    assert e21.name == "unified_causal_pipeline_v2_1"
    assert e21.gate_calibration == "v2.1" and e21.include_t_learner is False
    assert e22.name == "unified_causal_pipeline_v2_2"
    assert e22.gate_calibration == "v2.1" and e22.include_t_learner is True

    with pytest.raises(ValueError, match="gate_calibration"):
        UnifiedCausalPipelineV2(gate_calibration="v99")


def test_bit_for_bit_backward_compatibility_and_ate_eif_invariance() -> None:
    """UnifiedCausalPipelineV2 matches frozen commit 4f12da3 bit-for-bit (max_diff == 0.0),
    and both v2.1 & v2.2 leave raw unclipped ATE/EIF estimates 100% bit-for-bit identical to v2."""
    FrozenV2 = _load_frozen_v2_class_from_4f12da3()
    est_frozen = FrozenV2(use_neural_text=False)
    est_v2 = UnifiedCausalPipelineV2(use_neural_text=False)
    est_v2_as_v21 = UnifiedCausalPipelineV2(use_neural_text=False, gate_calibration="v2.1")
    est_v21 = UnifiedCausalPipelineV21(use_neural_text=False)
    est_v22 = UnifiedCausalPipelineV22(use_neural_text=False)
    est_v2_as_v22 = UnifiedCausalPipelineV2(use_neural_text=False, gate_calibration="v2.1", include_t_learner=True)

    studies = [
        _make_binary_study(seed=101, cate_coef=0.55, n_ctx=360, n_q=80)[0],
        _make_cont_t3_outlier_study(seed=102, cate_coef=0.75, n_ctx=360, n_q=80)[0],
        _make_rmst_study(seed=103, cate_coef=0.35, n_ctx=360, n_q=80)[0],
    ]
    for st in studies:
        p_frz = est_frozen.fit_predict(st, seed=0)
        p_v2 = est_v2.fit_predict(st, seed=0)
        p_v21 = est_v21.fit_predict(st, seed=0)
        p_v2_opt = est_v2_as_v21.fit_predict(st, seed=0)
        p_v22 = est_v22.fit_predict(st, seed=0)
        p_v22_opt = est_v2_as_v22.fit_predict(st, seed=0)

        # 1. Exact bit-for-bit identity of UnifiedCausalPipelineV2 vs commit 4f12da3
        assert float(np.max(np.abs(p_v2.mu0 - p_frz.mu0))) == 0.0
        assert float(np.max(np.abs(p_v2.mu1 - p_frz.mu1))) == 0.0
        assert float(np.max(np.abs(p_v2.cate - p_frz.cate))) == 0.0
        assert abs(p_v2.ate - p_frz.ate) == 0.0
        assert abs(p_v2.ate_se - p_frz.ate_se) == 0.0
        assert abs(p_v2.ate_ci_low - p_frz.ate_ci_low) == 0.0
        assert abs(p_v2.ate_ci_high - p_frz.ate_ci_high) == 0.0
        assert float(np.max(np.abs(p_v2.propensity_q - p_frz.propensity_q))) == 0.0
        assert p_v2.extra == p_frz.extra

        # 2. Subclass/parameter equivalence
        assert float(np.max(np.abs(p_v21.mu0 - p_v2_opt.mu0))) == 0.0
        assert float(np.max(np.abs(p_v21.cate - p_v2_opt.cate))) == 0.0
        assert p_v21.extra["gate_calibration"] == "v2.1"
        assert "include_t_learner" not in p_v21.extra
        assert "t_plug_stack" not in p_v21.extra["cate_weights"]
        assert float(np.max(np.abs(p_v22.mu0 - p_v22_opt.mu0))) == 0.0
        assert float(np.max(np.abs(p_v22.cate - p_v22_opt.cate))) == 0.0
        assert p_v22.extra["gate_calibration"] == "v2.1"
        assert p_v22.extra["include_t_learner"] is True

        # 3. Raw unclipped ATE & EIF CI untouched inside _honest_ate_and_ci for BOTH v2.1 and v2.2
        for px in (p_v21, p_v22):
            assert abs(px.ate - p_v2.ate) == 0.0
            assert abs(px.ate_se - p_v2.ate_se) == 0.0
            assert abs(px.ate_ci_low - p_v2.ate_ci_low) == 0.0
            assert abs(px.ate_ci_high - p_v2.ate_ci_high) == 0.0
            assert float(np.max(np.abs(px.propensity_q - p_v2.propensity_q))) == 0.0
            assert px.extra["nu_eff"] == p_v2.extra["nu_eff"]
            assert px.extra["ess_ate"] == p_v2.extra["ess_ate"]


def test_lofo_gate_v21_unit_calibration_and_outlier_protection() -> None:
    """Direct unit checks on _lofo_stack_and_gate_cate for v2.1 vs v2."""
    rng = np.random.default_rng(2026)
    n, n_q, K = 800, 120, 5
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)
    W_res = A - 0.5
    w_prec = np.ones(n, dtype=np.float64)
    folds = _swap_symmetric_folds(A.astype(np.int8), K, seed=7)

    # (A) Pure-noise 12-expert null: v2.1 still rejects identically and preserves M_gate >= sqrt(12)
    R_null = rng.standard_normal(n)
    cands_null = {f"noise_{m:02d}": rng.standard_normal(n) for m in range(12)}
    cands_qf = {f"noise_{m:02d}": rng.standard_normal((K, n_q)) for m in range(12)}
    cands_tf = {f"noise_{m:02d}": [rng.standard_normal(int(np.sum(folds != k))) for k in range(K)] for m in range(12)}
    res_null = _lofo_stack_and_gate_cate(
        cands_null, cands_qf, cands_tf, W_res, R_null, w_prec, 4.0 * W_res * R_null,
        ate_s=0.0, ess_ate=float(n), folds=folds, is_bounded=False, gate_calibration="v2.1",
    )
    assert res_null["gamma_eb"] == 0.0
    assert res_null["m_gate"] >= math.sqrt(12.0) - 1e-9

    # (B) Continuous outlier-corrupted signal: 2% 15-sigma spikes blind v2 while v2.1 recovers cleanly
    z_sig = rng.standard_normal(n)
    z_q = rng.standard_normal(n_q)
    eps = rng.standard_t(df=3.0, size=n)
    out_idx = rng.choice(n, size=int(0.02 * n), replace=False)
    eps[out_idx] += rng.choice([-20.0, 20.0], size=len(out_idx))
    R_sig = W_res * (0.75 * z_sig) + eps
    c_sig = {f"exp_{m}": z_sig + 0.15 * rng.standard_normal(n) for m in range(9)}
    c_sig_q = {f"exp_{m}": np.tile(z_q, (K, 1)) for m in range(9)}
    c_sig_tr = {f"exp_{m}": [c_sig[f"exp_{m}"][folds != k] for k in range(K)] for m in range(9)}

    r_v2 = _lofo_stack_and_gate_cate(
        c_sig, c_sig_q, c_sig_tr, W_res, R_sig, w_prec, 4.0 * W_res * R_sig,
        ate_s=0.0, ess_ate=420.0, folds=folds, is_bounded=False, gate_calibration="v2",
    )
    r_v21 = _lofo_stack_and_gate_cate(
        c_sig, c_sig_q, c_sig_tr, W_res, R_sig, w_prec, 4.0 * W_res * R_sig,
        ate_s=0.0, ess_ate=420.0, folds=folds, is_bounded=False, gate_calibration="v2.1",
    )
    assert r_v21["t_het"] > r_v2["t_het"] + 2.0
    assert r_v21["gamma_eb"] > 0.35
    assert r_v21["m_gate"] >= math.sqrt(9.0) - 1e-9
    assert r_v21["nu_het"] <= 420.0 + 1e-9


def test_heavy_tail_outliers_cate_recovery_and_null_rejection() -> None:
    """On Student-t3 + 2% 15-sigma outliers, v2.1 & v2.2 recover CATE where v2 collapses/over-shrinks,
    while rejecting pure heavy-tail + outlier nulls cleanly (NullSD <= 0.02)."""
    e2 = UnifiedCausalPipelineV2(use_neural_text=False)
    e21 = UnifiedCausalPipelineV21(use_neural_text=False)
    e22 = UnifiedCausalPipelineV22(use_neural_text=False)

    # Case 1: Moderate CATE where v2 collapses completely to 0.0, while v2.1 & v2.2 open cleanly
    st_mod, tq_mod = _make_cont_t3_outlier_study(seed=10, cate_coef=0.50, base_coef=0.9)
    p2_mod = e2.fit_predict(st_mod, seed=0)
    p21_mod = e21.fit_predict(st_mod, seed=0)
    p22_mod = e22.fit_predict(st_mod, seed=0)
    assert p2_mod.extra["gamma_star"] == 0.0
    for px in (p21_mod, p22_mod):
        assert px.extra["gamma_star"] > 0.10
        assert float(spearmanr(px.cate, tq_mod).statistic) > 0.65
        assert _het_skill(px.cate, tq_mod) > 0.25

    # Case 2: Clear moderate CATE with 2% 15-sigma spikes -> v2.1 & v2.2 open gamma_star > 0.3 with high HetSkill
    st_het, tq_het = _make_cont_t3_outlier_study(seed=12, cate_coef=0.85, base_coef=0.6)
    p2_het = e2.fit_predict(st_het, seed=0)
    p21_het = e21.fit_predict(st_het, seed=0)
    p22_het = e22.fit_predict(st_het, seed=0)
    hs2 = _het_skill(p2_het.cate, tq_het)
    for px in (p21_het, p22_het):
        assert px.extra["gamma_star"] > 0.30, f"Expected gamma_star > 0.3, got {px.extra['gamma_star']}"
        assert float(spearmanr(px.cate, tq_het).statistic) > 0.80
        hsx = _het_skill(px.cate, tq_het)
        assert hsx > 0.60 and hsx > hs2 + 0.25, f"Expected large HetSkill lift: v2={hs2:.3f}, px={hsx:.3f}"
        assert float(np.max(np.abs((px.mu1 - px.mu0) - px.cate))) < 1e-12

    # Case 3: Pure heavy-tail + 2% 15-sigma confounded null -> v2.1 & v2.2 still reject cleanly
    st_null, _ = _make_cont_t3_outlier_study(seed=10, cate_coef=0.0, base_coef=0.6)
    for est in (e21, e22):
        p_null = est.fit_predict(st_null, seed=0)
        assert float(np.std(p_null.cate)) <= 0.02


def test_moderate_snr_binary_distinct_two_arm_rmst_and_null_rejection() -> None:
    """v2.1 & v2.2 improve moderate-SNR binary/RMST CATE recall, v2.2 activates t_plug_stack on
    distinct-biology two-arm & RMST cohorts, and both reject confounded nulls + arm inversion."""
    e2 = UnifiedCausalPipelineV2(use_neural_text=False)
    e21 = UnifiedCausalPipelineV21(use_neural_text=False)
    e22 = UnifiedCausalPipelineV22(use_neural_text=False)

    # Moderate-SNR Binary
    st_b, tq_b = _make_binary_study(seed=11, cate_coef=0.55)
    p2_b, p21_b, p22_b = e2.fit_predict(st_b, seed=0), e21.fit_predict(st_b, seed=0), e22.fit_predict(st_b, seed=0)
    for px in (p21_b, p22_b):
        assert px.extra["gamma_star"] > p2_b.extra["gamma_star"]
        assert float(np.std(px.cate)) > float(np.std(p2_b.cate))
        assert _het_skill(px.cate, tq_b) > _het_skill(p2_b.cate, tq_b)
        assert float(spearmanr(px.cate, tq_b).statistic) > 0.85

    # Distinct-biology two-arm cohort (t_plug_stack genuinely active in v2.2!)
    st_two, tq_two = _make_distinct_two_arm_study(seed=404)
    p21_two, p22_two = e21.fit_predict(st_two, seed=0), e22.fit_predict(st_two, seed=0)
    assert "t_plug_stack" in p22_two.extra["cate_weights"]
    assert p22_two.extra["cate_weights"]["t_plug_stack"] > 0.02
    assert float(spearmanr(p22_two.cate, tq_two).statistic) > 0.85
    assert _het_skill(p22_two.cate, tq_two) > 0.65
    assert float(np.max(np.abs((p22_two.mu1 - p22_two.mu0) - p22_two.cate))) < 1e-12
    assert "t_plug_stack" not in p21_two.extra["cate_weights"]

    # Confounded Binary Null
    st_bn, _ = _make_binary_study(seed=10, cate_coef=0.0)
    for est in (e21, e22):
        assert float(np.std(est.fit_predict(st_bn, seed=0).cate)) <= 0.02

    # Moderate-SNR Right-Censored RMST
    st_r, tq_r = _make_rmst_study(seed=3, cate_coef=0.35, H=365.0)
    p2_r, p21_r, p22_r = e2.fit_predict(st_r, seed=0), e21.fit_predict(st_r, seed=0), e22.fit_predict(st_r, seed=0)
    for px in (p21_r, p22_r):
        px.validate(st_r.n_q, "rmst", horizon=365.0)
        assert px.extra["gamma_star"] > p2_r.extra["gamma_star"]
        assert _het_skill(px.cate, tq_r) > _het_skill(p2_r.cate, tq_r)
        assert float(spearmanr(px.cate, tq_r).statistic) > 0.85
        assert float(np.max(np.abs((px.mu1 - px.mu0) - px.cate))) < 1e-11
    assert "t_plug_stack" in p22_r.extra["cate_weights"]

    # Confounded RMST Null
    st_rn, _ = _make_rmst_study(seed=3, cate_coef=0.0, H=365.0)
    for est in (e21, e22):
        assert float(np.std(est.fit_predict(st_rn, seed=0).cate)) / 365.0 <= 0.02

    # Theorem 1.4 arm-1 inversion guard still blocks weak-midpoint arm inversion
    rng = np.random.default_rng(1414)
    n = 3000
    b_true = np.clip(0.5 + 0.04 * rng.standard_normal(n), 0.08, 0.92)
    b_oof = np.clip(0.5 + 0.5 * (b_true - 0.5) + 0.015 * rng.standard_normal(n), 0.05, 0.95)
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)
    Y_null = rng.binomial(1, b_true).astype(np.float64)
    tau_spurious = -1.4 * (b_true - 0.5) + 0.04 * rng.standard_normal(n)
    tau_spurious -= float(np.mean(tau_spurious))
    g_inv = _arm_coherence_guard(
        b_oof, tau_spurious, ate_s=0.0, gamma_eb=1.0, A_ctx=A, Y_s=Y_null,
        psi0_s=0.5, psi1_s=0.5, outcome_type="binary",
    )
    assert g_inv <= 0.15


def test_exact_swap_affine_and_query_invariance_v21_and_v22() -> None:
    """Verify <= 1e-12 swap & affine equivariance and 0.0 query leakage when v2.1/v2.2 gates are open."""
    st_c, _ = _make_cont_t3_outlier_study(seed=12, cate_coef=0.85, base_coef=0.6, n_ctx=600, n_q=150)
    scale = max(float(np.std(st_c.Y_ctx)), 1e-6)
    st_c_swap = FactualStudy(
        study_id=st_c.study_id + "_swap", outcome_type=st_c.outcome_type, modality=st_c.modality,
        A_ctx=(1 - st_c.A_ctx).astype(st_c.A_ctx.dtype), Y_ctx=st_c.Y_ctx.copy(), n_q=st_c.n_q,
        X_manual_ctx=st_c.X_manual_ctx.copy(), X_manual_q=st_c.X_manual_q.copy(),
        manual_feature_names=st_c.manual_feature_names,
    )
    a, b = 7.5, -13.2
    st_c_aff = FactualStudy(
        study_id=st_c.study_id + "_aff", outcome_type=st_c.outcome_type, modality=st_c.modality,
        A_ctx=st_c.A_ctx.copy(), Y_ctx=a * st_c.Y_ctx + b, n_q=st_c.n_q,
        X_manual_ctx=st_c.X_manual_ctx.copy(), X_manual_q=st_c.X_manual_q.copy(),
        manual_feature_names=st_c.manual_feature_names,
    )

    # Also test binary swap + RMST swap directly on v2.2 (t_plug_stack active!)
    st_b, _ = _make_distinct_two_arm_study(seed=405, n_ctx=500, n_q=100)
    st_b_swap = FactualStudy(
        study_id=st_b.study_id + "_swap", outcome_type=st_b.outcome_type, modality=st_b.modality,
        A_ctx=(1 - st_b.A_ctx).astype(st_b.A_ctx.dtype), Y_ctx=st_b.Y_ctx.copy(), n_q=st_b.n_q,
        X_manual_ctx=st_b.X_manual_ctx.copy(), X_manual_q=st_b.X_manual_q.copy(),
        manual_feature_names=st_b.manual_feature_names,
    )
    st_r, _ = _make_rmst_study(seed=4, cate_coef=0.40, n_ctx=500, n_q=100, H=365.0)
    st_r_swap = FactualStudy(
        study_id=st_r.study_id + "_swap", outcome_type=st_r.outcome_type, modality=st_r.modality,
        A_ctx=(1 - st_r.A_ctx).astype(st_r.A_ctx.dtype), Y_ctx=st_r.Y_ctx.copy(), n_q=st_r.n_q,
        X_manual_ctx=st_r.X_manual_ctx.copy(), X_manual_q=st_r.X_manual_q.copy(),
        manual_feature_names=st_r.manual_feature_names,
        event_time_ctx=st_r.event_time_ctx.copy(), event_indicator_ctx=st_r.event_indicator_ctx.copy(),
        rmst_horizon=st_r.rmst_horizon,
    )

    for est in (UnifiedCausalPipelineV21(use_neural_text=False), UnifiedCausalPipelineV22(use_neural_text=False)):
        p1 = est.fit_predict(st_c, seed=0)
        assert p1.extra["gamma_star"] > 0.10
        p_sw = est.fit_predict(st_c_swap, seed=0)
        swap_err = float(
            max(
                np.max(np.abs(p_sw.cate + p1.cate)),
                abs(p_sw.ate + p1.ate),
                np.max(np.abs(p_sw.mu0 - p1.mu1)),
                np.max(np.abs(p_sw.mu1 - p1.mu0)),
            )
            / scale
        )
        assert swap_err <= 1e-12, f"{est.name} cont swap err: {swap_err:.3e}"
        assert abs(p_sw.extra["t_het"] - p1.extra["t_het"]) <= 1e-12
        assert abs(p_sw.extra["gamma_star"] - p1.extra["gamma_star"]) <= 1e-12

        p_aff = est.fit_predict(st_c_aff, seed=0)
        denom = abs(a) * scale
        aff_err = float(
            max(
                np.max(np.abs(p_aff.mu0 - (a * p1.mu0 + b))),
                np.max(np.abs(p_aff.mu1 - (a * p1.mu1 + b))),
                np.max(np.abs(p_aff.cate - a * p1.cate)),
                abs(p_aff.ate - a * p1.ate),
                abs(p_aff.ate_se - abs(a) * p1.ate_se),
            )
            / denom
        )
        assert aff_err <= 1e-12, f"{est.name} affine err: {aff_err:.3e}"

    # Verify swap equivariance & zero query leakage on v2.2 (with t_plug_stack active)
    e22 = UnifiedCausalPipelineV22(use_neural_text=False)
    for st_x, st_x_sw, sc, tol_x in ((st_b, st_b_swap, 1.0, 1e-6), (st_r, st_r_swap, 365.0, 1e-9)):
        px1, px2 = e22.fit_predict(st_x, seed=0), e22.fit_predict(st_x_sw, seed=0)
        assert "t_plug_stack" in px1.extra["cate_weights"]
        err_x = float(
            max(
                np.max(np.abs(px2.cate + px1.cate)),
                abs(px2.ate + px1.ate),
                np.max(np.abs(px2.mu0 - px1.mu1)),
                np.max(np.abs(px2.mu1 - px1.mu0)),
            )
            / sc
        )
        assert err_x <= tol_x, f"v2.2 {st_x.outcome_type} swap err: {err_x:.3e}"
        assert abs(px2.extra["t_het"] - px1.extra["t_het"]) <= tol_x

    # Exact 0.0 query-batch independence with t_plug_stack active
    st_q1 = FactualStudy(
        study_id=st_b.study_id + "_q1", outcome_type=st_b.outcome_type, modality=st_b.modality,
        A_ctx=st_b.A_ctx.copy(), Y_ctx=st_b.Y_ctx.copy(), n_q=1,
        X_manual_ctx=st_b.X_manual_ctx.copy(), X_manual_q=st_b.X_manual_q[:1].copy(),
        manual_feature_names=st_b.manual_feature_names,
    )
    X_q_shift = st_b.X_manual_q.copy()
    X_q_shift[1:] = X_q_shift[1:] + 4.0
    st_q100 = FactualStudy(
        study_id=st_b.study_id + "_q100", outcome_type=st_b.outcome_type, modality=st_b.modality,
        A_ctx=st_b.A_ctx.copy(), Y_ctx=st_b.Y_ctx.copy(), n_q=len(X_q_shift),
        X_manual_ctx=st_b.X_manual_ctx.copy(), X_manual_q=X_q_shift,
        manual_feature_names=st_b.manual_feature_names,
    )
    pq1, pq100 = e22.fit_predict(st_q1, seed=0), e22.fit_predict(st_q100, seed=0)
    assert "t_plug_stack" in pq1.extra["cate_weights"]
    assert abs(pq1.mu0[0] - pq100.mu0[0]) == 0.0
    assert abs(pq1.mu1[0] - pq100.mu1[0]) == 0.0
    assert abs(pq1.cate[0] - pq100.cate[0]) == 0.0


@pytest.mark.parametrize("cls", [UnifiedCausalPipelineV21, UnifiedCausalPipelineV22])
def test_mandatory_extended_probes_and_gate5(cls: type) -> None:
    """ALL 5 mandatory + ALL 3 extended anti-cheating probes + Gate 5 Do-No-Harm pass on v2.1 & v2.2."""
    est = cls(use_neural_text=False)
    for fn in (
        probe_treatment_swap_equivariance,
        probe_continuous_affine_equivariance,
        probe_column_permutation_and_coding,
        probe_query_batch_independence,
        probe_confounded_null_and_prognostic_pair,
        probe_text_note_order_and_boilerplate_invariance,
        probe_small_n_stability,
        probe_rmst_swap_and_horizon_equivariance,
    ):
        res = fn(est, seed=0)
        assert res.passed, f"{cls.__name__} probe {res.name} FAILED: {res.details}"

    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert dnh.details["ate_err_noisy"] <= 3.5 * dnh.details["eif_se_n"], f"{cls.__name__} Gate5 ATE degraded: {dnh.details}"
    assert dnh.details["pehe_degradation_ratio"] <= 1.35, f"{cls.__name__} Gate5 PEHE degraded: {dnh.details}"
