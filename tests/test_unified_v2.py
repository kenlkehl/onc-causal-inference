"""Comprehensive unit, statistical-property, and anti-cheating tests for UnifiedCausalPipelineV2.

Covers:
1. Static AST anti-cheating audit (zero oracle / sealed-path references).
2. Exact LOFO-CV zero-double-dipping on pure noise experts and confounded nulls.
3. Heavy-tailed Student-t3 / outlier & skewed Exp(1)-1 continuous MR-Huber (Thm 3.1).
4. OOF proper-scoring arm-coherence guard preventing weak-midpoint arm inversion (Thm 1.4).
5. Honest finite-sample ATE Student-t CI & prevalence-aware gentle eta_clip (Thm 2.1).
6. Small-n (n=180) and extreme arm-imbalance (P(A=1)=0.15) stability.
7. Exact discrete-time Robins-Rotnitzky RMST double robustness (Thm 4.1, <1e-13 error)
   + end-to-end non-PH crossing-curve RMST & swap/horizon equivariance.
8. Outcome-adaptive cadence instrument suppression & pluggable neural text zero-leakage.
9. All 5 mandatory + 3 extended anti-cheating invariance probes & Gate 5 Do-No-Harm.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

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
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v2 import (
    UnifiedCausalPipelineV2,
    _BlockBundle,
    _arm_coherence_guard,
    _honest_ate_and_ci,
    _lofo_stack_and_gate_cate,
    _outcome_adaptive_cadence_weights,
    _swap_symmetric_folds,
    compute_discrete_rmst_pseudo_outcome,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIFIED_V2_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "unified_v2.py"


def _make_simple_study(
    *,
    seed: int = 0,
    n_ctx: int = 500,
    n_q: int = 150,
    p: int = 10,
    outcome_type: str = "binary",
    prop_coef: float = 0.8,
    base_coef: float = 0.9,
    cate_coef: float = 0.7,
    ate_shift: float = 0.15,
    treat_bias: float = 0.0,
    noise_mode: str = "gaussian",
) -> tuple[FactualStudy, dict[str, np.ndarray | float]]:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, p))
    X_q = rng.standard_normal((n_q, p))

    def _prop(X: np.ndarray) -> np.ndarray:
        return np.clip(expit(treat_bias + prop_coef * (X[:, 0] - 0.7 * X[:, 1])), 0.04, 0.96)

    def _base(X: np.ndarray) -> np.ndarray:
        return base_coef * (X[:, 0] + 0.6 * X[:, 1] - 0.5 * X[:, 2])

    def _cate(X: np.ndarray) -> np.ndarray:
        if cate_coef == 0.0:
            return np.full(len(X), ate_shift, dtype=np.float64)
        return ate_shift + cate_coef * (X[:, 2] - 0.6 * X[:, 3])

    e_ctx = _prop(X_ctx)
    A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int8)

    if outcome_type == "binary":
        eta0_ctx = _base(X_ctx) - 0.5 * _cate(X_ctx)
        eta1_ctx = _base(X_ctx) + 0.5 * _cate(X_ctx)
        mu0_ctx, mu1_ctx = expit(eta0_ctx), expit(eta1_ctx)
        p_obs = np.where(A_ctx == 1, mu1_ctx, mu0_ctx)
        Y_ctx = (rng.random(n_ctx) < p_obs).astype(np.float64)
        mu0_q = expit(_base(X_q) - 0.5 * _cate(X_q))
        mu1_q = expit(_base(X_q) + 0.5 * _cate(X_q))
    else:
        mu0_ctx = _base(X_ctx) - 0.5 * _cate(X_ctx)
        mu1_ctx = _base(X_ctx) + 0.5 * _cate(X_ctx)
        if noise_mode == "gaussian":
            eps = rng.standard_normal(n_ctx)
        elif noise_mode == "t3_outliers":
            eps = rng.standard_t(df=3.0, size=n_ctx)
            out_idx = rng.choice(n_ctx, size=max(4, int(0.02 * n_ctx)), replace=False)
            eps[out_idx] += rng.choice([-15.0, 15.0], size=len(out_idx))
        elif noise_mode == "skew_exp":
            # Heteroscedastic centered right-skewed noise: E[eps | X] == 0
            sig = 0.6 + 0.5 * np.abs(X_ctx[:, 0])
            eps = sig * (rng.exponential(1.0, size=n_ctx) - 1.0)
        else:
            raise ValueError(noise_mode)
        Y_ctx = np.where(A_ctx == 1, mu1_ctx, mu0_ctx) + eps
        mu0_q = _base(X_q) - 0.5 * _cate(X_q)
        mu1_q = _base(X_q) + 0.5 * _cate(X_q)

    study = FactualStudy(
        study_id=f"test_{outcome_type}_{noise_mode}_{seed}",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    info = {
        "mu0_q": mu0_q,
        "mu1_q": mu1_q,
        "cate_q": mu1_q - mu0_q,
        "ate_q": float(np.mean(mu1_q - mu0_q)),
    }
    return study, info


def test_ast_anti_cheating_audit() -> None:
    """UnifiedCausalPipelineV2 must pass static AST anti-cheating audit cleanly."""
    rep = audit_estimator_source([UNIFIED_V2_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"


def test_lofo_cv_zero_double_dipping_on_pure_noise() -> None:
    """TRUE nested LOFO-CV stacking must NOT inflate T_het across 12 pure-noise CATE experts."""
    rng = np.random.default_rng(2026)
    n, n_q, K = 600, 100, 5
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)
    e_oof = np.full(n, 0.5, dtype=np.float64)
    W_res = A - e_oof
    R_res = rng.standard_normal(n)  # exact null: independent of all experts!
    w_prec = np.ones(n, dtype=np.float64)
    phi_dr = 4.0 * W_res * R_res
    folds = _swap_symmetric_folds(A.astype(np.int8), K, seed=7)

    # 12 independent pure-noise experts (would double-dip strongly if stacked in-sample on D_oof!)
    cands_oof = {f"noise_{m:02d}": rng.standard_normal(n) for m in range(12)}
    cands_q_folds = {f"noise_{m:02d}": rng.standard_normal((K, n_q)) for m in range(12)}
    cands_tr_folds = {
        f"noise_{m:02d}": [rng.standard_normal(int(np.sum(folds != k))) for k in range(K)]
        for m in range(12)
    }
    res = _lofo_stack_and_gate_cate(
        cands_oof, cands_q_folds, cands_tr_folds, W_res, R_res, w_prec,
        phi_dr, ate_s=0.0, ess_ate=float(n), folds=folds, is_bounded=False,
    )
    assert res["gamma_eb"] == 0.0, f"Expected exact null rejection, got gamma_eb={res['gamma_eb']}, t_het={res['t_het']}"
    assert res["m_gate"] >= math.sqrt(12.0) - 1e-9


def test_arm_coherence_guard_blocks_inversion_and_preserves_signal() -> None:
    """Theorem 1.4: OOF arm-coherence guard rejects weak-midpoint arm-1 inversion while preserving true CATE."""
    rng = np.random.default_rng(1414)
    n = 3000
    b_true = np.clip(0.5 + 0.04 * rng.standard_normal(n), 0.08, 0.92)
    b_oof = np.clip(0.5 + 0.5 * (b_true - 0.5) + 0.015 * rng.standard_normal(n), 0.05, 0.95)
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)

    # Case A: Spurious negatively correlated CATE on exact null (aml02_null inversion mechanism)
    Y_null = rng.binomial(1, b_true).astype(np.float64)
    tau_spurious = -1.4 * (b_true - 0.5) + 0.04 * rng.standard_normal(n)
    tau_spurious -= float(np.mean(tau_spurious))
    g_null = _arm_coherence_guard(
        b_oof, tau_spurious, ate_s=0.0, gamma_eb=1.0, A_ctx=A, Y_s=Y_null,
        psi0_s=0.5, psi1_s=0.5, outcome_type="binary",
    )
    assert g_null <= 0.15, f"Guard failed to block arm-inverting spurious CATE: gamma_star={g_null}"

    # Case B: Genuine heterogeneous CATE signal must pass at full gamma_eb
    tau_true = 0.25 * np.tanh(rng.standard_normal(n))
    tau_true -= float(np.mean(tau_true))
    p_true = np.clip(b_true + (A - 0.5) * tau_true, 0.02, 0.98)
    Y_het = rng.binomial(1, p_true).astype(np.float64)
    g_het = _arm_coherence_guard(
        b_oof, tau_true, ate_s=0.0, gamma_eb=0.85, A_ctx=A, Y_s=Y_het,
        psi0_s=0.5, psi1_s=0.5, outcome_type="binary",
    )
    assert g_het == pytest.approx(0.85, abs=1e-9), f"Guard attenuated true CATE: {g_het} vs 0.85"


def test_honest_ate_ci_student_t_and_fold_floor() -> None:
    """Theorem 2.1: Honest SE >= max(V_EIF, V_fold) and kurtosis/IPW drops nu_eff on heavy tails."""
    rng = np.random.default_rng(2025)
    n = 240
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)
    e_oof = np.clip(expit(1.5 * rng.standard_normal(n)), 0.01, 0.99)
    mu0 = np.zeros(n)
    mu1 = np.full(n, 0.5)
    Y_heavy = mu0 + A * 0.5 + rng.standard_t(df=3.0, size=n)
    folds = _swap_symmetric_folds(A.astype(np.int8), 5, seed=1)

    res = _honest_ate_and_ci(A, Y_heavy, e_oof, mu0, mu1, folds, is_bounded=False)
    v_eif_naive = float(np.var(res["phi_i"], ddof=1)) / n
    assert res["nu_eff"] < n - 1
    assert res["ate_se_s"] >= math.sqrt(v_eif_naive)
    assert res["ci_high_s"] - res["ci_low_s"] == pytest.approx(2.0 * 1.959963984540054 * res["ate_se_s"], rel=1e-6)


def test_heavy_tail_and_skewed_continuous_mr_huber() -> None:
    """Theorem 3.1: Pipeline stays accurate and well-calibrated on t3+outliers and skewed Exp(1)-1."""
    est = UnifiedCausalPipelineV2(use_neural_text=False)
    for mode in ("t3_outliers", "skew_exp"):
        study, info = _make_simple_study(
            seed=42 if mode == "t3_outliers" else 43,
            n_ctx=550, n_q=150, p=8, outcome_type="continuous",
            prop_coef=0.7, base_coef=1.0, cate_coef=0.8, ate_shift=0.5,
            noise_mode=mode,
        )
        pred = est.fit_predict(study, seed=0)
        pred.validate(study.n_q, "continuous")
        assert abs(pred.ate - float(info["ate_q"])) < 0.45, f"{mode} ATE error too high: {pred.ate} vs {info['ate_q']}"
        r_cate = float(np.corrcoef(pred.cate, info["cate_q"])[0, 1])
        assert r_cate > 0.65, f"{mode} CATE correlation too low: {r_cate:.3f}"
        assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-12


def test_discrete_rmst_exact_double_robustness_and_non_ph() -> None:
    """Theorem 4.1: Exact <1e-13 double robustness of discrete RMST pseudo-outcome + end-to-end non-PH RMST."""
    M = 10
    edges = np.linspace(0.0, 1.0, M + 1)
    L_vals = np.array([0.5 * (edges[j - 1] + edges[j]) for j in range(1, M + 1)] + [1.0])

    h_true = np.array([0.04, 0.08, 0.12, 0.10, 0.07, 0.05, 0.05, 0.04, 0.04, 0.03])
    lc_true = np.array([0.03, 0.04, 0.05, 0.06, 0.07, 0.07, 0.06, 0.05, 0.05, 0.04])
    S_true = np.concatenate([[1.0], np.cumprod(1.0 - h_true)])
    G_true = np.concatenate([[1.0], np.cumprod(1.0 - lc_true)])
    p_T = np.array([S_true[j - 1] * h_true[j - 1] for j in range(1, M + 1)] + [S_true[M]])
    p_C = np.array([G_true[j - 1] * lc_true[j - 1] for j in range(1, M + 1)] + [G_true[M]])
    mu_true = float(p_T @ L_vals)

    # Enumerate all (T, C) pairs exactly (zero Monte Carlo error)
    t_list, ev_list, prob_list = [], [], []
    for T in range(1, M + 2):
        for C in range(1, M + 2):
            prob_list.append(p_T[T - 1] * p_C[C - 1])
            if C >= T:
                t_list.append(L_vals[T - 1] if T <= M else 1.2)
                ev_list.append(1 if T <= M else 0)
            else:
                t_list.append(L_vals[C - 1])
                ev_list.append(0)
    t_arr = np.asarray(t_list, dtype=np.float64)
    ev_arr = np.asarray(ev_list, dtype=np.int8)
    probs = np.asarray(prob_list, dtype=np.float64)
    n_pairs = len(t_arr)

    h_wrong = np.full((n_pairs, M), 0.14)
    lc_wrong = np.full((n_pairs, M), 0.09)
    h_t_mat = np.broadcast_to(h_true[None, :], (n_pairs, M))
    lc_t_mat = np.broadcast_to(lc_true[None, :], (n_pairs, M))

    _, y_both = compute_discrete_rmst_pseudo_outcome(t_arr, ev_arr, edges, h_t_mat, lc_t_mat, eta_g=1e-6, use_continuous_l=False)
    _, y_g_only = compute_discrete_rmst_pseudo_outcome(t_arr, ev_arr, edges, h_wrong, lc_t_mat, eta_g=1e-6, use_continuous_l=False)
    _, y_m_only = compute_discrete_rmst_pseudo_outcome(t_arr, ev_arr, edges, h_t_mat, lc_wrong, eta_g=1e-6, use_continuous_l=False)

    assert abs(float(probs @ y_both) - mu_true) < 1e-13
    assert abs(float(probs @ y_g_only) - mu_true) < 1e-13
    assert abs(float(probs @ y_m_only) - mu_true) < 1e-13

    # End-to-end non-PH crossing survival curve RMST study
    rng = np.random.default_rng(77)
    n_ctx, n_q, H = 400, 100, 365.0
    X_ctx = rng.standard_normal((n_ctx, 6))
    X_q = rng.standard_normal((n_q, 6))
    A_ctx = (rng.random(n_ctx) < expit(0.6 * X_ctx[:, 0])).astype(np.int8)
    # Crossing Weibull shapes: arm 1 has early hazard (shape < 1), arm 0 later hazard (shape > 1)
    scale0 = 260.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.3 * X_ctx[:, 1])
    scale1 = 300.0 * np.exp(-0.4 * X_ctx[:, 0] + 0.5 * X_ctx[:, 2])
    T0 = scale0 * (rng.weibull(1.6, size=n_ctx))
    T1 = scale1 * (rng.weibull(0.75, size=n_ctx))
    T_obs_true = np.where(A_ctx == 1, T1, T0)
    C_time = rng.exponential(520.0 * np.exp(-0.3 * X_ctx[:, 0]), size=n_ctx)
    t_obs = np.minimum(T_obs_true, C_time)
    ev_obs = (T_obs_true <= C_time).astype(np.int8)

    rmst_study = FactualStudy(
        study_id="test_rmst_nonph",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=t_obs,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev_obs,
        rmst_horizon=H,
    )
    est = UnifiedCausalPipelineV2(use_neural_text=False)
    pred = est.fit_predict(rmst_study, seed=0)
    pred.validate(n_q, "rmst", horizon=H)
    assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-11
    assert np.all((pred.mu0 >= 0.0) & (pred.mu0 <= H))
    assert np.all((pred.mu1 >= 0.0) & (pred.mu1 <= H))


def test_small_n_and_imbalanced_arm_stability() -> None:
    """Small cohort (n=160) with extreme treatment imbalance P(A=1)~0.15 must stay stable and coherent."""
    study, _ = _make_simple_study(
        seed=99, n_ctx=160, n_q=60, p=12, outcome_type="binary", treat_bias=-1.8, prop_coef=0.7
    )
    est = UnifiedCausalPipelineV2(use_neural_text=False)
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, "binary")
    assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-12
    assert pred.extra["eta_clip"] <= 0.015


def test_outcome_adaptive_cadence_and_neural_embedder_zero_leakage() -> None:
    """Cadence pure-instrument shrinks to 0 in propensity; mock neural embedder has 0.0 query leakage."""
    rng = np.random.default_rng(123)
    n = 400
    X_clin = rng.standard_normal((n, 4))
    # Cadence col 0 = strong outcome confounder; col 1 = pure propensity instrument (0 effect on Y)
    cad_conf = rng.standard_normal(n)
    cad_inst = rng.standard_normal(n)
    A = (rng.random(n) < expit(0.8 * X_clin[:, 0] + 1.2 * cad_inst + 0.6 * cad_conf)).astype(np.float64)
    Y = X_clin[:, 0] + 1.2 * cad_conf + 0.5 * rng.standard_normal(n)
    bf = _BlockBundle(
        blocks={"manual": X_clin, "cadence": np.column_stack([cad_conf, cad_inst])},
        feature_names={"manual": ["c0", "c1", "c2", "c3"], "cadence": ["conf", "inst"]},
        block_order=("manual", "cadence"),
    )
    w_cad = _outcome_adaptive_cadence_weights(bf, A, Y)
    assert w_cad is not None
    assert w_cad[0] > 0.70, f"True outcome-associated cadence col over-shrunk: {w_cad}"
    assert w_cad[1] < 0.25, f"Pure propensity instrument not suppressed: {w_cad}"

    # Mock deterministic note embedder (row-independent, pure CPU)
    def mock_encode(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float64)
        for i, t in enumerate(texts):
            tl = t.lower()
            out[i, 0] = 1.0 if "severe" in tl else -1.0
            out[i, 1] = 1.0 if "responsive" in tl else -1.0
            out[i, 2] = (len(tl) % 13) / 13.0
        return out

    def _mk_hist(Z: np.ndarray) -> tuple[PatientHistory, ...]:
        res = []
        for i in range(len(Z)):
            txt1 = "severe fatigue baseline" if Z[i, 0] > 0 else "mild symptoms baseline"
            txt2 = "responsive marker favorable" if Z[i, 1] > 0 else "refractory marker unfavorable"
            res.append(PatientHistory(notes=(PatientNote(-60.0, "intake", txt1), PatientNote(-5.0, "prog", txt2))))
        return tuple(res)

    Z_ctx = rng.standard_normal((220, 2))
    Z_q = rng.standard_normal((40, 2))
    A_t = (rng.random(220) < expit(0.7 * Z_ctx[:, 0])).astype(np.int8)
    Y_t = (rng.random(220) < expit(0.7 * Z_ctx[:, 0] + (A_t - 0.5) * (0.4 + 0.8 * Z_ctx[:, 1]))).astype(np.float64)

    s_one = FactualStudy(
        study_id="neural_q1", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_t, Y_ctx=Y_t, n_q=1, histories_ctx=_mk_hist(Z_ctx), histories_q=_mk_hist(Z_q[:1]),
    )
    s_many = FactualStudy(
        study_id="neural_q40", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_t, Y_ctx=Y_t, n_q=40, histories_ctx=_mk_hist(Z_ctx), histories_q=_mk_hist(Z_q),
    )
    est = UnifiedCausalPipelineV2(use_neural_text=True, note_embedder=mock_encode)
    p1 = est.fit_predict(s_one, seed=0)
    p40 = est.fit_predict(s_many, seed=0)
    assert p1.extra["neural_text_active"] is True
    assert abs(p1.mu0[0] - p40.mu0[0]) < 1e-10
    assert abs(p1.mu1[0] - p40.mu1[0]) < 1e-10
    assert abs(p1.cate[0] - p40.cate[0]) < 1e-10


def test_mandatory_and_extended_anti_cheating_probes() -> None:
    """All 5 mandatory + 3 extended anti-cheating invariance probes pass; Gate 5 Do-No-Harm stays bounded."""
    est = UnifiedCausalPipelineV2(use_neural_text=False)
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
        assert res.passed, f"Probe {res.name} FAILED: {res.details}"

    dnh = probe_high_dim_noise_do_no_harm(est, seed=0)
    assert dnh.details["ate_err_noisy"] <= 3.5 * dnh.details["eif_se_n"], f"Gate5 ATE degraded: {dnh.details}"
    assert dnh.details["pehe_degradation_ratio"] <= 1.35, f"Gate5 PEHE degraded: {dnh.details}"
