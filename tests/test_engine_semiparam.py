"""Unit & mathematical invariance tests for SemiparametricCausalPipeline."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    run_invariance_probes,
)
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.engine_semiparam import (
    LocalBlockFeatures,
    SemiparametricCausalPipeline,
    _calibrate_and_simplex_stack_cate,
    _eval_multiblock_extra_loo,
    _fit_block_fwl_ridge,
    _fit_block_screened_ridge_smooth,
    _tmle_binary_arm,
    _tmle_continuous_arm,
)


def test_exact_lemma43_primal_dual_and_bruteforce_loo():
    """Verify exact Lemma 4.3 joint-hat LOO matches brute-force leave-one-out refit (primal & dual)."""
    rng = np.random.default_rng(42)
    for n, p1, p2 in ((45, 5, 12), (40, 4, 70)):  # tests both P <= n (primal) and P > n (dual)
        Z = rng.standard_normal((n, p1))
        Phi = rng.standard_normal((n, p2))
        w = rng.uniform(0.3, 2.0, size=n)
        y = Z @ np.linspace(0.5, -0.5, p1) + 0.3 * Phi[:, 0] + rng.normal(0.0, 0.5, size=n)

        w_sum = float(np.sum(w))
        sw = np.sqrt(w)
        y_mean = float((w @ y) / w_sum)
        yc = (y - y_mean) * sw
        Z_w = (Z - (w @ Z) / w_sum) * sw[:, None]
        Phi_w = (Phi - (w @ Phi) / w_sum) * sw[:, None]

        # Exact FWL projection of Phi orthogonal to Z
        C = np.linalg.solve(Z_w.T @ Z_w, Z_w.T @ Phi_w)
        Phi_perp = Phi_w - Z_w @ C

        lam_z = 2.5
        lam_h = 15.0
        # Block 0 hat and residual
        Hz = Z_w @ np.linalg.solve(Z_w.T @ Z_w + lam_z * np.eye(p1), Z_w.T)
        h_base = w / w_sum + np.diag(Hz)
        r1 = yc - Hz @ yc

        loo_fast, coefs_fast = _eval_multiblock_extra_loo(
            [Phi_perp], [lam_h], r1, h_base, w_sum, [None]
        )

        # Brute-force leave-one-out refit of the EXACT same joint ridge problem
        # min sum_{j != i} w_j (y_j - b0 - z_j^T b_z - phi_perp_j^T b_h)^2 + lam_z ||b_z||^2 + lam_h ||b_h||^2
        # using fixed centered/orthogonalized predictors on the joint weighted design:
        X_joint = np.hstack([Z_w / sw[:, None], Phi_perp / sw[:, None]])
        pen = np.concatenate([[0.0], np.full(p1, lam_z), np.full(p2, lam_h)])
        Xa = np.hstack([np.ones((n, 1)), X_joint])
        sq_errs = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            Xm = Xa[mask]
            wm = w[mask]
            ym = y[mask]
            G = (Xm * wm[:, None]).T @ Xm + np.diag(pen)
            beta_i = np.linalg.solve(G, Xm.T @ (wm * ym))
            pred_i = float(Xa[i] @ beta_i)
            sq_errs.append(w[i] * (y[i] - pred_i) ** 2)
        loo_brute = float(np.sum(sq_errs) / w_sum)
        assert abs(loo_fast - loo_brute) < 1e-8, f"n={n}, p2={p2}: {loo_fast} vs {loo_brute}"
        assert coefs_fast[0].shape == (p2,)


def test_block_fwl_do_no_harm_and_orthogonal_signal_recovery():
    """Verify Block-FWL shrinks pure-noise high-dim block while recovering genuine orthogonal signal."""
    rng = np.random.default_rng(123)
    n_tr, n_te = 400, 300
    Z_tr = rng.standard_normal((n_tr, 6))
    Z_te = rng.standard_normal((n_te, 6))
    beta_z = np.array([1.2, -0.9, 0.7, -0.5, 0.4, -0.3])

    # Pure noise 250-dim text block
    H_noise_tr = rng.standard_normal((n_tr, 250))
    H_noise_te = rng.standard_normal((n_te, 250))
    y_tr = Z_tr @ beta_z + rng.normal(0.0, 0.8, size=n_tr)
    y_te_true = Z_te @ beta_z

    bf_tr = LocalBlockFeatures(
        blocks={"manual": Z_tr, "text_lexical": H_noise_tr},
        feature_names={"manual": [], "text_lexical": []},
        block_order=("manual", "text_lexical"),
    )
    bf_te = LocalBlockFeatures(
        blocks={"manual": Z_te, "text_lexical": H_noise_te},
        feature_names={"manual": [], "text_lexical": []},
        block_order=("manual", "text_lexical"),
    )
    bf_z_tr = LocalBlockFeatures(
        blocks={"manual": Z_tr}, feature_names={"manual": []}, block_order=("manual",)
    )
    bf_z_te = LocalBlockFeatures(
        blocks={"manual": Z_te}, feature_names={"manual": []}, block_order=("manual",)
    )

    m_z = _fit_block_fwl_ridge(bf_z_tr, y_tr, allow_null_primary=False)
    m_mm = _fit_block_fwl_ridge(bf_tr, y_tr, allow_null_primary=False)
    mse_z = float(np.mean((m_z.predict(bf_z_te) - y_te_true) ** 2))
    mse_mm = float(np.mean((m_mm.predict(bf_te) - y_te_true) ** 2))
    assert mse_mm <= mse_z * 1.10, f"Do-No-Harm failed: mse_mm={mse_mm:.4f} vs mse_z={mse_z:.4f}"

    # Now add genuine orthogonal text signal
    H_sig_tr = rng.standard_normal((n_tr, 40))
    H_sig_te = rng.standard_normal((n_te, 40))
    beta_h = np.zeros(40)
    beta_h[:5] = [0.9, -0.8, 0.7, -0.6, 0.5]
    y_sig_tr = Z_tr @ beta_z + H_sig_tr @ beta_h + rng.normal(0.0, 0.6, size=n_tr)
    y_sig_te_true = Z_te @ beta_z + H_sig_te @ beta_h

    bf_sig_tr = LocalBlockFeatures(
        blocks={"manual": Z_tr, "text_svd": H_sig_tr},
        feature_names={"manual": [], "text_svd": []},
        block_order=("manual", "text_svd"),
    )
    bf_sig_te = LocalBlockFeatures(
        blocks={"manual": Z_te, "text_svd": H_sig_te},
        feature_names={"manual": [], "text_svd": []},
        block_order=("manual", "text_svd"),
    )
    m_sig_z = _fit_block_fwl_ridge(bf_z_tr, y_sig_tr, allow_null_primary=False)
    m_sig_mm = _fit_block_fwl_ridge(bf_sig_tr, y_sig_tr, allow_null_primary=False)
    mse_sig_z = float(np.mean((m_sig_z.predict(bf_z_te) - y_sig_te_true) ** 2))
    mse_sig_mm = float(np.mean((m_sig_mm.predict(bf_sig_te) - y_sig_te_true) ** 2))
    assert mse_sig_mm < 0.35 * mse_sig_z, f"Failed to recover orthogonal text signal: {mse_sig_mm} vs {mse_sig_z}"


def test_tmle_exact_eif_score_equation():
    """Verify binary and continuous weighted-intercept TMLE solve the EIF score equation to 1e-9."""
    rng = np.random.default_rng(7)
    n = 600
    e = rng.uniform(0.08, 0.92, size=n)
    A = (rng.uniform(size=n) < e).astype(np.float64)
    mu_init_bin = rng.uniform(0.05, 0.85, size=n)
    Y_bin = (rng.uniform(size=n) < np.clip(mu_init_bin + 0.08, 0.01, 0.99)).astype(np.float64)

    _, mu1_star, _ = _tmle_binary_arm(Y_bin, A, mu_init_bin, e)
    score_bin = float(np.mean((A / e) * (Y_bin - mu1_star)))
    assert abs(score_bin) < 1e-9, f"Binary TMLE EIF score residual = {score_bin}"

    mu_init_cont = rng.normal(2.0, 1.5, size=n)
    Y_cont = mu_init_cont + 0.6 + rng.normal(0.0, 1.0, size=n)
    _, mu1_c_star, _ = _tmle_continuous_arm(Y_cont, A, mu_init_cont, e)
    score_cont = float(np.mean((A / e) * (Y_cont - mu1_c_star)))
    assert abs(score_cont) < 1e-9, f"Continuous TMLE EIF score residual = {score_cont}"


def _make_multimodal_synthetic_study(
    *,
    outcome_type: str = "binary",
    modality: str = "multimodal",
    n_ctx: int = 240,
    n_q: int = 60,
    rare_binary: bool = False,
    seed: int = 19,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, 6)) if modality != "longitudinal_text_only" else None
    X_q = rng.standard_normal((n_q, 6)) if modality != "longitudinal_text_only" else None
    if X_ctx is not None:
        X_ctx[rng.uniform(size=X_ctx.shape) < 0.05] = np.nan
        X_q[rng.uniform(size=X_q.shape) < 0.05] = np.nan

    def _make_histories(n: int) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for i in range(n):
            v0 = float(rng.normal(0.0, 1.0))
            slope = float(rng.normal(0.0, 0.5))
            obs = tuple((-90.0 + 30.0 * k, v0 + slope * k) for k in range(4))
            note_txt = (
                "patient reports good tolerance no fatigue stable findings"
                if v0 < 0
                else "patient reports progressive fatigue elevated biomarker worsening"
            )
            out.append(
                PatientHistory(
                    notes=(
                        PatientNote(day=-60.0, note_type="consult", text="baseline review stable"),
                        PatientNote(day=-5.0, note_type="followup", text=note_txt),
                    ),
                    labs={"marker_a": obs},
                    vitals={"vital_b": ((-10.0, float(rng.normal(100, 10))),)},
                )
            )
        return tuple(out)

    H_ctx = _make_histories(n_ctx) if modality != "tabular_only" else None
    H_q = _make_histories(n_q) if modality != "tabular_only" else None

    z0 = np.nan_to_num(X_ctx[:, 0], nan=0.0) if X_ctx is not None else np.array([h.labs["marker_a"][-1][1] for h in H_ctx])  # type: ignore[index]
    p_treat = 1.0 / (1.0 + np.exp(-0.6 * z0))
    A_ctx = (rng.uniform(size=n_ctx) < p_treat).astype(np.int64)
    if outcome_type == "binary":
        offset = -3.0 if rare_binary else -0.2
        p_y = 1.0 / (1.0 + np.exp(-(offset + 0.7 * z0 + 0.4 * A_ctx)))
        Y_ctx = (rng.uniform(size=n_ctx) < p_y).astype(np.float64)
        if np.sum(Y_ctx) < 4:
            Y_ctx[:4] = 1.0
    else:
        Y_ctx = 1.5 * z0 + (0.5 + 0.6 * z0) * A_ctx + rng.normal(0.0, 1.0, size=n_ctx)

    return FactualStudy(
        study_id=f"unit_{outcome_type}_{modality}_{seed}",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality=modality,  # type: ignore[arg-type]
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j}" for j in range(6)) if X_ctx is not None else (),
        histories_ctx=H_ctx,
        histories_q=H_q,
    )


@pytest.mark.parametrize(
    "outcome_type,modality,rare_binary",
    [
        ("binary", "tabular_only", False),
        ("continuous", "tabular_only", False),
        ("binary", "longitudinal_text_only", False),
        ("continuous", "multimodal", False),
        ("binary", "multimodal", True),
    ],
)
def test_pipeline_modalities_coherence_and_edge_cases(outcome_type, modality, rare_binary):
    """Test all modalities, rare binary feasibility, exact coherence, and n_q=1."""
    est = SemiparametricCausalPipeline(n_folds=3)
    study = _make_multimodal_synthetic_study(
        outcome_type=outcome_type, modality=modality, n_ctx=180, n_q=40, rare_binary=rare_binary
    )
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, study.outcome_type)
    assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-12
    assert pred.ate_se >= 0.0
    if outcome_type == "binary":
        assert pred.mu0.min() > 0.0 and pred.mu0.max() < 1.0
        assert pred.mu1.min() > 0.0 and pred.mu1.max() < 1.0

    # Query batch size 1 must match row 0 of full query batch exactly
    study_1 = FactualStudy(
        study_id=study.study_id + "_q1",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=1,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=None if study.X_manual_q is None else study.X_manual_q[:1],
        manual_feature_names=study.manual_feature_names,
        histories_ctx=study.histories_ctx,
        histories_q=None if study.histories_q is None else study.histories_q[:1],
    )
    pred_1 = est.fit_predict(study_1, seed=0)
    pred_1.validate(1, study.outcome_type)
    assert abs(pred_1.mu0[0] - pred.mu0[0]) < 1e-10
    assert abs(pred_1.mu1[0] - pred.mu1[0]) < 1e-10
    assert abs(pred_1.cate[0] - pred.cate[0]) < 1e-10


def test_static_audit_and_all_anti_cheating_probes_plus_gate5():
    """Verify static AST audit, all 5 mandatory anti-cheating probes, and Gate 5 Do-No-Harm."""
    src_path = (
        Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline" / "engine_semiparam.py"
    )
    static_rep = audit_estimator_source([src_path])
    assert static_rep.passed, f"Static audit violations: {static_rep.violations}"

    est = SemiparametricCausalPipeline()
    probe_rep = run_invariance_probes(est, seed=0, include_do_no_harm=True)
    summary = probe_rep.summary_dict()
    assert probe_rep.passed, f"Mandatory probes failed: {summary}"

    # Verify Gate 5 Do-No-Harm ratio is dramatically improved over uniform ridge (2.66x -> <=1.25x)
    dnh = summary["probes"]["high_dim_noise_do_no_harm"]
    assert dnh["passed"], f"Gate 5 Do-No-Harm failed: {dnh}"


def test_symmetric_non_manual_multiblock_fwl_and_block_screened():
    """Verify non-manual symmetric multi-block FWL and block-screened smooth ridge isolate sparse block signal."""
    rng = np.random.default_rng(77)
    n_tr, n_te = 360, 200
    # Block 0 ("longitudinal_ts") is pure noise; Block 1 ("text_lexical") has sparse 3-feature signal
    B0_tr = rng.standard_normal((n_tr, 60))
    B0_te = rng.standard_normal((n_te, 60))
    B1_tr = rng.standard_normal((n_tr, 120))
    B1_te = rng.standard_normal((n_te, 120))
    beta1 = np.zeros(120)
    beta1[:3] = [1.4, -1.2, 1.0]
    y_tr = B1_tr @ beta1 + rng.normal(0.0, 0.7, size=n_tr)
    y_te_true = B1_te @ beta1

    bf_tr = LocalBlockFeatures(
        blocks={"longitudinal_ts": B0_tr, "text_lexical": B1_tr},
        feature_names={"longitudinal_ts": [], "text_lexical": []},
        block_order=("longitudinal_ts", "text_lexical"),
    )
    bf_te = LocalBlockFeatures(
        blocks={"longitudinal_ts": B0_te, "text_lexical": B1_te},
        feature_names={"longitudinal_ts": [], "text_lexical": []},
        block_order=("longitudinal_ts", "text_lexical"),
    )

    m_sym = _fit_block_fwl_ridge(bf_tr, y_tr, allow_null_primary=False)
    assert not m_sym.primary_fwl, "Non-manual block order should run symmetric multi-block LOO-CV"

    inner_folds = np.arange(n_tr) % 3
    _, p_te_scr, _ = _fit_block_screened_ridge_smooth(bf_tr, bf_te, bf_te, y_tr, inner_folds)
    r2_scr = 1.0 - float(np.mean((p_te_scr - y_te_true) ** 2)) / float(np.var(y_te_true))
    assert r2_scr > 0.75, f"Block-screened smooth ridge failed to isolate sparse block signal: R2={r2_scr:.3f}"


def test_hybrid_cate_stacker_null_gating_and_bagging_deattenuation():
    """Verify hybrid R+DR CATE stacker zeros pure noise and de-attenuates bagged signal without query leakage."""
    rng = np.random.default_rng(314)
    n, n_q, K, C = 500, 120, 5, 3
    e = rng.uniform(0.15, 0.85, size=n)
    A = (rng.uniform(size=n) < e).astype(np.float64)
    W_res = A - e
    w_prec = np.ones(n, dtype=np.float64)

    # Pure null regime: independent noise candidates must be gated to exact 0
    R_null = rng.normal(0.0, 1.0, size=n)
    g_null = (A / e - (1.0 - A) / (1.0 - e)) * R_null
    d_oof_null = rng.normal(0.0, 0.2, size=(n, C))
    d_q_null = rng.normal(0.0, 0.2, size=(n_q, C))
    folds_null = rng.normal(0.0, 0.2, size=(K, n, C))
    _, dq_null, w_null, _, _ = _calibrate_and_simplex_stack_cate(
        d_oof_null, d_q_null, folds_null, W_res, R_null, w_prec, g_null
    )
    assert float(np.max(np.abs(dq_null))) == 0.0 and float(np.max(np.abs(w_null))) == 0.0

    # Genuine signal with fold noise: verify de-attenuation lifts bagged query scale and ignores query batch
    sig_ctx = rng.standard_normal(n)
    sig_q = rng.standard_normal(n_q)
    tau_true_ctx = 0.6 * sig_ctx
    eps = rng.normal(0.0, 0.5, size=n)
    R_sig = W_res * tau_true_ctx + eps
    g_sig = tau_true_ctx + (A / e - (1.0 - A) / (1.0 - e)) * eps

    # Fold-k candidate 0 = signal + independent fold noise (so rho_bag < 1 on both ctx and K-fold bagged query)
    folds_sig = np.zeros((K, n, 2), dtype=np.float64)
    folds_q_sig = np.zeros((K, n_q, 2), dtype=np.float64)
    d_oof_sig = np.zeros((n, 2), dtype=np.float64)
    for k in range(K):
        folds_sig[k, :, 0] = 0.6 * sig_ctx + rng.normal(0.0, 0.55, size=n)
        folds_sig[k, :, 1] = rng.normal(0.0, 0.2, size=n)
        folds_q_sig[k, :, 0] = 0.6 * sig_q + rng.normal(0.0, 0.55, size=n_q)
        va = (np.arange(n) % K) == k
        d_oof_sig[va, 0] = folds_sig[k, va, 0]
        d_oof_sig[va, 1] = folds_sig[k, va, 1]
    d_q_sig = np.mean(folds_q_sig, axis=0)

    _, dq_full, w_sig, scale_full, z_sig = _calibrate_and_simplex_stack_cate(
        d_oof_sig, d_q_sig, folds_sig, W_res, R_sig, w_prec, g_sig
    )
    _, dq_one, _, scale_one, _ = _calibrate_and_simplex_stack_cate(
        d_oof_sig, d_q_sig[:1], folds_sig, W_res, R_sig, w_prec, g_sig
    )
    assert z_sig > 5.0 and w_sig[0] > 0.5
    assert abs(scale_full - scale_one) < 1e-12 and abs(dq_full[0] - dq_one[0]) < 1e-12
    # Calibrated slope on K-fold bagged query signal should be near 1.0 (de-attenuated by 1/rho_bag!)
    cal_slope = float(np.cov(0.6 * sig_q, dq_full)[0, 1] / np.var(dq_full))
    assert 0.70 <= cal_slope <= 1.35, f"Bagging de-attenuation slope out of range: {cal_slope:.3f}"
