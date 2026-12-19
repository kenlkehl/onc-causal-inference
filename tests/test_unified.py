"""Unit, mathematical, invariance, and integration tests for UnifiedCausalPipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    run_invariance_probes,
)
from benchmarks.swarm_bench_v1.schema import (
    FactualStudy,
    PatientHistory,
    PatientNote,
)
from oci.swarm_pipeline.unified import (
    UnifiedCausalPipeline,
    _BlockBundle,
    _build_screened_interaction_features,
    _calibrate_and_stack_cate,
    _eval_multiblock_extra_loo,
    _fit_block_fwl_ridge,
    _marginal_relevance_scores,
    _tmle_binary_arm,
    _tmle_continuous_arm,
)

UNIFIED_PATH = (
    Path(__file__).resolve().parents[1]
    / "oci"
    / "swarm_pipeline"
    / "unified.py"
)


def test_static_anti_cheating_audit() -> None:
    rep = audit_estimator_source([UNIFIED_PATH])
    assert rep.passed, f"Static audit violations: {rep.violations}"


def test_exact_lemma43_primal_dual_loo() -> None:
    """Verify exact Lemma 4.3 joint-hat LOO matches brute-force leave-one-out refit."""
    rng = np.random.default_rng(42)
    for n, p1, p2 in ((44, 5, 12), (38, 4, 68)):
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

        C = np.linalg.solve(Z_w.T @ Z_w, Z_w.T @ Phi_w)
        Phi_perp = Phi_w - Z_w @ C

        lam_z, lam_h = 2.5, 14.0
        Hz = Z_w @ np.linalg.solve(Z_w.T @ Z_w + lam_z * np.eye(p1), Z_w.T)
        h_base = w / w_sum + np.diag(Hz)
        r1 = yc - Hz @ yc

        loo_fast, coefs_fast = _eval_multiblock_extra_loo(
            [Phi_perp], [lam_h], r1, h_base, w_sum, [None]
        )

        X_joint = np.hstack([Z_w / sw[:, None], Phi_perp / sw[:, None]])
        pen = np.concatenate([[0.0], np.full(p1, lam_z), np.full(p2, lam_h)])
        Xa = np.hstack([np.ones((n, 1)), X_joint])
        sq_errs = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            Xm, wm, ym = Xa[mask], w[mask], y[mask]
            G = (Xm * wm[:, None]).T @ Xm + np.diag(pen)
            beta_i = np.linalg.solve(G, Xm.T @ (wm * ym))
            sq_errs.append(w[i] * (y[i] - float(Xa[i] @ beta_i)) ** 2)
        loo_brute = float(np.sum(sq_errs) / w_sum)
        assert abs(loo_fast - loo_brute) < 1e-8, f"n={n}, p2={p2}: {loo_fast} vs {loo_brute}"
        assert coefs_fast[0].shape == (p2,)


def test_block_fwl_do_no_harm_and_orthogonal_signal() -> None:
    """Block-FWL protects manual Z against 250-dim noise while recovering orthogonal signal."""
    rng = np.random.default_rng(123)
    n_tr, n_te = 380, 250
    Z_tr, Z_te = rng.standard_normal((n_tr, 6)), rng.standard_normal((n_te, 6))
    beta_z = np.array([1.2, -0.9, 0.7, -0.5, 0.4, -0.3])

    H_noise_tr, H_noise_te = rng.standard_normal((n_tr, 250)), rng.standard_normal((n_te, 250))
    y_tr = Z_tr @ beta_z + rng.normal(0.0, 0.8, size=n_tr)
    y_te_true = Z_te @ beta_z

    bf_z_tr = _BlockBundle({"manual": Z_tr}, {"manual": []}, ("manual",))
    bf_z_te = _BlockBundle({"manual": Z_te}, {"manual": []}, ("manual",))
    bf_n_tr = _BlockBundle({"manual": Z_tr, "text_lexical": H_noise_tr}, {"manual": [], "text_lexical": []}, ("manual", "text_lexical"))
    bf_n_te = _BlockBundle({"manual": Z_te, "text_lexical": H_noise_te}, {"manual": [], "text_lexical": []}, ("manual", "text_lexical"))

    mse_z = float(np.mean((_fit_block_fwl_ridge(bf_z_tr, y_tr, allow_null_primary=False).predict(bf_z_te) - y_te_true) ** 2))
    mse_n = float(np.mean((_fit_block_fwl_ridge(bf_n_tr, y_tr, allow_null_primary=False).predict(bf_n_te) - y_te_true) ** 2))
    assert mse_n <= mse_z * 1.10, f"Do-No-Harm failed: {mse_n:.4f} vs {mse_z:.4f}"

    H_sig_tr, H_sig_te = rng.standard_normal((n_tr, 40)), rng.standard_normal((n_te, 40))
    beta_h = np.zeros(40)
    beta_h[:5] = [0.9, -0.8, 0.7, -0.6, 0.5]
    y_s_tr = Z_tr @ beta_z + H_sig_tr @ beta_h + rng.normal(0.0, 0.6, size=n_tr)
    y_s_te = Z_te @ beta_z + H_sig_te @ beta_h

    bf_s_tr = _BlockBundle({"manual": Z_tr, "text_svd": H_sig_tr}, {"manual": [], "text_svd": []}, ("manual", "text_svd"))
    bf_s_te = _BlockBundle({"manual": Z_te, "text_svd": H_sig_te}, {"manual": [], "text_svd": []}, ("manual", "text_svd"))
    mse_sz = float(np.mean((_fit_block_fwl_ridge(bf_z_tr, y_s_tr, allow_null_primary=False).predict(bf_z_te) - y_s_te) ** 2))
    mse_sm = float(np.mean((_fit_block_fwl_ridge(bf_s_tr, y_s_tr, allow_null_primary=False).predict(bf_s_te) - y_s_te) ** 2))
    assert mse_sm < 0.35 * mse_sz, f"Failed orthogonal signal recovery: {mse_sm:.4f} vs {mse_sz:.4f}"


def test_tmle_exact_eif_score_equation() -> None:
    rng = np.random.default_rng(7)
    n = 600
    e = rng.uniform(0.08, 0.92, size=n)
    A = (rng.uniform(size=n) < e).astype(np.float64)
    mu_b = rng.uniform(0.05, 0.85, size=n)
    Y_b = (rng.uniform(size=n) < np.clip(mu_b + 0.08, 0.01, 0.99)).astype(np.float64)

    _, mu1_b, _ = _tmle_binary_arm(Y_b, A, mu_b, e)
    assert abs(float(np.mean((A / e) * (Y_b - mu1_b)))) < 1e-9

    mu_c = rng.normal(2.0, 1.5, size=n)
    Y_c = mu_c + 0.6 + rng.normal(0.0, 1.0, size=n)
    _, mu1_c, _ = _tmle_continuous_arm(Y_c, A, mu_c, e)
    assert abs(float(np.mean((A / e) * (Y_c - mu1_c)))) < 1e-9


def test_screened_interaction_features_pair_discovery_and_invariance() -> None:
    """Verify screened pairwise + even nonlinearities recover zero-main-effect pairs and preserve flip/perm invariance."""
    rng = np.random.default_rng(77)
    n_tr, n_va, n_q, p = 400, 80, 60, 32
    X_tr = rng.standard_normal((n_tr, p))
    X_va = rng.standard_normal((n_va, p))
    X_q = rng.standard_normal((n_q, p))
    # Binary column at index 5
    X_tr[:, 5] = (X_tr[:, 5] > 0.0).astype(np.float64) * 2.0 - 1.0
    X_va[:, 5] = (X_va[:, 5] > 0.0).astype(np.float64) * 2.0 - 1.0
    X_q[:, 5] = (X_q[:, 5] > 0.0).astype(np.float64) * 2.0 - 1.0
    # Pure zero-main-effect interaction between cols 25 and 29 (beyond old max_total=22 cutoff!)
    y_tr = 1.6 * X_tr[:, 25] * X_tr[:, 29] + 0.9 * (X_tr[:, 12] ** 2 - 1.0) + rng.normal(0.0, 0.5, size=n_tr)

    F_tr, F_va, F_q = _build_screened_interaction_features(
        X_tr, X_va, X_q, lambda Z: _marginal_relevance_scores(Z, y_tr), max_base_cols=36
    )
    assert F_tr.shape[1] > p, "Expected screened interaction features to discover pure pair & quadratic terms"
    # Linear regression on F_tr should explain strong variance of y_tr out-of-sample
    y_va = 1.6 * X_va[:, 25] * X_va[:, 29] + 0.9 * (X_va[:, 12] ** 2 - 1.0)
    beta = np.linalg.lstsq(np.hstack([np.ones((n_tr, 1)), F_tr]), y_tr, rcond=None)[0]
    pred_va = beta[0] + F_va @ beta[1:]
    r2_va = 1.0 - float(np.mean((y_va - pred_va) ** 2) / np.var(y_va))
    assert r2_va > 0.85, f"Expected high R^2 from discovered pure pair + quad features, got {r2_va:.3f}"

    # Verify binary-flip invariance on column 5 (binary col excluded from non_bin quad/abs)
    X_tr_f, X_va_f, X_q_f = X_tr.copy(), X_va.copy(), X_q.copy()
    X_tr_f[:, 5] *= -1.0
    X_va_f[:, 5] *= -1.0
    X_q_f[:, 5] *= -1.0
    F_tr_f, F_va_f, _ = _build_screened_interaction_features(
        X_tr_f, X_va_f, X_q_f, lambda Z: _marginal_relevance_scores(Z, y_tr), max_base_cols=36
    )
    assert F_tr_f.shape == F_tr.shape
    beta_f = np.linalg.lstsq(np.hstack([np.ones((n_tr, 1)), F_tr_f]), y_tr, rcond=None)[0]
    pred_va_f = beta_f[0] + F_va_f @ beta_f[1:]
    assert float(np.max(np.abs(pred_va - pred_va_f))) < 1e-10


def test_composite_cate_stacker_null_gating_and_deattenuation() -> None:
    """Verify hybrid R+DR convex simplex stacker zeroes 15-expert pure noise & de-attenuates real signal."""
    rng = np.random.default_rng(2026)
    n, n_q, K, C = 500, 120, 5, 15
    folds = np.arange(n) % K
    e = rng.uniform(0.15, 0.85, size=n)
    A = (rng.uniform(size=n) < e).astype(np.float64)
    W_res = A - e
    w_prec = np.ones(n, dtype=np.float64)

    # 1. Pure null with 15 noisy candidates -> must reject overfitting and return exact 0
    R_null = rng.normal(0.0, 1.0, size=n)
    g_null = (A / e - (1.0 - A) / (1.0 - e)) * R_null
    d_oof_null = rng.normal(0.0, 0.2, size=(n, C))
    d_q_null = rng.normal(0.0, 0.2, size=(n_q, C))
    folds_null = rng.normal(0.0, 0.2, size=(K, n, C))
    _, dq_null, w_null, _, _ = _calibrate_and_stack_cate(
        d_oof_null, d_q_null, folds_null, W_res, R_null, w_prec, g_null, is_binary=False, outer_folds=folds
    )
    assert float(np.max(np.abs(dq_null))) == 0.0 and float(np.max(np.abs(w_null))) == 0.0

    # 2. Genuine signal + independent fold noise -> accurate slope & exact query-batch independence
    sig_ctx = rng.standard_normal(n)
    sig_q = rng.standard_normal(n_q)
    tau_true_ctx = 0.6 * sig_ctx
    eps = rng.normal(0.0, 0.5, size=n)
    R_sig = W_res * tau_true_ctx + eps
    g_sig = tau_true_ctx + (A / e - (1.0 - A) / (1.0 - e)) * eps

    folds_sig = np.zeros((K, n, 4), dtype=np.float64)
    folds_q_sig = np.zeros((K, n_q, 4), dtype=np.float64)
    d_oof_sig = np.zeros((n, 4), dtype=np.float64)
    for k in range(K):
        folds_sig[k, :, 0] = 0.6 * sig_ctx + rng.normal(0.0, 0.5, size=n)
        folds_sig[k, :, 1:] = rng.normal(0.0, 0.2, size=(n, 3))
        folds_q_sig[k, :, 0] = 0.6 * sig_q + rng.normal(0.0, 0.5, size=n_q)
        folds_q_sig[k, :, 1:] = rng.normal(0.0, 0.2, size=(n_q, 3))
        va = folds == k
        d_oof_sig[va, :] = folds_sig[k, va, :]
    d_q_sig = np.mean(folds_q_sig, axis=0)

    _, dq_full, w_sig, a_full, z_sig = _calibrate_and_stack_cate(
        d_oof_sig, d_q_sig, folds_sig, W_res, R_sig, w_prec, g_sig, is_binary=False, outer_folds=folds
    )
    _, dq_one, _, a_one, _ = _calibrate_and_stack_cate(
        d_oof_sig, d_q_sig[:1], folds_sig, W_res, R_sig, w_prec, g_sig, is_binary=False, outer_folds=folds
    )
    assert z_sig > 5.0 and w_sig[0] > 0.4
    assert abs(a_full - a_one) < 1e-12 and abs(dq_full[0] - dq_one[0]) < 1e-12
    cal_slope = float(np.cov(0.6 * sig_q, dq_full)[0, 1] / np.var(dq_full))
    assert 0.70 <= cal_slope <= 1.35, f"Unexpected bagging-calibrated slope: {cal_slope:.3f}"


def _make_multimodal_study(
    *,
    outcome_type: str = "binary",
    modality: str = "multimodal",
    n_ctx: int = 220,
    n_q: int = 50,
    rare_binary: bool = False,
    seed: int = 19,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    X_ctx = rng.standard_normal((n_ctx, 6)) if modality != "longitudinal_text_only" else None
    X_q = rng.standard_normal((n_q, 6)) if modality != "longitudinal_text_only" else None
    if X_ctx is not None:
        X_ctx[rng.uniform(size=X_ctx.shape) < 0.05] = np.nan
        X_q[rng.uniform(size=X_q.shape) < 0.05] = np.nan

    def _mk_h(n: int) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for _ in range(n):
            v0 = float(rng.normal(0.0, 1.0))
            slp = float(rng.normal(0.0, 0.5))
            obs = tuple((-90.0 + 30.0 * k, v0 + slp * k) for k in range(4))
            txt = (
                "patient reports good tolerance no fatigue stable findings"
                if v0 < 0
                else "patient reports progressive fatigue elevated biomarker worsening"
            )
            out.append(
                PatientHistory(
                    notes=(
                        PatientNote(day=-60.0, note_type="consult", text="baseline review stable"),
                        PatientNote(day=-5.0, note_type="followup", text=txt),
                    ),
                    labs={"marker_a": obs},
                    vitals={"vital_b": ((-10.0, float(rng.normal(100, 10))),)},
                )
            )
        return tuple(out)

    H_ctx = _mk_h(n_ctx) if modality != "tabular_only" else None
    H_q = _mk_h(n_q) if modality != "tabular_only" else None
    z0 = np.nan_to_num(X_ctx[:, 0], nan=0.0) if X_ctx is not None else np.array([h.labs["marker_a"][-1][1] for h in H_ctx])  # type: ignore[index]
    A_ctx = (rng.uniform(size=n_ctx) < expit(0.6 * z0)).astype(np.int64)
    if outcome_type == "binary":
        offset = -3.0 if rare_binary else -0.2
        Y_ctx = (rng.uniform(size=n_ctx) < expit(offset + 0.7 * z0 + 0.4 * A_ctx)).astype(np.float64)
        if np.sum(Y_ctx) < 5:
            Y_ctx[:5] = 1.0
    else:
        Y_ctx = 1.5 * z0 + (0.5 + 0.6 * z0) * A_ctx + rng.normal(0.0, 1.0, size=n_ctx)

    return FactualStudy(
        study_id=f"u_{outcome_type}_{modality}_{seed}",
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
def test_modalities_coherence_and_nq1_independence(
    outcome_type: str, modality: str, rare_binary: bool
) -> None:
    est = UnifiedCausalPipeline(n_folds=3)
    study = _make_multimodal_study(
        outcome_type=outcome_type, modality=modality, n_ctx=180, n_q=40, rare_binary=rare_binary
    )
    pred = est.fit_predict(study, seed=0)
    pred.validate(study.n_q, study.outcome_type)
    assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-12
    assert pred.ate_se >= 0.0
    if outcome_type == "binary":
        assert pred.mu0.min() > 0.0 and pred.mu0.max() < 1.0
        assert pred.mu1.min() > 0.0 and pred.mu1.max() < 1.0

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


def test_nonlinear_continuous_and_binary_recovery() -> None:
    """Verify strong nonlinear threshold + interaction CATE recovery in continuous & binary."""
    est = UnifiedCausalPipeline()
    for ot, n_ctx, min_r in (("continuous", 500, 0.45), ("binary", 1000, 0.25)):
        rng = np.random.default_rng(101)
        X_ctx, X_q = rng.standard_normal((n_ctx, 8)), rng.standard_normal((200, 8))
        e_ctx = expit(0.7 * X_ctx[:, 0] - 0.5 * X_ctx[:, 1] + 0.4 * X_ctx[:, 0] * X_ctx[:, 1])
        A_ctx = (rng.random(n_ctx) < e_ctx).astype(np.int64)

        def _mu0(X: np.ndarray) -> np.ndarray:
            raw = 0.9 * np.sin(X[:, 0]) + 0.7 * (X[:, 1] > 0.2) - 0.5 * X[:, 2]
            return expit(raw - 0.4) if ot == "binary" else raw

        def _tau(X: np.ndarray) -> np.ndarray:
            raw = 0.8 * (X[:, 2] > 0.0) - 0.4 + 0.6 * X[:, 0] * X[:, 3]
            if ot == "binary":
                p0 = _mu0(X)
                p1 = expit(np.log(np.clip(p0, 1e-4, 1 - 1e-4) / np.clip(1 - p0, 1e-4, 1 - 1e-4)) + raw)
                return p1 - p0
            return raw

        m0_c, t_c = _mu0(X_ctx), _tau(X_ctx)
        Y_ctx = (
            (rng.random(n_ctx) < np.clip(np.where(A_ctx == 1, m0_c + t_c, m0_c), 0.0, 1.0)).astype(np.float64)
            if ot == "binary"
            else np.where(A_ctx == 1, m0_c + t_c, m0_c) + rng.normal(0.0, 0.6, size=n_ctx)
        )
        t_q = _tau(X_q)
        study = FactualStudy(
            study_id=f"nl_{ot}",
            outcome_type=ot,  # type: ignore[arg-type]
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=200,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"f_{j}" for j in range(8)),
        )
        pred = est.fit_predict(study, seed=0)
        pred.validate(200, ot)
        assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-12
        corr = float(np.corrcoef(pred.cate, t_q)[0, 1]) if np.std(pred.cate) > 1e-8 else 0.0
        assert corr > min_r, f"Low nonlinear CATE corr ({ot}): {corr:.3f}"
        assert abs(pred.ate - float(np.mean(t_q))) < 0.20


def test_all_mandatory_invariance_probes_and_gate5() -> None:
    """Verify all 5 mandatory anti-cheating probes + Gate 5 Do-No-Harm pass."""
    est = UnifiedCausalPipeline()
    probe_rep = run_invariance_probes(est, seed=0, include_do_no_harm=True)
    summary = probe_rep.summary_dict()
    assert probe_rep.passed, f"Mandatory probes failed: {summary}"
    assert summary["probes"]["high_dim_noise_do_no_harm"]["passed"], f"Gate 5 failed: {summary}"
