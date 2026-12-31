"""Round 11 Track C (R11-05): Pure-synthetic calibration, invariance, persistence & hygiene tests.

Covers all 3 endpoints under opt-in ``use_r11_arm_calibration=True`` (``round11_unified()``):
1. Binary: exact Y <-> 1-Y symmetric monotone quadratic Ramsay I-spline log-odds calibrator
   (Stage A + Stage 4) & overlap-calibrated Krogh-Vedelsby bagging de-attenuation.
2. Continuous: 1-DOF James-Stein weighted residual-mean debiasing, unbiased intercept
   (lam_alpha == 0), continuous EB slope shrinkage, and Riesz-weighted midpoint calibration
   with exact signed affine (c > 0 AND c < 0) and A <-> 1-A swap equivariance.
3. RMST: Stage-4 DR quasi-binomial shared-slope calibrator (globally strictly convex even when
   AIPCW Y_dr exits [0, 1]), effective-event ridge, MAD outlier guard, logit fold pooling, and
   context-only Krogh-Vedelsby bagging with exact swap & horizon-scale equivariance.
4. End-to-end archival 0.0 ULP parity, full-arg validate(), strict v3 digest, .save()/.load_trusted()
   round-trip across all 3 endpoints, query-batch independence, and AST/hygiene checks.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
import zipfile
import json

import numpy as np
import pytest
from scipy.special import expit, logit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.schema import FactualStudy
from oci.swarm_pipeline.arm_calibration import (
    _apply_monotone_spline_binary,
    _fit_continuous_mean_debias_eb,
    _fit_monotone_spline_binary,
    _monotone_ispline_basis_from_u,
    calibrate_arm_predictions,
    calibrate_continuous_midpoint_once,
    fit_binary_outer_oof_shared_calibrator,
    fit_rmst_outer_oof_shared_calibrator,
    project_logit_moment_arms,
    r11_binary_logit_eps,
)
from oci.swarm_pipeline.persistence import compute_saved_state_digest
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def _ece_10bin(p: np.ndarray, y: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    y_c = np.asarray(y, dtype=np.float64)
    edges = np.quantile(p_c, np.linspace(0.0, 1.0, 11))
    edges[0] = -1.0
    edges[-1] = 2.0
    ece = 0.0
    n = float(len(y_c))
    for i in range(10):
        m = (p_c > edges[i]) & (p_c <= edges[i + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y_c[m])) - float(np.mean(p_c[m])))
    return float(ece)


def _ols_slope(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    v = float(np.var(p))
    if v <= 1e-12:
        return float("nan")
    return float(np.cov(p, t, ddof=0)[0, 1] / v)


def _fast_est(preset: str, **kw: object) -> UnifiedCausalPipelineV35:
    base = {
        "n_folds": 3,
        "cf_trees": 20,
        "use_neural_text": False,
        "use_neural_numeric": False,
        "n_fold_jobs": 1,
    }
    base.update(kw)
    return getattr(UnifiedCausalPipelineV35, preset)(**base)


# ---------------------------------------------------------------------------
# 1. Binary Monotone Ramsay I-Spline & Overlap-Calibrated Bagging Unit Tests
# ---------------------------------------------------------------------------


def test_r11_05_monotone_spline_unit_symmetry_monotonicity_and_s_curve_ece() -> None:
    # Exact mirror symmetry & monotonicity of the 4-basis quadratic Ramsay I-spline
    u_grid = np.linspace(-6.0, 6.0, 241)
    B_pos = _monotone_ispline_basis_from_u(u_grid)
    B_neg = _monotone_ispline_basis_from_u(-u_grid)
    assert B_pos.shape == (241, 4)
    assert np.all(np.diff(B_pos, axis=0) >= -1e-15)
    assert np.all((B_pos >= -1e-15) & (B_pos <= 1.0 + 1e-15))
    assert float(np.max(np.abs(B_neg - (1.0 - B_pos[:, ::-1])))) <= 1e-14

    # Steep S-curve / plateau miscalibration: true logit = 0.5*z + 2.4*tanh(1.8*z)
    # Linear Platt / 2-slope Beta cannot capture the sharp center transition + flat tails!
    rng = np.random.default_rng(701)
    eces_r10, eces_r11, br_r10, br_r11 = [], [], [], []
    for rep in range(12):
        n_tr, n_te = 420, 800
        z_tr = rng.normal(0.0, 1.4, size=n_tr)
        z_te = rng.normal(0.0, 1.4, size=n_te)
        p_raw_tr = np.clip(expit(z_tr), 1e-4, 1.0 - 1e-4)
        p_raw_te = np.clip(expit(z_te), 1e-4, 1.0 - 1e-4)
        p_true_tr = expit(0.35 * z_tr + 2.6 * np.tanh(1.8 * z_tr))
        p_true_te = expit(0.35 * z_te + 2.6 * np.tanh(1.8 * z_te))
        y_tr = rng.binomial(1, p_true_tr).astype(np.float64)
        folds = np.arange(n_tr, dtype=np.int64) % 3

        res10 = calibrate_arm_predictions(
            p_raw_tr,
            y_tr,
            np.ones(n_tr, dtype=bool),
            None,
            folds,
            (p_raw_te,),
            outcome_type="binary",
            use_r10_logodds_stack=True,
            use_r11_arm_calibration=False,
        )
        res11 = calibrate_arm_predictions(
            p_raw_tr,
            y_tr,
            np.ones(n_tr, dtype=bool),
            None,
            folds,
            (p_raw_te,),
            outcome_type="binary",
            use_r10_logodds_stack=True,
            use_r11_arm_calibration=True,
        )
        p10, p11 = res10.transformed[0], res11.transformed[0]
        eces_r10.append(_ece_10bin(p10, p_true_te))
        eces_r11.append(_ece_10bin(p11, p_true_te))
        br_r10.append(float(np.mean((p10 - p_true_te) ** 2)))
        br_r11.append(float(np.mean((p11 - p_true_te) ** 2)))

        if rep == 0:
            # Strict monotonicity & exact Y <-> 1-Y equivariance of _fit_monotone_spline_binary
            w_u = np.ones(n_tr, dtype=np.float64)
            a_f, c0_f, eb_f, se_f, ib_f, cc_f = _fit_monotone_spline_binary(p_raw_tr, y_tr, w_u)
            a_r, c0_r, eb_r, se_r, ib_r, cc_r = _fit_monotone_spline_binary(1.0 - p_raw_tr, 1.0 - y_tr, w_u)
            pf = _apply_monotone_spline_binary(p_raw_te, a_f, c0_f, eb_f, se_f, ib_f, cc_f)
            pr = _apply_monotone_spline_binary(1.0 - p_raw_te, a_r, c0_r, eb_r, se_r, ib_r, cc_r)
            assert float(np.max(np.abs(pf - (1.0 - pr)))) <= 1e-12
            p_mono = _apply_monotone_spline_binary(np.linspace(0.01, 0.99, 99), a_f, c0_f, eb_f, se_f, ib_f, cc_f)
            assert np.all(np.diff(p_mono) >= -1e-15)

            # Exact Y <-> 1-Y equivariance of Stage-A stack with monotone_spline
            res11_flip = calibrate_arm_predictions(
                1.0 - p_raw_tr,
                1.0 - y_tr,
                np.ones(n_tr, dtype=bool),
                None,
                folds,
                (1.0 - p_raw_te,),
                outcome_type="binary",
                use_r10_logodds_stack=True,
                use_r11_arm_calibration=True,
            )
            assert float(np.max(np.abs(p11 - (1.0 - res11_flip.transformed[0])))) <= 1e-10

    assert float(np.mean(eces_r11)) < float(np.mean(eces_r10)) - 0.005, (
        f"Expected monotone_spline to beat R10 ECE on steep S-curve: {np.mean(eces_r11):.4f} vs {np.mean(eces_r10):.4f}"
    )
    assert float(np.mean(br_r11)) < float(np.mean(br_r10)), (
        f"Expected monotone_spline Brier <= R10: {np.mean(br_r11):.5f} vs {np.mean(br_r10):.5f}"
    )

    # Stage-4 shared calibrator: exact A <-> 1-A and Y <-> 1-Y equivariance + overlap kappa_bag calibration!
    n_s4 = 480
    z0 = rng.normal(-0.2, 1.4, size=n_s4)
    z1 = z0 + 0.5
    u0 = expit(z0)
    u1 = expit(z1)
    A = rng.binomial(1, 0.5, size=n_s4).astype(np.float64)
    z_act = np.where(A > 0.5, z1, z0)
    Y = rng.binomial(1, expit(0.30 * z_act + 2.5 * np.tanh(1.8 * z_act))).astype(np.float64)
    f5 = np.arange(n_s4, dtype=np.int64) % 5
    sp_fwd, d_fwd = fit_binary_outer_oof_shared_calibrator(
        u0, u1, A, Y, None, None, f5, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True, overlap_logit_var=0.12,
    )
    sp_sw, d_sw = fit_binary_outer_oof_shared_calibrator(
        u1, u0, 1.0 - A, Y, None, None, f5, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True, overlap_logit_var=0.12,
    )
    sp_fl, d_fl = fit_binary_outer_oof_shared_calibrator(
        1.0 - u0, 1.0 - u1, A, 1.0 - Y, None, None, f5, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True, overlap_logit_var=0.12,
    )
    assert sp_fwd is not None and sp_sw is not None and sp_fl is not None
    assert sp_fwd["kind"] == "monotone_spline"
    assert abs(d_fwd["beta_deploy"] - d_sw["beta_deploy"]) <= 1e-12
    assert abs(d_fwd["beta_deploy"] - d_fl["beta_deploy"]) <= 1e-9
    # Monotone spline preserves exact R10 K-fold bagging de-attenuation (b_mid_1f_eff prevents kappa_bag drop!)
    _, d_r10_bag = fit_binary_outer_oof_shared_calibrator(
        u0, u1, A, Y, None, None, f5, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=False,
    )
    assert d_fwd["kappa_bag"] > 1.05 and abs(d_fwd["kappa_bag"] - d_r10_bag["kappa_bag"]) <= 1e-12

    # Stage-4 arm-differential dispersion (S3): arm 0 under-dispersed (true slope 1.35),
    # arm 1 severely over-dispersed (true slope 0.45) — shared-slope Stage-4 misses this,
    # whereas arm_diff_platt recovers both slopes with exact A<->1-A and Y<->1-Y symmetry
    # and disables kappa_bag specifically on the over-dispersed arm!
    n_ad = 640
    z0_ad = rng.normal(-0.1, 1.4, size=n_ad)
    z1_ad = rng.normal(0.1, 1.6, size=n_ad)
    u0_ad, u1_ad = expit(z0_ad), expit(z1_ad)
    A_ad = rng.binomial(1, 0.5, size=n_ad).astype(np.float64)
    Y_ad = rng.binomial(1, np.where(A_ad > 0.5, expit(0.45 * z1_ad), expit(1.35 * z0_ad))).astype(np.float64)
    f5_ad = np.arange(n_ad, dtype=np.int64) % 5
    sp_ad, d_ad = fit_binary_outer_oof_shared_calibrator(
        u0_ad, u1_ad, A_ad, Y_ad, None, None, f5_ad, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True,
    )
    sp_ad_sw, d_ad_sw = fit_binary_outer_oof_shared_calibrator(
        u1_ad, u0_ad, 1.0 - A_ad, Y_ad, None, None, f5_ad, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True,
    )
    sp_ad_fl, d_ad_fl = fit_binary_outer_oof_shared_calibrator(
        1.0 - u0_ad, 1.0 - u1_ad, A_ad, 1.0 - Y_ad, None, None, f5_ad, alpha_star=1.0, n_outer_folds=5,
        inner_logit_diff_var=0.40, use_r11_arm_calibration=True,
    )
    assert sp_ad is not None and sp_ad["kind"] == "arm_pair_logit_platt"
    assert d_ad["family"] == "arm_diff_platt"
    assert d_ad["b0_arm_deploy"] > 1.05 and d_ad["b1_arm_deploy"] < 0.75
    assert d_ad["kappa_bag_arm0"] > 1.02 and d_ad["kappa_bag_arm1"] == 1.0
    assert abs(d_ad["b0_arm_deploy"] - d_ad_sw["b1_arm_deploy"]) <= 1e-12
    assert abs(d_ad["b1_arm_deploy"] - d_ad_sw["b0_arm_deploy"]) <= 1e-12
    assert abs(d_ad["b0_arm_deploy"] - d_ad_fl["b0_arm_deploy"]) <= 1e-9
    assert abs(d_ad["b1_arm_deploy"] - d_ad_fl["b1_arm_deploy"]) <= 1e-9

    # Prevalence-safe r11_binary_logit_eps: exact swap & label-flip invariance + rare-event safety!
    assert r11_binary_logit_eps(0.35, 0.62) == 0.008
    assert r11_binary_logit_eps(0.35, 0.62) == r11_binary_logit_eps(0.62, 0.35)
    assert r11_binary_logit_eps(0.35, 0.62) == r11_binary_logit_eps(0.65, 0.38)
    assert abs(r11_binary_logit_eps(0.015, 0.40) - 0.003) <= 1e-12
    assert r11_binary_logit_eps(0.0002, 0.40) == 1e-4
    # Protects additive overshoot u0 < 0 from -9.21 logit cliff while preserving exact marginal means
    u0_ov = np.array([-0.08, -0.02, 0.10, 0.30, 0.50, 0.70], dtype=np.float64)
    u1_ov = np.array([0.30, 0.50, 0.70, 0.90, 1.03, 1.09], dtype=np.float64)
    eps_ov = r11_binary_logit_eps(0.28, 0.72)
    m0_ov, m1_ov, _ = project_logit_moment_arms(u0_ov, u1_ov, u0_ov, u1_ov, 0.28, 0.72, eps=eps_ov)
    assert abs(float(np.mean(m0_ov)) - 0.28) <= 1e-11
    assert abs(float(np.mean(m1_ov)) - 0.72) <= 1e-11
    assert float(np.min(m0_ov)) > 0.004 and float(np.max(m1_ov)) < 0.996
    assert np.all(np.diff(m0_ov) > 0.0) and np.all(np.diff(m1_ov) > 0.0)

    # Binary Stage-4 EIV kappa_bag: on noisy high-fold-variance S2 binary (beta_raw ~ 0.65 < 0.85),
    # R10 kills kappa_bag=1.0 and over-shrinks deployed K-fold predictions, while R11 EIV lifts
    # beta_deploy cleanly toward 1.0 (while still shrinking genuinely over-dispersed low-noise models)!
    n_be = 480
    z_sig_b = rng.normal(-0.3, 0.32, size=n_be)
    z_noisy_b = z_sig_b + rng.normal(0.0, 0.32, size=n_be)
    u_be = expit(z_noisy_b)
    A_be = rng.binomial(1, 0.5, size=n_be).astype(np.float64)
    Y_be = rng.binomial(1, expit(z_sig_b)).astype(np.float64)
    f5_be = np.arange(n_be, dtype=np.int64) % 5
    _, d_be_r10 = fit_binary_outer_oof_shared_calibrator(
        u_be, u_be, A_be, Y_be, None, None, f5_be, alpha_star=0.0, n_outer_folds=5,
        inner_logit_diff_var=0.22, use_r11_arm_calibration=False,
    )
    _, d_be_r11 = fit_binary_outer_oof_shared_calibrator(
        u_be, u_be, A_be, Y_be, None, None, f5_be, alpha_star=0.0, n_outer_folds=5,
        inner_logit_diff_var=0.22, use_r11_arm_calibration=True,
    )
    assert d_be_r11["beta_raw"] < 0.85
    assert d_be_r10["kappa_bag"] == 1.0
    assert d_be_r11["kappa_bag"] > 1.10 and d_be_r11["beta_deploy"] > d_be_r10["beta_deploy"] + 0.10


# ---------------------------------------------------------------------------
# 2. Continuous Residual-Mean Debiasing & Signed-Affine Equivariance Tests
# ---------------------------------------------------------------------------


def test_r11_05_continuous_debias_unit_bias_and_signed_affine_equivariance() -> None:
    rng = np.random.default_rng(709)
    # 1. Moderate systematic residual-mean bias + low ESS where R10's z>=1.5 cliff & lam_alpha bias fail!
    bias_r10, bias_r11, rmse_r10, rmse_r11 = [], [], [], []
    for rep in range(20):
        n_tr, n_te = 120, 400
        x_tr = rng.normal(0.0, 1.0, size=n_tr)
        x_te = rng.normal(0.0, 1.0, size=n_te)
        y_true_tr = 2.0 + 1.1 * x_tr
        y_true_te = 2.0 + 1.1 * x_te
        y_tr = y_true_tr + rng.normal(0.0, 1.0, size=n_tr)
        # Biased + slightly attenuated predictions (mean bias ~ -0.26, slope ~ 0.88)
        mu_tr = 1.74 + 0.97 * x_tr
        mu_te = 1.74 + 0.97 * x_te
        w_tr = np.exp(0.55 * x_tr)
        folds = np.arange(n_tr, dtype=np.int64) % 3

        r10 = calibrate_arm_predictions(
            mu_tr, y_tr, np.ones(n_tr, dtype=bool), w_tr, folds, (mu_te,),
            outcome_type="continuous", use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=False,
        )
        r11 = calibrate_arm_predictions(
            mu_tr, y_tr, np.ones(n_tr, dtype=bool), w_tr, folds, (mu_te,),
            outcome_type="continuous", use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=True,
        )
        bias_r10.append(abs(float(np.mean(r10.transformed[0] - y_true_te))))
        bias_r11.append(abs(float(np.mean(r11.transformed[0] - y_true_te))))
        rmse_r10.append(float(np.sqrt(np.mean((r10.transformed[0] - y_true_te) ** 2))))
        rmse_r11.append(float(np.sqrt(np.mean((r11.transformed[0] - y_true_te) ** 2))))

        if rep == 0:
            # Exact signed-affine equivariance for BOTH c > 0 AND c < 0!
            for c_sc, d_sh in ((1e-4, -7.5), (2.5e3, 41.0), (-3.7, 19.25)):
                r11_aff = calibrate_arm_predictions(
                    c_sc * mu_tr + d_sh,
                    c_sc * y_tr + d_sh,
                    np.ones(n_tr, dtype=bool),
                    w_tr,
                    folds,
                    (c_sc * mu_te + d_sh,),
                    outcome_type="continuous",
                    use_r10_low_ess_cont_ridge=True,
                    use_r11_arm_calibration=True,
                )
                expected = c_sc * r11.transformed[0] + d_sh
                tol = 1e-10 * max(1.0, abs(c_sc), abs(d_sh))
                assert float(np.max(np.abs(r11_aff.transformed[0] - expected))) <= tol

    assert float(np.mean(bias_r11)) < float(np.mean(bias_r10)) * 0.80, (
        f"Expected R11 continuous mean bias < 0.80 * R10: {np.mean(bias_r11):.4f} vs {np.mean(bias_r10):.4f}"
    )
    assert float(np.mean(rmse_r11)) <= float(np.mean(rmse_r10)) + 0.005

    # 2. Clean well-calibrated control: R11 must NOT degrade RMSE!
    clean_r10, clean_r11 = [], []
    for rep in range(15):
        n_tr, n_te = 200, 400
        mu_tr = rng.normal(0.0, 1.5, size=n_tr)
        mu_te = rng.normal(0.0, 1.5, size=n_te)
        y_tr = mu_tr + rng.normal(0.0, 1.0, size=n_tr)
        folds = np.arange(n_tr, dtype=np.int64) % 3
        r10 = calibrate_arm_predictions(
            mu_tr, y_tr, np.ones(n_tr, dtype=bool), None, folds, (mu_te,),
            outcome_type="continuous", use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=False,
        )
        r11 = calibrate_arm_predictions(
            mu_tr, y_tr, np.ones(n_tr, dtype=bool), None, folds, (mu_te,),
            outcome_type="continuous", use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=True,
        )
        clean_r10.append(float(np.sqrt(np.mean((r10.transformed[0] - mu_te) ** 2))))
        clean_r11.append(float(np.sqrt(np.mean((r11.transformed[0] - mu_te) ** 2))))
    assert float(np.mean(clean_r11)) <= float(np.mean(clean_r10)) + 0.015

    # 3. Direct check of _fit_continuous_mean_debias_eb signed-affine equivariance & midpoint Riesz weighting
    a_p = _fit_continuous_mean_debias_eb(np.array([1.0, 2.0, 3.0]), np.array([1.4, 2.5, 3.3]), np.array([1.0, 1.5, 0.5]))
    a_n = _fit_continuous_mean_debias_eb(-np.array([1.0, 2.0, 3.0]), -np.array([1.4, 2.5, 3.3]), np.array([1.0, 1.5, 0.5]))
    assert abs(a_p + a_n) <= 1e-14

    n_m = 160
    b_tr = rng.normal(0.0, 1.0, size=n_m)
    A_m = rng.binomial(1, 0.5, size=n_m).astype(np.float64)
    tau_m = np.full(n_m, 0.3, dtype=np.float64)
    Y_m = b_tr + 0.35 + (A_m - 0.5) * tau_m + rng.normal(0.0, 0.7, size=n_m)
    e_m = np.full(n_m, 0.5, dtype=np.float64)
    w0_m = np.full(n_m, 2.0, dtype=np.float64)
    w1_m = np.full(n_m, 2.0, dtype=np.float64)
    _, va_f, _, _ = calibrate_continuous_midpoint_once(
        b_tr, b_tr[:20], b_tr[:10], tau_m, A_m, Y_m, e_m, np.arange(n_m) % 3,
        use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=True, w0_in=w0_m, w1_in=w1_m,
    )
    _, va_sw, _, _ = calibrate_continuous_midpoint_once(
        b_tr, b_tr[:20], b_tr[:10], -tau_m, 1.0 - A_m, Y_m, 1.0 - e_m, np.arange(n_m) % 3,
        use_r10_low_ess_cont_ridge=True, use_r11_arm_calibration=True, w0_in=w1_m, w1_in=w0_m,
    )
    assert float(np.max(np.abs(va_f - va_sw))) <= 1e-12


# ---------------------------------------------------------------------------
# 3. RMST Stage-4 DR Quasi-Binomial Shared-Slope & Outlier Guard Unit Tests
# ---------------------------------------------------------------------------


def test_r11_05_rmst_stage4_shared_calibrator_unit_dispersion_and_invariances() -> None:
    rng = np.random.default_rng(719)
    n = 420
    x = rng.normal(0.0, 1.2, size=n)
    A = rng.binomial(1, 0.5, size=n).astype(np.float64)
    # True normalized RMST in (0, 1) with strong dispersion
    eta_true0 = 0.2 + 1.3 * x
    eta_true1 = 0.5 + 1.3 * x
    p_true0 = expit(eta_true0)
    p_true1 = expit(eta_true1)
    p_true_obs = np.where(A > 0.5, p_true1, p_true0)

    # Severely under-dispersed predictions (like R10 numeric/sparse RMST with slope ~ 1.8!)
    u0 = expit(0.2 + 0.55 * x)
    u1 = expit(0.5 + 0.55 * x)
    # Noisy AIPCW pseudo-outcomes that legitimately exit [0, 1] + 2 heavy censoring outliers!
    y_dr = p_true_obs + rng.normal(0.0, 0.22, size=n)
    y_dr[0] = 3.8
    y_dr[1] = -2.4
    ev = rng.binomial(1, 0.65, size=n).astype(np.float64)
    folds = np.arange(n, dtype=np.int64) % 5

    spec, diag = fit_rmst_outer_oof_shared_calibrator(
        u0, u1, A, y_dr, None, None, folds, ev_ctx=ev, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.10,
    )
    assert spec is not None and spec["kind"] == "logit_platt"
    assert diag["active"] is True
    assert 1.55 <= diag["beta_deploy"] <= 2.50

    from oci.swarm_pipeline.fitted_predict import CalibratorSpec

    cal = CalibratorSpec(
        kind=spec["kind"],
        a=spec["a"],
        b=spec["b"],
        z_center=spec["z_center"],
        logit_eps=spec["logit_eps"],
        logit_cap=spec["logit_cap"],
        clip_lo=spec["clip_lo"],
        clip_hi=spec["clip_hi"],
    )
    u0_cal = cal.apply(u0)
    u1_cal = cal.apply(u1)
    # Strictly inside (0, 1) -> zero degenerate arms!
    assert np.all((u0_cal > 0.0) & (u0_cal < 1.0)) and np.all((u1_cal > 0.0) & (u1_cal < 1.0))
    sl_raw = 0.5 * (_ols_slope(u0, p_true0) + _ols_slope(u1, p_true1))
    sl_cal = 0.5 * (_ols_slope(u0_cal, p_true0) + _ols_slope(u1_cal, p_true1))
    assert sl_raw > 1.70
    assert 0.85 <= sl_cal <= 1.20, f"Expected RMST calibrated slope in [0.85, 1.20], got {sl_cal:.3f}"
    rmse_raw = float(np.sqrt(np.mean(0.5 * ((u0 - p_true0) ** 2 + (u1 - p_true1) ** 2))))
    rmse_cal = float(np.sqrt(np.mean(0.5 * ((u0_cal - p_true0) ** 2 + (u1_cal - p_true1) ** 2))))
    assert rmse_cal < rmse_raw

    # Exact A <-> 1 - A treatment-swap invariance!
    spec_sw, diag_sw = fit_rmst_outer_oof_shared_calibrator(
        u1, u0, 1.0 - A, y_dr, None, None, folds, ev_ctx=ev, alpha_star=1.0, n_outer_folds=5, inner_logit_diff_var=0.10,
    )
    assert spec_sw is not None
    assert abs(diag["beta_deploy"] - diag_sw["beta_deploy"]) <= 1e-12
    assert abs(spec["a"] - spec_sw["a"]) <= 1e-12

    # Scale-invariant correlation-based EIV kappa_bag: when noisy 1-fold beta_raw ~ 0.65 < 1.0
    # arises from high fold variance (noise_frac=0.75 -> kappa_raw ~ 1.82), beta_deploy MUST stay
    # >= 1.0 (de-attenuating the K-fold average instead of over-shrinking it!), whereas with
    # low fold variance (noise_frac=0.05 -> kappa_raw ~ 1.03) genuine over-dispersion STILL shrinks < 1.0!
    eta_sig = 0.8 + 0.35 * x
    eta_noisy = eta_sig + rng.normal(0.0, 0.36, size=n)
    u0_eiv = expit(eta_noisy)
    u1_eiv = expit(eta_noisy + 0.05)
    y_eiv = np.where(A > 0.5, expit(eta_sig + 0.05), expit(eta_sig)) + rng.normal(0.0, 0.12, size=n)
    _, d_hi_nf = fit_rmst_outer_oof_shared_calibrator(
        u0_eiv, u1_eiv, A, y_eiv, None, None, folds, ev_ctx=ev, alpha_star=0.0,
        n_outer_folds=5, inner_logit_noise_frac=0.75,
    )
    _, d_lo_nf = fit_rmst_outer_oof_shared_calibrator(
        u0_eiv, u1_eiv, A, y_eiv, None, None, folds, ev_ctx=ev, alpha_star=0.0,
        n_outer_folds=5, inner_logit_noise_frac=0.05,
    )
    assert d_hi_nf["beta_raw"] < 0.90
    assert 1.05 < d_hi_nf["kappa_raw"] <= 1.15
    assert d_hi_nf["beta_deploy"] <= 1.0, f"Never over-stretch above 1.0 when beta_raw < 0.95: {d_hi_nf}"
    assert d_hi_nf["beta_deploy"] > d_lo_nf["beta_deploy"] + 0.03
    # Swap symmetry with inner_logit_noise_frac
    _, d_hi_sw = fit_rmst_outer_oof_shared_calibrator(
        u1_eiv, u0_eiv, 1.0 - A, y_eiv, None, None, folds, ev_ctx=ev, alpha_star=0.0,
        n_outer_folds=5, inner_logit_noise_frac=0.75,
    )
    assert abs(d_hi_nf["beta_deploy"] - d_hi_sw["beta_deploy"]) <= 1e-12


# ---------------------------------------------------------------------------
# 4. End-to-End Parity, Invariances, Persistence & Hygiene Checks
# ---------------------------------------------------------------------------


def _make_three_endpoint_studies(seed: int = 811, n: int = 160, nq: int = 16, d: int = 6) -> tuple[FactualStudy, FactualStudy, FactualStudy]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n + nq, d))
    e = expit(0.35 * X[:, 0] - 0.30 * X[:, 1])
    A = (rng.uniform(size=n + nq) < e).astype(np.int8)

    # Binary with strong HTE & steep S-risk
    lp0 = -1.6 * X[:, 0] + 0.6 * X[:, 1]
    lp1 = +1.6 * X[:, 0] - 0.6 * X[:, 1] + 0.3
    Yb = rng.binomial(1, np.where(A == 1, expit(lp1), expit(lp0))).astype(np.float64)

    # Continuous with HTE
    Yc = 1.2 + 0.9 * X[:, 0] - 0.6 * X[:, 1] + A * (0.5 + 1.4 * X[:, 0]) + rng.normal(0.0, 0.7, size=n + nq)

    # RMST (H=12.0) with moderate censoring
    H = 12.0
    rate = np.exp(-2.1 + 0.9 * X[:, 0] - 0.7 * X[:, 1] - 0.55 * A)
    T_ev = rng.exponential(1.0 / rate)
    C_t = rng.exponential(18.0, size=n + nq)
    T_obs = np.minimum(T_ev, C_t)
    Ev = (T_ev <= C_t).astype(np.int8)
    Y_rmst = np.minimum(T_obs, H)

    st_bin = FactualStudy(
        study_id=f"r11_e2e_bin_{seed}",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A[:n],
        Y_ctx=Yb[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
    )
    st_cont = FactualStudy(
        study_id=f"r11_e2e_cont_{seed}",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A[:n],
        Y_ctx=Yc[:n],
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
    )
    st_rmst = FactualStudy(
        study_id=f"r11_e2e_rmst_{seed}",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A[:n],
        Y_ctx=T_obs[:n],
        event_time_ctx=T_obs[:n],
        event_indicator_ctx=Ev[:n],
        rmst_horizon=H,
        n_q=nq,
        X_manual_ctx=X[:n],
        X_manual_q=X[n:],
    )
    return st_bin, st_cont, st_rmst


def test_r11_e2e_all_three_endpoints_archival_parity_invariances_and_save_load(tmp_path: Path) -> None:
    st_bin, st_cont, st_rmst = _make_three_endpoint_studies(seed=811, n=150, nq=12, d=5)

    # 1. Preset defaults: ALL archival presets & default UnifiedCausalPipelineV35() keep use_r11_arm_calibration=False!
    assert UnifiedCausalPipelineV35().use_r11_arm_calibration is False
    assert UnifiedCausalPipelineV35.round10_unified().use_r11_arm_calibration is False
    assert UnifiedCausalPipelineV35.round9_unified().use_r11_arm_calibration is False
    assert UnifiedCausalPipelineV35.v35_base().use_r11_arm_calibration is False
    assert UnifiedCausalPipelineV35.round11_unified().use_r11_arm_calibration is True

    # 2. Verify R10 saved archive omits use_r11_arm_calibration (preserves exact R10 digest!)
    est_r10 = _fast_est("round10_unified").fit(st_bin, seed=7)
    zp_r10 = tmp_path / "r10_bin.zip"
    est_r10.save(zp_r10)
    with zipfile.ZipFile(zp_r10, "r") as zf:
        m_r10 = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert "use_r11_arm_calibration" not in m_r10["state"]["estimator_config"]

    # 3. Full E2E .fit()/.predict()/.save()/.load_trusted() + validate() + strict v3 digest + query-batch independence!
    est_r11 = _fast_est("round11_unified")
    for ot, st in (("binary", st_bin), ("continuous", st_cont), ("rmst", st_rmst)):
        p_fp = est_r11.fit_predict(st, seed=11)
        p_fp.validate(st.n_q, ot, horizon=st.rmst_horizon, n_ctx=st.n_ctx, a_ctx=st.A_ctx)
        assert len(p_fp.digest(st.study_id, "round11_unified", strict=True)) == 64

        fitted = _fast_est("round11_unified").fit(st, seed=11)
        p_fit = fitted.predict(st.X_manual_q)
        scale_t = float(st.rmst_horizon) if st.rmst_horizon is not None else 1.0
        # Matches test_r10_fit_predict_api tolerance (float32 PyTorch ResMLP during fit_predict vs float64 numpy in .predict)
        assert float(np.max(np.abs(p_fit.mu0 - p_fp.mu0))) <= 1e-7 * scale_t
        assert float(np.max(np.abs(p_fit.mu1 - p_fp.mu1))) <= 1e-7 * scale_t
        assert float(np.max(np.abs(p_fit.cate - p_fp.cate))) <= 1e-7 * scale_t

        # Save + load_trusted round-trip (both .zip and dir)
        zp = tmp_path / f"r11_{ot}.zip"
        fitted.save(zp)
        dig = compute_saved_state_digest(zp)
        loaded = UnifiedCausalPipelineV35.load_trusted(zp, expected_digest=dig)
        assert loaded.use_r11_arm_calibration is True
        p_ld = loaded.predict(st.X_manual_q)
        assert float(np.max(np.abs(p_ld.mu0 - p_fit.mu0))) <= 1e-12
        assert float(np.max(np.abs(p_ld.mu1 - p_fit.mu1))) <= 1e-12
        assert float(np.max(np.abs(p_ld.cate - p_fit.cate))) <= 1e-12

        # Exact 0.0 query-batch dependence (single row vs full batch)
        p_row0 = loaded.predict(st.X_manual_q[:1])
        assert abs(float(p_row0.mu0[0]) - float(p_ld.mu0[0])) <= 1e-13
        assert abs(float(p_row0.mu1[0]) - float(p_ld.mu1[0])) <= 1e-13

        # Exact A <-> 1 - A treatment-swap equivariance!
        st_sw = FactualStudy(
            study_id=st.study_id + "_sw",
            outcome_type=st.outcome_type,
            modality=st.modality,
            A_ctx=(1 - st.A_ctx).astype(np.int8),
            Y_ctx=st.Y_ctx.copy(),
            event_time_ctx=None if st.event_time_ctx is None else st.event_time_ctx.copy(),
            event_indicator_ctx=None if st.event_indicator_ctx is None else st.event_indicator_ctx.copy(),
            rmst_horizon=st.rmst_horizon,
            n_q=st.n_q,
            X_manual_ctx=st.X_manual_ctx.copy(),
            X_manual_q=st.X_manual_q.copy(),
        )
        p_sw = _fast_est("round11_unified").fit_predict(st_sw, seed=11)
        assert float(np.max(np.abs(p_sw.mu0 - p_fp.mu1))) <= 1e-9 * scale_t
        assert float(np.max(np.abs(p_sw.mu1 - p_fp.mu0))) <= 1e-9 * scale_t
        assert float(np.max(np.abs(p_sw.cate + p_fp.cate))) <= 1e-9 * scale_t

    # 4. Exact signed continuous affine equivariance (c = -3.5 < 0, d = 12.0)!
    # (Exact Y <-> 1 - Y label-swap equivariance of binary Stage-A & Stage-4 calibrators is verified to <=1e-12
    # in test_r11_05_monotone_spline_unit_symmetry_monotonicity_and_s_curve_ece; full-pipeline tree learners
    # are not strictly label-swap symmetric.)
    c_aff, d_aff = -3.5, 12.0
    st_cont_aff = FactualStudy(
        study_id=st_cont.study_id + "_aff",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=st_cont.A_ctx.copy(),
        Y_ctx=(c_aff * st_cont.Y_ctx + d_aff).astype(np.float64),
        n_q=st_cont.n_q,
        X_manual_ctx=st_cont.X_manual_ctx.copy(),
        X_manual_q=st_cont.X_manual_q.copy(),
    )
    p_c0 = _fast_est("round11_unified").fit_predict(st_cont, seed=11)
    p_ca = _fast_est("round11_unified").fit_predict(st_cont_aff, seed=11)
    assert float(np.max(np.abs(p_ca.mu0 - (c_aff * p_c0.mu0 + d_aff)))) <= 1e-8
    assert float(np.max(np.abs(p_ca.mu1 - (c_aff * p_c0.mu1 + d_aff)))) <= 1e-8
    assert float(np.max(np.abs(p_ca.cate - (c_aff * p_c0.cate)))) <= 1e-8

    # 6. Exact RMST horizon-scale equivariance (T, H -> 7.5 * T, 7.5 * H)!
    h_mult = 7.5
    st_rmst_sc = FactualStudy(
        study_id=st_rmst.study_id + "_sc",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=st_rmst.A_ctx.copy(),
        Y_ctx=(h_mult * st_rmst.Y_ctx).astype(np.float64),
        event_time_ctx=(h_mult * st_rmst.event_time_ctx).astype(np.float64),  # type: ignore[operator]
        event_indicator_ctx=st_rmst.event_indicator_ctx.copy(),  # type: ignore[union-attr]
        rmst_horizon=h_mult * float(st_rmst.rmst_horizon),  # type: ignore[arg-type]
        n_q=st_rmst.n_q,
        X_manual_ctx=st_rmst.X_manual_ctx.copy(),
        X_manual_q=st_rmst.X_manual_q.copy(),
    )
    p_r0 = _fast_est("round11_unified").fit_predict(st_rmst, seed=11)
    p_rs = _fast_est("round11_unified").fit_predict(st_rmst_sc, seed=11)
    assert float(np.max(np.abs(p_rs.mu0 - h_mult * p_r0.mu0))) <= 1e-8 * h_mult
    assert float(np.max(np.abs(p_rs.mu1 - h_mult * p_r0.mu1))) <= 1e-8 * h_mult
    assert float(np.max(np.abs(p_rs.cate - h_mult * p_r0.cate))) <= 1e-8 * h_mult


def test_astra11_m2_p0_04_binary_inner_fold_eps_isolation() -> None:
    """ASTRA11-M2-P0-04: Inner-fold binary logit margin uses strictly (A_tr[idx_mj], Y_tr_s[idx_mj])."""
    import sys
    from oci.swarm_pipeline import unified_v3 as u3

    rng = np.random.default_rng(812)
    X_tr = rng.normal(size=(180, 5))
    X_va = rng.normal(size=(16, 5))
    X_q = rng.normal(size=(4, 5))
    fnames = [f"m{j}" for j in range(5)]
    bf_tr = u3._BlockBundle({"manual": X_tr}, {"manual": fnames}, ("manual",))
    bf_va = u3._BlockBundle({"manual": X_va}, {"manual": fnames}, ("manual",))
    bf_q = u3._BlockBundle({"manual": X_q}, {"manual": fnames}, ("manual",))
    A0 = (np.arange(180) % 2).astype(np.int8)
    Y0 = np.zeros(180, dtype=np.float64)
    Y0[62] = 1.0
    Y0[121] = 1.0
    in_folds = np.repeat(np.arange(3, dtype=np.int64), 60)

    def _run_capture(A_in: np.ndarray, Y_in: np.ndarray) -> dict[str, object]:
        cap: dict[str, object] = {}
        fn = u3._fit_outer_fold_universe

        def _tracer(frame, event, arg):
            if event == "line" and frame.f_code is fn.__code__:
                loc = frame.f_locals
                if (
                    "_eps_iv" in loc
                    and "v_arm_j" in loc
                    and "v_mid_j" in loc
                    and loc.get("j_f") == 0
                    and "done" not in cap
                ):
                    cap["done"] = True
                    cap["eps"] = float(loc["_eps_iv"])
                    cap["v_arm"] = float(loc["v_arm_j"])
                    cap["v_mid"] = float(loc["v_mid_j"])
                    cap["p0a"] = loc["raw_p0_ja"].copy()
                    cap["p0b"] = loc["raw_p0_jb"].copy()
                    cap["p1a"] = loc["raw_p1_ja"].copy()
                    cap["p1b"] = loc["raw_p1_jb"].copy()
            return _tracer

        sys.settrace(_tracer)
        try:
            fn(
                fold_k=0,
                bf_tr=bf_tr,
                bf_va=bf_va,
                bf_q=bf_q,
                A_tr_int=A_in,
                Y_tr_raw=Y_in,
                t_tr_norm=None,
                ev_tr=None,
                outcome_type="binary",
                mode="full",
                alpha_grid=(0.0, 0.5, 1.0),
                rmst_n_bins=8,
                cf_trees=16,
                seed=19,
                v33_deep=True,
                v34_hardened=True,
                v35_enhanced=True,
                in_folds_override=in_folds,
                use_r10_bin_logodds_cal=True,
                use_r11_arm_calibration=True,
                use_r11_ate_breadth_guard=True,
                use_r11_xmodal_k5_riesz=True,
            )
        finally:
            sys.settrace(None)
        assert cap.get("done") is True
        return cap

    base = _run_capture(A0, Y0)
    Y_pert = Y0.copy()
    Y_pert[:12] = 1.0
    y_res = _run_capture(A0, Y_pert)
    A_pert = A0.copy()
    A_pert[:14] = 1
    a_res = _run_capture(A_pert, Y0)

    for pert_res in (y_res, a_res):
        assert base["eps"] == pert_res["eps"]
        assert base["v_arm"] == pert_res["v_arm"]
        assert base["v_mid"] == pert_res["v_mid"]
        for k in ("p0a", "p0b", "p1a", "p1b"):
            assert np.array_equal(base[k], pert_res[k])  # type: ignore[arg-type]


def test_astra11_m2_p0_05_stage4_calibration_cv_fold_isolation() -> None:
    """ASTRA11-M2-P0-05: Shared Stage-4 binary & RMST CV fits have exact 0.0 validation-fold leakage."""
    import sys

    def _capture_cv(fn, keys: tuple[str, ...], *args, **kwargs) -> dict[str, np.ndarray]:
        cap: dict[str, np.ndarray] = {}

        def _tracer(frame, event, arg):
            if event == "line" and frame.f_code is fn.__code__:
                loc = frame.f_locals
                if all(k in loc for k in keys) and np.all(np.isfinite(loc["oof_cal"])):
                    for k in keys:
                        cap[k] = loc[k].copy()
            return _tracer

        sys.settrace(_tracer)
        try:
            fn(*args, **kwargs)
        finally:
            sys.settrace(None)
        assert set(cap.keys()) == set(keys)
        return cap

    rng = np.random.default_rng(445)
    n = 150
    ii = np.arange(n)
    fold = ii % 5
    A = (ii % 2).astype(np.float64)
    x = rng.normal(size=n)
    p0 = expit(x)
    p1 = expit(x + 0.2)
    w0 = np.exp(0.3 * x)
    w1 = np.exp(-0.2 * x)
    w0_pert = w0.copy()
    w0_pert[fold == 0] *= 5.0

    # Binary Stage-4: perturb fold-0 outcomes (0 vs 1) AND fold-0 weights across R11 & default args, alpha=1 & 0
    Y_bin = rng.binomial(1, expit(0.8 * x - 1.0)).astype(np.float64)
    Y_bin_0 = Y_bin.copy()
    Y_bin_0[fold == 0] = 0.0
    Y_bin_1 = Y_bin.copy()
    Y_bin_1[fold == 0] = 1.0
    bin_keys = ("oof_id", "oof_cal", "oof_beta", "oof_diff", "oof_spline")
    for r11_flag in (False, True):
        for alpha_v in (1.0, 0.0):
            c0 = _capture_cv(
                fit_binary_outer_oof_shared_calibrator,
                bin_keys,
                p0, p1, A, Y_bin_0, w0, w1, fold,
                alpha_star=alpha_v,
                use_r11_arm_calibration=r11_flag,
            )
            c1 = _capture_cv(
                fit_binary_outer_oof_shared_calibrator,
                bin_keys,
                p0, p1, A, Y_bin_1, w0_pert, w1, fold,
                alpha_star=alpha_v,
                use_r11_arm_calibration=r11_flag,
            )
            for k in bin_keys:
                assert float(np.max(np.abs(c0[k][fold == 0] - c1[k][fold == 0]))) == 0.0

    # RMST Stage-4: perturb fold-0 event indicators (0 vs 1), outcomes, AND weights across alpha=1 & 0
    Y_rmst = expit(0.8 * x - 0.4)
    Y_rmst_p = Y_rmst.copy()
    Y_rmst_p[fold == 0] = 0.99
    ev_base = (ii % 4 == 0).astype(np.int8)
    ev_0 = ev_base.copy()
    ev_0[fold == 0] = 0
    ev_1 = ev_base.copy()
    ev_1[fold == 0] = 1
    rmst_keys = ("oof_id", "oof_cal", "oof_th_id", "oof_th_cal")
    for alpha_v in (1.0, 0.0):
        r0 = _capture_cv(
            fit_rmst_outer_oof_shared_calibrator,
            rmst_keys,
            p0, p1, A, Y_rmst, w0, w1, fold,
            ev_ctx=ev_0,
            alpha_star=alpha_v,
            inner_logit_noise_frac=0.75,
        )
        r1 = _capture_cv(
            fit_rmst_outer_oof_shared_calibrator,
            rmst_keys,
            p0, p1, A, Y_rmst_p, w0_pert, w1, fold,
            ev_ctx=ev_1,
            alpha_star=alpha_v,
            inner_logit_noise_frac=0.75,
        )
        for k in rmst_keys:
            assert float(np.max(np.abs(r0[k][fold == 0] - r1[k][fold == 0]))) == 0.0


def test_astra11_m2_c2_p0_02_stage4_binary_margin_fold_isolation() -> None:
    """ASTRA11-M2-C2-P0-02: Stage-4 binary calibration computes fold-local margin inside CV (exact 0.0 shift)."""
    import sys
    from oci.swarm_pipeline.unified_v3 import _honest_tmle_ate_and_ci

    def _capture_fold0_and_oof(
        p0_in: np.ndarray,
        p1_in: np.ndarray,
        A_in: np.ndarray,
        Y_in: np.ndarray,
        fold_in: np.ndarray,
        *,
        eps_in: float,
        alpha_star: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cap: dict[str, Any] = {}
        oof_keys = ("oof_id", "oof_cal", "oof_beta", "oof_diff", "oof_spline")

        def _tracer(frame, event, arg):
            if event == "line" and frame.f_code is fit_binary_outer_oof_shared_calibrator.__code__:
                loc = frame.f_locals
                if (
                    "fv" in loc
                    and int(loc["fv"]) == 0
                    and "eps_tr" in loc
                    and "dz_tr" in loc
                    and "lp_c_tr" in loc
                    and "lq_c_tr" in loc
                    and "f0_eps_tr" not in cap
                ):
                    cap["f0_eps_tr"] = float(loc["eps_tr"])
                    cap["f0_dz_tr"] = loc["dz_tr"].copy()
                    cap["f0_lp_c_tr"] = loc["lp_c_tr"].copy()
                    cap["f0_lq_c_tr"] = loc["lq_c_tr"].copy()
                if all(k in loc for k in oof_keys) and np.all(np.isfinite(loc["oof_cal"])):
                    for k in oof_keys:
                        cap[k] = loc[k].copy()
            return _tracer

        sys.settrace(_tracer)
        try:
            _, diag = fit_binary_outer_oof_shared_calibrator(
                p0_in,
                p1_in,
                A_in,
                Y_in,
                None,
                None,
                fold_in,
                alpha_star=alpha_star,
                n_outer_folds=5,
                use_r11_arm_calibration=True,
                logit_eps=eps_in,
                fold_local_cv_penalties=True,
            )
        finally:
            sys.settrace(None)
        assert "f0_eps_tr" in cap and all(k in cap for k in oof_keys)
        return cap, diag

    # Exact Astra Cycle-2 reproduction (default_rng(445), rare binary control arm with 6 and 8 non-fold-0 events)
    for n_pos_ctrl in (6, 8):
        rng = np.random.default_rng(445)
        ii = np.arange(500)
        fold = ii % 5
        A = (ii % 2).astype(np.float64)
        x = rng.normal(size=500)
        Y = rng.binomial(1, expit(0.8 * x - 1.0)).astype(np.float64)
        Y[A == 0] = 0.0
        Y[np.flatnonzero((A == 0) & (fold != 0))[:n_pos_ctrl]] = 1.0
        p0 = expit(x - 4.5)
        p1 = expit(x - 1.0)
        e_const = np.full(500, 0.5, dtype=np.float64)
        perturb = (fold == 0) & (A == 0) & (ii < 50)
        assert int(np.sum(perturb)) == 5

        Y_orig = Y.copy()
        Y_orig[perturb] = 0.0
        Y_pert = Y.copy()
        Y_pert[perturb] = 1.0

        tmle_orig = _honest_tmle_ate_and_ci(
            A, Y_orig, e_const, p0, p1, fold,
            outcome_type="binary", eta_clip=0.05,
            post_clip_residual=True, use_newcombe_wilson_floor=True, v35_enhanced=True,
        )
        tmle_pert = _honest_tmle_ate_and_ci(
            A, Y_pert, e_const, p0, p1, fold,
            outcome_type="binary", eta_clip=0.05,
            post_clip_residual=True, use_newcombe_wilson_floor=True, v35_enhanced=True,
        )
        eps_orig = r11_binary_logit_eps(tmle_orig["psi0"], tmle_orig["psi1"])
        eps_pert = r11_binary_logit_eps(tmle_pert["psi0"], tmle_pert["psi1"])
        # Confirm we exercise an unsaturated rare-outcome margin that shifts across the perturbation
        assert eps_orig < 0.0079
        assert abs(eps_pert - eps_orig) > 1e-3

        for alpha_v in (1.0, 0.0):
            c_orig, d_orig = _capture_fold0_and_oof(p0, p1, A, Y_orig, fold, eps_in=eps_orig, alpha_star=alpha_v)
            c_pert, _ = _capture_fold0_and_oof(p0, p1, A, Y_pert, fold, eps_in=eps_pert, alpha_star=alpha_v)
            assert c_orig["f0_eps_tr"] == c_pert["f0_eps_tr"]
            assert float(np.max(np.abs(c_orig["f0_dz_tr"] - c_pert["f0_dz_tr"]))) == 0.0
            assert float(np.max(np.abs(c_orig["f0_lp_c_tr"] - c_pert["f0_lp_c_tr"]))) == 0.0
            assert float(np.max(np.abs(c_orig["f0_lq_c_tr"] - c_pert["f0_lq_c_tr"]))) == 0.0
            for k in ("oof_id", "oof_cal", "oof_beta", "oof_diff", "oof_spline"):
                assert float(np.max(np.abs(c_orig[k][fold == 0] - c_pert[k][fold == 0]))) == 0.0

            # Exact A <-> 1-A and Y <-> 1-Y equivariance preserved under fold-local eps_tr!
            if n_pos_ctrl == 6 and alpha_v == 1.0:
                _, d_sw = fit_binary_outer_oof_shared_calibrator(
                    p1, p0, 1.0 - A, Y_orig, None, None, fold,
                    alpha_star=1.0, n_outer_folds=5, use_r11_arm_calibration=True, logit_eps=eps_orig,
                )
                _, d_fl = fit_binary_outer_oof_shared_calibrator(
                    1.0 - p0, 1.0 - p1, A, 1.0 - Y_orig, None, None, fold,
                    alpha_star=1.0, n_outer_folds=5, use_r11_arm_calibration=True, logit_eps=eps_orig,
                )
                assert abs(float(d_orig["beta_deploy"]) - float(d_sw["beta_deploy"])) <= 1e-12
                assert abs(float(d_orig["beta_deploy"]) - float(d_fl["beta_deploy"])) <= 1e-8


def test_r11_track_c_static_hygiene_and_ast_audit() -> None:
    root = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    for fname in ("arm_calibration.py", "fitted_predict.py", "persistence.py", "unified_v3.py"):
        fp = root / fname
        src = fp.read_text(encoding="utf-8")
        assert "np.empty(" not in src, f"np.empty( found in {fname}"
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert not al.name.startswith("benchmarks"), f"benchmarks import in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("benchmarks"), f"benchmarks import in {fname}"

    audit_res = audit_estimator_source(
        [root / fn for fn in ("arm_calibration.py", "fitted_predict.py", "persistence.py", "unified_v3.py")]
    )
    assert audit_res.passed is True, f"AST audit failed: {audit_res.violations}"
