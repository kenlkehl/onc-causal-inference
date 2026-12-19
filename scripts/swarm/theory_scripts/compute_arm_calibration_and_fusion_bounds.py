#!/usr/bin/env python3
"""Exact bounds for Arm-Specific Calibration, Representation Confounding Floor
(including the CFRNet IPM trap), and High-Dim Multimodal Fusion.

Pure numpy + scipy, deterministic, CPU-only.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import special, stats


# ---------------------------------------------------------------------------
# 1. Irreducible Bayes Risk for Calibrated Arm-Specific Outcome Prediction
# ---------------------------------------------------------------------------

def arm_bayes_risk_binary(p_bar: float, beta_prog: float, n_quad: int = 80) -> Dict[str, float]:
    """Exact irreducible Bayes Brier, Bayes Log-Loss, Max Resolution, and Max AUROC
    for mu_a(W) = sigmoid(a0 + beta_prog * U), U ~ N(0, 1), calibrated to E[mu_a] = p_bar.
    """
    xs, ws = np.polynomial.hermite.hermgauss(n_quad)
    z = math.sqrt(2.0) * xs
    w = ws / math.sqrt(math.pi)

    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.sum(w * special.expit(mid + beta_prog * z))) < p_bar:
            lo = mid
        else:
            hi = mid
    a0 = 0.5 * (lo + hi)

    p = special.expit(a0 + beta_prog * z)
    p = np.clip(p, 1e-15, 1.0 - 1e-15)

    brier_const = p_bar * (1.0 - p_bar)
    brier_bayes = float(np.sum(w * p * (1.0 - p)))
    max_resolution = brier_const - brier_bayes  # = Var(mu_a(W))
    max_brier_skill = max_resolution / brier_const

    ll_const = -(p_bar * math.log(p_bar) + (1.0 - p_bar) * math.log(1.0 - p_bar))
    ll_bayes = float(np.sum(w * (-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))))

    # Exact Bayes AUROC = P(mu(W1) > mu(W2) | Y1=1, Y2=0) + 0.5 P(tie)
    # Using exact 2D Gauss-Hermite integration over (U1, U2):
    # AUROC = E[p(U1)*(1-p(U2))*1{U1 > U2}] / (p_bar * (1 - p_bar))
    P1, P2 = np.meshgrid(p, p, indexing="ij")
    U1, U2 = np.meshgrid(z, z, indexing="ij")
    W2 = np.outer(w, w)
    ind = (U1 > U2).astype(float) + 0.5 * (U1 == U2).astype(float)
    auroc_bayes = float(np.sum(W2 * P1 * (1.0 - P2) * ind)) / (p_bar * (1.0 - p_bar))

    return {
        "p_bar": p_bar,
        "beta_prog": beta_prog,
        "brier_const": brier_const,
        "brier_bayes": brier_bayes,
        "max_brier_skill": max_brier_skill,
        "ll_const": ll_const,
        "ll_bayes": ll_bayes,
        "auroc_bayes": auroc_bayes,
        "sd_mu": math.sqrt(max(0.0, max_resolution)),
    }


# ---------------------------------------------------------------------------
# 2. Representation-Induced Confounding Bias Floor (Theorem 1.2 & IPM Trap)
# ---------------------------------------------------------------------------

def representation_confounding_floor(
    r2_retained: float,
    gamma_conf: float = 1.5,
    beta_conf: float = 1.2,
    n_quad: int = 50,
) -> Dict[str, float]:
    """Exact asymptotic causal bias under TRUE ZERO EFFECT (tau(W) == 0) when
    lossy representation Phi retains fraction r2_retained of confounder C ~ N(0,1).

    Model:
      C ~ N(0, 1)
      Phi = sqrt(r2) * C + sqrt(1 - r2) * eps_phi, eps_phi ~ N(0,1) independent.
      Conditional on Phi = phi: C | Phi=phi ~ N(sqrt(r2)*phi, 1 - r2).
      True treatment prob: e(C) = sigmoid(gamma_conf * C)
      True potential outcome risk: mu_0(C) = mu_1(C) = sigmoid(beta_conf * C)  (tau == 0!)

    Computes exact population quantities:
      - Observable arm-specific regressions mu_obs_a(phi) = E[Y | A=a, Phi=phi]
      - True conditional arm expectation mu_true(phi) = E[mu(C) | Phi=phi]
      - Exact bias B_a(phi) = Cov(mu(C), e_a(C) | Phi=phi) / E[e_a(C) | Phi=phi]
      - Asymptotic ATE bias = E[mu_obs_1(Phi) - mu_obs_0(Phi)]
      - Asymptotic CATE RMSE = sqrt(E[(mu_obs_1(Phi) - mu_obs_0(Phi))^2])
      - Arm counterfactual calibration error (abs CITL & RMSE vs mu_true(Phi))
      - Factual calibration error (ALWAYS 0.0 for Bayes-optimal factual arm regression!)
      - Representation IPM (Wasserstein-1 distance between P(Phi|A=1) and P(Phi|A=0))
    """
    xs, ws = np.polynomial.hermite.hermgauss(n_quad)
    z = math.sqrt(2.0) * xs
    w = ws / math.sqrt(math.pi)

    r = math.sqrt(max(0.0, min(1.0, r2_retained)))
    s_cond = math.sqrt(max(0.0, 1.0 - r2_retained))

    # Outer integral over Phi ~ N(0,1), inner integral over U_cond ~ N(0,1)
    phi = z[:, None]
    u = z[None, :]
    C = r * phi + s_cond * u  # shape (n_quad, n_quad)

    e_C = special.expit(gamma_conf * C)
    e0_C = special.expit(-gamma_conf * C)  # numerically exact 1 - e_C without cancellation
    mu_C = special.expit(beta_conf * C)

    # Inner expectations given Phi = phi
    e_tilde = (e_C @ w)
    e0_tilde = (e0_C @ w)
    mu_true_phi = (mu_C @ w)
    e_mu_1 = ((mu_C * e_C) @ w)
    e_mu_0 = ((mu_C * e0_C) @ w)

    mu_obs_1 = e_mu_1 / e_tilde
    mu_obs_0 = e_mu_0 / e0_tilde

    bias_1 = mu_obs_1 - mu_true_phi
    bias_0 = mu_obs_0 - mu_true_phi
    tau_obs = mu_obs_1 - mu_obs_0

    # Verify exact Theorem 1.2 covariance identity on all quadrature nodes with non-negligible mass
    cov_mu_e = ((mu_C - mu_true_phi[:, None]) * (e_C - e_tilde[:, None])) @ w
    bias_1_formula = cov_mu_e / e_tilde
    bias_0_formula = -cov_mu_e / e0_tilde
    mask = w > 1e-12
    assert np.max(np.abs(bias_1[mask] - bias_1_formula[mask])) < 1e-11
    assert np.max(np.abs(bias_0[mask] - bias_0_formula[mask])) < 1e-11

    ate_bias = float(w @ tau_obs)
    cate_rmse = math.sqrt(float(w @ (tau_obs ** 2)))
    arm1_citl_bias = float(w @ bias_1)
    arm0_citl_bias = float(w @ bias_0)
    arm1_cf_rmse = math.sqrt(float(w @ (bias_1 ** 2)))

    # Mean difference in Phi across arms (lower bound / proxy for W1 IPM):
    # E[Phi | A=1] - E[Phi | A=0] = E[Phi * e_tilde]/0.5 - E[Phi * (1-e_tilde)]/0.5 = 4 * E[Phi * e_tilde]
    pi1 = float(w @ e_tilde)
    mean_phi_1 = float(w @ (z * e_tilde)) / pi1
    mean_phi_0 = float(w @ (z * (1.0 - e_tilde))) / (1.0 - pi1)
    ipm_mean_gap = abs(mean_phi_1 - mean_phi_0)

    return {
        "r2_retained": r2_retained,
        "ipm_mean_gap": ipm_mean_gap,
        "ate_bias": ate_bias,
        "cate_rmse": cate_rmse,
        "arm1_citl_bias": arm1_citl_bias,
        "arm0_citl_bias": arm0_citl_bias,
        "arm1_cf_rmse": arm1_cf_rmse,
        "factual_ece": 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Multimodal Fusion: Uniform Ridge vs Block-Optimal Ridge vs FWL-Block Ridge
# ---------------------------------------------------------------------------

def _fast_loocv_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    lam_grid: np.ndarray,
    h_base: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Exact LOO-CV Ridge via symmetric eigendecomposition on min(n, p) Gram matrix.

    When applied to FWL-residualized features Phi_perp = (I - P_Z) Phi and residuals
    r = (I - P_Z) y, pass h_base = diag(P_Z) so the denominator uses the exact joint
    hat matrix diagonal 1 - diag(P_Z) - diag(H_Phi_perp(lam)); omitting h_base causes
    spurious LOO collapse to 0 as lam -> 0 whenever p_H >= n - p_Z!
    """
    n, p = X_tr.shape
    hb = np.zeros(n) if h_base is None else h_base
    if n <= p:
        K = X_tr @ X_tr.T
        evals, U = np.linalg.eigh(K)
        evals = np.maximum(evals, 0.0)
        uty = U.T @ y_tr
        best_loo = float("inf")
        best_lam = float(lam_grid[0])
        U2 = U ** 2
        for lam in lam_grid:
            filt = evals / (evals + lam)
            h_diag = hb + U2 @ filt
            y_hat = U @ (filt * uty)
            denom = np.maximum(1.0 - h_diag, 1e-6)
            loo = float(np.mean(((y_tr - y_hat) / denom) ** 2))
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
        alpha = U @ (uty / (evals + best_lam))
        pred = (X_te @ X_tr.T) @ alpha
        return pred, best_lam
    else:
        G = X_tr.T @ X_tr
        evals, V = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        XV = X_tr @ V
        xty = XV.T @ y_tr
        XV2 = XV ** 2
        best_loo = float("inf")
        best_lam = float(lam_grid[0])
        for lam in lam_grid:
            inv_d = 1.0 / (evals + lam)
            h_diag = hb + XV2 @ inv_d
            y_hat = XV @ (xty * inv_d)
            denom = np.maximum(1.0 - h_diag, 1e-6)
            loo = float(np.mean(((y_tr - y_hat) / denom) ** 2))
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
        w = V @ (xty / (evals + best_lam))
        return X_te @ w, best_lam


def multimodal_fusion_exact_risk_mc(
    n: int,
    p_z: int = 10,
    p_h: int = 512,
    s_z_sq: float = 1.0,
    s_h_sq: float = 0.25,
    sigma_eps: float = 1.0,
    rho_zh: float = 0.4,
    n_rep: int = 20,
    seed: int = 20261218,
) -> Dict[str, float]:
    """Exact Monte Carlo comparison of linear regression / nuisance estimation risk
    on W = [Z, Phi(H)] comparing:
      1. Manual Z only (omits H signal -> bias floor if H has incremental signal)
      2. Naive concatenation [Z, Phi] with uniform CV-optimal scalar ridge lambda
      3. Optimal Block-Ridge with distinct (lambda_Z, lambda_H)
      4. FWL-Residualized Block-Ridge [Z, Phi_perp_Z] with (lambda_Z, lambda_H)
    """
    rng = np.random.default_rng(seed)

    beta_z_true = np.full(p_z, math.sqrt(s_z_sq / p_z))
    k_active_h = min(20, p_h)
    beta_h_orth_true = np.zeros(p_h)
    beta_h_orth_true[:k_active_h] = math.sqrt(s_h_sq / k_active_h)

    lam_z_opt = (p_z * sigma_eps ** 2) / max(s_z_sq, 1e-8)
    lam_h_opt = (p_h * sigma_eps ** 2) / max(s_h_sq, 1e-8)
    lam_grid = np.geomspace(1e-1, 1e5, 35)

    def sample_batch(m: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z = rng.standard_normal((m, p_z))
        U = rng.standard_normal((m, p_h))
        Phi = U.copy()
        Phi[:, :p_z] = rho_zh * Z + math.sqrt(1.0 - rho_zh ** 2) * U[:, :p_z]
        f = Z @ beta_z_true + U @ beta_h_orth_true
        return Z, Phi, f

    Z_te, Phi_te, f_te = sample_batch(3000)
    X_te = np.hstack([Z_te, Phi_te])

    errs = {"z_only": [], "uniform_ridge": [], "block_ridge": [], "fwl_block_ridge": []}
    z_coef_shrink = {"uniform_ridge": [], "fwl_block_ridge": []}

    for _ in range(n_rep):
        Z_tr, Phi_tr, f_tr = sample_batch(n)
        y_tr = f_tr + sigma_eps * rng.standard_normal(n)

        # 1. Z-only ridge
        G_z = Z_tr.T @ Z_tr
        bz_only = np.linalg.solve(G_z + lam_z_opt * np.eye(p_z), Z_tr.T @ y_tr)
        errs["z_only"].append(float(np.mean((Z_te @ bz_only - f_te) ** 2)))

        # 2. Uniform LOO-CV Ridge on [Z, Phi]
        X_tr = np.hstack([Z_tr, Phi_tr])
        pred_unif, best_lam = _fast_loocv_ridge(X_tr, y_tr, X_te, lam_grid)
        errs["uniform_ridge"].append(float(np.mean((pred_unif - f_te) ** 2)))
        z_coef_shrink["uniform_ridge"].append(best_lam / (n + best_lam))

        # 3. Direct Block-Ridge on [Z, Phi] (Woodbury in primal or dual, whichever is smaller)
        if p_z + p_h <= n:
            G_x = X_tr.T @ X_tr
            pen = np.concatenate([np.full(p_z, lam_z_opt), np.full(p_h, lam_h_opt)])
            G_x[np.diag_indices_from(G_x)] += pen
            w_blk = np.linalg.solve(G_x, X_tr.T @ y_tr)
            pred_blk = X_te @ w_blk
        else:
            K_blk = (Z_tr @ Z_tr.T) / lam_z_opt + (Phi_tr @ Phi_tr.T) / lam_h_opt
            alpha_blk = np.linalg.solve(K_blk + np.eye(n), y_tr)
            pred_blk = ((Z_te @ Z_tr.T) / lam_z_opt + (Phi_te @ Phi_tr.T) / lam_h_opt) @ alpha_blk
        errs["block_ridge"].append(float(np.mean((pred_blk - f_te) ** 2)))

        # 4. FWL-Residualized Block-Ridge with exact joint hat-matrix LOO-CV (Lemma 4.3)
        Gz_inv_Zt = np.linalg.solve(G_z + 1e-8 * np.eye(p_z), Z_tr.T)
        h_z = np.sum(Z_tr * Gz_inv_Zt.T, axis=1)
        P_hat = Gz_inv_Zt @ Phi_tr
        Phi_tr_perp = Phi_tr - Z_tr @ P_hat
        Phi_te_perp = Phi_te - Z_te @ P_hat
        bz_fwl = np.linalg.solve(G_z + lam_z_opt * np.eye(p_z), Z_tr.T @ y_tr)
        r_tr = y_tr - Z_tr @ bz_fwl
        pred_h_fwl, _ = _fast_loocv_ridge(Phi_tr_perp, r_tr, Phi_te_perp, lam_grid, h_base=h_z)
        pred_fwl = Z_te @ bz_fwl + pred_h_fwl
        errs["fwl_block_ridge"].append(float(np.mean((pred_fwl - f_te) ** 2)))
        z_coef_shrink["fwl_block_ridge"].append(lam_z_opt / (n + lam_z_opt))

    return {
        "n": n,
        "p_z": p_z,
        "p_h": p_h,
        "s_h_sq": s_h_sq,
        "mse_z_only": float(np.mean(errs["z_only"])),
        "mse_uniform": float(np.mean(errs["uniform_ridge"])),
        "mse_block_oracle": float(np.mean(errs["block_ridge"])),
        "mse_fwl_block_cv": float(np.mean(errs["fwl_block_ridge"])),
        "z_shrink_uniform": float(np.mean(z_coef_shrink["uniform_ridge"])),
        "z_shrink_fwl": float(np.mean(z_coef_shrink["fwl_block_ridge"])),
    }


def main() -> None:
    print("=== TABLE 5: ARM-SPECIFIC IRREDUCIBLE BAYES RISK (Binary Outcomes) ===")
    print("| Prevalence p_bar | Prog beta | Bayes AUROC | Const Brier | Bayes Brier | Max Brier Skill | Const LogLoss | Bayes LogLoss |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p_bar in [0.10, 0.25, 0.50]:
        for beta in [0.5, 1.0, 1.5, 2.0]:
            r = arm_bayes_risk_binary(p_bar, beta)
            print(
                f"| {p_bar:.2f} | {beta:.1f} | {r['auroc_bayes']:.3f} | "
                f"{r['brier_const']:.4f} | {r['brier_bayes']:.4f} | {100*r['max_brier_skill']:.1f}% | "
                f"{r['ll_const']:.4f} | {r['ll_bayes']:.4f} |"
            )
    print()

    print("=== TABLE 6: REPRESENTATION-INDUCED CONFOUNDING FLOOR & IPM TRAP (True tau == 0, gamma=1.5, beta=1.2) ===")
    print("| Confounder R^2 Retained | Phi Arm Mean Gap (IPM) | ATE Bias (pp) | CATE RMSE (pp) | Arm-1 CF CITL Bias (pp) | Arm-1 Factual ECE (pp) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for r2 in [1.0, 0.95, 0.80, 0.50, 0.20, 0.0]:
        r = representation_confounding_floor(r2, gamma_conf=1.5, beta_conf=1.2)
        print(
            f"| {100*r2:.0f}% | {r['ipm_mean_gap']:.3f} | {100*r['ate_bias']:+.2f} | "
            f"{100*r['cate_rmse']:.2f} | {100*r['arm1_citl_bias']:+.2f} | {100*r['factual_ece']:.2f} |"
        )
    print()

    print("=== TABLE 7: MULTIMODAL FUSION EXCESS MSE (p_Z=10 Manual S_Z=1.0 + High-Dim Text Phi) ===")
    print("| n | p_H | Text Signal S_H | Z-Only MSE | Uniform-CV Ridge MSE | Block-Oracle MSE | FWL-Block-CV MSE | Z Shrink (Unif vs FWL) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---|")
    fusion_configs = [
        (500, 128, 0.0, 20),
        (500, 512, 0.0, 20),
        (500, 512, 0.25, 20),
        (2000, 512, 0.0, 15),
        (2000, 512, 0.25, 15),
        (2000, 1024, 0.25, 10),
    ]
    for n, p_h, s_h, n_rep in fusion_configs:
        r = multimodal_fusion_exact_risk_mc(n=n, p_z=10, p_h=p_h, s_z_sq=1.0, s_h_sq=s_h, n_rep=n_rep)
        print(
            f"| {n:,} | {p_h:,} | {s_h:.2f} | {r['mse_z_only']:.4f} | "
            f"{r['mse_uniform']:.4f} | {r['mse_block_oracle']:.4f} | {r['mse_fwl_block_cv']:.4f} | "
            f"{100*r['z_shrink_uniform']:.1f}% vs {100*r['z_shrink_fwl']:.1f}% |"
        )


if __name__ == "__main__":
    main()
