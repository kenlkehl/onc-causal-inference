#!/usr/bin/env python3
"""Exact analytical and numerical quadrature bounds for ATE and CATE estimation.

Covers:
  1. Overlap, Kish ESS, variance inflation E[1/(e(1-e))], and exact semiparametric
     efficiency bounds (EIF SE) for ATE across Binary, Continuous, and right-censored
     RMST endpoints.
  2. Exact van Trees / Bayes-optimal ceilings for CATE estimation: centered PEHE,
     total PEHE, max achievable CATE R^2, max Pearson r, max Spearman rho,
     max AUTOC, and max Qini across sample sizes, overlap regimes, effect
     heterogeneity strengths, and effective dimensions d_eff.
  3. Unknown-support Fano / finite-sample testing bounds for sparse modifiers and
     pure pairwise interactions vs rotated continuous embeddings (spherical harmonics).

Pure numpy + scipy, deterministic, CPU-only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import integrate, special, stats


# ---------------------------------------------------------------------------
# 1. Exact Gaussian ranking constants (AUTOC & Qini)
# ---------------------------------------------------------------------------

def compute_gaussian_autoc_constant() -> float:
    """Compute C_AUTOC = integral_{-inf}^{inf} phi(z)^2 / Phi(-z) dz.

    For jointly Gaussian (tau_hat, tau) with Corr(tau_hat, tau) = r and
    SD(tau) = sigma_tau:
        AUTOC = r * sigma_tau * C_AUTOC
        Qini  = r * sigma_tau / (2 * sqrt(pi))
    """
    def integrand(z: float) -> float:
        log_num = 2.0 * stats.norm.logpdf(z)
        log_den = stats.norm.logsf(z)
        return math.exp(log_num - log_den)

    val, err = integrate.quad(integrand, -20.0, 25.0, epsabs=1e-12, epsrel=1e-12)
    assert err < 1e-10, f"Quadrature error too large: {err}"
    return val


C_AUTOC = compute_gaussian_autoc_constant()
C_QINI = 1.0 / (2.0 * math.sqrt(math.pi))


# ---------------------------------------------------------------------------
# 2. Overlap & Propensity Moment Calculations (Exact + Gauss-Hermite)
# ---------------------------------------------------------------------------

def overlap_moments_gaussian_logit(mu_g: float, s_g: float, n_quad: int = 80) -> Dict[str, float]:
    """Exact moments for e(W) = sigmoid(mu_g + s_g * Z), Z ~ N(0, 1).

    Uses analytical closed forms where available and 80-pt Gauss-Hermite quadrature
    for non-elementary moments (e.g., E[e(1-e)]).
    """
    xs, ws = np.polynomial.hermite.hermgauss(n_quad)
    z = math.sqrt(2.0) * xs
    w = ws / math.sqrt(math.pi)

    lin = mu_g + s_g * z
    e = special.expit(lin)
    e = np.clip(e, 1e-15, 1.0 - 1e-15)

    # Analytical exact identity: E[1 / (e(1-e))] = 2 + 2 cosh(mu_g) exp(s_g^2 / 2)
    vif_exact = 2.0 + 2.0 * math.cosh(mu_g) * math.exp(0.5 * s_g * s_g)
    vif_quad = float(np.sum(w / (e * (1.0 - e))))
    # Note: for large s_g (e.g. s_g=3), quadrature of exp(s*z) needs care; closed form is exact.
    inv_e1_exact = 1.0 + math.exp(-mu_g + 0.5 * s_g * s_g)
    inv_e0_exact = 1.0 + math.exp(mu_g + 0.5 * s_g * s_g)

    mean_e = float(np.sum(w * e))
    overlap_curv = float(np.sum(w * e * (1.0 - e)))  # E[e(1-e)]
    e_q05 = float(special.expit(mu_g - 1.6448536269514722 * s_g))
    e_q95 = float(special.expit(mu_g + 1.6448536269514722 * s_g))
    frac_outside_05_95 = 0.0
    if s_g > 0:
        lo_z = (math.log(0.05 / 0.95) - mu_g) / s_g
        hi_z = (math.log(0.95 / 0.05) - mu_g) / s_g
        frac_outside_05_95 = float(stats.norm.cdf(lo_z) + stats.norm.sf(hi_z))

    return {
        "mu_g": mu_g,
        "s_g": s_g,
        "mean_e": mean_e,
        "e_q05": e_q05,
        "e_q95": e_q95,
        "frac_outside_05_95": frac_outside_05_95,
        "vif": vif_exact,
        "vif_rel_rct": vif_exact / 4.0,
        "ess_ate_frac": 4.0 / vif_exact,
        "inv_e1": inv_e1_exact,
        "inv_e0": inv_e0_exact,
        "overlap_curv": overlap_curv,
        "overlap_curv_rel_rct": overlap_curv / 0.25,
        "vif_quad_check": vif_quad,
    }


# ---------------------------------------------------------------------------
# 3. Semiparametric Efficiency Bound (EIF Variance) for ATE
# ---------------------------------------------------------------------------

def rmst_conditional_eif_variance(
    lam_event: float,
    lam_censor: float,
    horizon: float = 1.0,
    n_grid: int = 2000,
) -> Tuple[float, float, float]:
    """Exact conditional RMST mean, uncensored variance, and censored EIF variance.

    For T ~ Exp(lam_event), C ~ Exp(lam_censor) independent, horizon H:
      L = min(T, H), S(u) = exp(-lam_e * u), G(u) = exp(-lam_c * u).
      Exact EIF variance under right censoring (Robins-Rotnitzky 1992):
        Var(psi_RMST) = Var(L) + integral_0^H [S(u) * Var(L | T >= u) / G(u)] * lam_c du.
    Returns (mu_rmst, var_uncensored, var_eif_censored) normalized by H (if horizon=1).
    """
    le = lam_event
    lc = lam_censor
    H = horizon

    def rmst_moments_from_remaining(rem: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """First and second moments of min(T_rem, rem) for T_rem ~ Exp(le)."""
        if le < 1e-12:
            return rem, rem ** 2
        e_term = np.exp(-le * rem)
        m1 = (1.0 - e_term) / le
        m2 = (2.0 / (le * le)) * (1.0 - e_term * (1.0 + le * rem))
        return m1, m2

    mu_arr, m2_arr = rmst_moments_from_remaining(np.array([H]))
    mu = float(mu_arr[0])
    var_unc = float(m2_arr[0] - mu * mu)

    if lc <= 0.0:
        return mu, var_unc, var_unc

    # Trapezoidal/Simpson quadrature on [0, H]
    u = np.linspace(0.0, H, n_grid + 1)
    rem = H - u
    m1_rem, m2_rem = rmst_moments_from_remaining(rem)
    var_cond = np.maximum(0.0, m2_rem - m1_rem * m1_rem)  # Var(L | T >= u)
    S_u = np.exp(-le * u)
    G_u = np.exp(-lc * u)
    integrand = (S_u * var_cond / G_u) * lc
    censor_extra = float(integrate.simpson(integrand, x=u))
    return mu, var_unc, var_unc + censor_extra


def ate_efficiency_bound_binary(
    mu0_bar: float,
    beta_prog: float,
    s_g: float,
    mu_g: float = 0.0,
    rho_conf: float = 0.7,
    tau_sd: float = 0.08,
    n_quad: int = 40,
) -> Dict[str, float]:
    """Exact ATE EIF variance V* for a binary outcome with correlated confounding.

    Model:
      Z1, Z2 ~ i.i.d. N(0, 1).
      Propensity: e(Z) = sigmoid(mu_g + s_g * Z1)
      Prognostic score: eta0(Z) = a0 + beta_prog * (rho_conf * Z1 + sqrt(1-rho_conf^2) * Z2)
      Arm 0 risk: mu0 = sigmoid(eta0)  (a0 calibrated so E[mu0] = mu0_bar)
      Arm 1 risk: mu1 = clip(mu0 + tau(Z), 1e-4, 1-1e-4) where tau(Z) has mean 0, SD tau_sd
                  (parameterized via an independent orthogonal modifier Z3 ~ N(0,1)
                  on logit/prob scale, or exact E[sigma1^2(Z)/e + sigma0^2(Z)/(1-e)]).
    """
    xs, ws = np.polynomial.hermite.hermgauss(n_quad)
    z = math.sqrt(2.0) * xs
    w = ws / math.sqrt(math.pi)

    # Calibrate intercept a0 so E[sigmoid(a0 + beta_prog * U)] = mu0_bar, U ~ N(0,1)
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(w * special.expit(mid + beta_prog * z)))
        if val < mu0_bar:
            lo = mid
        else:
            hi = mid
    a0 = 0.5 * (lo + hi)

    # 2D Gauss-Hermite over (Z1, Z2)
    Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    W2 = np.outer(w, w)
    U = rho_conf * Z1 + math.sqrt(max(0.0, 1.0 - rho_conf * rho_conf)) * Z2
    e = special.expit(mu_g + s_g * Z1)
    mu0 = special.expit(a0 + beta_prog * U)

    # Integrate over independent modifier shift delta ~ N(0, tau_sd^2) using 15-pt GH
    x3, w3 = np.polynomial.hermite.hermgauss(15)
    z3 = math.sqrt(2.0) * x3
    w3 = w3 / math.sqrt(math.pi)

    # Compute exact conditional variance E[mu1(1-mu1)/e + mu0(1-mu0)/(1-e)]
    var_cond_sum = 0.0
    tau_sq_sum = 0.0
    tau_mean_sum = 0.0
    for k in range(len(z3)):
        mu1 = np.clip(mu0 + tau_sd * z3[k], 1e-4, 1.0 - 1e-4)
        tau = mu1 - mu0
        v_term = mu1 * (1.0 - mu1) / e + mu0 * (1.0 - mu0) / (1.0 - e)
        var_cond_sum += w3[k] * float(np.sum(W2 * v_term))
        tau_sq_sum += w3[k] * float(np.sum(W2 * tau * tau))
        tau_mean_sum += w3[k] * float(np.sum(W2 * tau))

    var_tau = max(0.0, tau_sq_sum - tau_mean_sum * tau_mean_sum)
    v_sate = var_cond_sum
    v_pate = var_cond_sum + var_tau

    # Also compute average local CATE Fisher precision E[w_info(W)]
    w_info_sum = 0.0
    for k in range(len(z3)):
        mu1 = np.clip(mu0 + tau_sd * z3[k], 1e-4, 1.0 - 1e-4)
        sigma_eff_sq = mu1 * (1.0 - mu1) / e + mu0 * (1.0 - mu0) / (1.0 - e)
        w_info_sum += w3[k] * float(np.sum(W2 / sigma_eff_sq))

    return {
        "v_sate": v_sate,
        "v_pate": v_pate,
        "var_tau_realized": var_tau,
        "mean_w_info": w_info_sum,
        "eff_noise_sd": math.sqrt(1.0 / w_info_sum),
    }


# ---------------------------------------------------------------------------
# 4. Exact CATE van Trees / Bayes-Optimal Ceilings
# ---------------------------------------------------------------------------

@dataclass
class CATEBoundResult:
    n: int
    d_eff: int
    sigma_tau: float
    sigma_eff_sd: float
    kappa: float
    pehe_centered: float
    pehe_total: float
    max_r2: float
    max_pearson_r: float
    max_spearman_rho: float
    max_autoc: float
    max_qini: float
    oracle_autoc: float
    oracle_qini: float


def cate_van_trees_bounds(
    n: int,
    d_eff: int,
    sigma_tau: float,
    mean_w_info: float,
    v_sate_ate: float,
) -> CATEBoundResult:
    """Exact van Trees / Bayes-optimal ceilings for a d_eff-dim CATE subspace.

    Under isotropic Gaussian prior theta ~ N(0, (sigma_tau^2 / d_eff) I_{d_eff})
    and effective semiparametric Fisher precision mean_w_info = E[w_info(W)]
    (where w_info(w) = (sigma_1^2(w)/e(w) + sigma_0^2(w)/(1-e(w)))^{-1}):
      kappa = n * sigma_tau^2 * mean_w_info / d_eff
      Centered Bayes PEHE = sigma_tau / sqrt(1 + kappa)
      Max CATE R^2 = kappa / (1 + kappa)
      Max Pearson r = sqrt(kappa / (1 + kappa))
      Max Spearman rho = (6 / pi) * arcsin(r / 2)
      Max AUTOC = r * sigma_tau * C_AUTOC
      Max Qini  = r * sigma_tau * C_QINI
    """
    sigma_eff_sq = 1.0 / mean_w_info
    kappa = (n * (sigma_tau ** 2) * mean_w_info) / d_eff
    pehe_centered = sigma_tau / math.sqrt(1.0 + kappa)
    ate_var = v_sate_ate / n
    pehe_total = math.sqrt(ate_var + pehe_centered ** 2)
    max_r2 = kappa / (1.0 + kappa)
    max_r = math.sqrt(max_r2)
    max_spearman = (6.0 / math.pi) * math.asin(0.5 * max_r)
    oracle_autoc = sigma_tau * C_AUTOC
    oracle_qini = sigma_tau * C_QINI
    return CATEBoundResult(
        n=n,
        d_eff=d_eff,
        sigma_tau=sigma_tau,
        sigma_eff_sd=math.sqrt(sigma_eff_sq),
        kappa=kappa,
        pehe_centered=pehe_centered,
        pehe_total=pehe_total,
        max_r2=max_r2,
        max_pearson_r=max_r,
        max_spearman_rho=max_spearman,
        max_autoc=max_r * oracle_autoc,
        max_qini=max_r * oracle_qini,
        oracle_autoc=oracle_autoc,
        oracle_qini=oracle_qini,
    )


# ---------------------------------------------------------------------------
# 5. Unknown-Support Fano & Finite-Sample Testing Bounds (Sparse / Pair / Rotated)
# ---------------------------------------------------------------------------

def symmetric_binary_support_bounds(n: int, M: int, d: float) -> Tuple[float, float, float]:
    """Exact achievable lower bound, testing upper bound, and Fano detection floor
    for a single unknown signed binary pattern among M orthonormal candidates
    (e.g. M = p for main effects, M = p*(p-1)/2 for pure pairs).

    Under P(Y=1 | X, A) = 1/2 + (A - 1/2) * d * S * Q_J(X), e = 1/2:
      Z = (2A-1)(2Y-1) has E[Z|X] = d * S * Q_J(X).
      Info per row: I(d) = 0.5 * [(1+d) log(1+d) + (1-d) log(1-d)].
    Returns:
      (gain_achievable_lb, gain_upper_bound, fano_err_prob_lb)
    """
    k = np.arange(n + 1)
    null = stats.binom(n, 0.5)
    p_plus = stats.binom.pmf(k, n, 0.5 * (1.0 + d))
    p_minus = p_plus[::-1]
    p_null = null.pmf(k)

    # Marginal-score Bayes estimator (exact achievable lower bound on optimal gain G*)
    num = 0.5 * d * (p_plus - p_minus)
    den = (M - 1.0) * p_null + 0.5 * (p_plus + p_minus)
    h = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    gain_lb = float((num @ h) / (d * d))

    # Neyman-Pearson likelihood-ratio testing upper bound on G* <= E_P[pi_{J,S}]
    size = 1.0 / (2.0 * M)
    t = int(null.isf(size))
    # Ensure boundary mass exists
    pmf_t = float(null.pmf(t))
    if pmf_t > 0:
        mix = max(0.0, min(1.0, (size - float(null.sf(t))) / pmf_t))
    else:
        mix = 0.0
    gain_ub = float(p_plus[t + 1 :].sum() + mix * p_plus[t])
    gain_ub = min(1.0, gain_ub)

    # Fano lower bound on misidentification probability among 2M signed patterns
    I_d = 0.5 * ((1.0 + d) * math.log(1.0 + d) + (1.0 - d) * math.log(1.0 - d))
    fano_err = max(0.0, 1.0 - (n * I_d + math.log(2.0)) / math.log(2.0 * M))
    return gain_lb, gain_ub, fano_err


# ---------------------------------------------------------------------------
# Main report generator
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"C_AUTOC = {C_AUTOC:.10f}, C_QINI = {C_QINI:.10f}")
    print()

    print("=== TABLE 1: OVERLAP & PROPENSITY VARIANCE INFLATION (Gaussian Logit e = sig(mu + s*Z)) ===")
    overlap_configs = [
        ("RCT (s=0.0, pi=0.50)", 0.0, 0.0),
        ("Mild obs (s=1.0, pi=0.50)", 0.0, 1.0),
        ("Mod obs (s=1.5, pi=0.50)", 0.0, 1.5),
        ("Strong obs (s=2.0, pi=0.50)", 0.0, 2.0),
        ("Severe obs (s=3.0, pi=0.50)", 0.0, 3.0),
        ("Imbalanced (s=1.0, pi=0.22)", -1.5, 1.0),
    ]
    print("| Regime | Mean e | e 5th-95th | Frac <0.05 or >0.95 | VIF E[1/(e(1-e))] | VIF/4 | ATE ESS/n | R-Curv E[e(1-e)]/0.25 |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for label, mu_g, s_g in overlap_configs:
        m = overlap_moments_gaussian_logit(mu_g, s_g)
        print(
            f"| {label} | {m['mean_e']:.3f} | [{m['e_q05']:.3f}, {m['e_q95']:.3f}] | "
            f"{100*m['frac_outside_05_95']:.1f}% | {m['vif']:.2f} | {m['vif_rel_rct']:.2f}x | "
            f"{100*m['ess_ate_frac']:.1f}% | {100*m['overlap_curv_rel_rct']:.1f}% |"
        )
    print()

    print("=== TABLE 2: EXACT SEMIPARAMETRIC EFFICIENCY BOUND FOR ATE (EIF SE, PATE) ===")
    ns = [500, 2000, 5000, 20000, 50000]
    # Binary common (mu0=0.50), binary rare (mu0=0.15), continuous (sigma=1), RMST (365d, 0% & 35% cens)
    bin_50_rct = ate_efficiency_bound_binary(0.50, 1.0, 0.0, tau_sd=0.08)
    bin_50_mod = ate_efficiency_bound_binary(0.50, 1.0, 1.0, tau_sd=0.08)
    bin_50_str = ate_efficiency_bound_binary(0.50, 1.0, 2.0, tau_sd=0.08)
    bin_50_sev = ate_efficiency_bound_binary(0.50, 1.0, 3.0, tau_sd=0.08)
    bin_15_mod = ate_efficiency_bound_binary(0.15, 1.0, 1.0, tau_sd=0.05)

    # Continuous: sigma0=sigma1=1.0, tau_sd=0.20 => V_PATE = VIF * 1.0 + 0.04
    m_rct = overlap_moments_gaussian_logit(0.0, 0.0)
    m_mod = overlap_moments_gaussian_logit(0.0, 1.0)
    m_str = overlap_moments_gaussian_logit(0.0, 2.0)

    # RMST: H = 365 days; median survival 365d => lam_e = ln(2)/365
    # 35% censoring by day 365: P(C < min(T, 365)) ~ 0.35 -> calibrate lam_c
    lam_e = math.log(2.0) / 365.0
    # Find lam_c giving ~35% censoring before min(T, 365)
    # P(C < min(T, H)) = (lam_c / (lam_e + lam_c)) * (1 - exp(-(lam_e + lam_c)*H))
    lo, hi = 0.0, 0.02
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pc = (mid / (lam_e + mid)) * (1.0 - math.exp(-(lam_e + mid) * 365.0))
        if pc < 0.35:
            lo = mid
        else:
            hi = mid
    lam_c35 = 0.5 * (lo + hi)
    mu_r0, v_r0_unc, v_r0_c0 = rmst_conditional_eif_variance(lam_e, 0.0, 365.0)
    mu_r35, _, v_r35 = rmst_conditional_eif_variance(lam_e, lam_c35, 365.0)

    ate_rows = [
        ("Binary (p0=0.50) RCT s=0", bin_50_rct["v_pate"], "pp", 100.0),
        ("Binary (p0=0.50) Mild obs s=1", bin_50_mod["v_pate"], "pp", 100.0),
        ("Binary (p0=0.50) Strong obs s=2", bin_50_str["v_pate"], "pp", 100.0),
        ("Binary (p0=0.50) Severe obs s=3", bin_50_sev["v_pate"], "pp", 100.0),
        ("Binary (p0=0.15) Mild obs s=1", bin_15_mod["v_pate"], "pp", 100.0),
        ("Continuous (sd=1) RCT s=0", m_rct["vif"] * 1.0 + 0.04, "sd", 1.0),
        ("Continuous (sd=1) Strong obs s=2", m_str["vif"] * 1.0 + 0.04, "sd", 1.0),
        ("RMST 365d (0% cens) Mild obs s=1", m_mod["vif"] * v_r0_c0 + 15.0**2, "days", 1.0),
        ("RMST 365d (35% cens) Mild obs s=1", m_mod["vif"] * v_r35 + 15.0**2, "days", 1.0),
    ]
    print(f"RMST reference: mean={mu_r0:.1f}d, SD_unc={math.sqrt(v_r0_unc):.1f}d, SD_eif(35% cens)={math.sqrt(v_r35):.1f}d (+{100*(v_r35/v_r0_unc - 1):.1f}% var)")
    print("| Endpoint & Overlap Regime | Unit | V*_PATE | n=500 | n=2,000 | n=5,000 | n=20,000 | n=50,000 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for label, v_pate, unit, scale in ate_rows:
        vals = " | ".join(f"{scale * math.sqrt(v_pate / n):.2f}" for n in ns)
        print(f"| {label} | {unit} | {v_pate * (scale**2):.1f} | {vals} |")
    print()

    print("=== TABLE 3: EXACT CATE VAN TREES / BAYES-OPTIMAL CEILINGS (Binary p0=0.50 vs Continuous) ===")
    print("| Regime (Outcome, Overlap, SD(tau), d_eff) | n | eff_SNR k | Oracle cPEHE | Max R^2 | Max r | Max Spearman | Max AUTOC | Max Qini |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    # Recompute exact mean_w_info per binary tau_sd so Table 3 accounts for exact
    # E[mu1(1-mu1)] curvature at each heterogeneity level (0.04, 0.10, 0.20).
    bin_50_mod_04 = ate_efficiency_bound_binary(0.50, 1.0, 1.0, tau_sd=0.04)
    bin_50_mod_10 = ate_efficiency_bound_binary(0.50, 1.0, 1.0, tau_sd=0.10)
    bin_50_str_10 = ate_efficiency_bound_binary(0.50, 1.0, 2.0, tau_sd=0.10)
    bin_50_mod_20 = ate_efficiency_bound_binary(0.50, 1.0, 1.0, tau_sd=0.20)

    cate_scenarios = [
        # Binary common p0=0.50, mild/strong obs with exact per-SD Fisher precision
        ("Bin p0=.50, s=1, SD=0.04, d=5", bin_50_mod_04["mean_w_info"], bin_50_mod_04["v_sate"], 0.04, 5, [500, 2000, 5000, 20000]),
        ("Bin p0=.50, s=1, SD=0.10, d=5", bin_50_mod_10["mean_w_info"], bin_50_mod_10["v_sate"], 0.10, 5, [500, 2000, 5000, 20000]),
        ("Bin p0=.50, s=1, SD=0.10, d=15", bin_50_mod_10["mean_w_info"], bin_50_mod_10["v_sate"], 0.10, 15, [500, 2000, 5000, 20000]),
        ("Bin p0=.50, s=1, SD=0.10, d=50", bin_50_mod_10["mean_w_info"], bin_50_mod_10["v_sate"], 0.10, 50, [500, 2000, 5000, 20000]),
        ("Bin p0=.50, s=2, SD=0.10, d=15", bin_50_str_10["mean_w_info"], bin_50_str_10["v_sate"], 0.10, 15, [500, 2000, 5000, 20000]),
        ("Bin p0=.50, s=1, SD=0.20, d=15", bin_50_mod_20["mean_w_info"], bin_50_mod_20["v_sate"], 0.20, 15, [500, 2000, 5000, 20000]),
        # Continuous sigma=1.0, mild obs s=1.0 (w_info = E[e(1-e)] / sigma^2)
        ("Cont sd=1, s=1, SD=0.10, d=15", m_mod["overlap_curv"], m_mod["vif"], 0.10, 15, [500, 2000, 5000, 20000]),
        ("Cont sd=1, s=1, SD=0.25, d=15", m_mod["overlap_curv"], m_mod["vif"], 0.25, 15, [500, 2000, 5000, 20000]),
        ("Cont sd=1, s=1, SD=0.50, d=15", m_mod["overlap_curv"], m_mod["vif"], 0.50, 15, [500, 2000, 5000, 20000]),
    ]
    for label, w_info, v_sate, s_tau, d_eff, n_list in cate_scenarios:
        for n in n_list:
            b = cate_van_trees_bounds(n, d_eff, s_tau, w_info, v_sate)
            print(
                f"| {label} | {n:,} | {b.kappa:.2f} | {b.pehe_centered:.4f} | "
                f"{100*b.max_r2:.1f}% | {b.max_pearson_r:.3f} | {b.max_spearman_rho:.3f} | "
                f"{b.max_autoc:.4f} | {b.max_qini:.4f} |"
            )
    print()

    print("=== TABLE 4: UNKNOWN-SUPPORT DETECTION CEILINGS (Binary Symmetric RCT, Exact Bounds) ===")
    print("| Search Class | Candidates M | Effect d | n | Achievable R^2 LB | Optimal R^2 UB | Fano Err LB |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    support_cases = [
        ("Single modifier (p=50)", 50, 0.08, [500, 2000, 5000]),
        ("Single modifier (p=500)", 500, 0.08, [500, 2000, 5000]),
        ("Single modifier (p=2000)", 2000, 0.08, [500, 2000, 5000]),
        ("Pure pair (p=32)", 32 * 31 // 2, 0.08, [500, 2000, 5000]),
        ("Pure pair (p=500)", 500 * 499 // 2, 0.04, [2000, 5000, 20000]),
        ("Pure pair (p=500)", 500 * 499 // 2, 0.08, [2000, 5000, 20000]),
        ("Pure pair (p=500)", 500 * 499 // 2, 0.12, [2000, 5000, 20000]),
        ("Pure pair (p=2000)", 2000 * 1999 // 2, 0.08, [2000, 5000, 20000]),
    ]
    for label, M, d, n_list in support_cases:
        for n in n_list:
            lb, ub, fano = symmetric_binary_support_bounds(n, M, d)
            print(
                f"| {label} | {M:,} | ±{100*d:.0f}pp | {n:,} | "
                f"{100*lb:.2f}% | {100*ub:.2f}% | {100*fano:.1f}% |"
            )


if __name__ == "__main__":
    main()
