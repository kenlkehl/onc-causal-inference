"""Exact analytical theoretical oracle benchmarks for swarm_bench_v1.

Computes exact semiparametric EIF variance/SE for ATE, exact Rao-Blackwellized
Bayes proper scoring rules (Brier, log-loss, AUROC, R^2) for arm predictions,
exact tie-averaged Oracle Qini and AUTOC (RATE), and parametric Cramer-Rao
CATE PEHE lower bounds.
"""
from __future__ import annotations

import numpy as np


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Exact Bernoulli entropy H_b(p) = -p log p - (1-p) log(1-p) in nats."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    out = np.zeros_like(p)
    mask = (p > 0.0) & (p < 1.0)
    pm = p[mask]
    out[mask] = -(pm * np.log(pm) + (1.0 - pm) * np.log1p(-pm))
    return out


def exact_eif_ate_bounds(
    mu0: np.ndarray,
    mu1: np.ndarray,
    prop: np.ndarray,
    sigma0_sq: np.ndarray,
    sigma1_sq: np.ndarray,
    n_ctx: int,
    *,
    eif_sigma0_sq: np.ndarray | None = None,
    eif_sigma1_sq: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact semiparametric efficiency bound V* and overlap ESS on reference population.

    V* = E[v1_eif(X)/e(X) + v0_eif(X)/(1-e(X)) + (tau(X) - psi)^2]
    where v_a_eif(X) = sigma_a^2(X) for uncensored binary/continuous outcomes and
    the Robins-Rotnitzky censoring-adjusted conditional variance for right-censored RMST.
    SE*(n) = sqrt(V* / n)
    kappa_ESS = E[1 / (4 e(X) (1 - e(X)))] >= 1.
    """
    mu0 = np.asarray(mu0, dtype=np.float64)
    mu1 = np.asarray(mu1, dtype=np.float64)
    e = np.clip(np.asarray(prop, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    s0 = np.asarray(sigma0_sq if eif_sigma0_sq is None else eif_sigma0_sq, dtype=np.float64)
    s1 = np.asarray(sigma1_sq if eif_sigma1_sq is None else eif_sigma1_sq, dtype=np.float64)
    tau = mu1 - mu0
    psi = float(np.mean(tau))
    v_star = float(np.mean(s1 / e + s0 / (1.0 - e) + (tau - psi) ** 2))
    se_n = float(np.sqrt(max(v_star, 0.0) / float(n_ctx)))
    kappa = float(np.mean(1.0 / (4.0 * e * (1.0 - e))))
    return {
        "ate_pop": psi,
        "eif_var_pop": v_star,
        "eif_se_n": se_n,
        "kappa_ess": kappa,
        "ess_n": float(n_ctx) / kappa,
    }


def exact_cramer_rao_cate_pehe(
    phi_ref: np.ndarray,
    prop_ref: np.ndarray,
    sigma0_sq_ref: np.ndarray,
    sigma1_sq_ref: np.ndarray,
    n_ctx: int,
) -> float | None:
    """Asymptotic semiparametric Cramer-Rao PEHE floor for a linear OUTCOME-SCALE contrast.

    Applies when the true contrast is linear on the outcome scale,
    ``tau(X) = theta^T phi(X)``, with an **unknown/unconstrained** baseline
    nuisance ``mu_0(X)`` (yielding two-arm inverse-variance information weight
    ``w(x) = 1 / (sigma1^2/e + sigma0^2/(1-e))``; if ``mu_0`` were known, the
    treated-arm information weight would instead be ``e / sigma1^2``).

    For binary outcomes whose contrast is linear on the **logit** scale rather
    than the risk-difference scale, use ``exact_logit_cramer_rao_cate_pehe()``.
    """
    phi = np.asarray(phi_ref, dtype=np.float64)
    if phi.ndim == 1:
        phi = phi[:, None]
    if phi.shape[1] == 0:
        return 0.0
    e = np.clip(np.asarray(prop_ref, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    denom = np.asarray(sigma1_sq_ref, dtype=np.float64) / e + np.asarray(
        sigma0_sq_ref, dtype=np.float64
    ) / (1.0 - e)
    w = 1.0 / np.maximum(denom, 1e-12)
    n_ref = float(phi.shape[0])
    sigma_phi = (phi.T @ phi) / n_ref
    info = ((phi * w[:, None]).T @ phi) / n_ref
    try:
        inv_info = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return None
    tr_val = float(np.trace(sigma_phi @ inv_info))
    if not np.isfinite(tr_val) or tr_val < 0.0:
        return None
    return float(np.sqrt(tr_val / float(n_ctx)))


def exact_logit_cramer_rao_cate_pehe(
    phi_base_ref: np.ndarray,
    phi_tau_ref: np.ndarray,
    prop_ref: np.ndarray,
    mu0_ref: np.ndarray,
    mu1_ref: np.ndarray,
    n_ctx: int,
) -> float | None:
    """Exact asymptotic parametric Cramer-Rao risk-difference PEHE for logit-scale models.

    For the correctly specified joint logistic model
        logit(mu_0(X)) = beta^T phi_base(X),
        logit(mu_1(X)) = beta^T phi_base(X) + theta^T phi_tau(X),
    computes the exact joint Fisher information matrix I_{beta, theta} under
    Bernoulli sampling with propensity e(X) and propagates I^{-1}/n through the
    exact risk-difference Jacobian
        J(X) = [(v1(X) - v0(X)) phi_base(X),  v1(X) phi_tau(X)],
    where v_a(X) = mu_a(X)(1 - mu_a(X)).

    Returns ``sqrt(tr(E[J(X) J(X)^T] I_{beta,theta}^{-1}) / n_ctx)``.
    This is a parametric oracle lower bound for the specified logit basis, NOT a
    universal bound across misspecified linear risk-difference projections.
    """
    pb = np.asarray(phi_base_ref, dtype=np.float64)
    pt = np.asarray(phi_tau_ref, dtype=np.float64)
    if pb.ndim == 1:
        pb = pb[:, None]
    if pt.ndim == 1:
        pt = pt[:, None]
    n_ref = pb.shape[0]
    if pt.shape[0] != n_ref or n_ref == 0:
        raise ValueError("phi_base_ref and phi_tau_ref must have matching nonzero row counts")
    e = np.clip(np.asarray(prop_ref, dtype=np.float64).reshape(-1), 1e-9, 1.0 - 1e-9)
    m0 = np.clip(np.asarray(mu0_ref, dtype=np.float64).reshape(-1), 1e-9, 1.0 - 1e-9)
    m1 = np.clip(np.asarray(mu1_ref, dtype=np.float64).reshape(-1), 1e-9, 1.0 - 1e-9)
    v0 = m0 * (1.0 - m0)
    v1 = m1 * (1.0 - m1)

    w_bb = (1.0 - e) * v0 + e * v1
    w_bt = e * v1
    I_bb = ((pb * w_bb[:, None]).T @ pb) / float(n_ref)
    I_bt = ((pb * w_bt[:, None]).T @ pt) / float(n_ref)
    I_tt = ((pt * w_bt[:, None]).T @ pt) / float(n_ref)
    I_joint = np.block([[I_bb, I_bt], [I_bt.T, I_tt]])

    J = np.hstack([pb * (v1 - v0)[:, None], pt * v1[:, None]])
    S_J = (J.T @ J) / float(n_ref)
    try:
        inv_I = np.linalg.inv(I_joint)
    except np.linalg.LinAlgError:
        return None
    tr_val = float(np.trace(S_J @ inv_I))
    if not np.isfinite(tr_val) or tr_val < 0.0:
        return None
    return float(np.sqrt(tr_val / float(n_ctx)))


def exact_counterfactual_auroc(score: np.ndarray, true_prob: np.ndarray) -> float:
    """Exact O(n log n) Rao-Blackwellized AUROC against true probabilities p_i = P(Y=1|X_i).

    Computes P(s(X) > s(X') | Y=1, Y'=0) + 0.5 P(s(X) = s(X') | Y=1, Y'=0)
    over independent draws from the query distribution. Matches sklearn roc_auc_score
    bit-for-bit when true_prob in {0, 1}, and equals 0.5 exactly for constant scores.
    """
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(true_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    pos_total = float(p.sum())
    neg_total = float((1.0 - p).sum())
    denom = pos_total * neg_total
    if denom <= 1e-15:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    p_sorted = p[order]
    q_sorted = 1.0 - p_sorted

    # Group exact ties so constant/tied scores receive exact midpoint rank weight.
    change = np.empty(len(s_sorted), dtype=bool)
    change[0] = True
    if len(s_sorted) > 1:
        change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    pos_grp = np.add.reduceat(p_sorted, starts)
    neg_grp = np.add.reduceat(q_sorted, starts)

    cum_neg_before = np.concatenate(([0.0], np.cumsum(neg_grp)[:-1]))
    num = float(np.sum(pos_grp * (cum_neg_before + 0.5 * neg_grp)))
    return float(np.clip(num / denom, 0.0, 1.0))


def exact_qini_and_autoc(score: np.ndarray, true_cate: np.ndarray) -> tuple[float, float]:
    """Exact tie-averaged Oracle Qini coefficient and AUTOC (RATE).

    Tied score groups receive their exact group-average true CATE (the exact
    expectation under uniform random tie-breaking), ensuring constant scores
    yield Qini = 0.0 and AUTOC = 0.0 exactly.
    """
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    tau = np.asarray(true_cate, dtype=np.float64).reshape(-1)
    n = len(tau)
    if n < 2:
        return 0.0, 0.0

    # Sort descending by score.
    order = np.argsort(-s, kind="mergesort")
    s_desc = s[order]
    tau_desc = tau[order]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = s_desc[1:] != s_desc[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    counts = ends - starts
    grp_means = np.add.reduceat(tau_desc, starts) / counts
    tau_tie_avg = np.repeat(grp_means, counts)

    mean_tau = float(np.mean(tau))
    centered = tau_tie_avg - mean_tau
    cum_centered = np.cumsum(centered)
    k = np.arange(1, n + 1, dtype=np.float64)
    uplift = cum_centered / float(n)
    toc = cum_centered / k
    qini = float(np.mean(uplift))
    autoc = float(np.mean(toc))
    return qini, autoc


def binary_arm_oracles(true_prob: np.ndarray) -> dict[str, float]:
    """Exact Bayes Brier, Bayes Log-Loss, and Bayes AUROC for one binary arm."""
    p = np.clip(np.asarray(true_prob, dtype=np.float64), 0.0, 1.0)
    return {
        "bayes_brier": float(np.mean(p * (1.0 - p))),
        "bayes_log_loss": float(np.mean(binary_entropy(p))),
        "bayes_auroc": exact_counterfactual_auroc(p, p),
        "var_mu": float(np.var(p)),
    }


def continuous_arm_oracles(true_mean: np.ndarray, sigma_sq: np.ndarray) -> dict[str, float]:
    """Exact Bayes MSE and Oracle maximum R^2 for one continuous or RMST arm."""
    mu = np.asarray(true_mean, dtype=np.float64)
    var_mu = float(np.var(mu))
    bayes_mse = float(np.mean(np.asarray(sigma_sq, dtype=np.float64)))
    total_var = var_mu + bayes_mse
    r2_max = float(var_mu / total_var) if total_var > 1e-15 else 0.0
    return {
        "bayes_mse": bayes_mse,
        "var_mu": var_mu,
        "oracle_r2_max": r2_max,
    }


def rmst_survival_and_eif_oracles(
    S_grid: np.ndarray,
    G_grid: np.ndarray,
    u_grid: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact vectorized RMST mean, uncensored variance, and Robins-Rotnitzky EIF variance.

    Given survival ``S_grid[i, j] = P(T > u_j | X_i)`` and censoring survival
    ``G_grid[i, j] = P(C > u_j | X_i)`` evaluated on ascending ``u_grid`` from ``0`` to ``H``:
      - ``mu`` = E[min(T, H) | X] = integral_0^H S(u) du
      - ``var_unc`` = Var(min(T, H) | X) = 2 * integral_0^H u * S(u) du - mu^2
      - ``var_eif`` = var_unc + integral_0^H [S(u) * Var(min(T, H) | T >= u, X) / G(u)] dLambda_C(u)
        (exact Robins-Rotnitzky 1992 right-censored EIF conditional variance).
    """
    S = np.clip(np.asarray(S_grid, dtype=np.float64), 0.0, 1.0)
    G = np.clip(np.asarray(G_grid, dtype=np.float64), 1e-9, 1.0)
    u = np.asarray(u_grid, dtype=np.float64).reshape(-1)
    if S.ndim == 1:
        S = S[None, :]
        G = G[None, :]
    n, m = S.shape
    if m < 2 or G.shape != (n, m) or u.shape != (m,):
        raise ValueError("S_grid, G_grid must share shape (n, m >= 2) matching u_grid (m,)")

    du = np.diff(u)  # (m-1,)
    # Backward cumulative integrals M1(u_j) = int_{u_j}^H S(t) dt, M2_raw(u_j) = int_{u_j}^H t S(t) dt
    trap_s = 0.5 * (S[:, :-1] + S[:, 1:]) * du[None, :]
    uS = S * u[None, :]
    trap_us = 0.5 * (uS[:, :-1] + uS[:, 1:]) * du[None, :]

    M1 = np.zeros((n, m), dtype=np.float64)
    M1[:, :-1] = np.cumsum(trap_s[:, ::-1], axis=1)[:, ::-1]
    M2_raw = np.zeros((n, m), dtype=np.float64)
    M2_raw[:, :-1] = np.cumsum(trap_us[:, ::-1], axis=1)[:, ::-1]

    mu = M1[:, 0].copy()
    m2_total = 2.0 * M2_raw[:, 0]
    var_unc = np.maximum(0.0, m2_total - mu * mu)

    # S(u) * Var(L | T >= u) = 2 * (M2_raw(u) - u * M1(u)) - M1(u)^2 / S(u)
    m2_rem_s = np.maximum(0.0, 2.0 * (M2_raw - u[None, :] * M1))
    s_safe = np.maximum(S, 1e-12)
    s_var_cond = np.where(S > 1e-12, np.maximum(0.0, m2_rem_s - (M1 * M1) / s_safe), 0.0)

    # Exact sub-interval cumulative censoring hazard increment dLambda_C = -log(G_{j+1} / G_j)
    d_lam_c = np.maximum(0.0, -np.log(np.clip(G[:, 1:] / G[:, :-1], 1e-12, 1.0)))
    integrand_pts = s_var_cond / G
    integrand_mid = 0.5 * (integrand_pts[:, :-1] + integrand_pts[:, 1:])
    censor_extra = np.sum(integrand_mid * d_lam_c, axis=1)
    var_eif = var_unc + np.maximum(0.0, censor_extra)
    return {
        "mu": mu,
        "var_unc": var_unc,
        "var_eif": var_eif,
    }


def weibull_rmst_oracles(
    scale_t: np.ndarray,
    shape_t: float | np.ndarray,
    scale_c: np.ndarray | None,
    shape_c: float | np.ndarray,
    horizon: float,
    *,
    n_grid: int = 300,
) -> dict[str, np.ndarray]:
    """Exact vectorized RMST & Robins-Rotnitzky EIF variance for Weibull T and Weibull C."""
    st = np.maximum(np.asarray(scale_t, dtype=np.float64).reshape(-1), 1e-9)
    kt = np.asarray(shape_t, dtype=np.float64)
    if kt.ndim == 0:
        kt = np.full_like(st, float(kt))
    else:
        kt = kt.reshape(-1)
    u = np.linspace(0.0, float(horizon), n_grid + 1)
    ratio_t = np.clip(u[None, :] / st[:, None], 0.0, 1e6)
    S_grid = np.exp(-np.clip(ratio_t ** kt[:, None], 0.0, 700.0))

    if scale_c is None:
        G_grid = np.ones_like(S_grid)
    else:
        sc = np.maximum(np.asarray(scale_c, dtype=np.float64).reshape(-1), 1e-9)
        kc = np.asarray(shape_c, dtype=np.float64)
        if kc.ndim == 0:
            kc = np.full_like(sc, float(kc))
        else:
            kc = kc.reshape(-1)
        ratio_c = np.clip(u[None, :] / sc[:, None], 0.0, 1e6)
        G_grid = np.exp(-np.clip(ratio_c ** kc[:, None], 0.0, 50.0))

    return rmst_survival_and_eif_oracles(S_grid, G_grid, u)
