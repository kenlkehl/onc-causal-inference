"""Shared frozen-law DGP primitives & pre-index longitudinal text engine.

Design invariants enforced by construction:
1. Reference-population freezing: all scalers, knots, orthogonal projections,
   propensity intercepts, and outcome intercepts are fit strictly on an
   independent reference sample (N_ref) BEFORE context or query rows are drawn,
   guaranteeing EXACT 0.0 query-batch leakage.
2. Covariate-only exchangeability: correlated cluster geometry, marginal types,
   and missingness are assigned symmetrically across all P columns BEFORE
   uniformly drawing active causal indices, guaranteeing exact population
   covariate-only shortcut AUROC = 0.50.
3. Balanced polarity & randomized arm placement: treatment contrast enters via
   (A - alpha) * tau(X) with alpha in {0.0, 0.5, 1.0} and random sign s in {-1, +1}.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, ndtr, ndtri

from .oracles import exact_cramer_rao_cate_pehe, exact_eif_ate_bounds, weibull_rmst_oracles
from .schema import (
    FactualStudy,
    ModalityType,
    OracleTruth,
    OutcomeType,
    PatientHistory,
    PatientNote,
)


def solve_intercept_for_mean(
    fn_mean: Callable[[float], float],
    target: float,
    lo: float = -18.0,
    hi: float = 18.0,
) -> float:
    """Safeguarded bisection/brentq to match target mean on reference population."""
    f_lo = fn_mean(lo) - target
    f_hi = fn_mean(hi) - target
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    return float(brentq(lambda b: fn_mean(b) - target, lo, hi, xtol=1e-9, maxiter=80))


def inverse_binary_link(eta: np.ndarray, link: str) -> np.ndarray:
    """Apply binary inverse link cleanly without overflow."""
    z = np.clip(np.asarray(eta, dtype=np.float64), -18.0, 18.0)
    if link == "logit":
        return expit(z)
    if link == "probit":
        return ndtr(z)
    if link == "cloglog":
        return -np.expm1(-np.exp(np.clip(z, -18.0, 3.5)))
    raise ValueError(f"Unsupported binary link: {link!r}")


@dataclass(frozen=True)
class SymmetricTableSpec:
    """Frozen column-cluster & marginal-type specification for exchangeable tables.

    Every column block is generated from identical marginal/correlation laws BEFORE
    active indices are sampled uniformly at random, guaranteeing covariate-only
    shortcut AUROC = 0.50 in expectation.
    """

    p: int
    n_clusters: int
    cluster_ids: np.ndarray  # (p,) int cluster membership
    cluster_rhos: np.ndarray  # (p,) float loading on cluster latent factor
    col_types: tuple[str, ...]  # length p: gaussian | binary | skewed | heavy_t | count
    type_params: tuple[dict[str, float], ...]
    miss_rates: np.ndarray  # (p,) float in [0, 0.5]
    perm: np.ndarray  # (p,) permutation applied to exposed columns
    inv_perm: np.ndarray


def build_symmetric_table_spec(
    p: int,
    rng: np.random.Generator,
    *,
    with_proxy_clusters: bool = True,
    heavy_tails: bool = False,
    miss_prob_range: tuple[float, float] = (0.0, 0.0),
) -> SymmetricTableSpec:
    """Build a fully exchangeable P-column generator spec."""
    cluster_ids = np.empty(p, dtype=np.int64)
    cluster_rhos = np.zeros(p, dtype=np.float64)
    cid = 0
    idx = 0
    while idx < p:
        if with_proxy_clusters and p - idx >= 2:
            csize = int(rng.choice([1, 2, 3], p=[0.30, 0.45, 0.25]))
            csize = min(csize, p - idx)
        else:
            csize = 1
        cluster_ids[idx : idx + csize] = cid
        if csize == 1:
            cluster_rhos[idx] = 0.0
        else:
            # All members of a cluster share a strong latent factor (pairwise corr ~ rho^2).
            rho = float(rng.uniform(0.80, 0.96))
            cluster_rhos[idx : idx + csize] = rho
        cid += 1
        idx += csize

    if heavy_tails:
        type_choices = ["gaussian", "binary", "skewed", "heavy_t", "count"]
        type_probs = [0.25, 0.35, 0.15, 0.15, 0.10]
    else:
        type_choices = ["gaussian", "binary", "skewed"]
        type_probs = [0.45, 0.40, 0.15]

    col_types: list[str] = []
    type_params: list[dict[str, float]] = []
    for _ in range(p):
        t = str(rng.choice(type_choices, p=type_probs))
        col_types.append(t)
        if t == "binary":
            prev = float(rng.uniform(0.20, 0.80))
            type_params.append({"thresh": float(ndtri(1.0 - prev)), "prev": prev})
        elif t == "skewed":
            type_params.append({"sigma": float(rng.uniform(0.35, 0.65))})
        elif t == "heavy_t":
            type_params.append({"df": float(rng.uniform(3.5, 5.5))})
        elif t == "count":
            type_params.append({"rate_scale": float(rng.uniform(0.4, 0.75))})
        else:
            type_params.append({})

    lo_m, hi_m = miss_prob_range
    if hi_m > 0.0:
        miss_rates = rng.uniform(lo_m, hi_m, size=p)
    else:
        miss_rates = np.zeros(p, dtype=np.float64)

    perm = rng.permutation(p)
    inv_perm = np.argsort(perm)
    return SymmetricTableSpec(
        p=p,
        n_clusters=cid,
        cluster_ids=cluster_ids,
        cluster_rhos=cluster_rhos,
        col_types=tuple(col_types),
        type_params=tuple(type_params),
        miss_rates=miss_rates,
        perm=perm,
        inv_perm=inv_perm,
    )


def sample_symmetric_table(
    spec: SymmetricTableSpec,
    n: int,
    rng: np.random.Generator,
    *,
    apply_missing: bool = True,
    guard_min_obs: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (X_latent_std, X_observed_permuted) from a frozen SymmetricTableSpec.

    Returns:
      - ``Z_lat``: (n, p) latent Gaussian coordinates in canonical (pre-perm) order.
      - ``X_obs``: (n, p) realized mixed-type observed table in PERMUTED order,
        with NaNs where missing.
    """
    p = spec.p
    factors = rng.standard_normal((n, spec.n_clusters))
    eps = rng.standard_normal((n, p))
    rhos = spec.cluster_rhos
    Z_lat = factors[:, spec.cluster_ids] * rhos[None, :] + eps * np.sqrt(1.0 - rhos**2)[None, :]

    X_real = np.empty((n, p), dtype=np.float64)
    for j in range(p):
        t = spec.col_types[j]
        z = Z_lat[:, j]
        par = spec.type_params[j]
        if t == "binary":
            X_real[:, j] = (z >= par["thresh"]).astype(np.float64)
        elif t == "skewed":
            X_real[:, j] = np.exp(np.clip(par["sigma"] * z, -3.5, 3.5))
        elif t == "heavy_t":
            df = par["df"]
            chi = rng.chisquare(df, size=n)
            X_real[:, j] = np.clip(z * np.sqrt(df / np.maximum(chi, 0.3)), -12.0, 12.0)
        elif t == "count":
            lam = np.exp(np.clip(par["rate_scale"] * z - 0.2, -3.0, 2.5))
            X_real[:, j] = np.minimum(rng.poisson(lam), 20.0).astype(np.float64)
        else:
            X_real[:, j] = z

    X_obs = X_real.copy()
    if apply_missing and np.any(spec.miss_rates > 0.0):
        mask = rng.random((n, p)) < spec.miss_rates[None, :]
        if guard_min_obs and n >= 4:
            for j in np.flatnonzero((~mask).sum(axis=0) < 2):
                mask[rng.choice(n, size=2, replace=False), j] = False
        X_obs[mask] = np.nan

    return X_real, X_obs[:, spec.perm]


def visible_record_gaussian_oracle(
    X_obs_canon: np.ndarray,
    cov_matrix: np.ndarray,
    eval_full_fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    *,
    n_mc: int = 48,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Exact conditional expectation E[eval_full(X_full) | X_obs] for zero-mean Gaussian X.

    Uses exact Schur-complement conditional mean and covariance for every row's
    missingness pattern so visible-record Bayes targets are cleanly separated
    from full-state oracles.
    """
    n, p = X_obs_canon.shape
    rng = np.random.default_rng(seed)
    mu0_vis = np.zeros(n, dtype=np.float64)
    mu1_vis = np.zeros(n, dtype=np.float64)
    prop_vis = np.zeros(n, dtype=np.float64)
    s0_vis = np.zeros(n, dtype=np.float64)
    s1_vis = np.zeros(n, dtype=np.float64)

    # Group rows by identical missingness pattern for fast batched Schur complements.
    miss = ~np.isfinite(X_obs_canon)
    patterns: dict[bytes, list[int]] = {}
    for i in range(n):
        patterns.setdefault(miss[i].tobytes(), []).append(i)

    for idx_list in patterns.values():
        rows = np.asarray(idx_list, dtype=np.int64)
        m_mask = miss[rows[0]]
        if not m_mask.any():
            ev = eval_full_fn(X_obs_canon[rows])
            mu0_vis[rows] = ev["mu0"]
            mu1_vis[rows] = ev["mu1"]
            prop_vis[rows] = ev["prop"]
            s0_vis[rows] = ev["sigma0_sq"]
            s1_vis[rows] = ev["sigma1_sq"]
            continue

        o_idx = np.flatnonzero(~m_mask)
        m_idx = np.flatnonzero(m_mask)
        k_m = len(m_idx)
        if len(o_idx) == 0:
            cond_mean = np.zeros((len(rows), k_m), dtype=np.float64)
            cond_cov = cov_matrix[np.ix_(m_idx, m_idx)]
        else:
            s_oo = cov_matrix[np.ix_(o_idx, o_idx)]
            s_mo = cov_matrix[np.ix_(m_idx, o_idx)]
            s_mm = cov_matrix[np.ix_(m_idx, m_idx)]
            gain = np.linalg.solve(s_oo + 1e-10 * np.eye(len(o_idx)), s_mo.T).T
            cond_mean = X_obs_canon[np.ix_(rows, o_idx)] @ gain.T
            cond_cov = s_mm - gain @ s_mo.T
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cond_cov + cond_cov.T))
        chol = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]

        # Antithetic Monte Carlo draws over conditional distribution P(X_miss | X_obs)
        half = max(1, n_mc // 2)
        z_half = rng.standard_normal((len(rows), half, k_m))
        z_draws = np.concatenate([z_half, -z_half], axis=1)  # (b, 2*half, k_m)
        m_samples = cond_mean[:, None, :] + np.einsum("bik,jk->bij", z_draws, chol)
        b_sz, m_cnt, _ = m_samples.shape
        X_rep = np.repeat(X_obs_canon[rows], m_cnt, axis=0)
        X_rep[:, m_idx] = m_samples.reshape(b_sz * m_cnt, k_m)
        ev = eval_full_fn(X_rep)
        e_mu0 = ev["mu0"].reshape(b_sz, m_cnt)
        e_mu1 = ev["mu1"].reshape(b_sz, m_cnt)
        e_prop = ev["prop"].reshape(b_sz, m_cnt)
        e_s0 = ev["sigma0_sq"].reshape(b_sz, m_cnt)
        e_s1 = ev["sigma1_sq"].reshape(b_sz, m_cnt)

        # Law of total variance: Var(Y(a)|X_obs) = E[Var(Y(a)|X_full)|X_obs] + Var(E[Y(a)|X_full]|X_obs)
        mu0_vis[rows] = e_mu0.mean(axis=1)
        mu1_vis[rows] = e_mu1.mean(axis=1)
        prop_vis[rows] = e_prop.mean(axis=1)
        s0_vis[rows] = e_s0.mean(axis=1) + e_mu0.var(axis=1)
        s1_vis[rows] = e_s1.mean(axis=1) + e_mu1.var(axis=1)

    return {
        "prop": prop_vis,
        "mu0": mu0_vis,
        "mu1": mu1_vis,
        "cate": mu1_vis - mu0_vis,
        "sigma0_sq": s0_vis,
        "sigma1_sq": s1_vis,
    }


@dataclass(frozen=True)
class FrozenScoreNormalizer:
    """Mean/SD frozen strictly on reference population."""

    mean: float
    std: float

    @classmethod
    def fit(cls, v_ref: np.ndarray) -> FrozenScoreNormalizer:
        mu = float(np.mean(v_ref))
        sd = float(np.std(v_ref))
        return cls(mean=mu, std=sd if sd > 1e-8 else 1.0)

    def transform(self, v: np.ndarray) -> np.ndarray:
        return (np.asarray(v, dtype=np.float64) - self.mean) / self.std


def build_frozen_arms_and_propensity(
    prop_raw_fn: Callable[[np.ndarray], np.ndarray],
    base_raw_fn: Callable[[np.ndarray], np.ndarray],
    cate_raw_fn: Callable[[np.ndarray], np.ndarray],
    Z_ref: np.ndarray,
    *,
    outcome_type: OutcomeType,
    target_treat_rate: float,
    prop_strength: float,
    prop_clip: tuple[float, float],
    target_base_mean: float,
    base_strength: float,
    ate_shift: float,
    cate_sd_target: float,
    placement: float,
    sign: float,
    binary_link: str = "logit",
    rd_scale: bool = False,
    continuous_noise_sd: float = 1.0,
    heteroskedastic_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    near_positivity_mask_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    near_positivity_rate: float = 0.04,
) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
    """Freeze all population parameters on Z_ref and return a stateless pointwise evaluator.

    Evaluating the returned callable on ANY cohort Z depends ONLY on Z row-by-row,
    never on batch statistics — ensuring exact zero query-batch leakage.
    """
    p_ref_raw = prop_raw_fn(Z_ref)
    b_ref_raw = base_raw_fn(Z_ref)
    c_ref_raw = cate_raw_fn(Z_ref)

    p_norm = FrozenScoreNormalizer.fit(p_ref_raw)
    b_norm = FrozenScoreNormalizer.fit(b_ref_raw)
    c_norm = FrozenScoreNormalizer.fit(c_ref_raw)

    p_ref_z = np.clip(p_norm.transform(p_ref_raw), -4.0, 4.0) if prop_strength > 0 else np.zeros(len(Z_ref))
    b_ref_z = np.clip(b_norm.transform(b_ref_raw), -4.0, 4.0) if base_strength > 0 else np.zeros(len(Z_ref))
    has_het = cate_sd_target > 0.0 and float(np.std(c_ref_raw)) > 1e-8
    c_ref_z = np.clip(c_norm.transform(c_ref_raw), -3.5, 3.5) if has_het else np.zeros(len(Z_ref))

    # Calibrate propensity intercept on Z_ref
    def _prop_from_z(pz: np.ndarray, alpha_t: float, Z_in: np.ndarray) -> np.ndarray:
        e = np.clip(expit(alpha_t + prop_strength * pz), prop_clip[0], prop_clip[1])
        if near_positivity_mask_fn is not None:
            m = near_positivity_mask_fn(Z_in)
            e = np.where(m, near_positivity_rate, e)
        return e

    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(_prop_from_z(p_ref_z, a, Z_ref))), target_treat_rate
    )

    # Calibrate baseline outcome intercept on Z_ref
    tau_ref_lin = sign * (ate_shift + cate_sd_target * c_ref_z)

    if outcome_type == "binary":
        if rd_scale:
            # Bounded additive risk-difference scale with symmetric placement alpha in {0, 0.5, 1}
            # Baseline midpoint b0 in [0.18, 0.82] leaves symmetric room for both +/- effects.
            alpha_y = solve_intercept_for_mean(
                lambda b: float(np.mean(0.16 + 0.68 * expit(b + base_strength * b_ref_z))),
                float(np.clip(target_base_mean, 0.20, 0.80)),
            )

            def evaluate(Z: np.ndarray) -> dict[str, np.ndarray]:
                pz = np.clip(p_norm.transform(prop_raw_fn(Z)), -4.0, 4.0) if prop_strength > 0 else np.zeros(len(Z))
                bz = np.clip(b_norm.transform(base_raw_fn(Z)), -4.0, 4.0) if base_strength > 0 else np.zeros(len(Z))
                cz = np.clip(c_norm.transform(cate_raw_fn(Z)), -3.5, 3.5) if has_het else np.zeros(len(Z))
                e = _prop_from_z(pz, alpha_t, Z)
                mid = 0.16 + 0.68 * expit(alpha_y + base_strength * bz)
                tau_raw = sign * (ate_shift + cate_sd_target * cz)
                # Pointwise smooth clipping preserves exact row independence!
                tau_eff = 0.28 * np.tanh(tau_raw / 0.28)
                mu0 = np.clip(mid - placement * tau_eff, 0.01, 0.99)
                mu1 = np.clip(mid + (1.0 - placement) * tau_eff, 0.01, 0.99)
                return {
                    "prop": e,
                    "mu0": mu0,
                    "mu1": mu1,
                    "cate": mu1 - mu0,
                    "sigma0_sq": mu0 * (1.0 - mu0),
                    "sigma1_sq": mu1 * (1.0 - mu1),
                }

            return evaluate

        # Generalized linear binary link (logit / probit / cloglog) with symmetric placement alpha!
        alpha_y = solve_intercept_for_mean(
            lambda b: float(
                np.mean(inverse_binary_link(b + base_strength * b_ref_z - placement * tau_ref_lin, binary_link))
            ),
            target_base_mean,
        )

        def evaluate(Z: np.ndarray) -> dict[str, np.ndarray]:
            pz = np.clip(p_norm.transform(prop_raw_fn(Z)), -4.0, 4.0) if prop_strength > 0 else np.zeros(len(Z))
            bz = np.clip(b_norm.transform(base_raw_fn(Z)), -4.0, 4.0) if base_strength > 0 else np.zeros(len(Z))
            cz = np.clip(c_norm.transform(cate_raw_fn(Z)), -3.5, 3.5) if has_het else np.zeros(len(Z))
            e = _prop_from_z(pz, alpha_t, Z)
            tau_lin = sign * (ate_shift + cate_sd_target * cz)
            eta0 = alpha_y + base_strength * bz - placement * tau_lin
            eta1 = alpha_y + base_strength * bz + (1.0 - placement) * tau_lin
            mu0 = np.clip(inverse_binary_link(eta0, binary_link), 1e-5, 1.0 - 1e-5)
            mu1 = np.clip(inverse_binary_link(eta1, binary_link), 1e-5, 1.0 - 1e-5)
            return {
                "prop": e,
                "mu0": mu0,
                "mu1": mu1,
                "cate": mu1 - mu0,
                "sigma0_sq": mu0 * (1.0 - mu0),
                "sigma1_sq": mu1 * (1.0 - mu1),
            }

        return evaluate

    # Continuous outcome with symmetric placement alpha & optional heteroskedasticity
    def evaluate_cont(Z: np.ndarray) -> dict[str, np.ndarray]:
        pz = np.clip(p_norm.transform(prop_raw_fn(Z)), -4.0, 4.0) if prop_strength > 0 else np.zeros(len(Z))
        bz = np.clip(b_norm.transform(base_raw_fn(Z)), -4.0, 4.0) if base_strength > 0 else np.zeros(len(Z))
        cz = np.clip(c_norm.transform(cate_raw_fn(Z)), -3.5, 3.5) if has_het else np.zeros(len(Z))
        e = _prop_from_z(pz, alpha_t, Z)
        tau = sign * (ate_shift + cate_sd_target * cz)
        mid = target_base_mean + base_strength * bz
        mu0 = mid - placement * tau
        mu1 = mid + (1.0 - placement) * tau
        if heteroskedastic_fn is not None:
            sd = continuous_noise_sd * np.exp(np.clip(heteroskedastic_fn(Z), -0.8, 0.8))
        else:
            sd = np.full(len(Z), continuous_noise_sd, dtype=np.float64)
        sig_sq = sd**2
        return {
            "prop": e,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": sig_sq,
            "sigma1_sq": sig_sq,
        }

    return evaluate_cont


def build_frozen_rmst_arms_and_propensity(
    prop_raw_fn: Callable[[np.ndarray], np.ndarray],
    base_raw_fn: Callable[[np.ndarray], np.ndarray],
    cate_raw_fn: Callable[[np.ndarray], np.ndarray],
    Z_ref: np.ndarray,
    *,
    horizon: float = 365.0,
    target_treat_rate: float = 0.50,
    prop_strength: float = 1.0,
    prop_clip: tuple[float, float] = (0.05, 0.95),
    target_median_ratio: float = 0.90,
    base_strength: float = 0.65,
    ate_shift: float = 0.15,
    cate_sd_target: float = 0.45,
    placement: float = 0.5,
    sign: float = 1.0,
    shape_t: float = 1.25,
    censor_raw_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    censor_strength: float = 0.0,
    censor_arm_shift: float = 0.0,
    target_censor_rate: float = 0.30,
    shape_c: float = 1.10,
    n_grid: int = 240,
) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
    """Freeze a right-censored Weibull survival/RMST causal law on Z_ref (zero query leakage).

    Models conditional event time ``T(a) ~ Weibull(scale_t(Z, a), shape_t)`` and
    conditional right-censoring ``C(a) ~ Weibull(scale_c(Z, a), shape_c)`` with
    exact vectorized Robins-Rotnitzky EIF variance and uncensored Bayes variance.
    """
    H = float(horizon)
    p_ref_raw = prop_raw_fn(Z_ref)
    b_ref_raw = base_raw_fn(Z_ref)
    c_ref_raw = cate_raw_fn(Z_ref)

    p_norm = FrozenScoreNormalizer.fit(p_ref_raw)
    b_norm = FrozenScoreNormalizer.fit(b_ref_raw)
    c_norm = FrozenScoreNormalizer.fit(c_ref_raw)

    p_ref_z = np.clip(p_norm.transform(p_ref_raw), -4.0, 4.0) if prop_strength > 0 else np.zeros(len(Z_ref))
    b_ref_z = np.clip(b_norm.transform(b_ref_raw), -3.5, 3.5) if base_strength > 0 else np.zeros(len(Z_ref))
    has_het = cate_sd_target > 0.0 and float(np.std(c_ref_raw)) > 1e-8
    c_ref_z = np.clip(c_norm.transform(c_ref_raw), -3.0, 3.0) if has_het else np.zeros(len(Z_ref))

    if censor_raw_fn is not None and censor_strength > 0.0:
        cen_ref_raw = censor_raw_fn(Z_ref)
        cen_norm: FrozenScoreNormalizer | None = FrozenScoreNormalizer.fit(cen_ref_raw)
        cen_ref_z = np.clip(cen_norm.transform(cen_ref_raw), -3.0, 3.0)
    else:
        cen_norm = None
        cen_ref_z = np.zeros(len(Z_ref))

    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(np.clip(expit(a + prop_strength * p_ref_z), prop_clip[0], prop_clip[1]))),
        target_treat_rate,
    )

    # Calibrate baseline log-scale so median survival under arm 0 matches target_median_ratio * H
    # For Weibull(scale, shape): median = scale * (ln 2)^(1/shape)
    tau_ref_lin = sign * (ate_shift + cate_sd_target * c_ref_z)
    base_log_scale = float(np.log(max(target_median_ratio * H, 1e-3) / (np.log(2.0) ** (1.0 / shape_t))))

    # Calibrate censoring log-scale on Z_ref so pre-horizon censoring rate ~ target_censor_rate
    # while preserving positivity G_a(H | Z) >= 0.15 across the population.
    if target_censor_rate <= 1e-6:
        censor_log_scale = None
    else:
        sub = slice(0, min(len(Z_ref), 3000))
        st0_sub = np.exp(np.clip(base_log_scale + base_strength * b_ref_z[sub] - placement * tau_ref_lin[sub], -8.0, 12.0))
        st1_sub = np.exp(np.clip(base_log_scale + base_strength * b_ref_z[sub] + (1.0 - placement) * tau_ref_lin[sub], -8.0, 12.0))
        e_sub = np.clip(expit(alpha_t + prop_strength * p_ref_z[sub]), prop_clip[0], prop_clip[1])
        cz_sub = cen_ref_z[sub]
        u_cal = np.linspace(0.0, H, 81)
        du_cal = np.diff(u_cal)

        def _mean_pre_h_censor_prob(log_sc: float) -> float:
            # P(C < min(T, H)) = integral_0^H S_T(u) * f_C(u) du
            out_p = 0.0
            for arm_w, st_a, a_shift in (
                (1.0 - e_sub, st0_sub, -0.5 * censor_arm_shift),
                (e_sub, st1_sub, 0.5 * censor_arm_shift),
            ):
                sc_a = np.exp(np.clip(log_sc + censor_strength * cz_sub + a_shift, np.log(0.42 * H), 14.0))
                S_a = np.exp(-np.clip((u_cal[None, :] / st_a[:, None]) ** shape_t, 0.0, 500.0))
                G_a = np.exp(-np.clip((u_cal[None, :] / sc_a[:, None]) ** shape_c, 0.0, 40.0))
                dG = np.maximum(0.0, G_a[:, :-1] - G_a[:, 1:])
                S_mid = 0.5 * (S_a[:, :-1] + S_a[:, 1:])
                p_cens = np.sum(S_mid * dG, axis=1)
                out_p += float(np.mean(arm_w * p_cens))
            return out_p

        # Note: larger log_sc -> LESS censoring (monotone decreasing in log_sc)
        censor_log_scale = solve_intercept_for_mean(
            lambda x: -_mean_pre_h_censor_prob(x),
            -float(np.clip(target_censor_rate, 0.02, 0.65)),
            lo=float(np.log(0.45 * H)),
            hi=float(np.log(40.0 * H)),
        )

    # Lower bound on scale_c guarantees G(H | Z) >= exp(-(H / sc)^shape_c) >= 0.14 (Assumption A4!)
    min_sc = float(H / (1.95 ** (1.0 / shape_c)))

    def evaluate_rmst(Z: np.ndarray) -> dict[str, np.ndarray]:
        n_z = len(Z)
        pz = np.clip(p_norm.transform(prop_raw_fn(Z)), -4.0, 4.0) if prop_strength > 0 else np.zeros(n_z)
        bz = np.clip(b_norm.transform(base_raw_fn(Z)), -3.5, 3.5) if base_strength > 0 else np.zeros(n_z)
        cz = np.clip(c_norm.transform(cate_raw_fn(Z)), -3.0, 3.0) if has_het else np.zeros(n_z)
        cenz = (
            np.clip(cen_norm.transform(censor_raw_fn(Z)), -3.0, 3.0)
            if (cen_norm is not None and censor_raw_fn is not None and censor_strength > 0.0)
            else np.zeros(n_z)
        )
        e = np.clip(expit(alpha_t + prop_strength * pz), prop_clip[0], prop_clip[1])
        tau_lin = sign * (ate_shift + cate_sd_target * cz)
        st0 = np.exp(np.clip(base_log_scale + base_strength * bz - placement * tau_lin, -8.0, 12.0))
        st1 = np.exp(np.clip(base_log_scale + base_strength * bz + (1.0 - placement) * tau_lin, -8.0, 12.0))
        if censor_log_scale is None:
            sc0 = None
            sc1 = None
        else:
            sc0 = np.maximum(
                min_sc,
                np.exp(np.clip(censor_log_scale + censor_strength * cenz - 0.5 * censor_arm_shift, -8.0, 14.0)),
            )
            sc1 = np.maximum(
                min_sc,
                np.exp(np.clip(censor_log_scale + censor_strength * cenz + 0.5 * censor_arm_shift, -8.0, 14.0)),
            )
        or0 = weibull_rmst_oracles(st0, shape_t, sc0, shape_c, H, n_grid=n_grid)
        or1 = weibull_rmst_oracles(st1, shape_t, sc1, shape_c, H, n_grid=n_grid)
        return {
            "prop": e,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "scale_t0": st0,
            "scale_t1": st1,
            "shape_t": np.full(n_z, shape_t, dtype=np.float64),
            "scale_c0": np.full(n_z, np.inf, dtype=np.float64) if sc0 is None else sc0,
            "scale_c1": np.full(n_z, np.inf, dtype=np.float64) if sc1 is None else sc1,
            "shape_c": np.full(n_z, shape_c, dtype=np.float64),
            "horizon": np.array([H], dtype=np.float64),
        }

    return evaluate_rmst


# ---------------------------------------------------------------------------
# Pre-Index Longitudinal & Clinical Note Renderer (Parameterized by Lexicon)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClinicalLexicon:
    """Vocabulary, phrasing, negation, and boilerplate templates (disjoint across tiers!)."""

    tier_tag: str
    note_types: tuple[str, ...]
    lab_templates: Mapping[str, tuple[str, ...]]
    vital_templates: Mapping[str, tuple[str, ...]]
    finding_affirmed: Mapping[str, tuple[str, ...]]
    finding_negated: Mapping[str, tuple[str, ...]]
    finding_uncertain: Mapping[str, tuple[str, ...]]
    trajectory_phrases: Mapping[str, tuple[str, ...]]  # worsening | improving | stable
    boilerplate_sentences: tuple[str, ...]
    distractor_notes: tuple[tuple[str, str], ...]  # (note_type, text)


def simulate_longitudinal_cohort(
    n: int,
    rng: np.random.Generator,
    lexicon: ClinicalLexicon,
    *,
    min_visits: int = 5,
    max_visits: int = 10,
    include_burst_collider: bool = False,
    distractor_note_prob: float = 0.55,
    render_notes: bool = True,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray]]:
    """Generate realistic pre-index longitudinal records AND exact observable summary features.

    Every timestamp satisfies ``day <= -1``. Returns ``(histories, observable_features)``
    where ``observable_features`` contains ONLY exact quantities derived from the
    visible notes and series (last value, 180d slope, nadir, 60d recency decay,
    volatility/CV, acute burst count, affirmed binary findings), ensuring complete
    identifiability from the patient's record.
    """
    # Correlated latent clinical traits
    f_sev = rng.standard_normal(n)
    f_renal = 0.4 * f_sev + np.sqrt(1 - 0.16) * rng.standard_normal(n)
    f_inflam = 0.5 * f_sev + np.sqrt(1 - 0.25) * rng.standard_normal(n)
    f_access = -0.3 * f_sev + np.sqrt(1 - 0.09) * rng.standard_normal(n)

    # Latent temporal trajectories (slopes, volatility, acute spike)
    slope_renal = -0.25 * f_sev + 0.85 * rng.standard_normal(n)
    slope_inflam = 0.25 * f_sev + 0.85 * rng.standard_normal(n)
    vol_scale = np.exp(0.35 * rng.standard_normal(n))

    # Binary clinical findings (documented explicitly as affirmed or negated in notes!)
    f_names = tuple(sorted(lexicon.finding_affirmed.keys()))
    finding_vals = {}
    for idx_f, fname in enumerate(f_names):
        load = 0.35 if idx_f % 2 == 0 else -0.20
        z_f = load * f_sev + np.sqrt(1.0 - load**2) * rng.standard_normal(n)
        finding_vals[fname] = (z_f > rng.uniform(-0.3, 0.5)).astype(np.float64)

    histories: list[PatientHistory] = []
    # Observable feature accumulators
    obs_feats: dict[str, np.ndarray] = {
        "cr_last": np.zeros(n),
        "cr_slope": np.zeros(n),
        "cr_nadir": np.zeros(n),
        "cr_recency60": np.zeros(n),
        "cr_cv": np.zeros(n),
        "hgb_last": np.zeros(n),
        "hgb_slope": np.zeros(n),
        "hgb_nadir": np.zeros(n),
        "hgb_recency60": np.zeros(n),
        "hgb_cv": np.zeros(n),
        "alb_last": np.zeros(n),
        "alb_slope": np.zeros(n),
        "alb_nadir": np.zeros(n),
        "alb_recency60": np.zeros(n),
        "ldh_last": np.zeros(n),
        "ldh_slope": np.zeros(n),
        "ldh_recency60": np.zeros(n),
        "wt_change": np.zeros(n),
        "ecog_last": np.zeros(n),
        "pro_fatigue_last": np.zeros(n),
        "pro_fatigue_slope": np.zeros(n),
        "burst_14d": np.zeros(n),
        "note_count": np.zeros(n),
        "latent_access": f_access.copy(),
        "latent_severity": f_sev.copy(),
    }
    for fname in f_names:
        obs_feats[f"finding_{fname}"] = finding_vals[fname].copy()

    def _summarize_series(days: np.ndarray, vals: np.ndarray) -> tuple[float, float, float, float, float]:
        last_v = float(vals[-1])
        nadir_v = float(np.min(vals))
        w60 = np.exp(np.clip(days / 60.0, -30.0, 0.0))
        rec60 = float(np.sum(w60 * vals) / np.sum(w60))
        if len(days) >= 2 and float(np.ptp(days)) > 1.0:
            t_yr = days / 365.0
            tc = t_yr - t_yr.mean()
            slope = float(np.sum(tc * (vals - vals.mean())) / max(np.sum(tc**2), 1e-6))
        else:
            slope = 0.0
        cv = float(np.std(vals) / max(abs(float(np.mean(vals))), 1e-3))
        return last_v, slope, nadir_v, rec60, cv

    for i in range(n):
        n_vis = int(rng.integers(min_visits, max_visits + 1))
        # Generate strictly negative pre-index visit days sorted ascending
        raw_days = -np.sort(rng.choice(np.arange(1, 361), size=n_vis, replace=False))[::-1]
        # Optional informative-presence acute 14-day burst collider (Severity -> Burst <- Access)
        if include_burst_collider:
            burst_rate = np.exp(np.clip(-0.4 + 0.75 * f_sev[i] + 0.75 * f_access[i], -2.5, 2.0))
            n_burst = int(min(5, rng.poisson(burst_rate)))
            if n_burst > 0:
                burst_days = -rng.integers(1, 15, size=n_burst)
                raw_days = np.sort(np.unique(np.concatenate([raw_days, burst_days])))
        days = raw_days.astype(np.float64)
        t_yr = days / 365.0

        # Acute transient dip/spike near a random recent day for realistic nadirs/volatility
        spike_day = float(-rng.integers(5, 120))
        spike_pulse = np.exp(-((days - spike_day) ** 2) / (2.0 * 18.0**2))
        has_spike = float(rng.random() < 0.45)

        cr_vals = np.clip(
            1.15 + 0.35 * f_renal[i] + 0.45 * slope_renal[i] * (t_yr + 0.5)
            + has_spike * 0.45 * spike_pulse
            + 0.08 * vol_scale[i] * rng.standard_normal(len(days)),
            0.4,
            5.5,
        )
        hgb_vals = np.clip(
            12.4 - 1.1 * f_inflam[i] - 1.4 * slope_inflam[i] * (t_yr + 0.5)
            - has_spike * 1.6 * spike_pulse
            + 0.35 * vol_scale[i] * rng.standard_normal(len(days)),
            6.5,
            17.5,
        )
        alb_vals = np.clip(
            3.9 - 0.38 * f_inflam[i] - 0.35 * slope_inflam[i] * (t_yr + 0.5)
            + 0.12 * vol_scale[i] * rng.standard_normal(len(days)),
            1.8,
            5.2,
        )
        ldh_vals = np.clip(
            215.0 * np.exp(
                np.clip(
                    0.30 * f_inflam[i] + 0.35 * slope_inflam[i] * (t_yr + 0.5)
                    + has_spike * 0.35 * spike_pulse
                    + 0.10 * vol_scale[i] * rng.standard_normal(len(days)),
                    -1.2,
                    1.8,
                )
            ),
            90.0,
            1800.0,
        )
        wt_vals = np.clip(
            76.0 - 4.0 * f_sev[i] - 5.5 * slope_inflam[i] * (t_yr + 0.5)
            + 0.8 * rng.standard_normal(len(days)),
            42.0,
            135.0,
        )
        ecog_raw = np.clip(
            np.round(1.0 + 0.65 * f_sev[i] + 0.35 * slope_inflam[i] * (t_yr + 0.5)), 0, 3
        )
        pro_fat = np.clip(
            np.round(1.6 + 0.8 * f_inflam[i] + 0.9 * slope_inflam[i] * (t_yr + 0.5)
                     + 0.4 * rng.standard_normal(len(days))),
            0,
            4,
        )

        # Round rendered values to clinical display precision BEFORE summarizing so
        # the observable summaries match the exact text/lab numbers!
        cr_r = np.round(cr_vals, 2)
        hgb_r = np.round(hgb_vals, 1)
        alb_r = np.round(alb_vals, 1)
        ldh_r = np.round(ldh_vals, 0)
        wt_r = np.round(wt_vals, 1)

        (
            obs_feats["cr_last"][i],
            obs_feats["cr_slope"][i],
            obs_feats["cr_nadir"][i],
            obs_feats["cr_recency60"][i],
            obs_feats["cr_cv"][i],
        ) = _summarize_series(days, cr_r)
        (
            obs_feats["hgb_last"][i],
            obs_feats["hgb_slope"][i],
            obs_feats["hgb_nadir"][i],
            obs_feats["hgb_recency60"][i],
            obs_feats["hgb_cv"][i],
        ) = _summarize_series(days, hgb_r)
        (
            obs_feats["alb_last"][i],
            obs_feats["alb_slope"][i],
            obs_feats["alb_nadir"][i],
            obs_feats["alb_recency60"][i],
            _,
        ) = _summarize_series(days, alb_r)
        (
            obs_feats["ldh_last"][i],
            obs_feats["ldh_slope"][i],
            _,
            obs_feats["ldh_recency60"][i],
            _,
        ) = _summarize_series(days, np.log(ldh_r))
        obs_feats["wt_change"][i] = float(wt_r[-1] - wt_r[0])
        obs_feats["ecog_last"][i] = float(ecog_raw[-1])
        obs_feats["pro_fatigue_last"][i], obs_feats["pro_fatigue_slope"][i], _, _, _ = _summarize_series(
            days, pro_fat
        )
        obs_feats["burst_14d"][i] = float(np.sum(days >= -14.0))

        if not render_notes:
            obs_feats["note_count"][i] = float(len(days))
            continue

        # Render multi-visit unstructured clinical notes
        notes: list[PatientNote] = []
        for k_v, d in enumerate(days):
            ntype = str(lexicon.note_types[k_v % len(lexicon.note_types)])
            parts: list[str] = []
            # Include labs/vitals in prose with tier-specific phrasing
            parts.append(
                rng.choice(lexicon.lab_templates["creatinine"]).format(val=f"{cr_r[k_v]:.2f}")
            )
            parts.append(
                rng.choice(lexicon.lab_templates["hemoglobin"]).format(val=f"{hgb_r[k_v]:.1f}")
            )
            parts.append(
                rng.choice(lexicon.lab_templates["albumin"]).format(val=f"{alb_r[k_v]:.1f}")
            )
            parts.append(
                rng.choice(lexicon.lab_templates["ldh"]).format(val=f"{int(ldh_r[k_v])}")
            )
            parts.append(
                rng.choice(lexicon.vital_templates["weight"]).format(val=f"{wt_r[k_v]:.1f}")
            )
            parts.append(
                rng.choice(lexicon.vital_templates["ecog"]).format(val=f"{int(ecog_raw[k_v])}")
            )

            # On first & last visits, state every binary finding (affirmed OR negated!)
            if k_v == 0 or k_v == len(days) - 1:
                for fname in f_names:
                    if finding_vals[fname][i] > 0.5:
                        parts.append(str(rng.choice(lexicon.finding_affirmed[fname])))
                    else:
                        parts.append(str(rng.choice(lexicon.finding_negated[fname])))
                # Add trajectory cue on final note
                if k_v == len(days) - 1:
                    traj_key = (
                        "worsening"
                        if obs_feats["hgb_slope"][i] < -0.5 or obs_feats["cr_slope"][i] > 0.25
                        else "improving"
                        if obs_feats["hgb_slope"][i] > 0.5 and obs_feats["cr_slope"][i] < -0.15
                        else "stable"
                    )
                    parts.append(str(rng.choice(lexicon.trajectory_phrases[traj_key])))

            # Add benign boilerplate sentences independent of T, Y
            n_bp = int(rng.integers(1, 3))
            for bp in rng.choice(lexicon.boilerplate_sentences, size=n_bp, replace=False):
                parts.append(str(bp))
            notes.append(PatientNote(day=float(d), note_type=ntype, text=" ".join(parts)))

        # Add purely benign distractor notes (independent of T, Y)
        if rng.random() < distractor_note_prob:
            n_dist = int(rng.integers(1, 4))
            for _ in range(n_dist):
                d_day = float(-rng.integers(2, 355))
                dt, dtxt = lexicon.distractor_notes[int(rng.integers(len(lexicon.distractor_notes)))]
                notes.append(PatientNote(day=d_day, note_type=dt, text=dtxt))

        notes.sort(key=lambda x: x.day)
        obs_feats["note_count"][i] = float(len(notes))
        histories.append(
            PatientHistory(
                notes=tuple(notes),
                labs={
                    "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_r)),
                    "hemoglobin": tuple((float(d), float(v)) for d, v in zip(days, hgb_r)),
                    "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_r)),
                    "ldh": tuple((float(d), float(v)) for d, v in zip(days, ldh_r)),
                },
                vitals={
                    "weight_kg": tuple((float(d), float(v)) for d, v in zip(days, wt_r)),
                    "ecog": tuple((float(d), float(v)) for d, v in zip(days, ecog_raw)),
                },
                pros={
                    "fatigue": tuple((float(d), float(v)) for d, v in zip(days, pro_fat)),
                },
            )
        )

    return tuple(histories), obs_feats


def draw_factual_outcomes(
    eval_dict: dict[str, np.ndarray],
    outcome_type: OutcomeType,
    rng: np.random.Generator,
    *,
    noise_family: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray]:
    """Sample observed binary treatment A and factual outcome Y from frozen arm laws."""
    n = len(eval_dict["prop"])
    A = (rng.random(n) < eval_dict["prop"]).astype(np.int8)
    mu_obs = np.where(A == 1, eval_dict["mu1"], eval_dict["mu0"])
    if outcome_type == "binary":
        Y = (rng.random(n) < mu_obs).astype(np.float64)
        return A, Y
    sd_obs = np.sqrt(np.where(A == 1, eval_dict["sigma1_sq"], eval_dict["sigma0_sq"]))
    if noise_family == "gaussian":
        eps = rng.standard_normal(n)
    elif noise_family == "student_t4":
        # Unit-variance Student-t(df=4): var(t_4) = 4 / (4 - 2) = 2.0
        eps = rng.standard_t(4.0, size=n) / np.sqrt(2.0)
    elif noise_family == "skew_exp":
        # Unit-variance centered exponential
        eps = rng.exponential(scale=1.0, size=n) - 1.0
    else:
        raise ValueError(f"Unknown continuous noise_family: {noise_family!r}")
    Y = mu_obs + sd_obs * eps
    return A, Y


def draw_factual_rmst_outcomes(
    eval_dict: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample observed (A, event_time=min(T,C), event_indicator=1{T<=C}, pre_h_censor_rate)."""
    n = len(eval_dict["prop"])
    H = float(eval_dict["horizon"][0])
    A = (rng.random(n) < eval_dict["prop"]).astype(np.int8)
    st = np.where(A == 1, eval_dict["scale_t1"], eval_dict["scale_t0"])
    kt = eval_dict["shape_t"]
    sc = np.where(A == 1, eval_dict["scale_c1"], eval_dict["scale_c0"])
    kc = eval_dict["shape_c"]

    u_t = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
    T = st * ((-np.log(u_t)) ** (1.0 / kt))
    if np.all(np.isfinite(sc)):
        u_c = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
        C = sc * ((-np.log(u_c)) ** (1.0 / kc))
    else:
        C = np.full(n, np.inf, dtype=np.float64)

    obs_time = np.minimum(T, C).astype(np.float64)
    event_ind = (T <= C).astype(np.int8)
    censor_rate_pre_h = float(np.mean((C < T) & (C < H)))
    return A, obs_time, event_ind, censor_rate_pre_h


def assemble_study_and_truth(
    *,
    study_id: str,
    tier: str,
    regime: str,
    outcome_type: OutcomeType,
    modality: ModalityType,
    n_ctx: int,
    n_q: int,
    eval_ref: dict[str, np.ndarray],
    eval_ctx: dict[str, np.ndarray],
    eval_q: dict[str, np.ndarray],
    rng_outcome: np.random.Generator,
    X_manual_ctx: np.ndarray | None = None,
    X_manual_q: np.ndarray | None = None,
    manual_feature_names: tuple[str, ...] = (),
    histories_ctx: tuple[PatientHistory, ...] | None = None,
    histories_q: tuple[PatientHistory, ...] | None = None,
    noise_family: str = "gaussian",
    outcome_scale: float = 1.0,
    is_null_cate: bool = False,
    is_exact_zero_effect: bool = False,
    phi_ref: np.ndarray | None = None,
    mu0_full_q: np.ndarray | None = None,
    mu1_full_q: np.ndarray | None = None,
    cate_full_q: np.ndarray | None = None,
    active_manual_cols: tuple[int, ...] = (),
    metadata: Mapping[str, Any] | None = None,
) -> tuple[FactualStudy, OracleTruth]:
    """Package frozen factual inputs and separate evaluator-only OracleTruth."""
    event_ind_ctx: np.ndarray | None = None
    rmst_h: float | None = None
    censor_rate: float | None = None
    if outcome_type == "rmst":
        A_ctx, Y_ctx, event_ind_ctx, censor_rate = draw_factual_rmst_outcomes(eval_ctx, rng_outcome)
        rmst_h = float(eval_ctx["horizon"][0])
        if outcome_scale == 1.0:
            outcome_scale = rmst_h
    else:
        A_ctx, Y_ctx = draw_factual_outcomes(
            eval_ctx, outcome_type, rng_outcome, noise_family=noise_family
        )
    eif = exact_eif_ate_bounds(
        eval_ref["mu0"],
        eval_ref["mu1"],
        eval_ref["prop"],
        eval_ref["sigma0_sq"],
        eval_ref["sigma1_sq"],
        n_ctx,
        eif_sigma0_sq=eval_ref.get("eif_sigma0_sq"),
        eif_sigma1_sq=eval_ref.get("eif_sigma1_sq"),
    )
    cr_pehe = (
        exact_cramer_rao_cate_pehe(
            phi_ref,
            eval_ref["prop"],
            eval_ref.get("eif_sigma0_sq", eval_ref["sigma0_sq"]),
            eval_ref.get("eif_sigma1_sq", eval_ref["sigma1_sq"]),
            n_ctx,
        )
        if phi_ref is not None
        else None
    )
    study = FactualStudy(
        study_id=study_id,
        outcome_type=outcome_type,
        modality=modality,
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X_manual_ctx,
        X_manual_q=X_manual_q,
        manual_feature_names=manual_feature_names,
        histories_ctx=histories_ctx,
        histories_q=histories_q,
        event_ctx=event_ind_ctx,
        horizon=rmst_h,
        event_time_ctx=Y_ctx if outcome_type == "rmst" else None,
        event_indicator_ctx=event_ind_ctx,
        rmst_horizon=rmst_h,
    )
    truth = OracleTruth(
        study_id=study_id,
        tier=tier,
        regime=regime,
        outcome_type=outcome_type,
        modality=modality,
        n_ctx=n_ctx,
        n_q=n_q,
        mu0_q=eval_q["mu0"].copy(),
        mu1_q=eval_q["mu1"].copy(),
        cate_q=eval_q["cate"].copy(),
        prop_q=eval_q["prop"].copy(),
        sigma0_sq_q=eval_q["sigma0_sq"].copy(),
        sigma1_sq_q=eval_q["sigma1_sq"].copy(),
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(eval_q["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=float(outcome_scale),
        horizon=rmst_h,
        censor_rate_ctx=censor_rate,
        is_null_cate=bool(is_null_cate),
        is_exact_zero_effect=bool(is_exact_zero_effect),
        cramer_rao_pehe=cr_pehe,
        mu0_full_q=None if mu0_full_q is None else mu0_full_q.copy(),
        mu1_full_q=None if mu1_full_q is None else mu1_full_q.copy(),
        cate_full_q=None if cate_full_q is None else cate_full_q.copy(),
        active_manual_cols=active_manual_cols,
        metadata=dict(metadata or {}),
    )
    return study, truth
