"""Fold-honest arm-specific outcome calibration and link-canonical coherence projection.

Implements the Round 9 two-stage gate-respecting calibration architecture:
- Stage A (``calibrate_arm_predictions``): importance-weighted, strictly fold-local
  arm nuisance calibration across binary, continuous, and RMST outcomes with paired
  inner-CV gating and exact swap / affine / horizon-scale equivariance.
- Stage B (``project_logit_moment_arms`` and ``calibrate_rmst_midpoint_once``):
  link-canonical 1D monotone logit-intercept moment targeting for bounded binary
  and RMST outcomes (zero hard-clipping pileup, exact pointwise and context-marginal
  coherence, exact query-batch independence, exact treatment-swap equivariance).

Strictly zero ``benchmarks`` imports, zero ``np.empty``, zero query leakage.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, logsumexp
from sklearn.isotonic import IsotonicRegression

_MAD_TO_SD = 1.482602218505602
_IQR_TO_SD = 1.3489795003921634
_BIN_EPS = 1e-5
_RMST_EPS = 1e-4
_LOGIT_CLIP = 25.0


@dataclass(frozen=True)
class ArmCalibrationResult:
    """Result of fitting a fold-local arm calibrator on training rows and transforming targets."""

    chosen: str
    transformed: tuple[np.ndarray, ...]
    params: dict[str, Any]
    cv_losses: dict[str, float]
    n_arm: int
    transform_spec: dict[str, Any] | None = None


def _robust_scale_relative(y: np.ndarray) -> tuple[float, float]:
    """Affine-equivariant robust (loc, scale) identical in convention to V3.5 continuous scaling."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 1.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * _MAD_TO_SD
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q75 - q25) / _IQR_TO_SD
    sd = float(np.std(arr))
    scale = max(mad, iqr, sd)
    if not math.isfinite(scale) or scale <= 0.0:
        return med, 1.0
    return med, scale


def _normalize_arm_weights(
    weights: np.ndarray | None,
    n: int,
    *,
    cap_quantile: float | None = None,
) -> tuple[np.ndarray, float]:
    """Normalize positive arm weights to exact mean 1.0 and return ``(w_norm, kish_ess)``."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64), 0.0
    if weights is None:
        return np.ones(n, dtype=np.float64), float(n)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size != n:
        return np.ones(n, dtype=np.float64), float(n)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0)
    if cap_quantile is not None:
        cap = float(np.quantile(w, float(cap_quantile)))
        w = np.minimum(w, max(cap, 1e-12))
    mean_w = float(np.mean(w))
    if not math.isfinite(mean_w) or mean_w <= 1e-12:
        return np.ones(n, dtype=np.float64), float(n)
    wn = w / mean_w
    ess = float((np.sum(wn) ** 2) / max(float(np.sum(wn * wn)), 1e-12))
    return wn, ess


def _stabilize_arm_weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    """Winsorize at training 98th percentile and normalize to exact mean 1.0."""
    wn, _ = _normalize_arm_weights(weights, n, cap_quantile=0.98)
    return wn


def _paired_improvement_z(loss_base: np.ndarray, loss_cand: np.ndarray) -> tuple[float, float]:
    """Return (mean_improvement, paired_z) where positive values mean candidate beats base."""
    diff = np.asarray(loss_base, dtype=np.float64) - np.asarray(loss_cand, dtype=np.float64)
    n = int(diff.size)
    if n < 2 or not np.all(np.isfinite(diff)):
        return 0.0, 0.0
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if sd_d <= 1e-12:
        return mean_d, (float("inf") if mean_d > 1e-12 else (-float("inf") if mean_d < -1e-12 else 0.0))
    se_d = sd_d / math.sqrt(float(n))
    return mean_d, mean_d / max(se_d, 1e-15)


def _paired_improvement_z_mad(
    loss_base: np.ndarray,
    loss_cand: np.ndarray,
    *,
    clip_k: float = 4.5,
) -> tuple[float, float]:
    """Outlier-guarded paired improvement z-statistic for noisy DR/AIPCW pseudo-outcomes.

    Computes raw mean improvement ``mean(loss_base - loss_cand)`` AND symmetric MAD-winsorized
    paired z-statistic (clipping extreme row differences at ``median +/- clip_k * 1.4826 * MAD``).
    Requires BOTH raw mean improvement > 0 and winsorized mean > 0 to return positive z so a
    single heavy-censored AIPCW outlier can neither fabricate a spurious gain nor mask a real one.
    """
    diff = np.asarray(loss_base, dtype=np.float64) - np.asarray(loss_cand, dtype=np.float64)
    n = int(diff.size)
    if n < 2 or not np.all(np.isfinite(diff)):
        return 0.0, 0.0
    mean_raw = float(np.mean(diff))
    med = float(np.median(diff))
    mad_sd = float(np.median(np.abs(diff - med))) * _MAD_TO_SD
    if math.isfinite(mad_sd) and mad_sd > 1e-12:
        lo_c = med - float(clip_k) * mad_sd
        hi_c = med + float(clip_k) * mad_sd
        diff_w = np.clip(diff, lo_c, hi_c)
    else:
        diff_w = diff
    mean_w = float(np.mean(diff_w))
    sd_w = float(np.std(diff_w, ddof=1))
    if sd_w <= 1e-12:
        if mean_raw > 1e-12 and mean_w > 1e-12:
            return mean_raw, float("inf")
        return mean_raw, (-float("inf") if mean_raw < -1e-12 else 0.0)
    z_w = mean_w / max(sd_w / math.sqrt(float(n)), 1e-15)
    if mean_raw <= 0.0 or mean_w <= 0.0:
        return mean_raw, min(0.0, float(z_w))
    return mean_raw, float(z_w)


def _fit_logit_quasi_binomial(
    eta: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    mode: str,
    lam_alpha: float = 1e-4,
    lam_beta: float = 1e-3,
    beta_bounds: tuple[float, float] = (0.35, 3.0),
    alpha_bounds: tuple[float, float] = (-8.0, 8.0),
) -> tuple[float, float, float]:
    """Globally strictly convex weighted logit-link calibration for binary or RMST DR targets.

    Returns ``(alpha, beta, eta_center)`` such that calibrated probability is
    ``expit(alpha + beta * (eta - eta_center))`` for ``mode == "temperature"`` (with
    ``alpha == eta_center``) or ``expit(alpha + beta * eta)`` for ``mode == "platt"``
    (with ``eta_center == 0.0``).
    """
    n = max(int(len(eta)), 1)
    inv_n = 1.0 / float(n)
    if mode == "temperature":
        eta_bar = float(np.sum(w * eta) / max(float(np.sum(w)), 1e-12))
        d_eta = eta - eta_bar
        b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])

        def _grad_t(b: float) -> float:
            th = eta_bar + b * d_eta
            p = expit(th)
            return float(np.sum(w * (p - y) * d_eta)) * inv_n + lam_beta * (b - 1.0)

        # Strictly increasing continuous 1D derivative -> exact global optimum via brentq
        g_lo = _grad_t(b_lo)
        g_hi = _grad_t(b_hi)
        if not (math.isfinite(g_lo) and math.isfinite(g_hi)):
            b_hat = 1.0
        elif g_lo >= 0.0:
            b_hat = b_lo
        elif g_hi <= 0.0:
            b_hat = b_hi
        else:
            b_hat = float(brentq(_grad_t, b_lo, b_hi, xtol=1e-14, rtol=1e-15, maxiter=128))
        return eta_bar, float(np.clip(b_hat, b_lo, b_hi)), eta_bar

    def _obj_p(par: np.ndarray) -> tuple[float, np.ndarray]:
        a_v, b_v = float(par[0]), float(par[1])
        th = a_v + b_v * eta
        p = expit(th)
        r_w = w * (p - y)
        val = (
            float(np.sum(w * (np.logaddexp(0.0, th) - y * th))) * inv_n
            + 0.5 * lam_alpha * a_v * a_v
            + 0.5 * lam_beta * (b_v - 1.0) ** 2
        )
        g_a = float(np.sum(r_w)) * inv_n + lam_alpha * a_v
        g_b = float(np.sum(r_w * eta)) * inv_n + lam_beta * (b_v - 1.0)
        return val, np.array([g_a, g_b], dtype=np.float64)

    x0_p = np.array([0.0, 1.0], dtype=np.float64)
    v0_p = _obj_p(x0_p)[0]
    res = minimize(
        _obj_p,
        x0_p,
        jac=True,
        method="L-BFGS-B",
        bounds=[alpha_bounds, beta_bounds],
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
    )
    if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0_p + 1e-12)):
        a_hat = float(np.clip(res.x[0], alpha_bounds[0], alpha_bounds[1]))
        b_hat = float(np.clip(res.x[1], beta_bounds[0], beta_bounds[1]))
    else:
        a_hat, b_hat = 0.0, 1.0
    return a_hat, b_hat, 0.0


def _fit_beta_calibration_binary(
    p_in: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    lam_alpha: float = 1e-4,
    lam_bmid: float = 1e-3,
    lam_bdiff: float = 2e-3,
    slope_bounds: tuple[float, float] = (0.25, 3.0),
    alpha_bounds: tuple[float, float] = (-8.0, 8.0),
) -> tuple[float, float, float]:
    """Globally strictly convex 2-slope Beta calibration (Kull et al. 2017) for skewed binary probabilities.

    Optimizes ``expit(a + b1 * log(p) - b2 * log(1 - p))`` directly over the box-constrained
    parameters ``(a, b1, b2) in alpha_bounds x [lo_s, hi_s]^2`` with complement-symmetric
    ridge ``0.5*lam_alpha*a^2 + 0.5*lam_bmid*((b1+b2)/2 - 1)^2 + 0.5*lam_bdiff*(b1 - b2)^2``.
    Solving directly over ``(a, b1, b2)`` satisfies exact box KKT optimality (zero post-clipping
    distortion) while preserving exact label-swap equivariance ``(p, y) -> (1 - p, 1 - y)``
    mapping ``(a, b1, b2) -> (-a, b2, b1)``.
    """
    n = max(int(len(y)), 1)
    inv_n = 1.0 / float(n)
    pc = np.clip(np.asarray(p_in, dtype=np.float64), _BIN_EPS, 1.0 - _BIN_EPS)
    lp = np.log(pc)
    lq = np.log1p(-pc)

    def _solve_one(lp_v: np.ndarray, lq_v: np.ndarray, y_v: np.ndarray) -> tuple[float, float, float] | None:
        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            a_v, b1_v, b2_v = float(par[0]), float(par[1]), float(par[2])
            th = a_v + b1_v * lp_v - b2_v * lq_v
            p = expit(th)
            rw = w * (p - y_v)
            b_mid = 0.5 * (b1_v + b2_v)
            b_diff = b1_v - b2_v
            val = (
                float(np.sum(w * (np.logaddexp(0.0, th) - y_v * th))) * inv_n
                + 0.5 * lam_alpha * a_v * a_v
                + 0.5 * lam_bmid * (b_mid - 1.0) ** 2
                + 0.5 * lam_bdiff * b_diff * b_diff
            )
            g_a = float(np.sum(rw)) * inv_n + lam_alpha * a_v
            g_b1 = float(np.sum(rw * lp_v)) * inv_n + 0.5 * lam_bmid * (b_mid - 1.0) + lam_bdiff * b_diff
            g_b2 = -float(np.sum(rw * lq_v)) * inv_n + 0.5 * lam_bmid * (b_mid - 1.0) - lam_bdiff * b_diff
            return val, np.array([g_a, g_b1, g_b2], dtype=np.float64)

        x0 = np.array([0.0, 1.0, 1.0], dtype=np.float64)
        v0 = _obj(x0)[0]
        res = minimize(
            _obj,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 400},
        )
        if np.all(np.isfinite(res.x)):
            x_sol = np.array(
                [
                    float(np.clip(res.x[0], alpha_bounds[0], alpha_bounds[1])),
                    float(np.clip(res.x[1], lo_s, hi_s)),
                    float(np.clip(res.x[2], lo_s, hi_s)),
                ],
                dtype=np.float64,
            )
            v_sol, g_sol = _obj(x_sol)
            pg = np.zeros(3, dtype=np.float64)
            for idx_k, (lo_k, hi_k) in enumerate(bounds):
                if x_sol[idx_k] <= lo_k + 1e-12:
                    pg[idx_k] = min(0.0, float(g_sol[idx_k]))
                elif x_sol[idx_k] >= hi_k - 1e-12:
                    pg[idx_k] = max(0.0, float(g_sol[idx_k]))
                else:
                    pg[idx_k] = float(g_sol[idx_k])
            kkt_ok = bool(np.all(np.isfinite(pg)) and float(np.max(np.abs(pg))) <= 1e-6)
            if math.isfinite(v_sol) and v_sol <= v0 + 1e-12 and kkt_ok:
                return float(x_sol[0]), float(x_sol[1]), float(x_sol[2])
        return None

    lo_s, hi_s = float(slope_bounds[0]), float(slope_bounds[1])
    bounds = [alpha_bounds, (lo_s, hi_s), (lo_s, hi_s)]
    sol_fwd = _solve_one(lp, lq, y)
    sol_rev = _solve_one(lq, lp, 1.0 - y)
    if sol_fwd is not None and sol_rev is not None:
        return (
            0.5 * (sol_fwd[0] - sol_rev[0]),
            0.5 * (sol_fwd[1] + sol_rev[2]),
            0.5 * (sol_fwd[2] + sol_rev[1]),
        )
    if sol_fwd is not None:
        return sol_fwd
    if sol_rev is not None:
        return -sol_rev[0], sol_rev[2], sol_rev[1]
    return 0.0, 1.0, 1.0


def _apply_beta_cal_binary(
    p_in: np.ndarray, a: float, b1: float, b2: float, *, eps: float = _BIN_EPS
) -> np.ndarray:
    arr = np.asarray(p_in, dtype=np.float64)
    if float(eps) > 2e-4:
        pc = np.clip(_smooth_interior_prob(arr, eps=float(eps)), float(eps), 1.0 - float(eps))
    else:
        pc = np.clip(arr, _BIN_EPS, 1.0 - _BIN_EPS)
    th = np.clip(a + b1 * np.log(pc) - b2 * np.log1p(-pc), -_LOGIT_CLIP, _LOGIT_CLIP)
    return np.clip(expit(th), _BIN_EPS, 1.0 - _BIN_EPS)


def _monotone_ispline_basis_from_u(u: np.ndarray) -> np.ndarray:
    """Exact mirror-symmetric 4-basis C^1 quadratic Ramsay I-spline on t(u) = 0.5*(1 + tanh(0.85*u)).

    The 0.85 scaling maps interior knots {1/3, 2/3} directly onto the standard-normal tertiles
    u = +/- 0.41, placing equal density across all spline intervals. Every basis column I_m is C^1
    smooth, non-decreasing on R, takes values in [0, 1], and satisfies exact mirror symmetry
    ``I_m(-u) == 1.0 - I_{3 - m}(u)`` for m in {0, 1, 2, 3}.
    """
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    t = 0.5 * (1.0 + np.tanh(0.85 * np.clip(u_arr, -16.0, 16.0)))
    s = 3.0 * t
    s_rev = 3.0 - s
    out = np.zeros((u_arr.size, 4), dtype=np.float64)
    # I_0: derivative supported on [0, 1/3]
    out[:, 0] = np.where(s < 1.0, 1.0 - (1.0 - np.minimum(s, 1.0)) ** 2, 1.0)
    # I_1: derivative supported on [0, 2/3], symmetric tent peak at 1/3
    out[:, 1] = np.where(
        s <= 1.0,
        0.5 * s * s,
        np.where(s < 2.0, 1.0 - 0.5 * (2.0 - s) ** 2, 1.0),
    )
    # I_2: exact mirror of I_1 (I_2(t) == 1 - I_1(1 - t))
    out[:, 2] = 1.0 - np.where(
        s_rev <= 1.0,
        0.5 * s_rev * s_rev,
        np.where(s_rev < 2.0, 1.0 - 0.5 * (2.0 - s_rev) ** 2, 1.0),
    )
    # I_3: exact mirror of I_0 (I_3(t) == 1 - I_0(1 - t))
    out[:, 3] = np.where(s > 2.0, (np.maximum(s - 2.0, 0.0)) ** 2, 0.0)
    return out


def _apply_monotone_spline_binary(
    p_in: np.ndarray,
    a: float,
    c0: float,
    eta_bar: float,
    s_eta: float,
    i_bars: np.ndarray,
    c_coefs: np.ndarray,
    *,
    eps: float = _BIN_EPS,
    logit_cap: float = _LOGIT_CLIP,
) -> np.ndarray:
    """Apply smooth strictly monotone quadratic Ramsay I-spline log-odds calibrator."""
    arr = np.asarray(p_in, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if float(eps) > 2e-4:
        pc = np.clip(_smooth_interior_prob(arr.reshape(-1), eps=float(eps)), float(eps), 1.0 - float(eps))
    else:
        pc = np.clip(arr.reshape(-1), eps, 1.0 - eps)
    eta = logit(pc)
    se = max(float(s_eta), 1e-6)
    dz = eta - float(eta_bar)
    u = dz / se
    B = _monotone_ispline_basis_from_u(u)
    ib = np.asarray(i_bars, dtype=np.float64).reshape(4)
    cc = np.asarray(c_coefs, dtype=np.float64).reshape(4)
    lin = float(a) + float(c0) * dz + se * ((B - ib[None, :]) @ cc)
    out = np.clip(expit(np.clip(lin, -logit_cap, logit_cap)), eps, 1.0 - eps)
    return out.reshape(arr.shape)


def _projected_newton_box_polish(
    x_init: np.ndarray,
    val_grad_hess: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray]],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    max_iter: int = 10,
) -> np.ndarray:
    """Active-set projected Newton polish driving strictly convex box-constrained optima to ~1e-14."""
    x = np.clip(np.asarray(x_init, dtype=np.float64).copy(), lo, hi)
    for _ in range(max_iter):
        v_cur, g, H = val_grad_hess(x)
        if not (math.isfinite(v_cur) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        # Projected gradient norm check for active-set optimality
        at_lo = (x <= lo + 1e-13) & (g >= 0.0)
        at_hi = (x >= hi - 1e-13) & (g <= 0.0)
        free = ~(at_lo | at_hi)
        if not np.any(free):
            break
        pg_norm = float(np.max(np.abs(g[free])))
        if pg_norm <= 1e-13:
            break
        idx = np.where(free)[0]
        H_ff = H[np.ix_(idx, idx)]
        g_f = g[idx]
        try:
            step_f = np.linalg.solve(H_ff + 1e-12 * np.eye(len(idx), dtype=np.float64), -g_f)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step_f)):
            break
        d_full = np.zeros_like(x)
        d_full[idx] = step_f
        accepted = False
        alpha = 1.0
        for _ in range(12):
            x_try = np.clip(x + alpha * d_full, lo, hi)
            v_try, _, _ = val_grad_hess(x_try)
            if math.isfinite(v_try) and v_try <= v_cur + 1e-15:
                x = x_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return x


def _fit_monotone_spline_binary(
    p_in: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    lam_alpha: float = 1e-4,
    lam_c0: float = 1e-3,
    lam_nl: float = 0.005,
    c0_bounds: tuple[float, float] = (0.15, 2.40),
    c_max: float = 6.0,
    alpha_bounds: tuple[float, float] = (-10.0, 10.0),
) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Globally strictly convex, exact Y <-> 1 - Y equivariant monotone I-spline log-odds calibrator.

    Fits ``expit(a + c0*(eta - eta_bar) + s_eta * sum_m c_m*(I_m(u) - i_bar_m))`` with ``c0 >= c0_lo``,
    ``c_m >= 0`` and quadratic ridge toward linear Platt (``c0 -> 1``, ``c_m -> 0``). Symmetrizes forward
    and label-flipped solutions after active-set Newton polish for exact ``Y <-> 1 - Y`` equivariance.
    """
    n = max(int(len(y)), 1)
    inv_n = 1.0 / float(n)
    pc = np.clip(np.asarray(p_in, dtype=np.float64), _BIN_EPS, 1.0 - _BIN_EPS)
    eta = logit(pc)
    w_sum = max(float(np.sum(w)), 1e-12)
    eta_bar = float(np.sum(w * eta) / w_sum)
    dz = eta - eta_bar
    s_eta = max(math.sqrt(max(float(np.sum(w * dz * dz) / w_sum), 0.0)), 0.25)
    u = dz / s_eta
    B = _monotone_ispline_basis_from_u(u)
    i_bars = (w @ B) / w_sum
    Bc = s_eta * (B - i_bars[None, :])

    lo_vec = np.array([float(alpha_bounds[0]), float(c0_bounds[0]), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hi_vec = np.array([float(alpha_bounds[1]), float(c0_bounds[1]), float(c_max), float(c_max), float(c_max), float(c_max)], dtype=np.float64)
    pen_diag = np.array([lam_alpha, lam_c0, lam_nl, lam_nl, lam_nl, lam_nl], dtype=np.float64)

    def _solve_one(
        dz_v: np.ndarray,
        Bc_v: np.ndarray,
        y_v: np.ndarray,
        eb_v: float,
    ) -> tuple[float, float, np.ndarray] | None:
        X_des = np.column_stack([np.ones(n, dtype=np.float64), dz_v, Bc_v])
        x_prior = np.array([eb_v, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            th = X_des @ par
            p = expit(th)
            rw = w * (p - y_v)
            diff_p = par - x_prior
            val = float(np.sum(w * (np.logaddexp(0.0, th) - y_v * th))) * inv_n + 0.5 * float(np.sum(pen_diag * diff_p * diff_p))
            g = (X_des.T @ rw) * inv_n + pen_diag * diff_p
            return val, g

        def _vgh(par: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            th = X_des @ par
            p = expit(th)
            rw = w * (p - y_v)
            wt = w * p * (1.0 - p)
            diff_p = par - x_prior
            val = float(np.sum(w * (np.logaddexp(0.0, th) - y_v * th))) * inv_n + 0.5 * float(np.sum(pen_diag * diff_p * diff_p))
            g = (X_des.T @ rw) * inv_n + pen_diag * diff_p
            H = (X_des.T * wt[None, :]) @ X_des * inv_n + np.diag(pen_diag)
            return val, g, H

        v0 = _obj(x_prior)[0]
        bounds = [(float(lo_vec[j]), float(hi_vec[j])) for j in range(6)]
        res = minimize(
            _obj,
            x_prior,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 400},
        )
        if np.all(np.isfinite(res.x)):
            x_pol = _projected_newton_box_polish(res.x, _vgh, lo_vec, hi_vec, max_iter=10)
            v_pol = _obj(x_pol)[0]
            if math.isfinite(v_pol) and v_pol <= v0 + 1e-12:
                return float(x_pol[0]), float(x_pol[1]), x_pol[2:6].copy()
        return None

    sol_f = _solve_one(dz, Bc, y, eta_bar)
    sol_r = _solve_one(-dz, -Bc[:, ::-1], 1.0 - y, -eta_bar)
    if sol_f is not None and sol_r is not None:
        a_sym = 0.5 * (sol_f[0] - sol_r[0])
        c0_sym = 0.5 * (sol_f[1] + sol_r[1])
        cc_sym = 0.5 * (sol_f[2] + sol_r[2][::-1])
        return float(a_sym), float(c0_sym), float(eta_bar), float(s_eta), i_bars, cc_sym
    if sol_f is not None:
        return sol_f[0], sol_f[1], float(eta_bar), float(s_eta), i_bars, sol_f[2]
    if sol_r is not None:
        return -sol_r[0], sol_r[1], float(eta_bar), float(s_eta), i_bars, sol_r[2][::-1].copy()
    return float(eta_bar), 1.0, float(eta_bar), float(s_eta), i_bars, np.zeros(4, dtype=np.float64)


def _fit_continuous_mean_debias_eb(
    mu_s: np.ndarray,
    y_s: np.ndarray,
    w: np.ndarray,
) -> float:
    """1-DOF James-Stein weighted residual-mean debiasing shift (exact signed-affine & swap equivariant)."""
    r = np.asarray(y_s, dtype=np.float64) - np.asarray(mu_s, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    w_sum = max(float(np.sum(w_arr)), 1e-12)
    delta = float(np.sum(w_arr * r)) / w_sum
    if not math.isfinite(delta):
        return 0.0
    se2 = float(np.sum((w_arr * w_arr) * ((r - delta) ** 2))) / (w_sum * w_sum)
    se = math.sqrt(max(se2, 0.0))
    if se <= 1e-12:
        return float(delta)
    t2 = (delta / se) ** 2
    w_js = t2 / (t2 + 1.0)
    return float(w_js * delta)


def _fit_logit_intercept_fixed_slope(
    eta: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    beta_fixed: float,
    *,
    lam_alpha: float = 1e-4,
    alpha_bounds: tuple[float, float] = (-8.0, 8.0),
) -> float:
    """Strictly convex 1D logit-intercept solve with fixed slope ``beta_fixed`` via exact brentq."""
    n = max(int(len(eta)), 1)
    inv_n = 1.0 / float(n)
    b_eta = float(beta_fixed) * np.asarray(eta, dtype=np.float64)
    a_lo, a_hi = float(alpha_bounds[0]), float(alpha_bounds[1])

    def _grad(a_v: float) -> float:
        p = expit(np.clip(a_v + b_eta, -_LOGIT_CLIP, _LOGIT_CLIP))
        return float(np.sum(w * (p - y))) * inv_n + lam_alpha * a_v

    g_lo = _grad(a_lo)
    g_hi = _grad(a_hi)
    if not (math.isfinite(g_lo) and math.isfinite(g_hi)):
        return 0.0
    if g_lo >= 0.0:
        return a_lo
    if g_hi <= 0.0:
        return a_hi
    return float(brentq(_grad, a_lo, a_hi, xtol=1e-13, rtol=1e-14, maxiter=128))


def _apply_logit_cal(eta: np.ndarray, alpha: float, beta: float, eta_center: float, eps: float) -> np.ndarray:
    th = np.clip(alpha + beta * (eta - eta_center), -_LOGIT_CLIP, _LOGIT_CLIP)
    return np.clip(expit(th), eps, 1.0 - eps)


def _fit_logit_quasi_binomial_sym_platt(
    eta: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    lam_alpha: float = 1e-4,
    lam_beta: float = 1e-3,
    beta_bounds: tuple[float, float] = (0.45, 2.20),
    alpha_bounds: tuple[float, float] = (-8.0, 8.0),
) -> tuple[float, float, float]:
    """Label-swap-symmetrized Platt logit calibration guaranteeing exact Y <-> 1 - Y equivariance."""
    a_f, b_f, _ = _fit_logit_quasi_binomial(
        eta,
        y,
        w,
        mode="platt",
        lam_alpha=lam_alpha,
        lam_beta=lam_beta,
        beta_bounds=beta_bounds,
        alpha_bounds=alpha_bounds,
    )
    a_r, b_r, _ = _fit_logit_quasi_binomial(
        -eta,
        1.0 - y,
        w,
        mode="platt",
        lam_alpha=lam_alpha,
        lam_beta=lam_beta,
        beta_bounds=beta_bounds,
        alpha_bounds=alpha_bounds,
    )
    return 0.5 * (a_f - a_r), 0.5 * (b_f + b_r), 0.0


def _solve_logodds_simplex_stack(
    L_mat: np.ndarray,
    y_a: np.ndarray,
    w_a: np.ndarray,
    dofs: np.ndarray,
    k_eff: float,
) -> tuple[np.ndarray, float]:
    """Globally strictly convex OOF-penalized Ranjan-Gneiting log-odds simplex stack.

    Minimizes over ``lam in Delta^{M-1}`` on already-cross-validated inner-OOF logits ``L_mat``:
        ``mean(w_a * bern_nll(y_a, expit(L_mat @ lam))) + sum_c (0.05 * d_c / max(k_eff, 25)) * lam_c``
    plus a symmetric ``1e-8 * ||lam - e_id||^2`` tie-breaker for uniqueness.
    Since ``L_mat`` is already out-of-fold, a gentle OOF variance-stabilizing complexity
    penalty avoids double-penalizing degrees of freedom (which previously collapsed valid
    calibrators back to ``identity``) while still anchoring perfectly calibrated arms.
    Exact ``Y <-> 1 - Y`` label-swap invariant because ``(L, y) -> (-L, 1 - y)`` preserves
    both objective value and gradient identically.
    """
    n_a, m_cands = int(L_mat.shape[0]), int(L_mat.shape[1])
    inv_n = 1.0 / float(max(n_a, 1))
    pen = 0.05 * np.asarray(dofs, dtype=np.float64) / max(float(k_eff), 25.0)
    e_id = np.zeros(m_cands, dtype=np.float64)
    e_id[0] = 1.0
    l2_tie = 1e-8

    def _obj(lam: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(L_mat @ lam, -_LOGIT_CLIP, _LOGIT_CLIP)
        p = expit(z)
        diff = lam - e_id
        nll = float(np.sum(w_a * (np.logaddexp(0.0, z) - y_a * z))) * inv_n
        val = nll + float(np.dot(pen, lam)) + 0.5 * l2_tie * float(np.dot(diff, diff))
        grad = (L_mat.T @ (w_a * (p - y_a))) * inv_n + pen + l2_tie * diff
        return val, grad

    best_lam = e_id.copy()
    best_val = _obj(best_lam)[0]
    for j in range(1, m_cands):
        ej = np.zeros(m_cands, dtype=np.float64)
        ej[j] = 1.0
        vj = _obj(ej)[0]
        if math.isfinite(vj) and vj < best_val - 1e-14:
            best_val = vj
            best_lam = ej

    lam0 = np.full(m_cands, 1.0 / float(m_cands), dtype=np.float64)
    res = minimize(
        _obj,
        lam0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m_cands,
        constraints={
            "type": "eq",
            "fun": lambda x: float(np.sum(x) - 1.0),
            "jac": lambda x: np.ones(m_cands, dtype=np.float64),
        },
        options={"ftol": 1e-14, "maxiter": 200},
    )
    if np.all(np.isfinite(res.x)):
        cand = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
        s_c = float(np.sum(cand))
        if s_c > 1e-12:
            cand /= s_c
            vc = _obj(cand)[0]
            if math.isfinite(vc) and vc < best_val:
                best_val = vc
                best_lam = cand
    return best_lam, float(best_val)


def _fit_continuous_affine_wls(
    m_s: np.ndarray,
    y_s: np.ndarray,
    w: np.ndarray,
    *,
    lam_beta: float = 1e-3,
    lam_alpha: float = 0.0,
    beta_bounds: tuple[float, float] = (0.25, 2.5),
) -> tuple[float, float]:
    """Weighted affine recalibration in standardized scale with ridge pull toward slope 1 & intercept 0."""
    w_sum = max(float(np.sum(w)), 1e-12)
    m_bar = float(np.sum(w * m_s) / w_sum)
    y_bar = float(np.sum(w * y_s) / w_sum)
    dm = m_s - m_bar
    dy = y_s - y_bar
    var_m = float(np.sum(w * dm * dm) / w_sum)
    alpha_shrink = 1.0 / (1.0 + max(float(lam_alpha), 0.0))
    if var_m <= 1e-12:
        return y_bar * alpha_shrink, 0.0
    cov_my = float(np.sum(w * dm * dy) / w_sum)
    beta = (cov_my + lam_beta) / (var_m + lam_beta)
    beta = float(np.clip(beta, beta_bounds[0], beta_bounds[1]))
    alpha = (y_bar - beta * m_bar) * alpha_shrink
    return alpha, beta


def _fit_continuous_heteroskedastic_gls_huber(
    m_s: np.ndarray,
    y_s: np.ndarray,
    w: np.ndarray,
    *,
    lam_var: float = 1.0,
    lam_beta: float = 1e-3,
    lam_alpha: float = 0.0,
    huber_k: float = 2.5,
    beta_bounds: tuple[float, float] = (0.25, 2.5),
) -> tuple[float, float]:
    """2-step variance-aware GLS + 1-step Huber slope with pure covariate-shift intercept recentering."""
    n = int(len(m_s))
    w_sum = max(float(np.sum(w)), 1e-12)
    r = y_s - m_s
    med_r = float(np.median(r))
    s_r = max(float(np.median(np.abs(r - med_r))) * _MAD_TO_SD, 1e-3)
    # Step 1: Smooth 2-DOF log-variance regression on [1, clip(m, -4, 4), clip(m, -4, 4)^2]
    mc = np.clip(m_s, -4.0, 4.0)
    D = np.column_stack([np.ones(n, dtype=np.float64), mc, mc * mc])
    t_var = np.log(np.minimum(r * r, (5.0 * s_r) ** 2) + 0.1 * (s_r * s_r))
    sw = np.sqrt(w)
    Dw = D * sw[:, None]
    tw = t_var * sw
    G = Dw.T @ Dw + np.diag(np.array([1e-8, lam_var * float(n) / 50.0, lam_var * float(n) / 50.0], dtype=np.float64))
    try:
        theta_v = np.linalg.solve(G, Dw.T @ tw)
    except np.linalg.LinAlgError:
        theta_v = np.array([float(np.mean(t_var)), 0.0, 0.0], dtype=np.float64)
    if not np.all(np.isfinite(theta_v)):
        theta_v = np.array([float(np.mean(t_var)), 0.0, 0.0], dtype=np.float64)
    ell = np.clip(D @ theta_v, -12.0, 12.0)
    v_raw = np.exp(ell)
    v_bar = max(float(np.mean(v_raw)), 1e-12)
    v_hat = np.clip(v_raw, 0.25 * v_bar, 4.0 * v_bar)

    # Step 2: Combined GLS + 1-step Huber weights for slope estimation
    t_rob = np.abs(r) / np.maximum(huber_k * np.sqrt(v_hat), 1e-8)
    psi_h = np.minimum(1.0, 1.0 / np.maximum(t_rob, 1e-12))
    u = (w / v_hat) * psi_h
    u_sum = max(float(np.sum(u)), 1e-12)
    m_bar_u = float(np.sum(u * m_s) / u_sum)
    y_bar_u = float(np.sum(u * y_s) / u_sum)
    dm_u = m_s - m_bar_u
    dy_u = y_s - y_bar_u
    var_m_u = float(np.sum(u * dm_u * dm_u) / u_sum)
    if var_m_u <= 1e-12:
        beta = 1.0
    else:
        cov_my_u = float(np.sum(u * dm_u * dy_u) / u_sum)
        beta = float(np.clip((cov_my_u + lam_beta) / (var_m_u + lam_beta), beta_bounds[0], beta_bounds[1]))

    # Step 3: Recenter intercept strictly using pure covariate-shift weights w (unbiased under skewness!)
    alpha_shrink = 1.0 / (1.0 + max(float(lam_alpha), 0.0))
    alpha = float(np.sum(w * (y_s - beta * m_s)) / w_sum) * alpha_shrink
    return alpha, beta


def _make_arm_cv_folds(
    in_folds_arm: np.ndarray | None,
    y_arm: np.ndarray,
    *,
    is_binary: bool,
) -> np.ndarray:
    """Reuse supplied inner folds when valid on this arm, else deterministic balanced 3-fold fallback."""
    n_a = int(len(y_arm))
    if in_folds_arm is not None and len(in_folds_arm) == n_a:
        f_arr = np.asarray(in_folds_arm, dtype=np.int64)
        uniq = np.unique(f_arr)
        if len(uniq) >= 2:
            valid = True
            for fv in uniq:
                tr_m = f_arr != fv
                if int(np.sum(tr_m)) < 8:
                    valid = False
                    break
                if is_binary:
                    k1 = int(np.sum(y_arm[tr_m] > 0.5))
                    if min(k1, int(np.sum(tr_m)) - k1) < 2:
                        valid = False
                        break
            if valid:
                return f_arr
    k_fb = 3 if n_a >= 30 else 2
    if is_binary:
        # Deterministic stratification without row-order dependence on tie outcomes
        f_out = np.zeros(n_a, dtype=np.int64)
        for cls in (0, 1):
            idx = np.flatnonzero((y_arm > 0.5) if cls == 1 else (y_arm <= 0.5))
            f_out[idx] = np.arange(len(idx), dtype=np.int64) % k_fb
        return f_out
    return np.arange(n_a, dtype=np.int64) % k_fb


def calibrate_arm_predictions(
    mu_tr: np.ndarray,
    y_tr: np.ndarray,
    arm_mask: np.ndarray,
    weights_tr: np.ndarray | None,
    in_folds: np.ndarray | None,
    mu_evals: Sequence[np.ndarray],
    *,
    outcome_type: str,
    use_r10_logodds_stack: bool = False,
    use_r10_low_ess_cont_ridge: bool = False,
    use_r11_arm_calibration: bool = False,
    ev_tr: np.ndarray | None = None,
) -> ArmCalibrationResult:
    """Stage-A strictly fold-local importance-weighted arm nuisance calibration.

    Fits candidate calibrators strictly on training rows where ``arm_mask`` is True,
    selects among candidates by paired inner-CV loss improvement, refits the winning
    calibrator on all arm-``a`` training rows, and transforms each array in ``mu_evals``
    row-independently.
    """
    mask = np.asarray(arm_mask, dtype=bool).reshape(-1)
    mu_all = np.asarray(mu_tr, dtype=np.float64).reshape(-1)
    y_all = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    eval_list = [np.asarray(arr, dtype=np.float64).reshape(-1) for arr in mu_evals]

    if mu_all.size != mask.size or y_all.size != mask.size:
        raise ValueError("Mismatched lengths in calibrate_arm_predictions")

    fin_arm = mask & np.isfinite(mu_all) & np.isfinite(y_all)
    n_a = int(np.sum(fin_arm))
    mu_a = mu_all[fin_arm]
    y_a = y_all[fin_arm]
    w_raw = None if weights_tr is None else np.asarray(weights_tr, dtype=np.float64).reshape(-1)[fin_arm]
    w_a, ess_a = _normalize_arm_weights(w_raw, n_a, cap_quantile=None)
    has_heavy_tail = bool(
        w_raw is not None
        and n_a >= 20
        and float(np.max(w_a)) > float(np.quantile(w_a, 0.98)) * 1.05
    )
    cap_opts: tuple[float | None, ...] = (None, 0.98) if has_heavy_tail else (None,)
    f_raw = None if in_folds is None else np.asarray(in_folds, dtype=np.int64).reshape(-1)[fin_arm]

    def _identity_result(reason: str) -> ArmCalibrationResult:
        if outcome_type == "binary":
            out_arrs = tuple(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS) for e in eval_list)
            t_spec: dict[str, Any] = {"kind": "identity", "clip_lo": _BIN_EPS, "clip_hi": 1.0 - _BIN_EPS}
        elif outcome_type == "rmst":
            out_arrs = tuple(np.clip(e, _RMST_EPS, 1.0 - _RMST_EPS) for e in eval_list)
            t_spec = {"kind": "identity", "clip_lo": _RMST_EPS, "clip_hi": 1.0 - _RMST_EPS}
        else:
            out_arrs = tuple(e.copy() for e in eval_list)
            t_spec = {"kind": "identity", "clip_lo": None, "clip_hi": None}
        return ArmCalibrationResult(
            chosen="identity",
            transformed=out_arrs,
            params={"reason": reason, "stage_a_ess": float(ess_a), "stage_a_weight_cap_used": False},
            cv_losses={},
            n_arm=n_a,
            transform_spec=t_spec,
        )

    if outcome_type == "binary":
        pos_m = y_a > 0.5
        neg_m = ~pos_m
        k1 = int(np.sum(pos_m))
        k0 = n_a - k1
        w_pos = w_a[pos_m]
        w_neg = w_a[neg_m]
        ess_pos = float((np.sum(w_pos) ** 2) / max(float(np.sum(w_pos * w_pos)), 1e-12)) if k1 > 0 else 0.0
        ess_neg = float((np.sum(w_neg) ** 2) / max(float(np.sum(w_neg * w_neg)), 1e-12)) if k0 > 0 else 0.0
        k_eff = min(ess_pos, ess_neg)
        if n_a < 25 or min(k0, k1) < 5 or ess_a < 25.0 or k_eff < 5.0:
            return _identity_result("insufficient_binary_arm_support")
        mu_ac = np.clip(mu_a, _BIN_EPS, 1.0 - _BIN_EPS)
        eta_a = logit(mu_ac)
        if float(np.std(eta_a)) < 1e-4:
            return _identity_result("constant_binary_logit")
        cv_f = _make_arm_cv_folds(f_raw, y_a, is_binary=True)
        uniq = np.unique(cv_f)
        if len(uniq) < 2:
            return _identity_result("single_cv_fold")

        iso_eligible = bool(ess_a >= 100.0 and k_eff >= 20.0 and min(k0, k1) >= 20)
        beta_eligible = bool(ess_a >= 60.0 and k_eff >= 12.0 and min(k0, k1) >= 12)
        spline_eligible = bool(
            use_r11_arm_calibration and use_r10_logodds_stack and ess_a >= 100.0 and k_eff >= 30.0 and min(k0, k1) >= 24
        )
        base_cands_l = ["temperature", "platt"]
        if beta_eligible:
            base_cands_l.append("beta_cal")
        if spline_eligible:
            base_cands_l.append("monotone_spline")
        if iso_eligible:
            base_cands_l.append("regularized_isotonic")
        base_cands = tuple(base_cands_l)
        oof_p: dict[tuple[str, float | None], np.ndarray] = {("identity", None): mu_ac.copy()}
        for cap_q in cap_opts:
            for nm in base_cands:
                oof_p[(nm, cap_q)] = np.full(n_a, np.nan, dtype=np.float64)

        for fv in uniq:
            itr = cv_f != fv
            iva = cv_f == fv
            if int(np.sum(itr)) < 10:
                for key in oof_p:
                    if key[0] != "identity":
                        oof_p[key][iva] = mu_ac[iva]
                continue
            for cap_q in cap_opts:
                w_itr, ess_itr = _normalize_arm_weights(w_a[itr], int(np.sum(itr)), cap_quantile=cap_q)
                y_itr = y_a[itr]
                p_m_i = y_itr > 0.5
                wp_i, wn_i = w_itr[p_m_i], w_itr[~p_m_i]
                ess_p_i = float((np.sum(wp_i) ** 2) / max(float(np.sum(wp_i * wp_i)), 1e-12)) if wp_i.size > 0 else 0.0
                ess_n_i = float((np.sum(wn_i) ** 2) / max(float(np.sum(wn_i * wn_i)), 1e-12)) if wn_i.size > 0 else 0.0
                k_eff_itr = min(ess_p_i, ess_n_i)
                # Precision-scaled Empirical-Bayes ridge toward slope=1 prevents small-event tail NLL blowup
                if use_r10_logodds_stack:
                    lam_b_itr = max(1e-3, 0.05 / max(k_eff_itr, 15.0))
                    t_bounds_itr = (0.45, 2.50)
                    p_bounds_itr = (0.45, 2.50)
                    b_bounds_itr = (0.35, 2.60)
                else:
                    lam_b_itr = max(1e-3, 0.5 / max(k_eff_itr, 10.0))
                    t_bounds_itr = (0.50, 2.20)
                    p_bounds_itr = (0.45, 2.20)
                    b_bounds_itr = (0.35, 2.50)
                a_t, b_t, c_t = _fit_logit_quasi_binomial(
                    eta_a[itr], y_itr, w_itr, mode="temperature", lam_beta=lam_b_itr, beta_bounds=t_bounds_itr
                )
                oof_p[("temperature", cap_q)][iva] = _apply_logit_cal(eta_a[iva], a_t, b_t, c_t, _BIN_EPS)

                if use_r10_logodds_stack:
                    a_p, b_p, c_p = _fit_logit_quasi_binomial_sym_platt(
                        eta_a[itr], y_itr, w_itr, lam_beta=lam_b_itr, beta_bounds=p_bounds_itr
                    )
                else:
                    a_p, b_p, c_p = _fit_logit_quasi_binomial(
                        eta_a[itr], y_itr, w_itr, mode="platt", lam_beta=lam_b_itr, beta_bounds=p_bounds_itr
                    )
                oof_p[("platt", cap_q)][iva] = _apply_logit_cal(eta_a[iva], a_p, b_p, c_p, _BIN_EPS)

                if beta_eligible:
                    a_b, b1_b, b2_b = _fit_beta_calibration_binary(
                        mu_ac[itr],
                        y_itr,
                        w_itr,
                        lam_bmid=lam_b_itr,
                        lam_bdiff=2.0 * lam_b_itr,
                        slope_bounds=b_bounds_itr,
                    )
                    oof_p[("beta_cal", cap_q)][iva] = _apply_beta_cal_binary(mu_ac[iva], a_b, b1_b, b2_b)

                if spline_eligible:
                    lam_nl_itr = max(5e-3, 0.50 / max(k_eff_itr, 25.0))
                    a_sp, c0_sp, eb_sp, se_sp, ib_sp, cc_sp = _fit_monotone_spline_binary(
                        mu_ac[itr],
                        y_itr,
                        w_itr,
                        lam_c0=lam_b_itr,
                        lam_nl=lam_nl_itr,
                    )
                    oof_p[("monotone_spline", cap_q)][iva] = _apply_monotone_spline_binary(
                        mu_ac[iva], a_sp, c0_sp, eb_sp, se_sp, ib_sp, cc_sp
                    )

                if iso_eligible:
                    eps_iso = 0.5 / float(max(ess_itr, 1.0) + 1.0)
                    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
                        mu_ac[itr], y_a[itr], sample_weight=w_itr
                    )
                    oof_p[("regularized_isotonic", cap_q)][iva] = np.clip(
                        np.asarray(iso.predict(mu_ac[iva]), dtype=np.float64), eps_iso, 1.0 - eps_iso
                    )

        # Score ALL candidates strictly under uncapped Riesz weights w_a!
        nll_row: dict[tuple[str, float | None], np.ndarray] = {}
        brier_mean: dict[tuple[str, float | None], float] = {}
        cv_losses_key: dict[tuple[str, float | None], float] = {}
        for key, arr_p in oof_p.items():
            p_c = np.clip(arr_p, _BIN_EPS, 1.0 - _BIN_EPS)
            nll_row[key] = w_a * (-(y_a * np.log(p_c) + (1.0 - y_a) * np.log1p(-p_c)))
            cv_losses_key[key] = float(np.mean(nll_row[key]))
            brier_mean[key] = float(np.mean(w_a * (y_a - p_c) ** 2))

        cv_losses: dict[str, float] = {
            (nm if cq is None else f"{nm}_cap98"): val for (nm, cq), val in cv_losses_key.items()
        }

        if use_r10_logodds_stack:
            # Round 10 T3b: Continuous AIC/DOF-penalized Ranjan-Gneiting log-odds simplex stacking
            # with exact Brier non-degradation shrinkback (eliminates z-gate cliff cleanly!).
            id_nll = cv_losses_key[("identity", None)]
            id_brier = brier_mean[("identity", None)]
            stack_names_l = ["identity", "temperature", "platt"]
            stack_dofs_l = [0.0, 1.0, 2.0]
            if beta_eligible:
                stack_names_l.append("beta_cal")
                stack_dofs_l.append(3.0)
            if spline_eligible:
                stack_names_l.append("monotone_spline")
                stack_dofs_l.append(6.0)
            stack_names = tuple(stack_names_l)
            stack_dofs = np.array(stack_dofs_l, dtype=np.float64)
            best_cq: float | None = None
            best_lam = np.zeros(len(stack_names), dtype=np.float64)
            best_lam[0] = 1.0
            best_pen_obj = id_nll
            best_oof_stack = mu_ac.copy()
            best_nll_row_stack = nll_row[("identity", None)]
            best_brier_stack = id_brier

            for cq in cap_opts:
                keys_cq = [("identity", None)] + [(nm, cq) for nm in stack_names[1:]]
                L_cq = np.column_stack(
                    [logit(np.clip(oof_p[k_i], _BIN_EPS, 1.0 - _BIN_EPS)) for k_i in keys_cq]
                )
                lam_raw, _ = _solve_logodds_simplex_stack(L_cq, y_a, w_a, stack_dofs, k_eff)

                def _eval_lam(lv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
                    z_v = np.clip(L_cq @ lv, -_LOGIT_CLIP, _LOGIT_CLIP)
                    p_v = np.clip(expit(z_v), _BIN_EPS, 1.0 - _BIN_EPS)
                    nr_v = w_a * (-(y_a * np.log(p_v) + (1.0 - y_a) * np.log1p(-p_v)))
                    return p_v, nr_v, float(np.mean(nr_v)), float(np.mean(w_a * (y_a - p_v) ** 2))

                p_s, nr_s, nll_s, br_s = _eval_lam(lam_raw)
                nll_imp = id_nll - nll_s
                br_tol = max(1e-3, min(8e-3, 0.10 * max(nll_imp, 0.0)))
                lam_use = lam_raw.copy()
                if br_s > id_brier + br_tol + 1e-12:
                    # Exact 1D bisection shrinkback toward identity along (1 - th) * lam_raw + th * e_id
                    e_id_v = np.zeros(len(stack_names), dtype=np.float64)
                    e_id_v[0] = 1.0
                    lo_th, hi_th = 0.0, 1.0
                    for _ in range(32):
                        mid_th = 0.5 * (lo_th + hi_th)
                        lv_m = (1.0 - mid_th) * lam_raw + mid_th * e_id_v
                        _, _, nll_m, br_m = _eval_lam(lv_m)
                        br_tol_m = max(1e-3, min(8e-3, 0.10 * max(id_nll - nll_m, 0.0)))
                        if br_m <= id_brier + br_tol_m + 1e-12:
                            hi_th = mid_th
                        else:
                            lo_th = mid_th
                    lam_use = (1.0 - hi_th) * lam_raw + hi_th * e_id_v
                    p_s, nr_s, nll_s, br_s = _eval_lam(lam_use)

                pen_val = nll_s + float(np.dot(0.05 * stack_dofs / max(float(k_eff), 25.0), lam_use))
                if nll_s < id_nll - 1e-12 and pen_val < best_pen_obj - 1e-12:
                    best_pen_obj = pen_val
                    best_cq = cq
                    best_lam = lam_use
                    best_oof_stack = p_s
                    best_nll_row_stack = nr_s
                    best_brier_stack = br_s

            cv_losses["logodds_stack"] = float(np.mean(best_nll_row_stack))

            # Optional nonparametric isotonic upgrade ONLY when strongly supported vs log-odds stack
            iso_win_cq: float | None = None
            iso_won = False
            best_iso_loss = float(np.mean(best_nll_row_stack))
            if iso_eligible:
                for cq in cap_opts:
                    k_iso = ("regularized_isotonic", cq)
                    imp_iso, z_iso = _paired_improvement_z(best_nll_row_stack, nll_row[k_iso])
                    if (
                        imp_iso > 0.0
                        and z_iso >= 2.0
                        and brier_mean[k_iso] <= best_brier_stack + 1e-12
                        and cv_losses_key[k_iso] < best_iso_loss - 1e-12
                    ):
                        iso_won = True
                        iso_win_cq = cq
                        best_iso_loss = cv_losses_key[k_iso]

            if iso_won:
                w_fit_iso, ess_fit_iso = _normalize_arm_weights(w_a, n_a, cap_quantile=iso_win_cq)
                eps_iso_f = 0.5 / float(max(ess_fit_iso, 1.0) + 1.0)
                iso_f = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(mu_ac, y_a, sample_weight=w_fit_iso)
                out_arrs = tuple(
                    np.clip(
                        np.asarray(iso_f.predict(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS)), dtype=np.float64),
                        eps_iso_f,
                        1.0 - eps_iso_f,
                    )
                    for e in eval_list
                )
                return ArmCalibrationResult(
                    chosen="regularized_isotonic",
                    transformed=out_arrs,
                    params={
                        "eps_clip": eps_iso_f,
                        "stage_a_ess": float(ess_a),
                        "stage_a_k_eff": float(k_eff),
                        "stage_a_weight_cap_used": iso_win_cq is not None,
                    },
                    cv_losses=cv_losses,
                    n_arm=n_a,
                    transform_spec={
                        "kind": "clipped_isotonic",
                        "x_thresholds": np.ascontiguousarray(iso_f.X_thresholds_, dtype=np.float64),
                        "y_thresholds": np.ascontiguousarray(iso_f.y_thresholds_, dtype=np.float64),
                        "logit_eps": _BIN_EPS,
                        "clip_lo": eps_iso_f,
                        "clip_hi": 1.0 - eps_iso_f,
                    },
                )

            if float(best_lam[0]) >= 1.0 - 1e-4:
                return ArmCalibrationResult(
                    chosen="identity",
                    transformed=tuple(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS) for e in eval_list),
                    params={
                        "stage_a_ess": float(ess_a),
                        "stage_a_k_eff": float(k_eff),
                        "stage_a_weight_cap_used": False,
                        "logodds_weights": {nm: float(best_lam[idx_w]) for idx_w, nm in enumerate(stack_names)},
                    },
                    cv_losses=cv_losses,
                    n_arm=n_a,
                    transform_spec={"kind": "identity", "clip_lo": _BIN_EPS, "clip_hi": 1.0 - _BIN_EPS},
                )

            w_fit, _ = _normalize_arm_weights(w_a, n_a, cap_quantile=best_cq)
            wp_f, wn_f = w_fit[pos_m], w_fit[neg_m]
            k_eff_fit = min(
                float((np.sum(wp_f) ** 2) / max(float(np.sum(wp_f * wp_f)), 1e-12)) if wp_f.size > 0 else 0.0,
                float((np.sum(wn_f) ** 2) / max(float(np.sum(wn_f * wn_f)), 1e-12)) if wn_f.size > 0 else 0.0,
            )
            lam_b_fit = max(1e-3, 0.05 / max(k_eff_fit, 15.0))
            active_w = np.where(best_lam > 1e-4, best_lam, 0.0)
            active_w /= max(float(np.sum(active_w)), 1e-12)
            comp_params: dict[str, Any] = {}
            eval_eta_acc = [np.zeros(len(e), dtype=np.float64) for e in eval_list]
            eval_clipped = [np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS) for e in eval_list]
            eval_logits = [logit(ec) for ec in eval_clipped]

            logodds_terms_spec: list[tuple[float, str, list[float]]] = []
            for idx_c, nm in enumerate(stack_names):
                wc = float(active_w[idx_c])
                if wc <= 0.0:
                    continue
                if nm == "identity":
                    logodds_terms_spec.append((wc, "identity", []))
                    for ei, el in enumerate(eval_logits):
                        eval_eta_acc[ei] += wc * el
                elif nm == "temperature":
                    a_f, b_f, c_f = _fit_logit_quasi_binomial(
                        eta_a, y_a, w_fit, mode="temperature", lam_beta=lam_b_fit, beta_bounds=(0.45, 2.50)
                    )
                    comp_params["temperature"] = {"alpha": a_f, "beta": b_f, "eta_center": c_f}
                    logodds_terms_spec.append((wc, "temperature", [float(a_f), float(b_f), float(c_f)]))
                    for ei, el in enumerate(eval_logits):
                        p_c = _apply_logit_cal(el, a_f, b_f, c_f, _BIN_EPS)
                        eval_eta_acc[ei] += wc * logit(p_c)
                elif nm == "platt":
                    a_f, b_f, c_f = _fit_logit_quasi_binomial_sym_platt(
                        eta_a, y_a, w_fit, lam_beta=lam_b_fit, beta_bounds=(0.45, 2.50)
                    )
                    comp_params["platt"] = {"alpha": a_f, "beta": b_f, "eta_center": c_f}
                    logodds_terms_spec.append((wc, "platt", [float(a_f), float(b_f), float(c_f)]))
                    for ei, el in enumerate(eval_logits):
                        p_c = _apply_logit_cal(el, a_f, b_f, c_f, _BIN_EPS)
                        eval_eta_acc[ei] += wc * logit(p_c)
                elif nm == "beta_cal":
                    a_f, b1_f, b2_f = _fit_beta_calibration_binary(
                        mu_ac,
                        y_a,
                        w_fit,
                        lam_bmid=lam_b_fit,
                        lam_bdiff=2.0 * lam_b_fit,
                        slope_bounds=(0.35, 2.60),
                    )
                    comp_params["beta_cal"] = {"alpha": a_f, "b1": b1_f, "b2": b2_f}
                    logodds_terms_spec.append((wc, "beta_cal", [float(a_f), float(b1_f), float(b2_f)]))
                    for ei, ec in enumerate(eval_clipped):
                        p_c = _apply_beta_cal_binary(ec, a_f, b1_f, b2_f)
                        eval_eta_acc[ei] += wc * logit(p_c)
                elif nm == "monotone_spline":
                    lam_nl_fit = max(2e-3, 0.25 / max(k_eff_fit, 25.0))
                    a_sp, c0_sp, eb_sp, se_sp, ib_sp, cc_sp = _fit_monotone_spline_binary(
                        mu_ac,
                        y_a,
                        w_fit,
                        lam_c0=lam_b_fit,
                        lam_nl=lam_nl_fit,
                    )
                    comp_params["monotone_spline"] = {
                        "alpha": a_sp,
                        "c0": c0_sp,
                        "eta_bar": eb_sp,
                        "s_eta": se_sp,
                        "c_coefs": [float(x) for x in cc_sp],
                    }
                    logodds_terms_spec.append(
                        (
                            wc,
                            "monotone_spline",
                            [float(a_sp), float(c0_sp), float(eb_sp), float(se_sp)]
                            + [float(x) for x in ib_sp]
                            + [float(x) for x in cc_sp],
                        )
                    )
                    for ei, ec in enumerate(eval_clipped):
                        p_c = _apply_monotone_spline_binary(ec, a_sp, c0_sp, eb_sp, se_sp, ib_sp, cc_sp)
                        eval_eta_acc[ei] += wc * logit(p_c)

            out_arrs = tuple(
                np.clip(expit(np.clip(eta_o, -_LOGIT_CLIP, _LOGIT_CLIP)), _BIN_EPS, 1.0 - _BIN_EPS)
                for eta_o in eval_eta_acc
            )
            return ArmCalibrationResult(
                chosen="logodds_stack",
                transformed=out_arrs,
                params={
                    "logodds_weights": {nm: float(active_w[idx_w]) for idx_w, nm in enumerate(stack_names)},
                    "components": comp_params,
                    "stage_a_ess": float(ess_a),
                    "stage_a_k_eff": float(k_eff),
                    "stage_a_weight_cap_used": best_cq is not None,
                },
                cv_losses=cv_losses,
                n_arm=n_a,
                transform_spec={
                    "kind": "logodds_stack",
                    "logit_eps": _BIN_EPS,
                    "logodds_terms": logodds_terms_spec,
                },
            )

        best_key: tuple[str, float | None] = ("identity", None)
        best_loss = cv_losses_key[best_key]
        id_brier = brier_mean[best_key]
        # DOF-tiered paired inner-CV z-thresholds (1/2/3 DOF) with adaptive proper-scoring
        # Brier guard: prevents noise double-shrinkage on small NLL noise while allowing
        # genuine severe over-confidence rescue (large NLL drop, bounded <= 8e-3 Brier slack).
        z_min_bin = {"temperature": 0.85, "platt": 1.35, "beta_cal": 1.65}
        param_cands = ("temperature", "platt", "beta_cal") if beta_eligible else ("temperature", "platt")
        for cq in cap_opts:
            for nm in param_cands:
                k_c = (nm, cq)
                imp, z_imp = _paired_improvement_z(nll_row[("identity", None)], nll_row[k_c])
                brier_slack = min(8e-3, 0.08 * max(imp, 0.0))
                if (
                    imp > 0.0
                    and z_imp >= z_min_bin[nm]
                    and brier_mean[k_c] <= id_brier + brier_slack + 1e-12
                    and cv_losses_key[k_c] < best_loss - 1e-12
                ):
                    best_key = k_c
                    best_loss = cv_losses_key[k_c]

        chosen_key = best_key
        if iso_eligible:
            for cq in cap_opts:
                k_iso = ("regularized_isotonic", cq)
                imp_iso, z_iso = _paired_improvement_z(nll_row[best_key], nll_row[k_iso])
                if (
                    imp_iso > 0.0
                    and z_iso >= 2.0
                    and brier_mean[k_iso] <= brier_mean[best_key] + 1e-12
                    and cv_losses_key[k_iso] < cv_losses_key[chosen_key] - 1e-12
                ):
                    chosen_key = k_iso

        chosen, chosen_cap = chosen_key
        cap_used = chosen_cap is not None
        if chosen == "identity":
            return ArmCalibrationResult(
                chosen="identity",
                transformed=tuple(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS) for e in eval_list),
                params={"stage_a_ess": float(ess_a), "stage_a_k_eff": float(k_eff), "stage_a_weight_cap_used": False},
                cv_losses=cv_losses,
                n_arm=n_a,
                transform_spec={"kind": "identity", "clip_lo": _BIN_EPS, "clip_hi": 1.0 - _BIN_EPS},
            )
        w_fit, ess_fit = _normalize_arm_weights(w_a, n_a, cap_quantile=chosen_cap)
        wp_f, wn_f = w_fit[pos_m], w_fit[neg_m]
        k_eff_fit = min(
            float((np.sum(wp_f) ** 2) / max(float(np.sum(wp_f * wp_f)), 1e-12)) if wp_f.size > 0 else 0.0,
            float((np.sum(wn_f) ** 2) / max(float(np.sum(wn_f * wn_f)), 1e-12)) if wn_f.size > 0 else 0.0,
        )
        lam_b_fit = max(1e-3, 0.5 / max(k_eff_fit, 10.0))
        if chosen in ("temperature", "platt"):
            b_bnd = (0.50, 2.20) if chosen == "temperature" else (0.45, 2.20)
            a_f, b_f, c_f = _fit_logit_quasi_binomial(
                eta_a, y_a, w_fit, mode=chosen, lam_beta=lam_b_fit, beta_bounds=b_bnd
            )
            out_arrs = tuple(
                _apply_logit_cal(logit(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS)), a_f, b_f, c_f, _BIN_EPS)
                for e in eval_list
            )
            return ArmCalibrationResult(
                chosen=chosen,
                transformed=out_arrs,
                params={
                    "alpha": a_f,
                    "beta": b_f,
                    "eta_center": c_f,
                    "stage_a_ess": float(ess_a),
                    "stage_a_k_eff": float(k_eff),
                    "stage_a_weight_cap_used": cap_used,
                },
                cv_losses=cv_losses,
                n_arm=n_a,
                transform_spec={
                    "kind": "logit_affine",
                    "a": float(a_f),
                    "b": float(b_f),
                    "z_center": float(c_f),
                    "logit_eps": _BIN_EPS,
                },
            )
        if chosen == "beta_cal":
            a_f, b1_f, b2_f = _fit_beta_calibration_binary(
                mu_ac,
                y_a,
                w_fit,
                lam_bmid=lam_b_fit,
                lam_bdiff=2.0 * lam_b_fit,
                slope_bounds=(0.35, 2.50),
            )
            out_arrs = tuple(_apply_beta_cal_binary(e, a_f, b1_f, b2_f) for e in eval_list)
            return ArmCalibrationResult(
                chosen=chosen,
                transformed=out_arrs,
                params={
                    "alpha": a_f,
                    "b1": b1_f,
                    "b2": b2_f,
                    "stage_a_ess": float(ess_a),
                    "stage_a_k_eff": float(k_eff),
                    "stage_a_weight_cap_used": cap_used,
                },
                cv_losses=cv_losses,
                n_arm=n_a,
                transform_spec={
                    "kind": "beta_cal",
                    "a": float(a_f),
                    "b": float(b1_f),
                    "b2": float(b2_f),
                    "logit_eps": _BIN_EPS,
                },
            )
        eps_iso_f = 0.5 / float(max(ess_fit, 1.0) + 1.0)
        iso_f = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(mu_ac, y_a, sample_weight=w_fit)
        out_arrs = tuple(
            np.clip(np.asarray(iso_f.predict(np.clip(e, _BIN_EPS, 1.0 - _BIN_EPS)), dtype=np.float64), eps_iso_f, 1.0 - eps_iso_f)
            for e in eval_list
        )
        return ArmCalibrationResult(
            chosen="regularized_isotonic",
            transformed=out_arrs,
            params={
                "eps_clip": eps_iso_f,
                "stage_a_ess": float(ess_a),
                "stage_a_k_eff": float(k_eff),
                "stage_a_weight_cap_used": cap_used,
            },
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={
                "kind": "clipped_isotonic",
                "x_thresholds": np.ascontiguousarray(iso_f.X_thresholds_, dtype=np.float64),
                "y_thresholds": np.ascontiguousarray(iso_f.y_thresholds_, dtype=np.float64),
                "logit_eps": _BIN_EPS,
                "clip_lo": eps_iso_f,
                "clip_hi": 1.0 - eps_iso_f,
            },
        )

    if outcome_type == "rmst":
        if n_a < 30 or ess_a < 25.0 or float(np.std(y_a)) < 1e-12:
            return _identity_result("insufficient_rmst_arm_support")
        mu_ac = np.clip(mu_a, _RMST_EPS, 1.0 - _RMST_EPS)
        eta_a = logit(mu_ac)
        if float(np.std(eta_a)) < 1e-4:
            return _identity_result("constant_rmst_logit")
        cv_f = _make_arm_cv_folds(f_raw, y_a, is_binary=False)
        uniq = np.unique(cv_f)
        if len(uniq) < 2:
            return _identity_result("single_cv_fold")

        ev_a = (
            np.asarray(ev_tr, dtype=np.float64).reshape(-1)[fin_arm]
            if (ev_tr is not None and len(ev_tr) == mask.size)
            else None
        )
        oof_m: dict[tuple[str, float | None], np.ndarray] = {("identity", None): mu_ac.copy()}
        for cq in cap_opts:
            oof_m[("logit_temp", cq)] = np.full(n_a, np.nan, dtype=np.float64)
            oof_m[("logit_platt", cq)] = np.full(n_a, np.nan, dtype=np.float64)

        for fv in uniq:
            itr = cv_f != fv
            iva = cv_f == fv
            if int(np.sum(itr)) < 10:
                for key in oof_m:
                    if key[0] != "identity":
                        oof_m[key][iva] = mu_ac[iva]
                continue
            n_ev_itr = float(np.sum(ev_a[itr] > 0.5)) if ev_a is not None else float(np.sum(itr))
            for cq in cap_opts:
                w_itr, ess_itr = _normalize_arm_weights(w_a[itr], int(np.sum(itr)), cap_quantile=cq)
                if use_r11_arm_calibration:
                    lam_b_r = max(5e-3, 0.35 / max(min(ess_itr, max(n_ev_itr, 10.0)), 12.0))
                    a_t, b_t, c_t = _fit_logit_quasi_binomial(
                        eta_a[itr], y_a[itr], w_itr, mode="temperature", lam_beta=lam_b_r, beta_bounds=(0.45, 2.60)
                    )
                    a_p, b_p, c_p = _fit_logit_quasi_binomial(
                        eta_a[itr], y_a[itr], w_itr, mode="platt", lam_beta=lam_b_r, beta_bounds=(0.45, 2.60)
                    )
                else:
                    a_t, b_t, c_t = _fit_logit_quasi_binomial(eta_a[itr], y_a[itr], w_itr, mode="temperature")
                    a_p, b_p, c_p = _fit_logit_quasi_binomial(eta_a[itr], y_a[itr], w_itr, mode="platt")
                oof_m[("logit_temp", cq)][iva] = _apply_logit_cal(eta_a[iva], a_t, b_t, c_t, _RMST_EPS)
                oof_m[("logit_platt", cq)][iva] = _apply_logit_cal(eta_a[iva], a_p, b_p, c_p, _RMST_EPS)

        mse_row_k: dict[tuple[str, float | None], np.ndarray] = {
            key: w_a * (y_a - arr_m) ** 2 for key, arr_m in oof_m.items()
        }
        cv_losses_k = {key: float(np.mean(arr)) for key, arr in mse_row_k.items()}
        cv_losses = {
            (nm if cq is None else f"{nm}_cap98"): val for (nm, cq), val in cv_losses_k.items()
        }

        chosen_key = ("identity", None)
        best_loss = cv_losses_k[chosen_key]
        chosen_z = 0.0
        for cq in cap_opts:
            for nm in ("logit_temp", "logit_platt"):
                k_c = (nm, cq)
                if use_r11_arm_calibration:
                    imp, z_imp = _paired_improvement_z_mad(mse_row_k[("identity", None)], mse_row_k[k_c])
                    z_thr = 0.85
                else:
                    imp, z_imp = _paired_improvement_z(mse_row_k[("identity", None)], mse_row_k[k_c])
                    z_thr = 1.5
                if imp > 0.0 and z_imp >= z_thr and cv_losses_k[k_c] < best_loss - 1e-12:
                    chosen_key = k_c
                    best_loss = cv_losses_k[k_c]
                    chosen_z = float(z_imp)

        chosen, chosen_cap = chosen_key
        cap_used = chosen_cap is not None
        if chosen == "identity":
            return ArmCalibrationResult(
                chosen="identity",
                transformed=tuple(np.clip(e, _RMST_EPS, 1.0 - _RMST_EPS) for e in eval_list),
                params={"stage_a_ess": float(ess_a), "stage_a_weight_cap_used": False},
                cv_losses=cv_losses,
                n_arm=n_a,
                transform_spec={"kind": "identity", "clip_lo": _RMST_EPS, "clip_hi": 1.0 - _RMST_EPS},
            )
        w_fit, ess_fit = _normalize_arm_weights(w_a, n_a, cap_quantile=chosen_cap)
        fit_mode = "temperature" if chosen == "logit_temp" else "platt"
        if use_r11_arm_calibration:
            n_ev_all = float(np.sum(ev_a > 0.5)) if ev_a is not None else float(n_a)
            lam_b_fit_r = max(5e-3, 0.35 / max(min(ess_fit, max(n_ev_all, 10.0)), 12.0))
            a_f, b_f, c_f = _fit_logit_quasi_binomial(
                eta_a, y_a, w_fit, mode=fit_mode, lam_beta=lam_b_fit_r, beta_bounds=(0.45, 2.60)
            )
            if chosen_z < 1.5 and math.isfinite(chosen_z):
                w_eb_r = (chosen_z * chosen_z) / (chosen_z * chosen_z + 1.0)
                b_f = float(1.0 + w_eb_r * (b_f - 1.0))
                if fit_mode == "platt":
                    a_f = _fit_logit_intercept_fixed_slope(eta_a, y_a, w_fit, b_f)
        else:
            a_f, b_f, c_f = _fit_logit_quasi_binomial(eta_a, y_a, w_fit, mode=fit_mode)
        out_arrs = tuple(
            _apply_logit_cal(logit(np.clip(e, _RMST_EPS, 1.0 - _RMST_EPS)), a_f, b_f, c_f, _RMST_EPS)
            for e in eval_list
        )
        return ArmCalibrationResult(
            chosen=chosen,
            transformed=out_arrs,
            params={
                "alpha": a_f,
                "beta": b_f,
                "eta_center": c_f,
                "stage_a_ess": float(ess_a),
                "stage_a_weight_cap_used": cap_used,
            },
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={
                "kind": "logit_affine",
                "a": float(a_f),
                "b": float(b_f),
                "z_center": float(c_f),
                "logit_eps": _RMST_EPS,
            },
        )

    # Continuous outcome: strictly affine-equivariant working scale
    if n_a >= 1 and float(np.ptp(y_a)) == 0.0:
        y_const = float(y_a[0])
        return ArmCalibrationResult(
            chosen="constant_outcome",
            transformed=tuple(np.full(len(e), y_const, dtype=np.float64) for e in eval_list),
            params={
                "constant_value": y_const,
                "stage_a_ess": float(ess_a),
                "stage_a_weight_cap_used": False,
            },
            cv_losses={},
            n_arm=n_a,
            transform_spec={"kind": "const", "a": y_const},
        )
    if n_a < 30 or ess_a < 30.0:
        return _identity_result("insufficient_continuous_arm_support")
    loc_a, sc_a = _robust_scale_relative(y_a)
    m_s = (mu_a - loc_a) / sc_a
    y_s = (y_a - loc_a) / sc_a
    if float(np.std(m_s)) < 1e-8:
        return _identity_result("constant_continuous_prediction")
    cv_f = _make_arm_cv_folds(f_raw, y_s, is_binary=False)
    uniq = np.unique(cv_f)
    if len(uniq) < 2:
        return _identity_result("single_cv_fold")

    iso_eligible = bool(ess_a >= 150.0)
    base_cont_l = ["affine_wls", "heteroskedastic_gls_huber"]
    if use_r11_arm_calibration:
        base_cont_l.append("mean_debias_eb")
    if iso_eligible:
        base_cont_l.append("isotonic_cont")
    base_cont = tuple(base_cont_l)
    oof_c: dict[tuple[str, float | None], np.ndarray] = {("identity", None): m_s.copy()}
    for cq in cap_opts:
        for nm in base_cont:
            oof_c[(nm, cq)] = np.full(n_a, np.nan, dtype=np.float64)

    for fv in uniq:
        itr = cv_f != fv
        iva = cv_f == fv
        if int(np.sum(itr)) < 10:
            for key in oof_c:
                if key[0] != "identity":
                    oof_c[key][iva] = m_s[iva]
            continue
        loc_i, sc_i = _robust_scale_relative(y_s[itr])
        mi_tr = (m_s[itr] - loc_i) / sc_i
        yi_tr = (y_s[itr] - loc_i) / sc_i
        mi_va = (m_s[iva] - loc_i) / sc_i
        for cq in cap_opts:
            w_itr, ess_itr = _normalize_arm_weights(w_a[itr], int(np.sum(itr)), cap_quantile=cq)
            lam_c_itr = (1.0 / max(ess_itr, 5.0)) if (use_r10_low_ess_cont_ridge and ess_itr < 50.0) else 0.0
            lam_b_itr_c = max(1e-3, lam_c_itr)
            # Round 11: never bias continuous intercept toward 0 (keep slope shrinkage only!)
            lam_a_itr_c = 0.0 if use_r11_arm_calibration else lam_c_itr
            a_w, b_w = _fit_continuous_affine_wls(mi_tr, yi_tr, w_itr, lam_beta=lam_b_itr_c, lam_alpha=lam_a_itr_c)
            oof_c[("affine_wls", cq)][iva] = (a_w + b_w * mi_va) * sc_i + loc_i

            a_g, b_g = _fit_continuous_heteroskedastic_gls_huber(
                mi_tr, yi_tr, w_itr, lam_beta=lam_b_itr_c, lam_alpha=lam_a_itr_c
            )
            oof_c[("heteroskedastic_gls_huber", cq)][iva] = (a_g + b_g * mi_va) * sc_i + loc_i

            if use_r11_arm_calibration:
                a_deb = _fit_continuous_mean_debias_eb(mi_tr, yi_tr, w_itr)
                oof_c[("mean_debias_eb", cq)][iva] = (a_deb + mi_va) * sc_i + loc_i

            if iso_eligible:
                iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
                    mi_tr, yi_tr, sample_weight=w_itr
                )
                oof_c[("isotonic_cont", cq)][iva] = np.asarray(iso.predict(mi_va), dtype=np.float64) * sc_i + loc_i

    mse_row_c = {key: w_a * (y_s - arr_c) ** 2 for key, arr_c in oof_c.items()}
    cv_losses_c = {key: float(np.mean(arr)) for key, arr in mse_row_c.items()}
    cv_losses = {
        (nm if cq is None else f"{nm}_cap98"): val for (nm, cq), val in cv_losses_c.items()
    }

    best_key = ("identity", None)
    best_loss = cv_losses_c[best_key]
    best_z_c = 0.0
    for cq in cap_opts:
        for nm in ("affine_wls", "heteroskedastic_gls_huber"):
            k_c = (nm, cq)
            imp, z_imp = _paired_improvement_z(mse_row_c[("identity", None)], mse_row_c[k_c])
            if imp > 0.0 and z_imp >= 1.5 and cv_losses_c[k_c] < best_loss - 1e-12:
                best_key = k_c
                best_loss = cv_losses_c[k_c]
                best_z_c = float(z_imp)

    if use_r11_arm_calibration and best_key[0] == "identity":
        # Soft continuous-EB fallback when strong 2-DOF z >= 1.5 did not fire:
        # compare 1-DOF James-Stein residual-mean debiasing (z >= 0.65) and EB-shrunk slope (z >= 0.75).
        for cq in cap_opts:
            k_deb = ("mean_debias_eb", cq)
            imp_d, z_d = _paired_improvement_z(mse_row_c[("identity", None)], mse_row_c[k_deb])
            if imp_d > 0.0 and z_d >= 0.65 and cv_losses_c[k_deb] < best_loss - 1e-12:
                best_key = k_deb
                best_loss = cv_losses_c[k_deb]
                best_z_c = float(z_d)
        for cq in cap_opts:
            for nm in ("affine_wls", "heteroskedastic_gls_huber"):
                k_c = (nm, cq)
                imp, z_imp = _paired_improvement_z(mse_row_c[("identity", None)], mse_row_c[k_c])
                if imp > 0.0 and z_imp >= 0.75 and cv_losses_c[k_c] < best_loss - 1e-12:
                    best_key = k_c
                    best_loss = cv_losses_c[k_c]
                    best_z_c = float(z_imp)

    chosen_key = best_key
    if iso_eligible:
        for cq in cap_opts:
            k_iso = ("isotonic_cont", cq)
            imp_iso, z_iso = _paired_improvement_z(mse_row_c[best_key], mse_row_c[k_iso])
            if imp_iso > 0.0 and z_iso >= 2.0 and cv_losses_c[k_iso] < cv_losses_c[chosen_key] - 1e-12:
                chosen_key = k_iso

    chosen, chosen_cap = chosen_key
    cap_used = chosen_cap is not None
    if chosen == "identity":
        return ArmCalibrationResult(
            chosen="identity",
            transformed=tuple(e.copy() for e in eval_list),
            params={"stage_a_ess": float(ess_a), "stage_a_weight_cap_used": False},
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={"kind": "identity", "clip_lo": None, "clip_hi": None},
        )
    w_fit, ess_fit = _normalize_arm_weights(w_a, n_a, cap_quantile=chosen_cap)
    lam_c_fit = (1.0 / max(ess_fit, 5.0)) if (use_r10_low_ess_cont_ridge and ess_fit < 50.0) else 0.0
    lam_b_fit_c = max(1e-3, lam_c_fit)
    lam_a_fit_c = 0.0 if use_r11_arm_calibration else lam_c_fit
    if chosen == "mean_debias_eb":
        a_f = _fit_continuous_mean_debias_eb(m_s, y_s, w_fit)
        b_f = 1.0
        out_arrs = tuple((a_f + ((e - loc_a) / sc_a)) * sc_a + loc_a for e in eval_list)
        return ArmCalibrationResult(
            chosen=chosen,
            transformed=out_arrs,
            params={"alpha_std": a_f, "beta": b_f, "stage_a_ess": float(ess_a), "stage_a_weight_cap_used": cap_used},
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={"kind": "scaled_affine", "a": float(a_f), "b": float(b_f), "loc": float(loc_a), "scale": float(sc_a)},
        )
    if chosen == "affine_wls":
        a_f, b_f = _fit_continuous_affine_wls(m_s, y_s, w_fit, lam_beta=lam_b_fit_c, lam_alpha=lam_a_fit_c)
        if use_r11_arm_calibration and best_z_c < 1.5 and math.isfinite(best_z_c):
            w_eb_c = (best_z_c * best_z_c) / (best_z_c * best_z_c + 1.25)
            b_f = float(1.0 + w_eb_c * (b_f - 1.0))
            a_f = _fit_continuous_mean_debias_eb(b_f * m_s, y_s, w_fit)
        out_arrs = tuple((a_f + b_f * ((e - loc_a) / sc_a)) * sc_a + loc_a for e in eval_list)
        return ArmCalibrationResult(
            chosen=chosen,
            transformed=out_arrs,
            params={"alpha_std": a_f, "beta": b_f, "stage_a_ess": float(ess_a), "stage_a_weight_cap_used": cap_used},
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={"kind": "scaled_affine", "a": float(a_f), "b": float(b_f), "loc": float(loc_a), "scale": float(sc_a)},
        )
    if chosen == "heteroskedastic_gls_huber":
        a_f, b_f = _fit_continuous_heteroskedastic_gls_huber(
            m_s, y_s, w_fit, lam_beta=lam_b_fit_c, lam_alpha=lam_a_fit_c
        )
        if use_r11_arm_calibration and best_z_c < 1.5 and math.isfinite(best_z_c):
            w_eb_c = (best_z_c * best_z_c) / (best_z_c * best_z_c + 1.25)
            b_f = float(1.0 + w_eb_c * (b_f - 1.0))
            a_f = _fit_continuous_mean_debias_eb(b_f * m_s, y_s, w_fit)
        out_arrs = tuple((a_f + b_f * ((e - loc_a) / sc_a)) * sc_a + loc_a for e in eval_list)
        return ArmCalibrationResult(
            chosen=chosen,
            transformed=out_arrs,
            params={"alpha_std": a_f, "beta": b_f, "stage_a_ess": float(ess_a), "stage_a_weight_cap_used": cap_used},
            cv_losses=cv_losses,
            n_arm=n_a,
            transform_spec={"kind": "scaled_affine", "a": float(a_f), "b": float(b_f), "loc": float(loc_a), "scale": float(sc_a)},
        )
    iso_f = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(m_s, y_s, sample_weight=w_fit)
    out_arrs = tuple(
        np.asarray(iso_f.predict((e - loc_a) / sc_a), dtype=np.float64) * sc_a + loc_a
        for e in eval_list
    )
    return ArmCalibrationResult(
        chosen="isotonic_cont",
        transformed=out_arrs,
        params={"stage_a_ess": float(ess_a), "stage_a_weight_cap_used": cap_used},
        cv_losses=cv_losses,
        n_arm=n_a,
        transform_spec={
            "kind": "scaled_isotonic",
            "x_thresholds": np.ascontiguousarray(iso_f.X_thresholds_, dtype=np.float64),
            "y_thresholds": np.ascontiguousarray(iso_f.y_thresholds_, dtype=np.float64),
            "loc": float(loc_a),
            "scale": float(sc_a),
        },
    )


def _solve_1d_logit_moment_shift(eta_ref: np.ndarray, target_mean: float) -> tuple[float, float | None]:
    """Exact 1D monotone logit-intercept shift solving mean(expit(eta_ref + lam)) == target_mean.

    Uses the numerically stable logsumexp complement trick near {0, 1}. Returns
    ``(lam, const_override)`` where ``const_override`` is non-None only at exact {0.0, 1.0}.
    """
    eta = np.asarray(eta_ref, dtype=np.float64).reshape(-1)
    n = int(eta.size)
    if n == 0:
        return 0.0, None
    t = float(np.clip(target_mean, 0.0, 1.0))
    if t <= 1e-15:
        return 0.0, 0.0
    if t >= 1.0 - 1e-15:
        return 0.0, 1.0

    # Solve for the smaller of t and (1 - t) to preserve full precision near 1.0.
    flip = t > 0.5
    offset = -eta if flip else eta
    t_small = 1.0 - t if flip else t
    log_target = math.log(t_small) + math.log(float(n))
    target_logit = math.log(t_small) - math.log1p(-t_small)

    def _score(shift: float) -> float:
        return float(logsumexp(-np.logaddexp(0.0, -(offset + shift)))) - log_target

    lo = target_logit - float(np.max(offset)) - 1.0
    hi = target_logit - float(np.min(offset)) + 1.0
    if _score(lo) >= 0.0:
        shift = lo
    elif _score(hi) <= 0.0:
        shift = hi
    else:
        shift = float(brentq(_score, lo, hi, xtol=1e-13, rtol=1e-15, maxiter=128))
    return (-shift if flip else shift), None


def r11_binary_logit_eps(psi0: float, psi1: float) -> float:
    """Prevalence-safe smooth interior boundary margin for binary logit-moment calibration.

    Protects steep-HTE additive arm reconstruction ``b0 +/- 0.5*tau`` from boundary cliffs
    at ``1e-4`` (``logit = +/- 9.21``) while staying <= 20% of the rarest arm prevalence
    and capped at ``0.008`` so ``[0.016, 0.984]`` remains strictly untouched.
    Strictly invariant to treatment swap ``psi0 <-> psi1`` and binary label flip ``psi -> 1 - psi``.
    """
    p_edge = min(float(psi0), 1.0 - float(psi0), float(psi1), 1.0 - float(psi1))
    if (not math.isfinite(p_edge)) or p_edge <= 0.0:
        return 1e-4
    return float(np.clip(0.20 * p_edge, 1e-4, 0.008))


def _smooth_interior_prob(u: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Smooth monotone projection of unconstrained [0, 1]-scale score into (eps, 1 - eps).

    Linear inside [2*eps, 1 - 2*eps] with smooth exponential compression into (eps, 2*eps)
    and (1 - 2*eps, 1 - eps) so tail ordering is preserved without flat hard clipping.
    """
    arr = np.asarray(u, dtype=np.float64)
    lo_m = 2.0 * eps
    hi_m = 1.0 - 2.0 * eps
    out = arr.copy()
    below = arr < lo_m
    if np.any(below):
        # Maps (-inf, lo_m) smoothly & monotonically onto (eps, lo_m)
        z = np.clip((arr[below] - lo_m) / max(eps, 1e-12), -60.0, 0.0)
        out[below] = eps + eps * np.exp(z)
    above = arr > hi_m
    if np.any(above):
        z = np.clip((hi_m - arr[above]) / max(eps, 1e-12), -60.0, 0.0)
        out[above] = (1.0 - eps) - eps * np.exp(z)
    return np.clip(out, eps, 1.0 - eps)


def project_logit_moment_arms(
    u0_ref: np.ndarray,
    u1_ref: np.ndarray,
    u0_eval: np.ndarray,
    u1_eval: np.ndarray,
    psi0: float,
    psi1: float,
    *,
    eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage-B exact 1D monotone logit-intercept moment projection for binary & RMST arms.

    Guarantees simultaneously:
      1. Smooth interior predictions in (0, 1) with zero hard-clipping pileup;
      2. Exact pointwise coherence ``mu1 - mu0 == cate``;
      3. Exact standardization marginal moments ``mean(mu0_ref) == psi0``,
         ``mean(mu1_ref) == psi1``, ``mean(cate_ref) == psi1 - psi0`` to 1e-12;
      4. Exact treatment-swap equivariance ``(u0, u1, psi0, psi1) <-> (u1, u0, psi1, psi0)``;
      5. Exact row-wise query-batch independence;
      6. Exact RMST horizon-scale equivariance (operating on normalized [0, 1]).
    """
    p0_r = _smooth_interior_prob(u0_ref, eps=eps)
    p1_r = _smooth_interior_prob(u1_ref, eps=eps)
    p0_e = _smooth_interior_prob(u0_eval, eps=eps)
    p1_e = _smooth_interior_prob(u1_eval, eps=eps)

    eta0_r, eta1_r = logit(p0_r), logit(p1_r)
    eta0_e, eta1_e = logit(p0_e), logit(p1_e)

    lam0, c0 = _solve_1d_logit_moment_shift(eta0_r, psi0)
    lam1, c1 = _solve_1d_logit_moment_shift(eta1_r, psi1)

    if c0 is not None:
        mu0 = np.full(len(eta0_e), c0, dtype=np.float64)
    else:
        lin0 = eta0_e + lam0
        tail0 = np.exp(-np.logaddexp(0.0, np.abs(lin0)))
        mu0 = np.where(lin0 > 0.0, 1.0 - tail0, tail0)

    if c1 is not None:
        mu1 = np.full(len(eta1_e), c1, dtype=np.float64)
    else:
        lin1 = eta1_e + lam1
        tail1 = np.exp(-np.logaddexp(0.0, np.abs(lin1)))
        mu1 = np.where(lin1 > 0.0, 1.0 - tail1, tail1)

    return mu0, mu1, mu1 - mu0


def calibrate_continuous_midpoint_once(
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_q: np.ndarray,
    tau_tr: np.ndarray,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    e_tr: np.ndarray,
    in_folds: np.ndarray | None,
    *,
    use_r10_low_ess_cont_ridge: bool = False,
    use_r11_arm_calibration: bool = False,
    w0_in: np.ndarray | None = None,
    w1_in: np.ndarray | None = None,
    spec_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Shared fold-local continuous midpoint GLS+Huber calibration (fixed across alphas; zero CATE distortion)."""
    bc_tr = np.asarray(b_tr, dtype=np.float64).reshape(-1)
    bc_va = np.asarray(b_va, dtype=np.float64).reshape(-1)
    bc_q = np.asarray(b_q, dtype=np.float64).reshape(-1)
    n_tr = int(len(bc_tr))
    if n_tr >= 1 and float(np.ptp(Y_tr)) == 0.0:
        y_const = float(np.asarray(Y_tr, dtype=np.float64).reshape(-1)[0])
        if spec_out is not None:
            spec_out.clear()
            spec_out.update({"kind": "const", "a": y_const})
        return (
            np.full(len(bc_tr), y_const, dtype=np.float64),
            np.full(len(bc_va), y_const, dtype=np.float64),
            np.full(len(bc_q), y_const, dtype=np.float64),
            {"chosen": "constant_outcome", "constant_value": y_const},
        )
    if n_tr < 36 or float(np.std(bc_tr)) < 1e-8:
        if spec_out is not None:
            spec_out.clear()
            spec_out.update({"kind": "identity", "clip_lo": None, "clip_hi": None})
        return bc_tr.copy(), bc_va.copy(), bc_q.copy(), {"chosen": "identity", "reason": "insufficient_cont_midpoint_support"}

    a_arr = np.asarray(A_tr, dtype=np.float64)
    e_arr = np.clip(np.asarray(e_tr, dtype=np.float64), 0.02, 0.98)
    if (
        use_r11_arm_calibration
        and w0_in is not None
        and w1_in is not None
        and len(w0_in) == n_tr
        and len(w1_in) == n_tr
    ):
        w0_c = np.asarray(w0_in, dtype=np.float64).reshape(-1)
        w1_c = np.asarray(w1_in, dtype=np.float64).reshape(-1)
        if np.all(np.isfinite(w0_c)) and np.all(np.isfinite(w1_c)) and np.all(w0_c > 0.0) and np.all(w1_c > 0.0):
            w_raw = 0.5 * (a_arr * w1_c + (1.0 - a_arr) * w0_c)
        else:
            w_raw = 0.5 * (a_arr / e_arr + (1.0 - a_arr) / (1.0 - e_arr))
    else:
        w_raw = 0.5 * (a_arr / e_arr + (1.0 - a_arr) / (1.0 - e_arr))
    y_mid = np.asarray(Y_tr, dtype=np.float64) - (a_arr - 0.5) * np.asarray(tau_tr, dtype=np.float64)
    res = calibrate_arm_predictions(
        mu_tr=bc_tr,
        y_tr=y_mid,
        arm_mask=np.ones(n_tr, dtype=bool),
        weights_tr=w_raw,
        in_folds=in_folds,
        mu_evals=(bc_tr, bc_va, bc_q),
        outcome_type="continuous",
        use_r10_low_ess_cont_ridge=use_r10_low_ess_cont_ridge,
        use_r11_arm_calibration=use_r11_arm_calibration,
    )
    if spec_out is not None and res.transform_spec is not None:
        spec_out.clear()
        spec_out.update(res.transform_spec)
    return (
        res.transformed[0],
        res.transformed[1],
        res.transformed[2],
        {"chosen": res.chosen, "params": res.params, "cv_losses": res.cv_losses},
    )


def calibrate_rmst_midpoint_once(
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_q: np.ndarray,
    tau_tr: np.ndarray,
    A_tr: np.ndarray,
    Y_tr_dr: np.ndarray,
    e_tr: np.ndarray,
    in_folds: np.ndarray | None,
    *,
    use_r11_arm_calibration: bool = False,
    w0_in: np.ndarray | None = None,
    w1_in: np.ndarray | None = None,
    ev_tr: np.ndarray | None = None,
    spec_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Shared fold-local DR quasi-binomial RMST midpoint calibration (fixed across alphas)."""
    bc_tr = np.clip(np.asarray(b_tr, dtype=np.float64), _RMST_EPS, 1.0 - _RMST_EPS)
    bc_va = np.clip(np.asarray(b_va, dtype=np.float64), _RMST_EPS, 1.0 - _RMST_EPS)
    bc_q = np.clip(np.asarray(b_q, dtype=np.float64), _RMST_EPS, 1.0 - _RMST_EPS)
    n_tr = int(len(bc_tr))
    if n_tr < 36 or float(np.std(bc_tr)) < 1e-4 or float(np.std(Y_tr_dr)) < 1e-12:
        if spec_out is not None:
            spec_out.clear()
            spec_out.update({"kind": "identity", "clip_lo": _RMST_EPS, "clip_hi": 1.0 - _RMST_EPS})
        return bc_tr, bc_va, bc_q, {"chosen": "identity", "reason": "insufficient_rmst_midpoint_support"}

    # Construct counterfactual midpoint DR target Y_mid = Y_dr - (A - 0.5) * tau_const
    # weighted by stabilized inverse treatment probability (or Riesz weights in R11) so both arms contribute equally.
    a_arr = np.asarray(A_tr, dtype=np.float64)
    e_arr = np.clip(np.asarray(e_tr, dtype=np.float64), 0.02, 0.98)
    if (
        use_r11_arm_calibration
        and w0_in is not None
        and w1_in is not None
        and len(w0_in) == n_tr
        and len(w1_in) == n_tr
    ):
        w0_c = np.asarray(w0_in, dtype=np.float64).reshape(-1)
        w1_c = np.asarray(w1_in, dtype=np.float64).reshape(-1)
        if np.all(np.isfinite(w0_c)) and np.all(np.isfinite(w1_c)) and np.all(w0_c > 0.0) and np.all(w1_c > 0.0):
            w_raw = 0.5 * (a_arr * w1_c + (1.0 - a_arr) * w0_c)
        else:
            w_raw = 0.5 * (a_arr / e_arr + (1.0 - a_arr) / (1.0 - e_arr))
    else:
        w_raw = 0.5 * (a_arr / e_arr + (1.0 - a_arr) / (1.0 - e_arr))
    y_mid_dr = np.asarray(Y_tr_dr, dtype=np.float64) - (a_arr - 0.5) * np.clip(
        np.asarray(tau_tr, dtype=np.float64), -0.96, 0.96
    )
    res = calibrate_arm_predictions(
        mu_tr=bc_tr,
        y_tr=y_mid_dr,
        arm_mask=np.ones(n_tr, dtype=bool),
        weights_tr=w_raw,
        in_folds=in_folds,
        mu_evals=(bc_tr, bc_va, bc_q),
        outcome_type="rmst",
        use_r11_arm_calibration=use_r11_arm_calibration,
        ev_tr=ev_tr,
    )
    if spec_out is not None and res.transform_spec is not None:
        spec_out.clear()
        spec_out.update(res.transform_spec)
    return (
        res.transformed[0],
        res.transformed[1],
        res.transformed[2],
        {"chosen": res.chosen, "params": res.params, "cv_losses": res.cv_losses},
    )


def calibrate_deployed_arm_pair(
    u0_tr: np.ndarray,
    u1_tr: np.ndarray,
    A_tr: np.ndarray,
    y_tr: np.ndarray,
    weights0_tr: np.ndarray | None,
    weights1_tr: np.ndarray | None,
    in_folds: np.ndarray | None,
    u0_evals: Sequence[np.ndarray],
    u1_evals: Sequence[np.ndarray],
    *,
    outcome_type: str,
    spec_out: dict[str, Any] | None = None,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], dict[str, Any]]:
    """Stage-B joint swap-symmetric deployed-arm calibration with shared-slope regularization.

    Borrows full two-arm sample size ``n0 + n1`` to calibrate the common dispersion slope
    ``beta`` across both arms (preventing finite-sample ``(beta1 - beta0) * b(x)`` PEHE
    inflation), while allowing a heavily shrunk arm-slope difference ``delta_beta`` ONLY
    when strongly supported in paired inner-CV (``z >= 1.0``). Strictly ``tr``-only, exact
    ``A <-> 1 - A`` equivariant, exact signed-affine equivariant (continuous), and exact
    horizon-scale equivariant (RMST).
    """
    a_arr = np.asarray(A_tr, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    u0_t = np.asarray(u0_tr, dtype=np.float64).reshape(-1)
    u1_t = np.asarray(u1_tr, dtype=np.float64).reshape(-1)
    e0_list = [np.asarray(e, dtype=np.float64).reshape(-1) for e in u0_evals]
    e1_list = [np.asarray(e, dtype=np.float64).reshape(-1) for e in u1_evals]
    n = int(len(y_arr))
    m0 = a_arr < 0.5
    m1 = ~m0
    n0, n1 = int(np.sum(m0)), int(np.sum(m1))

    if n < 36 or min(n0, n1) < 12 or not (np.all(np.isfinite(u0_t)) and np.all(np.isfinite(u1_t)) and np.all(np.isfinite(y_arr))):
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "small_n"}

    # Uncapped arm-normalized Riesz weights (exact population target; P1-01 / M2A-3).
    # Optional q_0.98 stabilization is evaluated strictly itr-locally via inner CV
    # and scored on the uncapped Riesz-weighted proper loss.
    w0_raw = None if weights0_tr is None else np.asarray(weights0_tr, dtype=np.float64)[m0]
    w1_raw = None if weights1_tr is None else np.asarray(weights1_tr, dtype=np.float64)[m1]
    w_all = np.ones(n, dtype=np.float64)
    w0_u, ess0 = _normalize_arm_weights(w0_raw, n0, cap_quantile=None)
    w1_u, ess1 = _normalize_arm_weights(w1_raw, n1, cap_quantile=None)
    w_all[m0] = w0_u
    w_all[m1] = w1_u
    if min(ess0, ess1) < 12.0:
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "low_arm_ess"}

    has_heavy_tail = bool(
        (w0_raw is not None and n0 >= 20 and float(np.max(w0_u)) > float(np.quantile(w0_u, 0.98)) * 1.05)
        or (w1_raw is not None and n1 >= 20 and float(np.max(w1_u)) > float(np.quantile(w1_u, 0.98)) * 1.05)
    )
    cap_opts: tuple[float | None, ...] = (None, 0.98) if has_heavy_tail else (None,)

    def _arm_norm_subset(sub_mask: np.ndarray, cap_q: float | None) -> np.ndarray:
        sub_m0 = m0[sub_mask]
        sub_m1 = m1[sub_mask]
        ws_sub = np.ones(int(np.sum(sub_mask)), dtype=np.float64)
        w_src = w_all[sub_mask]
        n0_s, n1_s = int(np.sum(sub_m0)), int(np.sum(sub_m1))
        if n0_s > 0:
            ws_sub[sub_m0], _ = _normalize_arm_weights(w_src[sub_m0], n0_s, cap_quantile=cap_q)
        if n1_s > 0:
            ws_sub[sub_m1], _ = _normalize_arm_weights(w_src[sub_m1], n1_s, cap_quantile=cap_q)
        return ws_sub

    if in_folds is not None and len(in_folds) == n and len(np.unique(in_folds)) >= 2:
        cv_f = np.asarray(in_folds, dtype=np.int64)
    else:
        cv_f = np.arange(n, dtype=np.int64) % 3
    uniq = np.unique(cv_f)
    if len(uniq) < 2:
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "single_fold"}

    if outcome_type in ("binary", "rmst"):
        eps = _BIN_EPS if outcome_type == "binary" else _RMST_EPS
        if outcome_type == "binary":
            pos_tot = y_arr > 0.5
            k1_tot = int(np.sum(pos_tot))
            k0_tot = n - k1_tot
            wp_tot = w_all[pos_tot]
            wn_tot = w_all[~pos_tot]
            ess_pos_tot = float((np.sum(wp_tot) ** 2) / max(float(np.sum(wp_tot * wp_tot)), 1e-12)) if k1_tot > 0 else 0.0
            ess_neg_tot = float((np.sum(wn_tot) ** 2) / max(float(np.sum(wn_tot * wn_tot)), 1e-12)) if k0_tot > 0 else 0.0
            if min(k1_tot, k0_tot) < 8 or min(ess_pos_tot, ess_neg_tot) < 8.0:
                return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "rare_binary"}
        elif float(np.std(y_arr)) < 1e-12:
            return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "const_rmst"}

        p0_t = _smooth_interior_prob(u0_t, eps=eps)
        p1_t = _smooth_interior_prob(u1_t, eps=eps)
        eta0_t = logit(p0_t)
        eta1_t = logit(p1_t)
        eta_f = np.where(m1, eta1_t, eta0_t)
        p_f = np.where(m1, p1_t, p0_t)
        if float(np.std(eta_f)) < 1e-4:
            return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "const_logit"}

        def _fit_joint_logit(
            eta_s: np.ndarray, a_s: np.ndarray, y_s: np.ndarray, w_s: np.ndarray, allow_delta: bool
        ) -> tuple[float, float, float, float]:
            ns = max(int(len(y_s)), 1)
            inv_ns = 1.0 / float(ns)
            i1 = (a_s >= 0.5).astype(np.float64)
            i0 = 1.0 - i1
            sgn = 2.0 * i1 - 1.0
            lam_a = 1e-4
            lam_b = 1e-3
            lam_d = 0.05

            if not allow_delta:
                # Mirror-symmetric parameterization (a_mid, a_diff, bb) with
                # a0 = a_mid - 0.5*a_diff, a1 = a_mid + 0.5*a_diff so A <-> 1-A
                # purely negates a_diff and yields bit-symmetric L-BFGS-B steps.
                def _obj3(par: np.ndarray) -> tuple[float, np.ndarray]:
                    am, ad, bb = float(par[0]), float(par[1]), float(par[2])
                    a_row = am + 0.5 * ad * sgn
                    th = a_row + bb * eta_s
                    p = expit(th)
                    rw = w_s * (p - y_s)
                    val = (
                        float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                        + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                        + 0.5 * lam_b * (bb - 1.0) ** 2
                    )
                    g = np.array(
                        [
                            float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                            0.5 * float(np.sum(rw * sgn)) * inv_ns + 0.5 * lam_a * ad,
                            float(np.sum(rw * eta_s)) * inv_ns + lam_b * (bb - 1.0),
                        ],
                        dtype=np.float64,
                    )
                    return val, g

                x0_3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                v0_3 = _obj3(x0_3)[0]
                res = minimize(
                    _obj3,
                    x0_3,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-8.0, 8.0), (-16.0, 16.0), (0.40, 2.50)],
                    options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
                )
                if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0_3 + 1e-12)):
                    am_f, ad_f, bb_f = float(res.x[0]), float(res.x[1]), float(res.x[2])
                    return float(np.clip(am_f - 0.5 * ad_f, -8.0, 8.0)), float(np.clip(am_f + 0.5 * ad_f, -8.0, 8.0)), bb_f, 0.0
                return 0.0, 0.0, 1.0, 0.0

            def _obj4(par: np.ndarray) -> tuple[float, np.ndarray]:
                am, ad, bb, db = float(par[0]), float(par[1]), float(par[2]), float(par[3])
                a_row = am + 0.5 * ad * sgn
                b_row = bb + 0.5 * db * sgn
                th = a_row + b_row * eta_s
                p = expit(th)
                rw = w_s * (p - y_s)
                val = (
                    float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                    + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                    + 0.5 * lam_b * (bb - 1.0) ** 2
                    + 0.5 * lam_d * db * db
                )
                g = np.array(
                    [
                        float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                        0.5 * float(np.sum(rw * sgn)) * inv_ns + 0.5 * lam_a * ad,
                        float(np.sum(rw * eta_s)) * inv_ns + lam_b * (bb - 1.0),
                        0.5 * float(np.sum(rw * sgn * eta_s)) * inv_ns + lam_d * db,
                    ],
                    dtype=np.float64,
                )
                return val, g

            x0_4 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
            v0_4 = _obj4(x0_4)[0]
            res = minimize(
                _obj4,
                x0_4,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-16.0, 16.0), (0.40, 2.50), (-0.80, 0.80)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
            )
            if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0_4 + 1e-12)):
                am_f, ad_f, bb_f, db_f = float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3])
                return float(np.clip(am_f - 0.5 * ad_f, -8.0, 8.0)), float(np.clip(am_f + 0.5 * ad_f, -8.0, 8.0)), bb_f, db_f
            return 0.0, 0.0, 1.0, 0.0

        oof_p: dict[tuple[str, float | None], np.ndarray] = {("identity", None): p_f.copy()}
        for cq in cap_opts:
            oof_p[("joint_shared_slope", cq)] = np.full(n, np.nan, dtype=np.float64)
            oof_p[("joint_shrunk_delta", cq)] = np.full(n, np.nan, dtype=np.float64)
        for fv in uniq:
            itr = cv_f != fv
            iva = cv_f == fv
            if int(np.sum(itr)) < 16 or min(int(np.sum(itr & m0)), int(np.sum(itr & m1))) < 4:
                for key in oof_p:
                    if key[0] != "identity":
                        oof_p[key][iva] = p_f[iva]
                continue
            for cq in cap_opts:
                w_itr = _arm_norm_subset(itr, cq)
                a0_3, a1_3, b_3, _ = _fit_joint_logit(eta_f[itr], a_arr[itr], y_arr[itr], w_itr, allow_delta=False)
                th_3 = np.where(m1[iva], a1_3 + b_3 * eta_f[iva], a0_3 + b_3 * eta_f[iva])
                oof_p[("joint_shared_slope", cq)][iva] = np.clip(expit(np.clip(th_3, -_LOGIT_CLIP, _LOGIT_CLIP)), eps, 1.0 - eps)

                a0_4, a1_4, b_4, d_4 = _fit_joint_logit(eta_f[itr], a_arr[itr], y_arr[itr], w_itr, allow_delta=True)
                b0_4, b1_4 = b_4 - 0.5 * d_4, b_4 + 0.5 * d_4
                th_4 = np.where(m1[iva], a1_4 + b1_4 * eta_f[iva], a0_4 + b0_4 * eta_f[iva])
                oof_p[("joint_shrunk_delta", cq)][iva] = np.clip(expit(np.clip(th_4, -_LOGIT_CLIP, _LOGIT_CLIP)), eps, 1.0 - eps)

        loss_row: dict[tuple[str, float | None], np.ndarray] = {}
        cv_losses_k: dict[tuple[str, float | None], float] = {}
        for key, pred_arr in oof_p.items():
            pc = np.clip(pred_arr, eps, 1.0 - eps)
            if outcome_type == "binary":
                loss_row[key] = w_all * (-(y_arr * np.log(pc) + (1.0 - y_arr) * np.log1p(-pc)))
            else:
                loss_row[key] = w_all * (y_arr - pc) ** 2
            cv_losses_k[key] = float(np.mean(loss_row[key]))
        cv_losses: dict[str, float] = {
            (nm if cq is None else f"{nm}_cap98"): val for (nm, cq), val in cv_losses_k.items()
        }

        chosen_key: tuple[str, float | None] = ("identity", None)
        best_l = cv_losses_k[chosen_key]
        for cq in cap_opts:
            k3 = ("joint_shared_slope", cq)
            imp3, z3 = _paired_improvement_z(loss_row[("identity", None)], loss_row[k3])
            if imp3 > 0.0 and z3 >= 0.5 and cv_losses_k[k3] < best_l - 1e-12:
                chosen_key = k3
                best_l = cv_losses_k[k3]
        base_for_4 = chosen_key
        z_req_4 = 1.0 if base_for_4[0] == "joint_shared_slope" else 0.75
        for cq in cap_opts:
            k4 = ("joint_shrunk_delta", cq)
            imp4, z4 = _paired_improvement_z(loss_row[base_for_4], loss_row[k4])
            if imp4 > 0.0 and z4 >= z_req_4 and cv_losses_k[k4] < best_l - 1e-12:
                chosen_key = k4
                best_l = cv_losses_k[k4]

        chosen, chosen_cap = chosen_key
        if chosen == "identity":
            if spec_out is not None:
                spec_out.clear()
                spec_out["arm0"] = {"kind": "smooth_identity", "logit_eps": eps}
                spec_out["arm1"] = {"kind": "smooth_identity", "logit_eps": eps}
            return (
                tuple(_smooth_interior_prob(e, eps=eps) for e in e0_list),
                tuple(_smooth_interior_prob(e, eps=eps) for e in e1_list),
                {"chosen": "identity", "cv_losses": cv_losses, "weight_cap_used": False},
            )
        w_fit = _arm_norm_subset(np.ones(n, dtype=bool), chosen_cap)
        a0_f, a1_f, b_f, d_f = _fit_joint_logit(eta_f, a_arr, y_arr, w_fit, allow_delta=(chosen == "joint_shrunk_delta"))
        b0_f, b1_f = b_f - 0.5 * d_f, b_f + 0.5 * d_f
        if spec_out is not None:
            spec_out.clear()
            spec_out["arm0"] = {"kind": "smooth_logit_affine", "a": float(a0_f), "b": float(b0_f), "logit_eps": eps, "logit_cap": _LOGIT_CLIP}
            spec_out["arm1"] = {"kind": "smooth_logit_affine", "a": float(a1_f), "b": float(b1_f), "logit_eps": eps, "logit_cap": _LOGIT_CLIP}
        out0 = tuple(
            np.clip(expit(np.clip(a0_f + b0_f * logit(_smooth_interior_prob(e, eps=eps)), -_LOGIT_CLIP, _LOGIT_CLIP)), eps, 1.0 - eps)
            for e in e0_list
        )
        out1 = tuple(
            np.clip(expit(np.clip(a1_f + b1_f * logit(_smooth_interior_prob(e, eps=eps)), -_LOGIT_CLIP, _LOGIT_CLIP)), eps, 1.0 - eps)
            for e in e1_list
        )
        return out0, out1, {
            "chosen": chosen,
            "a0": a0_f,
            "a1": a1_f,
            "beta": b_f,
            "delta_beta": d_f,
            "weight_cap_used": chosen_cap is not None,
            "cv_losses": cv_losses,
        }

    # Continuous: exact signed-affine-equivariant shared-slope GLS-Huber joint calibration
    if float(np.ptp(y_arr)) == 0.0:
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "const_y"}
    loc_y, sc_y = _robust_scale_relative(y_arr)
    m0_s = (u0_t - loc_y) / sc_y
    m1_s = (u1_t - loc_y) / sc_y
    m_f = np.where(m1, m1_s, m0_s)
    y_s = (y_arr - loc_y) / sc_y
    if float(np.std(m_f)) < 1e-8:
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "reason": "const_m"}

    def _fit_joint_cont(
        ms: np.ndarray, a_s: np.ndarray, ys: np.ndarray, ws: np.ndarray, allow_delta: bool
    ) -> tuple[float, float, float, float]:
        i1 = a_s >= 0.5
        i0 = ~i1
        r = ys - ms
        med_r = float(np.median(r))
        s_r = max(float(np.median(np.abs(r - med_r))) * _MAD_TO_SD, 1e-3)
        mc = np.clip(ms, -4.0, 4.0)
        D = np.column_stack([np.ones(len(ms), dtype=np.float64), mc, mc * mc])
        t_var = np.log(np.minimum(r * r, (5.0 * s_r) ** 2) + 0.1 * (s_r * s_r))
        sw = np.sqrt(ws)
        Dw = D * sw[:, None]
        G = Dw.T @ Dw + np.diag(np.array([1e-8, float(len(ms)) / 50.0, float(len(ms)) / 50.0], dtype=np.float64))
        try:
            th_v = np.linalg.solve(G, Dw.T @ (t_var * sw))
        except np.linalg.LinAlgError:
            th_v = np.array([float(np.mean(t_var)), 0.0, 0.0], dtype=np.float64)
        v_raw = np.exp(np.clip(D @ th_v, -12.0, 12.0)) if np.all(np.isfinite(th_v)) else np.ones(len(ms), dtype=np.float64)
        v_bar = max(float(np.mean(v_raw)), 1e-12)
        v_hat = np.clip(v_raw, 0.25 * v_bar, 4.0 * v_bar)
        t_rob = np.abs(r) / np.maximum(2.5 * np.sqrt(v_hat), 1e-8)
        u = (ws / v_hat) * np.minimum(1.0, 1.0 / np.maximum(t_rob, 1e-12))

        # Center predictors & responses within each arm using u-weights for exact arm-slope orthogonality
        u0_sum = max(float(np.sum(u[i0])), 1e-12)
        u1_sum = max(float(np.sum(u[i1])), 1e-12)
        m0_bar = float(np.sum(u[i0] * ms[i0]) / u0_sum)
        m1_bar = float(np.sum(u[i1] * ms[i1]) / u1_sum)
        y0_bar = float(np.sum(u[i0] * ys[i0]) / u0_sum)
        y1_bar = float(np.sum(u[i1] * ys[i1]) / u1_sum)
        dm = np.where(i1, ms - m1_bar, ms - m0_bar)
        dy = np.where(i1, ys - y1_bar, ys - y0_bar)
        u_tot = max(float(np.sum(u)), 1e-12)

        if not allow_delta:
            var_m = float(np.sum(u * dm * dm) / u_tot)
            cov_my = float(np.sum(u * dm * dy) / u_tot)
            beta = float(np.clip((cov_my + 1e-3) / (var_m + 1e-3), 0.25, 2.5)) if var_m > 1e-12 else 1.0
            db = 0.0
        else:
            sgn = np.where(i1, 0.5, -0.5)
            X_sl = np.column_stack([dm, sgn * dm])
            u_norm = u / u_tot
            A_mat = (X_sl * u_norm[:, None]).T @ X_sl + np.diag(np.array([1e-3, 0.05], dtype=np.float64))
            rhs = (X_sl * u_norm[:, None]).T @ dy + np.array([1e-3, 0.0], dtype=np.float64)
            try:
                sol = np.linalg.solve(A_mat, rhs)
            except np.linalg.LinAlgError:
                sol = np.array([1.0, 0.0], dtype=np.float64)
            beta = float(np.clip(sol[0], 0.25, 2.5)) if np.all(np.isfinite(sol)) else 1.0
            db = float(np.clip(sol[1], -0.60, 0.60)) if np.all(np.isfinite(sol)) else 0.0

        b0 = float(np.clip(beta - 0.5 * db, 0.25, 2.5))
        b1 = float(np.clip(beta + 0.5 * db, 0.25, 2.5))
        # Recenter intercepts strictly with pure covariate-shift weights ws
        w0_s = max(float(np.sum(ws[i0])), 1e-12)
        w1_s = max(float(np.sum(ws[i1])), 1e-12)
        a0 = float(np.sum(ws[i0] * (ys[i0] - b0 * ms[i0])) / w0_s)
        a1 = float(np.sum(ws[i1] * (ys[i1] - b1 * ms[i1])) / w1_s)
        return a0, a1, beta, db

    oof_c: dict[tuple[str, float | None], np.ndarray] = {("identity", None): m_f.copy()}
    for cq in cap_opts:
        oof_c[("joint_shared_gls", cq)] = np.full(n, np.nan, dtype=np.float64)
        oof_c[("joint_shrunk_delta_gls", cq)] = np.full(n, np.nan, dtype=np.float64)
    for fv in uniq:
        itr = cv_f != fv
        iva = cv_f == fv
        if int(np.sum(itr)) < 16 or min(int(np.sum(itr & m0)), int(np.sum(itr & m1))) < 4:
            for key in oof_c:
                if key[0] != "identity":
                    oof_c[key][iva] = m_f[iva]
            continue
        loc_i, sc_i = _robust_scale_relative(y_s[itr])
        mi_tr = (m_f[itr] - loc_i) / sc_i
        yi_tr = (y_s[itr] - loc_i) / sc_i
        mi_va = (m_f[iva] - loc_i) / sc_i
        for cq in cap_opts:
            w_itr = _arm_norm_subset(itr, cq)
            a0_3, a1_3, b_3, _ = _fit_joint_cont(mi_tr, a_arr[itr], yi_tr, w_itr, allow_delta=False)
            p_3 = np.where(m1[iva], a1_3 + b_3 * mi_va, a0_3 + b_3 * mi_va)
            oof_c[("joint_shared_gls", cq)][iva] = p_3 * sc_i + loc_i

            a0_4, a1_4, b_4, d_4 = _fit_joint_cont(mi_tr, a_arr[itr], yi_tr, w_itr, allow_delta=True)
            b0_4, b1_4 = float(np.clip(b_4 - 0.5 * d_4, 0.25, 2.5)), float(np.clip(b_4 + 0.5 * d_4, 0.25, 2.5))
            p_4 = np.where(m1[iva], a1_4 + b1_4 * mi_va, a0_4 + b0_4 * mi_va)
            oof_c[("joint_shrunk_delta_gls", cq)][iva] = p_4 * sc_i + loc_i

    mse_row_c = {key: w_all * (y_s - arr) ** 2 for key, arr in oof_c.items()}
    cv_losses_ck = {key: float(np.mean(arr)) for key, arr in mse_row_c.items()}
    cv_losses = {
        (nm if cq is None else f"{nm}_cap98"): val for (nm, cq), val in cv_losses_ck.items()
    }
    chosen_key = ("identity", None)
    best_l = cv_losses_ck[chosen_key]
    for cq in cap_opts:
        k3 = ("joint_shared_gls", cq)
        imp3, z3 = _paired_improvement_z(mse_row_c[("identity", None)], mse_row_c[k3])
        if imp3 > 0.0 and z3 >= 0.5 and cv_losses_ck[k3] < best_l - 1e-12:
            chosen_key = k3
            best_l = cv_losses_ck[k3]
    base_for_4 = chosen_key
    z_req_4 = 1.0 if base_for_4[0] == "joint_shared_gls" else 0.75
    for cq in cap_opts:
        k4 = ("joint_shrunk_delta_gls", cq)
        imp4, z4 = _paired_improvement_z(mse_row_c[base_for_4], mse_row_c[k4])
        if imp4 > 0.0 and z4 >= z_req_4 and cv_losses_ck[k4] < best_l - 1e-12:
            chosen_key = k4
            best_l = cv_losses_ck[k4]

    chosen, chosen_cap = chosen_key
    if chosen == "identity":
        if spec_out is not None:
            spec_out.clear()
            spec_out["arm0"] = {"kind": "identity", "clip_lo": None, "clip_hi": None}
            spec_out["arm1"] = {"kind": "identity", "clip_lo": None, "clip_hi": None}
        return tuple(e.copy() for e in e0_list), tuple(e.copy() for e in e1_list), {"chosen": "identity", "cv_losses": cv_losses, "weight_cap_used": False}
    w_fit = _arm_norm_subset(np.ones(n, dtype=bool), chosen_cap)
    a0_f, a1_f, b_f, d_f = _fit_joint_cont(m_f, a_arr, y_s, w_fit, allow_delta=(chosen == "joint_shrunk_delta_gls"))
    b0_f, b1_f = float(np.clip(b_f - 0.5 * d_f, 0.25, 2.5)), float(np.clip(b_f + 0.5 * d_f, 0.25, 2.5))
    if spec_out is not None:
        spec_out.clear()
        spec_out["arm0"] = {"kind": "scaled_affine", "a": float(a0_f), "b": float(b0_f), "loc": float(loc_y), "scale": float(sc_y)}
        spec_out["arm1"] = {"kind": "scaled_affine", "a": float(a1_f), "b": float(b1_f), "loc": float(loc_y), "scale": float(sc_y)}
    out0 = tuple((a0_f + b0_f * ((e - loc_y) / sc_y)) * sc_y + loc_y for e in e0_list)
    out1 = tuple((a1_f + b1_f * ((e - loc_y) / sc_y)) * sc_y + loc_y for e in e1_list)
    return out0, out1, {
        "chosen": chosen,
        "a0": a0_f,
        "a1": a1_f,
        "beta": b_f,
        "delta_beta": d_f,
        "weight_cap_used": chosen_cap is not None,
        "cv_losses": cv_losses,
    }


def stabilize_riesz_fold_refit_ess(
    alpha_va: np.ndarray,
    e_arm_va: np.ndarray,
    eta_clip: float,
    *,
    min_ess_ratio: float = 0.60,
    max_weight_share: float | None = None,
) -> tuple[np.ndarray, float]:
    """Label-free outer-fold Riesz weight ESS guard using strictly X_va-only propensities.

    Protects outer-fold cross-modal / RKHS Riesz refits against single-row tail extrapolation
    that crashes within-arm Kish ESS relative to the propensity-anchor weight ``1 / e_arm_va``.
    Computes the exact label-free expected within-arm Kish ESS under ``P(A = a | X_i) = e_a(X_i)``:
        ``ESS_exp(alpha; e) = (sum_i e_i * alpha_i)^2 / sum_i e_i * alpha_i^2``.
    Whenever ``ESS_exp(alpha_va) < min_ess_ratio * ESS_exp(anc_va)`` (or optional
    ``max_weight_share`` is exceeded), smoothly shrinks ``alpha_va`` toward ``anc_va`` by exact
    1D bisection ``(1 - th) * alpha_va + th * anc_va`` until all constraints are met.
    Exact ``0.0`` ``(A_va, Y_va)`` isolation, exact ``A <-> 1 - A`` swap symmetry when called
    identically on arms 0 and 1, and exact ``0.0`` query-batch independence.
    """
    al = np.asarray(alpha_va, dtype=np.float64).reshape(-1)
    ea = np.asarray(e_arm_va, dtype=np.float64).reshape(-1)
    if al.size == 0 or al.size != ea.size:
        return al.copy(), 0.0
    a_lo = 1.0 + max(float(eta_clip), 1e-4)
    a_max = min(1.0 / max(float(eta_clip), 1e-4), 50.0)
    ec = np.clip(ea, max(float(eta_clip), 1e-4), 1.0 - max(float(eta_clip), 1e-4))
    anc = np.clip(1.0 / ec, a_lo, a_max)
    al_c = np.where(np.isfinite(al), np.clip(al, a_lo, a_max), anc)

    def _exp_ess(w_vec: np.ndarray) -> float:
        num = float(np.sum(ec * w_vec))
        den = float(np.sum(ec * (w_vec * w_vec)))
        return (num * num) / max(den, 1e-12) if (math.isfinite(num) and math.isfinite(den) and den > 0.0) else 0.0

    def _share_ok(w_vec: np.ndarray) -> bool:
        if max_weight_share is None:
            return True
        ew = ec * w_vec
        tot = float(np.sum(ew))
        if tot <= 1e-12:
            return True
        return float(np.max(ew) / tot) <= float(max_weight_share) + 1e-12

    ess_anc = _exp_ess(anc)
    ess_al = _exp_ess(al_c)
    if ess_anc <= 1e-12 or (ess_al >= float(min_ess_ratio) * ess_anc and _share_ok(al_c)):
        return al_c, 0.0

    lo_th, hi_th = 0.0, 1.0
    target = float(min_ess_ratio) * ess_anc
    for _ in range(36):
        mid_th = 0.5 * (lo_th + hi_th)
        cand = (1.0 - mid_th) * al_c + mid_th * anc
        if _exp_ess(cand) >= target and _share_ok(cand):
            hi_th = mid_th
        else:
            lo_th = mid_th
    out = np.clip((1.0 - hi_th) * al_c + hi_th * anc, a_lo, a_max)
    return out, float(hi_th)


def fit_binary_outer_oof_shared_calibrator(
    u0_ctx: np.ndarray,
    u1_ctx: np.ndarray,
    A_ctx: np.ndarray,
    Y_ctx: np.ndarray,
    w0_ctx: np.ndarray | None,
    w1_ctx: np.ndarray | None,
    folds: np.ndarray | None,
    *,
    alpha_star: float,
    n_outer_folds: int = 5,
    inner_logit_diff_var: float = 0.0,
    use_r11_arm_calibration: bool = False,
    overlap_logit_var: float | None = None,
    logit_eps: float = 1e-4,
    fold_local_cv_penalties: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Stage-4 post-gate binary shared-slope OOF + Krogh-Vedelsby bagging calibrator.

    Corrects the two post-Stage-A sources of binary calibration error observed across both
    constant-contrast (``alpha_star <= 0``) and heterogeneous (``alpha_star > 0``) paths:
      1. Deployed-arm reconstruction attenuation and asymmetric tail curvature (``b0 = 0.5*(mu0 + mu1)``
         and ``b0 +/- 0.5*tau``);
      2. K-fold outer bagging logit-variance shrinkage on query predictions relative to
         1-fold outer-OOF predictions (estimated strictly on context via inner-fold logit
         differences ``inner_logit_diff_var``, ZERO query contact!).

    Compares nested shared-arm calibrators on outer-CV using joint proper-scoring evidence
    (weighted Bernoulli NLL and weighted Brier score with mutual non-degradation):
      - 1-slope symmetric Platt (``logit_platt``), stabilized by precision-scaled ridge and
        continuous James-Stein shrinkage ``z^2 / (z^2 + 0.25)``;
      - 2-slope asymmetric Beta calibration (``beta_cal``) when ``k_eff >= 25`` and outer-CV
        confirms genuine asymmetric tail improvement over symmetric Platt, shrinking asymmetry
        ``(b1 - b2)/2`` continuously via ``z_asym^2 / (z_asym^2 + 0.75)``;
    then applies strictly context-only Krogh-Vedelsby bagging de-attenuation ``kappa_bag``.
    Returns ``(transform_spec_dict_or_None, diag_dict)`` using existing ``logit_platt`` or
    ``beta_cal`` specs (100% ``.fit()/.predict()/.save()/.load()`` compatible, exact
    ``A <-> 1 - A`` & ``Y <-> 1 - Y`` equivariant, exact ``0.0`` query-batch independent).
    """
    u0 = np.asarray(u0_ctx, dtype=np.float64).reshape(-1)
    u1 = np.asarray(u1_ctx, dtype=np.float64).reshape(-1)
    a_arr = np.asarray(A_ctx, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(Y_ctx, dtype=np.float64).reshape(-1)
    n = int(y_arr.size)
    m0 = a_arr < 0.5
    m1 = ~m0
    n0, n1 = int(np.sum(m0)), int(np.sum(m1))
    if (
        n < 36
        or min(n0, n1) < 12
        or not (np.all(np.isfinite(u0)) and np.all(np.isfinite(u1)) and np.all(np.isfinite(y_arr)))
        or float(np.std(y_arr)) <= 1e-12
    ):
        return None, {"active": False, "reason": "insufficient_support"}

    eps = float(logit_eps)
    is_const = bool(float(alpha_star) <= 0.0)
    if is_const:
        p_f = np.clip(_smooth_interior_prob(0.5 * (u0 + u1), eps=eps), eps, 1.0 - eps)
        lp_all = np.log(p_f)
        lq_all = np.log1p(-p_f)
        lp_bar = float(np.mean(lp_all))
        lq_bar = float(np.mean(lq_all))
        eta_f = lp_all - lq_all
        v_tot = float(np.var(eta_f))
        z_c0 = lp_bar - lq_bar
        z_c1 = z_c0
        v_tot0 = v_tot
        v_tot1 = v_tot
        dz_arm_all = eta_f - z_c0
    else:
        p0_c = np.clip(_smooth_interior_prob(u0, eps=eps), eps, 1.0 - eps)
        p1_c = np.clip(_smooth_interior_prob(u1, eps=eps), eps, 1.0 - eps)
        lp0, lq0 = np.log(p0_c), np.log1p(-p0_c)
        lp1, lq1 = np.log(p1_c), np.log1p(-p1_c)
        lp_bar = 0.5 * (float(np.mean(lp0)) + float(np.mean(lp1)))
        lq_bar = 0.5 * (float(np.mean(lq0)) + float(np.mean(lq1)))
        lp_all = np.where(m1, lp1, lp0)
        lq_all = np.where(m1, lq1, lq0)
        eta0 = lp0 - lq0
        eta1 = lp1 - lq1
        eta_f = lp_all - lq_all
        z_c0 = float(np.mean(eta0))
        z_c1 = float(np.mean(eta1))
        v_tot0 = float(np.var(eta0))
        v_tot1 = float(np.var(eta1))
        v_tot = 0.5 * (v_tot0 + v_tot1)
        dz_arm_all = np.where(m1, eta1 - z_c1, eta0 - z_c0)

    z_c = lp_bar - lq_bar
    if (not math.isfinite(v_tot)) or v_tot <= 1e-6 or float(np.std(eta_f)) <= 1e-4:
        return None, {"active": False, "reason": "near_constant_logit"}

    w0_raw = np.ones(n, dtype=np.float64) if (w0_ctx is None or len(w0_ctx) != n) else np.asarray(w0_ctx, dtype=np.float64)
    w1_raw = np.ones(n, dtype=np.float64) if (w1_ctx is None or len(w1_ctx) != n) else np.asarray(w1_ctx, dtype=np.float64)
    w_all = np.ones(n, dtype=np.float64)
    w_all[m0], _ = _normalize_arm_weights(w0_raw[m0], n0, cap_quantile=0.95)
    w_all[m1], _ = _normalize_arm_weights(w1_raw[m1], n1, cap_quantile=0.95)
    w_all /= max(float(np.mean(w_all)), 1e-12)

    pos_m = y_arr > 0.5
    wp_all, wn_all = w_all[pos_m], w_all[~pos_m]
    k_eff = min(
        float((np.sum(wp_all) ** 2) / max(float(np.sum(wp_all * wp_all)), 1e-12)) if wp_all.size > 0 else 0.0,
        float((np.sum(wn_all) ** 2) / max(float(np.sum(wn_all * wn_all)), 1e-12)) if wn_all.size > 0 else 0.0,
    )
    if k_eff < 10.0:
        return None, {"active": False, "reason": "low_k_eff", "k_eff": float(k_eff)}

    lam_b = max(2e-3, 0.20 / max(k_eff, 20.0))
    lam_bdiff = 3.0 * lam_b
    lam_db_arm = max(0.01, 0.80 / max(k_eff, 20.0))
    lam_nl_sp = max(2e-3, 0.25 / max(k_eff, 25.0))
    lam_a = 1e-4
    b_lo, b_hi = (0.55, 2.25)
    beta_eligible = bool(k_eff >= 25.0 and min(n0, n1) >= 24)
    diff_eligible = bool(
        use_r11_arm_calibration
        and (not is_const)
        and k_eff >= 25.0
        and min(n0, n1) >= 24
        and v_tot0 > 1e-6
        and v_tot1 > 1e-6
    )
    spline_eligible = bool(use_r11_arm_calibration and k_eff >= 25.0 and min(n0, n1) >= 24)

    lp_c = lp_all - lp_bar
    lq_c = lq_all - lq_bar
    dz_all = lp_c - lq_c
    s_eta_sp = max(math.sqrt(max(v_tot, 0.0)), 0.25)
    if spline_eligible:
        if is_const:
            B_all = _monotone_ispline_basis_from_u(dz_all / s_eta_sp)
            i_bars_sp = np.mean(B_all, axis=0)
        else:
            B0_sp = _monotone_ispline_basis_from_u(((lp0 - lq0) - z_c) / s_eta_sp)
            B1_sp = _monotone_ispline_basis_from_u(((lp1 - lq1) - z_c) / s_eta_sp)
            i_bars_sp = 0.5 * (np.mean(B0_sp, axis=0) + np.mean(B1_sp, axis=0))
            B_all = np.where(m1[:, None], B1_sp, B0_sp)
        Bc_all = s_eta_sp * (B_all - i_bars_sp[None, :])
    else:
        i_bars_sp = np.zeros(4, dtype=np.float64)
        Bc_all = np.zeros((n, 4), dtype=np.float64)

    def _fit_ic_only(dz_i: np.ndarray, a_i: np.ndarray, y_i: np.ndarray, w_i: np.ndarray) -> tuple[float, float]:
        inv_ni = 1.0 / float(max(len(y_i), 1))
        sgn_i = np.where(a_i >= 0.5, 1.0, -1.0)

        def _solve_ic(dz_v: np.ndarray, y_v: np.ndarray) -> tuple[float, float]:
            def _obj_ic(par: np.ndarray) -> tuple[float, np.ndarray]:
                am, ad = float(par[0]), float(par[1])
                th = am + 0.5 * ad * sgn_i + dz_v
                p = expit(th)
                rw = w_i * (p - y_v)
                val = float(np.sum(w_i * (np.logaddexp(0.0, th) - y_v * th))) * inv_ni + 0.5 * lam_a * (
                    2.0 * am * am + 0.5 * ad * ad
                )
                g = np.array(
                    [
                        float(np.sum(rw)) * inv_ni + 2.0 * lam_a * am,
                        0.5 * float(np.sum(rw * sgn_i)) * inv_ni + 0.5 * lam_a * ad,
                    ],
                    dtype=np.float64,
                )
                return val, g

            r_ic = minimize(
                _obj_ic,
                np.zeros(2, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-16.0, 16.0)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 150},
            )
            if np.all(np.isfinite(r_ic.x)):
                return float(r_ic.x[0]), float(r_ic.x[1])
            return 0.0, 0.0

        am_f, ad_f = _solve_ic(dz_i, y_i)
        am_r, ad_r = _solve_ic(-dz_i, 1.0 - y_i)
        return 0.5 * (am_f - am_r), 0.5 * (ad_f - ad_r)

    def _fit_shared_slope_one(
        dz_s: np.ndarray, a_s: np.ndarray, y_s: np.ndarray, w_s: np.ndarray, lam_b_v: float
    ) -> tuple[float, float, float]:
        inv_ns = 1.0 / float(max(len(y_s), 1))
        sgn = np.where(a_s >= 0.5, 1.0, -1.0)

        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            am, ad, bb = float(par[0]), float(par[1]), float(par[2])
            th = am + 0.5 * ad * sgn + bb * dz_s
            p = expit(th)
            rw = w_s * (p - y_s)
            val = (
                float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                + 0.5 * lam_b_v * (bb - 1.0) ** 2
            )
            g = np.array(
                [
                    float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                    0.5 * float(np.sum(rw * sgn)) * inv_ns + 0.5 * lam_a * ad,
                    float(np.sum(rw * dz_s)) * inv_ns + lam_b_v * (bb - 1.0),
                ],
                dtype=np.float64,
            )
            return val, g

        x0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v0 = _obj(x0)[0]
        res = minimize(
            _obj,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0), (-16.0, 16.0), (b_lo, b_hi)],
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
        )
        if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0 + 1e-12)):
            return float(res.x[0]), float(res.x[1]), float(np.clip(res.x[2], b_lo, b_hi))
        return 0.0, 0.0, 1.0

    def _fit_shared_slope_sym(
        dz_s: np.ndarray, a_s: np.ndarray, y_s: np.ndarray, w_s: np.ndarray, lam_b_v: float
    ) -> tuple[float, float, float]:
        if use_r11_arm_calibration:
            am1, ad1, b1 = _fit_shared_slope_one(dz_s, a_s, y_s, w_s, lam_b_v)
            am2, ad2, b2 = _fit_shared_slope_one(-dz_s, a_s, 1.0 - y_s, w_s, lam_b_v)
            am3, ad3, b3 = _fit_shared_slope_one(dz_s, 1.0 - a_s, y_s, w_s, lam_b_v)
            am4, ad4, b4 = _fit_shared_slope_one(-dz_s, 1.0 - a_s, 1.0 - y_s, w_s, lam_b_v)
            return (
                0.25 * ((am1 - am2) + (am3 - am4)),
                0.25 * ((ad1 - ad2) - (ad3 - ad4)),
                0.25 * (b1 + b2 + b3 + b4),
            )
        am_f, ad_f, b_f = _fit_shared_slope_one(dz_s, a_s, y_s, w_s, lam_b_v)
        am_r, ad_r, b_r = _fit_shared_slope_one(-dz_s, a_s, 1.0 - y_s, w_s, lam_b_v)
        return 0.5 * (am_f - am_r), 0.5 * (ad_f - ad_r), 0.5 * (b_f + b_r)

    def _fit_shared_beta_one(
        lp_s: np.ndarray,
        lq_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_bdiff_v: float,
    ) -> tuple[float, float, float, float]:
        inv_ns = 1.0 / float(max(len(y_s), 1))
        sgn = np.where(a_s >= 0.5, 1.0, -1.0)

        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            am, ad, b1, b2 = float(par[0]), float(par[1]), float(par[2]), float(par[3])
            th = am + 0.5 * ad * sgn + b1 * lp_s - b2 * lq_s
            p = expit(th)
            rw = w_s * (p - y_s)
            b_mid = 0.5 * (b1 + b2)
            b_diff = b1 - b2
            val = (
                float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                + 0.5 * lam_b_v * (b_mid - 1.0) ** 2
                + 0.5 * lam_bdiff_v * b_diff * b_diff
            )
            g = np.array(
                [
                    float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                    0.5 * float(np.sum(rw * sgn)) * inv_ns + 0.5 * lam_a * ad,
                    float(np.sum(rw * lp_s)) * inv_ns + 0.5 * lam_b_v * (b_mid - 1.0) + lam_bdiff_v * b_diff,
                    -float(np.sum(rw * lq_s)) * inv_ns + 0.5 * lam_b_v * (b_mid - 1.0) - lam_bdiff_v * b_diff,
                ],
                dtype=np.float64,
            )
            return val, g

        x0 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        v0 = _obj(x0)[0]
        res = minimize(
            _obj,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0), (-16.0, 16.0), (b_lo, b_hi), (b_lo, b_hi)],
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 250},
        )
        if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0 + 1e-12)):
            return (
                float(res.x[0]),
                float(res.x[1]),
                float(np.clip(res.x[2], b_lo, b_hi)),
                float(np.clip(res.x[3], b_lo, b_hi)),
            )
        return 0.0, 0.0, 1.0, 1.0

    def _fit_shared_beta_sym(
        lp_s: np.ndarray,
        lq_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_bdiff_v: float,
    ) -> tuple[float, float, float, float]:
        am_f, ad_f, b1_f, b2_f = _fit_shared_beta_one(lp_s, lq_s, a_s, y_s, w_s, lam_b_v, lam_bdiff_v)
        am_r, ad_r, b1_r, b2_r = _fit_shared_beta_one(lq_s, lp_s, a_s, 1.0 - y_s, w_s, lam_b_v, lam_bdiff_v)
        return (
            0.5 * (am_f - am_r),
            0.5 * (ad_f - ad_r),
            0.5 * (b1_f + b2_r),
            0.5 * (b2_f + b1_r),
        )

    def _fit_shared_spline_one(
        dz_s: np.ndarray,
        Bc_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_nl_sp_v: float,
    ) -> tuple[float, float, float, np.ndarray]:
        n_s = max(int(len(y_s)), 1)
        inv_ns = 1.0 / float(n_s)
        sgn = np.where(a_s >= 0.5, 1.0, -1.0)
        X_des = np.column_stack([np.ones(n_s, dtype=np.float64), 0.5 * sgn, dz_s, Bc_s])
        x_prior = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pen_diag = np.array([2.0 * lam_a, 0.5 * lam_a, lam_b_v, lam_nl_sp_v, lam_nl_sp_v, lam_nl_sp_v, lam_nl_sp_v], dtype=np.float64)
        lo_s = np.array([-8.0, -16.0, 0.15, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        hi_s = np.array([8.0, 16.0, b_hi, 6.0, 6.0, 6.0, 6.0], dtype=np.float64)

        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            th = X_des @ par
            p = expit(th)
            rw = w_s * (p - y_s)
            diff_p = par - x_prior
            val = float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns + 0.5 * float(np.sum(pen_diag * diff_p * diff_p))
            g = (X_des.T @ rw) * inv_ns + pen_diag * diff_p
            return val, g

        def _vgh(par: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            th = X_des @ par
            p = expit(th)
            rw = w_s * (p - y_s)
            wt = w_s * p * (1.0 - p)
            diff_p = par - x_prior
            val = float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns + 0.5 * float(np.sum(pen_diag * diff_p * diff_p))
            g = (X_des.T @ rw) * inv_ns + pen_diag * diff_p
            H = (X_des.T * wt[None, :]) @ X_des * inv_ns + np.diag(pen_diag)
            return val, g, H

        v0 = _obj(x_prior)[0]
        bounds = [(float(lo_s[j]), float(hi_s[j])) for j in range(7)]
        res = minimize(
            _obj,
            x_prior,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 400},
        )
        if np.all(np.isfinite(res.x)):
            x_pol = _projected_newton_box_polish(res.x, _vgh, lo_s, hi_s, max_iter=10)
            v_pol = _obj(x_pol)[0]
            if math.isfinite(v_pol) and v_pol <= v0 + 1e-12:
                return float(x_pol[0]), float(x_pol[1]), float(x_pol[2]), x_pol[3:7].copy()
        return 0.0, 0.0, 1.0, np.zeros(4, dtype=np.float64)

    def _fit_shared_spline_sym(
        dz_s: np.ndarray,
        Bc_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_nl_sp_v: float,
    ) -> tuple[float, float, float, np.ndarray]:
        am1, ad1, c0_1, cc_1 = _fit_shared_spline_one(dz_s, Bc_s, a_s, y_s, w_s, lam_b_v, lam_nl_sp_v)
        am2, ad2, c0_2, cc_2 = _fit_shared_spline_one(-dz_s, -Bc_s[:, ::-1], a_s, 1.0 - y_s, w_s, lam_b_v, lam_nl_sp_v)
        am3, ad3, c0_3, cc_3 = _fit_shared_spline_one(dz_s, Bc_s, 1.0 - a_s, y_s, w_s, lam_b_v, lam_nl_sp_v)
        am4, ad4, c0_4, cc_4 = _fit_shared_spline_one(-dz_s, -Bc_s[:, ::-1], 1.0 - a_s, 1.0 - y_s, w_s, lam_b_v, lam_nl_sp_v)
        return (
            0.25 * ((am1 - am2) + (am3 - am4)),
            0.25 * ((ad1 - ad2) - (ad3 - ad4)),
            0.25 * (c0_1 + c0_2 + c0_3 + c0_4),
            0.25 * (cc_1 + cc_2[::-1] + cc_3 + cc_4[::-1]),
        )

    def _fit_arm_diff_slope_one(
        dz_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_db_arm_v: float,
    ) -> tuple[float, float, float, float]:
        inv_ns = 1.0 / float(max(len(y_s), 1))
        sgn = np.where(a_s >= 0.5, 1.0, -1.0)

        def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            am, ad, bm, db = float(par[0]), float(par[1]), float(par[2]), float(par[3])
            b_row = bm + 0.5 * db * sgn
            th = am + 0.5 * ad * sgn + b_row * dz_s
            p = expit(th)
            rw = w_s * (p - y_s)
            val = (
                float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                + 0.5 * lam_b_v * (bm - 1.0) ** 2
                + 0.5 * lam_db_arm_v * db * db
            )
            g = np.array(
                [
                    float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                    0.5 * float(np.sum(rw * sgn)) * inv_ns + 0.5 * lam_a * ad,
                    float(np.sum(rw * dz_s)) * inv_ns + lam_b_v * (bm - 1.0),
                    0.5 * float(np.sum(rw * sgn * dz_s)) * inv_ns + lam_db_arm_v * db,
                ],
                dtype=np.float64,
            )
            return val, g

        x0 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        v0 = _obj(x0)[0]
        res = minimize(
            _obj,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0), (-16.0, 16.0), (0.40, b_hi), (-1.50, 1.50)],
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 250},
        )
        if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0 + 1e-12)):
            return (
                float(res.x[0]),
                float(res.x[1]),
                float(np.clip(res.x[2], 0.40, b_hi)),
                float(np.clip(res.x[3], -1.50, 1.50)),
            )
        return 0.0, 0.0, 1.0, 0.0

    def _fit_arm_diff_slope_sym(
        dz_s: np.ndarray,
        a_s: np.ndarray,
        y_s: np.ndarray,
        w_s: np.ndarray,
        lam_b_v: float,
        lam_db_arm_v: float,
    ) -> tuple[float, float, float, float]:
        am1, ad1, bm1, db1 = _fit_arm_diff_slope_one(dz_s, a_s, y_s, w_s, lam_b_v, lam_db_arm_v)
        am2, ad2, bm2, db2 = _fit_arm_diff_slope_one(-dz_s, a_s, 1.0 - y_s, w_s, lam_b_v, lam_db_arm_v)
        am3, ad3, bm3, db3 = _fit_arm_diff_slope_one(dz_s, 1.0 - a_s, y_s, w_s, lam_b_v, lam_db_arm_v)
        am4, ad4, bm4, db4 = _fit_arm_diff_slope_one(-dz_s, 1.0 - a_s, 1.0 - y_s, w_s, lam_b_v, lam_db_arm_v)
        return (
            0.25 * ((am1 - am2) + (am3 - am4)),
            0.25 * ((ad1 - ad2) - (ad3 - ad4)),
            0.25 * (bm1 + bm2 + bm3 + bm4),
            0.25 * ((db1 + db2) - (db3 + db4)),
        )

    cv_f = _make_arm_cv_folds(folds, y_arr, is_binary=True)
    uniq = np.unique(cv_f)
    if len(uniq) < 2:
        return None, {"active": False, "reason": "single_cv_fold"}

    oof_id = np.full(n, np.nan, dtype=np.float64)
    oof_cal = np.full(n, np.nan, dtype=np.float64)
    oof_beta = np.full(n, np.nan, dtype=np.float64)
    oof_diff = np.full(n, np.nan, dtype=np.float64)
    oof_spline = np.full(n, np.nan, dtype=np.float64)
    for fv in uniq:
        itr = cv_f != fv
        iva = cv_f == fv
        n_tr_f = int(np.sum(itr))
        n0_tr_f = int(np.sum(itr & m0))
        n1_tr_f = int(np.sum(itr & m1))
        if n_tr_f < 16 or min(n0_tr_f, n1_tr_f) < 4:
            if fold_local_cv_penalties and use_r11_arm_calibration:
                if min(n0_tr_f, n1_tr_f) > 0:
                    y_itr_fb = y_arr[itr]
                    m0_fb, m1_fb = m0[itr], m1[itr]
                    y0_fb, y1_fb = y_itr_fb[m0_fb], y_itr_fb[m1_fb]
                    p_edge_fb = min(
                        float(np.mean(y0_fb)),
                        float(np.mean(1.0 - y0_fb)),
                        float(np.mean(y1_fb)),
                        float(np.mean(1.0 - y1_fb)),
                    )
                    eps_fb = r11_binary_logit_eps(p_edge_fb, 0.5)
                else:
                    eps_fb = 1e-4
                if is_const:
                    p_va_fb = np.clip(_smooth_interior_prob(0.5 * (u0[iva] + u1[iva]), eps=eps_fb), eps_fb, 1.0 - eps_fb)
                else:
                    p0_va_fb = np.clip(_smooth_interior_prob(u0[iva], eps=eps_fb), eps_fb, 1.0 - eps_fb)
                    p1_va_fb = np.clip(_smooth_interior_prob(u1[iva], eps=eps_fb), eps_fb, 1.0 - eps_fb)
                    p_va_fb = np.where(m1[iva], p1_va_fb, p0_va_fb)
                eta_va_fb = np.log(p_va_fb) - np.log1p(-p_va_fb)
                p_fb = np.clip(expit(np.clip(eta_va_fb, -_LOGIT_CLIP, _LOGIT_CLIP)), _BIN_EPS, 1.0 - _BIN_EPS)
            else:
                p_fb = np.clip(expit(np.clip(eta_f[iva], -_LOGIT_CLIP, _LOGIT_CLIP)), _BIN_EPS, 1.0 - _BIN_EPS)
            oof_id[iva] = p_fb
            oof_cal[iva] = p_fb
            oof_beta[iva] = p_fb
            oof_diff[iva] = p_fb
            oof_spline[iva] = p_fb
            continue
        sgn_iva = np.where(a_arr[iva] >= 0.5, 1.0, -1.0)
        if fold_local_cv_penalties:
            # ASTRA11-M2-P0-05 & ASTRA11-M2-C2-P0-02: Compute ALL fold-local weight normalizations,
            # outcome-dependent binary margin `eps_tr`, smooth interior transforms, centering/scaling,
            # effective sample sizes, regularizers, and candidate eligibility strictly on `itr`
            # (ZERO validation-fold label, arm, weight, margin, or logit-distribution leakage!).
            m0_tr_f = m0[itr]
            m1_tr_f = m1[itr]
            m1_va_f = m1[iva]
            w_itr = np.ones(n_tr_f, dtype=np.float64)
            w_itr[m0_tr_f], _ = _normalize_arm_weights(w0_raw[itr][m0_tr_f], n0_tr_f, cap_quantile=0.95)
            w_itr[m1_tr_f], _ = _normalize_arm_weights(w1_raw[itr][m1_tr_f], n1_tr_f, cap_quantile=0.95)
            w_itr /= max(float(np.mean(w_itr)), 1e-12)

            y_itr = y_arr[itr]
            pos_itr = y_itr > 0.5
            wp_tr, wn_tr = w_itr[pos_itr], w_itr[~pos_itr]
            k_eff_tr = min(
                float((np.sum(wp_tr) ** 2) / max(float(np.sum(wp_tr * wp_tr)), 1e-12)) if wp_tr.size > 0 else 0.0,
                float((np.sum(wn_tr) ** 2) / max(float(np.sum(wn_tr * wn_tr)), 1e-12)) if wn_tr.size > 0 else 0.0,
            )
            if use_r11_arm_calibration:
                w0_tr_f = w_itr[m0_tr_f]
                w1_tr_f = w_itr[m1_tr_f]
                y0_tr_f = y_itr[m0_tr_f]
                y1_tr_f = y_itr[m1_tr_f]
                s0_w = max(float(np.sum(w0_tr_f)), 1e-12)
                s1_w = max(float(np.sum(w1_tr_f)), 1e-12)
                # Exact A <-> 1-A and Y <-> 1-Y symmetric edge prevalence strictly on `itr`!
                p_edge_tr = min(
                    float(np.sum(w0_tr_f * y0_tr_f)) / s0_w,
                    float(np.sum(w0_tr_f * (1.0 - y0_tr_f))) / s0_w,
                    float(np.sum(w1_tr_f * y1_tr_f)) / s1_w,
                    float(np.sum(w1_tr_f * (1.0 - y1_tr_f))) / s1_w,
                )
                eps_tr = r11_binary_logit_eps(p_edge_tr, 0.5)
                if is_const:
                    p_tr_f = np.clip(_smooth_interior_prob(0.5 * (u0[itr] + u1[itr]), eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    p_va_f = np.clip(_smooth_interior_prob(0.5 * (u0[iva] + u1[iva]), eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    lp_tr_f, lq_tr_f = np.log(p_tr_f), np.log1p(-p_tr_f)
                    lp_va_f, lq_va_f = np.log(p_va_f), np.log1p(-p_va_f)
                    eta_tr_f = lp_tr_f - lq_tr_f
                    eta_va_f = lp_va_f - lq_va_f
                else:
                    p0_tr_f = np.clip(_smooth_interior_prob(u0[itr], eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    p1_tr_f = np.clip(_smooth_interior_prob(u1[itr], eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    p0_va_f = np.clip(_smooth_interior_prob(u0[iva], eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    p1_va_f = np.clip(_smooth_interior_prob(u1[iva], eps=eps_tr), eps_tr, 1.0 - eps_tr)
                    lp0_tr_f, lq0_tr_f = np.log(p0_tr_f), np.log1p(-p0_tr_f)
                    lp1_tr_f, lq1_tr_f = np.log(p1_tr_f), np.log1p(-p1_tr_f)
                    lp0_va_f, lq0_va_f = np.log(p0_va_f), np.log1p(-p0_va_f)
                    lp1_va_f, lq1_va_f = np.log(p1_va_f), np.log1p(-p1_va_f)
                    lp_tr_f = np.where(m1_tr_f, lp1_tr_f, lp0_tr_f)
                    lq_tr_f = np.where(m1_tr_f, lq1_tr_f, lq0_tr_f)
                    lp_va_f = np.where(m1_va_f, lp1_va_f, lp0_va_f)
                    lq_va_f = np.where(m1_va_f, lq1_va_f, lq0_va_f)
                    eta0_tr_f, eta1_tr_f = lp0_tr_f - lq0_tr_f, lp1_tr_f - lq1_tr_f
                    eta0_va_f, eta1_va_f = lp0_va_f - lq0_va_f, lp1_va_f - lq1_va_f
                    eta_tr_f = lp_tr_f - lq_tr_f
                    eta_va_f = lp_va_f - lq_va_f
            else:
                lp_tr_f, lq_tr_f = lp_all[itr], lq_all[itr]
                lp_va_f, lq_va_f = lp_all[iva], lq_all[iva]
                eta_tr_f, eta_va_f = eta_f[itr], eta_f[iva]
                if not is_const:
                    lp0_tr_f, lq0_tr_f = lp0[itr], lq0[itr]
                    lp1_tr_f, lq1_tr_f = lp1[itr], lq1[itr]
                    eta0_tr_f, eta1_tr_f = eta0[itr], eta1[itr]
                    eta0_va_f, eta1_va_f = eta0[iva], eta1[iva]

            if is_const:
                lp_bar_tr = float(np.mean(lp_tr_f))
                lq_bar_tr = float(np.mean(lq_tr_f))
                z_c_tr = lp_bar_tr - lq_bar_tr
                v_tot_tr = float(np.var(eta_tr_f))
                v_tot0_tr = v_tot_tr
                v_tot1_tr = v_tot_tr
                dz_arm_tr = eta_tr_f - z_c_tr
                dz_arm_va = eta_va_f - z_c_tr
            else:
                lp_bar_tr = 0.5 * (float(np.mean(lp0_tr_f)) + float(np.mean(lp1_tr_f)))
                lq_bar_tr = 0.5 * (float(np.mean(lq0_tr_f)) + float(np.mean(lq1_tr_f)))
                z_c_tr = lp_bar_tr - lq_bar_tr
                z_c0_tr = float(np.mean(eta0_tr_f))
                z_c1_tr = float(np.mean(eta1_tr_f))
                v_tot0_tr = float(np.var(eta0_tr_f))
                v_tot1_tr = float(np.var(eta1_tr_f))
                v_tot_tr = 0.5 * (v_tot0_tr + v_tot1_tr)
                dz_arm_tr = np.where(m1_tr_f, eta1_tr_f - z_c1_tr, eta0_tr_f - z_c0_tr)
                dz_arm_va = np.where(m1_va_f, eta1_va_f - z_c1_tr, eta0_va_f - z_c0_tr)

            if (
                (not math.isfinite(v_tot_tr))
                or v_tot_tr <= 1e-6
                or float(np.std(eta_tr_f)) <= 1e-4
                or float(np.std(y_itr)) <= 1e-12
                or k_eff_tr < 4.0
            ):
                p_fb = np.clip(expit(np.clip(eta_va_f, -_LOGIT_CLIP, _LOGIT_CLIP)), _BIN_EPS, 1.0 - _BIN_EPS)
                oof_id[iva] = p_fb
                oof_cal[iva] = p_fb
                oof_beta[iva] = p_fb
                oof_diff[iva] = p_fb
                oof_spline[iva] = p_fb
                continue

            lp_c_tr = lp_tr_f - lp_bar_tr
            lq_c_tr = lq_tr_f - lq_bar_tr
            lp_c_va = lp_va_f - lp_bar_tr
            lq_c_va = lq_va_f - lq_bar_tr
            dz_tr = lp_c_tr - lq_c_tr
            dz_va = lp_c_va - lq_c_va

            lam_b_tr = max(2e-3, 0.20 / max(k_eff_tr, 20.0))
            lam_bdiff_tr = 3.0 * lam_b_tr
            lam_db_arm_tr = max(0.01, 0.80 / max(k_eff_tr, 20.0))
            lam_nl_sp_tr = max(2e-3, 0.25 / max(k_eff_tr, 25.0))
            beta_elig_tr = bool(k_eff_tr >= 20.0 and min(n0_tr_f, n1_tr_f) >= 18)
            diff_elig_tr = bool(
                use_r11_arm_calibration
                and (not is_const)
                and k_eff_tr >= 20.0
                and min(n0_tr_f, n1_tr_f) >= 18
                and v_tot0_tr > 1e-6
                and v_tot1_tr > 1e-6
            )
            spline_elig_tr = bool(use_r11_arm_calibration and k_eff_tr >= 20.0 and min(n0_tr_f, n1_tr_f) >= 18)
            if spline_elig_tr:
                s_eta_sp_tr = max(math.sqrt(max(v_tot_tr, 0.0)), 0.25)
                if is_const:
                    B_tr_f = _monotone_ispline_basis_from_u(dz_tr / s_eta_sp_tr)
                    B_va_f = _monotone_ispline_basis_from_u(dz_va / s_eta_sp_tr)
                    i_bars_sp_tr = np.mean(B_tr_f, axis=0)
                else:
                    B0_tr_f = _monotone_ispline_basis_from_u((eta0_tr_f - z_c_tr) / s_eta_sp_tr)
                    B1_tr_f = _monotone_ispline_basis_from_u((eta1_tr_f - z_c_tr) / s_eta_sp_tr)
                    i_bars_sp_tr = 0.5 * (np.mean(B0_tr_f, axis=0) + np.mean(B1_tr_f, axis=0))
                    B_tr_f = np.where(m1_tr_f[:, None], B1_tr_f, B0_tr_f)
                    B0_va_f = _monotone_ispline_basis_from_u((eta0_va_f - z_c_tr) / s_eta_sp_tr)
                    B1_va_f = _monotone_ispline_basis_from_u((eta1_va_f - z_c_tr) / s_eta_sp_tr)
                    B_va_f = np.where(m1_va_f[:, None], B1_va_f, B0_va_f)
                Bc_tr = s_eta_sp_tr * (B_tr_f - i_bars_sp_tr[None, :])
                Bc_va = s_eta_sp_tr * (B_va_f - i_bars_sp_tr[None, :])
            else:
                Bc_tr = np.zeros((n_tr_f, 4), dtype=np.float64)
                Bc_va = np.zeros((int(np.sum(iva)), 4), dtype=np.float64)
        else:
            # Archival Round 10 path (preserves exact 0.0 ULP M1 Lock parity for round10_unified/default)
            w_itr = w_all[itr] / max(float(np.mean(w_all[itr])), 1e-12)
            lp_c_tr, lp_c_va = lp_c[itr], lp_c[iva]
            lq_c_tr, lq_c_va = lq_c[itr], lq_c[iva]
            dz_tr, dz_va = dz_all[itr], dz_all[iva]
            dz_arm_tr, dz_arm_va = dz_arm_all[itr], dz_arm_all[iva]
            Bc_tr, Bc_va = Bc_all[itr], Bc_all[iva]
            lam_b_tr, lam_bdiff_tr, lam_db_arm_tr, lam_nl_sp_tr = lam_b, lam_bdiff, lam_db_arm, lam_nl_sp
            beta_elig_tr, diff_elig_tr, spline_elig_tr = beta_eligible, diff_eligible, spline_eligible

        am0, ad0 = _fit_ic_only(dz_tr, a_arr[itr], y_arr[itr], w_itr)
        oof_id[iva] = np.clip(
            expit(np.clip(am0 + 0.5 * ad0 * sgn_iva + dz_va, -_LOGIT_CLIP, _LOGIT_CLIP)),
            _BIN_EPS,
            1.0 - _BIN_EPS,
        )

        am_c, ad_c, b_c_i = _fit_shared_slope_sym(dz_tr, a_arr[itr], y_arr[itr], w_itr, lam_b_tr)
        oof_cal[iva] = np.clip(
            expit(np.clip(am_c + 0.5 * ad_c * sgn_iva + b_c_i * dz_va, -_LOGIT_CLIP, _LOGIT_CLIP)),
            _BIN_EPS,
            1.0 - _BIN_EPS,
        )

        if beta_elig_tr:
            am_b, ad_b, b1_i, b2_i = _fit_shared_beta_sym(
                lp_c_tr, lq_c_tr, a_arr[itr], y_arr[itr], w_itr, lam_b_tr, lam_bdiff_tr
            )
            oof_beta[iva] = np.clip(
                expit(np.clip(am_b + 0.5 * ad_b * sgn_iva + b1_i * lp_c_va - b2_i * lq_c_va, -_LOGIT_CLIP, _LOGIT_CLIP)),
                _BIN_EPS,
                1.0 - _BIN_EPS,
            )
        else:
            oof_beta[iva] = oof_cal[iva]

        if diff_elig_tr:
            am_d, ad_d, bm_d, db_d = _fit_arm_diff_slope_sym(
                dz_arm_tr, a_arr[itr], y_arr[itr], w_itr, lam_b_tr, lam_db_arm_tr
            )
            b_row_iva = bm_d + 0.5 * db_d * sgn_iva
            oof_diff[iva] = np.clip(
                expit(np.clip(am_d + 0.5 * ad_d * sgn_iva + b_row_iva * dz_arm_va, -_LOGIT_CLIP, _LOGIT_CLIP)),
                _BIN_EPS,
                1.0 - _BIN_EPS,
            )
        else:
            oof_diff[iva] = oof_cal[iva]

        if spline_elig_tr:
            am_s, ad_s, c0_i, cc_i = _fit_shared_spline_sym(
                dz_tr, Bc_tr, a_arr[itr], y_arr[itr], w_itr, lam_b_tr, lam_nl_sp_tr
            )
            oof_spline[iva] = np.clip(
                expit(np.clip(am_s + 0.5 * ad_s * sgn_iva + c0_i * dz_va + Bc_va @ cc_i, -_LOGIT_CLIP, _LOGIT_CLIP)),
                _BIN_EPS,
                1.0 - _BIN_EPS,
            )
        else:
            oof_spline[iva] = oof_cal[iva]

    def _proper_score_evidence(p_base: np.ndarray, p_cand: np.ndarray) -> tuple[float, float, float, float, float]:
        nll_b = w_all * (-(y_arr * np.log(p_base) + (1.0 - y_arr) * np.log1p(-p_base)))
        nll_c = w_all * (-(y_arr * np.log(p_cand) + (1.0 - y_arr) * np.log1p(-p_cand)))
        br_b = w_all * (y_arr - p_base) ** 2
        br_c = w_all * (y_arr - p_cand) ** 2
        imp_n, z_n = _paired_improvement_z(nll_b, nll_c)
        imp_b, z_b = _paired_improvement_z(br_b, br_c)
        br_sl = max(1e-3, min(8e-3, 0.10 * max(imp_n, 0.0)))
        nll_sl = min(3e-3, 1.5 * max(imp_b, 0.0))
        nll_ok = bool(imp_n > 0.0 and z_n > 0.0 and imp_b >= -br_sl - 1e-12)
        br_ok = bool(imp_b > 0.0 and z_b > 0.0 and imp_n >= -nll_sl - 1e-12)
        z_eff = max(z_n if nll_ok else 0.0, z_b if br_ok else 0.0)
        return float(z_eff), float(imp_n), float(z_n), float(imp_b), float(z_b)

    z_p, imp_nll, z_imp, imp_br, z_br = _proper_score_evidence(oof_id, oof_cal)
    br_id = float(np.mean(w_all * (y_arr - oof_id) ** 2))
    br_cal = float(np.mean(w_all * (y_arr - oof_cal) ** 2))
    _, _, beta_raw = _fit_shared_slope_sym(dz_all, a_arr, y_arr, w_all, lam_b)

    eb_c0_bin = 1.0 if use_r11_arm_calibration else 0.25
    if z_p > 0.0:
        z2 = z_p * z_p
        w_eb = z2 / (z2 + eb_c0_bin)
        beta_1f = 1.0 + w_eb * (beta_raw - 1.0)
    else:
        beta_1f = 1.0

    b1_1f, b2_1f = beta_1f, beta_1f
    chosen_family = "logit_platt"
    z_beta_vs_platt = 0.0
    b1_raw, b2_raw = beta_raw, beta_raw
    if beta_eligible:
        z_bp, _, _, _, _ = _proper_score_evidence(oof_cal, oof_beta)
        z_b0, _, _, _, _ = _proper_score_evidence(oof_id, oof_beta)
        z_beta_vs_platt = float(z_bp)
        _, _, b1_raw, b2_raw = _fit_shared_beta_sym(lp_c, lq_c, a_arr, y_arr, w_all, lam_b, lam_bdiff)
        if z_bp >= 1.15 and z_b0 > 0.0:
            b_mid_raw = 0.5 * (b1_raw + b2_raw)
            b_hd_raw = 0.5 * (b1_raw - b2_raw)
            z_mid = max(z_p, z_b0)
            w_mid = (z_mid * z_mid) / (z_mid * z_mid + eb_c0_bin)
            w_asym = (z_bp * z_bp) / (z_bp * z_bp + 1.0)
            b_mid_1f = 1.0 + w_mid * (b_mid_raw - 1.0)
            b_hd_1f = w_asym * b_hd_raw
            b1_1f = float(np.clip(b_mid_1f + b_hd_1f, b_lo, b_hi))
            b2_1f = float(np.clip(b_mid_1f - b_hd_1f, b_lo, b_hi))
            if abs(b1_1f - b2_1f) > 1e-4:
                chosen_family = "beta_cal"

    z_diff_vs_shared = 0.0
    b0_raw_d, b1_raw_d = beta_raw, beta_raw
    b0_1f_d, b1_1f_d = beta_1f, beta_1f
    if diff_eligible:
        oof_ref_db = oof_beta if chosen_family == "beta_cal" else oof_cal
        z_db, _, _, imp_br_db, _ = _proper_score_evidence(oof_ref_db, oof_diff)
        z_d0, _, _, _, _ = _proper_score_evidence(oof_id, oof_diff)
        z_diff_vs_shared = float(z_db)
        if z_db >= 2.00 and z_d0 >= 1.0 and imp_br_db >= 0.0:
            _, _, bm_raw_d, db_raw_d = _fit_arm_diff_slope_sym(dz_arm_all, a_arr, y_arr, w_all, lam_b, lam_db_arm)
            z_mid_d = max(z_p, z_d0)
            w_mid_d = (z_mid_d * z_mid_d) / (z_mid_d * z_mid_d + 0.25)
            w_db = (z_db * z_db) / (z_db * z_db + 4.0)
            bm_1f_d = 1.0 + w_mid_d * (bm_raw_d - 1.0)
            db_1f_d = w_db * db_raw_d
            b0_raw_d = float(np.clip(bm_raw_d - 0.5 * db_raw_d, 0.35, b_hi))
            b1_raw_d = float(np.clip(bm_raw_d + 0.5 * db_raw_d, 0.35, b_hi))
            b0_1f_d = float(np.clip(bm_1f_d - 0.5 * db_1f_d, 0.35, b_hi))
            b1_1f_d = float(np.clip(bm_1f_d + 0.5 * db_1f_d, 0.35, b_hi))
            if abs(b1_1f_d - b0_1f_d) > 1e-3:
                chosen_family = "arm_diff_platt"

    z_spline_vs_param = 0.0
    c0_1f = beta_1f
    cc_1f = np.zeros(4, dtype=np.float64)
    if spline_eligible:
        oof_ref_sp = (
            oof_diff
            if chosen_family == "arm_diff_platt"
            else (oof_beta if chosen_family == "beta_cal" else oof_cal)
        )
        z_sp, _, _, imp_br_sp, _ = _proper_score_evidence(oof_ref_sp, oof_spline)
        z_s0, _, _, _, _ = _proper_score_evidence(oof_id, oof_spline)
        z_spline_vs_param = float(z_sp)
        if z_sp >= 2.10 and z_s0 >= 1.0 and imp_br_sp >= 0.0:
            _, _, c0_raw, cc_raw = _fit_shared_spline_sym(dz_all, Bc_all, a_arr, y_arr, w_all, lam_b, lam_nl_sp)
            if float(np.max(cc_raw)) > 1e-4:
                # Exact slope-conserving convex shrinkage between 1-fold Platt (beta_1f * dz)
                # and the full monotone spline (c0_raw * dz + Bc @ cc_raw), eliminating slope collapse!
                w_sp = (z_sp * z_sp) / (z_sp * z_sp + 2.0)
                c0_1f = float(np.clip((1.0 - w_sp) * beta_1f + w_sp * c0_raw, 0.15, b_hi))
                cc_1f = np.clip(w_sp * cc_raw, 0.0, 6.0)
                if float(np.max(cc_1f)) > 1e-4:
                    chosen_family = "monotone_spline"

    # Strictly context-only Krogh-Vedelsby K-fold logit-bagging de-attenuation:
    # Guard against amplifying already over-dispersed 1-fold models when beta_1f stayed at 1.0.
    # Preserves Round 10's proven K-fold bagging variance formula (which captures both data-overlap
    # AND tree/NN/stacking algorithmic variance; blind sealed binary slope = 0.992).
    k_out = max(int(n_outer_folds), 2)
    v_bag_shared = (
        (float(k_out - 1) / float(k_out)) * (float(inner_logit_diff_var) / 2.0)
        if (math.isfinite(float(inner_logit_diff_var)) and float(inner_logit_diff_var) > 0.0)
        else 0.0
    )

    if chosen_family == "arm_diff_platt":
        k_arm = [1.0, 1.0]
        for a_idx, (vt_a, br_a, b1_a) in enumerate(((v_tot0, b0_raw_d, b0_1f_d), (v_tot1, b1_raw_d, b1_1f_d))):
            if v_bag_shared > 0.0 and vt_a > 1e-6 and br_a >= 0.85 and b1_a >= 0.85:
                kr_a = float(min(1.50, vt_a / max(vt_a - v_bag_shared, 0.66 * vt_a)))
                if abs(b1_a - 1.0) <= 1e-9 and br_a < 1.0:
                    k_arm[a_idx] = float(max(1.0, min(kr_a, br_a * kr_a)))
                else:
                    k_arm[a_idx] = kr_a
        b0_deploy = float(np.clip(b0_1f_d * k_arm[0], 0.35, 2.35))
        b1_deploy = float(np.clip(b1_1f_d * k_arm[1], 0.35, 2.35))
        beta_deploy = 0.5 * (b0_deploy + b1_deploy)
        is_active = bool(abs(b0_deploy - 1.0) > 1e-3 or abs(b1_deploy - 1.0) > 1e-3)
        diag = {
            "active": is_active,
            "family": "arm_diff_platt" if is_active else "logit_platt",
            "is_const": is_const,
            "beta_raw": float(beta_raw),
            "beta_1f": float(0.5 * (b0_1f_d + b1_1f_d)),
            "b0_arm_raw": float(b0_raw_d),
            "b1_arm_raw": float(b1_raw_d),
            "b0_arm_1f": float(b0_1f_d),
            "b1_arm_1f": float(b1_1f_d),
            "b0_arm_deploy": float(b0_deploy),
            "b1_arm_deploy": float(b1_deploy),
            "kappa_bag_arm0": float(k_arm[0]),
            "kappa_bag_arm1": float(k_arm[1]),
            "kappa_bag": float(0.5 * (k_arm[0] + k_arm[1])),
            "beta_deploy": float(beta_deploy),
            "z_center": float(z_c),
            "z_center_arm0": float(z_c0),
            "z_center_arm1": float(z_c1),
            "imp_nll": float(imp_nll),
            "z_imp": float(z_imp),
            "imp_brier": float(imp_br),
            "z_brier": float(z_br),
            "z_eff": float(z_p),
            "z_beta_vs_platt": float(z_beta_vs_platt),
            "z_diff_vs_shared": float(z_diff_vs_shared),
            "z_spline_vs_param": float(z_spline_vs_param),
            "brier_id": float(br_id),
            "brier_cal": float(br_cal),
            "v_tot": float(v_tot),
            "inner_logit_diff_var": float(inner_logit_diff_var),
            "overlap_logit_var": (None if overlap_logit_var is None else float(overlap_logit_var)),
        }
        if not is_active:
            return None, diag
        spec = {
            "kind": "arm_pair_logit_platt",
            "arm0_spec": {
                "kind": "logit_platt",
                "a": float(z_c0),
                "b": float(b0_deploy),
                "z_center": float(z_c0),
                "logit_eps": eps,
                "logit_cap": _LOGIT_CLIP,
                "clip_lo": _BIN_EPS,
                "clip_hi": 1.0 - _BIN_EPS,
            },
            "arm1_spec": {
                "kind": "logit_platt",
                "a": float(z_c1),
                "b": float(b1_deploy),
                "z_center": float(z_c1),
                "logit_eps": eps,
                "logit_cap": _LOGIT_CLIP,
                "clip_lo": _BIN_EPS,
                "clip_hi": 1.0 - _BIN_EPS,
            },
        }
        return spec, diag

    kappa_bag = 1.0
    if chosen_family == "monotone_spline":
        g_1f_vals = c0_1f * dz_all + Bc_all @ cc_1f
        b_mid_1f_eff = float(
            np.dot(w_all, dz_all * g_1f_vals) / max(float(np.dot(w_all, dz_all * dz_all)), 1e-12)
        )
    else:
        b_mid_1f_eff = 0.5 * (b1_1f + b2_1f)
    if use_r11_arm_calibration and v_bag_shared > 0.0:
        if beta_raw >= 1.0:
            kappa_raw = float(min(1.28, v_tot / max(v_tot - v_bag_shared, 0.78 * v_tot)))
            b_target = b_mid_1f_eff * kappa_raw
        else:
            # Never stretch deployed predictions ABOVE 1.0 when 1-fold beta_raw < 1.0; only
            # prevent fold-noise EIV attenuation from over-shrinking noisy S2/sparse predictions!
            kappa_raw = float(min(1.35, v_tot / max(v_tot - v_bag_shared, 0.74 * v_tot)))
            b_target = min(1.0, b_mid_1f_eff * kappa_raw)
        kappa_bag = float(max(1.0, b_target / max(b_mid_1f_eff, 1e-9)))
    elif (
        v_bag_shared > 0.0
        and beta_raw >= 0.85
        and b_mid_1f_eff >= 0.85
    ):
        kappa_raw = float(min(1.50, v_tot / max(v_tot - v_bag_shared, 0.66 * v_tot)))
        if abs(b_mid_1f_eff - 1.0) <= 1e-9 and beta_raw < 1.0:
            kappa_bag = float(max(1.0, min(kappa_raw, beta_raw * kappa_raw)))
        else:
            kappa_bag = kappa_raw

    if chosen_family == "monotone_spline":
        c0_deploy = float(np.clip(c0_1f * kappa_bag, 0.15, 2.35))
        cc_deploy = np.clip(cc_1f * kappa_bag, 0.0, 6.0)
        # Exact average effective slope of deployed spline for downstream CATE damping coordination
        beta_deploy = float(b_mid_1f_eff * kappa_bag)
        is_active = bool(abs(c0_deploy - 1.0) > 1e-3 or float(np.max(cc_deploy)) > 1e-4)
        diag = {
            "active": is_active,
            "family": "monotone_spline" if is_active else "logit_platt",
            "is_const": is_const,
            "beta_raw": float(beta_raw),
            "beta_1f": float(b_mid_1f_eff),
            "b1_raw": float(b1_raw),
            "b2_raw": float(b2_raw),
            "b1_deploy": float(c0_deploy),
            "b2_deploy": float(c0_deploy),
            "c_coefs_deploy": [float(x) for x in cc_deploy],
            "kappa_bag": float(kappa_bag),
            "beta_deploy": float(beta_deploy),
            "z_center": float(z_c),
            "imp_nll": float(imp_nll),
            "z_imp": float(z_imp),
            "imp_brier": float(imp_br),
            "z_brier": float(z_br),
            "z_eff": float(z_p),
            "z_beta_vs_platt": float(z_beta_vs_platt),
            "z_diff_vs_shared": float(z_diff_vs_shared),
            "z_spline_vs_param": float(z_spline_vs_param),
            "brier_id": float(br_id),
            "brier_cal": float(br_cal),
            "v_tot": float(v_tot),
            "inner_logit_diff_var": float(inner_logit_diff_var),
            "overlap_logit_var": (None if overlap_logit_var is None else float(overlap_logit_var)),
        }
        if not is_active:
            return None, diag
        spec = {
            "kind": "monotone_spline",
            "a": float(z_c),
            "b": float(c0_deploy),
            "z_center": float(z_c),
            "scale": float(s_eta_sp),
            "x_thresholds": np.ascontiguousarray(i_bars_sp, dtype=np.float64),
            "y_thresholds": np.ascontiguousarray(cc_deploy, dtype=np.float64),
            "logit_eps": eps,
            "logit_cap": _LOGIT_CLIP,
            "clip_lo": _BIN_EPS,
            "clip_hi": 1.0 - _BIN_EPS,
        }
        return spec, diag

    b1_deploy = float(np.clip(b1_1f * kappa_bag, 0.55, 2.35))
    b2_deploy = float(np.clip(b2_1f * kappa_bag, 0.55, 2.35))
    beta_deploy = 0.5 * (b1_deploy + b2_deploy)
    is_active = bool(abs(b1_deploy - 1.0) > 1e-3 or abs(b2_deploy - 1.0) > 1e-3)
    diag = {
        "active": is_active,
        "family": chosen_family if (is_active and abs(b1_deploy - b2_deploy) > 1e-4) else "logit_platt",
        "is_const": is_const,
        "beta_raw": float(beta_raw),
        "beta_1f": float(b_mid_1f_eff),
        "b1_raw": float(b1_raw),
        "b2_raw": float(b2_raw),
        "b1_deploy": float(b1_deploy),
        "b2_deploy": float(b2_deploy),
        "kappa_bag": float(kappa_bag),
        "beta_deploy": float(beta_deploy),
        "z_center": float(z_c),
        "imp_nll": float(imp_nll),
        "z_imp": float(z_imp),
        "imp_brier": float(imp_br),
        "z_brier": float(z_br),
        "z_eff": float(z_p),
        "z_beta_vs_platt": float(z_beta_vs_platt),
        "z_diff_vs_shared": float(z_diff_vs_shared),
        "z_spline_vs_param": float(z_spline_vs_param),
        "brier_id": float(br_id),
        "brier_cal": float(br_cal),
        "v_tot": float(v_tot),
        "inner_logit_diff_var": float(inner_logit_diff_var),
        "overlap_logit_var": (None if overlap_logit_var is None else float(overlap_logit_var)),
    }
    if not is_active:
        return None, diag

    if abs(b1_deploy - b2_deploy) <= 1e-4:
        spec = {
            "kind": "logit_platt",
            "a": float(z_c),
            "b": float(beta_deploy),
            "z_center": float(z_c),
            "logit_eps": eps,
            "logit_cap": _LOGIT_CLIP,
            "clip_lo": _BIN_EPS,
            "clip_hi": 1.0 - _BIN_EPS,
        }
        return spec, diag

    # Centered, exact A <-> 1 - A invariant and exact Y <-> 1 - Y equivariant Beta calibrator:
    # a_spec = (1 - b1) * mean(log p) - (1 - b2) * mean(log(1 - p))
    a_spec = (1.0 - b1_deploy) * lp_bar - (1.0 - b2_deploy) * lq_bar
    spec = {
        "kind": "beta_cal",
        "a": float(a_spec),
        "b": float(b1_deploy),
        "b2": float(b2_deploy),
        "logit_eps": (eps if (use_r11_arm_calibration and eps > 2e-4) else _BIN_EPS),
        "clip_lo": _BIN_EPS,
        "clip_hi": 1.0 - _BIN_EPS,
    }
    return spec, diag


def fit_rmst_outer_oof_shared_calibrator(
    u0_ctx: np.ndarray,
    u1_ctx: np.ndarray,
    A_ctx: np.ndarray,
    Y_dr_ctx: np.ndarray,
    w0_ctx: np.ndarray | None,
    w1_ctx: np.ndarray | None,
    folds: np.ndarray | None,
    *,
    ev_ctx: np.ndarray | None = None,
    alpha_star: float,
    n_outer_folds: int = 5,
    inner_logit_diff_var: float = 0.0,
    inner_logit_noise_frac: float | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Stage-4 post-gate RMST shared-slope DR quasi-binomial + Krogh-Vedelsby bagging calibrator.

    Operates strictly on horizon-normalized ``(0, 1)`` context predictions and outer-OOF
    Robins-Rotnitzky AIPCW RMST pseudo-outcomes ``Y_dr_ctx`` (ZERO query contact!).
    Minimizes the globally strictly convex DR quasi-binomial objective
        ``mean(w * (log(1 + exp(th)) - Y_dr * th)) + 0.5*lam_a*(2*am^2 + 0.5*ad^2) + 0.5*lam_b*(b - 1)^2``
    whose Hessian is strictly positive definite even when ``Y_dr_ctx`` exits ``[0, 1]`` under censoring,
    with effective-event-aware ridge ``lam_b = max(5e-3, 0.40 / max(min(ess_w, n_ev), 15))``,
    MAD-guarded outer-CV paired DR-MSE evidence, continuous James-Stein shrinkage ``z^2 / (z^2 + 0.50)``,
    and context-only Krogh-Vedelsby bagging de-attenuation.
    Returns ``(logit_platt_spec_or_None, diag_dict)`` preserving exact ``A <-> 1 - A`` swap
    equivariance, exact horizon-scale equivariance, strict ``(0, H)`` bounds (0 degenerate arms),
    exact ``0.0`` query-batch independence, and ``.fit()/.predict()/.save()/.load()`` parity.
    """
    u0 = np.asarray(u0_ctx, dtype=np.float64).reshape(-1)
    u1 = np.asarray(u1_ctx, dtype=np.float64).reshape(-1)
    a_arr = np.asarray(A_ctx, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(Y_dr_ctx, dtype=np.float64).reshape(-1)
    n = int(y_arr.size)
    m0 = a_arr < 0.5
    m1 = ~m0
    n0, n1 = int(np.sum(m0)), int(np.sum(m1))
    if (
        n < 36
        or min(n0, n1) < 12
        or not (np.all(np.isfinite(u0)) and np.all(np.isfinite(u1)) and np.all(np.isfinite(y_arr)))
        or float(np.std(y_arr)) <= 1e-12
    ):
        return None, {"active": False, "reason": "insufficient_rmst_support"}

    eps = _RMST_EPS
    is_const = bool(float(alpha_star) <= 0.0)
    if is_const:
        p_f = np.clip(_smooth_interior_prob(0.5 * (u0 + u1), eps=eps), eps, 1.0 - eps)
        eta_f = logit(p_f)
        z_c = float(np.mean(eta_f))
        v_tot = float(np.var(eta_f))
    else:
        p0_c = np.clip(_smooth_interior_prob(u0, eps=eps), eps, 1.0 - eps)
        p1_c = np.clip(_smooth_interior_prob(u1, eps=eps), eps, 1.0 - eps)
        eta0 = logit(p0_c)
        eta1 = logit(p1_c)
        z_c = 0.5 * (float(np.mean(eta0)) + float(np.mean(eta1)))
        eta_f = np.where(m1, eta1, eta0)
        v_tot = 0.5 * (float(np.var(eta0)) + float(np.var(eta1)))

    if (not math.isfinite(v_tot)) or v_tot <= 1e-6 or float(np.std(eta_f)) <= 1e-4:
        return None, {"active": False, "reason": "near_constant_rmst_logit"}

    w0_raw = np.ones(n, dtype=np.float64) if (w0_ctx is None or len(w0_ctx) != n) else np.asarray(w0_ctx, dtype=np.float64)
    w1_raw = np.ones(n, dtype=np.float64) if (w1_ctx is None or len(w1_ctx) != n) else np.asarray(w1_ctx, dtype=np.float64)
    w_all = np.ones(n, dtype=np.float64)
    w_all[m0], _ = _normalize_arm_weights(w0_raw[m0], n0, cap_quantile=0.95)
    w_all[m1], _ = _normalize_arm_weights(w1_raw[m1], n1, cap_quantile=0.95)
    w_all /= max(float(np.mean(w_all)), 1e-12)
    ess_w = float((np.sum(w_all) ** 2) / max(float(np.sum(w_all * w_all)), 1e-12))

    ev_arr: np.ndarray | None = None
    if ev_ctx is not None and len(ev_ctx) == n:
        ev_arr = np.asarray(ev_ctx, dtype=np.float64).reshape(-1)
        n_ev = float(np.sum(np.isfinite(ev_arr) & (ev_arr > 0.5)))
    else:
        n_ev = float(n)
    n_eff = min(ess_w, max(n_ev, 12.0))
    if n_eff < 15.0:
        return None, {"active": False, "reason": "low_rmst_eff_support", "n_eff": float(n_eff)}

    lam_b = max(5e-3, 0.40 / max(n_eff, 15.0))
    lam_a = 1e-4
    b_lo, b_hi = (0.55, 2.50)
    dz_all = eta_f - z_c

    def _fit_ic_only(dz_i: np.ndarray, a_i: np.ndarray, y_i: np.ndarray, w_i: np.ndarray) -> tuple[float, float]:
        inv_ni = 1.0 / float(max(len(y_i), 1))
        sgn_i = np.where(a_i >= 0.5, 1.0, -1.0)

        def _solve_ic(sgn_v: np.ndarray) -> tuple[float, float]:
            def _obj_ic(par: np.ndarray) -> tuple[float, np.ndarray]:
                am, ad = float(par[0]), float(par[1])
                th = am + 0.5 * ad * sgn_v + dz_i
                p = expit(th)
                rw = w_i * (p - y_i)
                val = float(np.sum(w_i * (np.logaddexp(0.0, th) - y_i * th))) * inv_ni + 0.5 * lam_a * (
                    2.0 * am * am + 0.5 * ad * ad
                )
                g = np.array(
                    [
                        float(np.sum(rw)) * inv_ni + 2.0 * lam_a * am,
                        0.5 * float(np.sum(rw * sgn_v)) * inv_ni + 0.5 * lam_a * ad,
                    ],
                    dtype=np.float64,
                )
                return val, g

            r_ic = minimize(
                _obj_ic,
                np.zeros(2, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-16.0, 16.0)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 150},
            )
            if np.all(np.isfinite(r_ic.x)):
                return float(r_ic.x[0]), float(r_ic.x[1])
            return 0.0, 0.0

        am_f, ad_f = _solve_ic(sgn_i)
        am_s, ad_s = _solve_ic(-sgn_i)
        return 0.5 * (am_f + am_s), 0.5 * (ad_f - ad_s)

    def _fit_shared_slope(
        dz_s: np.ndarray, a_s: np.ndarray, y_s: np.ndarray, w_s: np.ndarray, lam_b_v: float
    ) -> tuple[float, float, float]:
        inv_ns = 1.0 / float(max(len(y_s), 1))
        sgn_s = np.where(a_s >= 0.5, 1.0, -1.0)

        def _solve_one(sgn_v: np.ndarray) -> tuple[float, float, float]:
            def _obj(par: np.ndarray) -> tuple[float, np.ndarray]:
                am, ad, bb = float(par[0]), float(par[1]), float(par[2])
                th = am + 0.5 * ad * sgn_v + bb * dz_s
                p = expit(th)
                rw = w_s * (p - y_s)
                val = (
                    float(np.sum(w_s * (np.logaddexp(0.0, th) - y_s * th))) * inv_ns
                    + 0.5 * lam_a * (2.0 * am * am + 0.5 * ad * ad)
                    + 0.5 * lam_b_v * (bb - 1.0) ** 2
                )
                g = np.array(
                    [
                        float(np.sum(rw)) * inv_ns + 2.0 * lam_a * am,
                        0.5 * float(np.sum(rw * sgn_v)) * inv_ns + 0.5 * lam_a * ad,
                        float(np.sum(rw * dz_s)) * inv_ns + lam_b_v * (bb - 1.0),
                    ],
                    dtype=np.float64,
                )
                return val, g

            x0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            v0 = _obj(x0)[0]
            res = minimize(
                _obj,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-16.0, 16.0), (b_lo, b_hi)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
            )
            if np.all(np.isfinite(res.x)) and (res.success or (math.isfinite(float(res.fun)) and float(res.fun) <= v0 + 1e-12)):
                return float(res.x[0]), float(res.x[1]), float(np.clip(res.x[2], b_lo, b_hi))
            return 0.0, 0.0, 1.0

        am_f, ad_f, b_f = _solve_one(sgn_s)
        am_sw, ad_sw, b_sw = _solve_one(-sgn_s)
        return 0.5 * (am_f + am_sw), 0.5 * (ad_f - ad_sw), 0.5 * (b_f + b_sw)

    cv_f = _make_arm_cv_folds(folds, y_arr, is_binary=False)
    uniq = np.unique(cv_f)
    if len(uniq) < 2:
        return None, {"active": False, "reason": "single_cv_fold"}

    oof_id = np.full(n, np.nan, dtype=np.float64)
    oof_cal = np.full(n, np.nan, dtype=np.float64)
    oof_th_id = np.full(n, np.nan, dtype=np.float64)
    oof_th_cal = np.full(n, np.nan, dtype=np.float64)
    for fv in uniq:
        itr = cv_f != fv
        iva = cv_f == fv
        n_tr_f = int(np.sum(itr))
        n0_tr_f = int(np.sum(itr & m0))
        n1_tr_f = int(np.sum(itr & m1))
        if n_tr_f < 16 or min(n0_tr_f, n1_tr_f) < 4:
            th_fb = np.clip(eta_f[iva], -_LOGIT_CLIP, _LOGIT_CLIP)
            p_fb = np.clip(expit(th_fb), eps, 1.0 - eps)
            oof_id[iva] = p_fb
            oof_cal[iva] = p_fb
            oof_th_id[iva] = th_fb
            oof_th_cal[iva] = th_fb
            continue
        # ASTRA11-M2-P0-05: Compute ALL fold-local weight normalizations, centering/scaling,
        # event counts, effective sample sizes, and ridge penalties strictly on `itr`!
        m0_tr_f = m0[itr]
        m1_tr_f = m1[itr]
        w_itr = np.ones(n_tr_f, dtype=np.float64)
        w_itr[m0_tr_f], _ = _normalize_arm_weights(w0_raw[itr][m0_tr_f], n0_tr_f, cap_quantile=0.95)
        w_itr[m1_tr_f], _ = _normalize_arm_weights(w1_raw[itr][m1_tr_f], n1_tr_f, cap_quantile=0.95)
        w_itr /= max(float(np.mean(w_itr)), 1e-12)
        ess_w_tr = float((np.sum(w_itr) ** 2) / max(float(np.sum(w_itr * w_itr)), 1e-12))
        if ev_arr is not None:
            ev_tr = ev_arr[itr]
            n_ev_tr = float(np.sum(np.isfinite(ev_tr) & (ev_tr > 0.5)))
        else:
            n_ev_tr = float(n_tr_f)
        n_eff_tr = min(ess_w_tr, max(n_ev_tr, 12.0))
        lam_b_tr = max(5e-3, 0.40 / max(n_eff_tr, 15.0))
        if is_const:
            z_c_tr = float(np.mean(eta_f[itr]))
            v_tot_tr = float(np.var(eta_f[itr]))
        else:
            z_c_tr = 0.5 * (float(np.mean(eta0[itr])) + float(np.mean(eta1[itr])))
            v_tot_tr = 0.5 * (float(np.var(eta0[itr])) + float(np.var(eta1[itr])))
        if (
            (not math.isfinite(v_tot_tr))
            or v_tot_tr <= 1e-6
            or float(np.std(eta_f[itr])) <= 1e-4
            or float(np.std(y_arr[itr])) <= 1e-12
        ):
            th_fb = np.clip(eta_f[iva], -_LOGIT_CLIP, _LOGIT_CLIP)
            p_fb = np.clip(expit(th_fb), eps, 1.0 - eps)
            oof_id[iva] = p_fb
            oof_cal[iva] = p_fb
            oof_th_id[iva] = th_fb
            oof_th_cal[iva] = th_fb
            continue
        dz_tr = eta_f[itr] - z_c_tr
        dz_va = eta_f[iva] - z_c_tr
        sgn_iva = np.where(a_arr[iva] >= 0.5, 1.0, -1.0)

        am0, ad0 = _fit_ic_only(dz_tr, a_arr[itr], y_arr[itr], w_itr)
        th0_iva = np.clip(am0 + 0.5 * ad0 * sgn_iva + dz_va, -_LOGIT_CLIP, _LOGIT_CLIP)
        oof_th_id[iva] = th0_iva
        oof_id[iva] = np.clip(expit(th0_iva), eps, 1.0 - eps)

        am_c, ad_c, b_c_i = _fit_shared_slope(dz_tr, a_arr[itr], y_arr[itr], w_itr, lam_b_tr)
        thc_iva = np.clip(am_c + 0.5 * ad_c * sgn_iva + b_c_i * dz_va, -_LOGIT_CLIP, _LOGIT_CLIP)
        oof_th_cal[iva] = thc_iva
        oof_cal[iva] = np.clip(expit(thc_iva), eps, 1.0 - eps)

    mse_id = w_all * (y_arr - oof_id) ** 2
    mse_cal = w_all * (y_arr - oof_cal) ** 2
    qdev_id = w_all * (np.logaddexp(0.0, oof_th_id) - y_arr * oof_th_id)
    qdev_cal = w_all * (np.logaddexp(0.0, oof_th_cal) - y_arr * oof_th_cal)
    imp_mse, z_mse = _paired_improvement_z_mad(mse_id, mse_cal)
    imp_qdev, z_qdev = _paired_improvement_z_mad(qdev_id, qdev_cal)
    mse_sl = max(5e-4, min(4e-3, 0.08 * max(imp_qdev, 0.0)))
    qdev_sl = min(3e-3, 1.5 * max(imp_mse, 0.0))
    qdev_ok = bool(imp_qdev > 0.0 and z_qdev > 0.0 and imp_mse >= -mse_sl - 1e-12)
    mse_ok = bool(imp_mse > 0.0 and z_mse > 0.0 and imp_qdev >= -qdev_sl - 1e-12)
    z_dr = float(max(z_qdev if qdev_ok else 0.0, z_mse if mse_ok else 0.0))
    _, _, beta_raw = _fit_shared_slope(dz_all, a_arr, y_arr, w_all, lam_b)

    if z_dr >= 1.0:
        z2 = z_dr * z_dr
        w_eb = z2 / (z2 + 2.0)
        beta_1f = float(1.0 + w_eb * (beta_raw - 1.0))
    else:
        beta_1f = 1.0

    # Strictly context-only overlap-adjusted Krogh-Vedelsby errors-in-variables (EIV) K-fold
    # bagging de-attenuation: inner half-splits are disjoint at size ~0.4n, whereas K outer folds
    # share (K-2)/(K-1) of training data at ~0.8n, giving exact outer bagging reduction factor
    # (1 / (2 * K)) * (1 - Corr(z_a, z_b)) (~0.10 * nf at K=5, capped cleanly at 1.15).
    kappa_raw = 1.0
    k_out = max(int(n_outer_folds), 2)
    nf_used: float | None = None
    if (
        inner_logit_noise_frac is not None
        and math.isfinite(float(inner_logit_noise_frac))
        and float(inner_logit_noise_frac) > 0.0
    ):
        nf_used = float(np.clip(float(inner_logit_noise_frac), 0.0, 0.85))
        f_bag = (1.0 / (2.0 * float(k_out))) * nf_used
        kappa_raw = float(min(1.15, 1.0 / max(1.0 - f_bag, 0.87)))
    elif math.isfinite(float(inner_logit_diff_var)) and float(inner_logit_diff_var) > 0.0:
        v_bag = (1.0 / (2.0 * float(k_out))) * (float(inner_logit_diff_var) / 2.0)
        if v_bag > 0.0:
            kappa_raw = float(min(1.15, v_tot / max(v_tot - v_bag, 0.87 * v_tot)))

    if beta_raw >= 0.95:
        beta_deploy_raw = beta_1f * kappa_raw
    else:
        beta_deploy_raw = min(1.0, beta_1f * kappa_raw)

    beta_deploy = float(np.clip(beta_deploy_raw, 0.60, 2.35))
    kappa_bag = float(beta_deploy / max(beta_1f, 1e-9)) if kappa_raw > 1.0 else 1.0
    is_active = bool(abs(beta_deploy - 1.0) > 1e-3)
    diag = {
        "active": is_active,
        "family": "logit_platt",
        "is_const": is_const,
        "n_eff": float(n_eff),
        "n_ev": float(n_ev),
        "beta_raw": float(beta_raw),
        "beta_1f": float(beta_1f),
        "kappa_raw": float(kappa_raw),
        "kappa_bag": float(kappa_bag),
        "beta_deploy": float(beta_deploy),
        "z_center": float(z_c),
        "imp_dr_mse": float(imp_mse),
        "z_dr_mse": float(z_mse),
        "imp_dr_qdev": float(imp_qdev),
        "z_dr_qdev": float(z_qdev),
        "z_dr_eff": float(z_dr),
        "mse_id": float(np.mean(mse_id)),
        "mse_cal": float(np.mean(mse_cal)),
        "v_tot": float(v_tot),
        "inner_logit_diff_var": float(inner_logit_diff_var),
        "inner_logit_noise_frac": nf_used,
    }
    if not is_active:
        return None, diag

    spec = {
        "kind": "logit_platt",
        "a": float(z_c),
        "b": float(beta_deploy),
        "z_center": float(z_c),
        "logit_eps": eps,
        "logit_cap": _LOGIT_CLIP,
        "clip_lo": eps,
        "clip_hi": 1.0 - eps,
    }
    return spec, diag


__all__ = [
    "ArmCalibrationResult",
    "calibrate_arm_predictions",
    "calibrate_continuous_midpoint_once",
    "calibrate_deployed_arm_pair",
    "calibrate_rmst_midpoint_once",
    "fit_binary_outer_oof_shared_calibrator",
    "fit_rmst_outer_oof_shared_calibrator",
    "project_logit_moment_arms",
    "r11_binary_logit_eps",
    "stabilize_riesz_fold_refit_ess",
]
