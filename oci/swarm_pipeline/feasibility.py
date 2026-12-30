"""Principled ATE & CATE infeasibility gating, warnings, and DR-BLP calibration diagnostics.

Implements the Round 9 M1d three-tier feasibility hierarchy strictly on context data:
  - Tier 1 (Hard ATE Abstention):
      I1: Sample size / arm count / RMST resolved-count floor
      I2: Hostile unscreened dense high-dimensional confounding (effective rank +
          unit-L2 dual raw & ridge-whitened B=2000 Monte Carlo permutation tests
          with swap-invariant SeedSequence + hollow-kernel dual-permutation
          shared-subspace test preserving both marginal IV and prognostic blocks)
      I3: Collapsed Kish ESS (ratio-guarded targeting ESS + pre-clipping
          leave-top-1-out outlier-immune raw ESS + RMST compound ESS + (n, d)-
          calibrated SMD corroboration) with Rao-Blackwellized complement-overlap
          arbitration against Gate I4
      (I4 positivity and I5 RMST follow-up walls integrate via the same schema,
      cleanly reporting honest ``empirical_support_status`` alongside ``ate_feasible``.)
  - Tier 2 (ATE Valid, CATE Abstention):
      Structural CATE power / sample / ESS / shape pre-gate, or outer-OOF gate
      closure (returns finite flat ``cate == ate`` with ``ptp == 0.0``).
  - Tier 3 (ATE & CATE Released):
      Structured machine-readable feasibility diagnostics, marginal-P_X DR-BLP
      calibration slope (HC3 SE), Robinson overlap-weighted BLP slope, and soft warnings.

All routines are strictly context-only (zero query-batch contact), row/column
permutation invariant, affine scale invariant, treatment-label swap symmetric,
and produce strict RFC-8259 JSON-compatible values (no NaN/Inf in metadata).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import minimize as sp_minimize
from scipy.special import expit as sp_expit

from .round3_components import km_censor_survival_at
from .schema import FactualStudy

GLOBAL_ATE_ABSTENTION_REASONS = frozenset(
    {
        "min_arm_lt_2",
        "insufficient_arm_support_for_cv",
        "insufficient_sample_size",
        "hostile_data_shape_infeasible",
        "collapsed_ess_infeasible",
    }
)

R9_EXPANDED_ALPHA_GRID: tuple[float, ...] = (0.0, 0.10, 0.15, 0.22, 0.32, 0.48, 0.70, 1.00)


def _finite_or_none(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _within_arm_ess_and_leverage(w: np.ndarray) -> tuple[float, float, float]:
    """Return (kish_ess, ess_ratio, max_weight_share) for positive arm weights."""
    arr = np.asarray(w, dtype=np.float64).reshape(-1)
    n_a = int(arr.size)
    if n_a == 0:
        return 0.0, 0.0, 1.0
    pos = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    if s1 <= 1e-12 or s2 <= 0.0:
        return 0.0, 0.0, 1.0
    ess = min(float(n_a), (s1 * s1) / s2)
    l_max = float(np.max(pos)) / s1
    return float(ess), float(ess) / float(n_a), float(l_max)


def _leave_top1_out_ess(w: np.ndarray) -> tuple[float, float]:
    """Return leave-top-1-out (kish_ess, ess_ratio), immune to a single noisy logit outlier."""
    arr = np.asarray(w, dtype=np.float64).reshape(-1)
    pos = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    n_a = int(pos.size)
    if n_a <= 2:
        ess, ess_r, _ = _within_arm_ess_and_leverage(pos)
        return ess, ess_r
    idx_max = int(np.argmax(pos))
    loo = np.delete(pos, idx_max)
    ess_loo, ess_loo_r, _ = _within_arm_ess_and_leverage(loo)
    return ess_loo, ess_loo_r


def _standardize_shape_matrix(X: np.ndarray | None) -> np.ndarray:
    """Frozen M1f P1-D02 Gate I2 float64 preprocessing: median impute, scale-relative filter, canonical sort.

    Strictly operates on imputed value columns (zero appended missingness indicators):
      1. Drop all-nonfinite columns.
      2. Impute remaining nonfinite entries to exact sorted finite median (float64).
      3. Retain column j iff s_j = std(x_imp, ddof=0) > 0 and s_j > 1e-12 * max|x_imp|.
      4. Standardize z_j = (x_imp - mu_j) / s_j and sort columns lexicographically.
    Scale-safe across nonzero multiplicative rescalings in [1e-100, 1e100].
    """
    if X is None:
        return np.zeros((0, 0), dtype=np.float64)
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((arr.shape[0] if arr.ndim >= 1 else 0, 0), dtype=np.float64)
    n, _ = arr.shape
    finite = np.isfinite(arr)
    has_fin = finite.any(axis=0)
    if not np.any(has_fin):
        return np.zeros((n, 0), dtype=np.float64)
    cols: list[np.ndarray] = []
    for j in np.flatnonzero(has_fin):
        col = arr[:, j]
        fin_j = finite[:, j]
        obs_sorted = np.sort(col[fin_j])
        if obs_sorted.size < 2:
            continue
        med_j = float(np.median(obs_sorted))
        x_imp = np.where(fin_j, col, med_j).astype(np.float64, copy=False)
        max_abs = float(np.max(np.abs(x_imp)))
        if (not math.isfinite(max_abs)) or max_abs <= 0.0:
            continue
        # Scale by max_abs prior to squaring so [1e-100, 1e100] rescalings never under/overflow
        x_s = x_imp / max_abs
        mu_s = float(np.mean(x_s))
        xc_s = x_s - mu_s
        sd_s = math.sqrt(float(np.mean(xc_s * xc_s)))
        if (not math.isfinite(sd_s)) or sd_s <= 0.0 or sd_s <= 1e-12:
            continue
        cols.append((xc_s / sd_s).astype(np.float64, copy=False))
    if not cols:
        return np.zeros((n, 0), dtype=np.float64)
    # Canonical lexicographic column ordering prior to SVD/kernels (M1f P1-D02)
    cols.sort(key=lambda c: tuple(c.tolist()))
    return np.column_stack(cols)


def _arm_centered_outcome_vector(
    a_int: np.ndarray,
    y_raw: np.ndarray | None,
    *,
    outcome_type: str = "continuous",
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute arm-centered scale-normalized outcome vector v_Y (or Buckley-James RMST surrogate)."""
    n = int(len(a_int))
    if n < 4:
        return None
    if outcome_type == "rmst" and t_norm_ctx is not None and ev_ctx is not None:
        t = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
        ev = np.where(t >= 1.0 - 1e-12, np.int8(0), np.asarray(ev_ctx, dtype=np.int8)).astype(np.int8)
        obs_flag = (ev == 1) | (t >= 1.0 - 1e-12)
        y_bj = t.copy()
        for arm_v in (0, 1):
            ma = a_int == arm_v
            if not np.any(ma):
                continue
            ta = t[ma]
            ea = ev[ma]
            # Marginal KM survival S_KM(u) with events-before-censoring convention
            ev_times = np.unique(ta[ea == 1])
            if ev_times.size == 0:
                s_grid_t = np.array([0.0, 1.0], dtype=np.float64)
                s_grid_v = np.array([1.0, 1.0], dtype=np.float64)
            else:
                s_vals = np.ones(ev_times.size + 1, dtype=np.float64)
                s_cur = 1.0
                for idx_t, ut in enumerate(ev_times):
                    n_risk = int(np.sum(ta >= ut - 1e-12))
                    n_ev = int(np.sum((ea == 1) & (np.abs(ta - ut) <= 1e-12)))
                    if n_risk > 0:
                        s_cur *= max(0.0, 1.0 - float(n_ev) / float(n_risk))
                    s_vals[idx_t + 1] = s_cur
                s_grid_t = np.concatenate(([0.0], ev_times, [1.0]))
                s_grid_v = np.concatenate(([1.0], s_vals[1:], [s_vals[-1]]))
            # Precompute tail integral int_u^1 S_KM(s) ds at grid points
            dt = np.diff(s_grid_t)
            area_seg = s_grid_v[:-1] * dt
            tail_int = np.zeros_like(s_grid_t)
            tail_int[:-1] = np.cumsum(area_seg[::-1])[::-1]
            cens_idx = np.flatnonzero(ma & (~obs_flag))
            for ri in cens_idx:
                ti = float(t[ri])
                pos = int(np.searchsorted(s_grid_t, ti, side="right")) - 1
                pos = max(0, min(pos, len(s_grid_t) - 2))
                s_ti = float(s_grid_v[pos])
                # int_{ti}^1 S(u) du = tail_int[pos] - s_ti * (ti - s_grid_t[pos])
                rem_int = max(0.0, float(tail_int[pos]) - s_ti * (ti - float(s_grid_t[pos])))
                r_rem = min(1.0 - ti, max(0.0, rem_int / max(s_ti, 1e-4)))
                y_bj[ri] = ti + r_rem
        y_vec = y_bj
    elif y_raw is not None:
        y_vec = np.asarray(y_raw, dtype=np.float64).copy()
        if not np.all(np.isfinite(y_vec)):
            return None
    else:
        return None

    # Global center then arm-center with scale-relative degeneracy guard (M1f P1-D02):
    # ||y_arm||_2 == 0 or ||y_arm||_2 <= 1e-12 * sqrt(n) * max|Y - Y_bar| -> degenerate (None).
    # Divide by y0_max before squaring for exact scale invariance across [1e-100, 1e100].
    y0 = y_vec - float(np.mean(y_vec))
    y0_max = float(np.max(np.abs(y0)))
    if (not math.isfinite(y0_max)) or y0_max <= 0.0:
        return None
    y0_s = y0 / y0_max
    y_arm_s = np.zeros(n, dtype=np.float64)
    for arm_v in (0, 1):
        ma = a_int == arm_v
        if np.any(ma):
            ya_s = y0_s[ma]
            y_arm_s[ma] = ya_s - float(np.mean(ya_s))
    norm_s = math.sqrt(float(np.dot(y_arm_s, y_arm_s)))
    if (not math.isfinite(norm_s)) or norm_s == 0.0 or norm_s <= 1e-12 * math.sqrt(float(n)):
        return None
    return (y_arm_s / norm_s).astype(np.float64, copy=False)


def _kazi_aoual_score_and_p(
    U: np.ndarray,
    gamma: np.ndarray,
    v: np.ndarray,
    *,
    is_binary_treatment: bool,
    n_min_arm: int,
    n_perm: int = 2000,
    kernel_tag: int = 0,
) -> tuple[float, float, float]:
    """Exact unit-L2 Kazi-Aoual score + ALWAYS-EXACT B=2000 permutation p-value (M1c P1-R06).

    Normalizes ``v`` strictly to unit L2 norm so all quadratic statistics, variance
    expressions, and floors are 100% scale-invariant under v -> c*v (including c < 0).
    Uses canonical row ordering and swap-invariant SeedSequence([tag, n, min(n0, n1), ...])
    for bit-exact invariance to row/column permutation, outcome affine scaling, and A <-> 1-A.
    """
    n, r = U.shape
    if n < 4 or r == 0:
        return 0.0, 0.0, 1.0
    t1 = float(np.sum(gamma))
    if not math.isfinite(t1) or t1 <= 1e-15:
        return 0.0, 0.0, 1.0

    nf = float(n)
    v_c = np.asarray(v, dtype=np.float64) - float(np.mean(v))
    v_peak = float(np.max(np.abs(v_c))) if v_c.size > 0 else 0.0
    if (not math.isfinite(v_peak)) or v_peak <= 0.0:
        return 0.0, 0.0, 1.0
    v_s_sc = v_c / v_peak
    s2_sc = float(np.dot(v_s_sc, v_s_sc))
    if (not math.isfinite(s2_sc)) or s2_sc <= 0.0:
        return 0.0, 0.0, 1.0
    v_unit = v_s_sc / math.sqrt(s2_sc)
    s2 = 1.0
    s4 = float(np.sum(v_unit * v_unit * v_unit * v_unit))

    # Spectrally centered trace variance on unit-L2 vector (scale-invariant z_obs diagnostic)
    g_bar = t1 / (nf - 1.0)
    spec_var = float(np.sum((gamma - g_bar) ** 2)) + max(0, (n - 1) - r) * (g_bar * g_bar)
    diag_k = (U * U) @ gamma
    v_diag = float(np.sum((diag_k - t1 / nf) ** 2))

    denom_4 = nf * (nf - 1.0) * (nf - 2.0) * (nf - 3.0)
    c1 = ((nf * nf - 3.0 * nf + 3.0) * (s2 * s2) - nf * (nf - 1.0) * s4) / denom_4
    c_d = (nf * (nf + 1.0) * s4 - 3.0 * (nf - 1.0) * (s2 * s2)) / (
        (nf - 1.0) * (nf - 2.0) * (nf - 3.0)
    )

    mu_q = (t1 * s2) / (nf * (nf - 1.0))
    var_q = max(0.0, (2.0 * c1 * spec_var + c_d * v_diag) / (nf * nf))

    proj = U.T @ v_unit
    q_obs = float(np.dot(gamma, proj * proj)) / nf
    var_floor = max(1e-18, 1e-15 * ((t1 * s2) / (nf * nf)) ** 2)
    z_obs = float((q_obs - mu_q) / math.sqrt(var_q)) if var_q > var_floor else 0.0

    # ALWAYS-EXACT deterministic permutation tail (zero selective Gaussian switch, P1-R06)
    diag_k2 = (U * U) @ (gamma * gamma)
    row_ord = sorted(
        range(n),
        key=lambda i: (round(float(diag_k[i]), 9), round(float(diag_k2[i]), 9)),
    )
    U_can = U[row_ord]
    ss = np.random.SeedSequence(
        [20260901, int(n), int(n_min_arm), 1 if is_binary_treatment else 2, int(kernel_tag)]
    )
    rng = np.random.default_rng(ss)
    if is_binary_treatment:
        # Exact A <-> 1-A invariance: sample n_min_arm slots normalized to unit L2 norm
        n_m = int(n_min_arm)
        if n_m <= 0 or n_m >= n:
            return q_obs, z_obs, 1.0
        p_m = float(n_m) / nf
        norm_bin = math.sqrt(float(n_m) * (1.0 - p_m))
        val_lo = -p_m / norm_bin
        val_hi = (1.0 - p_m) / norm_bin
        V_perm = np.full((n, n_perm), val_lo, dtype=np.float64)
        for b in range(n_perm):
            V_perm[rng.choice(n, size=n_m, replace=False), b] = val_hi
    else:
        v_s = np.sort(_canonicalize_vector_sign(v_unit))
        V_perm = np.zeros((n, n_perm), dtype=np.float64)
        for b in range(n_perm):
            V_perm[:, b] = rng.permutation(v_s)

    P_perm = U_can.T @ V_perm  # (r, n_perm)
    q_perm = (gamma @ (P_perm * P_perm)) / nf
    eps_tie = 1e-11 * max(1.0, abs(q_obs))
    n_ge = int(np.sum(q_perm >= q_obs - eps_tie))
    p_val = float(n_ge + 1) / float(n_perm + 1)
    return q_obs, z_obs, p_val


def _canonicalize_vector_sign(v: np.ndarray) -> np.ndarray:
    """Return +v or -v deterministically so v and -v map to the exact same vector."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.size == 0:
        return arr
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    if abs(v_min) > abs(v_max) + 1e-12:
        return -arr
    if abs(abs(v_min) - abs(v_max)) <= 1e-12:
        s3 = float(np.sum(arr * arr * arr))
        if s3 < -1e-12:
            return -arr
    return arr


def _shared_subspace_hollow_perm_p(
    U: np.ndarray,
    gamma_raw: np.ndarray,
    gamma_ridge: np.ndarray,
    a_int: np.ndarray,
    v_a: np.ndarray,
    v_y: np.ndarray,
    *,
    n_perm: int = 2000,
) -> float:
    """Monte Carlo (B=2000) hollow-kernel dual-permutation shared-subspace test (M1d P1-C02).

    Uses the hollow (zero-diagonal) kernel K^o = U diag(gamma) U^T - diag(K) for both K_raw
    and K_ridge so the O(p) self-inner-product diagonal (which vanishes in v_A^T K v_Y due to
    arm-centering v_A^T v_Y = 0) never inflates permuted null draws. Evaluates the observed
    cross-association |v_A^T K^o v_Y| against the independent sum-of-permutations null:
        S_null^(b) = |(v_A^{pi_b})^T (K^o v_Y) + (K^o v_A)^T (v_Y^{tilde{pi}_b})|
    which retains BOTH marginal associations (X_IV -> A and X_prog -> Y) under arbitrary
    unequal/correlated/near-low-rank disjoint IV+prognosis blocks, while remaining an
    honest Monte Carlo composite-null test (not an exact finite-sample randomization claim).

    Uses canonical row ordering, swap-invariant physical arm partitions (p_first, p_second),
    a canonical sign-fixed unit-L2 treatment vector va_canon, and independent child RNG
    streams from SeedSequence([20260902, n, min(n0, n1)]), yielding bit-exact invariance to
    row/column permutation, affine outcome scaling (c < 0 included), and A <-> 1-A.
    """
    n, r = U.shape
    if n < 6 or r == 0:
        return 1.0
    m0 = a_int == 0
    m1 = a_int == 1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    n_min = min(n0, n1)
    if n_min < 2:
        return 1.0

    vy_c = np.asarray(v_y, dtype=np.float64) - float(np.mean(v_y))
    vy_peak = float(np.max(np.abs(vy_c))) if vy_c.size > 0 else 0.0
    if (not math.isfinite(vy_peak)) or vy_peak <= 0.0:
        return 1.0
    vy_sc = vy_c / vy_peak
    ny_sc = math.sqrt(float(np.dot(vy_sc, vy_sc)))
    if (not math.isfinite(ny_sc)) or ny_sc == 0.0 or ny_sc <= 1e-12 * math.sqrt(float(n)):
        return 1.0
    vy_u = _canonicalize_vector_sign(vy_sc / ny_sc)

    # Canonical row order strictly invariant to row perm, col perm, A <-> 1-A, and Y -> cY + d
    diag_raw = (U * U) @ gamma_raw
    diag_rdg = (U * U) @ gamma_ridge
    row_ord = sorted(
        range(n),
        key=lambda i: (
            round(float(diag_raw[i]), 9),
            round(float(diag_rdg[i]), 9),
            round(float(vy_u[i]), 9),
        ),
    )
    U_can = U[row_ord]
    a_can = a_int[row_ord]
    vy_can = vy_u[row_ord]
    dk_raw_can = diag_raw[row_ord]
    dk_rdg_can = diag_rdg[row_ord]

    # Identify the two physical arm partitions strictly invariant to A <-> 1-A (even if n0 == n1)
    p0_idx = np.flatnonzero(a_can == 0)
    p1_idx = np.flatnonzero(a_can == 1)
    parts = [p0_idx, p1_idx]
    parts.sort(
        key=lambda idx: (
            int(idx.size),
            round(float(np.sum(dk_raw_can[idx])), 9),
            round(float(np.sum(vy_can[idx] * vy_can[idx])), 9),
            int(idx[0]),
        )
    )
    p_first, p_second = parts[0], parts[1]
    n_first = int(p_first.size)
    n_second = int(p_second.size)
    nf = float(n)
    val_first = -math.sqrt(float(n_second) / (nf * float(n_first)))
    val_second = math.sqrt(float(n_first) / (nf * float(n_second)))
    va_canon = np.full(n, val_second, dtype=np.float64)
    va_canon[p_first] = val_first

    # Pinned Monte Carlo draw order from SeedSequence([20260902, n, min(n0, n1)]) (M1e P1-D02):
    # draw all B global permutations of va_canon FIRST, then paired within-physical-arm perms of vy_can.
    ss = np.random.SeedSequence([20260902, int(n), int(n_min)])
    rng = np.random.default_rng(ss)

    Va_perm = np.full((n, n_perm), val_second, dtype=np.float64)
    for b in range(n_perm):
        Va_perm[rng.choice(n, size=n_first, replace=False), b] = val_first

    Vy_perm = np.zeros((n, n_perm), dtype=np.float64)
    vy_first = vy_can[p_first]
    vy_second = vy_can[p_second]
    for b in range(n_perm):
        Vy_perm[p_first, b] = rng.permutation(vy_first)
        Vy_perm[p_second, b] = rng.permutation(vy_second)

    g_a = U_can.T @ va_canon
    g_y = U_can.T @ vy_can

    p_kernels: list[float] = []
    for gamma, diag_k in ((gamma_raw, dk_raw_can), (gamma_ridge, dk_rdg_can)):
        kv_y = U_can @ (gamma * g_y) - diag_k * vy_can
        kv_a = U_can @ (gamma * g_a) - diag_k * va_canon
        obs = abs(float(np.dot(va_canon, kv_y)))
        t1 = Va_perm.T @ kv_y
        t2 = Vy_perm.T @ kv_a
        t_null = np.abs(t1 + t2)
        eps_tie = 1e-11 * max(1.0, abs(obs))
        n_ge = int(np.sum(t_null >= obs - eps_tie))
        p_kernels.append(float(n_ge + 1) / float(n_perm + 1))

    return float(min(1.0, 2.0 * min(p_kernels)))


_shared_subspace_cosine_perm_p = _shared_subspace_hollow_perm_p


def compute_shape_diagnostics(
    X: np.ndarray | None,
    a_int: np.ndarray,
    y_raw: np.ndarray | None = None,
    *,
    outcome_type: str = "continuous",
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute effective rank, condition number, and unit-L2 exact permutation confounding tests.

    Runs in O(n * d * min(n, d)) via thin SVD without materializing an n x n Gram matrix.
    Uses ALWAYS-EXACT B=2000 permutations for treatment association (K_raw, K_ridge) and the
    direct scale-normalized shared-subspace cosine test T_cos(K) (M1c P1-R06).
    """
    n = int(len(a_int))
    a = np.asarray(a_int, dtype=np.float64)
    n1 = int(np.sum(a_int == 1))
    n0 = n - n1
    n_min = min(n0, n1)
    Z = _standardize_shape_matrix(X)
    d_eff = int(Z.shape[1])

    empty_out: dict[str, Any] = {
        "d_manual_varying": d_eff,
        "effective_rank": 0.0,
        "p_eff_over_n_min": 0.0,
        "condition_number": 1.0,
        "global_confounding_q": None,
        "global_confounding_z": None,
        "global_confounding_p": None,
        "global_treat_p": None,
        "global_shared_conf_p": None,
    }
    if d_eff == 0 or n < 4 or n_min < 2:
        empty_out["global_confounding_p"] = 1.0
        empty_out["global_treat_p"] = 1.0
        empty_out["global_shared_conf_p"] = 1.0
        return empty_out

    # Thin SVD in O(n * d * min(n, d)) with M1f P1-D02 LAPACK scale-relative rank tolerance
    U_full, svals, _ = np.linalg.svd(Z, full_matrices=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    if (not math.isfinite(s_max)) or s_max <= 0.0:
        empty_out["global_confounding_p"] = 1.0
        empty_out["global_treat_p"] = 1.0
        empty_out["global_shared_conf_p"] = 1.0
        return empty_out

    eps_f64 = float(np.finfo(np.float64).eps)
    keep_r = svals > float(max(n, d_eff)) * eps_f64 * s_max
    U = U_full[:, keep_r]
    s_keep = svals[keep_r]
    lam = (s_keep * s_keep) / float(n)
    r_cnt = int(lam.size)
    lam_max = float(lam[0]) if r_cnt > 0 else 0.0

    tr1 = float(np.sum(lam))
    tr2 = float(np.sum(lam * lam))
    if r_cnt == 0 or tr1 <= 1e-14 or tr2 <= 1e-24:
        empty_out["global_confounding_p"] = 1.0
        empty_out["global_treat_p"] = 1.0
        empty_out["global_shared_conf_p"] = 1.0
        return empty_out

    r_eff = min(float(min(n - 1, d_eff)), (tr1 * tr1) / tr2)
    kappa = float(lam_max / float(lam[-1])) if r_cnt >= 2 else 1.0

    # Dual kernels: raw (gamma = n * lam) and ridge-whitened (gamma = lam / (lam + mean(lam)))
    gamma_raw = float(n) * lam
    lam_bar = tr1 / float(max(r_cnt, 1))
    gamma_ridge = lam / (lam + lam_bar)

    v_a = a - float(np.mean(a))
    if math.sqrt(float(np.dot(v_a, v_a))) <= 1e-12:
        empty_out["effective_rank"] = float(r_eff)
        empty_out["p_eff_over_n_min"] = float(r_eff) / float(max(n_min, 1))
        empty_out["condition_number"] = float(kappa)
        empty_out["global_confounding_p"] = 1.0
        empty_out["global_treat_p"] = 1.0
        empty_out["global_shared_conf_p"] = 1.0
        return empty_out
    q_raw_a, z_raw_a, p_raw_a = _kazi_aoual_score_and_p(
        U, gamma_raw, v_a, is_binary_treatment=True, n_min_arm=n_min, n_perm=2000, kernel_tag=0
    )
    _, z_rdg_a, p_rdg_a = _kazi_aoual_score_and_p(
        U, gamma_ridge, v_a, is_binary_treatment=True, n_min_arm=n_min, n_perm=2000, kernel_tag=1
    )
    p_treat = min(1.0, 2.0 * min(p_raw_a, p_rdg_a))

    v_y = _arm_centered_outcome_vector(
        a_int, y_raw, outcome_type=outcome_type, t_norm_ctx=t_norm_ctx, ev_ctx=ev_ctx
    )
    p_shared: float | None = None
    if v_y is not None:
        p_shared = _shared_subspace_hollow_perm_p(
            U, gamma_raw, gamma_ridge, a_int, v_a, v_y, n_perm=2000
        )
    elif y_raw is not None or outcome_type == "rmst":
        # Zero within-arm outcome variation -> zero outcome confounding (p_shared = 1.0)
        p_shared = 1.0

    return {
        "d_manual_varying": d_eff,
        "effective_rank": float(r_eff),
        "p_eff_over_n_min": float(r_eff) / float(max(n_min, 1)),
        "condition_number": float(kappa),
        "global_confounding_q": _finite_or_none(q_raw_a),
        "global_confounding_z": _finite_or_none(max(z_raw_a, z_rdg_a)),
        "global_confounding_p": _finite_or_none(p_treat),
        "global_treat_p": _finite_or_none(p_treat),
        "global_shared_conf_p": _finite_or_none(p_shared),
    }


@dataclass(frozen=True)
class PrefitFeasibilityResult:
    ate_abstained: bool
    ate_abstention_reasons: tuple[str, ...]
    ate_warnings: tuple[str, ...]
    metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_prefit_feasibility(
    study: FactualStudy,
    a_int: np.ndarray,
    y_raw: np.ndarray,
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> PrefitFeasibilityResult:
    """Gate I1: Sample size, per-arm counts, and binary/RMST event support."""
    n = int(len(a_int))
    m0 = a_int == 0
    m1 = a_int == 1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    n_min = min(n0, n1)
    ot = study.outcome_type

    reasons: list[str] = []
    warnings_ate: list[str] = []
    metrics: dict[str, Any] = {
        "n_ctx": n,
        "n0": n0,
        "n1": n1,
    }

    if n < 24 or n_min < 10:
        reasons.append("insufficient_sample_size")
    elif n < 80 or n_min < 25:
        warnings_ate.append("small_sample_size_warning")

    if ot == "binary":
        k0 = int(np.sum(y_raw[m0] > 0.5)) if n0 > 0 else 0
        k1 = int(np.sum(y_raw[m1] > 0.5)) if n1 > 0 else 0
        min_cell = min(k0, n0 - k0, k1, n1 - k1)
        metrics["binary_min_arm_event_cell"] = int(min_cell)
        if min_cell < 5:
            warnings_ate.append("sparse_outcome_warning")
    elif ot == "rmst" and t_norm_ctx is not None and ev_ctx is not None:
        t_c = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
        ev = np.asarray(ev_ctx, dtype=np.int8)
        at_h = t_c >= 1.0 - 1e-12
        ev_pre = (ev == 1) & (~at_h)
        resolved = ev_pre | at_h
        n_ev0 = int(np.sum(ev_pre & m0))
        n_ev1 = int(np.sum(ev_pre & m1))
        n_risk0 = int(np.sum(at_h & m0))
        n_risk1 = int(np.sum(at_h & m1))
        n_res0 = int(np.sum(resolved & m0))
        n_res1 = int(np.sum(resolved & m1))
        metrics.update(
            {
                "rmst_events_arm0": n_ev0,
                "rmst_events_arm1": n_ev1,
                "rmst_at_risk_h_arm0": n_risk0,
                "rmst_at_risk_h_arm1": n_risk1,
                "rmst_resolved_arm0": n_res0,
                "rmst_resolved_arm1": n_res1,
            }
        )
        if min(n_res0, n_res1) < 5:
            reasons.append("insufficient_sample_size")
        elif min(n_ev0, n_ev1) < 5 or min(n_risk0, n_risk1) < 10:
            warnings_ate.append("sparse_outcome_warning")

    reasons_u = tuple(sorted(set(reasons)))
    warnings_u = tuple(sorted(set(warnings_ate)))
    return PrefitFeasibilityResult(
        ate_abstained=bool(reasons_u),
        ate_abstention_reasons=reasons_u,
        ate_warnings=warnings_u,
        metrics=metrics,
    )


def _calibrated_smd_threshold(
    ess0: float,
    ess1: float,
    d_bal: int,
    base_thr: float,
) -> float:
    """Kish-SE fallback Bonferroni corroboration threshold when coordinate matrix is omitted."""
    d_use = max(1, int(d_bal))
    se_smd = math.sqrt(1.0 / max(float(ess0), 1.0) + 1.0 / max(float(ess1), 1.0))
    z_bonf = float(sp_stats.norm.ppf(1.0 - 0.005 / float(d_use)))
    return max(float(base_thr), z_bonf * se_smd)


def compute_weighted_smd_sandwich_stats(
    X_bal: np.ndarray | None,
    a_int: np.ndarray,
    al0: np.ndarray,
    al1: np.ndarray,
    ess0: float,
    ess1: float,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Coordinate-wise Hajek sandwich SE floored by Kish SE for weighted SMD (M1f P1-D05).

    Empirically calibrated asymptotic corroboration heuristic (NOT claimed as an exact
    finite-sample null theorem under X-dependent IPW weights). Uses full-cohort unweighted
    population SD (ddof=0) denominator matching unified_v3.py:8191-8197 verbatim (zero
    div-by-0 when X == A, clean singleton-arm and all-missing branches, explicit resolved-row
    active_mask support for RMST compound weights).
    Returns ``(abs_smd_vec, se_smd_vec, d_bal)``.
    """
    if X_bal is None:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0
    arr = np.asarray(X_bal, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(a_int) or arr.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0
    if active_mask is not None:
        act = np.asarray(active_mask, dtype=bool).reshape(-1)
        if act.size != len(a_int):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0
    else:
        act = np.ones(len(a_int), dtype=bool)
    m0 = (a_int == 0) & act
    m1 = (a_int == 1) & act
    if int(np.sum(m0)) < 1 or int(np.sum(m1)) < 1:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0

    w0 = np.where(np.isfinite(al0[m0]) & (al0[m0] > 0.0), al0[m0], 0.0)
    w1 = np.where(np.isfinite(al1[m1]) & (al1[m1] > 0.0), al1[m1], 0.0)
    s0 = float(np.sum(w0))
    s1 = float(np.sum(w1))
    if s0 <= 1e-12 or s1 <= 1e-12:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0
    wt0 = w0 / s0
    wt1 = w1 / s1
    ess0_act = _within_arm_ess_and_leverage(w0)[0]
    ess1_act = _within_arm_ess_and_leverage(w1)[0]
    se_kish = math.sqrt(1.0 / max(float(ess0_act), 1.0) + 1.0 / max(float(ess1_act), 1.0))

    abs_smds: list[float] = []
    se_smds: list[float] = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        med = float(np.median(np.sort(col[fin])))
        x = np.where(fin, col, med).astype(np.float64, copy=False)
        mu_all = float(np.mean(x))
        s_all = float(np.std(x, ddof=0))
        if (not math.isfinite(s_all)) or s_all <= 1e-8 * max(1.0, abs(mu_all)):
            continue
        x0 = x[m0]
        x1 = x[m1]
        mu0_w = float(np.dot(wt0, x0))
        mu1_w = float(np.dot(wt1, x1))
        smd_j = abs(mu1_w - mu0_w) / s_all
        var_h0 = float(np.sum((wt0 * wt0) * ((x0 - mu0_w) ** 2)))
        var_h1 = float(np.sum((wt1 * wt1) * ((x1 - mu1_w) ** 2)))
        se_sand_j = math.sqrt(max(var_h0 + var_h1, 0.0)) / s_all
        abs_smds.append(smd_j)
        se_smds.append(max(se_sand_j, se_kish))
    return (
        np.asarray(abs_smds, dtype=np.float64),
        np.asarray(se_smds, dtype=np.float64),
        len(abs_smds),
    )


def _swap_sym_folds_diag(a_int: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Exact treatment-swap-symmetric stratified K-fold split for diagnostic inner CV."""
    a = np.asarray(a_int, dtype=np.int64).reshape(-1)
    n = int(a.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    n0 = int(np.sum(a == 0))
    n1 = int(np.sum(a == 1))
    if int(n_folds) <= 1 or min(n0, n1) < 2 or n < 2:
        return np.zeros(n, dtype=np.int64)
    k_eff = max(2, min(int(n_folds), min(n0, n1)))
    perm = np.random.default_rng(int(seed)).permutation(n)
    folds = np.zeros(n, dtype=np.int64)
    p0 = perm[a[perm] == 0]
    p1 = perm[a[perm] == 1]
    folds[p0] = np.arange(len(p0), dtype=np.int64) % k_eff
    folds[p1] = np.arange(len(p1), dtype=np.int64) % k_eff
    return folds


def _fit_swap_sym_l2_logistic_diag(
    Z_tr: np.ndarray,
    a_tr: np.ndarray,
    Z_va: np.ndarray,
    *,
    lam: float = 2.0,
) -> np.ndarray:
    """Strictly swap-symmetrized L2-penalized logistic regression for diagnostic e_conf_oof."""
    n_va = int(Z_va.shape[0])
    p_bar = float(np.clip(np.mean(a_tr), 1e-4, 1.0 - 1e-4))
    if Z_tr.shape[1] == 0 or len(a_tr) < 4 or float(np.std(a_tr)) < 1e-12:
        return np.full(n_va, p_bar, dtype=np.float64)
    lam_f = max(float(lam), 1e-6)

    def _fit_one(y_bin: np.ndarray) -> np.ndarray:
        pb = float(np.clip(np.mean(y_bin), 1e-4, 1.0 - 1e-4))
        b0 = np.zeros(Z_tr.shape[1] + 1, dtype=np.float64)
        b0[0] = math.log(pb / (1.0 - pb))

        def _obj(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(Z_tr @ b[1:] + b[0], -30.0, 30.0)
            p = sp_expit(eta)
            val = float(np.sum(np.logaddexp(0.0, eta) - y_bin * eta)) + 0.5 * lam_f * float(np.dot(b[1:], b[1:]))
            res = p - y_bin
            grad = np.zeros_like(b)
            grad[0] = float(np.sum(res))
            grad[1:] = Z_tr.T @ res + lam_f * b[1:]
            return val, grad

        res_opt = sp_minimize(_obj, b0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
        coef = res_opt.x if (res_opt.x is not None and np.all(np.isfinite(res_opt.x))) else b0
        return sp_expit(np.clip(Z_va @ coef[1:] + coef[0], -30.0, 30.0))

    y_pos = np.asarray(a_tr, dtype=np.float64)
    p1 = _fit_one(y_pos)
    p0 = _fit_one(1.0 - y_pos)
    return np.clip(0.5 * (p1 + (1.0 - p0)), 1e-4, 1.0 - 1e-4)


def _fit_ridge_svd_pred(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_evals: Sequence[np.ndarray],
    *,
    lam_grid: tuple[float, ...] = (0.2, 2.0, 20.0),
) -> tuple[list[np.ndarray], float]:
    """O(p)-invariant GCV-selected ridge predictor via thin SVD (strictly training-only)."""
    n_tr, p = Z_tr.shape
    if n_tr < 6 or p == 0 or float(np.std(y_tr)) < 1e-12:
        return [np.zeros(int(Ze.shape[0]), dtype=np.float64) for Ze in Z_evals], 0.0
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu
    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    s_max = float(s[0]) if s.size > 0 else 0.0
    if not math.isfinite(s_max) or s_max <= 1e-12:
        return [np.zeros(int(Ze.shape[0]), dtype=np.float64) for Ze in Z_evals], 0.0
    keep = s > float(max(n_tr, p)) * float(np.finfo(np.float64).eps) * s_max
    if not np.any(keep):
        return [np.zeros(int(Ze.shape[0]), dtype=np.float64) for Ze in Z_evals], 0.0
    U_k = U[:, keep]
    s_k = s[keep]
    Vt_k = Vt[keep, :]
    s2 = s_k * s_k
    uty = U_k.T @ yc
    ss_tot = float(np.dot(yc, yc))
    scale_lam = float(max(p, 1)) / float(max(n_tr, 1))

    best_gcv = float("inf")
    best_lam = float(lam_grid[-1]) * max(scale_lam, 1.0)
    best_r2 = 0.0
    for mult in lam_grid:
        lam = max(float(mult) * max(scale_lam, 1.0), 1e-4)
        filt = s2 / (s2 + lam)
        yhat_c = U_k @ (filt * uty)
        res = yc - yhat_c
        rss = float(np.dot(res, res))
        dof = float(np.sum(filt)) + 1.0
        denom = max(1.0 - dof / float(n_tr), 0.10)
        gcv = (rss / float(n_tr)) / (denom * denom)
        r2_gcv = 1.0 - gcv / max(ss_tot / float(n_tr), 1e-12)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam
            best_r2 = r2_gcv

    w_coef = Vt_k.T @ ((s_k / (s2 + best_lam)) * uty)
    preds = [Ze @ w_coef + y_mu for Ze in Z_evals]
    return preds, float(best_r2)


def compute_fold_local_confounder_screened_propensity(
    *,
    a_int: np.ndarray,
    y_raw: np.ndarray | None,
    folds: np.ndarray,
    X_ctx: np.ndarray | None = None,
    fold_X_by_k: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    outcome_type: str = "continuous",
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Diagnostic-only strictly D_{-k}-local confounder-screened propensity for Gate I3 (T2a).

    CRITICAL ANTI-LEAKAGE FIREWALL:
      - Used EXCLUSIVELY inside Gate I3 (evaluate_postfit_ate_feasibility) to distinguish
        pure instruments (X_I _|_ Y(a) | X_C, X_P) from true confounders causing ESS collapse.
      - NEVER passed to TMLE, AIPW, Direct Riesz, Gate I4, or Stratified Bounds!
      - Strictly fold-local (every imputation, scale, outcome screen, ridge index, and
        swap-symmetrized logistic fit runs strictly inside D_{-k}; ZERO D_k contact!).
      - Exact treatment-swap (A <-> 1-A), column-permutation, affine-Y (c > 0 & c < 0),
        and RMST horizon-scale invariance.
    """
    a_arr = np.asarray(a_int, dtype=np.int64).reshape(-1)
    f_arr = np.asarray(folds, dtype=np.int64).reshape(-1)
    n = int(a_arr.size)
    p_glob = float(np.clip(np.mean(a_arr), 1e-4, 1.0 - 1e-4)) if n > 0 else 0.5
    e_conf_oof = np.full(n, p_glob, dtype=np.float64)
    n_selected_by_fold: list[int] = []
    used_ridge_by_fold: list[bool] = []

    if n < 8 or f_arr.size != n:
        return {
            "e_conf_oof": e_conf_oof,
            "n_selected_by_fold": n_selected_by_fold,
            "used_ridge_by_fold": used_ridge_by_fold,
        }

    y_all = np.asarray(y_raw, dtype=np.float64).reshape(-1) if y_raw is not None else None
    t_all = np.asarray(t_norm_ctx, dtype=np.float64).reshape(-1) if t_norm_ctx is not None else None
    ev_all = np.asarray(ev_ctx, dtype=np.int8).reshape(-1) if ev_ctx is not None else None

    for kf in np.unique(f_arr):
        ki = int(kf)
        tr = np.flatnonzero(f_arr != kf)
        va = np.flatnonzero(f_arr == kf)
        if tr.size < 8 or va.size == 0:
            continue
        a_tr = a_arr[tr]
        p_tr_bar = float(np.clip(np.mean(a_tr), 1e-4, 1.0 - 1e-4))
        if int(np.sum(a_tr == 0)) < 3 or int(np.sum(a_tr == 1)) < 3:
            e_conf_oof[va] = p_tr_bar
            n_selected_by_fold.append(0)
            used_ridge_by_fold.append(False)
            continue

        if fold_X_by_k is not None and ki in fold_X_by_k:
            X_tr_raw = np.asarray(fold_X_by_k[ki][0], dtype=np.float64)
            X_va_raw = np.asarray(fold_X_by_k[ki][1], dtype=np.float64)
        elif X_ctx is not None:
            X_full = np.asarray(X_ctx, dtype=np.float64)
            X_tr_raw = X_full[tr]
            X_va_raw = X_full[va]
        else:
            e_conf_oof[va] = p_tr_bar
            n_selected_by_fold.append(0)
            used_ridge_by_fold.append(False)
            continue

        if X_tr_raw.ndim != 2 or X_va_raw.ndim != 2 or X_tr_raw.shape[1] == 0 or X_tr_raw.shape[1] != X_va_raw.shape[1]:
            e_conf_oof[va] = p_tr_bar
            n_selected_by_fold.append(0)
            used_ridge_by_fold.append(False)
            continue

        # 1. Strictly D_{-k}-local standardization + canonical column sorting (col_perm invariant!)
        n_tr = int(X_tr_raw.shape[0])
        n_va = int(X_va_raw.shape[0])
        tr_cols: list[np.ndarray] = []
        va_cols: list[np.ndarray] = []
        col_keys: list[bytes] = []
        for j in range(X_tr_raw.shape[1]):
            c_tr = X_tr_raw[:, j]
            fin_tr = np.isfinite(c_tr)
            if int(np.sum(fin_tr)) < 4:
                continue
            med_j = float(np.median(np.sort(c_tr[fin_tr])))
            x_tr_i = np.where(fin_tr, c_tr, med_j)
            max_a = float(np.max(np.abs(x_tr_i)))
            if (not math.isfinite(max_a)) or max_a <= 0.0:
                continue
            x_tr_s = x_tr_i / max_a
            mu_s = float(np.mean(x_tr_s))
            xc_s = x_tr_s - mu_s
            sd_s = math.sqrt(float(np.mean(xc_s * xc_s)))
            if (not math.isfinite(sd_s)) or sd_s <= 1e-12:
                continue
            z_tr_j = np.clip(xc_s / sd_s, -8.0, 8.0)
            c_va = X_va_raw[:, j]
            x_va_i = np.where(np.isfinite(c_va), c_va, med_j)
            z_va_j = np.clip(((x_va_i / max_a) - mu_s) / sd_s, -8.0, 8.0)
            tr_cols.append(z_tr_j)
            va_cols.append(z_va_j)
            b_pos = np.round(z_tr_j, 9).tobytes()
            b_neg = np.round(-z_tr_j, 9).tobytes()
            col_keys.append(b_pos if b_pos <= b_neg else b_neg)

        if not tr_cols:
            e_conf_oof[va] = p_tr_bar
            n_selected_by_fold.append(0)
            used_ridge_by_fold.append(False)
            continue

        ord_cols = sorted(range(len(tr_cols)), key=lambda idx: col_keys[idx])
        Z_tr = np.column_stack([tr_cols[idx] for idx in ord_cols])
        Z_va = np.column_stack([va_cols[idx] for idx in ord_cols])
        p_dim = int(Z_tr.shape[1])

        # 2. Fold-local arm-centered outcome surrogate (binary, continuous, or RMST Buckley-James)
        y_tr_surr = _arm_centered_outcome_vector(
            a_tr,
            y_all[tr] if y_all is not None else None,
            outcome_type=outcome_type,
            t_norm_ctx=t_all[tr] if t_all is not None else None,
            ev_ctx=ev_all[tr] if ev_all is not None else None,
        )
        if y_tr_surr is None:
            e_conf_oof[va] = p_tr_bar
            n_selected_by_fold.append(0)
            used_ridge_by_fold.append(False)
            continue

        # 3. Part A: Swap-symmetric within-arm linear + quadratic outcome relevance with BH-FDR (q=0.05)
        m0_tr = a_tr == 0
        m1_tr = a_tr == 1

        def _col_chi2_pvals(X_sub: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
            ns = int(X_sub.shape[0])
            if ns < 6 or float(np.std(y_sub)) < 1e-12:
                return np.ones(X_sub.shape[1], dtype=np.float64)
            yc = y_sub - float(np.mean(y_sub))
            yn = math.sqrt(float(np.dot(yc, yc)))
            if yn <= 1e-12:
                return np.ones(X_sub.shape[1], dtype=np.float64)
            yu = yc / yn
            # Linear correlation chi2 (1 DOF)
            xc = X_sub - np.mean(X_sub, axis=0, keepdims=True)
            xn = np.sqrt(np.sum(xc * xc, axis=0))
            r_lin = np.where(xn > 1e-12, (xc.T @ yu) / np.maximum(xn, 1e-12), 0.0)
            chi2_lin = float(ns) * np.minimum(r_lin * r_lin, 0.999999)
            p_lin = sp_stats.chi2.sf(chi2_lin, df=1)
            # Quadratic correlation chi2 (1 DOF, detects symmetric U-shaped/threshold confounders)
            x2 = xc * xc
            x2c = x2 - np.mean(x2, axis=0, keepdims=True)
            x2n = np.sqrt(np.sum(x2c * x2c, axis=0))
            r_q = np.where(x2n > 1e-12, (x2c.T @ yu) / np.maximum(x2n, 1e-12), 0.0)
            chi2_q = float(ns) * np.minimum(r_q * r_q, 0.999999)
            p_q = sp_stats.chi2.sf(chi2_q, df=1)
            return np.minimum(1.0, 2.0 * np.minimum(p_lin, p_q))

        p_pool = _col_chi2_pvals(Z_tr, y_tr_surr)
        p_a0 = _col_chi2_pvals(Z_tr[m0_tr], y_tr_surr[m0_tr])
        p_a1 = _col_chi2_pvals(Z_tr[m1_tr], y_tr_surr[m1_tr])
        # Exact swap-symmetric per-column combined p-value (Bonferroni across 3 channels)
        p_col = np.minimum(1.0, 3.0 * np.minimum(p_pool, np.minimum(p_a0, p_a1)))

        # BH-FDR at q=0.05 (capped at p <= 0.01) so pure IVs stay excluded while true confounders enter!
        ord_p = np.argsort(p_col, kind="mergesort")
        p_sorted = p_col[ord_p]
        bh_thresh = 0.05 * np.arange(1, p_dim + 1, dtype=np.float64) / float(p_dim)
        bh_pass = np.flatnonzero((p_sorted <= bh_thresh) & (p_sorted <= 0.01))
        d_cap = min(p_dim, max(8, n_tr // 4))
        sel_idx: list[int] = []
        if bh_pass.size > 0:
            k_bh = int(bh_pass[-1]) + 1
            p_cut = float(p_sorted[k_bh - 1])
            cand_sel = [j for j in range(p_dim) if float(p_col[j]) <= p_cut + 1e-12]
            cand_sel.sort(key=lambda j: (round(float(p_col[j]), 10), col_keys[ord_cols[j]]))
            sel_idx = cand_sel[:d_cap]

        feat_tr_parts: list[np.ndarray] = []
        feat_va_parts: list[np.ndarray] = []
        if sel_idx:
            feat_tr_parts.append(Z_tr[:, sel_idx])
            feat_va_parts.append(Z_va[:, sel_idx])

        # Part A2: Fast Bonferroni-gated 2-way outcome interaction rescue on top-16 columns
        # (catches zero-marginal 2-way confounded ESS collapse while staying silent on pure IVs!)
        n_pair_base = min(p_dim, 16)
        if n_pair_base >= 2:
            # Select top-16 by marginal variance / outcome score canonically
            base_ord = sorted(range(p_dim), key=lambda j: (round(float(p_col[j]), 9), col_keys[ord_cols[j]]))[:n_pair_base]
            n_pairs = (n_pair_base * (n_pair_base - 1)) // 2
            p_pair_thr = 0.05 / float(max(n_pairs, 1))
            y_u_tr = y_tr_surr / max(math.sqrt(float(np.dot(y_tr_surr, y_tr_surr))), 1e-12)
            pair_hits: list[tuple[float, bytes, np.ndarray, np.ndarray]] = []
            for ii in range(n_pair_base):
                ji = base_ord[ii]
                for jj in range(ii + 1, n_pair_base):
                    jk = base_ord[jj]
                    prod_tr = Z_tr[:, ji] * Z_tr[:, jk]
                    pm = float(np.mean(prod_tr))
                    pc = prod_tr - pm
                    ps = math.sqrt(float(np.mean(pc * pc)))
                    if ps <= 1e-12:
                        continue
                    r_p = float(np.dot(pc, y_u_tr)) / (math.sqrt(float(n_tr)) * ps)
                    chi2_p = float(n_tr) * min(r_p * r_p, 0.999999)
                    pv_p = float(sp_stats.chi2.sf(chi2_p, df=1))
                    if pv_p <= p_pair_thr:
                        z_p_tr = np.clip(pc / ps, -8.0, 8.0)
                        z_p_va = np.clip((Z_va[:, ji] * Z_va[:, jk] - pm) / ps, -8.0, 8.0)
                        pair_hits.append((round(pv_p, 12), col_keys[ord_cols[ji]] + col_keys[ord_cols[jk]], z_p_tr, z_p_va))
            if pair_hits:
                pair_hits.sort(key=lambda t_it: (t_it[0], t_it[1]))
                for _, _, ptr, pva in pair_hits[:4]:
                    feat_tr_parts.append(ptr[:, None])
                    feat_va_parts.append(pva[:, None])

        # Part B: O(p)-invariant inner-OOF prognostic ridge indices (recovers rotated dense confounders!)
        in_f = _swap_sym_folds_diag(a_tr, 3, seed=20261011 + ki)
        m_pool_tr = np.zeros(n_tr, dtype=np.float64)
        m_a0_tr = np.zeros(n_tr, dtype=np.float64)
        m_a1_tr = np.zeros(n_tr, dtype=np.float64)
        for ik in np.unique(in_f):
            itr_i = np.flatnonzero(in_f != ik)
            iva_i = np.flatnonzero(in_f == ik)
            if itr_i.size < 6 or iva_i.size == 0:
                continue
            pr_p, _ = _fit_ridge_svd_pred(Z_tr[itr_i], y_tr_surr[itr_i], [Z_tr[iva_i]])
            m_pool_tr[iva_i] = pr_p[0]
            itr_0 = itr_i[a_tr[itr_i] == 0]
            itr_1 = itr_i[a_tr[itr_i] == 1]
            if itr_0.size >= 6:
                pr_0, _ = _fit_ridge_svd_pred(Z_tr[itr_0], y_tr_surr[itr_0], [Z_tr[iva_i]])
                m_a0_tr[iva_i] = pr_0[0]
            if itr_1.size >= 6:
                pr_1, _ = _fit_ridge_svd_pred(Z_tr[itr_1], y_tr_surr[itr_1], [Z_tr[iva_i]])
                m_a1_tr[iva_i] = pr_1[0]

        ss_y = float(np.dot(y_tr_surr, y_tr_surr))
        r2_pool_in = 1.0 - float(np.dot(y_tr_surr - m_pool_tr, y_tr_surr - m_pool_tr)) / max(ss_y, 1e-12)
        r2_0_in = (
            1.0
            - float(np.dot(y_tr_surr[m0_tr] - m_a0_tr[m0_tr], y_tr_surr[m0_tr] - m_a0_tr[m0_tr]))
            / max(float(np.dot(y_tr_surr[m0_tr], y_tr_surr[m0_tr])), 1e-12)
            if int(np.sum(m0_tr)) >= 6
            else 0.0
        )
        r2_1_in = (
            1.0
            - float(np.dot(y_tr_surr[m1_tr] - m_a1_tr[m1_tr], y_tr_surr[m1_tr] - m_a1_tr[m1_tr]))
            / max(float(np.dot(y_tr_surr[m1_tr], y_tr_surr[m1_tr])), 1e-12)
            if int(np.sum(m1_tr)) >= 6
            else 0.0
        )
        used_ridge_k = False
        if max(r2_pool_in, r2_0_in, r2_1_in) > 0.02:
            used_ridge_k = True
            # Refit strictly on D_{-k} to transform Z_va (while keeping inner-OOF m_*_tr for Z_tr!)
            [m_pool_va], _ = _fit_ridge_svd_pred(Z_tr, y_tr_surr, [Z_va])
            [m_a0_va], _ = _fit_ridge_svd_pred(Z_tr[m0_tr], y_tr_surr[m0_tr], [Z_va])
            [m_a1_va], _ = _fit_ridge_svd_pred(Z_tr[m1_tr], y_tr_surr[m1_tr], [Z_va])
            # Swap-symmetrized orthogonal combinations: avg (invariant) & diff (sign-flips)
            m_avg_tr = 0.5 * (m_a0_tr + m_a1_tr)
            m_avg_va = 0.5 * (m_a0_va + m_a1_va)
            m_dif_tr = 0.5 * (m_a1_tr - m_a0_tr)
            m_dif_va = 0.5 * (m_a1_va - m_a0_va)
            for v_tr, v_va in ((m_pool_tr, m_pool_va), (m_avg_tr, m_avg_va), (m_dif_tr, m_dif_va)):
                vm = float(np.mean(v_tr))
                vs = float(np.std(v_tr - vm, ddof=0))
                if math.isfinite(vs) and vs > 1e-12:
                    feat_tr_parts.append(np.clip((v_tr - vm) / vs, -8.0, 8.0)[:, None])
                    feat_va_parts.append(np.clip((v_va - vm) / vs, -8.0, 8.0)[:, None])

        n_selected_by_fold.append(len(sel_idx))
        used_ridge_by_fold.append(used_ridge_k)

        if not feat_tr_parts:
            e_conf_oof[va] = p_tr_bar
            continue

        Z_y_tr = np.hstack(feat_tr_parts)
        Z_y_va = np.hstack(feat_va_parts)

        # 4. Inner 3-fold log-loss CV over lambda in {0.5, 2.0, 10.0, 50.0} (strictly inside D_{-k})
        lam_cands = (0.5, 2.0, 10.0, 50.0)
        best_lam = 2.0
        best_ll = float("inf")
        a_tr_f = a_tr.astype(np.float64)
        uniq_in = np.unique(in_f)
        if uniq_in.size >= 2:
            for lam_c in lam_cands:
                p_cv = np.full(n_tr, p_tr_bar, dtype=np.float64)
                for ik in uniq_in:
                    itr_i = np.flatnonzero(in_f != ik)
                    iva_i = np.flatnonzero(in_f == ik)
                    if itr_i.size >= 4 and iva_i.size > 0:
                        p_cv[iva_i] = _fit_swap_sym_l2_logistic_diag(
                            Z_y_tr[itr_i], a_tr[itr_i], Z_y_tr[iva_i], lam=lam_c
                        )
                ll_c = -float(np.mean(a_tr_f * np.log(p_cv) + (1.0 - a_tr_f) * np.log1p(-p_cv)))
                if ll_c < best_ll:
                    best_ll = ll_c
                    best_lam = lam_c

        e_conf_oof[va] = _fit_swap_sym_l2_logistic_diag(Z_y_tr, a_tr, Z_y_va, lam=best_lam)

    return {
        "e_conf_oof": e_conf_oof,
        "n_selected_by_fold": n_selected_by_fold,
        "used_ridge_by_fold": used_ridge_by_fold,
    }


def _weighted_smd_sq_1d(
    x: np.ndarray,
    a_int: np.ndarray,
    al0: np.ndarray,
    al1: np.ndarray,
) -> float:
    """Scale-invariant squared Hajek-weighted standardized mean difference (swap & sign invariant)."""
    m0 = a_int == 0
    m1 = a_int == 1
    if not np.any(m0) or not np.any(m1):
        return 0.0
    xf = np.asarray(x, dtype=np.float64)
    sd_x = float(np.std(xf, ddof=0))
    if (not math.isfinite(sd_x)) or sd_x <= 1e-12 * max(1.0, float(np.max(np.abs(xf)))):
        return 0.0
    w0 = np.maximum(np.asarray(al0[m0], dtype=np.float64), 0.0)
    w1 = np.maximum(np.asarray(al1[m1], dtype=np.float64), 0.0)
    s0 = float(np.sum(w0))
    s1 = float(np.sum(w1))
    if s0 <= 1e-12 or s1 <= 1e-12:
        return 0.0
    mu0_w = float(np.dot(w0, xf[m0])) / s0
    mu1_w = float(np.dot(w1, xf[m1])) / s1
    d = (mu1_w - mu0_w) / sd_x
    return float(d * d) if math.isfinite(d) else 0.0


def _fit_arm_sym_oal_weights(
    Z_sub: np.ndarray,
    a_sub: np.ndarray,
    y_sub: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Arm-symmetric, affine-Y-invariant (c>0 & c<0) Shortreed-Ertefaie ridge outcome weights.

    Standardizes ``y_sub`` strictly on the supplied training split, fits L2 ridge outcome
    regressions separately in arm 0 and arm 1, and returns
    ``(omega_raw, r2_lin_oof_proxy)`` with ``omega_raw[j] = 0.5 * (|beta0_j| + |beta1_j|)``.
    """
    n_s, p = Z_sub.shape
    if n_s < 8 or p == 0:
        return np.zeros(p, dtype=np.float64), 0.0
    yf = np.asarray(y_sub, dtype=np.float64)
    y_mu = float(np.mean(yf))
    y_sd = float(np.std(yf - y_mu, ddof=0))
    if (not math.isfinite(y_sd)) or y_sd <= 1e-12:
        return np.zeros(p, dtype=np.float64), 0.0
    y_std = (yf - y_mu) / y_sd

    betas: list[np.ndarray] = []
    r2s: list[float] = []
    for arm_v in (0, 1):
        ma = a_sub == arm_v
        na = int(np.sum(ma))
        if na < 4:
            betas.append(np.zeros(p, dtype=np.float64))
            r2s.append(0.0)
            continue
        Za = Z_sub[ma]
        ya = y_std[ma]
        ya_c = ya - float(np.mean(ya))
        if float(np.std(ya_c, ddof=0)) <= 1e-12:
            betas.append(np.zeros(p, dtype=np.float64))
            r2s.append(0.0)
            continue
        Za_c = Za - np.mean(Za, axis=0, keepdims=True)
        U, s, Vt = np.linalg.svd(Za_c, full_matrices=False)
        s_max = float(s[0]) if s.size > 0 else 0.0
        if (not math.isfinite(s_max)) or s_max <= 1e-12:
            betas.append(np.zeros(p, dtype=np.float64))
            r2s.append(0.0)
            continue
        keep = s > float(max(na, p)) * float(np.finfo(np.float64).eps) * s_max
        if not np.any(keep):
            betas.append(np.zeros(p, dtype=np.float64))
            r2s.append(0.0)
            continue
        U_k, s_k, Vt_k = U[:, keep], s[keep], Vt[keep, :]
        s2 = s_k * s_k
        uty = U_k.T @ ya_c
        ss_a = float(np.dot(ya_c, ya_c))
        scale_l = float(max(p, 1)) / float(max(na, 1))
        best_gcv = float("inf")
        best_lam = 20.0 * max(scale_l, 1.0)
        best_r2 = 0.0
        for mult in (0.5, 2.0, 10.0, 40.0):
            lam = max(float(mult) * max(scale_l, 1.0), 1e-3)
            filt = s2 / (s2 + lam)
            res = ya_c - (U_k @ (filt * uty))
            dof = float(np.sum(filt)) + 1.0
            den = max(1.0 - dof / float(na), 0.15)
            gcv = (float(np.dot(res, res)) / float(na)) / (den * den)
            r2_g = max(0.0, 1.0 - gcv / max(ss_a / float(na), 1e-12))
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = lam
                best_r2 = r2_g
        w_a = Vt_k.T @ ((s_k / (s2 + best_lam)) * uty)
        betas.append(np.abs(w_a))
        r2s.append(float(best_r2))
    omega = 0.5 * (betas[0] + betas[1])
    return omega, float(0.5 * (r2s[0] + r2s[1]))


def _dropped_propensity_resid_coupling_z(
    e_in_c: np.ndarray,
    e_oal_in: np.ndarray,
    a_tr: np.ndarray,
    r0_s: np.ndarray,
    r1_s: np.ndarray,
    *,
    include_quadratic: bool = False,
) -> tuple[float, float]:
    """Swap- & affine-Y-invariant HC1 z-stats between dropped propensity logit and Y - mu_A.

    Tests whether propensity variation dropped by e_oal (Delta_eta = logit(e_in) - proj(logit(e_in)|logit(e_oal)))
    retains residual within-arm confounding with r_A = (Y - mu_A) / sd_Y.
    Under ANY true pure IV, E[Delta_eta * r_A | A=a] = 0 and E[(Delta_eta^2 - E[Delta_eta^2]) * r_A | A=a] = 0;
    under residual nonlinear/orthogonal confounding captured by e_in and missed by mu_in, Delta_eta
    (or Delta_eta^2) is strongly coupled to r_A without IPW weight variance explosion.
    """
    n_tr = int(a_tr.size)
    if n_tr < 16:
        return 0.0, 0.0
    eta0 = np.log(e_in_c / (1.0 - e_in_c))
    eta_o = np.log(e_oal_in / (1.0 - e_oal_in))
    e0_c = eta0 - float(np.mean(eta0))
    var_e0 = float(np.dot(e0_c, e0_c))
    if var_e0 <= 1e-12:
        return 0.0, 0.0
    eo_c = eta_o - float(np.mean(eta_o))
    den_o = float(np.dot(eo_c, eo_c))
    slope = (float(np.dot(e0_c, eo_c)) / den_o) if den_o > 1e-12 else 0.0
    d_eta = e0_c - slope * eo_c
    # Only flag genuinely dropped propensity signal (>5% of logit(e_in) variance).
    if float(np.dot(d_eta, d_eta)) <= 0.05 * var_e0:
        return 0.0, 0.0

    def _hc1_z_for_basis(basis_vec: np.ndarray) -> tuple[float, float]:
        u_pool = np.zeros(n_tr, dtype=np.float64)
        z_arms: list[float] = []
        for arm_v, r_arm in ((0, r0_s), (1, r1_s)):
            ma = a_tr == arm_v
            na = int(np.sum(ma))
            if na < 6:
                z_arms.append(0.0)
                continue
            ba = basis_vec[ma] - float(np.mean(basis_vec[ma]))
            ra_c = r_arm[ma] - float(np.mean(r_arm[ma]))
            u_a = ba * ra_c
            u_pool[ma] = u_a
            v_a = float(np.var(u_a, ddof=1)) / float(na)
            m_a = abs(float(np.mean(u_a)))
            z_arms.append((m_a / math.sqrt(v_a)) if v_a > 1e-18 else 0.0)
        v_p = float(np.var(u_pool, ddof=1)) / float(n_tr)
        m_p = abs(float(np.mean(u_pool)))
        z_pool = (m_p / math.sqrt(v_p)) if v_p > 1e-18 else 0.0
        return float(z_pool), float(max(z_arms) if z_arms else 0.0)

    zp_lin, za_lin = _hc1_z_for_basis(d_eta)
    if not include_quadratic:
        return zp_lin, za_lin
    sd_de = float(np.std(d_eta))
    if not math.isfinite(sd_de) or sd_de <= 1e-12:
        return zp_lin, za_lin
    d_q = np.clip((d_eta / sd_de) ** 2 - 1.0, -6.0, 6.0)
    zp_q, za_q = _hc1_z_for_basis(d_q)
    return float(max(zp_lin, zp_q)), float(max(za_lin, za_q))


def fit_fold_local_oal_propensity_blend(
    *,
    X_tr: np.ndarray,
    X_va: np.ndarray,
    a_tr_int: np.ndarray,
    y_tr: np.ndarray,
    e_in: np.ndarray,
    e_va: np.ndarray,
    alpha0_in: np.ndarray | None,
    alpha1_in: np.ndarray | None,
    alpha0_va: np.ndarray | None,
    alpha1_va: np.ndarray | None,
    mu0_in: np.ndarray,
    mu1_in: np.ndarray,
    in_folds: np.ndarray,
    eta_clip: float,
    eta_clip_by_fold: Mapping[int, float] | None = None,
    Z_extra_tr: np.ndarray | None = None,
    Z_extra_va: np.ndarray | None = None,
    use_r11_ate_breadth_guard: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Strictly D_{-k}-local Shortreed-Ertefaie outcome-adaptive L2 propensity & Riesz blend (R10 B1+).

    Prevents pure high-dimensional instruments from inflating deployed TMLE/AIPW ATE
    variance while leaving (X,A)-only propensity, Gate I4 positivity, stratified bounds,
    and true-confounder / nonlinear-confounder draws untouched.

    Invariances (exact):
      - Strictly D_{-k}-local: ZERO contact with validation (Y_va, A_va) or query rows.
      - Exact treatment-swap (A <-> 1-A) symmetry via arm-symmetrized outcome weights,
        swap-symmetrized L2 logistic regression, swap-invariant Hausman bias-shift +
        dropped-logit residual-confounding guard, and swap-invariant objective J(tau).
      - Exact affine-Y (c > 0 and c < 0) invariance via inner-train unit-SD Y standardization
        and scale-normalized AIPW variance + debiased Hausman shift + prognostic SMD penalties.
      - Exact column-permutation invariance via sign-canonicalized column sorting.
    """
    e_va_arr = np.asarray(e_va, dtype=np.float64)
    a0_va_out = None if alpha0_va is None else np.asarray(alpha0_va, dtype=np.float64)
    a1_va_out = None if alpha1_va is None else np.asarray(alpha1_va, dtype=np.float64)
    diag: dict[str, Any] = {"active": False, "tau": 0.0, "lam": None}

    a_tr = np.asarray(a_tr_int, dtype=np.int64).reshape(-1)
    y_arr = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    f_in = np.asarray(in_folds, dtype=np.int64).reshape(-1)
    n_tr = int(a_tr.size)
    if (
        X_tr.ndim != 2
        or X_va.ndim != 2
        or X_tr.shape[0] != n_tr
        or X_tr.shape[1] < 4
        or X_tr.shape[1] != X_va.shape[1]
        or n_tr < 24
        or f_in.size != n_tr
    ):
        return e_va_arr, a0_va_out, a1_va_out, diag

    # Optional strictly (X,A)-only cross-modal / bilinear basis columns appended before canonical sort.
    X_tr_work = np.asarray(X_tr, dtype=np.float64)
    X_va_work = np.asarray(X_va, dtype=np.float64)
    if Z_extra_tr is not None and Z_extra_va is not None:
        ze_tr = np.asarray(Z_extra_tr, dtype=np.float64)
        ze_va = np.asarray(Z_extra_va, dtype=np.float64)
        if (
            ze_tr.ndim == 2
            and ze_va.ndim == 2
            and ze_tr.shape[0] == n_tr
            and ze_va.shape[0] == X_va_work.shape[0]
            and ze_tr.shape[1] == ze_va.shape[1]
            and ze_tr.shape[1] >= 1
        ):
            X_tr_work = np.hstack([X_tr_work, ze_tr])
            X_va_work = np.hstack([X_va_work, ze_va])

    m0_tr = a_tr == 0
    m1_tr = a_tr == 1
    n0_tr = int(np.sum(m0_tr))
    n1_tr = int(np.sum(m1_tr))
    uniq_in = np.unique(f_in)
    if min(n0_tr, n1_tr) < 8 or uniq_in.size < 2:
        return e_va_arr, a0_va_out, a1_va_out, diag

    eta_c = max(float(eta_clip), 1e-4)
    a_max = min(1.0 / eta_c, 50.0)
    # Apply fold-local clipping & weight caps consistently to BOTH reference and candidate
    # inner-OOF arrays (AUD10-M2-P1-05): outer eta_clip is used strictly for the full-tr -> va refit.
    eta_row = np.full(n_tr, eta_c, dtype=np.float64)
    if eta_clip_by_fold is not None:
        for m_f in uniq_in:
            mi_f = int(m_f)
            if mi_f in eta_clip_by_fold:
                eta_row[f_in == m_f] = max(float(eta_clip_by_fold[mi_f]), 1e-4)
    a_max_row = np.minimum(1.0 / eta_row, 50.0)
    e_in_c = np.clip(np.asarray(e_in, dtype=np.float64), eta_row, 1.0 - eta_row)
    al0_in_c = (
        np.clip(np.asarray(alpha0_in, dtype=np.float64), 1.0, a_max_row)
        if (alpha0_in is not None and np.all(np.isfinite(alpha0_in)))
        else np.clip(1.0 / (1.0 - e_in_c), 1.0, a_max_row)
    )
    al1_in_c = (
        np.clip(np.asarray(alpha1_in, dtype=np.float64), 1.0, a_max_row)
        if (alpha1_in is not None and np.all(np.isfinite(alpha1_in)))
        else np.clip(1.0 / e_in_c, 1.0, a_max_row)
    )

    # Short-circuit with exact 0.0 ULP no-op whenever existing weights already have healthy ESS.
    _, ess_r0_in, _ = _within_arm_ess_and_leverage(al0_in_c[m0_tr])
    _, ess_r1_in, _ = _within_arm_ess_and_leverage(al1_in_c[m1_tr])
    ess_short_thr = 0.45 if use_r11_ate_breadth_guard else 0.65
    ess_base_min = min(ess_r0_in, ess_r1_in)
    if ess_base_min >= ess_short_thr:
        return e_va_arr, a0_va_out, a1_va_out, diag

    sd_y_tr = float(np.std(y_arr - float(np.mean(y_arr)), ddof=0))
    if (not math.isfinite(sd_y_tr)) or sd_y_tr <= 1e-12:
        return e_va_arr, a0_va_out, a1_va_out, diag

    # 1. Strictly fit-split-only standardization + canonical column sorting (exact col_perm invariance
    #    AND exact 0.0 inner-fold feature cross-dependence: inner fold m fits stats ONLY on itr!).
    def _standardize_oal_pair(
        X_fit: np.ndarray, X_eval: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fit_cols: list[np.ndarray] = []
        eval_cols: list[np.ndarray] = []
        col_keys: list[bytes] = []
        orig_idx: list[int] = []
        for j in range(X_fit.shape[1]):
            c_fit = X_fit[:, j]
            fin_fit = np.isfinite(c_fit)
            if int(np.sum(fin_fit)) < 4:
                continue
            med_j = float(np.median(np.sort(c_fit[fin_fit])))
            x_fit_i = np.where(fin_fit, c_fit, med_j)
            max_a = float(np.max(np.abs(x_fit_i)))
            if (not math.isfinite(max_a)) or max_a <= 0.0:
                continue
            x_fit_s = x_fit_i / max_a
            mu_s = float(np.mean(x_fit_s))
            xc_s = x_fit_s - mu_s
            sd_s = math.sqrt(float(np.mean(xc_s * xc_s)))
            if (not math.isfinite(sd_s)) or sd_s <= 1e-12:
                continue
            z_fit_j = np.clip(xc_s / sd_s, -8.0, 8.0)
            c_ev = X_eval[:, j]
            x_ev_i = np.where(np.isfinite(c_ev), c_ev, med_j)
            z_ev_j = np.clip(((x_ev_i / max_a) - mu_s) / sd_s, -8.0, 8.0)
            fit_cols.append(z_fit_j)
            eval_cols.append(z_ev_j)
            b_pos = np.round(z_fit_j, 9).tobytes()
            b_neg = np.round(-z_fit_j, 9).tobytes()
            col_keys.append(b_pos if b_pos <= b_neg else b_neg)
            orig_idx.append(j)
        if not fit_cols:
            return (
                np.zeros((X_fit.shape[0], 0), dtype=np.float64),
                np.zeros((X_eval.shape[0], 0), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        ord_c = sorted(range(len(fit_cols)), key=lambda idx: col_keys[idx])
        return (
            np.column_stack([fit_cols[idx] for idx in ord_c]),
            np.column_stack([eval_cols[idx] for idx in ord_c]),
            np.asarray([orig_idx[idx] for idx in ord_c], dtype=np.int64),
        )

    Z_tr, Z_va, orig_full = _standardize_oal_pair(X_tr_work, X_va_work)
    p_dim = int(Z_tr.shape[1])
    if p_dim < 4:
        return e_va_arr, a0_va_out, a1_va_out, diag
    full_pos_map = {int(orig_full[k]): k for k in range(p_dim)}

    # 2. Inner-OOF Shortreed-Ertefaie outcome-adaptive L2 logistic propensity across penalty grid.
    #    Initialize strictly with NaN (never full-tr mean(a_tr)) so skipped sparse folds cannot
    #    leak held-out inner-validation treatment labels a_tr[iva] back into fold m_f!
    lam_grid = (1.0, 8.0, 64.0, 250.0)
    e_oal_in_by_lam: dict[float, np.ndarray] = {
        lam: np.full(n_tr, np.nan, dtype=np.float64)
        for lam in lam_grid
    }
    omega_folds: list[np.ndarray] = []
    r2_lin_folds: list[float] = []
    eps_oal = 1e-3
    max_oal_cols = 48

    def _oal_scaled_subset(omega_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d_v = int(omega_v.size)
        w_max_v = float(np.max(omega_v)) if d_v > 0 else 0.0
        if w_max_v <= 1e-12:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        w_norm_v = omega_v / w_max_v
        if d_v > max_oal_cols:
            # Columns with tiny omega_v have s_j ~ 1e-3 (1e6x penalty); keep top-48 canonically.
            # Columns are already in canonical col_keys order, so stable descending sort is exact col_perm invariant!
            top_idx = sorted(range(d_v), key=lambda j: (-round(float(w_norm_v[j]), 10), j))[:max_oal_cols]
            top_idx.sort()
            sel_v = np.asarray(top_idx, dtype=np.int64)
        else:
            sel_v = np.arange(d_v, dtype=np.int64)
        s_v = np.sqrt((w_norm_v[sel_v] ** 4) + eps_oal * eps_oal)
        return sel_v, s_v

    for m_f in uniq_in:
        itr = np.flatnonzero(f_in != m_f)
        iva = np.flatnonzero(f_in == m_f)
        if iva.size == 0:
            continue
        if itr.size == 0:
            return e_va_arr, a0_va_out, a1_va_out, diag
        eta_m = (
            max(float(eta_clip_by_fold[int(m_f)]), 1e-4)
            if (eta_clip_by_fold is not None and int(m_f) in eta_clip_by_fold)
            else eta_c
        )
        if itr.size < 8 or int(np.sum(a_tr[itr] == 0)) < 3 or int(np.sum(a_tr[itr] == 1)) < 3:
            p_bar_m = float(np.clip(np.mean(a_tr[itr]), eta_m, 1.0 - eta_m))
            for lam in lam_grid:
                e_oal_in_by_lam[lam][iva] = p_bar_m
            continue
        Z_itr_m, Z_iva_m, orig_m = _standardize_oal_pair(X_tr_work[itr], X_tr_work[iva])
        if Z_itr_m.shape[1] == 0:
            p_bar_m = float(np.clip(np.mean(a_tr[itr]), eta_m, 1.0 - eta_m))
            for lam in lam_grid:
                e_oal_in_by_lam[lam][iva] = p_bar_m
            continue
        omega_m, r2_m = _fit_arm_sym_oal_weights(Z_itr_m, a_tr[itr], y_arr[itr])
        om_mapped = np.zeros(p_dim, dtype=np.float64)
        for loc_k, oj in enumerate(orig_m):
            pk = full_pos_map.get(int(oj))
            if pk is not None:
                om_mapped[pk] = float(omega_m[loc_k])
        omega_folds.append(om_mapped)
        r2_lin_folds.append(r2_m)
        sel_m, s_m = _oal_scaled_subset(omega_m)
        if sel_m.size == 0:
            p_bar_m = float(np.clip(np.mean(a_tr[itr]), eta_m, 1.0 - eta_m))
            for lam in lam_grid:
                e_oal_in_by_lam[lam][iva] = p_bar_m
            continue
        Zs_itr = Z_itr_m[:, sel_m] * s_m[None, :]
        Zs_iva = Z_iva_m[:, sel_m] * s_m[None, :]
        for lam in lam_grid:
            p_iva = _fit_swap_sym_l2_logistic_diag(Zs_itr, a_tr[itr], Zs_iva, lam=lam)
            e_oal_in_by_lam[lam][iva] = np.clip(p_iva, eta_m, 1.0 - eta_m)

    if not omega_folds or any(not np.all(np.isfinite(e_oal_in_by_lam[lam])) for lam in lam_grid):
        return e_va_arr, a0_va_out, a1_va_out, diag

    omega_bar = np.mean(np.vstack(omega_folds), axis=0)
    w_bar_max = float(np.max(omega_bar)) if omega_bar.size > 0 else 0.0
    w_bar_sq = ((omega_bar / w_bar_max) ** 2) if w_bar_max > 1e-12 else np.zeros(p_dim, dtype=np.float64)
    w_bar_sq_sum = float(np.sum(w_bar_sq))
    r2_lin_bar = max(0.0, min(1.0, float(np.mean(r2_lin_folds))))

    # Prognostic R^2 proxy for mu0_in / mu1_in (scale & swap invariant)
    a_f = a_tr.astype(np.float64)
    mu0_arr = np.asarray(mu0_in, dtype=np.float64).reshape(-1)
    mu1_arr = np.asarray(mu1_in, dtype=np.float64).reshape(-1)
    r0_s = (y_arr - mu0_arr) / sd_y_tr
    r1_s = (y_arr - mu1_arr) / sd_y_tr
    r2_mu_arms: list[float] = []
    for arm_v, mu_a in ((0, mu0_arr), (1, mu1_arr)):
        ma = a_tr == arm_v
        va_y = float(np.var(y_arr[ma]))
        if va_y > 1e-12:
            mse_a = float(np.mean((y_arr[ma] - mu_a[ma]) ** 2))
            r2_mu_arms.append(max(0.0, min(1.0, 1.0 - mse_a / va_y)))
    r2_mu_bar = max(0.05, float(np.mean(r2_mu_arms)) if r2_mu_arms else 0.05)

    def _shift_bias_and_z(vec: np.ndarray) -> tuple[float, float]:
        m_v = float(np.mean(vec))
        v_v = float(np.var(vec, ddof=1)) / float(max(n_tr, 2))
        # Unbiased excess squared-shift penalty so moderate confounding shifts do not slip through.
        b2_v = max(0.0, m_v * m_v - 1.0 * v_v)
        if v_v <= 1e-18:
            z_v = 0.0 if abs(m_v) <= 1e-12 else 1e6
        else:
            z_v = abs(m_v) / math.sqrt(v_v)
        return float(b2_v), float(z_v)

    def _eval_j(al0_cand: np.ndarray, al1_cand: np.ndarray) -> tuple[float, float, float, float, float]:
        phi = (
            (mu1_arr - mu0_arr) / sd_y_tr
            + a_f * al1_cand * r1_s
            - (1.0 - a_f) * al0_cand * r0_s
        )
        var_aipw = float(np.var(phi, ddof=1)) / float(max(n_tr, 2))
        # Exact nonparametric Hausman weight-shift bias-squared identity (zero under ANY pure IV;
        # strictly positive under ANY residual nonlinear/orthogonal confounding captured by e_in!)
        d1 = a_f * (al1_cand - al1_in_c) * r1_s
        d0 = (1.0 - a_f) * (al0_cand - al0_in_c) * r0_s
        delta = d1 - d0
        b2_ate, z_ate = _shift_bias_and_z(delta)
        b2_0, z_0 = _shift_bias_and_z(d0)
        b2_1, z_1 = _shift_bias_and_z(d1)
        z_arm_max = max(z_0, z_1)
        # Prognostic score imbalance (catches nonlinear & orthogonal confounding captured by mu!)
        bal_mu = 0.5 * (
            _weighted_smd_sq_1d(mu0_arr, a_tr, al0_cand, al1_cand)
            + _weighted_smd_sq_1d(mu1_arr, a_tr, al0_cand, al1_cand)
        )
        # Outcome-weighted linear covariate imbalance (vectorized)
        bal_x = 0.0
        if w_bar_sq_sum > 1e-12 and r2_lin_bar > 1e-4:
            w0_n = al0_cand[m0_tr] / max(float(np.sum(al0_cand[m0_tr])), 1e-12)
            w1_n = al1_cand[m1_tr] / max(float(np.sum(al1_cand[m1_tr])), 1e-12)
            diff_z = (w1_n @ Z_tr[m1_tr]) - (w0_n @ Z_tr[m0_tr])
            bal_x = float(np.dot(w_bar_sq, diff_z * diff_z)) / w_bar_sq_sum
        # Dimensionless MSE = Var(ATE)/Var(Y) + debiased Hausman shift Bias^2 + prognostic/covariate SMD^2
        j_val = (
            var_aipw
            + 2.0 * b2_ate
            + (b2_0 + b2_1)
            + 2.0 * (r2_mu_bar * bal_mu + r2_lin_bar * bal_x)
        )
        return float(j_val), float(var_aipw), float(z_ate), float(z_arm_max), float(b2_ate)

    j_base, var_base, _, _, _ = _eval_j(al0_in_c, al1_in_c)
    best_lam: float | None = None
    best_tau = 0.0
    best_j = j_base
    best_var = var_base
    best_z_ate = 0.0
    best_z_arm_max = 0.0
    best_b2_ate = 0.0
    max_z_drop_pool = 0.0
    max_z_drop_arm = 0.0
    tau_grid = (0.25, 0.50, 0.75, 1.0)
    z_dp_thr = 1.50 if use_r11_ate_breadth_guard else 1.80
    z_da_thr = 1.75 if use_r11_ate_breadth_guard else 2.00
    z_ate_thr = 1.00 if use_r11_ate_breadth_guard else 1.50
    z_arm_thr = 1.35 if use_r11_ate_breadth_guard else 1.80
    for lam in lam_grid:
        e_o_in = e_oal_in_by_lam[lam]
        # Belt-and-suspenders arm-symmetric HC1 dropped-logit residual-confounding guard:
        # vetoes lam if dropped propensity logit retains residual confounding with Y - mu_A.
        z_dp, z_da = _dropped_propensity_resid_coupling_z(
            e_in_c, e_o_in, a_tr, r0_s, r1_s, include_quadratic=use_r11_ate_breadth_guard
        )
        max_z_drop_pool = max(max_z_drop_pool, z_dp)
        max_z_drop_arm = max(max_z_drop_arm, z_da)
        if z_dp > z_dp_thr or z_da > z_da_thr:
            continue
        al0_o = np.clip(1.0 / (1.0 - e_o_in), 1.0, a_max_row)
        al1_o = np.clip(1.0 / e_o_in, 1.0, a_max_row)
        for tau in tau_grid:
            al0_t = (1.0 - tau) * al0_in_c + tau * al0_o
            al1_t = (1.0 - tau) * al1_in_c + tau * al1_o
            if use_r11_ate_breadth_guard:
                _, er0_t, _ = _within_arm_ess_and_leverage(al0_t[m0_tr])
                _, er1_t, _ = _within_arm_ess_and_leverage(al1_t[m1_tr])
                if min(er0_t, er1_t) < 1.15 * ess_base_min:
                    continue
            j_t, v_t, z_ate_t, z_arm_t, b2_ate_t = _eval_j(al0_t, al1_t)
            # Nonparametric Hausman bias-shift guard: reject any candidate inducing significant shift
            if z_ate_t > z_ate_thr or z_arm_t > z_arm_thr:
                continue
            if j_t < best_j - 1e-12:
                best_j = j_t
                best_var = v_t
                best_tau = float(tau)
                best_lam = float(lam)
                best_z_ate = float(z_ate_t)
                best_z_arm_max = float(z_arm_t)
                best_b2_ate = float(b2_ate_t)

    # Require substantial IV variance AND MSE reduction before blending away from full (X,A) weights
    if best_lam is None or best_tau <= 0.0 or best_j >= 0.80 * j_base or best_var >= 0.70 * var_base:
        diag.update(
            {
                "j_base": j_base,
                "j_best": best_j,
                "var_base": var_base,
                "var_best": best_var,
                "z_drop_pool_max": float(max_z_drop_pool),
                "z_drop_arm_max": float(max_z_drop_arm),
            }
        )
        return e_va_arr, a0_va_out, a1_va_out, diag

    # 3. Refit winning Shortreed-Ertefaie OAL logistic model ONCE on all of D_{-k} -> predict Z_va
    omega_full, _ = _fit_arm_sym_oal_weights(Z_tr, a_tr, y_arr)
    sel_f, s_full = _oal_scaled_subset(omega_full)
    if sel_f.size == 0:
        e_oal_va = np.full(Z_va.shape[0], float(np.clip(np.mean(a_tr), eta_c, 1.0 - eta_c)), dtype=np.float64)
    else:
        e_oal_va = np.clip(
            _fit_swap_sym_l2_logistic_diag(
                Z_tr[:, sel_f] * s_full[None, :], a_tr, Z_va[:, sel_f] * s_full[None, :], lam=best_lam
            ),
            eta_c,
            1.0 - eta_c,
        )

    e_va_blend = np.clip((1.0 - best_tau) * e_va_arr + best_tau * e_oal_va, eta_c, 1.0 - eta_c)
    al0_oal_va = np.clip(1.0 / (1.0 - e_oal_va), 1.0, a_max)
    al1_oal_va = np.clip(1.0 / e_oal_va, 1.0, a_max)
    a0_blend = (
        np.clip((1.0 - best_tau) * np.clip(a0_va_out, 1.0, a_max) + best_tau * al0_oal_va, 1.0, a_max)
        if a0_va_out is not None
        else None
    )
    a1_blend = (
        np.clip((1.0 - best_tau) * np.clip(a1_va_out, 1.0, a_max) + best_tau * al1_oal_va, 1.0, a_max)
        if a1_va_out is not None
        else None
    )
    diag.update(
        {
            "active": True,
            "tau": float(best_tau),
            "lam": float(best_lam),
            "j_base": float(j_base),
            "j_best": float(best_j),
            "var_base": float(var_base),
            "var_best": float(best_var),
            "ess_r_in_min": float(min(ess_r0_in, ess_r1_in)),
            "z_ate_shift": float(best_z_ate),
            "z_arm_shift_max": float(best_z_arm_max),
            "b2_ate_shift": float(best_b2_ate),
            "z_drop_pool_max": float(max_z_drop_pool),
            "z_drop_arm_max": float(max_z_drop_arm),
        }
    )
    return e_va_blend, a0_blend, a1_blend, diag


def _propensity_outcome_coupling_z(
    e_oof_raw: np.ndarray,
    a_int: np.ndarray,
    y_raw: np.ndarray | None,
    *,
    outcome_type: str = "continuous",
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> float:
    """HC1 sandwich coupling z-statistic between OOF propensity logit and outcome surrogate (T2a).

    Strictly treatment-swap invariant (A <-> 1-A), affine-Y invariant (c > 0 & c < 0),
    and RMST horizon-scale invariant.
    """
    v_y = _arm_centered_outcome_vector(
        a_int, y_raw, outcome_type=outcome_type, t_norm_ctx=t_norm_ctx, ev_ctx=ev_ctx
    )
    if v_y is None:
        return 0.0
    er = np.clip(np.asarray(e_oof_raw, dtype=np.float64).reshape(-1), 1e-4, 1.0 - 1e-4)
    if er.size != v_y.size:
        return 0.0
    eta = np.log(er / (1.0 - er))
    z_vals: list[float] = []
    eta_arm_c = np.zeros_like(eta)
    for arm_v in (0, 1):
        ma = a_int == arm_v
        na = int(np.sum(ma))
        if na < 6:
            continue
        et_a = eta[ma] - float(np.mean(eta[ma]))
        eta_arm_c[ma] = et_a
        y_a = v_y[ma]
        u_a = et_a * y_a
        u_bar = float(np.mean(u_a))
        var_u = float(np.sum((u_a - u_bar) ** 2)) / float(na * (na - 1))
        if var_u > 1e-24:
            z_vals.append(abs(u_bar) / math.sqrt(var_u))
    # Also compute pooled within-arm covariance z-stat (exact swap-symmetric)
    n_tot = int(eta.size)
    if n_tot >= 12:
        u_p = eta_arm_c * v_y
        u_p_bar = float(np.mean(u_p))
        var_p = float(np.sum((u_p - u_p_bar) ** 2)) / float(n_tot * (n_tot - 1))
        if var_p > 1e-24:
            z_vals.append(abs(u_p_bar) / math.sqrt(var_p))
    return float(max(z_vals)) if z_vals else 0.0


@dataclass(frozen=True)
class PostfitATEFeasibilityResult:
    ate_abstained: bool
    ate_abstention_reasons: tuple[str, ...]
    ate_warnings: tuple[str, ...]
    metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_postfit_ate_feasibility(
    *,
    a_int: np.ndarray,
    outcome_type: str,
    e_oof: np.ndarray,
    e_oof_raw: np.ndarray | None,
    alpha0_oof: np.ndarray | None,
    alpha1_oof: np.ndarray | None,
    eta_clip: float,
    shape_diag: Mapping[str, Any],
    wide_screen_reduced: bool,
    prop_auroc: float,
    clip_rate: float,
    max_smd: float,
    rbf_mmd2_z: float,
    outcome_oof_skill: float = 0.0,
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
    g_at_t_oof: np.ndarray | None = None,
    X_bal_ctx: np.ndarray | None = None,
    solver_failed: bool = False,
    e_conf_oof: np.ndarray | None = None,
    y_raw: np.ndarray | None = None,
    use_r10_iv_gate_i3: bool = False,
) -> PostfitATEFeasibilityResult:
    """Evaluate Gates I2 (hostile data shape) and I3 (collapsed Kish ESS, M1e P1-D02/P1-D05)."""
    n = int(len(a_int))
    m0 = a_int == 0
    m1 = a_int == 1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    n_min = min(n0, n1)

    e_c = np.clip(np.asarray(e_oof, dtype=np.float64), max(eta_clip, 1e-4), 1.0 - max(eta_clip, 1e-4))
    a_max_r = min(1.0 / max(eta_clip, 1e-4), 50.0)
    w_ipw0 = 1.0 / np.clip(1.0 - e_c, 1e-4, 1.0)
    w_ipw1 = 1.0 / np.clip(e_c, 1e-4, 1.0)
    if (
        alpha0_oof is not None
        and alpha1_oof is not None
        and np.all(np.isfinite(alpha0_oof))
        and np.all(np.isfinite(alpha1_oof))
    ):
        al0 = np.clip(np.asarray(alpha0_oof, dtype=np.float64), 1.0, a_max_r)
        al1 = np.clip(np.asarray(alpha1_oof, dtype=np.float64), 1.0, a_max_r)
    else:
        al0 = w_ipw0
        al1 = w_ipw1

    ess0, ess_r0, lmax0 = _within_arm_ess_and_leverage(al0[m0])
    ess1, ess_r1, lmax1 = _within_arm_ess_and_leverage(al1[m1])
    ess_ipw0, ess_ipw_r0, lmax_ipw0 = _within_arm_ess_and_leverage(w_ipw0[m0])
    ess_ipw1, ess_ipw_r1, lmax_ipw1 = _within_arm_ess_and_leverage(w_ipw1[m1])

    if e_oof_raw is not None and np.all(np.isfinite(e_oof_raw)):
        er = np.clip(np.asarray(e_oof_raw, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    else:
        er = e_c
    w_raw0 = 1.0 / np.maximum(1.0 - er[m0], 1e-4)
    w_raw1 = 1.0 / np.maximum(er[m1], 1e-4)
    ess_raw0, _, _ = _within_arm_ess_and_leverage(w_raw0)
    ess_raw1, _, _ = _within_arm_ess_and_leverage(w_raw1)
    ess_raw_loo0, ess_raw_loo_r0 = _leave_top1_out_ess(w_raw0)
    ess_raw_loo1, ess_raw_loo_r1 = _leave_top1_out_ess(w_raw1)

    ess_rmst0: float | None = None
    ess_rmst1: float | None = None
    ess_rmst_ipw0: float | None = None
    ess_rmst_ipw1: float | None = None
    smd_active_mask: np.ndarray | None = None
    al0_smd = al0
    al1_smd = al1
    if (
        outcome_type == "rmst"
        and t_norm_ctx is not None
        and ev_ctx is not None
        and g_at_t_oof is not None
        and np.all(np.isfinite(g_at_t_oof))
    ):
        t_c = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
        ev = np.asarray(ev_ctx, dtype=np.int8)
        resolved = (ev == 1) | (t_c >= 1.0 - 1e-12)
        g_safe = np.maximum(np.asarray(g_at_t_oof, dtype=np.float64), 0.05)
        res0 = m0 & resolved
        res1 = m1 & resolved
        ess_rmst0 = _within_arm_ess_and_leverage(al0[res0] / g_safe[res0])[0] if np.any(res0) else 0.0
        ess_rmst1 = _within_arm_ess_and_leverage(al1[res1] / g_safe[res1])[0] if np.any(res1) else 0.0
        ess_rmst_ipw0 = (
            _within_arm_ess_and_leverage(w_ipw0[res0] / g_safe[res0])[0] if np.any(res0) else 0.0
        )
        ess_rmst_ipw1 = (
            _within_arm_ess_and_leverage(w_ipw1[res1] / g_safe[res1])[0] if np.any(res1) else 0.0
        )
        smd_active_mask = resolved
        al0_smd = al0 / g_safe
        al1_smd = al1 / g_safe

    # Propensity log-loss vs null marginal prevalence (strictly swap-symmetric)
    a_f = a_int.astype(np.float64)
    p_bar = float(np.clip(np.mean(a_f), 1e-6, 1.0 - 1e-6))
    ll_null = -float(np.mean(a_f * math.log(p_bar) + (1.0 - a_f) * math.log1p(-p_bar)))
    ll_oof = -float(np.mean(a_f * np.log(e_c) + (1.0 - a_f) * np.log1p(-e_c)))
    prop_ll_worse = bool(ll_oof > ll_null + 1e-3)

    d_eff = int(shape_diag.get("d_manual_varying", 0))
    r_eff = float(shape_diag.get("effective_rank", 0.0))
    p_eff_over_n_min = float(r_eff) / float(max(n_min, 1))
    kappa = float(shape_diag.get("condition_number", 1.0))
    p_treat = shape_diag.get("global_treat_p")
    p_shared = shape_diag.get("global_shared_conf_p")
    p_treat_f = float(p_treat) if p_treat is not None and math.isfinite(float(p_treat)) else 1.0
    p_shared_f = float(p_shared) if p_shared is not None and math.isfinite(float(p_shared)) else 1.0

    # Coordinate-wise Hajek sandwich + Kish SMD corroboration heuristic (M1f P1-D05)
    abs_smd_vec, se_smd_vec, d_bal_sand = compute_weighted_smd_sandwich_stats(
        X_bal_ctx, a_int, al0_smd, al1_smd, ess0, ess1, active_mask=smd_active_mask
    )
    d_bal = max(1, d_bal_sand if d_bal_sand > 0 else d_eff)
    z_bonf_smd = float(sp_stats.norm.ppf(1.0 - 0.005 / float(d_bal)))

    def _weighted_smd_exceeds(tau0: float) -> bool:
        if X_bal_ctx is not None:
            if d_bal_sand == 0:
                return False
            thrs = np.maximum(float(tau0), z_bonf_smd * se_smd_vec)
            return bool(np.any(abs_smd_vec > thrs))
        return bool(max_smd > _calibrated_smd_threshold(ess0, ess1, d_bal, tau0))

    reasons: list[str] = []
    warnings_ate: list[str] = []

    # Gate I2 (M1f P1-D02 + Iter-2): Unscreened dense high-dim confounding requires
    # global treatment association (p_treat < 0.01) AND hollow-kernel dual-permutation
    # shared-subspace alignment (p_shared < 0.025, retaining both marginal IV and
    # prognostic associations!) AND finite-sample inability to adjust.
    high_dim_unscreened = bool(
        (not wide_screen_reduced) and (d_eff >= 0.9 * float(n) or p_eff_over_n_min >= 0.70)
    )
    treat_assoc = bool(p_treat_f < 0.01)
    shared_assoc = bool(p_shared_f < 0.025)
    inability_to_adjust = bool(
        (n < 80 and p_eff_over_n_min >= 0.80)
        or _weighted_smd_exceeds(0.35)
        or rbf_mmd2_z > 4.0
        or min(ess_r0, ess_r1) < 0.25
        or prop_ll_worse
    )
    cond_dense_conf = bool(high_dim_unscreened and treat_assoc and shared_assoc and inability_to_adjust)
    cond_collinear = bool(
        d_eff >= 20
        and r_eff < 0.05 * float(d_eff)
        and kappa > 1e8
        and (_weighted_smd_exceeds(0.50) or solver_failed)
    )
    if cond_dense_conf or cond_collinear:
        reasons.append("hostile_data_shape_infeasible")
    elif (not wide_screen_reduced) and d_eff >= 0.9 * float(n):
        warnings_ate.append("high_dim_unscreened_warning")

    # Gate I3 (M1f P1-D05 + Iter-2 overlap-IPW separation):
    # Evaluate operational overlap collapse on base propensity IPW weights (and RMST
    # IPW/IPCW weights) + pre-clipping LOO-1 raw IPW weights so overfit high-dim direct
    # Riesz weights under healthy propensity overlap do not falsely abstain ATE (they
    # still emit `low_ess_warning` below).
    ess_collapsed = False
    tail_corroborated = bool(clip_rate >= 0.05 or _weighted_smd_exceeds(0.25) or rbf_mmd2_z > 3.0)
    severe_corroborated = bool(clip_rate >= 0.05 or _weighted_smd_exceeds(0.35) or rbf_mmd2_z > 4.0)
    for ess_a, ess_r_a, ess_rl_a, ess_rl_r_a, ess_rmst_a, n_arm_a in (
        (ess_ipw0, ess_ipw_r0, ess_raw_loo0, ess_raw_loo_r0, ess_rmst_ipw0, n0),
        (ess_ipw1, ess_ipw_r1, ess_raw_loo1, ess_raw_loo_r1, ess_rmst_ipw1, n1),
    ):
        if (
            ess_a < 6.0
            or (ess_a < 10.0 and ess_r_a < 0.20)
            or (ess_a < 10.0 and ess_r_a < 0.35 and severe_corroborated)
        ):
            ess_collapsed = True
        elif ess_rmst_a is not None and (
            ess_rmst_a < 5.0
            or (ess_rmst_a < 8.0 and (ess_rmst_a / float(max(n_arm_a, 1))) < 0.25)
            or (ess_rmst_a < 8.0 and (ess_rmst_a / float(max(n_arm_a, 1))) < 0.45 and severe_corroborated)
        ):
            ess_collapsed = True
        elif ess_r_a < 0.12 and ess_a < 30.0 and (clip_rate >= 0.10 or _weighted_smd_exceeds(0.30)):
            ess_collapsed = True
        elif (
            ((ess_rl_a < 12.0 and ess_rl_r_a < 0.12) or (ess_rl_r_a < 0.05 and ess_rl_a < 30.0))
            and tail_corroborated
        ):
            ess_collapsed = True
        elif ess_r_a < 0.18 and _weighted_smd_exceeds(0.50) and rbf_mmd2_z > 5.0:
            ess_collapsed = True
    if ess_collapsed:
        # Round 10 T2a: Diagnostic-only confounder-screened pure-IV exemption inside Gate I3 ONLY.
        # Pure instruments (X_I _|_ Y(a) | X_C, X_P) collapse unscreened IPW ESS without breaking
        # identification; require confounding corroboration before abstaining on Gate I3.
        ess_conf_0: float | None = None
        ess_conf_1: float | None = None
        z_prop_y_val: float | None = None
        pure_iv_exempted = False
        if use_r10_iv_gate_i3 and e_conf_oof is not None and np.all(np.isfinite(e_conf_oof)):
            ec_raw = np.clip(np.asarray(e_conf_oof, dtype=np.float64).reshape(-1), 1e-4, 1.0 - 1e-4)
            ec_c = np.clip(ec_raw, max(eta_clip, 1e-4), 1.0 - max(eta_clip, 1e-4))
            wc0 = 1.0 / np.clip(1.0 - ec_c, 1e-4, 1.0)
            wc1 = 1.0 / np.clip(ec_c, 1e-4, 1.0)
            ess_c0, ess_c_r0, _ = _within_arm_ess_and_leverage(wc0[m0])
            ess_c1, ess_c_r1, _ = _within_arm_ess_and_leverage(wc1[m1])
            ess_c_loo0, ess_c_loo_r0 = _leave_top1_out_ess(1.0 / np.maximum(1.0 - ec_raw[m0], 1e-4))
            ess_c_loo1, ess_c_loo_r1 = _leave_top1_out_ess(1.0 / np.maximum(ec_raw[m1], 1e-4))
            ess_c_rmst0: float | None = None
            ess_c_rmst1: float | None = None
            if (
                outcome_type == "rmst"
                and t_norm_ctx is not None
                and ev_ctx is not None
                and g_at_t_oof is not None
                and np.all(np.isfinite(g_at_t_oof))
            ):
                t_c_r = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
                ev_r = np.asarray(ev_ctx, dtype=np.int8)
                res_r = (ev_r == 1) | (t_c_r >= 1.0 - 1e-12)
                gs_r = np.maximum(np.asarray(g_at_t_oof, dtype=np.float64), 0.05)
                ess_c_rmst0 = (
                    _within_arm_ess_and_leverage(wc0[m0 & res_r] / gs_r[m0 & res_r])[0]
                    if np.any(m0 & res_r)
                    else 0.0
                )
                ess_c_rmst1 = (
                    _within_arm_ess_and_leverage(wc1[m1 & res_r] / gs_r[m1 & res_r])[0]
                    if np.any(m1 & res_r)
                    else 0.0
                )
            clip_rate_conf = float(np.mean((ec_raw < eta_clip) | (ec_raw > 1.0 - eta_clip)))
            ess_conf_collapsed = False
            for ec_a, ec_r_a, ec_rl_a, ec_rl_r_a, ec_rm_a, na_c in (
                (ess_c0, ess_c_r0, ess_c_loo0, ess_c_loo_r0, ess_c_rmst0, n0),
                (ess_c1, ess_c_r1, ess_c_loo1, ess_c_loo_r1, ess_c_rmst1, n1),
            ):
                if (
                    ec_a < 6.0
                    or (ec_a < 10.0 and ec_r_a < 0.20)
                    or (ec_a < 10.0 and ec_r_a < 0.35 and clip_rate_conf >= 0.05)
                ):
                    ess_conf_collapsed = True
                elif ec_rm_a is not None and (
                    ec_rm_a < 5.0
                    or (ec_rm_a < 8.0 and (ec_rm_a / float(max(na_c, 1))) < 0.25)
                    or (ec_rm_a < 8.0 and (ec_rm_a / float(max(na_c, 1))) < 0.45 and clip_rate_conf >= 0.05)
                ):
                    ess_conf_collapsed = True
                elif ec_r_a < 0.12 and ec_a < 30.0 and clip_rate_conf >= 0.10:
                    ess_conf_collapsed = True
                elif (
                    ((ec_rl_a < 12.0 and ec_rl_r_a < 0.12) or (ec_rl_r_a < 0.05 and ec_rl_a < 30.0))
                    and clip_rate_conf >= 0.05
                ):
                    ess_conf_collapsed = True

            z_prop_y_val = _propensity_outcome_coupling_z(
                er, a_int, y_raw, outcome_type=outcome_type, t_norm_ctx=t_norm_ctx, ev_ctx=ev_ctx
            )
            ess_conf_0 = ess_c0
            ess_conf_1 = ess_c1
            catastrophic_floor = bool(min(ess_raw_loo0, ess_raw_loo1) < 3.0 and clip_rate >= 0.40)
            conf_corroborated = bool(
                ess_conf_collapsed
                or (z_prop_y_val >= 2.807)
                or (p_shared_f < 0.05 and min(ess_c0, ess_c1) < 20.0)
                or catastrophic_floor
            )
            if conf_corroborated:
                reasons.append("collapsed_ess_infeasible")
            else:
                pure_iv_exempted = True
                warnings_ate.append("pure_iv_ess_warning")
        else:
            reasons.append("collapsed_ess_infeasible")
    else:
        ess_conf_0 = None
        ess_conf_1 = None
        z_prop_y_val = None
        pure_iv_exempted = False
        min_ess_any = min(ess0, ess1, ess_ipw0, ess_ipw1)
        min_ess_r_any = min(ess_r0, ess_r1, ess_ipw_r0, ess_ipw_r1)
        low_ess = bool(
            (min_ess_any < 30.0 and min_ess_r_any < 0.50)
            or min_ess_r_any < 0.20
            or max(lmax0, lmax1) > 0.15
            or (
                ess_rmst0 is not None
                and ess_rmst1 is not None
                and min(ess_rmst0, ess_rmst1) < 20.0
                and min(
                    ess_rmst0 / float(max(n0, 1)),
                    ess_rmst1 / float(max(n1, 1)),
                )
                < 0.50
            )
        )
        if low_ess:
            warnings_ate.append("low_ess_warning")

    metrics: dict[str, Any] = {
        "n_ctx": n,
        "n0": n0,
        "n1": n1,
        "d_manual_varying": d_eff,
        "effective_rank": _finite_or_none(r_eff),
        "p_eff_over_n_min": _finite_or_none(p_eff_over_n_min),
        "wide_screen_reduced": bool(wide_screen_reduced),
        "global_treat_p": _finite_or_none(p_treat),
        "global_shared_conf_p": _finite_or_none(p_shared),
        "ess_arm0": _finite_or_none(ess_ipw0),
        "ess_arm1": _finite_or_none(ess_ipw1),
        "ess_ratio_arm0": _finite_or_none(ess_ipw_r0),
        "ess_ratio_arm1": _finite_or_none(ess_ipw_r1),
        "ess_riesz_arm0": _finite_or_none(ess0),
        "ess_riesz_arm1": _finite_or_none(ess1),
        "ess_riesz_ratio_arm0": _finite_or_none(ess_r0),
        "ess_riesz_ratio_arm1": _finite_or_none(ess_r1),
        "ess_raw_arm0": _finite_or_none(ess_raw0),
        "ess_raw_arm1": _finite_or_none(ess_raw1),
        "ess_raw_loo1_arm0": _finite_or_none(ess_raw_loo0),
        "ess_raw_loo1_arm1": _finite_or_none(ess_raw_loo1),
        "ess_raw_loo1_ratio_arm0": _finite_or_none(ess_raw_loo_r0),
        "ess_raw_loo1_ratio_arm1": _finite_or_none(ess_raw_loo_r1),
        "ess_rmst_arm0": _finite_or_none(ess_rmst_ipw0),
        "ess_rmst_arm1": _finite_or_none(ess_rmst_ipw1),
        "max_weight_share_arm0": _finite_or_none(lmax_ipw0),
        "max_weight_share_arm1": _finite_or_none(lmax_ipw1),
        "ess_conf_arm0": _finite_or_none(ess_conf_0),
        "ess_conf_arm1": _finite_or_none(ess_conf_1),
        "z_prop_y": _finite_or_none(z_prop_y_val),
        "pure_iv_exempted": bool(pure_iv_exempted),
    }

    reasons_u = tuple(sorted(set(reasons)))
    warnings_u = tuple(sorted(set(warnings_ate)))
    return PostfitATEFeasibilityResult(
        ate_abstained=bool(reasons_u),
        ate_abstention_reasons=reasons_u,
        ate_warnings=warnings_u,
        metrics=metrics,
    )


@dataclass(frozen=True)
class CATEFeasibilityAndBLPResult:
    cate_feasible: bool
    cate_structural_reasons: tuple[str, ...]
    cate_warnings: tuple[str, ...]
    n_eff_cate_overlap: float
    cate_mdes_oracle_1dof_lb: float | None
    dr_blp_slope: float | None
    dr_blp_se: float | None
    rob_blp_slope: float | None
    rob_blp_se: float | None
    allow_alpha_above_one: bool


def evaluate_cate_feasibility_and_blp(
    *,
    a_int: np.ndarray,
    y_raw: np.ndarray,
    outcome_type: str,
    e_oof: np.ndarray,
    mu0_const_oof: np.ndarray,
    mu1_const_oof: np.ndarray,
    y_eval_oof: np.ndarray,
    delta_oof: np.ndarray,
    postfit_metrics: Mapping[str, Any],
    phi_dr_oof: np.ndarray | None = None,
    out_scale: float = 1.0,
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
) -> CATEFeasibilityAndBLPResult:
    """Structural CATE pre-gate + unweighted marginal-P_X DR-BLP (HC3) & Robinson BLP (P1-04)."""
    n = int(len(a_int))
    m0 = a_int == 0
    m1 = a_int == 1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    n_min = min(n0, n1)
    a_f = a_int.astype(np.float64)

    e_c = np.clip(np.asarray(e_oof, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    n_eff_cate = float(np.sum(e_c * (1.0 - e_c)))

    w_orth = a_f - e_c
    m_marg = (1.0 - e_c) * mu0_const_oof + e_c * mu1_const_oof
    tau0 = mu1_const_oof - mu0_const_oof
    r0 = y_eval_oof - m_marg - w_orth * tau0
    sigma_eps = math.sqrt(max(float(np.mean(r0 * r0)), 0.0))
    # Explicitly labeled idealized 1-DOF oracle-direction homoskedastic lower bound (P1-04)
    mdes = (2.80 * sigma_eps / math.sqrt(max(n_eff_cate, 1.0))) * float(out_scale)

    ess0 = float(postfit_metrics.get("ess_arm0") or 0.0)
    ess1 = float(postfit_metrics.get("ess_arm1") or 0.0)
    ess_rmst0 = postfit_metrics.get("ess_rmst_arm0")
    ess_rmst1 = postfit_metrics.get("ess_rmst_arm1")
    r_eff = float(postfit_metrics.get("effective_rank") or 0.0)
    wide_red = bool(postfit_metrics.get("wide_screen_reduced", False))

    struct_reasons: list[str] = []
    cate_warnings: list[str] = []

    if n < 60 or n_min < 25:
        struct_reasons.append("insufficient_sample_size_for_cate")
    if min(ess0, ess1) < 20.0 or n_eff_cate < 18.0:
        struct_reasons.append("low_ess_for_cate")

    if outcome_type == "binary":
        k0 = int(np.sum(y_raw[m0] > 0.5)) if n0 > 0 else 0
        k1 = int(np.sum(y_raw[m1] > 0.5)) if n1 > 0 else 0
        if min(k0, n0 - k0, k1, n1 - k1) < 8:
            struct_reasons.append("sparse_events_for_cate")
    elif outcome_type == "rmst" and t_norm_ctx is not None and ev_ctx is not None:
        t_c = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
        ev = np.asarray(ev_ctx, dtype=np.int8)
        ev_pre = (ev == 1) & (t_c < 1.0 - 1e-12)
        n_ev0 = int(np.sum(ev_pre & m0))
        n_ev1 = int(np.sum(ev_pre & m1))
        if min(n_ev0, n_ev1) < 12 or (
            ess_rmst0 is not None
            and ess_rmst1 is not None
            and min(float(ess_rmst0), float(ess_rmst1)) < 18.0
        ):
            struct_reasons.append("sparse_events_for_cate")

    if (not wide_red) and r_eff > 0.0 and (r_eff / max(n_eff_cate, 1.0)) >= 0.90:
        struct_reasons.append("hostile_data_shape_for_cate")

    d_arr = np.asarray(delta_oof, dtype=np.float64)
    d_cent = d_arr - float(np.mean(d_arr))

    # 1. Overlap-weighted Robinson BLP slope & sandwich SE (exact scale & swap invariant)
    u = w_orth * d_cent
    r_peak = float(np.max(np.abs(r0))) if r0.size else 0.0
    u_peak = float(np.max(np.abs(u))) if u.size else 0.0
    rob_slope: float | None = 0.0
    rob_se: float | None = None
    if r_peak > 0.0 and u_peak > 1e-12 and float(np.std(d_cent)) > 1e-10 * max(u_peak, 1e-12):
        r_s = r0 / r_peak
        u_s = u / u_peak
        denom = float(np.dot(u_s, u_s))
        if denom > 1e-12:
            slope_s = float(np.dot(r_s, u_s)) / denom
            resid_s = r_s - slope_s * u_s
            se_s = math.sqrt(float(np.sum((resid_s * u_s) ** 2))) / denom
            scale_ratio = r_peak / u_peak
            rob_slope = _finite_or_none(slope_s * scale_ratio)
            rob_se = _finite_or_none(se_s * scale_ratio)

    # 2. Exact unweighted marginal-P_X DR-BLP slope & HC3 SE (P1-04: fixes overlap-weight sign flip!)
    if phi_dr_oof is not None and np.all(np.isfinite(phi_dr_oof)):
        phi_arr = np.asarray(phi_dr_oof, dtype=np.float64)
    else:
        phi_arr = (
            (mu1_const_oof - mu0_const_oof)
            + (a_f / e_c) * (y_eval_oof - mu1_const_oof)
            - ((1.0 - a_f) / (1.0 - e_c)) * (y_eval_oof - mu0_const_oof)
        )
    phi_cent = phi_arr - float(np.mean(phi_arr))
    phi_peak = float(np.max(np.abs(phi_cent))) if phi_cent.size else 0.0
    d_peak = float(np.max(np.abs(d_cent))) if d_cent.size else 0.0
    dr_slope: float | None = 0.0
    dr_se: float | None = None
    if phi_peak > 0.0 and d_peak > 1e-12 and n >= 4:
        y_s = phi_cent / phi_peak
        x_s = d_cent / d_peak
        sxx = float(np.dot(x_s, x_s))
        if sxx > 1e-12:
            b_s = float(np.dot(x_s, y_s)) / sxx
            res_s = y_s - b_s * x_s
            h_lev = (1.0 / float(n)) + (x_s * x_s) / sxx
            hc3_w = 1.0 / np.maximum(1.0 - np.minimum(h_lev, 0.99), 1e-3)
            se_s_dr = math.sqrt(float(np.sum(((res_s * hc3_w) * x_s) ** 2))) / sxx
            sr_dr = phi_peak / d_peak
            dr_slope = _finite_or_none(b_s * sr_dr)
            dr_se = _finite_or_none(se_s_dr * sr_dr)

    allow_gt1 = bool(
        dr_slope is not None
        and dr_se is not None
        and dr_se > 1e-12
        and (dr_slope - 1.0) > 1.5 * dr_se
        and rob_slope is not None
        and rob_slope > 1.0
    )

    if not struct_reasons and n_eff_cate < 40.0:
        cate_warnings.append("low_cate_power_warning")

    return CATEFeasibilityAndBLPResult(
        cate_feasible=not bool(struct_reasons),
        cate_structural_reasons=tuple(sorted(set(struct_reasons))),
        cate_warnings=tuple(sorted(set(cate_warnings))),
        n_eff_cate_overlap=float(n_eff_cate),
        cate_mdes_oracle_1dof_lb=_finite_or_none(mdes),
        dr_blp_slope=dr_slope,
        dr_blp_se=dr_se,
        rob_blp_slope=rob_slope,
        rob_blp_se=rob_se,
        allow_alpha_above_one=allow_gt1,
    )


def compute_rb_complement_overlap(
    a_int: np.ndarray,
    e_oof_raw: np.ndarray,
    unsupported_mask_arm0: np.ndarray | None,
    unsupported_mask_arm1: np.ndarray | None,
    *,
    min_supported_complement_mass: float = 0.20,
) -> dict[str, Any]:
    """Horvitz-Thompson Rao-Blackwellized overlap diagnostics on S_a = ~U_a (M1c P0-R05 / R10 T2c).

    Evaluates ALL rows (both arms) in the complement S_a to eliminate survivor bias from
    empty-of-arm-a regions:
      ESS_ratio_a^RB(S_a) = [p_hat_a(S_a) * mean_{i in S_a}(1 / e_{a,raw,oof}(X_i))]^{-1}
      f_ext_a(S_a)        = mean_{i in S_a}(1{e_{a,raw,oof}(X_i) < 0.05})
    Requires minimum supported-complement mass (per-arm and joint >= min_supported_complement_mass)
    so a thin supported sliver never overrides global ESS collapse into Regime B.
    Strictly treatment-swap symmetric and context-only.
    """
    n = int(len(a_int))
    er = np.clip(np.asarray(e_oof_raw, dtype=np.float64).reshape(-1), 1e-4, 1.0 - 1e-4)
    u0 = (
        np.asarray(unsupported_mask_arm0, dtype=bool).reshape(-1)
        if unsupported_mask_arm0 is not None
        else np.zeros(n, dtype=bool)
    )
    u1 = (
        np.asarray(unsupported_mask_arm1, dtype=bool).reshape(-1)
        if unsupported_mask_arm1 is not None
        else np.zeros(n, dtype=bool)
    )

    min_mass = max(0.0, float(min_supported_complement_mass))
    out: dict[str, Any] = {}
    healthy_arms: list[bool] = []
    for arm_val, u_mask in ((0, u0), (1, u1)):
        s_mask = ~u_mask
        n_s = int(np.sum(s_mask))
        sup_mass_a = float(n_s) / float(max(n, 1)) if n > 0 else 0.0
        if n_s < 2:
            rb_ratio = 0.0
            f_ext = 1.0
            ess_loo = 0.0
        else:
            e_a = (er[s_mask] if arm_val == 1 else (1.0 - er[s_mask]))
            in_arm = a_int[s_mask] == arm_val
            p_a = float(np.mean(in_arm))
            if p_a <= 0.0:
                rb_ratio = 0.0
                f_ext = float(np.mean(e_a < 0.05))
                ess_loo = 0.0
            else:
                inv_mean = float(np.mean(1.0 / np.maximum(e_a, 1e-4)))
                rb_ratio = float(1.0 / max(p_a * inv_mean, 1e-12))
                f_ext = float(np.mean(e_a < 0.05))
                ess_loo = float(_leave_top1_out_ess(1.0 / np.maximum(e_a[in_arm], 1e-4))[0])
        arm_ok = bool(rb_ratio >= 0.35 and f_ext < 0.05 and ess_loo >= 25.0 and sup_mass_a >= min_mass)
        healthy_arms.append(arm_ok)
        out[f"rb_ess_ratio_arm{arm_val}"] = _finite_or_none(rb_ratio)
        out[f"f_ext_arm{arm_val}"] = _finite_or_none(f_ext)
        out[f"ess_raw_loo1_complement_arm{arm_val}"] = _finite_or_none(ess_loo)
        out[f"supported_mass_arm{arm_val}"] = _finite_or_none(sup_mass_a)
        out[f"complement_healthy_arm{arm_val}"] = arm_ok

    sup_mass_joint = float(np.mean((~u0) & (~u1))) if n > 0 else 0.0
    out["supported_mass_joint"] = _finite_or_none(sup_mass_joint)
    out["complement_healthy"] = bool(all(healthy_arms) and sup_mass_joint >= min_mass)
    return out


def arbitrate_gate_i3_vs_i4(
    *,
    gate_i3_triggered: bool,
    gate_i4_triggered: bool,
    a_int: np.ndarray,
    e_oof_raw: np.ndarray,
    unsupported_mask_arm0: np.ndarray | None,
    unsupported_mask_arm1: np.ndarray | None,
    other_reasons: Sequence[str] = (),
    min_supported_complement_mass: float = 0.20,
) -> dict[str, Any]:
    """Arbitrate Gate I3 (global ESS collapse) vs Gate I4 (localized overlap wall) (M1d P0-C04 / R10 T2c).

    Routes localized empirical practical-overlap violations whose complement S_a = ~U_a has
    healthy Rao-Blackwellized overlap (rb_ratio >= 0.35, f_ext < 0.05, LOO-1 ESS >= 25,
    supported_mass >= min_supported_complement_mass) to Regime B (``empirical_overlap_violation``),
    and global/unlocalized overlap collapse to Regime A (``operational_infeasible``).
    """
    n = int(len(a_int))
    u0 = (
        np.asarray(unsupported_mask_arm0, dtype=bool).reshape(-1)
        if unsupported_mask_arm0 is not None
        else np.zeros(n, dtype=bool)
    )
    u1 = (
        np.asarray(unsupported_mask_arm1, dtype=bool).reshape(-1)
        if unsupported_mask_arm1 is not None
        else np.zeros(n, dtype=bool)
    )
    any_u = bool(np.any(u0) or np.any(u1))
    rb = compute_rb_complement_overlap(
        a_int,
        e_oof_raw,
        u0,
        u1,
        min_supported_complement_mass=min_supported_complement_mass,
    )
    comp_healthy = bool(rb["complement_healthy"])

    other_set = {str(r) for r in other_reasons if r}
    hard_global_other = any(
        r in ("min_arm_lt_2", "insufficient_arm_support_for_cv", "insufficient_sample_size", "hostile_data_shape_infeasible")
        for r in other_set
    )

    if hard_global_other:
        primary_reason = sorted(other_set & GLOBAL_ATE_ABSTENTION_REASONS)[0]
        force_regime_a = True
        emp_status = "operational_infeasible"
    elif gate_i3_triggered and ((not gate_i4_triggered) or (not any_u) or (not comp_healthy)):
        primary_reason = "collapsed_ess_infeasible"
        force_regime_a = True
        emp_status = "operational_infeasible"
    elif gate_i4_triggered and ((not gate_i3_triggered) or (any_u and comp_healthy)):
        primary_reason = "treatment_positivity_violation"
        force_regime_a = False
        emp_status = "empirical_overlap_violation"
    elif "insufficient_followup_support" in other_set or "insufficient_conditional_followup_support" in other_set:
        primary_reason = (
            "insufficient_followup_support"
            if "insufficient_followup_support" in other_set
            else "insufficient_conditional_followup_support"
        )
        force_regime_a = False
        emp_status = "empirical_followup_wall"
    elif other_set:
        primary_reason = sorted(other_set)[0]
        force_regime_a = True
        emp_status = "operational_infeasible"
    else:
        primary_reason = None
        force_regime_a = False
        emp_status = "supported_point_identified"

    return {
        "primary_reason": primary_reason,
        "empirical_support_status": emp_status,
        "force_regime_a": bool(force_regime_a),
        "complement_healthy": comp_healthy,
        "rb_diagnostics": rb,
    }


def infer_empirical_support_status(
    ate_abstention_reasons: Sequence[str],
    *,
    primary_reason: str | None = None,
) -> str:
    """Honest empirical support status (M1c P0-R05 / §2.5)."""
    rset = {str(r) for r in ate_abstention_reasons if r}
    if not rset:
        return "supported_point_identified"
    if primary_reason == "treatment_positivity_violation":
        return "empirical_overlap_violation"
    if primary_reason in ("insufficient_followup_support", "insufficient_conditional_followup_support"):
        return "empirical_followup_wall"
    if primary_reason in GLOBAL_ATE_ABSTENTION_REASONS:
        return "operational_infeasible"
    if any(r in GLOBAL_ATE_ABSTENTION_REASONS for r in rset):
        return "operational_infeasible"
    if "treatment_positivity_violation" in rset:
        return "empirical_overlap_violation"
    if (
        "insufficient_followup_support" in rset
        or "insufficient_conditional_followup_support" in rset
    ):
        return "empirical_followup_wall"
    return "operational_infeasible"


def build_feasibility_extra(
    *,
    ate_abstained: bool,
    ate_abstention_reasons: Sequence[str],
    ate_warnings: Sequence[str],
    cate_feasible: bool,
    cate_abstained: bool,
    cate_abstention_reason: str | None,
    cate_warnings: Sequence[str],
    metrics: Mapping[str, Any],
    extra_warnings: Sequence[str] = (),
    empirical_support_status: str | None = None,
    primary_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble the exact Round 9 M1c machine-readable feasibility & warnings contract (§2.5)."""
    ate_reasons_s = sorted({str(r) for r in ate_abstention_reasons if r})
    ate_warn_s = sorted({str(w) for w in ate_warnings if w})
    cate_warn_s = sorted({str(w) for w in cate_warnings if w})
    all_warn_s = sorted(
        set(ate_warn_s)
        | set(cate_warn_s)
        | {str(w) for w in extra_warnings if w}
    )
    emp_status = (
        str(empirical_support_status)
        if empirical_support_status is not None
        else infer_empirical_support_status(ate_reasons_s, primary_reason=primary_reason)
    )
    clean_metrics: dict[str, Any] = {
        "n_ctx": int(metrics.get("n_ctx", 0)),
        "n0": int(metrics.get("n0", 0)),
        "n1": int(metrics.get("n1", 0)),
        "d_manual_varying": int(metrics.get("d_manual_varying", 0)),
        "effective_rank": float(_finite_or_none(metrics.get("effective_rank")) or 0.0),
        "p_eff_over_n_min": float(_finite_or_none(metrics.get("p_eff_over_n_min")) or 0.0),
        "wide_screen_reduced": bool(metrics.get("wide_screen_reduced", False)),
        "global_treat_p": _finite_or_none(metrics.get("global_treat_p")),
        "global_shared_conf_p": _finite_or_none(metrics.get("global_shared_conf_p")),
        "ess_arm0": _finite_or_none(metrics.get("ess_arm0")),
        "ess_arm1": _finite_or_none(metrics.get("ess_arm1")),
        "ess_ratio_arm0": _finite_or_none(metrics.get("ess_ratio_arm0")),
        "ess_ratio_arm1": _finite_or_none(metrics.get("ess_ratio_arm1")),
        "ess_raw_loo1_arm0": _finite_or_none(metrics.get("ess_raw_loo1_arm0")),
        "ess_raw_loo1_arm1": _finite_or_none(metrics.get("ess_raw_loo1_arm1")),
        "ess_raw_loo1_ratio_arm0": _finite_or_none(metrics.get("ess_raw_loo1_ratio_arm0")),
        "ess_raw_loo1_ratio_arm1": _finite_or_none(metrics.get("ess_raw_loo1_ratio_arm1")),
        "ess_rmst_arm0": _finite_or_none(metrics.get("ess_rmst_arm0")),
        "ess_rmst_arm1": _finite_or_none(metrics.get("ess_rmst_arm1")),
        "max_weight_share_arm0": _finite_or_none(metrics.get("max_weight_share_arm0")),
        "max_weight_share_arm1": _finite_or_none(metrics.get("max_weight_share_arm1")),
        "n_eff_cate_overlap": _finite_or_none(metrics.get("n_eff_cate_overlap")),
        "cate_mdes_oracle_1dof_lb": _finite_or_none(metrics.get("cate_mdes_oracle_1dof_lb")),
        "cate_oof_dr_blp_slope": _finite_or_none(metrics.get("cate_oof_dr_blp_slope")),
        "cate_oof_dr_blp_se": _finite_or_none(metrics.get("cate_oof_dr_blp_se")),
        "cate_oof_rob_blp_slope": _finite_or_none(metrics.get("cate_oof_rob_blp_slope")),
        "cate_oof_rob_blp_se": _finite_or_none(metrics.get("cate_oof_rob_blp_se")),
    }
    return {
        "cate_abstained": bool(cate_abstained),
        "cate_abstention_reason": cate_abstention_reason,
        "warnings": all_warn_s,
        "feasibility": {
            "empirical_support_status": emp_status,
            "ate_feasible": not bool(ate_abstained),
            "ate_abstained": bool(ate_abstained),
            "ate_abstention_reasons": ate_reasons_s,
            "ate_warnings": ate_warn_s,
            "cate_feasible": bool(cate_feasible),
            "cate_abstained": bool(cate_abstained),
            "cate_abstention_reason": cate_abstention_reason,
            "cate_warnings": cate_warn_s,
            "metrics": clean_metrics,
        },
    }


__all__ = [
    "CATEFeasibilityAndBLPResult",
    "GLOBAL_ATE_ABSTENTION_REASONS",
    "PostfitATEFeasibilityResult",
    "PrefitFeasibilityResult",
    "R9_EXPANDED_ALPHA_GRID",
    "arbitrate_gate_i3_vs_i4",
    "build_feasibility_extra",
    "compute_fold_local_confounder_screened_propensity",
    "compute_rb_complement_overlap",
    "compute_shape_diagnostics",
    "evaluate_cate_feasibility_and_blp",
    "evaluate_postfit_ate_feasibility",
    "evaluate_prefit_feasibility",
    "fit_fold_local_oal_propensity_blend",
    "infer_empirical_support_status",
]
