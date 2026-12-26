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
        reasons.append("collapsed_ess_infeasible")
    else:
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
) -> dict[str, Any]:
    """Horvitz-Thompson Rao-Blackwellized overlap diagnostics on S_a = ~U_a (M1c P0-R05).

    Evaluates ALL rows (both arms) in the complement S_a to eliminate survivor bias from
    empty-of-arm-a regions:
      ESS_ratio_a^RB(S_a) = [p_hat_a(S_a) * mean_{i in S_a}(1 / e_{a,raw,oof}(X_i))]^{-1}
      f_ext_a(S_a)        = mean_{i in S_a}(1{e_{a,raw,oof}(X_i) < 0.05})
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

    out: dict[str, Any] = {}
    healthy_arms: list[bool] = []
    for arm_val, u_mask in ((0, u0), (1, u1)):
        s_mask = ~u_mask
        n_s = int(np.sum(s_mask))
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
        arm_ok = bool(rb_ratio >= 0.35 and f_ext < 0.05 and ess_loo >= 25.0)
        healthy_arms.append(arm_ok)
        out[f"rb_ess_ratio_arm{arm_val}"] = _finite_or_none(rb_ratio)
        out[f"f_ext_arm{arm_val}"] = _finite_or_none(f_ext)
        out[f"ess_raw_loo1_complement_arm{arm_val}"] = _finite_or_none(ess_loo)
        out[f"complement_healthy_arm{arm_val}"] = arm_ok

    out["complement_healthy"] = bool(all(healthy_arms))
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
) -> dict[str, Any]:
    """Arbitrate Gate I3 (global ESS collapse) vs Gate I4 (localized overlap wall) (M1d P0-C04).

    Routes localized empirical practical-overlap violations whose complement S_a = ~U_a has
    healthy Rao-Blackwellized overlap (rb_ratio >= 0.35, f_ext < 0.05, LOO-1 ESS >= 25) to
    Regime B (``empirical_overlap_violation``), and global/unlocalized overlap collapse to
    Regime A (``operational_infeasible``). Honest qualification: no finite-sample screen can
    separate structural zero propensity (e(x) = 0) from arbitrarily sharp smooth positive tails
    (e.g. e(x) = 0.002 + 0.498*expit(1200*(x-0.6))), both of which empirically violate the
    practical overlap floor on the affected region.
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
    rb = compute_rb_complement_overlap(a_int, e_oof_raw, u0, u1)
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
    "compute_rb_complement_overlap",
    "compute_shape_diagnostics",
    "evaluate_cate_feasibility_and_blp",
    "evaluate_postfit_ate_feasibility",
    "evaluate_prefit_feasibility",
    "infer_empirical_support_status",
]
