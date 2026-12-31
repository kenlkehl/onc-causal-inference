"""Fold-local covariate-stratified partial-identification bounds & boundary-valid CIs.

Implements Round 9 M1d Section 2.4 (resolving External Astra Audit #1c P0-C06, P0-C07):
  - Regime A (Global Gate I1 / I2 / I3 abstention): forces S_a^{(k)} = empty for all folds;
    reports empirical Manski plug-in + exact finite-sample Hoeffding (1963) Chernoff-KL
    95% population scalar ATE CI & simultaneous identified-set CI (proven >= 1 - alpha
    uniformly over ALL n >= 1 and ALL bounded distributions on [0, H], binary and RMST).
  - Regime B (Localized Gate I4 overlap wall — Case U-B): assumes conditional exchangeability
    and local positivity strictly on S_a^{(k)}; zero outcome extrapolation on U_a^{(k)}.
  - Regime C (Localized Gate I5 RMST follow-up wall without positivity failure — Sharp Case U-A):
    uses a strictly training-only per-row conditional supported horizon t_max^{(k)}(X_i) inside
    U_a^{(k)} cap D_{-k} (handling homogeneous, heterogeneous, empty, and full-horizon cells),
    with ZERO post-t_max survival or censoring assumptions on U_a^{(k)}.

Hard M1d invariants enforced:
  - P0-C06: Post-projection non-degeneracy check catching Case U-B zero width, negative DR
    survival, AND domain-clipping collapse ([1.1, 1.2] -> [1, 1]), cascading cleanly to
    Case U-B and then to terminal conservative assumption-free full Manski (provably
    post-projection width >= H > 0 ALWAYS).
  - P0-C07: Exact finite-sample uniform >= 0.95 Chernoff-KL scalar & simultaneous CIs on
    assumption-free Manski (via sign-splitting zeta_lo in [-H, 0], zeta_hi in [0, +H]);
    cross-fitted asymptotic Imbens-Manski CI (explicit root eq) + KL boundary safeguard with
    well-defined empty-arm n_eff = float(max(n, 1)) on stratified bounds.
  - Exact A <-> 1-A swap equivariance ([L, U] -> [-U, -L]), exact RMST horizon scaling,
    and exact 0.0 query-batch independence.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import hypergeom, norm

from .feasibility import GLOBAL_ATE_ABSTENTION_REASONS, _within_arm_ess_and_leverage


def _exact_km_censor_curve(t_norm: np.ndarray, ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact-jump-time reverse Kaplan-Meier censoring survival on [0, 1) (Audit #2b P0-04B).

    Zero tolerance-based tie merging: distinct representable float64 times remain strictly
    ordered, with failures preceding withdrawals ONLY at exact equal times T_i == C_i.
    """
    t = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
    ev_i = np.asarray(ev, dtype=np.int8)
    is_c = (ev_i == 0) & (t < 1.0)
    if not np.any(is_c):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    times, counts = np.unique(t[is_c], return_counts=True)
    later = int(t.size) - np.searchsorted(np.sort(t), times, side="right")
    g = np.cumprod(1.0 - counts.astype(np.float64) / np.maximum((later + counts).astype(np.float64), 1.0))
    return times, g


def _exact_km_censor_survival_at(t_norm: np.ndarray, ev: np.ndarray, t_eval: float) -> float:
    """Exact-jump-time reverse-KM censoring survival G_KM(t_eval) without 1e-12 tie merging."""
    times, g = _exact_km_censor_curve(t_norm, ev)
    if times.size == 0:
        return 1.0
    end = int(np.searchsorted(times, float(t_eval), side="right"))
    return float(g[end - 1]) if end > 0 else 1.0


def _exact_effective_supported_horizon(
    t_norm: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float = 1.0,
    g_thr: float = 0.05,
) -> float:
    """First exact censoring jump dropping G_KM below g_thr, or horizon if floor holds."""
    if len(t_norm) == 0:
        return 0.0
    times, g = _exact_km_censor_curve(t_norm, ev)
    low = np.flatnonzero(g < float(g_thr))
    return float(times[low[0]]) * float(horizon) if low.size else float(horizon)


def _swap_symmetric_folds_local(a_int: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Exact treatment-swap-symmetric stratified K-fold assignment (matches unified_v3._swap_symmetric_folds)."""
    a = np.asarray(a_int, dtype=np.int64).reshape(-1)
    n = int(a.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    n0 = int(np.sum(a == 0))
    n1 = int(np.sum(a == 1))
    if int(n_folds) <= 1 or min(n0, n1) < 2 or n < 2:
        return np.zeros(n, dtype=np.int64)
    k_eff = max(2, min(int(n_folds), n))
    perm = np.random.default_rng(int(seed)).permutation(n)
    folds = np.zeros(n, dtype=np.int64)
    p0 = perm[a[perm] == 0]
    p1 = perm[a[perm] == 1]
    folds[p0] = np.arange(len(p0), dtype=np.int64) % k_eff
    folds[p1] = np.arange(len(p1), dtype=np.int64) % k_eff
    return folds


def _fit_ridge_logistic(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    l2: float = 2.0,
    cv_l2: bool = False,
) -> np.ndarray:
    """Exact label-flip-symmetric L2-penalized logistic regression (with optional O(d)-invariant 3-fold CV)."""
    n_va = X_va.shape[0]
    p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    if X_tr.shape[1] == 0 or float(np.std(y_tr)) < 1e-12 or len(y_tr) < 4:
        return np.full(n_va, p_bar, dtype=np.float64)
    y_bin = np.asarray(y_tr, dtype=np.float64)
    s_y = 2.0 * y_bin - 1.0
    n_tr, d_cov = X_tr.shape

    def _fit_one(
        X_f: np.ndarray,
        s_f: np.ndarray,
        reg_v: float,
        b_init: np.ndarray | None = None,
        p_init: float | None = None,
    ) -> np.ndarray:
        n_ff = float(len(s_f))
        p_f = (
            float(p_init)
            if p_init is not None
            else float(np.clip(0.5 * (float(np.mean(s_f)) + 1.0), 1e-4, 1.0 - 1e-4))
        )
        b0 = np.zeros(d_cov + 1, dtype=np.float64) if b_init is None else b_init.copy()
        if b_init is None:
            b0[0] = math.log(p_f / (1.0 - p_f))

        def obj(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta = X_f @ b[1:] + b[0]
            loss = float(np.mean(np.logaddexp(0.0, -s_f * eta))) + 0.5 * (reg_v / n_ff) * float(np.dot(b[1:], b[1:]))
            prob_neg = expit(-s_f * eta)
            g_eta = (-s_f * prob_neg) / n_ff
            grad = np.zeros_like(b)
            grad[0] = float(np.sum(g_eta))
            grad[1:] = X_f.T @ g_eta + (reg_v / n_ff) * b[1:]
            return loss, grad

        res = minimize(obj, b0, method="L-BFGS-B", jac=True, options={"ftol": 1e-10, "maxiter": 120})
        return res.x if (res.success and np.all(np.isfinite(res.x))) else b0

    reg_use = float(l2)
    n_pos = int(np.sum(y_bin >= 0.5))
    n_neg = n_tr - n_pos
    if cv_l2 and n_tr >= 24 and min(n_pos, n_neg) >= 6:
        # Exact O(d)-rotation, col-perm, and label-flip-invariant 3-fold inner split
        rn2 = np.sum(X_tr * X_tr, axis=1)
        in3 = np.zeros(n_tr, dtype=np.int64)
        for lbl_m in (y_bin < 0.5, y_bin >= 0.5):
            idx_l = np.flatnonzero(lbl_m)
            ord_l = sorted(idx_l.tolist(), key=lambda r: (round(float(rn2[r]), 8), int(r)))
            for pos, r in enumerate(ord_l):
                in3[r] = pos % 3
        grid = (250.0, 60.0, 15.0, float(l2))
        warm = [None, None, None]
        best_reg = grid[0]
        best_ll = float("inf")
        for reg_c in grid:
            ll_sum = 0.0
            for m in range(3):
                tr_m = in3 != m
                va_m = in3 == m
                bm = _fit_one(X_tr[tr_m], s_y[tr_m], reg_c, b_init=warm[m])
                warm[m] = bm
                eta_v = np.clip(X_tr[va_m] @ bm[1:] + bm[0], -25.0, 25.0)
                ll_sum += float(np.sum(np.logaddexp(0.0, -s_y[va_m] * eta_v)))
            if ll_sum < best_ll - 1e-9:
                best_ll = ll_sum
                best_reg = reg_c
        reg_use = best_reg

    b_hat = _fit_one(X_tr, s_y, reg_use, p_init=p_bar)
    return np.clip(expit(np.clip(X_va @ b_hat[1:] + b_hat[0], -25.0, 25.0)), 1e-4, 1.0 - 1e-4)


def _fit_ridge_regression(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    l2: float = 5.0,
) -> np.ndarray:
    """Closed-form L2-penalized ridge regression with unpenalized intercept."""
    n_tr, d = X_tr.shape
    y_mean = float(np.mean(y_tr))
    if d == 0 or n_tr < 4 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], y_mean, dtype=np.float64)
    xc = X_tr - np.mean(X_tr, axis=0, keepdims=True)
    xvc = X_va - np.mean(X_tr, axis=0, keepdims=True)
    yc = y_tr - y_mean
    lam = max(float(l2), 1e-3 * float(n_tr))
    if d <= n_tr:
        gram = xc.T @ xc + lam * np.eye(d, dtype=np.float64)
        coef = np.linalg.solve(gram, xc.T @ yc)
        return y_mean + xvc @ coef
    gram = xc @ xc.T + lam * np.eye(n_tr, dtype=np.float64)
    dual = np.linalg.solve(gram, yc)
    return y_mean + xvc @ (xc.T @ dual)


def _prep_single_block_x(
    X_raw: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    max_rank: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly training-fold standardized, clipped, optional-SVD feature transform for one block."""
    n_tr, n_va = len(tr_idx), len(va_idx)
    if X_raw.ndim != 2 or X_raw.shape[1] == 0 or n_tr == 0:
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
    X_tr_raw = X_raw[tr_idx]
    X_va_raw = X_raw[va_idx]
    fin_tr = np.isfinite(X_tr_raw)
    cols_tr: list[np.ndarray] = []
    cols_va: list[np.ndarray] = []
    for j in range(X_tr_raw.shape[1]):
        ft = fin_tr[:, j]
        if int(np.sum(ft)) < 2:
            continue
        obs = X_tr_raw[ft, j]
        if float(np.max(obs)) <= float(np.min(obs)):
            continue
        mu = float(np.mean(obs))
        z_tr = np.where(ft, X_tr_raw[:, j] - mu, 0.0)
        sd = math.sqrt(float(np.mean(z_tr * z_tr)))
        if not math.isfinite(sd) or sd <= 1e-10:
            continue
        z_va = np.where(np.isfinite(X_va_raw[:, j]), X_va_raw[:, j] - mu, 0.0)
        cols_tr.append(np.clip(z_tr / sd, -5.0, 5.0))
        cols_va.append(np.clip(z_va / sd, -5.0, 5.0))
    if not cols_tr:
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
    Zt = np.column_stack(cols_tr)
    Zv = np.column_stack(cols_va)
    if Zt.shape[1] > max_rank and n_tr >= 8:
        _, svals, vt = np.linalg.svd(Zt, full_matrices=False)
        nz = int(np.sum(svals > 1e-8))
        if nz <= 0:
            return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
        # Partition positive singular values into tied equivalence clusters (P0-05):
        # NEVER split a repeated singular-value eigenspace at max_rank!
        clusters: list[tuple[int, int]] = []
        c_start = 0
        for idx_s in range(1, nz):
            if (float(svals[idx_s - 1]) - float(svals[idx_s])) > 1e-4 * max(float(svals[idx_s - 1]), 1e-12):
                clusters.append((c_start, idx_s))
                c_start = idx_s
        clusters.append((c_start, nz))

        kept_tr: list[np.ndarray] = []
        kept_va: list[np.ndarray] = []
        rank_used = 0
        for lo_c, hi_c in clusters:
            dim_c = hi_c - lo_c
            v_c = vt[lo_c:hi_c].T
            zt_c = Zt @ v_c
            zv_c = Zv @ v_c
            if rank_used + dim_c <= int(max_rank) or (rank_used == 0 and dim_c <= int(max_rank) + 8):
                # O(dim_c)-invariant cluster-shared RMS scaling + radial norm clipping
                rms_c = max(math.sqrt(float(np.mean(zt_c * zt_c))), 1e-8)
                zt_c = zt_c / rms_c
                zv_c = zv_c / rms_c
                cap_c = 6.0 * math.sqrt(float(dim_c))
                if dim_c == 1:
                    zt_c = np.clip(zt_c, -cap_c, cap_c)
                    zv_c = np.clip(zv_c, -cap_c, cap_c)
                else:
                    rt = np.linalg.norm(zt_c, axis=1, keepdims=True)
                    zt_c = zt_c * np.minimum(1.0, cap_c / np.maximum(rt, 1e-12))
                    if n_va > 0:
                        rv = np.linalg.norm(zv_c, axis=1, keepdims=True)
                        zv_c = zv_c * np.minimum(1.0, cap_c / np.maximum(rv, 1e-12))
                kept_tr.append(zt_c)
                kept_va.append(zv_c)
                rank_used += dim_c
            else:
                # Straddling multi-D tied eigenspace: emit O(d)-invariant radial norm summary & stop
                if dim_c > 1:
                    nt_c = np.linalg.norm(zt_c, axis=1, keepdims=True)
                    nv_c = np.linalg.norm(zv_c, axis=1, keepdims=True) if n_va > 0 else np.zeros((0, 1), dtype=np.float64)
                    mu_nc = float(np.mean(nt_c))
                    sd_nc = float(np.std(nt_c))
                    if math.isfinite(sd_nc) and sd_nc > 1e-10:
                        kept_tr.append(np.clip((nt_c - mu_nc) / sd_nc, -6.0, 6.0))
                        kept_va.append(np.clip((nv_c - mu_nc) / sd_nc, -6.0, 6.0))
                break
        if not kept_tr:
            return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
        return np.hstack(kept_tr), np.hstack(kept_va)
    return Zt, Zv


def _prep_fold_x(
    X_raw: np.ndarray | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    max_rank: int = 32,
    block_slices: Mapping[str, slice] | Sequence[tuple[str, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly training-fold standardized, clipped, block-balanced SVD feature transform.

    When ``block_slices`` is provided, each active modality block is standardized and
    compressed independently (retaining compact blocks up to ``per_block_cap`` losslessly
    and compressing wide blocks via per-block SVD), preventing high-dimensional streams
    from drowning out compact clinical blocks in unweighted global SVD.
    """
    n_tr, n_va = len(tr_idx), len(va_idx)
    if X_raw is None or X_raw.ndim != 2 or X_raw.shape[1] == 0 or n_tr == 0:
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
    if not block_slices:
        return _prep_single_block_x(X_raw, tr_idx, va_idx, max_rank=max_rank)
    d_tot = int(X_raw.shape[1])
    raw_items: list[tuple[str, slice]] = []
    if isinstance(block_slices, Mapping):
        for bname, sl in block_slices.items():
            if isinstance(sl, slice):
                raw_items.append((str(bname), sl))
    else:
        for item in block_slices:
            if isinstance(item, tuple) and len(item) == 3:
                raw_items.append((str(item[0]), slice(int(item[1]), int(item[2]))))
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
                raw_items.append((str(item[0]), item[1]))
    active_blocks: list[tuple[str, slice]] = []
    for bname, sl in sorted(raw_items, key=lambda x: x[0]):
        start, stop, step = sl.indices(d_tot)
        if step == 1 and stop > start:
            active_blocks.append((bname, slice(start, stop)))
    if not active_blocks:
        return _prep_single_block_x(X_raw, tr_idx, va_idx, max_rank=max_rank)
    per_block_cap = max(12, int(max_rank) // max(len(active_blocks), 1))
    tr_parts: list[np.ndarray] = []
    va_parts: list[np.ndarray] = []
    for _, sl in active_blocks:
        zt_b, zv_b = _prep_single_block_x(X_raw[:, sl], tr_idx, va_idx, max_rank=per_block_cap)
        if zt_b.shape[1] > 0:
            tr_parts.append(zt_b)
            va_parts.append(zv_b)
    if not tr_parts:
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
    return np.hstack(tr_parts), np.hstack(va_parts)


def _prep_fold_x_from_pair(
    X_tr_raw: np.ndarray,
    X_va_raw: np.ndarray,
    *,
    max_rank: int = 32,
    block_slices: Mapping[str, slice] | Sequence[tuple[str, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply ``_prep_fold_x`` to pre-split strictly fold-local ``(X_tr_raw, X_va_raw)``."""
    n_tr = int(X_tr_raw.shape[0])
    n_va = int(X_va_raw.shape[0])
    if X_tr_raw.ndim != 2 or X_tr_raw.shape[1] == 0 or n_tr == 0:
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64)
    X_comb = np.vstack((X_tr_raw, X_va_raw)) if n_va > 0 else X_tr_raw
    tr_idx = np.arange(n_tr, dtype=np.int64)
    va_idx = np.arange(n_tr, n_tr + n_va, dtype=np.int64)
    return _prep_fold_x(X_comb, tr_idx, va_idx, max_rank=max_rank, block_slices=block_slices)


def _fit_ridge_cox_cloglog_hazards(
    Zt: np.ndarray,
    t_obs: np.ndarray,
    ev_ind: np.ndarray,
    *,
    is_censoring: bool = False,
    ev_raw_for_ties: np.ndarray | None = None,
    Z_eval: np.ndarray | None = None,
    l2: float = 6.0,
    cv_l2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit exact-jump-time Kalbfleisch-Prentice discrete-tie cloglog hazards (P0-03).

    Uses ALL distinct observed jump times (ZERO grid coarsening), with events strictly
    preceding censoring ONLY at exact ties T_i == C_i. When covariates are absent or
    fitted beta == 0, reduces bit-identically to exact Kaplan-Meier / reverse-KM!
    With ``cv_l2=True``, selects ``l2`` (or exact KM ``beta = 0``) strictly inside
    training rows via O(d)-rotation/col-perm/horizon-invariant 3-fold Verweij-van
    Houwelingen CV partial log-likelihood to prevent noisy high-dim IPCW explosions.

    Returns ``(jump_times, h0_marg, h_eval, n_risk_at_jump)`` where:
      - ``jump_times``: ascending unique jump times in ``[0, 1)`` (length M),
      - ``h0_marg``: marginal exact-KM hazard at each jump time (length M),
      - ``h_eval``: shape ``(n_eval, M)`` covariate-conditional discrete hazards in ``[0, 1]``,
      - ``n_risk_at_jump``: exact training risk-set counts at each jump time (length M).
    """
    n_tr = int(t_obs.size)
    n_eval = 0 if Z_eval is None else int(Z_eval.shape[0])
    ind = np.asarray(ev_ind, dtype=bool)
    if n_tr == 0 or not np.any(ind):
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((n_eval, 0), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    jumps = np.unique(t_obs[ind])
    m_jumps = int(jumps.size)
    d_counts = np.zeros(m_jumps, dtype=np.float64)
    n_risk = np.zeros(m_jumps, dtype=np.int64)
    risk_masks: list[np.ndarray] = []
    for m_i, tj in enumerate(jumps):
        at_t = t_obs == tj
        d_counts[m_i] = float(np.sum(at_t & ind))
        if is_censoring and ev_raw_for_ties is not None:
            # Events strictly precede censoring ONLY at exact equal times T == C (Audit #2b P0-04B)
            rm = (t_obs > tj) | (at_t & (ev_raw_for_ties == 0))
        else:
            rm = t_obs >= tj
        risk_masks.append(rm)
        n_risk[m_i] = int(np.sum(rm))

    h0_marg = np.where(n_risk > 0, np.clip(d_counts / np.maximum(n_risk, 1), 0.0, 1.0), 0.0)
    d_cov = int(Zt.shape[1]) if (Zt.ndim == 2) else 0
    beta_hat = np.zeros(d_cov, dtype=np.float64)
    mu_z = np.mean(Zt, axis=0) if (d_cov > 0 and n_tr > 0) else np.zeros(d_cov, dtype=np.float64)
    n_ev_tot = int(np.sum(ind))
    if d_cov > 0 and n_tr >= 12 and n_ev_tot >= 3:
        Zc = Zt - mu_z[None, :]
        # Vectorized O(n) Breslow partial log-likelihood via contiguous sorted suffix sums
        if is_censoring and ev_raw_for_ties is not None:
            tie_rank = np.where(ev_raw_for_ties == 1, 0, 1)
            order = np.lexsort((tie_rank, t_obs))
        else:
            order = np.argsort(t_obs, kind="mergesort")
        t_s = t_obs[order]
        ev_s = ev_raw_for_ties[order] if (is_censoring and ev_raw_for_ties is not None) else None
        ind_s = ind[order].astype(np.float64)
        Zc_s = Zc[order]

        def _build_cox_index(
            t_arr: np.ndarray, ind_arr: np.ndarray, ev_arr: np.ndarray | None
        ) -> tuple[np.ndarray, np.ndarray]:
            n_loc = int(t_arr.size)
            ind_b = ind_arr > 0.5
            if not np.any(ind_b):
                return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
            j_loc = np.unique(t_arr[ind_b])
            rs_loc = np.zeros(j_loc.size, dtype=np.int64)
            dc_loc = np.zeros(j_loc.size, dtype=np.float64)
            for mi, t_val in enumerate(j_loc):
                at_v = t_arr == t_val
                dc_loc[mi] = float(np.sum(at_v & ind_b))
                lo_i = int(np.searchsorted(t_arr, t_val, side="left"))
                if is_censoring and ev_arr is not None:
                    while lo_i < n_loc and float(t_arr[lo_i]) == float(t_val) and int(ev_arr[lo_i]) == 1:
                        lo_i += 1
                rs_loc[mi] = lo_i
            ok_v = (dc_loc > 0.0) & (rs_loc < n_loc)
            return rs_loc[ok_v], dc_loc[ok_v]

        def _breslow_ll(
            Z_arr: np.ndarray, ind_arr: np.ndarray, rs_v: np.ndarray, dc_v: np.ndarray, b_v: np.ndarray
        ) -> float:
            if rs_v.size == 0:
                return 0.0
            eta = np.clip(Z_arr @ b_v, -15.0, 15.0)
            exp_e = np.exp(eta)
            suf_sum = np.cumsum(exp_e[::-1])[::-1]
            s_r = np.maximum(suf_sum[rs_v], 1e-300)
            return float(np.dot(ind_arr, eta) - np.dot(dc_v, np.log(s_r)))

        def _fit_cox_b(
            Z_arr: np.ndarray,
            ind_arr: np.ndarray,
            rs_v: np.ndarray,
            dc_v: np.ndarray,
            reg_v: float,
            b_init: np.ndarray | None = None,
        ) -> np.ndarray:
            n_loc = int(Z_arr.shape[0])
            if rs_v.size == 0 or n_loc == 0:
                return np.zeros(d_cov, dtype=np.float64)
            inv_loc = 1.0 / float(n_loc)
            b0 = np.zeros(d_cov, dtype=np.float64) if b_init is None else b_init.copy()

            def _cox_obj(b: np.ndarray) -> tuple[float, np.ndarray]:
                eta = np.clip(Z_arr @ b, -15.0, 15.0)
                exp_e = np.exp(eta)
                suf_sum = np.cumsum(exp_e[::-1])[::-1]
                s_r = np.maximum(suf_sum[rs_v], 1e-300)
                loss = (
                    0.5 * reg_v * inv_loc * float(np.dot(b, b))
                    - inv_loc * (float(np.dot(ind_arr, eta)) - float(np.dot(dc_v, np.log(s_r))))
                )
                w_start = np.zeros(n_loc, dtype=np.float64)
                np.add.at(w_start, rs_v, dc_v / s_r)
                g_eta = inv_loc * (np.cumsum(w_start) * exp_e - ind_arr)
                grad = Z_arr.T @ g_eta + reg_v * inv_loc * b
                return loss, grad

            res = minimize(_cox_obj, b0, method="L-BFGS-B", jac=True, options={"ftol": 1e-9, "maxiter": 80})
            return res.x if (res.success and np.all(np.isfinite(res.x))) else np.zeros(d_cov, dtype=np.float64)

        r_starts_v, d_counts_v = _build_cox_index(t_s, ind_s, ev_s)
        use_km_null = False
        reg_best = float(l2)
        b_warm_full: np.ndarray | None = None
        if cv_l2 and n_tr >= 24 and n_ev_tot >= 9:
            # Exact O(d)-rotation, col-perm, and horizon-scaling invariant 3-fold inner split
            rn2_s = np.sum(Zc_s * Zc_s, axis=1)
            in3_s = np.zeros(n_tr, dtype=np.int64)
            for lbl_m in (ind_s < 0.5, ind_s >= 0.5):
                idx_l = np.flatnonzero(lbl_m)
                ord_l = sorted(
                    idx_l.tolist(),
                    key=lambda r: (round(float(t_s[r]), 10), round(float(rn2_s[r]), 8), int(order[r])),
                )
                for pos, r in enumerate(ord_l):
                    in3_s[r] = pos % 3
            fold_pre: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for m in range(3):
                tr_m = in3_s != m
                Zm = Zc_s[tr_m]
                im = ind_s[tr_m]
                evm = ev_s[tr_m] if ev_s is not None else None
                rsm, dcm = _build_cox_index(t_s[tr_m], im, evm)
                fold_pre.append((Zm, im, rsm, dcm))
            b_zero = np.zeros(d_cov, dtype=np.float64)
            ll_full_0 = _breslow_ll(Zc_s, ind_s, r_starts_v, d_counts_v, b_zero)
            cv_ll_null = sum(
                ll_full_0 - _breslow_ll(Zm, im, rsm, dcm, b_zero)
                for Zm, im, rsm, dcm in fold_pre
            )
            l2_grid = (400.0, 100.0, 25.0, float(l2))
            warm_f: list[np.ndarray | None] = [None, None, None]
            best_cv_ll = cv_ll_null + 0.5
            found_better = False
            best_warm_avg: np.ndarray | None = None
            for reg_c in l2_grid:
                cv_ll_c = 0.0
                b_list: list[np.ndarray] = []
                for m, (Zm, im, rsm, dcm) in enumerate(fold_pre):
                    bm = _fit_cox_b(Zm, im, rsm, dcm, reg_c, b_init=warm_f[m])
                    warm_f[m] = bm
                    b_list.append(bm)
                    cv_ll_c += _breslow_ll(Zc_s, ind_s, r_starts_v, d_counts_v, bm) - _breslow_ll(Zm, im, rsm, dcm, bm)
                if cv_ll_c > best_cv_ll + 1e-9:
                    best_cv_ll = cv_ll_c
                    reg_best = reg_c
                    found_better = True
                    best_warm_avg = np.mean(np.vstack(b_list), axis=0)
            if not found_better:
                use_km_null = True
            else:
                b_warm_full = best_warm_avg
        elif cv_l2:
            # Small-event fallback: scale ridge penalty safely with covariate dimension
            reg_best = max(float(l2), 2.0 * float(d_cov))

        if not use_km_null:
            beta_hat = _fit_cox_b(Zc_s, ind_s, r_starts_v, d_counts_v, reg_best, b_init=b_warm_full)

    if n_eval == 0:
        return jumps, h0_marg, np.zeros((0, m_jumps), dtype=np.float64), n_risk

    if d_cov == 0 or float(np.max(np.abs(beta_hat))) < 1e-12:
        h_eval = np.broadcast_to(h0_marg[None, :], (n_eval, m_jumps)).copy()
        return jumps, h0_marg, h_eval, n_risk

    assert Z_eval is not None
    eta_tr = np.clip((Zt - mu_z[None, :]) @ beta_hat, -3.5, 3.5)
    exp_tr = np.exp(eta_tr)
    eta_ev = np.clip((Z_eval - mu_z[None, :]) @ beta_hat, -3.5, 3.5)
    exp_ev = np.exp(eta_ev)

    # Exact Kalbfleisch-Prentice discrete baseline hazard alpha_m solving
    # sum_{i in R_m} (1 - exp(-alpha_m * exp(eta_i))) = d_m
    h_eval = np.zeros((n_eval, m_jumps), dtype=np.float64)
    for m_i in range(m_jumps):
        dm = float(d_counts[m_i])
        nr = int(n_risk[m_i])
        if dm <= 0.0 or nr <= 0:
            continue
        if dm >= float(nr) - 1e-12:
            h_eval[:, m_i] = 1.0
            continue
        er = exp_tr[risk_masks[m_i]]
        alpha_m = dm / max(float(np.sum(er)), 1e-12)
        for _ in range(5):
            e_neg = np.exp(-np.minimum(alpha_m * er, 50.0))
            f_val = float(np.sum(1.0 - e_neg)) - dm
            df_val = float(np.sum(er * e_neg))
            if abs(f_val) <= 1e-11 or df_val <= 1e-14:
                break
            step = f_val / df_val
            alpha_new = alpha_m - step
            alpha_m = max(1e-14, alpha_new) if alpha_new > 0.0 else 0.5 * alpha_m
        h_eval[:, m_i] = np.clip(1.0 - np.exp(-np.minimum(alpha_m * exp_ev, 50.0)), 0.0, 1.0 - 1e-9)
    return jumps, h0_marg, h_eval, n_risk


def _eval_exact_rr_rmst_and_surv(
    tau: np.ndarray,
    h_ev: np.ndarray,
    c_times: np.ndarray,
    lc_ev: np.ndarray,
    t_va_c: np.ndarray,
    ev_va_c: np.ndarray,
    t_star_va: np.ndarray,
    *,
    eta_g: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact-jump-time division-free continuous-evaluation dM_T DR EIF for RMST(t_i*) & Surv^+(t_i*) (P0-03).

    Zero grid coarsening, zero division by S_hat(u), exact continuous-time evaluation of
    held-out observations, and zero G_safe clipping bias when S_hat is well-specified:
      - At no censoring (c_times empty): phi_rmst == min(t_va, t_star) & phi_surv == I(T > t_star) identically!
      - Under exact independent censoring (G_hat = G >= eta_g): unbiased to machine precision for ANY S_hat!
      - Under correctly specified S_hat = S: E[dM_T | X] == 0 even where G_hat is clipped at eta_g!
    """
    n_va = int(t_va_c.size)
    k_ev = int(tau.size)
    l_ce = int(c_times.size)

    mu_rmst = np.zeros(n_va, dtype=np.float64)
    phi_rmst = np.zeros(n_va, dtype=np.float64)
    mu_surv = np.ones(n_va, dtype=np.float64)
    phi_surv = np.ones(n_va, dtype=np.float64)
    if n_va == 0:
        return mu_rmst, phi_rmst, mu_surv, phi_surv

    # Left-continuous censoring survival G(u^- | X) on exact censoring jump times c_times (Audit #2b P0-04B)
    if l_ce > 0:
        lc_c = np.clip(lc_ev, 0.0, 1.0)
        g_after = np.cumprod(1.0 - lc_c, axis=1)
        tau_c_idx = np.searchsorted(c_times, tau, side="left") if k_ev > 0 else np.zeros(0, dtype=np.int64)
    else:
        g_after = np.zeros((n_va, 0), dtype=np.float64)
        tau_c_idx = np.zeros(k_ev, dtype=np.int64)

    def _g_left_safe(row_i: int, u_val: float) -> float:
        if l_ce == 0:
            return 1.0
        idx_c = int(np.searchsorted(c_times, u_val, side="left"))
        if idx_c <= 0:
            return 1.0
        return max(float(g_after[row_i, idx_c - 1]), float(eta_g))

    h_c_all = np.clip(h_ev, 0.0, 1.0 - 1e-9) if k_ev > 0 else np.zeros((n_va, 0), dtype=np.float64)

    for i in range(n_va):
        t_st = float(t_star_va[i])
        if t_st <= 0.0:
            mu_rmst[i] = 0.0
            phi_rmst[i] = 0.0
            mu_surv[i] = 1.0
            phi_surv[i] = 1.0
            continue

        t_o = float(t_va_c[i])
        ev_o = int(ev_va_c[i])
        b_cnt = int(np.searchsorted(tau, t_st, side="right")) if k_ev > 0 else 0

        if b_cnt == 0:
            mu_rmst[i] = t_st
            mu_surv[i] = 1.0
            if ev_o == 1 and t_o <= t_st:
                g_j = _g_left_safe(i, t_o)
                phi_rmst[i] = t_st - (t_st - t_o) / g_j
                phi_surv[i] = 1.0 - 1.0 / g_j
            else:
                phi_rmst[i] = t_st
                phi_surv[i] = 1.0
            continue

        tau_b = tau[:b_cnt]
        h_b = h_c_all[i, :b_cnt]
        surv_b = 1.0 - h_b

        # Division-free suffix product Q_m = prod_{r=m+1}^{B-1} (1 - h_r) and remaining RMST rem_after[m]
        q_suf = np.ones(b_cnt, dtype=np.float64)
        rem_after = np.zeros(b_cnt, dtype=np.float64)
        rem_after[b_cnt - 1] = max(0.0, t_st - float(tau_b[b_cnt - 1]))
        for m_i in range(b_cnt - 2, -1, -1):
            q_suf[m_i] = surv_b[m_i + 1] * q_suf[m_i + 1]
            rem_after[m_i] = (float(tau_b[m_i + 1]) - float(tau_b[m_i])) + surv_b[m_i + 1] * rem_after[m_i + 1]

        s_end = float(np.clip(surv_b[0] * q_suf[0], 0.0, 1.0))
        rmst_plug = float(tau_b[0]) + float(surv_b[0]) * float(rem_after[0])
        mu_rmst[i] = float(np.clip(rmst_plug, 0.0, t_st))
        mu_surv[i] = s_end

        # Subject i is at risk for an event at tau_b[0 .. m_risk - 1] where tau_b <= t_o (exact!)
        m_risk = int(np.searchsorted(tau_b, t_o, side="right"))
        if m_risk > 0:
            if l_ce > 0:
                ci_r = tau_c_idx[:m_risk]
                g_at_tau = np.where(
                    ci_r > 0,
                    np.maximum(g_after[i, np.maximum(ci_r - 1, 0)], float(eta_g)),
                    1.0,
                )
            else:
                g_at_tau = np.ones(m_risk, dtype=np.float64)
            w_h = h_b[:m_risk] / g_at_tau
            comp_rmst = float(np.dot(w_h, rem_after[:m_risk]))
            comp_surv = float(np.dot(w_h, q_suf[:m_risk]))
        else:
            g_at_tau = np.zeros(0, dtype=np.float64)
            comp_rmst = 0.0
            comp_surv = 0.0

        # Exact continuous-time event jump dN_i(t_o) for ev_o == 1 and t_o <= t_st
        jump_rmst = 0.0
        jump_surv = 0.0
        if ev_o == 1 and t_o <= t_st:
            if m_risk > 0 and t_o == float(tau_b[m_risk - 1]):
                # Exact tie with training jump tau_b[m_risk - 1]
                m_hit = m_risk - 1
                g_j = float(g_at_tau[m_hit])
                jump_rmst = float(rem_after[m_hit]) / g_j
                jump_surv = float(q_suf[m_hit]) / g_j
            else:
                # Continuous event strictly between training knots
                g_j = _g_left_safe(i, t_o)
                if m_risk < b_cnt:
                    r_cont = (float(tau_b[m_risk]) - t_o) + float(surv_b[m_risk]) * float(rem_after[m_risk])
                    q_cont = float(surv_b[m_risk]) * float(q_suf[m_risk])
                else:
                    r_cont = max(0.0, t_st - t_o)
                    q_cont = 1.0
                jump_rmst = r_cont / g_j
                jump_surv = q_cont / g_j

        phi_rmst[i] = rmst_plug + comp_rmst - jump_rmst
        phi_surv[i] = s_end + comp_surv - jump_surv

    return mu_rmst, phi_rmst, mu_surv, phi_surv


def _fit_predict_rmst_fold_dr(
    Zt_arm: np.ndarray,
    t_arm: np.ndarray,
    ev_arm: np.ndarray,
    Zv_all: np.ndarray,
    t_va_all: np.ndarray,
    ev_va_all: np.ndarray,
    arm_mask_va: np.ndarray,
    *,
    max_bins: int = 16,
    eta_g: float = 0.03,
    cv_l2: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact-jump-time Robins-Rotnitzky RMST DR estimator on [0, 1] strictly from arm training rows."""
    _ = max_bins
    n_va = int(Zv_all.shape[0])
    t_tr = np.clip(np.asarray(t_arm, dtype=np.float64), 0.0, 1.0)
    ev_tr = np.where(t_tr >= 1.0, np.int8(0), np.asarray(ev_arm, dtype=np.int8)).astype(np.int8)
    if t_tr.size < 2 or n_va == 0:
        return np.zeros(n_va, dtype=np.float64), np.zeros(n_va, dtype=np.float64)
    tau, _, h_va, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm, t_tr, (ev_tr == 1) & (t_tr < 1.0), is_censoring=False, Z_eval=Zv_all, l2=6.0, cv_l2=cv_l2
    )
    c_times, _, lc_va, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm,
        t_tr,
        (ev_tr == 0) & (t_tr < 1.0),
        is_censoring=True,
        ev_raw_for_ties=ev_tr,
        Z_eval=Zv_all,
        l2=6.0,
        cv_l2=cv_l2,
    )
    t_va_c = np.clip(np.asarray(t_va_all, dtype=np.float64), 0.0, 1.0)
    ev_va_c = np.where(t_va_c >= 1.0, np.int8(0), np.asarray(ev_va_all, dtype=np.int8)).astype(np.int8)
    mu_va, phi_va, _, _ = _eval_exact_rr_rmst_and_surv(
        tau, h_va, c_times, lc_va, t_va_c, ev_va_c, np.ones(n_va, dtype=np.float64), eta_g=eta_g
    )
    return mu_va, np.where(arm_mask_va, phi_va, 0.0)


def _raw_km_supported_horizon(
    t_arm: np.ndarray,
    ev_arm: np.ndarray,
    *,
    g_thr: float = 0.05,
    min_at_risk: int = 5,
) -> float:
    """Training-only raw KM horizon t in [0, 1] with G_KM(t^-) >= g_thr AND n_risk(t) >= min_at_risk (M1f P1-D06)."""
    t = np.clip(np.asarray(t_arm, dtype=np.float64), 0.0, 1.0)
    ev = np.where(t >= 1.0, np.int8(0), np.asarray(ev_arm, dtype=np.int8)).astype(np.int8)
    n_a = int(t.size)
    if n_a < int(min_at_risk):
        return 0.0
    t_km = float(_exact_effective_supported_horizon(t, ev, horizon=1.0, g_thr=g_thr))
    if t_km <= 0.0:
        return 0.0
    # Enforce min_at_risk >= 5: largest time <= t_km with at least min_at_risk rows at risk (t >= u)
    t_sorted = np.sort(t)
    t_risk_cap = float(t_sorted[n_a - int(min_at_risk)])
    t_eff = min(t_km, t_risk_cap)
    if t_eff <= 0.0:
        return 0.0
    if t_eff >= 1.0:
        return 1.0
    return float(t_eff)


def _fit_predict_rmst_cond_horizon_dr(
    Zt_arm: np.ndarray,
    t_arm: np.ndarray,
    ev_arm: np.ndarray,
    Zv_all: np.ndarray,
    t_va_all: np.ndarray,
    ev_va_all: np.ndarray,
    arm_mask_va: np.ndarray,
    *,
    Zt_u_all: np.ndarray | None = None,
    t_str_tr_cap: np.ndarray | None = None,
    t_str_va_cap: np.ndarray | None = None,
    g_thr: float = 0.05,
    max_bins: int = 16,
    eta_g: float = 0.03,
    cv_l2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact-jump-time conditional-horizon DR RMST(t_max(X)) & S^+(t_max(X)) on [0, 1] (P0-03).

    Eliminates grouped-time coarsening completely: uses ALL distinct training event and
    censoring jump times via ridge-penalized Kalbfleisch-Prentice discrete-tie cloglog
    hazards (exact KM at beta=0) and exact continuous-time Robins-Rotnitzky censoring-
    martingale EIF. Computes ``t_max_tr`` strictly from training rows even when ``n_va == 0``.
    """
    _ = max_bins
    n_va = int(Zv_all.shape[0])
    n_u_tr = int(Zt_u_all.shape[0]) if Zt_u_all is not None else 0
    t_tr_c = np.clip(np.asarray(t_arm, dtype=np.float64), 0.0, 1.0)
    ev_tr_c = np.where(
        t_tr_c >= 1.0, np.int8(0), np.asarray(ev_arm, dtype=np.int8)
    ).astype(np.int8)
    if t_tr_c.size < 5:
        z0 = np.zeros(n_va, dtype=np.float64)
        z1 = np.ones(n_va, dtype=np.float64)
        return z0, z0, z1, np.where(arm_mask_va, 1.0, 0.0), z0, np.zeros(n_u_tr, dtype=np.float64)

    if Zt_u_all is not None and n_u_tr > 0:
        Z_eval_both = np.vstack((Zv_all, Zt_u_all)) if n_va > 0 else Zt_u_all
    else:
        Z_eval_both = Zv_all

    tau, _, h_va, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm,
        t_tr_c,
        (ev_tr_c == 1) & (t_tr_c < 1.0),
        is_censoring=False,
        Z_eval=Zv_all,
        l2=6.0,
        cv_l2=cv_l2,
    )
    c_times, lc_marg, lc_both, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm,
        t_tr_c,
        (ev_tr_c == 0) & (t_tr_c < 1.0),
        is_censoring=True,
        ev_raw_for_ties=ev_tr_c,
        Z_eval=Z_eval_both,
        l2=6.0,
        cv_l2=cv_l2,
    )
    lc_va = lc_both[:n_va]
    lc_tr = lc_both[n_va:]

    t_pool_cap = _raw_km_supported_horizon(t_tr_c, ev_tr_c, g_thr=g_thr, min_at_risk=5)
    t_sorted_tr = np.sort(t_tr_c)
    t_risk_cap = float(t_sorted_tr[int(t_tr_c.size) - 5])
    cap_va = (
        np.asarray(t_str_va_cap, dtype=np.float64).reshape(-1)
        if t_str_va_cap is not None
        else np.full(n_va, t_pool_cap, dtype=np.float64)
    )
    cap_tr = (
        np.asarray(t_str_tr_cap, dtype=np.float64).reshape(-1)
        if t_str_tr_cap is not None
        else np.full(n_u_tr, t_pool_cap, dtype=np.float64)
    )

    def _compute_row_horizons(lc_mat: np.ndarray, row_caps: np.ndarray) -> np.ndarray:
        m_rows = int(row_caps.size)
        if m_rows == 0:
            return np.zeros(0, dtype=np.float64)
        base_cap = np.minimum(np.clip(row_caps, 0.0, 1.0), t_risk_cap)
        if c_times.size == 0:
            t_out = base_cap.copy()
        else:
            g_marg_after = np.cumprod(1.0 - np.clip(lc_marg, 0.0, 1.0))
            g_after_mat = np.cumprod(1.0 - np.clip(lc_mat, 0.0, 1.0), axis=1)
            fail_mat = (g_marg_after[None, :] < float(g_thr) - 1e-12) | (g_after_mat < float(g_thr) - 1e-12)
            any_fail = np.any(fail_mat, axis=1)
            first_fail = np.argmax(fail_mat, axis=1)
            t_g = np.where(any_fail, c_times[first_fail], 1.0)
            t_out = np.minimum(base_cap, t_g)
        t_out = np.where(t_out <= 0.0, 0.0, np.where(t_out >= 1.0, 1.0, t_out))
        return t_out.astype(np.float64)

    t_max_va = _compute_row_horizons(lc_va, cap_va)
    t_max_tr = _compute_row_horizons(lc_tr, cap_tr)

    if n_va == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return z0, z0, z0, z0, t_max_va, t_max_tr

    t_va_c = np.clip(np.asarray(t_va_all, dtype=np.float64), 0.0, 1.0)
    ev_va_c = np.where(
        t_va_c >= 1.0, np.int8(0), np.asarray(ev_va_all, dtype=np.int8)
    ).astype(np.int8)
    mu_rmst, phi_rmst_all, mu_surv, phi_surv_all = _eval_exact_rr_rmst_and_surv(
        tau, h_va, c_times, lc_va, t_va_c, ev_va_c, t_max_va, eta_g=eta_g
    )
    phi_rmst = np.where(arm_mask_va, phi_rmst_all, 0.0)
    phi_surv = np.where(arm_mask_va, phi_surv_all, 0.0)
    return mu_rmst, phi_rmst, mu_surv, phi_surv, t_max_va, t_max_tr


def _fit_predict_rmst_landmark_dr(
    Zt_arm: np.ndarray,
    t_arm: np.ndarray,
    ev_arm: np.ndarray,
    Zv_all: np.ndarray,
    t_va_all: np.ndarray,
    ev_va_all: np.ndarray,
    arm_mask_va: np.ndarray,
    *,
    t_max: float,
    max_bins: int = 16,
    eta_g: float = 0.03,
    cv_l2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact-jump-time cross-fitted DR RMST(t_max) and landmark survival S^+(t_max) on [0, t_max]."""
    _ = max_bins
    n_va = int(Zv_all.shape[0])
    tm = float(np.clip(t_max, 0.0, 1.0))
    if tm <= 0.0 or n_va == 0 or t_arm.size < 2:
        z0 = np.zeros(n_va, dtype=np.float64)
        z1 = np.ones(n_va, dtype=np.float64)
        return z0, z0, z1, np.where(arm_mask_va, 1.0, 0.0)
    t_tr_c = np.clip(np.asarray(t_arm, dtype=np.float64), 0.0, 1.0)
    ev_tr_c = np.where(t_tr_c >= 1.0, np.int8(0), np.asarray(ev_arm, dtype=np.int8)).astype(np.int8)
    tau, _, h_va, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm, t_tr_c, (ev_tr_c == 1) & (t_tr_c < 1.0), is_censoring=False, Z_eval=Zv_all, l2=6.0, cv_l2=cv_l2
    )
    c_times, _, lc_va, _ = _fit_ridge_cox_cloglog_hazards(
        Zt_arm,
        t_tr_c,
        (ev_tr_c == 0) & (t_tr_c < 1.0),
        is_censoring=True,
        ev_raw_for_ties=ev_tr_c,
        Z_eval=Zv_all,
        l2=6.0,
        cv_l2=cv_l2,
    )
    t_va_c = np.clip(np.asarray(t_va_all, dtype=np.float64), 0.0, 1.0)
    ev_va_c = np.where(t_va_c >= 1.0, np.int8(0), np.asarray(ev_va_all, dtype=np.int8)).astype(np.int8)
    mu_rmst, phi_rmst_all, mu_surv, phi_surv_all = _eval_exact_rr_rmst_and_surv(
        tau, h_va, c_times, lc_va, t_va_c, ev_va_c, np.full(n_va, tm, dtype=np.float64), eta_g=eta_g
    )
    return mu_rmst, np.where(arm_mask_va, phi_rmst_all, 0.0), mu_surv, np.where(arm_mask_va, phi_surv_all, 0.0)


def _has_residual_empty_tail_wall(Zt_s: np.ndarray, is_arm_s: np.ndarray) -> bool:
    """Strictly D_{-k}-only check for an undetected monotone zero-arm tail wall inside S_a^{(k)}."""
    n_s = int(is_arm_s.size)
    d_s = int(Zt_s.shape[1]) if Zt_s.ndim == 2 else 0
    if n_s < 24 or d_s == 0:
        return False
    n_arm = int(np.sum(is_arm_s))
    n_oth = n_s - n_arm
    if n_arm == 0 or n_oth < 16:
        return False
    min_run = max(16, int(math.ceil(0.08 * float(n_s))))
    if n_oth < min_run:
        return False
    fam = float(max(1, 2 * d_s))
    for j in range(d_s):
        col = Zt_s[:, j]
        for sgn in (1.0, -1.0):
            vals = sgn * col
            order = np.argsort(vals, kind="mergesort")
            sorted_arm = is_arm_s[order]
            hits = np.flatnonzero(sorted_arm)
            k_zero = int(hits[0]) if hits.size > 0 else n_s
            if k_zero < min_run or k_zero >= n_s:
                continue
            # Strict tie boundary: never split tied values
            v_sorted = vals[order]
            boundary = float(v_sorted[k_zero])
            while k_zero > 0 and float(v_sorted[k_zero - 1]) >= boundary - 1e-12:
                k_zero -= 1
            if k_zero < min_run:
                continue
            p_bonf = fam * float(hypergeom.sf(k_zero - 1, n_s, n_oth, k_zero))
            if p_bonf < 1e-4:
                return True
    return False


def _inner_oof_propensity(
    Zt: np.ndarray,
    y_bin: np.ndarray,
    *,
    l2: float = 3.0,
) -> np.ndarray:
    """Fast 3-fold strictly internal OOF propensity on D_{-k} for honest RB overlap checks."""
    n_t = len(y_bin)
    n1 = int(np.sum(y_bin > 0.5))
    n0 = n_t - n1
    if n_t < 12 or min(n0, n1) < 3 or Zt.shape[1] == 0:
        return _fit_ridge_logistic(Zt, y_bin, Zt, l2=l2)
    f_in = _swap_symmetric_folds_local((y_bin > 0.5).astype(np.int64), 3, seed=202619)
    e_oof = np.zeros(n_t, dtype=np.float64)
    for kk in np.unique(f_in):
        tr = f_in != kk
        va = f_in == kk
        e_oof[va] = _fit_ridge_logistic(Zt[tr], y_bin[tr], Zt[va], l2=l2)
    return e_oof


def _kl_bernoulli(p: float, q: float) -> float:
    """Binary Kullback-Leibler divergence KL(Bern(p) || Bern(q)) >= 0."""
    p_c = min(max(float(p), 0.0), 1.0)
    q_c = min(max(float(q), 1e-15), 1.0 - 1e-15)
    res = 0.0
    if p_c > 0.0:
        res += p_c * math.log(p_c / q_c)
    if p_c < 1.0:
        res += (1.0 - p_c) * math.log((1.0 - p_c) / (1.0 - q_c))
    return float(max(0.0, res))


def _kl_upper(m: float, n_eff: float, alpha_side: float) -> float:
    """Exact Hoeffding (1963) Chernoff-KL upper bound: sup {q in [m, 1] : KL(m || q) <= log(1/a)/n}.

    Guaranteed Pr(E[W] > _kl_upper(mean(W), n, a)) <= a for ALL n >= 1 and EVERY distribution
    supported on [0, 1] (binary, RMST, continuous, discrete). Reduces identically to exact
    Clopper-Pearson 1 - a^(1/n) at m = 0.
    """
    m_c = min(max(float(m), 0.0), 1.0)
    ne = max(float(n_eff), 1.0)
    a_c = min(max(float(alpha_side), 1e-12), 1.0 - 1e-12)
    if m_c >= 1.0 - 1e-15:
        return 1.0
    rhs = math.log(1.0 / a_c) / ne
    if m_c <= 1e-15:
        return float(min(1.0, max(0.0, 1.0 - math.exp(-rhs))))
    hi = 1.0 - 1e-15
    if _kl_bernoulli(m_c, hi) <= rhs:
        return 1.0
    return float(brentq(lambda q: _kl_bernoulli(m_c, q) - rhs, m_c, hi, xtol=1e-12, rtol=1e-12))


def _kl_lower(m: float, n_eff: float, alpha_side: float) -> float:
    """Exact Hoeffding (1963) Chernoff-KL lower bound: inf {q in [0, m] : KL(m || q) <= log(1/a)/n}."""
    return 1.0 - _kl_upper(1.0 - float(m), n_eff, alpha_side)


def _manski_kl_exact_ci(
    zeta_m_lo: np.ndarray,
    zeta_m_hi: np.ndarray,
    m_ate_lo: float,
    m_ate_hi: float,
    *,
    n: int,
    h_scale: float,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Exact uniform finite-sample >= (1-alpha) Manski scalar & simultaneous CIs (M1d P0-C07).

    Because assumption-free Manski per-row scores satisfy zeta_lo_i in [-H, 0] and
    zeta_hi_i in [0, +H] on EVERY row (binary & RMST), both -zeta_lo_i/H and +zeta_hi_i/H
    lie in [0, 1]. Applying Hoeffding (1963) Chernoff-KL inversion gives:
      - Scalar ATE CI: [-H * u_KL(-L_hat/H, n, alpha), +H * u_KL(U_hat/H, n, alpha)], taking
        the outer envelope with Imbens-Manski SE bounds and clamping ONLY to [-H, +H].
        Since L_CI <= 0 <= U_CI ALWAYS, any theta >= 0 satisfies theta >= L_CI deterministically
        and any theta < 0 satisfies theta <= U_CI deterministically -> exact coverage >= 1 - alpha
        for ALL n >= 1 and ALL bounded distributions on [0, H]!
      - Simultaneous Identified-Set CI: same formula at alpha/2 and z_{1-alpha/2} -> exact
        union-bound coverage Pr([L*, U*] subset [L_set, U_set]) >= 1 - alpha for ALL n >= 1!
    Strictly swap-equivariant, linear in H, and clamped inside [-H, +H].
    """
    h = float(h_scale)
    ne = float(max(int(n), 1))
    a_sc = float(alpha)
    a_sim = 0.5 * float(alpha)
    neg_lo_m = min(max(-float(m_ate_lo) / h, 0.0), 1.0)
    pos_hi_m = min(max(float(m_ate_hi) / h, 0.0), 1.0)

    kl_lo_sc = -h * _kl_upper(neg_lo_m, ne, a_sc)
    kl_hi_sc = +h * _kl_upper(pos_hi_m, ne, a_sc)
    kl_lo_sim = -h * _kl_upper(neg_lo_m, ne, a_sim)
    kl_hi_sim = +h * _kl_upper(pos_hi_m, ne, a_sim)

    se_lo = float(np.std(zeta_m_lo, ddof=1) / math.sqrt(float(n))) if n > 1 else 0.0
    se_hi = float(np.std(zeta_m_hi, ddof=1) / math.sqrt(float(n))) if n > 1 else 0.0
    delta_m = max(0.0, float(m_ate_hi) - float(m_ate_lo))
    c95 = imbens_manski_critical_value(delta_m, se_lo, se_hi, alpha=alpha, scale_h=h)
    z_sim = float(norm.ppf(1.0 - 0.5 * float(alpha)))

    l_cl = float(np.clip(m_ate_lo, -h, h))
    u_cl = float(np.clip(m_ate_hi, -h, h))
    ci_lo = float(max(-h, min(l_cl, kl_lo_sc, l_cl - c95 * se_lo)))
    ci_hi = float(min(h, max(u_cl, kl_hi_sc, u_cl + c95 * se_hi)))
    set_lo = float(max(-h, min(ci_lo, kl_lo_sim, l_cl - z_sim * se_lo)))
    set_hi = float(min(h, max(ci_hi, kl_hi_sim, u_cl + z_sim * se_hi)))
    return ci_lo, ci_hi, set_lo, set_hi


def _sparse_boundary_valid_ci(
    zeta_lo: np.ndarray,
    zeta_hi: np.ndarray,
    *,
    n_eff: float,
    h_scale: float,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Cross-fitted asymptotic Imbens-Manski 95% scalar & simultaneous CIs with KL boundary guard.

    Aligned bit-for-bit with Round 9 M1d Section 2.4 item 4:
      - Anchors strictly around valid post-projection endpoints [l_hat, u_hat] in [-H, +H].
      - Solves exact Imbens-Manski root equation Phi(delta/s_max + c) - Phi(-c) = 1 - alpha
        for scalar ATE CI (alpha_c = 1 - Phi(c)) and uses z_{1-alpha/2} for simultaneous
        identified-set CI (alpha/2 per side).
      - Maps l_hat, u_hat to [0, 1] via (v + H)/(2H), applies Hoeffding-KL boundary bounds
        at empty-arm-safe n_eff >= 1.0, and takes outer envelope with [l_hat - c*se_lo, u_hat + c*se_hi],
        clamped ONLY to deterministic [-H, +H].
    """
    n = int(len(zeta_lo))
    h = float(h_scale)
    ne = max(float(n_eff), 1.0)
    raw_lo = float(np.mean(zeta_lo)) if n > 0 else -h
    raw_hi = float(np.mean(zeta_hi)) if n > 0 else h
    l_hat = float(np.clip(raw_lo, -h, h))
    u_hat = float(np.clip(raw_hi, -h, h))
    se_lo = float(np.std(zeta_lo, ddof=1) / math.sqrt(float(n))) if n > 1 else 0.0
    se_hi = float(np.std(zeta_hi, ddof=1) / math.sqrt(float(n))) if n > 1 else 0.0
    delta_hat = max(0.0, u_hat - l_hat)

    c95 = imbens_manski_critical_value(delta_hat, se_lo, se_hi, alpha=alpha, scale_h=h)
    z_sim = float(norm.ppf(1.0 - 0.5 * float(alpha)))

    l_01 = min(max((l_hat + h) / (2.0 * h), 0.0), 1.0)
    u_01 = min(max((u_hat + h) / (2.0 * h), 0.0), 1.0)

    def _pair_ci(c_use: float, a_side: float) -> tuple[float, float]:
        kl_lo = 2.0 * h * _kl_lower(l_01, ne, a_side) - h
        kl_hi = 2.0 * h * _kl_upper(u_01, ne, a_side) - h
        lo_c = float(max(-h, min(l_hat, kl_lo, l_hat - c_use * se_lo)))
        hi_c = float(min(h, max(u_hat, kl_hi, u_hat + c_use * se_hi)))
        return lo_c, hi_c

    alpha_c = float(np.clip(norm.sf(c95), 0.5 * float(alpha), float(alpha)))
    ci_lo, ci_hi = _pair_ci(c95, alpha_c)
    set_lo, set_hi = _pair_ci(z_sim, 0.5 * float(alpha))
    set_lo = min(set_lo, ci_lo)
    set_hi = max(set_hi, ci_hi)
    return ci_lo, ci_hi, set_lo, set_hi


def imbens_manski_critical_value(
    delta: float,
    se_lo: float,
    se_hi: float,
    *,
    alpha: float = 0.05,
    scale_h: float = 1.0,
) -> float:
    """Exact Imbens-Manski (2004) / Stoye (2009) critical value (Audit #2b P2-01B dimensionless normalization)."""
    z_one = float(norm.ppf(1.0 - float(alpha)))
    z_two = float(norm.ppf(1.0 - 0.5 * float(alpha)))
    sc = float(scale_h) if (math.isfinite(scale_h) and float(scale_h) > 0.0) else 1.0
    se_max = max(float(se_lo), float(se_hi))
    d_val = max(float(delta), 0.0) if math.isfinite(delta) else 0.0
    if not math.isfinite(se_max) or se_max <= 0.0:
        return z_two if d_val <= 1e-12 * sc else z_one
    se_norm = se_max / sc
    d_norm = d_val / sc
    if se_norm <= 1e-12:
        return z_two if d_norm <= 1e-12 else z_one
    if d_norm <= 1e-12:
        return z_two
    ratio = d_norm / se_norm
    if ratio >= 35.0:
        return z_one
    target = 1.0 - float(alpha)

    def f(c: float) -> float:
        return float(norm.cdf(ratio + c) - norm.cdf(-c) - target)

    lo_b = z_one - 1e-9
    hi_b = z_two + 1e-6
    if f(lo_b) >= 0.0:
        return z_one
    if f(hi_b) <= 0.0:
        return z_two
    return float(np.clip(brentq(f, lo_b, hi_b, xtol=1e-12, rtol=1e-12), z_one, z_two))


def _manski_per_row_scores(
    outcome_type: str,
    a_int: np.ndarray,
    y_raw: np.ndarray,
    t_norm_ctx: np.ndarray | None,
    ev_ctx: np.ndarray | None,
    horizon: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (m0_lo_i, m0_hi_i, m1_lo_i, m1_hi_i, y_lo_norm, y_hi_norm, scale_h)."""
    if outcome_type == "rmst":
        assert horizon is not None and t_norm_ctx is not None and ev_ctx is not None
        h = float(horizon)
        t_c = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
        ev = np.asarray(ev_ctx, dtype=np.int8)
        known = (ev == 1) | (t_c >= 1.0)
        y_lo = t_c
        y_hi = np.where(known, t_c, 1.0)
    else:
        h = 1.0
        y_c = np.clip(np.asarray(y_raw, dtype=np.float64), 0.0, 1.0)
        y_lo = y_c
        y_hi = y_c
    is0 = a_int == 0
    is1 = a_int == 1
    m0_lo_i = np.where(is0, y_lo, 0.0) * h
    m0_hi_i = np.where(is0, y_hi, 1.0) * h
    m1_lo_i = np.where(is1, y_lo, 0.0) * h
    m1_hi_i = np.where(is1, y_hi, 1.0) * h
    return m0_lo_i, m0_hi_i, m1_lo_i, m1_hi_i, y_lo, y_hi, h


def _compute_noncircular_case_ua_leaf_caps(
    u_tr: np.ndarray,
    u_va: np.ndarray,
    is_arm_u: np.ndarray,
    t_u_tr: np.ndarray,
    ev_u_tr: np.ndarray,
    e_u_tr_oof: np.ndarray,
    leaves_fold: Sequence[tuple[np.ndarray, np.ndarray]] | None,
    *,
    g_thr: float = 0.05,
    eta_b: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, float, float, float | None]:
    """Non-circular M1f P1-D06 / M1j P1-D09 Step 2a/2b raw training leaf horizons & fallback assignment.

    Returns ``(cap_tr, cap_va, t_fb, t_pool, min_elig_t_raw)`` where ``t_fb == t_pool`` if
    ``min_elig_t_raw is None`` else ``min(t_pool, min_elig_t_raw)`` identically.
    """
    n_u_tr = int(np.sum(u_tr))
    n_u_va = int(np.sum(u_va))
    t_pool = _raw_km_supported_horizon(
        t_u_tr[is_arm_u], ev_u_tr[is_arm_u], g_thr=g_thr, min_at_risk=5
    )
    if not leaves_fold:
        return (
            np.full(n_u_tr, t_pool, dtype=np.float64),
            np.full(n_u_va, t_pool, dtype=np.float64),
            t_pool,
            t_pool,
            None,
        )

    elig_raw: list[tuple[np.ndarray, np.ndarray, float]] = []
    inelig_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for w_tr_full, w_va_full in leaves_fold:
        w_tr_u = np.asarray(w_tr_full, dtype=bool).reshape(-1)[u_tr]
        w_va_u = np.asarray(w_va_full, dtype=bool).reshape(-1)[u_va]
        in_l_arm = w_tr_u & is_arm_u
        n_l_arm = int(np.sum(in_l_arm))
        if n_l_arm >= 10:
            ess_l, _, _ = _within_arm_ess_and_leverage(
                1.0 / np.maximum(np.clip(e_u_tr_oof[in_l_arm], eta_b, 1.0 - eta_b), eta_b)
            )
            if ess_l >= 8.0:
                t_raw_l = _raw_km_supported_horizon(
                    t_u_tr[in_l_arm], ev_u_tr[in_l_arm], g_thr=g_thr, min_at_risk=5
                )
                elig_raw.append((w_tr_u, w_va_u, t_raw_l))
                continue
        inelig_masks.append((w_tr_u, w_va_u))

    min_elig_t_raw: float | None = min(tr_h for _, _, tr_h in elig_raw) if elig_raw else None
    t_fb = min(t_pool, min_elig_t_raw) if min_elig_t_raw is not None else t_pool

    def _assign(n_rows: int, is_tr: bool) -> np.ndarray:
        caps = np.full(n_rows, np.inf, dtype=np.float64)
        covered_elig = np.zeros(n_rows, dtype=bool)
        for w_tr_u, w_va_u, t_raw_l in elig_raw:
            m = w_tr_u if is_tr else w_va_u
            caps = np.where(m, np.minimum(caps, t_raw_l), caps)
            covered_elig |= m
        hits_inelig = np.zeros(n_rows, dtype=bool)
        for w_tr_u, w_va_u in inelig_masks:
            hits_inelig |= w_tr_u if is_tr else w_va_u
        need_fb = (~covered_elig) | hits_inelig
        caps = np.where(need_fb, np.minimum(caps, t_fb), caps)
        return np.where(np.isfinite(caps), caps, t_fb)

    return _assign(n_u_tr, True), _assign(n_u_va, False), t_fb, t_pool, min_elig_t_raw


def _fit_fista_block_enet_logistic(
    X: np.ndarray,
    s_y: np.ndarray,
    lam1_col: np.ndarray,
    lam2: float,
    *,
    max_iter: int = 200,
) -> tuple[float, np.ndarray]:
    """Exact sign-flip & col-perm symmetric FISTA solver for block-weighted Elastic-Net logistic.

    Minimizes (1/n) sum log(1 + exp(-s_i (b0 + X_i beta))) + sum_j lam1_j |beta_j| + 0.5 lam2 ||beta||_2^2.
    Under s_y -> -s_y returns (-b0, -beta) up to machine precision (~1e-16), and is strictly invariant
    to arbitrary column permutations.
    """
    n, d = X.shape
    p_bar = float(np.clip(0.5 * (float(np.mean(s_y)) + 1.0), 1e-4, 1.0 - 1e-4))
    b0 = math.log(p_bar / (1.0 - p_bar))
    beta = np.zeros(d, dtype=np.float64)
    if d == 0 or n < 4:
        return b0, beta
    gram = (X.T @ X) / float(n) if d <= n else (X @ X.T) / float(n)
    s_max = float(np.max(np.linalg.eigvalsh(gram))) if gram.size > 0 else 1.0
    L = 0.25 * (max(s_max, 0.0) + 1.0) + float(lam2)
    step = 1.0 / max(L, 1e-8)
    y_b0 = b0
    y_beta = beta.copy()
    t_f = 1.0
    inv_n = 1.0 / float(n)
    thr = step * lam1_col
    for _ in range(max_iter):
        eta = X @ y_beta + y_b0
        g_eta = (-s_y * expit(np.clip(-s_y * eta, -30.0, 30.0))) * inv_n
        g_b0 = float(np.sum(g_eta))
        g_beta = X.T @ g_eta + float(lam2) * y_beta
        b0_new = y_b0 - step * g_b0
        u = y_beta - step * g_beta
        beta_new = np.sign(u) * np.maximum(np.abs(u) - thr, 0.0)
        diff = abs(b0_new - b0) + float(np.max(np.abs(beta_new - beta)))
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        mom = (t_f - 1.0) / t_next
        y_b0 = b0_new + mom * (b0_new - b0)
        y_beta = beta_new + mom * (beta_new - beta)
        b0, beta, t_f = b0_new, beta_new, t_next
        if diff < 1e-7:
            break
    return float(b0), beta


def _prep_r11_rmst_sparse_confounder_blocks(
    fold_x_blocks: Mapping[
        int,
        tuple[np.ndarray, np.ndarray, Mapping[str, slice] | Sequence[tuple[str, int, int]] | None],
    ],
    folds_use: np.ndarray,
    a_int: np.ndarray,
    fp0: Mapping[int, tuple[np.ndarray, np.ndarray]],
    fp1: Mapping[int, tuple[np.ndarray, np.ndarray]],
) -> dict[int, tuple[np.ndarray, np.ndarray, dict[str, slice]]]:
    """Strictly D_{-k}-local, swap-antisymmetric, col-perm-invariant RMST confounder & wall extractor (R11-06).

    For high-dimensional multimodal studies (d > 24), replaces unsupervised SVD over noisy sparse
    blocks with a minimax block-dimension-scaled L1/Elastic-Net inner-3-fold OOF propensity logit
    (lambda_b proportional to sqrt(log(2 * d_b))) plus the swap-antisymmetric cross-arm wall
    indicator (u0 - u1). For low-dimensional studies (d <= 24), preserves all covariates and
    appends the cross-arm wall indicator when active.
    """
    out: dict[int, tuple[np.ndarray, np.ndarray, dict[str, slice]]] = {}
    for ki, (X_tr_raw, X_va_raw, bs_raw) in fold_x_blocks.items():
        tr_idx = np.flatnonzero(folds_use != ki)
        va_idx = np.flatnonzero(folds_use == ki)
        n_tr = int(tr_idx.size)
        n_va = int(va_idx.size)
        X_tr = np.asarray(X_tr_raw, dtype=np.float64)
        X_va = np.asarray(X_va_raw, dtype=np.float64)
        if X_tr.ndim != 2 or X_tr.shape[0] != n_tr or n_tr < 16:
            out[ki] = (
                np.zeros((n_tr, 0), dtype=np.float64),
                np.zeros((n_va, 0), dtype=np.float64),
                {},
            )
            continue

        # Swap-antisymmetric wall indicator strictly from D_{-k} fold partitions: u0 - u1 -> -(u0 - u1) under A <-> 1-A
        w_tr = np.zeros(n_tr, dtype=np.float64)
        w_va = np.zeros(n_va, dtype=np.float64)
        if ki in fp0 and ki in fp1:
            u0t, u0v = fp0[ki]
            u1t, u1v = fp1[ki]
            if len(u0t) == n_tr and len(u1t) == n_tr and len(u0v) == n_va and len(u1v) == n_va:
                w_tr = np.asarray(u0t, dtype=bool).astype(np.float64) - np.asarray(u1t, dtype=bool).astype(np.float64)
                w_va = np.asarray(u0v, dtype=bool).astype(np.float64) - np.asarray(u1v, dtype=bool).astype(np.float64)
        w_active = float(np.std(w_tr)) > 1e-6 and min(int(np.sum(w_tr != 0.0)), int(np.sum(w_tr == 0.0))) >= 12

        if X_tr.shape[1] <= 24:
            # Low-dimensional regime: retain full covariate matrix + optional wall indicator
            if w_active:
                Mt = np.column_stack([X_tr, w_tr]) if X_tr.shape[1] > 0 else w_tr[:, None]
                Mv = np.column_stack([X_va, w_va]) if X_va.shape[1] > 0 else w_va[:, None]
            else:
                Mt, Mv = X_tr, X_va
            out[ki] = (Mt, Mv, {"r11_lowd": slice(0, Mt.shape[1])} if Mt.shape[1] > 0 else {})
            continue

        # Normalize block slices into sorted (name, start, end)
        blk_list: list[tuple[str, int, int]] = []
        if isinstance(bs_raw, Mapping):
            for nm_b, sl_b in sorted(bs_raw.items(), key=lambda kv: str(kv[0])):
                st_b = 0 if sl_b.start is None else int(sl_b.start)
                en_b = int(X_tr.shape[1]) if sl_b.stop is None else int(sl_b.stop)
                if en_b > st_b:
                    blk_list.append((str(nm_b), st_b, en_b))
        elif bs_raw is not None:
            for nm_b, st_b, en_b in sorted(bs_raw, key=lambda t: str(t[0])):
                if int(en_b) > int(st_b):
                    blk_list.append((str(nm_b), int(st_b), int(en_b)))
        if not blk_list:
            blk_list = [("all", 0, int(X_tr.shape[1]))]

        a_tr = a_int[tr_idx]
        if min(int(np.sum(a_tr == 0)), int(np.sum(a_tr == 1))) < 6:
            Mt = w_tr[:, None] if w_active else np.zeros((n_tr, 0), dtype=np.float64)
            Mv = w_va[:, None] if w_active else np.zeros((n_va, 0), dtype=np.float64)
            out[ki] = (Mt, Mv, {"r11_wall": slice(0, Mt.shape[1])} if Mt.shape[1] > 0 else {})
            continue

        Zts_l: list[np.ndarray] = []
        Zvs_l: list[np.ndarray] = []
        ws_l: list[np.ndarray] = []
        for _, st_b, en_b in blk_list:
            Xb_t = X_tr[:, st_b:en_b]
            Xb_v = X_va[:, st_b:en_b]
            fin_t = np.isfinite(Xb_t)
            cnt_f = np.sum(fin_t, axis=0)
            ok_c = cnt_f >= 2
            if not np.any(ok_c):
                continue
            Xb_t_ok = Xb_t[:, ok_c]
            Xb_v_ok = Xb_v[:, ok_c]
            fin_ok = fin_t[:, ok_c]
            mu_b = np.sum(np.where(fin_ok, Xb_t_ok, 0.0), axis=0) / np.maximum(cnt_f[ok_c], 1)
            zt_c = np.where(fin_ok, Xb_t_ok - mu_b[None, :], 0.0)
            sd_b = np.sqrt(np.mean(zt_c * zt_c, axis=0))
            g_b = np.isfinite(sd_b) & (sd_b > 1e-8)
            if not np.any(g_b):
                continue
            zt_u = np.clip(zt_c[:, g_b] / sd_b[g_b][None, :], -5.0, 5.0)
            zv_u = np.clip(
                np.where(np.isfinite(Xb_v_ok[:, g_b]), Xb_v_ok[:, g_b] - mu_b[g_b][None, :], 0.0) / sd_b[g_b][None, :],
                -5.0,
                5.0,
            )
            m2 = np.mean(zt_u, axis=0)
            s2 = np.std(zt_u, axis=0)
            g2 = s2 > 1e-8
            if not np.any(g2):
                continue
            zt_f = (zt_u[:, g2] - m2[g2][None, :]) / s2[g2][None, :]
            zv_f = (zv_u[:, g2] - m2[g2][None, :]) / s2[g2][None, :]
            db = int(zt_f.shape[1])
            wb = math.sqrt(math.log(2.0 * float(db)))
            Zts_l.append(zt_f)
            Zvs_l.append(zv_f)
            ws_l.append(np.full(db, wb, dtype=np.float64))

        if not Zts_l:
            Mt = w_tr[:, None] if w_active else np.zeros((n_tr, 0), dtype=np.float64)
            Mv = w_va[:, None] if w_active else np.zeros((n_va, 0), dtype=np.float64)
            out[ki] = (Mt, Mv, {"r11_wall": slice(0, Mt.shape[1])} if Mt.shape[1] > 0 else {})
            continue

        Zt = np.hstack(Zts_l)
        Zv = np.hstack(Zvs_l)
        w_all = np.concatenate(ws_l)
        w_all = w_all / max(float(np.mean(w_all)), 1e-12)

        s_a = 2.0 * (a_tr == 1).astype(np.float64) - 1.0
        ac = s_a - float(np.mean(s_a))
        an = float(np.linalg.norm(ac))
        ca = np.abs(Zt.T @ ac) / max(an * math.sqrt(float(n_tr)), 1e-12)
        score_s = ca / w_all
        if Zt.shape[1] > 128:
            sc_r = np.round(score_s, 10)
            thr_c = float(np.sort(sc_r)[::-1][127])
            sel = np.flatnonzero(sc_r >= thr_c)
            if sel.size > 160:
                sel = np.flatnonzero(sc_r > thr_c)
                if sel.size == 0:
                    sel = np.arange(min(128, Zt.shape[1]), dtype=np.int64)
        else:
            sel = np.arange(Zt.shape[1], dtype=np.int64)
        Zts, Zvs, ws = Zt[:, sel], Zv[:, sel], w_all[sel]

        in3 = _swap_symmetric_folds_local(a_tr, 3, seed=53)
        base_l = 1.0 / math.sqrt(float(max(n_tr, 16)))
        lam_grid = (1.5 * base_l, 0.85 * base_l, 0.45 * base_l, 0.24 * base_l, 0.13 * base_l)
        best_lam = lam_grid[0]
        best_ll = float("inf")
        best_oof = np.zeros(n_tr, dtype=np.float64)
        for lam0 in lam_grid:
            oof_p = np.zeros(n_tr, dtype=np.float64)
            for m in range(3):
                tm = in3 != m
                vm = in3 == m
                if not np.any(tm) or not np.any(vm):
                    continue
                b0_m, bt_m = _fit_fista_block_enet_logistic(Zts[tm], s_a[tm], lam0 * ws, 0.02 * lam0)
                oof_p[vm] = np.clip(Zts[vm] @ bt_m + b0_m, -12.0, 12.0)
            ll = float(np.mean(np.logaddexp(0.0, -s_a * oof_p)))
            if ll < best_ll - 1e-10:
                best_ll = ll
                best_lam = lam0
                best_oof = oof_p
        b0_f, bt_f = _fit_fista_block_enet_logistic(Zts, s_a, best_lam * ws, 0.02 * best_lam)
        va_logit = np.clip(Zvs @ bt_f + b0_f, -12.0, 12.0) if n_va > 0 else np.zeros(0, dtype=np.float64)

        cols_t: list[np.ndarray] = []
        cols_v: list[np.ndarray] = []
        if float(np.std(best_oof)) > 1e-6:
            cols_t.append(best_oof)
            cols_v.append(va_logit)
        if w_active:
            cols_t.append(w_tr)
            cols_v.append(w_va)
        if cols_t:
            Mt = np.column_stack(cols_t)
            Mv = np.column_stack(cols_v) if n_va > 0 else np.zeros((0, len(cols_t)), dtype=np.float64)
            out[ki] = (Mt, Mv, {"r11_fista": slice(0, Mt.shape[1])})
        else:
            out[ki] = (np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_va, 0), dtype=np.float64), {})
    return out


def _fold_local_arm_scores(
    arm_val: int,
    folds: np.ndarray,
    fold_part: Mapping[int, tuple[np.ndarray, np.ndarray]],
    a_int: np.ndarray,
    y_lo_norm: np.ndarray,
    y_hi_norm: np.ndarray,
    t_norm_ctx: np.ndarray | None,
    ev_ctx: np.ndarray | None,
    X_ctx: np.ndarray | None,
    *,
    outcome_type: str,
    is_global_fail: bool,
    positivity_failed: bool,
    withdrawal_leaves: Mapping[int, Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    eta_b: float = 0.03,
    h_scale: float = 1.0,
    block_slices: Mapping[str, slice] | Sequence[tuple[str, int, int]] | None = None,
    fold_x_blocks: Mapping[
        int,
        tuple[np.ndarray, np.ndarray, Mapping[str, slice] | Sequence[tuple[str, int, int]] | None],
    ] | None = None,
    cv_l2: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    bool,
    bool,
    float,
    np.ndarray,
    dict[int, bool],
    dict[int, dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Strictly D_{-k}-only fold-local S_a^{(k)} / U_a^{(k)} DR scores (M1j P1-D06 / P1-D09 / P1-06).

    Zero full-context gate leakage and zero validation-fold contact in partitioning, local
    support checks, demotion, or estimator choice. All 14 keys of ``fold_tr_metrics`` are
    strictly measurable w.r.t. D_{-k} (independent of validation subset sizes or values).
    """
    n = len(a_int)
    xi_s = np.zeros(n, dtype=np.float64)
    xi_u_lo = np.zeros(n, dtype=np.float64)
    xi_u_gap = np.zeros(n, dtype=np.float64)
    # Conservative Case U-B scores on U_a (and pure Manski when S_a demoted)
    xi_ub_lo = np.zeros(n, dtype=np.float64)
    xi_ub_hi = np.zeros(n, dtype=np.float64)
    ctx_sup_mask = np.zeros(n, dtype=bool)
    ctx_targ_w = np.zeros(n, dtype=np.float64)
    ctx_row_t_max = np.zeros(n, dtype=np.float64)
    ctx_row_hclass = np.zeros(n, dtype=np.int64)
    fold_demoted: dict[int, bool] = {}
    fold_tr_metrics: dict[int, dict[str, Any]] = {}

    used_s_any = False
    used_ua_any = False
    h_sc = float(h_scale)

    uniq_f = np.unique(folds)
    for k in uniq_f:
        ki = int(k)
        tr_idx = np.flatnonzero(folds != k)
        va_idx = np.flatnonzero(folds == k)
        if va_idx.size == 0:
            continue

        def _prep_sub(sub_tr_m: np.ndarray, sub_va_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if fold_x_blocks is not None and ki in fold_x_blocks:
                X_tr_f, X_va_f, bs_f = fold_x_blocks[ki]
                return _prep_fold_x_from_pair(X_tr_f[sub_tr_m], X_va_f[sub_va_m], block_slices=bs_f)
            return _prep_fold_x(X_ctx, tr_idx[sub_tr_m], va_idx[sub_va_m], block_slices=block_slices)

        # Independent D_{-k} global arm support check (strictly separate from local S_a^{(k)} validity!)
        a_tr_all = a_int[tr_idx]
        is_arm_tr_all = a_tr_all == arm_val
        n_arm_tr_all = int(np.sum(is_arm_tr_all))
        n_oth_tr_all = int(tr_idx.size - n_arm_tr_all)
        global_arm_fail_k = bool(is_global_fail or n_arm_tr_all < 10 or n_oth_tr_all < 5)
        if (not global_arm_fail_k) and outcome_type == "rmst":
            assert t_norm_ctx is not None and ev_ctx is not None
            t_all_a = np.clip(t_norm_ctx[tr_idx[is_arm_tr_all]], 0.0, 1.0)
            ev_all_a = ev_ctx[tr_idx[is_arm_tr_all]]
            has_c_all = bool(np.any((ev_all_a == 0) & (t_all_a < 1.0)))
            g_all_a = float(_exact_km_censor_survival_at(t_all_a, ev_all_a, 1.0))
            n_rk_all = int(np.sum(t_all_a >= 1.0))
            if has_c_all and (g_all_a < 0.05 or n_rk_all < 5):
                global_arm_fail_k = True

        if is_global_fail or ki not in fold_part:
            u_tr = np.ones(tr_idx.size, dtype=bool)
            u_va = np.ones(va_idx.size, dtype=bool)
        else:
            u_tr_raw, u_va_raw = fold_part[ki]
            u_tr = np.asarray(u_tr_raw, dtype=bool).copy()
            u_va = np.asarray(u_va_raw, dtype=bool).copy()

        # 1. Evaluate S_a^{(k)} strictly on tr_idx[~u_tr] -> va_idx[~u_va] (ZERO D_k contact!)
        s_tr_m = ~u_tr
        s_va_m = ~u_va
        s_tr_idx = tr_idx[s_tr_m]
        s_va_idx = va_idx[s_va_m]
        s_local_ok = False
        m_n_sup_tr = int(np.sum(a_int[s_tr_idx] == arm_val)) if s_tr_idx.size > 0 else 0
        m_ess_rb_tr = 0.0
        m_f_ext_tr = 1.0
        m_km_g_h_tr: float | None = 0.0 if outcome_type == "rmst" else None
        m_has_censoring_tr: bool | None = False if outcome_type == "rmst" else None
        m_n_at_risk_h_tr: int | None = 0 if outcome_type == "rmst" else None
        m_has_res_wall_tr = True
        if outcome_type == "rmst" and m_n_sup_tr > 0:
            assert t_norm_ctx is not None and ev_ctx is not None
            _is_arm_s0 = a_int[s_tr_idx] == arm_val
            _t_a_s0 = np.clip(t_norm_ctx[s_tr_idx[_is_arm_s0]], 0.0, 1.0)
            _ev_a_s0 = ev_ctx[s_tr_idx[_is_arm_s0]]
            _has_c0 = bool(np.any((_ev_a_s0 == 0) & (_t_a_s0 < 1.0)))
            _g_s0 = float(_exact_km_censor_survival_at(_t_a_s0, _ev_a_s0, 1.0))
            _n_rk0 = int(np.sum(_t_a_s0 >= 1.0))
            m_has_censoring_tr = _has_c0
            m_n_at_risk_h_tr = _n_rk0
            m_km_g_h_tr = _g_s0 if _has_c0 else 1.0
        elif outcome_type == "rmst":
            m_km_g_h_tr = 1.0
        if (not is_global_fail) and s_tr_idx.size >= 16:
            a_s_tr = a_int[s_tr_idx]
            is_arm_s = a_s_tr == arm_val
            n_arm_s = int(np.sum(is_arm_s))
            n_oth_s = int(s_tr_idx.size - n_arm_s)
            m_n_sup_tr = n_arm_s
            if n_arm_s >= 10 and n_oth_s >= 5:
                rmst_s_ok = True
                if outcome_type == "rmst":
                    assert m_has_censoring_tr is not None and m_n_at_risk_h_tr is not None and m_km_g_h_tr is not None
                    if m_has_censoring_tr and (m_km_g_h_tr < 0.05 or m_n_at_risk_h_tr < 5):
                        rmst_s_ok = False
                # Always compute genuine D_{-k} overlap & residual-wall measurements (never clobbered!)
                Zt_s, Zv_s = _prep_sub(s_tr_m, s_va_m)
                y_p_tr = is_arm_s.astype(np.float64)
                e_s_tr_oof = np.clip(_inner_oof_propensity(Zt_s, y_p_tr, l2=3.0), 1e-4, 1.0 - 1e-4)
                p_arm_s = float(np.mean(is_arm_s))
                rb_ratio_s = float(1.0 / max(p_arm_s * float(np.mean(1.0 / e_s_tr_oof)), 1e-12))
                f_ext_s = float(np.mean(e_s_tr_oof < 0.05))
                has_res_wall = _has_residual_empty_tail_wall(Zt_s, is_arm_s)
                m_ess_rb_tr = rb_ratio_s
                m_f_ext_tr = f_ext_s
                m_has_res_wall_tr = bool(has_res_wall)
                # Exact 14-key reconstructible training eligibility (zero mutation of measured ess_rb_tr!)
                s_local_ok = bool(
                    rmst_s_ok
                    and rb_ratio_s >= 0.35
                    and (float(n_arm_s) * rb_ratio_s) >= 8.0
                    and f_ext_s < 0.05
                    and (not has_res_wall)
                )
                if s_local_ok:
                    used_s_any = True
                    if s_va_idx.size > 0:
                        e_s_va = np.clip(_fit_ridge_logistic(Zt_s, y_p_tr, Zv_s, l2=3.0, cv_l2=cv_l2), eta_b, 1.0 - eta_b)
                        Zt_arm = Zt_s[is_arm_s]
                        a_s_va = a_int[s_va_idx]
                        if outcome_type == "binary":
                            mu_va = _fit_ridge_logistic(Zt_arm, y_lo_norm[s_tr_idx[is_arm_s]], Zv_s, l2=3.0, cv_l2=cv_l2)
                            y_eff_va = np.where(a_s_va == arm_val, y_lo_norm[s_va_idx], 0.0)
                        elif outcome_type == "rmst":
                            assert t_norm_ctx is not None and ev_ctx is not None
                            mu_va, y_eff_va = _fit_predict_rmst_fold_dr(
                                Zt_arm,
                                t_norm_ctx[s_tr_idx[is_arm_s]],
                                ev_ctx[s_tr_idx[is_arm_s]],
                                Zv_s,
                                t_norm_ctx[s_va_idx],
                                ev_ctx[s_va_idx],
                                a_s_va == arm_val,
                                eta_g=0.03,
                                cv_l2=cv_l2,
                            )
                            mu_va = np.clip(mu_va, 0.0, 1.0)
                        else:
                            mu_va = _fit_ridge_regression(Zt_arm, y_lo_norm[s_tr_idx[is_arm_s]], Zv_s, l2=5.0)
                            y_eff_va = np.where(a_s_va == arm_val, y_lo_norm[s_va_idx], 0.0)
                        ind_va = (a_s_va == arm_val).astype(np.float64)
                        w_s_va = ind_va / np.maximum(e_s_va, eta_b)
                        xi_s_va = mu_va + w_s_va * (y_eff_va - mu_va)
                        xi_s[s_va_idx] = xi_s_va
                        xi_ub_lo[s_va_idx] = xi_s_va
                        xi_ub_hi[s_va_idx] = xi_s_va
                        ctx_sup_mask[s_va_idx] = True
                        ctx_targ_w[s_va_idx] = np.where(a_s_va == arm_val, w_s_va, 0.0)
                        ctx_row_t_max[s_va_idx] = h_sc
                        ctx_row_hclass[s_va_idx] = 2

        if not s_local_ok:
            # Strictly D_{-k}-only demotion: S_a^{(k)} -> empty conservatively on fold k
            u_tr = np.ones(tr_idx.size, dtype=bool)
            u_va = np.ones(va_idx.size, dtype=bool)
            fold_demoted[ki] = True
        else:
            fold_demoted[ki] = False

        # 2. Evaluate U_a^{(k)} training eligibility strictly on tr_idx[u_tr] BEFORE inspecting u_va_idx! (P1-06)
        u_tr_idx = tr_idx[u_tr]
        u_va_idx = va_idx[u_va]
        m_n_unsup_arm_tr = int(np.sum(a_int[u_tr_idx] == arm_val)) if u_tr_idx.size > 0 else 0
        m_ess_unsup_tr: float | None = None
        m_t_pool_tr: float | None = None
        m_min_elig_tr: float | None = None
        m_t_fb_tr: float | None = None
        m_min_t_max_tr: float | None = None
        m_all_full_demoted_tr = False
        m_case_ua_eligible_tr = False

        fold_tr_metrics[ki] = {
            "n_sup_tr": int(m_n_sup_tr),
            "ess_rb_tr": float(m_ess_rb_tr),
            "f_ext_tr": float(m_f_ext_tr),
            "km_g_h_tr": None if m_km_g_h_tr is None else float(m_km_g_h_tr),
            "has_censoring_tr": m_has_censoring_tr,
            "n_at_risk_h_tr": m_n_at_risk_h_tr,
            "has_residual_wall_tr": bool(m_has_res_wall_tr),
            "global_arm_failed_tr": bool(global_arm_fail_k),
            "n_unsup_arm_tr": int(m_n_unsup_arm_tr),
            "ess_unsup_tr": None,
            "t_pool_tr": None,
            "min_elig_t_raw_tr": None,
            "t_fb_tr": None,
            "min_t_max_tr": None,
            "all_full_demoted_tr": False,
            "case_ua_eligible_tr": False,
        }

        # Precompute exact Case U-B fallback whenever u_va_idx is non-empty
        in_a_va = a_int[u_va_idx] == arm_val if u_va_idx.size > 0 else np.zeros(0, dtype=bool)
        if u_va_idx.size > 0:
            ub_lo_v = np.where(in_a_va, y_lo_norm[u_va_idx], 0.0)
            ub_hi_v = np.where(in_a_va, y_hi_norm[u_va_idx], 1.0)
            xi_ub_lo[u_va_idx] = ub_lo_v
            xi_ub_hi[u_va_idx] = ub_hi_v
        else:
            ub_lo_v = np.zeros(0, dtype=np.float64)
            ub_hi_v = np.zeros(0, dtype=np.float64)

        ua_ok = False
        # M1j P1-D09 Stage-1 global-demotion precedence: fold_demoted[ki] == True routes directly to Case U-B!
        if (
            outcome_type == "rmst"
            and (not positivity_failed)
            and (not is_global_fail)
            and (not fold_demoted[ki])
            and u_tr_idx.size >= 16
        ):
            assert t_norm_ctx is not None and ev_ctx is not None
            a_u_tr = a_int[u_tr_idx]
            is_arm_u = a_u_tr == arm_val
            n_arm_u = int(np.sum(is_arm_u))
            n_oth_u = int(u_tr_idx.size - n_arm_u)
            # Step 1 (M1f P1-D06 / P1-06): Overall training eligibility computed independently of u_va_idx!
            if n_arm_u >= 10 and n_oth_u >= 5:
                Zt_u, Zv_u = _prep_sub(u_tr, u_va)
                y_pu_tr = is_arm_u.astype(np.float64)
                e_u_tr_oof = np.clip(_inner_oof_propensity(Zt_u, y_pu_tr, l2=3.0), eta_b, 1.0 - eta_b)
                ess_u, _, _ = _within_arm_ess_and_leverage(1.0 / np.maximum(e_u_tr_oof[is_arm_u], eta_b))
                m_ess_unsup_tr = float(ess_u)
                fold_tr_metrics[ki]["ess_unsup_tr"] = m_ess_unsup_tr
                if ess_u >= 8.0:
                    m_case_ua_eligible_tr = True
                    fold_tr_metrics[ki]["case_ua_eligible_tr"] = True
                    # Steps 2a & 2b (M1f P1-D06 / M1j P1-D09): Raw training leaf horizons BEFORE fallback
                    t_u_tr_all = np.clip(t_norm_ctx[u_tr_idx], 0.0, 1.0)
                    ev_u_tr_all = ev_ctx[u_tr_idx]
                    leaves_k = withdrawal_leaves.get(ki) if withdrawal_leaves is not None else None
                    t_str_tr_cap, t_str_va_cap, t_fb_k, t_pool_k, min_elig_k = _compute_noncircular_case_ua_leaf_caps(
                        u_tr,
                        u_va,
                        is_arm_u,
                        t_u_tr_all,
                        ev_u_tr_all,
                        e_u_tr_oof,
                        leaves_k,
                        g_thr=0.05,
                        eta_b=eta_b,
                    )
                    m_t_pool_tr = float(t_pool_k * h_sc)
                    m_min_elig_tr = None if min_elig_k is None else float(min_elig_k * h_sc)
                    m_t_fb_tr = float(t_fb_k * h_sc)
                    fold_tr_metrics[ki]["t_pool_tr"] = m_t_pool_tr
                    fold_tr_metrics[ki]["min_elig_t_raw_tr"] = m_min_elig_tr
                    fold_tr_metrics[ki]["t_fb_tr"] = m_t_fb_tr
                    t_u_arm_tr = t_u_tr_all[is_arm_u]
                    ev_u_arm_tr = ev_u_tr_all[is_arm_u]
                    Zt_u_arm = Zt_u[is_arm_u]
                    (
                        mu_rmst_va,
                        phi_rmst_va,
                        mu_surv_va,
                        phi_surv_va,
                        t_max_va,
                        t_max_tr,
                    ) = _fit_predict_rmst_cond_horizon_dr(
                        Zt_u_arm,
                        t_u_arm_tr,
                        ev_u_arm_tr,
                        Zv_u,
                        t_norm_ctx[u_va_idx] if u_va_idx.size > 0 else np.zeros(0, dtype=np.float64),
                        ev_ctx[u_va_idx] if u_va_idx.size > 0 else np.zeros(0, dtype=np.int8),
                        in_a_va,
                        Zt_u_all=Zt_u,
                        t_str_tr_cap=t_str_tr_cap,
                        t_str_va_cap=t_str_va_cap,
                        g_thr=0.05,
                        eta_g=0.03,
                        cv_l2=cv_l2,
                    )
                    m_min_t_max_tr = float(np.min(t_max_tr) * h_sc) if t_max_tr.size > 0 else 0.0
                    fold_tr_metrics[ki]["min_t_max_tr"] = m_min_t_max_tr
                    # Step 2c (M1f P1-D06): Training-only fold-level all-full demotion checked ONCE AFTER fallback
                    all_full_tr = bool(t_max_tr.size > 0 and float(np.min(t_max_tr)) >= 1.0)
                    fold_tr_metrics[ki]["all_full_demoted_tr"] = all_full_tr
                    if u_va_idx.size == 0:
                        if all_full_tr:
                            used_s_any = True
                        ua_ok = True
                    else:
                        e_u_va = np.clip(_fit_ridge_logistic(Zt_u, y_pu_tr, Zv_u, l2=3.0, cv_l2=cv_l2), eta_b, 1.0 - eta_b)
                        ind_u_va = in_a_va.astype(np.float64)
                        w_inv = ind_u_va / np.maximum(e_u_va, eta_b)
                        if all_full_tr:
                            mu_full_va, y_full_va = _fit_predict_rmst_fold_dr(
                                Zt_u_arm,
                                t_u_arm_tr,
                                ev_u_arm_tr,
                                Zv_u,
                                t_norm_ctx[u_va_idx],
                                ev_ctx[u_va_idx],
                                in_a_va,
                                eta_g=0.03,
                                cv_l2=cv_l2,
                            )
                            mu_full_va = np.clip(mu_full_va, 0.0, 1.0)
                            xi_full_va = mu_full_va + w_inv * (y_full_va - mu_full_va)
                            xi_s[u_va_idx] = xi_full_va
                            xi_ub_lo[u_va_idx] = xi_full_va
                            xi_ub_hi[u_va_idx] = xi_full_va
                            ctx_sup_mask[u_va_idx] = True
                            ctx_targ_w[u_va_idx] = np.where(in_a_va, w_inv, 0.0)
                            ctx_row_t_max[u_va_idx] = h_sc
                            ctx_row_hclass[u_va_idx] = 2
                            used_s_any = True
                            ua_ok = True
                        else:
                            # Exhaustive validation row-level dispatch (M1f P1-D06 / M1j P1-D09):
                            #   class 0: t_i* <= 1e-12 -> Case U-B row score
                            #   class 2: t_i* >= 1 - 1e-12 -> point-identified full-horizon DR-RMST, zero gap
                            #   class 1: interior -> DR-RMST(t_i*) + (1 - t_i*) * right-continuous DR-Surv^+(t_i*)
                            dr_lo_v = mu_rmst_va + w_inv * (phi_rmst_va - mu_rmst_va)
                            dr_gap_v = (1.0 - t_max_va) * (mu_surv_va + w_inv * (phi_surv_va - mu_surv_va))
                            is_zero_h = t_max_va <= 0.0
                            is_full_h = t_max_va >= 1.0
                            lo_v = np.where(is_zero_h, ub_lo_v, dr_lo_v)
                            gap_v = np.where(
                                is_zero_h,
                                ub_hi_v - ub_lo_v,
                                np.where(is_full_h, 0.0, dr_gap_v),
                            )
                            xi_u_lo[u_va_idx] = lo_v
                            xi_u_gap[u_va_idx] = gap_v
                            ctx_row_t_max[u_va_idx] = np.clip(t_max_va, 0.0, 1.0) * h_sc
                            ctx_row_hclass[u_va_idx] = np.where(is_zero_h, 0, np.where(is_full_h, 2, 1)).astype(np.int64)
                            used_ua_any = True
                            ua_ok = True

        if u_va_idx.size > 0 and (not ua_ok):
            xi_u_lo[u_va_idx] = ub_lo_v
            xi_u_gap[u_va_idx] = ub_hi_v - ub_lo_v
            ctx_row_t_max[u_va_idx] = 0.0
            ctx_row_hclass[u_va_idx] = 0

    xi_lo = xi_s + xi_u_lo
    xi_hi = xi_s + xi_u_lo + xi_u_gap
    sup_mass = float(np.mean(ctx_sup_mask)) if n > 0 else 0.0
    # Exact primary-weight-reconstructible n_eff_a (M1j P1-D09 §2.5 item 3.5):
    if not np.any(ctx_sup_mask):
        n_eff_arm = float(max(n, 1))
    else:
        w_sup_a = ctx_targ_w[ctx_sup_mask & (a_int == arm_val)]
        if w_sup_a.size > 0 and float(np.sum(w_sup_a)) > 1e-12:
            ess_targ_a, _, _ = _within_arm_ess_and_leverage(w_sup_a)
            n_eff_arm = max(1.0, min(float(max(n, 1)), float(ess_targ_a)))
        else:
            n_eff_arm = 1.0
    return (
        xi_lo,
        xi_hi,
        xi_ub_lo,
        xi_ub_hi,
        sup_mass,
        used_s_any,
        used_ua_any,
        n_eff_arm,
        ctx_sup_mask,
        fold_demoted,
        fold_tr_metrics,
        ctx_targ_w,
        ctx_row_t_max,
        ctx_row_hclass,
    )


def compute_stratified_identification_bounds(
    *,
    outcome_type: str,
    a_int: np.ndarray,
    y_raw: np.ndarray,
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
    horizon: float | None = None,
    X_ctx: np.ndarray | None = None,
    unsupported_mask_arm0: np.ndarray | None = None,
    unsupported_mask_arm1: np.ndarray | None = None,
    fold_partitions_arm0: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    fold_partitions_arm1: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    withdrawal_leaf_partitions_arm0: Mapping[int, Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    withdrawal_leaf_partitions_arm1: Mapping[int, Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
    wall_detected_arm0: bool | None = None,
    wall_detected_arm1: bool | None = None,
    abstention_reasons: Sequence[str] = (),
    positivity_failed: bool = False,
    seed: int = 0,
    folds: np.ndarray | None = None,
    fold_split_seed_effective: int | None = None,
    block_slices: Mapping[str, slice] | Sequence[tuple[str, int, int]] | None = None,
    fold_x_blocks: Mapping[
        int,
        tuple[np.ndarray, np.ndarray, Mapping[str, slice] | Sequence[tuple[str, int, int]] | None],
    ] | None = None,
    require_explicit_fold_partitions: bool = False,
    use_cv_l2: bool = False,
    use_r11_cross_arm_wall_strat: bool = False,
) -> dict[str, Any]:
    """Compute fold-local covariate-stratified identification bounds + valid population CIs.

    Enforces P0-08 (NEVER clamps population CIs inside random empirical Manski envelope;
    clamps ONLY to deterministic domain [-H, +H]), P0-09 (strictly fold-local partitions,
    non-negative IPW gap safeguard, symmetric Case U-B fallback on crossover with NO
    zero-width collapse), and exact swap / horizon / batch invariances.
    """
    n = int(len(a_int))
    is_global_fail = any(str(r) in GLOBAL_ATE_ABSTENTION_REASONS for r in abstention_reasons)

    n0 = int(np.sum(a_int == 0))
    n1 = int(np.sum(a_int == 1))
    n_min_a = min(n0, n1)
    eff_split_seed = int(fold_split_seed_effective) if fold_split_seed_effective is not None else int(seed) + 17
    if folds is not None and len(folds) == n and np.unique(folds).size >= 1:
        folds_use = np.asarray(folds, dtype=np.int64)
    elif n_min_a >= 2 and n >= 4:
        k_def = 5 if n_min_a >= 20 else (3 if n_min_a >= 10 else 2)
        folds_use = _swap_symmetric_folds_local(a_int, k_def, seed=eff_split_seed)
    else:
        folds_use = np.zeros(n, dtype=np.int64)

    def _build_fold_part(
        explicit_fp: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
        static_u: np.ndarray | None,
    ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        if is_global_fail:
            u_all = np.ones(n, dtype=bool)
            return {
                int(k): (np.ones(int(np.sum(folds_use != k)), dtype=bool), np.ones(int(np.sum(folds_use == k)), dtype=bool))
                for k in np.unique(folds_use)
            }, u_all
        if explicit_fp is not None:
            fp_out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            u_va_comb = np.zeros(n, dtype=bool)
            for k in np.unique(folds_use):
                ki = int(k)
                tr_i = np.flatnonzero(folds_use != k)
                va_i = np.flatnonzero(folds_use == k)
                if ki in explicit_fp:
                    ut, uv = explicit_fp[ki]
                    ut_b = np.asarray(ut, dtype=bool).reshape(-1)
                    uv_b = np.asarray(uv, dtype=bool).reshape(-1)
                    if ut_b.size == tr_i.size and uv_b.size == va_i.size:
                        fp_out[ki] = (ut_b, uv_b)
                        u_va_comb[va_i] = uv_b
                        continue
                fp_out[ki] = (np.ones(tr_i.size, dtype=bool), np.ones(va_i.size, dtype=bool))
                u_va_comb[va_i] = True
            return fp_out, u_va_comb
        if require_explicit_fold_partitions:
            raise ValueError(
                "Authoritative Round 9 Regime B/C bounds require explicit D_{-k}-local fold_partitions "
                "(static full-context mask slicing is forbidden; Audit #2a P0-02)."
            )
        u_arr = np.ones(n, dtype=bool) if static_u is None else np.asarray(static_u, dtype=bool).reshape(-1).copy()
        fp_s = {
            int(k): (u_arr[folds_use != k].copy(), u_arr[folds_use == k].copy())
            for k in np.unique(folds_use)
        }
        return fp_s, u_arr

    fp0, u0_comb = _build_fold_part(fold_partitions_arm0, unsupported_mask_arm0)
    fp1, u1_comb = _build_fold_part(fold_partitions_arm1, unsupported_mask_arm1)
    # Note: wall_detected_arm0/wall_detected_arm1 are intentionally NOT fed into fold demotion
    # (M1c P0-R06a: zero full-context gate leakage into fold-local D_{-k} partitions!).
    _ = (wall_detected_arm0, wall_detected_arm1)

    if outcome_type == "continuous":
        # Continuous unbounded outcome: NEVER fabricate assumption-free Manski bounds!
        s_both = (~u0_comb) & (~u1_comb)
        ov_mass = float(np.mean(s_both)) if n > 0 else 0.0
        ov_ate: float | None = None
        ov_se: float | None = None
        if (
            (not is_global_fail)
            and ov_mass >= 0.20
            and int(np.sum(s_both & (a_int == 0))) >= 10
            and int(np.sum(s_both & (a_int == 1))) >= 10
            and np.unique(folds_use).size >= 2
        ):
            fp_ov = {
                int(k): (~s_both[folds_use != k], ~s_both[folds_use == k])
                for k in np.unique(folds_use)
            }
            z_dummy = np.zeros(n, dtype=np.float64)
            xi0_lo, _, _, _, sm0, ok0, _, _, _, _, _, _, _, _ = _fold_local_arm_scores(
                0, folds_use, fp_ov, a_int, y_raw, z_dummy, None, None, X_ctx,
                outcome_type="continuous", is_global_fail=False, positivity_failed=True,
                block_slices=block_slices, cv_l2=bool(use_cv_l2),
            )
            xi1_lo, _, _, _, sm1, ok1, _, _, _, _, _, _, _, _ = _fold_local_arm_scores(
                1, folds_use, fp_ov, a_int, y_raw, z_dummy, None, None, X_ctx,
                outcome_type="continuous", is_global_fail=False, positivity_failed=True,
                block_slices=block_slices, cv_l2=bool(use_cv_l2),
            )
            if ok0 and ok1 and sm0 > 0.0 and sm1 > 0.0:
                diff_ov = xi1_lo[s_both] - xi0_lo[s_both]
                if diff_ov.size >= 10 and np.all(np.isfinite(diff_ov)):
                    ov_ate = float(np.mean(diff_ov))
                    ov_se = float(np.std(diff_ov, ddof=1) / math.sqrt(float(diff_ov.size)))
        cont_regime = "A" if is_global_fail else "B"
        sup0_c = (~u0_comb) if not is_global_fail else np.zeros(n, dtype=bool)
        sup1_c = (~u1_comb) if not is_global_fail else np.zeros(n, dtype=bool)
        uniq_f_c = sorted(int(kv) for kv in np.unique(folds_use)) if n > 0 else [0]
        f_cnts_c = [
            [int(np.sum(sup0_c[folds_use == kf])), int(np.sum(sup1_c[folds_use == kf]))]
            for kf in uniq_f_c
        ]
        f_dem_c = [
            [bool(f_cnts_c[idx_f][0] == 0), bool(f_cnts_c[idx_f][1] == 0)]
            for idx_f in range(len(uniq_f_c))
        ]
        return {
            "regime": cont_regime,
            "n_folds_effective": int(len(uniq_f_c)),
            "fold_split_seed_effective": int(eff_split_seed),
            "method": "continuous_domain_unknown_to_estimator_withheld",
            "certified_assumption_free": False,
            "manski_ate_bound": None,
            "manski_ate_ci_bound": None,
            "ate_bound_low": None,
            "ate_bound_high": None,
            "stratified_ate_bound": None,
            "stratified_ate_ci_bound": None,
            "identified_set_ci_bound": None,
            "pre_fallback_ate_bound": None,
            "pre_fallback_arm0_bound": None,
            "pre_fallback_arm1_bound": None,
            "tier1_ub_ate_bound": None,
            "ctx_arm0_score_lo": None,
            "ctx_arm0_score_hi": None,
            "ctx_arm1_score_lo": None,
            "ctx_arm1_score_hi": None,
            "ctx_tier1_ub_arm0_score_lo": None,
            "ctx_tier1_ub_arm0_score_hi": None,
            "ctx_tier1_ub_arm1_score_lo": None,
            "ctx_tier1_ub_arm1_score_hi": None,
            "ctx_targ_weights_arm0": None,
            "ctx_targ_weights_arm1": None,
            "ctx_row_t_max_arm0": None,
            "ctx_row_t_max_arm1": None,
            "ctx_row_horizon_class_arm0": None,
            "ctx_row_horizon_class_arm1": None,
            "supported_mass_arm0": float(np.mean(sup0_c)) if n > 0 else 0.0,
            "supported_mass_arm1": float(np.mean(sup1_c)) if n > 0 else 0.0,
            "ctx_supported_mask_arm0": sup0_c.tolist(),
            "ctx_supported_mask_arm1": sup1_c.tolist(),
            "ctx_fold_ids": folds_use.astype(int).tolist(),
            "fold_arm_supported_counts": f_cnts_c,
            "fold_demoted_arms": f_dem_c,
            "fold_arm_tr_support_metrics": None,
            "crossover_fallback": False,
            "degenerate_fallback": False,
            "bound_width_stratified": None,
            "bound_width_ci": None,
            "bound_width_manski": None,
            "width_reduction_vs_manski": None,
            "stratified_assumptions": None,
            "overlap_population_mass": ov_mass,
            "overlap_ate_estimate": ov_ate,
            "overlap_ate_se": ov_se,
            "assumption_disclosure": (
                "Continuous outcome without estimator-supplied domain bounds: finite assumption-free "
                "identification bounds cannot be constructed without known outcome range limits."
            ),
        }

    # Bounded outcomes: binary ([0, 1]) or RMST ([0, H])
    m0_lo_i, m0_hi_i, m1_lo_i, m1_hi_i, y_lo_norm, y_hi_norm, h_scale = _manski_per_row_scores(
        outcome_type, a_int, y_raw, t_norm_ctx, ev_ctx, horizon
    )
    zeta_m_lo = m1_lo_i - m0_hi_i
    zeta_m_hi = m1_hi_i - m0_lo_i
    m_ate_lo = float(np.mean(zeta_m_lo)) if n > 0 else -h_scale
    m_ate_hi = float(np.mean(zeta_m_hi)) if n > 0 else h_scale
    manski_width = max(0.0, m_ate_hi - m_ate_lo)

    m0_lo_h = float(np.clip(float(np.mean(m0_lo_i)) / h_scale, 0.0, 1.0)) if n > 0 else 0.0
    m0_hi_h = float(np.clip(float(np.mean(m0_hi_i)) / h_scale, 0.0, 1.0)) if n > 0 else 1.0
    m1_lo_h = float(np.clip(float(np.mean(m1_lo_i)) / h_scale, 0.0, 1.0)) if n > 0 else 0.0
    m1_hi_h = float(np.clip(float(np.mean(m1_hi_i)) / h_scale, 0.0, 1.0)) if n > 0 else 1.0

    # Exact uniform finite-sample >= 0.95 Chernoff-KL 95% CI for population Manski (M1d P0-C07)
    manski_ci_lo, manski_ci_hi, manski_set_lo, manski_set_hi = _manski_kl_exact_ci(
        zeta_m_lo,
        zeta_m_hi,
        m_ate_lo,
        m_ate_hi,
        n=n,
        h_scale=h_scale,
        alpha=0.05,
    )

    # Fold-local stratified scores (or exact Manski on global abstention / degenerate folds)
    regime_lbl = (
        "A"
        if is_global_fail
        else ("C" if (outcome_type == "rmst" and not positivity_failed) else "B")
    )
    uniq_f_list = sorted(int(kv) for kv in np.unique(folds_use)) if n > 0 else [0]
    default_fail_met = {
        "n_sup_tr": 0,
        "ess_rb_tr": 0.0,
        "f_ext_tr": 1.0,
        "km_g_h_tr": 0.0 if outcome_type == "rmst" else None,
        "has_residual_wall_tr": True,
        "global_arm_failed_tr": True,
        "n_unsup_arm_tr": 0,
        "ess_unsup_tr": None,
        "t_pool_tr": None,
        "min_elig_t_raw_tr": None,
        "t_fb_tr": None,
        "min_t_max_tr": None,
        "all_full_demoted_tr": False,
        "case_ua_eligible_tr": False,
    }
    if is_global_fail or np.unique(folds_use).size < 2:
        arm_lo = {0: m0_lo_i, 1: m1_lo_i}
        arm_hi = {0: m0_hi_i, 1: m1_hi_i}
        arm_ub_lo = {0: m0_lo_i, 1: m1_lo_i}
        arm_ub_hi = {0: m0_hi_i, 1: m1_hi_i}
        ctx_sup = {0: np.zeros(n, dtype=bool), 1: np.zeros(n, dtype=bool)}
        ctx_tw = {0: np.zeros(n, dtype=np.float64), 1: np.zeros(n, dtype=np.float64)}
        ctx_tmax = {0: np.zeros(n, dtype=np.float64), 1: np.zeros(n, dtype=np.float64)}
        ctx_hcls = {0: np.zeros(n, dtype=np.int64), 1: np.zeros(n, dtype=np.int64)}
        f_dem = {0: {kf: True for kf in uniq_f_list}, 1: {kf: True for kf in uniq_f_list}}
        f_met = {
            0: {kf: dict(default_fail_met) for kf in uniq_f_list},
            1: {kf: dict(default_fail_met) for kf in uniq_f_list},
        }
        sup_mass = {0: 0.0, 1: 0.0}
        used_s = {0: False, 1: False}
        used_ua = {0: False, 1: False}
        n_eff_strat = float(max(n, 1))
    else:
        fxb_eff = fold_x_blocks
        if (
            use_r11_cross_arm_wall_strat
            and outcome_type == "rmst"
            and (not positivity_failed)
            and fold_x_blocks is not None
        ):
            fxb_eff = _prep_r11_rmst_sparse_confounder_blocks(fold_x_blocks, folds_use, a_int, fp0, fp1)
        a0_lo, a0_hi, a0_ub_lo, a0_ub_hi, sm0, us0, ua0, ne0, cm0, fd0, fm0, tw0, tm0, hc0 = _fold_local_arm_scores(
            0, folds_use, fp0, a_int, y_lo_norm, y_hi_norm, t_norm_ctx, ev_ctx, X_ctx,
            outcome_type=outcome_type, is_global_fail=False, positivity_failed=positivity_failed,
            withdrawal_leaves=withdrawal_leaf_partitions_arm0, h_scale=h_scale,
            block_slices=block_slices, fold_x_blocks=fxb_eff, cv_l2=bool(use_cv_l2),
        )
        a1_lo, a1_hi, a1_ub_lo, a1_ub_hi, sm1, us1, ua1, ne1, cm1, fd1, fm1, tw1, tm1, hc1 = _fold_local_arm_scores(
            1, folds_use, fp1, a_int, y_lo_norm, y_hi_norm, t_norm_ctx, ev_ctx, X_ctx,
            outcome_type=outcome_type, is_global_fail=False, positivity_failed=positivity_failed,
            withdrawal_leaves=withdrawal_leaf_partitions_arm1, h_scale=h_scale,
            block_slices=block_slices, fold_x_blocks=fxb_eff, cv_l2=bool(use_cv_l2),
        )
        arm_lo = {0: a0_lo * h_scale, 1: a1_lo * h_scale}
        arm_hi = {0: a0_hi * h_scale, 1: a1_hi * h_scale}
        arm_ub_lo = {0: a0_ub_lo * h_scale, 1: a1_ub_lo * h_scale}
        arm_ub_hi = {0: a0_ub_hi * h_scale, 1: a1_ub_hi * h_scale}
        ctx_sup = {0: cm0, 1: cm1}
        ctx_tw = {0: tw0, 1: tw1}
        ctx_tmax = {0: tm0, 1: tm1}
        ctx_hcls = {0: hc0, 1: hc1}
        f_dem = {0: fd0, 1: fd1}
        f_met = {0: fm0, 1: fm1}
        sup_mass = {0: sm0, 1: sm1}
        used_s = {0: us0, 1: us1}
        used_ua = {0: ua0, 1: ua1}
        ne0_s = max(float(ne0), 1.0)
        ne1_s = max(float(ne1), 1.0)
        # Empty-arm-safe n_eff = min(n_eff_0, n_eff_1) >= 1.0 (aligned bit-for-bit with M1j #874)
        n_eff_strat = max(1.0, min(float(max(n, 1)), min(ne0_s, ne1_s)))

    fold_arm_supported_counts = [
        [int(np.sum(ctx_sup[0][folds_use == kf])), int(np.sum(ctx_sup[1][folds_use == kf]))]
        for kf in uniq_f_list
    ]
    fold_demoted_arms = [
        [
            bool(f_dem[0].get(kf, True) and fold_arm_supported_counts[idx_f][0] == 0),
            bool(f_dem[1].get(kf, True) and fold_arm_supported_counts[idx_f][1] == 0),
        ]
        for idx_f, kf in enumerate(uniq_f_list)
    ]
    fold_arm_tr_support_metrics = (
        None
        if is_global_fail
        else [
            [
                dict(f_met[0].get(kf, default_fail_met)),
                dict(f_met[1].get(kf, default_fail_met)),
            ]
            for kf in uniq_f_list
        ]
    )

    stage0_arm_lo = {0: arm_lo[0].copy(), 1: arm_lo[1].copy()}
    stage0_arm_hi = {0: arm_hi[0].copy(), 1: arm_hi[1].copy()}
    zeta_lo = arm_lo[1] - arm_hi[0]
    zeta_hi = arm_hi[1] - arm_lo[0]
    raw_lo = float(np.mean(zeta_lo)) if (n > 0 and np.all(np.isfinite(zeta_lo))) else 0.0
    raw_hi = float(np.mean(zeta_hi)) if (n > 0 and np.all(np.isfinite(zeta_hi))) else 0.0

    # M1h P1-D09: Stage-0 primary pre-clamping score authentication & exact fallback reconstruction
    pre_fallback_ate_bound: list[float] | None = None
    pre_fallback_arm0_bound: list[float] | None = None
    pre_fallback_arm1_bound: list[float] | None = None
    tier1_ub_ate_bound: list[float] | None = None
    ctx_arm0_score_lo_out: list[float] | None = None
    ctx_arm0_score_hi_out: list[float] | None = None
    ctx_arm1_score_lo_out: list[float] | None = None
    ctx_arm1_score_hi_out: list[float] | None = None
    ctx_t1_a0_lo_out: list[float] | None = None
    ctx_t1_a0_hi_out: list[float] | None = None
    ctx_t1_a1_lo_out: list[float] | None = None
    ctx_t1_a1_hi_out: list[float] | None = None
    crossover_fallback = False
    degenerate_fallback = False

    if not is_global_fail:
        ctx_arm0_score_lo_out = stage0_arm_lo[0].tolist()
        ctx_arm0_score_hi_out = stage0_arm_hi[0].tolist()
        ctx_arm1_score_lo_out = stage0_arm_lo[1].tolist()
        ctx_arm1_score_hi_out = stage0_arm_hi[1].tolist()
        l_raw_c = float(np.clip(raw_lo, -h_scale, h_scale))
        u_raw_c = float(np.clip(raw_hi, -h_scale, h_scale))
        a0_l_c = float(np.clip(float(np.mean(stage0_arm_lo[0])), 0.0, h_scale)) if (n > 0 and np.all(np.isfinite(stage0_arm_lo[0]))) else 0.0
        a0_u_c = float(np.clip(float(np.mean(stage0_arm_hi[0])), 0.0, h_scale)) if (n > 0 and np.all(np.isfinite(stage0_arm_hi[0]))) else 0.0
        a1_l_c = float(np.clip(float(np.mean(stage0_arm_lo[1])), 0.0, h_scale)) if (n > 0 and np.all(np.isfinite(stage0_arm_lo[1]))) else 0.0
        a1_u_c = float(np.clip(float(np.mean(stage0_arm_hi[1])), 0.0, h_scale)) if (n > 0 and np.all(np.isfinite(stage0_arm_hi[1]))) else 0.0
        pre_fallback_ate_bound = [l_raw_c, u_raw_c]
        pre_fallback_arm0_bound = [a0_l_c, a0_u_c]
        pre_fallback_arm1_bound = [a1_l_c, a1_u_c]

        eps_h = 1e-12 * h_scale
        zero_unsup = bool(n > 0 and bool(np.all(ctx_sup[0])) and bool(np.all(ctx_sup[1])))
        raw_bad = bool((u_raw_c <= l_raw_c + eps_h) or (a0_u_c < a0_l_c) or (a1_u_c < a1_l_c))

        crossover_fallback = bool((regime_lbl == "C") and (not zero_unsup) and raw_bad)
        l_ub_c = 0.0
        u_ub_c = 0.0
        if crossover_fallback:
            zeta_lo = arm_ub_lo[1] - arm_ub_hi[0]
            zeta_hi = arm_ub_hi[1] - arm_ub_lo[0]
            raw_lo = float(np.mean(zeta_lo)) if (n > 0 and np.all(np.isfinite(zeta_lo))) else 0.0
            raw_hi = float(np.mean(zeta_hi)) if (n > 0 and np.all(np.isfinite(zeta_hi))) else 0.0
            l_ub_c = float(np.clip(raw_lo, -h_scale, h_scale))
            u_ub_c = float(np.clip(raw_hi, -h_scale, h_scale))
            tier1_ub_ate_bound = [l_ub_c, u_ub_c]
            ctx_t1_a0_lo_out = arm_ub_lo[0].tolist()
            ctx_t1_a0_hi_out = arm_ub_hi[0].tolist()
            ctx_t1_a1_lo_out = arm_ub_lo[1].tolist()
            ctx_t1_a1_hi_out = arm_ub_hi[1].tolist()
            arm_lo = arm_ub_lo
            arm_hi = arm_ub_hi
            used_ua = {0: False, 1: False}

        degenerate_fallback = bool(
            zero_unsup
            or (crossover_fallback and (u_ub_c <= l_ub_c + eps_h))
            or ((regime_lbl == "B") and raw_bad)
        )
        if degenerate_fallback:
            # Tier-2 terminal conservative full-cohort Manski fallback (guaranteed width >= H > 0!)
            if min(n0, n1) >= 1 and m_ate_hi > m_ate_lo + eps_h:
                zeta_lo = zeta_m_lo
                zeta_hi = zeta_m_hi
                raw_lo = m_ate_lo
                raw_hi = m_ate_hi
                arm_lo = {0: m0_lo_i, 1: m1_lo_i}
                arm_hi = {0: m0_hi_i, 1: m1_hi_i}
            else:
                zeta_lo = np.full(max(n, 1), -h_scale, dtype=np.float64)
                zeta_hi = np.full(max(n, 1), +h_scale, dtype=np.float64)
                raw_lo = -h_scale
                raw_hi = +h_scale
                arm_lo = {
                    0: np.zeros(max(n, 1), dtype=np.float64),
                    1: np.zeros(max(n, 1), dtype=np.float64),
                }
                arm_hi = {
                    0: np.full(max(n, 1), h_scale, dtype=np.float64),
                    1: np.full(max(n, 1), h_scale, dtype=np.float64),
                }
            used_s = {0: False, 1: False}
            used_ua = {0: False, 1: False}
            n_eff_strat = float(max(n, 1))
    else:
        if min(n0, n1) < 1 or m_ate_hi <= m_ate_lo + 1e-12 * h_scale:
            m_ate_lo, m_ate_hi = -h_scale, +h_scale
            manski_width = 2.0 * h_scale
            manski_ci_lo, manski_ci_hi = -h_scale, +h_scale
            manski_set_lo, manski_set_hi = -h_scale, +h_scale
        raw_lo, raw_hi = m_ate_lo, m_ate_hi

    # Clamp plug-in stratified endpoints ONLY to deterministic domain [-H, +H]
    l_hat = float(np.clip(raw_lo, -h_scale, h_scale))
    u_hat = float(np.clip(raw_hi, -h_scale, h_scale))

    # Per-arm bounds clamped to deterministic [0, H]
    r0_lo = float(np.clip(float(np.mean(arm_lo[0])), 0.0, h_scale)) if n > 0 else 0.0
    r0_hi = float(np.clip(float(np.mean(arm_hi[0])), 0.0, h_scale)) if n > 0 else h_scale
    r1_lo = float(np.clip(float(np.mean(arm_lo[1])), 0.0, h_scale)) if n > 0 else 0.0
    r1_hi = float(np.clip(float(np.mean(arm_hi[1])), 0.0, h_scale)) if n > 0 else h_scale
    if r0_lo > r0_hi:
        r0_lo, r0_hi = float(np.mean(m0_lo_i)), float(np.mean(m0_hi_i))
    if r1_lo > r1_hi:
        r1_lo, r1_hi = float(np.mean(m1_lo_i)), float(np.mean(m1_hi_i))

    # Valid sparse-boundary-safe Imbens-Manski 95% CI + simultaneous identified-set 95% CI (M1i P1-D09)
    any_strat = bool(used_s[0] or used_s[1] or used_ua[0] or used_ua[1])
    if is_global_fail or degenerate_fallback:
        if degenerate_fallback and (min(n0, n1) < 1 or m_ate_hi <= m_ate_lo + 1e-12 * h_scale):
            ci_lo, ci_hi = -h_scale, +h_scale
            set_ci_lo, set_ci_hi = -h_scale, +h_scale
        else:
            ci_lo, ci_hi = manski_ci_lo, manski_ci_hi
            set_ci_lo, set_ci_hi = manski_set_lo, manski_set_hi
    else:
        ci_lo, ci_hi, set_ci_lo, set_ci_hi = _sparse_boundary_valid_ci(
            zeta_lo,
            zeta_hi,
            n_eff=n_eff_strat,
            h_scale=h_scale,
            alpha=0.05,
        )

    width_strat = max(0.0, u_hat - l_hat)
    width_ci = max(0.0, ci_hi - ci_lo)
    width_red = ((manski_width - width_strat) / max(manski_width, 1e-12)) if manski_width > 1e-12 * h_scale else 0.0

    # Regime A vs Regimes B/C output contract (M1g §2.5 / P1-D09)
    is_pure_regime_a = bool(is_global_fail)

    if is_pure_regime_a:
        method = "assumption_free_manski_global_infeasible"
        assumptions = None
    elif not any_strat:
        method = f"assumption_free_manski_{outcome_type}"
        assumptions = None
    elif regime_lbl == "C":
        method = "fold_local_covariate_stratified_rmst_bounds_regime_c"
        assumptions = (
            "regime_c: conditional_exchangeability_on_S_union_U_and_independent_censoring_on_S_and_pre_wall_U_"
            "zero_post_wall_survival_or_censoring_assumptions_on_U"
        )
    else:
        method = "fold_local_covariate_stratified_positivity_bounds_regime_b"
        assumptions = (
            "regime_b: conditional_exchangeability_on_supported_complement_S_only_"
            "zero_exchangeability_or_outcome_extrapolation_on_U"
        )

    out: dict[str, Any] = {
        "regime": regime_lbl,
        "n_folds_effective": int(len(uniq_f_list)),
        "fold_split_seed_effective": int(eff_split_seed),
        "method": method,
        "certified_assumption_free": not any_strat,
        "manski_ate_bound": [m_ate_lo, m_ate_hi],
        "manski_ate_ci_bound": [manski_ci_lo, manski_ci_hi],
        "ate_bound_low": m_ate_lo if is_pure_regime_a else l_hat,
        "ate_bound_high": m_ate_hi if is_pure_regime_a else u_hat,
        "stratified_ate_bound": None if is_pure_regime_a else [l_hat, u_hat],
        "stratified_ate_ci_bound": None if is_pure_regime_a else [ci_lo, ci_hi],
        "identified_set_ci_bound": [set_ci_lo, set_ci_hi],
        "pre_fallback_ate_bound": pre_fallback_ate_bound,
        "pre_fallback_arm0_bound": pre_fallback_arm0_bound,
        "pre_fallback_arm1_bound": pre_fallback_arm1_bound,
        "tier1_ub_ate_bound": tier1_ub_ate_bound,
        "ctx_arm0_score_lo": ctx_arm0_score_lo_out,
        "ctx_arm0_score_hi": ctx_arm0_score_hi_out,
        "ctx_arm1_score_lo": ctx_arm1_score_lo_out,
        "ctx_arm1_score_hi": ctx_arm1_score_hi_out,
        "ctx_tier1_ub_arm0_score_lo": ctx_t1_a0_lo_out,
        "ctx_tier1_ub_arm0_score_hi": ctx_t1_a0_hi_out,
        "ctx_tier1_ub_arm1_score_lo": ctx_t1_a1_lo_out,
        "ctx_tier1_ub_arm1_score_hi": ctx_t1_a1_hi_out,
        "ctx_targ_weights_arm0": None if is_pure_regime_a else ctx_tw[0].tolist(),
        "ctx_targ_weights_arm1": None if is_pure_regime_a else ctx_tw[1].tolist(),
        "ctx_row_t_max_arm0": ctx_tmax[0].tolist() if (regime_lbl == "C" and not is_pure_regime_a) else None,
        "ctx_row_t_max_arm1": ctx_tmax[1].tolist() if (regime_lbl == "C" and not is_pure_regime_a) else None,
        "ctx_row_horizon_class_arm0": ctx_hcls[0].astype(int).tolist() if (regime_lbl == "C" and not is_pure_regime_a) else None,
        "ctx_row_horizon_class_arm1": ctx_hcls[1].astype(int).tolist() if (regime_lbl == "C" and not is_pure_regime_a) else None,
        "supported_mass_arm0": float(np.mean(ctx_sup[0])) if n > 0 else 0.0,
        "supported_mass_arm1": float(np.mean(ctx_sup[1])) if n > 0 else 0.0,
        "ctx_supported_mask_arm0": ctx_sup[0].tolist(),
        "ctx_supported_mask_arm1": ctx_sup[1].tolist(),
        "ctx_fold_ids": folds_use.astype(int).tolist(),
        "fold_arm_supported_counts": fold_arm_supported_counts,
        "fold_demoted_arms": fold_demoted_arms,
        "fold_arm_tr_support_metrics": fold_arm_tr_support_metrics,
        "crossover_fallback": bool(crossover_fallback),
        "degenerate_fallback": bool(degenerate_fallback),
        "bound_width_stratified": None if is_pure_regime_a else width_strat,
        "bound_width_ci": float(manski_ci_hi - manski_ci_lo) if is_pure_regime_a else width_ci,
        "bound_width_manski": manski_width,
        "width_reduction_vs_manski": None if is_pure_regime_a else float(width_red),
        "overlap_ate_estimate": None,
        "overlap_ate_se": None,
        "overlap_population_mass": None,
        "stratified_assumptions": assumptions,
    }
    if outcome_type == "rmst":
        out["rmst0_bound"] = [r0_lo, r0_hi]
        out["rmst1_bound"] = [r1_lo, r1_hi]
        out["manski_rmst0_bound"] = [float(np.mean(m0_lo_i)), float(np.mean(m0_hi_i))]
        out["manski_rmst1_bound"] = [float(np.mean(m1_lo_i)), float(np.mean(m1_hi_i))]
    return out


__all__ = [
    "compute_stratified_identification_bounds",
    "imbens_manski_critical_value",
]
