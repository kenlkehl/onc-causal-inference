"""Optional split-specific reduction of a wide manual measurement block.

Only training rows contribute to the pilot and the score calculation.
The screen does not alter eligibility, support or the supplied feature values.
All dimension penalties are predictive heuristics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from .featurizer_v2 import _MultivariateMARManualScaler
from .sparse_propensity import _fit_logistic
from .sparse_score import _strongest


def _unit(x: np.ndarray) -> np.ndarray:
    """Center, then scale to unit RMS, including very small measurement units."""
    # Bound the inputs before taking moments. Remove rounded constants explicitly.
    scale = np.max(np.abs(x), axis=0)
    z = x / np.where(scale > 0, scale, 1.0)
    z -= z.mean(axis=0)
    sd = np.sqrt(np.mean(z * z, axis=0))
    valid = (x.max(axis=0) > x.min(axis=0)) & (sd > 0.0)
    return np.where(valid, z / np.where(valid, sd, 1.0), 0.0)


def _pilot(
    x: np.ndarray, a: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Residualize assignment and prognosis on a small common dictionary."""
    centered = a - a.mean()
    d = np.column_stack((centered, x))
    g = d.T @ d + np.eye(d.shape[1])
    g[0, 0] -= 1.0
    r = y - d @ np.linalg.solve(g, d.T @ y)
    if not x.shape[1]:
        return centered, r
    b = _fit_logistic(x, a)
    return a - expit(x @ b[1:] + b[0]), r


def _rmst_bj_and_censor_martingale(
    t_raw: np.ndarray, ev_raw: np.ndarray, a: np.ndarray, horizon: float
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded arm-KM Buckley-James RMST imputation + censoring-martingale residual on training rows.

    Strictly truncates at ``t_i = min(T_i, H) / H`` with ``ev_i = 0`` at ``t_i >= 1 - 1e-12``
    for exact post-horizon and horizon-scale invariance, clamps remaining restricted survival
    time to ``[0, 1 - t_i]``, and operates identically within arm 0 and arm 1 for exact
    ``A <-> 1 - A`` swap symmetry.
    """
    h = float(horizon)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"RMST wide_screen requires finite positive horizon, got {horizon!r}")
    t = np.clip(np.asarray(t_raw, dtype=np.float64) / h, 0.0, 1.0)
    at_h = t >= 1.0 - 1e-12
    t = np.where(at_h, 1.0, t)
    ev = np.where(at_h, 0, np.asarray(ev_raw, dtype=np.int8)).astype(np.int8)
    assign = np.asarray(a, dtype=np.float64)
    y_bj = np.zeros(len(t), dtype=np.float64)
    m_cens = np.zeros(len(t), dtype=np.float64)

    for arm in (0, 1):
        idx = np.flatnonzero((assign >= 0.5) if arm == 1 else (assign < 0.5))
        if idx.size == 0:
            continue
        ta = t[idx]
        ea = ev[idx]
        # 1. Exact marginal KM survival curve S_KM(u) for event times (events precede censoring at ties)
        is_ev = (ea == 1) & (ta < 1.0 - 1e-12)
        ev_times, ev_counts = np.unique(ta[is_ev], return_counts=True)
        if ev_times.size > 0:
            # At-risk count at t_k includes everyone with ta >= t_k
            ta_sorted = np.sort(ta)
            n_risk = len(ta) - np.searchsorted(ta_sorted, ev_times, side="left")
            haz = np.clip(ev_counts / np.maximum(n_risk, 1), 0.0, 1.0)
            s_vals = np.cumprod(1.0 - haz)
            # Piecewise-constant integral R(t) = int_t^1 S_KM(u) du evaluated at every knot + endpoints
            knots = np.concatenate(([0.0], ev_times, [1.0]))
            s_levels = np.concatenate(([1.0], s_vals))  # S(u) on [knots[j], knots[j+1])
            seg_areas = s_levels * np.diff(knots)
            # tail_area[j] = int_{knots[j]}^1 S(u) du
            tail_area = np.zeros(len(knots), dtype=np.float64)
            tail_area[:-1] = np.cumsum(seg_areas[::-1])[::-1]
            # For each row i in arm, find interval j such that knots[j] <= ta[i] < knots[j+1]
            pos = np.searchsorted(ev_times, ta, side="right")  # in 0..len(ev_times)
            s_at = s_levels[pos]
            r_at = tail_area[pos] - s_at * (ta - knots[pos])
            rem = np.clip(r_at / np.maximum(s_at, 1e-4), 0.0, 1.0 - ta)
        else:
            rem = 1.0 - ta
        obs_complete = (ea == 1) | (ta >= 1.0 - 1e-12)
        y_bj[idx] = np.where(obs_complete, ta, np.clip(ta + rem, 0.0, 1.0))

        # 2. Exact Nelson-Aalen cumulative censoring hazard Lambda_C(t) and martingale residual M^C
        is_c = (ea == 0) & (ta < 1.0 - 1e-12)
        c_times, c_counts = np.unique(ta[is_c], return_counts=True)
        if c_times.size > 0:
            ta_sorted = np.sort(ta)
            # Failures precede withdrawals at a tie; risk set at c_k is strictly later + withdrawals at c_k
            later = len(ta) - np.searchsorted(ta_sorted, c_times, side="right")
            c_risk = later + c_counts
            lam_c = np.cumsum(c_counts / np.maximum(c_risk, 1))
            # Failures precede withdrawals at a tie and leave the censoring risk set before c_k
            c_pos = np.where(
                ea == 1,
                np.searchsorted(c_times, ta, side="left"),
                np.searchsorted(c_times, ta, side="right"),
            )
            cum_haz = np.where(c_pos > 0, lam_c[np.maximum(c_pos - 1, 0)], 0.0)
            mc_a = is_c.astype(np.float64) - cum_haz
            mc_a -= float(np.mean(mc_a))
            m_cens[idx] = mc_a
    return y_bj, m_cens


def _channels(
    w: np.ndarray,
    r: np.ndarray,
    a: np.ndarray | None = None,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Unit score directions for assignment, prognosis, differential slopes, and optional censoring."""
    del a
    cols = [w, r, w * r]
    if extra is not None:
        cols.append(extra)
    v = np.column_stack(cols)
    v -= v.mean(axis=0)
    # Orthogonalize the channels before adding squared score contributions.
    # Differential slopes or censoring can vanish when variation is absent.
    for j in range(v.shape[1]):
        prev = v[:, :j]
        v[:, j] -= prev @ (prev.T @ v[:, j])
        norm = np.linalg.norm(v[:, j])
        if norm < 1e-10:
            v[:, j] = 0.0
        else:
            v[:, j] /= norm
    return v


def _joint_score(squared: np.ndarray, count: float) -> tuple[np.ndarray, float]:
    """Return pooled secondary-channel excess score and cutoff matching ``_joint``."""
    cutoff = 2.0 * math.log(count)
    cost = math.log(cutoff)
    return np.maximum(squared - cost, 0.0).sum(axis=1), cutoff - cost


def _joint(squared: np.ndarray, count: float) -> np.ndarray:
    """Pool only substantial secondary evidence from the other channels."""
    scores, thr = _joint_score(squared, count)
    return scores >= thr


def _select_top_k_tied(
    scores: np.ndarray,
    thr: float,
    current_mask: np.ndarray,
    *,
    k_step: int = 2,
) -> np.ndarray:
    """Select up to ``k_step`` highest-scoring unselected indices above ``thr`` (tie-safe)."""
    cand = np.flatnonzero((~current_mask) & (scores >= thr))
    if cand.size == 0:
        return np.zeros(0, dtype=np.int64)
    vals = np.round(scores[cand], 9)
    if cand.size <= k_step:
        return cand
    order = np.argsort(-vals)
    cut_val = float(vals[order[k_step - 1]])
    return cand[vals >= cut_val]


def _parents(
    x: np.ndarray, v: np.ndarray, linear: np.ndarray, controls: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find products, squares and differences of highly correlated variables."""
    n, p = x.shape
    # Bounded factors limit leverage in the quadratic search. Check every
    # square even when the computational cap applies to the pair search.
    z = np.clip(x, -2.0, 2.0)
    z -= z.mean(axis=0)
    z2 = z * z
    var_square = z2.var(axis=0)
    square = (z2.T @ v) ** 2 / np.maximum(var_square[:, None], 1e-8)
    keep = (var_square > 1e-8) & _joint(square, 16.0 * p)
    squares = np.flatnonzero(keep)

    ids = _strongest(np.sum(linear**2, axis=1), 384) if p > 384 else np.arange(p)
    i, j = np.triu_indices(len(ids), k=1)
    u = z[:, ids]
    u2 = z2[:, ids]
    var = ((u2.T @ u2) / n - (u.T @ u / n) ** 2)[i, j]
    raw = np.column_stack([(u.T @ (c[:, None] * u))[i, j] for c in v.T])
    s2 = raw**2 / np.maximum(var[:, None], 1e-8)
    first, second = ids[i], ids[j]
    # Allow pure products and also search the smaller family with a parent
    # already supported by an assignment or prognostic score.
    chosen = _joint(s2, 8.0 * p * (p - 1))
    if np.any(controls):
        shared = controls[first] | controls[second]
        chosen[shared] |= _joint(s2[shared], 16.0 * p * controls.sum())
    chosen &= var > 1e-8
    pi, pj = first[chosen], second[chosen]
    keep[pi] = keep[pj] = True

    # A strong effect along a low-variance difference can be nearly invisible
    # on both marginals. Align the signs before differencing.
    block = x[:, ids]
    corr = (block.T @ block / n)[i, j]
    ok = (np.abs(corr) > 0.5) & (np.abs(corr) < 1.0 - 1e-8)
    if ok.any():
        left, right = first[ok], second[ok]
        contrast = linear[left] - np.sign(corr[ok, None]) * linear[right]
        paired = contrast**2 / (2.0 * (1.0 - np.abs(corr[ok, None])))
        hit = _joint(paired, 16.0 * max(p, len(paired)))
        keep[left[hit]] = keep[right[hit]] = True
    if len(pi) + len(squares) > max(6, math.ceil(math.sqrt(n))):
        return np.ones(p, dtype=bool), np.zeros((n, 0))
    return keep, _unit(np.column_stack((z2[:, squares], z[:, pi] * z[:, pj])))


def _gram_frob_sq(x: np.ndarray) -> float:
    """Squared Frobenius norm ||X^T X / n||_F^2 computed along the smaller axis."""
    n, m = x.shape
    if not m or not n:
        return 0.0
    gram = (x.T @ x) / n if m <= n else (x @ x.T) / n
    return float(np.sum(gram * gram))


def _diffuse(
    remaining: np.ndarray, p: int, *, frob_sq: float | None = None
) -> bool:
    """Look for many moderate scores along a common combination of channels."""
    m = len(remaining)
    if not m:
        return False
    limit = math.sqrt(2.0 * math.log(p))
    z = np.clip(remaining, -limit, limit)
    largest = np.linalg.eigvalsh(z.T @ z)[-1]
    var = float(m) if frob_sq is None else max(float(m), float(frob_sq))
    return bool(largest > m + 3.5 * math.sqrt(2.0 * var))


def _screen_iterative_correlated(
    x: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    *,
    censor_channel: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Iterative forward-orthogonal screening for ``n >= p`` wide correlated blocks.

    Prevents block-correlated neighbors of sparse active signals from lighting up
    simultaneously in Step 0, quadratic/product search, or the CATE channel, while
    still aborting with ``"diffuse"`` whenever true dense signal exceeds the budget
    or fails the residual eigenvalue diffuse guard.
    """
    n, p = x.shape
    full = np.ones(p, dtype=bool)
    budget = max(6, math.ceil(math.sqrt(n)))
    selected = np.zeros(p, dtype=bool)
    extra_cols: list[np.ndarray] = []
    supported = False

    # Phase 1: Iterative forward-orthogonal main-effect selection (k_step=2, tie-safe).
    for _ in range(max(budget // 2 + 2, 10)):
        d = x[:, selected]
        w, r = _pilot(d, a, y)
        v = _channels(w, r, a, extra=censor_channel)
        linear = x.T @ v
        supported = supported or bool(_joint(linear**2, 16.0 * p).any())
        main_cols = [0, 1, 3] if linear.shape[1] >= 4 else [0, 1]
        sc_m, thr_m = _joint_score(linear[:, main_cols] ** 2, 4.0 * p)
        add = _select_top_k_tied(sc_m, thr_m, selected, k_step=2)
        if add.size == 0:
            break
        selected[add] = True
        if selected.sum() > budget:
            return full, "diffuse"

    # Phase 2: Project out squares/products among ALREADY-selected variables first so
    # correlated neighbor products do not fan out, then iteratively scan new parents.
    z = np.clip(x, -2.0, 2.0)
    z -= z.mean(axis=0)
    z2 = z * z
    var_sq = z2.var(axis=0)

    def _current_extra() -> np.ndarray:
        return _unit(np.column_stack(extra_cols)) if extra_cols else x[:, :0]

    sel_idx = np.flatnonzero(selected)
    if sel_idx.size > 0:
        d = np.column_stack((x[:, selected], _current_extra()))
        w, r = _pilot(d, a, y)
        v = _channels(w, r, a, extra=censor_channel)
        sq_s = (z2[:, sel_idx].T @ v) ** 2 / np.maximum(var_sq[sel_idx, None], 1e-8)
        hit_sq = (var_sq[sel_idx] > 1e-8) & _joint(sq_s, 16.0 * p)
        for jj in sel_idx[hit_sq]:
            extra_cols.append(z2[:, jj])
        if sel_idx.size >= 2:
            ii, jj = np.triu_indices(len(sel_idx), k=1)
            us, us2 = z[:, sel_idx], z2[:, sel_idx]
            var_p = ((us2.T @ us2) / n - (us.T @ us / n) ** 2)[ii, jj]
            raw_p = np.column_stack([(us.T @ (c[:, None] * us))[ii, jj] for c in v.T])
            s2_p = raw_p**2 / np.maximum(var_p[:, None], 1e-8)
            hit_p = (var_p > 1e-8) & _joint(s2_p, 16.0 * max(len(ii), p))
            for a_k, b_k in zip(sel_idx[ii[hit_p]], sel_idx[jj[hit_p]]):
                extra_cols.append(z[:, a_k] * z[:, b_k])

    for _ in range(4):
        d = np.column_stack((x[:, selected], _current_extra()))
        w, r = _pilot(d, a, y)
        v = _channels(w, r, a, extra=censor_channel)
        linear = x.T @ v
        sq_all = (z2.T @ v) ** 2 / np.maximum(var_sq[:, None], 1e-8)
        sc_sq, thr_sq = _joint_score(sq_all, 16.0 * p)
        sc_sq = np.where(var_sq > 1e-8, sc_sq, -1.0)
        ids = _strongest(np.sum(linear**2, axis=1), 384) if p > 384 else np.arange(p)
        ii, jj = np.triu_indices(len(ids), k=1)
        u, u2 = z[:, ids], z2[:, ids]
        var = ((u2.T @ u2) / n - (u.T @ u / n) ** 2)[ii, jj]
        raw = np.column_stack([(u.T @ (c[:, None] * u))[ii, jj] for c in v.T])
        s2 = raw**2 / np.maximum(var[:, None], 1e-8)
        first, second = ids[ii], ids[jj]
        sc_pr, thr_pr = _joint_score(s2, 8.0 * p * (p - 1))
        chosen = (var > 1e-8) & (sc_pr >= thr_pr)
        if np.any(selected):
            shared = selected[first] | selected[second]
            sc_sh, thr_sh = _joint_score(s2[shared], 16.0 * p * selected.sum())
            chosen[shared] |= (var[shared] > 1e-8) & (sc_sh >= thr_sh)
            sc_pr[shared] = np.maximum(sc_pr[shared], sc_sh + (thr_pr - thr_sh))
        new_sq = np.flatnonzero((~selected) & (sc_sq >= thr_sq))
        new_pr = np.flatnonzero(chosen & (~(selected[first] & selected[second])))
        if new_sq.size == 0 and new_pr.size == 0:
            break
        cands: list[tuple[float, str, int, int]] = []
        for idx_s in new_sq:
            cands.append((round(float(sc_sq[idx_s] - thr_sq), 9), "sq", int(idx_s), -1))
        for idx_p in new_pr:
            cands.append((round(float(sc_pr[idx_p] - thr_pr), 9), "pr", int(first[idx_p]), int(second[idx_p])))
        cands.sort(key=lambda t: -t[0])
        cut_c = cands[min(len(cands), 2) - 1][0]
        added_any = False
        for sc_c, kind, i1, i2 in cands:
            if sc_c < cut_c:
                break
            if kind == "sq":
                selected[i1] = True
                extra_cols.append(z2[:, i1])
            else:
                selected[i1] = True
                selected[i2] = True
                extra_cols.append(z[:, i1] * z[:, i2])
            supported = True
            added_any = True
        if not added_any:
            break
        if selected.sum() > budget or len(extra_cols) > budget:
            return full, "diffuse"

    # Low-variance correlated-difference check (aligned signs)
    d = np.column_stack((x[:, selected], _current_extra()))
    w, r = _pilot(d, a, y)
    v = _channels(w, r, a, extra=censor_channel)
    linear = x.T @ v
    ids = _strongest(np.sum(linear**2, axis=1), 384) if p > 384 else np.arange(p)
    ii, jj = np.triu_indices(len(ids), k=1)
    block = x[:, ids]
    corr = (block.T @ block / n)[ii, jj]
    ok = (np.abs(corr) > 0.5) & (np.abs(corr) < 1.0 - 1e-8)
    if ok.any():
        left, right = ids[ii[ok]], ids[jj[ok]]
        contrast = linear[left] - np.sign(corr[ok, None]) * linear[right]
        paired = contrast**2 / (2.0 * (1.0 - np.abs(corr[ok, None])))
        hit = _joint(paired, 16.0 * max(p, len(paired)))
        if hit.any():
            selected[left[hit]] = True
            selected[right[hit]] = True
            supported = True
    if selected.sum() > budget:
        return full, "diffuse"

    # Phase 3: Iterative Robinson CATE-residualized selection (w * x_sel projected from r)
    # so block-correlated CATE modifier neighbors vanish after true modifiers enter.
    for _ in range(max(budget // 2 + 2, 8)):
        d = np.column_stack((x[:, selected], _current_extra()))
        w, r = _pilot(d, a, y)
        if selected.any():
            wx = w[:, None] * x[:, selected]
            gw = wx.T @ wx + np.eye(wx.shape[1])
            r_cate = r - wx @ np.linalg.solve(gw, wx.T @ r)
        else:
            r_cate = r
        v = _channels(w, r_cate, a, extra=censor_channel)
        linear = x.T @ v
        supported = supported or bool(_joint(linear**2, 16.0 * p).any())
        sc_all, thr_all = _joint_score(linear**2, p)
        add = _select_top_k_tied(sc_all, thr_all, selected, k_step=2)
        if add.size == 0:
            break
        selected[add] = True
        if selected.sum() > budget:
            return full, "diffuse"

    if _diffuse(linear[~selected], p, frob_sq=_gram_frob_sq(x[:, ~selected])):
        return full, "diffuse"
    if not supported or not selected.any():
        return full, "weak"
    return selected, "reduced"


def _screen(
    x: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    *,
    censor_channel: np.ndarray | None = None,
    use_correlated_screen: bool = False,
) -> tuple[np.ndarray, str]:
    n, p = x.shape
    if use_correlated_screen and n >= p and p >= 2 and n >= 2:
        # Centered-correlation sphericity diagnostic (approximate under clipping/non-Gaussianity;
        # for independent centered Gaussian columns E[r_ij^2] = 1/(n-1), P1-08): only invoke
        # iterative forward-orthogonal screening when covariates show strong non-isotropic
        # correlation (>10 SD above centered null), leaving isotropic blocks on 1-shot screen.
        frob = _gram_frob_sq(x)
        denom_n = float(max(n - 1, 1))
        iso_e = float(p) + float(p * (p - 1)) / denom_n
        iso_sd = 2.0 * math.sqrt(float(p * (p - 1))) / denom_n
        if (frob - iso_e) > 10.0 * max(iso_sd, 1e-8):
            return _screen_iterative_correlated(x, a, y, censor_channel=censor_channel)
    full = np.ones(p, dtype=bool)
    budget = max(6, math.ceil(math.sqrt(n)))
    selected = np.zeros(p, dtype=bool)
    extra = x[:, :0]
    supported = False
    for step in range(3):
        d = np.column_stack((x[:, selected], extra))
        w, r = _pilot(d, a, y)
        v = _channels(w, r, a, extra=censor_channel)
        linear = x.T @ v
        supported = supported or bool(_joint(linear**2, 16.0 * p).any())
        if step == 2:
            break
        main_cols = [0, 1, 3] if linear.shape[1] >= 4 else [0, 1]
        selected |= _joint(linear[:, main_cols] ** 2, 4.0 * p)
        if step == 1:
            parents, extra = _parents(x, v, linear, selected)
            selected |= parents
            supported = supported or bool(parents.any())
        if selected.sum() > budget:
            return full, "diffuse"

    selected |= _joint(linear**2, p)
    if selected.sum() > budget:
        return full, "diffuse"
    if _diffuse(linear[~selected], p, frob_sq=_gram_frob_sq(x[:, ~selected])):
        return full, "diffuse"
    if not supported or not selected.any():
        return full, "weak"
    return selected, "reduced"


def select_columns(
    z: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    *,
    event: np.ndarray | None = None,
    horizon: float | None = None,
    min_n_total: int = 20,
    min_arm_n: int = 4,
    use_correlated_screen: bool = False,
) -> tuple[np.ndarray, str]:
    """Choose a common subset for the nuisance and contrast stacks of one split.

    The input is the already imputed manual block, including missingness
    indicators. Every other modality keeps its original representation.
    When ``event`` and ``horizon`` are provided (RMST survival), constructs
    bounded arm-KM Buckley-James conditional RMST and censoring-martingale
    channels strictly on the supplied training split.
    """
    n, p = z.shape
    full = np.ones(p, dtype=bool)
    narrow = max(32, math.ceil(math.sqrt(n)))
    if p <= narrow:
        return full, "narrow"
    if n < int(min_n_total) or min(a.sum(), n - a.sum()) < int(min_arm_n):
        return full, "small"
    # Constants carry no information about this split. In particular a
    # missingness indicator may have no variation on a smaller complement.
    z = np.asarray(z, dtype=float)
    finite = np.isfinite(z)
    if finite.all():
        varying = z.max(axis=0) > z.min(axis=0)
    else:
        hi = np.where(finite, z, -np.inf).max(axis=0)
        lo = np.where(finite, z, np.inf).min(axis=0)
        varying = finite.any(axis=0) & (hi > lo)
    if not varying.any():
        return full, "weak"
    if varying.sum() <= narrow:
        return varying, "reduced"
    active = z if varying.all() else z[:, varying]
    if not finite.all():
        active = active.copy()
        fin_act = finite if varying.all() else finite[:, varying]
        for j in np.flatnonzero(~fin_act.all(axis=0)):
            obs = active[fin_act[:, j], j]
            scale = float(np.max(np.abs(obs)))
            mean = float((obs / scale).mean()) * scale if scale > 0.0 else 0.0
            active[~fin_act[:, j], j] = mean
    x = _unit(np.clip(_unit(active), -5.0, 5.0))
    assign = np.asarray(a, dtype=float)
    censor_ch: np.ndarray | None = None
    if event is not None and horizon is not None:
        response, m_cens = _rmst_bj_and_censor_martingale(y, event, assign, float(horizon))
        if float(np.std(m_cens)) > 1e-10:
            censor_ch = _unit(np.clip(_unit(m_cens[:, None]), -5.0, 5.0))[:, 0]
    else:
        response = np.asarray(y, dtype=float).copy()
        magnitude = np.max(np.abs(response))
        if magnitude > np.finfo(float).max / n:
            response /= magnitude
    for arm in (0, 1):
        index = assign == arm
        response[index] -= response[index].mean()
    response = _unit(np.clip(_unit(response), -5.0, 5.0))
    try:
        mask, reason = _screen(
            x,
            assign,
            response,
            censor_channel=censor_ch,
            use_correlated_screen=use_correlated_screen,
        )
    except (ArithmeticError, np.linalg.LinAlgError):
        return full, "unstable"
    if reason == "reduced":
        selected = np.zeros(p, dtype=bool)
        selected[varying] = mask
        return selected, reason
    return full, reason


@dataclass
class WideScreen:
    """Use the standard V3.5 manual block outside and refit inside each split.

    Downstream tuning of a fitted base learner uses its current dictionary.
    The context-derived support view and Riesz manual block never use this mask.
    """

    manual: np.ndarray
    names: tuple[str, ...]
    assignment: np.ndarray
    response: np.ndarray
    raw: np.ndarray
    event: np.ndarray | None = None
    horizon: float | None = None
    min_n_total: int = 20
    min_arm_n: int = 4
    use_correlated_screen: bool = False
    _splits: dict[
        tuple[int, ...],
        tuple[_MultivariateMARManualScaler, np.ndarray, tuple[str, ...], np.ndarray],
    ] = field(default_factory=dict, init=False)

    def outer(self) -> tuple[np.ndarray, str]:
        return select_columns(
            self.manual,
            self.assignment,
            self.response,
            event=self.event,
            horizon=self.horizon,
            min_n_total=self.min_n_total,
            min_arm_n=self.min_arm_n,
            use_correlated_screen=self.use_correlated_screen,
        )

    def pair(
        self, rows: np.ndarray, hold: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
        key = tuple(map(int, rows))
        if (
            not key
            or len(set(key)) != len(key)
            or set(key).intersection(map(int, hold))
            or min(key) < 0
            or max(key) >= len(self.raw)
            or np.any(hold < 0)
            or np.any(hold >= len(self.raw))
        ):
            raise ValueError("Invalid manual screening split")
        if key not in self._splits:
            scaler = _MultivariateMARManualScaler()
            train, missing = scaler.fit_transform(
                self.raw[rows], add_missing_indicators=True
            )
            names = self.names[: self.raw.shape[1]] + tuple(
                "manual_miss__" + self.names[int(j)].removeprefix("manual__")
                for j in missing
            )
            ev_sub = None if self.event is None else self.event[rows]
            keep, _ = select_columns(
                train,
                self.assignment[rows],
                self.response[rows],
                event=ev_sub,
                horizon=self.horizon,
                min_n_total=self.min_n_total,
                min_arm_n=self.min_arm_n,
                use_correlated_screen=self.use_correlated_screen,
            )
            self._splits[key] = scaler, train, names, keep
        scaler, train, names, keep = self._splits[key]
        return train, scaler.transform(self.raw[hold]), names, keep

    def transform_external(
        self, rows: np.ndarray, raw_ext: np.ndarray
    ) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
        """Transform an external held-out matrix using the cached ``rows``-only scaler & mask."""
        key = tuple(map(int, rows))
        if key not in self._splits:
            raise ValueError("WideScreen split must be fitted via pair() before transform_external()")
        scaler, _, names, keep = self._splits[key]
        return scaler.transform(raw_ext), names, keep
