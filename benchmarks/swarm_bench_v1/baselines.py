"""Clean factual-only reference baselines for swarm_bench_v1.

All reference baselines strictly obey the ``FactualStudy`` contract:
- Zero oracle access, zero DGP/lexicon hardcoding, zero query-batch leakage.
- Strictly fold-local preprocessing, imputation, scaling, and text vectorization.
- Exact treatment-swap equivariance, continuous affine equivariance, and
  column-permutation / binary-coding invariance.

Provides:
1. ``ArmMeanBaseline`` ("arm_mean"): unadjusted factual arm means (sanity anchor;
   intentionally fails confounded-null falsification to verify anti-cheating probes).
2. ``AIPWConstantBaseline`` ("aipw_constant"): cross-fitted AIPW ATE + EIF SE +
   flat CATE + coherent calibrated residualized-midpoint arm predictions.
3. ``CrossFitDRRidgeBaseline`` ("crossfit_dr_ridge"): cross-fitted AIPW ATE +
   overlap-weighted LOO-CV R-learner CATE (with null-shrinkage gate) + coherent
   residualized-midpoint box-TMLE arm predictions.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

import numpy as np
from scipy.special import expit

from .schema import CausalPrediction, FactualStudy, PatientHistory

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _swap_symmetric_folds(A: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Stratified K-fold assignment bit-for-bit invariant to A -> 1 - A."""
    n = len(A)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    p0 = perm[A[perm] == 0]
    p1 = perm[A[perm] == 1]
    folds[p0] = np.arange(len(p0)) % n_folds
    folds[p1] = np.arange(len(p1)) % n_folds
    return folds


def _extract_numeric_history_matrix(
    histories: tuple[PatientHistory, ...],
    series_keys: list[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Generic pre-index trajectory summaries over whatever lab/vital/PRO keys exist."""
    if series_keys is None:
        key_set: set[tuple[str, str]] = set()
        for h in histories:
            for kind, mp in (("labs", h.labs), ("vitals", h.vitals), ("pros", h.pros)):
                for k in mp.keys():
                    key_set.add((kind, k))
        series_keys = sorted(key_set)

    n = len(histories)
    # Per key: last, mean, min, max, slope_per_180d, recency60, cv, count (8 features)
    # Plus 3 note-cadence features: n_notes, recent_14d_notes, span_days
    n_feat = len(series_keys) * 8 + 3
    out = np.full((n, n_feat), np.nan, dtype=np.float64)

    for i, h in enumerate(histories):
        col = 0
        for kind, key in series_keys:
            mp = getattr(h, kind)
            obs = mp.get(key, ())
            if obs:
                days = np.fromiter((d for d, _ in obs), dtype=np.float64, count=len(obs))
                vals = np.fromiter((v for _, v in obs), dtype=np.float64, count=len(obs))
                order = np.argsort(days)
                days = days[order]
                vals = vals[order]
                last_v = float(vals[-1])
                mean_v = float(np.mean(vals))
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))
                if len(days) >= 2 and float(np.var(days)) > 1e-8:
                    dc = days - float(np.mean(days))
                    slope = float(np.dot(dc, vals - mean_v) / np.dot(dc, dc)) * 180.0
                else:
                    slope = 0.0
                w60 = np.exp(days / 60.0)
                rec60 = float(np.dot(w60, vals) / max(float(np.sum(w60)), 1e-12))
                cv = float(np.std(vals) / max(abs(mean_v), 1e-3)) if len(vals) >= 2 else 0.0
                cnt = float(len(vals))
                out[i, col : col + 8] = (last_v, mean_v, min_v, max_v, slope, rec60, cv, cnt)
            else:
                out[i, col + 7] = 0.0
            col += 8

        n_notes = len(h.notes)
        out[i, col] = float(n_notes)
        if n_notes > 0:
            ndays = np.fromiter((nt.day for nt in h.notes), dtype=np.float64, count=n_notes)
            out[i, col + 1] = float(np.sum(ndays >= -14.0))
            out[i, col + 2] = float(np.max(ndays) - np.min(ndays))
        else:
            out[i, col + 1] = 0.0
            out[i, col + 2] = 0.0
    return out, series_keys


def _tokenize_history(h: PatientHistory) -> list[str]:
    """Generic unigrams + bigrams across pre-index clinical notes (no hardcoded lexicons)."""
    tokens: list[str] = []
    for nt in h.notes:
        words = _TOKEN_RE.findall(nt.text.lower())
        tokens.extend(words)
        if len(words) >= 2:
            tokens.extend(f"{words[j]}_{words[j + 1]}" for j in range(len(words) - 1))
    return tokens


class _FoldTextSVD:
    """Fold-local TF-IDF + deterministic truncated SVD (zero leakage, pure numpy)."""

    def __init__(self, max_vocab: int = 250, n_components: int = 24) -> None:
        self.max_vocab = max_vocab
        self.n_components = n_components
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float64)
        self.col_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self.proj: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def _tfidf(self, docs: list[list[str]]) -> np.ndarray:
        n = len(docs)
        v = len(self.vocab)
        if v == 0:
            return np.zeros((n, 0), dtype=np.float64)
        M = np.zeros((n, v), dtype=np.float64)
        for i, toks in enumerate(docs):
            if not toks:
                continue
            counts = Counter(toks)
            for tok, c in counts.items():
                j = self.vocab.get(tok)
                if j is not None:
                    M[i, j] = np.log1p(float(c))
        M *= self.idf[None, :]
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        M = np.divide(M, np.maximum(norms, 1e-12))
        return M

    def fit_transform(self, histories: tuple[PatientHistory, ...]) -> np.ndarray:
        docs = [_tokenize_history(h) for h in histories]
        n = len(docs)
        df: Counter[str] = Counter()
        for toks in docs:
            for tok in set(toks):
                df[tok] += 1
        # Keep tokens appearing in >= 3 docs and <= 95% of docs; break ties lexicographically
        eligible = [
            (cnt, tok) for tok, cnt in df.items() if cnt >= max(3, int(0.01 * n)) and cnt <= int(0.95 * n)
        ]
        eligible.sort(key=lambda item: (-item[0], item[1]))
        chosen = [tok for _, tok in eligible[: self.max_vocab]]
        self.vocab = {tok: j for j, tok in enumerate(chosen)}
        if not chosen:
            return np.zeros((n, 0), dtype=np.float64)
        df_arr = np.array([df[tok] for tok in chosen], dtype=np.float64)
        self.idf = np.log((n + 1.0) / (df_arr + 1.0)) + 1.0
        M = self._tfidf(docs)
        self.col_mean = np.mean(M, axis=0)
        Mc = M - self.col_mean[None, :]
        k = min(self.n_components, Mc.shape[0] - 1, Mc.shape[1])
        if k <= 0:
            self.proj = np.zeros((Mc.shape[1], 0), dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        # Deterministic SVD via symmetric Gram eigendecomposition
        G = Mc.T @ Mc
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1][:k]
        keep = evals[order] > 1e-10
        order = order[keep]
        self.proj = evecs[:, order]
        # Fix sign deterministically by largest-magnitude entry
        for j in range(self.proj.shape[1]):
            idx = int(np.argmax(np.abs(self.proj[:, j])))
            if self.proj[idx, j] < 0:
                self.proj[:, j] *= -1.0
        return Mc @ self.proj

    def transform(self, histories: tuple[PatientHistory, ...]) -> np.ndarray:
        if self.proj.shape[1] == 0:
            return np.zeros((len(histories), 0), dtype=np.float64)
        docs = [_tokenize_history(h) for h in histories]
        M = self._tfidf(docs)
        return (M - self.col_mean[None, :]) @ self.proj


class _FoldFeaturePipeline:
    """Strictly fold-local preprocessor supporting tabular, longitudinal, & multimodal."""

    def __init__(self, text_components: int = 24) -> None:
        self.text_components = text_components
        self.series_keys: list[tuple[str, str]] = []
        self.has_manual: bool = False
        self.has_history: bool = False
        self.miss_cols: np.ndarray = np.empty(0, dtype=np.int64)
        self.medians: np.ndarray = np.empty(0, dtype=np.float64)
        self.means: np.ndarray = np.empty(0, dtype=np.float64)
        self.stds: np.ndarray = np.empty(0, dtype=np.float64)
        self.text_svd: _FoldTextSVD | None = None

    def _concat_numeric(
        self,
        X_manual: np.ndarray | None,
        histories: tuple[PatientHistory, ...] | None,
        *,
        fit: bool,
    ) -> np.ndarray:
        parts: list[np.ndarray] = []
        if X_manual is not None:
            parts.append(np.asarray(X_manual, dtype=np.float64))
        if histories is not None:
            if fit:
                H_num, self.series_keys = _extract_numeric_history_matrix(histories, None)
            else:
                H_num, _ = _extract_numeric_history_matrix(histories, self.series_keys)
            parts.append(H_num)
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def fit_transform(
        self,
        X_manual: np.ndarray | None,
        histories: tuple[PatientHistory, ...] | None,
    ) -> np.ndarray:
        self.has_manual = X_manual is not None
        self.has_history = histories is not None
        num = self._concat_numeric(X_manual, histories, fit=True)
        is_nan = ~np.isfinite(num)
        miss_rate = np.mean(is_nan, axis=0)
        # Add missingness flags only for columns with non-trivial missingness in train fold
        self.miss_cols = np.where((miss_rate > 0.005) & (miss_rate < 0.995))[0]
        self.medians = np.zeros(num.shape[1], dtype=np.float64)
        for j in range(num.shape[1]):
            valid = num[~is_nan[:, j], j]
            self.medians[j] = float(np.median(valid)) if len(valid) > 0 else 0.0
        imp = np.where(is_nan, self.medians[None, :], num)
        if len(self.miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, self.miss_cols].astype(np.float64)])
        self.means = np.mean(imp, axis=0)
        stds = np.std(imp, axis=0)
        self.stds = np.where(stds > 1e-8, stds, 1.0)
        Z = (imp - self.means[None, :]) / self.stds[None, :]
        Z = np.clip(Z, -8.0, 8.0)

        if histories is not None:
            self.text_svd = _FoldTextSVD(max_vocab=250, n_components=self.text_components)
            T = self.text_svd.fit_transform(histories)
            if T.shape[1] > 0:
                t_sd = np.std(T, axis=0)
                t_sd = np.where(t_sd > 1e-8, t_sd, 1.0)
                self._text_sd = t_sd
                T = np.clip(T / t_sd[None, :], -8.0, 8.0)
                Z = np.hstack([Z, T])
            else:
                self._text_sd = np.empty(0, dtype=np.float64)
        return Z

    def transform(
        self,
        X_manual: np.ndarray | None,
        histories: tuple[PatientHistory, ...] | None,
    ) -> np.ndarray:
        num = self._concat_numeric(X_manual, histories, fit=False)
        is_nan = ~np.isfinite(num)
        imp = np.where(is_nan, self.medians[None, :], num)
        if len(self.miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, self.miss_cols].astype(np.float64)])
        Z = (imp - self.means[None, :]) / self.stds[None, :]
        Z = np.clip(Z, -8.0, 8.0)

        if self.has_history and self.text_svd is not None and histories is not None:
            T = self.text_svd.transform(histories)
            if T.shape[1] > 0:
                T = np.clip(T / self._text_sd[None, :], -8.0, 8.0)
                Z = np.hstack([Z, T])
        return Z


def _fit_ridge_loocv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    lam_grid: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    """Exact permutation-invariant LOO-CV Ridge with unpenalized intercept.

    Returns (intercept, coef, best_loo_mse).
    """
    n, p = X.shape
    if sample_weight is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
    w_sum = float(np.sum(w))
    x_mean = (w @ X) / w_sum
    y_mean = float((w @ y) / w_sum)

    sw = np.sqrt(w)
    Xc = (X - x_mean[None, :]) * sw[:, None]
    yc = (y - y_mean) * sw

    if lam_grid is None:
        lam_grid = np.geomspace(1e-2, 1e5, 25) * max(w_sum / max(n, 1), 1e-6)

    if p == 0:
        return y_mean, np.zeros(0, dtype=np.float64), float(np.sum(yc**2) / w_sum)

    if n <= p:
        K = Xc @ Xc.T
        evals, U = np.linalg.eigh(K)
        evals = np.maximum(evals, 0.0)
        uty = U.T @ yc
        U2 = U**2
        best_loo = float("inf")
        best_lam = float(lam_grid[-1])
        for lam in lam_grid:
            filt = evals / (evals + lam)
            h_diag = np.clip(w / w_sum + U2 @ filt, 0.0, 1.0 - 1e-6)
            y_hat = U @ (filt * uty)
            resid = (yc - y_hat) / (1.0 - h_diag)
            loo = float(np.sum(resid**2) / w_sum)
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
        alpha = U @ (uty / (evals + best_lam))
        coef = Xc.T @ alpha
    else:
        G = Xc.T @ Xc
        evals, V = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        XV = Xc @ V
        xty = XV.T @ yc
        XV2 = XV**2
        best_loo = float("inf")
        best_lam = float(lam_grid[-1])
        for lam in lam_grid:
            inv_d = 1.0 / (evals + lam)
            h_diag = np.clip(w / w_sum + XV2 @ inv_d, 0.0, 1.0 - 1e-6)
            y_hat = XV @ (xty * inv_d)
            resid = (yc - y_hat) / (1.0 - h_diag)
            loo = float(np.sum(resid**2) / w_sum)
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
        coef = V @ (xty / (evals + best_lam))

    intercept = float(y_mean - np.dot(x_mean, coef))
    return intercept, coef, best_loo


def _fit_l2_logistic_newton(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 16,
    init_beta: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact permutation- and flip-invariant L2-penalized logistic regression (unpenalized intercept)."""
    n, p = X.shape
    y = np.asarray(y, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y)) < 1e-12:
        return b0, np.zeros(p, dtype=np.float64)

    # Augment intercept as column 0 (unpenalized)
    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    if init_beta is not None and init_beta.shape == (p + 1,):
        beta = init_beta.copy()
    else:
        beta = np.zeros(p + 1, dtype=np.float64)
        beta[0] = b0
    pen = np.full(p + 1, float(lam), dtype=np.float64)
    pen[0] = 1e-8

    def obj(b: np.ndarray) -> float:
        eta = np.clip(Xa @ b, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(pen * (b**2)))

    cur = obj(beta)
    for _ in range(max_iter):
        eta = np.clip(Xa @ beta, -30.0, 30.0)
        mu = expit(eta)
        grad = Xa.T @ (mu - y) + pen * beta
        if float(np.max(np.abs(grad))) < 1e-6:
            break
        w = np.maximum(mu * (1.0 - mu), 1e-8)
        H = (Xa * w[:, None]).T @ Xa
        H[np.diag_indices_from(H)] += pen
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        step_size = 1.0
        dec = float(np.dot(grad, step))
        while step_size >= 1e-6:
            cand = beta - step_size * step
            val = obj(cand)
            if np.isfinite(val) and val <= cur - 1e-4 * step_size * dec:
                beta, cur = cand, val
                break
            step_size *= 0.5
        else:
            break
    return float(beta[0]), beta[1:].copy()


def _fit_l2_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    lam_grid: tuple[float, ...] = (300.0, 50.0, 8.0, 1.0),
) -> tuple[float, np.ndarray, float]:
    """Select L2 penalty by internal fold-CV log-loss (warm-started, swap- & perm-invariant)."""
    uniq = np.unique(folds)
    best_ll = float("inf")
    best_lam = lam_grid[len(lam_grid) // 2]
    if len(uniq) >= 2 and float(np.std(y)) > 1e-12:
        warm_per_fold: dict[int, np.ndarray | None] = {int(k): None for k in uniq}
        for lam in lam_grid:
            oof = np.empty(len(y), dtype=np.float64)
            for k in uniq:
                ki = int(k)
                tr = folds != k
                va = folds == k
                b0, w = _fit_l2_logistic_newton(X[tr], y[tr], lam=lam, init_beta=warm_per_fold[ki])
                warm_per_fold[ki] = np.concatenate(([b0], w))
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_lam = lam
    b0, w = _fit_l2_logistic_newton(X, y, lam=best_lam)
    return b0, w, best_lam


def _slice_histories(
    histories: tuple[PatientHistory, ...] | None, idx: np.ndarray
) -> tuple[PatientHistory, ...] | None:
    if histories is None:
        return None
    return tuple(histories[int(i)] for i in idx)


def _coupled_box_midpoint_shift(
    b_ctx: np.ndarray,
    tau_ctx: np.ndarray,
    target_mid_mean: float,
    b_q: np.ndarray,
    tau_q: np.ndarray,
    *,
    is_binary: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorist Thm 3.2 Step 4: coupled box-TMLE shift fitted strictly on ctx.

    Includes exact rare-outcome feasibility guard:
        0.5 * mean(|tau_ctx|) <= min(target_mid_mean, 1 - target_mid_mean).
    Returns pointwise (mu0_q, mu1_q, tau_q_eff) with ZERO query-batch leakage.
    """
    if not is_binary:
        c_shift = float(target_mid_mean - np.mean(b_ctx))
        b_q_adj = b_q + c_shift
        return b_q_adj - 0.5 * tau_q, b_q_adj + 0.5 * tau_q, tau_q

    # Feasibility damping guard for rare binary outcomes (fitted strictly on ctx!)
    target_mid = float(np.clip(target_mid_mean, 1e-4, 1.0 - 1e-4))
    max_half_abs = min(target_mid, 1.0 - target_mid) - 1e-4
    ate_ctx = float(np.mean(tau_ctx))
    tau_ctx_eff = np.clip(tau_ctx, -0.98, 0.98)
    tau_q_eff = np.clip(tau_q, -0.98, 0.98)

    if max_half_abs > 0.0 and 0.5 * float(np.mean(np.abs(tau_ctx_eff))) > max_half_abs:
        # Damp centered heterogeneity around ate_ctx so feasibility holds strictly on ctx
        lo_g, hi_g = 0.0, 1.0
        for _ in range(30):
            mid_g = 0.5 * (lo_g + hi_g)
            cand = ate_ctx + mid_g * (tau_ctx_eff - ate_ctx)
            if 0.5 * float(np.mean(np.abs(cand))) <= max_half_abs:
                lo_g = mid_g
            else:
                hi_g = mid_g
        gamma = lo_g
        tau_ctx_eff = np.clip(ate_ctx + gamma * (tau_ctx_eff - ate_ctx), -0.98, 0.98)
        tau_q_eff = np.clip(ate_ctx + gamma * (tau_q_eff - ate_ctx), -0.98, 0.98)

    lo_box_ctx = 0.5 * np.abs(tau_ctx_eff) + 1e-4
    hi_box_ctx = 1.0 - lo_box_ctx

    lo_c, hi_c = -2.0, 2.0
    for _ in range(50):
        mid_c = 0.5 * (lo_c + hi_c)
        mean_val = float(np.mean(np.clip(b_ctx + mid_c, lo_box_ctx, hi_box_ctx)))
        if mean_val < target_mid:
            lo_c = mid_c
        else:
            hi_c = mid_c
    c_star = 0.5 * (lo_c + hi_c)

    lo_box_q = 0.5 * np.abs(tau_q_eff) + 1e-4
    hi_box_q = 1.0 - lo_box_q
    b_q_adj = np.clip(b_q + c_star, lo_box_q, hi_box_q)
    mu0_q = np.clip(b_q_adj - 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    mu1_q = np.clip(b_q_adj + 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    return mu0_q, mu1_q, mu1_q - mu0_q


def _km_rmst_and_se(times: np.ndarray, events: np.ndarray, horizon: float) -> tuple[float, float]:
    """Exact Kaplan-Meier RMST through horizon H and Greenwood SE."""
    H = float(horizon)
    t = np.asarray(times, dtype=np.float64)
    ev = np.asarray(events, dtype=np.int8)
    n = len(t)
    if n == 0:
        return 0.5 * H, 0.5 * H
    ev_times = np.unique(t[(ev == 1) & (t < H)])
    if len(ev_times) == 0:
        return H, 1e-6 * H

    # Build step survival curve S(t) at 0 and each event time < H
    s_cur = 1.0
    t_prev = 0.0
    knots_t = [0.0]
    knots_s = [1.0]
    d_list: list[float] = []
    n_list: list[float] = []
    for tj in ev_times:
        n_j = float(np.sum(t >= tj))
        d_j = float(np.sum((t == tj) & (ev == 1)))
        if n_j <= 0.0:
            break
        s_cur *= max(0.0, 1.0 - d_j / n_j)
        knots_t.append(float(tj))
        knots_s.append(s_cur)
        d_list.append(d_j)
        n_list.append(n_j)
        t_prev = float(tj)

    # Exact area under step curve from 0 to H
    knots_t.append(H)
    rmst = 0.0
    seg_areas = np.zeros(len(knots_s), dtype=np.float64)
    for idx in range(len(knots_s)):
        seg_areas[idx] = knots_s[idx] * (knots_t[idx + 1] - knots_t[idx])
        rmst += seg_areas[idx]

    # Exact Greenwood variance: sum_j (area after t_j)^2 * d_j / (n_j * (n_j - d_j))
    tail_areas = np.cumsum(seg_areas[::-1])[::-1]
    var_rmst = 0.0
    for j in range(len(d_list)):
        n_j, d_j = n_list[j], d_list[j]
        area_after = float(tail_areas[j + 1])
        denom = n_j * max(n_j - d_j, 1.0)
        var_rmst += (area_after**2) * (d_j / denom)
    return float(np.clip(rmst, 0.0, H)), float(np.sqrt(max(var_rmst, 1e-12)))


class _DiscreteSurvivalArmModel:
    """Fold-local discrete-time hazard model on [0, 1] (normalized horizon H=1) for RMST.

    Fits swap- and permutation-invariant L2-logistic event and censoring hazards on B
    uniform intervals of [0, 1], yielding conditional RMST mu(x), conditional remaining
    RMST m(t_b | x), and exact doubly robust Robins-Rotnitzky pseudo-outcomes.
    """

    def __init__(self, n_bins: int = 12, g_clip: float = 0.12) -> None:
        self.n_bins = n_bins
        self.g_clip = g_clip
        self.edges = np.linspace(0.0, 1.0, n_bins + 1)
        self.dt = 1.0 / float(n_bins)
        self.ev_models: list[tuple[float, np.ndarray]] = []
        self.ce_models: list[tuple[float, np.ndarray]] = []

    def _fit_hazard_bins(
        self, X: np.ndarray, t_norm: np.ndarray, ind: np.ndarray, *, is_censor: bool, ev_flag: np.ndarray
    ) -> list[tuple[float, np.ndarray]]:
        p = X.shape[1]
        lam = max(16.0, 0.75 * float(p))
        models: list[tuple[float, np.ndarray]] = []
        for b in range(self.n_bins):
            t0, t1 = float(self.edges[b]), float(self.edges[b + 1])
            if is_censor:
                # Standard discrete-time convention: events precede censoring within bin
                ev_in_bin = (t_norm >= t0) & (t_norm < t1) & (ev_flag == 1)
                at_risk = (t_norm >= t0) & (~ev_in_bin)
                y_bin = ((t_norm >= t0) & (t_norm < t1) & (ind == 1)).astype(np.float64)
            else:
                at_risk = t_norm >= t0
                y_bin = ((t_norm >= t0) & (t_norm < t1) & (ind == 1)).astype(np.float64)
            n_r = int(np.sum(at_risk))
            if n_r < 8:
                models.append((-10.0, np.zeros(p, dtype=np.float64)))
                continue
            y_r = y_bin[at_risk]
            n_pos = int(np.sum(y_r))
            if n_pos < 3 or n_pos > n_r - 3:
                rate = float(np.clip((n_pos + 0.5) / (n_r + 1.0), 1e-4, 1.0 - 1e-4))
                b0 = float(np.log(rate / (1.0 - rate)))
                models.append((b0, np.zeros(p, dtype=np.float64)))
            else:
                b0, w = _fit_l2_logistic_newton(X[at_risk], y_r, lam=lam, max_iter=12)
                models.append((b0, w))
        return models

    def fit(self, X: np.ndarray, t_norm: np.ndarray, event_ind: np.ndarray) -> _DiscreteSurvivalArmModel:
        ev = np.asarray(event_ind, dtype=np.int8)
        ce = (1 - ev).astype(np.int8)
        self.ev_models = self._fit_hazard_bins(X, t_norm, ev, is_censor=False, ev_flag=ev)
        self.ce_models = self._fit_hazard_bins(X, t_norm, ce, is_censor=True, ev_flag=ev)
        return self

    def _predict_curves(
        self, X: np.ndarray, models: list[tuple[float, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        H_mat = np.empty((n, self.n_bins), dtype=np.float64)
        for b, (b0, w) in enumerate(models):
            H_mat[:, b] = np.clip(expit(np.clip(b0 + X @ w, -20.0, 20.0)), 1e-6, 1.0 - 1e-6)
        S_mat = np.ones((n, self.n_bins + 1), dtype=np.float64)
        S_mat[:, 1:] = np.cumprod(1.0 - H_mat, axis=1)
        return H_mat, S_mat

    def predict_rmst_and_m(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mu_rmst (n,), m_cond (n, n_bins + 1)) where m_cond[:, b] = E[L | T >= t_b, X]."""
        _, S = self._predict_curves(X, self.ev_models)
        # Trapezoidal area per bin: 0.5 * (S_b + S_{b+1}) * dt
        seg = 0.5 * (S[:, :-1] + S[:, 1:]) * self.dt
        tail = np.zeros_like(S)
        tail[:, :-1] = np.cumsum(seg[:, ::-1], axis=1)[:, ::-1]
        mu = np.clip(tail[:, 0], 1e-5, 1.0 - 1e-5)
        m_cond = np.empty_like(S)
        for b in range(self.n_bins + 1):
            tb = float(self.edges[b])
            rem = tail[:, b] / np.maximum(S[:, b], 1e-4)
            m_cond[:, b] = np.clip(tb + rem, tb, 1.0)
        return mu, m_cond

    def dr_pseudo_outcome(
        self, X: np.ndarray, t_norm: np.ndarray, event_ind: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute out-of-fold (mu_hat, Y_RR) on normalized horizon [0, 1]."""
        mu, m_cond = self.predict_rmst_and_m(X)
        h_c, G = self._predict_curves(X, self.ce_models)
        G_safe = np.maximum(G, self.g_clip)
        n = X.shape[0]
        L = np.minimum(t_norm, 1.0)
        delta_tilde = ((event_ind == 1) | (t_norm >= 1.0)).astype(np.float64)

        # Bin index k in {0..n_bins}: k = n_bins if L >= 1.0 else floor(L / dt)
        k_idx = np.where(t_norm >= 1.0, self.n_bins, np.clip(np.floor(L / self.dt).astype(np.int64), 0, self.n_bins - 1))
        g_at_k = G_safe[np.arange(n), k_idx]
        y_rr = (delta_tilde * L) / g_at_k

        # Exact discrete-time censoring martingale augmentation:
        # sum_{j=0}^{B-1} [m(t_{j+1}) / G(t_{j+1})] * (dN_C(j) - Y_risk(j) * h_C(j))
        for j in range(self.n_bins):
            t0, t1 = float(self.edges[j]), float(self.edges[j + 1])
            ev_in_j = (t_norm >= t0) & (t_norm < t1) & (event_ind == 1)
            at_risk_j = ((t_norm >= t0) & (~ev_in_j)).astype(np.float64)
            dN_c_j = ((t_norm >= t0) & (t_norm < t1) & (event_ind == 0)).astype(np.float64)
            dM_c_j = dN_c_j - at_risk_j * h_c[:, j]
            y_rr += (m_cond[:, j + 1] / G_safe[:, j + 1]) * dM_c_j

        # Mild stability clipping to avoid extreme IPCW leverage explosions on rare outliers
        y_rr = np.clip(y_rr, -2.5, 3.5)
        return mu, y_rr


class ArmMeanBaseline:
    """Unadjusted factual arm-mean anchor (fails confounded-null falsification by design)."""

    name: str = "arm_mean"

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        a = study.A_ctx == 1
        if study.outcome_type == "rmst":
            assert study.event_time_ctx is not None and study.event_indicator_ctx is not None
            assert study.rmst_horizon is not None
            H = float(study.rmst_horizon)
            m1, se1 = _km_rmst_and_se(study.event_time_ctx[a], study.event_indicator_ctx[a], H)
            m0, se0 = _km_rmst_and_se(study.event_time_ctx[~a], study.event_indicator_ctx[~a], H)
            ate = m1 - m0
            se = float(np.sqrt(max(se1**2 + se0**2, 1e-12)))
            return CausalPrediction(
                mu0=np.full(study.n_q, m0, dtype=np.float64),
                mu1=np.full(study.n_q, m1, dtype=np.float64),
                cate=np.full(study.n_q, ate, dtype=np.float64),
                ate=ate,
                ate_se=se,
            )
        y1 = study.Y_ctx[a]
        y0 = study.Y_ctx[~a]
        m1 = float(np.mean(y1)) if len(y1) > 0 else float(np.mean(study.Y_ctx))
        m0 = float(np.mean(y0)) if len(y0) > 0 else float(np.mean(study.Y_ctx))
        if study.outcome_type == "binary":
            m0 = float(np.clip(m0, 1e-5, 1.0 - 1e-5))
            m1 = float(np.clip(m1, 1e-5, 1.0 - 1e-5))
        ate = m1 - m0
        v1 = float(np.var(y1, ddof=1)) / max(len(y1), 1) if len(y1) > 1 else 0.0
        v0 = float(np.var(y0, ddof=1)) / max(len(y0), 1) if len(y0) > 1 else 0.0
        se = float(np.sqrt(max(v1 + v0, 1e-12)))
        return CausalPrediction(
            mu0=np.full(study.n_q, m0, dtype=np.float64),
            mu1=np.full(study.n_q, m1, dtype=np.float64),
            cate=np.full(study.n_q, ate, dtype=np.float64),
            ate=ate,
            ate_se=se,
        )


class _CrossFitBase:
    """Shared strictly fold-local cross-fitting engine for AIPW and R-Learner Ridge baselines."""

    def __init__(self, n_folds: int = 5, prop_clip: float = 0.03, text_components: int = 24) -> None:
        self.n_folds = n_folds
        self.prop_clip = prop_clip
        self.text_components = text_components

    def _fit_crossfit_nuisances(
        self, study: FactualStudy, seed: int
    ) -> dict[str, Any]:
        n = study.n_ctx
        A = study.A_ctx.astype(np.float64)
        is_bin = study.outcome_type == "binary"
        is_rmst = study.outcome_type == "rmst"
        is_bounded = is_bin or is_rmst

        # Scale strictly on context Y (or RMST horizon H -> exact horizon equivariance)
        t_norm_ctx: np.ndarray | None = None
        ev_ctx: np.ndarray | None = None
        if is_bin:
            y_mean, y_std = 0.0, 1.0
            Y_s = study.Y_ctx.astype(np.float64)
        elif is_rmst:
            assert study.rmst_horizon is not None and study.event_time_ctx is not None
            assert study.event_indicator_ctx is not None
            y_mean, y_std = 0.0, float(study.rmst_horizon)
            t_norm_ctx = study.event_time_ctx.astype(np.float64) / y_std
            ev_ctx = study.event_indicator_ctx.astype(np.int8)
            Y_s = np.empty(n, dtype=np.float64)  # Filled out-of-fold with Robins-Rotnitzky pseudo-outcome!
        else:
            y_mean = float(np.mean(study.Y_ctx))
            y_std = float(np.std(study.Y_ctx))
            if y_std < 1e-8:
                y_std = 1.0
            Y_s = (study.Y_ctx.astype(np.float64) - y_mean) / y_std

        folds = _swap_symmetric_folds(study.A_ctx, self.n_folds, seed=seed + 17)
        e_oof = np.empty(n, dtype=np.float64)
        mu0_oof = np.empty(n, dtype=np.float64)
        mu1_oof = np.empty(n, dtype=np.float64)
        e_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)
        mu0_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)
        mu1_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)

        fold_matrices: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for k in range(self.n_folds):
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            pipe = _FoldFeaturePipeline(text_components=self.text_components)
            X_tr = pipe.fit_transform(
                None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx],
                _slice_histories(study.histories_ctx, tr_idx),
            )
            X_va = pipe.transform(
                None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx],
                _slice_histories(study.histories_ctx, va_idx),
            )
            X_q = pipe.transform(study.X_manual_q, study.histories_q)
            fold_matrices.append((tr_idx, va_idx, X_tr, X_va, X_q))

            A_tr = A[tr_idx]
            Y_tr = Y_s[tr_idx]
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 101 + k)

            # Propensity model (strictly swap-equivariant: e(1-A) = 1 - e(A))
            b0_e, w_e, _ = _fit_l2_logistic_cv(X_tr, A_tr, inner_folds)
            e_oof[va_idx] = np.clip(
                expit(np.clip(b0_e + X_va @ w_e, -30.0, 30.0)), self.prop_clip, 1.0 - self.prop_clip
            )
            e_q_folds[k] = np.clip(
                expit(np.clip(b0_e + X_q @ w_e, -30.0, 30.0)), self.prop_clip, 1.0 - self.prop_clip
            )

            # Arm-specific outcome models (fit identically on A==0 and A==1)
            for arm_val, oof_arr, q_arr in ((0, mu0_oof, mu0_q_folds), (1, mu1_oof, mu1_q_folds)):
                mask_a = A_tr == arm_val
                Xa = X_tr[mask_a]
                if is_rmst:
                    assert t_norm_ctx is not None and ev_ctx is not None
                    ta = t_norm_ctx[tr_idx][mask_a]
                    eva = ev_ctx[tr_idx][mask_a]
                    if len(ta) < 10:
                        km_m, _ = _km_rmst_and_se(ta, eva, 1.0)
                        oof_arr[va_idx] = km_m
                        q_arr[k] = km_m
                        va_arm = va_idx[A[va_idx] == arm_val]
                        Y_s[va_arm] = np.minimum(t_norm_ctx[va_arm], 1.0)
                        continue
                    surv = _DiscreteSurvivalArmModel(n_bins=12).fit(Xa, ta, eva)
                    mu_va_all, _ = surv.predict_rmst_and_m(X_va)
                    mu_q_all, _ = surv.predict_rmst_and_m(X_q)
                    oof_arr[va_idx] = mu_va_all
                    q_arr[k] = mu_q_all
                    va_arm_mask = A[va_idx] == arm_val
                    if np.any(va_arm_mask):
                        va_arm_idx = va_idx[va_arm_mask]
                        _, y_rr_va = surv.dr_pseudo_outcome(
                            X_va[va_arm_mask], t_norm_ctx[va_arm_idx], ev_ctx[va_arm_idx]
                        )
                        Y_s[va_arm_idx] = y_rr_va
                    continue

                Ya = Y_tr[mask_a]
                if len(Ya) < 5:
                    fallback = float(np.mean(Ya)) if len(Ya) > 0 else float(np.mean(Y_tr))
                    oof_arr[va_idx] = fallback
                    q_arr[k] = fallback
                    continue
                if is_bin:
                    # Symmetric inner folds inside arm using permutation of local indices
                    loc_folds = np.arange(len(Ya)) % 3
                    b0_a, w_a, _ = _fit_l2_logistic_cv(Xa, Ya, loc_folds)
                    oof_arr[va_idx] = np.clip(
                        expit(np.clip(b0_a + X_va @ w_a, -30.0, 30.0)), 1e-5, 1.0 - 1e-5
                    )
                    q_arr[k] = np.clip(
                        expit(np.clip(b0_a + X_q @ w_a, -30.0, 30.0)), 1e-5, 1.0 - 1e-5
                    )
                else:
                    b0_a, w_a, _ = _fit_ridge_loocv(Xa, Ya)
                    oof_arr[va_idx] = b0_a + X_va @ w_a
                    q_arr[k] = b0_a + X_q @ w_a

        # Cross-fitted AIPW arm marginals & ATE + EIF SE (all on scaled Y_s)
        psi1_i = mu1_oof + (A / e_oof) * (Y_s - mu1_oof)
        psi0_i = mu0_oof + ((1.0 - A) / (1.0 - e_oof)) * (Y_s - mu0_oof)
        phi_i = psi1_i - psi0_i

        psi1 = float(np.mean(psi1_i))
        psi0 = float(np.mean(psi0_i))
        if is_bounded:
            psi1 = float(np.clip(psi1, 1e-4, 1.0 - 1e-4))
            psi0 = float(np.clip(psi0, 1e-4, 1.0 - 1e-4))
        ate_s = psi1 - psi0
        ate_se_s = float(np.sqrt(max(float(np.var(phi_i, ddof=1)) / n, 1e-12)))

        return {
            "A": A,
            "Y_s": Y_s,
            "is_bin": is_bounded,
            "is_rmst": is_rmst,
            "y_mean": y_mean,
            "y_std": y_std,
            "folds": folds,
            "e_oof": e_oof,
            "mu0_oof": mu0_oof,
            "mu1_oof": mu1_oof,
            "e_q": np.mean(e_q_folds, axis=0),
            "mu0_q_raw": np.mean(mu0_q_folds, axis=0),
            "mu1_q_raw": np.mean(mu1_q_folds, axis=0),
            "psi0_s": psi0,
            "psi1_s": psi1,
            "ate_s": ate_s,
            "ate_se_s": ate_se_s,
            "fold_matrices": fold_matrices,
        }


class AIPWConstantBaseline(_CrossFitBase):
    """Cross-fitted AIPW ATE + flat CATE + coherent midpoint arm predictions."""

    name: str = "aipw_constant"

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        nuis = self._fit_crossfit_nuisances(study, seed=seed)
        is_bin = nuis["is_bin"]
        ate_s = nuis["ate_s"]
        target_mid = 0.5 * (nuis["psi0_s"] + nuis["psi1_s"])

        if is_bin:
            b_ctx = np.clip(0.5 * (nuis["mu0_oof"] + nuis["mu1_oof"]), 1e-4, 1.0 - 1e-4)
            b_q = np.clip(0.5 * (nuis["mu0_q_raw"] + nuis["mu1_q_raw"]), 1e-4, 1.0 - 1e-4)
        else:
            # Reuse fold matrices for shift-free pooled midpoint on Y_mid = Y - (A - 0.5) * ate_s
            Y_mid = nuis["Y_s"] - (nuis["A"] - 0.5) * ate_s
            b_ctx = np.empty(study.n_ctx, dtype=np.float64)
            b_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)
            for k, (tr_idx, va_idx, X_tr, X_va, X_q) in enumerate(nuis["fold_matrices"]):
                b0_m, w_m, _ = _fit_ridge_loocv(X_tr, Y_mid[tr_idx])
                b_ctx[va_idx] = b0_m + X_va @ w_m
                b_q_folds[k] = b0_m + X_q @ w_m
            b_q = np.mean(b_q_folds, axis=0)

        tau_ctx = np.full(study.n_ctx, ate_s, dtype=np.float64)
        tau_q = np.full(study.n_q, ate_s, dtype=np.float64)
        mu0_q_s, mu1_q_s, tau_q_s = _coupled_box_midpoint_shift(
            b_ctx, tau_ctx, target_mid, b_q, tau_q, is_binary=is_bin
        )

        y_mean, y_std = nuis["y_mean"], nuis["y_std"]
        return CausalPrediction(
            mu0=mu0_q_s * y_std + y_mean,
            mu1=mu1_q_s * y_std + y_mean,
            cate=tau_q_s * y_std,
            ate=ate_s * y_std,
            ate_se=nuis["ate_se_s"] * y_std,
            propensity_q=nuis["e_q"],
        )


class CrossFitDRRidgeBaseline(_CrossFitBase):
    """Cross-fitted AIPW ATE + overlap-weighted LOO-CV R-learner CATE + coherent midpoint arms."""

    name: str = "crossfit_dr_ridge"

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        nuis = self._fit_crossfit_nuisances(study, seed=seed)
        is_bin = nuis["is_bin"]
        A = nuis["A"]
        Y_s = nuis["Y_s"]
        e_oof = nuis["e_oof"]
        mu0_oof = nuis["mu0_oof"]
        mu1_oof = nuis["mu1_oof"]
        ate_s = nuis["ate_s"]
        target_mid = 0.5 * (nuis["psi0_s"] + nuis["psi1_s"])
        folds = nuis["folds"]

        # Exact swap-invariant marginal outcome m_oof = (1 - e) * mu0 + e * mu1
        m_oof = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
        W_res = A - e_oof
        R_res = Y_s - m_oof
        # Overlap-weighted R-learner pseudo-target: min sum W_res^2 * (R_res/W_res - tau(X))^2 + lam ||w||^2
        # Equivalent to weighted ridge on (R_res / W_res) with weights W_res^2 (strictly swap-equivariant!).
        w_r = np.maximum(W_res**2, 1e-8)
        y_r = np.divide(R_res, np.where(np.abs(W_res) > 1e-6, W_res, np.where(W_res >= 0, 1e-6, -1e-6)))

        # Cross-fitted R-learner so we can compare OOF R-loss against constant ate_s (null shrinkage gate!)
        tau_oof_raw = np.empty(study.n_ctx, dtype=np.float64)
        tau_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)
        b_oof_raw = np.empty(study.n_ctx, dtype=np.float64)
        b_q_folds = np.zeros((self.n_folds, study.n_q), dtype=np.float64)

        for k, (tr_idx, va_idx, X_tr, X_va, X_q) in enumerate(nuis["fold_matrices"]):
            b0_t, w_t, _ = _fit_ridge_loocv(X_tr, y_r[tr_idx], sample_weight=w_r[tr_idx])
            tau_oof_raw[va_idx] = b0_t + X_va @ w_t
            tau_q_folds[k] = b0_t + X_q @ w_t

            # Covariate-shift-free pooled midpoint on Y_mid = Y - (A - 0.5) * tau_tr_hat
            tau_tr_hat = b0_t + X_tr @ w_t
            if is_bin:
                tau_tr_hat = np.clip(tau_tr_hat, -0.95, 0.95)
            y_mid_tr = Y_s[tr_idx] - (A[tr_idx] - 0.5) * tau_tr_hat
            b0_b, w_b, _ = _fit_ridge_loocv(X_tr, y_mid_tr)
            b_oof_raw[va_idx] = b0_b + X_va @ w_b
            b_q_folds[k] = b0_b + X_q @ w_b

        # Optimal out-of-fold shrinkage blend alpha in [0, 1] between constant ate_s and tau_oof_raw
        # minimizing R-loss sum (R_res - W_res * (ate_s + alpha * delta))^2 (strictly swap-invariant!)
        delta_oof = tau_oof_raw - float(np.mean(tau_oof_raw))
        r_const = R_res - W_res * ate_s
        u_vec = W_res * delta_oof
        denom = float(np.dot(u_vec, u_vec))
        if denom > 1e-10:
            alpha = float(np.clip(np.dot(r_const, u_vec) / denom, 0.0, 1.0))
        else:
            alpha = 0.0

        tau_q_raw = np.mean(tau_q_folds, axis=0)
        # Anchor strictly using context mean (ZERO query-batch leakage!)
        ctx_mean_raw = float(np.mean(tau_oof_raw))
        tau_ctx = ate_s + alpha * (tau_oof_raw - ctx_mean_raw)
        tau_q = ate_s + alpha * (tau_q_raw - ctx_mean_raw)

        # Midpoint: for binary, blend smooth cross-fitted arm midpoint with residualized midpoint
        if is_bin:
            b_arm_ctx = 0.5 * (mu0_oof + mu1_oof)
            b_arm_q = 0.5 * (nuis["mu0_q_raw"] + nuis["mu1_q_raw"])
            b_ctx = np.clip(0.5 * b_arm_ctx + 0.5 * b_oof_raw, 1e-4, 1.0 - 1e-4)
            b_q = np.clip(0.5 * b_arm_q + 0.5 * np.mean(b_q_folds, axis=0), 1e-4, 1.0 - 1e-4)
        else:
            b_ctx = b_oof_raw
            b_q = np.mean(b_q_folds, axis=0)

        mu0_q_s, mu1_q_s, tau_q_s = _coupled_box_midpoint_shift(
            b_ctx, tau_ctx, target_mid, b_q, tau_q, is_binary=is_bin
        )

        y_mean, y_std = nuis["y_mean"], nuis["y_std"]
        return CausalPrediction(
            mu0=mu0_q_s * y_std + y_mean,
            mu1=mu1_q_s * y_std + y_mean,
            cate=tau_q_s * y_std,
            ate=ate_s * y_std,
            ate_se=nuis["ate_se_s"] * y_std,
            propensity_q=nuis["e_q"],
        )


BASELINE_REGISTRY: dict[str, type[Any]] = {
    "arm_mean": ArmMeanBaseline,
    "aipw_constant": AIPWConstantBaseline,
    "crossfit_dr_ridge": CrossFitDRRidgeBaseline,
}


def get_baseline(name: str) -> Any:
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline {name!r}. Available: {sorted(BASELINE_REGISTRY)}")
    return BASELINE_REGISTRY[name]()
