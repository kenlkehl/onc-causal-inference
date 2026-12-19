"""Iteration 2 Generalist Semiparametric & Nonlinear Causal Pipeline (V2).

Implements ``UnifiedCausalPipelineV2(CausalEstimator)`` (name
``"unified_causal_pipeline_v2"``): a lean, distribution-free, modular causal
inference engine for ``"binary"``, ``"continuous"``, and right-censored
``"rmst"`` endpoints across tabular, longitudinal-text, and multimodal EHRs.

Core statistical guarantees (zero DGP-specific heuristics, zero regime cliffs):
1. Representation: ``MultimodalLongitudinalFeaturizerV2`` + optional frozen
   clinical ``FrozenClinicalNoteEmbedder`` (``text_embed_sem`` /
   ``text_embed_drift``) + separated ``"cadence"`` block with fold-local
   outcome-adaptive propensity protection (Shortreed & Ertefaie 2017).
2. Nuisances with capacity dominance (F_nuis >= F_tau, Prop 1.2): nested K-fold
   simplex stacking over ~5-7 orthogonal model families (Lemma 4.3 Multi-Block
   FWL, Relaxed Sparse L1 / JS-ISIS / ElasticNet, universal-threshold Pairwise
   + Symmetric Splines, scalable Nystrom ARD-RBF + Poly2 kernels, canonicalized
   shallow LightGBM, plus 2-step Mean-Recentered Huber linear & LightGBM for
   continuous outcomes, Thm 3.1) + Prop 1.3 residual-orthogonality debiasing +
   gentle prevalence-aware propensity floor (Thm 2.1 eq. 2.2a).
3. Honest ATE & Student-t CI inference (Thm 2.1): cross-fitted TMLE with
   max(V_EIF, V_fold) variance floor and kurtosis/IPW effective df nu_eff.
4. Honest nested LOFO-CV orthogonal CATE stack (~9 distinct experts + exact
   null anchor, zero D_oof double-dipping): multiplicity-protected leverage-ESS
   James-Stein gate (eqs. 1.6-1.8) + OOF arm-coherence guard (Thm 1.4 eq. 1.10).
5. Theorem 3.2 per-fold pooled midpoint using fold-k-local nonlinear CATE
   targets + counterfactual calibration + rare-outcome guard + 1D box-TMLE
   achieving exact coherence ``mu1 - mu0 == cate`` in ``[0, 1]`` / ``[0, H]``.
6. Native right-censored survival / RMST (Thm 4.1): fold-local non-PH discrete
   event & censoring hazards feeding exact left-limit/right-limit Robins-
   Rotnitzky DR pseudo-outcomes directly into Stages 3-5.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

from econml.grf import CausalForest
import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy import stats as sp_stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression

from benchmarks.swarm_bench_v1.schema import CausalPrediction, FactualStudy
from oci.models import dina as dina_mod
from oci.swarm_pipeline.featurizer_v2 import (
    CANONICAL_BLOCK_ORDER_V2,
    COMPACT_BLOCKS_V2,
    MultimodalLongitudinalFeaturizerV2,
)

_EPS = 1e-6
_Z_975 = 1.959963984540054
_IQR_TO_SD = 1.3489795003921634
_MAD_TO_SD = 1.482602218505602
_BLOCK_PRIORITY: Mapping[str, int] = {nm: i for i, nm in enumerate(CANONICAL_BLOCK_ORDER_V2)}
_COMPACT_SET: frozenset[str] = frozenset(COMPACT_BLOCKS_V2)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, _EPS, 1.0 - _EPS)
    return float(np.mean(-(y * np.log(pc) + (1.0 - y) * np.log1p(-pc))))


def _solve_ridge_system(Z: np.ndarray, u: np.ndarray, lam: float) -> np.ndarray:
    """Fast primal/dual weighted ridge linear solve (zero O(n^3) traps)."""
    n, p = Z.shape
    if p <= n or n > 1200:
        G = Z.T @ Z
        G[np.diag_indices_from(G)] += lam
        try:
            return cho_solve(cho_factor(G, lower=True, check_finite=False), Z.T @ u, check_finite=False)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(G, Z.T @ u, rcond=None)[0]
    G = Z @ Z.T
    G[np.diag_indices_from(G)] += lam
    try:
        return Z.T @ cho_solve(cho_factor(G, lower=True, check_finite=False), u, check_finite=False)
    except np.linalg.LinAlgError:
        return Z.T @ np.linalg.lstsq(G, u, rcond=None)[0]


# ---------------------------------------------------------------------------
# 1. Block Container, Symmetric Folds, Robust Scaling & Vectorized Canonicalizer
# ---------------------------------------------------------------------------


@dataclass
class _BlockBundle:
    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return int(self.blocks[self.block_order[0]].shape[0]) if self.block_order else 0

    def concat(self, keys: Sequence[str] | None = None) -> np.ndarray:
        use = self.block_order if keys is None else tuple(k for k in keys if k in self.blocks)
        mats = [self.blocks[k] for k in use if self.blocks[k].shape[1] > 0]
        if not mats:
            return np.zeros((self.n_rows, 0), dtype=np.float64)
        return mats[0] if len(mats) == 1 else np.hstack(mats)

    def compact_matrix(self) -> np.ndarray:
        c_keys = tuple(k for k in self.block_order if k in _COMPACT_SET)
        if c_keys:
            return self.concat(c_keys)
        non_cad = tuple(k for k in self.block_order if k != "cadence")
        return self.concat(non_cad if non_cad else self.block_order)

    def slice_rows(self, idx: np.ndarray) -> _BlockBundle:
        return _BlockBundle({k: self.blocks[k][idx] for k in self.block_order}, self.feature_names, self.block_order)

    def with_scaled_block(self, key: str, col_weights: np.ndarray) -> _BlockBundle:
        if key not in self.blocks:
            return self
        keep = col_weights > 1e-8
        nb, nn = dict(self.blocks), dict(self.feature_names)
        if not np.any(keep):
            nb.pop(key, None)
            nn.pop(key, None)
            no = tuple(k for k in self.block_order if k != key)
            return _BlockBundle(nb, nn, no) if no else self
        nb[key] = self.blocks[key][:, keep] * col_weights[None, keep]
        nn[key] = [nm for nm, m in zip(self.feature_names[key], keep) if m]
        return _BlockBundle(nb, nn, self.block_order)


def _sanitize_blocks(bf: Any, n_rows: int) -> _BlockBundle:
    raw_b: Mapping[str, np.ndarray] = bf.blocks
    raw_n: Mapping[str, list[str]] = getattr(bf, "feature_names", {})
    raw_o: Sequence[str] = getattr(bf, "block_order", tuple(raw_b.keys()))
    order = sorted(
        [k for k in raw_o if k in raw_b and raw_b[k].shape[1] > 0],
        key=lambda k: (_BLOCK_PRIORITY.get(k, 50), list(raw_o).index(k)),
    )
    blocks, fnames = {}, {}
    for k in order:
        arr = np.asarray(raw_b[k], dtype=np.float64)
        blocks[k] = np.ascontiguousarray(np.where(np.isfinite(arr), arr, 0.0))
        nm = list(raw_n.get(k, []))
        fnames[k] = nm if len(nm) == arr.shape[1] else [f"{k}__{j}" for j in range(arr.shape[1])]
    if not order:
        blocks["manual"], fnames["manual"], order = np.zeros((n_rows, 0)), [], ["manual"]
    return _BlockBundle(blocks, fnames, tuple(order))


def _swap_symmetric_folds(A: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Stratified K-fold split bit-for-bit invariant to treatment swap A -> 1 - A."""
    n = len(A)
    k_eff = max(2, min(int(n_folds), n))
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.empty(n, dtype=np.int64)
    p0, p1 = perm[A[perm] == 0], perm[A[perm] == 1]
    folds[p0] = np.arange(len(p0), dtype=np.int64) % k_eff
    folds[p1] = np.arange(len(p1), dtype=np.int64) % k_eff
    return folds


def _arm_symmetric_inner_folds(A_tr: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Arm-local inner folds bit-for-bit symmetric under treatment swap A <-> 1 - A."""
    n_tr = len(A_tr)
    inv_rank = np.empty(n_tr, dtype=np.int64)
    inv_rank[np.random.default_rng(seed).permutation(n_tr)] = np.arange(n_tr, dtype=np.int64)
    out = []
    for arm_val in (0, 1):
        idx = np.where(A_tr == arm_val)[0]
        m = len(idx)
        if m == 0:
            out.append(np.empty(0, dtype=np.int64))
            continue
        k_arm = 3 if m >= 18 else (2 if m >= 6 else 1)
        lf = np.empty(m, dtype=np.int64)
        lf[np.argsort(inv_rank[idx], kind="mergesort")] = np.arange(m, dtype=np.int64) % k_arm
        out.append(lf)
    return out[0], out[1]


def _robust_continuous_scale(y: np.ndarray) -> tuple[float, float]:
    """Strictly affine-equivariant robust (median, IQR/MAD/SD) standardization."""
    y_arr = np.asarray(y, dtype=np.float64)
    loc, raw_sd = float(np.median(y_arr)), float(np.std(y_arr))
    if raw_sd <= 1e-12:
        return loc, 1.0
    q75, q25 = np.quantile(y_arr, [0.75, 0.25])
    iqr_sd = float(q75 - q25) / _IQR_TO_SD
    if iqr_sd > 1e-8 * raw_sd:
        return loc, iqr_sd
    mad_sd = float(np.median(np.abs(y_arr - loc))) * _MAD_TO_SD
    return (loc, mad_sd) if mad_sd > 1e-8 * raw_sd else (loc, raw_sd)


def _robust_spread(x: np.ndarray) -> float:
    return max(_robust_continuous_scale(x)[1], 1e-8)


def _binary_col_mask(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized binary-column detection + sign-canonicalization flip mask."""
    p = X.shape[1]
    is_bin, flips = np.zeros(p, dtype=bool), np.ones(p, dtype=np.float64)
    if p == 0 or X.shape[0] == 0:
        return is_bin, flips
    cmin, cmax = np.min(X, axis=0), np.max(X, axis=0)
    is_bin = np.all((np.abs(X - cmin[None, :]) < 1e-7) | (np.abs(X - cmax[None, :]) < 1e-7), axis=0)
    if np.any(is_bin):
        span = cmax[is_bin] - cmin[is_bin]
        frac_hi = np.mean(np.abs(X[:, is_bin] - cmax[None, is_bin]) < 1e-7, axis=0)
        flips[is_bin] = np.where((span > 1e-7) & (frac_hi > 0.5 + 1e-12), -1.0, 1.0)
    return is_bin, flips


def _canonical_col_keys(X: np.ndarray, *, sign_canonicalize: bool = False) -> list[tuple[float, ...]]:
    """Vectorized flip- and permutation-invariant tie-break keys on training columns."""
    p = X.shape[1]
    if p == 0:
        return []
    Xu = X * _binary_col_mask(X)[1][None, :] if sign_canonicalize else X
    m1, sd, ma = np.round(np.mean(Xu, axis=0), 5), np.round(np.std(Xu, axis=0), 5), np.round(np.mean(np.abs(Xu), axis=0), 5)
    qs = np.round(np.quantile(Xu, [0.25, 0.75], axis=0), 5)
    x2 = Xu * Xu
    m3, m4 = np.round(np.mean(x2 * Xu, axis=0), 5), np.round(np.mean(x2 * x2, axis=0), 5)
    return [
        (float(m1[j]), float(sd[j]), float(ma[j]), float(qs[0, j]), float(qs[1, j]), float(m3[j]), float(m4[j]))
        for j in range(p)
    ]


class _CanonicalFeatureAdapter:
    """Fold-local binary sign canonicalization + canonical column ordering."""

    def __init__(self, max_cols: int = 48) -> None:
        self.max_cols = int(max_cols)
        self.keep_idx = self.col_order = np.empty(0, dtype=np.int64)
        self.flip_mask = np.empty(0, dtype=np.float64)

    def fit_transform(self, X: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        n, p = X.shape
        if p == 0:
            self.keep_idx = self.col_order = np.empty(0, dtype=np.int64)
            self.flip_mask = np.empty(0, dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        _, flip_all = _binary_col_mask(X)
        keys_all = _canonical_col_keys(X * flip_all[None, :])
        if p > self.max_cols and scores is not None:
            chosen = np.asarray(
                sorted(range(p), key=lambda j: (-round(float(scores[j]), 7), keys_all[j]))[: self.max_cols],
                dtype=np.int64,
            )
        else:
            chosen = np.arange(p, dtype=np.int64)
        self.keep_idx, self.flip_mask = chosen, flip_all[chosen]
        keys_sel = [keys_all[int(j)] for j in chosen]
        self.col_order = np.asarray(sorted(range(len(chosen)), key=lambda i: keys_sel[i]), dtype=np.int64)
        return np.ascontiguousarray((X[:, chosen] * self.flip_mask[None, :])[:, self.col_order])

    def transform(self, X: np.ndarray) -> np.ndarray:
        if len(self.keep_idx) == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        return np.ascontiguousarray((X[:, self.keep_idx] * self.flip_mask[None, :])[:, self.col_order])


def _univariate_t_scores(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 3:
        return np.zeros(p, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws = float(np.sum(w))
    prod = (w * (y - float((w @ y) / ws)))[:, None] * (X - ((w @ X) / ws)[None, :])
    return np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)


def _marginal_relevance_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 5:
        return np.zeros(p, dtype=np.float64)
    yc = y - float(np.mean(y))
    yn = float(np.linalg.norm(yc))
    if yn < 1e-12:
        return np.zeros(p, dtype=np.float64)
    y_u = yc / yn
    Xc = X - np.mean(X, axis=0, keepdims=True)
    X2 = Xc * Xc
    X2 -= np.mean(X2, axis=0, keepdims=True)
    n1, n2 = np.linalg.norm(Xc, axis=0), np.linalg.norm(X2, axis=0)
    r1 = np.divide(Xc.T @ y_u, np.maximum(n1, 1e-12), out=np.zeros(p), where=n1 > 1e-10)
    r2 = np.divide(X2.T @ y_u, np.maximum(n2, 1e-12), out=np.zeros(p), where=n2 > 1e-10)
    return np.maximum(float(n) * (r1 * r1), 0.7 * float(n) * (r2 * r2))


def _cate_rao_scores(
    X: np.ndarray, W_res: np.ndarray, R_res: np.ndarray, w_prec: np.ndarray | None = None,
    *, include_quad: bool = True,
) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 10:
        return np.zeros(p, dtype=np.float64)
    wp = np.ones(n, dtype=np.float64) if w_prec is None else w_prec
    w2 = wp * (W_res * W_res)
    w2s = float(np.sum(w2))
    if w2s < 1e-12:
        return np.zeros(p, dtype=np.float64)
    e_res = R_res - W_res * float(np.dot(wp * W_res, R_res) / w2s)
    e_var = max(float(np.mean(wp * (e_res * e_res))), 1e-12)
    we = wp * W_res * e_res

    def _sc(B: np.ndarray) -> np.ndarray:
        Bc = B - np.mean(B, axis=0, keepdims=True)
        num, den = Bc.T @ we, e_var * ((Bc * Bc).T @ w2)
        return np.divide(num * num, np.maximum(den, 1e-12), out=np.zeros(p), where=den > 1e-12)

    s1 = _sc(X)
    return np.maximum(s1, 0.7 * _sc(X * X)) if include_quad else s1


def _universal_screen_cols(
    X: np.ndarray, scores: np.ndarray, *, mult: float = 1.5, min_k: int = 3, max_k: int = 24
) -> np.ndarray:
    """Smooth log(p)-universal column selector with sign-flip & permutation-invariant tie-breaking."""
    p = len(scores)
    if p == 0:
        return np.empty(0, dtype=np.int64)
    keys = _canonical_col_keys(X, sign_canonicalize=True)
    k_lo, thr = min(int(min_k), p), float(mult) * math.log(max(p, 2))
    ord_s = sorted(range(p), key=lambda j: (-round(float(scores[j]), 7), keys[j]))
    above = [j for j in ord_s if float(scores[j]) >= thr]
    return np.sort(np.asarray(above[: int(max_k)] if len(above) >= k_lo else ord_s[:k_lo], dtype=np.int64))


def _smooth_ard_weights(scores: np.ndarray) -> np.ndarray:
    """Continuous universal James-Stein ARD weights (zero hard p-cutoff cliffs)."""
    p = len(scores)
    if p == 0:
        return np.empty(0, dtype=np.float64)
    s = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    js = np.maximum(1.0 - (1.4 * math.log(max(p, 2))) / np.maximum(s, 1e-12), 0.0)
    sig = float(np.sum(js))
    if sig <= 1e-6:
        w = 1.0 + 0.35 * np.sqrt(s)
        return w / float(np.sum(w))
    floor = min(0.25, 2.0 / (float(p) + 2.0))
    w = (1.0 - floor) * (js / sig) + floor * (1.0 / float(p))
    return w / float(np.sum(w))


# ---------------------------------------------------------------------------
# 2. Exact Lemma 4.3 Multi-Block FWL Ridge & Unified Block-FWL Logistic
# ---------------------------------------------------------------------------


def _fit_ridge_loocv_single(
    X: np.ndarray, y: np.ndarray, *, sample_weight: np.ndarray | None = None,
    allow_null: bool = True, n_grid: int = 15,
) -> tuple[float, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Exact weighted LOO-CV Ridge with unpenalized intercept (zero O(n^3) traps)."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws, sw = float(np.sum(w)), np.sqrt(w)
    y_mean = float((w @ y) / ws)
    yc, h0 = (y - y_mean) * sw, w / ws
    null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / ws)
    if p == 0 or float(np.sum(yc * yc)) < 1e-16:
        return y_mean, np.zeros(p), float("inf"), null_loo, np.zeros(n), np.zeros(n)

    col_map: np.ndarray | None = None
    X_use = X
    if p > n and n > 1200:
        sc = _univariate_t_scores(X, y, sample_weight=w)
        col_map = np.sort(np.argsort(-np.round(sc, 8), kind="mergesort")[: min(p, 512)])
        X_use = X[:, col_map]
    x_mean = (w @ X_use) / ws
    Xc = (X_use - x_mean[None, :]) * sw[:, None]
    lam_grid = np.geomspace(1e-2, 1e5, n_grid) * max(ws / max(n, 1), 1e-6)
    best_loo, best_lam = (null_loo if allow_null else float("inf")), float("inf")

    dual = n <= X_use.shape[1]
    evals, eigv = np.linalg.eigh((Xc @ Xc.T) if dual else (Xc.T @ Xc))
    evals = np.maximum(evals, 0.0)
    B = eigv if dual else (Xc @ eigv)
    bty, B2 = B.T @ yc, B * B
    for lam in lam_grid:
        filt = (evals / (evals + lam)) if dual else (1.0 / (evals + lam))
        h_tot = np.clip(h0 + B2 @ filt, 0.0, 1.0 - 1e-6)
        loo = float(np.sum(((yc - B @ (filt * bty)) / (1.0 - h_tot)) ** 2) / ws)
        if loo < best_loo:
            best_loo, best_lam = loo, float(lam)
    if not np.isfinite(best_lam):
        return y_mean, np.zeros(p), float("inf"), null_loo, np.zeros(n), np.zeros(n)
    inv_d = 1.0 / (evals + best_lam)
    filt = (evals * inv_d) if dual else inv_d
    h_f, yhat = B2 @ filt, B @ (filt * bty)
    coef_use = (Xc.T @ (eigv @ (bty * inv_d))) if dual else (eigv @ (bty * inv_d))
    if col_map is None:
        coef = coef_use
    else:
        coef = np.zeros(p, dtype=np.float64)
        coef[col_map] = coef_use
    return float(y_mean - np.dot(x_mean, coef_use)), coef, best_lam, best_loo, h_f, yhat


@dataclass
class BlockFWLRidgeModel:
    block_order: tuple[str, ...]
    intercept: float
    block_means: list[np.ndarray]
    fwl_projs: list[np.ndarray | None]
    coefs: list[np.ndarray]
    lambdas: list[float]
    loo_mse: float
    primary_fwl: bool

    def _centered_blocks(self, bf: _BlockBundle) -> list[np.ndarray]:
        out, B0_c = [], None
        for m, key in enumerate(self.block_order):
            Bm_c = bf.blocks[key] - self.block_means[m][None, :]
            if m == 0:
                B0_c = Bm_c
            elif self.primary_fwl and self.fwl_projs[m] is not None and B0_c is not None:
                Bm_c = Bm_c - B0_c @ self.fwl_projs[m]
            out.append(Bm_c)
        return out

    def predict(self, bf: _BlockBundle) -> np.ndarray:
        pred = np.full(bf.n_rows, self.intercept, dtype=np.float64)
        for m, Bm_c in enumerate(self._centered_blocks(bf)):
            if np.isfinite(self.lambdas[m]) and self.coefs[m].size > 0:
                pred = pred + Bm_c @ self.coefs[m]
        return pred

    def build_scaled_matrix(self, bf: _BlockBundle) -> tuple[np.ndarray, float]:
        active = [lam for lam in self.lambdas if np.isfinite(lam) and lam > 0.0]
        cent = self._centered_blocks(bf)
        if not active:
            return np.ascontiguousarray(cent[0]), 10.0
        lam_ref = min(active)
        parts = [
            Bm_c * math.sqrt(max(lam_ref / max(self.lambdas[m], 1e-8), 1e-6))
            for m, Bm_c in enumerate(cent)
            if np.isfinite(self.lambdas[m]) and Bm_c.shape[1] > 0
        ]
        if not parts:
            return np.zeros((bf.n_rows, 0), dtype=np.float64), lam_ref
        return np.ascontiguousarray(parts[0] if len(parts) == 1 else np.hstack(parts)), lam_ref


def _eval_multiblock_extra_loo(
    B_list: list[np.ndarray], lambdas: list[float], r1: np.ndarray,
    h_base: np.ndarray, w_sum: float, K_cache: list[np.ndarray | None],
) -> tuple[float, list[np.ndarray]]:
    """Exact Lemma 4.3 joint-hat LOO-CV MSE (primal P <= n, dual P > n)."""
    n = len(r1)
    active = [m for m, lam in enumerate(lambdas) if np.isfinite(lam) and B_list[m].shape[1] > 0]
    coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_list]
    if not active:
        return float(np.sum((r1 / np.maximum(1.0 - h_base, 1e-6)) ** 2) / w_sum), coefs

    p_act = sum(B_list[m].shape[1] for m in active)
    if p_act <= n or n > 1200:
        Xs = np.hstack([B_list[m] / math.sqrt(lambdas[m]) for m in active])
        G = Xs.T @ Xs
        G[np.diag_indices_from(G)] += 1.0
        try:
            L, _ = cho_factor(G, lower=True, check_finite=False)
            Z = solve_triangular(L, Xs.T, lower=True, check_finite=False)
            zr = Z @ r1
            yhat, h_ext, beta_s = Z.T @ zr, np.sum(Z * Z, axis=0), solve_triangular(L.T, zr, lower=False, check_finite=False)
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(G)
            inv_d = 1.0 / np.maximum(ev, 1e-10)
            XV = Xs @ V
            xtr = XV.T @ r1
            yhat, h_ext, beta_s = XV @ (xtr * inv_d), (XV * XV) @ inv_d, V @ (xtr * inv_d)
        h_tot = np.clip(h_base + h_ext, 0.0, 1.0 - 1e-6)
        pos = 0
        for m in active:
            pm = B_list[m].shape[1]
            coefs[m] = beta_s[pos : pos + pm] / math.sqrt(lambdas[m])
            pos += pm
        return float(np.sum(((r1 - yhat) / (1.0 - h_tot)) ** 2) / w_sum), coefs

    A = np.eye(n, dtype=np.float64)
    for m in active:
        if K_cache[m] is None:
            K_cache[m] = B_list[m] @ B_list[m].T
        A += K_cache[m] / lambdas[m]  # type: ignore[operator]
    try:
        L, _ = cho_factor(A, lower=True, check_finite=False)
        alpha = cho_solve((L, True), r1, check_finite=False)
        Linv = solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
        ainv_diag = np.sum(Linv * Linv, axis=0)
    except np.linalg.LinAlgError:
        ev, U = np.linalg.eigh(A)
        inv_d = 1.0 / np.maximum(ev, 1e-10)
        alpha, ainv_diag = U @ (inv_d * (U.T @ r1)), (U * U) @ inv_d
    for m in active:
        coefs[m] = (B_list[m].T @ alpha) / lambdas[m]
    return float(np.sum((alpha / np.maximum(ainv_diag - h_base, 1e-6)) ** 2) / w_sum), coefs


def _coord_select_blocks(
    B_list: list[np.ndarray], cand_indices: Sequence[int], r1: np.ndarray,
    h_base: np.ndarray, w_sum: float, lam_grid: np.ndarray,
    init_lams: list[float], init_loo: float, init_coefs: list[np.ndarray], tol: float,
) -> tuple[list[float], float, list[np.ndarray]]:
    lams, best_loo, best_coefs = list(init_lams), init_loo, list(init_coefs)
    K_cache: list[np.ndarray | None] = [None] * len(B_list)
    for m in cand_indices:
        if B_list[m].shape[1] == 0:
            continue
        cur, bm_loo, bm_lam, bm_all = lams[m], best_loo, lams[m], best_coefs
        for lam in [float("inf")] + [float(x) for x in lam_grid]:
            if lam == cur:
                continue
            trial = list(lams)
            trial[m] = lam
            loo_t, c_t = _eval_multiblock_extra_loo(B_list, trial, r1, h_base, w_sum, K_cache)
            if loo_t < bm_loo * (1.0 - tol if (not np.isfinite(cur) and np.isfinite(lam)) else 1.0):
                bm_loo, bm_lam, bm_all = loo_t, lam, c_t
        if bm_lam != cur:
            lams[m], best_loo, best_coefs = bm_lam, bm_loo, bm_all
    return lams, best_loo, best_coefs


def _fit_block_fwl_ridge(
    bf: _BlockBundle, y: np.ndarray, *, sample_weight: np.ndarray | None = None,
    allow_null_primary: bool = True, extra_block_improve_tol: float = 1e-3,
) -> BlockFWLRidgeModel:
    """Exact Multi-Block FWL Ridge with Lemma 4.3 joint-hat LOO-CV block selection."""
    order, n = bf.block_order, bf.n_rows
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws, sw = float(np.sum(w)), np.sqrt(w)
    y_mean, yc, h0 = float((w @ y) / ws), (y - float((w @ y) / ws)) * sw, w / ws
    scale = max(ws / max(n, 1), 1e-6)

    block_means = [(w @ bf.blocks[k]) / ws if bf.blocks[k].shape[1] else np.zeros(0) for k in order]
    B_w = [(bf.blocks[k] - mu[None, :]) * sw[:, None] if bf.blocks[k].shape[1] else bf.blocks[k] for k, mu in zip(order, block_means)]

    has_prot = order[0] == "manual" and bf.blocks[order[0]].shape[1] > 0
    if not has_prot and len(order) > 1:
        null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / ws)
        lams, coefs = [float("inf")] * len(order), [np.zeros(B.shape[1]) for B in B_w]
        standalone = []
        for m in range(len(order)):
            if B_w[m].shape[1] == 0:
                continue
            _, cm, lm, lo, _, _ = _fit_ridge_loocv_single(bf.blocks[order[m]], y, sample_weight=w, allow_null=allow_null_primary, n_grid=11)
            if np.isfinite(lm) and (lo < null_loo * (1.0 - extra_block_improve_tol) or not allow_null_primary):
                standalone.append((lo, m, lm, cm))
        best_loo = null_loo
        if standalone:
            standalone.sort(key=lambda t: t[0])
            best_loo, b_m, lams[b_m], coefs[b_m] = standalone[0]
            lams, best_loo, coefs = _coord_select_blocks(
                B_w, [t[1] for t in standalone[1:5]], yc, h0, ws,
                np.geomspace(0.2, 5e4, 8) * scale, lams, best_loo, coefs, extra_block_improve_tol,
            )
        return BlockFWLRidgeModel(order, y_mean, block_means, [None] * len(order), coefs, lams, best_loo, False)

    _, c0, lam0, loo0, h_f0, yhat0 = _fit_ridge_loocv_single(bf.blocks[order[0]], y, sample_weight=w, allow_null=allow_null_primary)
    if len(order) == 1:
        return BlockFWLRidgeModel(order, y_mean, block_means, [None], [c0], [lam0], loo0, False)

    B0_w, p0 = B_w[0], B_w[0].shape[1]
    use_fwl = 0 < p0 <= int(0.45 * n)
    fwl_projs: list[np.ndarray | None] = [None]
    B_ext: list[np.ndarray] = []
    if use_fwl:
        G0 = B0_w.T @ B0_w
        G0[np.diag_indices_from(G0)] += 1e-7 * max(float(np.trace(G0)) / max(p0, 1), 1.0)
        try:
            cf0 = cho_factor(G0, lower=True, check_finite=False)
            for m in range(1, len(order)):
                Cm = cho_solve(cf0, B0_w.T @ B_w[m], check_finite=False)
                fwl_projs.append(Cm)
                B_ext.append(B_w[m] - B0_w @ Cm)
        except np.linalg.LinAlgError:
            use_fwl = False
    if not use_fwl:
        fwl_projs, B_ext = [None] * len(order), list(B_w[1:])

    ext_lams, best_loo, ext_coefs = _coord_select_blocks(
        B_ext, range(len(B_ext)), yc - yhat0, h0 + h_f0, ws, np.geomspace(0.5, 1e5, 7) * scale,
        [float("inf")] * len(B_ext), loo0, [np.zeros(B.shape[1]) for B in B_ext], extra_block_improve_tol,
    )
    return BlockFWLRidgeModel(order, y_mean, block_means, fwl_projs, [c0] + ext_coefs, [lam0] + ext_lams, best_loo, use_fwl)


def _fit_l2_logistic_exact(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 24, tol: float = 1e-6) -> tuple[float, np.ndarray]:
    """Unified L2-logistic solver (exact Newton for p <= 64, Cython L-BFGS for wide p)."""
    n, p = X.shape
    y_f = np.asarray(y, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y_f), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y_f)) < 1e-12:
        return b0, np.zeros(p, dtype=np.float64)
    lam_eff = max(float(lam), 1e-4)
    if p > 64:
        y_int = (y_f > 0.5).astype(np.int64)
        if np.unique(y_int).size < 2:
            return b0, np.zeros(p, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(penalty="l2", C=1.0 / lam_eff, solver="lbfgs", max_iter=max(100, max_iter * 6), tol=tol).fit(X, y_int)
        return float(clf.intercept_[0]), np.asarray(clf.coef_[0], dtype=np.float64).copy()

    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    beta, pen = np.zeros(p + 1, dtype=np.float64), np.full(p + 1, lam_eff, dtype=np.float64)
    beta[0], pen[0] = b0, 1e-8

    def obj(b: np.ndarray) -> float:
        eta = np.clip(Xa @ b, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y_f * eta) + 0.5 * np.sum(pen * b * b))

    cur = obj(beta)
    for _ in range(max_iter):
        mu = expit(np.clip(Xa @ beta, -30.0, 30.0))
        grad = Xa.T @ (mu - y_f) + pen * beta
        if float(np.max(np.abs(grad))) < tol:
            break
        H = (Xa * np.maximum(mu * (1.0 - mu), 1e-8)[:, None]).T @ Xa
        H[np.diag_indices_from(H)] += pen
        try:
            step = cho_solve(cho_factor(H, lower=True, check_finite=False), grad, check_finite=False)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        dec = float(np.dot(grad, step))
        if dec <= 0.0:
            break
        ss = 1.0
        while ss >= 1e-6:
            cand = beta - ss * step
            val = obj(cand)
            if np.isfinite(val) and val <= cur - 1e-4 * ss * dec:
                beta, cur = cand, val
                break
            ss *= 0.5
        else:
            break
    return float(beta[0]), beta[1:].copy()


def _fit_l2_logistic_cv(
    X: np.ndarray, y: np.ndarray, inner_folds: np.ndarray, lam_grid: tuple[float, ...] = (120.0, 20.0, 4.0, 0.8),
) -> tuple[float, np.ndarray]:
    if X.shape[1] == 0 or float(np.std(y)) < 1e-12:
        return _fit_l2_logistic_exact(X, y, 10.0)
    uniq = np.unique(inner_folds)
    best_ll, best_lam = float("inf"), lam_grid[len(lam_grid) // 2]
    if len(uniq) >= 2:
        for lam in lam_grid:
            oof = np.empty(len(y), dtype=np.float64)
            for k in uniq:
                tr, va = inner_folds != k, inner_folds == k
                b0, w = _fit_l2_logistic_exact(X[tr], y[tr], lam=lam, max_iter=15, tol=1e-4)
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            ll = _logloss(y, oof)
            if ll < best_ll:
                best_ll, best_lam = ll, lam
    return _fit_l2_logistic_exact(X, y, lam=best_lam, max_iter=28, tol=1e-6)


def _fit_block_fwl_logistic(
    bf_tr: _BlockBundle, bf_va: _BlockBundle, bf_q: _BlockBundle, y_tr: np.ndarray, inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, BlockFWLRidgeModel]:
    fwl_m = _fit_block_fwl_ridge(bf_tr, y_tr, allow_null_primary=True)
    X_tr_s, lam_ref = fwl_m.build_scaled_matrix(bf_tr)
    X_va_s, _ = fwl_m.build_scaled_matrix(bf_va)
    X_q_s, _ = fwl_m.build_scaled_matrix(bf_q)
    base = float(np.clip(lam_ref * 0.25, 0.25, 80.0))
    b0, w = _fit_l2_logistic_cv(X_tr_s, y_tr, inner_folds, lam_grid=(base * 8.0, base * 2.0, base * 0.5, base * 0.15))
    return (
        np.clip(expit(np.clip(b0 + X_va_s @ w, -30.0, 30.0)), _EPS, 1.0 - _EPS),
        np.clip(expit(np.clip(b0 + X_q_s @ w, -30.0, 30.0)), _EPS, 1.0 - _EPS),
        fwl_m,
    )


# ---------------------------------------------------------------------------
# 3. Relaxed Sparse L1/JS-ISIS, Universal Pair+Spline, Nystrom, LGB & MR-Huber
# ---------------------------------------------------------------------------


def _fit_sparse_l1_logistic(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray,
    y_tr: np.ndarray, inner_folds: np.ndarray, *, swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalized Relaxed L1-Logistic (Meinshausen 2007)."""
    n_tr, p = X_tr.shape
    p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    if p == 0 or n_tr < 16 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], p_bar), np.full(X_q.shape[0], p_bar)
    ad = _CanonicalFeatureAdapter(max_cols=256)
    Xt_tr = ad.fit_transform(X_tr, scores=_univariate_t_scores(X_tr, y_tr))
    Xt_va, Xt_q, uniq = ad.transform(X_va), ad.transform(X_q), np.unique(inner_folds)
    c_grid = (0.025, 0.08, 0.25, 0.85, 2.5)

    def _fit_one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_int = (y_in > 0.5).astype(np.int64)
        if np.unique(y_int).size < 2:
            pb = float(np.clip(np.mean(y_in), 1e-4, 1.0 - 1e-4))
            return np.full(X_va.shape[0], pb), np.full(X_q.shape[0], pb)
        best_ll, best_cfg = float("inf"), (c_grid[2], False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(uniq) >= 2:
                for cv in c_grid:
                    oof_raw, oof_rel = np.empty(n_tr), np.empty(n_tr)
                    for ik in uniq:
                        itr, iva = inner_folds != ik, inner_folds == ik
                        if np.unique(y_int[itr]).size < 2:
                            oof_raw[iva] = oof_rel[iva] = float(np.mean(y_int[itr]))
                            continue
                        clf = LogisticRegression(penalty="l1", C=cv, solver="liblinear", max_iter=200, tol=1e-4, random_state=0).fit(Xt_tr[itr], y_int[itr])
                        oof_raw[iva] = clf.predict_proba(Xt_tr[iva])[:, 1]
                        sup = np.where(np.abs(clf.coef_[0]) > 1e-6)[0]
                        if 1 <= len(sup) <= min(40, int(np.sum(itr)) // 4):
                            b0_r, w_r = _fit_l2_logistic_exact(Xt_tr[itr][:, sup], y_in[itr], lam=1.5, max_iter=15, tol=1e-4)
                            oof_rel[iva] = expit(np.clip(b0_r + Xt_tr[iva][:, sup] @ w_r, -30.0, 30.0))
                        else:
                            oof_rel[iva] = oof_raw[iva]
                    for rel_f, oof in ((False, oof_raw), (True, oof_rel)):
                        ll = _logloss(y_in, oof)
                        if ll < best_ll:
                            best_ll, best_cfg = ll, (cv, rel_f)
            clf_f = LogisticRegression(penalty="l1", C=best_cfg[0], solver="liblinear", max_iter=400, tol=1e-6, random_state=0).fit(Xt_tr, y_int)
            sup = np.where(np.abs(clf_f.coef_[0]) > 1e-6)[0]
            if best_cfg[1] and 1 <= len(sup) <= min(48, n_tr // 3):
                b0_r, w_r = _fit_l2_logistic_exact(Xt_tr[:, sup], y_in, lam=1.5, max_iter=25, tol=1e-6)
                return (
                    np.clip(expit(np.clip(b0_r + Xt_va[:, sup] @ w_r, -30.0, 30.0)), _EPS, 1.0 - _EPS),
                    np.clip(expit(np.clip(b0_r + Xt_q[:, sup] @ w_r, -30.0, 30.0)), _EPS, 1.0 - _EPS),
                )
            return np.clip(clf_f.predict_proba(Xt_va)[:, 1], _EPS, 1.0 - _EPS), np.clip(clf_f.predict_proba(Xt_q)[:, 1], _EPS, 1.0 - _EPS)

    p1v, p1q = _fit_one(y_tr)
    if not swap_symmetrize:
        return p1v, p1q
    p0v, p0q = _fit_one(1.0 - y_tr)
    return 0.5 * (p1v + (1.0 - p0v)), 0.5 * (p1q + (1.0 - p0q))


def _fit_js_isis_ridge(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray, w: np.ndarray,
    *, c_thr: float = 1.35, rao_W: np.ndarray | None = None, rao_R: np.ndarray | None = None,
    rao_wp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-step Iterative Universal James-Stein Soft-Thresholded Ridge (Fan & Lv ISIS + DJ)."""
    n_tr, p = X_tr.shape
    is_rao = rao_W is not None and rao_R is not None
    if is_rao:
        wp = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
        w_eff = wp * (rao_W * rao_W)
        ws = max(float(np.sum(w_eff)), 1e-12)
        xm, psi0 = (w_eff @ X_tr) / ws, float(np.dot(wp * rao_W, rao_R) / ws)
        sw_r = np.sqrt(wp)
        Z_all, u_all = (X_tr - xm[None, :]) * (sw_r * rao_W)[:, None], sw_r * (rao_R - rao_W * psi0)
        sc1 = _cate_rao_scores(X_tr, rao_W, rao_R, wp, include_quad=False)
    else:
        w_eff, ws = w, max(float(np.sum(w)), 1e-12)
        xm, psi0, sw = (w_eff @ X_tr) / ws, float((w_eff @ y_tr) / ws), np.sqrt(w_eff)
        Z_all, u_all = (X_tr - xm[None, :]) * sw[:, None], (y_tr - psi0) * sw
        sc1 = _univariate_t_scores(X_tr, y_tr, sample_weight=w_eff) ** 2

    thr, keys = c_thr * math.log(max(p, 2)), _canonical_col_keys(X_tr, sign_canonicalize=True)
    lam = max(4.0 * (ws / max(n_tr, 1)), 0.02 * ws)

    def _js_w(sc: np.ndarray) -> np.ndarray:
        wc = np.sqrt(np.maximum(1.0 - thr / np.maximum(sc, 1e-12), 0.0))
        if float(np.max(wc)) <= 1e-6:
            wc = np.zeros(p, dtype=np.float64)
            wc[sorted(range(p), key=lambda j: (-round(float(sc[j]), 7), keys[j]))[: min(2, p)]] = 0.30
        return wc

    w1 = _js_w(sc1)
    act1 = np.where(w1 > 1e-6)[0]
    cb1 = _solve_ridge_system(Z_all[:, act1] * w1[None, act1], u_all, lam)
    res1 = u_all - (Z_all[:, act1] * w1[None, act1]) @ cb1
    if is_rao:
        assert rao_W is not None
        sc2 = _cate_rao_scores(X_tr, rao_W, (res1 / np.maximum(sw_r, 1e-12)) + rao_W * psi0, wp, include_quad=False)
    else:
        sc2 = _univariate_t_scores(X_tr, psi0 + res1 / np.maximum(np.sqrt(w_eff), 1e-12), sample_weight=w_eff) ** 2
    w2 = np.maximum(w1, _js_w(sc2))
    act2 = np.where(w2 > 1e-6)[0]
    coef = np.zeros(p, dtype=np.float64)
    coef[act2] = w2[act2] * _solve_ridge_system(Z_all[:, act2] * w2[None, act2], u_all, lam)
    return psi0 + (X_tr - xm[None, :]) @ coef, psi0 + (X_va - xm[None, :]) @ coef, psi0 + (X_q - xm[None, :]) @ coef


def _fit_sparse_elasticnet(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray, inner_folds: np.ndarray,
    *, sample_weight: np.ndarray | None = None, l1_ratio: float = 0.80, allow_null: bool = True,
    rao_W: np.ndarray | None = None, rao_R: np.ndarray | None = None, rao_wp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalized Sparse Linear Expert: 2-step Universal JS-ISIS Ridge + SIS/ElasticNet blend."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws = float(np.sum(w))
    y_mean = float((w @ y_tr) / ws)
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, y_mean), np.full(X_va.shape[0], y_mean), np.full(X_q.shape[0], y_mean)

    is_rao = rao_W is not None and rao_R is not None
    sc_init = _cate_rao_scores(X_tr, rao_W, rao_R, rao_wp, include_quad=False) if is_rao else (_univariate_t_scores(X_tr, y_tr, sample_weight=w) ** 2)
    ad = _CanonicalFeatureAdapter(max_cols=256)
    Xt_tr = ad.fit_transform(X_tr, scores=sc_init if p > 256 else None)
    Xt_va, Xt_q, uniq = ad.transform(X_va), ad.transform(X_q), np.unique(inner_folds)
    if len(uniq) < 2:
        return _fit_js_isis_ridge(Xt_tr, Xt_va, Xt_q, y_tr, w, c_thr=1.50, rao_W=rao_W, rao_R=rao_R, rao_wp=rao_wp)

    cand_oof, cand_info = [], []
    if allow_null:
        cand_oof.append(np.full(n_tr, y_mean, dtype=np.float64))
        cand_info.append(("null", None))
    for c_thr in (1.35, 1.75):
        oof_js = np.empty(n_tr, dtype=np.float64)
        for ik in uniq:
            itr, iva = inner_folds != ik, inner_folds == ik
            _, oof_js[iva], _ = _fit_js_isis_ridge(
                Xt_tr[itr], Xt_tr[iva], Xt_tr[:1], y_tr[itr], w[itr], c_thr=c_thr,
                rao_W=rao_W[itr] if is_rao else None, rao_R=rao_R[itr] if is_rao else None,
                rao_wp=rao_wp[itr] if (is_rao and rao_wp is not None) else None,
            )
        cand_oof.append(oof_js)
        cand_info.append(("js_isis", c_thr))

    if is_rao:
        wp_u = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
        w2_u = wp_u * (rao_W * rao_W)
        ws_u, sw_u = max(float(np.sum(w2_u)), 1e-12), np.sqrt(wp_u)
        xm_u, psi0_u = (w2_u @ Xt_tr) / ws_u, float(np.dot(wp_u * rao_W, rao_R) / ws_u)
        Z_r, u_r = (Xt_tr - xm_u[None, :]) * (sw_u * rao_W)[:, None], sw_u * (rao_R - rao_W * psi0_u)
        oof_us = np.empty(n_tr, dtype=np.float64)
        for ik in uniq:
            itr, iva = inner_folds != ik, inner_folds == ik
            sel = _universal_screen_cols(Xt_tr[itr], _cate_rao_scores(Xt_tr[itr], rao_W[itr], rao_R[itr], wp_u[itr], include_quad=False), mult=1.65, min_k=3, max_k=24)
            ws_i = max(float(np.sum(w2_u[itr])), 1e-12)
            xm_i, psi_i = (w2_u[itr] @ Xt_tr[itr][:, sel]) / ws_i, float(np.dot(wp_u[itr] * rao_W[itr], rao_R[itr]) / ws_i)
            cb = _solve_ridge_system((Xt_tr[itr][:, sel] - xm_i[None, :]) * (sw_u[itr] * rao_W[itr])[:, None], sw_u[itr] * (rao_R[itr] - rao_W[itr] * psi_i), max(4.0 * (ws_i / max(int(np.sum(itr)), 1)), 0.02 * ws_i))
            oof_us[iva] = psi_i + (Xt_tr[iva][:, sel] - xm_i[None, :]) @ cb
        cand_oof.append(oof_us)
        cand_info.append(("univ_sis", 1.65))
        w_blend = _solve_simplex_mse(np.column_stack(cand_oof) * rao_W[:, None], rao_R, sample_weight=wp_u, l2_reg=1e-3)
    else:
        xm_u = (w @ Xt_tr) / ws
        corr_max = float(np.max(np.abs((Xt_tr - xm_u[None, :]).T @ (w * (y_tr - y_mean))))) / max(ws * l1_ratio, 1e-12)
        if corr_max >= 1e-10:
            alpha_grid = corr_max * np.array([0.55, 0.25, 0.10], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                models = {int(ik): ElasticNet(alpha=float(alpha_grid[0]), l1_ratio=l1_ratio, max_iter=500, tol=1e-4, warm_start=True) for ik in uniq}
                for alpha in alpha_grid:
                    oof_en = np.empty(n_tr, dtype=np.float64)
                    for ik in uniq:
                        itr, iva = inner_folds != ik, inner_folds == ik
                        en = models[int(ik)]
                        en.alpha = float(alpha)
                        en.fit(Xt_tr[itr], y_tr[itr], sample_weight=w[itr])
                        oof_en[iva] = en.predict(Xt_tr[iva])
                    cand_oof.append(oof_en)
                    cand_info.append(("enet", float(alpha)))
        w_blend = _solve_simplex_mse(np.column_stack(cand_oof), y_tr, sample_weight=w, l2_reg=1e-3)

    pt_o, pv_o, pq_o = np.zeros(n_tr), np.zeros(X_va.shape[0]), np.zeros(X_q.shape[0])
    for idx_c, (kind, cfg) in enumerate(cand_info):
        wc = float(w_blend[idx_c])
        if wc <= 1e-4:
            continue
        if kind == "null":
            pt_o += wc * y_mean
            pv_o += wc * y_mean
            pq_o += wc * y_mean
        elif kind == "js_isis":
            pt, pv, pq = _fit_js_isis_ridge(Xt_tr, Xt_va, Xt_q, y_tr, w, c_thr=float(cfg), rao_W=rao_W, rao_R=rao_R, rao_wp=rao_wp)
            pt_o, pv_o, pq_o = pt_o + wc * pt, pv_o + wc * pv, pq_o + wc * pq
        elif kind == "univ_sis":
            assert rao_W is not None and rao_R is not None
            sel = _universal_screen_cols(Xt_tr, _cate_rao_scores(Xt_tr, rao_W, rao_R, wp_u, include_quad=False), mult=float(cfg), min_k=3, max_k=24)
            cb = _solve_ridge_system(Z_r[:, sel], u_r, max(4.0 * (ws_u / max(n_tr, 1)), 0.02 * ws_u))
            pt_o += wc * (psi0_u + (Xt_tr[:, sel] - xm_u[sel][None, :]) @ cb)
            pv_o += wc * (psi0_u + (Xt_va[:, sel] - xm_u[sel][None, :]) @ cb)
            pq_o += wc * (psi0_u + (Xt_q[:, sel] - xm_u[sel][None, :]) @ cb)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                en_f = ElasticNet(alpha=float(cfg), l1_ratio=l1_ratio, max_iter=1000, tol=1e-5).fit(Xt_tr, y_tr, sample_weight=w)
                pt_o += wc * np.asarray(en_f.predict(Xt_tr), float)
                pv_o += wc * np.asarray(en_f.predict(Xt_va), float)
                pq_o += wc * np.asarray(en_f.predict(Xt_q), float)
    return pt_o, pv_o, pq_o


def _scan_2way_pairs(
    X_tr: np.ndarray, rel_scores: np.ndarray, score_vec_tr: np.ndarray,
    *, max_scan: int = 32, thr_mult: float = 1.5, min_thr: float = 1.85,
) -> tuple[np.ndarray, list[tuple[float, tuple[float, ...], tuple[float, ...], int, int]]]:
    """Universal-threshold 2-way pair scanner shared by interaction boost & spline basis."""
    p = X_tr.shape[1]
    keys = _canonical_col_keys(X_tr, sign_canonicalize=True)
    if p > max_scan:
        scan_idx = np.sort(np.asarray(sorted(range(p), key=lambda j: (-round(float(rel_scores[j]), 7), keys[j]))[:max_scan], dtype=np.int64))
    else:
        scan_idx = np.arange(p, dtype=np.int64)
    d_s = len(scan_idx)
    if d_s < 2:
        return scan_idx, []
    thr = max(min_thr, math.sqrt(thr_mult * math.log(float(max(d_s * (d_s - 1) // 2, 2)))))
    Xc = X_tr[:, scan_idx] - np.mean(X_tr[:, scan_idx], axis=0, keepdims=True)
    wr = score_vec_tr - float(np.mean(score_vec_tr))
    sk = [keys[int(idx)] for idx in scan_idx]
    hits_all: list[tuple[float, tuple[float, ...], tuple[float, ...], int, int]] = []
    for i in range(d_s - 1):
        Pi = Xc[:, i : i + 1] * Xc[:, i + 1 :]
        Pi -= np.mean(Pi, axis=0, keepdims=True)
        prod = wr[:, None] * Pi
        tvs = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
        for off in np.where(tvs >= thr)[0]:
            j = i + 1 + int(off)
            kp = (sk[i], sk[j]) if sk[i] <= sk[j] else (sk[j], sk[i])
            hits_all.append((float(tvs[off]), kp[0], kp[1], i, j))
    hits_all.sort(key=lambda t: (-round(t[0], 7), t[1], t[2]))
    return scan_idx, hits_all


def _interaction_augmented_scores(
    X_tr: np.ndarray, marg_scores: np.ndarray, score_vec_tr: np.ndarray, *, max_scan: int = 32
) -> np.ndarray:
    """Augment marginal scores with universal-threshold 2-way pair t^2 scores (catches pure XOR)."""
    aug = np.maximum(np.asarray(marg_scores, dtype=np.float64), 0.0).copy()
    if X_tr.shape[1] < 2 or X_tr.shape[0] < 14:
        return aug
    scan_idx, hits = _scan_2way_pairs(X_tr, aug, score_vec_tr, max_scan=max_scan, thr_mult=1.6, min_thr=2.0)
    for t_val, _, _, i, j in hits:
        t2 = t_val * t_val
        gi, gj = int(scan_idx[i]), int(scan_idx[j])
        if t2 > aug[gi]:
            aug[gi] = t2
        if t2 > aug[gj]:
            aug[gj] = t2
    return aug


def _build_pair_spline_basis(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, score_vec_tr: np.ndarray, rel_scores: np.ndarray,
    *, max_scan: int = 32, max_lin: int = 20, max_pairs: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-screened [linear, universal-screened even splines, universal-screened 2-way pairs]."""
    n_tr, p = X_tr.shape
    if p == 0:
        return np.zeros((n_tr, 0)), np.zeros((X_va.shape[0], 0)), np.zeros((X_q.shape[0], 0))
    scan_idx, scored_p = _scan_2way_pairs(X_tr, rel_scores, score_vec_tr, max_scan=max_scan, thr_mult=1.5, min_thr=1.85)
    Xs_tr, Xs_va, Xs_q = X_tr[:, scan_idx], X_va[:, scan_idx], X_q[:, scan_idx]
    d_s = Xs_tr.shape[1]

    min_k_lin = max(4, int(round(20.0 / (1.0 + float(p) / 48.0))))
    lin_global = _universal_screen_cols(X_tr, rel_scores, mult=1.5, min_k=min_k_lin, max_k=max_lin)
    scan_pos = {int(c): i for i, c in enumerate(scan_idx)}
    lin_idx = np.sort(np.asarray([scan_pos[int(c)] for c in lin_global if int(c) in scan_pos], dtype=np.int64))
    if len(lin_idx) == 0:
        lin_idx = np.arange(min(4, d_s), dtype=np.int64)

    wr = score_vec_tr - float(np.mean(score_vec_tr))
    is_bin, _ = _binary_col_mask(Xs_tr)
    sp_tr, sp_va, sp_q = [], [], []
    c_tr, c_va, c_q = [], [], []
    for j in (int(j) for j in lin_idx if not is_bin[j]):
        xt, xv, xq = Xs_tr[:, j], Xs_va[:, j], Xs_q[:, j]
        at, av, aq = np.abs(xt), np.abs(xv), np.abs(xq)
        q67 = float(np.quantile(at, 0.67))
        for ft, fv, fq in ((xt * xt, xv * xv, xq * xq), (at, av, aq), (np.maximum(at - q67, 0.0), np.maximum(av - q67, 0.0), np.maximum(aq - q67, 0.0))):
            mu, sd = float(np.mean(ft)), float(np.std(ft))
            if sd > 1e-8:
                c_tr.append(np.clip((ft - mu) / sd, -8.0, 8.0))
                c_va.append(np.clip((fv - mu) / sd, -8.0, 8.0))
                c_q.append(np.clip((fq - mu) / sd, -8.0, 8.0))
    if c_tr:
        M_tr = np.column_stack(c_tr)
        prod = wr[:, None] * M_tr
        ts = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
        keep_sp = np.where(ts >= max(1.65, math.sqrt(1.6 * math.log(max(M_tr.shape[1], 2)))))[0]
        if len(keep_sp) > 0:
            ord_sp = keep_sp[np.argsort(-np.round(ts[keep_sp], 7), kind="mergesort")][:24]
            sp_tr, sp_va, sp_q = [M_tr[:, ord_sp]], [np.column_stack(c_va)[:, ord_sp]], [np.column_stack(c_q)[:, ord_sp]]

    pt_l, pv_l, pq_l = [], [], []
    for _, _, _, i, j in scored_p[:max_pairs]:
        pt, pv, pq = Xs_tr[:, i] * Xs_tr[:, j], Xs_va[:, i] * Xs_va[:, j], Xs_q[:, i] * Xs_q[:, j]
        mu, sd = float(np.mean(pt)), float(np.std(pt))
        if sd > 1e-8:
            pt_l.append(np.clip((pt - mu) / sd, -8.0, 8.0))
            pv_l.append(np.clip((pv - mu) / sd, -8.0, 8.0))
            pq_l.append(np.clip((pq - mu) / sd, -8.0, 8.0))

    parts_tr = [Xs_tr[:, lin_idx]] + sp_tr + ([np.column_stack(pt_l)] if pt_l else [])
    parts_va = [Xs_va[:, lin_idx]] + sp_va + ([np.column_stack(pv_l)] if pv_l else [])
    parts_q = [Xs_q[:, lin_idx]] + sp_q + ([np.column_stack(pq_l)] if pq_l else [])
    return (
        np.hstack(parts_tr) if len(parts_tr) > 1 else parts_tr[0],
        np.hstack(parts_va) if len(parts_va) > 1 else parts_va[0],
        np.hstack(parts_q) if len(parts_q) > 1 else parts_q[0],
    )


def _fit_pair_spline_model(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray, inner_folds: np.ndarray,
    *, is_binary: bool, sample_weight: np.ndarray | None = None,
    rel_scores: np.ndarray | None = None, score_vec_tr: np.ndarray | None = None, allow_null: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), np.full(X_q.shape[0], v)
    r_sc = _marginal_relevance_scores(X_tr, y_tr) if rel_scores is None else rel_scores
    F_tr, F_va, F_q = _build_pair_spline_basis(X_tr, X_va, X_q, w * (y_tr - ym) if score_vec_tr is None else score_vec_tr, r_sc)
    if F_tr.shape[1] == 0:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), np.full(X_q.shape[0], v)
    if is_binary:
        b0, c = _fit_l2_logistic_cv(F_tr, y_tr, inner_folds, lam_grid=(80.0, 16.0, 3.0, 0.6))
        return tuple(np.clip(expit(np.clip(b0 + F @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS) for F in (F_tr, F_va, F_q))  # type: ignore[return-value]
    b0, c, _, _, _, _ = _fit_ridge_loocv_single(F_tr, y_tr, sample_weight=w, allow_null=allow_null)
    return b0 + F_tr @ c, b0 + F_va @ c, b0 + F_q @ c


class _ScalableNystromKernelMap:
    """Adaptive Nystrom ARD-RBF or Poly2 kernel map (scales smoothly with sqrt(n))."""

    def __init__(self, kind: str = "rbf", gamma_scale: float = 1.0) -> None:
        self.kind, self.gamma_scale, self.gamma = kind, float(gamma_scale), 1.0
        self.sqrt_w, self.L, self.proj = np.empty(0), np.empty((0, 0)), np.empty((0, 0))

    def _kmat(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kind == "poly2":
            return (1.0 + A @ B.T) ** 2
        d2 = np.maximum(np.sum(A * A, axis=1, keepdims=True) + np.sum(B * B, axis=1, keepdims=True).T - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self.gamma * d2)

    def fit_transform(self, X: np.ndarray, ard_weights: np.ndarray | None = None) -> np.ndarray:
        n, p = X.shape
        if p == 0 or n < 6:
            self.proj = np.zeros((0, 0), dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        w = np.full(p, 1.0 / p) if ard_weights is None else np.maximum(ard_weights, 0.0)
        ws = float(np.sum(w))
        self.sqrt_w = np.sqrt(w / ws if ws > 1e-12 else np.full(p, 1.0 / p))
        Xw = X * self.sqrt_w[None, :]
        m = min(n, min(256, max(64, int(math.ceil(4.0 * math.sqrt(n))))))
        self.L = Xw[np.linspace(0, n - 1, m, dtype=np.int64)].copy()
        if self.kind == "rbf":
            a2 = np.sum(self.L * self.L, axis=1, keepdims=True)
            d2 = np.maximum(a2 + a2.T - 2.0 * (self.L @ self.L.T), 0.0)
            pos = d2[np.triu_indices(m, k=1)]
            pos = pos[pos > 1e-10]
            self.gamma = self.gamma_scale / max(float(np.median(pos)) if len(pos) else 1.0, 1e-4)
        K_ll = self._kmat(self.L, self.L)
        K_ll = 0.5 * (K_ll + K_ll.T)
        K_ll[np.diag_indices_from(K_ll)] += 1e-6
        ev, U = np.linalg.eigh(K_ll)
        ord_e = np.argsort(ev)[::-1]
        ev, U = ev[ord_e], U[:, ord_e]
        keep = ev > max(1e-6 * float(ev[0]), 1e-10)
        ev, U = ev[keep], U[:, keep]
        for j in range(U.shape[1]):
            if U[int(np.argmax(np.abs(U[:, j]))), j] < 0:
                U[:, j] *= -1.0
        self.proj = U / np.sqrt(ev)[None, :]
        return self._kmat(Xw, self.L) @ self.proj

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.zeros((X.shape[0], 0)) if self.proj.shape[1] == 0 else (self._kmat(X * self.sqrt_w[None, :], self.L) @ self.proj)


def _fit_nystrom_kernel_model(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray, inner_folds: np.ndarray,
    *, is_binary: bool, sample_weight: np.ndarray | None = None, ard_scores: np.ndarray | None = None,
    allow_null: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), np.full(X_q.shape[0], v)
    ard_w = _smooth_ard_weights(_marginal_relevance_scores(X_tr, y_tr) if ard_scores is None else ard_scores)
    kr, kp = _ScalableNystromKernelMap("rbf"), _ScalableNystromKernelMap("poly2")
    Zr_t, Zp_t = kr.fit_transform(X_tr, ard_w), kp.fit_transform(X_tr, ard_w)
    if Zr_t.shape[1] == 0 and Zp_t.shape[1] == 0:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), np.full(X_q.shape[0], v)

    def _sc(Zt: np.ndarray, Zv: np.ndarray, Zq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rms = max(float(np.sqrt(np.mean(Zt * Zt))), 1e-8) if Zt.shape[1] else 1.0
        return Zt / rms, Zv / rms, Zq / rms

    Zr_t, Zr_v, Zr_q = _sc(Zr_t, kr.transform(X_va), kr.transform(X_q))
    Zp_t, Zp_v, Zp_q = _sc(Zp_t, kp.transform(X_va), kp.transform(X_q))
    Phi_t = np.hstack([Zr_t, Zp_t]) if (Zr_t.shape[1] and Zp_t.shape[1]) else (Zr_t if Zr_t.shape[1] else Zp_t)
    Phi_v = np.hstack([Zr_v, Zp_v]) if (Zr_v.shape[1] and Zp_v.shape[1]) else (Zr_v if Zr_v.shape[1] else Zp_v)
    Phi_q = np.hstack([Zr_q, Zp_q]) if (Zr_q.shape[1] and Zp_q.shape[1]) else (Zr_q if Zr_q.shape[1] else Zp_q)
    if is_binary:
        b0, c = _fit_l2_logistic_cv(Phi_t, y_tr, inner_folds % 2, lam_grid=(60.0, 12.0, 2.5, 0.5))
        return tuple(np.clip(expit(np.clip(b0 + P @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS) for P in (Phi_t, Phi_v, Phi_q))  # type: ignore[return-value]
    b0, c, _, _, _, _ = _fit_ridge_loocv_single(Phi_t, y_tr, sample_weight=w, allow_null=allow_null)
    return b0 + Phi_t @ c, b0 + Phi_v @ c, b0 + Phi_q @ c


def _fit_lgb_binary(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray,
    *, seed: int = 0, swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n_tr, p = X_tr.shape
    pb, mc = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4)), max(5, int(round(4.0 + 0.75 * math.sqrt(max(n_tr, 1)))))
    if p == 0 or n_tr < max(20, 2 * mc) or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], pb), np.full(X_q.shape[0], pb)
    reg_lam = 3.0 + 12.0 / math.sqrt(max(n_tr / 100.0, 0.25))

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yi = (y_in > 0.5).astype(np.int64)
        if np.unique(yi).size < 2:
            p0 = float(np.clip(np.mean(y_in), 1e-4, 1.0 - 1e-4))
            return np.full(X_va.shape[0], p0), np.full(X_q.shape[0], p0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=60, max_depth=3, num_leaves=7, learning_rate=0.05,
                min_child_samples=mc, reg_lambda=reg_lam, reg_alpha=0.25, deterministic=True,
                force_col_wise=True, n_jobs=1, random_state=seed, verbose=-1,
            ).fit(X_tr, yi)
            return np.clip(clf.predict_proba(X_va)[:, 1], _EPS, 1.0 - _EPS), np.clip(clf.predict_proba(X_q)[:, 1], _EPS, 1.0 - _EPS)

    p1v, p1q = _one(y_tr)
    if not swap_symmetrize:
        return p1v, p1q
    p0v, p0q = _one(1.0 - y_tr)
    return 0.5 * (p1v + (1.0 - p0v)), 0.5 * (p1q + (1.0 - p0q))


def _fit_lgb_reg(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray,
    *, sample_weight: np.ndarray | None = None, objective: str = "regression",
    huber_alpha: float = 1.35, is_cate: bool = False, seed: int = 0, anti_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w /= max(float(np.mean(w)), 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    mc = max(5, int(round((5.0 if is_cate else 4.0) + 0.75 * math.sqrt(max(n_tr, 1)))))
    if p == 0 or n_tr < max(20, 2 * mc) or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, ym), np.full(X_va.shape[0], ym), np.full(X_q.shape[0], ym)
    reg_lam = (8.0 + 20.0 / math.sqrt(max(n_tr / 100.0, 0.25))) if is_cate else (3.0 + 12.0 / math.sqrt(max(n_tr / 100.0, 0.25)))

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kw: dict[str, Any] = dict(
            objective=objective, n_estimators=50 if is_cate else 65, max_depth=3, num_leaves=6 if is_cate else 7,
            learning_rate=0.05, min_child_samples=mc, reg_lambda=reg_lam, reg_alpha=0.30 if is_cate else 0.20,
            deterministic=True, force_col_wise=True, n_jobs=1, random_state=seed, verbose=-1,
        )
        if objective == "huber":
            kw["alpha"] = max(float(huber_alpha), 1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = lgb.LGBMRegressor(**kw).fit(X_tr, y_in, sample_weight=w)
            return np.asarray(reg.predict(X_tr), float), np.asarray(reg.predict(X_va), float), np.asarray(reg.predict(X_q), float)

    tp, vp, qp = _one(y_tr)
    if not anti_symmetrize:
        return tp, vp, qp
    tn, vn, qn = _one(-y_tr)
    return 0.5 * (tp - tn), 0.5 * (vp - vn), 0.5 * (qp - qn)


def _mean_recenter_huber(
    y_tr: np.ndarray, p_tr: np.ndarray, p_va: np.ndarray, p_q: np.ndarray,
    Xa_tr: np.ndarray, Xa_va: np.ndarray, Xa_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.1 Step 2: fold-local scalar + LOO-gated scale-linear mean recentering."""
    r_tr = y_tr - p_tr
    d0 = float(np.mean(r_tr))
    if len(r_tr) < 24:
        return p_tr + d0, p_va + d0, p_q + d0
    abs_r, med_r, d_aux = np.abs(r_tr), max(float(np.median(np.abs(r_tr))), 1e-4), min(Xa_tr.shape[1], 4)
    S_t, S_v, S_q = [np.column_stack([np.abs(p)] + ([Xa[:, :d_aux] ** 2] if d_aux else [])) for p, Xa in ((p_tr, Xa_tr), (p_va, Xa_va), (p_q, Xa_q))]
    b0_s, w_s, _, _, _, _ = _fit_ridge_loocv_single(S_t, abs_r, allow_null=True, n_grid=9)
    s_t, s_v, s_q = [np.maximum(b0_s + S @ w_s, 0.1 * med_r) for S in (S_t, S_v, S_q)]
    if float(np.std(s_t)) > 1e-6:
        b0_d, w_d, lam_d, _, _, _ = _fit_ridge_loocv_single(s_t[:, None], r_tr, allow_null=True, n_grid=11)
        if np.isfinite(lam_d):
            return p_tr + b0_d + s_t * w_d[0], p_va + b0_d + s_v * w_d[0], p_q + b0_d + s_q * w_d[0]
    return p_tr + d0, p_va + d0, p_q + d0


def _fit_huber_cv_core(
    X_tr: np.ndarray, y_tr: np.ndarray, inner_folds: np.ndarray, alpha_grid: tuple[float, ...], *, fit_intercept: bool,
) -> HuberRegressor | None:
    cv_f, uniq, best_a = inner_folds % 2, np.unique(inner_folds % 2), alpha_grid[len(alpha_grid) // 2]

    def _one(Xi: np.ndarray, yi: np.ndarray, av: float, it: int, tol: float) -> HuberRegressor | None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hr = HuberRegressor(epsilon=1.35, alpha=float(av), fit_intercept=fit_intercept, max_iter=it, tol=tol).fit(Xi, yi)
            return hr if (np.all(np.isfinite(hr.coef_)) and np.isfinite(hr.intercept_)) else None
        except Exception:
            return None

    if len(uniq) >= 2 and len(y_tr) >= 24:
        best_l, delta_e = float("inf"), 1.35 * _robust_spread(y_tr)
        for av in alpha_grid:
            oof, ok = np.empty(len(y_tr)), True
            for ik in uniq:
                itr, iva = cv_f != ik, cv_f == ik
                hr = _one(X_tr[itr], y_tr[itr], av, 90, 1e-4)
                if hr is None:
                    ok = False
                    break
                oof[iva] = hr.predict(X_tr[iva])
            if ok:
                r = np.abs(y_tr - oof)
                hl = float(np.mean(np.where(r <= delta_e, 0.5 * r * r, delta_e * (r - 0.5 * delta_e))))
                if hl < best_l:
                    best_l, best_a = hl, av
    return _one(X_tr, y_tr, best_a, 200, 1e-5)


def _fit_mr_huber_linear(
    fwl_m: BlockFWLRidgeModel, bf_tr: _BlockBundle, bf_va: _BlockBundle, bf_q: _BlockBundle,
    y_tr: np.ndarray, inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.1 2-Step Mean-Recentered Huber linear/block nuisance."""
    X_tr_s, lam_ref = fwl_m.build_scaled_matrix(bf_tr)
    X_va_s, _ = fwl_m.build_scaled_matrix(bf_va)
    X_q_s, _ = fwl_m.build_scaled_matrix(bf_q)
    n_tr, p = X_tr_s.shape
    ym = float(np.mean(y_tr))
    if p == 0 or n_tr < 16 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, ym), np.full(X_va_s.shape[0], ym), np.full(X_q_s.shape[0], ym)
    ad = _CanonicalFeatureAdapter(max_cols=min(p, 96))
    Xu_tr = ad.fit_transform(X_tr_s, scores=_univariate_t_scores(X_tr_s, y_tr) if p > 96 else None)
    Xu_va, Xu_q, ba = ad.transform(X_va_s), ad.transform(X_q_s), float(np.clip(lam_ref, 0.2, 80.0))
    hr = _fit_huber_cv_core(Xu_tr, y_tr, inner_folds, (ba * 4.0, ba, ba * 0.25), fit_intercept=True)
    if hr is None:
        return fwl_m.predict(bf_tr), fwl_m.predict(bf_va), fwl_m.predict(bf_q)
    return _mean_recenter_huber(
        y_tr, np.asarray(hr.predict(Xu_tr), float), np.asarray(hr.predict(Xu_va), float),
        np.asarray(hr.predict(Xu_q), float), Xu_tr, Xu_va, Xu_q,
    )


def _fit_mr_huber_lgb(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, y_tr: np.ndarray, *, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pt, pv, pq = _fit_lgb_reg(X_tr, X_va, X_q, y_tr, objective="huber", huber_alpha=1.35 * _robust_spread(y_tr), seed=seed)
    return _mean_recenter_huber(y_tr, pt, pv, pq, X_tr, X_va, X_q)


def _fit_huber_r_learner(
    fwl_r: BlockFWLRidgeModel, bf_tr: _BlockBundle, bf_va: _BlockBundle, bf_q: _BlockBundle,
    W_tr: np.ndarray, R_tr: np.ndarray, inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.1 eq. (3.5) exact skewness-invariant Huber R-learner."""
    X_tr_s, lam_ref = fwl_r.build_scaled_matrix(bf_tr)
    X_va_s, _ = fwl_r.build_scaled_matrix(bf_va)
    X_q_s, _ = fwl_r.build_scaled_matrix(bf_q)
    n_tr, p, w2s = X_tr_s.shape[0], X_tr_s.shape[1], float(np.sum(W_tr * W_tr))
    if p == 0 or n_tr < 20 or w2s < 1e-10:
        return np.zeros(n_tr), np.zeros(X_va_s.shape[0]), np.zeros(X_q_s.shape[0])
    psi_r = float(np.dot(W_tr, R_tr) / w2s)
    ad = _CanonicalFeatureAdapter(max_cols=min(p, 80))
    Xu_tr = ad.fit_transform(X_tr_s, scores=_cate_rao_scores(X_tr_s, W_tr, R_tr) if p > 80 else None)
    Xu_va, Xu_q, ba = ad.transform(X_va_s), ad.transform(X_q_s), float(np.clip(lam_ref * 0.5, 0.25, 100.0))
    hr = _fit_huber_cv_core(Xu_tr * W_tr[:, None], R_tr - W_tr * psi_r, inner_folds, (ba * 4.0, ba, ba * 0.25), fit_intercept=False)
    if hr is None:
        return fwl_r.predict(bf_tr), fwl_r.predict(bf_va), fwl_r.predict(bf_q)
    c = np.asarray(hr.coef_, dtype=np.float64)
    return psi_r + Xu_tr @ c, psi_r + Xu_va @ c, psi_r + Xu_q @ c


# ---------------------------------------------------------------------------
# 4. Simplex Stacking, Cross-Fitted Platt Calibration & Outcome-Adaptive Cadence
# ---------------------------------------------------------------------------


def _solve_simplex_slsqp(k: int, obj_fn: Any) -> np.ndarray:
    if k <= 1:
        return np.array([1.0], dtype=np.float64)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        obj_fn, w0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    w_hat = np.clip(res.x if res.success else w0, 0.0, 1.0)
    s = float(np.sum(w_hat))
    return w_hat / s if s > 1e-12 else w0


def _solve_simplex_mse(P: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, l2_reg: float = 1e-4) -> np.ndarray:
    w_obs = np.ones(len(y)) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    sw = np.sqrt(w_obs / max(float(np.sum(w_obs)), 1e-12))
    Pw, yw = P * sw[:, None], y * sw

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        d = Pw @ w - yw
        return 0.5 * float(np.dot(d, d)) + 0.5 * l2_reg * float(np.dot(w, w)), Pw.T @ d + l2_reg * w

    return _solve_simplex_slsqp(P.shape[1], obj)


def _solve_simplex_logloss(P: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4) -> np.ndarray:
    n, k = P.shape
    Pc, y_f = np.clip(P, _EPS, 1.0 - _EPS), np.asarray(y, dtype=np.float64)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(Pc @ w, _EPS, 1.0 - _EPS)
        loss = -float(np.mean(y_f * np.log(p) + (1.0 - y_f) * np.log1p(-p))) + 0.5 * l2_reg * float(np.dot(w, w))
        return loss, Pc.T @ (-(y_f / p - (1.0 - y_f) / (1.0 - p)) / n) + l2_reg * w

    return _solve_simplex_slsqp(k, obj)


def _nested_stack(
    oof_mat: np.ndarray, q_mat: np.ndarray, y: np.ndarray, folds: np.ndarray,
    *, is_binary: bool, fit_mask: np.ndarray | None = None, l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly nested K-fold simplex stacking (zero fold-k weight leakage)."""
    n, km = oof_mat.shape
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    unif = np.full(km, 1.0 / km, dtype=np.float64)

    def _w(m_sub: np.ndarray) -> np.ndarray:
        if int(np.sum(m_sub)) < 10:
            return unif
        if is_binary:
            return unif if float(np.std(y[m_sub])) < 1e-12 else _solve_simplex_logloss(oof_mat[m_sub], y[m_sub], l2_reg)
        return _solve_simplex_mse(oof_mat[m_sub], y[m_sub], l2_reg=l2_reg)

    oof_out = np.empty(n, dtype=np.float64)
    for k in np.unique(folds):
        va = folds == k
        oof_out[va] = oof_mat[va] @ _w(mask & (~va))
    w_full = _w(mask)
    q_out = q_mat @ w_full
    if is_binary:
        return np.clip(oof_out, 1e-5, 1.0 - 1e-5), np.clip(q_out, 1e-5, 1.0 - 1e-5), w_full
    return oof_out, q_out, w_full


def _cross_fitted_platt_gate(
    p_oof: np.ndarray, p_q: np.ndarray, y: np.ndarray, folds: np.ndarray, eta_clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    """OOF-gated swap-symmetric cross-fitted monotone Platt calibration."""
    if len(y) < 30 or min(int(np.sum(y > 0.5)), int(np.sum(y <= 0.5))) < 12:
        return np.clip(p_oof, eta_clip, 1.0 - eta_clip), np.clip(p_q, eta_clip, 1.0 - eta_clip)
    z_oof, z_q = logit(np.clip(p_oof, 1e-5, 1.0 - 1e-5)), logit(np.clip(p_q, 1e-5, 1.0 - 1e-5))
    if float(np.std(z_oof)) < 1e-5:
        return np.clip(p_oof, eta_clip, 1.0 - eta_clip), np.clip(p_q, eta_clip, 1.0 - eta_clip)

    def _fit_ab(zi: np.ndarray, yi: np.ndarray) -> tuple[float, float]:
        def obj(par: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = float(par[0]), float(par[1])
            eta = np.clip(a + b * zi, -25.0, 25.0)
            diff = (expit(eta) - yi) / len(yi)
            return float(np.mean(np.logaddexp(0.0, eta) - yi * eta)) + 1e-4 * (a * a + (b - 1.0) ** 2), np.array([float(np.sum(diff)) + 2e-4 * a, float(np.dot(diff, zi)) + 2e-4 * (b - 1.0)])

        res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0), (0.25, 3.0)])
        return (float(res.x[0]), float(res.x[1])) if res.success else (0.0, 1.0)

    uniq = np.unique(folds)
    cal_oof, cal_qf = np.empty(len(y)), np.zeros((len(uniq), len(p_q)))
    for i, k in enumerate(uniq):
        tr, va = folds != k, folds == k
        ak, bk = _fit_ab(z_oof[tr], y[tr])
        cal_oof[va], cal_qf[i] = expit(np.clip(ak + bk * z_oof[va], -25.0, 25.0)), expit(np.clip(ak + bk * z_q, -25.0, 25.0))
    pr, pc = np.clip(p_oof, eta_clip, 1.0 - eta_clip), np.clip(cal_oof, eta_clip, 1.0 - eta_clip)
    return (pc, np.clip(np.mean(cal_qf, axis=0), eta_clip, 1.0 - eta_clip)) if _logloss(y, pc) < _logloss(y, pr) - 1e-4 else (pr, np.clip(p_q, eta_clip, 1.0 - eta_clip))


def _outcome_adaptive_cadence_weights(bf_tr: _BlockBundle, A_tr: np.ndarray, y_surr_tr: np.ndarray) -> np.ndarray | None:
    """Shortreed-Ertefaie outcome-adaptive James-Stein weights suppressing pure cadence instruments."""
    if "cadence" not in bf_tr.blocks or len(bf_tr.block_order) <= 1 or bf_tr.blocks["cadence"].shape[1] == 0:
        return None
    X_cad = bf_tr.blocks["cadence"]
    ck = tuple(k for k in bf_tr.block_order if k != "cadence")
    bf_clin = _BlockBundle({k: bf_tr.blocks[k] for k in ck}, {k: bf_tr.feature_names[k] for k in ck}, ck)
    t2_sum, n_used = np.zeros(X_cad.shape[1]), 0
    for arm_val in (0, 1):
        m = A_tr == arm_val
        if int(np.sum(m)) < 15 or float(np.std(y_surr_tr[m])) < 1e-12:
            continue
        bf_a = bf_clin.slice_rows(np.where(m)[0])
        r_y = y_surr_tr[m] - _fit_block_fwl_ridge(bf_a, y_surr_tr[m], allow_null_primary=True).predict(bf_a)
        t2_sum += _univariate_t_scores(X_cad[m], r_y) ** 2
        n_used += 1
    if n_used == 0:
        return np.zeros(X_cad.shape[1])
    t2 = t2_sum / float(n_used)
    return np.clip((t2 - 2.25) / (t2 + 2.25), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 5. Native Discrete-Time Right-Censored Survival / RMST Engine (Thm 4.1)
# ---------------------------------------------------------------------------


def compute_discrete_rmst_pseudo_outcome(
    t_norm: np.ndarray, event_ind: np.ndarray, edges: np.ndarray,
    h_ev: np.ndarray, lc_ce: np.ndarray, *, eta_g: float = 0.05, use_continuous_l: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Theorem 4.1 (eq. 4.5) Robins-Rotnitzky RMST pseudo-outcome (left-limit G in Term 1, right-limit G in Terms 2-3)."""
    n, M = len(t_norm), len(edges) - 1
    L_vals = np.concatenate([0.5 * (edges[:-1] + edges[1:]), [1.0]])
    h, lc = np.clip(np.asarray(h_ev, float), 0.0, 1.0 - 1e-8), np.clip(np.asarray(lc_ce, float), 0.0, 1.0 - 1e-8)

    S, G = np.ones((n, M + 1)), np.ones((n, M + 1))
    S[:, 1:] = np.cumprod(1.0 - h, axis=1)
    G[:, 1:] = np.maximum(np.cumprod(1.0 - lc, axis=1), float(eta_g))
    lc_eff = np.maximum(0.0, 1.0 - G[:, 1:] / np.maximum(G[:, :-1], 1e-12))

    p_T = np.empty((n, M + 1))
    p_T[:, :M], p_T[:, M] = S[:, :M] * h, S[:, M]
    mu_surv = np.clip(p_T @ L_vals, 1e-5, 1.0 - 1e-5)

    m_cond = np.ones((n, M + 1))
    tail_num = np.cumsum((p_T * L_vals[None, :])[:, ::-1], axis=1)[:, ::-1]
    for j in range(M):
        m_cond[:, j] = np.clip(tail_num[:, j] / np.maximum(S[:, j], 1e-8), L_vals[j], 1.0)

    t_arr, ev = np.asarray(t_norm, float), np.asarray(event_ind, np.int8)
    J = np.where(t_arr >= 1.0, M + 1, np.clip(np.searchsorted(edges, t_arr, side="right"), 1, M))
    delta_H = ((ev == 1) | (t_arr >= 1.0)).astype(np.float64)
    L_obs = np.minimum(t_arr, 1.0) if use_continuous_l else L_vals[J - 1]
    rows = np.arange(n, dtype=np.int64)

    term1 = (delta_H * L_obs) / G[rows, J - 1]
    J_safe = np.minimum(J, M)
    term2 = np.where(delta_H < 0.5, m_cond[rows, J_safe] / G[rows, J_safe], 0.0)
    J_risk = np.where(delta_H > 0.5, J - 1, J)
    cum_int = np.zeros((n, M + 1))
    cum_int[:, 1:] = np.cumsum((m_cond[:, 1 : M + 1] * lc_eff) / G[:, 1 : M + 1], axis=1)
    return mu_surv, term1 + term2 - cum_int[rows, J_risk]


class _DiscreteRMSTArmModel:
    """Fold-local non-PH stacked discrete-time event & censoring hazard model (Thm 4.1)."""

    def __init__(self, edges: np.ndarray, *, eta_g: float = 0.05, seed: int = 0) -> None:
        self.edges, self.M = np.asarray(edges, dtype=np.float64), len(edges) - 1
        self.t_mids = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.eta_g, self.seed = float(eta_g), int(seed)
        self.adapter = _CanonicalFeatureAdapter(max_cols=24)
        self.fwl_t: BlockFWLRidgeModel | None = None
        self.fwl_ev: BlockFWLRidgeModel | None = None
        self.ev_bundle: dict[str, Any] = {}
        self.ce_bundle: dict[str, Any] = {}

    def _extract_z(self, bf: _BlockBundle, *, fit: bool, t_norm: np.ndarray | None = None, ev: np.ndarray | None = None) -> np.ndarray:
        Xc = bf.compact_matrix()
        if fit:
            assert t_norm is not None and ev is not None
            ys = np.minimum(t_norm, 1.0)
            self.fwl_t = _fit_block_fwl_ridge(bf, ys, allow_null_primary=True)
            self.fwl_ev = _fit_block_fwl_ridge(bf, ev.astype(float), allow_null_primary=True)
            Zc = self.adapter.fit_transform(Xc, scores=np.maximum(_marginal_relevance_scores(Xc, ys), _marginal_relevance_scores(Xc, ev.astype(float))))
        else:
            Zc = self.adapter.transform(Xc)
        assert self.fwl_t is not None and self.fwl_ev is not None
        s_t, s_e = self.fwl_t.predict(bf)[:, None], self.fwl_ev.predict(bf)[:, None]
        return np.hstack([s_t, s_e, Zc]) if Zc.shape[1] else np.hstack([s_t, s_e])

    def _pp_lin(self, Z: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
        oh = np.zeros((len(b_idx), self.M), dtype=np.float64)
        oh[np.arange(len(b_idx)), b_idx] = 1.0
        tm = self.t_mids[b_idx] - 0.5
        return np.hstack([oh, Z, Z * tm[:, None], Z * (tm * tm - 1.0 / 12.0)[:, None]])

    def _fit_hazard(self, Z: np.ndarray, J: np.ndarray, ev: np.ndarray, loc_folds: np.ndarray, *, is_censor: bool) -> dict[str, Any]:
        pids_l, bids_l, yl, km = [], [], [], np.zeros(self.M)
        for j in range(1, self.M + 1):
            at_r = ((J > j) | ((J == j) & (ev == 0))) if is_censor else (J >= j)
            idx_r = np.where(at_r)[0]
            yj = (((J == j) & (ev == (0 if is_censor else 1)))[at_r]).astype(np.float64)
            km[j - 1] = float(np.clip((float(np.sum(yj)) + 0.25) / (len(idx_r) + 0.5), 1e-5, 1.0 - 1e-5)) if len(idx_r) else 1e-5
            if len(idx_r):
                pids_l.append(idx_r)
                bids_l.append(np.full(len(idx_r), j - 1, dtype=np.int64))
                yl.append(yj)
        if not pids_l:
            return {"mode": "km", "km": km}
        pids, bids, y_pp = np.concatenate(pids_l), np.concatenate(bids_l), np.concatenate(yl)
        n_pos = int(np.sum(y_pp > 0.5))
        if n_pos < 5 or n_pos > len(y_pp) - 5 or len(Z) < 24:
            if is_censor and n_pos == 0:
                km[:] = 0.0
            return {"mode": "km", "km": km}

        X_lin, X_tr = self._pp_lin(Z[pids], bids), np.column_stack([self.t_mids[bids], Z[pids]])
        pp_f, uniq = loc_folds[pids] % 2, np.unique(loc_folds[pids] % 2)
        mc, rs = max(12, int(round(8.0 + 1.2 * math.sqrt(len(y_pp) / self.M)))), self.seed + (13 if is_censor else 7)
        lgb_kw = dict(objective="binary", max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=mc, reg_lambda=8.0, reg_alpha=0.2, deterministic=True, force_col_wise=True, n_jobs=1, random_state=rs, verbose=-1)
        best_lam, w_stack = 16.0, np.array([0.4, 0.4, 0.2])

        if len(uniq) >= 2:
            oof_log, oof_lgb, best_ll = np.empty(len(y_pp)), np.empty(len(y_pp)), float("inf")
            for lam in (80.0, 16.0, 3.5):
                tmp = np.empty(len(y_pp))
                for ik in uniq:
                    itr, iva = pp_f != ik, pp_f == ik
                    b0, w = _fit_l2_logistic_exact(X_lin[itr], y_pp[itr], lam=lam, max_iter=15, tol=1e-4)
                    tmp[iva] = expit(np.clip(b0 + X_lin[iva] @ w, -25.0, 25.0))
                ll = _logloss(y_pp, tmp)
                if ll < best_ll:
                    best_ll, best_lam, oof_log = ll, lam, tmp
            for ik in uniq:
                itr, iva = pp_f != ik, pp_f == ik
                yi = (y_pp[itr] > 0.5).astype(np.int64)
                if np.unique(yi).size < 2:
                    oof_lgb[iva] = km[bids[iva]]
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        oof_lgb[iva] = np.clip(lgb.LGBMClassifier(n_estimators=50, **lgb_kw).fit(X_tr[itr], yi).predict_proba(X_tr[iva])[:, 1], _EPS, 1.0 - _EPS)
            w_stack = _solve_simplex_logloss(np.column_stack([km[bids], oof_log, oof_lgb]), y_pp, l2_reg=1e-3)

        b0_f, w_f = _fit_l2_logistic_exact(X_lin, y_pp, lam=best_lam, max_iter=24, tol=1e-6)
        lgb_f = None
        if w_stack[2] > 1e-3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lgb_f = lgb.LGBMClassifier(n_estimators=55, **lgb_kw).fit(X_tr, (y_pp > 0.5).astype(np.int64))
        return {"mode": "stacked", "km": km, "b0": b0_f, "w": w_f, "lgb": lgb_f, "ws": w_stack}

    def _pred_h(self, Z: np.ndarray, bnd: dict[str, Any]) -> np.ndarray:
        n = Z.shape[0]
        H_km = np.broadcast_to(bnd["km"][None, :], (n, self.M)).copy()
        if bnd["mode"] == "km":
            return H_km
        b_all, p_all = np.repeat(np.arange(self.M, dtype=np.int64), n), np.tile(np.arange(n, dtype=np.int64), self.M)
        h_log = expit(np.clip(bnd["b0"] + self._pp_lin(Z[p_all], b_all) @ bnd["w"], -25.0, 25.0)).reshape(self.M, n).T
        if bnd["lgb"] is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h_lgb = np.clip(bnd["lgb"].predict_proba(np.column_stack([self.t_mids[b_all], Z[p_all]]))[:, 1], _EPS, 1.0 - _EPS).reshape(self.M, n).T
        else:
            h_lgb = H_km
        ws = bnd["ws"]
        return np.clip(ws[0] * H_km + ws[1] * h_log + ws[2] * h_lgb, 1e-6, 1.0 - 1e-6)

    def fit(self, bf_a: _BlockBundle, t_a: np.ndarray, ev_a: np.ndarray, loc_f: np.ndarray) -> _DiscreteRMSTArmModel:
        Z = self._extract_z(bf_a, fit=True, t_norm=t_a, ev=ev_a)
        J = np.where(t_a >= 1.0, self.M + 1, np.clip(np.searchsorted(self.edges, t_a, side="right"), 1, self.M))
        self.ev_bundle = self._fit_hazard(Z, J, ev_a, loc_f, is_censor=False)
        self.ce_bundle = self._fit_hazard(Z, J, ev_a, loc_f, is_censor=True)
        return self

    def predict_mu_and_pseudo(self, bf: _BlockBundle, t_norm: np.ndarray | None = None, ev: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        Z = self._extract_z(bf, fit=False)
        h_ev = self._pred_h(Z, self.ev_bundle)
        if t_norm is None or ev is None:
            L_vals, S = np.concatenate([self.t_mids, [1.0]]), np.ones((Z.shape[0], self.M + 1))
            S[:, 1:] = np.cumprod(1.0 - h_ev, axis=1)
            p_T = np.empty((Z.shape[0], self.M + 1))
            p_T[:, : self.M], p_T[:, self.M] = S[:, : self.M] * h_ev, S[:, self.M]
            return np.clip(p_T @ L_vals, 1e-5, 1.0 - 1e-5), None
        return compute_discrete_rmst_pseudo_outcome(t_norm, ev, self.edges, h_ev, self._pred_h(Z, self.ce_bundle), eta_g=self.eta_g, use_continuous_l=True)


def _build_fold_rmst_edges(t_tr: np.ndarray, ev_tr: np.ndarray, n_bins: int) -> np.ndarray:
    M = max(6, min(int(n_bins), max(6, int(np.sum((ev_tr == 1) & (t_tr < 1.0))) // 3)))
    t_sub = t_tr[(t_tr > 1e-4) & (t_tr < 1.0 - 1e-4)]
    pts = np.sort(np.concatenate([np.linspace(0.0, 1.0, max(4, M // 2) + 1), np.quantile(t_sub, np.linspace(0.0, 1.0, max(4, M - M // 2) + 1))])) if len(t_sub) >= M else np.linspace(0.0, 1.0, M + 1)
    cleaned = [0.0]
    for v in pts:
        vf = float(np.clip(v, 0.0, 1.0))
        if vf - cleaned[-1] >= 1e-3 and 1.0 - vf >= 1e-3:
            cleaned.append(vf)
    cleaned.append(1.0)
    return np.asarray(cleaned, dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. Honest TMLE ATE + Student-t CI, Prop 1.3 Debias, LOFO-CV CATE & Box-TMLE
# ---------------------------------------------------------------------------


def _tmle_arm(y: np.ndarray, a_ind: np.ndarray, mu_init: np.ndarray, e_arm: np.ndarray, *, is_bounded: bool) -> tuple[float, np.ndarray]:
    mask = a_ind > 0.5
    if not is_bounded:
        if not np.any(mask):
            return float(np.mean(mu_init)), mu_init.copy()
        w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
        mu_star = mu_init + float(np.sum(w * (y[mask] - mu_init[mask])) / np.sum(w))
        return float(np.mean(mu_star)), mu_star

    mu_c = np.clip(mu_init, 1e-5, 1.0 - 1e-5)
    if not np.any(mask):
        return float(np.mean(mu_c)), mu_c
    eta, w = logit(mu_c), 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    eta_m, y_m, lo, hi = eta[mask], y[mask], -8.0, 8.0
    if float(np.sum(w * (expit(eta_m + lo) - y_m))) >= 0.0:
        eps = lo
    elif float(np.sum(w * (expit(eta_m + hi) - y_m))) <= 0.0:
        eps = hi
    else:
        eps = 0.0
        for _ in range(32):
            p = expit(eta_m + eps)
            f = float(np.sum(w * (p - y_m)))
            if abs(f) < 1e-11:
                break
            df = float(np.sum(w * p * (1.0 - p)))
            hi, lo = (eps, lo) if f > 0.0 else (hi, eps)
            cand = eps - f / df if df > 1e-12 else 0.5 * (lo + hi)
            eps = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    mu_star = np.clip(expit(np.clip(eta + eps, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
    return float(np.clip(np.mean(mu_star), 1e-4, 1.0 - 1e-4)), mu_star


def _honest_ate_and_ci(
    A: np.ndarray, Y_s: np.ndarray, e_oof: np.ndarray, mu0_oof: np.ndarray,
    mu1_oof: np.ndarray, folds: np.ndarray, *, is_bounded: bool,
) -> dict[str, Any]:
    """Theorem 2.1 cross-fitted TMLE ATE + max(V_EIF, V_fold) & kurtosis/IPW Student-t CI."""
    n = len(A)
    psi1, mu1_s = _tmle_arm(Y_s, A, mu1_oof, e_oof, is_bounded=is_bounded)
    psi0, mu0_s = _tmle_arm(Y_s, 1.0 - A, mu0_oof, 1.0 - e_oof, is_bounded=is_bounded)
    ate_s = psi1 - psi0
    phi_i = (mu1_s - mu0_s) + (A / e_oof) * (Y_s - mu1_s) - ((1.0 - A) / (1.0 - e_oof)) * (Y_s - mu0_s)
    z_i = phi_i - float(np.mean(phi_i))
    v_eif = float(np.sum(z_i * z_i)) / max(n * (n - 1), 1)
    uniq = np.unique(folds)
    v_fold = float(np.var([float(np.mean(phi_i[folds == k])) for k in uniq], ddof=1)) / len(uniq) if len(uniq) >= 2 else 0.0
    v_ate = max(v_eif, v_fold, 1e-12)

    w_ipw = A / e_oof + (1.0 - A) / (1.0 - e_oof)
    nu_ipw = float((np.sum(w_ipw) ** 2) / max(float(np.sum(w_ipw * w_ipw)), 1e-12))
    z2s = float(np.sum(z_i * z_i))
    nu_if = 3.0 * (z2s * z2s) / max(float(np.sum(z_i**4)), 1e-12) - 1.0
    nu_eff = float(np.clip(min(nu_ipw - 2.0, nu_if), 4.0, max(float(n - 1), 4.0)))
    t_crit, se_raw = float(sp_stats.t.ppf(0.975, df=nu_eff)), math.sqrt(v_ate)
    ess_ate = 4.0 * float(n) / max(float(np.mean(1.0 / (e_oof * (1.0 - e_oof)))), 4.0)
    return {
        "psi0_s": psi0, "psi1_s": psi1, "ate_s": ate_s, "ate_se_s": (t_crit / _Z_975) * se_raw,
        "ci_low_s": ate_s - t_crit * se_raw, "ci_high_s": ate_s + t_crit * se_raw,
        "nu_eff": nu_eff, "ess_ate": ess_ate, "phi_i": phi_i,
    }


def _prop_1_3_residual_debias(
    A: np.ndarray, Y_s: np.ndarray, e_oof: np.ndarray, mu0_oof: np.ndarray, mu1_oof: np.ndarray,
    ate_init: float, folds: np.ndarray, eta_clip: float, *, is_bounded: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Proposition 1.3: strictly swap-symmetric 1-step OOF residual-orthogonality debiasing."""
    m_oof = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
    if len(A) < 60:
        return e_oof, m_oof
    r_e, r_m = A - e_oof, Y_s - m_oof - (A - e_oof) * ate_init
    ec, mc = e_oof - 0.5, m_oof - float(np.mean(m_oof))
    Be, Bm = np.column_stack([ec, ec * mc, ec**3]), np.column_stack([mc, mc * mc, ec * ec])
    u_oof, dm_oof = np.empty(len(A)), np.empty(len(A))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        u_oof[va] = Be[va] @ np.linalg.solve(Be[tr].T @ Be[tr] + 25.0 * np.eye(3), Be[tr].T @ r_e[tr])
        b0_m, c_m, _, _, _, _ = _fit_ridge_loocv_single(Bm[tr], r_m[tr], allow_null=True, n_grid=9)
        dm_oof[va] = b0_m + Bm[va] @ c_m
    e_new = np.clip(e_oof + u_oof, eta_clip, 1.0 - eta_clip)
    m_new = np.clip(m_oof + dm_oof, 1e-5, 1.0 - 1e-5) if is_bounded else (m_oof + dm_oof)
    ms_o = float(np.mean((Y_s - m_oof - (A - e_oof) * ate_init) ** 2))
    ms_n = float(np.mean((Y_s - m_new - (A - e_new) * ate_init) ** 2))
    return (e_new, m_new) if (_logloss(A, e_new) < _logloss(A, e_oof) * 0.998 and ms_n < ms_o * 0.998) else (e_oof, m_oof)


def _lofo_stack_and_gate_cate(
    cands_oof: dict[str, np.ndarray], cands_q_folds: dict[str, np.ndarray],
    cands_tr_folds: dict[str, list[np.ndarray]], W_res: np.ndarray, R_res: np.ndarray,
    w_prec: np.ndarray, phi_dr: np.ndarray, ate_s: float, ess_ate: float,
    folds: np.ndarray, *, is_bounded: bool, gate_calibration: str = "v2",
) -> dict[str, Any]:
    """TRUE nested LOFO-CV CATE stacking + Multiplicity-Protected Leverage-ESS Gate (eqs. 1.6-1.8)."""
    del phi_dr  # Pure orthogonal R-loss inside LOFO avoids IPW variance perturbations
    n, uniq = len(W_res), np.unique(folds)
    K, n_q = len(uniq), next(iter(cands_q_folds.values())).shape[1] if cands_q_folds else 0
    active = [nm for nm in sorted(cands_oof) if np.all(np.isfinite(cands_oof[nm])) and np.all(np.isfinite(cands_q_folds[nm])) and float(np.std(cands_oof[nm])) > 1e-7]
    K_lib = len(active)
    if K_lib == 0:
        return {"delta_lofo": np.zeros(n), "delta_q": np.zeros(n_q), "delta_tr_folds": [np.zeros(int(np.sum(folds != k))) for k in uniq], "gamma_eb": 0.0, "bag_deatten": 1.0, "t_het": 0.0, "m_gate": 1.0, "nu_het": 4.0, "weights": {}}

    D_raw = np.column_stack([cands_oof[nm] for nm in active])
    r_const = R_res - W_res * ate_s
    max_w_ub, lam_rel = (1.0 if is_bounded else max(4.0 * _robust_spread(r_const), 4.0)), 1.5

    def _fit_fold_w(D_tr_n: np.ndarray, W_tr: np.ndarray, rc_tr: np.ndarray, wp_tr: np.ndarray) -> np.ndarray:
        n_t, k_l = D_tr_n.shape
        sw = np.sqrt(wp_tr)
        Ar, ur = D_tr_n * (sw * W_tr)[:, None], sw * rc_tr
        vw = max(float(np.mean(wp_tr * W_tr * W_tr)), 1e-8)
        H_raw, g = (Ar.T @ Ar) / n_t, (Ar.T @ ur) / n_t
        H = 0.5 * H_raw + 0.5 * np.diag(np.diag(H_raw))
        s_mat = Ar * ur[:, None]
        s_cent = s_mat - np.mean(s_mat, axis=0, keepdims=True)
        g_se = np.sqrt(np.maximum(np.mean(s_cent * s_cent, axis=0) / max(n_t, 1), 1e-16))
        g_eff = np.maximum(g - 0.75 * g_se, 0.0) * np.maximum(g / g_se - 0.75, 0.0)
        if float(np.max(g_eff)) <= 1e-12:
            return np.zeros(k_l, dtype=np.float64)
        H[np.diag_indices_from(H)] += lam_rel * vw
        res = minimize(lambda w: (0.5 * float(np.dot(w, H @ w)) - float(np.dot(g_eff, w)), H @ w - g_eff), np.zeros(k_l), jac=True, method="L-BFGS-B", bounds=[(0.0, max_w_ub)] * k_l, options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 150})
        return np.clip(res.x if res.success else np.zeros(k_l), 0.0, max_w_ub)

    delta_lofo, delta_qf, delta_tr_folds = np.empty(n), np.zeros((K, n_q)), []
    w_folds, E_ctx = np.zeros((K, K_lib)), np.zeros((K, n))
    for ik, k in enumerate(uniq):
        tr, va = folds != k, folds == k
        mu_k, sd_k = np.mean(D_raw[tr], axis=0, keepdims=True), np.maximum(np.std(D_raw[tr], axis=0, keepdims=True), 1e-6)
        D_tr_n, D_va_n = (D_raw[tr] - mu_k) / sd_k, (D_raw[va] - mu_k) / sd_k
        D_q_n = (np.column_stack([cands_q_folds[nm][ik] for nm in active]) - mu_k) / sd_k
        D_tl_k = np.column_stack([cands_tr_folds[nm][ik] for nm in active])
        D_tl_n = (D_tl_k - np.mean(D_tl_k, axis=0, keepdims=True)) / sd_k
        w_k = _fit_fold_w(D_tr_n, W_res[tr], r_const[tr], w_prec[tr])
        w_folds[ik] = w_k
        sd_tr_k = float(np.std(D_tr_n @ w_k))
        w_u = (w_k / sd_tr_k) if sd_tr_k > 1e-8 else np.zeros(K_lib)
        d_va_u = D_va_n @ w_u
        dt_c = (D_tl_n @ w_u) - float(np.mean(D_tl_n @ w_u))
        delta_lofo[va], delta_qf[ik] = d_va_u, D_q_n @ w_u
        delta_tr_folds.append(dt_c)
        sd_va_u, sd_dt_u = float(np.std(d_va_u)), float(np.std(dt_c))
        E_ctx[ik, va], E_ctx[ik, tr] = d_va_u, dt_c * (min(1.0, sd_va_u / sd_dt_u) if sd_dt_u > 1e-8 and sd_va_u > 1e-8 else 1.0)
        E_ctx[ik] -= float(np.mean(E_ctx[ik]))

    d_mean = float(np.mean(delta_lofo))
    d_hon, d_q = delta_lofo - d_mean, np.mean(delta_qf, axis=0) - d_mean

    Zc = D_raw - np.mean(D_raw, axis=0, keepdims=True)
    vc = np.std(Zc, axis=0) > 1e-8
    if int(np.sum(vc)) >= 2:
        Zn = Zc[:, vc] / np.std(Zc[:, vc], axis=0, keepdims=True)
        ev = np.maximum(np.linalg.eigvalsh((Zn.T @ Zn) / max(n, 1)), 0.0)
        m_eff = float((np.sum(ev) ** 2) / max(float(np.sum(ev * ev)), 1e-12))
    else:
        m_eff = 1.0
    m_gate = max(m_eff, math.sqrt(float(K_lib)))

    u_hon = W_res * d_hon
    if gate_calibration == "v2.1" and not is_bounded:
        med_r = float(np.median(r_const))
        mad_s = max(_MAD_TO_SD * float(np.median(np.abs(r_const - med_r))), 1e-6)
        r_gate = np.clip(r_const, -3.0 * mad_s, 3.0 * mad_s)
    else:
        r_gate = r_const
    s_i = w_prec * r_gate * u_hon
    s_c = s_i - float(np.mean(s_i))
    s2s, wu2s, bag_deatten = float(np.sum(s_c * s_c)), float(np.sum(w_prec * u_hon * u_hon)), 1.0
    if s2s <= 1e-16 or wu2s <= 1e-12 or float(np.std(d_hon)) <= 1e-8:
        t_het, nu_het, gamma_eb = 0.0, 4.0, 0.0
    else:
        t_het = float(np.sum(s_i)) / math.sqrt(s2s)
        u2s = float(np.sum(u_hon * u_hon))
        nu_het = max(4.0, min((u2s * u2s) / max(float(np.sum(u_hon**4)), 1e-18), ess_ate))
        c_log = 0.5 if gate_calibration == "v2.1" else 2.0
        c_mult = (nu_het / (nu_het - 2.0)) * (1.0 + c_log * math.log(1.0 + m_gate))
        if t_het > 0.0 and (t_het * t_het) > c_mult:
            js_shrink = float(np.clip(1.0 - c_mult / (t_het * t_het), 0.0, 1.0))
            max_sd = 0.45 if is_bounded else max(2.5 * _robust_spread(r_const), 1.5)
            gamma_eb = min(max(0.0, float(np.sum(s_i)) / wu2s) * js_shrink, max_sd / max(float(np.std(d_hon)), 1e-8))
            v_single, v_bag = float(np.mean(np.var(E_ctx, axis=1))), float(np.var(np.mean(E_ctx, axis=0)))
            if v_single > 1e-12:
                rho_bag = float(np.clip(v_bag / v_single, 0.72 if is_bounded else 0.58, 1.0))
                bag_deatten = 1.0 + js_shrink * (1.0 / rho_bag - 1.0)
        else:
            gamma_eb = 0.0

    wa = np.mean(w_folds, axis=0)
    ws = max(float(np.sum(wa)), 1e-12)
    return {
        "delta_lofo": d_hon, "delta_q": d_q, "delta_tr_folds": delta_tr_folds,
        "gamma_eb": float(gamma_eb), "bag_deatten": float(bag_deatten),
        "t_het": float(t_het), "m_gate": float(m_gate), "nu_het": float(nu_het),
        "weights": {nm: float(wa[j] / ws) for j, nm in enumerate(active) if wa[j] > 1e-5},
    }


def _arm_coherence_guard(
    b_oof: np.ndarray, delta_lofo: np.ndarray, ate_s: float, gamma_eb: float,
    A_ctx: np.ndarray, Y_s: np.ndarray, psi0_s: float, psi1_s: float, *, outcome_type: str,
) -> float:
    """Theorem 1.4 (eq. 1.10) OOF proper-scoring arm-coherence guard (zero oracle!)."""
    if gamma_eb <= 1e-8 or float(np.std(delta_lofo)) <= 1e-8:
        return 0.0
    is_bin, is_bnd = outcome_type == "binary", outcome_type in ("binary", "rmst")
    t_mid, m0, m1 = 0.5 * (psi0_s + psi1_s), A_ctx < 0.5, A_ctx >= 0.5

    def _row_loss(g: float) -> np.ndarray:
        tg = np.clip(ate_s + g * delta_lofo, -0.98, 0.98) if is_bnd else (ate_s + g * delta_lofo)
        if is_bnd:
            lo_b, hi_b, lo_c, hi_c = 0.5 * np.abs(tg) + 1e-4, 1.0 - 0.5 * np.abs(tg) - 1e-4, -2.0, 2.0
            for _ in range(28):
                mc = 0.5 * (lo_c + hi_c)
                if float(np.mean(np.clip(b_oof + mc, lo_b, hi_b))) < t_mid:
                    lo_c = mc
                else:
                    hi_c = mc
            b_adj = np.clip(b_oof + 0.5 * (lo_c + hi_c), lo_b, hi_b)
        else:
            b_adj = b_oof + (t_mid - float(np.mean(b_oof)))
        pf = b_adj + (A_ctx - 0.5) * tg
        if is_bin:
            pc = np.clip(pf, 1e-5, 1.0 - 1e-5)
            return -(Y_s * np.log(pc) + (1.0 - Y_s) * np.log1p(-pc))
        return (Y_s - pf) ** 2

    l0 = _row_loss(0.0)
    m_l0 = float(np.mean(l0))
    for frac in np.linspace(1.0, 0.0, 11):
        g = float(gamma_eb * frac)
        if g <= 1e-10:
            return 0.0
        lg = _row_loss(g)
        if float(np.mean(lg)) > m_l0 + 1e-8:
            continue
        if all(
            int(np.sum(ma)) < 10 or float(np.mean(lg[ma] - l0[ma])) <= max(float(np.std(lg[ma] - l0[ma], ddof=1)) / math.sqrt(int(np.sum(ma))), 1e-6)
            for ma in (m0, m1)
        ):
            return g
    return 0.0


def _calibrate_and_reconstruct_arms(
    b_ctx: np.ndarray, b_q: np.ndarray, tau_ctx: np.ndarray, tau_q: np.ndarray,
    A_ctx: np.ndarray, Y_s: np.ndarray, e_ctx: np.ndarray, psi0_s: float, psi1_s: float, *, outcome_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.2 Step 4: counterfactual calibration + feasibility guard + 1D box-TMLE shift."""
    t_mid = 0.5 * (psi0_s + psi1_s)
    if outcome_type == "continuous":
        b_q_s = b_q + float(t_mid - np.mean(b_ctx))
        mu0, mu1 = b_q_s - 0.5 * tau_q, b_q_s + 0.5 * tau_q
        return mu0, mu1, mu1 - mu0

    t_mid, ate_c = float(np.clip(t_mid, 1e-4, 1.0 - 1e-4)), float(np.mean(tau_ctx))
    tc_e, tq_e = np.clip(tau_ctx, -0.98, 0.98), np.clip(tau_q, -0.98, 0.98)
    max_ha = min(t_mid, 1.0 - t_mid) - 2e-4
    if max_ha > 0.0 and 0.5 * float(np.mean(np.abs(tc_e))) > max_ha:
        lo_g, hi_g = 0.0, 1.0
        for _ in range(36):
            mg = 0.5 * (lo_g + hi_g)
            if 0.5 * float(np.mean(np.abs(ate_c + mg * (tc_e - ate_c)))) <= max_ha:
                lo_g = mg
            else:
                hi_g = mg
        tc_e, tq_e = np.clip(ate_c + lo_g * (tc_e - ate_c), -0.98, 0.98), np.clip(ate_c + lo_g * (tq_e - ate_c), -0.98, 0.98)

    lo_bc, hi_bc = 0.5 * np.abs(tc_e) + 1e-4, 1.0 - 0.5 * np.abs(tc_e) - 1e-4
    lo_bq, hi_bq = 0.5 * np.abs(tq_e) + 1e-4, 1.0 - 0.5 * np.abs(tq_e) - 1e-4

    if outcome_type == "rmst":
        lo_c, hi_c = -2.0, 2.0
        for _ in range(52):
            mc = 0.5 * (lo_c + hi_c)
            if float(np.mean(np.clip(b_ctx + mc, lo_bc, hi_bc))) < t_mid:
                lo_c = mc
            else:
                hi_c = mc
        b_qs = np.clip(b_q + 0.5 * (lo_c + hi_c), lo_bq, hi_bq)
        mu0, mu1 = np.clip(b_qs - 0.5 * tq_e, 1e-5, 1.0 - 1e-5), np.clip(b_qs + 0.5 * tq_e, 1e-5, 1.0 - 1e-5)
        return mu0, mu1, mu1 - mu0

    zc, zq = logit(np.clip(b_ctx, 1e-4, 1.0 - 1e-4)), logit(np.clip(b_q, 1e-4, 1.0 - 1e-4))
    if float(np.std(zc)) > 1e-4:
        wr = 0.5 * (A_ctx / np.clip(e_ctx, 0.01, 0.99) + (1.0 - A_ctx) / np.clip(1.0 - e_ctx, 0.01, 0.99))
        wcf = np.minimum(wr, float(np.quantile(wr, 0.98)))
        wcf /= max(float(np.mean(wcf)), 1e-12)
        ash = (A_ctx - 0.5) * tc_e

        def cf_nll(par: np.ndarray) -> float:
            bc = np.clip(expit(np.clip(float(par[0]) + float(par[1]) * zc, -20.0, 20.0)), lo_bc, hi_bc)
            pf = np.clip(bc + ash, 1e-5, 1.0 - 1e-5)
            return -float(np.mean(wcf * (Y_s * np.log(pf) + (1.0 - Y_s) * np.log1p(-pf)))) + 1e-4 * float(par[0]) ** 2 + 5e-4 * (float(par[1]) - 1.0) ** 2

        res = minimize(cf_nll, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0), (0.40, 2.40)])
        if res.success and np.all(np.isfinite(res.x)):
            zc, zq = float(res.x[0]) + float(res.x[1]) * zc, float(res.x[0]) + float(res.x[1]) * zq

    lo_c, hi_c = -12.0, 12.0
    for _ in range(55):
        mc = 0.5 * (lo_c + hi_c)
        if float(np.mean(np.clip(expit(np.clip(zc + mc, -25.0, 25.0)), lo_bc, hi_bc))) < t_mid:
            lo_c = mc
        else:
            hi_c = mc
    b_qs = np.clip(expit(np.clip(zq + 0.5 * (lo_c + hi_c), -25.0, 25.0)), lo_bq, hi_bq)
    mu0, mu1 = np.clip(b_qs - 0.5 * tq_e, 1e-5, 1.0 - 1e-5), np.clip(b_qs + 0.5 * tq_e, 1e-5, 1.0 - 1e-5)
    return mu0, mu1, mu1 - mu0


# ---------------------------------------------------------------------------
# 7. Main Generalist Pipeline: UnifiedCausalPipelineV2
# ---------------------------------------------------------------------------


class UnifiedCausalPipelineV2:
    """Iteration 2 Generalist Semiparametric & Nonlinear Causal Inference Pipeline."""

    name: str = "unified_causal_pipeline_v2"

    def __init__(
        self, *, n_folds: int = 5, use_neural_text: bool = True, note_embedder: Any | None = None,
        neural_device: str = "auto", rmst_n_bins: int = 20, cf_trees: int = 120,
        gate_calibration: str = "v2", include_t_learner: bool = False,
    ) -> None:
        if gate_calibration not in ("v2", "v2.1"):
            raise ValueError(f"Unsupported gate_calibration={gate_calibration!r}; expected 'v2' or 'v2.1'.")
        self.n_folds, self.use_neural_text = max(2, int(n_folds)), bool(use_neural_text)
        self.note_embedder, self.neural_device = note_embedder, str(neural_device)
        self.rmst_n_bins, self.cf_trees = max(8, int(rmst_n_bins)), max(40, int(cf_trees))
        self.gate_calibration = str(gate_calibration)
        self.include_t_learner = bool(include_t_learner)
        self._cached_embedder: Any | None = None

    def _resolve_note_embedder(self, study: FactualStudy) -> Any | None:
        if study.histories_ctx is None or not any(len(h.notes) > 0 for h in study.histories_ctx):
            return None
        if self.note_embedder is not None:
            return self.note_embedder
        if not self.use_neural_text:
            return None
        try:
            import torch
            from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH, FrozenClinicalNoteEmbedder
            if not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists():
                return None
            if self.neural_device == "auto" and not torch.cuda.is_available():
                if len({nt.text for h in study.histories_ctx for nt in h.notes}) > 64:
                    return None
            if self._cached_embedder is None:
                self._cached_embedder = FrozenClinicalNoteEmbedder(
                    model_name_or_path="tinyoncbert", device=self.neural_device,
                    semantic_block_name="text_embed_sem", drift_block_name="text_embed_drift",
                    release_model_after_encode=False, use_global_cache=True,
                )
            return self._cached_embedder
        except Exception:
            return None

    def _fit_propensity_fold(
        self, bf_tr: _BlockBundle, bf_va: _BlockBundle, bf_q: _BlockBundle,
        A_tr: np.ndarray, y_surr_tr: np.ndarray, in_f: np.ndarray, seed: int,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        cad_w = _outcome_adaptive_cadence_weights(bf_tr, A_tr, y_surr_tr)
        if cad_w is not None:
            bf_tr, bf_va, bf_q = bf_tr.with_scaled_block("cadence", cad_w), bf_va.with_scaled_block("cadence", cad_w), bf_q.with_scaled_block("cadence", cad_w)
        Xc_tr, Xc_va, Xc_q = bf_tr.compact_matrix(), bf_va.compact_matrix(), bf_q.compact_matrix()
        rel = _interaction_augmented_scores(Xc_tr, _marginal_relevance_scores(Xc_tr, A_tr), A_tr - float(np.mean(A_tr)))
        ad = _CanonicalFeatureAdapter(max_cols=48)
        Xt_tr = ad.fit_transform(Xc_tr, scores=rel)
        return {
            "e_fwl": _fit_block_fwl_logistic(bf_tr, bf_va, bf_q, A_tr, in_f)[:2],
            "e_l1": _fit_sparse_l1_logistic(bf_tr.concat(), bf_va.concat(), bf_q.concat(), A_tr, in_f, swap_symmetrize=True),
            "e_nl_pair": _fit_pair_spline_model(Xc_tr, Xc_va, Xc_q, A_tr, in_f, is_binary=True, rel_scores=rel)[1:],
            "e_kernel": _fit_nystrom_kernel_model(Xc_tr, Xc_va, Xc_q, A_tr, in_f, is_binary=True, ard_scores=rel)[1:],
            "e_lgb": _fit_lgb_binary(Xt_tr, ad.transform(Xc_va), ad.transform(Xc_q), A_tr, seed=seed, swap_symmetrize=True),
        }

    def _fit_arm_outcome_fold(
        self, bf_a: _BlockBundle, bf_va: _BlockBundle, bf_q: _BlockBundle, bf_oth: _BlockBundle,
        y_a: np.ndarray, loc_f: np.ndarray, *, is_binary: bool, seed: int,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        ym = float(np.clip(np.mean(y_a), 1e-4, 1.0 - 1e-4)) if is_binary else float(np.mean(y_a))
        if len(y_a) < 8 or float(np.std(y_a)) < 1e-12:
            return {"m_fwl": (np.full(bf_va.n_rows, ym), np.full(bf_q.n_rows, ym))}, np.full(bf_oth.n_rows, ym)

        Xa_all, Xv_all, Xq_all = bf_a.concat(), bf_va.concat(), bf_q.concat()
        Xc_a, Xc_v, Xc_q = bf_a.compact_matrix(), bf_va.compact_matrix(), bf_q.compact_matrix()
        rel = _interaction_augmented_scores(Xc_a, _marginal_relevance_scores(Xc_a, y_a), y_a - float(np.mean(y_a)))
        ad = _CanonicalFeatureAdapter(max_cols=48)
        Xt_a, Xt_v, Xt_q = ad.fit_transform(Xc_a, scores=rel), ad.transform(Xc_v), ad.transform(Xc_q)

        if is_binary:
            pv, pq, fwl_m = _fit_block_fwl_logistic(bf_a, bf_va, bf_q, y_a, loc_f)
            Xs_a, lam_ref = fwl_m.build_scaled_matrix(bf_a)
            Xs_o, _ = fwl_m.build_scaled_matrix(bf_oth)
            b0_o, w_o = _fit_l2_logistic_exact(Xs_a, y_a, lam=float(np.clip(lam_ref * 0.25, 0.5, 40.0)))
            pred_oth = np.clip(expit(np.clip(b0_o + Xs_o @ w_o, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            return {
                "m_fwl": (pv, pq),
                "m_l1": _fit_sparse_l1_logistic(Xa_all, Xv_all, Xq_all, y_a, loc_f),
                "m_nl_pair": _fit_pair_spline_model(Xc_a, Xc_v, Xc_q, y_a, loc_f, is_binary=True, rel_scores=rel)[1:],
                "m_kernel": _fit_nystrom_kernel_model(Xc_a, Xc_v, Xc_q, y_a, loc_f, is_binary=True, ard_scores=rel)[1:],
                "m_lgb": _fit_lgb_binary(Xt_a, Xt_v, Xt_q, y_a, seed=seed),
            }, pred_oth

        fwl_m = _fit_block_fwl_ridge(bf_a, y_a, allow_null_primary=True)
        return {
            "m_fwl": (fwl_m.predict(bf_va), fwl_m.predict(bf_q)),
            "m_enet": _fit_sparse_elasticnet(Xa_all, Xv_all, Xq_all, y_a, loc_f)[1:],
            "m_nl_pair": _fit_pair_spline_model(Xc_a, Xc_v, Xc_q, y_a, loc_f, is_binary=False, rel_scores=rel)[1:],
            "m_kernel": _fit_nystrom_kernel_model(Xc_a, Xc_v, Xc_q, y_a, loc_f, is_binary=False, ard_scores=rel)[1:],
            "m_lgb": _fit_lgb_reg(Xt_a, Xt_v, Xt_q, y_a, objective="regression", seed=seed)[1:],
            "m_mr_huber_lin": _fit_mr_huber_linear(fwl_m, bf_a, bf_va, bf_q, y_a, loc_f)[1:],
            "m_mr_huber_lgb": _fit_mr_huber_lgb(Xt_a, Xt_v, Xt_q, y_a, seed=seed + 17)[1:],
        }, fwl_m.predict(bf_oth)

    def _fit_cate_experts(
        self, A: np.ndarray, Y_s: np.ndarray, e_oof: np.ndarray, e_qf: np.ndarray,
        mu0_oof: np.ndarray, mu1_oof: np.ndarray, mu0_qf: np.ndarray, mu1_qf: np.ndarray,
        m_oof: np.ndarray, phi_dr: np.ndarray, disjoint_preds: list[tuple[np.ndarray, np.ndarray]],
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        *, outcome_type: str, seed: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
        n, K, n_q = len(A), len(fold_blocks), fold_blocks[0][4].n_rows
        is_bin, is_bnd = outcome_type == "binary", outcome_type in ("binary", "rmst")
        W_res, R_res = A - e_oof, Y_s - m_oof
        w_prec = (1.0 / np.clip(m_oof * (1.0 - m_oof), 0.025, 0.25)) if is_bin else np.ones(n)
        w_prec /= max(float(np.mean(w_prec)), 1e-12)
        w_r = w_prec * np.maximum(W_res * W_res, 1e-8)
        safe_W = np.where(np.abs(W_res) > 1e-4, W_res, np.where(W_res >= 0.0, 1e-4, -1e-4))
        yr_cap, dr_cap = (20.0 if is_bnd else 12.0 * _robust_spread(R_res)), 12.0 * _robust_spread(phi_dr)
        y_r, phi_dr_w = np.clip(R_res / safe_W, -yr_cap, yr_cap), np.clip(phi_dr, -dr_cap, dr_cap)
        dina_nuis = dina_mod.nuisances(e_oof, mu0_oof, mu1_oof) if is_bin else None
        c_oof, c_qf, c_tf = {}, {}, {}

        def _reg(nm: str, k: int, va: np.ndarray, tt: np.ndarray, tv: np.ndarray, tq: np.ndarray) -> None:
            if not (np.all(np.isfinite(tt)) and np.all(np.isfinite(tv)) and np.all(np.isfinite(tq))):
                return
            mu = float(np.mean(tt))
            if nm not in c_oof:
                c_oof[nm], c_qf[nm], c_tf[nm] = np.zeros(n), np.zeros((K, n_q)), [np.zeros(0)] * K
            c_oof[nm][va], c_qf[nm][k], c_tf[nm][k] = tv - mu, tq - mu, tt - mu

        for k, (tr, va, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            n_tr, A_tr, Y_tr, W_tr, R_tr = len(tr), A[tr], Y_s[tr], W_res[tr], R_res[tr]
            wp_tr, wr_tr, yr_tr, dr_tr = w_prec[tr], w_r[tr], y_r[tr], phi_dr_w[tr]
            in_f = _swap_symmetric_folds(A_tr.astype(np.int8), 3 if n_tr >= 60 else 2, seed + 503 + k)

            fwl_r = _fit_block_fwl_ridge(bf_tr, yr_tr, sample_weight=wr_tr, allow_null_primary=False)
            _reg("block_fwl_r", k, va, fwl_r.predict(bf_tr), fwl_r.predict(bf_va), fwl_r.predict(bf_q))
            fwl_dr = _fit_block_fwl_ridge(bf_tr, dr_tr, allow_null_primary=False)
            _reg("block_fwl_dr", k, va, fwl_dr.predict(bf_tr), fwl_dr.predict(bf_va), fwl_dr.predict(bf_q))

            m1_tr = A_tr > 0.5
            if int(np.sum(m1_tr)) >= 8 and int(np.sum(~m1_tr)) >= 8:
                mu0_1, mu1_0 = disjoint_preds[k]
                x1 = _fit_block_fwl_ridge(bf_tr.slice_rows(np.where(m1_tr)[0]), Y_tr[m1_tr] - mu0_1, allow_null_primary=False)
                x0 = _fit_block_fwl_ridge(bf_tr.slice_rows(np.where(~m1_tr)[0]), mu1_0 - Y_tr[~m1_tr], allow_null_primary=False)
                _reg("x_learner_fwl", k, va, (1.0 - e_oof[tr]) * x1.predict(bf_tr) + e_oof[tr] * x0.predict(bf_tr), (1.0 - e_oof[va]) * x1.predict(bf_va) + e_oof[va] * x0.predict(bf_va), (1.0 - e_qf[k]) * x1.predict(bf_q) + e_qf[k] * x0.predict(bf_q))

            _reg("sparse_enet_r", k, va, *_fit_sparse_elasticnet(bf_tr.concat(), bf_va.concat(), bf_q.concat(), yr_tr, in_f, sample_weight=wr_tr, allow_null=False, rao_W=W_tr, rao_R=R_tr, rao_wp=wp_tr))

            Xc_tr, Xc_va, Xc_q = bf_tr.compact_matrix(), bf_va.compact_matrix(), bf_q.compact_matrix()
            psi_r_tr = float(np.dot(wp_tr * W_tr, R_tr) / max(float(np.sum(wr_tr)), 1e-12))
            score_vec_tr = wp_tr * W_tr * (R_tr - W_tr * psi_r_tr)
            rao_int = _interaction_augmented_scores(Xc_tr, _cate_rao_scores(Xc_tr, W_tr, R_tr, wp_tr), score_vec_tr)
            _reg("nl_pair_spline_r", k, va, *_fit_pair_spline_model(Xc_tr, Xc_va, Xc_q, yr_tr, in_f, is_binary=False, sample_weight=wr_tr, rel_scores=rao_int, score_vec_tr=score_vec_tr, allow_null=False))
            _reg("nystrom_kernel_r", k, va, *_fit_nystrom_kernel_model(Xc_tr, Xc_va, Xc_q, yr_tr, in_f, is_binary=False, sample_weight=wr_tr, ard_scores=rao_int, allow_null=False))

            tree_cols = _universal_screen_cols(Xc_tr, rao_int, mult=1.4, min_k=max(6, int(round(24.0 / (1.0 + float(Xc_tr.shape[1]) / 48.0)))), max_k=24)
            ad_c = _CanonicalFeatureAdapter(max_cols=24)
            Xt_tr = ad_c.fit_transform(Xc_tr[:, tree_cols]) if len(tree_cols) else np.zeros((n_tr, 0))
            Xt_va = ad_c.transform(Xc_va[:, tree_cols]) if len(tree_cols) else np.zeros((len(va), 0))
            Xt_q = ad_c.transform(Xc_q[:, tree_cols]) if len(tree_cols) else np.zeros((n_q, 0))
            if Xt_tr.shape[1] > 0 and n_tr >= 60:
                try:
                    msl = min(max(5, int(round(2.5 + 0.5 * math.sqrt(n_tr)))), max(5, n_tr // 6))
                    cf = CausalForest(n_estimators=self.cf_trees, max_depth=5, min_samples_leaf=msl, honest=True, max_features=1.0, n_jobs=1, random_state=seed + 650 + k).fit(Xt_tr, W_tr[:, None], R_tr)
                    _reg("causal_forest", k, va, np.asarray(cf.predict(Xt_tr), float).ravel(), np.asarray(cf.predict(Xt_va), float).ravel(), np.asarray(cf.predict(Xt_q), float).ravel())
                except Exception:
                    pass
            _reg("lgb_r", k, va, *_fit_lgb_reg(Xt_tr, Xt_va, Xt_q, yr_tr, sample_weight=wr_tr, is_cate=True, seed=seed + 701 + k, anti_symmetrize=True))

            if is_bin and dina_nuis is not None:
                Xd_tr, _ = fwl_r.build_scaled_matrix(bf_tr)
                Xd_va, _ = fwl_r.build_scaled_matrix(bf_va)
                Xd_q, _ = fwl_r.build_scaled_matrix(bf_q)
                if Xd_tr.shape[1] > 0:
                    if Xd_tr.shape[1] > 80:
                        ad_d = _CanonicalFeatureAdapter(max_cols=80)
                        Xd_tr = ad_d.fit_transform(Xd_tr, scores=_cate_rao_scores(Xd_tr, W_tr, R_tr, wp_tr))
                        Xd_va, Xd_q = ad_d.transform(Xd_va), ad_d.transform(Xd_q)
                    a_t, nu_t, a_v, nu_v = dina_nuis["a"][tr], dina_nuis["nu"][tr], dina_nuis["a"][va], dina_nuis["nu"][va]
                    dn_q, best_r, best_l = dina_mod.nuisances(e_qf[k], mu0_qf[k], mu1_qf[k]), 0.12, float("inf")
                    if len(np.unique(in_f)) >= 2 and n_tr >= 30:
                        for rv in (0.5, 0.12, 0.03):
                            ls = []
                            for ik in np.unique(in_f):
                                itr, iva = in_f != ik, in_f == ik
                                try:
                                    dm = dina_mod.fit(Xd_tr[itr], Y_tr[itr], A_tr[itr], a_t[itr], nu_t[itr], regularization=rv, max_iter=200, tolerance=1e-5)
                                    ls.append(float(np.mean(dina_mod.loss(Y_tr[iva], A_tr[iva], a_t[iva], nu_t[iva], dm.predict(Xd_tr[iva])))))
                                except Exception:
                                    ls = []
                                    break
                            if ls and float(np.mean(ls)) < best_l:
                                best_l, best_r = float(np.mean(ls)), rv
                    try:
                        dm_f = dina_mod.fit(Xd_tr, Y_tr, A_tr, a_t, nu_t, regularization=best_r, max_iter=350, tolerance=1e-6)
                        p0t, p1t = dina_mod.counterfactuals(dm_f.predict(Xd_tr), a_t, nu_t)
                        p0v, p1v = dina_mod.counterfactuals(dm_f.predict(Xd_va), a_v, nu_v)
                        p0q, p1q = dina_mod.counterfactuals(dm_f.predict(Xd_q), dn_q["a"], dn_q["nu"])
                        _reg("dina_bin", k, va, p1t - p0t, p1v - p0v, p1q - p0q)
                    except Exception:
                        pass
            else:
                _reg("huber_r", k, va, *_fit_huber_r_learner(fwl_r, bf_tr, bf_va, bf_q, W_tr, R_tr, in_f))
            if self.include_t_learner:
                _reg("t_plug_stack", k, va, mu1_oof[tr] - mu0_oof[tr], mu1_oof[va] - mu0_oof[va], mu1_qf[k] - mu0_qf[k])
        return c_oof, c_qf, c_tf

    def _fit_pooled_midpoint(
        self, A: np.ndarray, Y_s: np.ndarray, mu0_oof: np.ndarray, mu1_oof: np.ndarray,
        mu0_q: np.ndarray, mu1_q: np.ndarray, ate_s: float, gamma_eb: float,
        delta_tr_folds: list[np.ndarray], delta_lofo: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        folds: np.ndarray, *, outcome_type: str, seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n, K, n_q = len(A), len(fold_blocks), fold_blocks[0][4].n_rows
        is_bnd, is_cont = outcome_type in ("binary", "rmst"), outcome_type == "continuous"
        b_oof_d, b_q_d = {"b_arm_mid": 0.5 * (mu0_oof + mu1_oof)}, {"b_arm_mid": 0.5 * (mu0_q + mu1_q)}

        def _rb(nm: str, va: np.ndarray, pv: np.ndarray, pq: np.ndarray) -> None:
            if nm not in b_oof_d:
                b_oof_d[nm], b_q_d[nm] = np.empty(n), np.zeros(n_q)
            b_oof_d[nm][va], b_q_d[nm] = pv, b_q_d[nm] + pq / float(K)

        for k, (tr, va, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            tau_k = ate_s + gamma_eb * delta_tr_folds[k]
            ym_tr = Y_s[tr] - (A[tr] - 0.5) * (np.clip(tau_k, -0.96, 0.96) if is_bnd else tau_k)
            in_f = _swap_symmetric_folds(A[tr].astype(np.int8), 3 if len(tr) >= 60 else 2, seed + 809 + k)
            fwl_b = _fit_block_fwl_ridge(bf_tr, ym_tr, allow_null_primary=True)
            _rb("b_fwl", va, fwl_b.predict(bf_va), fwl_b.predict(bf_q))
            _rb("b_enet", va, *_fit_sparse_elasticnet(bf_tr.concat(), bf_va.concat(), bf_q.concat(), ym_tr, in_f)[1:])
            Xc_tr, Xc_va, Xc_q = bf_tr.compact_matrix(), bf_va.compact_matrix(), bf_q.compact_matrix()
            rel = _interaction_augmented_scores(Xc_tr, _marginal_relevance_scores(Xc_tr, ym_tr), ym_tr - float(np.mean(ym_tr)))
            _rb("b_nl_pair", va, *_fit_pair_spline_model(Xc_tr, Xc_va, Xc_q, ym_tr, in_f, is_binary=False, rel_scores=rel)[1:])
            _rb("b_kernel", va, *_fit_nystrom_kernel_model(Xc_tr, Xc_va, Xc_q, ym_tr, in_f, is_binary=False, ard_scores=rel)[1:])
            ad_b = _CanonicalFeatureAdapter(max_cols=48)
            Xt_tr, Xt_va, Xt_q = ad_b.fit_transform(Xc_tr, scores=rel), ad_b.transform(Xc_va), ad_b.transform(Xc_q)
            _rb("b_lgb", va, *_fit_lgb_reg(Xt_tr, Xt_va, Xt_q, ym_tr, seed=seed + 851 + k)[1:])
            if is_cont:
                _rb("b_mr_huber_lin", va, *_fit_mr_huber_linear(fwl_b, bf_tr, bf_va, bf_q, ym_tr, in_f)[1:])
                _rb("b_mr_huber_lgb", va, *_fit_mr_huber_lgb(Xt_tr, Xt_va, Xt_q, ym_tr, seed=seed + 877 + k)[1:])

        nms = sorted(b_oof_d)
        B_o, B_q = np.column_stack([b_oof_d[nm] for nm in nms]), np.column_stack([b_q_d[nm] for nm in nms])
        if is_bnd:
            B_o, B_q = np.clip(B_o, 1e-4, 1.0 - 1e-4), np.clip(B_q, 1e-4, 1.0 - 1e-4)
        tau_ref = ate_s + gamma_eb * delta_lofo
        ym_oof = Y_s - (A - 0.5) * (np.clip(tau_ref, -0.96, 0.96) if is_bnd else tau_ref)
        b_oof, b_q, _ = _nested_stack(B_o, B_q, ym_oof, folds, is_binary=False, l2_reg=1e-4)
        return (np.clip(b_oof, 1e-4, 1.0 - 1e-4), np.clip(b_q, 1e-4, 1.0 - 1e-4)) if is_bnd else (b_oof, b_q)

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        n, n_q, A, ot = study.n_ctx, study.n_q, study.A_ctx.astype(np.float64), study.outcome_type
        is_bin, is_rmst = (ot == "binary"), (ot == "rmst")
        is_bnd = is_bin or is_rmst

        t_norm_ctx, ev_ctx = None, None
        if is_bin:
            y_loc, y_scale, Y_s = 0.0, 1.0, study.Y_ctx.astype(np.float64)
            y_surr_prop = Y_s
        elif is_rmst:
            assert study.rmst_horizon is not None and study.event_time_ctx is not None and study.event_indicator_ctx is not None
            y_loc, y_scale = 0.0, float(study.rmst_horizon)
            t_norm_ctx, ev_ctx = study.event_time_ctx.astype(np.float64) / y_scale, study.event_indicator_ctx.astype(np.int8)
            Y_s, y_surr_prop = np.empty(n), np.minimum(t_norm_ctx, 1.0)
        else:
            y_loc, y_scale = _robust_continuous_scale(study.Y_ctx)
            Y_s = (study.Y_ctx.astype(np.float64) - y_loc) / y_scale
            y_surr_prop = Y_s

        n_min_arm = min(int(np.sum(A < 0.5)), int(np.sum(A > 0.5)))
        K = self.n_folds if n_min_arm >= 20 else (3 if n_min_arm >= 10 else 2)
        folds = _swap_symmetric_folds(study.A_ctx, K, seed=seed + 17)

        embedder = self._resolve_note_embedder(study)
        base_feat = MultimodalLongitudinalFeaturizerV2(note_embedder=embedder)
        cache = base_feat.prepare_cache(study)
        fold_blocks = []
        for k in range(K):
            tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
            b_tr, b_va, b_q = base_feat.clone().fit_transform_fold_with_query(study, tr, va, cache=cache)
            fold_blocks.append((tr, va, _sanitize_blocks(b_tr, len(tr)), _sanitize_blocks(b_va, len(va)), _sanitize_blocks(b_q, n_q)))

        e_oof_d, e_qf_d, m0_oof_d, m0_qf_d, m1_oof_d, m1_qf_d = {}, {}, {}, {}, {}, {}
        disjoint_preds: list[tuple[np.ndarray, np.ndarray]] = []

        def _store(od: dict[str, np.ndarray], qd: dict[str, np.ndarray], k: int, va: np.ndarray, res: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> None:
            for nm, (pv, pq) in res.items():
                if nm not in od:
                    od[nm], qd[nm] = np.empty(n), np.zeros((K, n_q))
                od[nm][va], qd[nm][k] = pv, pq

        for k, (tr, va, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            A_tr = A[tr]
            in_f = _swap_symmetric_folds(study.A_ctx[tr], 3 if len(tr) >= 60 else 2, seed + 101 + k)
            loc0, loc1 = _arm_symmetric_inner_folds(A_tr, seed + 211 + k)
            _store(e_oof_d, e_qf_d, k, va, self._fit_propensity_fold(bf_tr, bf_va, bf_q, A_tr, y_surr_prop[tr], in_f, seed + 307 + k))

            i0, i1 = np.where(A_tr < 0.5)[0], np.where(A_tr > 0.5)[0]
            bf0, bf1 = bf_tr.slice_rows(i0), bf_tr.slice_rows(i1)
            if is_rmst:
                assert t_norm_ctx is not None and ev_ctx is not None
                edges_k = _build_fold_rmst_edges(t_norm_ctx[tr], ev_ctx[tr], self.rmst_n_bins)
                s0 = _DiscreteRMSTArmModel(edges_k, seed=seed + 401 + k).fit(bf0, t_norm_ctx[tr][i0], ev_ctx[tr][i0], loc0)
                s1 = _DiscreteRMSTArmModel(edges_k, seed=seed + 401 + k).fit(bf1, t_norm_ctx[tr][i1], ev_ctx[tr][i1], loc1)
                _store(m0_oof_d, m0_qf_d, k, va, {"m_rmst": (s0.predict_mu_and_pseudo(bf_va)[0], s0.predict_mu_and_pseudo(bf_q)[0])})
                _store(m1_oof_d, m1_qf_d, k, va, {"m_rmst": (s1.predict_mu_and_pseudo(bf_va)[0], s1.predict_mu_and_pseudo(bf_q)[0])})
                for arm_v, sm in ((0, s0), (1, s1)):
                    vm = (A[va] < 0.5) if arm_v == 0 else (A[va] >= 0.5)
                    if np.any(vm):
                        vi = va[vm]
                        _, yrr = sm.predict_mu_and_pseudo(bf_va.slice_rows(np.where(vm)[0]), t_norm_ctx[vi], ev_ctx[vi])
                        assert yrr is not None
                        Y_s[vi] = np.clip(yrr, -3.0, 4.0)
                disjoint_preds.append((s0.predict_mu_and_pseudo(bf1)[0], s1.predict_mu_and_pseudo(bf0)[0]))
            else:
                r0, p01 = self._fit_arm_outcome_fold(bf0, bf_va, bf_q, bf1, Y_s[tr][i0], loc0, is_binary=is_bin, seed=seed + 401 + k)
                r1, p10 = self._fit_arm_outcome_fold(bf1, bf_va, bf_q, bf0, Y_s[tr][i1], loc1, is_binary=is_bin, seed=seed + 401 + k)
                _store(m0_oof_d, m0_qf_d, k, va, r0)
                _store(m1_oof_d, m1_qf_d, k, va, r1)
                disjoint_preds.append((p01, p10))

        pi_min = min(float(np.mean(A)), 1.0 - float(np.mean(A)))
        eta_clip = max(0.005, min(0.015, 0.10 * pi_min, 0.5 / math.sqrt(max(float(n), 1.0))))
        e_nms = sorted(e_oof_d)
        e_oof_r, e_q_r, w_e = _nested_stack(np.column_stack([e_oof_d[nm] for nm in e_nms]), np.column_stack([np.mean(e_qf_d[nm], axis=0) for nm in e_nms]), A, folds, is_binary=True)
        e_oof, e_q = _cross_fitted_platt_gate(e_oof_r, e_q_r, A, folds, eta_clip)
        e_qf = np.clip(sum(w_e[j] * e_qf_d[nm] for j, nm in enumerate(e_nms)), eta_clip, 1.0 - eta_clip)

        m_nms = sorted(set(m0_oof_d) & set(m1_oof_d))
        M0_o, M1_o = np.column_stack([m0_oof_d[nm] for nm in m_nms]), np.column_stack([m1_oof_d[nm] for nm in m_nms])
        M0_q, M1_q = np.column_stack([np.mean(m0_qf_d[nm], axis=0) for nm in m_nms]), np.column_stack([np.mean(m1_qf_d[nm], axis=0) for nm in m_nms])
        if len(m_nms) == 1:
            mu0_oof, mu0_q, w_m0 = M0_o[:, 0], M0_q[:, 0], np.array([1.0])
            mu1_oof, mu1_q, w_m1 = M1_o[:, 0], M1_q[:, 0], np.array([1.0])
        else:
            mu0_oof, mu0_q, w_m0 = _nested_stack(M0_o, M0_q, Y_s, folds, is_binary=is_bin, fit_mask=(A < 0.5))
            mu1_oof, mu1_q, w_m1 = _nested_stack(M1_o, M1_q, Y_s, folds, is_binary=is_bin, fit_mask=(A >= 0.5))
            n0_c, n1_c = float(np.sum(A < 0.5)), float(np.sum(A >= 0.5))
            if min(n0_c, n1_c) < 120.0:
                _, _, w_pool = _nested_stack(np.where((A >= 0.5)[:, None], M1_o, M0_o), M0_q, Y_s, folds, is_binary=is_bin)
                w_m0, w_m1 = (n0_c * w_m0 + 30.0 * w_pool) / (n0_c + 30.0), (n1_c * w_m1 + 30.0 * w_pool) / (n1_c + 30.0)
                mu0_oof, mu0_q, mu1_oof, mu1_q = M0_o @ w_m0, M0_q @ w_m0, M1_o @ w_m1, M1_q @ w_m1
                if is_bnd:
                    mu0_oof, mu0_q = np.clip(mu0_oof, 1e-5, 1.0 - 1e-5), np.clip(mu0_q, 1e-5, 1.0 - 1e-5)
                    mu1_oof, mu1_q = np.clip(mu1_oof, 1e-5, 1.0 - 1e-5), np.clip(mu1_q, 1e-5, 1.0 - 1e-5)
        mu0_qf = sum(w_m0[j] * m0_qf_d[nm] for j, nm in enumerate(m_nms))
        mu1_qf = sum(w_m1[j] * m1_qf_d[nm] for j, nm in enumerate(m_nms))

        ate_res = _honest_ate_and_ci(A, Y_s, e_oof, mu0_oof, mu1_oof, folds, is_bounded=is_bnd)
        psi0_s, psi1_s, ate_s, ess_ate = ate_res["psi0_s"], ate_res["psi1_s"], ate_res["ate_s"], ate_res["ess_ate"]
        e_co, m_co = _prop_1_3_residual_debias(A, Y_s, e_oof, mu0_oof, mu1_oof, ate_s, folds, eta_clip, is_bounded=is_bnd)

        c_oof, c_qf, c_tf = self._fit_cate_experts(A, Y_s, e_co, e_qf, mu0_oof, mu1_oof, mu0_qf, mu1_qf, m_co, ate_res["phi_i"], disjoint_preds, fold_blocks, outcome_type=ot, seed=seed)
        wp_c = (1.0 / np.clip(m_co * (1.0 - m_co), 0.025, 0.25)) if is_bin else np.ones(n)
        wp_c /= max(float(np.mean(wp_c)), 1e-12)
        cate_res = _lofo_stack_and_gate_cate(
            c_oof, c_qf, c_tf, A - e_co, Y_s - m_co, wp_c, ate_res["phi_i"], ate_s, ess_ate,
            folds, is_bounded=is_bnd, gate_calibration=self.gate_calibration,
        )
        gamma_eb, d_lofo, d_q = cate_res["gamma_eb"], cate_res["delta_lofo"], cate_res["delta_q"]

        b_oof, b_q = self._fit_pooled_midpoint(A, Y_s, mu0_oof, mu1_oof, mu0_q, mu1_q, ate_s, gamma_eb, cate_res["delta_tr_folds"], d_lofo, fold_blocks, folds, outcome_type=ot, seed=seed)
        gamma_star = _arm_coherence_guard(b_oof, d_lofo, ate_s, gamma_eb, A, Y_s, psi0_s, psi1_s, outcome_type=ot)
        mu0_qs, mu1_qs, tau_qs = _calibrate_and_reconstruct_arms(
            b_oof, b_q, ate_s + gamma_star * d_lofo, ate_s + (gamma_star * cate_res["bag_deatten"]) * d_q,
            A, Y_s, e_oof, psi0_s, psi1_s, outcome_type=ot,
        )
        return CausalPrediction(
            mu0=mu0_qs * y_scale + y_loc, mu1=mu1_qs * y_scale + y_loc, cate=tau_qs * y_scale,
            ate=ate_s * y_scale, ate_se=ate_res["ate_se_s"] * y_scale,
            ate_ci_low=ate_res["ci_low_s"] * y_scale, ate_ci_high=ate_res["ci_high_s"] * y_scale,
            propensity_q=e_q,
            extra={
                "eta_clip": eta_clip, "nu_eff": ate_res["nu_eff"], "ess_ate": ess_ate,
                "t_het": cate_res["t_het"], "m_gate": cate_res["m_gate"], "nu_het": cate_res["nu_het"],
                "gamma_eb": gamma_eb, "gamma_star": gamma_star, "bag_deatten": cate_res["bag_deatten"],
                "cate_weights": cate_res["weights"], "neural_text_active": embedder is not None,
                **({"gate_calibration": self.gate_calibration} if self.gate_calibration != "v2" else {}),
                **({"include_t_learner": True} if self.include_t_learner else {}),
            },
        )


class UnifiedCausalPipelineV21(UnifiedCausalPipelineV2):
    """V2.1 Specificity-Power Calibrated Pipeline (nested-LOFO c_0 + MAD-winsorized continuous gate)."""

    name: str = "unified_causal_pipeline_v2_1"

    def __init__(
        self, *, n_folds: int = 5, use_neural_text: bool = True, note_embedder: Any | None = None,
        neural_device: str = "auto", rmst_n_bins: int = 20, cf_trees: int = 120,
        gate_calibration: str = "v2.1", include_t_learner: bool = False,
    ) -> None:
        super().__init__(
            n_folds=n_folds, use_neural_text=use_neural_text, note_embedder=note_embedder,
            neural_device=neural_device, rmst_n_bins=rmst_n_bins, cf_trees=cf_trees,
            gate_calibration=gate_calibration, include_t_learner=include_t_learner,
        )


class UnifiedCausalPipelineV22(UnifiedCausalPipelineV21):
    """V2.2 Pipeline: V2.1 gate calibration + zero-extra-compute fold-centered stacked T-learner expert."""

    name: str = "unified_causal_pipeline_v2_2"

    def __init__(
        self, *, n_folds: int = 5, use_neural_text: bool = True, note_embedder: Any | None = None,
        neural_device: str = "auto", rmst_n_bins: int = 20, cf_trees: int = 120,
        gate_calibration: str = "v2.1", include_t_learner: bool = True,
    ) -> None:
        super().__init__(
            n_folds=n_folds, use_neural_text=use_neural_text, note_embedder=note_embedder,
            neural_device=neural_device, rmst_n_bins=rmst_n_bins, cf_trees=cf_trees,
            gate_calibration=gate_calibration, include_t_learner=include_t_learner,
        )
