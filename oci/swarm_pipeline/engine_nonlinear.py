"""Adaptive Nonlinear, Tree-Kernel & Reparameterized-Contrast Causal Pipeline (v3).

Implements ``NonlinearAdaptiveCausalPipeline(CausalEstimator)`` — a nonparametric,
tree/forest/kernel/reparameterized-likelihood causal architecture designed to excel
on nonlinearities, thresholds, higher-order & cross-modal interactions, extreme
baseline risks, and imbalanced/low-overlap cohorts while maintaining strict
do-no-harm on high-dimensional noise and null regimes.

Core design principles (strictly factual-only, zero oracle access):
1. Native cached fold-local ``MultimodalLongitudinalFeaturizer`` integration with
   clinical modality-gated hierarchical nested views:
   - Protected ``manual`` anchor (exact do-no-harm) + universal log(p) sparse view
     for high-dimensional tabular inputs
   - Structured longitudinal views (``struct_ts``, ``struct_ts_screened``,
     ``compact_dense``) keeping clinical lab/vital/PRO trajectories cleanly
     separated from noisy high-dimensional sparse text
   - Theorem 4.2 Z-residualized incremental text/history views (``mm_top_screened`` /
     ``hist_screened``) capturing sharp text & cross-modal Z x H signals without
     crowding out manual confounders.
2. Nonlinear cross-fitted nuisance super-learner (Nystrom ARD-RBF & Unweighted
   Poly2 kernels, fold-screened pairwise/hinge/quadratic basis, deterministic
   single-threaded LightGBM, coupled symmetric S-models, sparse L1/ElasticNet,
   and L2 anchors) stacked by honest out-of-fold proper scoring rules.
3. Exact semiparametric TMLE ATE & arm marginals with honest EIF SE.
4. Diverse nonlinear & reparameterized orthogonal CATE library:
   - Exact Constant / Null Anchor
   - Honest CausalForest (econml.grf.CausalForest, honest=True, max_features=1.0)
   - Boosted Orthogonal Learners (LightGBM R-Learner & DR-Learner)
   - Smooth ARD-RBF & Unweighted Poly2 Kernel R-Learners (closed-form LOO-CV)
   - Fold-Screened Pairwise Interaction, Hinge & Quadratic R-Learner (Ridge/ENet)
   - Symmetric Bernoulli Log-Odds Reparameterization (Gao-Hastie DINA: linear,
     interaction, & kernel)
   - Symmetric X-Learner (LightGBM & Kernel, imbalanced/poor-overlap specialist)
   - Stacked Nonlinear Nuisance Plug-in Contrast Anchor (mu1 - mu0)
   Combined via top-K pre-calibrated simplex leave-one-fold-out variance-weighted
   R-loss stacking + single smooth Empirical-Bayes calibration & null gate.
5. Counterfactual-shift-aware calibrated arm reconstruction:
   - Continuous: stacked nonlinear pooled residualized midpoint anchored to TMLE.
   - Binary: nonlinear midpoint + 1D counterfactual IPW-NLL logit slope calibration
     with coupled box-constrained TMLE shift & rare-outcome feasibility guard.

Exact structural invariances guaranteed by construction:
- Treatment-label swap equivariance (A <-> 1 - A)
- Continuous affine equivariance (Y -> a*Y + b)
- Column-permutation and binary {0, 1} coding invariance
- Strict query-batch independence (row-wise predictions depend only on context)
- Strict fold-local fitting & single-threaded CPU execution (n_jobs=1).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any, Callable, Sequence
import warnings

from econml.grf import CausalForest
import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LogisticRegression

from benchmarks.swarm_bench_v1.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
)
from oci.models import dina as dina_mod
from oci.utils.calibration import PlattRecalibration

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEG_CUES = frozenset({"no", "not", "without", "denies", "denied", "negative", "absent", "never", "free"})
_EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Symmetry-preserving splits & cached MultimodalLongitudinalFeaturizer adapter
# ---------------------------------------------------------------------------


def _swap_symmetric_folds(A: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Stratified K-fold split bit-for-bit identical under A -> 1 - A."""
    n = len(A)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    p0 = perm[A[perm] == 0]
    p1 = perm[A[perm] == 1]
    folds[p0] = np.arange(len(p0)) % n_folds
    folds[p1] = np.arange(len(p1)) % n_folds
    return folds


@dataclass(frozen=True)
class _BlockBundle:
    """Uniform block-separated feature container."""

    blocks: dict[str, np.ndarray]
    block_order: tuple[str, ...]


def _try_load_shared_featurizer() -> Any | None:
    try:
        from oci.swarm_pipeline.featurizer import MultimodalLongitudinalFeaturizer

        return MultimodalLongitudinalFeaturizer
    except Exception:
        return None


def _tokenize_note_negation(text: str) -> list[str]:
    words = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    neg_rem = 0
    for j, w in enumerate(words):
        if w in _NEG_CUES:
            neg_rem = 2
            out.append(w)
            continue
        tok = f"neg_{w}" if neg_rem > 0 else w
        if neg_rem > 0:
            neg_rem -= 1
        out.append(tok)
        if j + 1 < len(words):
            out.append(f"{tok}_{words[j + 1]}")
    return out


@dataclass(frozen=True)
class _ParsedPatientHistory:
    ts_map: dict[tuple[str, str], tuple[float, ...]]
    note_stats: tuple[float, float, float, float, float]
    all_counts: Counter[str]


def _parse_single_history(h: PatientHistory) -> _ParsedPatientHistory:
    ts_map: dict[tuple[str, str], tuple[float, ...]] = {}
    for kind, mp in (("labs", h.labs), ("vitals", h.vitals), ("pros", h.pros)):
        for key, obs in mp.items():
            if not obs:
                continue
            days = np.fromiter((d for d, _ in obs), dtype=np.float64, count=len(obs))
            vals = np.fromiter((v for _, v in obs), dtype=np.float64, count=len(obs))
            order = np.argsort(days)
            days, vals = days[order], vals[order]
            last_v, first_v = float(vals[-1]), float(vals[0])
            mean_v, min_v, max_v = float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))
            std_v = float(np.std(vals)) if len(vals) >= 2 else 0.0
            if len(days) >= 2 and float(np.var(days)) > 1e-8:
                dc = days - float(np.mean(days))
                slope = float(np.dot(dc, vals - mean_v) / np.dot(dc, dc)) * 180.0
            else:
                slope = 0.0
            w60 = np.exp(days / 60.0)
            rec60 = float(np.dot(w60, vals) / max(float(np.sum(w60)), 1e-12))
            ts_map[(kind, key)] = (
                last_v, first_v, mean_v, min_v, max_v, std_v, slope, last_v - first_v, rec60, float(len(vals)), 1.0
            )
    n_notes = len(h.notes)
    all_counts: Counter[str] = Counter()
    if n_notes > 0:
        ndays = np.fromiter((nt.day for nt in h.notes), dtype=np.float64, count=n_notes)
        note_stats = (
            float(n_notes),
            float(np.sum(ndays >= -14.0)),
            float(np.sum(ndays >= -60.0)),
            float(np.max(ndays) - np.min(ndays)),
            float(np.mean([len(nt.text) for nt in h.notes])),
        )
        for nt in h.notes:
            all_counts.update(_tokenize_note_negation(nt.text))
    else:
        note_stats = (0.0, 0.0, 0.0, 0.0, 0.0)
    return _ParsedPatientHistory(ts_map=ts_map, note_stats=note_stats, all_counts=all_counts)


class _NumericBlockScaler:
    """Fold-local median impute + missingness indicators + mean/std standardization."""

    def __init__(self) -> None:
        self.medians: np.ndarray = np.empty(0, dtype=np.float64)
        self.miss_cols: np.ndarray = np.empty(0, dtype=np.int64)
        self.means: np.ndarray = np.empty(0, dtype=np.float64)
        self.stds: np.ndarray = np.empty(0, dtype=np.float64)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        is_nan = ~np.isfinite(arr)
        miss_rate = np.mean(is_nan, axis=0)
        self.miss_cols = np.where((miss_rate > 0.005) & (miss_rate < 0.995))[0]
        self.medians = np.zeros(arr.shape[1], dtype=np.float64)
        for j in range(arr.shape[1]):
            valid = arr[~is_nan[:, j], j]
            self.medians[j] = float(np.median(valid)) if len(valid) > 0 else 0.0
        imp = np.where(is_nan, self.medians[None, :], arr)
        if len(self.miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, self.miss_cols].astype(np.float64)])
        self.means = np.mean(imp, axis=0)
        stds = np.std(imp, axis=0)
        self.stds = np.where(stds > 1e-8, stds, 1.0)
        return np.clip((imp - self.means[None, :]) / self.stds[None, :], -8.0, 8.0)

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        is_nan = ~np.isfinite(arr)
        imp = np.where(is_nan, self.medians[None, :], arr)
        if len(self.miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, self.miss_cols].astype(np.float64)])
        return np.clip((imp - self.means[None, :]) / self.stds[None, :], -8.0, 8.0)


class _FallbackFoldBlockFeaturizer:
    """Fallback fold-local featurizer used only if shared featurizer is unavailable."""

    def __init__(self, text_svd_dim: int = 24, max_vocab: int = 280) -> None:
        self.text_svd_dim = text_svd_dim
        self.max_vocab = max_vocab
        self.manual_scaler: _NumericBlockScaler | None = None
        self.ts_scaler: _NumericBlockScaler | None = None
        self.series_keys: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float64)
        self.svd_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self.svd_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.svd_sd: np.ndarray = np.empty(0, dtype=np.float64)
        self.lex_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self.lex_sd: np.ndarray = np.empty(0, dtype=np.float64)

    def _ts_matrix(self, parsed: list[_ParsedPatientHistory]) -> np.ndarray:
        n = len(parsed)
        out = np.full((n, len(self.series_keys) * 11 + 5), np.nan, dtype=np.float64)
        for i, p in enumerate(parsed):
            col = 0
            for key in self.series_keys:
                vals = p.ts_map.get(key)
                if vals is not None:
                    out[i, col : col + 11] = vals
                else:
                    out[i, col + 9] = 0.0
                    out[i, col + 10] = 0.0
                col += 11
            out[i, col : col + 5] = p.note_stats
        return out

    def _text_matrix(self, parsed: list[_ParsedPatientHistory]) -> np.ndarray:
        n, v = len(parsed), len(self.vocab)
        if v == 0:
            return np.zeros((n, 0), dtype=np.float64)
        M = np.zeros((n, v), dtype=np.float64)
        for i, p in enumerate(parsed):
            for tok, cnt in p.all_counts.items():
                j = self.vocab.get(tok)
                if j is not None:
                    M[i, j] = np.log1p(float(cnt))
        M *= self.idf[None, :]
        return np.divide(M, np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12))

    def fit_transform(
        self, X_manual: np.ndarray | None, parsed: list[_ParsedPatientHistory] | None
    ) -> _BlockBundle:
        blocks: dict[str, np.ndarray] = {}
        order: list[str] = []
        if X_manual is not None and X_manual.shape[1] > 0:
            self.manual_scaler = _NumericBlockScaler()
            blocks["manual"] = self.manual_scaler.fit_transform(X_manual)
            order.append("manual")
        if parsed is not None:
            key_set: set[tuple[str, str]] = set()
            df: Counter[str] = Counter()
            for p in parsed:
                key_set.update(p.ts_map.keys())
                for tok in p.all_counts.keys():
                    df[tok] += 1
            self.series_keys = sorted(key_set)
            ts_raw = self._ts_matrix(parsed)
            if ts_raw.shape[1] > 0:
                self.ts_scaler = _NumericBlockScaler()
                blocks["longitudinal_ts"] = self.ts_scaler.fit_transform(ts_raw)
                order.append("longitudinal_ts")
            n = len(parsed)
            eligible = [(c, t) for t, c in df.items() if max(3, int(0.01 * n)) <= c <= int(0.95 * n)]
            eligible.sort(key=lambda item: (-item[0], item[1]))
            chosen = [t for _, t in eligible[: self.max_vocab]]
            self.vocab = {t: j for j, t in enumerate(chosen)}
            if chosen:
                df_arr = np.array([df[t] for t in chosen], dtype=np.float64)
                self.idf = np.log((n + 1.0) / (df_arr + 1.0)) + 1.0
                M = self._text_matrix(parsed)
                self.svd_mean = np.mean(M, axis=0)
                Mc = M - self.svd_mean[None, :]
                k = min(self.text_svd_dim, Mc.shape[0] - 1, Mc.shape[1])
                if k > 0:
                    evals, evecs = np.linalg.eigh(Mc.T @ Mc)
                    ord_k = np.argsort(evals)[::-1][:k]
                    ord_k = ord_k[evals[ord_k] > 1e-10]
                    self.svd_proj = evecs[:, ord_k]
                    for j in range(self.svd_proj.shape[1]):
                        if self.svd_proj[int(np.argmax(np.abs(self.svd_proj[:, j]))), j] < 0:
                            self.svd_proj[:, j] *= -1.0
                    T_svd = Mc @ self.svd_proj
                    sd = np.std(T_svd, axis=0)
                    self.svd_sd = np.where(sd > 1e-8, sd, 1.0)
                    blocks["text_svd"] = np.clip(T_svd / self.svd_sd[None, :], -8.0, 8.0)
                    order.append("text_svd")
                self.lex_mean = np.mean(M, axis=0)
                lsd = np.std(M, axis=0)
                self.lex_sd = np.where(lsd > 1e-8, lsd, 1.0)
                blocks["text_lexical"] = np.clip((M - self.lex_mean[None, :]) / self.lex_sd[None, :], -8.0, 8.0)
                order.append("text_lexical")
        return _BlockBundle(blocks=blocks, block_order=tuple(order))

    def transform(
        self, X_manual: np.ndarray | None, parsed: list[_ParsedPatientHistory] | None
    ) -> _BlockBundle:
        blocks: dict[str, np.ndarray] = {}
        order: list[str] = []
        if self.manual_scaler is not None and X_manual is not None:
            blocks["manual"] = self.manual_scaler.transform(X_manual)
            order.append("manual")
        if parsed is not None:
            if self.ts_scaler is not None:
                blocks["longitudinal_ts"] = self.ts_scaler.transform(self._ts_matrix(parsed))
                order.append("longitudinal_ts")
            if self.vocab:
                M = self._text_matrix(parsed)
                if self.svd_proj.shape[1] > 0:
                    blocks["text_svd"] = np.clip(((M - self.svd_mean[None, :]) @ self.svd_proj) / self.svd_sd[None, :], -8.0, 8.0)
                    order.append("text_svd")
                blocks["text_lexical"] = np.clip((M - self.lex_mean[None, :]) / self.lex_sd[None, :], -8.0, 8.0)
                order.append("text_lexical")
        return _BlockBundle(blocks=blocks, block_order=tuple(order))


def _sanitize_block_bundle(raw_bf: Any) -> _BlockBundle:
    blocks: dict[str, np.ndarray] = {}
    order: list[str] = []
    for name in raw_bf.block_order:
        arr = raw_bf.blocks.get(name)
        if arr is None or arr.shape[1] == 0:
            continue
        arr = np.asarray(arr, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        arr = np.clip(arr, -10.0, 10.0)
        blocks[name] = arr
        order.append(name)
    return _BlockBundle(blocks=blocks, block_order=tuple(order))


def _build_all_fold_blocks(
    study: FactualStudy, folds: np.ndarray, n_folds: int
) -> list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]]:
    """Build strictly fold-local (tr, va, q) BlockBundles using cached shared featurizer."""
    shared_cls = _try_load_shared_featurizer()
    if shared_cls is not None:
        feat_proto = shared_cls()
        cache = feat_proto.prepare_cache(study) if hasattr(feat_proto, "prepare_cache") else None
        out: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]] = []
        for k in range(n_folds):
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            feat = feat_proto.clone() if hasattr(feat_proto, "clone") else shared_cls()
            if hasattr(feat, "fit_transform_fold_with_query"):
                raw_tr, raw_va, raw_q = feat.fit_transform_fold_with_query(
                    study, tr_idx, va_idx, cache=cache
                )
            else:
                X_tr_m = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
                X_va_m = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
                H_tr = None if study.histories_ctx is None else tuple(study.histories_ctx[int(i)] for i in tr_idx)
                H_va = None if study.histories_ctx is None else tuple(study.histories_ctx[int(i)] for i in va_idx)
                raw_tr = feat.fit_transform(X_tr_m, H_tr, feature_names=study.manual_feature_names or None)
                raw_va = feat.transform(X_va_m, H_va)
                raw_q = feat.transform(study.X_manual_q, study.histories_q)
            b_tr = _sanitize_block_bundle(raw_tr)
            b_va = _sanitize_block_bundle(raw_va)
            b_q = _sanitize_block_bundle(raw_q)
            if "manual" in b_tr.blocks:
                tr_m = b_tr.blocks["manual"]
                mu = np.mean(tr_m, axis=0)
                sd = np.std(tr_m, axis=0)
                sd = np.where(sd > 1e-8, sd, 1.0)
                b_tr.blocks["manual"] = np.clip((tr_m - mu) / sd, -8.0, 8.0)
                b_va.blocks["manual"] = np.clip((b_va.blocks["manual"] - mu) / sd, -8.0, 8.0)
                b_q.blocks["manual"] = np.clip((b_q.blocks["manual"] - mu) / sd, -8.0, 8.0)
            out.append((tr_idx, va_idx, b_tr, b_va, b_q))
        return out

    parsed_ctx = [_parse_single_history(h) for h in study.histories_ctx] if study.histories_ctx is not None else None
    parsed_q = [_parse_single_history(h) for h in study.histories_q] if study.histories_q is not None else None
    out = []
    for k in range(n_folds):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        X_tr_m = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
        X_va_m = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
        p_tr = None if parsed_ctx is None else [parsed_ctx[int(i)] for i in tr_idx]
        p_va = None if parsed_ctx is None else [parsed_ctx[int(i)] for i in va_idx]
        fb = _FallbackFoldBlockFeaturizer()
        out.append((tr_idx, va_idx, fb.fit_transform(X_tr_m, p_tr), fb.transform(X_va_m, p_va), fb.transform(study.X_manual_q, parsed_q)))
    return out


# ---------------------------------------------------------------------------
# 2. Invariant screening, pairwise/hinge basis, & clinical modality hierarchy
# ---------------------------------------------------------------------------


def _marginal_relevance_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Permutation-, flip-, and affine-y-invariant univariate relevance (linear + quadratic)."""
    n, p = X.shape
    if p == 0 or n < 5:
        return np.zeros(p, dtype=np.float64)
    yc = y - float(np.mean(y))
    y_norm = float(np.linalg.norm(yc))
    if y_norm < 1e-12:
        return np.zeros(p, dtype=np.float64)
    yn = yc / y_norm

    Xc = X - np.mean(X, axis=0, keepdims=True)
    x_norm = np.linalg.norm(Xc, axis=0)
    valid = x_norm > 1e-10
    r_lin = np.zeros(p, dtype=np.float64)
    r_lin[valid] = (Xc[:, valid].T @ yn) / x_norm[valid]
    s_lin = float(n) * (r_lin**2)

    X2 = Xc**2
    X2c = X2 - np.mean(X2, axis=0, keepdims=True)
    x2_norm = np.linalg.norm(X2c, axis=0)
    valid2 = x2_norm > 1e-10
    r_quad = np.zeros(p, dtype=np.float64)
    r_quad[valid2] = (X2c[:, valid2].T @ yn) / x2_norm[valid2]
    s_quad = float(n) * (r_quad**2)

    return np.maximum(s_lin, 0.7 * s_quad)


def _cate_rao_scores(
    X: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    inv_var: np.ndarray | None = None,
) -> np.ndarray:
    """Exact variance-weighted R-learner Rao z^2 score (linear + quadratic)."""
    n, p = X.shape
    if p == 0 or n < 10:
        return np.zeros(p, dtype=np.float64)
    iv = np.ones(n, dtype=np.float64) if inv_var is None else inv_var
    w2 = iv * (W_res**2)
    w2_sum = float(np.sum(w2))
    if w2_sum < 1e-12:
        return np.zeros(p, dtype=np.float64)
    psi_r = float(np.dot(iv * W_res, R_res) / w2_sum)
    e_res = R_res - W_res * psi_r
    e_var = max(float(np.mean(iv * (e_res**2))), 1e-12)
    we = iv * W_res * e_res

    def _score_basis(B: np.ndarray) -> np.ndarray:
        Bc = B - np.mean(B, axis=0, keepdims=True)
        num = Bc.T @ we
        den = e_var * ((Bc**2).T @ w2)
        out = np.zeros(p, dtype=np.float64)
        valid = den > 1e-12
        out[valid] = (num[valid] ** 2) / den[valid]
        return out

    return np.maximum(_score_basis(X), 0.7 * _score_basis(X**2))


def _ard_weights_from_scores(scores: np.ndarray, *, sparse: bool = False) -> np.ndarray:
    """Smooth normalized ARD weights (sum = 1).

    When ``sparse=False`` and ``p <= 40``, keeps all columns active via soft
    relevance weighting so pure zero-main-effect interactions survive intact.
    When ``sparse=True`` (or ``p > 40``), suppresses high-dimensional noise via
    log(p) thresholding.
    """
    p = len(scores)
    if p == 0:
        return np.empty(0, dtype=np.float64)
    if (not sparse and p <= 40) or p <= 18:
        w = 1.0 + 0.45 * np.sqrt(np.maximum(scores, 0.0))
        return w / float(np.sum(w))
    thresh = max(1.0, 1.0 * float(np.log(max(p, 2))))
    excess = np.maximum(scores - thresh, 0.0)
    if float(np.max(excess)) <= 1e-6:
        return np.full(p, 1.0 / p, dtype=np.float64)
    w_sparse = excess / float(np.sum(excess))
    floor_frac = 0.06 if sparse else 0.10
    w = (1.0 - floor_frac) * w_sparse + floor_frac * (1.0 / p)
    return w / float(np.sum(w))


def _select_universal_sparse_cols(
    scores: np.ndarray, *, mult: float = 1.75, min_k: int = 3, max_k: int = 24
) -> np.ndarray:
    p = len(scores)
    if p <= min_k:
        return np.arange(p, dtype=np.int64)
    thr = mult * float(np.log(max(p, 2)))
    above = np.where(scores >= thr)[0]
    if len(above) >= min_k:
        if len(above) > max_k:
            sub = above[np.argsort(-scores[above], kind="mergesort")[:max_k]]
            return np.sort(sub)
        return np.sort(above)
    return np.sort(np.argsort(-scores, kind="mergesort")[:min_k])


def _select_top_k_cols(scores: np.ndarray, k: int) -> np.ndarray:
    p = len(scores)
    if p <= k:
        return np.arange(p, dtype=np.int64)
    return np.sort(np.argsort(-scores, kind="mergesort")[:k])


def _build_screened_interaction_features(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    score_fn: Callable[[np.ndarray], np.ndarray],
    *,
    max_base_cols: int = 36,
    max_pairs: int = 16,
    max_quads: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-local screened pairwise products X_a*X_b + even nonlinearities (X_a^2, |X_a|)."""
    n_tr, p = X_tr.shape
    if p < 2 or n_tr < 25:
        return X_tr, X_va, X_q

    if p > max_base_cols:
        base_idx = _select_top_k_cols(score_fn(X_tr), max_base_cols)
    else:
        base_idx = np.arange(p, dtype=np.int64)

    m = len(base_idx)
    iu, ju = np.triu_indices(m, k=1)
    a_idx, b_idx = base_idx[iu], base_idx[ju]

    P_tr = X_tr[:, a_idx] * X_tr[:, b_idx]
    p_sc = score_fn(P_tr)
    n_pairs = len(p_sc)
    pair_thr = max(2.5, 1.05 * float(np.log(max(n_pairs, 2))))
    good_pairs = np.where(p_sc >= pair_thr)[0]
    if len(good_pairs) > max_pairs:
        good_pairs = good_pairs[np.argsort(-p_sc[good_pairs], kind="mergesort")[:max_pairs]]
    good_pairs = np.sort(good_pairs)

    non_bin = [int(j) for j in base_idx if np.unique(np.round(X_tr[:, j], 6)).size > 2]
    good_quads_cols: list[int] = []
    good_abs_cols: list[int] = []
    if non_bin:
        q_thr = max(2.5, 1.05 * float(np.log(max(len(non_bin), 2))))
        q_sc = score_fn(X_tr[:, non_bin] ** 2)
        gq = np.where(q_sc >= q_thr)[0]
        if len(gq) > max_quads:
            gq = gq[np.argsort(-q_sc[gq], kind="mergesort")[:max_quads]]
        good_quads_cols = [non_bin[int(idx)] for idx in np.sort(gq)]

        a_sc = score_fn(np.abs(X_tr[:, non_bin]))
        ga = np.where(a_sc >= q_thr)[0]
        if len(ga) > max_quads:
            ga = ga[np.argsort(-a_sc[ga], kind="mergesort")[:max_quads]]
        good_abs_cols = [non_bin[int(idx)] for idx in np.sort(ga)]

    extra_tr: list[np.ndarray] = []
    extra_va: list[np.ndarray] = []
    extra_q: list[np.ndarray] = []

    def _append_scaled(M_tr: np.ndarray, M_va: np.ndarray, M_q: np.ndarray) -> None:
        mu = np.mean(M_tr, axis=0)
        sd = np.std(M_tr, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        extra_tr.append(np.clip((M_tr - mu) / sd, -8.0, 8.0))
        extra_va.append(np.clip((M_va - mu) / sd, -8.0, 8.0))
        extra_q.append(np.clip((M_q - mu) / sd, -8.0, 8.0))

    if len(good_pairs) > 0:
        pa, pb = a_idx[good_pairs], b_idx[good_pairs]
        _append_scaled(X_tr[:, pa] * X_tr[:, pb], X_va[:, pa] * X_va[:, pb], X_q[:, pa] * X_q[:, pb])
    if good_quads_cols:
        _append_scaled(X_tr[:, good_quads_cols] ** 2, X_va[:, good_quads_cols] ** 2, X_q[:, good_quads_cols] ** 2)
    if good_abs_cols:
        _append_scaled(np.abs(X_tr[:, good_abs_cols]), np.abs(X_va[:, good_abs_cols]), np.abs(X_q[:, good_abs_cols]))

    if not extra_tr:
        return X_tr, X_va, X_q
    return (
        np.hstack([X_tr] + extra_tr),
        np.hstack([X_va] + extra_va),
        np.hstack([X_q] + extra_q),
    )


def _concat_blocks(bundle: _BlockBundle, names: Sequence[str]) -> np.ndarray:
    parts = [bundle.blocks[nm] for nm in names if nm in bundle.blocks and bundle.blocks[nm].shape[1] > 0]
    if not parts:
        n = next(iter(bundle.blocks.values())).shape[0]
        return np.zeros((n, 0), dtype=np.float64)
    return np.hstack(parts) if len(parts) > 1 else parts[0]


def _build_nested_views(
    b_tr: _BlockBundle,
    b_va: _BlockBundle,
    b_q: _BlockBundle,
    score_fn: Callable[[np.ndarray], np.ndarray],
    *,
    orth_score_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    max_screen_k: int = 24,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]], list[str]]:
    """Clinical modality-gated nested views (strictly fold-local on tr_idx).

    Each view entry is ``(X_tr, X_va, X_q, n_protected_manual)`` so downstream
    linear/logistic models apply Theorem 4.2 differential block penalties between
    protected ``manual`` covariates and high-dimensional unstructured history.
    """
    views: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    nl_views: list[str] = []
    has_manual = "manual" in b_tr.blocks
    hist_blocks = [nm for nm in b_tr.block_order if nm != "manual"]
    has_history = len(hist_blocks) > 0
    h_score = orth_score_fn if orth_score_fn is not None else score_fn

    manual_protected: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    n_prot = 0
    if has_manual:
        Xm_tr, Xm_va, Xm_q = b_tr.blocks["manual"], b_va.blocks["manual"], b_q.blocks["manual"]
        views["manual"] = (Xm_tr, Xm_va, Xm_q, Xm_tr.shape[1])
        if Xm_tr.shape[1] > 32:
            sc_m = score_fn(Xm_tr)
            idx_sp = _select_universal_sparse_cols(sc_m, mult=1.75, min_k=3, max_k=max_screen_k)
            views["manual_sparse"] = (Xm_tr[:, idx_sp], Xm_va[:, idx_sp], Xm_q[:, idx_sp], len(idx_sp))
            manual_protected = (Xm_tr[:, idx_sp], Xm_va[:, idx_sp], Xm_q[:, idx_sp])
            n_prot = len(idx_sp)
            nl_views.append("manual_sparse")
            idx_med = _select_top_k_cols(sc_m, max_screen_k)
            views["manual_screened"] = (Xm_tr[:, idx_med], Xm_va[:, idx_med], Xm_q[:, idx_med], len(idx_med))
        else:
            manual_protected = (Xm_tr, Xm_va, Xm_q)
            n_prot = Xm_tr.shape[1]
            nl_views.append("manual")

    if has_history:
        # Per-block modality views (paired with protected manual when present) — Thm 4.1/4.2!
        for bname in hist_blocks:
            Xb_tr, Xb_va, Xb_q = b_tr.blocks[bname], b_va.blocks[bname], b_q.blocks[bname]
            if Xb_tr.shape[1] == 0:
                continue
            if manual_protected is not None:
                views[f"blk_{bname}"] = (
                    np.hstack([manual_protected[0], Xb_tr]),
                    np.hstack([manual_protected[1], Xb_va]),
                    np.hstack([manual_protected[2], Xb_q]),
                    n_prot,
                )
            else:
                views[f"blk_{bname}"] = (Xb_tr, Xb_va, Xb_q, 0)

        # Compact screened structured trajectories (never diluted by sparse text)
        if "longitudinal_ts" in b_tr.blocks and b_tr.blocks["longitudinal_ts"].shape[1] > 0:
            Xts_tr, Xts_va, Xts_q = (
                b_tr.blocks["longitudinal_ts"],
                b_va.blocks["longitudinal_ts"],
                b_q.blocks["longitudinal_ts"],
            )
            sc_ts = np.maximum(score_fn(Xts_tr), h_score(Xts_tr))
            idx_ts = _select_top_k_cols(sc_ts, min(20, Xts_tr.shape[1]))
            if manual_protected is not None:
                views["struct_ts_screened"] = (
                    np.hstack([manual_protected[0], Xts_tr[:, idx_ts]]),
                    np.hstack([manual_protected[1], Xts_va[:, idx_ts]]),
                    np.hstack([manual_protected[2], Xts_q[:, idx_ts]]),
                    n_prot,
                )
            else:
                views["struct_ts_screened"] = (Xts_tr[:, idx_ts], Xts_va[:, idx_ts], Xts_q[:, idx_ts], 0)
            nl_views.append("struct_ts_screened")

        # Global screened across ALL history/text blocks (captures sharp lexical/temporal/Z x H signals)
        Xh_all_tr = _concat_blocks(b_tr, hist_blocks)
        Xh_all_va = _concat_blocks(b_va, hist_blocks)
        Xh_all_q = _concat_blocks(b_q, hist_blocks)
        if Xh_all_tr.shape[1] > 0:
            sc_h_all = np.maximum(score_fn(Xh_all_tr), h_score(Xh_all_tr))
            k_h = min(20 if manual_protected is not None else max_screen_k, Xh_all_tr.shape[1])
            idx_h = _select_top_k_cols(sc_h_all, k_h)
            if manual_protected is not None:
                views["mm_top_screened"] = (
                    np.hstack([manual_protected[0], Xh_all_tr[:, idx_h]]),
                    np.hstack([manual_protected[1], Xh_all_va[:, idx_h]]),
                    np.hstack([manual_protected[2], Xh_all_q[:, idx_h]]),
                    n_prot,
                )
                nl_views.append("mm_top_screened")
            else:
                views["hist_screened"] = (Xh_all_tr[:, idx_h], Xh_all_va[:, idx_h], Xh_all_q[:, idx_h], 0)
                nl_views.append("hist_screened")

        # Also allow text_svd in nl_views when longitudinal_text_only lacks longitudinal_ts
        if "blk_text_svd" in views and len(nl_views) < 2:
            nl_views.append("blk_text_svd")

    if not views:
        Xall_tr = _concat_blocks(b_tr, b_tr.block_order)
        Xall_va = _concat_blocks(b_va, b_va.block_order)
        Xall_q = _concat_blocks(b_q, b_q.block_order)
        views["all"] = (Xall_tr, Xall_va, Xall_q, 0)
        nl_views.append("all")

    seen: set[str] = set()
    uniq_nl: list[str] = []
    for vn in nl_views:
        if vn in views and vn not in seen:
            seen.add(vn)
            uniq_nl.append(vn)
    return views, uniq_nl[:3]


# ---------------------------------------------------------------------------
# 3. Exact invariant base learners: Ridge, ElasticNet, Logistic, Kernels, LGB
# ---------------------------------------------------------------------------


def _fit_ridge_loocv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    lam_grid: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    """Exact permutation-, flip-, and swap-invariant LOO-CV weighted Ridge."""
    n, p = X.shape
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
    )
    w_sum = float(np.sum(w))
    x_mean = (w @ X) / w_sum
    y_mean = float((w @ y) / w_sum)
    sw = np.sqrt(w)
    Xc = (X - x_mean[None, :]) * sw[:, None]
    yc = (y - y_mean) * sw

    if p == 0 or n <= 2:
        return y_mean, np.zeros(p, dtype=np.float64), float(np.sum(yc**2) / w_sum)

    if lam_grid is None:
        lam_grid = np.geomspace(1e-2, 1e5, 22) * max(w_sum / max(n, 1), 1e-6)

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
        coef = Xc.T @ (U @ (uty / (evals + best_lam)))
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


def _fit_elasticnet_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l1_ratio: float = 0.70,
) -> tuple[float, np.ndarray]:
    """Scale-, permutation-, flip-, and swap-equivariant sparse ElasticNet via CV."""
    n, p = X.shape
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
    )
    w_norm = w / float(np.mean(w))
    y_mean = float(np.average(y, weights=w_norm))
    if p == 0 or n < 12 or float(np.std(y)) < 1e-12:
        return y_mean, np.zeros(p, dtype=np.float64)

    x_mean = (w_norm @ X) / float(np.sum(w_norm))
    Xc = X - x_mean[None, :]
    yc = y - y_mean
    g_max = float(np.max(np.abs(Xc.T @ (w_norm * yc)))) / (float(np.sum(w_norm)) * max(l1_ratio, 1e-3))
    if g_max < 1e-10:
        return y_mean, np.zeros(p, dtype=np.float64)

    alphas = [g_max * r for r in (0.60, 0.30, 0.14, 0.06)]
    uniq = np.unique(folds)
    best_mse = float("inf")
    best_alpha = alphas[1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if len(uniq) >= 2:
            for alpha in alphas:
                oof = np.empty(n, dtype=np.float64)
                for k in uniq:
                    tr, va = folds != k, folds == k
                    en = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=600, tol=1e-4)
                    en.fit(X[tr], y[tr], sample_weight=w_norm[tr])
                    oof[va] = en.predict(X[va])
                mse = float(np.average((y - oof) ** 2, weights=w_norm))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha

        en_f = ElasticNet(alpha=best_alpha, l1_ratio=l1_ratio, max_iter=1000, tol=1e-5)
        en_f.fit(X, y, sample_weight=w_norm)
    return float(en_f.intercept_), np.asarray(en_f.coef_, dtype=np.float64)


def _fit_l1_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    c_grid: tuple[float, ...] = (0.05, 0.22, 1.00),
) -> tuple[float, np.ndarray]:
    """Deterministic sparse L1-logistic via liblinear (perm-, flip-, swap-invariant)."""
    n, p = X.shape
    y_int = np.asarray(y, dtype=np.int64)
    p_bar = float(np.clip(np.mean(y_int), 1e-4, 1.0 - 1e-4))
    b0_const = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or n < 15 or np.unique(y_int).size < 2:
        return b0_const, np.zeros(p, dtype=np.float64)

    uniq = np.unique(folds)
    best_ll = float("inf")
    best_c = c_grid[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if len(uniq) >= 2:
            for c_val in c_grid:
                oof = np.empty(n, dtype=np.float64)
                ok = True
                for k in uniq:
                    tr, va = folds != k, folds == k
                    if np.unique(y_int[tr]).size < 2:
                        ok = False
                        break
                    clf = LogisticRegression(
                        penalty="l1", C=c_val, solver="liblinear", tol=1e-5, max_iter=250, random_state=0
                    )
                    clf.fit(X[tr], y_int[tr])
                    oof[va] = clf.predict_proba(X[va])[:, 1]
                if not ok:
                    continue
                oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
                ll = float(np.mean(-(y_int * np.log(oof_c) + (1.0 - y_int) * np.log1p(-oof_c))))
                if ll < best_ll:
                    best_ll = ll
                    best_c = c_val

        clf_f = LogisticRegression(
            penalty="l1", C=best_c, solver="liblinear", tol=1e-6, max_iter=350, random_state=0
        )
        clf_f.fit(X, y_int)
    return float(clf_f.intercept_[0]), np.asarray(clf_f.coef_[0], dtype=np.float64)


def _fit_block_ridge_loocv(
    X: np.ndarray,
    y: np.ndarray,
    n_prot: int,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Theorem 4.2 differential-shrinkage ridge protecting first n_prot manual cols."""
    n, p = X.shape
    if n_prot <= 0 or n_prot >= p:
        b0, w, _ = _fit_ridge_loocv(X, y, sample_weight=sample_weight)
        return b0, w
    # Exact 2-stage FWL differential shrinkage: fit protected Z first, then ridge on H_perp_Z
    Z = X[:, :n_prot]
    H = X[:, n_prot:]
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
    )
    b0_z, w_z, _ = _fit_ridge_loocv(Z, y, sample_weight=w)
    r_z = y - (b0_z + Z @ w_z)
    # Fit high-penalty ridge on H targeting Z-residualized r_z
    w_sum = float(np.sum(w))
    lam_h_grid = np.geomspace(1.0, 1e6, 16) * max(w_sum / max(n, 1), 1e-6)
    b0_h, w_h, _ = _fit_ridge_loocv(H, r_z, sample_weight=w, lam_grid=lam_h_grid)
    return float(b0_z + b0_h), np.concatenate([w_z, w_h])


def _fit_l2_logistic_newton(
    X: np.ndarray,
    y: np.ndarray,
    lam: float | np.ndarray,
    max_iter: int = 16,
    init_beta: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact permutation-, flip-, and swap-invariant L2-logistic via damped Newton."""
    n, p = X.shape
    y = np.asarray(y, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y)) < 1e-12:
        return b0, np.zeros(p, dtype=np.float64)

    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    if init_beta is not None and init_beta.shape == (p + 1,):
        beta = init_beta.copy()
    else:
        beta = np.zeros(p + 1, dtype=np.float64)
        beta[0] = b0
    if np.ndim(lam) == 0:
        pen = np.full(p + 1, float(lam), dtype=np.float64)
    else:
        pen = np.concatenate([[1e-8], np.asarray(lam, dtype=np.float64)])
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
    lam_grid: tuple[float, ...] = (200.0, 25.0, 3.0, 0.5),
) -> tuple[float, np.ndarray, float]:
    """Internal fold-CV L2-logistic (Newton for p <= 110, L-BFGS for wider p)."""
    n, p = X.shape
    uniq = np.unique(folds)
    best_ll = float("inf")
    best_lam = lam_grid[len(lam_grid) // 2]

    if p > 110:
        y_int = np.asarray(y, dtype=np.int64)
        p_bar = float(np.clip(np.mean(y_int), 1e-4, 1.0 - 1e-4))
        b0_const = float(np.log(p_bar / (1.0 - p_bar)))
        if np.unique(y_int).size < 2:
            return b0_const, np.zeros(p, dtype=np.float64), best_lam
        wide_lams = (150.0, 20.0, 2.5)
        best_lam = wide_lams[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if len(uniq) >= 2:
                for lam in wide_lams:
                    oof = np.empty(n, dtype=np.float64)
                    for k in uniq:
                        tr, va = folds != k, folds == k
                        if np.unique(y_int[tr]).size < 2:
                            oof[va] = p_bar
                            continue
                        clf = LogisticRegression(
                            penalty="l2", C=1.0 / max(lam, 1e-4), solver="lbfgs", max_iter=150, tol=1e-4
                        )
                        clf.fit(X[tr], y_int[tr])
                        oof[va] = clf.predict_proba(X[va])[:, 1]
                    oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
                    ll = float(np.mean(-(y_int * np.log(oof_c) + (1.0 - y_int) * np.log1p(-oof_c))))
                    if ll < best_ll:
                        best_ll = ll
                        best_lam = lam
            clf_f = LogisticRegression(
                penalty="l2", C=1.0 / max(best_lam, 1e-4), solver="lbfgs", max_iter=250, tol=1e-6
            )
            clf_f.fit(X, y_int)
        return float(clf_f.intercept_[0]), np.asarray(clf_f.coef_[0], dtype=np.float64), best_lam

    if len(uniq) >= 2 and float(np.std(y)) > 1e-12:
        warm: dict[int, np.ndarray | None] = {int(k): None for k in uniq}
        for lam in lam_grid:
            oof = np.empty(n, dtype=np.float64)
            for k in uniq:
                ki = int(k)
                tr, va = folds != k, folds == k
                b0, w = _fit_l2_logistic_newton(X[tr], y[tr], lam=lam, init_beta=warm[ki])
                warm[ki] = np.concatenate(([b0], w))
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_lam = lam
    b0, w = _fit_l2_logistic_newton(X, y, lam=best_lam)
    return b0, w, best_lam


class _NystromARDKernelMap:
    """Deterministic Nystrom RBF or Poly2 kernel basis with optional ARD weights."""

    def __init__(
        self,
        kind: str = "rbf",
        n_landmarks: int = 75,
        gamma_scale: float = 1.0,
    ) -> None:
        self.kind = kind
        self.n_landmarks = n_landmarks
        self.gamma_scale = gamma_scale
        self.sqrt_w: np.ndarray = np.empty(0, dtype=np.float64)
        self.L: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.gamma: float = 1.0
        self.proj: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def _kernel_matrix(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kind == "poly2":
            return (1.0 + A @ B.T) ** 2
        a2 = np.sum(A**2, axis=1, keepdims=True)
        b2 = np.sum(B**2, axis=1, keepdims=True).T
        d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self.gamma * d2)

    def fit_transform(
        self, X: np.ndarray, ard_weights: np.ndarray | None = None
    ) -> np.ndarray:
        n, p = X.shape
        if p == 0 or n < 4:
            self.proj = np.zeros((0, 0), dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        if ard_weights is None:
            w = np.full(p, 1.0 / p, dtype=np.float64)
        else:
            w = np.maximum(np.asarray(ard_weights, dtype=np.float64), 0.0)
            w_s = float(np.sum(w))
            w = w / w_s if w_s > 1e-12 else np.full(p, 1.0 / p, dtype=np.float64)
        self.sqrt_w = np.sqrt(w)
        Xw = X * self.sqrt_w[None, :]

        m = min(n, self.n_landmarks)
        idx = np.linspace(0, n - 1, m, dtype=np.int64)
        self.L = Xw[idx].copy()

        if self.kind == "rbf":
            a2 = np.sum(self.L**2, axis=1, keepdims=True)
            d2 = np.maximum(a2 + a2.T - 2.0 * (self.L @ self.L.T), 0.0)
            tri = d2[np.triu_indices(m, k=1)]
            pos = tri[tri > 1e-10]
            med = float(np.median(pos)) if len(pos) > 0 else 1.0
            self.gamma = float(self.gamma_scale) / max(med, 1e-4)

        K_ll = self._kernel_matrix(self.L, self.L)
        K_ll = 0.5 * (K_ll + K_ll.T)
        K_ll[np.diag_indices_from(K_ll)] += 1e-6
        evals, evecs = np.linalg.eigh(K_ll)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        keep = evals > max(1e-7 * float(evals[0]), 1e-10)
        evals, evecs = evals[keep], evecs[:, keep]
        for j in range(evecs.shape[1]):
            if evecs[int(np.argmax(np.abs(evecs[:, j]))), j] < 0:
                evecs[:, j] *= -1.0
        self.proj = evecs / np.sqrt(evals)[None, :]
        return self._kernel_matrix(Xw, self.L) @ self.proj

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.proj.shape[1] == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        Xw = X * self.sqrt_w[None, :]
        return self._kernel_matrix(Xw, self.L) @ self.proj


def _fit_lgb_regressor(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    max_depth: int = 3,
    num_leaves: int = 7,
    n_estimators: int = 55,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    reg_lambda: float = 5.0,
    reg_alpha: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-threaded LightGBM regressor (perm-, flip-, neg-equivariant)."""
    if X_tr.shape[1] == 0 or len(y_tr) < max(12, min_child_samples) or float(np.std(y_tr)) < 1e-12:
        val = float(np.average(y_tr, weights=sample_weight)) if sample_weight is not None else float(np.mean(y_tr))
        return np.full(X_va.shape[0], val), np.full(X_q.shape[0], val)
    model = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        min_child_samples=min(min_child_samples, max(5, len(y_tr) // 4)),
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        colsample_bytree=1.0,
        subsample=1.0,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
        random_state=seed,
    )
    model.fit(X_tr, y_tr, sample_weight=sample_weight)
    return (
        np.asarray(model.predict(X_va), dtype=np.float64),
        np.asarray(model.predict(X_q), dtype=np.float64),
    )


def _fit_lgb_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    *,
    max_depth: int = 3,
    num_leaves: int = 7,
    n_estimators: int = 55,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    reg_lambda: float = 5.0,
    reg_alpha: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-threaded LightGBM binary classifier (perm-, flip-, swap-equivariant)."""
    y_int = np.asarray(y_tr, dtype=np.int64)
    if X_tr.shape[1] == 0 or len(y_int) < 12 or np.unique(y_int).size < 2:
        p0 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
        return np.full(X_va.shape[0], p0), np.full(X_q.shape[0], p0)
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        min_child_samples=min(min_child_samples, max(5, len(y_int) // 4)),
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        colsample_bytree=1.0,
        subsample=1.0,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
        random_state=seed,
    )
    model.fit(X_tr, y_int)
    p_va = np.clip(np.asarray(model.predict_proba(X_va)[:, 1], dtype=np.float64), _EPS, 1.0 - _EPS)
    p_q = np.clip(np.asarray(model.predict_proba(X_q)[:, 1], dtype=np.float64), _EPS, 1.0 - _EPS)
    return p_va, p_q


# ---------------------------------------------------------------------------
# 4. Convex simplex stacking & Top-K pre-calibrated LOFO CATE stacking
# ---------------------------------------------------------------------------


def _stack_simplex_logloss(P_oof: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4) -> np.ndarray:
    m = P_oof.shape[1]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    P = np.clip(P_oof, _EPS, 1.0 - _EPS)
    y = np.asarray(y, dtype=np.float64)
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(P @ w, _EPS, 1.0 - _EPS)
        loss = float(np.mean(-(y * np.log(p) + (1.0 - y) * np.log1p(-p))))
        loss += 0.5 * l2_reg * float(np.sum((w - 1.0 / m) ** 2))
        dloss_dp = -(y / p - (1.0 - y) / (1.0 - p)) / len(y)
        grad = P.T @ dloss_dp + l2_reg * (w - 1.0 / m)
        return loss, grad

    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m)},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success else w0
    s = float(np.sum(w))
    return w / s if s > 1e-12 else w0


def _stack_simplex_mse(
    P_oof: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, l2_reg: float = 1e-4
) -> np.ndarray:
    m = P_oof.shape[1]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    n = len(y)
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / max(float(np.sum(sw)), 1e-12)
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        diff = P_oof @ w - y
        loss = float(np.sum(sw * (diff**2))) + 0.5 * l2_reg * float(np.sum((w - 1.0 / m) ** 2))
        grad = 2.0 * (P_oof.T @ (sw * diff)) + l2_reg * (w - 1.0 / m)
        return loss, grad

    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m)},
        options={"ftol": 1e-11, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success else w0
    s = float(np.sum(w))
    return w / s if s > 1e-12 else w0


def _fit_block_l2_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    n_prot: int,
) -> tuple[float, np.ndarray]:
    """Theorem 4.2 differential-shrinkage L2-logistic protecting first n_prot manual cols."""
    n, p = X.shape
    if n_prot <= 0 or n_prot >= p:
        b0, w, _ = _fit_l2_logistic_cv(X, y, folds)
        return b0, w

    # Scale history block by sqrt(lam_z / lam_h) so uniform L2 solver applies exact differential penalties!
    uniq = np.unique(folds)
    y_int = np.asarray(y, dtype=np.int64)
    p_bar = float(np.clip(np.mean(y_int), 1e-4, 1.0 - 1e-4))
    b0_const = float(np.log(p_bar / (1.0 - p_bar)))
    if np.unique(y_int).size < 2:
        return b0_const, np.zeros(p, dtype=np.float64)

    # First tune lam_z on protected manual cols alone
    _, _, lam_z = _fit_l2_logistic_cv(X[:, :n_prot], y, folds, lam_grid=(20.0, 3.0, 0.6))
    ratio_grid = (0.05, 0.20, 0.80)  # scale factor on H -> effective lam_h = lam_z / ratio^2
    best_ll = float("inf")
    best_r = 0.20

    def _fit_scaled(X_in: np.ndarray, y_in: np.ndarray, r: float, *, final: bool = False) -> tuple[float, np.ndarray]:
        Xs = X_in.copy()
        Xs[:, n_prot:] *= r
        if p <= 110:
            b0_s, w_s = _fit_l2_logistic_newton(Xs, y_in, lam=lam_z)
        else:
            yi = np.asarray(y_in, dtype=np.int64)
            if np.unique(yi).size < 2:
                return b0_const, np.zeros(p, dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(
                    penalty="l2",
                    C=1.0 / max(lam_z, 1e-4),
                    solver="lbfgs",
                    max_iter=250 if final else 140,
                    tol=1e-6 if final else 1e-4,
                )
                clf.fit(Xs, yi)
            b0_s, w_s = float(clf.intercept_[0]), np.asarray(clf.coef_[0], dtype=np.float64)
        w_s[n_prot:] *= r
        return b0_s, w_s

    if len(uniq) >= 2:
        for r in ratio_grid:
            oof = np.empty(n, dtype=np.float64)
            for k in uniq:
                tr, va = folds != k, folds == k
                b0_k, w_k = _fit_scaled(X[tr], y[tr], r, final=False)
                oof[va] = expit(np.clip(b0_k + X[va] @ w_k, -30.0, 30.0))
            oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_r = r

    return _fit_scaled(X, y, best_r, final=True)


def _stack_cate_rloss_bounded(
    D_tr: np.ndarray,
    W_tr: np.ndarray,
    r_tr: np.ndarray,
    *,
    max_sum_w: float = 2.5,
    rel_l2_reg: float = 0.04,
) -> np.ndarray:
    """Diagonal-scaled non-negative R-loss stacker on raw OOF experts with null anchor.

    Uses own-variance diagonal regularization ``Q_raw + rel_l2_reg * diag(diag(Q_raw))``
    so conservative forest/tree/DINA experts receive the exact same relative shrinkage
    as larger-variance experts without scale distortion.
    """
    n, m = D_tr.shape
    w_out = np.zeros(m, dtype=np.float64)
    if m == 0 or n < 10:
        return w_out

    U = D_tr * W_tr[:, None]
    b_all = (U.T @ r_tr) / float(n)
    pos_idx = np.where(b_all > 1e-12)[0]
    if len(pos_idx) == 0:
        return w_out

    U_p = U[:, pos_idx]
    b_p = b_all[pos_idx]
    Q_raw = (U_p.T @ U_p) / float(n)
    k_act = len(pos_idx)
    d_vec = np.maximum(np.diag(Q_raw), 1e-12)
    diag_scale = max(float(np.mean(d_vec)), 1e-12)
    Q = (Q_raw + rel_l2_reg * np.diag(d_vec)) / diag_scale + 1e-5 * np.eye(k_act)
    b = b_p / diag_scale

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * (w @ Q @ w) - b @ w), Q @ w - b

    w0 = np.zeros(k_act, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, max_sum_w)] * k_act,
        constraints={
            "type": "ineq",
            "fun": lambda w: float(max_sum_w - np.sum(w)),
            "jac": lambda w: -np.ones(k_act),
        },
        options={"ftol": 1e-11, "maxiter": 250},
    )
    if not res.success:
        return w_out
    w_sol = np.clip(res.x, 0.0, max_sum_w)
    s_w = float(np.sum(w_sol))
    if s_w > max_sum_w:
        w_sol = w_sol * (max_sum_w / s_w)
    w_out[pos_idx] = w_sol
    return w_out


# ---------------------------------------------------------------------------
# 5. Exact TMLE ATE & Counterfactual-Shift-Aware Calibrated Arm Reconstruction
# ---------------------------------------------------------------------------


def _tmle_binary_arm(
    y: np.ndarray, a_mask: np.ndarray, mu_init: np.ndarray, e_arm: np.ndarray
) -> tuple[np.ndarray, float]:
    """Weighted-intercept logistic TMLE for one binary arm."""
    mu_c = np.clip(mu_init, 1e-5, 1.0 - 1e-5)
    eta0 = logit(mu_c)
    idx = np.where(a_mask)[0]
    if len(idx) == 0:
        return mu_c, float(np.mean(mu_c))
    y_a = y[idx]
    eta_a = eta0[idx]
    w_a = 1.0 / np.clip(e_arm[idx], 1e-4, 1.0)
    w_a = w_a / float(np.mean(w_a))

    def score(eps: float) -> float:
        return float(np.mean(w_a * (y_a - expit(np.clip(eta_a + eps, -30.0, 30.0)))))

    lo, hi = -10.0, 10.0
    if score(lo) <= 0.0:
        eps_star = lo
    elif score(hi) >= 0.0:
        eps_star = hi
    else:
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if score(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        eps_star = 0.5 * (lo + hi)

    mu_star = np.clip(expit(np.clip(eta0 + eps_star, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
    return mu_star, float(np.mean(mu_star))


def _compute_tmle_ate(
    A: np.ndarray,
    Y_s: np.ndarray,
    e_oof: np.ndarray,
    mu0_oof: np.ndarray,
    mu1_oof: np.ndarray,
    *,
    is_binary: bool,
) -> dict[str, Any]:
    """Cross-fitted symmetric TMLE for (psi0, psi1, ate, ate_se)."""
    n = len(Y_s)
    m1 = A == 1.0
    m0 = ~m1
    if is_binary:
        mu1_tmle, psi1 = _tmle_binary_arm(Y_s, m1, mu1_oof, e_oof)
        mu0_tmle, psi0 = _tmle_binary_arm(Y_s, m0, mu0_oof, 1.0 - e_oof)
    else:
        w1 = 1.0 / np.clip(e_oof[m1], 1e-4, 1.0)
        w0 = 1.0 / np.clip(1.0 - e_oof[m0], 1e-4, 1.0)
        eps1 = float(np.sum(w1 * (Y_s[m1] - mu1_oof[m1])) / max(float(np.sum(w1)), 1e-12)) if np.any(m1) else 0.0
        eps0 = float(np.sum(w0 * (Y_s[m0] - mu0_oof[m0])) / max(float(np.sum(w0)), 1e-12)) if np.any(m0) else 0.0
        mu1_tmle = mu1_oof + eps1
        mu0_tmle = mu0_oof + eps0
        psi1 = float(np.mean(mu1_tmle))
        psi0 = float(np.mean(mu0_tmle))

    ate_s = psi1 - psi0
    phi_i = (
        (mu1_tmle - mu0_tmle - ate_s)
        + (A / e_oof) * (Y_s - mu1_tmle)
        - ((1.0 - A) / (1.0 - e_oof)) * (Y_s - mu0_tmle)
    )
    ate_se_s = float(np.sqrt(max(float(np.var(phi_i, ddof=1)) / max(n, 1), 1e-12)))
    return {
        "psi0": psi0,
        "psi1": psi1,
        "ate_s": ate_s,
        "ate_se_s": ate_se_s,
        "mu0_tmle": mu0_tmle,
        "mu1_tmle": mu1_tmle,
        "phi_i": phi_i,
    }


def _reconstruct_binary_calibrated_arms(
    b_ctx: np.ndarray,
    tau_ctx: np.ndarray,
    A_ctx: np.ndarray,
    Y_ctx: np.ndarray,
    e_ctx: np.ndarray,
    target_mid_mean: float,
    b_q: np.ndarray,
    tau_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counterfactual-shift-aware 1D logit-slope + coupled box-TMLE binary calibration."""
    target_mid = float(np.clip(target_mid_mean, 1e-4, 1.0 - 1e-4))
    max_half_abs = min(target_mid, 1.0 - target_mid) - 1e-4
    ate_ctx = float(np.mean(tau_ctx))
    tau_ctx_eff = np.clip(tau_ctx, -0.98, 0.98)
    tau_q_eff = np.clip(tau_q, -0.98, 0.98)

    if max_half_abs > 0.0 and 0.5 * float(np.mean(np.abs(tau_ctx_eff))) > max_half_abs:
        lo_g, hi_g = 0.0, 1.0
        for _ in range(32):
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
    z_ctx = logit(np.clip(b_ctx, 1e-5, 1.0 - 1e-5))
    z_q = logit(np.clip(b_q, 1e-5, 1.0 - 1e-5))

    def solve_c0(slope: float) -> tuple[float, np.ndarray]:
        sz = slope * z_ctx
        lo_c, hi_c = -12.0, 12.0
        for _ in range(44):
            mid_c = 0.5 * (lo_c + hi_c)
            b_try = np.clip(expit(np.clip(mid_c + sz, -30.0, 30.0)), lo_box_ctx, hi_box_ctx)
            if float(np.mean(b_try)) < target_mid:
                lo_c = mid_c
            else:
                hi_c = mid_c
        c_star = 0.5 * (lo_c + hi_c)
        b_adj = np.clip(expit(np.clip(c_star + sz, -30.0, 30.0)), lo_box_ctx, hi_box_ctx)
        return c_star, b_adj

    e_stab = np.clip(e_ctx, 0.05, 0.95)
    w_cf = np.where(A_ctx == 1.0, 1.0 / e_stab, 1.0 / (1.0 - e_stab))
    w_cf = w_cf / float(np.mean(w_cf))
    var_y = max(float(np.var(Y_ctx)), 0.03)
    slope_prior = 0.004 * var_y

    if float(np.std(z_ctx)) > 1e-5:
        def cf_nll(slope: float) -> float:
            _, b_adj = solve_c0(slope)
            mu0_c = np.clip(b_adj - 0.5 * tau_ctx_eff, 1e-5, 1.0 - 1e-5)
            mu1_c = np.clip(b_adj + 0.5 * tau_ctx_eff, 1e-5, 1.0 - 1e-5)
            p_obs = np.where(A_ctx == 1.0, mu1_c, mu0_c)
            nll = float(np.mean(w_cf * (-(Y_ctx * np.log(p_obs) + (1.0 - Y_ctx) * np.log1p(-p_obs)))))
            return nll + slope_prior * ((slope - 1.0) ** 2)

        opt = minimize_scalar(cf_nll, bounds=(0.55, 2.10), method="bounded", options={"xatol": 1e-3})
        slope_star = float(opt.x) if opt.success and np.isfinite(opt.x) else 1.0
    else:
        slope_star = 1.0

    c0_star, _ = solve_c0(slope_star)
    lo_box_q = 0.5 * np.abs(tau_q_eff) + 1e-4
    hi_box_q = 1.0 - lo_box_q
    b_q_adj = np.clip(expit(np.clip(c0_star + slope_star * z_q, -30.0, 30.0)), lo_box_q, hi_box_q)
    mu0_q = np.clip(b_q_adj - 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    mu1_q = np.clip(b_q_adj + 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    return mu0_q, mu1_q, mu1_q - mu0_q


# ---------------------------------------------------------------------------
# 6. Main NonlinearAdaptiveCausalPipeline(CausalEstimator)
# ---------------------------------------------------------------------------


class NonlinearAdaptiveCausalPipeline:
    """Adaptive Nonlinear / Tree-Kernel / Reparameterized-Contrast Causal Estimator."""

    name: str = "nonlinear_adaptive_causal"

    def __init__(
        self,
        *,
        n_folds: int = 5,
        n_landmarks: int = 60,
        cf_trees: int = 64,
        null_shrink_c: float = 0.6,
        use_dina: bool = True,
        use_x_learner: bool = True,
        use_causal_forest: bool = True,
        use_kernels: bool = True,
        use_lgb_cate: bool = True,
        use_interactions: bool = True,
    ) -> None:
        self.n_folds = n_folds
        self.n_landmarks = n_landmarks
        self.cf_trees = cf_trees
        self.null_shrink_c = null_shrink_c
        self.use_dina = use_dina
        self.use_x_learner = use_x_learner
        self.use_causal_forest = use_causal_forest
        self.use_kernels = use_kernels
        self.use_lgb_cate = use_lgb_cate
        self.use_interactions = use_interactions

    # ---- Stage A: Cross-fitted modality-gated nonlinear nuisances ----

    def _fit_nuisances(
        self,
        study: FactualStudy,
        A: np.ndarray,
        Y_s: np.ndarray,
        folds: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        *,
        is_binary: bool,
        seed: int,
    ) -> dict[str, Any]:
        n = study.n_ctx
        n_q = study.n_q

        e_cands_oof: dict[str, np.ndarray] = {}
        e_cands_q: dict[str, np.ndarray] = {}
        m0_cands_oof: dict[str, np.ndarray] = {}
        m1_cands_oof: dict[str, np.ndarray] = {}
        m0_cands_q: dict[str, np.ndarray] = {}
        m1_cands_q: dict[str, np.ndarray] = {}

        def _reg_e(cname: str, va_idx: np.ndarray, p_va: np.ndarray, p_q: np.ndarray) -> None:
            if cname not in e_cands_oof:
                e_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                e_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            e_cands_oof[cname][va_idx] = np.clip(p_va, _EPS, 1.0 - _EPS)
            e_cands_q[cname] += np.clip(p_q, _EPS, 1.0 - _EPS) / self.n_folds

        def _reg_arm(
            cname: str,
            va_idx: np.ndarray,
            p0_va: np.ndarray,
            p1_va: np.ndarray,
            p0_q: np.ndarray,
            p1_q: np.ndarray,
        ) -> None:
            if cname not in m0_cands_oof:
                m0_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                m1_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                m0_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
                m1_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            if is_binary:
                p0_va = np.clip(p0_va, _EPS, 1.0 - _EPS)
                p1_va = np.clip(p1_va, _EPS, 1.0 - _EPS)
                p0_q = np.clip(p0_q, _EPS, 1.0 - _EPS)
                p1_q = np.clip(p1_q, _EPS, 1.0 - _EPS)
            m0_cands_oof[cname][va_idx] = p0_va
            m1_cands_oof[cname][va_idx] = p1_va
            m0_cands_q[cname] += p0_q / self.n_folds
            m1_cands_q[cname] += p1_q / self.n_folds

        for k, (tr_idx, va_idx, b_tr, b_va, b_q) in enumerate(fold_blocks):
            A_tr = A[tr_idx]
            Y_tr = Y_s[tr_idx]
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 101 + k)
            n_tr = len(tr_idx)

            e_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            y_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in b_tr.blocks and len(b_tr.block_order) > 1:
                Zm = b_tr.blocks["manual"]
                b0_em, w_em, _ = _fit_ridge_loocv(Zm, A_tr)
                a_perp = A_tr - (b0_em + Zm @ w_em)
                e_orth_fn = lambda X, _r=a_perp: _marginal_relevance_scores(X, _r)

                b0_ym, w_ym, _ = _fit_ridge_loocv(Zm, Y_tr)
                y_perp = Y_tr - (b0_ym + Zm @ w_ym)
                y_orth_fn = lambda X, _r=y_perp: _marginal_relevance_scores(X, _r)

            # 1. Propensity views & candidates
            e_views, e_nl = _build_nested_views(
                b_tr,
                b_va,
                b_q,
                lambda X: _marginal_relevance_scores(X, A_tr),
                orth_score_fn=e_orth_fn,
            )
            e_nl_set = set(e_nl)
            for vname, (X_tr, X_va, X_q, n_prot) in e_views.items():
                p_v = X_tr.shape[1]
                b0, w = _fit_block_l2_logistic_cv(X_tr, A_tr, inner_folds, n_prot)
                _reg_e(
                    f"e_lin_{vname}",
                    va_idx,
                    expit(np.clip(b0 + X_va @ w, -30.0, 30.0)),
                    expit(np.clip(b0 + X_q @ w, -30.0, 30.0)),
                )
                run_l1 = (16 <= p_v <= 240) and (
                    vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60)
                )
                if run_l1:
                    b0_1, w_1 = _fit_l1_logistic_cv(X_tr, A_tr, inner_folds)
                    _reg_e(
                        f"e_l1_{vname}",
                        va_idx,
                        expit(np.clip(b0_1 + X_va @ w_1, -30.0, 30.0)),
                        expit(np.clip(b0_1 + X_q @ w_1, -30.0, 30.0)),
                    )

                if vname in e_nl_set and p_v > 0:
                    if self.use_kernels:
                        ard = _ard_weights_from_scores(_marginal_relevance_scores(X_tr, A_tr))
                        for ktype, w_use in (("rbf", ard), ("poly2", None)):
                            kmap = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                            K_tr = kmap.fit_transform(X_tr, w_use)
                            kb0, kw, _ = _fit_l2_logistic_cv(K_tr, A_tr, inner_folds, lam_grid=(60.0, 10.0, 1.5))
                            _reg_e(
                                f"e_k{ktype}_{vname}",
                                va_idx,
                                expit(np.clip(kb0 + kmap.transform(X_va) @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + kmap.transform(X_q) @ kw, -30.0, 30.0)),
                            )
                    p_va_lgb, p_q_lgb = _fit_lgb_classifier(
                        X_tr,
                        A_tr,
                        X_va,
                        X_q,
                        max_depth=3,
                        num_leaves=7,
                        n_estimators=55,
                        learning_rate=0.05,
                        min_child_samples=max(20, n_tr // 25),
                        reg_lambda=5.0,
                        reg_alpha=0.3 if p_v > 25 else 0.0,
                        seed=seed + 200 + k,
                    )
                    _reg_e(f"e_lgb_{vname}", va_idx, p_va_lgb, p_q_lgb)

            # 2. Outcome views & arm candidates
            m0_mask = A_tr == 0.0
            m1_mask = ~m0_mask

            def _sym_outcome_score(X: np.ndarray) -> np.ndarray:
                s_all = _marginal_relevance_scores(X, Y_tr)
                s0 = _marginal_relevance_scores(X[m0_mask], Y_tr[m0_mask]) if np.sum(m0_mask) >= 10 else s_all
                s1 = _marginal_relevance_scores(X[m1_mask], Y_tr[m1_mask]) if np.sum(m1_mask) >= 10 else s_all
                return np.maximum(s_all, 0.5 * (s0 + s1))

            y_views, y_nl = _build_nested_views(
                b_tr, b_va, b_q, _sym_outcome_score, orth_score_fn=y_orth_fn
            )
            y_nl_set = set(y_nl)

            for vname, (X_tr, X_va, X_q, n_prot) in y_views.items():
                p_v = X_tr.shape[1]
                is_nl = vname in y_nl_set

                arm_preds: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
                    "lin": [],
                    "sparse": [],
                    "pair": [],
                    "krbf": [],
                    "kpoly": [],
                    "lgb3": [],
                    "lgb5": [],
                }
                for arm_val in (0.0, 1.0):
                    am = A_tr == arm_val
                    Xa, Ya = X_tr[am], Y_tr[am]
                    n_a = len(Ya)
                    if n_a < 8 or float(np.std(Ya)) < 1e-12:
                        fb = float(np.mean(Ya)) if n_a > 0 else float(np.mean(Y_tr))
                        z_va = np.full(X_va.shape[0], fb, dtype=np.float64)
                        z_q = np.full(X_q.shape[0], fb, dtype=np.float64)
                        for key in arm_preds:
                            arm_preds[key].append((z_va, z_q))
                        continue

                    loc_folds = np.arange(n_a) % 3
                    run_sp = (16 <= p_v <= 240) and (
                        vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60)
                    )
                    if is_binary:
                        b0, w = _fit_block_l2_logistic_cv(Xa, Ya, loc_folds, n_prot)
                        arm_preds["lin"].append(
                            (
                                expit(np.clip(b0 + X_va @ w, -30.0, 30.0)),
                                expit(np.clip(b0 + X_q @ w, -30.0, 30.0)),
                            )
                        )
                        if run_sp:
                            b0_1, w_1 = _fit_l1_logistic_cv(Xa, Ya, loc_folds)
                            arm_preds["sparse"].append(
                                (
                                    expit(np.clip(b0_1 + X_va @ w_1, -30.0, 30.0)),
                                    expit(np.clip(b0_1 + X_q @ w_1, -30.0, 30.0)),
                                )
                            )
                    else:
                        b0, w = _fit_block_ridge_loocv(Xa, Ya, n_prot)
                        arm_preds["lin"].append((b0 + X_va @ w, b0 + X_q @ w))
                        if run_sp:
                            b0_e, w_e = _fit_elasticnet_cv(Xa, Ya, loc_folds)
                            arm_preds["sparse"].append((b0_e + X_va @ w_e, b0_e + X_q @ w_e))

                    if is_nl and p_v > 0:
                        if self.use_interactions and 2 <= p_v <= 48:
                            Xp_a, Xp_va, Xp_q = _build_screened_interaction_features(
                                Xa, X_va, X_q, lambda Z, _y=Ya: _marginal_relevance_scores(Z, _y)
                            )
                            if is_binary:
                                bp0, wp, _ = _fit_l2_logistic_cv(Xp_a, Ya, loc_folds)
                                arm_preds["pair"].append(
                                    (
                                        expit(np.clip(bp0 + Xp_va @ wp, -30.0, 30.0)),
                                        expit(np.clip(bp0 + Xp_q @ wp, -30.0, 30.0)),
                                    )
                                )
                            else:
                                bp0, wp, _ = _fit_ridge_loocv(Xp_a, Ya)
                                arm_preds["pair"].append((bp0 + Xp_va @ wp, bp0 + Xp_q @ wp))

                        if self.use_kernels:
                            ard_a = _ard_weights_from_scores(_marginal_relevance_scores(Xa, Ya))
                            for ktype, kkey, w_use in (("rbf", "krbf", ard_a), ("poly2", "kpoly", None)):
                                km = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                                Ka = km.fit_transform(Xa, w_use)
                                Kva, Kq = km.transform(X_va), km.transform(X_q)
                                if is_binary:
                                    kb0, kw, _ = _fit_l2_logistic_cv(Ka, Ya, loc_folds, lam_grid=(50.0, 8.0, 1.2))
                                    arm_preds[kkey].append(
                                        (
                                            expit(np.clip(kb0 + Kva @ kw, -30.0, 30.0)),
                                            expit(np.clip(kb0 + Kq @ kw, -30.0, 30.0)),
                                        )
                                    )
                                else:
                                    kb0, kw, _ = _fit_ridge_loocv(Ka, Ya)
                                    arm_preds[kkey].append((kb0 + Kva @ kw, kb0 + Kq @ kw))

                        lgb_fn = _fit_lgb_classifier if is_binary else _fit_lgb_regressor
                        arm_preds["lgb3"].append(
                            lgb_fn(
                                Xa, Ya, X_va, X_q,
                                max_depth=3, num_leaves=7, n_estimators=55, learning_rate=0.05,
                                min_child_samples=max(15, n_a // 25), reg_lambda=5.0,
                                reg_alpha=0.3 if p_v > 25 else 0.0, seed=seed + 300 + k,
                            )
                        )
                        if n_a >= 250 and len(y_nl_set) == 1:
                            arm_preds["lgb5"].append(
                                lgb_fn(
                                    Xa, Ya, X_va, X_q,
                                    max_depth=5, num_leaves=15, n_estimators=80, learning_rate=0.05,
                                    min_child_samples=max(12, n_a // 35), reg_lambda=2.5,
                                    seed=seed + 400 + k,
                                )
                            )

                for key, pair in arm_preds.items():
                    if len(pair) == 2:
                        _reg_arm(f"arm_{key}_{vname}", va_idx, pair[0][0], pair[1][0], pair[0][1], pair[1][1])

                # Coupled symmetric pooled S-models on compact nonlinear views
                if is_nl and p_v > 0:
                    S_tr = (A_tr - 0.5)[:, None]
                    S_va0 = np.full((X_va.shape[0], 1), -0.5, dtype=np.float64)
                    S_va1 = np.full((X_va.shape[0], 1), 0.5, dtype=np.float64)
                    S_q0 = np.full((X_q.shape[0], 1), -0.5, dtype=np.float64)
                    S_q1 = np.full((X_q.shape[0], 1), 0.5, dtype=np.float64)

                    XS_tr = np.hstack([X_tr, S_tr])
                    XS_va0, XS_va1 = np.hstack([X_va, S_va0]), np.hstack([X_va, S_va1])
                    XS_q0, XS_q1 = np.hstack([X_q, S_q0]), np.hstack([X_q, S_q1])

                    lgb_fn = _fit_lgb_classifier if is_binary else _fit_lgb_regressor
                    va_both, q_both = lgb_fn(
                        XS_tr, Y_tr, np.vstack([XS_va0, XS_va1]), np.vstack([XS_q0, XS_q1]),
                        max_depth=4, num_leaves=12, n_estimators=75, learning_rate=0.05,
                        min_child_samples=max(15, n_tr // 30), reg_lambda=3.5, seed=seed + 500 + k,
                    )
                    n_va = X_va.shape[0]
                    _reg_arm(
                        f"pool_lgb_{vname}", va_idx,
                        va_both[:n_va], va_both[n_va:], q_both[:n_q], q_both[n_q:],
                    )

                    if self.use_kernels:
                        ard_x = _ard_weights_from_scores(_sym_outcome_score(X_tr), sparse=True)
                        ard_xs = np.concatenate([0.82 * ard_x, [0.18]])
                        km_s = _NystromARDKernelMap("rbf", n_landmarks=self.n_landmarks)
                        Ks_tr = km_s.fit_transform(XS_tr, ard_xs)
                        Ks_va0, Ks_va1 = km_s.transform(XS_va0), km_s.transform(XS_va1)
                        Ks_q0, Ks_q1 = km_s.transform(XS_q0), km_s.transform(XS_q1)
                        if is_binary:
                            kb0, kw, _ = _fit_l2_logistic_cv(Ks_tr, Y_tr, inner_folds, lam_grid=(50.0, 8.0, 1.2))
                            _reg_arm(
                                f"pool_krbf_{vname}", va_idx,
                                expit(np.clip(kb0 + Ks_va0 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_va1 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_q0 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_q1 @ kw, -30.0, 30.0)),
                            )
                        else:
                            kb0, kw, _ = _fit_ridge_loocv(Ks_tr, Y_tr)
                            _reg_arm(
                                f"pool_krbf_{vname}", va_idx,
                                kb0 + Ks_va0 @ kw, kb0 + Ks_va1 @ kw, kb0 + Ks_q0 @ kw, kb0 + Ks_q1 @ kw,
                            )

        # ---- Stack propensity OOF + cross-fitted symmetric Platt calibration ----
        e_names = [
            nm for nm in sorted(e_cands_oof.keys())
            if np.all(np.isfinite(e_cands_oof[nm])) and np.all(np.isfinite(e_cands_q[nm]))
        ]
        E_oof_mat = np.column_stack([e_cands_oof[nm] for nm in e_names])
        E_q_mat = np.column_stack([e_cands_q[nm] for nm in e_names])
        w_e = _stack_simplex_logloss(E_oof_mat, A)
        e_oof_raw = np.clip(E_oof_mat @ w_e, _EPS, 1.0 - _EPS)
        e_q_raw = np.clip(E_q_mat @ w_e, _EPS, 1.0 - _EPS)

        e_oof_cal = np.empty(n, dtype=np.float64)
        for k in range(self.n_folds):
            tr, va = folds != k, folds == k
            cal = PlattRecalibration.fit(e_oof_raw[tr], A[tr], min_rows=30)
            e_oof_cal[va] = cal.transform(e_oof_raw[va])
        cal_full_e = PlattRecalibration.fit(e_oof_raw, A, min_rows=30)
        e_q_cal = cal_full_e.transform(e_q_raw)

        prop_clip = float(np.clip(0.8 / np.sqrt(max(n, 100)), 0.02, 0.05))
        e_oof = np.clip(e_oof_cal, prop_clip, 1.0 - prop_clip)
        e_q = np.clip(e_q_cal, prop_clip, 1.0 - prop_clip)

        # ---- Stack arm outcomes symmetrically ----
        m_names = [
            nm for nm in sorted(m0_cands_oof.keys())
            if np.all(np.isfinite(m0_cands_oof[nm]))
            and np.all(np.isfinite(m1_cands_oof[nm]))
            and np.all(np.isfinite(m0_cands_q[nm]))
            and np.all(np.isfinite(m1_cands_q[nm]))
        ]
        M0_oof_mat = np.column_stack([m0_cands_oof[nm] for nm in m_names])
        M1_oof_mat = np.column_stack([m1_cands_oof[nm] for nm in m_names])
        M0_q_mat = np.column_stack([m0_cands_q[nm] for nm in m_names])
        M1_q_mat = np.column_stack([m1_cands_q[nm] for nm in m_names])
        M_obs_mat = np.where(A[:, None] == 1.0, M1_oof_mat, M0_oof_mat)
        w_m = _stack_simplex_logloss(M_obs_mat, Y_s) if is_binary else _stack_simplex_mse(M_obs_mat, Y_s)

        mu0_oof_raw = M0_oof_mat @ w_m
        mu1_oof_raw = M1_oof_mat @ w_m
        mu0_q_raw = M0_q_mat @ w_m
        mu1_q_raw = M1_q_mat @ w_m

        if is_binary:
            mu0_oof_raw = np.clip(mu0_oof_raw, _EPS, 1.0 - _EPS)
            mu1_oof_raw = np.clip(mu1_oof_raw, _EPS, 1.0 - _EPS)
            mu0_q_raw = np.clip(mu0_q_raw, _EPS, 1.0 - _EPS)
            mu1_q_raw = np.clip(mu1_q_raw, _EPS, 1.0 - _EPS)
            mu0_oof = np.empty(n, dtype=np.float64)
            mu1_oof = np.empty(n, dtype=np.float64)
            for k in range(self.n_folds):
                tr, va = folds != k, folds == k
                c0 = PlattRecalibration.fit(mu0_oof_raw[tr & (A == 0.0)], Y_s[tr & (A == 0.0)], min_rows=30)
                c1 = PlattRecalibration.fit(mu1_oof_raw[tr & (A == 1.0)], Y_s[tr & (A == 1.0)], min_rows=30)
                mu0_oof[va] = c0.transform(mu0_oof_raw[va])
                mu1_oof[va] = c1.transform(mu1_oof_raw[va])
            c0_f = PlattRecalibration.fit(mu0_oof_raw[A == 0.0], Y_s[A == 0.0], min_rows=30)
            c1_f = PlattRecalibration.fit(mu1_oof_raw[A == 1.0], Y_s[A == 1.0], min_rows=30)
            mu0_q = c0_f.transform(mu0_q_raw)
            mu1_q = c1_f.transform(mu1_q_raw)
        else:
            mu0_oof, mu1_oof = mu0_oof_raw, mu1_oof_raw
            mu0_q, mu1_q = mu0_q_raw, mu1_q_raw

        return {
            "e_oof": e_oof,
            "e_q": e_q,
            "mu0_oof": mu0_oof,
            "mu1_oof": mu1_oof,
            "mu0_q": mu0_q,
            "mu1_q": mu1_q,
            "e_weights": {nm: float(w_e[j]) for j, nm in enumerate(e_names) if w_e[j] > 1e-3},
            "m_weights": {nm: float(w_m[j]) for j, nm in enumerate(m_names) if w_m[j] > 1e-3},
        }

    # ---- Stage B: Diverse nonlinear & reparameterized CATE experts ----

    def _fit_cate_experts(
        self,
        study: FactualStudy,
        A: np.ndarray,
        Y_s: np.ndarray,
        folds: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        nuis: dict[str, Any],
        ate_s: float,
        *,
        is_binary: bool,
        seed: int,
    ) -> dict[str, Any]:
        n = study.n_ctx
        n_q = study.n_q
        e_oof = nuis["e_oof"]
        mu0_oof = nuis["mu0_oof"]
        mu1_oof = nuis["mu1_oof"]
        e_q = nuis["e_q"]

        m_oof = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
        W_res = A - e_oof
        R_res = Y_s - m_oof

        # Overlap-bounded unweighted R-loss (avoids heavy-tail 1/(m(1-m)) variance blow-up!)
        inv_var = np.ones(n, dtype=np.float64)
        w_r = np.maximum(W_res**2, 1e-8)
        safe_W = np.where(np.abs(W_res) > 1e-5, W_res, np.where(W_res >= 0.0, 1e-5, -1e-5))
        y_r = R_res / safe_W

        gamma_dr = (
            (mu1_oof - mu0_oof)
            + (A / e_oof) * (Y_s - mu1_oof)
            - ((1.0 - A) / (1.0 - e_oof)) * (Y_s - mu0_oof)
        )

        dina_nuis_ctx = dina_mod.nuisances(e_oof, mu0_oof, mu1_oof) if (is_binary and self.use_dina) else None
        dina_nuis_q = (
            dina_mod.nuisances(e_q, nuis["mu0_q"], nuis["mu1_q"]) if (is_binary and self.use_dina) else None
        )

        cands_oof: dict[str, np.ndarray] = {}
        cands_q: dict[str, np.ndarray] = {}

        # Candidate 0 (non-null): stacked nonlinear nuisance plug-in contrast (zero extra runtime!)
        cands_oof["t_plug_nuis"] = mu1_oof - mu0_oof
        cands_q["t_plug_nuis"] = nuis["mu1_q"] - nuis["mu0_q"]

        def _reg_tau(cname: str, va_idx: np.ndarray, t_va: np.ndarray, t_q: np.ndarray) -> None:
            if cname not in cands_oof:
                cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            cands_oof[cname][va_idx] = t_va
            cands_q[cname] += t_q / self.n_folds

        for k, (tr_idx, va_idx, b_tr, b_va, b_q) in enumerate(fold_blocks):
            A_tr = A[tr_idx]
            Y_tr = Y_s[tr_idx]
            W_tr = W_res[tr_idx]
            R_tr = R_res[tr_idx]
            iv_tr = inv_var[tr_idx]
            wr_tr = w_r[tr_idx]
            yr_tr = y_r[tr_idx]
            n_tr = len(tr_idx)
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 610 + k)

            g_tr = gamma_dr[tr_idx]
            g_lim = max(float(np.quantile(np.abs(g_tr), 0.985)), 1.5 if is_binary else 3.0)
            g_tr_win = np.clip(g_tr, -g_lim, g_lim)

            tau_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in b_tr.blocks and len(b_tr.block_order) > 1:
                Zm = b_tr.blocks["manual"]
                b0_tm, w_tm, _ = _fit_ridge_loocv(Zm, yr_tr, sample_weight=wr_tr)
                R_perp = R_tr - W_tr * (b0_tm + Zm @ w_tm)
                tau_orth_fn = lambda X, _Rp=R_perp: _cate_rao_scores(X, W_tr, _Rp, iv_tr)

            def _cate_view_score(X: np.ndarray) -> np.ndarray:
                sc_tau = _cate_rao_scores(X, W_tr, R_tr, iv_tr)
                sc_prog = _marginal_relevance_scores(X, Y_tr)
                return sc_tau + 0.06 * sc_prog

            cate_views, nl_views = _build_nested_views(
                b_tr, b_va, b_q, _cate_view_score, orth_score_fn=tau_orth_fn, max_screen_k=24
            )

            # 1. Exact Differential-Block Ridge & Sparse Weighted ElasticNet R-learner across ALL nested views
            for vname, (X_tr, X_va, X_q, n_prot) in cate_views.items():
                p_v = X_tr.shape[1]
                b0, w_lin = _fit_block_ridge_loocv(X_tr, yr_tr, n_prot, sample_weight=wr_tr)
                _reg_tau(f"r_lin_{vname}", va_idx, b0 + X_va @ w_lin, b0 + X_q @ w_lin)
                run_enet = (12 <= p_v <= 240) and (
                    vname in ("manual", "manual_screened", "blk_text_lexical", "hist_screened", "mm_top_screened", "struct_ts_screened")
                    or (n_prot == 0 and p_v <= 60)
                )
                if run_enet:
                    b0_e, w_e = _fit_elasticnet_cv(X_tr, yr_tr, inner_folds, sample_weight=wr_tr)
                    _reg_tau(f"r_enet_{vname}", va_idx, b0_e + X_va @ w_e, b0_e + X_q @ w_e)

            # 2. Fold-Screened Pairwise Interaction, Hinge & Quadratic R-Learner
            if self.use_interactions:
                for vname in nl_views:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if 2 <= X_tr.shape[1] <= 48:
                        Xp_tr, Xp_va, Xp_q = _build_screened_interaction_features(
                            X_tr, X_va, X_q, lambda Z: _cate_rao_scores(Z, W_tr, R_tr, iv_tr)
                        )
                        bp0, wp, _ = _fit_ridge_loocv(Xp_tr, yr_tr, sample_weight=wr_tr)
                        _reg_tau(f"r_pair_lin_{vname}", va_idx, bp0 + Xp_va @ wp, bp0 + Xp_q @ wp)
                        bp_e, wp_e = _fit_elasticnet_cv(Xp_tr, yr_tr, inner_folds, sample_weight=wr_tr)
                        _reg_tau(f"r_pair_enet_{vname}", va_idx, bp_e + Xp_va @ wp_e, bp_e + Xp_q @ wp_e)

            # 3. Smooth Nonlinear Kernels: Soft-ARD RBF + Unweighted Poly2
            if self.use_kernels:
                for vname in nl_views:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    ard = _ard_weights_from_scores(_cate_rao_scores(X_tr, W_tr, R_tr, iv_tr))
                    for ktag, ktype, w_use in (("krbf", "rbf", ard), ("kpoly2", "poly2", None)):
                        km = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                        K_tr = km.fit_transform(X_tr, w_use)
                        kb0, kw, _ = _fit_ridge_loocv(K_tr, yr_tr, sample_weight=wr_tr)
                        _reg_tau(
                            f"r_{ktag}_{vname}",
                            va_idx,
                            kb0 + km.transform(X_va) @ kw,
                            kb0 + km.transform(X_q) @ kw,
                        )

            # 4. Honest CausalForest (econml.grf.CausalForest on pre-residualized W_res, R_res!)
            if self.use_causal_forest:
                for vname in nl_views:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0 or n_tr < 40:
                        continue
                    try:
                        cf = CausalForest(
                            n_estimators=self.cf_trees,
                            max_depth=5,
                            min_samples_leaf=min(max(12, n_tr // 30), max(5, n_tr // 6)),
                            honest=True,
                            max_features=1.0,
                            n_jobs=1,
                            random_state=seed + 600 + k,
                        )
                        cf.fit(X_tr, W_tr.reshape(-1, 1), R_tr)
                        t_va = np.asarray(cf.predict(X_va), dtype=np.float64).reshape(-1)
                        t_q = np.asarray(cf.predict(X_q), dtype=np.float64).reshape(-1)
                        if np.all(np.isfinite(t_va)) and np.all(np.isfinite(t_q)):
                            _reg_tau(f"cf_{vname}", va_idx, t_va, t_q)
                    except Exception:
                        pass

            # 5. Boosted Orthogonal Learners (LightGBM R-Learner & DR-Learner)
            if self.use_lgb_cate:
                for vname in nl_views:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    t_va, t_q = _fit_lgb_regressor(
                        X_tr, yr_tr, X_va, X_q, sample_weight=wr_tr,
                        max_depth=2, num_leaves=4, n_estimators=45, learning_rate=0.05,
                        min_child_samples=max(20, n_tr // 20), reg_lambda=10.0, reg_alpha=0.4,
                        seed=seed + 700 + k,
                    )
                    _reg_tau(f"r_lgb2_{vname}", va_idx, t_va, t_q)

                    t_va, t_q = _fit_lgb_regressor(
                        X_tr, yr_tr, X_va, X_q, sample_weight=wr_tr,
                        max_depth=4, num_leaves=10, n_estimators=65, learning_rate=0.05,
                        min_child_samples=max(15, n_tr // 30), reg_lambda=6.0, reg_alpha=0.4,
                        seed=seed + 750 + k,
                    )
                    _reg_tau(f"r_lgb4_{vname}", va_idx, t_va, t_q)

                    t_va, t_q = _fit_lgb_regressor(
                        X_tr, g_tr_win, X_va, X_q,
                        max_depth=3, num_leaves=7, n_estimators=50, learning_rate=0.05,
                        min_child_samples=max(20, n_tr // 20), reg_lambda=10.0, reg_alpha=0.4,
                        seed=seed + 800 + k,
                    )
                    _reg_tau(f"dr_lgb_{vname}", va_idx, t_va, t_q)

            # 6. Symmetric Bernoulli Log-Odds Reparameterization (DINA — binary only!)
            if is_binary and self.use_dina and dina_nuis_ctx is not None and dina_nuis_q is not None:
                a_tr, nu_tr = dina_nuis_ctx["a"][tr_idx], dina_nuis_ctx["nu"][tr_idx]
                a_va, nu_va = dina_nuis_ctx["a"][va_idx], dina_nuis_ctx["nu"][va_idx]
                a_q, nu_q = dina_nuis_q["a"], dina_nuis_q["nu"]

                for vname in nl_views:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    try:
                        dm = dina_mod.fit(
                            X_tr, Y_tr, A_tr, a_tr, nu_tr,
                            regularization=0.04, group_ratio=0.0, max_iter=200, tolerance=1e-5,
                        )
                        m0_va_d, m1_va_d = dina_mod.counterfactuals(dm.predict(X_va), a_va, nu_va)
                        m0_q_d, m1_q_d = dina_mod.counterfactuals(dm.predict(X_q), a_q, nu_q)
                        _reg_tau(f"dina_lin_{vname}", va_idx, m1_va_d - m0_va_d, m1_q_d - m0_q_d)
                    except Exception:
                        pass

                    if self.use_interactions and 2 <= X_tr.shape[1] <= 48:
                        Xp_tr, Xp_va, Xp_q = _build_screened_interaction_features(
                            X_tr, X_va, X_q, lambda Z: _cate_rao_scores(Z, W_tr, R_tr, iv_tr)
                        )
                        try:
                            dm_p = dina_mod.fit(
                                Xp_tr, Y_tr, A_tr, a_tr, nu_tr,
                                regularization=0.06, group_ratio=0.0, max_iter=200, tolerance=1e-5,
                            )
                            m0_va_p, m1_va_p = dina_mod.counterfactuals(dm_p.predict(Xp_va), a_va, nu_va)
                            m0_q_p, m1_q_p = dina_mod.counterfactuals(dm_p.predict(Xp_q), a_q, nu_q)
                            _reg_tau(f"dina_pair_{vname}", va_idx, m1_va_p - m0_va_p, m1_q_p - m0_q_p)
                        except Exception:
                            pass

                    if self.use_kernels:
                        try:
                            ard = _ard_weights_from_scores(_cate_rao_scores(X_tr, W_tr, R_tr, iv_tr))
                            km = _NystromARDKernelMap("rbf", n_landmarks=min(self.n_landmarks, 60))
                            K_tr = km.fit_transform(X_tr, ard)
                            dm_k = dina_mod.fit(
                                K_tr, Y_tr, A_tr, a_tr, nu_tr,
                                regularization=0.10, group_ratio=0.0, max_iter=200, tolerance=1e-5,
                            )
                            m0_va_k, m1_va_k = dina_mod.counterfactuals(dm_k.predict(km.transform(X_va)), a_va, nu_va)
                            m0_q_k, m1_q_k = dina_mod.counterfactuals(dm_k.predict(km.transform(X_q)), a_q, nu_q)
                            _reg_tau(f"dina_krbf_{vname}", va_idx, m1_va_k - m0_va_k, m1_q_k - m0_q_k)
                        except Exception:
                            pass

            # 7. Symmetric X-Learner (Imbalanced & poor-overlap specialist!)
            if self.use_x_learner:
                m1_tr = A_tr == 1.0
                m0_tr = ~m1_tr
                if int(np.sum(m1_tr)) >= 15 and int(np.sum(m0_tr)) >= 15:
                    D1 = Y_tr[m1_tr] - mu0_oof[tr_idx][m1_tr]
                    D0 = mu1_oof[tr_idx][m0_tr] - Y_tr[m0_tr]
                    e_va_k = e_oof[va_idx]
                    for vname in nl_views:
                        X_tr, X_va, X_q, _ = cate_views[vname]
                        if X_tr.shape[1] == 0:
                            continue
                        t1_va, t1_q = _fit_lgb_regressor(
                            X_tr[m1_tr], D1, X_va, X_q,
                            max_depth=3, num_leaves=7, n_estimators=45, learning_rate=0.05,
                            min_child_samples=max(15, int(np.sum(m1_tr)) // 20), reg_lambda=8.0, reg_alpha=0.4,
                            seed=seed + 900 + k,
                        )
                        t0_va, t0_q = _fit_lgb_regressor(
                            X_tr[m0_tr], D0, X_va, X_q,
                            max_depth=3, num_leaves=7, n_estimators=45, learning_rate=0.05,
                            min_child_samples=max(15, int(np.sum(m0_tr)) // 20), reg_lambda=8.0, reg_alpha=0.4,
                            seed=seed + 900 + k,
                        )
                        _reg_tau(
                            f"x_lgb_{vname}", va_idx,
                            e_va_k * t0_va + (1.0 - e_va_k) * t1_va,
                            e_q * t0_q + (1.0 - e_q) * t1_q,
                        )

                        if self.use_kernels:
                            ard1 = _ard_weights_from_scores(_marginal_relevance_scores(X_tr[m1_tr], D1), sparse=True)
                            ard0 = _ard_weights_from_scores(_marginal_relevance_scores(X_tr[m0_tr], D0), sparse=True)
                            km1 = _NystromARDKernelMap("rbf", n_landmarks=min(self.n_landmarks, 60))
                            km0 = _NystromARDKernelMap("rbf", n_landmarks=min(self.n_landmarks, 60))
                            b1, w1, _ = _fit_ridge_loocv(km1.fit_transform(X_tr[m1_tr], ard1), D1)
                            b0, w0, _ = _fit_ridge_loocv(km0.fit_transform(X_tr[m0_tr], ard0), D0)
                            tk1_va, tk1_q = b1 + km1.transform(X_va) @ w1, b1 + km1.transform(X_q) @ w1
                            tk0_va, tk0_q = b0 + km0.transform(X_va) @ w0, b0 + km0.transform(X_q) @ w0
                            _reg_tau(
                                f"x_krbf_{vname}", va_idx,
                                e_va_k * tk0_va + (1.0 - e_va_k) * tk1_va,
                                e_q * tk0_q + (1.0 - e_q) * tk1_q,
                            )

        # ---- LOFO-CV Ridge-Simplex R-Loss Stacking (includes exact lambda=inf null anchor!) ----
        active_names: list[str] = []
        D_oof_cols: list[np.ndarray] = []
        D_q_cols: list[np.ndarray] = []
        for nm in sorted(cands_oof.keys()):
            v_oof = cands_oof[nm]
            v_q = cands_q[nm]
            if not (np.all(np.isfinite(v_oof)) and np.all(np.isfinite(v_q))):
                continue
            mu_j = float(np.mean(v_oof))
            c_oof = v_oof - mu_j
            if float(np.std(c_oof)) > 1e-7:
                active_names.append(nm)
                D_oof_cols.append(c_oof)
                D_q_cols.append(v_q - mu_j)

        if not active_names:
            return {
                "tau_ctx": np.full(n, ate_s, dtype=np.float64),
                "tau_q": np.full(n_q, ate_s, dtype=np.float64),
                "cate_weights": {},
                "beta_eb": 0.0,
                "t_het": 0.0,
            }

        D_oof = np.column_stack(D_oof_cols)
        D_q = np.column_stack(D_q_cols)
        r_const = R_res - W_res * ate_s
        null_loss = float(np.mean(r_const**2))

        # Tune stacking ridge penalty via exact leave-one-fold-out R-loss (with exact null anchor!)
        lam_grid = (0.04, 0.25, 1.0, 4.0, 16.0)
        best_loss = null_loss
        best_lam: float | None = None
        best_delta_honest = np.zeros(n, dtype=np.float64)

        for rel_lam in lam_grid:
            d_hon = np.empty(n, dtype=np.float64)
            for k in range(self.n_folds):
                tr, va = folds != k, folds == k
                w_k = _stack_cate_rloss_bounded(
                    D_oof[tr], W_res[tr], r_const[tr], max_sum_w=2.5, rel_l2_reg=rel_lam
                )
                d_hon[va] = D_oof[va] @ w_k
            loss_lam = float(np.mean((r_const - W_res * d_hon) ** 2))
            if loss_lam < best_loss:
                best_loss = loss_lam
                best_lam = rel_lam
                best_delta_honest = d_hon

        if best_lam is None:
            return {
                "tau_ctx": np.full(n, ate_s, dtype=np.float64),
                "tau_q": np.full(n_q, ate_s, dtype=np.float64),
                "cate_weights": {},
                "beta_eb": 0.0,
                "t_het": 0.0,
            }

        w_full = _stack_cate_rloss_bounded(
            D_oof, W_res, r_const, max_sum_w=2.5, rel_l2_reg=best_lam
        )
        delta_full_oof = D_oof @ w_full
        delta_full_q = D_q @ w_full

        # Honest LOFO 1D calibration multiplier + positive-part James-Stein null gate
        # Accounts for multi-lambda LOFO selection under H0 while preserving strong signal!
        u_hon = W_res * best_delta_honest
        denom = float(np.dot(u_hon, u_hon))
        sd_full = float(np.std(delta_full_oof))
        if denom > 1e-10 and sd_full > 1e-10:
            prod = r_const * u_hon
            num = float(np.sum(prod))
            se_num = float(np.sqrt(max(float(np.sum((prod - np.mean(prod)) ** 2)), 1e-18)))
            t_het = num / se_num
            alpha_ols = num / denom
            if t_het > 0.0 and alpha_ols > 0.0:
                eb_factor = max(0.0, (t_het**2 - 0.85) / (t_het**2 + 1.15))
                max_sd = 0.45 if is_binary else 2.5
                max_alpha = max_sd / sd_full
                alpha_eb = float(np.clip(alpha_ols * eb_factor, 0.0, max_alpha))
            else:
                alpha_eb = 0.0
        else:
            t_het = 0.0
            alpha_eb = 0.0

        d_mean_ctx = float(np.mean(delta_full_oof))
        tau_ctx = ate_s + alpha_eb * (delta_full_oof - d_mean_ctx)
        tau_q = ate_s + alpha_eb * (delta_full_q - d_mean_ctx)

        return {
            "tau_ctx": tau_ctx,
            "tau_q": tau_q,
            "cate_weights": {nm: float(w_full[j]) for j, nm in enumerate(active_names) if w_full[j] > 1e-3},
            "beta_eb": alpha_eb,
            "t_het": float(t_het),
        }

    # ---- Stage C: Pooled nonlinear shift-free midpoint regression ----

    def _fit_pooled_midpoint(
        self,
        study: FactualStudy,
        A: np.ndarray,
        Y_s: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        tau_ctx: np.ndarray,
        nuis: dict[str, Any],
        *,
        is_binary: bool,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = study.n_ctx
        n_q = study.n_q
        tau_eff = np.clip(tau_ctx, -0.95, 0.95) if is_binary else tau_ctx
        Y_mid = Y_s - (A - 0.5) * tau_eff

        b_cands_oof: dict[str, np.ndarray] = {}
        b_cands_q: dict[str, np.ndarray] = {}
        b_cands_oof["arm_mid"] = 0.5 * (nuis["mu0_oof"] + nuis["mu1_oof"])
        b_cands_q["arm_mid"] = 0.5 * (nuis["mu0_q"] + nuis["mu1_q"])

        def _reg_b(cname: str, va_idx: np.ndarray, p_va: np.ndarray, p_q: np.ndarray) -> None:
            if cname not in b_cands_oof:
                b_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                b_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            b_cands_oof[cname][va_idx] = p_va
            b_cands_q[cname] += p_q / self.n_folds

        for k, (tr_idx, va_idx, b_tr, b_va, b_q) in enumerate(fold_blocks):
            ym_tr = Y_mid[tr_idx]
            n_tr = len(tr_idx)
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 1050 + k)

            b_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in b_tr.blocks and len(b_tr.block_order) > 1:
                Zm = b_tr.blocks["manual"]
                b0_bm, w_bm, _ = _fit_ridge_loocv(Zm, ym_tr)
                b_perp = ym_tr - (b0_bm + Zm @ w_bm)
                b_orth_fn = lambda X, _r=b_perp: _marginal_relevance_scores(X, _r)

            b_views, b_nl = _build_nested_views(
                b_tr, b_va, b_q, lambda X: _marginal_relevance_scores(X, ym_tr), orth_score_fn=b_orth_fn
            )
            b_nl_set = set(b_nl)
            for vname, (X_tr, X_va, X_q, n_prot) in b_views.items():
                p_v = X_tr.shape[1]
                b0, w = _fit_block_ridge_loocv(X_tr, ym_tr, n_prot)
                _reg_b(f"b_lin_{vname}", va_idx, b0 + X_va @ w, b0 + X_q @ w)
                run_be = (16 <= p_v <= 240) and (
                    vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60)
                )
                if run_be:
                    b0_e, w_e = _fit_elasticnet_cv(X_tr, ym_tr, inner_folds)
                    _reg_b(f"b_enet_{vname}", va_idx, b0_e + X_va @ w_e, b0_e + X_q @ w_e)

                if vname in b_nl_set and p_v > 0:
                    if self.use_interactions and 2 <= p_v <= 48:
                        Xp_tr, Xp_va, Xp_q = _build_screened_interaction_features(
                            X_tr, X_va, X_q, lambda Z: _marginal_relevance_scores(Z, ym_tr)
                        )
                        bp0, wp, _ = _fit_ridge_loocv(Xp_tr, ym_tr)
                        _reg_b(f"b_pair_{vname}", va_idx, bp0 + Xp_va @ wp, bp0 + Xp_q @ wp)

                    if self.use_kernels:
                        ard = _ard_weights_from_scores(_marginal_relevance_scores(X_tr, ym_tr))
                        for ktype, w_use in (("rbf", ard), ("poly2", None)):
                            km = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                            kb0, kw, _ = _fit_ridge_loocv(km.fit_transform(X_tr, w_use), ym_tr)
                            _reg_b(f"b_k{ktype}_{vname}", va_idx, kb0 + km.transform(X_va) @ kw, kb0 + km.transform(X_q) @ kw)

                    p_va, p_q = _fit_lgb_regressor(
                        X_tr, ym_tr, X_va, X_q,
                        max_depth=4, num_leaves=12, n_estimators=75, learning_rate=0.05,
                        min_child_samples=max(15, n_tr // 30), reg_lambda=3.5, seed=seed + 1100 + k,
                    )
                    _reg_b(f"b_lgb_{vname}", va_idx, p_va, p_q)

        b_names = [
            nm for nm in sorted(b_cands_oof.keys())
            if np.all(np.isfinite(b_cands_oof[nm])) and np.all(np.isfinite(b_cands_q[nm]))
        ]
        B_oof = np.column_stack([b_cands_oof[nm] for nm in b_names])
        B_q = np.column_stack([b_cands_q[nm] for nm in b_names])
        w_b = _stack_simplex_mse(B_oof, Y_mid)
        b_ctx = B_oof @ w_b
        b_q_hat = B_q @ w_b
        if is_binary:
            b_ctx = np.clip(b_ctx, 1e-4, 1.0 - 1e-4)
            b_q_hat = np.clip(b_q_hat, 1e-4, 1.0 - 1e-4)
        return b_ctx, b_q_hat

    # ---- Public CausalEstimator interface ----

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        A = study.A_ctx.astype(np.float64)
        is_binary = study.outcome_type == "binary"

        if is_binary:
            y_mean, y_std = 0.0, 1.0
            Y_s = study.Y_ctx.astype(np.float64)
        else:
            y_mean = float(np.mean(study.Y_ctx))
            y_std = float(np.std(study.Y_ctx))
            if y_std < 1e-8:
                y_std = 1.0
            Y_s = (study.Y_ctx.astype(np.float64) - y_mean) / y_std

        folds = _swap_symmetric_folds(study.A_ctx, self.n_folds, seed=seed + 17)
        fold_blocks = _build_all_fold_blocks(study, folds, self.n_folds)

        # 1. Cross-fitted modality-gated nonlinear nuisances
        nuis = self._fit_nuisances(
            study, A, Y_s, folds, fold_blocks, is_binary=is_binary, seed=seed
        )

        # 2. Cross-fitted exact TMLE ATE & arm marginals
        tmle = _compute_tmle_ate(
            A, Y_s, nuis["e_oof"], nuis["mu0_oof"], nuis["mu1_oof"], is_binary=is_binary
        )
        ate_s = tmle["ate_s"]
        target_mid = 0.5 * (tmle["psi0"] + tmle["psi1"])

        # 3. Cross-fitted nonlinear & reparameterized CATE stack + EB calibration/null gate
        cate_res = self._fit_cate_experts(
            study, A, Y_s, folds, fold_blocks, nuis, ate_s, is_binary=is_binary, seed=seed
        )
        tau_ctx = cate_res["tau_ctx"]
        tau_q = cate_res["tau_q"]

        # 4. Covariate-shift-free pooled nonlinear midpoint + counterfactual calibration
        b_ctx, b_q = self._fit_pooled_midpoint(
            study, A, Y_s, fold_blocks, tau_ctx, nuis, is_binary=is_binary, seed=seed
        )

        if is_binary:
            mu0_q_s, mu1_q_s, tau_q_s = _reconstruct_binary_calibrated_arms(
                b_ctx, tau_ctx, A, Y_s, nuis["e_oof"], target_mid, b_q, tau_q
            )
        else:
            c_shift = float(target_mid - np.mean(b_ctx))
            b_q_adj = b_q + c_shift
            mu0_q_s = b_q_adj - 0.5 * tau_q
            mu1_q_s = b_q_adj + 0.5 * tau_q
            tau_q_s = tau_q

        return CausalPrediction(
            mu0=mu0_q_s * y_std + y_mean,
            mu1=mu1_q_s * y_std + y_mean,
            cate=tau_q_s * y_std,
            ate=ate_s * y_std,
            ate_se=tmle["ate_se_s"] * y_std,
            propensity_q=nuis["e_q"],
            extra={
                "beta_eb": cate_res["beta_eb"],
                "t_het": cate_res["t_het"],
                "cate_weights": cate_res["cate_weights"],
            },
        )
