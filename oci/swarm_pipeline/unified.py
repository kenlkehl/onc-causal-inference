"""Unified Phase 3 Semiparametric + Nonlinear Adaptive Causal Inference Pipeline.

Implements ``UnifiedCausalPipeline(CausalEstimator)`` (name
``"unified_causal_pipeline"``), synthesizing the complementary strengths of
theory-grounded semiparametric estimation (exact Lemma 4.3 Multi-Block FWL
regularization, TMLE ATE + EIF SE, fold-centered composite R+DR orthogonal CATE
stacking, zero-leakage fold-nested X-learner, context-only bagging
de-attenuation, and Theorem 3.2 per-fold midpoint + 2-parameter counterfactual
box-TMLE calibration) and adaptive nonlinear nonparametric learning (modality-
gated per-block differential-penalty & Z-residualized screened views, screened
pairwise/even interaction bases, Nystrom Soft/Sparse-ARD RBF & Unweighted Poly2
kernels, Honest CausalForest, canonicalized LightGBM, and diversity-regularized
hybrid R+DR convex simplex CATE stacking with exact null anchor & calibrated
James-Stein near-null gating).

Architecture (single shared 5-fold featurization & enriched nuisance stage):
1. Shared cached fold-local v2 ``MultimodalLongitudinalFeaturizer``.
2. Enriched cross-fitted nuisance super-learner (``e``, ``mu0``, ``mu1``) with
   nested K-fold simplex stacking, OOF-gated cross-fitted Platt calibration,
   and fold-k-local disjoint-arm predictions for zero-leakage X-learners.
3. Cross-fitted weighted-intercept TMLE ATE & arm marginals + exact EIF SE.
4. Unified fold-centered orthogonal CATE stack combined via diversity-
   regularized convex simplex on the composite Neyman-orthogonal R+DR score
   with exact null anchor, multiplicity-aware James-Stein near-null gate, and
   variance-corrected context-only K-fold bagging de-attenuation (continuous).
5. Exact Theorem 3.2 per-fold residualized pooled midpoint regression
   (``Y_mid = Y - (A - 0.5) * tau_tr_k``) with nested simplex stacking,
   counterfactual-weighted 2-param logit recalibration, rare-outcome feasibility
   guard, and 1D monotone box-TMLE shift (``max |mu1 - mu0 - cate| < 1e-15``).

Strict factual-only guarantees:
- Zero oracle access, zero query-batch leakage, strictly single-threaded CPU
  (``n_jobs=1`` in all inner learners, no multiprocessing).
- Exact treatment-label swap equivariance, continuous affine equivariance,
  column-permutation & binary-coding invariance, and query-batch independence.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any, Callable, Mapping, Sequence
import warnings

from econml.grf import CausalForest
import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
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

try:
    from oci.swarm_pipeline.featurizer import (  # type: ignore[import-not-found]
        MultimodalLongitudinalFeaturizer as _ExternalFeaturizer,
    )
except Exception:  # pragma: no cover
    _ExternalFeaturizer = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEGATION_CUES = frozenset(
    {"no", "not", "without", "denies", "denied", "negative", "absent", "none", "free", "never"}
)
_EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Block container, cached fold-local featurizer, & fallback featurizer
# ---------------------------------------------------------------------------


@dataclass
class _BlockBundle:
    """Ordered finite float64 block-separated feature container."""

    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]


def _slice_histories(
    histories: tuple[PatientHistory, ...] | None, idx: np.ndarray
) -> tuple[PatientHistory, ...] | None:
    if histories is None:
        return None
    return tuple(histories[int(i)] for i in idx)


def _sanitize_blocks(bf: Any) -> _BlockBundle:
    """Normalize any BlockFeatures-like object into ordered non-empty finite float64 blocks."""
    raw_blocks: Mapping[str, np.ndarray] = bf.blocks
    raw_names: Mapping[str, list[str]] = getattr(bf, "feature_names", {})
    raw_order: Sequence[str] = getattr(bf, "block_order", tuple(raw_blocks.keys()))

    priority = {
        "manual": 0,
        "longitudinal_ts": 1,
        "text_numeric": 2,
        "text_svd": 3,
        "text_temporal": 4,
        "text_lexical": 5,
    }
    ordered_keys = sorted(
        [k for k in raw_order if k in raw_blocks and raw_blocks[k].shape[1] > 0],
        key=lambda k: (priority.get(k, 10), raw_order.index(k)),
    )
    blocks: dict[str, np.ndarray] = {}
    fnames: dict[str, list[str]] = {}
    for k in ordered_keys:
        arr = np.asarray(raw_blocks[k], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        blocks[k] = np.clip(arr, -10.0, 10.0)
        names = list(raw_names.get(k, []))
        if len(names) != arr.shape[1]:
            names = [f"{k}_{j}" for j in range(arr.shape[1])]
        fnames[k] = names
    return _BlockBundle(blocks=blocks, feature_names=fnames, block_order=tuple(ordered_keys))


def _concat_blocks(bundle: _BlockBundle, names: Sequence[str] | None = None) -> np.ndarray:
    sel = bundle.block_order if names is None else names
    parts = [bundle.blocks[nm] for nm in sel if nm in bundle.blocks and bundle.blocks[nm].shape[1] > 0]
    if not parts:
        n = next(iter(bundle.blocks.values())).shape[0]
        return np.zeros((n, 0), dtype=np.float64)
    return np.hstack(parts) if len(parts) > 1 else parts[0]


def _tokenize_fallback(text: str) -> list[str]:
    words = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    neg_left = 0
    for j, w in enumerate(words):
        if w in _NEGATION_CUES:
            neg_left = 3
            out.append(w)
            continue
        tok = f"neg_{w}" if neg_left > 0 else w
        out.append(tok)
        if j >= 1:
            out.append(f"{out[-2]}_{tok}")
        if neg_left > 0:
            neg_left -= 1
    return out


class _FallbackFeaturizer:
    """Minimal strictly fold-local fallback featurizer if shared featurizer is unavailable."""

    def __init__(self, max_vocab: int = 240, n_svd: int = 24) -> None:
        self.max_vocab = max_vocab
        self.n_svd = n_svd
        self.has_manual = False
        self.has_history = False
        self.series_keys: list[tuple[str, str]] = []
        self._stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float64)
        self.tfidf_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self.svd_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.svd_sd: np.ndarray = np.empty(0, dtype=np.float64)
        self.lex_sd: np.ndarray = np.empty(0, dtype=np.float64)

    def _fit_num(self, key: str, raw: np.ndarray) -> np.ndarray:
        is_nan = ~np.isfinite(raw)
        miss_rate = np.mean(is_nan, axis=0)
        miss_cols = np.where((miss_rate > 0.005) & (miss_rate < 0.995))[0]
        medians = np.zeros(raw.shape[1], dtype=np.float64)
        for j in range(raw.shape[1]):
            v = raw[~is_nan[:, j], j]
            medians[j] = float(np.median(v)) if len(v) > 0 else 0.0
        imp = np.where(is_nan, medians[None, :], raw)
        if len(miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, miss_cols].astype(np.float64)])
        means = np.mean(imp, axis=0)
        stds = np.std(imp, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        self._stats[key] = (miss_cols, medians, means, stds)
        return np.clip((imp - means[None, :]) / stds[None, :], -8.0, 8.0)

    def _trans_num(self, key: str, raw: np.ndarray) -> np.ndarray:
        miss_cols, medians, means, stds = self._stats[key]
        is_nan = ~np.isfinite(raw)
        imp = np.where(is_nan, medians[None, :], raw)
        if len(miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, miss_cols].astype(np.float64)])
        return np.clip((imp - means[None, :]) / stds[None, :], -8.0, 8.0)

    def _extract_ts(self, histories: tuple[PatientHistory, ...], fit_keys: bool) -> np.ndarray:
        if fit_keys:
            ks: set[tuple[str, str]] = set()
            for h in histories:
                for kind, mp in (("labs", h.labs), ("vitals", h.vitals), ("pros", h.pros)):
                    for k in mp.keys():
                        ks.add((kind, k))
            self.series_keys = sorted(ks)
        n = len(histories)
        out = np.full((n, len(self.series_keys) * 6 + 3), np.nan, dtype=np.float64)
        for i, h in enumerate(histories):
            col = 0
            for kind, key in self.series_keys:
                obs = getattr(h, kind).get(key, ())
                if obs:
                    days = np.fromiter((d for d, _ in obs), dtype=np.float64, count=len(obs))
                    vals = np.fromiter((v for _, v in obs), dtype=np.float64, count=len(obs))
                    ord_i = np.argsort(days)
                    vals = vals[ord_i]
                    out[i, col : col + 6] = (
                        float(vals[-1]),
                        float(vals[0]),
                        float(np.mean(vals)),
                        float(np.std(vals)) if len(vals) >= 2 else 0.0,
                        float(vals[-1] - vals[0]),
                        float(len(vals)),
                    )
                else:
                    out[i, col + 5] = 0.0
                col += 6
            out[i, col] = float(len(h.notes))
            if h.notes:
                nd = np.fromiter((nt.day for nt in h.notes), dtype=np.float64, count=len(h.notes))
                out[i, col + 1] = float(np.sum(nd >= -30.0))
                out[i, col + 2] = float(np.max(nd) - np.min(nd))
            else:
                out[i, col + 1 : col + 3] = 0.0
        return out

    def _tfidf(self, histories: tuple[PatientHistory, ...]) -> np.ndarray:
        n, v = len(histories), len(self.vocab)
        if v == 0:
            return np.zeros((n, 0), dtype=np.float64)
        M = np.zeros((n, v), dtype=np.float64)
        for i, h in enumerate(histories):
            c: Counter[str] = Counter()
            for nt in h.notes:
                for tok in _tokenize_fallback(nt.text):
                    if tok in self.vocab:
                        c[tok] += 1
            for tok, cnt in c.items():
                M[i, self.vocab[tok]] = np.log1p(float(cnt))
        M *= self.idf[None, :]
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)

    def fit(self, X_m: np.ndarray | None, H: tuple[PatientHistory, ...] | None) -> "_FallbackFeaturizer":
        self.has_manual = X_m is not None
        self.has_history = H is not None
        if X_m is not None:
            self._fit_num("manual", np.asarray(X_m, dtype=np.float64))
        if H is not None:
            self._fit_num("longitudinal_ts", self._extract_ts(H, True))
            n = len(H)
            df: Counter[str] = Counter()
            for h in H:
                s: set[str] = set()
                for nt in h.notes:
                    s.update(_tokenize_fallback(nt.text))
                for tok in s:
                    df[tok] += 1
            elig = [(c, t) for t, c in df.items() if max(3, int(0.01 * n)) <= c <= int(0.95 * n)]
            elig.sort(key=lambda item: (-item[0], item[1]))
            chosen = [t for _, t in elig[: self.max_vocab]]
            self.vocab = {t: j for j, t in enumerate(chosen)}
            if chosen:
                df_arr = np.array([df[t] for t in chosen], dtype=np.float64)
                self.idf = np.log((n + 1.0) / (df_arr + 1.0)) + 1.0
                M = self._tfidf(H)
                self.tfidf_mean = np.mean(M, axis=0)
                Mc = M - self.tfidf_mean[None, :]
                k = min(self.n_svd, Mc.shape[0] - 1, Mc.shape[1])
                if k > 0:
                    evals, evecs = np.linalg.eigh(Mc.T @ Mc)
                    ord_k = np.argsort(evals)[::-1][:k]
                    ord_k = ord_k[evals[ord_k] > 1e-10]
                    proj = evecs[:, ord_k]
                    for j in range(proj.shape[1]):
                        if proj[int(np.argmax(np.abs(proj[:, j]))), j] < 0:
                            proj[:, j] *= -1.0
                    self.svd_proj = proj
                    sd = np.std(Mc @ proj, axis=0)
                    self.svd_sd = np.where(sd > 1e-8, sd, 1.0)
                lsd = np.std(Mc, axis=0)
                self.lex_sd = np.where(lsd > 1e-8, lsd, 1.0)
        return self

    def transform(self, X_m: np.ndarray | None, H: tuple[PatientHistory, ...] | None) -> _BlockBundle:
        blocks: dict[str, np.ndarray] = {}
        fnames: dict[str, list[str]] = {}
        order: list[str] = []
        if self.has_manual and X_m is not None:
            B = self._trans_num("manual", np.asarray(X_m, dtype=np.float64))
            blocks["manual"] = B
            fnames["manual"] = [f"m_{j}" for j in range(B.shape[1])]
            order.append("manual")
        if self.has_history and H is not None:
            B_ts = self._trans_num("longitudinal_ts", self._extract_ts(H, False))
            if B_ts.shape[1] > 0:
                blocks["longitudinal_ts"] = B_ts
                fnames["longitudinal_ts"] = [f"ts_{j}" for j in range(B_ts.shape[1])]
                order.append("longitudinal_ts")
            if self.vocab:
                Mc = self._tfidf(H) - self.tfidf_mean[None, :]
                if self.svd_proj.shape[1] > 0:
                    S = np.clip((Mc @ self.svd_proj) / self.svd_sd[None, :], -8.0, 8.0)
                    blocks["text_svd"] = S
                    fnames["text_svd"] = [f"svd_{j}" for j in range(S.shape[1])]
                    order.append("text_svd")
                L = np.clip(Mc / self.lex_sd[None, :], -8.0, 8.0)
                blocks["text_lexical"] = L
                fnames["text_lexical"] = [f"lex_{j}" for j in range(L.shape[1])]
                order.append("text_lexical")
        return _BlockBundle(blocks=blocks, feature_names=fnames, block_order=tuple(order))


# ---------------------------------------------------------------------------
# 2. Exact invariance primitives (splits, tree canonicalization, scoring)
# ---------------------------------------------------------------------------


def _swap_symmetric_folds(
    A: np.ndarray,
    n_folds: int,
    seed: int,
    Y_bin: np.ndarray | None = None,
) -> np.ndarray:
    """Stratified K-fold assignment bit-for-bit identical under A -> 1 - A."""
    n = len(A)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    if Y_bin is not None:
        yb = (Y_bin > 0.5).astype(np.int64)
        for a_val in (0, 1):
            for y_val in (0, 1):
                idx = perm[(A[perm] == a_val) & (yb[perm] == y_val)]
                folds[idx] = np.arange(len(idx)) % n_folds
    else:
        for a_val in (0, 1):
            idx = perm[A[perm] == a_val]
            folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def _is_binary_col(x: np.ndarray) -> bool:
    u = np.unique(np.round(x, 8))
    return len(u) <= 2


def _canonical_col_keys(X: np.ndarray) -> list[tuple[float, ...]]:
    """Permutation-invariant sort keys computed strictly on training columns."""
    keys: list[tuple[float, ...]] = []
    for j in range(X.shape[1]):
        col = X[:, j]
        keys.append(
            (
                round(float(np.mean(col)), 5),
                round(float(np.std(col)), 5),
                round(float(np.mean(np.abs(col))), 5),
                round(float(np.quantile(col, 0.25)), 5),
                round(float(np.quantile(col, 0.75)), 5),
                round(float(np.mean(col**3)), 5),
                round(float(np.mean(col**4)), 5),
            )
        )
    return keys


class _CanonicalTreeAdapter:
    """Fold-local binary sign canonicalization + canonical column ordering for trees/forests.

    Guarantees exact column-permutation invariance and binary {0, 1} flip invariance
    for LightGBM and CausalForest with zero query or label leakage.
    """

    def __init__(self, max_cols: int = 48) -> None:
        self.max_cols = max_cols
        self.keep_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self.flip_mask: np.ndarray = np.empty(0, dtype=np.float64)
        self.col_order: np.ndarray = np.empty(0, dtype=np.int64)

    def fit_transform(
        self, X: np.ndarray, scores: np.ndarray | None = None
    ) -> np.ndarray:
        n, p = X.shape
        if p == 0:
            self.keep_idx = np.empty(0, dtype=np.int64)
            self.flip_mask = np.empty(0, dtype=np.float64)
            self.col_order = np.empty(0, dtype=np.int64)
            return np.zeros((n, 0), dtype=np.float64)

        # Canonicalize binary signs first so tie-break keys are flip-invariant
        flip_all = np.ones(p, dtype=np.float64)
        for j in range(p):
            col = X[:, j]
            if _is_binary_col(col):
                u = np.unique(np.round(col, 8))
                if len(u) == 2 and float(np.mean(np.abs(col - u[1]) < 1e-6)) > 0.5 + 1e-12:
                    flip_all[j] = -1.0
        X_signed = X * flip_all[None, :]
        keys_all = _canonical_col_keys(X_signed)

        if p > self.max_cols and scores is not None:
            ord_s = sorted(range(p), key=lambda j: (-round(float(scores[j]), 7), keys_all[j]))
            chosen = np.asarray(ord_s[: self.max_cols], dtype=np.int64)
        else:
            chosen = np.arange(p, dtype=np.int64)

        self.keep_idx = chosen
        self.flip_mask = flip_all[chosen]
        keys_sel = [keys_all[int(j)] for j in chosen]
        self.col_order = np.asarray(sorted(range(len(chosen)), key=lambda i: keys_sel[i]), dtype=np.int64)
        return (X[:, chosen] * self.flip_mask[None, :])[:, self.col_order]

    def transform(self, X: np.ndarray) -> np.ndarray:
        if len(self.keep_idx) == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        return (X[:, self.keep_idx] * self.flip_mask[None, :])[:, self.col_order]


def _univariate_t_scores(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Heteroskedasticity-robust |t|-score per feature (exact perm/flip/swap invariant)."""
    n, p = X.shape
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    xm = (w @ X) / w_sum
    ym = float((w @ y) / w_sum)
    prod = (w * (y - ym))[:, None] * (X - xm[None, :])
    return np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)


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
    w_prec: np.ndarray | None = None,
) -> np.ndarray:
    """Exact precision-weighted R-learner Rao z^2 score (linear + quadratic)."""
    n, p = X.shape
    if p == 0 or n < 10:
        return np.zeros(p, dtype=np.float64)
    wp = np.ones(n, dtype=np.float64) if w_prec is None else w_prec
    w2 = wp * (W_res**2)
    w2_sum = float(np.sum(w2))
    if w2_sum < 1e-12:
        return np.zeros(p, dtype=np.float64)
    psi_r = float(np.dot(wp * W_res, R_res) / w2_sum)
    e_res = R_res - W_res * psi_r
    e_var = max(float(np.mean(wp * (e_res**2))), 1e-12)
    we = wp * W_res * e_res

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
    """Smooth normalized ARD weights (soft when p <= 40, sparse log(p) when p > 40)."""
    p = len(scores)
    if p == 0:
        return np.empty(0, dtype=np.float64)
    if (not sparse and p <= 40) or p <= 18:
        w = 1.0 + 0.45 * np.sqrt(np.maximum(scores, 0.0))
        return w / float(np.sum(w))
    thresh = max(1.0, float(np.log(max(p, 2))))
    excess = np.maximum(scores - thresh, 0.0)
    if float(np.max(excess)) <= 1e-6:
        return np.full(p, 1.0 / p, dtype=np.float64)
    w_sparse = excess / float(np.sum(excess))
    floor_frac = 0.06 if sparse else 0.10
    w = (1.0 - floor_frac) * w_sparse + floor_frac * (1.0 / p)
    return w / float(np.sum(w))


def _select_top_k_cols(scores: np.ndarray, k: int) -> np.ndarray:
    p = len(scores)
    if p <= k:
        return np.arange(p, dtype=np.int64)
    return np.sort(np.argsort(-np.round(scores, 8), kind="mergesort")[:k])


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
            sub = above[np.argsort(-np.round(scores[above], 8), kind="mergesort")[:max_k]]
            return np.sort(sub)
        return np.sort(above)
    return np.sort(np.argsort(-np.round(scores, 8), kind="mergesort")[:min_k])


# ---------------------------------------------------------------------------
# 3. Modality-gated hierarchical nested views (Thm 4.1-4.2 multimodal fusion)
# ---------------------------------------------------------------------------


def _build_nested_views(
    b_tr: _BlockBundle,
    b_va: _BlockBundle,
    b_q: _BlockBundle,
    score_fn: Callable[[np.ndarray], np.ndarray],
    *,
    orth_score_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    max_screen_k: int = 24,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]], list[str]]:
    """Build modality-gated nested views ``vname -> (X_tr, X_va, X_q, n_prot_manual)``."""
    views: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    nl_views: list[str] = []
    has_manual = "manual" in b_tr.blocks
    hist_blocks = [nm for nm in b_tr.block_order if nm != "manual"]
    has_history = len(hist_blocks) > 0
    h_score = orth_score_fn if orth_score_fn is not None else score_fn

    manual_prot: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    n_prot = 0
    if has_manual:
        Xm_tr, Xm_va, Xm_q = b_tr.blocks["manual"], b_va.blocks["manual"], b_q.blocks["manual"]
        views["manual"] = (Xm_tr, Xm_va, Xm_q, Xm_tr.shape[1])
        if Xm_tr.shape[1] > 32:
            sc_m = score_fn(Xm_tr)
            idx_sp = _select_universal_sparse_cols(sc_m, mult=1.75, min_k=3, max_k=max_screen_k)
            views["manual_sparse"] = (Xm_tr[:, idx_sp], Xm_va[:, idx_sp], Xm_q[:, idx_sp], len(idx_sp))
            manual_prot = (Xm_tr[:, idx_sp], Xm_va[:, idx_sp], Xm_q[:, idx_sp])
            n_prot = len(idx_sp)
            nl_views.append("manual_sparse")
            idx_med = _select_top_k_cols(sc_m, max_screen_k)
            views["manual_screened"] = (Xm_tr[:, idx_med], Xm_va[:, idx_med], Xm_q[:, idx_med], len(idx_med))
        else:
            manual_prot = (Xm_tr, Xm_va, Xm_q)
            n_prot = Xm_tr.shape[1]
            nl_views.append("manual")

    if has_history:
        for bname in hist_blocks:
            Xb_tr, Xb_va, Xb_q = b_tr.blocks[bname], b_va.blocks[bname], b_q.blocks[bname]
            if Xb_tr.shape[1] == 0:
                continue
            if manual_prot is not None:
                views[f"blk_{bname}"] = (
                    np.hstack([manual_prot[0], Xb_tr]),
                    np.hstack([manual_prot[1], Xb_va]),
                    np.hstack([manual_prot[2], Xb_q]),
                    n_prot,
                )
            else:
                views[f"blk_{bname}"] = (Xb_tr, Xb_va, Xb_q, 0)

        if "longitudinal_ts" in b_tr.blocks and b_tr.blocks["longitudinal_ts"].shape[1] > 0:
            Xts_tr, Xts_va, Xts_q = (
                b_tr.blocks["longitudinal_ts"],
                b_va.blocks["longitudinal_ts"],
                b_q.blocks["longitudinal_ts"],
            )
            sc_ts = np.maximum(score_fn(Xts_tr), h_score(Xts_tr))
            idx_ts = _select_top_k_cols(sc_ts, min(20, Xts_tr.shape[1]))
            if manual_prot is not None:
                views["struct_ts_screened"] = (
                    np.hstack([manual_prot[0], Xts_tr[:, idx_ts]]),
                    np.hstack([manual_prot[1], Xts_va[:, idx_ts]]),
                    np.hstack([manual_prot[2], Xts_q[:, idx_ts]]),
                    n_prot,
                )
            else:
                views["struct_ts_screened"] = (Xts_tr[:, idx_ts], Xts_va[:, idx_ts], Xts_q[:, idx_ts], 0)
            nl_views.append("struct_ts_screened")

        Xh_tr = _concat_blocks(b_tr, hist_blocks)
        Xh_va = _concat_blocks(b_va, hist_blocks)
        Xh_q = _concat_blocks(b_q, hist_blocks)
        if Xh_tr.shape[1] > 0:
            sc_h = np.maximum(score_fn(Xh_tr), h_score(Xh_tr))
            k_h = min(20 if manual_prot is not None else max_screen_k, Xh_tr.shape[1])
            idx_h = _select_top_k_cols(sc_h, k_h)
            if manual_prot is not None:
                views["mm_top_screened"] = (
                    np.hstack([manual_prot[0], Xh_tr[:, idx_h]]),
                    np.hstack([manual_prot[1], Xh_va[:, idx_h]]),
                    np.hstack([manual_prot[2], Xh_q[:, idx_h]]),
                    n_prot,
                )
                nl_views.append("mm_top_screened")
            else:
                views["hist_screened"] = (Xh_tr[:, idx_h], Xh_va[:, idx_h], Xh_q[:, idx_h], 0)
                nl_views.append("hist_screened")

        if "blk_text_svd" in views and len(nl_views) < 2:
            nl_views.append("blk_text_svd")

    if not views:
        Xall_tr, Xall_va, Xall_q = _concat_blocks(b_tr), _concat_blocks(b_va), _concat_blocks(b_q)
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
# 4. Exact Lemma 4.3 Multi-Block FWL Ridge/Logistic & Differential-Penalty Models
# ---------------------------------------------------------------------------


def _fit_ridge_loocv_single(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    lam_grid: np.ndarray | None = None,
    allow_null: bool = True,
) -> tuple[float, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Exact weighted LOO-CV Ridge with unpenalized intercept and optional null."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    x_mean = (w @ X) / w_sum if p > 0 else np.empty(0, dtype=np.float64)
    y_mean = float((w @ y) / w_sum)
    sw = np.sqrt(w)
    yc = (y - y_mean) * sw
    h0 = w / w_sum

    null_resid = yc / np.maximum(1.0 - h0, 1e-6)
    null_loo = float(np.sum(null_resid**2) / w_sum)
    if p == 0 or n <= 2:
        return y_mean, np.zeros(p, dtype=np.float64), float("inf"), null_loo, np.zeros(n), np.zeros(n)

    Xc = (X - x_mean[None, :]) * sw[:, None]
    scale = max(w_sum / max(n, 1), 1e-6)
    if lam_grid is None:
        lam_grid = np.geomspace(1e-2, 1e5, 21) * scale

    best_loo = null_loo if allow_null else float("inf")
    best_lam = float("inf") if allow_null else float(lam_grid[-1])
    best_h = np.zeros(n, dtype=np.float64)
    best_yhat = np.zeros(n, dtype=np.float64)

    if n <= p:
        K = Xc @ Xc.T
        evals, U = np.linalg.eigh(K)
        evals = np.maximum(evals, 0.0)
        uty = U.T @ yc
        U2 = U**2
        for lam in lam_grid:
            filt = evals / (evals + lam)
            h_f = U2 @ filt
            h_tot = np.clip(h0 + h_f, 0.0, 1.0 - 1e-6)
            yhat = U @ (filt * uty)
            loo = float(np.sum(((yc - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
                best_h = h_f
                best_yhat = yhat
        coef = Xc.T @ (U @ (uty / (evals + best_lam))) if np.isfinite(best_lam) else np.zeros(p, dtype=np.float64)
    else:
        G = Xc.T @ Xc
        evals, V = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        XV = Xc @ V
        xty = XV.T @ yc
        XV2 = XV**2
        for lam in lam_grid:
            inv_d = 1.0 / (evals + lam)
            h_f = XV2 @ inv_d
            h_tot = np.clip(h0 + h_f, 0.0, 1.0 - 1e-6)
            yhat = XV @ (xty * inv_d)
            loo = float(np.sum(((yc - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
            if loo < best_loo:
                best_loo = loo
                best_lam = float(lam)
                best_h = h_f
                best_yhat = yhat
        coef = V @ (xty / (evals + best_lam)) if np.isfinite(best_lam) else np.zeros(p, dtype=np.float64)

    intercept = float(y_mean - np.dot(x_mean, coef))
    return intercept, coef, best_lam, best_loo, best_h, best_yhat


def _fit_diff_block_ridge_loocv(
    X: np.ndarray,
    y: np.ndarray,
    n_prot: int,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Exact Lemma 4.3 2-block FWL differential-shrinkage ridge protecting first n_prot cols."""
    n, p = X.shape
    if n_prot <= 0 or n_prot >= p:
        b0, w, _, _, _, _ = _fit_ridge_loocv_single(X, y, sample_weight=sample_weight, allow_null=False)
        return b0, w
    bf = _BlockBundle(
        blocks={"manual": X[:, :n_prot], "hist": X[:, n_prot:]},
        feature_names={"manual": [], "hist": []},
        block_order=("manual", "hist"),
    )
    m = _fit_block_fwl_ridge(bf, y, sample_weight=sample_weight, allow_null_primary=False)
    # Collapse FWL projection into direct linear weights on [Z, H] for fast prediction
    c_z = m.coefs[0].copy()
    c_h = m.coefs[1].copy()
    if m.primary_fwl and m.fwl_projs[1] is not None and np.isfinite(m.lambdas[1]):
        c_z = c_z - m.fwl_projs[1] @ c_h
    coef = np.concatenate([c_z, c_h])
    means = np.concatenate([m.block_means[0], m.block_means[1]])
    b0 = float(m.intercept - np.dot(means, coef))
    return b0, coef


@dataclass
class BlockFWLRidgeModel:
    """Fitted Multi-Block FWL Ridge model with separate block penalties."""

    block_order: tuple[str, ...]
    intercept: float
    block_means: list[np.ndarray]
    fwl_projs: list[np.ndarray | None]
    coefs: list[np.ndarray]
    lambdas: list[float]
    loo_mse: float
    primary_fwl: bool

    def predict(self, bf: _BlockBundle) -> np.ndarray:
        n = bf.blocks[self.block_order[0]].shape[0]
        pred = np.full(n, self.intercept, dtype=np.float64)
        B0_c: np.ndarray | None = None
        for m, key in enumerate(self.block_order):
            Bm_c = bf.blocks[key] - self.block_means[m][None, :]
            if m == 0:
                B0_c = Bm_c
            elif self.primary_fwl and self.fwl_projs[m] is not None and B0_c is not None:
                Bm_c = Bm_c - B0_c @ self.fwl_projs[m]
            if np.isfinite(self.lambdas[m]) and self.coefs[m].size > 0:
                pred = pred + Bm_c @ self.coefs[m]
        return pred


def _eval_multiblock_extra_loo(
    B_list: list[np.ndarray],
    lambdas: list[float],
    r1: np.ndarray,
    h_base: np.ndarray,
    w_sum: float,
    K_cache: list[np.ndarray | None],
) -> tuple[float, list[np.ndarray]]:
    """Exact Lemma 4.3 joint-hat LOO-CV MSE (primal P <= n and dual P > n)."""
    n = len(r1)
    active = [m for m, lam in enumerate(lambdas) if np.isfinite(lam) and B_list[m].shape[1] > 0]
    if not active:
        resid = r1 / np.maximum(1.0 - h_base, 1e-6)
        return float(np.sum(resid**2) / w_sum), [np.zeros(B.shape[1], dtype=np.float64) for B in B_list]

    p_act = sum(B_list[m].shape[1] for m in active)
    coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_list]

    if p_act <= n:
        Xs = np.hstack([B_list[m] / np.sqrt(lambdas[m]) for m in active])
        G = Xs.T @ Xs
        G[np.diag_indices_from(G)] += 1.0
        try:
            L, _ = cho_factor(G, lower=True, check_finite=False)
            Z = solve_triangular(L, Xs.T, lower=True, check_finite=False)
            zr = Z @ r1
            yhat = Z.T @ zr
            h_ext = np.sum(Z * Z, axis=0)
            beta_s = solve_triangular(L.T, zr, lower=False, check_finite=False)
        except np.linalg.LinAlgError:
            evals, V = np.linalg.eigh(G)
            evals = np.maximum(evals, 1e-10)
            XV = Xs @ V
            inv_d = 1.0 / evals
            xtr = XV.T @ r1
            yhat = XV @ (xtr * inv_d)
            h_ext = (XV * XV) @ inv_d
            beta_s = V @ (xtr * inv_d)
        h_tot = np.clip(h_base + h_ext, 0.0, 1.0 - 1e-6)
        loo = float(np.sum(((r1 - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
        pos = 0
        for m in active:
            pm = B_list[m].shape[1]
            coefs[m] = beta_s[pos : pos + pm] / np.sqrt(lambdas[m])
            pos += pm
        return loo, coefs

    A = np.eye(n, dtype=np.float64)
    for m in active:
        Km = K_cache[m]
        if Km is None:
            Km = B_list[m] @ B_list[m].T
            K_cache[m] = Km
        A += Km / lambdas[m]
    try:
        L, _ = cho_factor(A, lower=True, check_finite=False)
        alpha = cho_solve((L, True), r1, check_finite=False)
        Linv = solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
        ainv_diag = np.sum(Linv * Linv, axis=0)
    except np.linalg.LinAlgError:
        evals, U = np.linalg.eigh(A)
        evals = np.maximum(evals, 1e-10)
        inv_d = 1.0 / evals
        alpha = U @ (inv_d * (U.T @ r1))
        ainv_diag = (U * U) @ inv_d
    denom = np.maximum(ainv_diag - h_base, 1e-6)
    loo = float(np.sum((alpha / denom) ** 2) / w_sum)
    for m in active:
        coefs[m] = (B_list[m].T @ alpha) / lambdas[m]
    return loo, coefs


def _fit_block_fwl_ridge(
    bf: _BlockBundle,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    allow_null_primary: bool = True,
    extra_block_improve_tol: float = 1e-3,
) -> BlockFWLRidgeModel:
    """Exact Multi-Block FWL Ridge with Lemma 4.3 joint-hat LOO-CV."""
    order = bf.block_order
    B0_raw = bf.blocks[order[0]]
    n = B0_raw.shape[0]
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    sw = np.sqrt(w)
    y_mean = float((w @ y) / w_sum)
    yc = (y - y_mean) * sw
    h0 = w / w_sum
    scale = max(w_sum / max(n, 1), 1e-6)

    block_means: list[np.ndarray] = []
    B_weighted: list[np.ndarray] = []
    for key in order:
        Bm = bf.blocks[key]
        mu_m = (w @ Bm) / w_sum
        block_means.append(mu_m)
        B_weighted.append((Bm - mu_m[None, :]) * sw[:, None])

    has_protected_primary = order[0] in ("manual", "base")
    if len(order) > 1 and not has_protected_primary:
        null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / w_sum)
        n_blk = len(B_weighted)
        blk_lams = [float("inf")] * n_blk
        K_cache_sym: list[np.ndarray | None] = [None] * n_blk
        best_loo = null_loo
        best_coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_weighted]
        lam_grid_sym = np.geomspace(0.15, 1e5, 9) * scale
        standalone: list[tuple[float, int, float, np.ndarray]] = []
        for m in range(n_blk):
            Bm = B_weighted[m]
            if Bm.shape[1] == 0:
                continue
            bm_loo = null_loo if allow_null_primary else float("inf")
            bm_lam = float("inf")
            bm_coef = np.zeros(Bm.shape[1], dtype=np.float64)
            if n <= Bm.shape[1]:
                Km = Bm @ Bm.T
                K_cache_sym[m] = Km
                evals, U = np.linalg.eigh(Km)
                evals = np.maximum(evals, 0.0)
                uty = U.T @ yc
                U2 = U**2
                for lam in lam_grid_sym:
                    filt = evals / (evals + lam)
                    h_tot = np.clip(h0 + U2 @ filt, 0.0, 1.0 - 1e-6)
                    yhat = U @ (filt * uty)
                    loo = float(np.sum(((yc - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
                    req = 1.0 - extra_block_improve_tol if (allow_null_primary and not np.isfinite(bm_lam)) else 1.0
                    if loo < bm_loo * req:
                        bm_loo = loo
                        bm_lam = float(lam)
                if np.isfinite(bm_lam):
                    bm_coef = Bm.T @ (U @ (uty / (evals + bm_lam)))
            else:
                Gm = Bm.T @ Bm
                evals, V = np.linalg.eigh(Gm)
                evals = np.maximum(evals, 0.0)
                BV = Bm @ V
                bty = BV.T @ yc
                BV2 = BV**2
                for lam in lam_grid_sym:
                    inv_d = 1.0 / (evals + lam)
                    h_tot = np.clip(h0 + BV2 @ inv_d, 0.0, 1.0 - 1e-6)
                    yhat = BV @ (bty * inv_d)
                    loo = float(np.sum(((yc - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
                    req = 1.0 - extra_block_improve_tol if (allow_null_primary and not np.isfinite(bm_lam)) else 1.0
                    if loo < bm_loo * req:
                        bm_loo = loo
                        bm_lam = float(lam)
                if np.isfinite(bm_lam):
                    bm_coef = V @ (bty / (evals + bm_lam))
            if np.isfinite(bm_lam):
                standalone.append((bm_loo, m, bm_lam, bm_coef))
        if standalone:
            standalone.sort(key=lambda item: item[0])
            b_loo, b_m, b_lam, b_coef = standalone[0]
            blk_lams[b_m] = b_lam
            best_loo = b_loo
            best_coefs[b_m] = b_coef
            if len(standalone) >= 2:
                helpful = [item[1] for item in standalone if item[0] < null_loo * (1.0 - extra_block_improve_tol)]
                if b_m not in helpful:
                    helpful = [b_m] + helpful
                helpful = helpful[:3]
                lam_grid_j = np.geomspace(0.25, 2e4, 5) * scale
                for m in helpful:
                    if m == b_m:
                        continue
                    cur_lam = blk_lams[m]
                    cand_lams = [float("inf")] + [float(x) for x in lam_grid_j]
                    best_m_loo = best_loo
                    best_m_lam = cur_lam
                    best_m_all = best_coefs
                    for lam in cand_lams:
                        if lam == cur_lam:
                            continue
                        trial = list(blk_lams)
                        trial[m] = lam
                        loo, t_coefs = _eval_multiblock_extra_loo(
                            B_weighted, trial, yc, h0, w_sum, K_cache_sym
                        )
                        req = (
                            1.0 - extra_block_improve_tol
                            if (not np.isfinite(cur_lam) and np.isfinite(lam))
                            else 1.0
                        )
                        if loo < best_m_loo * req:
                            best_m_loo = loo
                            best_m_lam = lam
                            best_m_all = t_coefs
                    if best_m_lam != cur_lam:
                        blk_lams[m] = best_m_lam
                        best_loo = best_m_loo
                        best_coefs = best_m_all
        return BlockFWLRidgeModel(
            block_order=order,
            intercept=y_mean,
            block_means=block_means,
            fwl_projs=[None] * n_blk,
            coefs=best_coefs,
            lambdas=blk_lams,
            loo_mse=best_loo,
            primary_fwl=False,
        )

    _, c0, lam0, loo0, h_f0, yhat0 = _fit_ridge_loocv_single(
        B0_raw, y, sample_weight=w, allow_null=allow_null_primary
    )
    if len(order) == 1:
        return BlockFWLRidgeModel(
            block_order=order,
            intercept=y_mean,
            block_means=block_means,
            fwl_projs=[None],
            coefs=[c0],
            lambdas=[lam0],
            loo_mse=loo0,
            primary_fwl=False,
        )

    B0_w = B_weighted[0]
    p0 = B0_w.shape[1]
    use_fwl = 0 < p0 <= int(0.4 * n)
    fwl_projs: list[np.ndarray | None] = [None]
    B_extra: list[np.ndarray] = []
    if use_fwl:
        G0 = B0_w.T @ B0_w
        G0[np.diag_indices_from(G0)] += 1e-7 * max(float(np.trace(G0)) / max(p0, 1), 1.0)
        try:
            cf0 = cho_factor(G0, lower=True, check_finite=False)
            for m in range(1, len(order)):
                Cm = cho_solve(cf0, B0_w.T @ B_weighted[m], check_finite=False)
                fwl_projs.append(Cm)
                B_extra.append(B_weighted[m] - B0_w @ Cm)
        except np.linalg.LinAlgError:
            use_fwl = False
            fwl_projs = [None] * len(order)
            B_extra = list(B_weighted[1:])
    else:
        fwl_projs = [None] * len(order)
        B_extra = list(B_weighted[1:])

    r1 = yc - yhat0
    h_base = h0 + h_f0
    n_ext = len(B_extra)
    ext_lams = [float("inf")] * n_ext
    K_cache: list[np.ndarray | None] = [None] * n_ext
    best_loo = loo0
    best_ext_coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_extra]

    lam_grid_ext = np.geomspace(0.15, 1e5, 9) * scale
    standalone_best: list[tuple[float, int, float, np.ndarray]] = []
    for m in range(n_ext):
        Bm = B_extra[m]
        if Bm.shape[1] == 0:
            continue
        best_m_loo = loo0
        best_m_lam = float("inf")
        best_m_coef = np.zeros(Bm.shape[1], dtype=np.float64)
        if n <= Bm.shape[1]:
            Km = Bm @ Bm.T
            K_cache[m] = Km
            evals, U = np.linalg.eigh(Km)
            evals = np.maximum(evals, 0.0)
            utr = U.T @ r1
            U2 = U**2
            for lam in lam_grid_ext:
                filt = evals / (evals + lam)
                h_tot = np.clip(h_base + U2 @ filt, 0.0, 1.0 - 1e-6)
                yhat = U @ (filt * utr)
                loo = float(np.sum(((r1 - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
                req = 1.0 - extra_block_improve_tol if not np.isfinite(best_m_lam) else 1.0
                if loo < best_m_loo * req:
                    best_m_loo = loo
                    best_m_lam = float(lam)
            if np.isfinite(best_m_lam):
                best_m_coef = Bm.T @ (U @ (utr / (evals + best_m_lam)))
        else:
            Gm = Bm.T @ Bm
            evals, V = np.linalg.eigh(Gm)
            evals = np.maximum(evals, 0.0)
            BV = Bm @ V
            btr = BV.T @ r1
            BV2 = BV**2
            for lam in lam_grid_ext:
                inv_d = 1.0 / (evals + lam)
                h_tot = np.clip(h_base + BV2 @ inv_d, 0.0, 1.0 - 1e-6)
                yhat = BV @ (btr * inv_d)
                loo = float(np.sum(((r1 - yhat) / (1.0 - h_tot)) ** 2) / w_sum)
                req = 1.0 - extra_block_improve_tol if not np.isfinite(best_m_lam) else 1.0
                if loo < best_m_loo * req:
                    best_m_loo = loo
                    best_m_lam = float(lam)
            if np.isfinite(best_m_lam):
                best_m_coef = V @ (btr / (evals + best_m_lam))
        if np.isfinite(best_m_lam):
            standalone_best.append((best_m_loo, m, best_m_lam, best_m_coef))

    if standalone_best:
        standalone_best.sort(key=lambda item: item[0])
        b_loo, b_m, b_lam, b_coef = standalone_best[0]
        ext_lams[b_m] = b_lam
        best_loo = b_loo
        best_ext_coefs[b_m] = b_coef
        if len(standalone_best) >= 2:
            helpful = [item[1] for item in standalone_best[:3]]
            lam_grid_joint = np.geomspace(0.25, 2e4, 5) * scale
            for m in helpful:
                if m == b_m:
                    continue
                cur_lam = ext_lams[m]
                cand_lams = [float("inf")] + [float(x) for x in lam_grid_joint]
                best_m_loo = best_loo
                best_m_lam = cur_lam
                best_m_all = best_ext_coefs
                for lam in cand_lams:
                    if lam == cur_lam:
                        continue
                    trial = list(ext_lams)
                    trial[m] = lam
                    loo, t_coefs = _eval_multiblock_extra_loo(
                        B_extra, trial, r1, h_base, w_sum, K_cache
                    )
                    req = (
                        1.0 - extra_block_improve_tol
                        if (not np.isfinite(cur_lam) and np.isfinite(lam))
                        else 1.0
                    )
                    if loo < best_m_loo * req:
                        best_m_loo = loo
                        best_m_lam = lam
                        best_m_all = t_coefs
                if best_m_lam != cur_lam:
                    ext_lams[m] = best_m_lam
                    best_loo = best_m_loo
                    best_ext_coefs = best_m_all

    if not use_fwl and any(np.isfinite(x) for x in ext_lams):
        all_lams = [lam0] + ext_lams
        _, all_coefs = _eval_multiblock_extra_loo(
            B_weighted, all_lams, yc, h0, w_sum, [None] * len(B_weighted)
        )
        c0 = all_coefs[0]
        best_ext_coefs = all_coefs[1:]

    return BlockFWLRidgeModel(
        block_order=order,
        intercept=y_mean,
        block_means=block_means,
        fwl_projs=fwl_projs,
        coefs=[c0] + best_ext_coefs,
        lambdas=[lam0] + ext_lams,
        loo_mse=best_loo,
        primary_fwl=use_fwl,
    )


def _fit_penalized_logistic_newton(
    X: np.ndarray,
    y: np.ndarray,
    pen_vec: np.ndarray | float,
    max_iter: int = 18,
    init_beta: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """L2-penalized logistic regression with per-feature penalty & unpenalized intercept."""
    n, p = X.shape
    y = np.asarray(y, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y)) < 1e-12:
        return b0, np.zeros(p, dtype=np.float64)

    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    beta = init_beta.copy() if (init_beta is not None and init_beta.shape == (p + 1,)) else np.zeros(p + 1)
    if init_beta is None:
        beta[0] = b0
    pen = np.empty(p + 1, dtype=np.float64)
    pen[0] = 1e-8
    pen[1:] = float(pen_vec) if np.isscalar(pen_vec) else np.asarray(pen_vec, dtype=np.float64)

    def obj_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Xa @ b, -30.0, 30.0)
        mu = expit(eta)
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(pen * (b**2)))
        grad = Xa.T @ (mu - y) + pen * b
        return loss, grad

    if p > 64:
        # Exact diagonal preconditioning: beta_tilde_j = sqrt(pen_j) * beta_j => uniform L2 penalty 1.0.
        # Solved in compiled Cython/BLAS L-BFGS (~6x faster than Python scipy callback on wide blocks!).
        inv_sqrt = 1.0 / np.sqrt(np.maximum(pen[1:], 1e-8))
        Xs = X * inv_sqrt[None, :]
        y_int = (y > 0.5).astype(np.int64)
        if np.unique(y_int).size < 2:
            return b0, np.zeros(p, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(
                penalty="l2",
                C=1.0,
                fit_intercept=True,
                solver="lbfgs",
                max_iter=max(120, int(max_iter) * 5),
                tol=1e-5 if max_iter <= 22 else 1e-6,
            )
            clf.fit(Xs, y_int)
        return float(clf.intercept_[0]), (np.asarray(clf.coef_[0], dtype=np.float64) * inv_sqrt).copy()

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
            cf = cho_factor(H, lower=True, check_finite=False)
            step = cho_solve(cf, grad, check_finite=False)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        step_size = 1.0
        dec = float(np.dot(grad, step))
        if dec <= 0.0:
            break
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
    pen_ratio: np.ndarray | None = None,
    c_grid: tuple[float, ...] = (160.0, 30.0, 6.0, 1.2, 0.3),
) -> tuple[float, np.ndarray, float]:
    """Internal CV L2-logistic regression (exact swap & permutation invariant)."""
    p = X.shape[1]
    if p == 0 or float(np.std(y)) < 1e-12:
        b0, w = _fit_penalized_logistic_newton(X, y, 1.0)
        return b0, w, 1.0
    ratio = np.ones(p, dtype=np.float64) if pen_ratio is None else np.asarray(pen_ratio, dtype=np.float64)
    cv_folds = (folds % 2) if p > 80 else folds
    uniq = np.unique(cv_folds)
    grid_use = c_grid if (p <= 64 or len(c_grid) <= 4) else (c_grid[0], c_grid[1], c_grid[2], c_grid[-1])
    best_ll = float("inf")
    best_c = grid_use[len(grid_use) // 2]
    if len(uniq) >= 2:
        warm: dict[int, np.ndarray | None] = {int(k): None for k in uniq}
        for c in grid_use:
            oof = np.empty(len(y), dtype=np.float64)
            pen = c * ratio
            for k in uniq:
                ki = int(k)
                tr, va = cv_folds != k, cv_folds == k
                b0, w = _fit_penalized_logistic_newton(X[tr], y[tr], pen, max_iter=20, init_beta=warm[ki])
                warm[ki] = np.concatenate(([b0], w))
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_c = c
    b0, w = _fit_penalized_logistic_newton(X, y, best_c * ratio, max_iter=36)
    return b0, w, best_c


def _fit_diff_block_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    n_prot: int,
    *,
    lam_z_hint: float | None = None,
) -> tuple[float, np.ndarray]:
    """Theorem 4.2 differential-shrinkage L2-logistic protecting first n_prot manual cols.

    Scales history columns by ``r = sqrt(lam_z / lam_h)`` so the solver operates on an
    isotropic well-conditioned penalty (fast Cython L-BFGS for wide p > 80, damped Newton
    for p <= 80).
    """
    n, p = X.shape
    y_int = np.asarray(y, dtype=np.int64)
    p_bar = float(np.clip(np.mean(y_int), 1e-4, 1.0 - 1e-4))
    b0_const = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or np.unique(y_int).size < 2:
        return b0_const, np.zeros(p, dtype=np.float64)

    if n_prot <= 0 or n_prot >= p:
        if p > 80:
            cv_folds = folds % 2
            uniq = np.unique(cv_folds)
            wide_lams = (120.0, 15.0, 2.5)
            best_ll = float("inf")
            best_lam = wide_lams[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                if len(uniq) >= 2:
                    for lam in wide_lams:
                        oof = np.empty(n, dtype=np.float64)
                        for k in uniq:
                            tr, va = cv_folds != k, cv_folds == k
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
            return float(clf_f.intercept_[0]), np.asarray(clf_f.coef_[0], dtype=np.float64)
        b0, w, _ = _fit_l2_logistic_cv(X, y, folds)
        return b0, w

    if lam_z_hint is not None:
        lam_z = float(lam_z_hint)
    else:
        _, _, lam_z = _fit_l2_logistic_cv(X[:, :n_prot], y, folds, c_grid=(20.0, 3.0, 0.6))
    cv_folds_r = (folds % 2) if p > 80 else folds
    uniq = np.unique(cv_folds_r)
    ratio_grid = (0.08, 0.55) if p > 80 else (0.05, 0.20, 0.75)
    best_ll = float("inf")
    best_r = ratio_grid[0]

    def _fit_r(X_in: np.ndarray, y_in: np.ndarray, r: float, final: bool = False) -> tuple[float, np.ndarray]:
        Xs = X_in.copy()
        Xs[:, n_prot:] *= r
        if p <= 80:
            b0_s, w_s = _fit_penalized_logistic_newton(Xs, y_in, lam_z, max_iter=28 if final else 16)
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
                tr, va = cv_folds_r != k, cv_folds_r == k
                b0_k, w_k = _fit_r(X[tr], y[tr], r, final=False)
                oof[va] = expit(np.clip(b0_k + X[va] @ w_k, -30.0, 30.0))
            oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_r = r

    return _fit_r(X, y, best_r, final=True)


@dataclass
class BlockFWLLogisticModel:
    """Multi-Block FWL penalized logistic model with Candes-Sur variance-matched penalties."""

    block_order: tuple[str, ...]
    active_blocks: tuple[int, ...]
    block_means: list[np.ndarray]
    fwl_projs: list[np.ndarray | None]
    primary_fwl: bool
    intercept: float
    coef: np.ndarray

    def _design(self, bf: _BlockBundle) -> np.ndarray:
        n = bf.blocks[self.block_order[0]].shape[0]
        if not self.active_blocks:
            return np.zeros((n, 0), dtype=np.float64)
        B0_c = bf.blocks[self.block_order[0]] - self.block_means[0][None, :]
        parts: list[np.ndarray] = []
        for m in self.active_blocks:
            Bm_c = bf.blocks[self.block_order[m]] - self.block_means[m][None, :]
            if m > 0 and self.primary_fwl and self.fwl_projs[m] is not None:
                Bm_c = Bm_c - B0_c @ self.fwl_projs[m]
            parts.append(Bm_c)
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def predict_proba(self, bf: _BlockBundle) -> np.ndarray:
        X = self._design(bf)
        if X.shape[1] == 0:
            p = float(expit(np.clip(self.intercept, -30.0, 30.0)))
            return np.full(X.shape[0], p, dtype=np.float64)
        return np.clip(expit(np.clip(self.intercept + X @ self.coef, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)


def _fit_block_fwl_logistic(
    bf: _BlockBundle,
    y: np.ndarray,
    inner_folds: np.ndarray,
) -> BlockFWLLogisticModel:
    """Select active blocks & Candes-Sur scaled penalties via Block-FWL Ridge, then fit Logistic."""
    ridge_m = _fit_block_fwl_ridge(bf, y, allow_null_primary=False)
    active = tuple(
        m for m, lam in enumerate(ridge_m.lambdas) if np.isfinite(lam) and bf.blocks[bf.block_order[m]].shape[1] > 0
    )
    if not active:
        active = (0,)
    p_bar = float(np.clip(np.mean(y), 0.02, 0.98))
    var_scale = max(p_bar * (1.0 - p_bar), 0.04)
    pen_bases: list[np.ndarray] = []
    B0_c = bf.blocks[bf.block_order[0]] - ridge_m.block_means[0][None, :]
    parts: list[np.ndarray] = []
    for m in active:
        Bm_c = bf.blocks[bf.block_order[m]] - ridge_m.block_means[m][None, :]
        if m > 0 and ridge_m.primary_fwl and ridge_m.fwl_projs[m] is not None:
            Bm_c = Bm_c - B0_c @ ridge_m.fwl_projs[m]
        parts.append(Bm_c)
        lam_m = ridge_m.lambdas[m]
        base_m = float(np.clip(var_scale * lam_m, 0.1, 1e6)) if np.isfinite(lam_m) else 1e5
        pen_bases.append(np.full(Bm_c.shape[1], base_m, dtype=np.float64))
    X_des = np.hstack(parts) if len(parts) > 1 else parts[0]
    pen_base = np.concatenate(pen_bases) if len(pen_bases) > 1 else pen_bases[0]
    c_grid_use = (10.0, 2.5, 0.65) if X_des.shape[1] > 120 else (12.0, 3.5, 1.1, 0.35)
    b0, w, _ = _fit_l2_logistic_cv(X_des, y, inner_folds, pen_ratio=pen_base, c_grid=c_grid_use)
    return BlockFWLLogisticModel(
        block_order=bf.block_order,
        active_blocks=active,
        block_means=ridge_m.block_means,
        fwl_projs=ridge_m.fwl_projs,
        primary_fwl=ridge_m.primary_fwl,
        intercept=b0,
        coef=w,
    )


# ---------------------------------------------------------------------------
# 5. Sparse, Screened, Spline+Interaction, Kernel, & Tree Base Learners
# ---------------------------------------------------------------------------


def _fit_l1_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    c_grid: tuple[float, ...] = (0.05, 0.22, 1.00),
) -> tuple[float, np.ndarray]:
    """Deterministic sparse L1-logistic (liblinear, tight tolerance)."""
    n, p = X.shape
    y_int = np.asarray(y, dtype=np.int64)
    p_bar = float(np.clip(np.mean(y_int), 1e-4, 1.0 - 1e-4))
    b0_const = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or n < 15 or np.unique(y_int).size < 2:
        return b0_const, np.zeros(p, dtype=np.float64)

    # Canonical column permutation so coordinate descent is exact perm-invariant
    keys = _canonical_col_keys(X)
    perm = np.asarray(sorted(range(p), key=lambda j: keys[j]), dtype=np.int64)
    Xc = X[:, perm]
    c_use = (0.08, 0.40) if p > 100 else c_grid
    uniq = np.unique(folds)
    best_ll = float("inf")
    best_c = c_use[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if len(uniq) >= 2:
            for c_val in c_use:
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
                    clf.fit(Xc[tr], y_int[tr])
                    oof[va] = clf.predict_proba(Xc[va])[:, 1]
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
        clf_f.fit(Xc, y_int)
    w_out = np.zeros(p, dtype=np.float64)
    w_out[perm] = np.asarray(clf_f.coef_[0], dtype=np.float64)
    return float(clf_f.intercept_[0]), w_out


def _fit_screened_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    k_grid: tuple[int, ...] = (10, 24, 48),
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fold-local screened L2-Logistic (selects top-K strictly inside inner CV)."""
    n, p = X.shape
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    b0_null = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y)) < 1e-12:
        return np.empty(0, dtype=np.int64), b0_null, np.empty(0, dtype=np.float64)

    ks = tuple(sorted({min(k, p) for k in k_grid}))
    if len(ks) == 1 and ks[0] == p:
        b0, w, _ = _fit_l2_logistic_cv(X, y, inner_folds)
        return np.arange(p, dtype=np.int64), b0, w

    uniq = np.unique(inner_folds)
    best_ll = float("inf")
    best_k = ks[0]
    if len(uniq) >= 2:
        fold_ranks: dict[int, np.ndarray] = {}
        for k in uniq:
            tr = inner_folds != k
            sc = _univariate_t_scores(X[tr], y[tr])
            fold_ranks[int(k)] = np.argsort(-np.round(sc, 8), kind="mergesort")
        for topk in ks:
            oof = np.empty(n, dtype=np.float64)
            for k in uniq:
                tr, va = inner_folds != k, inner_folds == k
                sel = fold_ranks[int(k)][:topk]
                b0, w = _fit_penalized_logistic_newton(X[tr][:, sel], y[tr], 5.0)
                oof[va] = expit(np.clip(b0 + X[va][:, sel] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, _EPS, 1.0 - _EPS)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_k = topk
    sc_full = _univariate_t_scores(X, y)
    sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:best_k]
    b0, w, _ = _fit_l2_logistic_cv(X[:, sel_full], y, inner_folds, c_grid=(30.0, 6.0, 1.2, 0.25))
    return sel_full, b0, w


def _fit_weighted_elasticnet_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l1_ratio: float = 0.75,
) -> tuple[float, np.ndarray]:
    """Warm-started convex weighted ElasticNet via inner CV (inner-screened if p > 200)."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    y_mean = float((w @ y) / w_sum)
    if p == 0 or n < 12 or float(np.std(y)) < 1e-12:
        return y_mean, np.zeros(p, dtype=np.float64)

    uniq = np.unique(inner_folds)
    if p > 200 and len(uniq) >= 2:
        fold_sels: dict[int, np.ndarray] = {}
        corr_max = 0.0
        for k in uniq:
            tr = inner_folds != k
            sc_k = _univariate_t_scores(X[tr], y[tr], sample_weight=w[tr])
            sel_k = np.argsort(-np.round(sc_k, 8), kind="mergesort")[:128]
            fold_sels[int(k)] = sel_k
            Xtk = X[tr][:, sel_k]
            wtk = w[tr]
            ws_k = float(np.sum(wtk))
            xmk = (wtk @ Xtk) / ws_k
            ymk = float((wtk @ y[tr]) / ws_k)
            cm = float(np.max(np.abs((Xtk - xmk[None, :]).T @ (wtk * (y[tr] - ymk))))) / max(ws_k * l1_ratio, 1e-12)
            corr_max = max(corr_max, cm)
        if corr_max < 1e-10:
            return y_mean, np.zeros(p, dtype=np.float64)
        alpha_grid = corr_max * np.geomspace(0.75, 0.03, 5)
        best_loss = float(np.sum(w * ((y - y_mean) ** 2)) / w_sum)
        best_alpha = float("inf")
        fold_models = {
            int(k): ElasticNet(alpha=float(alpha_grid[0]), l1_ratio=l1_ratio, max_iter=600, tol=1e-5, warm_start=True)
            for k in uniq
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for alpha in alpha_grid:
                oof = np.empty(n, dtype=np.float64)
                for k in uniq:
                    tr, va = inner_folds != k, inner_folds == k
                    sel_k = fold_sels[int(k)]
                    en = fold_models[int(k)]
                    en.alpha = float(alpha)
                    en.fit(X[tr][:, sel_k], y[tr], sample_weight=w[tr])
                    oof[va] = en.predict(X[va][:, sel_k])
                loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
                if loss < best_loss:
                    best_loss = loss
                    best_alpha = float(alpha)
            if not np.isfinite(best_alpha):
                return y_mean, np.zeros(p, dtype=np.float64)
            sc_full = _univariate_t_scores(X, y, sample_weight=w)
            sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:128]
            en_f = ElasticNet(alpha=best_alpha, l1_ratio=l1_ratio, max_iter=1200, tol=1e-6)
            en_f.fit(X[:, sel_full], y, sample_weight=w)
        w_full = np.zeros(p, dtype=np.float64)
        w_full[sel_full] = np.asarray(en_f.coef_, dtype=np.float64)
        return float(en_f.intercept_), w_full

    xm = (w @ X) / w_sum
    corr_max = float(np.max(np.abs((X - xm[None, :]).T @ (w * (y - y_mean))))) / max(w_sum * l1_ratio, 1e-12)
    if corr_max < 1e-10:
        return y_mean, np.zeros(p, dtype=np.float64)
    alpha_grid = corr_max * np.geomspace(0.75, 0.025, 5)
    best_loss = float(np.sum(w * ((y - y_mean) ** 2)) / w_sum)
    best_alpha = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(uniq) >= 2:
            fold_models = {
                int(k): ElasticNet(alpha=float(alpha_grid[0]), l1_ratio=l1_ratio, max_iter=600, tol=1e-5, warm_start=True)
                for k in uniq
            }
            for alpha in alpha_grid:
                oof = np.empty(n, dtype=np.float64)
                for k in uniq:
                    tr, va = inner_folds != k, inner_folds == k
                    en = fold_models[int(k)]
                    en.alpha = float(alpha)
                    en.fit(X[tr], y[tr], sample_weight=w[tr])
                    oof[va] = en.predict(X[va])
                loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
                if loss < best_loss:
                    best_loss = loss
                    best_alpha = float(alpha)
        else:
            best_alpha = float(alpha_grid[2])
        if not np.isfinite(best_alpha):
            return y_mean, np.zeros(p, dtype=np.float64)
        en_f = ElasticNet(alpha=best_alpha, l1_ratio=l1_ratio, max_iter=1500, tol=1e-6)
        en_f.fit(X, y, sample_weight=w)
    return float(en_f.intercept_), np.asarray(en_f.coef_, dtype=np.float64)


def _solve_simplex_weights_mse(
    P: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1e-5,
) -> np.ndarray:
    """Convex simplex weights w >= 0, sum(w) = 1 minimizing weighted MSE."""
    n, k = P.shape
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    w_obs = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    sw = np.sqrt(w_obs / max(float(np.sum(w_obs)), 1e-12))
    Pw = P * sw[:, None]
    yw = y * sw

    def obj_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        diff = Pw @ weights - yw
        loss = 0.5 * float(np.dot(diff, diff)) + 0.5 * l2_reg * float(np.dot(weights, weights))
        grad = Pw.T @ diff + l2_reg * weights
        return loss, grad

    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    w_hat = np.clip(res.x if res.success else w0, 0.0, 1.0)
    s = float(np.sum(w_hat))
    return w_hat / s if s > 1e-12 else w0


def _solve_simplex_weights_logloss(
    P: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Convex simplex weights w >= 0, sum(w) = 1 minimizing binary log-loss."""
    n, k = P.shape
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    Pc = np.clip(P, _EPS, 1.0 - _EPS)
    y = np.asarray(y, dtype=np.float64)

    def obj_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(Pc @ weights, _EPS, 1.0 - _EPS)
        loss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))
        loss += 0.5 * l2_reg * float(np.dot(weights, weights))
        d_p = -(y / p - (1.0 - y) / (1.0 - p)) / n
        grad = Pc.T @ d_p + l2_reg * weights
        return loss, grad

    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    w_hat = np.clip(res.x if res.success else w0, 0.0, 1.0)
    s = float(np.sum(w_hat))
    return w_hat / s if s > 1e-12 else w0


def _nested_stack_predictions(
    oof_mat: np.ndarray,
    q_mat: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    is_binary: bool,
    fit_mask: np.ndarray | None = None,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly nested K-fold simplex stacking (zero fold-k weight leakage)."""
    n = len(y)
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    uniq = np.unique(folds)
    stacked_oof = np.empty(n, dtype=np.float64)
    for k in uniq:
        tr = mask & (folds != k)
        va = folds == k
        if int(np.sum(tr)) < 10:
            w_k = np.full(oof_mat.shape[1], 1.0 / oof_mat.shape[1], dtype=np.float64)
        elif is_binary:
            w_k = _solve_simplex_weights_logloss(oof_mat[tr], y[tr], l2_reg=l2_reg)
        else:
            w_k = _solve_simplex_weights_mse(oof_mat[tr], y[tr], l2_reg=l2_reg)
        stacked_oof[va] = oof_mat[va] @ w_k

    if int(np.sum(mask)) < 10:
        w_full = np.full(oof_mat.shape[1], 1.0 / oof_mat.shape[1], dtype=np.float64)
    elif is_binary:
        w_full = _solve_simplex_weights_logloss(oof_mat[mask], y[mask], l2_reg=l2_reg)
    else:
        w_full = _solve_simplex_weights_mse(oof_mat[mask], y[mask], l2_reg=l2_reg)
    stacked_q = q_mat @ w_full
    if is_binary:
        stacked_oof = np.clip(stacked_oof, 1e-5, 1.0 - 1e-5)
        stacked_q = np.clip(stacked_q, 1e-5, 1.0 - 1e-5)
    return stacked_oof, stacked_q, w_full


def _fit_smooth_screened_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    k_grid: tuple[int, ...] = (2, 5, 12, 24),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Smooth inner-CV screened weighted Ridge (NO discontinuous k=0 cliff)."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    y_mean = float((w @ y) / w_sum)
    if p == 0 or float(np.std(y)) < 1e-12:
        return np.empty(0, dtype=np.int64), y_mean, np.empty(0, dtype=np.float64), np.full(n, y_mean)

    ks = sorted({min(k, p) for k in k_grid if k > 0})
    uniq = np.unique(inner_folds)
    if len(uniq) < 2:
        b0, coef, _, _, _, _ = _fit_ridge_loocv_single(X, y, sample_weight=w, allow_null=False)
        return np.arange(p, dtype=np.int64), b0, coef, b0 + X @ coef

    fold_ranks: dict[int, np.ndarray] = {}
    for ik in uniq:
        itr = inner_folds != ik
        sc = _univariate_t_scores(X[itr], y[itr], sample_weight=w[itr])
        fold_ranks[int(ik)] = np.argsort(-np.round(sc, 8), kind="mergesort")

    best_loss = float("inf")
    best_k = ks[0]
    best_oof = np.full(n, y_mean, dtype=np.float64)
    for topk in ks:
        oof = np.empty(n, dtype=np.float64)
        for ik in uniq:
            itr, iva = inner_folds != ik, inner_folds == ik
            sel = fold_ranks[int(ik)][:topk]
            b0_i, c_i, _, _, _, _ = _fit_ridge_loocv_single(
                X[itr][:, sel], y[itr], sample_weight=w[itr], allow_null=False
            )
            oof[iva] = b0_i + X[iva][:, sel] @ c_i
        loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
        if loss < best_loss:
            best_loss = loss
            best_k = topk
            best_oof = oof

    sc_full = _univariate_t_scores(X, y, sample_weight=w)
    sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:best_k]
    b0_f, c_f, _, _, _, _ = _fit_ridge_loocv_single(
        X[:, sel_full], y, sample_weight=w, allow_null=False
    )
    return sel_full, b0_f, c_f, best_oof


def _fit_block_screened_ridge_smooth(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    y_tr: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block-aware smooth inner-CV screened Ridge + honest inner-OOF convex block stacking."""
    n_tr = len(y_tr)
    n_va = bf_va.blocks[bf_va.block_order[0]].shape[0]
    n_q = bf_q.blocks[bf_q.block_order[0]].shape[0]
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_mean = float((w @ y_tr) / np.sum(w))
    uniq = np.unique(inner_folds)

    oof_list: list[np.ndarray] = []
    tr_list: list[np.ndarray] = []
    va_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []

    for bk in bf_tr.block_order:
        Xb_tr = bf_tr.blocks[bk]
        if Xb_tr.shape[1] == 0:
            continue
        Xb_va, Xb_q = bf_va.blocks[bk], bf_q.blocks[bk]
        if Xb_tr.shape[1] <= 16:
            oof_b = np.empty(n_tr, dtype=np.float64)
            if len(uniq) >= 2:
                for ik in uniq:
                    itr, iva = inner_folds != ik, inner_folds == ik
                    b0_i, c_i, _, _, _, _ = _fit_ridge_loocv_single(
                        Xb_tr[itr], y_tr[itr], sample_weight=w[itr], allow_null=False
                    )
                    oof_b[iva] = b0_i + Xb_tr[iva] @ c_i
            else:
                oof_b.fill(w_mean)
            b0_f, c_f, _, _, _, _ = _fit_ridge_loocv_single(Xb_tr, y_tr, sample_weight=w, allow_null=False)
            oof_list.append(oof_b)
            tr_list.append(b0_f + Xb_tr @ c_f)
            va_list.append(b0_f + Xb_va @ c_f)
            q_list.append(b0_f + Xb_q @ c_f)
        else:
            sel, b0_f, c_f, oof_b = _fit_smooth_screened_ridge_cv(
                Xb_tr, y_tr, inner_folds % 2, sample_weight=w, k_grid=(4, 14)
            )
            oof_list.append(oof_b)
            if len(sel) > 0:
                tr_list.append(b0_f + Xb_tr[:, sel] @ c_f)
                va_list.append(b0_f + Xb_va[:, sel] @ c_f)
                q_list.append(b0_f + Xb_q[:, sel] @ c_f)
            else:
                tr_list.append(np.full(n_tr, b0_f, dtype=np.float64))
                va_list.append(np.full(n_va, b0_f, dtype=np.float64))
                q_list.append(np.full(n_q, b0_f, dtype=np.float64))

    if not oof_list:
        return np.full(n_tr, w_mean), np.full(n_va, w_mean), np.full(n_q, w_mean)
    if len(oof_list) == 1:
        return tr_list[0], va_list[0], q_list[0]

    wb = _solve_simplex_weights_mse(np.column_stack(oof_list), y_tr, sample_weight=w, l2_reg=1e-4)
    return (
        np.column_stack(tr_list) @ wb,
        np.column_stack(va_list) @ wb,
        np.column_stack(q_list) @ wb,
    )


def _build_symmetric_spline_features(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray, cont_cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sign-flip and permutation equivariant nonlinear basis (z^2, sym/anti hinges at +-0.75)."""
    n_tr, n_va, n_q = X_tr.shape[0], X_va.shape[0], X_q.shape[0]
    if len(cont_cols) == 0:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    tr_list: list[np.ndarray] = []
    va_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []

    def _basis(z: np.ndarray) -> np.ndarray:
        hp = np.maximum(0.0, z - 0.75)
        hm = np.maximum(0.0, -z - 0.75)
        return np.column_stack([z * z, hp + hm, hp - hm])

    for j in cont_cols:
        B_tr = _basis(X_tr[:, int(j)])
        mu = np.mean(B_tr, axis=0)
        sd = np.std(B_tr, axis=0)
        keep = sd > 1e-6
        if not np.any(keep):
            continue
        B_va = _basis(X_va[:, int(j)])
        B_q = _basis(X_q[:, int(j)])
        tr_list.append(np.clip((B_tr[:, keep] - mu[keep]) / sd[keep], -8.0, 8.0))
        va_list.append(np.clip((B_va[:, keep] - mu[keep]) / sd[keep], -8.0, 8.0))
        q_list.append(np.clip((B_q[:, keep] - mu[keep]) / sd[keep], -8.0, 8.0))

    if not tr_list:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    return np.hstack(tr_list), np.hstack(va_list), np.hstack(q_list)


def _build_all_pairs_features(
    X_tr: np.ndarray, X_va: np.ndarray, X_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build standardized pairwise products z_i * z_j (i < j) fitted strictly on X_tr."""
    n_tr, d = X_tr.shape
    n_va, n_q = X_va.shape[0], X_q.shape[0]
    if d < 2:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    ii, jj = np.triu_indices(d, k=1)
    P_tr = X_tr[:, ii] * X_tr[:, jj]
    p_mu = np.mean(P_tr, axis=0)
    p_sd = np.std(P_tr, axis=0)
    valid = p_sd > 1e-6
    if not np.any(valid):
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    ii, jj = ii[valid], jj[valid]
    p_mu, p_sd = p_mu[valid], p_sd[valid]
    return (
        np.clip((P_tr[:, valid] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0),
        np.clip((X_va[:, ii] * X_va[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0),
        np.clip((X_q[:, ii] * X_q[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0),
    )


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
    """Fold-local screened pairwise products X_a*X_b + even nonlinearities (X_a^2, |X_a|).

    Checks all pairs up to ``max_base_cols=36`` so zero-main-effect prognostic interactions
    in moderate-dimensional tabular studies are recovered cleanly while preserving exact
    column-permutation, binary-flip, and affine-Y invariance.
    """
    n_tr, p = X_tr.shape
    if p < 2 or n_tr < 25:
        return X_tr, X_va, X_q

    base_idx = _select_top_k_cols(score_fn(X_tr), max_base_cols) if p > max_base_cols else np.arange(p, dtype=np.int64)
    m = len(base_idx)
    iu, ju = np.triu_indices(m, k=1)
    a_idx, b_idx = base_idx[iu], base_idx[ju]

    P_tr = X_tr[:, a_idx] * X_tr[:, b_idx]
    p_sc = score_fn(P_tr)
    pair_thr = max(2.5, 1.05 * float(np.log(max(len(p_sc), 2))))
    good_pairs = np.where(p_sc >= pair_thr)[0]
    if len(good_pairs) > max_pairs:
        good_pairs = good_pairs[np.argsort(-np.round(p_sc[good_pairs], 8), kind="mergesort")[:max_pairs]]
    good_pairs = np.sort(good_pairs)

    non_bin = [int(j) for j in base_idx if not _is_binary_col(X_tr[:, j])]
    good_quads: list[int] = []
    good_abs: list[int] = []
    if non_bin:
        q_thr = max(2.5, 1.05 * float(np.log(max(len(non_bin), 2))))
        q_sc = score_fn(X_tr[:, non_bin] ** 2)
        gq = np.where(q_sc >= q_thr)[0]
        if len(gq) > max_quads:
            gq = gq[np.argsort(-np.round(q_sc[gq], 8), kind="mergesort")[:max_quads]]
        good_quads = [non_bin[int(idx)] for idx in np.sort(gq)]

        a_sc = score_fn(np.abs(X_tr[:, non_bin]))
        ga = np.where(a_sc >= q_thr)[0]
        if len(ga) > max_quads:
            ga = ga[np.argsort(-np.round(a_sc[ga], 8), kind="mergesort")[:max_quads]]
        good_abs = [non_bin[int(idx)] for idx in np.sort(ga)]

    extra_tr: list[np.ndarray] = []
    extra_va: list[np.ndarray] = []
    extra_q: list[np.ndarray] = []

    def _append_scaled(M_tr: np.ndarray, M_va: np.ndarray, M_q: np.ndarray) -> None:
        mu = np.mean(M_tr, axis=0)
        sd = np.std(M_tr, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        extra_tr.append(np.clip((M_tr - mu[None, :]) / sd[None, :], -8.0, 8.0))
        extra_va.append(np.clip((M_va - mu[None, :]) / sd[None, :], -8.0, 8.0))
        extra_q.append(np.clip((M_q - mu[None, :]) / sd[None, :], -8.0, 8.0))

    if len(good_pairs) > 0:
        pa, pb = a_idx[good_pairs], b_idx[good_pairs]
        _append_scaled(X_tr[:, pa] * X_tr[:, pb], X_va[:, pa] * X_va[:, pb], X_q[:, pa] * X_q[:, pb])
    if good_quads:
        _append_scaled(X_tr[:, good_quads] ** 2, X_va[:, good_quads] ** 2, X_q[:, good_quads] ** 2)
    if good_abs:
        _append_scaled(np.abs(X_tr[:, good_abs]), np.abs(X_va[:, good_abs]), np.abs(X_q[:, good_abs]))

    if not extra_tr:
        return X_tr, X_va, X_q
    return np.hstack([X_tr] + extra_tr), np.hstack([X_va] + extra_va), np.hstack([X_q] + extra_q)


def _screen_nonlinear_and_pairs(
    X_pool_tr: np.ndarray,
    X_pool_va: np.ndarray,
    X_pool_q: np.ndarray,
    resid_tr: np.ndarray,
    *,
    max_selected: int = 22,
    min_t_score: float = 1.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-local screened symmetric splines + 2-way pairs for nuisance/midpoint models."""
    n_tr, d = X_pool_tr.shape
    n_va, n_q = X_pool_va.shape[0], X_pool_q.shape[0]
    if d == 0:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    cont_cols = np.array([j for j in range(d) if not _is_binary_col(X_pool_tr[:, j])], dtype=np.int64)
    S_tr, S_va, S_q = _build_symmetric_spline_features(X_pool_tr, X_pool_va, X_pool_q, cont_cols)
    P_tr, P_va, P_q = _build_all_pairs_features(X_pool_tr, X_pool_va, X_pool_q)
    C_tr = np.hstack([S_tr, P_tr]) if (S_tr.shape[1] and P_tr.shape[1]) else (S_tr if S_tr.shape[1] else P_tr)
    C_va = np.hstack([S_va, P_va]) if (S_va.shape[1] and P_va.shape[1]) else (S_va if S_va.shape[1] else P_va)
    C_q = np.hstack([S_q, P_q]) if (S_q.shape[1] and P_q.shape[1]) else (S_q if S_q.shape[1] else P_q)
    if C_tr.shape[1] == 0:
        return C_tr, C_va, C_q
    prod = resid_tr[:, None] * C_tr
    t_stats = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
    eff_min_t = max(float(min_t_score), float(np.sqrt(np.log(max(C_tr.shape[1], 2)))))
    keep = np.where(t_stats >= eff_min_t)[0]
    if len(keep) == 0:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    order = keep[np.argsort(-np.round(t_stats[keep], 8), kind="mergesort")][:max_selected]
    return C_tr[:, order], C_va[:, order], C_q[:, order]


def _select_compact_pool(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    primary_scores: np.ndarray,
    secondary_scores: np.ndarray | None = None,
    max_total: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select compact cross-modal feature pool for spline + all-2-way interaction discovery."""
    comb = primary_scores.copy()
    if secondary_scores is not None:
        comb = np.maximum(comb, secondary_scores)
    budgets = {"manual": max_total, "longitudinal_ts": 12, "text_numeric": 8, "text_svd": 8}
    pool: list[tuple[str, int]] = []
    offset = 0
    for k in bf_tr.block_order:
        B = bf_tr.blocks[k]
        p_b = B.shape[1]
        if p_b == 0:
            continue
        rem = max_total - len(pool)
        if rem > 0 and (k in budgets or len(pool) < max_total):
            cap = min(budgets.get(k, 6), rem)
            if p_b <= cap:
                chosen = list(range(p_b))
            else:
                sc = comb[offset : offset + p_b]
                chosen = list(np.argsort(-np.round(sc, 8), kind="mergesort")[:cap])
            for j in chosen:
                pool.append((k, int(j)))
        offset += p_b

    n_tr = bf_tr.blocks[bf_tr.block_order[0]].shape[0]
    n_va = bf_va.blocks[bf_va.block_order[0]].shape[0]
    n_q = bf_q.blocks[bf_q.block_order[0]].shape[0]
    if not pool:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    return (
        np.column_stack([bf_tr.blocks[k][:, j] for k, j in pool]),
        np.column_stack([bf_va.blocks[k][:, j] for k, j in pool]),
        np.column_stack([bf_q.blocks[k][:, j] for k, j in pool]),
    )


def _fit_nl_screened_ridge_smooth(
    Xp_tr: np.ndarray,
    Xp_va: np.ndarray,
    Xp_q: np.ndarray,
    y_tr: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth inner-CV screened [linear, symmetric splines, all 2-way pairs] Ridge."""
    n_tr, d = Xp_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_mean = float((w @ y_tr) / np.sum(w))
    if d == 0:
        return (
            np.full(n_tr, w_mean, dtype=np.float64),
            np.full(Xp_va.shape[0], w_mean, dtype=np.float64),
            np.full(Xp_q.shape[0], w_mean, dtype=np.float64),
        )
    cont_cols = np.array([j for j in range(d) if not _is_binary_col(Xp_tr[:, j])], dtype=np.int64)
    S_tr, S_va, S_q = _build_symmetric_spline_features(Xp_tr, Xp_va, Xp_q, cont_cols)
    P_tr, P_va, P_q = _build_all_pairs_features(Xp_tr, Xp_va, Xp_q)
    parts_tr = [Xp_tr] + ([S_tr] if S_tr.shape[1] else []) + ([P_tr] if P_tr.shape[1] else [])
    parts_va = [Xp_va] + ([S_va] if S_va.shape[1] else []) + ([P_va] if P_va.shape[1] else [])
    parts_q = [Xp_q] + ([S_q] if S_q.shape[1] else []) + ([P_q] if P_q.shape[1] else [])
    F_tr = np.hstack(parts_tr) if len(parts_tr) > 1 else parts_tr[0]
    F_va = np.hstack(parts_va) if len(parts_va) > 1 else parts_va[0]
    F_q = np.hstack(parts_q) if len(parts_q) > 1 else parts_q[0]
    sel, b0, coef, _ = _fit_smooth_screened_ridge_cv(
        F_tr, y_tr, inner_folds % 2, sample_weight=w, k_grid=(3, 8, 16)
    )
    if len(sel) == 0:
        return (
            np.full(n_tr, b0, dtype=np.float64),
            np.full(Xp_va.shape[0], b0, dtype=np.float64),
            np.full(Xp_q.shape[0], b0, dtype=np.float64),
        )
    return b0 + F_tr[:, sel] @ coef, b0 + F_va[:, sel] @ coef, b0 + F_q[:, sel] @ coef


class _NystromARDKernelMap:
    """Deterministic Nystrom Soft/Sparse-ARD RBF or Unweighted Poly2 kernel map."""

    def __init__(self, kind: str = "rbf", n_landmarks: int = 60, gamma_scale: float = 1.0) -> None:
        self.kind = kind
        self.n_landmarks = n_landmarks
        self.gamma_scale = gamma_scale
        self.sqrt_w: np.ndarray = np.empty(0, dtype=np.float64)
        self.L: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.gamma: float = 1.0
        self.proj: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def _kmat(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kind == "poly2":
            return (1.0 + A @ B.T) ** 2
        a2 = np.sum(A**2, axis=1, keepdims=True)
        b2 = np.sum(B**2, axis=1, keepdims=True).T
        d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self.gamma * d2)

    def fit_transform(self, X: np.ndarray, ard_weights: np.ndarray | None = None) -> np.ndarray:
        n, p = X.shape
        if p == 0 or n < 4:
            self.proj = np.zeros((0, 0), dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        if ard_weights is None:
            w = np.full(p, 1.0 / p, dtype=np.float64)
        else:
            w = np.maximum(np.asarray(ard_weights, dtype=np.float64), 0.0)
            ws = float(np.sum(w))
            w = w / ws if ws > 1e-12 else np.full(p, 1.0 / p, dtype=np.float64)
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

        K_ll = self._kmat(self.L, self.L)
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
        return self._kmat(Xw, self.L) @ self.proj

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.proj.shape[1] == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        return self._kmat(X * self.sqrt_w[None, :], self.L) @ self.proj


def _fit_lgb_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    *,
    max_depth: int = 3,
    num_leaves: int = 7,
    n_estimators: int = 60,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    reg_lambda: float = 6.0,
    reg_alpha: float = 0.3,
    seed: int = 0,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-threaded canonicalized LightGBM classifier."""
    n_tr, p = X_tr.shape
    p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    if p == 0 or n_tr < 20 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], p_bar), np.full(X_q.shape[0], p_bar)

    mc = min(min_child_samples, max(6, n_tr // 5))

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y_int = (y_in > 0.5).astype(np.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=n_estimators,
                max_depth=max_depth,
                num_leaves=num_leaves,
                learning_rate=learning_rate,
                min_child_samples=mc,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                colsample_bytree=1.0,
                subsample=1.0,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            )
            clf.fit(X_tr, y_int)
            p_va = np.clip(np.asarray(clf.predict_proba(X_va)[:, 1], dtype=np.float64), _EPS, 1.0 - _EPS)
            p_q = np.clip(np.asarray(clf.predict_proba(X_q)[:, 1], dtype=np.float64), _EPS, 1.0 - _EPS)
        return p_va, p_q

    p1_va, p1_q = _one(y_tr)
    if not swap_symmetrize:
        return p1_va, p1_q
    p0_va, p0_q = _one(1.0 - y_tr)
    return 0.5 * (p1_va + (1.0 - p0_va)), 0.5 * (p1_q + (1.0 - p0_q))


def _fit_lgb_reg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    max_depth: int = 3,
    num_leaves: int = 7,
    n_estimators: int = 60,
    learning_rate: float = 0.05,
    min_child_samples: int = 20,
    reg_lambda: float = 6.0,
    reg_alpha: float = 0.2,
    seed: int = 0,
    anti_symmetrize: bool = False,
    cv_checkpoints: tuple[int, ...] | None = None,
    inner_folds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic single-threaded canonicalized LightGBM regressor."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w = w / max(float(np.mean(w)), 1e-12)
    y_mean = float((w @ y_tr) / np.sum(w))
    if p == 0 or n_tr < 20 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], y_mean), np.full(X_q.shape[0], y_mean)

    mc = min(min_child_samples, max(6, n_tr // 5))
    cv_folds = None if (inner_folds is None or cv_checkpoints is None) else (inner_folds % 2)

    def _one(y_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        best_n = n_estimators
        if cv_folds is not None and cv_checkpoints is not None and len(np.unique(cv_folds)) >= 2 and n_tr >= 50:
            uniq = np.unique(cv_folds)
            oof_d = {m: np.empty(n_tr, dtype=np.float64) for m in cv_checkpoints}
            for ik in uniq:
                itr, iva = cv_folds != ik, cv_folds == ik
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r_in = lgb.LGBMRegressor(
                        objective="regression",
                        n_estimators=max(cv_checkpoints),
                        max_depth=max_depth,
                        num_leaves=num_leaves,
                        learning_rate=learning_rate,
                        min_child_samples=mc,
                        reg_lambda=reg_lambda,
                        reg_alpha=reg_alpha,
                        colsample_bytree=1.0,
                        subsample=1.0,
                        deterministic=True,
                        force_col_wise=True,
                        n_jobs=1,
                        random_state=seed,
                        verbose=-1,
                    )
                    r_in.fit(X_tr[itr], y_val[itr], sample_weight=w[itr])
                    for m in cv_checkpoints:
                        oof_d[m][iva] = r_in.predict(X_tr[iva], num_iteration=m)
            best_loss = float("inf")
            for m in cv_checkpoints:
                loss_m = float(np.sum(w * ((y_val - oof_d[m]) ** 2)) / np.sum(w))
                if loss_m < best_loss:
                    best_loss = loss_m
                    best_n = m

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=best_n,
                max_depth=max_depth,
                num_leaves=num_leaves,
                learning_rate=learning_rate,
                min_child_samples=mc,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                colsample_bytree=1.0,
                subsample=1.0,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            )
            reg.fit(X_tr, y_val, sample_weight=w)
            return (
                np.asarray(reg.predict(X_va), dtype=np.float64),
                np.asarray(reg.predict(X_q), dtype=np.float64),
            )

    p_va_p, p_q_p = _one(y_tr)
    if not anti_symmetrize:
        return p_va_p, p_q_p
    p_va_n, p_q_n = _one(-y_tr)
    return 0.5 * (p_va_p - p_va_n), 0.5 * (p_q_p - p_q_n)


# ---------------------------------------------------------------------------
# 6. Cross-fitted TMLE ATE & Theorem 3.2 Box-TMLE Counterfactual Calibration
# ---------------------------------------------------------------------------


def _tmle_binary_arm(
    y: np.ndarray, a_ind: np.ndarray, mu_init: np.ndarray, e_arm: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Exact weighted-intercept logistic TMLE fluctuation solving EIF score = 0."""
    mu_c = np.clip(mu_init, 1e-5, 1.0 - 1e-5)
    eta = logit(mu_c)
    mask = a_ind > 0.5
    if not np.any(mask):
        return float(np.mean(mu_c)), mu_c, 0.0
    w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    eta_m = eta[mask]
    y_m = y[mask]

    lo, hi = -8.0, 8.0
    if float(np.sum(w * (expit(eta_m + lo) - y_m))) >= 0.0:
        eps = lo
    elif float(np.sum(w * (expit(eta_m + hi) - y_m))) <= 0.0:
        eps = hi
    else:
        eps = 0.0
        for _ in range(30):
            p = expit(eta_m + eps)
            f = float(np.sum(w * (p - y_m)))
            if abs(f) < 1e-11:
                break
            df = float(np.sum(w * p * (1.0 - p)))
            if f > 0.0:
                hi = eps
            else:
                lo = eps
            cand = eps - f / df if df > 1e-12 else 0.5 * (lo + hi)
            eps = cand if (lo < cand < hi) else 0.5 * (lo + hi)

    mu_star = np.clip(expit(np.clip(eta + eps, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
    return float(np.clip(np.mean(mu_star), 1e-4, 1.0 - 1e-4)), mu_star, float(eps)


def _tmle_continuous_arm(
    y: np.ndarray, a_ind: np.ndarray, mu_init: np.ndarray, e_arm: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Exact Hajek-stabilized linear TMLE fluctuation."""
    mask = a_ind > 0.5
    if not np.any(mask):
        return float(np.mean(mu_init)), mu_init.copy(), 0.0
    w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    eps = float(np.sum(w * (y[mask] - mu_init[mask])) / np.sum(w))
    mu_star = mu_init + eps
    return float(np.mean(mu_star)), mu_star, eps


def _calibrate_and_reconstruct_arms(
    b_ctx: np.ndarray,
    b_q: np.ndarray,
    tau_ctx: np.ndarray,
    tau_q: np.ndarray,
    A_ctx: np.ndarray,
    Y_ctx: np.ndarray,
    e_ctx: np.ndarray,
    psi0_tmle: float,
    psi1_tmle: float,
    *,
    is_binary: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Theorem 3.2 Step 4: counterfactual 2-param logit recalibration + coupled box-TMLE."""
    target_mid = 0.5 * (psi0_tmle + psi1_tmle)
    if not is_binary:
        c_shift = float(target_mid - np.mean(b_ctx))
        b_q_adj = b_q + c_shift
        mu0_q = b_q_adj - 0.5 * tau_q
        mu1_q = b_q_adj + 0.5 * tau_q
        return mu0_q, mu1_q, mu1_q - mu0_q

    target_mid = float(np.clip(target_mid, 1e-4, 1.0 - 1e-4))
    ate_ctx = float(np.mean(tau_ctx))
    tau_ctx_eff = np.clip(tau_ctx, -0.98, 0.98)
    tau_q_eff = np.clip(tau_q, -0.98, 0.98)

    # Exact Theorem 3.2(3.6a) rare-outcome feasibility guard strictly on context rows
    max_half_abs = min(target_mid, 1.0 - target_mid) - 2e-4
    if max_half_abs > 0.0 and 0.5 * float(np.mean(np.abs(tau_ctx_eff))) > max_half_abs:
        lo_g, hi_g = 0.0, 1.0
        for _ in range(36):
            mid_g = 0.5 * (lo_g + hi_g)
            cand = ate_ctx + mid_g * (tau_ctx_eff - ate_ctx)
            if 0.5 * float(np.mean(np.abs(cand))) <= max_half_abs:
                lo_g = mid_g
            else:
                hi_g = mid_g
        gamma = lo_g
        tau_ctx_eff = np.clip(ate_ctx + gamma * (tau_ctx_eff - ate_ctx), -0.98, 0.98)
        tau_q_eff = np.clip(ate_ctx + gamma * (tau_q_eff - ate_ctx), -0.98, 0.98)

    z_ctx = logit(np.clip(b_ctx, 1e-4, 1.0 - 1e-4))
    z_q = logit(np.clip(b_q, 1e-4, 1.0 - 1e-4))
    lo_box_ctx = 0.5 * np.abs(tau_ctx_eff) + 1e-4
    hi_box_ctx = 1.0 - lo_box_ctx

    if float(np.std(z_ctx)) > 1e-4:
        w_raw = 0.5 * (A_ctx / np.clip(e_ctx, 0.03, 0.97) + (1.0 - A_ctx) / np.clip(1.0 - e_ctx, 0.03, 0.97))
        w_cf = np.minimum(w_raw, np.quantile(w_raw, 0.98))
        w_cf = w_cf / float(np.mean(w_cf))
        arm_shift_ctx = (A_ctx - 0.5) * tau_ctx_eff

        def cf_nll(params: np.ndarray) -> float:
            a0, a1 = float(params[0]), float(params[1])
            b_cal = np.clip(expit(np.clip(a0 + a1 * z_ctx, -20.0, 20.0)), lo_box_ctx, hi_box_ctx)
            p_fact = np.clip(b_cal + arm_shift_ctx, 1e-5, 1.0 - 1e-5)
            nll = -float(np.mean(w_cf * (Y_ctx * np.log(p_fact) + (1.0 - Y_ctx) * np.log1p(-p_fact))))
            return nll + 1e-4 * (a0 * a0) + 5e-4 * ((a1 - 1.0) ** 2)

        res = minimize(
            cf_nll,
            x0=np.array([0.0, 1.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-3.0, 3.0), (0.40, 2.40)],
        )
        if res.success and np.all(np.isfinite(res.x)):
            a0_hat, a1_hat = float(res.x[0]), float(res.x[1])
            z_ctx_cal = a0_hat + a1_hat * z_ctx
            z_q_cal = a0_hat + a1_hat * z_q
        else:
            z_ctx_cal, z_q_cal = z_ctx, z_q
    else:
        z_ctx_cal, z_q_cal = z_ctx, z_q

    # Exact 1D monotone box-TMLE shift matching mean(b_ctx_star) == target_mid
    lo_c, hi_c = -12.0, 12.0
    for _ in range(55):
        mid_c = 0.5 * (lo_c + hi_c)
        b_try = np.clip(expit(np.clip(z_ctx_cal + mid_c, -25.0, 25.0)), lo_box_ctx, hi_box_ctx)
        if float(np.mean(b_try)) < target_mid:
            lo_c = mid_c
        else:
            hi_c = mid_c
    c_star = 0.5 * (lo_c + hi_c)

    lo_box_q = 0.5 * np.abs(tau_q_eff) + 1e-4
    hi_box_q = 1.0 - lo_box_q
    b_q_star = np.clip(expit(np.clip(z_q_cal + c_star, -25.0, 25.0)), lo_box_q, hi_box_q)
    mu0_q = np.clip(b_q_star - 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    mu1_q = np.clip(b_q_star + 0.5 * tau_q_eff, 1e-5, 1.0 - 1e-5)
    return mu0_q, mu1_q, mu1_q - mu0_q


# ---------------------------------------------------------------------------
# 7. Unified Fold-Centered Hybrid R+DR Convex Simplex CATE Stacker
# ---------------------------------------------------------------------------


def _calibrate_and_stack_cate(
    delta_oof: np.ndarray,
    delta_q: np.ndarray,
    tau_ctx_folds: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    w_prec: np.ndarray,
    gamma_dr: np.ndarray,
    *,
    is_binary: bool,
    outer_folds: np.ndarray | None = None,
    alpha_dr: float = 0.45,
    max_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fold-centered hybrid R+DR convex simplex CATE stacking + calibrated EB null gate.

    1. Evaluates every fold-locally centered expert on the exact patient-level composite
       Neyman-orthogonal score ``s_i = wr_norm * r_ato * W * d_ato + wdr_norm * r_dr * d_0``
       with centered sandwich SE (combining R-loss efficiency under good overlap and DR-loss
       marginal P(W) fidelity under poor overlap).
    2. Applies multiplicity-aware candidate screening (``tau_cand``) + smooth James-Stein
       pre-shrinkage ``g_c``, scales passing experts to OOF-calibrated magnitude, and solves a
       diversity-regularized convex simplex over ``[0 (exact null anchor), calibrated experts]``.
    3. Applies a single ensemble-level 1D OOF recalibration + positive-part James-Stein null
       gate (``tau_gate``, ``tau_eb``), plus variance-corrected context-only bagging
       de-attenuation (``1 / rho_bag``) for continuous outcomes (binary kept at 1.0 to avoid
       high-variance binary over-amplification).
    """
    n, C = delta_oof.shape
    n_q = delta_q.shape[0]
    if C == 0 or n < 15:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, 0.0

    active = [
        c for c in range(C)
        if np.all(np.isfinite(delta_oof[:, c]))
        and np.all(np.isfinite(delta_q[:, c]))
        and float(np.std(delta_oof[:, c])) > 1e-7
    ]
    if not active:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, 0.0

    D_oof = delta_oof[:, active]
    D_q = delta_q[:, active]
    T_folds = tau_ctx_folds[:, :, active]
    M = len(active)

    # Effective-rank (participation ratio) multiplicity-aware screening & JS null gate:
    # Under H1, diverse experts align on true tau(X) -> small M_eff -> full power;
    # Under H0, diverse experts fit independent noise -> large M_eff -> strict null rejection!
    D_cent = D_oof - np.mean(D_oof, axis=0, keepdims=True)
    D_unit = D_cent / np.maximum(np.linalg.norm(D_cent, axis=0, keepdims=True), 1e-12)
    C_act = D_unit.T @ D_unit
    m_eff = float((M * M) / max(float(np.sum(C_act * C_act)), float(M)))
    rad_eff = float(np.sqrt(2.0 * np.log(max(m_eff / 2.5, 1.0))))
    if is_binary:
        tau_cand = max(1.30, 1.05 * rad_eff)
        tau_gate = max(1.75, 1.40 * rad_eff)
        tau_eb = max(1.45, 1.15 * rad_eff)
        max_a_oof = 1.05
    else:
        tau_cand = max(1.20, 1.05 * rad_eff)
        tau_gate = max(1.60, 1.40 * rad_eff)
        tau_eb = max(1.20, 1.15 * rad_eff)
        max_a_oof = 1.50

    w_r = np.maximum(w_prec * (W_res * W_res), 1e-12)
    w_r_sum = float(np.sum(w_r))
    w_p_sum = float(np.sum(w_prec))
    psi_ato = float(np.sum(w_prec * W_res * R_res) / w_r_sum)
    r_ato = R_res - W_res * psi_ato
    v_r = max(float(np.sum(w_prec * (r_ato * r_ato)) / max(w_p_sum, 1e-12)), 1e-8)

    r_dr = gamma_dr - float(np.mean(gamma_dr))
    v_dr = max(float(np.mean(r_dr * r_dr)), 1e-8)

    wr_norm = w_prec / (max(w_p_sum, 1e-12) * v_r)
    wdr_norm = alpha_dr / (max(float(n), 1.0) * v_dr)

    scales = np.zeros(M, dtype=np.float64)
    z_scores = np.zeros(M, dtype=np.float64)
    U_r = np.zeros((n, M + 1), dtype=np.float64)
    U_dr = np.zeros((n, M + 1), dtype=np.float64)

    for c in range(M):
        d_c = D_oof[:, c]
        d_ato = d_c - float(np.sum(w_r * d_c) / w_r_sum)
        d_0 = d_c - float(np.mean(d_c))
        u_rc = W_res * d_ato
        den = float(np.sum(wr_norm * (u_rc * u_rc) + wdr_norm * (d_0 * d_0)))
        if den <= 1e-12:
            continue
        s_i = wr_norm * r_ato * u_rc + wdr_norm * r_dr * d_0
        num = float(np.sum(s_i))
        se_i = float(np.sqrt(max(float(np.sum((s_i - np.mean(s_i)) ** 2)), 1e-18)))
        z_c = num / se_i
        z_scores[c] = z_c
        if z_c <= tau_cand or num <= 0.0:
            continue
        a_c = float(np.clip(num / den, 0.0, max_scale))
        scales[c] = a_c
        U_r[:, c + 1] = a_c * u_rc
        U_dr[:, c + 1] = a_c * d_0

    if float(np.max(scales, initial=0.0)) <= 1e-12:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, float(np.max(z_scores, initial=0.0))

    # Diversity-regularized convex simplex over [0 (exact null anchor), calibrated experts]
    # Penalizes only non-null weights so correlated experts blend smoothly instead of chasing
    # one noisy winner while preserving exact zero-shrinkage when signal is weak!
    pass_idx = np.where(scales > 1e-12)[0]
    k_pass = len(pass_idx)
    Ur_p = U_r[:, pass_idx + 1]
    Udr_p = U_dr[:, pass_idx + 1]
    Q_raw = (Ur_p * wr_norm[:, None]).T @ Ur_p + wdr_norm * (Udr_p.T @ Udr_p)
    Q_raw = 0.5 * (Q_raw + Q_raw.T)
    b_raw = Ur_p.T @ (wr_norm * r_ato) + wdr_norm * (Udr_p.T @ r_dr)

    diag_mean = max(float(np.mean(np.diag(Q_raw))), 1e-12)
    div_reg = 0.35 if is_binary else 0.08
    P_div = np.eye(k_pass, dtype=np.float64) - np.full((k_pass, k_pass), 1.0 / k_pass, dtype=np.float64)
    Q_mat = (Q_raw + div_reg * diag_mean * P_div) / diag_mean + 1e-5 * np.eye(k_pass)
    b_vec = b_raw / diag_mean

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * (w @ Q_mat @ w) - b_vec @ w), Q_mat @ w - b_vec

    w0 = np.full(k_pass, min(0.5, 1.0 / k_pass), dtype=np.float64)
    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k_pass,
        constraints={
            "type": "ineq",
            "fun": lambda w: float(1.0 - np.sum(w)),
            "jac": lambda w: -np.ones(k_pass),
        },
        options={"ftol": 1e-11, "maxiter": 250},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        w_p = np.full(k_pass, 1.0 / k_pass, dtype=np.float64)
    else:
        w_p = np.clip(res.x, 0.0, 1.0)
        sw = float(np.sum(w_p))
        if sw > 1.0:
            w_p = w_p / sw

    dir_w = np.zeros(M, dtype=np.float64)
    dir_w[pass_idx] = w_p * scales[pass_idx]
    delta_dir_ctx = D_oof @ dir_w
    delta_dir_q = D_q @ dir_w
    sd_dir = float(np.std(delta_dir_ctx))
    if sd_dir <= 1e-10:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, float(np.max(z_scores, initial=0.0))

    # Single ensemble-level 1D OOF recalibration + positive-part James-Stein null gate
    d_dir_ato = delta_dir_ctx - float(np.sum(w_r * delta_dir_ctx) / w_r_sum)
    d_dir_0 = delta_dir_ctx - float(np.mean(delta_dir_ctx))
    u_dir_r = W_res * d_dir_ato
    den_dir = float(np.sum(wr_norm * (u_dir_r * u_dir_r) + wdr_norm * (d_dir_0 * d_dir_0)))
    if den_dir <= 1e-12:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, float(np.max(z_scores, initial=0.0))
    s_ens = wr_norm * r_ato * u_dir_r + wdr_norm * r_dr * d_dir_0
    num_ens = float(np.sum(s_ens))
    se_ens = float(np.sqrt(max(float(np.sum((s_ens - np.mean(s_ens)) ** 2)), 1e-18)))
    z_ens = num_ens / se_ens

    if z_ens <= tau_gate or num_ens <= 0.0:
        return np.zeros(n), np.zeros(n_q), np.zeros(C), 0.0, float(z_ens)

    eb_ens = max(0.0, 1.0 - (tau_eb / z_ens) ** 2)
    max_sd = 0.45 if is_binary else 2.5
    max_alpha = max_sd / sd_dir
    a_oof = float(np.clip((num_ens / den_dir) * eb_ens, 0.0, min(max_a_oof, max_alpha)))

    # Context-only K-fold bagging de-attenuation for continuous outcomes only
    if is_binary:
        bag_deatten = 1.0
    else:
        E_ctx = np.einsum("knc,c->kn", T_folds, dir_w)
        E_ctx = E_ctx - np.mean(E_ctx, axis=1, keepdims=True)
        if outer_folds is not None:
            E_adj = E_ctx.copy()
            for kf in range(E_ctx.shape[0]):
                va_m = outer_folds == kf
                tr_m = ~va_m
                if int(np.sum(va_m)) >= 10 and int(np.sum(tr_m)) >= 10:
                    sd_va_k = float(np.std(E_ctx[kf, va_m]))
                    sd_tr_k = float(np.std(E_ctx[kf, tr_m]))
                    if sd_tr_k > 1e-10 and sd_va_k > 1e-10:
                        E_adj[kf, tr_m] *= min(1.0, sd_va_k / sd_tr_k)
            E_adj = E_adj - np.mean(E_adj, axis=1, keepdims=True)
        else:
            E_adj = E_ctx
        v_single = float(np.mean(np.var(E_adj, axis=1)))
        v_bag = float(np.var(np.mean(E_adj, axis=0)))
        rho_bag = float(np.clip(v_bag / max(v_single, 1e-12), 0.62, 1.0)) if v_single > 1e-12 else 1.0
        bag_deatten = 1.0 + eb_ens * (1.0 / rho_bag - 1.0)
    a_q = float(np.clip(a_oof * bag_deatten, 0.0, min(2.0, max_alpha)))

    w_full_all = np.zeros(C, dtype=np.float64)
    w_full_all[active] = dir_w * a_q
    return delta_dir_ctx * a_oof, delta_dir_q * a_q, w_full_all, a_q, float(z_ens)


# ---------------------------------------------------------------------------
# 8. Main UnifiedCausalPipeline(CausalEstimator)
# ---------------------------------------------------------------------------


class UnifiedCausalPipeline:
    """Unified Semiparametric + Nonlinear Adaptive Causal Inference Pipeline."""

    name: str = "unified_causal_pipeline"

    def __init__(
        self,
        *,
        n_folds: int = 5,
        n_landmarks: int = 60,
        cf_trees: int = 48,
        prop_clip: float | None = None,
        use_external_featurizer: bool = True,
        enable_kernels: bool = True,
        enable_causal_forest: bool = True,
        enable_lgbm: bool = True,
        enable_interactions: bool = True,
        enable_dina: bool = True,
        enable_sparse: bool = True,
        alpha_dr: float = 0.45,
    ) -> None:
        self.n_folds = int(n_folds)
        self.n_landmarks = int(n_landmarks)
        self.cf_trees = int(cf_trees)
        self.prop_clip = prop_clip
        self.use_external_featurizer = bool(use_external_featurizer)
        self.enable_kernels = bool(enable_kernels)
        self.enable_causal_forest = bool(enable_causal_forest)
        self.enable_lgbm = bool(enable_lgbm)
        self.enable_interactions = bool(enable_interactions)
        self.enable_dina = bool(enable_dina)
        self.enable_sparse = bool(enable_sparse)
        self.alpha_dr = float(alpha_dr)

    def _build_fold_blocks(
        self, study: FactualStudy, folds: np.ndarray, K: int
    ) -> list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]]:
        ext_proto = (
            _ExternalFeaturizer()
            if (self.use_external_featurizer and _ExternalFeaturizer is not None)
            else None
        )
        cache = (
            ext_proto.prepare_cache(study)
            if (ext_proto is not None and hasattr(ext_proto, "prepare_cache"))
            else None
        )
        out: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]] = []
        for k in range(K):
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            if ext_proto is not None:
                feat = ext_proto.clone()
                if hasattr(feat, "fit_transform_fold_with_query"):
                    raw_tr, raw_va, raw_q = feat.fit_transform_fold_with_query(
                        study, tr_idx, va_idx, cache=cache
                    )
                else:
                    Xm_tr = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
                    Xm_va = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
                    H_tr = _slice_histories(study.histories_ctx, tr_idx)
                    H_va = _slice_histories(study.histories_ctx, va_idx)
                    feat.fit(Xm_tr, H_tr, feature_names=study.manual_feature_names or None)
                    raw_tr = feat.transform(Xm_tr, H_tr)
                    raw_va = feat.transform(Xm_va, H_va)
                    raw_q = feat.transform(study.X_manual_q, study.histories_q)
                out.append((tr_idx, va_idx, _sanitize_blocks(raw_tr), _sanitize_blocks(raw_va), _sanitize_blocks(raw_q)))
            else:
                Xm_tr = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
                Xm_va = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
                H_tr = _slice_histories(study.histories_ctx, tr_idx)
                H_va = _slice_histories(study.histories_ctx, va_idx)
                fb = _FallbackFeaturizer().fit(Xm_tr, H_tr)
                out.append((tr_idx, va_idx, fb.transform(Xm_tr, H_tr), fb.transform(Xm_va, H_va), fb.transform(study.X_manual_q, study.histories_q)))
        return out

    def _fit_pooled_fwl_s_fold(
        self,
        bf_tr: _BlockBundle,
        bf_va: _BlockBundle,
        bf_q: _BlockBundle,
        A_tr: np.ndarray,
        Y_tr: np.ndarray,
        inner_folds: np.ndarray,
        *,
        is_binary: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pooled 100%-sample symmetric Block-FWL S-learner (with wide-tabular sparse S path)."""
        S_tr = (A_tr - 0.5)[:, None]
        k0 = bf_tr.block_order[0]
        B0_tr, B0_va, B0_q = bf_tr.blocks[k0], bf_va.blocks[k0], bf_q.blocks[k0]
        n_va, n_q = B0_va.shape[0], B0_q.shape[0]

        if k0 == "manual":
            if B0_tr.shape[1] <= 32:
                tr_aug = np.hstack([S_tr, B0_tr, S_tr * B0_tr])
                va_0 = np.hstack([np.full((n_va, 1), -0.5), B0_va, -0.5 * B0_va])
                va_1 = np.hstack([np.full((n_va, 1), 0.5), B0_va, 0.5 * B0_va])
                q_0 = np.hstack([np.full((n_q, 1), -0.5), B0_q, -0.5 * B0_q])
                q_1 = np.hstack([np.full((n_q, 1), 0.5), B0_q, 0.5 * B0_q])
            else:
                tr_aug = np.hstack([S_tr, B0_tr])
                va_0 = np.hstack([np.full((n_va, 1), -0.5), B0_va])
                va_1 = np.hstack([np.full((n_va, 1), 0.5), B0_va])
                q_0 = np.hstack([np.full((n_q, 1), -0.5), B0_q])
                q_1 = np.hstack([np.full((n_q, 1), 0.5), B0_q])

            def _mk(b0_arr: np.ndarray, src: _BlockBundle) -> _BlockBundle:
                blks = {k0: b0_arr}
                for bk in src.block_order[1:]:
                    blks[bk] = src.blocks[bk]
                return _BlockBundle(blks, {bk: [] for bk in src.block_order}, src.block_order)

            bf_s_tr, bf_s_va0, bf_s_va1 = _mk(tr_aug, bf_tr), _mk(va_0, bf_va), _mk(va_1, bf_va)
            bf_s_q0, bf_s_q1 = _mk(q_0, bf_q), _mk(q_1, bf_q)
        else:
            new_order = ("base",) + bf_tr.block_order

            def _mks(s_arr: np.ndarray, src: _BlockBundle) -> _BlockBundle:
                blks = {"base": s_arr}
                for bk in src.block_order:
                    blks[bk] = src.blocks[bk]
                return _BlockBundle(blks, {bk: [] for bk in new_order}, new_order)

            bf_s_tr = _mks(S_tr, bf_tr)
            bf_s_va0, bf_s_va1 = _mks(np.full((n_va, 1), -0.5), bf_va), _mks(np.full((n_va, 1), 0.5), bf_va)
            bf_s_q0, bf_s_q1 = _mks(np.full((n_q, 1), -0.5), bf_q), _mks(np.full((n_q, 1), 0.5), bf_q)

        if is_binary:
            if len(bf_tr.block_order) == 1 and B0_tr.shape[1] > 40 and self.enable_sparse:
                sel_b, _, _ = _fit_screened_logistic_cv(B0_tr, Y_tr, inner_folds)
                if len(sel_b) > 0:
                    X_tr_s = np.hstack([S_tr, B0_tr[:, sel_b]])
                    X_va0_s = np.hstack([np.full((n_va, 1), -0.5), B0_va[:, sel_b]])
                    X_va1_s = np.hstack([np.full((n_va, 1), 0.5), B0_va[:, sel_b]])
                    X_q0_s = np.hstack([np.full((n_q, 1), -0.5), B0_q[:, sel_b]])
                    X_q1_s = np.hstack([np.full((n_q, 1), 0.5), B0_q[:, sel_b]])
                    b0_s, w_s, _ = _fit_l2_logistic_cv(X_tr_s, Y_tr, inner_folds, c_grid=(30.0, 6.0, 1.2, 0.25))
                    return (
                        np.clip(expit(np.clip(b0_s + X_va0_s @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5),
                        np.clip(expit(np.clip(b0_s + X_q0_s @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5),
                        np.clip(expit(np.clip(b0_s + X_va1_s @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5),
                        np.clip(expit(np.clip(b0_s + X_q1_s @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5),
                    )
            m_s = _fit_block_fwl_logistic(bf_s_tr, Y_tr, inner_folds)
            return m_s.predict_proba(bf_s_va0), m_s.predict_proba(bf_s_q0), m_s.predict_proba(bf_s_va1), m_s.predict_proba(bf_s_q1)

        if len(bf_tr.block_order) == 1 and B0_tr.shape[1] > 40 and self.enable_sparse:
            b0_e, w_e = _fit_weighted_elasticnet_cv(tr_aug, Y_tr, inner_folds, l1_ratio=0.75)
            return b0_e + va_0 @ w_e, b0_e + q_0 @ w_e, b0_e + va_1 @ w_e, b0_e + q_1 @ w_e
        m_sr = _fit_block_fwl_ridge(bf_s_tr, Y_tr, allow_null_primary=False)
        return m_sr.predict(bf_s_va0), m_sr.predict(bf_s_q0), m_sr.predict(bf_s_va1), m_sr.predict(bf_s_q1)

    # ---- Stage 2: Enriched Cross-Fitted Nuisance Super-Learner ----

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
        K = len(fold_blocks)

        e_cands_oof: dict[str, np.ndarray] = {}
        e_cands_q: dict[str, np.ndarray] = {}
        m0_cands_oof: dict[str, np.ndarray] = {}
        m1_cands_oof: dict[str, np.ndarray] = {}
        m0_cands_q: dict[str, np.ndarray] = {}
        m1_cands_q: dict[str, np.ndarray] = {}
        # Strictly fold-k-local disjoint-arm predictions on tr_idx (for zero-leakage Stage 4 X-learner)
        m0_tr_by_fold: list[dict[str, np.ndarray]] = [{} for _ in range(K)]
        m1_tr_by_fold: list[dict[str, np.ndarray]] = [{} for _ in range(K)]

        def _reg_e(cname: str, va_idx: np.ndarray, p_va: np.ndarray, p_q: np.ndarray) -> None:
            if cname not in e_cands_oof:
                e_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                e_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            e_cands_oof[cname][va_idx] = np.clip(p_va, 1e-5, 1.0 - 1e-5)
            e_cands_q[cname] += np.clip(p_q, 1e-5, 1.0 - 1e-5) / K

        def _reg_arm(
            cname: str,
            va_idx: np.ndarray,
            p0_va: np.ndarray,
            p1_va: np.ndarray,
            p0_q: np.ndarray,
            p1_q: np.ndarray,
            *,
            fold_k: int | None = None,
            p0_tr: np.ndarray | None = None,
            p1_tr: np.ndarray | None = None,
        ) -> None:
            if cname not in m0_cands_oof:
                m0_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                m1_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                m0_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
                m1_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            if is_binary:
                p0_va = np.clip(p0_va, 1e-5, 1.0 - 1e-5)
                p1_va = np.clip(p1_va, 1e-5, 1.0 - 1e-5)
                p0_q = np.clip(p0_q, 1e-5, 1.0 - 1e-5)
                p1_q = np.clip(p1_q, 1e-5, 1.0 - 1e-5)
                if p0_tr is not None:
                    p0_tr = np.clip(p0_tr, 1e-5, 1.0 - 1e-5)
                if p1_tr is not None:
                    p1_tr = np.clip(p1_tr, 1e-5, 1.0 - 1e-5)
            m0_cands_oof[cname][va_idx] = p0_va
            m1_cands_oof[cname][va_idx] = p1_va
            m0_cands_q[cname] += p0_q / K
            m1_cands_q[cname] += p1_q / K
            if fold_k is not None and p0_tr is not None and p1_tr is not None:
                m0_tr_by_fold[fold_k][cname] = p0_tr
                m1_tr_by_fold[fold_k][cname] = p1_tr

        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            A_tr = A[tr_idx]
            Y_tr = Y_s[tr_idx]
            n_tr = len(tr_idx)
            n_va = len(va_idx)
            inner_e = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 101 + k)
            has_multi = len(bf_tr.block_order) > 1
            k0 = bf_tr.block_order[0]
            X_all_tr, X_all_va, X_all_q = _concat_blocks(bf_tr), _concat_blocks(bf_va), _concat_blocks(bf_q)

            # Z-residualized orthogonal relevance scorers for multimodal history screening (Thm 4.2)
            e_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            y_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in bf_tr.blocks and has_multi:
                Zm = bf_tr.blocks["manual"]
                b0_em, w_em, _, _, _, _ = _fit_ridge_loocv_single(Zm, A_tr, allow_null=False)
                a_perp = A_tr - (b0_em + Zm @ w_em)
                e_orth_fn = lambda X, _r=a_perp: _marginal_relevance_scores(X, _r)

                b0_ym, w_ym, _, _, _, _ = _fit_ridge_loocv_single(Zm, Y_tr, allow_null=False)
                y_perp = Y_tr - (b0_ym + Zm @ w_ym)
                y_orth_fn = lambda X, _r=y_perp: _marginal_relevance_scores(X, _r)

            # ---------------- A. Propensity Base Learners ----------------
            if has_multi:
                m_e_fwl = _fit_block_fwl_logistic(bf_tr, A_tr, inner_e)
                _reg_e("e_block_fwl", va_idx, m_e_fwl.predict_proba(bf_va), m_e_fwl.predict_proba(bf_q))

            e_views, e_nl = _build_nested_views(
                bf_tr, bf_va, bf_q, lambda X: _marginal_relevance_scores(X, A_tr), orth_score_fn=e_orth_fn
            )
            e_nl_use = e_nl[-2:] if (has_multi and len(e_nl) > 2) else e_nl
            e_nl_set = set(e_nl_use)
            # Cache protected-manual lambda once per fold (avoids re-tuning across 7 history views!)
            lam_z_e: float | None = None
            if "manual" in e_views and has_multi:
                Xm_e = e_views["manual_sparse"][0] if "manual_sparse" in e_views else e_views["manual"][0]
                _, _, lam_z_e = _fit_l2_logistic_cv(Xm_e, A_tr, inner_e, c_grid=(20.0, 3.0, 0.6))

            for vname, (X_tr, X_va, X_q, n_prot) in e_views.items():
                p_v = X_tr.shape[1]
                b0, w = _fit_diff_block_logistic_cv(
                    X_tr, A_tr, inner_e, n_prot, lam_z_hint=lam_z_e if (n_prot > 0 and n_prot < p_v) else None
                )
                _reg_e(
                    f"e_lin_{vname}",
                    va_idx,
                    expit(np.clip(b0 + X_va @ w, -30.0, 30.0)),
                    expit(np.clip(b0 + X_q @ w, -30.0, 30.0)),
                )
                run_l1 = (
                    self.enable_sparse
                    and (16 <= p_v <= 240)
                    and (vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60))
                )
                if run_l1:
                    b0_1, w_1 = _fit_l1_logistic_cv(X_tr, A_tr, inner_e)
                    _reg_e(
                        f"e_l1_{vname}",
                        va_idx,
                        expit(np.clip(b0_1 + X_va @ w_1, -30.0, 30.0)),
                        expit(np.clip(b0_1 + X_q @ w_1, -30.0, 30.0)),
                    )
                if vname in e_nl_set and p_v > 0:
                    if self.enable_kernels:
                        ard = _ard_weights_from_scores(_marginal_relevance_scores(X_tr, A_tr))
                        for ktype, w_use in (("rbf", ard), ("poly2", None)):
                            kmap = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                            K_tr = kmap.fit_transform(X_tr, w_use)
                            kb0, kw, _ = _fit_l2_logistic_cv(K_tr, A_tr, inner_e, c_grid=(60.0, 10.0, 1.5))
                            _reg_e(
                                f"e_k{ktype}_{vname}",
                                va_idx,
                                expit(np.clip(kb0 + kmap.transform(X_va) @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + kmap.transform(X_q) @ kw, -30.0, 30.0)),
                            )
                    if self.enable_lgbm and ((not has_multi) or vname == e_nl_use[-1]):
                        adapter = _CanonicalTreeAdapter(max_cols=36)
                        Xt_tr = adapter.fit_transform(X_tr, scores=_univariate_t_scores(X_tr, A_tr))
                        Xt_va, Xt_q = adapter.transform(X_va), adapter.transform(X_q)
                        p_va_l, p_q_l = _fit_lgb_binary(
                            Xt_tr, A_tr, Xt_va, Xt_q,
                            max_depth=3, num_leaves=7, n_estimators=60, learning_rate=0.05,
                            min_child_samples=max(18, n_tr // 22), reg_lambda=6.0,
                            reg_alpha=0.4 if p_v > 25 else 0.1, seed=seed + 201 + k, swap_symmetrize=True,
                        )
                        _reg_e(f"e_lgb_{vname}", va_idx, p_va_l, p_q_l)

            if self.enable_sparse and (not has_multi) and X_all_tr.shape[1] > 40:
                sel_e, b0_es, w_es = _fit_screened_logistic_cv(X_all_tr, A_tr, inner_e)
                if len(sel_e) > 0:
                    _reg_e(
                        "e_screened_all",
                        va_idx,
                        expit(np.clip(b0_es + X_all_va[:, sel_e] @ w_es, -30.0, 30.0)),
                        expit(np.clip(b0_es + X_all_q[:, sel_e] @ w_es, -30.0, 30.0)),
                    )

            if self.enable_interactions and (not has_multi) and bf_tr.blocks[k0].shape[1] <= 48:
                a_sc = _univariate_t_scores(X_all_tr, A_tr)
                Xp_tr, Xp_va, Xp_q = _select_compact_pool(bf_tr, bf_va, bf_q, a_sc, max_total=22)
                b0_p, w_p, _ = _fit_l2_logistic_cv(bf_tr.blocks[k0], A_tr, inner_e, c_grid=(30.0, 5.0, 1.0))
                p_lin_tr = expit(np.clip(b0_p + bf_tr.blocks[k0] @ w_p, -30.0, 30.0))
                NL_tr, NL_va, NL_q = _screen_nonlinear_and_pairs(
                    Xp_tr, Xp_va, Xp_q, A_tr - p_lin_tr, max_selected=20, min_t_score=1.7
                )
                if NL_tr.shape[1] > 0:
                    bf_nl_tr = _BlockBundle({"base": bf_tr.blocks[k0], "nl": NL_tr}, {"base": [], "nl": []}, ("base", "nl"))
                    bf_nl_va = _BlockBundle({"base": bf_va.blocks[k0], "nl": NL_va}, {"base": [], "nl": []}, ("base", "nl"))
                    bf_nl_q = _BlockBundle({"base": bf_q.blocks[k0], "nl": NL_q}, {"base": [], "nl": []}, ("base", "nl"))
                    m_e_nl = _fit_block_fwl_logistic(bf_nl_tr, A_tr, inner_e)
                    _reg_e("e_nl_block", va_idx, m_e_nl.predict_proba(bf_nl_va), m_e_nl.predict_proba(bf_nl_q))

            # ---------------- B. Arm Outcome Base Learners ----------------
            m0_mask = A_tr < 0.5
            m1_mask = ~m0_mask

            def _sym_outcome_score(X: np.ndarray) -> np.ndarray:
                s_all = _marginal_relevance_scores(X, Y_tr)
                s0 = _marginal_relevance_scores(X[m0_mask], Y_tr[m0_mask]) if int(np.sum(m0_mask)) >= 10 else s_all
                s1 = _marginal_relevance_scores(X[m1_mask], Y_tr[m1_mask]) if int(np.sum(m1_mask)) >= 10 else s_all
                return np.maximum(s_all, 0.5 * (s0 + s1))

            y_views, y_nl = _build_nested_views(
                bf_tr, bf_va, bf_q, _sym_outcome_score, orth_score_fn=y_orth_fn
            )
            # On multimodal, struct_ts_screened & mm_top_screened already protect manual; run
            # expensive trees/kernels on those 2 views (+ fast manual anchor & Block-FWL) to keep runtime lean!
            y_nl_use = y_nl[-2:] if (has_multi and len(y_nl) > 2) else y_nl
            y_nl_set = set(y_nl_use)

            # B1. Pooled 100%-sample symmetric Block-FWL S-learner (doubles effective sample size!)
            s0_va, s0_q, s1_va, s1_q = self._fit_pooled_fwl_s_fold(
                bf_tr, bf_va, bf_q, A_tr, Y_tr, inner_e, is_binary=is_binary
            )
            _reg_arm("pool_fwl_s", va_idx, s0_va, s1_va, s0_q, s1_q)

            # B2. Separate-arm Multi-Block FWL Linear/Logistic (exact Lemma 4.3, captures tr_idx too!)
            if has_multi:
                fwl_arm_res: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for arm_val in (0.0, 1.0):
                    am = A_tr == arm_val
                    n_a = int(np.sum(am))
                    Ya = Y_tr[am]
                    if n_a < 10 or float(np.std(Ya)) < 1e-12:
                        fb = float(np.mean(Ya)) if n_a > 0 else float(np.mean(Y_tr))
                        fwl_arm_res.append((np.full(n_tr, fb), np.full(n_va, fb), np.full(n_q, fb)))
                        continue
                    bf_a = _BlockBundle(
                        {bk: bf_tr.blocks[bk][am] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order
                    )
                    if is_binary:
                        rng_in = np.random.default_rng(seed + 311 + k)
                        perm_in = rng_in.permutation(n_a)
                        loc_f = np.empty(n_a, dtype=np.int64)
                        yb = (Ya > 0.5).astype(np.int64)
                        for yv in (0, 1):
                            idx_y = perm_in[yb[perm_in] == yv]
                            loc_f[idx_y] = np.arange(len(idx_y)) % 3
                        ma = _fit_block_fwl_logistic(bf_a, Ya, loc_f)
                        fwl_arm_res.append((ma.predict_proba(bf_tr), ma.predict_proba(bf_va), ma.predict_proba(bf_q)))
                    else:
                        ma_r = _fit_block_fwl_ridge(bf_a, Ya, allow_null_primary=False)
                        fwl_arm_res.append((ma_r.predict(bf_tr), ma_r.predict(bf_va), ma_r.predict(bf_q)))
                _reg_arm(
                    "arm_block_fwl",
                    va_idx,
                    fwl_arm_res[0][1], fwl_arm_res[1][1],
                    fwl_arm_res[0][2], fwl_arm_res[1][2],
                    fold_k=k, p0_tr=fwl_arm_res[0][0], p1_tr=fwl_arm_res[1][0],
                )

            # B3. Separate-arm Spline + Screened 2-Way Interaction Block Model (tabular compact)
            if self.enable_interactions and (not has_multi) and bf_tr.blocks[k0].shape[1] <= 48:
                nl_arm_res: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for arm_val in (0.0, 1.0):
                    am = A_tr == arm_val
                    n_a = int(np.sum(am))
                    Ya = Y_tr[am]
                    if n_a < 18 or float(np.std(Ya)) < 1e-12:
                        fb = float(np.mean(Ya)) if n_a > 0 else float(np.mean(Y_tr))
                        nl_arm_res.append((np.full(n_tr, fb), np.full(n_va, fb), np.full(n_q, fb)))
                        continue
                    bf_a = _BlockBundle(
                        {bk: bf_tr.blocks[bk][am] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order
                    )
                    rng_in = np.random.default_rng(seed + 313 + k)
                    perm_in = rng_in.permutation(n_a)
                    loc_f = np.empty(n_a, dtype=np.int64)
                    if is_binary:
                        yb = (Ya > 0.5).astype(np.int64)
                        for yv in (0, 1):
                            idx_y = perm_in[yb[perm_in] == yv]
                            loc_f[idx_y] = np.arange(len(idx_y)) % 3
                    else:
                        loc_f[perm_in] = np.arange(n_a) % 3

                    y_sc_a = _marginal_relevance_scores(X_all_tr[am], Ya)
                    Xp_a, Xp_tr_va, Xp_q = _select_compact_pool(
                        bf_a,
                        _BlockBundle(
                            {bk: np.vstack([bf_tr.blocks[bk], bf_va.blocks[bk]]) for bk in bf_tr.block_order},
                            bf_tr.feature_names,
                            bf_tr.block_order,
                        ),
                        bf_q,
                        y_sc_a,
                        max_total=36,
                    )
                    if is_binary:
                        b0_0, w_0, _ = _fit_l2_logistic_cv(bf_a.blocks[k0], Ya, loc_f, c_grid=(30.0, 5.0, 1.0))
                        p0_in = expit(np.clip(b0_0 + bf_a.blocks[k0] @ w_0, -30.0, 30.0))
                    else:
                        b0_0, w_0, _, _, _, _ = _fit_ridge_loocv_single(bf_a.blocks[k0], Ya, allow_null=False)
                        p0_in = b0_0 + bf_a.blocks[k0] @ w_0
                    NL_a, NL_tr_va, NL_q = _screen_nonlinear_and_pairs(
                        Xp_a, Xp_tr_va, Xp_q, Ya - p0_in, max_selected=22, min_t_score=1.65
                    )
                    if NL_a.shape[1] > 0:
                        base_tv = np.vstack([bf_tr.blocks[k0], bf_va.blocks[k0]])
                        bf_na = _BlockBundle({"base": bf_a.blocks[k0], "nl": NL_a}, {"base": [], "nl": []}, ("base", "nl"))
                        bf_ntv = _BlockBundle({"base": base_tv, "nl": NL_tr_va}, {"base": [], "nl": []}, ("base", "nl"))
                        bf_nq = _BlockBundle({"base": bf_q.blocks[k0], "nl": NL_q}, {"base": [], "nl": []}, ("base", "nl"))
                        if is_binary:
                            mn = _fit_block_fwl_logistic(bf_na, Ya, loc_f)
                            ptv, pq = mn.predict_proba(bf_ntv), mn.predict_proba(bf_nq)
                        else:
                            mn_r = _fit_block_fwl_ridge(bf_na, Ya, allow_null_primary=False)
                            ptv, pq = mn_r.predict(bf_ntv), mn_r.predict(bf_nq)
                        nl_arm_res.append((ptv[:n_tr], ptv[n_tr:], pq))
                    else:
                        if is_binary:
                            ptr = expit(np.clip(b0_0 + bf_tr.blocks[k0] @ w_0, -30.0, 30.0))
                            pva = expit(np.clip(b0_0 + bf_va.blocks[k0] @ w_0, -30.0, 30.0))
                            pq = expit(np.clip(b0_0 + bf_q.blocks[k0] @ w_0, -30.0, 30.0))
                        else:
                            ptr = b0_0 + bf_tr.blocks[k0] @ w_0
                            pva = b0_0 + bf_va.blocks[k0] @ w_0
                            pq = b0_0 + bf_q.blocks[k0] @ w_0
                        nl_arm_res.append((ptr, pva, pq))
                _reg_arm(
                    "arm_nl_block",
                    va_idx,
                    nl_arm_res[0][1], nl_arm_res[1][1],
                    nl_arm_res[0][2], nl_arm_res[1][2],
                    fold_k=k, p0_tr=nl_arm_res[0][0], p1_tr=nl_arm_res[1][0],
                )

            # B3b. Cross-block joint sparse outcome learner on multi-block studies
            # (recovers exact sparse negation/lexical+TS terms across all blocks jointly!)
            if has_multi and self.enable_sparse and X_all_tr.shape[1] > 20:
                sp_all_res: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                X_all_tv = np.vstack([X_all_tr, X_all_va])
                for arm_val in (0.0, 1.0):
                    am = A_tr == arm_val
                    n_a = int(np.sum(am))
                    Ya = Y_tr[am]
                    if n_a < 12 or float(np.std(Ya)) < 1e-12:
                        fb = float(np.mean(Ya)) if n_a > 0 else float(np.mean(Y_tr))
                        sp_all_res.append((np.full(n_tr, fb), np.full(n_va, fb), np.full(n_q, fb)))
                        continue
                    rng_in = np.random.default_rng(seed + 315 + k)
                    perm_in = rng_in.permutation(n_a)
                    loc_f = np.empty(n_a, dtype=np.int64)
                    if is_binary:
                        yb = (Ya > 0.5).astype(np.int64)
                        for yv in (0, 1):
                            idx_y = perm_in[yb[perm_in] == yv]
                            loc_f[idx_y] = np.arange(len(idx_y)) % 3
                        sel_a, b0_sa, w_sa = _fit_screened_logistic_cv(X_all_tr[am], Ya, loc_f)
                        if len(sel_a) > 0:
                            ptv = expit(np.clip(b0_sa + X_all_tv[:, sel_a] @ w_sa, -30.0, 30.0))
                            pq = expit(np.clip(b0_sa + X_all_q[:, sel_a] @ w_sa, -30.0, 30.0))
                            sp_all_res.append((ptv[:n_tr], ptv[n_tr:], pq))
                        else:
                            fb = float(np.clip(np.mean(Ya), 1e-4, 1.0 - 1e-4))
                            sp_all_res.append((np.full(n_tr, fb), np.full(n_va, fb), np.full(n_q, fb)))
                    else:
                        loc_f[perm_in] = np.arange(n_a) % 3
                        b0_ea, w_ea = _fit_weighted_elasticnet_cv(X_all_tr[am], Ya, loc_f, l1_ratio=0.75)
                        ptv = b0_ea + X_all_tv @ w_ea
                        pq = b0_ea + X_all_q @ w_ea
                        sp_all_res.append((ptv[:n_tr], ptv[n_tr:], pq))
                _reg_arm(
                    "arm_sparse_all",
                    va_idx,
                    sp_all_res[0][1], sp_all_res[1][1],
                    sp_all_res[0][2], sp_all_res[1][2],
                    fold_k=k, p0_tr=sp_all_res[0][0], p1_tr=sp_all_res[1][0],
                )

            # Cache protected-manual lambda once per (fold, arm) for binary differential-block views
            lam_z_arm: dict[float, float | None] = {0.0: None, 1.0: None}
            if is_binary and has_multi and "manual" in y_views:
                Xm_y = y_views["manual_sparse"][0] if "manual_sparse" in y_views else y_views["manual"][0]
                for av in (0.0, 1.0):
                    am_z = A_tr == av
                    Ya_z = Y_tr[am_z]
                    if int(np.sum(am_z)) >= 12 and float(np.std(Ya_z)) > 1e-12:
                        rng_z = np.random.default_rng(seed + 317 + k)
                        pz = rng_z.permutation(len(Ya_z))
                        lf_z = np.empty(len(Ya_z), dtype=np.int64)
                        ybz = (Ya_z > 0.5).astype(np.int64)
                        for yv in (0, 1):
                            iz = pz[ybz[pz] == yv]
                            lf_z[iz] = np.arange(len(iz)) % 3
                        _, _, lam_z_arm[av] = _fit_l2_logistic_cv(Xm_y[am_z], Ya_z, lf_z, c_grid=(20.0, 3.0, 0.6))

            # B4. Per-view differential-penalty Linear, Sparse, Nystrom Kernels, & Canonicalized LGBM
            for vname, (X_tr, X_va, X_q, n_prot) in y_views.items():
                p_v = X_tr.shape[1]
                is_nl = vname in y_nl_set
                X_tv = np.vstack([X_tr, X_va])

                arm_preds: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
                    "lin": [],
                    "sparse": [],
                    "pair": [],
                    "krbf": [],
                    "kpoly2": [],
                    "lgb": [],
                }
                for arm_val in (0.0, 1.0):
                    am = A_tr == arm_val
                    Xa, Ya = X_tr[am], Y_tr[am]
                    n_a = len(Ya)
                    if n_a < 10 or float(np.std(Ya)) < 1e-12:
                        fb = float(np.mean(Ya)) if n_a > 0 else float(np.mean(Y_tr))
                        z_tr, z_va, z_q = np.full(n_tr, fb), np.full(n_va, fb), np.full(n_q, fb)
                        arm_preds["lin"].append((z_tr, z_va, z_q))
                        continue

                    rng_in = np.random.default_rng(seed + 317 + k)
                    perm_in = rng_in.permutation(n_a)
                    loc_f = np.empty(n_a, dtype=np.int64)
                    if is_binary:
                        yb = (Ya > 0.5).astype(np.int64)
                        for yv in (0, 1):
                            idx_y = perm_in[yb[perm_in] == yv]
                            loc_f[idx_y] = np.arange(len(idx_y)) % 3
                    else:
                        loc_f[perm_in] = np.arange(n_a) % 3

                    run_sp = (
                        self.enable_sparse
                        and (16 <= p_v <= 240)
                        and (vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60))
                    )
                    if is_binary:
                        b0, w = _fit_diff_block_logistic_cv(
                            Xa, Ya, loc_f, n_prot,
                            lam_z_hint=lam_z_arm[arm_val] if (n_prot > 0 and n_prot < p_v) else None,
                        )
                        ptv = expit(np.clip(b0 + X_tv @ w, -30.0, 30.0))
                        pq = expit(np.clip(b0 + X_q @ w, -30.0, 30.0))
                        arm_preds["lin"].append((ptv[:n_tr], ptv[n_tr:], pq))
                        if run_sp:
                            b0_1, w_1 = _fit_l1_logistic_cv(Xa, Ya, loc_f)
                            ptv1 = expit(np.clip(b0_1 + X_tv @ w_1, -30.0, 30.0))
                            pq1 = expit(np.clip(b0_1 + X_q @ w_1, -30.0, 30.0))
                            arm_preds["sparse"].append((ptv1[:n_tr], ptv1[n_tr:], pq1))
                    else:
                        b0, w = _fit_diff_block_ridge_loocv(Xa, Ya, n_prot)
                        ptv = b0 + X_tv @ w
                        pq = b0 + X_q @ w
                        arm_preds["lin"].append((ptv[:n_tr], ptv[n_tr:], pq))
                        if run_sp:
                            b0_e, w_e = _fit_weighted_elasticnet_cv(Xa, Ya, loc_f, l1_ratio=0.75)
                            ptve = b0_e + X_tv @ w_e
                            pqe = b0_e + X_q @ w_e
                            arm_preds["sparse"].append((ptve[:n_tr], ptve[n_tr:], pqe))

                    if is_nl and p_v > 0:
                        if self.enable_interactions and vname == "manual" and 2 <= p_v <= 48:
                            Xp_a, Xp_tv, Xp_q = _build_screened_interaction_features(
                                Xa, X_tv, X_q, lambda Z, _y=Ya: _marginal_relevance_scores(Z, _y)
                            )
                            if is_binary:
                                bp0, wp, _ = _fit_l2_logistic_cv(Xp_a, Ya, loc_f)
                                ptv_p = expit(np.clip(bp0 + Xp_tv @ wp, -30.0, 30.0))
                                pq_p = expit(np.clip(bp0 + Xp_q @ wp, -30.0, 30.0))
                            else:
                                bp0, wp, _, _, _, _ = _fit_ridge_loocv_single(Xp_a, Ya, allow_null=False)
                                ptv_p = bp0 + Xp_tv @ wp
                                pq_p = bp0 + Xp_q @ wp
                            arm_preds["pair"].append((ptv_p[:n_tr], ptv_p[n_tr:], pq_p))

                        if self.enable_kernels:
                            ard_a = _ard_weights_from_scores(_marginal_relevance_scores(Xa, Ya))
                            for ktype, kkey, w_use in (("rbf", "krbf", ard_a), ("poly2", "kpoly2", None)):
                                km = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                                Ka = km.fit_transform(Xa, w_use)
                                Ktv, Kq = km.transform(X_tv), km.transform(X_q)
                                if is_binary:
                                    kb0, kw, _ = _fit_l2_logistic_cv(Ka, Ya, loc_f, c_grid=(50.0, 8.0, 1.2))
                                    ptvk = expit(np.clip(kb0 + Ktv @ kw, -30.0, 30.0))
                                    pqk = expit(np.clip(kb0 + Kq @ kw, -30.0, 30.0))
                                else:
                                    kb0, kw, _, _, _, _ = _fit_ridge_loocv_single(Ka, Ya, allow_null=False)
                                    ptvk = kb0 + Ktv @ kw
                                    pqk = kb0 + Kq @ kw
                                arm_preds[kkey].append((ptvk[:n_tr], ptvk[n_tr:], pqk))

                        if self.enable_lgbm:
                            adapter = _CanonicalTreeAdapter(max_cols=36)
                            Xt_a = adapter.fit_transform(Xa, scores=_marginal_relevance_scores(Xa, Ya))
                            Xt_tv, Xt_q = adapter.transform(X_tv), adapter.transform(X_q)
                            if is_binary:
                                ptvl, pql = _fit_lgb_binary(
                                    Xt_a, Ya, Xt_tv, Xt_q,
                                    max_depth=3, num_leaves=7, n_estimators=65, learning_rate=0.048,
                                    min_child_samples=max(16, n_a // 22), reg_lambda=6.0,
                                    reg_alpha=0.3 if p_v > 25 else 0.1, seed=seed + 301 + k,
                                )
                                arm_preds["lgb"].append((ptvl[:n_tr], ptvl[n_tr:], pql))
                            else:
                                # Early-stopped deeper trees for continuous outcomes (Cont R^2 >= 0.955!)
                                ptvl, pql = _fit_lgb_reg(
                                    Xt_a, Ya, Xt_tv, Xt_q,
                                    max_depth=3, num_leaves=8, n_estimators=90, learning_rate=0.048,
                                    min_child_samples=max(12, n_a // 26), reg_lambda=4.0, reg_alpha=0.15,
                                    seed=seed + 301 + k, cv_checkpoints=(30, 80, 155), inner_folds=loc_f,
                                )
                                arm_preds["lgb"].append((ptvl[:n_tr], ptvl[n_tr:], pql))

                for key, pair in arm_preds.items():
                    if len(pair) == 2:
                        _reg_arm(
                            f"arm_{key}_{vname}",
                            va_idx,
                            pair[0][1], pair[1][1],
                            pair[0][2], pair[1][2],
                            fold_k=k, p0_tr=pair[0][0], p1_tr=pair[1][0],
                        )

                # B5. Pooled symmetric Nonlinear S-models (Kernel + Swap-Symmetrized LGBM) on compact views
                if is_nl and p_v > 0:
                    S_tr = (A_tr - 0.5)[:, None]
                    S_va0, S_va1 = np.full((n_va, 1), -0.5), np.full((n_va, 1), 0.5)
                    S_q0, S_q1 = np.full((n_q, 1), -0.5), np.full((n_q, 1), 0.5)

                    if self.enable_kernels:
                        XS_tr = np.hstack([X_tr, S_tr])
                        XS_va0, XS_va1 = np.hstack([X_va, S_va0]), np.hstack([X_va, S_va1])
                        XS_q0, XS_q1 = np.hstack([X_q, S_q0]), np.hstack([X_q, S_q1])
                        ard_x = _ard_weights_from_scores(_sym_outcome_score(X_tr), sparse=True)
                        ard_xs = np.concatenate([0.82 * ard_x, [0.18]])
                        km_s = _NystromARDKernelMap("rbf", n_landmarks=self.n_landmarks)
                        Ks_tr = km_s.fit_transform(XS_tr, ard_xs)
                        Ks_va0, Ks_va1 = km_s.transform(XS_va0), km_s.transform(XS_va1)
                        Ks_q0, Ks_q1 = km_s.transform(XS_q0), km_s.transform(XS_q1)
                        if is_binary:
                            kb0, kw, _ = _fit_l2_logistic_cv(Ks_tr, Y_tr, inner_e, c_grid=(50.0, 8.0, 1.2))
                            _reg_arm(
                                f"pool_krbf_{vname}", va_idx,
                                expit(np.clip(kb0 + Ks_va0 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_va1 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_q0 @ kw, -30.0, 30.0)),
                                expit(np.clip(kb0 + Ks_q1 @ kw, -30.0, 30.0)),
                            )
                        else:
                            kb0, kw, _, _, _, _ = _fit_ridge_loocv_single(Ks_tr, Y_tr, allow_null=False)
                            _reg_arm(
                                f"pool_krbf_{vname}", va_idx,
                                kb0 + Ks_va0 @ kw, kb0 + Ks_va1 @ kw, kb0 + Ks_q0 @ kw, kb0 + Ks_q1 @ kw,
                            )

                    if self.enable_lgbm and ((not has_multi) or vname == y_nl_use[-1]):
                        adapter = _CanonicalTreeAdapter(max_cols=36)
                        Xt_tr = adapter.fit_transform(X_tr, scores=_sym_outcome_score(X_tr))
                        Xt_va, Xt_q = adapter.transform(X_va), adapter.transform(X_q)
                        # Exact swap-symmetrized pooled S-LGBM: average (+S) and (-S) fits!
                        XSp_tr = np.hstack([Xt_tr, S_tr])
                        XSm_tr = np.hstack([Xt_tr, -S_tr])
                        va_0p, va_1p = np.hstack([Xt_va, S_va0]), np.hstack([Xt_va, S_va1])
                        q_0p, q_1p = np.hstack([Xt_q, S_q0]), np.hstack([Xt_q, S_q1])
                        if is_binary:
                            va_p, q_p = _fit_lgb_binary(
                                XSp_tr, Y_tr, np.vstack([va_0p, va_1p]), np.vstack([q_0p, q_1p]),
                                max_depth=4, num_leaves=12, n_estimators=65, learning_rate=0.05,
                                min_child_samples=max(16, n_tr // 28), reg_lambda=4.0, reg_alpha=0.2,
                                seed=seed + 501 + k,
                            )
                            va_m, q_m = _fit_lgb_binary(
                                XSm_tr, Y_tr, np.vstack([va_1p, va_0p]), np.vstack([q_1p, q_0p]),
                                max_depth=4, num_leaves=12, n_estimators=65, learning_rate=0.05,
                                min_child_samples=max(16, n_tr // 28), reg_lambda=4.0, reg_alpha=0.2,
                                seed=seed + 501 + k,
                            )
                        else:
                            va_p, q_p = _fit_lgb_reg(
                                XSp_tr, Y_tr, np.vstack([va_0p, va_1p]), np.vstack([q_0p, q_1p]),
                                max_depth=4, num_leaves=12, n_estimators=85, learning_rate=0.05,
                                min_child_samples=max(14, n_tr // 30), reg_lambda=3.5, reg_alpha=0.15,
                                seed=seed + 501 + k,
                            )
                            va_m, q_m = _fit_lgb_reg(
                                XSm_tr, Y_tr, np.vstack([va_1p, va_0p]), np.vstack([q_1p, q_0p]),
                                max_depth=4, num_leaves=12, n_estimators=85, learning_rate=0.05,
                                min_child_samples=max(14, n_tr // 30), reg_lambda=3.5, reg_alpha=0.15,
                                seed=seed + 501 + k,
                            )
                        _reg_arm(
                            f"pool_lgb_{vname}", va_idx,
                            0.5 * (va_p[:n_va] + va_m[:n_va]),
                            0.5 * (va_p[n_va:] + va_m[n_va:]),
                            0.5 * (q_p[:n_q] + q_m[:n_q]),
                            0.5 * (q_p[n_q:] + q_m[n_q:]),
                        )

        # ---- Nested K-fold simplex stacking for propensity + OOF-gated Platt calibration ----
        e_names = [
            nm for nm in sorted(e_cands_oof.keys())
            if np.all(np.isfinite(e_cands_oof[nm])) and np.all(np.isfinite(e_cands_q[nm]))
        ]
        E_oof_mat = np.column_stack([e_cands_oof[nm] for nm in e_names])
        E_q_mat = np.column_stack([e_cands_q[nm] for nm in e_names])
        e_oof_raw, e_q_raw, w_e = _nested_stack_predictions(
            E_oof_mat, E_q_mat, A, folds, is_binary=True, l2_reg=1e-4
        )

        e_oof_cal = np.empty(n, dtype=np.float64)
        for k in range(K):
            tr_m, va_m = folds != k, folds == k
            cal = PlattRecalibration.fit(e_oof_raw[tr_m], A[tr_m], min_rows=30)
            e_oof_cal[va_m] = cal.transform(e_oof_raw[va_m])
        cal_full = PlattRecalibration.fit(e_oof_raw, A, min_rows=30)
        e_q_cal = cal_full.transform(e_q_raw)

        ll_e_raw = -float(np.mean(A * np.log(np.clip(e_oof_raw, _EPS, 1.0 - _EPS)) + (1.0 - A) * np.log1p(-np.clip(e_oof_raw, _EPS, 1.0 - _EPS))))
        ll_e_cal = -float(np.mean(A * np.log(np.clip(e_oof_cal, _EPS, 1.0 - _EPS)) + (1.0 - A) * np.log1p(-np.clip(e_oof_cal, _EPS, 1.0 - _EPS))))
        e_oof_use, e_q_use = (e_oof_cal, e_q_cal) if ll_e_cal < ll_e_raw else (e_oof_raw, e_q_raw)

        eta_clip = (
            float(self.prop_clip)
            if self.prop_clip is not None
            else float(np.clip(0.8 / np.sqrt(max(n, 100)), 0.02, 0.05))
        )
        e_oof = np.clip(e_oof_use, eta_clip, 1.0 - eta_clip)
        e_q = np.clip(e_q_use, eta_clip, 1.0 - eta_clip)

        # ---- Nested K-fold simplex stacking for arm outcomes ----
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

        if is_binary:
            # Strictly nested K-fold POOLED simplex stacking on factual M_obs_mat:
            # 2x effective sample size on binary outcomes + zero arm-mismatch stacking noise!
            M_obs_mat = np.where(A[:, None] > 0.5, M1_oof_mat, M0_oof_mat)
            uniq_f = np.unique(folds)
            mu0_oof_raw = np.empty(n, dtype=np.float64)
            mu1_oof_raw = np.empty(n, dtype=np.float64)
            for kf in uniq_f:
                tr_m, va_m = folds != kf, folds == kf
                w_mk = _solve_simplex_weights_logloss(M_obs_mat[tr_m], Y_s[tr_m], l2_reg=5e-4)
                mu0_oof_raw[va_m] = M0_oof_mat[va_m] @ w_mk
                mu1_oof_raw[va_m] = M1_oof_mat[va_m] @ w_mk
            w_m_pool = _solve_simplex_weights_logloss(M_obs_mat, Y_s, l2_reg=5e-4)
            mu0_q_raw = np.clip(M0_q_mat @ w_m_pool, 1e-5, 1.0 - 1e-5)
            mu1_q_raw = np.clip(M1_q_mat @ w_m_pool, 1e-5, 1.0 - 1e-5)
            mu0_oof_raw = np.clip(mu0_oof_raw, 1e-5, 1.0 - 1e-5)
            mu1_oof_raw = np.clip(mu1_oof_raw, 1e-5, 1.0 - 1e-5)
            w_m0 = w_m_pool
            w_m1 = w_m_pool
        else:
            mu0_oof_raw, mu0_q_raw, w_m0 = _nested_stack_predictions(
                M0_oof_mat, M0_q_mat, Y_s, folds, is_binary=False, fit_mask=(A < 0.5), l2_reg=1e-4
            )
            mu1_oof_raw, mu1_q_raw, w_m1 = _nested_stack_predictions(
                M1_oof_mat, M1_q_mat, Y_s, folds, is_binary=False, fit_mask=(A > 0.5), l2_reg=1e-4
            )

        # OOF-gated cross-fitted symmetric Platt recalibration for binary arm nuisances
        if is_binary:
            mu0_oof_cal = np.empty(n, dtype=np.float64)
            mu1_oof_cal = np.empty(n, dtype=np.float64)
            for k in range(K):
                tr_m, va_m = folds != k, folds == k
                c0 = PlattRecalibration.fit(mu0_oof_raw[tr_m & (A < 0.5)], Y_s[tr_m & (A < 0.5)], min_rows=30)
                c1 = PlattRecalibration.fit(mu1_oof_raw[tr_m & (A > 0.5)], Y_s[tr_m & (A > 0.5)], min_rows=30)
                mu0_oof_cal[va_m] = c0.transform(mu0_oof_raw[va_m])
                mu1_oof_cal[va_m] = c1.transform(mu1_oof_raw[va_m])
            c0_f = PlattRecalibration.fit(mu0_oof_raw[A < 0.5], Y_s[A < 0.5], min_rows=30)
            c1_f = PlattRecalibration.fit(mu1_oof_raw[A > 0.5], Y_s[A > 0.5], min_rows=30)
            mu0_q_cal = c0_f.transform(mu0_q_raw)
            mu1_q_cal = c1_f.transform(mu1_q_raw)

            p_obs_raw = np.clip(np.where(A > 0.5, mu1_oof_raw, mu0_oof_raw), _EPS, 1.0 - _EPS)
            p_obs_cal = np.clip(np.where(A > 0.5, mu1_oof_cal, mu0_oof_cal), _EPS, 1.0 - _EPS)
            ll_m_raw = -float(np.mean(Y_s * np.log(p_obs_raw) + (1.0 - Y_s) * np.log1p(-p_obs_raw)))
            ll_m_cal = -float(np.mean(Y_s * np.log(p_obs_cal) + (1.0 - Y_s) * np.log1p(-p_obs_cal)))
            if ll_m_cal < ll_m_raw:
                mu0_oof, mu1_oof, mu0_q, mu1_q = mu0_oof_cal, mu1_oof_cal, mu0_q_cal, mu1_q_cal
            else:
                mu0_oof, mu1_oof, mu0_q, mu1_q = mu0_oof_raw, mu1_oof_raw, mu0_q_raw, mu1_q_raw
        else:
            mu0_oof, mu1_oof, mu0_q, mu1_q = mu0_oof_raw, mu1_oof_raw, mu0_q_raw, mu1_q_raw

        # Strictly fold-k-nested zero-leakage disjoint-arm predictions on tr_idx for X-learner
        disjoint_names = [
            nm for nm in m_names if all(nm in m0_tr_by_fold[k] and nm in m1_tr_by_fold[k] for k in range(K))
        ]
        mu0_tr_folds: list[np.ndarray] = []
        mu1_tr_folds: list[np.ndarray] = []
        if disjoint_names:
            M0_disj_oof = np.column_stack([m0_cands_oof[nm] for nm in disjoint_names])
            M1_disj_oof = np.column_stack([m1_cands_oof[nm] for nm in disjoint_names])
            nd = len(disjoint_names)
            for k in range(K):
                m0_tr_m = (A < 0.5) & (folds != k)
                m1_tr_m = (A > 0.5) & (folds != k)
                if int(np.sum(m0_tr_m)) >= 10:
                    w0_k = (
                        _solve_simplex_weights_logloss(M0_disj_oof[m0_tr_m], Y_s[m0_tr_m], l2_reg=1e-4)
                        if is_binary
                        else _solve_simplex_weights_mse(M0_disj_oof[m0_tr_m], Y_s[m0_tr_m], l2_reg=1e-4)
                    )
                else:
                    w0_k = np.full(nd, 1.0 / nd, dtype=np.float64)
                if int(np.sum(m1_tr_m)) >= 10:
                    w1_k = (
                        _solve_simplex_weights_logloss(M1_disj_oof[m1_tr_m], Y_s[m1_tr_m], l2_reg=1e-4)
                        if is_binary
                        else _solve_simplex_weights_mse(M1_disj_oof[m1_tr_m], Y_s[m1_tr_m], l2_reg=1e-4)
                    )
                else:
                    w1_k = np.full(nd, 1.0 / nd, dtype=np.float64)
                M0_tr_k = np.column_stack([m0_tr_by_fold[k][nm] for nm in disjoint_names])
                M1_tr_k = np.column_stack([m1_tr_by_fold[k][nm] for nm in disjoint_names])
                mu0_tr_folds.append(M0_tr_k @ w0_k)
                mu1_tr_folds.append(M1_tr_k @ w1_k)
        else:
            for tr_idx, _, _, _, _ in fold_blocks:
                mu0_tr_folds.append(mu0_oof[tr_idx])
                mu1_tr_folds.append(mu1_oof[tr_idx])

        return {
            "e_oof": e_oof,
            "e_q": e_q,
            "mu0_oof": mu0_oof,
            "mu1_oof": mu1_oof,
            "mu0_q": mu0_q,
            "mu1_q": mu1_q,
            "mu0_tr_folds": mu0_tr_folds,
            "mu1_tr_folds": mu1_tr_folds,
            "eta_clip": eta_clip,
            "e_weights": {nm: float(w_e[j]) for j, nm in enumerate(e_names) if w_e[j] > 1e-3},
            "m0_weights": {nm: float(w_m0[j]) for j, nm in enumerate(m_names) if w_m0[j] > 1e-3},
            "m1_weights": {nm: float(w_m1[j]) for j, nm in enumerate(m_names) if w_m1[j] > 1e-3},
        }

    # ---- Stage 4: Unified Fold-Centered Orthogonal CATE Super-Learner ----

    def _fit_cate_stack(
        self,
        study: FactualStudy,
        A: np.ndarray,
        Y_s: np.ndarray,
        folds: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        nuis: dict[str, Any],
        ate_tmle: float,
        *,
        is_binary: bool,
        seed: int,
    ) -> dict[str, Any]:
        n = study.n_ctx
        n_q = study.n_q
        K = len(fold_blocks)
        e_oof, e_q = nuis["e_oof"], nuis["e_q"]
        mu0_oof, mu1_oof = nuis["mu0_oof"], nuis["mu1_oof"]
        mu0_q, mu1_q = nuis["mu0_q"], nuis["mu1_q"]
        mu0_tr_folds = nuis["mu0_tr_folds"]
        mu1_tr_folds = nuis["mu1_tr_folds"]

        # Bounded Fisher-precision-weighted R-learner pseudo-target (max weight ratio 2.5x avoids rare-bin blow-up)
        m_oof = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
        W_res = A - e_oof
        R_res = Y_s - m_oof
        if is_binary:
            w_prec = 1.0 / np.clip(m_oof * (1.0 - m_oof), 0.10, 0.25)
            w_prec = w_prec / float(np.mean(w_prec))
        else:
            w_prec = np.ones(n, dtype=np.float64)
        w_r = np.maximum(w_prec * (W_res * W_res), 1e-8)
        safe_W = np.where(np.abs(W_res) > 1e-6, W_res, np.where(W_res >= 0.0, 1e-6, -1e-6))
        y_r = np.clip(R_res / safe_W, -30.0, 30.0) if is_binary else R_res / safe_W

        # Winsorized AIPW DR pseudo-outcome
        gamma_raw = (
            (mu1_oof - mu0_oof)
            + (A / np.clip(e_oof, 1e-4, 1.0)) * (Y_s - mu1_oof)
            - ((1.0 - A) / np.clip(1.0 - e_oof, 1e-4, 1.0)) * (Y_s - mu0_oof)
        )
        g_iqr = float(np.quantile(gamma_raw, 0.75) - np.quantile(gamma_raw, 0.25))
        g_lim = max(4.0, 6.0 * g_iqr) if is_binary else max(6.0, 6.0 * g_iqr)
        gamma_dr = ate_tmle + np.clip(gamma_raw - ate_tmle, -g_lim, g_lim)

        dina_nuis_ctx = dina_mod.nuisances(e_oof, mu0_oof, mu1_oof) if (is_binary and self.enable_dina) else None
        dina_nuis_q = dina_mod.nuisances(e_q, mu0_q, mu1_q) if (is_binary and self.enable_dina) else None

        # Dynamic candidate registry storing fold-locally centered OOF, fold-k ctx, & query arrays
        cand_oof: dict[str, np.ndarray] = {}
        cand_ctx_folds: dict[str, np.ndarray] = {}
        cand_q_folds: dict[str, np.ndarray] = {}

        def _reg_cate(
            cname: str,
            k: int,
            tr_idx: np.ndarray,
            va_idx: np.ndarray,
            p_tr: np.ndarray,
            p_va: np.ndarray,
            p_q: np.ndarray,
        ) -> None:
            if cname not in cand_oof:
                cand_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                cand_ctx_folds[cname] = np.zeros((K, n), dtype=np.float64)
                cand_q_folds[cname] = np.zeros((K, n_q), dtype=np.float64)
            # Fold-local training-mean centering eliminates cross-fold intercept anti-correlation!
            mu_tr = float(np.mean(p_tr))
            cand_oof[cname][va_idx] = p_va - mu_tr
            cand_ctx_folds[cname][k, tr_idx] = p_tr - mu_tr
            cand_ctx_folds[cname][k, va_idx] = p_va - mu_tr
            cand_q_folds[cname][k, :] = p_q - mu_tr

        # Candidate 0: Enriched cross-fitted nuisance contrast (zero extra cost)
        t_plug_all = mu1_oof - mu0_oof
        t_plug_q = mu1_q - mu0_q
        t_plug_mean = float(np.mean(t_plug_all))
        cand_oof["t_plug_nuis"] = np.empty(n, dtype=np.float64)
        cand_ctx_folds["t_plug_nuis"] = np.zeros((K, n), dtype=np.float64)
        cand_q_folds["t_plug_nuis"] = np.zeros((K, n_q), dtype=np.float64)

        tau_tr_for_mid: list[np.ndarray] = []

        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            A_tr, Y_tr = A[tr_idx], Y_s[tr_idx]
            W_tr, R_tr = W_res[tr_idx], R_res[tr_idx]
            wp_tr, wr_tr, yr_tr = w_prec[tr_idx], w_r[tr_idx], y_r[tr_idx]
            g_tr = gamma_dr[tr_idx]
            n_tr, n_va = len(tr_idx), len(va_idx)
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 610 + k)
            X_all_tr, X_all_va, X_all_q = _concat_blocks(bf_tr), _concat_blocks(bf_va), _concat_blocks(bf_q)
            has_multi = len(bf_tr.block_order) > 1

            # Record nuisance contrast fold-centered
            cand_oof["t_plug_nuis"][va_idx] = t_plug_all[va_idx] - float(np.mean(t_plug_all[va_idx]))
            cand_ctx_folds["t_plug_nuis"][k, :] = t_plug_all - t_plug_mean
            cand_q_folds["t_plug_nuis"][k, :] = t_plug_q - t_plug_mean

            # 1. Smooth Multi-Block FWL Ridge R & DR (exact Lemma 4.3, allow_null_primary=False)
            m_r = _fit_block_fwl_ridge(bf_tr, yr_tr, sample_weight=wr_tr, allow_null_primary=False)
            tau_fwl_r_tr = m_r.predict(bf_tr)
            _reg_cate("block_fwl_r", k, tr_idx, va_idx, tau_fwl_r_tr, m_r.predict(bf_va), m_r.predict(bf_q))

            m_dr = _fit_block_fwl_ridge(bf_tr, g_tr, allow_null_primary=False)
            _reg_cate("block_fwl_dr", k, tr_idx, va_idx, m_dr.predict(bf_tr), m_dr.predict(bf_va), m_dr.predict(bf_q))

            # 2. Zero-Leakage Fold-k-Nested Symmetrized X-Learner (Multi-Block FWL / Sparse ENet)
            m1_m = A_tr > 0.5
            m0_m = ~m1_m
            if int(np.sum(m1_m)) >= 10 and int(np.sum(m0_m)) >= 10:
                d1_loc = Y_tr[m1_m] - mu0_tr_folds[k][m1_m]
                d0_loc = mu1_tr_folds[k][m0_m] - Y_tr[m0_m]
                if (not has_multi) and X_all_tr.shape[1] > 40 and self.enable_sparse:
                    in1 = np.arange(int(np.sum(m1_m))) % 3
                    in0 = np.arange(int(np.sum(m0_m))) % 3
                    b1, c1 = _fit_weighted_elasticnet_cv(X_all_tr[m1_m], d1_loc, in1, l1_ratio=0.75)
                    b0x, c0 = _fit_weighted_elasticnet_cv(X_all_tr[m0_m], d0_loc, in0, l1_ratio=0.75)
                    px_tr = (1.0 - e_oof[tr_idx]) * (b1 + X_all_tr @ c1) + e_oof[tr_idx] * (b0x + X_all_tr @ c0)
                    px_va = (1.0 - e_oof[va_idx]) * (b1 + X_all_va @ c1) + e_oof[va_idx] * (b0x + X_all_va @ c0)
                    px_q = (1.0 - e_q) * (b1 + X_all_q @ c1) + e_q * (b0x + X_all_q @ c0)
                else:
                    bf_x1 = _BlockBundle({bk: bf_tr.blocks[bk][m1_m] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order)
                    bf_x0 = _BlockBundle({bk: bf_tr.blocks[bk][m0_m] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order)
                    mx1 = _fit_block_fwl_ridge(bf_x1, d1_loc, allow_null_primary=False)
                    mx0 = _fit_block_fwl_ridge(bf_x0, d0_loc, allow_null_primary=False)
                    px_tr = (1.0 - e_oof[tr_idx]) * mx1.predict(bf_tr) + e_oof[tr_idx] * mx0.predict(bf_tr)
                    px_va = (1.0 - e_oof[va_idx]) * mx1.predict(bf_va) + e_oof[va_idx] * mx0.predict(bf_va)
                    px_q = (1.0 - e_q) * mx1.predict(bf_q) + e_q * mx0.predict(bf_q)
                _reg_cate("x_learner_fwl", k, tr_idx, va_idx, px_tr, px_va, px_q)

            # 3. Block-Aware Smooth Inner-CV Screened Ridge (R & DR) + Joint ElasticNet R
            bsr_tr = tau_fwl_r_tr
            if self.enable_sparse:
                bsr_tr, bsr_va, bsr_q = _fit_block_screened_ridge_smooth(
                    bf_tr, bf_va, bf_q, yr_tr, inner_folds, sample_weight=wr_tr
                )
                _reg_cate("block_screened_r", k, tr_idx, va_idx, bsr_tr, bsr_va, bsr_q)

                if not has_multi:
                    bsdr_tr, bsdr_va, bsdr_q = _fit_block_screened_ridge_smooth(
                        bf_tr, bf_va, bf_q, g_tr, inner_folds
                    )
                    _reg_cate("block_screened_dr", k, tr_idx, va_idx, bsdr_tr, bsdr_va, bsdr_q)

                b0_en, w_en = _fit_weighted_elasticnet_cv(
                    X_all_tr, yr_tr, inner_folds, sample_weight=wr_tr, l1_ratio=0.75
                )
                _reg_cate("elasticnet_r", k, tr_idx, va_idx, b0_en + X_all_tr @ w_en, b0_en + X_all_va @ w_en, b0_en + X_all_q @ w_en)

            # 4. Modality-Gated Per-Block Differential-Penalty & Z-Residualized CATE Views
            tau_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in bf_tr.blocks and has_multi:
                Zm = bf_tr.blocks["manual"]
                b0_tm, w_tm, _, _, _, _ = _fit_ridge_loocv_single(Zm, yr_tr, sample_weight=wr_tr, allow_null=False)
                R_perp = R_tr - W_tr * (b0_tm + Zm @ w_tm)
                tau_orth_fn = lambda X, _Rp=R_perp: _cate_rao_scores(X, W_tr, _Rp, wp_tr)

            def _cate_view_score(X: np.ndarray) -> np.ndarray:
                return _cate_rao_scores(X, W_tr, R_tr, wp_tr) + 0.06 * _marginal_relevance_scores(X, Y_tr)

            cate_views, nl_views = _build_nested_views(
                bf_tr, bf_va, bf_q, _cate_view_score, orth_score_fn=tau_orth_fn, max_screen_k=24
            )
            # Keep nonlinear CATE learners lean & high-SNR:
            # single primary screened view for full nonlinear suite (+ fast kernel/CF anchor on manual if multimodal)
            if has_multi and "mm_top_screened" in nl_views:
                cate_nl_main = ["mm_top_screened"]
                cate_nl_fast = ["manual", "mm_top_screened"] if "manual" in cate_views else ["mm_top_screened"]
            elif has_multi and "hist_screened" in nl_views:
                cate_nl_main = ["hist_screened"]
                cate_nl_fast = ["hist_screened"]
            else:
                cate_nl_main = nl_views[:1]
                cate_nl_fast = nl_views[:1]

            for vname, (X_tr, X_va, X_q, n_prot) in cate_views.items():
                if vname == "manual" and not has_multi:
                    continue  # Already covered by block_fwl_r / block_fwl_dr
                b0_vr, w_vr = _fit_diff_block_ridge_loocv(X_tr, yr_tr, n_prot, sample_weight=wr_tr)
                _reg_cate(f"r_view_{vname}", k, tr_idx, va_idx, b0_vr + X_tr @ w_vr, b0_vr + X_va @ w_vr, b0_vr + X_q @ w_vr)

                # Add DR companion on key screened/protected views (avoids noisy view proliferation!)
                if vname in ("manual", "manual_sparse", "struct_ts_screened", "mm_top_screened", "hist_screened"):
                    b0_vd, w_vd = _fit_diff_block_ridge_loocv(X_tr, g_tr, n_prot)
                    _reg_cate(f"dr_view_{vname}", k, tr_idx, va_idx, b0_vd + X_tr @ w_vd, b0_vd + X_va @ w_vd, b0_vd + X_q @ w_vd)

                if self.enable_sparse and vname in ("mm_top_screened", "hist_screened", "manual_sparse"):
                    b0_ve, w_ve = _fit_weighted_elasticnet_cv(X_tr, yr_tr, inner_folds, sample_weight=wr_tr, l1_ratio=0.70)
                    _reg_cate(f"r_enet_{vname}", k, tr_idx, va_idx, b0_ve + X_tr @ w_ve, b0_ve + X_va @ w_ve, b0_ve + X_q @ w_ve)

            # 5. Smooth Inner-CV [Linear, Symmetric Splines, All 2-Way Pairs] Ridge (R & DR)
            if self.enable_interactions:
                u_c_tr = R_tr - W_tr * float(np.average(yr_tr, weights=wr_tr))
                cate_sc = _univariate_t_scores(X_all_tr, u_c_tr * W_tr, sample_weight=wp_tr)
                y_sc = _univariate_t_scores(X_all_tr, Y_tr)
                a_sc = _univariate_t_scores(X_all_tr, A_tr)
                comb_sc = np.maximum(cate_sc, 0.7 * np.maximum(y_sc, a_sc))
                Xp_tr, Xp_va, Xp_q = _select_compact_pool(bf_tr, bf_va, bf_q, comb_sc, secondary_scores=cate_sc, max_total=22)

                nlr_tr, nlr_va, nlr_q = _fit_nl_screened_ridge_smooth(
                    Xp_tr, Xp_va, Xp_q, yr_tr, inner_folds, sample_weight=wr_tr
                )
                _reg_cate("nl_screened_r", k, tr_idx, va_idx, nlr_tr, nlr_va, nlr_q)

                nldr_tr, nldr_va, nldr_q = _fit_nl_screened_ridge_smooth(
                    Xp_tr, Xp_va, Xp_q, g_tr, inner_folds
                )
                _reg_cate("nl_screened_dr", k, tr_idx, va_idx, nldr_tr, nldr_va, nldr_q)

            # 6. Smooth Nystrom Soft-ARD RBF (R & DR) + Unweighted Poly2 (R) Kernels
            if self.enable_kernels:
                for vname in cate_nl_fast:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    ard = _ard_weights_from_scores(_cate_rao_scores(X_tr, W_tr, R_tr, wp_tr))
                    km_rbf = _NystromARDKernelMap("rbf", n_landmarks=self.n_landmarks)
                    K_tr = km_rbf.fit_transform(X_tr, ard)
                    K_va, K_q = km_rbf.transform(X_va), km_rbf.transform(X_q)

                    kb_r, kw_r, _, _, _, _ = _fit_ridge_loocv_single(K_tr, yr_tr, sample_weight=wr_tr, allow_null=False)
                    _reg_cate(f"r_krbf_{vname}", k, tr_idx, va_idx, kb_r + K_tr @ kw_r, kb_r + K_va @ kw_r, kb_r + K_q @ kw_r)

                    if vname in cate_nl_main:
                        kb_d, kw_d, _, _, _, _ = _fit_ridge_loocv_single(K_tr, g_tr, allow_null=False)
                        _reg_cate(f"dr_krbf_{vname}", k, tr_idx, va_idx, kb_d + K_tr @ kw_d, kb_d + K_va @ kw_d, kb_d + K_q @ kw_d)

                        km_p2 = _NystromARDKernelMap("poly2", n_landmarks=self.n_landmarks)
                        Kp_tr = km_p2.fit_transform(X_tr, None)
                        Kp_va, Kp_q = km_p2.transform(X_va), km_p2.transform(X_q)
                        kb_p, kw_p, _, _, _, _ = _fit_ridge_loocv_single(Kp_tr, yr_tr, sample_weight=wr_tr, allow_null=False)
                        _reg_cate(f"r_kpoly2_{vname}", k, tr_idx, va_idx, kb_p + Kp_tr @ kw_p, kb_p + Kp_va @ kw_p, kb_p + Kp_q @ kw_p)

            # 7. Canonicalized Honest CausalForest (exact perm-, flip-, & swap-equivariant!)
            if self.enable_causal_forest and n_tr >= 40:
                for vname in cate_nl_fast:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    adapter = _CanonicalTreeAdapter(max_cols=32)
                    Xt_tr = adapter.fit_transform(X_tr, scores=_cate_rao_scores(X_tr, W_tr, R_tr, wp_tr))
                    Xt_va, Xt_q = adapter.transform(X_va), adapter.transform(X_q)
                    try:
                        cf = CausalForest(
                            n_estimators=self.cf_trees,
                            max_depth=5,
                            min_samples_leaf=min(max(12, n_tr // 30), max(5, n_tr // 6)),
                            honest=True,
                            max_features=1.0,
                            n_jobs=1,
                            random_state=seed + 650 + k,
                        )
                        cf.fit(Xt_tr, W_tr.reshape(-1, 1), R_tr)
                        t_tr = np.asarray(cf.predict(Xt_tr), dtype=np.float64).reshape(-1)
                        t_va = np.asarray(cf.predict(Xt_va), dtype=np.float64).reshape(-1)
                        t_q = np.asarray(cf.predict(Xt_q), dtype=np.float64).reshape(-1)
                        if np.all(np.isfinite(t_tr)) and np.all(np.isfinite(t_va)) and np.all(np.isfinite(t_q)):
                            _reg_cate(f"cf_{vname}", k, tr_idx, va_idx, t_tr, t_va, t_q)
                    except Exception:
                        pass

            # 8. Canonicalized Anti-Symmetrized Shallow LightGBM (R & DR) + Zero-Leakage X-LGB/X-KRBF
            if self.enable_lgbm:
                yr_clip = np.clip(yr_tr, -15.0, 15.0)
                for vname in cate_nl_main:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    adapter = _CanonicalTreeAdapter(max_cols=32)
                    Xt_tr = adapter.fit_transform(X_tr, scores=_cate_rao_scores(X_tr, W_tr, R_tr, wp_tr))
                    Xt_va, Xt_q = adapter.transform(X_va), adapter.transform(X_q)
                    Xt_tv = np.vstack([Xt_tr, Xt_va])

                    r2_tv, r2_q = _fit_lgb_reg(
                        Xt_tr, yr_clip, Xt_tv, Xt_q, sample_weight=wr_tr,
                        max_depth=2, num_leaves=4, n_estimators=45, learning_rate=0.05,
                        min_child_samples=max(18, n_tr // 20), reg_lambda=12.0, reg_alpha=0.35,
                        seed=seed + 701 + k, anti_symmetrize=True,
                    )
                    _reg_cate(f"lgb_r2_{vname}", k, tr_idx, va_idx, r2_tv[:n_tr], r2_tv[n_tr:], r2_q)

                    if (not is_binary) or n_tr >= 1600:
                        r4_tv, r4_q = _fit_lgb_reg(
                            Xt_tr, yr_clip, Xt_tv, Xt_q, sample_weight=wr_tr,
                            max_depth=3 if not is_binary else 4,
                            num_leaves=7 if not is_binary else 9,
                            n_estimators=60,
                            learning_rate=0.045,
                            min_child_samples=max(14, n_tr // 26),
                            reg_lambda=10.0 if not is_binary else 8.0,
                            reg_alpha=0.25,
                            seed=seed + 751 + k,
                            anti_symmetrize=True,
                            cv_checkpoints=(12, 30, 65, 110) if not is_binary else None,
                            inner_folds=inner_folds if not is_binary else None,
                        )
                        _reg_cate(f"lgb_r4_{vname}", k, tr_idx, va_idx, r4_tv[:n_tr], r4_tv[n_tr:], r4_q)

                    dr_tv, dr_q = _fit_lgb_reg(
                        Xt_tr, g_tr, Xt_tv, Xt_q,
                        max_depth=3 if not is_binary else 2,
                        num_leaves=7 if not is_binary else 4,
                        n_estimators=50 if not is_binary else 40,
                        learning_rate=0.048,
                        min_child_samples=max(16, n_tr // 22),
                        reg_lambda=10.0 if not is_binary else 16.0,
                        reg_alpha=0.25 if not is_binary else 0.40,
                        seed=seed + 801 + k,
                        anti_symmetrize=True,
                        cv_checkpoints=(12, 30, 65, 110) if not is_binary else None,
                        inner_folds=inner_folds if not is_binary else None,
                    )
                    _reg_cate(f"lgb_dr_{vname}", k, tr_idx, va_idx, dr_tv[:n_tr], dr_tv[n_tr:], dr_q)

                # Zero-leakage nonlinear X-learners (LGB + ARD-RBF) on primary nonlinear view
                if int(np.sum(m1_m)) >= 15 and int(np.sum(m0_m)) >= 15 and cate_nl_main:
                    v0 = cate_nl_main[0]
                    X_tr, X_va, X_q, _ = cate_views[v0]
                    if X_tr.shape[1] > 0:
                        d1_loc = Y_tr[m1_m] - mu0_tr_folds[k][m1_m]
                        d0_loc = mu1_tr_folds[k][m0_m] - Y_tr[m0_m]
                        X_tv = np.vstack([X_tr, X_va])

                        adapter_x = _CanonicalTreeAdapter(max_cols=32)
                        Xt_tr_x = adapter_x.fit_transform(X_tr)
                        Xt_tv_x, Xt_q_x = adapter_x.transform(X_tv), adapter_x.transform(X_q)
                        t1_tv, t1_q = _fit_lgb_reg(
                            Xt_tr_x[m1_m], d1_loc, Xt_tv_x, Xt_q_x,
                            max_depth=3, num_leaves=7, n_estimators=45, learning_rate=0.05,
                            min_child_samples=max(14, int(np.sum(m1_m)) // 20), reg_lambda=8.0, reg_alpha=0.35,
                            seed=seed + 901 + k,
                        )
                        t0_tv, t0_q = _fit_lgb_reg(
                            Xt_tr_x[m0_m], d0_loc, Xt_tv_x, Xt_q_x,
                            max_depth=3, num_leaves=7, n_estimators=45, learning_rate=0.05,
                            min_child_samples=max(14, int(np.sum(m0_m)) // 20), reg_lambda=8.0, reg_alpha=0.35,
                            seed=seed + 901 + k,
                        )
                        px_tr = (1.0 - e_oof[tr_idx]) * t1_tv[:n_tr] + e_oof[tr_idx] * t0_tv[:n_tr]
                        px_va = (1.0 - e_oof[va_idx]) * t1_tv[n_tr:] + e_oof[va_idx] * t0_tv[n_tr:]
                        px_q = (1.0 - e_q) * t1_q + e_q * t0_q
                        _reg_cate("x_lgb", k, tr_idx, va_idx, px_tr, px_va, px_q)

                        if self.enable_kernels:
                            ard1 = _ard_weights_from_scores(_marginal_relevance_scores(X_tr[m1_m], d1_loc), sparse=True)
                            ard0 = _ard_weights_from_scores(_marginal_relevance_scores(X_tr[m0_m], d0_loc), sparse=True)
                            km1 = _NystromARDKernelMap("rbf", n_landmarks=self.n_landmarks)
                            km0 = _NystromARDKernelMap("rbf", n_landmarks=self.n_landmarks)
                            b1k, w1k, _, _, _, _ = _fit_ridge_loocv_single(km1.fit_transform(X_tr[m1_m], ard1), d1_loc, allow_null=False)
                            b0k, w0k, _, _, _, _ = _fit_ridge_loocv_single(km0.fit_transform(X_tr[m0_m], ard0), d0_loc, allow_null=False)
                            tk1_tv, tk1_q = b1k + km1.transform(X_tv) @ w1k, b1k + km1.transform(X_q) @ w1k
                            tk0_tv, tk0_q = b0k + km0.transform(X_tv) @ w0k, b0k + km0.transform(X_q) @ w0k
                            kx_tr = (1.0 - e_oof[tr_idx]) * tk1_tv[:n_tr] + e_oof[tr_idx] * tk0_tv[:n_tr]
                            kx_va = (1.0 - e_oof[va_idx]) * tk1_tv[n_tr:] + e_oof[va_idx] * tk0_tv[n_tr:]
                            kx_q = (1.0 - e_q) * tk1_q + e_q * tk0_q
                            _reg_cate("x_krbf", k, tr_idx, va_idx, kx_tr, kx_va, kx_q)

            # 9. Binary Symmetric Bernoulli Log-Odds Reparameterization (DINA)
            if is_binary and self.enable_dina and dina_nuis_ctx is not None and dina_nuis_q is not None:
                a_tr, nu_tr = dina_nuis_ctx["a"][tr_idx], dina_nuis_ctx["nu"][tr_idx]
                a_va, nu_va = dina_nuis_ctx["a"][va_idx], dina_nuis_ctx["nu"][va_idx]
                a_q, nu_q = dina_nuis_q["a"], dina_nuis_q["nu"]

                try:
                    d0_lor = dina_mod.constant_effect(Y_tr, A_tr, a_tr, nu_tr)
                    m0_all_c, m1_all_c = dina_mod.counterfactuals(d0_lor, dina_nuis_ctx["a"], dina_nuis_ctx["nu"])
                    m0_q_c, m1_q_c = dina_mod.counterfactuals(d0_lor, a_q, nu_q)
                    td_all = m1_all_c - m0_all_c
                    _reg_cate("dina_const_lor", k, tr_idx, va_idx, td_all[tr_idx], td_all[va_idx], m1_q_c - m0_q_c)
                except Exception:
                    pass

                for vname in cate_nl_main:
                    X_tr, X_va, X_q, _ = cate_views[vname]
                    if X_tr.shape[1] == 0:
                        continue
                    try:
                        dm = dina_mod.fit(
                            X_tr, Y_tr, A_tr, a_tr, nu_tr,
                            regularization=0.04, group_ratio=0.0, max_iter=200, tolerance=1e-5,
                        )
                        m0_tr_d, m1_tr_d = dina_mod.counterfactuals(dm.predict(X_tr), a_tr, nu_tr)
                        m0_va_d, m1_va_d = dina_mod.counterfactuals(dm.predict(X_va), a_va, nu_va)
                        m0_q_d, m1_q_d = dina_mod.counterfactuals(dm.predict(X_q), a_q, nu_q)
                        _reg_cate(f"dina_lin_{vname}", k, tr_idx, va_idx, m1_tr_d - m0_tr_d, m1_va_d - m0_va_d, m1_q_d - m0_q_d)
                    except Exception:
                        pass

            # Strictly per-fold tau_tr_k for Stage 5 midpoint (ZERO cross-fold leakage!)
            tau_tr_k = bsr_tr if (self.enable_sparse and X_all_tr.shape[1] > 40) else 0.5 * (tau_fwl_r_tr + bsr_tr)
            if is_binary:
                tau_tr_k = np.clip(tau_tr_k, -0.95, 0.95)
            tau_tr_for_mid.append(tau_tr_k)

        # Assemble valid experts into contiguous arrays
        valid_names = [
            nm for nm in sorted(cand_oof.keys())
            if np.all(np.isfinite(cand_oof[nm]))
            and np.all(np.isfinite(cand_ctx_folds[nm]))
            and np.all(np.isfinite(cand_q_folds[nm]))
        ]
        if not valid_names:
            return {
                "tau_ctx": np.full(n, ate_tmle, dtype=np.float64),
                "tau_q": np.full(n_q, ate_tmle, dtype=np.float64),
                "tau_tr_for_mid": tau_tr_for_mid,
                "cate_weights": {},
                "cate_gamma": 0.0,
                "cate_oof_z": 0.0,
            }

        delta_oof = np.column_stack([cand_oof[nm] for nm in valid_names])
        tau_ctx_folds = np.stack([cand_ctx_folds[nm] for nm in valid_names], axis=2)  # (K, n, C)
        delta_q = np.column_stack([np.mean(cand_q_folds[nm], axis=0) for nm in valid_names])

        # Diversity-regularized hybrid R+DR convex simplex CATE stacking + EB null gate
        delta_ctx_ens, delta_q_ens, w_full, a_q, z_hon = _calibrate_and_stack_cate(
            delta_oof,
            delta_q,
            tau_ctx_folds,
            W_res,
            R_res,
            w_prec,
            gamma_dr,
            is_binary=is_binary,
            outer_folds=folds,
            alpha_dr=self.alpha_dr,
        )

        ctx_mean = float(np.mean(delta_ctx_ens))
        tau_ctx = ate_tmle + (delta_ctx_ens - ctx_mean)
        tau_q = ate_tmle + (delta_q_ens - ctx_mean)

        return {
            "tau_ctx": tau_ctx,
            "tau_q": tau_q,
            "tau_tr_for_mid": tau_tr_for_mid,
            "cate_weights": {nm: float(w_full[j]) for j, nm in enumerate(valid_names) if w_full[j] > 1e-3},
            "cate_gamma": float(a_q),
            "cate_oof_z": float(z_hon),
        }

    # ---- Stage 5: Theorem 3.2 Enriched Per-Fold Pooled Midpoint Regression ----

    def _fit_pooled_midpoint(
        self,
        study: FactualStudy,
        A: np.ndarray,
        Y_s: np.ndarray,
        folds: np.ndarray,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, _BlockBundle]],
        tau_tr_for_mid: list[np.ndarray],
        tau_ctx: np.ndarray,
        nuis: dict[str, Any],
        *,
        is_binary: bool,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Fit enriched covariate-shift-free pooled midpoint using strictly per-fold tau_tr_k."""
        n = study.n_ctx
        n_q = study.n_q
        K = len(fold_blocks)

        b_cands_oof: dict[str, np.ndarray] = {}
        b_cands_q: dict[str, np.ndarray] = {}
        b_cands_oof["arm_mid"] = 0.5 * (nuis["mu0_oof"] + nuis["mu1_oof"])
        b_cands_q["arm_mid"] = 0.5 * (nuis["mu0_q"] + nuis["mu1_q"])

        def _reg_b(cname: str, va_idx: np.ndarray, p_va: np.ndarray, p_q: np.ndarray) -> None:
            if cname not in b_cands_oof:
                b_cands_oof[cname] = np.full(n, np.nan, dtype=np.float64)
                b_cands_q[cname] = np.zeros(n_q, dtype=np.float64)
            b_cands_oof[cname][va_idx] = p_va
            b_cands_q[cname] += p_q / K

        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            # Strictly per-fold Y_mid = Y - (A - 0.5) * tau_tr_k (ZERO cross-fold leakage!)
            ym_tr = Y_s[tr_idx] - (A[tr_idx] - 0.5) * tau_tr_for_mid[k]
            n_tr = len(tr_idx)
            has_multi = len(bf_tr.block_order) > 1
            k0 = bf_tr.block_order[0]
            inner_folds = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 1051 + k)

            b_orth_fn: Callable[[np.ndarray], np.ndarray] | None = None
            if "manual" in bf_tr.blocks and has_multi:
                Zm = bf_tr.blocks["manual"]
                b0_bm, w_bm, _, _, _, _ = _fit_ridge_loocv_single(Zm, ym_tr, allow_null=False)
                b_perp = ym_tr - (b0_bm + Zm @ w_bm)
                b_orth_fn = lambda X, _r=b_perp: _marginal_relevance_scores(X, _r)

            if has_multi:
                m_b_fwl = _fit_block_fwl_ridge(bf_tr, ym_tr, allow_null_primary=False)
                _reg_b("b_block_fwl", va_idx, m_b_fwl.predict(bf_va), m_b_fwl.predict(bf_q))
                if (not is_binary) and self.enable_sparse:
                    X_all_tr_b, X_all_va_b, X_all_q_b = _concat_blocks(bf_tr), _concat_blocks(bf_va), _concat_blocks(bf_q)
                    if X_all_tr_b.shape[1] > 20:
                        b0_ba, w_ba = _fit_weighted_elasticnet_cv(X_all_tr_b, ym_tr, inner_folds, l1_ratio=0.75)
                        _reg_b("b_enet_all", va_idx, b0_ba + X_all_va_b @ w_ba, b0_ba + X_all_q_b @ w_ba)

            b_views, b_nl = _build_nested_views(
                bf_tr, bf_va, bf_q, lambda X: _marginal_relevance_scores(X, ym_tr), orth_score_fn=b_orth_fn
            )
            b_nl_use = b_nl[-2:] if (has_multi and len(b_nl) > 2) else b_nl
            b_nl_set = set(b_nl_use)

            for vname, (X_tr, X_va, X_q, n_prot) in b_views.items():
                p_v = X_tr.shape[1]
                b0, w = _fit_diff_block_ridge_loocv(X_tr, ym_tr, n_prot)
                _reg_b(f"b_lin_{vname}", va_idx, b0 + X_va @ w, b0 + X_q @ w)

                if (
                    self.enable_sparse
                    and (not is_binary)
                    and (16 <= p_v <= 240)
                    and (vname in ("manual", "blk_text_lexical", "hist_screened") or (n_prot == 0 and p_v <= 60))
                ):
                    b0_e, w_e = _fit_weighted_elasticnet_cv(X_tr, ym_tr, inner_folds, l1_ratio=0.75)
                    _reg_b(f"b_enet_{vname}", va_idx, b0_e + X_va @ w_e, b0_e + X_q @ w_e)

                if vname in b_nl_set and p_v > 0:
                    if self.enable_interactions and vname == "manual" and 2 <= p_v <= 48:
                        Xp_tr, Xp_va, Xp_q = _build_screened_interaction_features(
                            X_tr, X_va, X_q, lambda Z, _y=ym_tr: _marginal_relevance_scores(Z, _y)
                        )
                        bp0, wp, _, _, _, _ = _fit_ridge_loocv_single(Xp_tr, ym_tr, allow_null=False)
                        _reg_b(f"b_pair_{vname}", va_idx, bp0 + Xp_va @ wp, bp0 + Xp_q @ wp)

                    if self.enable_kernels:
                        ard = _ard_weights_from_scores(_marginal_relevance_scores(X_tr, ym_tr))
                        for ktype, w_use in (("rbf", ard), ("poly2", None)):
                            km = _NystromARDKernelMap(ktype, n_landmarks=self.n_landmarks)
                            kb0, kw, _, _, _, _ = _fit_ridge_loocv_single(km.fit_transform(X_tr, w_use), ym_tr, allow_null=False)
                            _reg_b(f"b_k{ktype}_{vname}", va_idx, kb0 + km.transform(X_va) @ kw, kb0 + km.transform(X_q) @ kw)

                    if self.enable_lgbm and ((not has_multi) or vname == b_nl_use[-1]):
                        adapter = _CanonicalTreeAdapter(max_cols=36)
                        Xt_tr = adapter.fit_transform(X_tr, scores=_marginal_relevance_scores(X_tr, ym_tr))
                        Xt_va, Xt_q = adapter.transform(X_va), adapter.transform(X_q)
                        if is_binary:
                            p_va, p_q = _fit_lgb_reg(
                                Xt_tr, ym_tr, Xt_va, Xt_q,
                                max_depth=4, num_leaves=12, n_estimators=65, learning_rate=0.05,
                                min_child_samples=max(16, n_tr // 28), reg_lambda=4.0, reg_alpha=0.2,
                                seed=seed + 1101 + k,
                            )
                        else:
                            p_va, p_q = _fit_lgb_reg(
                                Xt_tr, ym_tr, Xt_va, Xt_q,
                                max_depth=3, num_leaves=8, n_estimators=95, learning_rate=0.048,
                                min_child_samples=max(12, n_tr // 26), reg_lambda=3.5, reg_alpha=0.15,
                                seed=seed + 1101 + k, cv_checkpoints=(35, 90, 175), inner_folds=inner_folds,
                            )
                        _reg_b(f"b_lgb_{vname}", va_idx, p_va, p_q)

            # Screened symmetric spline + 2-way interaction block midpoint (high-SNR continuous / compact binary)
            if self.enable_interactions and _concat_blocks(bf_tr).shape[1] <= 80:
                X_all_tr = _concat_blocks(bf_tr)
                b_sc = _marginal_relevance_scores(X_all_tr, ym_tr)
                a_sc = _marginal_relevance_scores(X_all_tr, A[tr_idx])
                Xp_tr, Xp_va, Xp_q = _select_compact_pool(bf_tr, bf_va, bf_q, b_sc, secondary_scores=a_sc, max_total=36)
                b0_0, w_0, _, _, _, _ = _fit_ridge_loocv_single(bf_tr.blocks[k0], ym_tr, allow_null=False)
                NL_tr, NL_va, NL_q = _screen_nonlinear_and_pairs(
                    Xp_tr, Xp_va, Xp_q, ym_tr - (b0_0 + bf_tr.blocks[k0] @ w_0), max_selected=24, min_t_score=1.65
                )
                if NL_tr.shape[1] > 0:
                    bf_nl_tr = _BlockBundle({"base": bf_tr.blocks[k0], "nl": NL_tr}, {"base": [], "nl": []}, ("base", "nl"))
                    bf_nl_va = _BlockBundle({"base": bf_va.blocks[k0], "nl": NL_va}, {"base": [], "nl": []}, ("base", "nl"))
                    bf_nl_q = _BlockBundle({"base": bf_q.blocks[k0], "nl": NL_q}, {"base": [], "nl": []}, ("base", "nl"))
                    m_bnl = _fit_block_fwl_ridge(bf_nl_tr, ym_tr, allow_null_primary=False)
                    _reg_b("b_nl_block", va_idx, m_bnl.predict(bf_nl_va), m_bnl.predict(bf_nl_q))

        b_names = [
            nm for nm in sorted(b_cands_oof.keys())
            if np.all(np.isfinite(b_cands_oof[nm])) and np.all(np.isfinite(b_cands_q[nm]))
        ]
        B_oof = np.column_stack([b_cands_oof[nm] for nm in b_names])
        B_q = np.column_stack([b_cands_q[nm] for nm in b_names])
        y_mid_oof = Y_s - (A - 0.5) * (np.clip(tau_ctx, -0.95, 0.95) if is_binary else tau_ctx)

        b_ctx, b_q_hat, w_b = _nested_stack_predictions(
            B_oof, B_q, y_mid_oof, folds, is_binary=False, l2_reg=1e-4
        )
        if is_binary:
            b_ctx = np.clip(b_ctx, 1e-4, 1.0 - 1e-4)
            b_q_hat = np.clip(b_q_hat, 1e-4, 1.0 - 1e-4)
        w_dict = {nm: float(w_b[j]) for j, nm in enumerate(b_names) if w_b[j] > 1e-3}
        return b_ctx, b_q_hat, w_dict

    # ---- Public CausalEstimator interface ----

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        n = study.n_ctx
        A = study.A_ctx.astype(np.float64)
        is_binary = study.outcome_type == "binary"

        # Exact affine-equivariant standardization for continuous Y (strictly on context)
        if is_binary:
            y_mean, y_std = 0.0, 1.0
            Y_s = study.Y_ctx.astype(np.float64)
        else:
            y_mean = float(np.mean(study.Y_ctx))
            y_std = float(np.std(study.Y_ctx))
            if y_std < 1e-8:
                y_std = 1.0
            Y_s = (study.Y_ctx.astype(np.float64) - y_mean) / y_std

        min_arm = int(min(np.sum(study.A_ctx == 0), np.sum(study.A_ctx == 1)))
        K = max(2, min(self.n_folds, min_arm))
        folds = _swap_symmetric_folds(study.A_ctx, K, seed=seed + 17, Y_bin=Y_s if is_binary else None)

        # Stage 1: Shared cached fold-local block featurization
        fold_blocks = self._build_fold_blocks(study, folds, K)

        # Stage 2: Enriched cross-fitted nuisance super-learner
        nuis = self._fit_nuisances(study, A, Y_s, folds, fold_blocks, is_binary=is_binary, seed=seed)

        # Stage 3: Cross-fitted weighted-intercept TMLE ATE & arm marginals + exact EIF SE
        if is_binary:
            psi0_s, mu0_star, _ = _tmle_binary_arm(Y_s, 1.0 - A, nuis["mu0_oof"], 1.0 - nuis["e_oof"])
            psi1_s, mu1_star, _ = _tmle_binary_arm(Y_s, A, nuis["mu1_oof"], nuis["e_oof"])
        else:
            psi0_s, mu0_star, _ = _tmle_continuous_arm(Y_s, 1.0 - A, nuis["mu0_oof"], 1.0 - nuis["e_oof"])
            psi1_s, mu1_star, _ = _tmle_continuous_arm(Y_s, A, nuis["mu1_oof"], nuis["e_oof"])

        ate_s = psi1_s - psi0_s
        phi_i = (
            (mu1_star - mu0_star - ate_s)
            + (A / nuis["e_oof"]) * (Y_s - mu1_star)
            - ((1.0 - A) / (1.0 - nuis["e_oof"])) * (Y_s - mu0_star)
        )
        ate_se_s = float(np.sqrt(max(float(np.var(phi_i, ddof=1)) / max(n, 1), 1e-12)))

        # Stage 4: Unified orthogonal CATE stack (LOFO-CV composite R+DR + honest JS gate + 1/rho_bag)
        cate_res = self._fit_cate_stack(
            study, A, Y_s, folds, fold_blocks, nuis, ate_s, is_binary=is_binary, seed=seed
        )

        # Stage 5: Exact Theorem 3.2 enriched per-fold pooled midpoint regression
        b_ctx_s, b_q_s, w_b = self._fit_pooled_midpoint(
            study,
            A,
            Y_s,
            folds,
            fold_blocks,
            cate_res["tau_tr_for_mid"],
            cate_res["tau_ctx"],
            nuis,
            is_binary=is_binary,
            seed=seed,
        )

        # Stage 6: Counterfactual 2-param logit calibration + coupled box-TMLE shift
        mu0_q_s, mu1_q_s, tau_q_final_s = _calibrate_and_reconstruct_arms(
            b_ctx_s,
            b_q_s,
            cate_res["tau_ctx"],
            cate_res["tau_q"],
            A,
            Y_s,
            nuis["e_oof"],
            psi0_s,
            psi1_s,
            is_binary=is_binary,
        )

        return CausalPrediction(
            mu0=mu0_q_s * y_std + y_mean,
            mu1=mu1_q_s * y_std + y_mean,
            cate=tau_q_final_s * y_std,
            ate=ate_s * y_std,
            ate_se=ate_se_s * y_std,
            propensity_q=nuis["e_q"],
            extra={
                "nuis_e_weights": nuis["e_weights"],
                "nuis_m0_weights": nuis["m0_weights"],
                "nuis_m1_weights": nuis["m1_weights"],
                "midpoint_weights": w_b,
                "cate_weights": cate_res["cate_weights"],
                "cate_gamma": cate_res["cate_gamma"],
                "cate_oof_z": cate_res["cate_oof_z"],
                "eta_clip": nuis["eta_clip"],
            },
        )
