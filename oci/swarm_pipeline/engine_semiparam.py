"""Theory-First Semiparametric Block-FWL + Orthogonal CATE Stack + TMLE Midpoint Engine.

Implements ``SemiparametricCausalPipeline(CausalEstimator)`` grounded in the
mathematical bounds of ``docs/swarm/theoretical_bounds.md``:

1. **Multi-Block FWL Orthogonal Regularization with Exact Joint-Hat LOO-CV**
   (Theorems 4.1-4.3 & Lemma 4.3): protects low-dimensional structured blocks
   (``manual`` / ``longitudinal_ts``) from high-dimensional unstructured dilution
   while computing exact closed-form joint-hat leave-one-out residuals across all
   feature blocks (primal & dual forms).
2. **Strictly Fold-Local Cross-Fitted Nuisance Super-Learner**:
   stacks diverse base learners (manual-only Do-No-Harm anchor, Block-FWL linear,
   sparse adaptive/screened linear, nonlinear spline + screened 2-way interaction,
   and canonicalized shallow LightGBM) via strictly nested OOF proper scoring
   rules (log-loss for binary, MSE for continuous), plus cross-fitted Platt
   propensity calibration and overlap-safe clipping.
3. **Cross-Fitted Weighted-Intercept TMLE for ATE & Arm Marginals + Honest EIF SE**:
   solves the exact EIF score equation without unbounded clever-covariate logit
   explosion under near-positivity violations, with finite-sample EIF variance.
4. **Nested Cross-Fitted Orthogonal CATE Super-Learner with Exact Null Anchor**:
   combines (0) exact constant null anchor, (1) Block-FWL Ridge R-learner,
   (2) sparse weighted ElasticNet / adaptive R-learner, (3) Block-FWL Ridge
   DR-learner, (4) fold-screened nonlinear spline + pairwise/cross-modal
   interaction R-learner, (5) canonicalized shallow LightGBM R-learner, and
   (6, binary) Bernoulli DINA log-odds contrast learner via nested OOF R-loss
   simplex stacking + 1D OOF calibration gate.
5. **Theorem 3.2 Covariate-Shift-Free Pooled Midpoint Reconstruction + Coupled
   Box-Constrained Logit-TMLE Calibration**:
   fits a full stacked prognostic midpoint model on all ``n`` patients using
   effect-residualized targets ``Y - (A - 0.5) * tau``, applies counterfactual-
   weighted 2-parameter logit recalibration (binary), enforces the Theorem 3.2
   rare-outcome feasibility guard strictly on context rows, and solves the exact
   1D monotone shift to match ``(psi_0_TMLE, psi_1_TMLE)`` while preserving
   exact pointwise coherence ``mu1 - mu0 == cate`` and exact query-batch
   independence.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence
import warnings

import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import ElasticNet

from benchmarks.swarm_bench_v1.schema import CausalPrediction, FactualStudy, PatientHistory
from oci.models import dina as dina_mod
from oci.utils.calibration import PlattRecalibration

# Optional integration with @feat-eng's MultimodalLongitudinalFeaturizer
try:
    from oci.swarm_pipeline.featurizer import (  # type: ignore[import-not-found]
        BlockFeatures as _ExternalBlockFeatures,
        MultimodalLongitudinalFeaturizer as _ExternalFeaturizer,
    )
except Exception:  # pragma: no cover - fallback until featurizer.py lands
    _ExternalBlockFeatures = None
    _ExternalFeaturizer = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEGATION_CUES = frozenset(
    {"no", "not", "without", "denies", "denied", "negative", "absent", "none", "free", "never"}
)


# ---------------------------------------------------------------------------
# BlockFeatures container & strictly fold-local fallback featurizer
# ---------------------------------------------------------------------------

@dataclass
class LocalBlockFeatures:
    """Lightweight BlockFeatures mirror compatible with featurizer.BlockFeatures."""

    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]


def _slice_histories(
    histories: tuple[PatientHistory, ...] | None, idx: np.ndarray
) -> tuple[PatientHistory, ...] | None:
    if histories is None:
        return None
    return tuple(histories[int(i)] for i in idx)


def _extract_ts_matrix_fallback(
    histories: tuple[PatientHistory, ...],
    series_keys: list[tuple[str, str]] | None = None,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Generic pre-index trajectory summaries across dynamically discovered channels."""
    if series_keys is None:
        key_set: set[tuple[str, str]] = set()
        for h in histories:
            for kind, mp in (("labs", h.labs), ("vitals", h.vitals), ("pros", h.pros)):
                for k in mp.keys():
                    key_set.add((kind, k))
        series_keys = sorted(key_set)

    n = len(histories)
    # 11 stats per channel: last, first, mean, min, max, std, recency60, slope180, delta, count, t_last
    # + 5 note cadence stats: n_notes, recent_14d, recent_60d, span_days, mean_len
    n_feat = len(series_keys) * 11 + 5
    out = np.full((n, n_feat), np.nan, dtype=np.float64)

    for i, h in enumerate(histories):
        col = 0
        for kind, key in series_keys:
            obs = getattr(h, kind).get(key, ())
            if obs:
                days = np.fromiter((d for d, _ in obs), dtype=np.float64, count=len(obs))
                vals = np.fromiter((v for _, v in obs), dtype=np.float64, count=len(obs))
                order = np.argsort(days)
                days = days[order]
                vals = vals[order]
                last_v = float(vals[-1])
                first_v = float(vals[0])
                mean_v = float(np.mean(vals))
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))
                std_v = float(np.std(vals)) if len(vals) >= 2 else 0.0
                w60 = np.exp(np.clip(days / 60.0, -30.0, 0.0))
                rec60 = float(np.dot(w60, vals) / max(float(np.sum(w60)), 1e-12))
                if len(days) >= 2 and float(np.var(days)) > 1e-8:
                    dc = days - float(np.mean(days))
                    slope = float(np.dot(dc, vals - mean_v) / np.dot(dc, dc)) * 180.0
                else:
                    slope = 0.0
                delta = last_v - first_v
                cnt = float(len(vals))
                t_last = float(-days[-1])
                out[i, col : col + 11] = (
                    last_v, first_v, mean_v, min_v, max_v, std_v, rec60, slope, delta, cnt, t_last
                )
            else:
                out[i, col + 9] = 0.0
            col += 11

        n_notes = len(h.notes)
        out[i, col] = float(n_notes)
        if n_notes > 0:
            ndays = np.fromiter((nt.day for nt in h.notes), dtype=np.float64, count=n_notes)
            nlens = np.fromiter((len(nt.text) for nt in h.notes), dtype=np.float64, count=n_notes)
            out[i, col + 1] = float(np.sum(ndays >= -14.0))
            out[i, col + 2] = float(np.sum(ndays >= -60.0))
            out[i, col + 3] = float(np.max(ndays) - np.min(ndays))
            out[i, col + 4] = float(np.mean(nlens))
        else:
            out[i, col + 1 : col + 5] = 0.0
    return out, series_keys


def _tokenize_with_negation(text: str) -> list[str]:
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
            prev = out[-2]
            out.append(f"{prev}_{tok}")
        if neg_left > 0:
            neg_left -= 1
    return out


class _FallbackBlockFeaturizer:
    """Strictly fold-local block-separated featurizer used if featurizer.py is absent."""

    def __init__(self, max_vocab: int = 240, n_svd: int = 24) -> None:
        self.max_vocab = max_vocab
        self.n_svd = n_svd
        self.has_manual = False
        self.has_history = False
        self.manual_names: list[str] = []
        self.series_keys: list[tuple[str, str]] = []
        self._block_stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0, dtype=np.float64)
        self.tfidf_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self.svd_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.svd_sd: np.ndarray = np.empty(0, dtype=np.float64)
        self.lex_sd: np.ndarray = np.empty(0, dtype=np.float64)

    def _fit_numeric_block(self, key: str, raw: np.ndarray) -> np.ndarray:
        is_nan = ~np.isfinite(raw)
        miss_rate = np.mean(is_nan, axis=0)
        miss_cols = np.where((miss_rate > 0.005) & (miss_rate < 0.995))[0]
        medians = np.zeros(raw.shape[1], dtype=np.float64)
        for j in range(raw.shape[1]):
            valid = raw[~is_nan[:, j], j]
            medians[j] = float(np.median(valid)) if len(valid) > 0 else 0.0
        imp = np.where(is_nan, medians[None, :], raw)
        if len(miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, miss_cols].astype(np.float64)])
        means = np.mean(imp, axis=0)
        stds = np.std(imp, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        self._block_stats[key] = (miss_cols, medians, means, stds)
        return np.clip((imp - means[None, :]) / stds[None, :], -8.0, 8.0)

    def _transform_numeric_block(self, key: str, raw: np.ndarray) -> np.ndarray:
        miss_cols, medians, means, stds = self._block_stats[key]
        is_nan = ~np.isfinite(raw)
        imp = np.where(is_nan, medians[None, :], raw)
        if len(miss_cols) > 0:
            imp = np.hstack([imp, is_nan[:, miss_cols].astype(np.float64)])
        return np.clip((imp - means[None, :]) / stds[None, :], -8.0, 8.0)

    def _history_tfidf(self, histories: tuple[PatientHistory, ...]) -> tuple[np.ndarray, np.ndarray]:
        n = len(histories)
        v = len(self.vocab)
        if v == 0:
            z = np.zeros((n, 0), dtype=np.float64)
            return z, z
        M_all = np.zeros((n, v), dtype=np.float64)
        M_rec = np.zeros((n, v), dtype=np.float64)
        for i, h in enumerate(histories):
            if not h.notes:
                continue
            c_all: Counter[str] = Counter()
            c_rec: Counter[str] = Counter()
            for nt in h.notes:
                toks = _tokenize_with_negation(nt.text)
                w_rec = float(np.exp(np.clip(nt.day / 60.0, -20.0, 0.0)))
                for tok in toks:
                    if tok in self.vocab:
                        c_all[tok] += 1
                        c_rec[tok] += w_rec
            for tok, cnt in c_all.items():
                M_all[i, self.vocab[tok]] = np.log1p(float(cnt))
            for tok, cnt in c_rec.items():
                M_rec[i, self.vocab[tok]] = np.log1p(float(cnt))
        M_all *= self.idf[None, :]
        M_rec *= self.idf[None, :]
        M_all /= np.maximum(np.linalg.norm(M_all, axis=1, keepdims=True), 1e-12)
        M_rec /= np.maximum(np.linalg.norm(M_rec, axis=1, keepdims=True), 1e-12)
        return M_all, M_rec - M_all

    def fit(
        self,
        X_manual: np.ndarray | None,
        histories: tuple[PatientHistory, ...] | None,
        feature_names: tuple[str, ...] | None = None,
    ) -> "_FallbackBlockFeaturizer":
        self.has_manual = X_manual is not None
        self.has_history = histories is not None
        if X_manual is not None:
            raw_m = np.asarray(X_manual, dtype=np.float64)
            self._fit_numeric_block("manual", raw_m)
            base_names = (
                list(feature_names)
                if feature_names and len(feature_names) == raw_m.shape[1]
                else [f"m_{j}" for j in range(raw_m.shape[1])]
            )
            miss_cols = self._block_stats["manual"][0]
            self.manual_names = base_names + [f"{base_names[int(j)]}__isna" for j in miss_cols]
        if histories is not None:
            raw_ts, self.series_keys = _extract_ts_matrix_fallback(histories, None)
            self._fit_numeric_block("longitudinal_ts", raw_ts)
            docs: list[set[str]] = []
            for h in histories:
                tokset: set[str] = set()
                for nt in h.notes:
                    tokset.update(_tokenize_with_negation(nt.text))
                docs.append(tokset)
            n = len(docs)
            df: Counter[str] = Counter()
            for tokset in docs:
                for tok in tokset:
                    df[tok] += 1
            eligible = [
                (cnt, tok)
                for tok, cnt in df.items()
                if cnt >= max(3, int(0.01 * n)) and cnt <= int(0.95 * n)
            ]
            eligible.sort(key=lambda item: (-item[0], item[1]))
            chosen = [tok for _, tok in eligible[: self.max_vocab]]
            self.vocab = {tok: j for j, tok in enumerate(chosen)}
            if chosen:
                df_arr = np.array([df[tok] for tok in chosen], dtype=np.float64)
                self.idf = np.log((n + 1.0) / (df_arr + 1.0)) + 1.0
                M_all, M_delta = self._history_tfidf(histories)
                self.tfidf_mean = np.mean(M_all, axis=0)
                Mc = M_all - self.tfidf_mean[None, :]
                k = min(self.n_svd, Mc.shape[0] - 1, Mc.shape[1])
                if k > 0:
                    G = Mc.T @ Mc
                    evals, evecs = np.linalg.eigh(G)
                    order = np.argsort(evals)[::-1][:k]
                    order = order[evals[order] > 1e-10]
                    proj = evecs[:, order]
                    for j in range(proj.shape[1]):
                        idx = int(np.argmax(np.abs(proj[:, j])))
                        if proj[idx, j] < 0:
                            proj[:, j] *= -1.0
                    self.svd_proj = proj
                    S = Mc @ self.svd_proj
                    s_sd = np.std(S, axis=0)
                    self.svd_sd = np.where(s_sd > 1e-8, s_sd, 1.0)
                else:
                    self.svd_proj = np.zeros((Mc.shape[1], 0), dtype=np.float64)
                    self.svd_sd = np.empty(0, dtype=np.float64)
                lex_raw = np.hstack([Mc, M_delta])
                l_sd = np.std(lex_raw, axis=0)
                self.lex_sd = np.where(l_sd > 1e-8, l_sd, 1.0)
        return self

    def transform(
        self,
        X_manual: np.ndarray | None,
        histories: tuple[PatientHistory, ...] | None,
    ) -> LocalBlockFeatures:
        blocks: dict[str, np.ndarray] = {}
        fnames: dict[str, list[str]] = {}
        order: list[str] = []
        if self.has_manual and X_manual is not None:
            B = self._transform_numeric_block("manual", np.asarray(X_manual, dtype=np.float64))
            blocks["manual"] = B
            fnames["manual"] = list(self.manual_names)
            order.append("manual")
        if self.has_history and histories is not None:
            raw_ts, _ = _extract_ts_matrix_fallback(histories, self.series_keys)
            B_ts = self._transform_numeric_block("longitudinal_ts", raw_ts)
            if B_ts.shape[1] > 0:
                blocks["longitudinal_ts"] = B_ts
                fnames["longitudinal_ts"] = [f"ts_{j}" for j in range(B_ts.shape[1])]
                order.append("longitudinal_ts")
            if self.vocab:
                M_all, M_delta = self._history_tfidf(histories)
                Mc = M_all - self.tfidf_mean[None, :]
                if self.svd_proj.shape[1] > 0:
                    S = np.clip((Mc @ self.svd_proj) / self.svd_sd[None, :], -8.0, 8.0)
                    blocks["text_svd"] = S
                    fnames["text_svd"] = [f"svd_{j}" for j in range(S.shape[1])]
                    order.append("text_svd")
                v = len(self.vocab)
                T_lex = np.clip(Mc / self.lex_sd[:v][None, :], -8.0, 8.0)
                T_tmp = np.clip(M_delta / self.lex_sd[v:][None, :], -8.0, 8.0)
                if T_tmp.shape[1] > 0:
                    blocks["text_temporal"] = T_tmp
                    fnames["text_temporal"] = [f"ttmp_{j}" for j in range(T_tmp.shape[1])]
                    order.append("text_temporal")
                if T_lex.shape[1] > 0:
                    blocks["text_lexical"] = T_lex
                    fnames["text_lexical"] = [f"tlex_{j}" for j in range(T_lex.shape[1])]
                    order.append("text_lexical")
        return LocalBlockFeatures(blocks=blocks, feature_names=fnames, block_order=tuple(order))


def _sanitize_block_features(bf: Any) -> LocalBlockFeatures:
    """Normalize any BlockFeatures-like object into ordered non-empty finite float64 blocks."""
    raw_blocks: Mapping[str, np.ndarray] = bf.blocks
    raw_names: Mapping[str, list[str]] = getattr(bf, "feature_names", {})
    raw_order: Sequence[str] = getattr(bf, "block_order", tuple(raw_blocks.keys()))

    # Preferred protection order: manual -> longitudinal_ts -> text_numeric -> text_svd -> text_temporal -> text_lexical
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
    return LocalBlockFeatures(blocks=blocks, feature_names=fnames, block_order=tuple(ordered_keys))


# ---------------------------------------------------------------------------
# Swap-symmetric stratified CV splitting & invariance helpers
# ---------------------------------------------------------------------------

def _swap_symmetric_folds(
    A: np.ndarray,
    n_folds: int,
    seed: int,
    Y_bin: np.ndarray | None = None,
) -> np.ndarray:
    """Stratified K-fold assignment bit-for-bit invariant under A -> 1 - A."""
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
    """Permutation-invariant sort keys strictly from training-fold columns."""
    p = X.shape[1]
    keys: list[tuple[float, ...]] = []
    for j in range(p):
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
    """Fold-local binary sign canonicalization + canonical column ordering for trees.

    Guarantees exact column-permutation invariance and binary {0, 1} flip invariance
    for LightGBM without any label or query leakage.
    """

    def __init__(self, max_cols_per_block: int = 40) -> None:
        self.max_cols_per_block = max_cols_per_block
        self.keep_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self.flip_mask: np.ndarray = np.empty(0, dtype=np.float64)
        self.col_order: np.ndarray = np.empty(0, dtype=np.int64)

    def fit_transform(
        self,
        X_blocks: list[np.ndarray],
        scores: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select up to max_cols_per_block per block, canonicalize binary sign, sort cols."""
        parts: list[np.ndarray] = []
        keep_global: list[int] = []
        offset = 0
        for B in X_blocks:
            p_b = B.shape[1]
            if p_b == 0:
                continue
            if p_b > self.max_cols_per_block and scores is not None:
                sc_b = scores[offset : offset + p_b]
                # Canonicalize binary cols temporarily so tie-breaking key is flip-invariant
                B_tmp = B.copy()
                for j in range(p_b):
                    if _is_binary_col(B_tmp[:, j]):
                        vals = np.unique(np.round(B_tmp[:, j], 8))
                        if len(vals) == 2 and np.mean(B_tmp[:, j] == vals[1]) > 0.5 + 1e-12:
                            B_tmp[:, j] *= -1.0
                ckeys = _canonical_col_keys(B_tmp)
                order_b = sorted(range(p_b), key=lambda j: (-round(float(sc_b[j]), 7), ckeys[j]))
                chosen = order_b[: self.max_cols_per_block]
            else:
                chosen = list(range(p_b))
            keep_global.extend(offset + j for j in chosen)
            parts.append(B[:, chosen])
            offset += p_b

        if not parts:
            self.keep_idx = np.empty(0, dtype=np.int64)
            self.flip_mask = np.empty(0, dtype=np.float64)
            self.col_order = np.empty(0, dtype=np.int64)
            return np.zeros((X_blocks[0].shape[0], 0), dtype=np.float64)

        X_sel = np.hstack(parts)
        self.keep_idx = np.asarray(keep_global, dtype=np.int64)
        p = X_sel.shape[1]
        flip = np.ones(p, dtype=np.float64)
        for j in range(p):
            col = X_sel[:, j]
            if _is_binary_col(col):
                u = np.unique(np.round(col, 8))
                if len(u) == 2:
                    frac_hi = float(np.mean(np.abs(col - u[1]) < 1e-6))
                    if frac_hi > 0.5 + 1e-12:
                        flip[j] = -1.0
        self.flip_mask = flip
        X_c = X_sel * flip[None, :]
        keys = _canonical_col_keys(X_c)
        self.col_order = np.asarray(sorted(range(p), key=lambda j: keys[j]), dtype=np.int64)
        return X_c[:, self.col_order]

    def transform(self, X_blocks: list[np.ndarray]) -> np.ndarray:
        if len(self.keep_idx) == 0:
            n = X_blocks[0].shape[0] if X_blocks else 0
            return np.zeros((n, 0), dtype=np.float64)
        X_all = np.hstack([B for B in X_blocks if B.shape[1] > 0])
        X_c = X_all[:, self.keep_idx] * self.flip_mask[None, :]
        return X_c[:, self.col_order]


# ---------------------------------------------------------------------------
# Exact Single-Block & Multi-Block FWL Joint-Hat LOO-CV Ridge (Theorems 4.1-4.3, Lemma 4.3)
# ---------------------------------------------------------------------------

def _fit_ridge_loocv_single(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    lam_grid: np.ndarray | None = None,
    allow_null: bool = True,
) -> tuple[float, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Exact weighted LOO-CV Ridge with unpenalized intercept and optional null (lam=inf).

    Returns (intercept, coef, best_lam, best_loo, h_feat_diag, yhat_centered_weighted).
    """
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

    # Null (lam = inf) LOO MSE
    null_resid = yc / np.maximum(1.0 - h0, 1e-6)
    null_loo = float(np.sum(null_resid**2) / w_sum)
    if p == 0:
        return y_mean, np.zeros(0, dtype=np.float64), float("inf"), null_loo, np.zeros(n), np.zeros(n)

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
        if np.isfinite(best_lam):
            coef = Xc.T @ (U @ (uty / (evals + best_lam)))
        else:
            coef = np.zeros(p, dtype=np.float64)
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
        if np.isfinite(best_lam):
            coef = V @ (xty / (evals + best_lam))
        else:
            coef = np.zeros(p, dtype=np.float64)

    intercept = float(y_mean - np.dot(x_mean, coef))
    return intercept, coef, best_lam, best_loo, best_h, best_yhat


@dataclass
class BlockFWLRidgeModel:
    """Fitted Multi-Block FWL Ridge model with separate block penalties."""

    block_order: tuple[str, ...]
    intercept: float
    block_means: list[np.ndarray]
    fwl_projs: list[np.ndarray | None]  # projection C_m from block 0 to block m
    coefs: list[np.ndarray]
    lambdas: list[float]
    loo_mse: float
    primary_fwl: bool

    def predict(self, bf: LocalBlockFeatures) -> np.ndarray:
        n = bf.blocks[self.block_order[0]].shape[0]
        pred = np.full(n, self.intercept, dtype=np.float64)
        B0_c: np.ndarray | None = None
        for m, key in enumerate(self.block_order):
            Bm = bf.blocks[key]
            Bm_c = Bm - self.block_means[m][None, :]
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
    """Exact Lemma 4.3 joint-hat LOO-CV MSE for orthogonalized extra blocks B_list.

    Uses primal P x P Cholesky when active P <= n and exact dual n x n Cholesky
    identity e_loo_i = (A^{-1} r1)_i / ((A^{-1})_{ii} - h_base_i) when P > n.
    """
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
            L, lower = cho_factor(G, lower=True, check_finite=False)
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

    # Dual n x n exact identity: A = I + sum_m (1/lam_m) K_m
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
    bf: LocalBlockFeatures,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    allow_null_primary: bool = True,
    extra_block_improve_tol: float = 1e-3,
) -> BlockFWLRidgeModel:
    """Exact Multi-Block FWL Ridge with Lemma 4.3 Joint-Hat LOO-CV."""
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

    # Symmetric non-manual multi-block path (e.g. longitudinal_text_only where all blocks are unstructured):
    # Do NOT force longitudinal_ts (110d) as an FWL-projected anchor when text_lexical/text_svd may dominate!
    has_protected_primary = order[0] in ("manual", "base")
    if len(order) > 1 and not has_protected_primary:
        null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / w_sum)
        n_blk = len(B_weighted)
        blk_lams = [float("inf")] * n_blk
        K_cache_sym: list[np.ndarray | None] = [None] * n_blk
        best_loo = null_loo
        best_coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_weighted]
        lam_grid_sym = np.geomspace(0.5, 1e5, 9) * scale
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
                    if loo < bm_loo * (1.0 - extra_block_improve_tol if (allow_null_primary and not np.isfinite(bm_lam)) else 1.0):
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
                    if loo < bm_loo * (1.0 - extra_block_improve_tol if (allow_null_primary and not np.isfinite(bm_lam)) else 1.0):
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
                lam_grid_j = np.geomspace(1.0, 1e5, 6) * scale
                for pass_idx in range(2):
                    changed = False
                    for m in helpful:
                        if pass_idx == 0 and m == b_m:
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
                            changed = True
                    if not changed:
                        break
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

    # Step 1: Fit primary protected block (Block 0 = manual/base) with exact LOO-CV
    b0_int, c0, lam0, loo0, h_f0, yhat0 = _fit_ridge_loocv_single(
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

    # Step 2: FWL orthogonalize blocks 1..M-1 against Block 0 when Block 0 is low-rank (< 0.4 n)
    B0_w = B_weighted[0]
    p0 = B0_w.shape[1]
    use_fwl = (0 < p0 <= int(0.4 * n))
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

    # Step 3a: Fast exact Lemma 4.3 standalone eigendecomposition per extra block
    lam_grid_ext = np.geomspace(0.5, 1e5, 9) * scale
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
                if loo < best_m_loo * (1.0 - extra_block_improve_tol if not np.isfinite(best_m_lam) else 1.0):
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
                if loo < best_m_loo * (1.0 - extra_block_improve_tol if not np.isfinite(best_m_lam) else 1.0):
                    best_m_loo = loo
                    best_m_lam = float(lam)
            if np.isfinite(best_m_lam):
                best_m_coef = V @ (btr / (evals + best_m_lam))
        if np.isfinite(best_m_lam):
            standalone_best.append((best_m_loo, m, best_m_lam, best_m_coef))

    # Step 3b: Initialize from best single helpful block; if >=2 helpful blocks, run crisp joint LOO-CV
    if standalone_best:
        standalone_best.sort(key=lambda item: item[0])
        b_loo, b_m, b_lam, b_coef = standalone_best[0]
        ext_lams[b_m] = b_lam
        best_loo = b_loo
        best_ext_coefs[b_m] = b_coef

        if len(standalone_best) >= 2:
            helpful_blocks = [item[1] for item in standalone_best]
            lam_grid_joint = np.geomspace(1.0, 1e5, 6) * scale
            # Greedy forward addition + 1 refinement pass over helpful blocks
            for pass_idx in range(2):
                changed = False
                for m in helpful_blocks:
                    if pass_idx == 0 and m == b_m:
                        continue
                    cur_lam = ext_lams[m]
                    cand_lams = [float("inf")] + [float(x) for x in lam_grid_joint]
                    best_m_loo = best_loo
                    best_m_lam = cur_lam
                    best_m_all_coefs = best_ext_coefs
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
                            best_m_all_coefs = t_coefs
                    if best_m_lam != cur_lam:
                        ext_lams[m] = best_m_lam
                        best_loo = best_m_loo
                        best_ext_coefs = best_m_all_coefs
                        changed = True
                if not changed:
                    break

    # If Block 0 wasn't orthogonalized (high-dim Block 0), refit joint coefs cleanly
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


# ---------------------------------------------------------------------------
# L2 & Block-Penalized Newton Logistic Regression (exact swap & perm invariant)
# ---------------------------------------------------------------------------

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

    # Fast L-BFGS-B for high-dimensional designs (p > 64) avoids O(p^3) Hessian Cholesky
    if p > 64:
        res = minimize(
            obj_and_grad,
            beta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max(20, int(max_iter)), "gtol": 1e-4, "ftol": 1e-8},
        )
        b_sol = res.x if np.all(np.isfinite(res.x)) else beta
        return float(b_sol[0]), b_sol[1:].copy()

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
    c_grid: tuple[float, ...] = (200.0, 40.0, 8.0, 1.5, 0.3),
) -> tuple[float, np.ndarray, float]:
    """Select global penalty scale c via swap- & perm-invariant internal CV log-loss."""
    p = X.shape[1]
    if p == 0 or float(np.std(y)) < 1e-12:
        b0, w = _fit_penalized_logistic_newton(X, y, 1.0)
        return b0, w, 1.0
    ratio = np.ones(p, dtype=np.float64) if pen_ratio is None else np.asarray(pen_ratio, dtype=np.float64)
    uniq = np.unique(folds)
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
                tr = folds != k
                va = folds == k
                b0, w = _fit_penalized_logistic_newton(X[tr], y[tr], pen, max_iter=22, init_beta=warm[ki])
                warm[ki] = np.concatenate(([b0], w))
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_c = c
    b0, w = _fit_penalized_logistic_newton(X, y, best_c * ratio, max_iter=38)
    return b0, w, best_c


@dataclass
class BlockFWLLogisticModel:
    """Block-FWL penalized logistic regression using ridge-selected block ratios."""

    block_order: tuple[str, ...]
    active_blocks: tuple[int, ...]
    block_means: list[np.ndarray]
    fwl_projs: list[np.ndarray | None]
    primary_fwl: bool
    intercept: float
    coef: np.ndarray

    def _design(self, bf: LocalBlockFeatures) -> np.ndarray:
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

    def predict_proba(self, bf: LocalBlockFeatures) -> np.ndarray:
        X = self._design(bf)
        if X.shape[1] == 0:
            p = float(expit(np.clip(self.intercept, -30.0, 30.0)))
            return np.full(X.shape[0], p, dtype=np.float64)
        return np.clip(expit(np.clip(self.intercept + X @ self.coef, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)


def _fit_block_fwl_logistic(
    bf: LocalBlockFeatures,
    y: np.ndarray,
    inner_folds: np.ndarray,
) -> BlockFWLLogisticModel:
    """Select active blocks & variance-matched penalties via Block-FWL Ridge, then fit Block-Logistic."""
    ridge_m = _fit_block_fwl_ridge(bf, y, allow_null_primary=False)
    active = tuple(
        m for m, lam in enumerate(ridge_m.lambdas) if np.isfinite(lam) and bf.blocks[bf.block_order[m]].shape[1] > 0
    )
    if not active:
        active = (0,)
    # Logistic Hessian variance p*(1-p) is ~0.22x linear MSE variance:
    # scale each block's exact ridge penalty directly by 0.22 (preserving absolute shrinkage!)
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
    # Search multiplier grid centered on theoretical scale, including stronger shrinkage (12x)
    # to prevent Candes-Sur high-dim logistic MLE logit inflation!
    c_grid_use = (10.0, 2.5, 0.65) if X_des.shape[1] > 120 else (12.0, 3.5, 1.1, 0.35)
    b0, w, _ = _fit_l2_logistic_cv(
        X_des, y, inner_folds, pen_ratio=pen_base, c_grid=c_grid_use
    )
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
# Sparse / Adaptive Linear & Screened Logistic Learners (Gate 5 & High-Dim Text)
# ---------------------------------------------------------------------------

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
    Xc = X - xm[None, :]
    yc = y - ym
    prod = (w * yc)[:, None] * Xc
    num = np.abs(np.sum(prod, axis=0))
    den = np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
    return num / den


def _fit_weighted_elasticnet_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l1_ratio: float = 0.75,
) -> tuple[float, np.ndarray]:
    """Strictly convex weighted ElasticNet tuned by internal CV (exact perm/flip/swap invariant)."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    y_mean = float((w @ y) / w_sum)
    if p == 0 or float(np.std(y)) < 1e-12:
        return y_mean, np.zeros(p, dtype=np.float64)

    # When ultra-wide (> 220 cols), screen top 140 strictly INSIDE each inner fold (zero post-selection optimism!)
    if p > 220:
        uniq = np.unique(inner_folds)
        if len(uniq) >= 2:
            fold_sels: dict[int, np.ndarray] = {}
            corr_max = 0.0
            for k in uniq:
                tr = inner_folds != k
                sc_k = _univariate_t_scores(X[tr], y[tr], sample_weight=w[tr])
                sel_k = np.argsort(-np.round(sc_k, 8), kind="mergesort")[:140]
                fold_sels[int(k)] = sel_k
                Xtk = X[tr][:, sel_k]
                wtk = w[tr]
                ws_k = float(np.sum(wtk))
                xmk = (wtk @ Xtk) / ws_k
                ymk = float((wtk @ y[tr]) / ws_k)
                cm = float(np.max(np.abs((Xtk - xmk[None, :]).T @ (wtk * (y[tr] - ymk))))) / max(ws_k * l1_ratio, 1e-12)
                if cm > corr_max:
                    corr_max = cm
            if corr_max < 1e-10:
                return y_mean, np.zeros(p, dtype=np.float64)
            alpha_grid = corr_max * np.geomspace(0.80, 0.025, 7)
            yc = y - y_mean
            best_loss = float(np.sum(w * (yc**2)) / w_sum)
            best_alpha = float("inf")
            fold_models: dict[int, ElasticNet] = {
                int(k): ElasticNet(
                    alpha=float(alpha_grid[0]),
                    l1_ratio=l1_ratio,
                    fit_intercept=True,
                    max_iter=800,
                    tol=1e-5,
                    warm_start=True,
                )
                for k in uniq
            }
            for alpha in alpha_grid:
                oof = np.empty(n, dtype=np.float64)
                for k in uniq:
                    tr = inner_folds != k
                    va = inner_folds == k
                    sel_k = fold_sels[int(k)]
                    en = fold_models[int(k)]
                    en.alpha = float(alpha)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        en.fit(X[tr][:, sel_k], y[tr], sample_weight=w[tr])
                    oof[va] = en.predict(X[va][:, sel_k])
                loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
                if loss < best_loss:
                    best_loss = loss
                    best_alpha = float(alpha)
            if not np.isfinite(best_alpha):
                return y_mean, np.zeros(p, dtype=np.float64)
            sc_full = _univariate_t_scores(X, y, sample_weight=w)
            sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:140]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                en_full = ElasticNet(
                    alpha=best_alpha, l1_ratio=l1_ratio, fit_intercept=True, max_iter=1500, tol=1e-6
                )
                en_full.fit(X[:, sel_full], y, sample_weight=w)
            w_full = np.zeros(p, dtype=np.float64)
            w_full[sel_full] = np.asarray(en_full.coef_, dtype=np.float64)
            return float(en_full.intercept_), w_full

    xm = (w @ X) / w_sum
    Xc = X - xm[None, :]
    yc = y - y_mean
    # Exact alpha_max where all coefficients hit 0 (invariant to perm/flip/swap)
    corr_max = float(np.max(np.abs(Xc.T @ (w * yc)))) / max(w_sum * l1_ratio, 1e-12)
    if corr_max < 1e-10:
        return y_mean, np.zeros(p, dtype=np.float64)

    alpha_grid = corr_max * np.geomspace(0.80, 0.02, 7)
    uniq = np.unique(inner_folds)
    best_loss = float(np.sum(w * (yc**2)) / w_sum)
    best_alpha = float("inf")

    if len(uniq) >= 2:
        # Warm-start ElasticNet along descending alpha path per inner fold (5-10x faster!)
        fold_models: dict[int, ElasticNet] = {
            int(k): ElasticNet(
                alpha=float(alpha_grid[0]),
                l1_ratio=l1_ratio,
                fit_intercept=True,
                max_iter=1000,
                tol=1e-5,
                warm_start=True,
            )
            for k in uniq
        }
        for alpha in alpha_grid:
            oof = np.empty(n, dtype=np.float64)
            for k in uniq:
                tr = inner_folds != k
                va = inner_folds == k
                en = fold_models[int(k)]
                en.alpha = float(alpha)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    en.fit(X[tr], y[tr], sample_weight=w[tr])
                oof[va] = en.predict(X[va])
            loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
            if loss < best_loss:
                best_loss = loss
                best_alpha = float(alpha)
    else:
        best_alpha = float(alpha_grid[len(alpha_grid) // 2])

    if not np.isfinite(best_alpha):
        return y_mean, np.zeros(p, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        en_full = ElasticNet(
            alpha=best_alpha,
            l1_ratio=l1_ratio,
            fit_intercept=True,
            max_iter=2000,
            tol=1e-7,
        )
        en_full.fit(X, y, sample_weight=w)
    return float(en_full.intercept_), np.asarray(en_full.coef_, dtype=np.float64)


def _fit_screened_weighted_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    k_grid: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fold-local orthogonal-t screened weighted LOO-CV Ridge (exact perm/flip/swap invariant).

    Evaluates K in {0} U {k in k_grid : k < p} U {p} strictly via inner-fold CV to prevent
    post-selection optimism on nulls while isolating sparse modifiers in high dimensions.
    """
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(
        np.asarray(sample_weight, dtype=np.float64), 1e-12
    )
    w_sum = float(np.sum(w))
    y_mean = float((w @ y) / w_sum)
    if p == 0 or float(np.std(y)) < 1e-12:
        return np.empty(0, dtype=np.int64), y_mean, np.empty(0, dtype=np.float64)

    # Cap screened subset size at 40 (dense Block-FWL handles full p without inner-CV cost)
    ks = [0] + sorted({k for k in k_grid if 0 < k < p}) + ([p] if p <= 48 else [])
    uniq = np.unique(inner_folds)
    if len(uniq) < 2:
        b0, coef, _, _, _, _ = _fit_ridge_loocv_single(X, y, sample_weight=w, allow_null=True)
        return np.arange(p, dtype=np.int64), b0, coef

    fold_ranks: dict[int, np.ndarray] = {}
    for ik in uniq:
        itr = inner_folds != ik
        sc = _univariate_t_scores(X[itr], y[itr], sample_weight=w[itr])
        fold_ranks[int(ik)] = np.argsort(-np.round(sc, 8), kind="mergesort")

    # Baseline k=0 (constant weighted mean per inner fold)
    oof_0 = np.empty(n, dtype=np.float64)
    for ik in uniq:
        itr = inner_folds != ik
        iva = inner_folds == ik
        oof_0[iva] = float((w[itr] @ y[itr]) / np.sum(w[itr]))
    best_loss = float(np.sum(w * ((y - oof_0) ** 2)) / w_sum)
    best_k = 0

    for topk in ks[1:]:
        oof = np.empty(n, dtype=np.float64)
        for ik in uniq:
            itr = inner_folds != ik
            iva = inner_folds == ik
            sel = fold_ranks[int(ik)][:topk]
            b0_i, c_i, _, _, _, _ = _fit_ridge_loocv_single(
                X[itr][:, sel], y[itr], sample_weight=w[itr], allow_null=True
            )
            oof[iva] = b0_i + X[iva][:, sel] @ c_i
        loss = float(np.sum(w * ((y - oof) ** 2)) / w_sum)
        if loss < best_loss * 0.999:
            best_loss = loss
            best_k = topk

    if best_k == 0:
        return np.empty(0, dtype=np.int64), y_mean, np.empty(0, dtype=np.float64)

    sc_full = _univariate_t_scores(X, y, sample_weight=w)
    sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:best_k]
    b0_f, c_f, _, _, _, _ = _fit_ridge_loocv_single(
        X[:, sel_full], y, sample_weight=w, allow_null=True
    )
    return sel_full, b0_f, c_f


def _fit_smooth_screened_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    k_grid: tuple[int, ...] = (2, 4, 8, 16, 28),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Smooth inner-CV screened weighted Ridge (NO discontinuous k=0 cliff!).

    Returns ``(sel_full, b0, coef, oof_best)`` where ``oof_best`` is the strictly
    out-of-inner-fold prediction vector for the selected ``best_k`` (zero post-selection
    optimism when stacking across multiple feature blocks).
    """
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
            itr = inner_folds != ik
            iva = inner_folds == ik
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
    bf_tr: LocalBlockFeatures,
    bf_va: LocalBlockFeatures,
    bf_q: LocalBlockFeatures,
    y_tr: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block-aware smooth inner-CV screened Ridge + honest inner-CV convex block stacking.

    Each block selects its own smooth sparsity level ``k_b in (2, 4, 8, 16, 28)`` without
    a discontinuous ``k=0`` cliff, then blocks are combined strictly using their out-of-inner-fold
    predictions (ZERO post-selection optimism, ZERO noise-block pollution!).
    """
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
        Xb_va = bf_va.blocks[bk]
        Xb_q = bf_q.blocks[bk]
        if Xb_tr.shape[1] <= 12:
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
            b0_f, c_f, _, _, _, _ = _fit_ridge_loocv_single(
                Xb_tr, y_tr, sample_weight=w, allow_null=False
            )
            oof_list.append(oof_b)
            tr_list.append(b0_f + Xb_tr @ c_f)
            va_list.append(b0_f + Xb_va @ c_f)
            q_list.append(b0_f + Xb_q @ c_f)
        else:
            sel, b0_f, c_f, oof_b = _fit_smooth_screened_ridge_cv(
                Xb_tr, y_tr, inner_folds, sample_weight=w, k_grid=(2, 4, 8, 16, 28)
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

    # Convex simplex stacking across blocks using strictly out-of-inner-fold predictions
    OOF_mat = np.column_stack(oof_list)
    wb = _solve_simplex_weights_mse(OOF_mat, y_tr, sample_weight=w, l2_reg=1e-4)
    p_tr = np.column_stack(tr_list) @ wb
    p_va = np.column_stack(va_list) @ wb
    p_q = np.column_stack(q_list) @ wb
    return p_tr, p_va, p_q


def _fit_nl_screened_ridge_smooth(
    Xp_tr: np.ndarray,
    Xp_va: np.ndarray,
    Xp_q: np.ndarray,
    y_tr: np.ndarray,
    inner_folds: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth inner-CV screened [linear, symmetric splines, all 2-way pairs] Ridge (NO k=0 cliff)."""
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
        F_tr, y_tr, inner_folds, sample_weight=w, k_grid=(2, 4, 8, 16)
    )
    if len(sel) == 0:
        return (
            np.full(n_tr, b0, dtype=np.float64),
            np.full(Xp_va.shape[0], b0, dtype=np.float64),
            np.full(Xp_q.shape[0], b0, dtype=np.float64),
        )
    return b0 + F_tr[:, sel] @ coef, b0 + F_va[:, sel] @ coef, b0 + F_q[:, sel] @ coef


def _fit_screened_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    k_grid: tuple[int, ...] = (10, 24, 48),
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fold-local screened L2-Logistic (selects top-K by training-fold |t| inside inner CV)."""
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
                tr = inner_folds != k
                va = inner_folds == k
                sel = fold_ranks[int(k)][:topk]
                b0, w = _fit_penalized_logistic_newton(X[tr][:, sel], y[tr], 5.0)
                oof[va] = expit(np.clip(b0 + X[va][:, sel] @ w, -30.0, 30.0))
            oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
            ll = float(np.mean(-(y * np.log(oof_c) + (1.0 - y) * np.log1p(-oof_c))))
            if ll < best_ll:
                best_ll = ll
                best_k = topk
    sc_full = _univariate_t_scores(X, y)
    sel_full = np.argsort(-np.round(sc_full, 8), kind="mergesort")[:best_k]
    b0, w, _ = _fit_l2_logistic_cv(X[:, sel_full], y, inner_folds, c_grid=(30.0, 6.0, 1.2, 0.25))
    return sel_full, b0, w


# ---------------------------------------------------------------------------
# Nonlinear Splines + Screened 2-Way / Cross-Modal Interactions (Exact Invariant)
# ---------------------------------------------------------------------------

def _build_symmetric_spline_features(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    cont_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric nonlinear basis (z^2, sym/anti hinges at +-0.75) for continuous columns.

    Strictly invariant to sign flip z -> -z (even terms unchanged, odd terms negated)
    and column permutation, with standardization fitted strictly on X_tr.
    """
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

    def _basis_one(z: np.ndarray) -> np.ndarray:
        hp = np.maximum(0.0, z - 0.75)
        hm = np.maximum(0.0, -z - 0.75)
        return np.column_stack([z * z, hp + hm, hp - hm])

    for j in cont_cols:
        B_tr = _basis_one(X_tr[:, int(j)])
        mu = np.mean(B_tr, axis=0)
        sd = np.std(B_tr, axis=0)
        keep = sd > 1e-6
        if not np.any(keep):
            continue
        B_va = _basis_one(X_va[:, int(j)])
        B_q = _basis_one(X_q[:, int(j)])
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


def _select_compact_pool_indices(
    bf_tr: LocalBlockFeatures,
    y_scores: np.ndarray,
    a_scores: np.ndarray | None = None,
    max_total: int = 36,
) -> tuple[list[tuple[str, int]], np.ndarray]:
    """Select compact pool across blocks (all manual if <=36, plus top ts/num/svd) for interactions."""
    pool: list[tuple[str, int]] = []
    offset = 0
    block_offsets: dict[str, int] = {}
    for k in bf_tr.block_order:
        block_offsets[k] = offset
        offset += bf_tr.blocks[k].shape[1]

    comb = y_scores.copy()
    if a_scores is not None:
        comb = np.maximum(comb, a_scores)

    budgets = {"manual": 36, "longitudinal_ts": 14, "text_numeric": 8, "text_svd": 8}
    for k in bf_tr.block_order:
        if k not in budgets and len(pool) >= max_total:
            continue
        B = bf_tr.blocks[k]
        p_b = B.shape[1]
        if p_b == 0:
            continue
        rem = max_total - len(pool)
        if rem <= 0:
            break
        cap = min(budgets.get(k, 6), rem)
        if p_b <= cap:
            chosen = list(range(p_b))
        else:
            sc = comb[block_offsets[k] : block_offsets[k] + p_b]
            chosen = list(np.argsort(-np.round(sc, 8), kind="mergesort")[:cap])
        for j in chosen:
            pool.append((k, int(j)))

    if not pool:
        return [], np.zeros((bf_tr.blocks[bf_tr.block_order[0]].shape[0], 0), dtype=np.float64)
    X_pool = np.column_stack([bf_tr.blocks[k][:, j] for k, j in pool])
    return pool, X_pool


def _extract_pool_matrix(bf: LocalBlockFeatures, pool: list[tuple[str, int]]) -> np.ndarray:
    n = bf.blocks[bf.block_order[0]].shape[0]
    if not pool:
        return np.zeros((n, 0), dtype=np.float64)
    return np.column_stack([bf.blocks[k][:, j] for k, j in pool])


def _screen_nonlinear_and_pairs(
    X_pool_tr: np.ndarray,
    X_pool_va: np.ndarray,
    X_pool_q: np.ndarray,
    resid_tr: np.ndarray,
    *,
    ortho_weight_tr: np.ndarray | None = None,
    max_selected: int = 24,
    min_t_score: float = 1.6,
    t_log_mult: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen symmetric splines + all 2-way pairs against residual (strictly fold-local).

    When ``ortho_weight_tr`` (W_res = A - e) is supplied, computes Neyman-orthogonal
    sandwich t-statistic on ``resid_tr * W_res * feat`` (for CATE discovery).
    Otherwise computes standard robust t-statistic against ``resid_tr`` (for nuisances).
    """
    n_tr, d = X_pool_tr.shape
    n_va, n_q = X_pool_va.shape[0], X_pool_q.shape[0]
    if d == 0:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )

    # 1. Symmetric univariate splines on continuous pool columns
    cont_cols = np.array([j for j in range(d) if not _is_binary_col(X_pool_tr[:, j])], dtype=np.int64)
    S_tr, S_va, S_q = _build_symmetric_spline_features(X_pool_tr, X_pool_va, X_pool_q, cont_cols)

    # 2. All pairwise products z_i * z_j (i < j) in compact pool (d <= 28 => <= 378 pairs)
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    if pairs:
        ii = np.array([p[0] for p in pairs], dtype=np.int64)
        jj = np.array([p[1] for p in pairs], dtype=np.int64)
        P_tr = X_pool_tr[:, ii] * X_pool_tr[:, jj]
        p_mu = np.mean(P_tr, axis=0)
        p_sd = np.std(P_tr, axis=0)
        valid_p = p_sd > 1e-6
        if np.any(valid_p):
            ii, jj = ii[valid_p], jj[valid_p]
            p_mu, p_sd = p_mu[valid_p], p_sd[valid_p]
            P_tr = np.clip((P_tr[:, valid_p] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
            P_va = np.clip((X_pool_va[:, ii] * X_pool_va[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
            P_q = np.clip((X_pool_q[:, ii] * X_pool_q[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
        else:
            P_tr = np.zeros((n_tr, 0), dtype=np.float64)
            P_va = np.zeros((n_va, 0), dtype=np.float64)
            P_q = np.zeros((n_q, 0), dtype=np.float64)
    else:
        P_tr = np.zeros((n_tr, 0), dtype=np.float64)
        P_va = np.zeros((n_va, 0), dtype=np.float64)
        P_q = np.zeros((n_q, 0), dtype=np.float64)

    C_tr = np.hstack([S_tr, P_tr]) if (S_tr.shape[1] and P_tr.shape[1]) else (S_tr if S_tr.shape[1] else P_tr)
    C_va = np.hstack([S_va, P_va]) if (S_va.shape[1] and P_va.shape[1]) else (S_va if S_va.shape[1] else P_va)
    C_q = np.hstack([S_q, P_q]) if (S_q.shape[1] and P_q.shape[1]) else (S_q if S_q.shape[1] else P_q)

    if C_tr.shape[1] == 0:
        return C_tr, C_va, C_q

    # Score candidates by robust sandwich |t|-stat with multiple-testing threshold (Thm 2.4)
    eff_target = resid_tr * ortho_weight_tr if ortho_weight_tr is not None else resid_tr
    prod = eff_target[:, None] * C_tr
    t_stats = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
    n_cand = C_tr.shape[1]
    eff_min_t = max(float(min_t_score), float(np.sqrt(t_log_mult * np.log(max(n_cand, 2)))))
    keep_idx = np.where(t_stats >= eff_min_t)[0]
    if len(keep_idx) == 0:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    order = keep_idx[np.argsort(-np.round(t_stats[keep_idx], 8), kind="mergesort")][:max_selected]
    return C_tr[:, order], C_va[:, order], C_q[:, order]


# ---------------------------------------------------------------------------
# Simplex Super-Learner Stacking (Strictly Proper Scoring Rules, Nested CV)
# ---------------------------------------------------------------------------

def _build_all_pairs_features(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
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
    P_tr = np.clip((P_tr[:, valid] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
    P_va = np.clip((X_va[:, ii] * X_va[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
    P_q = np.clip((X_q[:, ii] * X_q[:, jj] - p_mu[None, :]) / p_sd[None, :], -8.0, 8.0)
    return P_tr, P_va, P_q


def _fit_honest_nonlinear_pair_r(
    Xp_tr: np.ndarray,
    Xp_va: np.ndarray,
    Xp_q: np.ndarray,
    y_r_tr: np.ndarray,
    w_r_tr: np.ndarray,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly honest (zero post-selection LOO optimism!) nonlinear spline + pairwise R-learners.

    Returns (dense_tr, dense_va, dense_q, sparse_tr, sparse_va, sparse_q).
    """
    n_tr, d = Xp_tr.shape
    w_mean = float((w_r_tr @ y_r_tr) / max(float(np.sum(w_r_tr)), 1e-12))
    if d == 0:
        z_tr = np.full(n_tr, w_mean, dtype=np.float64)
        z_va = np.full(Xp_va.shape[0], w_mean, dtype=np.float64)
        z_q = np.full(Xp_q.shape[0], w_mean, dtype=np.float64)
        return z_tr, z_va, z_q, z_tr.copy(), z_va.copy(), z_q.copy()

    cont_cols = np.array([j for j in range(d) if not _is_binary_col(Xp_tr[:, j])], dtype=np.int64)
    S_tr, S_va, S_q = _build_symmetric_spline_features(Xp_tr, Xp_va, Xp_q, cont_cols)
    P_tr, P_va, P_q = _build_all_pairs_features(Xp_tr, Xp_va, Xp_q)

    # 1. Exact honest Multi-Block FWL Ridge over ALL (unscreened!) [lin, splines, pairs]
    b_tr_dict: dict[str, np.ndarray] = {"lin": Xp_tr}
    b_va_dict: dict[str, np.ndarray] = {"lin": Xp_va}
    b_q_dict: dict[str, np.ndarray] = {"lin": Xp_q}
    order = ["lin"]
    if S_tr.shape[1] > 0:
        b_tr_dict["splines"] = S_tr
        b_va_dict["splines"] = S_va
        b_q_dict["splines"] = S_q
        order.append("splines")
    if P_tr.shape[1] > 0:
        b_tr_dict["pairs"] = P_tr
        b_va_dict["pairs"] = P_va
        b_q_dict["pairs"] = P_q
        order.append("pairs")
    bf_tr = LocalBlockFeatures(b_tr_dict, {k: [] for k in order}, tuple(order))
    bf_va = LocalBlockFeatures(b_va_dict, {k: [] for k in order}, tuple(order))
    bf_q = LocalBlockFeatures(b_q_dict, {k: [] for k in order}, tuple(order))
    m_dense = _fit_block_fwl_ridge(
        bf_tr, y_r_tr, sample_weight=w_r_tr, allow_null_primary=True, extra_block_improve_tol=2e-3
    )
    dense_tr = m_dense.predict(bf_tr)
    dense_va = m_dense.predict(bf_va)
    dense_q = m_dense.predict(bf_q)

    # 2. Sparse Weighted ElasticNet over [lin, splines, pairs] (inner-fold screening if >220 cols)
    all_tr = np.hstack([b_tr_dict[k] for k in order])
    all_va = np.hstack([b_va_dict[k] for k in order])
    all_q = np.hstack([b_q_dict[k] for k in order])
    b0_sp, w_sp = _fit_weighted_elasticnet_cv(
        all_tr, y_r_tr, inner_folds, sample_weight=w_r_tr, l1_ratio=0.85
    )
    sparse_tr = b0_sp + all_tr @ w_sp
    sparse_va = b0_sp + all_va @ w_sp
    sparse_q = b0_sp + all_q @ w_sp

    return dense_tr, dense_va, dense_q, sparse_tr, sparse_va, sparse_q


def _calibrate_and_simplex_stack_cate(
    delta_oof: np.ndarray,
    delta_q: np.ndarray,
    tau_ctx_folds: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    w_prec: np.ndarray,
    gamma_dr: np.ndarray,
    *,
    alpha_dr: float = 0.85,
    tau_cand: float = 1.25,
    tau_gate: float = 1.70,
    tau_eb: float = 1.40,
    max_scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fold-centered hybrid R + DR orthogonal convex simplex CATE stacking + bagging de-attenuation.

    1. Evaluates every fold-locally centered candidate on the exact patient-level composite
       Neyman-orthogonal score ``s_i = (w_prec/v_R)*r_ato*W*d_ato + (alpha_dr/v_DR)*r_dr*d_0``,
       capturing BOTH R-loss minimum variance under good overlap AND DR-loss marginal P(W)
       fidelity under poor overlap, with exact patient-level sandwich SE (zero double-counting).
    2. Scales candidates with ``z_c > tau_cand`` to unit OOF slope and solves convex simplex
       weights (including null anchor 0) on the matching composite weighted-MSE objective.
    3. Applies single ensemble-level 1D OOF recalibration + James-Stein null gate (``tau_gate``)
       and de-attenuates the K-fold bagged query prediction by ``1 / rho_bag`` computed strictly
       on context rows (ZERO query-batch leakage!).
    """
    n, C = delta_oof.shape
    w_r = np.maximum(w_prec * (W_res * W_res), 1e-12)
    w_r_sum = float(np.sum(w_r))
    w_p_sum = float(np.sum(w_prec))
    psi_ato = float(np.sum(w_prec * W_res * R_res) / w_r_sum)
    r_ato = R_res - W_res * psi_ato
    v_r = max(float(np.sum(w_prec * (r_ato * r_ato)) / max(w_p_sum, 1e-12)), 1e-8)

    r_dr = gamma_dr - float(np.mean(gamma_dr))
    v_dr = max(float(np.mean(r_dr * r_dr)), 1e-8)

    # Patient-level normalized weights so R and DR share identical precision scale
    wr_norm = w_prec / (max(w_p_sum, 1e-12) * v_r)
    wdr_norm = alpha_dr / (max(float(n), 1.0) * v_dr)

    scales = np.zeros(C, dtype=np.float64)
    z_scores = np.zeros(C, dtype=np.float64)
    U_r = np.zeros((n, C + 1), dtype=np.float64)
    U_dr = np.zeros((n, C + 1), dtype=np.float64)

    for c in range(C):
        d_c = delta_oof[:, c]
        d_ato = d_c - float(np.sum(w_r * d_c) / w_r_sum)
        d_0 = d_c - float(np.mean(d_c))
        u_rc = W_res * d_ato
        den = float(np.sum(wr_norm * (u_rc * u_rc) + wdr_norm * (d_0 * d_0)))
        if den <= 1e-12:
            continue
        s_i = wr_norm * r_ato * u_rc + wdr_norm * r_dr * d_0
        num = float(np.sum(s_i))
        z_c = num / float(np.sqrt(np.sum(s_i * s_i) + 1e-18))
        z_scores[c] = z_c
        if z_c <= tau_cand or num <= 0.0:
            continue
        a_c = float(np.clip(num / den, 0.0, max_scale))
        scales[c] = a_c
        U_r[:, c + 1] = a_c * u_rc
        U_dr[:, c + 1] = a_c * d_0

    if float(np.max(scales, initial=0.0)) <= 1e-12:
        return (
            np.zeros(n, dtype=np.float64),
            np.zeros(delta_q.shape[0], dtype=np.float64),
            np.zeros(C, dtype=np.float64),
            0.0,
            float(np.max(z_scores, initial=0.0)),
        )

    # Matching composite weighted-MSE simplex problem over [0 (null), calibrated candidates]
    U_comp = np.vstack([U_r, U_dr])
    y_comp = np.concatenate([r_ato, r_dr])
    w_comp = np.concatenate([wr_norm, np.full(n, wdr_norm, dtype=np.float64)])
    w_simp = _solve_simplex_weights_mse(U_comp, y_comp, sample_weight=w_comp, l2_reg=1e-5)

    dir_w = w_simp[1:] * scales
    delta_dir_ctx = delta_oof @ dir_w
    delta_dir_q = delta_q @ dir_w

    # Single ensemble-level 1D OOF recalibration + James-Stein null gate on patient-level score
    d_dir_ato = delta_dir_ctx - float(np.sum(w_r * delta_dir_ctx) / w_r_sum)
    d_dir_0 = delta_dir_ctx - float(np.mean(delta_dir_ctx))
    u_dir_r = W_res * d_dir_ato
    den_dir = float(np.sum(wr_norm * (u_dir_r * u_dir_r) + wdr_norm * (d_dir_0 * d_dir_0)))
    if den_dir <= 1e-12:
        return (
            np.zeros(n, dtype=np.float64),
            np.zeros(delta_q.shape[0], dtype=np.float64),
            np.zeros(C, dtype=np.float64),
            0.0,
            float(np.max(z_scores, initial=0.0)),
        )
    s_ens = wr_norm * r_ato * u_dir_r + wdr_norm * r_dr * d_dir_0
    num_ens = float(np.sum(s_ens))
    z_ens = num_ens / float(np.sqrt(np.sum(s_ens * s_ens) + 1e-18))
    if z_ens <= tau_gate or num_ens <= 0.0:
        return (
            np.zeros(n, dtype=np.float64),
            np.zeros(delta_q.shape[0], dtype=np.float64),
            np.zeros(C, dtype=np.float64),
            0.0,
            z_ens,
        )
    eb_ens = max(0.0, 1.0 - (tau_eb / z_ens) ** 2)
    a_ens_oof = float(np.clip((num_ens / den_dir) * eb_ens, 0.0, 1.50))

    # Exact K-fold bagging variance contraction ratio strictly on context rows (ZERO query leakage!)
    E_ctx = np.einsum("knc,c->kn", tau_ctx_folds, dir_w)
    E_ctx = E_ctx - np.mean(E_ctx, axis=1, keepdims=True)
    v_single = float(np.mean(np.var(E_ctx, axis=1)))
    E_bag_ctx = np.mean(E_ctx, axis=0)
    v_bag = float(np.var(E_bag_ctx))
    rho_bag = float(np.clip(v_bag / max(v_single, 1e-12), 0.50, 1.0)) if v_single > 1e-12 else 1.0
    bag_deatten = 1.0 + eb_ens * (1.0 / rho_bag - 1.0)
    a_ens_q = float(np.clip(a_ens_oof * bag_deatten, 0.0, 2.2))

    eff_w = dir_w * a_ens_q
    return delta_dir_ctx * a_ens_oof, delta_dir_q * a_ens_q, eff_w, a_ens_q, z_ens


def _solve_simplex_weights_mse(
    P: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1e-6,
) -> np.ndarray:
    """Convex simplex weights w >= 0, sum(w) = 1 minimizing weighted MSE."""
    n, k = P.shape
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    w_obs = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w_sum = float(np.sum(w_obs))
    sw = np.sqrt(w_obs / w_sum)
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
    l2_reg: float = 1e-5,
) -> np.ndarray:
    """Convex simplex weights w >= 0, sum(w) = 1 minimizing binary log-loss."""
    n, k = P.shape
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    Pc = np.clip(P, 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=np.float64)

    def obj_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(Pc @ weights, 1e-6, 1.0 - 1e-6)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly nested K-fold simplex stacking so OOF predictions have zero fold-k weight leakage."""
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
            w_k = _solve_simplex_weights_logloss(oof_mat[tr], y[tr])
        else:
            w_k = _solve_simplex_weights_mse(oof_mat[tr], y[tr])
        stacked_oof[va] = oof_mat[va] @ w_k

    if int(np.sum(mask)) < 10:
        w_full = np.full(oof_mat.shape[1], 1.0 / oof_mat.shape[1], dtype=np.float64)
    elif is_binary:
        w_full = _solve_simplex_weights_logloss(oof_mat[mask], y[mask])
    else:
        w_full = _solve_simplex_weights_mse(oof_mat[mask], y[mask])
    stacked_q = q_mat @ w_full
    if is_binary:
        stacked_oof = np.clip(stacked_oof, 1e-5, 1.0 - 1e-5)
        stacked_q = np.clip(stacked_q, 1e-5, 1.0 - 1e-5)
    return stacked_oof, stacked_q, w_full


# ---------------------------------------------------------------------------
# Regularized Shallow LightGBM Helpers (CPU single-threaded, exact invariant)
# ---------------------------------------------------------------------------

def _lgbm_fit_predict_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    seed: int,
    *,
    inner_folds: np.ndarray | None = None,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Conservative shallow LightGBM classifier (n_jobs=1, exact swap-invariant)."""
    del inner_folds  # Conservative fixed depth/trees avoids small-n binary overfitting & cuts runtime 3x
    n_tr, p = X_tr.shape
    p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    if p == 0 or n_tr < 30 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], p_bar), np.full(X_q.shape[0], p_bar)

    min_child = max(18, min(50, n_tr // 18))
    n_est = 65 if n_tr < 1000 else 95

    def _fit_one(y_bin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=n_est,
                learning_rate=0.045,
                max_depth=3,
                num_leaves=7,
                min_child_samples=min_child,
                reg_lambda=8.0,
                reg_alpha=0.5,
                subsample=1.0,
                colsample_bytree=1.0,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            )
            clf.fit(X_tr, y_bin)
            p_va = np.asarray(clf.predict_proba(X_va)[:, 1], dtype=np.float64)
            p_q = np.asarray(clf.predict_proba(X_q)[:, 1], dtype=np.float64)
        return np.clip(p_va, 1e-5, 1.0 - 1e-5), np.clip(p_q, 1e-5, 1.0 - 1e-5)

    p_va_1, p_q_1 = _fit_one(y_tr)
    if not swap_symmetrize:
        return p_va_1, p_q_1
    p_va_0, p_q_0 = _fit_one(1.0 - y_tr)
    return 0.5 * (p_va_1 + (1.0 - p_va_0)), 0.5 * (p_q_1 + (1.0 - p_q_0))


def _lgbm_fit_predict_reg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray,
    seed: int,
    *,
    inner_folds: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    anti_symmetrize: bool = False,
    cate_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 2-fold inner-CV early-stopped shallow LightGBM regressor (n_jobs=1, exact anti-symmetric)."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w = w / max(float(np.mean(w)), 1e-12)
    y_mean = float((w @ y_tr) / np.sum(w))
    if p == 0 or n_tr < 30 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], y_mean), np.full(X_q.shape[0], y_mean)

    min_child = max(14, min(38, n_tr // 22))
    if cate_mode:
        # Smooth CATE mode: heavily regularized depth-3 trees, always >= 10 trees (NO 0-tree cliff!)
        checkpoints = (10, 24, 50, 90)
        depth, n_leaves, rlam, lr = 3, 6, 15.0, 0.04
    else:
        # Outcome / midpoint mode: higher capacity up to 190 trees for low-noise continuous outcomes
        checkpoints = (25, 65, 120, 190)
        depth, n_leaves, rlam, lr = 3, 8, 4.0, 0.045

    cv_folds = None if inner_folds is None else (inner_folds % 2)

    def _fit_one(y_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        best_n = 65 if not cate_mode else 24
        if cv_folds is not None and len(np.unique(cv_folds)) >= 2 and n_tr >= 50:
            uniq = np.unique(cv_folds)
            oof_d = {m: np.empty(n_tr, dtype=np.float64) for m in checkpoints}
            for ik in uniq:
                itr, iva = cv_folds != ik, cv_folds == ik
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r_in = lgb.LGBMRegressor(
                        objective="regression",
                        n_estimators=max(checkpoints),
                        learning_rate=lr,
                        max_depth=depth,
                        num_leaves=n_leaves,
                        min_child_samples=min_child,
                        reg_lambda=rlam,
                        reg_alpha=0.2,
                        subsample=1.0,
                        colsample_bytree=1.0,
                        deterministic=True,
                        force_col_wise=True,
                        n_jobs=1,
                        random_state=seed,
                        verbose=-1,
                    )
                    r_in.fit(X_tr[itr], y_val[itr], sample_weight=w[itr])
                    for m in checkpoints:
                        oof_d[m][iva] = r_in.predict(X_tr[iva], num_iteration=m)
            best_loss = float("inf")
            for m in checkpoints:
                loss_m = float(np.sum(w * ((y_val - oof_d[m]) ** 2)) / np.sum(w))
                if loss_m < best_loss:
                    best_loss = loss_m
                    best_n = m
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=best_n,
                learning_rate=lr,
                max_depth=depth,
                num_leaves=n_leaves,
                min_child_samples=min_child,
                reg_lambda=rlam,
                reg_alpha=0.2,
                subsample=1.0,
                colsample_bytree=1.0,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            )
            reg.fit(X_tr, y_val, sample_weight=w)
            p_va = np.asarray(reg.predict(X_va), dtype=np.float64)
            p_q = np.asarray(reg.predict(X_q), dtype=np.float64)
        return p_va, p_q

    p_va_pos, p_q_pos = _fit_one(y_tr)
    if not anti_symmetrize:
        return p_va_pos, p_q_pos
    p_va_neg, p_q_neg = _fit_one(-y_tr)
    return 0.5 * (p_va_pos - p_va_neg), 0.5 * (p_q_pos - p_q_neg)


# ---------------------------------------------------------------------------
# Cross-Fitted Weighted-Intercept TMLE for ATE & Arm Marginals + Honest EIF SE
# ---------------------------------------------------------------------------

def _tmle_binary_arm(
    y: np.ndarray,
    a_ind: np.ndarray,
    mu_init: np.ndarray,
    e_arm: np.ndarray,
) -> tuple[float, np.ndarray, float]:
    """Exact weighted-intercept logistic TMLE fluctuation for one binary arm.

    Solves sum_{A=a} (1 / e_a) * (expit(logit(mu_init) + eps) - Y) = 0,
    preserving exact EIF score = 0 while avoiding unbounded logit blow-up.
    """
    mu_c = np.clip(mu_init, 1e-5, 1.0 - 1e-5)
    eta = logit(mu_c)
    mask = a_ind > 0.5
    if not np.any(mask):
        return float(np.mean(mu_c)), mu_c, 0.0
    w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    eta_m = eta[mask]
    y_m = y[mask]

    # Unique monotone root in [-6, 6] via damped Newton + bisection guard
    lo, hi = -6.0, 6.0
    f_lo = float(np.sum(w * (expit(eta_m + lo) - y_m)))
    f_hi = float(np.sum(w * (expit(eta_m + hi) - y_m)))
    if f_lo >= 0.0:
        eps = lo
    elif f_hi <= 0.0:
        eps = hi
    else:
        eps = 0.0
        for _ in range(25):
            p = expit(eta_m + eps)
            f = float(np.sum(w * (p - y_m)))
            if abs(f) < 1e-11:
                break
            df = float(np.sum(w * p * (1.0 - p)))
            if f > 0.0:
                hi = eps
            else:
                lo = eps
            if df > 1e-12:
                cand = eps - f / df
                eps = cand if (lo < cand < hi) else 0.5 * (lo + hi)
            else:
                eps = 0.5 * (lo + hi)

    mu_star = np.clip(expit(np.clip(eta + eps, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
    psi_a = float(np.clip(np.mean(mu_star), 1e-4, 1.0 - 1e-4))
    return psi_a, mu_star, float(eps)


def _tmle_continuous_arm(
    y: np.ndarray,
    a_ind: np.ndarray,
    mu_init: np.ndarray,
    e_arm: np.ndarray,
) -> tuple[float, np.ndarray, float]:
    """Exact Hajek-stabilized linear TMLE fluctuation for one continuous arm."""
    mask = a_ind > 0.5
    if not np.any(mask):
        return float(np.mean(mu_init)), mu_init.copy(), 0.0
    w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    eps = float(np.sum(w * (y[mask] - mu_init[mask])) / np.sum(w))
    mu_star = mu_init + eps
    return float(np.mean(mu_star)), mu_star, eps


# ---------------------------------------------------------------------------
# Theorem 3.2 Coupled Logit-Scale Counterfactual Calibration & Box-TMLE Shift
# ---------------------------------------------------------------------------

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
    """Theorem 3.2 Step 4: counterfactual midpoint calibration + exact coupled box-TMLE.

    All calibration parameters are fitted strictly on context OOF arrays and applied
    pointwise to query predictions (ZERO query-batch leakage).
    """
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

    # 1. Exact Theorem 3.2(3.6a) rare-outcome feasibility guard on context rows
    max_half_abs = min(target_mid, 1.0 - target_mid) - 2e-4
    if max_half_abs > 0.0 and 0.5 * float(np.mean(np.abs(tau_ctx_eff))) > max_half_abs:
        lo_g, hi_g = 0.0, 1.0
        for _ in range(35):
            mid_g = 0.5 * (lo_g + hi_g)
            cand = ate_ctx + mid_g * (tau_ctx_eff - ate_ctx)
            if 0.5 * float(np.mean(np.abs(cand))) <= max_half_abs:
                lo_g = mid_g
            else:
                hi_g = mid_g
        gamma = lo_g
        tau_ctx_eff = np.clip(ate_ctx + gamma * (tau_ctx_eff - ate_ctx), -0.98, 0.98)
        tau_q_eff = np.clip(ate_ctx + gamma * (tau_q_eff - ate_ctx), -0.98, 0.98)

    # 2. Counterfactual-weighted 2-parameter logit recalibration of midpoint b(w)
    #    minimizing E[w_cf * logloss(clip(expit(a0 + a1*z), box) + (A-0.5)*tau, Y)]
    #    where w_cf = 0.5 * (A/e + (1-A)/(1-e)) has E[w_cf | W] == 1 and is exact swap-invariant!
    z_ctx = logit(np.clip(b_ctx, 1e-4, 1.0 - 1e-4))
    z_q = logit(np.clip(b_q, 1e-4, 1.0 - 1e-4))
    lo_box_ctx = 0.5 * np.abs(tau_ctx_eff) + 1e-4
    hi_box_ctx = 1.0 - lo_box_ctx

    if float(np.std(z_ctx)) > 1e-4:
        # Softly stabilized counterfactual weights to avoid extreme IPW variance
        w_raw = 0.5 * (A_ctx / np.clip(e_ctx, 0.03, 0.97) + (1.0 - A_ctx) / np.clip(1.0 - e_ctx, 0.03, 0.97))
        w_cf = np.minimum(w_raw, np.quantile(w_raw, 0.98))
        w_cf = w_cf / float(np.mean(w_cf))
        arm_shift_ctx = (A_ctx - 0.5) * tau_ctx_eff

        def cf_nll(params: np.ndarray) -> float:
            a0, a1 = float(params[0]), float(params[1])
            b_cal = np.clip(expit(np.clip(a0 + a1 * z_ctx, -20.0, 20.0)), lo_box_ctx, hi_box_ctx)
            p_fact = np.clip(b_cal + arm_shift_ctx, 1e-5, 1.0 - 1e-5)
            nll = -float(np.mean(w_cf * (Y_ctx * np.log(p_fact) + (1.0 - Y_ctx) * np.log1p(-p_fact))))
            # Gentle regularizer toward identity (0, 1) to prevent small-n overfitting
            return nll + 1e-4 * (a0 * a0 + (a1 - 1.0) ** 2)

        res = minimize(
            cf_nll,
            x0=np.array([0.0, 1.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(-3.0, 3.0), (0.35, 2.5)],
        )
        if res.success and np.all(np.isfinite(res.x)):
            a0_hat, a1_hat = float(res.x[0]), float(res.x[1])
            z_ctx_cal = a0_hat + a1_hat * z_ctx
            z_q_cal = a0_hat + a1_hat * z_q
        else:
            z_ctx_cal, z_q_cal = z_ctx, z_q
    else:
        z_ctx_cal, z_q_cal = z_ctx, z_q

    # 3. Exact 1D monotone logit-scale shift c* matching E_ctx[b*(c*)] == target_mid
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
# Main Pipeline: SemiparametricCausalPipeline
# ---------------------------------------------------------------------------

class SemiparametricCausalPipeline:
    """Theory-First Semiparametric Block-FWL + Orthogonal CATE Stack + TMLE Midpoint Engine."""

    name: str = "semiparam_block_fwl_tmle"

    def __init__(
        self,
        n_folds: int = 5,
        prop_clip: float | None = None,
        use_external_featurizer: bool = True,
        enable_lgbm: bool = True,
        enable_interactions: bool = True,
        enable_dina: bool = True,
        enable_sparse: bool = True,
    ) -> None:
        self.n_folds = int(n_folds)
        self.prop_clip = prop_clip
        self.use_external_featurizer = bool(use_external_featurizer)
        self.enable_lgbm = bool(enable_lgbm)
        self.enable_interactions = bool(enable_interactions)
        self.enable_dina = bool(enable_dina)
        self.enable_sparse = bool(enable_sparse)

    def _make_fold_blocks(
        self,
        study: FactualStudy,
        tr_idx: np.ndarray,
        va_idx: np.ndarray,
        *,
        ext_proto: Any = None,
        parse_cache: Any = None,
    ) -> tuple[LocalBlockFeatures, LocalBlockFeatures, LocalBlockFeatures]:
        """Fit featurizer strictly on tr_idx; transform tr_idx, va_idx, and query."""
        if ext_proto is not None:
            feat = ext_proto.clone()
            if hasattr(feat, "fit_transform_fold_with_query"):
                tr_b, va_b, q_b = feat.fit_transform_fold_with_query(
                    study, tr_idx, va_idx, cache=parse_cache
                )
                return (
                    _sanitize_block_features(tr_b),
                    _sanitize_block_features(va_b),
                    _sanitize_block_features(q_b),
                )
            X_tr_m = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
            X_va_m = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
            H_tr = _slice_histories(study.histories_ctx, tr_idx)
            H_va = _slice_histories(study.histories_ctx, va_idx)
            feat.fit(X_tr_m, H_tr, feature_names=study.manual_feature_names or None)
            return (
                _sanitize_block_features(feat.transform(X_tr_m, H_tr)),
                _sanitize_block_features(feat.transform(X_va_m, H_va)),
                _sanitize_block_features(feat.transform(study.X_manual_q, study.histories_q)),
            )

        X_tr_m = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
        X_va_m = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
        H_tr = _slice_histories(study.histories_ctx, tr_idx)
        H_va = _slice_histories(study.histories_ctx, va_idx)
        feat_fb = _FallbackBlockFeaturizer()
        feat_fb.fit(X_tr_m, H_tr, feature_names=study.manual_feature_names or None)
        return (
            _sanitize_block_features(feat_fb.transform(X_tr_m, H_tr)),
            _sanitize_block_features(feat_fb.transform(X_va_m, H_va)),
            _sanitize_block_features(feat_fb.transform(study.X_manual_q, study.histories_q)),
        )

    @staticmethod
    def _concat_all_blocks(bf: LocalBlockFeatures) -> np.ndarray:
        parts = [bf.blocks[k] for k in bf.block_order if bf.blocks[k].shape[1] > 0]
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    @staticmethod
    def _compact_tree_blocks(bf: LocalBlockFeatures) -> list[np.ndarray]:
        """Compact blocks + high-dim blocks (Adapter caps each block so text never starves manual)."""
        keep_keys = [
            k for k in bf.block_order if k in ("manual", "longitudinal_ts", "text_numeric", "text_svd")
        ]
        if not keep_keys:
            keep_keys = [bf.block_order[0]]
        return [bf.blocks[k] for k in keep_keys if bf.blocks[k].shape[1] > 0]

    @staticmethod
    def _tree_blocks_with_top_text(
        bf_tr: LocalBlockFeatures,
        bf_va: LocalBlockFeatures,
        bf_q: LocalBlockFeatures,
        y_tr: np.ndarray,
        sample_weight: np.ndarray | None = None,
        max_text_cols: int = 12,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Compact dense blocks plus up to max_text_cols fold-screened lexical/temporal cols."""
        tr_b = SemiparametricCausalPipeline._compact_tree_blocks(bf_tr)
        va_b = SemiparametricCausalPipeline._compact_tree_blocks(bf_va)
        q_b = SemiparametricCausalPipeline._compact_tree_blocks(bf_q)
        hd_keys = [k for k in bf_tr.block_order if k in ("text_temporal", "text_lexical") and bf_tr.blocks[k].shape[1] > 0]
        if hd_keys:
            H_tr = np.hstack([bf_tr.blocks[k] for k in hd_keys])
            H_va = np.hstack([bf_va.blocks[k] for k in hd_keys])
            H_q = np.hstack([bf_q.blocks[k] for k in hd_keys])
            sc = _univariate_t_scores(H_tr, y_tr, sample_weight=sample_weight)
            sel = np.argsort(-np.round(sc, 8), kind="mergesort")[: min(max_text_cols, H_tr.shape[1])]
            tr_b.append(H_tr[:, sel])
            va_b.append(H_va[:, sel])
            q_b.append(H_q[:, sel])
        return tr_b, va_b, q_b

    def _fit_pooled_symmetric_arm_fold(
        self,
        bf_tr: LocalBlockFeatures,
        bf_va: LocalBlockFeatures,
        bf_q: LocalBlockFeatures,
        A_tr: np.ndarray,
        Y_tr: np.ndarray,
        inner_folds: np.ndarray,
        *,
        is_binary: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pooled 100%-sample symmetric Block-FWL model with S = A - 0.5 (exact swap-equivariant).

        Doubles effective sample size for high-dim multimodal prognosis compared to arm-split models.
        Returns (mu0_va, mu0_q, mu1_va, mu1_q).
        """
        S_tr = (A_tr - 0.5)[:, None]
        k0 = bf_tr.block_order[0]
        B0_tr = bf_tr.blocks[k0]
        B0_va = bf_va.blocks[k0]
        B0_q = bf_q.blocks[k0]

        if k0 == "manual":
            # Protect manual block + symmetric treatment main effect (+ S * manual if compact)
            if B0_tr.shape[1] <= 32:
                tr_aug = np.hstack([S_tr, B0_tr, S_tr * B0_tr])
                va_0 = np.hstack([np.full((B0_va.shape[0], 1), -0.5), B0_va, -0.5 * B0_va])
                va_1 = np.hstack([np.full((B0_va.shape[0], 1), 0.5), B0_va, 0.5 * B0_va])
                q_0 = np.hstack([np.full((B0_q.shape[0], 1), -0.5), B0_q, -0.5 * B0_q])
                q_1 = np.hstack([np.full((B0_q.shape[0], 1), 0.5), B0_q, 0.5 * B0_q])
            else:
                tr_aug = np.hstack([S_tr, B0_tr])
                va_0 = np.hstack([np.full((B0_va.shape[0], 1), -0.5), B0_va])
                va_1 = np.hstack([np.full((B0_va.shape[0], 1), 0.5), B0_va])
                q_0 = np.hstack([np.full((B0_q.shape[0], 1), -0.5), B0_q])
                q_1 = np.hstack([np.full((B0_q.shape[0], 1), 0.5), B0_q])

            def _make_bf(b0_arr: np.ndarray, src: LocalBlockFeatures) -> LocalBlockFeatures:
                blks = {k0: b0_arr}
                for bk in src.block_order[1:]:
                    blks[bk] = src.blocks[bk]
                return LocalBlockFeatures(blks, {bk: [] for bk in src.block_order}, src.block_order)

            bf_s_tr = _make_bf(tr_aug, bf_tr)
            bf_s_va0 = _make_bf(va_0, bf_va)
            bf_s_va1 = _make_bf(va_1, bf_va)
            bf_s_q0 = _make_bf(q_0, bf_q)
            bf_s_q1 = _make_bf(q_1, bf_q)
        else:
            # No manual block: isolate treatment indicator S in a protected "base" block so
            # all unstructured blocks remain symmetrically penalized without shrinking S!
            new_order = ("base",) + bf_tr.block_order

            def _make_bf_s(s_arr: np.ndarray, src: LocalBlockFeatures) -> LocalBlockFeatures:
                blks = {"base": s_arr}
                for bk in src.block_order:
                    blks[bk] = src.blocks[bk]
                return LocalBlockFeatures(blks, {bk: [] for bk in new_order}, new_order)

            bf_s_tr = _make_bf_s(S_tr, bf_tr)
            bf_s_va0 = _make_bf_s(np.full((B0_va.shape[0], 1), -0.5), bf_va)
            bf_s_va1 = _make_bf_s(np.full((B0_va.shape[0], 1), 0.5), bf_va)
            bf_s_q0 = _make_bf_s(np.full((B0_q.shape[0], 1), -0.5), bf_q)
            bf_s_q1 = _make_bf_s(np.full((B0_q.shape[0], 1), 0.5), bf_q)

        if is_binary:
            if len(bf_tr.block_order) == 1 and B0_tr.shape[1] > 40 and self.enable_sparse:
                # 100%-sample screened pooled logistic (doubles effective n on wide tabular binary!)
                sel_b, _, _ = _fit_screened_logistic_cv(B0_tr, Y_tr, inner_folds)
                if len(sel_b) > 0:
                    X_tr_s = np.hstack([S_tr, B0_tr[:, sel_b]])
                    X_va0_s = np.hstack([np.full((B0_va.shape[0], 1), -0.5), B0_va[:, sel_b]])
                    X_va1_s = np.hstack([np.full((B0_va.shape[0], 1), 0.5), B0_va[:, sel_b]])
                    X_q0_s = np.hstack([np.full((B0_q.shape[0], 1), -0.5), B0_q[:, sel_b]])
                    X_q1_s = np.hstack([np.full((B0_q.shape[0], 1), 0.5), B0_q[:, sel_b]])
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
            # 100%-sample sparse pooled ElasticNet (doubles effective n on wide tabular continuous!)
            b0_e, w_e = _fit_weighted_elasticnet_cv(tr_aug, Y_tr, inner_folds, l1_ratio=0.75)
            return b0_e + va_0 @ w_e, b0_e + q_0 @ w_e, b0_e + va_1 @ w_e, b0_e + q_1 @ w_e
        m_sr = _fit_block_fwl_ridge(bf_s_tr, Y_tr, allow_null_primary=False)
        return m_sr.predict(bf_s_va0), m_sr.predict(bf_s_q0), m_sr.predict(bf_s_va1), m_sr.predict(bf_s_q1)

    def _fit_propensity_fold(
        self,
        bf_tr: LocalBlockFeatures,
        bf_va: LocalBlockFeatures,
        bf_q: LocalBlockFeatures,
        A_tr: np.ndarray,
        inner_folds: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit diverse propensity base learners strictly inside fold k."""
        preds_va: list[np.ndarray] = []
        preds_q: list[np.ndarray] = []

        # 1. Primary-block-only anchor (manual if present -> exact Do-No-Harm for propensity)
        k0 = bf_tr.block_order[0]
        b0_0, w_0, _ = _fit_l2_logistic_cv(bf_tr.blocks[k0], A_tr, inner_folds)
        preds_va.append(np.clip(expit(np.clip(b0_0 + bf_va.blocks[k0] @ w_0, -30.0, 30.0)), 1e-5, 1.0 - 1e-5))
        preds_q.append(np.clip(expit(np.clip(b0_0 + bf_q.blocks[k0] @ w_0, -30.0, 30.0)), 1e-5, 1.0 - 1e-5))

        # 2. Multi-Block FWL Logistic (only adds distinct signal when >1 block)
        if len(bf_tr.block_order) > 1:
            m_fwl = _fit_block_fwl_logistic(bf_tr, A_tr, inner_folds)
            preds_va.append(m_fwl.predict_proba(bf_va))
            preds_q.append(m_fwl.predict_proba(bf_q))

        # 3. Screened sparse logistic when wide (> 20 cols across all blocks)
        X_all_tr = self._concat_all_blocks(bf_tr)
        X_all_va = self._concat_all_blocks(bf_va)
        X_all_q = self._concat_all_blocks(bf_q)
        if self.enable_sparse and X_all_tr.shape[1] > 20:
            sel, b0_s, w_s = _fit_screened_logistic_cv(X_all_tr, A_tr, inner_folds)
            preds_va.append(
                np.clip(expit(np.clip(b0_s + X_all_va[:, sel] @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
            )
            preds_q.append(
                np.clip(expit(np.clip(b0_s + X_all_q[:, sel] @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
            )

        # 4. Nonlinear spline + screened 2-way interaction Block-Logistic
        if self.enable_interactions:
            a_sc = _univariate_t_scores(X_all_tr, A_tr)
            pool, Xp_tr = _select_compact_pool_indices(bf_tr, a_sc, max_total=24)
            Xp_va = _extract_pool_matrix(bf_va, pool)
            Xp_q = _extract_pool_matrix(bf_q, pool)
            p_lin_tr = expit(np.clip(b0_0 + bf_tr.blocks[k0] @ w_0, -30.0, 30.0))
            NL_tr, NL_va, NL_q = _screen_nonlinear_and_pairs(
                Xp_tr, Xp_va, Xp_q, A_tr - p_lin_tr, max_selected=20, min_t_score=1.7, t_log_mult=1.0
            )
            if NL_tr.shape[1] > 0:
                bf_nl_tr = LocalBlockFeatures(
                    blocks={"base": bf_tr.blocks[k0], "nl": NL_tr},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                bf_nl_va = LocalBlockFeatures(
                    blocks={"base": bf_va.blocks[k0], "nl": NL_va},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                bf_nl_q = LocalBlockFeatures(
                    blocks={"base": bf_q.blocks[k0], "nl": NL_q},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                m_nl = _fit_block_fwl_logistic(bf_nl_tr, A_tr, inner_folds)
                preds_va.append(m_nl.predict_proba(bf_nl_va))
                preds_q.append(m_nl.predict_proba(bf_nl_q))
            else:
                preds_va.append(preds_va[0])
                preds_q.append(preds_q[0])

        # 5. Canonicalized swap-symmetrized shallow LightGBM (with top fold-screened lexical/temporal text)
        if self.enable_lgbm:
            t_blocks_tr, t_blocks_va, t_blocks_q = self._tree_blocks_with_top_text(
                bf_tr, bf_va, bf_q, A_tr, max_text_cols=12
            )
            t_scores = _univariate_t_scores(np.hstack(t_blocks_tr), A_tr)
            adapter = _CanonicalTreeAdapter(max_cols_per_block=32)
            Xt_tr = adapter.fit_transform(t_blocks_tr, scores=t_scores)
            Xt_va = adapter.transform(t_blocks_va)
            Xt_q = adapter.transform(t_blocks_q)
            lgb_va, lgb_q = _lgbm_fit_predict_binary(
                Xt_tr, A_tr, Xt_va, Xt_q, seed=seed, inner_folds=inner_folds, swap_symmetrize=True
            )
            preds_va.append(lgb_va)
            preds_q.append(lgb_q)

        return np.column_stack(preds_va), np.column_stack(preds_q)

    def _fit_outcome_fold(
        self,
        bf_tr: LocalBlockFeatures,
        bf_va: LocalBlockFeatures,
        bf_q: LocalBlockFeatures,
        y_tr: np.ndarray,
        is_binary: bool,
        seed: int,
        *,
        A_tr_for_screen: np.ndarray | None = None,
        fast_midpoint: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit diverse prognostic/outcome base learners strictly inside fold k (or arm subset)."""
        n_tr = len(y_tr)
        y_bar = float(np.mean(y_tr))
        if is_binary:
            y_bar = float(np.clip(y_bar, 1e-4, 1.0 - 1e-4))
        use_inter = self.enable_interactions and not (fast_midpoint and self._concat_all_blocks(bf_tr).shape[1] > 60)
        use_sparse_loc = self.enable_sparse and self._concat_all_blocks(bf_tr).shape[1] > 20 and not (
            fast_midpoint and self._concat_all_blocks(bf_tr).shape[1] > 100
        )
        n_expected = (
            1
            + (1 if len(bf_tr.block_order) > 1 else 0)
            + (1 if use_sparse_loc else 0)
            + (1 if use_inter else 0)
            + (1 if self.enable_lgbm else 0)
        )
        if n_tr < 12 or float(np.std(y_tr)) < 1e-12:
            return (
                np.full((bf_va.blocks[bf_va.block_order[0]].shape[0], n_expected), y_bar),
                np.full((bf_q.blocks[bf_q.block_order[0]].shape[0], n_expected), y_bar),
            )

        # Deterministic permutation-based 3-fold inner split (symmetric across arms!)
        rng_in = np.random.default_rng(seed + 911)
        perm_in = rng_in.permutation(n_tr)
        inner_folds = np.empty(n_tr, dtype=np.int64)
        if is_binary:
            yb = (y_tr > 0.5).astype(np.int64)
            for yv in (0, 1):
                idx = perm_in[yb[perm_in] == yv]
                inner_folds[idx] = np.arange(len(idx)) % 3
        else:
            inner_folds[perm_in] = np.arange(n_tr) % 3

        preds_va: list[np.ndarray] = []
        preds_q: list[np.ndarray] = []
        k0 = bf_tr.block_order[0]
        X_all_tr = self._concat_all_blocks(bf_tr)
        X_all_va = self._concat_all_blocks(bf_va)
        X_all_q = self._concat_all_blocks(bf_q)

        # 1. Primary-block-only anchor (Do-No-Harm)
        if is_binary:
            b0_0, w_0, _ = _fit_l2_logistic_cv(bf_tr.blocks[k0], y_tr, inner_folds)
            p_tr_0 = expit(np.clip(b0_0 + bf_tr.blocks[k0] @ w_0, -30.0, 30.0))
            preds_va.append(np.clip(expit(np.clip(b0_0 + bf_va.blocks[k0] @ w_0, -30.0, 30.0)), 1e-5, 1.0 - 1e-5))
            preds_q.append(np.clip(expit(np.clip(b0_0 + bf_q.blocks[k0] @ w_0, -30.0, 30.0)), 1e-5, 1.0 - 1e-5))
        else:
            b0_0, w_0, _, _, _, _ = _fit_ridge_loocv_single(bf_tr.blocks[k0], y_tr, allow_null=False)
            p_tr_0 = b0_0 + bf_tr.blocks[k0] @ w_0
            preds_va.append(b0_0 + bf_va.blocks[k0] @ w_0)
            preds_q.append(b0_0 + bf_q.blocks[k0] @ w_0)

        # 2. Multi-Block FWL Linear
        if len(bf_tr.block_order) > 1:
            if is_binary:
                m_fwl = _fit_block_fwl_logistic(bf_tr, y_tr, inner_folds)
                preds_va.append(m_fwl.predict_proba(bf_va))
                preds_q.append(m_fwl.predict_proba(bf_q))
            else:
                m_fwl_r = _fit_block_fwl_ridge(bf_tr, y_tr, allow_null_primary=False)
                preds_va.append(m_fwl_r.predict(bf_va))
                preds_q.append(m_fwl_r.predict(bf_q))

        # 3. Sparse / Screened Linear (when wide > 20 cols)
        if use_sparse_loc:
            if is_binary:
                sel, b0_s, w_s = _fit_screened_logistic_cv(X_all_tr, y_tr, inner_folds)
                preds_va.append(
                    np.clip(expit(np.clip(b0_s + X_all_va[:, sel] @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
                )
                preds_q.append(
                    np.clip(expit(np.clip(b0_s + X_all_q[:, sel] @ w_s, -30.0, 30.0)), 1e-5, 1.0 - 1e-5)
                )
            else:
                b0_s, w_s = _fit_weighted_elasticnet_cv(X_all_tr, y_tr, inner_folds, l1_ratio=0.75)
                preds_va.append(b0_s + X_all_va @ w_s)
                preds_q.append(b0_s + X_all_q @ w_s)

        # 4. Nonlinear Spline + Screened 2-Way Interaction Block Model
        if use_inter:
            y_sc = _univariate_t_scores(X_all_tr, y_tr)
            a_sc = _univariate_t_scores(X_all_tr, A_tr_for_screen) if A_tr_for_screen is not None else None
            pool, Xp_tr = _select_compact_pool_indices(bf_tr, y_sc, a_scores=a_sc, max_total=24)
            Xp_va = _extract_pool_matrix(bf_va, pool)
            Xp_q = _extract_pool_matrix(bf_q, pool)
            NL_tr, NL_va, NL_q = _screen_nonlinear_and_pairs(
                Xp_tr, Xp_va, Xp_q, y_tr - p_tr_0, max_selected=24, min_t_score=1.65, t_log_mult=1.0
            )
            if NL_tr.shape[1] > 0:
                bf_nl_tr = LocalBlockFeatures(
                    blocks={"base": bf_tr.blocks[k0], "nl": NL_tr},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                bf_nl_va = LocalBlockFeatures(
                    blocks={"base": bf_va.blocks[k0], "nl": NL_va},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                bf_nl_q = LocalBlockFeatures(
                    blocks={"base": bf_q.blocks[k0], "nl": NL_q},
                    feature_names={"base": [], "nl": []},
                    block_order=("base", "nl"),
                )
                if is_binary:
                    m_nl = _fit_block_fwl_logistic(bf_nl_tr, y_tr, inner_folds)
                    preds_va.append(m_nl.predict_proba(bf_nl_va))
                    preds_q.append(m_nl.predict_proba(bf_nl_q))
                else:
                    m_nl_r = _fit_block_fwl_ridge(bf_nl_tr, y_tr, allow_null_primary=False)
                    preds_va.append(m_nl_r.predict(bf_nl_va))
                    preds_q.append(m_nl_r.predict(bf_nl_q))
            else:
                preds_va.append(preds_va[0])
                preds_q.append(preds_q[0])

        # 5. Canonicalized shallow LightGBM (with top fold-screened lexical/temporal text)
        if self.enable_lgbm:
            t_blocks_tr, t_blocks_va, t_blocks_q = self._tree_blocks_with_top_text(
                bf_tr, bf_va, bf_q, y_tr, max_text_cols=12
            )
            t_scores = _univariate_t_scores(np.hstack(t_blocks_tr), y_tr)
            adapter = _CanonicalTreeAdapter(max_cols_per_block=32)
            Xt_tr = adapter.fit_transform(t_blocks_tr, scores=t_scores)
            Xt_va = adapter.transform(t_blocks_va)
            Xt_q = adapter.transform(t_blocks_q)
            if is_binary:
                lgb_va, lgb_q = _lgbm_fit_predict_binary(
                    Xt_tr, y_tr, Xt_va, Xt_q, seed=seed, inner_folds=inner_folds
                )
            else:
                lgb_va, lgb_q = _lgbm_fit_predict_reg(
                    Xt_tr, y_tr, Xt_va, Xt_q, seed=seed, inner_folds=inner_folds
                )
            preds_va.append(lgb_va)
            preds_q.append(lgb_q)

        return np.column_stack(preds_va), np.column_stack(preds_q)

    def _fit_cate_stack(
        self,
        fold_blocks: list[tuple[np.ndarray, np.ndarray, LocalBlockFeatures, LocalBlockFeatures, LocalBlockFeatures]],
        A: np.ndarray,
        Y_s: np.ndarray,
        e_oof: np.ndarray,
        mu0_oof: np.ndarray,
        mu1_oof: np.ndarray,
        e_q: np.ndarray,
        mu0_q: np.ndarray,
        mu1_q: np.ndarray,
        ate_tmle: float,
        folds: np.ndarray,
        *,
        is_binary: bool,
        seed: int,
        study: FactualStudy | None = None,
        ext_proto: Any = None,
        parse_cache: Any = None,
        mu0_tr_folds: list[np.ndarray] | None = None,
        mu1_tr_folds: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Fit cross-fitted orthogonal CATE library + nested OOF R-loss simplex stack."""
        n = len(A)
        n_q = len(e_q)
        K = len(fold_blocks)

        # Swap-invariant marginal outcome & Fisher-precision-weighted R-learner pseudo-target (Thm 2.4)
        m_oof = (1.0 - e_oof) * mu0_oof + e_oof * mu1_oof
        W_res = A - e_oof
        R_res = Y_s - m_oof
        if is_binary:
            w_prec = 1.0 / np.clip(m_oof * (1.0 - m_oof), 0.04, 0.25)
            w_prec = w_prec / float(np.mean(w_prec))
        else:
            w_prec = np.ones(n, dtype=np.float64)
        w_r = np.maximum(w_prec * (W_res * W_res), 1e-8)
        safe_W = np.where(np.abs(W_res) > 1e-6, W_res, np.where(W_res >= 0.0, 1e-6, -1e-6))
        y_r = np.clip(R_res / safe_W, -30.0, 30.0) if is_binary else R_res / safe_W

        # Cross-fitted DR (AIPW) pseudo-outcomes with symmetric outlier guard under extreme overlap
        gamma_raw = (
            (mu1_oof - mu0_oof)
            + (A / np.clip(e_oof, 1e-4, 1.0)) * (Y_s - mu1_oof)
            - ((1.0 - A) / np.clip(1.0 - e_oof, 1e-4, 1.0)) * (Y_s - mu0_oof)
        )
        g_iqr = float(np.quantile(gamma_raw, 0.75) - np.quantile(gamma_raw, 0.25))
        g_lim = max(4.0, 6.0 * g_iqr) if is_binary else max(6.0, 6.0 * g_iqr)
        gamma_dr = ate_tmle + np.clip(gamma_raw - ate_tmle, -g_lim, g_lim)

        # Build lean, smooth-shrinkage orthogonal CATE library (ZERO inner hard-zero cliffs!)
        cand_names = ["block_fwl_r", "block_fwl_dr", "t_plug_nuis", "x_learner_fwl"]
        if self.enable_sparse:
            cand_names.extend(["block_screened_r", "block_screened_dr", "elasticnet_r"])
        if self.enable_interactions:
            cand_names.extend(["nl_screened_r", "nl_screened_dr"])
        if self.enable_lgbm:
            cand_names.extend(["cv_lgbm_r", "cv_lgbm_dr"])
        if is_binary and self.enable_dina:
            cand_names.extend(["dina_const_lor", "dina_logodds"])

        C = len(cand_names)
        delta_oof = np.zeros((n, C), dtype=np.float64)
        tau_ctx_folds = np.zeros((K, n, C), dtype=np.float64)
        delta_q_folds = np.zeros((K, n_q, C), dtype=np.float64)
        tau_tr_for_mid: list[np.ndarray] = []

        # Precompute binary DINA nuisances once (exact swap-equivariant)
        if is_binary and self.enable_dina:
            dina_nuis_ctx = dina_mod.nuisances(e_oof, mu0_oof, mu1_oof)
            dina_nuis_q = dina_mod.nuisances(e_q, mu0_q, mu1_q)
        else:
            dina_nuis_ctx = None
            dina_nuis_q = None

        # Imputed arm effects for exact symmetric Künzel X-learner (100% swap-equivariant)
        D1_imp = Y_s - mu0_oof
        D0_imp = mu1_oof - Y_s
        t_plug_all = mu1_oof - mu0_oof
        t_plug_q = mu1_q - mu0_q
        t_plug_global_mean = float(np.mean(t_plug_all))

        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            inner_folds = _swap_symmetric_folds(A[tr_idx].astype(np.int64), 3, seed=seed + 401 + k)
            X_all_tr = self._concat_all_blocks(bf_tr)
            X_all_va = self._concat_all_blocks(bf_va)
            X_all_q = self._concat_all_blocks(bf_q)

            def _record(ci: int, p_tr: np.ndarray, p_va: np.ndarray, p_q: np.ndarray) -> None:
                # Fold-local training-mean centering eliminates cross-fold intercept anti-correlation!
                mu_tr = float(np.mean(p_tr))
                delta_oof[va_idx, ci] = p_va - mu_tr
                tau_ctx_folds[k, tr_idx, ci] = p_tr - mu_tr
                tau_ctx_folds[k, va_idx, ci] = p_va - mu_tr
                delta_q_folds[k, :, ci] = p_q - mu_tr

            c_idx = 0

            # Candidate 1: Smooth Block-FWL Ridge R-learner (allow_null_primary=False => no cliff!)
            m_r = _fit_block_fwl_ridge(
                bf_tr, y_r[tr_idx], sample_weight=w_r[tr_idx], allow_null_primary=False
            )
            tau_r_tr = m_r.predict(bf_tr)
            _record(c_idx, tau_r_tr, m_r.predict(bf_va), m_r.predict(bf_q))
            c_idx += 1

            # Candidate 2: Smooth Block-FWL Ridge DR-learner
            m_dr = _fit_block_fwl_ridge(bf_tr, gamma_dr[tr_idx], allow_null_primary=False)
            _record(c_idx, m_dr.predict(bf_tr), m_dr.predict(bf_va), m_dr.predict(bf_q))
            c_idx += 1

            # Candidate 3: Strictly Cross-Fitted Nuisance T-Learner Contrast (fold-centered!)
            delta_oof[va_idx, c_idx] = t_plug_all[va_idx] - float(np.mean(t_plug_all[va_idx]))
            tau_ctx_folds[k, :, c_idx] = t_plug_all - t_plug_global_mean
            delta_q_folds[k, :, c_idx] = t_plug_q - t_plug_global_mean
            c_idx += 1

            # Candidate 4: Exact Zero-Leakage Symmetrized X-Learner: (1-e)*tau1 + e*tau0
            # Uses strictly fold-k-local arm nuisance predictions on tr_idx (zero va_idx leakage
            # and strictly disjoint across arms: mu0_tr_k trained ONLY on A==0 in tr_idx!)
            m1_mask = A[tr_idx] > 0.5
            m0_mask = ~m1_mask
            if int(np.sum(m1_mask)) >= 10 and int(np.sum(m0_mask)) >= 10:
                d1_tr_loc = (
                    Y_s[tr_idx][m1_mask] - mu0_tr_folds[k][m1_mask]
                    if mu0_tr_folds is not None
                    else D1_imp[tr_idx][m1_mask]
                )
                d0_tr_loc = (
                    mu1_tr_folds[k][m0_mask] - Y_s[tr_idx][m0_mask]
                    if mu1_tr_folds is not None
                    else D0_imp[tr_idx][m0_mask]
                )
                if len(bf_tr.block_order) == 1 and X_all_tr.shape[1] > 40 and self.enable_sparse:
                    in1 = np.arange(int(np.sum(m1_mask))) % 3
                    in0 = np.arange(int(np.sum(m0_mask))) % 3
                    b1, c1 = _fit_weighted_elasticnet_cv(X_all_tr[m1_mask], d1_tr_loc, in1, l1_ratio=0.75)
                    b0x, c0 = _fit_weighted_elasticnet_cv(X_all_tr[m0_mask], d0_tr_loc, in0, l1_ratio=0.75)
                    p1_tr, p1_va, p1_q = b1 + X_all_tr @ c1, b1 + X_all_va @ c1, b1 + X_all_q @ c1
                    p0_tr, p0_va, p0_q = b0x + X_all_tr @ c0, b0x + X_all_va @ c0, b0x + X_all_q @ c0
                    px_tr = (1.0 - e_oof[tr_idx]) * p1_tr + e_oof[tr_idx] * p0_tr
                    px_va = (1.0 - e_oof[va_idx]) * p1_va + e_oof[va_idx] * p0_va
                    px_q = (1.0 - e_q) * p1_q + e_q * p0_q
                else:
                    bf_x1 = LocalBlockFeatures(
                        {bk: bf_tr.blocks[bk][m1_mask] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order
                    )
                    bf_x0 = LocalBlockFeatures(
                        {bk: bf_tr.blocks[bk][m0_mask] for bk in bf_tr.block_order}, bf_tr.feature_names, bf_tr.block_order
                    )
                    mx1 = _fit_block_fwl_ridge(bf_x1, d1_tr_loc, allow_null_primary=False)
                    mx0 = _fit_block_fwl_ridge(bf_x0, d0_tr_loc, allow_null_primary=False)
                    px_tr = (1.0 - e_oof[tr_idx]) * mx1.predict(bf_tr) + e_oof[tr_idx] * mx0.predict(bf_tr)
                    px_va = (1.0 - e_oof[va_idx]) * mx1.predict(bf_va) + e_oof[va_idx] * mx0.predict(bf_va)
                    px_q = (1.0 - e_q) * mx1.predict(bf_q) + e_q * mx0.predict(bf_q)
                _record(c_idx, px_tr, px_va, px_q)
            c_idx += 1

            # Candidates 5 & 6: Block-Aware Smooth Inner-CV Screened Ridge (R & DR)
            if self.enable_sparse:
                bsr_tr, bsr_va, bsr_q = _fit_block_screened_ridge_smooth(
                    bf_tr, bf_va, bf_q, y_r[tr_idx], inner_folds, sample_weight=w_r[tr_idx]
                )
                _record(c_idx, bsr_tr, bsr_va, bsr_q)
                c_idx += 1

                bsdr_tr, bsdr_va, bsdr_q = _fit_block_screened_ridge_smooth(
                    bf_tr, bf_va, bf_q, gamma_dr[tr_idx], inner_folds
                )
                _record(c_idx, bsdr_tr, bsdr_va, bsdr_q)
                c_idx += 1

                # Joint L1-L2 ElasticNet R-learner (zero post-selection optimism in ultra-wide p >> n)
                b0_en, w_en = _fit_weighted_elasticnet_cv(
                    X_all_tr, y_r[tr_idx], inner_folds, sample_weight=w_r[tr_idx], l1_ratio=0.75
                )
                _record(c_idx, b0_en + X_all_tr @ w_en, b0_en + X_all_va @ w_en, b0_en + X_all_q @ w_en)
                c_idx += 1
            else:
                bsr_tr = tau_r_tr

            # Build shared compact pool (scored by CATE + prognostic + propensity so pure interaction parents enter!)
            if self.enable_interactions or self.enable_lgbm:
                u_const_tr = R_res[tr_idx] - W_res[tr_idx] * float(np.average(y_r[tr_idx], weights=w_r[tr_idx]))
                cate_sc = _univariate_t_scores(X_all_tr, u_const_tr * W_res[tr_idx], sample_weight=w_prec[tr_idx])
                y_sc = _univariate_t_scores(X_all_tr, Y_s[tr_idx])
                a_sc = _univariate_t_scores(X_all_tr, A[tr_idx])
                comb_sc = np.maximum(cate_sc, 0.7 * np.maximum(y_sc, a_sc))
                pool, Xp_tr = _select_compact_pool_indices(bf_tr, comb_sc, a_scores=cate_sc, max_total=22)
                Xp_va = _extract_pool_matrix(bf_va, pool)
                Xp_q = _extract_pool_matrix(bf_q, pool)

            # Candidates 7 & 8: Smooth Inner-CV Screened [lin, symmetric splines, all 2-way pairs] (R & DR)
            if self.enable_interactions:
                nlr_tr, nlr_va, nlr_q = _fit_nl_screened_ridge_smooth(
                    Xp_tr, Xp_va, Xp_q, y_r[tr_idx], inner_folds, sample_weight=w_r[tr_idx]
                )
                _record(c_idx, nlr_tr, nlr_va, nlr_q)
                c_idx += 1

                nldr_tr, nldr_va, nldr_q = _fit_nl_screened_ridge_smooth(
                    Xp_tr, Xp_va, Xp_q, gamma_dr[tr_idx], inner_folds
                )
                _record(c_idx, nldr_tr, nldr_va, nldr_q)
                c_idx += 1

            # Candidates 9 & 10: Canonicalized Anti-Symmetrized Smooth CV-LGBM (R & DR)
            if self.enable_lgbm:
                adapter = _CanonicalTreeAdapter(max_cols_per_block=24)
                Xt_tr = adapter.fit_transform([Xp_tr])
                Xt_va = adapter.transform([Xp_va])
                Xt_q = adapter.transform([Xp_q])
                Xt_all_k = np.vstack([Xt_tr, Xt_va])
                n_tr_k = len(tr_idx)

                y_r_tr_clip = np.clip(y_r[tr_idx], -15.0, 15.0)
                lgbr_all, lgbr_q = _lgbm_fit_predict_reg(
                    Xt_tr,
                    y_r_tr_clip,
                    Xt_all_k,
                    Xt_q,
                    seed=seed + 501 + k,
                    inner_folds=inner_folds,
                    sample_weight=w_r[tr_idx],
                    anti_symmetrize=True,
                    cate_mode=True,
                )
                _record(c_idx, lgbr_all[:n_tr_k], lgbr_all[n_tr_k:], lgbr_q)
                c_idx += 1

                lgbd_all, lgbd_q = _lgbm_fit_predict_reg(
                    Xt_tr,
                    gamma_dr[tr_idx],
                    Xt_all_k,
                    Xt_q,
                    seed=seed + 601 + k,
                    inner_folds=inner_folds,
                    anti_symmetrize=True,
                    cate_mode=True,
                )
                _record(c_idx, lgbd_all[:n_tr_k], lgbd_all[n_tr_k:], lgbd_q)
                c_idx += 1

            # Candidates 11 & 12 (binary only): Constant-LOR DINA & Linear DINA
            if is_binary and self.enable_dina and dina_nuis_ctx is not None and dina_nuis_q is not None:
                a_tr = dina_nuis_ctx["a"][tr_idx]
                nu_tr = dina_nuis_ctx["nu"][tr_idx]
                a_va = dina_nuis_ctx["a"][va_idx]
                nu_va = dina_nuis_ctx["nu"][va_idx]

                try:
                    d0_lor = dina_mod.constant_effect(Y_s[tr_idx], A[tr_idx], a_tr, nu_tr)
                    m0_all_c, m1_all_c = dina_mod.counterfactuals(d0_lor, dina_nuis_ctx["a"], dina_nuis_ctx["nu"])
                    m0_q_c, m1_q_c = dina_mod.counterfactuals(d0_lor, dina_nuis_q["a"], dina_nuis_q["nu"])
                    tau_dc_all = m1_all_c - m0_all_c
                    _record(c_idx, tau_dc_all[tr_idx], tau_dc_all[va_idx], m1_q_c - m0_q_c)
                except Exception:
                    pass
                c_idx += 1

                u_c = R_res[tr_idx] - W_res[tr_idx] * ate_tmle
                d_tr_b, d_va_b, d_q_b = self._tree_blocks_with_top_text(
                    bf_tr, bf_va, bf_q, u_c * W_res[tr_idx], sample_weight=w_prec[tr_idx], max_text_cols=12
                )
                Xd_tr, Xd_va, Xd_q = np.hstack(d_tr_b), np.hstack(d_va_b), np.hstack(d_q_b)
                if Xd_tr.shape[1] > 40:
                    sc_d = _univariate_t_scores(Xd_tr, u_c * W_res[tr_idx], sample_weight=w_prec[tr_idx])
                    sel_d = np.argsort(-np.round(sc_d, 8), kind="mergesort")[:28]
                    Xd_tr, Xd_va, Xd_q = Xd_tr[:, sel_d], Xd_va[:, sel_d], Xd_q[:, sel_d]
                best_dina_loss = float("inf")
                best_reg = 0.03
                uniq_in = np.unique(inner_folds)
                for reg_val in (0.15, 0.03, 0.005):
                    losses_in: list[float] = []
                    ok = True
                    for ik in uniq_in:
                        itr = inner_folds != ik
                        iva = inner_folds == ik
                        try:
                            dm = dina_mod.fit(
                                Xd_tr[itr],
                                Y_s[tr_idx][itr],
                                A[tr_idx][itr],
                                a_tr[itr],
                                nu_tr[itr],
                                regularization=reg_val,
                                group_ratio=0.0,
                                max_iter=160,
                                tolerance=1e-5,
                            )
                            d_va = dm.predict(Xd_tr[iva])
                            losses_in.append(
                                float(np.mean(dina_mod.loss(Y_s[tr_idx][iva], A[tr_idx][iva], a_tr[iva], nu_tr[iva], d_va)))
                            )
                        except Exception:
                            ok = False
                            break
                    if ok and losses_in:
                        ml = float(np.mean(losses_in))
                        if ml < best_dina_loss:
                            best_dina_loss = ml
                            best_reg = reg_val
                try:
                    dm_full = dina_mod.fit(
                        Xd_tr,
                        Y_s[tr_idx],
                        A[tr_idx],
                        a_tr,
                        nu_tr,
                        regularization=best_reg,
                        group_ratio=0.0,
                        max_iter=240,
                        tolerance=1e-6,
                    )
                    d_tr_p = dm_full.predict(Xd_tr)
                    d_va_p = dm_full.predict(Xd_va)
                    d_q_p = dm_full.predict(Xd_q)
                    m0_tr_p, m1_tr_p = dina_mod.counterfactuals(d_tr_p, a_tr, nu_tr)
                    m0_va_p, m1_va_p = dina_mod.counterfactuals(d_va_p, a_va, nu_va)
                    m0_q_p, m1_q_p = dina_mod.counterfactuals(d_q_p, dina_nuis_q["a"], dina_nuis_q["nu"])
                    _record(c_idx, m1_tr_p - m0_tr_p, m1_va_p - m0_va_p, m1_q_p - m0_q_p)
                except Exception:
                    pass
                c_idx += 1

            tau_tr_mid = bsr_tr if (self.enable_sparse and X_all_tr.shape[1] > 40) else tau_r_tr
            if is_binary:
                tau_tr_mid = np.clip(tau_tr_mid, -0.95, 0.95)
            tau_tr_for_mid.append(tau_tr_mid)

        delta_q = np.mean(delta_q_folds, axis=0)

        # Fold-centered hybrid R + DR orthogonal convex simplex stacking + bagging de-attenuation
        delta_ctx_ens, delta_q_ens, w_full, eff_scale, z_het = _calibrate_and_simplex_stack_cate(
            delta_oof,
            delta_q,
            tau_ctx_folds,
            W_res,
            R_res,
            w_prec,
            gamma_dr,
            alpha_dr=0.85,
            tau_cand=1.25,
            tau_gate=1.70,
            tau_eb=1.40,
            max_scale=2.0,
        )

        ctx_ens_mean = float(np.mean(delta_ctx_ens))
        tau_ctx = ate_tmle + (delta_ctx_ens - ctx_ens_mean)
        tau_q = ate_tmle + (delta_q_ens - ctx_ens_mean)

        diag = {
            "cate_candidates": cand_names,
            "cate_weights": [float(x) for x in w_full],
            "cate_gamma": float(eff_scale),
            "cate_oof_z": float(z_het),
            "tau_tr_for_mid": tau_tr_for_mid,
            "w_prec": w_prec,
            "y_r": y_r,
            "w_r": w_r,
            "gamma_dr": gamma_dr,
        }
        return tau_ctx, tau_q, eff_scale * np.ones(1), diag

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        study.validate()
        n = study.n_ctx
        n_q = study.n_q
        A = study.A_ctx.astype(np.float64)
        is_bin = study.outcome_type == "binary"

        # Continuous affine-equivariant standardization (strictly on context Y)
        if is_bin:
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
        folds = _swap_symmetric_folds(
            study.A_ctx, K, seed=seed + 17, Y_bin=Y_s if is_bin else None
        )

        # Stage 1: Strictly fold-local block featurization (with StudyParseCache when available)
        ext_proto = (
            _ExternalFeaturizer()
            if (self.use_external_featurizer and _ExternalFeaturizer is not None)
            else None
        )
        parse_cache = (
            ext_proto.prepare_cache(study)
            if (ext_proto is not None and hasattr(ext_proto, "prepare_cache"))
            else None
        )
        fold_blocks: list[
            tuple[np.ndarray, np.ndarray, LocalBlockFeatures, LocalBlockFeatures, LocalBlockFeatures]
        ] = []
        for k in range(K):
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            bf_tr, bf_va, bf_q = self._make_fold_blocks(
                study, tr_idx, va_idx, ext_proto=ext_proto, parse_cache=parse_cache
            )
            fold_blocks.append((tr_idx, va_idx, bf_tr, bf_va, bf_q))

        # Stage 2: Cross-fitted nuisance base learners (propensity + arm0 + arm1)
        e_oof_mat: np.ndarray | None = None
        e_q_folds: list[np.ndarray] = []
        mu0_oof_mat: np.ndarray | None = None
        mu0_q_folds: list[np.ndarray] = []
        mu0_tr_raw_folds: list[np.ndarray] = []
        mu1_oof_mat: np.ndarray | None = None
        mu1_q_folds: list[np.ndarray] = []
        mu1_tr_raw_folds: list[np.ndarray] = []

        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            A_tr = A[tr_idx]
            Y_tr = Y_s[tr_idx]
            inner_e = _swap_symmetric_folds(study.A_ctx[tr_idx], 3, seed=seed + 101 + k)

            # Propensity fold models
            pe_va, pe_q = self._fit_propensity_fold(bf_tr, bf_va, bf_q, A_tr, inner_e, seed=seed + 201 + k)
            if e_oof_mat is None:
                e_oof_mat = np.empty((n, pe_va.shape[1]), dtype=np.float64)
            e_oof_mat[va_idx] = pe_va
            e_q_folds.append(pe_q)

            # Pooled 100%-sample symmetric Block-FWL S-learner (doubles effective sample size!)
            s0_va, s0_q, s1_va, s1_q = self._fit_pooled_symmetric_arm_fold(
                bf_tr, bf_va, bf_q, A_tr, Y_tr, inner_e, is_binary=is_bin
            )

            # Arm 0 & Arm 1 outcome fold models (IDENTICAL code & IDENTICAL seed => exact swap equivariance!)
            # Predict on both tr_idx and va_idx so Stage 4 X-learner gets 100% zero-leakage disjoint-arm nuisances!
            n_tr_k = len(tr_idx)
            bf_tr_va = LocalBlockFeatures(
                blocks={bk: np.vstack([bf_tr.blocks[bk], bf_va.blocks[bk]]) for bk in bf_tr.block_order},
                feature_names=bf_tr.feature_names,
                block_order=bf_tr.block_order,
            )
            for arm_val in (0, 1):
                arm_mask = A_tr == arm_val
                bf_arm = LocalBlockFeatures(
                    blocks={bk: bf_tr.blocks[bk][arm_mask] for bk in bf_tr.block_order},
                    feature_names=bf_tr.feature_names,
                    block_order=bf_tr.block_order,
                )
                pa_tr_va, pa_q = self._fit_outcome_fold(
                    bf_arm,
                    bf_tr_va,
                    bf_q,
                    Y_tr[arm_mask],
                    is_binary=is_bin,
                    seed=seed + 301 + k,
                )
                pa_tr = pa_tr_va[:n_tr_k]
                pa_va = pa_tr_va[n_tr_k:]
                s_va = s0_va if arm_val == 0 else s1_va
                s_q = s0_q if arm_val == 0 else s1_q
                pa_va = np.column_stack([pa_va, s_va])
                pa_q = np.column_stack([pa_q, s_q])
                if arm_val == 0:
                    if mu0_oof_mat is None:
                        mu0_oof_mat = np.empty((n, pa_va.shape[1]), dtype=np.float64)
                    mu0_oof_mat[va_idx] = pa_va
                    mu0_q_folds.append(pa_q)
                    mu0_tr_raw_folds.append(pa_tr)
                else:
                    if mu1_oof_mat is None:
                        mu1_oof_mat = np.empty((n, pa_va.shape[1]), dtype=np.float64)
                    mu1_oof_mat[va_idx] = pa_va
                    mu1_q_folds.append(pa_q)
                    mu1_tr_raw_folds.append(pa_tr)

        assert e_oof_mat is not None and mu0_oof_mat is not None and mu1_oof_mat is not None
        e_q_mat = np.mean(np.stack(e_q_folds, axis=0), axis=0)
        mu0_q_mat = np.mean(np.stack(mu0_q_folds, axis=0), axis=0)
        mu1_q_mat = np.mean(np.stack(mu1_q_folds, axis=0), axis=0)

        # Strictly nested OOF simplex stacking for nuisances
        e_oof_raw, e_q_raw, w_e_stack = _nested_stack_predictions(
            e_oof_mat, e_q_mat, A, folds, is_binary=True
        )
        mu0_oof, mu0_q_raw, w_m0_stack = _nested_stack_predictions(
            mu0_oof_mat, mu0_q_mat, Y_s, folds, is_binary=is_bin, fit_mask=(A < 0.5)
        )
        mu1_oof, mu1_q_raw, w_m1_stack = _nested_stack_predictions(
            mu1_oof_mat, mu1_q_mat, Y_s, folds, is_binary=is_bin, fit_mask=(A > 0.5)
        )

        # Build strictly fold-k-nested zero-leakage disjoint-arm predictions on tr_idx for X-learner
        mu0_tr_folds: list[np.ndarray] = []
        mu1_tr_folds: list[np.ndarray] = []
        n_arm_cols = mu0_tr_raw_folds[0].shape[1]
        for k in range(K):
            m0_tr_mask = (A < 0.5) & (folds != k)
            m1_tr_mask = (A > 0.5) & (folds != k)
            if int(np.sum(m0_tr_mask)) >= 10:
                w0_k = (
                    _solve_simplex_weights_logloss(mu0_oof_mat[m0_tr_mask, :n_arm_cols], Y_s[m0_tr_mask])
                    if is_bin
                    else _solve_simplex_weights_mse(mu0_oof_mat[m0_tr_mask, :n_arm_cols], Y_s[m0_tr_mask])
                )
            else:
                w0_k = np.full(n_arm_cols, 1.0 / n_arm_cols, dtype=np.float64)
            if int(np.sum(m1_tr_mask)) >= 10:
                w1_k = (
                    _solve_simplex_weights_logloss(mu1_oof_mat[m1_tr_mask, :n_arm_cols], Y_s[m1_tr_mask])
                    if is_bin
                    else _solve_simplex_weights_mse(mu1_oof_mat[m1_tr_mask, :n_arm_cols], Y_s[m1_tr_mask])
                )
            else:
                w1_k = np.full(n_arm_cols, 1.0 / n_arm_cols, dtype=np.float64)
            mu0_tr_folds.append(mu0_tr_raw_folds[k] @ w0_k)
            mu1_tr_folds.append(mu1_tr_raw_folds[k] @ w1_k)

        # Cross-fitted Platt recalibration of propensity (exact swap-equivariant) + overlap clip
        e_oof_cal = np.empty(n, dtype=np.float64)
        for k in range(K):
            tr_m = folds != k
            va_m = folds == k
            cal = PlattRecalibration.fit(e_oof_raw[tr_m], A[tr_m], min_rows=30)
            e_oof_cal[va_m] = cal.transform(e_oof_raw[va_m])
        cal_full = PlattRecalibration.fit(e_oof_raw, A, min_rows=30)
        e_q_cal = cal_full.transform(e_q_raw)

        # Keep Platt calibration only if it improves OOF log-loss
        ll_raw = -float(np.mean(A * np.log(np.clip(e_oof_raw, 1e-6, 1 - 1e-6)) + (1 - A) * np.log1p(-np.clip(e_oof_raw, 1e-6, 1 - 1e-6))))
        ll_cal = -float(np.mean(A * np.log(np.clip(e_oof_cal, 1e-6, 1 - 1e-6)) + (1 - A) * np.log1p(-np.clip(e_oof_cal, 1e-6, 1 - 1e-6))))
        if ll_cal < ll_raw:
            e_oof_use, e_q_use = e_oof_cal, e_q_cal
        else:
            e_oof_use, e_q_use = e_oof_raw, e_q_raw

        eta_clip = (
            float(self.prop_clip)
            if self.prop_clip is not None
            else float(np.clip(1.0 / (2.5 * np.sqrt(max(n, 100))), 0.015, 0.04))
        )
        e_oof = np.clip(e_oof_use, eta_clip, 1.0 - eta_clip)
        e_q = np.clip(e_q_use, eta_clip, 1.0 - eta_clip)

        # Stage 3: Cross-Fitted Weighted-Intercept TMLE for ATE & Arm Means + Honest EIF SE
        if is_bin:
            psi0_s, mu0_star, _ = _tmle_binary_arm(Y_s, 1.0 - A, mu0_oof, 1.0 - e_oof)
            psi1_s, mu1_star, _ = _tmle_binary_arm(Y_s, A, mu1_oof, e_oof)
        else:
            psi0_s, mu0_star, _ = _tmle_continuous_arm(Y_s, 1.0 - A, mu0_oof, 1.0 - e_oof)
            psi1_s, mu1_star, _ = _tmle_continuous_arm(Y_s, A, mu1_oof, e_oof)

        ate_s = psi1_s - psi0_s
        phi_i = (
            (mu1_star - mu0_star - ate_s)
            + (A / e_oof) * (Y_s - mu1_star)
            - ((1.0 - A) / (1.0 - e_oof)) * (Y_s - mu0_star)
        )
        ate_se_s = float(np.sqrt(max(float(np.var(phi_i, ddof=1)) / n, 1e-12)))

        # Stage 4: Cross-Fitted Stacked Orthogonal CATE Engine with Null Anchor
        tau_ctx_s, tau_q_s, _, cate_diag = self._fit_cate_stack(
            fold_blocks,
            A,
            Y_s,
            e_oof,
            mu0_oof,
            mu1_oof,
            e_q,
            mu0_q_raw,
            mu1_q_raw,
            ate_s,
            folds,
            is_binary=is_bin,
            seed=seed,
            study=study,
            ext_proto=ext_proto,
            parse_cache=parse_cache,
            mu0_tr_folds=mu0_tr_folds,
            mu1_tr_folds=mu1_tr_folds,
        )

        # Stage 5: Theorem 3.2 Covariate-Shift-Free Pooled Midpoint Reconstruction
        # Fit stacked prognostic Super-Learner on ALL n patients via Y_mid = Y - (A - 0.5) * tau
        b_oof_mat: np.ndarray | None = None
        b_q_folds: list[np.ndarray] = []
        tau_tr_list = cate_diag["tau_tr_for_mid"]
        for k, (tr_idx, va_idx, bf_tr, bf_va, bf_q) in enumerate(fold_blocks):
            y_mid_tr = Y_s[tr_idx] - (A[tr_idx] - 0.5) * tau_tr_list[k]
            pb_va, pb_q = self._fit_outcome_fold(
                bf_tr,
                bf_va,
                bf_q,
                y_mid_tr,
                is_binary=False,  # Y_mid is continuous even for binary Y!
                seed=seed + 701 + k,
                A_tr_for_screen=A[tr_idx],
                fast_midpoint=is_bin,
            )
            if b_oof_mat is None:
                b_oof_mat = np.empty((n, pb_va.shape[1]), dtype=np.float64)
            b_oof_mat[va_idx] = pb_va
            b_q_folds.append(pb_q)

        assert b_oof_mat is not None
        b_q_mat = np.mean(np.stack(b_q_folds, axis=0), axis=0)
        # Include cross-fitted arm midpoint 0.5*(mu0 + mu1) as an additional candidate inside midpoint stack!
        b_arm_oof = 0.5 * (mu0_oof + mu1_oof)
        b_arm_q = 0.5 * (mu0_q_raw + mu1_q_raw)
        b_oof_all = np.column_stack([b_arm_oof, b_oof_mat])
        b_q_all = np.column_stack([b_arm_q, b_q_mat])

        # Stack midpoint candidates against shift-free pseudo-midpoint target Y_mid_oof
        y_mid_oof = Y_s - (A - 0.5) * np.clip(tau_ctx_s, -0.95, 0.95) if is_bin else Y_s - (A - 0.5) * tau_ctx_s
        b_ctx_s, b_q_s, w_b_stack = _nested_stack_predictions(
            b_oof_all, b_q_all, y_mid_oof, folds, is_binary=False
        )
        if is_bin:
            b_ctx_s = np.clip(b_ctx_s, 1e-4, 1.0 - 1e-4)
            b_q_s = np.clip(b_q_s, 1e-4, 1.0 - 1e-4)

        # Stage 6: Coupled Counterfactual Calibration + Box-TMLE Shift
        mu0_q_s, mu1_q_s, tau_q_final_s = _calibrate_and_reconstruct_arms(
            b_ctx_s,
            b_q_s,
            tau_ctx_s,
            tau_q_s,
            A,
            Y_s,
            e_oof,
            psi0_s,
            psi1_s,
            is_binary=is_bin,
        )

        return CausalPrediction(
            mu0=mu0_q_s * y_std + y_mean,
            mu1=mu1_q_s * y_std + y_mean,
            cate=tau_q_final_s * y_std,
            ate=ate_s * y_std,
            ate_se=ate_se_s * y_std,
            propensity_q=e_q,
            extra={
                "nuis_e_weights": [float(x) for x in w_e_stack],
                "nuis_mu0_weights": [float(x) for x in w_m0_stack],
                "nuis_mu1_weights": [float(x) for x in w_m1_stack],
                "midpoint_weights": [float(x) for x in w_b_stack],
                "cate_candidates": cate_diag["cate_candidates"],
                "cate_weights": cate_diag["cate_weights"],
                "cate_gamma": cate_diag["cate_gamma"],
                "cate_oof_z": cate_diag["cate_oof_z"],
                "eta_clip": eta_clip,
            },
        )
