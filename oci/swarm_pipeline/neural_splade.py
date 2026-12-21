"""Frozen Clinical SPLADE note representation & strictly fold-local sparse/SVD blocks.

Provides ``FrozenClinicalSpladeEmbedder`` as a drop-in pluggable block provider
for ``MultimodalLongitudinalFeaturizerV2`` and ``UnifiedCausalPipelineV35+`` with:

1. **Strictly offline frozen inference** (``local_files_only=True``, zero backprop,
   zero causal-pattern priors, immediate GPU weight release & ``empty_cache()``).
2. **Row-independent, same-day burst-invariant Stage 1 encoding & longitudinal pooling:**
   - Overlapping 64-token chunks by default (``max_length=64``, ``chunk_overlap=16``,
     ``max_chunks_per_note=128`` -> up to ~5,904 content tokens/note coverage).
   - Compact ``(uint16 indices, float32 values)`` SHA-256 content-hash caching.
   - Exact elementwise ``max`` across chunks -> per-note sparse vector in ``R^{2*V_p}``.
   - Per-day elementwise ``max`` first (guaranteeing exact same-day duplicate invariance),
     then patient-level ``splade_max`` (exact elementwise max across all pre-index days),
     ``splade_rec60`` (index-anchored exponential recency across distinct days),
     ``splade_delta`` (late_max - early_max), and 9 semantic cosine trajectory scalars.
3. **Strictly fold-local ``p >> n``-safe Stage 2 compression & named sparse block:**
   - Fits strictly on training rows ``tr`` (EXACT ``0.0`` query-batch and validation-fold
     leakage, exact row-order and duplicate-burst invariance).
   - Emits three cleanly separated blocks:
     - ``neural_semantic_svd`` (compact, up to 48d: ``splade_max`` SVD + ``splade_rec60`` SVD)
     - ``neural_drift_svd`` (compact: ``splade_delta`` SVD + 9 semantic trajectory scalars)
     - ``text_splade_sparse`` (high-dim, up to ``max_sparse_features`` fold-filtered named
       clinical terms ``splade_aff__<word>`` / ``splade_neg__<word>`` with ``df_tr >= min_df``,
       soft-standardized strictly on ``tr``).

Strictly ZERO ``benchmarks`` imports, ZERO ``np.empty``, ZERO hardcoded clinical terms.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal, Sequence

import numpy as np
from scipy import sparse as sp_sparse
from scipy.sparse.linalg import LinearOperator, svds

from oci.longitudinal.clinical_splade import (
    is_clinical_splade_checkpoint,
    load_clinical_splade_checkpoint,
)
from .featurizer import BlockFeatures
from .neural_text import (
    DEFAULT_DRIFT_BLOCK_NAME,
    DEFAULT_SEMANTIC_BLOCK_NAME,
    SEMANTIC_TRAJ_SCALAR_NAMES,
    _FoldRobustScalarScaler,
    _clean_markdown_text,
    _rms_standardize_fit,
    _rms_standardize_transform,
)

DEFAULT_CLINICAL_SPLADE_PATH = str(
    Path(__file__).resolve().parents[2] / "artifacts" / "clinical_splade_v2_biomedbert"
)
DEFAULT_SPLADE_SPARSE_BLOCK_NAME = "text_splade_sparse"

_MAX_GLOBAL_SPLADE_CACHE_ENTRIES = 250_000
_MAX_SAFE_CUDA_BATCH_SIZE = 64
_SPLADE_ACT_EPS = 0.05

_SPLADE_CACHE_LOCK = threading.Lock()
_GLOBAL_SPLADE_CACHE: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_GLOBAL_SPLADE_HITS = 0
_GLOBAL_SPLADE_MISSES = 0


def clear_global_splade_cache() -> None:
    """Clear the process-wide Clinical SPLADE chunk cache."""
    global _GLOBAL_SPLADE_HITS, _GLOBAL_SPLADE_MISSES
    with _SPLADE_CACHE_LOCK:
        _GLOBAL_SPLADE_CACHE.clear()
        _GLOBAL_SPLADE_HITS = 0
        _GLOBAL_SPLADE_MISSES = 0


def global_splade_cache_stats() -> dict[str, int]:
    """Return process-wide Clinical SPLADE chunk cache statistics."""
    with _SPLADE_CACHE_LOCK:
        return {
            "entries": len(_GLOBAL_SPLADE_CACHE),
            "hits": _GLOBAL_SPLADE_HITS,
            "misses": _GLOBAL_SPLADE_MISSES,
        }


def _sparse_elemwise_max_pairs(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact elementwise maximum over compact (uint16 indices, float32 values) sparse vectors."""
    if not pairs:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32)
    if len(pairs) == 1:
        return pairs[0][0], pairs[0][1]
    acc: dict[int, float] = {}
    for idx_arr, val_arr in pairs:
        for i_v, v_v in zip(idx_arr.tolist(), val_arr.tolist()):
            prev = acc.get(i_v)
            if prev is None or v_v > prev:
                acc[i_v] = v_v
    if not acc:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32)
    keys = sorted(acc.keys())
    return (
        np.asarray(keys, dtype=np.uint16),
        np.asarray([acc[k] for k in keys], dtype=np.float32),
    )


def _sparse_weighted_sum_pairs(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted linear combination of compact sparse vectors."""
    acc: dict[int, float] = {}
    for (idx_arr, val_arr), w in zip(pairs, weights.tolist()):
        if w == 0.0:
            continue
        for i_v, v_v in zip(idx_arr.tolist(), val_arr.tolist()):
            acc[i_v] = acc.get(i_v, 0.0) + w * v_v
    if not acc:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32)
    keys = [k for k in sorted(acc.keys()) if abs(acc[k]) > 1e-6]
    return (
        np.asarray(keys, dtype=np.uint16),
        np.asarray([acc[k] for k in keys], dtype=np.float32),
    )


def _sparse_diff_pairs(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Signed difference a - b between two compact sparse vectors."""
    acc: dict[int, float] = {}
    for i_v, v_v in zip(a[0].tolist(), a[1].tolist()):
        acc[i_v] = v_v
    for i_v, v_v in zip(b[0].tolist(), b[1].tolist()):
        acc[i_v] = acc.get(i_v, 0.0) - v_v
    keys = [k for k in sorted(acc.keys()) if abs(acc[k]) > 1e-6]
    if not keys:
        return np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32)
    return (
        np.asarray(keys, dtype=np.uint16),
        np.asarray([acc[k] for k in keys], dtype=np.float32),
    )


def _sparse_norm(pair: tuple[np.ndarray, np.ndarray]) -> float:
    if pair[1].size == 0:
        return 0.0
    return float(np.linalg.norm(pair[1].astype(np.float64)))


def _sparse_cos(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
) -> float:
    na = _sparse_norm(a)
    nb = _sparse_norm(b)
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    ia, va = a
    ib, vb = b
    if ia.size == 0 or ib.size == 0:
        return 0.0
    # Two-pointer sorted intersection dot product
    i = j = 0
    la, lb = int(ia.size), int(ib.size)
    dot = 0.0
    while i < la and j < lb:
        ka = int(ia[i])
        kb = int(ib[j])
        if ka == kb:
            dot += float(va[i]) * float(vb[j])
            i += 1
            j += 1
        elif ka < kb:
            i += 1
        else:
            j += 1
    return float(max(-1.0, min(1.0, dot / (na * nb))))


def _pairs_to_csr(
    rows: Sequence[tuple[np.ndarray, np.ndarray]],
    n_cols: int,
) -> sp_sparse.csr_matrix:
    """Convert list of compact (indices, values) pairs to float64 CSR matrix."""
    n_rows = len(rows)
    if n_rows == 0 or n_cols == 0:
        return sp_sparse.csr_matrix((n_rows, n_cols), dtype=np.float64)
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    total_nnz = 0
    for r, (idx_arr, _) in enumerate(rows):
        total_nnz += int(idx_arr.size)
        indptr[r + 1] = total_nnz
    if total_nnz == 0:
        return sp_sparse.csr_matrix((n_rows, n_cols), dtype=np.float64)
    indices = np.zeros(total_nnz, dtype=np.int32)
    data = np.zeros(total_nnz, dtype=np.float64)
    pos = 0
    for idx_arr, val_arr in rows:
        k = int(idx_arr.size)
        if k > 0:
            indices[pos : pos + k] = idx_arr.astype(np.int32)
            data[pos : pos + k] = val_arr.astype(np.float64)
            pos += k
    return sp_sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_cols), dtype=np.float64)


def _fit_sparse_centered_svd(
    X_csr: sp_sparse.csr_matrix,
    valid_mask: np.ndarray,
    active_cols: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic fold-local centered SVD on active sparse columns (zero-leakage, sign-canonical)."""
    n_rows = int(X_csr.shape[0])
    p_act = int(active_cols.size)
    if n_components <= 0 or n_rows < 2 or p_act == 0:
        return (
            np.zeros(p_act, dtype=np.float64),
            np.zeros((p_act, 0), dtype=np.float64),
            np.zeros((n_rows, 0), dtype=np.float64),
        )
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size < 2:
        return (
            np.zeros(p_act, dtype=np.float64),
            np.zeros((p_act, 0), dtype=np.float64),
            np.zeros((n_rows, 0), dtype=np.float64),
        )

    X_val_csr = X_csr[valid_idx][:, active_cols].tocsr()
    mu = np.asarray(X_val_csr.mean(axis=0), dtype=np.float64).ravel()

    max_rank = min(int(n_components), int(valid_idx.size) - 1, p_act)
    if max_rank <= 0:
        return mu, np.zeros((p_act, 0), dtype=np.float64), np.zeros((n_rows, 0), dtype=np.float64)

    # Full dense economy SVD when compact (< 32 MB); implicit-centering sparse LinearOperator svds when large
    # (avoids multi-GB dense allocation at n=20k x 19,792 active SPLADE columns, Astra §7.3).
    n_v = int(valid_idx.size)
    if (n_v * p_act <= 4_000_000) and (min(n_v, p_act) <= 512 or p_act <= 2048):
        Xc = X_val_csr.toarray().astype(np.float64, copy=False) - mu[None, :]
        _, s_vals, vt = np.linalg.svd(Xc, full_matrices=False)
        keep = s_vals[:max_rank] > 1e-10
        k_eff = int(np.sum(keep))
        if k_eff == 0:
            return mu, np.zeros((p_act, 0), dtype=np.float64), np.zeros((n_rows, 0), dtype=np.float64)
        V = vt[:k_eff].T.copy()
    else:
        X_val_csc = X_val_csr.tocsc()

        def _matvec(v: np.ndarray) -> np.ndarray:
            v1 = np.asarray(v, dtype=np.float64).ravel()
            return np.asarray(X_val_csr @ v1, dtype=np.float64).ravel() - float(np.dot(mu, v1))

        def _rmatvec(u: np.ndarray) -> np.ndarray:
            u1 = np.asarray(u, dtype=np.float64).ravel()
            return np.asarray(X_val_csc.T @ u1, dtype=np.float64).ravel() - mu * float(np.sum(u1))

        def _matmat(M: np.ndarray) -> np.ndarray:
            M2 = np.asarray(M, dtype=np.float64)
            return np.asarray(X_val_csr @ M2, dtype=np.float64) - (mu @ M2)[None, :]

        def _rmatmat(U: np.ndarray) -> np.ndarray:
            U2 = np.asarray(U, dtype=np.float64)
            return np.asarray(X_val_csc.T @ U2, dtype=np.float64) - mu[:, None] * np.sum(U2, axis=0, keepdims=True)

        linop = LinearOperator(
            shape=(n_v, p_act),
            matvec=_matvec,
            rmatvec=_rmatvec,
            matmat=_matmat,
            rmatmat=_rmatmat,
            dtype=np.float64,
        )
        _, s_vals, vt = svds(linop, k=max_rank, random_state=42)
        ord_s = np.argsort(-s_vals)
        s_vals = s_vals[ord_s]
        vt = vt[ord_s]
        keep = s_vals > 1e-10
        k_eff = int(np.sum(keep))
        if k_eff == 0:
            return mu, np.zeros((p_act, 0), dtype=np.float64), np.zeros((n_rows, 0), dtype=np.float64)
        V = vt[:k_eff].T.copy()

    # Deterministic sign canonicalization on largest-magnitude loading
    for j in range(V.shape[1]):
        col = V[:, j]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            V[:, j] = -col

    scores = np.zeros((n_rows, V.shape[1]), dtype=np.float64)
    scores[valid_idx] = np.asarray(X_val_csr @ V, dtype=np.float64) - (mu @ V)[None, :]
    return np.ascontiguousarray(mu, dtype=np.float64), np.ascontiguousarray(V, dtype=np.float64), scores


def _transform_sparse_centered_svd(
    X_csr: sp_sparse.csr_matrix,
    valid_mask: np.ndarray,
    active_cols: np.ndarray,
    mu: np.ndarray,
    V: np.ndarray,
) -> np.ndarray:
    n_rows = int(X_csr.shape[0])
    k_eff = int(V.shape[1])
    if k_eff == 0 or n_rows == 0 or active_cols.size == 0:
        return np.zeros((n_rows, k_eff), dtype=np.float64)
    scores = np.zeros((n_rows, k_eff), dtype=np.float64)
    valid_idx = np.where(valid_mask)[0]
    if valid_idx.size > 0:
        X_sub_csr = X_csr[valid_idx][:, active_cols].tocsr()
        scores[valid_idx] = np.asarray(X_sub_csr @ V, dtype=np.float64) - (mu @ V)[None, :]
    return scores


# ---------------------------------------------------------------------------
# Stage 1 Patient Sparse Batch & Study Cache
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatientSpladeBatch:
    """Row-independent per-patient longitudinal Clinical SPLADE sparse representations."""

    max_csr: sp_sparse.csr_matrix        # (n, 2*V_p) exact burst-invariant peak across pre-index days
    rec_csr: sp_sparse.csr_matrix        # (n, 2*V_p) index-anchored recency weighted across days
    delta_csr: sp_sparse.csr_matrix      # (n, 2*V_p) late_max - early_max across distinct days
    traj_scalars: np.ndarray             # (n, 9) float64 pure semantic trajectory scalars
    has_notes: np.ndarray                # (n,) bool
    has_multi_notes: np.ndarray          # (n,) bool (>=2 distinct pre-index days)
    has_temporal_span: np.ndarray        # (n,) bool (day span > 0)
    term_names: tuple[str, ...]          # length 2*V_p ("splade_aff__<w>", "splade_neg__<w>")
    encoder_fingerprint: str

    @property
    def n_samples(self) -> int:
        return int(self.has_notes.shape[0])

    @property
    def sparse_dim(self) -> int:
        return int(self.max_csr.shape[1])

    def slice_rows(self, idx: np.ndarray | slice) -> PatientSpladeBatch:
        return PatientSpladeBatch(
            max_csr=self.max_csr[idx],
            rec_csr=self.rec_csr[idx],
            delta_csr=self.delta_csr[idx],
            traj_scalars=np.ascontiguousarray(self.traj_scalars[idx], dtype=np.float64),
            has_notes=np.ascontiguousarray(self.has_notes[idx], dtype=bool),
            has_multi_notes=np.ascontiguousarray(self.has_multi_notes[idx], dtype=bool),
            has_temporal_span=np.ascontiguousarray(self.has_temporal_span[idx], dtype=bool),
            term_names=self.term_names,
            encoder_fingerprint=self.encoder_fingerprint,
        )


def _hash_histories_content(histories: Sequence[Any] | None) -> str:
    """Fast deterministic SHA-256 over ordered patient pre-index note contents for cache safety."""
    if histories is None:
        return "none"
    h = hashlib.sha256()
    h.update(f"n={len(histories)}|".encode("utf-8"))
    for p_i, hist in enumerate(histories):
        notes = getattr(hist, "notes", None) or ()
        h.update(f"p{p_i}:{len(notes)};".encode("utf-8"))
        for nt in notes:
            if isinstance(nt, dict):
                d = nt.get("day", nt.get("day_from_index", 0.0))
                t = str(nt.get("text", "") or "")
            else:
                d = getattr(nt, "day", getattr(nt, "day_from_index", 0.0))
                t = str(getattr(nt, "text", "") or "")
            h.update(f"{d}:".encode("utf-8"))
            h.update(t.encode("utf-8", errors="replace"))
            h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class SpladeStudyCache:
    """Row-independent Stage 1 Clinical SPLADE cache bound to exact ordered history contents."""

    study_id: str
    n_ctx: int
    n_q: int
    encoder_fingerprint: str
    recency_tau_days: float
    ctx_embeds: PatientSpladeBatch | None
    q_embeds: PatientSpladeBatch | None
    ctx_content_sha256: str = ""
    q_content_sha256: str = ""
    encode_stats: dict[str, float] = field(default_factory=dict)

    def matches(
        self,
        study: Any,
        *,
        encoder_fingerprint: str,
        recency_tau_days: float,
    ) -> bool:
        if not (
            self.study_id == study.study_id
            and self.n_ctx == int(study.n_ctx)
            and self.n_q == int(study.n_q)
            and self.encoder_fingerprint == encoder_fingerprint
            and abs(self.recency_tau_days - float(recency_tau_days)) < 1e-12
        ):
            return False
        if self.ctx_content_sha256 != _hash_histories_content(getattr(study, "histories_ctx", None)):
            return False
        if self.q_content_sha256 != _hash_histories_content(getattr(study, "histories_q", None)):
            return False
        return True


# ---------------------------------------------------------------------------
# FrozenClinicalSpladeEmbedder (Drop-in Provider for FeaturizerV2 & V3.5/V3.6)
# ---------------------------------------------------------------------------


class FrozenClinicalSpladeEmbedder:
    """Offline frozen Clinical SPLADE embedder with fold-local SVD + named sparse blocks."""

    def __init__(
        self,
        *,
        model_name_or_path: str | Path = DEFAULT_CLINICAL_SPLADE_PATH,
        device: str = "auto",
        precision: Literal["auto", "fp16", "bf16", "fp32"] = "auto",
        batch_size: int = 64,
        max_length: int = 64,
        chunk_overlap: int = 16,
        max_chunks_per_note: int = 128,
        strip_markdown: bool = True,
        recency_tau_days: float = 60.0,
        semantic_max_dim: int = 32,
        semantic_recency_dim: int = 16,
        drift_svd_dim: int = 12,
        min_sparse_df: float = 0.01,
        max_sparse_features: int = 1024,
        min_active_val: float = _SPLADE_ACT_EPS,
        clip_value: float = 10.0,
        use_global_cache: bool = True,
        semantic_block_name: str = DEFAULT_SEMANTIC_BLOCK_NAME,
        drift_block_name: str = DEFAULT_DRIFT_BLOCK_NAME,
        sparse_block_name: str = DEFAULT_SPLADE_SPARSE_BLOCK_NAME,
        include_sparse_block: bool = True,
        encode_fn: Any | None = None,
        encode_fn_terms: Sequence[str] | None = None,
        encode_fn_id: str | None = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.device = str(device)
        if precision not in ("auto", "fp16", "bf16", "fp32"):
            raise ValueError(f"Unsupported precision={precision!r}")
        self.precision = str(precision)
        self.batch_size = max(1, min(int(batch_size), _MAX_SAFE_CUDA_BATCH_SIZE))
        self.max_length = max(32, min(int(max_length), 512))
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.max_length // 2))
        self.max_chunks_per_note = max(1, int(max_chunks_per_note))
        self.strip_markdown = bool(strip_markdown)
        self.recency_tau_days = max(1.0, float(recency_tau_days))
        self.semantic_max_dim = max(0, int(semantic_max_dim))
        self.semantic_recency_dim = max(0, int(semantic_recency_dim))
        self.drift_svd_dim = max(0, int(drift_svd_dim))
        self.min_sparse_df = float(min_sparse_df)
        self.max_sparse_features = max(0, int(max_sparse_features))
        self.min_active_val = float(min_active_val)
        self.clip_value = float(clip_value)
        self.use_global_cache = bool(use_global_cache)
        self.semantic_block_name = str(semantic_block_name)
        self.drift_block_name = str(drift_block_name)
        self.sparse_block_name = str(sparse_block_name)
        self.include_sparse_block = bool(include_sparse_block)
        self._encode_fn = encode_fn
        self._encode_fn_terms = tuple(encode_fn_terms) if encode_fn_terms is not None else ()
        self._encode_fn_id = encode_fn_id or (
            f"custom_splade:{id(encode_fn)}" if encode_fn is not None else None
        )

        self._local_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._term_names_cache: tuple[str, ...] | None = None
        self._vocab_sha_cache: str | None = None
        self._last_encode_stats: dict[str, float] = {}
        self._reset_fit_state()

    def _reset_fit_state(self) -> None:
        self._fitted: bool = False
        self._active: bool = False
        self._has_temporal: bool = False
        self._has_multi: bool = False
        self._sparse_dim: int = 0
        self._active_cols: np.ndarray = np.zeros(0, dtype=np.int64)
        self._max_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._max_V: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._max_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._max_s_rms: float = 1.0
        self._rec_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._rec_V: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._rec_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._rec_s_rms: float = 1.0
        self._delta_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._delta_V: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._delta_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._delta_s_rms: float = 1.0
        self._traj_scaler = _FoldRobustScalarScaler(clip_value=self.clip_value)
        self._sparse_cols: np.ndarray = np.zeros(0, dtype=np.int64)
        self._sparse_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self._sparse_scale: np.ndarray = np.ones(0, dtype=np.float64)
        self._sem_feat_names: list[str] = []
        self._drift_feat_names: list[str] = []
        self._sparse_feat_names: list[str] = []

    @property
    def block_order(self) -> tuple[str, ...]:
        if self.include_sparse_block:
            return (self.semantic_block_name, self.drift_block_name, self.sparse_block_name)
        return (self.semantic_block_name, self.drift_block_name)

    def _load_vocab_metadata(self) -> tuple[tuple[str, ...], str]:
        if self._term_names_cache is not None and self._vocab_sha_cache is not None:
            return self._term_names_cache, self._vocab_sha_cache
        if self._encode_fn is not None:
            terms = self._encode_fn_terms
            if terms and not (terms[0].startswith("splade_aff__") or terms[0].startswith("splade_neg__")):
                full = tuple(f"splade_aff__{t}" for t in terms) + tuple(f"splade_neg__{t}" for t in terms)
            else:
                full = tuple(terms)
            sha = hashlib.sha256("\n".join(full).encode("utf-8")).hexdigest()
            self._term_names_cache, self._vocab_sha_cache = full, sha
            return full, sha
        vp = Path(self.model_name_or_path) / "pruned_vocab.json"
        if not vp.exists():
            return (), "missing_vocab"
        meta = json.loads(vp.read_text(encoding="utf-8"))
        words = list(meta["vocab_terms"])
        cfg_p = Path(self.model_name_or_path) / "splade_config.json"
        channels = ["aff", "neg"]
        if cfg_p.exists():
            try:
                scfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                ch_raw = scfg.get("channels")
                if isinstance(ch_raw, list) and len(ch_raw) in (2, 3):
                    channels = [str(c) for c in ch_raw]
            except Exception:
                pass
        full = tuple(f"splade_{ch}__{w}" for ch in channels for w in words)
        sha = str(meta.get("vocab_sha256", "unknown"))
        self._term_names_cache, self._vocab_sha_cache = full, sha
        return full, sha

    @property
    def encoder_fingerprint(self) -> str:
        _, vsha = self._load_vocab_metadata()
        if self._encode_fn is not None:
            return (
                f"splade_fn={self._encode_fn_id}|vsha={vsha[:16]}|md={int(self.strip_markdown)}"
                f"|len={self.max_length}|ov={self.chunk_overlap}|mc={self.max_chunks_per_note}"
            )
        from .neural_numeric import compute_encoder_weights_sha256, compute_tokenizer_sha256

        w_sha = compute_encoder_weights_sha256(self.model_name_or_path) or "missing_w"
        t_sha = compute_tokenizer_sha256(self.model_name_or_path) or "missing_t"
        return (
            f"splade_model={self.model_name_or_path}|vsha={vsha[:16]}|w={w_sha[:16]}|t={t_sha[:16]}"
            f"|prec={self.precision}|len={self.max_length}|ov={self.chunk_overlap}"
            f"|mc={self.max_chunks_per_note}|md={int(self.strip_markdown)}|eps={self.min_active_val}|ch=sc3"
        )

    def clone(self) -> FrozenClinicalSpladeEmbedder:
        return FrozenClinicalSpladeEmbedder(
            model_name_or_path=self.model_name_or_path,
            device=self.device,
            precision=self.precision,
            batch_size=self.batch_size,
            max_length=self.max_length,
            chunk_overlap=self.chunk_overlap,
            max_chunks_per_note=self.max_chunks_per_note,
            strip_markdown=self.strip_markdown,
            recency_tau_days=self.recency_tau_days,
            semantic_max_dim=self.semantic_max_dim,
            semantic_recency_dim=self.semantic_recency_dim,
            drift_svd_dim=self.drift_svd_dim,
            min_sparse_df=self.min_sparse_df,
            max_sparse_features=self.max_sparse_features,
            min_active_val=self.min_active_val,
            clip_value=self.clip_value,
            use_global_cache=self.use_global_cache,
            semantic_block_name=self.semantic_block_name,
            drift_block_name=self.drift_block_name,
            sparse_block_name=self.sparse_block_name,
            include_sparse_block=self.include_sparse_block,
            encode_fn=self._encode_fn,
            encode_fn_terms=self._encode_fn_terms,
            encode_fn_id=self._encode_fn_id,
        )

    def _cache_key(self, text: str) -> str:
        payload = f"{self.encoder_fingerprint}\x00{text}".encode("utf-8", errors="replace")
        return hashlib.sha256(payload).hexdigest()

    def _cache_get(self, key: str) -> tuple[np.ndarray, np.ndarray] | None:
        global _GLOBAL_SPLADE_HITS
        if self.use_global_cache:
            with _SPLADE_CACHE_LOCK:
                val = _GLOBAL_SPLADE_CACHE.get(key)
                if val is not None:
                    _GLOBAL_SPLADE_CACHE.move_to_end(key)
                    _GLOBAL_SPLADE_HITS += 1
                    return val
            return None
        return self._local_cache.get(key)

    def _cache_put_many(self, items: Sequence[tuple[str, tuple[np.ndarray, np.ndarray]]]) -> None:
        global _GLOBAL_SPLADE_MISSES
        if not items:
            return
        if self.use_global_cache:
            with _SPLADE_CACHE_LOCK:
                for key, pair in items:
                    _GLOBAL_SPLADE_CACHE[key] = pair
                    _GLOBAL_SPLADE_CACHE.move_to_end(key)
                    _GLOBAL_SPLADE_MISSES += 1
                while len(_GLOBAL_SPLADE_CACHE) > _MAX_GLOBAL_SPLADE_CACHE_ENTRIES:
                    _GLOBAL_SPLADE_CACHE.popitem(last=False)
        else:
            for key, pair in items:
                self._local_cache[key] = pair

    def _resolve_device_and_dtype(self, torch_mod: Any) -> tuple[Any, Any, bool]:
        has_cuda = bool(torch_mod.cuda.is_available())
        req = self.device.strip().lower()
        if req == "cpu":
            return torch_mod.device("cpu"), torch_mod.float32, False
        if req == "auto":
            use_cuda = has_cuda
            dev = torch_mod.device("cuda:0" if has_cuda else "cpu")
        elif req.startswith("cuda"):
            use_cuda = has_cuda
            dev = torch_mod.device(req if has_cuda else "cpu")
        else:
            raise ValueError(f"Unsupported device={self.device!r}")
        if not use_cuda:
            return dev, torch_mod.float32, False
        if self.precision == "fp32":
            return dev, torch_mod.float32, True
        if self.precision == "bf16" or (self.precision == "auto" and torch_mod.cuda.is_bf16_supported()):
            return dev, torch_mod.bfloat16, True
        return dev, torch_mod.float16, True

    def _encode_missing_notes(
        self, missing_texts: list[str]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, dict[str, float]]:
        if self._encode_fn is not None:
            t0 = time.perf_counter()
            raw = np.asarray(self._encode_fn(missing_texts), dtype=np.float32)
            if raw.ndim != 2 or raw.shape[0] != len(missing_texts):
                raise ValueError(f"Custom encode_fn returned {raw.shape} for {len(missing_texts)} texts")
            dim = int(raw.shape[1])
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for r in range(raw.shape[0]):
                row = np.where(np.isfinite(raw[r]), raw[r], 0.0)
                nz = np.where(row > self.min_active_val)[0]
                out.append((nz.astype(np.uint16), row[nz].astype(np.float32)))
            return out, dim, {"n_notes_encoded": float(len(missing_texts)), "t_encode_s": time.perf_counter() - t0}

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch

        if not is_clinical_splade_checkpoint(self.model_name_or_path):
            raise FileNotFoundError(
                f"Clinical SPLADE checkpoint not found at {self.model_name_or_path!r}"
            )
        prev_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        dev, amp_dtype, use_cuda = self._resolve_device_and_dtype(torch)
        t_load0 = time.perf_counter()
        model: Any = None
        tok: Any = None
        try:
            if use_cuda:
                torch.cuda.init()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            model, tok, vocab_meta, splade_cfg = load_clinical_splade_checkpoint(
                self.model_name_or_path,
                device=dev,
                dtype=amp_dtype if (use_cuda and amp_dtype != torch.float32) else None,
                local_files_only=True,
            )
            t_load = time.perf_counter() - t_load0
            sparse_dim = int(splade_cfg["total_sparse_dim"])
            max_pos = int(getattr(model.bert.config, "max_position_embeddings", 512) or 512)
            eff_len = min(self.max_length, max_pos)
            inner_len = max(8, eff_len - 2)
            stride = max(1, inner_len - min(self.chunk_overlap, inner_len // 2))
            cls_id = int(tok.cls_token_id)
            sep_id = int(tok.sep_token_id)
            pad_id = int(tok.pad_token_id)

            t_enc0 = time.perf_counter()
            eff_ov = min(self.chunk_overlap, inner_len // 2)
            core_margin = max(1, eff_ov // 2) if eff_ov > 0 else 0

            # Sentence-level chunking + core-margin pooling (Astra 2026-12-21 §3.2 & §3.4):
            # 1) Encode complete sentences individually when <= inner_len (matches sentence-level
            #    SPLADE training, preserving 100% buried-sentence retention and preventing blind
            #    mid-word / mid-clause cuts like "den|##ies" or "denies | X").
            # 2) When a single unpunctuated run exceeds inner_len, slide overlapping sub-chunks
            #    with core-margin pooling so BERT attends across full context on both edges while
            #    pooling only interior tokens (every token pooled once with >= core_margin context).
            # 3) Deduplicate identical chunk sequences within each note (exact under max-pool) and
            #    only pack adjacent short sentences if unique sentences exceed max_chunks_per_note.
            import re as _re_sc
            _sent_split_re = _re_sc.compile(r"(?:\n+|(?<=[.!?])\s+)")
            _abbrev_end_re = _re_sc.compile(r"(?i)(?:\b(?:vs|dr|mr|mrs|ms|st|no|e\.g|i\.e|approx)\.|:\s*)$")

            note_sents: list[list[str]] = []
            flat_sents: list[str] = []
            for txt in missing_texts:
                raw_segs = [s.strip() for s in _sent_split_re.split(txt) if s.strip()]
                merged_segs: list[str] = []
                for seg in raw_segs:
                    if merged_segs and _abbrev_end_re.search(merged_segs[-1]):
                        merged_segs[-1] = f"{merged_segs[-1]} {seg}"
                    else:
                        merged_segs.append(seg)
                # Deduplicate identical sentences within the same note (exact under elementwise max)
                uniq_segs = list(dict.fromkeys(merged_segs))
                note_sents.append(uniq_segs)
                flat_sents.extend(uniq_segs)

            flat_tok_ids: list[list[int]] = []
            for s_off in range(0, len(flat_sents), 4096):
                enc_s = tok(
                    flat_sents[s_off : s_off + 4096],
                    add_special_tokens=False,
                    truncation=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )
                flat_tok_ids.extend(enc_s["input_ids"])

            def _build_chunks_for_sents(sent_id_lists: list[list[int]], pack_short: bool) -> tuple[list[list[int]], list[list[int]]]:
                c_ids_out: list[list[int]] = []
                c_pm_out: list[list[int]] = []
                cur_ids: list[int] = []

                def _flush_cur() -> None:
                    if cur_ids:
                        c_ids_out.append([cls_id, *cur_ids, sep_id])
                        c_pm_out.append([0, *([1] * len(cur_ids)), 0])
                        cur_ids.clear()

                for s_ids in sent_id_lists:
                    if not s_ids:
                        continue
                    if len(s_ids) <= inner_len:
                        if pack_short:
                            if cur_ids and len(cur_ids) + len(s_ids) > inner_len:
                                _flush_cur()
                            cur_ids.extend(s_ids)
                        else:
                            c_ids_out.append([cls_id, *s_ids, sep_id])
                            c_pm_out.append([0, *([1] * len(s_ids)), 0])
                    else:
                        if pack_short:
                            _flush_cur()
                        starts = list(range(0, len(s_ids), stride))
                        if len(starts) > 1 and starts[-1] + inner_len >= len(s_ids):
                            while len(starts) > 1 and starts[-2] + inner_len >= len(s_ids):
                                starts.pop()
                        for st in starts:
                            sub = s_ids[st : st + inner_len]
                            pm_sub = [1] * len(sub)
                            if core_margin > 0 and len(sub) > 2:
                                if st > 0:
                                    l_cut = min(core_margin, len(sub) - 1)
                                    for j_c in range(l_cut):
                                        pm_sub[j_c] = 0
                                if st + inner_len < len(s_ids):
                                    r_cut = min(core_margin, len(sub) - 1)
                                    for j_c in range(len(sub) - r_cut, len(sub)):
                                        pm_sub[j_c] = 0
                                if not any(pm_sub):
                                    pm_sub = [1] * len(sub)
                            c_ids_out.append([cls_id, *sub, sep_id])
                            c_pm_out.append([0, *pm_sub, 0])
                if pack_short:
                    _flush_cur()
                return c_ids_out, c_pm_out

            # Deduplicate identical (chunk_ids, chunk_pm) across the batch to avoid redundant BERT work
            uniq_chunk_map: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
            uniq_chunk_ids: list[list[int]] = []
            uniq_chunk_pm: list[list[int]] = []
            note_chunk_refs: list[list[int]] = [[] for _ in range(len(missing_texts))]

            s_cursor = 0
            for n_i, segs in enumerate(note_sents):
                n_segs = len(segs)
                sent_id_lists = flat_tok_ids[s_cursor : s_cursor + n_segs]
                s_cursor += n_segs

                note_chunks_ids, note_chunks_pm = _build_chunks_for_sents(sent_id_lists, pack_short=False)
                if len(note_chunks_ids) > self.max_chunks_per_note:
                    # Only pack adjacent sentences when unique sentences exceed max_chunks_per_note
                    note_chunks_ids, note_chunks_pm = _build_chunks_for_sents(sent_id_lists, pack_short=True)

                if not note_chunks_ids:
                    note_chunks_ids.append([cls_id, sep_id])
                    note_chunks_pm.append([0, 0])
                elif len(note_chunks_ids) > self.max_chunks_per_note:
                    pick = np.linspace(0, len(note_chunks_ids) - 1, num=self.max_chunks_per_note, dtype=np.int64)
                    note_chunks_ids = [note_chunks_ids[int(j)] for j in pick]
                    note_chunks_pm = [note_chunks_pm[int(j)] for j in pick]

                refs_n: list[int] = []
                for c_ids, c_pm in zip(note_chunks_ids, note_chunks_pm):
                    ck_key = (tuple(c_ids), tuple(c_pm))
                    uid = uniq_chunk_map.get(ck_key)
                    if uid is None:
                        uid = len(uniq_chunk_ids)
                        uniq_chunk_map[ck_key] = uid
                        uniq_chunk_ids.append(c_ids)
                        uniq_chunk_pm.append(c_pm)
                    refs_n.append(uid)
                note_chunk_refs[n_i] = refs_n

            n_chunks = len(uniq_chunk_ids)
            order = sorted(range(n_chunks), key=lambda i: (len(uniq_chunk_ids[i]), i))
            uniq_chunk_pairs: list[tuple[np.ndarray, np.ndarray]] = [
                (np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32))
            ] * n_chunks

            with torch.inference_mode():
                for off in range(0, n_chunks, self.batch_size):
                    b_idx = order[off : off + self.batch_size]
                    max_l = max(len(uniq_chunk_ids[i]) for i in b_idx)
                    inp_np = np.full((len(b_idx), max_l), pad_id, dtype=np.int64)
                    am_np = np.zeros((len(b_idx), max_l), dtype=np.int64)
                    pm_np = np.zeros((len(b_idx), max_l), dtype=np.int64)
                    for r, ci in enumerate(b_idx):
                        seq = uniq_chunk_ids[ci]
                        pseq = uniq_chunk_pm[ci]
                        l_s = len(seq)
                        inp_np[r, :l_s] = seq
                        am_np[r, :l_s] = 1
                        pm_np[r, :l_s] = pseq
                    inp = torch.from_numpy(inp_np).to(dev, non_blocking=use_cuda)
                    am = torch.from_numpy(am_np).to(dev, non_blocking=use_cuda)
                    pm = torch.from_numpy(pm_np).to(dev, non_blocking=use_cuda)
                    if use_cuda and amp_dtype != torch.float32:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            z_full = model.encode_splade_tokens(inp, am, pool_mask=pm)["z_full"].float()
                    else:
                        z_full = model.encode_splade_tokens(inp, am, pool_mask=pm)["z_full"].float()
                    z_np = z_full.cpu().numpy()
                    for r, ci in enumerate(b_idx):
                        row = z_np[r]
                        nz = np.where(row > self.min_active_val)[0]
                        uniq_chunk_pairs[ci] = (
                            nz.astype(np.uint16),
                            row[nz].astype(np.float32),
                        )
                    del inp, am, pm, z_full, z_np
            if use_cuda:
                torch.cuda.synchronize(dev)
            peak_res = float(torch.cuda.max_memory_reserved(dev)) / (1024.0**3) if use_cuda else 0.0
        finally:
            del model, tok
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            torch.set_num_threads(prev_torch_threads)

        t_enc = time.perf_counter() - t_enc0
        note_pairs = [
            _sparse_elemwise_max_pairs([uniq_chunk_pairs[uid] for uid in refs])
            for refs in note_chunk_refs
        ]
        stats = {
            "n_notes_encoded": float(len(missing_texts)),
            "n_chunks_encoded": float(n_chunks),
            "t_load_s": float(t_load),
            "t_encode_s": float(t_enc),
            "peak_reserved_gib": float(peak_res),
            "used_cuda": 1.0 if use_cuda else 0.0,
        }
        return note_pairs, sparse_dim, stats

    def encode_texts_sparse(
        self, texts: Sequence[str]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, dict[str, float]]:
        """Encode raw texts into compact sparse (uint16, float32) vectors with SHA-256 caching."""
        cleaned = [
            _clean_markdown_text(str(t or "")) if self.strip_markdown else str(t or "").strip()
            for t in texts
        ]
        term_names, _ = self._load_vocab_metadata()
        dim_known = len(term_names)

        uniq_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        n_hits = 0

        for txt in sorted(set(cleaned)):
            if not txt:
                uniq_map[txt] = (np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32))
                continue
            ck = self._cache_key(txt)
            hit = self._cache_get(ck)
            if hit is not None:
                uniq_map[txt] = hit
                n_hits += 1
            else:
                missing_texts.append(txt)
                missing_keys.append(ck)

        stats: dict[str, float] = {
            "n_unique_notes": float(len(set(cleaned))),
            "n_cache_hits": float(n_hits),
            "n_notes_encoded": 0.0,
        }
        if missing_texts:
            encoded, dim_enc, st = self._encode_missing_notes(missing_texts)
            if dim_known == 0:
                dim_known = dim_enc
            stats.update(st)
            to_put: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = []
            for txt, ck, pair in zip(missing_texts, missing_keys, encoded):
                uniq_map[txt] = pair
                to_put.append((ck, pair))
            self._cache_put_many(to_put)

        self._last_encode_stats = dict(stats)
        return [uniq_map[t] for t in cleaned], dim_known, stats

    def embed_histories(
        self,
        histories: Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> PatientSpladeBatch:
        """Row-independent, burst-invariant per-patient longitudinal Clinical SPLADE pooling."""
        term_names, _ = self._load_vocab_metadata()
        if histories is None or len(histories) == 0:
            n = int(n_rows_fallback) if histories is None else 0
            d = len(term_names)
            empty_csr = sp_sparse.csr_matrix((n, d), dtype=np.float64)
            return PatientSpladeBatch(
                max_csr=empty_csr,
                rec_csr=empty_csr.copy(),
                delta_csr=empty_csr.copy(),
                traj_scalars=np.zeros((n, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64),
                has_notes=np.zeros(n, dtype=bool),
                has_multi_notes=np.zeros(n, dtype=bool),
                has_temporal_span=np.zeros(n, dtype=bool),
                term_names=term_names,
                encoder_fingerprint=self.encoder_fingerprint,
            )

        n_pats = len(histories)
        per_pat_notes: list[list[tuple[float, str]]] = []
        all_unique_texts: set[str] = set()
        for h in histories:
            raw_notes = getattr(h, "notes", None) or ()
            kept: list[tuple[float, str]] = []
            for nt in raw_notes:
                if isinstance(nt, dict):
                    d_raw = nt.get("day", nt.get("day_from_index", 0.0))
                    t_raw = str(nt.get("text", "") or "")
                else:
                    d_raw = getattr(nt, "day", getattr(nt, "day_from_index", 0.0))
                    t_raw = str(getattr(nt, "text", "") or "")
                try:
                    day = float(d_raw)
                except Exception:
                    day = 0.0
                if not math.isfinite(day) or day > 0.0:
                    continue
                txt = _clean_markdown_text(t_raw) if self.strip_markdown else t_raw.strip()
                if txt:
                    kept.append((day, txt))
                    all_unique_texts.add(txt)
            kept.sort(key=lambda item: (item[0], item[1]))
            per_pat_notes.append(kept)

        if not all_unique_texts:
            d = len(term_names)
            empty_csr = sp_sparse.csr_matrix((n_pats, d), dtype=np.float64)
            return PatientSpladeBatch(
                max_csr=empty_csr,
                rec_csr=empty_csr.copy(),
                delta_csr=empty_csr.copy(),
                traj_scalars=np.zeros((n_pats, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64),
                has_notes=np.zeros(n_pats, dtype=bool),
                has_multi_notes=np.zeros(n_pats, dtype=bool),
                has_temporal_span=np.zeros(n_pats, dtype=bool),
                term_names=term_names,
                encoder_fingerprint=self.encoder_fingerprint,
            )

        uniq_sorted = sorted(all_unique_texts)
        uniq_pairs, dim, _ = self.encode_texts_sparse(uniq_sorted)
        txt_to_pair = dict(zip(uniq_sorted, uniq_pairs))
        if not term_names:
            term_names = tuple(f"splade_dim_{j:05d}" for j in range(dim))

        max_rows: list[tuple[np.ndarray, np.ndarray]] = []
        rec_rows: list[tuple[np.ndarray, np.ndarray]] = []
        delta_rows: list[tuple[np.ndarray, np.ndarray]] = []
        traj_scalars = np.zeros((n_pats, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64)
        has_notes = np.zeros(n_pats, dtype=bool)
        has_multi = np.zeros(n_pats, dtype=bool)
        has_span = np.zeros(n_pats, dtype=bool)

        empty_pair = (np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.float32))
        tau = self.recency_tau_days

        for p_i, notes in enumerate(per_pat_notes):
            if not notes:
                max_rows.append(empty_pair)
                rec_rows.append(empty_pair)
                delta_rows.append(empty_pair)
                continue
            has_notes[p_i] = True

            # Aggregate per distinct pre-index day via exact elementwise max first
            # -> guarantees 100% duplicate-burst invariance for ALL blocks (max, rec, delta, traj)!
            day_groups: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {}
            for day, txt in notes:
                day_groups.setdefault(day, []).append(txt_to_pair[txt])
            sorted_days = sorted(day_groups.keys())
            day_pairs = [_sparse_elemwise_max_pairs(day_groups[d]) for d in sorted_days]
            n_days = len(sorted_days)

            p_max = _sparse_elemwise_max_pairs(day_pairs)
            max_rows.append(p_max)

            if n_days == 1:
                rec_rows.append(p_max)
                delta_rows.append(empty_pair)
                continue

            has_multi[p_i] = True
            span = sorted_days[-1] - sorted_days[0]
            if span > 1e-9:
                has_span[p_i] = True

            # Index-anchored recency weighting across distinct pre-index days
            days_arr = np.asarray(sorted_days, dtype=np.float64)
            log_w = np.clip(days_arr / tau, -50.0, 0.0)
            w = np.exp(log_w - float(np.max(log_w)))
            w = w / max(float(np.sum(w)), 1e-12)
            p_rec = _sparse_weighted_sum_pairs(day_pairs, w)
            rec_rows.append(p_rec)

            # Late-half max minus early-half max
            mid = n_days // 2
            p_early = _sparse_elemwise_max_pairs(day_pairs[:mid])
            p_late = _sparse_elemwise_max_pairs(day_pairs[mid:])
            delta_rows.append(_sparse_diff_pairs(p_late, p_early))

            # 9 pure semantic cosine trajectory scalars (zero cadence counts)
            norms = np.asarray([_sparse_norm(pr) for pr in day_pairs], dtype=np.float64)
            consec_d = np.asarray(
                [1.0 - _sparse_cos(day_pairs[k - 1], day_pairs[k]) for k in range(1, n_days)],
                dtype=np.float64,
            )
            dist_from_base = np.asarray(
                [1.0 - _sparse_cos(day_pairs[0], day_pairs[k]) for k in range(1, n_days)],
                dtype=np.float64,
            )
            dist_from_max = np.asarray(
                [1.0 - _sparse_cos(p_max, day_pairs[k]) for k in range(n_days)],
                dtype=np.float64,
            )
            traj_scalars[p_i, 0] = float(np.mean(consec_d))
            traj_scalars[p_i, 1] = float(np.max(consec_d))
            traj_scalars[p_i, 2] = float(consec_d[-1])
            traj_scalars[p_i, 3] = float(np.std(norms) / max(float(np.mean(norms)), 1e-8))
            traj_scalars[p_i, 4] = float(np.mean(dist_from_max))
            traj_scalars[p_i, 5] = float(np.max(dist_from_base))
            traj_scalars[p_i, 6] = float(dist_from_base[-1])
            traj_scalars[p_i, 7] = float(1.0 - _sparse_cos(p_early, p_late))
            traj_scalars[p_i, 8] = float(1.0 - _sparse_cos(p_rec, p_max))

        return PatientSpladeBatch(
            max_csr=_pairs_to_csr(max_rows, dim),
            rec_csr=_pairs_to_csr(rec_rows, dim),
            delta_csr=_pairs_to_csr(delta_rows, dim),
            traj_scalars=traj_scalars,
            has_notes=has_notes,
            has_multi_notes=has_multi,
            has_temporal_span=has_span,
            term_names=term_names,
            encoder_fingerprint=self.encoder_fingerprint,
        )

    def prepare_cache(self, study: Any) -> SpladeStudyCache:
        """Encode context and query patient histories COMPLETELY SEPARATELY (zero query leakage)."""
        ctx_embeds = (
            self.embed_histories(study.histories_ctx, n_rows_fallback=int(study.n_ctx))
            if getattr(study, "histories_ctx", None) is not None
            else None
        )
        ctx_stats = dict(self._last_encode_stats)
        q_embeds = (
            self.embed_histories(study.histories_q, n_rows_fallback=int(study.n_q))
            if getattr(study, "histories_q", None) is not None
            else None
        )
        q_stats = dict(self._last_encode_stats)
        combined = dict(ctx_stats)
        combined["q_n_notes_encoded"] = float(q_stats.get("n_notes_encoded", 0.0))
        combined["peak_reserved_gib"] = max(
            float(ctx_stats.get("peak_reserved_gib", 0.0)),
            float(q_stats.get("peak_reserved_gib", 0.0)),
        )
        return SpladeStudyCache(
            study_id=study.study_id,
            n_ctx=int(study.n_ctx),
            n_q=int(study.n_q),
            encoder_fingerprint=self.encoder_fingerprint,
            recency_tau_days=self.recency_tau_days,
            ctx_embeds=ctx_embeds,
            q_embeds=q_embeds,
            ctx_content_sha256=_hash_histories_content(getattr(study, "histories_ctx", None)),
            q_content_sha256=_hash_histories_content(getattr(study, "histories_q", None)),
            encode_stats=combined,
        )

    # ------------------------------------------------------------------
    # Stage 2: Strictly Fold-Local SVD + Named Sparse Block
    # ------------------------------------------------------------------

    def _coerce_batch(
        self,
        inputs: PatientSpladeBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> PatientSpladeBatch:
        if isinstance(inputs, PatientSpladeBatch):
            return inputs
        return self.embed_histories(inputs, n_rows_fallback=n_rows_fallback)

    def _pack_blocks(
        self,
        Z_sem: np.ndarray,
        Z_drift: np.ndarray,
        Z_sparse: np.ndarray,
    ) -> BlockFeatures:
        blocks: dict[str, np.ndarray] = {
            self.semantic_block_name: np.ascontiguousarray(Z_sem, dtype=np.float64),
            self.drift_block_name: np.ascontiguousarray(Z_drift, dtype=np.float64),
        }
        fnames: dict[str, list[str]] = {
            self.semantic_block_name: list(self._sem_feat_names),
            self.drift_block_name: list(self._drift_feat_names),
        }
        if self.include_sparse_block:
            blocks[self.sparse_block_name] = np.ascontiguousarray(Z_sparse, dtype=np.float64)
            fnames[self.sparse_block_name] = list(self._sparse_feat_names)
        meta: dict[str, Any] = {
            "neural_encoder_model": self.model_name_or_path,
            "neural_encoder_fingerprint": self.encoder_fingerprint,
            "neural_embed_dim": int(self._sparse_dim),
            "neural_active": bool(self._active),
            "neural_has_temporal": bool(self._has_temporal),
            "splade_n_active_terms_tr": int(self._active_cols.size),
            "splade_n_sparse_cols": int(Z_sparse.shape[1]) if self.include_sparse_block else 0,
        }
        return BlockFeatures(
            blocks=blocks,
            feature_names=fnames,
            block_order=self.block_order,
            metadata=meta,
        )

    def fit_transform(
        self,
        train_inputs: PatientSpladeBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> BlockFeatures:
        """Fit strictly on training rows and emit compact SVD + named sparse blocks."""
        self._reset_fit_state()
        batch = self._coerce_batch(train_inputs, n_rows_fallback=n_rows_fallback)
        n = batch.n_samples
        d = batch.sparse_dim
        self._sparse_dim = d

        n_with_notes = int(np.sum(batch.has_notes))
        if d == 0 or n_with_notes < 2:
            self._fitted = True
            return self._pack_blocks(
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )

        # Strictly tr-only DF filter: keep terms appearing in >= max(2, min_sparse_df * n_with_notes)
        tr_valid = batch.max_csr[batch.has_notes]
        nnz_per_col = np.asarray((tr_valid > self.min_active_val).sum(axis=0)).ravel()
        min_cnt = max(2, int(math.ceil(self.min_sparse_df * n_with_notes)))
        active_cols = np.where(nnz_per_col >= min_cnt)[0].astype(np.int64)
        if active_cols.size == 0:
            # Fallback to any column present in >= 2 training patients
            active_cols = np.where(nnz_per_col >= 2)[0].astype(np.int64)
        if active_cols.size == 0:
            self._fitted = True
            return self._pack_blocks(
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )

        self._active = True
        self._active_cols = active_cols
        min_temporal = max(2, int(0.02 * n_with_notes))
        self._has_temporal = int(np.sum(batch.has_temporal_span)) >= min_temporal
        self._has_multi = int(np.sum(batch.has_multi_notes)) >= min_temporal

        # --- Block 1: Compact semantic SVD (splade_max SVD + splade_rec60 SVD) ---
        sem_parts: list[np.ndarray] = []
        sem_names: list[str] = []

        self._max_mu, self._max_V, S_max = _fit_sparse_centered_svd(
            batch.max_csr, batch.has_notes, active_cols, self.semantic_max_dim
        )
        if S_max.shape[1] > 0:
            Z_max, self._max_s_mu, self._max_s_rms = _rms_standardize_fit(
                S_max, clip_value=self.clip_value
            )
            sem_parts.append(Z_max)
            sem_names.extend(f"splade_svd__max_{j:02d}" for j in range(Z_max.shape[1]))

        if self._has_temporal and self.semantic_recency_dim > 0:
            self._rec_mu, self._rec_V, S_rec = _fit_sparse_centered_svd(
                batch.rec_csr, batch.has_notes, active_cols, self.semantic_recency_dim
            )
            if S_rec.shape[1] > 0:
                Z_rec, self._rec_s_mu, self._rec_s_rms = _rms_standardize_fit(
                    S_rec, clip_value=self.clip_value
                )
                sem_parts.append(Z_rec)
                sem_names.extend(f"splade_svd__rec_{j:02d}" for j in range(Z_rec.shape[1]))

        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)
        self._sem_feat_names = sem_names

        # --- Block 2: Compact drift SVD + 9 burst-invariant semantic trajectory scalars ---
        drift_parts: list[np.ndarray] = []
        drift_names: list[str] = []

        if self._has_temporal and self.drift_svd_dim > 0:
            self._delta_mu, self._delta_V, S_delta = _fit_sparse_centered_svd(
                batch.delta_csr, batch.has_temporal_span, active_cols, self.drift_svd_dim
            )
            if S_delta.shape[1] > 0:
                Z_d, self._delta_s_mu, self._delta_s_rms = _rms_standardize_fit(
                    S_delta, clip_value=self.clip_value
                )
                drift_parts.append(Z_d)
                drift_names.extend(f"splade_drift__svd_{j:02d}" for j in range(Z_d.shape[1]))

        if self._has_multi:
            Z_traj = self._traj_scaler.fit_transform(batch.traj_scalars)
            if Z_traj.shape[1] > 0:
                drift_parts.append(Z_traj)
                drift_names.extend(
                    nm
                    for nm, keep in zip(
                        SEMANTIC_TRAJ_SCALAR_NAMES, self._traj_scaler.keep_mask, strict=True
                    )
                    if keep
                )
        else:
            self._traj_scaler.fit_transform(np.zeros((n, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64))

        Z_drift = np.hstack(drift_parts) if drift_parts else np.zeros((n, 0), dtype=np.float64)
        self._drift_feat_names = drift_names

        # --- Block 3: High-dim fold-filtered named sparse SPLADE terms (sparse moments first!) ---
        Z_sparse = np.zeros((n, 0), dtype=np.float64)
        self._sparse_feat_names = []
        if self.include_sparse_block and self.max_sparse_features > 0:
            X_act_csr = batch.max_csr[:, active_cols].tocsr()
            mu_c = np.asarray(X_act_csr.mean(axis=0), dtype=np.float64).ravel()
            ex2_c = np.asarray(X_act_csr.multiply(X_act_csr).mean(axis=0), dtype=np.float64).ravel()
            var_c = np.maximum(ex2_c - mu_c * mu_c, 0.0)
            sd_c = np.sqrt(var_c)
            keep_nz = sd_c > 1e-8
            if np.any(keep_nz):
                cand_loc = np.where(keep_nz)[0]
                order_loc = sorted(
                    cand_loc.tolist(),
                    key=lambda loc: (
                        -round(float(var_c[loc]), 10),
                        batch.term_names[int(active_cols[loc])],
                    ),
                )[: self.max_sparse_features]
                order_loc.sort(key=lambda loc: batch.term_names[int(active_cols[loc])])
                sel_cols = active_cols[order_loc]
                sel_mu = mu_c[order_loc]
                sel_sd = sd_c[order_loc]
                self._sparse_cols = np.ascontiguousarray(sel_cols, dtype=np.int64)
                self._sparse_mean = np.ascontiguousarray(sel_mu, dtype=np.float64)
                self._sparse_scale = np.ascontiguousarray(sel_sd, dtype=np.float64)
                self._sparse_feat_names = [batch.term_names[int(c)] for c in sel_cols]
                # Densify ONLY the selected <= max_sparse_features columns (never all active cols!)
                X_sel_tr = batch.max_csr[:, sel_cols].toarray().astype(np.float64, copy=False)
                Z_sparse = np.clip(
                    (X_sel_tr - sel_mu[None, :]) / sel_sd[None, :],
                    -self.clip_value,
                    self.clip_value,
                )

        self._fitted = True
        return self._pack_blocks(Z_sem, Z_drift, Z_sparse)

    def fit(
        self,
        train_inputs: PatientSpladeBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> FrozenClinicalSpladeEmbedder:
        self.fit_transform(train_inputs, n_rows_fallback=n_rows_fallback)
        return self

    def transform(
        self,
        inputs: PatientSpladeBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> BlockFeatures:
        if not self._fitted:
            raise RuntimeError("FrozenClinicalSpladeEmbedder must be fitted before transform()")
        batch = self._coerce_batch(inputs, n_rows_fallback=n_rows_fallback)
        n = batch.n_samples
        if not self._active:
            return self._pack_blocks(
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )

        if batch.sparse_dim == 0:
            max_csr = sp_sparse.csr_matrix((n, self._sparse_dim), dtype=np.float64)
            rec_csr = max_csr
            delta_csr = max_csr
            has_notes = np.zeros(n, dtype=bool)
            has_span = np.zeros(n, dtype=bool)
            traj_sc = np.zeros((n, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64)
        else:
            if batch.sparse_dim != self._sparse_dim:
                raise ValueError(
                    f"SPLADE sparse dim mismatch: fitted with {self._sparse_dim}, got {batch.sparse_dim}"
                )
            max_csr, rec_csr, delta_csr = batch.max_csr, batch.rec_csr, batch.delta_csr
            has_notes, has_span, traj_sc = batch.has_notes, batch.has_temporal_span, batch.traj_scalars

        sem_parts: list[np.ndarray] = []
        if self._max_V.shape[1] > 0:
            S_max = _transform_sparse_centered_svd(max_csr, has_notes, self._active_cols, self._max_mu, self._max_V)
            sem_parts.append(
                _rms_standardize_transform(S_max, self._max_s_mu, self._max_s_rms, clip_value=self.clip_value)
            )
        if self._has_temporal and self._rec_V.shape[1] > 0:
            S_rec = _transform_sparse_centered_svd(rec_csr, has_notes, self._active_cols, self._rec_mu, self._rec_V)
            sem_parts.append(
                _rms_standardize_transform(S_rec, self._rec_s_mu, self._rec_s_rms, clip_value=self.clip_value)
            )
        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)

        drift_parts: list[np.ndarray] = []
        if self._has_temporal and self._delta_V.shape[1] > 0:
            S_d = _transform_sparse_centered_svd(delta_csr, has_span, self._active_cols, self._delta_mu, self._delta_V)
            drift_parts.append(
                _rms_standardize_transform(S_d, self._delta_s_mu, self._delta_s_rms, clip_value=self.clip_value)
            )
        if self._has_multi and np.any(self._traj_scaler.keep_mask):
            drift_parts.append(self._traj_scaler.transform(traj_sc))
        Z_drift = np.hstack(drift_parts) if drift_parts else np.zeros((n, 0), dtype=np.float64)

        if self.include_sparse_block and self._sparse_cols.size > 0:
            X_sel = max_csr[:, self._sparse_cols].toarray().astype(np.float64, copy=False)
            Z_sparse = np.clip(
                (X_sel - self._sparse_mean[None, :]) / self._sparse_scale[None, :],
                -self.clip_value,
                self.clip_value,
            )
        else:
            Z_sparse = np.zeros((n, 0), dtype=np.float64)

        return self._pack_blocks(Z_sem, Z_drift, Z_sparse)

    def _valid_cache(self, study: Any, cache: SpladeStudyCache | None) -> SpladeStudyCache | None:
        if cache is not None and cache.matches(
            study,
            encoder_fingerprint=self.encoder_fingerprint,
            recency_tau_days=self.recency_tau_days,
        ):
            return cache
        return None

    def fit_transform_fold(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: SpladeStudyCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures]:
        tr_idx = np.asarray(train_idx, dtype=np.int64)
        va_idx = np.asarray(val_idx, dtype=np.int64)
        c = self._valid_cache(study, cache)
        if c is not None and c.ctx_embeds is not None:
            return (
                self.fit_transform(c.ctx_embeds.slice_rows(tr_idx)),
                self.transform(c.ctx_embeds.slice_rows(va_idx)),
            )
        h_ctx = getattr(study, "histories_ctx", None)
        if h_ctx is None:
            return (
                self.fit_transform(None, n_rows_fallback=int(tr_idx.size)),
                self.transform(None, n_rows_fallback=int(va_idx.size)),
            )
        return (
            self.fit_transform(tuple(h_ctx[int(i)] for i in tr_idx)),
            self.transform(tuple(h_ctx[int(i)] for i in va_idx)),
        )

    def fit_transform_fold_with_query(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: SpladeStudyCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures, BlockFeatures]:
        tr_bf, va_bf = self.fit_transform_fold(study, train_idx, val_idx, cache=cache)
        c = self._valid_cache(study, cache)
        if c is not None:
            q_bf = self.transform(c.q_embeds, n_rows_fallback=int(study.n_q))
        else:
            q_bf = self.transform(getattr(study, "histories_q", None), n_rows_fallback=int(study.n_q))
        return tr_bf, va_bf, q_bf


__all__ = [
    "DEFAULT_CLINICAL_SPLADE_PATH",
    "DEFAULT_SPLADE_SPARSE_BLOCK_NAME",
    "FrozenClinicalSpladeEmbedder",
    "PatientSpladeBatch",
    "SpladeStudyCache",
    "clear_global_splade_cache",
    "global_splade_cache_stats",
]
