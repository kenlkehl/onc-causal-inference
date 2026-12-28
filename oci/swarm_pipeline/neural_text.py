"""Frozen clinical neural note representation & strictly fold-local longitudinal compression.

Provides ``FrozenClinicalNoteEmbedder`` as a clean, pluggable block provider that
attaches compact dense clinical semantic blocks (``neural_semantic_svd`` and
``neural_drift_svd`` by default, configurable to match any downstream block schema)
to ``BlockFeatures`` / ``UnifiedCausalPipelineV2`` / ``MultimodalLongitudinalFeaturizerV2``.

Core guarantees:
1. Frozen general/biomedical pretrained language encoders ONLY (strictly offline
   ``local_files_only=True``, zero fine-tuning/backprop, zero causal-pattern prior).
2. Strict GPU safety & clean automatic CPU fallback: runs under ``torch.inference_mode()``,
   fp16/bf16 on CUDA with bounded batch size (<=64) and sequence length (<=384),
   keeping peak VRAM strictly < 3.0 GiB (typically ~0.22 GiB for TinyOncBERT),
   immediately releasing GPU weights + ``torch.cuda.empty_cache()`` after encoding.
3. Strictly row-independent deterministic note encoding with SHA-256 content-hash
   caching and long-note sliding-window / head-tail chunk pooling so late sections
   (e.g., Assessment & Plan / Impression) of long clinical notes are preserved.
4. Strictly fold-local centering, deterministic centered SVD/PCA compression with
   spectrum-preserving block-RMS scaling, and fold-local robust scaling of purely
   semantic longitudinal trajectory stats: EXACT 0.0 query-batch leakage, EXACT 0.0
   validation-fold leakage, exact treatment-swap & row-order invariance, and graceful
   empty ``(n, 0)`` blocks when a study has no notes.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import hashlib
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy import linalg as sp_linalg

from .featurizer import BlockFeatures

# Default local offline clinical oncology encoder (6L/384d, ~22.7M params, 87 MB,
# distilled with clinical negation-flip contrastive repulsion & 512-token note MLM).
DEFAULT_CLINICAL_ENCODER_PATH = (
    "/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d"
)

OFFLINE_ENCODER_PRESETS: Mapping[str, Mapping[str, str]] = {
    "tinyoncbert": {
        "model_id": DEFAULT_CLINICAL_ENCODER_PATH,
        "pooling": "mean",
    },
    "pubmedbert": {
        "model_id": "NeuML/pubmedbert-base-embeddings",
        "pooling": "mean",
    },
    "bio_clinicalbert": {
        "model_id": "emilyalsentzer/Bio_ClinicalBERT",
        "pooling": "mean",
    },
    "biomedbert": {
        "model_id": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "pooling": "mean",
    },
    "modernbert": {
        "model_id": "answerdotai/ModernBERT-base",
        "pooling": "mean",
    },
}

DEFAULT_SEMANTIC_BLOCK_NAME = "neural_semantic_svd"
DEFAULT_DRIFT_BLOCK_NAME = "neural_drift_svd"
NEURAL_BLOCK_ORDER: tuple[str, ...] = (
    DEFAULT_SEMANTIC_BLOCK_NAME,
    DEFAULT_DRIFT_BLOCK_NAME,
)

# Purely semantic longitudinal trajectory scalars (zero visit-count / cadence leakage).
SEMANTIC_TRAJ_SCALAR_NAMES: tuple[str, ...] = (
    "sem_traj__mean_consec_cos_shift",
    "sem_traj__max_consec_cos_shift",
    "sem_traj__last_consec_cos_shift",
    "sem_traj__norm_volatility",
    "sem_traj__dispersion_from_mean",
    "sem_traj__max_dist_from_baseline",
    "sem_traj__last_dist_from_baseline",
    "sem_traj__late_vs_early_cos_dist",
    "sem_traj__rec_vs_mean_cos_dist",
)

_IQR_TO_SD = 1.3489795003921634
_BUCKET_STEP = 32
_MAX_GLOBAL_CACHE_ENTRIES = 250_000
_MAX_SAFE_CUDA_BATCH_SIZE = 64
_MAX_SAFE_SEQ_LENGTH = 384

# General markdown formatting cleanup (zero clinical vocabulary).
_MD_HR_RE = re.compile(r"^\s*(?:[-*_=\u2014]\s*){3,}\s*$", flags=re.MULTILINE)
_MD_HEADER_RE = re.compile(r"^\s*#{1,6}\s*", flags=re.MULTILINE)
_MD_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*", flags=re.DOTALL)
_MD_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)", flags=re.DOTALL)
_MD_BULLET_RE = re.compile(r"^\s*[-*\u2022]\s+", flags=re.MULTILINE)
_MD_BACKTICK_RE = re.compile(r"`+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_WS_COLLAPSE_RE = re.compile(r"\s+")

# Process-wide pure content-hash memoization cache:
# key = sha256(encoder_fingerprint + "\x00" + canonical_text) -> (unit_emb_fp32, raw_norm_float)
# Positional long-doc cache uses a separate table + domain tag so raw vs dedup views never collide.
_GLOBAL_CACHE_LOCK = threading.Lock()
_GLOBAL_NOTE_CACHE: OrderedDict[str, tuple[np.ndarray, float]] = OrderedDict()
_GLOBAL_POS_CACHE: OrderedDict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]] = OrderedDict()
_HF_FROZEN_MODEL_CACHE: dict[tuple[str, str, str], tuple[Any, Any]] = {}
_GLOBAL_CACHE_HITS = 0
_GLOBAL_CACHE_MISSES = 0


def clear_global_note_cache() -> None:
    """Clear the process-wide content-hash note embedding cache and counters."""
    global _GLOBAL_CACHE_HITS, _GLOBAL_CACHE_MISSES
    with _GLOBAL_CACHE_LOCK:
        _GLOBAL_NOTE_CACHE.clear()
        _GLOBAL_POS_CACHE.clear()
        _HF_FROZEN_MODEL_CACHE.clear()
        _GLOBAL_CACHE_HITS = 0
        _GLOBAL_CACHE_MISSES = 0


def global_note_cache_stats() -> dict[str, int]:
    """Return process-wide content-hash cache size, hits, and misses."""
    with _GLOBAL_CACHE_LOCK:
        return {
            "entries": len(_GLOBAL_NOTE_CACHE),
            "hits": _GLOBAL_CACHE_HITS,
            "misses": _GLOBAL_CACHE_MISSES,
        }


def _clean_markdown_text(text: str) -> str:
    """Fast, general markdown/whitespace cleanup preserving all wording and numbers."""
    if not text:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    # Fast path when no markdown punctuation appears
    if ("*" in out) or ("#" in out) or ("`" in out) or ("__" in out) or ("\u2022" in out) or ("---" in out) or ("\u2014" in out):
        out = _MD_HR_RE.sub("", out)
        out = _MD_HEADER_RE.sub("", out)
        out = _MD_BOLD_STAR_RE.sub(r"\1", out).replace("**", "")
        out = _MD_BOLD_UNDER_RE.sub(r"\1", out)
        out = _MD_BACKTICK_RE.sub("", out)
        out = _MD_BULLET_RE.sub("", out)
    if "  " in out or "\t" in out:
        out = "\n".join(_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.split("\n"))
    else:
        out = "\n".join(ln.strip() for ln in out.split("\n"))
    if "\n\n\n" in out:
        out = _MULTI_NL_RE.sub("\n\n", out)
    return out.strip()


def _split_doc_segments(text: str, *, strip_markdown: bool = True) -> list[tuple[str, str]]:
    """Split a note into ordered (cleaned_segment, lower_norm_key) pairs using pure punctuation/newline boundaries."""
    cleaned = _clean_markdown_text(text) if strip_markdown else str(text)
    segs: list[tuple[str, str]] = []
    for raw_seg in _SENT_SPLIT_RE.split(cleaned):
        cs = _WS_COLLAPSE_RE.sub(" ", raw_seg).strip()
        if not cs:
            continue
        segs.append((cs, cs.lower()))
    return segs


def extract_cross_visit_novel_notes(
    notes_with_days: Sequence[tuple[float, str]],
    *,
    strip_markdown: bool = True,
) -> list[tuple[float, str]]:
    """Domain-general chronological cross-visit verbatim sentence/paragraph deduplication.

    Groups strictly by distinct ascending pre-index days ``d_1 < d_2 < ... < d_L <= 0``.
    On each later day ``d_l`` (``l >= 2``), drops segments whose normalized text appeared
    verbatim on any strictly earlier day ``d_r < d_l`` while PRESERVING natural within-note
    document order. Same-day novel documents are deduplicated and sorted canonically for
    exact 0.0 invariance to same-day note permutation and duplicate-note bursts.
    """
    by_day: dict[float, list[str]] = {}
    for day_f, raw_t in notes_with_days:
        if not math.isfinite(day_f) or day_f > 0.0:
            continue
        by_day.setdefault(float(day_f), []).append(str(raw_t))
    uniq_days = sorted(by_day.keys())
    if len(uniq_days) < 2:
        return []

    seen_earlier: set[str] = set()
    out: list[tuple[float, str]] = []
    for d_pos, day_f in enumerate(uniq_days):
        day_keys: set[str] = set()
        day_novel_docs: set[str] = set()
        for raw_t in by_day[day_f]:
            segs = _split_doc_segments(raw_t, strip_markdown=strip_markdown)
            for _, nk in segs:
                day_keys.add(nk)
            if d_pos > 0:
                seen_in_note: set[str] = set()
                kept: list[str] = []
                for cs, nk in segs:
                    if nk not in seen_earlier and nk not in seen_in_note:
                        kept.append(cs)
                        seen_in_note.add(nk)
                if kept:
                    day_novel_docs.add(" ".join(kept))
        seen_earlier.update(day_keys)
        for doc in sorted(day_novel_docs):
            out.append((day_f, doc))
    return out


def strip_copy_forward_blocks_for_numeric(
    notes_with_days: Sequence[tuple[float, str]],
    *,
    strip_markdown: bool = True,
    min_block_segments: int = 2,
    min_single_segment_chars: int = 100,
) -> list[tuple[float, str]]:
    """Strip verbatim multi-sentence/long-paragraph carried-forward blocks from later visits only.

    Guarantees:
    - Earliest pre-index visit ``d_1`` is NEVER modified.
    - Short isolated repeated measurements (1 short sentence < ``min_single_segment_chars``)
      are NEVER stripped, preserving non-copy-forward longitudinal numeric notes verbatim.
    - Contiguous carried-forward blocks (``>= min_block_segments`` consecutive verbatim
      matching segments OR a single verbatim matching segment ``>= min_single_segment_chars``)
      copied from strictly earlier days ``d_r < d_l`` are stripped from day ``d_l`` when
      non-empty text remains.
    - Strictly day-grouped with canonical same-day ordering (exact 0.0 note-order invariance).
    """
    by_day: dict[float, list[str]] = {}
    for day_f, raw_t in notes_with_days:
        if not math.isfinite(day_f) or day_f > 0.0:
            continue
        by_day.setdefault(float(day_f), []).append(str(raw_t))
    uniq_days = sorted(by_day.keys())
    if not uniq_days:
        return []
    if len(uniq_days) == 1:
        d0 = uniq_days[0]
        return [(d0, txt) for txt in sorted(by_day[d0])]

    seen_earlier: set[str] = set()
    out: list[tuple[float, str]] = []
    min_blk = max(2, int(min_block_segments))
    min_ch = max(40, int(min_single_segment_chars))
    for d_pos, day_f in enumerate(uniq_days):
        day_texts = sorted(by_day[day_f])
        day_keys: set[str] = set()
        if d_pos == 0:
            for raw_t in day_texts:
                for _, nk in _split_doc_segments(raw_t, strip_markdown=strip_markdown):
                    day_keys.add(nk)
                out.append((day_f, raw_t))
            seen_earlier.update(day_keys)
            continue

        day_out: list[str] = []
        for raw_t in day_texts:
            segs = _split_doc_segments(raw_t, strip_markdown=strip_markdown)
            for _, nk in segs:
                day_keys.add(nk)
            if not segs:
                continue
            m_s = len(segs)
            is_match = [nk in seen_earlier for _, nk in segs]
            drop = [False] * m_s
            idx = 0
            while idx < m_s:
                if not is_match[idx]:
                    idx += 1
                    continue
                end = idx + 1
                while end < m_s and is_match[end]:
                    end += 1
                run_len = end - idx
                max_seg_len = max(len(segs[k][1]) for k in range(idx, end))
                if run_len >= min_blk or max_seg_len >= min_ch:
                    for k in range(idx, end):
                        drop[k] = True
                idx = end
            kept = [segs[k][0] for k in range(m_s) if not drop[k]]
            if any(drop):
                # Pure copy-forward interim notes on later days (kept == []) are omitted
                # cleanly rather than restoring phantom Visit-1 copies (HG9-LD4 / #823).
                if kept:
                    day_out.append("\n".join(kept))
            else:
                day_out.append(raw_t)
        seen_earlier.update(day_keys)
        for txt in sorted(day_out):
            out.append((day_f, txt))
    return out


def resolve_offline_encoder(
    model_name_or_path: str | Path | None = None,
    pooling: str = "auto",
) -> tuple[str, str]:
    """Resolve an offline encoder preset, local directory, or cached HF ID + pooling mode."""
    if model_name_or_path is None:
        resolved_id = DEFAULT_CLINICAL_ENCODER_PATH
        default_pool = "mean"
    else:
        raw = str(model_name_or_path).strip()
        key = raw.lower()
        if key in OFFLINE_ENCODER_PRESETS:
            spec = OFFLINE_ENCODER_PRESETS[key]
            resolved_id = spec["model_id"]
            default_pool = spec["pooling"]
        else:
            resolved_id = raw
            default_pool = "mean"

    if pooling == "auto":
        resolved_pool = default_pool
    elif pooling in ("mean", "max", "mean_max", "cls", "last"):
        resolved_pool = pooling
    else:
        raise ValueError(
            f"Unsupported pooling={pooling!r}; expected 'auto', 'mean', 'max', 'mean_max', 'cls', or 'last'"
        )
    return resolved_id, resolved_pool


def _chunk_token_ids(
    token_ids: Sequence[int],
    *,
    inner_len: int,
    strategy: str,
    max_chunks: int,
    chunk_overlap: int = 0,
) -> list[list[int]]:
    """Split token IDs into bounded chunks so long clinical notes retain late sections."""
    n = len(token_ids)
    if n <= inner_len:
        return [list(token_ids)]
    if strategy == "head":
        return [list(token_ids[:inner_len])]
    if strategy == "head_tail":
        return [list(token_ids[:inner_len]), list(token_ids[-inner_len:])]
    if strategy == "sliding":
        cap = max(2, int(max_chunks))
        ov = max(0, min(int(chunk_overlap), inner_len - 1))
        if ov > 0:
            stride = max(1, inner_len - ov)
            n_chunks = min(cap, max(2, 1 + math.ceil((n - inner_len) / float(stride))))
        else:
            n_chunks = min(cap, max(2, math.ceil(n / float(inner_len))))
        if n_chunks == 2:
            return [list(token_ids[:inner_len]), list(token_ids[-inner_len:])]
        span = n - inner_len
        starts = [int(round(k * span / float(n_chunks - 1))) for k in range(n_chunks)]
        return [list(token_ids[s : s + inner_len]) for s in starts]
    raise ValueError(f"Unsupported chunk_strategy={strategy!r}; expected 'sliding', 'head_tail', or 'head'")


def _rowwise_project(Xc: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Bit-for-bit row-independent dense projection (zero DGEMM-vs-DGEMV batch drift)."""
    n = int(Xc.shape[0])
    k = int(proj.shape[1])
    if n == 0 or k == 0:
        return np.zeros((n, k), dtype=np.float64)
    out = np.zeros((n, k), dtype=np.float64)
    for i in range(n):
        out[i] = Xc[i] @ proj
    return out


def _fit_dense_centered_svd(
    X: np.ndarray,
    valid_mask: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic centered SVD strictly on training rows with missing-row mean imputation."""
    n, d = X.shape
    if n == 0 or d == 0 or n_components <= 0:
        return (
            np.zeros(d, dtype=np.float64),
            np.zeros((d, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
        )

    valid_idx = np.where(valid_mask)[0]
    n_valid = int(valid_idx.size)
    if n_valid < 2:
        return (
            np.zeros(d, dtype=np.float64),
            np.zeros((d, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
        )

    mu = np.mean(X[valid_idx], axis=0, dtype=np.float64)
    Xc = np.zeros((n, d), dtype=np.float64)
    Xc[valid_idx] = X[valid_idx] - mu[None, :]

    k_max = min(int(n_components), n_valid - 1, d)
    if k_max <= 0:
        return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)

    Xc_val = Xc[valid_idx]
    if d <= n_valid:
        G = Xc_val.T @ Xc_val
        G = 0.5 * (G + G.T)
        evals, evecs = sp_linalg.eigh(
            G,
            subset_by_index=(d - k_max, d - 1),
            driver="evr",
            check_finite=False,
        )
        order = np.argsort(evals)[::-1]
        order = order[evals[order] > 1e-10]
        if order.size == 0:
            return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
        proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
    else:
        K = Xc_val @ Xc_val.T
        K = 0.5 * (K + K.T)
        evals, U = sp_linalg.eigh(
            K,
            subset_by_index=(n_valid - k_max, n_valid - 1),
            driver="evr",
            check_finite=False,
        )
        order = np.argsort(evals)[::-1]
        order = order[evals[order] > 1e-10]
        if order.size == 0:
            return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
        svals = np.sqrt(evals[order])
        U_k = U[:, order]
        proj = (Xc_val.T @ U_k) / svals[None, :]
        p_norms = np.linalg.norm(proj, axis=0)
        proj = np.divide(proj, np.maximum(p_norms[None, :], 1e-12))
        proj = np.ascontiguousarray(proj, dtype=np.float64)

    # Deterministic eigenvector sign convention (matches featurizer.py)
    for j in range(proj.shape[1]):
        idx = int(np.argmax(np.abs(proj[:, j])))
        if proj[idx, j] < 0.0:
            proj[:, j] *= -1.0

    scores = _rowwise_project(Xc, proj)
    return mu, proj, np.ascontiguousarray(scores, dtype=np.float64)


def _transform_dense_centered_svd(
    X: np.ndarray,
    valid_mask: np.ndarray,
    mu: np.ndarray,
    proj: np.ndarray,
) -> np.ndarray:
    n = int(X.shape[0])
    k = int(proj.shape[1])
    if k == 0 or n == 0:
        return np.zeros((n, k), dtype=np.float64)
    Xc = np.zeros_like(X, dtype=np.float64)
    if np.any(valid_mask):
        Xc[valid_mask] = X[valid_mask] - mu[None, :]
    return np.ascontiguousarray(_rowwise_project(Xc, proj), dtype=np.float64)


def _rms_standardize_fit(
    S: np.ndarray, *, clip_value: float = 10.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Spectrum-preserving block-RMS scaling (matches featurizer.py v2 convention)."""
    n, p = S.shape
    if p == 0 or n == 0:
        return np.zeros((n, p), dtype=np.float64), np.zeros(p, dtype=np.float64), 1.0
    mean = np.mean(S, axis=0, dtype=np.float64)
    std = np.std(S, axis=0, dtype=np.float64)
    rms = float(np.sqrt(np.mean(std * std)))
    if rms <= 1e-12:
        return np.zeros((n, p), dtype=np.float64), mean, 1.0
    Z = np.clip((S - mean[None, :]) / rms, -clip_value, clip_value)
    return np.ascontiguousarray(Z, dtype=np.float64), mean, rms


def _rms_standardize_transform(
    S: np.ndarray, mean: np.ndarray, rms: float, *, clip_value: float = 10.0
) -> np.ndarray:
    if S.shape[1] == 0 or S.shape[0] == 0:
        return np.zeros((S.shape[0], S.shape[1]), dtype=np.float64)
    if rms <= 1e-12:
        return np.zeros((S.shape[0], S.shape[1]), dtype=np.float64)
    return np.ascontiguousarray(
        np.clip((S - mean[None, :]) / rms, -clip_value, clip_value),
        dtype=np.float64,
    )


class _FoldRobustScalarScaler:
    """Fold-local median/IQR + clip + z-score scaler for semantic trajectory scalars."""

    def __init__(self, clip_value: float = 10.0) -> None:
        self.clip_value = float(clip_value)
        self.n_features: int = 0
        self.medians: np.ndarray = np.zeros(0, dtype=np.float64)
        self.loc1: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale1: np.ndarray = np.zeros(0, dtype=np.float64)
        self.loc2: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale2: np.ndarray = np.zeros(0, dtype=np.float64)
        self.keep_mask: np.ndarray = np.zeros(0, dtype=bool)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.n_features = p
        if p == 0 or n == 0:
            self.keep_mask = np.zeros(p, dtype=bool)
            return np.zeros((n, 0), dtype=np.float64)

        is_bad = ~np.isfinite(X)
        medians = np.zeros(p, dtype=np.float64)
        for j in range(p):
            col = X[:, j]
            valid = col[~is_bad[:, j]]
            medians[j] = float(np.median(valid)) if valid.size > 0 else 0.0
        X_imp = np.where(is_bad, medians[None, :], X)

        loc1 = np.zeros(p, dtype=np.float64)
        scale1 = np.ones(p, dtype=np.float64)
        loc2 = np.zeros(p, dtype=np.float64)
        scale2 = np.ones(p, dtype=np.float64)
        keep = np.zeros(p, dtype=bool)
        Z = np.zeros((n, p), dtype=np.float64)
        c = self.clip_value

        for j in range(p):
            col = X_imp[:, j]
            sd = float(np.std(col))
            if sd <= 1e-12:
                continue
            med = float(np.median(col))
            q25, q75 = np.percentile(col, [25.0, 75.0])
            iqr_sd = float(q75 - q25) / _IQR_TO_SD
            sc = iqr_sd if iqr_sd > 1e-8 else sd
            u = np.clip((col - med) / sc, -c, c)
            u_mean = float(np.mean(u))
            u_sd = float(np.std(u))
            if u_sd <= 1e-12:
                continue
            loc1[j] = med
            scale1[j] = sc
            loc2[j] = u_mean
            scale2[j] = u_sd
            keep[j] = True
            Z[:, j] = np.clip((u - u_mean) / u_sd, -c, c)

        self.medians = medians
        self.loc1 = loc1
        self.scale1 = scale1
        self.loc2 = loc2
        self.scale2 = scale2
        self.keep_mask = keep
        return np.ascontiguousarray(Z[:, keep], dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        if p != self.n_features:
            raise ValueError(f"Expected {self.n_features} scalar trajectory features, got {p}")
        if p == 0 or not np.any(self.keep_mask):
            return np.zeros((n, 0), dtype=np.float64)
        is_bad = ~np.isfinite(X)
        X_imp = np.where(is_bad, self.medians[None, :], X)
        c = self.clip_value
        u = np.clip((X_imp - self.loc1[None, :]) / self.scale1[None, :], -c, c)
        Z = np.clip((u - self.loc2[None, :]) / self.scale2[None, :], -c, c)
        return np.ascontiguousarray(Z[:, self.keep_mask], dtype=np.float64)

    def export_fitted_state(self) -> dict[str, Any]:
        return {
            "clip_value": float(self.clip_value),
            "n_features": int(self.n_features),
            "medians": self.medians.copy(),
            "loc1": self.loc1.copy(),
            "scale1": self.scale1.copy(),
            "loc2": self.loc2.copy(),
            "scale2": self.scale2.copy(),
            "keep_mask": self.keep_mask.copy(),
        }

    @classmethod
    def from_fitted_state(cls, state: Mapping[str, Any]) -> _FoldRobustScalarScaler:
        obj = cls(clip_value=float(state["clip_value"]))
        obj.n_features = int(state["n_features"])
        obj.medians = np.ascontiguousarray(state["medians"], dtype=np.float64)
        obj.loc1 = np.ascontiguousarray(state["loc1"], dtype=np.float64)
        obj.scale1 = np.ascontiguousarray(state["scale1"], dtype=np.float64)
        obj.loc2 = np.ascontiguousarray(state["loc2"], dtype=np.float64)
        obj.scale2 = np.ascontiguousarray(state["scale2"], dtype=np.float64)
        obj.keep_mask = np.ascontiguousarray(state["keep_mask"], dtype=bool)
        return obj


@dataclass(frozen=True)
class PatientNeuralBatch:
    """Row-independent per-patient longitudinal neural summaries (ZERO cross-row stats)."""

    mean_embeds: np.ndarray       # shape (n, D), float64
    recency_embeds: np.ndarray    # shape (n, D), float64
    drift_embeds: np.ndarray      # shape (n, D), float64
    traj_scalars: np.ndarray      # shape (n, S), float64
    has_notes: np.ndarray         # shape (n,), bool
    has_multi_notes: np.ndarray   # shape (n,), bool
    has_temporal_span: np.ndarray # shape (n,), bool
    encoder_fingerprint: str = ""
    encode_stats: dict[str, float] = field(default_factory=dict)
    max_embeds: np.ndarray | None = None  # shape (n, D), float64, optional patient-level max pool
    novel_embeds: np.ndarray | None = None  # shape (n, D), float64, optional cross-visit novel-sentence pool
    has_novel: np.ndarray | None = None  # shape (n,), bool
    chunk_late_embeds: np.ndarray | None = None  # shape (n, D), float64, position-aware late-chunk pool
    chunk_intra_drift_embeds: np.ndarray | None = None  # shape (n, D), float64, within-note late-early drift
    has_long_notes: np.ndarray | None = None  # shape (n,), bool

    @property
    def n_samples(self) -> int:
        return int(self.has_notes.shape[0])

    @property
    def embed_dim(self) -> int:
        return int(self.mean_embeds.shape[1])

    def slice_rows(self, idx: np.ndarray | slice) -> PatientNeuralBatch:
        return PatientNeuralBatch(
            mean_embeds=np.ascontiguousarray(self.mean_embeds[idx], dtype=np.float64),
            recency_embeds=np.ascontiguousarray(self.recency_embeds[idx], dtype=np.float64),
            drift_embeds=np.ascontiguousarray(self.drift_embeds[idx], dtype=np.float64),
            traj_scalars=np.ascontiguousarray(self.traj_scalars[idx], dtype=np.float64),
            has_notes=np.ascontiguousarray(self.has_notes[idx], dtype=bool),
            has_multi_notes=np.ascontiguousarray(self.has_multi_notes[idx], dtype=bool),
            has_temporal_span=np.ascontiguousarray(self.has_temporal_span[idx], dtype=bool),
            encoder_fingerprint=self.encoder_fingerprint,
            encode_stats=dict(self.encode_stats),
            max_embeds=(
                np.ascontiguousarray(self.max_embeds[idx], dtype=np.float64)
                if self.max_embeds is not None
                else None
            ),
            novel_embeds=(
                np.ascontiguousarray(self.novel_embeds[idx], dtype=np.float64)
                if self.novel_embeds is not None
                else None
            ),
            has_novel=(
                np.ascontiguousarray(self.has_novel[idx], dtype=bool)
                if self.has_novel is not None
                else None
            ),
            chunk_late_embeds=(
                np.ascontiguousarray(self.chunk_late_embeds[idx], dtype=np.float64)
                if self.chunk_late_embeds is not None
                else None
            ),
            chunk_intra_drift_embeds=(
                np.ascontiguousarray(self.chunk_intra_drift_embeds[idx], dtype=np.float64)
                if self.chunk_intra_drift_embeds is not None
                else None
            ),
            has_long_notes=(
                np.ascontiguousarray(self.has_long_notes[idx], dtype=bool)
                if self.has_long_notes is not None
                else None
            ),
        )


@dataclass(frozen=True)
class NeuralStudyCache:
    """Row-independent neural embedding cache for one FactualStudy (ZERO cross-row stats)."""

    study_id: str
    n_ctx: int
    n_q: int
    encoder_fingerprint: str
    recency_tau_days: float
    ctx_embeds: PatientNeuralBatch | None
    q_embeds: PatientNeuralBatch | None
    _histories_ctx_ref: Any
    _histories_q_ref: Any
    encode_stats: dict[str, float] = field(default_factory=dict)

    def matches(self, study: Any, *, encoder_fingerprint: str, recency_tau_days: float) -> bool:
        return (
            self.study_id == study.study_id
            and self.n_ctx == study.n_ctx
            and self.n_q == study.n_q
            and self.encoder_fingerprint == encoder_fingerprint
            and self.recency_tau_days == recency_tau_days
            and self._histories_ctx_ref is study.histories_ctx
            and self._histories_q_ref is study.histories_q
        )


def merge_block_features(
    base: BlockFeatures,
    extra: BlockFeatures,
    *,
    insert_after: str | None = "text_numeric",
) -> BlockFeatures:
    """Attach neural (or other) blocks cleanly onto an existing ``BlockFeatures`` container."""
    if base.n_samples != extra.n_samples:
        raise ValueError(
            f"Row count mismatch merging BlockFeatures: base={base.n_samples}, extra={extra.n_samples}"
        )
    new_blocks = {b: base.blocks[b] for b in base.block_order}
    new_names = {b: list(base.feature_names[b]) for b in base.block_order}

    extra_new_order: list[str] = []
    for b in extra.block_order:
        new_blocks[b] = extra.blocks[b]
        new_names[b] = list(extra.feature_names[b])
        if b not in base.block_order:
            extra_new_order.append(b)

    if insert_after is not None and insert_after in base.block_order:
        pos = base.block_order.index(insert_after) + 1
        merged_order = (
            base.block_order[:pos] + tuple(extra_new_order) + base.block_order[pos:]
        )
    else:
        merged_order = base.block_order + tuple(extra_new_order)

    merged_meta = dict(base.metadata)
    merged_meta.update(extra.metadata)
    return BlockFeatures(
        blocks=new_blocks,
        feature_names=new_names,
        block_order=merged_order,
        metadata=merged_meta,
    )


class FrozenClinicalNoteEmbedder:
    """Frozen offline clinical note embedder + strictly fold-local longitudinal compressor.

    Two-stage separation guarantees zero leakage:
    1. **Row-independent encoding & per-patient longitudinal aggregation**
       (``encode_texts``, ``embed_histories``, ``prepare_cache``):
       Pure deterministic function of each note's text and pre-index timestamps
       (``day <= 0``), accelerated by SHA-256 content-hash caching and long-note
       sliding-window / head-tail chunk pooling.
    2. **Strictly fold-local compression**
       (``fit``, ``transform``, ``fit_transform``, ``fit_transform_study``,
       ``fit_transform_fold``, ``fit_transform_fold_with_query``):
       Fits centering, deterministic centered SVD, spectrum-preserving block-RMS
       scaling, and trajectory scalar robust standardization STRICTLY on training
       rows, emitting compact ``BlockFeatures`` with ``neural_semantic_svd`` and
       ``neural_drift_svd`` (block names configurable).
    """

    def __init__(
        self,
        *,
        model_name_or_path: str | Path | None = None,
        pooling: Literal["auto", "mean", "max", "mean_max", "cls", "last"] = "auto",
        chunk_pooling: Literal["mean", "max", "mean_max"] = "mean",
        patient_pooling: Literal["mean", "max", "mean_max"] = "mean",
        device: str = "auto",
        precision: Literal["auto", "fp16", "bf16", "fp32"] = "auto",
        batch_size: int = 32,
        max_length: int = 256,
        chunk_strategy: Literal["sliding", "head_tail", "head"] = "sliding",
        max_chunks_per_note: int = 4,
        chunk_overlap: int = 0,
        strip_markdown: bool = True,
        recency_tau_days: float = 60.0,
        semantic_mean_dim: int = 32,
        semantic_max_dim: int = 24,
        semantic_recency_dim: int = 16,
        drift_svd_dim: int = 16,
        novel_svd_dim: int = 0,
        enable_positional_chunk_pooling: bool = False,
        use_copy_forward_dedup: bool = False,
        semantic_chunk_late_dim: int = 16,
        drift_chunk_intra_dim: int = 12,
        clip_value: float = 10.0,
        semantic_block_name: str = DEFAULT_SEMANTIC_BLOCK_NAME,
        drift_block_name: str = DEFAULT_DRIFT_BLOCK_NAME,
        use_global_cache: bool = True,
        release_model_after_encode: bool = True,
        encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        encode_fn_id: str | None = None,
    ) -> None:
        resolved_model, resolved_pool = resolve_offline_encoder(model_name_or_path, pooling)
        if chunk_pooling not in ("mean", "max", "mean_max"):
            raise ValueError(f"Unsupported chunk_pooling={chunk_pooling!r}")
        if patient_pooling not in ("mean", "max", "mean_max"):
            raise ValueError(f"Unsupported patient_pooling={patient_pooling!r}")
        self.model_name_or_path = resolved_model
        self.pooling = resolved_pool
        self.chunk_pooling = str(chunk_pooling)
        self.patient_pooling = str(patient_pooling)
        self.device = str(device)
        self.precision = str(precision)
        if self.precision not in ("auto", "fp16", "bf16", "fp32"):
            raise ValueError(f"Unsupported precision={precision!r}")
        self.batch_size = max(1, min(int(batch_size), _MAX_SAFE_CUDA_BATCH_SIZE))
        self.max_length = max(16, min(int(max_length), _MAX_SAFE_SEQ_LENGTH))
        if chunk_strategy not in ("sliding", "head_tail", "head"):
            raise ValueError(f"Unsupported chunk_strategy={chunk_strategy!r}")
        self.chunk_strategy = str(chunk_strategy)
        self.max_chunks_per_note = max(1, int(max_chunks_per_note))
        self.chunk_overlap = max(0, int(chunk_overlap))
        self.strip_markdown = bool(strip_markdown)
        self.recency_tau_days = max(1.0, float(recency_tau_days))
        self.semantic_mean_dim = max(0, int(semantic_mean_dim))
        self.semantic_max_dim = max(0, int(semantic_max_dim))
        self.semantic_recency_dim = max(0, int(semantic_recency_dim))
        self.drift_svd_dim = max(0, int(drift_svd_dim))
        self.novel_svd_dim = max(0, int(novel_svd_dim))
        self.enable_positional_chunk_pooling = bool(enable_positional_chunk_pooling)
        self.use_copy_forward_dedup = bool(use_copy_forward_dedup)
        self.semantic_chunk_late_dim = max(0, int(semantic_chunk_late_dim))
        self.drift_chunk_intra_dim = max(0, int(drift_chunk_intra_dim))
        self.clip_value = float(clip_value)
        self.semantic_block_name = str(semantic_block_name)
        self.drift_block_name = str(drift_block_name)
        self.use_global_cache = bool(use_global_cache)
        self.release_model_after_encode = bool(release_model_after_encode)
        self._encode_fn = encode_fn
        self._encode_fn_id = encode_fn_id or (
            f"custom:{id(encode_fn)}" if encode_fn is not None else None
        )

        # Instance-local cache used when use_global_cache=False (or shared across clone()?)
        self._local_cache: dict[str, tuple[np.ndarray, float]] = {}
        self._local_pos_cache: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]] = {}
        self._last_encode_stats: dict[str, float] = {}
        self._last_peak_vram_gib: float = 0.0

        # Fold-local fitted state (initialized strictly in fit())
        self._fitted: bool = False
        self._active: bool = False
        self._has_temporal: bool = False
        self._has_multi: bool = False
        self._embed_dim: int = 0

        self._mean_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._mean_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._mean_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._mean_s_rms: float = 1.0

        self._max_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._max_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._max_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._max_s_rms: float = 1.0

        self._rec_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._rec_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._rec_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._rec_s_rms: float = 1.0

        self._drift_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._drift_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._drift_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._drift_s_rms: float = 1.0

        self._has_novel: bool = False
        self._novel_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._novel_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._novel_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._novel_s_rms: float = 1.0

        self._has_long_notes: bool = False
        self._chunk_late_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._chunk_late_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._chunk_late_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._chunk_late_s_rms: float = 1.0

        self._chunk_intra_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._chunk_intra_proj: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._chunk_intra_s_mu: np.ndarray = np.zeros(0, dtype=np.float64)
        self._chunk_intra_s_rms: float = 1.0

        self._traj_scaler: _FoldRobustScalarScaler = _FoldRobustScalarScaler(clip_value=self.clip_value)
        self._sem_feat_names: list[str] = []
        self._drift_feat_names: list[str] = []

    @property
    def block_order(self) -> tuple[str, str]:
        return (self.semantic_block_name, self.drift_block_name)

    @property
    def last_peak_vram_gib(self) -> float:
        return self._last_peak_vram_gib

    @property
    def last_encode_stats(self) -> dict[str, float]:
        return dict(self._last_encode_stats)

    @property
    def encoder_fingerprint(self) -> str:
        pool_suffix = ""
        if self.chunk_pooling != "mean" or self.patient_pooling != "mean":
            pool_suffix += f"|cp={self.chunk_pooling}|pp={self.patient_pooling}"
        if self.chunk_overlap > 0:
            pool_suffix += f"|ov={self.chunk_overlap}"
        if self.enable_positional_chunk_pooling:
            pool_suffix += "|pos=v1"
        if self.use_copy_forward_dedup:
            pool_suffix += "|cf=v1"
        if self._encode_fn is not None:
            return (
                f"fn={self._encode_fn_id}|md={int(self.strip_markdown)}{pool_suffix}"
            )
        return (
            f"model={self.model_name_or_path}|pool={self.pooling}"
            f"|len={self.max_length}|ch={self.chunk_strategy}:{self.max_chunks_per_note}"
            f"|md={int(self.strip_markdown)}|prec={self.precision}{pool_suffix}"
        )

    def clone(self) -> FrozenClinicalNoteEmbedder:
        """Create a fresh unfitted compressor sharing the same frozen encoder config & cache."""
        other = FrozenClinicalNoteEmbedder(
            model_name_or_path=self.model_name_or_path,
            pooling=self.pooling,  # type: ignore[arg-type]
            chunk_pooling=self.chunk_pooling,  # type: ignore[arg-type]
            patient_pooling=self.patient_pooling,  # type: ignore[arg-type]
            device=self.device,
            precision=self.precision,  # type: ignore[arg-type]
            batch_size=self.batch_size,
            max_length=self.max_length,
            chunk_strategy=self.chunk_strategy,  # type: ignore[arg-type]
            max_chunks_per_note=self.max_chunks_per_note,
            chunk_overlap=self.chunk_overlap,
            strip_markdown=self.strip_markdown,
            recency_tau_days=self.recency_tau_days,
            semantic_mean_dim=self.semantic_mean_dim,
            semantic_max_dim=self.semantic_max_dim,
            semantic_recency_dim=self.semantic_recency_dim,
            drift_svd_dim=self.drift_svd_dim,
            novel_svd_dim=self.novel_svd_dim,
            enable_positional_chunk_pooling=self.enable_positional_chunk_pooling,
            use_copy_forward_dedup=self.use_copy_forward_dedup,
            semantic_chunk_late_dim=self.semantic_chunk_late_dim,
            drift_chunk_intra_dim=self.drift_chunk_intra_dim,
            clip_value=self.clip_value,
            semantic_block_name=self.semantic_block_name,
            drift_block_name=self.drift_block_name,
            use_global_cache=self.use_global_cache,
            release_model_after_encode=self.release_model_after_encode,
            encode_fn=self._encode_fn,
            encode_fn_id=self._encode_fn_id,
        )
        if not self.use_global_cache:
            # Share pure per-note content cache (zero cross-row statistics) across fold clones
            other._local_cache = self._local_cache
            other._local_pos_cache = self._local_pos_cache
        return other

    # ------------------------------------------------------------------
    # Stage 1: Row-independent deterministic note encoding & caching
    # ------------------------------------------------------------------

    def _canonicalize_and_hash(self, text: str, *, cache_domain: str = "raw") -> tuple[str, str]:
        canon = _clean_markdown_text(text) if self.strip_markdown else str(text)
        dom_tag = "" if cache_domain == "raw" else f"|dom={cache_domain}"
        payload = f"{self.encoder_fingerprint}{dom_tag}\x00{canon}".encode("utf-8", errors="replace")
        return canon, hashlib.sha256(payload).hexdigest()

    def _cache_get(self, key: str) -> tuple[np.ndarray, float] | None:
        global _GLOBAL_CACHE_HITS
        if self.use_global_cache:
            with _GLOBAL_CACHE_LOCK:
                val = _GLOBAL_NOTE_CACHE.get(key)
                if val is not None:
                    _GLOBAL_NOTE_CACHE.move_to_end(key)
                    _GLOBAL_CACHE_HITS += 1
                    return val
            return None
        return self._local_cache.get(key)

    def _cache_put_many(self, items: Sequence[tuple[str, np.ndarray, float]]) -> None:
        global _GLOBAL_CACHE_MISSES
        if not items:
            return
        if self.use_global_cache:
            with _GLOBAL_CACHE_LOCK:
                for key, emb_f32, norm_f in items:
                    _GLOBAL_NOTE_CACHE[key] = (emb_f32, float(norm_f))
                    _GLOBAL_NOTE_CACHE.move_to_end(key)
                    _GLOBAL_CACHE_MISSES += 1
                while len(_GLOBAL_NOTE_CACHE) > _MAX_GLOBAL_CACHE_ENTRIES:
                    _GLOBAL_NOTE_CACHE.popitem(last=False)
        else:
            for key, emb_f32, norm_f in items:
                self._local_cache[key] = (emb_f32, float(norm_f))

    def _pos_cache_get(
        self, key: str
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, bool] | None:
        global _GLOBAL_CACHE_HITS
        if self.use_global_cache:
            with _GLOBAL_CACHE_LOCK:
                val = _GLOBAL_POS_CACHE.get(key)
                if val is not None:
                    _GLOBAL_POS_CACHE.move_to_end(key)
                    _GLOBAL_CACHE_HITS += 1
                    return val
            return None
        return self._local_pos_cache.get(key)

    def _pos_cache_put_many(
        self, items: Sequence[tuple[str, np.ndarray, float, np.ndarray, np.ndarray, bool]]
    ) -> None:
        global _GLOBAL_CACHE_MISSES
        if not items:
            return
        if self.use_global_cache:
            with _GLOBAL_CACHE_LOCK:
                for key, emb_f32, norm_f, late_f32, intra_f32, is_long in items:
                    _GLOBAL_POS_CACHE[key] = (emb_f32, float(norm_f), late_f32, intra_f32, bool(is_long))
                    _GLOBAL_POS_CACHE.move_to_end(key)
                    _GLOBAL_CACHE_MISSES += 1
                while len(_GLOBAL_POS_CACHE) > _MAX_GLOBAL_CACHE_ENTRIES:
                    _GLOBAL_POS_CACHE.popitem(last=False)
        else:
            for key, emb_f32, norm_f, late_f32, intra_f32, is_long in items:
                self._local_pos_cache[key] = (emb_f32, float(norm_f), late_f32, intra_f32, bool(is_long))

    def _resolve_torch_device_and_dtype(self, torch_mod: Any) -> tuple[Any, Any, bool]:
        has_cuda = bool(torch_mod.cuda.is_available())
        req = self.device.strip().lower()
        if req == "cpu":
            use_cuda = False
            dev = torch_mod.device("cpu")
        elif req == "auto":
            use_cuda = has_cuda
            dev = torch_mod.device("cuda:0" if has_cuda else "cpu")
        elif req.startswith("cuda"):
            if has_cuda:
                use_cuda = True
                dev = torch_mod.device(req)
            else:
                # Graceful automatic fallback to CPU when CUDA is unavailable
                use_cuda = False
                dev = torch_mod.device("cpu")
        else:
            raise ValueError(f"Unsupported device={self.device!r}; expected 'auto', 'cpu', or 'cuda[:idx]'")

        if not use_cuda:
            return dev, torch_mod.float32, False

        if self.precision == "fp32":
            return dev, torch_mod.float32, True
        if self.precision == "bf16":
            dt = torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16
            return dev, dt, True
        # "auto" or "fp16": fp16 gives 10-bit mantissa (~16x tighter batch determinism than bf16)
        # while keeping peak VRAM minimal (<0.25 GiB for TinyOncBERT).
        return dev, torch_mod.float16, True

    def _encode_missing_with_transformer(
        self,
        missing_texts: list[str],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Encode unique cache-miss texts offline on GPU 1 (or CPU fallback) with strict VRAM cleanup."""
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(1)
        dev, amp_dtype, use_cuda = self._resolve_torch_device_and_dtype(torch)

        t_load0 = time.perf_counter()
        cache_mkey = (str(self.model_name_or_path), str(dev), str(amp_dtype))
        cached_mt = None
        if not self.release_model_after_encode:
            with _GLOBAL_CACHE_LOCK:
                cached_mt = _HF_FROZEN_MODEL_CACHE.get(cache_mkey)
        if cached_mt is not None:
            tok, model = cached_mt
            if use_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                model.to(dev)
        else:
            tok = AutoTokenizer.from_pretrained(self.model_name_or_path, local_files_only=True)
            load_kwargs: dict[str, Any] = {"local_files_only": True}
            if use_cuda and amp_dtype != torch.float32:
                load_kwargs["dtype"] = amp_dtype
            try:
                model = AutoModel.from_pretrained(self.model_name_or_path, **load_kwargs)
            except TypeError:
                if "dtype" in load_kwargs:
                    load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                model = AutoModel.from_pretrained(self.model_name_or_path, **load_kwargs)
            model.eval()

            if use_cuda:
                torch.cuda.init()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            model.to(dev)
            if not self.release_model_after_encode:
                with _GLOBAL_CACHE_LOCK:
                    _HF_FROZEN_MODEL_CACHE[cache_mkey] = (tok, model)
        t_load = time.perf_counter() - t_load0

        max_pos = int(getattr(model.config, "max_position_embeddings", 512) or 512)
        eff_max_len = min(self.max_length, max_pos)
        cls_id = tok.cls_token_id
        sep_id = tok.sep_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        n_special = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
        inner_len = max(8, eff_max_len - n_special)

        t_tok0 = time.perf_counter()
        # Tokenize without truncation to build deterministic sliding/head-tail chunks.
        # Temporarily raise model_max_length to suppress noisy HF sequence-length warnings.
        prev_max_len = getattr(tok, "model_max_length", 512)
        try:
            tok.model_max_length = 10**9
            raw_ids_list = tok(
                missing_texts,
                add_special_tokens=False,
                truncation=False,
                padding=False,
            )["input_ids"]
        finally:
            tok.model_max_length = prev_max_len

        chunk_seqs: list[list[int]] = []
        chunk_note_idx: list[int] = []
        chunk_weights: list[float] = []
        chunk_buckets: list[int] = []

        for ni, ids in enumerate(raw_ids_list):
            chunks = _chunk_token_ids(
                ids,
                inner_len=inner_len,
                strategy=self.chunk_strategy,
                max_chunks=self.max_chunks_per_note,
                chunk_overlap=self.chunk_overlap,
            )
            for ch in chunks:
                seq = (
                    ([] if cls_id is None else [int(cls_id)])
                    + ch
                    + ([] if sep_id is None else [int(sep_id)])
                )
                sl = len(seq)
                # Fixed 32-token bucket length: tight padding + batch-neighbor isolation
                b_len = min(eff_max_len, max(_BUCKET_STEP, ((sl + _BUCKET_STEP - 1) // _BUCKET_STEP) * _BUCKET_STEP))
                chunk_seqs.append(seq)
                chunk_note_idx.append(ni)
                chunk_weights.append(float(max(len(ch), 1)))
                chunk_buckets.append(b_len)
        t_tok = time.perf_counter() - t_tok0

        n_chunks = len(chunk_seqs)
        hidden = int(getattr(model.config, "hidden_size", 0))
        if hidden <= 0:
            raise RuntimeError(f"Could not determine hidden_size for model {self.model_name_or_path!r}")

        # Bit-exact chunk-level deduplication BEFORE transformer forward pass:
        # identical (bucket_len, token_ids) chunks (e.g. cascading copy-forward blocks & shared
        # boilerplate shells across 6-9-note charts) are encoded ONCE and scattered identically.
        uniq_chunk_seqs: list[list[int]] = []
        uniq_chunk_buckets: list[int] = []
        chunk_to_uniq: list[int] = []
        chunk_key_to_uid: dict[tuple[int, tuple[int, ...]], int] = {}
        for ci in range(n_chunks):
            ckey = (chunk_buckets[ci], tuple(chunk_seqs[ci]))
            uid_c = chunk_key_to_uid.get(ckey)
            if uid_c is None:
                uid_c = len(uniq_chunk_seqs)
                chunk_key_to_uid[ckey] = uid_c
                uniq_chunk_seqs.append(chunk_seqs[ci])
                uniq_chunk_buckets.append(chunk_buckets[ci])
            chunk_to_uniq.append(uid_c)

        # Group unique chunks strictly by (bucket_len, canonical_sorted_order) for deterministic batching
        bucket_groups: dict[int, list[int]] = {}
        for uci, b_len in enumerate(uniq_chunk_buckets):
            bucket_groups.setdefault(b_len, []).append(uci)

        chunk_dim = hidden * 2 if self.pooling == "mean_max" else hidden
        uniq_chunk_embs = np.zeros((len(uniq_chunk_seqs), chunk_dim), dtype=np.float32)
        uniq_chunk_norms = np.zeros(len(uniq_chunk_seqs), dtype=np.float32)

        bs_cap = self.batch_size
        t_enc0 = time.perf_counter()
        try:
            with torch.inference_mode():
                for b_len in sorted(bucket_groups.keys()):
                    group = bucket_groups[b_len]
                    for start in range(0, len(group), bs_cap):
                        idxs = group[start : start + bs_cap]
                        bs = len(idxs)
                        inp_np = np.full((bs, b_len), pad_id, dtype=np.int64)
                        mask_np = np.zeros((bs, b_len), dtype=np.int64)
                        content_np = np.zeros((bs, b_len), dtype=bool)
                        for r, uci in enumerate(idxs):
                            s = uniq_chunk_seqs[uci]
                            sl = len(s)
                            inp_np[r, :sl] = s
                            mask_np[r, :sl] = 1
                            c_start = 1 if (cls_id is not None and sl > 1) else 0
                            c_end = (sl - 1) if (sep_id is not None and sl > c_start + 1) else sl
                            if c_end > c_start:
                                content_np[r, c_start:c_end] = True
                            else:
                                content_np[r, :sl] = True
                        inp_t = torch.from_numpy(inp_np).to(dev, non_blocking=False)
                        mask_t = torch.from_numpy(mask_np).to(dev, non_blocking=False)

                        if use_cuda and amp_dtype != torch.float32:
                            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                                out = model(input_ids=inp_t, attention_mask=mask_t).last_hidden_state
                        else:
                            out = model(input_ids=inp_t, attention_mask=mask_t).last_hidden_state

                        if self.pooling == "mean":
                            m_f = mask_t.unsqueeze(-1).to(out.dtype)
                            pooled = (out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1e-6)
                            pooled_f = pooled.float()
                            norms = torch.linalg.vector_norm(pooled_f, dim=-1).clamp_min(1e-12)
                            unit = (pooled_f / norms.unsqueeze(-1)).cpu().numpy()
                        elif self.pooling == "max":
                            cm_t = torch.from_numpy(content_np).to(dev, non_blocking=False)
                            out_f = out.float().masked_fill(~cm_t.unsqueeze(-1), -1e9)
                            pooled_f = out_f.max(dim=1).values
                            norms = torch.linalg.vector_norm(pooled_f, dim=-1).clamp_min(1e-12)
                            unit = (pooled_f / norms.unsqueeze(-1)).cpu().numpy()
                            del cm_t, out_f
                        elif self.pooling == "mean_max":
                            m_f = mask_t.unsqueeze(-1).to(out.dtype)
                            mean_p = ((out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1e-6)).float()
                            mean_n = torch.linalg.vector_norm(mean_p, dim=-1).clamp_min(1e-12)
                            mean_u = mean_p / mean_n.unsqueeze(-1)
                            cm_t = torch.from_numpy(content_np).to(dev, non_blocking=False)
                            out_f = out.float().masked_fill(~cm_t.unsqueeze(-1), -1e9)
                            max_p = out_f.max(dim=1).values
                            max_n = torch.linalg.vector_norm(max_p, dim=-1).clamp_min(1e-12)
                            max_u = max_p / max_n.unsqueeze(-1)
                            pooled_f = torch.cat([mean_u, max_u], dim=-1)
                            norms = 0.5 * (mean_n + max_n)
                            cat_n = torch.linalg.vector_norm(pooled_f, dim=-1).clamp_min(1e-12)
                            unit = (pooled_f / cat_n.unsqueeze(-1)).cpu().numpy()
                            del cm_t, out_f, mean_p, mean_n, mean_u, max_p, max_n, max_u, cat_n
                        elif self.pooling == "cls":
                            pooled_f = out[:, 0].float()
                            norms = torch.linalg.vector_norm(pooled_f, dim=-1).clamp_min(1e-12)
                            unit = (pooled_f / norms.unsqueeze(-1)).cpu().numpy()
                        elif self.pooling == "last":
                            seq_l = mask_t.sum(dim=1).clamp_min(1) - 1
                            b_idx = torch.arange(bs, device=dev)
                            pooled_f = out[b_idx, seq_l].float()
                            norms = torch.linalg.vector_norm(pooled_f, dim=-1).clamp_min(1e-12)
                            unit = (pooled_f / norms.unsqueeze(-1)).cpu().numpy()
                        else:  # pragma: no cover
                            raise ValueError(f"Unknown pooling {self.pooling!r}")

                        norms_np = norms.cpu().numpy()
                        for r, uci in enumerate(idxs):
                            uniq_chunk_embs[uci] = unit[r]
                            uniq_chunk_norms[uci] = norms_np[r]

                        del inp_t, mask_t, out, pooled_f, norms

            chunk_embs = uniq_chunk_embs[np.asarray(chunk_to_uniq, dtype=np.int64)]
            chunk_norms = uniq_chunk_norms[np.asarray(chunk_to_uniq, dtype=np.int64)]

            if use_cuda:
                torch.cuda.synchronize(dev)
            t_enc = time.perf_counter() - t_enc0
            peak_alloc = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if use_cuda else 0.0
            peak_res = float(torch.cuda.max_memory_reserved(dev)) / (1024.0**3) if use_cuda else 0.0
        finally:
            if self.release_model_after_encode:
                del model, tok
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
            elif use_cuda:
                model.to("cpu")
                torch.cuda.empty_cache()

        # Chunk pooling back to per-note unit embeddings + zero-extra-pass positional pools
        n_notes = len(missing_texts)
        note_mean, note_max, note_norms, note_late, note_intra, note_is_long = (
            self._pool_ordered_chunks(
                n_notes=n_notes,
                chunk_dim=chunk_dim,
                chunk_embs=chunk_embs,
                chunk_norms=chunk_norms,
                chunk_note_idx=chunk_note_idx,
                chunk_weights=chunk_weights,
            )
        )

        if self.chunk_pooling == "mean":
            note_embs = note_mean
        elif self.chunk_pooling == "max":
            note_embs = note_max
        else:  # "mean_max"
            note_embs = np.hstack([note_mean, note_max])
            note_embs = np.divide(note_embs, np.maximum(np.linalg.norm(note_embs, axis=1, keepdims=True), 1e-12))

        stats = {
            "n_encoded": float(n_notes),
            "n_chunks": float(n_chunks),
            "chunks_per_note": float(n_chunks) / max(float(n_notes), 1.0),
            "t_load_s": float(t_load),
            "t_tok_s": float(t_tok),
            "t_encode_s": float(t_enc),
            "peak_alloc_gib": float(peak_alloc),
            "peak_reserved_gib": float(peak_res),
            "used_cuda": 1.0 if use_cuda else 0.0,
        }
        return (
            note_embs.astype(np.float32),
            note_norms.astype(np.float64),
            note_late.astype(np.float32),
            note_intra.astype(np.float32),
            note_is_long,
            stats,
        )

    def _pool_ordered_chunks(
        self,
        *,
        n_notes: int,
        chunk_dim: int,
        chunk_embs: np.ndarray,
        chunk_norms: np.ndarray,
        chunk_note_idx: Sequence[int],
        chunk_weights: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pool ordered chunks per note into (mean, max, norms, late_pos, intra_drift, is_long)."""
        note_chunks: list[list[int]] = [[] for _ in range(n_notes)]
        for ci, ni in enumerate(chunk_note_idx):
            note_chunks[int(ni)].append(ci)

        note_mean = np.zeros((n_notes, chunk_dim), dtype=np.float64)
        note_max = np.zeros((n_notes, chunk_dim), dtype=np.float64)
        note_norms = np.zeros(n_notes, dtype=np.float64)
        d_out = chunk_dim * 2 if self.chunk_pooling == "mean_max" else chunk_dim
        note_late = np.zeros((n_notes, d_out), dtype=np.float64)
        note_intra = np.zeros((n_notes, d_out), dtype=np.float64)
        note_is_long = np.zeros(n_notes, dtype=bool)

        for ni in range(n_notes):
            c_list = note_chunks[ni]
            m = len(c_list)
            if m == 0:
                continue
            E_c = np.asarray(chunk_embs[c_list], dtype=np.float64)  # (m, chunk_dim)
            w_c = np.asarray([chunk_weights[ci] for ci in c_list], dtype=np.float64)
            n_c = np.asarray([chunk_norms[ci] for ci in c_list], dtype=np.float64)
            w_sum = max(float(np.sum(w_c)), 1e-12)
            mn = np.sum(E_c * w_c[:, None], axis=0) / w_sum
            mn_n = float(np.linalg.norm(mn))
            if mn_n > 1e-12:
                mn = mn / mn_n
            mx = np.max(E_c, axis=0)
            mx_n = float(np.linalg.norm(mx))
            if mx_n > 1e-12:
                mx = mx / mx_n
            note_mean[ni] = mn
            note_max[ni] = mx
            note_norms[ni] = float(np.sum(w_c * n_c)) / w_sum

            if m == 1:
                if self.chunk_pooling == "mean_max":
                    cat = np.concatenate([mn, mx])
                    cn = float(np.linalg.norm(cat))
                    note_late[ni] = cat / max(cn, 1e-12)
                else:
                    note_late[ni] = mn if self.chunk_pooling == "mean" else mx
                continue

            note_is_long[ni] = True
            # Strict midpoint split m_half = m // 2 into early=[0, m_half) vs late=[m_half, m)
            # (zero tail-footer upweighting: handles randomized interior updates at 55-88% + trailing footer!)
            m_half = max(1, m // 2)
            E_early = E_c[:m_half]
            E_late = E_c[m_half:]
            w_e = w_c[:m_half]
            w_l = w_c[m_half:]

            e_hm = np.sum(E_early * w_e[:, None], axis=0) / max(float(np.sum(w_e)), 1e-12)
            e_hm = e_hm / max(float(np.linalg.norm(e_hm)), 1e-12)
            l_hm = np.sum(E_late * w_l[:, None], axis=0) / max(float(np.sum(w_l)), 1e-12)
            l_hm = l_hm / max(float(np.linalg.norm(l_hm)), 1e-12)

            e_hx = np.max(E_early, axis=0)
            e_hx = e_hx / max(float(np.linalg.norm(e_hx)), 1e-12)
            l_hx = np.max(E_late, axis=0)
            l_hx = l_hx / max(float(np.linalg.norm(l_hx)), 1e-12)

            if self.chunk_pooling == "mean_max":
                cat_l = np.concatenate([l_hm, l_hx])
                note_late[ni] = cat_l / max(float(np.linalg.norm(cat_l)), 1e-12)
                note_intra[ni] = np.concatenate([l_hm - e_hm, l_hx - e_hx])
            else:
                # Sharp late-half max resists trailing neutral boilerplate while isolating late-half truth
                note_late[ni] = l_hx
                note_intra[ni] = 0.5 * (l_hx - e_hx) + 0.5 * (l_hm - e_hm)

        return note_mean, note_max, note_norms, note_late, note_intra, note_is_long

    def _encode_missing_with_custom_fn(
        self, missing_texts: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        assert self._encode_fn is not None
        t0 = time.perf_counter()
        n_notes = len(missing_texts)
        if self.enable_positional_chunk_pooling and self.chunk_strategy != "head":
            # Deterministic word-window chunking for custom encode_fn when notes exceed 180 words
            word_win = max(64, int(round(0.75 * float(self.max_length))))
            word_ov = max(0, min(int(self.chunk_overlap), word_win // 3))
            chunk_texts: list[str] = []
            chunk_note_idx: list[int] = []
            chunk_weights: list[float] = []
            for ni, txt in enumerate(missing_texts):
                words = txt.split()
                if len(words) <= word_win:
                    chunk_texts.append(txt)
                    chunk_note_idx.append(ni)
                    chunk_weights.append(float(max(len(words), 1)))
                else:
                    cap = max(2, int(self.max_chunks_per_note))
                    stride = max(1, word_win - word_ov)
                    n_c = min(cap, max(2, 1 + math.ceil((len(words) - word_win) / float(stride))))
                    span = len(words) - word_win
                    starts = [int(round(k * span / float(n_c - 1))) for k in range(n_c)]
                    for st_w in starts:
                        seg = words[st_w : st_w + word_win]
                        chunk_texts.append(" ".join(seg))
                        chunk_note_idx.append(ni)
                        chunk_weights.append(float(len(seg)))
            raw_c = np.asarray(self._encode_fn(chunk_texts), dtype=np.float64)
            if raw_c.ndim != 2 or raw_c.shape[0] != len(chunk_texts):
                raise ValueError(
                    f"Custom encode_fn returned shape {raw_c.shape}, expected ({len(chunk_texts)}, D)"
                )
            if not np.all(np.isfinite(raw_c)):
                raw_c = np.nan_to_num(raw_c, nan=0.0, posinf=0.0, neginf=0.0)
            c_norms = np.linalg.norm(raw_c, axis=1)
            c_unit = np.divide(raw_c, np.maximum(c_norms[:, None], 1e-12))
            note_mean, note_max, note_norms, note_late, note_intra, note_is_long = (
                self._pool_ordered_chunks(
                    n_notes=n_notes,
                    chunk_dim=int(c_unit.shape[1]),
                    chunk_embs=c_unit.astype(np.float32),
                    chunk_norms=c_norms.astype(np.float32),
                    chunk_note_idx=chunk_note_idx,
                    chunk_weights=chunk_weights,
                )
            )
            if self.chunk_pooling == "mean":
                unit = note_mean
            elif self.chunk_pooling == "max":
                unit = note_max
            else:
                unit = np.hstack([note_mean, note_max])
                unit = np.divide(unit, np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12))
            dt = time.perf_counter() - t0
            stats = {
                "n_encoded": float(n_notes),
                "n_chunks": float(len(chunk_texts)),
                "chunks_per_note": float(len(chunk_texts)) / max(float(n_notes), 1.0),
                "t_load_s": 0.0,
                "t_tok_s": 0.0,
                "t_encode_s": float(dt),
                "peak_alloc_gib": 0.0,
                "peak_reserved_gib": 0.0,
                "used_cuda": 0.0,
            }
            return (
                unit.astype(np.float32),
                note_norms.astype(np.float64),
                note_late.astype(np.float32),
                note_intra.astype(np.float32),
                note_is_long,
                stats,
            )

        raw = np.asarray(self._encode_fn(missing_texts), dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != n_notes:
            raise ValueError(
                f"Custom encode_fn returned shape {raw.shape}, expected ({n_notes}, D)"
            )
        if not np.all(np.isfinite(raw)):
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(raw, axis=1)
        unit = np.divide(raw, np.maximum(norms[:, None], 1e-12))
        dt = time.perf_counter() - t0
        stats = {
            "n_encoded": float(n_notes),
            "n_chunks": float(n_notes),
            "chunks_per_note": 1.0,
            "t_load_s": 0.0,
            "t_tok_s": 0.0,
            "t_encode_s": float(dt),
            "peak_alloc_gib": 0.0,
            "peak_reserved_gib": 0.0,
            "used_cuda": 0.0,
        }
        return (
            unit.astype(np.float32),
            norms.astype(np.float64),
            unit.astype(np.float32),
            np.zeros_like(unit, dtype=np.float32),
            np.zeros(n_notes, dtype=bool),
            stats,
        )

    def _encode_texts_detailed(
        self,
        texts: Sequence[str],
        *,
        cache_domain: str = "raw",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministically encode notes with domain-isolated cache + positional chunk pools."""
        n = len(texts)
        if n == 0:
            d = self._embed_dim if self._embed_dim > 0 else 0
            z = np.zeros((0, d), dtype=np.float64)
            return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), np.zeros(0, dtype=bool)

        keys: list[str] = []
        canon_by_key: dict[str, str] = {}
        cached_map: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]] = {}
        missing_keys: list[str] = []
        seen_missing: set[str] = set()

        for raw_t in texts:
            canon, key = self._canonicalize_and_hash(str(raw_t), cache_domain=cache_domain)
            keys.append(key)
            if key in cached_map or key in seen_missing:
                continue
            hit = self._pos_cache_get(key)
            if hit is not None:
                cached_map[key] = hit
            else:
                seen_missing.add(key)
                canon_by_key[key] = canon
                missing_keys.append(key)

        if missing_keys:
            missing_keys.sort(key=lambda k: (len(canon_by_key[k]), k))
            missing_texts = [canon_by_key[k] for k in missing_keys]
            if self._encode_fn is not None:
                embs_f32, norms_f64, late_f32, intra_f32, is_long_arr, stats = (
                    self._encode_missing_with_custom_fn(missing_texts)
                )
            else:
                embs_f32, norms_f64, late_f32, intra_f32, is_long_arr, stats = (
                    self._encode_missing_with_transformer(missing_texts)
                )
            self._last_encode_stats = stats
            self._last_peak_vram_gib = max(
                self._last_peak_vram_gib, float(stats.get("peak_reserved_gib", 0.0))
            )
            to_store: list[tuple[str, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
            for idx, key in enumerate(missing_keys):
                v = np.ascontiguousarray(embs_f32[idx], dtype=np.float32)
                nm = float(norms_f64[idx])
                vl = np.ascontiguousarray(late_f32[idx], dtype=np.float32)
                vi = np.ascontiguousarray(intra_f32[idx], dtype=np.float32)
                il = bool(is_long_arr[idx])
                cached_map[key] = (v, nm, vl, vi, il)
                to_store.append((key, v, nm, vl, vi, il))
            self._pos_cache_put_many(to_store)
        else:
            self._last_encode_stats = {
                "n_encoded": 0.0,
                "n_chunks": 0.0,
                "chunks_per_note": 0.0,
                "t_load_s": 0.0,
                "t_tok_s": 0.0,
                "t_encode_s": 0.0,
                "peak_alloc_gib": 0.0,
                "peak_reserved_gib": 0.0,
                "used_cuda": 0.0,
            }

        first_vec = cached_map[keys[0]][0]
        d = int(first_vec.shape[0])
        if self._embed_dim == 0:
            self._embed_dim = d

        out_embs = np.zeros((n, d), dtype=np.float64)
        out_norms = np.zeros(n, dtype=np.float64)
        out_late = np.zeros((n, d), dtype=np.float64)
        out_intra = np.zeros((n, d), dtype=np.float64)
        out_long = np.zeros(n, dtype=bool)
        for i, key in enumerate(keys):
            v, nm, vl, vi, il = cached_map[key]
            out_embs[i] = v.astype(np.float64)
            out_norms[i] = nm
            out_late[i] = vl.astype(np.float64)
            out_intra[i] = vi.astype(np.float64)
            out_long[i] = il
        return out_embs, out_norms, out_late, out_intra, out_long

    def encode_texts(self, texts: Sequence[str], *, cache_domain: str = "raw") -> tuple[np.ndarray, np.ndarray]:
        """Deterministically encode note strings with SHA-256 content-hash caching.

        Returns ``(unit_embeddings, raw_norms)`` where ``unit_embeddings`` has shape
        ``(len(texts), D)`` (float64, L2-normalized) and ``raw_norms`` has shape
        ``(len(texts),)`` (float64).
        """
        n = len(texts)
        if n == 0:
            d = self._embed_dim if self._embed_dim > 0 else 0
            return np.zeros((0, d), dtype=np.float64), np.zeros(0, dtype=np.float64)

        keys: list[str] = []
        canon_by_key: dict[str, str] = {}
        cached_map: dict[str, tuple[np.ndarray, float]] = {}
        missing_keys: list[str] = []
        seen_missing: set[str] = set()

        for raw_t in texts:
            canon, key = self._canonicalize_and_hash(str(raw_t), cache_domain=cache_domain)
            keys.append(key)
            if key in cached_map or key in seen_missing:
                continue
            hit = self._cache_get(key)
            if hit is not None:
                cached_map[key] = hit
            else:
                seen_missing.add(key)
                canon_by_key[key] = canon
                missing_keys.append(key)

        if missing_keys:
            # Sort missing unique notes deterministically by (len(text), sha256) so
            # encoding is 100% invariant to input patient/note row ordering even cold!
            missing_keys.sort(key=lambda k: (len(canon_by_key[k]), k))
            missing_texts = [canon_by_key[k] for k in missing_keys]
            if self._encode_fn is not None:
                embs_f32, norms_f64, _, _, _, stats = self._encode_missing_with_custom_fn(missing_texts)
            else:
                embs_f32, norms_f64, _, _, _, stats = self._encode_missing_with_transformer(missing_texts)

            self._last_encode_stats = stats
            self._last_peak_vram_gib = max(
                self._last_peak_vram_gib, float(stats.get("peak_reserved_gib", 0.0))
            )

            to_store: list[tuple[str, np.ndarray, float]] = []
            for idx, key in enumerate(missing_keys):
                v = np.ascontiguousarray(embs_f32[idx], dtype=np.float32)
                nm = float(norms_f64[idx])
                cached_map[key] = (v, nm)
                to_store.append((key, v, nm))
            self._cache_put_many(to_store)
        else:
            self._last_encode_stats = {
                "n_encoded": 0.0,
                "n_chunks": 0.0,
                "chunks_per_note": 0.0,
                "t_load_s": 0.0,
                "t_tok_s": 0.0,
                "t_encode_s": 0.0,
                "peak_alloc_gib": 0.0,
                "peak_reserved_gib": 0.0,
                "used_cuda": 0.0,
            }

        first_vec = cached_map[keys[0]][0]
        d = int(first_vec.shape[0])
        if self._embed_dim == 0:
            self._embed_dim = d

        out_embs = np.zeros((n, d), dtype=np.float64)
        out_norms = np.zeros(n, dtype=np.float64)
        for i, key in enumerate(keys):
            v, nm = cached_map[key]
            out_embs[i] = v.astype(np.float64)
            out_norms[i] = nm
        return out_embs, out_norms

    # ------------------------------------------------------------------
    # Stage 2: Row-independent longitudinal aggregation per patient
    # ------------------------------------------------------------------

    def embed_histories(self, histories: Sequence[Any] | None) -> PatientNeuralBatch:
        """Compute strictly row-independent longitudinal neural embeddings per patient.

        Filters strictly to pre-index notes (``day <= 0.0``), sorts deterministically,
        encodes unique notes ONCE via content-hash cache, and aggregates:
        - overall mean unit embedding,
        - index-anchored exponential recency-weighted mean unit embedding,
        - early-vs-late semantic trajectory drift (``e_late - e_early``),
        - 9 scalar purely-semantic trajectory statistics (zero cadence counts).
        """
        if histories is None:
            n = 0
            return PatientNeuralBatch(
                mean_embeds=np.zeros((0, 0), dtype=np.float64),
                recency_embeds=np.zeros((0, 0), dtype=np.float64),
                drift_embeds=np.zeros((0, 0), dtype=np.float64),
                traj_scalars=np.zeros((0, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64),
                has_notes=np.zeros(0, dtype=bool),
                has_multi_notes=np.zeros(0, dtype=bool),
                has_temporal_span=np.zeros(0, dtype=bool),
                encoder_fingerprint=self.encoder_fingerprint,
            )

        n = len(histories)
        n_scalars = len(SEMANTIC_TRAJ_SCALAR_NAMES)
        per_pat_notes: list[list[tuple[float, str, str]]] = []
        per_pat_novel: list[list[tuple[float, str]]] = []
        unique_texts: list[str] = []
        text_to_uid: dict[str, int] = {}
        unique_novel_texts: list[str] = []
        novel_to_uid: dict[str, int] = {}
        collect_novel = self.novel_svd_dim > 0
        use_cf_dedup = bool(self.use_copy_forward_dedup)
        use_pos_pool = bool(self.enable_positional_chunk_pooling)

        for h in histories:
            raw_notes = getattr(h, "notes", ()) or ()
            valid: list[tuple[float, str, str]] = []
            for nt in raw_notes:
                day_f = float(getattr(nt, "day", math.nan))
                if not math.isfinite(day_f) or day_f > 0.0:
                    continue
                ntype = str(getattr(nt, "note_type", ""))
                txt = str(getattr(nt, "text", ""))
                valid.append((day_f, ntype, txt))
            valid.sort(key=lambda item: (item[0], item[1], item[2]))
            per_pat_notes.append(valid)
            for _, _, txt in valid:
                if txt not in text_to_uid:
                    text_to_uid[txt] = len(unique_texts)
                    unique_texts.append(txt)

            # Same-day-invariant & duplicate-burst-invariant cross-visit sentence deduplication:
            # group strictly by distinct days d_1 < ... < d_L <= 0 and define N(d_l) = S(d_l) \ U_{r<l} S(d_r).
            pat_novel: list[tuple[float, str]] = []
            if collect_novel and valid:
                if use_cf_dedup:
                    pat_novel = extract_cross_visit_novel_notes(
                        [(day_f, txt) for day_f, _, txt in valid],
                        strip_markdown=self.strip_markdown,
                    )
                    for _, nov_doc in pat_novel:
                        if nov_doc not in novel_to_uid:
                            novel_to_uid[nov_doc] = len(unique_novel_texts)
                            unique_novel_texts.append(nov_doc)
                else:
                    by_day: dict[float, list[str]] = {}
                    for day_f, _, txt in valid:
                        by_day.setdefault(day_f, []).append(txt)
                    uniq_days = sorted(by_day.keys())
                    if len(uniq_days) >= 2:
                        seen_keys: set[str] = set()
                        for d_pos, day_f in enumerate(uniq_days):
                            day_sents: dict[str, str] = {}
                            for raw_t in by_day[day_f]:
                                cleaned = _clean_markdown_text(raw_t) if self.strip_markdown else raw_t
                                for seg in _SENT_SPLIT_RE.split(cleaned):
                                    cs = _WS_COLLAPSE_RE.sub(" ", seg).strip()
                                    if not cs:
                                        continue
                                    nk = cs.lower()
                                    prev_cs = day_sents.get(nk)
                                    if prev_cs is None or cs < prev_cs:
                                        day_sents[nk] = cs
                            if d_pos == 0:
                                seen_keys.update(day_sents.keys())
                            else:
                                nov_list = sorted(day_sents[nk] for nk in day_sents if nk not in seen_keys)
                                seen_keys.update(day_sents.keys())
                                if nov_list:
                                    nov_doc = " ".join(nov_list)
                                    pat_novel.append((day_f, nov_doc))
                                    if nov_doc not in text_to_uid:
                                        text_to_uid[nov_doc] = len(unique_texts)
                                        unique_texts.append(nov_doc)
            per_pat_novel.append(pat_novel)

        if not unique_texts:
            return PatientNeuralBatch(
                mean_embeds=np.zeros((n, 0), dtype=np.float64),
                recency_embeds=np.zeros((n, 0), dtype=np.float64),
                drift_embeds=np.zeros((n, 0), dtype=np.float64),
                traj_scalars=np.zeros((n, n_scalars), dtype=np.float64),
                has_notes=np.zeros(n, dtype=bool),
                has_multi_notes=np.zeros(n, dtype=bool),
                has_temporal_span=np.zeros(n, dtype=bool),
                encoder_fingerprint=self.encoder_fingerprint,
                encode_stats=dict(self._last_encode_stats),
                novel_embeds=(np.zeros((n, 0), dtype=np.float64) if collect_novel else None),
                has_novel=(np.zeros(n, dtype=bool) if collect_novel else None),
                chunk_late_embeds=(np.zeros((n, 0), dtype=np.float64) if use_pos_pool else None),
                chunk_intra_drift_embeds=(np.zeros((n, 0), dtype=np.float64) if use_pos_pool else None),
                has_long_notes=(np.zeros(n, dtype=bool) if use_pos_pool else None),
            )

        if use_pos_pool:
            uniq_embs, uniq_norms, uniq_late, uniq_intra, uniq_is_long = self._encode_texts_detailed(
                unique_texts, cache_domain="raw"
            )
        else:
            uniq_embs, uniq_norms = self.encode_texts(unique_texts, cache_domain="raw")
            uniq_late = uniq_intra = None
            uniq_is_long = None

        if use_cf_dedup and unique_novel_texts:
            # Separate domain-tagged cache prevents any raw vs deduped cache key collision (HG9-LD2)
            if use_pos_pool:
                nov_embs_uniq, _, _, _, _ = self._encode_texts_detailed(
                    unique_novel_texts, cache_domain="novel_dedup"
                )
            else:
                nov_embs_uniq, _ = self.encode_texts(unique_novel_texts, cache_domain="novel_dedup")
        else:
            nov_embs_uniq = None

        d = int(uniq_embs.shape[1])

        mean_embeds = np.zeros((n, d), dtype=np.float64)
        max_embeds = np.zeros((n, d), dtype=np.float64)
        recency_embeds = np.zeros((n, d), dtype=np.float64)
        drift_embeds = np.zeros((n, d), dtype=np.float64)
        novel_embeds = np.zeros((n, d), dtype=np.float64) if collect_novel else None
        chunk_late_embeds = np.zeros((n, d), dtype=np.float64) if use_pos_pool else None
        chunk_intra_drift_embeds = np.zeros((n, d), dtype=np.float64) if use_pos_pool else None
        traj_scalars = np.zeros((n, n_scalars), dtype=np.float64)
        has_notes = np.zeros(n, dtype=bool)
        has_multi_notes = np.zeros(n, dtype=bool)
        has_temporal_span = np.zeros(n, dtype=bool)
        has_novel = np.zeros(n, dtype=bool) if collect_novel else None
        has_long_notes = np.zeros(n, dtype=bool) if use_pos_pool else None

        inv_tau = 1.0 / self.recency_tau_days

        for i, valid in enumerate(per_pat_notes):
            m = len(valid)
            if m == 0:
                continue
            has_notes[i] = True
            uids = [text_to_uid[item[2]] for item in valid]
            days = np.array([item[0] for item in valid], dtype=np.float64)
            E = uniq_embs[uids]    # (m, d), unit vectors
            N = uniq_norms[uids]   # (m,), pre-norm magnitudes

            # 1. Overall mean & elementwise max embeddings (both L2-normalized;
            #    L2 normalization removes bulk radial sqrt(2 log m) growth with note count m,
            #    and max(v, v, ..., v) == v is strictly burst-invariant!)
            me = np.mean(E, axis=0, dtype=np.float64)
            me_norm = float(np.linalg.norm(me))
            if me_norm > 1e-12:
                me = me / me_norm
            mean_embeds[i] = me

            mx = np.max(E, axis=0)
            mx_norm = float(np.linalg.norm(mx))
            if mx_norm > 1e-12:
                mx = mx / mx_norm
            max_embeds[i] = mx

            # 2. Index-anchored exponential recency-weighted mean (day <= 0)
            # Normalized exp(day/tau) == exp((day - max_day)/tau) / sum(...), zero underflow.
            max_d = float(days[-1])
            min_d = float(days[0])
            w = np.exp(np.maximum((days - max_d) * inv_tau, -50.0))
            w /= max(float(np.sum(w)), 1e-12)
            re_v = w @ E
            re_norm = float(np.linalg.norm(re_v))
            if re_norm > 1e-12:
                re_v = re_v / re_norm
            recency_embeds[i] = re_v

            rec_vs_mean_dist = float(max(0.0, min(2.0, 1.0 - float(np.dot(re_v, me)))))

            # 3. Consecutive & baseline semantic trajectory scalars
            if m >= 2:
                has_multi_notes[i] = True
                consec_cos = np.sum(E[1:] * E[:-1], axis=1)
                consec_dist = np.clip(1.0 - consec_cos, 0.0, 2.0)
                mean_consec = float(np.mean(consec_dist))
                max_consec = float(np.max(consec_dist))
                last_consec = float(consec_dist[-1])
                norm_vol = float(np.std(N))
                disp_from_mean = float(np.mean(np.clip(1.0 - (E @ me), 0.0, 2.0)))
                dist_from_base = np.clip(1.0 - (E[1:] @ E[0]), 0.0, 2.0)
                max_base = float(np.max(dist_from_base))
                last_base = float(dist_from_base[-1])
            else:
                mean_consec = 0.0
                max_consec = 0.0
                last_consec = 0.0
                norm_vol = 0.0
                disp_from_mean = 0.0
                max_base = 0.0
                last_base = 0.0

            # 4. Early-vs-late semantic trajectory drift
            span = max_d - min_d
            if span > 1e-9:
                has_temporal_span[i] = True
                t_mid = 0.5 * (min_d + max_d)
                late_mask = days > t_mid
                early_mask = ~late_mask
                e_early = np.mean(E[early_mask], axis=0, dtype=np.float64)
                e_late = np.mean(E[late_mask], axis=0, dtype=np.float64)
                en = float(np.linalg.norm(e_early))
                ln = float(np.linalg.norm(e_late))
                if en > 1e-12:
                    e_early = e_early / en
                if ln > 1e-12:
                    e_late = e_late / ln
                drift_embeds[i] = e_late - e_early
                late_early_dist = float(max(0.0, min(2.0, 1.0 - float(np.dot(e_late, e_early)))))
            else:
                late_early_dist = 0.0

            traj_scalars[i] = (
                mean_consec,
                max_consec,
                last_consec,
                norm_vol,
                disp_from_mean,
                max_base,
                last_base,
                late_early_dist,
                rec_vs_mean_dist,
            )

            # 5. Cross-visit deduplicated novel-sentence recency pool (day d_l, l >= 2)
            # Continuous index-anchored recency (tau_nov = 30d when copy-forward dedup enabled)
            # attenuates distant interim neutral notes while keeping recent updates co-equal with
            # any trailing neutral admin notes (HG9-LD4 / #823).
            if collect_novel and novel_embeds is not None and has_novel is not None:
                pat_nov = per_pat_novel[i]
                if pat_nov:
                    nov_days = np.array([item[0] for item in pat_nov], dtype=np.float64)
                    if use_cf_dedup and nov_embs_uniq is not None:
                        nov_uids = [novel_to_uid[item[1]] for item in pat_nov]
                        E_nov = nov_embs_uniq[nov_uids]
                        inv_tau_nov = 1.0 / 30.0
                    else:
                        nov_uids = [text_to_uid[item[1]] for item in pat_nov]
                        E_nov = uniq_embs[nov_uids]
                        inv_tau_nov = inv_tau
                    w_nov = np.exp(np.maximum((nov_days - float(nov_days[-1])) * inv_tau_nov, -50.0))
                    w_nov /= max(float(np.sum(w_nov)), 1e-12)
                    nv = w_nov @ E_nov
                    nv_norm = float(np.linalg.norm(nv))
                    if nv_norm > 1e-12:
                        nv = nv / nv_norm
                    novel_embeds[i] = nv
                    has_novel[i] = True

            # 6. Within-note positional late-chunk & early-vs-late drift (strictly long notes):
            # Group strictly by unique (day, text) first (exact 0.0 duplicate-note burst invariance),
            # average within each day, and pool across distinct days via continuous recency tau=30d
            # (never restricting to d == max_d, defeating trailing neutral admin notes).
            if (
                use_pos_pool
                and uniq_late is not None
                and uniq_intra is not None
                and uniq_is_long is not None
                and chunk_late_embeds is not None
                and chunk_intra_drift_embeds is not None
                and has_long_notes is not None
            ):
                inv_tau_pos = 1.0 / 30.0
                by_day_all_u: dict[float, list[int]] = {}
                by_day_long_u: dict[float, list[int]] = {}
                seen_day_uid: set[tuple[float, int]] = set()
                for day_f_i, _, txt_i in valid:
                    uid_i = text_to_uid[txt_i]
                    du_key = (day_f_i, uid_i)
                    if du_key in seen_day_uid:
                        continue
                    seen_day_uid.add(du_key)
                    by_day_all_u.setdefault(day_f_i, []).append(uid_i)
                    if bool(uniq_is_long[uid_i]):
                        by_day_long_u.setdefault(day_f_i, []).append(uid_i)

                if by_day_long_u:
                    has_long_notes[i] = True
                    l_days = sorted(by_day_long_u.keys())
                    l_max_d = float(l_days[-1])
                    lw = np.exp(np.maximum((np.asarray(l_days, dtype=np.float64) - l_max_d) * inv_tau_pos, -50.0))
                    lw /= max(float(np.sum(lw)), 1e-12)
                    L_day = np.vstack([np.mean(uniq_late[by_day_long_u[dd]], axis=0) for dd in l_days])
                    I_day = np.vstack([np.mean(uniq_intra[by_day_long_u[dd]], axis=0) for dd in l_days])
                    cl_v = lw @ L_day
                    cl_norm = float(np.linalg.norm(cl_v))
                    if cl_norm > 1e-12:
                        cl_v = cl_v / cl_norm
                    chunk_late_embeds[i] = cl_v
                    chunk_intra_drift_embeds[i] = lw @ I_day
                elif by_day_all_u:
                    a_days = sorted(by_day_all_u.keys())
                    a_max_d = float(a_days[-1])
                    aw = np.exp(np.maximum((np.asarray(a_days, dtype=np.float64) - a_max_d) * inv_tau_pos, -50.0))
                    aw /= max(float(np.sum(aw)), 1e-12)
                    L_day_a = np.vstack([np.mean(uniq_late[by_day_all_u[dd]], axis=0) for dd in a_days])
                    cl_v = aw @ L_day_a
                    cl_norm = float(np.linalg.norm(cl_v))
                    if cl_norm > 1e-12:
                        cl_v = cl_v / cl_norm
                    chunk_late_embeds[i] = cl_v

        return PatientNeuralBatch(
            mean_embeds=np.ascontiguousarray(mean_embeds, dtype=np.float64),
            recency_embeds=np.ascontiguousarray(recency_embeds, dtype=np.float64),
            drift_embeds=np.ascontiguousarray(drift_embeds, dtype=np.float64),
            traj_scalars=np.ascontiguousarray(traj_scalars, dtype=np.float64),
            has_notes=has_notes,
            has_multi_notes=has_multi_notes,
            has_temporal_span=has_temporal_span,
            encoder_fingerprint=self.encoder_fingerprint,
            encode_stats=dict(self._last_encode_stats),
            max_embeds=np.ascontiguousarray(max_embeds, dtype=np.float64),
            novel_embeds=(
                np.ascontiguousarray(novel_embeds, dtype=np.float64) if novel_embeds is not None else None
            ),
            has_novel=(np.ascontiguousarray(has_novel, dtype=bool) if has_novel is not None else None),
            chunk_late_embeds=(
                np.ascontiguousarray(chunk_late_embeds, dtype=np.float64)
                if chunk_late_embeds is not None
                else None
            ),
            chunk_intra_drift_embeds=(
                np.ascontiguousarray(chunk_intra_drift_embeds, dtype=np.float64)
                if chunk_intra_drift_embeds is not None
                else None
            ),
            has_long_notes=(
                np.ascontiguousarray(has_long_notes, dtype=bool) if has_long_notes is not None else None
            ),
        )

    def prepare_cache(self, study: Any) -> NeuralStudyCache:
        """Precompute strictly row-independent ctx & query neural embeddings ONCE per study.

        Encodes ``histories_ctx`` and ``histories_q`` separately so query notes never share
        even a GPU micro-batch with context notes. Contains ZERO cross-row statistics.
        """
        ctx_embeds = (
            self.embed_histories(study.histories_ctx)
            if getattr(study, "histories_ctx", None) is not None
            else None
        )
        ctx_stats = dict(self._last_encode_stats)
        q_embeds = (
            self.embed_histories(study.histories_q)
            if getattr(study, "histories_q", None) is not None
            else None
        )
        q_stats = dict(self._last_encode_stats)
        combined_stats = {
            "ctx_n_encoded": float(ctx_stats.get("n_encoded", 0.0)),
            "q_n_encoded": float(q_stats.get("n_encoded", 0.0)),
            "t_encode_s": float(ctx_stats.get("t_encode_s", 0.0)) + float(q_stats.get("t_encode_s", 0.0)),
            "peak_reserved_gib": max(
                float(ctx_stats.get("peak_reserved_gib", 0.0)),
                float(q_stats.get("peak_reserved_gib", 0.0)),
            ),
        }
        return NeuralStudyCache(
            study_id=str(study.study_id),
            n_ctx=int(study.n_ctx),
            n_q=int(study.n_q),
            encoder_fingerprint=self.encoder_fingerprint,
            recency_tau_days=self.recency_tau_days,
            ctx_embeds=ctx_embeds,
            q_embeds=q_embeds,
            _histories_ctx_ref=study.histories_ctx,
            _histories_q_ref=study.histories_q,
            encode_stats=combined_stats,
        )

    # ------------------------------------------------------------------
    # Stage 3: Strictly fold-local compression -> compact BlockFeatures
    # ------------------------------------------------------------------

    def _coerce_batch(
        self,
        inputs: PatientNeuralBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> PatientNeuralBatch:
        if isinstance(inputs, PatientNeuralBatch):
            return inputs
        if inputs is None:
            return PatientNeuralBatch(
                mean_embeds=np.zeros((n_rows_fallback, 0), dtype=np.float64),
                recency_embeds=np.zeros((n_rows_fallback, 0), dtype=np.float64),
                drift_embeds=np.zeros((n_rows_fallback, 0), dtype=np.float64),
                traj_scalars=np.zeros((n_rows_fallback, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64),
                has_notes=np.zeros(n_rows_fallback, dtype=bool),
                has_multi_notes=np.zeros(n_rows_fallback, dtype=bool),
                has_temporal_span=np.zeros(n_rows_fallback, dtype=bool),
                encoder_fingerprint=self.encoder_fingerprint,
            )
        return self.embed_histories(inputs)

    def _pack_blocks(self, Z_sem: np.ndarray, Z_drift: np.ndarray) -> BlockFeatures:
        blocks = {
            self.semantic_block_name: np.ascontiguousarray(Z_sem, dtype=np.float64),
            self.drift_block_name: np.ascontiguousarray(Z_drift, dtype=np.float64),
        }
        fnames = {
            self.semantic_block_name: list(self._sem_feat_names),
            self.drift_block_name: list(self._drift_feat_names),
        }
        meta: dict[str, Any] = {
            "neural_encoder_model": self.model_name_or_path,
            "neural_encoder_fingerprint": self.encoder_fingerprint,
            "neural_embed_dim": int(self._embed_dim),
            "neural_active": bool(self._active),
            "neural_has_temporal": bool(self._has_temporal),
        }
        return BlockFeatures(
            blocks=blocks,
            feature_names=fnames,
            block_order=self.block_order,
            metadata=meta,
        )

    def fit_transform(
        self,
        train_inputs: PatientNeuralBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> BlockFeatures:
        """Fit strictly on training patients and return compressed ``BlockFeatures``."""
        batch = self._coerce_batch(train_inputs, n_rows_fallback=n_rows_fallback)
        n = batch.n_samples
        d = batch.embed_dim
        self._embed_dim = d

        n_with_notes = int(np.sum(batch.has_notes))
        if d == 0 or n_with_notes < 2:
            self._active = False
            self._has_temporal = False
            self._has_multi = False
            self._mean_mu = np.zeros(d, dtype=np.float64)
            self._mean_proj = np.zeros((d, 0), dtype=np.float64)
            self._mean_s_mu = np.zeros(0, dtype=np.float64)
            self._mean_s_rms = 1.0
            self._max_mu = np.zeros(d, dtype=np.float64)
            self._max_proj = np.zeros((d, 0), dtype=np.float64)
            self._max_s_mu = np.zeros(0, dtype=np.float64)
            self._max_s_rms = 1.0
            self._rec_mu = np.zeros(d, dtype=np.float64)
            self._rec_proj = np.zeros((d, 0), dtype=np.float64)
            self._rec_s_mu = np.zeros(0, dtype=np.float64)
            self._rec_s_rms = 1.0
            self._drift_mu = np.zeros(d, dtype=np.float64)
            self._drift_proj = np.zeros((d, 0), dtype=np.float64)
            self._drift_s_mu = np.zeros(0, dtype=np.float64)
            self._drift_s_rms = 1.0
            self._has_novel = False
            self._novel_mu = np.zeros(d, dtype=np.float64)
            self._novel_proj = np.zeros((d, 0), dtype=np.float64)
            self._novel_s_mu = np.zeros(0, dtype=np.float64)
            self._novel_s_rms = 1.0
            self._has_long_notes = False
            self._chunk_late_mu = np.zeros(d, dtype=np.float64)
            self._chunk_late_proj = np.zeros((d, 0), dtype=np.float64)
            self._chunk_late_s_mu = np.zeros(0, dtype=np.float64)
            self._chunk_late_s_rms = 1.0
            self._chunk_intra_mu = np.zeros(d, dtype=np.float64)
            self._chunk_intra_proj = np.zeros((d, 0), dtype=np.float64)
            self._chunk_intra_s_mu = np.zeros(0, dtype=np.float64)
            self._chunk_intra_s_rms = 1.0
            self._sem_feat_names = []
            self._drift_feat_names = []
            self._fitted = True
            return self._pack_blocks(
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )

        self._active = True
        min_temporal = max(2, int(0.02 * n_with_notes))
        self._has_temporal = int(np.sum(batch.has_temporal_span)) >= min_temporal
        self._has_multi = int(np.sum(batch.has_multi_notes)) >= min_temporal
        self._has_novel = bool(
            self.novel_svd_dim > 0
            and batch.novel_embeds is not None
            and batch.has_novel is not None
            and int(np.sum(batch.has_novel)) >= min_temporal
        )
        self._has_long_notes = bool(
            self.enable_positional_chunk_pooling
            and batch.chunk_late_embeds is not None
            and batch.chunk_intra_drift_embeds is not None
            and batch.has_long_notes is not None
            and int(np.sum(batch.has_long_notes)) >= min_temporal
        )

        # --- Block 1: neural_semantic_svd (mean/max SVD + recency-shift SVD, block-RMS scaled) ---
        sem_parts: list[np.ndarray] = []
        sem_names: list[str] = []

        primary_embeds = (
            batch.max_embeds
            if (self.patient_pooling == "max" and batch.max_embeds is not None)
            else batch.mean_embeds
        )
        primary_tag = "max" if self.patient_pooling == "max" else "mean"
        self._mean_mu, self._mean_proj, S_mean = _fit_dense_centered_svd(
            primary_embeds, batch.has_notes, self.semantic_mean_dim
        )
        if S_mean.shape[1] > 0:
            Z_mean, self._mean_s_mu, self._mean_s_rms = _rms_standardize_fit(
                S_mean, clip_value=self.clip_value
            )
            sem_parts.append(Z_mean)
            sem_names.extend(f"nsem__{primary_tag}_{j:02d}" for j in range(Z_mean.shape[1]))
        else:
            self._mean_s_mu = np.zeros(0, dtype=np.float64)
            self._mean_s_rms = 1.0

        # Additional patient-level max-pool SVD block when patient_pooling == "mean_max"
        # (only when multi-note patients exist so single-note studies avoid collinear copies)
        if (
            self.patient_pooling == "mean_max"
            and self._has_multi
            and self.semantic_max_dim > 0
            and batch.max_embeds is not None
        ):
            self._max_mu, self._max_proj, S_max = _fit_dense_centered_svd(
                batch.max_embeds, batch.has_notes, self.semantic_max_dim
            )
            if S_max.shape[1] > 0:
                Z_max, self._max_s_mu, self._max_s_rms = _rms_standardize_fit(
                    S_max, clip_value=self.clip_value
                )
                sem_parts.append(Z_max)
                sem_names.extend(f"nsem__max_{j:02d}" for j in range(Z_max.shape[1]))
            else:
                self._max_s_mu = np.zeros(0, dtype=np.float64)
                self._max_s_rms = 1.0
        else:
            self._max_mu = np.zeros(d, dtype=np.float64)
            self._max_proj = np.zeros((d, 0), dtype=np.float64)
            self._max_s_mu = np.zeros(0, dtype=np.float64)
            self._max_s_rms = 1.0

        # Recency embedding SVD (only when temporal span exists so single-note studies avoid collinear copies)
        if self._has_temporal and self.semantic_recency_dim > 0:
            self._rec_mu, self._rec_proj, S_rec = _fit_dense_centered_svd(
                batch.recency_embeds, batch.has_notes, self.semantic_recency_dim
            )
            if S_rec.shape[1] > 0:
                Z_rec, self._rec_s_mu, self._rec_s_rms = _rms_standardize_fit(
                    S_rec, clip_value=self.clip_value
                )
                sem_parts.append(Z_rec)
                sem_names.extend(f"nsem__rec_{j:02d}" for j in range(Z_rec.shape[1]))
            else:
                self._rec_s_mu = np.zeros(0, dtype=np.float64)
                self._rec_s_rms = 1.0
        else:
            self._rec_mu = np.zeros(d, dtype=np.float64)
            self._rec_proj = np.zeros((d, 0), dtype=np.float64)
            self._rec_s_mu = np.zeros(0, dtype=np.float64)
            self._rec_s_rms = 1.0

        # Position-aware late-half chunk SVD (ONLY emitted when multi-chunk long notes exist in tr)
        if self._has_long_notes and self.semantic_chunk_late_dim > 0 and batch.chunk_late_embeds is not None:
            self._chunk_late_mu, self._chunk_late_proj, S_cl = _fit_dense_centered_svd(
                batch.chunk_late_embeds, batch.has_notes, self.semantic_chunk_late_dim
            )
            if S_cl.shape[1] > 0:
                Z_cl, self._chunk_late_s_mu, self._chunk_late_s_rms = _rms_standardize_fit(
                    S_cl, clip_value=self.clip_value
                )
                sem_parts.append(Z_cl)
                sem_names.extend(f"nsem__chunk_late_{j:02d}" for j in range(Z_cl.shape[1]))
            else:
                self._chunk_late_s_mu = np.zeros(0, dtype=np.float64)
                self._chunk_late_s_rms = 1.0
        else:
            self._chunk_late_mu = np.zeros(d, dtype=np.float64)
            self._chunk_late_proj = np.zeros((d, 0), dtype=np.float64)
            self._chunk_late_s_mu = np.zeros(0, dtype=np.float64)
            self._chunk_late_s_rms = 1.0

        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)
        self._sem_feat_names = sem_names

        # --- Block 2: neural_drift_svd (early-vs-late drift SVD + semantic trajectory scalars) ---
        drift_parts: list[np.ndarray] = []
        drift_names: list[str] = []

        if self._has_temporal and self.drift_svd_dim > 0:
            self._drift_mu, self._drift_proj, S_drift = _fit_dense_centered_svd(
                batch.drift_embeds, batch.has_temporal_span, self.drift_svd_dim
            )
            if S_drift.shape[1] > 0:
                Z_d_svd, self._drift_s_mu, self._drift_s_rms = _rms_standardize_fit(
                    S_drift, clip_value=self.clip_value
                )
                drift_parts.append(Z_d_svd)
                drift_names.extend(f"ndrift__svd_{j:02d}" for j in range(Z_d_svd.shape[1]))
            else:
                self._drift_s_mu = np.zeros(0, dtype=np.float64)
                self._drift_s_rms = 1.0
        else:
            self._drift_mu = np.zeros(d, dtype=np.float64)
            self._drift_proj = np.zeros((d, 0), dtype=np.float64)
            self._drift_s_mu = np.zeros(0, dtype=np.float64)
            self._drift_s_rms = 1.0

        if self._has_novel and batch.novel_embeds is not None and batch.has_novel is not None:
            self._novel_mu, self._novel_proj, S_nov = _fit_dense_centered_svd(
                batch.novel_embeds, batch.has_novel, self.novel_svd_dim
            )
            if S_nov.shape[1] > 0:
                Z_n_svd, self._novel_s_mu, self._novel_s_rms = _rms_standardize_fit(
                    S_nov, clip_value=self.clip_value
                )
                drift_parts.append(Z_n_svd)
                drift_names.extend(f"ndrift__novel_{j:02d}" for j in range(Z_n_svd.shape[1]))
            else:
                self._novel_s_mu = np.zeros(0, dtype=np.float64)
                self._novel_s_rms = 1.0
        else:
            self._novel_mu = np.zeros(d, dtype=np.float64)
            self._novel_proj = np.zeros((d, 0), dtype=np.float64)
            self._novel_s_mu = np.zeros(0, dtype=np.float64)
            self._novel_s_rms = 1.0

        # Within-note early-vs-late chunk drift SVD (ONLY emitted when multi-chunk long notes exist in tr)
        if (
            self._has_long_notes
            and self.drift_chunk_intra_dim > 0
            and batch.chunk_intra_drift_embeds is not None
            and batch.has_long_notes is not None
        ):
            self._chunk_intra_mu, self._chunk_intra_proj, S_ci = _fit_dense_centered_svd(
                batch.chunk_intra_drift_embeds, batch.has_long_notes, self.drift_chunk_intra_dim
            )
            if S_ci.shape[1] > 0:
                Z_ci, self._chunk_intra_s_mu, self._chunk_intra_s_rms = _rms_standardize_fit(
                    S_ci, clip_value=self.clip_value
                )
                drift_parts.append(Z_ci)
                drift_names.extend(f"ndrift__chunk_intra_{j:02d}" for j in range(Z_ci.shape[1]))
            else:
                self._chunk_intra_s_mu = np.zeros(0, dtype=np.float64)
                self._chunk_intra_s_rms = 1.0
        else:
            self._chunk_intra_mu = np.zeros(d, dtype=np.float64)
            self._chunk_intra_proj = np.zeros((d, 0), dtype=np.float64)
            self._chunk_intra_s_mu = np.zeros(0, dtype=np.float64)
            self._chunk_intra_s_rms = 1.0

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
        self._fitted = True
        return self._pack_blocks(Z_sem, Z_drift)

    def fit(
        self,
        train_inputs: PatientNeuralBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> FrozenClinicalNoteEmbedder:
        """Fit strictly on training patient embeddings or histories."""
        self.fit_transform(train_inputs, n_rows_fallback=n_rows_fallback)
        return self

    def transform(
        self,
        inputs: PatientNeuralBatch | Sequence[Any] | None,
        *,
        n_rows_fallback: int = 0,
    ) -> BlockFeatures:
        """Transform patient embeddings or histories using strictly training-fitted projections."""
        if not self._fitted:
            raise RuntimeError("FrozenClinicalNoteEmbedder must be fitted before transform()")

        batch = self._coerce_batch(inputs, n_rows_fallback=n_rows_fallback)
        n = batch.n_samples
        if not self._active:
            return self._pack_blocks(
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )

        # If query split happened to have zero notes while train had notes, construct zero-padded batch
        if batch.embed_dim == 0:
            mean_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            max_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            rec_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            drift_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            novel_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            chunk_late_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            chunk_intra_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            has_notes = np.zeros(n, dtype=bool)
            has_span = np.zeros(n, dtype=bool)
            has_nov = np.zeros(n, dtype=bool)
            has_long = np.zeros(n, dtype=bool)
            traj_sc = np.zeros((n, len(SEMANTIC_TRAJ_SCALAR_NAMES)), dtype=np.float64)
        else:
            if batch.embed_dim != self._embed_dim:
                raise ValueError(
                    f"Embedding dim mismatch: fitted with {self._embed_dim}, got {batch.embed_dim}"
                )
            mean_e = batch.mean_embeds
            max_e = batch.max_embeds if batch.max_embeds is not None else batch.mean_embeds
            rec_e = batch.recency_embeds
            drift_e = batch.drift_embeds
            novel_e = (
                batch.novel_embeds
                if batch.novel_embeds is not None
                else np.zeros((n, self._embed_dim), dtype=np.float64)
            )
            chunk_late_e = (
                batch.chunk_late_embeds
                if batch.chunk_late_embeds is not None
                else mean_e
            )
            chunk_intra_e = (
                batch.chunk_intra_drift_embeds
                if batch.chunk_intra_drift_embeds is not None
                else np.zeros((n, self._embed_dim), dtype=np.float64)
            )
            has_notes = batch.has_notes
            has_span = batch.has_temporal_span
            has_nov = (
                batch.has_novel
                if batch.has_novel is not None
                else np.zeros(n, dtype=bool)
            )
            has_long = (
                batch.has_long_notes
                if batch.has_long_notes is not None
                else np.zeros(n, dtype=bool)
            )
            traj_sc = batch.traj_scalars

        primary_e = max_e if self.patient_pooling == "max" else mean_e
        sem_parts: list[np.ndarray] = []
        if self._mean_proj.shape[1] > 0:
            S_mean = _transform_dense_centered_svd(primary_e, has_notes, self._mean_mu, self._mean_proj)
            sem_parts.append(
                _rms_standardize_transform(S_mean, self._mean_s_mu, self._mean_s_rms, clip_value=self.clip_value)
            )
        if self.patient_pooling == "mean_max" and self._has_multi and self._max_proj.shape[1] > 0:
            S_max = _transform_dense_centered_svd(max_e, has_notes, self._max_mu, self._max_proj)
            sem_parts.append(
                _rms_standardize_transform(S_max, self._max_s_mu, self._max_s_rms, clip_value=self.clip_value)
            )
        if self._has_temporal and self._rec_proj.shape[1] > 0:
            S_rec = _transform_dense_centered_svd(rec_e, has_notes, self._rec_mu, self._rec_proj)
            sem_parts.append(
                _rms_standardize_transform(S_rec, self._rec_s_mu, self._rec_s_rms, clip_value=self.clip_value)
            )
        if self._has_long_notes and self._chunk_late_proj.shape[1] > 0:
            S_cl = _transform_dense_centered_svd(chunk_late_e, has_notes, self._chunk_late_mu, self._chunk_late_proj)
            sem_parts.append(
                _rms_standardize_transform(
                    S_cl, self._chunk_late_s_mu, self._chunk_late_s_rms, clip_value=self.clip_value
                )
            )
        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)

        drift_parts: list[np.ndarray] = []
        if self._has_temporal and self._drift_proj.shape[1] > 0:
            S_drift = _transform_dense_centered_svd(drift_e, has_span, self._drift_mu, self._drift_proj)
            drift_parts.append(
                _rms_standardize_transform(S_drift, self._drift_s_mu, self._drift_s_rms, clip_value=self.clip_value)
            )
        if self._has_novel and self._novel_proj.shape[1] > 0:
            S_nov = _transform_dense_centered_svd(novel_e, has_nov, self._novel_mu, self._novel_proj)
            drift_parts.append(
                _rms_standardize_transform(S_nov, self._novel_s_mu, self._novel_s_rms, clip_value=self.clip_value)
            )
        if self._has_long_notes and self._chunk_intra_proj.shape[1] > 0:
            S_ci = _transform_dense_centered_svd(chunk_intra_e, has_long, self._chunk_intra_mu, self._chunk_intra_proj)
            drift_parts.append(
                _rms_standardize_transform(
                    S_ci, self._chunk_intra_s_mu, self._chunk_intra_s_rms, clip_value=self.clip_value
                )
            )
        if self._has_multi and np.any(self._traj_scaler.keep_mask):
            drift_parts.append(self._traj_scaler.transform(traj_sc))
        Z_drift = np.hstack(drift_parts) if drift_parts else np.zeros((n, 0), dtype=np.float64)

        return self._pack_blocks(Z_sem, Z_drift)

    def export_fitted_state(self) -> dict[str, Any]:
        """Export pure-data fitted SVD/RMS/scaler state (zero model weights, zero patient lists)."""
        if not self._fitted:
            raise RuntimeError("FrozenClinicalNoteEmbedder must be fitted before export_fitted_state()")
        return {
            "provider_kind": "FrozenClinicalNoteEmbedder",
            "config": {
                "model_name_or_path": str(self.model_name_or_path),
                "pooling": str(self.pooling),
                "chunk_pooling": str(self.chunk_pooling),
                "patient_pooling": str(self.patient_pooling),
                "device": str(self.device),
                "precision": str(self.precision),
                "batch_size": int(self.batch_size),
                "max_length": int(self.max_length),
                "chunk_strategy": str(self.chunk_strategy),
                "max_chunks_per_note": int(self.max_chunks_per_note),
                "chunk_overlap": int(self.chunk_overlap),
                "strip_markdown": bool(self.strip_markdown),
                "recency_tau_days": float(self.recency_tau_days),
                "semantic_mean_dim": int(self.semantic_mean_dim),
                "semantic_max_dim": int(self.semantic_max_dim),
                "semantic_recency_dim": int(self.semantic_recency_dim),
                "drift_svd_dim": int(self.drift_svd_dim),
                "novel_svd_dim": int(self.novel_svd_dim),
                "enable_positional_chunk_pooling": bool(self.enable_positional_chunk_pooling),
                "use_copy_forward_dedup": bool(self.use_copy_forward_dedup),
                "semantic_chunk_late_dim": int(self.semantic_chunk_late_dim),
                "drift_chunk_intra_dim": int(self.drift_chunk_intra_dim),
                "clip_value": float(self.clip_value),
                "semantic_block_name": str(self.semantic_block_name),
                "drift_block_name": str(self.drift_block_name),
                "use_global_cache": bool(self.use_global_cache),
                "release_model_after_encode": bool(self.release_model_after_encode),
                "encode_fn_id": self._encode_fn_id,
            },
            "fitted": True,
            "active": bool(self._active),
            "has_temporal": bool(self._has_temporal),
            "has_multi": bool(self._has_multi),
            "has_novel": bool(self._has_novel),
            "has_long_notes": bool(self._has_long_notes),
            "embed_dim": int(self._embed_dim),
            "mean_mu": self._mean_mu.copy(),
            "mean_proj": self._mean_proj.copy(),
            "mean_s_mu": self._mean_s_mu.copy(),
            "mean_s_rms": float(self._mean_s_rms),
            "max_mu": self._max_mu.copy(),
            "max_proj": self._max_proj.copy(),
            "max_s_mu": self._max_s_mu.copy(),
            "max_s_rms": float(self._max_s_rms),
            "rec_mu": self._rec_mu.copy(),
            "rec_proj": self._rec_proj.copy(),
            "rec_s_mu": self._rec_s_mu.copy(),
            "rec_s_rms": float(self._rec_s_rms),
            "drift_mu": self._drift_mu.copy(),
            "drift_proj": self._drift_proj.copy(),
            "drift_s_mu": self._drift_s_mu.copy(),
            "drift_s_rms": float(self._drift_s_rms),
            "novel_mu": self._novel_mu.copy(),
            "novel_proj": self._novel_proj.copy(),
            "novel_s_mu": self._novel_s_mu.copy(),
            "novel_s_rms": float(self._novel_s_rms),
            "chunk_late_mu": self._chunk_late_mu.copy(),
            "chunk_late_proj": self._chunk_late_proj.copy(),
            "chunk_late_s_mu": self._chunk_late_s_mu.copy(),
            "chunk_late_s_rms": float(self._chunk_late_s_rms),
            "chunk_intra_mu": self._chunk_intra_mu.copy(),
            "chunk_intra_proj": self._chunk_intra_proj.copy(),
            "chunk_intra_s_mu": self._chunk_intra_s_mu.copy(),
            "chunk_intra_s_rms": float(self._chunk_intra_s_rms),
            "traj_scaler": self._traj_scaler.export_fitted_state(),
            "sem_feat_names": list(self._sem_feat_names),
            "drift_feat_names": list(self._drift_feat_names),
        }

    @classmethod
    def from_fitted_state(
        cls,
        state: Mapping[str, Any],
        *,
        base_embedder: FrozenClinicalNoteEmbedder | None = None,
    ) -> FrozenClinicalNoteEmbedder:
        """Reconstruct a fitted compressor reusing an offline/custom ``base_embedder`` if provided."""
        cfg = dict(state["config"])
        if base_embedder is not None:
            obj = base_embedder.clone()
            obj.semantic_block_name = str(cfg["semantic_block_name"])
            obj.drift_block_name = str(cfg["drift_block_name"])
            obj.clip_value = float(cfg["clip_value"])
        else:
            obj = cls(
                model_name_or_path=cfg["model_name_or_path"],
                pooling=cfg["pooling"],
                chunk_pooling=cfg["chunk_pooling"],
                patient_pooling=cfg["patient_pooling"],
                device=cfg["device"],
                precision=cfg["precision"],
                batch_size=int(cfg["batch_size"]),
                max_length=int(cfg["max_length"]),
                chunk_strategy=cfg["chunk_strategy"],
                max_chunks_per_note=int(cfg["max_chunks_per_note"]),
                chunk_overlap=int(cfg["chunk_overlap"]),
                strip_markdown=bool(cfg["strip_markdown"]),
                recency_tau_days=float(cfg["recency_tau_days"]),
                semantic_mean_dim=int(cfg["semantic_mean_dim"]),
                semantic_max_dim=int(cfg["semantic_max_dim"]),
                semantic_recency_dim=int(cfg["semantic_recency_dim"]),
                drift_svd_dim=int(cfg["drift_svd_dim"]),
                novel_svd_dim=int(cfg["novel_svd_dim"]),
                enable_positional_chunk_pooling=bool(cfg["enable_positional_chunk_pooling"]),
                use_copy_forward_dedup=bool(cfg["use_copy_forward_dedup"]),
                semantic_chunk_late_dim=int(cfg["semantic_chunk_late_dim"]),
                drift_chunk_intra_dim=int(cfg["drift_chunk_intra_dim"]),
                clip_value=float(cfg["clip_value"]),
                semantic_block_name=str(cfg["semantic_block_name"]),
                drift_block_name=str(cfg["drift_block_name"]),
                use_global_cache=bool(cfg["use_global_cache"]),
                release_model_after_encode=bool(cfg["release_model_after_encode"]),
            )
        obj._fitted = bool(state["fitted"])
        obj._active = bool(state["active"])
        obj._has_temporal = bool(state["has_temporal"])
        obj._has_multi = bool(state["has_multi"])
        obj._has_novel = bool(state["has_novel"])
        obj._has_long_notes = bool(state["has_long_notes"])
        obj._embed_dim = int(state["embed_dim"])
        obj._mean_mu = np.ascontiguousarray(state["mean_mu"], dtype=np.float64)
        obj._mean_proj = np.ascontiguousarray(state["mean_proj"], dtype=np.float64)
        obj._mean_s_mu = np.ascontiguousarray(state["mean_s_mu"], dtype=np.float64)
        obj._mean_s_rms = float(state["mean_s_rms"])
        obj._max_mu = np.ascontiguousarray(state["max_mu"], dtype=np.float64)
        obj._max_proj = np.ascontiguousarray(state["max_proj"], dtype=np.float64)
        obj._max_s_mu = np.ascontiguousarray(state["max_s_mu"], dtype=np.float64)
        obj._max_s_rms = float(state["max_s_rms"])
        obj._rec_mu = np.ascontiguousarray(state["rec_mu"], dtype=np.float64)
        obj._rec_proj = np.ascontiguousarray(state["rec_proj"], dtype=np.float64)
        obj._rec_s_mu = np.ascontiguousarray(state["rec_s_mu"], dtype=np.float64)
        obj._rec_s_rms = float(state["rec_s_rms"])
        obj._drift_mu = np.ascontiguousarray(state["drift_mu"], dtype=np.float64)
        obj._drift_proj = np.ascontiguousarray(state["drift_proj"], dtype=np.float64)
        obj._drift_s_mu = np.ascontiguousarray(state["drift_s_mu"], dtype=np.float64)
        obj._drift_s_rms = float(state["drift_s_rms"])
        obj._novel_mu = np.ascontiguousarray(state["novel_mu"], dtype=np.float64)
        obj._novel_proj = np.ascontiguousarray(state["novel_proj"], dtype=np.float64)
        obj._novel_s_mu = np.ascontiguousarray(state["novel_s_mu"], dtype=np.float64)
        obj._novel_s_rms = float(state["novel_s_rms"])
        obj._chunk_late_mu = np.ascontiguousarray(state["chunk_late_mu"], dtype=np.float64)
        obj._chunk_late_proj = np.ascontiguousarray(state["chunk_late_proj"], dtype=np.float64)
        obj._chunk_late_s_mu = np.ascontiguousarray(state["chunk_late_s_mu"], dtype=np.float64)
        obj._chunk_late_s_rms = float(state["chunk_late_s_rms"])
        obj._chunk_intra_mu = np.ascontiguousarray(state["chunk_intra_mu"], dtype=np.float64)
        obj._chunk_intra_proj = np.ascontiguousarray(state["chunk_intra_proj"], dtype=np.float64)
        obj._chunk_intra_s_mu = np.ascontiguousarray(state["chunk_intra_s_mu"], dtype=np.float64)
        obj._chunk_intra_s_rms = float(state["chunk_intra_s_rms"])
        obj._traj_scaler = _FoldRobustScalarScaler.from_fitted_state(state["traj_scaler"])
        obj._sem_feat_names = list(state["sem_feat_names"])
        obj._drift_feat_names = list(state["drift_feat_names"])
        return obj

    # ------------------------------------------------------------------
    # Study & Fold-Local Helpers (drop-in compatible with featurizer.py)
    # ------------------------------------------------------------------

    def _valid_cache(self, study: Any, cache: NeuralStudyCache | None) -> NeuralStudyCache | None:
        if cache is not None and cache.matches(
            study,
            encoder_fingerprint=self.encoder_fingerprint,
            recency_tau_days=self.recency_tau_days,
        ):
            if self.novel_svd_dim > 0 and cache.ctx_embeds is not None and cache.ctx_embeds.novel_embeds is None:
                return None
            if (
                self.enable_positional_chunk_pooling
                and cache.ctx_embeds is not None
                and cache.ctx_embeds.chunk_late_embeds is None
            ):
                return None
            return cache
        return None

    def fit_transform_study(
        self,
        study: Any,
        *,
        cache: NeuralStudyCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures]:
        """Fit strictly on study context histories and transform (ctx, query)."""
        c = self._valid_cache(study, cache)
        if c is not None:
            ctx_bf = self.fit_transform(c.ctx_embeds, n_rows_fallback=int(study.n_ctx))
            q_bf = self.transform(c.q_embeds, n_rows_fallback=int(study.n_q))
            return ctx_bf, q_bf
        ctx_bf = self.fit_transform(study.histories_ctx, n_rows_fallback=int(study.n_ctx))
        q_bf = self.transform(study.histories_q, n_rows_fallback=int(study.n_q))
        return ctx_bf, q_bf

    def fit_transform_fold(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: NeuralStudyCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures]:
        """Fit strictly on train_idx of study context and transform (train_idx, val_idx)."""
        tr_idx = np.asarray(train_idx, dtype=np.int64)
        va_idx = np.asarray(val_idx, dtype=np.int64)
        c = self._valid_cache(study, cache)
        if c is not None and c.ctx_embeds is not None:
            tr_bf = self.fit_transform(c.ctx_embeds.slice_rows(tr_idx))
            va_bf = self.transform(c.ctx_embeds.slice_rows(va_idx))
            return tr_bf, va_bf

        h_ctx = getattr(study, "histories_ctx", None)
        if h_ctx is None:
            tr_bf = self.fit_transform(None, n_rows_fallback=int(tr_idx.size))
            va_bf = self.transform(None, n_rows_fallback=int(va_idx.size))
            return tr_bf, va_bf

        h_tr = tuple(h_ctx[int(i)] for i in tr_idx)
        h_va = tuple(h_ctx[int(i)] for i in va_idx)
        tr_bf = self.fit_transform(h_tr)
        va_bf = self.transform(h_va)
        return tr_bf, va_bf

    def fit_transform_fold_with_query(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: NeuralStudyCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures, BlockFeatures]:
        """Fit strictly on train_idx and transform (train_idx, val_idx, query)."""
        tr_bf, va_bf = self.fit_transform_fold(study, train_idx, val_idx, cache=cache)
        c = self._valid_cache(study, cache)
        if c is not None:
            q_bf = self.transform(c.q_embeds, n_rows_fallback=int(study.n_q))
        else:
            q_bf = self.transform(study.histories_q, n_rows_fallback=int(study.n_q))
        return tr_bf, va_bf, q_bf
