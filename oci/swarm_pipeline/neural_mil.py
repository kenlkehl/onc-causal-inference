"""Fold-honest Sharp Top-K + Max-Concept MIL note encoder (Tier 1 frozen & Tier 2 unfrozen).

Provides a narrow, task-adapted neural text bottleneck (`neural_mil`, ~30 dims) that plugs
cleanly into ``UnifiedCausalPipelineV35`` strictly inside each outer cross-fitting fold and
strictly aligned with V3.5's inner cross-fitting partition ``in_folds``.

Design & Leakage Guarantees:
1. Row-independent study chunk cache (``prepare_mil_chunk_cache``):
   - Pre-index notes only (``day <= 0``), sorted chronologically, split into 64-token chunks
     (12-token overlap), deduplicated per patient keeping the latest pre-index day -> exact
     same-day duplicate-burst invariance.
   - Zeroes temporal recency features when ``exclude_cadence=True``.
   - Frozen TinyOncBERT (6L/384d) encodes unique chunks once; optional pre-tokenization for
     Tier 2 non-LoRA unfrozen fine-tuning. Zero label access; content-digest verified.
2. Exact zero outer-validation, query-batch, and inner-fold leakage (``fit_transform_fold_mil``):
   - Receives ONLY ``tr_idx`` labels and V3.5's exact inner-fold assignment ``in_folds``.
   - For every inner fold ``m`` in ``in_folds``, trains strictly on ``itr = tr[in_folds != m]``
     (using an internal 90/10 train/early-stop split strictly inside ``itr`` -> never touches
     ``iva = tr[in_folds == m]``, ``va``, or ``q`` even for early stopping or top-K selection!).
   - With ``M_in = 5``, each inner model uses 80% of the outer training fold (e.g. 1,280 / 1,600
     rows on n=2,000, with 1,152 gradient rows + 128 early-stop rows per fit) vs. 50% (800).
   - Evaluates ``iva`` strictly out-of-fold and averages the ``M_in`` models on ``va`` and ``q``,
     using identical deterministic parameter initialization per outer fold so bottleneck axes
     stay aligned across inner folds without cross-fold leakage.
3. Supports ``binary``, ``continuous``, and ``rmst`` endpoints, plus both:
   - ``tier1_frozen``: Sharp Top-K gated attention + Max-Concept pooling on full 384d chunks
     (0% chunk dropout, no chunk-to-chunk self-attention, Stage A Nuisance + Stage B
     orthogonal Bernoulli DINA / Robinson R-loss).
   - ``tier2_unfrozen``: Fold-local Tier 1 selector picks top-K unique chunks per patient
     strictly inside each inner fold, then unfreezes the top TinyOncBERT transformer layers
     (non-LoRA; word embeddings frozen) with within-chunk token attention + Sharp MIL.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import math
import os
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.special import expit

from .neural_numeric import compute_encoder_weights_sha256
from .neural_text import DEFAULT_CLINICAL_ENCODER_PATH
from .schema import FactualStudy, PatientHistory

MILMode = Literal["tier1_frozen", "tier2_unfrozen"]

_WS_RE = re.compile(r"\s+")
_MIL_CACHE_LOCK = threading.Lock()
_MIL_STUDY_CACHE: OrderedDict[tuple[Any, ...], "MILStudyChunkCache"] = OrderedDict()
_MAX_MIL_STUDY_CACHE_ENTRIES = 4


@dataclass
class MILStudyChunkCache:
    """Row-independent cached chunk embeddings (and optional token IDs) for a study."""

    active: bool
    study_digest: str
    n_ctx: int
    n_q: int
    embed_dim: int
    exclude_cadence: bool
    model_path: str
    fallback_reason: str | None = None
    uniq_chunks: list[str] = field(default_factory=list)
    patient_chunk_ids: list[list[int]] = field(default_factory=list)
    patient_chunk_days: list[list[float]] = field(default_factory=list)
    chunk_embs_f16: np.ndarray | None = None
    tok_ids: np.ndarray | None = None
    tok_am: np.ndarray | None = None
    encode_time_s: float = 0.0


@dataclass
class FoldMILResult:
    """Strictly inner-OOF (on tr) and fold-averaged (on va, q) narrow MIL feature block."""

    Z_tr: np.ndarray
    Z_va: np.ndarray
    Z_q: np.ndarray
    feature_names: list[str]
    dina_accepted: bool = False
    mean_inner_epochs: float = 0.0
    fit_time_s: float = 0.0


def _empty_fold_mil(n_tr: int, n_va: int, n_q: int) -> FoldMILResult:
    return FoldMILResult(
        Z_tr=np.zeros((n_tr, 0), dtype=np.float64),
        Z_va=np.zeros((n_va, 0), dtype=np.float64),
        Z_q=np.zeros((n_q, 0), dtype=np.float64),
        feature_names=[],
        dina_accepted=False,
        mean_inner_epochs=0.0,
        fit_time_s=0.0,
    )


def _split_words_fallback(text: str, max_words: int = 48, overlap_words: int = 10) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    stride = max(1, max_words - min(overlap_words, max_words // 2))
    out: list[str] = []
    starts = list(range(0, len(words), stride))
    while len(starts) > 1 and starts[-2] + max_words >= len(words):
        starts.pop()
    for st in starts:
        out.append(" ".join(words[st : st + max_words]))
    return out


def _extract_patient_chunks(
    histories: Sequence[PatientHistory],
    tok: Any | None,
    *,
    max_length: int = 64,
    chunk_overlap: int = 12,
    max_chunks_per_patient: int = 1024,
) -> tuple[list[str], list[list[int]], list[list[float]]]:
    """Row-independent pre-index chunking with per-patient deduplication (exact burst invariance)."""
    inner_len = max(8, int(max_length) - 2)
    stride = max(1, inner_len - min(int(chunk_overlap), inner_len // 2))

    all_note_texts: list[str] = []
    note_text_to_id: dict[str, int] = {}
    patient_raw_notes: list[list[tuple[float, int]]] = []

    for h in histories:
        items: list[tuple[float, int, str]] = []
        for idx_n, note in enumerate(h.notes):
            day = float(note.day)
            if not math.isfinite(day) or day > 0.0:
                continue
            txt = _WS_RE.sub(" ", str(note.text or "")).strip()
            if not txt:
                continue
            items.append((day, idx_n, txt))
        items.sort(key=lambda x: (x[0], x[1]))
        p_notes: list[tuple[float, int]] = []
        for day, _, txt in items:
            nid = note_text_to_id.get(txt)
            if nid is None:
                nid = len(all_note_texts)
                note_text_to_id[txt] = nid
                all_note_texts.append(txt)
            p_notes.append((day, nid))
        patient_raw_notes.append(p_notes)

    note_chunks_text: list[list[str]] = [[] for _ in range(len(all_note_texts))]
    if tok is not None and all_note_texts:
        for off in range(0, len(all_note_texts), 4096):
            batch = all_note_texts[off : off + 4096]
            enc = tok(
                batch,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for bi, ids in enumerate(enc["input_ids"]):
                if not ids:
                    continue
                if len(ids) <= inner_len:
                    c_ids = [ids]
                else:
                    starts = list(range(0, len(ids), stride))
                    while len(starts) > 1 and starts[-2] + inner_len >= len(ids):
                        starts.pop()
                    c_ids = [ids[st : st + inner_len] for st in starts]
                note_chunks_text[off + bi] = tok.batch_decode(c_ids, skip_special_tokens=True)
    else:
        for nid, txt in enumerate(all_note_texts):
            note_chunks_text[nid] = _split_words_fallback(
                txt, max_words=max(12, inner_len - 8), overlap_words=min(12, chunk_overlap)
            )

    uniq_chunks: list[str] = []
    chunk_to_id: dict[str, int] = {}
    patient_chunk_ids: list[list[int]] = []
    patient_chunk_days: list[list[float]] = []

    for p_notes in patient_raw_notes:
        seen_day: dict[int, float] = {}
        order_ids: list[int] = []
        for day, nid in p_notes:
            for c_txt in note_chunks_text[nid]:
                c_clean = _WS_RE.sub(" ", c_txt).strip()
                if not c_clean:
                    continue
                cid = chunk_to_id.get(c_clean)
                if cid is None:
                    cid = len(uniq_chunks)
                    chunk_to_id[c_clean] = cid
                    uniq_chunks.append(c_clean)
                if cid not in seen_day:
                    order_ids.append(cid)
                    seen_day[cid] = day
                elif day > seen_day[cid]:
                    seen_day[cid] = day
        if len(order_ids) > max_chunks_per_patient:
            # Preserve both earliest (initial pathology/staging) and most recent chunks
            s_ord = sorted(order_ids, key=lambda c: (seen_day[c], uniq_chunks[c]))
            half = max_chunks_per_patient // 2
            order_ids = s_ord[:half] + s_ord[-(max_chunks_per_patient - half) :]
        if not order_ids:
            cid0 = chunk_to_id.get("")
            if cid0 is None:
                cid0 = len(uniq_chunks)
                chunk_to_id[""] = cid0
                uniq_chunks.append("")
            order_ids = [cid0]
            seen_day[cid0] = 0.0
        patient_chunk_ids.append(order_ids)
        patient_chunk_days.append([seen_day[c] for c in order_ids])

    return uniq_chunks, patient_chunk_ids, patient_chunk_days


def _resolve_torch_device(device: str) -> tuple[Any, bool]:
    import torch

    req = str(device or "auto").strip().lower()
    has_cuda = bool(torch.cuda.is_available())
    if req == "cpu":
        return torch.device("cpu"), False
    if req == "auto":
        return (torch.device("cuda:0"), True) if has_cuda else (torch.device("cpu"), False)
    if req.startswith("cuda"):
        return (torch.device(req), True) if has_cuda else (torch.device("cpu"), False)
    return torch.device("cpu"), False


def prepare_mil_chunk_cache(
    study: FactualStudy,
    *,
    model_path: str = DEFAULT_CLINICAL_ENCODER_PATH,
    device: str = "auto",
    max_length: int = 64,
    chunk_overlap: int = 12,
    max_chunks_per_patient: int = 1024,
    batch_size: int = 512,
    need_token_ids: bool = False,
    exclude_cadence: bool = False,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    use_cache: bool = True,
) -> MILStudyChunkCache:
    """Build a strictly row-independent chunk embedding cache for ``study`` (zero label access)."""
    digest = study.input_digest()
    cache_key: tuple[Any, ...] | None = None
    if use_cache and encode_fn is None:
        w_sha = compute_encoder_weights_sha256(model_path) or "missing_w"
        cache_key = (
            digest,
            str(model_path),
            w_sha,
            int(max_length),
            int(chunk_overlap),
            int(max_chunks_per_patient),
            bool(exclude_cadence),
        )
        with _MIL_CACHE_LOCK:
            hit = _MIL_STUDY_CACHE.get(cache_key)
            if hit is not None and ((not need_token_ids) or (hit.tok_ids is not None and hit.tok_am is not None)):
                _MIL_STUDY_CACHE.move_to_end(cache_key)
                return hit
    if study.histories_ctx is None or study.histories_q is None:
        return MILStudyChunkCache(
            active=False,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            fallback_reason="no_notes_in_study",
        )

    all_hists = list(study.histories_ctx) + list(study.histories_q)
    has_any_note = any(
        any(math.isfinite(float(nt.day)) and float(nt.day) <= 0.0 and str(nt.text or "").strip() for nt in h.notes)
        for h in all_hists
    )
    if not has_any_note:
        return MILStudyChunkCache(
            active=False,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            fallback_reason="no_preindex_notes",
        )

    t0 = time.perf_counter()
    if encode_fn is not None:
        uniq_chunks, p_cids, p_cdays = _extract_patient_chunks(
            all_hists,
            None,
            max_length=max_length,
            chunk_overlap=chunk_overlap,
            max_chunks_per_patient=max_chunks_per_patient,
        )
        raw_emb = np.asarray(encode_fn(uniq_chunks), dtype=np.float32)
        if raw_emb.ndim != 2 or raw_emb.shape[0] != len(uniq_chunks) or raw_emb.shape[1] < 1:
            raise ValueError(f"MIL encode_fn returned shape {raw_emb.shape}, expected ({len(uniq_chunks)}, D)")
        norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
        raw_emb = raw_emb / np.maximum(norms, 1e-12)
        return MILStudyChunkCache(
            active=True,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=int(raw_emb.shape[1]),
            exclude_cadence=bool(exclude_cadence),
            model_path="custom_encode_fn",
            uniq_chunks=uniq_chunks,
            patient_chunk_ids=p_cids,
            patient_chunk_days=p_cdays,
            chunk_embs_f16=raw_emb.astype(np.float16),
            encode_time_s=float(time.perf_counter() - t0),
        )

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        return MILStudyChunkCache(
            active=False,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            fallback_reason=f"missing_torch_or_transformers:{type(exc).__name__}",
        )

    try:
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    except Exception as exc:
        return MILStudyChunkCache(
            active=False,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            fallback_reason=f"tokenizer_load_failed:{type(exc).__name__}",
        )

    uniq_chunks, p_cids, p_cdays = _extract_patient_chunks(
        all_hists,
        tok,
        max_length=max_length,
        chunk_overlap=chunk_overlap,
        max_chunks_per_patient=max_chunks_per_patient,
    )

    dev, use_cuda = _resolve_torch_device(device)
    model = None
    try:
        model = AutoModel.from_pretrained(model_path, local_files_only=True).to(dev)
        model.eval()
        h_dim = int(model.config.hidden_size)
        out_f16 = np.zeros((len(uniq_chunks), h_dim), dtype=np.float16)

        order = sorted(range(len(uniq_chunks)), key=lambda i: (len(uniq_chunks[i]), i))
        with torch.inference_mode():
            for off in range(0, len(order), max(16, int(batch_size))):
                b_idx = order[off : off + max(16, int(batch_size))]
                b_txt = [uniq_chunks[i] for i in b_idx]
                enc = tok(
                    b_txt,
                    padding=True,
                    truncation=True,
                    max_length=int(max_length),
                    return_tensors="pt",
                )
                inp = enc["input_ids"].to(dev, non_blocking=use_cuda)
                am = enc["attention_mask"].to(dev, non_blocking=use_cuda)
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        hs = model(input_ids=inp, attention_mask=am).last_hidden_state
                else:
                    hs = model(input_ids=inp, attention_mask=am).last_hidden_state
                hs_f = hs.float()
                am_f = am.unsqueeze(-1).float()
                mean_v = (hs_f * am_f).sum(dim=1) / am_f.sum(dim=1).clamp_min(1.0)
                mean_v = F.normalize(mean_v, p=2, dim=-1)
                out_f16[b_idx] = mean_v.cpu().numpy().astype(np.float16)
    except Exception as exc:
        return MILStudyChunkCache(
            active=False,
            study_digest=digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            fallback_reason=f"encoder_failed:{type(exc).__name__}",
        )
    finally:
        if model is not None:
            del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    tok_ids: np.ndarray | None = None
    tok_am: np.ndarray | None = None
    if need_token_ids:
        n_u = len(uniq_chunks)
        pad_id = int(tok.pad_token_id or 0)
        tok_ids = np.full((n_u, int(max_length)), pad_id, dtype=np.int32)
        tok_am = np.zeros((n_u, int(max_length)), dtype=np.uint8)
        for off in range(0, n_u, 8192):
            hi = min(n_u, off + 8192)
            enc_t = tok(
                uniq_chunks[off:hi],
                padding="max_length",
                truncation=True,
                max_length=int(max_length),
                return_tensors="np",
            )
            tok_ids[off:hi] = enc_t["input_ids"].astype(np.int32)
            tok_am[off:hi] = enc_t["attention_mask"].astype(np.uint8)

    del tok
    gc.collect()
    res_cache = MILStudyChunkCache(
        active=True,
        study_digest=digest,
        n_ctx=study.n_ctx,
        n_q=study.n_q,
        embed_dim=int(out_f16.shape[1]),
        exclude_cadence=bool(exclude_cadence),
        model_path=str(model_path),
        uniq_chunks=uniq_chunks,
        patient_chunk_ids=p_cids,
        patient_chunk_days=p_cdays,
        chunk_embs_f16=out_f16,
        tok_ids=tok_ids,
        tok_am=tok_am,
        encode_time_s=float(time.perf_counter() - t0),
    )
    if cache_key is not None:
        with _MIL_CACHE_LOCK:
            _MIL_STUDY_CACHE[cache_key] = res_cache
            _MIL_STUDY_CACHE.move_to_end(cache_key)
            while len(_MIL_STUDY_CACHE) > _MAX_MIL_STUDY_CACHE_ENTRIES:
                _MIL_STUDY_CACHE.popitem(last=False)
    return res_cache


def _fold_chunk_mean(
    train_indices: np.ndarray,
    patient_chunk_ids: list[list[int]],
    chunk_embs_f16: np.ndarray,
) -> np.ndarray:
    tr_cids = sorted({cid for i in train_indices for cid in patient_chunk_ids[int(i)]})
    if not tr_cids:
        return np.zeros(chunk_embs_f16.shape[1], dtype=np.float32)
    acc = np.zeros(chunk_embs_f16.shape[1], dtype=np.float64)
    for off in range(0, len(tr_cids), 32768):
        acc += chunk_embs_f16[tr_cids[off : off + 32768]].astype(np.float64).sum(axis=0)
    return (acc / float(len(tr_cids))).astype(np.float32)


def _build_chunk_batch_tensors(
    indices: np.ndarray,
    patient_chunk_ids: list[list[int]],
    patient_chunk_days: list[list[float]],
    chunk_embs_f16: np.ndarray,
    mean_vec: np.ndarray,
    *,
    exclude_cadence: bool = False,
) -> tuple[Any, Any]:
    import torch

    n = len(indices)
    max_c = max(1, max(len(patient_chunk_ids[int(i)]) for i in indices))
    d = int(chunk_embs_f16.shape[1])
    X = np.zeros((n, max_c, d + 2), dtype=np.float32)
    M = np.zeros((n, max_c), dtype=bool)
    for r, idx in enumerate(indices):
        cids = patient_chunk_ids[int(idx)]
        days = patient_chunk_days[int(idx)]
        L = len(cids)
        X[r, :L, :d] = (chunk_embs_f16[cids].astype(np.float32) - mean_vec) * 4.0
        if not exclude_cadence:
            neg_d = np.maximum(0.0, -np.asarray(days, dtype=np.float32))
            X[r, :L, d] = np.exp(-neg_d / 90.0)
            X[r, :L, d + 1] = np.log1p(neg_d) / 6.0
        M[r, :L] = True
    return torch.from_numpy(X), torch.from_numpy(M)


def _build_token_batch_tensors(
    batch_indices: np.ndarray,
    sel_cids: list[list[int]],
    sel_days: list[list[float]],
    tok_ids_all: np.ndarray,
    tok_am_all: np.ndarray,
    device: Any,
    *,
    exclude_cadence: bool = False,
) -> tuple[Any, Any, Any, Any]:
    import torch

    B = len(batch_indices)
    K = max(1, max(len(sel_cids[int(i)]) for i in batch_indices))
    L = int(tok_ids_all.shape[1])
    ids_b = np.zeros((B, K, L), dtype=np.int64)
    am_b = np.zeros((B, K, L), dtype=np.int64)
    days_b = np.zeros((B, K, 2), dtype=np.float32)
    mask_b = np.zeros((B, K), dtype=bool)
    for r, idx in enumerate(batch_indices):
        cids = sel_cids[int(idx)]
        days = sel_days[int(idx)]
        n_c = len(cids)
        ids_b[r, :n_c] = tok_ids_all[cids]
        am_b[r, :n_c] = tok_am_all[cids]
        if not exclude_cadence:
            neg_d = np.maximum(0.0, -np.asarray(days, dtype=np.float32))
            days_b[r, :n_c, 0] = np.exp(-neg_d / 90.0)
            days_b[r, :n_c, 1] = np.log1p(neg_d) / 6.0
        mask_b[r, :n_c] = True
    use_nb = str(device).startswith("cuda")
    return (
        torch.from_numpy(ids_b).to(device, non_blocking=use_nb),
        torch.from_numpy(am_b).to(device, non_blocking=use_nb),
        torch.from_numpy(days_b).to(device, non_blocking=use_nb),
        torch.from_numpy(mask_b).to(device, non_blocking=use_nb),
    )


def _km_ipcw_rmst_targets(
    t_norm: np.ndarray, ev: np.ndarray, a_int: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local arm-wise Kaplan-Meier IPCW weights & capped survival targets strictly on train rows."""
    n = len(t_norm)
    y_t = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
    w_t = np.zeros(n, dtype=np.float64)
    for arm in (0, 1):
        ma = a_int == arm
        idx = np.where(ma)[0]
        if idx.size == 0:
            continue
        ta = y_t[idx]
        ea = (ev[idx] > 0)
        # Observed complete up to H: event occurred (ea) OR reached H (ta >= 1.0 - 1e-9)
        obs = ea | (ta >= 1.0 - 1e-9)
        # Estimate censoring survival G_c(t) = P(C >= t) on arm
        uniq_c = np.unique(ta[~obs])
        g_at_i = np.ones(idx.size, dtype=np.float64)
        if uniq_c.size > 0:
            g_cur = 1.0
            times_g = [0.0]
            vals_g = [1.0]
            for tc in uniq_c:
                n_risk = float(np.sum(ta >= tc))
                d_c = float(np.sum((~obs) & (ta == tc)))
                if n_risk > 0.0:
                    g_cur *= max(0.0, 1.0 - d_c / n_risk)
                times_g.append(float(tc))
                vals_g.append(float(g_cur))
            tg = np.asarray(times_g, dtype=np.float64)
            vg = np.asarray(vals_g, dtype=np.float64)
            pos = np.clip(np.searchsorted(tg, ta, side="right") - 1, 0, len(vg) - 1)
            g_at_i = np.maximum(vg[pos], 0.05)
        w_arm = np.where(obs, 1.0 / g_at_i, 0.0)
        mean_w = float(np.mean(w_arm[obs])) if bool(np.any(obs)) else 1.0
        w_t[idx] = w_arm / max(mean_w, 1e-6)
    return y_t, w_t


def _make_mil_modules():
    """Lazily define PyTorch MIL modules so importing neural_mil stays fast without torch overhead."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SharpTopKMILBackbone(nn.Module):
        def __init__(
            self,
            in_dim: int,
            n_heads: int = 8,
            top_k: int = 8,
            n_max_concepts: int = 16,
            bottleneck_dim: int = 16,
            feat_dropout: float = 0.30,
        ) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.top_k = top_k
            self.n_max_concepts = n_max_concepts
            self.drop = nn.Dropout(feat_dropout)
            self.chunk_proj = nn.Linear(in_dim, 64)
            self.chunk_norm = nn.LayerNorm(64)
            self.concept_det = nn.Linear(64, n_max_concepts)
            self.att_V = nn.Linear(64, 32)
            self.att_U = nn.Linear(64, 32)
            self.att_W = nn.Linear(32, n_heads, bias=False)
            self.log_beta = nn.Parameter(torch.full((n_heads,), math.log(3.0)))
            self.val_proj = nn.Linear(64, 4)
            comb_dim = n_max_concepts + n_heads * 4
            self.out_mlp = nn.Sequential(
                nn.Linear(comb_dim, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, C, _ = x.shape
            h = F.gelu(self.chunk_norm(self.chunk_proj(self.drop(x))))
            c_scores = self.concept_det(h).masked_fill(~mask.unsqueeze(-1), -1e4)
            z_max = c_scores.max(dim=1).values

            g = torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h))
            beta = torch.exp(self.log_beta).clamp(0.5, 20.0)
            logits = (self.att_W(g) * beta.view(1, 1, -1)).masked_fill(~mask.unsqueeze(-1), -1e4)
            k_eff = min(self.top_k, C)
            top_vals, top_idx = torch.topk(logits, k=k_eff, dim=1)
            top_w = F.softmax(top_vals, dim=1)
            top_valid = torch.gather(mask.unsqueeze(-1).expand(-1, -1, self.n_heads), 1, top_idx)
            top_w = top_w * top_valid.to(top_w.dtype)
            top_w = top_w / top_w.sum(dim=1, keepdim=True).clamp_min(1e-8)

            attn = torch.zeros_like(logits, dtype=top_w.dtype)
            attn.scatter_(1, top_idx, top_w)
            val = self.val_proj(h)
            z_att = torch.einsum("bck,bcd->bkd", attn, val).reshape(B, -1)
            b = self.out_mlp(torch.cat([z_max, z_att], dim=-1))
            return b, z_max, z_att, attn

    class SharpNuisanceMIL(nn.Module):
        def __init__(self, in_dim: int, bottleneck_dim: int = 16) -> None:
            super().__init__()
            self.backbone = SharpTopKMILBackbone(
                in_dim=in_dim, n_heads=8, top_k=8, n_max_concepts=16, bottleneck_dim=bottleneck_dim
            )
            self.head_e = nn.Linear(bottleneck_dim, 1)
            self.head_y0 = nn.Linear(bottleneck_dim, 1)
            self.head_y1 = nn.Linear(bottleneck_dim, 1)
            # Auxiliary branch-specific heads -> rotation-free canonical features separating max vs attention!
            self.max_heads = nn.Linear(16, 3)
            self.att_heads = nn.Linear(32, 3)

        def forward(self, x: torch.Tensor, mask: torch.Tensor):
            b, z_max, z_att, attn = self.backbone(x, mask)
            le = self.head_e(b).squeeze(-1)
            ly0 = self.head_y0(b).squeeze(-1)
            ly1 = self.head_y1(b).squeeze(-1)
            br_max = self.max_heads(z_max)  # (B, 3): e, y0, y1
            br_att = self.att_heads(z_att)  # (B, 3): e, y0, y1
            return le, ly0, ly1, br_max, br_att, b, attn

    class SharpEffectMIL(nn.Module):
        def __init__(self, in_dim: int, init_delta0: float = 0.0) -> None:
            super().__init__()
            self.backbone = SharpTopKMILBackbone(
                in_dim=in_dim, n_heads=4, top_k=6, n_max_concepts=8, bottleneck_dim=6, feat_dropout=0.40
            )
            self.delta_head = nn.Linear(6, 1, bias=False)
            nn.init.zeros_(self.delta_head.weight)
            self.delta0 = nn.Parameter(torch.tensor(float(init_delta0), dtype=torch.float32))

        def forward(self, x: torch.Tensor, mask: torch.Tensor):
            b, _, _, attn = self.backbone(x, mask)
            return self.delta0 + self.delta_head(b).squeeze(-1), b, attn

    class UnfrozenTinyOncBertNuisanceMIL(nn.Module):
        def __init__(self, model_path: str, unfreeze_layers: int = 6, bottleneck_dim: int = 16) -> None:
            super().__init__()
            from transformers import AutoModel

            self.bert = AutoModel.from_pretrained(model_path, local_files_only=True)
            for p in self.bert.parameters():
                p.requires_grad = False
            layers = self.bert.encoder.layer
            n_l = len(layers)
            for layer in layers[max(0, n_l - int(unfreeze_layers)) :]:
                for p in layer.parameters():
                    p.requires_grad = True
            if getattr(self.bert, "pooler", None) is not None:
                for p in self.bert.pooler.parameters():
                    p.requires_grad = False
            h_dim = int(self.bert.config.hidden_size)
            self.tok_attn = nn.Linear(h_dim, 1)
            self.backbone = SharpTopKMILBackbone(
                in_dim=2 * h_dim + 2, n_heads=8, top_k=8, n_max_concepts=16, bottleneck_dim=bottleneck_dim, feat_dropout=0.25
            )
            self.head_e = nn.Linear(bottleneck_dim, 1)
            self.head_y0 = nn.Linear(bottleneck_dim, 1)
            self.head_y1 = nn.Linear(bottleneck_dim, 1)
            self.max_heads = nn.Linear(16, 3)
            self.att_heads = nn.Linear(32, 3)

        def forward(
            self,
            chunk_ids_3d: torch.Tensor,
            chunk_am_3d: torch.Tensor,
            chunk_days_2d: torch.Tensor,
            chunk_mask_2d: torch.Tensor,
        ):
            B, K, L = chunk_ids_3d.shape
            valid_flat = chunk_mask_2d.reshape(-1)
            flat_ids = chunk_ids_3d.reshape(B * K, L)[valid_flat]
            flat_am = chunk_am_3d.reshape(B * K, L)[valid_flat]
            max_l = max(2, min(L, int(flat_am.sum(dim=1).max().item()))) if flat_am.numel() > 0 else 2
            hs = self.bert(input_ids=flat_ids[:, :max_l], attention_mask=flat_am[:, :max_l]).last_hidden_state
            am_b = flat_am[:, :max_l] > 0
            am_f = am_b.unsqueeze(-1).to(hs.dtype)
            mean_v = (hs * am_f).sum(dim=1) / am_f.sum(dim=1).clamp_min(1.0)
            t_logits = self.tok_attn(hs).squeeze(-1).masked_fill(~am_b, -1e4)
            t_w = F.softmax(t_logits, dim=-1).unsqueeze(-1)
            att_v = (hs * t_w).sum(dim=1)
            emb_valid = torch.cat(
                [F.normalize(mean_v.float(), p=2, dim=-1), F.normalize(att_v.float(), p=2, dim=-1)], dim=-1
            ) * 3.0
            H2 = emb_valid.shape[-1]
            emb_3d = emb_valid.new_zeros((B * K, H2))
            emb_3d[valid_flat] = emb_valid
            x_in = torch.cat([emb_3d.view(B, K, H2), chunk_days_2d.to(emb_3d.dtype)], dim=-1)
            b, z_max, z_att, attn = self.backbone(x_in, chunk_mask_2d)
            return (
                self.head_e(b).squeeze(-1),
                self.head_y0(b).squeeze(-1),
                self.head_y1(b).squeeze(-1),
                self.max_heads(z_max),
                self.att_heads(z_att),
                b,
                attn,
            )

    return SharpNuisanceMIL, SharpEffectMIL, UnfrozenTinyOncBertNuisanceMIL


def _nuisance_loss_torch(
    le, ly0, ly1, br_max, br_att, Ab, Yb, Wb, outcome_type: str
):
    import torch.nn.functional as F

    def _core(e_l, y0_l, y1_l):
        loss_e = F.binary_cross_entropy_with_logits(e_l, Ab)
        m0 = Ab < 0.5
        m1 = ~m0
        if outcome_type == "binary":
            l0 = F.binary_cross_entropy_with_logits(y0_l[m0], Yb[m0]) if bool(m0.any()) else loss_e.new_tensor(0.0)
            l1 = F.binary_cross_entropy_with_logits(y1_l[m1], Yb[m1]) if bool(m1.any()) else loss_e.new_tensor(0.0)
        elif outcome_type == "rmst":
            w0 = Wb[m0]
            w1 = Wb[m1]
            l0 = (
                ((y0_l[m0] - Yb[m0]) ** 2 * w0).sum() / w0.sum().clamp_min(1e-6)
                if bool(m0.any()) and float(w0.sum().item()) > 1e-6
                else loss_e.new_tensor(0.0)
            )
            l1 = (
                ((y1_l[m1] - Yb[m1]) ** 2 * w1).sum() / w1.sum().clamp_min(1e-6)
                if bool(m1.any()) and float(w1.sum().item()) > 1e-6
                else loss_e.new_tensor(0.0)
            )
        else:
            l0 = F.mse_loss(y0_l[m0], Yb[m0]) if bool(m0.any()) else loss_e.new_tensor(0.0)
            l1 = F.mse_loss(y1_l[m1], Yb[m1]) if bool(m1.any()) else loss_e.new_tensor(0.0)
        return loss_e + 0.5 * (l0 + l1)

    main_l = _core(le, ly0, ly1)
    # Auxiliary supervision (weight 0.15) keeps branch-specific heads calibrated & rotation-free
    aux_l = 0.15 * (_core(br_max[:, 0], br_max[:, 1], br_max[:, 2]) + _core(br_att[:, 0], br_att[:, 1], br_att[:, 2]))
    return main_l + aux_l


def _split_train_early_stop(a_sub: np.ndarray, seed: int, val_frac: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Arm-stratified 90/10 train/early-stop split strictly inside itr (symmetric under A <-> 1-A)."""
    n = len(a_sub)
    if n < 20:
        return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    tr_l: list[int] = []
    va_l: list[int] = []
    for arm in (0, 1):
        idx = np.where(a_sub == arm)[0]
        perm = idx[rng.permutation(len(idx))]
        n_v = max(2, int(round(val_frac * len(perm))))
        n_v = min(n_v, max(1, len(perm) - 2))
        va_l.extend(perm[:n_v].tolist())
        tr_l.extend(perm[n_v:].tolist())
    return np.sort(np.asarray(tr_l, dtype=np.int64)), np.sort(np.asarray(va_l, dtype=np.int64))


def _train_tier1_nuisance_model(
    SharpNuisanceMIL: Any,
    tr_global: np.ndarray,
    es_global: np.ndarray,
    a_all: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    outcome_type: str,
    cache: MILStudyChunkCache,
    mean_vec: np.ndarray,
    *,
    device: Any,
    init_seed: int,
    shuffle_seed: int,
    max_epochs: int = 32,
    patience: int = 7,
    batch_size: int = 48,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
) -> tuple[Any, int]:
    import torch

    assert cache.chunk_embs_f16 is not None
    torch.manual_seed(init_seed)
    model = SharpNuisanceMIL(in_dim=cache.embed_dim + 2, bottleneck_dim=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=lr * 0.05)

    rng = np.random.default_rng(shuffle_seed)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    epochs_ran = 0

    for ep in range(1, max_epochs + 1):
        epochs_ran = ep
        model.train()
        perm = tr_global[rng.permutation(len(tr_global))]
        for off in range(0, len(perm), batch_size):
            b_idx = perm[off : off + batch_size]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            Ab = torch.from_numpy(a_all[b_idx].astype(np.float32)).to(device)
            Yb = torch.from_numpy(y_all[b_idx].astype(np.float32)).to(device)
            Wb = torch.from_numpy(w_all[b_idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            le, ly0, ly1, br_max, br_att, _, _ = model(Xb, Mb)
            loss = _nuisance_loss_torch(le, ly0, ly1, br_max, br_att, Ab, Yb, Wb, outcome_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for off in range(0, len(es_global), 64):
                vb = es_global[off : off + 64]
                Xv, Mv = _build_chunk_batch_tensors(
                    vb, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                    exclude_cadence=cache.exclude_cadence,
                )
                Xv, Mv = Xv.to(device), Mv.to(device)
                Av = torch.from_numpy(a_all[vb].astype(np.float32)).to(device)
                Yv = torch.from_numpy(y_all[vb].astype(np.float32)).to(device)
                Wv = torch.from_numpy(w_all[vb].astype(np.float32)).to(device)
                lev, ly0v, ly1v, bm, ba, _, _ = model(Xv, Mv)
                vl = float(_nuisance_loss_torch(lev, ly0v, ly1v, bm, ba, Av, Yv, Wv, outcome_type).item())
                val_sum += vl * len(vb)
                val_n += len(vb)
        v_loss = val_sum / max(val_n, 1)
        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, epochs_ran


def _predict_tier1_nuisance_model(
    model: Any,
    indices: np.ndarray,
    cache: MILStudyChunkCache,
    mean_vec: np.ndarray,
    *,
    device: Any,
) -> dict[str, np.ndarray]:
    import torch

    assert cache.chunk_embs_f16 is not None
    model.eval()
    n = len(indices)
    le_o = np.zeros(n, dtype=np.float64)
    ly0_o = np.zeros(n, dtype=np.float64)
    ly1_o = np.zeros(n, dtype=np.float64)
    bm_o = np.zeros((n, 3), dtype=np.float64)
    ba_o = np.zeros((n, 3), dtype=np.float64)
    b_o = np.zeros((n, 16), dtype=np.float64)
    with torch.inference_mode():
        for off in range(0, n, 64):
            b_idx = indices[off : off + 64]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            le, ly0, ly1, bm, ba, b, _ = model(Xb, Mb)
            sl = slice(off, off + len(b_idx))
            le_o[sl] = le.cpu().numpy()
            ly0_o[sl] = ly0.cpu().numpy()
            ly1_o[sl] = ly1.cpu().numpy()
            bm_o[sl] = bm.cpu().numpy()
            ba_o[sl] = ba.cpu().numpy()
            b_o[sl] = b.cpu().numpy()
    return {"le": le_o, "ly0": ly0_o, "ly1": ly1_o, "br_max": bm_o, "br_att": ba_o, "b": b_o}


def _select_top_k_chunks_using_model(
    nuis_model: Any,
    indices: np.ndarray,
    cache: MILStudyChunkCache,
    mean_vec: np.ndarray,
    *,
    k_total: int = 32,
    device: Any,
) -> tuple[list[list[int]], list[list[float]]]:
    import torch
    import torch.nn.functional as F

    assert cache.chunk_embs_f16 is not None
    nuis_model.eval()
    sel_cids: list[list[int]] = []
    sel_days: list[list[float]] = []
    with torch.inference_mode():
        for off in range(0, len(indices), 64):
            b_idx = indices[off : off + 64]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            bb = nuis_model.backbone
            h = F.gelu(bb.chunk_norm(bb.chunk_proj(Xb)))
            c_sc_np = bb.concept_det(h).masked_fill(~Mb.unsqueeze(-1), -1e4).cpu().numpy()
            _, _, _, attn = bb(Xb, Mb)
            attn_np = attn.max(dim=-1).values.cpu().numpy()

            for r, pid in enumerate(b_idx):
                cids = cache.patient_chunk_ids[int(pid)]
                days = cache.patient_chunk_days[int(pid)]
                L = len(cids)
                if L <= k_total:
                    sel_cids.append(list(cids))
                    sel_days.append(list(days))
                    continue
                picked: list[int] = []
                seen: set[int] = set()
                for j in range(c_sc_np.shape[2]):
                    pos = int(np.argmax(c_sc_np[r, :L, j]))
                    if pos not in seen and len(picked) < k_total:
                        seen.add(pos)
                        picked.append(pos)
                for pos in np.argsort(-attn_np[r, :L]):
                    if len(picked) >= k_total:
                        break
                    pi = int(pos)
                    if pi not in seen:
                        seen.add(pi)
                        picked.append(pi)
                picked.sort(key=lambda p: (days[p], p))
                sel_cids.append([cids[p] for p in picked])
                sel_days.append([days[p] for p in picked])
    return sel_cids, sel_days


def _train_tier2_unfrozen_nuisance_model(
    UnfrozenCls: Any,
    tr_loc: np.ndarray,
    es_loc: np.ndarray,
    sel_cids_all: list[list[int]],
    sel_days_all: list[list[float]],
    a_global_for_sel: np.ndarray,
    y_global_for_sel: np.ndarray,
    w_global_for_sel: np.ndarray,
    outcome_type: str,
    cache: MILStudyChunkCache,
    *,
    device: Any,
    unfreeze_layers: int = 6,
    init_seed: int,
    shuffle_seed: int,
    max_epochs: int = 10,
    patience: int = 3,
    batch_size: int = 16,
) -> tuple[Any, int]:
    import torch

    assert cache.tok_ids is not None and cache.tok_am is not None
    use_cuda = str(device).startswith("cuda")
    torch.manual_seed(init_seed)
    model = UnfrozenCls(cache.model_path, unfreeze_layers=unfreeze_layers, bottleneck_dim=16).to(device)
    bert_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bert.")]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bert.")]
    opt = torch.optim.AdamW(
        [
            {"params": bert_p, "lr": 3.5e-5, "weight_decay": 0.05},
            {"params": head_p, "lr": 1.5e-3, "weight_decay": 0.05},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=2e-6)

    rng = np.random.default_rng(shuffle_seed)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    epochs_ran = 0

    for ep in range(1, max_epochs + 1):
        epochs_ran = ep
        model.train()
        perm = tr_loc[rng.permutation(len(tr_loc))]
        for off in range(0, len(perm), batch_size):
            b_idx = perm[off : off + batch_size]
            ids_b, am_b, days_b, mask_b = _build_token_batch_tensors(
                b_idx, sel_cids_all, sel_days_all, cache.tok_ids, cache.tok_am, device,
                exclude_cadence=cache.exclude_cadence,
            )
            Ab = torch.from_numpy(a_global_for_sel[b_idx].astype(np.float32)).to(device)
            Yb = torch.from_numpy(y_global_for_sel[b_idx].astype(np.float32)).to(device)
            Wb = torch.from_numpy(w_global_for_sel[b_idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            if use_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    le, ly0, ly1, bm, ba, _, _ = model(ids_b, am_b, days_b, mask_b)
                    loss = _nuisance_loss_torch(
                        le.float(), ly0.float(), ly1.float(), bm.float(), ba.float(), Ab, Yb, Wb, outcome_type
                    )
            else:
                le, ly0, ly1, bm, ba, _, _ = model(ids_b, am_b, days_b, mask_b)
                loss = _nuisance_loss_torch(le, ly0, ly1, bm, ba, Ab, Yb, Wb, outcome_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for off in range(0, len(es_loc), 32):
                vb = es_loc[off : off + 32]
                ids_v, am_v, days_v, mask_v = _build_token_batch_tensors(
                    vb, sel_cids_all, sel_days_all, cache.tok_ids, cache.tok_am, device,
                    exclude_cadence=cache.exclude_cadence,
                )
                Av = torch.from_numpy(a_global_for_sel[vb].astype(np.float32)).to(device)
                Yv = torch.from_numpy(y_global_for_sel[vb].astype(np.float32)).to(device)
                Wv = torch.from_numpy(w_global_for_sel[vb].astype(np.float32)).to(device)
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lev, ly0v, ly1v, bm, ba, _, _ = model(ids_v, am_v, days_v, mask_v)
                else:
                    lev, ly0v, ly1v, bm, ba, _, _ = model(ids_v, am_v, days_v, mask_v)
                vl = float(
                    _nuisance_loss_torch(
                        lev.float(), ly0v.float(), ly1v.float(), bm.float(), ba.float(), Av, Yv, Wv, outcome_type
                    ).item()
                )
                val_sum += vl * len(vb)
                val_n += len(vb)
        v_loss = val_sum / max(val_n, 1)
        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, epochs_ran


def _predict_tier2_unfrozen_nuisance_model(
    model: Any,
    loc_indices: np.ndarray,
    sel_cids_all: list[list[int]],
    sel_days_all: list[list[float]],
    cache: MILStudyChunkCache,
    *,
    device: Any,
) -> dict[str, np.ndarray]:
    import torch

    assert cache.tok_ids is not None and cache.tok_am is not None
    use_cuda = str(device).startswith("cuda")
    model.eval()
    n = len(loc_indices)
    le_o = np.zeros(n, dtype=np.float64)
    ly0_o = np.zeros(n, dtype=np.float64)
    ly1_o = np.zeros(n, dtype=np.float64)
    bm_o = np.zeros((n, 3), dtype=np.float64)
    ba_o = np.zeros((n, 3), dtype=np.float64)
    b_o = np.zeros((n, 16), dtype=np.float64)
    with torch.inference_mode():
        for off in range(0, n, 32):
            b_idx = loc_indices[off : off + 32]
            ids_b, am_b, days_b, mask_b = _build_token_batch_tensors(
                b_idx, sel_cids_all, sel_days_all, cache.tok_ids, cache.tok_am, device,
                exclude_cadence=cache.exclude_cadence,
            )
            if use_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    le, ly0, ly1, bm, ba, b, _ = model(ids_b, am_b, days_b, mask_b)
            else:
                le, ly0, ly1, bm, ba, b, _ = model(ids_b, am_b, days_b, mask_b)
            sl = slice(off, off + len(b_idx))
            le_o[sl] = le.float().cpu().numpy()
            ly0_o[sl] = ly0.float().cpu().numpy()
            ly1_o[sl] = ly1.float().cpu().numpy()
            bm_o[sl] = bm.float().cpu().numpy()
            ba_o[sl] = ba.float().cpu().numpy()
            b_o[sl] = b.float().cpu().numpy()
    return {"le": le_o, "ly0": ly0_o, "ly1": ly1_o, "br_max": bm_o, "br_att": ba_o, "b": b_o}


def _train_stage_b_effect_mil(
    SharpEffectMIL: Any,
    tr_global: np.ndarray,
    es_global: np.ndarray,
    a_all: np.ndarray,
    y_all: np.ndarray,
    e_hat_all: np.ndarray,
    m0_hat_all: np.ndarray,
    m1_hat_all: np.ndarray,
    outcome_type: str,
    cache: MILStudyChunkCache,
    mean_vec: np.ndarray,
    *,
    device: Any,
    init_seed: int,
    shuffle_seed: int,
    max_epochs: int = 28,
    patience: int = 6,
    batch_size: int = 48,
) -> tuple[Any, bool]:
    """Fit Stage B orthogonal Bernoulli DINA (binary) or Robinson R-loss (continuous) Sharp MIL."""
    import torch
    import torch.nn.functional as F

    assert cache.chunk_embs_f16 is not None
    if outcome_type == "binary":
        from oci.models.dina import constant_effect as dina_const
        from oci.models.dina import loss as dina_loss_np
        from oci.models.dina import nuisances as dina_nuis

        dn_tr = dina_nuis(
            np.clip(e_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
            np.clip(m0_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
            np.clip(m1_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
        )
        dn_es = dina_nuis(
            np.clip(e_hat_all[es_global], 1e-4, 1.0 - 1e-4),
            np.clip(m0_hat_all[es_global], 1e-4, 1.0 - 1e-4),
            np.clip(m1_hat_all[es_global], 1e-4, 1.0 - 1e-4),
        )
        try:
            d0 = dina_const(y_all[tr_global], a_all[tr_global], dn_tr["a"], dn_tr["nu"])
        except ValueError:
            d0 = 0.0
        es_const = float(dina_loss_np(y_all[es_global], a_all[es_global], dn_es["a"], dn_es["nu"], d0).mean())
        a_dina_full = np.zeros(len(a_all), dtype=np.float32)
        nu_dina_full = np.zeros(len(a_all), dtype=np.float32)
        a_dina_full[tr_global] = dn_tr["a"].astype(np.float32)
        nu_dina_full[tr_global] = dn_tr["nu"].astype(np.float32)
        a_dina_full[es_global] = dn_es["a"].astype(np.float32)
        nu_dina_full[es_global] = dn_es["nu"].astype(np.float32)
    else:
        # Robinson orthogonal R-loss for continuous / RMST
        e_c = np.clip(e_hat_all, 0.02, 0.98)
        m_c = e_c * m1_hat_all + (1.0 - e_c) * m0_hat_all
        w_res = (a_all - e_c).astype(np.float64)
        y_res = (y_all - m_c).astype(np.float64)
        denom = float(np.sum(w_res[tr_global] ** 2))
        d0 = float(np.sum(w_res[tr_global] * y_res[tr_global]) / max(denom, 1e-6))
        es_const = float(np.mean((y_res[es_global] - w_res[es_global] * d0) ** 2))
        a_dina_full = w_res.astype(np.float32)
        nu_dina_full = y_res.astype(np.float32)

    torch.manual_seed(init_seed)
    model = SharpEffectMIL(in_dim=cache.embed_dim + 2, init_delta0=d0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=1e-4)

    rng = np.random.default_rng(shuffle_seed)
    best_val = es_const
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    accepted = False
    no_imp = 0

    for _ep in range(1, max_epochs + 1):
        model.train()
        perm = tr_global[rng.permutation(len(tr_global))]
        for off in range(0, len(perm), batch_size):
            b_idx = perm[off : off + batch_size]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            opt.zero_grad(set_to_none=True)
            delta_b, _, _ = model(Xb, Mb)
            if outcome_type == "binary":
                Ab = torch.from_numpy(a_all[b_idx].astype(np.float32)).to(device)
                Yb = torch.from_numpy(y_all[b_idx].astype(np.float32)).to(device)
                ab = torch.from_numpy(a_dina_full[b_idx]).to(device)
                nub = torch.from_numpy(nu_dina_full[b_idx]).to(device)
                loss = F.binary_cross_entropy_with_logits(nub + (Ab - ab) * delta_b, Yb)
            else:
                wb = torch.from_numpy(a_dina_full[b_idx]).to(device)
                yrb = torch.from_numpy(nu_dina_full[b_idx]).to(device)
                loss = torch.mean((yrb - wb * delta_b) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        dv_l: list[np.ndarray] = []
        with torch.inference_mode():
            for off in range(0, len(es_global), 64):
                vb = es_global[off : off + 64]
                Xv, Mv = _build_chunk_batch_tensors(
                    vb, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                    exclude_cadence=cache.exclude_cadence,
                )
                Xv, Mv = Xv.to(device), Mv.to(device)
                dv, _, _ = model(Xv, Mv)
                dv_l.append(dv.cpu().numpy())
        dv_all = np.concatenate(dv_l)
        if outcome_type == "binary":
            from oci.models.dina import loss as dina_loss_np

            v_loss = float(
                dina_loss_np(y_all[es_global], a_all[es_global], a_dina_full[es_global], nu_dina_full[es_global], dv_all).mean()
            )
        else:
            v_loss = float(np.mean((nu_dina_full[es_global] - a_dina_full[es_global] * dv_all) ** 2))
        if v_loss < best_val - 2e-4:
            best_val = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            accepted = True
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, accepted


def _predict_stage_b_effect_mil(
    model: Any,
    indices: np.ndarray,
    cache: MILStudyChunkCache,
    mean_vec: np.ndarray,
    *,
    device: Any,
) -> np.ndarray:
    import torch

    assert cache.chunk_embs_f16 is not None
    model.eval()
    out = np.zeros(len(indices), dtype=np.float64)
    with torch.inference_mode():
        for off in range(0, len(indices), 64):
            b_idx = indices[off : off + 64]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx, cache.patient_chunk_ids, cache.patient_chunk_days, cache.chunk_embs_f16, mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            dv, _, _ = model(Xb, Mb)
            out[off : off + len(b_idx)] = dv.cpu().numpy()
    return out


def _assemble_mil_feature_matrix(
    pred: dict[str, np.ndarray],
    eff_delta: np.ndarray,
    outcome_type: str,
) -> tuple[np.ndarray, list[str]]:
    """Assemble 30 canonical + same-init bottleneck columns (all finite, clipped to [-10, 10])."""
    le = np.clip(pred["le"], -10.0, 10.0)
    pe = expit(le)
    ly0 = np.clip(pred["ly0"], -10.0, 10.0)
    ly1 = np.clip(pred["ly1"], -10.0, 10.0)
    if outcome_type == "binary":
        m0 = expit(ly0)
        m1 = expit(ly1)
        from oci.models.dina import counterfactuals as dina_cf
        from oci.models.dina import nuisances as dina_nuis

        dn = dina_nuis(np.clip(pe, 1e-4, 1.0 - 1e-4), np.clip(m0, 1e-4, 1.0 - 1e-4), np.clip(m1, 1e-4, 1.0 - 1e-4))
        c0, c1 = dina_cf(np.clip(eff_delta, -10.0, 10.0), dn["a"], dn["nu"])
        eff_cate = c1 - c0
    else:
        m0 = ly0
        m1 = ly1
        eff_cate = np.clip(eff_delta, -10.0, 10.0)
    prog = 0.5 * (m0 + m1)
    t_diff = m1 - m0
    br_max = np.clip(pred["br_max"], -10.0, 10.0)
    br_att = np.clip(pred["br_att"], -10.0, 10.0)
    b = np.clip(pred["b"], -10.0, 10.0)
    mat = np.column_stack(
        [
            le, pe, m0, m1, prog, t_diff,
            br_max, br_att,
            np.clip(eff_delta, -10.0, 10.0), np.clip(eff_cate, -10.0, 10.0),
            b,
        ]
    ).astype(np.float64)
    mat = np.where(np.isfinite(mat), mat, 0.0)
    names = [
        "mil__logit_e", "mil__prob_e", "mil__mu0", "mil__mu1", "mil__prog", "mil__t_diff",
        "mil__max_e", "mil__max_y0", "mil__max_y1",
        "mil__att_e", "mil__att_y0", "mil__att_y1",
        "mil__eff_delta", "mil__eff_cate",
    ] + [f"mil__b{j:02d}" for j in range(b.shape[1])]
    return mat, names


def fit_transform_fold_mil(
    cache: MILStudyChunkCache,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    a_tr_int: np.ndarray,
    y_tr_raw: np.ndarray,
    outcome_type: str,
    in_folds: np.ndarray,
    *,
    t_tr_norm: np.ndarray | None = None,
    ev_tr: np.ndarray | None = None,
    mode: MILMode = "tier1_frozen",
    device: str = "auto",
    top_k_chunks: int = 32,
    unfreeze_layers: int = 6,
    max_epochs_tier1: int = 32,
    max_epochs_tier2: int = 10,
    seed: int = 0,
    fold_k: int = 0,
) -> FoldMILResult:
    """Fit Sharp MIL strictly on ``tr_idx`` aligned with V3.5's exact inner partition ``in_folds``.

    Guarantees EXACT 0.0 leakage:
      - from ``va_idx`` or ``query`` into ``tr_idx`` (or from ``query`` into ``va_idx``), AND
      - from any inner fold ``in_folds == m`` into the MIL features attached to ``tr_idx[in_folds == m]``.
    """
    n_tr, n_va, n_q = len(tr_idx), len(va_idx), int(cache.n_q)
    if (not cache.active) or cache.chunk_embs_f16 is None or n_tr < 24:
        return _empty_fold_mil(n_tr, n_va, n_q)
    if int(np.sum(a_tr_int == 0)) < 4 or int(np.sum(a_tr_int == 1)) < 4:
        return _empty_fold_mil(n_tr, n_va, n_q)

    t0 = time.perf_counter()
    import torch

    dev, use_cuda = _resolve_torch_device(device)
    SharpNuisanceMIL, SharpEffectMIL, UnfrozenCls = _make_mil_modules()
    use_tier2 = (mode == "tier2_unfrozen") and (cache.tok_ids is not None) and (cache.tok_am is not None)

    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    va_idx = np.asarray(va_idx, dtype=np.int64)
    q_idx = np.arange(cache.n_ctx, cache.n_ctx + n_q, dtype=np.int64)
    in_folds = np.asarray(in_folds, dtype=np.int64)
    uniq_in = np.unique(in_folds)
    n_in = len(uniq_in)

    # Prepare global-indexed arrays populated ONLY on tr_idx (never touching va or q!)
    n_total = cache.n_ctx + n_q
    a_full = np.zeros(n_total, dtype=np.int64)
    a_full[tr_idx] = np.asarray(a_tr_int, dtype=np.int64)

    y_tr_f = np.asarray(y_tr_raw, dtype=np.float64)
    w_tr_f = np.ones(n_tr, dtype=np.float64)
    if outcome_type == "rmst" and t_tr_norm is not None and ev_tr is not None:
        y_tr_f, w_tr_f = _km_ipcw_rmst_targets(
            np.asarray(t_tr_norm, dtype=np.float64),
            np.asarray(ev_tr, dtype=np.int8),
            np.asarray(a_tr_int, dtype=np.int64),
        )
    elif outcome_type == "continuous":
        # Strictly fold-local scaling inside each inner fold below; store raw on tr_idx
        pass

    y_full = np.zeros(n_total, dtype=np.float64)
    w_full = np.zeros(n_total, dtype=np.float64)
    y_full[tr_idx] = y_tr_f
    w_full[tr_idx] = w_tr_f

    # Shared deterministic init seed across inner folds m -> preserves bottleneck mode alignment!
    init_seed_nuis = int(seed * 97 + fold_k * 1009 + 701)
    init_seed_eff = int(seed * 97 + fold_k * 1009 + 1907)

    # Accumulators: strictly inner-OOF on tr_idx, and M_in-averaged on va_idx and q_idx
    tr_preds = {
        "le": np.zeros(n_tr, dtype=np.float64),
        "ly0": np.zeros(n_tr, dtype=np.float64),
        "ly1": np.zeros(n_tr, dtype=np.float64),
        "br_max": np.zeros((n_tr, 3), dtype=np.float64),
        "br_att": np.zeros((n_tr, 3), dtype=np.float64),
        "b": np.zeros((n_tr, 16), dtype=np.float64),
    }
    va_preds = {k: np.zeros((n_va, *v.shape[1:]), dtype=np.float64) for k, v in tr_preds.items()}
    q_preds = {k: np.zeros((n_q, *v.shape[1:]), dtype=np.float64) for k, v in tr_preds.items()}

    # Stage A: M_in-fold inner cross-fitting aligned with V3.5's exact in_folds!
    # Every inner fold trains on (M_in - 1)/M_in of tr_idx (80% = 1,280 rows at M_in=5!).
    ep_counts: list[int] = []
    # Also retain strictly inner-fold-specific Stage B effect predictions
    tr_eff_delta = np.zeros(n_tr, dtype=np.float64)
    va_eff_delta = np.zeros(n_va, dtype=np.float64)
    q_eff_delta = np.zeros(n_q, dtype=np.float64)
    any_dina_acc = False

    # Keep per-inner-fold normalized y stats for continuous outcomes
    # Note: for continuous outcomes, standardize Y strictly on itr_m (never iva_m!)
    for m_pos, m in enumerate(uniq_in):
        itr_loc = np.where(in_folds != m)[0]
        iva_loc = np.where(in_folds == m)[0]
        itr_glob = tr_idx[itr_loc]
        iva_glob = tr_idx[iva_loc]

        y_work_full = y_full.copy()
        w_work_full = w_full.copy()
        if outcome_type == "continuous":
            mu_y = float(np.mean(y_tr_f[itr_loc]))
            sd_y = max(float(np.std(y_tr_f[itr_loc])), 1e-6)
            y_work_full[itr_glob] = (y_tr_f[itr_loc] - mu_y) / sd_y
        elif outcome_type == "rmst" and t_tr_norm is not None and ev_tr is not None:
            # Recompute KM IPCW weights strictly inside itr_loc -> zero leakage from iva_loc!
            y_sub, w_sub = _km_ipcw_rmst_targets(
                np.asarray(t_tr_norm, dtype=np.float64)[itr_loc],
                np.asarray(ev_tr, dtype=np.int8)[itr_loc],
                np.asarray(a_tr_int, dtype=np.int64)[itr_loc],
            )
            y_work_full[itr_glob] = y_sub
            w_work_full[itr_glob] = w_sub

        # 90/10 train/early-stop split strictly inside itr_loc (never touches iva_loc!)
        sub_tr_i, sub_es_i = _split_train_early_stop(
            a_tr_int[itr_loc], seed=init_seed_nuis + 37 * int(m) + 11, val_frac=0.10
        )
        grad_glob = itr_glob[sub_tr_i]
        es_glob = itr_glob[sub_es_i]
        mean_vec_m = _fold_chunk_mean(grad_glob, cache.patient_chunk_ids, cache.chunk_embs_f16)

        m_t1, ep_t1 = _train_tier1_nuisance_model(
            SharpNuisanceMIL,
            grad_glob,
            es_glob,
            a_full,
            y_work_full,
            w_work_full,
            outcome_type,
            cache,
            mean_vec_m,
            device=dev,
            init_seed=init_seed_nuis,
            shuffle_seed=init_seed_nuis + 101 * int(m_pos),
            max_epochs=max_epochs_tier1 if not use_tier2 else min(22, max_epochs_tier1),
            patience=7 if not use_tier2 else 5,
        )

        if not use_tier2:
            ep_counts.append(ep_t1)
            p_iva = _predict_tier1_nuisance_model(m_t1, iva_glob, cache, mean_vec_m, device=dev)
            p_va = _predict_tier1_nuisance_model(m_t1, va_idx, cache, mean_vec_m, device=dev)
            p_q = _predict_tier1_nuisance_model(m_t1, q_idx, cache, mean_vec_m, device=dev)
            # For Stage B on itr_glob, get es_glob & grad_glob nuisance predictions strictly inside itr_glob
            p_itr_all = _predict_tier1_nuisance_model(m_t1, itr_glob, cache, mean_vec_m, device=dev)
            del m_t1
        else:
            # Tier 2: select top-K chunks strictly using m_t1 (which NEVER saw iva_glob, va_idx, or q_idx!)
            eval_glob = np.concatenate([itr_glob, iva_glob, va_idx, q_idx])
            sel_cids, sel_days = _select_top_k_chunks_using_model(
                m_t1, eval_glob, cache, mean_vec_m, k_total=int(top_k_chunks), device=dev
            )
            del m_t1
            if use_cuda:
                torch.cuda.empty_cache()

            n_itr_m = len(itr_glob)
            n_iva_m = len(iva_glob)
            a_sel = a_full[eval_glob]
            y_sel = y_work_full[eval_glob]
            w_sel = w_work_full[eval_glob]
            m_t2, ep_t2 = _train_tier2_unfrozen_nuisance_model(
                UnfrozenCls,
                sub_tr_i,
                sub_es_i,
                sel_cids,
                sel_days,
                a_sel,
                y_sel,
                w_sel,
                outcome_type,
                cache,
                device=dev,
                unfreeze_layers=int(unfreeze_layers),
                init_seed=init_seed_nuis,
                shuffle_seed=init_seed_nuis + 101 * int(m_pos),
                max_epochs=int(max_epochs_tier2),
                patience=3,
            )
            ep_counts.append(ep_t2)
            iva_sel_loc = np.arange(n_itr_m, n_itr_m + n_iva_m, dtype=np.int64)
            va_sel_loc = np.arange(n_itr_m + n_iva_m, n_itr_m + n_iva_m + n_va, dtype=np.int64)
            q_sel_loc = np.arange(n_itr_m + n_iva_m + n_va, len(eval_glob), dtype=np.int64)
            p_iva = _predict_tier2_unfrozen_nuisance_model(m_t2, iva_sel_loc, sel_cids, sel_days, cache, device=dev)
            p_va = _predict_tier2_unfrozen_nuisance_model(m_t2, va_sel_loc, sel_cids, sel_days, cache, device=dev)
            p_q = _predict_tier2_unfrozen_nuisance_model(m_t2, q_sel_loc, sel_cids, sel_days, cache, device=dev)
            p_itr_all = _predict_tier2_unfrozen_nuisance_model(
                m_t2, np.arange(n_itr_m, dtype=np.int64), sel_cids, sel_days, cache, device=dev
            )
            del m_t2

        for k_p in tr_preds:
            tr_preds[k_p][iva_loc] = p_iva[k_p]
            va_preds[k_p] += p_va[k_p] / float(n_in)
            q_preds[k_p] += p_q[k_p] / float(n_in)

        # Stage B: Orthogonal Bernoulli DINA / R-loss Sharp MIL trained strictly inside itr_glob
        # (Zero leakage from iva_glob, va_idx, or q_idx!)
        e_hat_full = np.full(n_total, 0.5, dtype=np.float64)
        m0_hat_full = np.zeros(n_total, dtype=np.float64)
        m1_hat_full = np.zeros(n_total, dtype=np.float64)
        e_hat_full[itr_glob] = expit(np.clip(p_itr_all["le"], -10.0, 10.0))
        if outcome_type == "binary":
            m0_hat_full[itr_glob] = expit(np.clip(p_itr_all["ly0"], -10.0, 10.0))
            m1_hat_full[itr_glob] = expit(np.clip(p_itr_all["ly1"], -10.0, 10.0))
        else:
            m0_hat_full[itr_glob] = p_itr_all["ly0"]
            m1_hat_full[itr_glob] = p_itr_all["ly1"]

        m_eff, acc_m = _train_stage_b_effect_mil(
            SharpEffectMIL,
            grad_glob,
            es_glob,
            a_full,
            y_work_full,
            e_hat_full,
            m0_hat_full,
            m1_hat_full,
            outcome_type,
            cache,
            mean_vec_m,
            device=dev,
            init_seed=init_seed_eff,
            shuffle_seed=init_seed_eff + 101 * int(m_pos),
        )
        any_dina_acc = any_dina_acc or bool(acc_m)
        tr_eff_delta[iva_loc] = _predict_stage_b_effect_mil(m_eff, iva_glob, cache, mean_vec_m, device=dev)
        va_eff_delta += _predict_stage_b_effect_mil(m_eff, va_idx, cache, mean_vec_m, device=dev) / float(n_in)
        q_eff_delta += _predict_stage_b_effect_mil(m_eff, q_idx, cache, mean_vec_m, device=dev) / float(n_in)
        del m_eff
        if use_cuda:
            torch.cuda.empty_cache()

    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    Z_tr, names = _assemble_mil_feature_matrix(tr_preds, tr_eff_delta, outcome_type)
    Z_va, _ = _assemble_mil_feature_matrix(va_preds, va_eff_delta, outcome_type)
    Z_q, _ = _assemble_mil_feature_matrix(q_preds, q_eff_delta, outcome_type)

    return FoldMILResult(
        Z_tr=Z_tr,
        Z_va=Z_va,
        Z_q=Z_q,
        feature_names=names,
        dina_accepted=bool(any_dina_acc),
        mean_inner_epochs=float(np.mean(ep_counts)) if ep_counts else 0.0,
        fit_time_s=float(time.perf_counter() - t0),
    )


__all__ = [
    "FoldMILResult",
    "MILMode",
    "MILStudyChunkCache",
    "fit_transform_fold_mil",
    "prepare_mil_chunk_cache",
]
