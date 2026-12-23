"""Fold-honest Sharp Top-K + Max-Concept MIL note encoder (Tier 1 frozen & Tier 2 unfrozen).

Provides a narrow, task-adapted neural text bottleneck (`neural_mil`, 30d binary / 29d continuous
& RMST) that plugs into ``UnifiedCausalPipelineV35`` strictly inside each outer cross-fitting fold
with EXACT 0.0 outer-validation, query-batch, AND downstream inner-fold decoupling.

Design & Leakage Guarantees:
1. Row-independent, label-free study chunk cache (``prepare_mil_chunk_cache``):
   - Pre-index notes only (``day <= 0``), sorted canonically by ``(day, text)`` (exact same-day
     note-order invariance).
   - Activation depends ONLY on context notes (query-only notes never activate MIL).
   - Direct WordPiece token-ID chunking (64-token fixed windows, 12-token overlap, special tokens
     added once, deduplicated by exact token-ID tuple keeping latest pre-index day -> zero
     decode/re-tokenize truncation and exact duplicate-burst invariance).
   - Context-unique chunks and query-only chunks are encoded in separate fixed-length passes
     -> exact 0.0 query-batch independence on both CPU and GPU.
   - Cache key hashes text/preprocessing/model/tokenizer/device ONLY (never ``A_ctx`` or ``Y_ctx``).
2. Exact 0.0 outer-val, query-batch, AND downstream V3.5 inner-fold decoupling
   (``fit_transform_fold_mil``):
   - Produces ``(Z_tr, Z_va, Z_q)`` via ``M_in``-fold OOF MIL on ``tr`` for the outer-fold refit
     predicting ``va`` and ``q``, PLUS strictly ``I_m``-free ``inner_fold_bundles[m]`` (and
     strictly ``I_a``-only ``single_fold_bundles[a]`` for 3-fold pairwise sub-splits) so every
     downstream V3.5 inner propensity, arm-outcome, RMST, and CATE fit predicting ``I_m`` has
     EXACT 0.0 dependence on ``(A_tr[I_m], Y_tr[I_m])``.
   - Uses strictly disjoint ``A``-symmetric ``(grad, es_a, es_b)`` internal splits (zero shared
     rows between Stage A training, Stage A early stopping, and Stage B acceptance), isolated
     PyTorch RNG (never mutating global RNG), and 2-fold internal OOF Stage A nuisances for Stage B.
3. Exact treatment-swap equivariance (``A <-> 1 - A``):
   - ``A``-independent permutation splitting, symmetric head initialization (``head_e`` zero-init,
     ``head_y0 == head_y1``), and deterministic ``A``-independent minibatch & dropout seeding.
4. Censoring-aware RMST (Stage A & Stage B):
   - Event-before-censoring tie convention with left-continuous ``G_c(t-)`` fitted strictly on
     ``grad`` rows, fixed train-fold IPCW denominators (unbiased minibatch averaging), aggregated
     validation numerators/denominators, and IPCW-weighted Stage B Robinson R-loss.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import hashlib
import math
import os
import re
import struct
import threading
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.special import expit

from .neural_numeric import compute_encoder_weights_sha256, compute_tokenizer_sha256
from .neural_text import DEFAULT_CLINICAL_ENCODER_PATH
from .schema import FactualStudy, PatientHistory

MILMode = Literal["tier1_frozen", "tier2_unfrozen"]
VALID_MIL_MODES: frozenset[str] = frozenset({"tier1_frozen", "tier2_unfrozen"})

_WS_RE = re.compile(r"\s+")
_MIL_CACHE_LOCK = threading.Lock()
_MIL_STUDY_CACHE: OrderedDict[tuple[Any, ...], "MILStudyChunkCache"] = OrderedDict()
_MAX_MIL_STUDY_CACHE_ENTRIES = 4
_BASE_BERT_CACHE_LOCK = threading.Lock()
_BASE_BERT_TEMPLATE_CACHE: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
_MIL_PREPROC_VERSION = "mil_v2_direct_tok_2026_12_21"


def _load_fresh_base_bert(model_path: str) -> Any:
    """Instantiate a fresh copy of the immutable pretrained base AutoModel (zero disk reload overhead).

    Caches only the read-only CPU ``(config, detached state_dict)`` keyed by
    ``(model_path, weights_sha256)`` and copies tensors into a brand-new ``from_config``
    instance for every call so fits remain 100% independent and bit-for-bit identical.
    """
    import copy
    from transformers import AutoModel

    w_sha = compute_encoder_weights_sha256(model_path) or "missing_w"
    key = (str(model_path), w_sha)
    with _BASE_BERT_CACHE_LOCK:
        entry = _BASE_BERT_TEMPLATE_CACHE.get(key)
    if entry is None:
        base = AutoModel.from_pretrained(model_path, local_files_only=True)
        cfg = copy.deepcopy(base.config)
        sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
        del base
        with _BASE_BERT_CACHE_LOCK:
            _BASE_BERT_TEMPLATE_CACHE[key] = (cfg, sd)
            entry = (cfg, sd)
    cfg, sd = entry
    fresh = AutoModel.from_config(copy.deepcopy(cfg))
    fresh.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True)
    return fresh


def validate_mil_config(mil_mode: str, *, has_custom_encode_fn: bool = False) -> MILMode:
    """Validate MIL mode & configuration upfront (never silently coerce typos or invalid combos)."""
    mode_s = str(mil_mode)
    if mode_s not in VALID_MIL_MODES:
        raise ValueError(
            f"Invalid mil_mode {mil_mode!r}; expected one of {sorted(VALID_MIL_MODES)}"
        )
    if mode_s == "tier2_unfrozen" and has_custom_encode_fn:
        raise ValueError(
            "Invalid MIL config: mil_mode='tier2_unfrozen' requires a local HuggingFace "
            "tokenizer/checkpoint and cannot be combined with a custom mil_encode_fn."
        )
    return mode_s  # type: ignore[return-value]


@dataclass
class MILStudyChunkCache:
    """Row-independent, label-free cached chunk embeddings and exact token IDs for a study."""

    active: bool
    text_digest: str
    n_ctx: int
    n_q: int
    embed_dim: int
    exclude_cadence: bool
    model_path: str
    weights_sha256: str | None = None
    tokenizer_sha256: str | None = None
    device_used: str | None = None
    max_length: int = 64
    fallback_reason: str | None = None
    uniq_chunks: list[str] = field(default_factory=list)
    uniq_sort_keys: list[Any] = field(default_factory=list)
    patient_chunk_ids: list[list[int]] = field(default_factory=list)
    patient_chunk_days: list[list[float]] = field(default_factory=list)
    chunk_embs_f16: np.ndarray | None = None
    tok_ids: np.ndarray | None = None
    tok_am: np.ndarray | None = None
    encode_time_s: float = 0.0
    patient_has_note: list[bool] = field(default_factory=list)


@dataclass
class FoldMILResult:
    """Outer-fold MIL features + strictly decoupled inner-fold MIL feature bundles."""

    Z_tr: np.ndarray
    Z_va: np.ndarray
    Z_q: np.ndarray
    feature_names: list[str]
    inner_fold_bundles: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    single_fold_bundles: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    inner_sub_splits: dict[int, np.ndarray] = field(default_factory=dict)
    inner_sub_tr_means: dict[int, dict[int, dict[str, float]]] = field(default_factory=dict)
    effective_mode: str | None = None
    effective_unfreeze_layers: int | None = None
    dina_accepted: bool = False
    dina_accepted_fits: int = 0
    dina_total_fits: int = 0
    mean_inner_epochs: float = 0.0
    split_counts: list[dict[str, int]] = field(default_factory=list)
    fit_time_s: float = 0.0


def _empty_fold_mil(n_tr: int, n_va: int, n_q: int) -> FoldMILResult:
    return FoldMILResult(
        Z_tr=np.zeros((n_tr, 0), dtype=np.float64),
        Z_va=np.zeros((n_va, 0), dtype=np.float64),
        Z_q=np.zeros((n_q, 0), dtype=np.float64),
        feature_names=[],
        inner_fold_bundles={},
        single_fold_bundles={},
        inner_sub_splits={},
        inner_sub_tr_means={},
        effective_mode=None,
        effective_unfreeze_layers=None,
        dina_accepted=False,
        dina_accepted_fits=0,
        dina_total_fits=0,
        mean_inner_epochs=0.0,
        split_counts=[],
        fit_time_s=0.0,
    )


def _compute_text_only_digest(
    histories_ctx: Sequence[PatientHistory] | None,
    histories_q: Sequence[PatientHistory] | None,
) -> str:
    """Label-free SHA-256 over pre-index note timestamps & texts ONLY (never A_ctx or Y_ctx)."""
    h = hashlib.sha256()
    h.update(_MIL_PREPROC_VERSION.encode("utf-8"))
    for tag, hs in (("ctx", histories_ctx), ("q", histories_q)):
        h.update(tag.encode("utf-8"))
        if hs is None:
            h.update(b"\x00")
            continue
        h.update(b"\x01")
        h.update(struct.pack("<Q", len(hs)))
        for pat in hs:
            items: list[tuple[float, str]] = []
            for nt in pat.notes:
                day = float(nt.day)
                if not math.isfinite(day) or day > 0.0:
                    continue
                txt = _WS_RE.sub(" ", str(nt.text or "")).strip()
                if txt:
                    items.append((day, txt))
            items.sort(key=lambda x: (x[0], x[1]))
            h.update(struct.pack("<Q", len(items)))
            for day, txt in items:
                h.update(struct.pack("<d", day))
                tb = txt.encode("utf-8")
                h.update(struct.pack("<Q", len(tb)))
                h.update(tb)
    return h.hexdigest()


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
) -> tuple[list[str], list[list[int]], list[list[float]], np.ndarray | None, np.ndarray | None, list[Any]]:
    """Row-independent pre-index chunking with direct token-ID windowing & canonical ordering.

    Guarantees:
    - Exact same-day note-order invariance: notes sorted strictly by ``(day, txt)``.
    - Exact duplicate-burst invariance: deduplicated per patient keeping latest pre-index day.
    - Zero decode->re-tokenize truncation: when ``tok`` is provided, slices raw token IDs into
      ``<= max_length - 2`` windows, wraps ONCE with ``[CLS] ... [SEP]``, deduplicates by exact
      token-ID sequence, and constructs ``tok_ids``/``tok_am`` directly from those token IDs.
    - Every patient's chunk sequence is sorted canonically by ``(day, canonical_key)``.
    """
    max_len = max(8, int(max_length))
    inner_len = max(4, max_len - 2)
    stride = max(1, inner_len - min(int(chunk_overlap), inner_len // 2))

    all_note_texts: list[str] = []
    note_text_to_id: dict[str, int] = {}
    patient_raw_notes: list[list[tuple[float, int]]] = []

    for h in histories:
        items: list[tuple[float, str]] = []
        for note in h.notes:
            day = float(note.day)
            if not math.isfinite(day) or day > 0.0:
                continue
            txt = _WS_RE.sub(" ", str(note.text or "")).strip()
            if not txt:
                continue
            items.append((day, txt))
        # Canonical same-day ordering by content (NEVER input list index!)
        items.sort(key=lambda x: (x[0], x[1]))
        p_notes: list[tuple[float, int]] = []
        for day, txt in items:
            nid = note_text_to_id.get(txt)
            if nid is None:
                nid = len(all_note_texts)
                note_text_to_id[txt] = nid
                all_note_texts.append(txt)
            p_notes.append((day, nid))
        patient_raw_notes.append(p_notes)

    uniq_chunks: list[str] = []
    uniq_sort_keys: list[Any] = []
    patient_chunk_ids: list[list[int]] = []
    patient_chunk_days: list[list[float]] = []

    if tok is not None:
        cls_id = int(tok.cls_token_id if tok.cls_token_id is not None else 101)
        sep_id = int(tok.sep_token_id if tok.sep_token_id is not None else 102)
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

        note_chunk_toks: list[list[tuple[int, ...]]] = [[] for _ in range(len(all_note_texts))]
        if all_note_texts:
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
                        wins = [ids]
                    else:
                        starts = list(range(0, len(ids), stride))
                        while len(starts) > 1 and starts[-2] + inner_len >= len(ids):
                            starts.pop()
                        wins = [ids[st : st + inner_len] for st in starts]
                    note_chunk_toks[off + bi] = [tuple([cls_id] + list(w) + [sep_id]) for w in wins]

        tok_key_to_id: dict[tuple[int, ...], int] = {}
        uniq_tok_seqs: list[tuple[int, ...]] = []
        empty_key = (cls_id, sep_id)

        for p_notes in patient_raw_notes:
            seen_day: dict[int, float] = {}
            for day, nid in p_notes:
                for tkey in note_chunk_toks[nid]:
                    cid = tok_key_to_id.get(tkey)
                    if cid is None:
                        cid = len(uniq_tok_seqs)
                        tok_key_to_id[tkey] = cid
                        uniq_tok_seqs.append(tkey)
                    if cid not in seen_day or day > seen_day[cid]:
                        seen_day[cid] = day
            if not seen_day:
                cid0 = tok_key_to_id.get(empty_key)
                if cid0 is None:
                    cid0 = len(uniq_tok_seqs)
                    tok_key_to_id[empty_key] = cid0
                    uniq_tok_seqs.append(empty_key)
                seen_day[cid0] = 0.0
            order_ids = sorted(seen_day.keys(), key=lambda c: (seen_day[c], uniq_tok_seqs[c]))
            if len(order_ids) > max_chunks_per_patient:
                half = max_chunks_per_patient // 2
                order_ids = order_ids[:half] + order_ids[-(max_chunks_per_patient - half) :]
            patient_chunk_ids.append(order_ids)
            patient_chunk_days.append([seen_day[c] for c in order_ids])

        n_u = len(uniq_tok_seqs)
        tok_ids = np.full((n_u, max_len), pad_id, dtype=np.int32)
        tok_am = np.zeros((n_u, max_len), dtype=np.uint8)
        for ci, tseq in enumerate(uniq_tok_seqs):
            L = min(len(tseq), max_len)
            tok_ids[ci, :L] = tseq[:L]
            tok_am[ci, :L] = 1
        # Decode display strings ONLY for inspection/debugging (NEVER re-tokenized!)
        uniq_chunks = [
            _WS_RE.sub(" ", s).strip()
            for s in tok.batch_decode([list(t[1:-1]) for t in uniq_tok_seqs], skip_special_tokens=True)
        ]
        uniq_sort_keys = list(uniq_tok_seqs)
        return uniq_chunks, patient_chunk_ids, patient_chunk_days, tok_ids, tok_am, uniq_sort_keys

    # Fallback when using a custom encode_fn (no HuggingFace tokenizer)
    note_chunks_text: list[list[str]] = [
        _split_words_fallback(txt, max_words=max(12, inner_len - 8), overlap_words=min(12, chunk_overlap))
        for txt in all_note_texts
    ]
    chunk_to_id: dict[str, int] = {}
    for p_notes in patient_raw_notes:
        seen_day = {}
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
                if cid not in seen_day or day > seen_day[cid]:
                    seen_day[cid] = day
        if not seen_day:
            cid0 = chunk_to_id.get("")
            if cid0 is None:
                cid0 = len(uniq_chunks)
                chunk_to_id[""] = cid0
                uniq_chunks.append("")
            seen_day[cid0] = 0.0
        order_ids = sorted(seen_day.keys(), key=lambda c: (seen_day[c], uniq_chunks[c]))
        if len(order_ids) > max_chunks_per_patient:
            half = max_chunks_per_patient // 2
            order_ids = order_ids[:half] + order_ids[-(max_chunks_per_patient - half) :]
        patient_chunk_ids.append(order_ids)
        patient_chunk_days.append([seen_day[c] for c in order_ids])

    uniq_sort_keys = list(uniq_chunks)
    return uniq_chunks, patient_chunk_ids, patient_chunk_days, None, None, uniq_sort_keys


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


def _subset_has_real_notes(cache: MILStudyChunkCache, idx_arr: np.ndarray) -> bool:
    """Return True iff at least one patient in ``idx_arr`` has a real non-empty pre-index note."""
    if cache.patient_has_note and len(cache.patient_has_note) >= int(cache.n_ctx):
        return any(bool(cache.patient_has_note[int(i)]) for i in idx_arr if 0 <= int(i) < len(cache.patient_has_note))
    if cache.uniq_chunks:
        for i in idx_arr:
            cids = cache.patient_chunk_ids[int(i)]
            if any(0 <= cid < len(cache.uniq_chunks) and bool(str(cache.uniq_chunks[cid]).strip()) for cid in cids):
                return True
        return False
    return any(len(cache.patient_chunk_ids[int(i)]) > 0 for i in idx_arr)


def _has_preindex_notes(histories: Sequence[PatientHistory] | None) -> bool:
    if not histories:
        return False
    return any(
        any(math.isfinite(float(nt.day)) and float(nt.day) <= 0.0 and str(nt.text or "").strip() for nt in h.notes)
        for h in histories
    )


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
    """Build a strictly row-independent, label-free chunk embedding cache for ``study``.

    Activation is gated STRICTLY on context notes (query-only notes never enable MIL).
    Context chunks and query-only chunks are encoded in separate fixed-length passes to
    guarantee exact 0.0 query-batch independence on both CPU and GPU.
    """
    text_digest = _compute_text_only_digest(study.histories_ctx, study.histories_q)
    if study.histories_ctx is None or study.histories_q is None:
        return MILStudyChunkCache(
            active=False,
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            max_length=int(max_length),
            fallback_reason="no_notes_in_study",
        )

    # Gate activation STRICTLY on context notes (query-only notes MUST NOT switch MIL on!)
    if not _has_preindex_notes(study.histories_ctx):
        return MILStudyChunkCache(
            active=False,
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            max_length=int(max_length),
            fallback_reason="no_preindex_ctx_notes",
        )

    w_sha = compute_encoder_weights_sha256(model_path) if encode_fn is None else None
    tok_sha = compute_tokenizer_sha256(model_path) if encode_fn is None else None

    if encode_fn is not None:
        t0 = time.perf_counter()
        all_hists = list(study.histories_ctx) + list(study.histories_q)
        uniq_chunks, p_cids, p_cdays, _, _, uniq_skeys = _extract_patient_chunks(
            all_hists,
            None,
            max_length=max_length,
            chunk_overlap=chunk_overlap,
            max_chunks_per_patient=max_chunks_per_patient,
        )
        # Encode ctx chunks and query-only chunks in separate passes for exact 0.0 query isolation
        ctx_cid_set = {cid for i in range(study.n_ctx) for cid in p_cids[i]}
        ctx_order = sorted(ctx_cid_set, key=lambda c: uniq_skeys[c])
        q_only_order = sorted([c for c in range(len(uniq_chunks)) if c not in ctx_cid_set], key=lambda c: uniq_skeys[c])

        ctx_raw = np.asarray(encode_fn([uniq_chunks[c] for c in ctx_order]), dtype=np.float32)
        if ctx_raw.ndim != 2 or ctx_raw.shape[0] != len(ctx_order) or ctx_raw.shape[1] < 1:
            raise ValueError(f"MIL encode_fn returned shape {ctx_raw.shape}, expected ({len(ctx_order)}, D)")
        d_emb = int(ctx_raw.shape[1])
        out_emb = np.zeros((len(uniq_chunks), d_emb), dtype=np.float32)
        out_emb[ctx_order] = ctx_raw
        if q_only_order:
            q_raw = np.asarray(encode_fn([uniq_chunks[c] for c in q_only_order]), dtype=np.float32)
            if q_raw.shape != (len(q_only_order), d_emb):
                raise ValueError(f"MIL encode_fn query shape {q_raw.shape} != ({len(q_only_order)}, {d_emb})")
            out_emb[q_only_order] = q_raw
        norms = np.linalg.norm(out_emb, axis=1, keepdims=True)
        out_emb = out_emb / np.maximum(norms, 1e-12)
        return MILStudyChunkCache(
            active=True,
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=d_emb,
            exclude_cadence=bool(exclude_cadence),
            model_path="custom_encode_fn",
            weights_sha256="custom_encode_fn",
            tokenizer_sha256=None,
            device_used="cpu",
            max_length=int(max_length),
            uniq_chunks=uniq_chunks,
            uniq_sort_keys=uniq_skeys,
            patient_chunk_ids=p_cids,
            patient_chunk_days=p_cdays,
            chunk_embs_f16=out_emb.astype(np.float16),
            tok_ids=None,
            tok_am=None,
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
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            weights_sha256=w_sha,
            tokenizer_sha256=tok_sha,
            max_length=int(max_length),
            fallback_reason=f"missing_torch_or_transformers:{type(exc).__name__}",
        )

    dev, use_cuda = _resolve_torch_device(device)
    dev_str = str(dev)
    cache_key: tuple[Any, ...] | None = None
    if use_cache:
        cache_key = (
            text_digest,
            str(model_path),
            w_sha or "missing_w",
            tok_sha or "missing_tok",
            dev_str,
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

    t0 = time.perf_counter()
    try:
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    except Exception as exc:
        return MILStudyChunkCache(
            active=False,
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            weights_sha256=w_sha,
            tokenizer_sha256=tok_sha,
            device_used=dev_str,
            max_length=int(max_length),
            fallback_reason=f"tokenizer_load_failed:{type(exc).__name__}",
        )

    all_hists = list(study.histories_ctx) + list(study.histories_q)
    uniq_chunks, p_cids, p_cdays, tok_ids, tok_am, uniq_skeys = _extract_patient_chunks(
        all_hists,
        tok,
        max_length=max_length,
        chunk_overlap=chunk_overlap,
        max_chunks_per_patient=max_chunks_per_patient,
    )
    assert tok_ids is not None and tok_am is not None

    # Split ctx unique chunks vs query-only unique chunks and sort each deterministically by
    # canonical token key -> ctx embeddings are 100% bit-for-bit independent of query notes!
    ctx_cid_set = {cid for i in range(study.n_ctx) for cid in p_cids[i]}
    ctx_order = sorted(ctx_cid_set, key=lambda c: (len(uniq_skeys[c]), uniq_skeys[c]))
    q_only_order = sorted(
        [c for c in range(len(uniq_chunks)) if c not in ctx_cid_set],
        key=lambda c: (len(uniq_skeys[c]), uniq_skeys[c]),
    )

    model = None
    try:
        model = _load_fresh_base_bert(model_path).to(dev)
        model.eval()
        h_dim = int(model.config.hidden_size)
        out_f16 = np.zeros((len(uniq_chunks), h_dim), dtype=np.float16)

        def _encode_index_list(order_list: list[int]) -> None:
            if not order_list:
                return
            bs = max(16, int(batch_size))
            with torch.inference_mode():
                for off in range(0, len(order_list), bs):
                    b_idx = order_list[off : off + bs]
                    # Fixed max_length token IDs directly (ZERO re-tokenization, ZERO dynamic padding drift!)
                    inp = torch.from_numpy(tok_ids[b_idx].astype(np.int64)).to(dev, non_blocking=use_cuda)
                    am = torch.from_numpy(tok_am[b_idx].astype(np.int64)).to(dev, non_blocking=use_cuda)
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

        _encode_index_list(ctx_order)
        _encode_index_list(q_only_order)
    except Exception as exc:
        return MILStudyChunkCache(
            active=False,
            text_digest=text_digest,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            embed_dim=0,
            exclude_cadence=bool(exclude_cadence),
            model_path=str(model_path),
            weights_sha256=w_sha,
            tokenizer_sha256=tok_sha,
            device_used=dev_str,
            max_length=int(max_length),
            fallback_reason=f"encoder_failed:{type(exc).__name__}",
        )
    finally:
        if model is not None:
            del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    del tok
    gc.collect()
    res_cache = MILStudyChunkCache(
        active=True,
        text_digest=text_digest,
        n_ctx=study.n_ctx,
        n_q=study.n_q,
        embed_dim=int(out_f16.shape[1]),
        exclude_cadence=bool(exclude_cadence),
        model_path=str(model_path),
        weights_sha256=w_sha,
        tokenizer_sha256=tok_sha,
        device_used=dev_str,
        max_length=int(max_length),
        uniq_chunks=uniq_chunks,
        uniq_sort_keys=uniq_skeys,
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
    # Dimension-agnostic scale (equals ~3.92 for d=384 unit-norm embeddings)
    scale = float(math.sqrt(max(float(d), 1.0)) * 0.2)
    X = np.zeros((n, max_c, d + 2), dtype=np.float32)
    M = np.zeros((n, max_c), dtype=bool)
    for r, idx in enumerate(indices):
        cids = patient_chunk_ids[int(idx)]
        days = patient_chunk_days[int(idx)]
        L = len(cids)
        X[r, :L, :d] = (chunk_embs_f16[cids].astype(np.float32) - mean_vec) * scale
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


def _fit_km_censoring_curves(
    t_norm: np.ndarray, ev: np.ndarray, a_int: np.ndarray
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Fit arm-wise event-before-censoring KM censoring survival G_c(t) strictly on train rows.

    Tie convention (event-before-censoring, matching V3.4 RMST):
      - Failures at time ``t`` leave the risk set BEFORE withdrawals at ``t``.
      - Censoring risk set at ``tc`` is ``(ta > tc) | ((ta == tc) & (~obs))``.
      - IPCW weight for an observed subject at ``t`` uses left-continuous ``G_c(t-)``.
    """
    t_raw = np.asarray(t_norm, dtype=np.float64)
    ev_raw = np.asarray(ev, dtype=np.int8)
    # Post-horizon invariance: subjects surviving past H=1.0 are administratively complete at 1.0
    ev_cap = np.where(t_raw > 1.0 + 1e-12, np.int8(0), ev_raw)
    y_t = np.clip(t_raw, 0.0, 1.0)
    curves: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for arm in (0, 1):
        ma = a_int == arm
        idx = np.where(ma)[0]
        if idx.size == 0:
            curves[arm] = (np.array([0.0], dtype=np.float64), np.array([1.0], dtype=np.float64), 1.0)
            continue
        ta = y_t[idx]
        ea = ev_cap[idx] > 0
        obs = ea | (ta >= 1.0 - 1e-9)
        uniq_c = np.unique(ta[~obs])
        times_g = [0.0]
        vals_g = [1.0]
        if uniq_c.size > 0:
            g_cur = 1.0
            for tc in uniq_c:
                # Event-before-censoring: exclude failures at tc from censoring risk set!
                n_risk = float(np.sum((ta > tc) | ((ta == tc) & (~obs))))
                d_c = float(np.sum((~obs) & (ta == tc)))
                if n_risk > 0.0:
                    g_cur *= max(0.0, 1.0 - d_c / n_risk)
                times_g.append(float(tc))
                vals_g.append(float(g_cur))
        tg = np.asarray(times_g, dtype=np.float64)
        vg = np.asarray(vals_g, dtype=np.float64)
        # Left-limit G_c(t-) lookup via side="left" - 1.
        # Hajek arm calibration MUST average over ALL rows in the arm (including censored
        # weight-0 rows where E[I(obs)/G_c(T-)] = 1.0), NEVER over observed rows alone
        # (dividing by mean(w[obs]) would multiply arm a by P(obs | A=a) and distort
        # relative arm weights under differential censoring!).
        pos = np.clip(np.searchsorted(tg, ta, side="left") - 1, 0, len(vg) - 1)
        g_at_i = np.maximum(vg[pos], 0.05)
        w_arm = np.where(obs, 1.0 / g_at_i, 0.0)
        mean_w = float(np.mean(w_arm)) if (w_arm.size > 0 and bool(np.any(obs))) else 1.0
        curves[arm] = (tg, vg, max(mean_w, 1e-6))
    return curves


def _apply_km_censoring_curves(
    t_norm: np.ndarray,
    ev: np.ndarray,
    a_int: np.ndarray,
    curves: dict[int, tuple[np.ndarray, np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray]:
    t_raw = np.asarray(t_norm, dtype=np.float64)
    ev_raw = np.asarray(ev, dtype=np.int8)
    ev_cap = np.where(t_raw > 1.0 + 1e-12, np.int8(0), ev_raw)
    y_t = np.clip(t_raw, 0.0, 1.0)
    w_t = np.zeros(len(y_t), dtype=np.float64)
    for arm in (0, 1):
        ma = a_int == arm
        idx = np.where(ma)[0]
        if idx.size == 0:
            continue
        ta = y_t[idx]
        ea = ev_cap[idx] > 0
        obs = ea | (ta >= 1.0 - 1e-9)
        tg, vg, mean_w = curves[arm]
        pos = np.clip(np.searchsorted(tg, ta, side="left") - 1, 0, len(vg) - 1)
        g_at_i = np.maximum(vg[pos], 0.05)
        w_t[idx] = np.where(obs, 1.0 / g_at_i, 0.0) / mean_w
    return y_t, w_t


def _km_ipcw_rmst_targets(
    t_norm: np.ndarray, ev: np.ndarray, a_int: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local event-first left-limit KM IPCW weights & capped survival targets."""
    curves = _fit_km_censoring_curves(t_norm, ev, a_int)
    return _apply_km_censoring_curves(t_norm, ev, a_int, curves)


def _patient_mean_chunk_matrix(
    idx_glob: np.ndarray,
    cache: MILStudyChunkCache,
) -> np.ndarray:
    """Deterministic per-patient mean frozen chunk embedding (zero cross-row contact)."""
    n_rows = len(idx_glob)
    d = int(cache.embed_dim)
    out = np.zeros((n_rows, d), dtype=np.float64)
    if cache.chunk_embs_f16 is None or n_rows == 0 or d == 0:
        return out
    embs = cache.chunk_embs_f16
    for r, g in enumerate(idx_glob):
        cids = cache.patient_chunk_ids[int(g)]
        if cids:
            out[r] = np.mean(embs[cids].astype(np.float64), axis=0)
    return out


def _fit_conditional_censoring_model(
    t_norm: np.ndarray,
    ev: np.ndarray,
    a_int: np.ndarray,
    Z_cov: np.ndarray | None,
    *,
    max_dims: int = 8,
    max_bins: int = 10,
) -> dict[int, dict[str, Any]]:
    """Fit arm-wise covariate-conditional censoring survival G(t- | A, Z) strictly on train rows.

    Preserves exact event-before-censoring tie convention, retains all administrative horizon
    survivors (t >= 1.0, ev == 0) in the final risk set, is bit-for-bit arm-label symmetric,
    and falls back to arm-wise KM whenever covariates do not improve 2-fold CV censoring NLL.
    """
    from sklearn.linear_model import LogisticRegression

    km_curves = _fit_km_censoring_curves(t_norm, ev, a_int)
    t_raw = np.asarray(t_norm, dtype=np.float64)
    ev_raw = np.asarray(ev, dtype=np.int8)
    ev_cap = np.where(t_raw > 1.0 + 1e-12, np.int8(0), ev_raw)
    y_t = np.clip(t_raw, 0.0, 1.0)
    Z_arr: np.ndarray | None = None
    if Z_cov is not None and Z_cov.ndim == 2 and Z_cov.shape[0] == len(y_t) and Z_cov.shape[1] > 0:
        Z_arr = np.where(np.isfinite(Z_cov), np.asarray(Z_cov, dtype=np.float64), 0.0)

    models: dict[int, dict[str, Any]] = {}
    for arm in (0, 1):
        tg_km, vg_km, mean_w_km = km_curves[arm]
        base_entry: dict[str, Any] = {
            "mode": "km",
            "km_curve": km_curves[arm],
            "mean_w": mean_w_km,
        }
        ma = a_int == arm
        idx = np.where(ma)[0]
        if Z_arr is None or idx.size < 20:
            models[arm] = base_entry
            continue
        ta = y_t[idx]
        ea = ev_cap[idx] > 0
        obs = ea | (ta >= 1.0 - 1e-9)
        n_cens = int(np.sum(~obs))
        if n_cens < 6:
            models[arm] = base_entry
            continue

        Za_raw = Z_arr[idx]
        if not np.any(np.std(Za_raw, axis=0) > 1e-8):
            models[arm] = base_entry
            continue

        def _build_time_grid(
            t_sub: np.ndarray, obs_sub: np.ndarray
        ) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
            c_times = t_sub[~obs_sub]
            if c_times.size == 0:
                return False, None, np.array([0.0, 1.0], dtype=np.float64)
            uniq_c_sub = np.unique(c_times)
            # Use exact discrete censoring times ONLY when withdrawal times are genuinely tied
            # (discrete support); otherwise construct fold-local quantile interval edges so
            # continuous held-out withdrawal times always map cleanly onto valid intervals.
            if uniq_c_sub.size <= max_bins and c_times.size >= 2 * uniq_c_sub.size:
                return True, uniq_c_sub.astype(np.float64), None
            n_bins_eff = min(max_bins, max(2, int(c_times.size // 3)))
            if n_bins_eff >= 2 and c_times.size >= 4:
                q_pts = np.quantile(c_times, np.linspace(0.0, 1.0, n_bins_eff + 1)[1:-1])
                raw_e = np.unique(np.concatenate([[0.0], np.clip(q_pts, 1e-4, 1.0 - 1e-4), [1.0]]))
            else:
                raw_e = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            e_list = [0.0]
            for ev_i in raw_e[1:-1]:
                if float(ev_i) - e_list[-1] >= 1e-4 and 1.0 - float(ev_i) >= 1e-4:
                    e_list.append(float(ev_i))
            e_list.append(1.0)
            return False, None, np.asarray(e_list, dtype=np.float64)

        def _censoring_martingale_residuals(
            t_sub: np.ndarray,
            obs_sub: np.ndarray,
            use_exact_g: bool,
            times_grid_g: np.ndarray | None,
            edges_g: np.ndarray | None,
        ) -> tuple[np.ndarray, np.ndarray]:
            """Exact patient-level censoring martingale residuals M_i^C = N_i^C - Lambda_i^C.

            Subjects who fail before entering any censoring risk set receive M_i^C = 0 and
            active_rs = False, preventing early-event covariates from polluting censoring screening.
            """
            n_sub = len(t_sub)
            mart = np.zeros(n_sub, dtype=np.float64)
            active_rs = np.zeros(n_sub, dtype=bool)
            if use_exact_g and times_grid_g is not None:
                for tc in times_grid_g:
                    at_b = (t_sub > tc + 1e-12) | ((np.abs(t_sub - tc) <= 1e-12) & (~obs_sub))
                    if not np.any(at_b):
                        continue
                    ii = np.where(at_b)[0]
                    hit_b = ((~obs_sub[ii]) & (np.abs(t_sub[ii] - tc) <= 1e-12)).astype(np.float64)
                    h_bi = float(np.mean(hit_b))
                    mart[ii] += hit_b - h_bi
                    active_rs[ii] = True
            else:
                assert edges_g is not None
                n_b = len(edges_g) - 1
                for bi in range(n_b):
                    lo, hi = float(edges_g[bi]), float(edges_g[bi + 1])
                    dt = max(hi - lo, 1e-6)
                    at_b = (t_sub >= 0.0) if bi == 0 else (t_sub > lo + 1e-12)
                    hit_b = at_b & (~obs_sub) & (t_sub < 1.0 - 1e-9) & (t_sub <= hi + 1e-12)
                    is_admin_final = (hi >= 1.0 - 1e-9) & (t_sub >= 1.0 - 1e-9) & obs_sub
                    surv_b = at_b & ((t_sub > hi + 1e-12) | is_admin_final)
                    part_b = at_b & obs_sub & (t_sub < 1.0 - 1e-9) & (t_sub <= hi + 1e-12)
                    m_b = hit_b | surv_b | part_b
                    if not np.any(m_b):
                        continue
                    ii = np.where(m_b)[0]
                    wb = np.where(part_b[ii], np.clip((t_sub[ii] - lo) / dt, 0.05, 1.0), 1.0)
                    yb = hit_b[ii].astype(np.float64)
                    h_bi = float(np.sum(wb * yb)) / max(float(np.sum(wb)), 1e-6)
                    mart[ii] += wb * (yb - h_bi)
                    active_rs[ii] = True
            return mart, active_rs

        def _fit_cov_transform(
            Z_sub: np.ndarray,
            t_sub: np.ndarray,
            obs_sub: np.ndarray,
            kind: str,
            use_exact_g: bool,
            times_grid_g: np.ndarray | None,
            edges_g: np.ndarray | None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
            mu_s = np.mean(Z_sub, axis=0)
            sd_s = np.std(Z_sub, axis=0)
            keep_s = sd_s > 1e-8
            if not np.any(keep_s):
                return None
            Zs = np.clip((Z_sub[:, keep_s] - mu_s[keep_s]) / sd_s[keep_s], -6.0, 6.0)
            d_k = Zs.shape[1]
            if kind == "all" or d_k <= 1:
                return mu_s, sd_s, keep_s, None, None
            if kind in ("screen1", "screen2", "screen_k"):
                k_sel = 1 if kind == "screen1" else (min(2, d_k) if kind == "screen2" else min(max_dims, d_k))
                mart_sub, act_rs = _censoring_martingale_residuals(
                    t_sub, obs_sub, use_exact_g, times_grid_g, edges_g
                )
                if int(np.sum(act_rs)) >= 6 and float(np.linalg.norm(mart_sub[act_rs])) > 1e-10:
                    m_rs = mart_sub[act_rs] - float(np.mean(mart_sub[act_rs]))
                    # Outlier-resistant risk-set martingale correlation (preserves binary/clinical
                    # indicators while capping heavy-tailed Gaussian noise outliers).
                    Z_rs = np.clip(Zs[act_rs], -3.0, 3.0)
                    Zc = Z_rs - np.mean(Z_rs, axis=0, keepdims=True)
                    zn = np.sqrt(np.sum(Zc * Zc, axis=0) + 1e-12)
                    nm = max(float(np.linalg.norm(m_rs)), 1e-12)
                    sc_c = np.abs(Zc.T @ m_rs) / (zn * nm)
                else:
                    yc = (~obs_sub).astype(np.float64)
                    yc_c = yc - float(np.mean(yc))
                    Zc = np.clip(Zs, -3.0, 3.0)
                    Zc = Zc - np.mean(Zc, axis=0, keepdims=True)
                    zn = np.sqrt(np.sum(Zc * Zc, axis=0) + 1e-12)
                    sc_c = np.abs(Zc.T @ yc_c) / (zn * max(float(np.linalg.norm(yc_c)), 1e-12))
                # Deterministic row-order & column-permutation-invariant tie-breaker
                m_abs = np.round(np.mean(np.abs(Zs), axis=0), 5)
                q_s = np.round(np.quantile(Zs, [0.25, 0.75], axis=0), 5)
                order_c = sorted(
                    range(d_k),
                    key=lambda j: (-round(float(sc_c[j]), 7), float(m_abs[j]), float(q_s[0, j]), float(q_s[1, j])),
                )
                sel_cols = np.asarray(order_c[:k_sel], dtype=np.int64)
                return mu_s, sd_s, keep_s, sel_cols, None
            # Unsupervised top-k SVD candidate (for dense distributed embeddings)
            try:
                _, _, vt = np.linalg.svd(Zs, full_matrices=False)
                k_d = min(max_dims, vt.shape[0])
                vt_k = vt[:k_d].copy()
                for r_i in range(k_d):
                    j_m = int(np.argmax(np.abs(vt_k[r_i])))
                    if vt_k[r_i, j_m] < 0.0:
                        vt_k[r_i] *= -1.0
                return mu_s, sd_s, keep_s, None, vt_k.T
            except Exception:
                return mu_s, sd_s, keep_s, np.arange(min(max_dims, d_k), dtype=np.int64), None

        def _apply_cov_transform(
            Z_in: np.ndarray,
            mu_s: np.ndarray,
            sd_s: np.ndarray,
            keep_s: np.ndarray,
            sel_cols: np.ndarray | None,
            proj_v: np.ndarray | None,
        ) -> np.ndarray:
            Zs = np.clip((Z_in[:, keep_s] - mu_s[keep_s]) / sd_s[keep_s], -6.0, 6.0)
            if sel_cols is not None:
                return Zs[:, sel_cols]
            if proj_v is not None:
                return Zs @ proj_v
            return Zs

        def _build_person_period(
            Z_p: np.ndarray,
            t_p: np.ndarray,
            obs_p: np.ndarray,
            use_exact_g: bool,
            times_grid_g: np.ndarray | None,
            edges_g: np.ndarray | None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            X_ls: list[np.ndarray] = []
            y_ls: list[np.ndarray] = []
            w_ls: list[np.ndarray] = []
            b_ls: list[np.ndarray] = []
            if use_exact_g and times_grid_g is not None:
                n_b = len(times_grid_g)
                for bi, tc in enumerate(times_grid_g):
                    # Event-before-censoring risk set at exact censoring time tc
                    at_b = (t_p > tc + 1e-12) | ((np.abs(t_p - tc) <= 1e-12) & (~obs_p))
                    hit_b = (~obs_p) & (np.abs(t_p - tc) <= 1e-12)
                    if not np.any(at_b):
                        continue
                    ii = np.where(at_b)[0]
                    oh = np.zeros((len(ii), n_b), dtype=np.float64)
                    oh[:, bi] = 1.0
                    X_ls.append(np.hstack([Z_p[ii], oh]))
                    y_ls.append(hit_b[ii].astype(np.int64))
                    w_ls.append(np.ones(len(ii), dtype=np.float64))
                    b_ls.append(np.full(len(ii), bi, dtype=np.int64))
            else:
                assert edges_g is not None
                n_b = len(edges_g) - 1
                for bi in range(n_b):
                    lo, hi = float(edges_g[bi]), float(edges_g[bi + 1])
                    dt = max(hi - lo, 1e-6)
                    at_b = (t_p >= 0.0) if bi == 0 else (t_p > lo + 1e-12)
                    hit_b = at_b & (~obs_p) & (t_p < 1.0 - 1e-9) & (t_p <= hi + 1e-12)
                    is_admin_final = (hi >= 1.0 - 1e-9) & (t_p >= 1.0 - 1e-9) & obs_p
                    surv_b = at_b & ((t_p > hi + 1e-12) | is_admin_final)
                    part_b = at_b & obs_p & (t_p < 1.0 - 1e-9) & (t_p <= hi + 1e-12)
                    m_b = hit_b | surv_b | part_b
                    if not np.any(m_b):
                        continue
                    ii = np.where(m_b)[0]
                    oh = np.zeros((len(ii), n_b), dtype=np.float64)
                    oh[:, bi] = 1.0
                    X_ls.append(np.hstack([Z_p[ii], oh]))
                    y_ls.append(hit_b[ii].astype(np.int64))
                    w_ls.append(np.where(part_b[ii], np.clip((t_p[ii] - lo) / dt, 0.05, 1.0), 1.0))
                    b_ls.append(np.full(len(ii), bi, dtype=np.int64))
            if not X_ls:
                return np.zeros((0, 1)), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
            return np.vstack(X_ls), np.concatenate(y_ls), np.concatenate(w_ls), np.concatenate(b_ls)

        # Stratified K-fold (K=3 when n_cens>=9 & n>=45 else K=2) CV log-loss check with STRICTLY
        # inside-fold time-grid & censoring-martingale covariate transform fitting (ZERO validation
        # time or covariate leakage; compares martingale-screened subsets + SVD against KM null!).
        k_cv_c = 3 if (n_cens >= 9 and len(ta) >= 45) else 2
        c_bin_folds = np.zeros(len(ta), dtype=np.int64)
        c_pos = np.where(~obs)[0]
        o_pos = np.where(obs)[0]
        for pos_ci, row_ci in enumerate(c_pos):
            c_bin_folds[int(row_ci)] = pos_ci % k_cv_c
        for pos_oi, row_oi in enumerate(o_pos):
            c_bin_folds[int(row_oi)] = pos_oi % k_cv_c
        d_active_arm = int(np.sum(np.std(Za_raw, axis=0) > 1e-8))
        if d_active_arm <= 1:
            cand_kinds: tuple[str, ...] = ("all",)
        elif d_active_arm <= max_dims:
            cand_kinds = ("screen1", "all")
        else:
            cand_kinds = ("screen1", "screen2", "screen_k", "svd")
        c_grid = (0.2, 1.0, 5.0, 10.0)
        cand_nll: dict[tuple[str, float], float] = {(k_nm, cv): 0.0 for k_nm in cand_kinds for cv in c_grid}
        km_nll = 0.0
        n_val_pp = 0
        cv_ok = True
        for fv in range(k_cv_c):
            tr_m = c_bin_folds != fv
            va_m = c_bin_folds == fv
            use_ex_f, tg_f, ed_f = _build_time_grid(ta[tr_m], obs[tr_m])
            # Bin-only null KM hazard strictly on tr_m
            z_dummy_tr = np.zeros((int(np.sum(tr_m)), 0), dtype=np.float64)
            z_dummy_va = np.zeros((int(np.sum(va_m)), 0), dtype=np.float64)
            _, y_tr_0, w_tr_0, b_tr_0 = _build_person_period(z_dummy_tr, ta[tr_m], obs[tr_m], use_ex_f, tg_f, ed_f)
            _, y_va_0, w_va_0, b_va_0 = _build_person_period(z_dummy_va, ta[va_m], obs[va_m], use_ex_f, tg_f, ed_f)
            if len(y_tr_0) < 8 or len(y_va_0) < 4 or np.unique(y_tr_0).size < 2:
                cv_ok = False
                break
            n_val_pp += int(len(y_va_0))
            n_b_f = len(tg_f) if (use_ex_f and tg_f is not None) else (len(ed_f) - 1)  # type: ignore[arg-type]
            h_null = np.full(n_b_f, float(np.sum(w_tr_0 * y_tr_0)) / max(float(np.sum(w_tr_0)), 1e-6))
            for bi in range(n_b_f):
                mb = b_tr_0 == bi
                if np.any(mb):
                    h_null[bi] = float(np.sum(w_tr_0[mb] * y_tr_0[mb])) / max(float(np.sum(w_tr_0[mb])), 1e-6)
            p_null = np.clip(h_null[b_va_0], 1e-5, 1.0 - 1e-5)
            km_nll += float(np.sum(-w_va_0 * (y_va_0 * np.log(p_null) + (1.0 - y_va_0) * np.log1p(-p_null))))

            for k_nm in cand_kinds:
                tf_f = _fit_cov_transform(Za_raw[tr_m], ta[tr_m], obs[tr_m], k_nm, use_ex_f, tg_f, ed_f)
                if tf_f is None:
                    for c_val in c_grid:
                        cand_nll[(k_nm, c_val)] += 1e9
                    continue
                Z_tr_k = _apply_cov_transform(Za_raw[tr_m], *tf_f)
                Z_va_k = _apply_cov_transform(Za_raw[va_m], *tf_f)
                X_tr_p, y_tr_p, w_tr_p, _ = _build_person_period(Z_tr_k, ta[tr_m], obs[tr_m], use_ex_f, tg_f, ed_f)
                X_va_p, y_va_p, w_va_p, _ = _build_person_period(Z_va_k, ta[va_m], obs[va_m], use_ex_f, tg_f, ed_f)
                if X_tr_p.shape[0] < 8 or X_va_p.shape[0] < 4 or np.unique(y_tr_p).size < 2:
                    for c_val in c_grid:
                        cand_nll[(k_nm, c_val)] += 1e9
                    continue
                for c_val in c_grid:
                    try:
                        clf_c = LogisticRegression(C=c_val, max_iter=200, solver="lbfgs")
                        clf_c.fit(X_tr_p, y_tr_p, sample_weight=w_tr_p)
                        p_va = np.clip(clf_c.predict_proba(X_va_p)[:, 1], 1e-5, 1.0 - 1e-5)
                        cand_nll[(k_nm, c_val)] += float(
                            np.sum(-w_va_p * (y_va_p * np.log(p_va) + (1.0 - y_va_p) * np.log1p(-p_va)))
                        )
                    except Exception:
                        cand_nll[(k_nm, c_val)] += 1e9

        best_cfg: tuple[str, float] | None = None
        best_nll = float("inf")
        best_score = float("inf")
        if cv_ok and n_val_pp > 0:
            for cfg_k, v_nll in cand_nll.items():
                k_nm_c = cfg_k[0]
                k_dof = 1 if k_nm_c == "screen1" else (2 if k_nm_c == "screen2" else min(max_dims, d_active_arm))
                # Standard Schwarz BIC parsimony guard (0.5 * log(n_val_pp) nats per extra dof)
                # so spurious high-dimensional noise columns do not beat a sufficient lower-d predictor.
                bic_pen = 0.5 * math.log(float(max(n_val_pp, 2))) * float(max(k_dof - 1, 0))
                sc_pen = v_nll + bic_pen
                if sc_pen < best_score:
                    best_score = sc_pen
                    best_nll = v_nll
                    best_cfg = cfg_k
        if (best_cfg is None) or (best_nll >= km_nll - 1e-3 * float(max(n_val_pp, 1))):
            models[arm] = base_entry
            continue

        best_kind, best_c = best_cfg
        use_exact, times_grid, edges = _build_time_grid(ta, obs)
        tf_full = _fit_cov_transform(Za_raw, ta, obs, best_kind, use_exact, times_grid, edges)
        if tf_full is None:
            models[arm] = base_entry
            continue
        mu_z, sd_z, keep_z, sel_cols, proj_v = tf_full
        Za_proj = _apply_cov_transform(Za_raw, mu_z, sd_z, keep_z, sel_cols, proj_v)
        X_pp, y_pp, w_pp, _ = _build_person_period(Za_proj, ta, obs, use_exact, times_grid, edges)
        if X_pp.shape[0] < 16 or int(np.sum(y_pp == 1)) < 4 or int(np.sum(y_pp == 0)) < 4:
            models[arm] = base_entry
            continue

        try:
            clf_full = LogisticRegression(C=best_c, max_iter=300, solver="lbfgs")
            clf_full.fit(X_pp, y_pp, sample_weight=w_pp)
        except Exception:
            models[arm] = base_entry
            continue

        entry: dict[str, Any] = {
            "mode": "cond",
            "cov_kind": best_kind,
            "km_curve": km_curves[arm],
            "mu_z": mu_z,
            "sd_z": sd_z,
            "keep_z": keep_z,
            "sel_cols": sel_cols,
            "proj_v": proj_v,
            "max_dims": max_dims,
            "use_exact": use_exact,
            "times_grid": times_grid,
            "edges": edges,
            "clf": clf_full,
            "mean_w": 1.0,
        }
        # Compute training-only Hajek calibration over ALL rows in the arm (including weight-0
        # censored rows where E[I(obs)/G(T-|A,Z)] = 1.0; ZERO evaluation-batch leakage!).
        _, w_tr_raw = _apply_conditional_censoring_model(
            t_norm[idx], ev[idx], np.full(len(idx), arm, dtype=np.int64), Za_raw, {arm: entry}
        )
        mean_w_c = float(np.mean(w_tr_raw)) if (w_tr_raw.size > 0 and float(np.sum(w_tr_raw)) > 1e-12) else 1.0
        entry["mean_w"] = max(mean_w_c, 1e-6)
        models[arm] = entry
    return models


def _apply_conditional_censoring_model(
    t_norm: np.ndarray,
    ev: np.ndarray,
    a_int: np.ndarray,
    Z_cov: np.ndarray | None,
    models: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate left-continuous conditional IPCW weights 1 / G_hat(t- | A, Z) row-independently."""
    t_raw = np.asarray(t_norm, dtype=np.float64)
    ev_raw = np.asarray(ev, dtype=np.int8)
    ev_cap = np.where(t_raw > 1.0 + 1e-12, np.int8(0), ev_raw)
    y_t = np.clip(t_raw, 0.0, 1.0)
    w_t = np.zeros(len(y_t), dtype=np.float64)
    Z_arr: np.ndarray | None = None
    if Z_cov is not None and Z_cov.ndim == 2 and Z_cov.shape[0] == len(y_t) and Z_cov.shape[1] > 0:
        Z_arr = np.where(np.isfinite(Z_cov), np.asarray(Z_cov, dtype=np.float64), 0.0)

    for arm in (0, 1):
        ma = a_int == arm
        idx = np.where(ma)[0]
        if idx.size == 0 or arm not in models:
            continue
        entry = models[arm]
        if entry["mode"] != "cond" or Z_arr is None:
            tg, vg, mean_w = entry["km_curve"]
            ta = y_t[idx]
            obs = (ev_cap[idx] > 0) | (ta >= 1.0 - 1e-9)
            pos = np.clip(np.searchsorted(tg, ta, side="left") - 1, 0, len(vg) - 1)
            g_at_i = np.maximum(vg[pos], 0.05)
            w_t[idx] = np.where(obs, 1.0 / g_at_i, 0.0) / mean_w
            continue

        ta = y_t[idx]
        obs = (ev_cap[idx] > 0) | (ta >= 1.0 - 1e-9)
        keep_z = entry["keep_z"]
        Za_s = np.clip((Z_arr[idx][:, keep_z] - entry["mu_z"][keep_z]) / entry["sd_z"][keep_z], -6.0, 6.0)
        if entry.get("sel_cols") is not None:
            Za_p = Za_s[:, entry["sel_cols"]]
        elif entry.get("proj_v") is not None:
            Za_p = Za_s @ entry["proj_v"]
        elif Za_s.shape[1] > int(entry["max_dims"]):
            Za_p = Za_s[:, : int(entry["max_dims"])]
        else:
            Za_p = Za_s

        clf = entry["clf"]
        n_i = len(idx)
        if entry["use_exact"]:
            times_grid: np.ndarray = entry["times_grid"]
            n_b = len(times_grid)
            Z_rep = np.repeat(Za_p, n_b, axis=0)
            oh = np.tile(np.eye(n_b, dtype=np.float64), (n_i, 1))
            h_mat = np.clip(clf.predict_proba(np.hstack([Z_rep, oh]))[:, 1], 1e-6, 1.0 - 1e-6).reshape(n_i, n_b)
            # Left-continuous G(t- | A, Z): product of (1 - h_b) strictly BEFORE t (tc < ta - 1e-12)
            log_g = np.zeros(n_i, dtype=np.float64)
            for bi, tc in enumerate(times_grid):
                log_g += np.where(ta > float(tc) + 1e-12, np.log1p(-h_mat[:, bi]), 0.0)
            g_at_i = np.maximum(np.exp(log_g), 0.05)
        else:
            edges: np.ndarray = entry["edges"]
            n_b = len(edges) - 1
            Z_rep = np.repeat(Za_p, n_b, axis=0)
            oh = np.tile(np.eye(n_b, dtype=np.float64), (n_i, 1))
            h_mat = np.clip(clf.predict_proba(np.hstack([Z_rep, oh]))[:, 1], 1e-6, 1.0 - 1e-6).reshape(n_i, n_b)
            log1m = np.log1p(-h_mat)
            log_g_edges = np.zeros((n_i, n_b + 1), dtype=np.float64)
            log_g_edges[:, 1:] = np.cumsum(log1m, axis=1)
            b_idx = np.clip(np.searchsorted(edges, ta, side="right") - 1, 0, n_b - 1)
            widths = np.maximum(edges[b_idx + 1] - edges[b_idx], 1e-8)
            frac = np.clip((ta - edges[b_idx]) / widths, 0.0, 1.0)
            rows_i = np.arange(n_i, dtype=np.int64)
            log_g = log_g_edges[rows_i, b_idx] + frac * log1m[rows_i, b_idx]
            g_at_i = np.maximum(np.exp(log_g), 0.05)

        w_t[idx] = np.where(obs, 1.0 / g_at_i, 0.0) / float(entry["mean_w"])
    return y_t, w_t


def _fork_torch_rng(device: Any, seed_val: int):
    """Context manager isolating PyTorch RNG state so process-global RNG is never mutated."""
    import torch

    use_cuda = str(device).startswith("cuda")
    devs = [device] if use_cuda else []

    class _SeededFork:
        def __init__(self) -> None:
            self._ctx = torch.random.fork_rng(devices=devs, enabled=True)

        def __enter__(self) -> None:
            self._ctx.__enter__()
            torch.manual_seed(int(seed_val) & 0x7FFFFFFF)
            if use_cuda:
                torch.cuda.manual_seed(int(seed_val) & 0x7FFFFFFF)

        def __exit__(self, exc_type, exc, tb) -> None:
            self._ctx.__exit__(exc_type, exc, tb)

    return _SeededFork()


def _init_symmetric_nuisance_heads(head_e, head_y0, head_y1, max_heads, att_heads) -> None:
    """Couple head initializations for exact treatment-swap equivariance (A <-> 1 - A).

    - ``head_e`` & branch col 0 zero-initialized -> logits negate identically under A <-> 1 - A.
    - ``head_y1`` & branch col 2 copied from ``head_y0`` / col 1 -> arm heads swap identically
      and gradients backpropagated into the shared backbone are bit-for-bit identical.
    """
    import torch
    import torch.nn as nn

    with torch.no_grad():
        nn.init.zeros_(head_e.weight)
        nn.init.zeros_(head_e.bias)
        head_y1.weight.copy_(head_y0.weight)
        head_y1.bias.copy_(head_y0.bias)
        for bh in (max_heads, att_heads):
            bh.weight[0].zero_()
            bh.bias[0].zero_()
            bh.weight[2].copy_(bh.weight[1])
            bh.bias[2].copy_(bh.bias[1])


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

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            self.max_heads = nn.Linear(16, 3)
            self.att_heads = nn.Linear(32, 3)
            _init_symmetric_nuisance_heads(
                self.head_e, self.head_y0, self.head_y1, self.max_heads, self.att_heads
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor):
            b, z_max, z_att, attn = self.backbone(x, mask)
            le = self.head_e(b).squeeze(-1)
            ly0 = self.head_y0(b).squeeze(-1)
            ly1 = self.head_y1(b).squeeze(-1)
            br_max = self.max_heads(z_max)
            br_att = self.att_heads(z_att)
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
            self.bert = _load_fresh_base_bert(model_path)
            for p in self.bert.parameters():
                p.requires_grad = False
            n_unf = max(0, int(unfreeze_layers))
            layers = self.bert.encoder.layer
            n_l = len(layers)
            if n_unf > 0:
                for layer in layers[max(0, n_l - n_unf) :]:
                    for p in layer.parameters():
                        p.requires_grad = True
            if getattr(self.bert, "pooler", None) is not None:
                for p in self.bert.pooler.parameters():
                    p.requires_grad = False
            self.effective_unfreeze_layers = min(n_unf, n_l)
            h_dim = int(self.bert.config.hidden_size)
            self.tok_attn = nn.Linear(h_dim, 1)
            self.backbone = SharpTopKMILBackbone(
                in_dim=2 * h_dim + 2,
                n_heads=8,
                top_k=8,
                n_max_concepts=16,
                bottleneck_dim=bottleneck_dim,
                feat_dropout=0.25,
            )
            self.head_e = nn.Linear(bottleneck_dim, 1)
            self.head_y0 = nn.Linear(bottleneck_dim, 1)
            self.head_y1 = nn.Linear(bottleneck_dim, 1)
            self.max_heads = nn.Linear(16, 3)
            self.att_heads = nn.Linear(32, 3)
            _init_symmetric_nuisance_heads(
                self.head_e, self.head_y0, self.head_y1, self.max_heads, self.att_heads
            )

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
            # Use full fixed sequence length L (or max_l >= 2) consistently across splits
            hs = self.bert(input_ids=flat_ids, attention_mask=flat_am).last_hidden_state
            am_b = flat_am > 0
            am_f = am_b.unsqueeze(-1).to(hs.dtype)
            mean_v = (hs * am_f).sum(dim=1) / am_f.sum(dim=1).clamp_min(1.0)
            t_logits = self.tok_attn(hs).squeeze(-1).masked_fill(~am_b, -1e4)
            t_w = F.softmax(t_logits, dim=-1).unsqueeze(-1)
            att_v = (hs * t_w).sum(dim=1)
            emb_valid = torch.cat(
                [F.normalize(mean_v.float(), p=2, dim=-1), F.normalize(att_v.float(), p=2, dim=-1)],
                dim=-1,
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
    le,
    ly0,
    ly1,
    br_max,
    br_att,
    Ab,
    Yb,
    Wb,
    outcome_type: str,
    *,
    arm_w_rate0: float | None = None,
    arm_w_rate1: float | None = None,
):
    """Nuisance objective with exact fixed-denominator RMST IPCW weighting (unbiased minibatching).

    When ``arm_w_rate0`` / ``arm_w_rate1`` are supplied (mean ``w * I(A==a)`` across the training
    fold), batch arm losses divide by ``len(Ab) * arm_w_rate_a`` so equal-size batch averages
    equal the exact full-sample weighted loss identically regardless of batch grouping.
    """
    import torch.nn.functional as F

    bs_f = float(max(int(Ab.shape[0]), 1))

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
            if arm_w_rate0 is not None and arm_w_rate1 is not None:
                d0 = max(bs_f * float(arm_w_rate0), 1e-6)
                d1 = max(bs_f * float(arm_w_rate1), 1e-6)
                l0 = (((y0_l[m0] - Yb[m0]) ** 2) * w0).sum() / d0 if bool(m0.any()) else loss_e.new_tensor(0.0)
                l1 = (((y1_l[m1] - Yb[m1]) ** 2) * w1).sum() / d1 if bool(m1.any()) else loss_e.new_tensor(0.0)
            else:
                l0 = (
                    (((y0_l[m0] - Yb[m0]) ** 2) * w0).sum() / w0.sum().clamp_min(1e-6)
                    if bool(m0.any()) and float(w0.sum().item()) > 1e-6
                    else loss_e.new_tensor(0.0)
                )
                l1 = (
                    (((y1_l[m1] - Yb[m1]) ** 2) * w1).sum() / w1.sum().clamp_min(1e-6)
                    if bool(m1.any()) and float(w1.sum().item()) > 1e-6
                    else loss_e.new_tensor(0.0)
                )
        else:
            l0 = F.mse_loss(y0_l[m0], Yb[m0]) if bool(m0.any()) else loss_e.new_tensor(0.0)
            l1 = F.mse_loss(y1_l[m1], Yb[m1]) if bool(m1.any()) else loss_e.new_tensor(0.0)
        return loss_e + 0.5 * (l0 + l1)

    main_l = _core(le, ly0, ly1)
    aux_l = 0.15 * (_core(br_max[:, 0], br_max[:, 1], br_max[:, 2]) + _core(br_att[:, 0], br_att[:, 1], br_att[:, 2]))
    return main_l + aux_l


def _accumulate_val_nuisance_loss(
    acc: dict[str, float],
    le,
    ly0,
    ly1,
    br_max,
    br_att,
    Av,
    Yv,
    Wv,
    outcome_type: str,
) -> None:
    """Aggregate exact validation numerators and denominators across batches before dividing."""
    import torch.nn.functional as F

    def _add(prefix: str, e_l, y0_l, y1_l) -> None:
        m0 = Av < 0.5
        m1 = ~m0
        acc[f"{prefix}_e_num"] += float(F.binary_cross_entropy_with_logits(e_l, Av, reduction="sum").item())
        acc[f"{prefix}_e_den"] += float(len(Av))
        if outcome_type == "binary":
            if bool(m0.any()):
                acc[f"{prefix}_0_num"] += float(F.binary_cross_entropy_with_logits(y0_l[m0], Yv[m0], reduction="sum").item())
                acc[f"{prefix}_0_den"] += float(int(m0.sum().item()))
            if bool(m1.any()):
                acc[f"{prefix}_1_num"] += float(F.binary_cross_entropy_with_logits(y1_l[m1], Yv[m1], reduction="sum").item())
                acc[f"{prefix}_1_den"] += float(int(m1.sum().item()))
        elif outcome_type == "rmst":
            if bool(m0.any()):
                w0 = Wv[m0]
                acc[f"{prefix}_0_num"] += float((((y0_l[m0] - Yv[m0]) ** 2) * w0).sum().item())
                acc[f"{prefix}_0_den"] += float(w0.sum().item())
            if bool(m1.any()):
                w1 = Wv[m1]
                acc[f"{prefix}_1_num"] += float((((y1_l[m1] - Yv[m1]) ** 2) * w1).sum().item())
                acc[f"{prefix}_1_den"] += float(w1.sum().item())
        else:
            if bool(m0.any()):
                acc[f"{prefix}_0_num"] += float(((y0_l[m0] - Yv[m0]) ** 2).sum().item())
                acc[f"{prefix}_0_den"] += float(int(m0.sum().item()))
            if bool(m1.any()):
                acc[f"{prefix}_1_num"] += float(((y1_l[m1] - Yv[m1]) ** 2).sum().item())
                acc[f"{prefix}_1_den"] += float(int(m1.sum().item()))

    _add("main", le, ly0, ly1)
    _add("max", br_max[:, 0], br_max[:, 1], br_max[:, 2])
    _add("att", br_att[:, 0], br_att[:, 1], br_att[:, 2])


def _finalize_val_nuisance_loss(acc: dict[str, float]) -> float:
    def _one(p: str) -> float:
        le_m = acc[f"{p}_e_num"] / max(acc[f"{p}_e_den"], 1e-12)
        l0_m = acc[f"{p}_0_num"] / max(acc[f"{p}_0_den"], 1e-12) if acc[f"{p}_0_den"] > 1e-12 else 0.0
        l1_m = acc[f"{p}_1_num"] / max(acc[f"{p}_1_den"], 1e-12) if acc[f"{p}_1_den"] > 1e-12 else 0.0
        return le_m + 0.5 * (l0_m + l1_m)

    return _one("main") + 0.15 * (_one("max") + _one("att"))


def _new_val_acc() -> dict[str, float]:
    out: dict[str, float] = {}
    for p in ("main", "max", "att"):
        for k in ("e_num", "e_den", "0_num", "0_den", "1_num", "1_den"):
            out[f"{p}_{k}"] = 0.0
    return out


def _split_train_early_stop(
    a_sub: np.ndarray, seed: int, val_frac: float = 0.10
) -> tuple[np.ndarray, np.ndarray]:
    """Arm-stratified train/early-stop split strictly symmetric under A <-> 1 - A with ZERO overlap.

    Uses a SINGLE permutation independent of ``a_sub``, then filters by arm.
    When ``n < 20`` or either arm has ``< 3`` samples, returns an empty validation array
    (never reusing gradient rows for early stopping or starving an arm of training rows!).
    """
    a_arr = np.asarray(a_sub, dtype=np.int64).reshape(-1)
    n = len(a_arr)
    n0 = int(np.sum(a_arr == 0))
    n1 = int(np.sum(a_arr == 1))
    if n < 20 or min(n0, n1) < 3:
        return np.arange(n, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    # Single A-independent permutation -> 100% identical split under A <-> 1 - A!
    perm_all = rng.permutation(n)
    tr_l: list[int] = []
    va_l: list[int] = []
    for arm in (0, 1):
        idx_arm = perm_all[a_arr[perm_all] == arm]
        n_v = max(1, int(round(val_frac * len(idx_arm))))
        n_v = min(n_v, max(1, len(idx_arm) - 2))
        va_l.extend(idx_arm[:n_v].tolist())
        tr_l.extend(idx_arm[n_v:].tolist())
    return np.sort(np.asarray(tr_l, dtype=np.int64)), np.sort(np.asarray(va_l, dtype=np.int64))


def _split_train_es_a_es_b(
    a_sub: np.ndarray, seed: int, val_frac: float = 0.10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disjoint A-symmetric 3-way split (grad, es_a, es_b) strictly inside a training subset.

    Ensures Stage A early stopping (``es_a``) and Stage B acceptance (``es_b``) NEVER share
    rows with each other or with ``grad``.
    """
    a_arr = np.asarray(a_sub, dtype=np.int64).reshape(-1)
    n = len(a_arr)
    n0 = int(np.sum(a_arr == 0))
    n1 = int(np.sum(a_arr == 1))
    if n < 20 or min(n0, n1) < 3:
        return (
            np.arange(n, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    rng = np.random.default_rng(int(seed))
    perm_all = rng.permutation(n)
    grad_l: list[int] = []
    esa_l: list[int] = []
    esb_l: list[int] = []
    can_split_b = (n >= 40) and (min(n0, n1) >= 6)
    for arm in (0, 1):
        idx_arm = perm_all[a_arr[perm_all] == arm]
        m_a = len(idx_arm)
        if can_split_b:
            nv = max(2, int(round(val_frac * m_a)))
            nv = min(nv, max(1, (m_a - 4) // 2))
            esa_l.extend(idx_arm[:nv].tolist())
            esb_l.extend(idx_arm[nv : 2 * nv].tolist())
            grad_l.extend(idx_arm[2 * nv :].tolist())
        else:
            nv = max(1, int(round(val_frac * m_a)))
            nv = min(nv, max(1, m_a - 2))
            esa_l.extend(idx_arm[:nv].tolist())
            grad_l.extend(idx_arm[nv:].tolist())
    return (
        np.sort(np.asarray(grad_l, dtype=np.int64)),
        np.sort(np.asarray(esa_l, dtype=np.int64)),
        np.sort(np.asarray(esb_l, dtype=np.int64)),
    )


def _swap_symmetric_2fold(a_sub: np.ndarray, seed: int) -> np.ndarray:
    """A-symmetric 2-fold stratified partition strictly inside a subset (for Stage B OOF nuisances)."""
    a_arr = np.asarray(a_sub, dtype=np.int64).reshape(-1)
    n = len(a_arr)
    rng = np.random.default_rng(int(seed))
    perm_all = rng.permutation(n)
    folds = np.zeros(n, dtype=np.int64)
    for arm in (0, 1):
        idx_arm = perm_all[a_arr[perm_all] == arm]
        for r, idx in enumerate(idx_arm):
            folds[int(idx)] = r % 2
    return folds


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
    with _fork_torch_rng(device, init_seed):
        model = SharpNuisanceMIL(in_dim=cache.embed_dim + 2, bottleneck_dim=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    has_es = len(es_global) >= 2
    eff_max_epochs = int(max_epochs) if has_es else min(int(max_epochs), 8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_max_epochs), eta_min=lr * 0.05)

    # Fixed training-fold arm IPCW denominators (unbiased RMST minibatch averaging!)
    arm_w_rate0: float | None = None
    arm_w_rate1: float | None = None
    if outcome_type == "rmst":
        n_tr_f = float(max(len(tr_global), 1))
        a_tr_loc = a_all[tr_global]
        w_tr_loc = w_all[tr_global]
        arm_w_rate0 = max(float(np.sum(w_tr_loc[a_tr_loc == 0])) / n_tr_f, 1e-6)
        arm_w_rate1 = max(float(np.sum(w_tr_loc[a_tr_loc == 1])) / n_tr_f, 1e-6)

    rng = np.random.default_rng(int(shuffle_seed))
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    epochs_ran = 0

    for ep in range(1, eff_max_epochs + 1):
        epochs_ran = ep
        model.train()
        perm = tr_global[rng.permutation(len(tr_global))]
        for b_step, off in enumerate(range(0, len(perm), batch_size)):
            b_idx = perm[off : off + batch_size]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx,
                cache.patient_chunk_ids,
                cache.patient_chunk_days,
                cache.chunk_embs_f16,
                mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            Ab = torch.from_numpy(a_all[b_idx].astype(np.float32)).to(device)
            Yb = torch.from_numpy(y_all[b_idx].astype(np.float32)).to(device)
            Wb = torch.from_numpy(w_all[b_idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            with _fork_torch_rng(device, shuffle_seed * 31 + ep * 1009 + b_step * 17):
                le, ly0, ly1, br_max, br_att, _, _ = model(Xb, Mb)
            loss = _nuisance_loss_torch(
                le,
                ly0,
                ly1,
                br_max,
                br_att,
                Ab,
                Yb,
                Wb,
                outcome_type,
                arm_w_rate0=arm_w_rate0,
                arm_w_rate1=arm_w_rate1,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if not has_es:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue

        model.eval()
        acc = _new_val_acc()
        with torch.inference_mode():
            for off in range(0, len(es_global), 64):
                vb = es_global[off : off + 64]
                Xv, Mv = _build_chunk_batch_tensors(
                    vb,
                    cache.patient_chunk_ids,
                    cache.patient_chunk_days,
                    cache.chunk_embs_f16,
                    mean_vec,
                    exclude_cadence=cache.exclude_cadence,
                )
                Xv, Mv = Xv.to(device), Mv.to(device)
                Av = torch.from_numpy(a_all[vb].astype(np.float32)).to(device)
                Yv = torch.from_numpy(y_all[vb].astype(np.float32)).to(device)
                Wv = torch.from_numpy(w_all[vb].astype(np.float32)).to(device)
                lev, ly0v, ly1v, bm, ba, _, _ = model(Xv, Mv)
                _accumulate_val_nuisance_loss(acc, lev, ly0v, ly1v, bm, ba, Av, Yv, Wv, outcome_type)
        v_loss = _finalize_val_nuisance_loss(acc)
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
                b_idx,
                cache.patient_chunk_ids,
                cache.patient_chunk_days,
                cache.chunk_embs_f16,
                mean_vec,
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
    """Select top-K chunks per patient deterministically (ALWAYS called per split, never mixed)."""
    import torch
    import torch.nn.functional as F

    assert cache.chunk_embs_f16 is not None
    nuis_model.eval()
    sel_cids: list[list[int]] = []
    sel_days: list[list[float]] = []
    skeys = cache.uniq_sort_keys
    with torch.inference_mode():
        for off in range(0, len(indices), 64):
            b_idx = indices[off : off + 64]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx,
                cache.patient_chunk_ids,
                cache.patient_chunk_days,
                cache.chunk_embs_f16,
                mean_vec,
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
                # Canonical tie-breaking via (score desc, day asc, canonical_key asc)
                for j in range(c_sc_np.shape[2]):
                    scores_j = c_sc_np[r, :L, j]
                    pos = min(
                        range(L),
                        key=lambda p: (-float(scores_j[p]), float(days[p]), skeys[cids[p]]),
                    )
                    if pos not in seen and len(picked) < k_total:
                        seen.add(pos)
                        picked.append(pos)
                attn_ord = sorted(
                    range(L),
                    key=lambda p: (-float(attn_np[r, p]), float(days[p]), skeys[cids[p]]),
                )
                for pos in attn_ord:
                    if len(picked) >= k_total:
                        break
                    if pos not in seen:
                        seen.add(pos)
                        picked.append(pos)
                picked.sort(key=lambda p: (days[p], skeys[cids[p]]))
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
    with _fork_torch_rng(device, init_seed):
        model = UnfrozenCls(cache.model_path, unfreeze_layers=int(unfreeze_layers), bottleneck_dim=16).to(device)
    bert_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("bert.")]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("bert.")]
    param_groups: list[dict[str, Any]] = []
    if bert_p:
        param_groups.append({"params": bert_p, "lr": 3.5e-5, "weight_decay": 0.05})
    param_groups.append({"params": head_p, "lr": 1.5e-3, "weight_decay": 0.05})
    opt = torch.optim.AdamW(param_groups)

    has_es = len(es_loc) >= 2
    eff_max_epochs = int(max_epochs) if has_es else min(int(max_epochs), 3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_max_epochs), eta_min=2e-6)

    arm_w_rate0: float | None = None
    arm_w_rate1: float | None = None
    if outcome_type == "rmst":
        n_tr_f = float(max(len(tr_loc), 1))
        a_tr_l = a_global_for_sel[tr_loc]
        w_tr_l = w_global_for_sel[tr_loc]
        arm_w_rate0 = max(float(np.sum(w_tr_l[a_tr_l == 0])) / n_tr_f, 1e-6)
        arm_w_rate1 = max(float(np.sum(w_tr_l[a_tr_l == 1])) / n_tr_f, 1e-6)

    rng = np.random.default_rng(int(shuffle_seed))
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    epochs_ran = 0

    for ep in range(1, eff_max_epochs + 1):
        epochs_ran = ep
        model.train()
        perm = tr_loc[rng.permutation(len(tr_loc))]
        for b_step, off in enumerate(range(0, len(perm), batch_size)):
            b_idx = perm[off : off + batch_size]
            ids_b, am_b, days_b, mask_b = _build_token_batch_tensors(
                b_idx,
                sel_cids_all,
                sel_days_all,
                cache.tok_ids,
                cache.tok_am,
                device,
                exclude_cadence=cache.exclude_cadence,
            )
            Ab = torch.from_numpy(a_global_for_sel[b_idx].astype(np.float32)).to(device)
            Yb = torch.from_numpy(y_global_for_sel[b_idx].astype(np.float32)).to(device)
            Wb = torch.from_numpy(w_global_for_sel[b_idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            with _fork_torch_rng(device, shuffle_seed * 37 + ep * 1013 + b_step * 19):
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        le, ly0, ly1, bm, ba, _, _ = model(ids_b, am_b, days_b, mask_b)
                        loss = _nuisance_loss_torch(
                            le.float(),
                            ly0.float(),
                            ly1.float(),
                            bm.float(),
                            ba.float(),
                            Ab,
                            Yb,
                            Wb,
                            outcome_type,
                            arm_w_rate0=arm_w_rate0,
                            arm_w_rate1=arm_w_rate1,
                        )
                else:
                    le, ly0, ly1, bm, ba, _, _ = model(ids_b, am_b, days_b, mask_b)
                    loss = _nuisance_loss_torch(
                        le,
                        ly0,
                        ly1,
                        bm,
                        ba,
                        Ab,
                        Yb,
                        Wb,
                        outcome_type,
                        arm_w_rate0=arm_w_rate0,
                        arm_w_rate1=arm_w_rate1,
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

        if not has_es:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue

        model.eval()
        acc = _new_val_acc()
        with torch.inference_mode():
            for off in range(0, len(es_loc), 32):
                vb = es_loc[off : off + 32]
                ids_v, am_v, days_v, mask_v = _build_token_batch_tensors(
                    vb,
                    sel_cids_all,
                    sel_days_all,
                    cache.tok_ids,
                    cache.tok_am,
                    device,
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
                _accumulate_val_nuisance_loss(
                    acc, lev.float(), ly0v.float(), ly1v.float(), bm.float(), ba.float(), Av, Yv, Wv, outcome_type
                )
        v_loss = _finalize_val_nuisance_loss(acc)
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
                b_idx,
                sel_cids_all,
                sel_days_all,
                cache.tok_ids,
                cache.tok_am,
                device,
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
    w_all: np.ndarray | None = None,
    device: Any,
    init_seed: int,
    shuffle_seed: int,
    max_epochs: int = 28,
    patience: int = 6,
    batch_size: int = 48,
) -> tuple[Any, bool]:
    """Fit Stage B orthogonal Bernoulli DINA (binary) or IPCW Robinson R-loss (continuous/RMST) MIL.

    For RMST, EVERY calculation (constant intercept ``d0``, baseline validation loss ``es_const``,
    unbiased fixed-denominator minibatch loss, and early-stop validation loss) uses the IPCW
    weights ``w_all`` (zeroing censored rows so censoring time never leaks as an effect!).
    If ``es_global`` is empty or has zero IPCW weight, returns the constant-effect model with
    ``accepted=False`` (never reusing gradient rows for acceptance!).
    """
    import torch
    import torch.nn.functional as F

    assert cache.chunk_embs_f16 is not None
    w_eff = np.ones(len(a_all), dtype=np.float64) if w_all is None else np.asarray(w_all, dtype=np.float64)
    has_es = len(es_global) >= 2

    if outcome_type == "binary":
        from oci.models.dina import constant_effect as dina_const
        from oci.models.dina import loss as dina_loss_np
        from oci.models.dina import nuisances as dina_nuis

        dn_tr = dina_nuis(
            np.clip(e_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
            np.clip(m0_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
            np.clip(m1_hat_all[tr_global], 1e-4, 1.0 - 1e-4),
        )
        try:
            d0 = float(dina_const(y_all[tr_global], a_all[tr_global], dn_tr["a"], dn_tr["nu"]))
        except ValueError:
            d0 = 0.0
        a_dina_full = np.zeros(len(a_all), dtype=np.float32)
        nu_dina_full = np.zeros(len(a_all), dtype=np.float32)
        a_dina_full[tr_global] = dn_tr["a"].astype(np.float32)
        nu_dina_full[tr_global] = dn_tr["nu"].astype(np.float32)
        if has_es:
            dn_es = dina_nuis(
                np.clip(e_hat_all[es_global], 1e-4, 1.0 - 1e-4),
                np.clip(m0_hat_all[es_global], 1e-4, 1.0 - 1e-4),
                np.clip(m1_hat_all[es_global], 1e-4, 1.0 - 1e-4),
            )
            a_dina_full[es_global] = dn_es["a"].astype(np.float32)
            nu_dina_full[es_global] = dn_es["nu"].astype(np.float32)
            es_const = float(
                dina_loss_np(y_all[es_global], a_all[es_global], dn_es["a"], dn_es["nu"], d0).mean()
            )
        else:
            es_const = float("inf")
        w_tr_mean = 1.0
        w_es_sum = float(len(es_global))
    else:
        # IPCW-weighted Robinson orthogonal R-loss (w_eff == 1 for continuous; IPCW for RMST)
        e_c = np.clip(e_hat_all, 0.02, 0.98)
        m_c = e_c * m1_hat_all + (1.0 - e_c) * m0_hat_all
        w_res = (a_all - e_c).astype(np.float64)
        y_res = (y_all - m_c).astype(np.float64)
        w_tr_arr = np.maximum(w_eff[tr_global], 0.0)
        w_tr_sum = float(np.sum(w_tr_arr))
        denom = float(np.sum(w_tr_arr * (w_res[tr_global] ** 2)))
        if w_tr_sum < 1e-6 or denom < 1e-6:
            d0 = 0.0
            with _fork_torch_rng(device, init_seed):
                model_zero = SharpEffectMIL(in_dim=cache.embed_dim + 2, init_delta0=0.0).to(device)
            model_zero.eval()
            return model_zero, False
        d0 = float(np.sum(w_tr_arr * w_res[tr_global] * y_res[tr_global]) / denom)
        w_tr_mean = max(w_tr_sum / float(max(len(tr_global), 1)), 1e-6)
        w_es_arr = np.maximum(w_eff[es_global], 0.0) if has_es else np.zeros(0, dtype=np.float64)
        w_es_sum = float(np.sum(w_es_arr))
        if has_es and w_es_sum >= 1e-6:
            es_const = float(np.sum(w_es_arr * ((y_res[es_global] - w_res[es_global] * d0) ** 2)) / w_es_sum)
        else:
            es_const = float("inf")
            has_es = False
        a_dina_full = w_res.astype(np.float32)
        nu_dina_full = y_res.astype(np.float32)

    with _fork_torch_rng(device, init_seed):
        model = SharpEffectMIL(in_dim=cache.embed_dim + 2, init_delta0=d0).to(device)

    # Without an independent validation split with positive weight, withhold non-constant effect!
    if not has_es or w_es_sum < 1e-6:
        model.eval()
        return model, False

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=1e-4)

    rng = np.random.default_rng(int(shuffle_seed))
    best_val = es_const
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    accepted = False
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = tr_global[rng.permutation(len(tr_global))]
        for b_step, off in enumerate(range(0, len(perm), batch_size)):
            b_idx = perm[off : off + batch_size]
            Xb, Mb = _build_chunk_batch_tensors(
                b_idx,
                cache.patient_chunk_ids,
                cache.patient_chunk_days,
                cache.chunk_embs_f16,
                mean_vec,
                exclude_cadence=cache.exclude_cadence,
            )
            Xb, Mb = Xb.to(device), Mb.to(device)
            opt.zero_grad(set_to_none=True)
            with _fork_torch_rng(device, shuffle_seed * 41 + ep * 1019 + b_step * 23):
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
                w_ipcw = torch.from_numpy((np.maximum(w_eff[b_idx], 0.0) / w_tr_mean).astype(np.float32)).to(device)
                loss = torch.mean(w_ipcw * ((yrb - wb * delta_b) ** 2))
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
                    vb,
                    cache.patient_chunk_ids,
                    cache.patient_chunk_days,
                    cache.chunk_embs_f16,
                    mean_vec,
                    exclude_cadence=cache.exclude_cadence,
                )
                Xv, Mv = Xv.to(device), Mv.to(device)
                dv, _, _ = model(Xv, Mv)
                dv_l.append(dv.cpu().numpy())
        dv_all = np.concatenate(dv_l)
        if outcome_type == "binary":
            from oci.models.dina import loss as dina_loss_np

            v_loss = float(
                dina_loss_np(
                    y_all[es_global], a_all[es_global], a_dina_full[es_global], nu_dina_full[es_global], dv_all
                ).mean()
            )
        else:
            w_es_arr = np.maximum(w_eff[es_global], 0.0)
            v_loss = float(
                np.sum(w_es_arr * ((nu_dina_full[es_global] - a_dina_full[es_global] * dv_all) ** 2)) / w_es_sum
            )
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
                b_idx,
                cache.patient_chunk_ids,
                cache.patient_chunk_days,
                cache.chunk_embs_f16,
                mean_vec,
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
    """Assemble canonical + bottleneck columns on a common raw outcome scale (no duplicate non-binary cols)."""
    le = np.clip(pred["le"], -10.0, 10.0)
    pe = expit(le)
    if outcome_type == "binary":
        ly0 = np.clip(pred["ly0"], -10.0, 10.0)
        ly1 = np.clip(pred["ly1"], -10.0, 10.0)
        m0 = expit(ly0)
        m1 = expit(ly1)
        from oci.models.dina import counterfactuals as dina_cf
        from oci.models.dina import nuisances as dina_nuis

        dn = dina_nuis(np.clip(pe, 1e-4, 1.0 - 1e-4), np.clip(m0, 1e-4, 1.0 - 1e-4), np.clip(m1, 1e-4, 1.0 - 1e-4))
        c0, c1 = dina_cf(np.clip(eff_delta, -10.0, 10.0), dn["a"], dn["nu"])
        eff_cate = c1 - c0
        br_max = np.clip(pred["br_max"], -10.0, 10.0)
        br_att = np.clip(pred["br_att"], -10.0, 10.0)
        eff_cols = [np.clip(eff_delta, -10.0, 10.0), np.clip(eff_cate, -10.0, 10.0)]
        eff_names = ["mil__eff_delta", "mil__eff_cate"]
    elif outcome_type == "rmst":
        m0 = np.clip(pred["ly0"], 0.0, 1.0)
        m1 = np.clip(pred["ly1"], 0.0, 1.0)
        eff_cate = np.clip(eff_delta, -1.0, 1.0)
        br_max = np.column_stack([np.clip(pred["br_max"][:, 0], -10.0, 10.0), np.clip(pred["br_max"][:, 1:], 0.0, 1.0)])
        br_att = np.column_stack([np.clip(pred["br_att"][:, 0], -10.0, 10.0), np.clip(pred["br_att"][:, 1:], 0.0, 1.0)])
        eff_cols = [eff_cate]
        eff_names = ["mil__eff_cate"]
    else:
        # Continuous: already restored to raw common outcome scale before pooling!
        m0 = np.clip(pred["ly0"], -1e6, 1e6)
        m1 = np.clip(pred["ly1"], -1e6, 1e6)
        eff_cate = np.clip(eff_delta, -1e6, 1e6)
        br_max = np.column_stack([np.clip(pred["br_max"][:, 0], -10.0, 10.0), np.clip(pred["br_max"][:, 1:], -1e6, 1e6)])
        br_att = np.column_stack([np.clip(pred["br_att"][:, 0], -10.0, 10.0), np.clip(pred["br_att"][:, 1:], -1e6, 1e6)])
        eff_cols = [eff_cate]
        eff_names = ["mil__eff_cate"]

    prog = 0.5 * (m0 + m1)
    t_diff = m1 - m0
    b = np.clip(pred["b"], -10.0, 10.0)
    mat = np.column_stack(
        [
            le,
            pe,
            m0,
            m1,
            prog,
            t_diff,
            br_max,
            br_att,
            *eff_cols,
            b,
        ]
    ).astype(np.float64)
    mat = np.where(np.isfinite(mat), mat, 0.0)
    names = (
        [
            "mil__logit_e",
            "mil__prob_e",
            "mil__mu0",
            "mil__mu1",
            "mil__prog",
            "mil__t_diff",
            "mil__max_e",
            "mil__max_y0",
            "mil__max_y1",
            "mil__att_e",
            "mil__att_y0",
            "mil__att_y1",
        ]
        + eff_names
        + [f"mil__b{j:02d}" for j in range(b.shape[1])]
    )
    return mat, names


def _canonical_arm_flip(a_vec: np.ndarray) -> bool:
    """Return a deterministic flip flag strictly from ``a_vec`` such that flip(1-a) == not flip(a).

    Used so training runs on the exact same canonical binary vector ``a_can`` under global
    treatment relabeling ``A <-> 1 - A`` (eliminating even 1-ULP float32 gradient order drift).
    """
    a = np.asarray(a_vec, dtype=np.int64).reshape(-1)
    if a.size == 0:
        return False
    n1 = int(np.sum(a == 1))
    n0 = int(a.size - n1)
    if n1 != n0:
        return n1 > n0
    return bool(a[0] == 1)


def _flip_stage_a_pred_dict(p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map Stage A predictions trained on (1 - A) back to original A orientation."""
    out = {k: v.copy() for k, v in p.items()}
    out["le"] = -out["le"]
    out["ly0"], out["ly1"] = p["ly1"].copy(), p["ly0"].copy()
    for bk in ("br_max", "br_att"):
        arr = p[bk].copy()
        arr[:, 0] = -arr[:, 0]
        arr[:, 1], arr[:, 2] = p[bk][:, 2].copy(), p[bk][:, 1].copy()
        out[bk] = arr
    return out


def canonicalize_mil_matrix_for_arms(
    Z: np.ndarray,
    a_ref: np.ndarray,
    outcome_type: str,
) -> np.ndarray:
    """Apply canonical arm orientation strictly from ``a_ref`` so X_mil(1-A) == X_mil(A) bit-for-bit."""
    if Z is None or Z.shape[1] == 0 or not _canonical_arm_flip(a_ref):
        return Z
    out = np.asarray(Z, dtype=np.float64).copy()
    # Columns: 0:le, 1:pe, 2:m0, 3:m1, 4:prog, 5:t_diff,
    #          6:max_e, 7:max_y0, 8:max_y1, 9:att_e, 10:att_y0, 11:att_y1,
    #          12:(eff_delta if bin else eff_cate), [13:eff_cate if bin], b00..b15
    out[:, 0] = -out[:, 0]
    out[:, 1] = expit(np.clip(out[:, 0], -10.0, 10.0))
    out[:, 2], out[:, 3] = Z[:, 3], Z[:, 2]
    out[:, 5] = -out[:, 5]
    out[:, 6] = -out[:, 6]
    out[:, 7], out[:, 8] = Z[:, 8], Z[:, 7]
    out[:, 9] = -out[:, 9]
    out[:, 10], out[:, 11] = Z[:, 11], Z[:, 10]
    out[:, 12] = -out[:, 12]
    if outcome_type == "binary" and out.shape[1] > 13:
        out[:, 13] = -out[:, 13]
    return out


def _unscale_continuous_pred_dict(p: dict[str, np.ndarray], mu_y: float, sd_y: float) -> dict[str, np.ndarray]:
    """Restore raw continuous outcome scale to Stage A predictions BEFORE pooling across folds."""
    out = {k: v.copy() for k, v in p.items()}
    out["ly0"] = out["ly0"] * sd_y + mu_y
    out["ly1"] = out["ly1"] * sd_y + mu_y
    out["br_max"][:, 1:] = out["br_max"][:, 1:] * sd_y + mu_y
    out["br_att"][:, 1:] = out["br_att"][:, 1:] * sd_y + mu_y
    return out


def _fit_one_mil_unit(
    fit_glob: np.ndarray,
    eval_groups: dict[str, np.ndarray],
    a_full: np.ndarray,
    y_raw_full: np.ndarray,
    t_norm_full: np.ndarray | None,
    ev_full: np.ndarray | None,
    outcome_type: str,
    cache: MILStudyChunkCache,
    *,
    SharpNuisanceMIL: Any,
    SharpEffectMIL: Any,
    UnfrozenCls: Any,
    use_tier2: bool,
    device: Any,
    top_k_chunks: int,
    unfreeze_layers: int,
    max_epochs_tier1: int,
    max_epochs_tier2: int,
    init_seed_nuis: int,
    init_seed_eff: int,
    split_seed: int,
    shuffle_seed: int,
    z_cens_full: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], bool, int, dict[str, int]]:
    """Train ONE strictly self-contained Stage A + honest OOF Stage B MIL model on ``fit_glob``.

    Guarantees:
    - ZERO access to any row outside ``fit_glob`` for scaling, IPCW, chunk mean, chunk selection,
      early stopping, or Stage B acceptance.
    - Disjoint ``(grad, es_a, es_b)`` internal split (0 shared rows between Stage A & Stage B).
    - Stage B uses strictly 2-fold internal OOF Tier 1 nuisances fitted inside ``grad`` (never
      in-sample Stage A / Tier 2 predictions!).
    - Each split in ``eval_groups`` is scored in its own isolated call (never concatenated!).
    - Continuous predictions are restored to the raw common outcome scale before returning.
    """
    import torch

    use_cuda = str(device).startswith("cuda")
    n_total = len(a_full)
    # Canonical arm orientation strictly from fit_glob -> exact 0.0 bit-for-bit A <-> 1 - A symmetry!
    flip_fit = _canonical_arm_flip(a_full[fit_glob])
    if flip_fit:
        a_work_full = a_full.copy()
        a_work_full[fit_glob] = 1 - a_full[fit_glob]
    else:
        a_work_full = a_full
    a_fit = a_work_full[fit_glob]
    g_loc, esa_loc, esb_loc = _split_train_es_a_es_b(a_fit, seed=split_seed, val_frac=0.10)
    grad_glob = fit_glob[g_loc]
    esa_glob = fit_glob[esa_loc]
    esb_glob = fit_glob[esb_loc]

    split_info = {
        "n_fit": int(len(fit_glob)),
        "n_grad": int(len(grad_glob)),
        "n_es_a": int(len(esa_glob)),
        "n_es_b": int(len(esb_glob)),
        "overlap_grad_esa": int(len(np.intersect1d(grad_glob, esa_glob))),
        "overlap_grad_esb": int(len(np.intersect1d(grad_glob, esb_glob))),
        "overlap_esa_esb": int(len(np.intersect1d(esa_glob, esb_glob))),
    }

    # Explicit no-note guard on grad_glob itself (prevents validation/query-only notes from activating fits)
    if not _subset_has_real_notes(cache, grad_glob):
        zero_sa = {gname: _zero_pred_accum(len(g_idx)) for gname, g_idx in eval_groups.items()}
        zero_eff = {gname: np.zeros(len(g_idx), dtype=np.float64) for gname, g_idx in eval_groups.items()}
        return zero_sa, zero_eff, False, 0, split_info

    # Per-patient conditional censoring features (row-independent: frozen chunk mean + optional Z_aux)
    Z_cens_all: np.ndarray | None = None
    if outcome_type == "rmst" and t_norm_full is not None and ev_full is not None:
        all_idx_arr = np.arange(n_total, dtype=np.int64)
        Z_chunk_m = _patient_mean_chunk_matrix(all_idx_arr, cache)
        if z_cens_full is not None and z_cens_full.shape[0] == n_total and z_cens_full.shape[1] > 0:
            Z_cens_all = np.hstack([Z_chunk_m, np.asarray(z_cens_full, dtype=np.float64)])
        else:
            Z_cens_all = Z_chunk_m

    # Strictly grad-only continuous scaling or conditional RMST IPCW curves (never touching es_a or es_b!)
    y_work_full = np.zeros(n_total, dtype=np.float64)
    w_work_full = np.ones(n_total, dtype=np.float64)
    mu_y, sd_y = 0.0, 1.0
    if outcome_type == "continuous":
        mu_y = float(np.mean(y_raw_full[grad_glob]))
        sd_y = max(float(np.std(y_raw_full[grad_glob])), 1e-6)
        y_work_full[fit_glob] = (y_raw_full[fit_glob] - mu_y) / sd_y
    elif outcome_type == "rmst" and t_norm_full is not None and ev_full is not None:
        cens_models_grad = _fit_conditional_censoring_model(
            t_norm_full[grad_glob],
            ev_full[grad_glob],
            a_work_full[grad_glob],
            Z_cens_all[grad_glob] if Z_cens_all is not None else None,
        )
        y_f, w_f = _apply_conditional_censoring_model(
            t_norm_full[fit_glob],
            ev_full[fit_glob],
            a_work_full[fit_glob],
            Z_cens_all[fit_glob] if Z_cens_all is not None else None,
            cens_models_grad,
        )
        y_work_full[fit_glob] = y_f
        w_work_full[fit_glob] = w_f
    else:
        y_work_full[fit_glob] = y_raw_full[fit_glob]

    mean_vec = _fold_chunk_mean(grad_glob, cache.patient_chunk_ids, cache.chunk_embs_f16)
    m_t1, ep_t1 = _train_tier1_nuisance_model(
        SharpNuisanceMIL,
        grad_glob,
        esa_glob,
        a_work_full,
        y_work_full,
        w_work_full,
        outcome_type,
        cache,
        mean_vec,
        device=device,
        init_seed=init_seed_nuis,
        shuffle_seed=shuffle_seed,
        max_epochs=max_epochs_tier1 if not use_tier2 else min(22, max_epochs_tier1),
        patience=7 if not use_tier2 else 5,
    )

    stage_a_preds: dict[str, dict[str, np.ndarray]] = {}
    if not use_tier2:
        ep_used = ep_t1
        for gname, g_idx in eval_groups.items():
            p_g = _predict_tier1_nuisance_model(m_t1, g_idx, cache, mean_vec, device=device)
            if outcome_type == "continuous":
                p_g = _unscale_continuous_pred_dict(p_g, mu_y, sd_y)
            if flip_fit:
                p_g = _flip_stage_a_pred_dict(p_g)
            stage_a_preds[gname] = p_g
        del m_t1
    else:
        # Select top-K chunks per split SEPARATELY (never concatenating ctx/va/q batches!)
        sel_grad_c, sel_grad_d = _select_top_k_chunks_using_model(
            m_t1, grad_glob, cache, mean_vec, k_total=int(top_k_chunks), device=device
        )
        sel_esa_c, sel_esa_d = (
            _select_top_k_chunks_using_model(
                m_t1, esa_glob, cache, mean_vec, k_total=int(top_k_chunks), device=device
            )
            if len(esa_glob) > 0
            else ([], [])
        )
        eval_sel: dict[str, tuple[list[list[int]], list[list[float]]]] = {}
        for gname, g_idx in eval_groups.items():
            eval_sel[gname] = _select_top_k_chunks_using_model(
                m_t1, g_idx, cache, mean_vec, k_total=int(top_k_chunks), device=device
            )
        del m_t1
        if use_cuda:
            torch.cuda.empty_cache()

        sel_fit_c = sel_grad_c + sel_esa_c
        sel_fit_d = sel_grad_d + sel_esa_d
        fit_pair_glob = np.concatenate([grad_glob, esa_glob]) if len(esa_glob) > 0 else grad_glob
        tr_loc_t2 = np.arange(len(grad_glob), dtype=np.int64)
        es_loc_t2 = np.arange(len(grad_glob), len(fit_pair_glob), dtype=np.int64)

        m_t2, ep_t2 = _train_tier2_unfrozen_nuisance_model(
            UnfrozenCls,
            tr_loc_t2,
            es_loc_t2,
            sel_fit_c,
            sel_fit_d,
            a_work_full[fit_pair_glob],
            y_work_full[fit_pair_glob],
            w_work_full[fit_pair_glob],
            outcome_type,
            cache,
            device=device,
            unfreeze_layers=int(unfreeze_layers),
            init_seed=init_seed_nuis,
            shuffle_seed=shuffle_seed,
            max_epochs=int(max_epochs_tier2),
            patience=3,
        )
        ep_used = ep_t2
        for gname, g_idx in eval_groups.items():
            sc, sd_l = eval_sel[gname]
            p_g = _predict_tier2_unfrozen_nuisance_model(
                m_t2, np.arange(len(g_idx), dtype=np.int64), sc, sd_l, cache, device=device
            )
            if outcome_type == "continuous":
                p_g = _unscale_continuous_pred_dict(p_g, mu_y, sd_y)
            if flip_fit:
                p_g = _flip_stage_a_pred_dict(p_g)
            stage_a_preds[gname] = p_g
        del m_t2
        if use_cuda:
            torch.cuda.empty_cache()

    # Stage B: compute strictly 2-fold INTERNAL OOF Tier 1 nuisances inside grad_glob
    # (NEVER in-sample Stage A / Tier 2 predictions, NEVER reusing es_a for es_b!)
    e_hat_full = np.full(n_total, 0.5, dtype=np.float64)
    m0_hat_full = np.zeros(n_total, dtype=np.float64)
    m1_hat_full = np.zeros(n_total, dtype=np.float64)
    can_oof_b = (
        len(esb_glob) >= 2
        and len(grad_glob) >= 16
        and min(int(np.sum(a_work_full[grad_glob] == 0)), int(np.sum(a_work_full[grad_glob] == 1))) >= 4
    )
    if can_oof_b:
        b_folds = _swap_symmetric_2fold(a_work_full[grad_glob], seed=split_seed + 557)
        esb_le = np.zeros(len(esb_glob), dtype=np.float64)
        esb_ly0_raw = np.zeros(len(esb_glob), dtype=np.float64)
        esb_ly1_raw = np.zeros(len(esb_glob), dtype=np.float64)
        w_stage_b_full = w_work_full.copy()
        for bf in (0, 1):
            btr = grad_glob[b_folds != bf]
            bva = grad_glob[b_folds == bf]
            # Strictly btr-only outcome scaling / conditional censoring (EXACT 0.0 bva leakage!)
            y_b_work = np.zeros(n_total, dtype=np.float64)
            w_b_work = np.ones(n_total, dtype=np.float64)
            mu_yb, sd_yb = 0.0, 1.0
            if outcome_type == "continuous":
                mu_yb = float(np.mean(y_raw_full[btr]))
                sd_yb = max(float(np.std(y_raw_full[btr])), 1e-6)
                y_b_work[btr] = (y_raw_full[btr] - mu_yb) / sd_yb
            elif outcome_type == "rmst" and t_norm_full is not None and ev_full is not None:
                cens_b = _fit_conditional_censoring_model(
                    t_norm_full[btr],
                    ev_full[btr],
                    a_work_full[btr],
                    Z_cens_all[btr] if Z_cens_all is not None else None,
                )
                y_btr, w_btr = _apply_conditional_censoring_model(
                    t_norm_full[btr],
                    ev_full[btr],
                    a_work_full[btr],
                    Z_cens_all[btr] if Z_cens_all is not None else None,
                    cens_b,
                )
                y_b_work[btr] = y_btr
                w_b_work[btr] = w_btr
                # Out-of-fold conditional IPCW weights for Stage B on bva!
                _, w_bva = _apply_conditional_censoring_model(
                    t_norm_full[bva],
                    ev_full[bva],
                    a_work_full[bva],
                    Z_cens_all[bva] if Z_cens_all is not None else None,
                    cens_b,
                )
                w_stage_b_full[bva] = w_bva
            else:
                y_b_work[btr] = y_raw_full[btr]

            mv_b = _fold_chunk_mean(btr, cache.patient_chunk_ids, cache.chunk_embs_f16)
            m_b, _ = _train_tier1_nuisance_model(
                SharpNuisanceMIL,
                btr,
                np.zeros(0, dtype=np.int64),
                a_work_full,
                y_b_work,
                w_b_work,
                outcome_type,
                cache,
                mv_b,
                device=device,
                init_seed=init_seed_nuis,
                shuffle_seed=shuffle_seed + 43 + bf * 17,
                max_epochs=min(12, max_epochs_tier1),
                patience=5,
            )
            p_bva = _predict_tier1_nuisance_model(m_b, bva, cache, mv_b, device=device)
            p_besb = _predict_tier1_nuisance_model(m_b, esb_glob, cache, mv_b, device=device)
            del m_b
            e_hat_full[bva] = expit(np.clip(p_bva["le"], -10.0, 10.0))
            if outcome_type == "binary":
                m0_hat_full[bva] = expit(np.clip(p_bva["ly0"], -10.0, 10.0))
                m1_hat_full[bva] = expit(np.clip(p_bva["ly1"], -10.0, 10.0))
                esb_ly0_raw += p_besb["ly0"] * 0.5
                esb_ly1_raw += p_besb["ly1"] * 0.5
            elif outcome_type == "continuous":
                # Restore btr-only predictions to raw units, then align to grad_glob common units
                m0_raw_b = p_bva["ly0"] * sd_yb + mu_yb
                m1_raw_b = p_bva["ly1"] * sd_yb + mu_yb
                m0_hat_full[bva] = (m0_raw_b - mu_y) / sd_y
                m1_hat_full[bva] = (m1_raw_b - mu_y) / sd_y
                esb_ly0_raw += (p_besb["ly0"] * sd_yb + mu_yb) * 0.5
                esb_ly1_raw += (p_besb["ly1"] * sd_yb + mu_yb) * 0.5
            else:
                m0_hat_full[bva] = p_bva["ly0"]
                m1_hat_full[bva] = p_bva["ly1"]
                esb_ly0_raw += p_besb["ly0"] * 0.5
                esb_ly1_raw += p_besb["ly1"] * 0.5
            esb_le += p_besb["le"] * 0.5
        e_hat_full[esb_glob] = expit(np.clip(esb_le, -10.0, 10.0))
        if outcome_type == "binary":
            m0_hat_full[esb_glob] = expit(np.clip(esb_ly0_raw, -10.0, 10.0))
            m1_hat_full[esb_glob] = expit(np.clip(esb_ly1_raw, -10.0, 10.0))
        elif outcome_type == "continuous":
            m0_hat_full[esb_glob] = (esb_ly0_raw - mu_y) / sd_y
            m1_hat_full[esb_glob] = (esb_ly1_raw - mu_y) / sd_y
        else:
            m0_hat_full[esb_glob] = esb_ly0_raw
            m1_hat_full[esb_glob] = esb_ly1_raw

        m_eff, acc_b = _train_stage_b_effect_mil(
            SharpEffectMIL,
            grad_glob,
            esb_glob,
            a_work_full,
            y_work_full,
            e_hat_full,
            m0_hat_full,
            m1_hat_full,
            outcome_type,
            cache,
            mean_vec,
            w_all=w_stage_b_full,
            device=device,
            init_seed=init_seed_eff,
            shuffle_seed=shuffle_seed + 193,
        )
        eff_preds: dict[str, np.ndarray] = {}
        for gname, g_idx in eval_groups.items():
            dv = _predict_stage_b_effect_mil(m_eff, g_idx, cache, mean_vec, device=device)
            if outcome_type == "continuous":
                dv = dv * sd_y
            if flip_fit:
                dv = -dv
            eff_preds[gname] = dv
        del m_eff
    else:
        acc_b = False
        eff_preds = {gname: np.zeros(len(g_idx), dtype=np.float64) for gname, g_idx in eval_groups.items()}

    if use_cuda:
        torch.cuda.empty_cache()

    return stage_a_preds, eff_preds, bool(acc_b), int(ep_used), split_info


def _zero_pred_accum(n: int) -> dict[str, np.ndarray]:
    return {
        "le": np.zeros(n, dtype=np.float64),
        "ly0": np.zeros(n, dtype=np.float64),
        "ly1": np.zeros(n, dtype=np.float64),
        "br_max": np.zeros((n, 3), dtype=np.float64),
        "br_att": np.zeros((n, 3), dtype=np.float64),
        "b": np.zeros((n, 16), dtype=np.float64),
    }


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
    build_inner_bundles: bool = True,
    z_cens_tr: np.ndarray | None = None,
) -> FoldMILResult:
    """Fit Sharp MIL strictly on ``tr_idx`` with exact outer, query, AND inner-fold decoupling.

    Guarantees EXACT 0.0 leakage:
      - from ``va_idx`` or ``query`` into ``tr_idx`` (or from ``query`` into ``va_idx``),
      - from ``tr_idx[in_folds == m]`` into ``Z_tr[in_folds == m]``, AND
      - from ``tr_idx[in_folds == m]`` into ``inner_fold_bundles[m]`` (used by V3.5's downstream
        inner propensity, arm-outcome, RMST, and CATE fits predicting ``in_folds == m``) AND
        into ``single_fold_bundles[a]`` for ``a != m``!
    """
    has_tok = (cache.tok_ids is not None) and (cache.tok_am is not None)
    validated_mode = validate_mil_config(mode, has_custom_encode_fn=(cache.model_path == "custom_encode_fn"))
    if validated_mode == "tier2_unfrozen" and not has_tok:
        raise ValueError("mil_mode='tier2_unfrozen' requested but MILStudyChunkCache has no token arrays.")

    n_tr, n_va, n_q = len(tr_idx), len(va_idx), int(cache.n_q)
    if (not cache.active) or cache.chunk_embs_f16 is None or n_tr < 24:
        return _empty_fold_mil(n_tr, n_va, n_q)
    # Strictly tr_idx-only note availability gate (validation-only notes NEVER activate MIL!)
    tr_idx_arr = np.asarray(tr_idx, dtype=np.int64)
    if not _subset_has_real_notes(cache, tr_idx_arr):
        return _empty_fold_mil(n_tr, n_va, n_q)
    if int(np.sum(a_tr_int == 0)) < 4 or int(np.sum(a_tr_int == 1)) < 4:
        return _empty_fold_mil(n_tr, n_va, n_q)

    t0 = time.perf_counter()
    import torch

    dev, use_cuda = _resolve_torch_device(device)
    SharpNuisanceMIL, SharpEffectMIL, UnfrozenCls = _make_mil_modules()
    use_tier2 = validated_mode == "tier2_unfrozen"
    eff_unfreeze = max(0, int(unfreeze_layers)) if use_tier2 else 0

    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    va_idx = np.asarray(va_idx, dtype=np.int64)
    q_idx = np.arange(cache.n_ctx, cache.n_ctx + n_q, dtype=np.int64)
    in_folds = np.asarray(in_folds, dtype=np.int64)
    uniq_in = np.unique(in_folds)
    n_in = len(uniq_in)

    n_total = cache.n_ctx + n_q
    a_full = np.zeros(n_total, dtype=np.int64)
    a_full[tr_idx] = np.asarray(a_tr_int, dtype=np.int64)
    y_raw_full = np.zeros(n_total, dtype=np.float64)
    y_raw_full[tr_idx] = np.asarray(y_tr_raw, dtype=np.float64)

    t_norm_full: np.ndarray | None = None
    ev_full: np.ndarray | None = None
    z_cens_full: np.ndarray | None = None
    if outcome_type == "rmst" and t_tr_norm is not None and ev_tr is not None:
        t_norm_full = np.zeros(n_total, dtype=np.float64)
        ev_full = np.zeros(n_total, dtype=np.int8)
        t_norm_full[tr_idx] = np.asarray(t_tr_norm, dtype=np.float64)
        ev_full[tr_idx] = np.asarray(ev_tr, dtype=np.int8)
        if z_cens_tr is not None and z_cens_tr.ndim == 2 and z_cens_tr.shape[0] == n_tr and z_cens_tr.shape[1] > 0:
            z_cens_full = np.zeros((n_total, z_cens_tr.shape[1]), dtype=np.float64)
            z_cens_full[tr_idx] = np.asarray(z_cens_tr, dtype=np.float64)

    init_seed_nuis = int(seed * 97 + fold_k * 1009 + 701)
    init_seed_eff = int(seed * 97 + fold_k * 1009 + 1907)

    # 1. Full-tr M_in-fold OOF MIL -> (Z_tr, Z_va, Z_q) for final outer-fold refit predicting va & q
    tr_preds = _zero_pred_accum(n_tr)
    va_preds = _zero_pred_accum(n_va)
    q_preds = _zero_pred_accum(n_q)
    tr_eff_delta = np.zeros(n_tr, dtype=np.float64)
    va_eff_delta = np.zeros(n_va, dtype=np.float64)
    q_eff_delta = np.zeros(n_q, dtype=np.float64)

    ep_counts: list[int] = []
    split_counts: list[dict[str, int]] = []
    dina_acc_fits = 0
    dina_total_fits = 0

    for m_pos, m in enumerate(uniq_in):
        itr_loc = np.where(in_folds != m)[0]
        iva_loc = np.where(in_folds == m)[0]
        itr_glob = tr_idx[itr_loc]
        iva_glob = tr_idx[iva_loc]

        sa_p, eff_p, acc_m, ep_m, s_info = _fit_one_mil_unit(
            itr_glob,
            {"iva": iva_glob, "va": va_idx, "q": q_idx},
            a_full,
            y_raw_full,
            t_norm_full,
            ev_full,
            outcome_type,
            cache,
            SharpNuisanceMIL=SharpNuisanceMIL,
            SharpEffectMIL=SharpEffectMIL,
            UnfrozenCls=UnfrozenCls,
            use_tier2=use_tier2,
            device=dev,
            top_k_chunks=int(top_k_chunks),
            unfreeze_layers=eff_unfreeze,
            max_epochs_tier1=int(max_epochs_tier1),
            max_epochs_tier2=int(max_epochs_tier2),
            init_seed_nuis=init_seed_nuis,
            init_seed_eff=init_seed_eff,
            split_seed=init_seed_nuis + 37 * int(m) + 11,
            shuffle_seed=init_seed_nuis + 101 * int(m_pos) + 13,
            z_cens_full=z_cens_full,
        )
        ep_counts.append(ep_m)
        split_counts.append(s_info)
        dina_total_fits += 1
        if acc_m:
            dina_acc_fits += 1

        for kp in tr_preds:
            tr_preds[kp][iva_loc] = sa_p["iva"][kp]
            va_preds[kp] += sa_p["va"][kp] / float(n_in)
            q_preds[kp] += sa_p["q"][kp] / float(n_in)
        tr_eff_delta[iva_loc] = eff_p["iva"]
        va_eff_delta += eff_p["va"] / float(n_in)
        q_eff_delta += eff_p["q"] / float(n_in)

    Z_tr, names = _assemble_mil_feature_matrix(tr_preds, tr_eff_delta, outcome_type)
    Z_va, _ = _assemble_mil_feature_matrix(va_preds, va_eff_delta, outcome_type)
    Z_q, _ = _assemble_mil_feature_matrix(q_preds, q_eff_delta, outcome_type)

    # 2. Strictly I_m-free inner-fold MIL bundles for downstream V3.5 inner CV (EXACT 0.0 decoupling!)
    inner_fold_bundles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    single_fold_bundles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    inner_sub_splits: dict[int, np.ndarray] = {}
    inner_sub_tr_means: dict[int, dict[int, dict[str, float]]] = {}
    if build_inner_bundles:
        if n_in == 3:
            # Fast exact 3-fold reuse: train 3 single-fold models f_0 (on I_0), f_1 (on I_1), f_2 (on I_2)
            # -> inner fold m=0 uses ONLY {f_1, f_2} (EXACT 0.0 I_0 dependence!)
            fold_preds: dict[int, tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]] = {}
            fold_locs = {int(u): np.where(in_folds == u)[0] for u in uniq_in}
            can_single_tier = all(
                len(fold_locs[int(u)]) >= 12
                and min(
                    int(np.sum(a_tr_int[fold_locs[int(u)]] == 0)),
                    int(np.sum(a_tr_int[fold_locs[int(u)]] == 1)),
                )
                >= 2
                for u in uniq_in
            )
            if can_single_tier:
                for u in uniq_in:
                    ui = int(u)
                    others = {f"f{int(v)}": tr_idx[fold_locs[int(v)]] for v in uniq_in if int(v) != ui}
                    sa_u, eff_u, _, _, _ = _fit_one_mil_unit(
                        tr_idx[fold_locs[ui]],
                        others,
                        a_full,
                        y_raw_full,
                        t_norm_full,
                        ev_full,
                        outcome_type,
                        cache,
                        SharpNuisanceMIL=SharpNuisanceMIL,
                        SharpEffectMIL=SharpEffectMIL,
                        UnfrozenCls=UnfrozenCls,
                        use_tier2=use_tier2,
                        device=dev,
                        top_k_chunks=int(top_k_chunks),
                        unfreeze_layers=eff_unfreeze,
                        max_epochs_tier1=int(max_epochs_tier1),
                        max_epochs_tier2=int(max_epochs_tier2),
                        init_seed_nuis=init_seed_nuis,
                        init_seed_eff=init_seed_eff,
                        split_seed=init_seed_nuis + 503 + 41 * ui,
                        shuffle_seed=init_seed_nuis + 709 + 53 * ui,
                        z_cens_full=z_cens_full,
                    )
                    fold_preds[ui] = (sa_u, eff_u)

                for m in uniq_in:
                    mi = int(m)
                    a_f, b_f = [int(u) for u in uniq_in if int(u) != mi]
                    itr_loc = np.where(in_folds != mi)[0]
                    iva_loc = fold_locs[mi]
                    pos_a = np.searchsorted(itr_loc, fold_locs[a_f])
                    pos_b = np.searchsorted(itr_loc, fold_locs[b_f])
                    itr_p = _zero_pred_accum(len(itr_loc))
                    iva_p = _zero_pred_accum(len(iva_loc))
                    itr_e = np.zeros(len(itr_loc), dtype=np.float64)
                    iva_e = np.zeros(len(iva_loc), dtype=np.float64)
                    sa_a, eff_a = fold_preds[a_f]
                    sa_b, eff_b = fold_preds[b_f]
                    for kp in itr_p:
                        itr_p[kp][pos_a] = sa_b[f"f{a_f}"][kp]
                        itr_p[kp][pos_b] = sa_a[f"f{b_f}"][kp]
                        iva_p[kp] = 0.5 * (sa_a[f"f{mi}"][kp] + sa_b[f"f{mi}"][kp])
                    itr_e[pos_a] = eff_b[f"f{a_f}"]
                    itr_e[pos_b] = eff_a[f"f{b_f}"]
                    iva_e = 0.5 * (eff_a[f"f{mi}"] + eff_b[f"f{mi}"])
                    z_itr_m, _ = _assemble_mil_feature_matrix(itr_p, itr_e, outcome_type)
                    z_iva_m, _ = _assemble_mil_feature_matrix(iva_p, iva_e, outcome_type)
                    inner_fold_bundles[mi] = (z_itr_m, z_iva_m)

                # Strictly I_a-only single-fold bundles for v33_deep 3-fold pairwise stacking weights
                can_sub_pair = all(
                    len(fold_locs[int(u)]) >= 16
                    and min(
                        int(np.sum(a_tr_int[fold_locs[int(u)]] == 0)),
                        int(np.sum(a_tr_int[fold_locs[int(u)]] == 1)),
                    )
                    >= 4
                    for u in uniq_in
                )
                if can_sub_pair:
                    for u in uniq_in:
                        ui = int(u)
                        ia_loc = fold_locs[ui]
                        oth_loc = np.where(in_folds != ui)[0]
                        ia_glob = tr_idx[ia_loc]
                        oth_glob = tr_idx[oth_loc]
                        sf_a = _swap_symmetric_2fold(a_tr_int[ia_loc], seed=init_seed_nuis + 907 + 29 * ui)
                        ia_p = _zero_pred_accum(len(ia_loc))
                        oth_p = _zero_pred_accum(len(oth_loc))
                        ia_e = np.zeros(len(ia_loc), dtype=np.float64)
                        oth_e = np.zeros(len(oth_loc), dtype=np.float64)
                        for sk in (0, 1):
                            s_tr_l = np.where(sf_a != sk)[0]
                            s_va_l = np.where(sf_a == sk)[0]
                            sa_s, eff_s, _, _, _ = _fit_one_mil_unit(
                                ia_glob[s_tr_l],
                                {"sva": ia_glob[s_va_l], "oth": oth_glob},
                                a_full,
                                y_raw_full,
                                t_norm_full,
                                ev_full,
                                outcome_type,
                                cache,
                                SharpNuisanceMIL=SharpNuisanceMIL,
                                SharpEffectMIL=SharpEffectMIL,
                                UnfrozenCls=UnfrozenCls,
                                use_tier2=False,  # Tier 1 on n_tr/6 sub-split: fast, calibrated, 100% I_a-only
                                device=dev,
                                top_k_chunks=int(top_k_chunks),
                                unfreeze_layers=0,
                                max_epochs_tier1=min(16, int(max_epochs_tier1)),
                                max_epochs_tier2=1,
                                init_seed_nuis=init_seed_nuis,
                                init_seed_eff=init_seed_eff,
                                split_seed=init_seed_nuis + 1103 + 31 * ui + 7 * sk,
                                shuffle_seed=init_seed_nuis + 1201 + 37 * ui + 11 * sk,
                                z_cens_full=z_cens_full,
                            )
                            for kp in ia_p:
                                ia_p[kp][s_va_l] = sa_s["sva"][kp]
                                oth_p[kp] += 0.5 * sa_s["oth"][kp]
                            ia_e[s_va_l] = eff_s["sva"]
                            oth_e += 0.5 * eff_s["oth"]
                        z_ia, _ = _assemble_mil_feature_matrix(ia_p, ia_e, outcome_type)
                        z_oth, _ = _assemble_mil_feature_matrix(oth_p, oth_e, outcome_type)
                        single_fold_bundles[ui] = (z_ia, z_oth)
        else:
            # General M_in (e.g. M_in = 5 or M_in = 2): strictly I_m-free 2-fold internal OOF inside itr_m!
            for m_pos, m in enumerate(uniq_in):
                mi = int(m)
                itr_loc = np.where(in_folds != mi)[0]
                iva_loc = np.where(in_folds == mi)[0]
                itr_glob = tr_idx[itr_loc]
                iva_glob = tr_idx[iva_loc]
                if len(itr_loc) < 16 or min(
                    int(np.sum(a_tr_int[itr_loc] == 0)), int(np.sum(a_tr_int[itr_loc] == 1))
                ) < 4:
                    continue
                sf_m = _swap_symmetric_2fold(a_tr_int[itr_loc], seed=init_seed_nuis + 1511 + 43 * mi)
                inner_sub_splits[mi] = sf_m.copy()
                inner_sub_tr_means[mi] = {}
                itr_p = _zero_pred_accum(len(itr_loc))
                iva_p = _zero_pred_accum(len(iva_loc))
                itr_e = np.zeros(len(itr_loc), dtype=np.float64)
                iva_e = np.zeros(len(iva_loc), dtype=np.float64)
                for sk in (0, 1):
                    s_tr_l = np.where(sf_m != sk)[0]
                    s_va_l = np.where(sf_m == sk)[0]
                    sa_s, eff_s, _, _, _ = _fit_one_mil_unit(
                        itr_glob[s_tr_l],
                        {"str": itr_glob[s_tr_l], "sva": itr_glob[s_va_l], "iva": iva_glob},
                        a_full,
                        y_raw_full,
                        t_norm_full,
                        ev_full,
                        outcome_type,
                        cache,
                        SharpNuisanceMIL=SharpNuisanceMIL,
                        SharpEffectMIL=SharpEffectMIL,
                        UnfrozenCls=UnfrozenCls,
                        use_tier2=use_tier2,
                        device=dev,
                        top_k_chunks=int(top_k_chunks),
                        unfreeze_layers=eff_unfreeze,
                        max_epochs_tier1=int(max_epochs_tier1),
                        max_epochs_tier2=int(max_epochs_tier2),
                        init_seed_nuis=init_seed_nuis,
                        init_seed_eff=init_seed_eff,
                        split_seed=init_seed_nuis + 1601 + 47 * mi + 13 * sk,
                        shuffle_seed=init_seed_nuis + 1709 + 59 * m_pos + 17 * sk,
                        z_cens_full=z_cens_full,
                    )
                    for kp in itr_p:
                        itr_p[kp][s_va_l] = sa_s["sva"][kp]
                        iva_p[kp] += 0.5 * sa_s["iva"][kp]
                    itr_e[s_va_l] = eff_s["sva"]
                    iva_e += 0.5 * eff_s["iva"]
                    # Strictly s_tr-only centering moments on the canonical assembled scale
                    # (`mil__eff_cate` / `mil__t_diff`, bit-exact parity with `_extract_mil_sl_preds`
                    # across binary/rmst/continuous; ZERO contact with s_va outcomes or predictions!).
                    z_str_sk, nm_str_sk = _assemble_mil_feature_matrix(
                        sa_s["str"], eff_s["str"], outcome_type
                    )
                    idx_str_sk = {nm: j for j, nm in enumerate(nm_str_sk)}
                    inner_sub_tr_means[mi][int(sk)] = {
                        "eff": float(np.mean(z_str_sk[:, idx_str_sk["mil__eff_cate"]])),
                        "t_diff": float(np.mean(z_str_sk[:, idx_str_sk["mil__t_diff"]])),
                    }
                z_itr_m, _ = _assemble_mil_feature_matrix(itr_p, itr_e, outcome_type)
                z_iva_m, _ = _assemble_mil_feature_matrix(iva_p, iva_e, outcome_type)
                inner_fold_bundles[mi] = (z_itr_m, z_iva_m)

    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return FoldMILResult(
        Z_tr=Z_tr,
        Z_va=Z_va,
        Z_q=Z_q,
        feature_names=names,
        inner_fold_bundles=inner_fold_bundles,
        single_fold_bundles=single_fold_bundles,
        inner_sub_splits=inner_sub_splits,
        inner_sub_tr_means=inner_sub_tr_means,
        effective_mode=validated_mode,
        effective_unfreeze_layers=eff_unfreeze,
        dina_accepted=bool(dina_acc_fits > 0),
        dina_accepted_fits=int(dina_acc_fits),
        dina_total_fits=int(dina_total_fits),
        mean_inner_epochs=float(np.mean(ep_counts)) if ep_counts else 0.0,
        split_counts=split_counts,
        fit_time_s=float(time.perf_counter() - t0),
    )


__all__ = [
    "FoldMILResult",
    "MILMode",
    "MILStudyChunkCache",
    "VALID_MIL_MODES",
    "canonicalize_mil_matrix_for_arms",
    "fit_transform_fold_mil",
    "prepare_mil_chunk_cache",
    "validate_mil_config",
]
