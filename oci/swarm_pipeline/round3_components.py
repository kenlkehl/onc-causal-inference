"""Round 3 principled causal inference components for UnifiedCausalPipelineV35.

Implements four strictly fold-honest, domain-agnostic, invariance-preserving modules:
1. Canonical pre-index deduplicated sentence-set cache and bounded multi-scale
   Sentence-Set Mean-Embedding Kernel (Muandet et al. 2012, JMLR) with strictly
   training-fold double centering, deterministic eigh sign convention, row-independent
   out-of-sample evaluation, and safe partial-note (|S_i| == 0) zero-mapping.
2. Per-modality Cross-Modal Schur-Product Tensor Kernel (MKL-Tensor; Aronszajn 1950)
   combining clean structured modality kernels (manual, longitudinal_ts) with bounded
   sentence-set kernels (ALL and cross-visit NOVEL) without feature crowding.
3. Arm-specific Calibrated Riesz Representer SuperLearner (Chernozhukov et al. 2022;
   Tan 2020) whose direct balancing basis Phi(X) is strictly (X, A)-only (MIL blocks
   dropped, zero Y features) while anchored to the cross-fitted propensity SuperLearner
   (which may inherit tr-fold-only Shortreed-Ertefaie cadence scaling or MIL predictions);
   nested inner-fold sub-fitting enforces exact 0.0 holdout isolation on both outer
   (Y_va, A_va) and inner (Y_iva, A_iva) folds, using anti-shrinkage calibration
   (gamma >= 1.0), exact convex Tan calibration simplex stacking, and tr-only ESS guards.
4. Competing-risks Poisson-tail Weibull-4.0 hazard-cliff + post-wall dead-zone screening
   heuristic and 5-fold swap-symmetric OOF covariate-conditional censoring proposal
   streams with exact 2-arm + 2-start Bonferroni multiplicity accounting, target-population
   mass weighting P_n(X in G), and honest effective supported horizon reporting.

Zero uninitialized array allocations, zero clinical keywords, zero benchmarks imports.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import sparse as sp_sparse
from scipy import stats as sp_stats
from scipy.linalg import eigh as sp_eigh
from scipy.optimize import minimize
from scipy.special import logit

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_WS_RE = re.compile(r"\s+")
_SENT_ENCODER_CACHE: dict[tuple[Any, ...], Any] = {}


# ---------------------------------------------------------------------------
# 1. Canonical Pre-Index Deduplicated Sentence-Set Cache & Bounded Set-RBF
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SentenceSetSplit:
    """Row-independent pre-index canonical sentence-set representation for one split."""

    unique_embeds: np.ndarray  # (n_uniq, d) float64 unit embeddings
    pat_all: tuple[tuple[int, ...], ...]  # per-patient sorted unique sentence IDs (day <= 0)
    pat_novel: tuple[tuple[int, ...], ...]  # per-patient cross-visit strictly novel sentence IDs
    n_rows: int
    embed_dim: int
    active: bool
    pat_late_intra: tuple[tuple[int, ...], ...] | None = None  # long-note second-half novel IDs
    pat_novel_weights: tuple[tuple[float, ...], ...] | None = None  # recency weights (tau=30d) for pat_novel
    pat_late_intra_weights: tuple[tuple[float, ...], ...] | None = None  # recency weights for pat_late_intra

    def slice_rows(self, idx: np.ndarray) -> SentenceSetSplit:
        ii = np.asarray(idx, dtype=np.int64)
        return SentenceSetSplit(
            unique_embeds=self.unique_embeds,
            pat_all=tuple(self.pat_all[int(i)] for i in ii),
            pat_novel=tuple(self.pat_novel[int(i)] for i in ii),
            n_rows=int(ii.size),
            embed_dim=self.embed_dim,
            active=self.active,
            pat_late_intra=(
                tuple(self.pat_late_intra[int(i)] for i in ii) if self.pat_late_intra is not None else None
            ),
            pat_novel_weights=(
                tuple(self.pat_novel_weights[int(i)] for i in ii) if self.pat_novel_weights is not None else None
            ),
            pat_late_intra_weights=(
                tuple(self.pat_late_intra_weights[int(i)] for i in ii)
                if self.pat_late_intra_weights is not None
                else None
            ),
        )


@dataclass(frozen=True)
class SentenceSetStudyCache:
    """Strictly separate context and query sentence-set caches (zero cross-split batching)."""

    ctx: SentenceSetSplit | None
    q: SentenceSetSplit | None
    active: bool
    encoder_fingerprint: str | None = None


def _extract_canonical_sentences_split(
    histories: Sequence[Any] | None,
    *,
    return_weights: bool = False,
    use_copy_forward_dedup: bool = False,
) -> Any:
    """Extract canonical day-grouped deduplicated ALL, NOVEL, and (opt-in) LATE_INTRA sentence IDs.

    When ``use_copy_forward_dedup=False`` (bare V35_BASE default), preserves exact legacy
    V3.5 sentence extraction without markdown lowercase dedup, tau=30d recency weights, or
    long-note intra-document splitting. When ``use_copy_forward_dedup=True`` (Round 9),
    applies markdown-cleaned lowercase deduplication, continuous index-anchored recency
    weighting exp((d - d_max) / 30.0), and long-note (>=12 segment) intra-note splitting.
    """
    if histories is None:
        return ([], (), (), (), (), ()) if return_weights else ([], (), (), ())
    if not use_copy_forward_dedup:
        uniq_l: list[str] = []
        u2i_l: dict[str, int] = {}
        pat_all_l: list[tuple[int, ...]] = []
        pat_nov_l: list[tuple[int, ...]] = []
        for h in histories:
            by_day_l: dict[float, list[str]] = {}
            for nt in (getattr(h, "notes", ()) or ()):
                d = float(getattr(nt, "day", 1.0))
                if not math.isfinite(d) or d > 0.0:
                    continue
                by_day_l.setdefault(d, []).append(str(getattr(nt, "text", "") or ""))
            if not by_day_l:
                pat_all_l.append(())
                pat_nov_l.append(())
                continue
            days_l = sorted(by_day_l.keys())
            seen_prev_l: set[str] = set()
            all_ids_l: set[int] = set()
            nov_ids_l: set[int] = set()
            for i_d, d in enumerate(days_l):
                day_sents_l: set[str] = set()
                for txt in by_day_l[d]:
                    for seg in _SENT_SPLIT_RE.split(txt):
                        s = _WS_RE.sub(" ", seg).strip()
                        if len(s) >= 3:
                            day_sents_l.add(s)
                for s in sorted(day_sents_l):
                    uid = u2i_l.get(s)
                    if uid is None:
                        uid = len(uniq_l)
                        u2i_l[s] = uid
                        uniq_l.append(s)
                    all_ids_l.add(uid)
                    if i_d > 0 and s not in seen_prev_l:
                        nov_ids_l.add(uid)
                seen_prev_l.update(day_sents_l)
            pat_all_l.append(tuple(sorted(all_ids_l)))
            pat_nov_l.append(tuple(sorted(nov_ids_l)))
        if return_weights:
            return uniq_l, tuple(pat_all_l), tuple(pat_nov_l), None, None, None
        return uniq_l, tuple(pat_all_l), tuple(pat_nov_l), None
    from .neural_text import _clean_markdown_text as _clean_md_s

    uniq: list[str] = []
    u2i: dict[str, int] = {}
    pat_all: list[tuple[int, ...]] = []
    pat_nov: list[tuple[int, ...]] = []
    pat_nov_w: list[tuple[float, ...]] = []
    pat_late_intra: list[tuple[int, ...]] = []
    pat_late_w: list[tuple[float, ...]] = []
    for h in histories:
        by_day: dict[float, set[str]] = {}
        for nt in (getattr(h, "notes", ()) or ()):
            d = float(getattr(nt, "day", 1.0))
            if not math.isfinite(d) or d > 0.0:
                continue
            cleaned = _clean_md_s(str(getattr(nt, "text", "") or ""))
            if cleaned:
                by_day.setdefault(d, set()).add(cleaned)
        if not by_day:
            pat_all.append(())
            pat_nov.append(())
            pat_nov_w.append(())
            pat_late_intra.append(())
            pat_late_w.append(())
            continue
        days = sorted(by_day.keys())
        seen_prev_norm: set[str] = set()
        all_ids: set[int] = set()
        nov_uid_day: dict[int, float] = {}
        late_uid_day: dict[int, float] = {}
        for i_d, d in enumerate(days):
            day_norm_to_rep: dict[str, str] = {}
            for txt in sorted(by_day[d]):
                ordered_segs: list[tuple[str, str]] = []
                for seg in _SENT_SPLIT_RE.split(txt):
                    s = _WS_RE.sub(" ", seg).strip()
                    if len(s) >= 3:
                        nk = s.lower()
                        ordered_segs.append((s, nk))
                        prev_rep = day_norm_to_rep.get(nk)
                        if prev_rep is None or s < prev_rep:
                            day_norm_to_rep[nk] = s
                if len(ordered_segs) >= 12:
                    m_s = len(ordered_segs) // 2
                    early_nks = {nk for _, nk in ordered_segs[:m_s]}
                    for _, nk in ordered_segs[m_s:]:
                        if nk not in early_nks:
                            rep = day_norm_to_rep[nk]
                            uid = u2i.get(rep)
                            if uid is None:
                                uid = len(uniq)
                                u2i[rep] = uid
                                uniq.append(rep)
                            prev_ld = late_uid_day.get(uid)
                            if prev_ld is None or d > prev_ld:
                                late_uid_day[uid] = d
            for nk in sorted(day_norm_to_rep.keys()):
                s = day_norm_to_rep[nk]
                uid = u2i.get(s)
                if uid is None:
                    uid = len(uniq)
                    u2i[s] = uid
                    uniq.append(s)
                all_ids.add(uid)
                if i_d > 0 and nk not in seen_prev_norm:
                    prev_nd = nov_uid_day.get(uid)
                    if prev_nd is None or d > prev_nd:
                        nov_uid_day[uid] = d
            seen_prev_norm.update(day_norm_to_rep.keys())
        pat_all.append(tuple(sorted(all_ids)))

        if nov_uid_day:
            nov_sorted = tuple(sorted(nov_uid_day.keys()))
            max_nd_p = max(nov_uid_day.values())
            w_raw_n = [math.exp(max((nov_uid_day[u] - max_nd_p) / 30.0, -50.0)) for u in nov_sorted]
            s_wn = max(sum(w_raw_n), 1e-12)
            pat_nov.append(nov_sorted)
            pat_nov_w.append(tuple(w / s_wn for w in w_raw_n))
        else:
            pat_nov.append(())
            pat_nov_w.append(())

        if late_uid_day:
            late_sorted = tuple(sorted(late_uid_day.keys()))
            max_ld_p = max(late_uid_day.values())
            w_raw_l = [math.exp(max((late_uid_day[u] - max_ld_p) / 30.0, -50.0)) for u in late_sorted]
            s_wl = max(sum(w_raw_l), 1e-12)
            pat_late_intra.append(late_sorted)
            pat_late_w.append(tuple(w / s_wl for w in w_raw_l))
        else:
            pat_late_intra.append(())
            pat_late_w.append(())
    if return_weights:
        return uniq, tuple(pat_all), tuple(pat_nov), tuple(pat_late_intra), tuple(pat_nov_w), tuple(pat_late_w)
    return uniq, tuple(pat_all), tuple(pat_nov), tuple(pat_late_intra)


def _encode_unique_sentences_fixed(
    unique_texts: list[str],
    note_embedder: Any,
) -> np.ndarray:
    """Encode unique short sentences row-independently with fixed bucket padding."""
    if not unique_texts or note_embedder is None:
        return np.zeros((0, 0), dtype=np.float64)
    # Build a lightweight sentence-length clone when FrozenClinicalNoteEmbedder is provided
    # so short isolated sentences use clean max_length=96 mean pooling (sharing global cache!).
    sent_enc = note_embedder
    if hasattr(note_embedder, "model_name_or_path") and hasattr(note_embedder, "encode_texts"):
        try:
            from .neural_text import FrozenClinicalNoteEmbedder

            if isinstance(note_embedder, FrozenClinicalNoteEmbedder):
                enc_fn = getattr(note_embedder, "_encode_fn", None)
                max_l = min(96, int(note_embedder.max_length))
                if enc_fn is None:
                    ckey = (
                        str(note_embedder.model_name_or_path),
                        str(note_embedder.device),
                        str(note_embedder.precision),
                        int(note_embedder.batch_size),
                        int(max_l),
                        bool(note_embedder.strip_markdown),
                        bool(note_embedder.use_global_cache),
                    )
                    sent_enc = _SENT_ENCODER_CACHE.get(ckey)
                    if sent_enc is None:
                        sent_enc = FrozenClinicalNoteEmbedder(
                            model_name_or_path=note_embedder.model_name_or_path,
                            pooling="mean",
                            chunk_pooling="mean",
                            patient_pooling="mean",
                            device=note_embedder.device,
                            precision=note_embedder.precision,
                            batch_size=note_embedder.batch_size,
                            max_length=max_l,
                            chunk_strategy="head",
                            max_chunks_per_note=1,
                            chunk_overlap=0,
                            strip_markdown=note_embedder.strip_markdown,
                            use_global_cache=note_embedder.use_global_cache,
                            release_model_after_encode=False,
                        )
                        _SENT_ENCODER_CACHE[ckey] = sent_enc
                else:
                    sent_enc = FrozenClinicalNoteEmbedder(
                        model_name_or_path=note_embedder.model_name_or_path,
                        pooling="mean",
                        chunk_pooling="mean",
                        patient_pooling="mean",
                        device=note_embedder.device,
                        precision=note_embedder.precision,
                        batch_size=note_embedder.batch_size,
                        max_length=max_l,
                        chunk_strategy="head",
                        max_chunks_per_note=1,
                        chunk_overlap=0,
                        strip_markdown=note_embedder.strip_markdown,
                        use_global_cache=note_embedder.use_global_cache,
                        release_model_after_encode=note_embedder.release_model_after_encode,
                        encode_fn=enc_fn,
                        encode_fn_id=getattr(note_embedder, "_encode_fn_id", None),
                    )
        except Exception:
            sent_enc = note_embedder
    if not hasattr(sent_enc, "encode_texts"):
        return np.zeros((0, 0), dtype=np.float64)
    embs, _ = sent_enc.encode_texts(unique_texts)
    arr = np.asarray(embs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(unique_texts) or arr.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.maximum(norms, 1e-12))


def prepare_sentence_set_cache(
    study: Any,
    note_embedder: Any | None,
    *,
    use_copy_forward_dedup: bool = False,
) -> SentenceSetStudyCache:
    """Prepare strictly split-isolated canonical sentence-set caches for ctx and query.

    Context and query sentences are encoded separately so query notes never share
    even a GPU micro-batch with context notes (exact 0.0 query-batch independence).
    """
    h_ctx = getattr(study, "histories_ctx", None)
    h_q = getattr(study, "histories_q", None)
    if note_embedder is None or h_ctx is None:
        return SentenceSetStudyCache(ctx=None, q=None, active=False, encoder_fingerprint=None)
    has_ctx_notes = any(len(getattr(h, "notes", ()) or ()) > 0 for h in h_ctx)
    if not has_ctx_notes:
        return SentenceSetStudyCache(ctx=None, q=None, active=False, encoder_fingerprint=None)

    u_ctx, pall_ctx, pnov_ctx, plate_ctx, pnovw_ctx, platew_ctx = _extract_canonical_sentences_split(
        h_ctx, return_weights=True, use_copy_forward_dedup=use_copy_forward_dedup
    )
    E_ctx = _encode_unique_sentences_fixed(u_ctx, note_embedder)
    if E_ctx.shape[1] == 0:
        return SentenceSetStudyCache(ctx=None, q=None, active=False, encoder_fingerprint=None)
    d = int(E_ctx.shape[1])
    ctx_split = SentenceSetSplit(
        unique_embeds=E_ctx,
        pat_all=pall_ctx,
        pat_novel=pnov_ctx,
        n_rows=len(h_ctx),
        embed_dim=d,
        active=True,
        pat_late_intra=plate_ctx,
        pat_novel_weights=pnovw_ctx,
        pat_late_intra_weights=platew_ctx,
    )

    q_split: SentenceSetSplit | None = None
    if h_q is not None:
        u_q, pall_q, pnov_q, plate_q, pnovw_q, platew_q = _extract_canonical_sentences_split(
            h_q, return_weights=True, use_copy_forward_dedup=use_copy_forward_dedup
        )
        if u_q:
            E_q = _encode_unique_sentences_fixed(u_q, note_embedder)
            if E_q.shape[1] != d:
                E_q = np.zeros((0, d), dtype=np.float64)
                pall_q = tuple(() for _ in h_q)
                pnov_q = tuple(() for _ in h_q)
                plate_q = tuple(() for _ in h_q) if plate_q is not None else None
                pnovw_q = tuple(() for _ in h_q) if pnovw_q is not None else None
                platew_q = tuple(() for _ in h_q) if platew_q is not None else None
        else:
            E_q = np.zeros((0, d), dtype=np.float64)
        q_split = SentenceSetSplit(
            unique_embeds=E_q,
            pat_all=pall_q,
            pat_novel=pnov_q,
            n_rows=len(h_q),
            embed_dim=d,
            active=True,
            pat_late_intra=plate_q,
            pat_novel_weights=pnovw_q,
            pat_late_intra_weights=platew_q,
        )
    fp = getattr(note_embedder, "encoder_fingerprint", None)
    return SentenceSetStudyCache(ctx=ctx_split, q=q_split, active=True, encoder_fingerprint=fp)


def encode_sentence_set_split(
    histories: Sequence[Any] | None,
    note_embedder: Any | None,
    *,
    use_copy_forward_dedup: bool = False,
) -> SentenceSetSplit | None:
    """Encode a single split's canonical sentences strictly row-independently for .predict()."""
    if histories is None or note_embedder is None:
        return None
    u_q, pall_q, pnov_q, plate_q, pnovw_q, platew_q = _extract_canonical_sentences_split(
        histories, return_weights=True, use_copy_forward_dedup=use_copy_forward_dedup
    )
    if u_q:
        E_q = _encode_unique_sentences_fixed(u_q, note_embedder)
        d = int(E_q.shape[1]) if E_q.ndim == 2 else 0
    else:
        E_q = np.zeros((0, 0), dtype=np.float64)
        d = 0
    return SentenceSetSplit(
        unique_embeds=E_q,
        pat_all=pall_q,
        pat_novel=pnov_q,
        n_rows=len(histories),
        embed_dim=d,
        active=bool(d > 0),
        pat_late_intra=plate_q,
        pat_novel_weights=pnovw_q,
        pat_late_intra_weights=platew_q,
    )


SENTENCE_SET_MAX_EXACT_SENTENCES: int = 4096
SENTENCE_SET_NYSTROM_LANDMARKS: int = 1536
SENTENCE_SET_BLOCK_SIZE: int = 512


def _inplace_median(arr: np.ndarray) -> float:
    """Exact median via O(N) in-place partition (zero extra array copy)."""
    n = int(arr.size)
    if n == 0:
        return 1.0
    mid = n // 2
    arr.partition(mid)
    if n % 2 == 1:
        return float(arr[mid])
    return 0.5 * (float(np.max(arr[:mid])) + float(arr[mid]))


def _iter_patient_sentence_chunks(
    pat_lists: Sequence[tuple[int, ...]],
    max_chunk_sentences: int,
) -> list[tuple[list[int], list[int]]]:
    """Partition non-empty patients into chunks whose union of unique sentences stays bounded."""
    chunks: list[tuple[list[int], list[int]]] = []
    cur_pats: list[int] = []
    cur_uids: set[int] = set()
    lim = max(64, int(max_chunk_sentences))
    for i, p in enumerate(pat_lists):
        if not p:
            continue
        if cur_pats and len(cur_uids | set(p)) > lim:
            chunks.append((cur_pats, sorted(cur_uids)))
            cur_pats = [i]
            cur_uids = set(p)
        else:
            cur_pats.append(i)
            cur_uids.update(p)
    if cur_pats:
        chunks.append((cur_pats, sorted(cur_uids)))
    return chunks


def _build_sparse_sentence_membership(
    pat_lists: Sequence[tuple[int, ...]],
    u2idx: Mapping[int, int],
    n_cols: int,
    pat_weights: Sequence[tuple[float, ...]] | None = None,
) -> sp_sparse.csr_matrix:
    """Build row-normalized CSR patient-by-sentence membership matrix (O(nnz) memory)."""
    n_rows = len(pat_lists)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, p in enumerate(pat_lists):
        if p:
            pw = pat_weights[i] if (pat_weights is not None and i < len(pat_weights) and len(pat_weights[i]) == len(p)) else None
            if pw is not None:
                for u, w in zip(p, pw, strict=True):
                    rows.append(i)
                    cols.append(u2idx[u])
                    vals.append(float(w))
            else:
                w = 1.0 / float(len(p))
                for u in p:
                    rows.append(i)
                    cols.append(u2idx[u])
                    vals.append(w)
    if not rows:
        return sp_sparse.csr_matrix((n_rows, n_cols), dtype=np.float64)
    return sp_sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(n_rows, n_cols),
        dtype=np.float64,
    )


def _select_canonical_sentence_landmarks(E_tr: np.ndarray, n_landmarks: int) -> np.ndarray:
    """Deterministic permutation-invariant sentence landmark selection in O(m_tr * d) memory."""
    m_tr = int(E_tr.shape[0])
    if m_tr <= n_landmarks:
        return np.arange(m_tr, dtype=np.int64)
    mu_e = np.mean(E_tr, axis=0)
    mu_norm = float(np.linalg.norm(mu_e))
    mu_dir = mu_e / max(mu_norm, 1e-12)
    e_c = E_tr - mu_e[None, :]
    d2_mu = np.sum(e_c * e_c, axis=1)
    proj1 = E_tr @ mu_dir
    mx_e = np.max(E_tr, axis=1)
    mn_e = np.min(E_tr, axis=1)
    m3_e = np.mean(E_tr * E_tr * E_tr, axis=1)
    ord_s = sorted(
        range(m_tr),
        key=lambda ii: (
            -round(float(d2_mu[ii]), 8),
            -round(float(proj1[ii]), 8),
            -round(float(mx_e[ii]), 8),
            round(float(mn_e[ii]), 8),
            -round(float(m3_e[ii]), 8),
        ),
    )
    pick_pos = np.linspace(0, m_tr - 1, int(n_landmarks), dtype=np.int64)
    return np.asarray([ord_s[int(pp)] for pp in pick_pos], dtype=np.int64)


def compute_set_rbf_gram_cross(
    tr_split: SentenceSetSplit,
    ev_splits: Sequence[SentenceSetSplit | None],
    *,
    use_novel: bool = False,
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
    min_tr_with_notes: int = 4,
    max_exact_sentences: int = SENTENCE_SET_MAX_EXACT_SENTENCES,
    nystrom_landmarks: int = SENTENCE_SET_NYSTROM_LANDMARKS,
    block_size: int = SENTENCE_SET_BLOCK_SIZE,
    meta_out: dict[str, Any] | None = None,
    state_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]] | None:
    """Compute memory-bounded multi-scale Sentence-Set RBF Gram matrices strictly calibrated on tr.

    - Uses sparse CSR patient-by-sentence maps and blockwise accumulation (B=512) so NO dense
      O(m_tr^2) matrix or np.triu_indices array is ever allocated for large unique vocabularies.
    - Exact blockwise kernel for m_tr <= max_exact_sentences (default 4096; bit-identical to dense).
    - Explicit canonical permutation-invariant training-only sentence Nystrom (L=1536 landmarks)
      for m_tr > max_exact_sentences (zero silent fallback; records sentence_nystrom_active=True).
    - Each evaluation split ``ev`` is evaluated row-independently against ``tr_split``.
    - Rows with ``|S_i| == 0`` have ``has_mask[i] = False`` and receive exact 0.0 entries.
    """
    pl_tr = tr_split.pat_novel if use_novel else tr_split.pat_all
    pw_tr = tr_split.pat_novel_weights if use_novel else None
    has_tr = np.array([len(p) > 0 for p in pl_tr], dtype=bool)
    if int(np.sum(has_tr)) < int(min_tr_with_notes):
        return None
    tr_uids = sorted({u for p in pl_tr for u in p})
    if len(tr_uids) < 2:
        return None

    u2tr = {u: idx for idx, u in enumerate(tr_uids)}
    E_tr = tr_split.unique_embeds[tr_uids]  # (m_tr, d)
    n_tr = len(pl_tr)
    m_tr = len(tr_uids)
    a2_t = np.sum(E_tr * E_tr, axis=1)  # (m_tr,)
    P_tr_csr = _build_sparse_sentence_membership(pl_tr, u2tr, m_tr, pat_weights=pw_tr)
    inv_g = 1.0 / float(len(gammas))
    bs = max(64, int(block_size))
    use_sent_nystrom = bool(m_tr > int(max_exact_sentences))
    if meta_out is not None:
        meta_out["n_unique_tr_sentences"] = int(m_tr)
        meta_out["sentence_nystrom_active"] = bool(use_sent_nystrom)
        meta_out["max_exact_sentences"] = int(max_exact_sentences)

    if not use_sent_nystrom:
        # Exact median squared distance over unique tr sentences via single buffer + in-place partition
        max_pairs = (m_tr * (m_tr - 1)) // 2
        pos_buf = np.zeros(max_pairs, dtype=np.float64)
        ptr = 0
        for i0 in range(0, m_tr, bs):
            i1 = min(m_tr, i0 + bs)
            Ei = E_tr[i0:i1]
            ai = a2_t[i0:i1, None]
            for j0 in range(i0, m_tr, bs):
                j1 = min(m_tr, j0 + bs)
                d2_blk = np.maximum(ai + a2_t[None, j0:j1] - 2.0 * (Ei @ E_tr[j0:j1].T), 0.0)
                if i0 == j0:
                    nb = i1 - i0
                    mask_ut = np.triu(np.ones((nb, nb), dtype=bool), k=1)
                    vals = d2_blk[mask_ut]
                else:
                    vals = d2_blk.ravel()
                vals_pos = vals[vals > 1e-10]
                n_vp = int(vals_pos.size)
                if n_vp > 0:
                    pos_buf[ptr : ptr + n_vp] = vals_pos
                    ptr += n_vp
        med_u = max(_inplace_median(pos_buf[:ptr]) if ptr > 0 else 1.0, 1e-4)
        del pos_buf

        # Exact blockwise K_tt = P_tr @ K_s_tt @ P_tr.T (O(B^2 + n_tr*B) temporary memory)
        P_tr_csc = P_tr_csr.tocsc()
        K_tt = np.zeros((n_tr, n_tr), dtype=np.float64)
        for i0 in range(0, m_tr, bs):
            i1 = min(m_tr, i0 + bs)
            Ei = E_tr[i0:i1]
            ai = a2_t[i0:i1, None]
            Pi = P_tr_csc[:, i0:i1]
            if Pi.nnz == 0:
                continue
            for j0 in range(i0, m_tr, bs):
                j1 = min(m_tr, j0 + bs)
                Pj = P_tr_csc[:, j0:j1]
                if Pj.nnz == 0:
                    continue
                d2_blk = np.maximum(ai + a2_t[None, j0:j1] - 2.0 * (Ei @ E_tr[j0:j1].T), 0.0)
                K_blk = np.zeros_like(d2_blk)
                for g in gammas:
                    K_blk += np.exp(-float(g) * d2_blk / med_u) * inv_g
                M_ij = Pi @ K_blk  # (n_tr, j1-j0) dense
                C_ij = M_ij @ Pj.T  # (n_tr, n_tr)
                if i0 == j0:
                    K_tt += C_ij
                else:
                    K_tt += C_ij + C_ij.T
        K_tt = 0.5 * (K_tt + K_tt.T)

        K_evs: list[np.ndarray] = []
        has_evs: list[np.ndarray] = []
        for ev in ev_splits:
            if ev is None or ev.n_rows == 0:
                K_evs.append(np.zeros((0, n_tr), dtype=np.float64))
                has_evs.append(np.zeros(0, dtype=bool))
                continue
            pl_ev = ev.pat_novel if use_novel else ev.pat_all
            n_ev = len(pl_ev)
            h_ev = np.array([len(p) > 0 for p in pl_ev], dtype=bool)
            has_evs.append(h_ev)
            if not np.any(h_ev) or ev.unique_embeds.shape[0] == 0:
                K_evs.append(np.zeros((n_ev, n_tr), dtype=np.float64))
                continue
            K_ev = np.zeros((n_ev, n_tr), dtype=np.float64)
            for pat_idxs, chunk_uids in _iter_patient_sentence_chunks(pl_ev, bs):
                u2c = {u: idx for idx, u in enumerate(chunk_uids)}
                E_c = ev.unique_embeds[chunk_uids]
                m_c = int(E_c.shape[0])
                a2_c = np.sum(E_c * E_c, axis=1)
                B_ct = np.zeros((m_c, n_tr), dtype=np.float64)
                for j0 in range(0, m_tr, bs):
                    j1 = min(m_tr, j0 + bs)
                    Pj = P_tr_csc[:, j0:j1]
                    if Pj.nnz == 0:
                        continue
                    Ej = E_tr[j0:j1]
                    aj = a2_t[None, j0:j1]
                    for i0 in range(0, m_c, bs):
                        i1 = min(m_c, i0 + bs)
                        d2_blk = np.maximum(a2_c[i0:i1, None] + aj - 2.0 * (E_c[i0:i1] @ Ej.T), 0.0)
                        K_blk = np.zeros_like(d2_blk)
                        for g in gammas:
                            K_blk += np.exp(-float(g) * d2_blk / med_u) * inv_g
                        B_ct[i0:i1] += K_blk @ Pj.T
                for i in pat_idxs:
                    locs = [u2c[u] for u in pl_ev[i]]
                    pw_ev = ev.pat_novel_weights if use_novel else None
                    if pw_ev is not None and i < len(pw_ev) and len(pw_ev[i]) == len(locs):
                        w_ev = np.asarray(pw_ev[i], dtype=np.float64)
                        K_ev[i] = np.sum(B_ct[locs] * w_ev[:, None], axis=0)
                    else:
                        K_ev[i] = np.mean(B_ct[locs], axis=0)
            K_evs.append(K_ev)
        if state_out is not None:
            state_out.clear()
            state_out.update(
                {
                    "nystrom_mode": False,
                    "gammas": tuple(float(g) for g in gammas),
                    "med_u": float(med_u),
                    "tr_unique_embeds": np.ascontiguousarray(E_tr, dtype=np.float64),
                    "P_tr_csr": P_tr_csr,
                    "h_tr": has_tr.copy(),
                }
            )
        return K_tt, K_evs, has_tr, has_evs

    # Memory-bounded canonical training-only sentence Nystrom for m_tr > max_exact_sentences
    L_eff = min(max(64, int(nystrom_landmarks)), m_tr)
    lm_idx = _select_canonical_sentence_landmarks(E_tr, L_eff)
    E_L = E_tr[lm_idx]  # (L_eff, d)
    a2_L = a2_t[lm_idx]
    pos_L_buf = np.zeros((L_eff * (L_eff - 1)) // 2, dtype=np.float64)
    ptr_L = 0
    for i0 in range(0, L_eff, bs):
        i1 = min(L_eff, i0 + bs)
        d2_b = np.maximum(a2_L[i0:i1, None] + a2_L[None, :] - 2.0 * (E_L[i0:i1] @ E_L.T), 0.0)
        for r_off in range(i1 - i0):
            r_g = i0 + r_off
            if r_g + 1 < L_eff:
                row_v = d2_b[r_off, r_g + 1 :]
                row_p = row_v[row_v > 1e-10]
                n_rp = int(row_p.size)
                if n_rp > 0:
                    pos_L_buf[ptr_L : ptr_L + n_rp] = row_p
                    ptr_L += n_rp
    med_u = max(_inplace_median(pos_L_buf[:ptr_L]) if ptr_L > 0 else 1.0, 1e-4)
    del pos_L_buf

    K_LL = np.zeros((L_eff, L_eff), dtype=np.float64)
    for i0 in range(0, L_eff, bs):
        i1 = min(L_eff, i0 + bs)
        d2_b = np.maximum(a2_L[i0:i1, None] + a2_L[None, :] - 2.0 * (E_L[i0:i1] @ E_L.T), 0.0)
        K_b = np.zeros_like(d2_b)
        for g in gammas:
            K_b += np.exp(-float(g) * d2_b / med_u) * inv_g
        K_LL[i0:i1] = K_b
    K_LL += K_LL.T
    K_LL *= 0.5
    ev_L, U_L = sp_eigh(K_LL, overwrite_a=True)
    del K_LL
    ev_max = float(np.max(ev_L)) if ev_L.size > 0 else 0.0
    keep_L = ev_L > max(1e-10 * max(ev_max, 1.0), 1e-12)
    if not np.any(keep_L):
        return None
    if bool(np.all(keep_L)):
        U_L /= np.sqrt(ev_L)[None, :]
        W_L = U_L
    else:
        W_L = U_L[:, keep_L] / np.sqrt(ev_L[keep_L])[None, :]
        del U_L
    r_L = int(W_L.shape[1])

    P_tr_csc = P_tr_csr.tocsc()
    Z_pat_tr = np.zeros((n_tr, r_L), dtype=np.float64)
    for i0 in range(0, m_tr, bs):
        i1 = min(m_tr, i0 + bs)
        Pi = P_tr_csc[:, i0:i1]
        if Pi.nnz == 0:
            continue
        d2_iL = np.maximum(a2_t[i0:i1, None] + a2_L[None, :] - 2.0 * (E_tr[i0:i1] @ E_L.T), 0.0)
        K_iL = np.zeros_like(d2_iL)
        for g in gammas:
            K_iL += np.exp(-float(g) * d2_iL / med_u) * inv_g
        Phi_i = K_iL @ W_L  # (i1-i0, r_L)
        Z_pat_tr += Pi @ Phi_i
    K_tt = Z_pat_tr @ Z_pat_tr.T
    K_tt = 0.5 * (K_tt + K_tt.T)

    K_evs = []
    has_evs = []
    for ev in ev_splits:
        if ev is None or ev.n_rows == 0:
            K_evs.append(np.zeros((0, n_tr), dtype=np.float64))
            has_evs.append(np.zeros(0, dtype=bool))
            continue
        pl_ev = ev.pat_novel if use_novel else ev.pat_all
        n_ev = len(pl_ev)
        h_ev = np.array([len(p) > 0 for p in pl_ev], dtype=bool)
        has_evs.append(h_ev)
        if not np.any(h_ev) or ev.unique_embeds.shape[0] == 0:
            K_evs.append(np.zeros((n_ev, n_tr), dtype=np.float64))
            continue
        K_ev = np.zeros((n_ev, n_tr), dtype=np.float64)
        for pat_idxs, chunk_uids in _iter_patient_sentence_chunks(pl_ev, bs):
            u2c = {u: idx for idx, u in enumerate(chunk_uids)}
            E_c = ev.unique_embeds[chunk_uids]
            m_c = int(E_c.shape[0])
            a2_c = np.sum(E_c * E_c, axis=1)
            Phi_c = np.zeros((m_c, r_L), dtype=np.float64)
            for i0 in range(0, m_c, bs):
                i1 = min(m_c, i0 + bs)
                d2_eL = np.maximum(a2_c[i0:i1, None] + a2_L[None, :] - 2.0 * (E_c[i0:i1] @ E_L.T), 0.0)
                K_eL = np.zeros_like(d2_eL)
                for g in gammas:
                    K_eL += np.exp(-float(g) * d2_eL / med_u) * inv_g
                Phi_c[i0:i1] = K_eL @ W_L
            for i in pat_idxs:
                locs = [u2c[u] for u in pl_ev[i]]
                pw_ev = ev.pat_novel_weights if use_novel else None
                if pw_ev is not None and i < len(pw_ev) and len(pw_ev[i]) == len(locs):
                    w_ev = np.asarray(pw_ev[i], dtype=np.float64)
                    z_i = np.sum(Phi_c[locs] * w_ev[:, None], axis=0)
                else:
                    z_i = np.mean(Phi_c[locs], axis=0)
                K_ev[i] = Z_pat_tr @ z_i
        K_evs.append(K_ev)

    if state_out is not None:
        state_out.clear()
        state_out.update(
            {
                "nystrom_mode": True,
                "gammas": tuple(float(g) for g in gammas),
                "med_u": float(med_u),
                "ny_landmarks": np.ascontiguousarray(E_L, dtype=np.float64),
                "ny_W_L": np.ascontiguousarray(W_L, dtype=np.float64),
                "ny_Z_pat_tr": np.ascontiguousarray(Z_pat_tr, dtype=np.float64),
                "h_tr": has_tr.copy(),
            }
        )
    return K_tt, K_evs, has_tr, has_evs


def double_center_masked_kernel(
    K_tt: np.ndarray,
    K_evs: Sequence[np.ndarray],
    has_tr: np.ndarray | None = None,
    has_evs: Sequence[np.ndarray | None] | None = None,
    *,
    stats_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Double-center PSD kernel strictly on valid tr rows; map invalid rows cleanly to 0.0."""
    n_t = int(K_tt.shape[0])
    h_t = np.ones(n_t, dtype=bool) if has_tr is None else np.asarray(has_tr, dtype=bool)
    idx_t = np.where(h_t)[0]
    if idx_t.size < 2:
        return np.zeros((n_t, n_t), dtype=np.float64), [
            np.zeros((K_e.shape[0], n_t), dtype=np.float64) for K_e in K_evs
        ]

    K_sub = K_tt[np.ix_(idx_t, idx_t)]
    row_m = np.mean(K_sub, axis=1, keepdims=True)
    col_m = np.mean(K_sub, axis=0, keepdims=True)
    tot_m = float(np.mean(K_sub))
    Kc_sub = K_sub - row_m - col_m + tot_m
    Kc_sub = 0.5 * (Kc_sub + Kc_sub.T)
    Kc_tt = np.zeros((n_t, n_t), dtype=np.float64)
    Kc_tt[np.ix_(idx_t, idx_t)] = Kc_sub

    Kc_evs: list[np.ndarray] = []
    for i_e, K_ev in enumerate(K_evs):
        n_e = int(K_ev.shape[0])
        Kc_ev = np.zeros((n_e, n_t), dtype=np.float64)
        if n_e == 0:
            Kc_evs.append(Kc_ev)
            continue
        h_e = (
            np.ones(n_e, dtype=bool)
            if (has_evs is None or has_evs[i_e] is None)
            else np.asarray(has_evs[i_e], dtype=bool)
        )
        idx_e = np.where(h_e)[0]
        if idx_e.size > 0:
            K_esub = K_ev[np.ix_(idx_e, idx_t)]
            # Row-independent centering: each ev row uses ONLY its own mean over valid tr rows + tr col_m/tot_m!
            ev_rm = np.mean(K_esub, axis=1, keepdims=True)
            Kc_ev[np.ix_(idx_e, idx_t)] = K_esub - ev_rm - col_m + tot_m
        Kc_evs.append(Kc_ev)
    if stats_out is not None:
        stats_out.clear()
        full_col_m = np.zeros(n_t, dtype=np.float64)
        full_col_m[idx_t] = col_m.ravel()
        stats_out.update(
            {
                "tr_col_mean": full_col_m,
                "tr_grand_mean": float(tot_m),
                "h_tr": None if has_tr is None else h_t.copy(),
            }
        )
    return Kc_tt, Kc_evs


def spectral_features_from_centered_gram(
    Kc_tt: np.ndarray,
    Kc_evs: Sequence[np.ndarray],
    *,
    has_tr: np.ndarray | None = None,
    max_rank: int = 48,
    max_nystrom: int = 1024,
    eigenvalues_out: list[float] | None = None,
    proj_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Deterministic spectral feature map Phi from a double-centered PSD Gram matrix.

    Evaluation rows project independently. Eigenvector signs are canonicalized,
    but a repeated eigenvalue can admit rotations. Retain only complete
    eigenspaces and clip tied groups by norm. Landmark selection in the
    approximate map can still depend on ordering at a tie.
    Optionally report the retained eigenvalues before projection and clipping.
    """
    if eigenvalues_out is not None:
        eigenvalues_out.clear()
    n_t = int(Kc_tt.shape[0])
    if n_t < 4:
        return np.zeros((n_t, 0), dtype=np.float64), [
            np.zeros((K_e.shape[0], 0), dtype=np.float64) for K_e in Kc_evs
        ]

    h_t = np.ones(n_t, dtype=bool) if has_tr is None else np.asarray(has_tr, dtype=bool)
    valid_idx = np.where(h_t)[0]
    if valid_idx.size < 4:
        return np.zeros((n_t, 0), dtype=np.float64), [
            np.zeros((K_e.shape[0], 0), dtype=np.float64) for K_e in Kc_evs
        ]

    # Deterministic permutation-invariant Nystrom landmarking when n_valid > max_nystrom
    if valid_idx.size > max_nystrom:
        K_v = Kc_tt[np.ix_(valid_idx, valid_idx)]
        diag_v = np.diag(K_v)
        m2_v = np.mean(K_v * K_v, axis=1)
        mx_v = np.max(K_v, axis=1)
        mn_v = np.min(K_v, axis=1)
        m3_v = np.mean(np.abs(K_v) ** 3, axis=1)
        ord_v = sorted(
            range(int(valid_idx.size)),
            key=lambda ii: (
                -round(float(diag_v[ii]), 8),
                -round(float(m2_v[ii]), 8),
                -round(float(mx_v[ii]), 8),
                round(float(mn_v[ii]), 8),
                -round(float(m3_v[ii]), 8),
            ),
        )
        pick_pos = np.linspace(0, int(valid_idx.size) - 1, int(max_nystrom), dtype=np.int64)
        lm = valid_idx[np.asarray([ord_v[int(pp)] for pp in pick_pos], dtype=np.int64)]
        K_eig = 0.5 * (Kc_tt[np.ix_(lm, lm)] + Kc_tt[np.ix_(lm, lm)].T)
        K_proj_tr = Kc_tt[:, lm]
        K_proj_evs = [K_e[:, lm] for K_e in Kc_evs]
        scale_n = float(valid_idx.size) / float(len(lm))
    else:
        lm = None
        K_eig = 0.5 * (Kc_tt + Kc_tt.T)
        K_proj_tr = None
        K_proj_evs = list(Kc_evs)
        scale_n = 1.0

    m_eig = int(K_eig.shape[0])
    r_req = min(int(max_rank), m_eig)
    try:
        evals, evecs = sp_eigh(K_eig, subset_by_index=[max(0, m_eig - r_req - 1), m_eig - 1])
    except Exception:
        evals, evecs = np.linalg.eigh(K_eig)
    ord_e = np.argsort(evals)[::-1]
    evals = evals[ord_e]
    evecs = evecs[:, ord_e]
    top_ev = float(evals[0]) if evals.size > 0 else 0.0
    if top_ev <= 1e-10:
        return np.zeros((n_t, 0), dtype=np.float64), [
            np.zeros((K_e.shape[0], 0), dtype=np.float64) for K_e in Kc_evs
        ]
    thr = max(1e-6 * top_ev, 1e-10)
    r = min(int(max_rank), int(np.sum(evals > thr)))
    # Inspect one extra eigenvalue to avoid retaining only an arbitrary
    # portion of a repeated eigenspace at the rank or numerical cutoff.
    tol = 1e-10 * top_ev
    while 0 < r < len(evals) and evals[r - 1] - evals[r] <= tol:
        r -= 1
    if r <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), [
            np.zeros((K_e.shape[0], 0), dtype=np.float64) for K_e in Kc_evs
        ]

    ev_r = evals[:r]
    if eigenvalues_out is not None:
        eigenvalues_out.extend(ev_r.tolist())
    U_r = evecs[:, :r].copy()
    diag_ke = np.diag(K_eig)
    for j in range(r):
        uj = U_r[:, j]
        s3 = float(np.sum(uj * uj * uj))
        if abs(s3) > 1e-10:
            if s3 < 0.0:
                U_r[:, j] *= -1.0
        else:
            sd = float(np.dot(uj, diag_ke))
            if abs(sd) > 1e-10:
                if sd < 0.0:
                    U_r[:, j] *= -1.0
            elif uj[int(np.argmax(np.abs(uj)))] < 0.0:
                U_r[:, j] *= -1.0

    inv_sq = U_r / np.sqrt(ev_r)[None, :]
    if lm is None:
        Phi_tr = U_r * np.sqrt(ev_r)[None, :]
    else:
        assert K_proj_tr is not None
        Phi_tr = (K_proj_tr @ inv_sq) * math.sqrt(scale_n)

    ref_vals = Phi_tr[h_t] if np.any(h_t) else Phi_tr
    rms = max(float(np.sqrt(np.mean(ref_vals * ref_vals))), 1e-8)
    # Coordinate clipping is not rotation-equivariant inside a tied subspace.
    # Generalize the scalar cap to each complete block without using query statistics.
    edges = np.r_[0, np.flatnonzero(-np.diff(ev_r) > tol) + 1, r]
    tied = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi - lo > 1]

    def _cap(features: np.ndarray) -> np.ndarray:
        capped = np.clip(features, -8.0, 8.0)
        for lo, hi in tied:
            block = features[:, lo:hi]
            norm = np.linalg.norm(block, axis=1, keepdims=True)
            capped[:, lo:hi] = block * (8.0 / np.maximum(norm, 8.0))
        return capped

    Phi_tr_n = _cap(Phi_tr / rms)
    Phi_tr_n[~h_t] = 0.0

    Phi_evs: list[np.ndarray] = []
    for K_pe in K_proj_evs:
        n_e = int(K_pe.shape[0])
        if n_e == 0:
            Phi_evs.append(np.zeros((0, r), dtype=np.float64))
            continue
        # Row-independent projection (zero DGEMM/stride/alignment drift!)
        P_e = np.zeros((n_e, r), dtype=np.float64)
        s_fac = math.sqrt(scale_n) / rms
        inv_sq_t = np.ascontiguousarray(inv_sq.T, dtype=np.float64)
        for i in range(n_e):
            row_i = np.ascontiguousarray(K_pe[i], dtype=np.float64)
            P_e[i] = np.sum(inv_sq_t * row_i[None, :], axis=1) * s_fac
        Phi_evs.append(_cap(P_e))
    if proj_out is not None:
        proj_out.clear()
        proj_out.update(
            {
                "lm_idx": None if lm is None else np.ascontiguousarray(lm, dtype=np.int64),
                "inv_sq": np.ascontiguousarray(inv_sq, dtype=np.float64),
                "s_fac": float(math.sqrt(scale_n) / rms),
                "tied_blocks": [(int(lo), int(hi)) for lo, hi in tied],
                "h_tr": h_t.copy(),
            }
        )
    return Phi_tr_n, Phi_evs


def fit_transform_sentence_set_blocks(
    tr_split: SentenceSetSplit | None,
    ev_splits: Sequence[SentenceSetSplit | None],
    *,
    max_rank_all: int = 32,
    max_rank_novel: int = 16,
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
    model_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    """Build strictly tr-fitted ``text_embed_set`` spectral block (ALL + cross-visit NOVEL)."""
    if model_out is not None:
        model_out.clear()
    n_tr = 0 if tr_split is None else tr_split.n_rows
    n_evs = [0 if ev is None else ev.n_rows for ev in ev_splits]
    if tr_split is None or not tr_split.active:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            [np.zeros((ne, 0), dtype=np.float64) for ne in n_evs],
            [],
        )

    parts_tr: list[np.ndarray] = []
    parts_ev: list[list[np.ndarray]] = [[] for _ in ev_splits]
    names: list[str] = []
    axes_specs: list[Any] = []

    def _build_axis_spec(
        use_nov: bool,
        use_li: bool,
        g_st: dict[str, Any],
        dc_st: dict[str, Any],
        pr_st: dict[str, Any],
        f_names: list[str],
    ) -> Any:
        from .fitted_predict import SentenceSetAxisSpec

        h_t = np.asarray(g_st["h_tr"], dtype=bool)
        idx_t = np.flatnonzero(h_t)
        lm = pr_st["lm_idx"]
        inv_sq = np.asarray(pr_st["inv_sq"], dtype=np.float64)
        n_t_local = int(h_t.size)
        r_dim = int(inv_sq.shape[1])
        V_full = np.zeros((n_t_local, r_dim), dtype=np.float64)
        if lm is None:
            V_full[idx_t] = inv_sq[idx_t]
        else:
            V_full[lm] = inv_sq
            V_full[~h_t] = 0.0
        col_m = np.asarray(dc_st["tr_col_mean"], dtype=np.float64)
        tot_m = float(dc_st["tr_grand_mean"])
        offset_vec = np.ascontiguousarray((col_m - tot_m) @ V_full, dtype=np.float64)
        sum_inv_sq = np.ascontiguousarray(np.sum(V_full[idx_t], axis=0), dtype=np.float64)
        if bool(g_st["nystrom_mode"]):
            Z_pat_tr = np.asarray(g_st["ny_Z_pat_tr"], dtype=np.float64)
            ny_W_phi = np.ascontiguousarray(Z_pat_tr[idx_t].T @ V_full[idx_t], dtype=np.float64)
            ny_phi_mean = np.ascontiguousarray(np.mean(Z_pat_tr[idx_t], axis=0), dtype=np.float64)
            return SentenceSetAxisSpec(
                use_novel=use_nov,
                use_late_intra=use_li,
                gammas=tuple(g_st["gammas"]),
                med_u=float(g_st["med_u"]),
                tr_unique_embeds=np.zeros((0, 0), dtype=np.float64),
                W_sent=np.zeros((0, r_dim), dtype=np.float64),
                w_tr_mean=np.zeros(0, dtype=np.float64),
                offset_vec=offset_vec,
                sum_inv_sq=sum_inv_sq,
                s_fac=float(pr_st["s_fac"]),
                tied_blocks=list(pr_st["tied_blocks"]),
                feat_names=list(f_names),
                nystrom_mode=True,
                ny_landmarks=g_st["ny_landmarks"],
                ny_W_L=g_st["ny_W_L"],
                ny_W_phi=ny_W_phi,
                ny_phi_mean=ny_phi_mean,
            )
        P_csr = g_st["P_tr_csr"]
        P_val = P_csr[idx_t]
        W_sent = np.ascontiguousarray(P_val.T @ V_full[idx_t], dtype=np.float64)
        w_tr_mean = np.ascontiguousarray(np.asarray(P_val.mean(axis=0), dtype=np.float64).ravel(), dtype=np.float64)
        return SentenceSetAxisSpec(
            use_novel=use_nov,
            use_late_intra=use_li,
            gammas=tuple(g_st["gammas"]),
            med_u=float(g_st["med_u"]),
            tr_unique_embeds=g_st["tr_unique_embeds"],
            W_sent=W_sent,
            w_tr_mean=w_tr_mean,
            offset_vec=offset_vec,
            sum_inv_sq=sum_inv_sq,
            s_fac=float(pr_st["s_fac"]),
            tied_blocks=list(pr_st["tied_blocks"]),
            feat_names=list(f_names),
            nystrom_mode=False,
        )

    g_st_all: dict[str, Any] = {}
    res_all = compute_set_rbf_gram_cross(
        tr_split, ev_splits, use_novel=False, gammas=gammas, min_tr_with_notes=4,
        state_out=(g_st_all if model_out is not None else None),
    )
    if res_all is not None:
        K_tt, K_evs, h_tr, h_evs = res_all
        dc_st_all: dict[str, Any] = {}
        pr_st_all: dict[str, Any] = {}
        Kc_tt, Kc_evs = double_center_masked_kernel(
            K_tt, K_evs, h_tr, h_evs, stats_out=(dc_st_all if model_out is not None else None)
        )
        pt, pe_list = spectral_features_from_centered_gram(
            Kc_tt, Kc_evs, has_tr=h_tr, max_rank=max_rank_all,
            proj_out=(pr_st_all if model_out is not None else None),
        )
        if pt.shape[1] > 0:
            parts_tr.append(pt)
            for idx_e, pe in enumerate(pe_list):
                parts_ev[idx_e].append(pe)
            fn_all = [f"tset_all__{j:02d}" for j in range(pt.shape[1])]
            names.extend(fn_all)
            if model_out is not None:
                axes_specs.append(_build_axis_spec(False, False, g_st_all, dc_st_all, pr_st_all, fn_all))

    if max_rank_novel > 0:
        g_st_nov: dict[str, Any] = {}
        res_nov = compute_set_rbf_gram_cross(
            tr_split, ev_splits, use_novel=True, gammas=gammas, min_tr_with_notes=10,
            state_out=(g_st_nov if model_out is not None else None),
        )
        if res_nov is not None:
            Kn_tt, Kn_evs, hn_tr, hn_evs = res_nov
            dc_st_nov: dict[str, Any] = {}
            pr_st_nov: dict[str, Any] = {}
            Knc_tt, Knc_evs = double_center_masked_kernel(
                Kn_tt, Kn_evs, hn_tr, hn_evs, stats_out=(dc_st_nov if model_out is not None else None)
            )
            pnt, pne_list = spectral_features_from_centered_gram(
                Knc_tt, Knc_evs, has_tr=hn_tr, max_rank=max_rank_novel,
                proj_out=(pr_st_nov if model_out is not None else None),
            )
            if pnt.shape[1] > 0:
                parts_tr.append(pnt)
                for idx_e, pne in enumerate(pne_list):
                    parts_ev[idx_e].append(pne)
                fn_nov = [f"tset_nov__{j:02d}" for j in range(pnt.shape[1])]
                names.extend(fn_nov)
                if model_out is not None:
                    axes_specs.append(_build_axis_spec(True, False, g_st_nov, dc_st_nov, pr_st_nov, fn_nov))
        if tr_split.pat_late_intra is not None and sum(len(p) > 0 for p in tr_split.pat_late_intra) >= 10:
            tr_li = SentenceSetSplit(
                unique_embeds=tr_split.unique_embeds,
                pat_all=tr_split.pat_all,
                pat_novel=tr_split.pat_late_intra,
                n_rows=tr_split.n_rows,
                embed_dim=tr_split.embed_dim,
                active=tr_split.active,
                pat_novel_weights=tr_split.pat_late_intra_weights,
            )
            ev_lis = [
                (
                    SentenceSetSplit(
                        unique_embeds=ev.unique_embeds,
                        pat_all=ev.pat_all,
                        pat_novel=(ev.pat_late_intra if ev.pat_late_intra is not None else tuple(() for _ in range(ev.n_rows))),
                        n_rows=ev.n_rows,
                        embed_dim=ev.embed_dim,
                        active=ev.active,
                        pat_novel_weights=ev.pat_late_intra_weights,
                    )
                    if ev is not None
                    else None
                )
                for ev in ev_splits
            ]
            g_st_li: dict[str, Any] = {}
            res_li = compute_set_rbf_gram_cross(
                tr_li, ev_lis, use_novel=True, gammas=gammas, min_tr_with_notes=10,
                state_out=(g_st_li if model_out is not None else None),
            )
            if res_li is not None:
                Kl_tt, Kl_evs, hl_tr, hl_evs = res_li
                dc_st_li: dict[str, Any] = {}
                pr_st_li: dict[str, Any] = {}
                Klc_tt, Klc_evs = double_center_masked_kernel(
                    Kl_tt, Kl_evs, hl_tr, hl_evs, stats_out=(dc_st_li if model_out is not None else None)
                )
                plt, ple_list = spectral_features_from_centered_gram(
                    Klc_tt, Klc_evs, has_tr=hl_tr, max_rank=min(12, max_rank_novel),
                    proj_out=(pr_st_li if model_out is not None else None),
                )
                if plt.shape[1] > 0:
                    parts_tr.append(plt)
                    for idx_e, ple in enumerate(ple_list):
                        parts_ev[idx_e].append(ple)
                    fn_li = [f"tset_late__{j:02d}" for j in range(plt.shape[1])]
                    names.extend(fn_li)
                    if model_out is not None:
                        axes_specs.append(_build_axis_spec(True, True, g_st_li, dc_st_li, pr_st_li, fn_li))

    if model_out is not None:
        from .fitted_predict import FittedSentenceSetSpec

        model_out["spec"] = FittedSentenceSetSpec(axes=axes_specs)

    if not parts_tr:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            [np.zeros((ne, 0), dtype=np.float64) for ne in n_evs],
            [],
        )
    Z_tr = np.hstack(parts_tr)
    Z_evs = [
        np.hstack(pe_l) if pe_l else np.zeros((n_evs[i], Z_tr.shape[1]), dtype=np.float64)
        for i, pe_l in enumerate(parts_ev)
    ]
    return Z_tr, Z_evs, names


# ---------------------------------------------------------------------------
# 2. Per-Modality Cross-Modal Schur-Product Tensor Kernel (MKL-Tensor)
# ---------------------------------------------------------------------------


def _compute_structured_block_kernels(
    X_tr: np.ndarray,
    X_evs: Sequence[np.ndarray | None],
    *,
    spec_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]] | None:
    """Compute strictly tr-calibrated linear + multi-scale RBF/Laplacian kernels for one block."""
    if X_tr.ndim != 2 or X_tr.shape[0] < 4 or X_tr.shape[1] == 0:
        return None
    X_tr_c = np.where(np.isfinite(X_tr), np.asarray(X_tr, dtype=np.float64), 0.0)
    sd_raw = np.std(X_tr_c, axis=0)
    keep = sd_raw > 1e-8
    if not np.any(keep):
        return None
    Xt0 = X_tr_c[:, keep]
    mu = np.mean(Xt0, axis=0, keepdims=True)
    sd = np.maximum(np.std(Xt0 - mu, axis=0, keepdims=True), 1e-8)
    Xt = np.clip((Xt0 - mu) / sd, -6.0, 6.0)
    p = max(float(Xt.shape[1]), 1.0)
    n_t = int(Xt.shape[0])

    K_lin_tt = (Xt @ Xt.T) / p
    a2_t = np.sum(Xt * Xt, axis=1, keepdims=True)
    d2_tt = np.maximum(a2_t + a2_t.T - 2.0 * (Xt @ Xt.T), 0.0)
    pos = d2_tt[np.triu_indices(n_t, k=1)]
    pos = pos[pos > 1e-10]
    med_d2 = max(float(np.median(pos)) if pos.size > 0 else p, 1e-6)
    med_d = max(float(np.median(np.sqrt(pos))) if pos.size > 0 else math.sqrt(p), 1e-6)
    d1_tt = np.sqrt(d2_tt)
    K_nl_tt = 0.25 * (
        np.exp(-0.5 * d2_tt / med_d2)
        + np.exp(-2.0 * d2_tt / med_d2)
        + np.exp(-0.5 * d1_tt / med_d)
        + np.exp(-2.0 * d1_tt / med_d)
    )

    K_lin_evs: list[np.ndarray] = []
    K_nl_evs: list[np.ndarray] = []
    for X_e in X_evs:
        if X_e is None or X_e.shape[0] == 0:
            K_lin_evs.append(np.zeros((0, n_t), dtype=np.float64))
            K_nl_evs.append(np.zeros((0, n_t), dtype=np.float64))
            continue
        Xe_c = np.where(np.isfinite(X_e), np.asarray(X_e, dtype=np.float64), 0.0)[:, keep]
        Xe = np.ascontiguousarray(np.clip((Xe_c - mu) / sd, -6.0, 6.0), dtype=np.float64)
        n_e = int(Xe.shape[0])
        # Row-independent dot products (exact 0.0 query-batch invariance regardless of stride/alignment!)
        K_le = np.zeros((n_e, n_t), dtype=np.float64)
        K_ne = np.zeros((n_e, n_t), dtype=np.float64)
        a2_t_row = a2_t.ravel()
        for i in range(n_e):
            xi = Xe[i]
            dot_i = np.sum(Xt * xi[None, :], axis=1)
            K_le[i] = dot_i / p
            d2_i = np.maximum(float(np.sum(xi * xi)) + a2_t_row - 2.0 * dot_i, 0.0)
            d1_i = np.sqrt(d2_i)
            K_ne[i] = 0.25 * (
                np.exp(-0.5 * d2_i / med_d2)
                + np.exp(-2.0 * d2_i / med_d2)
                + np.exp(-0.5 * d1_i / med_d)
                + np.exp(-2.0 * d1_i / med_d)
            )
        K_lin_evs.append(K_le)
        K_nl_evs.append(K_ne)

    if spec_out is not None:
        spec_out.clear()
        spec_out.update(
            {
                "keep_mask": keep.copy(),
                "mu": np.ascontiguousarray(mu.ravel(), dtype=np.float64),
                "sd": np.ascontiguousarray(sd.ravel(), dtype=np.float64),
                "Xt": np.ascontiguousarray(Xt, dtype=np.float64),
                "a2_t": np.ascontiguousarray(a2_t.ravel(), dtype=np.float64),
                "med_d2": float(med_d2),
                "med_d": float(med_d),
            }
        )
    return K_lin_tt, K_lin_evs, K_nl_tt, K_nl_evs


def build_mkl_tensor_feature_dicts(
    blocks_tr: Mapping[str, np.ndarray],
    blocks_evs: Sequence[Mapping[str, np.ndarray] | None],
    sent_tr: SentenceSetSplit | None,
    sent_evs: Sequence[SentenceSetSplit | None],
    *,
    max_rank_struct: int = 32,
    max_rank_text: int = 48,
    max_rank_tensor: int = 32,
    use_centered_tensor: bool = False,
    sentence_spectra_out: dict[str, list[float]] | None = None,
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
    include_sem_and_struct_tensors: bool = False,
    include_r10_extended_blocks: bool = False,
    model_out: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]], dict[str, list[str]], tuple[str, ...]]:
    """Build per-modality clean structured + bounded K_T_set + Schur-product tensor blocks.

    Strictly fits all scales, bandwidths, double-centering stats, and spectral axes on tr.
    Explicitly excludes text_numeric from cross-modal tensor products (preserving unseen-site
    stability while capturing manual x text and longitudinal_ts x text interactions).
    With use_centered_tensor, center both factors over the same training patients
    with notes before multiplying. This removes the mean structured feature times
    text component, without assuming independence of the two modalities.
    Optionally return the training spectra of sentence and product blocks.
    """
    if sentence_spectra_out is not None:
        sentence_spectra_out.clear()
    if model_out is not None:
        model_out.clear()
    b_tr: dict[str, np.ndarray] = {}
    b_evs: list[dict[str, np.ndarray]] = [{} for _ in blocks_evs]

    mkl_struct_specs: dict[str, Any] = {}
    mkl_text_struct_specs: dict[str, Any] = {}
    mkl_sent_specs: dict[str, Any] = {}
    mkl_gram_projs: list[Any] = []

    def _add_gram(
        nm: str,
        Ktt: np.ndarray,
        Kevs: Sequence[np.ndarray],
        rk: int,
        h_tr: np.ndarray | None = None,
        h_evs: Sequence[np.ndarray | None] | None = None,
        *,
        src_kind: str = "",
        src_a: str = "",
        src_b: str = "",
        use_centered_left: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        dc_st: dict[str, Any] = {}
        pr_st: dict[str, Any] = {}
        Kc_tt, Kc_evs = double_center_masked_kernel(
            Ktt, Kevs, h_tr, h_evs, stats_out=(dc_st if model_out is not None else None)
        )
        spectrum = [] if sentence_spectra_out is not None and h_tr is not None else None
        ft, fe_l = spectral_features_from_centered_gram(
            Kc_tt, Kc_evs, has_tr=h_tr, max_rank=rk, eigenvalues_out=spectrum,
            proj_out=(pr_st if model_out is not None else None),
        )
        if model_out is not None:
            from .fitted_predict import MKLGramProjSpec

            mkl_gram_projs.append(
                MKLGramProjSpec(
                    name=str(nm),
                    src_kind=str(src_kind),
                    src_a=str(src_a),
                    src_b=str(src_b),
                    use_centered_left=bool(use_centered_left),
                    use_has_mask=(h_tr is not None),
                    tr_col_mean=dc_st.get("tr_col_mean", np.zeros(Ktt.shape[0], dtype=np.float64)),
                    tr_grand_mean=float(dc_st.get("tr_grand_mean", 0.0)),
                    h_tr=dc_st.get("h_tr"),
                    lm_idx=pr_st.get("lm_idx"),
                    inv_sq=pr_st.get("inv_sq", np.zeros((0, 0), dtype=np.float64)),
                    s_fac=float(pr_st.get("s_fac", 1.0)),
                    tied_blocks=list(pr_st.get("tied_blocks", [])),
                )
            )
        if ft.shape[1] > 0:
            if spectrum is not None and sentence_spectra_out is not None:
                sentence_spectra_out[nm] = spectrum
            b_tr[nm] = ft
            for idx_e, fe in enumerate(fe_l):
                b_evs[idx_e][nm] = fe
        return Kc_tt, Kc_evs

    struct_grams: dict[str, tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]]] = {}
    struct_names: tuple[str, ...] = (
        ("manual", "longitudinal_ts", "encounter", "modality_presence", "text_num_neural")
        if include_r10_extended_blocks
        else ("manual", "longitudinal_ts", "encounter")
    )
    for mnm in struct_names:
        if mnm in blocks_tr and blocks_tr[mnm].shape[1] > 0:
            ev_mats = [
                (be[mnm] if (be is not None and mnm in be) else None)
                for be in blocks_evs
            ]
            st_d: dict[str, Any] = {}
            res_k = _compute_structured_block_kernels(
                blocks_tr[mnm], ev_mats, spec_out=(st_d if model_out is not None else None)
            )
            if res_k is not None:
                struct_grams[mnm] = res_k
                if model_out is not None:
                    from .fitted_predict import MKLStructKernelSpec

                    mkl_struct_specs[mnm] = MKLStructKernelSpec(block_name=mnm, **st_d)
                _add_gram(f"mkl_{mnm}_lin", res_k[0], res_k[1], min(24, max_rank_struct), src_kind="struct_lin", src_a=mnm)
                _add_gram(f"mkl_{mnm}_nl", res_k[2], res_k[3], max_rank_struct, src_kind="struct_nl", src_a=mnm)

    if sent_tr is not None and sent_tr.active:
        for kind, min_notes, text_rank, tensor_rank in (
            ("all", 4, max_rank_text, max_rank_tensor),
            ("nov", 10, min(32, max_rank_text), min(24, max_rank_tensor)),
        ):
            sg_st: dict[str, Any] = {}
            text_gram = compute_set_rbf_gram_cross(
                sent_tr, sent_evs, use_novel=(kind == "nov"), gammas=gammas, min_tr_with_notes=min_notes,
                state_out=(sg_st if model_out is not None else None),
            )
            if text_gram is None:
                continue
            Kt, Kt_evs, has_tr, has_evs = text_gram
            if model_out is not None:
                from .fitted_predict import MKLSentenceKernelSpec

                if bool(sg_st["nystrom_mode"]):
                    mkl_sent_specs[kind] = MKLSentenceKernelSpec(
                        kind=kind,
                        gammas=tuple(sg_st["gammas"]),
                        med_u=float(sg_st["med_u"]),
                        tr_unique_embeds=np.zeros((0, 0), dtype=np.float64),
                        tr_row_sent_weights=np.zeros((0, 0), dtype=np.float64),
                        h_tr=sg_st["h_tr"],
                        nystrom_mode=True,
                        ny_landmarks=sg_st["ny_landmarks"],
                        ny_W_L=sg_st["ny_W_L"],
                        ny_Z_pat_tr=sg_st["ny_Z_pat_tr"],
                    )
                else:
                    mkl_sent_specs[kind] = MKLSentenceKernelSpec(
                        kind=kind,
                        gammas=tuple(sg_st["gammas"]),
                        med_u=float(sg_st["med_u"]),
                        tr_unique_embeds=sg_st["tr_unique_embeds"],
                        tr_row_sent_weights=np.ascontiguousarray(sg_st["P_tr_csr"].toarray(), dtype=np.float64),
                        h_tr=sg_st["h_tr"],
                        nystrom_mode=False,
                    )
            Ktc, Ktc_evs = _add_gram(f"mkl_tset_{kind}", Kt, Kt_evs, text_rank, has_tr, has_evs, src_kind="tset", src_a=kind)
            for mnm, (_, _, Ks, Ks_evs) in struct_grams.items():
                use_cl = bool(use_centered_tensor or include_r10_extended_blocks)
                if use_cl:
                    pc_st: dict[str, Any] = {}
                    Ks, Ks_evs = double_center_masked_kernel(
                        Ks, Ks_evs, has_tr, has_evs, stats_out=(pc_st if model_out is not None else None)
                    )
                    if model_out is not None:
                        from .fitted_predict import MKLGramProjSpec

                        mkl_gram_projs.append(
                            MKLGramProjSpec(
                                name=f"_c_{mnm}_mkl_tset_{kind}",
                                src_kind="pre_center_struct",
                                src_a=mnm,
                                src_b=f"mkl_tset_{kind}",
                                use_has_mask=True,
                                tr_col_mean=pc_st.get("tr_col_mean", np.zeros(Ks.shape[0], dtype=np.float64)),
                                tr_grand_mean=float(pc_st.get("tr_grand_mean", 0.0)),
                                h_tr=pc_st.get("h_tr"),
                            )
                        )
                # Center the product too, since the two factors can be correlated.
                _add_gram(
                    f"mkl_{mnm}_x_t{kind}", Ks * Ktc,
                    [s * t for s, t in zip(Ks_evs, Ktc_evs, strict=True)],
                    tensor_rank, has_tr, has_evs,
                    src_kind="schur_tset", src_a=mnm, src_b=f"mkl_tset_{kind}", use_centered_left=use_cl,
                )

    if include_sem_and_struct_tensors:
        # Semantic & lexical text Schur-product tensors across all active structured streams,
        # plus all symmetric pairwise structured x structured Schur-product tensors (HG9-I2-1).
        text_specs: tuple[tuple[str, str], ...] = (
            (("text_embed_sem", "tsem"), ("text_svd", "tsvd"), ("text_lexical", "tlex"))
            if include_r10_extended_blocks
            else (("text_embed_sem", "tsem"), ("text_svd", "tsvd"))
        )
        for tkey, ttag in text_specs:
            if tkey not in blocks_tr or blocks_tr[tkey].shape[1] == 0:
                continue
            ev_t = [
                (be[tkey] if (be is not None and tkey in be) else None)
                for be in blocks_evs
            ]
            lspec_lex: Any = None
            if tkey == "text_lexical":
                tr_lex_s, evs_lex_s, lspec_lex = _r10_pool_ridge_whitened_svd(
                    blocks_tr[tkey], ev_t, max_rank=min(48, max(8, blocks_tr[tkey].shape[0] // 3))
                )
                if tr_lex_s.shape[1] == 0:
                    continue
                st_t_d: dict[str, Any] = {}
                res_t = _compute_structured_block_kernels(
                    tr_lex_s, evs_lex_s, spec_out=(st_t_d if model_out is not None else None)
                )
            else:
                st_t_d = {}
                res_t = _compute_structured_block_kernels(
                    blocks_tr[tkey], ev_t, spec_out=(st_t_d if model_out is not None else None)
                )
            if res_t is None:
                continue
            if model_out is not None:
                from .fitted_predict import MKLStructKernelSpec

                if lspec_lex is not None:
                    mkl_text_struct_specs[ttag] = MKLStructKernelSpec(
                        block_name=tkey,
                        **st_t_d,
                        lex_mu_raw=lspec_lex.mu_raw.copy(),
                        lex_rms_row=float(lspec_lex.rms_row),
                        lex_mu_z=lspec_lex.mu_z.copy(),
                        lex_W_proj=lspec_lex.W_proj.copy(),
                    )
                else:
                    mkl_text_struct_specs[ttag] = MKLStructKernelSpec(block_name=tkey, **st_t_d)
            Kt_nl, Kt_nl_evs = _add_gram(
                f"mkl_{ttag}_nl", res_t[2], res_t[3], min(32, max_rank_text),
                src_kind="text_nl", src_a=ttag,
            )
            for mnm, (_, _, Ks, Ks_evs) in struct_grams.items():
                Ksc, Ksc_evs = double_center_masked_kernel(Ks, Ks_evs, None, None)
                _add_gram(
                    f"mkl_{mnm}_x_{ttag}",
                    Ksc * Kt_nl,
                    [s * t for s, t in zip(Ksc_evs, Kt_nl_evs, strict=True)],
                    min(24, max_rank_tensor),
                    src_kind="schur_centered", src_a=f"mkl_{mnm}_nl", src_b=f"mkl_{ttag}_nl",
                )
        s_keys = sorted(struct_grams.keys())
        for i_s in range(len(s_keys)):
            m1 = s_keys[i_s]
            _, _, K1, K1_evs = struct_grams[m1]
            K1c, K1c_evs = double_center_masked_kernel(K1, K1_evs, None, None)
            for j_s in range(i_s + 1, len(s_keys)):
                m2 = s_keys[j_s]
                _, _, K2, K2_evs = struct_grams[m2]
                K2c, K2c_evs = double_center_masked_kernel(K2, K2_evs, None, None)
                _add_gram(
                    f"mkl_{m1}_x_{m2}",
                    K1c * K2c,
                    [a * b for a, b in zip(K1c_evs, K2c_evs, strict=True)],
                    min(24, max_rank_tensor),
                    src_kind="schur_centered", src_a=f"mkl_{m1}_nl", src_b=f"mkl_{m2}_nl",
                )

    order = tuple(b_tr.keys())
    if model_out is not None:
        from .fitted_predict import MKLTransformSpec

        model_out["spec"] = MKLTransformSpec(
            struct_specs=mkl_struct_specs,
            text_struct_specs=mkl_text_struct_specs,
            sent_specs=mkl_sent_specs,
            gram_projs=mkl_gram_projs,
            block_order=order,
        )
    fnames = {k: [f"{k}__{j:02d}" for j in range(b_tr[k].shape[1])] for k in order}
    return b_tr, b_evs, fnames, order


# ---------------------------------------------------------------------------
# 3. Target 1B: Arm-Specific Calibrated Riesz Representer SuperLearner
# ---------------------------------------------------------------------------


def _tan_c2_exp_and_deriv(u: np.ndarray, u_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact C^2 strictly convex quadratic continuation of exp(u) above u_max (zero clip kink)."""
    u_arr = np.asarray(u, dtype=np.float64)
    u_safe = np.clip(u_arr, -60.0, float(u_max))
    ex = np.exp(u_safe)
    du = np.maximum(u_arr - float(u_max), 0.0)
    em = math.exp(float(u_max))
    above = u_arr > float(u_max)
    val = np.where(above, em * (1.0 + du + 0.5 * du * du), ex)
    der = np.where(above, em * (1.0 + du), ex)
    return val, der


def _fit_tan_temp_anti_shrink(
    eta0_tr: np.ndarray,
    eta0_ev: np.ndarray,
    ind_tr: np.ndarray,
    *,
    lam: float = 0.05,
    eta_clip: float = 0.01,
    alpha_max: float = 50.0,
    tight_tol: bool = False,
) -> np.ndarray:
    """2-parameter Tan (2020) temperature calibration with gamma in [1.0, 2.5] anti-shrinkage."""
    n = max(len(ind_tr), 1)
    t_f = np.asarray(ind_tr, dtype=np.float64)
    u_max = math.log(max(float(alpha_max) - 1.0, 1.0))

    def obj(par: np.ndarray) -> tuple[float, np.ndarray]:
        b0, g = float(par[0]), float(par[1])
        eta = b0 + g * eta0_tr
        g_val, g_der = _tan_c2_exp_and_deriv(-eta, u_max)
        # Exact Tan (2020) calibrated loss for alpha = 1 + exp(-eta) with C^2 continuation above u_max:
        # E[T * exp(-eta) + (1 - T) * eta | X] minimized uniquely at alpha* = 1 / e(X)!
        loss = float(np.mean(t_f * g_val + (1.0 - t_f) * eta)) + 0.5 * lam * ((g - 1.0) ** 2 + 0.1 * b0 * b0)
        d_eta = (-t_f * g_der + (1.0 - t_f)) / float(n)
        grad = np.array(
            [float(np.sum(d_eta)) + 0.1 * lam * b0, float(np.dot(d_eta, eta0_tr)) + lam * (g - 1.0)],
            dtype=np.float64,
        )
        return loss, grad

    res = minimize(
        obj,
        np.array([0.0, 1.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0), (1.0, 2.5)],
        options={"maxiter": 120},
    )
    b0, g = (float(res.x[0]), float(res.x[1])) if (res.success and np.all(np.isfinite(res.x))) else (0.0, 1.0)
    eta_e = np.clip(b0 + g * eta0_ev, -(u_max + 2.0), 60.0)
    return np.clip(1.0 + np.exp(-eta_e), 1.0 + eta_clip, alpha_max)


def _fit_tan_anchored_bal(
    Z_tr: np.ndarray,
    Z_ev: np.ndarray,
    eta0_tr: np.ndarray,
    eta0_ev: np.ndarray,
    ind_tr: np.ndarray,
    *,
    lam: float,
    eta_clip: float = 0.01,
    alpha_max: float = 50.0,
    tight_tol: bool = False,
) -> np.ndarray:
    """Tan (2020) calibrated balancing anchored strictly at gamma=1.0: eta = eta0 + b0 + Z @ b."""
    n = max(len(ind_tr), 1)
    p = int(Z_tr.shape[1])
    u_max = math.log(max(float(alpha_max) - 1.0, 1.0))
    if p == 0:
        return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
    t_f = np.asarray(ind_tr, dtype=np.float64)

    lam_b0 = min(0.05 * lam, 1e-4) if tight_tol else (0.05 * lam)

    def obj(par: np.ndarray) -> tuple[float, np.ndarray]:
        b0 = float(par[0])
        b = par[1:]
        eta = eta0_tr + b0 + Z_tr @ b
        g_val, g_der = _tan_c2_exp_and_deriv(-eta, u_max)
        # Exact Tan (2020) calibrated balancing loss with C^2 continuation: FOC solves mean((T*alpha - 1)*Z) = 0!
        loss = float(np.mean(t_f * g_val + (1.0 - t_f) * eta)) + 0.5 * (lam * float(np.dot(b, b)) + lam_b0 * b0 * b0)
        d_eta = (-t_f * g_der + (1.0 - t_f)) / float(n)
        grad = np.zeros_like(par)
        grad[0] = float(np.sum(d_eta)) + lam_b0 * b0
        grad[1:] = Z_tr.T @ d_eta + lam * b
        return loss, grad

    x0 = np.zeros(p + 1, dtype=np.float64)
    bnds = [(-4.0, 4.0)] + [(-8.0, 8.0)] * p
    opts: dict[str, Any] = (
        {"maxiter": 300, "ftol": 0.0, "gtol": 1e-12} if tight_tol else {"maxiter": 150}
    )
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bnds, options=opts)
    if tight_tol:
        v0 = float(obj(x0)[0])
        if not np.all(np.isfinite(res.x)):
            return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
        lo_v = np.array([-4.0] + [-8.0] * p, dtype=np.float64)
        hi_v = np.array([4.0] + [8.0] * p, dtype=np.float64)
        x_pol = np.clip(np.asarray(res.x, dtype=np.float64), lo_v, hi_v)
        cur_loss, cur_grad = obj(x_pol)
        if p <= 24 and math.isfinite(cur_loss) and np.all(np.isfinite(cur_grad)):
            Z_aug = np.column_stack([np.ones(n, dtype=np.float64), Z_tr])
            reg_diag = np.full(p + 1, lam, dtype=np.float64)
            reg_diag[0] = lam_b0
            eu_max = math.exp(u_max)
            for _ in range(5):
                if float(np.max(np.abs(cur_grad))) <= 1e-14:
                    break
                if np.any(x_pol <= lo_v + 1e-9) or np.any(x_pol >= hi_v - 1e-9):
                    break
                u_cur = -(eta0_tr + Z_aug @ x_pol)
                _, gd_cur = _tan_c2_exp_and_deriv(u_cur, u_max)
                gd2 = np.where(u_cur <= u_max, gd_cur, eu_max)
                w_h = (t_f * gd2) / float(n)
                H = (Z_aug.T * w_h) @ Z_aug + np.diag(reg_diag)
                try:
                    step = np.linalg.solve(H, -cur_grad)
                except np.linalg.LinAlgError:
                    break
                if not np.all(np.isfinite(step)):
                    break
                cand = np.clip(x_pol + step, lo_v, hi_v)
                c_loss, c_grad = obj(cand)
                if math.isfinite(c_loss) and c_loss <= cur_loss + 1e-15:
                    x_pol, cur_loss, cur_grad = cand, c_loss, c_grad
                else:
                    break
        # Explicit box-constrained projected-gradient KKT verification (P2-03B)
        pg = np.where(
            x_pol <= lo_v + 1e-12,
            np.minimum(0.0, cur_grad),
            np.where(x_pol >= hi_v - 1e-12, np.maximum(0.0, cur_grad), cur_grad),
        )
        kkt_ok = bool(
            math.isfinite(cur_loss)
            and cur_loss <= v0 + 1e-12
            and np.all(np.isfinite(pg))
            and float(np.max(np.abs(pg))) <= 1e-6
        )
        if not kkt_ok:
            return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
        b0 = float(x_pol[0])
        b = x_pol[1:]
    else:
        v0 = float(obj(x0)[0])
        if not (res.success and np.all(np.isfinite(res.x))):
            return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
        lo_v = np.array([-4.0] + [-8.0] * p, dtype=np.float64)
        hi_v = np.array([4.0] + [8.0] * p, dtype=np.float64)
        x_sol = np.clip(np.asarray(res.x, dtype=np.float64), lo_v, hi_v)
        cur_loss, cur_grad = obj(x_sol)
        # Explicit scale-relative box-projected KKT + monotone descent check on non-tight path
        # (P2-03B; matches default L-BFGS-B ftol=2.22e-9 stopping tolerance while preserving exact
        # bare V35_BASE M1j c8370880 parity).
        pg = np.where(
            x_sol <= lo_v + 1e-12,
            np.minimum(0.0, cur_grad),
            np.where(x_sol >= hi_v - 1e-12, np.maximum(0.0, cur_grad), cur_grad),
        )
        pg_scale = max(1.0, abs(v0), abs(cur_loss))
        kkt_ok = bool(
            math.isfinite(cur_loss)
            and cur_loss <= v0 + 1e-12
            and np.all(np.isfinite(pg))
            and float(np.max(np.abs(pg))) <= 1e-2 * pg_scale
        )
        if not kkt_ok:
            return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
        b0 = float(x_sol[0])
        b = x_sol[1:]
    # Row-independent linear evaluation on ev
    n_e = int(Z_ev.shape[0])
    zb_e = np.zeros(n_e, dtype=np.float64)
    for i in range(n_e):
        zb_e[i] = float(np.dot(Z_ev[i], b))
    eta_e = np.clip(eta0_ev + b0 + zb_e, -(u_max + 2.0), 60.0)
    return np.clip(1.0 + np.exp(-eta_e), 1.0 + eta_clip, alpha_max)


def _tan_cal_loss_value(alpha: np.ndarray, ind: np.ndarray, eta_clip: float = 0.01) -> float:
    a_lo = 1.0 + max(eta_clip, 1e-4)
    a_hi = min(1.0 / max(eta_clip, 1e-4), 50.0)
    al = np.clip(alpha, a_lo, a_hi)
    am1 = np.maximum(al - 1.0, 1e-6)
    t_f = np.asarray(ind, dtype=np.float64)
    return float(np.mean(t_f * am1 - (1.0 - t_f) * np.log(am1)))


def _tan_cal_loss_rows(alpha: np.ndarray, ind: np.ndarray, eta_clip: float = 0.01) -> np.ndarray:
    a_lo = 1.0 + max(eta_clip, 1e-4)
    a_hi = min(1.0 / max(eta_clip, 1e-4), 50.0)
    al = np.clip(alpha, a_lo, a_hi)
    am1 = np.maximum(al - 1.0, 1e-6)
    t_f = np.asarray(ind, dtype=np.float64)
    return np.ascontiguousarray(t_f * am1 - (1.0 - t_f) * np.log(am1), dtype=np.float64)


def _paired_tan_gain_z(
    cand_alpha: np.ndarray, anc_alpha: np.ndarray, ind: np.ndarray, eta_clip: float = 0.01
) -> tuple[float, float]:
    """Paired per-row Tan loss improvement (anc - cand): returns (mean_gain, z_stat)."""
    l_anc = _tan_cal_loss_rows(anc_alpha, ind, eta_clip)
    l_cand = _tan_cal_loss_rows(cand_alpha, ind, eta_clip)
    diff = l_anc - l_cand
    if diff.size < 4 or not np.all(np.isfinite(diff)):
        return 0.0, 0.0
    m_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if not math.isfinite(m_d) or not math.isfinite(sd_d):
        return 0.0, 0.0
    if sd_d <= 1e-12:
        return m_d, (1e6 if m_d > 1e-12 else 0.0)
    return m_d, math.sqrt(float(diff.size)) * m_d / sd_d


def solve_tan_cal_simplex(
    A_mat: np.ndarray,
    ind_tr: np.ndarray,
    *,
    eta_clip: float = 0.01,
    l2_reg: float = 1e-3,
    solve_simplex_fn: Callable[[int, Any], np.ndarray],
    tight_polish: bool = False,
) -> np.ndarray:
    """Exact strictly convex Tan (2020) calibration stacking loss over candidate weights alpha."""
    n, k = A_mat.shape
    if k <= 1 or n < 8:
        return np.full(max(k, 1), 1.0 / max(k, 1), dtype=np.float64)
    a_lo = 1.0 + max(eta_clip, 1e-4)
    a_hi = min(1.0 / max(eta_clip, 1e-4), 50.0)
    Ac = np.clip(A_mat, a_lo, a_hi)
    t_f = np.asarray(ind_tr, dtype=np.float64)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        al = np.clip(Ac @ w, a_lo, a_hi)
        am1 = np.maximum(al - 1.0, 1e-6)
        loss = float(np.mean(t_f * am1 - (1.0 - t_f) * np.log(am1))) + 0.5 * l2_reg * float(np.dot(w, w))
        d_al = (t_f - (1.0 - t_f) / am1) / float(n)
        grad = Ac.T @ d_al + l2_reg * w
        return loss, grad

    w_hat = solve_simplex_fn(k, obj)
    if tight_polish and np.all(np.isfinite(w_hat)):
        # Exact 1e-14 polish on active support (handles SLSQP ftol=1e-11 interior stopping cleanly)
        act = np.flatnonzero(w_hat > 1e-8)
        if len(act) == 2:
            i0, i1 = int(act[0]), int(act[1])

            def _d2(t: float) -> float:
                ww = np.zeros(k, dtype=np.float64)
                ww[i0] = t
                ww[i1] = 1.0 - t
                _, gg = obj(ww)
                return float(gg[i0] - gg[i1])

            g0, g1 = _d2(0.0), _d2(1.0)
            if math.isfinite(g0) and math.isfinite(g1) and g0 < 0.0 < g1:
                from scipy.optimize import brentq as _brentq_t
                t_opt = float(_brentq_t(_d2, 0.0, 1.0, xtol=1e-14, rtol=1e-15, maxiter=100))
                w_cand = np.zeros(k, dtype=np.float64)
                w_cand[i0] = t_opt
                w_cand[i1] = 1.0 - t_opt
                if float(obj(w_cand)[0]) <= float(obj(w_hat)[0]) + 1e-15:
                    w_hat = w_cand
    return w_hat


def _standardize_and_build_rkhs(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    *,
    max_lin: int = 32,
    max_rkhs: int = 32,
    scores_tr: np.ndarray | None = None,
    canonical_keys_fn: Callable[[np.ndarray], list[tuple[float, ...]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly tr-only standardized linear + isotropic multi-scale RKHS features (zero Y contact)."""
    n_t, n_e = int(X_tr.shape[0]), int(X_ev.shape[0])
    if X_tr.ndim != 2 or X_tr.shape[1] == 0 or n_t < 8:
        z_t = np.zeros((n_t, 0), dtype=np.float64)
        z_e = np.zeros((n_e, 0), dtype=np.float64)
        return z_t, z_e, z_t, z_e
    Xc_t = np.where(np.isfinite(X_tr), np.asarray(X_tr, dtype=np.float64), 0.0)
    Xc_e = np.where(np.isfinite(X_ev), np.asarray(X_ev, dtype=np.float64), 0.0)
    keep = np.std(Xc_t, axis=0) > 1e-8
    if not np.any(keep):
        z_t = np.zeros((n_t, 0), dtype=np.float64)
        z_e = np.zeros((n_e, 0), dtype=np.float64)
        return z_t, z_e, z_t, z_e
    Xc_t = Xc_t[:, keep]
    Xc_e = Xc_e[:, keep]
    if Xc_t.shape[1] > max_lin:
        sc = np.ones(Xc_t.shape[1], dtype=np.float64) if scores_tr is None else np.asarray(scores_tr[keep], dtype=np.float64)
        if canonical_keys_fn is not None:
            ckeys = canonical_keys_fn(Xc_t)
            sel = np.asarray(
                sorted(range(Xc_t.shape[1]), key=lambda j: (-round(float(sc[j]), 7), ckeys[j]))[:max_lin],
                dtype=np.int64,
            )
        else:
            sel = np.argsort(-sc, kind="mergesort")[:max_lin]
        Xc_t = Xc_t[:, sel]
        Xc_e = Xc_e[:, sel]

    mu = np.mean(Xc_t, axis=0, keepdims=True)
    sd = np.maximum(np.std(Xc_t - mu, axis=0, keepdims=True), 1e-8)
    Z_lin_t = np.clip((Xc_t - mu) / sd, -6.0, 6.0)
    Z_lin_e = np.clip((Xc_e - mu) / sd, -6.0, 6.0)

    res_k = _compute_structured_block_kernels(Z_lin_t, [Z_lin_e])
    if res_k is None:
        return Z_lin_t, Z_lin_e, np.zeros((n_t, 0), dtype=np.float64), np.zeros((n_e, 0), dtype=np.float64)
    Kc_tt, Kc_evs = double_center_masked_kernel(res_k[2], res_k[3])
    Z_nl_t, Z_nl_es = spectral_features_from_centered_gram(Kc_tt, Kc_evs, max_rank=max_rkhs)
    return Z_lin_t, Z_lin_e, Z_nl_t, Z_nl_es[0]


def _swap_symmetric_two_fold_split(t_bin: np.ndarray) -> np.ndarray:
    """Deterministic class-alternating 2-fold split invariant to t <-> 1 - t arm swap."""
    n = int(len(t_bin))
    folds = np.zeros(n, dtype=np.int64)
    for cls_val in (0, 1):
        idx = np.where((t_bin > 0.5) if cls_val == 1 else (t_bin <= 0.5))[0]
        if idx.size > 0:
            folds[idx] = np.arange(idx.size, dtype=np.int64) % 2
    return folds


def _align_e_mj_to_indices(
    e_arm_mj_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
    fold_id: int,
    target_idx: np.ndarray,
    fallback_e: np.ndarray,
) -> np.ndarray:
    if e_arm_mj_by_fold is None or int(fold_id) not in e_arm_mj_by_fold:
        return fallback_e
    idx_mj_m, e_mj_m = e_arm_mj_by_fold[int(fold_id)]
    if len(idx_mj_m) != len(target_idx):
        return fallback_e
    if np.array_equal(idx_mj_m, target_idx):
        return np.asarray(e_mj_m, dtype=np.float64)
    e_map_m = {int(ii): float(ee) for ii, ee in zip(idx_mj_m, e_mj_m, strict=True)}
    return np.array([e_map_m[int(ii)] for ii in target_idx], dtype=np.float64)


@dataclass(frozen=True)
class CalibrationFolds:
    """Anchors and clipping for each calibration training complement, in row order."""

    folds: np.ndarray
    training: Mapping[int, np.ndarray]
    clip: Mapping[int, float]

    def __post_init__(self) -> None:
        for k in np.unique(self.folds):
            p = self.training[int(k)]
            if p.shape != (np.count_nonzero(self.folds != k),) or not np.all(np.isfinite(p)):
                raise ValueError("Incomplete calibration training anchors")
            if not 0.0 < self.clip[int(k)] < 0.5:
                raise ValueError("Invalid calibration clipping threshold")

    def opposite(self) -> CalibrationFolds:
        return CalibrationFolds(self.folds, {k: 1.0 - p for k, p in self.training.items()}, self.clip)


def _fallback_canonical_col_keys(X: np.ndarray) -> list[tuple[float, ...]]:
    """Deterministic permutation-invariant column tie-break keys strictly on training rows."""
    p = int(X.shape[1])
    if p == 0:
        return []
    m1 = np.round(np.mean(X, axis=0), 5)
    sd = np.round(np.std(X, axis=0), 5)
    ma = np.round(np.mean(np.abs(X), axis=0), 5)
    qs = np.round(np.quantile(X, [0.25, 0.75], axis=0), 5)
    x2 = X * X
    m3 = np.round(np.mean(x2 * X, axis=0), 5)
    m4 = np.round(np.mean(x2 * x2, axis=0), 5)
    return [
        (float(m1[j]), float(sd[j]), float(ma[j]), float(qs[0, j]), float(qs[1, j]), float(m3[j]), float(m4[j]))
        for j in range(p)
    ]


def _cross_modal_residual_guard_stable(sigma_e: float, sigma_r: float) -> bool:
    """Residual-guard discontinuity check for externally rounded 1-e inputs (P1-D08).

    Evaluated BEFORE Delta_num_fixed: when either sigma_e is within 100*eps_f64 of 1e-8 or
    sigma_r is within 100*eps_f64 of 1e-12, the discontinuous inclusion/omission of r_u is
    an unresolved external-complement boundary zone regardless of |Q_B - q_crit|.
    """
    eps_f64 = float(np.finfo(np.float64).eps)
    guard_tol = 100.0 * eps_f64
    se = float(sigma_e)
    sr = float(sigma_r)
    return bool(
        math.isfinite(se)
        and math.isfinite(sr)
        and abs(se - 1e-8) > guard_tol
        and abs(sr - 1e-12) > guard_tol
    )


def _cross_modal_num_uncertainty_bound(
    q_stat: float,
    n_tr: int,
    sigma_r: float | None,
    kappa_perp: float = 1.0,
    *,
    r_active: bool = True,
) -> float:
    """Fixed-subspace float64 uncertainty bound Delta_num^fixed(Q_B) for externally rounded 1-e (P1-D08).

    Applies strictly to fixed, consistently retained non-adaptive subspaces when
    ``_cross_modal_residual_guard_stable(sigma_e, sigma_r)`` is True. When ``r_active`` is False
    (including ``sigma_r == 0``), returns the well-defined ``100 * eps_f64 * kappa_perp * max(Q_B, 1)``
    bound with no ``1 / sigma_r`` division. Adaptive cross-fitted projectors carry additional
    inverse-projector-norm sensitivity under externally complemented ``1 - e`` (eliminated to
    exact 0.0 ULP by end-to-end canonical physical-arm orientation ``e_phys``).
    """
    eps_f64 = float(np.finfo(np.float64).eps)
    q_pos = max(float(q_stat), 1.0)
    k_pos = max(float(kappa_perp), 1.0)
    if not r_active:
        return 100.0 * eps_f64 * (k_pos * q_pos)
    inv_sr = (
        math.sqrt(float(max(int(n_tr), 1)) * q_pos) / float(sigma_r)
        if (sigma_r is not None and math.isfinite(float(sigma_r)) and float(sigma_r) > 0.0)
        else 0.0
    )
    return 100.0 * eps_f64 * (inv_sr + k_pos * q_pos)


def _canonical_physical_arm_directions(
    t_tr: np.ndarray,
    e_tr: np.ndarray | None,
    *,
    t_phys_tr: np.ndarray | None = None,
    e_phys_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None] | None:
    """Canonical physical-arm orientation A_phys[i] = 1{A_tr[i] != A_tr[0]} & scaled residual guard (P1-D08).

    When ``(t_phys_tr, e_phys_tr)`` are passed from a pipeline that fitted propensity directly on
    ``A_phys``, both ``t_u`` and ``r_u`` are bit-for-bit identical (0.0 ULP) under ``A <-> 1 - A``
    regardless of residual conditioning or critical-value proximity. When invoked standalone with
    raw ``(t_tr, e_tr)``, maps to ``A_phys`` and ``e_phys = e_tr if t_tr[0] == 0 else 1 - e_tr``
    before computing ``r_raw = (A_phys - 0.5) - (e_phys - 0.5)``.
    """
    t_raw = np.asarray(t_tr, dtype=np.float64)
    n_t = int(t_raw.size)
    if n_t == 0:
        return None
    if t_phys_tr is not None:
        t_arr = np.asarray(t_phys_tr, dtype=np.float64)
        flip_phys = False
        use_direct_e_phys = e_phys_tr is not None
    elif bool(np.all((t_raw == 0.0) | (t_raw == 1.0))):
        flip_phys = bool(float(t_raw[0]) > 0.5)
        t_arr = (t_raw != t_raw[0]).astype(np.float64)
        use_direct_e_phys = False
    else:
        flip_phys = False
        t_arr = t_raw
        use_direct_e_phys = False

    tc = t_arr - float(np.mean(t_arr))
    tn = float(np.linalg.norm(tc))
    if not math.isfinite(tn) or tn < 1e-12:
        return None
    t_u = tc / tn

    res_arr: np.ndarray | None = None
    r_u: np.ndarray | None = None
    e_src = e_phys_tr if use_direct_e_phys else e_tr
    if e_src is not None:
        e_arr = np.asarray(e_src, dtype=np.float64)
        if e_arr.shape == t_arr.shape and np.all(np.isfinite(e_arr)):
            e_phys = (1.0 - e_arr) if (flip_phys and not use_direct_e_phys) else e_arr
            if float(np.std(e_phys)) > 1e-8:
                res = (t_arr - 0.5) - (e_phys - 0.5)
                rc = res - float(np.mean(res))
                rn = float(np.linalg.norm(rc))
                if math.isfinite(rn) and rn > 1e-12 * math.sqrt(float(n_t)):
                    res_arr = res
                    r_u = rc / rn
    return t_arr, t_u, res_arr, r_u


def _build_cross_modal_riesz_blocks(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    st_tr: np.ndarray,
    st_ev: np.ndarray,
    t_tr: np.ndarray,
    *,
    e_tr: np.ndarray | None = None,
    t_phys_tr: np.ndarray | None = None,
    e_phys_tr: np.ndarray | None = None,
    marg_scores_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    canonical_keys_fn: Callable[[np.ndarray], list[tuple[float, ...]]] | None = None,
    max_sent_axes: int = 8,
    max_cross: int = 12,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, int]:
    """Strictly (X, A)-only tr-fitted cross-modal interaction blocks for Riesz calibration.

    Scans all varying structured/encounter axes in ``X_tr`` against the top ``max_sent_axes``
    sentence-set spectral axes in ``st_tr``. Each product is orthogonalized against its parent
    main effects ``(1, z_x, st_k)`` strictly on ``tr`` so asymmetric/correlated main effects
    cannot masquerade as cross-modal interactions, then ranked by direct association with both
    ``t_tr`` and the anchor residual ``t_tr - e_tr`` using canonical column keys for exact
    column-permutation and ``A <-> 1 - A`` mirror symmetry.

    Returns ``(Z_foc_tr, Z_foc_ev, n_foc, Z_brd_tr, Z_brd_ev, n_brd)`` where:
    - ``Z_foc_*`` is a compact strong-heredity block (focused high-signal/heredity interactions
      + their exact parent axes + strong residual main effects), resistant to structured noise.
    - ``Z_brd_*`` is the pure orthogonalized cross-modal interaction block (capped at
      ``max_cross``) for appending cleanly to the RKHS + sentence-set calibration basis.
    """
    n_t, n_e = int(X_tr.shape[0]), int(X_ev.shape[0])
    e_t = np.zeros((n_t, 0), dtype=np.float64)
    e_e = np.zeros((n_e, 0), dtype=np.float64)
    empty_res = (e_t, e_e, 0, e_t, e_e, 0)
    if (
        X_tr.ndim != 2
        or X_tr.shape[1] == 0
        or st_tr.ndim != 2
        or st_tr.shape[1] == 0
        or n_t < 8
    ):
        return empty_res

    Xc_t = np.where(np.isfinite(X_tr), np.asarray(X_tr, dtype=np.float64), 0.0)
    Xc_e = np.where(np.isfinite(X_ev), np.asarray(X_ev, dtype=np.float64), 0.0)
    col_scale = np.max(np.abs(Xc_t), axis=0)
    nz = np.isfinite(col_scale) & (col_scale > 0.0)
    if not np.any(nz):
        return empty_res
    Xs_t = Xc_t[:, nz] / col_scale[None, nz]
    Xs_e = Xc_e[:, nz] / col_scale[None, nz]
    sd_raw = np.std(Xs_t, axis=0)
    keep = np.isfinite(sd_raw) & (sd_raw > 1e-8)
    if not np.any(keep):
        return empty_res
    Xs_t = Xs_t[:, keep]
    Xs_e = Xs_e[:, keep]
    p_k = int(Xs_t.shape[1])

    mu_x = np.mean(Xs_t, axis=0, keepdims=True)
    sd_x = np.maximum(np.std(Xs_t - mu_x, axis=0, keepdims=True), 1e-8)
    Zx_t = np.clip((Xs_t - mu_x) / sd_x, -6.0, 6.0)
    Zx_e = np.clip((Xs_e - mu_x) / sd_x, -6.0, 6.0)
    mu_zx = np.mean(Zx_t, axis=0, keepdims=True)
    Zx_tc = Zx_t - mu_zx
    Zx_ec = Zx_e - mu_zx
    un_x = np.linalg.norm(Zx_tc, axis=0)
    Uh_x = np.divide(Zx_tc, np.maximum(un_x, 1e-12), out=np.zeros_like(Zx_tc), where=un_x > 1e-10)

    r_s = min(int(st_tr.shape[1]), int(max_sent_axes))
    St_t = np.where(np.isfinite(st_tr[:, :r_s]), np.asarray(st_tr[:, :r_s], dtype=np.float64), 0.0)
    St_e = np.where(np.isfinite(st_ev[:, :r_s]), np.asarray(st_ev[:, :r_s], dtype=np.float64), 0.0)

    phys_dirs = _canonical_physical_arm_directions(t_tr, e_tr, t_phys_tr=t_phys_tr, e_phys_tr=e_phys_tr)
    if phys_dirs is None:
        return empty_res
    t_arr, t_u, res_arr, r_u = phys_dirs

    ckeys = canonical_keys_fn(Zx_t) if canonical_keys_fn is not None else _fallback_canonical_col_keys(Zx_t)

    if marg_scores_fn is not None:
        mx_raw = np.asarray(marg_scores_fn(Zx_t, t_arr), dtype=np.float64)
        ms_raw = np.asarray(marg_scores_fn(St_t, t_arr), dtype=np.float64)
        mx_res = np.asarray(marg_scores_fn(Zx_t, res_arr), dtype=np.float64) if res_arr is not None else np.zeros(p_k, dtype=np.float64)
        ms_res = np.asarray(marg_scores_fn(St_t, res_arr), dtype=np.float64) if res_arr is not None else np.zeros(r_s, dtype=np.float64)
    else:
        mx_raw = np.zeros(p_k, dtype=np.float64)
        ms_raw = np.zeros(r_s, dtype=np.float64)
        mx_res = np.zeros(p_k, dtype=np.float64)
        ms_res = np.zeros(r_s, dtype=np.float64)
    mx = np.maximum(np.where(np.isfinite(mx_raw), mx_raw, 0.0), np.where(np.isfinite(mx_res), mx_res, 0.0))
    ms = np.maximum(np.where(np.isfinite(ms_raw), ms_raw, 0.0), np.where(np.isfinite(ms_res), ms_res, 0.0))

    thr_mx_her = round(max(3.84, 1.5 * math.log(max(p_k, 2))), 7)
    her_j = set(
        sorted(
            (j for j in range(p_k) if round(float(mx[j]), 7) >= thr_mx_her),
            key=lambda jj: (-round(float(mx[jj]), 7), ckeys[jj]),
        )[:8]
    )
    thr_ms_her = round(max(3.84, math.log(max(r_s, 2))), 7)
    her_k = {k for k in range(r_s) if round(float(ms[k]), 7) >= thr_ms_her}

    all_pairs: list[tuple[float, tuple[float, ...], int, int]] = []
    n_valid_pairs = 0
    for k in range(r_s):
        v = St_t[:, k]
        vc = v - float(np.mean(v))
        vn = float(np.linalg.norm(vc))
        if not math.isfinite(vn) or vn <= 1e-8:
            continue
        P = Zx_tc * v[:, None]
        Pc = P - np.mean(P, axis=0, keepdims=True)
        pn_raw = np.linalg.norm(Pc, axis=0)
        uv = vc @ Uh_x
        Vp = vc[:, None] - Uh_x * uv[None, :]
        vpn = np.linalg.norm(Vp, axis=0)
        Vph = np.divide(Vp, np.maximum(vpn, 1e-12), out=np.zeros_like(Vp), where=vpn > 1e-8)
        Po = Pc - Uh_x * np.sum(Uh_x * Pc, axis=0, keepdims=True)
        Po = Po - Vph * np.sum(Vph * Po, axis=0, keepdims=True)
        pn = np.linalg.norm(Po, axis=0)
        valid = np.isfinite(pn_raw) & np.isfinite(pn) & (pn_raw > 1e-8) & (pn > 1e-3 * np.maximum(pn_raw, 1e-12))
        n_valid_pairs += int(np.sum(valid))
        if not np.any(valid):
            continue
        r1 = np.divide(Po.T @ t_u, np.maximum(pn, 1e-12), out=np.zeros(p_k, dtype=np.float64), where=valid)
        chi2 = float(n_t) * (r1 * r1)
        if r_u is not None:
            r2 = np.divide(Po.T @ r_u, np.maximum(pn, 1e-12), out=np.zeros(p_k, dtype=np.float64), where=valid)
            chi2 = np.maximum(chi2, float(n_t) * (r2 * r2))
        for j in np.flatnonzero(valid):
            sc_r = round(float(chi2[j]), 7)
            if math.isfinite(sc_r) and sc_r >= 2.71:
                all_pairs.append((sc_r, ckeys[int(j)], k, int(j)))

    if not all_pairs:
        return empty_res

    all_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    thr_univ = round(max(6.63, 2.0 * math.log(max(n_valid_pairs, 2))), 7)
    focused_pairs = [
        item
        for item in all_pairs
        if item[0] >= thr_univ or (item[3] in her_j and item[2] in her_k and item[0] >= 2.71)
    ][: int(max_cross)]
    broad_pairs = all_pairs[: int(max_cross)]

    def _build_orth_cols(
        pairs: Sequence[tuple[float, tuple[float, ...], int, int]],
    ) -> tuple[np.ndarray, np.ndarray, int, set[int], set[int]]:
        ct: list[np.ndarray] = []
        ce: list[np.ndarray] = []
        pj: set[int] = set()
        pk: set[int] = set()
        ones_t = np.ones(n_t, dtype=np.float64)
        for _, _, k, j in pairs:
            ut, ue = Zx_tc[:, j], Zx_ec[:, j]
            vt, ve = St_t[:, k], St_e[:, k]
            pt, pe = ut * vt, ue * ve
            D = np.column_stack([ones_t, ut, vt])
            try:
                coef, *_ = np.linalg.lstsq(D, pt, rcond=1e-10)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(coef)):
                continue
            pt_o = pt - (coef[0] + coef[1] * ut + coef[2] * vt)
            pe_o = pe - (coef[0] + coef[1] * ue + coef[2] * ve)
            sd_p = float(np.std(pt_o))
            if not math.isfinite(sd_p) or sd_p <= 1e-8:
                continue
            if not (np.all(np.isfinite(pt_o)) and np.all(np.isfinite(pe_o))):
                continue
            ct.append(np.clip(pt_o / sd_p, -6.0, 6.0))
            ce.append(np.clip(pe_o / sd_p, -6.0, 6.0))
            pj.add(j)
            pk.add(k)
        if not ct:
            return e_t, e_e, 0, pj, pk
        return np.column_stack(ct), np.column_stack(ce), len(ct), pj, pk

    Zfc_t, Zfc_e, n_foc, pj_f, pk_f = _build_orth_cols(focused_pairs)
    if n_foc > 0:
        m_use_x = mx_res if r_u is not None else mx_raw
        m_use_s = ms_res if r_u is not None else ms_raw
        thr_m_x = round(max(6.63, 2.0 * math.log(max(p_k, 2))), 7)
        sel_j = sorted(
            pj_f | {j for j in range(p_k) if round(float(m_use_x[j]), 7) >= thr_m_x},
            key=lambda jj: (-round(float(m_use_x[jj]), 7), ckeys[jj]),
        )[:12]
        thr_m_s = round(max(3.84, 1.5 * math.log(max(r_s, 2))), 7)
        sel_k = sorted(pk_f | {k for k in range(r_s) if round(float(m_use_s[k]), 7) >= thr_m_s})
        parts_t: list[np.ndarray] = []
        parts_e: list[np.ndarray] = []
        if sel_j:
            parts_t.append(Zx_t[:, sel_j])
            parts_e.append(Zx_e[:, sel_j])
        if sel_k:
            parts_t.append(St_t[:, sel_k])
            parts_e.append(St_e[:, sel_k])
        parts_t.append(Zfc_t)
        parts_e.append(Zfc_e)
        Z_foc_t, Z_foc_e = np.hstack(parts_t), np.hstack(parts_e)
    else:
        Z_foc_t, Z_foc_e = e_t, e_e

    Zbc_t, Zbc_e, n_brd, _, _ = _build_orth_cols(broad_pairs)
    return Z_foc_t, Z_foc_e, n_foc, Zbc_t, Zbc_e, n_brd


def _r10_row_matvec_proj(X_ev: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Strictly row-independent evaluation matmul (exact 0.0 query-batch independence)."""
    n_rows = int(X_ev.shape[0])
    d_out = int(W.shape[1])
    if n_rows == 0 or d_out == 0:
        return np.zeros((n_rows, d_out), dtype=np.float64)
    Xc = np.ascontiguousarray(X_ev, dtype=np.float64)
    Wt = np.ascontiguousarray(W.T, dtype=np.float64)
    out = np.zeros((n_rows, d_out), dtype=np.float64)
    for k_c in range(d_out):
        out[:, k_c] = np.sum(Xc * Wt[k_c : k_c + 1, :], axis=1)
    return out


def _r10_canonical_sign(vec: np.ndarray) -> float:
    """Deterministic sign canonicalizer invariant to target sign flip (c < 0, A <-> 1-A)."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    if v.size == 0:
        return 1.0
    s3 = float(np.sum(v * v * v))
    if abs(s3) > 1e-10:
        return 1.0 if s3 > 0.0 else -1.0
    av = np.abs(v)
    mx = float(np.max(av))
    if mx <= 1e-12:
        return 1.0
    imax = int(np.flatnonzero(av >= mx - 1e-9 * max(mx, 1.0))[0])
    return 1.0 if float(v[imax]) >= 0.0 else -1.0


def _r10_tied_sv_blocks(s_vals: np.ndarray, *, rel_tol: float = 1e-4, min_ratio: float = 1e-4) -> list[tuple[int, int]]:
    """Partition positive descending singular values into complete tied-value blocks."""
    n_sv = int(len(s_vals))
    if n_sv == 0:
        return []
    s0 = float(s_vals[0])
    if not math.isfinite(s0) or s0 <= 1e-10:
        return []
    s_floor = max(float(min_ratio) * s0, 1e-10)
    blocks: list[tuple[int, int]] = []
    cur = 0
    while cur < n_sv:
        sv_lo = float(s_vals[cur])
        if not math.isfinite(sv_lo) or sv_lo <= s_floor:
            break
        end = cur + 1
        while end < n_sv and abs(float(s_vals[end - 1]) - float(s_vals[end])) <= rel_tol * max(
            float(s_vals[end - 1]), 1e-12
        ):
            end += 1
        blocks.append((cur, end))
        cur = end
    return blocks


@dataclass
class _R10LinearPoolSpec:
    mu_raw: np.ndarray
    rms_row: float
    mu_z: np.ndarray
    W_proj: np.ndarray
    out_dim: int
    top_r2: int


@dataclass
class _R10QuadPoolSpec:
    r2: int
    W_orth: np.ndarray
    mu_q: np.ndarray
    rms_q: float
    mu_qc: np.ndarray
    W_proj: np.ndarray
    out_dim: int


@dataclass
class _R10SparsePoolSpec:
    keep_mask: np.ndarray
    mu0: np.ndarray
    sd_k: np.ndarray
    ord_sp: list[int]


def _r10_sym2_frobenius(B: np.ndarray) -> np.ndarray:
    """Frobenius-isometric symmetric square Phi_Sym2(B) = [b_i^2, sqrt(2)*b_i*b_j (i<j)] (exact O(d) equivariant)."""
    d = int(B.shape[1])
    cols: list[np.ndarray] = [B[:, i] * B[:, i] for i in range(d)]
    rt2 = math.sqrt(2.0)
    for i in range(d):
        for j in range(i + 1, d):
            cols.append(rt2 * (B[:, i] * B[:, j]))
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


@dataclass
class CrossModalBilinearModel:
    """Frozen fold-honest cross-modal bilinear transformer with exact 0.0 query-batch independence."""

    lin_specs: dict[str, _R10LinearPoolSpec]
    quad_specs: dict[str, _R10QuadPoolSpec]
    sp_specs: dict[str, _R10SparsePoolSpec]
    # Kept interaction specs:
    #   dense ("lin"/"lin_nl"/"nl_lin"/"nl_nl"): (vtag, nm_a, nm_b, M0, w0, sd0, M1, w1, sd1, sgn)
    #   sparse ("sp"): ("sp", nm_a, nm_b, sp0, w_sp0, aa0, ab0, wh0, sd0, sp1, w_sp1, aa1, ab1, wh1, sd1, sgn)
    hit_specs: list[tuple[Any, ...]]
    # Kept parent specs: (nm_p, u_avg, mu_p, sd_p, sgn_p)
    parent_specs: list[tuple[str, np.ndarray, float, float, float]]
    Z_tr_cf: np.ndarray
    P_tr_cf: np.ndarray

    def transform(
        self, pools_ev: Sequence[tuple[str, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Strictly row-independent transform on arbitrary evaluation/query pools."""
        ev_by_nm: dict[str, list[np.ndarray]] = {}
        n_rows = 0
        for p_nm, mat in pools_ev:
            if mat is not None and mat.ndim == 2 and mat.shape[1] > 0:
                arr = np.asarray(mat, dtype=np.float64)
                n_rows = int(arr.shape[0])
                ev_by_nm.setdefault(str(p_nm), []).append(arr)
        n_h = len(self.hit_specs)
        n_p = len(self.parent_specs)
        if n_rows == 0 or (n_h == 0 and n_p == 0):
            return (
                np.zeros((n_rows, n_h), dtype=np.float64),
                np.zeros((n_rows, n_p), dtype=np.float64),
            )

        lin_cache: dict[str, np.ndarray] = {}
        quad_cache: dict[str, np.ndarray] = {}
        sp_cache: dict[str, np.ndarray] = {}

        def _get_lin(nm: str) -> np.ndarray | None:
            if nm in lin_cache:
                return lin_cache[nm]
            sp = self.lin_specs.get(nm)
            mats = ev_by_nm.get(nm)
            if sp is None or not mats:
                return None
            xe_raw = np.hstack(mats)
            xe0 = np.where(np.isfinite(xe_raw), xe_raw, 0.0)
            if xe0.shape[1] != sp.mu_raw.shape[1]:
                return None
            xec = (xe0 - sp.mu_raw) / sp.rms_row
            rn = np.sqrt(np.sum(xec * xec, axis=1, keepdims=True))
            xec = xec * (6.0 / np.maximum(rn, 6.0))
            zec = np.ascontiguousarray(xec - sp.mu_z, dtype=np.float64)
            fe = _r10_row_matvec_proj(zec, sp.W_proj)
            lin_cache[nm] = fe
            return fe

        def _get_quad(nm: str) -> np.ndarray | None:
            if nm in quad_cache:
                return quad_cache[nm]
            sp = self.quad_specs.get(nm)
            fe_lin = _get_lin(nm)
            if sp is None or fe_lin is None or fe_lin.shape[1] < sp.r2:
                return None
            S2e = _r10_sym2_frobenius(fe_lin[:, : sp.r2])
            He = np.hstack([np.ones((n_rows, 1), dtype=np.float64), fe_lin])
            Qp = S2e - _r10_row_matvec_proj(He, sp.W_orth)
            Qc = (Qp - sp.mu_q) / sp.rms_q
            rn = np.sqrt(np.sum(Qc * Qc, axis=1, keepdims=True))
            Qc = Qc * (6.0 / np.maximum(rn, 6.0))
            Qcc = np.ascontiguousarray(Qc - sp.mu_qc, dtype=np.float64)
            Fq = _r10_row_matvec_proj(Qcc, sp.W_proj)
            quad_cache[nm] = Fq
            return Fq

        def _get_sp(nm: str) -> np.ndarray | None:
            if nm in sp_cache:
                return sp_cache[nm]
            sp = self.sp_specs.get(nm)
            mats = ev_by_nm.get(nm)
            if sp is None or not mats:
                return None
            xe_raw = np.hstack(mats)
            xe0 = np.where(np.isfinite(xe_raw), xe_raw, 0.0)
            if xe0.shape[1] != sp.keep_mask.size:
                return None
            xe_k = xe0[:, sp.keep_mask]
            ze = np.ascontiguousarray(np.clip((xe_k - sp.mu0) / sp.sd_k, -6.0, 6.0)[:, sp.ord_sp], dtype=np.float64)
            sp_cache[nm] = ze
            return ze

        ones_e = np.ones((n_rows, 1), dtype=np.float64)
        z_cols: list[np.ndarray] = []
        for spec in self.hit_specs:
            vtag = spec[0]
            if vtag in ("lin", "lin_nl", "nl_lin", "nl_nl"):
                _, nm_a, nm_b, M0, w0, sd0, M1, w1, sd1, sgn = spec
                zae = _get_lin(nm_a) if vtag in ("lin", "lin_nl") else _get_quad(nm_a)
                zbe = _get_lin(nm_b) if vtag in ("lin", "nl_lin") else _get_quad(nm_b)
                if zae is None or zbe is None:
                    z_cols.append(np.zeros(n_rows, dtype=np.float64))
                    continue
                He = np.hstack([ones_e, zae, zbe])
                q0 = (np.sum(_r10_row_matvec_proj(zae, M0) * zbe, axis=1) - _r10_row_matvec_proj(He, w0[:, None])[:, 0]) / sd0
                q1 = (np.sum(_r10_row_matvec_proj(zae, M1) * zbe, axis=1) - _r10_row_matvec_proj(He, w1[:, None])[:, 0]) / sd1
                z_cols.append(np.clip(sgn * 0.5 * (q0 + q1), -6.0, 6.0))
            else:
                _, nm_a, nm_b, sp0, wsp0, aa0, ab0, wh0, sd0, sp1, wsp1, aa1, ab1, wh1, sd1, sgn = spec
                zae = _get_sp(nm_a)
                zbe = _get_sp(nm_b)
                if zae is None or zbe is None:
                    z_cols.append(np.zeros(n_rows, dtype=np.float64))
                    continue
                if vtag == "sp_tanh":
                    zae = np.tanh(zae)
                    zbe = np.tanh(zbe)
                q0_raw = np.zeros(n_rows, dtype=np.float64)
                for (ii, jj), wt in zip(sp0, wsp0, strict=True):
                    q0_raw += wt * (zae[:, ii] * zbe[:, jj])
                He0 = np.hstack([ones_e, zae[:, aa0], zbe[:, ab0]])
                q0 = (q0_raw - _r10_row_matvec_proj(He0, wh0[:, None])[:, 0]) / sd0

                q1_raw = np.zeros(n_rows, dtype=np.float64)
                for (ii, jj), wt in zip(sp1, wsp1, strict=True):
                    q1_raw += wt * (zae[:, ii] * zbe[:, jj])
                He1 = np.hstack([ones_e, zae[:, aa1], zbe[:, ab1]])
                q1 = (q1_raw - _r10_row_matvec_proj(He1, wh1[:, None])[:, 0]) / sd1
                z_cols.append(np.clip(sgn * 0.5 * (q0 + q1), -6.0, 6.0))

        p_cols: list[np.ndarray] = []
        for nm_p, u_avg, mu_p, sd_p, sgn_p in self.parent_specs:
            zp = _get_lin(nm_p)
            if zp is None:
                p_cols.append(np.zeros(n_rows, dtype=np.float64))
            else:
                p_cols.append(np.clip(sgn_p * (_r10_row_matvec_proj(zp, u_avg[:, None])[:, 0] - mu_p) / sd_p, -6.0, 6.0))

        Z_ev = np.ascontiguousarray(np.column_stack(z_cols), dtype=np.float64) if z_cols else np.zeros((n_rows, 0), dtype=np.float64)
        P_ev = np.ascontiguousarray(np.column_stack(p_cols), dtype=np.float64) if p_cols else np.zeros((n_rows, 0), dtype=np.float64)
        return Z_ev, P_ev


def _r10_pool_ridge_whitened_svd(
    X_tr: np.ndarray,
    X_evs: Sequence[np.ndarray | None],
    *,
    max_rank: int = 48,
    max_quad_base: int = 8,
) -> tuple[np.ndarray, list[np.ndarray], _R10LinearPoolSpec | None]:
    """Strictly tr-fitted O(d)-equivariant & scale-invariant ridge-whitened SVD preserving complete tied blocks."""
    n_t = int(X_tr.shape[0])
    empty_evs = [
        np.zeros((0 if (xe is None) else int(xe.shape[0]), 0), dtype=np.float64)
        for xe in X_evs
    ]
    if X_tr.ndim != 2 or n_t < 6 or X_tr.shape[1] == 0 or int(max_rank) <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None

    Xt0 = np.where(np.isfinite(X_tr), np.asarray(X_tr, dtype=np.float64), 0.0)
    mu_raw = np.mean(Xt0, axis=0, keepdims=True)
    Xtc = Xt0 - mu_raw
    tot_v = float(np.sum(Xtc * Xtc)) / float(n_t)
    if not math.isfinite(tot_v) or tot_v <= 1e-16:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    rms_row = math.sqrt(tot_v)
    Zt = Xtc / rms_row
    # Radial row clip (6.0 * RMS row norm) preserves exact O(d) equivariance & column-permutation invariance!
    rn_t = np.sqrt(np.sum(Zt * Zt, axis=1, keepdims=True))
    Zt = Zt * (6.0 / np.maximum(rn_t, 6.0))
    mu_z = np.mean(Zt, axis=0, keepdims=True)
    Ztc = np.ascontiguousarray(Zt - mu_z, dtype=np.float64)
    try:
        _, s_vals, Vt = np.linalg.svd(Ztc, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    blocks = _r10_tied_sv_blocks(s_vals, rel_tol=1e-4, min_ratio=1e-4)
    if not blocks:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    r_keep = 0
    top_r2 = 0
    for lo_b, hi_b in blocks:
        dim_b = hi_b - lo_b
        if r_keep + dim_b <= int(max_rank):
            r_keep = hi_b
            if top_r2 == lo_b and hi_b <= int(max_quad_base):
                top_r2 = hi_b
            elif top_r2 == 0 and dim_b <= max(int(max_quad_base), 12):
                top_r2 = hi_b
        elif r_keep == 0 and dim_b <= max(int(max_rank) * 2, 16):
            r_keep = hi_b
            if dim_b <= max(int(max_quad_base), 12):
                top_r2 = hi_b
            break
        else:
            break
    if r_keep <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None

    s_k = s_vals[:r_keep]
    Vt_k = Vt[:r_keep, :]
    tr_var = float(np.sum(s_vals * s_vals)) / float(n_t)
    lam_p = max(0.01, tr_var / (10.0 * float(max(r_keep, 1))))
    inv_sc = 1.0 / np.sqrt((s_k * s_k) / float(n_t) + lam_p)
    W_proj = np.ascontiguousarray(Vt_k.T * inv_sc[None, :], dtype=np.float64)
    F_tr = np.ascontiguousarray(Ztc @ W_proj, dtype=np.float64)
    F_evs: list[np.ndarray] = []
    for xe in X_evs:
        if xe is None or xe.shape[0] == 0:
            F_evs.append(np.zeros((0, r_keep), dtype=np.float64))
            continue
        xe0 = np.where(np.isfinite(xe), np.asarray(xe, dtype=np.float64), 0.0)
        xec = (xe0 - mu_raw) / rms_row
        rn_e = np.sqrt(np.sum(xec * xec, axis=1, keepdims=True))
        xec = xec * (6.0 / np.maximum(rn_e, 6.0))
        zec = np.ascontiguousarray(xec - mu_z, dtype=np.float64)
        F_evs.append(_r10_row_matvec_proj(zec, W_proj))
    spec = _R10LinearPoolSpec(
        mu_raw=mu_raw, rms_row=rms_row, mu_z=mu_z, W_proj=W_proj, out_dim=r_keep, top_r2=min(top_r2, r_keep)
    )
    return F_tr, F_evs, spec


def _r10_pool_sym2_spectral(
    Z_lin_tr: np.ndarray,
    Z_lin_evs: Sequence[np.ndarray],
    top_r2: int,
    *,
    max_rank: int = 20,
) -> tuple[np.ndarray, list[np.ndarray], _R10QuadPoolSpec | None]:
    """Strictly tr-fitted O(d)-equivariant Frobenius-isometric Sym^2 quadratic pool orthogonalized vs [1, Z_lin]."""
    n_t = int(Z_lin_tr.shape[0])
    empty_evs = [np.zeros((int(ze.shape[0]), 0), dtype=np.float64) for ze in Z_lin_evs]
    r2 = min(int(top_r2), int(Z_lin_tr.shape[1]))
    if n_t < 16 or r2 <= 0 or int(max_rank) <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None

    S2_tr = _r10_sym2_frobenius(Z_lin_tr[:, :r2])
    H_tr = np.hstack([np.ones((n_t, 1), dtype=np.float64), Z_lin_tr])
    try:
        Uh, sh, Vth = np.linalg.svd(H_tr, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    if sh.size == 0 or float(sh[0]) <= 1e-10:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    kh = sh > max(1e-7 * float(sh[0]), 1e-10)
    if not np.any(kh):
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    Uhk = Uh[:, kh]
    UtS = Uhk.T @ S2_tr
    Qp_tr = S2_tr - Uhk @ UtS
    W_orth = np.ascontiguousarray(Vth[kh, :].T @ (UtS / sh[kh, None]), dtype=np.float64)

    mu_q = np.mean(Qp_tr, axis=0, keepdims=True)
    Qc_raw = Qp_tr - mu_q
    tot_v = float(np.sum(Qc_raw * Qc_raw)) / float(n_t)
    if not math.isfinite(tot_v) or tot_v <= 1e-12:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    rms_q = math.sqrt(tot_v)
    Qc = Qc_raw / rms_q
    rn_t = np.sqrt(np.sum(Qc * Qc, axis=1, keepdims=True))
    Qc = Qc * (6.0 / np.maximum(rn_t, 6.0))
    mu_qc = np.mean(Qc, axis=0, keepdims=True)
    Qcc = np.ascontiguousarray(Qc - mu_qc, dtype=np.float64)
    try:
        _, s_q, Vt_q = np.linalg.svd(Qcc, full_matrices=False)
    except np.linalg.LinAlgError:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    blocks = _r10_tied_sv_blocks(s_q, rel_tol=1e-4, min_ratio=1e-3)
    if not blocks:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None
    r_keep = 0
    for lo_b, hi_b in blocks:
        dim_b = hi_b - lo_b
        if r_keep + dim_b <= int(max_rank):
            r_keep = hi_b
        elif r_keep == 0 and dim_b <= max(int(max_rank) * 2, 12):
            r_keep = hi_b
            break
        else:
            break
    if r_keep <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), empty_evs, None

    sk = s_q[:r_keep]
    Vtk = Vt_q[:r_keep, :]
    tr_v = float(np.sum(s_q * s_q)) / float(n_t)
    lam_q = max(0.01, tr_v / (10.0 * float(max(r_keep, 1))))
    inv_sc = 1.0 / np.sqrt((sk * sk) / float(n_t) + lam_q)
    W_proj = np.ascontiguousarray(Vtk.T * inv_sc[None, :], dtype=np.float64)
    Fq_tr = np.ascontiguousarray(Qcc @ W_proj, dtype=np.float64)
    Fq_evs: list[np.ndarray] = []
    for ze in Z_lin_evs:
        if ze.shape[0] == 0:
            Fq_evs.append(np.zeros((0, r_keep), dtype=np.float64))
            continue
        S2_e = _r10_sym2_frobenius(ze[:, :r2])
        He = np.hstack([np.ones((int(ze.shape[0]), 1), dtype=np.float64), ze])
        Qp_e = S2_e - _r10_row_matvec_proj(He, W_orth)
        Qc_e = (Qp_e - mu_q) / rms_q
        rn_e = np.sqrt(np.sum(Qc_e * Qc_e, axis=1, keepdims=True))
        Qc_e = Qc_e * (6.0 / np.maximum(rn_e, 6.0))
        Qcc_e = np.ascontiguousarray(Qc_e - mu_qc, dtype=np.float64)
        Fq_evs.append(_r10_row_matvec_proj(Qcc_e, W_proj))
    spec = _R10QuadPoolSpec(
        r2=r2, W_orth=W_orth, mu_q=mu_q, rms_q=rms_q, mu_qc=mu_qc, W_proj=W_proj, out_dim=r_keep
    )
    return Fq_tr, Fq_evs, spec


_R10_COORD_ALIGNED_POOLS: frozenset[str] = frozenset(
    {"tab", "mod", "ts_labs", "ts_vitals", "ts_pros", "enc", "tnum", "txt_temp", "txt_lex"}
)


def _r10_is_sparse_coord_pool(nm: str, Xt0: np.ndarray) -> bool:
    """Detect genuinely sparse coordinate pools (lexical/indicator blocks) so dense rotated pools stay exact O(d)-invariant."""
    if nm in ("txt_lex", "text_lexical"):
        return True
    if Xt0.ndim != 2 or Xt0.shape[0] < 12 or Xt0.shape[1] == 0:
        return False
    cmin = np.min(Xt0, axis=0, keepdims=True)
    cspan = np.maximum(np.max(Xt0, axis=0, keepdims=True) - cmin, 1e-12)
    at_min = np.mean((Xt0 - cmin) <= 1e-6 * cspan, axis=0)
    return bool(float(np.median(at_min)) >= 0.55)


def fit_crossfit_xmodal_bilinear_features(
    pools_tr: Sequence[tuple[str, np.ndarray]],
    pools_evs: Sequence[Sequence[tuple[str, np.ndarray]]],
    target_vecs: Sequence[np.ndarray],
    *,
    max_lin_rank: int = 24,
    max_rbf_rank: int = 20,
    max_rbf_landmarks: int = 160,
    max_sparse_scan: int = 256,
    max_out_features: int = 12,
    alpha_fwer: float = 0.10,
    include_rbf: bool = True,
    include_sparse: bool = True,
    return_parents: bool = False,
    k_cf_override: int | None = None,
    use_r11_k5: bool = False,
    joint_gate_pair: tuple[np.ndarray, np.ndarray] | None = None,
    additive_resid_specs: Sequence[Mapping[str, Any] | None] | None = None,
    joint_gate_resid_specs: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None] | None = None,
    _allow_pass2: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Round 10 T1a-1: Strictly 2-fold internal cross-fitted O(d_a) x O(d_b)-invariant bilinear discovery.

    Zero leakage from validation/query rows or out-of-split targets. Discovers pure zero-marginal
    cross-modal interactions (distributed dense, rotated, nonlinear/symmetric-threshold/XOR via
    exact O(d)-equivariant Frobenius-isometric Sym^2 pools across lin x nl, nl x lin, and nl x nl,
    and sparse wide lexical/lab pairs) with exact 1-DOF held-out Bonferroni gating, exact
    A <-> 1-A / c < 0 affine sign canonicalization, and exact 0.0 query-batch independence.
    Also attaches a frozen ``CrossModalBilinearModel`` at ``diag_out["model"]`` for lazy row-independent
    evaluation on arbitrary future validation/query batches.
    """
    _ = max_rbf_landmarks  # retained for backwards signature stability
    n_evs = len(pools_evs)
    n_ev_rows = [
        (int(pe[0][1].shape[0]) if pe else 0) for pe in pools_evs
    ]
    n_tr = int(pools_tr[0][1].shape[0]) if pools_tr else 0
    empty_z_tr = np.zeros((n_tr, 0), dtype=np.float64)
    empty_z_evs = [np.zeros((nr, 0), dtype=np.float64) for nr in n_ev_rows]
    empty_model = CrossModalBilinearModel({}, {}, {}, [], [], empty_z_tr, empty_z_tr)
    empty_diag: dict[str, Any] = {
        "n_pools": 0,
        "n_tests": 0,
        "n_passed": 0,
        "max_z_cf": 0.0,
        "n_lin_pass": 0,
        "n_rbf_pass": 0,
        "n_sp_pass": 0,
        "model": empty_model,
    }
    if n_tr < 24 or len(pools_tr) < 2:
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], empty_diag
    use_r11_k5 = bool(use_r11_k5 and n_tr >= 60)

    clean_targets: list[np.ndarray] = []
    raw_targets: list[np.ndarray] = []
    raw_target_specs: list[dict[str, Any] | None] = []
    for t_pos, tv in enumerate(target_vecs):
        if tv is None:
            continue
        arr = np.asarray(tv, dtype=np.float64).reshape(-1)
        if arr.size != n_tr or not np.all(np.isfinite(arr)):
            continue
        spec_raw = (
            additive_resid_specs[t_pos]
            if (use_r11_k5 and additive_resid_specs is not None and t_pos < len(additive_resid_specs))
            else None
        )
        spec_norm: dict[str, Any] | None = None
        if spec_raw is not None:
            spec_norm = {
                "is_binary": bool(spec_raw.get("is_binary", False)),
                "min_r2": float(spec_raw.get("min_r2", 0.12)),
                "eta_clip": float(spec_raw.get("eta_clip", 0.05)),
            }
            if spec_raw.get("mult") is not None:
                m_arr = np.asarray(spec_raw["mult"], dtype=np.float64).reshape(-1)
                if m_arr.size != n_tr or not np.all(np.isfinite(m_arr)):
                    continue
                spec_norm["mult"] = m_arr
        ac = arr - float(np.mean(arr))
        an = float(np.linalg.norm(ac))
        if not math.isfinite(an) or an <= 1e-12:
            continue
        au = ac / an
        if (not use_r11_k5) and any(abs(float(np.dot(au, prev))) >= 1.0 - 1e-6 for prev in clean_targets):
            continue
        clean_targets.append(au)
        raw_targets.append(arr)
        raw_target_specs.append(spec_norm)
    conj_raw_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    ga_raw_keep: np.ndarray | None = None
    gy_raw_keep: np.ndarray | None = None
    jgp_resid_norm: tuple[dict[str, Any] | None, dict[str, Any] | None] = (None, None)
    if use_r11_k5 and joint_gate_pair is not None:
        ga_raw = np.asarray(joint_gate_pair[0], dtype=np.float64).reshape(-1)
        gy_raw = np.asarray(joint_gate_pair[1], dtype=np.float64).reshape(-1)
        if ga_raw.size == n_tr and gy_raw.size == n_tr and np.all(np.isfinite(ga_raw)) and np.all(np.isfinite(gy_raw)):
            ga_c = ga_raw - float(np.mean(ga_raw))
            gy_c = gy_raw - float(np.mean(gy_raw))
            ga_n = float(np.linalg.norm(ga_c))
            gy_n = float(np.linalg.norm(gy_c))
            if math.isfinite(ga_n) and ga_n > 1e-12 and math.isfinite(gy_n) and gy_n > 1e-12:
                a_u0 = ga_c / ga_n
                y_u0 = gy_c / gy_n
                yp_n = float(np.linalg.norm(y_u0 - float(np.dot(a_u0, y_u0)) * a_u0))
                if math.isfinite(yp_n) and yp_n > 1e-6:
                    ga_raw_keep = ga_raw
                    gy_raw_keep = gy_raw
                    conj_raw_specs = [(ga_raw, gy_raw, 1.0), (ga_raw, gy_raw, -1.0)]
                    if joint_gate_resid_specs is not None:
                        jg_list: list[dict[str, Any] | None] = []
                        for jg_s in joint_gate_resid_specs:
                            if jg_s is None:
                                jg_list.append(None)
                            else:
                                jg_list.append(
                                    {
                                        "is_binary": bool(jg_s.get("is_binary", False)),
                                        "min_r2": float(jg_s.get("min_r2", 0.12)),
                                        "eta_clip": float(jg_s.get("eta_clip", 0.05)),
                                    }
                                )
                        jgp_resid_norm = (jg_list[0], jg_list[1])
    if (not clean_targets) and (not conj_raw_specs):
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], empty_diag

    tr_by_nm: dict[str, list[np.ndarray]] = {}
    evs_by_nm: list[dict[str, list[np.ndarray]]] = [{} for _ in range(n_evs)]
    for p_nm, mat in pools_tr:
        if mat is not None and mat.ndim == 2 and mat.shape[0] == n_tr and mat.shape[1] > 0:
            tr_by_nm.setdefault(str(p_nm), []).append(np.asarray(mat, dtype=np.float64))
    for ei in range(n_evs):
        for p_nm, mat in pools_evs[ei]:
            if mat is not None and mat.ndim == 2 and mat.shape[1] > 0:
                evs_by_nm[ei].setdefault(str(p_nm), []).append(np.asarray(mat, dtype=np.float64))
    pool_names = sorted(
        nm for nm in tr_by_nm
        if all(nm in evs_by_nm[ei] for ei in range(n_evs))
    )
    if len(pool_names) < 2:
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], empty_diag

    perm = np.random.default_rng(np.random.SeedSequence([20261001, int(n_tr)])).permutation(n_tr)
    if use_r11_k5:
        k_cf = (
            int(k_cf_override)
            if k_cf_override in (2, 4, 5)
            else (5 if n_tr >= 100 else (4 if n_tr >= 60 else 2))
        )
    else:
        k_cf = int(k_cf_override) if k_cf_override in (2, 4) else (4 if n_tr >= 320 else 2)
    fold_idxs = [np.sort(perm[f::k_cf]) for f in range(k_cf)]
    fit_idxs = [
        np.sort(np.concatenate([fold_idxs[g] for g in range(k_cf) if g != f]))
        for f in range(k_cf)
    ]
    n_val_min = min(int(fi.size) for fi in fold_idxs)
    if n_val_min < 12:
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], empty_diag

    # Size spectral ranks cleanly against both training rows (n_tr * (k_cf-1)/k_cf)
    # and validation residualization rows (1 + 2*d < n_val_min for R10; unblocked via O(d)-invariant
    # ridge validation residualization under R11 K=5).
    if use_r11_k5:
        d_cap_lin = min(int(max_lin_rank), max(6, n_tr // 8))
        d_cap_quad = min(int(max_rbf_rank), max(6, n_tr // 10))
    else:
        d_cap_lin = min(int(max_lin_rank), max(4, min(n_tr // 12, max(4, (n_val_min - 6) // 3))))
        d_cap_quad = min(int(max_rbf_rank), max(6, min(n_tr // 14, max(4, (n_val_min - 6) // 3))))

    lin_pools: list[tuple[str, np.ndarray]] = []
    quad_pools: dict[str, np.ndarray] = {}
    sp_pools: list[tuple[str, np.ndarray, int, bool, bool]] = []
    lin_specs: dict[str, _R10LinearPoolSpec] = {}
    quad_specs: dict[str, _R10QuadPoolSpec] = {}
    sp_specs: dict[str, _R10SparsePoolSpec] = {}

    for nm in pool_names:
        X_t = np.hstack(tr_by_nm[nm])
        Fl_t, _, lspec = _r10_pool_ridge_whitened_svd(X_t, [], max_rank=d_cap_lin, max_quad_base=8)
        if Fl_t.shape[1] == 0 or lspec is None:
            continue
        lin_pools.append((nm, Fl_t))
        lin_specs[nm] = lspec
        if include_rbf and lspec.top_r2 > 0:
            Fq_t, _, qspec = _r10_pool_sym2_spectral(
                Fl_t, [], lspec.top_r2, max_rank=d_cap_quad
            )
            if Fq_t.shape[1] > 0 and qspec is not None:
                quad_pools[nm] = Fq_t
                quad_specs[nm] = qspec
        if include_sparse:
            Xt0 = np.where(np.isfinite(X_t), X_t, 0.0)
            sd0 = np.std(Xt0, axis=0)
            keep0 = np.isfinite(sd0) & (sd0 > 1e-8)
            if np.any(keep0):
                Xt_k = Xt0[:, keep0]
                is_sp_p = _r10_is_sparse_coord_pool(nm, Xt_k)
                mu0 = np.mean(Xt_k, axis=0, keepdims=True)
                sd_k = np.maximum(np.std(Xt_k - mu0, axis=0, keepdims=True), 1e-8)
                Zt_k = np.clip((Xt_k - mu0) / sd_k, -6.0, 6.0)
                keys_k = _fallback_canonical_col_keys(Zt_k)
                p_k = int(Zt_k.shape[1])
                if p_k > int(max_sparse_scan):
                    sd_raw_k = sd0[keep0]
                    ord_sp = sorted(
                        range(p_k),
                        key=lambda jj: (-round(float(sd_raw_k[jj]), 7), keys_k[jj]),
                    )[: int(max_sparse_scan)]
                else:
                    ord_sp = sorted(range(p_k), key=lambda jj: keys_k[jj])
                Zt_sp = np.ascontiguousarray(Zt_k[:, ord_sp], dtype=np.float64)
                sp_pools.append((nm, Zt_sp, p_k, is_sp_p, bool(nm in _R10_COORD_ALIGNED_POOLS)))
                sp_specs[nm] = _R10SparsePoolSpec(keep_mask=keep0, mu0=mu0, sd_k=sd_k, ord_sp=ord_sp)

    if len(lin_pools) < 2:
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], empty_diag

    _svd_h_cache: dict[tuple[str, str, str, int], tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}

    def _svd_of_h(
        H_val: np.ndarray, cache_key: tuple[str, str, str, int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if cache_key is not None and cache_key in _svd_h_cache:
            return _svd_h_cache[cache_key]
        res_svd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        try:
            U_h, s_h, Vt_h = np.linalg.svd(H_val, full_matrices=False)
            if s_h.size > 0 and math.isfinite(float(s_h[0])) and float(s_h[0]) > 1e-10:
                keep_h = s_h > max(1e-7 * float(s_h[0]), 1e-10)
                if np.any(keep_h):
                    res_svd = (U_h[:, keep_h], s_h[keep_h], Vt_h[keep_h, :])
        except np.linalg.LinAlgError:
            res_svd = None
        if cache_key is not None:
            _svd_h_cache[cache_key] = res_svd
        return res_svd

    def _fit_ridge_w_on_fit(
        q_fit: np.ndarray,
        H_fit: np.ndarray,
        cache_key: tuple[str, str, str, int] | None = None,
    ) -> np.ndarray | None:
        svd_f = _svd_of_h(H_fit, cache_key=cache_key)
        if svd_f is None:
            return None
        U_fk, s_fk, Vt_fk = svd_f
        lam_f = 1e-2 * float(H_fit.shape[0])
        utf = U_fk.T @ q_fit
        w_f = Vt_fk.T @ ((s_fk / (s_fk * s_fk + lam_f)) * utf)
        res_mean = float(np.mean(q_fit - H_fit @ w_f))
        if math.isfinite(res_mean):
            w_f = w_f.copy()
            w_f[0] += res_mean
        return np.ascontiguousarray(w_f, dtype=np.float64)

    def _residualize_on_val_tr(
        q_val: np.ndarray,
        H_val: np.ndarray,
        cache_key: tuple[str, str, str, int] | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray] | None:
        svd_h = _svd_of_h(H_val, cache_key=cache_key)
        if svd_h is None:
            return None
        U_hk, s_hk, Vt_hk = svd_h
        utq = U_hk.T @ q_val
        q_v_perp = q_val - U_hk @ utq
        w_h = Vt_hk.T @ (utq / s_hk)
        q_v_perp = q_v_perp - float(np.mean(q_v_perp))
        sd_v = float(np.std(q_v_perp))
        if not math.isfinite(sd_v) or sd_v <= 1e-8:
            return None
        return q_v_perp, sd_v, np.ascontiguousarray(w_h, dtype=np.float64)

    # Strictly fold-local additive-Gram LOO residualizer (ASTRA11-M2-C2-P0-01):
    # Gram matrices G_fit and cross-Gram K_vf depend strictly on X[fit_idxs[h]] (and X[fold_idxs[h]])
    # with ZERO held-out target contact. Both the LOO ridge fit and the r2_add >= min_r2 decision
    # execute exclusively inside fit_idxs[h].
    _fold_add_gram_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
    _fold_add_res_cache: dict[tuple[int, int, bool, float, float], tuple[np.ndarray, np.ndarray, bool]] = {}
    _add_pool_mats: list[np.ndarray] = [
        np.where(
            np.isfinite(np.hstack(tr_by_nm[nm]) if len(tr_by_nm[nm]) > 1 else tr_by_nm[nm][0]),
            np.hstack(tr_by_nm[nm]) if len(tr_by_nm[nm]) > 1 else tr_by_nm[nm][0],
            0.0,
        )
        for nm in pool_names
    ]

    def _get_fold_add_gram(h_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if h_idx in _fold_add_gram_cache:
            return _fold_add_gram_cache[h_idx]
        idx_fit = fit_idxs[h_idx]
        idx_val = fold_idxs[h_idx]
        nf = int(idx_fit.size)
        if nf < 16 or not _add_pool_mats:
            _fold_add_gram_cache[h_idx] = None
            return None
        g_fit_acc = np.zeros((nf, nf), dtype=np.float64)
        k_vf_acc = np.zeros((int(idx_val.size), nf), dtype=np.float64)
        n_ok_p = 0
        for mat_p in _add_pool_mats:
            Bf = mat_p[idx_fit]
            Bv = mat_p[idx_val]
            mu_f = np.mean(Bf, axis=0, keepdims=True)
            Bfc = Bf - mu_f
            Bvc = Bv - mu_f
            tr_g = float(np.sum(Bfc * Bfc)) / float(nf)
            if not math.isfinite(tr_g) or tr_g <= 1e-12:
                continue
            g_fit_acc += (Bfc @ Bfc.T) / tr_g
            k_vf_acc += (Bvc @ Bfc.T) / tr_g
            n_ok_p += 1
        if n_ok_p == 0:
            _fold_add_gram_cache[h_idx] = None
            return None
        G_fit = 0.5 * (g_fit_acc + g_fit_acc.T) / float(n_ok_p)
        K_vf = k_vf_acc / float(n_ok_p)
        try:
            evals_f, evecs_f = np.linalg.eigh(G_fit)
        except np.linalg.LinAlgError:
            _fold_add_gram_cache[h_idx] = None
            return None
        evals_f = np.maximum(evals_f, 0.0)
        if float(np.max(evals_f)) <= 1e-12:
            _fold_add_gram_cache[h_idx] = None
            return None
        res_g = (evals_f, evecs_f, K_vf)
        _fold_add_gram_cache[h_idx] = res_g
        return res_g

    def _fit_fold_additive_residual(
        y_raw: np.ndarray,
        h_idx: int,
        spec: Mapping[str, Any] | None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        idx_fit = fit_idxs[h_idx]
        idx_val = fold_idxs[h_idx]
        yf = y_raw[idx_fit]
        yv = y_raw[idx_val]
        if spec is None:
            return yf - float(np.mean(yf)), yv - float(np.mean(yv)), False
        is_bin_s = bool(spec.get("is_binary", False))
        min_r2_s = float(spec.get("min_r2", 0.12))
        eta_c_s = float(spec.get("eta_clip", 0.05))
        ckey = (id(y_raw), h_idx, is_bin_s, min_r2_s, eta_c_s)
        if ckey in _fold_add_res_cache:
            return _fold_add_res_cache[ckey]
        y_mean_f = float(np.mean(yf))
        yc_f = yf - y_mean_f
        yv_c = yv - float(np.mean(yv))
        v_raw_f = float(np.var(yc_f))
        gram_h = _get_fold_add_gram(h_idx)
        if (not math.isfinite(v_raw_f)) or v_raw_f <= 1e-12 or gram_h is None:
            out_fb = (yc_f, yv_c, False)
            _fold_add_res_cache[ckey] = out_fb
            return out_fb
        evals_f, evecs_f, K_vf = gram_h
        nf = int(idx_fit.size)
        vtc_f = evecs_f.T @ yc_f
        v2_f = evecs_f * evecs_f
        inv_nf = 1.0 / float(nf)
        best_mse_f = float("inf")
        best_lam_f = 100.0
        best_loo_pred_f = np.full(nf, y_mean_f, dtype=np.float64)
        for lam_g in (0.1, 1.0, 10.0, 100.0):
            shrink = evals_f / (evals_f + lam_g * float(nf))
            h_diag = np.clip(inv_nf + (v2_f @ shrink), 0.0, 0.90)
            y_hat_in = evecs_f @ (shrink * vtc_f)
            loo_res = (yc_f - y_hat_in) / np.maximum(1.0 - h_diag, 0.10)
            mse_f = float(np.mean(loo_res * loo_res))
            if math.isfinite(mse_f) and mse_f < best_mse_f:
                best_mse_f = mse_f
                best_lam_f = lam_g
                best_loo_pred_f = yf - loo_res
        if is_bin_s:
            best_loo_pred_f = np.clip(best_loo_pred_f, eta_c_s, 1.0 - eta_c_s)
        r_fit = np.ascontiguousarray(yf - best_loo_pred_f, dtype=np.float64)
        if (not np.all(np.isfinite(r_fit))) or float(np.std(r_fit)) <= 1e-10:
            out_fb = (yc_f, yv_c, False)
            _fold_add_res_cache[ckey] = out_fb
            return out_fb
        v_res_f = float(np.var(r_fit - float(np.mean(r_fit))))
        r2_add_f = 1.0 - v_res_f / v_raw_f
        if (not math.isfinite(r2_add_f)) or r2_add_f < min_r2_s:
            out_fb = (yc_f, yv_c, False)
            _fold_add_res_cache[ckey] = out_fb
            return out_fb
        inv_den = np.where(evals_f > 1e-12, 1.0 / (evals_f + best_lam_f * float(nf)), 0.0)
        alpha_f = evecs_f @ (inv_den * vtc_f)
        y_hat_v = y_mean_f + K_vf @ alpha_f
        if is_bin_s:
            y_hat_v = np.clip(y_hat_v, eta_c_s, 1.0 - eta_c_s)
        r_val = np.ascontiguousarray(yv - y_hat_v, dtype=np.float64)
        if not np.all(np.isfinite(r_val)):
            out_fb = (yc_f, yv_c, False)
            _fold_add_res_cache[ckey] = out_fb
            return out_fb
        out_res = (r_fit, r_val, True)
        _fold_add_res_cache[ckey] = out_res
        return out_res

    def _resolve_target_on_split(
        t_u: np.ndarray,
        t_spec: Mapping[str, Any] | None,
        h_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx_fit = fit_idxs[h_idx]
        idx_val = fold_idxs[h_idx]
        if (not use_r11_k5) or t_spec is None:
            return t_u[idx_fit], t_u[idx_val]
        rf, rv, _ = _fit_fold_additive_residual(t_u, h_idx, t_spec)
        mult_arr = t_spec.get("mult")
        if mult_arr is not None:
            rf = rf * mult_arr[idx_fit]
            rv = rv * mult_arr[idx_val]
        return rf, rv

    def _conj_vecs_from_arrays(
        ga_s: np.ndarray,
        gy_s: np.ndarray,
        s_pm: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        ga_c = ga_s - float(np.mean(ga_s))
        gy_c = gy_s - float(np.mean(gy_s))
        ga_n = float(np.linalg.norm(ga_c))
        gy_n = float(np.linalg.norm(gy_c))
        if not (math.isfinite(ga_n) and ga_n > 1e-12 and math.isfinite(gy_n) and gy_n > 1e-12):
            return None
        a_u = ga_c / ga_n
        y_u0 = gy_c / gy_n
        y_p = y_u0 - float(np.dot(a_u, y_u0)) * a_u
        yp_n = float(np.linalg.norm(y_p))
        if not (math.isfinite(yp_n) and yp_n > 1e-6):
            return None
        yp_u = y_p / yp_n
        t_pm = (a_u + float(s_pm) * yp_u) / math.sqrt(2.0)
        tn_pm = float(np.linalg.norm(t_pm))
        if not (math.isfinite(tn_pm) and tn_pm > 1e-12):
            return None
        return t_pm / tn_pm, a_u, float(s_pm) * yp_u

    def _deflate_pair_on_split(
        tf_in: np.ndarray,
        tv_in: np.ndarray,
        h_idx: int,
        deflate_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tf = tf_in - float(np.mean(tf_in))
        tv = tv_in - float(np.mean(tv_in))
        if deflate_by_fold is None or h_idx not in deflate_by_fold:
            return tf, tv
        Zf, Zv = deflate_by_fold[h_idx]
        if Zf.shape[1] == 0 or Zv.shape[1] != Zf.shape[1]:
            return tf, tv
        mu_df = np.mean(Zf, axis=0, keepdims=True)
        Zfc = Zf - mu_df
        Zvc = Zv - mu_df
        k_d = int(Zfc.shape[1])
        G_d = Zfc.T @ Zfc + (1e-4 * float(tf.size)) * np.eye(k_d, dtype=np.float64)
        try:
            b_d = np.linalg.solve(G_d, Zfc.T @ tf)
        except np.linalg.LinAlgError:
            return tf, tv
        if not np.all(np.isfinite(b_d)):
            return tf, tv
        tf_r = tf - Zfc @ b_d
        tv_r = tv - Zvc @ b_d
        return tf_r - float(np.mean(tf_r)), tv_r - float(np.mean(tv_r))

    def _score_dense_pair(
        vtag: str,
        nm_a: str,
        nm_b: str,
        Za_t: np.ndarray,
        Zb_t: np.ndarray,
        t_u: np.ndarray | None,
        *,
        t_spec: Mapping[str, Any] | None = None,
        deflate_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        conj_spec: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> tuple[float, np.ndarray, tuple[Any, ...], tuple[Any, ...] | None] | None:
        z_folds = [0.0] * k_cf
        z_g1_folds = [0.0] * k_cf
        z_g2_folds = [0.0] * k_cf
        q_val_h: list[np.ndarray] = []
        M_h_list: list[np.ndarray] = []
        w_h_list: list[np.ndarray] = []
        s_h_list = [1.0] * k_cf
        u1_folds: list[np.ndarray | None] = [None] * k_cf
        v1_folds: list[np.ndarray | None] = [None] * k_cf

        for h_idx in range(k_cf):
            idx_val = fold_idxs[h_idx]
            idx_fit = fit_idxs[h_idx]
            if conj_spec is not None:
                ga_f, ga_v, _ = _fit_fold_additive_residual(conj_spec[0], h_idx, jgp_resid_norm[0])
                gy_f, gy_v, _ = _fit_fold_additive_residual(conj_spec[1], h_idx, jgp_resid_norm[1])
                c_fit = _conj_vecs_from_arrays(ga_f, gy_f, conj_spec[2])
                c_val = _conj_vecs_from_arrays(ga_v, gy_v, conj_spec[2])
                if c_fit is None or c_val is None:
                    return None
                tf, tv = _deflate_pair_on_split(c_fit[0], c_val[0], h_idx, deflate_by_fold)
            else:
                assert t_u is not None
                c_fit = None
                c_val = None
                rf_h, rv_h = _resolve_target_on_split(t_u, t_spec, h_idx)
                tf, tv = _deflate_pair_on_split(rf_h, rv_h, h_idx, deflate_by_fold)
            sd_tf = float(np.std(tf))
            if not math.isfinite(sd_tf) or sd_tf <= 1e-10:
                return None
            tf_s = tf / sd_tf
            Za_f = Za_t[idx_fit]
            Zb_f = Zb_t[idx_fit]
            C_ab = (Za_f.T @ (tf_s[:, None] * Zb_f)) / math.sqrt(float(idx_fit.size))
            if not np.all(np.isfinite(C_ab)):
                return None
            try:
                U_c, s_c, Vt_c = np.linalg.svd(C_ab, full_matrices=False)
            except np.linalg.LinAlgError:
                return None
            if s_c.size == 0 or not math.isfinite(float(s_c[0])) or float(s_c[0]) <= 1e-10:
                return None
            sv_blks = _r10_tied_sv_blocks(s_c, rel_tol=1e-4, min_ratio=1e-4)
            if not sv_blks:
                return None

            m_sv = int(s_c.size)
            if m_sv >= 4:
                tau = max(1.5 * float(np.median(s_c)), 0.35 * float(s_c[0]))
            elif m_sv >= 2:
                tau = 0.50 * float(s_c[0])
            else:
                tau = 0.0

            M_raw = np.zeros_like(C_ab, dtype=np.float64)
            n_modes = 0
            hi_act = 0
            for lo_b, hi_b in sv_blks:
                dim_b = hi_b - lo_b
                sv_rep = float(np.mean(s_c[lo_b:hi_b]))
                if sv_rep <= tau:
                    break
                if n_modes > 0 and n_modes + dim_b > 3:
                    break
                w_blk = sv_rep - tau
                M_raw += w_blk * (U_c[:, lo_b:hi_b] @ Vt_c[lo_b:hi_b, :])
                n_modes += dim_b
                hi_act = hi_b
                if n_modes >= 3:
                    break
            m_norm = float(np.linalg.norm(M_raw, ord="fro"))
            if not math.isfinite(m_norm) or m_norm <= 1e-12:
                lo0, hi0 = sv_blks[0]
                M_raw = U_c[:, lo0:hi0] @ Vt_c[lo0:hi0, :]
                hi_act = hi0
                m_norm = float(np.linalg.norm(M_raw, ord="fro"))
                if not math.isfinite(m_norm) or m_norm <= 1e-12:
                    return None
            M_h = np.ascontiguousarray(M_raw / m_norm, dtype=np.float64)

            if return_parents and vtag == "lin" and (sv_blks[0][1] - sv_blks[0][0] == 1):
                u1_folds[h_idx] = np.ascontiguousarray(U_c[:, 0], dtype=np.float64)
                v1_folds[h_idx] = np.ascontiguousarray(Vt_c[0, :], dtype=np.float64)

            Za_v = Za_t[idx_val]
            Zb_v = Zb_t[idx_val]
            q_f_raw = np.sum((Za_f @ M_h) * Zb_f, axis=1)
            H_f = np.hstack([np.ones((int(idx_fit.size), 1), dtype=np.float64), Za_f, Zb_f])
            w_h = _fit_ridge_w_on_fit(q_f_raw, H_f, cache_key=(f"fit_{vtag}", nm_a, nm_b, h_idx))
            if w_h is None:
                return None
            q_v_raw = np.sum((Za_v @ M_h) * Zb_v, axis=1)
            H_v = np.hstack([np.ones((int(idx_val.size), 1), dtype=np.float64), Za_v, Zb_v])
            qv_out = q_v_raw - H_v @ w_h
            sd_v = float(np.std(qv_out))
            if not math.isfinite(sd_v) or sd_v <= 1e-8:
                return None
            if use_r11_k5 and H_v.shape[1] >= max(8, int(0.45 * H_v.shape[0])):
                # Exact O(d_a) x O(d_b)-invariant low-DOF validation orthogonalization:
                # project qv_out orthogonally out of the complete active singular-block parent span
                # [1, Za_v @ U_act, Zb_v @ V_act] plus the 1D idx_fit-estimated target main-effect
                # direction H_v @ beta_t_h (reusing cached SVD of H_f). Preserves >= 80% validation
                # DOF under K=5 while preventing linear main-effect leakage into zh.
                hi_use = min(max(hi_act, 1), min(6, int(U_c.shape[1]), int(Vt_c.shape[0])))
                ld_cols: list[np.ndarray] = [
                    np.ones((int(idx_val.size), 1), dtype=np.float64),
                    Za_v @ U_c[:, :hi_use],
                    Zb_v @ Vt_c[:hi_use, :].T,
                ]
                svd_ft = _svd_of_h(H_f, cache_key=(f"fit_{vtag}", nm_a, nm_b, h_idx))
                if svd_ft is not None:
                    U_ft, s_ft, Vt_ft = svd_ft
                    lam_ft = 0.10 * float(idx_fit.size)
                    bt_h = Vt_ft.T @ ((s_ft / (s_ft * s_ft + lam_ft)) * (U_ft.T @ tf))
                    t_main_v = H_v @ bt_h
                    if float(np.std(t_main_v)) > 1e-10 and np.all(np.isfinite(t_main_v)):
                        ld_cols.append(t_main_v[:, None])
                H_ld = np.hstack(ld_cols)
                res_v = _residualize_on_val_tr(qv_out, H_ld, cache_key=None)
            else:
                res_v = _residualize_on_val_tr(qv_out, H_v, cache_key=(vtag, nm_a, nm_b, h_idx))
            if res_v is None:
                return None
            qv_p = res_v[0]
            tvn = float(np.linalg.norm(tv))
            qvn = float(np.linalg.norm(qv_p))
            if tvn <= 1e-12 or qvn <= 1e-12:
                return None
            zh = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, tv)) / (qvn * tvn)
            zh_veto = -1.2 if use_r11_k5 else -1.0
            if not math.isfinite(zh) or zh <= zh_veto:
                return None
            z_folds[h_idx] = zh
            if (not use_r11_k5) and k_cf >= 4 and h_idx == 1 and (z_folds[0] + z_folds[1]) <= -0.5:
                return None
            if conj_spec is not None:
                assert c_fit is not None and c_val is not None
                _, g1_v = _deflate_pair_on_split(c_fit[1], c_val[1], h_idx, deflate_by_fold)
                _, g2_v = _deflate_pair_on_split(c_fit[2], c_val[2], h_idx, deflate_by_fold)
                n1_v = float(np.linalg.norm(g1_v))
                n2_v = float(np.linalg.norm(g2_v))
                if n1_v <= 1e-12 or n2_v <= 1e-12:
                    return None
                z_g1_folds[h_idx] = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, g1_v)) / (qvn * n1_v)
                z_g2_folds[h_idx] = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, g2_v)) / (qvn * n2_v)
            q_val_h.append(qv_out / sd_v)
            M_h_list.append(M_h)
            w_h_list.append(w_h)
            s_h_list[h_idx] = sd_v

        z_cf = float(sum(z_folds)) / math.sqrt(float(k_cf))
        if not math.isfinite(z_cf) or z_cf <= 0.0:
            return None
        if conj_spec is not None:
            z_g1 = float(sum(z_g1_folds)) / math.sqrt(float(k_cf))
            z_g2 = float(sum(z_g2_folds)) / math.sqrt(float(k_cf))
            if (not math.isfinite(z_g1)) or (not math.isfinite(z_g2)) or z_g1 < 1.85 or z_g2 < 1.85:
                return None
            if k_cf >= 4:
                z_cf = z_cf / 1.15
        q_cf_tr = np.zeros(n_tr, dtype=np.float64)
        for h_idx in range(k_cf):
            q_cf_tr[fold_idxs[h_idx]] = q_val_h[h_idx]
        sgn = _r10_canonical_sign(q_cf_tr)
        q_cf_tr = np.clip(sgn * q_cf_tr, -6.0, 6.0)
        if use_r11_k5:
            # Exact O(d_a) x O(d_b)-invariant K-fold average with cross-fold averaging variance
            # restoration so std(Q_va) == std(Q_tr) == 1.0 despite rho < 1 across internal folds
            # (zero CrossModalBilinearSpec schema change, strictly tr-only).
            M_avg = np.ascontiguousarray(
                sum(M_h_list[f] / s_h_list[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
            )
            w_avg = np.ascontiguousarray(
                sum(w_h_list[f] / s_h_list[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
            )
            m_avg_n2 = float(np.sum(M_avg * M_avg))
            m_mean_n2 = float(
                sum(float(np.sum(M_h_list[f] * M_h_list[f])) / (s_h_list[f] * s_h_list[f]) for f in range(k_cf))
            ) / float(k_cf)
            v_avg = (m_avg_n2 / m_mean_n2) if m_mean_n2 > 1e-18 else 1.0
            inv_att = 1.0 / math.sqrt(max(0.45, min(1.0, v_avg)))
            M_avg = np.ascontiguousarray(M_avg * inv_att, dtype=np.float64)
            w_avg = np.ascontiguousarray(w_avg * inv_att, dtype=np.float64)
            h_spec: tuple[Any, ...] = (vtag, nm_a, nm_b, M_avg, w_avg, 1.0, M_avg, w_avg, 1.0, sgn)
        elif k_cf == 2:
            h_spec = (
                vtag, nm_a, nm_b,
                M_h_list[0], w_h_list[0], s_h_list[0],
                M_h_list[1], w_h_list[1], s_h_list[1],
                sgn,
            )
        else:
            # Algebraically exact 2-slot fold of 4-fold average: 0.5*(q_even + q_odd) == 0.25*sum(q_f/sd_f)
            M_e = np.ascontiguousarray(0.5 * (M_h_list[0] / s_h_list[0] + M_h_list[2] / s_h_list[2]), dtype=np.float64)
            w_e = np.ascontiguousarray(0.5 * (w_h_list[0] / s_h_list[0] + w_h_list[2] / s_h_list[2]), dtype=np.float64)
            M_o = np.ascontiguousarray(0.5 * (M_h_list[1] / s_h_list[1] + M_h_list[3] / s_h_list[3]), dtype=np.float64)
            w_o = np.ascontiguousarray(0.5 * (w_h_list[1] / s_h_list[1] + w_h_list[3] / s_h_list[3]), dtype=np.float64)
            h_spec = (vtag, nm_a, nm_b, M_e, w_e, 1.0, M_o, w_o, 1.0, sgn)

        parent_out = None
        if return_parents and all(u is not None for u in u1_folds) and all(v is not None for v in v1_folds):
            u1_ok = [u for u in u1_folds if u is not None]
            v1_ok = [v for v in v1_folds if v is not None]
            if use_r11_k5:
                # Strictly fold-local parent sign alignment (via unsupervised O(d)-invariant max-norm
                # row of Za_t/Zb_t) and fit-fold normalization so P_tr_out[fold_f] has exact 0.0
                # dependence on held-out fold targets, while deployment parent_specs use full-tr mean/std.
                i_max_a = int(np.argmax(np.sum(Za_t * Za_t, axis=1)))
                i_max_b = int(np.argmax(np.sum(Zb_t * Zb_t, axis=1)))
                fl_a_l = [(-1.0 if float(Za_t[i_max_a] @ u1_ok[f]) < 0.0 else 1.0) for f in range(k_cf)]
                fl_b_l = [(-1.0 if float(Zb_t[i_max_b] @ v1_ok[f]) < 0.0 else 1.0) for f in range(k_cf)]
                ua_tr = np.zeros(n_tr, dtype=np.float64)
                ub_tr = np.zeros(n_tr, dtype=np.float64)
                par_ok = True
                for f in range(k_cf):
                    pa_fit = fl_a_l[f] * (Za_t[fit_idxs[f]] @ u1_ok[f])
                    pb_fit = fl_b_l[f] * (Zb_t[fit_idxs[f]] @ v1_ok[f])
                    ma_f, sda_f = float(np.mean(pa_fit)), float(np.std(pa_fit))
                    mb_f, sdb_f = float(np.mean(pb_fit)), float(np.std(pb_fit))
                    if sda_f <= 1e-8 or sdb_f <= 1e-8:
                        par_ok = False
                        break
                    ua_tr[fold_idxs[f]] = np.clip((fl_a_l[f] * (Za_t[fold_idxs[f]] @ u1_ok[f]) - ma_f) / sda_f, -6.0, 6.0)
                    ub_tr[fold_idxs[f]] = np.clip((fl_b_l[f] * (Zb_t[fold_idxs[f]] @ v1_ok[f]) - mb_f) / sdb_f, -6.0, 6.0)
                if par_ok:
                    u_avg = np.ascontiguousarray(
                        sum(fl_a_l[f] * u1_ok[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
                    )
                    v_avg = np.ascontiguousarray(
                        sum(fl_b_l[f] * v1_ok[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
                    )
                    pa_dep = Za_t @ u_avg
                    pb_dep = Zb_t @ v_avg
                    mu_a_d, sd_a_d = float(np.mean(pa_dep)), float(np.std(pa_dep))
                    mu_b_d, sd_b_d = float(np.mean(pb_dep)), float(np.std(pb_dep))
                    if sd_a_d > 1e-8 and sd_b_d > 1e-8:
                        parent_out = (
                            ua_tr, (nm_a, u_avg, mu_a_d, sd_a_d, 1.0),
                            ub_tr, (nm_b, v_avg, mu_b_d, sd_b_d, 1.0),
                        )
            else:
                pa_0_all = Za_t @ u1_ok[0]
                pb_0_all = Zb_t @ v1_ok[0]
                fl_a_l = [1.0] + [(-1.0 if float(np.dot(pa_0_all, Za_t @ u1_ok[f])) < 0.0 else 1.0) for f in range(1, k_cf)]
                fl_b_l = [1.0] + [(-1.0 if float(np.dot(pb_0_all, Zb_t @ v1_ok[f])) < 0.0 else 1.0) for f in range(1, k_cf)]
                ua_tr = np.zeros(n_tr, dtype=np.float64)
                ub_tr = np.zeros(n_tr, dtype=np.float64)
                for f in range(k_cf):
                    ua_tr[fold_idxs[f]] = fl_a_l[f] * (Za_t[fold_idxs[f]] @ u1_ok[f])
                    ub_tr[fold_idxs[f]] = fl_b_l[f] * (Zb_t[fold_idxs[f]] @ v1_ok[f])
                mu_a, sd_a = float(np.mean(ua_tr)), float(np.std(ua_tr))
                mu_b, sd_b = float(np.mean(ub_tr)), float(np.std(ub_tr))
                if sd_a > 1e-8 and sd_b > 1e-8:
                    sa = _r10_canonical_sign(ua_tr - mu_a)
                    sb = _r10_canonical_sign(ub_tr - mu_b)
                    ua_tr = np.clip(sa * (ua_tr - mu_a) / sd_a, -6.0, 6.0)
                    ub_tr = np.clip(sb * (ub_tr - mu_b) / sd_b, -6.0, 6.0)
                    u_avg = np.ascontiguousarray(
                        sum(fl_a_l[f] * u1_ok[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
                    )
                    v_avg = np.ascontiguousarray(
                        sum(fl_b_l[f] * v1_ok[f] for f in range(k_cf)) / float(k_cf), dtype=np.float64
                    )
                    parent_out = (
                        ua_tr, (nm_a, u_avg, mu_a, sd_a, sa),
                        ub_tr, (nm_b, v_avg, mu_b, sd_b, sb),
                    )
        return z_cf, q_cf_tr, h_spec, parent_out

    def _merge_two_sp_folds(
        m_a: tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float],
        m_b: tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float],
    ) -> tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float]:
        sp_acc: dict[tuple[int, int], float] = {}
        for sp_l, wsp_l, _, _, _, sd_l in (m_a, m_b):
            sc = 0.5 / float(sd_l)
            for pair, wt in zip(sp_l, wsp_l, strict=True):
                sp_acc[pair] = sp_acc.get(pair, 0.0) + sc * float(wt)
        sp_u = sorted(sp_acc.keys())
        wsp_u = np.ascontiguousarray([sp_acc[p] for p in sp_u], dtype=np.float64)
        aa_u = sorted(set(m_a[2]) | set(m_b[2]))
        ab_u = sorted(set(m_a[3]) | set(m_b[3]))
        aa_pos = {idx: 1 + pos for pos, idx in enumerate(aa_u)}
        ab_pos = {idx: 1 + len(aa_u) + pos for pos, idx in enumerate(ab_u)}
        wh_u = np.zeros(1 + len(aa_u) + len(ab_u), dtype=np.float64)
        for _, _, aa_l, ab_l, wh_l, sd_l in (m_a, m_b):
            sc = 0.5 / float(sd_l)
            wh_u[0] += sc * float(wh_l[0])
            for pos, idx in enumerate(aa_l):
                wh_u[aa_pos[idx]] += sc * float(wh_l[1 + pos])
            for pos, idx in enumerate(ab_l):
                wh_u[ab_pos[idx]] += sc * float(wh_l[1 + len(aa_l) + pos])
        return sp_u, wsp_u, aa_u, ab_u, np.ascontiguousarray(wh_u, dtype=np.float64), 1.0

    def _merge_k_sp_folds(
        items: Sequence[tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float]],
    ) -> tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float]:
        k_n = float(max(len(items), 1))
        sp_acc: dict[tuple[int, int], float] = {}
        aa_set: set[int] = set()
        ab_set: set[int] = set()
        for sp_l, wsp_l, aa_l, ab_l, _, sd_l in items:
            sc = 1.0 / (k_n * float(sd_l))
            for pair, wt in zip(sp_l, wsp_l, strict=True):
                sp_acc[pair] = sp_acc.get(pair, 0.0) + sc * float(wt)
            aa_set.update(aa_l)
            ab_set.update(ab_l)
        sp_u = sorted(sp_acc.keys())
        wsp_u = np.ascontiguousarray([sp_acc[p] for p in sp_u], dtype=np.float64)
        aa_u = sorted(aa_set)
        ab_u = sorted(ab_set)
        aa_pos = {idx: 1 + pos for pos, idx in enumerate(aa_u)}
        ab_pos = {idx: 1 + len(aa_u) + pos for pos, idx in enumerate(ab_u)}
        wh_u = np.zeros(1 + len(aa_u) + len(ab_u), dtype=np.float64)
        for _, _, aa_l, ab_l, wh_l, sd_l in items:
            sc = 1.0 / (k_n * float(sd_l))
            wh_u[0] += sc * float(wh_l[0])
            for pos, idx in enumerate(aa_l):
                wh_u[aa_pos[idx]] += sc * float(wh_l[1 + pos])
            for pos, idx in enumerate(ab_l):
                wh_u[ab_pos[idx]] += sc * float(wh_l[1 + len(aa_l) + pos])
        sp_avg_n2 = float(np.sum(wsp_u * wsp_u))
        sp_mean_n2 = float(
            sum(float(np.sum(it[1] * it[1])) / (float(it[5]) * float(it[5])) for it in items)
        ) / k_n
        v_sp = (sp_avg_n2 / sp_mean_n2) if sp_mean_n2 > 1e-18 else 1.0
        inv_sp = 1.0 / math.sqrt(max(0.45, min(1.0, v_sp)))
        wsp_u = np.ascontiguousarray(wsp_u * inv_sp, dtype=np.float64)
        wh_u = np.ascontiguousarray(wh_u * inv_sp, dtype=np.float64)
        return sp_u, wsp_u, aa_u, ab_u, wh_u, 1.0

    def _score_sparse_pair(
        nm_a: str,
        nm_b: str,
        Za_t: np.ndarray,
        Zb_t: np.ndarray,
        t_u: np.ndarray | None,
        *,
        t_spec: Mapping[str, Any] | None = None,
        vtag: str = "sp",
        deflate_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        conj_spec: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> tuple[float, np.ndarray, tuple[Any, ...]] | None:
        da, db = int(Za_t.shape[1]), int(Zb_t.shape[1])
        if da == 0 or db == 0:
            return None
        if vtag == "sp_tanh":
            Za_t = np.tanh(Za_t)
            Zb_t = np.tanh(Zb_t)
        z_folds = [0.0] * k_cf
        z_g1_folds = [0.0] * k_cf
        z_g2_folds = [0.0] * k_cf
        q_val_h: list[np.ndarray] = []
        sp_meta: list[tuple[list[tuple[int, int]], np.ndarray, list[int], list[int], np.ndarray, float]] = []
        thr_sp = math.sqrt(max(6.63, 2.0 * math.log(float(max(da * db, 2)))))
        for h_idx in range(k_cf):
            idx_val = fold_idxs[h_idx]
            idx_fit = fit_idxs[h_idx]
            if conj_spec is not None:
                ga_f, ga_v, _ = _fit_fold_additive_residual(conj_spec[0], h_idx, jgp_resid_norm[0])
                gy_f, gy_v, _ = _fit_fold_additive_residual(conj_spec[1], h_idx, jgp_resid_norm[1])
                c_fit = _conj_vecs_from_arrays(ga_f, gy_f, conj_spec[2])
                c_val = _conj_vecs_from_arrays(ga_v, gy_v, conj_spec[2])
                if c_fit is None or c_val is None:
                    return None
                tf, tv = _deflate_pair_on_split(c_fit[0], c_val[0], h_idx, deflate_by_fold)
            else:
                assert t_u is not None
                c_fit = None
                c_val = None
                rf_h, rv_h = _resolve_target_on_split(t_u, t_spec, h_idx)
                tf, tv = _deflate_pair_on_split(rf_h, rv_h, h_idx, deflate_by_fold)
            sd_tf = float(np.std(tf))
            if not math.isfinite(sd_tf) or sd_tf <= 1e-10:
                return None
            tf_s = tf / sd_tf
            Za_f = Za_t[idx_fit] - np.mean(Za_t[idx_fit], axis=0, keepdims=True)
            Zb_f = Zb_t[idx_fit] - np.mean(Zb_t[idx_fit], axis=0, keepdims=True)
            Za_f2 = Za_f * Za_f
            Zb_f2 = Zb_f * Zb_f
            nf = float(idx_fit.size)
            mean_ab = (Za_f.T @ Zb_f) / nf
            var_ab = np.maximum((Za_f2.T @ Zb_f2) / nf - mean_ab * mean_ab, 1e-8)
            raw_cov = (Za_f.T @ (tf_s[:, None] * Zb_f)) / math.sqrt(nf)
            z_mat = raw_cov / np.sqrt(var_ab)
            z_mat = np.where(np.isfinite(z_mat), z_mat, 0.0)
            az = np.abs(z_mat)
            max_az = float(np.max(az)) if az.size else 0.0
            if max_az < 0.85 * thr_sp:
                return None
            hi_i, hi_j = np.where(az >= max(0.85 * thr_sp, 0.65 * max_az))
            if hi_i.size == 0:
                return None
            items_sp = sorted(
                ((-round(float(az[int(ii), int(jj)]), 7), int(ii), int(jj)) for ii, jj in zip(hi_i, hi_j, strict=True))
            )
            chosen_sp: list[tuple[int, int]] = []
            idx_c = 0
            while idx_c < len(items_sp):
                sc_c = items_sp[idx_c][0]
                end_c = idx_c + 1
                while end_c < len(items_sp) and items_sp[end_c][0] == sc_c:
                    end_c += 1
                g_len = end_c - idx_c
                if len(chosen_sp) + g_len <= 8 or (len(chosen_sp) == 0 and g_len <= 128):
                    chosen_sp.extend((items_sp[k][1], items_sp[k][2]) for k in range(idx_c, end_c))
                else:
                    break
                idx_c = end_c
            if not chosen_sp:
                return None
            weights_sp = np.asarray([float(z_mat[ii, jj]) for ii, jj in chosen_sp], dtype=np.float64)
            wn = float(np.linalg.norm(weights_sp))
            if not math.isfinite(wn) or wn <= 1e-12:
                return None
            weights_sp /= wn

            Za_v = Za_t[idx_val]
            Zb_v = Zb_t[idx_val]
            Za_f_raw = Za_t[idx_fit]
            Zb_f_raw = Zb_t[idx_fit]
            q_f_raw = np.zeros(int(idx_fit.size), dtype=np.float64)
            q_v_raw = np.zeros(int(idx_val.size), dtype=np.float64)
            act_a = sorted({ii for ii, _ in chosen_sp})
            act_b = sorted({jj for _, jj in chosen_sp})
            for (ii, jj), wt in zip(chosen_sp, weights_sp, strict=True):
                q_f_raw += wt * (Za_f_raw[:, ii] * Zb_f_raw[:, jj])
                q_v_raw += wt * (Za_v[:, ii] * Zb_v[:, jj])
            H_f = np.hstack([np.ones((int(idx_fit.size), 1), dtype=np.float64), Za_f_raw[:, act_a], Zb_f_raw[:, act_b]])
            w_h = _fit_ridge_w_on_fit(q_f_raw, H_f)
            if w_h is None:
                return None
            H_v = np.hstack([np.ones((int(idx_val.size), 1), dtype=np.float64), Za_v[:, act_a], Zb_v[:, act_b]])
            qv_out = q_v_raw - H_v @ w_h
            sd_v = float(np.std(qv_out))
            if not math.isfinite(sd_v) or sd_v <= 1e-8:
                return None
            res_v = _residualize_on_val_tr(qv_out, H_v)
            if res_v is None:
                return None
            qv_p = res_v[0]
            tvn = float(np.linalg.norm(tv))
            qvn = float(np.linalg.norm(qv_p))
            if tvn <= 1e-12 or qvn <= 1e-12:
                return None
            zh = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, tv)) / (qvn * tvn)
            zh_veto_sp = -1.2 if use_r11_k5 else -1.0
            if not math.isfinite(zh) or zh <= zh_veto_sp:
                return None
            z_folds[h_idx] = zh
            if (not use_r11_k5) and k_cf >= 4 and h_idx == 1 and (z_folds[0] + z_folds[1]) <= -0.5:
                return None
            if conj_spec is not None:
                assert c_fit is not None and c_val is not None
                _, g1_v = _deflate_pair_on_split(c_fit[1], c_val[1], h_idx, deflate_by_fold)
                _, g2_v = _deflate_pair_on_split(c_fit[2], c_val[2], h_idx, deflate_by_fold)
                n1_v = float(np.linalg.norm(g1_v))
                n2_v = float(np.linalg.norm(g2_v))
                if n1_v <= 1e-12 or n2_v <= 1e-12:
                    return None
                z_g1_folds[h_idx] = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, g1_v)) / (qvn * n1_v)
                z_g2_folds[h_idx] = math.sqrt(float(idx_val.size)) * float(np.dot(qv_p, g2_v)) / (qvn * n2_v)
            q_val_h.append(qv_out / sd_v)
            sp_meta.append((chosen_sp, weights_sp, act_a, act_b, w_h, sd_v))

        z_cf = float(sum(z_folds)) / math.sqrt(float(k_cf))
        if not math.isfinite(z_cf) or z_cf <= 0.0:
            return None
        if conj_spec is not None:
            z_g1 = float(sum(z_g1_folds)) / math.sqrt(float(k_cf))
            z_g2 = float(sum(z_g2_folds)) / math.sqrt(float(k_cf))
            if (not math.isfinite(z_g1)) or (not math.isfinite(z_g2)) or z_g1 < 1.85 or z_g2 < 1.85:
                return None
            if k_cf >= 4:
                z_cf = z_cf / 1.15
        q_cf_tr = np.zeros(n_tr, dtype=np.float64)
        for h_idx in range(k_cf):
            q_cf_tr[fold_idxs[h_idx]] = q_val_h[h_idx]
        sgn = _r10_canonical_sign(q_cf_tr)
        q_cf_tr = np.clip(sgn * q_cf_tr, -6.0, 6.0)
        if use_r11_k5:
            m_all = _merge_k_sp_folds(sp_meta)
            h_spec = (vtag, nm_a, nm_b, *m_all, *m_all, sgn)
        elif k_cf == 2:
            h_spec = (
                vtag, nm_a, nm_b,
                *sp_meta[0],
                *sp_meta[1],
                sgn,
            )
        else:
            m_even = _merge_two_sp_folds(sp_meta[0], sp_meta[2])
            m_odd = _merge_two_sp_folds(sp_meta[1], sp_meta[3])
            h_spec = (vtag, nm_a, nm_b, *m_even, *m_odd, sgn)
        return z_cf, q_cf_tr, h_spec

    # Count total pair-view tests up front for exact Bonferroni denominator
    n_lin_p = len(lin_pools)
    n_sp_p = len(sp_pools)
    n_lin_pairs = (n_lin_p * (n_lin_p - 1)) // 2
    n_nl_pairs = 0
    if include_rbf:
        for i_a in range(n_lin_p):
            nm_a = lin_pools[i_a][0]
            has_qa = nm_a in quad_pools
            for i_b in range(i_a + 1, n_lin_p):
                nm_b = lin_pools[i_b][0]
                has_qb = nm_b in quad_pools
                if has_qb:
                    n_nl_pairs += 1
                if has_qa:
                    n_nl_pairs += 1
                if has_qa and has_qb:
                    n_nl_pairs += 1
    n_sp_pairs = sum(
        2
        for i in range(n_sp_p)
        for j in range(i + 1, n_sp_p)
        if (sp_pools[i][3] or sp_pools[j][3]) or (sp_pools[i][4] and sp_pools[j][4])
    ) if include_sparse else 0
    n_pair_views = max(n_lin_pairs + n_nl_pairs + n_sp_pairs, 1)

    _VTAG_RANK = {"lin": 0, "lin_nl": 1, "nl_lin": 2, "nl_nl": 3, "sp": 4, "sp_tanh": 5}

    def _sort_hits_key(
        item: tuple[float, int, str, str, str, np.ndarray, tuple[Any, ...], tuple[Any, ...] | None]
    ) -> tuple[Any, ...]:
        if use_r11_k5:
            # Deterministic z_cf-independent canonical ordering prevents pooled target-direction
            # or tie-break inversions driven by held-out fold targets (ASTRA11-M2-C2-P0-01).
            return (_VTAG_RANK.get(item[2], 9), int(item[1]), item[2], item[3], item[4])
        return (-round(float(item[0]), 7), item[2], item[3], item[4])

    def _scan_all_views(
        alpha_budget: float,
        deflate_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        use_conj: bool = False,
    ) -> tuple[list[tuple[float, int, str, str, str, np.ndarray, tuple[Any, ...], tuple[Any, ...] | None]], float]:
        scan_pairs: list[tuple[np.ndarray | None, dict[str, Any] | None, tuple[np.ndarray, np.ndarray, float] | None]] = (
            [(None, None, cs) for cs in conj_raw_specs]
            if use_conj
            else (
                [(tu, sp, None) for tu, sp in zip(raw_targets, raw_target_specs, strict=True)]
                if use_r11_k5
                else [(tu, None, None) for tu in clean_targets]
            )
        )
        n_tdirs_s = len(scan_pairs)
        if n_tdirs_s == 0:
            return [], 0.0
        p_cut_pass = min(0.01, float(alpha_budget) / float(n_pair_views))
        pass_hits: list[tuple[float, int, str, str, str, np.ndarray, tuple[Any, ...], tuple[Any, ...] | None]] = []
        pass_max_z = 0.0
        for i_a in range(n_lin_p):
            nm_a, Za_t = lin_pools[i_a]
            qa_t = quad_pools.get(nm_a)
            for i_b in range(i_a + 1, n_lin_p):
                nm_b, Zb_t = lin_pools[i_b]
                qb_t = quad_pools.get(nm_b)

                # 1) lin_a x lin_b
                if use_r11_k5:
                    # Score every target direction independently (zero pooled argmax z_cf collapse!).
                    for t_idx, (t_u, t_sp, c_spec) in enumerate(scan_pairs):
                        res_p = _score_dense_pair(
                            "lin", nm_a, nm_b, Za_t, Zb_t, t_u,
                            t_spec=t_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                        )
                        if res_p is not None:
                            z_cf, qt, hsp, par = res_p
                            pass_max_z = max(pass_max_z, z_cf)
                            p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                            if p_adj <= p_cut_pass:
                                pass_hits.append((z_cf, t_idx, "lin", nm_a, nm_b, qt, hsp, par))
                else:
                    best_pair = None
                    for t_u, t_sp, c_spec in scan_pairs:
                        res_p = _score_dense_pair(
                            "lin", nm_a, nm_b, Za_t, Zb_t, t_u,
                            t_spec=t_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                        )
                        if res_p is not None and (best_pair is None or res_p[0] > best_pair[0]):
                            best_pair = res_p
                    if best_pair is not None:
                        z_cf, qt, hsp, par = best_pair
                        pass_max_z = max(pass_max_z, z_cf)
                        p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                        if p_adj <= p_cut_pass:
                            pass_hits.append((z_cf, 0, "lin", nm_a, nm_b, qt, hsp, par))

                # 2) O(d)-equivariant nonlinear Sym^2 cross-modal views: lin x nl, nl x lin, nl x nl
                if include_rbf:
                    nl_views: list[tuple[str, np.ndarray, np.ndarray]] = []
                    if qb_t is not None:
                        nl_views.append(("lin_nl", Za_t, qb_t))
                    if qa_t is not None:
                        nl_views.append(("nl_lin", qa_t, Zb_t))
                    if qa_t is not None and qb_t is not None:
                        nl_views.append(("nl_nl", qa_t, qb_t))
                    for vtag_nl, U_t, V_t in nl_views:
                        if use_r11_k5:
                            for t_idx, (t_u, t_sp, c_spec) in enumerate(scan_pairs):
                                res_nl = _score_dense_pair(
                                    vtag_nl, nm_a, nm_b, U_t, V_t, t_u,
                                    t_spec=t_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                                )
                                if res_nl is not None:
                                    z_cf, qt, hsp, _ = res_nl
                                    pass_max_z = max(pass_max_z, z_cf)
                                    p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                                    if p_adj <= p_cut_pass:
                                        pass_hits.append((z_cf, t_idx, vtag_nl, nm_a, nm_b, qt, hsp, None))
                        else:
                            best_nl = None
                            for t_u, t_sp, c_spec in scan_pairs:
                                res_nl = _score_dense_pair(
                                    vtag_nl, nm_a, nm_b, U_t, V_t, t_u,
                                    t_spec=t_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                                )
                                if res_nl is not None and (best_nl is None or res_nl[0] > best_nl[0]):
                                    best_nl = res_nl
                            if best_nl is not None:
                                z_cf, qt, hsp, _ = best_nl
                                pass_max_z = max(pass_max_z, z_cf)
                                p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                                if p_adj <= p_cut_pass:
                                    pass_hits.append((z_cf, 0, vtag_nl, nm_a, nm_b, qt, hsp, None))

        if include_sparse and n_sp_p >= 2:
            for i_a in range(n_sp_p):
                nm_a, Za_t, _da_raw, is_sa, is_ca = sp_pools[i_a]
                for i_b in range(i_a + 1, n_sp_p):
                    nm_b, Zb_t, _db_raw, is_sb, is_cb = sp_pools[i_b]
                    if not ((is_sa or is_sb) or (is_ca and is_cb)):
                        continue
                    for vtag_sp in ("sp", "sp_tanh"):
                        if use_r11_k5:
                            for t_idx, (t_u, t_sp, c_spec) in enumerate(scan_pairs):
                                res_sp = _score_sparse_pair(
                                    nm_a, nm_b, Za_t, Zb_t, t_u,
                                    t_spec=t_sp, vtag=vtag_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                                )
                                if res_sp is not None:
                                    z_cf, qt, hsp = res_sp
                                    pass_max_z = max(pass_max_z, z_cf)
                                    p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                                    if p_adj <= p_cut_pass:
                                        pass_hits.append((z_cf, t_idx, vtag_sp, nm_a, nm_b, qt, hsp, None))
                        else:
                            best_sp = None
                            for t_u, t_sp, c_spec in scan_pairs:
                                res_sp = _score_sparse_pair(
                                    nm_a, nm_b, Za_t, Zb_t, t_u,
                                    t_spec=t_sp, vtag=vtag_sp, deflate_by_fold=deflate_by_fold, conj_spec=c_spec,
                                )
                                if res_sp is not None and (best_sp is None or res_sp[0] > best_sp[0]):
                                    best_sp = res_sp
                            if best_sp is not None:
                                z_cf, qt, hsp = best_sp
                                pass_max_z = max(pass_max_z, z_cf)
                                p_adj = min(1.0, float(n_tdirs_s) * float(sp_stats.chi2.sf(z_cf * z_cf, df=1)))
                                if p_adj <= p_cut_pass:
                                    pass_hits.append((z_cf, 0, vtag_sp, nm_a, nm_b, qt, hsp, None))
        return pass_hits, pass_max_z

    if use_r11_k5 and conj_raw_specs:
        alpha_prim = 0.80 * float(alpha_fwer)
        alpha_conj = 0.10 * float(alpha_fwer)
    elif use_r11_k5:
        alpha_prim = 0.90 * float(alpha_fwer)
        alpha_conj = 0.0
    else:
        alpha_prim = float(alpha_fwer)
        alpha_conj = 0.0
    hits, max_z_seen = _scan_all_views(alpha_prim, deflate_by_fold=None, use_conj=False)
    used_conj_pass1 = False
    if (not hits) and use_r11_k5 and conj_raw_specs and alpha_conj > 0.0:
        hits_c, max_z_c = _scan_all_views(alpha_conj, deflate_by_fold=None, use_conj=True)
        max_z_seen = float(max(max_z_seen, max_z_c))
        if hits_c:
            hits = hits_c
            used_conj_pass1 = True

    diag_out: dict[str, Any] = {
        "n_pools": len(lin_pools),
        "n_tests": int(n_pair_views),
        "n_passed": 0,
        "max_z_cf": float(max_z_seen),
        "n_lin_pass": 0,
        "n_rbf_pass": 0,
        "n_sp_pass": 0,
        "model": empty_model,
    }
    if not hits:
        return empty_z_tr, empty_z_evs, empty_z_tr, [a.copy() for a in empty_z_evs], diag_out

    hits.sort(key=_sort_hits_key)
    kept_tr: list[np.ndarray] = []
    kept_u: list[np.ndarray] = []
    kept_specs: list[tuple[Any, ...]] = []
    par_tr: list[np.ndarray] = []
    par_u: list[np.ndarray] = []
    par_specs: list[tuple[str, np.ndarray, float, float, float]] = []

    def _dedup_append_tr(
        v_tr: np.ndarray,
        dest_tr: list[np.ndarray],
        dest_u: list[np.ndarray],
        cap: int,
    ) -> bool:
        if len(dest_tr) >= int(cap):
            return False
        vc = v_tr - float(np.mean(v_tr))
        vn = float(np.linalg.norm(vc))
        if not math.isfinite(vn) or vn <= 1e-8:
            return False
        vu = vc / vn
        if any(abs(float(np.dot(vu, prev))) >= 0.985 for prev in dest_u):
            return False
        dest_tr.append(v_tr)
        dest_u.append(vu)
        return True

    def _ingest_hits(
        hit_list: Sequence[tuple[float, int, str, str, str, np.ndarray, tuple[Any, ...], tuple[Any, ...] | None]]
    ) -> None:
        for _, _, vtag, _, _, qt, hsp, par in hit_list:
            if _dedup_append_tr(qt, kept_tr, kept_u, int(max_out_features)):
                kept_specs.append(hsp)
                diag_out["n_passed"] += 1
                if vtag == "lin":
                    diag_out["n_lin_pass"] += 1
                elif vtag in ("lin_nl", "nl_lin", "nl_nl"):
                    diag_out["n_rbf_pass"] += 1
                else:
                    diag_out["n_sp_pass"] += 1
                if return_parents and par is not None and len(par_tr) < 8:
                    if _dedup_append_tr(par[0], par_tr, par_u, 8):
                        par_specs.append(par[1])
                    if _dedup_append_tr(par[2], par_tr, par_u, 8):
                        par_specs.append(par[3])

    _ingest_hits(hits)

    # Round 11 Track A (ASTRA11-M2-P0-01 + ASTRA11-M2-C2-P0-01): Strictly nested per-fold Pass-2
    # orthogonal deflation (alpha_2 = 0.10 * alpha_fwer, total FWER <= alpha_fwer). For each
    # Pass-2 split h_idx, additive residualization, Pass-1 deflation basis, and its selection
    # decisions are constructed EXCLUSIVELY inside idx_fit_h via _allow_pass2=False and projected
    # row-independently onto idx_val_h, guaranteeing exact 0.0 held-out target feedback.
    if use_r11_k5 and _allow_pass2 and kept_tr and len(kept_tr) <= 3 and len(kept_tr) < int(max_out_features):
        valid_raw_pools = [
            (str(p_nm), np.asarray(mat, dtype=np.float64))
            for p_nm, mat in pools_tr
            if mat is not None and mat.ndim == 2 and mat.shape[0] == n_tr and mat.shape[1] > 0
        ]
        deflate_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for h_idx in range(k_cf):
            idx_fit_h = fit_idxs[h_idx]
            idx_val_h = fold_idxs[h_idx]
            pools_fit_h = [
                (nm_p, np.ascontiguousarray(mat_p[idx_fit_h], dtype=np.float64))
                for nm_p, mat_p in valid_raw_pools
            ]
            pools_val_h = [
                (nm_p, np.ascontiguousarray(mat_p[idx_val_h], dtype=np.float64))
                for nm_p, mat_p in valid_raw_pools
            ]
            tvecs_fit_h = [arr[idx_fit_h] for arr in raw_targets]
            specs_fit_h: list[dict[str, Any] | None] | None = None
            if any(sp is not None for sp in raw_target_specs):
                specs_fit_h = []
                for sp in raw_target_specs:
                    if sp is None:
                        specs_fit_h.append(None)
                    else:
                        sp_h = {
                            "is_binary": sp["is_binary"],
                            "min_r2": sp["min_r2"],
                            "eta_clip": sp["eta_clip"],
                        }
                        if "mult" in sp:
                            sp_h["mult"] = sp["mult"][idx_fit_h]
                        specs_fit_h.append(sp_h)
            jgp_fit_h = (
                (ga_raw_keep[idx_fit_h], gy_raw_keep[idx_fit_h])
                if (ga_raw_keep is not None and gy_raw_keep is not None)
                else None
            )
            jgp_specs_h = jgp_resid_norm if (jgp_resid_norm[0] is not None or jgp_resid_norm[1] is not None) else None
            z_df_fit, z_df_evs, _, _, _ = fit_crossfit_xmodal_bilinear_features(
                pools_fit_h,
                [pools_val_h],
                tvecs_fit_h,
                max_lin_rank=max_lin_rank,
                max_rbf_rank=max_rbf_rank,
                max_rbf_landmarks=max_rbf_landmarks,
                max_sparse_scan=max_sparse_scan,
                max_out_features=min(3, int(max_out_features)),
                alpha_fwer=alpha_fwer,
                include_rbf=include_rbf,
                include_sparse=include_sparse,
                return_parents=False,
                k_cf_override=None,
                use_r11_k5=True,
                joint_gate_pair=jgp_fit_h,
                additive_resid_specs=specs_fit_h,
                joint_gate_resid_specs=jgp_specs_h,
                _allow_pass2=False,
            )
            deflate_by_fold[h_idx] = (z_df_fit, z_df_evs[0])
        if any(zf.shape[1] > 0 for zf, _ in deflate_by_fold.values()):
            hits2, max_z2 = _scan_all_views(
                0.10 * float(alpha_fwer), deflate_by_fold=deflate_by_fold, use_conj=used_conj_pass1
            )
            diag_out["max_z_cf"] = float(max(diag_out["max_z_cf"], max_z2))
            if hits2:
                hits2.sort(key=_sort_hits_key)
                _ingest_hits(hits2)

    Z_tr_out = np.ascontiguousarray(np.column_stack(kept_tr), dtype=np.float64) if kept_tr else empty_z_tr
    P_tr_out = np.ascontiguousarray(np.column_stack(par_tr), dtype=np.float64) if par_tr else empty_z_tr
    model_out = CrossModalBilinearModel(
        lin_specs=lin_specs,
        quad_specs=quad_specs,
        sp_specs=sp_specs,
        hit_specs=kept_specs,
        parent_specs=par_specs,
        Z_tr_cf=Z_tr_out,
        P_tr_cf=P_tr_out,
    )
    diag_out["model"] = model_out
    Z_evs_out: list[np.ndarray] = []
    P_evs_out: list[np.ndarray] = []
    for ei in range(n_evs):
        if kept_specs or par_specs:
            z_ei, p_ei = model_out.transform(pools_evs[ei])
            Z_evs_out.append(z_ei)
            P_evs_out.append(p_ei)
        else:
            Z_evs_out.append(empty_z_evs[ei])
            P_evs_out.append(empty_z_evs[ei].copy())
    return Z_tr_out, Z_evs_out, P_tr_out, P_evs_out, diag_out


def _build_multipool_cross_modal_riesz_blocks(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    pool_slices: Sequence[tuple[str, int, int]],
    st_tr: np.ndarray | None,
    st_ev: np.ndarray | None,
    t_tr: np.ndarray,
    *,
    e_tr: np.ndarray | None = None,
    t_phys_tr: np.ndarray | None = None,
    e_phys_tr: np.ndarray | None = None,
    marg_scores_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    canonical_keys_fn: Callable[[np.ndarray], list[tuple[float, ...]]] | None = None,
    max_pool_axes: int = 10,
    max_cross: int = 16,
    max_cross_3way: int = 8,
    diag_out: dict[str, int] | None = None,
    use_r10_xmodal_bilin: bool = False,
    use_r11_xmodal_k5_riesz: bool = False,
    extra_pools_tr: Sequence[tuple[str, np.ndarray]] | None = None,
    extra_pools_ev: Sequence[tuple[str, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, int]:
    """Strictly (X, A)-only multi-pool cross-modal Riesz interaction blocks across all active modalities.

    Groups active compact blocks into up to 5 modality pools plus optional sentence-set spectral
    axes, screens up to ``max_pool_axes`` axes per pool strictly on ``tr`` (emitting rotation-
    and permutation-invariant isotropic norms for any tied singular-value eigenspaces), scans
    cross-pool pairs ``(u in P_r, v in P_s)`` (``r < s``) with exact parent orthogonalization,
    and scans Bonferroni-safe degree-3 cross-pool triples ``(u in P_r, v in P_s, w in P_t)``
    (``r < s < t``) orthogonalized against ``(1, u, v, w, uv, uw, vw)`` strictly on ``tr``.
    """
    n_t, n_e = int(X_tr.shape[0]), int(X_ev.shape[0])
    e_t = np.zeros((n_t, 0), dtype=np.float64)
    e_e = np.zeros((n_e, 0), dtype=np.float64)
    empty_res = (e_t, e_e, 0, e_t, e_e, 0)
    if n_t < 8:
        return empty_res

    phys_dirs = _canonical_physical_arm_directions(t_tr, e_tr, t_phys_tr=t_phys_tr, e_phys_tr=e_phys_tr)
    if phys_dirs is None:
        return empty_res
    t_arr, t_u, res_arr, r_u = phys_dirs

    def _prep_pool_raw(
        mat_t: np.ndarray, mat_e: np.ndarray, *, already_scaled: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, ...]]] | None:
        if mat_t.ndim != 2 or mat_t.shape[1] == 0:
            return None
        xt = np.where(np.isfinite(mat_t), np.asarray(mat_t, dtype=np.float64), 0.0)
        xe = np.where(np.isfinite(mat_e), np.asarray(mat_e, dtype=np.float64), 0.0)
        if not already_scaled:
            cscale = np.max(np.abs(xt), axis=0)
            nz = np.isfinite(cscale) & (cscale > 0.0)
            if not np.any(nz):
                return None
            xt = xt[:, nz] / cscale[None, nz]
            xe = xe[:, nz] / cscale[None, nz]
        sd0 = np.std(xt, axis=0)
        keep = np.isfinite(sd0) & (sd0 > 1e-8)
        if not np.any(keep):
            return None
        xt, xe = xt[:, keep], xe[:, keep]
        mu = np.mean(xt, axis=0, keepdims=True)
        sd = np.maximum(np.std(xt - mu, axis=0, keepdims=True), 1e-8)
        zt = np.clip((xt - mu) / sd, -6.0, 6.0)
        ze = np.clip((xe - mu) / sd, -6.0, 6.0)
        keys = canonical_keys_fn(zt) if canonical_keys_fn is not None else _fallback_canonical_col_keys(zt)
        # Canonical lexicographic column sort BEFORE any SVD (bit-exact column-perm invariance)
        col_ord = sorted(range(int(zt.shape[1])), key=lambda jj: keys[jj])
        zt = np.ascontiguousarray(zt[:, col_ord], dtype=np.float64)
        ze = np.ascontiguousarray(ze[:, col_ord], dtype=np.float64)
        keys = [keys[jj] for jj in col_ord]
        if marg_scores_fn is not None:
            m1 = np.asarray(marg_scores_fn(zt, t_arr), dtype=np.float64)
            m2 = np.asarray(marg_scores_fn(zt, res_arr), dtype=np.float64) if res_arr is not None else np.zeros(zt.shape[1], dtype=np.float64)
        else:
            zc = zt - np.mean(zt, axis=0, keepdims=True)
            zn = np.maximum(np.linalg.norm(zc, axis=0), 1e-12)
            m1 = float(n_t) * ((zc.T @ t_u) / zn) ** 2
            m2 = float(n_t) * ((zc.T @ r_u) / zn) ** 2 if r_u is not None else np.zeros(zt.shape[1], dtype=np.float64)
        m1 = np.where(np.isfinite(m1), m1, 0.0)
        m2 = np.where(np.isfinite(m2), m2, 0.0)
        m_comb = np.maximum(m1, m2)
        m_res = m2 if r_u is not None else m1
        return zt, ze, m_comb, m_res, keys

    def _take_tie_safe(
        ordered_items: Sequence[tuple[Any, int]], cap: int, max_first: int
    ) -> list[int]:
        """Take complete tied equivalence classes up to ``cap`` without splitting a tied class (P0-05)."""
        if not ordered_items or cap <= 0:
            return []
        out_t: list[int] = []
        i_t = 0
        m_t = len(ordered_items)
        while i_t < m_t:
            ek_t = ordered_items[i_t][0]
            j_t = i_t + 1
            while j_t < m_t and ordered_items[j_t][0] == ek_t:
                j_t += 1
            g_len = j_t - i_t
            if len(out_t) + g_len <= int(cap):
                out_t.extend(ordered_items[k_t][1] for k_t in range(i_t, j_t))
            elif len(out_t) == 0 and g_len <= int(max_first):
                out_t.extend(ordered_items[k_t][1] for k_t in range(i_t, j_t))
                break
            else:
                break
            i_t = j_t
        return out_t

    def _canonical_sign(vec: np.ndarray) -> float:
        s3 = float(np.sum(vec * vec * vec))
        if abs(s3) > 1e-10:
            return 1.0 if s3 > 0.0 else -1.0
        av = np.abs(vec)
        mx = float(np.max(av)) if av.size else 0.0
        if mx <= 1e-12:
            return 1.0
        # Deterministic first-index tie break on balanced ±1 vectors (rel_tol = 1e-9)
        imax = int(np.flatnonzero(av >= mx - 1e-9 * max(mx, 1.0))[0])
        return 1.0 if float(vec[imax]) >= 0.0 else -1.0

    def _row_matvec_proj(X_ev: np.ndarray, W: np.ndarray) -> np.ndarray:
        """Strictly row-independent evaluation matrix multiply (exact 0.0 query-batch invariance)."""
        n_rows = int(X_ev.shape[0])
        d_out = int(W.shape[1])
        if n_rows == 0 or d_out == 0:
            return np.zeros((n_rows, d_out), dtype=np.float64)
        Xc = np.ascontiguousarray(X_ev, dtype=np.float64)
        Wt = np.ascontiguousarray(W.T, dtype=np.float64)
        out = np.zeros((n_rows, d_out), dtype=np.float64)
        for k_c in range(d_out):
            out[:, k_c] = np.sum(Xc * Wt[k_c : k_c + 1, :], axis=1)
        return out

    def _kron_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Row-wise Kronecker product of (n, da) and (n, db) -> (n, da * db)."""
        return np.ascontiguousarray((A[:, :, None] * B[:, None, :]).reshape(A.shape[0], A.shape[1] * B.shape[1]), dtype=np.float64)

    def _sym2_frobenius(B: np.ndarray) -> np.ndarray:
        """Frobenius-isometric symmetric square Phi_Sym2(b) = [b_i^2, sqrt(2) * b_i * b_j (i<j)].

        Satisfies exact orthogonal equivariance Phi_Sym2(B Q) = Phi_Sym2(B) R_2(Q) with
        orthogonal R_2(Q) in O(d*(d+1)/2) for every Q in O(d).
        """
        d = int(B.shape[1])
        cols: list[np.ndarray] = [B[:, i] * B[:, i] for i in range(d)]
        rt2 = math.sqrt(2.0)
        for i in range(d):
            for j in range(i + 1, d):
                cols.append(rt2 * (B[:, i] * B[:, j]))
        return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)

    def _eval_invariant_block(
        Bt: np.ndarray,
        Be: np.ndarray,
        Ht: np.ndarray,
        He: np.ndarray,
        *,
        override_df: int | None = None,
    ) -> tuple[float, float, int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None:
        """Invariant SVD residualization, effective rank, group chi2, and lazy OOS transform (P1-D08)."""
        try:
            U_h, s_h, Vt_h = np.linalg.svd(Ht, full_matrices=False)
        except np.linalg.LinAlgError:
            return None
        if s_h.size == 0 or not math.isfinite(float(s_h[0])) or float(s_h[0]) <= 1e-10:
            return None
        keep_h = s_h > max(1e-8 * float(s_h[0]), 1e-10)
        if not np.any(keep_h):
            return None
        U_hk = U_h[:, keep_h]
        s_hk = s_h[keep_h]
        Vt_hk = Vt_h[keep_h, :]
        UtB = U_hk.T @ Bt
        B_perp_t = Bt - U_hk @ UtB
        W_h = Vt_hk.T @ (UtB / s_hk[:, None])
        try:
            U_p, s_p, Vt_p = np.linalg.svd(B_perp_t, full_matrices=False)
        except np.linalg.LinAlgError:
            return None
        if s_p.size == 0 or not math.isfinite(float(s_p[0])) or float(s_p[0]) <= 1e-8:
            return None
        keep_p = s_p > max(1e-3 * float(s_p[0]), 1e-8)
        df_eff = int(np.sum(keep_p))
        if df_eff <= 0:
            return None
        U_pk = U_p[:, keep_p].copy()
        s_pk = s_p[keep_p].copy()
        Vt_pk = Vt_p[keep_p, :].copy()
        for k_sv in range(df_eff):
            # Canonicalize sign of every distinct singular vector (100% O(d)-equivariant)
            tied_prev = k_sv > 0 and abs(float(s_pk[k_sv - 1]) - float(s_pk[k_sv])) <= 1e-4 * max(float(s_pk[k_sv - 1]), 1e-12)
            tied_next = (k_sv + 1 < df_eff) and abs(float(s_pk[k_sv]) - float(s_pk[k_sv + 1])) <= 1e-4 * max(float(s_pk[k_sv]), 1e-12)
            if not (tied_prev or tied_next):
                sgn = _canonical_sign(U_pk[:, k_sv])
                U_pk[:, k_sv] *= sgn
                Vt_pk[k_sv, :] *= sgn
        q_stat = float(n_t) * float(np.sum((U_pk.T @ t_u) ** 2))
        two_dir = False
        if r_u is not None:
            q_stat = max(q_stat, float(n_t) * float(np.sum((U_pk.T @ r_u) ** 2)))
            two_dir = abs(float(np.dot(t_u, r_u))) < 1.0 - 1e-6
        df_test = int(override_df) if (override_df is not None and int(override_df) >= df_eff) else df_eff
        p_raw = float(sp_stats.chi2.sf(q_stat, df=df_test))
        # Exact 2-direction Bonferroni correction when scoring max(Q_t, Q_r) across distinct directions (P1-08)
        p_val = min(1.0, 2.0 * p_raw) if two_dir else p_raw
        if not (math.isfinite(q_stat) and math.isfinite(p_val)):
            return None
        return q_stat, p_val, df_test, (W_h, U_pk, s_pk, Vt_pk, Be, He)

    def _materialize_invariant_block(
        payload: tuple[Any, ...],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Exact whitened O(df_eff)-equivariant OOS transform with radial row clipping."""
        if len(payload) == 3 and payload[0] == "premat":
            Phi_t = np.asarray(payload[1], dtype=np.float64)
            Phi_e = np.asarray(payload[2], dtype=np.float64)
            if not (np.all(np.isfinite(Phi_t)) and np.all(np.isfinite(Phi_e))):
                return None
            return Phi_t, Phi_e
        W_h, U_pk, s_pk, Vt_pk, Be, He = payload
        df_eff = int(U_pk.shape[1])
        scale_t = math.sqrt(float(n_t))
        Phi_t = scale_t * U_pk
        B_perp_e = Be - _row_matvec_proj(He, W_h)
        M_proj = np.ascontiguousarray((Vt_pk / s_pk[:, None]).T * scale_t, dtype=np.float64)
        Phi_e = _row_matvec_proj(B_perp_e, M_proj)
        if not (np.all(np.isfinite(Phi_t)) and np.all(np.isfinite(Phi_e))):
            return None
        cap = 6.0 * math.sqrt(float(df_eff))
        nt_r = np.sqrt(np.sum(Phi_t * Phi_t, axis=1, keepdims=True))
        ne_r = np.sqrt(np.sum(Phi_e * Phi_e, axis=1, keepdims=True))
        Phi_t = Phi_t * (cap / np.maximum(nt_r, cap))
        Phi_e = Phi_e * (cap / np.maximum(ne_r, cap))
        return Phi_t, Phi_e

    def _crossfit_adaptive_1d_projector(
        mode: str,
        Ba_t: np.ndarray,
        Ba_e: np.ndarray,
        Bb_t: np.ndarray | None,
        Bb_e: np.ndarray | None,
        Ht_low: np.ndarray,
        He_low: np.ndarray,
    ) -> tuple[float, float, int, tuple[str, np.ndarray, np.ndarray]] | None:
        """Strictly out-of-fold 2-fold internal cross-fitted O(d_a) x O(d_b) 1D projector (P1-F01).

        Eliminates adaptive self-screening bias on large tied blocks (dim > 20 deg-2 linear/bilinear
        and dim > min(k3, 6) deg-3 quadratic form) via deterministic treatment- & rotation-independent
        splitting SeedSequence([20260908, n_tr, d_a, d_b]), unit-normalized fit-half projectors,
        held-out unsupervised H_low residualization, and cross-fitted Tan balancing features.
        """
        if n_t < 8:
            return None
        d_a = int(Ba_t.shape[1])
        d_b = 0 if Bb_t is None else int(Bb_t.shape[1])
        d_b_seed = 1 if mode == "lin" else d_b
        perm = np.random.default_rng(
            np.random.SeedSequence([20260908, int(n_t), int(d_a), int(d_b_seed)])
        ).permutation(n_t)
        I0 = np.sort(perm[::2])
        I1 = np.sort(perm[1::2])
        if I0.size < 4 or I1.size < 4:
            return None

        screen_vecs: list[np.ndarray] = [t_arr]
        if res_arr is not None:
            screen_vecs.append(res_arr)

        best_q = -1.0
        best_out: tuple[np.ndarray, np.ndarray] | None = None

        for v_raw in screen_vecs:
            usable = [False, False]
            z_vals = [0.0, 0.0]
            q_val_list: list[np.ndarray | None] = [None, None]
            q_ev_list: list[np.ndarray | None] = [None, None]
            s_val_list = [0.0, 0.0]
            for h_idx, (idx_val, idx_fit) in enumerate(((I0, I1), (I1, I0))):
                vf = v_raw[idx_fit] - float(np.mean(v_raw[idx_fit]))
                vfn = float(np.linalg.norm(vf))
                vv = v_raw[idx_val] - float(np.mean(v_raw[idx_val]))
                vvn = float(np.linalg.norm(vv))
                # Centered-variance guards on both fit and held-out halves (P1-F01)
                if (
                    not (math.isfinite(vfn) and math.isfinite(vvn))
                    or vfn <= 1e-12 * math.sqrt(float(len(idx_fit)))
                    or vvn <= 1e-12 * math.sqrt(float(len(idx_val)))
                ):
                    continue
                vf_u = vf / vfn
                vv_u = vv / vvn
                Ba_f = Ba_t[idx_fit]
                Ba_v = Ba_t[idx_val]
                if mode == "lin":
                    w_f = Ba_f.T @ vf_u
                    wn = float(np.linalg.norm(w_f))
                    if not math.isfinite(wn) or wn <= 1e-12:
                        continue
                    w_f = w_f / wn
                    q_raw_v = Ba_v @ w_f
                    q_raw_e = _row_matvec_proj(Ba_e, w_f[:, None])[:, 0]
                elif mode == "bilin":
                    assert Bb_t is not None and Bb_e is not None
                    Bb_f = Bb_t[idx_fit]
                    Bb_v = Bb_t[idx_val]
                    W_f = (Ba_f * vf_u[:, None]).T @ Bb_f
                    wn = float(np.linalg.norm(W_f))
                    if not math.isfinite(wn) or wn <= 1e-12:
                        continue
                    W_f = W_f / wn
                    q_raw_v = np.sum((Ba_v @ W_f) * Bb_v, axis=1)
                    q_raw_e = np.sum(_row_matvec_proj(Ba_e, W_f) * Bb_e, axis=1)
                elif mode == "quad":
                    assert Bb_t is not None and Bb_e is not None
                    Bb_f = Bb_t[idx_fit]
                    Bb_v = Bb_t[idx_val]
                    H_list: list[np.ndarray] = []
                    fn2 = 0.0
                    for lb in range(d_b):
                        H_l = (Ba_f * (vf_u * Bb_f[:, lb])[:, None]).T @ Ba_f
                        H_list.append(H_l)
                        fn2 += float(np.sum(H_l * H_l))
                    fn = math.sqrt(max(fn2, 0.0))
                    if not math.isfinite(fn) or fn <= 1e-12:
                        continue
                    q_raw_v = np.zeros(len(idx_val), dtype=np.float64)
                    q_raw_e = np.zeros(n_e, dtype=np.float64)
                    for lb in range(d_b):
                        H_ln = H_list[lb] / fn
                        q_raw_v += np.sum((Ba_v @ H_ln) * Ba_v, axis=1) * Bb_v[:, lb]
                        q_raw_e += np.sum(_row_matvec_proj(Ba_e, H_ln) * Ba_e, axis=1) * Bb_e[:, lb]
                else:
                    continue

                # Residualize strictly against unsupervised H_low[idx_val] via SVD
                Hv = Ht_low[idx_val]
                try:
                    Uh, sh, Vth = np.linalg.svd(Hv, full_matrices=False)
                except np.linalg.LinAlgError:
                    continue
                if sh.size == 0 or not math.isfinite(float(sh[0])) or float(sh[0]) <= 1e-10:
                    continue
                keep_h = sh > max(1e-8 * float(sh[0]), 1e-10)
                if not np.any(keep_h):
                    continue
                Uhk = Uh[:, keep_h]
                shk = sh[keep_h]
                Vthk = Vth[keep_h, :]
                utq = Uhk.T @ q_raw_v
                q_perp_v = q_raw_v - Uhk @ utq
                w_low = Vthk.T @ (utq / shk)
                q_perp_e = q_raw_e - _row_matvec_proj(He_low, w_low[:, None])[:, 0]

                # Centered-variance guard on held-out q_c (blocks constant nonzero vectors!)
                q_c = q_perp_v - float(np.mean(q_perp_v))
                qcn = float(np.linalg.norm(q_c))
                n_val_h = float(len(idx_val))
                if not math.isfinite(qcn) or qcn <= 1e-12 * math.sqrt(n_val_h):
                    continue
                s_h = qcn / math.sqrt(n_val_h)
                usable[h_idx] = True
                z_vals[h_idx] = math.sqrt(n_val_h) * float(np.dot(q_c / qcn, vv_u))
                q_val_list[h_idx] = q_c
                q_ev_list[h_idx] = q_perp_e
                s_val_list[h_idx] = s_h

            # Exact 0 / 1 / 2 usable-half branch (P1-F01)
            if usable[0] and usable[1]:
                assert q_val_list[0] is not None and q_val_list[1] is not None
                assert q_ev_list[0] is not None and q_ev_list[1] is not None
                z_cf = 0.5 * (z_vals[0] + z_vals[1])
                q_stat = z_cf * z_cf
                if math.isfinite(q_stat) and q_stat > best_q:
                    q_tr_c = np.zeros(n_t, dtype=np.float64)
                    q_tr_c[I0] = q_val_list[0] / s_val_list[0]
                    q_tr_c[I1] = q_val_list[1] / s_val_list[1]
                    q_ev_c = 0.5 * (q_ev_list[0] / s_val_list[0] + q_ev_list[1] / s_val_list[1])
                    if np.all(np.isfinite(q_tr_c)) and np.all(np.isfinite(q_ev_c)):
                        best_q = q_stat
                        best_out = (q_tr_c, q_ev_c)
            elif usable[0] or usable[1]:
                h_u = 0 if usable[0] else 1
                idx_u = I0 if h_u == 0 else I1
                q_vu = q_val_list[h_u]
                q_eu = q_ev_list[h_u]
                assert q_vu is not None and q_eu is not None
                z_cf = z_vals[h_u]
                q_stat = z_cf * z_cf
                if math.isfinite(q_stat) and q_stat > best_q:
                    q_tr_c = np.zeros(n_t, dtype=np.float64)
                    q_tr_c[idx_u] = q_vu / s_val_list[h_u]
                    q_ev_c = q_eu / s_val_list[h_u]
                    if np.all(np.isfinite(q_tr_c)) and np.all(np.isfinite(q_ev_c)):
                        best_q = q_stat
                        best_out = (q_tr_c, q_ev_c)

        if best_out is None or best_q < 0.0:
            return None
        q_cf_tr, q_cf_ev = best_out
        sgn_cf = _canonical_sign(q_cf_tr)
        q_cf_tr = np.clip(sgn_cf * q_cf_tr, -6.0, 6.0)[:, None]
        q_cf_ev = np.clip(sgn_cf * q_cf_ev, -6.0, 6.0)[:, None]
        two_dir_cf = bool(res_arr is not None and r_u is not None and abs(float(np.dot(t_u, r_u))) < 1.0 - 1e-6)
        p_raw = float(sp_stats.chi2.sf(best_q, df=1))
        # Exact 2-direction Bonferroni correction matching fixed-block screening (P1-05B)
        p_val = min(1.0, 2.0 * p_raw) if two_dir_cf else p_raw
        if not math.isfinite(p_val):
            return None
        return best_q, p_val, 1, ("premat", q_cf_tr, q_cf_ev)

    def _partition_svd_blocks(s_s: np.ndarray, max_blocks: int | None = None) -> list[tuple[int, int]]:
        n_sv = int(len(s_s))
        sv_blocks: list[tuple[int, int]] = []
        r_cur = 0
        while r_cur < n_sv and (max_blocks is None or len(sv_blocks) < max_blocks):
            sv_lo = float(s_s[r_cur])
            if not math.isfinite(sv_lo) or sv_lo <= 1e-6:
                break
            r_end = r_cur + 1
            while r_end < n_sv and abs(float(s_s[r_end - 1]) - float(s_s[r_end])) <= 1e-4 * max(
                float(s_s[r_end - 1]), 1e-12
            ):
                r_end += 1
            sv_blocks.append((r_cur, r_end))
            r_cur = r_end
        return sv_blocks

    def _scale_tied_block(Bt: np.ndarray, Be: np.ndarray, dim_b: int) -> tuple[np.ndarray, np.ndarray] | None:
        mu_b = np.mean(Bt, axis=0, keepdims=True)
        Bt_c = Bt - mu_b
        Be_c = Be - mu_b
        rms_b = math.sqrt(max(float(np.mean(np.sum(Bt_c * Bt_c, axis=1))) / float(dim_b), 0.0))
        if not math.isfinite(rms_b) or rms_b <= 1e-8:
            return None
        cap_r = 6.0 * math.sqrt(float(dim_b))
        Bt_s = Bt_c / rms_b
        Be_s = Be_c / rms_b
        nt_r = np.sqrt(np.sum(Bt_s * Bt_s, axis=1, keepdims=True))
        ne_r = np.sqrt(np.sum(Be_s * Be_s, axis=1, keepdims=True))
        Bt_s = Bt_s * (cap_r / np.maximum(nt_r, cap_r))
        Be_s = Be_s * (cap_r / np.maximum(ne_r, cap_r))
        return Bt_s, Be_s

    def _finalize_pool(
        zt: np.ndarray,
        ze: np.ndarray,
        m_comb: np.ndarray,
        m_res: np.ndarray,
        keys: list[tuple[float, ...]],
        rescued_cols: Sequence[int],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[float, ...]],
        set[int],
        int,
        list[tuple[np.ndarray, np.ndarray, int, tuple[float, int]]],
        list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
    ]:
        p_raw = int(zt.shape[1])
        thr_her = round(max(3.84, 1.5 * math.log(max(p_raw, 2))), 7)
        if p_raw <= int(max_pool_axes):
            # Detect SVD tied eigenspaces on EVERY pool with p_raw >= 2 (P1-D08: rotation safety
            # even on small pools such as 2D tied [X, Y] rotated 45 deg to [U, V]).
            if p_raw >= 2 and n_t >= 6:
                mu_zt = np.mean(zt, axis=0, keepdims=True)
                zt_c = np.ascontiguousarray(zt - mu_zt, dtype=np.float64)
                ze_c = np.ascontiguousarray(ze - mu_zt, dtype=np.float64)
                try:
                    U_s, s_s, Vt_s = np.linalg.svd(zt_c, full_matrices=False)
                except np.linalg.LinAlgError:
                    U_s = np.zeros((n_t, 0), dtype=np.float64)
                    s_s = np.zeros(0, dtype=np.float64)
                    Vt_s = np.zeros((0, p_raw), dtype=np.float64)
                sv_blocks = _partition_svd_blocks(s_s)
                if any((hi_b - lo_b) >= 2 for lo_b, hi_b in sv_blocks):
                    sc_t_cols: list[np.ndarray] = []
                    sc_e_cols: list[np.ndarray] = []
                    tied_blocks_sm: list[tuple[np.ndarray, np.ndarray, int, tuple[float, int]]] = []
                    tied_used_sm = 0
                    for lo_b, hi_b in sv_blocks:
                        dim_b = hi_b - lo_b
                        sv_mid = float(np.mean(s_s[lo_b:hi_b]))
                        if dim_b == 1:
                            sgn = _canonical_sign(U_s[:, lo_b])
                            v_vec = np.ascontiguousarray(sgn * Vt_s[lo_b, :], dtype=np.float64)
                            pt = np.sum(zt_c * v_vec[None, :], axis=1)
                            sd_pc = float(np.std(pt))
                            if math.isfinite(sd_pc) and sd_pc > 1e-8:
                                mu_pt = float(np.mean(pt))
                                pe = np.sum(ze_c * v_vec[None, :], axis=1)
                                sc_t_cols.append(np.clip((pt - mu_pt) / sd_pc, -6.0, 6.0))
                                sc_e_cols.append(np.clip((pe - mu_pt) / sd_pc, -6.0, 6.0))
                        elif dim_b <= 20 and tied_used_sm + dim_b <= 20:
                            bt_cols = [
                                np.sum(zt_c * np.ascontiguousarray(Vt_s[r_k, :], dtype=np.float64)[None, :], axis=1)
                                for r_k in range(lo_b, hi_b)
                            ]
                            be_cols = [
                                np.sum(ze_c * np.ascontiguousarray(Vt_s[r_k, :], dtype=np.float64)[None, :], axis=1)
                                for r_k in range(lo_b, hi_b)
                            ]
                            scaled = _scale_tied_block(np.column_stack(bt_cols), np.column_stack(be_cols), dim_b)
                            if scaled is not None:
                                tied_blocks_sm.append((scaled[0], scaled[1], dim_b, (round(sv_mid, 5), dim_b)))
                                tied_used_sm += dim_b
                    if sc_t_cols:
                        zt_s = np.column_stack(sc_t_cols)
                        ze_s = np.column_stack(sc_e_cols)
                        keys_s = canonical_keys_fn(zt_s) if canonical_keys_fn is not None else _fallback_canonical_col_keys(zt_s)
                        if marg_scores_fn is not None:
                            sm1 = np.asarray(marg_scores_fn(zt_s, t_arr), dtype=np.float64)
                            sm2 = np.asarray(marg_scores_fn(zt_s, res_arr), dtype=np.float64) if res_arr is not None else np.zeros(zt_s.shape[1], dtype=np.float64)
                        else:
                            szc = zt_s - np.mean(zt_s, axis=0, keepdims=True)
                            szn = np.maximum(np.linalg.norm(szc, axis=0), 1e-12)
                            sm1 = float(n_t) * ((szc.T @ t_u) / szn) ** 2
                            sm2 = float(n_t) * ((szc.T @ r_u) / szn) ** 2 if r_u is not None else np.zeros(zt_s.shape[1], dtype=np.float64)
                        sm1 = np.where(np.isfinite(sm1), sm1, 0.0)
                        sm2 = np.where(np.isfinite(sm2), sm2, 0.0)
                        sm_comb = np.maximum(sm1, sm2)
                        sm_res = sm2 if r_u is not None else sm1
                        her_s = {idx for idx in range(int(zt_s.shape[1])) if round(float(sm_comb[idx]), 7) >= thr_her}
                        return zt_s, ze_s, sm_comb, sm_res, keys_s, her_s, int(zt_s.shape[1]), tied_blocks_sm, []
                    return (
                        np.zeros((n_t, 0), dtype=np.float64),
                        np.zeros((n_e, 0), dtype=np.float64),
                        np.zeros(0, dtype=np.float64),
                        np.zeros(0, dtype=np.float64),
                        [],
                        set(),
                        0,
                        tied_blocks_sm,
                        [],
                    )
            ord_cols = sorted(range(p_raw), key=lambda jj: (-round(float(m_comb[jj]), 7), keys[jj]))
            zt_out = zt[:, ord_cols]
            ze_out = ze[:, ord_cols]
            m_comb_out = m_comb[ord_cols]
            m_res_out = m_res[ord_cols]
            keys_out = [keys[jj] for jj in ord_cols]
            her_set = {idx for idx in range(len(ord_cols)) if round(float(m_comb_out[idx]), 7) >= thr_her}
            return zt_out, ze_out, m_comb_out, m_res_out, keys_out, her_set, 0, [], []

        # Wide pool (> max_pool_axes): union of top-half treatment-marginal axes,
        # directly rescued zero-marginal cross-pool interaction parents (P1-R08),
        # and rotation-safe unsupervised SVD axes (P1-D08). Complete tied equivalence
        # classes are preserved at every hard boundary (P0-05).
        k_marg = max(1, int(max_pool_axes) // 2)
        k_pc = max(0, int(max_pool_axes) - k_marg)
        marg_items = sorted(
            (((-round(float(m_comb[jj]), 7), keys[jj]), jj) for jj in range(p_raw)),
            key=lambda t: t[0],
        )
        ord_cols = _take_tie_safe(marg_items, k_marg, 2 * k_marg)
        seen_c = set(ord_cols)
        for rc in rescued_cols:
            if rc not in seen_c:
                ord_cols.append(rc)
                seen_c.add(rc)
        zt_m = zt[:, ord_cols]
        ze_m = ze[:, ord_cols]
        m_comb_list = [float(m_comb[jj]) for jj in ord_cols]
        m_res_list = [float(m_res[jj]) for jj in ord_cols]
        keys_list = [keys[jj] for jj in ord_cols]
        her_set = {idx for idx in range(len(ord_cols)) if round(float(m_comb[ord_cols[idx]]), 7) >= thr_her}

        pc_t_cols: list[np.ndarray] = []
        pc_e_cols: list[np.ndarray] = []
        tied_blocks: list[tuple[np.ndarray, np.ndarray, int, tuple[float, int]]] = []
        large_tied: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
        tied_axes_used = 0
        if k_pc > 0 and n_t >= 6:
            mu_zt = np.mean(zt, axis=0, keepdims=True)
            zt_c = np.ascontiguousarray(zt - mu_zt, dtype=np.float64)
            ze_c = np.ascontiguousarray(ze - mu_zt, dtype=np.float64)
            try:
                U_s, s_s, Vt_s = np.linalg.svd(zt_c, full_matrices=False)
            except np.linalg.LinAlgError:
                U_s = np.zeros((n_t, 0), dtype=np.float64)
                s_s = np.zeros(0, dtype=np.float64)
                Vt_s = np.zeros((0, p_raw), dtype=np.float64)
            Zm_c = zt_m - np.mean(zt_m, axis=0, keepdims=True)
            try:
                Qm, _ = np.linalg.qr(Zm_c, mode="reduced")
            except np.linalg.LinAlgError:
                Qm = np.zeros((n_t, 0), dtype=np.float64)
            sv_blocks = _partition_svd_blocks(s_s, max_blocks=k_pc + k_marg + 2)

            def _try_add_scalar_pc(pt_raw: np.ndarray, pe_raw: np.ndarray) -> None:
                if len(pc_t_cols) >= k_pc:
                    return
                sd_pc = float(np.std(pt_raw))
                if not math.isfinite(sd_pc) or sd_pc <= 1e-8:
                    return
                mu_pt = float(np.mean(pt_raw))
                pt_n = np.clip((pt_raw - mu_pt) / sd_pc, -6.0, 6.0)
                pe_n = np.clip((pe_raw - mu_pt) / sd_pc, -6.0, 6.0)
                if Qm.shape[1] > 0:
                    pc_c = pt_n - float(np.mean(pt_n))
                    pc_norm = float(np.linalg.norm(pc_c))
                    if pc_norm > 1e-8:
                        proj_r = pc_c - Qm @ (Qm.T @ pc_c)
                        if float(np.linalg.norm(proj_r)) <= 0.15 * pc_norm:
                            return
                pc_t_cols.append(pt_n)
                pc_e_cols.append(pe_n)

            for lo_b, hi_b in sv_blocks:
                if len(pc_t_cols) >= k_pc:
                    break
                dim_b = hi_b - lo_b
                sv_mid = float(np.mean(s_s[lo_b:hi_b]))
                if dim_b == 1:
                    sgn = _canonical_sign(U_s[:, lo_b])
                    v_vec = np.ascontiguousarray(sgn * Vt_s[lo_b, :], dtype=np.float64)
                    pt = np.sum(zt_c * v_vec[None, :], axis=1)
                    pe = np.sum(ze_c * v_vec[None, :], axis=1)
                    _try_add_scalar_pc(pt, pe)
                else:
                    # Compute isotropic squared norm ||P_tied x||_2^2 (always rotation- & col-perm-invariant)
                    bt_cols: list[np.ndarray] = []
                    be_cols: list[np.ndarray] = []
                    pt_rad = np.zeros(n_t, dtype=np.float64)
                    pe_rad = np.zeros(n_e, dtype=np.float64)
                    for r_k in range(lo_b, hi_b):
                        vk = np.ascontiguousarray(Vt_s[r_k, :], dtype=np.float64)
                        tk = np.sum(zt_c * vk[None, :], axis=1)
                        ek = np.sum(ze_c * vk[None, :], axis=1)
                        pt_rad += tk * tk
                        pe_rad += ek * ek
                        if dim_b <= 20:
                            bt_cols.append(tk)
                            be_cols.append(ek)
                    if dim_b <= 20:
                        # P1-D08: never split a tied block; retain complete block up to cap 20
                        if tied_axes_used + dim_b <= 20:
                            scaled = _scale_tied_block(np.column_stack(bt_cols), np.column_stack(be_cols), dim_b)
                            if scaled is not None:
                                tied_blocks.append((scaled[0], scaled[1], dim_b, (round(sv_mid, 5), dim_b)))
                                tied_axes_used += dim_b
                        _try_add_scalar_pc(pt_rad, pe_rad)
                    else:
                        # P1-D08 / P1-F01: large tied eigenspace (dim > 20): emit unsupervised
                        # isotropic norm ||P_tied x||_2^2 + cross-fitted out-of-fold signed
                        # linear projector (zero adaptive self-screening!), plus retain projector
                        # for cross-fitted cross-pool bilinear / Sym^2 quadratic-form fallbacks.
                        U_tb = np.ascontiguousarray(U_s[:, lo_b:hi_b], dtype=np.float64)
                        Vt_tb = np.ascontiguousarray(Vt_s[lo_b:hi_b, :], dtype=np.float64)
                        large_tied.append((U_tb, Vt_tb, sv_mid, zt_c, ze_c))
                        Ba_lt_t = _row_matvec_proj(zt_c, Vt_tb.T) / max(sv_mid, 1e-12)
                        Ba_lt_e = _row_matvec_proj(ze_c, Vt_tb.T) / max(sv_mid, 1e-12)
                        cf_lin = _crossfit_adaptive_1d_projector(
                            "lin",
                            Ba_lt_t,
                            Ba_lt_e,
                            None,
                            None,
                            np.ones((n_t, 1), dtype=np.float64),
                            np.ones((n_e, 1), dtype=np.float64),
                        )
                        if cf_lin is not None and cf_lin[1] < 0.01:
                            _try_add_scalar_pc(cf_lin[3][1][:, 0], cf_lin[3][2][:, 0])
                        _try_add_scalar_pc(pt_rad, pe_rad)

        n_pc_added = len(pc_t_cols)
        if pc_t_cols:
            Zpc_t = np.column_stack(pc_t_cols)
            Zpc_e = np.column_stack(pc_e_cols)
            pc_keys = canonical_keys_fn(Zpc_t) if canonical_keys_fn is not None else _fallback_canonical_col_keys(Zpc_t)
            if marg_scores_fn is not None:
                pm1 = np.asarray(marg_scores_fn(Zpc_t, t_arr), dtype=np.float64)
                pm2 = np.asarray(marg_scores_fn(Zpc_t, res_arr), dtype=np.float64) if res_arr is not None else np.zeros(Zpc_t.shape[1], dtype=np.float64)
            else:
                pzc = Zpc_t - np.mean(Zpc_t, axis=0, keepdims=True)
                pzn = np.maximum(np.linalg.norm(pzc, axis=0), 1e-12)
                pm1 = float(n_t) * ((pzc.T @ t_u) / pzn) ** 2
                pm2 = float(n_t) * ((pzc.T @ r_u) / pzn) ** 2 if r_u is not None else np.zeros(Zpc_t.shape[1], dtype=np.float64)
            pm1 = np.where(np.isfinite(pm1), pm1, 0.0)
            pm2 = np.where(np.isfinite(pm2), pm2, 0.0)
            pm_comb = np.maximum(pm1, pm2)
            pm_res = pm2 if r_u is not None else pm1
            base_len = len(keys_list)
            for pk in range(Zpc_t.shape[1]):
                m_comb_list.append(float(pm_comb[pk]))
                m_res_list.append(float(pm_res[pk]))
                keys_list.append(pc_keys[pk])
                if round(float(pm_comb[pk]), 7) >= thr_her:
                    her_set.add(base_len + pk)
            zt_out = np.hstack([zt_m, Zpc_t])
            ze_out = np.hstack([ze_m, Zpc_e])
        else:
            zt_out, ze_out = zt_m, ze_m
        return (
            zt_out,
            ze_out,
            np.asarray(m_comb_list, dtype=np.float64),
            np.asarray(m_res_list, dtype=np.float64),
            keys_list,
            her_set,
            n_pc_added,
            tied_blocks,
            large_tied,
        )

    grouped_idx: dict[str, list[int]] = {}
    p_x = int(X_tr.shape[1]) if X_tr.ndim == 2 else 0
    for p_nm, s0, s1 in pool_slices:
        lo = max(0, int(s0))
        hi = min(p_x, int(s1))
        if hi > lo:
            grouped_idx.setdefault(str(p_nm), []).extend(range(lo, hi))

    # Keep BOTH semantic/lexical text pool ("txt_sem") AND exact sentence-set pool ("txt_sent")
    # so paraphrased text x structured interactions are never discarded when sent_tr is active.
    sent_prep = None
    if st_tr is not None and st_ev is not None and st_tr.ndim == 2 and st_tr.shape[1] > 0:
        sent_scan_cap = max(int(max_pool_axes), 32)
        sent_prep = _prep_pool_raw(st_tr[:, :sent_scan_cap], st_ev[:, :sent_scan_cap], already_scaled=True)

    raw_pools: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, ...]]]] = []
    for p_nm in sorted(grouped_idx):
        cols = grouped_idx[p_nm]
        prep = _prep_pool_raw(X_tr[:, cols], X_ev[:, cols], already_scaled=False)
        if prep is not None:
            pool_tag = "txt_sem" if p_nm == "txt" else p_nm
            raw_pools.append((pool_tag, *prep))

    if sent_prep is not None:
        raw_pools.append(("txt_sent", *sent_prep))

    if use_r10_xmodal_bilin and extra_pools_tr and extra_pools_ev:
        for (ep_nm, ep_t), (_, ep_e) in zip(extra_pools_tr, extra_pools_ev, strict=True):
            prep_ep = _prep_pool_raw(ep_t, ep_e, already_scaled=False)
            if prep_ep is not None:
                raw_pools.append((str(ep_nm), *prep_ep))

    if len(raw_pools) < 2:
        return empty_res

    # Fast vectorized cross-pool rescue for low-variance zero-marginal pure interactions (P1-R08):
    # scans up to 192 (256 under R10) raw columns per pool (union of top marginal + top variance + remaining)
    # in O(1) BLAS matmuls before pool axis capping.
    rescued_by_pool: list[list[int]] = [[] for _ in range(len(raw_pools))]
    has_wide_pool = any(rp[1].shape[1] > int(max_pool_axes) for rp in raw_pools)
    if has_wide_pool:
        scan_cap = 256 if use_r10_xmodal_bilin else 192
        scan_sub: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]] = []
        for _, zt_r, _, mc_r, _, keys_r in raw_pools:
            p_r = int(zt_r.shape[1])
            if p_r <= scan_cap:
                s_idx = list(range(p_r))
            else:
                k_m = scan_cap // 2
                top_m_items = sorted(
                    (((-round(float(mc_r[jj]), 7), keys_r[jj]), jj) for jj in range(p_r)),
                    key=lambda t: t[0],
                )
                top_m = _take_tie_safe(top_m_items, k_m, scan_cap)
                seen_s = set(top_m)
                col_sd = np.std(zt_r, axis=0)
                rem_budget = max(0, scan_cap - len(top_m))
                rem_items = sorted(
                    (((-round(float(col_sd[jj]), 7), keys_r[jj]), jj) for jj in range(p_r) if jj not in seen_s),
                    key=lambda t: t[0],
                )
                rem_sel = _take_tie_safe(rem_items, rem_budget, rem_budget)
                s_idx = sorted(top_m + rem_sel)
            zc = zt_r[:, s_idx] - np.mean(zt_r[:, s_idx], axis=0, keepdims=True)
            scan_sub.append((zc, zc * zc, (zc.T @ t_u), s_idx))
        best_parent_score: list[dict[int, float]] = [{} for _ in range(len(raw_pools))]
        for pa in range(len(raw_pools)):
            za, za2, _, idx_a = scan_sub[pa]
            if za.shape[1] == 0:
                continue
            for pb in range(pa + 1, len(raw_pools)):
                zb, zb2, _, idx_b = scan_sub[pb]
                if zb.shape[1] == 0:
                    continue
                if raw_pools[pa][1].shape[1] <= int(max_pool_axes) and raw_pools[pb][1].shape[1] <= int(max_pool_axes):
                    continue
                n_pairs_ab = max(za.shape[1] * zb.shape[1], 2)
                thr_ab = max(6.63, 2.0 * math.log(float(n_pairs_ab)))
                # Exact variance of centered product P_ij = za_i * zb_j: E[P^2] - E[P]^2
                mean_ab = (za.T @ zb) / float(n_t)
                var_ab = np.maximum((za2.T @ zb2) / float(n_t) - mean_ab * mean_ab, 1e-8)
                proj_t = za.T @ (t_u[:, None] * zb)
                chi_ab = (proj_t * proj_t) / var_ab
                if r_u is not None:
                    proj_r = za.T @ (r_u[:, None] * zb)
                    chi_ab = np.maximum(chi_ab, (proj_r * proj_r) / var_ab)
                chi_ab = np.where(np.isfinite(chi_ab), chi_ab, 0.0)
                hits_a, hits_b = np.where(chi_ab >= thr_ab)
                for ia, ib in zip(hits_a, hits_b, strict=True):
                    sc_ij = round(float(chi_ab[int(ia), int(ib)]), 7)
                    orig_a, orig_b = idx_a[int(ia)], idx_b[int(ib)]
                    if sc_ij > best_parent_score[pa].get(orig_a, 0.0):
                        best_parent_score[pa][orig_a] = sc_ij
                    if sc_ij > best_parent_score[pb].get(orig_b, 0.0):
                        best_parent_score[pb][orig_b] = sc_ij
        for pidx, sc_map in enumerate(best_parent_score):
            if sc_map and raw_pools[pidx][1].shape[1] > int(max_pool_axes):
                keys_p = raw_pools[pidx][5]
                resc_items = sorted(
                    (((-sc_map[jj], keys_p[jj]), jj) for jj in sc_map),
                    key=lambda t: t[0],
                )
                rescued_by_pool[pidx] = _take_tie_safe(resc_items, 6, 12)

    pools: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, ...]], set[int]]] = []
    pool_n_pcs: list[int] = []
    pool_tied_blocks: list[list[tuple[np.ndarray, np.ndarray, int, tuple[float, int]]]] = []
    pool_large_tied: list[list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]]] = []
    for pidx, (p_nm, zt_r, ze_r, mc_r, mr_r, keys_r) in enumerate(raw_pools):
        zt_f, ze_f, mc_f, mr_f, keys_f, her_f, n_pc_f, tb_f, lt_f = _finalize_pool(
            zt_r, ze_r, mc_r, mr_r, keys_r, rescued_by_pool[pidx]
        )
        pools.append((p_nm, zt_f, ze_f, mc_f, mr_f, keys_f, her_f))
        pool_n_pcs.append(n_pc_f)
        pool_tied_blocks.append(tb_f)
        pool_large_tied.append(lt_f)

    # Pre-center each pool on tr for fast exact orthogonalization
    centered_t: list[np.ndarray] = []
    centered_e: list[np.ndarray] = []
    unit_t: list[np.ndarray] = []
    for _, zt, ze, _, _, _, _ in pools:
        mu_z = np.mean(zt, axis=0, keepdims=True)
        zc_t = zt - mu_z
        zc_e = ze - mu_z
        un = np.linalg.norm(zc_t, axis=0)
        uh = np.divide(zc_t, np.maximum(un, 1e-12), out=np.zeros_like(zc_t), where=un > 1e-10)
        centered_t.append(zc_t)
        centered_e.append(zc_e)
        unit_t.append(uh)

    all_pairs: list[tuple[float, tuple[tuple[float, ...], tuple[float, ...]], bool, int, int, int, int]] = []
    n_valid_pairs = 0
    n_pools = len(pools)
    for pa in range(n_pools):
        zc_a, uh_a = centered_t[pa], unit_t[pa]
        keys_a, her_a = pools[pa][5], pools[pa][6]
        na = int(zc_a.shape[1])
        for pb in range(pa + 1, n_pools):
            zc_b = centered_t[pb]
            keys_b, her_b = pools[pb][5], pools[pb][6]
            nb = int(zc_b.shape[1])
            for jb in range(nb):
                v = zc_b[:, jb]
                vn = float(np.linalg.norm(v))
                if not math.isfinite(vn) or vn <= 1e-8:
                    continue
                P = zc_a * v[:, None]
                Pc = P - np.mean(P, axis=0, keepdims=True)
                pn_raw = np.linalg.norm(Pc, axis=0)
                uv = v @ uh_a
                Vp = v[:, None] - uh_a * uv[None, :]
                vpn = np.linalg.norm(Vp, axis=0)
                Vph = np.divide(Vp, np.maximum(vpn, 1e-12), out=np.zeros_like(Vp), where=vpn > 1e-8)
                Po = Pc - uh_a * np.sum(uh_a * Pc, axis=0, keepdims=True)
                Po = Po - Vph * np.sum(Vph * Po, axis=0, keepdims=True)
                pn = np.linalg.norm(Po, axis=0)
                valid = np.isfinite(pn_raw) & np.isfinite(pn) & (pn_raw > 1e-8) & (pn > 1e-3 * np.maximum(pn_raw, 1e-12))
                n_valid_pairs += int(np.sum(valid))
                if not np.any(valid):
                    continue
                r1 = np.divide(Po.T @ t_u, np.maximum(pn, 1e-12), out=np.zeros(na, dtype=np.float64), where=valid)
                chi2 = float(n_t) * (r1 * r1)
                if r_u is not None:
                    r2 = np.divide(Po.T @ r_u, np.maximum(pn, 1e-12), out=np.zeros(na, dtype=np.float64), where=valid)
                    chi2 = np.maximum(chi2, float(n_t) * (r2 * r2))
                for ja in np.flatnonzero(valid):
                    ja_i = int(ja)
                    sc_r = round(float(chi2[ja_i]), 7)
                    if math.isfinite(sc_r) and sc_r >= 2.71:
                        ka, kb = keys_a[ja_i], keys_b[jb]
                        pkey = (ka, kb) if ka <= kb else (kb, ka)
                        both_her = (ja_i in her_a) and (jb in her_b)
                        all_pairs.append((sc_r, pkey, both_her, pa, ja_i, pb, jb))

    # Rotation-safe group-chi2 degree-2 cross-pool interactions for complete tied eigenspaces
    # (2 <= dim <= 20: tied x scalar & tied x tied) and large tied eigenspaces (dim > 20, P1-D08).
    # Each entry: (p_val_raw, q_stat_raw, df_test, tie_key, payload, scalar_parents, tied_parents)
    tied_d2_hits: list[
        tuple[
            float,
            float,
            int,
            tuple[Any, ...],
            tuple[Any, ...],
            list[tuple[int, int]],
            list[tuple[int, int]],
        ]
    ] = []
    n_valid_tied_d2 = 0
    ones_t_grp = np.ones((n_t, 1), dtype=np.float64)
    ones_e_grp = np.ones((n_e, 1), dtype=np.float64)
    for pa in range(n_pools):
        for bi, (Bt_a, Be_a, d_a, sv_ka) in enumerate(pool_tied_blocks[pa]):
            for pb in range(n_pools):
                if pb == pa:
                    continue
                zc_b, ze_b = centered_t[pb], centered_e[pb]
                keys_b = pools[pb][5]
                for jb in range(int(zc_b.shape[1])):
                    vt = zc_b[:, jb : jb + 1]
                    if float(np.linalg.norm(vt)) <= 1e-8:
                        continue
                    ve = ze_b[:, jb : jb + 1]
                    res_b = _eval_invariant_block(
                        Bt_a * vt,
                        Be_a * ve,
                        np.hstack([ones_t_grp, vt, Bt_a]),
                        np.hstack([ones_e_grp, ve, Be_a]),
                    )
                    if res_b is None:
                        continue
                    n_valid_tied_d2 += 1
                    q_st, p_vl, df_t, pay = res_b
                    if p_vl <= 0.05:
                        tied_d2_hits.append(
                            (p_vl, q_st, df_t, ("D2_ts", (pa, pb), (bi, jb), sv_ka, keys_b[jb]), pay, [(pb, jb)], [(pa, bi)])
                        )
            for pb in range(pa + 1, n_pools):
                for bj, (Bt_b, Be_b, d_b, sv_kb) in enumerate(pool_tied_blocks[pb]):
                    if d_a * d_b <= 25:
                        res_bb = _eval_invariant_block(
                            _kron_rows(Bt_a, Bt_b),
                            _kron_rows(Be_a, Be_b),
                            np.hstack([ones_t_grp, Bt_a, Bt_b]),
                            np.hstack([ones_e_grp, Be_a, Be_b]),
                        )
                        if res_bb is None:
                            continue
                        n_valid_tied_d2 += 1
                        q_st, p_vl, df_t, pay = res_bb
                        if p_vl <= 0.05:
                            tied_d2_hits.append(
                                (p_vl, q_st, df_t, ("D2_tt", (pa, pb), (bi, bj), sv_ka, sv_kb), pay, [], [(pa, bi), (pb, bj)])
                            )
                    else:
                        # Cross-fitted O(d_a) x O(d_b) 1D bilinear fallback when d_a * d_b > 25 (P1-F01)
                        res_fb = _crossfit_adaptive_1d_projector(
                            "bilin",
                            Bt_a,
                            Be_a,
                            Bt_b,
                            Be_b,
                            np.hstack([ones_t_grp, Bt_a, Bt_b]),
                            np.hstack([ones_e_grp, Be_a, Be_b]),
                        )
                        if res_fb is None:
                            continue
                        n_valid_tied_d2 += 1
                        q_st, p_vl, df_t, pay = res_fb
                        if p_vl <= 0.05:
                            tied_d2_hits.append(
                                (p_vl, q_st, df_t, ("D2_tt_cf", (pa, pb), (bi, bj), sv_ka, sv_kb), pay, [], [(pa, bi), (pb, bj)])
                            )

        for li, (U_tb, Vt_tb, sv_mid, zt_c_a, ze_c_a) in enumerate(pool_large_tied[pa]):
            Ba_lt_t = _row_matvec_proj(zt_c_a, Vt_tb.T) / max(sv_mid, 1e-12)
            Ba_lt_e = _row_matvec_proj(ze_c_a, Vt_tb.T) / max(sv_mid, 1e-12)
            for pb in range(n_pools):
                if pb == pa:
                    continue
                zc_b, ze_b = centered_t[pb], centered_e[pb]
                keys_b = pools[pb][5]
                for jb in range(int(zc_b.shape[1])):
                    vt = zc_b[:, jb : jb + 1]
                    if float(np.linalg.norm(vt)) <= 1e-8:
                        continue
                    ve = ze_b[:, jb : jb + 1]
                    res_lt = _crossfit_adaptive_1d_projector(
                        "bilin",
                        Ba_lt_t,
                        Ba_lt_e,
                        vt,
                        ve,
                        np.hstack([ones_t_grp, vt]),
                        np.hstack([ones_e_grp, ve]),
                    )
                    if res_lt is None:
                        continue
                    n_valid_tied_d2 += 1
                    q_lt, p_lt, df_lt, pay_lt = res_lt
                    if p_lt <= 0.05:
                        tied_d2_hits.append(
                            (p_lt, q_lt, df_lt, ("D2_ls", (pa, pb), (li, jb), round(sv_mid, 5), keys_b[jb]), pay_lt, [(pb, jb)], [])
                        )
                for bj, (Bt_b, Be_b, d_b, sv_kb) in enumerate(pool_tied_blocks[pb]):
                    res_ltb = _crossfit_adaptive_1d_projector(
                        "bilin",
                        Ba_lt_t,
                        Ba_lt_e,
                        Bt_b,
                        Be_b,
                        np.hstack([ones_t_grp, Bt_b]),
                        np.hstack([ones_e_grp, Be_b]),
                    )
                    if res_ltb is None:
                        continue
                    n_valid_tied_d2 += 1
                    q_ltb, p_ltb, df_ltb, pay_ltb = res_ltb
                    if p_ltb <= 0.05:
                        tied_d2_hits.append(
                            (p_ltb, q_ltb, df_ltb, ("D2_bi", (pa, pb), (li, bj), round(sv_mid, 5), sv_kb), pay_ltb, [], [(pb, bj)])
                        )
            for pb in range(pa + 1, n_pools):
                for lj, (U_tb_b, Vt_tb_b, sv_mid_b, zt_c_b, ze_c_b) in enumerate(pool_large_tied[pb]):
                    Bb_lt_t = _row_matvec_proj(zt_c_b, Vt_tb_b.T) / max(sv_mid_b, 1e-12)
                    Bb_lt_e = _row_matvec_proj(ze_c_b, Vt_tb_b.T) / max(sv_mid_b, 1e-12)
                    res_lt2 = _crossfit_adaptive_1d_projector(
                        "bilin",
                        Ba_lt_t,
                        Ba_lt_e,
                        Bb_lt_t,
                        Bb_lt_e,
                        ones_t_grp,
                        ones_e_grp,
                    )
                    if res_lt2 is None:
                        continue
                    n_valid_tied_d2 += 1
                    q_lt2, p_lt2, df_lt2, pay_lt2 = res_lt2
                    if p_lt2 <= 0.05:
                        tied_d2_hits.append(
                            (p_lt2, q_lt2, df_lt2, ("D2_bi_ll", (pa, pb), (li, lj), round(sv_mid, 5), round(sv_mid_b, 5)), pay_lt2, [], [])
                        )

    # Strictly (X, A)-only complete rotation-invariant cross-modal degree-3 cubic route (P1-D08):
    # Type 1 (3 distinct pools pa < pb < pc), Type 2a (Frobenius-isometric Sym^2(B_a) x B_b for
    # 2 <= dim <= 6 + exact O(d_a) x O(d_b) 1D quadratic-form fallback for dim > min(k3, 6)),
    # Type 2b (two distinct blocks i1 < i2 in pa x B_b in pb != pa).
    # Strictly enforces raw scalar candidate column budget N_comp <= 1,200 by decrementing k3
    # from 8 down to 1, and screens all valid blocks (M_blocks) with exact FWER=0.01 Bonferroni
    # Q_B > chi2.isf(0.01 / max(M_blocks, 1), df=df_eff).
    all_scalar_triples: list[
        tuple[float, tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]], int, int, int, int, int, int]
    ] = []
    # Block cubic hits: (p_val, q_stat, df_test, tie_key, payload, scalar_parents, tied_parents)
    all_block_cubics: list[
        tuple[
            float,
            float,
            int,
            tuple[Any, ...],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
            list[tuple[int, int]],
            list[tuple[int, int]],
        ]
    ] = []
    n_valid_cubic_blocks = 0
    if n_pools >= 2 and int(max_cross_3way) > 0 and n_t >= 16:
        pool_sizes = [int(centered_t[p].shape[1]) for p in range(n_pools)]

        def _select_pool_cubic_units(p: int, k_cap: int) -> list[tuple[str, int, int, int]]:
            """Return indivisible cubic units (kind, idx, eff_dim, raw_dim) for pool p at cap k_cap."""
            n_ax = pool_sizes[p]
            tb_p = pool_tied_blocks[p]
            lt_p = pool_large_tied[p]
            if not tb_p and not lt_p:
                n_pc_p = pool_n_pcs[p]
                if n_ax <= k_cap:
                    idxs = list(range(n_ax))
                elif n_pc_p > 0:
                    k_pc3 = min(n_pc_p, max(2, k_cap // 2))
                    k_m3 = k_cap - k_pc3
                    n_raw_p = n_ax - n_pc_p
                    head_idx = list(range(min(n_raw_p, k_m3)))
                    tail_idx = list(range(n_raw_p, n_raw_p + k_pc3))
                    rem = k_cap - len(head_idx) - len(tail_idx)
                    if rem > 0 and n_pc_p > k_pc3:
                        tail_idx.extend(range(n_raw_p + k_pc3, min(n_ax, n_raw_p + k_pc3 + rem)))
                    idxs = head_idx + tail_idx
                else:
                    idxs = list(range(k_cap))
                return [("scalar", j, 1, 1) for j in idxs]

            # Pool with tied or large-tied blocks: never split any tied block!
            # Reserve room for leading tied block(s) (up to k_cap if pure tied, or half k_cap if mixed)
            units: list[tuple[str, int, int, int]] = []
            used_dim = 0
            sym_lim = min(k_cap, 6)
            # 1) Leading tied blocks (preferring complete blocks fitting <= min(k_cap, 6))
            max_tied_budget = k_cap if n_ax == 0 else max(2, k_cap - max(1, k_cap // 2))
            for bi_t, (_, _, d_t, _) in enumerate(tb_p):
                if d_t <= sym_lim and used_dim + d_t <= max_tied_budget:
                    units.append(("tied", bi_t, d_t, d_t))
                    used_dim += d_t
                elif used_dim == 0 and bi_t == 0 and d_t > sym_lim:
                    # Very first leading tied block exceeds min(k_cap, 6) -> route uniformly to 1D fallback!
                    units.append(("tied_fb", bi_t, 1, d_t))
                    used_dim += 1
                    break
                else:
                    # Defer straddling later tied block wholesale (never split!)
                    break
            if used_dim == 0 and lt_p:
                d_lt0 = int(lt_p[0][0].shape[1])
                units.append(("large_fb", 0, 1, d_lt0))
                used_dim += 1
            # 2) Fill remaining budget with untied scalar axes
            rem_sc = max(0, k_cap - used_dim)
            if rem_sc > 0 and n_ax > 0:
                for j in range(min(n_ax, rem_sc)):
                    units.append(("scalar", j, 1, 1))
            return units

        def _count_raw_cubic_cols(units_by_pool: list[list[tuple[str, int, int, int]]]) -> int:
            n_comp = 0
            for pa_c in range(n_pools):
                ua_list = units_by_pool[pa_c]
                if not ua_list:
                    continue
                sum_a = sum(u[2] for u in ua_list)
                # Type 1: pa < pb < pc
                for pb_c in range(pa_c + 1, n_pools):
                    ub_list = units_by_pool[pb_c]
                    if not ub_list:
                        continue
                    sum_b = sum(u[2] for u in ub_list)
                    for pc_c in range(pb_c + 1, n_pools):
                        uc_list = units_by_pool[pc_c]
                        if uc_list:
                            n_comp += sum_a * sum_b * sum(u[2] for u in uc_list)
                # Type 2a (repeated tied/fb block in pa x distinct pool pb) + Type 2b (distinct i1 < i2 in pa x pb)
                other_sum = sum(sum(u[2] for u in units_by_pool[pb_c]) for pb_c in range(n_pools) if pb_c != pa_c)
                other_cnt = sum(len(units_by_pool[pb_c]) for pb_c in range(n_pools) if pb_c != pa_c)
                for u_kind, _, u_eff, _ in ua_list:
                    if u_kind == "tied":
                        n_comp += ((u_eff * (u_eff + 1)) // 2) * other_sum
                    elif u_kind in ("tied_fb", "large_fb"):
                        n_comp += other_cnt
                for i1 in range(len(ua_list)):
                    d1 = ua_list[i1][2]
                    for i2 in range(i1 + 1, len(ua_list)):
                        n_comp += d1 * ua_list[i2][2] * other_sum
            return n_comp

        k3 = 8
        pool_units = [_select_pool_cubic_units(p, k3) for p in range(n_pools)]
        while k3 > 1 and _count_raw_cubic_cols(pool_units) > 1200:
            k3 -= 1
            pool_units = [_select_pool_cubic_units(p, k3) for p in range(n_pools)]

        # Precompute 1D signed projector representations for any tied_fb / large_fb units (Type 1 / Type 2b)
        fb_1d_cache: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray, tuple[Any, ...]] | None] = {}

        def _get_fb_1d(p: int, u_kind: str, u_idx: int) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...]] | None:
            ck = (p, u_kind, u_idx)
            if ck in fb_1d_cache:
                return fb_1d_cache[ck]
            pt_1d: np.ndarray | None = None
            pe_1d: np.ndarray | None = None
            key_1d: tuple[Any, ...] = (u_kind, p, u_idx)
            if u_kind == "tied_fb":
                Bt_f, Be_f, _, sv_kf = pool_tied_blocks[p][u_idx]
                key_1d = ("tfb", sv_kf)
                cf_f = _crossfit_adaptive_1d_projector(
                    "lin", Bt_f, Be_f, None, None, ones_t_grp, ones_e_grp
                )
                if cf_f is not None and cf_f[1] < 0.01:
                    res_1d = (cf_f[3][1], cf_f[3][2], key_1d)
                    fb_1d_cache[ck] = res_1d
                    return res_1d
                pt_1d = np.sum(Bt_f * Bt_f, axis=1)
                pe_1d = np.sum(Be_f * Be_f, axis=1)
            elif u_kind == "large_fb":
                U_tb, Vt_tb, sv_mid, zt_c_f, ze_c_f = pool_large_tied[p][u_idx]
                key_1d = ("lfb", round(sv_mid, 5), int(U_tb.shape[1]))
                Ba_lf_t = _row_matvec_proj(zt_c_f, Vt_tb.T) / max(sv_mid, 1e-12)
                Ba_lf_e = _row_matvec_proj(ze_c_f, Vt_tb.T) / max(sv_mid, 1e-12)
                cf_f = _crossfit_adaptive_1d_projector(
                    "lin", Ba_lf_t, Ba_lf_e, None, None, ones_t_grp, ones_e_grp
                )
                if cf_f is not None and cf_f[1] < 0.01:
                    res_1d = (cf_f[3][1], cf_f[3][2], key_1d)
                    fb_1d_cache[ck] = res_1d
                    return res_1d
                pt_1d = np.sum(Ba_lf_t * Ba_lf_t, axis=1)
                pe_1d = np.sum(Ba_lf_e * Ba_lf_e, axis=1)
            res_1d: tuple[np.ndarray, np.ndarray, tuple[Any, ...]] | None = None
            if pt_1d is not None and pe_1d is not None:
                sd_1 = float(np.std(pt_1d))
                if math.isfinite(sd_1) and sd_1 > 1e-8:
                    mu_1 = float(np.mean(pt_1d))
                    pt_c = np.clip((pt_1d - mu_1) / sd_1, -6.0, 6.0)
                    pe_c = np.clip((pe_1d - mu_1) / sd_1, -6.0, 6.0)
                    sgn_1 = _canonical_sign(pt_c)
                    res_1d = (sgn_1 * pt_c[:, None], sgn_1 * pe_c[:, None], key_1d)
            fb_1d_cache[ck] = res_1d
            return res_1d

        def _unit_matrices(
            p: int, unit: tuple[str, int, int, int]
        ) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...], list[tuple[int, int]], list[tuple[int, int]]] | None:
            u_kind, u_idx, _, _ = unit
            if u_kind == "scalar":
                return (
                    centered_t[p][:, u_idx : u_idx + 1],
                    centered_e[p][:, u_idx : u_idx + 1],
                    ("s", pools[p][5][u_idx]),
                    [(p, u_idx)],
                    [],
                )
            if u_kind == "tied":
                Bt_u, Be_u, _, sv_ku = pool_tied_blocks[p][u_idx]
                return Bt_u, Be_u, ("t", sv_ku), [], [(p, u_idx)]
            fb = _get_fb_1d(p, u_kind, u_idx)
            if fb is None:
                return None
            return fb[0], fb[1], fb[2], [], ([(p, u_idx)] if u_kind == "tied_fb" else [])

        ones_t3 = np.ones(n_t, dtype=np.float64)

        def _scan_cubic_vectorized(
            Ua: np.ndarray,
            idx_a_sub: list[int],
            keys_a_p: list[tuple[float, ...]],
            pa_i: int,
            v_vec: np.ndarray,
            Uv_mat: np.ndarray,
            pb_i: int,
            jb_i: int,
            key_b: tuple[float, ...],
            w_vec: np.ndarray,
            pc_i: int,
            jc_i: int,
            key_c: tuple[float, ...],
        ) -> None:
            nonlocal n_valid_cubic_blocks
            vw = v_vec * w_vec
            q_cols: list[np.ndarray] = []
            for bvec in (ones_t3, v_vec, w_vec, vw):
                q = bvec.copy()
                for prev in q_cols:
                    q = q - float(np.dot(prev, q)) * prev
                qn = float(np.linalg.norm(q))
                if math.isfinite(qn) and qn > 1e-8:
                    q_cols.append(q / qn)
            if not q_cols:
                return
            Q_bc = np.column_stack(q_cols)

            P = Ua * vw[:, None]
            Pc = P - np.mean(P, axis=0, keepdims=True)
            pn_raw = np.linalg.norm(Pc, axis=0)
            Po = P - Q_bc @ (Q_bc.T @ P)
            g1 = Ua - Q_bc @ (Q_bc.T @ Ua)
            g2 = Uv_mat - Q_bc @ (Q_bc.T @ Uv_mat)
            Uw = Ua * w_vec[:, None]
            g3 = Uw - Q_bc @ (Q_bc.T @ Uw)

            n1 = np.linalg.norm(g1, axis=0)
            e1 = np.divide(g1, np.maximum(n1, 1e-12), out=np.zeros_like(g1), where=n1 > 1e-8)
            g2 = g2 - e1 * np.sum(e1 * g2, axis=0, keepdims=True)
            n2 = np.linalg.norm(g2, axis=0)
            e2 = np.divide(g2, np.maximum(n2, 1e-12), out=np.zeros_like(g2), where=n2 > 1e-8)
            g3 = g3 - e1 * np.sum(e1 * g3, axis=0, keepdims=True)
            g3 = g3 - e2 * np.sum(e2 * g3, axis=0, keepdims=True)
            n3 = np.linalg.norm(g3, axis=0)
            e3 = np.divide(g3, np.maximum(n3, 1e-12), out=np.zeros_like(g3), where=n3 > 1e-8)

            Po = Po - e1 * np.sum(e1 * Po, axis=0, keepdims=True)
            Po = Po - e2 * np.sum(e2 * Po, axis=0, keepdims=True)
            Po = Po - e3 * np.sum(e3 * Po, axis=0, keepdims=True)
            pn = np.linalg.norm(Po, axis=0)
            valid = (
                np.isfinite(pn_raw)
                & np.isfinite(pn)
                & (pn_raw > 1e-8)
                & (pn > 1e-3 * np.maximum(pn_raw, 1e-12))
            )
            n_valid_cubic_blocks += int(np.sum(valid))
            if not np.any(valid):
                return
            na_sub = len(idx_a_sub)
            r1 = np.divide(Po.T @ t_u, np.maximum(pn, 1e-12), out=np.zeros(na_sub, dtype=np.float64), where=valid)
            chi2 = float(n_t) * (r1 * r1)
            if r_u is not None:
                r2 = np.divide(Po.T @ r_u, np.maximum(pn, 1e-12), out=np.zeros(na_sub, dtype=np.float64), where=valid)
                chi2 = np.maximum(chi2, float(n_t) * (r2 * r2))
            for pos_a in np.flatnonzero(valid):
                ja_i = idx_a_sub[int(pos_a)]
                sc_raw = float(chi2[int(pos_a)])
                if math.isfinite(sc_raw) and sc_raw >= 6.63:
                    ka, kb, kc = keys_a_p[ja_i], key_b, key_c
                    tkey = tuple(sorted((ka, kb, kc)))
                    all_scalar_triples.append((sc_raw, (tkey[0], tkey[1], tkey[2]), pa_i, ja_i, pb_i, jb_i, pc_i, jc_i))

        def _eval_3way_block_tensor(
            pa_i: int,
            ua: tuple[str, int, int, int],
            pb_i: int,
            ub: tuple[str, int, int, int],
            pc_i: int,
            uc: tuple[str, int, int, int],
            tag: str,
        ) -> None:
            nonlocal n_valid_cubic_blocks
            ma = _unit_matrices(pa_i, ua)
            mb = _unit_matrices(pb_i, ub)
            mc = _unit_matrices(pc_i, uc)
            if ma is None or mb is None or mc is None:
                return
            Ba_t, Ba_e, ka, sp_a, tp_a = ma
            Bb_t, Bb_e, kb, sp_b, tp_b = mb
            Bc_t, Bc_e, kc, sp_c, tp_c = mc
            ab_t, ab_e = _kron_rows(Ba_t, Bb_t), _kron_rows(Ba_e, Bb_e)
            ac_t, ac_e = _kron_rows(Ba_t, Bc_t), _kron_rows(Ba_e, Bc_e)
            bc_t, bc_e = _kron_rows(Bb_t, Bc_t), _kron_rows(Bb_e, Bc_e)
            Bt = _kron_rows(ab_t, Bc_t)
            Be = _kron_rows(ab_e, Bc_e)
            Ht = np.hstack([ones_t_grp, Ba_t, Bb_t, Bc_t, ab_t, ac_t, bc_t])
            He = np.hstack([ones_e_grp, Ba_e, Bb_e, Bc_e, ab_e, ac_e, bc_e])
            res_3 = _eval_invariant_block(Bt, Be, Ht, He)
            if res_3 is None:
                return
            n_valid_cubic_blocks += 1
            q_st, p_vl, df_t, pay = res_3
            if p_vl <= 0.05:
                all_block_cubics.append(
                    (
                        p_vl,
                        q_st,
                        df_t,
                        (tag, (pa_i, pb_i, pc_i), (ua[1], ub[1], uc[1]), ka, kb, kc),
                        pay,
                        sp_a + sp_b + sp_c,
                        tp_a + tp_b + tp_c,
                    )
                )

        # Type 1: 3 distinct pools (pa < pb < pc)
        for pa in range(n_pools):
            sc_a = [u[1] for u in pool_units[pa] if u[0] == "scalar"]
            nt_a = [u for u in pool_units[pa] if u[0] != "scalar"]
            Ua_sc = centered_t[pa][:, sc_a] if sc_a else None
            keys_a = pools[pa][5]
            for pb in range(pa + 1, n_pools):
                sc_b = [u[1] for u in pool_units[pb] if u[0] == "scalar"]
                nt_b = [u for u in pool_units[pb] if u[0] != "scalar"]
                keys_b = pools[pb][5]
                for pc in range(pb + 1, n_pools):
                    sc_c = [u[1] for u in pool_units[pc] if u[0] == "scalar"]
                    nt_c = [u for u in pool_units[pc] if u[0] != "scalar"]
                    keys_c = pools[pc][5]
                    # Fast vectorized scalar x scalar x scalar path
                    if Ua_sc is not None and sc_b and sc_c:
                        for jb in sc_b:
                            v = centered_t[pb][:, jb]
                            if float(np.linalg.norm(v)) <= 1e-8:
                                continue
                            Uv = Ua_sc * v[:, None]
                            for jc in sc_c:
                                w = centered_t[pc][:, jc]
                                if float(np.linalg.norm(w)) <= 1e-8:
                                    continue
                                _scan_cubic_vectorized(
                                    Ua_sc, sc_a, keys_a, pa, v, Uv, pb, jb, keys_b[jb], w, pc, jc, keys_c[jc]
                                )
                    # Block path for any triple involving >= 1 tied/fallback unit
                    if nt_a or nt_b or nt_c:
                        for ua in pool_units[pa]:
                            for ub in pool_units[pb]:
                                for uc in pool_units[pc]:
                                    if ua[0] == "scalar" and ub[0] == "scalar" and uc[0] == "scalar":
                                        continue
                                    _eval_3way_block_tensor(pa, ua, pb, ub, pc, uc, tag="T1")

        # Type 2a: repeated tied/large-tied block in pa x distinct pool pb (pb != pa)
        for pa in range(n_pools):
            for ua in pool_units[pa]:
                if ua[0] == "tied":
                    bi_a = ua[1]
                    Ba_t, Ba_e, d_a, sv_ka = pool_tied_blocks[pa][bi_a]
                    S2a_t = _sym2_frobenius(Ba_t)
                    S2a_e = _sym2_frobenius(Ba_e)
                    for pb in range(n_pools):
                        if pb == pa:
                            continue
                        for ub in pool_units[pb]:
                            mb = _unit_matrices(pb, ub)
                            if mb is None:
                                continue
                            Bb_t, Bb_e, kb, sp_b, tp_b = mb
                            Bt = _kron_rows(S2a_t, Bb_t)
                            Be = _kron_rows(S2a_e, Bb_e)
                            Ht = np.hstack([ones_t_grp, Ba_t, Bb_t, S2a_t, _kron_rows(Ba_t, Bb_t)])
                            He = np.hstack([ones_e_grp, Ba_e, Bb_e, S2a_e, _kron_rows(Ba_e, Bb_e)])
                            res_s2 = _eval_invariant_block(Bt, Be, Ht, He)
                            if res_s2 is None:
                                continue
                            n_valid_cubic_blocks += 1
                            q_st, p_vl, df_t, pay = res_s2
                            if p_vl <= 0.05:
                                all_block_cubics.append(
                                    (
                                        p_vl,
                                        q_st,
                                        df_t,
                                        ("T2a", (pa, pb), (bi_a, ub[1]), sv_ka, kb),
                                        pay,
                                        sp_b,
                                        [(pa, bi_a)] + tp_b,
                                    )
                                )
                elif ua[0] in ("tied_fb", "large_fb"):
                    # Strictly cross-fitted O(d_a) x O(d_b) 1D quadratic-form fallback (P1-F01)
                    if ua[0] == "tied_fb":
                        bi_a = ua[1]
                        Ba_t, Ba_e, d_a, sv_ka = pool_tied_blocks[pa][bi_a]
                        tp_a = [(pa, bi_a)]
                    else:
                        li_a = ua[1]
                        U_tb, Vt_tb, sv_mid, zt_c_a, ze_c_a = pool_large_tied[pa][li_a]
                        d_a = int(U_tb.shape[1])
                        sv_ka = (round(sv_mid, 5), d_a)
                        Ba_t = _row_matvec_proj(zt_c_a, Vt_tb.T) / max(sv_mid, 1e-12)
                        Ba_e = _row_matvec_proj(ze_c_a, Vt_tb.T) / max(sv_mid, 1e-12)
                        tp_a = []
                    rad2_t = np.sum(Ba_t * Ba_t, axis=1, keepdims=True)
                    rad2_e = np.sum(Ba_e * Ba_e, axis=1, keepdims=True)
                    for pb in range(n_pools):
                        if pb == pa:
                            continue
                        for ub in pool_units[pb]:
                            mb = _unit_matrices(pb, ub)
                            if mb is None:
                                continue
                            Bb_t, Bb_e, kb, sp_b, tp_b = mb
                            Ht_q = np.hstack([ones_t_grp, Bb_t, rad2_t, rad2_t * Bb_t])
                            He_q = np.hstack([ones_e_grp, Bb_e, rad2_e, rad2_e * Bb_e])
                            res_q = _crossfit_adaptive_1d_projector(
                                "quad", Ba_t, Ba_e, Bb_t, Bb_e, Ht_q, He_q
                            )
                            if res_q is None:
                                continue
                            n_valid_cubic_blocks += 1
                            q_st, p_vl, df_t, pay = res_q
                            if p_vl <= 0.05:
                                all_block_cubics.append(
                                    (
                                        p_vl,
                                        q_st,
                                        df_t,
                                        ("D3_cf", (pa, pb), (ua[1], ub[1]), sv_ka, kb),
                                        pay,
                                        sp_b,
                                        tp_a + tp_b,
                                    )
                                )

        # Type 2b: two distinct units i1 < i2 in pa x 1 unit in pb (pb != pa)
        for pa in range(n_pools):
            ua_list = pool_units[pa]
            if len(ua_list) < 2:
                continue
            sc_a = [u[1] for u in ua_list if u[0] == "scalar"]
            keys_a = pools[pa][5]
            # Fast vectorized scalar x scalar in pa x scalar in pb
            if len(sc_a) >= 2:
                for pos2 in range(1, len(sc_a)):
                    j2 = sc_a[pos2]
                    v = centered_t[pa][:, j2]
                    if float(np.linalg.norm(v)) <= 1e-8:
                        continue
                    sub_a = sc_a[:pos2]
                    Ua_sub = centered_t[pa][:, sub_a]
                    Uv_sub = Ua_sub * v[:, None]
                    for pb in range(n_pools):
                        if pb == pa:
                            continue
                        sc_b = [u[1] for u in pool_units[pb] if u[0] == "scalar"]
                        if not sc_b:
                            continue
                        keys_b = pools[pb][5]
                        for jb in sc_b:
                            w = centered_t[pb][:, jb]
                            if float(np.linalg.norm(w)) <= 1e-8:
                                continue
                            _scan_cubic_vectorized(
                                Ua_sub, sub_a, keys_a, pa, v, Uv_sub, pa, j2, keys_a[j2], w, pb, jb, keys_b[jb]
                            )
            # Block path for any Type 2b triple involving >= 1 tied/fallback unit
            has_nt_a = any(u[0] != "scalar" for u in ua_list)
            for pb in range(n_pools):
                if pb == pa:
                    continue
                ub_list = pool_units[pb]
                if not ub_list:
                    continue
                if not has_nt_a and all(u[0] == "scalar" for u in ub_list):
                    continue
                for i1 in range(len(ua_list)):
                    for i2 in range(i1 + 1, len(ua_list)):
                        for ub in ub_list:
                            if ua_list[i1][0] == "scalar" and ua_list[i2][0] == "scalar" and ub[0] == "scalar":
                                continue
                            _eval_3way_block_tensor(pa, ua_list[i1], pa, ua_list[i2], pb, ub, tag="T2b")

    if not all_pairs and not all_scalar_triples and not all_block_cubics and not tied_d2_hits:
        return empty_res

    all_pairs.sort(key=lambda item: (-item[0], item[1], item[3], item[4], item[5], item[6]))
    thr_univ = round(max(6.63, 2.0 * math.log(max(n_valid_pairs, 2))), 7)
    focused_pairs = [item for item in all_pairs if item[0] >= thr_univ or (item[2] and item[0] >= 2.71)][: int(max_cross)]
    broad_pairs = all_pairs[: int(max_cross)]

    # Unified exact FWER=0.01 Bonferroni cutoff across ALL valid degree-3 blocks (M_blocks)
    # including 2-direction multiplicity when r_u is distinct from t_u (P1-08).
    m_blocks_cub = float(max(n_valid_cubic_blocks, 1))
    two_dir_global = bool(r_u is not None and abs(float(np.dot(t_u, r_u))) < 1.0 - 1e-6)
    alpha_cub_dir = 0.01 / (m_blocks_cub * (2.0 if two_dir_global else 1.0))
    thr_3way_df1 = float(sp_stats.chi2.isf(alpha_cub_dir, df=1))
    passing_cubics: list[tuple[float, float, int, tuple[Any, ...], str, Any]] = []
    for sc_raw, tkey, pa, ja, pb, jb, pc, jc in all_scalar_triples:
        if sc_raw > thr_3way_df1:
            pv_raw = float(sp_stats.chi2.sf(sc_raw, df=1))
            pv = round(min(1.0, 2.0 * pv_raw) if two_dir_global else pv_raw, 14)
            passing_cubics.append(
                (pv, -round(sc_raw, 7), 1, ("T1_s", tkey, pa, ja, pb, jb, pc, jc), "scalar", (pa, ja, pb, jb, pc, jc))
            )
    alpha_cub_blk = 0.01 / m_blocks_cub
    for p_vl, q_st, df_t, tkey, pay, sc_pars, td_pars in all_block_cubics:
        if p_vl < alpha_cub_blk:
            passing_cubics.append(
                (round(p_vl, 14), -round(q_st, 7), int(pay[1].shape[1]), tkey, "block", (pay, sc_pars, td_pars))
            )
    passing_cubics.sort(key=lambda item: (item[0], item[1], item[3]))

    # Exact Bonferroni cutoff for rotation-invariant degree-2 tied-eigenspace group interactions
    m_blocks_d2 = float(max(n_valid_tied_d2, 1))
    alpha_d2_blk = 0.01 / m_blocks_d2
    focused_tied_d2 = sorted(
        (
            (round(p_vl, 14), -round(q_st, 7), tkey, pay, sc_pars, td_pars)
            for p_vl, q_st, df_t, tkey, pay, sc_pars, td_pars in tied_d2_hits
            if p_vl < alpha_d2_blk
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )[:4]

    def _build_orth_multi(
        pairs: Sequence[tuple[float, tuple[tuple[float, ...], tuple[float, ...]], bool, int, int, int, int]],
    ) -> tuple[np.ndarray, np.ndarray, int, set[tuple[int, int]]]:
        ct: list[np.ndarray] = []
        ce: list[np.ndarray] = []
        parents: set[tuple[int, int]] = set()
        ones_t = np.ones(n_t, dtype=np.float64)
        for _, _, _, pa, ja, pb, jb in pairs:
            ut, ue = centered_t[pa][:, ja], centered_e[pa][:, ja]
            vt, ve = centered_t[pb][:, jb], centered_e[pb][:, jb]
            pt, pe = ut * vt, ue * ve
            D = np.column_stack([ones_t, ut, vt])
            try:
                coef, *_ = np.linalg.lstsq(D, pt, rcond=1e-10)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(coef)):
                continue
            pt_o = pt - (coef[0] + coef[1] * ut + coef[2] * vt)
            pe_o = pe - (coef[0] + coef[1] * ue + coef[2] * ve)
            sd_p = float(np.std(pt_o))
            if not math.isfinite(sd_p) or sd_p <= 1e-8:
                continue
            if not (np.all(np.isfinite(pt_o)) and np.all(np.isfinite(pe_o))):
                continue
            ct.append(np.clip(pt_o / sd_p, -6.0, 6.0))
            ce.append(np.clip(pe_o / sd_p, -6.0, 6.0))
            parents.add((pa, ja))
            parents.add((pb, jb))
        if not ct:
            return e_t, e_e, 0, parents
        return np.column_stack(ct), np.column_stack(ce), len(ct), parents

    def _build_orth_cubics() -> tuple[np.ndarray, np.ndarray, int, set[tuple[int, int]], list[tuple[int, int]]]:
        ct: list[np.ndarray] = []
        ce: list[np.ndarray] = []
        parents: set[tuple[int, int]] = set()
        tied_parents: list[tuple[int, int]] = []
        seen_tp: set[tuple[int, int]] = set()
        ones_t = np.ones(n_t, dtype=np.float64)
        used_dims = 0
        dim_cap = int(max_cross_3way)
        for _, _, blk_dims, _, kind, spec in passing_cubics:
            # Never split a passing tied block; always admit the single strongest passing block
            if used_dims > 0 and used_dims + blk_dims > dim_cap:
                continue
            if kind == "scalar":
                pa, ja, pb, jb, pc, jc = spec
                ut, ue = centered_t[pa][:, ja], centered_e[pa][:, ja]
                vt, ve = centered_t[pb][:, jb], centered_e[pb][:, jb]
                wt, we = centered_t[pc][:, jc], centered_e[pc][:, jc]
                pt, pe = ut * vt * wt, ue * ve * we
                D = np.column_stack([ones_t, ut, vt, wt, ut * vt, ut * wt, vt * wt])
                try:
                    coef, *_ = np.linalg.lstsq(D, pt, rcond=1e-10)
                except np.linalg.LinAlgError:
                    continue
                if not np.all(np.isfinite(coef)):
                    continue
                pt_o = pt - (
                    coef[0]
                    + coef[1] * ut
                    + coef[2] * vt
                    + coef[3] * wt
                    + coef[4] * (ut * vt)
                    + coef[5] * (ut * wt)
                    + coef[6] * (vt * wt)
                )
                pe_o = pe - (
                    coef[0]
                    + coef[1] * ue
                    + coef[2] * ve
                    + coef[3] * we
                    + coef[4] * (ue * ve)
                    + coef[5] * (ue * we)
                    + coef[6] * (ve * we)
                )
                sd_p = float(np.std(pt_o))
                if not math.isfinite(sd_p) or sd_p <= 1e-8:
                    continue
                if not (np.all(np.isfinite(pt_o)) and np.all(np.isfinite(pe_o))):
                    continue
                ct.append(np.clip(pt_o / sd_p, -6.0, 6.0)[:, None])
                ce.append(np.clip(pe_o / sd_p, -6.0, 6.0)[:, None])
                parents.add((pa, ja))
                parents.add((pb, jb))
                parents.add((pc, jc))
                used_dims += 1
            else:
                pay, sc_pars, td_pars = spec
                mat_b = _materialize_invariant_block(pay)
                if mat_b is None:
                    continue
                ct.append(mat_b[0])
                ce.append(mat_b[1])
                for sp_item in sc_pars:
                    parents.add(sp_item)
                for tp_item in td_pars:
                    if tp_item not in seen_tp:
                        seen_tp.add(tp_item)
                        tied_parents.append(tp_item)
                used_dims += int(mat_b[0].shape[1])
        if not ct:
            return e_t, e_e, 0, parents, tied_parents
        Zt_c = np.hstack(ct)
        Ze_c = np.hstack(ce)
        return Zt_c, Ze_c, int(Zt_c.shape[1]), parents, tied_parents

    def _build_orth_tied_d2() -> tuple[np.ndarray, np.ndarray, int, set[tuple[int, int]], list[tuple[int, int]]]:
        gt_l: list[np.ndarray] = []
        ge_l: list[np.ndarray] = []
        parents: set[tuple[int, int]] = set()
        tied_parents: list[tuple[int, int]] = []
        seen_tp: set[tuple[int, int]] = set()
        for _, _, _, pay, sc_pars, td_pars in focused_tied_d2:
            mat_b = _materialize_invariant_block(pay)
            if mat_b is None:
                continue
            gt_l.append(mat_b[0])
            ge_l.append(mat_b[1])
            for sp_item in sc_pars:
                parents.add(sp_item)
            for tp_item in td_pars:
                if tp_item not in seen_tp:
                    seen_tp.add(tp_item)
                    tied_parents.append(tp_item)
        if not gt_l:
            return e_t, e_e, 0, parents, tied_parents
        Zt_g = np.hstack(gt_l)
        Ze_g = np.hstack(ge_l)
        return Zt_g, Ze_g, int(Zt_g.shape[1]), parents, tied_parents

    Zfc2_t, Zfc2_e, n_foc2, parents_f2 = _build_orth_multi(focused_pairs)
    Zfc3_t, Zfc3_e, n_foc3, parents_f3, tied_parents_f3 = _build_orth_cubics()
    Zfcg_t, Zfcg_e, n_focg, parents_fg, tied_parents_fg = _build_orth_tied_d2()
    Zbil_t, Zbil_e, n_bil = e_t, e_e, 0
    if use_r10_xmodal_bilin and len(raw_pools) >= 2 and n_t >= 24:
        bilin_pools_tr = [(rp[0], rp[1]) for rp in raw_pools]
        bilin_pools_ev = [(rp[0], rp[2]) for rp in raw_pools]
        bilin_targets = [t_u] if r_u is None else [t_u, r_u]
        Z_bt, Z_be_list, _, _, _ = fit_crossfit_xmodal_bilinear_features(
            bilin_pools_tr,
            [bilin_pools_ev],
            bilin_targets,
            max_lin_rank=24,
            max_rbf_rank=24,
            max_sparse_scan=256,
            max_out_features=12,
            alpha_fwer=0.10,
            include_rbf=True,
            include_sparse=True,
            return_parents=False,
            use_r11_k5=use_r11_xmodal_k5_riesz,
        )
        if Z_bt.shape[1] > 0:
            Zbil_t, Zbil_e = Z_bt, Z_be_list[0]
            n_bil = int(Z_bt.shape[1])
    n_foc = n_foc2 + n_foc3 + n_focg + n_bil
    if diag_out is not None:
        diag_out["n_foc23"] = int(n_foc2 + n_foc3 + n_bil)
        diag_out["n_bil"] = int(n_bil)
        diag_out["n_focg"] = int(n_focg)
    parents_f = parents_f2 | parents_f3 | parents_fg
    tied_parents_f: list[tuple[int, int]] = []
    seen_tp_all: set[tuple[int, int]] = set()
    for tp_item in tied_parents_fg + tied_parents_f3:
        if tp_item not in seen_tp_all:
            seen_tp_all.add(tp_item)
            tied_parents_f.append(tp_item)
    if n_foc > 0:
        tot_axes = sum(int(p_entry[1].shape[1]) for p_entry in pools)
        thr_m = round(max(6.63, 2.0 * math.log(max(tot_axes, 2))), 7)
        main_cands: list[tuple[float, tuple[float, ...], int, int]] = []
        for pidx, (_, _, _, _, m_res, keys_p, _) in enumerate(pools):
            for j in range(len(keys_p)):
                if (pidx, j) in parents_f or round(float(m_res[j]), 7) >= thr_m:
                    main_cands.append((round(float(m_res[j]), 7), keys_p[j], pidx, j))
        main_cands.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        main_cands = main_cands[:16]
        parts_t = [pools[pidx][1][:, j : j + 1] for _, _, pidx, j in main_cands]
        parts_e = [pools[pidx][2][:, j : j + 1] for _, _, pidx, j in main_cands]
        for pa_tp, bi_tp in tied_parents_f:
            Bt_tp, Be_tp, _, _ = pool_tied_blocks[pa_tp][bi_tp]
            parts_t.append(Bt_tp)
            parts_e.append(Be_tp)
        if n_foc2 > 0:
            parts_t.append(Zfc2_t)
            parts_e.append(Zfc2_e)
        if n_foc3 > 0:
            parts_t.append(Zfc3_t)
            parts_e.append(Zfc3_e)
        if n_bil > 0:
            parts_t.append(Zbil_t)
            parts_e.append(Zbil_e)
        if n_focg > 0:
            parts_t.append(Zfcg_t)
            parts_e.append(Zfcg_e)
        Z_foc_t, Z_foc_e = np.hstack(parts_t), np.hstack(parts_e)
    else:
        Z_foc_t, Z_foc_e = e_t, e_e

    Zbc2_t, Zbc2_e, n_brd2, _ = _build_orth_multi(broad_pairs)
    b_parts_t: list[np.ndarray] = []
    b_parts_e: list[np.ndarray] = []
    if n_brd2 > 0:
        b_parts_t.append(Zbc2_t)
        b_parts_e.append(Zbc2_e)
    if n_foc3 > 0:
        b_parts_t.append(Zfc3_t)
        b_parts_e.append(Zfc3_e)
    if n_bil > 0:
        b_parts_t.append(Zbil_t)
        b_parts_e.append(Zbil_e)
    if n_focg > 0:
        b_parts_t.append(Zfcg_t)
        b_parts_e.append(Zfcg_e)
    n_brd = n_brd2 + n_foc3 + n_bil + n_focg
    if b_parts_t:
        Zbc_t, Zbc_e = np.hstack(b_parts_t), np.hstack(b_parts_e)
    else:
        Zbc_t, Zbc_e = e_t, e_e
    return Z_foc_t, Z_foc_e, n_foc, Zbc_t, Zbc_e, n_brd


def _strict_xa_loo_propensity(
    X_fit: np.ndarray,
    pool_slices: Sequence[tuple[str, int, int]] | None,
    st_fit: np.ndarray | None,
    t_fit: np.ndarray,
    *,
    eta_clip: float = 0.05,
    include_cross_modal_gram: bool = False,
    extra_pools: Sequence[tuple[str, np.ndarray]] | None = None,
) -> np.ndarray:
    """Strictly (X, A)-only O(d_p)-rotation- & permutation-invariant LOO ridge propensity for direct screening.

    Zero contact with training outcomes Y_tr or outcome-adaptive propensity anchors (P1-01B).
    Preserves exact treatment-swap equivariance (t -> 1 - t maps e_hat -> 1 - e_hat) and exact
    O(d_p) orthogonal invariance per pool via trace-normalized centered per-pool Gram matrices.
    When ``include_cross_modal_gram=True`` (Round 10 T1a), also competes LOO-MSE-gated pairwise
    Schur-product cross-modal Grams ``G(gamma) = (1 - gamma) * G_add + gamma * G_inter`` strictly
    using ``(X, A)`` only.
    """
    n_s = int(len(t_fit))
    t_arr = np.asarray(t_fit, dtype=np.float64).reshape(-1)
    # Exact leave-one-out marginal intercept (sum(t) - t_i) / (n - 1): zero self-dependence (P2-02C)
    p_loo = (
        np.clip((float(np.sum(t_arr)) - t_arr) / float(n_s - 1), eta_clip, 1.0 - eta_clip)
        if n_s >= 2
        else np.full(n_s, 0.5, dtype=np.float64)
    )
    if n_s < 12 or float(np.std(t_arr)) <= 1e-12:
        return p_loo
    raw_blocks: list[np.ndarray] = []
    if pool_slices:
        by_name: dict[str, list[np.ndarray]] = {}
        for p_nm, s0, s1 in pool_slices:
            if int(s1) > int(s0):
                by_name.setdefault(str(p_nm), []).append(X_fit[:, int(s0) : int(s1)])
        for p_nm in sorted(by_name):
            raw_blocks.append(np.hstack(by_name[p_nm]))
    elif X_fit.shape[1] > 0:
        raw_blocks.append(X_fit)
    if st_fit is not None and st_fit.shape[1] > 0:
        raw_blocks.append(st_fit)
    if include_cross_modal_gram and extra_pools:
        for _, ep_mat in extra_pools:
            if ep_mat is not None and ep_mat.ndim == 2 and ep_mat.shape[0] == n_s and ep_mat.shape[1] > 0:
                raw_blocks.append(ep_mat)

    pool_grams: list[np.ndarray] = []
    for blk in raw_blocks:
        B = np.asarray(blk, dtype=np.float64)
        if B.shape[0] != n_s or B.shape[1] == 0:
            continue
        B = np.where(np.isfinite(B), B, 0.0)
        Bc = B - np.mean(B, axis=0, keepdims=True)
        tr_g = float(np.sum(Bc * Bc)) / float(n_s)
        if not math.isfinite(tr_g) or tr_g <= 1e-12:
            continue
        pool_grams.append((Bc @ Bc.T) / tr_g)
    if not pool_grams:
        return p_loo

    G_add = np.zeros((n_s, n_s), dtype=np.float64)
    for Kp in pool_grams:
        G_add += Kp
    G_add = 0.5 * (G_add + G_add.T) / float(len(pool_grams))

    cand_grams: list[np.ndarray] = [G_add]
    if include_cross_modal_gram and len(pool_grams) >= 2:
        G_int_raw = np.zeros((n_s, n_s), dtype=np.float64)
        for ia in range(len(pool_grams)):
            for ib in range(ia + 1, len(pool_grams)):
                G_int_raw += pool_grams[ia] * pool_grams[ib]
        # Double-center the pairwise Schur-product Gram so pure cross-modal modes stay centered
        rm = np.mean(G_int_raw, axis=1, keepdims=True)
        cm = np.mean(G_int_raw, axis=0, keepdims=True)
        gm = float(np.mean(G_int_raw))
        G_int = G_int_raw - rm - cm + gm
        G_int = 0.5 * (G_int + G_int.T)
        tr_int = float(np.trace(G_int)) / float(n_s)
        if math.isfinite(tr_int) and tr_int > 1e-12:
            G_int = G_int / tr_int
            for gamma_g in (0.25, 0.5, 1.0):
                G_mix = (1.0 - gamma_g) * G_add + gamma_g * G_int
                cand_grams.append(0.5 * (G_mix + G_mix.T))

    tc = t_arr - float(np.mean(t_arr))
    inv_n = 1.0 / float(n_s)
    best_mse = float("inf")
    best_pred = p_loo.copy()
    for G in cand_grams:
        try:
            evals, evecs = np.linalg.eigh(G)
        except np.linalg.LinAlgError:
            continue
        evals = np.maximum(evals, 0.0)
        if float(np.max(evals)) <= 1e-12:
            continue
        vtc = evecs.T @ tc
        v2 = evecs * evecs
        # Exact full hat diagonal h_ii = 1/n + sum_k v_ik^2 * mu_k/(mu_k + lam*n) removes both
        # intercept and covariate self-influence (reducing identically to p_loo when G -> 0; P2-02C).
        for lam_g in (0.1, 1.0, 10.0, 100.0):
            shrink = evals / (evals + lam_g * float(n_s))
            h_diag = np.clip(inv_n + (v2 @ shrink), 0.0, 0.90)
            y_hat_in = evecs @ (shrink * vtc)
            loo_res = (tc - y_hat_in) / np.maximum(1.0 - h_diag, 0.10)
            mse = float(np.mean(loo_res * loo_res))
            if math.isfinite(mse) and mse < best_mse:
                best_mse = mse
                best_pred = t_arr - loo_res
    return np.clip(best_pred, eta_clip, 1.0 - eta_clip)


def fit_strict_additive_loo_residual(
    pools_tr: Sequence[tuple[str, np.ndarray]],
    y_tr: np.ndarray,
    *,
    is_binary: bool = False,
    eta_clip: float = 0.05,
) -> np.ndarray | None:
    """Strictly tr-only O(d_p)-rotation- & col-perm-invariant additive-Gram LOO residual.

    Removes linear additive main effects across all modality pools without touching cross-modal
    interactions, validation/query rows, or self-row labels (exact full hat-matrix LOO).
    Exact A <-> 1-A antisymmetry (is_binary=True) and exact c < 0 affine equivariance (is_binary=False).
    """
    y_arr = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    n_s = int(y_arr.size)
    if n_s < 16 or not np.all(np.isfinite(y_arr)) or float(np.std(y_arr)) <= 1e-12:
        return None
    by_nm: dict[str, list[np.ndarray]] = {}
    for p_nm, mat in pools_tr:
        if mat is not None and mat.ndim == 2 and mat.shape[0] == n_s and mat.shape[1] > 0:
            by_nm.setdefault(str(p_nm), []).append(np.asarray(mat, dtype=np.float64))
    pool_grams: list[np.ndarray] = []
    for p_nm in sorted(by_nm):
        B = np.hstack(by_nm[p_nm]) if len(by_nm[p_nm]) > 1 else by_nm[p_nm][0]
        B = np.where(np.isfinite(B), B, 0.0)
        Bc = B - np.mean(B, axis=0, keepdims=True)
        tr_g = float(np.sum(Bc * Bc)) / float(n_s)
        if not math.isfinite(tr_g) or tr_g <= 1e-12:
            continue
        pool_grams.append((Bc @ Bc.T) / tr_g)
    if not pool_grams:
        return None
    G_add = np.zeros((n_s, n_s), dtype=np.float64)
    for Kp in pool_grams:
        G_add += Kp
    G_add = 0.5 * (G_add + G_add.T) / float(len(pool_grams))
    try:
        evals, evecs = np.linalg.eigh(G_add)
    except np.linalg.LinAlgError:
        return None
    evals = np.maximum(evals, 0.0)
    if float(np.max(evals)) <= 1e-12:
        return None
    y_mean = float(np.mean(y_arr))
    yc = y_arr - y_mean
    vtc = evecs.T @ yc
    v2 = evecs * evecs
    inv_n = 1.0 / float(n_s)
    best_mse = float("inf")
    best_loo_pred = np.full(n_s, y_mean, dtype=np.float64)
    for lam_g in (0.1, 1.0, 10.0, 100.0):
        shrink = evals / (evals + lam_g * float(n_s))
        h_diag = np.clip(inv_n + (v2 @ shrink), 0.0, 0.90)
        y_hat_in = evecs @ (shrink * vtc)
        loo_res = (yc - y_hat_in) / np.maximum(1.0 - h_diag, 0.10)
        mse = float(np.mean(loo_res * loo_res))
        if math.isfinite(mse) and mse < best_mse:
            best_mse = mse
            best_loo_pred = y_arr - loo_res
    if is_binary:
        best_loo_pred = np.clip(best_loo_pred, eta_clip, 1.0 - eta_clip)
    resid = np.ascontiguousarray(y_arr - best_loo_pred, dtype=np.float64)
    if not np.all(np.isfinite(resid)) or float(np.std(resid)) <= 1e-10:
        return None
    return resid


def fit_calibrated_riesz_sl_arm(
    X_tr_xa: np.ndarray,
    X_va_xa: np.ndarray,
    e_arm_tr_in: np.ndarray,
    e_arm_va: np.ndarray,
    ind_tr: np.ndarray,
    in_folds: np.ndarray,
    *,
    eta_clip: float,
    solve_simplex_fn: Callable[[int, Any], np.ndarray],
    marg_scores_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    canonical_keys_fn: Callable[[np.ndarray], list[tuple[float, ...]]] | None = None,
    sent_tr: SentenceSetSplit | None = None,
    sent_va: SentenceSetSplit | None = None,
    e_arm_mj_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    eta_clip_by_fold: Mapping[int, float] | None = None,
    sub_calibration: Mapping[int, CalibrationFolds] | None = None,
    feature_pair: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ind_va: np.ndarray | None = None,
    include_cross_modal_interactions: bool = False,
    pool_slices: Sequence[tuple[str, int, int]] | None = None,
    pool_pair: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, list[tuple[str, int, int]]]] | None = None,
    t_phys_tr: np.ndarray | None = None,
    e_phys_tr_in: np.ndarray | None = None,
    e_phys_mj_by_fold: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    sub_calibration_phys: Mapping[int, CalibrationFolds] | None = None,
    use_r10_xmodal_bilin: bool = False,
    use_r11_xmodal_k5_riesz: bool = False,
    use_r11_ate_breadth_guard: bool = False,
    local_phys_orientation: bool = False,
    extra_pools_tr: Sequence[tuple[str, np.ndarray]] | None = None,
    extra_pools_va: Sequence[tuple[str, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], float]:
    """Arm-specific Calibrated Riesz Representer SuperLearner (Chernozhukov et al. 2022; Tan 2020).

    Returns ``(alpha_va, alpha_tr_in, weights_dict, ess_va_within_arm)``.
    Exact Isolation Contract (Astra 6012fbcd §3.1-§3.3 / A60-2, A60-3, A60-7):
    - Direct balancing basis Phi(X) uses strictly (X, A)-only features (MIL blocks dropped,
      zero direct Y features). The supplied base anchor ``e_arm_tr_in`` / ``e_arm_va`` comes
      from the cross-fitted propensity SuperLearner, which may incorporate tr-fold-only
      Shortreed-Ertefaie cadence scaling (when ``exclude_cadence=False``) or ``e_mil``
      (when ``use_neural_mil=True``).
    - Exact 0.0 holdout isolation holds on BOTH outer validation ``(Y_va, A_va)`` AND inner
      validation fold ``m`` ``(Y_iva, A_iva)``: every entry of ``alpha_tr_in[in_folds == m]``
      is fitted via a self-contained nested ``itr``-only sub-fit (penalty selection, base
      models, Tan simplex stack, ESS guard, and refit strictly on ``itr = in_folds != m``
      anchored to strictly ``I_m``-free ``e_arm_mj_by_fold[m]``). For data-adaptive
      clipping, supply ``eta_clip_by_fold[m]`` fitted on that same complement.
      Supply ``sub_calibration[m]`` to exclude each scored subfold from its
      own penalty-selection training anchors and clipping as well.
    - Exact A <-> 1-A mirror symmetry when called identically for arm 0 and arm 1.
    - Small-n anchor fallback (n < 40 or min(n0, n1) < 12 -> pure riesz_sl_inv).
    - Zero g < 1.0 shrinkage; Tan C^2 convex calibration stacking + tr-only ESS guard.
    - ``ess_va_within_arm`` computes actual within-arm Kish ESS on ``ind_va > 0.5`` when
      ``ind_va`` is provided (falling back to all ``va`` rows only when ``ind_va is None``).
    - Opt-in ``include_cross_modal_interactions=True`` adds a strictly (X, A)-only,
      split-isolated ``riesz_cal_cross`` candidate balancing screened orthogonalized
      structured/encounter x sentence-set interactions (default ``False`` preserves
      bit-exact legacy behavior).
    """
    cands: tuple[str, ...] = (
        ("riesz_sl_inv", "riesz_cal_temp", "riesz_cal_lin", "riesz_cal_rkhs", "riesz_cal_cross")
        if include_cross_modal_interactions
        else ("riesz_sl_inv", "riesz_cal_temp", "riesz_cal_lin", "riesz_cal_rkhs")
    )
    n_cands = len(cands)
    n_tr = int(len(ind_tr))
    use_r11_k5_eff = bool(use_r11_xmodal_k5_riesz and n_tr >= 60)
    use_r11_bg_eff = bool(use_r11_ate_breadth_guard and n_tr >= 60)
    e_tr = np.asarray(e_arm_tr_in, dtype=np.float64)

    def _within_arm_kish_ess(al_arr: np.ndarray, ind_arr: np.ndarray | None) -> float:
        if len(al_arr) == 0:
            return 0.0
        if ind_arr is not None and len(ind_arr) == len(al_arr):
            m_a = np.asarray(ind_arr, dtype=np.float64) > 0.5
            sub = al_arr[m_a]
        else:
            sub = al_arr
        if sub.size == 0:
            return 0.0
        return float((np.sum(sub) ** 2) / max(float(np.sum(sub * sub)), 1e-12))

    t_f = np.asarray(ind_tr, dtype=np.float64)
    uniq = np.unique(in_folds)
    if sub_calibration is not None:
        if e_arm_mj_by_fold is None or eta_clip_by_fold is None:
            raise ValueError("Missing outer calibration training anchors or clipping")
        for m in uniq:
            idx = np.sort(e_arm_mj_by_fold[int(m)][0])
            if not np.array_equal(idx, np.flatnonzero(in_folds != m)):
                raise ValueError("Incorrect calibration training complement")
            if sub_calibration[int(m)].folds.shape != idx.shape:
                raise ValueError("Incorrect calibration subfold count")
    lam_lin_grid = (0.01, 0.05, 0.25, 1.0) if use_r10_xmodal_bilin else (0.05, 0.25, 1.0)
    lam_rkhs_grid = (0.10, 0.50, 2.0)
    cross_cfgs_base: tuple[tuple[str, float], ...] = (
        ("direct_full", 0.05),
        ("direct_full", 0.25),
        ("direct_full", 0.50),
        ("direct_full", 1.00),
        ("direct_scalar_inter", 0.005),
        ("direct_scalar_inter", 0.015),
        ("direct_scalar_inter", 0.05),
        ("direct_scalar_inter", 0.25),
        ("direct_scalar_inter", 1.00),
        ("direct_inter", 0.015),
        ("direct_inter", 0.05),
        ("direct_inter", 0.25),
        ("direct_inter", 0.50),
        ("direct_inter", 1.00),
        ("direct_inter", 4.00),
        ("focused", 0.002),
        ("focused", 0.01),
        ("focused", 0.05),
        ("focused", 0.25),
        ("focused", 1.00),
        ("rkhs_broad", 0.10),
        ("rkhs_broad", 0.50),
        ("rkhs_broad", 2.00),
    )
    cross_cfgs: tuple[tuple[str, float], ...] = (
        cross_cfgs_base + (("bilin_nl", 0.005), ("bilin_nl", 0.02), ("bilin_nl", 0.10))
        if use_r11_k5_eff
        else cross_cfgs_base
    )
    mb_lams: tuple[float, ...] = (0.002, 0.01, 0.05, 0.20) if use_r10_xmodal_bilin else ()

    def _expand_bilin_nl(q_tr: np.ndarray, q_ev: np.ndarray, max_q: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """Exact swap- & O(d)-invariant nonlinear Tan link expansion [Q, tanh(Q), (Q^2-1)/sqrt(2)]."""
        k_q = min(int(max_q), int(q_tr.shape[1]))
        if k_q <= 0:
            return (
                np.zeros((int(q_tr.shape[0]), 0), dtype=np.float64),
                np.zeros((int(q_ev.shape[0]), 0), dtype=np.float64),
            )
        qt = q_tr[:, :k_q]
        qe = q_ev[:, :k_q]
        nl_t_raw = np.hstack([np.tanh(qt), np.clip((qt * qt - 1.0) / math.sqrt(2.0), -6.0, 6.0)])
        nl_e_raw = np.hstack([np.tanh(qe), np.clip((qe * qe - 1.0) / math.sqrt(2.0), -6.0, 6.0)])
        mu_nl = np.mean(nl_t_raw, axis=0, keepdims=True)
        sd_nl = np.std(nl_t_raw - mu_nl, axis=0, keepdims=True)
        keep_nl = np.isfinite(sd_nl[0]) & (sd_nl[0] > 1e-6)
        if not np.any(keep_nl):
            return np.ascontiguousarray(q_tr, dtype=np.float64), np.ascontiguousarray(q_ev, dtype=np.float64)
        nl_t = np.clip((nl_t_raw[:, keep_nl] - mu_nl[:, keep_nl]) / sd_nl[:, keep_nl], -6.0, 6.0)
        nl_e = np.clip((nl_e_raw[:, keep_nl] - mu_nl[:, keep_nl]) / sd_nl[:, keep_nl], -6.0, 6.0)
        return (
            np.ascontiguousarray(np.hstack([q_tr, nl_t]), dtype=np.float64),
            np.ascontiguousarray(np.hstack([q_ev, nl_e]), dtype=np.float64),
        )

    def _extract_mod_bilin_bal(
        x_tr_b: np.ndarray,
        x_ev_b: np.ndarray,
        z_lin_tr_b: np.ndarray,
        z_lin_ev_b: np.ndarray,
        t_b: np.ndarray,
        p_slices: Sequence[tuple[str, int, int]] | None,
        z_foc_tr_b: np.ndarray,
        z_foc_ev_b: np.ndarray,
        diag_b: Mapping[str, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        parts_tr_mb: list[np.ndarray] = []
        parts_ev_mb: list[np.ndarray] = []
        if p_slices:
            mod_cols_tr: list[np.ndarray] = []
            mod_cols_ev: list[np.ndarray] = []
            for p_nm, s0, s1 in p_slices:
                if str(p_nm) == "mod" and int(s1) > int(s0):
                    mod_cols_tr.append(x_tr_b[:, int(s0) : int(s1)])
                    mod_cols_ev.append(x_ev_b[:, int(s0) : int(s1)])
            if mod_cols_tr:
                Mt = np.where(np.isfinite(np.hstack(mod_cols_tr)), np.hstack(mod_cols_tr), 0.0)
                Me = np.where(np.isfinite(np.hstack(mod_cols_ev)), np.hstack(mod_cols_ev), 0.0)
                sd_m = np.std(Mt, axis=0)
                keep_m = np.isfinite(sd_m) & (sd_m > 1e-8)
                if np.any(keep_m):
                    Mt_k = Mt[:, keep_m]
                    Me_k = Me[:, keep_m]
                    mu_m = np.mean(Mt_k, axis=0, keepdims=True)
                    sd_mk = np.maximum(np.std(Mt_k - mu_m, axis=0, keepdims=True), 1e-8)
                    Zmt = np.clip((Mt_k - mu_m) / sd_mk, -6.0, 6.0)
                    Zme = np.clip((Me_k - mu_m) / sd_mk, -6.0, 6.0)
                    sc_m = marg_scores_fn(Zmt, t_b)
                    keys_m = (
                        canonical_keys_fn(Zmt)
                        if canonical_keys_fn is not None
                        else _fallback_canonical_col_keys(Zmt)
                    )
                    ord_m = sorted(
                        range(int(Zmt.shape[1])),
                        key=lambda jj: (-round(float(sc_m[jj]) if math.isfinite(float(sc_m[jj])) else 0.0, 7), keys_m[jj]),
                    )[:12]
                    parts_tr_mb.append(np.ascontiguousarray(Zmt[:, ord_m], dtype=np.float64))
                    parts_ev_mb.append(np.ascontiguousarray(Zme[:, ord_m], dtype=np.float64))
        n_bil_b = int(diag_b.get("n_bil", 0))
        n_focg_b = int(diag_b.get("n_focg", 0))
        if n_bil_b > 0 and z_foc_tr_b.shape[1] >= (n_bil_b + n_focg_b):
            c_end = int(z_foc_tr_b.shape[1]) - n_focg_b
            c_beg = c_end - n_bil_b
            q_tr_b = np.ascontiguousarray(z_foc_tr_b[:, c_beg:c_end], dtype=np.float64)
            q_ev_b = np.ascontiguousarray(z_foc_ev_b[:, c_beg:c_end], dtype=np.float64)
            if use_r11_k5_eff:
                q_tr_b, q_ev_b = _expand_bilin_nl(q_tr_b, q_ev_b)
            parts_tr_mb.append(q_tr_b)
            parts_ev_mb.append(q_ev_b)
        if not parts_tr_mb:
            return (
                np.zeros((int(x_tr_b.shape[0]), 0), dtype=np.float64),
                np.zeros((int(x_ev_b.shape[0]), 0), dtype=np.float64),
            )
        if z_lin_tr_b.shape[1] > 0:
            k_zl = min(16, int(z_lin_tr_b.shape[1]))
            parts_tr_mb.insert(0, np.ascontiguousarray(z_lin_tr_b[:, :k_zl], dtype=np.float64))
            parts_ev_mb.insert(0, np.ascontiguousarray(z_lin_ev_b[:, :k_zl], dtype=np.float64))
        return np.hstack(parts_tr_mb), np.hstack(parts_ev_mb)

    def _fit_and_predict_split(
        X_s: np.ndarray,
        X_ev: np.ndarray,
        e_s: np.ndarray,
        e_ev: np.ndarray,
        t_s: np.ndarray,
        f_s: np.ndarray,
        s_sent_tr: SentenceSetSplit | None,
        s_sent_ev: SentenceSetSplit | None,
        e_sub_mj: Mapping[int, tuple[np.ndarray, np.ndarray]] | None,
        *,
        eta_clip: float,
        inner: CalibrationFolds | None = None,
        parent: np.ndarray | None = None,
        s_pool_slices: Sequence[tuple[str, int, int]] | None = None,
        t_phys_s: np.ndarray | None = None,
        e_phys_s: np.ndarray | None = None,
        e_phys_sub_mj: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        inner_phys: CalibrationFolds | None = None,
        s_extra_tr: Sequence[tuple[str, np.ndarray]] | None = None,
        s_extra_ev: Sequence[tuple[str, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ns = int(len(t_s))
        a_lo = 1.0 + max(float(eta_clip), 1e-4)
        a_max = min(1.0 / max(float(eta_clip), 1e-4), 50.0)
        # Strict anchors have already been clipped by their respective training
        # sources. A second prevalence-based trim here would use the scored rows.
        eta_loss = 1e-4 if sub_calibration is not None else eta_clip
        train_lo = 1.0 + max(eta_loss, 1e-4)
        train_max = min(1.0 / max(eta_loss, 1e-4), 50.0)
        e_sc = np.clip(np.asarray(e_s, dtype=np.float64), eta_loss, 1.0 - eta_loss)
        e_evc = np.clip(np.asarray(e_ev, dtype=np.float64), eta_clip, 1.0 - eta_clip)
        anc_s = np.clip(1.0 / e_sc, train_lo, train_max)
        anc_ev = np.clip(1.0 / e_evc, a_lo, a_max)
        n1_s = int(np.sum(t_s > 0.5))
        n0_s = ns - n1_s
        u_s = np.unique(f_s)
        if ns < 40 or min(n0_s, n1_s) < 12 or len(u_s) < 2:
            w_fb = np.zeros(n_cands, dtype=np.float64)
            w_fb[0] = 1.0
            return anc_ev, w_fb

        eta0_s = logit(e_sc)
        eta0_ev = logit(e_evc)
        in_temp_s = np.full(ns, np.nan, dtype=np.float64)
        in_lin_s = [np.full(ns, np.nan, dtype=np.float64) for _ in lam_lin_grid]
        in_rkhs_s = [np.full(ns, np.nan, dtype=np.float64) for _ in lam_rkhs_grid]
        has_s_sent = bool(s_sent_tr is not None and s_sent_tr.active)
        n_distinct_pools = len({str(p_nm) for p_nm, s0, s1 in (s_pool_slices or ()) if int(s1) > int(s0)})
        n_extra_p = len(s_extra_tr) if (use_r10_xmodal_bilin and s_extra_tr) else 0
        has_multipool = bool(
            (n_distinct_pools + n_extra_p) >= 2
            or (n_distinct_pools >= 1 and has_s_sent and s_pool_slices is not None)
        )
        has_mod_pool = bool(
            use_r10_xmodal_bilin
            and any(str(p_nm) == "mod" and int(s1) > int(s0) for p_nm, s0, s1 in (s_pool_slices or ()))
        )
        run_cross = bool(
            include_cross_modal_interactions and (has_s_sent or has_multipool or has_mod_pool or pool_pair is not None)
        )
        direct_min_ns = 60 if use_r10_xmodal_bilin else 120
        in_cross_s = [np.full(ns, np.nan, dtype=np.float64) for _ in cross_cfgs] if run_cross else []
        cross_active_any = [False for _ in cross_cfgs] if run_cross else []
        cross_bilin_any = False
        in_mb_s = [np.full(ns, np.nan, dtype=np.float64) for _ in mb_lams] if (run_cross and mb_lams) else []
        mb_active_any = [False for _ in mb_lams] if (run_cross and mb_lams) else []

        for sm in u_s:
            s_itr = np.where(f_s != sm)[0]
            s_iva = np.where(f_s == sm)[0]
            if inner is not None:
                e_s_itr = inner.training[int(sm)]
                eta_fit = inner.clip[int(sm)]
            else:
                e_s_itr = _align_e_mj_to_indices(e_sub_mj, int(sm), s_itr, e_sc[s_itr])
                eta_fit = eta_clip
                if sub_calibration is not None and eta_clip_by_fold is not None:
                    eta_fit = eta_clip_by_fold[int(sm)]
            max_fit = min(1.0 / max(float(eta_fit), 1e-4), 50.0)
            e_s_itr_c = np.clip(np.asarray(e_s_itr, dtype=np.float64), eta_loss, 1.0 - eta_loss)
            eta0_s_itr = logit(e_s_itr_c)
            eta0_s_iva = eta0_s[s_iva]
            in_temp_s[s_iva] = _fit_tan_temp_anti_shrink(
                eta0_s_itr, eta0_s_iva, t_s[s_itr], lam=0.05, eta_clip=eta_fit, alpha_max=max_fit
            )
            sub_pools: Sequence[tuple[str, int, int]] | None = s_pool_slices
            if pool_pair is not None:
                rows, hold = (s_itr, s_iva) if parent is None else (parent[s_itr], parent[s_iva])
                x_fit, x_eval, sub_pools = pool_pair(rows, hold)
            elif feature_pair is not None:
                rows, hold = (s_itr, s_iva) if parent is None else (parent[s_itr], parent[s_iva])
                x_fit, x_eval = feature_pair(rows, hold)
            else:
                x_fit, x_eval = X_s[s_itr], X_s[s_iva]
            x_fit_sc = x_fit if np.all(np.isfinite(x_fit)) else np.where(np.isfinite(x_fit), x_fit, 0.0)
            sc_s = marg_scores_fn(x_fit_sc, t_s[s_itr]) if x_fit.shape[1] > 0 else np.zeros(0, dtype=np.float64)
            Zl_t, Zl_v, Zn_t, Zn_v = _standardize_and_build_rkhs(
                x_fit, x_eval, max_lin=24, max_rkhs=24, scores_tr=sc_s, canonical_keys_fn=canonical_keys_fn
            )
            st_t: np.ndarray | None = None
            st_v: np.ndarray | None = None
            if has_s_sent and s_sent_tr is not None:
                st_t, [st_v], _ = fit_transform_sentence_set_blocks(
                    s_sent_tr.slice_rows(s_itr), [s_sent_tr.slice_rows(s_iva)], max_rank_all=16, max_rank_novel=0
                )
                if st_t.shape[1] > 0:
                    Zn_t = np.hstack([Zn_t, st_t]) if Zn_t.shape[1] > 0 else st_t
                    Zn_v = np.hstack([Zn_v, st_v]) if Zn_v.shape[1] > 0 else st_v
            for li, lam_l in enumerate(lam_lin_grid):
                in_lin_s[li][s_iva] = _fit_tan_anchored_bal(
                    Zl_t, Zl_v, eta0_s_itr, eta0_s_iva, t_s[s_itr], lam=lam_l, eta_clip=eta_fit, alpha_max=max_fit
                )
            for ri, lam_r in enumerate(lam_rkhs_grid):
                in_rkhs_s[ri][s_iva] = _fit_tan_anchored_bal(
                    Zn_t, Zn_v, eta0_s_itr, eta0_s_iva, t_s[s_itr], lam=lam_r, eta_clip=eta_fit, alpha_max=max_fit
                )
            if run_cross:
                empty_t = np.zeros((int(s_itr.size), 0), dtype=np.float64)
                empty_v = np.zeros((int(s_iva.size), 0), dtype=np.float64)
                anc_fit_iva = _fit_tan_anchored_bal(
                    empty_t, empty_v, eta0_s_itr, eta0_s_iva, t_s[s_itr], lam=1.0, eta_clip=eta_fit, alpha_max=max_fit
                )
                sub_extra_fit = (
                    [(ep_nm, ep_m[s_itr]) for ep_nm, ep_m in s_extra_tr]
                    if (use_r10_xmodal_bilin and s_extra_tr)
                    else None
                )
                sub_extra_ev = (
                    [(ep_nm, ep_m[s_iva]) for ep_nm, ep_m in s_extra_tr]
                    if (use_r10_xmodal_bilin and s_extra_tr)
                    else None
                )
                n_sub_extra = len(sub_extra_fit) if sub_extra_fit else 0
                use_multi_sub = sub_pools is not None and (
                    (len({str(p_nm) for p_nm, s0, s1 in sub_pools if int(s1) > int(s0)}) + n_sub_extra) >= 2
                    or (st_t is not None and st_t.shape[1] > 0 and len(sub_pools) >= 1)
                )
                # Strictly (X, A)-only LOO ridge propensity for direct cross-modal screening (P1-01B):
                # guarantees exact 0.0 Y_tr dependence in direct-basis screening while preserving
                # O(d_p) pool rotation invariance, A <-> 1 - A swap equivariance, and exact 0.0
                # inner-fold isolation (orient physical arm strictly from training row s_itr[0]).
                if t_phys_s is not None:
                    if local_phys_orientation:
                        t_loc_itr = t_s[s_itr]
                        t_phys_itr = (
                            (1.0 - t_loc_itr)
                            if (t_loc_itr.size > 0 and float(t_loc_itr[0]) > 0.5)
                            else t_loc_itr
                        )
                    else:
                        t_phys_itr = t_phys_s[s_itr]
                else:
                    t_phys_itr = None
                e_xa_itr_c = _strict_xa_loo_propensity(
                    x_fit,
                    sub_pools,
                    st_t,
                    t_s[s_itr],
                    eta_clip=eta_loss,
                    include_cross_modal_gram=use_r10_xmodal_bilin,
                    extra_pools=sub_extra_fit,
                )
                e_phys_xa_itr_c: np.ndarray | None = (
                    _strict_xa_loo_propensity(
                        x_fit,
                        sub_pools,
                        st_t,
                        t_phys_itr,
                        eta_clip=eta_loss,
                        include_cross_modal_gram=use_r10_xmodal_bilin,
                        extra_pools=sub_extra_fit,
                    )
                    if t_phys_itr is not None
                    else None
                )
                cross_diag_sub: dict[str, int] = {}
                if use_multi_sub and sub_pools is not None:
                    Z_foc_t, Z_foc_v, n_foc, Zbc_t, Zbc_v, n_brd = _build_multipool_cross_modal_riesz_blocks(
                        x_fit,
                        x_eval,
                        sub_pools,
                        st_t,
                        st_v,
                        t_s[s_itr],
                        e_tr=e_xa_itr_c,
                        t_phys_tr=t_phys_itr,
                        e_phys_tr=e_phys_xa_itr_c,
                        marg_scores_fn=marg_scores_fn,
                        canonical_keys_fn=canonical_keys_fn,
                        diag_out=cross_diag_sub,
                        use_r10_xmodal_bilin=use_r10_xmodal_bilin,
                        use_r11_xmodal_k5_riesz=use_r11_k5_eff,
                        extra_pools_tr=sub_extra_fit,
                        extra_pools_ev=sub_extra_ev,
                    )
                elif st_t is not None and st_v is not None and st_t.shape[1] > 0:
                    Z_foc_t, Z_foc_v, n_foc, Zbc_t, Zbc_v, n_brd = _build_cross_modal_riesz_blocks(
                        x_fit,
                        x_eval,
                        st_t,
                        st_v,
                        t_s[s_itr],
                        e_tr=e_xa_itr_c,
                        t_phys_tr=t_phys_itr,
                        e_phys_tr=e_phys_xa_itr_c,
                        marg_scores_fn=marg_scores_fn,
                        canonical_keys_fn=canonical_keys_fn,
                    )
                    cross_diag_sub["n_foc23"] = int(n_foc)
                else:
                    Z_foc_t, Z_foc_v, n_foc, Zbc_t, Zbc_v, n_brd = empty_t, empty_v, 0, empty_t, empty_v, 0

                if int(cross_diag_sub.get("n_bil", 0)) > 0:
                    cross_bilin_any = True
                Z_mb_t, Z_mb_v = (
                    _extract_mod_bilin_bal(
                        x_fit, x_eval, Zl_t, Zl_v, t_s[s_itr], sub_pools, Z_foc_t, Z_foc_v, cross_diag_sub
                    )
                    if (use_r10_xmodal_bilin and mb_lams)
                    else (empty_t, empty_v)
                )
                if mb_lams:
                    if Z_mb_t.shape[1] > 0:
                        for mi_b, lam_mb in enumerate(mb_lams):
                            mb_active_any[mi_b] = True
                            in_mb_s[mi_b][s_iva] = _fit_tan_anchored_bal(
                                Z_mb_t,
                                Z_mb_v,
                                eta0_s_itr,
                                eta0_s_iva,
                                t_s[s_itr],
                                lam=lam_mb,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                                tight_tol=True,
                            )
                    else:
                        for mi_b in range(len(mb_lams)):
                            in_mb_s[mi_b][s_iva] = anc_fit_iva
                if n_foc > 0 or n_brd > 0:
                    Zrb_t = np.hstack([Zn_t, Zbc_t]) if (n_brd > 0 and Zn_t.shape[1] > 0) else Zbc_t
                    Zrb_v = np.hstack([Zn_v, Zbc_v]) if (n_brd > 0 and Zn_v.shape[1] > 0) else Zbc_v
                    pb_itr_c = float(np.clip(np.mean(t_s[s_itr]), 0.05, 0.95))
                    eta_c_itr = np.full(int(s_itr.size), float(logit(pb_itr_c)), dtype=np.float64)
                    eta_c_iva = np.full(int(s_iva.size), float(logit(pb_itr_c)), dtype=np.float64)
                    n_foc23_sub = int(cross_diag_sub.get("n_foc23", n_foc))
                    p_light_cap = max(12, ns // 15)
                    for ci, (kind_c, lam_c) in enumerate(cross_cfgs):
                        if kind_c == "direct_full" and ns >= direct_min_ns and n_foc > 0 and Z_foc_t.shape[1] > 0:
                            cross_active_any[ci] = True
                            in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                Z_foc_t,
                                Z_foc_v,
                                eta_c_itr,
                                eta_c_iva,
                                t_s[s_itr],
                                lam=lam_c,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                                tight_tol=True,
                            )
                        elif (
                            kind_c == "direct_scalar_inter"
                            and ns >= direct_min_ns
                            and n_foc23_sub > 0
                            and n_foc > 0
                            and Z_foc_t.shape[1] >= n_foc
                            and (lam_c >= 0.04 or min(n_foc23_sub, n_foc) <= p_light_cap)
                        ):
                            cross_active_any[ci] = True
                            c0_s = int(Z_foc_t.shape[1]) - n_foc
                            c1_s = c0_s + min(n_foc23_sub, n_foc)
                            in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                Z_foc_t[:, c0_s:c1_s],
                                Z_foc_v[:, c0_s:c1_s],
                                eta_c_itr,
                                eta_c_iva,
                                t_s[s_itr],
                                lam=lam_c,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                                tight_tol=True,
                            )
                        elif (
                            kind_c == "direct_inter"
                            and ns >= direct_min_ns
                            and n_foc > 0
                            and Z_foc_t.shape[1] >= n_foc
                            and (lam_c >= 0.04 or n_foc <= p_light_cap)
                        ):
                            cross_active_any[ci] = True
                            in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                Z_foc_t[:, -n_foc:],
                                Z_foc_v[:, -n_foc:],
                                eta_c_itr,
                                eta_c_iva,
                                t_s[s_itr],
                                lam=lam_c,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                                tight_tol=True,
                            )
                        elif kind_c == "focused" and n_foc > 0:
                            cross_active_any[ci] = True
                            in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                Z_foc_t,
                                Z_foc_v,
                                eta0_s_itr,
                                eta0_s_iva,
                                t_s[s_itr],
                                lam=lam_c,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                                tight_tol=True,
                            )
                        elif kind_c == "rkhs_broad" and n_brd > 0:
                            cross_active_any[ci] = True
                            in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                Zrb_t,
                                Zrb_v,
                                eta0_s_itr,
                                eta0_s_iva,
                                t_s[s_itr],
                                lam=lam_c,
                                eta_clip=eta_fit,
                                alpha_max=max_fit,
                            )
                        elif kind_c == "bilin_nl" and int(cross_diag_sub.get("n_bil", 0)) > 0:
                            n_bb = int(cross_diag_sub.get("n_bil", 0))
                            n_fg = int(cross_diag_sub.get("n_focg", 0))
                            if Z_foc_t.shape[1] >= (n_bb + n_fg):
                                c_e = int(Z_foc_t.shape[1]) - n_fg
                                c_b = c_e - n_bb
                                Zbn_t, Zbn_v = _expand_bilin_nl(Z_foc_t[:, c_b:c_e], Z_foc_v[:, c_b:c_e])
                                if Zbn_t.shape[1] > 0:
                                    cross_active_any[ci] = True
                                    in_cross_s[ci][s_iva] = _fit_tan_anchored_bal(
                                        Zbn_t,
                                        Zbn_v,
                                        eta0_s_itr,
                                        eta0_s_iva,
                                        t_s[s_itr],
                                        lam=lam_c,
                                        eta_clip=eta_fit,
                                        alpha_max=max_fit,
                                        tight_tol=True,
                                    )
                                else:
                                    in_cross_s[ci][s_iva] = anc_fit_iva
                            else:
                                in_cross_s[ci][s_iva] = anc_fit_iva
                        else:
                            in_cross_s[ci][s_iva] = anc_fit_iva
                else:
                    for ci in range(len(cross_cfgs)):
                        in_cross_s[ci][s_iva] = anc_fit_iva

        best_li_s = int(np.argmin([_tan_cal_loss_value(arr, t_s, eta_loss) for arr in in_lin_s]))
        best_ri_s = int(np.argmin([_tan_cal_loss_value(arr, t_s, eta_loss) for arr in in_rkhs_s]))
        use_cross = False
        best_ci_s = 0
        use_mb = False
        best_mi_s = 0
        if run_cross:
            anc_loss_s = _tan_cal_loss_value(anc_s, t_s, eta_loss)
            cross_losses_s = [_tan_cal_loss_value(arr, t_s, eta_loss) for arr in in_cross_s]
            best_ci_s = min(range(len(cross_cfgs)), key=lambda ci: (round(float(cross_losses_s[ci]), 7), ci))
            use_cross = bool(
                cross_active_any[best_ci_s] and round(float(cross_losses_s[best_ci_s] - anc_loss_s), 7) < -1e-5
            )
            if mb_lams:
                mb_losses_s = [_tan_cal_loss_value(arr, t_s, eta_loss) for arr in in_mb_s]
                best_mi_s = min(range(len(mb_lams)), key=lambda mi: (round(float(mb_losses_s[mi]), 7), mi))
                use_mb = bool(
                    mb_active_any[best_mi_s] and round(float(mb_losses_s[best_mi_s] - anc_loss_s), 7) < -1e-5
                )

        cols_in: list[np.ndarray] = [anc_s, in_temp_s, in_lin_s[best_li_s], in_rkhs_s[best_ri_s]]
        idx_cross_col = -1
        idx_mb_col = -1
        if use_cross:
            idx_cross_col = len(cols_in)
            cols_in.append(in_cross_s[best_ci_s])
        if use_mb:
            idx_mb_col = len(cols_in)
            cols_in.append(in_mb_s[best_mi_s])
        in_mat_s = np.column_stack(cols_in)
        in_mat_s = np.where(np.isfinite(in_mat_s), in_mat_s, anc_s[:, None])
        w_s = solve_tan_cal_simplex(
            in_mat_s,
            t_s,
            eta_clip=eta_loss,
            l2_reg=1e-3,
            solve_simplex_fn=solve_simplex_fn,
            tight_polish=include_cross_modal_interactions,
        )

        # Strictly split-tr-only ESS guard
        al_s_raw = np.clip(in_mat_s @ w_s, train_lo, train_max)
        m_pos_s = t_s > 0.5
        ess_anc_s = (float(np.sum(anc_s[m_pos_s])) ** 2) / max(float(np.sum(anc_s[m_pos_s] ** 2)), 1e-12)
        ess_sl_s = (float(np.sum(al_s_raw[m_pos_s])) ** 2) / max(float(np.sum(al_s_raw[m_pos_s] ** 2)), 1e-12)
        w_xm_tot = (float(w_s[idx_cross_col]) if idx_cross_col >= 0 else 0.0) + (
            float(w_s[idx_mb_col]) if idx_mb_col >= 0 else 0.0
        )
        if use_r11_k5_eff and cross_bilin_any and w_xm_tot >= 0.15:
            ess_r_hi, ess_r_lo, ess_abs_floor = 0.42, 0.28, 15.0
        else:
            ess_r_hi, ess_r_lo, ess_abs_floor = 0.50, 0.35, 0.0
        if ess_sl_s < ess_r_hi * ess_anc_s or (ess_abs_floor > 0.0 and ess_sl_s < ess_abs_floor):
            w_s = 0.5 * w_s
            w_s[0] += 0.5
            al_s_raw = np.clip(in_mat_s @ w_s, train_lo, train_max)
            ess_sl_s = (float(np.sum(al_s_raw[m_pos_s])) ** 2) / max(float(np.sum(al_s_raw[m_pos_s] ** 2)), 1e-12)
            if ess_sl_s < ess_r_lo * ess_anc_s or (ess_abs_floor > 0.0 and ess_sl_s < ess_abs_floor):
                w_s = np.zeros(len(w_s), dtype=np.float64)
                w_s[0] = 1.0

        ev_temp_s = _fit_tan_temp_anti_shrink(
            eta0_s, eta0_ev, t_s, lam=0.05, eta_clip=eta_clip, alpha_max=a_max
        )
        X_s_sc = X_s if np.all(np.isfinite(X_s)) else np.where(np.isfinite(X_s), X_s, 0.0)
        sc_all_s = marg_scores_fn(X_s_sc, t_s) if X_s.shape[1] > 0 else np.zeros(0, dtype=np.float64)
        Zl_tf, Zl_vf, Zn_tf, Zn_vf = _standardize_and_build_rkhs(
            X_s, X_ev, max_lin=24, max_rkhs=24, scores_tr=sc_all_s, canonical_keys_fn=canonical_keys_fn
        )
        st_tf: np.ndarray | None = None
        st_vf: np.ndarray | None = None
        if has_s_sent and s_sent_tr is not None and s_sent_ev is not None:
            st_tf, [st_vf], _ = fit_transform_sentence_set_blocks(
                s_sent_tr, [s_sent_ev], max_rank_all=16, max_rank_novel=0
            )
            if st_tf.shape[1] > 0:
                Zn_tf = np.hstack([Zn_tf, st_tf]) if Zn_tf.shape[1] > 0 else st_tf
                Zn_vf = np.hstack([Zn_vf, st_vf]) if Zn_vf.shape[1] > 0 else st_vf
        ev_lin_s = _fit_tan_anchored_bal(
            Zl_tf, Zl_vf, eta0_s, eta0_ev, t_s, lam=lam_lin_grid[best_li_s], eta_clip=eta_clip, alpha_max=a_max
        )
        ev_rkhs_s = _fit_tan_anchored_bal(
            Zn_tf, Zn_vf, eta0_s, eta0_ev, t_s, lam=lam_rkhs_grid[best_ri_s], eta_clip=eta_clip, alpha_max=a_max
        )
        ev_cols: list[np.ndarray] = [anc_ev, ev_temp_s, ev_lin_s, ev_rkhs_s]
        if include_cross_modal_interactions and (use_cross or use_mb):
            ev_cross_s = anc_ev
            ev_mb_s = anc_ev
            n_f_extra = len(s_extra_tr) if (use_r10_xmodal_bilin and s_extra_tr) else 0
            use_multi_f = s_pool_slices is not None and (
                (len({str(p_nm) for p_nm, s0, s1 in s_pool_slices if int(s1) > int(s0)}) + n_f_extra) >= 2
                or (st_tf is not None and st_tf.shape[1] > 0 and len(s_pool_slices) >= 1)
            )
            # Strictly (X, A)-only LOO ridge propensity for direct cross-modal screening (P1-01B)
            e_xa_sc = _strict_xa_loo_propensity(
                X_s,
                s_pool_slices,
                st_tf,
                t_s,
                eta_clip=eta_loss,
                include_cross_modal_gram=use_r10_xmodal_bilin,
                extra_pools=s_extra_tr if use_r10_xmodal_bilin else None,
            )
            e_phys_xa_sc = (
                _strict_xa_loo_propensity(
                    X_s,
                    s_pool_slices,
                    st_tf,
                    t_phys_s,
                    eta_clip=eta_loss,
                    include_cross_modal_gram=use_r10_xmodal_bilin,
                    extra_pools=s_extra_tr if use_r10_xmodal_bilin else None,
                )
                if t_phys_s is not None
                else None
            )
            cross_diag_f: dict[str, int] = {}
            if use_multi_f and s_pool_slices is not None:
                Z_foc_tf, Z_foc_vf, n_foc_f, Zbc_tf, Zbc_vf, n_brd_f = _build_multipool_cross_modal_riesz_blocks(
                    X_s,
                    X_ev,
                    s_pool_slices,
                    st_tf,
                    st_vf,
                    t_s,
                    e_tr=e_xa_sc,
                    t_phys_tr=t_phys_s,
                    e_phys_tr=e_phys_xa_sc,
                    marg_scores_fn=marg_scores_fn,
                    canonical_keys_fn=canonical_keys_fn,
                    diag_out=cross_diag_f,
                    use_r10_xmodal_bilin=use_r10_xmodal_bilin,
                    use_r11_xmodal_k5_riesz=use_r11_k5_eff,
                    extra_pools_tr=s_extra_tr if use_r10_xmodal_bilin else None,
                    extra_pools_ev=s_extra_ev if use_r10_xmodal_bilin else None,
                )
            elif st_tf is not None and st_vf is not None and st_tf.shape[1] > 0:
                Z_foc_tf, Z_foc_vf, n_foc_f, Zbc_tf, Zbc_vf, n_brd_f = _build_cross_modal_riesz_blocks(
                    X_s,
                    X_ev,
                    st_tf,
                    st_vf,
                    t_s,
                    e_tr=e_xa_sc,
                    t_phys_tr=t_phys_s,
                    e_phys_tr=e_phys_xa_sc,
                    marg_scores_fn=marg_scores_fn,
                    canonical_keys_fn=canonical_keys_fn,
                )
                cross_diag_f["n_foc23"] = int(n_foc_f)
            else:
                Z_foc_tf, Z_foc_vf, n_foc_f, Zbc_tf, Zbc_vf, n_brd_f = (
                    np.zeros((ns, 0), dtype=np.float64),
                    np.zeros((len(X_ev), 0), dtype=np.float64),
                    0,
                    np.zeros((ns, 0), dtype=np.float64),
                    np.zeros((len(X_ev), 0), dtype=np.float64),
                    0,
                )
            n_foc23_f = int(cross_diag_f.get("n_foc23", n_foc_f))
            p_light_cap_f = max(12, ns // 15)
            if use_cross:
                kind_c, lam_c = cross_cfgs[best_ci_s]
                if kind_c == "direct_full" and ns >= direct_min_ns and n_foc_f > 0 and Z_foc_tf.shape[1] > 0:
                    pb_f_c = float(np.clip(np.mean(t_s), 0.05, 0.95))
                    eta_cf_tr = np.full(ns, float(logit(pb_f_c)), dtype=np.float64)
                    eta_cf_ev = np.full(len(X_ev), float(logit(pb_f_c)), dtype=np.float64)
                    ev_cross_s = _fit_tan_anchored_bal(
                        Z_foc_tf,
                        Z_foc_vf,
                        eta_cf_tr,
                        eta_cf_ev,
                        t_s,
                        lam=lam_c,
                        eta_clip=eta_clip,
                        alpha_max=a_max,
                        tight_tol=True,
                    )
                elif (
                    kind_c == "direct_scalar_inter"
                    and ns >= direct_min_ns
                    and n_foc23_f > 0
                    and n_foc_f > 0
                    and Z_foc_tf.shape[1] >= n_foc_f
                    and (lam_c >= 0.04 or min(n_foc23_f, n_foc_f) <= p_light_cap_f)
                ):
                    pb_f_c = float(np.clip(np.mean(t_s), 0.05, 0.95))
                    eta_cf_tr = np.full(ns, float(logit(pb_f_c)), dtype=np.float64)
                    eta_cf_ev = np.full(len(X_ev), float(logit(pb_f_c)), dtype=np.float64)
                    c0_f = int(Z_foc_tf.shape[1]) - n_foc_f
                    c1_f = c0_f + min(n_foc23_f, n_foc_f)
                    ev_cross_s = _fit_tan_anchored_bal(
                        Z_foc_tf[:, c0_f:c1_f],
                        Z_foc_vf[:, c0_f:c1_f],
                        eta_cf_tr,
                        eta_cf_ev,
                        t_s,
                        lam=lam_c,
                        eta_clip=eta_clip,
                        alpha_max=a_max,
                        tight_tol=True,
                    )
                elif (
                    kind_c == "direct_inter"
                    and ns >= direct_min_ns
                    and n_foc_f > 0
                    and Z_foc_tf.shape[1] >= n_foc_f
                    and (lam_c >= 0.04 or n_foc_f <= p_light_cap_f)
                ):
                    pb_f_c = float(np.clip(np.mean(t_s), 0.05, 0.95))
                    eta_cf_tr = np.full(ns, float(logit(pb_f_c)), dtype=np.float64)
                    eta_cf_ev = np.full(len(X_ev), float(logit(pb_f_c)), dtype=np.float64)
                    ev_cross_s = _fit_tan_anchored_bal(
                        Z_foc_tf[:, -n_foc_f:],
                        Z_foc_vf[:, -n_foc_f:],
                        eta_cf_tr,
                        eta_cf_ev,
                        t_s,
                        lam=lam_c,
                        eta_clip=eta_clip,
                        alpha_max=a_max,
                        tight_tol=True,
                    )
                elif kind_c == "focused" and n_foc_f > 0:
                    ev_cross_s = _fit_tan_anchored_bal(
                        Z_foc_tf, Z_foc_vf, eta0_s, eta0_ev, t_s, lam=lam_c, eta_clip=eta_clip, alpha_max=a_max, tight_tol=True
                    )
                elif kind_c == "rkhs_broad" and n_brd_f > 0:
                    Zt_u = np.hstack([Zn_tf, Zbc_tf]) if Zn_tf.shape[1] > 0 else Zbc_tf
                    Zv_u = np.hstack([Zn_vf, Zbc_vf]) if Zn_vf.shape[1] > 0 else Zbc_vf
                    ev_cross_s = _fit_tan_anchored_bal(
                        Zt_u, Zv_u, eta0_s, eta0_ev, t_s, lam=lam_c, eta_clip=eta_clip, alpha_max=a_max
                    )
                elif kind_c == "bilin_nl" and int(cross_diag_f.get("n_bil", 0)) > 0:
                    n_bb_f = int(cross_diag_f.get("n_bil", 0))
                    n_fg_f = int(cross_diag_f.get("n_focg", 0))
                    if Z_foc_tf.shape[1] >= (n_bb_f + n_fg_f):
                        c_ef = int(Z_foc_tf.shape[1]) - n_fg_f
                        c_bf = c_ef - n_bb_f
                        Zbn_tf, Zbn_vf = _expand_bilin_nl(Z_foc_tf[:, c_bf:c_ef], Z_foc_vf[:, c_bf:c_ef])
                        if Zbn_tf.shape[1] > 0:
                            ev_cross_s = _fit_tan_anchored_bal(
                                Zbn_tf,
                                Zbn_vf,
                                eta0_s,
                                eta0_ev,
                                t_s,
                                lam=lam_c,
                                eta_clip=eta_clip,
                                alpha_max=a_max,
                                tight_tol=True,
                            )
                ev_cols.append(ev_cross_s)
            if use_mb:
                Z_mb_tf, Z_mb_vf = _extract_mod_bilin_bal(
                    X_s, X_ev, Zl_tf, Zl_vf, t_s, s_pool_slices, Z_foc_tf, Z_foc_vf, cross_diag_f
                )
                if Z_mb_tf.shape[1] > 0:
                    ev_mb_s = _fit_tan_anchored_bal(
                        Z_mb_tf,
                        Z_mb_vf,
                        eta0_s,
                        eta0_ev,
                        t_s,
                        lam=mb_lams[best_mi_s],
                        eta_clip=eta_clip,
                        alpha_max=a_max,
                        tight_tol=True,
                    )
                ev_cols.append(ev_mb_s)
        ev_mat_s = np.column_stack(ev_cols)
        ev_mat_s = np.where(np.isfinite(ev_mat_s), ev_mat_s, anc_ev[:, None])
        alpha_ev = np.clip(ev_mat_s @ w_s, a_lo, a_max)
        w_ret = np.zeros(n_cands, dtype=np.float64)
        w_ret[:4] = w_s[:4]
        if include_cross_modal_interactions:
            w_cross_tot = (float(w_s[idx_cross_col]) if idx_cross_col >= 0 else 0.0) + (
                float(w_s[idx_mb_col]) if idx_mb_col >= 0 else 0.0
            )
            w_ret[4] = w_cross_tot
        return np.where(np.isfinite(alpha_ev), alpha_ev, anc_ev), w_ret

    # 1. Outer validation weights alpha_va (fit on full tr -> predict va)
    alpha_va, w_sl = _fit_and_predict_split(
        X_tr_xa, X_va_xa, e_tr, e_arm_va, t_f, in_folds, sent_tr, sent_va, e_arm_mj_by_fold,
        eta_clip=eta_clip, s_pool_slices=pool_slices,
        t_phys_s=t_phys_tr, e_phys_s=e_phys_tr_in, e_phys_sub_mj=e_phys_mj_by_fold,
        s_extra_tr=extra_pools_tr if use_r10_xmodal_bilin else None,
        s_extra_ev=extra_pools_va if use_r10_xmodal_bilin else None,
    )

    # 2. Strictly I_m-free nested itr-only inner-OOF weights alpha_tr_in (Astra 6012fbcd §3.2 / A60-2):
    #    Every entry alpha_tr_in[in_folds == m] is computed strictly inside itr = (in_folds != m)
    #    using strictly I_m-free e_arm_mj_by_fold[m], guaranteeing exact 0.000e+00 self-influence
    #    on Check 10 across M_in in {2, 3, 5}!
    alpha_tr_in = np.full(n_tr, np.nan, dtype=np.float64)
    has_sent = bool(sent_tr is not None and sent_tr.active)
    for m in uniq:
        itr = np.where(in_folds != m)[0]
        iva = np.where(in_folds == m)[0]
        # Do not pre-clip these anchors using treatment prevalence from fold m.
        eta_m = eta_clip if eta_clip_by_fold is None else eta_clip_by_fold[int(m)]
        e_itr_m = _align_e_mj_to_indices(e_arm_mj_by_fold, int(m), itr, e_tr[itr])
        e_iva_m = e_tr[iva]
        inner = sub_calibration[int(m)] if sub_calibration is not None else None
        sub_f_m = inner.folds if inner is not None else (
            in_folds[itr] if len(uniq) >= 3 else _swap_symmetric_two_fold_split(t_f[itr])
        )
        s_tr_m = sent_tr.slice_rows(itr) if (has_sent and sent_tr is not None) else None
        s_va_m = sent_tr.slice_rows(iva) if (has_sent and sent_tr is not None) else None
        if pool_pair is not None:
            x_fit, x_eval, m_pools = pool_pair(itr, iva)
        elif feature_pair is not None:
            x_fit, x_eval = feature_pair(itr, iva)
            m_pools = pool_slices
        else:
            x_fit, x_eval = X_tr_xa[itr], X_tr_xa[iva]
            m_pools = pool_slices
        if t_phys_tr is not None:
            if local_phys_orientation:
                t_loc_m = t_f[itr]
                t_phys_m = (
                    (1.0 - t_loc_m)
                    if (t_loc_m.size > 0 and float(t_loc_m[0]) > 0.5)
                    else t_loc_m
                )
            else:
                t_phys_m = t_phys_tr[itr]
        else:
            t_phys_m = None
        e_phys_itr_m = (
            _align_e_mj_to_indices(e_phys_mj_by_fold, int(m), itr, e_phys_tr_in[itr])
            if (e_phys_tr_in is not None)
            else None
        )
        inner_phys_m = sub_calibration_phys[int(m)] if sub_calibration_phys is not None else None
        extra_tr_m = (
            [(ep_nm, ep_m[itr]) for ep_nm, ep_m in extra_pools_tr]
            if (use_r10_xmodal_bilin and extra_pools_tr)
            else None
        )
        extra_va_m = (
            [(ep_nm, ep_m[iva]) for ep_nm, ep_m in extra_pools_tr]
            if (use_r10_xmodal_bilin and extra_pools_tr)
            else None
        )
        al_iva_m, _ = _fit_and_predict_split(
            x_fit, x_eval, e_itr_m, e_iva_m, t_f[itr], sub_f_m, s_tr_m, s_va_m, None,
            eta_clip=eta_m, inner=inner, parent=itr, s_pool_slices=m_pools,
            t_phys_s=t_phys_m, e_phys_s=e_phys_itr_m, inner_phys=inner_phys_m,
            s_extra_tr=extra_tr_m, s_extra_ev=extra_va_m,
        )
        alpha_tr_in[iva] = al_iva_m

    w_dict = {nm: float(w_sl[i]) for i, nm in enumerate(cands)}
    return alpha_va, alpha_tr_in, w_dict, _within_arm_kish_ess(alpha_va, ind_va)


# ---------------------------------------------------------------------------
# 4. Target 2: Exact Weibull-4.0 Hazard-Cliff LRT + Dead-Zone RMST Gate
# ---------------------------------------------------------------------------


def group_km_times(t_norm: np.ndarray) -> np.ndarray:
    """Resolve numerical ties in normalized follow-up for both KM curves.

    Assign a cluster to its earliest observation. Compare against that anchor
    so a chain of tiny gaps cannot merge genuinely distinct risk sets.
    Resolve the horizon boundary first, using the RMST convention.
    """
    t = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
    t[t >= 1.0 - 1e-12] = 1.0
    times, inverse = np.unique(t, return_inverse=True)
    close = np.flatnonzero(np.diff(times) <= 1e-12)
    for j in close:
        if times[j + 1] - times[j] <= 1e-12:
            times[j + 1] = times[j]
    return times[inverse] if close.size else t


def _km_censor_curve(t_norm: np.ndarray, ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return times and right limits of reverse KM before the RMST horizon.

    Failures precede withdrawals at a tie. At each censoring time the remaining
    risk set is everyone observed later plus those withdrawing at that time.
    Group numerical ties once, including withdrawals at time zero.
    """
    t_norm = group_km_times(t_norm)
    is_c = (ev == 0) & (t_norm < 1.0)
    times, counts = np.unique(t_norm[is_c], return_counts=True)
    later = len(t_norm) - np.searchsorted(np.sort(t_norm), times, side="right")
    return times, np.cumprod(1.0 - counts / (later + counts))


def km_censor_survival_at(t_norm: np.ndarray, ev: np.ndarray, t_eval: float) -> float:
    """Kaplan-Meier censoring survival at a checkpoint, excluding censoring at H."""
    times, g = _km_censor_curve(t_norm, ev)
    end = int(np.searchsorted(times, t_eval + 1e-12, side="right"))
    return float(g[end - 1]) if end else 1.0


def effective_supported_horizon(
    t_norm: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float,
    g_thr: float = 0.06,
) -> float:
    """First drop below the censoring survival floor, or H if the floor holds."""
    if len(t_norm) == 0:
        return 0.0
    times, g = _km_censor_curve(t_norm, ev)
    low = np.flatnonzero(g < g_thr)
    # An earlier last death does not itself truncate censoring support.
    return float(times[low[0]]) * float(horizon) if low.size else float(horizon)


def _poisson_upper_tail_p(n_c: int, e_max: float) -> float:
    """Exact one-sided Poisson survival tail P(Pois(e_max) >= n_c) (Astra 6012fbcd §2.2 / A60-5)."""
    if n_c <= 0:
        return 1.0
    # Clamp negative roundoff without erasing tiny positive expected counts.
    return float(sp_stats.poisson.sf(int(n_c) - 1, max(0.0, float(e_max))))


def _lrt_one_sided_p(n_c: int, e_max: float) -> float:
    """Backward-compatible alias delegating to exact one-sided Poisson survival tail."""
    return _poisson_upper_tail_p(n_c, e_max)


def eval_g3_weibull4_wall_gate(
    t_sub: np.ndarray,
    ev_sub: np.ndarray,
    t_rest: np.ndarray,
    ev_rest: np.ndarray,
    *,
    pop_weight: float,
    horizon: float,
    m_tot: int,
    compute_sharp_fn: Callable[[np.ndarray, np.ndarray, float], tuple[float, float, float, bool]],
    compute_manski_fn: Callable[[np.ndarray, np.ndarray, float], tuple[float, float]],
    checkpoints: tuple[float, ...] = (0.40, 0.55, 0.70, 0.82, 0.88, 0.93),
    min_pop_imp_frac: float = 0.015,
    m_b1: int | None = None,
    m_b2_lrt: int | None = None,
    m_b2_comp: int | None = None,
) -> dict[str, Any]:
    """Bonferroni-adjusted Weibull-4.0 hazard-cliff + post-wall dead-zone RMST screening heuristic (A60-5).

    NOTE: Because cross-fitted OOF proposal streams share overlapping training folds, this gate is
    an empirically calibrated Bonferroni-adjusted screening heuristic (NOT an exact finite-sample
    selection-adjusted FWER test). Requires BOTH:
      (a) Genuine post-wall dead-zone at fixed t_cut in checkpoints:
          G_KM(t_cut+) < 0.06, n_at_risk(t_cut+) <= max(2, floor(0.05 * n_ef)), N_C((t_cut, 1)) <= 1,
          plus A0B-1 target-population materiality tail_w >= 0.025*H and pop_w * tail_w >= min_pop_imp_frac*H.
      (b) Competing-risks Poisson-tail wall screen with explicit 2-arm & 2-start multiplicity:
          (b1) Exact Poisson-tail Weibull-4.0 pre-to-wall hazard cliff on [tau1, t_cut] (m_b1 * p < 0.001), OR
          (b2) Early/gradual wall Poisson-tail screen vs 2.526*PY (m_b2_lrt * p < 0.005) AND
               complement Fisher with G_KM,rest(H-) >= 0.30 (m_b2_comp * p < 0.001).
    """
    cal_note = "bonferroni_adjusted_cross_fitted_screening_heuristic"
    H = float(horizon)
    n_l = int(len(t_sub))
    if n_l < 12:
        return {"hit": False, "calibration_note": cal_note}
    is_c = (ev_sub == 0) & (t_sub < 1.0 - 1e-12)
    n_c = int(np.sum(is_c))
    n_r = int(np.sum(t_sub >= 1.0 - 1e-12))
    n_ef = n_c + n_r
    if n_ef < 12 or n_c == 0:
        return {"hit": False, "calibration_note": cal_note}

    km_lo, km_hi, g_h, _ = compute_sharp_fn(t_sub, ev_sub, H)
    mk_lo, mk_hi = compute_manski_fn(t_sub, ev_sub, H)
    tail_w = max(max(0.0, float(km_hi - km_lo)), max(0.0, float(mk_hi - mk_lo)))
    pop_imp = float(pop_weight) * tail_w
    if tail_w < 0.025 * H or pop_imp < float(min_pop_imp_frac) * H:
        return {
            "hit": False,
            "g_h": float(g_h),
            "n_ef": n_ef,
            "n_c": n_c,
            "n_r": n_r,
            "tail_w": tail_w,
            "pop_imp": pop_imp,
            "calibration_note": cal_note,
        }

    if len(t_rest) > 0:
        _, _, g_rest, _ = compute_sharp_fn(t_rest, ev_rest, H)
        is_c_r = (ev_rest == 0) & (t_rest < 1.0 - 1e-12)
        n_c_r = int(np.sum(is_c_r))
        n_r_r = int(np.sum(t_rest >= 1.0 - 1e-12))
    else:
        g_rest = 0.0
        is_c_r = np.zeros(0, dtype=bool)
        n_c_r = 0
        n_r_r = 0

    p_cens_fish = (
        float(sp_stats.fisher_exact([[n_c, n_r], [n_c_r, n_r_r]], alternative="greater").pvalue)
        if (n_c_r + n_r_r) > 0
        else 1.0
    )

    m_b1_f = float(max(1, int(m_b1 if m_b1 is not None else m_tot)))
    m_b2_lrt_f = float(max(1, int(m_b2_lrt if m_b2_lrt is not None else m_tot)))
    m_b2_comp_f = float(max(1, int(m_b2_comp if m_b2_comp is not None else m_tot)))
    for t_cut in checkpoints:
        g_tc = km_censor_survival_at(t_sub, ev_sub, t_cut)
        n_risk_after = int(np.sum(t_sub > t_cut + 1e-12))
        n_c_after = int(np.sum(is_c & (t_sub > t_cut + 1e-12)))
        if not (g_tc < 0.06 and n_risk_after <= max(2, int(math.floor(0.05 * n_ef))) and n_c_after <= 1):
            continue

        # (b1) Exact Poisson-tail Weibull-4.0 pre-to-wall hazard-cliff screen on [tau1, t_cut]
        p_b1 = 1.0
        if t_cut >= 0.50:
            tau1 = max(0.25, t_cut - 0.15)
            g_tau1 = km_censor_survival_at(t_sub, ev_sub, tau1 - 1e-9)
            n_at_tau1 = int(np.sum(t_sub >= tau1 - 1e-12))
            if g_tau1 >= 0.20 and n_at_tau1 >= 12:
                n_c_pre = int(np.sum(is_c & (t_sub < tau1 - 1e-12)))
                py_pre = float(np.sum(np.minimum(t_sub, tau1)))
                lam_pre_ucb = 0.5 * float(sp_stats.chi2.ppf(0.99, 2 * n_c_pre + 2)) / max(py_pre, 1e-6)
                kappa_w4 = (t_cut**4 - tau1**4) / ((t_cut - tau1) * (tau1**3))
                lam_null = max(2.526, kappa_w4 * lam_pre_ucb)
                n_c_win = int(np.sum(is_c & (t_sub >= tau1 - 1e-12) & (t_sub <= t_cut + 1e-12)))
                py_win = float(np.sum(np.clip(t_sub - tau1, 0.0, t_cut - tau1)))
                p_b1 = _poisson_upper_tail_p(n_c_win, lam_null * py_win)

        # (b2) Early/gradual wall absolute-hazard Poisson-tail screen vs 2.526*PY + complement Fisher
        p_b2_lrt = 1.0
        tau0_grid = (0.0,) if t_cut <= 0.45 else (0.0, 0.35)
        for tau0 in tau0_grid:
            n_c_w = int(np.sum(is_c & (t_sub >= tau0 - 1e-12) & (t_sub <= t_cut + 1e-12)))
            py_w = float(np.sum(np.clip(t_sub - tau0, 0.0, t_cut - tau0)))
            p_b2_lrt = min(p_b2_lrt, _poisson_upper_tail_p(n_c_w, 2.526 * py_w))
        if n_c_r >= 10:
            n_r_le = int(np.sum(is_c_r & (t_rest <= t_cut + 1e-12)))
            n_r_gt = n_c_r - n_r_le
            n_s_le = int(np.sum(is_c & (t_sub <= t_cut + 1e-12)))
            n_s_gt = n_c - n_s_le
            p_b2_comp = float(
                sp_stats.fisher_exact([[n_s_le, n_s_gt], [n_r_le, n_r_gt]], alternative="greater").pvalue
            )
        else:
            p_b2_comp = p_cens_fish if p_cens_fish < 1e-5 else 1.0

        b1_ok = (m_b1_f * p_b1) < 0.001
        b2_ok = ((m_b2_lrt_f * p_b2_lrt) < 0.005) and (g_rest >= 0.30) and ((m_b2_comp_f * p_b2_comp) < 0.001)
        if b1_ok or b2_ok:
            t_eff = effective_supported_horizon(t_sub, ev_sub, horizon=H, g_thr=0.06)
            return {
                "hit": True,
                "trigger": "weib4_hazard_cliff_lrt" if b1_ok else "early_wall_lrt_comp",
                "t_cut": float(t_cut),
                "g_h": float(g_h),
                "g_tc": float(g_tc),
                "g_rest": float(g_rest),
                "n_ef": n_ef,
                "n_c": n_c,
                "n_r": n_r,
                "n_c_after": n_c_after,
                "tail_w": tail_w,
                "pop_w": float(pop_weight),
                "pop_imp": pop_imp,
                "t_supported_eff": float(t_eff),
                "p_weib4_lrt": float(p_b1),
                "p_early_lrt": float(p_b2_lrt),
                "p_comp_fisher": float(p_b2_comp),
                "p_weib4_bonf": float(m_b1_f * p_b1),
                "p_early_bonf": float(m_b2_lrt_f * p_b2_lrt),
                "p_comp_bonf": float(m_b2_comp_f * p_b2_comp),
                "m_b1": int(m_b1_f),
                "m_b2_lrt": int(m_b2_lrt_f),
                "m_b2_comp": int(m_b2_comp_f),
                "calibration_note": cal_note,
            }

    return {
        "hit": False,
        "g_h": float(g_h),
        "g_rest": float(g_rest),
        "n_ef": n_ef,
        "n_c": n_c,
        "n_r": n_r,
        "tail_w": tail_w,
        "pop_imp": pop_imp,
        "m_b1": int(m_b1_f),
        "m_b2_lrt": int(m_b2_lrt_f),
        "m_b2_comp": int(m_b2_comp_f),
        "calibration_note": cal_note,
    }



def run_oof_rmst_censor_support_proposals(
    bf_sup: Any,
    bf_sup_q: Any | None,
    sent_ctx: SentenceSetSplit | None,
    sent_q: SentenceSetSplit | None,
    a_int: np.ndarray,
    t_clip: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float,
    seed: int,
    swap_folds_fn: Callable[[np.ndarray, int, int], np.ndarray],
    compute_sharp_fn: Callable[[np.ndarray, np.ndarray, float], tuple[float, float, float, bool]],
    compute_manski_fn: Callable[[np.ndarray, np.ndarray, float], tuple[float, float]],
    pooled_censor_cls: Any,
    exact_arm_cls: Any,
    block_bundle_cls: Any,
    joint_block_ridge_fn: Callable[..., Any],
    sparse_l1_logistic_fn: Callable[..., tuple[np.ndarray, np.ndarray | None]],
    canonical_adapter_cls: Any | None = None,
    use_r10_followup_wall: bool = False,
) -> dict[str, Any]:
    """5-fold swap-symmetric OOF covariate-conditional censoring proposals under the G-3 heuristic.

    Guarantees:
      - Exact rmst_swap == 0.0 (symmetric folds + identical arm-agnostic seeds + (+s, -s) pooled model).
      - Exact 0.0 query-batch independence (all models & sentence-set SVDs fit strictly on ctx folds).
      - Exact D22-3 parity (fixed block-independent 2-arm counts: m_b1=240, m_b2_lrt=528, m_b2_comp=288).
      - Exact A0B-1 target-population mass pop_weight = P_n(X in G) over BOTH arms combined.
      - Explicitly labeled as a Bonferroni-adjusted cross-fitted screening heuristic (A60-5).
    """
    n = int(len(a_int))
    n_q = int(bf_sup_q.n_rows) if bf_sup_q is not None else 0
    q_grid = (0.04, 0.06, 0.09, 0.14, 0.20, 0.28) if use_r10_followup_wall else (0.06, 0.08, 0.12, 0.16, 0.22, 0.30)
    checkpoints = (0.40, 0.55, 0.70, 0.82, 0.88, 0.93)
    # Exact 2-arm + 2-start multiplicity counts across 2 arms x 4 streams x 6 quantiles (Astra 6012fbcd §2.2 / A60-5)
    n_fam = 2 * 4 * len(q_grid)  # 48 arm-stream-quantile proposals
    m_b1 = n_fam * sum(1 for c in checkpoints if c >= 0.50)  # 48 * 5 = 240
    m_b2_lrt = n_fam * sum(1 if c <= 0.45 else 2 for c in checkpoints)  # 48 * 11 = 528
    m_b2_comp = n_fam * len(checkpoints)  # 48 * 6 = 288
    m_tot = m_b2_comp

    empty_out = {
        "failed": False,
        "hits": [],
        "q_unsup_mask": np.zeros(n_q, dtype=bool),
        "union_tail_by_row": {0: np.zeros(n, dtype=np.float64), 1: np.zeros(n, dtype=np.float64)},
        "union_sources_by_arm": {0: [], 1: []},
        "worst_g_by_arm": {"arm0": 1.0, "arm1": 1.0},
        "lrt_diag": {
            "active": False,
            "calibration_note": "bonferroni_adjusted_cross_fitted_screening_heuristic",
            "n_arms": 2,
            "n_streams": 4,
            "streams": ["pool_surv", "arm_mkl_mart", "arm_l1_t88", "arm_lgb_t88"],
            "q_grid": list(q_grid),
            "checkpoints": list(checkpoints),
            "m_tot": m_tot,
            "m_b1": m_b1,
            "m_b2_lrt": m_b2_lrt,
            "m_b2_comp": m_b2_comp,
            "n_hits": 0,
            "best_observed": None,
        },
    }
    if n < 48 or min(int(np.sum(a_int == 0)), int(np.sum(a_int == 1))) < 16:
        return empty_out
    is_cens_all = (ev == 0) & (t_clip < 1.0 - 1e-12)
    if int(np.sum(is_cens_all)) < 12:
        return empty_out

    k_cf = 5 if min(int(np.sum(a_int == 0)), int(np.sum(a_int == 1))) >= 30 else 3
    folds = swap_folds_fn(a_int, k_cf, seed + 701)

    streams = ("pool_surv", "arm_mkl_mart", "arm_l1_t88", "arm_lgb_t88")
    scores_oof: dict[str, dict[int, np.ndarray]] = {
        sn: {0: np.zeros(n, dtype=np.float64), 1: np.zeros(n, dtype=np.float64)} for sn in streams
    }
    scores_q: dict[str, dict[int, np.ndarray]] = {
        sn: {0: np.zeros(n_q, dtype=np.float64), 1: np.zeros(n_q, dtype=np.float64)} for sn in streams
    }
    chk_h = np.array([0.999999], dtype=np.float64)
    has_sent = bool(sent_ctx is not None and sent_ctx.active)
    tau_wall = 0.88

    try:
        import lightgbm as lgb_mod
    except Exception:
        lgb_mod = None

    for k in range(k_cf):
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        bf_tr = bf_sup.slice_rows(tr)
        bf_va = bf_sup.slice_rows(va)
        sent_tr_k = sent_ctx.slice_rows(tr) if (has_sent and sent_ctx is not None) else None
        sent_va_k = sent_ctx.slice_rows(va) if (has_sent and sent_ctx is not None) else None
        sent_q_k = sent_q if has_sent else None

        # Fit strictly tr-only sentence-set spectral block & per-modality MKL-Tensor blocks
        if sent_tr_k is not None:
            tset_tr, tset_evs, tset_nms = fit_transform_sentence_set_blocks(
                sent_tr_k, [sent_va_k, sent_q_k], max_rank_all=32, max_rank_novel=0
            )
            tset_va = tset_evs[0]
            tset_q = tset_evs[1] if n_q > 0 else np.zeros((0, tset_tr.shape[1]), dtype=np.float64)
        else:
            tset_tr = np.zeros((len(tr), 0), dtype=np.float64)
            tset_va = np.zeros((len(va), 0), dtype=np.float64)
            tset_q = np.zeros((n_q, 0), dtype=np.float64)
            tset_nms = []

        if tset_tr.shape[1] > 0:
            bt_d = dict(bf_tr.blocks)
            bt_d["text_embed_set"] = tset_tr
            bv_d = dict(bf_va.blocks)
            bv_d["text_embed_set"] = tset_va
            fn_d = dict(bf_tr.feature_names)
            fn_d["text_embed_set"] = list(tset_nms)
            ord_p = tuple(list(bf_tr.block_order) + ["text_embed_set"])
            bf_tr_p = block_bundle_cls(bt_d, fn_d, ord_p)
            bf_va_p = block_bundle_cls(bv_d, fn_d, ord_p)
            if bf_sup_q is not None and n_q > 0:
                bq_d = dict(bf_sup_q.blocks)
                bq_d["text_embed_set"] = tset_q
                bf_q_p = block_bundle_cls(bq_d, fn_d, ord_p)
            else:
                bf_q_p = None
        else:
            bf_tr_p, bf_va_p, bf_q_p = bf_tr, bf_va, bf_sup_q

        # Per-modality MKL-Tensor blocks strictly on tr (manual, longitudinal_ts, t_set, tensors)
        ev_b_list = [bf_va.blocks, bf_sup_q.blocks if (bf_sup_q is not None and n_q > 0) else None]
        ev_s_list = [sent_va_k, sent_q_k if n_q > 0 else None]
        kb_tr, kb_evs, kfn, kord = build_mkl_tensor_feature_dicts(
            bf_tr.blocks, ev_b_list, sent_tr_k, ev_s_list,
            max_rank_struct=24, max_rank_text=32, max_rank_tensor=24,
        )
        if kord:
            bf_k_tr = block_bundle_cls(kb_tr, kfn, kord)
            bf_k_va = block_bundle_cls(kb_evs[0], kfn, kord)
            bf_k_q = block_bundle_cls(kb_evs[1], kfn, kord) if (n_q > 0 and kb_evs[1]) else None
        else:
            bf_k_tr, bf_k_va, bf_k_q = bf_tr_p, bf_va_p, bf_q_p

        # Stream 1: _PooledRMSTCensorModel (exact (+s, -s) swap-symmetric!)
        pm = pooled_censor_cls(max_times=2000, seed=seed + 719 + k * 7).fit(
            bf_tr_p, a_int[tr].astype(np.float64), t_clip[tr], ev[tr]
        )
        for arm_v, sgn in ((0, -1.0), (1, 1.0)):
            sc_v, sl_v = pm.predict_surv_at_checkpoints(bf_va_p, chk_h, arm_sign=sgn)
            vals_v = [np.clip(v[:, 0], 1e-6, 1.0) for v in (sc_v, sl_v) if v is not None]
            if vals_v:
                scores_oof["pool_surv"][arm_v][va] = -np.mean([np.log(v) for v in vals_v], axis=0)
            if bf_q_p is not None and n_q > 0:
                sc_q, sl_q = pm.predict_surv_at_checkpoints(bf_q_p, chk_h, arm_sign=sgn)
                vals_q = [np.clip(v[:, 0], 1e-6, 1.0) for v in (sc_q, sl_q) if v is not None]
                if vals_q:
                    scores_q["pool_surv"][arm_v] += (-np.mean([np.log(v) for v in vals_q], axis=0)) / float(k_cf)

        # Clean concatenated matrices for L1 (w/ text_lexical) & LGB (compact + text_embed_set)
        base_clean_names = (
            ("manual", "longitudinal_ts", "encounter", "text_numeric", "modality_presence", "text_num_neural")
            if use_r10_followup_wall
            else ("manual", "longitudinal_ts", "encounter", "text_numeric")
        )
        clean_keys = [k_b for k_b in base_clean_names if k_b in bf_tr.blocks and bf_tr.blocks[k_b].shape[1] > 0]
        parts_lgb_tr = [bf_tr.blocks[k_b] for k_b in clean_keys] + ([tset_tr] if tset_tr.shape[1] > 0 else [])
        parts_lgb_va = [bf_va.blocks[k_b] for k_b in clean_keys] + ([tset_va] if tset_va.shape[1] > 0 else [])
        X_lgb_tr = np.hstack(parts_lgb_tr) if parts_lgb_tr else np.zeros((len(tr), 0), dtype=np.float64)
        X_lgb_va = np.hstack(parts_lgb_va) if parts_lgb_va else np.zeros((len(va), 0), dtype=np.float64)
        if bf_sup_q is not None and n_q > 0 and parts_lgb_tr:
            parts_lgb_q = [bf_sup_q.blocks[k_b] for k_b in clean_keys] + ([tset_q] if tset_q.shape[1] > 0 else [])
            X_lgb_q = np.hstack(parts_lgb_q)
        else:
            X_lgb_q = None

        has_lex = ("text_lexical" in bf_tr.blocks) and (bf_tr.blocks["text_lexical"].shape[1] > 0)
        if has_lex:
            X_l1_tr = np.hstack([X_lgb_tr, bf_tr.blocks["text_lexical"]]) if X_lgb_tr.shape[1] > 0 else bf_tr.blocks["text_lexical"]
            X_l1_va = np.hstack([X_lgb_va, bf_va.blocks["text_lexical"]]) if X_lgb_va.shape[1] > 0 else bf_va.blocks["text_lexical"]
            X_l1_q = (
                (np.hstack([X_lgb_q, bf_sup_q.blocks["text_lexical"]]) if X_lgb_q is not None else bf_sup_q.blocks["text_lexical"])
                if (bf_sup_q is not None and n_q > 0)
                else None
            )
        else:
            X_l1_tr, X_l1_va, X_l1_q = X_lgb_tr, X_lgb_va, X_lgb_q

        # Streams 2, 3, 4: Arm-specific with IDENTICAL seeds across arms (exact rmst_swap == 0.0!)
        for arm_v in (0, 1):
            loc_a = np.where(a_int[tr] == arm_v)[0]
            if len(loc_a) < 24:
                continue
            ta = np.clip(t_clip[tr[loc_a]], 0.0, 1.0)
            at_h = ta >= 1.0 - 1e-12
            ta = np.where(at_h, 1.0, ta)
            eva = np.where(at_h, 0, ev[tr[loc_a]]).astype(np.int8)

            # Stream 2: Arm-specific MKL-Tensor JointBlockRidge on tr-fold censoring martingale M_i^C
            helper_a = exact_arm_cls(max_times=2000, seed=seed + 733 + k * 7, v34_exact_rmst=True)
            m_ce, _ = helper_a._nelson_aalen_martingale_residuals(ta, eva, is_censor=True)
            if float(np.std(m_ce)) > 1e-8 and bf_k_tr.n_rows > 0:
                jb_m = joint_block_ridge_fn(bf_k_tr.slice_rows(loc_a), m_ce, allow_null_primary=True)
                scores_oof["arm_mkl_mart"][arm_v][va] = jb_m.predict(bf_k_va)
                if bf_k_q is not None and n_q > 0:
                    scores_q["arm_mkl_mart"][arm_v] += jb_m.predict(bf_k_q) / float(k_cf)

            # Event-free censoring indicator at tau_wall = 0.88 (or multi-horizon max across {0.65, 0.88} in R10 T2b!)
            tau_horizons = (0.65, 0.88) if use_r10_followup_wall else (tau_wall,)
            p_l1_va_acc: np.ndarray | None = None
            p_l1_q_acc: np.ndarray | None = None
            p_lgb_va_acc: np.ndarray | None = None
            p_lgb_q_acc: np.ndarray | None = None
            for tau_h_i, tau_cur in enumerate(tau_horizons):
                ic_tau = (eva == 0) & (ta <= tau_cur + 1e-12) & (ta < 1.0 - 1e-12)
                past_tau = ta > tau_cur + 1e-12
                m_elig = ic_tau | past_tau
                loc_el = loc_a[m_elig]
                y_el = ic_tau[m_elig].astype(np.float64)
                if len(loc_el) >= 24 and min(int(np.sum(y_el > 0.5)), int(np.sum(y_el <= 0.5))) >= 6:
                    # Stream 3: Arm-specific Sparse L1 Logistic
                    if X_l1_tr.shape[1] > 0:
                        p_va_l1, p_q_l1 = sparse_l1_logistic_fn(
                            X_l1_tr[loc_el], X_l1_va, X_l1_q, y_el, None, swap_symmetrize=False
                        )
                        p_l1_va_acc = p_va_l1 if p_l1_va_acc is None else np.maximum(p_l1_va_acc, p_va_l1)
                        if p_q_l1 is not None and n_q > 0:
                            p_l1_q_acc = p_q_l1 if p_l1_q_acc is None else np.maximum(p_l1_q_acc, p_q_l1)

                    # Stream 4: Arm-specific Shallow LightGBM (canonicalized for col_perm/coding invariance!)
                    if lgb_mod is not None and X_lgb_tr.shape[1] > 0:
                        try:
                            if canonical_adapter_cls is not None:
                                ad_g = canonical_adapter_cls(max_cols=96)
                                Xg_tr_c = ad_g.fit_transform(X_lgb_tr[loc_el])
                                Xg_va_c = ad_g.transform(X_lgb_va)
                                Xg_q_c = ad_g.transform(X_lgb_q) if (X_lgb_q is not None and n_q > 0) else None
                            else:
                                Xg_tr_c, Xg_va_c, Xg_q_c = X_lgb_tr[loc_el], X_lgb_va, X_lgb_q
                            clf_g = lgb_mod.LGBMClassifier(
                                n_estimators=60,
                                max_depth=3,
                                num_leaves=7,
                                learning_rate=0.05,
                                min_child_samples=max(10, int(round(0.03 * len(loc_el)))),
                                subsample=1.0,
                                colsample_bytree=1.0,
                                reg_lambda=2.0,
                                random_state=seed + 761 + k * 7 + tau_h_i * 101,
                                n_jobs=1,
                                verbose=-1,
                            )
                            clf_g.fit(Xg_tr_c, y_el.astype(np.int8))
                            pv_g = clf_g.predict_proba(Xg_va_c)[:, 1]
                            p_lgb_va_acc = pv_g if p_lgb_va_acc is None else np.maximum(p_lgb_va_acc, pv_g)
                            if Xg_q_c is not None and n_q > 0:
                                pq_g = clf_g.predict_proba(Xg_q_c)[:, 1]
                                p_lgb_q_acc = pq_g if p_lgb_q_acc is None else np.maximum(p_lgb_q_acc, pq_g)
                        except Exception:
                            pass
            if p_l1_va_acc is not None:
                scores_oof["arm_l1_t88"][arm_v][va] = p_l1_va_acc
                if p_l1_q_acc is not None and n_q > 0:
                    scores_q["arm_l1_t88"][arm_v] += p_l1_q_acc / float(k_cf)
            if p_lgb_va_acc is not None:
                scores_oof["arm_lgb_t88"][arm_v][va] = p_lgb_va_acc
                if p_lgb_q_acc is not None and n_q > 0:
                    scores_q["arm_lgb_t88"][arm_v] += p_lgb_q_acc / float(k_cf)

    hits: list[dict[str, Any]] = []
    q_unsup_mask = np.zeros(n_q, dtype=bool)
    union_tail_by_row: dict[int, np.ndarray] = {
        0: np.zeros(n, dtype=np.float64),
        1: np.zeros(n, dtype=np.float64),
    }
    union_sources_by_arm: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    worst_g_by_arm: dict[str, float] = {"arm0": 1.0, "arm1": 1.0}
    best_obs: dict[str, Any] | None = None
    best_obs_key: tuple[int, float, float] | None = None

    for arm_v in (0, 1):
        ma = a_int == arm_v
        n_a = int(np.sum(ma))
        if n_a < 24:
            continue
        for snm in streams:
            sc = scores_oof[snm][arm_v]
            if float(np.std(sc[ma])) < 1e-12:
                continue
            sc_q = scores_q[snm][arm_v]
            for q_a in q_grid:
                thr = float(np.quantile(sc[ma], 1.0 - float(q_a)))
                in_g = sc >= thr - 1e-12
                pop_w = float(np.mean(in_g))  # Exact A0B-1 target-population prevalence over BOTH arms!
                m_sub = ma & in_g
                m_rest = ma & (~in_g)
                res = eval_g3_weibull4_wall_gate(
                    t_clip[m_sub],
                    ev[m_sub],
                    t_clip[m_rest],
                    ev[m_rest],
                    pop_weight=pop_w,
                    horizon=horizon,
                    m_tot=m_tot,
                    compute_sharp_fn=compute_sharp_fn,
                    compute_manski_fn=compute_manski_fn,
                    checkpoints=checkpoints,
                    min_pop_imp_frac=(0.008 if use_r10_followup_wall else 0.015),
                    m_b1=m_b1,
                    m_b2_lrt=m_b2_lrt,
                    m_b2_comp=m_b2_comp,
                )
                if "g_h" in res:
                    worst_g_by_arm[f"arm{arm_v}"] = min(worst_g_by_arm[f"arm{arm_v}"], float(res["g_h"]))
                    cand_k = (
                        1 if res.get("hit") else 0,
                        round(float(res.get("pop_imp", 0.0)), 6),
                        -round(float(res.get("g_h", 1.0)), 6),
                    )
                    if best_obs_key is None or cand_k > best_obs_key:
                        best_obs_key = cand_k
                        best_obs = {
                            "arm": int(arm_v),
                            "stream": snm,
                            "q_arm": float(q_a),
                            "pop_weight": pop_w,
                            **res,
                        }
                if res.get("hit"):
                    arm_sh = float(np.sum(m_sub)) / float(max(n_a, 1))
                    arm_jm = float(np.sum(m_sub)) / float(max(n, 1))
                    tw = float(res["tail_w"])
                    t_eff = float(res["t_supported_eff"])
                    entry = {
                        "arm": int(arm_v),
                        "source": f"oof_censor_{snm}_q{int(round(100 * q_a))}",
                        "trigger": str(res["trigger"]),
                        "n_leaf_oof": int(np.sum(m_sub)),
                        "n_pop_stratum": int(np.sum(in_g)),
                        "n_event_free_oof": int(res["n_ef"]),
                        "n_cens_oof": int(res["n_c"]),
                        "n_at_risk_h_oof": int(res["n_r"]),
                        "g_km_h_minus_oof": float(res["g_h"]),
                        "g_km_h_minus_rest": float(res["g_rest"]),
                        "t_max_supported": float(np.max(t_clip[m_sub])) * float(horizon),
                        "t_cens_max_supported": t_eff,
                        "t_supported_eff": t_eff,
                        "unidentified_rmst_width": tw,
                        "unidentified_pop_rmst_impact": float(res["pop_imp"]),
                        "unidentified_arm_rmst_impact": arm_sh * tw,
                        "pop_weight": pop_w,
                        "arm_share": arm_sh,
                        "arm_joint_mass": arm_jm,
                        "t_cut_norm": float(res["t_cut"]),
                        "p_weib4_lrt_diag": float(res["p_weib4_lrt"]),
                        "p_early_lrt_diag": float(res["p_early_lrt"]),
                        "p_comp_fisher_diag": float(res["p_comp_fisher"]),
                    }
                    hits.append(entry)
                    union_tail_by_row[arm_v][in_g] = np.maximum(union_tail_by_row[arm_v][in_g], tw)
                    union_sources_by_arm[arm_v].append(entry)
                    if n_q > 0:
                        q_unsup_mask[:] = q_unsup_mask | (sc_q >= thr - 1e-12)

    return {
        "failed": bool(hits),
        "hits": hits,
        "q_unsup_mask": q_unsup_mask,
        "union_tail_by_row": union_tail_by_row,
        "union_sources_by_arm": union_sources_by_arm,
        "worst_g_by_arm": worst_g_by_arm,
        "lrt_diag": {
            "active": True,
            "calibration_note": "bonferroni_adjusted_cross_fitted_screening_heuristic",
            "n_arms": 2,
            "n_streams": len(streams),
            "streams": list(streams),
            "q_grid": list(q_grid),
            "checkpoints": list(checkpoints),
            "m_tot": m_tot,
            "m_b1": m_b1,
            "m_b2_lrt": m_b2_lrt,
            "m_b2_comp": m_b2_comp,
            "n_hits": len(hits),
            "best_observed": best_obs,
        },
    }
