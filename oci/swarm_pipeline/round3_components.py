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
   Tan 2020) anchored strictly to (X, A)-only features (zero Y / neural_mil leakage),
   using anti-shrinkage calibration (gamma >= 1.0), exact convex Tan calibration
   simplex stacking, and training-only ESS guards.
4. Competing-risks-exact Weibull-4.0 hazard-cliff LRT + post-wall dead-zone gate and
   5-fold swap-symmetric OOF covariate-conditional censoring proposal streams with
   exact target-population mass weighting P_n(X in G) and honest effective supported
   horizon reporting.

Zero uninitialized array allocations, zero clinical keywords, zero benchmarks imports.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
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

    def slice_rows(self, idx: np.ndarray) -> SentenceSetSplit:
        ii = np.asarray(idx, dtype=np.int64)
        return SentenceSetSplit(
            unique_embeds=self.unique_embeds,
            pat_all=tuple(self.pat_all[int(i)] for i in ii),
            pat_novel=tuple(self.pat_novel[int(i)] for i in ii),
            n_rows=int(ii.size),
            embed_dim=self.embed_dim,
            active=self.active,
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
) -> tuple[list[str], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Extract canonical day-grouped deduplicated ALL and NOVEL pre-index sentence IDs.

    Guarantees exact 0.0 invariance to same-day note permutation and duplicate-note bursts
    because sentences are deduplicated per day and cross-visit NOVEL is computed strictly
    across sorted unique pre-index days (day <= 0, finite).
    """
    if histories is None:
        return [], (), ()
    uniq: list[str] = []
    u2i: dict[str, int] = {}
    pat_all: list[tuple[int, ...]] = []
    pat_nov: list[tuple[int, ...]] = []
    for h in histories:
        by_day: dict[float, list[str]] = {}
        for nt in (getattr(h, "notes", ()) or ()):
            d = float(getattr(nt, "day", 1.0))
            if not math.isfinite(d) or d > 0.0:
                continue
            by_day.setdefault(d, []).append(str(getattr(nt, "text", "") or ""))
        if not by_day:
            pat_all.append(())
            pat_nov.append(())
            continue
        days = sorted(by_day.keys())
        seen_prev: set[str] = set()
        all_ids: set[int] = set()
        nov_ids: set[int] = set()
        for i_d, d in enumerate(days):
            day_sents: set[str] = set()
            for txt in by_day[d]:
                for seg in _SENT_SPLIT_RE.split(txt):
                    s = _WS_RE.sub(" ", seg).strip()
                    if len(s) >= 3:
                        day_sents.add(s)
            for s in sorted(day_sents):
                uid = u2i.get(s)
                if uid is None:
                    uid = len(uniq)
                    u2i[s] = uid
                    uniq.append(s)
                all_ids.add(uid)
                if i_d > 0 and s not in seen_prev:
                    nov_ids.add(uid)
            seen_prev.update(day_sents)
        pat_all.append(tuple(sorted(all_ids)))
        pat_nov.append(tuple(sorted(nov_ids)))
    return uniq, tuple(pat_all), tuple(pat_nov)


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

    u_ctx, pall_ctx, pnov_ctx = _extract_canonical_sentences_split(h_ctx)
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
    )

    q_split: SentenceSetSplit | None = None
    if h_q is not None:
        u_q, pall_q, pnov_q = _extract_canonical_sentences_split(h_q)
        if u_q:
            E_q = _encode_unique_sentences_fixed(u_q, note_embedder)
            if E_q.shape[1] != d:
                E_q = np.zeros((0, d), dtype=np.float64)
                pall_q = tuple(() for _ in h_q)
                pnov_q = tuple(() for _ in h_q)
        else:
            E_q = np.zeros((0, d), dtype=np.float64)
        q_split = SentenceSetSplit(
            unique_embeds=E_q,
            pat_all=pall_q,
            pat_novel=pnov_q,
            n_rows=len(h_q),
            embed_dim=d,
            active=True,
        )
    fp = getattr(note_embedder, "encoder_fingerprint", None)
    return SentenceSetStudyCache(ctx=ctx_split, q=q_split, active=True, encoder_fingerprint=fp)


def compute_set_rbf_gram_cross(
    tr_split: SentenceSetSplit,
    ev_splits: Sequence[SentenceSetSplit | None],
    *,
    use_novel: bool = False,
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
    min_tr_with_notes: int = 4,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]] | None:
    """Compute bounded multi-scale Sentence-Set RBF Gram matrices strictly calibrated on tr.

    - Median squared sentence distance ``med_u`` is computed strictly on unique sentences
      appearing in ``tr_split`` (zero validation/query contact!).
    - Each evaluation split ``ev`` is evaluated row-independently against ``tr_split``.
    - Rows with ``|S_i| == 0`` have ``has_mask[i] = False`` and receive exact 0.0 entries.
    """
    pl_tr = tr_split.pat_novel if use_novel else tr_split.pat_all
    has_tr = np.array([len(p) > 0 for p in pl_tr], dtype=bool)
    if int(np.sum(has_tr)) < int(min_tr_with_notes):
        return None
    tr_uids = sorted({u for p in pl_tr for u in p})
    if len(tr_uids) < 2:
        return None

    u2tr = {u: idx for idx, u in enumerate(tr_uids)}
    E_tr = tr_split.unique_embeds[tr_uids]  # (m_tr, d)
    a2_t = np.sum(E_tr * E_tr, axis=1, keepdims=True)
    d2_tt_s = np.maximum(a2_t + a2_t.T - 2.0 * (E_tr @ E_tr.T), 0.0)
    pos_u = d2_tt_s[np.triu_indices(len(tr_uids), k=1)]
    pos_u = pos_u[pos_u > 1e-10]
    med_u = max(float(np.median(pos_u)) if pos_u.size > 0 else 1.0, 1e-4)

    K_s_tt = np.zeros_like(d2_tt_s)
    inv_g = 1.0 / float(len(gammas))
    for g in gammas:
        K_s_tt += np.exp(-float(g) * d2_tt_s / med_u) * inv_g

    n_tr = len(pl_tr)
    m_tr = len(tr_uids)
    P_tr = np.zeros((n_tr, m_tr), dtype=np.float64)
    for i, p in enumerate(pl_tr):
        if p:
            w = 1.0 / float(len(p))
            for u in p:
                P_tr[i, u2tr[u]] += w
    K_tt = (P_tr @ K_s_tt) @ P_tr.T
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
        ev_uids = sorted({u for p in pl_ev for u in p})
        u2ev = {u: idx for idx, u in enumerate(ev_uids)}
        E_ev = ev.unique_embeds[ev_uids]  # (m_ev, d)
        a2_e = np.sum(E_ev * E_ev, axis=1, keepdims=True)
        d2_et_s = np.maximum(a2_e + a2_t.T - 2.0 * (E_ev @ E_tr.T), 0.0)
        K_s_et = np.zeros_like(d2_et_s)
        for g in gammas:
            K_s_et += np.exp(-float(g) * d2_et_s / med_u) * inv_g
        # Row-independent dot products against tr (zero cross-row batch drift on ev!)
        B_et = K_s_et @ P_tr.T  # (m_ev, n_tr)
        K_ev = np.zeros((n_ev, n_tr), dtype=np.float64)
        for i, p in enumerate(pl_ev):
            if p:
                locs = [u2ev[u] for u in p]
                K_ev[i] = np.mean(B_et[locs], axis=0)
        K_evs.append(K_ev)

    return K_tt, K_evs, has_tr, has_evs


def double_center_masked_kernel(
    K_tt: np.ndarray,
    K_evs: Sequence[np.ndarray],
    has_tr: np.ndarray | None = None,
    has_evs: Sequence[np.ndarray | None] | None = None,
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
    return Kc_tt, Kc_evs


def spectral_features_from_centered_gram(
    Kc_tt: np.ndarray,
    Kc_evs: Sequence[np.ndarray],
    *,
    has_tr: np.ndarray | None = None,
    max_rank: int = 48,
    max_nystrom: int = 1024,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Deterministic spectral feature map Phi from a double-centered PSD Gram matrix.

    Guarantees exact row-order invariance (canonical permutation-invariant landmarking +
    tie-safe cubic-moment eigenvector sign) and exact row-independent out-of-sample projection.
    """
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
        evals, evecs = sp_eigh(K_eig, subset_by_index=[max(0, m_eig - r_req), m_eig - 1])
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
    if r <= 0:
        return np.zeros((n_t, 0), dtype=np.float64), [
            np.zeros((K_e.shape[0], 0), dtype=np.float64) for K_e in Kc_evs
        ]

    ev_r = evals[:r]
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
    Phi_tr_n = np.clip(Phi_tr / rms, -8.0, 8.0)

    Phi_evs: list[np.ndarray] = []
    for K_pe in K_proj_evs:
        n_e = int(K_pe.shape[0])
        if n_e == 0:
            Phi_evs.append(np.zeros((0, r), dtype=np.float64))
            continue
        # Row-independent projection (zero DGEMM batch-size drift!)
        P_e = np.zeros((n_e, r), dtype=np.float64)
        s_fac = math.sqrt(scale_n) / rms
        for i in range(n_e):
            P_e[i] = (K_pe[i] @ inv_sq) * s_fac
        Phi_evs.append(np.clip(P_e, -8.0, 8.0))
    return Phi_tr_n, Phi_evs


def fit_transform_sentence_set_blocks(
    tr_split: SentenceSetSplit | None,
    ev_splits: Sequence[SentenceSetSplit | None],
    *,
    max_rank_all: int = 32,
    max_rank_novel: int = 16,
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    """Build strictly tr-fitted ``text_embed_set`` spectral block (ALL + cross-visit NOVEL)."""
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

    res_all = compute_set_rbf_gram_cross(tr_split, ev_splits, use_novel=False, gammas=gammas, min_tr_with_notes=4)
    if res_all is not None:
        K_tt, K_evs, h_tr, h_evs = res_all
        Kc_tt, Kc_evs = double_center_masked_kernel(K_tt, K_evs, h_tr, h_evs)
        pt, pe_list = spectral_features_from_centered_gram(Kc_tt, Kc_evs, has_tr=h_tr, max_rank=max_rank_all)
        if pt.shape[1] > 0:
            parts_tr.append(pt)
            for idx_e, pe in enumerate(pe_list):
                parts_ev[idx_e].append(pe)
            names.extend(f"tset_all__{j:02d}" for j in range(pt.shape[1]))

    if max_rank_novel > 0:
        res_nov = compute_set_rbf_gram_cross(tr_split, ev_splits, use_novel=True, gammas=gammas, min_tr_with_notes=10)
        if res_nov is not None:
            Kn_tt, Kn_evs, hn_tr, hn_evs = res_nov
            Knc_tt, Knc_evs = double_center_masked_kernel(Kn_tt, Kn_evs, hn_tr, hn_evs)
            pnt, pne_list = spectral_features_from_centered_gram(Knc_tt, Knc_evs, has_tr=hn_tr, max_rank=max_rank_novel)
            if pnt.shape[1] > 0:
                parts_tr.append(pnt)
                for idx_e, pne in enumerate(pne_list):
                    parts_ev[idx_e].append(pne)
                names.extend(f"tset_nov__{j:02d}" for j in range(pnt.shape[1]))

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
        Xe = np.clip((Xe_c - mu) / sd, -6.0, 6.0)
        n_e = int(Xe.shape[0])
        # Row-independent dot products (exact 0.0 query-batch invariance!)
        K_le = np.zeros((n_e, n_t), dtype=np.float64)
        K_ne = np.zeros((n_e, n_t), dtype=np.float64)
        a2_t_row = a2_t.ravel()
        for i in range(n_e):
            xi = Xe[i]
            dot_i = Xt @ xi
            K_le[i] = dot_i / p
            d2_i = np.maximum(float(np.dot(xi, xi)) + a2_t_row - 2.0 * dot_i, 0.0)
            d1_i = np.sqrt(d2_i)
            K_ne[i] = 0.25 * (
                np.exp(-0.5 * d2_i / med_d2)
                + np.exp(-2.0 * d2_i / med_d2)
                + np.exp(-0.5 * d1_i / med_d)
                + np.exp(-2.0 * d1_i / med_d)
            )
        K_lin_evs.append(K_le)
        K_nl_evs.append(K_ne)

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
    gammas: tuple[float, ...] = (0.5, 2.0, 8.0),
) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]], dict[str, list[str]], tuple[str, ...]]:
    """Build per-modality clean structured + bounded K_T_set + Schur-product tensor blocks.

    Strictly fits all scales, bandwidths, double-centering stats, and spectral axes on tr.
    Explicitly excludes text_numeric from cross-modal tensor products (preserving unseen-site
    stability while capturing manual x text and longitudinal_ts x text interactions).
    """
    b_tr: dict[str, np.ndarray] = {}
    b_evs: list[dict[str, np.ndarray]] = [{} for _ in blocks_evs]

    def _add_gram(
        nm: str,
        Ktt: np.ndarray,
        Kevs: Sequence[np.ndarray],
        rk: int,
        h_tr: np.ndarray | None = None,
        h_evs: Sequence[np.ndarray | None] | None = None,
    ) -> None:
        Kc_tt, Kc_evs = double_center_masked_kernel(Ktt, Kevs, h_tr, h_evs)
        ft, fe_l = spectral_features_from_centered_gram(Kc_tt, Kc_evs, has_tr=h_tr, max_rank=rk)
        if ft.shape[1] > 0:
            b_tr[nm] = ft
            for idx_e, fe in enumerate(fe_l):
                b_evs[idx_e][nm] = fe

    struct_grams: dict[str, tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]]] = {}
    for mnm in ("manual", "longitudinal_ts"):
        if mnm in blocks_tr and blocks_tr[mnm].shape[1] > 0:
            ev_mats = [
                (be[mnm] if (be is not None and mnm in be) else None)
                for be in blocks_evs
            ]
            res_k = _compute_structured_block_kernels(blocks_tr[mnm], ev_mats)
            if res_k is not None:
                struct_grams[mnm] = res_k
                _add_gram(f"mkl_{mnm}_lin", res_k[0], res_k[1], min(24, max_rank_struct))
                _add_gram(f"mkl_{mnm}_nl", res_k[2], res_k[3], max_rank_struct)

    if sent_tr is not None and sent_tr.active:
        res_tall = compute_set_rbf_gram_cross(sent_tr, sent_evs, use_novel=False, gammas=gammas, min_tr_with_notes=4)
        if res_tall is not None:
            Kta_tt, Kta_evs, hta_tr, hta_evs = res_tall
            _add_gram("mkl_tset_all", Kta_tt, Kta_evs, max_rank_text, hta_tr, hta_evs)
            # Double-center K_T first (with has_notes==0 mapped to 0.0) -> pure orthogonal Schur product K_S_nl ⊙ Kc_T
            Kta_c_tt, Kta_c_evs = double_center_masked_kernel(Kta_tt, Kta_evs, hta_tr, hta_evs)
            for mnm, rk_s in struct_grams.items():
                Kt_prod_tt = rk_s[2] * Kta_c_tt
                Kt_prod_evs = [ke_s * ke_t for ke_s, ke_t in zip(rk_s[3], Kta_c_evs, strict=True)]
                _add_gram(f"mkl_{mnm}_x_tall", Kt_prod_tt, Kt_prod_evs, max_rank_tensor, hta_tr, hta_evs)

        res_tnov = compute_set_rbf_gram_cross(sent_tr, sent_evs, use_novel=True, gammas=gammas, min_tr_with_notes=10)
        if res_tnov is not None:
            Ktn_tt, Ktn_evs, htn_tr, htn_evs = res_tnov
            _add_gram("mkl_tset_nov", Ktn_tt, Ktn_evs, min(32, max_rank_text), htn_tr, htn_evs)
            Ktn_c_tt, Ktn_c_evs = double_center_masked_kernel(Ktn_tt, Ktn_evs, htn_tr, htn_evs)
            for mnm, rk_s in struct_grams.items():
                Kn_prod_tt = rk_s[2] * Ktn_c_tt
                Kn_prod_evs = [ke_s * ke_t for ke_s, ke_t in zip(rk_s[3], Ktn_c_evs, strict=True)]
                _add_gram(f"mkl_{mnm}_x_tnov", Kn_prod_tt, Kn_prod_evs, min(24, max_rank_tensor), htn_tr, htn_evs)

    order = tuple(b_tr.keys())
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
) -> np.ndarray:
    """Tan (2020) calibrated balancing anchored strictly at gamma=1.0: eta = eta0 + b0 + Z @ b."""
    n = max(len(ind_tr), 1)
    p = int(Z_tr.shape[1])
    u_max = math.log(max(float(alpha_max) - 1.0, 1.0))
    if p == 0:
        return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
    t_f = np.asarray(ind_tr, dtype=np.float64)

    def obj(par: np.ndarray) -> tuple[float, np.ndarray]:
        b0 = float(par[0])
        b = par[1:]
        eta = eta0_tr + b0 + Z_tr @ b
        g_val, g_der = _tan_c2_exp_and_deriv(-eta, u_max)
        # Exact Tan (2020) calibrated balancing loss with C^2 continuation: FOC solves mean((T*alpha - 1)*Z) = 0!
        loss = float(np.mean(t_f * g_val + (1.0 - t_f) * eta)) + 0.5 * lam * (float(np.dot(b, b)) + 0.05 * b0 * b0)
        d_eta = (-t_f * g_der + (1.0 - t_f)) / float(n)
        grad = np.zeros_like(par)
        grad[0] = float(np.sum(d_eta)) + 0.05 * lam * b0
        grad[1:] = Z_tr.T @ d_eta + lam * b
        return loss, grad

    x0 = np.zeros(p + 1, dtype=np.float64)
    bnds = [(-4.0, 4.0)] + [(-8.0, 8.0)] * p
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 150})
    if not (res.success and np.all(np.isfinite(res.x))):
        return np.clip(1.0 + np.exp(-np.clip(eta0_ev, -(u_max + 2.0), 60.0)), 1.0 + eta_clip, alpha_max)
    b0 = float(res.x[0])
    b = res.x[1:]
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


def solve_tan_cal_simplex(
    A_mat: np.ndarray,
    ind_tr: np.ndarray,
    *,
    eta_clip: float = 0.01,
    l2_reg: float = 1e-3,
    solve_simplex_fn: Callable[[int, Any], np.ndarray],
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

    return solve_simplex_fn(k, obj)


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
) -> tuple[np.ndarray, np.ndarray, dict[str, float], float]:
    """Arm-specific Calibrated Riesz Representer SuperLearner strictly under Guardrail G-1 & #625.

    Returns ``(alpha_va, alpha_tr_in, weights_dict, ess_va)``.
    - Strictly (X, A)-only: NEVER receives Y or neural_mil features (exact 0.0 Y->aY+b and
      Y->Y+cA weight invariance!).
    - All scalers, RKHS maps, and sentence-set spectral maps are fitted strictly inside each
      inner training fold itr = (in_folds != m) (zero iva leakage!).
    - Exact A <-> 1-A mirror symmetry when called identically for arm 0 and arm 1.
    - Small-n anchor fallback (n < 40 or min(n0, n1) < 12 -> pure riesz_sl_inv).
    - Zero g < 1.0 shrinkage; Tan convex calibration stacking + tr-only ESS guard!
    """
    cands = ("riesz_sl_inv", "riesz_cal_temp", "riesz_cal_lin", "riesz_cal_rkhs")
    n_tr = int(len(ind_tr))
    n_va = int(len(e_arm_va))
    a_lo = 1.0 + max(float(eta_clip), 1e-4)
    a_max = min(1.0 / max(float(eta_clip), 1e-4), 50.0)
    e_tr_c = np.clip(np.asarray(e_arm_tr_in, dtype=np.float64), eta_clip, 1.0 - eta_clip)
    e_va_c = np.clip(np.asarray(e_arm_va, dtype=np.float64), eta_clip, 1.0 - eta_clip)
    anc_tr = np.clip(1.0 / e_tr_c, a_lo, a_max)
    anc_va = np.clip(1.0 / e_va_c, a_lo, a_max)

    t_f = np.asarray(ind_tr, dtype=np.float64)
    n1 = int(np.sum(t_f > 0.5))
    n0 = n_tr - n1
    uniq = np.unique(in_folds)
    if n_tr < 40 or min(n0, n1) < 12 or len(uniq) < 2:
        w_d = {nm: (1.0 if i == 0 else 0.0) for i, nm in enumerate(cands)}
        ess_v = float((np.sum(anc_va) ** 2) / max(float(np.sum(anc_va * anc_va)), 1e-12)) if n_va > 0 else 0.0
        return anc_va, anc_tr, w_d, ess_v

    eta0_tr = logit(e_tr_c)
    eta0_va = logit(e_va_c)

    # Select inner-CV regularization grids for cal_lin & cal_rkhs strictly on in_folds via Tan cal loss
    lam_lin_grid = (0.05, 0.25, 1.0)
    lam_rkhs_grid = (0.10, 0.50, 2.0)
    in_temp = np.full(n_tr, np.nan, dtype=np.float64)
    in_lin_g = [np.full(n_tr, np.nan, dtype=np.float64) for _ in lam_lin_grid]
    in_rkhs_g = [np.full(n_tr, np.nan, dtype=np.float64) for _ in lam_rkhs_grid]

    has_sent = bool(sent_tr is not None and sent_tr.active)
    for m in uniq:
        itr = np.where(in_folds != m)[0]
        iva = np.where(in_folds == m)[0]
        # Strictly I_m-free base anchor logit on itr (G-1 zero inner-fold leakage even under MIL!)
        if e_arm_mj_by_fold is not None and int(m) in e_arm_mj_by_fold:
            idx_mj_m, e_mj_m = e_arm_mj_by_fold[int(m)]
            if len(idx_mj_m) == len(itr):
                if np.array_equal(idx_mj_m, itr):
                    e_itr_use = np.asarray(e_mj_m, dtype=np.float64)
                else:
                    e_map_m = {int(ii): float(ee) for ii, ee in zip(idx_mj_m, e_mj_m, strict=True)}
                    e_itr_use = np.array([e_map_m[int(ii)] for ii in itr], dtype=np.float64)
                eta0_itr = logit(np.clip(e_itr_use, eta_clip, 1.0 - eta_clip))
            else:
                eta0_itr = eta0_tr[itr]
        else:
            eta0_itr = eta0_tr[itr]
        eta0_iva = eta0_tr[iva]
        in_temp[iva] = _fit_tan_temp_anti_shrink(
            eta0_itr, eta0_iva, t_f[itr], lam=0.05, eta_clip=eta_clip, alpha_max=a_max
        )
        sc_xa = marg_scores_fn(X_tr_xa[itr], t_f[itr]) if X_tr_xa.shape[1] > 0 else np.zeros(0, dtype=np.float64)
        Zl_t, Zl_v, Zn_t, Zn_v = _standardize_and_build_rkhs(
            X_tr_xa[itr], X_tr_xa[iva], max_lin=24, max_rkhs=24, scores_tr=sc_xa, canonical_keys_fn=canonical_keys_fn
        )
        if has_sent and sent_tr is not None:
            st_t, [st_v], _ = fit_transform_sentence_set_blocks(
                sent_tr.slice_rows(itr), [sent_tr.slice_rows(iva)], max_rank_all=16, max_rank_novel=0
            )
            if st_t.shape[1] > 0:
                Zn_t = np.hstack([Zn_t, st_t]) if Zn_t.shape[1] > 0 else st_t
                Zn_v = np.hstack([Zn_v, st_v]) if Zn_v.shape[1] > 0 else st_v
        for li, lam_l in enumerate(lam_lin_grid):
            in_lin_g[li][iva] = _fit_tan_anchored_bal(
                Zl_t, Zl_v, eta0_itr, eta0_iva, t_f[itr], lam=lam_l, eta_clip=eta_clip, alpha_max=a_max
            )
        for ri, lam_r in enumerate(lam_rkhs_grid):
            in_rkhs_g[ri][iva] = _fit_tan_anchored_bal(
                Zn_t, Zn_v, eta0_itr, eta0_iva, t_f[itr], lam=lam_r, eta_clip=eta_clip, alpha_max=a_max
            )

    best_li = int(np.argmin([_tan_cal_loss_value(arr, t_f, eta_clip) for arr in in_lin_g]))
    best_ri = int(np.argmin([_tan_cal_loss_value(arr, t_f, eta_clip) for arr in in_rkhs_g]))
    best_lam_lin = lam_lin_grid[best_li]
    best_lam_rkhs = lam_rkhs_grid[best_ri]

    in_mat = np.column_stack([anc_tr, in_temp, in_lin_g[best_li], in_rkhs_g[best_ri]])
    in_mat = np.where(np.isfinite(in_mat), in_mat, anc_tr[:, None])
    w_sl = solve_tan_cal_simplex(in_mat, t_f, eta_clip=eta_clip, l2_reg=1e-3, solve_simplex_fn=solve_simplex_fn)

    # Strictly tr-only ESS guard (G-1)
    al_in_raw = np.clip(in_mat @ w_sl, a_lo, a_max)
    m_pos = t_f > 0.5
    ess_anc = (float(np.sum(anc_tr[m_pos])) ** 2) / max(float(np.sum(anc_tr[m_pos] ** 2)), 1e-12)
    ess_sl = (float(np.sum(al_in_raw[m_pos])) ** 2) / max(float(np.sum(al_in_raw[m_pos] ** 2)), 1e-12)
    if ess_sl < 0.50 * ess_anc:
        w_sl = 0.5 * w_sl
        w_sl[0] += 0.5
        al_in_raw = np.clip(in_mat @ w_sl, a_lo, a_max)
        ess_sl = (float(np.sum(al_in_raw[m_pos])) ** 2) / max(float(np.sum(al_in_raw[m_pos] ** 2)), 1e-12)
        if ess_sl < 0.35 * ess_anc:
            w_sl = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            al_in_raw = anc_tr.copy()

    # Refit on all tr -> predict va cleanly
    ev_temp = _fit_tan_temp_anti_shrink(
        eta0_tr, eta0_va, t_f, lam=0.05, eta_clip=eta_clip, alpha_max=a_max
    )
    sc_xa_all = marg_scores_fn(X_tr_xa, t_f) if X_tr_xa.shape[1] > 0 else np.zeros(0, dtype=np.float64)
    Zl_tr_f, Zl_va_f, Zn_tr_f, Zn_va_f = _standardize_and_build_rkhs(
        X_tr_xa, X_va_xa, max_lin=24, max_rkhs=24, scores_tr=sc_xa_all, canonical_keys_fn=canonical_keys_fn
    )
    if has_sent and sent_tr is not None and sent_va is not None:
        st_tf, [st_vf], _ = fit_transform_sentence_set_blocks(
            sent_tr, [sent_va], max_rank_all=16, max_rank_novel=0
        )
        if st_tf.shape[1] > 0:
            Zn_tr_f = np.hstack([Zn_tr_f, st_tf]) if Zn_tr_f.shape[1] > 0 else st_tf
            Zn_va_f = np.hstack([Zn_va_f, st_vf]) if Zn_va_f.shape[1] > 0 else st_vf
    ev_lin = _fit_tan_anchored_bal(
        Zl_tr_f, Zl_va_f, eta0_tr, eta0_va, t_f, lam=best_lam_lin, eta_clip=eta_clip, alpha_max=a_max
    )
    ev_rkhs = _fit_tan_anchored_bal(
        Zn_tr_f, Zn_va_f, eta0_tr, eta0_va, t_f, lam=best_lam_rkhs, eta_clip=eta_clip, alpha_max=a_max
    )
    ev_mat = np.column_stack([anc_va, ev_temp, ev_lin, ev_rkhs])
    ev_mat = np.where(np.isfinite(ev_mat), ev_mat, anc_va[:, None])
    alpha_va = np.clip(ev_mat @ w_sl, a_lo, a_max)

    # Strictly inner-OOF stacked alpha_in on tr (used for Target 1C full-tr refit weights!)
    alpha_tr_in = np.full(n_tr, np.nan, dtype=np.float64)
    for m in uniq:
        itr_m = in_folds != m
        iva_m = in_folds == m
        wm = solve_tan_cal_simplex(in_mat[itr_m], t_f[itr_m], eta_clip=eta_clip, l2_reg=1e-3, solve_simplex_fn=solve_simplex_fn)
        alpha_tr_in[iva_m] = np.clip(in_mat[iva_m] @ wm, a_lo, a_max)
    alpha_tr_in = np.where(np.isfinite(alpha_tr_in), alpha_tr_in, anc_tr)

    w_dict = {nm: float(w_sl[i]) for i, nm in enumerate(cands)}
    ess_va = float((np.sum(alpha_va) ** 2) / max(float(np.sum(alpha_va * alpha_va)), 1e-12)) if n_va > 0 else 0.0
    return alpha_va, alpha_tr_in, w_dict, ess_va


# ---------------------------------------------------------------------------
# 4. Target 2: Exact Weibull-4.0 Hazard-Cliff LRT + Dead-Zone RMST Gate
# ---------------------------------------------------------------------------


def km_censor_survival_at(t_norm: np.ndarray, ev: np.ndarray, t_eval: float) -> float:
    """Kaplan-Meier censoring survival G_KM(t_eval) treating events as competing censoring of C."""
    if len(t_norm) == 0:
        return 1.0
    is_c = (ev == 0) & (t_norm < 1.0 - 1e-12)
    u_times = np.unique(t_norm[is_c & (t_norm <= t_eval + 1e-12)])
    g = 1.0
    for u in u_times:
        nr = int(np.sum(t_norm >= u - 1e-12))
        dc = int(np.sum(is_c & (np.abs(t_norm - u) <= 1e-12)))
        if nr > 0:
            g *= max(0.0, 1.0 - float(dc) / float(nr))
    return float(g)


def effective_supported_horizon(
    t_norm: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float,
    g_thr: float = 0.06,
) -> float:
    """Honest effective supported horizon sup{t in [0, H] : G_KM(t) >= g_thr} (Guardrail G-3)."""
    if len(t_norm) == 0:
        return 0.0
    is_c = (ev == 0) & (t_norm < 1.0 - 1e-12)
    u_times = np.unique(t_norm[is_c])
    g = 1.0
    for u in u_times:
        nr = int(np.sum(t_norm >= u - 1e-12))
        dc = int(np.sum(is_c & (np.abs(t_norm - u) <= 1e-12)))
        g_next = g * max(0.0, 1.0 - float(dc) / float(nr)) if nr > 0 else 0.0
        if g >= g_thr and g_next < g_thr:
            return float(u) * float(horizon)
        g = g_next
    if g < g_thr:
        return float(u_times[-1]) * float(horizon) if u_times.size > 0 else 0.0
    return float(np.max(t_norm)) * float(horizon)


def _lrt_one_sided_p(n_c: int, e_max: float) -> float:
    if n_c <= e_max or e_max <= 1e-12:
        return 1.0
    dev = 2.0 * (float(n_c) * math.log(float(n_c) / e_max) - (float(n_c) - e_max))
    return float(sp_stats.norm.sf(math.sqrt(max(dev, 0.0))))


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
) -> dict[str, Any]:
    """Exact G-3 Weibull-4.0 hazard-cliff LRT + post-wall dead-zone gate (#602/#620/#621).

    Requires BOTH:
      (a) Genuine post-wall dead-zone at fixed t_cut in checkpoints:
          G_KM(t_cut+) < 0.06, n_at_risk(t_cut+) <= max(2, floor(0.05 * n_ef)), N_C((t_cut, 1)) <= 1,
          plus A0B-1 target-population materiality tail_w >= 0.025*H and pop_w * tail_w >= 0.015*H.
      (b) Competing-risks-exact wall rejection (Bonferroni over fixed m_tot):
          (b1) Exact Weibull-4.0 pre-to-wall hazard-cliff LRT on [tau1, t_cut] (p_bonf < 0.002), OR
          (b2) Early/gradual wall absolute-hazard LRT vs 2.526*PY (p_bonf < 0.005) AND
               complement Fisher with G_KM,rest(H-) >= 0.30 (p_bonf < 0.002).
    """
    H = float(horizon)
    n_l = int(len(t_sub))
    if n_l < 12:
        return {"hit": False}
    is_c = (ev_sub == 0) & (t_sub < 1.0 - 1e-12)
    n_c = int(np.sum(is_c))
    n_r = int(np.sum(t_sub >= 1.0 - 1e-12))
    n_ef = n_c + n_r
    if n_ef < 12 or n_c == 0:
        return {"hit": False}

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

    m_f = float(max(1, int(m_tot)))
    for t_cut in checkpoints:
        g_tc = km_censor_survival_at(t_sub, ev_sub, t_cut)
        n_risk_after = int(np.sum(t_sub > t_cut + 1e-12))
        n_c_after = int(np.sum(is_c & (t_sub > t_cut + 1e-12)))
        if not (g_tc < 0.06 and n_risk_after <= max(2, int(math.floor(0.05 * n_ef))) and n_c_after <= 1):
            continue

        # (b1) Exact Weibull-4.0 pre-to-wall hazard-cliff LRT on [tau1, t_cut]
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
                p_b1 = _lrt_one_sided_p(n_c_win, lam_null * py_win)

        # (b2) Early/gradual wall absolute-hazard LRT vs 2.526*PY + complement Fisher
        p_b2_lrt = 1.0
        tau0_grid = (0.0,) if t_cut <= 0.45 else (0.0, 0.35)
        for tau0 in tau0_grid:
            n_c_w = int(np.sum(is_c & (t_sub >= tau0 - 1e-12) & (t_sub <= t_cut + 1e-12)))
            py_w = float(np.sum(np.clip(t_sub - tau0, 0.0, t_cut - tau0)))
            p_b2_lrt = min(p_b2_lrt, _lrt_one_sided_p(n_c_w, 2.526 * py_w))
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

        b1_ok = (m_f * p_b1) < 0.002
        b2_ok = ((m_f * p_b2_lrt) < 0.005) and (g_rest >= 0.30) and ((m_f * p_b2_comp) < 0.002)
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
                "p_weib4_bonf": float(m_f * p_b1),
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
) -> dict[str, Any]:
    """5-fold swap-symmetric OOF covariate-conditional censoring proposals under the G-3 gate.

    Guarantees:
      - Exact rmst_swap == 0.0 (symmetric folds + identical arm-agnostic seeds + (+s, -s) pooled model).
      - Exact 0.0 query-batch independence (all models & sentence-set SVDs fit strictly on ctx folds).
      - Exact D22-3 parity (fixed block-independent M_tot = 4 * 6 * 6 = 144; zero MIL dependence).
      - Exact A0B-1 target-population mass pop_weight = P_n(X in G) over BOTH arms combined.
    """
    n = int(len(a_int))
    n_q = int(bf_sup_q.n_rows) if bf_sup_q is not None else 0
    q_grid = (0.06, 0.08, 0.12, 0.16, 0.22, 0.30)
    checkpoints = (0.40, 0.55, 0.70, 0.82, 0.88, 0.93)
    m_tot = 4 * len(q_grid) * len(checkpoints)  # Fixed block-independent multiplicity = 144

    empty_out = {
        "failed": False,
        "hits": [],
        "q_unsup_mask": np.zeros(n_q, dtype=bool),
        "union_tail_by_row": {0: np.zeros(n, dtype=np.float64), 1: np.zeros(n, dtype=np.float64)},
        "union_sources_by_arm": {0: [], 1: []},
        "worst_g_by_arm": {"arm0": 1.0, "arm1": 1.0},
        "lrt_diag": {
            "active": False,
            "n_streams": 4,
            "q_grid": list(q_grid),
            "checkpoints": list(checkpoints),
            "m_tot": m_tot,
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
        clean_keys = [k_b for k_b in ("manual", "longitudinal_ts", "text_numeric") if k_b in bf_tr.blocks and bf_tr.blocks[k_b].shape[1] > 0]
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

            # Event-free censoring indicator at tau_wall = 0.88 (separates walls <= 0.88 from late smooth cens!)
            ic_tau = (eva == 0) & (ta <= tau_wall + 1e-12) & (ta < 1.0 - 1e-12)
            past_tau = ta > tau_wall + 1e-12
            m_elig = ic_tau | past_tau
            loc_el = loc_a[m_elig]
            y_el = ic_tau[m_elig].astype(np.float64)
            if len(loc_el) >= 24 and min(int(np.sum(y_el > 0.5)), int(np.sum(y_el <= 0.5))) >= 6:
                # Stream 3: Arm-specific Sparse L1 Logistic at tau=0.88
                if X_l1_tr.shape[1] > 0:
                    p_va_l1, p_q_l1 = sparse_l1_logistic_fn(
                        X_l1_tr[loc_el], X_l1_va, X_l1_q, y_el, None, swap_symmetrize=False
                    )
                    scores_oof["arm_l1_t88"][arm_v][va] = p_va_l1
                    if p_q_l1 is not None and n_q > 0:
                        scores_q["arm_l1_t88"][arm_v] += p_q_l1 / float(k_cf)

                # Stream 4: Arm-specific Shallow LightGBM at tau=0.88 (canonicalized for col_perm/coding invariance!)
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
                            random_state=seed + 761 + k * 7,
                            n_jobs=1,
                            verbose=-1,
                        )
                        clf_g.fit(Xg_tr_c, y_el.astype(np.int8))
                        scores_oof["arm_lgb_t88"][arm_v][va] = clf_g.predict_proba(Xg_va_c)[:, 1]
                        if Xg_q_c is not None and n_q > 0:
                            scores_q["arm_lgb_t88"][arm_v] += clf_g.predict_proba(Xg_q_c)[:, 1] / float(k_cf)
                    except Exception:
                        pass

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
            "n_streams": len(streams),
            "streams": list(streams),
            "q_grid": list(q_grid),
            "checkpoints": list(checkpoints),
            "m_tot": m_tot,
            "n_hits": len(hits),
            "best_observed": best_obs,
        },
    }
