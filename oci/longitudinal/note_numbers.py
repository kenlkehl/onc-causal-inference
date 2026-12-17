"""End-to-end clinical note numeric extraction, [MASK]-anchored NumKM, and HTR ChunkNumberSummary bridge.

Reuses the HTR numeric measurement detector and periodic magnitude encoder from
``oci.models.htr_number_summary`` to give ``MultimodalTabularPFN`` two complementary numeric channels
over raw longitudinal clinical notes:

1. **Channel A — Study-Adaptive ``[MASK]``-Anchored ``NumKM`` (Explicit Continuous Columns):**
   Replaces extracted measurement spans in each note clause with ``[MASK]`` so frozen
   ``TinyOncBERT`` produces value-invariant contextual anchor states (grouping ``age 52``
   and ``age 81`` into the same concept while deduplicating masked templates across patients).
   Strictly context-only GPU spherical k-means discovers the cohort's numeric concepts and
   populates exact scalar ``float32`` values with genuine ``NaN`` missingness (plus strictly
   context-fitted outlier winsorization and heavy-tail ``log1p``) for ``SparseTabularCausalPFN``.

2. **Channel B — ``NoteNumericStreamData`` for Trainable ``ChunkNumberSummary`` + ``EventTransformer``:**
   Packages per-note pooled ``TinyOncBERT`` embeddings, chronological timestamps, and every
   numeric mention's ``(anchor_hidden_state, exact_value, note_index)`` so ``MultimodalTabularPFN``'s
   ``StructuredTemporalEncoder`` can run HTR's zero-initialized ``ChunkNumberSummary`` over
   sequential notes end-to-end on both raw cohorts and cached ``mmai/v23`` episodes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import inspect
import math
import re
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from oci.models.htr_number_summary import (
    HTR_NUMBER_MAX_VALUE,
    HTR_NUMBER_PATTERN,
)

from .events import _SENTENCE_SPLIT_RE
from .model import MAXSIM_BLOCK, _BIDIRECTIONAL_MODELS, SentenceBatch
from .note_chunks import (
    CLAUSE_STRIP_CHARS,
    NoteChunker,
    encode_mask_anchors_lossless,
    encode_pooled_lossless,
    make_note_chunker,
)
from .note_types import note_type_index

# Exclude non-measurement numeric spans: calendar dates, hyphenated specimen/MRN IDs,
# and numbered list bullets at the beginning of a clause ("2. Performance Status:").
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
_US_DATE_RE = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/](?:19|20)?\d{2}\b")
_MONTH_DATE_RE = re.compile(
    r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+"
    r"\d{1,2}(?:st|nd|rd|th)?(?:,?\s*(?:19|20)\d{2})?\b"
)
_MONTH_YEAR_RE = re.compile(
    r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+(?:19|20)\d{2}\b"
)
_YEAR_CONTEXT_RE = re.compile(r"(?i)\b(?:in|since|from|until|circa|year|dated|on)\s+(?:19|20)\d{2}\b")
_HYPHEN_ID_RE = re.compile(r"\b[A-Za-z]{2,6}-\d+(?:-\d+)*\b")
_LIST_BULLET_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
_DAY_MARKER_RE = re.compile(r"(?i)\[\s*day\s+[-+]?\d+\s*\]|\bday\s+[-+]?\d+\s*:")
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
_WS_RE = re.compile(r"\s+")

# Uncomma'd integers >= 1e7 are almost always MRNs, accession IDs, or phone numbers.
_MAX_UNCOMMA_INT = 1e7
_UNARY_MINUS_PREV_CHARS = frozenset(" \t(:=<>[,;")


def _excluded_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in (
        _DAY_MARKER_RE,
        _ISO_DATE_RE,
        _US_DATE_RE,
        _MONTH_DATE_RE,
        _MONTH_YEAR_RE,
        _YEAR_CONTEXT_RE,
        _HYPHEN_ID_RE,
        _PHONE_RE,
    ):
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    m_bul = _LIST_BULLET_RE.match(text)
    if m_bul is not None:
        spans.append((m_bul.start(), m_bul.end()))
    return spans


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for s0, s1 in spans:
        if start < s1 and end > s0:
            return True
    return False


def extract_sentence_number_mentions(
    sentence: str,
    *,
    mask_token: str = "[MASK]",
) -> tuple[str, tuple[float, ...]]:
    """Extract clinical numeric measurements and replace each span with ``mask_token``.

    Uses ``HTR_NUMBER_PATTERN`` so clinical identifiers (``R05.9``, ``T2N0``, ``BRCA1``) are
    ignored, filters calendar dates/IDs/list bullets, preserves genuine unary minus signs
    (e.g. ``-3.5 kg`` without misparsing ranges like ``12.0-16.0``), and surrounds every
    ``mask_token`` with whitespace so WordPiece/BPE tokenizers map each mention 1-to-1 to a
    single ``mask_token_id``.
    """
    raw = str(sentence or "")
    if not raw:
        return "", ()
    if mask_token and mask_token in raw:
        raw = raw.replace(mask_token, " ")
    if HTR_NUMBER_PATTERN.search(raw) is None:
        return raw, ()

    blocked = _excluded_spans(raw)
    kept: list[tuple[int, int, float]] = []
    for m in HTR_NUMBER_PATTERN.finditer(raw):
        ms, me = m.start(), m.end()
        if _overlaps_any(ms, me, blocked):
            continue
        tok = m.group(0)
        # Skip likely standalone calendar years 1900..2099 (4 digits, no decimal/comma)
        if len(tok) == 4 and tok.isdigit():
            yr = int(tok)
            if 1900 <= yr <= 2099:
                continue
        # Skip huge uncomma'd integers (MRNs/zip+4/accessions)
        if "," not in tok and "." not in tok and len(tok) >= 7:
            if float(tok) >= _MAX_UNCOMMA_INT:
                continue
        try:
            val = float(tok.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        val = min(val, HTR_NUMBER_MAX_VALUE)

        # Preserve genuine unary negative sign (not range separator "12.0-16.0" or "grade-3")
        span_start = ms
        if ms > 0 and raw[ms - 1] == "-":
            if ms == 1 or raw[ms - 2] in _UNARY_MINUS_PREV_CHARS:
                val = -val
                span_start = ms - 1
        kept.append((span_start, me, float(val)))

    if not kept:
        return raw, ()

    parts: list[str] = []
    cursor = 0
    for s0, s1, _ in kept:
        parts.append(raw[cursor:s0])
        parts.append(f" {mask_token} ")
        cursor = s1
    parts.append(raw[cursor:])
    masked = _WS_RE.sub(" ", "".join(parts)).strip()
    return masked, tuple(v for _, _, v in kept)


_SENTENCE_SPLIT_KEEP_RE = re.compile(f"({_SENTENCE_SPLIT_RE.pattern})")


def chunk_number_mentions(chunk: str, *, mask_token: str = "[MASK]") -> tuple[str, tuple[float, ...]]:
    """``extract_sentence_number_mentions`` for a note chunk (``note_chunks``).

    Each clause of the chunk is parsed on its own, trimmed as the clause extractors trim it,
    so the clause-start list-bullet rule still applies inside a chunk; the masked clauses are
    rejoined with the chunk's own separators. Values come in text order.
    """
    raw = str(chunk or "")
    parts = _SENTENCE_SPLIT_KEEP_RE.split(raw)
    values: list[float] = []
    out: list[str] = []
    for k, part in enumerate(parts):
        if k % 2 == 1 or not part:
            out.append(part)
            continue
        lead = len(part) - len(part.lstrip(CLAUSE_STRIP_CHARS))
        keep = len(part.rstrip(CLAUSE_STRIP_CHARS))
        core = part[lead:keep]
        if not core:
            out.append(part)
            continue
        masked_core, vals = extract_sentence_number_mentions(core, mask_token=mask_token)
        values.extend(vals)
        out.append(part[:lead] + masked_core + part[keep:])
    if not values:
        return raw.replace(mask_token, " ") if mask_token and mask_token in raw else raw, ()
    return _WS_RE.sub(" ", "".join(out)).strip(), tuple(values)


def _parse_note_day_ordinal(date_val: Any) -> float | None:
    if not date_val:
        return None
    s = str(date_val).strip()[:10]
    try:
        return float(datetime.strptime(s, "%Y-%m-%d").toordinal())
    except Exception:
        return None


#: How :func:`compute_note_days` and :func:`note_relative_days` treat notes without a usable
#: day: ``"error"`` (the default) refuses them; ``"synthetic_spacing"`` gives each undated note a
#: day 30 days before the next note's slot, ending on day zero (the earlier behavior, for callers
#: that flag such results).
UNDATED_NOTE_DAY_POLICIES = ("error", "synthetic_spacing")


def _positions(indices: Sequence[int]) -> str:
    return f"{list(indices[:20])}{' ...' if len(indices) > 20 else ''}"


def _resolve_note_days(valid_notes: Sequence[Any], undated: str) -> list[float]:
    """One day per note of ``valid_notes`` (non-empty notes, in their order), before ordering.

    The rule of :func:`compute_note_days`: every note's ``day_from_index`` when every note has a
    finite one, otherwise every note's ISO ``date`` as days before the latest date, otherwise
    the ``undated`` policy. A note with a finite ``day_from_index > 0`` (after the index day)
    raises a ``ValueError`` under either policy. Errors name note positions, never note text.
    """
    if undated not in UNDATED_NOTE_DAY_POLICIES:
        raise ValueError(f"undated must be one of {UNDATED_NOTE_DAY_POLICIES}, not {undated!r}")
    n_notes = len(valid_notes)
    explicit: list[float | None] = []
    for n in valid_notes:
        if isinstance(n, dict) and n.get("day_from_index") is not None:
            try:
                v = float(n["day_from_index"])
                explicit.append(v if math.isfinite(v) else None)
            except Exception:
                explicit.append(None)
        else:
            explicit.append(None)

    late = [i for i, v in enumerate(explicit) if v is not None and v > 0.0]
    if late:
        raise ValueError(
            f"cannot compute note days: {len(late)} of {n_notes} non-empty notes (positions "
            f"{_positions(late)}) have day_from_index > 0, after the index day. Notes must be on or "
            "before the index day (day_from_index <= 0)."
        )
    if all(v is not None for v in explicit):
        return [min(0.0, float(v)) for v in explicit]

    ords = [
        _parse_note_day_ordinal(n.get("date")) if isinstance(n, dict) else None
        for n in valid_notes
    ]
    finite_ords = [o for o in ords if o is not None]
    if undated == "error" and len(finite_ords) < n_notes:
        missing = [i for i, (v, o) in enumerate(zip(explicit, ords)) if v is None and o is None]
        if missing:
            problem = (f"{len(missing)} of {n_notes} non-empty notes (positions {_positions(missing)}) have "
                       "neither a finite day_from_index nor an ISO date (YYYY-MM-DD)")
        else:
            problem = (f"the {n_notes} non-empty notes mix day_from_index and ISO dates, which are on "
                       "different clocks")
        raise ValueError(
            f"cannot compute note days: {problem}. Every note needs a day_from_index, or every note an "
            "ISO date. Pass undated='synthetic_spacing' only where results are flagged as having "
            "undated notes."
        )
    if finite_ords:
        max_ord = max(finite_ords)
        return [
            min(0.0, float(o - max_ord)) if o is not None else float(-30.0 * (n_notes - 1 - idx))
            for idx, o in enumerate(ords)
        ]
    return [float(-30.0 * (n_notes - 1 - idx)) for idx in range(n_notes)]


def compute_note_days(notes: Sequence[Any], *, undated: str = "error") -> list[float]:
    """Return chronological non-positive ``day_from_index`` values (one per non-empty note).

    The days are each note's ``day_from_index`` when every note has a finite one; otherwise,
    when every note has an ISO ``date`` (``YYYY-MM-DD``), the days before the latest note's
    date. Any other record has notes without a usable day: ``undated="error"`` raises a
    ``ValueError`` naming their positions (no note text), and ``undated="synthetic_spacing"``
    keeps the earlier fill (each undated note 30 days per position before the last note, dated
    notes on their dates). A note with ``day_from_index > 0`` (after the index day) raises a
    ``ValueError`` under either policy. Days are then made non-decreasing in note order.
    """
    if undated not in UNDATED_NOTE_DAY_POLICIES:
        raise ValueError(f"undated must be one of {UNDATED_NOTE_DAY_POLICIES}, not {undated!r}")
    valid_notes = [n for n in (notes or ()) if note_text(n)]
    if not valid_notes:
        return []
    days = _resolve_note_days(valid_notes, undated)

    # Enforce monotonic non-decreasing <= 0 order for EventTransformer clock safety
    out = [min(0.0, days[0])]
    for d in days[1:]:
        out.append(min(0.0, max(out[-1], d)))
    return out


def note_relative_days(notes: Sequence[Any], *, undated: str = "error") -> list[float]:
    """Sorted days of a patient's non-empty notes, for the note timeline and cadence columns.

    The days follow :func:`compute_note_days`'s rule and ``undated`` policy (and refuse
    ``day_from_index > 0``), but keep each note's own day, sorted, rather than making them
    non-decreasing in note order; for notes in chronological order the two agree.
    """
    valid_notes = [n for n in (notes or ()) if note_text(n)]
    if not valid_notes:
        if undated not in UNDATED_NOTE_DAY_POLICIES:
            raise ValueError(f"undated must be one of {UNDATED_NOTE_DAY_POLICIES}, not {undated!r}")
        return []
    return sorted(_resolve_note_days(valid_notes, undated))


def days_to_event_times(days: Sequence[float]) -> list[list[float]]:
    """Convert non-decreasing ``day_from_index <= 0`` list to ``EventTransformer`` 3-d times."""
    times: list[list[float]] = []
    prev: float | None = None
    for d in days:
        day = min(0.0, float(d))
        if prev is None:
            elapsed = 0.0
            is_first = 1.0
        else:
            elapsed = max(0.0, day - prev)
            is_first = 0.0
        times.append([math.log1p(-day), math.log1p(elapsed), is_first])
        prev = day
    return times


def note_text(note: Any) -> str | None:
    """A note's text (dict notes carry it under ``"text"``), or ``None`` when it is empty."""
    text = note.get("text") if isinstance(note, dict) else note
    return str(text) if text else None


def chunk_cohort_notes(rows: Sequence[dict], chunker: NoteChunker) -> list[list[list[str]]]:
    """Each patient's per-note chunks (non-empty notes, in order), from one chunker call."""
    texts = [[t for t in (note_text(n) for n in (row.get("notes") or ())) if t] for row in rows]
    flat = iter(chunker([t for patient in texts for t in patient]))
    return [[next(flat) for _ in patient] for patient in texts]


def note_clauses_with_notes(
    notes: Sequence[Any],
    *,
    max_sentences: int = 320,
    min_chars: int = 12,
    numeric_min_chars: int = 5,
    balanced: bool = True,
    chunker: NoteChunker | None = None,
    note_units: Sequence[Sequence[str]] | None = None,
    undated_note_days: str = "error",
    unit_total_out: list[int] | None = None,
) -> tuple[list[tuple[str, int, float]], list[float]]:
    """Extract note clauses preserving chronological ``(clause, note_idx, note_pos)`` metadata.

    Allows compact numeric lines (e.g., ``"Age: 81"``, ``"ECOG: 2"``, ``"NLR: 3.0"``) down to
    ``numeric_min_chars`` whenever the clause contains both a letter and a digit, while keeping
    ``min_chars`` for purely lexical prose.

    With ``chunker`` (``note_chunks.make_note_chunker``) the units are each note's
    token-budget chunks instead of its clauses, no length filter applies, and the ordering,
    deduplication, and ``max_sentences`` cap are the same. ``note_units`` passes chunks
    computed beforehand (one list per non-empty note, as ``chunk_cohort_notes`` returns).
    ``undated_note_days`` is :func:`compute_note_days`'s ``undated`` policy.

    ``unit_total_out`` (a list) receives the number of units the patient has before the
    ``max_sentences`` cap (after the same deduplication: within each note when ``balanced``,
    across notes otherwise), so ``len(result) / total`` is the patient's unit retention.
    """
    valid_notes = [n for n in (notes or ()) if note_text(n)]
    note_days = compute_note_days(valid_notes, undated=undated_note_days)
    n_notes = len(valid_notes)
    if n_notes == 0:
        if unit_total_out is not None:
            unit_total_out.append(0)
        return [], []

    note_chunks = note_units
    if note_chunks is None and chunker is not None:
        note_chunks = chunker([note_text(n) for n in valid_notes])
    if note_chunks is not None and len(note_chunks) != n_notes:
        raise ValueError(f"note_units has {len(note_chunks)} entries for {n_notes} non-empty notes")
    per_note_clauses: list[tuple[int, list[str]]] = []
    for n_idx, note in enumerate(valid_notes):
        text = note.get("text") if isinstance(note, dict) else note
        raw: list[str] = []
        for chunk in (() if note_chunks is not None else _SENTENCE_SPLIT_RE.split(str(text))):
            clause = chunk.strip(" \t\r\n*-•:|#`")
            if not any(ch.isalpha() for ch in clause):
                continue
            has_digit = any(ch.isdigit() for ch in clause)
            req = numeric_min_chars if has_digit else min_chars
            if len(clause) < req:
                continue
            raw.append(clause)
        if note_chunks is not None:
            raw = list(note_chunks[n_idx])
        if not raw:
            continue
        if balanced:
            lo, hi = 0, len(raw) - 1
            ordered: list[str] = []
            take_tail = True
            while lo <= hi:
                if take_tail:
                    ordered.append(raw[hi])
                    hi -= 1
                else:
                    ordered.append(raw[lo])
                    lo += 1
                take_tail = not take_tail
            per_note_clauses.append((n_idx, ordered))
        else:
            per_note_clauses.append((n_idx, raw))

    if unit_total_out is not None:
        if balanced:
            unit_total_out.append(sum(len(set(clauses)) for _, clauses in per_note_clauses))
        else:
            unit_total_out.append(len({cl for _, clauses in per_note_clauses for cl in clauses}))
    if not per_note_clauses:
        return [], note_days

    denom = float(max(n_notes - 1, 1))
    out: list[tuple[str, int, float]] = []
    if not balanced:
        seen: set[str] = set()
        for n_idx, clauses in per_note_clauses:
            pos = float(n_idx) / denom if n_notes > 1 else 1.0
            for cl in clauses:
                if cl in seen:
                    continue
                seen.add(cl)
                out.append((cl, n_idx, pos))
                if len(out) >= max_sentences:
                    return out, note_days
        return out, note_days

    # Balanced round-robin across notes (most recent notes get tie-break priority when tight),
    # deduplicating within each note so repeated longitudinal lab measurements across distinct
    # visits are preserved with their respective chronological note_idx!
    note_lists = list(reversed(per_note_clauses))
    cursors = [0] * len(note_lists)
    seen_per_note = [set() for _ in note_lists]
    active = len(note_lists)
    while active > 0 and len(out) < max_sentences:
        active = 0
        for idx, (n_idx, clauses) in enumerate(note_lists):
            c = cursors[idx]
            sn = seen_per_note[idx]
            while c < len(clauses) and clauses[c] in sn:
                c += 1
            if c < len(clauses):
                cl = clauses[c]
                sn.add(cl)
                pos = float(n_idx) / denom if n_notes > 1 else 1.0
                out.append((cl, n_idx, pos))
                cursors[idx] = c + 1
                active += 1
                if len(out) >= max_sentences:
                    return out, note_days
            else:
                cursors[idx] = len(clauses)
    return out, note_days


# ==============================================================================
# 1. FROZEN TINYONCBERT [MASK]-ANCHOR ENCODING & NOTE STREAM PACKAGING
# ==============================================================================
@dataclass
class NumberMentionBatch:
    """Deduplicated ``[MASK]``-anchored numeric mentions for a cohort of patients."""

    unique_embs: torch.Tensor  # (U, D) float32 L2-normalized anchor states
    flat_emb_idx: torch.Tensor  # (M,) long -> index in unique_embs
    values: torch.Tensor  # (M,) float32 exact scalar values
    patient_ids: torch.Tensor  # (M,) long in [0, num_patients)
    note_pos: torch.Tensor  # (M,) float32 in [0, 1]
    note_idx: torch.Tensor  # (M,) long per-patient chronological note index
    num_patients: int
    unique_templates: tuple[str, ...] = ()


@dataclass
class NoteNumericStreamData:
    """Chronological per-note embeddings + numeric mentions for ``NoteNumberTemporalEncoder``.

    The optional chunk stream (``ExplicitFeatureConfig.note_chunk_stream``) adds every text
    unit's embedding (``chunk_embs``, float16) with its note (``chunk_note_idx``, sorted like
    ``mention_note_idx``) for learned pooling within each note
    (``MultimodalPFNConfig.note_chunk_pooling``); ``note_type_ids`` holds each note's
    canonical type (``note_types``, ``-1`` unknown) for ``note_type_embedding``. All three
    are ``None`` in streams built without them.
    """

    note_embs: torch.Tensor  # (TotalNotes, D) float32
    note_times: torch.Tensor  # (TotalNotes, 3) float32
    note_days: list[list[float]]  # len == num_patients
    note_lengths: list[int]  # len == num_patients, sum == TotalNotes
    mention_ctx: torch.Tensor  # (TotalMentions, D) float32
    mention_vals: torch.Tensor  # (TotalMentions,) float32
    mention_note_idx: torch.Tensor  # (TotalMentions,) long sorted in [0, TotalNotes)
    chunk_embs: torch.Tensor | None = None  # (TotalChunks, D) float16
    chunk_note_idx: torch.Tensor | None = None  # (TotalChunks,) long (CPU) sorted in [0, TotalNotes)
    note_type_ids: torch.Tensor | None = None  # (TotalNotes,) long (CPU), -1 unknown

    @property
    def num_patients(self) -> int:
        return len(self.note_lengths)

    def to(self, device: str | torch.device) -> "NoteNumericStreamData":
        dev = torch.device(device)
        return NoteNumericStreamData(
            note_embs=self.note_embs.to(dev),
            note_times=self.note_times.to(dev),
            note_days=self.note_days,
            note_lengths=self.note_lengths,
            mention_ctx=self.mention_ctx.to(dev),
            mention_vals=self.mention_vals.to(dev),
            mention_note_idx=self.mention_note_idx.to("cpu", dtype=torch.long),
            chunk_embs=None if self.chunk_embs is None else self.chunk_embs.to(dev),
            chunk_note_idx=None if self.chunk_note_idx is None else self.chunk_note_idx.to("cpu", dtype=torch.long),
            note_type_ids=None if self.note_type_ids is None else self.note_type_ids.to("cpu", dtype=torch.long),
        )

    def slice_patients(self, start: int, end: int) -> "NoteNumericStreamData":
        """Slice to patient range ``[start, end)`` without copying untouched patients."""
        n_start = int(sum(self.note_lengths[:start]))
        sub_lengths = list(self.note_lengths[start:end])
        n_count = int(sum(sub_lengths))
        n_end = n_start + n_count
        sub_days = list(self.note_days[start:end])

        m_idx = self.mention_note_idx.to("cpu", dtype=torch.long)
        lo = int(torch.searchsorted(m_idx, n_start, right=False).item())
        hi = int(torch.searchsorted(m_idx, n_end, right=False).item())
        chunk_embs = chunk_idx = None
        if self.chunk_embs is not None and self.chunk_note_idx is not None:
            c_idx = self.chunk_note_idx.to("cpu", dtype=torch.long)
            c_lo = int(torch.searchsorted(c_idx, n_start, right=False).item())
            c_hi = int(torch.searchsorted(c_idx, n_end, right=False).item())
            chunk_embs = self.chunk_embs[c_lo:c_hi]
            chunk_idx = c_idx[c_lo:c_hi] - n_start
        return NoteNumericStreamData(
            note_embs=self.note_embs[n_start:n_end],
            note_times=self.note_times[n_start:n_end],
            note_days=sub_days,
            note_lengths=sub_lengths,
            mention_ctx=self.mention_ctx[lo:hi],
            mention_vals=self.mention_vals[lo:hi],
            mention_note_idx=(m_idx[lo:hi] - n_start),
            chunk_embs=chunk_embs,
            chunk_note_idx=chunk_idx,
            note_type_ids=None if self.note_type_ids is None else self.note_type_ids[n_start:n_end],
        )

    def select_notes(self, keep_global: Sequence[int], new_lengths: list[int], new_days: list[list[float]],
                     device: str | torch.device) -> NoteNumericStreamData:
        """The stream restricted to the notes ``keep_global`` (global indices, in order).

        ``new_lengths`` and ``new_days`` describe the retained notes per patient; note times
        are recomputed from ``new_days``, and mentions and chunks are kept with their notes.
        """
        dev = torch.device(device)
        total = len(self.note_embs)
        old_to_new = np.full(total, -1, dtype=np.int64)
        old_to_new[np.asarray(list(keep_global), dtype=np.int64)] = np.arange(len(keep_global))
        if not len(keep_global):
            out = NoteNumericStreamData.empty(len(new_lengths), int(self.note_embs.shape[1]), dev)
            out.note_days = [list(d) for d in new_days]
            if self.chunk_embs is not None and self.chunk_note_idx is not None:
                out.chunk_embs = self.chunk_embs[:0]
                out.chunk_note_idx = torch.empty((0,), dtype=torch.long)
            if self.note_type_ids is not None:
                out.note_type_ids = torch.empty((0,), dtype=torch.long)
            return out
        kg = torch.as_tensor(np.asarray(list(keep_global), dtype=np.int64), device=self.note_embs.device)
        flat_times = [t for d in new_days for t in days_to_event_times(d)]

        def _remap(idx: torch.Tensor | None, *rows: torch.Tensor):
            if idx is None:
                return None, rows
            cpu = idx.detach().cpu().numpy().astype(np.int64)
            mapped = old_to_new[cpu] if len(cpu) else cpu
            keep = mapped >= 0
            sel = torch.from_numpy(np.flatnonzero(keep))
            new_rows = tuple(r[sel.to(r.device)] for r in rows)
            return torch.from_numpy(mapped[keep]).to(dtype=torch.long), new_rows

        m_idx, (m_ctx, m_vals) = _remap(self.mention_note_idx, self.mention_ctx, self.mention_vals)
        c_idx, c_rows = (None, (None,))
        if self.chunk_embs is not None and self.chunk_note_idx is not None:
            c_idx, c_rows = _remap(self.chunk_note_idx, self.chunk_embs)
        return NoteNumericStreamData(
            note_embs=self.note_embs[kg],
            note_times=torch.tensor(flat_times, device=dev, dtype=torch.float32).reshape(-1, 3),
            note_days=[list(d) for d in new_days],
            note_lengths=list(new_lengths),
            mention_ctx=m_ctx,
            mention_vals=m_vals,
            mention_note_idx=m_idx,
            chunk_embs=c_rows[0],
            chunk_note_idx=c_idx,
            note_type_ids=None if self.note_type_ids is None else self.note_type_ids[kg.cpu()],
        )

    @staticmethod
    def empty(num_patients: int, hidden_dim: int, device: str | torch.device) -> "NoteNumericStreamData":
        dev = torch.device(device)
        return NoteNumericStreamData(
            note_embs=torch.empty((0, hidden_dim), device=dev, dtype=torch.float32),
            note_times=torch.empty((0, 3), device=dev, dtype=torch.float32),
            note_days=[[] for _ in range(num_patients)],
            note_lengths=[0] * num_patients,
            mention_ctx=torch.empty((0, hidden_dim), device=dev, dtype=torch.float32),
            mention_vals=torch.empty((0,), device=dev, dtype=torch.float32),
            mention_note_idx=torch.empty((0,), device="cpu", dtype=torch.long),
        )


#: Share of a cohort's patients that must meet ``min_chunk_retention`` (the patient at the 90th
#: percentile of unit count, since retention under a cap falls with record length).
RETENTION_PATIENT_SHARE = 0.90


def _share_reached(ret: np.ndarray) -> float:
    """The highest retention that at least :data:`RETENTION_PATIENT_SHARE` of the patients reach
    (an order statistic, so ``p10 >= floor`` exactly when that share of patients is at the floor)."""
    s = np.sort(np.asarray(ret, dtype=np.float64))
    need = max(1, math.ceil(RETENTION_PATIENT_SHARE * len(s) - 1e-9))
    return float(s[len(s) - need])


def chunk_retention_summary(unit_counts) -> dict[str, Any]:
    """Unit retention of a cohort from per-patient ``(kept, total)`` counts.

    Returns patients, kept and total units, the highest retention that 90% of the patients
    reach (``p10``, the long-record end: an order statistic, not an interpolated quantile, so a
    cohort passes a floor exactly when 90% of its patients meet it), the median, the minimum, the
    mean, the number of patients below full retention, and the 50th and 90th percentiles of
    the total unit count.
    """
    arr = np.asarray(unit_counts.cpu() if hasattr(unit_counts, "cpu") else unit_counts, dtype=np.float64)
    arr = arr.reshape(-1, 2)
    if len(arr) == 0:
        return {"patients": 0, "kept_units": 0, "total_units": 0, "p10": 1.0, "median": 1.0, "min": 1.0,
                "mean": 1.0, "patients_truncated": 0, "units_p50": 0.0, "units_p90": 0.0}
    kept, total = arr[:, 0], arr[:, 1]
    ret = np.where(total > 0, kept / np.maximum(total, 1.0), 1.0)
    return {
        "patients": len(arr),
        "kept_units": int(kept.sum()),
        "total_units": int(total.sum()),
        "p10": _share_reached(ret),
        "median": float(np.median(ret)),
        "min": float(ret.min()),
        "mean": float(ret.mean()),
        "patients_truncated": int((kept < total).sum()),
        "units_p50": float(np.quantile(total, 0.5)),
        "units_p90": float(np.quantile(total, 0.9)),
    }


class ChunkRetentionError(ValueError):
    """:func:`check_chunk_retention`'s failure.

    Its text gives the cohort's retention quantiles; :meth:`counts_message` gives counts only
    (patients below the floor, patients, and the unit cap), which the sealed evaluator shows on
    sealed tiers instead.
    """

    def __init__(self, message: str, *, patients_below: int, patients: int, min_retention: float,
                 cap: int | None = None) -> None:
        super().__init__(message)
        self.patients_below = int(patients_below)
        self.patients = int(patients)
        self.min_retention = float(min_retention)
        self.cap = None if cap is None else int(cap)

    def __reduce__(self):
        return (_chunk_retention_error,
                (str(self), self.patients_below, self.patients, self.min_retention, self.cap))

    def counts_message(self) -> str:
        """The failure as integers only: patients below the floor (as a whole percent), and the cap."""
        percent = self.min_retention * 100.0
        floor = f"{int(round(percent))}%" if abs(percent - round(percent)) < 1e-9 else "min_chunk_retention"
        cap = "" if self.cap is None else f"; cap {self.cap}"
        return (f"note-unit retention check failed: {self.patients_below} of {self.patients} patients "
                f"below {floor} retention{cap}")


def _chunk_retention_error(message: str, patients_below: int, patients: int, min_retention: float,
                           cap: int | None) -> ChunkRetentionError:
    return ChunkRetentionError(message, patients_below=patients_below, patients=patients,
                               min_retention=min_retention, cap=cap)


def check_chunk_retention(unit_counts, min_retention: float, *, where: str = "cohort",
                          cap: int | None = None) -> dict[str, Any]:
    """Fail closed (:class:`ChunkRetentionError`, a ``ValueError``) unless 90% of the patients keep
    ``min_retention`` of their units.

    ``unit_counts`` holds ``(kept, total)`` per patient, and ``cap`` is the per-patient unit cap
    (``max_sentences``), reported by :meth:`ChunkRetentionError.counts_message`. Returns
    :func:`chunk_retention_summary`.
    """
    summary = chunk_retention_summary(unit_counts)
    if min_retention > 0.0 and summary["p10"] < float(min_retention):
        arr = np.asarray(unit_counts.cpu() if hasattr(unit_counts, "cpu") else unit_counts,
                         dtype=np.float64).reshape(-1, 2)
        ret = np.where(arr[:, 1] > 0, arr[:, 0] / np.maximum(arr[:, 1], 1.0), 1.0)
        raise ChunkRetentionError(
            f"{where}: note-unit retention {summary['p10']:.4f} at the 10th percentile of patients is below "
            f"min_chunk_retention={min_retention:g} (median {summary['median']:.4f}, min {summary['min']:.4f}, "
            f"{summary['patients_truncated']} of {summary['patients']} patients truncated; 90th percentile "
            f"of units per patient {summary['units_p90']:.0f}); raise max_sentences",
            patients_below=int((ret < float(min_retention)).sum()),
            patients=summary["patients"],
            min_retention=min_retention,
            cap=cap,
        )
    return summary


def slice_number_mention_batch(nb: NumberMentionBatch, start: int, end: int) -> NumberMentionBatch:
    """Slice a ``NumberMentionBatch`` to patient range ``[start, end)`` without query leakage."""
    mask = (nb.patient_ids >= start) & (nb.patient_ids < end)
    sub_flat = nb.flat_emb_idx[mask]
    sub_vals = nb.values[mask]
    sub_pat = nb.patient_ids[mask] - start
    sub_pos = nb.note_pos[mask]
    sub_nidx = nb.note_idx[mask]
    if len(sub_flat) == 0:
        return NumberMentionBatch(
            unique_embs=nb.unique_embs.new_empty((0, nb.unique_embs.shape[1])),
            flat_emb_idx=sub_flat,
            values=sub_vals,
            patient_ids=sub_pat,
            note_pos=sub_pos,
            note_idx=sub_nidx,
            num_patients=end - start,
            unique_templates=(),
        )
    used_uniq, inv = torch.unique(sub_flat, sorted=True, return_inverse=True)
    sub_templates = (
        tuple(nb.unique_templates[int(i)] for i in used_uniq.tolist())
        if nb.unique_templates
        else ()
    )
    return NumberMentionBatch(
        unique_embs=nb.unique_embs[used_uniq.to(nb.unique_embs.device)],
        flat_emb_idx=inv,
        values=sub_vals,
        patient_ids=sub_pat,
        note_pos=sub_pos,
        note_idx=sub_nidx,
        num_patients=end - start,
        unique_templates=sub_templates,
    )


@torch.no_grad()
def encode_masked_number_templates(
    masked_templates: Sequence[str],
    expected_counts: Sequence[int],
    backbone,
    tokenizer,
    device: str | torch.device,
    *,
    batch_size: int = 512,
    max_length: int = 96,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Encode unique ``[MASK]``-templated clauses and extract L2-normed ``[MASK]`` anchor states.

    Returns ``(anchor_embs, slot_indices_per_template)`` where ``slot_indices_per_template[t]``
    contains the row indices in ``anchor_embs`` for each kept ``[MASK]`` occurrence in template
    ``t`` (length ``<= expected_counts[t]`` when a long clause truncates at ``max_length``).
    """
    dev = torch.device(device)
    hidden_size = int(backbone.config.hidden_size)
    n_tpl = len(masked_templates)
    if n_tpl == 0:
        return torch.empty((0, hidden_size), device=dev, dtype=torch.float32), []

    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is None:
        mask_id = getattr(tokenizer, "unk_token_id", None)
    if mask_id is None:
        raise RuntimeError("Tokenizer must define mask_token_id (or unk_token_id) for NumKM")
    mask_id = int(mask_id)

    accepts_use_cache = "use_cache" in inspect.signature(backbone.forward).parameters
    limit = int(getattr(backbone.config, "max_position_embeddings", max_length))
    eff_len = min(int(max_length), limit)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    order = sorted(range(n_tpl), key=lambda i: (len(masked_templates[i]), i))
    embs_chunks: list[torch.Tensor] = []
    slot_indices: list[list[int]] = [[] for _ in range(n_tpl)]
    cursor = 0

    for start in range(0, n_tpl, batch_size):
        b_ord = order[start : start + batch_size]
        b_txt = [masked_templates[i] for i in b_ord]
        enc = tokenizer(
            b_txt,
            padding=True,
            truncation=True,
            max_length=eff_len,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(dev)
        kwargs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if accepts_use_cache:
            kwargs["use_cache"] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hidden = backbone(**kwargs).last_hidden_state
        hidden = hidden.float()

        is_mask = enc["input_ids"] == mask_id  # (B, L)
        pos_rc = torch.nonzero(is_mask, as_tuple=False)  # (K, 2) sorted by (row, col)
        if len(pos_rc) == 0:
            continue

        # Collect anchors up to expected_counts[tpl_idx] per row
        rows_cpu = pos_rc[:, 0].tolist()
        cols_cpu = pos_rc[:, 1].tolist()
        keep_rows: list[int] = []
        keep_cols: list[int] = []
        per_row_seen: dict[int, int] = {}
        for r_i, c_i in zip(rows_cpu, cols_cpu):
            tpl_idx = b_ord[r_i]
            seen_cnt = per_row_seen.get(r_i, 0)
            if seen_cnt < int(expected_counts[tpl_idx]):
                keep_rows.append(r_i)
                keep_cols.append(c_i)
                slot_indices[tpl_idx].append(cursor)
                cursor += 1
                per_row_seen[r_i] = seen_cnt + 1

        if keep_rows:
            r_t = torch.tensor(keep_rows, device=dev, dtype=torch.long)
            c_t = torch.tensor(keep_cols, device=dev, dtype=torch.long)
            gathered = F.normalize(hidden[r_t, c_t], p=2, dim=-1)
            embs_chunks.append(gathered)

    if not embs_chunks:
        return torch.empty((0, hidden_size), device=dev, dtype=torch.float32), slot_indices
    return torch.cat(embs_chunks, dim=0), slot_indices


@torch.no_grad()
def encode_cohort_notes_and_numbers(
    rows: list[dict],
    backbone,
    tokenizer,
    device: str | torch.device,
    *,
    need_sent: bool = True,
    need_latest_sent: bool = False,
    need_num: bool = True,
    need_note_stream: bool = False,
    balanced_sentences: bool = True,
    max_sentences: int = 320,
    min_chars: int = 12,
    batch_size: int = 256,
    max_length: int = 96,
    note_chunk_tokens: int = 0,
    undated_note_days: str = "error",
    need_chunk_stream: bool = False,
    need_note_types: bool = False,
    unit_counts_out: list[tuple[int, int]] | None = None,
    chunk_texts_out: list[str] | None = None,
) -> tuple[
    SentenceBatch | None,
    SentenceBatch | None,
    NumberMentionBatch | None,
    NoteNumericStreamData | None,
]:
    """Unified frozen ``TinyOncBERT`` pass for sentences, ``[MASK]`` numeric anchors, and note streams.

    Sentence embeddings are pooled per note at zero extra BERT cost to populate
    ``NoteNumericStreamData`` alongside the ``[MASK]``-anchored numeric mentions.

    ``note_chunk_tokens > 0`` makes the text units clause-aware chunks of at most that many
    tokens (``note_chunks``), parses numbers per chunk with ``chunk_number_mentions``, and
    encodes both without truncation; ``0`` keeps the legacy clause units, whose encoder
    passes cut text at ``max_length`` tokens. ``undated_note_days`` is
    :func:`compute_note_days`'s ``undated`` policy (``"error"``: every note needs a day).

    With ``need_note_stream``, ``need_chunk_stream`` adds every selected unit's embedding and
    note to the stream (``chunk_embs``, ``chunk_note_idx``) and ``need_note_types`` each
    note's canonical type (``note_type_ids``, :func:`note_types.note_type_index`).
    ``unit_counts_out`` (a list) receives ``(kept, total)`` units per patient, ``total``
    counted before the ``max_sentences`` cap (:func:`note_clauses_with_notes`).
    ``chunk_texts_out`` (a list, with ``need_chunk_stream``) receives each unit's text in the
    chunk stream's order, so a cache can key repeated units by their text.
    """
    dev = torch.device(device)
    n_pats = len(rows)
    hidden_size = int(backbone.config.hidden_size)
    mask_token = str(getattr(tokenizer, "mask_token", None) or "[MASK]")
    lossless = int(note_chunk_tokens) > 0
    chunker = make_note_chunker(tokenizer, int(note_chunk_tokens)) if lossless else None
    parse_mentions = chunk_number_mentions if lossless else extract_sentence_number_mentions

    per_pat_clauses: list[list[tuple[str, int, float]]] = []
    per_pat_days: list[list[float]] = []
    per_pat_latest: list[list[str]] | None = [] if (need_sent and need_latest_sent) else None

    cohort_units = chunk_cohort_notes(rows, chunker) if chunker is not None else None
    unit_totals: list[int] | None = [] if unit_counts_out is not None else None
    for p_i, row in enumerate(rows):
        notes = row.get("notes") or ()
        units = cohort_units[p_i] if cohort_units is not None else None
        clauses_meta, note_days = note_clauses_with_notes(
            notes,
            max_sentences=max_sentences if balanced_sentences else 128,
            min_chars=min_chars if balanced_sentences else 8,
            numeric_min_chars=5,
            balanced=balanced_sentences,
            note_units=units,
            undated_note_days=undated_note_days,
            unit_total_out=unit_totals,
        )
        if unit_counts_out is not None:
            unit_counts_out.append((len(clauses_meta), int(unit_totals[-1])))
        per_pat_clauses.append(clauses_meta)
        per_pat_days.append(note_days)
        if per_pat_latest is not None:
            if notes:
                last_units = None
                if units is not None:
                    last_units = [units[-1]] if note_text(notes[-1]) else []
                lat_meta, _ = note_clauses_with_notes(
                    [notes[-1]],
                    max_sentences=128,
                    min_chars=min_chars if balanced_sentences else 8,
                    numeric_min_chars=5,
                    balanced=balanced_sentences,
                    note_units=last_units,
                    undated_note_days=undated_note_days,
                )
                per_pat_latest.append([c for c, _, _ in lat_meta])
            else:
                per_pat_latest.append([])

    # 1. Sentence embeddings (shared by SentKM and per-note mean pooling for NoteNumericStreamData)
    sb_all: SentenceBatch | None = None
    sb_latest: SentenceBatch | None = None
    sent_text_to_id: dict[str, int] = {}
    sent_unique_embs: torch.Tensor | None = None

    if need_sent or need_note_stream:
        uniq_set = {c for clauses in per_pat_clauses for c, _, _ in clauses}
        if per_pat_latest is not None:
            uniq_set.update(c for clauses in per_pat_latest for c in clauses)
        uniq_texts = tuple(sorted(uniq_set))
        if not uniq_texts:
            sent_unique_embs = torch.empty((0, hidden_size), device=dev, dtype=torch.float32)
            empty_sb = SentenceBatch(
                unique_embs=sent_unique_embs,
                flat_idx=torch.empty((0,), device=dev, dtype=torch.long),
                patient_ids=torch.empty((0,), device=dev, dtype=torch.long),
                num_patients=n_pats,
                unique_texts=(),
            )
            if need_sent:
                sb_all = empty_sb
                sb_latest = empty_sb if need_latest_sent else None
        else:
            is_bidir = getattr(backbone.config, "model_type", "") in _BIDIRECTIONAL_MODELS
            accepts_use_cache = "use_cache" in inspect.signature(backbone.forward).parameters
            limit = int(getattr(backbone.config, "max_position_embeddings", max_length))
            eff_len = min(int(max_length), limit)
            use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

            sent_text_to_id = {text: idx for idx, text in enumerate(uniq_texts)}
            order = sorted(range(len(uniq_texts)), key=lambda i: (len(uniq_texts[i]), uniq_texts[i]))
            sent_unique_embs = torch.empty((len(uniq_texts), hidden_size), device=dev, dtype=torch.float32)
            if lossless:
                sent_unique_embs = encode_pooled_lossless(
                    uniq_texts, backbone, tokenizer, dev, max_length=max_length, batch_size=batch_size
                )
                order = []  # the legacy truncating pass below is skipped

            for start in range(0, len(order), batch_size):
                b_ord = order[start : start + batch_size]
                b_txt = [uniq_texts[i] for i in b_ord]
                enc = tokenizer(
                    b_txt,
                    padding=True,
                    truncation=True,
                    max_length=eff_len,
                    return_tensors="pt",
                    return_attention_mask=True,
                ).to(dev)
                kwargs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
                if accepts_use_cache:
                    kwargs["use_cache"] = False
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    hidden = backbone(**kwargs).last_hidden_state
                hidden = hidden.float()
                mask = enc["attention_mask"]
                if is_bidir:
                    w = mask.unsqueeze(-1).float()
                    pooled = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                else:
                    last_pos = mask.sum(dim=1).clamp_min(1) - 1
                    pooled = hidden[torch.arange(len(b_txt), device=dev), last_pos]
                pooled = F.normalize(pooled, p=2, dim=-1)
                sent_unique_embs[torch.tensor(b_ord, device=dev, dtype=torch.long)] = pooled

            if need_sent:
                f_idx, p_ids = [], []
                for p_i, clauses in enumerate(per_pat_clauses):
                    for c, _, _ in clauses:
                        f_idx.append(sent_text_to_id[c])
                        p_ids.append(p_i)
                sb_all = SentenceBatch(
                    unique_embs=sent_unique_embs,
                    flat_idx=torch.tensor(f_idx, device=dev, dtype=torch.long),
                    patient_ids=torch.tensor(p_ids, device=dev, dtype=torch.long),
                    num_patients=n_pats,
                    unique_texts=uniq_texts,
                )
                if per_pat_latest is not None:
                    lf_idx, lp_ids = [], []
                    for p_i, clauses in enumerate(per_pat_latest):
                        for c in clauses:
                            lf_idx.append(sent_text_to_id[c])
                            lp_ids.append(p_i)
                    sb_latest = SentenceBatch(
                        unique_embs=sent_unique_embs,
                        flat_idx=torch.tensor(lf_idx, device=dev, dtype=torch.long),
                        patient_ids=torch.tensor(lp_ids, device=dev, dtype=torch.long),
                        num_patients=n_pats,
                        unique_texts=uniq_texts,
                    ).compact()

    # 2. [MASK]-anchored numeric mention pass (deduplicated across masked templates!)
    nb: NumberMentionBatch | None = None
    if need_num or need_note_stream:
        tpl_to_id: dict[str, int] = {}
        uniq_tpls: list[str] = []
        tpl_counts: list[int] = []
        raw_mentions: list[tuple[int, int, float, int, float, int]] = []
        # tuple: (tpl_id, slot_i, value, patient_id, note_pos, note_idx)

        clause_parse_cache: dict[str, tuple[str, tuple[float, ...]]] = {}
        for p_i, clauses in enumerate(per_pat_clauses):
            for cl, n_idx, n_pos in clauses:
                parsed = clause_parse_cache.get(cl)
                if parsed is None:
                    parsed = parse_mentions(cl, mask_token=mask_token)
                    clause_parse_cache[cl] = parsed
                masked, vals = parsed
                if not vals:
                    continue
                tid = tpl_to_id.get(masked)
                if tid is None:
                    tid = len(uniq_tpls)
                    tpl_to_id[masked] = tid
                    uniq_tpls.append(masked)
                    tpl_counts.append(len(vals))
                else:
                    if len(vals) > tpl_counts[tid]:
                        tpl_counts[tid] = len(vals)
                for s_i, v in enumerate(vals):
                    raw_mentions.append((tid, s_i, v, p_i, n_pos, n_idx))

        if not raw_mentions:
            nb = NumberMentionBatch(
                unique_embs=torch.empty((0, hidden_size), device=dev, dtype=torch.float32),
                flat_emb_idx=torch.empty((0,), device=dev, dtype=torch.long),
                values=torch.empty((0,), device=dev, dtype=torch.float32),
                patient_ids=torch.empty((0,), device=dev, dtype=torch.long),
                note_pos=torch.empty((0,), device=dev, dtype=torch.float32),
                note_idx=torch.empty((0,), device=dev, dtype=torch.long),
                num_patients=n_pats,
                unique_templates=(),
            )
        else:
            encode_templates = encode_mask_anchors_lossless if lossless else encode_masked_number_templates
            anchor_embs, slot_indices = encode_templates(
                uniq_tpls,
                tpl_counts,
                backbone,
                tokenizer,
                dev,
                batch_size=batch_size,
                max_length=max_length,
            )
            emb_templates: list[str] = [""] * len(anchor_embs)
            for tid, slots in enumerate(slot_indices):
                for s_i, emb_row in enumerate(slots):
                    emb_templates[emb_row] = f"{uniq_tpls[tid]} [#{s_i}]" if len(slots) > 1 else uniq_tpls[tid]

            m_emb, m_val, m_pat, m_pos, m_nidx = [], [], [], [], []
            for tid, s_i, v, p_i, n_pos, n_idx in raw_mentions:
                slots = slot_indices[tid]
                if s_i < len(slots):
                    m_emb.append(slots[s_i])
                    m_val.append(v)
                    m_pat.append(p_i)
                    m_pos.append(n_pos)
                    m_nidx.append(n_idx)

            nb = NumberMentionBatch(
                unique_embs=anchor_embs,
                flat_emb_idx=torch.tensor(m_emb, device=dev, dtype=torch.long),
                values=torch.tensor(m_val, device=dev, dtype=torch.float32),
                patient_ids=torch.tensor(m_pat, device=dev, dtype=torch.long),
                note_pos=torch.tensor(m_pos, device=dev, dtype=torch.float32),
                note_idx=torch.tensor(m_nidx, device=dev, dtype=torch.long),
                num_patients=n_pats,
                unique_templates=tuple(emb_templates),
            )

    # 3. Package per-note pooled embeddings + sorted numeric mentions for NoteNumberTemporalEncoder
    note_stream: NoteNumericStreamData | None = None
    if need_note_stream:
        note_lengths = [len(d) for d in per_pat_days]
        total_notes = sum(note_lengths)
        if total_notes == 0:
            note_stream = NoteNumericStreamData.empty(n_pats, hidden_size, dev)
            if need_chunk_stream:
                note_stream.chunk_embs = torch.empty((0, hidden_size), device=dev, dtype=torch.float16)
                note_stream.chunk_note_idx = torch.empty((0,), dtype=torch.long)
            if need_note_types:
                note_stream.note_type_ids = torch.empty((0,), dtype=torch.long)
        else:
            pat_note_base = np.zeros(n_pats, dtype=np.int64)
            if n_pats > 1:
                pat_note_base[1:] = np.cumsum(note_lengths[:-1], dtype=np.int64)

            # Pool sentence embeddings per note (zero extra BERT forward pass)
            note_embs = torch.zeros((total_notes, hidden_size), device=dev, dtype=torch.float32)
            note_counts = torch.zeros((total_notes,), device=dev, dtype=torch.float32)
            if sent_unique_embs is not None and len(sent_unique_embs) > 0:
                s_ids, gn_ids = [], []
                for p_i, clauses in enumerate(per_pat_clauses):
                    base = int(pat_note_base[p_i])
                    n_len = note_lengths[p_i]
                    for cl, n_idx, _ in clauses:
                        sid = sent_text_to_id.get(cl)
                        if sid is not None and 0 <= n_idx < n_len:
                            s_ids.append(sid)
                            gn_ids.append(base + n_idx)
                if s_ids:
                    s_t = torch.tensor(s_ids, device=dev, dtype=torch.long)
                    gn_t = torch.tensor(gn_ids, device=dev, dtype=torch.long)
                    note_embs.index_add_(0, gn_t, sent_unique_embs[s_t])
                    note_counts.index_add_(0, gn_t, torch.ones(len(s_ids), device=dev, dtype=torch.float32))
                    has_c = note_counts > 0
                    note_embs[has_c] = F.normalize(
                        note_embs[has_c] / note_counts[has_c].unsqueeze(-1), p=2, dim=-1
                    )

            flat_times: list[list[float]] = []
            for d_list in per_pat_days:
                flat_times.extend(days_to_event_times(d_list))
            note_times = torch.tensor(flat_times, device=dev, dtype=torch.float32)

            if nb is not None and len(nb.flat_emb_idx) > 0:
                base_t = torch.from_numpy(pat_note_base).to(device=dev, dtype=torch.long)
                g_note = base_t[nb.patient_ids] + nb.note_idx
                # Sort mentions by global note index (ChunkNumberSummary requires sorted chunk_index!)
                order_m = torch.argsort(g_note, stable=True)
                m_ctx = nb.unique_embs[nb.flat_emb_idx[order_m]]
                m_vals = nb.values[order_m]
                m_gnote = g_note[order_m].to("cpu", dtype=torch.long)
            else:
                m_ctx = torch.empty((0, hidden_size), device=dev, dtype=torch.float32)
                m_vals = torch.empty((0,), device=dev, dtype=torch.float32)
                m_gnote = torch.empty((0,), device="cpu", dtype=torch.long)

            chunk_embs = chunk_note_idx = None
            if need_chunk_stream:
                c_sid, c_gn = [], []
                for p_i, clauses in enumerate(per_pat_clauses):
                    base = int(pat_note_base[p_i])
                    n_len = note_lengths[p_i]
                    for cl, n_idx, _ in clauses:
                        sid = sent_text_to_id.get(cl)
                        if sid is not None and 0 <= n_idx < n_len:
                            c_sid.append(sid)
                            c_gn.append(base + n_idx)
                order_c = np.argsort(np.asarray(c_gn, dtype=np.int64), kind="stable")
                c_sid_t = torch.tensor(np.asarray(c_sid, dtype=np.int64)[order_c], device=dev, dtype=torch.long)
                chunk_note_idx = torch.from_numpy(np.asarray(c_gn, dtype=np.int64)[order_c])
                src = sent_unique_embs if sent_unique_embs is not None else note_embs.new_empty((0, hidden_size))
                chunk_embs = src[c_sid_t].to(torch.float16)
                if chunk_texts_out is not None:
                    chunk_texts_out.extend(uniq_texts[int(i)] for i in np.asarray(c_sid, dtype=np.int64)[order_c])
            note_type_ids = None
            if need_note_types:
                note_type_ids = torch.tensor(
                    [note_type_index(n) for row in rows for n in (row.get("notes") or ()) if note_text(n)],
                    dtype=torch.long,
                )
            note_stream = NoteNumericStreamData(
                note_embs=note_embs,
                note_times=note_times,
                note_days=per_pat_days,
                note_lengths=note_lengths,
                mention_ctx=m_ctx,
                mention_vals=m_vals,
                mention_note_idx=m_gnote,
                chunk_embs=chunk_embs,
                chunk_note_idx=chunk_note_idx,
                note_type_ids=note_type_ids,
            )

    return (
        sb_all if need_sent else None,
        sb_latest if (need_sent and need_latest_sent) else None,
        nb if need_num else None,
        note_stream if need_note_stream else None,
    )


# ==============================================================================
# 2. CHANNEL A — STRICTLY CONTEXT-ONLY STUDY-ADAPTIVE NumKM PROJECTION
# ==============================================================================
def _fit_spherical_kmeans(
    pool_embs: torch.Tensor,
    k: int,
    *,
    weights: torch.Tensor | None = None,
    n_iter: int = 12,
) -> torch.Tensor:
    """Deterministic spherical k-means on L2-normalized anchor embeddings (context-only)."""
    n_pool, dim = pool_embs.shape
    k_eff = min(int(k), n_pool)
    if k_eff <= 0:
        return pool_embs.new_empty((0, dim))

    # Deterministic seeding: start at highest-weight / closest-to-mean core anchor, then
    # greedy farthest-point seeding weighted gently by support so common clinical measurements
    # and distinct rarer measurements are both well-covered.
    if weights is not None:
        w = weights.float().clamp_min(1e-6)
        mean_v = F.normalize((pool_embs * w.unsqueeze(-1)).sum(dim=0, keepdim=True), p=2, dim=-1)
        first_idx = int(((pool_embs @ mean_v.T).squeeze(-1) * w.log1p()).argmax().item())
        w_sqrt = w.sqrt()
    else:
        w = None
        mean_v = F.normalize(pool_embs.mean(dim=0, keepdim=True), p=2, dim=-1)
        first_idx = int((pool_embs @ mean_v.T).squeeze(-1).argmax().item())
        w_sqrt = None

    centroids = torch.empty((k_eff, dim), device=pool_embs.device, dtype=torch.float32)
    centroids[0] = pool_embs[first_idx]
    max_sim = pool_embs @ centroids[0]
    for ci in range(1, k_eff):
        dist = (1.0 - max_sim).clamp_min(0.0)
        score = dist * w_sqrt if w_sqrt is not None else dist
        nxt = int(score.argmax().item())
        centroids[ci] = pool_embs[nxt]
        max_sim = torch.maximum(max_sim, pool_embs @ centroids[ci])

    for _ in range(n_iter):
        sims = pool_embs @ centroids.T
        labels = sims.argmax(dim=1)
        new_c = torch.zeros_like(centroids)
        if w is not None:
            new_c.index_add_(0, labels, pool_embs * w.unsqueeze(-1))
        else:
            new_c.index_add_(0, labels, pool_embs)
        norms = new_c.norm(dim=1, keepdim=True)
        empty = norms[:, 0] < 1e-6
        if empty.any():
            n_empty = int(empty.sum().item())
            worst = torch.topk(sims.max(dim=1).values, n_empty, largest=False).indices
            new_c[empty] = pool_embs[worst]
            norms = new_c.norm(dim=1, keepdim=True)
        centroids = new_c / norms.clamp_min(1e-8)

    return centroids


@torch.no_grad()
def _project_mentions_to_matrix(
    embs: torch.Tensor,
    values: torch.Tensor,
    pat_ids: torch.Tensor,
    note_pos: torch.Tensor,
    num_patients: int,
    centroids: torch.Tensor,
    *,
    tau: float = 0.65,
    chunk_mentions: int = 65536,
    emb_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministically route each mention to its best centroid (>= tau), emitting latest scalar or NaN.

    With ``emb_index``, ``embs`` holds unique embeddings and mention ``i`` uses row
    ``emb_index[i]``, gathered one chunk at a time (same chunk shapes, bounded memory).
    """
    dev = centroids.device

    def _chunk(start: int, end: int) -> torch.Tensor:
        if emb_index is None:
            return embs[start:end]
        return embs[emb_index[start:end].to(embs.device)].to(dev)

    k = len(centroids)
    if num_patients == 0 or k == 0:
        return torch.full((num_patients, k), float("nan"), device=dev, dtype=torch.float32)
    m_tot = len(values)
    if m_tot == 0:
        return torch.full((num_patients, k), float("nan"), device=dev, dtype=torch.float32)

    n_cells = num_patients * k
    max_score = torch.full((n_cells,), -1e9, device=dev, dtype=torch.float32)

    # Pass 1: find exact winning priority score (sim + 0.15 * note_pos) per (patient, cluster)
    for start in range(0, m_tot, chunk_mentions):
        end = min(m_tot, start + chunk_mentions)
        sims = _chunk(start, end) @ centroids.T
        best_sim, best_c = sims.max(dim=1)
        keep = best_sim >= float(tau)
        if not keep.any():
            continue
        cell = pat_ids[start:end][keep] * k + best_c[keep]
        sc = best_sim[keep] + 0.15 * note_pos[start:end][keep]
        max_score.scatter_reduce_(0, cell, sc, reduce="amax", include_self=True)

    # Pass 2: deterministically accumulate winning values (averaging exact ties)
    val_sum = torch.zeros((n_cells,), device=dev, dtype=torch.float32)
    val_cnt = torch.zeros((n_cells,), device=dev, dtype=torch.float32)
    for start in range(0, m_tot, chunk_mentions):
        end = min(m_tot, start + chunk_mentions)
        sims = _chunk(start, end) @ centroids.T
        best_sim, best_c = sims.max(dim=1)
        keep = best_sim >= float(tau)
        if not keep.any():
            continue
        cell = pat_ids[start:end][keep] * k + best_c[keep]
        sc = best_sim[keep] + 0.15 * note_pos[start:end][keep]
        is_win = sc >= (max_score[cell] - 1e-6)
        if not is_win.any():
            continue
        w_cell = cell[is_win]
        w_val = values[start:end][keep][is_win]
        val_sum.index_add_(0, w_cell, w_val)
        val_cnt.index_add_(0, w_cell, torch.ones_like(w_val))

    out = torch.where(
        val_cnt > 0.0,
        val_sum / val_cnt.clamp_min(1.0),
        torch.full_like(val_sum, float("nan")),
    )
    return out.reshape(num_patients, k)


@torch.no_grad()
def apply_context_robust_scaling(
    X_ctx: torch.Tensor,
    X_q: torch.Tensor,
    *,
    bootstrap_rows=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly context-fitted outlier winsorization and heavy-tail ``log1p`` preserving ``NaN``s."""
    k = X_ctx.shape[1]
    if k == 0:
        return X_ctx, X_q
    Xc = X_ctx.clone()
    Xq = X_q.clone()
    distinct = None
    if bootstrap_rows is not None:
        first = np.unique(bootstrap_rows, return_index=True)[1]
        distinct = torch.as_tensor(first, dtype=torch.long, device=X_ctx.device)
    for c in range(k):
        col_c = Xc[:, c]
        fin_c = torch.isfinite(col_c)
        n_fin = int((fin_c if distinct is None else fin_c[distinct]).sum().item())
        if n_fin < 2:
            Xc[:, c] = float("nan")
            Xq[:, c] = float("nan")
            continue
        vals = col_c[fin_c]
        q_lo, q_med, q_hi = torch.quantile(
            vals,
            torch.tensor([0.01, 0.50, 0.99], device=vals.device, dtype=torch.float32),
        )
        span = float((q_hi - q_lo).item())
        if span <= 1e-8:
            continue
        pad = 0.5 * span
        lo = float(q_lo.item()) - pad
        hi = float(q_hi.item()) + pad
        Xc[:, c] = torch.where(fin_c, col_c.clamp(lo, hi), col_c)
        col_q = Xq[:, c]
        fin_q = torch.isfinite(col_q)
        Xq[:, c] = torch.where(fin_q, col_q.clamp(lo, hi), col_q)

        # Positive heavy-tailed clinical measurements (e.g., platelets, PSA, LDH, CEA) -> log1p
        if (
            float(q_lo.item()) >= 0.0
            and float(q_hi.item()) > 50.0
            and (float(q_hi.item()) - float(q_med.item()))
            > 10.0 * max(float(q_med.item()) - float(q_lo.item()), 1e-3)
        ):
            Xc[:, c] = torch.where(fin_c, torch.log1p(Xc[:, c].clamp_min(0.0)), Xc[:, c])
            Xq[:, c] = torch.where(fin_q, torch.log1p(Xq[:, c].clamp_min(0.0)), Xq[:, c])
    return Xc, Xq


@torch.no_grad()
def fit_and_project_num_km(
    ctx_nb: NumberMentionBatch,
    q_nb: NumberMentionBatch,
    num_km_k: int,
    *,
    tau: float = 0.65,
    max_pool: int = 8192,
    n_iter: int = 12,
    return_labels: bool = False,
    gather_chunks: bool = False,
    bootstrap_rows=None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Fit context-only ``NumKM`` centroids and project context & query to explicit float32 + NaN.

    ``gather_chunks`` gathers mention embeddings one projection chunk at a time instead of
    materializing every mention's embedding (the rich preset's long records).
    """
    dev = ctx_nb.flat_emb_idx.device
    n_ctx = ctx_nb.num_patients
    n_q = q_nb.num_patients
    if num_km_k <= 0:
        empty_c = torch.empty((n_ctx, 0), device=dev, dtype=torch.float32)
        empty_q = torch.empty((n_q, 0), device=dev, dtype=torch.float32)
        return (empty_c, empty_q, []) if return_labels else (empty_c, empty_q)

    if len(ctx_nb.unique_embs) == 0 or len(ctx_nb.flat_emb_idx) == 0:
        nan_c = torch.full((n_ctx, num_km_k), float("nan"), device=dev, dtype=torch.float32)
        nan_q = torch.full((n_q, num_km_k), float("nan"), device=dev, dtype=torch.float32)
        labels = [f"num_km_{i}" for i in range(num_km_k)]
        return (nan_c, nan_q, labels) if return_labels else (nan_c, nan_q)

    # Support-weight each unique context anchor by log1p(mention_count) so common clinical
    # measurements dominate over isolated noisy boilerplate mentions.
    counts = torch.bincount(ctx_nb.flat_emb_idx, minlength=len(ctx_nb.unique_embs)).float()
    nonzero = counts > 0
    pool_w = torch.log1p(counts[nonzero])
    pool_orig_idx = torch.nonzero(nonzero, as_tuple=False).squeeze(-1)

    if len(pool_w) > max_pool:
        # Keep top half by support (core cohort variables) + deterministic stride over remainder
        n_top = min(max_pool // 2, len(pool_w))
        top_idx = torch.topk(pool_w, n_top, largest=True).indices
        keep_mask = torch.zeros(len(pool_w), device=dev, dtype=torch.bool)
        keep_mask[top_idx] = True
        rem_idx = torch.nonzero(~keep_mask, as_tuple=False).squeeze(-1)
        n_rem = max_pool - n_top
        if len(rem_idx) > n_rem:
            stride = torch.linspace(0, len(rem_idx) - 1, steps=n_rem, device=dev).long()
            rem_idx = rem_idx[stride]
        sel_idx = torch.cat([top_idx, rem_idx], dim=0)
        pool_w = pool_w[sel_idx]
        pool_orig_idx = pool_orig_idx[sel_idx]

    # Index before transferring so a host table only sends the selected anchors.
    table = ctx_nb.unique_embs
    pool_embs = table[pool_orig_idx.to(table.device)].to(dev)
    centroids = _fit_spherical_kmeans(pool_embs, num_km_k, weights=pool_w, n_iter=n_iter)
    k_eff = len(centroids)

    if (gather_chunks or table.device != dev or q_nb.unique_embs.device != dev
            or max(len(ctx_nb.flat_emb_idx), len(q_nb.flat_emb_idx)) > MAXSIM_BLOCK):
        X_ctx = _project_mentions_to_matrix(
            ctx_nb.unique_embs, ctx_nb.values, ctx_nb.patient_ids, ctx_nb.note_pos, n_ctx, centroids,
            tau=tau, emb_index=ctx_nb.flat_emb_idx,
        )
        X_q = _project_mentions_to_matrix(
            q_nb.unique_embs, q_nb.values, q_nb.patient_ids, q_nb.note_pos, n_q, centroids,
            tau=tau, emb_index=q_nb.flat_emb_idx,
        )
    else:
        ctx_embs_flat = ctx_nb.unique_embs[ctx_nb.flat_emb_idx]
        q_embs_flat = (
            q_nb.unique_embs[q_nb.flat_emb_idx]
            if len(q_nb.flat_emb_idx) > 0
            else ctx_nb.unique_embs.new_empty((0, ctx_nb.unique_embs.shape[1]))
        )
        X_ctx = _project_mentions_to_matrix(
            ctx_embs_flat, ctx_nb.values, ctx_nb.patient_ids, ctx_nb.note_pos, n_ctx, centroids, tau=tau
        )
        X_q = _project_mentions_to_matrix(
            q_embs_flat, q_nb.values, q_nb.patient_ids, q_nb.note_pos, n_q, centroids, tau=tau
        )

    # Order centroids by context coverage (most observed clinical variables first)
    ctx_obs = torch.isfinite(X_ctx).sum(dim=0)
    col_order = torch.argsort(ctx_obs, descending=True, stable=True)
    centroids = centroids[col_order]
    X_ctx = X_ctx[:, col_order]
    X_q = X_q[:, col_order]

    X_ctx, X_q = apply_context_robust_scaling(X_ctx, X_q, bootstrap_rows=bootstrap_rows)

    if k_eff < num_km_k:
        pad_c = torch.full((n_ctx, num_km_k - k_eff), float("nan"), device=dev, dtype=torch.float32)
        pad_q = torch.full((n_q, num_km_k - k_eff), float("nan"), device=dev, dtype=torch.float32)
        X_ctx = torch.cat([X_ctx, pad_c], dim=1)
        X_q = torch.cat([X_q, pad_q], dim=1)

    if not return_labels:
        return X_ctx, X_q

    labels: list[str] = []
    if ctx_nb.unique_templates:
        sims_p = pool_embs @ centroids.T  # (P, k_eff)
        best_p = (sims_p * pool_w.unsqueeze(-1)).argmax(dim=0).tolist()
        for ci in range(k_eff):
            orig = int(pool_orig_idx[best_p[ci]].item())
            labels.append(ctx_nb.unique_templates[orig][:80])
    else:
        labels.extend(f"num_km_{i}" for i in range(k_eff))
    while len(labels) < num_km_k:
        labels.append(f"num_km_pad_{len(labels)}")
    return X_ctx, X_q, labels


def first_occurrence_rows(rows: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first row of each distinct key among ``rows`` (in order of first occurrence) and how
    many of ``rows`` carry it."""
    rows = np.asarray(rows, dtype=np.int64)
    if not len(rows):
        return rows, np.empty(0, dtype=np.int64)
    k = np.asarray(keys[rows])
    _, first, counts = np.unique(k, return_index=True, return_counts=True)
    order = np.argsort(first, kind="stable")
    return rows[first[order]], counts[order].astype(np.int64)


def _ragged_rows(offsets: np.ndarray, indices: np.ndarray) -> np.ndarray:
    starts = np.asarray(offsets[indices], dtype=np.int64)
    lens = np.asarray(offsets[indices + 1], dtype=np.int64) - starts
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    base = np.cumsum(lens) - lens
    return np.arange(total, dtype=np.int64) - np.repeat(base - starts, lens)


def _keyed_anchor_pool(num_embs_mm, num_offsets, ctx_idx, mention_keys, max_pool, device):
    """:func:`fit_and_project_num_km`'s pool and ``log1p`` support weights over the distinct
    context anchors of a cache (``mention_keys`` identify anchors)."""
    rows, counts = first_occurrence_rows(_ragged_rows(num_offsets, np.asarray(ctx_idx, dtype=np.int64)),
                                         mention_keys)
    # Rank only the small count vector on the original device to preserve topk tie order.
    pool_w = torch.log1p(torch.from_numpy(counts).to(device=device, dtype=torch.float32))
    if len(rows) > max_pool:
        # The best-supported half (core cohort variables) plus a deterministic stride over the rest
        n_top = min(max_pool // 2, len(rows))
        top_idx = torch.topk(pool_w, n_top, largest=True).indices
        keep_mask = torch.zeros(len(rows), device=device, dtype=torch.bool)
        keep_mask[top_idx] = True
        rem_idx = torch.nonzero(~keep_mask, as_tuple=False).squeeze(-1)
        n_rem = max_pool - n_top
        if len(rem_idx) > n_rem:
            stride = torch.linspace(0, len(rem_idx) - 1, steps=n_rem, device=device).long()
            rem_idx = rem_idx[stride]
        sel_idx = torch.cat([top_idx, rem_idx], dim=0)
        rows = rows[sel_idx.cpu().numpy()]
        pool_w = pool_w[sel_idx]
    pool_embs = torch.from_numpy(np.asarray(num_embs_mm[rows])).to(device=device, dtype=torch.float32)
    return pool_embs, pool_w


@torch.no_grad()
def project_cached_num_km(
    num_embs_mm: np.ndarray,
    num_vals_mm: np.ndarray,
    num_pos_mm: np.ndarray,
    num_offsets: np.ndarray,
    ctx_idx: np.ndarray,
    q_idx: np.ndarray,
    num_km_k: int,
    device: torch.device,
    *,
    tau: float = 0.65,
    max_pool: int = 8192,
    n_iter: int = 12,
    chunk_patients: int = 256,
    mention_keys: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded, strictly context-only GPU ``NumKM`` projection over cached ``mmai/v23`` memmaps.

    Without ``mention_keys`` the centroids are fitted, unweighted, on a uniform stride over every
    context mention (the ``mmai/v23`` stores). ``mention_keys`` (one integer per mention row, equal
    for mentions of the same ``[MASK]`` anchor: template and slot) fits them as
    :func:`fit_and_project_num_km` does on live records: each distinct context anchor once,
    weighted by ``log1p`` of its mention count, the best-supported half of ``max_pool`` plus a
    stride over the rest, so a lab table repeated in every note weighs as one anchor.
    """
    n_ctx = len(ctx_idx)
    n_q = len(q_idx)
    if num_km_k <= 0 or n_ctx == 0:
        return (
            torch.empty((n_ctx, 0), device=device, dtype=torch.float32),
            torch.empty((n_q, 0), device=device, dtype=torch.float32),
        )

    dim = int(num_embs_mm.shape[1])

    def _gather(indices: np.ndarray):
        starts = num_offsets[indices]
        ends = num_offsets[indices + 1]
        lens = ends - starts
        total = int(lens.sum())
        if total == 0:
            return (
                torch.empty((0, dim), device=device, dtype=torch.float32),
                torch.empty((0,), device=device, dtype=torch.float32),
                torch.empty((0,), device=device, dtype=torch.float32),
                torch.empty((0,), device=device, dtype=torch.long),
            )
        e_chunks = [num_embs_mm[int(s) : int(e)] for s, e in zip(starts, ends) if e > s]
        v_chunks = [num_vals_mm[int(s) : int(e)] for s, e in zip(starts, ends) if e > s]
        p_chunks = [num_pos_mm[int(s) : int(e)] for s, e in zip(starts, ends) if e > s]
        pids = np.repeat(np.arange(len(indices), dtype=np.int64), lens)
        return (
            torch.from_numpy(np.concatenate(e_chunks, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.concatenate(v_chunks, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.concatenate(p_chunks, axis=0)).to(device=device, dtype=torch.float32),
            torch.from_numpy(pids).to(device=device, dtype=torch.long),
        )

    # Pass 1 (context only): build deterministic uniform subsample pool of up to max_pool anchors
    ctx_lens = num_offsets[ctx_idx + 1] - num_offsets[ctx_idx]
    total_ctx_m = int(ctx_lens.sum())
    if total_ctx_m == 0:
        return (
            torch.full((n_ctx, num_km_k), float("nan"), device=device, dtype=torch.float32),
            torch.full((n_q, num_km_k), float("nan"), device=device, dtype=torch.float32),
        )

    if mention_keys is not None:
        pool_embs, pool_w = _keyed_anchor_pool(num_embs_mm, num_offsets, ctx_idx, mention_keys, max_pool, device)
        centroids = _fit_spherical_kmeans(pool_embs, num_km_k, weights=pool_w, n_iter=n_iter)
    else:
        pool_chunks: list[torch.Tensor] = []
        stride_step = max(1, total_ctx_m // max_pool)
        global_cursor = 0
        for s in range(0, n_ctx, chunk_patients):
            embs_c, _, _, _ = _gather(ctx_idx[s : s + chunk_patients])
            m_c = len(embs_c)
            if m_c == 0:
                continue
            first_off = (-global_cursor) % stride_step
            if first_off < m_c:
                pool_chunks.append(embs_c[first_off::stride_step])
            global_cursor += m_c

        pool_embs = torch.cat(pool_chunks, dim=0)
        if len(pool_embs) > max_pool:
            take = torch.linspace(0, len(pool_embs) - 1, steps=max_pool, device=device).long()
            pool_embs = pool_embs[take]

        centroids = _fit_spherical_kmeans(pool_embs, num_km_k, weights=None, n_iter=n_iter)
    k_eff = len(centroids)

    # Pass 2: chunked projection for context & query independently (zero leakage, low VRAM)
    def _project_indices(indices: np.ndarray) -> torch.Tensor:
        out = torch.full((len(indices), k_eff), float("nan"), device=device, dtype=torch.float32)
        for s in range(0, len(indices), chunk_patients):
            sub_idx = indices[s : s + chunk_patients]
            embs_c, vals_c, pos_c, pids_c = _gather(sub_idx)
            if len(vals_c) == 0:
                continue
            out[s : s + len(sub_idx)] = _project_mentions_to_matrix(
                embs_c, vals_c, pids_c, pos_c, len(sub_idx), centroids, tau=tau
            )
        return out

    X_ctx = _project_indices(ctx_idx)
    X_q = _project_indices(q_idx)

    # Context-only coverage sort + robust outlier scaling
    ctx_obs = torch.isfinite(X_ctx).sum(dim=0)
    col_order = torch.argsort(ctx_obs, descending=True, stable=True)
    X_ctx = X_ctx[:, col_order]
    X_q = X_q[:, col_order]
    X_ctx, X_q = apply_context_robust_scaling(X_ctx, X_q)

    if k_eff < num_km_k:
        X_ctx = torch.cat(
            [X_ctx, torch.full((n_ctx, num_km_k - k_eff), float("nan"), device=device, dtype=torch.float32)],
            dim=1,
        )
        X_q = torch.cat(
            [X_q, torch.full((n_q, num_km_k - k_eff), float("nan"), device=device, dtype=torch.float32)],
            dim=1,
        )
    return X_ctx, X_q


# ==============================================================================
# 3. NOTE-GROUNDED CONTINUOUS CLINICAL FACTOR PARSER (FOR MMAI v23 v2 FACTORS)
# ==============================================================================
# High-precision physiological clinical measurement extractors (name, regex, lo, hi, group_idx).
_CLINICAL_NUMERIC_SPECS: tuple[tuple[str, re.Pattern[str], float, float, int], ...] = (
    ("num_ecog", re.compile(r"(?i)\becog(?:\s*(?:ps|performance\s*status))?[:\s=]+([0-4])\b"), 0.0, 4.0, 1),
    ("num_tumor_cm", re.compile(r"(?i)(?:mass|lesion|tumor|nodule)[^.\n]{0,60}?(\d{1,2}(?:\.\d+)?)\s*cm\b"), 0.1, 40.0, 1),
    ("num_hgb", re.compile(r"(?i)\b(?:hemoglobin|hgb|hb)[:\s=]+(\d{1,2}(?:\.\d+)?)\b"), 3.0, 22.0, 1),
    ("num_wbc", re.compile(r"(?i)\b(?:wbc|white blood cell(?:s| count)?)[:\s=]+(\d{1,3}(?:\.\d+)?)\b"), 0.1, 250.0, 1),
    ("num_anc", re.compile(r"(?i)\b(?:anc|absolute neutrophil(?:s| count)?)[:\s=]+(\d{1,2}(?:\.\d+)?)\b"), 0.05, 80.0, 1),
    ("num_nlr", re.compile(r"(?i)\b(?:nlr|neutrophil[- ]to[- ]lymphocyte ratio)[:\s=]+(\d{1,2}(?:\.\d+)?)\b"), 0.1, 80.0, 1),
    ("num_plt", re.compile(r"(?i)\b(?:platelets?|plt)[:\s=]+(\d{2,3}(?:,\d{3})?(?:\.\d+)?)\b"), 5.0, 1500.0, 1),
    ("num_cr", re.compile(r"(?i)\b(?:creatinine|cr)[:\s=]+(\d(?:\.\d+)?)\b"), 0.2, 20.0, 1),
    ("num_egfr", re.compile(r"(?i)\b(?:egfr|gfr|creatinine clearance|crcl)[:\s=>]+(\d{1,3}(?:\.\d+)?)\b"), 5.0, 180.0, 1),
    ("num_bili", re.compile(r"(?i)\b(?:total\s+)?bilirubin[:\s=]+(\d{1,2}(?:\.\d+)?)\b"), 0.05, 40.0, 1),
    ("num_alb", re.compile(r"(?i)\balbumin[:\s=]+(\d(?:\.\d+)?)\b"), 1.0, 6.5, 1),
    ("num_ldh", re.compile(r"(?i)\bldh[:\s=]+(\d{2,4}(?:\.\d+)?)\b"), 40.0, 8000.0, 1),
    ("num_bp_sys", re.compile(r"(?i)\b(?:bp|blood pressure)[:\s=]+(\d{2,3})\s*/\s*(\d{2,3})\b"), 60.0, 260.0, 1),
    ("num_bp_dia", re.compile(r"(?i)\b(?:bp|blood pressure)[:\s=]+(\d{2,3})\s*/\s*(\d{2,3})\b"), 30.0, 160.0, 2),
    ("num_bmi", re.compile(r"(?i)\bbmi[:\s=]+(\d{2}(?:\.\d+)?)\b"), 12.0, 75.0, 1),
    ("num_weight_kg", re.compile(r"(?i)\bweight[:\s=]+(\d{2,3}(?:\.\d+)?)\s*kg\b"), 25.0, 250.0, 1),
    ("num_pdl1_pct", re.compile(r"(?i)\bpd-?l1(?:\s*(?:tps|cps|expression|score|ihc))?[^.\n]{0,25}?(\d{1,3})\s*%"), 0.0, 100.0, 1),
    ("num_ki67_pct", re.compile(r"(?i)\bki-?67[^.\n]{0,25}?(\d{1,3})\s*%"), 0.0, 100.0, 1),
    ("num_tmb", re.compile(r"(?i)\btmb[^.\n]{0,25}?(\d{1,3}(?:\.\d+)?)\s*(?:mut|mutations)"), 0.0, 300.0, 1),
    ("num_psa", re.compile(r"(?i)\bpsa[:\s=]+(\d{1,4}(?:\.\d+)?)\b"), 0.0, 5000.0, 1),
    ("num_cea", re.compile(r"(?i)\bcea[:\s=]+(\d{1,4}(?:\.\d+)?)\b"), 0.0, 5000.0, 1),
    ("num_ca125", re.compile(r"(?i)\bca[- ]?125[:\s=]+(\d{1,5}(?:\.\d+)?)\b"), 0.0, 20000.0, 1),
    ("num_cycles", re.compile(r"(?i)\b(\d{1,2})\s+cycles?\b"), 1.0, 40.0, 1),
)
# Longitudinal change factors (last - first across chronological notes) that supervise
# cross-note trajectory learning in NoteNumberTemporalEncoder (ChunkNumberSummary + EventTransformer).
_CLINICAL_DELTA_BASES: tuple[str, ...] = (
    "num_tumor_cm",
    "num_hgb",
    "num_wbc",
    "num_plt",
    "num_cr",
    "num_bp_sys",
)

CLINICAL_NUMERIC_FACTOR_NAMES: tuple[str, ...] = tuple(
    [name for name, _, _, _, _ in _CLINICAL_NUMERIC_SPECS]
    + [f"{base}_delta" for base in _CLINICAL_DELTA_BASES]
)


def parse_clinical_numeric_factors_from_notes(notes: Sequence[Any]) -> np.ndarray:
    """Extract latest values & longitudinal deltas for canonical numeric variables from raw notes.

    Returns a ``float32`` vector of length ``len(CLINICAL_NUMERIC_FACTOR_NAMES)`` with genuine
    ``NaN``s for measurements absent from the patient's notes.
    """
    series: dict[str, list[float]] = {name: [] for name, _, _, _, _ in _CLINICAL_NUMERIC_SPECS}
    for note in notes or ():
        text = str(note.get("text") if isinstance(note, dict) else note or "")
        if not text:
            continue
        for name, pat, lo, hi, grp in _CLINICAL_NUMERIC_SPECS:
            last_val: float | None = None
            for m in pat.finditer(text):
                raw = m.group(grp).replace(",", "")
                try:
                    v = float(raw)
                except ValueError:
                    continue
                # Normalize platelet raw counts (e.g. 180,000 -> 180 k/uL)
                if name == "num_plt" and v > 2000.0:
                    v = v / 1000.0
                if lo <= v <= hi:
                    last_val = v
            if last_val is not None:
                series[name].append(last_val)

    out = np.full(len(CLINICAL_NUMERIC_FACTOR_NAMES), np.nan, dtype=np.float32)
    for idx, (name, _, _, _, _) in enumerate(_CLINICAL_NUMERIC_SPECS):
        vals = series[name]
        if vals:
            out[idx] = float(vals[-1])
    base_off = len(_CLINICAL_NUMERIC_SPECS)
    for d_i, base in enumerate(_CLINICAL_DELTA_BASES):
        vals = series[base]
        if len(vals) >= 2:
            out[base_off + d_i] = float(vals[-1] - vals[0])
    return out


# ==============================================================================
# 4. CONTEXT-ONLY CORRELATION-DEDUPLICATED UNHASHED CLINICAL TF-IDF
# ==============================================================================
_CLINICAL_TFIDF_TOK_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b")


def patient_clinical_ngrams(notes: Sequence[Any]) -> Counter[str]:
    """Extract row-independent clinical 1-2gram counts across one patient's pretreatment notes."""
    counts: Counter[str] = Counter()
    for note in notes or ():
        text = note.get("text") if isinstance(note, dict) else note
        if not text:
            continue
        toks = _CLINICAL_TFIDF_TOK_RE.findall(str(text).lower())
        if not toks:
            continue
        counts.update(toks)
        if len(toks) >= 2:
            counts.update(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
    return counts


@torch.no_grad()
def dedup_correlated_columns(
    X_ctx: torch.Tensor,
    *,
    max_cols: int = 192,
    max_corr: float = 0.60,
) -> torch.Tensor:
    """Strictly context-only greedy correlation deduplication preventing synonym slot crowding.

    Sorts candidate columns by descending context standard deviation and greedily retains up to
    ``max_cols`` columns whose pairwise absolute Pearson correlation on ``X_ctx`` stays at or
    below ``max_corr``. Never reads query rows or labels (zero leakage).
    """
    dev = X_ctx.device
    n_ctx, p = X_ctx.shape
    if n_ctx < 2 or p == 0 or max_cols <= 0:
        return torch.empty((0,), device=dev, dtype=torch.long)

    Xc = X_ctx.float()
    Xc = Xc - Xc.mean(dim=0, keepdim=True)
    sd = Xc.std(dim=0, keepdim=True)
    valid = (sd[0] > 1e-6)
    if not bool(valid.any()):
        return torch.empty((0,), device=dev, dtype=torch.long)

    Xn = Xc / sd.clamp_min(1e-6)
    R_abs = ((Xn.T @ Xn) / max(n_ctx - 1, 1)).abs().cpu().numpy()
    order = torch.argsort(sd[0], descending=True, stable=True).cpu().tolist()
    valid_cpu = valid.cpu().tolist()

    kept: list[int] = []
    thresh = float(max_corr)
    for idx in order:
        if not valid_cpu[idx]:
            continue
        if kept and float(R_abs[idx, kept].max()) > thresh:
            continue
        kept.append(int(idx))
        if len(kept) >= int(max_cols):
            break
    return torch.tensor(kept, device=dev, dtype=torch.long)


@torch.no_grad()
def project_dedup_tfidf_from_dense(
    raw_ctx: torch.Tensor,
    raw_q: torch.Tensor,
    *,
    max_cols: int = 192,
    max_corr: float = 0.60,
    min_df_frac: float = 0.02,
    max_df_frac: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply context-only IDF reweighting + L2 row-norm + correlation dedup to dense count tables.

    Used on cached ``mmai/v23`` sparse lexical count arrays (``lex_csr_*``) so cached-note
    training matches live inference geometry without requiring a cache rebuild.
    """
    dev = raw_ctx.device
    n_ctx, p = raw_ctx.shape
    n_q = raw_q.shape[0]
    if max_cols <= 0 or n_ctx < 2 or p == 0:
        return (
            torch.empty((n_ctx, 0), device=dev, dtype=torch.float32),
            torch.empty((n_q, 0), device=dev, dtype=torch.float32),
        )

    c_f = raw_ctx.float()
    q_f = raw_q.float()
    df = (c_f > 0.0).sum(dim=0).float()
    lo_df = max(2.0, math.ceil(min_df_frac * n_ctx))
    hi_df = max(lo_df, math.floor(max_df_frac * n_ctx))
    cand = (df >= lo_df) & (df <= hi_df)
    if not bool(cand.any()):
        return (
            torch.zeros((n_ctx, max_cols), device=dev, dtype=torch.float32),
            torch.zeros((n_q, max_cols), device=dev, dtype=torch.float32),
        )

    cand_idx = torch.nonzero(cand, as_tuple=False).squeeze(-1)
    idf = torch.log((1.0 + float(n_ctx)) / (1.0 + df[cand_idx])) + 1.0
    tf_c = F.normalize(c_f[:, cand_idx] * idf[None, :], p=2, dim=-1)
    tf_q = F.normalize(q_f[:, cand_idx] * idf[None, :], p=2, dim=-1)

    kept = dedup_correlated_columns(tf_c, max_cols=max_cols, max_corr=max_corr)
    if len(kept) == 0:
        return (
            torch.zeros((n_ctx, max_cols), device=dev, dtype=torch.float32),
            torch.zeros((n_q, max_cols), device=dev, dtype=torch.float32),
        )
    out_c = tf_c[:, kept]
    out_q = tf_q[:, kept]
    if out_c.shape[1] < max_cols:
        out_c = F.pad(out_c, (0, max_cols - out_c.shape[1]))
        out_q = F.pad(out_q, (0, max_cols - out_q.shape[1]))
    return out_c, out_q


@torch.no_grad()
def extract_dedup_tfidf_features(
    ctx_ngrams: Sequence[Counter[str]],
    q_ngrams: Sequence[Counter[str]],
    device: str | torch.device,
    *,
    max_cols: int = 192,
    max_corr: float = 0.60,
    cand_vocab: int = 1500,
    min_df_frac: float = 0.02,
    max_df_frac: float = 0.95,
    bootstrap_rows: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Build strictly context-fitted, correlation-deduplicated unhashed 1-2gram TF-IDF features.

    Avoids hash collisions (preserving crisp single-column clinical modifiers like
    ``"brain metastases"`` and ``"first-line"``) while stripping collinear pronoun/synonym
    duplicates (e.g., ``male`` / ``he`` / ``mr`` / ``year-old male``) strictly on context.
    A term needs support from two distinct context patients. During a
    bootstrap, document frequencies, IDF and correlations retain draw weights.
    """
    dev = torch.device(device)
    n_ctx = len(ctx_ngrams)
    n_q = len(q_ngrams)
    if bootstrap_rows is not None:
        ids = np.asarray(bootstrap_rows)
        if ids.shape != (n_ctx,) or ids.dtype.kind not in "iu" or (ids < 0).any():
            raise ValueError("Expected one nonnegative integer patient index per context row")
    if max_cols <= 0 or n_ctx < 2:
        return (
            torch.empty((n_ctx, 0), device=dev, dtype=torch.float32),
            torch.empty((n_q, 0), device=dev, dtype=torch.float32),
            [],
        )

    # 1. Context-only DF & total TF selection (strictly zero query leakage!)
    df_cnt: Counter[str] = Counter()
    tf_tot: Counter[str] = Counter()
    for cnt in ctx_ngrams:
        if not cnt:
            continue
        df_cnt.update(cnt.keys())
        tf_tot.update(cnt)

    lo_df = max(2, int(math.ceil(min_df_frac * n_ctx)))
    hi_df = max(lo_df, int(math.floor(max_df_frac * n_ctx)))
    distinct_df = df_cnt
    if bootstrap_rows is not None:
        distinct_df = Counter()
        for i in np.unique(ids, return_index=True)[1]:
            if ctx_ngrams[i]:
                distinct_df.update(ctx_ngrams[i].keys())
    eligible = [t for t, d in df_cnt.items() if lo_df <= d <= hi_df and distinct_df[t] >= 2]
    if not eligible:
        return (
            torch.zeros((n_ctx, max_cols), device=dev, dtype=torch.float32),
            torch.zeros((n_q, max_cols), device=dev, dtype=torch.float32),
            [f"tfidf_pad_{i}" for i in range(max_cols)],
        )

    # Deterministic tie-breaking by (-total_tf, term)
    eligible.sort(key=lambda t: (-tf_tot[t], t))
    vocab = eligible[: max(int(cand_vocab), int(max_cols))]
    term_to_idx = {t: i for i, t in enumerate(vocab)}
    v_size = len(vocab)
    idf_np = np.asarray(
        [math.log((1.0 + n_ctx) / (1.0 + df_cnt[t])) + 1.0 for t in vocab],
        dtype=np.float32,
    )

    def _featurize(ng_list: Sequence[Counter[str]]) -> torch.Tensor:
        mat = np.zeros((len(ng_list), v_size), dtype=np.float32)
        for r_i, cnt in enumerate(ng_list):
            if not cnt:
                continue
            for term, c_val in cnt.items():
                col = term_to_idx.get(term)
                if col is not None and c_val > 0:
                    mat[r_i, col] = (1.0 + math.log(float(c_val))) * idf_np[col]
        t_mat = torch.from_numpy(mat).to(dev)
        return F.normalize(t_mat, p=2, dim=-1)

    tf_c = _featurize(ctx_ngrams)
    tf_q = _featurize(q_ngrams)

    kept_idx = dedup_correlated_columns(tf_c, max_cols=max_cols, max_corr=max_corr)
    if len(kept_idx) == 0:
        return (
            torch.zeros((n_ctx, max_cols), device=dev, dtype=torch.float32),
            torch.zeros((n_q, max_cols), device=dev, dtype=torch.float32),
            [f"tfidf_pad_{i}" for i in range(max_cols)],
        )

    out_c = tf_c[:, kept_idx]
    out_q = tf_q[:, kept_idx]
    kept_names = [f"tfidf:{vocab[int(i)]}" for i in kept_idx.cpu().tolist()]
    if out_c.shape[1] < max_cols:
        pad_n = max_cols - out_c.shape[1]
        out_c = F.pad(out_c, (0, pad_n))
        out_q = F.pad(out_q, (0, pad_n))
        kept_names.extend(f"tfidf_pad_{i}" for i in range(pad_n))
    return out_c, out_q, kept_names
