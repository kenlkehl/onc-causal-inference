#!/usr/bin/env python3
"""Evaluate MultimodalTabularPFN checkpoints on S0/n5000/seed101 strictly raw patient notes
(and optionally Stage-2 extracted catalogs) head-to-head against OCI Stage-2 Ensemble and
the frozen tabular PFN baseline on the exact same 5 outer cross-fitting folds.

Supports any MultimodalTabularPFN explicit feature preset (e.g.
``multimodal_presence_2026-12-09`` or ``sent_256_num_128_tfidf_192``), running one frozen
TinyOncBERT encoding pass per note representation (``note_chunk_tokens``, sentence
balancing, ``max_sentences``, ``sent_max_length``) and caching per-fold SentKM / NumKM
projections across models that share one.

Note dates: the cohort text carries no note dates, so the notes are undated by default and
the methods whose features read note days (the cadence block, the 16 timeline columns under
``note_timeline_day_from_index``, and the end-to-end note stream) are flagged
``note_timing: "undated"``. ``--dated-notes-run`` reads verified relative days from a
dated-notes run's ``input/analysis_cohort.parquet``; ``--synthetic-note-days`` restores the
earlier artificial 30-day spacing and flags it as such.

Every method's out-of-fold predictions must cover each patient exactly once with finite
values before they are frozen; a Stage-2 catalog variant must have its file in every outer
fold (a variant with no files at all is skipped and reported).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.longitudinal.events import NOTE_CADENCE_SIZE, note_lexical_vector
from oci.longitudinal.mmai_v23 import (
    extract_note_timeline_and_cadence_features,
    extract_note_timeline_features,
    project_cached_sent_km,
)
from oci.longitudinal.model import _fit_lexical_basis
from oci.longitudinal.multimodal_pfn import ExplicitFeatureConfig, load_multimodal_pfn_run
from oci.longitudinal.note_numbers import (
    NoteNumericStreamData,
    NumberMentionBatch,
    encode_cohort_notes_and_numbers,
    extract_dedup_tfidf_features,
    fit_and_project_num_km,
    patient_clinical_ngrams,
)
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from oci.tabular_pfn.training import load_tabular_run



def _small_p_fixes(model) -> bool:
    """Whether a tabular model (or Stage-3 tabular head) expects small-P preprocessing."""
    return bool(getattr(getattr(model, "cfg", None), "small_p_fixes", False))

def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    cand = REPO_ROOT / p
    if cand.exists():
        return cand.resolve()
    return p


class EncodingKey(NamedTuple):
    """The settings of one frozen TinyOncBERT pass: they decide the note text units."""

    use_balanced_sentences: bool
    max_sentences: int
    sent_max_length: int
    note_chunk_tokens: int


class FeatureSig(NamedTuple):
    """Identity of a raw-note explicit feature matrix, note representation included."""

    sent_km_k: int
    num_km_k: int
    num_km_tau: float
    lex_svd_dim: int
    lex_tfidf_dim: int
    lex_tfidf_max_corr: float
    lex_tfidf_cand_vocab: int
    include_presence_features: bool
    note_timeline_day_from_index: bool
    encoding: EncodingKey

    @property
    def needs_encoding(self) -> bool:
        return self.sent_km_k > 0 or self.num_km_k > 0

    @property
    def reads_note_days(self) -> bool:
        """The cadence block and the ``day_from_index`` timeline columns read note days."""
        return bool(self.include_presence_features or self.note_timeline_day_from_index)


def _encoding_key(cfg: ExplicitFeatureConfig) -> EncodingKey:
    return EncodingKey(
        bool(cfg.use_balanced_sentences),
        int(cfg.max_sentences),
        int(cfg.sent_max_length),
        int(cfg.note_chunk_tokens),
    )


def _feature_sig(cfg: ExplicitFeatureConfig) -> FeatureSig:
    return FeatureSig(
        int(cfg.sent_km_k),
        int(cfg.num_km_k),
        round(float(cfg.num_km_tau), 4),
        int(cfg.lex_svd_dim),
        int(cfg.lex_tfidf_dim),
        round(float(cfg.lex_tfidf_max_corr), 4),
        int(cfg.lex_tfidf_cand_vocab),
        bool(cfg.include_presence_features),
        bool(cfg.note_timeline_day_from_index),
        _encoding_key(cfg),
    )


def _sig_tag(sig: FeatureSig) -> str:
    parts: list[str] = []
    if sig.sent_km_k > 0:
        parts.append(f"s{sig.sent_km_k}")
    if sig.num_km_k > 0:
        parts.append(f"n{sig.num_km_k}(t{sig.num_km_tau:.2f})")
    if sig.lex_svd_dim > 0:
        parts.append(f"lex{sig.lex_svd_dim}")
    if sig.lex_tfidf_dim > 0:
        parts.append(f"tfidf{sig.lex_tfidf_dim}(r{sig.lex_tfidf_max_corr:.2f})")
    parts.append(
        ("meta26" if sig.include_presence_features else "meta16")
        + ("(rel)" if sig.note_timeline_day_from_index else "")
    )
    if sig.needs_encoding and sig.encoding.note_chunk_tokens > 0:
        parts.append(f"chunk{sig.encoding.note_chunk_tokens}")
    return "+".join(parts)


def _unique_sig_tags(sigs: list[FeatureSig]) -> dict[FeatureSig, str]:
    """Readable tags that stay distinct when two signatures differ only in untagged fields."""
    tags = {sig: _sig_tag(sig) for sig in sigs}
    counts: dict[str, int] = {}
    for tag in tags.values():
        counts[tag] = counts.get(tag, 0) + 1
    seen: dict[str, int] = {}
    out: dict[FeatureSig, str] = {}
    for sig in sigs:
        tag = tags[sig]
        if counts[tag] > 1:
            seen[tag] = seen.get(tag, 0) + 1
            tag = f"{tag}#{seen[tag]}"
        out[sig] = tag
    return out


# --------------------------------------------------------------------------------------------
# Note rows and note dates
# --------------------------------------------------------------------------------------------
NOTE_SEPARATOR = "<new_note>"
SYNTHETIC_NOTE_SPACING_DAYS = 30.0
# Header written by oci.inference.pretreatment_notes.note_header (note_header="relative_days").
_DATED_NOTE_HEADER = re.compile(
    r"^\[Note (?P<pos>\d+) of (?P<total>\d+) · "
    r"(?P<when>on index date|1 day before index date|(?P<days>\d+) days before index date)"
    r"(?: · [^\n]*)?\]$",
    re.MULTILINE,
)


def split_undated_notes(text: str, *, synthetic_days: bool = False) -> list[dict[str, Any]]:
    """Split ``<new_note>``-joined text into notes without dates.

    ``synthetic_days`` gives the notes the artificial ``-30 * k`` day spacing (ending on day
    zero) that this script used before note dates were tracked.
    """
    parts = [p.strip() for p in str(text).split(NOTE_SEPARATOR) if p.strip()]
    if not synthetic_days:
        return [{"text": p} for p in parts]
    n_p = len(parts)
    return [
        {"text": p, "day_from_index": float(-(n_p - 1 - idx) * SYNTHETIC_NOTE_SPACING_DAYS)}
        for idx, p in enumerate(parts)
    ]


def split_dated_notes(text: str) -> list[dict[str, Any]]:
    """Split a dated-notes analysis text into notes with verified ``day_from_index``.

    The text must be exactly the headed notes that ``build_pretreatment_text`` writes: it
    starts with ``Note 1 of n``, numbers every note in order with the same ``n``, and keeps
    the dates ascending. Anything else raises ``ValueError`` (fail closed).
    """
    text = str(text)
    if not text.strip():
        return []
    matches = list(_DATED_NOTE_HEADER.finditer(text))
    if not matches or matches[0].start() != 0:
        raise ValueError("dated-notes text does not start with a relative-day note header")
    total = int(matches[0].group("total"))
    if len(matches) != total:
        raise ValueError(f"dated-notes text has {len(matches)} note headers but declares {total}")
    notes: list[dict[str, Any]] = []
    prev_days_before: int | None = None
    for k, m in enumerate(matches):
        if int(m.group("pos")) != k + 1 or int(m.group("total")) != total:
            raise ValueError(f"dated-notes header {k + 1} is out of sequence: {m.group(0)!r}")
        when = m.group("when")
        days_before = 0 if when == "on index date" else (1 if m.group("days") is None else int(m.group("days")))
        if prev_days_before is not None and days_before > prev_days_before:
            raise ValueError("dated-notes headers are not in date order")
        prev_days_before = days_before
        end = matches[k + 1].start() if k + 1 < len(matches) else len(text)
        body = text[m.end():end]
        if body.startswith("\n"):
            body = body[1:]
        notes.append({"text": body.strip(), "day_from_index": float(-days_before)})
    return notes


def verified_dated_notes_cohort(run_dir: Path) -> tuple[Path, str, str]:
    """Return ``(analysis cohort, unit-id column, text column)`` after checking the manifest.

    The derived file must match the SHA-256 recorded in ``input/pretreatment_notes_manifest.json``
    and the notes must carry relative-day headers.
    """
    from oci.inference.pretreatment_notes import (
        MANIFEST_SCHEMA_VERSION,
        analysis_cohort_path,
        file_sha256,
        manifest_path,
    )

    manifest_file = manifest_path(run_dir)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"no dated-notes manifest at {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"{manifest_file}: schema_version is not {MANIFEST_SCHEMA_VERSION!r}")
    if (manifest.get("notes_config") or {}).get("note_header") != "relative_days":
        raise ValueError(
            f"{manifest_file}: the notes were written without relative-day headers, so their "
            "dates are unavailable; run without --dated-notes-run"
        )
    analysis = analysis_cohort_path(run_dir)
    recorded = (manifest.get("analysis_cohort") or {}).get("sha256")
    if not analysis.is_file() or file_sha256(analysis) != recorded:
        raise ValueError(f"{analysis} is missing or differs from the SHA-256 in {manifest_file}")
    columns = manifest.get("cohort_columns") or {}
    return analysis, str(columns.get("unit_id") or "patient_id"), str(columns.get("text") or "clinical_text")


def build_note_rows(texts: list[str], note_dates: str) -> list[dict[str, Any]]:
    """One ``{"notes": [...]}`` row per patient for the given note-date source."""
    if note_dates == "dated_notes_manifest":
        rows = []
        for i, txt in enumerate(texts):
            try:
                rows.append({"notes": split_dated_notes(txt)})
            except ValueError as exc:
                raise ValueError(f"row {i}: {exc}") from exc
        return rows
    if note_dates not in ("none", "synthetic_30_day_spacing"):
        raise ValueError(f"unknown note-date source {note_dates!r}")
    synthetic = note_dates == "synthetic_30_day_spacing"
    return [{"notes": split_undated_notes(txt, synthetic_days=synthetic)} for txt in texts]


def undated_note_day_policy(note_dates: str) -> str:
    """The note encoder's policy for notes without a day: the undated default (``none``) keeps
    the encoder's 30-day fill for its note days, flagged ``note_timing: "undated"``; the dated
    sources give every note a ``day_from_index``, so a note without one is an error."""

    return "synthetic_spacing" if note_dates == "none" else "error"


def note_meta_blocks(notes: list[dict[str, Any]], note_dates: str) -> dict[tuple[bool, bool], np.ndarray]:
    """One patient's 16-column note timeline and 26-column timeline and cadence, keyed by
    ``(with cadence, timeline reads day_from_index)``.

    Undated notes (``note_dates == "none"``) have no days, so the columns that read days keep
    their no-day values (zero span and recent-note counts, zero cadence), and the methods that
    read them are flagged ``note_timing: "undated"``; the note-day readers refuse such notes.
    """
    if note_dates == "none":
        base = extract_note_timeline_features(notes)  # ISO dates only; undated notes carry none
        with_cadence = np.concatenate([base, np.zeros(NOTE_CADENCE_SIZE, dtype=np.float32)])
        return {(cad, rel): (with_cadence if cad else base) for cad in (False, True) for rel in (False, True)}
    out = {}
    for rel in (False, True):
        out[(False, rel)] = extract_note_timeline_features(notes, use_day_from_index=rel)
        out[(True, rel)] = extract_note_timeline_and_cadence_features(notes, use_day_from_index=rel)
    return out


def note_timing_flag(note_dates: str, *, reads_note_days: bool) -> str:
    """How a method's note-day features were built (``not_used`` when it reads no note days)."""
    if not reads_note_days:
        return "not_used"
    return {
        "dated_notes_manifest": "verified_dates",
        "none": "undated",
        "synthetic_30_day_spacing": "synthetic_30_day_spacing",
    }[note_dates]


# --------------------------------------------------------------------------------------------
# Frozen TinyOncBERT passes, one per note representation
# --------------------------------------------------------------------------------------------
@dataclass
class RawNoteEncoding:
    """Per-patient sentence, number, and note-stream encodings of one ``EncodingKey``."""

    key: EncodingKey
    n_patients: int
    seconds: float = 0.0
    sent_embs_np: np.ndarray | None = None
    sent_offsets: np.ndarray | None = None
    num_u_embs: torch.Tensor | None = None
    num_flat: torch.Tensor | None = None
    num_vals: torch.Tensor | None = None
    num_pos: torch.Tensor | None = None
    num_nidx: torch.Tensor | None = None
    num_offsets: np.ndarray | None = None
    uniq_tpls: tuple[str, ...] | None = None
    ns_indexer: Any = None
    n_sents: int = 0
    n_nums: int = 0
    n_notes: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            **self.key._asdict(),
            "sentences": self.n_sents,
            "number_mentions": self.n_nums,
            "notes": self.n_notes,
            "encode_s": round(self.seconds, 2),
        }


def encode_raw_notes(
    rows: list[dict[str, Any]],
    backbone,
    tokenizer,
    device: torch.device,
    key: EncodingKey,
    *,
    need_sent: bool,
    need_num: bool,
    need_note_stream: bool,
    batch_size: int,
    undated_note_days: str = "error",
) -> RawNoteEncoding:
    """Run ``encode_cohort_notes_and_numbers`` with exactly the settings of ``key``.

    ``undated_note_days`` is the encoder's policy for notes without a day: ``"error"`` for
    dated rows, ``"synthetic_spacing"`` (:func:`undated_note_day_policy`) for the undated
    default, whose results are flagged ``note_timing: "undated"``.
    """
    n_patients = len(rows)
    t_enc = time.monotonic()
    sb_all, _, nb, note_stream_all = encode_cohort_notes_and_numbers(
        rows,
        backbone,
        tokenizer,
        device,
        need_sent=need_sent,
        need_latest_sent=False,
        need_num=need_num,
        need_note_stream=need_note_stream,
        balanced_sentences=key.use_balanced_sentences,
        max_sentences=key.max_sentences,
        min_chars=12,
        batch_size=int(batch_size),
        max_length=key.sent_max_length,
        note_chunk_tokens=key.note_chunk_tokens,
        undated_note_days=undated_note_days,
    )
    enc = RawNoteEncoding(key=key, n_patients=n_patients, seconds=time.monotonic() - t_enc)
    if sb_all is not None:
        enc.n_sents = int(len(sb_all.flat_idx))
        sent_order = torch.argsort(sb_all.patient_ids, stable=True)
        enc.sent_embs_np = sb_all.unique_embs[sb_all.flat_idx[sent_order]].to(torch.float16).cpu().numpy()
        sent_counts = torch.bincount(sb_all.patient_ids, minlength=n_patients).cpu().numpy()
        enc.sent_offsets = np.zeros(n_patients + 1, dtype=np.int64)
        enc.sent_offsets[1:] = np.cumsum(sent_counts)
    if nb is not None:
        enc.n_nums = int(len(nb.values))
        num_order = torch.argsort(nb.patient_ids, stable=True)
        enc.num_u_embs = nb.unique_embs.cpu()
        enc.num_flat = nb.flat_emb_idx[num_order].cpu()
        enc.num_vals = nb.values[num_order].cpu()
        enc.num_pos = nb.note_pos[num_order].cpu()
        enc.num_nidx = nb.note_idx[num_order].cpu()
        num_counts = torch.bincount(nb.patient_ids, minlength=n_patients).cpu().numpy()
        enc.num_offsets = np.zeros(n_patients + 1, dtype=np.int64)
        enc.num_offsets[1:] = np.cumsum(num_counts)
        enc.uniq_tpls = nb.unique_templates
    if note_stream_all is not None:
        enc.n_notes = int(len(note_stream_all.note_embs))
        enc.ns_indexer = _build_note_stream_indexer(note_stream_all)
    return enc


def gather_number_mentions(enc: RawNoteEncoding, indices: np.ndarray, device: torch.device) -> NumberMentionBatch:
    """The number mentions of ``indices`` (renumbered ``0..len-1``) from one encoding."""
    assert enc.num_u_embs is not None and enc.num_offsets is not None and enc.uniq_tpls is not None
    dim = int(enc.num_u_embs.shape[1])
    f_list, v_list, p_list, pid_list, ni_list = [], [], [], [], []
    for new_p, orig_p in enumerate(indices):
        s0, s1 = int(enc.num_offsets[orig_p]), int(enc.num_offsets[orig_p + 1])
        if s1 > s0:
            f_list.append(enc.num_flat[s0:s1])
            v_list.append(enc.num_vals[s0:s1])
            p_list.append(enc.num_pos[s0:s1])
            ni_list.append(enc.num_nidx[s0:s1])
            pid_list.append(torch.full((s1 - s0,), new_p, dtype=torch.long))
    if not f_list:
        return NumberMentionBatch(
            unique_embs=torch.empty((0, dim), device=device, dtype=torch.float32),
            flat_emb_idx=torch.empty((0,), device=device, dtype=torch.long),
            values=torch.empty((0,), device=device, dtype=torch.float32),
            patient_ids=torch.empty((0,), device=device, dtype=torch.long),
            note_pos=torch.empty((0,), device=device, dtype=torch.float32),
            note_idx=torch.empty((0,), device=device, dtype=torch.long),
            num_patients=len(indices),
            unique_templates=(),
        )
    cat_f = torch.cat(f_list, dim=0)
    used, inv = torch.unique(cat_f, sorted=True, return_inverse=True)
    sub_tpls = tuple(enc.uniq_tpls[int(i)] for i in used.tolist())
    return NumberMentionBatch(
        unique_embs=enc.num_u_embs[used].to(device),
        flat_emb_idx=inv.to(device),
        values=torch.cat(v_list, dim=0).to(device),
        patient_ids=torch.cat(pid_list, dim=0).to(device),
        note_pos=torch.cat(p_list, dim=0).to(device),
        note_idx=torch.cat(ni_list, dim=0).to(device),
        num_patients=len(indices),
        unique_templates=sub_tpls,
    )


def plan_encodings(entries: list[dict[str, Any]]) -> dict[EncodingKey, dict[str, Any]]:
    """Group models by note representation; each group gets its own frozen pass.

    Returns ``{key: {"need_sent", "need_num", "need_note_stream", "model"}}`` for the keys
    that need any encoding (the first model of a group supplies backbone and tokenizer).
    """
    plans: dict[EncodingKey, dict[str, Any]] = {}
    for entry in entries:
        sig: FeatureSig = entry["sig"]
        need_stream = bool(entry["has_note_stream"])
        if not (sig.needs_encoding or need_stream):
            continue
        plan = plans.setdefault(
            sig.encoding,
            {"need_sent": False, "need_num": False, "need_note_stream": False, "model": entry["model"]},
        )
        plan["need_sent"] |= sig.sent_km_k > 0
        plan["need_num"] |= sig.num_km_k > 0
        plan["need_note_stream"] |= need_stream
    return plans


# --------------------------------------------------------------------------------------------
# Out-of-fold prediction assembly and Stage-2 fold preflight
# --------------------------------------------------------------------------------------------
PREDICTION_FIELDS = ("cate", "prop", "mu0", "mu1")


class FoldPredictions:
    """Out-of-fold predictions that must cover every patient exactly once before freezing."""

    def __init__(self, n_patients: int):
        self.n_patients = int(n_patients)
        self.values = {field: np.full(self.n_patients, np.nan, dtype=np.float64) for field in PREDICTION_FIELDS}
        self.counts = np.zeros(self.n_patients, dtype=np.int64)

    def assign(self, rows: np.ndarray, **fields: Any) -> None:
        rows = np.asarray(rows)
        idx = np.flatnonzero(rows) if rows.dtype == bool else rows.astype(np.int64)
        if set(fields) != set(PREDICTION_FIELDS):
            raise ValueError(f"expected prediction fields {PREDICTION_FIELDS}, got {sorted(fields)}")
        for field in PREDICTION_FIELDS:
            arr = np.asarray(fields[field], dtype=np.float64).reshape(-1)
            if arr.shape[0] != idx.shape[0]:
                raise ValueError(f"{field}: {arr.shape[0]} predictions for {idx.shape[0]} rows")
            self.values[field][idx] = arr
        np.add.at(self.counts, idx, 1)

    def freeze(self, label: str) -> dict[str, np.ndarray]:
        missing = int(np.count_nonzero(self.counts == 0))
        repeated = int(np.count_nonzero(self.counts > 1))
        if missing or repeated:
            raise RuntimeError(
                f"{label}: {missing} patients have no out-of-fold prediction and {repeated} have more "
                "than one; refusing to freeze partial or duplicated coverage"
            )
        for field in PREDICTION_FIELDS:
            bad = int(np.count_nonzero(~np.isfinite(self.values[field])))
            if bad:
                raise RuntimeError(f"{label}: {bad} non-finite {field} predictions; refusing to freeze")
        return {field: self.values[field] for field in PREDICTION_FIELDS}


STAGE2_VARIANTS: tuple[tuple[str, str], ...] = (
    ("stage2_wide", "extraction/extracted_features.csv"),
    ("stage2_filtered", "feature_selection/filtered_features.csv"),
)


def preflight_stage2_variants(
    stage2_dir: Path, fold_ids: list[int], variants: tuple[tuple[str, str], ...] = STAGE2_VARIANTS
) -> tuple[dict[str, dict[int, Path]], list[str]]:
    """Fold files per Stage-2 catalog variant, before any prediction is made.

    A variant with its file in every outer fold is returned; one with no file in any fold is
    listed as absent (skipped explicitly); any partial coverage raises ``RuntimeError``.
    """
    complete: dict[str, dict[int, Path]] = {}
    absent: list[str] = []
    for variant, csv_rel in variants:
        paths = {int(f): stage2_dir / f"outer_{int(f):03d}" / csv_rel for f in fold_ids}
        present = sorted(f for f, p in paths.items() if p.is_file())
        if not present:
            absent.append(variant)
            continue
        missing = sorted(set(paths) - set(present))
        if missing:
            raise RuntimeError(
                f"Stage-2 variant {variant!r} ({csv_rel}) is missing outer folds {missing} "
                f"(present: {present}); refusing partial coverage"
            )
        complete[variant] = paths
    return complete, absent


def load_stage2_fold_features(csv_path: Path, n_patients: int) -> pd.DataFrame:
    """One fold's Stage-2 feature table in row-id order; every row id exactly once."""
    feat_df = pd.read_csv(csv_path, low_memory=False)
    row_ids = feat_df["_oci_row_id"].to_numpy(dtype=np.int64)
    if len(np.unique(row_ids)) != len(row_ids):
        raise RuntimeError(f"{csv_path}: duplicate _oci_row_id values")
    if len(row_ids) != n_patients or not np.array_equal(np.sort(row_ids), np.arange(n_patients)):
        raise RuntimeError(f"{csv_path}: _oci_row_id does not cover rows 0..{n_patients - 1} exactly once")
    return feat_df.set_index("_oci_row_id").loc[np.arange(n_patients)].reset_index()


def stage2_feature_columns(columns) -> list[str]:
    """Model columns of a Stage-2 feature table (row id and oracle columns removed)."""
    return [
        c
        for c in columns
        if c != "_oci_row_id" and not str(c).lower().startswith(("true_", "oracle_", "ground_truth"))
    ]


def predict_stage2_variant(
    variant: str,
    heads_to_eval: list[tuple[str, Any]],
    fold_files: dict[int, Path],
    folds: np.ndarray,
    t_all: np.ndarray,
    y_all: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Out-of-fold tabular-head predictions on one Stage-2 catalog variant (all folds required)."""
    n_patients = len(folds)
    fold_ids = sorted(np.unique(folds).tolist())
    if sorted(fold_files) != fold_ids:
        raise RuntimeError(f"fold files {sorted(fold_files)} do not match outer folds {fold_ids}")
    # One preprocessing per small-P setting (TabularPreprocessor.for_model_config).
    small_p_flags = sorted({_small_p_fixes(head) for _, head in heads_to_eval}) or [False]
    fold_s2: dict[bool, list] = {flag: [] for flag in small_p_flags}
    p_counts = []
    for f in fold_ids:
        feat_df = load_stage2_fold_features(fold_files[f], n_patients)
        feat_cols = stage2_feature_columns(feat_df.columns)
        val_m = folds == f
        tr_m = ~val_m
        tr_tbl = pa.Table.from_pandas(feat_df.loc[tr_m, feat_cols], preserve_index=False)
        va_tbl = pa.Table.from_pandas(feat_df.loc[val_m, feat_cols], preserve_index=False)
        for flag in small_p_flags:
            pre = TabularPreprocessor(keep_presence_only_columns=flag, drop_reference_level=flag)
            X_tr, M_tr = pre.fit_transform(tr_tbl, feat_cols)
            X_va, M_va = pre.transform(va_tbl)
            if flag == small_p_flags[0]:
                p_counts.append(X_tr.shape[1])
            fold_s2[flag].append((val_m, tr_m, X_tr, M_tr, X_va, M_va))
    print(f"\n=== PART B: STAGE-2 EXTRACTED CATALOG: {variant} (mean P={np.mean(p_counts):.0f}) ===", flush=True)
    var_res: dict[str, Any] = {"mean_p": float(np.mean(p_counts)), "methods": {}}
    frozen: dict[str, dict[str, np.ndarray]] = {}
    with torch.inference_mode():
        for label, head in heads_to_eval:
            acc = FoldPredictions(n_patients)
            ts = time.perf_counter()
            for val_m, tr_m, X_tr, M_tr, X_va, M_va in fold_s2[_small_p_fixes(head)]:
                ol, pl, sc, _ = head(
                    torch.from_numpy(X_tr).to(device),
                    torch.from_numpy(t_all[tr_m]).to(device),
                    torch.from_numpy(y_all[tr_m]).to(device),
                    torch.from_numpy(X_va).to(device),
                    M_ctx=torch.from_numpy(M_tr).to(device),
                    M_q=torch.from_numpy(M_va).to(device),
                )
                mr, _ = head.risk_stats(ol, sc)
                p0, p1 = mr.float().cpu().unbind(dim=1)
                acc.assign(
                    val_m,
                    cate=(p1 - p0).numpy(),
                    prop=pl.float().sigmoid().cpu().numpy(),
                    mu0=p0.numpy(),
                    mu1=p1.numpy(),
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - ts
            frozen[label] = acc.freeze(label)
            var_res["methods"][label] = {"inference_s": round(dt, 2)}
            print(f"  [S2]  {label:<50s} predicted ({dt:.2f}s)", flush=True)
    return frozen, var_res


def compute_metrics(
    cate: np.ndarray,
    truth_ite: np.ndarray,
    *,
    prop: np.ndarray | None = None,
    true_prop: np.ndarray | None = None,
    mu0: np.ndarray | None = None,
    mu1: np.ndarray | None = None,
    true_y0: np.ndarray | None = None,
    true_y1: np.ndarray | None = None,
) -> dict[str, Any]:
    m = np.isfinite(cate) & np.isfinite(truth_ite)
    p, t = cate[m].astype(np.float64), truth_ite[m].astype(np.float64)
    res: dict[str, Any] = {
        "n": int(len(p)),
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae": float(np.mean(np.abs(p - t))),
        "ate_pred": float(np.mean(p)),
        "ate_true": float(np.mean(t)),
        "ate_bias": float(np.mean(p) - np.mean(t)),
        "pred_sd": float(np.std(p)),
        "pearson": (
            float(np.corrcoef(p, t)[0, 1])
            if np.std(p) > 1e-8 and np.std(t) > 1e-8
            else 0.0
        ),
        "spearman": (
            float(spearmanr(p, t).statistic)
            if np.std(p) > 1e-8 and np.std(t) > 1e-8
            else 0.0
        ),
    }
    if prop is not None and true_prop is not None:
        pm = np.isfinite(prop) & np.isfinite(true_prop)
        res["prop_rmse"] = float(np.sqrt(np.mean((prop[pm] - true_prop[pm]) ** 2)))
    if (
        mu0 is not None
        and mu1 is not None
        and true_y0 is not None
        and true_y1 is not None
    ):
        rm = (
            np.isfinite(mu0)
            & np.isfinite(mu1)
            & np.isfinite(true_y0)
            & np.isfinite(true_y1)
        )
        res["risk_rmse"] = float(
            np.sqrt(
                0.5
                * (
                    np.mean((mu0[rm] - true_y0[rm]) ** 2)
                    + np.mean((mu1[rm] - true_y1[rm]) ** 2)
                )
            )
        )
    return res


def _build_note_stream_indexer(ns: NoteNumericStreamData):
    n_pats = ns.num_patients
    note_lens = np.asarray(ns.note_lengths, dtype=np.int64)
    note_offs = np.zeros(n_pats + 1, dtype=np.int64)
    note_offs[1:] = np.cumsum(note_lens)
    m_gn = ns.mention_note_idx.to("cpu", dtype=torch.long)
    m_offs = torch.searchsorted(m_gn, torch.from_numpy(note_offs), right=False).numpy()
    return (
        ns.note_embs.cpu(),
        ns.note_times.cpu(),
        ns.note_days,
        note_offs,
        ns.mention_ctx.cpu(),
        ns.mention_vals.cpu(),
        m_gn,
        m_offs,
    )


def _gather_note_stream_by_indices(
    indexer, indices: np.ndarray, device: torch.device
) -> NoteNumericStreamData:
    (
        note_embs_cpu,
        note_times_cpu,
        note_days_all,
        note_offs,
        m_ctx_cpu,
        m_vals_cpu,
        m_gn_cpu,
        m_offs,
    ) = indexer
    dim = int(note_embs_cpu.shape[1])

    ne_list, nt_list, nd_list, nl_list = [], [], [], []
    mc_list, mv_list, mg_list = [], [], []
    note_base = 0
    for p_idx in indices:
        n0, n1 = int(note_offs[p_idx]), int(note_offs[p_idx + 1])
        n_len = n1 - n0
        nl_list.append(n_len)
        nd_list.append(note_days_all[p_idx])
        if n_len > 0:
            ne_list.append(note_embs_cpu[n0:n1])
            nt_list.append(note_times_cpu[n0:n1])
            m0, m1 = int(m_offs[p_idx]), int(m_offs[p_idx + 1])
            if m1 > m0:
                mc_list.append(m_ctx_cpu[m0:m1])
                mv_list.append(m_vals_cpu[m0:m1])
                mg_list.append((m_gn_cpu[m0:m1] - n0) + note_base)
        note_base += n_len

    if ne_list:
        ne_t = torch.cat(ne_list, dim=0).to(device)
        nt_t = torch.cat(nt_list, dim=0).to(device)
    else:
        ne_t = torch.empty((0, dim), device=device, dtype=torch.float32)
        nt_t = torch.empty((0, 3), device=device, dtype=torch.float32)

    if mc_list:
        mc_t = torch.cat(mc_list, dim=0).to(device)
        mv_t = torch.cat(mv_list, dim=0).to(device)
        mg_t = torch.cat(mg_list, dim=0).to("cpu", dtype=torch.long)
    else:
        mc_t = torch.empty((0, dim), device=device, dtype=torch.float32)
        mv_t = torch.empty((0,), device=device, dtype=torch.float32)
        mg_t = torch.empty((0,), device="cpu", dtype=torch.long)

    return NoteNumericStreamData(
        note_embs=ne_t,
        note_times=nt_t,
        note_days=nd_list,
        note_lengths=nl_list,
        mention_ctx=mc_t,
        mention_vals=mv_t,
        mention_note_idx=mg_t,
    )


def _format_row(label: str, m: dict[str, Any]) -> str:
    inf_s = f"{m['inference_s']:.2f}s" if "inference_s" in m else "—"
    return (
        f"| {label:<50s} | {m['rmse']:.4f} | {m['mae']:.4f} | {m['ate_bias']:+.4f} "
        f"| {m['pearson']:+.3f} | {m['spearman']:+.3f} | {m.get('risk_rmse', float('nan')):.4f} "
        f"| {m.get('prop_rmse', float('nan')):.4f} | {inf_s:>7s} |"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "5-fold strictly-raw-notes (and optional Stage-2 extracted catalog) benchmark "
            "on S0/n5000/seed101 comparing multimodal CausalPFN runs vs OCI Stage-2 Ensemble "
            "and frozen tabular PFN."
        )
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=Path("artifacts/MultimodalTabularPFN_2026-12-09"),
        help="Primary MultimodalTabularPFN run directory.",
    )
    ap.add_argument(
        "--extra-run-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional additional multimodal run directory (repeatable).",
    )
    ap.add_argument(
        "--tabular-dir",
        type=Path,
        default=Path("artifacts/SparseTabularCausalPFN_2026-12-09"),
        help="Frozen SparseTabularCausalPFN baseline run directory.",
    )
    ap.add_argument(
        "--no-tabular-baseline",
        action="store_true",
        help="Skip evaluating the frozen tabular PFN baseline.",
    )
    ap.add_argument(
        "--backbone-path",
        type=Path,
        default=Path("artifacts/tinyoncbert_6l_384d"),
        help="Frozen clinical text encoder path override.",
    )
    ap.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("artifacts/n5000_h200"),
        help="Cohort root directory containing data/dataset.parquet.",
    )
    ap.add_argument(
        "--stage2-dir",
        type=Path,
        default=None,
        help=(
            "OCI Stage-2 output directory containing cross_fitted_predictions.csv "
            "(default: <cohort-dir>/runs/qwen36_h200/stage2_closed_ontologies/output)."
        ),
    )
    dates = ap.add_mutually_exclusive_group()
    dates.add_argument(
        "--dated-notes-run",
        type=Path,
        default=None,
        help=(
            "Dated-notes run output directory: read the cohort from its verified "
            "input/analysis_cohort.parquet (SHA-256 checked against "
            "input/pretreatment_notes_manifest.json) and give each note its relative day "
            "from the note header. Without it the notes are undated."
        ),
    )
    dates.add_argument(
        "--synthetic-note-days",
        action="store_true",
        help=(
            "Give undated notes the artificial 30-day spacing ending on day zero (the earlier "
            "behavior); methods that read note days are flagged synthetic_30_day_spacing."
        ),
    )
    ap.add_argument(
        "--include-latest",
        action="store_true",
        help="Also evaluate checkpoint.pt for each run if its step differs from best_checkpoint.pt.",
    )
    ap.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Skip Part B evaluation on Stage-2 extracted_features.csv / filtered_features.csv.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size of the frozen TinyOncBERT encoding passes.",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device (default: cuda if available else cpu).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: <run-dir>/eval_n5000_s0_seed101.json).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    primary_dir = _resolve_path(args.run_dir)
    extra_dirs = [_resolve_path(p) for p in args.extra_run_dir]
    backbone_path = _resolve_path(args.backbone_path)
    cohort_dir = _resolve_path(args.cohort_dir)
    stage2_dir = (
        _resolve_path(args.stage2_dir)
        if args.stage2_dir is not None
        else (cohort_dir / "runs/qwen36_h200/stage2_closed_ontologies/output")
    )
    if args.dated_notes_run is not None:
        dated_run = _resolve_path(args.dated_notes_run)
        dataset_pq, id_col, text_col = verified_dated_notes_cohort(dated_run)
        note_dates = "dated_notes_manifest"
    else:
        dataset_pq, id_col, text_col = cohort_dir / "data/dataset.parquet", "patient_id", "clinical_text"
        note_dates = "synthetic_30_day_spacing" if args.synthetic_note_days else "none"
    pred_csv = stage2_dir / "cross_fitted_predictions.csv"
    out_json = (
        _resolve_path(args.output)
        if args.output is not None
        else (primary_dir / "eval_n5000_s0_seed101.json")
    )

    # 1. Load OCI Stage-2 predictions and the model inputs. Oracle columns are
    #    read only after every prediction below is frozen and hashed.
    pred_df = (
        pd.read_csv(pred_csv)
        .sort_values("_oci_row_id")
        .reset_index(drop=True)
    )
    ds = (
        pd.read_parquet(dataset_pq, columns=[id_col, text_col])
        .rename(columns={id_col: "patient_id", text_col: "clinical_text"})
        .reset_index(drop=True)
    )
    if not np.array_equal(
        pred_df["_oci_row_id"].to_numpy(dtype=np.int64), np.arange(len(ds))
    ):
        raise RuntimeError("_oci_row_id alignment mismatch between predictions and dataset")
    if not np.array_equal(pred_df["patient_id"].to_numpy(), ds["patient_id"].to_numpy()):
        raise RuntimeError("patient_id alignment mismatch between predictions and dataset")

    folds = pred_df["outer_fold"].to_numpy(dtype=np.int64)
    fold_ids = sorted(np.unique(folds).tolist())
    t_all = pred_df["treatment"].to_numpy(dtype=np.float32)
    y_all = pred_df["outcome"].to_numpy(dtype=np.float32)
    n_patients = len(ds)
    # Every Stage-2 catalog variant needs its file in every outer fold (checked before any work).
    stage2_fold_files: dict[str, dict[int, Path]] = {}
    stage2_absent: list[str] = []
    if not args.skip_stage2:
        stage2_fold_files, stage2_absent = preflight_stage2_variants(stage2_dir, fold_ids)
        for variant in stage2_absent:
            print(f"Stage-2 variant {variant}: no fold files under {stage2_dir}; skipped", flush=True)
    # Every method's out-of-fold predictions, frozen before oracle data is read.
    frozen_preds: dict[str, dict[str, np.ndarray]] = {
        "oci_stage2_ensemble": {
            "cate": pred_df["estimated_cate"].to_numpy(dtype=np.float64),
            "prop": pred_df["propensity"].to_numpy(dtype=np.float64),
            "mu0": pred_df["mu0"].to_numpy(dtype=np.float64),
            "mu1": pred_df["mu1"].to_numpy(dtype=np.float64),
        }
    }

    # 2. Load multimodal models (+ optional frozen tabular baseline)
    all_run_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for rd in [primary_dir, *extra_dirs]:
        if rd not in seen_dirs:
            all_run_dirs.append(rd)
            seen_dirs.add(rd)

    loaded_models: list[dict[str, Any]] = []
    for idx, rd in enumerate(all_run_dirs):
        mm, state = load_multimodal_pfn_run(
            rd, device=str(device), prefer_best=False, backbone_override=backbone_path
        )
        step = int(state.get("step", -1))
        entry = {
            "name": rd.name,
            "run_dir": str(rd),
            "tag": f"{rd.name} (s{step})",
            "is_primary": idx == 0,
            "checkpoint": "final",
            "step": step,
            "model": mm,
            "state": state,
            "sig": _feature_sig(mm.feature_cfg),
            "has_note_stream": bool(
                mm.temporal_encoder is not None and mm.temporal_encoder.has_note_numeric
            ),
        }
        loaded_models.append(entry)
        print(
            f"Loaded {entry['tag']} | sig={_sig_tag(entry['sig'])} | "
            f"note_stream={entry['has_note_stream']} | "
            f"head_drift={state.get('head_drift_rms')}",
            flush=True,
        )
        if args.include_latest and (rd / "best_checkpoint.pt").is_file():
            mm_best, st_best = load_multimodal_pfn_run(
                rd, device=str(device), prefer_best=True, backbone_override=backbone_path
            )
            best_step = int(st_best.get("step", -1))
            if best_step != step:
                best_entry = {
                    "name": rd.name,
                    "run_dir": str(rd),
                    "tag": f"{rd.name} (s{best_step}, best)",
                    "is_primary": False,
                    "checkpoint": "best",
                    "step": best_step,
                    "model": mm_best,
                    "state": st_best,
                    "sig": _feature_sig(mm_best.feature_cfg),
                    "has_note_stream": bool(
                        mm_best.temporal_encoder is not None
                        and mm_best.temporal_encoder.has_note_numeric
                    ),
                }
                loaded_models.append(best_entry)
                print(
                    f"Loaded {best_entry['tag']} | sig={_sig_tag(best_entry['sig'])}",
                    flush=True,
                )

    tab_base = None
    tab_state: dict[str, Any] = {}
    tab_label = ""
    if not args.no_tabular_baseline and args.tabular_dir is not None:
        tab_dir = _resolve_path(args.tabular_dir)
        tab_base, tab_state = load_tabular_run(tab_dir, device=str(device), prefer_best=False)
        tab_label = f"{tab_dir.name} (s{int(tab_state.get('step', -1))})"
        print(f"Loaded frozen tabular baseline: {tab_label}", flush=True)

    unique_sigs: list[FeatureSig] = []
    for entry in loaded_models:
        if entry["sig"] not in unique_sigs:
            unique_sigs.append(entry["sig"])
    sig_tags = _unique_sig_tags(unique_sigs)

    need_lex_svd = any(sig.lex_svd_dim > 0 for sig in unique_sigs)
    need_tfidf = any(sig.lex_tfidf_dim > 0 for sig in unique_sigs)

    # =========================================================================
    # PART A: STRICTLY RAW PATIENT NOTES ONLY (ZERO LLM EXTRACTION)
    # =========================================================================
    texts = ds["clinical_text"].astype(str).tolist()
    rows = build_note_rows(texts, note_dates)
    n_dated_notes = sum(1 for r in rows for n in r["notes"] if "day_from_index" in n)
    n_notes_total = sum(len(r["notes"]) for r in rows)
    print(
        f"Note dates: {note_dates} ({n_dated_notes:,} of {n_notes_total:,} notes carry day_from_index)",
        flush=True,
    )
    if note_dates == "none" and (
        any(sig.reads_note_days for sig in unique_sigs) or any(e["has_note_stream"] for e in loaded_models)
    ):
        print(
            "WARNING: the notes are undated; methods whose features read note days are flagged "
            "note_timing=undated (pass --dated-notes-run for verified dates)",
            flush=True,
        )
    # Note-meta blocks keyed by (26-d with cadence, timeline reads day_from_index)
    tl_meta = {
        (inc_cad, rel): np.zeros((n_patients, 26 if inc_cad else 16), dtype=np.float32)
        for inc_cad in (False, True)
        for rel in (False, True)
    }
    lex_list: list[list[float]] = []
    note_ngrams: list[Any] = []
    for i, row in enumerate(rows):
        notes = row["notes"]
        for block_key, block in note_meta_blocks(notes, note_dates).items():
            tl_meta[block_key][i] = block
        if need_lex_svd:
            lex_list.append(note_lexical_vector(notes))
        if need_tfidf:
            note_ngrams.append(patient_clinical_ngrams(notes))
    lex_raw_t = (
        torch.from_numpy(np.asarray(lex_list, dtype=np.float32))
        if need_lex_svd
        else None
    )

    # One frozen TinyOncBERT pass per note representation (EncodingKey).
    encodings: dict[EncodingKey, RawNoteEncoding] = {}
    for key, plan in plan_encodings(loaded_models).items():
        enc = encode_raw_notes(
            rows,
            plan["model"].backbone,
            plan["model"].tokenizer,
            device,
            key,
            need_sent=plan["need_sent"],
            need_num=plan["need_num"],
            need_note_stream=plan["need_note_stream"],
            batch_size=int(args.batch_size),
            undated_note_days=undated_note_day_policy(note_dates),
        )
        encodings[key] = enc
        print(
            f"Raw-note TinyOncBERT pass {dict(key._asdict())} done in {enc.seconds:.1f}s | "
            f"sents={enc.n_sents:,} nums={enc.n_nums:,} notes={enc.n_notes:,}",
            flush=True,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    enc_s = sum(enc.seconds for enc in encodings.values())

    # Precompute strictly context-only fold matrices for each unique feature signature
    fold_cache_by_sig: dict[FeatureSig, list[tuple[Any, ...]]] = {
        sig: [] for sig in unique_sigs
    }
    fold0_names_by_sig: dict[FeatureSig, list[str]] = {}
    t_km = time.monotonic()
    for f in fold_ids:
        val_m = folds == f
        tr_m = ~val_m
        ctx_idx = np.flatnonzero(tr_m)
        q_idx = np.flatnonzero(val_m)

        # Sentence and number projections depend on the note representation (EncodingKey).
        sent_fold_cache: dict[tuple[EncodingKey, int], tuple[torch.Tensor, torch.Tensor]] = {}
        num_fold_cache: dict[
            tuple[EncodingKey, int, float], tuple[torch.Tensor, torch.Tensor, list[str]]
        ] = {}
        lex_fold_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        tfidf_fold_cache: dict[
            tuple[int, float, int], tuple[torch.Tensor, torch.Tensor, list[str]]
        ] = {}

        for sig in unique_sigs:
            sk, nk, tau = sig.sent_km_k, sig.num_km_k, sig.num_km_tau
            ld, td, tcorr, tvocab = sig.lex_svd_dim, sig.lex_tfidf_dim, sig.lex_tfidf_max_corr, sig.lex_tfidf_cand_vocab
            enc = encodings.get(sig.encoding)
            c_parts: list[torch.Tensor] = []
            q_parts: list[torch.Tensor] = []
            names: list[str] = []

            if sk > 0:
                skey = (sig.encoding, sk)
                if skey not in sent_fold_cache:
                    assert enc is not None and enc.sent_embs_np is not None
                    sent_fold_cache[skey] = project_cached_sent_km(
                        enc.sent_embs_np,
                        enc.sent_offsets,
                        ctx_idx,
                        q_idx,
                        sk,
                        device,
                        max_pool=8192,
                        n_iter=12,
                    )
                s_c, s_q = sent_fold_cache[skey]
                c_parts.append(s_c)
                q_parts.append(s_q)
                if f == fold_ids[0]:
                    names.extend(f"sent_{i}" for i in range(s_c.shape[1]))

            if nk > 0:
                nkey = (sig.encoding, nk, tau)
                if nkey not in num_fold_cache:
                    assert enc is not None
                    ctx_nb = gather_number_mentions(enc, ctx_idx, device)
                    q_nb = gather_number_mentions(enc, q_idx, device)
                    num_fold_cache[nkey] = fit_and_project_num_km(
                        ctx_nb, q_nb, nk, tau=tau, return_labels=True
                    )
                n_c, n_q, n_labels = num_fold_cache[nkey]
                c_parts.append(n_c)
                q_parts.append(n_q)
                if f == fold_ids[0]:
                    names.extend(
                        f"num_{i}:{lbl[:42]}" for i, lbl in enumerate(n_labels)
                    )

            if ld > 0:
                assert lex_raw_t is not None
                if ld not in lex_fold_cache:
                    c_lex = lex_raw_t[ctx_idx].to(device)
                    q_lex = lex_raw_t[q_idx].to(device)
                    mu_l, basis_l, rms_l = _fit_lexical_basis(c_lex, ld)
                    lex_fold_cache[ld] = (
                        ((c_lex - mu_l) @ basis_l) / rms_l,
                        ((q_lex - mu_l) @ basis_l) / rms_l,
                    )
                l_c, l_q = lex_fold_cache[ld]
                c_parts.append(l_c)
                q_parts.append(l_q)
                if f == fold_ids[0]:
                    names.extend(f"lex_svd_{i}" for i in range(l_c.shape[1]))

            if td > 0:
                tkey = (td, tcorr, tvocab)
                if tkey not in tfidf_fold_cache:
                    ctx_ng = [note_ngrams[i] for i in ctx_idx]
                    q_ng = [note_ngrams[i] for i in q_idx]
                    tfidf_fold_cache[tkey] = extract_dedup_tfidf_features(
                        ctx_ng,
                        q_ng,
                        device,
                        max_cols=td,
                        max_corr=tcorr,
                        cand_vocab=tvocab,
                    )
                tf_c, tf_q, tf_names = tfidf_fold_cache[tkey]
                c_parts.append(tf_c)
                q_parts.append(tf_q)
                if f == fold_ids[0]:
                    names.extend(tf_names)

            tl_block = tl_meta[(sig.include_presence_features, sig.note_timeline_day_from_index)]
            tl_c_use = torch.from_numpy(tl_block[ctx_idx]).to(device)
            tl_q_use = torch.from_numpy(tl_block[q_idx]).to(device)
            c_parts.append(tl_c_use)
            q_parts.append(tl_q_use)
            if f == fold_ids[0]:
                names.extend(f"note_meta_{i}" for i in range(tl_c_use.shape[1]))
                fold0_names_by_sig[sig] = names

            X_c = torch.cat(c_parts, dim=1).cpu()
            X_q = torch.cat(q_parts, dim=1).cpu()
            fold_cache_by_sig[sig].append((f, val_m, tr_m, ctx_idx, q_idx, X_c, X_q))

        p_summary = ", ".join(
            f"{sig_tags[sig]}:P={fold_cache_by_sig[sig][-1][5].shape[1]}"
            for sig in unique_sigs
        )
        print(f"  Built raw-note fold {f} ({p_summary})", flush=True)
    km_s = time.monotonic() - t_km

    raw_results: dict[str, dict[str, Any]] = {}
    fold0_roles: dict[str, list[dict[str, Any]]] = {}

    def _eval_raw_runner(name: str, sig: FeatureSig, runner_fn, *, e2e: bool = False):
        key = f"raw::{name}"
        if key in frozen_preds:
            raise RuntimeError(f"two raw-note methods share the label {name!r}")
        acc = FoldPredictions(n_patients)
        ts = time.perf_counter()
        fold0_mem = None
        for f, val_m, tr_m, ctx_idx, q_idx, Xc_cpu, Xq_cpu in fold_cache_by_sig[sig]:
            Xc = Xc_cpu.to(device)
            Xq = Xq_cpu.to(device)
            tc = torch.from_numpy(t_all[tr_m]).to(device)
            yc = torch.from_numpy(y_all[tr_m]).to(device)
            ol, pl, sc, mem, risk_fn = runner_fn(Xc, Xq, tc, yc, ctx_idx, q_idx)
            mr, _ = risk_fn(ol, sc)
            p0, p1 = mr.float().cpu().unbind(dim=1)
            acc.assign(
                val_m,
                cate=(p1 - p0).numpy(),
                prop=pl.float().sigmoid().cpu().numpy(),
                mu0=p0.numpy(),
                mu1=p1.numpy(),
            )
            if f == fold_ids[0]:
                fold0_mem = mem
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - ts
        frozen_preds[key] = acc.freeze(name)
        raw_results[name] = {
            "inference_s": round(dt, 2),
            "feature_sig": sig_tags[sig],
            "note_chunk_tokens": int(sig.encoding.note_chunk_tokens),
            "note_timing": note_timing_flag(note_dates, reads_note_days=sig.reads_note_days or e2e),
            "n_explicit_cols": int(fold_cache_by_sig[sig][0][5].shape[1]),
        }
        print(f"  [RAW] {name:<50s} predicted ({dt:.2f}s)", flush=True)
        return fold0_mem

    def _run_e2e(model_obj, ns_indexer):
        def _fn(Xc, Xq, tc, yc, ctx_idx, q_idx):
            ns_c = _gather_note_stream_by_indices(ns_indexer, ctx_idx, device)
            ns_q = _gather_note_stream_by_indices(ns_indexer, q_idx, device)
            ol, pl, sc, mem = model_obj.forward_notes_only_from_explicit(
                Xc, Xq, ns_c, ns_q, tc, yc
            )
            return ol, pl, sc, mem, model_obj.risk_stats

        return _fn

    def _run_head(head_obj):
        def _fn(Xc, Xq, tc, yc, ctx_idx, q_idx):
            ol, pl, sc, mem = head_obj(Xc, tc, yc, Xq)
            return ol, pl, sc, mem, head_obj.risk_stats

        return _fn

    print("\n=== PART A: STRICTLY RAW PATIENT NOTES ONLY (ZERO LLM EXTRACTION) ===", flush=True)
    with torch.inference_mode():
        for entry in loaded_models:
            mm = entry["model"]
            sig = entry["sig"]
            enc = encodings.get(sig.encoding)
            ns_indexer = enc.ns_indexer if enc is not None else None
            if entry["has_note_stream"] and ns_indexer is not None:
                e2e_label = f"{entry['tag']} [E2E]"
                mem_e2e = _eval_raw_runner(e2e_label, sig, _run_e2e(mm, ns_indexer), e2e=True)
                if mem_e2e is not None:
                    d_l = int(mm.model_cfg.learned_temporal_dim)
                    all_names = fold0_names_by_sig[sig] + [
                        f"learned_note_num_z_{i}" for i in range(d_l)
                    ]
                    if len(all_names) == mem_e2e.n_features:
                        rep = mm.tabular_head.column_role_report(
                            mem_e2e, all_names, calibrated=True
                        )
                        fold0_roles[e2e_label] = rep[:15]
            _eval_raw_runner(f"{entry['tag']} [tab-head]", sig, _run_head(mm.tabular_head))

        if tab_base is not None:
            for sig in unique_sigs:
                suffix = f" [{sig_tags[sig]}]" if len(unique_sigs) > 1 else ""
                _eval_raw_runner(f"{tab_label}{suffix}", sig, _run_head(tab_base))

    # Print primary Fold-0 discovered blind roles
    primary_e2e_key = f"{loaded_models[0]['tag']} [E2E]"
    if primary_e2e_key in fold0_roles:
        print(f"\nTop 12 blind raw-note features discovered by {primary_e2e_key} (Fold 0):", flush=True)
        for r in fold0_roles[primary_e2e_key][:12]:
            print(
                f"  {r['feature']:<52s} role={r['predicted_role']:<11s} "
                f"p_sig={r['p_signal']:.3f} p_conf={r['p_any_confounder']:.3f} "
                f"p_mod={r['p_any_modifier']:.3f}",
                flush=True,
            )

    # =========================================================================
    # PART B: STAGE-2 EXTRACTED FEATURES ([tab-head] vs OCI & frozen tabular PFN)
    # =========================================================================
    stage2_results: dict[str, dict[str, Any]] = {
        variant: {"skipped": "no fold files"} for variant in stage2_absent
    }
    heads_to_eval = [
        (f"{entry['tag']} [tab-head]", entry["model"].tabular_head)
        for entry in loaded_models
    ]
    if tab_base is not None:
        heads_to_eval.append((tab_label, tab_base))
    for variant, fold_files in stage2_fold_files.items():
        variant_preds, var_res = predict_stage2_variant(
            variant, heads_to_eval, fold_files, folds, t_all, y_all, device
        )
        for label, preds in variant_preds.items():
            if f"{variant}::{label}" in frozen_preds:
                raise RuntimeError(f"two Stage-2 methods share the label {label!r}")
            frozen_preds[f"{variant}::{label}"] = preds
        stage2_results[variant] = var_res

    # =========================================================================
    # FREEZE: hash every prediction, save them, and only then read the oracle.
    # =========================================================================
    digest = hashlib.sha256()
    for key in sorted(frozen_preds):
        digest.update(key.encode() + b"\x00")
        for field in ("cate", "prop", "mu0", "mu1"):
            digest.update(np.ascontiguousarray(frozen_preds[key][field], dtype="<f8").tobytes())
    prediction_sha256 = digest.hexdigest()
    pred_npz = out_json.with_suffix(".predictions.npz")
    pred_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        pred_npz,
        **{f"{key}|{field}": arr for key, d in frozen_preds.items() for field, arr in d.items()},
    )
    print(f"\nFroze {len(frozen_preds)} prediction sets: sha256={prediction_sha256}", flush=True)

    oracle = pd.read_parquet(
        dataset_pq, columns=["true_ite", "true_treatment_prob", "true_y0", "true_y1"]
    ).reset_index(drop=True)
    truth_ite = oracle["true_ite"].to_numpy(dtype=np.float64)
    true_prop = oracle["true_treatment_prob"].to_numpy(dtype=np.float64)
    true_y0 = oracle["true_y0"].to_numpy(dtype=np.float64)
    true_y1 = oracle["true_y1"].to_numpy(dtype=np.float64)

    def _score(key: str) -> dict[str, Any]:
        d = frozen_preds[key]
        return compute_metrics(d["cate"], truth_ite, prop=d["prop"], true_prop=true_prop,
                               mu0=d["mu0"], mu1=d["mu1"], true_y0=true_y0, true_y1=true_y1)

    oci_ens_m = _score("oci_stage2_ensemble")
    for name in raw_results:
        raw_results[name] = {**_score(f"raw::{name}"), **raw_results[name]}
    for variant, var_res in stage2_results.items():
        for label in var_res.get("methods", {}):
            var_res["methods"][label] = {**_score(f"{variant}::{label}"), **var_res["methods"][label]}
            m = var_res["methods"][label]
            print(
                f"  [S2]  {variant}/{label:<40s} RMSE={m['rmse']:.4f} r={m['pearson']:+.3f} "
                f"rho={m['spearman']:+.3f} Risk={m['risk_rmse']:.4f} Prop={m['prop_rmse']:.4f}",
                flush=True,
            )

    # Fold-level harness: each outer fold's held-out rows are one cohort.
    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, score_cohorts, summarize

    harness_truths = {}
    harness_preds = []
    for f in fold_ids:
        val = folds == f
        cid = f"fold_{f}"
        harness_truths[cid] = CohortTruth(cohort_id=cid, true_ite=truth_ite[val], true_y0=true_y0[val],
                                          true_y1=true_y1[val], true_prop=true_prop[val])
        for key, d in frozen_preds.items():
            harness_preds.append(CohortPrediction(cohort_id=cid, method=key, cate=d["cate"][val],
                                                  mu0=d["mu0"][val], mu1=d["mu1"][val],
                                                  prop=d["prop"][val]))
    harness = summarize(score_cohorts(harness_preds, harness_truths), n_boot=1000)

    # Markdown summary table to stdout
    print("\n### Summary — S0/n5000/seed101 (5 Exact Outer Folds, Raw Notes Only)\n", flush=True)
    header = (
        f"| {'Method':<50s} | {'RMSE':>6s} | {'MAE':>6s} | {'Bias':>7s} "
        f"| {'r':>6s} | {'rho':>6s} | {'Risk':>6s} | {'Prop':>6s} | {'Infer':>7s} |"
    )
    sep = f"|{'-' * 52}|{'-' * 8}|{'-' * 8}|{'-' * 9}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 8}|{'-' * 9}|"
    print(header, flush=True)
    print(sep, flush=True)
    print(_format_row("OCI Stage-2 Ensemble (Qwen3.6-35B, hours)", oci_ens_m), flush=True)
    for label, m in raw_results.items():
        print(_format_row(label, m), flush=True)

    payload = {
        "cell": "S0/n5000/seed101",
        "cohort_dir": str(cohort_dir),
        "stage2_dir": str(stage2_dir),
        "backbone_path": str(backbone_path),
        "n_patients": int(n_patients),
        "n_folds": int(len(fold_ids)),
        "models": [
            {
                "name": e["name"],
                "run_dir": e["run_dir"],
                "checkpoint": e["checkpoint"],
                "step": e["step"],
                "feature_cfg": asdict(e["model"].feature_cfg),
                "model_cfg": asdict(e["model"].model_cfg),
                "has_note_stream": e["has_note_stream"],
                "head_drift_rms": e["state"].get("head_drift_rms"),
            }
            for e in loaded_models
        ],
        "tabular_baseline": tab_label if tab_base is not None else None,
        "prediction_sha256": prediction_sha256,
        "predictions_file": str(pred_npz),
        "harness_by_fold": harness,
        "oci_stage2_ensemble": oci_ens_m,
        "note_dates": {
            "source": note_dates,
            "dataset": str(dataset_pq),
            "notes": int(n_notes_total),
            "notes_with_day_from_index": int(n_dated_notes),
        },
        "raw_notes_only": {
            "tinyoncbert_encode_s": round(enc_s, 2),
            "note_encodings": [enc.summary() for enc in encodings.values()],
            "fold_projection_s": round(km_s, 2),
            "methods": raw_results,
            "fold0_top_roles": fold0_roles,
        },
        "stage2_extracted_features": stage2_results,
        "total_elapsed_s": round(time.monotonic() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"\nSaved results to {out_json} (total elapsed: {payload['total_elapsed_s']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
