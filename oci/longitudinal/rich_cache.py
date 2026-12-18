"""Stream C: a cache of a ``rich_records_v1`` corpus and Stage-3 episodes drawn from it.

``prepare`` (:func:`prepare_rich_cache`) encodes a corpus written by ``python -m
synthetic_data.cli rich-records generate`` once with the frozen TinyOncBERT backbone, under
one explicit feature preset (default ``multimodal_presence_chunks64_rich_2026-12-11``), into
memory-mapped arrays in the layout of the format-3 MMAI v23 cache, with per-note provenance
for every note channel:

* every selected 64-token unit's embedding with its note (``sent_*``), so SentKM and the
  chunk stream follow note thinning, and a 64-bit key of its text (``sent_text_key``), so
  SentKM fits its centroids on each distinct unit once, as the live featurizer does;
* mean-pooled note embeddings, days, and timeline parts (canonical note type, words, day);
* ``[MASK]``-anchored numeric mentions with their note (``num_*``) and a key of their anchor
  (template and slot, ``num_anchor_key``), so NumKM weighs each distinct anchor by
  ``log1p`` of its count, as the live featurizer does;
* each note's clinical 1-2gram counts over the split's lexical vocabulary
  (``lex_note_*``: the 1-2grams of at least two patients, most frequent first, capped), so
  the TF-IDF columns follow note thinning too;
* the 220-d structured summary and 64-d presence vectors, with each patient's structured
  event days and encounter settings, so the note-dependent parts are recomputed for the
  retained notes, and each patient's structured events themselves (labs, vitals, PROs,
  encounters as JSON, ``struct_rows``), which the learned temporal encoder reads in
  ``longitudinal`` episodes as it reads a ``longitudinal`` corpus's rows;
* the documented table (the record realism contract's 70 columns and the cohort's 8
  disease-feature columns), the input of Stream C's causal programs;
* each patient's ``(kept, total)`` units under the preset's ``max_sentences`` cap (the
  build fails closed below the preset's ``min_chunk_retention``) and the last-note-to-index
  gap (the Stream-A note-day shift draws from it).

The corpus's ``oracle/`` directory is never opened, and no column named like latent truth
(``true_*``, ``oracle_*``, ``ground_truth*``, ``latent*``) enters the cache.

:class:`RichRecordsEpisodeStore` samples Stage-3 Stream-C episodes from a cache split:
patients from one cohort, one cancer, or the whole split; treatment and outcome from a
library program, either a grammar or named tabular program bound to the episode's
documented columns (``causal_programs.bind_to_records``) or a record program of the
library's ``stream_c.record_programs`` (``simulate_on_records``); optional note thinning
(MCAR or access-collider), after which every note channel is rebuilt from the retained
notes; and one of four observation modes: ``notes_only`` (the columns of the evaluation's
``notes_only`` corpora), ``longitudinal`` (the structured summary and presence columns as
well, as the ``longitudinal`` corpora give them), ``documented`` (a revealed subset of
documented columns, as extracted variables), or ``longitudinal_documented`` (both).
With partial capture, the combined view reconstructs the table from visible events and note
types. The learned temporal columns come from the note stream. Both longitudinal views also
use the structured events (the episode's
``rows_ctx`` and ``rows_q``). :meth:`RichRecordsEpisodeStore.episode_mechanism` draws only an
episode's patients and mechanism, with the same generators and calls as ``sample_episode`` (the
library profiler's Stream C layer, ``oci.rounds.profile``, measures training draws with it).

``python -m oci.longitudinal.rich_cache prepare --corpus DIR --output-dir DIR`` builds a
cache; ``report --cache-dir DIR`` prints its retention and size summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from array import array
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .rich_cache_io import (
    BACKBONE_FILES as BACKBONE_FILES,
    ArrayWriter as _ArrayWriter,
    CohortJournal,
    atomic_json,
    backbone_sha256,
    exclusive_build,
    monitor_ids,
    split_checksums,
    verify_completed_split,
    verify_shards,
)
from .events import (
    CROSS_MODAL_PRESENCE_SIZE,
    NOTE_CADENCE_SIZE,
    cross_modal_presence_vector,
    note_cadence_stats,
    patient_presence_vector,
    patient_summary_vector,
)
from .note_numbers import (
    NoteNumericStreamData,
    check_chunk_retention,
    chunk_retention_summary,
    dedup_correlated_columns,
    encode_cohort_notes_and_numbers,
    note_text,
    patient_clinical_ngrams,
    project_cached_num_km,
)
from .note_types import (
    NOTE_TYPE_VOCAB,
    NOTE_TYPES,
    RICH_TIMELINE_DIM,
    note_words,
    rich_timeline_features_from_parts,
)

#: v2 adds the unit text keys, the numeric anchor keys, and the structured event rows.
RICH_CACHE_FORMAT = "rich_records_cache_v2"
DEFAULT_FEATURE_PRESET = "multimodal_presence_chunks64_rich_2026-12-11"
TRAIN_SPLIT = "train"
MONITOR_SPLIT = "monitor"
DISEASE_SLOTS = 8
#: Column-name prefixes that never enter the cache (latent truth).
FORBIDDEN_PREFIXES = ("true_", "oracle_", "ground_truth", "latent")
#: Lexical vocabulary cap per split (1-2grams of at least two patients, most frequent first).
DEFAULT_LEXICAL_VOCAB = 50_000
#: Encounter settings of the presence skeleton.
_SETTINGS = ("", "outpatient", "emergency", "inpatient")
_SETTING_CODE = {s: i for i, s in enumerate(_SETTINGS)}
#: Stream-C observation modes.
OBS_MODES = ("notes_only", "longitudinal", "documented")
#: Extended Stream-C observation modes including fused pre-structured tabular + 5-modality longitudinal.
ALL_OBS_MODES = (*OBS_MODES, "longitudinal_documented")

_LIBRARY_RNG_TAG = 4513
_LIBRARY_BIND_ATTEMPTS = 8
_LIBRARY_MIN_OBSERVED_FRAC = 0.10


def _contract():
    from synthetic_data.rich_records.contract import DOCUMENTED_COLUMNS

    return DOCUMENTED_COLUMNS


def documented_column_names() -> list[str]:
    """The contract's documented columns followed by the disease-feature slots."""
    return [c.name for c in _contract()] + [f"disease_{k}" for k in range(DISEASE_SLOTS)]


def note_derived_documented_columns() -> frozenset[str]:
    """Documented columns computed from note metadata (left unrevealed in thinned episodes)."""
    return frozenset(c.name for c in _contract() if c.group == "note_cadence") | {"cross_modal_burst_7d"}


def documented_column_specs() -> dict[str, dict[str, Any]]:
    """``causal_programs.binding`` descriptions of the documented columns (contract types)."""
    out = {c.name: {"type": c.type, "heavy_tailed": bool(c.heavy_tailed)} for c in _contract()}
    for k in range(DISEASE_SLOTS):
        out[f"disease_{k}"] = {"type": "binary", "heavy_tailed": False}
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_key(text: str) -> int:
    """A 64-bit key of a text (BLAKE2b): equal texts, equal keys."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


#: Structured modalities of a record row, as the temporal encoder reads them.
STRUCTURED_KEYS = ("labs", "vitals", "pros", "encounters")


def _check_event_keys(obj: Any, where: str) -> None:
    """Refuse structured events with a latent-truth key at any depth."""
    if isinstance(obj, dict):
        bad = [k for k in obj if str(k).lower().startswith(FORBIDDEN_PREFIXES)]
        if bad:
            raise ValueError(f"{where}: latent-truth event fields {bad[:5]} may not enter the rich cache")
        for v in obj.values():
            _check_event_keys(v, where)
    elif isinstance(obj, list):
        for v in obj:
            _check_event_keys(v, where)


def structured_row_bytes(row: Mapping[str, Any], where: str) -> bytes:
    """One patient's structured events as canonical JSON (checked for latent-truth fields)."""
    events = {k: list(row.get(k) or ()) for k in STRUCTURED_KEYS}
    _check_event_keys(events, where)
    return json.dumps(events, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _cohort_split(cohort: str, monitor_fraction: float, monitor_cohorts: Sequence[str] | None) -> str:
    if monitor_cohorts is not None:
        return MONITOR_SPLIT if cohort in set(monitor_cohorts) else TRAIN_SPLIT
    u = int(hashlib.sha256(f"rich_cache_split:{cohort}".encode()).hexdigest()[:8], 16) / float(1 << 32)
    return MONITOR_SPLIT if u < float(monitor_fraction) else TRAIN_SPLIT


def _read_parts(directory: Path, columns: Sequence[str] | None = None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parts = sorted(directory.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no part-*.parquet files in {directory}")
    return pa.concat_tables([pq.read_table(p, columns=columns) for p in parts])


def _corpus_cohorts(corpus: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    cohorts = list(manifest.get("cohorts") or [])
    if not cohorts:
        raise ValueError(f"{corpus}/manifest.json lists no cohorts")
    qids = [c["cohort"] for c in cohorts]
    if any(not isinstance(q, str) or Path(q).name != q or q in ("", ".", "..") for q in qids):
        raise ValueError("Expected a simple cohort name")
    if len(set(qids)) != len(qids):
        raise ValueError("Duplicate cohort")
    return manifest, cohorts


def _check_columns(names: Sequence[str], where: str) -> None:
    bad = [n for n in names if str(n).lower().startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise ValueError(f"{where}: latent-truth columns {bad[:5]} may not enter the rich cache")


def _note_ngram_counts(notes: Sequence[Any]) -> list[Counter]:
    """Each note's clinical 1-2gram counts (``patient_clinical_ngrams`` of that note alone)."""
    return [patient_clinical_ngrams([n]) for n in notes if note_text(n)]


def _split_lexical_vocab(corpus: Path, cohorts: Sequence[str], max_terms: int) -> list[str]:
    """The split's 1-2grams of at least two patients, by decreasing patient count then term."""
    df: Counter = Counter()
    for qid in cohorts:
        tbl = _read_parts(corpus / "cohorts" / qid / "records", ["notes"])
        for start in range(0, tbl.num_rows, 256):
            for row in tbl.slice(start, 256).to_pylist():
                terms: set[str] = set()
                for cnt in _note_ngram_counts(row["notes"] or ()):
                    terms.update(cnt)
                df.update(terms)
    eligible = [t for t, d in df.items() if d >= 2]
    eligible.sort(key=lambda t: (-df[t], t))
    return eligible[: int(max_terms)]


def _presence_skeleton(row: Mapping[str, Any]) -> tuple[list[int], list[float], list[int]]:
    """Structured event days per modality (0 labs, 1 vitals, 2 pros, 3 encounters) and settings."""
    kinds: list[int] = []
    days: list[float] = []
    settings: list[int] = []
    for kind, name in enumerate(("labs", "vitals", "pros", "encounters")):
        for e in row.get(name) or ():
            raw = e.get("day_from_index")
            if raw is None:
                continue
            kinds.append(kind)
            days.append(float(raw))
            settings.append(_SETTING_CODE.get(str(e.get("setting") or ""), 0) if kind == 3 else 0)
    return kinds, days, settings


def _skeleton_row(kinds: np.ndarray, days: np.ndarray, settings: np.ndarray, note_days: Sequence[float]) -> dict:
    out: dict[str, list[dict[str, Any]]] = {"labs": [], "vitals": [], "pros": [], "encounters": []}
    names = ("labs", "vitals", "pros", "encounters")
    for k, d, s in zip(kinds.tolist(), days.tolist(), settings.tolist()):
        ev: dict[str, Any] = {"day_from_index": float(d)}
        if k == 3:
            ev["setting"] = _SETTINGS[int(s)]
        out[names[int(k)]].append(ev)
    out["notes"] = [{"day_from_index": float(d)} for d in note_days]
    return out


@torch.no_grad()
@exclusive_build
def prepare_rich_cache(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    backbone_path: str | Path,
    device: str = "cuda",
    feature_preset: str = DEFAULT_FEATURE_PRESET,
    monitor_fraction: float = 0.10,
    monitor_cohorts: Sequence[str] | None = None,
    batch_patients: int = 64,
    lexical_vocab: int = DEFAULT_LEXICAL_VOCAB,
    vocabulary_file: str | Path | None = None,
    staged_corpus: str | Path | None = None,
    resume: bool = False,
    limit_cohorts: int | None = None,
    log=print,
) -> dict[str, Any]:
    """Build a Stream-C cache of a ``rich_records_v1`` corpus (see the module docstring).

    Cohorts go to the ``monitor`` split with probability ``monitor_fraction`` by a hash of
    their question id (or exactly ``monitor_cohorts``), the rest to ``train``. Refuses a
    non-empty ``output_dir`` unless ``resume`` is set and its manifest, backbone,
    split and feature settings match a previously interrupted build. A staged
    copy supplies the same inputs via a faster local path, verified against
    the source manifest. The cache has no ``manifest.json`` if unit retention is below the preset's ``min_chunk_retention``. Returns the manifest.
    """
    from .multimodal_pfn import EXPLICIT_FEATURE_PRESETS, _load_frozen_backbone

    source = Path(corpus_dir)
    corpus = source if staged_corpus is None else Path(staged_corpus)
    if staged_corpus is not None and (corpus / "manifest.json").read_bytes() != (source / "manifest.json").read_bytes():
        raise ValueError("Staged corpus has a different manifest from its source")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()) and (
        not resume or not (out / "_build.json").is_file() or (out / "manifest.json").exists()
    ):
        raise FileExistsError(f"{out} exists and is not empty. Use --resume only with a partial resumable build.")
    if batch_patients < 1 or lexical_vocab < 0 or not (0 <= monitor_fraction <= 1):
        raise ValueError("Invalid batch size, vocabulary size or monitor fraction")
    cfg = EXPLICIT_FEATURE_PRESETS[feature_preset]
    if cfg.note_chunk_tokens <= 0 or not cfg.use_balanced_sentences:
        raise ValueError(f"feature preset {feature_preset} has no lossless note chunks (note_chunk_tokens = 0)")
    corpus_manifest, cohorts = _corpus_cohorts(corpus)
    if corpus_manifest.get("contract_version") != "record_realism_v1":
        raise ValueError(f"{corpus}: contract_version {corpus_manifest.get('contract_version')!r} is not record_realism_v1")
    if limit_cohorts is not None:
        cohorts = cohorts[: int(limit_cohorts)]
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    # Match encode_cohort_notes_and_numbers. Output arrays are always FP16.
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    encoding = {"device_type": dev.type, "precision": "bfloat16" if bf16 else "float32"}
    t0 = time.monotonic()
    backbone_dir = Path(backbone_path)
    encoder_hash = backbone_sha256(backbone_dir) if backbone_dir.is_dir() else None
    source_hash = _sha256_bytes((corpus / "manifest.json").read_bytes())
    if resume or staged_corpus is not None:
        for c in cohorts:
            for kind in ("records", "documented"):
                verify_shards(corpus, c["cohort"], corpus_manifest, kind)
    if resume:
        if encoder_hash is None or not (backbone_dir / "model.safetensors").is_file():
            raise ValueError("Resumable builds require a local encoder with model.safetensors")
        recipe = dict(format=RICH_CACHE_FORMAT, resume_version=2, encoder=encoder_hash, encoding=encoding,
                      corpus=source_hash, feature_preset=feature_preset, features=asdict(cfg),
                      monitor_fraction=monitor_fraction, monitor_cohorts=sorted(monitor_cohorts or []),
                      monitor_explicit=monitor_cohorts is not None, limit_cohorts=limit_cohorts,
                      batch_patients=batch_patients, lexical_vocab=lexical_vocab,
                      vocabulary_sha256=_sha256_bytes(Path(vocabulary_file).read_bytes()) if vocabulary_file else None)
        record = out / "_build.json"
        if record.exists():
            if json.loads(record.read_text()) != json.loads(json.dumps(recipe)):
                raise ValueError("Cannot resume with a different corpus, encoder, device, precision, split, feature configuration or recipe version")
        else:
            atomic_json(record, recipe)
    backbone, tokenizer = _load_frozen_backbone(backbone_path, dev)
    hidden = int(backbone.config.hidden_size)
    doc_cols = documented_column_names()
    contract_names = [c.name for c in _contract()]

    by_split: dict[str, list[dict[str, Any]]] = {TRAIN_SPLIT: [], MONITOR_SPLIT: []}
    for c in cohorts:
        by_split[_cohort_split(str(c["cohort"]), monitor_fraction, monitor_cohorts)].append(c)

    split_info: dict[str, Any] = {}
    cohort_records: list[dict[str, Any]] = []
    for split, members in by_split.items():
        if not members:
            continue
        sp = out / split
        sp.mkdir(parents=True, exist_ok=True)
        if resume and (sp / "_completed.json").is_file():
            done = json.loads((sp / "_completed.json").read_text())
            verify_completed_split(sp, done)
            if [r["cohort"] for r in done["cohorts"]] != [c["cohort"] for c in members]:
                raise ValueError(f"Completed split {split} lists the wrong cohorts")
            cohort_records.extend(done["cohorts"])
            split_info[split] = done["summary"]
            continue
        member_ids = [str(c["cohort"]) for c in members]
        if vocabulary_file is None:
            vocab = _split_lexical_vocab(corpus, member_ids, lexical_vocab)
        else:
            from .rich_cache_vocab import load_vocabulary

            vocab = load_vocabulary(vocabulary_file, split, corpus, member_ids, lexical_vocab)
        term_id = {t: i for i, t in enumerate(vocab)}
        (sp / "lexical_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
        with ExitStack() as resources:
            journal = resources.enter_context(CohortJournal(sp, members)) if resume else None

            def writer(*args):
                if journal:
                    return journal.writer(*args)
                stream = _ArrayWriter(*args)
                resources.callback(stream.close)
                return stream
            w = {
                "sent_embs": writer(sp / "sent_embs.fp16.npy", np.float16, hidden),
                "sent_note_local": writer(sp / "sent_note_local.int16.npy", np.int16),
                "sent_key": writer(sp / "sent_text_key.uint64.npy", np.uint64),
                "note_embs": writer(sp / "note_embs.fp16.npy", np.float16, hidden),
                "note_days": writer(sp / "note_days.fp32.npy", np.float32),
                "note_parts": writer(sp / "note_timeline_parts.int32.npy", np.int32, 3),
                "num_embs": writer(sp / "num_embs.fp16.npy", np.float16, hidden),
                "num_vals": writer(sp / "num_vals.fp32.npy", np.float32),
                "num_pos": writer(sp / "num_pos.fp16.npy", np.float16),
                "num_note_local": writer(sp / "num_note_local.int16.npy", np.int16),
                "num_key": writer(sp / "num_anchor_key.uint64.npy", np.uint64),
                "lex_indices": writer(sp / "lex_note_indices.int32.npy", np.int32),
                "lex_counts": writer(sp / "lex_note_counts.uint16.npy", np.uint16),
                "xm_kind": writer(sp / "xm_kind.int8.npy", np.int8),
                "xm_day": writer(sp / "xm_day.fp32.npy", np.float32),
                "xm_setting": writer(sp / "xm_setting.int8.npy", np.int8),
                "struct": writer(sp / "struct_rows.uint8.npy", np.uint8),
            }
            sent_off, note_off, num_off, lex_ptr, xm_off, struct_off = (array("q", [0]) for _ in range(6))
            x_struct, x_presence, documented, unit_counts, gaps, cohort_index = [], [], [], [], [], []
            patient_ids: list[str] = []
            lists = dict(sent_off=sent_off, note_off=note_off, num_off=num_off, lex_ptr=lex_ptr,
                         xm_off=xm_off, struct_off=struct_off, x_struct=x_struct, x_presence=x_presence,
                         unit_counts=unit_counts, gaps=gaps, cohort_index=cohort_index, patient_ids=patient_ids)
            if journal:
                journal.restore(cohort_records, lists, documented)
                log(f"[rich_cache] {split}: restored {journal.done}/{len(members)} cohorts")
            for c in members[journal.done if journal else 0:]:
                starts = {key: len(values) for key, values in lists.items()}
                qid = str(c["cohort"])
                cdir = corpus / "cohorts" / qid
                rec = _read_parts(cdir / "records")
                _check_columns(rec.column_names, f"{qid} records")
                doc = _read_parts(cdir / "documented").to_pandas()
                _check_columns(list(doc.columns), f"{qid} documented")
                missing = sorted(set(contract_names) - set(doc.columns))
                if missing:
                    raise ValueError(f"{qid}: documented table lacks contract columns {missing[:5]}")
                features = list(c.get("disease_features") or [])[:DISEASE_SLOTS]
                doc = doc.set_index("patient_id")
                pids = rec.column("patient_id").to_pylist()
                if len(set(pids)) != len(pids) or not doc.index.is_unique:
                    raise ValueError(f"{qid}: duplicate patient id")
                if set(pids) != set(doc.index.tolist()):
                    raise ValueError(f"{qid}: records and documented table list different patients")
                doc_mat = np.full((len(pids), len(doc_cols)), np.nan, dtype=np.float64)
                doc_mat[:, : len(contract_names)] = doc.loc[pids, contract_names].to_numpy(dtype=np.float64)
                for k, name in enumerate(features):
                    doc_mat[:, len(contract_names) + k] = doc.loc[pids, name].to_numpy(dtype=np.float64)
                c_idx = len(cohort_records)
                cohort_records.append({
                    "cohort": qid, "cancer": str(c.get("cancer") or ""), "split": split,
                    "patients": len(pids), "disease_features": features,
                })
                for start in range(0, len(pids), int(batch_patients)):
                    rows = rec.slice(start, int(batch_patients)).to_pylist()
                    counts_out: list[tuple[int, int]] = []
                    chunk_texts: list[str] = []
                    _, _, nb, ns = encode_cohort_notes_and_numbers(
                        rows, backbone, tokenizer, dev,
                        need_sent=False, need_latest_sent=False, need_num=True, need_note_stream=True,
                        balanced_sentences=True, max_sentences=cfg.max_sentences, batch_size=cfg.sent_batch_size,
                        max_length=cfg.sent_max_length, note_chunk_tokens=cfg.note_chunk_tokens,
                        need_chunk_stream=True, need_note_types=True, unit_counts_out=counts_out,
                        chunk_texts_out=chunk_texts,
                    )
                    n_base = np.zeros(len(rows) + 1, dtype=np.int64)
                    n_base[1:] = np.cumsum(ns.note_lengths)
                    c_gn = ns.chunk_note_idx.numpy()
                    c_embs = ns.chunk_embs.to("cpu", torch.float16).numpy()
                    if len(chunk_texts) != len(c_gn):
                        raise RuntimeError(f"{qid}: {len(chunk_texts)} unit texts for {len(c_gn)} units")
                    c_keys = np.fromiter((text_key(t) for t in chunk_texts), dtype=np.uint64, count=len(chunk_texts))
                    n_embs = ns.note_embs.to("cpu", torch.float32).numpy().astype(np.float16)
                    types = ns.note_type_ids.numpy()
                    if len(nb.flat_emb_idx):
                        m_pid = nb.patient_ids.cpu().numpy()
                        m_nidx = nb.note_idx.cpu().numpy()
                        order = np.argsort(n_base[m_pid] + m_nidx, kind="stable")
                        m_pid, m_nidx = m_pid[order], m_nidx[order]
                        order_t = torch.from_numpy(order).to(nb.flat_emb_idx.device)
                        m_emb = nb.unique_embs[nb.flat_emb_idx[order_t]].to("cpu", torch.float16).numpy()
                        m_val = nb.values.cpu().numpy()[order]
                        m_pos = nb.note_pos.cpu().numpy()[order]
                        if len(nb.unique_templates) != len(nb.unique_embs):
                            raise RuntimeError(f"{qid}: numeric anchors without their templates")
                        anchor_key = np.fromiter((text_key(t) for t in nb.unique_templates), dtype=np.uint64,
                                                 count=len(nb.unique_templates))
                        m_key = anchor_key[nb.flat_emb_idx.cpu().numpy()[order]]
                    else:
                        m_pid = m_nidx = np.empty(0, dtype=np.int64)
                        m_emb = np.empty((0, hidden), dtype=np.float16)
                        m_val = m_pos = np.empty(0, dtype=np.float32)
                        m_key = np.empty(0, dtype=np.uint64)
                    c_lo = np.searchsorted(c_gn, n_base, side="left")
                    m_lo = np.searchsorted(m_pid, np.arange(len(rows) + 1), side="left")
                    for i, row in enumerate(rows):
                        a, b = int(n_base[i]), int(n_base[i + 1])
                        valid = [n for n in (row.get("notes") or ()) if note_text(n)]
                        if len(valid) != b - a:
                            raise RuntimeError(f"{qid}/{row['patient_id']}: note count mismatch")
                        ca, cb = int(c_lo[i]), int(c_lo[i + 1])
                        w["sent_embs"].append(c_embs[ca:cb])
                        w["sent_note_local"].append(c_gn[ca:cb] - a)
                        w["sent_key"].append(c_keys[ca:cb])
                        sent_off.append(sent_off[-1] + (cb - ca))
                        w["note_embs"].append(n_embs[a:b])
                        days = list(ns.note_days[i])
                        w["note_days"].append(np.asarray(days, dtype=np.float32))
                        w["note_parts"].append(np.asarray(
                            [[int(types[a + j]), note_words(valid[j]), round(days[j])] for j in range(b - a)],
                            dtype=np.int32,
                        ).reshape(-1, 3))
                        note_off.append(note_off[-1] + (b - a))
                        ma, mb = int(m_lo[i]), int(m_lo[i + 1])
                        w["num_embs"].append(m_emb[ma:mb])
                        w["num_vals"].append(m_val[ma:mb])
                        w["num_pos"].append(m_pos[ma:mb])
                        w["num_note_local"].append(m_nidx[ma:mb])
                        w["num_key"].append(m_key[ma:mb])
                        num_off.append(num_off[-1] + (mb - ma))
                        for cnt in _note_ngram_counts(valid):
                            ids = sorted(term_id[t] for t in cnt if t in term_id)
                            vocab_terms = [vocab[j] for j in ids]
                            w["lex_indices"].append(np.asarray(ids, dtype=np.int32))
                            w["lex_counts"].append(np.minimum(np.asarray([cnt[t] for t in vocab_terms], dtype=np.int64), 65535))
                            lex_ptr.append(lex_ptr[-1] + len(ids))
                        kinds, xdays, settings = _presence_skeleton(row)
                        w["xm_kind"].append(kinds)
                        w["xm_day"].append(xdays)
                        w["xm_setting"].append(settings)
                        xm_off.append(xm_off[-1] + len(kinds))
                        blob = structured_row_bytes(row, f"{qid}/{row['patient_id']}")
                        w["struct"].append(np.frombuffer(blob, dtype=np.uint8))
                        struct_off.append(struct_off[-1] + len(blob))
                        x_struct.append(np.asarray(patient_summary_vector(row), dtype=np.float32))
                        x_presence.append(np.asarray(patient_presence_vector(row), dtype=np.float32))
                        gaps.append(float(-max(days)) if days else float("nan"))
                        patient_ids.append(f"{qid}:{row['patient_id']}")
                        cohort_index.append(c_idx)
                    documented.append(doc_mat[start : start + len(rows)])
                    unit_counts.extend(counts_out)
                if journal:
                    journal.checkpoint(w, cohort_records[-1], lists, starts, doc_mat)
                log(f"[rich_cache] {split}: {qid} ({len(pids)} patients, {time.monotonic() - t0:.0f}s)")
            for wr in w.values():
                wr.finalize()
        np.save(sp / "sent_offsets.int64.npy", np.asarray(sent_off, dtype=np.int64))
        np.save(sp / "note_offsets.int64.npy", np.asarray(note_off, dtype=np.int64))
        np.save(sp / "num_offsets.int64.npy", np.asarray(num_off, dtype=np.int64))
        np.save(sp / "lex_note_indptr.int64.npy", np.asarray(lex_ptr, dtype=np.int64))
        np.save(sp / "xm_offsets.int64.npy", np.asarray(xm_off, dtype=np.int64))
        np.save(sp / "struct_row_offsets.int64.npy", np.asarray(struct_off, dtype=np.int64))
        np.save(sp / "x_struct.fp32.npy", np.stack(x_struct, dtype=np.float32))
        np.save(sp / "x_presence.fp32.npy", np.stack(x_presence, dtype=np.float32))
        np.save(sp / "documented.fp64.npy", np.concatenate(documented, axis=0))
        uc = np.asarray(unit_counts, dtype=np.int32).reshape(-1, 2)
        np.save(sp / "unit_counts.int32.npy", uc)
        np.save(sp / "last_note_gap.fp32.npy", np.asarray(gaps, dtype=np.float32))
        np.save(sp / "cohort_index.int32.npy", np.asarray(cohort_index, dtype=np.int32))
        (sp / "patient_ids.json").write_text(json.dumps(patient_ids), encoding="utf-8")
        summary = chunk_retention_summary(uc)
        gap_arr = np.asarray([g for g in gaps if math.isfinite(g)], dtype=np.float64)
        split_info[split] = {
            "patients": len(patient_ids),
            "cohorts": len(members),
            "notes": int(note_off[-1]),
            "units": int(sent_off[-1]),
            "numeric_mentions": int(num_off[-1]),
            "lexical_vocab": len(vocab),
            "retention": summary,
            "last_note_gap_days": {
                q: float(np.quantile(gap_arr, p)) if len(gap_arr) else 0.0
                for q, p in (("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9))
            },
        }
        log(f"[rich_cache] {split}: retention p10 {summary['p10']:.4f}, median {summary['median']:.4f}, "
            f"min {summary['min']:.4f}; units per patient p50 {summary['units_p50']:.0f}, p90 {summary['units_p90']:.0f}")
        try:
            check_chunk_retention(uc, cfg.min_chunk_retention, where=f"rich cache split {split}")
        except ValueError:
            (out / "retention_failed.json").write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")
            raise

        if journal:
            atomic_json(sp / "_completed.json", {
                "cohorts": cohort_records[-len(members):], "summary": split_info[split],
                "files": split_checksums(sp),
            })
    manifest = {
        "format": RICH_CACHE_FORMAT,
        "corpus_dir": str(source),
        "corpus_manifest_sha256": source_hash,
        "corpus_code_sha256": corpus_manifest.get("code_sha256"),
        "contract_version": corpus_manifest.get("contract_version"),
        "feature_preset": feature_preset,
        "feature_cfg": asdict(cfg),
        "note_type_vocab": NOTE_TYPE_VOCAB,
        "note_types": list(NOTE_TYPES),
        "backbone_path": str(backbone_dir),
        "backbone_sha256": encoder_hash,
        "encoding": encoding,
        "hidden_size": hidden,
        "note_chunk_tokens": int(cfg.note_chunk_tokens),
        "max_sentences_per_patient": int(cfg.max_sentences),
        "min_chunk_retention": float(cfg.min_chunk_retention),
        "documented_columns": doc_cols,
        "disease_slots": DISEASE_SLOTS,
        "monitor_fraction": float(monitor_fraction),
        "monitor_cohorts": None if monitor_cohorts is None else sorted(monitor_cohorts),
        "lexical_vocab_cap": int(lexical_vocab),
        "cohorts": cohort_records,
        "splits": split_info,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    atomic_json(out / "manifest.json", manifest)
    return manifest


def load_rich_manifest(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (a cache that failed its retention check has none)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != RICH_CACHE_FORMAT:
        raise ValueError(
            f"{path}: format {manifest.get('format')!r} is not {RICH_CACHE_FORMAT}; rebuild the cache with "
            f"`python -m oci.longitudinal.rich_cache prepare --corpus CORPUS --output-dir NEW_DIR` (v2 adds "
            "the unit and numeric-anchor keys and the structured event rows)"
        )
    return manifest


def rich_cache_last_note_gaps(cache_dir: str | Path, split: str = TRAIN_SPLIT) -> np.ndarray:
    """The last-note-to-index gaps (days, finite, at least 0) of a cache split's patients."""
    load_rich_manifest(cache_dir)
    gaps = np.load(Path(cache_dir) / split / "last_note_gap.fp32.npy").astype(np.float64)
    gaps = gaps[np.isfinite(gaps)]
    if not len(gaps):
        raise ValueError(f"{cache_dir}/{split} has no dated notes to draw note-day gaps from")
    return np.maximum(gaps, 0.0)


def check_rich_cache_compatible(manifest: Mapping[str, Any], feature_cfg, backbone_path: str | Path | None = None) -> None:
    """Refuse a cache built with other note units, cap, or backbone than the run's."""
    problems = []
    if int(manifest.get("note_chunk_tokens") or 0) != int(feature_cfg.note_chunk_tokens):
        problems.append(f"note_chunk_tokens {manifest.get('note_chunk_tokens')} != {feature_cfg.note_chunk_tokens}")
    if int(manifest.get("max_sentences_per_patient") or 0) < int(feature_cfg.max_sentences):
        problems.append(
            f"max_sentences {manifest.get('max_sentences_per_patient')} < {feature_cfg.max_sentences}"
        )
    if float(feature_cfg.min_chunk_retention) > float(manifest.get("min_chunk_retention") or 0.0):
        for split, info in (manifest.get("splits") or {}).items():
            p10 = float((info.get("retention") or {}).get("p10", 0.0))
            if p10 < float(feature_cfg.min_chunk_retention):
                problems.append(f"split {split} retention {p10:.4f} < {feature_cfg.min_chunk_retention}")
    if backbone_path is not None and manifest.get("backbone_sha256"):
        bdir = Path(backbone_path)
        if bdir.is_dir() and backbone_sha256(bdir) != manifest["backbone_sha256"]:
            problems.append("backbone files differ from the cache's")
    if problems:
        raise ValueError("rich cache does not fit this run: " + "; ".join(problems))


# --------------------------------------------------------------------------
# TF-IDF from cached term counts
# --------------------------------------------------------------------------


def tfidf_from_term_counts(
    ctx: tuple[np.ndarray, np.ndarray, np.ndarray],
    q: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_ctx: int,
    n_q: int,
    alpha_rank: np.ndarray,
    device: torch.device,
    *,
    max_cols: int = 192,
    max_corr: float = 0.60,
    cand_vocab: int = 1500,
    min_df_frac: float = 0.02,
    max_df_frac: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``note_numbers.extract_dedup_tfidf_features`` on cached ``(patient, term, count)`` triples.

    Each patient's ``(patient, term)`` pairs are unique; ``alpha_rank`` orders terms as their
    strings do (the tie-break of the live featurizer).
    """
    if max_cols <= 0 or n_ctx < 2:
        return (torch.empty((n_ctx, 0), device=device), torch.empty((n_q, 0), device=device))
    v = len(alpha_rank)
    _, c_term, c_cnt = ctx
    df = np.bincount(c_term, minlength=v).astype(np.int64)
    tf_tot = np.bincount(c_term, weights=c_cnt.astype(np.float64), minlength=v)
    lo_df = max(2, math.ceil(min_df_frac * n_ctx))
    hi_df = max(lo_df, math.floor(max_df_frac * n_ctx))
    elig = np.flatnonzero((df >= lo_df) & (df <= hi_df))
    if not len(elig):
        return (torch.zeros((n_ctx, max_cols), device=device), torch.zeros((n_q, max_cols), device=device))
    order = np.lexsort((alpha_rank[elig], -tf_tot[elig]))
    vocab_ids = elig[order][: max(int(cand_vocab), int(max_cols))]
    col_of = np.full(v, -1, dtype=np.int64)
    col_of[vocab_ids] = np.arange(len(vocab_ids))
    idf = (np.log((1.0 + n_ctx) / (1.0 + df[vocab_ids].astype(np.float64))) + 1.0).astype(np.float32)

    def _featurize(trip, n_rows):
        pid, term, cnt = trip
        mat = np.zeros((n_rows, len(vocab_ids)), dtype=np.float32)
        if len(term):
            col = col_of[term]
            keep = (col >= 0) & (cnt > 0)
            vals = (1.0 + np.log(cnt[keep].astype(np.float64))).astype(np.float32) * idf[col[keep]]
            mat[pid[keep], col[keep]] = vals
        return F.normalize(torch.from_numpy(mat).to(device), p=2, dim=-1)

    tf_c = _featurize(ctx, n_ctx)
    tf_q = _featurize(q, n_q)
    kept = dedup_correlated_columns(tf_c, max_cols=max_cols, max_corr=max_corr)
    if len(kept) == 0:
        return (torch.zeros((n_ctx, max_cols), device=device), torch.zeros((n_q, max_cols), device=device))
    out_c, out_q = tf_c[:, kept], tf_q[:, kept]
    if out_c.shape[1] < max_cols:
        out_c = F.pad(out_c, (0, max_cols - out_c.shape[1]))
        out_q = F.pad(out_q, (0, max_cols - out_q.shape[1]))
    return out_c, out_q


# --------------------------------------------------------------------------
# Episode store
# --------------------------------------------------------------------------


def _ragged(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The concatenated index ranges ``[starts[i], ends[i])`` and their lengths."""
    starts = np.asarray(starts, dtype=np.int64)
    lens = np.asarray(ends, dtype=np.int64) - starts
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), lens
    offs = np.cumsum(lens) - lens
    return np.arange(total, dtype=np.int64) - np.repeat(offs - starts, lens), lens


def _event_times(days: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """``note_numbers.days_to_event_times`` for consecutive patients' note days at once."""
    day = np.minimum(np.asarray(days, dtype=np.float64), 0.0)
    first = np.zeros(len(day), dtype=bool)
    starts = np.cumsum(lengths) - lengths
    first[starts[lengths > 0]] = True
    prev = np.concatenate([[0.0], day[:-1]])
    elapsed = np.where(first, 0.0, np.maximum(0.0, day - prev))
    return np.stack([np.log1p(-day), np.log1p(elapsed), first.astype(np.float64)], axis=1).astype(np.float32)


def draw_kept_notes(note_lengths: Sequence[int], keep_probs: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Retained local note indices per patient (the MMAI v23 store's thinning rule)."""
    kept_all: list[list[int]] = []
    for p_i, n_len in enumerate(note_lengths):
        kp = float(np.clip(keep_probs[p_i], 0.15, 1.0))
        kept_local: list[int] = []
        if n_len > 0:
            mask = rng.random(n_len) < kp
            if not mask.any() and (kp > 0.25 or rng.random() < 0.85):
                mask[-1] = True
            kept_local = np.flatnonzero(mask).tolist()
        kept_all.append(kept_local)
    return kept_all


def _standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x, dtype=np.float32)
    mu = float(x[fin].mean())
    sd = float(x[fin].std())
    out = np.where(fin, (x - mu) / (sd if sd > 1e-8 else 1.0), 0.0)
    return out.astype(np.float32)


_RMST_KEYS = ("horizon_days", "rmst", "ite_sd_days")


def _mask_documented(table: np.ndarray, n_ctx: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Mask usable measurements and return context-supported hint indices."""
    def variation(ctx):
        finite = np.isfinite(ctx)
        counts = finite.sum(axis=0)
        observed = np.where(finite, ctx, 0.).astype(np.float64)
        mean = observed.sum(axis=0) / np.maximum(counts, 1)
        variance = np.where(finite, (observed - mean) ** 2, 0.).sum(axis=0) / np.maximum(counts, 1)
        return (variance > 1e-16) | ((counts > 0) & (counts < n_ctx))

    supported = variation(table[:n_ctx])
    if table.shape[1] and rng.random() < 0.5:
        miss_p = rng.uniform(0.0, 0.30, size=table.shape[1]).astype(np.float32)
        table = table.copy()
        # A random mask must never be the only signal for a constant feed.
        table[(rng.random(table.shape) < miss_p) & supported] = np.nan
        supported &= variation(table[:n_ctx])
    return table, np.flatnonzero(supported)


class RichRecordsEpisodeStore:
    """Memory-mapped Stream-C cache split (:func:`prepare_rich_cache`) and its episode sampler."""

    def __init__(self, cache_dir: str | Path, split: str = TRAIN_SPLIT):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.manifest = load_rich_manifest(self.cache_dir)
        sp = self.cache_dir / split
        if not sp.is_dir() or split not in (self.manifest.get("splits") or {}):
            raise FileNotFoundError(f"split {split!r} not found in {self.cache_dir}")

        def mm(name):
            return np.load(sp / name, mmap_mode="r")

        self.sent_embs = mm("sent_embs.fp16.npy")
        self.sent_note_local = mm("sent_note_local.int16.npy")
        self.sent_text_key = mm("sent_text_key.uint64.npy")
        self.sent_offsets = np.load(sp / "sent_offsets.int64.npy")
        self.note_embs = mm("note_embs.fp16.npy")
        self.note_days = mm("note_days.fp32.npy")
        self.note_parts = mm("note_timeline_parts.int32.npy")
        self.note_offsets = np.load(sp / "note_offsets.int64.npy")
        self.num_embs = mm("num_embs.fp16.npy")
        self.num_vals = mm("num_vals.fp32.npy")
        self.num_pos = mm("num_pos.fp16.npy")
        self.num_note_local = mm("num_note_local.int16.npy")
        self.num_anchor_key = mm("num_anchor_key.uint64.npy")
        self.num_offsets = np.load(sp / "num_offsets.int64.npy")
        self.lex_indptr = np.load(sp / "lex_note_indptr.int64.npy")
        self.lex_indices = mm("lex_note_indices.int32.npy")
        self.lex_counts = mm("lex_note_counts.uint16.npy")
        self.xm_offsets = np.load(sp / "xm_offsets.int64.npy")
        self.xm_kind = mm("xm_kind.int8.npy")
        self.xm_day = mm("xm_day.fp32.npy")
        self.xm_setting = mm("xm_setting.int8.npy")
        self.struct_rows = mm("struct_rows.uint8.npy")
        self.struct_offsets = np.load(sp / "struct_row_offsets.int64.npy")
        self.x_struct = np.load(sp / "x_struct.fp32.npy")
        self.x_presence = np.load(sp / "x_presence.fp32.npy")
        self.documented = np.load(sp / "documented.fp64.npy")
        self.unit_counts = np.load(sp / "unit_counts.int32.npy")
        self.cohort_index = np.load(sp / "cohort_index.int32.npy")
        self.patient_ids: list[str] = json.loads((sp / "patient_ids.json").read_text(encoding="utf-8"))
        vocab = json.loads((sp / "lexical_vocab.json").read_text(encoding="utf-8"))
        self.lexical_vocab: list[str] = vocab
        rank = np.empty(len(vocab), dtype=np.int64)
        rank[np.argsort(np.asarray(vocab, dtype=object), kind="stable")] = np.arange(len(vocab))
        self.alpha_rank = rank
        self.documented_columns: list[str] = list(self.manifest["documented_columns"])
        self.n_contract = len(self.documented_columns) - int(self.manifest.get("disease_slots", DISEASE_SLOTS))
        self.num_patients = len(self.patient_ids)
        self.note_chunk_tokens = int(self.manifest.get("note_chunk_tokens") or 0)
        self.cohorts = list(self.manifest["cohorts"])
        n_lengths = np.diff(self.note_offsets)
        self.note_lengths = n_lengths.astype(np.int64)
        if not (len(self.sent_note_local) == int(self.sent_offsets[-1]) == len(self.sent_text_key)
                and len(self.num_anchor_key) == int(self.num_offsets[-1])
                and self.note_parts.shape == (int(self.note_offsets[-1]), 3)
                and len(self.lex_indptr) == int(self.note_offsets[-1]) + 1
                and len(self.struct_offsets) == self.num_patients + 1
                and len(self.struct_rows) == int(self.struct_offsets[-1])
                and len(self.x_struct) == self.num_patients == len(self.documented)):
            raise ValueError(f"{sp}: cache arrays disagree in length")
        self.cohort_to_indices: dict[int, np.ndarray] = {
            int(c): np.flatnonzero(self.cohort_index == c) for c in np.unique(self.cohort_index)
        }
        cancers: dict[str, list[int]] = {}
        for c in self.cohort_to_indices:
            cancers.setdefault(self.cohorts[c]["cancer"], []).append(c)
        self.cancer_to_indices = {
            k: np.concatenate([self.cohort_to_indices[c] for c in v]) for k, v in sorted(cancers.items())
        }
        self.note_derived = note_derived_documented_columns()
        self._note_derived_mask = np.asarray([n in self.note_derived for n in self.documented_columns], dtype=bool)
        self.column_specs = documented_column_specs()
        self._meta_memo: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}

    # -- compact arrays of the selected patients' retained notes (kept: local indices, or None for all) --

    def _selection(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None) -> dict[str, np.ndarray]:
        """Index arrays over every note of the selected patients: which notes are retained and
        their new (compact) indices."""
        sel = np.asarray(sel, dtype=np.int64)
        n_len = self.note_lengths[sel]
        base = np.zeros(len(sel) + 1, dtype=np.int64)
        base[1:] = np.cumsum(n_len)
        tot = int(base[-1])
        if kept is None:
            mask = np.ones(tot, dtype=bool)
        else:
            mask = np.zeros(tot, dtype=bool)
            parts = [np.asarray(k, dtype=np.int64) + base[i] for i, k in enumerate(kept) if len(k)]
            if parts:
                mask[np.concatenate(parts)] = True
        new_idx = np.cumsum(mask) - 1
        new_idx[~mask] = -1
        patient = np.repeat(np.arange(len(sel), dtype=np.int64), n_len)
        local = np.arange(tot, dtype=np.int64) - np.repeat(base[:-1], n_len)
        kept_len = np.bincount(patient[mask], minlength=len(sel)).astype(np.int64)
        kept_base = np.zeros(len(sel) + 1, dtype=np.int64)
        kept_base[1:] = np.cumsum(kept_len)
        return {"sel": sel, "base": base, "mask": mask, "new_idx": new_idx, "patient": patient,
                "global": np.repeat(self.note_offsets[sel], n_len) + local, "kept_len": kept_len,
                "kept_base": kept_base}

    def _rows(self, ix: Mapping[str, np.ndarray], offsets: np.ndarray, note_local) -> dict[str, np.ndarray]:
        """Rows of a per-unit (or per-mention) array that belong to retained notes, with their
        compact note index and patient."""
        rows, lens = _ragged(offsets[ix["sel"]], offsets[ix["sel"] + 1])
        if not len(rows):
            empty = np.empty(0, dtype=np.int64)
            return {"rows": empty, "note": empty, "patient": empty}
        local = np.asarray(note_local[rows], dtype=np.int64)
        new = ix["new_idx"][np.repeat(ix["base"][:-1], lens) + local]
        ok = new >= 0
        return {"rows": rows[ok], "note": new[ok],
                "patient": np.repeat(np.arange(len(ix["sel"]), dtype=np.int64), lens)[ok]}

    def _note_days(self, ix: Mapping[str, np.ndarray], day_shift: np.ndarray | None = None) -> np.ndarray:
        days = np.asarray(self.note_days[ix["global"][ix["mask"]]], dtype=np.float64)
        if day_shift is not None:
            days = days - np.repeat(np.asarray(day_shift, dtype=np.float64), ix["kept_len"])
        return days

    def channel_arrays(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None) -> dict[str, Any]:
        """Retained-note rows of the selected patients, read once: the selection, the text-unit
        and mention rows, and their embeddings (fp16, as stored) and values. ``note_stream``,
        ``sentence_arrays``, and ``mention_arrays`` accept it to share one read."""
        ix = self._selection(sel, kept)
        units = self._rows(ix, self.sent_offsets, self.sent_note_local)
        mentions = self._rows(ix, self.num_offsets, self.num_note_local)
        return {
            "sel": np.asarray(sel, dtype=np.int64), "kept": kept, "ix": ix, "units": units, "mentions": mentions,
            "sent_embs": np.asarray(self.sent_embs[units["rows"]], dtype=np.float16),
            "sent_keys": np.asarray(self.sent_text_key[units["rows"]], dtype=np.uint64),
            "num_embs": np.asarray(self.num_embs[mentions["rows"]], dtype=np.float16),
            "num_vals": np.asarray(self.num_vals[mentions["rows"]], dtype=np.float32),
            "num_keys": np.asarray(self.num_anchor_key[mentions["rows"]], dtype=np.uint64),
        }

    def _arrays(self, sel, kept, arrays: Mapping[str, Any] | None) -> Mapping[str, Any]:
        if arrays is None:
            return self.channel_arrays(sel, kept)
        if not np.array_equal(arrays["sel"], np.asarray(sel, dtype=np.int64)) or arrays["kept"] is not kept:
            raise ValueError("channel arrays were read for other patients or other retained notes")
        return arrays

    def note_stream(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None, device, *,
                    chunk_stream: bool = True, note_types: bool = True,
                    day_shift: np.ndarray | None = None,
                    arrays: Mapping[str, Any] | None = None, host: bool = False) -> NoteNumericStreamData:
        """Note stream of the selected patients' retained notes (times from their days).

        With ``host`` the stream stays in host memory, its mention embeddings in float16 as
        stored (``device`` is ignored); the temporal encoder moves each block of patients to
        its device and converts there, so the values equal those of a device stream.
        """
        dev = torch.device("cpu") if host else torch.device(device)
        a = self._arrays(sel, kept, arrays)
        ix = a["ix"]
        g = ix["global"][ix["mask"]]
        days = self._note_days(ix, day_shift)
        split_at = ix["kept_base"][1:-1]
        mention_ctx = torch.from_numpy(a["num_embs"])
        out = NoteNumericStreamData(
            note_embs=torch.from_numpy(np.asarray(self.note_embs[g], dtype=np.float32)).to(dev),
            note_times=torch.from_numpy(_event_times(days, ix["kept_len"])).to(dev),
            note_days=[a.tolist() for a in np.split(days, split_at)],
            note_lengths=ix["kept_len"].tolist(),
            # fp16 to the device, then fp32 there (exact); a host stream keeps fp16
            mention_ctx=mention_ctx if host else mention_ctx.to(dev).float(),
            mention_vals=torch.from_numpy(a["num_vals"]).to(dev),
            mention_note_idx=torch.from_numpy(a["mentions"]["note"].copy()),
        )
        if chunk_stream:
            out.chunk_embs = torch.from_numpy(a["sent_embs"]).to(dev)
            out.chunk_note_idx = torch.from_numpy(a["units"]["note"].copy())
        if note_types:
            out.note_type_ids = torch.from_numpy(np.asarray(self.note_parts[g, 0], dtype=np.int64))
        return out

    def sentence_arrays(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None, *,
                        arrays: Mapping[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compact ``(sent_embs, sent_offsets)`` of the selected patients' retained notes."""
        a = self._arrays(sel, kept, arrays)
        n = len(a["sel"])
        offsets = np.zeros(n + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(a["units"]["patient"], minlength=n))
        return a["sent_embs"], offsets

    def mention_arrays(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None, *,
                       arrays: Mapping[str, Any] | None = None):
        """Compact ``(num_embs, num_vals, num_pos, num_offsets)`` of the retained notes, each
        mention's note position recomputed over the retained notes (``rank / (n - 1)``)."""
        a = self._arrays(sel, kept, arrays)
        ix, m = a["ix"], a["mentions"]
        n = len(a["sel"])
        n_kept = ix["kept_len"][m["patient"]]
        rank = (m["note"] - ix["kept_base"][:-1][m["patient"]]).astype(np.float64)
        pos = np.where(n_kept > 1, rank / np.maximum(n_kept - 1, 1).astype(np.float64), 1.0).astype(np.float16)
        offsets = np.zeros(n + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(np.bincount(m["patient"], minlength=n))
        return a["num_embs"], a["num_vals"], pos, offsets

    def term_counts(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(patient, term, count)`` triples summed over each patient's retained notes, ordered
        by patient then term."""
        ix = self._selection(sel, kept)
        g = ix["global"][ix["mask"]]
        rows, lens = _ragged(self.lex_indptr[g], self.lex_indptr[g + 1])
        if not len(rows):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        v = max(1, len(self.lexical_vocab))
        pid = np.repeat(ix["patient"][ix["mask"]].astype(np.int64), lens)
        key = pid * v + np.asarray(self.lex_indices[rows], dtype=np.int64)
        cnt = np.asarray(self.lex_counts[rows], dtype=np.int64)  # uint16 on disk
        if len(sel) * v < (1 << 47):
            # One in-place sort of (key, count) packed into int64, then sums between key changes.
            packed = (key << 16) | cnt
            packed.sort()
            key, cnt = packed >> 16, packed & 0xFFFF
        else:
            order = np.argsort(key, kind="stable")
            key, cnt = key[order], cnt[order]
        starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
        totals = np.cumsum(cnt)[np.concatenate((starts[1:], [len(cnt)])) - 1]
        uniq = key[starts]
        return uniq // v, uniq % v, np.diff(np.concatenate(([0], totals)))

    def note_meta_rows(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None, *,
                       note_type_vocab: str = NOTE_TYPE_VOCAB, include_cadence: bool = True) -> np.ndarray:
        """Note timeline (rich, or the legacy 16 columns) plus cadence over the retained notes
        (rows of unthinned patients are computed once per store)."""
        from .mmai_v23 import TIMELINE_META_DIM, _timeline_features_from_parts

        sel = np.asarray(sel, dtype=np.int64)
        ix = self._selection(sel, kept)
        g = ix["global"][ix["mask"]]
        parts = np.asarray(self.note_parts[g], dtype=np.int64).reshape(-1, 3)
        days_all = np.asarray(self.note_days[g], dtype=np.float64)
        if kept is None:
            n_mentions = (self.num_offsets[sel + 1] - self.num_offsets[sel]).astype(np.int64)
        else:
            m = self._rows(ix, self.num_offsets, self.num_note_local)
            n_mentions = np.bincount(m["patient"], minlength=len(sel)).astype(np.int64)
        width = (RICH_TIMELINE_DIM if note_type_vocab else TIMELINE_META_DIM) + (NOTE_CADENCE_SIZE if include_cadence else 0)
        memo = None
        if kept is None:
            key = (note_type_vocab, bool(include_cadence))
            if key not in self._meta_memo:
                self._meta_memo[key] = (np.zeros((self.num_patients, width), dtype=np.float32),
                                        np.zeros(self.num_patients, dtype=bool))
            memo = self._meta_memo[key]
        legacy_type = {NOTE_TYPES.index("imaging"): 1, NOTE_TYPES.index("pathology"): 2,
                       NOTE_TYPES.index("molecular"): 3}
        rows = np.empty((len(sel), width), dtype=np.float32)
        for i, p_idx in enumerate(sel.tolist()):
            if memo is not None and memo[1][p_idx]:
                rows[i] = memo[0][p_idx]
                continue
            a, b = int(ix["kept_base"][i]), int(ix["kept_base"][i + 1])
            types, words, days = parts[a:b, 0].tolist(), parts[a:b, 1].tolist(), days_all[a:b].tolist()
            if note_type_vocab:
                tl = rich_timeline_features_from_parts(types, words, days)
            else:
                tl = _timeline_features_from_parts(
                    [legacy_type.get(int(t), 0) if int(t) >= 0 else -1 for t in types], words, days)
            if include_cadence:
                cad = np.asarray(note_cadence_stats(days, numeric_mention_count=int(n_mentions[i])), dtype=np.float32)
                tl = np.concatenate([tl, cad])
            rows[i] = tl
            if memo is not None:
                memo[0][p_idx] = rows[i]
                memo[1][p_idx] = True
        return rows

    def structured_rows(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None) -> tuple[np.ndarray, np.ndarray]:
        """Structured summary (220) and presence (64) vectors; with thinning the note count and
        the 16 cross-modal presence columns are recomputed from the retained notes."""
        xs = self.x_struct[sel].copy()
        xp = self.x_presence[sel].copy()
        if kept is None:
            return xs, xp
        for i, p_idx in enumerate(np.asarray(sel, dtype=np.int64)):
            n0 = int(self.note_offsets[p_idx])
            keep = np.asarray(kept[i], dtype=np.int64)
            days = [float(x) for x in np.asarray(self.note_days[n0 + keep], dtype=np.float64)]
            xs[i, -1] = math.log1p(len(keep))
            a, b = int(self.xm_offsets[p_idx]), int(self.xm_offsets[p_idx + 1])
            row = _skeleton_row(np.asarray(self.xm_kind[a:b]), np.asarray(self.xm_day[a:b]),
                                np.asarray(self.xm_setting[a:b]), days)
            xp[i, -CROSS_MODAL_PRESENCE_SIZE:] = np.asarray(cross_modal_presence_vector(row), dtype=np.float32)
        return xs, xp

    def structured_event_rows(self, sel: np.ndarray, kept: Sequence[Sequence[int]] | None) -> list[dict[str, Any]]:
        """The selected patients' rows as the temporal encoder reads a ``longitudinal`` corpus's
        rows: their structured events and their retained notes' days."""
        out = []
        for i, p_idx in enumerate(np.asarray(sel, dtype=np.int64).tolist()):
            a, b = int(self.struct_offsets[p_idx]), int(self.struct_offsets[p_idx + 1])
            row = json.loads(np.asarray(self.struct_rows[a:b]).tobytes())
            n0, n1 = int(self.note_offsets[p_idx]), int(self.note_offsets[p_idx + 1])
            keep = np.arange(n1 - n0, dtype=np.int64) if kept is None else np.asarray(kept[i], dtype=np.int64)
            row["notes"] = [{"day_from_index": float(d)} for d in np.asarray(self.note_days[n0 + keep], dtype=np.float64)]
            out.append(row)
        return out

    def _captured_table(
        self,
        sel: np.ndarray,
        kept: Sequence[Sequence[int]],
        rows: Sequence[dict],
        columns: Sequence[str],
        *,
        capture=None,
    ) -> np.ndarray:
        """Project the selected columns without consulting the full-chart table."""
        from .captured_documented import captured_documented_row

        table = np.full((len(sel), len(columns)), np.nan, dtype=np.float32)
        for i, (patient, local, row) in enumerate(zip(sel, kept, rows, strict=True)):
            idx = self.note_offsets[patient] + np.asarray(local, dtype=np.int64)
            disabled = [] if capture is None else [
                name for name, rate in capture.feeds.items() if rate[i] <= 0
            ]
            # A partial feed with no observed outpatient visits cannot tell us
            # the true denominator. Never consult the unobserved full record.
            if capture is not None and (
                capture.days[i] < 365 or capture.feeds["encounters"][i] < 1
            ) and not any(
                e["setting"] == "outpatient" and -365 <= e["day_from_index"] < 0
                for e in row["encounters"]
            ):
                disabled.append("outpatient")
            visible = captured_documented_row(row, self.note_parts[idx, 0], unavailable_feeds=disabled)
            table[i] = [visible.get(name, np.nan) for name in columns]
        return table

    # -- patients and their columns --

    @staticmethod
    def episode_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
        """An episode's two generators: patients, note thinning, and observation (``seed``),
        and the library mechanism (``[seed, 4513]``)."""
        return np.random.default_rng(seed), np.random.default_rng([int(seed), _LIBRARY_RNG_TAG])

    def select_patients(self, rng: np.random.Generator, n_ctx: int, n_q: int,
                        within_cohort_prob: float = 0.65) -> tuple[np.ndarray, str]:
        """Choose a feasible scope at the requested size. Balance pooled studies by cohort."""
        n_req = int(n_ctx + n_q)
        if rng.random() < within_cohort_prob:
            if rng.random() < 0.5:
                pools = [(f"cohort:{self.cohorts[c]['cohort']}", ix)
                         for c, ix in sorted(self.cohort_to_indices.items()) if len(ix) >= n_req]
            else:
                pools = [(f"cancer:{k}", ix) for k, ix in sorted(self.cancer_to_indices.items())
                         if len(ix) >= n_req]
            if pools:
                # Smaller pools qualify for fewer log-uniform sizes. Limit their advantage to 4:1.
                weights = 1 / np.sqrt([len(ix) for _, ix in pools])
                weights = np.minimum(weights, 4 * weights.min())
                scope, pool = pools[rng.choice(len(pools), p=weights / weights.sum())]
                return rng.choice(pool, size=n_req, replace=False), scope

        # Equal quotas, redistributing any shortfall among cohorts with capacity.
        # Shuffle before the context/query cut, even when selecting the entire split.
        n_req = min(n_req, self.num_patients)
        pools = list(self.cohort_to_indices.values())
        sizes = np.array([len(ix) for ix in pools])
        quota = np.zeros(len(pools), dtype=int)
        remaining = n_req
        while remaining:
            available = np.flatnonzero(quota < sizes)
            each, extra = divmod(remaining, len(available))
            quota[available] += each
            if extra:
                quota[rng.choice(available, extra, replace=False)] += 1
            np.minimum(quota, sizes, out=quota)
            remaining = n_req - int(quota.sum())
        sel = np.concatenate([rng.choice(pool, count, replace=False)
                              for pool, count in zip(pools, quota, strict=True) if count])
        rng.shuffle(sel)
        return sel, "split"

    def episode_columns(self, sel: np.ndarray, thinned: bool = False) -> np.ndarray:
        """Indices of the documented columns an episode's programs may read: the contract's
        columns, plus the disease-feature slots when every patient is from one cohort, less the
        columns computed from note metadata when the episode's notes are thinned (its notes no
        longer show what those columns count)."""
        one_cohort = len(np.unique(self.cohort_index[sel])) == 1
        idx = np.arange(len(self.documented_columns) if one_cohort else self.n_contract, dtype=np.int64)
        if thinned:
            idx = idx[~self._note_derived_mask[idx]]
        return idx

    @staticmethod
    def thin_mode(rng: np.random.Generator, note_presence_prob: float) -> str:
        """Whether and how an episode's notes are thinned: with probability
        ``note_presence_prob``, MCAR (3/8 of thinned episodes) or the access collider (5/8)."""
        if note_presence_prob <= 0.0:
            return "none"
        u = float(rng.random())
        if u < 0.375 * float(note_presence_prob):
            return "mcar"
        return "access_collider" if u < float(note_presence_prob) else "none"

    @staticmethod
    def _observation_cutoffs(notes_only_prob, longitudinal_prob, longitudinal_documented_prob):
        cumulative = notes_only_prob + longitudinal_prob
        combined = cumulative + longitudinal_documented_prob
        if (not 0 <= notes_only_prob <= 1 or not 0 <= longitudinal_prob <= 1
                or not 0 <= longitudinal_documented_prob <= 1 or combined > 1 + 1e-12):
            raise ValueError("notes_only_prob, longitudinal_prob, and longitudinal_documented_prob "
                             "must be probabilities summing to at most 1")
        return notes_only_prob, cumulative, combined

    @staticmethod
    def _observation_mode(rng, cutoffs):
        u = rng.random()
        if u < cutoffs[0]:
            return "notes_only"
        if u < cutoffs[1]:
            return "longitudinal"
        if u < cutoffs[2]:
            return "longitudinal_documented"
        return "documented"

    @staticmethod
    def _capture_rng(seed, thin, obs_mode, note_presence_prob, capture_prob):
        """Conditional draw gives disjoint marginal probabilities for thinning and capture."""
        if not (0 <= note_presence_prob <= 1 and 0 <= capture_prob <= 1
                and note_presence_prob + capture_prob <= 1 + 1e-12):
            raise ValueError("note_presence_prob and capture_prob must be probabilities summing to at most 1")
        if thin != "none" or obs_mode == "documented" or not capture_prob or note_presence_prob == 1:
            return None
        rng = np.random.default_rng([int(seed), 51729])
        return rng if rng.random() < capture_prob / (1 - note_presence_prob) else None

    def episode_mechanism(self, seed: int, n_ctx: int, n_q: int, *, tabular_sampler=None,
                          record_programs: Sequence[Mapping[str, Any]] = (), record_program_prob: float = 0.0,
                          within_cohort_prob: float = 0.65, note_presence_prob: float = 0.0,
                          capture_prob: float = 0.0, notes_only_prob: float = 0.40,
                          longitudinal_prob: float = 0.40, longitudinal_documented_prob: float = 0.0,
                          trace: dict[str, Any] | None = None) -> dict[str, Any]:
        """The patients, scope, thinning decision, readable columns, and library mechanism that
        :meth:`sample_episode` draws for ``seed`` with these arguments (the same generators and
        calls: the thinning decision is the patient generator's next draw and decides only which
        columns are readable; the retained notes and the observation mode use the patient
        generator afterwards and never enter the mechanism), without building any note channel.
        ``dgp`` is None when no program binds; ``one_cohort`` says whether every patient is from
        one cohort. ``trace`` (a dict) receives what the binding attempts did."""
        rng, lib_rng = self.episode_rngs(seed)
        sel, scope = self.select_patients(rng, n_ctx, n_q, within_cohort_prob)
        thin = self.thin_mode(rng, note_presence_prob)
        col_idx = self.episode_columns(sel, thinned=thin != "none")
        dgp = self._program_outcomes(sel, col_idx, lib_rng, tabular_sampler, record_programs, record_program_prob,
                                     trace=trace, n_ctx=min(n_ctx,len(sel)-1))
        # Only unthinned studies can be captured. For those, the next draw is the observation mode.
        cutoffs = self._observation_cutoffs(notes_only_prob, longitudinal_prob, longitudinal_documented_prob)
        mode = self._observation_mode(rng, cutoffs) if thin == "none" else None
        captured = self._capture_rng(seed, thin, mode, note_presence_prob, capture_prob) is not None
        return {"sel": sel, "scope": scope, "col_idx": col_idx, "dgp": dgp, "thin_mode": thin,
                "captured": captured,
                "one_cohort": bool(len(np.unique(self.cohort_index[sel])) == 1)}

    # -- treatment and outcome from library programs --

    def _program_outcomes(self, sel: np.ndarray, col_idx: np.ndarray, lib_rng: np.random.Generator,
                          tabular_sampler, record_programs: Sequence[Mapping[str, Any]],
                          record_program_prob: float, trace: dict[str, Any] | None = None, *, n_ctx=None, defer=False) -> dict[str, Any] | None:
        """Treatment and outcome from a library program over the episode's documented columns
        (None when nothing binds within the attempts). ``trace``, when given, receives the
        path (``use_record``; ``record_fallback`` when the record path was drawn but no record
        program could read the episode's bindable columns), the number of bindable columns, the
        attempts made, the failures by kind, and why nothing bound (``reason``); it never
        changes a draw."""
        from causal_programs.binding import (
            BindingError,
            bind_to_records,
            record_requires,
        )
        from causal_programs.program import simulate_on_records
        from causal_programs.schema import ProgramError

        names = [self.documented_columns[j] for j in col_idx]
        table = {n: self.documented[sel, j].astype(np.float64) for n, j in zip(names, col_idx)}
        n = len(sel)
        min_obs = max(2, math.ceil(_LIBRARY_MIN_OBSERVED_FRAC * n))
        columns = {}
        for name, vals in table.items():
            obs = np.isfinite(vals)
            if int(obs.sum()) < min_obs or np.unique(vals[obs]).size < 2:
                continue
            columns[name] = dict(self.column_specs[name])
        from causal_programs.unified import UnifiedPrior, record_study

        if isinstance(tabular_sampler, UnifiedPrior):
            if trace is not None:
                trace.update(use_record=False, record_fallback=False, bindable_columns=len(columns),
                             attempts=1, reason=None if columns else "no_columns", failures=Counter())
            if not columns:
                return None
            return record_study(tabular_sampler, {name: table[name] for name in columns}, lib_rng, n_ctx=n_ctx, defer=defer)
        use_record = bool(record_programs) and lib_rng.random() < float(record_program_prob)
        failures: Counter = Counter()
        # Record programs read their columns as they are: only those whose every column is
        # bindable here (observed often enough and not constant) can run; with none, the
        # episode takes a bound tabular program instead.
        readable = [i for i, r in enumerate(record_programs)
                    if all(c in columns for c in record_requires(r["program"]))] if use_record else []
        fallback = bool(use_record and not readable)
        if fallback:
            use_record = False
            failures["record_unreadable"] += 1
        weights = np.asarray([float(record_programs[i].get("weight", 1.0)) for i in readable], dtype=np.float64)
        if trace is not None:
            trace.update(use_record=bool(use_record), record_fallback=fallback, bindable_columns=len(columns),
                         attempts=0, reason=None, failures=failures)
        for attempt in range(1, _LIBRARY_BIND_ATTEMPTS + 1):
            try:
                if use_record:
                    entry = record_programs[readable[int(lib_rng.choice(len(readable), p=weights / weights.sum()))]]
                    bound = entry["program"]
                    reads = record_requires(bound)
                    source_sha = None
                    kind = "record"
                    label = str(entry.get("name", ""))
                else:
                    if tabular_sampler is None or not columns:
                        if trace is not None:
                            trace.update(attempts=attempt - 1,
                                         reason="no_sampler" if tabular_sampler is None else "no_columns")
                        return None
                    program = tabular_sampler(lib_rng)
                    bound = bind_to_records(program, columns, lib_rng)
                    reads = record_requires(bound)
                    source_sha = str(bound["meta"]["source_program_sha256"])
                    kind = "tabular_bound"
                    label = ""
                sim = simulate_on_records(bound, table, lib_rng, observed_columns=list(table),
                                          include_conversion_effect=True)
            except (BindingError, ProgramError) as exc:
                failures["binding" if isinstance(exc, BindingError) else "program"] += 1
                continue
            arrs = [np.asarray(sim[k], dtype=np.float64) for k in ("true_propensity", "true_y0", "true_y1")]
            if not all(np.isfinite(a).all() for a in arrs):
                failures["nonfinite"] += 1
                continue
            if trace is not None:
                trace["attempts"] = attempt
            return {
                "true_prop": arrs[0], "p0": arrs[1], "p1": arrs[2],
                "_conversion_effect": sim["_conversion_effect"],
                "t": np.asarray(sim["t"], dtype=np.float32), "y": np.asarray(sim["y"], dtype=np.float32),
                "event": np.asarray(sim["event"], dtype=np.float32) if "event" in sim else None,
                "outcome_type": str(sim["meta"].get("outcome_type", "binary")),
                "is_null_hte": bool(sim["meta"]["is_null_hte"]),
                "program_kind": kind, "program_label": label,
                "program_sha256": source_sha or str(sim["meta"]["program_sha256"]),
                "bound_program_sha256": str(sim["meta"]["program_sha256"]),
                "program_tag": str(sim["meta"].get("tag", "")),
                "program_columns": list(reads), "library_attempts": attempt,
                "bound_program": bound,
            }
        if trace is not None:
            trace.update(attempts=_LIBRARY_BIND_ATTEMPTS, reason="attempts_exhausted")
        return None

    def sample_episode(self, seed: int, n_ctx: int, n_q: int, device, **kwargs) -> dict[str, Any] | None:
        """Prepare a Stream C study and project its text channels on the calling thread."""
        project = self.prepare_episode(seed, n_ctx, n_q, device, **kwargs)
        return project() if project is not None else None

    def prepare_episode(
        self,
        seed: int,
        n_ctx: int,
        n_q: int,
        device: str | torch.device,
        *,
        tabular_sampler=None,
        record_programs: Sequence[Mapping[str, Any]] = (),
        record_program_prob: float = 0.0,
        sent_km_k: int = 256,
        num_km_k: int = 128,
        num_km_tau: float = 0.70,
        lex_tfidf_dim: int = 192,
        lex_tfidf_max_corr: float = 0.60,
        lex_tfidf_cand_vocab: int = 1500,
        note_type_vocab: str = NOTE_TYPE_VOCAB,
        include_note_stream: bool = True,
        include_chunk_stream: bool = True,
        include_presence: bool = True,
        note_presence_prob: float = 0.0,
        within_cohort_prob: float = 0.65,
        notes_only_prob: float = 0.40,
        longitudinal_prob: float = 0.40,
        kept_override: Sequence[Sequence[int]] | None = None,
        sel_override: np.ndarray | None = None,
        obs_mode_override: str | None = None,
        include_structured_rows: bool = True,
        host_note_stream: bool = False,
        capture_prob: float = 0.0,
        continuous_outcome_prob: float = 0.0,
        survival_outcome_prob: float = 0.0,
        survival_estimand: str = "rmst",
        longitudinal_documented_prob: float = 0.0,
        role_hint_prob: float = 0.0,
    ) -> Callable[[], dict[str, Any]] | None:
        """Prepare the CPU portion, returning a device projection or None if no program binds.

        Chart capture simulates partial observation of a fixed full-chart effect.
        The training loop freezes the tabular head on every such study.
        A fused study uses the same captured events for the tabular, summary and
        temporal inputs. Unrecoverable fields are missing in both context and query.

        ``tabular_sampler`` (``rng -> tabular program``, for example
        ``partial(sample_library_program, library)``) and ``record_programs`` (the library's
        ``stream_c.record_programs``; a fraction ``record_program_prob`` of episodes use one)
        assign treatment and outcome from the episode patients' documented columns.
        A fraction ``note_presence_prob`` of episodes thin their notes (3/8 of them MCAR, 5/8
        through the access collider; :meth:`thin_mode`) and rebuild every note channel from the
        retained notes; the documented columns computed from note metadata then neither enter
        the mechanism nor are revealed. ``longitudinal`` episodes also carry the patients'
        structured events and retained note days (``rows_ctx``, ``rows_q``, as a
        ``longitudinal`` corpus's rows reach the temporal encoder) when
        ``include_structured_rows``. ``sel_override``, ``kept_override``, and
        ``obs_mode_override`` fix the patients, the retained notes, and the observation mode
        (tests); retained notes fixed by ``kept_override`` count as thinned. ``host_note_stream``
        keeps the note stream in host memory (:meth:`note_stream` with ``host``); every other
        tensor is on ``device``.
        """
        if not 0 <= capture_prob <= 1:
            raise ValueError("capture_prob must be a probability")
        cutoffs = self._observation_cutoffs(notes_only_prob, longitudinal_prob, longitudinal_documented_prob)
        dev = torch.device(device)
        rng, lib_rng = self.episode_rngs(seed)

        # 1. Patients: one cohort, one cancer, or the whole split
        if sel_override is not None:
            sel = np.asarray(sel_override, dtype=np.int64)
            n_tot = len(sel)
            scope = "fixed"
        else:
            sel, scope = self.select_patients(rng, n_ctx, n_q, within_cohort_prob)
            n_tot = len(sel)
        eff_q = min(int(n_q), max(1, n_tot // 5))
        eff_ctx = n_tot - eff_q

        # 2. Note thinning (MCAR or access collider) before any channel is built
        kept: list[list[int]] | None = None
        if kept_override is not None:
            kept = [list(k) for k in kept_override]
            thin_mode = "fixed"
        else:
            thin_mode = self.thin_mode(rng, note_presence_prob)
            keep_probs = None
            if thin_mode == "mcar":
                keep_probs = rng.uniform(0.30, 0.90, size=n_tot).astype(np.float32)
            elif thin_mode == "access_collider":
                doc = self.documented[sel]
                j = {n: i for i, n in enumerate(self.documented_columns)}
                sev = _standardize(np.nanmean(np.column_stack([
                    _standardize(doc[:, j["ecog"]]), _standardize(doc[:, j["frailty_count"]]),
                    _standardize(doc[:, j["ed_visits_90"]]),
                ]), axis=1))
                acc = _standardize(-0.6 * _standardize(doc[:, j["ses_barrier_score"]])
                                   + rng.standard_normal(n_tot).astype(np.float32))
                keep_probs = (1.0 / (1.0 + np.exp(-np.clip(0.6 + 0.55 * sev + 0.85 * acc, -6.0, 6.0)))).astype(np.float32)
            if keep_probs is not None:
                kept = draw_kept_notes(self.note_lengths[sel].tolist(), keep_probs, rng)
        col_idx = self.episode_columns(sel, thinned=thin_mode != "none")

        # 3. Treatment and outcome from a library program over the documented columns
        dgp = self._program_outcomes(sel, col_idx, lib_rng, tabular_sampler, record_programs, record_program_prob, n_ctx=eff_ctx, defer=True)
        if dgp is None:
            return None
        # 4. Capture is downstream of the DGP. A separate RNG also preserves paired draws.
        if obs_mode_override is not None:
            obs_mode = obs_mode_override
        else:
            obs_mode = self._observation_mode(rng, cutoffs)
        if obs_mode not in ALL_OBS_MODES:
            raise ValueError(f"obs_mode must be one of {ALL_OBS_MODES}")
        capture = None
        capture_rng = self._capture_rng(
            seed,
            thin_mode,
            obs_mode,
            note_presence_prob,
            capture_prob,
        )
        if capture_rng is not None:
            from .record_capture import draw_capture

            capture = draw_capture(self, sel, kept, capture_rng)
            kept = capture.notes

        rows = None
        want_long = obs_mode in ("longitudinal", "longitudinal_documented")
        want_doc = obs_mode in ("documented", "longitudinal_documented")

        if want_long and (include_structured_rows or capture is not None):
            rows = self.structured_event_rows(sel, kept)
            if capture is not None:
                capture.structured(rows, capture_rng)

        # The event law is independent of practice capture. Dropout may depend
        # on observed utilization, standardized on the context patients only.
        def censor_score():
            from .record_capture import utilization_censor_score

            counts = self.note_lengths[sel] if kept is None else np.asarray([len(k) for k in kept])
            visible = rows
            if want_long and visible is None and np.ptp(counts[:eff_ctx]) == 0:
                # The uncaptured summaries path usually avoids decoding individual events.
                visible = self.structured_event_rows(sel, kept)
            return utilization_censor_score(np.log1p(counts), eff_ctx, rows=visible)

        if dgp.get("_unified") is not None:
            from causal_programs.unified import render_record
            from oci.tabular_pfn.prior import PriorConfig, sample_outcome_type
            otype = sample_outcome_type(PriorConfig(continuous_outcome_prob=continuous_outcome_prob,
                survival_outcome_prob=survival_outcome_prob, survival_estimand=survival_estimand),
                np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x52494348]))
            dgp = render_record(dgp, otype, censor_score() if otype == "rmst" else None)
        elif dgp.get("outcome_type", "binary") == "binary" and (
            continuous_outcome_prob > 0.0 or survival_outcome_prob > 0.0
        ):
            from oci.tabular_pfn.prior import PriorConfig, convert_study_outcome, sample_outcome_type

            out_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x52494348])
            otype = sample_outcome_type(
                PriorConfig(
                    continuous_outcome_prob=float(continuous_outcome_prob),
                    survival_outcome_prob=float(survival_outcome_prob),
                    survival_estimand=survival_estimand,
                ),
                out_rng,
            )
            if otype != "binary":
                conv = convert_study_outcome(
                    {
                        "t": dgp["t"],
                        "y": dgp["y"],
                        "true_propensity": dgp["true_prop"],
                        "_conversion_effect": dgp.get("_conversion_effect"),
                        "_unified": dgp.get("_unified"),
                        "true_y0": dgp["p0"],
                        "true_y1": dgp["p1"],
                        "true_ite": dgp["p1"] - dgp["p0"],
                        "meta": {"is_null_hte": dgp["is_null_hte"]},
                    },
                    otype,
                    out_rng,
                    censor_score=censor_score() if otype == "rmst" else None,
                )
                dgp = {
                    **dgp,
                    "p0": conv["true_y0"].astype(np.float64),
                    "p1": conv["true_y1"].astype(np.float64),
                    "y": conv["y"].astype(np.float32),
                    "event": conv.get("event"),
                    **{k: conv["meta"][k] for k in _RMST_KEYS if k in conv["meta"]},
                    "is_null_hte": conv["meta"].get("is_null_hte", dgp["is_null_hte"]),
                    "outcome_type": otype,
                }
        elif dgp.get("outcome_type") == "survival" and str(survival_estimand) == "rmst":
            from oci.tabular_pfn.prior import convert_study_outcome

            out_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x52494348])
            conv = convert_study_outcome(
                {
                    "t": dgp["t"],
                    "y": dgp["y"],
                    "event": dgp.get("event"),
                    "true_propensity": dgp["true_prop"],
                    "_conversion_effect": dgp.get("_conversion_effect"),
                    "true_y0": dgp["p0"],
                    "true_y1": dgp["p1"],
                    "true_ite": dgp["p1"] - dgp["p0"],
                    "meta": {"outcome_type": "survival", "is_null_hte": dgp["is_null_hte"]},
                },
                "rmst",
                out_rng,
                censor_score=censor_score(),
            )
            dgp = {
                **dgp,
                "p0": conv["true_y0"].astype(np.float64),
                "p1": conv["true_y1"].astype(np.float64),
                "y": conv["y"].astype(np.float32),
                "event": conv.get("event"),
                **{k: conv["meta"][k] for k in _RMST_KEYS if k in conv["meta"]},
                "is_null_hte": conv["meta"].get("is_null_hte", dgp["is_null_hte"]),
                "outcome_type": "rmst",
            }

        if dgp.get("outcome_type") == "rmst" and not all(k in dgp for k in _RMST_KEYS):
            raise ValueError(f"RMST episode requires metadata fields {_RMST_KEYS}")

        # 5. Expose only the selected structured records and/or documented extracts.
        revealed: list[str] = []
        rows_ctx = rows_q = None
        lead_parts: list[np.ndarray] = []
        if want_doc:
            names = [self.documented_columns[j] for j in col_idx]
            allowed = list(range(len(names)))
            active = [i for i in allowed if names[i] in set(dgp["program_columns"])]
            inactive = [i for i in allowed if i not in set(active)]
            frac = float(rng.uniform(0.30, 0.70))
            n_rev = max(1, round(len(active) * frac)) if active else 0
            rev_act = rng.choice(active, size=min(n_rev, len(active)), replace=False).tolist() if active else []
            n_in = min(len(inactive), int(rng.integers(5, 40)))
            rev_in = rng.choice(inactive, size=n_in, replace=False).tolist() if n_in else []
            cols = sorted(rev_act + rev_in)
            revealed = [names[i] for i in cols]
            if capture is not None:
                from .captured_documented import CODE_PRESENCE_COLUMNS

                doc_lead = self._captured_table(sel, kept, rows, revealed, capture=capture)
                # Positive-only ICD extracts encode documentation, never confirmed
                # disease absence. Match the inference preprocessor before masking.
                for j, name in enumerate(revealed):
                    if name in CODE_PRESENCE_COLUMNS:
                        observed = capture.feeds["encounters"] > 0
                        doc_lead[observed, j] = np.isfinite(doc_lead[observed, j])
            else:
                doc_lead = self.documented[np.ix_(sel, col_idx[cols])].astype(np.float32)
            doc_lead, eligible = _mask_documented(doc_lead, eff_ctx, rng)
            lead_parts.append(doc_lead)

        if want_long:
            if capture is None:
                xs, xp = self.structured_rows(sel, kept)
            else:
                # Never reuse summaries of the unfiltered chart for a partial feed.
                xs = np.asarray([patient_summary_vector(row) for row in rows], dtype=np.float32)
                xp = np.asarray([patient_presence_vector(row) for row in rows], dtype=np.float32)
            lead_parts.append(np.concatenate([xs, xp], axis=1) if include_presence else xs)
            if include_structured_rows:
                rows_ctx, rows_q = rows[:eff_ctx], rows[eff_ctx:]

        lead = (
            np.concatenate(lead_parts, axis=1)
            if len(lead_parts) > 1
            else (lead_parts[0] if lead_parts else np.zeros((n_tot, 0), dtype=np.float32))
        )
        n_tabular_cols = len(revealed)

        # Structural roles on leading revealed pre-structured columns.
        revealed_roles = np.zeros(n_tabular_cols, dtype=np.int64)
        refs = dgp.get("role_names")
        if n_tabular_cols > 0 and refs is None and dgp.get("bound_program") is not None:
            from causal_programs.program import record_role_names

            constant = dgp["is_null_hte"]
            if dgp.get("outcome_type") == "rmst":
                constant = dgp["rmst"]["effect_structure"] != "heterogeneous"
            refs = record_role_names(dgp["bound_program"], is_null_hte=constant)
        if n_tabular_cols > 0 and refs is not None:
            t_refs, y_refs, e_refs = refs["t"], refs["y"], refs["tau"]
            for j_col, col_name in enumerate(revealed):
                in_t = col_name in t_refs
                in_y = col_name in y_refs
                in_e = col_name in e_refs
                is_c = in_t and (in_y or in_e)
                if is_c and in_e:
                    revealed_roles[j_col] = 5  # dual_role
                elif in_e:
                    revealed_roles[j_col] = 4  # modifier
                elif is_c:
                    revealed_roles[j_col] = 3  # confounder
                elif in_y:
                    revealed_roles[j_col] = 2  # prognostic
                elif in_t:
                    revealed_roles[j_col] = 1  # instrument

        def project():
            # GPU work stays on the training thread, including any device RNG draws.
            # Note channels over the retained notes, context-fitted
            ctx_rel = np.arange(eff_ctx, dtype=np.int64)
            q_rel = np.arange(eff_ctx, n_tot, dtype=np.int64)
            arrays = self.channel_arrays(sel, kept)
            sent_src, sent_off = self.sentence_arrays(sel, kept, arrays=arrays)
            from .mmai_v23 import project_cached_sent_km

            # Centroids are fitted on each distinct context text or anchor once, weighted by
            # log1p(count), as the live featurizer fits them (repeated boilerplate and copied
            # sections would otherwise fill the centroid pool).
            s_ctx, s_q = project_cached_sent_km(sent_src, sent_off, ctx_rel, q_rel, sent_km_k, dev,
                                                unit_keys=arrays["sent_keys"])
            text_c, text_q = [s_ctx], [s_q]
            num_src = self.mention_arrays(sel, kept, arrays=arrays)
            if num_km_k > 0:
                n_c, n_qt = project_cached_num_km(*num_src, ctx_rel, q_rel, num_km_k, dev, tau=num_km_tau,
                                                  mention_keys=arrays["num_keys"])
                text_c.append(n_c)
                text_q.append(n_qt)
            if lex_tfidf_dim > 0:
                pid, term, cnt = self.term_counts(sel, kept)
                in_ctx = pid < eff_ctx
                tf_c, tf_q = tfidf_from_term_counts(
                    (pid[in_ctx], term[in_ctx], cnt[in_ctx]), (pid[~in_ctx] - eff_ctx, term[~in_ctx], cnt[~in_ctx]),
                    eff_ctx, eff_q, self.alpha_rank, dev, max_cols=lex_tfidf_dim, max_corr=lex_tfidf_max_corr,
                    cand_vocab=lex_tfidf_cand_vocab,
                )
                text_c.append(tf_c)
                text_q.append(tf_q)
            meta_rows = self.note_meta_rows(sel, kept, note_type_vocab=note_type_vocab)
            text_c.append(torch.from_numpy(meta_rows[:eff_ctx]).to(dev))
            text_q.append(torch.from_numpy(meta_rows[eff_ctx:]).to(dev))

            X_ctx = torch.cat([torch.from_numpy(np.ascontiguousarray(lead[:eff_ctx])).to(dev), *text_c], dim=1)
            X_q = torch.cat([torch.from_numpy(np.ascontiguousarray(lead[eff_ctx:])).to(dev), *text_q], dim=1)
            M_ctx_t = (~torch.isfinite(X_ctx)).float() if n_tabular_cols > 0 else None
            M_q_t = (~torch.isfinite(X_q)).float() if n_tabular_cols > 0 else None
            role_hints_t = None
            if n_tabular_cols > 0 and role_hint_prob > 0.0:
                from oci.tabular_pfn.outcomes import sample_training_role_hints

                rh_np = sample_training_role_hints(
                    revealed_roles[eligible],
                    np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x52494348, 2]),
                    prob=float(role_hint_prob),
                )
                if rh_np is not None:
                    full_rh = np.zeros((int(X_ctx.shape[1]), 2), dtype=np.float32)
                    full_rh[eligible] = rh_np
                    role_hints_t = torch.from_numpy(full_rh).to(dev)

            ns_ctx = ns_q = None
            if include_note_stream:
                ns = self.note_stream(sel, kept, dev, chunk_stream=include_chunk_stream,
                                      note_types=bool(note_type_vocab), arrays=arrays, host=host_note_stream)
                ns_ctx = ns.slice_patients(0, eff_ctx)
                ns_q = ns.slice_patients(eff_ctx, n_tot)
            lengths = arrays["ix"]["kept_len"]
            units_kept, no_notes = lengths.sum(), (lengths == 0).sum()
            del arrays
            otype = str(dgp.get("outcome_type", "binary"))
            true_y0 = dgp["p0"].astype(np.float32)
            true_y1 = dgp["p1"].astype(np.float32)
            y_ctx_np = dgp["y"][:eff_ctx]
            t0_q_np = true_y0[eff_ctx:]
            t1_q_np = true_y1[eff_ctx:]
            ev_ctx_np = dgp.get("event")[:eff_ctx] if dgp.get("event") is not None else None
            if otype == "survival":
                eta_obs_ctx = np.where(dgp["t"][:eff_ctx] > 0.5, true_y1[:eff_ctx], true_y0[:eff_ctx])
                shift = float(eta_obs_ctx.mean())
                t0_q_np = t0_q_np - shift
                t1_q_np = t1_q_np - shift
            out = {
                "X_ctx": X_ctx,
                "X_q": X_q,
                "note_stream_ctx": ns_ctx,
                "note_stream_q": ns_q,
                "rows_ctx": rows_ctx,
                "rows_q": rows_q,
                "t_ctx": torch.from_numpy(dgp["t"][:eff_ctx]).to(dev),
                "y_ctx": torch.from_numpy(y_ctx_np).to(dev),
                "true_y0_q": torch.from_numpy(t0_q_np).to(dev),
                "true_y1_q": torch.from_numpy(t1_q_np).to(dev),
                "true_prop_q": torch.from_numpy(dgp["true_prop"][eff_ctx:].astype(np.float32)).to(dev),
                "true_ite_q": (t1_q_np - t0_q_np),
                "kept": kept,
                "sel": sel,
                "meta": {
                    "split": self.split,
                    "cohort_scope": scope,
                    "single_cohort": bool(len(np.unique(self.cohort_index[sel])) == 1),
                    "capture": capture.profile if capture is not None else "reference",
                    "target_before_capture": capture is not None,
                    "notes_retained": float(units_kept / max(1, self.note_lengths[sel].sum())),
                    "no_notes": float(no_notes / n_tot),
                    "obs_mode": obs_mode,
                    "thin_mode": thin_mode,
                    "outcome_type": otype,
                    "dgp_mode": dgp["program_kind"],
                    "program_kind": dgp["program_kind"],
                    "program_label": dgp["program_label"],
                    "program_sha256": dgp["program_sha256"],
                    "bound_program_sha256": dgp["bound_program_sha256"],
                    **({key: dgp[key] for key in _RMST_KEYS}
                       if otype == "rmst" else {}),
                    "program_tag": dgp["program_tag"],
                    "program_columns": dgp["program_columns"],
                    "library_attempts": dgp["library_attempts"],
                    "is_null_hte": dgp["is_null_hte"],
                    "revealed_columns": revealed,
                    "n_tabular_cols": n_tabular_cols,
                    "n_ctx": eff_ctx,
                    "n_q": eff_q,
                    "p": int(X_ctx.shape[1]),
                },
            }
            if ev_ctx_np is not None:
                out["event_ctx"] = torch.from_numpy(ev_ctx_np).to(dev)
            if M_ctx_t is not None:
                out["M_ctx"] = M_ctx_t
                out["M_q"] = M_q_t
            if role_hints_t is not None:
                out["role_hints"] = role_hints_t
            return out

        return project


@torch.inference_mode()
def evaluate_on_rich(model, store: RichRecordsEpisodeStore, *, studies: int, context_size: int, query_size: int,
                     seed: int, episode_kwargs: Mapping[str, Any], precision: str = "auto") -> dict[str, Any]:
    """Stream-C monitor: CATE, propensity, and ATE errors of a ``MultimodalTabularPFN`` on
    ``studies`` episodes (odd seeds ``2 * (seed + i) + 1``) of a cache split (normally
    ``monitor``), with the raw arm-mean difference as a reference."""
    was_training = model.training
    model.eval()
    head = getattr(model, "tabular_head", model)
    device = head.centers.device
    sq_cate, sq_zero, sq_arm, sq_prop, ate_errs, n_ctxs = [], [], [], [], [], []
    by_obs: dict[str, list] = {}
    monitor_records = []
    skipped = 0
    from oci.tabular_pfn.outcomes import (
        cox_arm_log_hazard_centers, evaluation_scale, mean_monitor_correlation, pooled_monitor_correlations, training_monitor_metrics,
    )

    for i in range(int(studies)):
        ep = store.sample_episode(2 * (int(seed) + i) + 1, context_size, query_size, device, **dict(episode_kwargs))
        if ep is None:
            skipped += 1
            continue
        n_ctxs.append(int(ep["meta"]["n_ctx"]))
        rich_rows = ep.get("rows_ctx") is not None
        ep_otype = str(ep["meta"].get("outcome_type", "binary"))
        ep_ev = ep.get("event_ctx") if ep_otype in ("survival", "rmst") else None
        ep_mc = ep.get("M_ctx")
        ep_mq = ep.get("M_q")
        ep_rh = ep.get("role_hints")
        if (ep.get("note_stream_ctx") is not None or rich_rows) and hasattr(model, "forward_notes_only_from_explicit"):
            ol, pl, sc, _ = model.forward_notes_only_from_explicit(
                ep["X_ctx"], ep["X_q"], ep["note_stream_ctx"], ep["note_stream_q"], ep["t_ctx"], ep["y_ctx"],
                M_exp_ctx=ep_mc,
                M_exp_q=ep_mq,
                outcome_type=ep_otype,
                event_ctx=ep_ev,
                role_hints=ep_rh,
                precision=precision,
                **({"rows_ctx": ep["rows_ctx"], "rows_q": ep["rows_q"]} if rich_rows else {}),
            )
        else:
            ol, pl, sc, _ = model.forward_tabular(
                ep["X_ctx"], ep["t_ctx"], ep["y_ctx"], ep["X_q"],
                M_ctx=ep_mc, M_q=ep_mq, outcome_type=ep_otype, event_ctx=ep_ev, role_hints=ep_rh,
            )
        pred, _ = head.risk_stats(ol, sc)
        pred = pred.float().cpu().numpy()
        pred_ite = pred[:, 1] - pred[:, 0]
        true_ite = np.asarray(ep["true_ite_q"], dtype=np.float64)
        t_np = ep["t_ctx"].float().cpu().numpy()
        y_np = ep["y_ctx"].float().cpu().numpy()
        if ep_otype == "rmst":
            arm = float((sc.rate[1] - sc.rate[0]).item())
        elif ep_otype == "survival" and ep_ev is not None:
            arm_c, _, _ = cox_arm_log_hazard_centers(ep["y_ctx"], ep_ev, ep["t_ctx"])
            arm = float((arm_c[1] - arm_c[0]).item())
        else:
            fallback = float(y_np.mean()) if ep_otype == "continuous" else 0.5
            arm = (float(y_np[t_np > 0.5].mean()) if (t_np > 0.5).any() else fallback) - (
                float(y_np[t_np <= 0.5].mean()) if (t_np <= 0.5).any() else fallback)
        err = (pred_ite - true_ite) ** 2
        norm_s = evaluation_scale(ep_otype, y_np)
        monitor_records.append(dict(
            outcome_type=ep_otype, outcome_scale=norm_s, pred_ite=pred_ite, true_ite=true_ite,
            arm_mean_err=arm - true_ite, horizon_days=ep["meta"].get("horizon_days"),
        ))
        sq_cate.append(err)
        sq_zero.append(true_ite ** 2)
        sq_arm.append((arm - true_ite) ** 2)
        sq_prop.append((pl.float().sigmoid().cpu().numpy() - ep["true_prop_q"].float().cpu().numpy()) ** 2)
        ate_errs.append(float(pred_ite.mean() - true_ite.mean()) ** 2)
        by_obs.setdefault(ep["meta"]["obs_mode"], []).append(monitor_records[-1])
    if was_training:
        model.train()
    if not sq_cate:
        return {"split": store.split, "studies": 0, "skipped": skipped, "cate_rmse": None}
    pool_r, _ = pooled_monitor_correlations(monitor_records)

    def rmse(chunks):
        return float(np.sqrt(np.mean(np.concatenate(chunks))))

    out_eval = {
        "split": store.split,
        "studies": len(sq_cate),
        "skipped": skipped,
        "context_size": int(context_size),
        "mean_n_ctx": float(np.mean(n_ctxs)),
        "cate_rmse": rmse(sq_cate),
        "zero_cate_rmse": rmse(sq_zero),
        "arm_mean_cate_rmse": rmse(sq_arm),
        "within_r": mean_monitor_correlation(monitor_records),
        "pool_r": pool_r,
        "prop_rmse": rmse(sq_prop),
        "ate_rmse": float(np.sqrt(np.mean(ate_errs))),
        "by_obs_mode": {
            k: {
                "studies": len(v),
                "cate_rmse": rmse([(r["pred_ite"] - r["true_ite"]) ** 2 for r in v]),
                "within_r": mean_monitor_correlation(v),
            }
            for k, v in sorted(by_obs.items())
        },
        "eval_seed": int(seed),
    }
    out_eval.update(training_monitor_metrics(monitor_records))
    for metrics in out_eval.get("by_outcome_type", {}).values():
        metrics["within_r"] = metrics["within_study_cate_pearson"]
    return out_eval


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stream-C rich_records_v1 cache builder")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="Encode a rich_records_v1 corpus into a Stream-C cache")
    pr.add_argument("--corpus", required=True, type=Path, help="rich_records_v1 corpus directory")
    pr.add_argument("--staged-corpus", type=Path, help="Local copy with matching manifest and observed-file hashes")
    pr.add_argument("--output-dir", required=True, type=Path, help="new, empty output directory")
    pr.add_argument("--backbone-path", type=Path,
                    default=Path(__file__).resolve().parents[2] / "artifacts" / "tinyoncbert_6l_384d")
    pr.add_argument("--device", default="cuda")
    pr.add_argument("--feature-preset", default=DEFAULT_FEATURE_PRESET)
    pr.add_argument("--monitor-fraction", type=float, default=0.10,
                    help="share of cohorts (by a hash of the question id) in the monitor split")
    pr.add_argument("--monitor-cohorts", type=monitor_ids, default=None,
                    help="comma-separated question ids forming the monitor split (instead of --monitor-fraction)")
    pr.add_argument("--resume", action="store_true", help="Checkpoint each cohort and resume a matching partial build")
    pr.add_argument("--batch-patients", type=int, default=64)
    pr.add_argument("--lexical-vocab", type=int, default=DEFAULT_LEXICAL_VOCAB)
    pr.add_argument("--vocabulary-file", type=Path, help="Precomputed split vocabularies from rich_cache_vocab")
    pr.add_argument("--limit-cohorts", type=int, default=None)
    rp = sub.add_parser("report", help="Print a cache's split sizes and unit retention")
    rp.add_argument("--cache-dir", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.cmd == "prepare":
        manifest = prepare_rich_cache(
            args.corpus, args.output_dir, backbone_path=args.backbone_path, device=args.device,
            feature_preset=args.feature_preset, monitor_fraction=args.monitor_fraction,
            monitor_cohorts=args.monitor_cohorts,
            batch_patients=args.batch_patients, lexical_vocab=args.lexical_vocab,
            vocabulary_file=args.vocabulary_file, limit_cohorts=args.limit_cohorts, resume=args.resume,
            staged_corpus=args.staged_corpus,
            log=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
        print(json.dumps({"splits": manifest["splits"], "elapsed_s": manifest["elapsed_s"]}, indent=2))
    else:
        manifest = load_rich_manifest(args.cache_dir)
        print(json.dumps({k: manifest[k] for k in ("feature_preset", "max_sentences_per_patient",
                                                    "min_chunk_retention", "splits")}, indent=2))


if __name__ == "__main__":
    main()
