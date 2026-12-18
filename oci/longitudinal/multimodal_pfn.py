"""Explicit multimodal feature pipeline and hybrid warm-started MultimodalTabularPFN.

Architecture overview
---------------------
* **Explicit Multimodal Feature Builder (`ExplicitFeatureConfig`):**
  Combines a frozen distilled clinical encoder (``TinyOncBERT``) with unmixed longitudinal
  structured features (220-d structured summary + optional 64-d within-modality & cross-modal
  informative-presence/burstiness vector + 256-d context-fitted spherical k-means sentence
  MaxSim + 128-d ``[MASK]``-anchored continuous numeric ``NumKM`` + 192-d correlation-deduplicated
  clinical TF-IDF + 26-d note timeline & cadence features) and feeds them into a
  ``SparseTabularCausalPFN`` head or baseline estimator. Works seamlessly across any non-empty
  subset of clinical modalities (including notes-only, no-PROs, labs-only, or PROs-only cohorts).

* **MultimodalTabularPFN (Hybrid Warm-Started Continued Multimodal Pre-Training):**
  Keeps ``TinyOncBERT`` completely frozen, keeps all explicit columns unmixed, and appends
  ``learned_temporal_dim`` (default 32) trainable trajectory columns produced by a lightweight
  ``StructuredTemporalEncoder`` (labs, vitals, encounters, PROs, and note-numeric
  ``EventTransformer`` modality encoders + presence-enriched ``_SummaryProjector`` + 4-d cross-modal
  inter-event clock ``CrossModalTimeline`` + cross-modal presence summary). A warm-started
  ``SparseTabularCausalPFN`` head learns alongside the temporal encoder.
  The mixed preset draws binary, continuous and direct RMST studies.
  Stage 3 combines tabular replay with Stream A (cached MMAI v23 notes),
  Stream B (simulated longitudinal care and informative measurement) and
  Stream C (cached rich records). The unified prior supplies structural
  mechanisms to all four paths. The warmup freezes the tabular head and
  subsequent updates use an L2-SP penalty toward the initial weights.
  Historical presets retain their own sampling and checkpoint settings.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
import hashlib
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from synthetic_data.paraphrase_bank import load_paraphrase_bank
from synthetic_data.study_designs import DEFAULT_BANK, load_bank

from oci.models.htr_number_summary import ChunkNumberSummary, HTR_NUMBER_FREQUENCIES
from oci.tabular_pfn.distributed import SINGLE_PROCESS, TrainingGroup, training_session
from oci.tabular_pfn.intervals import add_ci_arguments, ci_from_args
from oci.tabular_pfn.model import (
    ATTENTION_PRECISION_HELP,
    ATTENTION_PRECISIONS,
    RIDGE_PRECISION_HELP,
    RIDGE_PRECISIONS,
    ZERO_INIT_TABULAR_PREFIXES,
    SparseTabularCausalPFN,
    TabularMemory,
    TabularModelConfig,
    _apply_standardize,
    _apply_v3_basis,
    _column_sufficient_stats,
    _compute_v3_basis_context,
    _fit_ard_loo_cv_ridge,
    _pair_empirical_corr,
    _robinson_all_p_stats,
    _robinson_confounder_mod_stats,
    _robinson_epistasis_all_pairs,
    _standardize_context,
    _x2_valid_columns,
)
from oci.tabular_pfn.outcomes import (
    SELECTION_METRIC,
    breslow_cumulative_hazard,
    checkpoint_score,
    evaluation_scale,
    format_monitor_cate,
    format_monitor_correlation,
    training_monitor_metrics,
    cox_working_weights,
    nelson_aalen_cumulative_hazard,
    normalize_role_hints_tensor,
    outcome_type_id,
    rmst_conditional_working_time,
    rmst_support_summary,
    rmst_working_time,
    sample_training_role_hints,
    validate_context_outcome,
)
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
from oci.tabular_pfn.training import (
    disable_cudnn_attention,
    evaluate_tabular,
    load_tabular_run,
    selection_episode_seeds,
)

from .events import (
    ACUTE_ENCOUNTER_PRESENCE_SIZE,
    CODE_BUCKETS,
    CROSS_MODAL_PRESENCE_SIZE,
    ENCOUNTER_SUMMARY_SIZE,
    EXTRA_LAB_BUCKETS,
    EXTRA_PRO_BUCKETS,
    LAB_INPUT_SIZE,
    LAB_NAMES,
    LAB_SCALES,
    LAB_SUMMARY_SIZE,
    LAB_UNITS,
    NOTE_CADENCE_SIZE,
    PRO_INPUT_SIZE,
    PRO_INSTRUMENT,
    PRO_ITEMS,
    PRO_SUMMARY_SIZE,
    RECALL_DAYS,
    MODALITY_PRESENCE_SIZE,
    VITAL_INPUT_SIZE,
    VITAL_SCALES,
    VITAL_SUMMARY_SIZE,
    _numeric,
    acute_encounter_presence_stats,
    binary_observations,
    cross_modal_presence_vector,
    encounter_codes,
    encounter_modality_summary,
    event_times,
    lab_features,
    lab_modality_summary,
    note_cadence_stats,
    note_lexical_vector,
    note_sentences,
    patient_presence_feature_names,
    patient_presence_vector,
    patient_summary_vector,
    pro_features,
    pro_modality_summary,
    modality_presence_stats,
    vital_modality_summary,
    vital_vector,
)
from .model import (
    MAXSIM_BLOCK,
    _BIDIRECTIONAL_MODELS,
    ArmScale,
    CrossModalTimeline,
    EventTransformer,
    SentenceBatch,
    _SummaryProjector,
    _fit_lexical_basis,
    _fit_sentence_concepts,
    _predict_ridge,
    _project_sentence_maxsim,
)
from .note_numbers import (
    NoteNumericStreamData,
    NumberMentionBatch,
    check_chunk_retention,
    encode_cohort_notes_and_numbers,
    extract_dedup_tfidf_features,
    fit_and_project_num_km,
    patient_clinical_ngrams,
    slice_number_mention_batch,
)
from .training import (
    DESIGN_BANK_FILENAME,
    PARAPHRASE_BANK_FILENAME,
    PROPENSITY_COL,
    TARGETS,
    _aggregate_eval,
    _autocast,
    _get_worker_paraphrase_bank,
    _release_host_memory,
    _ridge_t_learner_cate,
    _select_episode_design,
    _simulate_for_design,
    _width_bucket,
    _write_gzip_json,
    load_run_design_bank,
    load_run_paraphrase_bank_path,
    split_designs,
)

MULTIMODAL_PFN_CHECKPOINT_VERSION = 2
STRUCTURED_MODALITIES = ("labs", "vitals", "encounters", "pros")
CATE_GATE_PARAM_PREFIXES: tuple[str, ...] = (
    "cate_col_layers.",
    "cate_gate_head.",
    "cate_pair_gate_head.",
    "log_lam_tau",
    "arm_cal.",
)


def _is_cate_gate_param(name: str) -> bool:
    """Return True if ``name`` belongs to the CATE ARD gating / calibration stack."""
    return any(name == prefix or name.startswith(prefix) for prefix in CATE_GATE_PARAM_PREFIXES)


# ==============================================================================
# 1. EXPLICIT DETERMINISTIC MULTIMODAL FEATURE PIPELINE
# ==============================================================================
@dataclass(frozen=True)
class ExplicitFeatureConfig:
    """Configuration for deterministic explicit longitudinal multimodal feature extraction.

    Combines 220-d structured summary features, optional 64-d within-modality & cross-modal
    informative-presence/burstiness features (``include_presence_features``), context-fitted
    TinyOncBERT spherical k-means sentence MaxSim (``sent_km_k``), study-adaptive
    ``[MASK]``-anchored continuous numeric columns (``num_km_k``), correlation-deduplicated
    unhashed 1-2gram clinical TF-IDF columns (``lex_tfidf_dim``, ``lex_tfidf_max_corr``),
    and note timeline + cadence features (``always_include_note_meta``).

    ``note_timeline_day_from_index`` makes the 16 note-timeline columns read each note's
    ``day_from_index`` (falling back to ISO ``date``); the default reads ISO dates only, as
    the archived feature presets and checkpoints were built.

    ``note_chunk_tokens > 0`` makes the sentence units clause-aware chunks of at most that
    many tokens (special tokens included), encoded without truncation, with numbers parsed
    per chunk (``note_chunks``; it needs ``use_balanced_sentences``). The default ``0`` keeps
    the clause units and the ``sent_max_length`` cut of the archived presets and checkpoints.

    ``note_type_vocab = "contract_2026-12-11"`` (``note_types``) replaces the 16 note-timeline
    columns by the rich timeline (8 generic columns plus a log-count and a share for each of
    the 15 canonical note types, read from each note's ``event_type`` or title) and puts each
    note's type in the note stream; it needs ``note_timeline_day_from_index``. Under it every
    text feature reads notes without a leading ``[Day N]`` marker (heldout_bench headers; the
    training corpora date notes only by ``day_from_index``).
    ``note_chunk_stream`` puts every selected unit's embedding in the note stream for learned
    pooling within each note (``MultimodalPFNConfig.note_chunk_pooling``); it needs
    ``note_chunk_tokens > 0``. ``min_chunk_retention > 0`` makes feature assembly fail closed
    unless at least 90% of the cohort's patients keep that share of their units under the
    ``max_sentences`` cap (``note_numbers.check_chunk_retention``). The defaults keep every
    earlier preset and checkpoint unchanged.
    """

    include_nadir_peak: bool = False
    icd_svd_dim: int = 0
    sent_km_k: int = 256
    include_latest_sent_km: bool = False
    lex_svd_dim: int = 0
    lex_tfidf_dim: int = 0
    lex_tfidf_max_corr: float = 0.60
    lex_tfidf_cand_vocab: int = 1500
    num_km_k: int = 0
    num_km_tau: float = 0.70
    use_balanced_sentences: bool = False
    max_sentences: int = 320
    sent_batch_size: int = 256
    sent_max_length: int = 96
    include_presence_features: bool = False
    always_include_note_meta: bool = False
    note_timeline_day_from_index: bool = False
    note_chunk_tokens: int = 0
    note_type_vocab: str = ""
    note_chunk_stream: bool = False
    min_chunk_retention: float = 0.0

    def __post_init__(self):
        from .note_types import NOTE_TYPE_VOCABS

        n = int(self.note_chunk_tokens)
        if n < 0 or n > int(self.sent_max_length):
            raise ValueError(f"note_chunk_tokens must be in [0, sent_max_length={self.sent_max_length}]")
        if n and not self.use_balanced_sentences:
            raise ValueError("note_chunk_tokens needs use_balanced_sentences=True")
        if self.note_type_vocab not in NOTE_TYPE_VOCABS:
            raise ValueError(f"note_type_vocab must be one of {NOTE_TYPE_VOCABS}")
        if self.note_type_vocab and not self.note_timeline_day_from_index:
            raise ValueError("note_type_vocab needs note_timeline_day_from_index=True")
        if self.note_chunk_stream and n <= 0:
            raise ValueError("note_chunk_stream needs note_chunk_tokens > 0")
        if not 0.0 <= float(self.min_chunk_retention) <= 1.0:
            raise ValueError("min_chunk_retention must be in [0, 1]")
        if self.min_chunk_retention > 0.0 and n <= 0:
            raise ValueError("min_chunk_retention needs note_chunk_tokens > 0")


EXPLICIT_FEATURE_PRESETS: dict[str, ExplicitFeatureConfig] = {
    "struct_only": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=0,
        include_latest_sent_km=False,
        lex_svd_dim=0,
    ),
    "sent_256": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
    ),
    "sent_256_lex_128": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=128,
    ),
    "sent_256_num_128": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
    ),
    "sent_256_num_128_lex_64": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=64,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
    ),
    "sent_256_num_128_lex_128": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=128,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
    ),
    "sent_256_num_128_tfidf_192": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=192,
        lex_tfidf_max_corr=0.60,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
    ),
    "sent_256_num_128_tfidf_256": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=256,
        lex_tfidf_max_corr=0.65,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
    ),
    "multimodal_presence_2026-12-09": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=192,
        lex_tfidf_max_corr=0.60,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
        include_presence_features=True,
        always_include_note_meta=True,
        note_timeline_day_from_index=True,
    ),
    # multimodal_presence_2026-12-09 with lossless 64-token clause-aware note chunks
    # (the prior rounds from round 1).
    "multimodal_presence_chunks64_2026-12-10": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=192,
        lex_tfidf_max_corr=0.60,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
        include_presence_features=True,
        always_include_note_meta=True,
        note_timeline_day_from_index=True,
        note_chunk_tokens=64,
    ),
    # Canonical undated lossless 64-token rich multimodal presence feature configuration:
    # every 64-token chunk of every note (cap 2,048 units per patient, fail closed below 95%
    # retention for 90% of a cohort's patients), chunks in the note stream for learned pooling
    # within each note, and the 15-type canonical note vocabulary.
    "multimodal_presence": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=192,
        lex_tfidf_max_corr=0.60,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
        max_sentences=2048,
        include_presence_features=True,
        always_include_note_meta=True,
        note_timeline_day_from_index=True,
        note_chunk_tokens=64,
        note_type_vocab="contract_2026-12-11",
        note_chunk_stream=True,
        min_chunk_retention=0.95,
    ),
    # Archived dated alias of multimodal_presence (retained for round-1 checkpoints & tests).
    "multimodal_presence_chunks64_rich_2026-12-11": ExplicitFeatureConfig(
        include_nadir_peak=False,
        icd_svd_dim=0,
        sent_km_k=256,
        include_latest_sent_km=False,
        lex_svd_dim=0,
        lex_tfidf_dim=192,
        lex_tfidf_max_corr=0.60,
        lex_tfidf_cand_vocab=1500,
        num_km_k=128,
        num_km_tau=0.70,
        use_balanced_sentences=True,
        max_sentences=2048,
        include_presence_features=True,
        always_include_note_meta=True,
        note_timeline_day_from_index=True,
        note_chunk_tokens=64,
        note_type_vocab="contract_2026-12-11",
        note_chunk_stream=True,
        min_chunk_retention=0.95,
    ),
    "explicit_temp128": ExplicitFeatureConfig(
        include_nadir_peak=True,
        icd_svd_dim=64,
        sent_km_k=128,
        include_latest_sent_km=True,
        lex_svd_dim=0,
    ),
    "explicit_full": ExplicitFeatureConfig(
        include_nadir_peak=True,
        icd_svd_dim=64,
        sent_km_k=256,
        include_latest_sent_km=True,
        lex_svd_dim=128,
    ),
}


def nadir_peak_features(row: dict) -> list[float]:
    """Extract 153-d min/max/delta trajectory features with genuine NaNs for missing panels."""
    feats: list[float] = []
    lab_series = {name: [] for name in LAB_NAMES}
    for panel in row.get("labs") or ():
        for item in panel.get("results") or ():
            name = item.get("component")
            val = item.get("value")
            if name in lab_series and val is not None and item.get("unit") == LAB_UNITS[name]:
                lab_series[name].append(_numeric(val, *LAB_SCALES[name]))
    for name in LAB_NAMES:
        vs = lab_series[name]
        feats.extend([min(vs), max(vs), vs[-1] - vs[0]] if vs else [float("nan")] * 3)

    vit_series = {name: [] for name in VITAL_SCALES}
    for vit in row.get("vitals") or ():
        for name, scale in VITAL_SCALES.items():
            if vit.get(name) is not None:
                vit_series[name].append(_numeric(vit[name], *scale))
    for name in VITAL_SCALES:
        vs = vit_series[name]
        feats.extend([min(vs), max(vs), vs[-1] - vs[0]] if vs else [float("nan")] * 3)

    pro_series = {item: [] for item in PRO_ITEMS}
    for form in row.get("pros") or ():
        if str(form.get("instrument", PRO_INSTRUMENT)) != PRO_INSTRUMENT:
            continue
        if form.get("recall_days", RECALL_DAYS) != RECALL_DAYS:
            continue
        for resp in form.get("responses") or ():
            key = (resp.get("symptom"), resp.get("attribute"))
            sc = resp.get("score")
            if key in pro_series and sc is not None:
                pro_series[key].append(float(sc) / 4.0)
    for item in PRO_ITEMS:
        vs = pro_series[item]
        feats.extend([min(vs), max(vs), vs[-1] - vs[0]] if vs else [float("nan")] * 3)
    return feats


def encounter_code_vector(row: dict) -> list[float]:
    """Hashed log1p encounter ICD/CPT/setting bucket counts (``CODE_BUCKETS`` dims)."""
    counts = [0.0] * CODE_BUCKETS
    for enc in row.get("encounters") or ():
        for cid in encounter_codes(enc):
            counts[cid] += 1.0
    return [math.log1p(c) if c else 0.0 for c in counts]


def _nadir_peak_feature_names() -> list[str]:
    names: list[str] = []
    for name in LAB_NAMES:
        names.extend([f"lab_{name}_min", f"lab_{name}_max", f"lab_{name}_delta"])
    for name in VITAL_SCALES:
        names.extend([f"vital_{name}_min", f"vital_{name}_max", f"vital_{name}_delta"])
    for sym, attr in PRO_ITEMS:
        names.extend([f"pro_{sym}_{attr}_min", f"pro_{sym}_{attr}_max", f"pro_{sym}_{attr}_delta"])
    return names


@torch.no_grad()
def encode_cohort_sentences(
    rows: list[dict],
    backbone,
    tokenizer,
    device: str | torch.device,
    *,
    batch_size: int = 256,
    max_length: int = 96,
    include_latest: bool = True,
) -> tuple[SentenceBatch, SentenceBatch | None]:
    """Embed deduplicated note sentences with a frozen clinical encoder (eval mode, zero leakage)."""
    dev = torch.device(device)
    per_pat_all = [note_sentences(row.get("notes") or ()) for row in rows]
    per_pat_latest = (
        [note_sentences([row["notes"][-1]]) if (row.get("notes") or ()) else [] for row in rows]
        if include_latest
        else None
    )
    uniq_set = {s for sents in per_pat_all for s in sents}
    if per_pat_latest is not None:
        uniq_set.update(s for sents in per_pat_latest for s in sents)
    uniq_texts = tuple(sorted(uniq_set))
    hidden_size = int(backbone.config.hidden_size)
    if not uniq_texts:
        empty = SentenceBatch(
            unique_embs=torch.empty((0, hidden_size), device=dev, dtype=torch.float32),
            flat_idx=torch.empty((0,), device=dev, dtype=torch.long),
            patient_ids=torch.empty((0,), device=dev, dtype=torch.long),
            num_patients=len(rows),
            unique_texts=(),
        )
        return empty, (empty if include_latest else None)

    is_bidir = getattr(backbone.config, "model_type", "") in _BIDIRECTIONAL_MODELS
    accepts_use_cache = "use_cache" in inspect.signature(backbone.forward).parameters
    limit = int(getattr(backbone.config, "max_position_embeddings", max_length))
    eff_len = min(max_length, limit)

    text_to_id = {text: idx for idx, text in enumerate(uniq_texts)}
    order = sorted(range(len(uniq_texts)), key=lambda i: (len(uniq_texts[i]), uniq_texts[i]))
    unique_embs = torch.empty((len(uniq_texts), hidden_size), device=dev, dtype=torch.float32)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    for start in range(0, len(order), batch_size):
        batch_order = order[start : start + batch_size]
        batch_texts = [uniq_texts[i] for i in batch_order]
        enc = tokenizer(
            batch_texts,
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
            pooled = hidden[torch.arange(len(batch_texts), device=dev), last_pos]
        pooled = F.normalize(pooled, p=2, dim=-1)
        unique_embs[torch.tensor(batch_order, device=dev, dtype=torch.long)] = pooled

    def _build(per_pat):
        f_idx, p_ids = [], []
        for p_idx, sents in enumerate(per_pat):
            for s in sents:
                f_idx.append(text_to_id[s])
                p_ids.append(p_idx)
        return SentenceBatch(
            unique_embs=unique_embs,
            flat_idx=torch.tensor(f_idx, device=dev, dtype=torch.long),
            patient_ids=torch.tensor(p_ids, device=dev, dtype=torch.long),
            num_patients=len(rows),
            unique_texts=uniq_texts,
        )

    sb_all = _build(per_pat_all)
    sb_latest = _build(per_pat_latest).compact() if per_pat_latest is not None else None
    return sb_all, sb_latest


def slice_sentence_batch(sb: SentenceBatch, start: int, end: int) -> SentenceBatch:
    """Slice a ``SentenceBatch`` to patient index range ``[start, end)`` without leakage."""
    mask = (sb.patient_ids >= start) & (sb.patient_ids < end)
    sub_flat = sb.flat_idx[mask]
    sub_pat = sb.patient_ids[mask] - start
    if len(sub_flat) == 0:
        return SentenceBatch(
            unique_embs=sb.unique_embs.new_empty((0, sb.unique_embs.shape[1])),
            flat_idx=sub_flat,
            patient_ids=sub_pat,
            num_patients=end - start,
            unique_texts=(),
        )
    used_uniq, inv = torch.unique(sub_flat, sorted=True, return_inverse=True)
    return SentenceBatch(
        unique_embs=sb.unique_embs[used_uniq.to(sb.unique_embs.device)],
        flat_idx=inv,
        patient_ids=sub_pat,
        num_patients=end - start,
        unique_texts=(),
    )


@dataclass
class PrecomputedCohortFeatures:
    """Per-patient raw features computed once per cohort for fast multi-preset evaluation."""

    x_struct: torch.Tensor  # (N, 220) float32
    x_nadir_peak: torch.Tensor | None  # (N, 153) float32 with genuine NaNs
    code_raw: torch.Tensor | None  # (N, CODE_BUCKETS) float32
    lex_raw: torch.Tensor | None  # (N, LEX_BUCKETS) float32
    sb_all: SentenceBatch | None
    sb_latest: SentenceBatch | None
    nb: NumberMentionBatch | None = None
    note_stream: NoteNumericStreamData | None = None
    x_note_meta: torch.Tensor | None = None  # optional (N, 16) or (N, 26) timeline(+cadence) meta
    note_ngrams: list[Counter[str]] | None = None  # optional per-patient 1-2gram counts for clinical TF-IDF
    x_presence: torch.Tensor | None = None  # optional (N, 64) within-modality + cross-modal presence
    unit_counts: torch.Tensor | None = None  # optional (N, 2) int64 (kept, total) note units per patient


@torch.no_grad()
def precompute_cohort_raw_features(
    rows: list[dict],
    device: str | torch.device,
    *,
    backbone=None,
    tokenizer=None,
    need_nadir_peak: bool = True,
    need_icd: bool = True,
    need_lex: bool = True,
    need_tfidf: bool = False,
    need_sent: bool = True,
    need_latest_sent: bool = True,
    need_num: bool = False,
    need_note_stream: bool = False,
    need_note_meta: bool = False,
    need_note_cadence: bool = False,
    need_presence: bool = False,
    note_day_from_index: bool = False,
    balanced_sentences: bool = False,
    max_sentences: int = 320,
    sent_batch_size: int = 256,
    sent_max_length: int = 96,
    note_chunk_tokens: int = 0,
    note_type_vocab: str = "",
    note_chunk_stream: bool = False,
    need_unit_counts: bool = False,
    undated_note_days: str = "error",
    strip_day_markers: bool = False,
) -> PrecomputedCohortFeatures:
    """Precompute row-independent raw patient representations on ``device``.

    ``note_type_vocab`` selects the rich note timeline and puts note types in the note
    stream, ``note_chunk_stream`` the unit embeddings, and ``need_unit_counts`` records each
    patient's ``(kept, total)`` units (see :class:`ExplicitFeatureConfig`).
    ``strip_day_markers`` removes a leading ``[Day N]`` marker from every note's text before any
    text feature reads it (``note_types.strip_note_day_markers``; heldout_bench headers, which no
    training corpus carries: the day comes from ``day_from_index``).
    ``undated_note_days`` is ``note_numbers.compute_note_days``'s ``undated`` policy for every
    reader of note days (the note encoder and the note timeline and cadence columns):
    ``"error"`` refuses a patient with a note without a usable day, ``"synthetic_spacing"``
    gives such notes the 30-day fill, for callers that flag the results.
    """
    dev = torch.device(device)
    if strip_day_markers:
        from .note_types import strip_note_day_markers

        rows = strip_note_day_markers(rows)
    x_struct = torch.from_numpy(
        np.asarray([patient_summary_vector(r) for r in rows], dtype=np.float32)
    ).to(dev)
    x_presence = (
        torch.from_numpy(
            np.asarray([patient_presence_vector(r) for r in rows], dtype=np.float32)
        ).to(dev)
        if need_presence
        else None
    )
    x_np = (
        torch.from_numpy(np.asarray([nadir_peak_features(r) for r in rows], dtype=np.float32)).to(
            dev
        )
        if need_nadir_peak
        else None
    )
    code_raw = (
        torch.from_numpy(np.asarray([encounter_code_vector(r) for r in rows], dtype=np.float32)).to(
            dev
        )
        if need_icd
        else None
    )
    lex_raw = (
        torch.from_numpy(
            np.asarray(
                [note_lexical_vector(r.get("notes") or ()) for r in rows], dtype=np.float32
            )
        ).to(dev)
        if need_lex
        else None
    )
    note_ngrams = (
        [patient_clinical_ngrams(r.get("notes") or ()) for r in rows] if need_tfidf else None
    )

    sb_all = sb_latest = None
    nb = None
    note_stream = None
    unit_counts_list: list[tuple[int, int]] | None = [] if need_unit_counts else None
    extra_encode = {}
    if note_chunk_stream or note_type_vocab or need_unit_counts:
        extra_encode = {
            "need_chunk_stream": bool(note_chunk_stream),
            "need_note_types": bool(note_type_vocab),
            "unit_counts_out": unit_counts_list,
        }
    if need_num or need_note_stream or balanced_sentences or note_chunk_tokens > 0:
        if backbone is None or tokenizer is None:
            raise ValueError(
                "backbone and tokenizer are required when need_num/need_note_stream/balanced_sentences=True"
            )
        sb_all, sb_latest, nb, note_stream = encode_cohort_notes_and_numbers(
            rows,
            backbone,
            tokenizer,
            dev,
            need_sent=need_sent,
            need_latest_sent=need_sent and need_latest_sent,
            need_num=need_num,
            need_note_stream=need_note_stream,
            balanced_sentences=balanced_sentences,
            max_sentences=max_sentences,
            batch_size=sent_batch_size,
            max_length=sent_max_length,
            note_chunk_tokens=note_chunk_tokens,
            undated_note_days=undated_note_days,
            **extra_encode,
        )
    elif need_sent:
        if backbone is None or tokenizer is None:
            raise ValueError("backbone and tokenizer are required when need_sent=True")
        sb_all, sb_latest = encode_cohort_sentences(
            rows,
            backbone,
            tokenizer,
            dev,
            batch_size=sent_batch_size,
            max_length=sent_max_length,
            include_latest=need_latest_sent,
        )

    x_note_meta = None
    if need_note_meta and note_type_vocab:
        from .note_types import (
            extract_rich_note_timeline,
            extract_rich_note_timeline_and_cadence,
        )

        if need_note_cadence:
            if nb is not None and len(nb.patient_ids) > 0:
                m_counts = (
                    torch.bincount(nb.patient_ids.to("cpu", dtype=torch.long), minlength=len(rows)).tolist()
                )
            else:
                m_counts = [0] * len(rows)
            meta_rows = [
                extract_rich_note_timeline_and_cadence(
                    r.get("notes") or (), numeric_mention_count=m_counts[i], undated_note_days=undated_note_days
                )
                for i, r in enumerate(rows)
            ]
        else:
            meta_rows = [
                extract_rich_note_timeline(r.get("notes") or (), undated_note_days=undated_note_days) for r in rows
            ]
        x_note_meta = torch.from_numpy(np.asarray(meta_rows, dtype=np.float32)).to(dev)
    elif need_note_meta:
        from .mmai_v23 import (
            extract_note_timeline_and_cadence_features,
            extract_note_timeline_features,
        )

        if need_note_cadence:
            if nb is not None and len(nb.patient_ids) > 0:
                m_counts = (
                    torch.bincount(nb.patient_ids.to("cpu", dtype=torch.long), minlength=len(rows))
                    .tolist()
                )
            else:
                m_counts = [0] * len(rows)
            x_note_meta = torch.from_numpy(
                np.asarray(
                    [
                        extract_note_timeline_and_cadence_features(
                            r.get("notes") or (),
                            numeric_mention_count=m_counts[i],
                            use_day_from_index=note_day_from_index,
                            undated_note_days=undated_note_days,
                        )
                        for i, r in enumerate(rows)
                    ],
                    dtype=np.float32,
                )
            ).to(dev)
        else:
            x_note_meta = torch.from_numpy(
                np.asarray(
                    [
                        extract_note_timeline_features(
                            r.get("notes") or (),
                            use_day_from_index=note_day_from_index,
                            undated_note_days=undated_note_days,
                        )
                        for r in rows
                    ],
                    dtype=np.float32,
                )
            ).to(dev)

    return PrecomputedCohortFeatures(
        x_struct=x_struct,
        x_nadir_peak=x_np,
        code_raw=code_raw,
        lex_raw=lex_raw,
        sb_all=sb_all,
        sb_latest=sb_latest,
        nb=nb,
        note_stream=note_stream,
        x_note_meta=x_note_meta,
        note_ngrams=note_ngrams,
        x_presence=x_presence,
        unit_counts=(
            torch.tensor(unit_counts_list, dtype=torch.long).reshape(-1, 2)
            if unit_counts_list is not None and len(unit_counts_list) == len(rows)
            else None
        ),
    )


@torch.no_grad()
def assemble_explicit_features_from_precomputed(
    pre: PrecomputedCohortFeatures,
    ctx_start: int,
    ctx_end: int,
    q_start: int,
    q_end: int,
    cfg: ExplicitFeatureConfig,
    *,
    include_struct: bool = True,
    bootstrap_rows: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Assemble strictly context-fitted explicit multimodal features ``(X_ctx, X_q, names)``.

    With ``cfg.min_chunk_retention > 0`` it fails closed (``ValueError``) unless the context
    and query patients' unit retention passes :func:`note_numbers.check_chunk_retention`.
    """
    if cfg.min_chunk_retention > 0.0:
        if pre.unit_counts is None:
            raise ValueError(
                "min_chunk_retention > 0 needs per-patient unit counts (precompute with need_unit_counts=True)"
            )
        counts = torch.cat([pre.unit_counts[ctx_start:ctx_end], pre.unit_counts[q_start:q_end]], dim=0)
        check_chunk_retention(counts, cfg.min_chunk_retention, cap=cfg.max_sentences)
    ctx_parts: list[torch.Tensor] = []
    q_parts: list[torch.Tensor] = []
    names: list[str] = []

    if include_struct:
        ctx_parts.append(pre.x_struct[ctx_start:ctx_end])
        q_parts.append(pre.x_struct[q_start:q_end])
        names.extend(f"struct_{i}" for i in range(pre.x_struct.shape[1]))

        if cfg.include_presence_features:
            if pre.x_presence is None:
                raise ValueError("PrecomputedCohortFeatures missing x_presence")
            ctx_parts.append(pre.x_presence[ctx_start:ctx_end])
            q_parts.append(pre.x_presence[q_start:q_end])
            names.extend(patient_presence_feature_names())

        if cfg.include_nadir_peak:
            if pre.x_nadir_peak is None:
                raise ValueError("PrecomputedCohortFeatures missing x_nadir_peak")
            ctx_parts.append(pre.x_nadir_peak[ctx_start:ctx_end])
            q_parts.append(pre.x_nadir_peak[q_start:q_end])
            names.extend(_nadir_peak_feature_names())

        if cfg.icd_svd_dim > 0:
            if pre.code_raw is None:
                raise ValueError("PrecomputedCohortFeatures missing code_raw")
            c_raw = pre.code_raw[ctx_start:ctx_end]
            q_raw = pre.code_raw[q_start:q_end]
            mu, basis, rms = _fit_lexical_basis(c_raw, cfg.icd_svd_dim)
            z_c = ((c_raw - mu) @ basis) / rms
            z_q = ((q_raw - mu) @ basis) / rms
            ctx_parts.append(z_c)
            q_parts.append(z_q)
            names.extend(f"icd_svd_{i}" for i in range(z_c.shape[1]))

    if cfg.sent_km_k > 0:
        if pre.sb_all is None:
            raise ValueError("PrecomputedCohortFeatures missing sb_all")
        ctx_sb = slice_sentence_batch(pre.sb_all, ctx_start, ctx_end)
        q_sb = slice_sentence_batch(pre.sb_all, q_start, q_end)
        # The rich preset's long records score sentences in blocks (same values, bounded memory).
        block = MAXSIM_BLOCK if cfg.note_chunk_stream else 0
        centroids, _, _ = _fit_sentence_concepts(
            ctx_sb, cfg.sent_km_k, maxsim_block=block, bootstrap_rows=bootstrap_rows
        )
        if centroids is not None and len(centroids) > 0:
            s_c = _project_sentence_maxsim(ctx_sb, centroids, block=block)
            s_q = _project_sentence_maxsim(q_sb, centroids, block=block)
            ctx_parts.append(s_c)
            q_parts.append(s_q)
            names.extend(f"sent_all_km_{i}" for i in range(s_c.shape[1]))
            if cfg.include_latest_sent_km:
                if pre.sb_latest is None:
                    raise ValueError("PrecomputedCohortFeatures missing sb_latest")
                ctx_lat = slice_sentence_batch(pre.sb_latest, ctx_start, ctx_end)
                q_lat = slice_sentence_batch(pre.sb_latest, q_start, q_end)
                sl_c = _project_sentence_maxsim(ctx_lat, centroids, block=block)
                sl_q = _project_sentence_maxsim(q_lat, centroids, block=block)
                ctx_parts.append(sl_c)
                q_parts.append(sl_q)
                names.extend(f"sent_latest_km_{i}" for i in range(sl_c.shape[1]))
                del ctx_lat, q_lat
        # Release the indexed embedding tables before slicing the number tables.
        del ctx_sb, q_sb

    if cfg.num_km_k > 0:
        if pre.nb is None:
            raise ValueError("PrecomputedCohortFeatures missing nb (NumberMentionBatch)")
        ctx_nb = slice_number_mention_batch(pre.nb, ctx_start, ctx_end)
        q_nb = slice_number_mention_batch(pre.nb, q_start, q_end)
        n_c, n_q = fit_and_project_num_km(
            ctx_nb, q_nb, cfg.num_km_k, tau=cfg.num_km_tau, bootstrap_rows=bootstrap_rows,
            **({"gather_chunks": True} if cfg.note_chunk_stream else {}),
        )
        ctx_parts.append(n_c)
        q_parts.append(n_q)
        names.extend(f"num_km_{i}" for i in range(n_c.shape[1]))
        del ctx_nb, q_nb

    if cfg.lex_svd_dim > 0:
        if pre.lex_raw is None:
            raise ValueError("PrecomputedCohortFeatures missing lex_raw")
        c_raw = pre.lex_raw[ctx_start:ctx_end]
        q_raw = pre.lex_raw[q_start:q_end]
        mu, basis, rms = _fit_lexical_basis(c_raw, cfg.lex_svd_dim)
        z_c = ((c_raw - mu) @ basis) / rms
        z_q = ((q_raw - mu) @ basis) / rms
        ctx_parts.append(z_c)
        q_parts.append(z_q)
        names.extend(f"lex_svd_{i}" for i in range(z_c.shape[1]))

    if cfg.lex_tfidf_dim > 0:
        if pre.note_ngrams is None:
            raise ValueError("PrecomputedCohortFeatures missing note_ngrams (need_tfidf=True)")
        tf_c, tf_q, tf_names = extract_dedup_tfidf_features(
            pre.note_ngrams[ctx_start:ctx_end],
            pre.note_ngrams[q_start:q_end],
            pre.x_struct.device,
            max_cols=cfg.lex_tfidf_dim,
            max_corr=cfg.lex_tfidf_max_corr,
            cand_vocab=cfg.lex_tfidf_cand_vocab,
            bootstrap_rows=bootstrap_rows,
        )
        ctx_parts.append(tf_c)
        q_parts.append(tf_q)
        names.extend(tf_names)

    if (cfg.always_include_note_meta or not include_struct) and pre.x_note_meta is not None:
        ctx_parts.append(pre.x_note_meta[ctx_start:ctx_end])
        q_parts.append(pre.x_note_meta[q_start:q_end])
        names.extend(f"note_meta_{i}" for i in range(pre.x_note_meta.shape[1]))

    if not ctx_parts:
        dev = pre.x_struct.device
        return (
            torch.empty((ctx_end - ctx_start, 0), device=dev, dtype=torch.float32),
            torch.empty((q_end - q_start, 0), device=dev, dtype=torch.float32),
            names,
        )
    X_ctx = torch.cat(ctx_parts, dim=1)
    X_q = torch.cat(q_parts, dim=1)
    return X_ctx, X_q, names


def feature_cfg_encode_kwargs(cfg: ExplicitFeatureConfig) -> dict:
    """The :func:`precompute_cohort_raw_features` arguments a config's rich fields add (empty for
    every config without them, so earlier presets call it exactly as before)."""
    out: dict = {}
    if cfg.note_type_vocab:
        # The rich vocabulary's records are read without heldout_bench's [Day N] note headers,
        # as the training corpora (rich records, mmai_v23) are written.
        out["note_type_vocab"] = cfg.note_type_vocab
        out["strip_day_markers"] = True
    if cfg.note_chunk_stream:
        out["note_chunk_stream"] = True
    if cfg.min_chunk_retention > 0.0:
        out["need_unit_counts"] = True
    return out


@torch.no_grad()
def extract_explicit_features_and_stream(
    context_rows: list[dict],
    query_rows: list[dict],
    backbone,
    tokenizer,
    device: str | torch.device,
    cfg: ExplicitFeatureConfig = ExplicitFeatureConfig(),
    *,
    need_note_stream: bool = False,
    include_struct: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[str], NoteNumericStreamData | None]:
    """Extract strictly context-fitted explicit features plus optional ``NoteNumericStreamData``."""
    all_rows = list(context_rows) + list(query_rows)
    n_ctx = len(context_rows)
    n_tot = len(all_rows)
    pre = precompute_cohort_raw_features(
        all_rows,
        device,
        backbone=backbone,
        tokenizer=tokenizer,
        need_nadir_peak=include_struct and cfg.include_nadir_peak,
        need_icd=include_struct and cfg.icd_svd_dim > 0,
        need_lex=cfg.lex_svd_dim > 0,
        need_tfidf=cfg.lex_tfidf_dim > 0,
        need_sent=cfg.sent_km_k > 0,
        need_latest_sent=cfg.sent_km_k > 0 and cfg.include_latest_sent_km,
        need_num=cfg.num_km_k > 0,
        need_note_stream=need_note_stream,
        need_note_meta=(not include_struct) or cfg.always_include_note_meta,
        need_note_cadence=cfg.include_presence_features,
        need_presence=include_struct and cfg.include_presence_features,
        note_day_from_index=cfg.note_timeline_day_from_index,
        balanced_sentences=cfg.use_balanced_sentences,
        max_sentences=cfg.max_sentences,
        sent_batch_size=cfg.sent_batch_size,
        sent_max_length=cfg.sent_max_length,
        note_chunk_tokens=cfg.note_chunk_tokens,
        **feature_cfg_encode_kwargs(cfg),
    )
    X_ctx, X_q, names = assemble_explicit_features_from_precomputed(
        pre, 0, n_ctx, n_ctx, n_tot, cfg, include_struct=include_struct
    )
    return X_ctx, X_q, names, pre.note_stream


@torch.no_grad()
def extract_explicit_features(
    context_rows: list[dict],
    query_rows: list[dict],
    backbone,
    tokenizer,
    device: str | torch.device,
    cfg: ExplicitFeatureConfig = ExplicitFeatureConfig(),
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Extract strictly context-fitted explicit multimodal features for ``(context_rows, query_rows)``."""
    X_ctx, X_q, names, _ = extract_explicit_features_and_stream(
        context_rows,
        query_rows,
        backbone,
        tokenizer,
        device,
        cfg,
        need_note_stream=False,
        include_struct=True,
    )
    return X_ctx, X_q, names


# ==============================================================================
# 2. TRAINABLE LIGHTWEIGHT STRUCTURED TEMPORAL ENCODER (NO BERT BACKPROP!)
# ==============================================================================
@dataclass(frozen=True)
class MultimodalPFNConfig:
    """Configuration for the ``MultimodalTabularPFN`` hybrid multimodal model.

    ``note_chunk_pooling`` pools each note's unit embeddings (the note stream's chunk stream)
    with a learned attention score, zero-initialized so the first step equals the mean
    pooling of the cached note embeddings; notes without units keep their cached embedding.
    ``note_type_embedding`` adds a zero-initialized embedding of each note's canonical type
    (``note_types``) to its token. Both need ``enable_note_numeric_stream``; their defaults
    keep every earlier checkpoint unchanged.
    """

    learned_temporal_dim: int = 24
    event_width: int = 128
    event_layers: int = 2
    event_heads: int = 4
    temporal_chunk_size: int = 1024
    always_screen_learned_cols: bool = True
    enable_note_numeric_stream: bool = False
    note_hidden_dim: int = 384
    note_numeric_queries: int = 8
    note_numeric_frequencies: int = HTR_NUMBER_FREQUENCIES
    enable_text_adapter: bool = False
    text_adapter_bottleneck: int = 192
    enable_presence_features: bool = False
    cross_modal_clock_dim: int = 3
    freeze_tabular_head: bool = False
    freeze_cate_gates: bool = False
    note_chunk_pooling: bool = False
    note_type_embedding: bool = False

    def __post_init__(self):
        if self.learned_temporal_dim < 0:
            raise ValueError("learned_temporal_dim must be non-negative")
        if (self.note_chunk_pooling or self.note_type_embedding) and not self.enable_note_numeric_stream:
            raise ValueError("note_chunk_pooling and note_type_embedding require enable_note_numeric_stream=True")
        if self.cross_modal_clock_dim not in (3, 4):
            raise ValueError("cross_modal_clock_dim must be 3 or 4")
        if self.enable_text_adapter and not self.enable_note_numeric_stream:
            raise ValueError("enable_text_adapter requires enable_note_numeric_stream=True")
        if self.learned_temporal_dim > 0:
            if min(self.event_width, self.event_layers, self.event_heads, self.temporal_chunk_size) < 1:
                raise ValueError("Invalid StructuredTemporalEncoder dimensions")
            if self.event_width % self.event_heads != 0:
                raise ValueError("event_width must be divisible by event_heads")
            if self.enable_note_numeric_stream and min(
                self.note_hidden_dim, self.note_numeric_queries, self.note_numeric_frequencies
            ) < 1:
                raise ValueError("Invalid note numeric stream dimensions")
            if self.enable_text_adapter and self.text_adapter_bottleneck < 1:
                raise ValueError("text_adapter_bottleneck must be positive")


def _raw_within_deltas(days: list[float]) -> list[float]:
    """Raw consecutive inter-event day gaps within a single sorted modality."""
    if not days:
        return []
    out = [0.0]
    for i in range(1, len(days)):
        out.append(max(0.0, float(days[i]) - float(days[i - 1])))
    return out


class _ResidualEmbeddingAdapter(nn.Module):
    """Zero-initialized residual MLP adapting frozen TinyOncBERT embeddings without BERT backprop.

    Initialized to an exact identity map (``fc2`` weight and bias zeroed) so warm-starting from
    an existing temporal encoder preserves step-0 behavior bit-for-bit while allowing end-to-end
    specialization of per-note and numeric-anchor clinical representations.
    """

    def __init__(self, dim: int, bottleneck: int = 192):
        super().__init__()
        self.norm = nn.LayerNorm(int(dim))
        self.fc1 = nn.Linear(int(dim), int(bottleneck))
        self.fc2 = nn.Linear(int(bottleneck), int(dim))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class StructuredTemporalEncoder(nn.Module):
    """Lightweight trainable cross-modal encoder over structured modalities & the note-numeric stream.

    Encodes timestamped ``labs``, ``vitals``, ``encounters``, and ``pros`` (and, when
    ``enable_note_numeric_stream=True``, chronological clinical notes enriched with HTR's
    zero-initialized ``ChunkNumberSummary`` and optional residual embedding adapter layers) via
    ``EventTransformer`` + ``CrossModalTimeline``, projecting to ``learned_temporal_dim`` strictly
    finite columns that append cleanly alongside unmixed explicit multimodal columns.

    When ``enable_presence_features=True``, each modality's ``_SummaryProjector`` receives its
    within-modality burstiness/cadence/dropoff features (plus acute-encounter and note-cadence stats),
    and the 16-d ``cross_modal_presence_vector`` is concatenated before ``out_proj``. When
    ``cross_modal_clock_dim == 4``, ``CrossModalTimeline`` computes a true 4-d cross-modal
    inter-event clock after chronological sorting across all modalities.
    """

    def __init__(self, cfg: MultimodalPFNConfig):
        super().__init__()
        self.cfg = cfg
        self.has_note_numeric = bool(cfg.enable_note_numeric_stream)
        self.has_text_adapter = bool(cfg.enable_note_numeric_stream and cfg.enable_text_adapter)
        self.has_presence = bool(cfg.enable_presence_features)
        self.has_chunk_pooling = bool(cfg.enable_note_numeric_stream and cfg.note_chunk_pooling)
        self.has_note_type_embedding = bool(cfg.enable_note_numeric_stream and cfg.note_type_embedding)
        self.cross_modal_clock_dim = int(cfg.cross_modal_clock_dim)
        width = cfg.event_width
        ev_cfg = SimpleNamespace(
            event_width=width,
            event_layers=cfg.event_layers,
            heads=cfg.event_heads,
        )

        pres_add = MODALITY_PRESENCE_SIZE if self.has_presence else 0
        enc_pres_add = (
            MODALITY_PRESENCE_SIZE + ACUTE_ENCOUNTER_PRESENCE_SIZE if self.has_presence else 0
        )

        self.labs = nn.Linear(LAB_INPUT_SIZE, width)
        self.extra_labs = nn.Embedding(EXTRA_LAB_BUCKETS, width)
        self.extra_lab_scale = nn.Linear(1, width)
        self.lab_summary = _SummaryProjector(LAB_SUMMARY_SIZE + pres_add, width)

        self.vitals = nn.Linear(VITAL_INPUT_SIZE, width)
        self.vital_summary = _SummaryProjector(VITAL_SUMMARY_SIZE + pres_add, width)

        self.codes = nn.EmbeddingBag(CODE_BUCKETS, width, mode="mean")
        self.code_count = nn.Linear(1, width)
        self.encounter_summary = _SummaryProjector(ENCOUNTER_SUMMARY_SIZE + enc_pres_add, width)

        self.pros = nn.Linear(PRO_INPUT_SIZE, width)
        self.extra_pros = nn.Embedding(EXTRA_PRO_BUCKETS, width)
        self.extra_pro_scale = nn.Linear(1, width)
        self.pro_summary = _SummaryProjector(PRO_SUMMARY_SIZE + pres_add, width)

        # One encoder per structured modality; the attribute name ``streams`` is part of every
        # checkpoint's state-dict keys.
        self.streams = nn.ModuleDict(
            {name: EventTransformer(ev_cfg, num_queries=1) for name in STRUCTURED_MODALITIES}
        )
        n_modalities = len(STRUCTURED_MODALITIES)
        if self.has_note_numeric:
            if self.has_text_adapter:
                self.note_text_adapter = _ResidualEmbeddingAdapter(
                    int(cfg.note_hidden_dim), int(cfg.text_adapter_bottleneck)
                )
                self.num_anchor_adapter = _ResidualEmbeddingAdapter(
                    int(cfg.note_hidden_dim), int(cfg.text_adapter_bottleneck)
                )
            self.note_proj = nn.Linear(int(cfg.note_hidden_dim), width)
            self.note_number_summary = ChunkNumberSummary(
                hidden_dim=int(cfg.note_hidden_dim),
                model_dim=width,
                num_queries=int(cfg.note_numeric_queries),
                num_frequencies=int(cfg.note_numeric_frequencies),
            )
            self.note_num_stream = EventTransformer(ev_cfg, num_queries=1)
            note_sum_dim = 3 + (NOTE_CADENCE_SIZE if self.has_presence else 0)
            self.note_num_summary = _SummaryProjector(note_sum_dim, width)
            n_modalities += 1
        self.cross_modal = CrossModalTimeline(
            ev_cfg, n_modalities, clock_dim=self.cross_modal_clock_dim
        )

        in_dim = (n_modalities + 1) * width + (
            CROSS_MODAL_PRESENCE_SIZE if self.has_presence else 0
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Linear(width, cfg.learned_temporal_dim),
            nn.LayerNorm(cfg.learned_temporal_dim),
        )
        # Created last, so the modules above draw their initial weights exactly as before.
        if self.has_chunk_pooling:
            self.note_chunk_pool = nn.Linear(int(cfg.note_hidden_dim), 1)
            nn.init.zeros_(self.note_chunk_pool.weight)
            nn.init.zeros_(self.note_chunk_pool.bias)
        if self.has_note_type_embedding:
            from .note_types import NOTE_TYPES

            self.note_type_embed = nn.Embedding(len(NOTE_TYPES) + 1, width)  # index 0: unknown
            nn.init.zeros_(self.note_type_embed.weight)

    def _pool_note_chunks(self, ns: NoteNumericStreamData, total_notes: int, fallback: torch.Tensor) -> torch.Tensor:
        """Attention-pool each note's unit embeddings (zero-initialized score: the mean pooling)."""
        device = fallback.device
        # To the device as stored (float16, possibly from the host), then float32 there (exact)
        x = ns.chunk_embs.to(device).to(torch.float32)
        if x.numel() == 0:
            return fallback
        g = ns.chunk_note_idx.to(device=device, dtype=torch.long)
        score = self.note_chunk_pool(x).squeeze(-1).float()
        peak = torch.full((total_notes,), float("-inf"), device=device, dtype=torch.float32)
        peak = peak.scatter_reduce(0, g, score.detach(), reduce="amax", include_self=True)
        e = torch.exp(score - peak[g])
        denom = torch.zeros((total_notes,), device=device, dtype=torch.float32).index_add(0, g, e)
        w = e / denom[g]
        pooled = torch.zeros((total_notes, x.shape[1]), device=device, dtype=torch.float32)
        pooled = pooled.index_add(0, g, w.unsqueeze(-1) * x)
        pooled = F.normalize(pooled, p=2, dim=-1)
        has = (denom > 0).unsqueeze(-1)
        return torch.where(has, pooled, fallback.float()).to(dtype=fallback.dtype)

    def _extra_bag(self, extra_lists, embedding, value_proj):
        device = embedding.weight.device
        dtype = embedding.weight.dtype
        out = torch.zeros(len(extra_lists), embedding.embedding_dim, device=device, dtype=dtype)
        nonempty_rows = [i for i, pairs in enumerate(extra_lists) if pairs]
        if not nonempty_rows:
            return out
        flat_ids = []
        flat_vals = []
        counts = []
        for row_idx in nonempty_rows:
            pairs = extra_lists[row_idx]
            counts.append(len(pairs))
            for bucket, val in pairs:
                flat_ids.append(bucket)
                flat_vals.append(val)
        ids = torch.tensor(flat_ids, device=device, dtype=torch.long)
        vals = torch.tensor(flat_vals, device=device, dtype=dtype).unsqueeze(-1)
        item_vecs = embedding(ids) + value_proj(vals)
        for row_idx, chunk in zip(nonempty_rows, item_vecs.split(counts), strict=True):
            out[row_idx] = chunk.mean(dim=0)
        return out

    def _values(self, name: str, events: list[dict]) -> torch.Tensor:
        if not events:
            return self.labs.weight.new_empty(0, self.cfg.event_width)
        if name == "encounters":
            codes = [encounter_codes(e) for e in events]
            device = self.codes.weight.device
            ids = torch.tensor([i for bag in codes for i in bag], device=device, dtype=torch.long)
            offsets = torch.tensor([0] + [len(bag) for bag in codes[:-1]], device=device).cumsum(0)
            counts = self.code_count.weight.new_tensor([[math.log1p(len(bag))] for bag in codes])
            return self.codes(ids, offsets) + self.code_count(counts)
        if name == "labs":
            parsed = [lab_features(e, strict=False) for e in events]
            dense = self.labs(self.labs.weight.new_tensor([v for v, _ in parsed]))
            extra = self._extra_bag([x for _, x in parsed], self.extra_labs, self.extra_lab_scale)
            return dense + extra
        if name == "pros":
            parsed = [pro_features(e, strict=False) for e in events]
            dense = self.pros(self.pros.weight.new_tensor([v for v, _ in parsed]))
            extra = self._extra_bag([x for _, x in parsed], self.extra_pros, self.extra_pro_scale)
            return dense + extra
        return self.vitals(self.vitals.weight.new_tensor([vital_vector(e) for e in events]))

    def _modality_trajectory_residual(self, name: str, patient_events: list[list[dict]]) -> torch.Tensor:
        device = self.labs.weight.device
        dtype = self.labs.weight.dtype
        if name == "labs":
            vecs = [
                [*lab_modality_summary(s), *(modality_presence_stats(s) if self.has_presence else ())]
                for s in patient_events
            ]
            return self.lab_summary(torch.tensor(vecs, device=device, dtype=dtype)).unsqueeze(1)
        if name == "vitals":
            vecs = [
                [*vital_modality_summary(s), *(modality_presence_stats(s) if self.has_presence else ())]
                for s in patient_events
            ]
            return self.vital_summary(torch.tensor(vecs, device=device, dtype=dtype)).unsqueeze(1)
        if name == "encounters":
            vecs = [
                [
                    *encounter_modality_summary(s),
                    *(
                        [*modality_presence_stats(s), *acute_encounter_presence_stats(s)]
                        if self.has_presence
                        else ()
                    ),
                ]
                for s in patient_events
            ]
            return self.encounter_summary(torch.tensor(vecs, device=device, dtype=dtype)).unsqueeze(1)
        vecs = [
            [*pro_modality_summary(s), *(modality_presence_stats(s) if self.has_presence else ())]
            for s in patient_events
        ]
        return self.pro_summary(torch.tensor(vecs, device=device, dtype=dtype)).unsqueeze(1)

    def _encode_chunk(
        self,
        rows: list[dict] | None,
        note_stream: NoteNumericStreamData | None = None,
    ) -> torch.Tensor:
        if rows is not None:
            n_patients = len(rows)
        elif note_stream is not None:
            n_patients = note_stream.num_patients
        else:
            return self.labs.weight.new_empty((0, self.cfg.learned_temporal_dim), dtype=torch.float32)

        use_xm_clock4 = self.cross_modal_clock_dim == 4
        modality_summaries = []
        per_patient_tokens: list[list[torch.Tensor]] = [[] for _ in range(n_patients)]
        per_patient_days: list[list[float]] = [[] for _ in range(n_patients)]
        per_patient_within_deltas: list[list[float]] = [[] for _ in range(n_patients)]

        for modality_idx, (name, encoder) in enumerate(self.streams.items()):
            patient_events = (
                [row.get(name) or [] for row in rows] if rows is not None else [[] for _ in range(n_patients)]
            )
            lengths = [len(s) for s in patient_events]
            times = [t for events in patient_events for t in event_times(events)]
            flat_events = [event for events in patient_events for event in events]
            values = self._values(name, flat_events)
            encoded = encoder(values, times, lengths)
            traj = self._modality_trajectory_residual(name, patient_events)
            modality_summaries.append(encoded + traj)

            if flat_events:
                mod_vec = self.cross_modal.modality.weight[modality_idx]
                if use_xm_clock4:
                    aligned = values + mod_vec
                else:
                    time_vec = self.cross_modal.clock(values.new_tensor(times).reshape(-1, 3))
                    aligned = values + time_vec + mod_vec
                for p_idx, (chunk, events) in enumerate(
                    zip(aligned.split(lengths), patient_events, strict=True)
                ):
                    if len(events):
                        s_days = [float(e["day_from_index"]) for e in events]
                        per_patient_tokens[p_idx].append(chunk)
                        per_patient_days[p_idx].extend(s_days)
                        if use_xm_clock4:
                            per_patient_within_deltas[p_idx].extend(_raw_within_deltas(s_days))

        ns_eff: NoteNumericStreamData | None = None
        if self.has_note_numeric:
            device = self.labs.weight.device
            dtype = self.labs.weight.dtype
            ns_eff = (
                note_stream
                if note_stream is not None
                else NoteNumericStreamData.empty(n_patients, int(self.cfg.note_hidden_dim), device)
            )
            total_notes = int(len(ns_eff.note_embs))
            if total_notes > 0:
                note_in = ns_eff.note_embs.to(device).to(dtype)
                if self.has_chunk_pooling and ns_eff.chunk_embs is not None and ns_eff.chunk_note_idx is not None:
                    note_in = self._pool_note_chunks(ns_eff, total_notes, note_in)
                # Host streams keep mention embeddings in float16 (exact); converted on the device
                m_ctx_in = ns_eff.mention_ctx.to(device).to(dtype)
                if self.has_text_adapter:
                    note_in = self.note_text_adapter(note_in)
                    m_ctx_in = self.num_anchor_adapter(m_ctx_in)
                note_h = self.note_proj(note_in)
                num_delta = self.note_number_summary(
                    m_ctx_in.float(),
                    ns_eff.mention_vals.to(device=device),
                    ns_eff.mention_note_idx.to("cpu", dtype=torch.long),
                    total_notes,
                ).to(dtype=dtype)
                note_vals = note_h + num_delta
                if self.has_note_type_embedding:
                    if ns_eff.note_type_ids is not None and len(ns_eff.note_type_ids) == total_notes:
                        type_ids = ns_eff.note_type_ids.to(device=device, dtype=torch.long).clamp(min=-1) + 1
                    else:
                        type_ids = torch.zeros((total_notes,), device=device, dtype=torch.long)
                    note_vals = note_vals + self.note_type_embed(type_ids).to(dtype=note_vals.dtype)
                note_times_list = ns_eff.note_times.detach().cpu().tolist()
            else:
                note_vals = self.labs.weight.new_empty(0, self.cfg.event_width)
                note_times_list = []

            note_encoded = self.note_num_stream(note_vals, note_times_list, ns_eff.note_lengths)

            # Trajectory residual: [log1p(n_notes), log1p(n_numeric_mentions), recency] + optional 10-d cadence
            if total_notes > 0 and len(ns_eff.mention_note_idx) > 0:
                m_per_note = torch.bincount(
                    ns_eff.mention_note_idx.to("cpu", dtype=torch.long), minlength=total_notes
                ).tolist()
            else:
                m_per_note = [0] * total_notes
            sum_rows = []
            cursor = 0
            for n_len, d_list in zip(ns_eff.note_lengths, ns_eff.note_days, strict=True):
                n_m = sum(m_per_note[cursor : cursor + n_len]) if n_len > 0 else 0
                cursor += n_len
                recency = math.log1p(max(0.0, -float(d_list[-1]))) if d_list else 0.0
                row_s = [math.log1p(n_len), math.log1p(n_m), recency]
                if self.has_presence:
                    row_s.extend(note_cadence_stats([float(d) for d in d_list], numeric_mention_count=n_m))
                sum_rows.append(row_s)
            note_traj = self.note_num_summary(
                torch.tensor(sum_rows, device=device, dtype=dtype)
            ).unsqueeze(1)
            modality_summaries.append(note_encoded + note_traj)

            if total_notes > 0:
                mod_vec = self.cross_modal.modality.weight[len(STRUCTURED_MODALITIES)]
                if use_xm_clock4:
                    aligned_n = note_vals + mod_vec
                else:
                    time_vec = self.cross_modal.clock(ns_eff.note_times.to(device=device, dtype=dtype))
                    aligned_n = note_vals + time_vec + mod_vec
                for p_idx, (chunk, d_list) in enumerate(
                    zip(aligned_n.split(ns_eff.note_lengths), ns_eff.note_days, strict=True)
                ):
                    if d_list:
                        n_days = [float(d) for d in d_list]
                        per_patient_tokens[p_idx].append(chunk)
                        per_patient_days[p_idx].extend(n_days)
                        if use_xm_clock4:
                            per_patient_within_deltas[p_idx].extend(_raw_within_deltas(n_days))

        if use_xm_clock4:
            fused_inputs = [
                (
                    torch.cat(chunks, dim=0)
                    if chunks
                    else self.labs.weight.new_empty(0, self.cfg.event_width),
                    days,
                    w_deltas,
                )
                for chunks, days, w_deltas in zip(
                    per_patient_tokens, per_patient_days, per_patient_within_deltas, strict=True
                )
            ]
        else:
            fused_inputs = [
                (
                    torch.cat(chunks, dim=0)
                    if chunks
                    else self.labs.weight.new_empty(0, self.cfg.event_width),
                    days,
                )
                for chunks, days in zip(per_patient_tokens, per_patient_days, strict=True)
            ]
        fused = self.cross_modal(fused_inputs)  # (N, 1, D)
        slots = torch.cat([*modality_summaries, fused], dim=1)  # (N, M+1, D)
        flat_in = slots.reshape(n_patients, -1)
        if self.has_presence:
            if rows is not None:
                xm_vecs = [cross_modal_presence_vector(r) for r in rows]
            elif ns_eff is not None:
                xm_vecs = [
                    cross_modal_presence_vector(
                        {"notes": [{"day_from_index": float(d)} for d in d_list]}
                    )
                    for d_list in ns_eff.note_days
                ]
            else:
                xm_vecs = [[0.0] * CROSS_MODAL_PRESENCE_SIZE for _ in range(n_patients)]
            xm_t = torch.tensor(xm_vecs, device=flat_in.device, dtype=flat_in.dtype)
            flat_in = torch.cat([flat_in, xm_t], dim=1)
        return self.out_proj(flat_in).float()

    def grad_blocks(
        self,
        n_patients: int,
        *,
        context_count: int | None = None,
        grad_patients: int | None = None,
        grad_seed: int | None = None,
    ) -> list[tuple[int, int, bool]] | None:
        """The ``(start, end, with_grad)`` patient blocks of a partial-gradient pass, or ``None``.

        A pass is partial only in training with gradients enabled, with ``grad_patients`` set and
        more than that many context patients (the first ``context_count`` patients; all of them
        when ``None``). Context and query patients then fall in separate blocks of
        ``temporal_chunk_size``; a seeded random set of context blocks covering at least
        ``grad_patients`` patients and every query block are encoded with gradients, the other
        context blocks without.
        """
        if grad_patients is None or not (self.training and torch.is_grad_enabled()):
            return None
        n_ctx = int(n_patients if context_count is None else context_count)
        if not 0 <= n_ctx <= n_patients:
            raise ValueError("context_count must be between 0 and the number of patients")
        if int(grad_patients) < 1:
            raise ValueError("grad_patients must be positive")
        if n_ctx <= int(grad_patients):
            return None
        chunk = self.cfg.temporal_chunk_size
        ctx_blocks = [(s, min(n_ctx, s + chunk)) for s in range(0, n_ctx, chunk)]
        rng = np.random.default_rng([0 if grad_seed is None else int(grad_seed), n_ctx, 6151])
        chosen: set[int] = set()
        covered = 0
        for b in rng.permutation(len(ctx_blocks)).tolist():
            if covered >= int(grad_patients):
                break
            chosen.add(b)
            covered += ctx_blocks[b][1] - ctx_blocks[b][0]
        blocks = [(s, e, i in chosen) for i, (s, e) in enumerate(ctx_blocks)]
        blocks += [(s, min(n_patients, s + chunk), True) for s in range(n_ctx, n_patients, chunk)]
        return blocks

    def forward(
        self,
        rows: list[dict] | None,
        note_stream: NoteNumericStreamData | None = None,
        *,
        context_count: int | None = None,
        grad_patients: int | None = None,
        grad_seed: int | None = None,
    ) -> torch.Tensor:
        """Learned columns of every patient, encoded in blocks of ``temporal_chunk_size``.

        ``note_stream`` may live on the host: each block's tensors move to the encoder's
        device inside :meth:`_encode_chunk` (inside the checkpointed closure in training, so
        the recompute moves them again and no device copy outlives its block).
        ``grad_patients`` and ``grad_seed`` make a training pass partial (:meth:`grad_blocks`).
        """
        n_patients = (
            len(rows)
            if rows is not None
            else (note_stream.num_patients if note_stream is not None else 0)
        )
        if n_patients == 0:
            return self.labs.weight.new_empty((0, self.cfg.learned_temporal_dim), dtype=torch.float32)
        chunk = self.cfg.temporal_chunk_size
        blocks = self.grad_blocks(
            n_patients, context_count=context_count, grad_patients=grad_patients, grad_seed=grad_seed
        )
        if blocks is None:
            if n_patients <= chunk:
                return self._encode_chunk(rows, note_stream)
            blocks = [(s, min(n_patients, s + chunk), True) for s in range(0, n_patients, chunk)]
        outputs = []
        for start, end, with_grad in blocks:
            sub_rows = rows[start:end] if rows is not None else None
            sub_ns = note_stream.slice_patients(start, end) if note_stream is not None else None
            if not with_grad:
                with torch.no_grad():
                    out = self._encode_chunk(sub_rows, sub_ns)
            elif self.training and torch.is_grad_enabled():
                # Dummy requires_grad tensor satisfies PyTorch checkpoint when inputs are Python dicts.
                dummy = self.labs.weight.new_zeros(1, requires_grad=True)
                out = checkpoint(
                    lambda _d, _sr=sub_rows, _sn=sub_ns: self._encode_chunk(_sr, _sn),
                    dummy,
                    use_reentrant=False,
                )
            else:
                out = self._encode_chunk(sub_rows, sub_ns)
            outputs.append(out)
        return torch.cat(outputs, dim=0)

    def load_from_longitudinal_checkpoint(self, run_dir_or_ckpt: str | Path) -> dict:
        """Warm-start the modality encoders from a ``CausalStudyModel`` or ``MultimodalTabularPFN`` checkpoint."""
        path = Path(run_dir_or_ckpt)
        if path.is_dir():
            best = path / "best_checkpoint.pt"
            path = best if best.is_file() else (path / "checkpoint.pt")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        is_mm_src = isinstance(saved, dict) and isinstance(saved.get("temporal_weights"), dict)
        src = saved["temporal_weights"] if is_mm_src else saved.get("weights", saved)
        prefix = "" if is_mm_src else "patient."
        dst = self.state_dict()
        loaded = 0
        skipped = 0
        mismatched: list[str] = []
        optional_prefixes = (
            "out_proj.",
            "note_proj.",
            "note_number_summary.",
            "note_num_stream.",
            "note_num_summary.",
            "note_text_adapter.",
            "num_anchor_adapter.",
            "note_chunk_pool.",
            "note_type_embed.",
            "lab_summary.",
            "vital_summary.",
            "encounter_summary.",
            "pro_summary.",
            "cross_modal.clock.",
        )

        for k, v in dst.items():
            src_key = f"{prefix}{k}"
            if k == "cross_modal.modality.weight" and src_key in src:
                sw = src[src_key]
                if sw.shape[1] != v.shape[1]:
                    skipped += 1
                    mismatched.append(k)
                elif not is_mm_src and sw.shape[0] == len(STRUCTURED_MODALITIES) + 1:
                    # CausalStudyModel cross_modal has modality 0 = notes, 1..4 = labs/vitals/encounters/pros
                    new_w = v.clone()
                    new_w[: len(STRUCTURED_MODALITIES)] = sw[1:].to(dtype=v.dtype)
                    dst[k] = new_w
                    loaded += 1
                elif is_mm_src and sw.shape[0] == v.shape[0]:
                    dst[k] = sw.to(dtype=v.dtype).clone()
                    loaded += 1
                elif (is_mm_src and sw.shape[0] == len(STRUCTURED_MODALITIES)
                      and v.shape[0] == len(STRUCTURED_MODALITIES) + 1):
                    new_w = v.clone()
                    new_w[: len(STRUCTURED_MODALITIES)] = sw.to(dtype=v.dtype)
                    dst[k] = new_w
                    loaded += 1
                else:
                    skipped += 1
                    mismatched.append(k)
            elif src_key in src and tuple(src[src_key].shape) == tuple(v.shape):
                dst[k] = src[src_key].to(dtype=v.dtype).clone()
                loaded += 1
            else:
                skipped += 1
                if not k.startswith(optional_prefixes):
                    mismatched.append(k)

        if mismatched:
            raise ValueError(
                f"Shape/key mismatch loading {path} ({len(mismatched)} mismatched encoder tensors, "
                f"e.g. {mismatched[:3]}); verify event_width/event_layers/event_heads match"
            )
        self.load_state_dict(dst, strict=True)
        return {
            "source": str(path),
            "source_kind": "multimodal_pfn" if is_mm_src else "longitudinal",
            "source_step": int(saved.get("step", -1)) if isinstance(saved, dict) else -1,
            "loaded_tensors": loaded,
            "skipped_tensors": skipped,
        }


# ==============================================================================
# 3. DIFFERENTIABLE HYBRID STANDARDIZATION & PAIR HELPERS (ZERO EDITS TO oci/tabular_pfn)
# ==============================================================================
def _encoder_partial_kwargs(grad_patients: int | None, grad_seed: int | None, *,
                            context_count: int | None = None) -> dict:
    """``StructuredTemporalEncoder.forward`` arguments of a partial-gradient pass (none without
    ``grad_patients``, so a full pass calls the encoder exactly as before)."""
    if grad_patients is None:
        return {}
    out = {"grad_patients": int(grad_patients), "grad_seed": grad_seed}
    if context_count is not None:
        out["context_count"] = int(context_count)
    return out


def _standardize_learned_context_diff(Z_ctx: torch.Tensor):
    """Differentiable column-wise standardization for strictly finite learned features."""
    Z_f = Z_ctx.float()
    z_mean = Z_f.mean(dim=0, keepdim=True)
    z_diff = Z_f - z_mean
    z_var = z_diff.square().mean(dim=0, keepdim=True)
    valid_z = z_var.squeeze(0).detach() > 1e-10
    z_sd = z_var.clamp_min(1e-8).sqrt()  # exact floor 1e-4, finite zero-slope below floor
    Z_s = ((Z_f - z_mean) / z_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)

    Z2_raw = Z_s * Z_s - 1.0
    z2_mu = Z2_raw.mean(dim=0, keepdim=True)
    Z2_c = Z2_raw - z2_mu
    z2_var = Z2_c.square().mean(dim=0, keepdim=True)
    z2_sd = z2_var.clamp_min(1e-8).sqrt()
    Z2_s = (Z2_c / z2_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)

    M_z = Z_s.new_zeros(Z_s.shape)
    return Z_s, Z2_s, M_z, z_mean, z_sd, z2_mu, z2_sd, valid_z


def _apply_learned_standardize_diff(
    Z_q: torch.Tensor,
    z_mean: torch.Tensor,
    z_sd: torch.Tensor,
    z2_mu: torch.Tensor,
    z2_sd: torch.Tensor,
    valid_z: torch.Tensor,
):
    Z_f = Z_q.float()
    Z_s = ((Z_f - z_mean) / z_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)
    Z2_raw = Z_s * Z_s - 1.0
    Z2_s = ((Z2_raw - z2_mu) / z2_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)
    M_z = Z_s.new_zeros(Z_s.shape)
    return Z_s, Z2_s, M_z


def _compute_learned_v3_basis_context_diff(Z_s: torch.Tensor, valid_z: torch.Tensor):
    zsat_raw = torch.tanh(1.5 * Z_s)
    zsat_mean = zsat_raw.mean(dim=0, keepdim=True)
    zsat_c = zsat_raw - zsat_mean
    zsat_var = zsat_c.square().mean(dim=0, keepdim=True)
    zsat_sd = zsat_var.clamp_min(1e-8).sqrt()
    Z_sat = (zsat_c / zsat_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)

    d_z = Z_s.shape[1]
    Mc_z = Z_s.new_zeros(Z_s.shape)
    miss_mean_z = Z_s.new_zeros((1, d_z))
    miss_sd_z = Z_s.new_full((1, d_z), 1e-3)
    miss_weight_z = Z_s.new_zeros((1, d_z))
    return Z_sat, Mc_z, zsat_mean, zsat_sd, miss_mean_z, miss_sd_z, miss_weight_z


def _apply_learned_v3_basis_diff(
    Z_s: torch.Tensor,
    valid_z: torch.Tensor,
    zsat_mean: torch.Tensor,
    zsat_sd: torch.Tensor,
):
    zsat_raw = torch.tanh(1.5 * Z_s)
    Z_sat = ((zsat_raw - zsat_mean) / zsat_sd).clamp(-6.0, 6.0) * valid_z.float().unsqueeze(0)
    Mc_z = Z_s.new_zeros(Z_s.shape)
    return Z_sat, Mc_z


def _build_pairs_context_diff(
    X_s: torch.Tensor,
    valid_col: torch.Tensor,
    col_a: torch.Tensor,
    col_b: torch.Tensor,
):
    """Differentiable counterpart to ``oci.tabular_pfn.model._build_pairs_context``."""
    raw = X_s[:, col_a] * X_s[:, col_b]
    p_mean = raw.mean(dim=0, keepdim=True)
    p_c = raw - p_mean
    p_var = p_c.square().mean(dim=0, keepdim=True)
    p_sd = p_var.clamp_min(1e-6).sqrt()  # exact floor 1e-3
    p_weight = (p_var / (p_var + 2e-3)).clamp_min(1e-12).sqrt() * (p_var.detach() > 0).float()
    p_valid = (valid_col[col_a] & valid_col[col_b]).float()
    P_s = ((p_c / p_sd) * p_weight).clamp(-6.0, 6.0) * p_valid.unsqueeze(0)
    return P_s, p_mean, p_sd, p_weight, p_valid


def _apply_pairs_diff(
    X_s: torch.Tensor,
    col_a: torch.Tensor,
    col_b: torch.Tensor,
    p_mean: torch.Tensor,
    p_sd: torch.Tensor,
    p_weight: torch.Tensor,
    p_valid: torch.Tensor,
) -> torch.Tensor:
    raw = X_s[:, col_a] * X_s[:, col_b]
    return (((raw - p_mean) / p_sd) * p_weight).clamp(-6.0, 6.0) * p_valid.unsqueeze(0)


# ==============================================================================
# 4. HYBRID MULTIMODAL PFN (FROZEN TINYONCBERT + TEMPORAL ENCODER + TABULAR PFN)
# ==============================================================================
class _SequentialAux:
    """One episode's temporal outputs and the leaves shared by its two head passes."""

    forward = None

    def detach(self, ctx, query):
        self.outputs = (ctx, query)
        self.leaves = tuple(z.detach().requires_grad_(z.requires_grad) for z in self.outputs)
        return self.leaves

    def propagate(self):
        # A frozen encoder or a head ignoring a column can leave an input unused.
        pairs = [(z, leaf.grad) for z, leaf in zip(self.outputs, self.leaves, strict=True) if leaf.grad is not None]
        if pairs:
            outputs, grads = zip(*pairs, strict=True)
            torch.autograd.backward(outputs, grads)


def _backward_study(model, loss, aux, oracle, true_prop, weight, accumulation, aux_losses) -> bool:
    """Accumulate each head's gradients separately, then run the shared encoder backward once."""
    if not torch.isfinite(loss):
        return False
    updated = loss.requires_grad
    if updated:
        (loss / accumulation).backward()
    if aux is not None and aux.forward is not None:
        ol, pl, sc, memory = aux.forward()
        ard_tau = memory.last_ard_tau
        del memory
        z_loss, _ = model.tabular_head.loss_components(
            ol, pl, sc, oracle, true_prop, true_roles=None, ard_tau=ard_tau
        )
        if torch.isfinite(z_loss):
            aux_losses.append(float(z_loss.detach()))
            if z_loss.requires_grad:
                ((z_loss * weight) / accumulation).backward()
                updated = True
        aux.propagate()
    return updated


class MultimodalTabularPFN(nn.Module):
    """Hybrid multimodal CausalPFN with frozen clinical text encoder."""

    def __init__(
        self,
        backbone,
        tokenizer,
        tabular_head: SparseTabularCausalPFN,
        model_cfg: MultimodalPFNConfig = MultimodalPFNConfig(),
        feature_cfg: ExplicitFeatureConfig = ExplicitFeatureConfig(),
        *,
        backbone_path: str | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.backbone_path = backbone_path
        if model_cfg.enable_note_numeric_stream and hasattr(backbone, "config"):
            bh = int(backbone.config.hidden_size)
            if bh != int(model_cfg.note_hidden_dim):
                model_cfg = replace(model_cfg, note_hidden_dim=bh)
        self.model_cfg = model_cfg
        self.feature_cfg = feature_cfg
        self.tabular_head = tabular_head
        self.schema_version = 4

        # Permanently freeze TinyOncBERT backbone (zero grads, permanent eval mode)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        # Optional strict PFN-head freeze: zero head drift, zero tabular forgetting, zero HTE shrinkage
        if self.model_cfg.freeze_tabular_head:
            self.tabular_head.eval()
            for param in self.tabular_head.parameters():
                param.requires_grad_(False)
        elif self.model_cfg.freeze_cate_gates:
            for name, param in self.tabular_head.named_parameters():
                if _is_cate_gate_param(name):
                    param.requires_grad_(False)

        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                raise ValueError("Tokenizer must define pad_token or eos_token")

        self.temporal_encoder: StructuredTemporalEncoder | None = (
            StructuredTemporalEncoder(model_cfg)
            if model_cfg.learned_temporal_dim > 0
            else None
        )

    @property
    def centers(self) -> torch.Tensor:
        return self.tabular_head.centers

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep clinical language backbone strictly frozen in eval mode at all times.
        self.backbone.eval()
        if self.model_cfg.freeze_tabular_head:
            self.tabular_head.eval()
        return self

    def predict_stats(self, logits: torch.Tensor, scale: ArmScale):
        return self.tabular_head.predict_stats(logits, scale)

    def risk_stats(self, logits: torch.Tensor, scale: ArmScale):
        return self.tabular_head.risk_stats(logits, scale)

    def risks(self, logits: torch.Tensor, scale: ArmScale):
        return self.tabular_head.risks(logits, scale)

    def forward_tabular(
        self,
        X_ctx: torch.Tensor,
        t_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        X_q: torch.Tensor,
        *,
        M_ctx: torch.Tensor | None = None,
        M_q: torch.Tensor | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
    ):
        """Pure tabular forward pass directly through ``self.tabular_head``."""
        return self.tabular_head(
            X_ctx,
            t_ctx,
            y_ctx,
            X_q,
            M_ctx=M_ctx,
            M_q=M_q,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
            _attention_training=self.training,
        )

    def _condition_and_query_hybrid(
        self,
        X_exp_ctx: torch.Tensor,
        Z_ctx: torch.Tensor,
        t_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        X_exp_q: torch.Tensor,
        Z_q: torch.Tensor,
        *,
        M_exp_ctx: torch.Tensor | None = None,
        M_exp_q: torch.Tensor | None = None,
        always_screen_learned_cols: bool | None = None,
        learned_gate_floor: float = 0.0,
        inference_batch_size: int | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        bootstrap_rows: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ArmScale, TabularMemory]:
        """Exact differentiable ``SparseTabularCausalPFN`` forward preserving gradients into ``Z``.

        Explicit features ``X_exp`` (which may include pre-structured tabular covariates alongside
        multimodal explicit features, genuine NaNs, or be empty with ``p_exp == 0`` for auxiliary
        ``Z``-only warmup) are standardized under ``torch.no_grad()`` identically to
        ``SparseTabularCausalPFN._standardize_context``, while finite learned temporal columns
        ``Z`` are standardized differentiably and appended.
        """
        head = self.tabular_head
        cfg = head.cfg
        v3 = bool(cfg.use_v3_solver_basis)
        v4 = bool(cfg.use_v4_interactions)
        v5 = bool(cfg.use_v5_epistasis)
        keep_learned = (
            self.model_cfg.always_screen_learned_cols
            if always_screen_learned_cols is None
            else bool(always_screen_learned_cols)
        )
        device_type = X_exp_ctx.device.type

        with torch.amp.autocast(device_type=device_type, enabled=False):
            otype, t_f, y_raw, ev_f = validate_context_outcome(
                t_ctx, y_ctx, outcome_type=outcome_type, event=event_ctx
            )
            head.check_outcome_type(otype)
            n_ctx, p_exp = X_exp_ctx.shape
            d_l = Z_ctx.shape[1]
            p = p_exp + d_l
            eff_floor = (
                float(learned_gate_floor)
                if (self.training and learned_gate_floor > 0.0 and d_l > 0)
                else 0.0
            )
            y_km_arm = y_raw
            if otype == "rmst":
                y_km_arm = rmst_working_time(t_f, y_raw, ev_f)
            scale = ArmScale.from_context(t_f, y_km_arm, outcome_type=otype, event=ev_f,
                                          rmst_full_support=cfg.rmst_full_support)

            rh: torch.Tensor | None = None
            if role_hints is not None and p > 0:
                rh_t = (
                    role_hints.to(device=X_exp_ctx.device, dtype=torch.float32)
                    if isinstance(role_hints, torch.Tensor)
                    else torch.as_tensor(role_hints, device=X_exp_ctx.device, dtype=torch.float32)
                )
                if rh_t.ndim == 2 and rh_t.shape == (p_exp, 2) and d_l > 0:
                    rh_t = torch.cat([rh_t, rh_t.new_zeros((d_l, 2))], dim=0)
                rh = normalize_role_hints_tensor(rh_t, p, device=X_exp_ctx.device)

            H_na: torch.Tensor | None = None
            surv_feats: torch.Tensor | None = None
            rmst_extra_feats: torch.Tensor | None = None
            rmst_support: torch.Tensor | None = None
            if otype == "binary":
                y_stat = y_tok = y_raw
            elif otype == "rmst":
                y_stat = rmst_working_time(t_f, y_raw, ev_f, pooled=True)
                y_tok = y_km_arm
                surv_feats = torch.stack([ev_f, y_raw], dim=-1)
                rmst_support = rmst_support_summary(t_f, y_raw, ev_f)
            elif otype == "continuous":
                y_stat = (y_raw - scale.global_mean) / scale.global_sd.clamp_min(1e-4)
                y_tok = y_raw
            else:
                H_na = nelson_aalen_cumulative_hazard(y_raw, ev_f)
                mart0 = ev_f - H_na
                y_stat = mart0 / mart0.std(unbiased=False).clamp_min(1e-4)
                y_tok = mart0
                surv_feats = torch.stack([ev_f, torch.log1p(H_na)], dim=-1)

            # 1. Context standardization: explicit columns (no_grad, NaN-safe) + learned columns (diff)
            Zl_s, Zl2_s, Ml_s, cl_mu, cl_sd, zl2_mu, zl2_sd, valid_l = (
                _standardize_learned_context_diff(Z_ctx)
            )
            if p_exp > 0:
                Xe_s, Xe2_s, Me_s, ce_mu, ce_sd, xe2_mu, xe2_sd, valid_e = _standardize_context(
                    X_exp_ctx, M_exp_ctx
                )
                X_s = torch.cat([Xe_s, Zl_s], dim=1)
                X2_s = torch.cat([Xe2_s, Zl2_s], dim=1)
                M_s = torch.cat([Me_s, Ml_s], dim=1)
                col_mean = torch.cat([ce_mu, cl_mu], dim=1)
                col_sd = torch.cat([ce_sd, cl_sd], dim=1)
                x2_mean = torch.cat([xe2_mu, zl2_mu], dim=1)
                x2_sd = torch.cat([xe2_sd, zl2_sd], dim=1)
                valid_col = torch.cat([valid_e, valid_l], dim=0)
            else:
                X_s, X2_s, M_s = Zl_s, Zl2_s, Ml_s
                col_mean, col_sd, x2_mean, x2_sd, valid_col = (
                    cl_mu, cl_sd, zl2_mu, zl2_sd, valid_l
                )
            # F2 (format 2): no squared channel on columns with at most two distinct context
            # values, decided on the raw context columns exactly as the tabular head decides it
            # Small-P fixes mirror ``SparseTabularCausalPFN.condition`` exactly (off: legacy path)
            small_p = bool(cfg.small_p_fixes)
            x2_valid = None
            multi_valued = None
            if cfg.zero_x2_binary or small_p:
                raw_ctx = Z_ctx.detach().float()
                if p_exp > 0:
                    raw_ctx = torch.cat([X_exp_ctx.float(), raw_ctx], dim=1)
                multi_valued = _x2_valid_columns(raw_ctx, valid_col)
            if cfg.zero_x2_binary:
                x2_valid = multi_valued
                X2_s = X2_s * x2_valid.float().unsqueeze(0)
            # ``active_col``: columns that are screened, gated, and attended. Legacy: the
            # value-valid columns. Small-P fixes: also presence-only explicit columns (constant
            # when observed, missingness varying), which keep their M_c channel. Learned columns
            # are never missing, so they are active exactly when value-valid.
            active_col = valid_col
            if small_p:
                miss_var = M_s.var(dim=0, unbiased=False)
                active_col = valid_col | (miss_var > 1e-10)

            X_sat = M_c = xsat_mean = xsat_sd = miss_mean = miss_sd = miss_weight = None
            if v3:
                Xsat_l, Mc_l, xs_mu_l, xs_sd_l, mm_l, ms_l, mw_l = (
                    _compute_learned_v3_basis_context_diff(Zl_s, valid_l)
                )
                if p_exp > 0:
                    obs_exp_ctx = torch.isfinite(X_exp_ctx.float()).float()
                    Xsat_e, Mc_e, xs_mu_e, xs_sd_e, mm_e, ms_e, mw_e = _compute_v3_basis_context(
                        Xe_s, Me_s, obs_exp_ctx, valid_e,
                        miss_valid=active_col[:p_exp] if small_p else None,
                    )
                    X_sat = torch.cat([Xsat_e, Xsat_l], dim=1)
                    M_c = torch.cat([Mc_e, Mc_l], dim=1)
                    xsat_mean = torch.cat([xs_mu_e, xs_mu_l], dim=1)
                    xsat_sd = torch.cat([xs_sd_e, xs_sd_l], dim=1)
                    miss_mean = torch.cat([mm_e, mm_l], dim=1)
                    miss_sd = torch.cat([ms_e, ms_l], dim=1)
                    miss_weight = torch.cat([mw_e, mw_l], dim=1)
                else:
                    X_sat, M_c = Xsat_l, Mc_l
                    xsat_mean, xsat_sd = xs_mu_l, xs_sd_l
                    miss_mean, miss_sd, miss_weight = mm_l, ms_l, mw_l
                if small_p:
                    X_sat = X_sat * multi_valued.float().unsqueeze(0)

            if small_p:
                col_stats, raw_nuis_prio = _column_sufficient_stats(
                    X_s, X2_s, M_s, t_f, y_stat, active_col, X_sat=X_sat, M_c=M_c,
                    small_p_fixes=True, value_valid=valid_col,
                )
            else:
                col_stats, raw_nuis_prio = _column_sufficient_stats(
                    X_s, X2_s, M_s, t_f, y_stat, valid_col, X_sat=X_sat, M_c=M_c
                )

            # 2. O(P) Round-1 Column Role Encoder & Nuisance Screening
            h_col = head.col_in(col_stats)
            if cfg.enable_multi_outcome:
                tid = torch.tensor(outcome_type_id(otype), device=X_s.device, dtype=torch.long)
                h_col = h_col + head.col_outcome_type_embed(tid).unsqueeze(0)
            if cfg.enable_role_hints and rh is not None:
                h_col = h_col + head.hint_col_proj(rh)
            for blk in head.col_global_blocks:
                h_col = blk(h_col)
            nuis_screen_logits = head.nuis_screen_head(h_col).squeeze(-1)
            nuis_score = raw_nuis_prio + 1.5 * nuis_screen_logits
            nuis_score = torch.where(active_col, nuis_score, nuis_score.new_full((), -1e5))

            if p_exp == 0:
                nuis_idx = torch.arange(0, d_l, device=X_s.device, dtype=torch.long)
            elif keep_learned and d_l > 0:
                k1_exp = min(p_exp, cfg.top_k_nuis)
                exp_idx = torch.topk(nuis_score[:p_exp], k1_exp, largest=True).indices
                learned_idx = torch.arange(p_exp, p, device=X_s.device, dtype=torch.long)
                nuis_idx = torch.cat([exp_idx, learned_idx], dim=0)
            else:
                k1 = min(p, cfg.top_k_nuis)
                nuis_idx = torch.topk(nuis_score, k1, largest=True).indices
            if rh is not None:
                nuis_idx = head._append_hinted_indices(nuis_idx, active_col & (rh[:, 0] > 0.5), nuis_score)
            k1 = len(nuis_idx)

            # 3. Correlation-Biased Column Attention on Selected Nuisance Columns -> ARD Gates
            h_nuis = h_col[nuis_idx]
            X_nuis = X_s[:, nuis_idx]
            X2_nuis = X2_s[:, nuis_idx]
            corr_nuis = (
                head._pairwise_corr_features(X_nuis, M_s[:, nuis_idx])
                if v3
                else head._empirical_corr(X_nuis)
            )
            for layer in head.nuis_col_layers:
                h_nuis = layer(h_nuis, corr_nuis)
            nuis_gate_logits = head.nuis_gate_head(h_nuis)
            if cfg.enable_role_hints and rh is not None:
                gb = head.hint_gate_bias(rh[nuis_idx])
                bk = 4 if v3 else 2
                if cfg.decouple_rlearner_propensity:
                    g_bias = torch.cat(
                        [
                            gb[:, 0:1].expand(-1, bk),
                            gb[:, 1:2].expand(-1, bk),
                            gb[:, 2:3].expand(-1, bk),
                        ],
                        dim=-1,
                    )
                else:
                    g_bias = torch.cat([gb[:, 0:1].expand(-1, bk), gb[:, 2:3].expand(-1, bk)], dim=-1)
                nuis_gate_logits = nuis_gate_logits + g_bias
            nuis_gates = torch.sigmoid(nuis_gate_logits).clamp(1e-3, 1.0)
            v_nuis = active_col[nuis_idx].float()

            g_e_sat = g_e_miss = g_er_sat = g_er_miss = g_m_sat = g_m_miss = None
            if v3:
                if cfg.decouple_rlearner_propensity:
                    (
                        g_e_lin, g_e_nl, g_e_sat, g_e_miss,
                        g_er_lin, g_er_nl, g_er_sat, g_er_miss,
                        g_m_lin, g_m_nl, g_m_sat, g_m_miss,
                    ) = nuis_gates.unbind(dim=-1)
                    g_er_lin = g_er_lin * v_nuis
                    g_er_nl = g_er_nl * v_nuis
                    g_er_sat = g_er_sat * v_nuis
                    g_er_miss = g_er_miss * v_nuis
                else:
                    (
                        g_e_lin, g_e_nl, g_e_sat, g_e_miss,
                        g_m_lin, g_m_nl, g_m_sat, g_m_miss,
                    ) = nuis_gates.unbind(dim=-1)
                g_e_lin = g_e_lin * v_nuis
                g_e_nl = g_e_nl * v_nuis
                g_e_sat = g_e_sat * v_nuis
                g_e_miss = g_e_miss * v_nuis
                g_m_lin = g_m_lin * v_nuis
                g_m_nl = g_m_nl * v_nuis
                g_m_sat = g_m_sat * v_nuis
                g_m_miss = g_m_miss * v_nuis
            else:
                if cfg.decouple_rlearner_propensity:
                    g_e_lin, g_e_nl, g_er_lin, g_er_nl, g_m_lin, g_m_nl = nuis_gates.unbind(dim=-1)
                    g_er_lin = g_er_lin * v_nuis
                    g_er_nl = g_er_nl * v_nuis
                else:
                    g_e_lin, g_e_nl, g_m_lin, g_m_nl = nuis_gates.unbind(dim=-1)
                g_e_lin = g_e_lin * v_nuis
                g_e_nl = g_e_nl * v_nuis
                g_m_lin = g_m_lin * v_nuis
                g_m_nl = g_m_nl * v_nuis

            if eff_floor > 0.0:
                # Smooth affine gate floor on learned columns during early from-scratch warmup
                is_l_nuis = nuis_idx >= p_exp
                g_e_lin = torch.where(
                    is_l_nuis, (eff_floor + (1.0 - eff_floor) * g_e_lin) * v_nuis, g_e_lin
                )
                g_m_lin = torch.where(
                    is_l_nuis, (eff_floor + (1.0 - eff_floor) * g_m_lin) * v_nuis, g_m_lin
                )
                if cfg.decouple_rlearner_propensity:
                    g_er_lin = torch.where(
                        is_l_nuis, (eff_floor + (1.0 - eff_floor) * g_er_lin) * v_nuis, g_er_lin
                    )

            # Round-1 symmetric pairwise interaction basis (differentiable wrt X_s)
            nuis_pair_a = nuis_pair_b = nuis_pair_mean = nuis_pair_sd = nuis_pair_weight = nuis_pair_valid = None
            g_pe = g_per = g_pm = P_nuis = None
            g_m_r1_max = g_er_r1_max = None
            if v4:
                g_m_r1_max = torch.stack([g_m_lin, g_m_nl, g_m_sat, g_m_miss], dim=-1).max(dim=-1).values
                g_er_r1_max = (
                    torch.stack([g_er_lin, g_er_nl, g_er_sat, g_er_miss], dim=-1).max(dim=-1).values
                    if cfg.decouple_rlearner_propensity
                    else torch.stack([g_e_lin, g_e_nl, g_e_sat, g_e_miss], dim=-1).max(dim=-1).values
                )
                if k1 >= 2:
                    r1_pair_prio = (
                        g_m_r1_max.detach()
                        + 0.35 * g_er_r1_max.detach()
                        + 1e-3 * raw_nuis_prio[nuis_idx].clamp(-10.0, 10.0)
                    )
                    if rh is not None:
                        r1_pair_prio = r1_pair_prio + 0.75 * rh[nuis_idx, 0]
                    r1_pair_prio = torch.where(
                        valid_col[nuis_idx], r1_pair_prio, r1_pair_prio.new_full((), -1e5)
                    )
                    k_pn = min(k1, cfg.pair_top_k)
                    pn_loc = torch.topk(r1_pair_prio, k_pn, largest=True).indices
                    pa_i, pb_i = torch.triu_indices(k_pn, k_pn, offset=1, device=X_s.device)
                    pa_nuis = pn_loc[pa_i]
                    pb_nuis = pn_loc[pb_i]
                    nuis_pair_a = nuis_idx[pa_nuis]
                    nuis_pair_b = nuis_idx[pb_nuis]
                    P_nuis, nuis_pair_mean, nuis_pair_sd, nuis_pair_weight, nuis_pair_valid = (
                        _build_pairs_context_diff(X_s, valid_col, nuis_pair_a, nuis_pair_b)
                    )
                    corr_ab_n = corr_nuis[pa_nuis, pb_nuis, 0]
                    nuis_p_stats = head._nuis_pair_stats(
                        P_nuis, t_f, y_stat, corr_ab_n, nuis_pair_valid
                    )
                    ha = h_nuis[pa_nuis]
                    hb = h_nuis[pb_nuis]
                    nuis_p_in = torch.cat(
                        [ha + hb, ((ha - hb).square() + 1e-6).sqrt(), nuis_p_stats], dim=-1
                    )
                    pair_n_gates = torch.sigmoid(head.nuis_pair_gate_head(nuis_p_in)).clamp(1e-3, 1.0)
                    if cfg.decouple_rlearner_propensity:
                        g_pe, g_per, g_pm = pair_n_gates.unbind(dim=-1)
                        g_per = g_per * nuis_pair_valid
                    else:
                        g_pe, g_pm = pair_n_gates.unbind(dim=-1)
                        g_per = g_pe * nuis_pair_valid
                    g_pe = g_pe * nuis_pair_valid
                    g_pm = g_pm * nuis_pair_valid

            # 4. Differentiable ARD Closed-Form LOO-CV Nuisances
            ones = torch.ones((n_ctx, 1), device=X_s.device, dtype=torch.float32)
            lam_hi = 5e5 if v3 else 1e5
            if v3:
                Xsat_nuis = X_sat[:, nuis_idx]
                Mc_nuis = M_c[:, nuis_idx]
                e_parts = [
                    ones,
                    X_nuis * g_e_lin[None, :],
                    X2_nuis * g_e_nl[None, :],
                    Xsat_nuis * g_e_sat[None, :],
                    Mc_nuis * g_e_miss[None, :],
                ]
                m_parts = [
                    ones,
                    X_nuis * g_m_lin[None, :],
                    X2_nuis * g_m_nl[None, :],
                    Xsat_nuis * g_m_sat[None, :],
                    Mc_nuis * g_m_miss[None, :],
                ]
                if P_nuis is not None:
                    e_parts.append(P_nuis * g_pe[None, :])
                    m_parts.append(P_nuis * g_pm[None, :])
                A_e = torch.cat(e_parts, dim=1)
                A_m = torch.cat(m_parts, dim=1)
            else:
                A_e = torch.cat([ones, X_nuis * g_e_lin[None, :], X2_nuis * g_e_nl[None, :]], dim=1)
                A_m = torch.cat([ones, X_nuis * g_m_lin[None, :], X2_nuis * g_m_nl[None, :]], dim=1)
            cv_temp = F.softplus(head.log_cv_temp.float()) + 0.1

            lam_e = head.log_lam_e.float().exp().clamp(0.05, lam_hi)
            loo_kw = head._loo_kwargs(bootstrap_rows, n_ctx=n_ctx, device=X_exp_ctx.device)
            prop_fit, e_loo = _fit_ard_loo_cv_ridge(A_e, t_f, lam_e, cv_temp, **loo_kw)
            e_loo = e_loo.clamp(0.02, 0.98)

            if cfg.decouple_rlearner_propensity:
                if v3:
                    er_parts = [
                        ones,
                        X_nuis * g_er_lin[None, :],
                        X2_nuis * g_er_nl[None, :],
                        Xsat_nuis * g_er_sat[None, :],
                        Mc_nuis * g_er_miss[None, :],
                    ]
                    if P_nuis is not None:
                        er_parts.append(P_nuis * g_per[None, :])
                    A_er = torch.cat(er_parts, dim=1)
                else:
                    A_er = torch.cat(
                        [ones, X_nuis * g_er_lin[None, :], X2_nuis * g_er_nl[None, :]], dim=1
                    )
                lam_er = head.log_lam_er.float().exp().clamp(0.05, lam_hi)
                r_prop_fit, e_r_loo = _fit_ard_loo_cv_ridge(A_er, t_f, lam_er, cv_temp, **loo_kw)
                e_r_loo = e_r_loo.clamp(0.02, 0.98)
            else:
                g_er_lin, g_er_nl = g_e_lin, g_e_nl
                g_er_sat, g_er_miss = g_e_sat, g_e_miss
                r_prop_fit, e_r_loo = prop_fit, e_loo

            lam_m = head.log_lam_m.float().exp().clamp(0.05, lam_hi)
            cox_m_mean: torch.Tensor | None = None
            if otype == "survival":
                sqrt_w1, y_m_w, _ = cox_working_weights(ev_f, H_na)
                A_m_w = sqrt_w1.unsqueeze(-1) * A_m
                out_fit, m_loo_w = _fit_ard_loo_cv_ridge(A_m_w, y_m_w, lam_m, cv_temp, **loo_kw)
                m_loo_raw = (m_loo_w / sqrt_w1).clamp(-4.0, 4.0)
                cox_m_mean = m_loo_raw.mean().detach()
                m_loo = m_loo_raw - cox_m_mean
                H0_1 = breslow_cumulative_hazard(y_raw, ev_f, m_loo.detach())
                mu_1 = H0_1 * m_loo.detach().exp()
                sqrt_w2, y_res, _ = cox_working_weights(ev_f, mu_1)
                t_res = sqrt_w2 * (t_f - e_r_loo)
            elif otype == "rmst":
                if float(ev_f.sum().item()) >= 1.0:
                    H_na_r = nelson_aalen_cumulative_hazard(y_raw, ev_f)
                    sqrt_w1, y_m_w, _ = cox_working_weights(ev_f, H_na_r)
                    A_m_w = sqrt_w1.unsqueeze(-1) * A_m.detach()
                    _, eta_loo_w = _fit_ard_loo_cv_ridge(
                        A_m_w, y_m_w, lam_m.detach(), cv_temp.detach(), **loo_kw
                    )
                    eta_loo = (eta_loo_w / sqrt_w1).clamp(-4.0, 4.0)
                    eta_loo = eta_loo - eta_loo.mean()
                    y_bj = rmst_conditional_working_time(t_f, y_raw, ev_f, eta_loo.detach())
                else:
                    y_bj = y_km_arm
                y_tok = y_bj
                rmst_extra_feats = torch.stack(
                    [(y_raw >= 1.0).float(), (y_bj - y_raw).clamp(0.0, 1.0)], dim=-1
                )
                out_fit, m_loo = _fit_ard_loo_cv_ridge(A_m, y_bj, lam_m, cv_temp, **loo_kw)
                t_res = t_f - e_r_loo
                y_res = y_bj - m_loo
            else:
                out_fit, m_loo = _fit_ard_loo_cv_ridge(A_m, y_stat, lam_m, cv_temp, **loo_kw)
                t_res = t_f - e_r_loo
                y_res = y_stat - m_loo

            # 5. Round-2 ALL-P Adjusted Robinson Interaction Scan
            rob_feats, raw_mod_prio = _robinson_all_p_stats(
                X_s, X2_s, t_res, y_res, active_col, X_sat=X_sat, M_c=M_c
            )
            epi_cand_a = epi_cand_b = None
            if v4:
                r_ref = min(8, k1)
                ref_score = (
                    g_m_r1_max.detach()
                    + 0.5 * g_er_r1_max.detach()
                    + 1e-3 * raw_nuis_prio[nuis_idx].clamp(-10.0, 10.0)
                )
                if rh is not None:
                    ref_score = ref_score + 0.75 * rh[nuis_idx, 0]
                ref_score = torch.where(
                    valid_col[nuis_idx], ref_score, ref_score.new_full((), -1e5)
                )
                ref_cols = nuis_idx[torch.topk(ref_score, r_ref, largest=True).indices]
                cm_feats, cm_prio = _robinson_confounder_mod_stats(
                    X_s, t_res, y_res, valid_col, ref_cols
                )
                rob_feats = torch.cat([rob_feats, cm_feats], dim=-1)
                raw_mod_prio = torch.where(
                    active_col, raw_mod_prio + cm_prio, raw_mod_prio.new_full((), -1e4)
                )
                if v5:
                    k_cand = (
                        cfg.epi_pair_k + cfg.pair_top_k * (cfg.pair_top_k - 1) // 2
                        if cfg.epi_pair_k > 0
                        else 0
                    )
                    epi_feats, epi_prio, epi_cand_a, epi_cand_b = _robinson_epistasis_all_pairs(
                        X_s, t_res, y_res, valid_col, top_pairs=k_cand
                    )
                    rob_feats = torch.cat([rob_feats, epi_feats], dim=-1)
                    raw_mod_prio = torch.where(
                        active_col, raw_mod_prio + epi_prio, raw_mod_prio.new_full((), -1e4)
                    )
            h_col2 = h_col + head.rob_update(torch.cat([h_col, rob_feats], dim=-1))
            if cfg.enable_role_hints and rh is not None:
                h_col2 = h_col2 + head.hint_col2_proj(rh)
            h_col2 = head.rob_global_block(h_col2)
            if v3:
                h_col2 = head.rob_global_block2(h_col2)
            role_logits = head.role_head(h_col2)

            mod_screen_logits = head.mod_screen_head(h_col2).squeeze(-1)
            mod_score = raw_mod_prio + 1.5 * mod_screen_logits
            mod_score = torch.where(active_col, mod_score, mod_score.new_full((), -1e5))

            if p_exp == 0:
                cate_idx = torch.arange(0, d_l, device=X_s.device, dtype=torch.long)
            elif keep_learned and d_l > 0:
                k2_exp = min(p_exp, cfg.top_k_cate)
                exp_cate_idx = torch.topk(mod_score[:p_exp], k2_exp, largest=True).indices
                learned_idx = torch.arange(p_exp, p, device=X_s.device, dtype=torch.long)
                cate_idx = torch.cat([exp_cate_idx, learned_idx], dim=0)
            else:
                k2 = min(p, cfg.top_k_cate)
                cate_idx = torch.topk(mod_score, k2, largest=True).indices
            if rh is not None:
                cate_idx = head._append_hinted_indices(cate_idx, active_col & (rh[:, 1] > 0.5), mod_score)

            # 6. Correlation-Biased Attention on Selected CATE Columns -> ARD Robinson R-Learner
            h_cate = h_col2[cate_idx]
            X_cate = X_s[:, cate_idx]
            X2_cate = X2_s[:, cate_idx]
            corr_cate = (
                head._pairwise_corr_features(X_cate, M_s[:, cate_idx])
                if v3
                else head._empirical_corr(X_cate)
            )
            for layer in head.cate_col_layers:
                h_cate = layer(h_cate, corr_cate)
            cate_gate_logits = head.cate_gate_head(h_cate)
            if cfg.enable_role_hints and rh is not None:
                cate_gate_logits = cate_gate_logits + head.hint_gate_bias(rh[cate_idx])[:, 3:4]
            cate_gates = torch.sigmoid(cate_gate_logits).clamp(1e-3, 1.0)
            v_cate = active_col[cate_idx].float()
            g_tau_sat = g_tau_miss = None
            cate_pair_a = cate_pair_b = cate_pair_mean = cate_pair_sd = cate_pair_weight = cate_pair_valid = None
            g_ptau = P_cate = None

            full_ge = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            full_gm = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            full_gt = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            if v3:
                g_tau_lin, g_tau_nl, g_tau_sat, g_tau_miss = cate_gates.unbind(dim=-1)
                g_tau_lin = g_tau_lin * v_cate
                if eff_floor > 0.0:
                    g_tau_lin = torch.where(
                        cate_idx >= p_exp,
                        (eff_floor + (1.0 - eff_floor) * g_tau_lin) * v_cate,
                        g_tau_lin,
                    )
                g_tau_nl = g_tau_nl * v_cate
                g_tau_sat = g_tau_sat * v_cate
                g_tau_miss = g_tau_miss * v_cate
                full_ge[nuis_idx] = torch.stack(
                    [g_er_lin, g_er_nl, g_er_sat, g_er_miss], dim=-1
                ).max(dim=-1).values
                full_gm[nuis_idx] = torch.stack(
                    [g_m_lin, g_m_nl, g_m_sat, g_m_miss], dim=-1
                ).max(dim=-1).values
                full_gt[cate_idx] = torch.stack(
                    [g_tau_lin, g_tau_nl, g_tau_sat, g_tau_miss], dim=-1
                ).max(dim=-1).values
                tau_parts = [
                    ones,
                    X_cate * g_tau_lin[None, :],
                    X2_cate * g_tau_nl[None, :],
                    X_sat[:, cate_idx] * g_tau_sat[None, :],
                    M_c[:, cate_idx] * g_tau_miss[None, :],
                ]
                if v4 and p >= 2:
                    pair_tau_prio = (
                        1.5 * full_gt.detach()
                        + 0.9 * full_gm.detach()
                        + 0.5 * full_ge.detach()
                        + 1e-3 * (raw_nuis_prio.clamp(-10.0, 10.0) + raw_mod_prio.clamp(-10.0, 10.0))
                    )
                    if rh is not None:
                        pair_tau_prio = pair_tau_prio + 0.75 * rh[:, 1] + 0.35 * rh[:, 0]
                    pair_tau_prio = torch.where(
                        valid_col, pair_tau_prio, pair_tau_prio.new_full((), -1e5)
                    )
                    k_pc = min(p, cfg.pair_top_k)
                    cp_nodes = torch.topk(pair_tau_prio, k_pc, largest=True).indices
                    ca_i, cb_i = torch.triu_indices(k_pc, k_pc, offset=1, device=X_s.device)
                    cate_pair_a = cp_nodes[ca_i]
                    cate_pair_b = cp_nodes[cb_i]
                    if (
                        v5
                        and cfg.epi_pair_k > 0
                        and epi_cand_a is not None
                        and len(epi_cand_a) > 0
                    ):
                        in_cp = torch.zeros(p, device=X_s.device, dtype=torch.bool)
                        in_cp[cp_nodes] = True
                        novel = ~(in_cp[epi_cand_a] & in_cp[epi_cand_b])
                        ea = epi_cand_a[novel][: cfg.epi_pair_k]
                        eb = epi_cand_b[novel][: cfg.epi_pair_k]
                        if len(ea) > 0:
                            cate_pair_a = torch.cat([cate_pair_a, ea], dim=0)
                            cate_pair_b = torch.cat([cate_pair_b, eb], dim=0)
                    P_cate, cate_pair_mean, cate_pair_sd, cate_pair_weight, cate_pair_valid = (
                        _build_pairs_context_diff(X_s, valid_col, cate_pair_a, cate_pair_b)
                    )
                    if v5:
                        corr_ab_c = _pair_empirical_corr(X_s, cate_pair_a, cate_pair_b)
                    else:
                        corr_cp = head._empirical_corr(X_s[:, cp_nodes])
                        corr_ab_c = corr_cp[ca_i, cb_i]
                    cate_p_stats = head._cate_pair_stats(
                        P_cate, t_res, y_res, corr_ab_c, cate_pair_valid
                    )
                    h2a = h_col2[cate_pair_a]
                    h2b = h_col2[cate_pair_b]
                    cate_p_in = torch.cat(
                        [h2a + h2b, ((h2a - h2b).square() + 1e-6).sqrt(), cate_p_stats], dim=-1
                    )
                    g_ptau = (
                        torch.sigmoid(head.cate_pair_gate_head(cate_p_in)).squeeze(-1).clamp(1e-3, 1.0)
                        * cate_pair_valid
                    )
                    tau_parts.append(P_cate * g_ptau[None, :])
                A_tau = torch.cat(tau_parts, dim=1)
            else:
                g_tau_lin, g_tau_nl = cate_gates.unbind(dim=-1)
                g_tau_lin = g_tau_lin * v_cate
                if eff_floor > 0.0:
                    g_tau_lin = torch.where(
                        cate_idx >= p_exp,
                        (eff_floor + (1.0 - eff_floor) * g_tau_lin) * v_cate,
                        g_tau_lin,
                    )
                g_tau_nl = g_tau_nl * v_cate
                full_ge[nuis_idx] = torch.maximum(g_er_lin, g_er_nl)
                full_gm[nuis_idx] = torch.maximum(g_m_lin, g_m_nl)
                full_gt[cate_idx] = torch.maximum(g_tau_lin, g_tau_nl)
                A_tau = torch.cat(
                    [ones, X_cate * g_tau_lin[None, :], X2_cate * g_tau_nl[None, :]], dim=1
                )
            B_ctx = t_res.unsqueeze(-1) * A_tau
            lam_tau = head.log_lam_tau.float().exp().clamp(0.05, lam_hi)
            cate_fit, _ = _fit_ard_loo_cv_ridge(
                B_ctx, y_res, lam_tau, cv_temp, intercept_reg=0.05, **loo_kw
            )

            # 7. Select top attn_slots columns for residual Two-Way TabPFN
            if v4 and g_ptau is not None and len(g_ptau) > 0:
                pair_gt_node = torch.zeros(p, device=X_s.device, dtype=torch.float32)
                pair_gt_node.scatter_reduce_(0, cate_pair_a, g_ptau.detach(), reduce="amax", include_self=True)
                pair_gt_node.scatter_reduce_(0, cate_pair_b, g_ptau.detach(), reduce="amax", include_self=True)
                full_gt = torch.maximum(full_gt, pair_gt_node)
            attn_prio = (
                full_gm
                + 1.5 * full_gt
                + 0.5 * full_ge
                + 1e-3 * (raw_nuis_prio.clamp(-10, 10) + raw_mod_prio.clamp(-10, 10))
            )
            if v5 and v3:
                full_ge_prop = torch.zeros(p, device=X_s.device, dtype=torch.float32)
                full_ge_prop[nuis_idx] = (
                    torch.stack([g_e_lin, g_e_nl, g_e_sat, g_e_miss], dim=-1).max(dim=-1).values.detach()
                )
                attn_prio = attn_prio + 0.35 * full_ge_prop
            if rh is not None:
                attn_prio = attn_prio + 0.75 * torch.maximum(rh[:, 0], rh[:, 1])
            attn_prio = torch.where(active_col, attn_prio, attn_prio.new_full((), -1e5))
            k_attn = min(p, cfg.attn_slots)
            attn_idx = torch.topk(attn_prio, k_attn, largest=True).indices
            attn_gate_feats = torch.stack(
                [full_ge[attn_idx], full_gm[attn_idx], full_gt[attn_idx]], dim=-1
            )
            if cfg.decouple_rlearner_propensity:
                attn_gate_feats = attn_gate_feats.detach()

            mem = TabularMemory(
                col_mean=col_mean,
                col_sd=col_sd,
                x2_mean=x2_mean,
                x2_sd=x2_sd,
                valid_col=valid_col,
                x2_valid=x2_valid,
                active_col=active_col if small_p else None,
                xsat_valid=multi_valued if small_p else None,
                col_embs=h_col2,
                role_logits=role_logits,
                nuis_screen_logits=nuis_screen_logits,
                mod_screen_logits=mod_screen_logits,
                nuis_idx=nuis_idx,
                cate_idx=cate_idx,
                attn_idx=attn_idx,
                g_e_lin=g_e_lin,
                g_e_nl=g_e_nl,
                g_er_lin=g_er_lin,
                g_er_nl=g_er_nl,
                g_m_lin=g_m_lin,
                g_m_nl=g_m_nl,
                g_tau_lin=g_tau_lin,
                g_tau_nl=g_tau_nl,
                attn_gate_feats=attn_gate_feats,
                propensity_fit=prop_fit,
                rlearner_prop_fit=r_prop_fit,
                outcome_fit=out_fit,
                cate_fit=cate_fit,
                attn_memories=[],
                n_ctx=n_ctx,
                n_features=p,
                xsat_mean=xsat_mean,
                xsat_sd=xsat_sd,
                miss_mean=miss_mean,
                miss_sd=miss_sd,
                miss_weight=miss_weight,
                g_e_sat=g_e_sat,
                g_e_miss=g_e_miss,
                g_er_sat=g_er_sat,
                g_er_miss=g_er_miss,
                g_m_sat=g_m_sat,
                g_m_miss=g_m_miss,
                g_tau_sat=g_tau_sat,
                g_tau_miss=g_tau_miss,
                nuis_pair_a=nuis_pair_a,
                nuis_pair_b=nuis_pair_b,
                nuis_pair_mean=nuis_pair_mean,
                nuis_pair_sd=nuis_pair_sd,
                nuis_pair_weight=nuis_pair_weight,
                nuis_pair_valid=nuis_pair_valid,
                g_pe=g_pe,
                g_per=g_per,
                g_pm=g_pm,
                cate_pair_a=cate_pair_a,
                cate_pair_b=cate_pair_b,
                cate_pair_mean=cate_pair_mean,
                cate_pair_sd=cate_pair_sd,
                cate_pair_weight=cate_pair_weight,
                cate_pair_valid=cate_pair_valid,
                g_ptau=g_ptau,
                outcome_type=otype,
                cox_m_mean=cox_m_mean,
                rmst_support=rmst_support,
                role_hints=None if rh is None else rh.detach(),
            )

            if inference_batch_size is not None:
                mem.host_context = (head._host_slots(
                    X_s, X2_s, M_s, mem, X_sat, M_c, scale, inference_batch_size,
                    t=t_f, y=y_tok, surv_feats=surv_feats, rmst_feats=rmst_extra_feats,
                ), inference_batch_size)
            else:
                ctx_slots = head._build_patient_slots(X_s, X2_s, M_s, mem, X_sat=X_sat, M_c=M_c)
                context = head._assemble_context(
                    ctx_slots, t_f, y_tok, scale, surv_feats=surv_feats, rmst_feats=rmst_extra_feats
                )
                use_ckpt = (
                    self.training
                    and torch.is_grad_enabled()
                    and (head.training or context.requires_grad)
                    and ((v5 and n_ctx > 1200) or (v4 and n_ctx > 4000))
                )
                mem.attn_memories = head._context_attention(
                    context, checkpoint_layers=use_ckpt, training=self.training,
                )

            # 8. Differentiable query scoring
            Zl_qs, Zl2_qs, Ml_qs = _apply_learned_standardize_diff(
                Z_q, cl_mu, cl_sd, zl2_mu, zl2_sd, valid_l
            )
            if p_exp > 0:
                Xe_qs, Xe2_qs, Me_qs = _apply_standardize(
                    X_exp_q, M_exp_q, ce_mu, ce_sd, xe2_mu, xe2_sd, valid_e
                )
                Xq_s = torch.cat([Xe_qs, Zl_qs], dim=1)
                Xq2_s = torch.cat([Xe2_qs, Zl2_qs], dim=1)
                Mq_s = torch.cat([Me_qs, Ml_qs], dim=1)
            else:
                Xq_s, Xq2_s, Mq_s = Zl_qs, Zl2_qs, Ml_qs
            if x2_valid is not None:
                Xq2_s = Xq2_s * x2_valid.float().unsqueeze(0)

            Xq_sat = Mq_c = None
            if v3:
                Xsat_lq, Mc_lq = _apply_learned_v3_basis_diff(Zl_qs, valid_l, xs_mu_l, xs_sd_l)
                if p_exp > 0:
                    obs_exp_q = torch.isfinite(X_exp_q.float()).float()
                    Xsat_eq, Mc_eq = _apply_v3_basis(
                        Xe_qs, Me_qs, obs_exp_q, valid_e, xs_mu_e, xs_sd_e, mm_e, ms_e, mw_e,
                        miss_valid=active_col[:p_exp] if small_p else None,
                    )
                    Xq_sat = torch.cat([Xsat_eq, Xsat_lq], dim=1)
                    Mq_c = torch.cat([Mc_eq, Mc_lq], dim=1)
                else:
                    Xq_sat, Mq_c = Xsat_lq, Mc_lq
                if small_p:
                    Xq_sat = Xq_sat * multi_valued.float().unsqueeze(0)

            n_q = len(Xq_s)
            ones_q = torch.ones((n_q, 1), device=Xq_s.device, dtype=torch.float32)
            X_n = Xq_s[:, mem.nuis_idx]
            X2_n = Xq2_s[:, mem.nuis_idx]
            X_c = Xq_s[:, mem.cate_idx]
            X2_c = Xq2_s[:, mem.cate_idx]

            P_nuis_q = P_cate_q = None
            if mem.nuis_pair_a is not None:
                P_nuis_q = _apply_pairs_diff(
                    Xq_s,
                    mem.nuis_pair_a,
                    mem.nuis_pair_b,
                    mem.nuis_pair_mean,
                    mem.nuis_pair_sd,
                    mem.nuis_pair_weight,
                    mem.nuis_pair_valid,
                )
            if mem.cate_pair_a is not None:
                P_cate_q = _apply_pairs_diff(
                    Xq_s,
                    mem.cate_pair_a,
                    mem.cate_pair_b,
                    mem.cate_pair_mean,
                    mem.cate_pair_sd,
                    mem.cate_pair_weight,
                    mem.cate_pair_valid,
                )

            if v3:
                Xsat_n = Xq_sat[:, mem.nuis_idx]
                Mc_n = Mq_c[:, mem.nuis_idx]
                e_parts_q = [
                    ones_q,
                    X_n * mem.g_e_lin[None, :],
                    X2_n * mem.g_e_nl[None, :],
                    Xsat_n * mem.g_e_sat[None, :],
                    Mc_n * mem.g_e_miss[None, :],
                ]
                m_parts_q = [
                    ones_q,
                    X_n * mem.g_m_lin[None, :],
                    X2_n * mem.g_m_nl[None, :],
                    Xsat_n * mem.g_m_sat[None, :],
                    Mc_n * mem.g_m_miss[None, :],
                ]
                t_parts_q = [
                    ones_q,
                    X_c * mem.g_tau_lin[None, :],
                    X2_c * mem.g_tau_nl[None, :],
                    Xq_sat[:, mem.cate_idx] * mem.g_tau_sat[None, :],
                    Mq_c[:, mem.cate_idx] * mem.g_tau_miss[None, :],
                ]
                if P_nuis_q is not None:
                    e_parts_q.append(P_nuis_q * mem.g_pe[None, :])
                    m_parts_q.append(P_nuis_q * mem.g_pm[None, :])
                if P_cate_q is not None:
                    t_parts_q.append(P_cate_q * mem.g_ptau[None, :])
                A_e_q = torch.cat(e_parts_q, dim=1)
                A_m_q = torch.cat(m_parts_q, dim=1)
                A_t_q = torch.cat(t_parts_q, dim=1)
            else:
                A_e_q = torch.cat(
                    [ones_q, X_n * mem.g_e_lin[None, :], X2_n * mem.g_e_nl[None, :]], dim=1
                )
                A_m_q = torch.cat(
                    [ones_q, X_n * mem.g_m_lin[None, :], X2_n * mem.g_m_nl[None, :]], dim=1
                )
                A_t_q = torch.cat(
                    [ones_q, X_c * mem.g_tau_lin[None, :], X2_c * mem.g_tau_nl[None, :]], dim=1
                )

            e_q, h_e = _predict_ridge(mem.propensity_fit, A_e_q)
            m_q, h_m = _predict_ridge(mem.outcome_fit, A_m_q)
            tau_q, h_tau = _predict_ridge(mem.cate_fit, A_t_q)
            e_prob = e_q.clamp(0.01, 0.99)
            if cfg.decouple_rlearner_propensity:
                if v3:
                    er_parts_q = [
                        ones_q,
                        X_n * mem.g_er_lin[None, :],
                        X2_n * mem.g_er_nl[None, :],
                        Xsat_n * mem.g_er_sat[None, :],
                        Mc_n * mem.g_er_miss[None, :],
                    ]
                    if P_nuis_q is not None:
                        er_parts_q.append(P_nuis_q * mem.g_per[None, :])
                    A_er_q = torch.cat(er_parts_q, dim=1)
                else:
                    A_er_q = torch.cat(
                        [ones_q, X_n * mem.g_er_lin[None, :], X2_n * mem.g_er_nl[None, :]], dim=1
                    )
                e_r_q, _ = _predict_ridge(mem.rlearner_prop_fit, A_er_q)
                e_r_prob = e_r_q.clamp(0.01, 0.99)
            else:
                e_r_prob = e_prob
            if otype == "binary":
                y0_raw = (m_q - e_r_prob * tau_q).clamp(0.01, 0.99)
                y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(0.01, 0.99)
            elif otype == "rmst":
                y0_raw = (m_q - e_r_prob * tau_q).clamp(1e-3, 1.0 - 1e-3)
                y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(1e-3, 1.0 - 1e-3)
            elif otype == "continuous":
                y0_raw = (m_q - e_r_prob * tau_q).clamp(-6.0, 6.0)
                y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(-6.0, 6.0)
            else:
                if mem.cox_m_mean is not None:
                    m_q = m_q - mem.cox_m_mean
                m_q = m_q.clamp(-5.5, 5.5)
                tau_q = tau_q.clamp(-5.5, 5.5)
                y0_raw = (m_q - e_r_prob * tau_q).clamp(-5.5, 5.5)
                y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(-5.5, 5.5)

            if torch.is_grad_enabled() and cfg.ard_cate_loss_weight > 0.0:
                if otype == "continuous" and scale.grid_scale is not None:
                    mem.last_ard_tau = tau_q * scale.grid_scale
                else:
                    mem.last_ard_tau = tau_q
            else:
                mem.last_ard_tau = None

            log_n = y0_raw.new_full((n_q,), math.log1p(mem.n_ctx))
            arm_feats = torch.stack(
                [y0_raw, y1_raw, m_q, e_r_prob, tau_q, h_m.sqrt(), h_tau.sqrt(), log_n], dim=-1
            )
            cal = head.arm_cal(arm_feats)
            if cfg.enable_rmst and mem.rmst_support is not None:
                cal = cal + head.rmst_cal_proj(
                    mem.rmst_support.to(device=cal.device, dtype=cal.dtype)
                ).unsqueeze(0)
            delta_shift = cal[:, :2]
            log_sigma = cal[:, 2:]
            if otype in ("binary", "rmst"):
                base_delta = scale.logit_offsets(torch.stack([y0_raw, y1_raw], dim=1))
            elif otype == "continuous":
                base_delta = torch.stack([y0_raw, y1_raw], dim=1) - scale.base_token_offsets()[None, :]
            else:
                base_delta = scale.to_grid_offsets(torch.stack([y0_raw, y1_raw], dim=1))
            center_delta = (base_delta + delta_shift).clamp(head.centers[0], head.centers[-1])
            sigma = F.softplus(log_sigma + 0.5) + 0.15
            solver_bin_logits = -0.5 * (
                (head.centers[None, None, :] - center_delta[..., None]) / sigma[..., None]
            ).square()

            e_logit = e_prob.logit()
            prop_feats = torch.stack([e_prob, e_logit, h_e.sqrt(), log_n], dim=-1)
            base_prop_logit = e_logit + head.prop_cal(prop_feats).squeeze(-1)

            attn_logits, attn_prop = head._query_attention(
                Xq_s, Xq2_s, Mq_s, mem, Xq_sat, Mq_c, scale, training=self.training,
            )

            outcome_logits = solver_bin_logits + head.attn_residual_scale.float() * attn_logits
            prop_logits = base_prop_logit + head.prop_residual_scale.float() * attn_prop
            return outcome_logits, prop_logits, scale, mem

    def _hybrid_heads(
        self,
        X_ctx,
        Z_ctx,
        t,
        y,
        X_q,
        Z_q,
        screen,
        floor,
        aux,
        *,
        M_exp_ctx=None,
        M_exp_q=None,
        outcome_type: str = "binary",
        event_ctx=None,
        role_hints=None,
    ):
        # Training defers the Z-only pass until the main head has been freed.
        # Callers collecting logits in a list still receive both differentiable outputs.
        if isinstance(aux, _SequentialAux) and Z_ctx.shape[1]:
            Z_ctx, Z_q = aux.detach(Z_ctx, Z_q)
        out = self._condition_and_query_hybrid(
            X_ctx,
            Z_ctx,
            t,
            y,
            X_q,
            Z_q,
            M_exp_ctx=M_exp_ctx,
            M_exp_q=M_exp_q,
            always_screen_learned_cols=screen,
            learned_gate_floor=floor,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
        )
        if aux is not None and Z_ctx.shape[1]:
            extra = partial(
                self._condition_and_query_hybrid,
                X_ctx.new_empty((len(X_ctx), 0)),
                Z_ctx,
                t,
                y,
                X_q.new_empty((len(X_q), 0)),
                Z_q,
                learned_gate_floor=floor,
                outcome_type=outcome_type,
                event_ctx=event_ctx,
            )
            if isinstance(aux, _SequentialAux):
                aux.forward = extra
            else:
                aux.append(extra())
        return out

    def forward_multimodal_from_explicit(
        self,
        X_exp_ctx: torch.Tensor,
        X_exp_q: torch.Tensor,
        context_rows: list[dict],
        query_rows: list[dict],
        *,
        M_exp_ctx: torch.Tensor | None = None,
        M_exp_q: torch.Tensor | None = None,
        t_ctx: torch.Tensor | None = None,
        y_ctx: torch.Tensor | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        note_stream: NoteNumericStreamData | None = None,
        precision: str = "auto",
        always_screen_learned_cols: bool | None = None,
        learned_gate_floor: float = 0.0,
        aux_z_collector: list | _SequentialAux | None = None,
        encoder_grad_patients: int | None = None,
        encoder_grad_seed: int | None = None,
    ):
        """Run multimodal PFN given precomputed explicit multimodal features (fast for multi-preset eval).

        ``encoder_grad_patients`` and ``encoder_grad_seed`` make a training pass of the temporal
        encoder partial over the context rows (:meth:`StructuredTemporalEncoder.grad_blocks`).
        """
        device = self.centers.device
        if t_ctx is None or y_ctx is None:
            t_ctx, y_ctx = binary_observations(context_rows, device)
        if self.temporal_encoder is None:
            return self.forward_tabular(
                X_exp_ctx,
                t_ctx,
                y_ctx,
                X_exp_q,
                M_ctx=M_exp_ctx,
                M_q=M_exp_q,
                outcome_type=outcome_type,
                event_ctx=event_ctx,
                role_hints=role_hints,
            )

        all_rows = list(context_rows) + list(query_rows)
        n_ctx = len(context_rows)
        ns = note_stream
        if self.temporal_encoder.has_note_numeric and ns is None:
            from .note_types import strip_note_day_markers

            _, _, _, ns = encode_cohort_notes_and_numbers(
                strip_note_day_markers(all_rows) if self.feature_cfg.note_type_vocab else all_rows,
                self.backbone,
                self.tokenizer,
                device,
                need_sent=False,
                need_latest_sent=False,
                need_num=False,
                need_note_stream=True,
                balanced_sentences=self.feature_cfg.use_balanced_sentences,
                max_sentences=self.feature_cfg.max_sentences,
                batch_size=self.feature_cfg.sent_batch_size,
                max_length=self.feature_cfg.sent_max_length,
                note_chunk_tokens=self.feature_cfg.note_chunk_tokens,
                **(
                    {
                        "need_chunk_stream": bool(self.feature_cfg.note_chunk_stream),
                        "need_note_types": bool(self.feature_cfg.note_type_vocab),
                    }
                    if (self.feature_cfg.note_chunk_stream or self.feature_cfg.note_type_vocab)
                    else {}
                ),
            )
        with _autocast(device, precision):
            Z_all = self.temporal_encoder(
                all_rows, note_stream=ns,
                **_encoder_partial_kwargs(encoder_grad_patients, encoder_grad_seed, context_count=n_ctx),
            )
        Z_ctx = Z_all[:n_ctx]
        Z_q = Z_all[n_ctx:]
        return self._hybrid_heads(
            X_exp_ctx,
            Z_ctx,
            t_ctx,
            y_ctx,
            X_exp_q,
            Z_q,
            always_screen_learned_cols,
            learned_gate_floor,
            aux_z_collector,
            M_exp_ctx=M_exp_ctx,
            M_exp_q=M_exp_q,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
        )

    def forward_notes_only_from_explicit(
        self,
        X_exp_ctx: torch.Tensor,
        X_exp_q: torch.Tensor,
        note_stream_ctx: NoteNumericStreamData | None,
        note_stream_q: NoteNumericStreamData | None,
        t_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        *,
        M_exp_ctx: torch.Tensor | None = None,
        M_exp_q: torch.Tensor | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        precision: str = "auto",
        always_screen_learned_cols: bool | None = None,
        learned_gate_floor: float = 0.0,
        aux_z_collector: list | _SequentialAux | None = None,
        rows_ctx: list[dict] | None = None,
        rows_q: list[dict] | None = None,
        encoder_grad_patients: int | None = None,
        encoder_grad_seed: int | None = None,
    ):
        """Run end-to-end multimodal PFN from precomputed explicit columns with
        ``StructuredTemporalEncoder`` + Tabular head.

        Used by cached ``mmai/v23`` episodes and raw-notes-only cohorts (no structured events,
        ``rows_ctx``/``rows_q`` None), and by Stream-C ``longitudinal`` episodes, whose rows
        carry the patients' structured events and note days (the temporal encoder then reads
        them as it reads a ``longitudinal`` corpus's rows). Falls back cleanly to
        ``self.tabular_head`` for checkpoints without a temporal encoder, or without a
        note-numeric stream when no rows are given. ``encoder_grad_patients`` and
        ``encoder_grad_seed`` make a training pass of the temporal encoder partial over the
        context rows (:meth:`StructuredTemporalEncoder.grad_blocks`); query rows always get
        gradients.
        """
        device = self.centers.device
        enc = self.temporal_encoder
        has_rows = rows_ctx is not None and rows_q is not None
        has_notes = enc is not None and enc.has_note_numeric and note_stream_ctx is not None and note_stream_q is not None
        if enc is None or not (has_rows or has_notes):
            return self.forward_tabular(
                X_exp_ctx,
                t_ctx,
                y_ctx,
                X_exp_q,
                M_ctx=M_exp_ctx,
                M_q=M_exp_q,
                outcome_type=outcome_type,
                event_ctx=event_ctx,
                role_hints=role_hints,
            )
        with _autocast(device, precision):
            Z_ctx = enc(rows_ctx if has_rows else None, note_stream=note_stream_ctx if has_notes else None,
                        **_encoder_partial_kwargs(encoder_grad_patients, encoder_grad_seed))
            Z_q = enc(rows_q if has_rows else None, note_stream=note_stream_q if has_notes else None)
        return self._hybrid_heads(
            X_exp_ctx,
            Z_ctx,
            t_ctx,
            y_ctx,
            X_exp_q,
            Z_q,
            always_screen_learned_cols,
            learned_gate_floor,
            aux_z_collector,
            M_exp_ctx=M_exp_ctx,
            M_exp_q=M_exp_q,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
        )

    def forward(
        self,
        context_rows: list[dict],
        query_rows: list[dict],
        *,
        notes_only: bool = False,
        extra_tabular_ctx: torch.Tensor | np.ndarray | None = None,
        extra_tabular_q: torch.Tensor | np.ndarray | None = None,
        extra_tabular_M_ctx: torch.Tensor | np.ndarray | None = None,
        extra_tabular_M_q: torch.Tensor | np.ndarray | None = None,
        t_ctx: torch.Tensor | None = None,
        y_ctx: torch.Tensor | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        precision: str = "auto",
        always_screen_learned_cols: bool | None = None,
        learned_gate_floor: float = 0.0,
        aux_z_collector: list | _SequentialAux | None = None,
        encoder_grad_patients: int | None = None,
        encoder_grad_seed: int | None = None,
    ):
        """End-to-end longitudinal multimodal (or notes-only) forward pass.

        Optionally prepends pre-structured patient-level tabular covariates
        ``(extra_tabular_ctx, extra_tabular_q)`` onto the explicit multimodal feature matrix so
        they interact directly with both explicit multimodal features and the learned
        ``StructuredTemporalEncoder`` trajectory columns ``Z`` inside ``tabular_head``.
        """
        device = self.centers.device
        need_ns = bool(
            self.temporal_encoder is not None and self.temporal_encoder.has_note_numeric
        )
        X_exp_ctx, X_exp_q, _, note_stream = extract_explicit_features_and_stream(
            context_rows,
            query_rows,
            self.backbone,
            self.tokenizer,
            device,
            self.feature_cfg,
            need_note_stream=need_ns,
            include_struct=not notes_only,
        )
        M_exp_ctx: torch.Tensor | None = None
        M_exp_q: torch.Tensor | None = None
        if extra_tabular_ctx is not None or extra_tabular_q is not None:
            if extra_tabular_ctx is None or extra_tabular_q is None:
                raise ValueError("Pass both extra_tabular_ctx and extra_tabular_q together")
            et_c = torch.as_tensor(extra_tabular_ctx, device=device, dtype=torch.float32)
            et_q = torch.as_tensor(extra_tabular_q, device=device, dtype=torch.float32)
            if et_c.ndim != 2 or et_q.ndim != 2 or et_c.shape[1] != et_q.shape[1]:
                raise ValueError("extra_tabular_ctx and extra_tabular_q must be 2-D with equal column count")
            if et_c.shape[0] != len(context_rows) or et_q.shape[0] != len(query_rows):
                raise ValueError("extra_tabular row counts must match context_rows and query_rows")
            if extra_tabular_M_ctx is not None or extra_tabular_M_q is not None:
                mt_c = (
                    torch.as_tensor(extra_tabular_M_ctx, device=device, dtype=torch.float32)
                    if extra_tabular_M_ctx is not None
                    else (~torch.isfinite(et_c)).float()
                )
                mt_q = (
                    torch.as_tensor(extra_tabular_M_q, device=device, dtype=torch.float32)
                    if extra_tabular_M_q is not None
                    else (~torch.isfinite(et_q)).float()
                )
                M_exp_ctx = torch.cat([mt_c, (~torch.isfinite(X_exp_ctx)).float()], dim=1)
                M_exp_q = torch.cat([mt_q, (~torch.isfinite(X_exp_q)).float()], dim=1)
            n_extra = int(et_c.shape[1])
            X_exp_ctx = torch.cat([et_c, X_exp_ctx], dim=1)
            X_exp_q = torch.cat([et_q, X_exp_q], dim=1)
            if role_hints is not None and n_extra > 0 and X_exp_ctx.shape[1] > n_extra:
                rh_in = (
                    role_hints.to(device=device, dtype=torch.float32)
                    if isinstance(role_hints, torch.Tensor)
                    else torch.as_tensor(role_hints, device=device, dtype=torch.float32)
                )
                if rh_in.ndim == 2 and rh_in.shape == (n_extra, 2):
                    role_hints = torch.cat(
                        [rh_in, rh_in.new_zeros((int(X_exp_ctx.shape[1]) - n_extra, 2))],
                        dim=0,
                    )
        if notes_only:
            if t_ctx is None or y_ctx is None:
                t_ctx, y_ctx = binary_observations(context_rows, device)
            n_ctx = len(context_rows)
            n_tot = n_ctx + len(query_rows)
            ns_ctx = note_stream.slice_patients(0, n_ctx) if note_stream is not None else None
            ns_q = note_stream.slice_patients(n_ctx, n_tot) if note_stream is not None else None
            return self.forward_notes_only_from_explicit(
                X_exp_ctx,
                X_exp_q,
                ns_ctx,
                ns_q,
                t_ctx,
                y_ctx,
                M_exp_ctx=M_exp_ctx,
                M_exp_q=M_exp_q,
                outcome_type=outcome_type,
                event_ctx=event_ctx,
                role_hints=role_hints,
                precision=precision,
                always_screen_learned_cols=always_screen_learned_cols,
                learned_gate_floor=learned_gate_floor,
                aux_z_collector=aux_z_collector,
                encoder_grad_patients=encoder_grad_patients,
                encoder_grad_seed=encoder_grad_seed,
            )
        return self.forward_multimodal_from_explicit(
            X_exp_ctx,
            X_exp_q,
            context_rows,
            query_rows,
            M_exp_ctx=M_exp_ctx,
            M_exp_q=M_exp_q,
            t_ctx=t_ctx,
            y_ctx=y_ctx,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
            note_stream=note_stream,
            precision=precision,
            always_screen_learned_cols=always_screen_learned_cols,
            learned_gate_floor=learned_gate_floor,
            aux_z_collector=aux_z_collector,
            encoder_grad_patients=encoder_grad_patients,
            encoder_grad_seed=encoder_grad_seed,
        )


# ==============================================================================
# 5. CHECKPOINTING, LOADING & ANCHOR REGULARIZATION
# ==============================================================================
def _snapshot_tabular_weights(tabular_head: SparseTabularCausalPFN) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().clone() for k, v in tabular_head.named_parameters() if v.requires_grad}


def _anchor_penalty(
    tabular_head: SparseTabularCausalPFN,
    anchor_snapshot: dict[str, torch.Tensor] | None,
) -> tuple[torch.Tensor, float]:
    """Compute proximal L2-SP penalty ``0.5 * sum((w - w0)^2)`` and RMS parameter drift."""
    zero = tabular_head.centers.new_tensor(0.0)
    if not anchor_snapshot:
        return zero, 0.0
    total_sq = zero
    n_elems = 0
    for name, param in tabular_head.named_parameters():
        ref = anchor_snapshot.get(name)
        if ref is None or not param.requires_grad:
            continue
        diff = param.float() - ref
        total_sq = total_sq + diff.square().sum()
        n_elems += param.numel()
    rms = float(math.sqrt(max(float(total_sq.detach().item()) / max(n_elems, 1), 0.0)))
    return 0.5 * total_sq, rms


#: Config fields added after checkpoints were first written, with the values those used;
#: :func:`config_record` leaves them out while they hold these values.
_ADDED_CONFIG_DEFAULTS = {
    "ExplicitFeatureConfig": {"note_type_vocab": "", "note_chunk_stream": False, "min_chunk_retention": 0.0},
    "MultimodalPFNConfig": {"note_chunk_pooling": False, "note_type_embedding": False},
}


def config_record(cfg) -> dict:
    """``asdict(cfg)`` without later-added fields that hold their defaults, so a checkpoint of an
    earlier recipe records its configuration exactly as before."""
    out = asdict(cfg)
    for key, default in _ADDED_CONFIG_DEFAULTS.get(type(cfg).__name__, {}).items():
        if key in out and out[key] == default:
            del out[key]
    return out


def save_multimodal_pfn_checkpoint(
    path: Path,
    model: MultimodalTabularPFN,
    optimizer,
    scheduler,
    step: int,
    settings: dict,
    prior: PriorConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "format_version": MULTIMODAL_PFN_CHECKPOINT_VERSION,
        "step": int(step),
        "multimodal_pfn": config_record(model.model_cfg),
        "explicit_feature_cfg": config_record(model.feature_cfg),
        "tabular_model": asdict(model.tabular_head.cfg),
        "prior": asdict(prior),
        "backbone_path": model.backbone_path,
        "backbone_config": model.backbone.config.to_dict(),
        "settings": settings,
        "tabular_weights": model.tabular_head.state_dict(),
        "temporal_weights": (
            model.temporal_encoder.state_dict() if model.temporal_encoder is not None else None
        ),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _resolve_stage3_checkpoint(path: str | Path) -> Path:
    """``RUN_DIR/checkpoint.pt`` for a run directory, else the file itself."""

    p = Path(path)
    if p.is_dir():
        p = p / "checkpoint.pt"
    if not p.is_file():
        raise FileNotFoundError(f"init_from: no Stage-3 checkpoint at {p}")
    return p


#: Zero-initialized temporal-encoder modules a source checkpoint may lack (they then keep
#: their zero initialization, which reproduces the source's behavior).
_ZERO_INIT_TEMPORAL_PREFIXES = ("note_chunk_pool.", "note_type_embed.")


def _load_init_state(
    module: nn.Module, state: dict, what: str, source: str | Path | None,
    *, allow_missing_prefixes: tuple[str, ...] = (),
) -> None:
    """Load ``state`` into ``module`` strictly, refusing shape-incompatible checkpoints clearly.

    Keys starting with ``allow_missing_prefixes`` may be absent from ``state`` (they keep
    their current values).
    """

    own = module.state_dict()
    absent_ok = {k for k in set(own) - set(state) if allow_missing_prefixes and k.startswith(allow_missing_prefixes)}
    if absent_ok:
        state = {**state, **{k: own[k] for k in absent_ok}}
    # Allow upgrading 3-row outcome-type embeddings (binary/continuous/survival) to
    # 4-row embeddings (+rmst), keeping the new row at its zero initialization.
    upgraded_keys = {}
    for k in ("outcome_type_embed.weight", "col_outcome_type_embed.weight"):
        if k in own and k in state:
            src_t = state[k]
            dst_t = own[k]
            if (
                src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[1] == dst_t.shape[1]
                and (src_t.shape[0], dst_t.shape[0]) == (3, 4)
            ):
                up = dst_t.clone()
                up[: src_t.shape[0]] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                upgraded_keys[k] = up
    if upgraded_keys:
        state = {**state, **upgraded_keys}
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    mismatched = [
        f"{k}: checkpoint {tuple(state[k].shape)} vs run {tuple(own[k].shape)}"
        for k in own
        if k in state and tuple(state[k].shape) != tuple(own[k].shape)
    ]
    if missing or unexpected or mismatched:
        parts = []
        if mismatched:
            parts.append(f"{len(mismatched)} shape mismatch(es), e.g. {mismatched[:3]}")
        if missing:
            parts.append(f"{len(missing)} missing key(s), e.g. {missing[:3]}")
        if unexpected:
            parts.append(f"{len(unexpected)} unexpected key(s), e.g. {unexpected[:3]}")
        raise ValueError(
            f"init_from {source}: the {what} weights do not fit this run's configuration "
            f"(shape-incompatible checkpoint): " + "; ".join(parts)
        )
    module.load_state_dict(state, strict=True)


_BACKBONE_IDENTITY_KEYS = ("model_type", "hidden_size", "num_hidden_layers", "vocab_size")


def _load_init_temporal_and_check_backbone(
    model: MultimodalTabularPFN, src: dict, source: str | Path | None
) -> None:
    """Warm-start the temporal encoder from a Stage-3 checkpoint; refuse another backbone."""

    src_bc = src.get("backbone_config") or {}
    cur_bc = model.backbone.config.to_dict()
    diff = {
        k: (src_bc.get(k), cur_bc.get(k))
        for k in _BACKBONE_IDENTITY_KEYS
        if k in src_bc and src_bc.get(k) != cur_bc.get(k)
    }
    if diff:
        raise ValueError(f"init_from {source}: the checkpoint used another backbone (checkpoint, run): {diff}")
    src_t = src.get("temporal_weights")
    if model.temporal_encoder is None:
        if src_t is not None:
            raise ValueError(
                f"init_from {source}: the checkpoint has a temporal encoder but this run has none "
                f"(learned_temporal_dim=0)"
            )
        return
    if src_t is None:
        raise ValueError(f"init_from {source}: the checkpoint has no temporal encoder weights")
    _load_init_state(
        model.temporal_encoder, src_t, "temporal encoder", source,
        allow_missing_prefixes=_ZERO_INIT_TEMPORAL_PREFIXES,
    )


def _load_frozen_backbone(backbone_path: str | Path, device: str | torch.device):
    tokenizer = AutoTokenizer.from_pretrained(backbone_path)
    backbone = AutoModel.from_pretrained(backbone_path).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    return backbone, tokenizer


def load_multimodal_pfn_run(
    run_dir: str | Path,
    device: str = "cpu",
    *,
    prefer_best: bool = False,
    backbone_override: str | Path | None = None,
    requested_outcome: str | None = None,
) -> tuple[MultimodalTabularPFN, dict]:
    """Load a trained ``MultimodalTabularPFN`` checkpoint cleanly for evaluation or resuming."""
    run_dir = Path(run_dir)
    ckpt_path = run_dir / "best_checkpoint.pt"
    if not prefer_best or not ckpt_path.is_file():
        ckpt_path = run_dir / "checkpoint.pt"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    bpath = str(backbone_override or saved.get("backbone_path") or "")
    if not bpath:
        raise FileNotFoundError(f"Checkpoint {ckpt_path} has no valid backbone_path")
    tab_head = SparseTabularCausalPFN.from_checkpoint(saved, device, multimodal=True)
    if requested_outcome is not None:
        tab_head.check_outcome_type(requested_outcome)
    backbone, tokenizer = _load_frozen_backbone(bpath, device)

    raw_model_cfg = saved.get("multimodal_pfn")
    if raw_model_cfg is None:
        raw_model_cfg = saved["option" + "_b"]
    raw_feat_cfg = saved.get("explicit_feature_cfg") or saved["feature_cfg"]
    model_cfg = MultimodalPFNConfig(**raw_model_cfg)
    feat_cfg = ExplicitFeatureConfig(**raw_feat_cfg)
    model = MultimodalTabularPFN(
        backbone,
        tokenizer,
        tab_head,
        model_cfg,
        feat_cfg,
        backbone_path=bpath,
    ).to(device)
    if model.temporal_encoder is not None and saved.get("temporal_weights") is not None:
        model.temporal_encoder.load_state_dict(saved["temporal_weights"], strict=True)
    model.eval()
    return model, saved


# ==============================================================================
# 6. UNIFIED MIXED EPISODE PREFETCHER (MULTIMODAL + TABULAR REPLAY)
# ==============================================================================
def _file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes (streamed)."""

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_prior_library(path: str | Path) -> Path:
    """Absolute path of a prior library file (relative paths: the working directory, then the
    repository root; ``oci.tabular_pfn.program_prior.resolve_library_path``)."""

    from oci.tabular_pfn.program_prior import resolve_library_path

    return resolve_library_path(path)


def _prior_with_library(prior: PriorConfig, library_path: str | Path | None) -> PriorConfig:
    """``prior`` drawing its tabular studies from ``library_path`` (unchanged when ``None``)."""

    if library_path is None:
        return prior
    if "library_path" not in {f.name for f in fields(PriorConfig)}:
        raise RuntimeError("this oci.tabular_pfn.prior.PriorConfig has no library_path field")
    return replace(prior, library_path=str(library_path))


def _load_checked_library(path: str | Path, sha256: str):
    """Load a prior library and check its file hash."""

    from oci.tabular_pfn.program_prior import load_library

    lib = load_library(str(path))
    if str(lib.sha256) != str(sha256):
        raise RuntimeError(f"prior library {path} has SHA-256 {lib.sha256}, expected {sha256}")
    return lib


_WORKER_LIBRARY_SAMPLERS: dict[tuple[str, str], object] = {}


def _get_worker_library_sampler(ref):
    """``rng -> program`` sampler for a ``(library_path, sha256)`` reference (cached per process)."""

    if ref is None:
        return None
    key = (str(ref[0]), str(ref[1]))
    sampler = _WORKER_LIBRARY_SAMPLERS.get(key)
    if sampler is None:
        from oci.tabular_pfn.program_prior import record_sampler

        sampler = record_sampler(_load_checked_library(*key))
        _WORKER_LIBRARY_SAMPLERS[key] = sampler
    return sampler


def _mixed_episode_worker(job):
    kind = job[0]
    if kind == "multimodal":
        _, args = job
        rows, prov = _simulate_for_design(*args)
        return "multimodal", rows, prov
    if kind == "multimodal_presence":
        from synthetic_data.longitudinal import sample_informative_presence_episode

        # (kind, design, seed, step, size, micro_step, paraphrase_ref[, held_out[, library_ref, library_prob[, include_extra_tabular, n_ctx, endpoint]]])
        _, design, seed, step, size, micro_step, pbank_ref, *rest = job
        held_out = bool(rest[0]) if rest else False
        library_ref = rest[1] if len(rest) > 1 else None
        library_prob = float(rest[2]) if len(rest) > 2 else 0.0
        include_extra_tabular = bool(rest[3]) if len(rest) > 3 else False
        p_bank = _get_worker_paraphrase_bank(pbank_ref)
        library = _get_worker_library_sampler(library_ref) if library_prob > 0.0 else None
        rows, prov = sample_informative_presence_episode(
            design,
            seed,
            step,
            size,
            paraphrase_bank=p_bank,
            micro_step=micro_step,
            held_out=held_out,
            library=library,
            library_prob=library_prob if library is not None else 0.0,
            n_ctx=rest[4] if len(rest) > 4 else None,
            endpoint=rest[5] if len(rest) > 5 else "binary",
            include_conversion_effect=True,
            include_extra_tabular=include_extra_tabular,
        )
        return "multimodal_presence", rows, prov
    if kind == "tabular":
        _, seed, n_ctx, n_q, num_features, prior_dict = job
        prior = PriorConfig(**prior_dict)
        ep = sample_tabular_study(seed, n_ctx + n_q, n_ctx=n_ctx, num_features=num_features, prior=prior)
        return "tabular", ep, {"n_ctx": n_ctx, "n_q": n_q, "p": int(ep["X"].shape[1])}
    raise ValueError(f"Unknown mixed episode kind: {kind!r}")


@contextmanager
def _rich_prefetch(jobs, prepare, *, enabled):
    """Overlap one CPU chart decode with training, without copying decoded records via IPC.

    Only the calling thread projects to the device. The iterator follows the same
    rank-local schedule as training, including skipped studies and restarts.
    """
    if not enabled:
        def synchronous(key):
            project = prepare(key)
            return project() if project is not None else None

        yield synchronous
        return

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="rich-cpu") as pool:
        def submit():
            key = next(jobs, None)
            return key, pool.submit(prepare, key) if key is not None else None

        key, future = submit()

        def consume(expected):
            nonlocal key, future
            if key != expected or future is None:
                raise RuntimeError(f"Stream C prefetch order mismatch: expected {expected}, got {key}")
            project = future.result()
            key, future = submit()
            return project() if project is not None else None

        yield consume


def _detach_rich_head(meta, detach_notes):
    """Partial charts provide robustness supervision to the encoder only."""
    return meta["capture"] != "reference" or (detach_notes and meta["obs_mode"] == "notes_only")


class _MixedEpisodePrefetcher:
    """Overlap CPU episode simulation (longitudinal + tabular) with GPU compute deterministically."""

    def __init__(self, jobs, *, num_workers: int = 0, max_inflight: int | None = None):
        self._jobs = iter(jobs)
        self._num_workers = int(num_workers)
        self._executor = None
        self._pending: deque = deque()
        if self._num_workers <= 0:
            self._max_inflight = 0
        elif max_inflight is not None:
            self._max_inflight = max(1, int(max_inflight))
        else:
            # Cap buffered episodes tightly so large paraphrased N=5,000 studies keep host RAM low
            self._max_inflight = min(max(self._num_workers, 2), 4)

    def __enter__(self):
        if self._num_workers > 0:
            ctx = multiprocessing.get_context("spawn")
            pool_kwargs = {"max_workers": self._num_workers, "mp_context": ctx}
            if "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor.__init__).parameters:
                pool_kwargs["max_tasks_per_child"] = 64
            self._executor = ProcessPoolExecutor(**pool_kwargs)
            self._fill()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._pending.clear()

    def _fill(self):
        while len(self._pending) < self._max_inflight:
            try:
                meta, job = next(self._jobs)
            except StopIteration:
                break
            self._pending.append((meta, self._executor.submit(_mixed_episode_worker, job)))

    def next_item(self):
        if self._executor is None:
            meta, job = next(self._jobs)
            kind, payload, prov = _mixed_episode_worker(job)
            return meta, kind, payload, prov
        meta, fut = self._pending.popleft()
        self._fill()
        kind, payload, prov = fut.result()
        return meta, kind, payload, prov


# ==============================================================================
# 7. EVALUATION (DEV + HELD-OUT PARAPHRASED BENCHMARK)
# ==============================================================================
def _score_multimodal_pfn_episode(
    model: MultimodalTabularPFN,
    rows: list[dict],
    context_size: int,
    *,
    notes_only: bool = False,
    precision: str = "auto",
    outcome_type: str = "binary",
    t_ctx: torch.Tensor | None = None,
    y_ctx: torch.Tensor | None = None,
    event_ctx: torch.Tensor | None = None,
    truth_override: np.ndarray | None = None,
    extra_tabular_ctx: np.ndarray | torch.Tensor | None = None,
    extra_tabular_q: np.ndarray | torch.Tensor | None = None,
    extra_tabular_M_ctx: np.ndarray | torch.Tensor | None = None,
    extra_tabular_M_q: np.ndarray | torch.Tensor | None = None,
    role_hints: np.ndarray | torch.Tensor | None = None,
) -> dict:
    device = model.centers.device
    ctx_rows = rows[:context_size]
    q_rows = rows[context_size:]
    otype = str(outcome_type)
    outcome_logits, prop_logits, scale, _ = model(
        ctx_rows,
        q_rows,
        notes_only=notes_only,
        extra_tabular_ctx=extra_tabular_ctx,
        extra_tabular_q=extra_tabular_q,
        extra_tabular_M_ctx=extra_tabular_M_ctx,
        extra_tabular_M_q=extra_tabular_M_q,
        t_ctx=t_ctx,
        y_ctx=y_ctx,
        outcome_type=otype,
        event_ctx=event_ctx,
        role_hints=role_hints,
        precision=precision,
    )
    pred = model.risks(outcome_logits, scale).detach().cpu().numpy()
    if truth_override is not None:
        truth = np.asarray(truth_override, dtype=np.float32)
    else:
        truth = np.asarray([[r[k] for k in TARGETS] for r in q_rows], dtype=np.float32)

    if t_ctx is None or y_ctx is None:
        t_use, y_use = binary_observations(ctx_rows, device)
    else:
        t_use, y_use = t_ctx.to(device), y_ctx.to(device)
    if otype == "binary":
        rates = ArmScale.from_context(t_use, y_use).rate
        arm_mean_ite = float((rates[1] - rates[0]).item())
        ridge_ite = _ridge_t_learner_cate(ctx_rows, q_rows)
        outcome_scale = 1.0
    elif otype == "continuous":
        y_np = y_use.detach().float().cpu().numpy()
        t_np = t_use.detach().float().cpu().numpy()
        m1 = float(y_np[t_np > 0.5].mean()) if np.any(t_np > 0.5) else float(y_np.mean())
        m0 = float(y_np[t_np <= 0.5].mean()) if np.any(t_np <= 0.5) else float(y_np.mean())
        arm_mean_ite = m1 - m0
        ridge_ite = _ridge_t_learner_cate(ctx_rows, q_rows, continuous_y=y_np)
        outcome_scale = evaluation_scale(otype, y_np)
    elif otype == "rmst":
        arm_mean_ite = float((scale.rate[1] - scale.rate[0]).item())
        ridge_ite = None
        outcome_scale = 1.0
    else:
        from oci.tabular_pfn.outcomes import cox_arm_log_hazard_centers

        if event_ctx is None:
            raise ValueError("Survival evaluation requires event_ctx")
        ev_use = event_ctx.to(device)
        centers, _, _ = cox_arm_log_hazard_centers(y_use.float(), ev_use.float(), t_use.float())
        arm_mean_ite = float((centers[1] - centers[0]).item())
        ridge_ite = None
        outcome_scale = 1.0

    prop_err = None
    if all(r.get(PROPENSITY_COL) is not None for r in q_rows):
        prop_pred = prop_logits.float().sigmoid().detach().cpu().numpy()
        prop_true = np.asarray([r[PROPENSITY_COL] for r in q_rows], dtype=np.float32)
        prop_err = prop_pred - prop_true

    pred_ite = pred[:, 1] - pred[:, 0]
    true_ite = truth[:, 1] - truth[:, 0]
    return dict(
        pred_ite=pred_ite,
        true_ite=true_ite,
        arm_err=(pred - truth).ravel(),
        arm_mean_err=arm_mean_ite - true_ite,
        ridge_err=None if ridge_ite is None else ridge_ite - true_ite,
        prop_err=prop_err,
        outcome_type=otype,
        outcome_scale=outcome_scale,
    )


def _large_selection_seed(generator: str, regular: int, large: int) -> int:
    """Reserve the upper part of this stream's selection tier for the large monitor."""
    from oci.evaluation.tiers import TierRegistry

    registry = TierRegistry.load()
    offset = max(128, int(regular))
    registry.episode_seeds(generator, "selection", offset + int(large))
    return registry.base_seed(generator, "selection") + offset


def _v23_selection_seed() -> int:
    from oci.evaluation.tiers import TierRegistry

    return TierRegistry.load().base_seed("mmai_v23", "selection")


def _encoder_grad_kwargs(grad_patients: int | None, seed: int, step: int, micro_idx: int) -> dict:
    """Partial-gradient arguments of one training micro-step (none without ``grad_patients``)."""
    if grad_patients is None:
        return {}
    grad_seed = int(np.random.default_rng([int(seed), int(step), int(micro_idx), 6151]).integers(2**62))
    return {"encoder_grad_patients": int(grad_patients), "encoder_grad_seed": grad_seed}


def _v23_rich_kwargs(feature_cfg: ExplicitFeatureConfig, shift_gaps, *, host_note_stream: bool = False) -> dict:
    """Stream-A episode options of the rich recipe (none for the other feature presets) and, with
    ``host_note_stream``, a note stream kept on the host."""
    out: dict = {}
    if host_note_stream:
        out["host_note_stream"] = True
    if feature_cfg.note_chunk_stream:
        out["include_chunk_stream"] = True
    if feature_cfg.note_type_vocab:
        out["note_type_vocab"] = feature_cfg.note_type_vocab
    if shift_gaps is not None:
        out["note_day_shift_gaps"] = shift_gaps
    return out


def _rich_selection_seed() -> int:
    from oci.evaluation.tiers import TierRegistry

    return TierRegistry.load().base_seed("rich_records", "selection")


def _harness_summary(records: list[dict]) -> dict:
    """Cohort-level summaries of model, raw arm-mean, and ridge CATEs (cate_metrics)."""

    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, score_cohorts, summarize

    preds, truths = [], {}
    for index, rec in enumerate(records):
        cohort = f"study_{index:05d}"
        true_ite = np.asarray(rec["true_ite"], dtype=np.float64)
        otype = str(rec.get("outcome_type", "binary"))
        oscale = rec.get("outcome_scale")
        truths[cohort] = CohortTruth(
            cohort_id=cohort,
            true_ite=true_ite,
            outcome_type=otype,
            outcome_scale=None if oscale is None else float(oscale),
        )
        preds.append(CohortPrediction(cohort_id=cohort, method="model", cate=rec["pred_ite"]))
        preds.append(CohortPrediction(cohort_id=cohort, method="arm_mean_raw",
                                      cate=true_ite + np.asarray(rec["arm_mean_err"])))
        if rec["ridge_err"] is not None:
            preds.append(CohortPrediction(cohort_id=cohort, method="ridge_t",
                                          cate=true_ite + np.asarray(rec["ridge_err"])))
    return summarize(score_cohorts(preds, truths), n_boot=1000)


def _stream_b_visibility(kind, prov, notes_only_prob, seed, step, micro_idx):
    """Choose the same visible feeds for outcome generation and prediction."""
    if kind == "multimodal_presence":
        return bool(prov.get("notes_only", False)), prov.get("active_modalities")
    if notes_only_prob > 0.0:
        rng = np.random.default_rng([seed, step, micro_idx, 104729])
        if rng.random() < notes_only_prob:
            return True, ("notes",)
    return False, prov.get("active_modalities")


def _stream_b_hints(prov, n_ctx, probability, outcome, converted=None):
    """Build hints on the converted role scale and only from usable context columns."""
    from oci.tabular_pfn.outcomes import sample_training_role_hints
    if not probability or "extra_tabular_roles" not in prov:
        return None
    roles = prov["extra_tabular_roles"]
    meta = converted["meta"] if converted is not None else prov
    homogeneous = (meta.get("rmst", {}).get("effect_structure") in ("zero", "homogeneous")
                   if outcome == "rmst" else meta.get("is_structural_constant", False))
    if homogeneous:
        roles = prov["extra_tabular_baseline_roles"]
    return sample_training_role_hints(roles, np.random.default_rng(prov["role_hint_seed"]),
                                      prob=probability, context=prov["extra_tabular"][:n_ctx])


def _stream_b_endpoint(prior, seed):
    from oci.tabular_pfn.prior import sample_outcome_type
    return sample_outcome_type(prior, np.random.default_rng(seed)) if prior else "binary"


def _record_censor_score(rows, n_ctx=None, active_modalities=None):
    """Use the same visible modalities for all patients, including zero counts."""
    from .record_capture import utilization_censor_score

    n = len(rows) if n_ctx is None else n_ctx
    active = {"notes", "encounters", "labs", "vitals", "pros"} if active_modalities is None else set(active_modalities)
    counts = [len(r.get("notes") or ()) for r in rows] if "notes" in active else np.zeros(len(rows))
    return utilization_censor_score(np.log1p(counts), n, rows=rows, feeds=active)


@torch.inference_mode()
def evaluate_multimodal_pfn(
    model: MultimodalTabularPFN,
    *,
    seed: int = 42,
    studies: int = 32,
    context_size: int = 5000,
    query_size: int = 64,
    bank: dict | None = None,
    precision: str = "auto",
    num_workers: int = 0,
    max_inflight: int | None = None,
    paraphrase_bank_path: str | Path | None = None,
    purpose: str | None = None,
    use_informative_presence_stream: bool = False,
    prior: PriorConfig | None = None,
    stream_b_tabular_prob: float = 0.0,
    unified_prior=None,
    include_legacy_presence: bool = True,
    _legacy_presence=False,
) -> dict:
    """Evaluate ``MultimodalTabularPFN`` on held-out longitudinal studies.

    With ``purpose`` (``"selection"`` or ``"validation_final"``), the seed and the
    subset of held-out designs come from the tier registry
    (``benchmarks/pfn_tiers.json``). The result adds ``harness``: cohort-level
    summaries from ``oci.evaluation.cate_metrics``.
    """
    was_training = model.training
    model.eval()
    designs = split_designs(bank, "held_out")
    if purpose is not None:
        from oci.evaluation.tiers import TierRegistry

        registry = TierRegistry.load()
        seed = registry.base_seed("nemotron_longitudinal", purpose)
        if designs is not None:
            keep = set(registry.design_split([str(d["id"]) for d in designs], purpose))
            designs = [d for d in designs if str(d["id"]) in keep]
    train_cancers = (
        {d["question"]["cancer"] for d in bank["designs"] if d["question"]["split"] == "train"}
        if bank is not None
        else set()
    )
    records = []
    by_design: dict[str, list[dict]] = {}
    by_width: dict[str, list[dict]] = {}
    by_gen: dict[str, list[dict]] = {}
    by_outcome_type: dict[str, list[dict]] = {}

    pbank_str = str(paraphrase_bank_path) if paraphrase_bank_path else None
    eval_multi_outcome = bool(
        prior is not None and (prior.continuous_outcome_prob > 0.0 or prior.survival_outcome_prob > 0.0)
    )
    eval_role_hint_prob = (
        float(prior.role_hint_prob)
        if (prior is not None and model.tabular_head.cfg.enable_role_hints and prior.role_hint_prob > 0.0)
        else 0.0
    )
    eval_tab_prob = float(stream_b_tabular_prob) if use_informative_presence_stream else 0.0
    dev = model.centers.device

    if not _legacy_presence and unified_prior is None and prior and prior.library_path:
        from oci.tabular_pfn.program_prior import load_library, UnifiedPrior
        candidate = load_library(prior.library_path)
        if isinstance(candidate, UnifiedPrior):
            unified_prior = candidate
    ref = (str(unified_prior.path), unified_prior.sha256) if unified_prior is not None else None

    def _eval_jobs():
        for step in range(1, studies + 1):
            design = _select_episode_design(seed, step, True, designs)
            if use_informative_presence_stream:
                inc_tab = bool(
                    eval_tab_prob > 0.0
                    and float(np.random.default_rng([seed, step, 0x544142]).random()) < eval_tab_prob
                )
                if ref or inc_tab or eval_role_hint_prob > 0.0:
                    job = (
                        "multimodal_presence",
                        design,
                        2 * seed + 1,
                        step,
                        context_size + query_size,
                        0,
                        pbank_str,
                        True,
                        ref,
                        float(ref is not None),
                        inc_tab,
                        context_size,
                        _stream_b_endpoint(prior, [seed, step, 524287]),
                    )
                else:
                    job = (
                        "multimodal_presence",
                        design,
                        2 * seed + 1,
                        step,
                        context_size + query_size,
                        0,
                        pbank_str,
                        True,
                    )
                yield (step, job)
            else:
                yield (
                    step,
                    (
                        "multimodal",
                        (
                            design,
                            seed,
                            step,
                            True,
                            context_size + query_size,
                            model.schema_version,
                            0,
                            False,
                            pbank_str,
                        ),
                    ),
                )

    progress_every = max(studies // 20, 25) if studies >= 50 else 0
    t0 = time.monotonic()
    with _MixedEpisodePrefetcher(
        _eval_jobs(), num_workers=num_workers, max_inflight=max_inflight
    ) as prefetcher:
        for done_idx in range(1, studies + 1):
            step_meta, _, rows, prov = prefetcher.next_item()
            conv = None
            ep_otype = str(prov.get("outcome_type", "binary"))
            ep_t_ctx = ep_y_ctx = ep_ev_ctx = None
            truth_override = None
            if ep_otype == "binary" and eval_multi_outcome:
                from oci.tabular_pfn.prior import convert_study_outcome, sample_outcome_type

                out_rng = np.random.default_rng([seed, int(step_meta), 524287])
                ep_otype = sample_outcome_type(prior, out_rng)
                if ep_otype != "binary":
                    t_all = np.asarray([r["treatment_indicator"] for r in rows], dtype=np.float32)
                    y_all = np.asarray([r["outcome_indicator"] for r in rows], dtype=np.float32)
                    y0_all = np.asarray([r[TARGETS[0]] for r in rows], dtype=np.float32)
                    y1_all = np.asarray([r[TARGETS[1]] for r in rows], dtype=np.float32)
                    pr_all = np.asarray([r[PROPENSITY_COL] for r in rows], dtype=np.float32)
                    conv = convert_study_outcome(
                        {
                            "t": t_all,
                            "y": y_all,
                            "_conversion_effect": prov.get("_conversion_effect"),
                            "_unified": prov.get("_unified"),
                            "true_y0": y0_all,
                            "true_y1": y1_all,
                            "true_ite": y1_all - y0_all,
                            "true_propensity": pr_all,
                            "meta": {
                                "outcome_type": "binary",
                                "is_null_hte": bool(prov.get("is_null_hte", False)),
                            },
                        },
                        ep_otype,
                        out_rng,
                        censor_score=_record_censor_score(rows, context_size, prov.get("active_modalities")),
                    )
                    ep_t_ctx = torch.from_numpy(conv["t"][:context_size]).to(dev)
                    ep_y_ctx = torch.from_numpy(conv["y"][:context_size]).to(dev)
                    if ep_otype in ("survival", "rmst"):
                        ep_ev_ctx = torch.from_numpy(conv["event"][:context_size]).to(dev)
                    if ep_otype == "survival":
                        eta_obs_ctx = np.where(
                            conv["t"][:context_size] > 0.5,
                            conv["true_y1"][:context_size],
                            conv["true_y0"][:context_size],
                        )
                        ctx_center = float(eta_obs_ctx.mean())
                        q0 = conv["true_y0"][context_size:] - ctx_center
                        q1 = conv["true_y1"][context_size:] - ctx_center
                    else:
                        q0 = conv["true_y0"][context_size:]
                        q1 = conv["true_y1"][context_size:]
                    truth_override = np.stack([q0, q1], axis=1).astype(np.float32)
            elif ep_otype != "binary":
                t_all = np.asarray([r["treatment_indicator"] for r in rows], dtype=np.float32)
                y_all = np.asarray([r["outcome_indicator"] for r in rows], dtype=np.float32)
                y0_all = np.asarray([r[TARGETS[0]] for r in rows], dtype=np.float32)
                y1_all = np.asarray([r[TARGETS[1]] for r in rows], dtype=np.float32)
                if ep_otype == "survival" and prior is not None and str(prior.survival_estimand) == "rmst":
                    from oci.tabular_pfn.prior import convert_study_outcome

                    out_rng = np.random.default_rng([seed, int(step_meta), 524287])
                    pr_all = np.asarray([r[PROPENSITY_COL] for r in rows], dtype=np.float32)
                    ev_all = np.asarray([r["event_indicator"] for r in rows], dtype=np.float32)
                    conv = convert_study_outcome(
                        {
                            "t": t_all,
                            "y": y_all,
                            "event": ev_all,
                            "_conversion_effect": prov.get("_conversion_effect"),
                            "true_y0": y0_all,
                            "true_y1": y1_all,
                            "true_ite": y1_all - y0_all,
                            "true_propensity": pr_all,
                            "meta": {
                                "outcome_type": "survival",
                                "is_null_hte": bool(prov.get("is_null_hte", False)),
                            },
                        },
                        "rmst",
                        out_rng,
                        censor_score=_record_censor_score(rows, context_size, prov.get("active_modalities")),
                    )
                    ep_otype = "rmst"
                    ep_t_ctx = torch.from_numpy(conv["t"][:context_size]).to(dev)
                    ep_y_ctx = torch.from_numpy(conv["y"][:context_size]).to(dev)
                    ep_ev_ctx = torch.from_numpy(conv["event"][:context_size]).to(dev)
                    q0 = conv["true_y0"][context_size:]
                    q1 = conv["true_y1"][context_size:]
                else:
                    ep_t_ctx = torch.from_numpy(t_all[:context_size]).to(dev)
                    ep_y_ctx = torch.from_numpy(y_all[:context_size]).to(dev)
                    if ep_otype in ("survival", "rmst"):
                        ev_all = np.asarray([r["event_indicator"] for r in rows[:context_size]], dtype=np.float32)
                        ep_ev_ctx = torch.from_numpy(ev_all[:context_size]).to(dev)
                    if ep_otype == "survival":
                        eta_obs_ctx = np.where(
                            t_all[:context_size] > 0.5, y1_all[:context_size], y0_all[:context_size]
                        )
                        ctx_center = float(eta_obs_ctx.mean())
                        q0 = y0_all[context_size:] - ctx_center
                        q1 = y1_all[context_size:] - ctx_center
                    else:
                        q0 = y0_all[context_size:]
                        q1 = y1_all[context_size:]
                truth_override = np.stack([q0, q1], axis=1).astype(np.float32)

            et_all = prov.get("extra_tabular")
            et_m_all = prov.get("extra_tabular_M")
            et_rh = _stream_b_hints(prov, context_size, eval_role_hint_prob, ep_otype, conv)
            rec = _score_multimodal_pfn_episode(
                model,
                rows,
                context_size,
                notes_only=bool(prov.get("notes_only", False)),
                precision=precision,
                outcome_type=ep_otype,
                t_ctx=ep_t_ctx,
                y_ctx=ep_y_ctx,
                event_ctx=ep_ev_ctx,
                truth_override=truth_override,
                extra_tabular_ctx=et_all[:context_size] if et_all is not None else None,
                extra_tabular_q=et_all[context_size:] if et_all is not None else None,
                extra_tabular_M_ctx=et_m_all[:context_size] if et_m_all is not None else None,
                extra_tabular_M_q=et_m_all[context_size:] if et_m_all is not None else None,
                role_hints=et_rh,
            )
            if ep_otype == "rmst":
                source = prov if prov.get("outcome_type") == "rmst" else conv["meta"]
                rec["horizon_days"] = source["horizon_days"]
            del rows
            records.append(rec)
            by_outcome_type.setdefault(ep_otype, []).append(rec)
            if done_idx % 16 == 0:
                _release_host_memory()
            if designs:
                by_design.setdefault(prov["design_id"], []).append(rec)
                by_width.setdefault(_width_bucket(prov["width"]), []).append(rec)
                gen_key = (
                    "seen_cancer_new_question"
                    if prov["cancer"] in train_cancers
                    else "unseen_cancer"
                )
                by_gen.setdefault(gen_key, []).append(rec)
            if progress_every and (done_idx % progress_every == 0 or done_idx == studies):
                elapsed = time.monotonic() - t0
                eta = elapsed * (studies - done_idx) / done_idx
                print(
                    f"[multimodal_pfn eval] {done_idx}/{studies} studies "
                    f"({elapsed / 60.0:.1f}m elapsed, ~{eta / 60.0:.1f}m left)",
                    file=sys.stderr,
                    flush=True,
                )

    result = _aggregate_eval(records)
    result["eval_seed"] = int(seed)
    result["eval_purpose"] = purpose or "development"
    result["harness"] = _harness_summary(records)
    result.update(training_monitor_metrics(records))
    for ot, metrics in result.get("by_outcome_type", {}).items():
        metrics.update(_aggregate_eval(by_outcome_type[ot]))
        metrics["mean_within_study_cate_pearson"] = metrics["within_study_cate_pearson"]
    if designs:
        result["by_width"] = {k: _aggregate_eval(v) for k, v in sorted(by_width.items())}
        result["by_generalization"] = {k: _aggregate_eval(v) for k, v in sorted(by_gen.items())}
        result["held_out_designs"] = {
            key: dict(
                studies=len(vals),
                cate_rmse=float(
                    np.sqrt(
                        np.mean(
                            np.concatenate([r["pred_ite"] - r["true_ite"] for r in vals]) ** 2
                        )
                    )
                ),
            )
            for key, vals in by_design.items()
        }
    if was_training:
        model.train()
    if ref and use_informative_presence_stream:
        result["mechanism_source"] = unified_prior.name
        if not include_legacy_presence:
            return result
        result["legacy_presence"] = evaluate_multimodal_pfn(
            model, seed=seed, studies=studies, context_size=context_size, query_size=query_size,
            bank=bank, precision=precision, num_workers=num_workers, max_inflight=max_inflight,
            paraphrase_bank_path=paraphrase_bank_path, purpose=purpose, use_informative_presence_stream=True,
            prior=prior, stream_b_tabular_prob=stream_b_tabular_prob, _legacy_presence=True,
        )
    return result


# ==============================================================================
# 8. MIXED EPISODE TRAINING LOOP (MULTIMODAL + V23 + TABULAR REPLAY)
# ==============================================================================
def _sample_log_uniform_int(rng: np.random.Generator, lo: int, hi: int) -> int:
    if lo >= hi:
        return int(lo)
    val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return int(max(lo, min(hi, round(val))))


def _assigned_studies(kinds, ranges, seed, step, group):
    """Partition a global step by estimated work without changing any episode draw.

    Study attention is quadratic. Record encoders add patient-wise work. Give
    the largest jobs first to the least loaded rank, then visit local studies
    in original micro-step order. The tabular feature draw uses the RNG just
    after its context draw, as in single-device training.
    """
    jobs, costs = [], []
    for i, kind in enumerate(kinds):
        rng = np.random.default_rng([seed, step, i, 7919])
        n = _sample_log_uniform_int(rng, *ranges[kind])
        jobs.append((i, kind, n, rng))
        costs.append(n * (n + (1000 if kind == "tabular" else 4000)))
    return [jobs[i] for i in group.local_indices(costs)]


def _set_tabular_head_trainable(model: MultimodalTabularPFN, trainable: bool) -> None:
    """Toggle ``requires_grad`` and train/eval mode on ``model.tabular_head`` atomically.

    Respects permanent ``freeze_cate_gates`` locks so locked CATE-gating parameters
    remain strictly frozen during Phase-3b co-adaptation.
    """
    head = model.tabular_head
    lock_cate = bool(model.model_cfg.freeze_cate_gates)
    for name, param in head.named_parameters():
        if lock_cate and _is_cate_gate_param(name):
            param.requires_grad_(False)
        else:
            param.requires_grad_(trainable)
    head.train(trainable)


@contextmanager
def _temporary_freeze_tabular_head(model: MultimodalTabularPFN, freeze: bool):
    """Temporarily freeze ``model.tabular_head`` during a single micro-step.

    Gradients still flow faithfully through the frozen head back into
    ``model.temporal_encoder`` (and residual text/numeric adapters), while
    ``tabular_head`` parameters accumulate zero gradient from this micro-step.
    """
    if not freeze:
        yield
        return
    head = model.tabular_head
    was_training = head.training
    prev_req = [param.requires_grad for param in head.parameters()]
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    try:
        yield
    finally:
        for param, req in zip(head.parameters(), prev_req):
            param.requires_grad_(req)
        head.train(was_training)


def _build_multimodal_pfn_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    steps: int,
    warmup_steps: int,
    tab_group_idx: int | None,
    tabular_freeze_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build cosine-with-warmup scheduler with optional delayed Phase-3b unfreeze for tabular head."""
    total_steps = max(int(steps), 1)
    wu = min(max(int(warmup_steps), 0), total_steps)
    freeze_k = max(0, int(tabular_freeze_steps))
    if freeze_k <= 0 or tab_group_idx is None:
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=wu,
            num_training_steps=total_steps,
        )

    def _temp_lambda(cur_step: int) -> float:
        if wu > 0 and cur_step < wu:
            return float(cur_step) / float(max(1, wu))
        progress = float(cur_step - wu) / float(max(1, total_steps - wu))
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    rem = max(1, total_steps - freeze_k)
    tab_wu = min(max(1, wu), rem)

    def _tab_lambda(cur_step: int) -> float:
        if cur_step < freeze_k:
            return 0.0
        pos = cur_step - freeze_k
        if pos < tab_wu:
            return float(pos + 1) / float(tab_wu)
        peak_pos = tab_wu - 1
        decay_steps = max(1, rem - peak_pos)
        progress = min(1.0, max(0.0, float(pos - peak_pos) / float(decay_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    lambdas = [
        _tab_lambda if idx == tab_group_idx else _temp_lambda
        for idx in range(len(optimizer.param_groups))
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


def train_multimodal_pfn(
    *,
    run_dir: str | Path,
    tabular_init_dir: str | Path | None,
    backbone_path: str | Path,
    structured_init_dir: str | Path | None = None,
    design_bank_path: str | Path | None = DEFAULT_BANK,
    paraphrase_bank_path: str | Path | None = None,
    v23_cache_dir: str | Path | None = None,
    v23_prob: float = 0.0,
    v23_train_split: str = "train_unseen",
    v23_eval_split: str = "validation",
    v23_eval_studies: int = 32,
    v23_eval_context: int = 800,
    v23_min_context: int = 120,
    v23_max_context: int = 4000,
    v23_query_size: int = 128,
    v23_notes_only_prob: float = 0.55,
    v23_within_cancer_prob: float = 0.65,
    v23_numeric_factor_boost: float = 0.50,
    v23_unmeasured_conf_sign: str = "independent",
    v23_include_note_cadence: bool = False,
    v23_note_presence_prob: float = 0.0,
    tabular_init_checkpoint: str = "final",
    use_informative_presence_stream: bool = False,
    select_best_checkpoint: bool = False,
    model_cfg: MultimodalPFNConfig = MultimodalPFNConfig(),
    feature_cfg: ExplicitFeatureConfig = ExplicitFeatureConfig(),
    steps: int = 1500,
    grad_accum_steps: int = 8,
    multimodal_prob: float = 0.5,
    multimodal_notes_only_prob: float = 0.0,
    min_context_size: int = 100,
    context_size: int = 5000,
    query_size: int = 64,
    tabular_min_context: int = 80,
    tabular_max_context: int = 4000,
    tabular_query_size: int = 128,
    tabular_min_features: int = 20,
    tabular_max_features: int = 2500,
    temporal_lr: float = 2e-4,
    tabular_lr: float = 3e-5,
    weight_decay: float = 1e-2,
    tabular_weight_decay: float = 1e-4,
    anchor_weight: float = 1e-4,
    aux_z_loss_weight: float = 0.0,
    learned_gate_floor: float = 0.0,
    temporal_warmup_steps: int = 0,
    screen_learned_during_warmup_only: bool = False,
    tabular_freeze_steps: int = 0,
    detach_head_on_notes_only: bool = False,
    warmup_steps: int = 30,
    save_every: int = 100,
    eval_every: int = 100,
    eval_studies: int = 32,
    eval_context_size: int = 5000,
    eval_query_size: int = 64,
    tabular_eval_studies: int = 32,
    tabular_eval_context: int = 800,
    tabular_eval_features: int = 500,
    eval_step_zero: bool = True,
    seed: int = 42,
    precision: str = "auto",
    num_workers: int = 6,
    max_inflight: int | None = None,
    device: str = "cuda",
    resume: bool = True,
    prior_library: str | Path | None = None,
    stream_b_library_prob: float = 0.0,
    stream_b_tabular_prob: float = 0.0,
    init_from: str | Path | None = None,
    init_from_head: str = "source",
    rich_cache_dir: str | Path | None = None,
    rich_prob: float = 0.0,
    rich_train_split: str = "train",
    rich_eval_split: str = "monitor",
    rich_eval_studies: int = 32,
    rich_eval_context: int = 800,
    rich_min_context: int = 120,
    rich_max_context: int = 4000,
    rich_query_size: int = 128,
    rich_notes_only_prob: float = 0.40,
    rich_longitudinal_prob: float = 0.40,
    rich_longitudinal_documented_prob: float = 0.0,
    rich_within_cohort_prob: float = 0.65,
    rich_note_presence_prob: float = 0.35,
    rich_capture_prob: float = 0.0,
    v23_note_day_shift: bool = False,
    host_note_stream: bool = False,
    encoder_grad_patients: int | None = None,
    simulated_max_context: int | None = None,
    eval_large_context_size: int = 0,
    eval_large_studies: int = 0,
    group: TrainingGroup = SINGLE_PROCESS,
    _cli_record: dict | None = None,
) -> dict:
    """Train ``MultimodalTabularPFN`` on Stream-B multimodal episodes, optional MMAI v23 (Stream A),
    optional rich-records (Stream C) episodes, and tabular replay.

    A fresh start in a directory containing results archives the previous
    checkpoints, metrics and metadata under ``previous_runs/``. A resume
    keeps the existing history and verifies the prior.

    By default ``select_best_checkpoint=False``: periodic in-domain evaluations are logged as
    diagnostics only, no ``best_checkpoint.pt`` is selected or written, and the final checkpoint
    (``checkpoint.pt`` at ``steps``) is evaluated directly.

    ``prior_library`` (unified v1/v2 or historical program library) makes tabular replay and the in-loop
    tabular monitor draw from that library (``PriorConfig.library_path``); without it, a
    library already recorded in the tabular init checkpoint's prior is kept. With
    ``stream_b_library_prob > 0`` (which needs ``use_informative_presence_stream`` and a
    library), that fraction of Stream-B training episodes take their treatment and outcome
    from library programs (``sample_informative_presence_episode(library=...)``); the
    unified Stream-B monitor uses the configured prior. Standalone evaluation also
    reports the built-in presence equations as a separate control. The library's file SHA-256 is
    recorded, and a resume with a different library file is refused.

    ``init_from`` (a Stage-3 run directory or checkpoint file) warm-starts every weight, the
    tabular head and the temporal encoder, from that checkpoint, with a fresh optimizer and
    schedule and this run's configuration. The head's ``TabularModelConfig`` and the prior
    come from ``tabular_init_dir`` when it is given (its weights are not used), else from the
    source checkpoint; the L2-SP anchor is the source head. Weights that do not fit this
    run's shapes, a different backbone, or a temporal encoder present on only one side are
    refused, and the source file's SHA-256 is recorded (``settings["init_info"]``).
    ``init_from`` excludes ``structured_init_dir``. With ``init_from_head="tabular_init_dir"``
    (which needs both), the tabular head's weights and its L2-SP anchor come from
    ``tabular_init_dir`` instead (a new round's Stage-2 model), and only the temporal encoder
    comes from ``init_from`` (the previous round's Stage-3 model).

    ``rich_cache_dir`` (a cache of ``python -m oci.longitudinal.rich_cache prepare``) with
    ``rich_prob > 0`` adds Stream C: that fraction of micro-steps are episodes from the
    cache's ``rich_train_split`` (:class:`~oci.longitudinal.rich_cache.RichRecordsEpisodeStore`),
    with treatment and outcome from the prior library (grammar or named programs bound to the
    episode's documented columns, or with the library's ``stream_c.record_program_prob`` one
    of its ``stream_c.record_programs``), note thinning with probability
    ``rich_note_presence_prob``, and ``notes_only``, ``longitudinal``, or ``documented``
    observation modes (``rich_notes_only_prob``, ``rich_longitudinal_prob``, the rest). It
    needs ``prior_library`` and a cache built with the run's note units, cap, and backbone, and
    the library's record programs must read only the cache's documented columns. The
    ``rich_eval_split`` monitor uses the ``rich_records`` selection seeds of
    ``benchmarks/pfn_tiers.json``. ``v23_note_day_shift`` moves each Stream-A patient's notes
    back by a last-note-to-index gap drawn from the rich cache's training split (the v23
    cache dates every last note at day 0). With ``rich_prob = 0`` and the shift off the
    micro-step schedule and every episode are unchanged.

    Large contexts: ``host_note_stream`` builds Stream-A and Stream-C note streams on the host
    and moves each ``temporal_chunk_size`` block to the device inside the temporal encoder
    (the same values; only the block in use is on the device). ``encoder_grad_patients``
    encodes, in a training pass with more context patients than that, a seeded random set of
    context blocks covering at least that many patients with gradients and the other context
    blocks without (query patients always with). ``simulated_max_context`` caps Stream-B
    contexts (log-uniform on ``[min_context_size, min(context_size, simulated_max_context)]``),
    whose text the backbone encodes live in every episode. ``eval_large_context_size`` with
    ``eval_large_studies > 0`` adds a monitor at that context size on Stream C's
    ``rich_eval_split`` (else Stream A's ``v23_eval_split``), logged as ``eval_large_*``.
    The defaults keep every episode and monitor unchanged.
    """
    from .mmai_v23 import UNMEASURED_CONF_SIGNS

    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be positive")
    disable_cudnn_attention()
    if tabular_init_checkpoint not in ("best", "final"):
        raise ValueError("tabular_init_checkpoint must be 'best' or 'final'")
    if v23_unmeasured_conf_sign not in UNMEASURED_CONF_SIGNS:
        raise ValueError(f"v23_unmeasured_conf_sign must be one of {UNMEASURED_CONF_SIGNS}")
    if not 0.0 <= float(v23_note_presence_prob) <= 1.0:
        raise ValueError("v23_note_presence_prob must be in [0, 1]")
    if v23_note_presence_prob > 0.0 and not v23_include_note_cadence:
        raise ValueError("v23_note_presence_prob > 0 requires v23_include_note_cadence=True")
    if not 0.0 <= float(stream_b_library_prob) <= 1.0:
        raise ValueError("stream_b_library_prob must be in [0, 1]")
    if not 0.0 <= float(stream_b_tabular_prob) <= 1.0:
        raise ValueError("stream_b_tabular_prob must be in [0, 1]")
    if stream_b_library_prob > 0.0 and not use_informative_presence_stream:
        raise ValueError("stream_b_library_prob > 0 requires use_informative_presence_stream=True")
    if stream_b_tabular_prob > 0.0 and not use_informative_presence_stream:
        raise ValueError("stream_b_tabular_prob > 0 requires use_informative_presence_stream=True")
    if init_from is not None and structured_init_dir:
        raise ValueError("init_from and structured_init_dir are mutually exclusive")
    if tabular_init_dir is None and init_from is None:
        raise ValueError("train_multimodal_pfn needs tabular_init_dir or init_from")
    if init_from_head not in ("source", "tabular_init_dir"):
        raise ValueError("init_from_head must be 'source' or 'tabular_init_dir'")
    if init_from_head == "tabular_init_dir" and (init_from is None or tabular_init_dir is None):
        raise ValueError("init_from_head='tabular_init_dir' needs both init_from and tabular_init_dir")
    if not 0.0 <= float(rich_prob) <= 1.0:
        raise ValueError("rich_prob must be in [0, 1]")
    if rich_prob > 0.0 and rich_cache_dir is None:
        raise ValueError("rich_prob > 0 requires rich_cache_dir")
    if v23_note_day_shift and (rich_cache_dir is None or v23_cache_dir is None):
        raise ValueError("v23_note_day_shift requires v23_cache_dir and rich_cache_dir (the gaps come from it)")
    if not 0.0 <= float(rich_capture_prob) <= 1.0:
        raise ValueError("rich_capture_prob must be in [0, 1]")
    if not 0.0 <= float(rich_note_presence_prob) <= 1.0:
        raise ValueError("rich_note_presence_prob must be in [0, 1]")
    eff_rich_capture_prob = float(rich_capture_prob) if rich_cache_dir is not None and rich_prob > 0 else 0.0
    if eff_rich_capture_prob + rich_note_presence_prob > 1 + 1e-12:
        raise ValueError("rich_capture_prob and rich_note_presence_prob must sum to at most 1")
    if not 0.0 <= float(v23_prob) <= 1.0 or not 0.0 <= float(multimodal_prob) <= 1.0:
        raise ValueError("v23_prob and multimodal_prob must be in [0, 1]")
    if float(v23_prob) + float(rich_prob) + float(multimodal_prob) > 1.0 + 1e-9:
        raise ValueError(
            "v23_prob + rich_prob + multimodal_prob must be at most 1 (the tabular stream takes the rest of "
            f"each step's micro-steps); got {float(v23_prob):g} + {float(rich_prob):g} + {float(multimodal_prob):g}"
        )
    if not (0.0 <= float(rich_notes_only_prob) <= 1.0 and 0.0 <= float(rich_longitudinal_prob)
            and 0.0 <= float(rich_longitudinal_documented_prob)
            and float(rich_notes_only_prob) + float(rich_longitudinal_prob)
            + float(rich_longitudinal_documented_prob) <= 1.0 + 1e-12):
        raise ValueError(
            "rich_notes_only_prob, rich_longitudinal_prob, and rich_longitudinal_documented_prob "
            "must be probabilities summing to at most 1"
        )
    if encoder_grad_patients is not None and int(encoder_grad_patients) < 1:
        raise ValueError("encoder_grad_patients must be positive (or None for every patient)")
    if simulated_max_context is not None and int(simulated_max_context) < int(min_context_size):
        raise ValueError("simulated_max_context must be at least min_context_size")
    if int(eval_large_studies) < 0 or (int(eval_large_studies) > 0 and int(eval_large_context_size) < 1):
        raise ValueError("eval_large_studies > 0 needs a positive eval_large_context_size")
    stream_b_max_context = (
        int(context_size) if simulated_max_context is None else min(int(context_size), int(simulated_max_context))
    )
    run_dir = Path(run_dir)
    if group.primary:
        run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    ckpt_path = run_dir / "checkpoint.pt"
    best_path = run_dir / "best_checkpoint.pt"
    metrics_path = run_dir / "metrics.jsonl"

    if screen_learned_during_warmup_only and model_cfg.always_screen_learned_cols:
        model_cfg = replace(model_cfg, always_screen_learned_cols=False)

    # Optional full Stage-3 warm start (every weight from an earlier Stage-3 checkpoint)
    init_src_path: Path | None = None
    init_src: dict | None = None
    init_src_sha: str | None = None
    if init_from is not None:
        init_src_path = _resolve_stage3_checkpoint(init_from)
        init_src = torch.load(init_src_path, map_location="cpu", weights_only=False)
        if not isinstance(init_src, dict) or "tabular_weights" not in init_src or "tabular_model" not in init_src:
            raise ValueError(f"init_from {init_src_path} is not a MultimodalTabularPFN checkpoint")
        init_src_sha = _file_sha256(init_src_path)

    # Load Tabular init (always needed for initial weights and/or anchor snapshot!)
    if tabular_init_dir is not None:
        if tabular_init_checkpoint == "final" and not (Path(tabular_init_dir) / "checkpoint.pt").is_file():
            raise FileNotFoundError(Path(tabular_init_dir) / "checkpoint.pt")
        tab_init_model, tab_init_saved = load_tabular_run(
            tabular_init_dir, device="cpu", prefer_best=tabular_init_checkpoint == "best"
        )
        prior_dict = dict(tab_init_saved.get("prior") or asdict(PriorConfig()))
    else:
        assert init_src is not None
        tab_init_model = SparseTabularCausalPFN(TabularModelConfig(**init_src["tabular_model"]))
        tab_init_saved = {"step": -1}
        prior_dict = dict(init_src.get("prior") or asdict(PriorConfig()))
    if init_src is not None and init_from_head == "source":
        _load_init_state(
            tab_init_model,
            init_src["tabular_weights"],
            "tabular head",
            init_src_path,
            allow_missing_prefixes=ZERO_INIT_TABULAR_PREFIXES,
        )
        tab_init_model.eval()
    prior_dict["design_split"] = "train"  # strictly enforce train-only designs during training!
    prior = PriorConfig(**prior_dict)

    # Optional prior library: tabular replay, the tabular monitor, and Stream-B programs
    inherited_library = getattr(prior, "library_path", None)
    library_path: Path | None = None
    if prior_library is not None:
        library_path = _resolve_prior_library(prior_library)
    elif inherited_library:
        library_path = _resolve_prior_library(inherited_library)
    library_sha = _file_sha256(library_path) if library_path is not None else None
    if stream_b_library_prob > 0.0 and library_path is None:
        raise ValueError("stream_b_library_prob > 0 requires prior_library")
    if rich_prob > 0.0 and library_path is None:
        raise ValueError("rich_prob > 0 requires prior_library (Stream C draws its mechanisms from it)")
    rich_manifest_sha = None
    if rich_cache_dir is not None:
        from .rich_cache import load_rich_manifest

        load_rich_manifest(rich_cache_dir)
        rich_manifest_sha = _file_sha256(Path(rich_cache_dir) / "manifest.json")
    from causal_programs.unified import UnifiedPrior

    loaded_prior = _load_checked_library(library_path, library_sha) if library_path is not None else None
    unified_prior = loaded_prior if isinstance(loaded_prior, UnifiedPrior) else None
    if unified_prior:
        from oci.tabular_pfn.unified_prior import generator_hashes, validate_endpoints

        validate_endpoints(prior)
        if multimodal_prob > 0 and (not use_informative_presence_stream or stream_b_library_prob != 1.0):
            raise ValueError("Unified training requires the informative presence stream with stream_b_library_prob=1")
        unified_hashes = generator_hashes()
    else:
        unified_hashes = None
    prior = _prior_with_library(prior, library_path)
    stream_b_library_ref = (
        (str(library_path), library_sha) if (library_path is not None and stream_b_library_prob > 0.0) else None
    )
    anchor_snapshot_cpu = (
        _snapshot_tabular_weights(tab_init_model)
        if (anchor_weight > 0.0 and not model_cfg.freeze_tabular_head)
        else None
    )

    start_step = 0
    best_eval_cate = float("inf")
    init_info: dict = {
        "tabular_init_dir": str(tabular_init_dir) if tabular_init_dir is not None else None,
        "tabular_init_step": int(tab_init_saved.get("step", -1)),
        "tabular_init_checkpoint": tabular_init_checkpoint,
        "structured_init": None,
        "init_from": str(init_src_path) if init_src_path is not None else None,
        "init_from_sha256": init_src_sha,
        "init_from_step": int(init_src.get("step", -1)) if init_src is not None else None,
        "init_from_head": init_from_head if init_src is not None else None,
    }

    resuming = resume and ckpt_path.is_file()
    if resuming:
        model, saved = load_multimodal_pfn_run(
            run_dir, device=str(dev), prefer_best=False, backbone_override=backbone_path
        )
        start_step = int(saved["step"])
        prior = _prior_with_library(PriorConfig(**{**saved["prior"], "design_split": "train"}), library_path)
        settings = dict(saved.get("settings") or {})
        resumed = {
            "v23_unmeasured_conf_sign": settings.get("v23_unmeasured_conf_sign", "independent"),
            "tabular_init_checkpoint": settings.get("init_info", {}).get("tabular_init_checkpoint", "final"),
            "use_informative_presence_stream": bool(settings.get("use_informative_presence_stream", False)),
            "select_best_checkpoint": bool(settings.get("select_best_checkpoint", False)),
            "v23_include_note_cadence": bool(settings.get("v23_include_note_cadence", False)),
            "v23_note_presence_prob": float(settings.get("v23_note_presence_prob", 0.0)),
            "prior_library_sha256": settings.get("prior_library_sha256"),
            "unified_generator_sha256": settings.get("unified_generator_sha256"),
            "stream_b_library_prob": float(settings.get("stream_b_library_prob", 0.0)),
            "init_from_sha256": settings.get("init_info", {}).get("init_from_sha256"),
            "rich_prob": float(settings.get("rich_prob", 0.0)),
            "rich_capture_prob": (float(settings.get("rich_capture_prob", 0.0))
                                  if settings.get("rich_prob", 0.0) > 0 else 0.0),
            "rich_cache_manifest_sha256": settings.get("rich_cache_manifest_sha256"),
            "v23_note_day_shift": bool(settings.get("v23_note_day_shift", False)),
            "stream_b_tabular_prob": float(settings.get("stream_b_tabular_prob", 0.0)),
            "rich_longitudinal_documented_prob": float(
                settings.get("rich_longitudinal_documented_prob", 0.0)
            ),
        }
        given = {
            "v23_unmeasured_conf_sign": v23_unmeasured_conf_sign,
            "tabular_init_checkpoint": tabular_init_checkpoint,
            "use_informative_presence_stream": bool(use_informative_presence_stream),
            "select_best_checkpoint": bool(select_best_checkpoint),
            "v23_include_note_cadence": bool(v23_include_note_cadence) if v23_cache_dir is not None else False,
            "v23_note_presence_prob": float(v23_note_presence_prob) if v23_cache_dir is not None else 0.0,
            "prior_library_sha256": library_sha,
            "unified_generator_sha256": unified_hashes,
            "stream_b_library_prob": float(stream_b_library_prob),
            "init_from_sha256": init_src_sha,
            "rich_prob": float(rich_prob) if rich_cache_dir is not None else 0.0,
            "rich_capture_prob": eff_rich_capture_prob,
            "rich_cache_manifest_sha256": rich_manifest_sha,
            "v23_note_day_shift": bool(v23_note_day_shift),
            "stream_b_tabular_prob": float(stream_b_tabular_prob),
            "rich_longitudinal_documented_prob": (
                float(rich_longitudinal_documented_prob) if rich_cache_dir is not None else 0.0
            ),
        }
        if resumed != given:
            raise ValueError(f"resume settings differ from {ckpt_path} (saved {resumed}, given {given})")
        best_eval_cate = float(settings.get("best_eval_cate_rmse", float("inf")))
        saved_opt_state = saved.get("optimizer")
        saved_sched_state = saved.get("scheduler")
        bank = load_run_design_bank(run_dir, saved)
        pbank_local = load_run_paraphrase_bank_path(run_dir, saved)
        if bank is None and design_bank_path is not None:
            bank = load_bank(design_bank_path)
        if pbank_local is None and paraphrase_bank_path is not None:
            pbank_local = Path(paraphrase_bank_path)
        group.log(
            f"[multimodal_pfn] Resuming {run_dir} from step {start_step}/{steps}",
            file=sys.stderr,
            flush=True,
        )
    else:
        # Start the new temporal encoder from the same seed at any world size.
        torch.manual_seed(seed)
        backbone, tokenizer = _load_frozen_backbone(backbone_path, dev)
        tab_head = tab_init_model.to(dev)
        model = MultimodalTabularPFN(
            backbone,
            tokenizer,
            tab_head,
            model_cfg,
            feature_cfg,
            backbone_path=str(backbone_path),
        ).to(dev)
        if init_src is not None:
            _load_init_temporal_and_check_backbone(model, init_src, init_src_path)
            what = "every weight" if init_from_head == "source" else "the temporal encoder"
            group.log(
                f"[multimodal_pfn] Warm-started {what} from {init_src_path} "
                f"(step {init_info['init_from_step']}, sha256 {init_src_sha}); fresh optimizer",
                file=sys.stderr,
                flush=True,
            )
        if model.temporal_encoder is not None and structured_init_dir:
            init_info["structured_init"] = model.temporal_encoder.load_from_longitudinal_checkpoint(
                structured_init_dir
            )
            group.log(
                f"[multimodal_pfn] Warm-started StructuredTemporalEncoder from {structured_init_dir}: "
                f"{init_info['structured_init']}",
                file=sys.stderr,
                flush=True,
            )
        saved_opt_state = None
        saved_sched_state = None
        bank = load_bank(design_bank_path) if design_bank_path is not None else None
        settings = {
            "init_info": init_info,
            "seed": seed,
            "steps": steps,
            "grad_accum_steps": grad_accum_steps,
            "multimodal_prob": multimodal_prob,
            "multimodal_notes_only_prob": multimodal_notes_only_prob,
            "use_informative_presence_stream": bool(use_informative_presence_stream),
            "select_best_checkpoint": bool(select_best_checkpoint),
            "v23_cache_dir": str(v23_cache_dir) if v23_cache_dir is not None else None,
            "v23_prob": float(v23_prob) if v23_cache_dir is not None else 0.0,
            "v23_train_split": v23_train_split if v23_cache_dir is not None else None,
            "v23_eval_split": v23_eval_split if v23_cache_dir is not None else None,
            "v23_notes_only_prob": v23_notes_only_prob if v23_cache_dir is not None else None,
            "v23_within_cancer_prob": v23_within_cancer_prob if v23_cache_dir is not None else None,
            "v23_numeric_factor_boost": v23_numeric_factor_boost if v23_cache_dir is not None else None,
            "v23_include_note_cadence": bool(v23_include_note_cadence) if v23_cache_dir is not None else False,
            "v23_note_presence_prob": float(v23_note_presence_prob) if v23_cache_dir is not None else 0.0,
            "min_context_size": min_context_size,
            "context_size": context_size,
            "query_size": query_size,
            "tabular_min_context": tabular_min_context,
            "tabular_max_context": tabular_max_context,
            "tabular_query_size": tabular_query_size,
            "tabular_min_features": tabular_min_features,
            "tabular_max_features": tabular_max_features,
            "temporal_lr": temporal_lr,
            "tabular_lr": 0.0 if model_cfg.freeze_tabular_head else tabular_lr,
            "freeze_tabular_head": bool(model_cfg.freeze_tabular_head),
            "freeze_cate_gates": bool(model_cfg.freeze_cate_gates),
            "anchor_weight": 0.0 if model_cfg.freeze_tabular_head else anchor_weight,
            "aux_z_loss_weight": float(aux_z_loss_weight),
            "learned_gate_floor": float(learned_gate_floor),
            "temporal_warmup_steps": int(temporal_warmup_steps),
            "screen_learned_during_warmup_only": bool(screen_learned_during_warmup_only),
            "tabular_freeze_steps": 0 if model_cfg.freeze_tabular_head else int(max(0, tabular_freeze_steps)),
            "detach_head_on_notes_only": bool(detach_head_on_notes_only),
            "v23_unmeasured_conf_sign": v23_unmeasured_conf_sign,
            "prior_library": str(library_path) if library_path is not None else None,
            "prior_library_sha256": library_sha,
            **({"unified_generator_sha256": unified_hashes} if unified_prior else {}),
            "stream_b_library_prob": float(stream_b_library_prob),
            "selection_metric": SELECTION_METRIC,
            "best_eval_cate_rmse": best_eval_cate,
        }
        if rich_cache_dir is not None:
            settings.update({
                "rich_cache_dir": str(rich_cache_dir),
                "rich_cache_manifest_sha256": rich_manifest_sha,
                "rich_prob": float(rich_prob),
                "rich_train_split": rich_train_split,
                "rich_eval_split": rich_eval_split,
                "rich_min_context": int(rich_min_context),
                "rich_max_context": int(rich_max_context),
                "rich_query_size": int(rich_query_size),
                "rich_notes_only_prob": float(rich_notes_only_prob),
                "rich_longitudinal_prob": float(rich_longitudinal_prob),
                "rich_within_cohort_prob": float(rich_within_cohort_prob),
                "rich_note_presence_prob": float(rich_note_presence_prob),
                "rich_capture_prob": eff_rich_capture_prob,
            })
            if float(rich_longitudinal_documented_prob) > 0.0:
                settings["rich_longitudinal_documented_prob"] = float(rich_longitudinal_documented_prob)
        if float(stream_b_tabular_prob) > 0.0:
            settings["stream_b_tabular_prob"] = float(stream_b_tabular_prob)
        if v23_note_day_shift:
            settings["v23_note_day_shift"] = True
        # Large-context settings, recorded only when used (earlier runs' settings are unchanged)
        for key, value, default in (
            ("host_note_stream", bool(host_note_stream), False),
            ("encoder_grad_patients", encoder_grad_patients, None),
            ("simulated_max_context", simulated_max_context, None),
            ("eval_large_context_size", int(eval_large_context_size), 0),
            ("eval_large_studies", int(eval_large_studies), 0),
        ):
            if value != default:
                settings[key] = value
        # All ranks may need the previous checkpoint as a warm-start input.
        # Wait until they have loaded it before moving any old outputs.
        group.barrier()
        if group.primary:
            _archive_previous_outputs(run_dir)
        if bank is not None and group.primary:
            sha = _write_gzip_json(run_dir / DESIGN_BANK_FILENAME, bank)
            settings["design_bank_file"] = DESIGN_BANK_FILENAME
            settings["design_bank_sha256"] = sha
        pbank_local = None
        if paraphrase_bank_path is not None:
            pbank_local = run_dir / PARAPHRASE_BANK_FILENAME
            if group.primary:
                pbank_obj = load_paraphrase_bank(paraphrase_bank_path)
                sha_p = _write_gzip_json(pbank_local, pbank_obj)
                settings["paraphrase_bank_file"] = PARAPHRASE_BANK_FILENAME
                settings["paraphrase_bank_sha256"] = sha_p

    settings["world_size"] = group.size
    settings["precision"] = precision
    if group.primary:
        _record_effective_prior(
            run_dir, prior, eval_context_size, library_sha=library_sha,
            resumed=resuming, cli_record=_cli_record,
        )
    group.sync_model(model)

    # Optional MMAI v23 long-note pan-cancer episode store (strictly TinyOncBERT-disjoint train_unseen)
    v23_train_store = None
    v23_val_store = None
    evaluate_on_v23_fn = None
    v23_sent_km_k = model.feature_cfg.sent_km_k if model.feature_cfg.sent_km_k > 0 else 256
    v23_num_km_k = int(model.feature_cfg.num_km_k)
    v23_num_km_tau = float(model.feature_cfg.num_km_tau)
    v23_lex_svd_dim = int(model.feature_cfg.lex_svd_dim)
    v23_lex_tfidf_dim = int(model.feature_cfg.lex_tfidf_dim)
    v23_lex_tfidf_max_corr = float(model.feature_cfg.lex_tfidf_max_corr)
    v23_use_note_stream = bool(
        model.temporal_encoder is not None and model.temporal_encoder.has_note_numeric
    )
    if v23_cache_dir is not None:
        from .mmai_v23 import MMAIv23EpisodeStore, check_v23_cache_note_units, evaluate_on_v23 as _eval_v23

        evaluate_on_v23_fn = _eval_v23
        v23_cache_path = Path(v23_cache_dir)
        if v23_prob > 0.0:
            v23_train_store = MMAIv23EpisodeStore(v23_cache_path, split=v23_train_split)
            check_v23_cache_note_units(v23_train_store, model.feature_cfg.note_chunk_tokens)
            if v23_note_presence_prob > 0.0 and not v23_train_store.has_note_provenance_cache:
                raise ValueError(
                    f"v23_note_presence_prob > 0 requires a v23 cache with per-note provenance "
                    f"sidecars (format 3); rebuild {v23_cache_path} with `python -m "
                    f"oci.longitudinal.mmai_v23 prepare`"
                )
            group.log(
                f"[multimodal_pfn] Loaded MMAI v23 train store ({v23_train_split}: "
                f"{v23_train_store.num_patients:,} patients, "
                f"cutoff={v23_train_store.manifest.get('tinyoncbert_notes_cutoff', 0):,}, "
                f"disjoint_train_only={v23_train_store.manifest.get('disjoint_train_only')}, "
                f"sent_km_k={v23_sent_km_k}, num_km_k={v23_num_km_k if v23_train_store.has_num_cache else 0}, "
                f"lex_svd_dim={v23_lex_svd_dim if v23_train_store.has_lex_cache else 0}, "
                f"lex_tfidf_dim={v23_lex_tfidf_dim if v23_train_store.has_lex_cache else 0}, "
                f"note_stream={v23_use_note_stream and v23_train_store.has_note_stream_cache}, "
                f"note_cadence={v23_include_note_cadence}, note_presence_prob={v23_note_presence_prob:g})",
                file=sys.stderr,
                flush=True,
            )
        if (v23_eval_studies > 0 or eval_large_studies > 0) and (v23_cache_path / v23_eval_split).is_dir():
            from oci.evaluation.tiers import TierRegistry

            TierRegistry.load().episode_seeds("mmai_v23", "selection", int(v23_eval_studies))
            v23_val_store = MMAIv23EpisodeStore(v23_cache_path, split=v23_eval_split)
            check_v23_cache_note_units(v23_val_store, model.feature_cfg.note_chunk_tokens)
            if v23_note_presence_prob > 0.0 and not v23_val_store.has_note_provenance_cache:
                raise ValueError(
                    f"v23_note_presence_prob > 0 requires per-note provenance sidecars in "
                    f"{v23_cache_path / v23_eval_split}; rebuild the cache with `prepare`"
                )
            group.log(
                f"[multimodal_pfn] Loaded MMAI v23 eval store ({v23_eval_split}: "
                f"{v23_val_store.num_patients:,} patients, studies={v23_eval_studies})",
                file=sys.stderr,
                flush=True,
            )

    # Optional Stream C: rich-records episodes with library mechanisms, and the Stream-A day shift
    rich_train_store = None
    rich_val_store = None
    rich_episode_kwargs: dict = {}
    v23_shift_gaps = None
    if rich_cache_dir is not None:
        from .rich_cache import (
            RichRecordsEpisodeStore,
            check_rich_cache_compatible,
            load_rich_manifest,
            rich_cache_last_note_gaps,
        )

        rich_manifest = load_rich_manifest(rich_cache_dir)
        check_rich_cache_compatible(rich_manifest, model.feature_cfg, backbone_path)
        if v23_note_day_shift:
            v23_shift_gaps = rich_cache_last_note_gaps(rich_cache_dir, rich_train_split)
        rich_use_note_stream = bool(model.temporal_encoder is not None and model.temporal_encoder.has_note_numeric)
        fc = model.feature_cfg
        rich_episode_kwargs = {
            "sent_km_k": fc.sent_km_k if fc.sent_km_k > 0 else 256,
            "num_km_k": int(fc.num_km_k),
            "num_km_tau": float(fc.num_km_tau),
            "lex_tfidf_dim": int(fc.lex_tfidf_dim),
            "lex_tfidf_max_corr": float(fc.lex_tfidf_max_corr),
            "lex_tfidf_cand_vocab": int(fc.lex_tfidf_cand_vocab),
            "note_type_vocab": fc.note_type_vocab,
            "include_note_stream": rich_use_note_stream,
            "include_chunk_stream": bool(fc.note_chunk_stream and rich_use_note_stream),
            "include_presence": bool(fc.include_presence_features),
            "note_presence_prob": float(rich_note_presence_prob),
            "within_cohort_prob": float(rich_within_cohort_prob),
            "notes_only_prob": float(rich_notes_only_prob),
            "longitudinal_prob": float(rich_longitudinal_prob),
            # longitudinal episodes give the temporal encoder the structured events, as the
            # sealed evaluator does on a longitudinal corpus
            "include_structured_rows": model.temporal_encoder is not None,
        }
        if host_note_stream:
            rich_episode_kwargs["host_note_stream"] = True
        if float(rich_longitudinal_documented_prob) > 0.0:
            rich_episode_kwargs["longitudinal_documented_prob"] = float(rich_longitudinal_documented_prob)
        if prior.continuous_outcome_prob > 0.0 or prior.survival_outcome_prob > 0.0:
            rich_episode_kwargs["continuous_outcome_prob"] = float(prior.continuous_outcome_prob)
            rich_episode_kwargs["survival_estimand"] = prior.survival_estimand
            rich_episode_kwargs["survival_outcome_prob"] = float(prior.survival_outcome_prob)
        if model.tabular_head.cfg.enable_role_hints and prior.role_hint_prob > 0.0:
            rich_episode_kwargs["role_hint_prob"] = float(prior.role_hint_prob)
        if library_path is not None:
            from oci.tabular_pfn.program_prior import (
                library_record_programs,
                record_sampler,
            )

            rich_lib = _load_checked_library(library_path, library_sha)
            rich_records = library_record_programs(rich_lib)
            doc_cols = set(rich_manifest["documented_columns"])
            from causal_programs.binding import record_requires

            unreadable = {r["name"]: sorted(set(record_requires(r["program"])) - doc_cols) for r in rich_records}
            unreadable = {k: v for k, v in unreadable.items() if v}
            if unreadable:
                raise ValueError(
                    f"library record programs read columns the rich cache does not document: {unreadable}"
                )
            rich_episode_kwargs.update(
                tabular_sampler=record_sampler(rich_lib),
                record_programs=rich_records,
                record_program_prob=0.0 if unified_prior else float(rich_lib.stream_c["record_program_prob"]),
            )
        if rich_prob > 0.0:
            rich_train_store = RichRecordsEpisodeStore(rich_cache_dir, split=rich_train_split)
            group.log(
                f"[multimodal_pfn] Loaded Stream-C rich store ({rich_train_split}: "
                f"{rich_train_store.num_patients:,} patients, {len(rich_train_store.cohorts)} cohorts, "
                f"record programs={len(rich_episode_kwargs.get('record_programs', ()))}, "
                f"record_program_prob={rich_episode_kwargs.get('record_program_prob', 0.0):g}, "
                f"note_stream={rich_use_note_stream}, chunk_stream={rich_episode_kwargs['include_chunk_stream']})",
                file=sys.stderr,
                flush=True,
            )
        if (rich_eval_studies > 0 or eval_large_studies > 0) and rich_eval_split in (rich_manifest.get("splits") or {}) \
                and "tabular_sampler" in rich_episode_kwargs:
            from oci.evaluation.tiers import TierRegistry

            TierRegistry.load().episode_seeds("rich_records", "selection", int(rich_eval_studies))
            rich_val_store = RichRecordsEpisodeStore(rich_cache_dir, split=rich_eval_split)

    large_seed = None
    if eval_large_studies > 0:
        if rich_val_store is not None:
            large_seed = _large_selection_seed("rich_records", rich_eval_studies, eval_large_studies)
        elif v23_val_store is not None:
            large_seed = _large_selection_seed("mmai_v23", v23_eval_studies, eval_large_studies)
        else:
            raise ValueError("eval_large_studies needs an available rich or v23 evaluation split")

    head_frozen = bool(model.model_cfg.freeze_tabular_head)
    effective_freeze_steps = 0 if head_frozen else max(0, int(tabular_freeze_steps))
    if effective_freeze_steps > 0 and model.temporal_encoder is None:
        raise ValueError("tabular_freeze_steps > 0 requires learned_temporal_dim > 0")
    del tab_init_model, init_src
    anchor_snapshot = (
        {k: v.to(dev) for k, v in anchor_snapshot_cpu.items()}
        if (anchor_snapshot_cpu is not None and not head_frozen)
        else None
    )
    del anchor_snapshot_cpu

    # Separate parameter groups: faster LR for lightweight temporal encoder, gentle LR for Tabular head
    param_groups = []
    temp_group_idx: int | None = None
    tab_group_idx: int | None = None
    if model.temporal_encoder is not None:
        temp_params = [p for p in model.temporal_encoder.parameters() if p.requires_grad]
        if temp_params:
            temp_group_idx = len(param_groups)
            param_groups.append(
                {"params": temp_params, "lr": temporal_lr, "weight_decay": weight_decay}
            )
    tab_params = [p for p in model.tabular_head.parameters() if p.requires_grad]
    if tab_params:
        tab_group_idx = len(param_groups)
        param_groups.append(
            {"params": tab_params, "lr": tabular_lr, "weight_decay": tabular_weight_decay}
        )
    if not param_groups:
        raise RuntimeError("No trainable parameters found in MultimodalTabularPFN")
    if head_frozen:
        n_temp_params = sum(p.numel() for p in param_groups[temp_group_idx]["params"]) if temp_group_idx is not None else 0
        group.log(
            f"[multimodal_pfn] Tabular PFN head STRICTLY FROZEN (0 head updates, 0 tabular replay); "
            f"training {n_temp_params:,} temporal+adapter params at lr={temporal_lr:g}",
            file=sys.stderr,
            flush=True,
        )
    elif effective_freeze_steps > 0 or detach_head_on_notes_only or model.model_cfg.freeze_cate_gates or screen_learned_during_warmup_only:
        n_temp_params = sum(p.numel() for p in param_groups[temp_group_idx]["params"]) if temp_group_idx is not None else 0
        n_tab_params = sum(p.numel() for p in tab_params)
        n_locked_cate = sum(
            p.numel()
            for n, p in model.tabular_head.named_parameters()
            if model.model_cfg.freeze_cate_gates and _is_cate_gate_param(n)
        )
        p2_range = (
            f"steps {effective_freeze_steps + 1}..{steps}"
            if effective_freeze_steps < steps
            else "none (freeze_steps >= steps)"
        )
        group.log(
            f"[multimodal_pfn] 2-phase selective co-adaptation: Phase 3a frozen-head warmup "
            f"(steps 1..{min(effective_freeze_steps, steps)}, 0% tabular replay) -> Phase 3b gentle co-adaptation "
            f"({p2_range}, tab_lr={tabular_lr:g}, anchor={anchor_weight:g}, "
            f"detach_head_on_notes_only={bool(detach_head_on_notes_only)}, "
            f"freeze_cate_gates={bool(model.model_cfg.freeze_cate_gates)}, "
            f"presence_stream={bool(use_informative_presence_stream)}, "
            f"select_best_checkpoint={bool(select_best_checkpoint)}); "
            f"temporal={n_temp_params:,} params, tabular_trainable={n_tab_params:,} params, "
            f"cate_locked={n_locked_cate:,} params",
            file=sys.stderr,
            flush=True,
        )

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = _build_multimodal_pfn_scheduler(
        optimizer,
        steps=steps,
        warmup_steps=warmup_steps,
        tab_group_idx=tab_group_idx,
        tabular_freeze_steps=effective_freeze_steps,
    )
    if saved_opt_state is not None:
        optimizer.load_state_dict(saved_opt_state)
    if saved_sched_state is not None:
        scheduler.load_state_dict(saved_sched_state)
        # Re-sync param-group LRs against active schedule (important if resuming across phase boundary or extended steps)
        for grp, base_lr, fn in zip(
            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas
        ):
            grp["lr"] = base_lr * fn(scheduler.last_epoch)

    train_designs = split_designs(bank, "train") if bank is not None else None
    pbank_str = str(pbank_local) if pbank_local is not None else None
    prior_train_dict = asdict(replace(prior, design_split="train"))
    cached_tab_ev: dict | None = None

    def _large_context_eval() -> dict:
        """Monitor Stream C's evaluation split when available, otherwise Stream A's."""
        if rich_val_store is not None:
            from .rich_cache import evaluate_on_rich

            ev = evaluate_on_rich(
                model, rich_val_store, studies=eval_large_studies, context_size=eval_large_context_size,
                query_size=rich_query_size, seed=large_seed, episode_kwargs=rich_episode_kwargs,
                precision=precision,
            )
            source = "rich"
        elif v23_val_store is not None and evaluate_on_v23_fn is not None:
            ev = evaluate_on_v23_fn(
                model if (v23_use_note_stream and v23_val_store.has_note_stream_cache) else model.tabular_head,
                v23_val_store,
                studies=eval_large_studies,
                context_size=eval_large_context_size,
                query_size=v23_query_size,
                sent_km_k=v23_sent_km_k,
                num_km_k=v23_num_km_k if v23_val_store.has_num_cache else 0,
                num_km_tau=v23_num_km_tau,
                lex_svd_dim=v23_lex_svd_dim if v23_val_store.has_lex_cache else 0,
                lex_tfidf_dim=v23_lex_tfidf_dim if v23_val_store.has_lex_cache else 0,
                lex_tfidf_max_corr=v23_lex_tfidf_max_corr,
                include_note_cadence=v23_include_note_cadence,
                note_presence_prob=v23_note_presence_prob,
                numeric_factor_boost=v23_numeric_factor_boost,
                seed=large_seed,
                notes_only_prob=v23_notes_only_prob,
                prior=prior,
                unmeasured_conf_sign=v23_unmeasured_conf_sign,
                precision=precision, unified_prior=unified_prior,
                **_v23_rich_kwargs(model.feature_cfg, v23_shift_gaps, host_note_stream=host_note_stream),
            )
            source = "v23"
        else:
            raise RuntimeError("No evaluation split for the large-context monitor")
        out = {
            "source": source,
            "seed": large_seed,
            "context_size": int(eval_large_context_size),
            "mean_n_ctx": ev.get("mean_n_ctx"),
            "studies": ev.get("studies"),
            "cate_rmse": ev.get("cate_rmse"),
            "zero_cate_rmse": ev.get("zero_cate_rmse"),
            "within_r": ev.get("within_r"),
            "pool_r": ev.get("pool_r"),
            "prop_rmse": ev.get("prop_rmse"),
            "ate_rmse": ev.get("ate_rmse"),
        }
        out.update({k: v for k, v in ev.items()
                    if k.startswith("norm_") or k in ("by_outcome_type", "by_rmst_horizon_days",
                                                               "macro_relative_cate_rmse")})
        return out

    def _run_dual_eval(cur_step: int, elapsed_s: float) -> dict:
        nonlocal cached_tab_ev
        t_ev = time.monotonic()
        _release_host_memory()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        eval_workers = min(num_workers, 2)
        eval_inflight = min(eval_workers, 2) if eval_workers > 0 else None
        long_ev = None
        if eval_studies > 0:
            eval_mm_extra: dict = {}
            if (
                prior.continuous_outcome_prob > 0.0
                or prior.survival_outcome_prob > 0.0
                or prior.role_hint_prob > 0.0
                or float(stream_b_tabular_prob) > 0.0
            ):
                eval_mm_extra["prior"] = prior
                eval_mm_extra["stream_b_tabular_prob"] = float(stream_b_tabular_prob)
            long_ev = evaluate_multimodal_pfn(
                model,
                seed=seed,
                purpose="selection",
                studies=eval_studies,
                context_size=eval_context_size,
                query_size=eval_query_size,
                bank=bank,
                precision=precision,
                num_workers=eval_workers,
                max_inflight=eval_inflight,
                paraphrase_bank_path=pbank_local,
                use_informative_presence_stream=use_informative_presence_stream,
                **({"unified_prior": unified_prior, "include_legacy_presence": False} if unified_prior is not None else {}),
                **eval_mm_extra,
            )
            _release_host_memory()
        tab_ev = None
        if tabular_eval_studies > 0:
            head_still_frozen = bool(head_frozen or (cur_step <= effective_freeze_steps))
            if head_still_frozen and cached_tab_ev is not None:
                tab_ev = cached_tab_ev
            else:
                tab_ev = evaluate_tabular(
                    model.tabular_head,
                    studies=tabular_eval_studies,
                    context_size=tabular_eval_context,
                    query_size=tabular_query_size,
                    num_features=tabular_eval_features,
                    prior=prior,
                    episode_seeds=selection_episode_seeds(tabular_eval_studies),
                    compute_baselines=False,
                    num_workers=eval_workers,
                )
                if head_still_frozen:
                    cached_tab_ev = tab_ev
                _release_host_memory()
        v23_ev = None
        if v23_val_store is not None and evaluate_on_v23_fn is not None and v23_eval_studies > 0:
            v23_eval_target = (
                model if (v23_use_note_stream and v23_val_store.has_note_stream_cache) else model.tabular_head
            )
            v23_ev = evaluate_on_v23_fn(
                v23_eval_target,
                v23_val_store,
                studies=v23_eval_studies,
                context_size=v23_eval_context,
                query_size=v23_query_size,
                sent_km_k=v23_sent_km_k,
                num_km_k=v23_num_km_k if v23_val_store.has_num_cache else 0,
                num_km_tau=v23_num_km_tau,
                lex_svd_dim=v23_lex_svd_dim if v23_val_store.has_lex_cache else 0,
                lex_tfidf_dim=v23_lex_tfidf_dim if v23_val_store.has_lex_cache else 0,
                lex_tfidf_max_corr=v23_lex_tfidf_max_corr,
                include_note_cadence=v23_include_note_cadence,
                note_presence_prob=v23_note_presence_prob,
                numeric_factor_boost=v23_numeric_factor_boost,
                seed=_v23_selection_seed(),
                notes_only_prob=v23_notes_only_prob,
                prior=prior,
                unmeasured_conf_sign=v23_unmeasured_conf_sign,
                precision=precision, unified_prior=unified_prior,
                **_v23_rich_kwargs(model.feature_cfg, v23_shift_gaps, host_note_stream=host_note_stream),
            )
            _release_host_memory()
        rich_ev = None
        if rich_val_store is not None and rich_eval_studies > 0:
            from .rich_cache import evaluate_on_rich

            rich_ev = evaluate_on_rich(
                model,
                rich_val_store,
                studies=rich_eval_studies,
                context_size=rich_eval_context,
                query_size=rich_query_size,
                seed=_rich_selection_seed(),
                episode_kwargs=rich_episode_kwargs,
                precision=precision,
            )
            _release_host_memory()
        large_ev = None
        if eval_large_studies > 0:
            large_ev = _large_context_eval()
            _release_host_memory()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        # Apply the endpoint-balanced score within each participating stream.
        # Older resumes retain their original checkpoint comparison metric.
        monitors = [r for r in (long_ev, v23_ev) if r is not None]
        if not monitors and rich_ev is not None and rich_ev.get("cate_rmse") is not None:
            monitors = [rich_ev]
        sel_cate = (
            float(np.mean([checkpoint_score(r, settings.get("selection_metric")) for r in monitors]))
            if monitors else None
        )
        long_get = long_ev.get if long_ev is not None else (lambda _k, _d=None: None)
        ev_rec = {
            "step": cur_step,
            "event": "eval",
            "elapsed_s": round(elapsed_s, 2),
            "eval_time_s": round(time.monotonic() - t_ev, 2),
            "eval_mechanism_source": long_get("mechanism_source"),
            "eval_cate_rmse": long_get("cate_rmse"),
            "eval_within_r": long_get("mean_within_study_cate_pearson"),
            "eval_pool_r": long_get("cate_pearson"),
            "eval_ate_rmse": long_get("ate_rmse"),
            "eval_risk_rmse": long_get("risk_rmse"),
            "eval_prop_rmse": long_get("propensity_rmse"),
            "tab_cate_rmse": tab_ev["cate_rmse"] if tab_ev else None,
            "tab_within_r": tab_ev.get("measured_within_r") if tab_ev else None,
            "tab_role_auroc": tab_ev.get("role_signal_auroc") if tab_ev else None,
            "v23_cate_rmse": v23_ev["cate_rmse"] if v23_ev else None,
            "v23_within_r": v23_ev["within_r"] if v23_ev else None,
            "v23_pool_r": v23_ev["pool_r"] if v23_ev else None,
            "v23_prop_rmse": v23_ev["prop_rmse"] if v23_ev else None,
            "v23_ate_rmse": v23_ev["ate_rmse"] if v23_ev else None,
            "selection_metric": settings.get("selection_metric"),
            "selection_cate_rmse": sel_cate,
        }
        for label, metrics in (("eval", long_ev), ("tab", tab_ev), ("v23", v23_ev), ("rich", rich_ev)):
            if metrics and "norm_cate_rmse" in metrics:
                ev_rec.update({f"{label}_{k}": v for k, v in metrics.items()
                               if k.startswith("norm_") or k in ("by_outcome_type", "by_rmst_horizon_days",
                                                               "macro_relative_cate_rmse")})
        if rich_ev is not None:
            ev_rec.update({
                "rich_cate_rmse": rich_ev["cate_rmse"],
                "rich_zero_cate_rmse": rich_ev.get("zero_cate_rmse"),
                "rich_within_r": rich_ev.get("within_r"),
                "rich_pool_r": rich_ev.get("pool_r"),
                "rich_prop_rmse": rich_ev.get("prop_rmse"),
                "rich_ate_rmse": rich_ev.get("ate_rmse"),
                "rich_studies": rich_ev.get("studies"),
            })
        if large_ev is not None:
            ev_rec.update({f"eval_large_{k}": v for k, v in large_ev.items()})
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(ev_rec) + "\n")
        v23_str = (
            f" | {format_monitor_cate(v23_ev, 'v23_')} "
            f"v23_wr={format_monitor_correlation(ev_rec['v23_within_r'])} "
            f"v23_prop={ev_rec['v23_prop_rmse'] or 0.0:.4f}"
            if v23_ev is not None
            else ""
        )
        if rich_ev is not None and rich_ev.get("cate_rmse") is not None:
            v23_str += (
                f" | {format_monitor_cate(rich_ev, 'rich_')} "
                f"rich_wr={format_monitor_correlation(rich_ev.get('within_r'))}"
            )
        if large_ev is not None:
            v23_str += (f" | {format_monitor_cate(large_ev, 'eval_large_')}"
                        f" eval_large_mean_n_ctx={large_ev['mean_n_ctx']}")
        long_str = (
            f"{format_monitor_cate(long_ev, 'long_')} "
            f"within_r={format_monitor_correlation(ev_rec['eval_within_r'])} "
            f"{'norm_ate' if 'norm_ate_rmse' in long_ev else 'ate'}="
            f"{long_ev.get('norm_ate_rmse', long_ev['ate_rmse']):.4f} "
            f"prop={ev_rec['eval_prop_rmse'] or 0.0:.4f} | "
            if long_ev is not None
            else "long=off | "
        )
        print(
            f"[multimodal_pfn eval step={cur_step}] "
            f"{long_str}"
            f"{format_monitor_cate(tab_ev, 'tab_')} "
            f"tab_wr={format_monitor_correlation(ev_rec['tab_within_r'])} "
            f"role_auc={ev_rec['tab_role_auroc'] or 0.0:.4f}"
            f"{v23_str} "
            f"({ev_rec['eval_time_s']:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return ev_rec

    t_start = time.monotonic()
    # Monitors run when any of them has studies (the longitudinal one only with eval_studies > 0)
    any_eval = (eval_studies > 0 or tabular_eval_studies > 0 or (v23_val_store is not None and v23_eval_studies > 0)
                or (rich_val_store is not None and rich_eval_studies > 0) or eval_large_studies > 0)
    if group.primary and start_step == 0 and eval_step_zero and any_eval:
        ev0 = _run_dual_eval(0, 0.0)
        if select_best_checkpoint and ev0["selection_cate_rmse"] is not None \
                and ev0["selection_cate_rmse"] < best_eval_cate:
            best_eval_cate = float(ev0["selection_cate_rmse"])
            settings["best_eval_cate_rmse"] = best_eval_cate
            save_multimodal_pfn_checkpoint(best_path, model, optimizer, scheduler, 0, settings, prior)

    group.barrier()
    if start_step >= steps:
        return {"step": start_step, "best_eval_cate_rmse": best_eval_cate}

    use_rich = rich_train_store is not None and rich_prob > 0.0

    def _frozen_phase_counts() -> tuple[int, int, int, int]:
        if model.temporal_encoder is None:
            raise ValueError("Frozen tabular head phase requires learned_temporal_dim > 0")
        use_v23 = v23_train_store is not None and v23_prob > 0.0
        if use_v23 and not (v23_use_note_stream and v23_train_store.has_note_stream_cache):
            raise ValueError(
                "Frozen tabular head phase with v23_prob > 0 requires "
                "enable_note_numeric_stream=True and a v2 MMAI v23 cache with note streams"
            )
        if use_rich:
            # Streams A, C, and B share the frozen phase by their weights
            w_v = float(v23_prob) if use_v23 else 0.0
            tot_w = w_v + float(rich_prob) + float(multimodal_prob)
            nv = max(0, min(grad_accum_steps, int(round(grad_accum_steps * w_v / tot_w))))
            nr = max(0, min(grad_accum_steps - nv, round(grad_accum_steps * float(rich_prob) / tot_w)))
            return nv, nr, grad_accum_steps - nv - nr, 0
        if use_v23:
            tot_w = float(v23_prob) + float(multimodal_prob)
            v23_frac = (float(v23_prob) / tot_w) if tot_w > 0.0 else 0.5
            nv = max(0, min(grad_accum_steps, int(round(grad_accum_steps * v23_frac))))
            return nv, 0, grad_accum_steps - nv, 0
        return 0, 0, grad_accum_steps, 0

    if head_frozen:
        n_v23_p1, n_rich_p1, n_mm_p1, n_tab_p1 = _frozen_phase_counts()
        n_v23_p2, n_rich_p2, n_mm_p2, n_tab_p2 = n_v23_p1, n_rich_p1, n_mm_p1, n_tab_p1
    else:
        if v23_train_store is not None and v23_prob > 0.0:
            n_v23_p2 = max(0, min(grad_accum_steps, int(round(grad_accum_steps * v23_prob))))
        else:
            n_v23_p2 = 0
        n_rich_p2 = (
            max(0, min(grad_accum_steps - n_v23_p2, round(grad_accum_steps * rich_prob))) if use_rich else 0
        )
        n_mm_p2 = max(
            0,
            min(grad_accum_steps - n_v23_p2 - n_rich_p2, int(round(grad_accum_steps * multimodal_prob))),
        )
        n_tab_p2 = grad_accum_steps - n_v23_p2 - n_rich_p2 - n_mm_p2
        if effective_freeze_steps > 0:
            n_v23_p1, n_rich_p1, n_mm_p1, n_tab_p1 = _frozen_phase_counts()
        else:
            n_v23_p1, n_rich_p1, n_mm_p1, n_tab_p1 = n_v23_p2, n_rich_p2, n_mm_p2, n_tab_p2

    def _step_kinds(cur_step: int) -> list[str]:
        step_rng = np.random.default_rng([seed, cur_step, 4099])
        if head_frozen or cur_step <= effective_freeze_steps:
            nv, nr, nm, nt = n_v23_p1, n_rich_p1, n_mm_p1, n_tab_p1
        else:
            nv, nr, nm, nt = n_v23_p2, n_rich_p2, n_mm_p2, n_tab_p2
        kinds = ["v23"] * nv + ["rich"] * nr + ["multimodal"] * nm + ["tabular"] * nt
        step_rng.shuffle(kinds)
        return kinds

    context_ranges = {
        "multimodal": (min_context_size, stream_b_max_context),
        "tabular": (tabular_min_context, tabular_max_context),
        "v23": (v23_min_context, v23_max_context),
        "rich": (rich_min_context, rich_max_context),
    }

    def _local_studies(step):
        return _assigned_studies(_step_kinds(step), context_ranges, seed, step, group)

    def _rich_jobs():
        for step in range(start_step + 1, steps + 1):
            for micro_idx, kind, n_ctx_ep, _ in _local_studies(step):
                if kind == "rich":
                    yield step, micro_idx, n_ctx_ep

    def _prepare_rich(key):
        step, micro_idx, n_ctx_ep = key
        # Even seeds strictly reserved for training (benchmarks/pfn_tiers.json rich_records).
        rich_seed = 2 * (seed * 100_000 + step * 100 + micro_idx + 1)
        return rich_train_store.prepare_episode(
            rich_seed, n_ctx_ep, rich_query_size, dev, capture_prob=eff_rich_capture_prob, **rich_episode_kwargs
        )

    def _train_jobs():
        # Only CPU-simulated multimodal & pure-tabular episodes enter the worker prefetcher;
        # memory-mapped GPU v23 episodes execute directly in the main process (zero worker RAM).
        for step in range(start_step + 1, steps + 1):
            for micro_idx, kind, n_ctx_ep, ep_rng in _local_studies(step):
                if kind in ("v23", "rich"):
                    continue
                if kind == "multimodal":
                    design = _select_episode_design(
                        seed, step, False, train_designs, micro_step=micro_idx + 1
                    )
                    if use_informative_presence_stream:
                        inc_tab = bool(
                            float(stream_b_tabular_prob) > 0.0
                            and float(
                                np.random.default_rng([seed, step, micro_idx, 0x544142]).random()
                            )
                            < float(stream_b_tabular_prob)
                        )
                        sb_rh_prob = (
                            float(prior.role_hint_prob)
                            if (model.tabular_head.cfg.enable_role_hints and prior.role_hint_prob > 0.0)
                            else 0.0
                        )
                        sb_job = (
                            (
                                "multimodal_presence",
                                design,
                                seed,
                                step,
                                n_ctx_ep + query_size,
                                micro_idx + 1,
                                pbank_str,
                                False,
                                stream_b_library_ref,
                                float(stream_b_library_prob),
                                inc_tab,
                                n_ctx_ep,
                                _stream_b_endpoint(prior, [seed, step, micro_idx, 524287]),
                            )
                            if (stream_b_library_ref or inc_tab or sb_rh_prob > 0.0)
                            else (
                                "multimodal_presence",
                                design,
                                seed,
                                step,
                                n_ctx_ep + query_size,
                                micro_idx + 1,
                                pbank_str,
                                False,
                                stream_b_library_ref,
                                float(stream_b_library_prob),
                            )
                        )
                        yield ((step, micro_idx, n_ctx_ep), sb_job)
                    else:
                        yield (
                            (step, micro_idx, n_ctx_ep),
                            (
                                "multimodal",
                                (
                                    design,
                                    seed,
                                    step,
                                    False,
                                    n_ctx_ep + query_size,
                                    model.schema_version,
                                    micro_idx + 1,
                                    True,
                                    pbank_str,
                                ),
                            ),
                        )
                else:
                    p_ep = None if unified_prior else _sample_log_uniform_int(
                        ep_rng, tabular_min_features, tabular_max_features
                    )
                    # Even seeds strictly reserved for training in oci.tabular_pfn!
                    tab_seed = 2 * (seed * 100_000 + step * 100 + micro_idx + 1)
                    yield (
                        (step, micro_idx, n_ctx_ep),
                        (
                            "tabular",
                            tab_seed,
                            n_ctx_ep,
                            tabular_query_size,
                            p_ep,
                            prior_train_dict,
                        ),
                    )

    prefetch_workers = num_workers if (n_mm_p1 + n_mm_p2 + n_tab_p2) > 0 else 0
    model.train()
    with _MixedEpisodePrefetcher(
        _train_jobs(), num_workers=prefetch_workers, max_inflight=max_inflight
    ) as prefetcher, _rich_prefetch(
        _rich_jobs(), _prepare_rich, enabled=num_workers > 0 and n_rich_p1 + n_rich_p2 > 0
    ) as rich_next:
        for step in range(start_step + 1, steps + 1):
            cur_head_frozen = bool(head_frozen or (step <= effective_freeze_steps))
            if not head_frozen:
                _set_tabular_head_trainable(model, not cur_head_frozen)
            optimizer.zero_grad(set_to_none=True)
            mm_losses, tab_losses, v23_losses, aux_z_losses = [], [], [], []
            mm_cates, tab_cates, v23_cates = [], [], []
            mm_props, tab_roles, v23_props = [], [], []
            mm_n_list, tab_n_list, tab_p_list = [], [], []
            v23_n_list, v23_p_list = [], []
            rich_losses, rich_cates, rich_props, rich_n_list, rich_p_list = [], [], [], [], []
            cate_shares = []
            rich_skipped = 0
            rich_capture_stats = {k: [] for k in ("rich_capture_fraction", "rich_single_cohort_fraction",
                                                  "rich_disease_program_fraction", "rich_notes_retained",
                                                  "rich_no_notes_fraction")}
            valid_micros = 0
            n_head_detached_micros = 0

            # Annealed from-scratch temporal warmup (decays linearly to 0 after temporal_warmup_steps)
            if temporal_warmup_steps > 0:
                w_scale = max(0.0, 1.0 - float(step - 1) / float(temporal_warmup_steps))
            else:
                w_scale = 1.0
            cur_aux_z_weight = float(aux_z_loss_weight) * w_scale
            cur_gate_floor = float(learned_gate_floor) * w_scale
            cur_screen_learned: bool | None = (
                True
                if (
                    screen_learned_during_warmup_only
                    and temporal_warmup_steps > 0
                    and step <= temporal_warmup_steps
                )
                else None
            )

            for micro_idx, kind_sched, n_ctx_ep, _rng in _local_studies(step):
                if kind_sched == "v23":
                    assert v23_train_store is not None
                    v23_seed = 2 * (seed * 100_000 + step * 100 + micro_idx + 1)
                    want_ns = bool(v23_use_note_stream and v23_train_store.has_note_stream_cache)
                    ep = v23_train_store.sample_episode(
                        v23_seed,
                        n_ctx_ep,
                        v23_query_size,
                        dev,
                        sent_km_k=v23_sent_km_k,
                        num_km_k=v23_num_km_k if v23_train_store.has_num_cache else 0,
                        num_km_tau=v23_num_km_tau,
                        lex_svd_dim=v23_lex_svd_dim if v23_train_store.has_lex_cache else 0,
                        lex_tfidf_dim=v23_lex_tfidf_dim if v23_train_store.has_lex_cache else 0,
                        lex_tfidf_max_corr=v23_lex_tfidf_max_corr,
                        include_note_stream=want_ns,
                        include_note_cadence=v23_include_note_cadence,
                        note_presence_prob=v23_note_presence_prob,
                        within_cancer_prob=v23_within_cancer_prob,
                        notes_only_prob=v23_notes_only_prob,
                        numeric_factor_boost=v23_numeric_factor_boost,
                        prior=prior,
                        unified_prior=unified_prior,
                        unmeasured_conf_sign=v23_unmeasured_conf_sign,
                        **_v23_rich_kwargs(model.feature_cfg, v23_shift_gaps, host_note_stream=host_note_stream),
                    )
                    oracle = torch.stack([ep["true_y0_q"], ep["true_y1_q"]], dim=1)
                    ep_meta = ep["meta"]
                    v23_otype = str(ep_meta.get("outcome_type", "binary"))
                    v23_ev_ctx = ep.get("event_ctx") if v23_otype in ("survival", "rmst") else None
                    v23_rh = ep.get("role_hints") if model.tabular_head.cfg.enable_role_hints else None
                    v23_is_notes_only = bool(ep_meta.get("obs_mode") == "notes_only")
                    detach_head_now = bool(
                        detach_head_on_notes_only and v23_is_notes_only and not cur_head_frozen
                    )
                    aux_out = _SequentialAux() if cur_aux_z_weight > 0.0 else None
                    with _temporary_freeze_tabular_head(model, detach_head_now):
                        if want_ns and ep.get("note_stream_ctx") is not None:
                            ol, pl, sc, head_memory = model.forward_notes_only_from_explicit(
                                ep["X_ctx"],
                                ep["X_q"],
                                ep["note_stream_ctx"],
                                ep["note_stream_q"],
                                ep["t_ctx"],
                                ep["y_ctx"],
                                M_exp_ctx=ep.get("M_ctx"),
                                M_exp_q=ep.get("M_q"),
                                outcome_type=v23_otype,
                                event_ctx=v23_ev_ctx,
                                role_hints=v23_rh,
                                precision=precision,
                                always_screen_learned_cols=cur_screen_learned,
                                learned_gate_floor=cur_gate_floor,
                                aux_z_collector=aux_out,
                                **_encoder_grad_kwargs(encoder_grad_patients, seed, step, micro_idx),
                            )
                        else:
                            ol, pl, sc, head_memory = model.forward_tabular(
                                ep["X_ctx"],
                                ep["t_ctx"],
                                ep["y_ctx"],
                                ep["X_q"],
                                M_ctx=ep.get("M_ctx"),
                                M_q=ep.get("M_q"),
                                outcome_type=v23_otype,
                                event_ctx=v23_ev_ctx,
                                role_hints=v23_rh,
                            )
                        ep_loss, parts = model.tabular_head.loss_components(
                            ol,
                            pl,
                            sc,
                            oracle,
                            ep["true_prop_q"],
                            true_roles=None,
                            ard_tau=head_memory.last_ard_tau,
                        )
                        del head_memory
                        updated = _backward_study(model, ep_loss, aux_out, oracle, ep["true_prop_q"],
                                                  cur_aux_z_weight, grad_accum_steps, aux_z_losses)
                        del ep, aux_out
                        if updated:
                            valid_micros += 1
                            if detach_head_now:
                                n_head_detached_micros += 1
                            v23_losses.append(float(ep_loss.detach().item()))
                            v23_cates.append(float(parts["cate_loss"]))
                            v23_props.append(float(parts["propensity_loss"]))
                            cate_shares.append(float(parts.get("cate_loss_share", 0.0)))
                            v23_n_list.append(int(ep_meta["n_ctx"]))
                            v23_p_list.append(int(ep_meta["p"]))
                    continue
                if kind_sched == "rich":
                    assert rich_train_store is not None
                    ep = rich_next((step, micro_idx, n_ctx_ep))
                    if ep is None:
                        rich_skipped += 1
                        continue
                    oracle = torch.stack([ep["true_y0_q"], ep["true_y1_q"]], dim=1)
                    ep_meta = ep["meta"]
                    rich_otype = str(ep_meta.get("outcome_type", "binary"))
                    rich_ev_ctx = ep.get("event_ctx") if rich_otype in ("survival", "rmst") else None
                    rich_rh = ep.get("role_hints") if model.tabular_head.cfg.enable_role_hints else None
                    detach_head_now = not cur_head_frozen and _detach_rich_head(ep_meta, detach_head_on_notes_only)
                    aux_out = _SequentialAux() if cur_aux_z_weight > 0.0 else None
                    with _temporary_freeze_tabular_head(model, detach_head_now):
                        rich_rows = ep.get("rows_ctx") is not None
                        if ep.get("note_stream_ctx") is not None or rich_rows:
                            ol, pl, sc, head_memory = model.forward_notes_only_from_explicit(
                                ep["X_ctx"],
                                ep["X_q"],
                                ep["note_stream_ctx"],
                                ep["note_stream_q"],
                                ep["t_ctx"],
                                ep["y_ctx"],
                                M_exp_ctx=ep.get("M_ctx"),
                                M_exp_q=ep.get("M_q"),
                                outcome_type=rich_otype,
                                event_ctx=rich_ev_ctx,
                                role_hints=rich_rh,
                                precision=precision,
                                always_screen_learned_cols=cur_screen_learned,
                                learned_gate_floor=cur_gate_floor,
                                aux_z_collector=aux_out,
                                **({"rows_ctx": ep["rows_ctx"], "rows_q": ep["rows_q"]} if rich_rows else {}),
                                **_encoder_grad_kwargs(encoder_grad_patients, seed, step, micro_idx),
                            )
                        else:
                            ol, pl, sc, head_memory = model.forward_tabular(
                                ep["X_ctx"],
                                ep["t_ctx"],
                                ep["y_ctx"],
                                ep["X_q"],
                                M_ctx=ep.get("M_ctx"),
                                M_q=ep.get("M_q"),
                                outcome_type=rich_otype,
                                event_ctx=rich_ev_ctx,
                                role_hints=rich_rh,
                            )
                        ep_loss, parts = model.tabular_head.loss_components(
                            ol,
                            pl,
                            sc,
                            oracle,
                            ep["true_prop_q"],
                            true_roles=None,
                            ard_tau=head_memory.last_ard_tau,
                        )
                        del head_memory
                        updated = _backward_study(model, ep_loss, aux_out, oracle, ep["true_prop_q"],
                                                  cur_aux_z_weight, grad_accum_steps, aux_z_losses)
                        del ep, aux_out
                        if updated:
                            valid_micros += 1
                            if detach_head_now:
                                n_head_detached_micros += 1
                            rich_losses.append(float(ep_loss.detach().item()))
                            rich_cates.append(float(parts["cate_loss"]))
                            rich_props.append(float(parts["propensity_loss"]))
                            cate_shares.append(float(parts.get("cate_loss_share", 0.0)))
                            rich_n_list.append(int(ep_meta["n_ctx"]))
                            rich_capture_stats["rich_capture_fraction"].append(float(ep_meta["capture"] != "reference"))
                            rich_capture_stats["rich_single_cohort_fraction"].append(float(ep_meta["single_cohort"]))
                            rich_capture_stats["rich_disease_program_fraction"].append(
                                float(any(c.startswith("disease_") for c in ep_meta["program_columns"]))
                            )
                            rich_capture_stats["rich_notes_retained"].append(ep_meta["notes_retained"])
                            rich_capture_stats["rich_no_notes_fraction"].append(ep_meta["no_notes"])
                            rich_p_list.append(int(ep_meta["p"]))
                    continue

                meta, kind, payload, prov = prefetcher.next_item()
                if meta != (step, micro_idx, n_ctx_ep):
                    raise RuntimeError("Prefetched episode disagrees with the local training schedule")
                if kind in ("multimodal", "multimodal_presence"):
                    rows = payload
                    ctx_rows = rows[:n_ctx_ep]
                    q_rows = rows[n_ctx_ep:]
                    mm_notes_only, visible_feeds = _stream_b_visibility(
                        kind, prov, multimodal_notes_only_prob, seed, step, micro_idx,
                    )
                    conv = None
                    mm_otype = str(prov.get("outcome_type", "binary"))
                    mm_t_ctx: torch.Tensor | None = None
                    mm_y_ctx: torch.Tensor | None = None
                    mm_ev_ctx: torch.Tensor | None = None
                    if mm_otype != "binary":
                        t_all = np.asarray([r["treatment_indicator"] for r in rows], dtype=np.float32)
                        y_all = np.asarray([r["outcome_indicator"] for r in rows], dtype=np.float32)
                        y0_all = np.asarray([r[TARGETS[0]] for r in rows], dtype=np.float32)
                        y1_all = np.asarray([r[TARGETS[1]] for r in rows], dtype=np.float32)
                        pr_all = np.asarray([r[PROPENSITY_COL] for r in rows], dtype=np.float32)
                        if mm_otype == "survival" and str(prior.survival_estimand) == "rmst":
                            from oci.tabular_pfn.prior import convert_study_outcome

                            mm_out_rng = np.random.default_rng([seed, step, micro_idx, 524287])
                            ev_all = np.asarray([r["event_indicator"] for r in rows], dtype=np.float32)
                            conv = convert_study_outcome(
                                {
                                    "t": t_all,
                                    "y": y_all,
                                    "event": ev_all,
                                    "_conversion_effect": prov.get("_conversion_effect"),
                                    "true_y0": y0_all,
                                    "true_y1": y1_all,
                                    "true_ite": y1_all - y0_all,
                                    "true_propensity": pr_all,
                                    "meta": {
                                        "outcome_type": "survival",
                                        "is_null_hte": bool(prov.get("is_null_hte", False)),
                                    },
                                },
                                "rmst",
                                mm_out_rng,
                                censor_score=_record_censor_score(rows, n_ctx_ep, visible_feeds),
                            )
                            mm_otype = "rmst"
                            mm_t_ctx = torch.from_numpy(conv["t"][:n_ctx_ep]).to(dev)
                            mm_y_ctx = torch.from_numpy(conv["y"][:n_ctx_ep]).to(dev)
                            mm_ev_ctx = torch.from_numpy(conv["event"][:n_ctx_ep]).to(dev)
                            q0 = conv["true_y0"][n_ctx_ep:]
                            q1 = conv["true_y1"][n_ctx_ep:]
                        else:
                            mm_t_ctx = torch.from_numpy(t_all[:n_ctx_ep]).to(dev)
                            mm_y_ctx = torch.from_numpy(y_all[:n_ctx_ep]).to(dev)
                            if mm_otype in ("survival", "rmst"):
                                ev_all = np.asarray([r["event_indicator"] for r in ctx_rows], dtype=np.float32)
                                mm_ev_ctx = torch.from_numpy(ev_all[:n_ctx_ep]).to(dev)
                            if mm_otype == "survival":
                                eta_obs_ctx = np.where(
                                    t_all[:n_ctx_ep] > 0.5, y1_all[:n_ctx_ep], y0_all[:n_ctx_ep]
                                )
                                ctx_center = float(eta_obs_ctx.mean())
                                q0 = y0_all[n_ctx_ep:] - ctx_center
                                q1 = y1_all[n_ctx_ep:] - ctx_center
                            else:
                                q0 = y0_all[n_ctx_ep:]
                                q1 = y1_all[n_ctx_ep:]
                        oracle = torch.stack(
                            [torch.from_numpy(q0).to(dev), torch.from_numpy(q1).to(dev)],
                            dim=1,
                        ).float()
                        true_prop = torch.from_numpy(pr_all[n_ctx_ep:]).to(dev).float()
                    else:
                        if prior.continuous_outcome_prob > 0.0 or prior.survival_outcome_prob > 0.0:
                            from oci.tabular_pfn.prior import convert_study_outcome, sample_outcome_type

                            mm_out_rng = np.random.default_rng([seed, step, micro_idx, 524287])
                            mm_otype = sample_outcome_type(prior, mm_out_rng)
                        if mm_otype != "binary":
                            t_all = np.asarray([r["treatment_indicator"] for r in rows], dtype=np.float32)
                            y_all = np.asarray([r["outcome_indicator"] for r in rows], dtype=np.float32)
                            y0_all = np.asarray([r[TARGETS[0]] for r in rows], dtype=np.float32)
                            y1_all = np.asarray([r[TARGETS[1]] for r in rows], dtype=np.float32)
                            pr_all = np.asarray([r[PROPENSITY_COL] for r in rows], dtype=np.float32)
                            conv = convert_study_outcome(
                                {
                                    "t": t_all,
                                    "y": y_all,
                                    "_conversion_effect": prov.get("_conversion_effect"),
                                    "true_y0": y0_all,
                                    "true_y1": y1_all,
                                    "true_ite": y1_all - y0_all,
                                    "true_propensity": pr_all,
                                    "meta": {
                                        "outcome_type": "binary",
                                        "is_null_hte": bool(prov.get("is_null_hte", False)),
                                    },
                                    "_unified": prov.get("_unified"),
                                },
                                mm_otype,
                                mm_out_rng,
                                censor_score=_record_censor_score(rows, n_ctx_ep, visible_feeds),
                            )
                            mm_t_ctx = torch.from_numpy(conv["t"][:n_ctx_ep]).to(dev)
                            mm_y_ctx = torch.from_numpy(conv["y"][:n_ctx_ep]).to(dev)
                            if mm_otype in ("survival", "rmst"):
                                mm_ev_ctx = torch.from_numpy(conv["event"][:n_ctx_ep]).to(dev)
                            if mm_otype == "survival":
                                eta_obs_ctx = np.where(
                                    conv["t"][:n_ctx_ep] > 0.5,
                                    conv["true_y1"][:n_ctx_ep],
                                    conv["true_y0"][:n_ctx_ep],
                                )
                                ctx_center = float(eta_obs_ctx.mean())
                                q0 = conv["true_y0"][n_ctx_ep:] - ctx_center
                                q1 = conv["true_y1"][n_ctx_ep:] - ctx_center
                            else:
                                q0 = conv["true_y0"][n_ctx_ep:]
                                q1 = conv["true_y1"][n_ctx_ep:]
                            oracle = torch.stack(
                                [torch.from_numpy(q0).to(dev), torch.from_numpy(q1).to(dev)],
                                dim=1,
                            ).float()
                            true_prop = torch.from_numpy(pr_all[n_ctx_ep:]).to(dev).float()
                        else:
                            oracle = torch.tensor(
                                [[r[k] for k in TARGETS] for r in q_rows],
                                device=dev,
                                dtype=torch.float32,
                            )
                            true_prop = torch.tensor(
                                [r[PROPENSITY_COL] for r in q_rows],
                                device=dev,
                                dtype=torch.float32,
                            )
                    mm_et_all = prov.get("extra_tabular")
                    mm_et_m_all = prov.get("extra_tabular_M")
                    mm_rh = (
                        _stream_b_hints(prov, n_ctx_ep, prior.role_hint_prob, mm_otype, conv)
                        if model.tabular_head.cfg.enable_role_hints
                        else None
                    )
                    detach_head_now = bool(
                        detach_head_on_notes_only and mm_notes_only and not cur_head_frozen
                    )
                    aux_out = _SequentialAux() if cur_aux_z_weight > 0.0 else None
                    with _temporary_freeze_tabular_head(model, detach_head_now):
                        ol, pl, sc, head_memory = model(
                            ctx_rows,
                            q_rows,
                            notes_only=mm_notes_only,
                            extra_tabular_ctx=mm_et_all[:n_ctx_ep] if mm_et_all is not None else None,
                            extra_tabular_q=mm_et_all[n_ctx_ep:] if mm_et_all is not None else None,
                            extra_tabular_M_ctx=mm_et_m_all[:n_ctx_ep] if mm_et_m_all is not None else None,
                            extra_tabular_M_q=mm_et_m_all[n_ctx_ep:] if mm_et_m_all is not None else None,
                            t_ctx=mm_t_ctx,
                            y_ctx=mm_y_ctx,
                            outcome_type=mm_otype,
                            event_ctx=mm_ev_ctx,
                            role_hints=mm_rh,
                            precision=precision,
                            always_screen_learned_cols=cur_screen_learned,
                            learned_gate_floor=cur_gate_floor,
                            aux_z_collector=aux_out,
                            **_encoder_grad_kwargs(encoder_grad_patients, seed, step, micro_idx),
                        )
                        ep_loss, parts = model.tabular_head.loss_components(
                            ol,
                            pl,
                            sc,
                            oracle,
                            true_prop,
                            true_roles=None,
                            ard_tau=head_memory.last_ard_tau,
                        )
                        del head_memory
                        updated = _backward_study(model, ep_loss, aux_out, oracle, true_prop,
                                                  cur_aux_z_weight, grad_accum_steps, aux_z_losses)
                        del rows, ctx_rows, q_rows, aux_out
                        if updated:
                            valid_micros += 1
                            if detach_head_now:
                                n_head_detached_micros += 1
                            mm_losses.append(float(ep_loss.detach().item()))
                            mm_cates.append(float(parts["cate_loss"]))
                            mm_props.append(float(parts["propensity_loss"]))
                            cate_shares.append(float(parts.get("cate_loss_share", 0.0)))
                            mm_n_list.append(n_ctx_ep)
                else:
                    ep = payload
                    X = ep["X"]
                    M = ep["M"]
                    t = ep["t"]
                    y = ep["y"]
                    tab_otype = str(ep.get("meta", {}).get("outcome_type", "binary"))
                    X_ctx_t = torch.from_numpy(X[:n_ctx_ep]).to(dev)
                    M_ctx_t = torch.from_numpy(M[:n_ctx_ep]).to(dev)
                    t_ctx_t = torch.from_numpy(t[:n_ctx_ep]).to(dev)
                    y_ctx_t = torch.from_numpy(y[:n_ctx_ep]).to(dev)
                    ev_ctx_t = (
                        torch.from_numpy(ep["event"][:n_ctx_ep]).to(dev)
                        if tab_otype in ("survival", "rmst")
                        else None
                    )
                    X_q_t = torch.from_numpy(X[n_ctx_ep:]).to(dev)
                    M_q_t = torch.from_numpy(M[n_ctx_ep:]).to(dev)
                    t0_q_np = ep["true_y0"][n_ctx_ep:]
                    t1_q_np = ep["true_y1"][n_ctx_ep:]
                    if tab_otype == "survival":
                        eta_obs_ctx = np.where(
                            t[:n_ctx_ep] > 0.5, ep["true_y1"][:n_ctx_ep], ep["true_y0"][:n_ctx_ep]
                        )
                        ctx_shift = float(eta_obs_ctx.mean())
                        t0_q_np = t0_q_np - ctx_shift
                        t1_q_np = t1_q_np - ctx_shift
                    oracle = torch.from_numpy(np.stack([t0_q_np, t1_q_np], axis=1)).to(dev)
                    true_prop = torch.from_numpy(ep["true_propensity"][n_ctx_ep:]).to(dev)
                    true_roles = torch.from_numpy(ep.get("role_targets", ep["roles"])).to(dev)
                    tab_rh = None
                    if model.tabular_head.cfg.enable_role_hints and prior.role_hint_prob > 0.0:
                        hint_rng = np.random.default_rng(
                            [seed, step, micro_idx, 0x48494E54]
                        )
                        rh_np = sample_training_role_hints(
                            ep.get("role_targets", ep["roles"]), hint_rng, prob=prior.role_hint_prob,
                            context=ep["X"][:n_ctx_ep],
                        )
                        if rh_np is not None:
                            tab_rh = torch.from_numpy(rh_np).to(dev)
                    ol, pl, sc, mem = model.forward_tabular(
                        X_ctx_t,
                        t_ctx_t,
                        y_ctx_t,
                        X_q_t,
                        M_ctx=M_ctx_t,
                        M_q=M_q_t,
                        outcome_type=tab_otype,
                        event_ctx=ev_ctx_t,
                        role_hints=tab_rh,
                    )
                    ep_loss, parts = model.tabular_head.loss_components(
                        ol,
                        pl,
                        sc,
                        oracle,
                        true_prop,
                        role_logits=mem.role_logits,
                        nuis_screen_logits=mem.nuis_screen_logits,
                        mod_screen_logits=mem.mod_screen_logits,
                        true_roles=true_roles,
                        ard_tau=mem.last_ard_tau,
                    )
                    del ep
                    if torch.isfinite(ep_loss):
                        (ep_loss / grad_accum_steps).backward()
                        valid_micros += 1
                        tab_losses.append(float(ep_loss.detach().item()))
                        tab_cates.append(float(parts["cate_loss"]))
                        tab_roles.append(float(parts.get("role_loss", 0.0)))
                        cate_shares.append(float(parts.get("cate_loss_share", 0.0)))
                        tab_n_list.append(n_ctx_ep)
                        tab_p_list.append(int(prov["p"]))

            metrics = group.metrics(dev, {
                "valid_micros": valid_micros,
                "n_head_detached_micros": n_head_detached_micros,
                **({"rich_skipped": rich_skipped} if use_rich else {}),
            }, {
                "mm_loss": mm_losses, "mm_cate_loss": mm_cates, "mm_prop_loss": mm_props,
                "v23_loss": v23_losses, "v23_cate_loss": v23_cates, "v23_prop_loss": v23_props,
                "tab_loss": tab_losses, "tab_cate_loss": tab_cates, "tab_role_loss": tab_roles,
                "cate_loss_share": cate_shares,
                "aux_z_loss": aux_z_losses, "mean_mm_n": mm_n_list, "mean_v23_n": v23_n_list,
                "mean_v23_p": v23_p_list, "mean_tab_n": tab_n_list, "mean_tab_p": tab_p_list,
                **({
                    "rich_loss": rich_losses, "rich_cate_loss": rich_cates, "rich_prop_loss": rich_props,
                    "mean_rich_n": rich_n_list, "mean_rich_p": rich_p_list, **rich_capture_stats,
                } if use_rich else {}),
            })
            # Add the full L2-SP penalty once per replica *after* summing data gradients.
            # A rank that saw only detached episodes must still update the shared head.
            group.sum_gradients((p for grp in param_groups for p in grp["params"]), dev)
            anchor_val = 0.0
            drift_rms = 0.0
            if anchor_snapshot is not None:
                has_tab_grad = (not cur_head_frozen) and any(p.grad is not None for p in tab_params)
                if anchor_weight > 0.0 and has_tab_grad:
                    anc_pen, drift_rms = _anchor_penalty(model.tabular_head, anchor_snapshot)
                    anc_loss = anchor_weight * anc_pen
                    if torch.isfinite(anc_loss):
                        anc_loss.backward()
                        anchor_val = float(anc_loss.detach().item())
                else:
                    with torch.no_grad():
                        _, drift_rms = _anchor_penalty(model.tabular_head, anchor_snapshot)

            if metrics["valid_micros"] > 0:
                all_trainable = [
                    p for grp in param_groups for p in grp["params"] if p.grad is not None
                ]
                if all_trainable:
                    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
            scheduler.step()

            need_save = save_every > 0 and (step % save_every == 0 or step == steps)
            need_eval = eval_every > 0 and any_eval and (step % eval_every == 0 or step == steps)
            if step % 10 == 0:
                _release_host_memory()
            if not group.primary:
                if need_eval or need_save:
                    group.barrier()
                continue
            elapsed = time.monotonic() - t_start
            rec = {
                "step": step,
                "event": "train",
                "temporal_lr": (
                    float(optimizer.param_groups[temp_group_idx]["lr"])
                    if temp_group_idx is not None
                    else 0.0
                ),
                "tabular_lr": (
                    float(optimizer.param_groups[tab_group_idx]["lr"])
                    if (tab_group_idx is not None and not cur_head_frozen)
                    else 0.0
                ),
                "tabular_head_frozen": cur_head_frozen,
                "freeze_cate_gates": bool(model.model_cfg.freeze_cate_gates),
                "screen_learned_active": bool(
                    model.model_cfg.always_screen_learned_cols
                    if cur_screen_learned is None
                    else cur_screen_learned
                ),
                **metrics,
                "world_size": group.size,
                "anchor_loss": anchor_val,
                "aux_z_weight": cur_aux_z_weight,
                "learned_gate_floor": cur_gate_floor,
                "head_drift_rms": drift_rms,
                "elapsed_s": round(elapsed, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            if step == 1 or step % 10 == 0 or step == steps:
                v23_msg = (
                    f"v23_loss={rec['v23_loss'] or 0.0:.3f} "
                    f"v23_cate={rec['v23_cate_loss'] or 0.0:.4f} | "
                    if rec["v23_loss"] is not None
                    else ""
                )
                if rec.get("rich_loss") is not None:
                    v23_msg += f"rich_loss={rec['rich_loss'] or 0.0:.3f} rich_cate={rec['rich_cate_loss'] or 0.0:.4f} | "
                print(
                    f"[multimodal_pfn step={step:4d}/{steps}] "
                    f"mm_loss={rec['mm_loss'] or 0.0:.3f} "
                    f"mm_cate={rec['mm_cate_loss'] or 0.0:.4f} | "
                    f"{v23_msg}"
                    f"tab_loss={rec['tab_loss'] or 0.0:.3f} "
                    f"tab_role={rec['tab_role_loss'] or 0.0:.3f} | "
                    f"drift={drift_rms:.5f} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )

            if need_save:
                save_multimodal_pfn_checkpoint(
                    ckpt_path, model, optimizer, scheduler, step, settings, prior
                )

            if need_eval:
                ev = _run_dual_eval(step, elapsed)
                if select_best_checkpoint and ev["selection_cate_rmse"] is not None \
                        and ev["selection_cate_rmse"] < best_eval_cate:
                    best_eval_cate = float(ev["selection_cate_rmse"])
                    settings["best_eval_cate_rmse"] = best_eval_cate
                    save_multimodal_pfn_checkpoint(
                        best_path, model, optimizer, scheduler, step, settings, prior
                    )
                    if need_save:
                        save_multimodal_pfn_checkpoint(
                            ckpt_path, model, optimizer, scheduler, step, settings, prior
                        )
                model.train()
            if need_eval or need_save:
                group.barrier()

    return {"step": steps, "best_eval_cate_rmse": best_eval_cate}


# ==============================================================================
# 9. CLI ENTRYPOINT (python -m oci.longitudinal.multimodal_pfn train|evaluate)
# ==============================================================================
def _build_parser(train_defaults: dict | None = None) -> argparse.ArgumentParser:
    from .multimodal_pfn_presets import PRESETS

    parser = argparse.ArgumentParser(
        description="MultimodalTabularPFN hybrid warm-started trainer & evaluator"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train or resume MultimodalTabularPFN")
    tr.add_argument("--run-dir", required=True, type=Path)
    tr.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="Named recipe (oci/longitudinal/multimodal_pfn_presets.py) supplying every training "
        "setting; explicit flags override it and are recorded in RUN_DIR/train_args.json.",
    )
    tr.add_argument("--tabular-init-dir", default=None, type=Path, help="Required without --preset.")
    tr.add_argument(
        "--tabular-init-checkpoint",
        choices=("best", "final"),
        default="final",
        help="Head start: checkpoint.pt (final, default) or best_checkpoint.pt when present (best).",
    )
    tr.add_argument("--backbone-path", default=None, type=Path, help="Required without --preset.")
    tr.add_argument(
        "--init-from",
        default=None,
        type=Path,
        help="Warm-start every weight (tabular head and temporal encoder) from an earlier Stage-3 "
        "run directory or checkpoint file, with a fresh optimizer and this run's settings. The head "
        "configuration and the prior come from --tabular-init-dir when given (optional with this flag).",
    )
    tr.add_argument(
        "--init-from-head",
        default="source",
        choices=("source", "tabular_init_dir"),
        help="With --init-from: 'source' (default) takes the tabular head from the --init-from checkpoint; "
        "'tabular_init_dir' takes the head and its L2-SP anchor from --tabular-init-dir and only the "
        "temporal encoder from --init-from.",
    )
    tr.add_argument(
        "--prior-library",
        default=None,
        type=Path,
        help="Prior file (unified_prior_v1, unified_prior_v2 or prior_library_v1) for tabular replay and record mechanisms; "
        "its SHA-256 is recorded and a resume with a changed file is refused.",
    )
    tr.add_argument(
        "--stream-b-library-prob",
        type=float,
        default=0.0,
        help="Fraction of Stream-B training episodes whose treatment and outcome come from library "
        "programs (needs --prior-library and --use-informative-presence-stream).",
    )
    tr.add_argument(
        "--stream-b-tabular-prob",
        type=float,
        default=0.0,
        help="Fraction of Stream-B episodes that also supply pre-structured patient-level tabular "
        "covariates (and optional role hints) alongside raw multimodal streams.",
    )
    tr.add_argument("--structured-init-dir", default=None, type=Path)
    tr.add_argument("--design-bank", default=str(DEFAULT_BANK))
    tr.add_argument("--paraphrase-bank", default=None)
    tr.add_argument("--v23-cache-dir", default=None, type=Path)
    tr.add_argument("--v23-prob", type=float, default=0.0)
    tr.add_argument("--v23-train-split", default="train_unseen")
    tr.add_argument("--v23-eval-split", default="validation")
    tr.add_argument("--v23-eval-studies", type=int, default=32)
    tr.add_argument("--v23-eval-context", type=int, default=800)
    tr.add_argument("--v23-min-context", type=int, default=120)
    tr.add_argument("--v23-max-context", type=int, default=4000)
    tr.add_argument("--v23-query-size", type=int, default=128)
    tr.add_argument("--v23-notes-only-prob", type=float, default=0.55)
    tr.add_argument("--v23-within-cancer-prob", type=float, default=0.65)
    tr.add_argument("--v23-numeric-factor-boost", type=float, default=0.50)
    tr.add_argument(
        "--v23-unmeasured-conf-sign",
        choices=("same", "independent"),
        default="independent",
        help="Signs of the Stream-A unmeasured confounder on treatment and outcome.",
    )
    tr.add_argument("--v23-include-note-cadence", action="store_true")
    tr.add_argument("--v23-note-presence-prob", type=float, default=0.0)
    tr.add_argument(
        "--v23-note-day-shift",
        action="store_true",
        help="Move each Stream-A patient's notes back by a last-note-to-index gap drawn from the "
        "--rich-cache-dir training split (the v23 cache dates every last note at day 0).",
    )
    tr.add_argument(
        "--host-note-stream",
        action="store_true",
        help="Keep Stream-A and Stream-C note streams on the host and move each temporal-encoder "
        "block to the device when it is encoded (the same values; for contexts of many patients).",
    )
    tr.add_argument(
        "--encoder-grad-patients",
        type=int,
        default=None,
        help="In training passes with more context patients than this, encode a seeded random set of "
        "context blocks covering at least this many patients with gradients and the rest without "
        "(query patients always with). Default: every patient.",
    )
    tr.add_argument(
        "--simulated-max-context",
        type=int,
        default=None,
        help="Largest Stream-B (simulated, live-encoded) context; default --context-size.",
    )
    tr.add_argument("--eval-large-context-size", type=int, default=0,
                    help="Context size of the large-context monitor (Stream C, else Stream A); 0 = off.")
    tr.add_argument("--eval-large-studies", type=int, default=0,
                    help="Studies of the large-context monitor; 0 = off.")
    tr.add_argument(
        "--rich-cache-dir",
        default=None,
        type=Path,
        help="Stream-C cache (python -m oci.longitudinal.rich_cache prepare) of a rich_records_v1 corpus.",
    )
    tr.add_argument(
        "--rich-prob",
        type=float,
        default=0.0,
        help="Fraction of micro-steps that are Stream-C rich-records episodes with library mechanisms "
        "(needs --rich-cache-dir and --prior-library).",
    )
    tr.add_argument("--rich-train-split", default="train")
    tr.add_argument("--rich-eval-split", default="monitor")
    tr.add_argument("--rich-eval-studies", type=int, default=32)
    tr.add_argument("--rich-eval-context", type=int, default=800)
    tr.add_argument("--rich-min-context", type=int, default=120)
    tr.add_argument("--rich-max-context", type=int, default=4000)
    tr.add_argument("--rich-query-size", type=int, default=128)
    tr.add_argument("--rich-notes-only-prob", type=float, default=0.40)
    tr.add_argument("--rich-longitudinal-prob", type=float, default=0.40)
    tr.add_argument(
        "--rich-longitudinal-documented-prob",
        type=float,
        default=0.0,
        help="Fraction of Stream-C episodes that fuse pre-structured documented covariates "
        "together with all 5 longitudinal streams.",
    )
    tr.add_argument("--rich-within-cohort-prob", type=float, default=0.65)
    tr.add_argument("--rich-capture-prob", type=float, default=0.0,
                    help="Probability of partial chart capture with the tabular head frozen. Mutually exclusive "
                         "with --rich-note-presence-prob. Applies to notes_only, longitudinal and longitudinal_documented.")
    tr.add_argument("--rich-note-presence-prob", type=float, default=0.35)
    tr.add_argument("--use-informative-presence-stream", action="store_true")
    tr.add_argument(
        "--select-best-checkpoint",
        action="store_true",
        help="Opt-in to saving best_checkpoint.pt from in-domain monitoring evals (disabled by default).",
    )
    tr.add_argument("--learned-temporal-dim", type=int, default=32)
    tr.add_argument("--event-width", type=int, default=128)
    tr.add_argument("--event-layers", type=int, default=2)
    tr.add_argument("--event-heads", type=int, default=4)
    tr.add_argument("--temporal-chunk-size", type=int, default=1024)
    tr.add_argument("--no-always-screen-learned", action="store_true")
    tr.add_argument(
        "--screen-learned-during-warmup-only",
        action="store_true",
        help="Force all learned Z columns into ARD solvers only during temporal_warmup_steps (Phase 3a); revert to merit-based top-K screening in Phase 3b and inference.",
    )
    tr.add_argument("--enable-note-numeric-stream", action="store_true")
    tr.add_argument(
        "--note-chunk-pooling",
        action="store_true",
        help="Pool each note's text chunks with a learned attention score (needs a feature preset with "
        "note_chunk_stream and --enable-note-numeric-stream).",
    )
    tr.add_argument(
        "--note-type-embedding",
        action="store_true",
        help="Add a learned embedding of each note's canonical type (needs a feature preset with "
        "note_type_vocab and --enable-note-numeric-stream).",
    )
    tr.add_argument("--note-numeric-queries", type=int, default=8)
    tr.add_argument("--note-numeric-frequencies", type=int, default=HTR_NUMBER_FREQUENCIES)
    tr.add_argument("--enable-text-adapter", action="store_true")
    tr.add_argument("--text-adapter-bottleneck", type=int, default=192)
    tr.add_argument("--enable-presence-features", action="store_true")
    tr.add_argument("--cross-modal-clock-dim", type=int, choices=(3, 4), default=3)
    tr.add_argument("--freeze-tabular-head", action="store_true")
    tr.add_argument(
        "--freeze-cate-gates",
        action="store_true",
        help="Permanently freeze tabular_head CATE ARD gating & calibration layers during Phase-3b co-adaptation.",
    )
    tr.add_argument(
        "--feature-preset",
        choices=sorted(EXPLICIT_FEATURE_PRESETS),
        default="multimodal_presence_2026-12-09",
    )
    tr.add_argument("--num-km-tau", type=float, default=None)
    tr.add_argument("--lex-tfidf-max-corr", type=float, default=None)
    tr.add_argument("--steps", type=int, default=1500)
    tr.add_argument("--grad-accum-steps", type=int, default=8,
                    help="Total studies per optimizer step across all torchrun ranks.")
    tr.add_argument("--multimodal-prob", type=float, default=0.5)
    tr.add_argument("--multimodal-notes-only-prob", type=float, default=0.0)
    tr.add_argument("--min-context-size", type=int, default=100)
    tr.add_argument("--context-size", type=int, default=5000)
    tr.add_argument("--query-size", type=int, default=64)
    tr.add_argument("--tabular-min-context", type=int, default=80)
    tr.add_argument("--tabular-max-context", type=int, default=4000)
    tr.add_argument("--tabular-query-size", type=int, default=128)
    tr.add_argument("--tabular-min-features", type=int, default=20)
    tr.add_argument("--tabular-max-features", type=int, default=2500)
    tr.add_argument("--temporal-lr", type=float, default=2e-4)
    tr.add_argument("--tabular-lr", type=float, default=3e-5)
    tr.add_argument("--weight-decay", type=float, default=1e-2)
    tr.add_argument("--tabular-weight-decay", type=float, default=1e-4)
    tr.add_argument("--anchor-weight", type=float, default=1e-4)
    tr.add_argument("--aux-z-loss-weight", type=float, default=0.0)
    tr.add_argument("--learned-gate-floor", type=float, default=0.0)
    tr.add_argument("--temporal-warmup-steps", type=int, default=0)
    tr.add_argument(
        "--tabular-freeze-steps",
        type=int,
        default=0,
        help="Hold tabular_head frozen (0%% tabular replay, lr=0) for steps 1..K before Phase-3b co-adaptation.",
    )
    tr.add_argument(
        "--detach-head-on-notes-only",
        action="store_true",
        help="In Phase 3b, freeze tabular_head on notes_only micro-steps so gradients train temporal+adapters without inducing head CATE shrinkage.",
    )
    tr.add_argument("--warmup-steps", type=int, default=30)
    tr.add_argument("--save-every", type=int, default=100)
    tr.add_argument("--eval-every", type=int, default=100)
    tr.add_argument("--eval-studies", type=int, default=32)
    tr.add_argument("--eval-context-size", type=int, default=5000)
    tr.add_argument("--eval-query-size", type=int, default=64)
    tr.add_argument("--tabular-eval-studies", type=int, default=32)
    tr.add_argument("--tabular-eval-context", type=int, default=800)
    tr.add_argument("--tabular-eval-features", type=int, default=500)
    tr.add_argument("--skip-step-zero-eval", action="store_true")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    tr.add_argument("--num-workers", type=int, default=6)
    tr.add_argument("--max-inflight", type=int, default=None)
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--no-resume", action="store_true")
    if train_defaults:
        tr.set_defaults(**train_defaults)

    ev = sub.add_parser("evaluate", help="Evaluate trained MultimodalTabularPFN on held-out studies")
    ev.add_argument("--run-dir", required=True, type=Path)
    ev.add_argument("--backbone-path", default=None, type=Path)
    ev.add_argument("--studies", type=int, default=1000)
    ev.add_argument("--context-size", type=int, default=5000)
    ev.add_argument("--query-size", type=int, default=64)
    ev.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Development seed. Omit to use the tier registry's validation_final seed and "
        "held-out design subset (benchmarks/pfn_tiers.json).",
    )
    ev.add_argument("--design-bank", default=None)
    ev.add_argument("--paraphrase-bank", default=None)
    ev.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    ev.add_argument("--num-workers", type=int, default=6)
    ev.add_argument("--max-inflight", type=int, default=None)
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--use-best", action="store_true", help="Prefer best_checkpoint.pt over checkpoint.pt.")
    ev.add_argument("--use-informative-presence-stream", action="store_true")
    ev.add_argument("--output", default=None, type=Path)
    pred = sub.add_parser("predict", help="Predict effects from a multimodal PFN checkpoint")
    add_ci_arguments(pred)
    pred.add_argument(
        "--ridge-precision", choices=RIDGE_PRECISIONS,
        help=RIDGE_PRECISION_HELP + " Defaults to the checkpoint setting.",
    )
    pred.add_argument(
        "--attention-precision", choices=ATTENTION_PRECISIONS,
        help=ATTENTION_PRECISION_HELP + " Defaults to the checkpoint setting.",
    )
    pred.add_argument("--run-dir", type=Path, required=True)
    pred.add_argument("--context", type=Path, required=True, help="Labeled context Parquet")
    pred.add_argument("--queries", type=Path, required=True, help="Pretreatment query Parquet")
    pred.add_argument("--output", type=Path, required=True, help="New predictions Parquet")
    pred.add_argument("--device", help="Torch device (default CUDA if available, otherwise CPU)")
    pred.add_argument("--backbone-path", type=Path, help="Local TinyOncBERT directory override")
    pred.add_argument("--use-best", action="store_true")
    pred.add_argument("--notes-only", action="store_true", help="Use only the notes modality")
    pred.add_argument("--low-memory", action="store_true",
                      help="Keep embeddings and study states on the host and stream attention")
    pred.add_argument("--batch-size", type=int, help="Study attention patient block for --low-memory (default 128)")
    pred.add_argument("--temporal-batch-size", type=int,
                      help="Optional cap on the checkpoint's temporal batch size. May change predictions.")
    pred.add_argument(
        "--outcome-type",
        default="binary",
        help=(
            "Choose binary, continuous or rmst (requires --horizon-days for the mixed preset). "
            "The survival option and aliases time_to_event, tte and cox request log hazard ratios."
        ),
    )
    pred.add_argument("--treatment-col", default="treatment_indicator")
    pred.add_argument("--outcome-col", default="outcome_indicator")
    pred.add_argument("--horizon-days", type=float, help="Pre-specified RMST horizon in days")
    pred.add_argument("--time-col", default=None, help="Follow-up time column for survival outcomes (default: event_time).")
    pred.add_argument("--event-col", default=None, help="Binary absorbing event status column for survival outcomes (default: event_indicator).")
    pred.add_argument("--tabular-cols", action="append", default=None, help="Pre-structured patient-level tabular column(s) in the Parquet files to fuse with multimodal streams.")
    pred.add_argument("--confounder-cols", action="append", default=None, help="Designated candidate confounder column(s) (comma-separated or repeatable).")
    pred.add_argument("--modifier-cols", action="append", default=None, help="Designated candidate effect-modifier column(s) (comma-separated or repeatable).")
    pred.add_argument("--features-json", type=Path, default=None, help="Optional JSON spec naming confounder and effect-modifier candidates.")
    return parser


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_ARGS_FILE = "train_args.json"


def _requested_preset(argv: list[str]) -> str | None:
    if not argv or argv[0] != "train":
        return None
    name = None
    for i, arg in enumerate(argv):
        if arg == "--preset" and i + 1 < len(argv):
            name = argv[i + 1]
        elif arg.startswith("--preset="):
            name = arg.split("=", 1)[1]
    return name


def parse_train_args(argv: list[str]) -> tuple[argparse.Namespace, str | None]:
    """Parse ``argv``; with ``train --preset NAME`` the preset supplies the defaults.

    Preset paths are taken relative to the repository root. ``train`` without a
    preset needs ``--backbone-path`` and ``--tabular-init-dir`` (or ``--init-from``).
    """

    from .multimodal_pfn_presets import PATH_KEYS, PRESETS, get_preset

    name = _requested_preset(argv)
    defaults = None
    if name in PRESETS:
        defaults = dict(get_preset(name)["train"])
        for key in PATH_KEYS:
            if defaults.get(key) is not None:
                defaults[key] = str(REPO_ROOT / defaults[key])
    parser = _build_parser(defaults)
    args = parser.parse_args(argv)
    if args.cmd == "predict":
        for flag in ("batch_size", "temporal_batch_size"):
            size = getattr(args, flag)
            if size is not None and (size < 1 or not args.low_memory):
                parser.error(f"--{flag.replace('_', '-')} must be positive and requires --low-memory")
    if args.cmd == "train" and (
        (args.tabular_init_dir is None and args.init_from is None) or args.backbone_path is None
    ):
        parser.error("train needs --backbone-path and --tabular-init-dir or --init-from (or --preset)")
    return args, (name if args.cmd == "train" else None)


def _train_settings(args: argparse.Namespace) -> dict:
    from .multimodal_pfn_presets import MACHINE_KEYS

    return {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in sorted(vars(args).items())
        if k not in MACHINE_KEYS and k != "cmd"
    }


def _code_provenance() -> dict:
    """SHA-256 of the Stage-3 training sources and, when available, the git state."""

    import hashlib
    import subprocess

    files = sorted(
        [*(REPO_ROOT / "oci" / "longitudinal").glob("*.py"), *(REPO_ROOT / "oci" / "tabular_pfn").glob("*.py")]
        + [REPO_ROOT / "oci" / "evaluation" / f"{m}.py" for m in ("sealed_fm_methods", "heldout_data", "cate_metrics", "tiers")]
        + [*(REPO_ROOT / "causal_programs").glob("*.py")]
        + [REPO_ROOT / "synthetic_data" / f"{m}.py" for m in ("longitudinal", "longitudinal_history")]
        + [REPO_ROOT / "synthetic_data" / "rich_records" / f"{m}.py"
           for m in ("contract", "documented", "vocab")]
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(REPO_ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    out = {"sources_sha256": digest.hexdigest()}
    try:
        def git(*cmd):
            return subprocess.run(
                ["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()

        out["git_commit"] = git("rev-parse", "HEAD")
        out["git_sources_dirty"] = bool(git("status", "--porcelain", "--", *(str(f.relative_to(REPO_ROOT)) for f in files)))
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


#: ``train`` arguments added after runs were first recorded, with the values those runs used.
_ADDED_TRAIN_ARG_DEFAULTS = {"prior_library": None, "stream_b_library_prob": 0.0, "stream_b_tabular_prob": 0.0,
                             "init_from": None, "init_from_head": "source", "note_chunk_pooling": False,
                             "note_type_embedding": False, "v23_note_day_shift": False, "rich_cache_dir": None,
                             "rich_prob": 0.0, "rich_train_split": "train", "rich_eval_split": "monitor",
                             "rich_eval_studies": 32, "rich_eval_context": 800, "rich_min_context": 120,
                             "rich_max_context": 4000, "rich_query_size": 128, "rich_notes_only_prob": 0.40,
                             "rich_longitudinal_prob": 0.40, "rich_longitudinal_documented_prob": 0.0,
                             "rich_within_cohort_prob": 0.65,
                             "rich_note_presence_prob": 0.35, "rich_capture_prob": 0.0, "host_note_stream": False,
                             "encoder_grad_patients": None, "simulated_max_context": None,
                             "eval_large_context_size": 0, "eval_large_studies": 0}


def _input_hashes(args: argparse.Namespace) -> dict:
    """SHA-256 of the prior library and of the ``--init-from`` checkpoint (when given)."""

    out = {}
    if args.prior_library is not None:
        out["prior_library_sha256"] = _file_sha256(_resolve_prior_library(args.prior_library))
    if args.init_from is not None:
        out["init_from_sha256"] = _file_sha256(_resolve_stage3_checkpoint(args.init_from))
    return out


_TRAIN_OUTPUTS = ("checkpoint.pt", "best_checkpoint.pt", "metrics.jsonl")


def _archive_previous_outputs(run_dir: Path) -> None:
    """Keep fresh metrics and checkpoint selection separate from an older run."""
    import shutil
    import tempfile

    outputs = [run_dir / name for name in _TRAIN_OUTPUTS if (run_dir / name).is_file()]
    if not outputs:
        return
    parent = run_dir / "previous_runs"
    parent.mkdir(exist_ok=True)
    archive = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=parent))
    # Banks can also be inputs to the new run. Leave the originals available.
    for name in (TRAIN_ARGS_FILE, DESIGN_BANK_FILENAME, PARAPHRASE_BANK_FILENAME):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, archive / name)
    for path in outputs:
        if path.is_symlink():
            # Moving a relative link changes its target. Save the actual
            # bytes and leave the caller's source checkpoint untouched.
            shutil.copy2(path, archive / path.name)
            path.unlink()
        else:
            path.rename(archive / path.name)
    print(f"[multimodal_pfn] Saved previous run in {archive}", file=sys.stderr, flush=True)


def _record_effective_prior(
    run_dir: Path, prior: PriorConfig, eval_context_size: int, *,
    library_sha: str | None = None, resumed: bool = True, cli_record: dict | None = None,
) -> None:
    """Bind the resolved initialization or resume prior to the monitor metadata."""
    path = run_dir / TRAIN_ARGS_FILE
    if resumed and path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
    else:
        record = dict(cli_record) if cli_record is not None else {"run": {"eval_context_size": eval_context_size}}
    effective = json.loads(json.dumps(asdict(prior), allow_nan=False))
    if "prior" in record:
        # The checkpoint settings already verify the library bytes. A resume
        # may mount the same file elsewhere. Keep the original path for provenance.
        saved = dict(record["prior"])
        saved_path = saved.pop("library_path", None)
        current_path = effective.pop("library_path", None)
        same_library = (
            library_sha == record.get("effective_prior_library_sha256")
            and (library_sha is not None or saved_path == current_path)
        )
        if saved != effective or not same_library:
            raise ValueError(f"{path} disagrees with the effective training prior")
        return
    record["prior"] = effective
    if library_sha is not None:
        record["effective_prior_library_sha256"] = library_sha
    else:
        record.pop("effective_prior_library_sha256", None)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _record_or_check_train_args(args: argparse.Namespace, preset: str | None, *, world_size: int = 1) -> dict | None:
    """Prepare fresh CLI metadata or verify an existing run on resume.

    A run started from a preset resumes only with that preset and the same
    training settings (machine settings may change). Any run resumes only with
    the prior library file it recorded (same SHA-256).
    """

    from .multimodal_pfn_presets import get_preset, preset_sha256

    path = args.run_dir / TRAIN_ARGS_FILE
    resuming = (not args.no_resume) and (args.run_dir / "checkpoint.pt").is_file()
    settings = _train_settings(args)
    if resuming:
        saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if saved.get("preset") != preset and (saved or preset is not None):
            raise SystemExit(f"{path} records preset {saved.get('preset')!r}; resume was given {preset!r}")
        saved_args = saved.get("args", {})

        def _saved(key):
            return saved_args.get(key, _ADDED_TRAIN_ARG_DEFAULTS.get(key))

        if preset is not None:
            changed = {k: (_saved(k), v) for k, v in settings.items() if _saved(k) != v}
            if changed:
                raise SystemExit(f"resume settings differ from {path} (saved, given): {changed}")
        saved_sha = saved.get("prior_library_sha256")
        given_sha = (
            _file_sha256(_resolve_prior_library(args.prior_library)) if args.prior_library is not None else None
        )
        if saved and saved_sha != given_sha:
            raise SystemExit(
                f"{path} records prior library SHA-256 {saved_sha}; resume was given {given_sha} "
                f"({args.prior_library})"
            )
        return
    record = {
        "preset": preset,
        "args": settings,
        **_input_hashes(args),
        "machine": {"device": args.device, "num_workers": args.num_workers, "max_inflight": args.max_inflight,
                    "world_size": world_size},
        "code": _code_provenance(),
    }
    if preset is not None:
        base = _train_settings(parse_train_args(["train", "--run-dir", str(args.run_dir), "--preset", preset])[0])
        record["preset_sha256"] = preset_sha256(get_preset(preset))
        record["differences_from_preset"] = {
            k: {"preset": base[k], "used": v} for k, v in settings.items() if base[k] != v
        }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # Keep an existing record with its outputs until initialization succeeds.
    # The trainer writes the complete fresh record with its resolved prior.
    if not any((args.run_dir / name).is_file() for name in _TRAIN_OUTPUTS):
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def model_config_from_args(args: argparse.Namespace) -> MultimodalPFNConfig:
    """The ``MultimodalPFNConfig`` that ``train`` builds from its parsed arguments."""

    return MultimodalPFNConfig(
        learned_temporal_dim=args.learned_temporal_dim,
        event_width=args.event_width,
        event_layers=args.event_layers,
        event_heads=args.event_heads,
        temporal_chunk_size=args.temporal_chunk_size,
        always_screen_learned_cols=(not args.no_always_screen_learned)
        and (not args.screen_learned_during_warmup_only),
        enable_note_numeric_stream=bool(args.enable_note_numeric_stream),
        note_numeric_queries=args.note_numeric_queries,
        note_numeric_frequencies=args.note_numeric_frequencies,
        enable_text_adapter=bool(args.enable_text_adapter),
        text_adapter_bottleneck=args.text_adapter_bottleneck,
        enable_presence_features=bool(args.enable_presence_features),
        cross_modal_clock_dim=int(args.cross_modal_clock_dim),
        freeze_tabular_head=bool(args.freeze_tabular_head),
        freeze_cate_gates=bool(args.freeze_cate_gates),
        note_chunk_pooling=bool(args.note_chunk_pooling),
        note_type_embedding=bool(args.note_type_embedding),
    )


def main(argv: list[str] | None = None) -> None:
    args, preset = parse_train_args(list(sys.argv[1:] if argv is None else argv))
    if args.cmd == "train":
        with training_session(args.device) as group:
            return _dispatch(args, preset, group)
    return _dispatch(args, preset, SINGLE_PROCESS)


def _dispatch(args: argparse.Namespace, preset: str | None, group: TrainingGroup) -> None:
    if args.cmd == "predict":
        from .multimodal_predict import predict_multimodal

        count = predict_multimodal(
            args.run_dir, args.context, args.queries, args.output, device=args.device,
            backbone_path=args.backbone_path, use_best=args.use_best, notes_only=args.notes_only,
            inference_batch_size=(args.batch_size or 128) if args.low_memory else None,
            temporal_batch_size=args.temporal_batch_size,
            ridge_precision=args.ridge_precision,
            attention_precision=args.attention_precision,
            outcome_type=args.outcome_type,
            treatment_col=args.treatment_col,
            outcome_col=args.outcome_col,
            time_col=args.time_col,
            event_col=args.event_col,
            horizon_days=args.horizon_days,
            tabular_cols=args.tabular_cols,
            confounder_cols=args.confounder_cols,
            modifier_cols=args.modifier_cols,
            features_json=args.features_json,
            ci=ci_from_args(args),
        )
        print(f"Wrote predictions for {count} patients to {args.output}")
        return
    if args.cmd == "train":
        cli_record = None
        if group.primary:
            cli_record = _record_or_check_train_args(args, preset, world_size=group.size)
        model_cfg = model_config_from_args(args)
        feat_cfg = EXPLICIT_FEATURE_PRESETS[args.feature_preset]
        if args.num_km_tau is not None:
            feat_cfg = replace(feat_cfg, num_km_tau=float(args.num_km_tau))
        if args.lex_tfidf_max_corr is not None:
            feat_cfg = replace(feat_cfg, lex_tfidf_max_corr=float(args.lex_tfidf_max_corr))
        summary = train_multimodal_pfn(
            group=group,
            _cli_record=cli_record,
            run_dir=args.run_dir,
            tabular_init_dir=args.tabular_init_dir,
            backbone_path=args.backbone_path,
            structured_init_dir=args.structured_init_dir,
            design_bank_path=args.design_bank,
            paraphrase_bank_path=args.paraphrase_bank,
            v23_cache_dir=args.v23_cache_dir,
            v23_prob=args.v23_prob,
            v23_train_split=args.v23_train_split,
            v23_eval_split=args.v23_eval_split,
            v23_eval_studies=args.v23_eval_studies,
            v23_eval_context=args.v23_eval_context,
            v23_min_context=args.v23_min_context,
            v23_max_context=args.v23_max_context,
            v23_query_size=args.v23_query_size,
            v23_notes_only_prob=args.v23_notes_only_prob,
            v23_within_cancer_prob=args.v23_within_cancer_prob,
            v23_numeric_factor_boost=args.v23_numeric_factor_boost,
            v23_unmeasured_conf_sign=args.v23_unmeasured_conf_sign,
            v23_include_note_cadence=bool(args.v23_include_note_cadence),
            v23_note_presence_prob=float(args.v23_note_presence_prob),
            tabular_init_checkpoint=args.tabular_init_checkpoint,
            use_informative_presence_stream=bool(args.use_informative_presence_stream),
            select_best_checkpoint=bool(args.select_best_checkpoint),
            model_cfg=model_cfg,
            feature_cfg=feat_cfg,
            steps=args.steps,
            grad_accum_steps=args.grad_accum_steps,
            multimodal_prob=args.multimodal_prob,
            multimodal_notes_only_prob=args.multimodal_notes_only_prob,
            min_context_size=args.min_context_size,
            context_size=args.context_size,
            query_size=args.query_size,
            tabular_min_context=args.tabular_min_context,
            tabular_max_context=args.tabular_max_context,
            tabular_query_size=args.tabular_query_size,
            tabular_min_features=args.tabular_min_features,
            tabular_max_features=args.tabular_max_features,
            temporal_lr=args.temporal_lr,
            tabular_lr=args.tabular_lr,
            weight_decay=args.weight_decay,
            tabular_weight_decay=args.tabular_weight_decay,
            anchor_weight=args.anchor_weight,
            aux_z_loss_weight=args.aux_z_loss_weight,
            learned_gate_floor=args.learned_gate_floor,
            temporal_warmup_steps=args.temporal_warmup_steps,
            screen_learned_during_warmup_only=bool(args.screen_learned_during_warmup_only),
            tabular_freeze_steps=args.tabular_freeze_steps,
            detach_head_on_notes_only=bool(args.detach_head_on_notes_only),
            warmup_steps=args.warmup_steps,
            save_every=args.save_every,
            eval_every=args.eval_every,
            eval_studies=args.eval_studies,
            eval_context_size=args.eval_context_size,
            eval_query_size=args.eval_query_size,
            tabular_eval_studies=args.tabular_eval_studies,
            tabular_eval_context=args.tabular_eval_context,
            tabular_eval_features=args.tabular_eval_features,
            eval_step_zero=not args.skip_step_zero_eval,
            seed=args.seed,
            precision=args.precision,
            num_workers=args.num_workers,
            max_inflight=args.max_inflight,
            device=args.device,
            resume=not args.no_resume,
            prior_library=args.prior_library,
            stream_b_library_prob=float(args.stream_b_library_prob),
            stream_b_tabular_prob=float(args.stream_b_tabular_prob),
            init_from=args.init_from,
            init_from_head=args.init_from_head,
            rich_cache_dir=args.rich_cache_dir,
            rich_prob=float(args.rich_prob),
            rich_train_split=args.rich_train_split,
            rich_eval_split=args.rich_eval_split,
            rich_eval_studies=args.rich_eval_studies,
            rich_eval_context=args.rich_eval_context,
            rich_min_context=args.rich_min_context,
            rich_max_context=args.rich_max_context,
            rich_query_size=args.rich_query_size,
            rich_notes_only_prob=float(args.rich_notes_only_prob),
            rich_longitudinal_prob=float(args.rich_longitudinal_prob),
            rich_longitudinal_documented_prob=float(args.rich_longitudinal_documented_prob),
            rich_within_cohort_prob=float(args.rich_within_cohort_prob),
            rich_note_presence_prob=float(args.rich_note_presence_prob),
            rich_capture_prob=float(args.rich_capture_prob),
            v23_note_day_shift=bool(args.v23_note_day_shift),
            host_note_stream=bool(args.host_note_stream),
            encoder_grad_patients=args.encoder_grad_patients,
            simulated_max_context=args.simulated_max_context,
            eval_large_context_size=int(args.eval_large_context_size),
            eval_large_studies=int(args.eval_large_studies),
        )
        group.log(json.dumps(summary, indent=2))
    elif args.cmd == "evaluate":
        model, saved = load_multimodal_pfn_run(
            args.run_dir,
            device=args.device,
            prefer_best=bool(args.use_best),
            backbone_override=args.backbone_path,
        )
        bank = (
            load_bank(args.design_bank)
            if args.design_bank
            else load_run_design_bank(args.run_dir, saved)
        )
        pbank_path = (
            Path(args.paraphrase_bank)
            if args.paraphrase_bank
            else load_run_paraphrase_bank_path(args.run_dir, saved)
        )
        saved_prior = None
        if isinstance(saved.get("prior"), dict):
            valid_prior_fields = {f.name for f in fields(PriorConfig)}
            saved_prior = PriorConfig(**{k: v for k, v in saved["prior"].items() if k in valid_prior_fields})
        saved_settings = saved.get("settings") if isinstance(saved.get("settings"), dict) else {}
        saved_tab_prob = float(saved_settings.get("stream_b_tabular_prob", 0.0) or 0.0)
        if saved_settings.get("prior_library"):
            saved_prior = replace(saved_prior or PriorConfig(), library_path=saved_settings["prior_library"])
        res = evaluate_multimodal_pfn(
            model,
            seed=42 if args.seed is None else args.seed,
            purpose="validation_final" if args.seed is None else None,
            studies=args.studies,
            context_size=args.context_size,
            query_size=args.query_size,
            bank=bank,
            precision=args.precision,
            num_workers=args.num_workers,
            max_inflight=args.max_inflight,
            paraphrase_bank_path=pbank_path,
            use_informative_presence_stream=bool(args.use_informative_presence_stream),
            prior=saved_prior,
            stream_b_tabular_prob=saved_tab_prob,
        )
        res["checkpoint_step"] = int(saved.get("step", -1))
        text = json.dumps(res, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
