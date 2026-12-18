"""Sealed-evaluator adapters for ``SparseTabularCausalPFN``, ``MultimodalTabularPFN``, and
``ExplicitMultimodalFeaturizer``.

Method and featurizer factories for methods files (``{"kind": "python", "factory": ...}``):

``oci.evaluation.sealed_fm_methods:sparse_tabular_causal_pfn``
    ``SparseTabularCausalPFN`` zero-shot on explicit multimodal features (default
    preset ``multimodal_presence_2026-12-09``: 220-d structured summary + 64-d
    within-modality & cross-modal informative-presence features + 256-d SentKM +
    128-d NumKM + 192-d deduplicated TF-IDF + always-on 26-d note timeline & cadence).
    Works seamlessly across ``notes_only``, ``longitudinal``, ``longitudinal_no_pros``,
    and ``pros_only`` cohorts.

``oci.evaluation.sealed_fm_methods:explicit_multimodal`` (a featurizer)
    The same explicit multimodal matrices for the classical baselines (a ``baselines``
    entry's ``featurizer``), so baselines see the exact same feature representation as
    ``SparseTabularCausalPFN``.

``oci.evaluation.sealed_fm_methods:multimodal_tabular_pfn``
    A Stage-3 ``MultimodalTabularPFN`` model (``oci/longitudinal/multimodal_pfn.py``):
    the checkpoint's explicit features plus the learned temporal columns from
    ``StructuredTemporalEncoder``, through the hybrid head (default ``checkpoint="final"``,
    no checkpoint selection).

Every fitted feature (sentence and number concepts, TF-IDF vocabulary, scaling) uses
the cohort's context rows only. TinyOncBERT encodings are computed one patient at a time
and cached per corpus so a cohort's features never depend on evaluation order or resuming.

A feature preset with ``min_chunk_retention > 0`` (``multimodal_presence_chunks64_rich_2026-12-11``,
the prior rounds' explicit features and their Stage-3 recipe) counts each patient's kept and
total note units under its ``max_sentences`` cap, fails closed (``ValueError``) when a
cohort's retention is below the floor (``note_numbers.check_chunk_retention``), and keeps the
cohort's retention summary for :func:`cohort_report`, which the sealed evaluator writes beside
the cohort's predictions. ``MultimodalTabularPFN`` always featurizes with its checkpoint's
own training feature configuration.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import CohortInputs
from oci.evaluation.pfn_inference import pfn_cohort_prediction, tabular_pfn_predictor
from oci.longitudinal.rich_cache_io import BACKBONE_FILES as BACKBONE_FILES, backbone_sha256 as _encoder_digest
from oci.evaluation.sealed_featurizers import to_python

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_PRESET = "multimodal_presence_2026-12-09"
DEFAULT_BACKBONE = "artifacts/tinyoncbert_6l_384d"
MODALITIES = ("notes", "labs", "encounters", "vitals", "pros")


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def backbone_sha256(path: str | Path) -> str:
    """One digest over the encoder's configuration, weights, and tokenizer files."""

    return _encoder_digest(_resolve(path))


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def enable_determinism() -> dict[str, Any]:
    """Deterministic CUDA kernels for this process (index_add_, cuBLAS); returns the settings."""

    import os

    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    return {"deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


def cohort_rows(inputs: CohortInputs) -> list[dict[str, Any]]:
    """Context then query rows as plain dicts with every modality as a list."""

    rows = []
    for record in inputs.patients.to_dict("records"):
        row = {"patient_id": str(record["patient_id"])}
        for modality in MODALITIES:
            value = record.get(modality)
            row[modality] = [] if value is None else to_python(value)
        rows.append(row)
    return rows


def is_notes_only(inputs: CohortInputs) -> bool:
    return inputs.spec.generator == "notes_only"


# ---------------------------------------------------------------------------
# Per-patient encodings and their merge


def _cat(parts: list):
    import torch

    if any(p is None for p in parts):
        if all(p is None for p in parts):
            return None
        raise ValueError("per-patient encodings disagree on which pieces they hold")
    return torch.cat(parts, dim=0)


def _merge_tables(batches, field: str, *, sort: bool):
    """Copy the first occurrence of each key, without creating one tensor per row."""
    import torch

    keys = dict.fromkeys(key for batch in batches for key in getattr(batch, field))
    ordered = tuple(sorted(keys) if sort else keys)
    del keys
    index = {key: i for i, key in enumerate(ordered)}
    ref = batches[0].unique_embs
    table = ref.new_empty((len(ordered), ref.shape[1]))
    seen = bytearray(len(ordered))
    maps = []
    for batch in batches:
        names = getattr(batch, field)
        if len(names) != len(batch.unique_embs):
            raise ValueError(f"cannot merge embeddings without {field}")
        local = [index[key] for key in names]
        mapping = torch.tensor(local, device=ref.device, dtype=torch.long)
        maps.append(mapping)
        new = []
        for i, j in enumerate(local):
            if not seen[j]:
                seen[j] = 1
                new.append(i)
        if new:
            rows = torch.tensor(new, device=ref.device, dtype=torch.long)
            table.index_copy_(0, mapping[rows], batch.unique_embs[rows])
    return table, ordered, maps


def merge_sentence_batches(batches: list):
    """Merge one-patient ``SentenceBatch`` objects in order (sentences deduplicated, sorted by text)."""

    import torch

    from oci.longitudinal.model import SentenceBatch

    if any(b is None for b in batches):
        if all(b is None for b in batches):
            return None
        raise ValueError("per-patient encodings disagree on sentence batches")
    ref = batches[0].unique_embs
    table, texts, maps = _merge_tables(batches, "unique_texts", sort=True)
    flat, pids = [], []
    for p, b in enumerate(batches):
        if len(b.flat_idx):
            flat.append(maps[p][b.flat_idx])
            pids.append(torch.full_like(b.flat_idx, p))
    empty = torch.empty((0,), device=ref.device, dtype=torch.long)
    return SentenceBatch(
        unique_embs=table,
        flat_idx=torch.cat(flat) if flat else empty,
        patient_ids=torch.cat(pids) if pids else empty,
        num_patients=len(batches),
        unique_texts=texts,
    )


def merge_number_batches(batches: list):
    """Merge one-patient ``NumberMentionBatch`` objects (templates in stable lexical order)."""

    import torch

    from oci.longitudinal.note_numbers import NumberMentionBatch

    if any(b is None for b in batches):
        if all(b is None for b in batches):
            return None
        raise ValueError("per-patient encodings disagree on number batches")
    ref = batches[0].unique_embs
    table, keys, maps = _merge_tables(batches, "unique_templates", sort=True)
    parts: dict[str, list] = {k: [] for k in ("flat", "values", "pids", "pos", "nidx")}
    for p, b in enumerate(batches):
        if len(b.flat_emb_idx):
            parts["flat"].append(maps[p][b.flat_emb_idx])
            parts["values"].append(b.values)
            parts["pids"].append(torch.full_like(b.flat_emb_idx, p))
            parts["pos"].append(b.note_pos)
            parts["nidx"].append(b.note_idx)

    def cat(name, dtype):
        return torch.cat(parts[name]) if parts[name] else torch.empty((0,), device=ref.device, dtype=dtype)

    return NumberMentionBatch(
        unique_embs=table,
        flat_emb_idx=cat("flat", torch.long),
        values=cat("values", torch.float32),
        patient_ids=cat("pids", torch.long),
        note_pos=cat("pos", torch.float32),
        note_idx=cat("nidx", torch.long),
        num_patients=len(batches),
        unique_templates=tuple(keys),
    )


def concat_note_streams(streams: list):
    """Concatenate per-patient ``NoteNumericStreamData`` in order."""

    import torch

    from oci.longitudinal.note_numbers import NoteNumericStreamData

    if any(s is None for s in streams):
        if all(s is None for s in streams):
            return None
        raise ValueError("per-patient encodings disagree on note streams")
    offsets, total = [], 0
    for s in streams:
        offsets.append(total)
        total += sum(s.note_lengths)
    for name in ("chunk_embs", "chunk_note_idx", "note_type_ids"):
        held = [getattr(s, name) is not None for s in streams]
        if any(held) and not all(held):
            raise ValueError(f"per-patient encodings disagree on the note stream's {name}")
    chunks = streams[0].chunk_embs is not None and streams[0].chunk_note_idx is not None
    return NoteNumericStreamData(
        note_embs=torch.cat([s.note_embs for s in streams]),
        note_times=torch.cat([s.note_times for s in streams]),
        note_days=[d for s in streams for d in s.note_days],
        note_lengths=[n for s in streams for n in s.note_lengths],
        mention_ctx=torch.cat([s.mention_ctx for s in streams]),
        mention_vals=torch.cat([s.mention_vals for s in streams]),
        mention_note_idx=torch.cat(
            [s.mention_note_idx.to("cpu", dtype=torch.long) + off for s, off in zip(streams, offsets)]
        ),
        chunk_embs=torch.cat([s.chunk_embs for s in streams]) if chunks else None,
        chunk_note_idx=(
            torch.cat([s.chunk_note_idx.to("cpu", dtype=torch.long) + off for s, off in zip(streams, offsets)])
            if chunks
            else None
        ),
        note_type_ids=(
            torch.cat([s.note_type_ids.to("cpu", dtype=torch.long) for s in streams])
            if streams[0].note_type_ids is not None
            else None
        ),
    )


def precomputed_to(pre, device, *, keep_note_stream: bool = False, host_embeddings: bool = False):
    """``PrecomputedCohortFeatures`` on ``device`` where the encoder puts them: every feature
    tensor and every tensor of the sentence and number batches, the note stream by
    ``NoteNumericStreamData.to`` (its index tensors on the CPU), and the unit counts on the CPU
    as always. With ``keep_note_stream`` the note stream stays where it is. With
    ``host_embeddings`` the two large embedding tables stay in RAM. Their indices and
    the fitted centroids live on the compute device and projections gather in blocks."""

    import dataclasses

    import torch

    dev = torch.device(device)

    def move(value):
        return value.to(dev) if isinstance(value, torch.Tensor) else value

    def move_batch(batch):
        if batch is None:
            return None
        return dataclasses.replace(batch, **{
            f.name: move(getattr(batch, f.name)) for f in dataclasses.fields(batch)
            if not (host_embeddings and f.name == "unique_embs")
        })

    out = {}
    for f in dataclasses.fields(pre):
        value = getattr(pre, f.name)
        if f.name == "unit_counts":
            out[f.name] = value
        elif f.name == "note_stream":
            out[f.name] = value if (value is None or keep_note_stream) else value.to(dev)
        elif f.name in ("sb_all", "sb_latest", "nb"):
            out[f.name] = move_batch(value)
        else:
            out[f.name] = move(value)
    return dataclasses.replace(pre, **out)


def merge_precomputed(parts: list, *, include_note_stream: bool = True):
    """One cohort's ``PrecomputedCohortFeatures`` from per-patient ones, in row order."""

    from oci.longitudinal.multimodal_pfn import PrecomputedCohortFeatures

    ngrams = [p.note_ngrams for p in parts]
    if any(n is None for n in ngrams) and not all(n is None for n in ngrams):
        raise ValueError("per-patient encodings disagree on note n-grams")
    return PrecomputedCohortFeatures(
        x_struct=_cat([p.x_struct for p in parts]),
        x_nadir_peak=_cat([p.x_nadir_peak for p in parts]),
        code_raw=_cat([p.code_raw for p in parts]),
        lex_raw=_cat([p.lex_raw for p in parts]),
        sb_all=merge_sentence_batches([p.sb_all for p in parts]),
        sb_latest=merge_sentence_batches([p.sb_latest for p in parts]),
        nb=merge_number_batches([p.nb for p in parts]),
        note_stream=concat_note_streams([p.note_stream for p in parts]) if include_note_stream else None,
        x_note_meta=_cat([p.x_note_meta for p in parts]),
        note_ngrams=None if ngrams[0] is None else [g for n in ngrams for g in n],
        x_presence=_cat([p.x_presence for p in parts]),
        unit_counts=_cat([p.unit_counts for p in parts]),
    )


class PatientEncodingCache:
    """Per-patient raw features for one corpus at a time (cleared when the corpus changes).

    The backbone encodes each patient on ``device``; the cache holds the encodings in host
    memory, merges a cohort's there, and returns the cohort's features on ``device`` except its
    note stream, which stays on the host for the temporal encoder to move one block of patients
    at a time. Large embedding tables also stay on the host for blockwise projection.
    The representation stays fp32. Ranking a large sentence pool on CPU may round
    near-tied distances differently from GPU ranking.
    """

    def __init__(self, backbone, tokenizer, device: str, cfg, *, need_note_stream: bool):
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.need_note_stream = need_note_stream
        self.corpus: str | None = None
        self.cache: dict[str, Any] = {}
        self.retain_patients = True

    def encode_patient(self, row: dict[str, Any]):
        from oci.longitudinal.multimodal_pfn import (
            feature_cfg_encode_kwargs,
            precompute_cohort_raw_features,
        )

        cfg = self.cfg
        pre = precompute_cohort_raw_features(
            [row],
            self.device,
            backbone=self.backbone,
            tokenizer=self.tokenizer,
            need_nadir_peak=cfg.include_nadir_peak,
            need_icd=cfg.icd_svd_dim > 0,
            need_lex=cfg.lex_svd_dim > 0,
            need_tfidf=cfg.lex_tfidf_dim > 0,
            need_sent=cfg.sent_km_k > 0,
            need_latest_sent=cfg.sent_km_k > 0 and cfg.include_latest_sent_km,
            need_num=cfg.num_km_k > 0,
            need_note_stream=self.need_note_stream,
            need_note_meta=True,
            need_note_cadence=cfg.include_presence_features,
            need_presence=cfg.include_presence_features,
            note_day_from_index=cfg.note_timeline_day_from_index,
            balanced_sentences=cfg.use_balanced_sentences,
            max_sentences=cfg.max_sentences,
            sent_batch_size=cfg.sent_batch_size,
            sent_max_length=cfg.sent_max_length,
            note_chunk_tokens=cfg.note_chunk_tokens,
            **feature_cfg_encode_kwargs(cfg),
        )
        return precomputed_to(pre, "cpu")

    def cohort(self, inputs: CohortInputs, rows: list[dict[str, Any]], *, host_embeddings: bool = False,
               cached_only: bool = False):
        if inputs.spec.corpus_key != self.corpus:
            self.corpus, self.cache = inputs.spec.corpus_key, {}
        parts = []
        for row in rows:
            pid = row["patient_id"]
            if pid not in self.cache:
                if cached_only:
                    raise ValueError("Unrecognized patient in the resampled cohort")
                self.cache[pid] = self.encode_patient(row)
            parts.append(self.cache[pid])
        from oci.longitudinal.model import MAXSIM_BLOCK

        merged = merge_precomputed(parts, include_note_stream=not cached_only)
        # Protect standard sealed runs too, including explicit-feature baselines.
        # Keep small tables resident for the ordinary fast path.
        host_embeddings = host_embeddings or any(
            batch is not None and len(batch.unique_embs) > MAXSIM_BLOCK
            for batch in (merged.sb_all, merged.sb_latest, merged.nb)
        )
        if not self.retain_patients:
            # Single-cohort prediction needs only the merged tensors from here on.
            self.cache.clear()
            parts.clear()
        return precomputed_to(merged, self.device, keep_note_stream=True, host_embeddings=host_embeddings)


def cohort_feature_report(pre, cfg) -> dict[str, Any] | None:
    """A cohort's note-unit retention (``note_numbers.chunk_retention_summary`` of its context and
    query patients) under ``cfg``, or ``None`` when the configuration keeps no unit counts."""

    if pre.unit_counts is None:
        return None
    from oci.longitudinal.note_numbers import chunk_retention_summary

    return {
        "max_sentences": int(cfg.max_sentences),
        "min_chunk_retention": float(cfg.min_chunk_retention),
        "unit_retention": chunk_retention_summary(pre.unit_counts),
    }


def _numpy(tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy().astype(np.float32)


def _prediction(predict, X_ctx, X_q, inputs: CohortInputs, method: str, crossfit_folds: int, *,
                M_ctx: np.ndarray | None = None, M_q: np.ndarray | None = None) -> CohortPrediction:
    """One cohort's PFN prediction with cross-fitted inference; ``M_ctx``/``M_q`` are the
    missingness masks of ``X_ctx``/``X_q`` (passed to the model and its cross-fitting)."""

    spec = inputs.spec
    event_ctx = (
        None
        if inputs.event_ctx is None
        else np.asarray(inputs.event_ctx, dtype=np.float32)
    )
    prediction, _ = pfn_cohort_prediction(
        predict,
        X_ctx,
        np.asarray(inputs.t_ctx, dtype=np.float32),
        np.asarray(inputs.y_ctx, dtype=np.float64),
        X_q,
        cohort_id=spec.cohort_id,
        method=method,
        M_ctx=M_ctx,
        M_q=M_q,
        outcome_type=inputs.outcome_type,
        event_ctx=event_ctx,
        horizon_days=getattr(spec, "horizon_days", None),
        corpus_id=spec.cluster_key,
        dgp_id=spec.dgp_key,
        crossfit_folds=crossfit_folds,
        seed=spec.seed(),
    )
    return prediction


def _extract_extra_tabular(
    inputs: CohortInputs,
    *,
    small_p_fixes: bool = False,
    bootstrap_rows: np.ndarray | None = None,
    reference_levels: dict[str, str] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, list[str], list[str]]:
    """Preprocess user-provided patient-level tabular covariates strictly on context rows."""
    tab_cols = list(inputs.tabular_cols)
    if not tab_cols:
        return None, None, None, None, [], []
    from oci.tabular_pfn.preprocessing import TabularPreprocessor

    pre = TabularPreprocessor(
        keep_presence_only_columns=bool(small_p_fixes),
        drop_reference_level=bool(small_p_fixes),
        bootstrap_rows=bootstrap_rows,
        reference_levels={} if reference_levels is None else reference_levels,
    )
    pre.fit(inputs.context, tab_cols, allow_empty=True)
    if not pre.feature_names:
        return None, None, None, None, [], []
    X_tab_ctx, M_tab_ctx = pre.transform(inputs.context)
    X_tab_q, M_tab_q = pre.transform(inputs.query)
    return X_tab_ctx, X_tab_q, M_tab_ctx, M_tab_q, list(pre.feature_names), list(pre.source_columns)


def _resolve_inputs_role_hints(
    inputs: CohortInputs,
    feature_names: list[str],
    source_columns: list[str],
) -> np.ndarray | None:
    spec = inputs.role_hint_spec
    if spec is None or spec.is_empty:
        return None
    from oci.tabular_pfn.outcomes import build_role_hints_array

    return build_role_hints_array(feature_names, spec, source_columns=source_columns, strict=False)


# ---------------------------------------------------------------------------
# Methods


def load_tabular_pfn(run_dir: str | Path, checkpoint: str, device: str):
    """``(model, saved, path)`` for a ``SparseTabularCausalPFN`` run's final or best checkpoint, in eval mode."""

    import torch

    from oci.tabular_pfn.model import SparseTabularCausalPFN

    if checkpoint not in ("final", "best"):
        raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
    path = _resolve(run_dir) / ("checkpoint.pt" if checkpoint == "final" else "best_checkpoint.pt")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = SparseTabularCausalPFN.from_checkpoint(saved, device)
    model.eval()
    return model, saved, path


def repo_relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


class ExplicitMultimodalFeaturizer:
    """Deterministic explicit multimodal feature matrices for ``SparseTabularCausalPFN`` and baselines.

    Methods-file entry: ``{"kind": "python", "factory":
    "oci.evaluation.sealed_fm_methods:explicit_multimodal", "kwargs": {...}}``.
    """

    def __init__(self, *, backbone: str = DEFAULT_BACKBONE, feature_preset: str = DEFAULT_FEATURE_PRESET,
                 device: str | None = None, deterministic: bool = True):
        from oci.longitudinal.multimodal_pfn import EXPLICIT_FEATURE_PRESETS, _load_frozen_backbone

        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.feature_preset = feature_preset
        self.cfg = EXPLICIT_FEATURE_PRESETS[feature_preset]
        self.backbone_path = _resolve(backbone)
        bert, tokenizer = _load_frozen_backbone(self.backbone_path, self.device)
        self.encodings = PatientEncodingCache(bert, tokenizer, self.device, self.cfg, need_note_stream=False)
        self.backbone_sha256 = backbone_sha256(self.backbone_path)
        self.reports: dict[str, dict[str, Any]] = {}

    def identity(self) -> dict[str, Any]:
        return {
            "kind": "explicit_multimodal_v2",
            "backbone_sha256": self.backbone_sha256,
            "feature_preset": self.feature_preset,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }

    def features_with_metadata(
        self, inputs: CohortInputs, *, small_p_fixes: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, list[str], list[str]]:
        """Explicit multimodal + optional pre-structured tabular features, masks, and names."""

        from oci.longitudinal.multimodal_pfn import assemble_explicit_features_from_precomputed

        rows = cohort_rows(inputs)
        pre = self.encodings.cohort(inputs, rows)
        n, total = inputs.n_ctx, len(rows)
        report = cohort_feature_report(pre, self.cfg)
        if report is not None:
            self.reports[inputs.spec.cohort_id] = report
        X_ctx_t, X_q_t, exp_names = assemble_explicit_features_from_precomputed(
            pre, 0, n, n, total, self.cfg, include_struct=not is_notes_only(inputs)
        )
        X_ctx, X_q = _numpy(X_ctx_t), _numpy(X_q_t)
        X_tab_c, X_tab_q, M_tab_c, M_tab_q, tab_names, tab_sources = _extract_extra_tabular(
            inputs, small_p_fixes=small_p_fixes
        )
        if X_tab_c is not None:
            M_ctx = np.hstack([M_tab_c, (~np.isfinite(X_ctx)).astype(np.float32)])
            M_q = np.hstack([M_tab_q, (~np.isfinite(X_q)).astype(np.float32)])
            X_ctx = np.hstack([X_tab_c, X_ctx])
            X_q = np.hstack([X_tab_q, X_q])
            return X_ctx, X_q, M_ctx, M_q, [*tab_names, *exp_names], [*tab_sources, *exp_names]
        return X_ctx, X_q, None, None, list(exp_names), list(exp_names)

    def features(self, inputs: CohortInputs) -> tuple[np.ndarray, np.ndarray]:
        """``(X_ctx, X_q)`` as float32 (fails closed below the preset's ``min_chunk_retention``)."""

        X_ctx, X_q, _, _, _, _ = self.features_with_metadata(inputs)
        return X_ctx, X_q

    def cohort_report(self, cohort_id: str) -> dict[str, Any] | None:
        """The featurized cohort's note-unit retention (``None`` without unit counts); returned once."""

        return self.reports.pop(cohort_id, None)

    def featurize(self, inputs: CohortInputs):
        X_ctx, X_q, M_ctx, M_q, _, _ = self.features_with_metadata(inputs)
        return X_ctx.astype(np.float64), X_q.astype(np.float64), M_ctx, M_q


def explicit_multimodal(**kwargs) -> ExplicitMultimodalFeaturizer:
    return ExplicitMultimodalFeaturizer(**kwargs)


class SparseTabularCausalPFNMethod:
    """``SparseTabularCausalPFN`` zero-shot on explicit multimodal features."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final",
                 backbone: str = DEFAULT_BACKBONE, feature_preset: str = DEFAULT_FEATURE_PRESET,
                 crossfit_folds: int = 5, device: str | None = None, deterministic: bool = True):
        from oci.tabular_pfn.model import checkpoint_format_version

        self.name = name
        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        self.model, saved, self.path = load_tabular_pfn(run_dir, checkpoint, self.device)
        cfg = self.model.cfg
        self.feature_preset = feature_preset
        self.featurizer = ExplicitMultimodalFeaturizer(
            backbone=backbone, feature_preset=feature_preset,
            device=self.device, deterministic=False,
        )
        self.backbone_path = self.featurizer.backbone_path
        self._identity = {
            "kind": "sparse_tabular_causal_pfn",
            "format_version": checkpoint_format_version(cfg),
            "checkpoint": repo_relative(self.path),
            "checkpoint_sha256": sha256_file(self.path),
            "checkpoint_step": int(saved["step"]),
            "model_config": saved["model"],
            "backbone_sha256": self.featurizer.backbone_sha256,
            "feature_preset": feature_preset,
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }
        self.predictor = tabular_pfn_predictor(self.model, self.device)

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def features(self, inputs: CohortInputs) -> tuple[np.ndarray, np.ndarray]:
        return self.featurizer.features(inputs)

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        self.model.check_outcome_type(inputs.outcome_type)
        X_ctx, X_q, M_ctx, M_q, names, sources = self.featurizer.features_with_metadata(
            inputs, small_p_fixes=bool(self.model.cfg.small_p_fixes)
        )
        hints = _resolve_inputs_role_hints(inputs, names, sources)
        predictor = (
            tabular_pfn_predictor(
                self.model, self.device, outcome_type=inputs.outcome_type, role_hints=hints
            )
            if (hints is not None or inputs.outcome_type != "binary")
            else self.predictor
        )
        return [
            _prediction(
                predictor, X_ctx, X_q, inputs, self.name, self.crossfit_folds, M_ctx=M_ctx, M_q=M_q
            )
        ]


def multimodal_pfn_uses_note_stream(model) -> bool:
    """Whether a ``MultimodalTabularPFN`` model's temporal encoder reads the note stream."""

    enc = model.temporal_encoder
    return bool(enc is not None and enc.has_note_numeric)


def multimodal_pfn_learned_columns(model, rows, note_stream, n_ctx: int, n_query: int, *, notes_only: bool,
                                   uses_note_stream: bool, precision: str = "fp32"):
    """Learned temporal columns for context and query rows (``None, None`` when the model has none)."""

    import torch

    from oci.longitudinal.multimodal_pfn import _autocast

    enc = model.temporal_encoder
    if enc is None or (notes_only and not uses_note_stream):
        return None, None
    total = n_ctx + n_query
    with torch.inference_mode(), _autocast(model.centers.device, precision):
        # Keep padding and temporal chunk boundaries in context independent of queries.
        def encode(start, end):
            stream = note_stream.slice_patients(start, end) if note_stream is not None else None
            return enc(None if notes_only else rows[start:end], note_stream=stream)

        Z_ctx = encode(0, n_ctx)
        Z_q = encode(n_ctx, total)
    return Z_ctx, Z_q


def multimodal_pfn_predictor(
    model,
    n_explicit: int | None,
    *,
    inference_batch_size: int | None = None,
    outcome_type: str = "binary",
    role_hints: np.ndarray | None = None,
    bootstrap_rows: np.ndarray | None = None,
):
    """A ``predict(X_ctx, t_ctx, y_ctx, X_q)`` function for ``MultimodalTabularPFN``."""

    import torch

    from oci.tabular_pfn.outcomes import normalize_outcome_type

    dev = model.centers.device
    default_otype = normalize_outcome_type(outcome_type)
    default_hints = role_hints
    streaming = {} if inference_batch_size is None else {"inference_batch_size": inference_batch_size}

    def predict(
        X_ctx,
        t_ctx,
        y_ctx,
        X_q,
        M_ctx=None,
        M_q=None,
        *,
        event_ctx=None,
        outcome_type: str | None = None,
        role_hints=None,
    ) -> dict[str, np.ndarray]:
        def tensor(value):
            return None if value is None else torch.as_tensor(
                np.asarray(value, dtype=np.float32), device=dev
            )

        Xc, Xq, t, y = tensor(X_ctx), tensor(X_q), tensor(t_ctx), tensor(y_ctx)
        Mc, Mq = tensor(M_ctx), tensor(M_q)
        otype = default_otype if outcome_type is None else normalize_outcome_type(outcome_type)
        hints = default_hints if role_hints is None else role_hints
        extra_kw: dict[str, Any] = {}
        if bootstrap_rows is not None:
            extra_kw["bootstrap_rows"] = bootstrap_rows
        if otype != "binary" or event_ctx is not None:
            extra_kw["outcome_type"] = otype
            extra_kw["event_ctx"] = tensor(event_ctx)
        if hints is not None:
            extra_kw["role_hints"] = tensor(hints)
        with torch.inference_mode():
            if n_explicit is None:
                m_kw: dict[str, Any] = {}
                if Mc is not None:
                    m_kw["M_ctx"] = Mc
                if Mq is not None:
                    m_kw["M_q"] = Mq
                if streaming:
                    mem, sc = model.tabular_head.condition(
                        Xc, t, y, **({"M_ctx": Mc} if Mc is not None else {}), **streaming, **extra_kw
                    )
                    ol, pl = model.tabular_head.query(
                        Xq, mem, sc, **({"M_q": Mq} if Mq is not None else {})
                    )
                else:
                    ol, pl, sc, _ = model.tabular_head(
                        Xc, t, y, Xq, **m_kw, **extra_kw
                    )
            else:
                m_exp_kw: dict[str, Any] = {}
                if Mc is not None:
                    m_exp_kw["M_exp_ctx"] = Mc[:, :n_explicit]
                if Mq is not None:
                    m_exp_kw["M_exp_q"] = Mq[:, :n_explicit]
                ol, pl, sc, _ = model._condition_and_query_hybrid(
                    Xc[:, :n_explicit],
                    Xc[:, n_explicit:],
                    t,
                    y,
                    Xq[:, :n_explicit],
                    Xq[:, n_explicit:],
                    **m_exp_kw,
                    **streaming,
                    **extra_kw,
                )
            mean, sd = model.risk_stats(ol, sc)
        mean, sd = mean.float().cpu().numpy(), sd.float().cpu().numpy()
        return {
            "mu0": mean[:, 0].astype(np.float64), "mu1": mean[:, 1].astype(np.float64),
            "mu0_sd": sd[:, 0].astype(np.float64), "mu1_sd": sd[:, 1].astype(np.float64),
            "prop": pl.float().sigmoid().cpu().numpy().astype(np.float64),
        }

    return predict


@dataclass
class _BootstrapFeatures:
    """Private to one prediction call with fixed queries and one validated context."""

    inputs: CohortInputs
    references: dict[str, str] = field(default_factory=dict)
    learned: tuple | None = None
    rows: np.ndarray | None = None


class MultimodalTabularPFNMethod:
    """``MultimodalTabularPFN``: explicit multimodal features plus learned temporal columns."""

    inference_batch_size: int | None = None

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "final", crossfit_folds: int = 5,
                 device: str | None = None, backbone: str | None = None, deterministic: bool = True,
                 inference_batch_size: int | None = None, temporal_batch_size: int | None = None,
                 requested_outcome: str | None = None):
        from oci.longitudinal.multimodal_pfn import load_multimodal_pfn_run
        from oci.tabular_pfn.model import checkpoint_format_version

        if checkpoint not in ("final", "best"):
            raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
        if inference_batch_size is not None and (
            type(inference_batch_size) is not int or inference_batch_size < 1
        ):
            raise ValueError("inference_batch_size must be a positive integer")
        if temporal_batch_size is not None and (
            type(temporal_batch_size) is not int or temporal_batch_size < 1 or inference_batch_size is None
        ):
            raise ValueError("temporal_batch_size must be positive and requires inference_batch_size")
        self.inference_batch_size = inference_batch_size
        self.name = name
        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        run = _resolve(run_dir)
        self.path = run / ("best_checkpoint.pt" if checkpoint == "best" else "checkpoint.pt")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.model, saved = load_multimodal_pfn_run(
            run, self.device, prefer_best=checkpoint == "best",
            backbone_override=None if backbone is None else _resolve(backbone),
            **({"requested_outcome": requested_outcome} if requested_outcome is not None else {}),
        )
        self.temporal_precision = saved.get("settings", {}).get("precision", "fp32")
        self._bootstrap: _BootstrapFeatures | None = None
        self.uses_note_stream = multimodal_pfn_uses_note_stream(self.model)
        # Keep the checkpoint's temporal batches unless explicitly overridden.
        # Different padding shapes in mixed precision can change learned columns.
        if temporal_batch_size and self.model.temporal_encoder is not None:
            from dataclasses import replace

            enc = self.model.temporal_encoder
            enc.cfg = replace(enc.cfg, temporal_chunk_size=min(temporal_batch_size, enc.cfg.temporal_chunk_size))
        # The checkpoint's own training feature configuration (rich-preset checkpoints get the
        # rich features, their 2,048-unit cap, and the retention floor).
        self.encodings = PatientEncodingCache(
            self.model.backbone, self.model.tokenizer, self.device, self.model.feature_cfg,
            need_note_stream=self.uses_note_stream,
        )
        self.reports: dict[str, dict[str, Any]] = {}
        self._identity = {
            "kind": "multimodal_tabular_pfn",
            **({"inference_batch_size": inference_batch_size} if inference_batch_size else {}),
            **({"temporal_batch_size": temporal_batch_size} if temporal_batch_size else {}),
            "format_version": checkpoint_format_version(self.model.tabular_head.cfg),
            "checkpoint": repo_relative(self.path),
            "checkpoint_sha256": sha256_file(self.path),
            "checkpoint_step": int(saved.get("step", -1)),
            "checkpoint_format_version": saved.get("format_version"),
            "model_config": saved.get("multimodal_pfn") or saved.get("option" + "_b"),
            "feature_config": saved.get("explicit_feature_cfg") or saved.get("feature_cfg"),
            "backbone_sha256": backbone_sha256(self.model.backbone_path),
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    @contextmanager
    def bootstrap_context(self, inputs: CohortInputs):
        """Reuse patient-only encodings. Refit every context-dependent map."""
        if self.crossfit_folds or self._bootstrap is not None:
            raise ValueError("Bootstrap needs a single context and fixed queries")
        self._bootstrap = _BootstrapFeatures(inputs)
        previous = self.encodings.retain_patients
        self.encodings.retain_patients = True
        self.encodings.cache.clear()
        try:
            yield
        finally:
            self._bootstrap = None
            self.encodings.cache.clear()
            self.encodings.retain_patients = previous

    def predict_resample(self, inputs: CohortInputs, rows: np.ndarray):
        cache = self._bootstrap
        if cache is None or cache.learned is None:
            raise ValueError("First score the original context and check note retention")
        base = cache.inputs.spec
        if (inputs.spec.query_ids != base.query_ids
                or inputs.spec.context_ids != tuple(base.context_ids[i] for i in rows)):
            raise ValueError("Resampled patient IDs do not match the validated cohort")
        cache.rows = rows
        try:
            return self.predict(inputs)
        finally:
            cache.rows = None

    def features_with_metadata(self, inputs: CohortInputs):
        """Explicit features (plus optional pre-structured tabular cols), masks, names, and Z."""

        import torch

        from oci.longitudinal.multimodal_pfn import assemble_explicit_features_from_precomputed

        notes_only = is_notes_only(inputs)
        cache = self._bootstrap
        indices = cache.rows if cache is not None else None
        cfg = self.model.feature_cfg
        if indices is None:
            if cache is not None and cache.inputs is not inputs:
                raise ValueError("Bootstrap context changed")
            rows = cohort_rows(inputs)
        else:
            # The original cohort passed the hard retention gate. Resampling
            # changes counts, never the text or retained units for a patient.
            cfg = replace(cfg, min_chunk_retention=0.0)
            rows = [{"patient_id": pid} for pid in (*inputs.spec.context_ids, *inputs.spec.query_ids)]
        pre = self.encodings.cohort(
            inputs, rows, host_embeddings=self.inference_batch_size is not None, cached_only=indices is not None
        )
        n, total = inputs.n_ctx, len(rows)
        if indices is None:
            report = cohort_feature_report(pre, cfg)
            if report is not None:
                self.reports[inputs.spec.cohort_id] = report
        X_ctx, X_q, exp_names = assemble_explicit_features_from_precomputed(
            pre, 0, n, n, total, cfg, include_struct=not notes_only, bootstrap_rows=indices
        )
        note_stream = pre.note_stream
        del pre
        if indices is None:
            Z_ctx, Z_q = multimodal_pfn_learned_columns(
                self.model, rows, note_stream, n, total - n, notes_only=notes_only,
                uses_note_stream=self.uses_note_stream, precision=self.temporal_precision,
            )
            if cache is not None:
                cache.learned = Z_ctx, Z_q
        else:
            z, Z_q = cache.learned
            Z_ctx = None if z is None else z[torch.as_tensor(indices, device=z.device)]
        X_tab_c, X_tab_q, M_tab_c, M_tab_q, tab_names, tab_sources = _extract_extra_tabular(
            inputs, small_p_fixes=bool(self.model.tabular_head.cfg.small_p_fixes),
            bootstrap_rows=indices, reference_levels=cache.references if cache is not None else None,
        )
        M_ctx: np.ndarray | None = None
        M_q: np.ndarray | None = None
        if X_tab_c is not None:
            X_ctx_np, X_q_np = _numpy(X_ctx), _numpy(X_q)
            M_ctx = np.hstack([M_tab_c, (~np.isfinite(X_ctx_np)).astype(np.float32)])
            M_q = np.hstack([M_tab_q, (~np.isfinite(X_q_np)).astype(np.float32)])
            X_ctx = torch.from_numpy(np.hstack([X_tab_c, X_ctx_np]))
            X_q = torch.from_numpy(np.hstack([X_tab_q, X_q_np]))
            names = [*tab_names, *exp_names]
            sources = [*tab_sources, *exp_names]
        else:
            names = list(exp_names)
            sources = list(exp_names)
        return X_ctx, X_q, Z_ctx, Z_q, M_ctx, M_q, names, sources

    def features(self, inputs: CohortInputs):
        """Explicit features and learned columns (``None`` when the hybrid head does not apply)."""

        X_ctx, X_q, Z_ctx, Z_q, _, _, _, _ = self.features_with_metadata(inputs)
        return X_ctx, X_q, Z_ctx, Z_q

    def cohort_report(self, cohort_id: str) -> dict[str, Any] | None:
        """The featurized cohort's note-unit retention (``None`` without unit counts); returned once."""

        return self.reports.pop(cohort_id, None)

    def _predictor(
        self,
        n_explicit: int | None,
        *,
        outcome_type: str = "binary",
        role_hints: np.ndarray | None = None,
    ):
        return multimodal_pfn_predictor(
            self.model,
            n_explicit,
            inference_batch_size=self.inference_batch_size,
            outcome_type=outcome_type,
            role_hints=role_hints,
            bootstrap_rows=self._bootstrap.rows if self._bootstrap is not None else None,
        )

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        self.model.tabular_head.check_outcome_type(inputs.outcome_type)
        X_ctx, X_q, Z_ctx, Z_q, M_ctx, M_q, names, sources = self.features_with_metadata(inputs)
        hints = _resolve_inputs_role_hints(inputs, names, sources)
        if Z_ctx is None:
            predictor = self._predictor(None, outcome_type=inputs.outcome_type, role_hints=hints)
            Xc, Xq = _numpy(X_ctx), _numpy(X_q)
            Mc, Mq = M_ctx, M_q
        else:
            predictor = self._predictor(
                X_ctx.shape[1], outcome_type=inputs.outcome_type, role_hints=hints
            )
            Xc = np.hstack([_numpy(X_ctx), _numpy(Z_ctx)])
            Xq = np.hstack([_numpy(X_q), _numpy(Z_q)])
            if M_ctx is not None:
                d_l = int(Z_ctx.shape[1])
                Mc = np.hstack([M_ctx, np.zeros((len(M_ctx), d_l), dtype=np.float32)])
                Mq = np.hstack([M_q, np.zeros((len(M_q), d_l), dtype=np.float32)])
            else:
                Mc = Mq = None
        del X_ctx, X_q, Z_ctx, Z_q
        return [
            _prediction(
                predictor, Xc, Xq, inputs, self.name, self.crossfit_folds, M_ctx=Mc, M_q=Mq
            )
        ]


def sparse_tabular_causal_pfn(*, name: str, **kwargs) -> SparseTabularCausalPFNMethod:
    return SparseTabularCausalPFNMethod(name, **kwargs)


def multimodal_tabular_pfn(*, name: str, **kwargs) -> MultimodalTabularPFNMethod:
    return MultimodalTabularPFNMethod(name, **kwargs)
