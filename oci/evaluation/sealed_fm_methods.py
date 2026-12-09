"""Sealed-evaluator adapters for the causal foundation models.

Two method factories for methods files (``{"kind": "python", "factory": ...}``):

``oci.evaluation.sealed_fm_methods:tabular_pfn``
    ``SparseTabularCausalPFN`` zero-shot on Option-A text features (default
    preset ``sent_256_num_128_tfidf_192``: TinyOncBERT sentence-concept MaxSim,
    note-number concepts, and deduplicated clinical TF-IDF). Longitudinal
    cohorts add the 220-column structured stream summary; notes-only cohorts
    add the 16 note-timeline columns instead, as in Option B's notes-only mode.

``oci.evaluation.sealed_fm_methods:option_a`` (a featurizer)
    The same Option-A matrices for the classical baselines (a ``baselines``
    entry's ``featurizer``), so a baseline suite can see exactly what the
    tabular PFN sees.

``oci.evaluation.sealed_fm_methods:option_b``
    A Stage-3 multimodal model (``oci/longitudinal/option_b.py``): the same
    explicit features (its checkpoint's own preset) plus the learned temporal
    columns, through the model's hybrid head. Notes-only cohorts use its
    notes-only path, longitudinal cohorts the multimodal path.

Both report per-arm posterior means and SDs and the propensity for the query
rows, conditioned on the whole context, plus a cross-fitted AIPW ATE with its
interval (``oci.evaluation.pfn_inference``). Every fitted feature (sentence
and number concepts, TF-IDF vocabulary, scaling) uses the cohort's context rows
only. Cross-fitting reuses the cohort's label-free features and refits nothing
but the in-context head.

TinyOncBERT encodings are computed one patient at a time and cached for the
current corpus. Each patient's encoding therefore depends on that patient alone,
and a cohort's features do not depend on which cohorts were predicted before
it (or on resuming). The per-patient pieces are merged exactly as the cohort
encoder would arrange them: unique sentences in sorted text order, numeric
templates in order of first appearance.

By default (``deterministic: true``) each method switches the process to
PyTorch's deterministic algorithms (including ``index_add_`` in the k-means
updates) with a fixed cuBLAS workspace, so repeated runs on the same hardware
and software give the same predictions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import CohortInputs
from oci.evaluation.pfn_inference import pfn_cohort_prediction, tabular_pfn_predictor
from oci.evaluation.sealed_featurizers import to_python

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_PRESET = "sent_256_num_128_tfidf_192"
DEFAULT_BACKBONE = "artifacts/tinyoncbert_6l_384d"
#: Backbone files whose bytes define the encoder.
BACKBONE_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
STREAMS = ("notes", "labs", "encounters", "vitals", "pros")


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

    path = _resolve(path)
    digest = hashlib.sha256()
    for name in BACKBONE_FILES:
        file = path / name
        if file.is_file():
            digest.update(name.encode() + b"\0" + sha256_file(file).encode() + b"\0")
    return digest.hexdigest()


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def enable_determinism() -> dict[str, Any]:
    """Deterministic CUDA kernels for this process (index_add_, cuBLAS); returns the settings.

    ``CUBLAS_WORKSPACE_CONFIG`` takes effect only if no cuBLAS handle exists yet,
    so methods call this before moving any model to the GPU.
    """

    import os

    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    return {"deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


def cohort_rows(inputs: CohortInputs) -> list[dict[str, Any]]:
    """Context then query rows as plain dicts with every stream as a list."""

    rows = []
    for record in inputs.patients.to_dict("records"):
        row = {"patient_id": str(record["patient_id"])}
        for stream in STREAMS:
            value = record.get(stream)
            row[stream] = [] if value is None else to_python(value)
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


def merge_sentence_batches(batches: list):
    """Merge one-patient ``SentenceBatch`` objects in order (sentences deduplicated, sorted by text)."""

    import torch

    from oci.longitudinal.model import SentenceBatch

    if any(b is None for b in batches):
        if all(b is None for b in batches):
            return None
        raise ValueError("per-patient encodings disagree on sentence batches")
    ref = batches[0].unique_embs
    first: dict[str, Any] = {}
    for b in batches:
        if len(b.unique_texts) != len(b.unique_embs):
            raise ValueError("sentence batch without its texts cannot be merged")
        for text, emb in zip(b.unique_texts, b.unique_embs):
            first.setdefault(text, emb)
    texts = tuple(sorted(first))
    index = {text: i for i, text in enumerate(texts)}
    flat, pids = [], []
    for p, b in enumerate(batches):
        if len(b.flat_idx):
            local = torch.tensor([index[t] for t in b.unique_texts], device=ref.device, dtype=torch.long)
            flat.append(local[b.flat_idx])
            pids.append(torch.full_like(b.flat_idx, p))
    empty = torch.empty((0,), device=ref.device, dtype=torch.long)
    return SentenceBatch(
        unique_embs=torch.stack([first[t] for t in texts]) if texts else ref.new_empty((0, ref.shape[1])),
        flat_idx=torch.cat(flat) if flat else empty,
        patient_ids=torch.cat(pids) if pids else empty,
        num_patients=len(batches),
        unique_texts=texts,
    )


def merge_number_batches(batches: list):
    """Merge one-patient ``NumberMentionBatch`` objects (templates in order of first appearance)."""

    import torch

    from oci.longitudinal.note_numbers import NumberMentionBatch

    if any(b is None for b in batches):
        if all(b is None for b in batches):
            return None
        raise ValueError("per-patient encodings disagree on number batches")
    ref = batches[0].unique_embs
    keys: list[str] = []
    embs: list[Any] = []
    index: dict[str, int] = {}
    parts: dict[str, list] = {k: [] for k in ("flat", "values", "pids", "pos", "nidx")}
    for p, b in enumerate(batches):
        if len(b.unique_templates) != len(b.unique_embs):
            raise ValueError("number batch without its templates cannot be merged")
        local = []
        for key, emb in zip(b.unique_templates, b.unique_embs):
            if key not in index:
                index[key] = len(keys)
                keys.append(key)
                embs.append(emb)
            local.append(index[key])
        if len(b.flat_emb_idx):
            local_t = torch.tensor(local, device=ref.device, dtype=torch.long)
            parts["flat"].append(local_t[b.flat_emb_idx])
            parts["values"].append(b.values)
            parts["pids"].append(torch.full_like(b.flat_emb_idx, p))
            parts["pos"].append(b.note_pos)
            parts["nidx"].append(b.note_idx)

    def cat(name, dtype):
        return torch.cat(parts[name]) if parts[name] else torch.empty((0,), device=ref.device, dtype=dtype)

    return NumberMentionBatch(
        unique_embs=torch.stack(embs) if embs else ref.new_empty((0, ref.shape[1])),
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
    )


def merge_precomputed(parts: list):
    """One cohort's ``PrecomputedCohortFeatures`` from per-patient ones, in row order."""

    from oci.longitudinal.option_b import PrecomputedCohortFeatures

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
        note_stream=concat_note_streams([p.note_stream for p in parts]),
        x_note_meta=_cat([p.x_note_meta for p in parts]),
        note_ngrams=None if ngrams[0] is None else [g for n in ngrams for g in n],
    )


class PatientEncodingCache:
    """Per-patient raw features for one corpus at a time (cleared when the corpus changes)."""

    def __init__(self, backbone, tokenizer, device: str, cfg, *, need_note_stream: bool):
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.device = device
        self.cfg = cfg
        self.need_note_stream = need_note_stream
        self.corpus: str | None = None
        self.cache: dict[str, Any] = {}

    def encode_patient(self, row: dict[str, Any]):
        from oci.longitudinal.option_b import precompute_cohort_raw_features

        cfg = self.cfg
        return precompute_cohort_raw_features(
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
            balanced_sentences=cfg.use_balanced_sentences,
            max_sentences=cfg.max_sentences,
            sent_batch_size=cfg.sent_batch_size,
            sent_max_length=cfg.sent_max_length,
        )

    def cohort(self, inputs: CohortInputs, rows: list[dict[str, Any]]):
        if inputs.spec.corpus_key != self.corpus:
            self.corpus, self.cache = inputs.spec.corpus_key, {}
        parts = []
        for row in rows:
            pid = row["patient_id"]
            if pid not in self.cache:
                self.cache[pid] = self.encode_patient(row)
            parts.append(self.cache[pid])
        return merge_precomputed(parts)


def _numpy(tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy().astype(np.float32)


def _prediction(predict, X_ctx, X_q, inputs: CohortInputs, method: str, crossfit_folds: int) -> CohortPrediction:
    spec = inputs.spec
    prediction, _ = pfn_cohort_prediction(
        predict,
        X_ctx,
        np.asarray(inputs.t_ctx, dtype=np.float32),
        np.asarray(inputs.y_ctx, dtype=np.float32),
        X_q,
        cohort_id=spec.cohort_id,
        method=method,
        corpus_id=spec.corpus_key,
        dgp_id=spec.dgp_key,
        crossfit_folds=crossfit_folds,
        seed=spec.seed(),
    )
    return prediction


# ---------------------------------------------------------------------------
# Methods


def load_tabular_pfn(run_dir: str | Path, checkpoint: str, device: str):
    """``(model, saved, path)`` for a tabular PFN run's final or best checkpoint, in eval mode."""

    import torch

    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig

    if checkpoint not in ("final", "best"):
        raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
    path = _resolve(run_dir) / ("checkpoint.pt" if checkpoint == "final" else "best_checkpoint.pt")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = SparseTabularCausalPFN(TabularModelConfig(**saved["model"])).to(device)
    model.load_state_dict(saved["weights"], strict=True)
    model.eval()
    return model, saved, path


def repo_relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


class OptionAFeaturizer:
    """The tabular PFN's Option-A feature matrices, as a featurizer for the classical baselines.

    Methods-file entry: ``{"kind": "python", "factory":
    "oci.evaluation.sealed_fm_methods:option_a", "kwargs": {...}}``. The
    matrices are the ones :class:`TabularPFNMethod` conditions on (same
    backbone, preset, per-patient encodings, and context-only fitting).
    """

    def __init__(self, *, backbone: str = DEFAULT_BACKBONE, feature_preset: str = DEFAULT_FEATURE_PRESET,
                 device: str | None = None, deterministic: bool = True):
        from oci.longitudinal.option_b import OPTION_A_PRESETS, _load_frozen_backbone

        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.feature_preset = feature_preset
        self.cfg = OPTION_A_PRESETS[feature_preset]
        self.backbone_path = _resolve(backbone)
        bert, tokenizer = _load_frozen_backbone(self.backbone_path, self.device)
        self.encodings = PatientEncodingCache(bert, tokenizer, self.device, self.cfg, need_note_stream=False)
        self.backbone_sha256 = backbone_sha256(self.backbone_path)

    def identity(self) -> dict[str, Any]:
        return {
            "kind": "option_a_v1",
            "backbone_sha256": self.backbone_sha256,
            "feature_preset": self.feature_preset,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }

    def features(self, inputs: CohortInputs) -> tuple[np.ndarray, np.ndarray]:
        """``(X_ctx, X_q)`` as float32."""

        from oci.longitudinal.option_b import assemble_option_a_features_from_precomputed

        rows = cohort_rows(inputs)
        pre = self.encodings.cohort(inputs, rows)
        n, total = inputs.n_ctx, len(rows)
        X_ctx, X_q, _ = assemble_option_a_features_from_precomputed(
            pre, 0, n, n, total, self.cfg, include_struct=not is_notes_only(inputs)
        )
        return _numpy(X_ctx), _numpy(X_q)

    def featurize(self, inputs: CohortInputs):
        X_ctx, X_q = self.features(inputs)
        return X_ctx.astype(np.float64), X_q.astype(np.float64), None, None


def option_a(**kwargs) -> OptionAFeaturizer:
    return OptionAFeaturizer(**kwargs)


class TabularPFNMethod:
    """``SparseTabularCausalPFN`` zero-shot on Option-A text features."""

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
        self.featurizer = OptionAFeaturizer(backbone=backbone, feature_preset=feature_preset,
                                            device=self.device, deterministic=False)
        self.backbone_path = self.featurizer.backbone_path
        self._identity = {
            "kind": "tabular_pfn",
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
        X_ctx, X_q = self.features(inputs)
        return [_prediction(self.predictor, X_ctx, X_q, inputs, self.name, self.crossfit_folds)]


def option_b_uses_note_stream(model) -> bool:
    """Whether a Stage-3 model's temporal encoder reads the note stream."""

    enc = model.temporal_encoder
    return bool(enc is not None and enc.has_note_numeric)


def option_b_learned_columns(model, rows, note_stream, n_ctx: int, n_query: int, *, notes_only: bool,
                             uses_note_stream: bool):
    """Learned temporal columns for context and query rows (``None, None`` when the model has none).

    Notes-only cohorts go through the encoder's notes-only path; ``rows`` (the
    structured streams) are used only for longitudinal cohorts.
    """

    import torch

    from oci.longitudinal.option_b import _autocast

    enc = model.temporal_encoder
    if enc is None or (notes_only and not uses_note_stream):
        return None, None
    total = n_ctx + n_query
    with torch.inference_mode(), _autocast(model.centers.device, "auto"):
        if notes_only:
            Z_ctx = enc(None, note_stream=note_stream.slice_patients(0, n_ctx))
            Z_q = enc(None, note_stream=note_stream.slice_patients(n_ctx, total))
        else:
            Z_all = enc(rows, note_stream=note_stream)
            Z_ctx, Z_q = Z_all[:n_ctx], Z_all[n_ctx:]
    return Z_ctx, Z_q


def option_b_predictor(model, n_explicit: int | None):
    """A ``predict(X_ctx, t_ctx, y_ctx, X_q)`` function for a Stage-3 model.

    With ``n_explicit`` the first ``n_explicit`` columns are explicit features and
    the rest learned columns (the hybrid head); with ``None`` the tabular head
    sees every column.
    """

    import torch

    dev = model.centers.device

    def predict(X_ctx, t_ctx, y_ctx, X_q, M_ctx=None, M_q=None) -> dict[str, np.ndarray]:
        def tensor(value):
            return torch.as_tensor(np.asarray(value, dtype=np.float32), device=dev)

        Xc, Xq, t, y = tensor(X_ctx), tensor(X_q), tensor(t_ctx), tensor(y_ctx)
        with torch.inference_mode():
            if n_explicit is None:
                ol, pl, sc, _ = model.tabular_head(Xc, t, y, Xq)
            else:
                ol, pl, sc, _ = model._condition_and_query_hybrid(
                    Xc[:, :n_explicit], Xc[:, n_explicit:], t, y, Xq[:, :n_explicit], Xq[:, n_explicit:],
                )
            mean, sd = model.risk_stats(ol, sc)
        mean, sd = mean.float().cpu().numpy(), sd.float().cpu().numpy()
        return {
            "mu0": mean[:, 0].astype(np.float64), "mu1": mean[:, 1].astype(np.float64),
            "mu0_sd": sd[:, 0].astype(np.float64), "mu1_sd": sd[:, 1].astype(np.float64),
            "prop": pl.float().sigmoid().cpu().numpy().astype(np.float64),
        }

    return predict


class OptionBMethod:
    """A Stage-3 multimodal model: explicit Option-A features plus learned temporal columns."""

    def __init__(self, name: str, run_dir: str, *, checkpoint: str = "best", crossfit_folds: int = 5,
                 device: str | None = None, backbone: str | None = None, deterministic: bool = True):
        from oci.longitudinal.option_b import load_option_b_run
        from oci.tabular_pfn.model import checkpoint_format_version

        if checkpoint not in ("final", "best"):
            raise ValueError("checkpoint must be 'final' (checkpoint.pt) or 'best' (best_checkpoint.pt)")
        self.name = name
        self.determinism = enable_determinism() if deterministic else {"deterministic_algorithms": False}
        self.device = _device(device)
        self.crossfit_folds = int(crossfit_folds)
        run = _resolve(run_dir)
        self.path = run / ("best_checkpoint.pt" if checkpoint == "best" else "checkpoint.pt")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.model, saved = load_option_b_run(
            run, self.device, prefer_best=checkpoint == "best",
            backbone_override=None if backbone is None else _resolve(backbone),
        )
        self.uses_note_stream = option_b_uses_note_stream(self.model)
        self.encodings = PatientEncodingCache(
            self.model.backbone, self.model.tokenizer, self.device, self.model.feature_cfg,
            need_note_stream=self.uses_note_stream,
        )
        self._identity = {
            "kind": "option_b",
            "format_version": checkpoint_format_version(self.model.tabular_head.cfg),
            "checkpoint": repo_relative(self.path),
            "checkpoint_sha256": sha256_file(self.path),
            "checkpoint_step": int(saved.get("step", -1)),
            "checkpoint_format_version": saved.get("format_version"),
            "option_b_config": saved.get("option_b"),
            "feature_config": saved.get("feature_cfg"),
            "backbone_sha256": backbone_sha256(self.model.backbone_path),
            "crossfit_folds": self.crossfit_folds,
            "device_type": "cuda" if str(self.device).startswith("cuda") else "cpu",
            **self.determinism,
        }

    def identity(self) -> dict[str, Any]:
        return dict(self._identity)

    def features(self, inputs: CohortInputs):
        """Explicit features and learned columns (``None`` when the hybrid head does not apply)."""

        from oci.longitudinal.option_b import (
            assemble_option_a_features_from_precomputed,
        )

        notes_only = is_notes_only(inputs)
        rows = cohort_rows(inputs)
        pre = self.encodings.cohort(inputs, rows)
        n, total = inputs.n_ctx, len(rows)
        X_ctx, X_q, _ = assemble_option_a_features_from_precomputed(
            pre, 0, n, n, total, self.model.feature_cfg, include_struct=not notes_only
        )
        Z_ctx, Z_q = option_b_learned_columns(
            self.model, rows, pre.note_stream, n, total - n, notes_only=notes_only,
            uses_note_stream=self.uses_note_stream,
        )
        return X_ctx, X_q, Z_ctx, Z_q

    def _predictor(self, n_explicit: int | None):
        return option_b_predictor(self.model, n_explicit)

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        X_ctx, X_q, Z_ctx, Z_q = self.features(inputs)
        if Z_ctx is None:
            predictor = self._predictor(None)
            Xc, Xq = _numpy(X_ctx), _numpy(X_q)
        else:
            predictor = self._predictor(X_ctx.shape[1])
            Xc = np.hstack([_numpy(X_ctx), _numpy(Z_ctx)])
            Xq = np.hstack([_numpy(X_q), _numpy(Z_q)])
        return [_prediction(predictor, Xc, Xq, inputs, self.name, self.crossfit_folds)]


def tabular_pfn(*, name: str, **kwargs) -> TabularPFNMethod:
    return TabularPFNMethod(name, **kwargs)


def option_b(*, name: str, **kwargs) -> OptionBMethod:
    return OptionBMethod(name, **kwargs)
