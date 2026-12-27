"""NestedSmallBaseline and the UnifiedCausalPipeline V3 research estimators.

The shared interface uses factual studies and returns arm predictions, a
conditional contrast and a population estimate with diagnostics. For each
outer fold, nuisance fitting and model selection use its training complement.
Later stages use the pooled out-of-fold records for targeting and for choosing
the effect rule. Individual estimator versions differ in their inner splits,
survival handling, support checks and release semantics.

Cross-fitting does not establish that the measured history suffices to
adjust for confounding. Examine support, model activity and fallback records
before interpreting numerical estimates. A withheld V3.5 estimate has
missing arm, effect and interval values. An empirical completion range is
distinct from a confidence interval. See docs/swarm/round7/using_v35.md.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial, wraps
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence
import warnings

from econml.grf import CausalForest
import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, logsumexp
from scipy import stats as sp_stats
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from oci.models import dina as dina_mod
from oci.swarm_pipeline.encounter_features import ENCOUNTER_MODES, EncounterMode
from oci.swarm_pipeline.encounter_splits import EncounterSplits, NestedEncounters, View
from oci.swarm_pipeline.featurizer_v2 import (
    CANONICAL_BLOCK_ORDER_V2,
    COMPACT_BLOCKS_V2,
    MultimodalLongitudinalFeaturizerV2,
)
from oci.swarm_pipeline.phrase_adjustment import (
    PhraseInputs,
    PhrasePredictions,
    fit_phrase_candidates,
    prepare_phrase_inputs,
)
from oci.swarm_pipeline.round3_components import (
    SENTENCE_SET_MAX_EXACT_SENTENCES,
    CalibrationFolds,
    SentenceSetSplit,
    SentenceSetStudyCache,
    build_mkl_tensor_feature_dicts,
    effective_supported_horizon,
    eval_g3_weibull4_wall_gate,
    fit_calibrated_riesz_sl_arm,
    fit_transform_sentence_set_blocks,
    group_km_times,
    km_censor_survival_at,
    prepare_sentence_set_cache,
    run_oof_rmst_censor_support_proposals,
)
from oci.swarm_pipeline.arm_calibration import (
    calibrate_arm_predictions,
    calibrate_continuous_midpoint_once,
    calibrate_deployed_arm_pair,
    calibrate_rmst_midpoint_once,
    project_logit_moment_arms,
)
from oci.swarm_pipeline.modality_presence import (
    ModalityPresenceView,
    NestedModalityPresence,
    compute_capture_state_shift,
    fit_modality_presence_map,
    prepare_modality_presence_cache,
)
from oci.swarm_pipeline.schema import CausalEstimator, CausalPrediction, FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.wide_screen import WideScreen

if TYPE_CHECKING:
    from oci.swarm_pipeline.followup_support import FollowupScreen

_EPS = 1e-6
_Z_975 = 1.959963984540054
_IQR_TO_SD = 1.3489795003921634
_MAD_TO_SD = 1.482602218505602
_V3_BLOCK_ORDER: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "encounter",
    "modality_presence",
    "text_numeric",
    "text_num_neural",
    "text_embed_sem",
    "text_embed_drift",
    "text_svd",
    "text_splade_sparse",
    "text_temporal",
    "text_lexical",
    "cadence",
)
_BLOCK_PRIORITY: Mapping[str, int] = {nm: i for i, nm in enumerate(_V3_BLOCK_ORDER)}
_COMPACT_SET: frozenset[str] = frozenset(COMPACT_BLOCKS_V2) | frozenset(
    {"text_num_neural", "neural_mil", "encounter", "modality_presence"}
)

# Process-local memoization cache for model directory SHA-256 provenance hashing
_WEIGHTS_HASH_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}


# ---------------------------------------------------------------------------
# 1. Core Utilities, Validation, Integrity Checks & Neural Provenance
# ---------------------------------------------------------------------------


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, _EPS, 1.0 - _EPS)
    return float(np.mean(-(y * np.log(pc) + (1.0 - y) * np.log1p(-pc))))


def _solve_ridge_system(Z: np.ndarray, u: np.ndarray, lam: float) -> np.ndarray:
    """Primal/dual ridge linear solve avoiding O(n^3) bottlenecks."""
    n, p = Z.shape
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    if p <= n or p <= 1200:
        G = Z.T @ Z
        G[np.diag_indices_from(G)] += lam
        try:
            return cho_solve(cho_factor(G, lower=True, check_finite=False), Z.T @ u, check_finite=False)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(G, Z.T @ u, rcond=None)[0]
    G = Z @ Z.T
    G[np.diag_indices_from(G)] += lam
    try:
        return Z.T @ cho_solve(cho_factor(G, lower=True, check_finite=False), u, check_finite=False)
    except np.linalg.LinAlgError:
        return Z.T @ np.linalg.lstsq(G, u, rcond=None)[0]


def _validate_raw_binary_exact(raw: Any, name: str) -> np.ndarray:
    """Strict raw {0, 1} check before casting (rejects fractional floats & NaNs)."""
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.dtype.kind == "b":
        return arr.astype(np.int8)
    if arr.dtype.kind in ("i", "u"):
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} must contain only {{0, 1}}")
        return arr.astype(np.int8)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"{name} must contain only exact finite {{0, 1}} values")
        return arr.astype(np.int8)
    raise ValueError(f"{name} has unsupported dtype {arr.dtype}")


def _validate_study_strict(study: FactualStudy) -> tuple[np.ndarray, np.ndarray]:
    """Validate raw study contract and support before any computation."""
    study.validate()
    a_int = _validate_raw_binary_exact(study.A_ctx, "A_ctx")
    y_raw = np.asarray(study.Y_ctx, dtype=np.float64)
    if not np.all(np.isfinite(y_raw)):
        raise ValueError("Y_ctx contains non-finite values")
    if study.outcome_type == "binary":
        _validate_raw_binary_exact(study.Y_ctx, "Binary Y_ctx")
    elif study.outcome_type == "rmst":
        if study.event_indicator_ctx is None or study.event_time_ctx is None or study.rmst_horizon is None:
            raise ValueError("RMST study missing event_time_ctx, event_indicator_ctx, or rmst_horizon")
        _validate_raw_binary_exact(study.event_indicator_ctx, "RMST event_indicator_ctx")
    n0 = int(np.sum(a_int == 0))
    n1 = int(np.sum(a_int == 1))
    if n0 == 0 or n1 == 0:
        raise ValueError(f"Both treatment arms required; got n0={n0}, n1={n1}")
    return a_int, y_raw


def _assert_complete_fold_dict(
    oof_dict: Mapping[str, np.ndarray],
    expected_keys: Sequence[str],
    expected_n: int,
    *,
    stage: str,
) -> None:
    """Assert every expected candidate has exact shape and 100% finite written cells."""
    for key in expected_keys:
        if key not in oof_dict:
            raise RuntimeError(f"[{stage}] Missing candidate key {key!r}")
        arr = oof_dict[key]
        if arr.shape != (expected_n,):
            raise RuntimeError(f"[{stage}] Shape mismatch for {key!r}: {arr.shape} != ({expected_n},)")
        if not np.all(np.isfinite(arr)):
            n_bad = int(np.sum(~np.isfinite(arr)))
            raise RuntimeError(f"[{stage}] Candidate {key!r} has {n_bad} unwritten/non-finite cells")


def _compute_model_dir_sha256(model_path: str | Path) -> str | None:
    """Deterministic SHA-256 over local model weights + tokenizer/config files (cached)."""
    p = Path(model_path)
    if not p.exists():
        return None
    if p.is_file():
        files = [p]
    else:
        weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".onnx"}
        cfg_names = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "special_tokens_map.json",
            "pruned_vocab.json",
            "splade_config.json",
        }
        files = sorted(
            [
                f
                for f in p.iterdir()
                if f.is_file() and (f.suffix.lower() in weight_exts or f.name in cfg_names)
            ],
            key=lambda x: x.name,
        )
    if not files:
        return None
    sig = tuple((f.name, int(f.stat().st_size), int(f.stat().st_mtime_ns)) for f in files)
    cache_key = (str(p.resolve()), sig)
    if cache_key in _WEIGHTS_HASH_CACHE:
        return _WEIGHTS_HASH_CACHE[cache_key]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(b"\x00")
        with f.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    digest = h.hexdigest()
    _WEIGHTS_HASH_CACHE[cache_key] = digest
    return digest


@dataclass
class _NeuralResolution:
    embedder: Any | None
    active: bool
    model_path: str | None
    weights_sha256: str | None
    device_used: str | None
    fallback_reason: str | None
    encoder_fingerprint: str | None = None

    def to_extra(self, *, include_pooling: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = {
            "neural_text_active": bool(self.active),
            "neural_model_path": self.model_path,
            "neural_weights_sha256": self.weights_sha256,
            "neural_device_used": self.device_used,
            "neural_fallback_reason": self.fallback_reason,
            "neural_encoder_fingerprint": self.encoder_fingerprint,
        }
        if not include_pooling:
            return result
        emb_obj = self.embedder if self.active else None
        if emb_obj is not None:
            result["neural_embedder_class"] = type(emb_obj).__name__
            result["neural_note_pooling"] = getattr(emb_obj, "pooling", "splade_dual_max")
            result["neural_chunk_pooling"] = getattr(emb_obj, "chunk_pooling", "max")
            result["neural_patient_pooling"] = getattr(emb_obj, "patient_pooling", "max_rec_delta")
            result["neural_max_length"] = getattr(emb_obj, "max_length", None)
            result["neural_max_chunks_per_note"] = getattr(emb_obj, "max_chunks_per_note", None)
            result["neural_chunk_overlap"] = getattr(emb_obj, "chunk_overlap", None)
            if hasattr(emb_obj, "include_sparse_block"):
                result["neural_include_sparse_block"] = bool(emb_obj.include_sparse_block)
        else:
            result["neural_embedder_class"] = None
            result["neural_note_pooling"] = None
            result["neural_chunk_pooling"] = None
            result["neural_patient_pooling"] = None
            result["neural_max_length"] = None
            result["neural_max_chunks_per_note"] = None
            result["neural_chunk_overlap"] = None
        return result


# ---------------------------------------------------------------------------
# 2. Block Container, Symmetric Folds, Robust Scaling & Canonicalizer
# ---------------------------------------------------------------------------


@dataclass
class _BlockBundle:
    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return int(self.blocks[self.block_order[0]].shape[0]) if self.block_order else 0

    def concat(self, keys: Sequence[str] | None = None) -> np.ndarray:
        use = self.block_order if keys is None else tuple(k for k in keys if k in self.blocks)
        mats = [self.blocks[k] for k in use if self.blocks[k].shape[1] > 0]
        if not mats:
            return np.zeros((self.n_rows, 0), dtype=np.float64)
        return mats[0] if len(mats) == 1 else np.hstack(mats)

    def compact_matrix(self) -> np.ndarray:
        c_keys = tuple(k for k in self.block_order if k in _COMPACT_SET)
        if c_keys:
            return self.concat(c_keys)
        non_cad = tuple(k for k in self.block_order if k != "cadence")
        return self.concat(non_cad if non_cad else self.block_order)

    def compact_block_slices(self) -> list[tuple[str, int, int]]:
        """Return exact (block_name, start_col, end_col) spans matching ``compact_matrix()``."""
        c_keys = tuple(k for k in self.block_order if k in _COMPACT_SET)
        if not c_keys:
            non_cad = tuple(k for k in self.block_order if k != "cadence")
            c_keys = non_cad if non_cad else self.block_order
        out: list[tuple[str, int, int]] = []
        pos = 0
        for k in c_keys:
            if k in self.blocks and self.blocks[k].shape[1] > 0:
                w = int(self.blocks[k].shape[1])
                out.append((k, pos, pos + w))
                pos += w
        return out

    def slice_rows(self, idx: np.ndarray) -> _BlockBundle:
        return _BlockBundle(
            {k: self.blocks[k][idx] for k in self.block_order},
            self.feature_names,
            self.block_order,
        )

    def with_scaled_block(self, key: str, col_weights: np.ndarray) -> _BlockBundle:
        if key not in self.blocks:
            return self
        keep = col_weights > 1e-8
        nb, nn = dict(self.blocks), dict(self.feature_names)
        if not np.any(keep):
            nb.pop(key, None)
            nn.pop(key, None)
            no = tuple(k for k in self.block_order if k != key)
            return _BlockBundle(nb, nn, no) if no else self
        nb[key] = self.blocks[key][:, keep] * col_weights[None, keep]
        nn[key] = [nm for nm, m in zip(self.feature_names[key], keep) if m]
        return _BlockBundle(nb, nn, self.block_order)


def _sanitize_blocks(bf: Any, n_rows: int) -> _BlockBundle:
    raw_b: Mapping[str, np.ndarray] = bf.blocks
    raw_n: Mapping[str, list[str]] = getattr(bf, "feature_names", {})
    raw_o: Sequence[str] = getattr(bf, "block_order", tuple(raw_b.keys()))
    order = sorted(
        [k for k in raw_o if k in raw_b and raw_b[k].shape[1] > 0],
        key=lambda k: (_BLOCK_PRIORITY.get(k, 50), list(raw_o).index(k)),
    )
    blocks, fnames = {}, {}
    for k in order:
        arr = np.asarray(raw_b[k], dtype=np.float64)
        blocks[k] = np.ascontiguousarray(np.where(np.isfinite(arr), arr, 0.0))
        nm = list(raw_n.get(k, []))
        fnames[k] = nm if len(nm) == arr.shape[1] else [f"{k}__{j}" for j in range(arr.shape[1])]
    if not order:
        blocks["manual"], fnames["manual"], order = np.zeros((n_rows, 0), dtype=np.float64), [], ["manual"]
    return _BlockBundle(blocks, fnames, tuple(order))


def _with_encounters(bf: _BlockBundle, view: View) -> _BlockBundle:
    """Replace, including removal of an outer block when an inner view is empty."""
    z = view.values
    if z.shape != (bf.n_rows, len(view.names)) or not np.isfinite(z).all():
        raise ValueError("Malformed encounter feature matrix")
    if "encounter" not in bf.blocks and not view.names:
        return bf
    blocks = dict(bf.blocks)
    names = dict(bf.feature_names)
    blocks.pop("encounter", None)
    names.pop("encounter", None)
    if view.names:
        blocks["encounter"] = z
        names["encounter"] = list(view.names)
    if not blocks:
        # Retain the number of rows for an encounter-only inner split.
        blocks["manual"] = np.zeros((bf.n_rows, 0))
        names["manual"] = []
    order = tuple(sorted(blocks, key=lambda k: _BLOCK_PRIORITY.get(k, 50)))
    return _BlockBundle(blocks, names, order)


def _with_modality_presence(bf: _BlockBundle, view: ModalityPresenceView) -> _BlockBundle:
    """Attach or replace fold-local compact modality-presence block without mutating inputs."""
    z = view.values
    if z.shape != (bf.n_rows, len(view.names)) or not np.isfinite(z).all():
        raise ValueError("Malformed modality_presence feature matrix")
    if "modality_presence" not in bf.blocks and not view.names:
        return bf
    blocks = dict(bf.blocks)
    names = dict(bf.feature_names)
    blocks.pop("modality_presence", None)
    names.pop("modality_presence", None)
    if view.names:
        blocks["modality_presence"] = z
        names["modality_presence"] = list(view.names)
    if not blocks:
        blocks["manual"] = np.zeros((bf.n_rows, 0))
        names["manual"] = []
    order = tuple(sorted(blocks, key=lambda k: _BLOCK_PRIORITY.get(k, 50)))
    return _BlockBundle(blocks, names, order)


def _with_selected_manual(
    bf: _BlockBundle, raw: np.ndarray, names: Sequence[str], keep: np.ndarray,
) -> _BlockBundle:
    """Select from the original manual block, even if a parent had fewer columns."""
    if len(raw) != bf.n_rows or raw.shape[1] != len(names) or keep.shape != (len(names),):
        raise ValueError("Inconsistent manual feature dimensions")
    if "manual" not in bf.blocks or not np.any(keep):
        raise ValueError("Missing manual features after screening")
    return _BlockBundle(
        {**bf.blocks, "manual": np.ascontiguousarray(raw[:, keep])},
        {**bf.feature_names, "manual": [name for name, use in zip(names, keep, strict=True) if use]},
        bf.block_order,
    )


def _join_support(manual: np.ndarray | None, extra: np.ndarray) -> np.ndarray:
    # For the continuous tree path only. Discrete comparisons must not
    # coerce integer categories to floating point or change float precision.
    return np.column_stack((manual, extra)) if manual is not None else extra


def _support_columns(
    ctx: np.ndarray | None, query: np.ndarray | None,
    extra: tuple[np.ndarray, np.ndarray] | None,
):
    j = 0
    for x, q in ((ctx, query), *((extra,) if extra is not None else ())):
        if x is not None:
            for k in range(x.shape[1]):
                yield j, x[:, k], q[:, k] if q is not None else None
                j += 1


def _attach_single_num_km_block(
    bf: _BlockBundle,
    Z_val: np.ndarray,
    val_names: Sequence[str],
    Z_cad: np.ndarray,
    cad_names: Sequence[str],
    *,
    include_cadence: bool = True,
) -> _BlockBundle:
    """Attach a single split's NumKM value block and optional cadence additions without mutating inputs."""
    has_val = Z_val.shape[1] > 0
    has_cad = bool(include_cadence) and Z_cad.shape[1] > 0
    if not has_val and not has_cad:
        return bf
    nb = dict(bf.blocks)
    nn = {k: list(v) for k, v in bf.feature_names.items()}
    order_list = list(bf.block_order)
    if has_val:
        nb["text_num_neural"] = np.ascontiguousarray(
            np.where(np.isfinite(Z_val), Z_val, 0.0), dtype=np.float64
        )
        nn["text_num_neural"] = list(val_names)
        if "text_num_neural" not in order_list:
            order_list.append("text_num_neural")
    if has_cad:
        cad_clean = np.ascontiguousarray(
            np.where(np.isfinite(Z_cad), Z_cad, 0.0), dtype=np.float64
        )
        if "cadence" in nb and nb["cadence"].shape[1] > 0:
            nb["cadence"] = np.ascontiguousarray(
                np.hstack([nb["cadence"], cad_clean]), dtype=np.float64
            )
            nn["cadence"] = list(nn.get("cadence", [])) + list(cad_names)
        else:
            nb["cadence"] = cad_clean
            nn["cadence"] = list(cad_names)
            if "cadence" not in order_list:
                order_list.append("cadence")
    sorted_order = tuple(
        sorted(
            [k for k in order_list if k in nb and nb[k].shape[1] > 0],
            key=lambda k: (_BLOCK_PRIORITY.get(k, 50), order_list.index(k)),
        )
    )
    if not sorted_order:
        return bf
    return _BlockBundle(nb, nn, sorted_order)


def _attach_fold_num_km_to_bundles(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    fn_res: Any,
    *,
    include_cadence: bool = True,
) -> tuple[_BlockBundle, _BlockBundle, _BlockBundle]:
    """Attach fold-local NumKM value block and optional cadence additions without mutating inputs."""
    has_val = fn_res.Z_tr.shape[1] > 0
    has_cad = bool(include_cadence) and fn_res.cad_tr.shape[1] > 0
    if not has_val and not has_cad:
        return bf_tr, bf_va, bf_q

    return (
        _attach_single_num_km_block(
            bf_tr, fn_res.Z_tr, fn_res.val_names, fn_res.cad_tr, fn_res.cad_names, include_cadence=include_cadence
        ),
        _attach_single_num_km_block(
            bf_va, fn_res.Z_va, fn_res.val_names, fn_res.cad_va, fn_res.cad_names, include_cadence=include_cadence
        ),
        _attach_single_num_km_block(
            bf_q, fn_res.Z_q, fn_res.val_names, fn_res.cad_q, fn_res.cad_names, include_cadence=include_cadence
        ),
    )


def _attach_single_mil_block(
    bf: _BlockBundle,
    Z_m: np.ndarray | None,
    feature_names: Sequence[str] | None,
    *,
    block_name: str = "neural_mil",
) -> _BlockBundle:
    """Attach a single MIL feature matrix onto a BlockBundle without mutating inputs."""
    if Z_m is None or Z_m.shape[1] == 0 or not feature_names:
        return bf
    nb = dict(bf.blocks)
    nn = {k: list(v) for k, v in bf.feature_names.items()}
    order_list = list(bf.block_order)
    nb[block_name] = np.ascontiguousarray(
        np.where(np.isfinite(Z_m), Z_m, 0.0), dtype=np.float64
    )
    nn[block_name] = list(feature_names)
    if block_name not in order_list:
        order_list.append(block_name)
    return _BlockBundle(nb, nn, tuple(order_list))


_VALID_MIL_INTEGRATION_MODES: frozenset[str] = frozenset(
    {"superlearner", "superlearner_repr", "concat_legacy"}
)


def _extract_mil_sl_preds(
    Z: np.ndarray,
    feature_names: Sequence[str],
    outcome_type: str,
) -> dict[str, np.ndarray]:
    """Extract calibrated prediction columns & bottleneck from raw (unflipped) MIL matrix."""
    idx_map = {nm: i for i, nm in enumerate(feature_names)}
    n = int(Z.shape[0])
    if n == 0 or Z.shape[1] == 0:
        z0 = np.zeros(n, dtype=np.float64)
        return {
            "logit_e": z0,
            "e": np.full(n, 0.5, dtype=np.float64),
            "mu0": z0,
            "mu1": z0,
            "mid": z0,
            "t_diff": z0,
            "eff": z0,
            "b": np.zeros((n, 0), dtype=np.float64),
        }
    le = np.asarray(Z[:, idx_map["mil__logit_e"]], dtype=np.float64) if "mil__logit_e" in idx_map else np.zeros(n)
    pe = np.clip(
        np.asarray(Z[:, idx_map["mil__prob_e"]], dtype=np.float64) if "mil__prob_e" in idx_map else expit(le),
        1e-5,
        1.0 - 1e-5,
    )
    m0 = np.asarray(Z[:, idx_map["mil__mu0"]], dtype=np.float64) if "mil__mu0" in idx_map else np.zeros(n)
    m1 = np.asarray(Z[:, idx_map["mil__mu1"]], dtype=np.float64) if "mil__mu1" in idx_map else np.zeros(n)
    if outcome_type == "binary":
        m0 = np.clip(m0, 1e-5, 1.0 - 1e-5)
        m1 = np.clip(m1, 1e-5, 1.0 - 1e-5)
    elif outcome_type == "rmst":
        m0 = np.clip(m0, 0.0, 1.0)
        m1 = np.clip(m1, 0.0, 1.0)
    eff = np.asarray(Z[:, idx_map["mil__eff_cate"]], dtype=np.float64) if "mil__eff_cate" in idx_map else np.zeros(n)
    b_cols = [i for i, nm in enumerate(feature_names) if nm.startswith("mil__b")]
    b_mat = np.asarray(Z[:, b_cols], dtype=np.float64) if b_cols else np.zeros((n, 0), dtype=np.float64)
    return {
        "logit_e": np.where(np.isfinite(le), le, 0.0),
        "e": np.where(np.isfinite(pe), pe, 0.5),
        "mu0": np.where(np.isfinite(m0), m0, 0.0),
        "mu1": np.where(np.isfinite(m1), m1, 0.0),
        "mid": np.where(np.isfinite(0.5 * (m0 + m1)), 0.5 * (m0 + m1), 0.0),
        "t_diff": np.where(np.isfinite(m1 - m0), m1 - m0, 0.0),
        "eff": np.where(np.isfinite(eff), eff, 0.0),
        "b": np.where(np.isfinite(b_mat), b_mat, 0.0),
    }


def _fit_mil_repr_projector(
    Z_tr: np.ndarray,
    feature_names: Sequence[str],
    outcome_type: str,
    *,
    max_dim: int = 6,
) -> dict[str, Any] | None:
    """Fit strictly training-local swap-symmetric orthogonalized SVD projector on MIL bottleneck b.

    Projects ``b00..b15`` orthogonally off the swap-invariant linear span of
    ``[1, 0.5*(mu0+mu1), logit_e, mu1-mu0, eff_cate]`` so ``neural_mil_repr`` carries strictly
    residual multi-concept representation without duplicating calibrated predictions, and is
    algebraically invariant to ``A <-> 1 - A`` to machine precision.
    """
    p_tr = _extract_mil_sl_preds(Z_tr, feature_names, outcome_type)
    B_tr = p_tr["b"]
    n_tr, d_b = B_tr.shape
    k_req = max(0, min(int(max_dim), d_b, 6))
    if n_tr < 12 or d_b == 0 or k_req == 0:
        return None

    # Exact swap-symmetric basis: even cols [1, mid] and odd cols [logit_e, t_diff, eff]
    raw_cols = [p_tr["mid"], p_tr["logit_e"], p_tr["t_diff"], p_tr["eff"]]
    # Center ONLY even cols (odd cols must stay zero-centered around 0 so sign-flip D is exact!)
    even_mu = float(np.mean(raw_cols[0]))
    even_sd = max(float(np.std(raw_cols[0] - even_mu)), 1e-8)
    odd_sds = [max(float(np.sqrt(np.mean(c * c))), 1e-8) for c in raw_cols[1:]]
    G_tr = np.column_stack(
        [
            np.ones(n_tr, dtype=np.float64),
            np.clip((raw_cols[0] - even_mu) / even_sd, -10.0, 10.0),
            np.clip(raw_cols[1] / odd_sds[0], -10.0, 10.0),
            np.clip(raw_cols[2] / odd_sds[1], -10.0, 10.0),
            np.clip(raw_cols[3] / odd_sds[2], -10.0, 10.0),
        ]
    )
    GtG = G_tr.T @ G_tr + 1e-4 * np.eye(G_tr.shape[1], dtype=np.float64)
    beta = np.linalg.solve(GtG, G_tr.T @ B_tr)
    R_tr = B_tr - G_tr @ beta
    r_mu = np.mean(R_tr, axis=0)
    Rc = R_tr - r_mu[None, :]
    evals, evecs = np.linalg.eigh(Rc.T @ Rc)
    ord_e = np.argsort(evals)[::-1]
    keep = [int(j) for j in ord_e if float(evals[j]) > 1e-10][:k_req]
    if not keep:
        return None
    V = evecs[:, keep].copy()
    for j in range(V.shape[1]):
        m_i = int(np.argmax(np.abs(V[:, j])))
        if V[m_i, j] < 0.0:
            V[:, j] *= -1.0
    S_tr = Rc @ V
    s_mu = np.mean(S_tr, axis=0)
    s_std = np.std(S_tr, axis=0)
    s_rms = float(np.sqrt(np.mean(s_std * s_std)))
    if s_rms <= 1e-10:
        return None
    return {
        "feature_names": list(feature_names),
        "outcome_type": str(outcome_type),
        "even_mu": even_mu,
        "even_sd": even_sd,
        "odd_sds": odd_sds,
        "beta": beta,
        "r_mu": r_mu,
        "V": V,
        "s_mu": s_mu,
        "s_rms": s_rms,
        "out_names": [f"mil_repr__pc_{j:02d}" for j in range(V.shape[1])],
    }


def _apply_mil_repr_projector(Z: np.ndarray, proj: Mapping[str, Any] | None) -> tuple[np.ndarray, list[str]]:
    if proj is None or Z is None or Z.shape[0] == 0:
        return np.zeros((0 if Z is None else int(Z.shape[0]), 0), dtype=np.float64), []
    p = _extract_mil_sl_preds(Z, proj["feature_names"], proj["outcome_type"])
    B = p["b"]
    n = int(B.shape[0])
    odd_sds = proj["odd_sds"]
    G = np.column_stack(
        [
            np.ones(n, dtype=np.float64),
            np.clip((p["mid"] - float(proj["even_mu"])) / float(proj["even_sd"]), -10.0, 10.0),
            np.clip(p["logit_e"] / float(odd_sds[0]), -10.0, 10.0),
            np.clip(p["t_diff"] / float(odd_sds[1]), -10.0, 10.0),
            np.clip(p["eff"] / float(odd_sds[2]), -10.0, 10.0),
        ]
    )
    R = B - G @ proj["beta"]
    S = (R - proj["r_mu"][None, :]) @ proj["V"]
    Z_out = np.clip((S - proj["s_mu"][None, :]) / float(proj["s_rms"]), -10.0, 10.0)
    return np.ascontiguousarray(np.where(np.isfinite(Z_out), Z_out, 0.0), dtype=np.float64), list(proj["out_names"])


def _attach_fold_mil_to_bundles(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    mil_res: Any,
) -> tuple[_BlockBundle, _BlockBundle, _BlockBundle]:
    """Attach strictly fold-local narrow MIL bottleneck block without mutating inputs."""
    if mil_res is None or mil_res.Z_tr.shape[1] == 0:
        return bf_tr, bf_va, bf_q
    fnames = list(mil_res.feature_names)
    return (
        _attach_single_mil_block(bf_tr, mil_res.Z_tr, fnames),
        _attach_single_mil_block(bf_va, mil_res.Z_va, fnames),
        _attach_single_mil_block(bf_q, mil_res.Z_q, fnames),
    )


_CADENCE_NAME_TOKENS: tuple[str, ...] = (
    "cadence",
    "burst",
    "days_since",
    "recency",
    "visit_count",
    "note_count",
    "n_obs",
    "n_notes",
    "time_span",
    "__count",
    "__missing",
    "__span",
    "__rate",
    "_miss",
    "_cnt",
)


_CADENCE_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Full ISO-8601 timestamps and explicit dates FIRST (before administrative visit labels)
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}(?:\s+(?:at\s+)?\d{1,2}:\d{2}(?::\d{2})?)?\b"),
    # Pre-index / study day markers (not prose like "day 3 of cycle 4" unless bracketed or pre-index)
    re.compile(r"(?i)\[\s*(?:pre[-\s]?index\s+)?day\s*[+-]?\d+(?:\.\d+)?\s*\]"),
    re.compile(r"(?i)\bpre[-\s]?index\s+day\s*[+-]?\d+(?:\.\d+)?\b"),
    re.compile(r"(?i)(?:^|(?<=\|)\s*)day\s*[+-]?\d+(?:\.\d+)?\s*(?=:|\||$)"),
    # Explicit administrative identifiers ONLY (requires explicit ID/No/#/colon delimiter so
    # ordinary clinical prose like "Patient 68-year-old", "Patient 2+ edema", or "Patient 7.2 mg/dL"
    # is never corrupted!)
    re.compile(
        r"(?i)\b(?:registry|patient|record|case|chart|visit|encounter)\s*"
        r"(?:(?:id|no\.?|number)\s*[:#-]?\s*|[#:]\s*)[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b"
    ),
    re.compile(r"(?i)\b(?:mrn|fin|csn|har)\s*[:#-]?\s*[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b"),
)


def _strip_embedded_cadence_text(text: str) -> str:
    """Strip embedded day/date/visit/registry administrative headers before deduplication."""
    out = str(text or "")
    for pat in _CADENCE_HEADER_PATTERNS:
        out = pat.sub(" ", out)
    # Remove leftover empty header separators like leading/hanging pipes or repeated punctuation
    out = re.sub(r"(?:^|\s)\|+(?:\s|$)", " ", out)
    out = re.sub(r"^\s*[:;.,|/-]+\s*", "", out)
    return " ".join(out.split())


def _strip_cadence_from_study(
    study: FactualStudy, *, strip_embedded_headers: bool = False
) -> FactualStudy:
    """Row-independently strip visit frequency, burst duplicates, note types & raw timestamps.

    Compresses consecutive/duplicate identical clinical states (notes, labs, vitals, PROs)
    into unique ordered state transitions with canonical ordinal days ``-(L-1), ..., 0``,
    making all downstream representations strictly invariant (exact ``0.0``) to synthetic
    burst visits holding clinical values fixed. When ``strip_embedded_headers=True`` (V3.4),
    also strips embedded day markers, dates, visit numbers, and registry/MRN administrative
    headers inside note bodies prior to duplicate collapse.
    """
    if study.histories_ctx is None and study.histories_q is None:
        return study

    def _dedup_series(pts: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
        valid = sorted(
            [(float(d), float(v)) for d, v in pts if math.isfinite(float(d)) and math.isfinite(float(v)) and float(d) <= 0.0],
            key=lambda x: (x[0], x[1]),
        )
        if not valid:
            return ()
        uniq_vals: list[float] = []
        for _, v in valid:
            if not uniq_vals or abs(v - uniq_vals[-1]) > 1e-10:
                uniq_vals.append(v)
        # If every visit held the same value, collapse to single observation at day 0.0
        L = len(uniq_vals)
        return tuple((-float(L - 1 - idx), val) for idx, val in enumerate(uniq_vals))

    def _clean_hist(h: PatientHistory) -> PatientHistory:
        # Notes: pre-index only, sorted by (day, text), collapse consecutive/repeated identical texts
        cleaned_notes: list[tuple[float, str]] = []
        for nt in h.notes or ():
            if not (math.isfinite(float(nt.day)) and float(nt.day) <= 0.0):
                continue
            txt = (
                _strip_embedded_cadence_text(str(nt.text or ""))
                if strip_embedded_headers
                else " ".join(str(nt.text or "").split())
            )
            if txt:
                cleaned_notes.append((float(nt.day), txt))
        raw_notes = sorted(cleaned_notes, key=lambda x: (x[0], x[1]))
        uniq_texts: list[str] = []
        for _, txt in raw_notes:
            if not uniq_texts or txt != uniq_texts[-1]:
                uniq_texts.append(txt)
        Ln = len(uniq_texts)
        new_notes = tuple(
            PatientNote(day=-float(Ln - 1 - idx), note_type="clinical", text=txt)
            for idx, txt in enumerate(uniq_texts)
        )
        new_labs = {k: _dedup_series(v) for k, v in (h.labs or {}).items()}
        new_labs = {k: v for k, v in new_labs.items() if v}
        new_vitals = {k: _dedup_series(v) for k, v in (h.vitals or {}).items()}
        new_vitals = {k: v for k, v in new_vitals.items() if v}
        new_pros = {k: _dedup_series(v) for k, v in (h.pros or {}).items()}
        new_pros = {k: v for k, v in new_pros.items() if v}
        return PatientHistory(
            notes=new_notes, labs=new_labs, vitals=new_vitals, pros=new_pros, encounters=h.encounters
        )

    return FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=tuple(_clean_hist(h) for h in study.histories_ctx) if study.histories_ctx is not None else None,
        histories_q=tuple(_clean_hist(h) for h in study.histories_q) if study.histories_q is not None else None,
        event_time_ctx=study.event_time_ctx,
        event_indicator_ctx=study.event_indicator_ctx,
        rmst_horizon=study.rmst_horizon,
    )


def _strip_cadence_from_bundle(bf: _BlockBundle) -> _BlockBundle:
    """Remove all cadence, temporal-decay, burst, count & utilization columns from every block."""
    nb: dict[str, np.ndarray] = {}
    nn: dict[str, list[str]] = {}
    order: list[str] = []
    for k in bf.block_order:
        if k in ("cadence", "modality_presence", "text_temporal"):
            continue
        arr = bf.blocks[k]
        names = list(bf.feature_names.get(k, [f"{k}__{j}" for j in range(arr.shape[1])]))
        keep = [
            j
            for j, nm in enumerate(names)
            if not any(tok in nm.lower() for tok in _CADENCE_NAME_TOKENS)
        ]
        if keep:
            nb[k] = np.ascontiguousarray(arr[:, keep], dtype=np.float64)
            nn[k] = [names[j] for j in keep]
            order.append(k)
    if not order:
        return _BlockBundle({"manual": np.zeros((bf.n_rows, 0), dtype=np.float64)}, {"manual": []}, ("manual",))
    return _BlockBundle(nb, nn, tuple(order))


def _swap_symmetric_folds(A: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Stratified K-fold split bit-for-bit invariant to treatment swap A -> 1 - A."""
    n = len(A)
    k_eff = max(2, min(int(n_folds), n))
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.full(n, -1, dtype=np.int64)
    p0, p1 = perm[A[perm] == 0], perm[A[perm] == 1]
    folds[p0] = np.arange(len(p0), dtype=np.int64) % k_eff
    folds[p1] = np.arange(len(p1), dtype=np.int64) % k_eff
    if np.any(folds < 0):
        raise RuntimeError("Unassigned rows in _swap_symmetric_folds")
    return folds


def _robust_continuous_scale(y: np.ndarray, *, relative: bool = False) -> tuple[float, float]:
    """Robust (median, IQR/MAD/SD) standardization on a training subset.

    V3.5 only uses the constant fallback for an observed constant. Earlier
    paths also treat raw scales below an absolute threshold as constant.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    loc, raw_sd = float(np.median(y_arr)), float(np.std(y_arr))
    if relative:
        if float(np.max(y_arr)) == float(np.min(y_arr)):
            return loc, 1.0
        if raw_sd == 0.0 or not np.isfinite(raw_sd):
            # Protect the last-resort scale from under/overflow in squares.
            peak = float(np.max(np.abs(y_arr - loc)))
            raw_sd = peak * float(np.std((y_arr - loc) / peak))
    elif raw_sd <= 1e-12:
        return loc, 1.0
    q75, q25 = np.quantile(y_arr, [0.75, 0.25])
    iqr_sd = float(q75 - q25) / _IQR_TO_SD
    if iqr_sd > 1e-8 * raw_sd:
        return loc, iqr_sd
    mad_sd = float(np.median(np.abs(y_arr - loc))) * _MAD_TO_SD
    return (loc, mad_sd) if mad_sd > 1e-8 * raw_sd else (loc, raw_sd)


def _robust_spread(x: np.ndarray) -> float:
    return max(_robust_continuous_scale(x)[1], 1e-8)


def _auxiliary_clip(a: np.ndarray, *, small_n_floor: bool = False) -> float:
    """Apply the pipeline's overlap floor to one training source."""
    counts = np.bincount(np.asarray(a, dtype=np.int64), minlength=2)
    p_min = float(np.min(counts)) / max(len(a), 1)
    clip_val = max(0.005, min(0.015, 0.10 * p_min, 0.5 / math.sqrt(max(len(a), 1))))
    if small_n_floor and (len(a) < 50 or int(np.min(counts)) < 20):
        clip_val = max(clip_val, 0.10)
    return clip_val


def _auxiliary_partition(folds: np.ndarray) -> np.ndarray:
    """Keep the supplied partition unless stratification left a half empty."""
    if len(folds) < 2:
        raise ValueError("At least two training rows are needed for auxiliary cross-fitting")
    if len(np.unique(folds)) == 1:
        return np.arange(len(folds), dtype=np.int64) % 2
    return folds


def _auxiliary_arm_means(a: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tiny-cell fallback computed exclusively from each scored half's complement."""
    mu = [np.full(len(a), np.nan), np.full(len(a), np.nan)]
    for group in np.unique(folds):
        source = folds != group
        for arm in (0, 1):
            sel = source & (a == arm)
            mu[arm][~source] = np.mean(y[sel if np.any(sel) else source])
    return mu[0], mu[1]


def _binary_col_mask(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized binary-column detection + sign-canonicalization flip mask."""
    p = X.shape[1]
    is_bin, flips = np.zeros(p, dtype=bool), np.ones(p, dtype=np.float64)
    if p == 0 or X.shape[0] == 0:
        return is_bin, flips
    cmin, cmax = np.min(X, axis=0), np.max(X, axis=0)
    is_bin = np.all(
        (np.abs(X - cmin[None, :]) < 1e-7) | (np.abs(X - cmax[None, :]) < 1e-7),
        axis=0,
    )
    if np.any(is_bin):
        bin_idx = np.flatnonzero(is_bin)
        span = cmax[bin_idx] - cmin[bin_idx]
        frac_hi = np.mean(np.abs(X[:, bin_idx] - cmax[None, bin_idx]) < 1e-7, axis=0)
        flips[bin_idx] = np.where((span > 1e-7) & (frac_hi > 0.5 + 1e-12), -1.0, 1.0)
        if _R9_CANON_GRAM_TIEBREAK.get() and p >= 2 and X.shape[0] >= 4:
            exact_half = (span > 1e-7) & (np.abs(frac_hi - 0.5) <= 1e-12)
            if np.any(exact_half):
                # Canonicalize exact 50/50 binary splits using the sign of their dot product
                # with the even row-energy sum_{k != j} u_{ik}^2 (exact col-perm, row-order,
                # continuous sign-flip, and binary 1-x flip invariant!).
                Xc = X - np.mean(X, axis=0, keepdims=True)
                sd_all = np.std(Xc, axis=0)
                ok_all = np.isfinite(sd_all) & (sd_all > 1e-8)
                U2 = np.divide(Xc, np.where(ok_all, sd_all, 1.0)[None, :], out=np.zeros_like(Xc), where=ok_all[None, :]) ** 2
                tot_u2 = np.sum(U2, axis=1)
                for local_k in np.flatnonzero(exact_half):
                    j = int(bin_idx[local_k])
                    row_e = tot_u2 - U2[:, j]
                    if float(np.dot(Xc[:, j], row_e)) < -1e-12:
                        flips[j] = -1.0
    return is_bin, flips


_R9_CANON_GRAM_TIEBREAK: ContextVar[bool] = ContextVar("_R9_CANON_GRAM_TIEBREAK", default=False)


def _with_r9_canon_tiebreak(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Guaranteed try/finally ContextVar guard for R9 canonical tie-break & narrow-manual protection (P2-01)."""

    @wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        tok = _R9_CANON_GRAM_TIEBREAK.set(bool(kwargs.get("use_r9_nonlinear_screen", False)))
        try:
            return fn(*args, **kwargs)
        finally:
            _R9_CANON_GRAM_TIEBREAK.reset(tok)

    return _wrapped


def _select_tie_safe_groups(
    ordered_items: Sequence[tuple[Any, Any]],
    cap: int,
    *,
    max_first_class: int | None = None,
) -> list[Any]:
    """Select prefix of complete equivalence classes up to ``cap`` without ever splitting a tied class (P0-05).

    ``ordered_items`` is a sequence of ``(equiv_key, payload)`` already sorted by ``equiv_key``.
    If a tied equivalence class straddles ``cap``, the entire straddling class is excluded cleanly
    (unless nothing has been selected yet and the class size is within ``max_first_class``).
    """
    if not ordered_items or cap <= 0:
        return []
    first_limit = (2 * int(cap)) if max_first_class is None else int(max_first_class)
    out: list[Any] = []
    i = 0
    m = len(ordered_items)
    while i < m:
        ek = ordered_items[i][0]
        j = i + 1
        while j < m and ordered_items[j][0] == ek:
            j += 1
        grp_len = j - i
        if len(out) + grp_len <= int(cap):
            out.extend(ordered_items[k][1] for k in range(i, j))
        elif len(out) == 0 and grp_len <= first_limit:
            out.extend(ordered_items[k][1] for k in range(i, j))
            break
        else:
            break
        i = j
    return out


def _canonical_col_keys(X: np.ndarray, *, sign_canonicalize: bool = False) -> list[tuple[float, ...]]:
    """Vectorized flip- and permutation-invariant tie-break keys on training columns."""
    p = X.shape[1]
    if p == 0:
        return []
    Xu = X * _binary_col_mask(X)[1][None, :] if sign_canonicalize else X
    m1 = np.round(np.mean(Xu, axis=0), 5)
    sd = np.round(np.std(Xu, axis=0), 5)
    ma = np.round(np.mean(np.abs(Xu), axis=0), 5)
    qs = np.round(np.quantile(Xu, [0.25, 0.75], axis=0), 5)
    x2 = Xu * Xu
    m3 = np.round(np.mean(x2 * Xu, axis=0), 5)
    m4 = np.round(np.mean(x2 * x2, axis=0), 5)
    base_keys = [
        (float(m1[j]), float(sd[j]), float(ma[j]), float(qs[0, j]), float(qs[1, j]), float(m3[j]), float(m4[j]))
        for j in range(p)
    ]
    if _R9_CANON_GRAM_TIEBREAK.get() and p >= 2 and X.shape[0] >= 4 and len(set(base_keys)) < p:
        # Break exact marginal ties (e.g., two binary columns with identical prevalence)
        # using column-permutation-, row-order-, and sign-flip-invariant Gram r^2 summaries.
        counts: dict[tuple[float, ...], int] = {}
        for bk in base_keys:
            counts[bk] = counts.get(bk, 0) + 1
        Xc = Xu - np.mean(Xu, axis=0, keepdims=True)
        sd_raw = np.std(Xc, axis=0)
        ok_sd = np.isfinite(sd_raw) & (sd_raw > 1e-8)
        U = np.divide(Xc, np.where(ok_sd, sd_raw, 1.0)[None, :], out=np.zeros_like(Xc), where=ok_sd[None, :])
        inv_n = 1.0 / float(X.shape[0])
        k_top = min(4, p)
        out_keys: list[tuple[float, ...]] = []
        for j, bk in enumerate(base_keys):
            if counts[bk] > 1 and ok_sd[j]:
                r2 = ((U[:, j] @ U) * inv_n) ** 2
                r2[j] = 0.0
                tie = (
                    round(float(np.sum(r2)), 6),
                    round(float(np.max(r2)), 6),
                    round(float(np.sum(r2 * r2)), 6),
                    round(float(np.sum(np.sort(r2)[-k_top:])), 6),
                )
            else:
                tie = (0.0, 0.0, 0.0, 0.0)
            out_keys.append(bk + tie)
        return out_keys
    return base_keys


class _CanonicalFeatureAdapter:
    """Fold-local binary sign canonicalization + permutation-invariant column order."""

    def __init__(self, max_cols: int = 48) -> None:
        self.max_cols = int(max_cols)
        self.keep_idx = np.zeros(0, dtype=np.int64)
        self.col_order = np.zeros(0, dtype=np.int64)
        self.flip_mask = np.zeros(0, dtype=np.float64)

    def fit_transform(self, X: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        n, p = X.shape
        if p == 0:
            self.keep_idx = np.zeros(0, dtype=np.int64)
            self.col_order = np.zeros(0, dtype=np.int64)
            self.flip_mask = np.zeros(0, dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        _, flip_all = _binary_col_mask(X)
        keys_all = _canonical_col_keys(X * flip_all[None, :])
        if p > self.max_cols and scores is not None:
            if _R9_CANON_GRAM_TIEBREAK.get():
                sc_items = sorted(
                    (((-round(float(scores[j]), 7), keys_all[j]), j) for j in range(p)),
                    key=lambda t: t[0],
                )
                chosen = np.asarray(
                    _select_tie_safe_groups(sc_items, self.max_cols, max_first_class=2 * self.max_cols),
                    dtype=np.int64,
                )
            else:
                chosen = np.asarray(
                    sorted(range(p), key=lambda j: (-round(float(scores[j]), 7), keys_all[j]))[: self.max_cols],
                    dtype=np.int64,
                )
        elif p > self.max_cols:
            if _R9_CANON_GRAM_TIEBREAK.get():
                key_items = sorted(((keys_all[j], j) for j in range(p)), key=lambda t: t[0])
                chosen = np.asarray(
                    _select_tie_safe_groups(key_items, self.max_cols, max_first_class=2 * self.max_cols),
                    dtype=np.int64,
                )
            else:
                chosen = np.asarray(
                    sorted(range(p), key=lambda j: keys_all[j])[: self.max_cols],
                    dtype=np.int64,
                )
        else:
            chosen = np.arange(p, dtype=np.int64)
        self.keep_idx, self.flip_mask = chosen, flip_all[chosen]
        keys_sel = [keys_all[int(j)] for j in chosen]
        self.col_order = np.asarray(sorted(range(len(chosen)), key=lambda i: keys_sel[i]), dtype=np.int64)
        return np.ascontiguousarray((X[:, chosen] * self.flip_mask[None, :])[:, self.col_order])

    def transform(self, X: np.ndarray) -> np.ndarray:
        if len(self.keep_idx) == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        return np.ascontiguousarray((X[:, self.keep_idx] * self.flip_mask[None, :])[:, self.col_order])


def _univariate_t_scores(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 3:
        return np.zeros(p, dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws = float(np.sum(w))
    prod = (w * (y - float((w @ y) / ws)))[:, None] * (X - ((w @ X) / ws)[None, :])
    return np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)


def _chi2_df_to_chi2_1(stat: float, df: int) -> float:
    """Map a df-degree-of-freedom chi2 statistic to its exact 1-df equivalent (zero null inflation)."""
    if not math.isfinite(stat) or stat <= 0.0:
        return 0.0
    log_sf = float(sp_stats.chi2.logsf(stat, df=df))
    if not math.isfinite(log_sf) or log_sf >= -1e-12:
        return 0.0
    if log_sf > -680.0:
        p_val = math.exp(log_sf)
        q1 = float(sp_stats.chi2.isf(p_val, df=1))
        return q1 if math.isfinite(q1) and q1 > 0.0 else 0.0
    two_neg = -2.0 * log_sf
    return max(0.0, two_neg - math.log(max(two_neg, 1.0)))


def _f_df_to_chi2_1(f_stat: float, df1: int, df2: int) -> float:
    """Map an exact finite-sample F(df1, df2) statistic to its 1-df chi2 equivalent (P1-08)."""
    if not math.isfinite(f_stat) or f_stat <= 0.0 or df1 <= 0 or df2 <= 0:
        return 0.0
    log_sf = float(sp_stats.f.logsf(f_stat, dfn=df1, dfd=df2))
    if not math.isfinite(log_sf) or log_sf >= -1e-12:
        return 0.0
    if log_sf > -680.0:
        p_val = math.exp(log_sf)
        q1 = float(sp_stats.chi2.isf(p_val, df=1))
        return q1 if math.isfinite(q1) and q1 > 0.0 else 0.0
    two_neg = -2.0 * log_sf
    return max(0.0, two_neg - math.log(max(two_neg, 1.0)))


def _harmonic_1d_marginal_scores(X: np.ndarray, y: np.ndarray, *, n_harm: int = 4) -> np.ndarray:
    """Rank-based orthogonal harmonic 1D nonlinear marginal screen (F-calibrated under Gaussian fixed design).

    Uses tie-aware mid-ranks mapped to u in [-1, 1] so u(-x) = -u(x) exactly, giving exact
    row-order, column-permutation, sign-flip, monotone-transform, and affine-y invariance.
    Uses numerical rank qualification and exact finite-sample F-to-chi2_1 mapping (P1-08).
    """
    n, p = X.shape
    if p == 0 or n < 40:
        return np.zeros(p, dtype=np.float64)
    yc = y - float(np.mean(y))
    yn = float(np.linalg.norm(yc))
    if not math.isfinite(yn) or yn < 1e-12:
        return np.zeros(p, dtype=np.float64)
    yu = yc / yn
    out = np.zeros(p, dtype=np.float64)
    ks = np.arange(1, int(n_harm) + 1, dtype=np.float64)
    inv_nm1 = 2.0 / float(max(n - 1, 1))
    for j in range(p):
        col = X[:, j]
        if not np.all(np.isfinite(col)):
            continue
        if len(np.unique(col)) < 12:
            continue
        rk = sp_stats.rankdata(col, method="average")
        u = (rk - 1.0) * inv_nm1 - 1.0
        ang = math.pi * u[:, None] * ks[None, :]
        H = np.hstack((np.sin(ang), np.cos(ang)))
        H -= np.mean(H, axis=0, keepdims=True)
        G = H.T @ H
        G = 0.5 * (G + G.T)
        try:
            ev, U_g = np.linalg.eigh(G)
        except np.linalg.LinAlgError:
            continue
        max_ev = float(ev[-1]) if ev.size else 0.0
        if not math.isfinite(max_ev) or max_ev <= 1e-12:
            continue
        keep = ev > 1e-8 * max_ev
        df_eff = int(np.sum(keep))
        if df_eff <= 0 or n - df_eff - 1 <= 0:
            continue
        proj = U_g[:, keep].T @ (H.T @ yu)
        r2 = float(np.clip(np.sum((proj * proj) / ev[keep]), 0.0, 1.0 - 1e-12))
        f_stat = (float(n - df_eff - 1) / float(df_eff)) * (r2 / max(1.0 - r2, 1e-12))
        out[j] = _f_df_to_chi2_1(f_stat, df_eff, n - df_eff - 1)
    return out


def _harmonic_1d_cate_rao_scores(
    X: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    w_prec: np.ndarray | None = None,
    *,
    n_harm: int = 4,
) -> np.ndarray:
    """Rank-based orthogonal harmonic 1D generalized Rao score for non-monotone CATE modifiers.

    Uses the exact D-weighted Schur-complement efficient information matrix
    ``G_eff = H_perp^T D H_perp`` where ``D = diag(w_prec * W_res^2)`` and
    ``H_perp = H - 1 * (1^T D H) / (1^T D 1)``, with numerical rank qualification
    ``df_eff = sum(eig > 1e-8 * max_eig)`` (asymptotic chi2_df -> chi2_1 calibration, P1-08).
    Exact swap symmetry (W_res -> -W_res), affine-y invariance, and sign-flip invariance.
    """
    n, p = X.shape
    if p == 0 or n < 40:
        return np.zeros(p, dtype=np.float64)
    wp = np.ones(n, dtype=np.float64) if w_prec is None else w_prec
    w2 = wp * (W_res * W_res)
    w2s = float(np.sum(w2))
    if not math.isfinite(w2s) or w2s < 1e-12:
        return np.zeros(p, dtype=np.float64)
    e_res = R_res - W_res * float(np.dot(wp * W_res, R_res) / w2s)
    e_var = max(float(np.mean(wp * (e_res * e_res))), 1e-12)
    we = wp * W_res * e_res
    w_norm = w2 / w2s
    out = np.zeros(p, dtype=np.float64)
    ks = np.arange(1, int(n_harm) + 1, dtype=np.float64)
    inv_nm1 = 2.0 / float(max(n - 1, 1))
    for j in range(p):
        col = X[:, j]
        if not np.all(np.isfinite(col)):
            continue
        if len(np.unique(col)) < 12:
            continue
        rk = sp_stats.rankdata(col, method="average")
        u = (rk - 1.0) * inv_nm1 - 1.0
        ang = math.pi * u[:, None] * ks[None, :]
        H = np.hstack((np.sin(ang), np.cos(ang)))
        # Exact D-weighted Schur-complement projection removing constant-CATE nuisance direction
        H_perp = H - (w_norm @ H)[None, :]
        G_eff = (H_perp.T * w2[None, :]) @ H_perp
        G_eff = 0.5 * (G_eff + G_eff.T)
        try:
            ev, U_g = np.linalg.eigh(G_eff)
        except np.linalg.LinAlgError:
            continue
        max_ev = float(ev[-1]) if ev.size else 0.0
        if not math.isfinite(max_ev) or max_ev <= 1e-12:
            continue
        keep = ev > 1e-8 * max_ev
        df_eff = int(np.sum(keep))
        if df_eff <= 0:
            continue
        hw = H_perp.T @ we
        proj = U_g[:, keep].T @ hw
        stat = float(np.sum((proj * proj) / ev[keep])) / e_var
        if math.isfinite(stat) and stat > 0.0:
            out[j] = _chi2_df_to_chi2_1(stat, df=df_eff)
    return out


def _quantile_bin_1d_marginal_scores(X: np.ndarray, y: np.ndarray, *, n_bins: int = 8) -> np.ndarray:
    """Sign-flip-symmetric equal-mass rank-bin ANOVA 1D nonlinear marginal screen.

    Maps the exact finite-sample one-way ANOVA F-statistic
    ``F = ((n - K_occ) / (K_occ - 1)) * R^2 / (1 - R^2)`` (exact under Gaussian fixed design,
    asymptotic otherwise, P1-08) onto its 1-df chi2 tail equivalent.
    """
    n, p = X.shape
    k = int(n_bins)
    if p == 0 or n < max(4 * k, 32):
        return np.zeros(p, dtype=np.float64)
    yc = y - float(np.mean(y))
    yn = float(np.linalg.norm(yc))
    if not math.isfinite(yn) or yn < 1e-12:
        return np.zeros(p, dtype=np.float64)
    yu = yc / yn
    out = np.zeros(p, dtype=np.float64)
    inv_n = float(k) / float(n)

    def _one_dir(col_v: np.ndarray) -> float:
        rk = sp_stats.rankdata(col_v, method="average")
        bins = np.clip(np.floor((rk - 0.5) * inv_n).astype(np.int64), 0, k - 1)
        cnts = np.bincount(bins, minlength=k).astype(np.float64)
        nz = cnts > 0.0
        n_nz = int(np.sum(nz))
        if n_nz < 2 or n - n_nz <= 0:
            return 0.0
        sums = np.bincount(bins, weights=yu, minlength=k)
        r2 = float(np.clip(np.sum((sums[nz] * sums[nz]) / cnts[nz]), 0.0, 1.0 - 1e-12))
        f_stat = (float(n - n_nz) / float(n_nz - 1)) * (r2 / max(1.0 - r2, 1e-12))
        return _f_df_to_chi2_1(f_stat, n_nz - 1, n - n_nz)

    for j in range(p):
        col = X[:, j]
        if not np.all(np.isfinite(col)) or len(np.unique(col)) < k + 2:
            continue
        out[j] = 0.5 * (_one_dir(col) + _one_dir(-col))
    return out


def _quantile_bin_1d_cate_rao_scores(
    X: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    w_prec: np.ndarray | None = None,
    *,
    n_bins: int = 8,
) -> np.ndarray:
    """Sign-flip- & swap-symmetric equal-mass rank-bin 1D asymptotic Rao score for non-monotone CATE modifiers."""
    n, p = X.shape
    k = int(n_bins)
    if p == 0 or n < max(4 * k, 32):
        return np.zeros(p, dtype=np.float64)
    wp = np.ones(n, dtype=np.float64) if w_prec is None else w_prec
    w2 = wp * (W_res * W_res)
    w2s = float(np.sum(w2))
    if not math.isfinite(w2s) or w2s < 1e-12:
        return np.zeros(p, dtype=np.float64)
    e_res = R_res - W_res * float(np.dot(wp * W_res, R_res) / w2s)
    e_var = max(float(np.mean(wp * (e_res * e_res))), 1e-12)
    we = wp * W_res * e_res
    out = np.zeros(p, dtype=np.float64)
    inv_n = float(k) / float(n)

    def _one_dir(col_v: np.ndarray) -> float:
        rk = sp_stats.rankdata(col_v, method="average")
        bins = np.clip(np.floor((rk - 0.5) * inv_n).astype(np.int64), 0, k - 1)
        den = np.bincount(bins, weights=w2, minlength=k)
        nz = den > 1e-12
        n_nz = int(np.sum(nz))
        if n_nz < 2:
            return 0.0
        num = np.bincount(bins, weights=we, minlength=k)
        q_stat = float(np.sum((num[nz] * num[nz]) / den[nz])) / e_var
        return _chi2_df_to_chi2_1(q_stat, df=n_nz - 1)

    for j in range(p):
        col = X[:, j]
        if not np.all(np.isfinite(col)) or len(np.unique(col)) < k + 2:
            continue
        out[j] = 0.5 * (_one_dir(col) + _one_dir(-col))
    return out


def _marginal_relevance_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 5:
        return np.zeros(p, dtype=np.float64)
    yc = y - float(np.mean(y))
    yn = float(np.linalg.norm(yc))
    if yn < 1e-12:
        return np.zeros(p, dtype=np.float64)
    y_u = yc / yn
    Xc = X - np.mean(X, axis=0, keepdims=True)
    X2 = Xc * Xc
    X2 -= np.mean(X2, axis=0, keepdims=True)
    n1, n2 = np.linalg.norm(Xc, axis=0), np.linalg.norm(X2, axis=0)
    r1 = np.divide(Xc.T @ y_u, np.maximum(n1, 1e-12), out=np.zeros(p), where=n1 > 1e-10)
    r2 = np.divide(X2.T @ y_u, np.maximum(n2, 1e-12), out=np.zeros(p), where=n2 > 1e-10)
    return np.maximum(float(n) * (r1 * r1), 0.7 * float(n) * (r2 * r2))


def _cate_rao_scores(
    X: np.ndarray,
    W_res: np.ndarray,
    R_res: np.ndarray,
    w_prec: np.ndarray | None = None,
    *,
    include_quad: bool = True,
) -> np.ndarray:
    n, p = X.shape
    if p == 0 or n < 10:
        return np.zeros(p, dtype=np.float64)
    wp = np.ones(n, dtype=np.float64) if w_prec is None else w_prec
    w2 = wp * (W_res * W_res)
    w2s = float(np.sum(w2))
    if w2s < 1e-12:
        return np.zeros(p, dtype=np.float64)
    e_res = R_res - W_res * float(np.dot(wp * W_res, R_res) / w2s)
    e_var = max(float(np.mean(wp * (e_res * e_res))), 1e-12)
    we = wp * W_res * e_res

    def _sc(B: np.ndarray) -> np.ndarray:
        Bc = B - np.mean(B, axis=0, keepdims=True)
        num, den = Bc.T @ we, e_var * ((Bc * Bc).T @ w2)
        return np.divide(num * num, np.maximum(den, 1e-12), out=np.zeros(p), where=den > 1e-12)

    s1 = _sc(X)
    return np.maximum(s1, 0.7 * _sc(X * X)) if include_quad else s1


def _universal_screen_cols(
    X: np.ndarray,
    scores: np.ndarray,
    *,
    mult: float = 1.5,
    min_k: int = 3,
    max_k: int = 24,
) -> np.ndarray:
    p = len(scores)
    if p == 0:
        return np.zeros(0, dtype=np.int64)
    keys = _canonical_col_keys(X, sign_canonicalize=True)
    k_lo, thr = min(int(min_k), p), float(mult) * math.log(max(p, 2))
    ord_s = sorted(range(p), key=lambda j: (-round(float(scores[j]), 7), keys[j]))
    above = [j for j in ord_s if float(scores[j]) >= thr]
    return np.sort(np.asarray(above[: int(max_k)] if len(above) >= k_lo else ord_s[:k_lo], dtype=np.int64))


def _modality_balanced_screen_cols(
    bf: _BlockBundle,
    Xc: np.ndarray,
    primary_scores: np.ndarray,
    *,
    aux_scores: np.ndarray | None = None,
    mult: float = 1.7,
    min_k: int = 4,
    max_k: int = 32,
    dedup_corr: float = 0.97,
    block_cap_overrides: Mapping[str, int] | None = None,
    no_floor_blocks: frozenset[str] = frozenset({"neural_mil_repr"}),
    protect_narrow_manual: bool = False,
) -> np.ndarray:
    """Permutation-, flip-, & block-crowding-safe multimodal column screening (ZERO 3-way index scan).

    Allocates a per-modality diversity floor & cap across active compact blocks while deduplicating
    nearly collinear columns (|r| >= dedup_corr) in canonical tie-broken order, and optionally
    reserves slots for high-signal auxiliary (prognostic) covariates so nonlinear learners retain
    cross-modal modifiers without any single wide block crowding out other modalities.
    """
    p = int(Xc.shape[1])
    if p == 0:
        return np.zeros(0, dtype=np.int64)
    if p <= int(max_k):
        return np.arange(p, dtype=np.int64)

    keys = _canonical_col_keys(Xc, sign_canonicalize=True)
    Xc_c = Xc - np.mean(Xc, axis=0, keepdims=True)
    norms = np.linalg.norm(Xc_c, axis=0)
    U = np.zeros_like(Xc_c, dtype=np.float64)
    pos_n = norms > 1e-12
    if np.any(pos_n):
        U[:, pos_n] = Xc_c[:, pos_n] / norms[None, pos_n]

    slices = bf.compact_block_slices()
    n_blocks = len(slices)
    thr_pri = float(mult) * math.log(max(p, 2))
    thr_aux = 2.0 * math.log(max(p, 2))
    k_lo = min(int(min_k), p)
    # Single-block high-dimensional tabular studies (e.g., +200 pure-noise covariates) keep a
    # tight universal cap without extra prognostic backfill so noise dimensions never dilute
    # nonlinear learners; multimodal studies (n_blocks >= 2) use the full balanced budget.
    k_hi = min(int(max_k) if n_blocks >= 2 else min(18, int(max_k)), p)
    use_aux = aux_scores is not None and n_blocks >= 2
    aux_reserve = min(8, max(0, k_hi // 4)) if use_aux else 0

    col_to_block: dict[int, str] = {}
    for b_nm, s0, s1 in slices:
        for j in range(s0, min(s1, p)):
            col_to_block[j] = b_nm

    selected: list[int] = []
    sel_set: set[int] = set()
    block_cnt: dict[str, int] = {b_nm: 0 for b_nm, _, _ in slices}
    max_block_cap = max(12, (k_hi * 3) // 8)
    cap_per_block = k_hi if n_blocks <= 1 else max(6, min(max_block_cap, (k_hi * 2) // (n_blocks + 1)))
    r9_manual_protect = bool(protect_narrow_manual or _R9_CANON_GRAM_TIEBREAK.get())
    cap_ovr: dict[str, int] = {
        "neural_mil_repr": 4,
        "modality_presence": min(8, max(4, k_hi // 6)),
    }
    if r9_manual_protect and n_blocks >= 2:
        for b_nm, s0, s1 in slices:
            if b_nm == "manual":
                w_man = min(s1, p) - s0
                if 0 < w_man <= 32:
                    cap_ovr["manual"] = max(cap_per_block, min(w_man, 16))
                break
    if block_cap_overrides:
        cap_ovr.update({str(k): int(v) for k, v in block_cap_overrides.items()})

    def _try_add(j: int, *, respect_cap: bool = True, check_dedup: bool = True) -> bool:
        if j in sel_set or len(selected) >= k_hi:
            return False
        b_nm = col_to_block.get(j, "__other__")
        b_cap = cap_ovr.get(b_nm, cap_per_block)
        if respect_cap and n_blocks >= 2 and block_cnt.get(b_nm, 0) >= b_cap:
            return False
        if check_dedup and selected and pos_n[j]:
            # Compare against already selected unit-norm columns in canonical order
            dots = np.abs(U[:, selected].T @ U[:, j])
            if float(np.max(dots)) >= float(dedup_corr):
                return False
        selected.append(j)
        sel_set.add(j)
        block_cnt[b_nm] = block_cnt.get(b_nm, 0) + 1
        return True

    # Pass 1 (Multimodal diversity floor when >= 2 compact blocks are active)
    if n_blocks >= 2:
        floor_b = max(2, min(6 if k_hi >= 48 else 4, k_hi // max(n_blocks + 1, 2)))
        comb_sc = (
            np.maximum(primary_scores, 0.5 * aux_scores)
            if aux_scores is not None
            else primary_scores
        )
        for b_nm, s0, s1 in slices:
            if b_nm in no_floor_blocks:
                continue
            b_cols = [j for j in range(s0, min(s1, p))]
            b_ord = sorted(b_cols, key=lambda j: (-round(float(comb_sc[j]), 7), keys[j]))
            # Symmetric multimodal diversity floor (bare V35_BASE bit-exact with M1j c8370880, P0-04).
            # In Round 9 mode, auxiliary missingness-indicator block ``modality_presence`` enters
            # only when clearing signal (b_min_uncond = 0) so MCAR cohorts never dilute max_k = 32
            # nonlinear screens while MNAR missingness retains full floor & Pass-2 priority.
            if r9_manual_protect and b_nm == "modality_presence":
                b_floor_eff = floor_b
                b_min_uncond = 0
            elif r9_manual_protect and k_hi >= 48 and b_nm == "manual" and 0 < len(b_cols) <= 32:
                b_floor_eff = min(len(b_cols), 16)
                b_min_uncond = min(len(b_cols), 12)
            elif k_hi >= 48 and len(b_cols) <= 16:
                b_floor_eff = min(12, len(b_cols))
                b_min_uncond = b_floor_eff
            else:
                b_floor_eff = floor_b
                b_min_uncond = 2
            added_b = 0
            for j in b_ord:
                if added_b >= b_floor_eff:
                    break
                if added_b < b_min_uncond or float(comb_sc[j]) >= 0.5 * thr_pri:
                    if _try_add(j, respect_cap=True, check_dedup=True):
                        added_b += 1

    # Pass 2 (Global high-signal primary features respecting per-block cap)
    ord_pri = sorted(range(p), key=lambda j: (-round(float(primary_scores[j]), 7), keys[j]))
    pri_limit = max(len(selected), k_hi - aux_reserve)
    for j in ord_pri:
        if len(selected) >= pri_limit:
            break
        if float(primary_scores[j]) < thr_pri:
            break
        _try_add(j, respect_cap=True, check_dedup=True)

    # Pass 3 (Prognostic/outcome-augmented features clearing universal threshold)
    if use_aux and aux_scores is not None and len(selected) < k_hi:
        ord_aux = sorted(range(p), key=lambda j: (-round(float(aux_scores[j]), 7), keys[j]))
        for j in ord_aux:
            if len(selected) >= k_hi:
                break
            if float(aux_scores[j]) < thr_aux:
                break
            _try_add(j, respect_cap=True, check_dedup=True)

    # Pass 4 (Remaining above-threshold primary features, then min_k backfill)
    if len(selected) < k_hi:
        for j in ord_pri:
            if len(selected) >= k_hi:
                break
            if float(primary_scores[j]) < thr_pri:
                break
            _try_add(j, respect_cap=True, check_dedup=True)
    if len(selected) < k_lo:
        for j in ord_pri:
            if len(selected) >= k_lo:
                break
            _try_add(j, respect_cap=False, check_dedup=True)
    if len(selected) < k_lo:
        for j in ord_pri:
            if len(selected) >= k_lo:
                break
            _try_add(j, respect_cap=False, check_dedup=False)

    return np.sort(np.asarray(selected, dtype=np.int64))


def _smooth_ard_weights(scores: np.ndarray) -> np.ndarray:
    p = len(scores)
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    s = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    js = np.maximum(1.0 - (1.4 * math.log(max(p, 2))) / np.maximum(s, 1e-12), 0.0)
    sig = float(np.sum(js))
    if sig <= 1e-6:
        w = 1.0 + 0.35 * np.sqrt(s)
        return w / float(np.sum(w))
    floor = min(0.25, 2.0 / (float(p) + 2.0))
    w = (1.0 - floor) * (js / sig) + floor * (1.0 / float(p))
    return w / float(np.sum(w))


# ---------------------------------------------------------------------------
# 3. Exact Joint Block-Penalized Ridge LOO-CV (ALL p_0, ALL Correlations)
# ---------------------------------------------------------------------------


def _fit_ridge_loocv_single(
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    allow_null: bool = True,
    n_grid: int = 15,
) -> tuple[float, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Exact weighted LOO-CV Ridge with unpenalized intercept."""
    n, p = X.shape
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws, sw = float(np.sum(w)), np.sqrt(w)
    y_mean = float((w @ y) / ws)
    yc, h0 = (y - y_mean) * sw, w / ws
    null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / ws)
    if p == 0 or float(np.sum(yc * yc)) < 1e-16:
        return y_mean, np.zeros(p, dtype=np.float64), float("inf"), null_loo, np.zeros(n), np.zeros(n)

    col_map: np.ndarray | None = None
    X_use = X
    if p > n and n > 1200 and p > 1200:
        sc = _univariate_t_scores(X, y, sample_weight=w)
        col_map = np.sort(np.argsort(-np.round(sc, 8), kind="mergesort")[: min(p, 512)])
        X_use = X[:, col_map]
    x_mean = (w @ X_use) / ws
    Xc = (X_use - x_mean[None, :]) * sw[:, None]
    lam_grid = np.geomspace(1e-2, 1e5, n_grid) * max(ws / max(n, 1), 1e-6)
    best_loo, best_lam = (null_loo if allow_null else float("inf")), float("inf")

    dual = n < X_use.shape[1] and n <= 1200
    evals, eigv = np.linalg.eigh((Xc @ Xc.T) if dual else (Xc.T @ Xc))
    evals = np.maximum(evals, 0.0)
    B = eigv if dual else (Xc @ eigv)
    bty, B2 = B.T @ yc, B * B
    for lam in lam_grid:
        filt = (evals / (evals + lam)) if dual else (1.0 / (evals + lam))
        h_tot = np.clip(h0 + B2 @ filt, 0.0, 1.0 - 1e-6)
        loo = float(np.sum(((yc - B @ (filt * bty)) / (1.0 - h_tot)) ** 2) / ws)
        if loo < best_loo:
            best_loo, best_lam = loo, float(lam)
    if not np.isfinite(best_lam):
        return y_mean, np.zeros(p, dtype=np.float64), float("inf"), null_loo, np.zeros(n), np.zeros(n)
    inv_d = 1.0 / (evals + best_lam)
    filt = (evals * inv_d) if dual else inv_d
    h_f, yhat = B2 @ filt, B @ (filt * bty)
    coef_use = (Xc.T @ (eigv @ (bty * inv_d))) if dual else (eigv @ (bty * inv_d))
    if col_map is None:
        coef = coef_use
    else:
        coef = np.zeros(p, dtype=np.float64)
        coef[col_map] = coef_use
    return float(y_mean - np.dot(x_mean, coef_use)), coef, best_lam, best_loo, h_f, yhat


@dataclass
class ExactJointBlockRidgeModel:
    """Exact Joint Multi-Block Penalized Ridge with unpenalized intercept.

    For ANY block widths ``p_0, p_1, ...`` and ANY cross-block correlation,
    both the full fit and the exact LOO-CV MSE correspond to the single joint
    minimization::

        min_{b0, beta_m} sum_i w_i (y_i - b0 - sum_m x_{i,m}^T beta_m)^2
                         + sum_m lam_m ||beta_m||_2^2

    so the Sherman-Morrison leave-one-out identity holds to machine precision
    (``< 1e-12``) with zero width cutoff and zero cross-term leverage error.
    """

    block_order: tuple[str, ...]
    intercept: float
    block_means: list[np.ndarray]
    coefs: list[np.ndarray]
    lambdas: list[float]
    loo_mse: float
    train_loo_pred: np.ndarray | None = None

    def _centered_blocks(self, bf: _BlockBundle) -> list[np.ndarray]:
        return [
            bf.blocks[key] - self.block_means[m][None, :]
            for m, key in enumerate(self.block_order)
        ]

    def predict(self, bf: _BlockBundle) -> np.ndarray:
        pred = np.full(bf.n_rows, self.intercept, dtype=np.float64)
        for m, Bm_c in enumerate(self._centered_blocks(bf)):
            if np.isfinite(self.lambdas[m]) and self.coefs[m].size > 0:
                pred = pred + _row_indep_matvec(Bm_c, self.coefs[m])
        return pred

    def build_scaled_matrix(self, bf: _BlockBundle) -> tuple[np.ndarray, float]:
        active = [lam for lam in self.lambdas if np.isfinite(lam) and lam > 0.0]
        cent = self._centered_blocks(bf)
        if not active:
            return np.ascontiguousarray(cent[0]), 10.0
        lam_ref = min(active)
        parts = [
            Bm_c * math.sqrt(max(lam_ref / max(self.lambdas[m], 1e-8), 1e-6))
            for m, Bm_c in enumerate(cent)
            if np.isfinite(self.lambdas[m]) and Bm_c.shape[1] > 0
        ]
        if not parts:
            return np.zeros((bf.n_rows, 0), dtype=np.float64), lam_ref
        return np.ascontiguousarray(parts[0] if len(parts) == 1 else np.hstack(parts)), lam_ref


def eval_exact_joint_block_ridge_loo(
    B_w: Sequence[np.ndarray],
    lambdas: Sequence[float],
    yc: np.ndarray,
    h0: np.ndarray,
    w_sum: float,
    K_cache: list[np.ndarray | None] | None = None,
) -> tuple[float, list[np.ndarray]]:
    """Exact joint block-penalized ridge LOO-CV MSE & coefficients (primal or dual).

    ``B_w[m]`` are weighted centered blocks ``(X_m - mean_m) * sqrt(w)``,
    ``yc = (y - y_mean) * sqrt(w)``, ``h0 = w / sum(w)``. Because the intercept
    is unpenalized and orthogonal to every centered block, the exact hat
    diagonal of the joint ridge system (including recomputing weighted means on
    every deletion!) is ``h_i = h0_i + diag(X_s (X_s^T X_s + I)^{-1} X_s^T)_i``.
    """
    n = len(yc)
    active = [m for m, lam in enumerate(lambdas) if np.isfinite(lam) and B_w[m].shape[1] > 0]
    coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_w]
    if not active:
        return float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / w_sum), coefs

    p_act = sum(B_w[m].shape[1] for m in active)
    if p_act <= n or p_act <= 1200:
        Xs = np.hstack([B_w[m] / math.sqrt(float(lambdas[m])) for m in active])
        G = Xs.T @ Xs
        G[np.diag_indices_from(G)] += 1.0
        try:
            L, _ = cho_factor(G, lower=True, check_finite=False)
            Z = solve_triangular(L, Xs.T, lower=True, check_finite=False)
            zr = Z @ yc
            yhat = Z.T @ zr
            h_slope = np.sum(Z * Z, axis=0)
            beta_s = solve_triangular(L.T, zr, lower=False, check_finite=False)
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(G)
            inv_d = 1.0 / np.maximum(ev, 1e-12)
            XV = Xs @ V
            xtr = XV.T @ yc
            yhat = XV @ (xtr * inv_d)
            h_slope = (XV * XV) @ inv_d
            beta_s = V @ (xtr * inv_d)
        h_tot = np.clip(h0 + h_slope, 0.0, 1.0 - 1e-12)
        pos = 0
        for m in active:
            pm = B_w[m].shape[1]
            coefs[m] = beta_s[pos : pos + pm] / math.sqrt(float(lambdas[m]))
            pos += pm
        return float(np.sum(((yc - yhat) / (1.0 - h_tot)) ** 2) / w_sum), coefs

    A = np.eye(n, dtype=np.float64)
    for m in active:
        if K_cache is not None:
            if K_cache[m] is None:
                K_cache[m] = B_w[m] @ B_w[m].T
            Km = K_cache[m]
            assert Km is not None
        else:
            Km = B_w[m] @ B_w[m].T
        A += Km / float(lambdas[m])
    try:
        L, _ = cho_factor(A, lower=True, check_finite=False)
        alpha = cho_solve((L, True), yc, check_finite=False)
        Linv = solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
        ainv_diag = np.sum(Linv * Linv, axis=0)
    except np.linalg.LinAlgError:
        ev, U = np.linalg.eigh(A)
        inv_d = 1.0 / np.maximum(ev, 1e-12)
        alpha = U @ (inv_d * (U.T @ yc))
        ainv_diag = (U * U) @ inv_d
    for m in active:
        coefs[m] = (B_w[m].T @ alpha) / float(lambdas[m])
    return float(np.sum((alpha / np.maximum(ainv_diag - h0, 1e-12)) ** 2) / w_sum), coefs


def _coord_select_joint_blocks(
    B_w: list[np.ndarray],
    cand_indices: Sequence[int],
    yc: np.ndarray,
    h0: np.ndarray,
    w_sum: float,
    lam_grid: np.ndarray,
    init_lams: list[float],
    init_loo: float,
    init_coefs: list[np.ndarray],
    tol: float,
) -> tuple[list[float], float, list[np.ndarray]]:
    lams, best_loo, best_coefs = list(init_lams), float(init_loo), list(init_coefs)
    K_cache: list[np.ndarray | None] = [None] * len(B_w)
    for m in cand_indices:
        if B_w[m].shape[1] == 0:
            continue
        cur, bm_loo, bm_lam, bm_all = lams[m], best_loo, lams[m], best_coefs
        for lam in [float("inf")] + [float(x) for x in lam_grid]:
            if lam == cur:
                continue
            trial = list(lams)
            trial[m] = lam
            loo_t, c_t = eval_exact_joint_block_ridge_loo(B_w, trial, yc, h0, w_sum, K_cache)
            req = bm_loo * (1.0 - tol if (not np.isfinite(cur) and np.isfinite(lam)) else 1.0)
            if loo_t < req:
                bm_loo, bm_lam, bm_all = loo_t, lam, c_t
        if bm_lam != cur:
            lams[m], best_loo, best_coefs = bm_lam, bm_loo, bm_all
    return lams, best_loo, best_coefs


def _compute_exact_joint_block_ridge_loo_pred(
    B_w: Sequence[np.ndarray],
    lambdas: Sequence[float],
    y: np.ndarray,
    y_mean: float,
    yc: np.ndarray,
    sw: np.ndarray,
) -> np.ndarray:
    """Conditional fixed-intercept, fixed-penalty ridge-deletion predictions for joint block ridge.

    Holds out observation ``i`` strictly from the conditional ridge slope given fixed ``lambdas``,
    fixed intercept ``y_mean``, and fixed target vector ``y`` (NOT full patient-level
    cross-fitting of upstream Nelson-Aalen residuals, screening, or penalty selection). This
    eliminates both direct in-sample ridge hat-matrix leverage (``+h_ii * y_i``) AND the
    leave-one-out intercept negative-target-copy pathology (``-y_i / (n - 1)`` when all blocks
    are null, which scale-invariant tree/Cox learners otherwise memorize on training folds).
    """
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    active = [m for m, lam in enumerate(lambdas) if np.isfinite(lam) and B_w[m].shape[1] > 0]
    if not active:
        return np.full(n, float(y_mean), dtype=np.float64)
    p_act = sum(B_w[m].shape[1] for m in active)
    if p_act <= n or p_act <= 1200:
        Xs = np.hstack([B_w[m] / math.sqrt(float(lambdas[m])) for m in active])
        G = Xs.T @ Xs
        G[np.diag_indices_from(G)] += 1.0
        try:
            L, _ = cho_factor(G, lower=True, check_finite=False)
            Z = solve_triangular(L, Xs.T, lower=True, check_finite=False)
            yhat = Z.T @ (Z @ yc)
            h_slope = np.sum(Z * Z, axis=0)
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(G)
            inv_d = 1.0 / np.maximum(ev, 1e-12)
            XV = Xs @ V
            yhat = XV @ ((XV.T @ yc) * inv_d)
            h_slope = (XV * XV) @ inv_d
        h_s = np.clip(h_slope, 0.0, 1.0 - 1e-12)
        pred = float(y_mean) + (yhat - h_s * yc) / (np.maximum(sw, 1e-12) * np.maximum(1.0 - h_s, 0.10))
        return np.clip(pred, y_min, y_max)
    A = np.eye(n, dtype=np.float64)
    for m in active:
        A += (B_w[m] @ B_w[m].T) / float(lambdas[m])
    try:
        L, _ = cho_factor(A, lower=True, check_finite=False)
        alpha = cho_solve((L, True), yc, check_finite=False)
        Linv = solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
        ainv_diag = np.sum(Linv * Linv, axis=0)
    except np.linalg.LinAlgError:
        ev, U = np.linalg.eigh(A)
        inv_d = 1.0 / np.maximum(ev, 1e-12)
        alpha = U @ (inv_d * (U.T @ yc))
        ainv_diag = (U * U) @ inv_d
    h_s = np.clip(1.0 - ainv_diag, 0.0, 1.0 - 1e-12)
    yhat = yc - alpha
    pred = float(y_mean) + (yhat - h_s * yc) / (np.maximum(sw, 1e-12) * np.maximum(1.0 - h_s, 0.10))
    return np.clip(pred, y_min, y_max)


def _fit_joint_block_ridge(
    bf: _BlockBundle,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    allow_null_primary: bool = True,
    extra_block_improve_tol: float = 1e-3,
    fixed_lambdas: Sequence[float] | None = None,
    compute_loo_pred: bool = False,
) -> ExactJointBlockRidgeModel:
    """Exact Joint Multi-Block Ridge with exact LOO-CV block selection for ALL p_0."""
    order, n = bf.block_order, bf.n_rows
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws, sw = float(np.sum(w)), np.sqrt(w)
    y_mean = float((w @ y) / ws)
    yc, h0 = (y - y_mean) * sw, w / ws
    scale = max(ws / max(n, 1), 1e-6)

    block_means = [
        (w @ bf.blocks[k]) / ws if bf.blocks[k].shape[1] else np.zeros(0, dtype=np.float64)
        for k in order
    ]
    B_w = [
        (bf.blocks[k] - mu[None, :]) * sw[:, None] if bf.blocks[k].shape[1] else bf.blocks[k]
        for k, mu in zip(order, block_means)
    ]

    def _finish(
        coefs_out: list[np.ndarray], lams_out: list[float], loo_out: float
    ) -> ExactJointBlockRidgeModel:
        loo_p = (
            _compute_exact_joint_block_ridge_loo_pred(B_w, lams_out, y, y_mean, yc, sw)
            if compute_loo_pred
            else None
        )
        return ExactJointBlockRidgeModel(order, y_mean, block_means, coefs_out, lams_out, loo_out, loo_p)

    if fixed_lambdas is not None:
        lams_f = [float(x) for x in fixed_lambdas]
        loo_f, coefs_f = eval_exact_joint_block_ridge_loo(B_w, lams_f, yc, h0, ws)
        return _finish(coefs_f, lams_f, loo_f)

    has_prot = order[0] == "manual" and bf.blocks[order[0]].shape[1] > 0
    if not has_prot and len(order) > 1:
        null_loo = float(np.sum((yc / np.maximum(1.0 - h0, 1e-6)) ** 2) / ws)
        lams = [float("inf")] * len(order)
        coefs = [np.zeros(B.shape[1], dtype=np.float64) for B in B_w]
        standalone = []
        for m in range(len(order)):
            if B_w[m].shape[1] == 0:
                continue
            _, cm, lm, lo, _, _ = _fit_ridge_loocv_single(
                bf.blocks[order[m]], y, sample_weight=w, allow_null=allow_null_primary, n_grid=11
            )
            if np.isfinite(lm) and (lo < null_loo * (1.0 - extra_block_improve_tol) or not allow_null_primary):
                standalone.append((lo, m, lm, cm))
        best_loo = null_loo
        if standalone:
            standalone.sort(key=lambda t: t[0])
            best_loo, b_m, lams[b_m], coefs[b_m] = standalone[0]
            lams, best_loo, coefs = _coord_select_joint_blocks(
                B_w,
                [t[1] for t in standalone[1:5]],
                yc,
                h0,
                ws,
                np.geomspace(0.2, 5e4, 8) * scale,
                lams,
                best_loo,
                coefs,
                extra_block_improve_tol,
            )
        return _finish(coefs, lams, best_loo)

    _, c0, lam0, loo0, _, _ = _fit_ridge_loocv_single(
        bf.blocks[order[0]], y, sample_weight=w, allow_null=allow_null_primary
    )
    if len(order) == 1:
        return _finish([c0], [lam0], loo0)

    init_lams = [lam0] + [float("inf")] * (len(order) - 1)
    init_coefs = [c0] + [np.zeros(B.shape[1], dtype=np.float64) for B in B_w[1:]]
    lams, best_loo, coefs = _coord_select_joint_blocks(
        B_w,
        range(1, len(order)),
        yc,
        h0,
        ws,
        np.geomspace(0.5, 1e5, 8) * scale,
        init_lams,
        loo0,
        init_coefs,
        extra_block_improve_tol,
    )
    return _finish(coefs, lams, best_loo)


def _fit_l2_logistic_exact(
    X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 24, tol: float = 1e-6
) -> tuple[float, np.ndarray]:
    """L2-regularized logistic regression (exact Newton for p <= 128, L-BFGS for wide p)."""
    n, p = X.shape
    y_f = np.asarray(y, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y_f), 1e-4, 1.0 - 1e-4))
    b0 = float(np.log(p_bar / (1.0 - p_bar)))
    if p == 0 or float(np.std(y_f)) < 1e-12:
        return b0, np.zeros(p, dtype=np.float64)
    lam_eff = max(float(lam), 1e-4)
    if p > 128:
        y_int = (y_f > 0.5).astype(np.int64)
        if np.unique(y_int).size < 2:
            return b0, np.zeros(p, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(
                penalty="l2", C=1.0 / lam_eff, solver="lbfgs", max_iter=max(100, max_iter * 6), tol=tol
            ).fit(X, y_int)
        return float(clf.intercept_[0]), np.asarray(clf.coef_[0], dtype=np.float64).copy()

    Xa = np.hstack([np.ones((n, 1), dtype=np.float64), X])
    beta, pen = np.zeros(p + 1, dtype=np.float64), np.full(p + 1, lam_eff, dtype=np.float64)
    beta[0], pen[0] = b0, 1e-8

    def obj(b: np.ndarray) -> float:
        eta = np.clip(Xa @ b, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, eta) - y_f * eta) + 0.5 * np.sum(pen * b * b))

    cur = obj(beta)
    for _ in range(max_iter):
        mu = expit(np.clip(Xa @ beta, -30.0, 30.0))
        grad = Xa.T @ (mu - y_f) + pen * beta
        if float(np.max(np.abs(grad))) < tol:
            break
        H = (Xa * np.maximum(mu * (1.0 - mu), 1e-8)[:, None]).T @ Xa
        H[np.diag_indices_from(H)] += pen
        try:
            step = cho_solve(cho_factor(H, lower=True, check_finite=False), grad, check_finite=False)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        dec = float(np.dot(grad, step))
        if dec <= 0.0:
            break
        ss = 1.0
        while ss >= 1e-6:
            cand = beta - ss * step
            val = obj(cand)
            if np.isfinite(val) and val <= cur - 1e-4 * ss * dec:
                beta, cur = cand, val
                break
            ss *= 0.5
        else:
            break
    return float(beta[0]), beta[1:].copy()


def _fit_l2_logistic_cv(
    X: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray | None,
    lam_grid: tuple[float, ...] = (120.0, 20.0, 4.0, 0.8),
) -> tuple[float, np.ndarray]:
    if X.shape[1] == 0 or float(np.std(y)) < 1e-12:
        return _fit_l2_logistic_exact(X, y, 10.0)
    if inner_folds is None:
        return _fit_l2_logistic_exact(X, y, lam_grid[len(lam_grid) // 2], max_iter=24, tol=1e-5)
    uniq = np.unique(inner_folds)
    best_ll, best_lam = float("inf"), lam_grid[len(lam_grid) // 2]
    if len(uniq) >= 2:
        for lam in lam_grid:
            oof = np.full(len(y), np.nan, dtype=np.float64)
            for k in uniq:
                tr, va = inner_folds != k, inner_folds == k
                b0, w = _fit_l2_logistic_exact(X[tr], y[tr], lam=lam, max_iter=15, tol=1e-4)
                oof[va] = expit(np.clip(b0 + X[va] @ w, -30.0, 30.0))
            ll = _logloss(y, oof)
            if ll < best_ll:
                best_ll, best_lam = ll, lam
    return _fit_l2_logistic_exact(X, y, lam=best_lam, max_iter=28, tol=1e-6)


def _fit_joint_block_logistic(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, ExactJointBlockRidgeModel]:
    jb_m = _fit_joint_block_ridge(bf_tr, y_tr, allow_null_primary=True)
    X_tr_s, lam_ref = jb_m.build_scaled_matrix(bf_tr)
    X_va_s, _ = jb_m.build_scaled_matrix(bf_va)
    X_q_s = jb_m.build_scaled_matrix(bf_q)[0] if bf_q is not None else None
    base = float(np.clip(lam_ref * 0.25, 0.25, 80.0))
    grid = (base * 8.0, base * 2.0, base * 0.5, base * 0.15)

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        b0, w = _fit_l2_logistic_cv(X_tr_s, y_in, inner_folds, lam_grid=grid)
        pv = np.clip(expit(np.clip(b0 + X_va_s @ w, -30.0, 30.0)), _EPS, 1.0 - _EPS)
        pq = (
            np.clip(expit(np.clip(b0 + _row_indep_matvec(X_q_s, w), -30.0, 30.0)), _EPS, 1.0 - _EPS)
            if X_q_s is not None
            else None
        )
        return pv, pq

    p1v, p1q = _one(y_tr)
    if not swap_symmetrize:
        return p1v, p1q, jb_m
    p0v, p0q = _one(1.0 - y_tr)
    pv = 0.5 * (p1v + (1.0 - p0v))
    pq = 0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None
    return pv, pq, jb_m


# ---------------------------------------------------------------------------
# 4. Sparse, Interaction/Spline, ARD & Unscreened Iso-RBF, ExtraTrees, LGB, Huber
# ---------------------------------------------------------------------------


def _fit_sparse_l1_logistic(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    p_bar = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 16 or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], p_bar), (np.full(n_q, p_bar) if X_q is not None else None)
    ad = _CanonicalFeatureAdapter(max_cols=256)
    Xt_tr = ad.fit_transform(X_tr, scores=_univariate_t_scores(X_tr, y_tr))
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None
    uniq = np.unique(inner_folds) if inner_folds is not None else np.zeros(0, dtype=np.int64)
    c_grid = (0.04, 0.20, 0.90)

    def _fit_one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        y_int = (y_in > 0.5).astype(np.int64)
        if np.unique(y_int).size < 2:
            pb = float(np.clip(np.mean(y_in), 1e-4, 1.0 - 1e-4))
            return np.full(X_va.shape[0], pb), (np.full(n_q, pb) if Xt_q is not None else None)
        best_ll, best_cfg = float("inf"), (0.20, False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(uniq) >= 2 and inner_folds is not None:
                for cv in c_grid:
                    oof_raw = np.full(n_tr, np.nan, dtype=np.float64)
                    oof_rel = np.full(n_tr, np.nan, dtype=np.float64)
                    for ik in uniq:
                        itr, iva = inner_folds != ik, inner_folds == ik
                        if np.unique(y_int[itr]).size < 2:
                            oof_raw[iva] = oof_rel[iva] = float(np.mean(y_int[itr]))
                            continue
                        clf = LogisticRegression(
                            penalty="l1", C=cv, solver="liblinear", max_iter=180, tol=1e-4, random_state=0
                        ).fit(Xt_tr[itr], y_int[itr])
                        oof_raw[iva] = clf.predict_proba(Xt_tr[iva])[:, 1]
                        sup = np.where(np.abs(clf.coef_[0]) > 1e-6)[0]
                        if 1 <= len(sup) <= min(36, int(np.sum(itr)) // 4):
                            b0_r, w_r = _fit_l2_logistic_exact(Xt_tr[itr][:, sup], y_in[itr], lam=1.5, max_iter=14, tol=1e-4)
                            oof_rel[iva] = expit(np.clip(b0_r + Xt_tr[iva][:, sup] @ w_r, -30.0, 30.0))
                        else:
                            oof_rel[iva] = oof_raw[iva]
                    for rel_f, oof in ((False, oof_raw), (True, oof_rel)):
                        ll = _logloss(y_in, oof)
                        if ll < best_ll:
                            best_ll, best_cfg = ll, (cv, rel_f)
            clf_f = LogisticRegression(
                penalty="l1", C=best_cfg[0], solver="liblinear", max_iter=350, tol=1e-5, random_state=0
            ).fit(Xt_tr, y_int)
            sup = np.where(np.abs(clf_f.coef_[0]) > 1e-6)[0]
            if best_cfg[1] and 1 <= len(sup) <= min(48, n_tr // 3):
                b0_r, w_r = _fit_l2_logistic_exact(Xt_tr[:, sup], y_in, lam=1.5, max_iter=24, tol=1e-6)
                pv = np.clip(expit(np.clip(b0_r + Xt_va[:, sup] @ w_r, -30.0, 30.0)), _EPS, 1.0 - _EPS)
                pq = (
                    np.clip(expit(np.clip(b0_r + _row_indep_matvec(Xt_q[:, sup], w_r), -30.0, 30.0)), _EPS, 1.0 - _EPS)
                    if Xt_q is not None
                    else None
                )
                return pv, pq
            pv = np.clip(clf_f.predict_proba(Xt_va)[:, 1], _EPS, 1.0 - _EPS)
            pq = (
                np.clip(
                    expit(np.clip(float(clf_f.intercept_[0]) + _row_indep_matvec(Xt_q, clf_f.coef_[0]), -30.0, 30.0)),
                    _EPS,
                    1.0 - _EPS,
                )
                if Xt_q is not None
                else None
            )
            return pv, pq

    p1v, p1q = _fit_one(y_tr)
    if not swap_symmetrize:
        return p1v, p1q
    p0v, p0q = _fit_one(1.0 - y_tr)
    pv = 0.5 * (p1v + (1.0 - p0v))
    pq = 0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None
    return pv, pq


def _fit_js_isis_ridge(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    w: np.ndarray,
    *,
    c_thr: float = 1.35,
    rao_W: np.ndarray | None = None,
    rao_R: np.ndarray | None = None,
    rao_wp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    is_rao = rao_W is not None and rao_R is not None
    if is_rao:
        assert rao_W is not None and rao_R is not None
        wp = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
        w_eff = wp * (rao_W * rao_W)
        ws = max(float(np.sum(w_eff)), 1e-12)
        xm, psi0 = (w_eff @ X_tr) / ws, float(np.dot(wp * rao_W, rao_R) / ws)
        sw_r = np.sqrt(wp)
        Z_all = (X_tr - xm[None, :]) * (sw_r * rao_W)[:, None]
        u_all = sw_r * (rao_R - rao_W * psi0)
        sc1 = _cate_rao_scores(X_tr, rao_W, rao_R, wp, include_quad=False)
    else:
        w_eff, ws = w, max(float(np.sum(w)), 1e-12)
        xm, psi0, sw = (w_eff @ X_tr) / ws, float((w_eff @ y_tr) / ws), np.sqrt(w_eff)
        Z_all, u_all = (X_tr - xm[None, :]) * sw[:, None], (y_tr - psi0) * sw
        sc1 = _univariate_t_scores(X_tr, y_tr, sample_weight=w_eff) ** 2

    thr, keys = c_thr * math.log(max(p, 2)), _canonical_col_keys(X_tr, sign_canonicalize=True)
    lam = max(4.0 * (ws / max(n_tr, 1)), 0.02 * ws)

    def _js_w(sc: np.ndarray) -> np.ndarray:
        wc = np.sqrt(np.maximum(1.0 - thr / np.maximum(sc, 1e-12), 0.0))
        if float(np.max(wc)) <= 1e-6:
            wc = np.zeros(p, dtype=np.float64)
            wc[sorted(range(p), key=lambda j: (-round(float(sc[j]), 7), keys[j]))[: min(2, p)]] = 0.30
        return wc

    w1 = _js_w(sc1)
    act1 = np.where(w1 > 1e-6)[0]
    cb1 = _solve_ridge_system(Z_all[:, act1] * w1[None, act1], u_all, lam)
    res1 = u_all - (Z_all[:, act1] * w1[None, act1]) @ cb1
    if is_rao:
        assert rao_W is not None
        sc2 = _cate_rao_scores(X_tr, rao_W, (res1 / np.maximum(sw_r, 1e-12)) + rao_W * psi0, wp, include_quad=False)
    else:
        sc2 = _univariate_t_scores(X_tr, psi0 + res1 / np.maximum(np.sqrt(w_eff), 1e-12), sample_weight=w_eff) ** 2
    w2 = np.maximum(w1, _js_w(sc2))
    act2 = np.where(w2 > 1e-6)[0]
    coef = np.zeros(p, dtype=np.float64)
    coef[act2] = w2[act2] * _solve_ridge_system(Z_all[:, act2] * w2[None, act2], u_all, lam)
    pt = psi0 + (X_tr - xm[None, :]) @ coef
    pv = psi0 + (X_va - xm[None, :]) @ coef
    pq = (psi0 + _row_indep_matvec(X_q - xm[None, :], coef)) if X_q is not None else None
    return pt, pv, pq


def _fit_sparse_elasticnet(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    sample_weight: np.ndarray | None = None,
    l1_ratio: float = 0.80,
    allow_null: bool = True,
    rao_W: np.ndarray | None = None,
    rao_R: np.ndarray | None = None,
    rao_wp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws = float(np.sum(w))
    y_mean = float((w @ y_tr) / ws)
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, y_mean), np.full(X_va.shape[0], y_mean), (np.full(n_q, y_mean) if X_q is not None else None)

    is_rao = rao_W is not None and rao_R is not None
    sc_init = (
        _cate_rao_scores(X_tr, rao_W, rao_R, rao_wp, include_quad=False)
        if is_rao
        else (_univariate_t_scores(X_tr, y_tr, sample_weight=w) ** 2)
    )
    ad = _CanonicalFeatureAdapter(max_cols=256)
    Xt_tr = ad.fit_transform(X_tr, scores=sc_init if p > 256 else None)
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None
    uniq = np.unique(inner_folds) if inner_folds is not None else np.zeros(0, dtype=np.int64)
    if len(uniq) < 2 or inner_folds is None:
        return _fit_js_isis_ridge(Xt_tr, Xt_va, Xt_q, y_tr, w, c_thr=1.50, rao_W=rao_W, rao_R=rao_R, rao_wp=rao_wp)

    cand_oof, cand_info = [], []
    if allow_null:
        cand_oof.append(np.full(n_tr, y_mean, dtype=np.float64))
        cand_info.append(("null", None))
    for c_thr in (1.35, 1.75):
        oof_js = np.full(n_tr, np.nan, dtype=np.float64)
        for ik in uniq:
            itr, iva = inner_folds != ik, inner_folds == ik
            _, oof_js[iva], _ = _fit_js_isis_ridge(
                Xt_tr[itr],
                Xt_tr[iva],
                None,
                y_tr[itr],
                w[itr],
                c_thr=c_thr,
                rao_W=rao_W[itr] if is_rao else None,
                rao_R=rao_R[itr] if is_rao else None,
                rao_wp=rao_wp[itr] if (is_rao and rao_wp is not None) else None,
            )
        cand_oof.append(oof_js)
        cand_info.append(("js_isis", c_thr))

    if is_rao:
        assert rao_W is not None and rao_R is not None
        wp_u = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
        w2_u = wp_u * (rao_W * rao_W)
        ws_u, sw_u = max(float(np.sum(w2_u)), 1e-12), np.sqrt(wp_u)
        xm_u, psi0_u = (w2_u @ Xt_tr) / ws_u, float(np.dot(wp_u * rao_W, rao_R) / ws_u)
        Z_r, u_r = (Xt_tr - xm_u[None, :]) * (sw_u * rao_W)[:, None], sw_u * (rao_R - rao_W * psi0_u)
        oof_us = np.full(n_tr, np.nan, dtype=np.float64)
        for ik in uniq:
            itr, iva = inner_folds != ik, inner_folds == ik
            sel = _universal_screen_cols(
                Xt_tr[itr],
                _cate_rao_scores(Xt_tr[itr], rao_W[itr], rao_R[itr], wp_u[itr], include_quad=False),
                mult=1.65,
                min_k=3,
                max_k=24,
            )
            ws_i = max(float(np.sum(w2_u[itr])), 1e-12)
            xm_i = (w2_u[itr] @ Xt_tr[itr][:, sel]) / ws_i
            psi_i = float(np.dot(wp_u[itr] * rao_W[itr], rao_R[itr]) / ws_i)
            cb = _solve_ridge_system(
                (Xt_tr[itr][:, sel] - xm_i[None, :]) * (sw_u[itr] * rao_W[itr])[:, None],
                sw_u[itr] * (rao_R[itr] - rao_W[itr] * psi_i),
                max(4.0 * (ws_i / max(int(np.sum(itr)), 1)), 0.02 * ws_i),
            )
            oof_us[iva] = psi_i + (Xt_tr[iva][:, sel] - xm_i[None, :]) @ cb
        cand_oof.append(oof_us)
        cand_info.append(("univ_sis", 1.65))
        # Weighted orthogonal R-loss ElasticNet (Nie & Wager 2021) for high-dimensional sparsity
        corr_max_r = float(np.max(np.abs((Xt_tr - xm_u[None, :]).T @ (wp_u * rao_W * (rao_R - rao_W * psi0_u))))) / max(ws_u * l1_ratio, 1e-12)
        if corr_max_r >= 1e-10:
            alpha_grid_r = corr_max_r * np.array([0.45, 0.20, 0.08], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                models_r = {
                    int(ik): ElasticNet(alpha=float(alpha_grid_r[0]), l1_ratio=l1_ratio, max_iter=400, tol=1e-4, warm_start=True)
                    for ik in uniq
                }
                for alpha in alpha_grid_r:
                    oof_en = np.full(n_tr, np.nan, dtype=np.float64)
                    for ik in uniq:
                        itr, iva = inner_folds != ik, inner_folds == ik
                        en = models_r[int(ik)]
                        en.alpha = float(alpha)
                        en.fit(Xt_tr[itr], y_tr[itr], sample_weight=w[itr])
                        oof_en[iva] = en.predict(Xt_tr[iva])
                    cand_oof.append(oof_en)
                    cand_info.append(("enet", float(alpha)))
        w_blend = _solve_simplex_mse(
            np.column_stack(cand_oof) * rao_W[:, None],
            rao_R,
            sample_weight=wp_u,
            l2_reg=1e-4 * max(float(np.mean(w2_u)), 1e-4),
        )
    else:
        xm_u = (w @ Xt_tr) / ws
        corr_max = float(np.max(np.abs((Xt_tr - xm_u[None, :]).T @ (w * (y_tr - y_mean))))) / max(ws * l1_ratio, 1e-12)
        if corr_max >= 1e-10:
            alpha_grid = corr_max * np.array([0.45, 0.15], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                models = {
                    int(ik): ElasticNet(alpha=float(alpha_grid[0]), l1_ratio=l1_ratio, max_iter=400, tol=1e-4, warm_start=True)
                    for ik in uniq
                }
                for alpha in alpha_grid:
                    oof_en = np.full(n_tr, np.nan, dtype=np.float64)
                    for ik in uniq:
                        itr, iva = inner_folds != ik, inner_folds == ik
                        en = models[int(ik)]
                        en.alpha = float(alpha)
                        en.fit(Xt_tr[itr], y_tr[itr], sample_weight=w[itr])
                        oof_en[iva] = en.predict(Xt_tr[iva])
                    cand_oof.append(oof_en)
                    cand_info.append(("enet", float(alpha)))
        w_blend = _solve_simplex_mse(np.column_stack(cand_oof), y_tr, sample_weight=w, l2_reg=1e-3)

    pt_o = np.zeros(n_tr, dtype=np.float64)
    pv_o = np.zeros(X_va.shape[0], dtype=np.float64)
    pq_o = np.zeros(n_q, dtype=np.float64) if Xt_q is not None else None
    for idx_c, (kind, cfg) in enumerate(cand_info):
        wc = float(w_blend[idx_c])
        if wc <= 1e-4:
            continue
        if kind == "null":
            pt_o += wc * y_mean
            pv_o += wc * y_mean
            if pq_o is not None:
                pq_o += wc * y_mean
        elif kind == "js_isis":
            pt, pv, pq = _fit_js_isis_ridge(
                Xt_tr, Xt_va, Xt_q, y_tr, w, c_thr=float(cfg), rao_W=rao_W, rao_R=rao_R, rao_wp=rao_wp
            )
            pt_o += wc * pt
            pv_o += wc * pv
            if pq_o is not None and pq is not None:
                pq_o += wc * pq
        elif kind == "univ_sis":
            assert rao_W is not None and rao_R is not None
            sel = _universal_screen_cols(
                Xt_tr, _cate_rao_scores(Xt_tr, rao_W, rao_R, wp_u, include_quad=False), mult=float(cfg), min_k=3, max_k=24
            )
            cb = _solve_ridge_system(Z_r[:, sel], u_r, max(4.0 * (ws_u / max(n_tr, 1)), 0.02 * ws_u))
            pt_o += wc * (psi0_u + (Xt_tr[:, sel] - xm_u[sel][None, :]) @ cb)
            pv_o += wc * (psi0_u + (Xt_va[:, sel] - xm_u[sel][None, :]) @ cb)
            if pq_o is not None and Xt_q is not None:
                pq_o += wc * (psi0_u + _row_indep_matvec(Xt_q[:, sel] - xm_u[sel][None, :], cb))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                en_f = ElasticNet(alpha=float(cfg), l1_ratio=l1_ratio, max_iter=800, tol=1e-5).fit(
                    Xt_tr, y_tr, sample_weight=w
                )
                pt_o += wc * np.asarray(en_f.predict(Xt_tr), dtype=np.float64)
                pv_o += wc * np.asarray(en_f.predict(Xt_va), dtype=np.float64)
                if pq_o is not None and Xt_q is not None:
                    pq_o += wc * (float(en_f.intercept_) + _row_indep_matvec(Xt_q, en_f.coef_))
    return pt_o, pv_o, pq_o


def _scan_2way_pairs(
    X_tr: np.ndarray,
    rel_scores: np.ndarray,
    score_vec_tr: np.ndarray,
    *,
    max_scan: int = 32,
    thr_mult: float = 1.5,
    min_thr: float = 1.85,
) -> tuple[np.ndarray, list[tuple[float, tuple[float, ...], tuple[float, ...], int, int]]]:
    p = X_tr.shape[1]
    keys = _canonical_col_keys(X_tr, sign_canonicalize=True)
    if p > max_scan:
        scan_idx = np.sort(
            np.asarray(
                sorted(range(p), key=lambda j: (-round(float(rel_scores[j]), 7), keys[j]))[:max_scan],
                dtype=np.int64,
            )
        )
    else:
        scan_idx = np.arange(p, dtype=np.int64)
    d_s = len(scan_idx)
    if d_s < 2:
        return scan_idx, []
    thr = max(min_thr, math.sqrt(thr_mult * math.log(float(max(d_s * (d_s - 1) // 2, 2)))))
    Xc = X_tr[:, scan_idx] - np.mean(X_tr[:, scan_idx], axis=0, keepdims=True)
    wr = score_vec_tr - float(np.mean(score_vec_tr))
    sk = [keys[int(idx)] for idx in scan_idx]
    hits_all: list[tuple[float, tuple[float, ...], tuple[float, ...], int, int]] = []
    for i in range(d_s - 1):
        Pi = Xc[:, i : i + 1] * Xc[:, i + 1 :]
        Pi -= np.mean(Pi, axis=0, keepdims=True)
        prod = wr[:, None] * Pi
        tvs = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
        for off in np.where(tvs >= thr)[0]:
            j = i + 1 + int(off)
            kp = (sk[i], sk[j]) if sk[i] <= sk[j] else (sk[j], sk[i])
            hits_all.append((float(tvs[off]), kp[0], kp[1], i, j))
    hits_all.sort(key=lambda t: (-round(t[0], 7), t[1], t[2]))
    return scan_idx, hits_all


def _scan_3way_triples(
    X_tr: np.ndarray,
    rel_scores: np.ndarray,
    score_vec_tr: np.ndarray,
    *,
    max_scan: int = 16,
    thr_mult: float = 2.0,
    min_thr: float = 2.8,
) -> tuple[np.ndarray, list[tuple[float, tuple[tuple[float, ...], ...], int, int, int]]]:
    """General universal-threshold variance-stabilized order-3 interaction scanner (moderate p)."""
    p = X_tr.shape[1]
    if p < 3 or X_tr.shape[0] < 40:
        return np.zeros(0, dtype=np.int64), []
    keys = _canonical_col_keys(X_tr, sign_canonicalize=True)
    if p > max_scan:
        scan_idx = np.sort(
            np.asarray(
                sorted(range(p), key=lambda j: (-round(float(rel_scores[j]), 7), keys[j]))[:max_scan],
                dtype=np.int64,
            )
        )
    else:
        scan_idx = np.arange(p, dtype=np.int64)
    d_s = len(scan_idx)
    n_triples = d_s * (d_s - 1) * (d_s - 2) // 6
    if n_triples < 1:
        return scan_idx, []
    thr = max(min_thr, math.sqrt(thr_mult * math.log(float(max(n_triples, 2)))))
    Xs = X_tr[:, scan_idx]
    Xc = Xs - np.mean(Xs, axis=0, keepdims=True)
    sd = np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-8)
    # Smooth C^inf odd variance-stabilization prevents cubic-product kurtosis explosion
    Xt = np.tanh(Xc / sd)
    wr = score_vec_tr - float(np.mean(score_vec_tr))
    sk = [keys[int(idx)] for idx in scan_idx]
    hits: list[tuple[float, tuple[tuple[float, ...], ...], int, int, int]] = []
    for i in range(d_s - 2):
        xi = Xt[:, i]
        for j in range(i + 1, d_s - 1):
            pij = xi * Xt[:, j]
            P3 = pij[:, None] * Xt[:, j + 1 :]
            P3 -= np.mean(P3, axis=0, keepdims=True)
            prod = wr[:, None] * P3
            tvs = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
            for off in np.where(tvs >= thr)[0]:
                k = j + 1 + int(off)
                kt = tuple(sorted((sk[i], sk[j], sk[k])))
                hits.append((float(tvs[off]), kt, i, j, k))
    hits.sort(key=lambda t: (-round(t[0], 7), t[1]))
    return scan_idx, hits


def _fast_wide_2way_chi2_boost(
    X_tr: np.ndarray,
    aug: np.ndarray,
    score_vec_tr: np.ndarray,
    *,
    max_scan: int = 512,
    max_pairs: int = 16,
) -> None:
    """O(1)-BLAS wide 2-way pure-interaction parent rescue with complete tied-class invariance (P0-05).

    Scans all columns in one BLAS GEMM whenever ``p <= max(max_scan, 512)`` and never splits a
    straddling tied equivalence class at either the scan cap or ``max_pairs`` cap, guaranteeing
    exact invariance to column permutation (including orthogonal Hadamard designs), sign flip,
    row order, treatment swap, and affine y.
    """
    n, p = X_tr.shape
    if p < 2 or n < 24:
        return
    wc = score_vec_tr - float(np.mean(score_vec_tr))
    wn = float(np.linalg.norm(wc))
    if not math.isfinite(wn) or wn < 1e-12:
        return
    w_u = wc / wn
    keys = _canonical_col_keys(X_tr, sign_canonicalize=True)
    scan_cap = max(int(max_scan), 512)
    if p > scan_cap:
        col_items = sorted(
            (((-round(float(aug[j]), 7), keys[j]), j) for j in range(p)),
            key=lambda t: t[0],
        )
        chosen_cols = _select_tie_safe_groups(col_items, scan_cap, max_first_class=2 * scan_cap)
        if len(chosen_cols) < 2:
            return
        s_idx = np.sort(np.asarray(chosen_cols, dtype=np.int64))
    else:
        s_idx = np.arange(p, dtype=np.int64)
    d = int(len(s_idx))
    if d < 2:
        return
    Zc = X_tr[:, s_idx] - np.mean(X_tr[:, s_idx], axis=0, keepdims=True)
    sd = np.std(Zc, axis=0)
    valid_c = np.isfinite(sd) & (sd > 1e-8)
    if int(np.sum(valid_c)) < 2:
        return
    Zc = np.divide(Zc, np.where(valid_c, sd, 1.0)[None, :], out=np.zeros_like(Zc), where=valid_c[None, :])
    Zc2 = Zc * Zc
    mean_ab = (Zc.T @ Zc) / float(n)
    var_ab = np.maximum((Zc2.T @ Zc2) / float(n) - mean_ab * mean_ab, 1e-8)
    proj = Zc.T @ (w_u[:, None] * Zc)
    chi2 = (proj * proj) / var_ab
    np.fill_diagonal(chi2, 0.0)
    chi2 = np.where(np.isfinite(chi2) & (var_ab > 1e-6), chi2, 0.0)
    n_pairs = max(d * (d - 1) // 2, 2)
    thr = max(10.83, 2.0 * math.log(float(n_pairs)))
    iu, ju = np.where(np.triu(chi2, k=1) >= thr)
    if iu.size == 0:
        return
    pair_items: list[tuple[tuple[float, tuple[float, ...], tuple[float, ...]], tuple[float, int, int]]] = []
    for a_i, b_i in zip(iu.tolist(), ju.tolist(), strict=True):
        ga, gb = int(s_idx[a_i]), int(s_idx[b_i])
        ka, kb = keys[ga], keys[gb]
        kp = (ka, kb) if ka <= kb else (kb, ka)
        cv = float(chi2[a_i, b_i])
        pair_items.append(((-round(cv, 7), kp[0], kp[1]), (cv, ga, gb)))
    pair_items.sort(key=lambda t: t[0])
    chosen_pairs = _select_tie_safe_groups(pair_items, int(max_pairs), max_first_class=2 * int(max_pairs))
    for c_val, ga, gb in chosen_pairs:
        if c_val > aug[ga]:
            aug[ga] = c_val
        if c_val > aug[gb]:
            aug[gb] = c_val


def _interaction_augmented_scores(
    X_tr: np.ndarray,
    marg_scores: np.ndarray,
    score_vec_tr: np.ndarray,
    *,
    max_scan_2: int = 32,
    include_3way: bool = True,
    use_wide_2way: bool = False,
) -> np.ndarray:
    """Augment marginal scores with universal-threshold order-2 (and order-3) interaction t^2."""
    aug = np.maximum(np.asarray(marg_scores, dtype=np.float64), 0.0).copy()
    if X_tr.shape[1] < 2 or X_tr.shape[0] < 14:
        return aug
    if use_wide_2way and X_tr.shape[1] > max_scan_2:
        _fast_wide_2way_chi2_boost(X_tr, aug, score_vec_tr, max_scan=1024, max_pairs=16)
    scan2, hits2 = _scan_2way_pairs(X_tr, aug, score_vec_tr, max_scan=max_scan_2, thr_mult=1.6, min_thr=2.0)
    for t_val, _, _, i, j in hits2:
        t2 = t_val * t_val
        for g in (int(scan2[i]), int(scan2[j])):
            if t2 > aug[g]:
                aug[g] = t2
    if include_3way and 3 <= X_tr.shape[1] <= 24 and X_tr.shape[0] >= 50:
        scan3, hits3 = _scan_3way_triples(X_tr, aug, score_vec_tr, max_scan=16, thr_mult=1.8, min_thr=2.8)
        for t_val, _, i, j, k in hits3[:8]:
            t2 = t_val * t_val
            for g in (int(scan3[i]), int(scan3[j]), int(scan3[k])):
                if t2 > aug[g]:
                    aug[g] = t2
    return aug


def _build_pair_spline_blocks(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    score_vec_tr: np.ndarray,
    rel_scores: np.ndarray,
    *,
    max_scan: int = 32,
    max_lin: int = 20,
    max_pairs: int = 20,
    include_3way: bool = True,
    use_rich_1d_basis: bool = False,
) -> tuple[_BlockBundle, _BlockBundle, _BlockBundle | None]:
    """Build separate ('main', 'inter') blocks so joint block-ridge drops noisy main effects cleanly."""
    n_tr, p = X_tr.shape
    n_va = X_va.shape[0]
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0:
        b_tr = _BlockBundle({"main": np.zeros((n_tr, 0))}, {"main": []}, ("main",))
        b_va = _BlockBundle({"main": np.zeros((n_va, 0))}, {"main": []}, ("main",))
        b_q = _BlockBundle({"main": np.zeros((n_q, 0))}, {"main": []}, ("main",)) if X_q is not None else None
        return b_tr, b_va, b_q
    scan_idx, scored_p = _scan_2way_pairs(X_tr, rel_scores, score_vec_tr, max_scan=max_scan, thr_mult=1.5, min_thr=1.85)
    Xs_tr = X_tr[:, scan_idx]
    Xs_va = X_va[:, scan_idx]
    Xs_q = X_q[:, scan_idx] if X_q is not None else None
    d_s = Xs_tr.shape[1]

    min_k_lin = max(4, int(round(20.0 / (1.0 + float(p) / 48.0))))
    lin_global = _universal_screen_cols(X_tr, rel_scores, mult=1.5, min_k=min_k_lin, max_k=max_lin)
    scan_pos = {int(c): i for i, c in enumerate(scan_idx)}
    lin_idx = np.sort(np.asarray([scan_pos[int(c)] for c in lin_global if int(c) in scan_pos], dtype=np.int64))
    if len(lin_idx) == 0:
        lin_idx = np.arange(min(4, d_s), dtype=np.int64)

    wr = score_vec_tr - float(np.mean(score_vec_tr))
    is_bin, _ = _binary_col_mask(Xs_tr)
    sp_tr, sp_va, sp_q = [], [], []
    c_tr, c_va, c_q = [], [], []
    for j in (int(j) for j in lin_idx if not is_bin[j]):
        xt, xv = Xs_tr[:, j], Xs_va[:, j]
        xq = Xs_q[:, j] if Xs_q is not None else None
        at, av = np.abs(xt), np.abs(xv)
        aq = np.abs(xq) if xq is not None else None
        q67 = float(np.quantile(at, 0.67))
        feats = [
            (xt * xt, xv * xv, (xq * xq) if xq is not None else None),
            (at, av, aq),
            (np.maximum(at - q67, 0.0), np.maximum(av - q67, 0.0), np.maximum(aq - q67, 0.0) if aq is not None else None),
        ]
        for ft, fv, fq in feats:
            mu, sd = float(np.mean(ft)), float(np.std(ft))
            if sd > 1e-8:
                c_tr.append(np.clip((ft - mu) / sd, -8.0, 8.0))
                c_va.append(np.clip((fv - mu) / sd, -8.0, 8.0))
                if fq is not None:
                    c_q.append(np.clip((fq - mu) / sd, -8.0, 8.0))
    if c_tr:
        M_tr = np.column_stack(c_tr)
        prod = wr[:, None] * M_tr
        ts = np.abs(np.sum(prod, axis=0)) / np.sqrt(np.sum(prod * prod, axis=0) + 1e-12)
        keep_sp = np.where(ts >= max(1.65, math.sqrt(1.6 * math.log(max(M_tr.shape[1], 2)))))[0]
        if len(keep_sp) > 0:
            ord_sp = keep_sp[np.argsort(-np.round(ts[keep_sp], 7), kind="mergesort")][:24]
            sp_tr = [M_tr[:, ord_sp]]
            sp_va = [np.column_stack(c_va)[:, ord_sp]]
            if c_q:
                sp_q = [np.column_stack(c_q)[:, ord_sp]]

    pt_l, pv_l, pq_l = [], [], []
    for _, _, _, i, j in scored_p[:max_pairs]:
        pt = Xs_tr[:, i] * Xs_tr[:, j]
        pv = Xs_va[:, i] * Xs_va[:, j]
        mu, sd = float(np.mean(pt)), float(np.std(pt))
        if sd > 1e-8:
            pt_l.append(np.clip((pt - mu) / sd, -8.0, 8.0))
            pv_l.append(np.clip((pv - mu) / sd, -8.0, 8.0))
            if Xs_q is not None:
                pq_l.append(np.clip((Xs_q[:, i] * Xs_q[:, j] - mu) / sd, -8.0, 8.0))

    if include_3way and 3 <= p <= 24 and n_tr >= 50:
        s3_idx, scored_3 = _scan_3way_triples(X_tr, rel_scores, score_vec_tr, max_scan=16, thr_mult=1.8, min_thr=2.8)
        if scored_3:
            X3_tr = X_tr[:, s3_idx]
            X3_va = X_va[:, s3_idx]
            X3_q = X_q[:, s3_idx] if X_q is not None else None
            m3 = np.mean(X3_tr, axis=0, keepdims=True)
            sd3 = np.maximum(np.std(X3_tr - m3, axis=0, keepdims=True), 1e-8)
            X3_tr_t = np.tanh((X3_tr - m3) / sd3)
            X3_va_t = np.tanh((X3_va - m3) / sd3)
            X3_q_t = np.tanh((X3_q - m3) / sd3) if X3_q is not None else None
            for _, _, i, j, k in scored_3[:8]:
                p3t = X3_tr_t[:, i] * X3_tr_t[:, j] * X3_tr_t[:, k]
                p3v = X3_va_t[:, i] * X3_va_t[:, j] * X3_va_t[:, k]
                mu, sd = float(np.mean(p3t)), float(np.std(p3t))
                if sd > 1e-8:
                    pt_l.append(np.clip((p3t - mu) / sd, -8.0, 8.0))
                    pv_l.append(np.clip((p3v - mu) / sd, -8.0, 8.0))
                    if X3_q_t is not None:
                        p3q = X3_q_t[:, i] * X3_q_t[:, j] * X3_q_t[:, k]
                        pq_l.append(np.clip((p3q - mu) / sd, -8.0, 8.0))
    elif (not include_3way) and d_s >= 3 and n_tr >= 200:
        # Column-permutation-, row-order-, and sign-flip-invariant symmetric top-6 deduped 3-way
        # product terms strictly in local Xs_tr coordinates (0..d_s-1, NEVER raw 0..p-1!).
        # When marginal scores tie (e.g., pure 3-way parity on {-1, +1}^8), a fast local 3-way
        # scan over <=16 columns breaks the tie symmetrically, and any residual unresolved tie
        # strictly crossing the k=6 boundary is never arbitrarily split by input column index.
        rel_eff_s = np.maximum(np.asarray(rel_scores[scan_idx], dtype=np.float64), 0.0).copy()
        if float(np.std(score_vec_tr)) > 1e-12:
            s3_loc, hits_3_loc = _scan_3way_triples(
                Xs_tr, rel_eff_s, score_vec_tr, max_scan=min(d_s, 16), thr_mult=1.8, min_thr=2.8
            )
            for t_val_3, _, i3, j3, k3 in hits_3_loc[:8]:
                t2_3 = float(t_val_3) * float(t_val_3)
                for loc_p in (int(s3_loc[i3]), int(s3_loc[j3]), int(s3_loc[k3])):
                    if t2_3 > rel_eff_s[loc_p]:
                        rel_eff_s[loc_p] = t2_3

        keys_s = _canonical_col_keys(Xs_tr, sign_canonicalize=True)
        Xc_s = Xs_tr - np.mean(Xs_tr, axis=0, keepdims=True)
        nrm_s = np.linalg.norm(Xc_s, axis=0)
        U_s = np.divide(Xc_s, np.maximum(nrm_s[None, :], 1e-12))
        G_s = np.abs(U_s.T @ U_s)
        gram_sig: list[tuple[float, ...]] = [
            tuple(sorted(round(float(G_s[j, l]), 5) for l in range(d_s) if l != j))
            for j in range(d_s)
        ]

        # Group local indices by exact S_n x S_p-invariant sort key
        key_groups: dict[tuple[Any, ...], list[int]] = {}
        for j_loc in range(d_s):
            if float(nrm_s[j_loc]) < 1e-8:
                continue
            kj = (-round(float(rel_eff_s[j_loc]), 7), keys_s[j_loc], gram_sig[j_loc])
            key_groups.setdefault(kj, []).append(j_loc)

        dedup_3: list[int] = []
        vecs_3: list[np.ndarray] = []
        for kj in sorted(key_groups):
            grp_non_dup: list[tuple[int, np.ndarray]] = []
            for c_i in key_groups[kj]:
                vn = U_s[:, c_i]
                if all(abs(float(vn @ prev)) < 0.85 for prev in vecs_3) and all(
                    abs(float(vn @ prev_g)) < 0.85 for _, prev_g in grp_non_dup
                ):
                    grp_non_dup.append((c_i, vn))
            if not grp_non_dup:
                continue
            if len(dedup_3) + len(grp_non_dup) <= 6:
                for c_i, vn in grp_non_dup:
                    dedup_3.append(c_i)
                    vecs_3.append(vn)
                if len(dedup_3) >= 6:
                    break
            else:
                # Unresolved exact tie spanning the k=6 cutoff: never split by column order
                break

        if len(dedup_3) >= 3:
            _, flips_3 = _binary_col_mask(Xs_tr[:, dedup_3])
            X3_tr_t = np.tanh(Xs_tr[:, dedup_3] * flips_3[None, :])
            X3_va_t = np.tanh(Xs_va[:, dedup_3] * flips_3[None, :])
            X3_q_t = np.tanh(Xs_q[:, dedup_3] * flips_3[None, :]) if Xs_q is not None else None
            m3_k = len(dedup_3)
            for i in range(m3_k):
                for j in range(i + 1, m3_k):
                    for k in range(j + 1, m3_k):
                        p3t = X3_tr_t[:, i] * X3_tr_t[:, j] * X3_tr_t[:, k]
                        p3v = X3_va_t[:, i] * X3_va_t[:, j] * X3_va_t[:, k]
                        mu, sd = float(np.mean(p3t)), float(np.std(p3t))
                        if sd > 1e-8:
                            pt_l.append(np.clip((p3t - mu) / sd, -8.0, 8.0))
                            pv_l.append(np.clip((p3v - mu) / sd, -8.0, 8.0))
                            if X3_q_t is not None:
                                p3q = X3_q_t[:, i] * X3_q_t[:, j] * X3_q_t[:, k]
                                pq_l.append(np.clip((p3q - mu) / sd, -8.0, 8.0))

    main_tr = np.hstack([Xs_tr[:, lin_idx]] + sp_tr) if sp_tr else Xs_tr[:, lin_idx]
    main_va = np.hstack([Xs_va[:, lin_idx]] + sp_va) if sp_va else Xs_va[:, lin_idx]
    main_q = (np.hstack([Xs_q[:, lin_idx]] + sp_q) if sp_q else Xs_q[:, lin_idx]) if Xs_q is not None else None

    # Optional smooth odd+even symmetric quantile-RBF 1D additive block (strictly tr-fitted,
    # exact 0.0 query-batch independent, exact sign-flip & col-perm invariant, separate ridge block).
    s1d_tr_list: list[np.ndarray] = []
    s1d_va_list: list[np.ndarray] = []
    s1d_q_list: list[np.ndarray] = []
    if use_rich_1d_basis and n_tr >= 40 and d_s > 0:
        h_sc = _harmonic_1d_marginal_scores(Xs_tr, score_vec_tr, n_harm=4)
        thr_h = max(6.63, 2.0 * math.log(float(max(p, 2))))
        keys_h = _canonical_col_keys(Xs_tr, sign_canonicalize=True)
        cand_items = sorted(
            (
                ((-round(float(h_sc[j]), 7), keys_h[j]), j)
                for j in range(d_s)
                if (not is_bin[j]) and float(h_sc[j]) >= thr_h and len(np.unique(Xs_tr[:, j])) >= 12
            ),
            key=lambda t: t[0],
        )
        cand_h_sel = _select_tie_safe_groups(cand_items, 8, max_first_class=16)
        k_rbf = 12
        ps_q = np.linspace(0.06, 0.94, k_rbf)
        for j in cand_h_sel:
            xt, xv = Xs_tr[:, j], Xs_va[:, j]
            qs = np.quantile(xt, ps_q)
            q25, q75 = np.quantile(xt, [0.25, 0.75])
            sc_j = max(float(q75 - q25) / 1.3489795, float(np.std(xt)), 1e-8)
            diffs = np.zeros(k_rbf, dtype=np.float64)
            diffs[0] = qs[1] - qs[0]
            diffs[-1] = qs[-1] - qs[-2]
            diffs[1:-1] = 0.5 * (qs[2:] - qs[:-2])
            hs = np.maximum(0.85 * diffs, 0.22 * sc_j)
            bt = np.exp(-0.5 * ((xt[:, None] - qs[None, :]) / hs[None, :]) ** 2)
            mu_b = np.mean(bt, axis=0, keepdims=True)
            sd_b = np.std(bt, axis=0, keepdims=True)
            ok_b = sd_b[0] > 1e-8
            if not np.any(ok_b):
                continue
            qs_k, hs_k = qs[ok_b], hs[ok_b]
            mu_k, sd_k = mu_b[:, ok_b], sd_b[:, ok_b]
            s1d_tr_list.append(np.clip((bt[:, ok_b] - mu_k) / sd_k, -8.0, 8.0))
            bv = np.exp(-0.5 * ((xv[:, None] - qs_k[None, :]) / hs_k[None, :]) ** 2)
            s1d_va_list.append(np.clip((bv - mu_k) / sd_k, -8.0, 8.0))
            if Xs_q is not None:
                xq = Xs_q[:, j]
                bq = np.exp(-0.5 * ((xq[:, None] - qs_k[None, :]) / hs_k[None, :]) ** 2)
                s1d_q_list.append(np.clip((bq - mu_k) / sd_k, -8.0, 8.0))

    blks_t: dict[str, np.ndarray] = {"main": main_tr}
    blks_v: dict[str, np.ndarray] = {"main": main_va}
    blks_q: dict[str, np.ndarray] | None = {"main": main_q} if main_q is not None else None
    ord_l: list[str] = ["main"]
    if s1d_tr_list:
        blks_t["spline1d"] = np.hstack(s1d_tr_list)
        blks_v["spline1d"] = np.hstack(s1d_va_list)
        if blks_q is not None and s1d_q_list:
            blks_q["spline1d"] = np.hstack(s1d_q_list)
        ord_l.append("spline1d")
    if pt_l:
        blks_t["inter"] = np.column_stack(pt_l)
        blks_v["inter"] = np.column_stack(pv_l)
        if blks_q is not None and pq_l:
            blks_q["inter"] = np.column_stack(pq_l)
        ord_l.append("inter")
    order = tuple(ord_l)
    empty_names = {k: [] for k in order}
    b_tr = _BlockBundle(blks_t, empty_names, order)
    b_va = _BlockBundle(blks_v, empty_names, order)
    b_q = _BlockBundle(blks_q, empty_names, order) if (blks_q is not None and len(blks_q) == len(order)) else None
    return b_tr, b_va, b_q


def _fit_pair_spline_model(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    is_binary: bool,
    sample_weight: np.ndarray | None = None,
    rel_scores: np.ndarray | None = None,
    score_vec_tr: np.ndarray | None = None,
    allow_null: bool = True,
    include_3way: bool = True,
    swap_symmetrize: bool = False,
    use_rich_1d_basis: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
    r_sc = _marginal_relevance_scores(X_tr, y_tr) if rel_scores is None else rel_scores
    sv = w * (y_tr - ym) if score_vec_tr is None else score_vec_tr
    bf_t, bf_v, bf_q = _build_pair_spline_blocks(
        X_tr, X_va, X_q, sv, r_sc, include_3way=include_3way, use_rich_1d_basis=use_rich_1d_basis
    )
    if bf_t.concat().shape[1] == 0:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
    if is_binary:
        jb_m = _fit_joint_block_ridge(bf_t, y_tr, allow_null_primary=True)
        F_tr, lam_ref = jb_m.build_scaled_matrix(bf_t)
        F_va, _ = jb_m.build_scaled_matrix(bf_v)
        F_q = jb_m.build_scaled_matrix(bf_q)[0] if bf_q is not None else None
        base = float(np.clip(lam_ref * 0.25, 0.2, 60.0))
        grid = (base * 8.0, base * 2.0, base * 0.5, base * 0.15)

        def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            b0, c = _fit_l2_logistic_cv(F_tr, y_in, inner_folds, lam_grid=grid)
            pt = np.clip(expit(np.clip(b0 + F_tr @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pv = np.clip(expit(np.clip(b0 + F_va @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pq = np.clip(expit(np.clip(b0 + _row_indep_matvec(F_q, c), -30.0, 30.0)), _EPS, 1.0 - _EPS) if F_q is not None else None
            return pt, pv, pq

        p1t, p1v, p1q = _one(y_tr)
        if not swap_symmetrize:
            return p1t, p1v, p1q
        p0t, p0v, p0q = _one(1.0 - y_tr)
        return (
            0.5 * (p1t + (1.0 - p0t)),
            0.5 * (p1v + (1.0 - p0v)),
            (0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None),
        )
    jb_m = _fit_joint_block_ridge(bf_t, y_tr, sample_weight=w, allow_null_primary=allow_null)
    return jb_m.predict(bf_t), jb_m.predict(bf_v), (jb_m.predict(bf_q) if bf_q is not None else None)


def _row_indep_matmul(A: np.ndarray, B: np.ndarray, *, chunk: int = 64) -> np.ndarray:
    """Exact row-independent matrix multiply A @ B (zero cross-row BLAS dgemm/dgemv drift)."""
    n_rows = int(A.shape[0])
    n_out = int(B.shape[1])
    if n_rows == 0 or n_out == 0:
        return np.zeros((n_rows, n_out), dtype=np.float64)
    BT = np.ascontiguousarray(B.T, dtype=np.float64)
    out = np.zeros((n_rows, n_out), dtype=np.float64)
    for s0 in range(0, n_rows, chunk):
        s1 = min(n_rows, s0 + chunk)
        ac = np.ascontiguousarray(A[s0:s1], dtype=np.float64)
        out[s0:s1] = np.sum(ac[:, None, :] * BT[None, :, :], axis=2)
    return out


def _row_indep_matvec(A: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact row-independent matrix-vector multiply A @ v (zero cross-row BLAS/stride drift)."""
    if A.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if A.shape[1] == 0:
        return np.zeros(A.shape[0], dtype=np.float64)
    ac = np.ascontiguousarray(A, dtype=np.float64)
    vc = np.ascontiguousarray(v, dtype=np.float64)
    return np.sum(ac * vc[None, :], axis=1)


class _ScalableNystromKernelMap:
    """Adaptive Nystrom RBF or Poly2 kernel feature map (isotropic or ARD-weighted)."""

    def __init__(self, kind: str = "rbf", gamma_scale: float = 1.0, max_rank: int = 36) -> None:
        self.kind, self.gamma_scale, self.gamma = kind, float(gamma_scale), 1.0
        self.max_rank = int(max_rank)
        self.sqrt_w = np.zeros(0, dtype=np.float64)
        self.L = np.zeros((0, 0), dtype=np.float64)
        self.proj = np.zeros((0, 0), dtype=np.float64)

    def _kmat(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kind == "poly2":
            return (1.0 + A @ B.T) ** 2
        d2 = np.maximum(
            np.sum(A * A, axis=1, keepdims=True)
            + np.sum(B * B, axis=1, keepdims=True).T
            - 2.0 * (A @ B.T),
            0.0,
        )
        if self.kind == "laplacian":
            return np.exp(-self.gamma * np.sqrt(d2))
        return np.exp(-self.gamma * d2)

    def fit_transform(self, X: np.ndarray, ard_weights: np.ndarray | None = None) -> np.ndarray:
        n, p = X.shape
        if p == 0 or n < 6:
            self.proj = np.zeros((0, 0), dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64)
        w = np.full(p, 1.0 / p) if ard_weights is None else np.maximum(ard_weights, 0.0)
        ws = float(np.sum(w))
        self.sqrt_w = np.sqrt(w / ws if ws > 1e-12 else np.full(p, 1.0 / p))
        Xw = X * self.sqrt_w[None, :]
        m = min(n, min(128, max(40, int(math.ceil(3.0 * math.sqrt(n))))))
        self.L = Xw[np.linspace(0, n - 1, m, dtype=np.int64)].copy()
        if self.kind in ("rbf", "laplacian"):
            a2 = np.sum(self.L * self.L, axis=1, keepdims=True)
            d2 = np.maximum(a2 + a2.T - 2.0 * (self.L @ self.L.T), 0.0)
            pos = d2[np.triu_indices(m, k=1)]
            pos = pos[pos > 1e-10]
            if self.kind == "laplacian":
                med_d = float(np.median(np.sqrt(pos))) if len(pos) else 1.0
                self.gamma = self.gamma_scale / max(med_d, 1e-4)
            else:
                self.gamma = self.gamma_scale / max(float(np.median(pos)) if len(pos) else 1.0, 1e-4)
        K_ll = self._kmat(self.L, self.L)
        K_ll = 0.5 * (K_ll + K_ll.T)
        K_ll[np.diag_indices_from(K_ll)] += 1e-6
        ev, U = np.linalg.eigh(K_ll)
        ord_e = np.argsort(ev)[::-1]
        ev, U = ev[ord_e], U[:, ord_e]
        keep = ev > max(1e-6 * float(ev[0]), 1e-10)
        ev, U = ev[keep][: self.max_rank], U[:, keep][:, : self.max_rank]
        for j in range(U.shape[1]):
            if U[int(np.argmax(np.abs(U[:, j]))), j] < 0:
                U[:, j] *= -1.0
        self.proj = U / np.sqrt(ev)[None, :]
        return self._kmat(Xw, self.L) @ self.proj

    def _kmat_row_indep(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        ab = _row_indep_matmul(A, B.T)
        if self.kind == "poly2":
            return (1.0 + ab) ** 2
        d2 = np.maximum(
            np.sum(A * A, axis=1, keepdims=True)
            + np.sum(B * B, axis=1, keepdims=True).T
            - 2.0 * ab,
            0.0,
        )
        if self.kind == "laplacian":
            return np.exp(-self.gamma * np.sqrt(d2))
        return np.exp(-self.gamma * d2)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.proj.shape[1] == 0:
            return np.zeros((X.shape[0], 0), dtype=np.float64)
        return _row_indep_matmul(self._kmat_row_indep(X * self.sqrt_w[None, :], self.L), self.proj)


def _fit_nystrom_kernel_model(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    is_binary: bool,
    sample_weight: np.ndarray | None = None,
    ard_scores: np.ndarray | None = None,
    isotropic: bool = False,
    allow_null: bool = True,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Nystrom kernel model: ARD-RBF+Poly2 (screened) OR unscreened multi-scale Isotropic RBF."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    def _sc(Zt: np.ndarray, Zv: np.ndarray, Zq: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        rms = max(float(np.sqrt(np.mean(Zt * Zt))), 1e-8) if Zt.shape[1] else 1.0
        return Zt / rms, Zv / rms, (Zq / rms if Zq is not None else None)

    if isotropic:
        k1 = _ScalableNystromKernelMap("rbf", gamma_scale=0.5, max_rank=36)
        k2 = _ScalableNystromKernelMap("rbf", gamma_scale=2.0, max_rank=36)
        Z1_t, Z2_t = k1.fit_transform(X_tr, None), k2.fit_transform(X_tr, None)
        Z1_t, Z1_v, Z1_q = _sc(Z1_t, k1.transform(X_va), k1.transform(X_q) if X_q is not None else None)
        Z2_t, Z2_v, Z2_q = _sc(Z2_t, k2.transform(X_va), k2.transform(X_q) if X_q is not None else None)
        b_tr_d = {nm: M for nm, M in (("k1", Z1_t), ("k2", Z2_t)) if M.shape[1] > 0}
        b_va_d = {nm: M for nm, M in (("k1", Z1_v), ("k2", Z2_v)) if nm in b_tr_d}
        b_q_d = {nm: M for nm, M in (("k1", Z1_q), ("k2", Z2_q)) if nm in b_tr_d and M is not None} if X_q is not None else None
    else:
        ard_w = _smooth_ard_weights(_marginal_relevance_scores(X_tr, y_tr) if ard_scores is None else ard_scores)
        k1 = _ScalableNystromKernelMap("rbf", gamma_scale=1.0, max_rank=32)
        k2 = _ScalableNystromKernelMap("rbf", gamma_scale=3.0, max_rank=32)
        k3 = _ScalableNystromKernelMap("poly2", max_rank=24)
        Z1_t, Z2_t, Z3_t = k1.fit_transform(X_tr, ard_w), k2.fit_transform(X_tr, ard_w), k3.fit_transform(X_tr, ard_w)
        Z1_t, Z1_v, Z1_q = _sc(Z1_t, k1.transform(X_va), k1.transform(X_q) if X_q is not None else None)
        Z2_t, Z2_v, Z2_q = _sc(Z2_t, k2.transform(X_va), k2.transform(X_q) if X_q is not None else None)
        Z3_t, Z3_v, Z3_q = _sc(Z3_t, k3.transform(X_va), k3.transform(X_q) if X_q is not None else None)
        b_tr_d = {nm: M for nm, M in (("rbf1", Z1_t), ("rbf3", Z2_t), ("poly2", Z3_t)) if M.shape[1] > 0}
        b_va_d = {nm: M for nm, M in (("rbf1", Z1_v), ("rbf3", Z2_v), ("poly2", Z3_v)) if nm in b_tr_d}
        b_q_d = {nm: M for nm, M in (("rbf1", Z1_q), ("rbf3", Z2_q), ("poly2", Z3_q)) if nm in b_tr_d and M is not None} if X_q is not None else None

    if not b_tr_d:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
    k_ord = tuple(b_tr_d.keys())
    empty_n = {nm: [] for nm in k_ord}
    bf_kt = _BlockBundle(b_tr_d, empty_n, k_ord)
    bf_kv = _BlockBundle(b_va_d, empty_n, k_ord)
    bf_kq = _BlockBundle(b_q_d, empty_n, k_ord) if b_q_d is not None else None

    if is_binary:
        jb_k = _fit_joint_block_ridge(bf_kt, y_tr, allow_null_primary=True)
        Phi_t, lam_ref = jb_k.build_scaled_matrix(bf_kt)
        Phi_v, _ = jb_k.build_scaled_matrix(bf_kv)
        Phi_q = jb_k.build_scaled_matrix(bf_kq)[0] if bf_kq is not None else None
        base = float(np.clip(lam_ref * 0.25, 0.2, 60.0))
        grid = (base * 8.0, base * 2.0, base * 0.5, base * 0.15)
        in_f2 = (inner_folds % 2) if inner_folds is not None else None

        def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            b0, c = _fit_l2_logistic_cv(Phi_t, y_in, in_f2, lam_grid=grid)
            pt = np.clip(expit(np.clip(b0 + Phi_t @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pv = np.clip(expit(np.clip(b0 + Phi_v @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pq = np.clip(expit(np.clip(b0 + _row_indep_matvec(Phi_q, c), -30.0, 30.0)), _EPS, 1.0 - _EPS) if Phi_q is not None else None
            return pt, pv, pq

        p1t, p1v, p1q = _one(y_tr)
        if not swap_symmetrize:
            return p1t, p1v, p1q
        p0t, p0v, p0q = _one(1.0 - y_tr)
        return (
            0.5 * (p1t + (1.0 - p0t)),
            0.5 * (p1v + (1.0 - p0v)),
            (0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None),
        )

    jb_k = _fit_joint_block_ridge(bf_kt, y_tr, sample_weight=w, allow_null_primary=allow_null)
    return jb_k.predict(bf_kt), jb_k.predict(bf_kv), (jb_k.predict(bf_kq) if bf_kq is not None else None)


def _fit_additive_multiscale_1d_rkhs_model(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    is_binary: bool,
    sample_weight: np.ndarray | None = None,
    rel_scores: np.ndarray | None = None,
    allow_null: bool = True,
    swap_symmetrize: bool = False,
    anti_symmetrize: bool = False,
    max_cols: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Textbook Additive Multi-Scale 1D RKHS / GAM learner via exact symmetric 1D Grid-Nystrom.

    Models ``f(x) = b0 + sum_{j in S} f_j(x_j)`` with multi-scale 1D RBF kernels
    ``bw in {0.05, 0.14, 0.45}`` placed in separate ridge blocks (plus linear main effects)
    so exact LOO block-ridge automatically tunes or zeros out fine scales when absent.
    Strictly ``tr``-fitted, exact ``0.0`` query-batch independent, exact sign-flip, row-order,
    column-permutation, treatment-swap, and affine-y equivariant.
    """
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 24 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    is_bin_col, _ = _binary_col_mask(X_tr)
    r_sc = _marginal_relevance_scores(X_tr, y_tr) if rel_scores is None else np.asarray(rel_scores, dtype=np.float64)
    keys = _canonical_col_keys(X_tr, sign_canonicalize=True)
    cont_cands = [
        j for j in range(p)
        if (not is_bin_col[j]) and float(np.std(X_tr[:, j])) > 1e-8 and len(np.unique(X_tr[:, j])) >= 12
    ]
    if not cont_cands:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
    # Canonical class-level near-duplicate deduplication (|r| < 0.96) without ever splitting
    # a tied equivalence class at max_cols (P0-05).
    cand_items = sorted(
        (((-round(float(r_sc[j]), 7), keys[j]), j) for j in cont_cands),
        key=lambda t: t[0],
    )
    sel_cols: list[int] = []
    sel_unit: list[np.ndarray] = []
    idx_c = 0
    n_cands = len(cand_items)
    while idx_c < n_cands:
        ek_c = cand_items[idx_c][0]
        end_c = idx_c + 1
        while end_c < n_cands and cand_items[end_c][0] == ek_c:
            end_c += 1
        grp_cols: list[int] = []
        grp_units: list[np.ndarray] = []
        for pos_c in range(idx_c, end_c):
            j = cand_items[pos_c][1]
            xc = X_tr[:, j] - float(np.mean(X_tr[:, j]))
            xn = float(np.linalg.norm(xc))
            if xn <= 1e-10:
                continue
            xu = xc / xn
            if all(abs(float(xu @ prev)) < 0.96 for prev in sel_unit):
                grp_cols.append(j)
                grp_units.append(xu)
        if grp_cols:
            if len(sel_cols) + len(grp_cols) <= int(max_cols):
                sel_cols.extend(grp_cols)
                sel_unit.extend(grp_units)
            elif len(sel_cols) == 0 and len(grp_cols) <= 2 * int(max_cols):
                sel_cols.extend(grp_cols)
                sel_unit.extend(grp_units)
                break
            else:
                break
        idx_c = end_c
    if not sel_cols:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    # Standardize selected continuous features strictly on tr
    d_sel = len(sel_cols)
    Zt = np.zeros((n_tr, d_sel), dtype=np.float64)
    Zv = np.zeros((X_va.shape[0], d_sel), dtype=np.float64)
    Zq = np.zeros((n_q, d_sel), dtype=np.float64) if X_q is not None else None
    lims = np.zeros(d_sel, dtype=np.float64)
    for k_i, j in enumerate(sel_cols):
        mu_j = float(np.mean(X_tr[:, j]))
        sd_j = max(float(np.std(X_tr[:, j] - mu_j)), 1e-8)
        zt_j = np.clip((X_tr[:, j] - mu_j) / sd_j, -6.0, 6.0)
        Zt[:, k_i] = zt_j
        Zv[:, k_i] = np.clip((X_va[:, j] - mu_j) / sd_j, -6.0, 6.0)
        if Zq is not None and X_q is not None:
            Zq[:, k_i] = np.clip((X_q[:, j] - mu_j) / sd_j, -6.0, 6.0)
        qlo, qhi = np.quantile(zt_j, [0.005, 0.995])
        lims[k_i] = float(np.clip(max(abs(float(qlo)), abs(float(qhi)), 1.5), 1.5, 4.5))

    def _build_1d_kernel_basis(
        k_i: int, bw: float, m_grid: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        lim = float(lims[k_i])
        g = np.linspace(-lim, lim, int(m_grid), dtype=np.float64)
        inv_2bw2 = 0.5 / (float(bw) * float(bw))
        dg = g[:, None] - g[None, :]
        Kgg = np.exp(-inv_2bw2 * (dg * dg))
        Kgg = 0.5 * (Kgg + Kgg.T)
        Kgg[np.diag_indices_from(Kgg)] += 1e-6
        ev, U = np.linalg.eigh(Kgg)
        ord_e = np.argsort(ev)[::-1]
        ev, U = ev[ord_e], U[:, ord_e]
        keep_e = ev > max(1e-6 * float(ev[0]), 1e-10)
        ev, U = ev[keep_e], U[:, keep_e]
        if ev.size == 0:
            return (
                np.zeros((n_tr, 0), dtype=np.float64),
                np.zeros((X_va.shape[0], 0), dtype=np.float64),
                (np.zeros((n_q, 0), dtype=np.float64) if Zq is not None else None),
            )
        for r_c in range(U.shape[1]):
            if U[int(np.argmax(np.abs(U[:, r_c]))), r_c] < 0.0:
                U[:, r_c] *= -1.0
        W_g = np.ascontiguousarray(U / np.sqrt(ev)[None, :], dtype=np.float64)
        dt_j = Zt[:, k_i : k_i + 1] - g[None, :]
        Phi_t = np.exp(-inv_2bw2 * (dt_j * dt_j)) @ W_g
        mu_p = np.mean(Phi_t, axis=0, keepdims=True)
        Phi_t = Phi_t - mu_p
        # Unit mean kernel diagonal: (1/n) tr(Phi_t Phi_t^T) = 1.0 (dimension-independent lambda scale)
        rms = max(float(np.sqrt(np.mean(np.sum(Phi_t * Phi_t, axis=1)))), 1e-8)
        dv_j = Zv[:, k_i : k_i + 1] - g[None, :]
        Phi_v = (np.exp(-inv_2bw2 * (dv_j * dv_j)) @ W_g - mu_p) / rms
        if Zq is not None:
            dq_j = Zq[:, k_i : k_i + 1] - g[None, :]
            Phi_q = (_row_indep_matmul(np.exp(-inv_2bw2 * (dq_j * dq_j)), W_g) - mu_p) / rms
        else:
            Phi_q = None
        return Phi_t / rms, Phi_v, Phi_q

    # Textbook Sparse Additive Multi-Scale 1D RKHS (SPAM / COSSO via exact LOO block-ridge):
    # - Geometric bandwidth ladder bw in {0.05, 0.15, 0.45, 1.35} (HG9-I2-2)
    # - Top-6 continuous features each receive an individual bw=0.15 block ("f_0".."f_5") so exact
    #   LOO block-ridge zeros out noise features (lambda=inf) without over-shrinking smooth 1D curves.
    # - Separate fine ("fine", bw=0.05 over top-4) and broad ("broad", bw in {0.45, 1.35}) blocks
    #   plus linear main effects ("main") let LOO isolate sharp spikes only where present.
    b_tr_d: dict[str, np.ndarray] = {"main": Zt}
    b_va_d: dict[str, np.ndarray] = {"main": Zv}
    b_q_d: dict[str, np.ndarray] | None = {"main": Zq} if Zq is not None else None
    n_indiv = min(d_sel, 6)
    for k_i in range(n_indiv):
        ft_s, fv_s, fq_s = _build_1d_kernel_basis(k_i, 0.15, 28)
        if ft_s.shape[1] > 0:
            b_tr_d[f"f_{k_i}"] = ft_s
            b_va_d[f"f_{k_i}"] = fv_s
            if b_q_d is not None and fq_s is not None:
                b_q_d[f"f_{k_i}"] = fq_s

    fn_t: list[np.ndarray] = []
    fn_v: list[np.ndarray] = []
    fn_q: list[np.ndarray] = []
    for k_i in range(min(d_sel, 4)):
        ft_s, fv_s, fq_s = _build_1d_kernel_basis(k_i, 0.05, 48)
        if ft_s.shape[1] > 0:
            fn_t.append(ft_s)
            fn_v.append(fv_s)
            if fq_s is not None:
                fn_q.append(fq_s)
    if fn_t:
        Ft_f = np.hstack(fn_t)
        Fv_f = np.hstack(fn_v)
        rms_f = max(float(np.sqrt(np.mean(np.sum(Ft_f * Ft_f, axis=1)))), 1e-8)
        b_tr_d["fine"] = Ft_f / rms_f
        b_va_d["fine"] = Fv_f / rms_f
        if b_q_d is not None and fn_q:
            b_q_d["fine"] = np.hstack(fn_q) / rms_f

    br_t: list[np.ndarray] = []
    br_v: list[np.ndarray] = []
    br_q: list[np.ndarray] = []
    for k_i in range(d_sel):
        for bw_v, m_g in ((0.45, 12), (1.35, 8)):
            ft_s, fv_s, fq_s = _build_1d_kernel_basis(k_i, bw_v, m_g)
            if ft_s.shape[1] > 0:
                br_t.append(ft_s)
                br_v.append(fv_s)
                if fq_s is not None:
                    br_q.append(fq_s)
    if br_t:
        Ft_b = np.hstack(br_t)
        Fv_b = np.hstack(br_v)
        rms_b = max(float(np.sqrt(np.mean(np.sum(Ft_b * Ft_b, axis=1)))), 1e-8)
        b_tr_d["broad"] = Ft_b / rms_b
        b_va_d["broad"] = Fv_b / rms_b
        if b_q_d is not None and br_q:
            b_q_d["broad"] = np.hstack(br_q) / rms_b

    k_ord = tuple(b_tr_d.keys())
    empty_n = {nm: [] for nm in k_ord}
    bf_kt = _BlockBundle(b_tr_d, empty_n, k_ord)
    bf_kv = _BlockBundle(b_va_d, empty_n, k_ord)
    bf_kq = _BlockBundle(b_q_d, empty_n, k_ord) if (b_q_d is not None and len(b_q_d) == len(k_ord)) else None

    if is_binary:
        jb_k = _fit_joint_block_ridge(bf_kt, y_tr, allow_null_primary=True, extra_block_improve_tol=1e-4)
        # Keep only active blocks with non-trivial relative ridge weight (>= 1e-3) to keep L-BFGS fast & well-conditioned
        act_lams = [lam for lam in jb_k.lambdas if np.isfinite(lam) and lam > 0.0]
        if not act_lams:
            return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
        lam_ref = min(act_lams)
        keep_blk = [
            m for m, lam in enumerate(jb_k.lambdas)
            if np.isfinite(lam) and lam > 0.0 and (lam_ref / lam) >= 1e-3
        ]
        if not keep_blk:
            return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
        ct_l = jb_k._centered_blocks(bf_kt)
        cv_l = jb_k._centered_blocks(bf_kv)
        cq_l = jb_k._centered_blocks(bf_kq) if bf_kq is not None else None
        scales_k = [math.sqrt(lam_ref / max(jb_k.lambdas[m], 1e-8)) for m in keep_blk]
        Phi_t = np.ascontiguousarray(np.hstack([ct_l[m] * sc for m, sc in zip(keep_blk, scales_k, strict=True)]))
        Phi_v = np.ascontiguousarray(np.hstack([cv_l[m] * sc for m, sc in zip(keep_blk, scales_k, strict=True)]))
        Phi_q = (
            np.ascontiguousarray(np.hstack([cq_l[m] * sc for m, sc in zip(keep_blk, scales_k, strict=True)]))
            if cq_l is not None
            else None
        )
        base = float(np.clip(lam_ref * 0.25, 0.05, 50.0))
        grid = tuple(max(0.02, base * mult) for mult in (2.0, 0.5, 0.12, 0.03))
        in_f2 = (inner_folds % 2) if inner_folds is not None else None

        def _one_b(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            b0, c = _fit_l2_logistic_cv(Phi_t, y_in, in_f2, lam_grid=grid)
            pt = np.clip(expit(np.clip(b0 + Phi_t @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pv = np.clip(expit(np.clip(b0 + Phi_v @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pq = np.clip(expit(np.clip(b0 + _row_indep_matvec(Phi_q, c), -30.0, 30.0)), _EPS, 1.0 - _EPS) if Phi_q is not None else None
            return pt, pv, pq

        p1t, p1v, p1q = _one_b(y_tr)
        if not swap_symmetrize:
            return p1t, p1v, p1q
        p0t, p0v, p0q = _one_b(1.0 - y_tr)
        return (
            0.5 * (p1t + (1.0 - p0t)),
            0.5 * (p1v + (1.0 - p0v)),
            (0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None),
        )

    def _one_r(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        jb_r = _fit_joint_block_ridge(
            bf_kt, y_in, sample_weight=w, allow_null_primary=allow_null, extra_block_improve_tol=1e-4
        )
        return jb_r.predict(bf_kt), jb_r.predict(bf_kv), (jb_r.predict(bf_kq) if bf_kq is not None else None)

    pt_p, pv_p, pq_p = _one_r(y_tr)
    if not anti_symmetrize:
        return pt_p, pv_p, pq_p
    pt_n, pv_n, pq_n = _one_r(-y_tr)
    return (
        0.5 * (pt_p - pt_n),
        0.5 * (pv_p - pv_n),
        (0.5 * (pq_p - pq_n) if (pq_p is not None and pq_n is not None) else None),
    )


def _fit_multiscale_rbf_laplacian_model(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    is_binary: bool,
    sample_weight: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    allow_null: bool = True,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """V3.3 rotation- & permutation-invariant multi-scale RBF + Euclidean Laplacian kernel model."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 14 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    if p > 64:
        ad = _CanonicalFeatureAdapter(max_cols=64)
        sc = _marginal_relevance_scores(X_tr, y_tr) if scores is None else scores
        Xt_tr = ad.fit_transform(X_tr, scores=sc)
        Xt_va = ad.transform(X_va)
        Xt_q = ad.transform(X_q) if X_q is not None else None
    else:
        # Center + scalar-RMS scale so orthogonal rotations X -> X Q preserve pairwise distances exactly!
        mu_x = np.mean(X_tr, axis=0, keepdims=True)
        Xc = X_tr - mu_x
        sd_cols = np.std(Xc, axis=0)
        pos_sd = sd_cols[sd_cols > 1e-8]
        if pos_sd.size > 0 and float(np.max(pos_sd) / np.min(pos_sd)) <= 20.0:
            rms_x = max(float(np.sqrt(np.mean(Xc * Xc))), 1e-8)
            Xt_tr = Xc / rms_x
            Xt_va = (X_va - mu_x) / rms_x
            Xt_q = ((X_q - mu_x) / rms_x) if X_q is not None else None
        else:
            sc_c = np.where(sd_cols > 1e-8, sd_cols, 1.0)
            Xt_tr = Xc / sc_c[None, :]
            Xt_va = (X_va - mu_x) / sc_c[None, :]
            Xt_q = ((X_q - mu_x) / sc_c[None, :]) if X_q is not None else None

    def _sc(Zt: np.ndarray, Zv: np.ndarray, Zq: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        rms = max(float(np.sqrt(np.mean(Zt * Zt))), 1e-8) if Zt.shape[1] else 1.0
        return Zt / rms, Zv / rms, (Zq / rms if Zq is not None else None)

    specs = (
        ("rbf05", "rbf", 0.5, 32),
        ("rbf20", "rbf", 2.0, 32),
        ("lap05", "laplacian", 0.5, 32),
        ("lap20", "laplacian", 2.0, 32),
    )
    b_tr_d: dict[str, np.ndarray] = {}
    b_va_d: dict[str, np.ndarray] = {}
    b_q_d: dict[str, np.ndarray] | None = {} if Xt_q is not None else None
    for nm, kind, g_s, rk in specs:
        km = _ScalableNystromKernelMap(kind, gamma_scale=g_s, max_rank=rk)
        Zt = km.fit_transform(Xt_tr, None)
        if Zt.shape[1] == 0:
            continue
        Zv = km.transform(Xt_va)
        Zq = km.transform(Xt_q) if Xt_q is not None else None
        Zt, Zv, Zq = _sc(Zt, Zv, Zq)
        b_tr_d[nm], b_va_d[nm] = Zt, Zv
        if b_q_d is not None and Zq is not None:
            b_q_d[nm] = Zq

    if not b_tr_d:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)
    k_ord = tuple(b_tr_d.keys())
    empty_n = {nm: [] for nm in k_ord}
    bf_kt = _BlockBundle(b_tr_d, empty_n, k_ord)
    bf_kv = _BlockBundle(b_va_d, empty_n, k_ord)
    bf_kq = _BlockBundle(b_q_d, empty_n, k_ord) if b_q_d is not None else None

    if is_binary:
        jb_k = _fit_joint_block_ridge(bf_kt, y_tr, allow_null_primary=True)
        Phi_t, lam_ref = jb_k.build_scaled_matrix(bf_kt)
        Phi_v, _ = jb_k.build_scaled_matrix(bf_kv)
        Phi_q = jb_k.build_scaled_matrix(bf_kq)[0] if bf_kq is not None else None
        base = float(np.clip(lam_ref * 0.25, 0.2, 60.0))
        grid = (base * 8.0, base * 2.0, base * 0.5, base * 0.15)
        in_f2 = (inner_folds % 2) if inner_folds is not None else None

        def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            b0, c = _fit_l2_logistic_cv(Phi_t, y_in, in_f2, lam_grid=grid)
            pt = np.clip(expit(np.clip(b0 + Phi_t @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pv = np.clip(expit(np.clip(b0 + Phi_v @ c, -30.0, 30.0)), _EPS, 1.0 - _EPS)
            pq = np.clip(expit(np.clip(b0 + _row_indep_matvec(Phi_q, c), -30.0, 30.0)), _EPS, 1.0 - _EPS) if Phi_q is not None else None
            return pt, pv, pq

        p1t, p1v, p1q = _one(y_tr)
        if not swap_symmetrize:
            return p1t, p1v, p1q
        p0t, p0v, p0q = _one(1.0 - y_tr)
        return (
            0.5 * (p1t + (1.0 - p0t)),
            0.5 * (p1v + (1.0 - p0v)),
            (0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None),
        )

    jb_k = _fit_joint_block_ridge(bf_kt, y_tr, sample_weight=w, allow_null_primary=allow_null)
    return jb_k.predict(bf_kt), jb_k.predict(bf_kv), (jb_k.predict(bf_kq) if bf_kq is not None else None)


def _check_evaluation_predictions(
    name: str, validation: np.ndarray, query: np.ndarray | None,
) -> None:
    """A bad evaluation row must never switch off an expert for other rows."""
    if not np.isfinite(validation).all() or (query is not None and not np.isfinite(query).all()):
        raise ValueError(f"Non-finite {name} evaluation prediction")


def _fit_residual_mlp_model(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    is_binary: bool,
    sample_weight: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    is_refit: bool = True,
    seed: int = 0,
    swap_symmetrize: bool = False,
    anti_symmetrize: bool = False,
    fallbacks: list[dict[str, Any]] | None = None,
    stage_label: str = "resmlp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """V3.3 single-threaded CPU PyTorch ResidualMLP (2 residual blocks, SiLU+LN+Dropout+AdamW).

    Genuinely rotation- & order-invariant feature-learning neural net (uses ALL columns
    unscreened with scalar-RMS centering for p <= 64) with early stopping strictly inside tr.
    """
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w = w / max(float(np.mean(w)), 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    v = float(np.clip(ym, 1e-4, 1.0 - 1e-4)) if is_binary else ym
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 36 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        if fallbacks is not None:
            fallbacks.append({"stage": stage_label, "candidate": "resmlp", "reason": f"import_error: {type(exc).__name__}: {exc}"})
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    torch.set_num_threads(1)

    ad = _CanonicalFeatureAdapter(max_cols=64)
    sc = (_marginal_relevance_scores(X_tr, y_tr) if scores is None else scores) if p > 64 else None
    Xt_tr = ad.fit_transform(X_tr, scores=sc)
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None

    Xt_tr = np.clip(np.where(np.isfinite(Xt_tr), Xt_tr, 0.0), -10.0, 10.0)
    Xt_va = np.clip(np.where(np.isfinite(Xt_va), Xt_va, 0.0), -10.0, 10.0)
    Xt_q = np.clip(np.where(np.isfinite(Xt_q), Xt_q, 0.0), -10.0, 10.0) if Xt_q is not None else None
    d_in = Xt_tr.shape[1]
    if d_in == 0:
        return np.full(n_tr, v), np.full(X_va.shape[0], v), (np.full(n_q, v) if X_q is not None else None)

    hidden = 64 if is_refit else 48
    max_epochs = 110 if is_refit else 65
    patience = 14 if is_refit else 10

    class _ResMLP(nn.Module):
        def __init__(self, in_dim: int, h_dim: int) -> None:
            super().__init__()
            self.in_proj = nn.Linear(in_dim, h_dim)
            self.in_ln = nn.LayerNorm(h_dim)
            self.b1_ln = nn.LayerNorm(h_dim)
            self.b1_fc1 = nn.Linear(h_dim, h_dim)
            self.b1_fc2 = nn.Linear(h_dim, h_dim)
            self.b2_ln = nn.LayerNorm(h_dim)
            self.b2_fc1 = nn.Linear(h_dim, h_dim)
            self.b2_fc2 = nn.Linear(h_dim, h_dim)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(0.10)
            self.head = nn.Linear(h_dim, 1)

        def forward(self, x: Any) -> Any:
            h = self.act(self.in_ln(self.in_proj(x)))
            h = h + self.drop(self.b1_fc2(self.act(self.b1_fc1(self.b1_ln(h)))))
            h = h + self.drop(self.b2_fc2(self.act(self.b2_fc1(self.b2_ln(h)))))
            return self.head(h).squeeze(-1)

    def _train_single(y_in: np.ndarray, run_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ym_in = float((w @ y_in) / np.sum(w))
        v_in = float(np.clip(ym_in, 1e-4, 1.0 - 1e-4)) if is_binary else ym_in
        if is_binary:
            y_loc, y_sc = 0.0, 1.0
            y_t = y_in.astype(np.float32)
        else:
            y_loc = ym_in
            y_sc = max(float(np.std(y_in)), 1e-6)
            y_t = ((y_in - y_loc) / y_sc).astype(np.float32)

        # Deterministic 15% internal early-stopping split strictly inside tr
        n_val = max(6, int(round(0.15 * n_tr)))
        rng_s = np.random.default_rng(run_seed + 911)
        if is_binary and np.unique(y_in > 0.5).size == 2:
            i0 = np.where(y_in < 0.5)[0]
            i1 = np.where(y_in >= 0.5)[0]
            nv0 = max(1, min(len(i0) - 1, int(round(0.15 * len(i0)))))
            nv1 = max(1, min(len(i1) - 1, int(round(0.15 * len(i1)))))
            val_idx = np.concatenate([rng_s.permutation(i0)[:nv0], rng_s.permutation(i1)[:nv1]])
        else:
            val_idx = rng_s.permutation(n_tr)[:n_val]
        val_mask = np.zeros(n_tr, dtype=bool)
        val_mask[val_idx] = True
        fit_idx = np.where(~val_mask)[0]
        if fit_idx.size < 16 or val_idx.size < 4:
            return np.full(n_tr, v_in), np.full(X_va.shape[0], v_in), (np.full(n_q, v_in) if Xt_q is not None else None)

        prev_rng = torch.get_rng_state()
        fitted = False
        try:
            torch.manual_seed(run_seed)
            net = _ResMLP(d_in, hidden)
            # Initialize output bias to target mean/logit for fast stable convergence
            with torch.no_grad():
                net.head.bias.fill_(float(logit(np.clip(ym_in, 1e-3, 1.0 - 1e-3))) if is_binary else 0.0)

            X_fit_t = torch.from_numpy(Xt_tr[fit_idx].astype(np.float32))
            y_fit_t = torch.from_numpy(y_t[fit_idx])
            w_fit_t = torch.from_numpy(w[fit_idx].astype(np.float32))
            X_val_t = torch.from_numpy(Xt_tr[val_idx].astype(np.float32))
            y_val_t = torch.from_numpy(y_t[val_idx])
            w_val_t = torch.from_numpy(w[val_idx].astype(np.float32))

            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
            bce = nn.BCEWithLogitsLoss(reduction="none") if is_binary else None

            def _eval_loss(pred: Any, targ: Any, wt: Any) -> Any:
                if bce is not None:
                    return torch.mean(wt * bce(pred, targ))
                return torch.mean(wt * (pred - targ) ** 2)

            best_loss = float("inf")
            best_state: dict[str, Any] | None = None
            bad_ep = 0
            bs = 128 if fit_idx.size > 192 else int(fit_idx.size)
            n_fit = int(fit_idx.size)

            for ep in range(max_epochs):
                net.train()
                if bs >= n_fit:
                    opt.zero_grad(set_to_none=True)
                    loss = _eval_loss(net(X_fit_t), y_fit_t, w_fit_t)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                else:
                    perm_t = torch.randperm(n_fit)
                    for st_i in range(0, n_fit, bs):
                        mb = perm_t[st_i : st_i + bs]
                        opt.zero_grad(set_to_none=True)
                        loss = _eval_loss(net(X_fit_t[mb]), y_fit_t[mb], w_fit_t[mb])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()

                net.eval()
                with torch.no_grad():
                    vl = float(_eval_loss(net(X_val_t), y_val_t, w_val_t).item())
                if not math.isfinite(vl):
                    break
                if vl < best_loss - 1e-5:
                    best_loss = vl
                    best_state = {k: val.detach().clone() for k, val in net.state_dict().items()}
                    bad_ep = 0
                else:
                    bad_ep += 1
                    if bad_ep >= patience:
                        break

            if best_state is None:
                return np.full(n_tr, v_in), np.full(X_va.shape[0], v_in), (np.full(n_q, v_in) if Xt_q is not None else None)
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                ot = net(torch.from_numpy(Xt_tr.astype(np.float32))).numpy().astype(np.float64)
                fitted = True
                ov = net(torch.from_numpy(Xt_va.astype(np.float32))).numpy().astype(np.float64)
                if Xt_q is not None:
                    xq_t = torch.from_numpy(Xt_q.astype(np.float32))
                    oq = np.array(
                        [float(net(xq_t[ri : ri + 1]).item()) for ri in range(int(xq_t.shape[0]))],
                        dtype=np.float64,
                    )
                else:
                    oq = None
            if is_binary:
                pt = np.clip(expit(np.clip(ot, -25.0, 25.0)), _EPS, 1.0 - _EPS)
                pv = np.clip(expit(np.clip(ov, -25.0, 25.0)), _EPS, 1.0 - _EPS)
                pq = np.clip(expit(np.clip(oq, -25.0, 25.0)), _EPS, 1.0 - _EPS) if oq is not None else None
            else:
                pt = y_loc + y_sc * ot
                pv = y_loc + y_sc * ov
                pq = (y_loc + y_sc * oq) if oq is not None else None
            _check_evaluation_predictions("resmlp", pv, pq)
            if not np.isfinite(pt).all():
                if fallbacks is not None:
                    fallbacks.append({"stage": stage_label, "candidate": "resmlp", "reason": "nonfinite_predictions"})
                return np.full(n_tr, v_in), np.full(X_va.shape[0], v_in), (np.full(n_q, v_in) if Xt_q is not None else None)
            return pt, pv, pq
        except Exception as exc:
            if fitted:
                raise
            if fallbacks is not None:
                fallbacks.append({"stage": stage_label, "candidate": "resmlp", "reason": f"train_error: {type(exc).__name__}: {exc}"})
            return np.full(n_tr, v_in), np.full(X_va.shape[0], v_in), (np.full(n_q, v_in) if Xt_q is not None else None)
        finally:
            torch.set_rng_state(prev_rng)

    t1, v1, q1 = _train_single(y_tr, seed)
    if is_binary and swap_symmetrize:
        t0, v0, q0 = _train_single(1.0 - y_tr, seed)
        return (
            0.5 * (t1 + (1.0 - t0)),
            0.5 * (v1 + (1.0 - v0)),
            (0.5 * (q1 + (1.0 - q0)) if (q1 is not None and q0 is not None) else None),
        )
    if (not is_binary) and anti_symmetrize:
        tn, vn, qn = _train_single(-y_tr, seed)
        return (
            0.5 * (t1 - tn),
            0.5 * (v1 - vn),
            (0.5 * (q1 - qn) if (q1 is not None and qn is not None) else None),
        )
    return t1, v1, q1


def _fit_sparse_lasso_v33(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    *,
    sample_weight: np.ndarray | None = None,
    rao_W: np.ndarray | None = None,
    rao_R: np.ndarray | None = None,
    rao_wp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """V3.3 strong-L1 (l1_ratio=0.95) + relaxed-support CV sparse candidate for high-dim noise."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    ws = float(np.sum(w))
    y_mean = float((w @ y_tr) / ws)
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < 16 or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, y_mean), np.full(X_va.shape[0], y_mean), (np.full(n_q, y_mean) if X_q is not None else None)

    is_rao = rao_W is not None and rao_R is not None
    sc_init = (
        _cate_rao_scores(X_tr, rao_W, rao_R, rao_wp, include_quad=False)
        if is_rao
        else (_univariate_t_scores(X_tr, y_tr, sample_weight=w) ** 2)
    )
    ad = _CanonicalFeatureAdapter(max_cols=min(p, 384))
    Xt_tr = ad.fit_transform(X_tr, scores=sc_init if p > 384 else None)
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None

    if inner_folds is not None and len(np.unique(inner_folds)) >= 2:
        cv_f = inner_folds
    else:
        cv_f = np.arange(n_tr, dtype=np.int64) % 3 if n_tr >= 24 else np.arange(n_tr, dtype=np.int64) % 2
    uniq = np.unique(cv_f)

    l1_r = 0.95
    if is_rao:
        assert rao_W is not None and rao_R is not None
        wp = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
        w2 = wp * (rao_W * rao_W)
        ws2 = max(float(np.sum(w2)), 1e-12)
        xm = (w2 @ Xt_tr) / ws2
        psi0 = float(np.dot(wp * rao_W, rao_R) / ws2)
        corr_max = float(np.max(np.abs((Xt_tr - xm[None, :]).T @ (wp * rao_W * (rao_R - rao_W * psi0))))) / max(ws2 * l1_r, 1e-12)
    else:
        xm = (w @ Xt_tr) / ws
        corr_max = float(np.max(np.abs((Xt_tr - xm[None, :]).T @ (w * (y_tr - y_mean))))) / max(ws * l1_r, 1e-12)

    if corr_max < 1e-10:
        return np.full(n_tr, y_mean), np.full(X_va.shape[0], y_mean), (np.full(n_q, y_mean) if Xt_q is not None else None)

    alpha_grid = corr_max * np.array([0.55, 0.35, 0.20, 0.10, 0.04], dtype=np.float64)
    best_loss = float("inf")
    best_cfg: tuple[float, bool] = (float(alpha_grid[0]), False)

    def _loss(pred: np.ndarray) -> float:
        if is_rao:
            assert rao_W is not None and rao_R is not None
            wp_l = np.ones(n_tr, dtype=np.float64) if rao_wp is None else rao_wp
            return float(np.mean(wp_l * (rao_R - rao_W * pred) ** 2))
        return float(np.average((y_tr - pred) ** 2, weights=w))

    def _fit_relaxed_sub(
        X_fit: np.ndarray, X_pred: np.ndarray, X_pred_q: np.ndarray | None,
        idx_fit: np.ndarray, sup: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if is_rao:
            assert rao_W is not None and rao_R is not None
            wp_i = np.ones(len(idx_fit), dtype=np.float64) if rao_wp is None else rao_wp[idx_fit]
            wi_r = rao_W[idx_fit]
            ri_r = rao_R[idx_fit]
            w2_i = wp_i * (wi_r * wi_r)
            ws_i = max(float(np.sum(w2_i)), 1e-12)
            xm_i = (w2_i @ X_fit[:, sup]) / ws_i
            psi_i = float(np.dot(wp_i * wi_r, ri_r) / ws_i)
            sw_i = np.sqrt(wp_i)
            Z_i = (X_fit[:, sup] - xm_i[None, :]) * (sw_i * wi_r)[:, None]
            u_i = sw_i * (ri_r - wi_r * psi_i)
            lam_r = max(1.0 * (ws_i / max(len(idx_fit), 1)), 0.005 * ws_i)
            coef_r = _solve_ridge_system(Z_i, u_i, lam_r)
            pv = psi_i + (X_pred[:, sup] - xm_i[None, :]) @ coef_r
            pq = (psi_i + _row_indep_matvec(X_pred_q[:, sup] - xm_i[None, :], coef_r)) if X_pred_q is not None else None
            return pv, pq
        w_i = w[idx_fit]
        ws_i = max(float(np.sum(w_i)), 1e-12)
        xm_i = (w_i @ X_fit[:, sup]) / ws_i
        ym_i = float((w_i @ y_tr[idx_fit]) / ws_i)
        sw_i = np.sqrt(w_i)
        lam_r = max(1.0 * (ws_i / max(len(idx_fit), 1)), 0.005 * ws_i)
        coef_r = _solve_ridge_system(
            (X_fit[:, sup] - xm_i[None, :]) * sw_i[:, None], (y_tr[idx_fit] - ym_i) * sw_i, lam_r
        )
        pv = ym_i + (X_pred[:, sup] - xm_i[None, :]) @ coef_r
        pq = (ym_i + _row_indep_matvec(X_pred_q[:, sup] - xm_i[None, :], coef_r)) if X_pred_q is not None else None
        return pv, pq

    # Null baseline loss
    best_loss = _loss(np.full(n_tr, y_mean, dtype=np.float64))
    best_cfg = (-1.0, False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = {
            int(ik): ElasticNet(alpha=float(alpha_grid[0]), l1_ratio=l1_r, max_iter=500, tol=1e-4, warm_start=True)
            for ik in uniq
        }
        for av in alpha_grid:
            oof_raw = np.full(n_tr, np.nan, dtype=np.float64)
            oof_rel = np.full(n_tr, np.nan, dtype=np.float64)
            for ik in uniq:
                itr_m = cv_f != ik
                iva_m = cv_f == ik
                itr_idx = np.where(itr_m)[0]
                en = models[int(ik)]
                en.alpha = float(av)
                en.fit(Xt_tr[itr_m], y_tr[itr_m], sample_weight=w[itr_m])
                p_va = np.asarray(en.predict(Xt_tr[iva_m]), dtype=np.float64)
                oof_raw[iva_m] = p_va
                sup = np.where(np.abs(en.coef_) > 1e-6)[0]
                if 1 <= len(sup) <= min(20, int(len(itr_idx)) // 4):
                    oof_rel[iva_m], _ = _fit_relaxed_sub(Xt_tr[itr_m], Xt_tr[iva_m], None, itr_idx, sup)
                else:
                    oof_rel[iva_m] = p_va
            for rel_f, oof in ((False, oof_raw), (True, oof_rel)):
                if np.all(np.isfinite(oof)):
                    lv = _loss(oof)
                    if lv < best_loss:
                        best_loss, best_cfg = lv, (float(av), rel_f)

        if best_cfg[0] < 0.0:
            return np.full(n_tr, y_mean), np.full(X_va.shape[0], y_mean), (np.full(n_q, y_mean) if Xt_q is not None else None)

        en_f = ElasticNet(alpha=best_cfg[0], l1_ratio=l1_r, max_iter=800, tol=1e-5).fit(
            Xt_tr, y_tr, sample_weight=w
        )
        sup_f = np.where(np.abs(en_f.coef_) > 1e-6)[0]
        if best_cfg[1] and 1 <= len(sup_f) <= min(24, n_tr // 4):
            all_idx = np.arange(n_tr, dtype=np.int64)
            pt, _ = _fit_relaxed_sub(Xt_tr, Xt_tr, None, all_idx, sup_f)
            pv, pq = _fit_relaxed_sub(Xt_tr, Xt_va, Xt_q, all_idx, sup_f)
            return pt, pv, pq
        pt = np.asarray(en_f.predict(Xt_tr), dtype=np.float64)
        pv = np.asarray(en_f.predict(Xt_va), dtype=np.float64)
        pq = (float(en_f.intercept_) + _row_indep_matvec(Xt_q, en_f.coef_)) if Xt_q is not None else None
        return pt, pv, pq


def _fit_extratrees_binary(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    scores: np.ndarray | None = None,
    n_estimators: int = 40,
    max_depth: int = 6,
    seed: int = 0,
    r9_smooth_max_features: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Canonicalized ExtraTreesClassifier (100% unscreened for p <= 64; Gini is swap-symmetric)."""
    n_tr, p = X_tr.shape
    pb = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    n_q = 0 if X_q is None else X_q.shape[0]
    msl = max(4, int(round(3.0 + 0.35 * math.sqrt(max(n_tr, 1)))))
    if p == 0 or n_tr < max(16, 2 * msl) or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], pb), (np.full(n_q, pb) if X_q is not None else None)

    ad = _CanonicalFeatureAdapter(max_cols=64)
    Xt_tr = ad.fit_transform(X_tr, scores=scores if p > 64 else None)
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None
    yi = (y_tr > 0.5).astype(np.int64)
    if np.unique(yi).size < 2:
        return np.full(X_va.shape[0], pb), (np.full(n_q, pb) if Xt_q is not None else None)
    mf_et: str | float = (
        (0.75 if Xt_tr.shape[1] <= 32 else "sqrt")
        if r9_smooth_max_features
        else ("sqrt" if Xt_tr.shape[1] > 16 else 0.75)
    )
    clf = ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=msl,
        max_features=mf_et,
        n_jobs=1,
        random_state=seed,
    ).fit(Xt_tr, yi)
    pv = np.clip(clf.predict_proba(Xt_va)[:, 1], _EPS, 1.0 - _EPS)
    pq = np.clip(clf.predict_proba(Xt_q)[:, 1], _EPS, 1.0 - _EPS) if Xt_q is not None else None
    return pv, pq


def _fit_extratrees_reg(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    n_estimators: int = 40,
    max_depth: int = 6,
    seed: int = 0,
    r9_anti_sym: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Canonicalized ExtraTreesRegressor (100% unscreened for p <= 64; exact anti-symmetry)."""
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w = w / max(float(np.mean(w)), 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    n_q = 0 if X_q is None else X_q.shape[0]
    msl = max(4, int(round(3.0 + 0.35 * math.sqrt(max(n_tr, 1)))))
    if p == 0 or n_tr < max(16, 2 * msl) or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, ym), np.full(X_va.shape[0], ym), (np.full(n_q, ym) if X_q is not None else None)

    ad = _CanonicalFeatureAdapter(max_cols=64)
    Xt_tr = ad.fit_transform(X_tr, scores=scores if p > 64 else None)
    Xt_va = ad.transform(X_va)
    Xt_q = ad.transform(X_q) if X_q is not None else None
    if r9_anti_sym:
        # Canonicalize (y_tr, w) to 1e-10 relative precision and anti-symmetrize so 1-ULP
        # float rounding in 1.0 - e never flips ExtraTrees split ties under A <-> 1 - A.
        yc = y_tr - ym
        sy = max(float(np.std(yc)), 1e-12)
        yu = np.round(yc / sy, 10)
        wu = np.maximum(np.round(w, 10), 1e-12)
        reg_p = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=msl,
            max_features="sqrt" if Xt_tr.shape[1] > 16 else 0.75,
            n_jobs=1,
            random_state=seed,
        ).fit(Xt_tr, yu, sample_weight=wu)
        reg_n = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=msl,
            max_features="sqrt" if Xt_tr.shape[1] > 16 else 0.75,
            n_jobs=1,
            random_state=seed,
        ).fit(Xt_tr, -yu, sample_weight=wu)
        pt = ym + 0.5 * sy * (np.asarray(reg_p.predict(Xt_tr), dtype=np.float64) - np.asarray(reg_n.predict(Xt_tr), dtype=np.float64))
        pv = ym + 0.5 * sy * (np.asarray(reg_p.predict(Xt_va), dtype=np.float64) - np.asarray(reg_n.predict(Xt_va), dtype=np.float64))
        pq = (
            ym + 0.5 * sy * (np.asarray(reg_p.predict(Xt_q), dtype=np.float64) - np.asarray(reg_n.predict(Xt_q), dtype=np.float64))
            if Xt_q is not None
            else None
        )
        return pt, pv, pq
    reg = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=msl,
        max_features="sqrt" if Xt_tr.shape[1] > 16 else 0.75,
        n_jobs=1,
        random_state=seed,
    ).fit(Xt_tr, y_tr, sample_weight=w)
    pt = np.asarray(reg.predict(Xt_tr), dtype=np.float64)
    pv = np.asarray(reg.predict(Xt_va), dtype=np.float64)
    pq = np.asarray(reg.predict(Xt_q), dtype=np.float64) if Xt_q is not None else None
    return pt, pv, pq


def _fit_lgb_binary(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    n_estimators: int = 55,
    max_depth: int = 3,
    num_leaves: int | None = None,
    min_child_samples: int | None = None,
    reg_lambda_mult: float = 1.0,
    seed: int = 0,
    swap_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    pb = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
    mc = (
        max(5, int(round(4.0 + 0.75 * math.sqrt(max(n_tr, 1)))))
        if min_child_samples is None
        else max(5, int(min_child_samples))
    )
    n_leaves = 7 if num_leaves is None else max(3, int(num_leaves))
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < max(20, 2 * mc) or float(np.std(y_tr)) < 1e-12:
        return np.full(X_va.shape[0], pb), (np.full(n_q, pb) if X_q is not None else None)
    reg_lam = (3.0 + 12.0 / math.sqrt(max(n_tr / 100.0, 0.25))) * float(reg_lambda_mult)

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        yi = (y_in > 0.5).astype(np.int64)
        if np.unique(yi).size < 2:
            p0 = float(np.clip(np.mean(y_in), 1e-4, 1.0 - 1e-4))
            return np.full(X_va.shape[0], p0), (np.full(n_q, p0) if X_q is not None else None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=n_estimators,
                max_depth=int(max_depth),
                num_leaves=n_leaves,
                learning_rate=0.05,
                min_child_samples=mc,
                reg_lambda=reg_lam,
                reg_alpha=0.25,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            ).fit(X_tr, yi)
            pv = np.clip(clf.predict_proba(X_va)[:, 1], _EPS, 1.0 - _EPS)
            pq = np.clip(clf.predict_proba(X_q)[:, 1], _EPS, 1.0 - _EPS) if X_q is not None else None
            return pv, pq

    p1v, p1q = _one(y_tr)
    if not swap_symmetrize:
        return p1v, p1q
    p0v, p0q = _one(1.0 - y_tr)
    return 0.5 * (p1v + (1.0 - p0v)), (0.5 * (p1q + (1.0 - p0q)) if (p1q is not None and p0q is not None) else None)


def _fit_lgb_reg(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    objective: str = "regression",
    huber_alpha: float = 1.35,
    is_cate: bool = False,
    n_estimators: int | None = None,
    max_depth: int = 3,
    num_leaves: int | None = None,
    min_child_samples: int | None = None,
    reg_lambda_mult: float = 1.0,
    seed: int = 0,
    anti_symmetrize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n_tr, p = X_tr.shape
    w = np.ones(n_tr, dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    w = w / max(float(np.mean(w)), 1e-12)
    ym = float((w @ y_tr) / np.sum(w))
    mc = (
        max(5, int(round((5.0 if is_cate else 4.0) + 0.75 * math.sqrt(max(n_tr, 1)))))
        if min_child_samples is None
        else max(5, int(min_child_samples))
    )
    n_leaves = (6 if is_cate else 7) if num_leaves is None else max(3, int(num_leaves))
    n_q = 0 if X_q is None else X_q.shape[0]
    if p == 0 or n_tr < max(20, 2 * mc) or float(np.std(y_tr)) < 1e-12:
        return np.full(n_tr, ym), np.full(X_va.shape[0], ym), (np.full(n_q, ym) if X_q is not None else None)
    reg_lam = (
        (
            (8.0 + 20.0 / math.sqrt(max(n_tr / 100.0, 0.25)))
            if is_cate
            else (3.0 + 12.0 / math.sqrt(max(n_tr / 100.0, 0.25)))
        )
        * float(reg_lambda_mult)
    )
    n_est = (45 if is_cate else 60) if n_estimators is None else int(n_estimators)

    def _one(y_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        kw: dict[str, Any] = dict(
            objective=objective,
            n_estimators=n_est,
            max_depth=int(max_depth),
            num_leaves=n_leaves,
            learning_rate=0.05,
            min_child_samples=mc,
            reg_lambda=reg_lam,
            reg_alpha=0.30 if is_cate else 0.20,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            random_state=seed,
            verbose=-1,
        )
        if objective == "huber":
            kw["alpha"] = max(float(huber_alpha), 1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = lgb.LGBMRegressor(**kw).fit(X_tr, y_in, sample_weight=w)
            pt = np.asarray(reg.predict(X_tr), dtype=np.float64)
            pv = np.asarray(reg.predict(X_va), dtype=np.float64)
            pq = np.asarray(reg.predict(X_q), dtype=np.float64) if X_q is not None else None
            return pt, pv, pq

    tp, vp, qp = _one(y_tr)
    if not anti_symmetrize:
        return tp, vp, qp
    tn, vn, qn = _one(-y_tr)
    return 0.5 * (tp - tn), 0.5 * (vp - vn), (0.5 * (qp - qn) if (qp is not None and qn is not None) else None)


def _mean_recenter_huber(
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    p_va: np.ndarray,
    p_q: np.ndarray | None,
    Xa_tr: np.ndarray,
    Xa_va: np.ndarray,
    Xa_q: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """2-step fold-local mean recentering restoring E[Y|X] under skew or outliers."""
    r_tr = y_tr - p_tr
    d0 = float(np.mean(r_tr))
    if len(r_tr) < 24:
        return p_va + d0, (p_q + d0 if p_q is not None else None)
    abs_r, med_r, d_aux = np.abs(r_tr), max(float(np.median(np.abs(r_tr))), 1e-4), min(Xa_tr.shape[1], 4)

    def _mk_s(p: np.ndarray, Xa: np.ndarray) -> np.ndarray:
        return np.column_stack([np.abs(p)] + ([Xa[:, :d_aux] ** 2] if d_aux else []))

    S_t, S_v = _mk_s(p_tr, Xa_tr), _mk_s(p_va, Xa_va)
    b0_s, w_s, _, _, _, _ = _fit_ridge_loocv_single(S_t, abs_r, allow_null=True, n_grid=9)
    s_t = np.maximum(b0_s + S_t @ w_s, 0.1 * med_r)
    s_v = np.maximum(b0_s + S_v @ w_s, 0.1 * med_r)
    if float(np.std(s_t)) > 1e-6:
        b0_d, w_d, lam_d, _, _, _ = _fit_ridge_loocv_single(s_t[:, None], r_tr, allow_null=True, n_grid=11)
        if np.isfinite(lam_d):
            pv_out = p_va + b0_d + s_v * w_d[0]
            pq_out = None
            if p_q is not None and Xa_q is not None:
                s_q = np.maximum(b0_s + _row_indep_matvec(_mk_s(p_q, Xa_q), w_s), 0.1 * med_r)
                pq_out = p_q + b0_d + s_q * w_d[0]
            return pv_out, pq_out
    return p_va + d0, (p_q + d0 if p_q is not None else None)


class _SmoothHuberFit:
    """Exact Owen (2007) scale-invariant Huber+L2 linear fit with tight L-BFGS-B ftol."""

    def __init__(self, coef: np.ndarray, intercept: float) -> None:
        self.coef_ = coef
        self.intercept_ = float(intercept)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _row_indep_matvec(X, self.coef_) + self.intercept_


def _fit_huber_cv_core(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
    alpha_grid: tuple[float, ...],
    *,
    fit_intercept: bool,
) -> _SmoothHuberFit | None:
    best_a = alpha_grid[len(alpha_grid) // 2]

    def _one(
        Xi: np.ndarray, yi: np.ndarray, av: float, it: int, tol: float, ftol: float
    ) -> _SmoothHuberFit | None:
        try:
            n_s, n_f = Xi.shape
            eps = 1.35
            a_val = float(av)
            p_dim = n_f + (2 if fit_intercept else 1)
            p0 = np.zeros(p_dim, dtype=np.float64)
            p0[-1] = 1.0
            bounds = [(None, None)] * p_dim
            bounds[-1] = (np.finfo(np.float64).eps * 10.0, None)

            def _obj_grad(par: np.ndarray) -> tuple[float, np.ndarray]:
                w = par[:n_f]
                b = float(par[-2]) if fit_intercept else 0.0
                sig = float(par[-1])
                res = yi - Xi @ w - b
                ares = np.abs(res)
                out = ares > eps * sig
                inn = ~out
                r_in = res[inn]
                sq = float(np.dot(r_in, r_in)) / sig
                n_out = float(np.count_nonzero(out))
                out_loss = 2.0 * eps * float(np.sum(ares[out])) - sig * n_out * (eps * eps)
                loss = float(n_s) * sig + sq + out_loss + a_val * float(np.dot(w, w))

                g = np.zeros(p_dim, dtype=np.float64)
                if np.any(inn):
                    g[:n_f] -= (2.0 / sig) * (r_in @ Xi[inn])
                if np.any(out):
                    sgn = np.where(res[out] < 0.0, -1.0, 1.0)
                    g[:n_f] -= 2.0 * eps * (sgn @ Xi[out])
                g[:n_f] += 2.0 * a_val * w
                g[-1] = float(n_s) - n_out * (eps * eps) - sq / sig
                if fit_intercept:
                    g_b = (-2.0 / sig) * float(np.sum(r_in))
                    if np.any(out):
                        g_b -= 2.0 * eps * float(np.sum(np.where(res[out] < 0.0, -1.0, 1.0)))
                    g[-2] = g_b
                return loss, g

            opt = minimize(
                _obj_grad,
                p0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": int(it), "gtol": float(tol), "ftol": float(ftol)},
            )
            par_hat = opt.x
            coef = np.asarray(par_hat[:n_f], dtype=np.float64)
            inter = float(par_hat[-2]) if fit_intercept else 0.0
            if np.all(np.isfinite(coef)) and np.isfinite(inter):
                return _SmoothHuberFit(coef, inter)
            return None
        except Exception:
            return None

    if inner_folds is not None and len(y_tr) >= 24:
        cv_f = inner_folds % 2
        uniq = np.unique(cv_f)
        if len(uniq) >= 2:
            best_l, delta_e = float("inf"), 1.35 * _robust_spread(y_tr)
            for av in alpha_grid:
                oof = np.full(len(y_tr), np.nan, dtype=np.float64)
                ok = True
                for ik in uniq:
                    itr, iva = cv_f != ik, cv_f == ik
                    hr = _one(X_tr[itr], y_tr[itr], av, 80, 1e-4, 1e-10)
                    if hr is None:
                        ok = False
                        break
                    oof[iva] = hr.predict(X_tr[iva])
                if ok and np.all(np.isfinite(oof)):
                    r = np.abs(y_tr - oof)
                    hl = float(np.mean(np.where(r <= delta_e, 0.5 * r * r, delta_e * (r - 0.5 * delta_e))))
                    if hl < best_l:
                        best_l, best_a = hl, av
    return _one(X_tr, y_tr, best_a, 400, 1e-10, 1e-15)


def _fit_mr_huber_linear(
    jb_m: ExactJointBlockRidgeModel,
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    y_tr: np.ndarray,
    inner_folds: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    X_tr_s, lam_ref = jb_m.build_scaled_matrix(bf_tr)
    X_va_s, _ = jb_m.build_scaled_matrix(bf_va)
    X_q_s = jb_m.build_scaled_matrix(bf_q)[0] if bf_q is not None else None
    n_tr, p = X_tr_s.shape
    ym = float(np.mean(y_tr))
    n_q = 0 if bf_q is None else bf_q.n_rows
    if p == 0 or n_tr < 16 or float(np.std(y_tr)) < 1e-12:
        return np.full(bf_va.n_rows, ym), (np.full(n_q, ym) if bf_q is not None else None)
    ad = _CanonicalFeatureAdapter(max_cols=min(p, 96))
    Xu_tr = ad.fit_transform(X_tr_s, scores=_univariate_t_scores(X_tr_s, y_tr) if p > 96 else None)
    Xu_va = ad.transform(X_va_s)
    Xu_q = ad.transform(X_q_s) if X_q_s is not None else None
    ba = float(np.clip(lam_ref, 0.2, 80.0))
    hr = _fit_huber_cv_core(Xu_tr, y_tr, inner_folds, (ba * 4.0, ba, ba * 0.25), fit_intercept=True)
    if hr is None:
        return jb_m.predict(bf_va), (jb_m.predict(bf_q) if bf_q is not None else None)
    pt = np.asarray(hr.predict(Xu_tr), dtype=np.float64)
    pv = np.asarray(hr.predict(Xu_va), dtype=np.float64)
    pq = np.asarray(hr.predict(Xu_q), dtype=np.float64) if Xu_q is not None else None
    return _mean_recenter_huber(y_tr, pt, pv, pq, Xu_tr, Xu_va, Xu_q)


def _fit_mr_huber_lgb(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    y_tr: np.ndarray,
    *,
    n_estimators: int = 55,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    pt, pv, pq = _fit_lgb_reg(
        X_tr, X_va, X_q, y_tr, objective="huber", huber_alpha=1.35 * _robust_spread(y_tr),
        n_estimators=n_estimators, seed=seed,
    )
    return _mean_recenter_huber(y_tr, pt, pv, pq, X_tr, X_va, X_q)


def _fit_huber_r_learner(
    jb_r: ExactJointBlockRidgeModel,
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    W_tr: np.ndarray,
    R_tr: np.ndarray,
    inner_folds: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    X_tr_s, lam_ref = jb_r.build_scaled_matrix(bf_tr)
    X_va_s, _ = jb_r.build_scaled_matrix(bf_va)
    X_q_s = jb_r.build_scaled_matrix(bf_q)[0] if bf_q is not None else None
    n_tr, p = X_tr_s.shape
    w2s = float(np.sum(W_tr * W_tr))
    n_q = 0 if bf_q is None else bf_q.n_rows
    if p == 0 or n_tr < 20 or w2s < 1e-10:
        return np.zeros(n_tr), np.zeros(bf_va.n_rows), (np.zeros(n_q) if bf_q is not None else None)
    psi_r = float(np.dot(W_tr, R_tr) / w2s)
    ad = _CanonicalFeatureAdapter(max_cols=min(p, 32))
    Xu_tr = ad.fit_transform(X_tr_s, scores=_cate_rao_scores(X_tr_s, W_tr, R_tr) if p > 32 else None)
    Xu_va = ad.transform(X_va_s)
    Xu_q = ad.transform(X_q_s) if X_q_s is not None else None
    ba = float(np.clip(max(lam_ref, 2.0), 2.0, 100.0))
    hr = _fit_huber_cv_core(
        Xu_tr * W_tr[:, None], R_tr - W_tr * psi_r, inner_folds, (ba * 4.0, ba, ba * 0.25), fit_intercept=False
    )
    if hr is None:
        return jb_r.predict(bf_tr), jb_r.predict(bf_va), (jb_r.predict(bf_q) if bf_q is not None else None)
    c = np.asarray(hr.coef_, dtype=np.float64)
    return psi_r + Xu_tr @ c, psi_r + Xu_va @ c, (psi_r + _row_indep_matvec(Xu_q, c) if Xu_q is not None else None)


# ---------------------------------------------------------------------------
# 5. Convex Simplex Stacking, Fold-Local Platt Calibration & Cadence Weights
# ---------------------------------------------------------------------------


def _solve_simplex_slsqp(k: int, obj_fn: Any) -> np.ndarray:
    if k <= 1:
        return np.array([1.0], dtype=np.float64)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        obj_fn,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-11, "maxiter": 200},
    )
    w_hat = np.clip(res.x if res.success and np.all(np.isfinite(res.x)) else w0, 0.0, 1.0)
    s = float(np.sum(w_hat))
    return w_hat / s if s > 1e-12 else w0


def _fit_wide_view_balanced_gibbs(
    P_exp: np.ndarray,
    C_exp: np.ndarray,
    rc: np.ndarray,
    wp: np.ndarray,
    active_names: Sequence[str],
    *,
    non_wide_temp_mult: float = 8.0,
    shrunk_proper: bool = False,
) -> np.ndarray:
    """Two-view Leung-Barron (2006) proper-R-loss Gibbs CATE aggregation.

    Scores all surviving experts on proper orthogonal R-loss at Leung-Barron minimax stability
    temperature. When ``wide_2tier_r`` (full-space unscreened learner) is present alongside
    reduced-view screened learners:
      1. Forms the reduced-view Leung-Barron Gibbs consensus ``p_red``.
      2. Compares ``p_red`` 1-on-1 against ``wide_2tier_r`` on unscaled proper R-loss with equal
         0.5/0.5 view prior and temperature ``2 * T``, eliminating Red-Bus/Blue-Bus bias.
    When ``shrunk_proper=True`` (non-wide continuous/binary): scores each surviving expert on
    the exact proper R-loss of its bounded damped deployment ``b_o_j * P_j`` with
    ``b_o_j = clip(num_j / den_j, 0, 1)`` and deploys ``w_out[j+1] = gw_j * b_o_j`` with
    residual mass ``1 - sum(gw_j * b_o_j)`` placed on ``null_anchor`` (exact objective-deployment
    consistency, exact simplex sum=1, automatic damping of over-dispersed experts without noise
    amplification). Strictly swap-, affine- (incl. c < 0), permutation-, and query-batch-invariant.
    """
    n_exp = int(P_exp.shape[1])
    w_out = np.zeros(n_exp + 1, dtype=np.float64)
    if n_exp == 0 or len(rc) < 4:
        w_out[0] = 1.0
        return w_out
    wp_sum = max(float(np.sum(wp)), 1e-12)
    l0 = float(np.sum(wp * (rc * rc))) / wp_sum
    if (not math.isfinite(l0)) or l0 <= 1e-18:
        w_out[0] = 1.0
        return w_out

    def _loss_raw(p_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        num = (wp * rc) @ p_mat
        den = wp @ (p_mat * p_mat)
        l_raw = l0 - (2.0 * num - den) / wp_sum
        return l_raw, num, den

    l_raw, num, den = _loss_raw(P_exp)
    valid = (den > 1e-18) & (np.std(C_exp, axis=0) > 1e-8)
    surv = np.flatnonzero(valid & np.isfinite(l_raw) & (num > 0.10 * den + 1e-12 * l0 * wp_sum))
    if surv.size == 0:
        w_out[0] = 1.0
        return w_out

    t_gibbs = max(8.0 * l0 / float(max(len(rc), 1)), 1e-12 * l0)
    wide_idx = [int(j) for j in surv if str(active_names[int(j)]) == "wide_2tier_r"]
    red_idx = [int(j) for j in surv if str(active_names[int(j)]) != "wide_2tier_r"]

    if wide_idx and red_idx:
        # Step 1: Reduced-view within-family proper-R-loss Leung-Barron Gibbs weights
        red_arr = np.asarray(red_idx, dtype=np.int64)
        dl_r = l_raw[red_arr] - float(np.min(l_raw[red_arr]))
        gw_r = np.exp(-np.clip(dl_r / t_gibbs, 0.0, 50.0))
        gw_r /= max(float(np.sum(gw_r)), 1e-12)

        # Step 2: 1-on-1 view comparison of reduced-view consensus vs full-space wide_2tier_r
        p_red = P_exp[:, red_arr] @ gw_r
        j_w = wide_idx[0]
        p_pair = np.column_stack([p_red, P_exp[:, j_w]])
        l_pair, _, _ = _loss_raw(p_pair)
        t_pair = max(2.0 * t_gibbs, 1e-12 * l0)
        dl_p = l_pair - float(np.min(l_pair))
        gw_p = np.exp(-np.clip(dl_p / t_pair, 0.0, 50.0))
        gw_p /= max(float(np.sum(gw_p)), 1e-12)
        w_out[red_arr + 1] = float(gw_p[0]) * gw_r
        w_out[j_w + 1] = float(gw_p[1])
        return w_out

    t_nw = max(float(non_wide_temp_mult) * l0 / float(max(len(rc), 1)), 1e-12 * l0)
    if shrunk_proper:
        # Zero-magic-constant smooth second-order bagging shrinkage b_dep = 2 * b_o / (1 + b_o^2)
        # mapping [0, 1] -> [0, 1] without clipping (since 2*b_o <= 1 + b_o^2 identically, with
        # db_dep/db_o = 0 at b_o = 1 preserving calibrated experts at full amplitude while damping
        # over-dispersed experts), yielding strictly positive exact deployed proper R-loss gain
        # 4 * b_o^4 / (1 + b_o^2)^2 * den / sum(wp) > 0 for every b_o > 0.
        b_o = np.clip(num[surv] / np.maximum(den[surv], 1e-18), 0.0, 1.0)
        b_dep = (2.0 * b_o) / (1.0 + b_o * b_o)
        l_score = l0 - (2.0 * b_dep * num[surv] - (b_dep * b_dep) * den[surv]) / wp_sum
    else:
        b_dep = np.ones(surv.size, dtype=np.float64)
        l_score = l_raw[surv]
    dl = l_score - float(np.min(l_score))
    gw = np.exp(-np.clip(dl / t_nw, 0.0, 50.0))
    gw_sum = float(np.sum(gw))
    if (not math.isfinite(gw_sum)) or gw_sum <= 1e-15:
        w_out[0] = 1.0
        return w_out
    gw_n = gw / gw_sum
    w_out[surv + 1] = gw_n * b_dep
    w_out[0] = max(0.0, 1.0 - float(np.sum(w_out[1:])))
    return w_out


def _solve_simplex_mse_core(
    P: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1e-4,
    penalize_mask: np.ndarray | None = None,
) -> np.ndarray:
    w_obs = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.maximum(sample_weight, 1e-12)
    sw = np.sqrt(w_obs / max(float(np.sum(w_obs)), 1e-12))
    Pw, yw = P * sw[:, None], y * sw
    pm = np.ones(P.shape[1], dtype=np.float64) if penalize_mask is None else np.asarray(penalize_mask, dtype=np.float64)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        d = Pw @ w - yw
        pw = pm * w
        return 0.5 * float(np.dot(d, d)) + 0.5 * l2_reg * float(np.dot(w, pw)), Pw.T @ d + l2_reg * pw

    return _solve_simplex_slsqp(P.shape[1], obj)


def _solve_simplex_mse(
    P: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 1e-4,
    penalize_mask: np.ndarray | None = None,
) -> np.ndarray:
    return _solve_simplex_mse_core(P, y, sample_weight=sample_weight, l2_reg=l2_reg, penalize_mask=penalize_mask)


def _solve_simplex_logloss(
    P: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-4,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    n, k = P.shape
    Pc, y_f = np.clip(P, _EPS, 1.0 - _EPS), np.asarray(y, dtype=np.float64)
    if sample_weight is None:
        w_norm = np.full(n, 1.0 / float(max(n, 1)), dtype=np.float64)
    else:
        w_pos = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        w_norm = w_pos / max(float(np.sum(w_pos)), 1e-12)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = np.clip(Pc @ w, _EPS, 1.0 - _EPS)
        ll = -(y_f * np.log(p) + (1.0 - y_f) * np.log1p(-p))
        loss = float(np.dot(w_norm, ll)) + 0.5 * l2_reg * float(np.dot(w, w))
        grad = Pc.T @ (w_norm * (-(y_f / p - (1.0 - y_f) / (1.0 - p)))) + l2_reg * w
        return loss, grad

    return _solve_simplex_slsqp(k, obj)


def _solve_simplex_logit_logloss(
    P: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-4,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Convex log-odds simplex pooling (Ranjan & Gneiting 2010) with positive L2 ridge.

    Minimizes weighted Bernoulli NLL of ``expit(logit(clip(P, eps, 1-eps)) @ w)`` over the
    simplex ``w >= 0, sum(w) = 1``. Mitigates the flattening of probability-space convex
    combinations across diverse calibrated base predictors (note: does not recalibrate
    identical underconfident inputs) while preserving exact label-swap, treatment-swap,
    and query-batch invariance.
    """
    n, k = P.shape
    L = logit(np.clip(np.asarray(P, dtype=np.float64), 1e-4, 1.0 - 1e-4))
    y_f = np.asarray(y, dtype=np.float64)
    if sample_weight is None:
        w_norm = np.full(n, 1.0 / float(max(n, 1)), dtype=np.float64)
    else:
        w_pos = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-12)
        w_norm = w_pos / max(float(np.sum(w_pos)), 1e-12)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(L @ w, -25.0, 25.0)
        p = expit(eta)
        loss = float(np.dot(w_norm, np.logaddexp(0.0, eta) - y_f * eta)) + 0.5 * l2_reg * float(np.dot(w, w))
        grad = L.T @ (w_norm * (p - y_f)) + l2_reg * w
        return loss, grad

    return _solve_simplex_slsqp(k, obj)


def _solve_simplex_mixture_nll(L: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Convex simplex stacking minimizing exact survival mixture negative log-likelihood."""
    n, k = L.shape
    if k <= 1 or n == 0:
        return np.full(max(k, 1), 1.0 / max(k, 1), dtype=np.float64)
    Lc = np.maximum(np.asarray(L, dtype=np.float64), 1e-6)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        mix = np.maximum(Lc @ w, 1e-12)
        loss = -float(np.mean(np.log(mix))) + 0.5 * l2_reg * float(np.dot(w, w))
        grad = -(Lc.T @ (1.0 / mix)) / float(n) + l2_reg * w
        return loss, grad

    return _solve_simplex_slsqp(k, obj)


def _fit_simplex_weights(
    P: np.ndarray,
    y: np.ndarray,
    *,
    is_binary: bool,
    l2_reg: float = 1e-4,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    k = P.shape[1]
    if k <= 1 or len(y) < 8:
        return np.full(k, 1.0 / max(k, 1), dtype=np.float64)
    if is_binary:
        if float(np.std(y)) < 1e-12:
            return np.full(k, 1.0 / k, dtype=np.float64)
        return _solve_simplex_logloss(P, y, l2_reg=l2_reg, sample_weight=sample_weight)
    return _solve_simplex_mse(P, y, sample_weight=sample_weight, l2_reg=l2_reg)


def _fit_platt_params(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    def obj(par: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(par[0]), float(par[1])
        eta = np.clip(a + b * z, -25.0, 25.0)
        diff = (expit(eta) - y) / max(len(y), 1)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta)) + 1e-4 * (a * a + (b - 1.0) ** 2)
        grad = np.array([float(np.sum(diff)) + 2e-4 * a, float(np.dot(diff, z)) + 2e-4 * (b - 1.0)])
        return loss, grad

    res = minimize(obj, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0), (0.25, 3.0)])
    return (float(res.x[0]), float(res.x[1])) if res.success else (0.0, 1.0)


def _fit_inner_platt_gate(
    p_in: np.ndarray, y_tr: np.ndarray, in_folds: np.ndarray, eta_clip: float,
    *, calibration: CalibrationFolds | None = None,
) -> tuple[bool, float, float, np.ndarray]:
    """Strictly inside-tr inner-CV Platt calibration gate (never touches outer va)."""
    if len(y_tr) < 30 or min(int(np.sum(y_tr > 0.5)), int(np.sum(y_tr <= 0.5))) < 10:
        return False, 0.0, 1.0, np.clip(p_in, eta_clip, 1.0 - eta_clip)
    z_in = logit(np.clip(p_in, 1e-5, 1.0 - 1e-5))
    if float(np.std(z_in)) < 1e-5:
        return False, 0.0, 1.0, np.clip(p_in, eta_clip, 1.0 - eta_clip)
    uniq = np.unique(in_folds)
    if len(uniq) < 2:
        return False, 0.0, 1.0, np.clip(p_in, eta_clip, 1.0 - eta_clip)
    cal_in = np.full(len(y_tr), np.nan, dtype=np.float64)
    trim: np.ndarray = np.full(len(y_tr), eta_clip, dtype=np.float64)
    if calibration is not None and not np.array_equal(calibration.folds, in_folds):
        raise ValueError("Mismatched Platt calibration partition")
    for m in uniq:
        itr, iva = in_folds != m, in_folds == m
        if calibration is None:
            z_fit = z_in[itr]
        else:
            # z_in[itr] generally includes models fitted on iva. These anchors
            # instead come from another cross-fit wholly inside itr.
            z_fit = logit(np.clip(calibration.training[int(m)], 1e-5, 1.0 - 1e-5))
            trim[iva] = calibration.clip[int(m)]
        if float(np.std(y_tr[itr])) < 1e-12:
            cal_in[iva] = p_in[iva]
        else:
            am, bm = _fit_platt_params(z_fit, y_tr[itr])
            cal_in[iva] = expit(np.clip(am + bm * z_in[iva], -25.0, 25.0))
    pr = np.clip(p_in, trim, 1.0 - trim)
    pc = np.clip(cal_in, trim, 1.0 - trim)
    if _logloss(y_tr, pc) < _logloss(y_tr, pr) - 1e-4:
        a_f, b_f = _fit_platt_params(z_in, y_tr)
        return True, a_f, b_f, pc
    return False, 0.0, 1.0, pr


def _outcome_adaptive_cadence_weights(
    bf_tr: _BlockBundle, A_tr: np.ndarray, y_surr_tr: np.ndarray
) -> np.ndarray | None:
    """Shortreed-Ertefaie outcome-adaptive weights suppressing pure cadence instruments."""
    if "cadence" not in bf_tr.blocks or len(bf_tr.block_order) <= 1 or bf_tr.blocks["cadence"].shape[1] == 0:
        return None
    X_cad = bf_tr.blocks["cadence"]
    ck = tuple(k for k in bf_tr.block_order if k != "cadence")
    bf_clin = _BlockBundle({k: bf_tr.blocks[k] for k in ck}, {k: bf_tr.feature_names[k] for k in ck}, ck)
    t2_sum, n_used = np.zeros(X_cad.shape[1], dtype=np.float64), 0
    for arm_val in (0, 1):
        m = A_tr == arm_val
        if int(np.sum(m)) < 15 or float(np.std(y_surr_tr[m])) < 1e-12:
            continue
        bf_a = bf_clin.slice_rows(np.where(m)[0])
        r_y = y_surr_tr[m] - _fit_joint_block_ridge(bf_a, y_surr_tr[m], allow_null_primary=True).predict(bf_a)
        t2_sum += _univariate_t_scores(X_cad[m], r_y) ** 2
        n_used += 1
    if n_used == 0:
        return np.zeros(X_cad.shape[1], dtype=np.float64)
    t2 = t2_sum / float(n_used)
    return np.clip((t2 - 2.25) / (t2 + 2.25), 0.0, 1.0)


# ---------------------------------------------------------------------------
# 6. Unclipped Continuous-Time-Consistent RMST Engine (§2.2)
# ---------------------------------------------------------------------------


def compute_rmst_pseudo_outcome(
    t_norm: np.ndarray,
    event_ind: np.ndarray,
    edges: np.ndarray,
    h_ev: np.ndarray,
    lc_ce: np.ndarray,
    *,
    bin_locs: np.ndarray | None = None,
    eta_g: float = 0.03,
    use_continuous_l: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact unclipped Robins-Rotnitzky RMST pseudo-outcome + censoring floor rate.

    Uses empirical within-bin event locations ``bin_locs`` (when provided, or
    bin midpoints by default) with left-closed/right-closed knot lookup
    ``side='left'`` so exact jump times land in their exact bin, left-limit
    ``G(t^-)`` in Term 1, right-limit ``G(t)`` in Terms 2-3, telescoping-
    consistent effective censoring hazard ``lc_eff`` when ``G`` hits ``eta_g``,
    and ZERO artificial ``[-3, 4]`` clipping.
    """
    n, M = len(t_norm), len(edges) - 1
    if bin_locs is None:
        loc_m = 0.5 * (edges[:-1] + edges[1:])
    else:
        loc_m = np.asarray(bin_locs, dtype=np.float64)
        if loc_m.shape != (M,):
            raise ValueError(f"bin_locs shape {loc_m.shape} != ({M},)")
    L_vals = np.concatenate([loc_m, [1.0]])
    h = np.clip(np.asarray(h_ev, dtype=np.float64), 0.0, 1.0 - 1e-8)
    lc = np.clip(np.asarray(lc_ce, dtype=np.float64), 0.0, 1.0 - 1e-8)

    S = np.ones((n, M + 1), dtype=np.float64)
    G_raw = np.ones((n, M + 1), dtype=np.float64)
    S[:, 1:] = np.cumprod(1.0 - h, axis=1)
    G_raw[:, 1:] = np.cumprod(1.0 - lc, axis=1)
    g_floor_rate = float(np.mean(G_raw[:, 1:] < float(eta_g))) if M > 0 and n > 0 else 0.0
    G = np.ones((n, M + 1), dtype=np.float64)
    G[:, 1:] = np.maximum(G_raw[:, 1:], float(eta_g))
    lc_eff = np.maximum(0.0, 1.0 - G[:, 1:] / np.maximum(G[:, :-1], 1e-12))

    p_T = np.zeros((n, M + 1), dtype=np.float64)
    p_T[:, :M] = S[:, :M] * h
    p_T[:, M] = S[:, M]
    mu_surv = np.clip(p_T @ L_vals, 1e-6, 1.0 - 1e-6)

    m_cond = np.ones((n, M + 1), dtype=np.float64)
    tail_num = np.cumsum((p_T * L_vals[None, :])[:, ::-1], axis=1)[:, ::-1]
    for j in range(M):
        m_cond[:, j] = np.clip(tail_num[:, j] / np.maximum(S[:, j], 1e-8), L_vals[j], 1.0)

    t_arr = np.asarray(t_norm, dtype=np.float64)
    ev = np.asarray(event_ind, dtype=np.int8)
    J = np.where(t_arr >= 1.0, M + 1, np.clip(np.searchsorted(edges, t_arr, side="left"), 1, M))
    delta_H = ((ev == 1) | (t_arr >= 1.0)).astype(np.float64)
    L_obs = np.minimum(t_arr, 1.0) if use_continuous_l else L_vals[J - 1]
    rows = np.arange(n, dtype=np.int64)

    term1 = (delta_H * L_obs) / G[rows, J - 1]
    J_safe = np.minimum(J, M)
    term2 = np.where(delta_H < 0.5, m_cond[rows, J_safe] / G[rows, J_safe], 0.0)
    J_risk = np.where(delta_H > 0.5, J - 1, J)
    cum_int = np.zeros((n, M + 1), dtype=np.float64)
    cum_int[:, 1:] = np.cumsum((m_cond[:, 1 : M + 1] * lc_eff) / G[:, 1 : M + 1], axis=1)
    y_rr = term1 + term2 - cum_int[rows, J_risk]
    return mu_surv, y_rr, g_floor_rate


def _build_fold_rmst_grid_and_locs(
    t_tr: np.ndarray,
    ev_tr: np.ndarray,
    max_bins: int = 32,
    *,
    exact_unrounded_edges: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Jump-time-aligned adaptive grid + empirical within-bin event locations strictly on tr."""
    if exact_unrounded_edges:
        t_in = t_tr[(t_tr > 0.0) & (t_tr < 1.0)]
        uniq_t = np.unique(t_in)
    else:
        t_in = t_tr[(t_tr > 1e-9) & (t_tr < 1.0 - 1e-9)]
        uniq_t = np.unique(np.round(t_in, 10))
    if 0 < len(uniq_t) <= max_bins:
        # Exact observed jump times -> zero within-bin discretization error!
        edges = np.concatenate([[0.0], uniq_t, [1.0]])
    else:
        n_ev = int(np.sum((ev_tr == 1) & (t_tr < 1.0)))
        M = max(8, min(int(max_bins), max(8, n_ev // 2)))
        if len(t_in) >= M:
            pts = np.sort(
                np.concatenate(
                    [
                        np.linspace(0.0, 1.0, max(4, M // 2) + 1),
                        np.quantile(t_in, np.linspace(0.0, 1.0, max(4, M - M // 2) + 1)),
                    ]
                )
            )
        else:
            pts = np.linspace(0.0, 1.0, M + 1)
        cleaned = [0.0]
        for v in pts:
            vf = float(np.clip(v, 0.0, 1.0))
            if vf - cleaned[-1] >= 1e-4 and 1.0 - vf >= 1e-4:
                cleaned.append(vf)
        cleaned.append(1.0)
        edges = np.asarray(cleaned, dtype=np.float64)

    M_eff = len(edges) - 1
    mids = 0.5 * (edges[:-1] + edges[1:])
    locs = mids.copy()
    ev_mask = (ev_tr == 1) & (t_tr < 1.0)
    if np.any(ev_mask):
        t_ev = t_tr[ev_mask]
        j_ev = np.clip(np.searchsorted(edges, t_ev, side="left"), 1, M_eff)
        for j in range(1, M_eff + 1):
            sub = t_ev[j_ev == j]
            if len(sub) > 0:
                locs[j - 1] = float(np.mean(sub))
    return edges, locs


class _RMSTArmModel:
    """Strictly inner-CV non-PH survival & censoring hazard model (zero inner leak)."""

    def __init__(
        self,
        edges: np.ndarray,
        bin_locs: np.ndarray,
        *,
        eta_g: float = 0.03,
        use_lgb: bool = True,
        seed: int = 0,
    ) -> None:
        self.edges = np.asarray(edges, dtype=np.float64)
        self.bin_locs = np.asarray(bin_locs, dtype=np.float64)
        self.M = len(self.edges) - 1
        self.eta_g = float(eta_g)
        self.use_lgb = bool(use_lgb)
        self.seed = int(seed)
        self.adapter = _CanonicalFeatureAdapter(max_cols=24)
        self.jb_t: ExactJointBlockRidgeModel | None = None
        self.jb_ev: ExactJointBlockRidgeModel | None = None
        self.ev_bundle: dict[str, Any] = {}
        self.ce_bundle: dict[str, Any] = {}

    def _fit_z_extractor(
        self, bf: _BlockBundle, t_norm: np.ndarray, ev: np.ndarray
    ) -> tuple[ExactJointBlockRidgeModel, ExactJointBlockRidgeModel, _CanonicalFeatureAdapter]:
        ys = np.minimum(t_norm, 1.0)
        jb_t = _fit_joint_block_ridge(bf, ys, allow_null_primary=True)
        jb_ev = _fit_joint_block_ridge(bf, ev.astype(np.float64), allow_null_primary=True)
        Xc = bf.compact_matrix()
        ad = _CanonicalFeatureAdapter(max_cols=24)
        ad.fit_transform(
            Xc,
            scores=np.maximum(_marginal_relevance_scores(Xc, ys), _marginal_relevance_scores(Xc, ev.astype(np.float64))),
        )
        return jb_t, jb_ev, ad

    @staticmethod
    def _apply_z_extractor(
        bf: _BlockBundle,
        jb_t: ExactJointBlockRidgeModel,
        jb_ev: ExactJointBlockRidgeModel,
        ad: _CanonicalFeatureAdapter,
    ) -> np.ndarray:
        Zc = ad.transform(bf.compact_matrix())
        s_t = jb_t.predict(bf)[:, None]
        s_e = jb_ev.predict(bf)[:, None]
        return np.hstack([s_t, s_e, Zc]) if Zc.shape[1] else np.hstack([s_t, s_e])

    def _pp_lin(self, Z: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
        oh = np.zeros((len(b_idx), self.M), dtype=np.float64)
        oh[np.arange(len(b_idx)), b_idx] = 1.0
        tm = self.bin_locs[b_idx] - 0.5
        return np.hstack([oh, Z, Z * tm[:, None], Z * (tm * tm - 1.0 / 12.0)[:, None]])

    def _build_person_period(
        self, J: np.ndarray, ev: np.ndarray, *, is_censor: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pids_l, bids_l, yl = [], [], []
        km = np.zeros(self.M, dtype=np.float64)
        for j in range(1, self.M + 1):
            at_r = ((J > j) | ((J == j) & (ev == 0))) if is_censor else (J >= j)
            idx_r = np.where(at_r)[0]
            yj = (((J == j) & (ev == (0 if is_censor else 1)))[at_r]).astype(np.float64)
            if len(idx_r) > 0:
                if is_censor and int(np.sum(yj > 0.5)) == 0:
                    km[j - 1] = 0.0
                else:
                    km[j - 1] = float(np.clip((float(np.sum(yj)) + 0.25) / (len(idx_r) + 0.5), 1e-6, 1.0 - 1e-6))
                pids_l.append(idx_r)
                bids_l.append(np.full(len(idx_r), j - 1, dtype=np.int64))
                yl.append(yj)
            else:
                km[j - 1] = 0.0 if is_censor else 1e-6
        if not pids_l:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                km,
            )
        return np.concatenate(pids_l), np.concatenate(bids_l), np.concatenate(yl), km

    def _fit_hazard_strict_inner_cv(
        self,
        bf_a: _BlockBundle,
        t_a: np.ndarray,
        J_a: np.ndarray,
        ev_a: np.ndarray,
        loc_folds: np.ndarray,
        *,
        is_censor: bool,
    ) -> dict[str, Any]:
        """Fit survival/censoring hazard with ALL screening, FWL, KM, logistic & LGB strictly inside inner CV."""
        pids_all, bids_all, y_all, km_full = self._build_person_period(J_a, ev_a, is_censor=is_censor)
        if len(y_all) == 0:
            return {"mode": "km", "km": km_full}
        n_pos = int(np.sum(y_all > 0.5))
        if n_pos < 5 or n_pos > len(y_all) - 5 or bf_a.n_rows < 24:
            if is_censor and n_pos == 0:
                km_full[:] = 0.0
            return {"mode": "km", "km": km_full}

        # Strictly inner-CV evaluation of KM, Logistic (lam grid), and optional LightGBM!
        cv_f = loc_folds % 2
        uniq = np.unique(cv_f)
        lam_grid = (60.0, 12.0, 2.5)
        best_lam = 12.0
        w_stack = np.array([0.45, 0.40, 0.15] if self.use_lgb else [0.5, 0.5], dtype=np.float64)
        rs = self.seed + (13 if is_censor else 7)
        mc = max(10, int(round(8.0 + 1.0 * math.sqrt(len(y_all) / max(self.M, 1)))))
        lgb_kw = dict(
            objective="binary",
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            min_child_samples=mc,
            reg_lambda=8.0,
            reg_alpha=0.2,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            random_state=rs,
            verbose=-1,
        )

        if len(uniq) >= 2:
            # Build strictly inner-OOF predictions per person-period observation
            y_oof_parts, km_oof_parts = [], []
            log_oof_parts: dict[float, list[np.ndarray]] = {lam: [] for lam in lam_grid}
            lgb_oof_parts: list[np.ndarray] = []
            for ik in uniq:
                itr = np.where(cv_f != ik)[0]
                iva = np.where(cv_f == ik)[0]
                if len(itr) < 8 or len(iva) < 2:
                    continue
                bf_itr, bf_iva = bf_a.slice_rows(itr), bf_a.slice_rows(iva)
                jb_t_i, jb_e_i, ad_i = self._fit_z_extractor(bf_itr, t_a[itr], ev_a[itr])
                Z_itr = self._apply_z_extractor(bf_itr, jb_t_i, jb_e_i, ad_i)
                Z_iva = self._apply_z_extractor(bf_iva, jb_t_i, jb_e_i, ad_i)

                p_tr, b_tr, y_tr_pp, km_i = self._build_person_period(J_a[itr], ev_a[itr], is_censor=is_censor)
                p_va, b_va, y_va_pp, _ = self._build_person_period(J_a[iva], ev_a[iva], is_censor=is_censor)
                if len(y_va_pp) == 0 or len(y_tr_pp) == 0:
                    continue

                y_oof_parts.append(y_va_pp)
                km_pred_va = np.clip(km_i[b_va], 1e-6, 1.0 - 1e-6)
                km_oof_parts.append(km_pred_va)

                X_lin_tr = self._pp_lin(Z_itr[p_tr], b_tr)
                X_lin_va = self._pp_lin(Z_iva[p_va], b_va)
                for lam in lam_grid:
                    b0_i, w_i = _fit_l2_logistic_exact(X_lin_tr, y_tr_pp, lam=lam, max_iter=15, tol=1e-4)
                    log_oof_parts[lam].append(np.clip(expit(np.clip(b0_i + X_lin_va @ w_i, -25.0, 25.0)), _EPS, 1.0 - _EPS))

                if self.use_lgb:
                    yi_tr = (y_tr_pp > 0.5).astype(np.int64)
                    if np.unique(yi_tr).size < 2 or int(np.sum(yi_tr)) < 4:
                        lgb_oof_parts.append(km_pred_va)
                    else:
                        X_tr_g = np.column_stack([self.bin_locs[b_tr], Z_itr[p_tr]])
                        X_va_g = np.column_stack([self.bin_locs[b_va], Z_iva[p_va]])
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            p_g = lgb.LGBMClassifier(n_estimators=45, **lgb_kw).fit(X_tr_g, yi_tr).predict_proba(X_va_g)[:, 1]
                        lgb_oof_parts.append(np.clip(p_g, _EPS, 1.0 - _EPS))

            if y_oof_parts:
                y_oof = np.concatenate(y_oof_parts)
                km_oof = np.concatenate(km_oof_parts)
                best_ll = float("inf")
                best_log_oof = km_oof
                for lam in lam_grid:
                    lo = np.concatenate(log_oof_parts[lam])
                    ll = _logloss(y_oof, lo)
                    if ll < best_ll:
                        best_ll, best_lam, best_log_oof = ll, lam, lo
                if self.use_lgb:
                    lgb_oof = np.concatenate(lgb_oof_parts)
                    P_oof = np.column_stack([km_oof, best_log_oof, lgb_oof])
                else:
                    P_oof = np.column_stack([km_oof, best_log_oof])
                if float(np.std(y_oof)) > 1e-12:
                    w_stack = _solve_simplex_logloss(P_oof, y_oof, l2_reg=1e-3)

        # Final refit on all of bf_a using strictly full-arm extractor
        assert self.jb_t is not None and self.jb_ev is not None
        Z_full = self._apply_z_extractor(bf_a, self.jb_t, self.jb_ev, self.adapter)
        X_lin_full = self._pp_lin(Z_full[pids_all], bids_all)
        b0_f, w_f = _fit_l2_logistic_exact(X_lin_full, y_all, lam=best_lam, max_iter=24, tol=1e-6)
        lgb_f = None
        if self.use_lgb and len(w_stack) >= 3 and w_stack[2] > 1e-3:
            X_tr_full = np.column_stack([self.bin_locs[bids_all], Z_full[pids_all]])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lgb_f = lgb.LGBMClassifier(n_estimators=50, **lgb_kw).fit(X_tr_full, (y_all > 0.5).astype(np.int64))
        return {"mode": "stacked", "km": km_full, "b0": b0_f, "w": w_f, "lgb": lgb_f, "ws": w_stack}

    def _pred_h(self, Z: np.ndarray, bnd: dict[str, Any]) -> np.ndarray:
        n = Z.shape[0]
        H_km = np.broadcast_to(bnd["km"][None, :], (n, self.M)).copy()
        if bnd["mode"] == "km":
            return H_km
        b_all = np.repeat(np.arange(self.M, dtype=np.int64), n)
        p_all = np.tile(np.arange(n, dtype=np.int64), self.M)
        h_log = expit(np.clip(bnd["b0"] + self._pp_lin(Z[p_all], b_all) @ bnd["w"], -25.0, 25.0)).reshape(self.M, n).T
        ws = bnd["ws"]
        if len(ws) >= 3:
            if bnd["lgb"] is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    h_lgb = np.clip(
                        bnd["lgb"].predict_proba(np.column_stack([self.bin_locs[b_all], Z[p_all]]))[:, 1],
                        _EPS,
                        1.0 - _EPS,
                    ).reshape(self.M, n).T
            else:
                h_lgb = H_km
            return np.clip(ws[0] * H_km + ws[1] * h_log + ws[2] * h_lgb, 0.0, 1.0 - 1e-6)
        return np.clip(ws[0] * H_km + ws[1] * h_log, 0.0, 1.0 - 1e-6)

    def fit(self, bf_a: _BlockBundle, t_a: np.ndarray, ev_a: np.ndarray, loc_folds: np.ndarray) -> _RMSTArmModel:
        self.jb_t, self.jb_ev, self.adapter = self._fit_z_extractor(bf_a, t_a, ev_a)
        J_a = np.where(t_a >= 1.0, self.M + 1, np.clip(np.searchsorted(self.edges, t_a, side="left"), 1, self.M))
        self.ev_bundle = self._fit_hazard_strict_inner_cv(bf_a, t_a, J_a, ev_a, loc_folds, is_censor=False)
        self.ce_bundle = self._fit_hazard_strict_inner_cv(bf_a, t_a, J_a, ev_a, loc_folds, is_censor=True)
        return self

    def predict_mu_and_pseudo(
        self, bf: _BlockBundle, t_norm: np.ndarray | None = None, ev: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        assert self.jb_t is not None and self.jb_ev is not None
        Z = self._apply_z_extractor(bf, self.jb_t, self.jb_ev, self.adapter)
        h_ev = self._pred_h(Z, self.ev_bundle)
        if t_norm is None or ev is None:
            L_vals = np.concatenate([self.bin_locs, [1.0]])
            S = np.ones((Z.shape[0], self.M + 1), dtype=np.float64)
            S[:, 1:] = np.cumprod(1.0 - h_ev, axis=1)
            p_T = np.zeros((Z.shape[0], self.M + 1), dtype=np.float64)
            p_T[:, : self.M] = S[:, : self.M] * h_ev
            p_T[:, self.M] = S[:, self.M]
            return np.clip(p_T @ L_vals, 1e-6, 1.0 - 1e-6), None, 0.0
        return compute_rmst_pseudo_outcome(
            t_norm,
            ev,
            self.edges,
            h_ev,
            self._pred_h(Z, self.ce_bundle),
            bin_locs=self.bin_locs,
            eta_g=self.eta_g,
            use_continuous_l=True,
        )

    def predict_g_at_t(self, bf: _BlockBundle, t_norm: np.ndarray) -> np.ndarray:
        """Predict left-limit censoring survival G(t_i^- | X_i) strictly OOF."""
        assert self.jb_t is not None and self.jb_ev is not None
        Z = self._apply_z_extractor(bf, self.jb_t, self.jb_ev, self.adapter)
        lc = np.clip(self._pred_h(Z, self.ce_bundle), 0.0, 1.0 - 1e-8)
        n = Z.shape[0]
        G_raw = np.ones((n, self.M + 1), dtype=np.float64)
        G_raw[:, 1:] = np.cumprod(1.0 - lc, axis=1)
        t_arr = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
        J = np.where(t_arr >= 1.0, self.M + 1, np.clip(np.searchsorted(self.edges, t_arr, side="left"), 1, self.M))
        rows = np.arange(n, dtype=np.int64)
        return np.maximum(G_raw[rows, J - 1], self.eta_g)


def _compute_sharp_rmst_bounds(
    t_norm: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float,
) -> tuple[float, float, float, bool]:
    """Exact sharp nonparametric KM/Manski RMST bounds [r_min, r_max] on [0, horizon] & G(1-)."""
    t = np.asarray(t_norm, dtype=np.float64)
    e = np.asarray(ev, dtype=np.int8)
    n = len(t)
    if n == 0:
        return 0.0, float(horizon), 0.0, True

    t_clip = group_km_times(t)
    t_max = float(np.max(t_clip))
    # Events at H already have fully observed restricted time H.
    u_ev = np.unique(t_clip[(e == 1) & (t_clip < 1.0)])
    s_cur = 1.0
    prev_t = 0.0
    area = 0.0
    for tj in u_ev:
        area += s_cur * (float(tj) - prev_t)
        at_r = int(np.sum(t_clip >= tj))
        d_ev = int(np.sum((t_clip == tj) & (e == 1)))
        if at_r > 0:
            s_cur *= max(0.0, 1.0 - float(d_ev) / float(at_r))
        prev_t = float(tj)
    area += s_cur * max(t_max - prev_t, 0.0)
    # On (t_max, 1.0], survival lies sharply in [0, s_cur]
    r_min = float(area) * float(horizon)
    r_max = float(area + s_cur * max(1.0 - t_max, 0.0)) * float(horizon)

    # Use the same event-before-withdrawal tie convention as the wall screen.
    g_cur = km_censor_survival_at(t_clip, e, 1.0)
    # Under independent censoring, a KM curve that reaches zero before H
    # has no missing survival tail. Retain the separate censoring floor.
    support_failed = bool((t_max < 1.0 and s_cur > 1e-9) or g_cur < 1e-3)
    return r_min, r_max, float(g_cur), support_failed


def _compute_manski_rmst_bounds_stratum(
    t_norm: np.ndarray,
    ev: np.ndarray,
    *,
    horizon: float,
) -> tuple[float, float]:
    """Assumption-free Manski/Frechet RMST bounds on [0, horizon] for a stratum."""
    t = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
    e = np.asarray(ev, dtype=np.int8)
    if len(t) == 0:
        return 0.0, float(horizon)
    known = (e == 1) | (t >= 1.0 - 1e-12)
    lo_i = t
    hi_i = np.where(known, t, 1.0)
    return float(np.mean(lo_i)) * float(horizon), float(np.mean(hi_i)) * float(horizon)


def _numeric_cache_record(num_cache: Any | None) -> dict[str, Any]:
    """Record actual preparation even if a later gate suppresses the point."""
    if num_cache is None:
        return {}
    return {
        "numeric_preparation": {
            "active": bool(num_cache.active),
            "weights": num_cache.weights_sha256,
            "device": num_cache.device_used,
            "path": num_cache.model_path,
            "reason": num_cache.fallback_reason,
        }
    }


def _assignment_support_bounds(study: FactualStudy, *, sparse: bool = False) -> dict[str, Any]:
    """Context Manski bounds allowing arbitrary missing-arm potential outcomes."""
    if study.outcome_type == "continuous":
        return {
            "method": "continuous_domain_unknown_to_estimator_withheld",
            "certified_assumption_free": False,
            "manski_ate_bound": None,
            "assumption_disclosure": (
                "Continuous outcome without estimator-supplied domain bounds: finite assumption-free "
                "identification bounds cannot be constructed without known outcome range limits."
            ),
        }
    treated = study.A_ctx == 1
    if study.outcome_type == "rmst":
        assert study.rmst_horizon is not None and study.event_time_ctx is not None
        assert study.event_indicator_ctx is not None
        h = float(study.rmst_horizon)
        lo = np.minimum(study.event_time_ctx, h)
        # An early withdrawal leaves the restricted time in [observed, H].
        hi = np.where(study.event_indicator_ctx == 1, lo, h)
    else:
        h = 1.0
        lo = hi = study.Y_ctx
    p0_lo = float(np.mean(np.where(treated, 0.0, lo)))
    p0_hi = float(np.mean(np.where(treated, h, hi)))
    p1_lo = float(np.mean(np.where(treated, lo, 0.0)))
    p1_hi = float(np.mean(np.where(treated, hi, h)))
    return {
        "method": "assumption_free_manski_sparse_support" if sparse else "assumption_free_manski_positivity",
        "certified_assumption_free": True,
        "manski_ate_bound": [p1_lo - p0_hi, p1_hi - p0_lo],
    }


@dataclass
class _MaterialPairs:
    """Bounded summary. All qualifying cells still localize matching queries."""

    count: int = 0
    strongest: tuple[int, int, int, int, int, float, float] | None = None


def _empty_pair_warnings(
    ctx: np.ndarray | None, query: np.ndarray | None, treatment: np.ndarray, n_q: int,
    *, material: _MaterialPairs | None = None,
    extra: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, int | bool]]:
    """V3.5 pairwise screen, independent of the higher-order search budget.

    Every unordered pair with at most 64 Cartesian cells contributes its
    entire table to the denominator. Bitsets avoid materializing n by p^2
    indicators. The optional output records sufficiently large, one-arm
    cells in low-cardinality tables. Only context data determine those
    records. Query-only levels provide no local evidence in either arm.
    """
    flagged = np.zeros(n_q, dtype=bool)
    diag = {"tested_cells": 0, "flagged_cells": 0, "too_many_columns": False}
    if ctx is None and extra is None:
        return flagged, diag
    if extra is not None and (extra[0].shape[0] != len(treatment) or extra[1].shape != (n_q, extra[0].shape[1])):
        raise ValueError("Mismatched encounter support matrices")
    if query is not None and (ctx is None or query.shape != (n_q, ctx.shape[1])):
        raise ValueError("Mismatched context and query support columns")

    def bits(mask: np.ndarray) -> int:
        return int.from_bytes(np.packbits(mask).tobytes(), "little")

    cols = []
    for j, col, q_col in _support_columns(ctx, query, extra):
        result = _direct_support_codes(col, q_col, max_finite=32)
        if result is None:
            continue
        cc, qc = result
        levels = int(cc.max()) + 1
        if levels > 32:
            continue
        small = levels - int(np.isnan(col).any()) <= 4
        cols.append((j, [bits(cc == u) for u in range(levels)], qc, small))

    # Count table sizes without storing the pairs or using treatment.
    sizes = np.bincount([len(c[1]) for c in cols], minlength=33)
    family = sum(
        a * b * int(sizes[a]) * (int(sizes[b]) - int(a == b))
        for a in range(2, 33) for b in range(2, 64 // a + 1)
    ) // 2
    diag["tested_cells"] = family
    if family == 0:
        return flagged, diag
    n, total = len(treatment), int(np.sum(treatment))
    arm1 = bits(treatment == 1)
    cache: dict[tuple[int, int, int], float] = {}

    def test_tail(size: int, same: int, count: int) -> float:
        key = (size, same, count)
        if key not in cache:
            cache[key] = 2 * family * float(sp_stats.hypergeom.sf(count - 1, size, same, count))
        return cache[key]

    for i, (j, xs, qx, low_x) in enumerate(cols):
        for k, ys, qy, low_y in cols[i+1:]:
            if len(xs) * len(ys) > 64:
                continue
            for u, x in enumerate(xs):
                for v, y in enumerate(ys):
                    both = x & y
                    count = both.bit_count()
                    if count < 12 or count == n:
                        continue
                    selected = both & arm1
                    if selected and selected != both:
                        continue
                    same = total if selected else n - total
                    tail = test_tail(n, same, count)
                    if tail >= 0.01:
                        continue
                    # Evidence for a pair must also distinguish the cell
                    # within BOTH parent levels. Otherwise an imbalanced
                    # marginal group crossed with unrelated measurements
                    # can generate many ostensibly new empty cells.
                    for parent in (x, y):
                        size = parent.bit_count()
                        treated = (parent & arm1).bit_count()
                        tail = max(tail, test_tail(size, treated if selected else size - treated, count))
                    if tail >= 0.01:
                        continue
                    diag["flagged_cells"] += 1
                    if qx is not None and qy is not None:
                        flagged |= (qx == u) & (qy == v)
                    if material is None or not (low_x and low_y and count >= 24 and count >= 0.04 * n):
                        continue
                    # In the larger pair family use both directions and the
                    # actual prevalence, without clipping it downward.
                    marginal = 2 * family * (same / n) ** count
                    if tail < 1e-5 and marginal < 1e-4:
                        material.count += 1
                        if material.strongest is None or (tail, marginal) < material.strongest[5:]:
                            material.strongest = (j, k, u, v, int(not selected), tail, marginal)
    return flagged, diag


def _legacy_empty_pair_warnings(
    ctx: np.ndarray | None, query: np.ndarray | None, treatment: np.ndarray, n_q: int
) -> tuple[np.ndarray, dict[str, int | bool]]:
    """Localize empirical zero-arm cells without changing the population gate.

    Screen *all* supported two-way tables, including columns too wide for the
    original higher-order search. Count the full Cartesian family before
    looking at allocations. The separation test against the background is a
    warning heuristic. It does not distinguish low propensity from zero.
    """
    flagged = np.zeros(n_q, dtype=bool)
    diag = {"tested_cells": 0, "flagged_cells": 0, "too_many_columns": False}
    if ctx is None or query is None or n_q == 0:
        return flagged, diag
    cols = []
    for j, col in enumerate(ctx.T):
        # Avoid assigning missing measurements to the observed zero category.
        if not np.isfinite(col).all():
            continue
        levels, codes = np.unique(col, return_inverse=True)
        if 2 <= len(levels) <= 32:
            cols.append((j, levels, codes))
            if len(cols) > 32:
                # Skip the supplemental pass instead of selecting by column order.
                diag["too_many_columns"] = True
                return flagged, diag
    pairs = [(left, right) for i, left in enumerate(cols) for right in cols[i + 1:]
             if len(left[1]) * len(right[1]) <= 64]
    family_size = sum(len(x[1]) * len(y[1]) for x, y in pairs)
    diag["tested_cells"] = family_size
    n = len(treatment)
    total = int(np.sum(treatment))
    for (j, x, cx), (k, y, cy) in pairs:
        cell = cx * len(y) + cy
        count = np.bincount(cell)
        treated = np.bincount(cell, weights=treatment)
        eligible = (count >= 12) & ((treated == 0) | (treated == count))
        for h in np.flatnonzero(eligible):
            size = int(count[h])
            same_arm = total if treated[h] else n - total
            # One-sided exact tail for an all-one-arm group, either direction.
            p = float(sp_stats.hypergeom.sf(size - 1, n, same_arm, size))
            if 2 * family_size * p < 0.01:
                u, v = divmod(int(h), len(y))
                flagged |= (query[:, j] == x[u]) & (query[:, k] == y[v])
                diag["flagged_cells"] += 1
    return flagged, diag


def _validate_prespecified_strata(
    strata: np.ndarray | Sequence[Any] | None,
    expected_len: int,
    name: str,
    *,
    reference: np.ndarray | None = None,
) -> np.ndarray | None:
    """Use one label domain for context, queries and declared exclusions.

    Preserve Python numeric comparisons (including large integers) and reject
    silent coercion of mixed sequences such as [1, "1"] to the same label.
    """
    if strata is None:
        return None
    arr = np.array(strata, dtype=object, copy=True)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size != expected_len:
        raise ValueError(f"{name} length {arr.size} does not match expected length {expected_len}")
    text = isinstance(reference[0], str) if reference is not None and reference.size else None
    for i, raw in enumerate(arr):
        v = raw.item() if isinstance(raw, np.generic) else raw
        if isinstance(v, bytes):
            v = v.decode("utf-8")
        if isinstance(v, str):
            if not v.strip():
                raise ValueError(f"{name} contains empty string labels")
        elif isinstance(v, (float, np.floating)):
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite/NaN labels")
        elif not isinstance(v, int):
            raise ValueError(f"{name} contains missing or unsupported labels")
        if text is not None and text != isinstance(v, str):
            raise ValueError(f"{name} has incompatible numeric and string stratum labels")
        text = isinstance(v, str)
        arr[i] = v
    return arr


def _direct_support_codes(
    col: np.ndarray, query: np.ndarray | None, *, max_finite: int = 4,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """V3.5 categorical support uses observed levels, with a separate missing group.

    Never let a query invent a context cell. Code unobserved query levels
    outside the fitted range, including query-only missingness. The original
    numeric design remains available to the separate continuous tree screen.
    """
    if np.isinf(col).any():
        raise ValueError("Infinite value in context support design")
    if query is not None and np.isinf(query).any():
        raise ValueError("Infinite value in query support design")
    levels, codes = np.unique(col, return_inverse=True, equal_nan=True)
    if levels.size < 2 or np.isfinite(levels).sum() > max_finite:
        return None
    q_codes: np.ndarray | None = None
    if query is not None:
        q_codes = np.full(query.size, -1, dtype=np.int8)
        near_codes = np.full(query.size, -1, dtype=np.int8)
        # Exact matches always win. For floating queries allow a few units
        # of roundoff at an isolated level (scaled by minimum nonzero level
        # magnitude around zero). No merging of fitted levels or rounding of
        # integers.
        floating = query.dtype.kind == "f"
        zero_sep: Any = 0.0
        zero_tol: Any = 0.0
        if floating:
            q_work = query.astype(np.result_type(query.dtype, levels.dtype, np.float64), copy=False)
            eps = np.finfo(query.dtype).eps
            tol = 4.0 * eps if query.dtype == levels.dtype else min(4.0 * eps, 1e-12)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                levels_f = levels.astype(q_work.dtype, copy=False)
                nz = np.abs(levels_f[np.isfinite(levels_f) & (levels_f != 0)])
                if nz.size:
                    zero_sep = nz.min()
                    zero_tol = min(q_work.dtype.type(tol) * zero_sep, q_work.dtype.type(1e-12))
        for i, val in enumerate(levels):
            if np.isnan(val):
                q_codes[np.isnan(query)] = i
                continue
            # NumPy can promote a mixed comparison to float64. Two adjacent
            # large integer categories could then match the same query. For
            # mixed numeric dtypes require an exact level in the query dtype.
            if query.dtype.kind in "iu" and query.dtype != levels.dtype:
                if levels.dtype.kind == "f" and np.trunc(val) != val:
                    continue
                limits = np.iinfo(query.dtype)
                if not limits.min <= int(val) <= limits.max:
                    continue
                val = query.dtype.type(int(val))
            elif levels.dtype.kind in "iu" and query.dtype.kind == "f":
                with np.errstate(over="ignore"):
                    converted = query.dtype.type(int(val))
                if not np.isfinite(converted) or int(converted) != int(val):
                    continue
                val = converted
            q_codes[query == val] = i
            if floating:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    center = q_work.dtype.type(val)
                    delta = np.abs(q_work - center)
                    if val != 0:
                        near = (delta <= tol * np.abs(center)) & (delta < 0.5)
                    elif zero_tol > 0:
                        near = (delta <= zero_tol) & (delta < q_work.dtype.type(0.5) * zero_sep)
                    else:
                        near = None
                if near is not None:
                    # A second possible level makes a non-exact match ambiguous.
                    near_codes[near] = np.where(near_codes[near] == -1, i, -2)
        fill = (q_codes < 0) & (near_codes >= 0)
        q_codes[fill] = near_codes[fill]
    return codes.astype(np.int8), q_codes


def _support_partition_rank(codes: np.ndarray, treatment: np.ndarray) -> tuple[float, bytes]:
    """Order candidate partitions without imposing distances on category codes.

    Rank by the absolute correlation with the within-cell treatment rate
    (correlation ratio). For two levels this equals the absolute point-biserial
    correlation. Break ties by the unlabeled within-cell count table.
    Equal tables can still represent different partitions.
    """
    _, inverse = np.unique(codes, return_inverse=True)
    sizes = np.bincount(inverse)
    treated = np.bincount(inverse, weights=treatment)
    n = len(codes)
    n1 = int(np.sum(treatment))
    between = math.fsum((n * int(k) - n1 * int(m)) ** 2 / int(m) for k, m in zip(treated, sizes))
    score = math.sqrt(between / max(n * n1 * (n - n1), 1))
    signature = sorted((int(m), min(int(k), int(m - k))) for k, m in zip(treated, sizes))
    return -round(score, 7), np.asarray(signature, dtype=">i8").tobytes()


def _direct_rmst_inputs(
    slices: Sequence[tuple[str, int, int]],
    study: FactualStudy,
    encounters: EncounterSplits,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Raw columns for exact cell diagnostics. Never pass these to tree fits.

    In a multimodal design the manual scaler emits the measured values
    followed by optional missingness indicators. Preserve the indicator
    columns and replace only the first part. Keep each raw column's dtype
    so that e.g. adjacent large integer categories stay distinguishable.
    """
    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for name, start, end in slices:
        if name == "manual" and study.X_manual_ctx is not None:
            ctx, query = study.X_manual_ctx, study.X_manual_q
            if ctx.shape[1] > end - start:
                raise ValueError("Mismatched manual block in follow-up support")
        elif name == "encounter" and encounters.support is not None:
            ctx, query = encounters.support
            if ctx.shape[1] != end - start:
                raise ValueError("Mismatched encounter block in follow-up support")
        else:
            continue
        for j in range(ctx.shape[1]):
            result[start + j] = ctx[:, j], query[:, j]
    return result


def _rmst_sensitivity_cells(
    z: np.ndarray | None,
    n: int,
    direct: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray | None:
    """Code the supplied support design exactly, including a distinct missing level."""
    ids: np.ndarray = np.zeros(n, dtype=np.int64)
    if z is None:
        return ids
    if z.ndim != 2 or z.shape[0] != n:
        return None
    columns: list[np.ndarray] = []
    for j, col in enumerate(z.T):
        if direct and j in direct:
            col = direct[j][0]
        levels, code = np.unique(col, return_inverse=True, equal_nan=True)
        if len(levels) <= 1:
            continue
        if len(levels) > 4 or len(columns) >= 12:
            return None
        columns.append(code)
    if columns:
        cells: dict[tuple[int, ...], int] = {}
        for i, key in enumerate(zip(*columns, strict=True)):
            ids[i] = cells.setdefault(key, len(cells))
            if len(cells) > 64:
                return None
    return ids


def _check_conditional_rmst_support_and_bounds(
    Z_ctx: np.ndarray | None,
    a_int: np.ndarray,
    t_norm_ctx: np.ndarray,
    ev_ctx: np.ndarray,
    *,
    horizon: float,
    g_min_threshold: float = 0.03,
    min_at_risk_h: int = 5,
    seed: int = 0,
    block_slices: Sequence[tuple[str, int, int]] | None = None,
    prespecified_strata: np.ndarray | None = None,
    Z_q: np.ndarray | None = None,
    prespecified_strata_q: np.ndarray | None = None,
    bf_sup: _BlockBundle | None = None,
    bf_sup_q: _BlockBundle | None = None,
    sent_ctx: SentenceSetSplit | None = None,
    sent_q: SentenceSetSplit | None = None,
    followup_screen: FollowupScreen | None = None,
    direct: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    v35_enhanced: bool = False,
) -> dict[str, Any]:
    """V3.4+ marginal + covariate-conditional RMST follow-up support check and standardized bounds.

    Checks:
      1. Marginal per-arm support checks for an unresolved KM survival tail,
         low censoring survival, or an estimated drop below the at-risk count
         minimum attributable to censoring.
      2. Conditional subgroup per-arm support: evaluates prespecified, low-cardinality discrete,
         and 5-split OOF depth-2 covariate rules on BOTH arms combined to measure true target-population
         prevalence ``pop_weight = P_n(X in G)`` (NOT arm-conditional share ``P_n(X in G | A = a)``),
         bounds the union of exhausted strata without double-counting via per-row max tail width,
         and separately flags read-only query-level follow-up support without affecting context ATE.
      3. After withholding, report empirical RMST completion bounds for the observed cohort.
         The separate exact-cell sensitivity calculation makes additional assumptions.
    """
    n = len(a_int)
    H = float(horizon)
    ps_ctx_arr = _validate_prespecified_strata(prespecified_strata, n, "prespecified_strata")
    n_q_sup = 0
    if Z_q is not None:
        Z_q_arr_in = np.asarray(Z_q)
        if Z_q_arr_in.ndim != 2:
            raise ValueError(f"Z_q must be 2D, got shape {Z_q_arr_in.shape}")
        n_q_sup = int(Z_q_arr_in.shape[0])
    if prespecified_strata_q is not None:
        if ps_ctx_arr is None:
            raise ValueError("prespecified_strata_q requires prespecified_strata")
        exp_q_len = n_q_sup if Z_q is not None else int(np.asarray(prespecified_strata_q).shape[0]) if np.asarray(prespecified_strata_q).ndim == 1 else -1
        ps_q_arr = _validate_prespecified_strata(
            prespecified_strata_q, exp_q_len, "prespecified_strata_q", reference=ps_ctx_arr
        )
        n_q_sup = int(len(ps_q_arr)) if ps_q_arr is not None else n_q_sup
    else:
        ps_q_arr = None
    t_clip = np.clip(np.asarray(t_norm_ctx, dtype=np.float64), 0.0, 1.0)
    ev = np.asarray(ev_ctx, dtype=np.int8)
    reached_end = ((ev == 1) | (t_clip >= 1.0 - 1e-12)).astype(np.float64)

    marginal_failed = False
    marginal_g: dict[str, float] = {}
    marginal_n_risk: dict[str, int] = {}
    supported_horizon_by_arm = {"arm0": H, "arm1": H}
    for arm_v in (0, 1):
        ma = a_int == arm_v
        _, _, g_a, km_fail = _compute_sharp_rmst_bounds(t_clip[ma], ev[ma], horizon=H)
        has_cens_a = bool(np.any((ev[ma] == 0) & (t_clip[ma] < 1.0 - 1e-12)))
        n_risk_a = int(np.sum(t_clip[ma] >= 1.0 - 1e-12))
        marginal_g[f"arm{arm_v}"] = float(g_a)
        marginal_n_risk[f"arm{arm_v}"] = n_risk_a
        # Finite-sample heuristic. With event-first ties, n_H / G(H-) is
        # the KM estimate of the survivor count without censoring. Only
        # invoke the count guard when withdrawals plausibly pushed that
        # count below the existing floor. Deaths alone can leave few at H.
        count_failed = (
            has_cens_a
            and 0 < n_risk_a < min_at_risk_h
            and n_risk_a + 1e-12 >= min(int(np.sum(ma)), min_at_risk_h) * g_a
        )
        if km_fail or count_failed or (has_cens_a and g_a < g_min_threshold):
            marginal_failed = True
            t_arm = t_clip[ma]
            ev_arm = ev[ma]
            h_arm = effective_supported_horizon(t_arm, ev_arm, horizon=H, g_thr=max(g_min_threshold, 1e-3))
            if count_failed:
                # The count rule starts only after the first withdrawal. Before
                # that time every restricted outcome is observed, even in tiny arms.
                first_censor = float(np.min(t_arm[ev_arm == 0]))
                kth_last = (
                    float(np.partition(t_arm, -min_at_risk_h)[-min_at_risk_h])
                    if len(t_arm) >= min_at_risk_h else 0.0
                )
                h_arm = min(h_arm, H * max(first_censor, kth_last))
            supported_horizon_by_arm[f"arm{arm_v}"] = h_arm

    def _scale_invariant_round_fit(col: np.ndarray) -> tuple[np.ndarray, float, float]:
        c = np.asarray(col, dtype=np.float64)
        cmin = float(np.min(c))
        cmax = float(np.max(c))
        span = cmax - cmin
        if not math.isfinite(span) or span <= 0.0:
            return np.zeros(len(c), dtype=np.float64), cmin, 0.0
        return np.round((c - cmin) / span, 6), cmin, span

    Z_use: np.ndarray | None = None
    Z_norm_round: np.ndarray | None = None
    Z_q_use: np.ndarray | None = None
    Z_q_norm_round: np.ndarray | None = None
    active_block_col_lists: list[list[int]] = []
    if Z_ctx is not None and Z_ctx.ndim == 2 and Z_ctx.shape[0] == n and Z_ctx.shape[1] > 0:
        Z_clean = np.where(np.isfinite(Z_ctx), np.asarray(Z_ctx, dtype=np.float64), 0.0)
        keep_cols = np.ptp(Z_clean, axis=0) > 0.0
        if np.any(keep_cols):
            Z_use = Z_clean[:, keep_cols]
            if not v35_enhanced:
                fit_cols = [_scale_invariant_round_fit(Z_use[:, j]) for j in range(Z_use.shape[1])]
                Z_norm_round = np.column_stack([fc[0] for fc in fit_cols])
            if Z_q is not None and Z_q.ndim == 2 and Z_q.shape[1] == Z_clean.shape[1] and Z_q.shape[0] > 0:
                Zq_clean = np.where(np.isfinite(Z_q), np.asarray(Z_q, dtype=np.float64), 0.0)
                Z_q_use = Zq_clean[:, keep_cols]
                if not v35_enhanced:
                    Z_q_norm_round = np.column_stack(
                        [
                            np.round((Z_q_use[:, j] - cmin_j) / span_j, 6)
                            if span_j > 0.0
                            else np.zeros(Z_q_use.shape[0], dtype=np.float64)
                            for j, (_cn_j, cmin_j, span_j) in enumerate(fit_cols)
                        ]
                    )
            if block_slices is not None and len(block_slices) >= 2:
                orig_to_new = np.full(Z_clean.shape[1], -1, dtype=np.int64)
                orig_to_new[keep_cols] = np.arange(Z_use.shape[1], dtype=np.int64)
                for _b_nm, s0, s1 in block_slices:
                    mapped = [
                        int(orig_to_new[j])
                        for j in range(s0, min(s1, Z_clean.shape[1]))
                        if orig_to_new[j] >= 0
                    ]
                    if mapped:
                        active_block_col_lists.append(mapped)

    conditional_failed = False
    rmst_unassessed_small_cell_warning = False
    prespecified_rmst_strata_diag: list[dict[str, Any]] = []
    worst_leaf_g: dict[str, float] = {"arm0": marginal_g["arm0"], "arm1": marginal_g["arm1"]}
    failed_leaf_info: list[dict[str, Any]] = []
    worst_observed_stratum: dict[str, Any] | None = None
    worst_observed_key: tuple[float, float, float, int] | None = None
    union_tail_by_row: dict[int, np.ndarray] = {
        0: np.zeros(n, dtype=np.float64),
        1: np.zeros(n, dtype=np.float64),
    }
    union_sources_by_arm: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    q_followup_unsup_mask = np.zeros(n_q_sup, dtype=bool) if n_q_sup > 0 else np.zeros(0, dtype=bool)
    if marginal_failed and n_q_sup > 0:
        q_followup_unsup_mask[:] = True

    rmst_lrt_diag: dict[str, Any] | None = None
    # Direct strata use the supplied levels in V3.5. Tree proposals retain
    # their own imputed covariates and block indices. A constant observed zero
    # with missing values may define a stratum even when there is no tree view.
    low_card_cols: list[int] = []
    if v35_enhanced and Z_ctx is not None and Z_ctx.ndim == 2 and Z_ctx.shape[0] == n:
        if Z_q is not None and Z_q.shape[1] != Z_ctx.shape[1]:
            raise ValueError("Mismatched context and query support columns")
        Z_norm_round = np.zeros(Z_ctx.shape, dtype=np.int8)
        if Z_q is not None and n_q_sup:
            Z_q_norm_round = np.full(Z_q.shape, -1, dtype=np.int8)
        for j, col in enumerate(Z_ctx.T):
            q_col = Z_q[:, j] if Z_q is not None else None
            if direct and j in direct:
                col, q_col = direct[j]
            cell_codes = _direct_support_codes(col, q_col)
            if cell_codes is not None:
                cc, qc = cell_codes
                low_card_cols.append(j)
                Z_norm_round[:, j] = cc
                if Z_q_norm_round is not None and qc is not None:
                    Z_q_norm_round[:, j] = qc
    elif Z_norm_round is not None:
        low_card_cols = [j for j in range(Z_norm_round.shape[1]) if 2 <= np.unique(Z_norm_round[:, j]).size <= 4]
    if Z_use is not None or low_card_cols or ps_ctx_arr is not None:
        is_cens_before_h = ((ev == 0) & (t_clip < 1.0 - 1e-12)).astype(np.int8)

        def _eval_stratum_support(
            arm_v: int,
            ta_sub: np.ndarray,
            eva_sub: np.ndarray,
            source: str,
            *,
            full_ctx_mask: np.ndarray,
            n_arm_total: int,
            p_arm_cens_ef: float,
            t_cens_arm_sorted: np.ndarray,
            n_strata_tested: int,
            ta_rest: np.ndarray | None = None,
            eva_rest: np.ndarray | None = None,
            q_mask: np.ndarray | None = None,
            min_n_ef: int = 8,
        ) -> None:
            nonlocal conditional_failed, worst_observed_stratum, worst_observed_key
            n_l = int(len(ta_sub))
            if n_l < min_n_ef:
                return
            is_cens_l = (eva_sub == 0) & (ta_sub < 1.0 - 1e-12)
            n_cens_l = int(np.sum(is_cens_l))
            n_risk_l = int(np.sum(ta_sub >= 1.0 - 1e-12))
            # Event-free risk-set counts (subjects who did not fail prior to H). Note that
            # conditioning on being event-free excludes earlier deaths, so n_cens_l / n_ef_l
            # is an empirical event-free censoring ratio rather than 1 - G(H-); g_l below is
            # the proper Kaplan-Meier censoring survival estimate G_KM(H-) treating events as
            # competing censoring of C.
            n_ef_l = n_cens_l + n_risk_l
            if n_ef_l < min_n_ef or n_cens_l == 0:
                return
            km_lo_l, km_hi_l, g_l, _ = _compute_sharp_rmst_bounds(ta_sub, eva_sub, horizon=H)
            mk_lo_l, mk_hi_l = _compute_manski_rmst_bounds_stratum(ta_sub, eva_sub, horizon=H)
            km_tail_w = max(0.0, float(km_hi_l - km_lo_l))
            mk_tail_w = max(0.0, float(mk_hi_l - mk_lo_l))
            t_max_l = float(np.max(ta_sub)) * H if n_l > 0 else 0.0
            t_cens_l_sorted = np.sort(ta_sub[is_cens_l])
            t_cens_max_norm = float(t_cens_l_sorted[-1])
            t_cens_max_l = t_cens_max_norm * H
            k_q95 = max(1, min(n_cens_l, int(math.ceil(0.95 * float(n_cens_l)))))
            t_wall_norm = float(t_cens_l_sorted[k_q95 - 1])
            t_wall_l = t_wall_norm * H

            p_null = min(max(float(p_arm_cens_ef), 1e-4), 0.85)
            p_bonf = float(max(1, n_strata_tested)) * float(sp_stats.binom.sf(n_cens_l - 1, n_ef_l, p_null))

            # Rest-of-arm censoring survival G_KM,rest(H-) and arm-relative censoring concentration
            # Fisher diagnostic (non-parametric; zero Uniform-[0, H] time distribution assumption!).
            if ta_rest is not None and eva_rest is not None and len(ta_rest) > 0:
                _, _, g_rest, _ = _compute_sharp_rmst_bounds(ta_rest, eva_rest, horizon=H)
                n_cens_rest = int(np.sum((eva_rest == 0) & (ta_rest < 1.0 - 1e-12)))
                n_risk_rest = int(np.sum(ta_rest >= 1.0 - 1e-12))
            else:
                n_cens_rest = max(0, len(t_cens_arm_sorted) - n_cens_l)
                n_ef_rest_est = max(0, int(round(float(len(t_cens_arm_sorted)) / max(float(p_arm_cens_ef), 1e-6))) - n_ef_l)
                n_risk_rest = max(0, n_ef_rest_est - n_cens_rest)
                g_rest = float(n_risk_rest) / float(max(n_cens_rest + n_risk_rest, 1))
            if (n_cens_rest + n_risk_rest) > 0:
                p_cens_fish_raw = float(
                    sp_stats.fisher_exact([[n_cens_l, n_risk_l], [n_cens_rest, n_risk_rest]], alternative="greater").pvalue
                )
            else:
                p_cens_fish_raw = 1.0
            p_cens_fish_bonf = float(max(1, n_strata_tested)) * p_cens_fish_raw

            # Heuristic complement-Fisher timing diagnostic at the subgroup's data-adaptive q95
            # censoring time (NOT an exact finite-sample calibrated p-value; only computed when
            # at least 10 outside-subgroup censoring times exist — no Uniform-[0, H] fallback!).
            is_prespec_stratum = source == "prespecified_stratum"
            is_fixed_stratum = (
                source.startswith("1d_col")
                or source == "joint_lowcard_cell"
                or is_prespec_stratum
            )
            n_arm_le = int(np.searchsorted(t_cens_arm_sorted, t_wall_norm + 1e-12, side="right"))
            n_in_le = int(np.sum(t_cens_l_sorted <= t_wall_norm + 1e-12))
            n_in_gt = n_cens_l - n_in_le
            n_rest_tot = max(0, len(t_cens_arm_sorted) - n_cens_l)
            n_rest_le = max(0, min(n_rest_tot, n_arm_le - n_in_le))
            n_rest_gt = max(0, n_rest_tot - n_rest_le)
            has_wall_ref = n_rest_tot >= 10
            if has_wall_ref:
                p_wall_raw = float(
                    sp_stats.fisher_exact([[n_in_le, n_in_gt], [n_rest_le, n_rest_gt]], alternative="greater").pvalue
                )
                p_wall_bonf: float | None = float(max(1, n_strata_tested)) * p_wall_raw
            else:
                p_wall_bonf = None

            # Three distinct quantities (Astra 0b017be1 §1.1 / A0B-1):
            #   pop_weight      = P_n(X in G)          [target-population estimand prevalence!]
            #   arm_share       = P_n(X in G | A = a)  [share within observed arm a]
            #   arm_joint_mass  = P_n(X in G, A = a)   [joint observed cell mass]
            full_m_bool = np.asarray(full_ctx_mask, dtype=bool)
            pop_weight = float(np.mean(full_m_bool))
            arm_share = float(n_l) / float(max(n_arm_total, 1))
            arm_joint_mass = float(n_l) / float(max(n, 1))
            mk_arm_impact = arm_share * mk_tail_w
            mk_pop_impact = pop_weight * mk_tail_w

            # Administrative censoring wall across ALL (0, H) weighted on TARGET POPULATION scale
            # gated by the Bonferroni-adjusted Weibull-4.0 Poisson-tail + dead-zone screening
            # heuristic (exact 2-arm + 2-start multiplicity counts; Astra 6012fbcd §2.2 / A60-5).
            if not is_fixed_stratum:
                n_st_2arm = 2 * max(1, int(n_strata_tested))
                g3_tree_res = eval_g3_weibull4_wall_gate(
                    ta_sub,
                    eva_sub,
                    ta_rest if ta_rest is not None else np.zeros(0, dtype=np.float64),
                    eva_rest if eva_rest is not None else np.zeros(0, dtype=np.int8),
                    pop_weight=pop_weight,
                    horizon=H,
                    m_tot=n_st_2arm * 6,
                    m_b1=n_st_2arm * 5,
                    m_b2_lrt=n_st_2arm * 11,
                    m_b2_comp=n_st_2arm * 6,
                    compute_sharp_fn=lambda a_t, b_e, h_v: _compute_sharp_rmst_bounds(a_t, b_e, horizon=h_v),
                    compute_manski_fn=lambda a_t, b_e, h_v: _compute_manski_rmst_bounds_stratum(a_t, b_e, horizon=h_v),
                    min_pop_imp_frac=0.025,
                )
                admin_wall_evidence = bool(g3_tree_res.get("hit", False))
                admin_wall_hit = admin_wall_evidence
                t_eff_l = (
                    float(g3_tree_res["t_supported_eff"])
                    if admin_wall_hit
                    else effective_supported_horizon(ta_sub, eva_sub, horizon=H, g_thr=0.06)
                )
            else:
                admin_wall_evidence = False
                admin_wall_hit = False
                t_eff_l = t_cens_max_l if n_risk_l == 0 else effective_supported_horizon(ta_sub, eva_sub, horizon=H, g_thr=0.06)

            # Under complete risk-set exhaustion, low censoring survival, or an administrative
            # censoring wall, include assumption-free censored-tail width so a lone late event
            # collapsing S_KM to 0 never conceals 100% censoring of all remaining event-free rows.
            use_mk_w = bool(g_l < g_min_threshold or (n_risk_l == 0 and n_cens_l == n_ef_l) or admin_wall_evidence)
            tail_width_l = max(km_tail_w, mk_tail_w) if use_mk_w else km_tail_w
            arm_unid_impact = arm_share * tail_width_l
            pop_unid_impact = pop_weight * tail_width_l

            # Always track the most concerning observed subgroup ranked by target-population impact
            obs_key = (
                round(float(mk_pop_impact), 6),
                -round(float(g_l), 6),
                -round(min(float(p_wall_bonf) if p_wall_bonf is not None else float(p_cens_fish_bonf), 1.0), 9),
                n_cens_l,
            )
            if worst_observed_key is None or obs_key > worst_observed_key:
                worst_observed_key = obs_key
                worst_observed_stratum = {
                    "arm": int(arm_v),
                    "source": str(source),
                    "n_leaf_oof": n_l,
                    "n_pop_stratum": int(np.sum(full_m_bool)),
                    "n_event_free_oof": n_ef_l,
                    "n_cens_oof": n_cens_l,
                    "n_at_risk_h_oof": n_risk_l,
                    "g_km_h_minus_oof": float(g_l),
                    "g_km_h_minus_rest": float(g_rest),
                    "t_max_supported": t_max_l,
                    "t_cens_max_supported": t_cens_max_l,
                    "unidentified_rmst_width": max(km_tail_w, mk_tail_w),
                    "unidentified_pop_rmst_impact": mk_pop_impact,
                    "unidentified_arm_rmst_impact": mk_arm_impact,
                    "pop_weight": pop_weight,
                    "arm_share": arm_share,
                    "arm_joint_mass": arm_joint_mass,
                    "p_bonf_diag": float(p_bonf),
                    "p_wall_bonf_diag": None if p_wall_bonf is None else float(p_wall_bonf),
                    "p_cens_fisher_bonf_diag": float(p_cens_fish_bonf),
                }

            # Stratum-level exhaustion evidence (kept strictly separate from target-population impact!)
            if is_prespec_stratum:
                stratum_exhausted_ev = bool(
                    n_risk_l == 0
                    and n_cens_l == n_ef_l
                    and n_ef_l >= 6
                    and t_max_l < 0.98 * H
                    and tail_width_l >= 0.02 * H
                )
            elif is_fixed_stratum:
                stratum_exhausted_ev = bool(
                    n_risk_l == 0
                    and n_cens_l == n_ef_l
                    and n_ef_l >= 6
                    and g_l < max(2.5 * g_min_threshold, 0.08)
                    and t_max_l < 0.98 * H
                    and tail_width_l >= 0.02 * H
                    and (p_bonf < 0.01 or p_cens_fish_bonf < 0.01)
                )
            else:
                p_g_floor_dir = float(max(1, n_strata_tested)) * float(
                    sp_stats.binom.sf(n_cens_l - 1, n_ef_l, 0.88)
                )
                stratum_exhausted_ev = bool(
                    n_risk_l == 0
                    and n_cens_l == n_ef_l
                    and n_ef_l >= 16
                    and g_l < max(2.5 * g_min_threshold, 0.08)
                    and t_cens_max_l < 0.98 * H
                    and tail_width_l >= 0.02 * H
                    and (
                        (has_wall_ref and p_wall_bonf is not None and p_wall_bonf < 0.01)
                        or (
                            (not has_wall_ref)
                            and n_ef_l >= 20
                            and pop_unid_impact >= 0.025 * H
                            and p_cens_fish_bonf < 1e-4
                            and g_rest >= 0.50
                        )
                        or (
                            n_ef_l >= 28
                            and pop_unid_impact >= 0.025 * H
                            and p_cens_fish_bonf < 1e-5
                            and g_rest >= 0.50
                            and (p_wall_bonf is None or p_wall_bonf < 0.20)
                        )
                        or (p_bonf < 0.002 and p_g_floor_dir < 0.05)
                    )
                )

            # Flag read-only query-level follow-up unsupport and accumulate non-overlapping union bound
            # (caller-prespecified exhausted strata ALWAYS contribute to the union without a 0.5% H drop!)
            if (stratum_exhausted_ev or admin_wall_evidence) and tail_width_l >= 0.02 * H:
                if q_mask is not None and len(q_followup_unsup_mask) == len(q_mask):
                    q_followup_unsup_mask[:] = q_followup_unsup_mask | np.asarray(q_mask, dtype=bool)
                if is_prespec_stratum or pop_unid_impact >= 0.005 * H:
                    union_tail_by_row[arm_v][full_m_bool] = np.maximum(
                        union_tail_by_row[arm_v][full_m_bool], float(tail_width_l)
                    )
                    union_sources_by_arm[arm_v].append(
                        {
                            "arm": int(arm_v),
                            "source": str(source),
                            "n_leaf_oof": n_l,
                            "n_pop_stratum": int(np.sum(full_m_bool)),
                            "n_event_free_oof": n_ef_l,
                            "n_cens_oof": n_cens_l,
                            "n_at_risk_h_oof": n_risk_l,
                            "g_km_h_minus_oof": float(g_l),
                            "g_km_h_minus_rest": float(g_rest),
                            "t_max_supported": t_max_l,
                            "t_cens_max_supported": t_cens_max_l,
                            "unidentified_rmst_width": tail_width_l,
                            "unidentified_pop_rmst_impact": pop_unid_impact,
                            "unidentified_arm_rmst_impact": arm_unid_impact,
                            "pop_weight": pop_weight,
                            "arm_share": arm_share,
                            "arm_joint_mass": arm_joint_mass,
                        }
                    )

            if tail_width_l < 0.02 * H or pop_unid_impact < 0.005 * H:
                return

            direct_exhausted = bool(stratum_exhausted_ev and pop_unid_impact >= 0.015 * H)

            if not (direct_exhausted or admin_wall_hit):
                if pop_unid_impact < 0.015 * H:
                    return
                if n_cens_l < max(min_n_ef, int(math.ceil(0.85 * n_ef_l))):
                    return
                if p_bonf >= 0.002:
                    return
                if not is_fixed_stratum:
                    p_g_floor_bonf = float(max(1, n_strata_tested)) * float(
                        sp_stats.binom.sf(n_cens_l - 1, n_ef_l, 0.88)
                    )
                    if p_g_floor_bonf >= 0.05:
                        return
                if not is_prespec_stratum and g_l >= max(2.5 * g_min_threshold, 0.08):
                    return
            worst_leaf_g[f"arm{arm_v}"] = min(worst_leaf_g[f"arm{arm_v}"], float(g_l))
            risk_exhausted = bool(n_risk_l == 0 and (is_prespec_stratum or g_l < max(2.5 * g_min_threshold, 0.08)))
            if admin_wall_hit or g_l < g_min_threshold or risk_exhausted:
                conditional_failed = True
                union_tail_by_row[arm_v][full_m_bool] = np.maximum(
                    union_tail_by_row[arm_v][full_m_bool], float(tail_width_l)
                )
                if q_mask is not None and len(q_followup_unsup_mask) == len(q_mask):
                    q_followup_unsup_mask[:] = q_followup_unsup_mask | np.asarray(q_mask, dtype=bool)
                trig_nm = (
                    "direct_risk_set_exhaustion"
                    if direct_exhausted
                    else ("administrative_censoring_wall" if admin_wall_hit else "arm_relative_concentration")
                )
                failed_leaf_info.append(
                    {
                        "arm": arm_v,
                        "source": source,
                        "trigger": trig_nm,
                        "n_leaf_oof": n_l,
                        "n_pop_stratum": int(np.sum(full_m_bool)),
                        "n_event_free_oof": n_ef_l,
                        "n_cens_oof": n_cens_l,
                        "n_at_risk_h_oof": n_risk_l,
                        "g_km_h_minus_oof": float(g_l),
                        "g_km_h_minus_rest": float(g_rest),
                        "t_max_supported": t_max_l,
                        "t_cens_max_supported": t_eff_l if admin_wall_hit else t_cens_max_l,
                        "t_supported_eff": t_eff_l,
                        "unidentified_rmst_width": tail_width_l,
                        "unidentified_pop_rmst_impact": pop_unid_impact,
                        "unidentified_arm_rmst_impact": arm_unid_impact,
                        "pop_weight": pop_weight,
                        "arm_share": arm_share,
                        "arm_joint_mass": arm_joint_mass,
                        "p_bonf_diag": float(p_bonf),
                        "p_wall_bonf_diag": None if p_wall_bonf is None else float(p_wall_bonf),
                        "p_cens_fisher_bonf_diag": float(p_cens_fish_bonf),
                    }
                )

        # 2.0 Caller-prespecified clinical strata audit BEFORE the arm-level n_cens_arm >= 6 gate
        #     (Astra 6012fbcd §2.1 / A60-1): EVERY declared (stratum, arm) is audited with ZERO
        #     sample-size dropout, separating structural exhaustion (n_ef >= 6), unassessed small-cell
        #     exhaustion (n_ef < 6), absent arms (n_a == 0), complete mortality (identified), and
        #     small-cell reached-H (warning only). Always populates query flags, max supported horizon,
        #     and disjoint target-population union tail bounds (A0B-1).
        if ps_ctx_arr is not None:
            u_ps = np.unique(ps_ctx_arr)
            if ps_q_arr is not None:
                # Query-only strata have no follow-up data in either arm.
                q_followup_unsup_mask |= ~np.isin(ps_q_arr, u_ps)
            n_u_ps = max(1, int(u_ps.size))
            for arm_v in (0, 1):
                ma_ps = a_int == arm_v
                idx_arm_ps = np.where(ma_ps)[0]
                n_a_ps = len(idx_arm_ps)
                y_cens_ps = is_cens_before_h[idx_arm_ps]
                n_cens_arm_ps = int(np.sum(y_cens_ps))
                n_risk_arm_ps = int(np.sum(t_clip[idx_arm_ps] >= 1.0 - 1e-12))
                n_ef_arm_ps = n_cens_arm_ps + n_risk_arm_ps
                p_arm_ef_ps = float(n_cens_arm_ps) / float(max(n_ef_arm_ps, 1))
                t_cens_sorted_ps = np.sort(t_clip[idx_arm_ps][y_cens_ps == 1])
                ps_arm_vals = ps_ctx_arr[idx_arm_ps]
                for ps_v in u_ps:
                    full_m_ps = ps_ctx_arr == ps_v
                    pop_w_ps = float(np.mean(full_m_ps))
                    q_m_ps = (ps_q_arr == ps_v) if ps_q_arr is not None else None
                    sm_ps = ps_arm_vals == ps_v
                    n_sub_ps = int(np.sum(sm_ps))
                    arm_sh_ps = float(n_sub_ps) / float(max(n_a_ps, 1))
                    arm_jm_ps = float(n_sub_ps) / float(max(n, 1))
                    if n_sub_ps == 0:
                        rmst_unassessed_small_cell_warning = True
                        tw_ps = H
                        pop_imp_ps = pop_w_ps * tw_ps
                        entry_ps = {
                            "arm": int(arm_v),
                            "source": "prespecified_stratum",
                            "stratum": str(ps_v),
                            "status": "arm_absent_in_stratum",
                            "n_leaf_oof": 0,
                            "n_pop_stratum": int(np.sum(full_m_ps)),
                            "n_event_free_oof": 0,
                            "n_cens_oof": 0,
                            "n_at_risk_h_oof": 0,
                            "g_km_h_minus_oof": 0.0,
                            "g_km_h_minus_rest": float(marginal_g[f"arm{arm_v}"]),
                            "t_max_supported": 0.0,
                            "t_cens_max_supported": 0.0,
                            "t_supported_eff": 0.0,
                            "unidentified_rmst_width": tw_ps,
                            "unidentified_pop_rmst_impact": pop_imp_ps,
                            "unidentified_arm_rmst_impact": 0.0,
                            "pop_weight": pop_w_ps,
                            "arm_share": 0.0,
                            "arm_joint_mass": 0.0,
                        }
                        prespecified_rmst_strata_diag.append(entry_ps)
                        worst_leaf_g[f"arm{arm_v}"] = 0.0
                        if q_m_ps is not None and len(q_followup_unsup_mask) == len(q_m_ps):
                            q_followup_unsup_mask[:] = q_followup_unsup_mask | np.asarray(q_m_ps, dtype=bool)
                        union_tail_by_row[arm_v][full_m_ps] = np.maximum(union_tail_by_row[arm_v][full_m_ps], tw_ps)
                        union_sources_by_arm[arm_v].append(entry_ps)
                        obs_k_ps = (round(float(pop_imp_ps), 6), 0.0, 0.0, 0)
                        if worst_observed_key is None or obs_k_ps > worst_observed_key:
                            worst_observed_key = obs_k_ps
                            worst_observed_stratum = dict(entry_ps)
                        if pop_imp_ps >= 0.015 * H:
                            conditional_failed = True
                            failed_leaf_info.append({**entry_ps, "trigger": "prespecified_arm_absent_in_stratum"})
                        continue

                    ta_sub_ps = t_clip[idx_arm_ps[sm_ps]]
                    eva_sub_ps = ev[idx_arm_ps[sm_ps]]
                    ta_rest_ps = t_clip[idx_arm_ps[~sm_ps]]
                    eva_rest_ps = ev[idx_arm_ps[~sm_ps]]
                    is_c_ps = (eva_sub_ps == 0) & (ta_sub_ps < 1.0 - 1e-12)
                    n_c_ps = int(np.sum(is_c_ps))
                    n_r_ps = int(np.sum(ta_sub_ps >= 1.0 - 1e-12))
                    n_ef_ps = n_c_ps + n_r_ps
                    t_max_ps = float(np.max(ta_sub_ps)) * H
                    if n_r_ps == 0 and n_c_ps == 0:
                        # Complete observed mortality prior to H: RMST is point-identified (0 missing tail)
                        prespecified_rmst_strata_diag.append(
                            {
                                "arm": int(arm_v),
                                "source": "prespecified_stratum",
                                "stratum": str(ps_v),
                                "status": "complete_mortality_identified",
                                "n_leaf_oof": n_sub_ps,
                                "n_pop_stratum": int(np.sum(full_m_ps)),
                                "n_event_free_oof": 0,
                                "n_cens_oof": 0,
                                "n_at_risk_h_oof": 0,
                                "t_max_supported": t_max_ps,
                                "unidentified_rmst_width": 0.0,
                                "unidentified_pop_rmst_impact": 0.0,
                                "pop_weight": pop_w_ps,
                            }
                        )
                        continue
                    if n_r_ps == 0 and n_c_ps > 0:
                        # Check whether KM-RMST actually has unidentified tail mass (S_KM(t_max) > 0).
                        # If all remaining at-risk subjects died before H (km_tw_ps <= 1e-9, e.g. early
                        # dropouts followed by complete mortality of all survivors before H), KM-RMST is
                        # point-identified (0 missing tail) -> do NOT falsely abstain (honesty-r3 #669)!
                        km_lo_ps, km_hi_ps, g_ps, _ = _compute_sharp_rmst_bounds(ta_sub_ps, eva_sub_ps, horizon=H)
                        km_tw_ps = max(0.0, float(km_hi_ps - km_lo_ps))
                        is_small_ps = bool(n_ef_ps < 6)
                        if km_tw_ps <= 1e-9:
                            if is_small_ps:
                                rmst_unassessed_small_cell_warning = True
                            prespecified_rmst_strata_diag.append(
                                {
                                    "arm": int(arm_v),
                                    "source": "prespecified_stratum",
                                    "stratum": str(ps_v),
                                    "status": "complete_mortality_identified",
                                    "n_leaf_oof": n_sub_ps,
                                    "n_pop_stratum": int(np.sum(full_m_ps)),
                                    "n_event_free_oof": n_ef_ps,
                                    "n_cens_oof": n_c_ps,
                                    "n_at_risk_h_oof": 0,
                                    "g_km_h_minus_oof": float(g_ps),
                                    "t_max_supported": t_max_ps,
                                    "unidentified_rmst_width": 0.0,
                                    "unidentified_pop_rmst_impact": 0.0,
                                    "pop_weight": pop_w_ps,
                                }
                            )
                            continue
                        # Complete follow-up exhaustion prior to H with positive surviving mass S_KM(t_max) > 0
                        # (handles both n_ef >= 6 and n_ef < 6, incl. heavy early-death strata with n_ef < 6!)
                        mk_lo_ps, mk_hi_ps = _compute_manski_rmst_bounds_stratum(ta_sub_ps, eva_sub_ps, horizon=H)
                        tw_ps = max(km_tw_ps, max(0.0, float(mk_hi_ps - mk_lo_ps)))
                        pop_imp_ps = pop_w_ps * tw_ps
                        arm_imp_ps = arm_sh_ps * tw_ps
                        t_cmax_ps = float(np.max(ta_sub_ps[is_c_ps])) * H
                        g_rest_ps = (
                            float(_compute_sharp_rmst_bounds(ta_rest_ps, eva_rest_ps, horizon=H)[2])
                            if len(ta_rest_ps) > 0
                            else float(marginal_g[f"arm{arm_v}"])
                        )
                        if is_small_ps:
                            rmst_unassessed_small_cell_warning = True
                        status_ps = (
                            "unassessed_small_cell_followup_exhaustion"
                            if is_small_ps
                            else "structural_followup_exhaustion"
                        )
                        entry_ps = {
                            "arm": int(arm_v),
                            "source": "prespecified_stratum",
                            "stratum": str(ps_v),
                            "status": status_ps,
                            "n_leaf_oof": n_sub_ps,
                            "n_pop_stratum": int(np.sum(full_m_ps)),
                            "n_event_free_oof": n_ef_ps,
                            "n_cens_oof": n_c_ps,
                            "n_at_risk_h_oof": 0,
                            "g_km_h_minus_oof": float(g_ps),
                            "g_km_h_minus_rest": g_rest_ps,
                            "t_max_supported": t_max_ps,
                            "t_cens_max_supported": t_cmax_ps,
                            "t_supported_eff": t_cmax_ps,
                            "unidentified_rmst_width": tw_ps,
                            "unidentified_pop_rmst_impact": pop_imp_ps,
                            "unidentified_arm_rmst_impact": arm_imp_ps,
                            "pop_weight": pop_w_ps,
                            "arm_share": arm_sh_ps,
                            "arm_joint_mass": arm_jm_ps,
                        }
                        prespecified_rmst_strata_diag.append(entry_ps)
                        obs_k_ps = (round(float(pop_imp_ps), 6), -round(float(g_ps), 6), 0.0, n_c_ps)
                        if worst_observed_key is None or obs_k_ps > worst_observed_key:
                            worst_observed_key = obs_k_ps
                            worst_observed_stratum = dict(entry_ps)
                        if tw_ps >= 0.02 * H and t_cmax_ps < 0.98 * H:
                            worst_leaf_g[f"arm{arm_v}"] = min(worst_leaf_g[f"arm{arm_v}"], float(g_ps))
                            if q_m_ps is not None and len(q_followup_unsup_mask) == len(q_m_ps):
                                q_followup_unsup_mask[:] = q_followup_unsup_mask | np.asarray(q_m_ps, dtype=bool)
                            union_tail_by_row[arm_v][full_m_ps] = np.maximum(
                                union_tail_by_row[arm_v][full_m_ps], tw_ps
                            )
                            union_sources_by_arm[arm_v].append(entry_ps)
                            if pop_imp_ps >= 0.015 * H:
                                conditional_failed = True
                                failed_leaf_info.append({**entry_ps, "trigger": status_ps})
                        continue
                    if n_ef_ps < 6:
                        # Follow-up reached H (n_r_ps > 0), but < 6 event-free rows: warn only (zero FP!)
                        rmst_unassessed_small_cell_warning = True
                        prespecified_rmst_strata_diag.append(
                            {
                                "arm": int(arm_v),
                                "source": "prespecified_stratum",
                                "stratum": str(ps_v),
                                "status": "unassessed_small_cell_reached_h",
                                "n_leaf_oof": n_sub_ps,
                                "n_pop_stratum": int(np.sum(full_m_ps)),
                                "n_event_free_oof": n_ef_ps,
                                "n_cens_oof": n_c_ps,
                                "n_at_risk_h_oof": n_r_ps,
                                "t_max_supported": t_max_ps,
                                "pop_weight": pop_w_ps,
                            }
                        )
                        continue
                    prespecified_rmst_strata_diag.append(
                        {
                            "arm": int(arm_v),
                            "source": "prespecified_stratum",
                            "stratum": str(ps_v),
                            "status": "adequate_or_testable",
                            "n_leaf_oof": n_sub_ps,
                            "n_pop_stratum": int(np.sum(full_m_ps)),
                            "n_event_free_oof": n_ef_ps,
                            "n_cens_oof": n_c_ps,
                            "n_at_risk_h_oof": n_r_ps,
                            "t_max_supported": t_max_ps,
                            "pop_weight": pop_w_ps,
                        }
                    )
                    if n_c_ps > 0:
                        _eval_stratum_support(
                            arm_v,
                            ta_sub_ps,
                            eva_sub_ps,
                            "prespecified_stratum",
                            full_ctx_mask=full_m_ps,
                            n_arm_total=n_a_ps,
                            p_arm_cens_ef=p_arm_ef_ps,
                            t_cens_arm_sorted=t_cens_sorted_ps,
                            n_strata_tested=n_u_ps,
                            ta_rest=ta_rest_ps,
                            eva_rest=eva_rest_ps,
                            q_mask=q_m_ps,
                            min_n_ef=6,
                        )

        for arm_v in (0, 1):
            ma = a_int == arm_v
            idx_arm = np.where(ma)[0]
            idx_other = np.where(~ma)[0]
            n_a = len(idx_arm)
            y_cens_a = is_cens_before_h[idx_arm]
            n_cens_arm = int(np.sum(y_cens_a))
            n_risk_arm = int(np.sum(t_clip[idx_arm] >= 1.0 - 1e-12))
            n_ef_arm = n_cens_arm + n_risk_arm
            if n_cens_arm < 6 or n_a < 24 or n_ef_arm < 12 or n_risk_arm == 0:
                continue
            p_arm_ef = float(n_cens_arm) / float(n_ef_arm)
            t_cens_arm_sorted = np.sort(t_clip[idx_arm][y_cens_a == 1])

            if Z_norm_round is None:
                continue

            # 2a. Direct exact low-cardinality stratum checks (scale-invariant discrete levels!)
            # V3.5 counts the full family below. Taking an input prefix could
            # hide an exhausted stratum after a column permutation.
            lc_scan = low_card_cols if v35_enhanced else low_card_cols[:64]
            n_1d_cells = sum(int(np.unique(Z_norm_round[:, j]).size) for j in lc_scan)
            for j in lc_scan:
                vals_j_all = Z_norm_round[:, j]
                vals_j_arm = vals_j_all[idx_arm]
                for uv in np.unique(vals_j_arm):
                    sm = vals_j_arm == uv
                    full_m_1d = vals_j_all == uv
                    q_m_1d = (Z_q_norm_round[:, j] == uv) if Z_q_norm_round is not None else None
                    _eval_stratum_support(
                        arm_v,
                        t_clip[idx_arm[sm]],
                        ev[idx_arm[sm]],
                        f"1d_col{j}",
                        full_ctx_mask=full_m_1d,
                        n_arm_total=n_a,
                        p_arm_cens_ef=p_arm_ef,
                        t_cens_arm_sorted=t_cens_arm_sorted,
                        n_strata_tested=max(1, n_1d_cells),
                        ta_rest=t_clip[idx_arm[~sm]],
                        eva_rest=ev[idx_arm[~sm]],
                        q_mask=q_m_1d,
                        min_n_ef=6,
                    )

            if 2 <= len(low_card_cols) <= 8:
                Z_lc_all = Z_norm_round[:, low_card_cols]
                Z_lc_arm = Z_lc_all[idx_arm]
                cell_map: dict[tuple[float, ...], list[int]] = {}
                for loc_i in range(n_a):
                    key = tuple(float(v) for v in Z_lc_arm[loc_i])
                    cell_map.setdefault(key, []).append(loc_i)
                full_cell_map: dict[tuple[float, ...], list[int]] = {}
                for gi in range(n):
                    key = tuple(float(v) for v in Z_lc_all[gi])
                    full_cell_map.setdefault(key, []).append(gi)
                q_cell_map: dict[tuple[float, ...], list[int]] | None = None
                if Z_q_norm_round is not None:
                    Z_lc_q = Z_q_norm_round[:, low_card_cols]
                    q_cell_map = {}
                    for qi in range(Z_lc_q.shape[0]):
                        q_cell_map.setdefault(tuple(float(v) for v in Z_lc_q[qi]), []).append(qi)
                if len(cell_map) <= 64:
                    min_cell_ef = max(6, int(round(0.03 * n_ef_arm)))
                    for ckey, loc_list in cell_map.items():
                        if len(loc_list) >= min_cell_ef:
                            sm_c = np.zeros(n_a, dtype=bool)
                            sm_c[np.asarray(loc_list, dtype=np.int64)] = True
                            full_m_c = np.zeros(n, dtype=bool)
                            full_m_c[np.asarray(full_cell_map.get(ckey, []), dtype=np.int64)] = True
                            q_m_c: np.ndarray | None = None
                            if q_cell_map is not None:
                                q_m_c = np.zeros(Z_q_norm_round.shape[0], dtype=bool)
                                q_ids = q_cell_map.get(ckey)
                                if q_ids:
                                    q_m_c[np.asarray(q_ids, dtype=np.int64)] = True
                            _eval_stratum_support(
                                arm_v,
                                t_clip[idx_arm[sm_c]],
                                ev[idx_arm[sm_c]],
                                "joint_lowcard_cell",
                                full_ctx_mask=full_m_c,
                                n_arm_total=n_a,
                                p_arm_cens_ef=p_arm_ef,
                                t_cens_arm_sorted=t_cens_arm_sorted,
                                n_strata_tested=max(1, len(cell_map)),
                                ta_rest=t_clip[idx_arm[~sm_c]],
                                eva_rest=ev[idx_arm[~sm_c]],
                                q_mask=q_m_c,
                                min_n_ef=min_cell_ef,
                            )

            if Z_use is None:
                continue
            # 2b. Arm-label-invariant 5-split majority-consensus K=5 stratified OOF depth-2 trees
            #     across horizon checkpoints (H/2, 3H/4, H) on the EVENT-FREE RISK SET. Held-out
            #     fold trees are evaluated BOTH OOF on arm a AND out-of-sample on arm (1 - a) to
            #     measure true target-population prevalence P_n(X in G) (Astra 0b017be1 §1.1), plus
            #     read-only row-wise on Z_q for query-level follow-up support diagnostics.
            k_cf = 5 if n_a >= 60 else 2
            rep_offsets = (0, 1009, 2027, 3037, 4057)
            min_consensus_votes = 3
            ef_mask_a = (ev[idx_arm] == 0) | (t_clip[idx_arm] >= 1.0 - 1e-12)
            col_views: list[np.ndarray] = [np.arange(Z_use.shape[1], dtype=np.int64)]
            for b_cols in active_block_col_lists:
                if len(b_cols) < Z_use.shape[1]:
                    col_views.append(np.asarray(b_cols, dtype=np.int64))
            n_views = len(col_views)
            n_oof_tests = max(12, 4 * n_views)
            n_oth = len(idx_other)
            n_q_tree = int(Z_q_use.shape[0]) if Z_q_use is not None else 0

            split_parts_reps: list[list[np.ndarray]] = []
            for rep_off in rep_offsets:
                rng_cf = np.random.default_rng(seed + 701 + rep_off)
                i0_c = rng_cf.permutation(np.where(y_cens_a == 0)[0])
                i1_c = rng_cf.permutation(np.where(y_cens_a == 1)[0])
                fold_lists: list[list[int]] = [[] for _ in range(k_cf)]
                for pos_c, ix_c in enumerate(i0_c):
                    fold_lists[pos_c % k_cf].append(int(ix_c))
                for pos_c, ix_c in enumerate(i1_c):
                    fold_lists[pos_c % k_cf].append(int(ix_c))
                split_parts_reps.append([np.asarray(sorted(fl), dtype=np.int64) for fl in fold_lists])

            for v_i, view_cols in enumerate(col_views):
                exh_votes_by_tau = [np.zeros(n_a, dtype=np.int64) for _ in range(3)]
                worst_votes_full = np.zeros(n_a, dtype=np.int64)
                exh_votes_oth_by_tau = [np.zeros(n_oth, dtype=np.int64) for _ in range(3)]
                worst_votes_oth = np.zeros(n_oth, dtype=np.int64)
                exh_votes_q_by_tau = [np.zeros(n_q_tree, dtype=np.int64) for _ in range(3)]
                worst_votes_q = np.zeros(n_q_tree, dtype=np.int64)
                Z_oth_v = Z_use[idx_other][:, view_cols] if n_oth > 0 else None
                Z_q_v = Z_q_use[:, view_cols] if Z_q_use is not None and n_q_tree > 0 else None
                for rep_off, fold_parts in zip(rep_offsets, split_parts_reps):
                    in_exh_rep = [np.zeros(n_a, dtype=bool) for _ in range(3)]
                    in_worst_rep = np.zeros(n_a, dtype=bool)
                    oth_exh_hits = [np.zeros(n_oth, dtype=np.int64) for _ in range(3)]
                    oth_worst_hits = np.zeros(n_oth, dtype=np.int64)
                    q_exh_hits = [np.zeros(n_q_tree, dtype=np.int64) for _ in range(3)]
                    q_worst_hits = np.zeros(n_q_tree, dtype=np.int64)
                    n_fitted_tau = [0, 0, 0]
                    n_fitted_worst = 0
                    for k_i in range(k_cf):
                        f_va_loc = fold_parts[k_i]
                        f_tr_loc = np.concatenate([fold_parts[j] for j in range(k_cf) if j != k_i])
                        ef_tr_loc = f_tr_loc[ef_mask_a[f_tr_loc]]
                        n_ef_tr = len(ef_tr_loc)
                        if n_ef_tr < 16:
                            continue
                        y_ftr_full = y_cens_a[ef_tr_loc]
                        if np.unique(y_ftr_full).size < 2:
                            continue
                        msl_a = max(6, int(round(0.03 * n_ef_tr)))
                        if 2 * msl_a > n_ef_tr:
                            continue
                        t_ef_tr = t_clip[idx_arm[ef_tr_loc]]
                        Z_tr_ef_v = Z_use[idx_arm[ef_tr_loc]][:, view_cols]
                        Z_tr_all_v = Z_use[idx_arm[f_tr_loc]][:, view_cols]
                        Z_va_all_v = Z_use[idx_arm[f_va_loc]][:, view_cols]
                        ta_tr, eva_tr = t_clip[idx_arm[f_tr_loc]], ev[idx_arm[f_tr_loc]]

                        for t_i, tau_c in enumerate((0.50, 0.75, 1.00)):
                            y_tgt = (
                                y_ftr_full
                                if tau_c >= 1.0 - 1e-9
                                else ((y_ftr_full == 1) & (t_ef_tr <= tau_c + 1e-12)).astype(np.int8)
                            )
                            if np.unique(y_tgt).size < 2 or int(np.sum(y_tgt == 1)) < msl_a:
                                continue
                            Z_tr_ef, Z_tr_all, Z_va_all = Z_tr_ef_v, Z_tr_all_v, Z_va_all_v
                            sel_ef: np.ndarray | None = None
                            if Z_tr_ef.shape[1] > 24:
                                sc_ef = _marginal_relevance_scores(Z_tr_ef, y_tgt.astype(np.float64))
                                sel_ef = _universal_screen_cols(Z_tr_ef, sc_ef, mult=1.2, min_k=8, max_k=24)
                                Z_tr_ef = Z_tr_ef[:, sel_ef]
                                Z_tr_all = Z_tr_all[:, sel_ef]
                                Z_va_all = Z_va_all[:, sel_ef]
                            clf = DecisionTreeClassifier(
                                max_depth=2,
                                min_samples_leaf=msl_a,
                                random_state=seed + 709 + rep_off + 13 * v_i + 31 * k_i + 7 * t_i,
                            )
                            clf.fit(Z_tr_ef, y_tgt)
                            n_fitted_tau[t_i] += 1
                            if t_i == 2:
                                n_fitted_worst += 1
                            tr_lids = clf.apply(Z_tr_all)
                            va_lids = clf.apply(Z_va_all)
                            best_key = None
                            worst_lid = None
                            exh_lids: set[int] = set()
                            for lid in np.unique(tr_lids):
                                m_tr = tr_lids == lid
                                tl, el = ta_tr[m_tr], eva_tr[m_tr]
                                ic_l = (el == 0) & (tl < 1.0 - 1e-12)
                                nc = int(np.sum(ic_l))
                                nr = int(np.sum(tl >= 1.0 - 1e-12))
                                nef = nc + nr
                                if nef < msl_a or nc == 0:
                                    continue
                                _, _, g_tr, _ = _compute_sharp_rmst_bounds(tl, el, horizon=H)
                                pc = float(nc) / float(nef)
                                tc_max = float(np.max(tl[ic_l]))
                                if t_i == 2:
                                    key = (round(float(g_tr), 6), round(-pc, 6), round(tc_max, 6), -nef)
                                    if best_key is None or key < best_key:
                                        best_key = key
                                        worst_lid = int(lid)
                                # Collect exhausted leaves across ALL (0, 0.98) without 0.78 cliff (F49-2)!
                                if (nr == 0 or g_tr < 0.12) and pc >= 0.90 and tc_max < 0.98:
                                    exh_lids.add(int(lid))
                            if t_i == 2 and worst_lid is not None:
                                in_worst_rep[f_va_loc[va_lids == worst_lid]] = True
                            if exh_lids:
                                in_exh_rep[t_i][f_va_loc[np.isin(va_lids, list(exh_lids))]] = True
                            if Z_oth_v is not None and (exh_lids or (t_i == 2 and worst_lid is not None)):
                                Z_oth_in = Z_oth_v[:, sel_ef] if sel_ef is not None else Z_oth_v
                                oth_lids = clf.apply(Z_oth_in)
                                if t_i == 2 and worst_lid is not None:
                                    oth_worst_hits += (oth_lids == worst_lid).astype(np.int64)
                                if exh_lids:
                                    oth_exh_hits[t_i] += np.isin(oth_lids, list(exh_lids)).astype(np.int64)
                            if Z_q_v is not None and (exh_lids or (t_i == 2 and worst_lid is not None)):
                                Z_q_in = Z_q_v[:, sel_ef] if sel_ef is not None else Z_q_v
                                q_lids = clf.apply(Z_q_in)
                                if t_i == 2 and worst_lid is not None:
                                    q_worst_hits += (q_lids == worst_lid).astype(np.int64)
                                if exh_lids:
                                    q_exh_hits[t_i] += np.isin(q_lids, list(exh_lids)).astype(np.int64)
                    for t_i in range(3):
                        exh_votes_by_tau[t_i] += in_exh_rep[t_i].astype(np.int64)
                        if n_fitted_tau[t_i] > 0:
                            maj_f = (n_fitted_tau[t_i] + 1) // 2
                            exh_votes_oth_by_tau[t_i] += (oth_exh_hits[t_i] >= maj_f).astype(np.int64)
                            if n_q_tree > 0:
                                exh_votes_q_by_tau[t_i] += (q_exh_hits[t_i] >= maj_f).astype(np.int64)
                    worst_votes_full += in_worst_rep.astype(np.int64)
                    if n_fitted_worst > 0:
                        maj_w = (n_fitted_worst + 1) // 2
                        worst_votes_oth += (oth_worst_hits >= maj_w).astype(np.int64)
                        if n_q_tree > 0:
                            worst_votes_q += (q_worst_hits >= maj_w).astype(np.int64)

                for src_nm, mask_arm, mask_oth, mask_qv in (
                    (
                        "tree_d2_h50_oof",
                        exh_votes_by_tau[0] >= min_consensus_votes,
                        exh_votes_oth_by_tau[0] >= min_consensus_votes,
                        exh_votes_q_by_tau[0] >= min_consensus_votes if n_q_tree > 0 else None,
                    ),
                    (
                        "tree_d2_h75_oof",
                        exh_votes_by_tau[1] >= min_consensus_votes,
                        exh_votes_oth_by_tau[1] >= min_consensus_votes,
                        exh_votes_q_by_tau[1] >= min_consensus_votes if n_q_tree > 0 else None,
                    ),
                    (
                        "tree_d2_exh_oof",
                        exh_votes_by_tau[2] >= min_consensus_votes,
                        exh_votes_oth_by_tau[2] >= min_consensus_votes,
                        exh_votes_q_by_tau[2] >= min_consensus_votes if n_q_tree > 0 else None,
                    ),
                    (
                        "tree_d2_ef_oof",
                        worst_votes_full >= min_consensus_votes,
                        worst_votes_oth >= min_consensus_votes,
                        worst_votes_q >= min_consensus_votes if n_q_tree > 0 else None,
                    ),
                ):
                    if np.any(mask_arm):
                        full_m_tr = np.zeros(n, dtype=bool)
                        full_m_tr[idx_arm[mask_arm]] = True
                        if n_oth > 0:
                            full_m_tr[idx_other[mask_oth]] = True
                        _eval_stratum_support(
                            arm_v,
                            t_clip[idx_arm[mask_arm]],
                            ev[idx_arm[mask_arm]],
                            src_nm,
                            full_ctx_mask=full_m_tr,
                            n_arm_total=n_a,
                            p_arm_cens_ef=p_arm_ef,
                            t_cens_arm_sorted=t_cens_arm_sorted,
                            n_strata_tested=n_oof_tests,
                            ta_rest=t_clip[idx_arm[~mask_arm]],
                            eva_rest=ev[idx_arm[~mask_arm]],
                            q_mask=mask_qv,
                            min_n_ef=6,
                        )

        # 2c. Round 3 Target 2: 5-fold swap-symmetric OOF covariate-conditional censoring proposals
        #     (pooled survival + arm MKL-Tensor martingale + arm L1/LGB at tau=0.88) under the
        #     Bonferroni-adjusted Weibull-4.0 Poisson-tail hazard-cliff + dead-zone screening heuristic
        #     with exact 2-arm + 2-start multiplicity (m_b1=240, m_b2_lrt=528, m_b2_comp=288; A60-5 / D22-3)!
        if bf_sup is not None and not marginal_failed:
            oof_g3_res = run_oof_rmst_censor_support_proposals(
                bf_sup,
                bf_sup_q,
                sent_ctx,
                sent_q,
                a_int,
                t_clip,
                ev,
                horizon=H,
                seed=seed,
                swap_folds_fn=_swap_symmetric_folds,
                compute_sharp_fn=lambda a_t, b_e, h_v: _compute_sharp_rmst_bounds(a_t, b_e, horizon=h_v),
                compute_manski_fn=lambda a_t, b_e, h_v: _compute_manski_rmst_bounds_stratum(a_t, b_e, horizon=h_v),
                pooled_censor_cls=_PooledRMSTCensorModel,
                exact_arm_cls=_ExactTimeRMSTArmModel,
                block_bundle_cls=_BlockBundle,
                joint_block_ridge_fn=_fit_joint_block_ridge,
                sparse_l1_logistic_fn=_fit_sparse_l1_logistic,
                canonical_adapter_cls=_CanonicalFeatureAdapter,
            )
            rmst_lrt_diag = oof_g3_res["lrt_diag"]
            for arm_v in (0, 1):
                worst_leaf_g[f"arm{arm_v}"] = min(
                    worst_leaf_g[f"arm{arm_v}"], float(oof_g3_res["worst_g_by_arm"][f"arm{arm_v}"])
                )
                union_tail_by_row[arm_v] = np.maximum(
                    union_tail_by_row[arm_v], oof_g3_res["union_tail_by_row"][arm_v]
                )
                union_sources_by_arm[arm_v].extend(oof_g3_res["union_sources_by_arm"][arm_v])
            if oof_g3_res["failed"]:
                conditional_failed = True
                failed_leaf_info.extend(oof_g3_res["hits"])
            if n_q_sup > 0 and len(oof_g3_res["q_unsup_mask"]) == n_q_sup:
                q_followup_unsup_mask[:] = q_followup_unsup_mask | oof_g3_res["q_unsup_mask"]

        # Non-overlapping union bound check per arm: catches multiple smaller exhausted strata
        # whose combined target-population impact exceeds 1.5% H without double-counting!
        for arm_v in (0, 1):
            u_pop_imp = float(np.mean(union_tail_by_row[arm_v]))
            if union_sources_by_arm[arm_v] and u_pop_imp >= 0.015 * H:
                has_arm_fail = any(int(fl["arm"]) == arm_v for fl in failed_leaf_info)
                if not has_arm_fail:
                    conditional_failed = True
                    worst_u = max(union_sources_by_arm[arm_v], key=lambda d: float(d["unidentified_pop_rmst_impact"]))
                    worst_leaf_g[f"arm{arm_v}"] = min(worst_leaf_g[f"arm{arm_v}"], float(worst_u["g_km_h_minus_oof"]))
                    failed_leaf_info.append(
                        {
                            **worst_u,
                            "trigger": "union_target_population_impact",
                            "union_pop_unid_rmst_impact": u_pop_imp,
                            "n_union_strata": len(union_sources_by_arm[arm_v]),
                        }
                    )

    u_mask_non_fu = {0: union_tail_by_row[0] > 0.0, 1: union_tail_by_row[1] > 0.0}
    if followup_screen is not None:
        # Each passing group independently meets the existing population
        # materiality threshold. Combine overlapping widths once per row.
        if followup_screen.warning.shape != q_followup_unsup_mask.shape:
            raise ValueError("Follow-up query mask has the wrong shape")
        q_followup_unsup_mask |= followup_screen.warning
        for hit, group in followup_screen.hits:
            arm_v = hit["arm"]
            ak = f"arm{arm_v}"
            conditional_failed = True
            failed_leaf_info.append(hit)
            worst_leaf_g[ak] = min(worst_leaf_g[ak], hit["g_km_h_minus_oof"])
            union_tail_by_row[arm_v][group] = np.maximum(
                union_tail_by_row[arm_v][group], hit["unidentified_rmst_width"]
            )

    union_pop_impact_by_arm = {
        "arm0": float(np.mean(union_tail_by_row[0])),
        "arm1": float(np.mean(union_tail_by_row[1])),
    }
    n_q_fu_unsup = int(np.sum(q_followup_unsup_mask)) if n_q_sup > 0 else 0
    q_fu_unsup_share = float(np.mean(q_followup_unsup_mask)) if n_q_sup > 0 else 0.0
    support_failed = bool(marginal_failed or conditional_failed)
    reason = (
        "insufficient_followup_support"
        if marginal_failed
        else ("insufficient_conditional_followup_support" if conditional_failed else None)
    )
    for fl in failed_leaf_info:
        ak = f"arm{int(fl['arm'])}"
        supported_horizon_by_arm[ak] = min(supported_horizon_by_arm[ak], float(fl["t_cens_max_supported"]))
        if fl.get("trigger") == "union_target_population_impact":
            for us in union_sources_by_arm.get(int(fl["arm"]), ()):
                supported_horizon_by_arm[ak] = min(supported_horizon_by_arm[ak], float(us["t_cens_max_supported"]))
    out: dict[str, Any] = {
        "support_failed": support_failed,
        "marginal_failed": marginal_failed,
        "conditional_failed": conditional_failed,
        "abstention_reason": reason,
        "rmst_g_km_h_minus": marginal_g,
        "rmst_n_at_risk_h": marginal_n_risk,
        "worst_conditional_g_km_h_minus": worst_leaf_g,
        "max_supported_horizon_by_arm": supported_horizon_by_arm,
        "union_pop_unid_rmst_impact_by_arm": union_pop_impact_by_arm,
        "n_followup_unsupported_queries": n_q_fu_unsup,
        "followup_unsupported_query_share": q_fu_unsup_share,
        "followup_unsupported_query_mask": q_followup_unsup_mask.tolist() if n_q_sup > 0 else None,
        "failed_leaves": failed_leaf_info,
        "worst_observed_stratum": worst_observed_stratum,
        "rmst_support_lrt_diag": rmst_lrt_diag,
        "unassessed_small_cell_warning": bool(rmst_unassessed_small_cell_warning),
        "prespecified_rmst_strata": prespecified_rmst_strata_diag,
    }
    if followup_screen is not None:
        out["followup_support"] = followup_screen.diagnostics
    if not support_failed:
        return out

    # Track fold-honest per-arm unsupported context row masks for cross-fitted stratified bounds (HG9-2).
    # For followup_support hits, use strictly fold-local oof_masks (zero contact with validation labels).
    u_mask_0 = u_mask_non_fu[0].copy()
    u_mask_1 = u_mask_non_fu[1].copy()
    if followup_screen is not None:
        if 0 in followup_screen.oof_masks:
            u_mask_0 |= followup_screen.oof_masks[0]
        if 1 in followup_screen.oof_masks:
            u_mask_1 |= followup_screen.oof_masks[1]
    if supported_horizon_by_arm["arm0"] < H - 1e-12 and marginal_failed:
        ma0 = a_int == 0
        _, _, g0_m, km_f0 = _compute_sharp_rmst_bounds(t_clip[ma0], ev[ma0], horizon=H)
        has_c0 = bool(np.any((ev[ma0] == 0) & (t_clip[ma0] < 1.0 - 1e-12)))
        if km_f0 or (has_c0 and g0_m < g_min_threshold) or (has_c0 and 0 < marginal_n_risk["arm0"] < min_at_risk_h):
            u_mask_0 = np.ones(n, dtype=bool)
    if supported_horizon_by_arm["arm1"] < H - 1e-12 and marginal_failed:
        ma1 = a_int == 1
        _, _, g1_m, km_f1 = _compute_sharp_rmst_bounds(t_clip[ma1], ev[ma1], horizon=H)
        has_c1 = bool(np.any((ev[ma1] == 0) & (t_clip[ma1] < 1.0 - 1e-12)))
        if km_f1 or (has_c1 and g1_m < g_min_threshold) or (has_c1 and 0 < marginal_n_risk["arm1"] < min_at_risk_h):
            u_mask_1 = np.ones(n, dtype=bool)
    out["_unsupported_mask_arm0"] = u_mask_0
    out["_unsupported_mask_arm1"] = u_mask_1
    out["_non_fu_mask_arm0"] = u_mask_non_fu[0]
    out["_non_fu_mask_arm1"] = u_mask_non_fu[1]
    out["_fu_fold_partitions"] = (
        dict(followup_screen.fold_partitions) if followup_screen is not None else {}
    )

    # Empirical Manski completion bounds for the observed context cohort.
    # These are not confidence bounds for a superpopulation identified set.
    known_ev_or_h = (ev == 1) | (t_clip >= 1.0 - 1e-12)
    y_obs_lo = t_clip * H
    y_obs_hi = np.where(known_ev_or_h, t_clip * H, H)
    m0_lo = float(np.mean(np.where(a_int == 0, y_obs_lo, 0.0)))
    m0_hi = float(np.mean(np.where(a_int == 0, y_obs_hi, H)))
    m1_lo = float(np.mean(np.where(a_int == 1, y_obs_lo, 0.0)))
    m1_hi = float(np.mean(np.where(a_int == 1, y_obs_hi, H)))
    true_manski_ate = [float(m1_lo - m0_hi), float(m1_hi - m0_lo)]

    # V3.5 sensitivity cells use the original support design, with their
    # own limits on the numbers of categories, cells and variables.
    # Preserve V3.4's historical cells and the existing cardinality limits.
    exact_strata = _rmst_sensitivity_cells(
        Z_ctx if v35_enhanced else Z_norm_round, n, direct if v35_enhanced else None
    )

    # A detected score-defined group may rely on phrase factors absent from
    # the exact cells and need not capture every affected row. Retain only the
    # full-sample bounded-outcome range in that case.
    learned_group = followup_screen is not None and bool(followup_screen.hits)
    if exact_strata is None or learned_group:
        out["identification_bounds"] = {
            "method": "assumption_free_manski_rmst",
            "n_strata": 1,
            "certified_assumption_free": True,
            "standardized_bounds_withheld_reason": (
                "learned_followup_group_not_certified_exact" if learned_group else "no_exact_discrete_design_cells"
            ),
            "rmst0_bound": [m0_lo, m0_hi],
            "rmst1_bound": [m1_lo, m1_hi],
            "ate_bound_low": None,
            "ate_bound_high": None,
            "exact_cell_standardized_sensitivity_bound": None,
            "manski_rmst0_bound": [m0_lo, m0_hi],
            "manski_rmst1_bound": [m1_lo, m1_hi],
            "manski_ate_bound": true_manski_ate,
        }
        return out

    r0_km_lo = r0_km_hi = r1_km_lo = r1_km_hi = 0.0
    n_strata = 0
    for sid in np.unique(exact_strata):
        sm = exact_strata == sid
        w_s = float(np.sum(sm)) / float(n)
        n_strata += 1
        s_bounds_km: dict[int, tuple[float, float]] = {}
        for arm_v in (0, 1):
            sma = sm & (a_int == arm_v)
            n_sa = int(np.sum(sma))
            if n_sa < 4:
                s_bounds_km[arm_v] = (0.0, H)
            else:
                mk_lo, mk_hi = _compute_manski_rmst_bounds_stratum(t_clip[sma], ev[sma], horizon=H)
                km_lo, km_hi, g_sa, _ = _compute_sharp_rmst_bounds(t_clip[sma], ev[sma], horizon=H)
                has_cens_sa = bool(np.any((ev[sma] == 0) & (t_clip[sma] < 1.0 - 1e-12)))
                if has_cens_sa and g_sa < g_min_threshold and float(np.max(t_clip[sma])) >= 1.0 - 1e-12:
                    s_bounds_km[arm_v] = (mk_lo, mk_hi)
                else:
                    s_bounds_km[arm_v] = (km_lo, km_hi)
        r0_km_lo += w_s * s_bounds_km[0][0]
        r0_km_hi += w_s * s_bounds_km[0][1]
        r1_km_lo += w_s * s_bounds_km[1][0]
        r1_km_hi += w_s * s_bounds_km[1][1]

    std_ate_lo = float(r1_km_lo - r0_km_hi)
    std_ate_hi = float(r1_km_hi - r0_km_lo)
    out["identification_bounds"] = {
        "method": "exact_cell_standardized_rmst_sensitivity" if n_strata > 1 else "marginal_rmst_sensitivity",
        "n_strata": n_strata,
        "certified_assumption_free": False,
        "standardized_bounds_assumptions": (
            "exact_cell_exchangeability_and_independent_censoring_within_cell"
            if n_strata > 1
            else "marginal_exchangeability_and_independent_censoring"
        ),
        "standardized_bounds_withheld_reason": None,
        "rmst0_bound": [float(r0_km_lo), float(r0_km_hi)],
        "rmst1_bound": [float(r1_km_lo), float(r1_km_hi)],
        "ate_bound_low": std_ate_lo,
        "ate_bound_high": std_ate_hi,
        "exact_cell_standardized_sensitivity_bound": [std_ate_lo, std_ate_hi],
        "manski_rmst0_bound": [m0_lo, m0_hi],
        "manski_rmst1_bound": [m1_lo, m1_hi],
        "manski_ate_bound": true_manski_ate,
    }
    return out


def _smooth_time_basis_v33(u: np.ndarray) -> np.ndarray:
    """Centered 4-term smooth time basis [t, t^2, log1p(t), sqrt(t)] on [0, 1]."""
    t = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    b1 = t - 0.5
    b2 = b1 * b1 - 1.0 / 12.0
    b3 = np.log1p(t) - 0.3862943611198906  # mean of log1p(U) on [0,1]
    b4 = np.sqrt(t) - (2.0 / 3.0)
    return np.column_stack([b1, b2, b3, b4])


@dataclass(frozen=True)
class _ClippedBreslowCoefficients:
    """V3.5 Cox coefficients in the fit's clipped, standardized coordinates."""

    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    @staticmethod
    def transform(z: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
        clipped: np.ndarray = np.clip((z - center) / scale, -8.0, 8.0)
        return clipped

    def predict_linear(self, z: np.ndarray) -> np.ndarray:
        eta: np.ndarray = self.transform(z, self.center, self.scale) @ self.beta.T
        return eta


class _ExactTimeRMSTArmModel:
    """V3.3/V3.4 exact-event-time non-PH Breslow-cloglog survival model + continuous-time martingale AIPCW."""

    def __init__(
        self,
        *,
        eta_g: float = 0.03,
        max_times: int = 256,
        seed: int = 0,
        v34_exact_rmst: bool = False,
        fast_subfold: bool = False,
        v35_enhanced: bool = False,
        use_r9_nonlinear_screen: bool = False,
    ) -> None:
        self.eta_g = float(eta_g)
        self.max_times = max(32, int(max_times))
        self.seed = int(seed)
        self.v34_exact_rmst = bool(v34_exact_rmst)
        self.fast_subfold = bool(fast_subfold)
        self.v35_enhanced = bool(v35_enhanced)
        self.use_r9_nonlinear_screen = bool(use_r9_nonlinear_screen)
        self.jb_t: ExactJointBlockRidgeModel | None = None
        self.jb_ev: ExactJointBlockRidgeModel | None = None
        self.adapter = _CanonicalFeatureAdapter(
            max_cols=(32 if self.use_r9_nonlinear_screen else (24 if self.v34_exact_rmst else 14))
        )
        self.ce_z_proj: tuple[ExactJointBlockRidgeModel, ExactJointBlockRidgeModel, _CanonicalFeatureAdapter] | None = None
        self.ev_grid = np.zeros(0, dtype=np.float64)
        self.ce_grid = np.zeros(0, dtype=np.float64)
        self.ev_bundle: dict[str, Any] = {}
        self.ce_bundle: dict[str, Any] = {}

    @classmethod
    def _nelson_aalen_martingale_residuals(
        cls,
        t_norm: np.ndarray,
        ev: np.ndarray,
        *,
        is_censor: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact full-sample Nelson-Aalen martingale & time-weighted martingale residuals.

        Computed strictly on all ``n`` rows under the exact event-before-censoring tie order
        (zero uncensored-only collider subsetting and zero competing-risks subdistribution bias):
          - ``M_1[i] = dN_i - Lambda_0(t_i)`` (exact Cox PH score at beta = 0)
          - ``M_2[i] = int (u - t_bar) dM_i(u)`` (exact non-PH time-slope score at beta = 0)
        Both vectors satisfy ``sum(M) == 0`` identically and are strictly post-horizon invariant.
        """
        t_arr = np.asarray(t_norm, dtype=np.float64)
        ev_arr = np.asarray(ev, dtype=np.int8)
        n = len(t_arr)
        if n == 0:
            z0 = np.zeros(0, dtype=np.float64)
            return z0, z0
        is_hit = ((ev_arr == 0) if is_censor else (ev_arr == 1)) & (t_arr >= 0.0) & (t_arr < 1.0)
        uniq = np.unique(t_arr[is_hit])
        if uniq.size == 0:
            z0 = np.zeros(n, dtype=np.float64)
            return z0, z0
        risk_end, _, _, n_risk, d_sum = cls._event_counts_and_risk_compact(
            t_arr, ev_arr, uniq, is_censor=is_censor, include_zero=True
        )
        dL = d_sum / np.maximum(n_risk, 1.0)
        cum_L = np.concatenate([[0.0], np.cumsum(dL)])
        M_1 = is_hit.astype(np.float64) - cum_L[risk_end]
        tot_d = max(float(np.sum(d_sum)), 1.0)
        t_bar = float(np.sum(d_sum * uniq) / tot_d)
        dLw = dL * (uniq - t_bar)
        cum_Lw = np.concatenate([[0.0], np.cumsum(dLw)])
        M_2 = np.where(is_hit, t_arr - t_bar, 0.0) - cum_Lw[risk_end]
        return M_1, M_2

    @staticmethod
    def _fit_cox_inter_spec(
        Z_tr: np.ndarray,
        M_1_tr: np.ndarray,
        *,
        max_k: int = 6,
        use_r9_nonlinear_screen: bool = False,
    ) -> dict[str, Any] | None:
        """Build canonical permutation-/sign-flip-invariant top-k pairwise + quadratic Cox features."""
        n, d = Z_tr.shape
        if n < 32 or d < 2 or float(np.std(M_1_tr)) <= 1e-12:
            return None
        stds = np.std(Z_tr, axis=0)
        valid_cols = [j for j in range(d) if float(stds[j]) > 1e-8]
        if len(valid_cols) < 2:
            return None
        sc = _marginal_relevance_scores(Z_tr, M_1_tr)
        if use_r9_nonlinear_screen:
            sc = np.maximum(sc, np.maximum(_harmonic_1d_marginal_scores(Z_tr, M_1_tr), _quantile_bin_1d_marginal_scores(Z_tr, M_1_tr)))
            sc = _interaction_augmented_scores(Z_tr, sc, M_1_tr - float(np.mean(M_1_tr)), include_3way=False, use_wide_2way=True)
        keys = _canonical_col_keys(Z_tr, sign_canonicalize=True)
        ord_c = sorted(valid_cols, key=lambda j: (-round(float(sc[j]), 7), keys[j]))
        sel = np.asarray(ord_c[: min(int(max_k), len(ord_c))], dtype=np.int64)
        _, flips = _binary_col_mask(Z_tr[:, sel])
        Z_sel = Z_tr[:, sel] * flips[None, :]
        mu = np.mean(Z_sel, axis=0)
        sd = np.maximum(np.std(Z_sel - mu[None, :], axis=0), 1e-8)
        return {"cols": sel, "flips": flips, "mu": mu, "sd": sd}

    @staticmethod
    def _apply_cox_inter_spec(Z: np.ndarray, spec: Mapping[str, Any] | None) -> np.ndarray:
        if spec is None or Z.shape[0] == 0:
            return Z
        sel: np.ndarray = spec["cols"]
        flips: np.ndarray = spec["flips"]
        mu: np.ndarray = spec["mu"]
        sd: np.ndarray = spec["sd"]
        Zs = np.clip(((Z[:, sel] * flips[None, :]) - mu[None, :]) / sd[None, :], -6.0, 6.0)
        k = Zs.shape[1]
        parts: list[np.ndarray] = [Z]
        for i in range(k):
            for j in range(i + 1, k):
                parts.append(np.clip(Zs[:, i] * Zs[:, j], -8.0, 8.0)[:, None])
        for i in range(k):
            parts.append(np.clip(Zs[:, i] * Zs[:, i] - 1.0, -8.0, 8.0)[:, None])
        return np.hstack(parts)

    def _fit_z(
        self, bf: _BlockBundle, t_norm: np.ndarray, ev: np.ndarray, *, is_censor: bool = False
    ) -> tuple[ExactJointBlockRidgeModel, ExactJointBlockRidgeModel, _CanonicalFeatureAdapter]:
        ys = np.minimum(t_norm, 1.0)
        Xc = bf.compact_matrix()
        if not self.v34_exact_rmst:
            jb_t = _fit_joint_block_ridge(bf, ys, allow_null_primary=True)
            jb_ev = _fit_joint_block_ridge(bf, ev.astype(np.float64), allow_null_primary=True)
            ad = _CanonicalFeatureAdapter(max_cols=14)
            ad.fit_transform(
                Xc,
                scores=np.maximum(
                    _marginal_relevance_scores(Xc, ys),
                    _marginal_relevance_scores(Xc, ev.astype(np.float64)),
                ),
            )
            return jb_t, jb_ev, ad

        # V3.4+: Full-sample Nelson-Aalen martingale residual projections & interaction-augmented
        # screening (eliminates uncensored-only collider bias & competing-risks subdistribution bias
        # under covariate-dependent informative censoring while preserving post-horizon invariance).
        M_1, M_2 = self._nelson_aalen_martingale_residuals(t_norm, ev, is_censor=is_censor)
        if float(np.std(M_1)) > 1e-12:
            jb_1 = _fit_joint_block_ridge(bf, M_1, allow_null_primary=True, compute_loo_pred=True)
            if float(np.std(M_2)) > 1e-12:
                jb_2 = _fit_joint_block_ridge(bf, M_2, allow_null_primary=True, compute_loo_pred=True)
            else:
                jb_2 = _fit_joint_block_ridge(bf, ys, allow_null_primary=True, compute_loo_pred=True)
            sc_m = np.maximum(
                _marginal_relevance_scores(Xc, M_1),
                _marginal_relevance_scores(Xc, M_2) if float(np.std(M_2)) > 1e-12 else np.zeros(Xc.shape[1]),
            )
            if self.use_r9_nonlinear_screen:
                sc_m = np.maximum(
                    sc_m,
                    np.maximum(_harmonic_1d_marginal_scores(Xc, M_1), _quantile_bin_1d_marginal_scores(Xc, M_1)),
                )
            sc = _interaction_augmented_scores(
                Xc, sc_m, M_1, max_scan_2=32, include_3way=False, use_wide_2way=self.use_r9_nonlinear_screen
            )
        else:
            jb_1 = _fit_joint_block_ridge(bf, ys, allow_null_primary=True, compute_loo_pred=True)
            jb_2 = _fit_joint_block_ridge(bf, ev.astype(np.float64), allow_null_primary=True, compute_loo_pred=True)
            sc = np.maximum(
                _marginal_relevance_scores(Xc, ys),
                _marginal_relevance_scores(Xc, ev.astype(np.float64)),
            )

        max_c = 32 if self.use_r9_nonlinear_screen else 24
        ad = _CanonicalFeatureAdapter(max_cols=max_c)
        if Xc.shape[1] > max_c:
            sel = _modality_balanced_screen_cols(bf, Xc, sc, mult=1.5, min_k=4, max_k=max_c)
            sc_use = np.full(Xc.shape[1], -1.0, dtype=np.float64)
            sc_use[sel] = sc[sel] + 1e3
            ad.fit_transform(Xc, scores=sc_use)
        else:
            ad.fit_transform(Xc, scores=sc)
        return jb_1, jb_2, ad

    @staticmethod
    def _apply_z(
        bf: _BlockBundle,
        jb_t: ExactJointBlockRidgeModel,
        jb_ev: ExactJointBlockRidgeModel,
        ad: _CanonicalFeatureAdapter,
        *,
        is_train: bool = False,
    ) -> np.ndarray:
        Zc = ad.transform(bf.compact_matrix())
        if is_train and jb_t.train_loo_pred is not None and len(jb_t.train_loo_pred) == bf.n_rows:
            s_t = jb_t.train_loo_pred[:, None]
        else:
            s_t = jb_t.predict(bf)[:, None]
        if is_train and jb_ev.train_loo_pred is not None and len(jb_ev.train_loo_pred) == bf.n_rows:
            s_e = jb_ev.train_loo_pred[:, None]
        else:
            s_e = jb_ev.predict(bf)[:, None]
        return np.hstack([s_t, s_e, Zc]) if Zc.shape[1] else np.hstack([s_t, s_e])

    def _extract_exact_grid(self, t_a: np.ndarray, ev_a: np.ndarray, *, is_censor: bool) -> np.ndarray:
        t_lo = (t_a >= 0.0) if self.v34_exact_rmst else (t_a > 0.0)
        mask = ((ev_a == 0) if is_censor else (ev_a == 1)) & t_lo & (t_a < 1.0)
        uniq = np.unique(t_a[mask])
        if uniq.size <= self.max_times:
            return uniq
        idx = np.unique(np.linspace(0, uniq.size - 1, self.max_times, dtype=np.int64))
        return uniq[idx]

    @staticmethod
    def _event_counts_and_risk_compact(
        t_a: np.ndarray,
        ev_a: np.ndarray,
        grid: np.ndarray,
        *,
        is_censor: bool,
        include_zero: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """O(n + K) compact representation of at-risk prefixes and event positions (exact match to dense)."""
        n = len(t_a)
        K = len(grid)
        if K == 0 or n == 0:
            z_i = np.zeros(0, dtype=np.int64)
            z_f = np.zeros(K, dtype=np.float64)
            return np.zeros(n, dtype=np.int64), z_i, z_i, np.ones(K, dtype=np.float64), z_f
        t_lo = (t_a >= 0.0) if include_zero else (t_a > 0.0)
        is_hit = ((ev_a == 0) if is_censor else (ev_a == 1)) & t_lo & (t_a < 1.0)
        hit_rows = np.where(is_hit)[0].astype(np.int64)
        hit_pos = (
            np.clip(np.searchsorted(grid, t_a[hit_rows], side="left"), 0, K - 1).astype(np.int64)
            if hit_rows.size > 0
            else np.zeros(0, dtype=np.int64)
        )
        if is_censor:
            risk_end = np.where(
                ev_a == 0,
                np.searchsorted(grid, t_a + 1e-15, side="right"),
                np.searchsorted(grid, t_a, side="left"),
            ).astype(np.int64)
        else:
            risk_end = np.searchsorted(grid, t_a, side="right").astype(np.int64)
        if hit_rows.size > 0:
            risk_end[hit_rows] = np.maximum(risk_end[hit_rows], hit_pos + 1)
        risk_end = np.clip(risk_end, 0, K)
        # Exact at-risk counts per grid point in O(n + K) without allocating (n, K)
        rc = np.bincount(risk_end, minlength=K + 1)
        n_risk = np.maximum(np.cumsum(rc[::-1])[::-1][1:].astype(np.float64), 1.0)
        d_sum = (
            np.bincount(hit_pos, minlength=K).astype(np.float64)
            if hit_rows.size > 0
            else np.zeros(K, dtype=np.float64)
        )
        return risk_end, hit_rows, hit_pos, n_risk, d_sum

    @staticmethod
    def _fit_breslow_beta_compact(
        Z: np.ndarray,
        risk_end: np.ndarray,
        hit_rows: np.ndarray,
        hit_pos: np.ndarray,
        n_risk: np.ndarray,
        d_sum: np.ndarray,
        phi_t: np.ndarray | None,
        lam: float,
        *,
        max_chunk_elems: int = 524_288,
        preserve_clipping: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | _ClippedBreslowCoefficients]:
        """Breslow L2 PH/non-PH fit, optionally retaining the training feature transform."""
        n, d = Z.shape
        K = len(d_sum)
        r_basis = 1 if phi_t is None else (1 + phi_t.shape[1])
        Phi_full = np.ones((K, 1), dtype=np.float64) if phi_t is None else np.column_stack([np.ones(K), phi_t])
        z_mu = np.mean(Z, axis=0, keepdims=True)
        z_sd = np.maximum(np.std(Z - z_mu, axis=0, keepdims=True), 1e-8)
        Zs = _ClippedBreslowCoefficients.transform(Z, z_mu, z_sd)

        if d == 0 or float(np.sum(d_sum)) < 3.0 or K == 0:
            lam0 = np.clip(-np.log(np.clip(1.0 - d_sum / np.maximum(n_risk, 1.0), 1e-6, 1.0)), 0.0, 12.0)
            return lam0, np.zeros((d + 1, r_basis), dtype=np.float64)

        pen_vec = np.ones((r_basis, d), dtype=np.float64) * float(lam)
        if r_basis > 1:
            pen_vec[1:, :] *= 2.0
        pen_flat = pen_vec.ravel()
        chunk_k = max(32, min(K, int(max_chunk_elems) // max(n, 1)))
        Phi_hits = Phi_full[hit_pos] if hit_rows.size > 0 else np.zeros((0, r_basis), dtype=np.float64)

        def _obj_grad(b_flat: np.ndarray) -> tuple[float, np.ndarray]:
            B = b_flat.reshape(r_basis, d)
            eta_r = Zs @ B.T  # (n, r_basis)
            nll = 0.5 * float(np.sum(pen_flat * b_flat * b_flat))
            g_eta_phi = np.zeros((n, r_basis), dtype=np.float64)
            if hit_rows.size > 0:
                eta_h = np.clip(np.sum(eta_r[hit_rows] * Phi_hits, axis=1), -8.0, 8.0)
                nll -= float(np.sum(eta_h))
                np.add.at(g_eta_phi, hit_rows, -Phi_hits)
            for j0 in range(0, K, chunk_k):
                j1 = min(K, j0 + chunk_k)
                cols = np.arange(j0, j1, dtype=np.int64)
                at_c = (risk_end[:, None] > cols[None, :]).astype(np.float64)
                Phi_c = Phi_full[j0:j1]
                eta_c = np.clip(eta_r @ Phi_c.T, -8.0, 8.0)
                exp_c = np.exp(eta_c) * at_c
                denom_c = np.maximum(np.sum(exp_c, axis=0), 1e-12)
                ds_c = d_sum[j0:j1]
                nll += float(np.sum(ds_c * np.log(denom_c)))
                g_eta_phi += (exp_c * (ds_c / denom_c)[None, :]) @ Phi_c
            g_B = g_eta_phi.T @ Zs + pen_vec * B
            return nll, g_B.ravel()

        res = minimize(
            _obj_grad,
            np.zeros(r_basis * d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 40, "ftol": 1e-7},
        )
        B_hat = res.x.reshape(r_basis, d) if (np.all(np.isfinite(res.x))) else np.zeros((r_basis, d), dtype=np.float64)
        eta_rf = Zs @ B_hat.T
        lam0 = np.zeros(K, dtype=np.float64)
        for j0 in range(0, K, chunk_k):
            j1 = min(K, j0 + chunk_k)
            cols = np.arange(j0, j1, dtype=np.int64)
            at_c = (risk_end[:, None] > cols[None, :]).astype(np.float64)
            eta_c = np.clip(eta_rf @ Phi_full[j0:j1].T, -8.0, 8.0)
            denom_c = np.maximum(np.sum(np.exp(eta_c) * at_c, axis=0), 1e-12)
            lam0[j0:j1] = np.clip(d_sum[j0:j1] / denom_c, 0.0, 12.0)
        if preserve_clipping:
            # Transform every prediction with the training center and scale.
            # A raw affine coefficient matrix alone cannot represent clipping.
            return lam0, _ClippedBreslowCoefficients(z_mu, z_sd, B_hat)
        B_raw = B_hat / z_sd
        bias_raw = -(z_mu @ B_raw.T).ravel()
        return lam0, np.vstack([bias_raw[None, :], B_raw.T])

    @staticmethod
    def _compute_ipcw_brier_targets(
        t_va: np.ndarray,
        e_va: np.ndarray,
        comp_grid: np.ndarray,
        G_comp: np.ndarray,
        tau_eval: np.ndarray,
        *,
        is_censor: bool,
        eta_g: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact event-first IPCW Brier targets (Y, W) at checkpoints ``tau_eval``."""
        n_va = len(t_va)
        m_tau = len(tau_eval)
        brier_y = np.zeros((n_va, m_tau), dtype=np.float64)
        brier_w = np.zeros((n_va, m_tau), dtype=np.float64)
        for m_idx, tau in enumerate(tau_eval):
            if not is_censor:
                # Event survival S(tau) under event-first ties:
                # - failed by tau: (ev == 1 and t <= tau) -> Y=0, weighted by 1/G(t-)
                # - survived event step at tau: (t > tau) OR (t == tau and ev == 0) -> Y=1,
                #   weighted by 1/G(tau-) (since event precedes censoring at t == tau!)
                hit_ev = (e_va == 1) & (t_va <= tau + 1e-15)
                surv_tau = (t_va > tau + 1e-15) | ((np.abs(t_va - tau) <= 1e-15) & (e_va == 0))
                known = hit_ev | surv_tau
                y_m = surv_tau.astype(np.float64)
                t_w = np.where(hit_ev, t_va, tau)
                g_idx = (
                    np.searchsorted(comp_grid, t_w, side="left")
                    if len(comp_grid) > 0
                    else np.zeros(n_va, dtype=np.int64)
                )
            else:
                # Censoring survival G(tau) under event-first ties:
                # - censored by tau: (ev == 0 and t <= tau) -> Y=0, weighted by 1/S(t)
                # - known uncensored past tau: (t > tau) -> Y=1, weighted by 1/S(tau)
                # - event at t == tau precedes censoring decision -> EXCLUDED!
                hit_ce = (e_va == 0) & (t_va <= tau + 1e-15)
                surv_tau = t_va > tau + 1e-15
                known = hit_ce | surv_tau
                y_m = surv_tau.astype(np.float64)
                t_w = np.where(hit_ce, t_va, tau)
                g_idx = (
                    np.searchsorted(comp_grid, t_w, side="right")
                    if len(comp_grid) > 0
                    else np.zeros(n_va, dtype=np.int64)
                )
            brier_y[:, m_idx] = y_m
            brier_w[:, m_idx] = np.where(known, 1.0 / np.maximum(G_comp[g_idx], eta_g), 0.0)
        return brier_y, brier_w

    @staticmethod
    def _event_counts_and_risk(
        t_a: np.ndarray,
        ev_a: np.ndarray,
        grid: np.ndarray,
        *,
        is_censor: bool,
        include_zero: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact at-risk (n, K) and event-indicator (n, K) matrices under event-before-censoring tie rule."""
        n = len(t_a)
        K = len(grid)
        if K == 0 or n == 0:
            return np.zeros((n, K), dtype=bool), np.zeros((n, K), dtype=np.float64)
        t_lo = (t_a >= 0.0) if include_zero else (t_a > 0.0)
        is_hit = ((ev_a == 0) if is_censor else (ev_a == 1)) & t_lo & (t_a < 1.0)
        # Map each event to its exact grid point (exact match when grid holds all distinct times)
        pos = np.clip(np.searchsorted(grid, t_a, side="left"), 0, K - 1)
        if is_censor:
            at_risk = (t_a[:, None] > grid[None, :]) | (
                (np.abs(t_a[:, None] - grid[None, :]) <= 1e-15) & (ev_a[:, None] == 0)
            )
            # If downsampled, ensure censored observations with t_a <= grid[pos] are at risk at pos
            hit_rows = np.where(is_hit)[0]
            if hit_rows.size > 0:
                at_risk[hit_rows, pos[hit_rows]] = True
        else:
            at_risk = t_a[:, None] >= grid[None, :]
            hit_rows = np.where(is_hit)[0]
            if hit_rows.size > 0:
                at_risk[hit_rows, pos[hit_rows]] = True
        d_mat = np.zeros((n, K), dtype=np.float64)
        hit_rows = np.where(is_hit)[0]
        if hit_rows.size > 0:
            d_mat[hit_rows, pos[hit_rows]] = 1.0
        return at_risk, d_mat

    @staticmethod
    def _fit_breslow_beta(
        Z: np.ndarray,
        at_risk: np.ndarray,
        d_mat: np.ndarray,
        phi_t: np.ndarray | None,
        lam: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit exact Breslow partial-likelihood L2 PH / non-PH hazard (lambda0, beta)."""
        n, d = Z.shape
        K = at_risk.shape[1]
        d_sum = np.sum(d_mat, axis=0)  # (K,)
        n_risk = np.maximum(np.sum(at_risk, axis=0).astype(np.float64), 1.0)
        r_basis = 1 if phi_t is None else (1 + phi_t.shape[1])
        Phi_full = np.ones((K, 1), dtype=np.float64) if phi_t is None else np.column_stack([np.ones(K), phi_t])
        z_mu = np.mean(Z, axis=0, keepdims=True)
        z_sd = np.maximum(np.std(Z - z_mu, axis=0, keepdims=True), 1e-8)
        Zs = np.clip((Z - z_mu) / z_sd, -8.0, 8.0)

        if d == 0 or float(np.sum(d_sum)) < 3.0:
            lam0 = np.clip(-np.log(np.clip(1.0 - d_sum / n_risk, 1e-6, 1.0)), 0.0, 12.0)
            return lam0, np.zeros((d + 1, r_basis), dtype=np.float64)

        at_f = at_risk.astype(np.float64)
        # Scale penalty on time-interaction coefficients slightly higher for stability
        pen_vec = np.ones((r_basis, d), dtype=np.float64) * float(lam)
        if r_basis > 1:
            pen_vec[1:, :] *= 2.0
        pen_flat = pen_vec.ravel()

        def _obj_grad(b_flat: np.ndarray) -> tuple[float, np.ndarray]:
            B = b_flat.reshape(r_basis, d)
            # eta_r: (n, r_basis) -> eta: (n, K)
            eta_r = Zs @ B.T
            eta = np.clip(eta_r @ Phi_full.T, -8.0, 8.0)
            exp_e = np.exp(eta) * at_f
            denom = np.maximum(np.sum(exp_e, axis=0), 1e-12)  # (K,)
            # Negative Breslow partial log-likelihood + L2 penalty
            nll = -float(np.sum(d_mat * eta) - np.sum(d_sum * np.log(denom))) + 0.5 * float(np.sum(pen_flat * b_flat * b_flat))
            # Exact gradient d(nll)/d(eta) = (d_sum / denom) * exp_e - d_mat
            g_eta = exp_e * (d_sum / denom)[None, :] - d_mat  # (n, K)
            # d(nll)/d(eta_r) = g_eta @ Phi_full -> (n, r_basis); d(nll)/d(B) = (g_eta @ Phi_full).T @ Zs
            g_B = (g_eta @ Phi_full).T @ Zs + pen_vec * B
            return nll, g_B.ravel()

        res = minimize(
            _obj_grad,
            np.zeros(r_basis * d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 40, "ftol": 1e-7},
        )
        B_hat = res.x.reshape(r_basis, d) if (np.all(np.isfinite(res.x))) else np.zeros((r_basis, d), dtype=np.float64)
        eta_f = np.clip((Zs @ B_hat.T) @ Phi_full.T, -8.0, 8.0)
        denom_f = np.maximum(np.sum(np.exp(eta_f) * at_f, axis=0), 1e-12)
        lam0 = np.clip(d_sum / denom_f, 0.0, 12.0)
        # Convert B_hat back to raw Z coordinates for fast prediction: Zs @ B^T = (Z - z_mu) @ (B / z_sd)^T
        B_raw = B_hat / z_sd
        bias_raw = -(z_mu @ B_raw.T).ravel()  # (r_basis,)
        return lam0, np.vstack([bias_raw[None, :], B_raw.T])  # (d + 1, r_basis)

    @staticmethod
    def _pred_breslow_h(
        Z: np.ndarray,
        grid: np.ndarray,
        lam0: np.ndarray,
        coef: np.ndarray | _ClippedBreslowCoefficients,
        use_time_basis: bool,
    ) -> np.ndarray:
        n = Z.shape[0]
        K = len(grid)
        if K == 0:
            return np.zeros((n, 0), dtype=np.float64)
        Phi = np.column_stack([np.ones(K), _smooth_time_basis_v33(grid)]) if use_time_basis else np.ones((K, 1))
        if isinstance(coef, _ClippedBreslowCoefficients):
            eta_r = coef.predict_linear(Z)
        else:
            eta_r = coef[0:1, :] + Z @ coef[1:, :]  # (n, r_basis)
        eta = np.clip(eta_r @ Phi.T, -8.0, 8.0)
        h = 1.0 - np.exp(-lam0[None, :] * np.exp(eta))
        return np.clip(h, 0.0, 1.0 - 1e-6)

    @staticmethod
    def _surv_neg_loglik(h_pred: np.ndarray, at_risk: np.ndarray, d_mat: np.ndarray) -> float:
        if h_pred.shape[1] == 0 or not np.any(at_risk):
            return 0.0
        hc = np.clip(h_pred, 1e-6, 1.0 - 1e-6)
        ll = d_mat * np.log(hc) + (at_risk.astype(np.float64) - d_mat) * np.log1p(-hc)
        return -float(np.sum(ll)) / max(float(np.sum(at_risk)), 1.0)

    @staticmethod
    def _eval_surv_curve_at_checkpoints(
        h_pred: np.ndarray, grid: np.ndarray, checkpoints: np.ndarray
    ) -> np.ndarray:
        """Evaluate step-function survival curve S(tau | x) at arbitrary continuous checkpoints."""
        n = h_pred.shape[0]
        M = len(checkpoints)
        if len(grid) == 0 or M == 0:
            return np.ones((n, M), dtype=np.float64)
        S_all = np.ones((n, len(grid) + 1), dtype=np.float64)
        S_all[:, 1:] = np.cumprod(1.0 - np.clip(h_pred, 0.0, 1.0 - 1e-6), axis=1)
        idx = np.searchsorted(grid, checkpoints, side="right")
        return S_all[:, idx]

    @classmethod
    def _eval_breslow_at_checkpoints_chunked(
        cls,
        Z: np.ndarray,
        grid: np.ndarray,
        lam0: np.ndarray,
        coef: np.ndarray | _ClippedBreslowCoefficients,
        use_time_basis: bool,
        checkpoints: np.ndarray,
        *,
        max_chunk_elems: int = 1_000_000,
    ) -> np.ndarray:
        """Evaluate survival curve S(tau | x) at checkpoints using row-chunked hazard evaluation."""
        n = Z.shape[0]
        K = len(grid)
        M = len(checkpoints)
        if K == 0 or M == 0 or n == 0:
            return np.ones((n, M), dtype=np.float64)
        if n * K <= max_chunk_elems:
            hp = cls._pred_breslow_h(Z, grid, lam0, coef, use_time_basis)
            return cls._eval_surv_curve_at_checkpoints(hp, grid, checkpoints)
        out = np.ones((n, M), dtype=np.float64)
        row_bs = max(16, int(max_chunk_elems) // max(K, 1))
        for i0 in range(0, n, row_bs):
            i1 = min(n, i0 + row_bs)
            hp = cls._pred_breslow_h(Z[i0:i1], grid, lam0, coef, use_time_basis)
            out[i0:i1] = cls._eval_surv_curve_at_checkpoints(hp, grid, checkpoints)
        return out

    @staticmethod
    def _build_interval_eval_edges(
        t_vec: np.ndarray,
        ev_vec: np.ndarray,
        *,
        is_censor: bool,
    ) -> np.ndarray:
        """Unified quantile interval partition shared identically by CV scoring and final Poisson refit."""
        is_hit = (
            ((ev_vec == 0) & (t_vec >= 0.0) & (t_vec < 1.0 - 1e-12))
            if is_censor
            else ((ev_vec == 1) & (t_vec >= 0.0) & (t_vec < 1.0 - 1e-12))
        )
        n_hit = int(np.sum(is_hit))
        b_cnt = min(16, max(4, n_hit // 6))
        if n_hit >= 4:
            q_ev = np.quantile(t_vec[is_hit], np.linspace(0.0, 1.0, b_cnt + 1)[1:-1])
            raw_be = np.unique(np.concatenate([[0.0], np.clip(q_ev, 1e-4, 1.0 - 1e-4), [1.0]]))
        else:
            raw_be = np.linspace(0.0, 1.0, 5, dtype=np.float64)
        be_list = [0.0]
        for bv in raw_be[1:-1]:
            if float(bv) - be_list[-1] >= 1e-4 and 1.0 - float(bv) >= 1e-4:
                be_list.append(float(bv))
        be_list.append(1.0)
        return np.asarray(be_list, dtype=np.float64)

    @staticmethod
    def _fit_lgb_discrete_hazard(
        Z: np.ndarray,
        t_a: np.ndarray,
        ev_a: np.ndarray,
        *,
        is_censor: bool,
        seed: int,
        edges_override: np.ndarray | None = None,
        use_r9_nonlinear_screen: bool = False,
    ) -> dict[str, Any] | None:
        """Exact Holford (1980) / Laird-Olivier (1981) piecewise-exponential Poisson-offset LGB hazard.

        Fits ``LGBMRegressor(objective="poisson", boost_from_average=False)`` with
        ``y_{ib} = hit_{ib} in {0, 1}`` and exact exposure offset
        ``init_score_{ib} = log(exposure_{ib}) + log(base_rate)`` where
        ``exposure_{ib} = max(min(t_i, hi_b) - lo_b, 1e-6)`` for EVERY at-risk observation in bin ``b``
        (including partial competing-risk rows AND administrative horizon completions ``t >= 1.0``).
        Events at exact horizon ``t >= 1.0 - 1e-12`` are administratively complete (``ev=0``) for RMST(H).
        The Poisson log-likelihood equals the exact continuous-time piecewise-exponential survival
        log-likelihood up to an additive constant, matching ``_eval_interval_density_likelihood``.
        """
        n, d = Z.shape
        if n < 32 or d == 0:
            return None
        is_hit = ((ev_a == 0) if is_censor else (ev_a == 1)) & (t_a >= 0.0) & (t_a < 1.0 - 1e-12)
        n_hits = int(np.sum(is_hit))
        if n_hits < 16:
            return None
        if edges_override is not None and len(edges_override) >= 3:
            edges = np.asarray(edges_override, dtype=np.float64)
        else:
            edges = _ExactTimeRMSTArmModel._build_interval_eval_edges(t_a, ev_a, is_censor=is_censor)
        B = len(edges) - 1
        if B < 2:
            return None

        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        exp_parts: list[np.ndarray] = []
        for b in range(B):
            lo, hi = float(edges[b]), float(edges[b + 1])
            dt = max(hi - lo, 1e-6)
            at_b = (t_a >= 0.0) if b == 0 else (t_a > lo + 1e-15)
            is_h_comp = (hi >= 1.0 - 1e-12) & (t_a >= 1.0 - 1e-12)
            if not is_censor:
                hit_b = at_b & (ev_a == 1) & (t_a < 1.0 - 1e-12) & (t_a <= hi + 1e-15)
                surv_b = at_b & ((t_a > hi + 1e-15) | is_h_comp | ((np.abs(t_a - hi) <= 1e-15) & (ev_a == 0)))
                part_b = at_b & (ev_a == 0) & (t_a < hi - 1e-15)
            else:
                hit_b = at_b & (ev_a == 0) & (t_a < 1.0 - 1e-12) & (t_a <= hi + 1e-15)
                surv_b = at_b & ((t_a > hi + 1e-15) | is_h_comp)
                part_b = at_b & (ev_a == 1) & (t_a < 1.0 - 1e-12) & (t_a <= hi + 1e-15)
            m_b = hit_b | surv_b | part_b
            if not np.any(m_b):
                continue
            idx_b = np.where(m_b)[0]
            tb_feats = np.column_stack(
                [
                    np.full(len(idx_b), 0.5 * (lo + hi), dtype=np.float64),
                    np.full(len(idx_b), math.log(dt), dtype=np.float64),
                ]
            )
            X_parts.append(np.hstack([Z[idx_b], tb_feats]))
            y_parts.append(hit_b[idx_b].astype(np.float64))
            exp_b = np.maximum(np.minimum(t_a[idx_b], hi) - lo, 1e-6)
            exp_parts.append(exp_b)

        if not X_parts:
            return None
        X_pp = np.vstack(X_parts)
        y_pp = np.concatenate(y_parts)
        exp_pp = np.concatenate(exp_parts)
        n_pos = int(np.sum(y_pp > 0.5))
        if n_pos < 8 or (len(y_pp) - n_pos) < 8:
            return None

        tot_exp = max(float(np.sum(exp_pp)), 1e-6)
        base_rate = float(np.clip(float(np.sum(y_pp)) / tot_exp, 1e-4, 50.0))
        # Constant baseline hazard offset avoids marginal frailty bias under strong covariate
        # heterogeneity + informative censoring; conditional time variation is learned via t_mid.
        init_score_pp = np.log(np.maximum(exp_pp, 1e-6)) + math.log(base_rate)

        # Scale Poisson regularization to event-count Hessian scale (total Hessian == n_pos).
        mc = max(10, int(round(6.0 + 0.50 * math.sqrt(float(len(y_pp))))))
        reg_lam = 3.0 + 6.0 / math.sqrt(max(float(n_pos) / 40.0, 0.25))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = lgb.LGBMRegressor(
                objective="poisson",
                n_estimators=(90 if use_r9_nonlinear_screen else 70),
                max_depth=(5 if use_r9_nonlinear_screen else 4),
                num_leaves=(15 if use_r9_nonlinear_screen else 11),
                learning_rate=0.05,
                min_child_samples=mc,
                min_child_weight=2.0,
                reg_lambda=reg_lam,
                reg_alpha=0.20,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                boost_from_average=False,
                deterministic=True,
                force_col_wise=True,
                n_jobs=1,
                random_state=int(seed),
                verbose=-1,
            )
            clf.fit(X_pp, y_pp, init_score=init_score_pp)
        return {"edges": edges, "clf": clf, "base_rate": base_rate, "is_poisson": True}

    @staticmethod
    def _eval_lgb_surv_at_times(
        Z: np.ndarray,
        lgb_bundle: dict[str, Any],
        eval_times: np.ndarray,
        *,
        rowwise: bool = False,
    ) -> np.ndarray:
        """Evaluate piecewise-exponential Poisson-offset LightGBM survival curve S(t | x)."""
        n = Z.shape[0]
        edges: np.ndarray = lgb_bundle["edges"]
        clf = lgb_bundle["clf"]
        B = len(edges) - 1
        if n == 0 or B <= 0:
            return np.ones(n, dtype=np.float64) if rowwise else np.ones((n, len(eval_times)), dtype=np.float64)

        widths_all = np.maximum(np.diff(edges), 1e-6)
        mids = 0.5 * (edges[:-1] + edges[1:])
        log_dts = np.log(widths_all)
        Z_rep = np.repeat(Z, B, axis=0)
        tb_rep = np.tile(np.column_stack([mids, log_dts]), (n, 1))
        X_eval = np.hstack([Z_rep, tb_rep])
        t_c = np.clip(np.asarray(eval_times, dtype=np.float64), 0.0, 1.0)
        b_idx = np.clip(np.searchsorted(edges, t_c, side="right") - 1, 0, B - 1)

        if lgb_bundle.get("is_poisson", False):
            bin_rates = lgb_bundle.get("bin_rates")
            if bin_rates is None:
                bin_rates = np.full(B, float(lgb_bundle["base_rate"]), dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mult_b = np.asarray(clf.predict(X_eval), dtype=np.float64).reshape(n, B)
            rate_b = np.clip(mult_b * np.asarray(bin_rates, dtype=np.float64)[None, :], 1e-8, 100.0)
            cum_H_edges = np.zeros((n, B + 1), dtype=np.float64)
            cum_H_edges[:, 1:] = np.cumsum(rate_b * widths_all[None, :], axis=1)
            dt_in = np.clip(t_c - edges[b_idx], 0.0, widths_all[b_idx])
            if rowwise:
                rows = np.arange(n, dtype=np.int64)
                cum_h = cum_H_edges[rows, b_idx] + rate_b[rows, b_idx] * dt_in
                return np.clip(np.exp(-cum_h), 1e-8, 1.0)
            cum_h = cum_H_edges[:, b_idx] + rate_b[:, b_idx] * dt_in[None, :]
            return np.clip(np.exp(-cum_h), 1e-8, 1.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h_flat = np.clip(clf.predict_proba(X_eval)[:, 1], 1e-6, 1.0 - 1e-6)
        h_b = h_flat.reshape(n, B)
        log1m = np.log1p(-h_b)
        log_S_edges = np.zeros((n, B + 1), dtype=np.float64)
        log_S_edges[:, 1:] = np.cumsum(log1m, axis=1)
        frac = np.clip((t_c - edges[b_idx]) / widths_all[b_idx], 0.0, 1.0)
        if rowwise:
            rows = np.arange(n, dtype=np.int64)
            log_s = log_S_edges[rows, b_idx] + frac * log1m[rows, b_idx]
            return np.clip(np.exp(log_s), 1e-8, 1.0)
        log_s = log_S_edges[:, b_idx] + frac[None, :] * log1m[:, b_idx]
        return np.clip(np.exp(log_s), 1e-8, 1.0)

    @staticmethod
    def _eval_lgb_surv_and_tail_int(
        Z: np.ndarray,
        lgb_bundle: dict[str, Any],
        eval_times: np.ndarray,
        *,
        rowwise: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact analytical RMST, S(u|x), and tail integral int_u^1 S(v|x) dv for piecewise-exponential LGB.

        On every interval [e_b, e_{b+1}] with constant hazard rate r_b > 0, integrates S(v) = S(a) exp(-r_b (v - a))
        analytically via S(a) * dt * (-expm1(-r_b * dt)) / (r_b * dt) (Taylor 1 - x/2 + x^2/6 near 0),
        guaranteeing exact time-law consistency between CV likelihood scoring and deployed RMST / m+(u|x).
        """
        n = Z.shape[0]
        edges: np.ndarray = lgb_bundle["edges"]
        clf = lgb_bundle["clf"]
        B = len(edges) - 1
        u_arr = np.clip(np.asarray(eval_times, dtype=np.float64), 0.0, 1.0)
        if n == 0 or B <= 0:
            rmst0 = np.ones(n, dtype=np.float64)
            if u_arr.size == 0:
                empty = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
                return rmst0, empty, empty
            if rowwise:
                return rmst0, np.ones(n, dtype=np.float64), np.maximum(1.0 - u_arr, 0.0)
            return rmst0, np.ones((n, len(u_arr)), dtype=np.float64), np.broadcast_to(
                np.maximum(1.0 - u_arr, 0.0)[None, :], (n, len(u_arr))
            ).copy()

        widths_all = np.maximum(np.diff(edges), 1e-6)
        mids = 0.5 * (edges[:-1] + edges[1:])
        log_dts = np.log(widths_all)
        Z_rep = np.repeat(Z, B, axis=0)
        tb_rep = np.tile(np.column_stack([mids, log_dts]), (n, 1))
        X_eval = np.hstack([Z_rep, tb_rep])
        if lgb_bundle.get("is_poisson", False):
            bin_rates = lgb_bundle.get("bin_rates")
            if bin_rates is None:
                bin_rates = np.full(B, float(lgb_bundle["base_rate"]), dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mult_b = np.asarray(clf.predict(X_eval), dtype=np.float64).reshape(n, B)
            rate_b = np.clip(mult_b * np.asarray(bin_rates, dtype=np.float64)[None, :], 1e-8, 100.0)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                h_flat = np.clip(clf.predict_proba(X_eval)[:, 1], 1e-6, 1.0 - 1e-6)
            rate_b = np.clip(-np.log1p(-h_flat.reshape(n, B)) / widths_all[None, :], 1e-8, 100.0)

        def _exp_int_factor(x: np.ndarray) -> np.ndarray:
            return np.where(x > 1e-7, -np.expm1(-x) / np.maximum(x, 1e-12), 1.0 - 0.5 * x + (x * x) / 6.0)

        x_bins = rate_b * widths_all[None, :]
        cum_H_edges = np.zeros((n, B + 1), dtype=np.float64)
        cum_H_edges[:, 1:] = np.cumsum(x_bins, axis=1)
        S_edges = np.exp(-cum_H_edges)
        seg_areas = S_edges[:, :-1] * widths_all[None, :] * _exp_int_factor(x_bins)
        tail_edges = np.zeros((n, B + 1), dtype=np.float64)
        tail_edges[:, :B] = np.cumsum(seg_areas[:, ::-1], axis=1)[:, ::-1]
        rmst_lgb = tail_edges[:, 0]

        if u_arr.size == 0:
            empty = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
            return rmst_lgb, empty, empty

        b_idx = np.clip(np.searchsorted(edges, u_arr, side="right") - 1, 0, B - 1)
        dt_in = np.clip(u_arr - edges[b_idx], 0.0, widths_all[b_idx])
        dt_rem = np.clip(edges[b_idx + 1] - u_arr, 0.0, widths_all[b_idx])
        if rowwise:
            rows = np.arange(n, dtype=np.int64)
            r_sel = rate_b[rows, b_idx]
            s_u = S_edges[rows, b_idx] * np.exp(-r_sel * dt_in)
            int_u = s_u * dt_rem * _exp_int_factor(r_sel * dt_rem) + tail_edges[rows, b_idx + 1]
            return rmst_lgb, s_u, int_u
        r_sel = rate_b[:, b_idx]
        s_u = S_edges[:, b_idx] * np.exp(-r_sel * dt_in[None, :])
        int_u = s_u * dt_rem[None, :] * _exp_int_factor(r_sel * dt_rem[None, :]) + tail_edges[:, b_idx + 1]
        return rmst_lgb, s_u, int_u

    @staticmethod
    def _eval_interval_density_likelihood(
        S_edges: np.ndarray,
        S_at_t: np.ndarray | None,
        t_va: np.ndarray,
        e_va: np.ndarray,
        b_eval: np.ndarray,
        *,
        is_censor: bool,
    ) -> np.ndarray:
        """Continuous-time piecewise-exponential survival likelihood (zero IPCW weights).

        Constructs a common continuous-time piecewise-exponential survival law strictly from
        ``S_edges`` on partition ``0 = b_0 < b_1 < ... < b_B = 1`` with piecewise-constant hazard
        ``h_m = -log(S_reg(b_m) / S_reg(b_{m-1})) / (b_m - b_{m-1})`` so that
        ``f_pe(t) = h_m * S_pe(t) == -d/dt S_pe(t)`` identically everywhere.
        Note (Astra 4915faa0 §4.1): For continuous piecewise-exponential Poisson-LGB models trained
        on ``b_eval`` this is the exact model likelihood; for discrete step curves (KM / Cox / NPH /
        Cox-inter) it is a deliberate piecewise-exponential approximation enabling head-to-head
        stacking of mixed continuous and discrete survival curves (not exact discrete point-mass
        scoring of the deployed step curve). Events at exact horizon ``t >= 1.0 - 1e-12`` are
        treated as administratively complete at H (consistent with RMST(H) = int_0^H S(u) du).
        """
        del S_at_t  # Ignored by design: S_pe(t) and f_pe(t) MUST share one consistent law!
        t_arr = np.asarray(t_va, dtype=np.float64)
        e_arr = np.asarray(e_va, dtype=np.int8)
        b_arr = np.asarray(b_eval, dtype=np.float64)
        n_va = len(t_arr)
        B = len(b_arr) - 1
        if n_va == 0 or B <= 0:
            return np.ones(n_va, dtype=np.float64)
        rows = np.arange(n_va, dtype=np.int64)
        is_hit = (
            ((e_arr == 0) & (t_arr >= 0.0) & (t_arr < 1.0 - 1e-12))
            if is_censor
            else ((e_arr == 1) & (t_arr >= 0.0) & (t_arr < 1.0 - 1e-12))
        )
        # Consistent valid survival curve with tiny exponential floor so f_pe = -dS_pe/dt > 0 everywhere
        S_clean = np.clip(np.asarray(S_edges, dtype=np.float64), 0.0, 1.0)
        S_clean[:, 0] = 1.0
        S_clean = np.minimum.accumulate(S_clean, axis=1)
        eps_reg = 1e-4
        S_reg = (1.0 - eps_reg) * S_clean + eps_reg * np.exp(-b_arr[None, :])
        w_bins = np.maximum(np.diff(b_arr), 1e-6)
        ratios = np.clip(S_reg[:, 1:] / np.maximum(S_reg[:, :-1], 1e-12), 1e-12, 1.0)
        h_bins = -np.log(ratios) / w_bins[None, :]

        t_c = np.clip(t_arr, 0.0, 1.0)
        m_idx = np.clip(np.searchsorted(b_arr, t_c, side="left") - 1, 0, B - 1)
        m_idx = np.where(t_c <= 1e-15, 0, m_idx)
        dt_in = np.clip(t_c - b_arr[m_idx], 0.0, w_bins[m_idx])
        h_i = h_bins[rows, m_idx]
        s_pe = S_reg[rows, m_idx] * np.exp(-h_i * dt_in)
        f_pe = h_i * s_pe
        return np.maximum(np.where(is_hit, f_pe, s_pe), 1e-12)

    @classmethod
    def _eval_breslow_at_row_times(
        cls,
        Z: np.ndarray,
        grid: np.ndarray,
        lam0: np.ndarray,
        coef: np.ndarray | _ClippedBreslowCoefficients,
        use_time_basis: bool,
        t_rows: np.ndarray,
        *,
        side: str = "right",
        max_chunk_elems: int = 1_000_000,
    ) -> np.ndarray:
        """Evaluate survival curve S(t_i | x_i) row-wise at each patient's continuous time."""
        n = Z.shape[0]
        K = len(grid)
        if K == 0 or n == 0:
            return np.ones(n, dtype=np.float64)
        idx = np.searchsorted(grid, np.clip(t_rows, 0.0, 1.0), side=side)
        out = np.ones(n, dtype=np.float64)
        row_bs = max(16, int(max_chunk_elems) // max(K, 1))
        for i0 in range(0, n, row_bs):
            i1 = min(n, i0 + row_bs)
            hp = cls._pred_breslow_h(Z[i0:i1], grid, lam0, coef, use_time_basis)
            S_all = np.ones((i1 - i0, K + 1), dtype=np.float64)
            S_all[:, 1:] = np.cumprod(1.0 - np.clip(hp, 0.0, 1.0 - 1e-6), axis=1)
            out[i0:i1] = S_all[np.arange(i1 - i0, dtype=np.int64), idx[i0:i1]]
        return out

    def _fit_hazard_cv(
        self,
        bf_a: _BlockBundle,
        t_a: np.ndarray,
        ev_a: np.ndarray,
        grid: np.ndarray,
        loc_folds: np.ndarray,
        *,
        is_censor: bool,
        pooled_ce_ctx: Mapping[str, Any] | None = None,
        pooled_ctx: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        K = len(grid)
        if K == 0:
            return {"mode": "empty", "km": np.zeros(0, dtype=np.float64)}
        if self.v34_exact_rmst:
            risk_all, hit_r_all, hit_p_all, n_risk_all, d_sum_all = self._event_counts_and_risk_compact(
                t_a, ev_a, grid, is_censor=is_censor, include_zero=True
            )
            at_all = d_all = None
        else:
            at_all, d_all = self._event_counts_and_risk(
                t_a, ev_a, grid, is_censor=is_censor, include_zero=False
            )
            n_risk_all = np.maximum(np.sum(at_all, axis=0).astype(np.float64), 1.0)
            d_sum_all = np.sum(d_all, axis=0)
            risk_all = hit_r_all = hit_p_all = np.zeros(0, dtype=np.int64)
        km_all = np.clip(d_sum_all / n_risk_all, 0.0, 1.0 - 1e-6)

        n_events = int(np.sum(d_sum_all))
        if n_events < 6 or bf_a.n_rows < 24:
            return {"mode": "km", "km": km_all}

        # Strictly inner-CV selection + simplex stacking among:
        # [0: km, 1: ph, 2: nph, 3: lgb_poisson, 4: cox_inter, 5: pool_cox, 6: pool_lgb]
        # (first 4 slots preserve legacy positional layout for external diagnostics/tests!)
        cv_f = loc_folds % 2
        uniq = np.unique(cv_f)
        lam_grid = (80.0, 16.0, 3.0, 0.5) if (self.v34_exact_rmst and not self.fast_subfold) else (80.0, 16.0, 3.0)
        lam_inter_grid = (80.0, 16.0, 3.0)
        enable_cox_inter = bool(self.v34_exact_rmst and (not self.fast_subfold) and bf_a.n_rows >= 64)
        best_ph_lam = 16.0
        best_nph_lam = 16.0
        best_inter_lam = 16.0
        w_stack = np.array(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if self.v34_exact_rmst else [1.0, 0.0, 0.0],
            dtype=np.float64,
        )
        phi_g = _smooth_time_basis_v33(grid)

        # Use the same prediction transform for validation and final refits,
        # including the interaction-expanded design.
        fit_compact = partial(self._fit_breslow_beta_compact, preserve_clipping=self.v35_enhanced)
        if len(uniq) >= 2 and self.v34_exact_rmst:
            # Strictly proper continuous-time interval-density OOF survival NLL CV (exact under
            # arbitrary covariate-dependent informative censoring without marginal-KM IPCW bias,
            # and valid even when every jump time is continuous and unique).
            oof_l_km = np.full(bf_a.n_rows, np.nan, dtype=np.float64)
            oof_l_ph = {lam: np.full(bf_a.n_rows, np.nan, dtype=np.float64) for lam in lam_grid}
            oof_l_nph = {lam: np.full(bf_a.n_rows, np.nan, dtype=np.float64) for lam in lam_grid}
            oof_l_inter = {lam: np.full(bf_a.n_rows, np.nan, dtype=np.float64) for lam in lam_inter_grid}
            oof_l_lgb = np.full(bf_a.n_rows, np.nan, dtype=np.float64)
            oof_l_pcox = np.full(bf_a.n_rows, np.nan, dtype=np.float64)
            oof_l_plgb = np.full(bf_a.n_rows, np.nan, dtype=np.float64)
            lgb_ok_all = True
            inter_ok_all = True
            p_ctx = pooled_ctx if pooled_ctx is not None else (pooled_ce_ctx if is_censor else None)
            has_pool = bool(
                p_ctx is not None
                and p_ctx.get("oof_models")
                and p_ctx.get("refit_model") is not None
            )
            pcox_ok_all = has_pool
            plgb_ok_all = has_pool
            valid_rows = np.zeros(bf_a.n_rows, dtype=bool)
            tie_side = "left" if is_censor else "right"
            for ik in uniq:
                itr = np.where(cv_f != ik)[0]
                iva = np.where(cv_f == ik)[0]
                if len(itr) < 8 or len(iva) < 2:
                    continue
                grid_tr = self._extract_exact_grid(t_a[itr], ev_a[itr], is_censor=is_censor)
                if len(grid_tr) == 0:
                    continue
                valid_rows[iva] = True
                # Build interval evaluation edges strictly from itr target event quantiles (zero iva contact!)
                b_eval = self._build_interval_eval_edges(t_a[itr], ev_a[itr], is_censor=is_censor)
                b_pos = b_eval[1:]

                bf_itr, bf_iva = bf_a.slice_rows(itr), bf_a.slice_rows(iva)
                jb1_i, jb2_i, ad_i = self._fit_z(bf_itr, t_a[itr], ev_a[itr], is_censor=is_censor)
                Z_itr = self._apply_z(bf_itr, jb1_i, jb2_i, ad_i, is_train=True)
                Z_iva = self._apply_z(bf_iva, jb1_i, jb2_i, ad_i, is_train=False)
                t_va_i, e_va_i = t_a[iva], ev_a[iva]
                n_va_i = len(iva)

                r_tr, hr_tr, hp_tr, nr_tr, ds_tr = self._event_counts_and_risk_compact(
                    t_a[itr], ev_a[itr], grid_tr, is_censor=is_censor, include_zero=True
                )
                km_tr = np.clip(ds_tr / nr_tr, 0.0, 1.0 - 1e-6)
                S_km_1d = np.concatenate([[1.0], np.cumprod(1.0 - km_tr)])
                S_km_edges = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                S_km_edges[:, 1:] = S_km_1d[np.searchsorted(grid_tr, b_pos, side="right")][None, :]
                S_km_t = S_km_1d[np.searchsorted(grid_tr, np.clip(t_va_i, 0.0, 1.0), side=tie_side)]
                oof_l_km[iva] = self._eval_interval_density_likelihood(
                    S_km_edges, S_km_t, t_va_i, e_va_i, b_eval, is_censor=is_censor
                )

                phi_tr = _smooth_time_basis_v33(grid_tr)
                for lam in lam_grid:
                    l0_p, c_p = fit_compact(Z_itr, r_tr, hr_tr, hp_tr, nr_tr, ds_tr, None, lam)
                    S_ph_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                    S_ph_e[:, 1:] = self._eval_breslow_at_checkpoints_chunked(Z_iva, grid_tr, l0_p, c_p, False, b_pos)
                    oof_l_ph[lam][iva] = self._eval_interval_density_likelihood(
                        S_ph_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                    )

                    l0_n, c_n = fit_compact(Z_itr, r_tr, hr_tr, hp_tr, nr_tr, ds_tr, phi_tr, lam)
                    S_nph_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                    S_nph_e[:, 1:] = self._eval_breslow_at_checkpoints_chunked(Z_iva, grid_tr, l0_n, c_n, True, b_pos)
                    oof_l_nph[lam][iva] = self._eval_interval_density_likelihood(
                        S_nph_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                    )

                if enable_cox_inter:
                    M1_itr, _ = self._nelson_aalen_martingale_residuals(t_a[itr], ev_a[itr], is_censor=is_censor)
                    inter_spec_i = self._fit_cox_inter_spec(
                        Z_itr, M1_itr, max_k=(8 if self.use_r9_nonlinear_screen else 6),
                        use_r9_nonlinear_screen=self.use_r9_nonlinear_screen,
                    )
                else:
                    inter_spec_i = None
                if inter_spec_i is not None:
                    Zi_itr = self._apply_cox_inter_spec(Z_itr, inter_spec_i)
                    Zi_iva = self._apply_cox_inter_spec(Z_iva, inter_spec_i)
                    for lam in lam_inter_grid:
                        l0_in, c_in = fit_compact(Zi_itr, r_tr, hr_tr, hp_tr, nr_tr, ds_tr, None, lam)
                        S_in_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                        S_in_e[:, 1:] = self._eval_breslow_at_checkpoints_chunked(Zi_iva, grid_tr, l0_in, c_in, False, b_pos)
                        oof_l_inter[lam][iva] = self._eval_interval_density_likelihood(
                            S_in_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                        )
                else:
                    inter_ok_all = False

                lgb_i = self._fit_lgb_discrete_hazard(
                    Z_itr,
                    t_a[itr],
                    ev_a[itr],
                    is_censor=is_censor,
                    seed=self.seed + 701 + int(ik) + (17 if is_censor else 0),
                    edges_override=b_eval,
                    use_r9_nonlinear_screen=self.use_r9_nonlinear_screen,
                )
                if lgb_i is not None:
                    S_lgb_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                    S_lgb_e[:, 1:] = self._eval_lgb_surv_at_times(Z_iva, lgb_i, b_pos, rowwise=False)
                    oof_l_lgb[iva] = self._eval_interval_density_likelihood(
                        S_lgb_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                    )
                else:
                    lgb_ok_all = False

                if has_pool:
                    assert p_ctx is not None
                    pm_ik = p_ctx["oof_models"].get(int(ik))
                    arm_sign_p = float(p_ctx["arm_sign"])
                    if pm_ik is not None:
                        S_pc_pos, S_pl_pos = pm_ik.predict_surv_at_checkpoints(bf_iva, b_pos, arm_sign=arm_sign_p)
                        if S_pc_pos is not None:
                            S_pc_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                            S_pc_e[:, 1:] = S_pc_pos
                            oof_l_pcox[iva] = self._eval_interval_density_likelihood(
                                S_pc_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                            )
                        else:
                            pcox_ok_all = False
                        if S_pl_pos is not None:
                            S_pl_e = np.ones((n_va_i, len(b_eval)), dtype=np.float64)
                            S_pl_e[:, 1:] = S_pl_pos
                            oof_l_plgb[iva] = self._eval_interval_density_likelihood(
                                S_pl_e, None, t_va_i, e_va_i, b_eval, is_censor=is_censor
                            )
                        else:
                            plgb_ok_all = False
                    else:
                        pcox_ok_all = False
                        plgb_ok_all = False

            mask_v = valid_rows & np.isfinite(oof_l_km)
            if np.any(mask_v):
                best_ph_nll = float("inf")
                for lam in lam_grid:
                    nll_v = -float(np.mean(np.log(np.maximum(oof_l_ph[lam][mask_v], 1e-6))))
                    if nll_v < best_ph_nll:
                        best_ph_nll, best_ph_lam = nll_v, lam
                best_nph_nll = float("inf")
                for lam in lam_grid:
                    nll_v = -float(np.mean(np.log(np.maximum(oof_l_nph[lam][mask_v], 1e-6))))
                    if nll_v < best_nph_nll:
                        best_nph_nll, best_nph_lam = nll_v, lam
                if inter_ok_all:
                    best_inter_nll = float("inf")
                    for lam in lam_inter_grid:
                        if np.all(np.isfinite(oof_l_inter[lam][mask_v])):
                            nll_v = -float(np.mean(np.log(np.maximum(oof_l_inter[lam][mask_v], 1e-6))))
                            if nll_v < best_inter_nll:
                                best_inter_nll, best_inter_lam = nll_v, lam
                        else:
                            inter_ok_all = False
                            break

                cand_cols: list[np.ndarray] = [
                    oof_l_km[mask_v],
                    oof_l_ph[best_ph_lam][mask_v],
                    oof_l_nph[best_nph_lam][mask_v],
                ]
                cand_slots: list[int] = [0, 1, 2]
                if lgb_ok_all and np.all(np.isfinite(oof_l_lgb[mask_v])):
                    cand_cols.append(oof_l_lgb[mask_v])
                    cand_slots.append(3)
                if inter_ok_all and np.all(np.isfinite(oof_l_inter[best_inter_lam][mask_v])):
                    cand_cols.append(oof_l_inter[best_inter_lam][mask_v])
                    cand_slots.append(4)
                if pcox_ok_all and np.all(np.isfinite(oof_l_pcox[mask_v])):
                    cand_cols.append(oof_l_pcox[mask_v])
                    cand_slots.append(5)
                if plgb_ok_all and np.all(np.isfinite(oof_l_plgb[mask_v])):
                    cand_cols.append(oof_l_plgb[mask_v])
                    cand_slots.append(6)

                w_fit = _solve_simplex_mixture_nll(np.column_stack(cand_cols), l2_reg=1e-3)
                w_stack = np.zeros(7, dtype=np.float64)
                for pos_s, slot_i in enumerate(cand_slots):
                    w_stack[slot_i] = float(w_fit[pos_s])
        elif len(uniq) >= 2:
            oof_km = np.full((bf_a.n_rows, K), np.nan, dtype=np.float64)
            oof_ph = {lam: np.full((bf_a.n_rows, K), np.nan, dtype=np.float64) for lam in lam_grid}
            oof_nph = {lam: np.full((bf_a.n_rows, K), np.nan, dtype=np.float64) for lam in lam_grid}
            valid_rows = np.zeros(bf_a.n_rows, dtype=bool)
            for ik in uniq:
                itr = np.where(cv_f != ik)[0]
                iva = np.where(cv_f == ik)[0]
                if len(itr) < 8 or len(iva) < 2:
                    continue
                valid_rows[iva] = True
                bf_itr, bf_iva = bf_a.slice_rows(itr), bf_a.slice_rows(iva)
                jb_t_i, jb_e_i, ad_i = self._fit_z(bf_itr, t_a[itr], ev_a[itr], is_censor=is_censor)
                Z_itr = self._apply_z(bf_itr, jb_t_i, jb_e_i, ad_i)
                Z_iva = self._apply_z(bf_iva, jb_t_i, jb_e_i, ad_i)
                at_tr, d_tr = at_all[itr], d_all[itr]
                nr_tr = np.maximum(np.sum(at_tr, axis=0).astype(np.float64), 1.0)
                km_i = np.clip(np.sum(d_tr, axis=0) / nr_tr, 0.0, 1.0 - 1e-6)
                oof_km[iva] = km_i[None, :]
                for lam in lam_grid:
                    l0_p, c_p = self._fit_breslow_beta(Z_itr, at_tr, d_tr, None, lam)
                    oof_ph[lam][iva] = self._pred_breslow_h(Z_iva, grid, l0_p, c_p, False)
                    l0_n, c_n = self._fit_breslow_beta(Z_itr, at_tr, d_tr, phi_g, lam)
                    oof_nph[lam][iva] = self._pred_breslow_h(Z_iva, grid, l0_n, c_n, True)

            if np.any(valid_rows):
                at_v, d_v = at_all[valid_rows], d_all[valid_rows]
                best_ph_ll = float("inf")
                for lam in lam_grid:
                    ll = self._surv_neg_loglik(oof_ph[lam][valid_rows], at_v, d_v)
                    if ll < best_ph_ll:
                        best_ph_ll, best_ph_lam = ll, lam
                best_nph_ll = float("inf")
                for lam in lam_grid:
                    ll = self._surv_neg_loglik(oof_nph[lam][valid_rows], at_v, d_v)
                    if ll < best_nph_ll:
                        best_nph_ll, best_nph_lam = ll, lam
                # Flatten at-risk person-period observations for convex simplex log-loss stacking
                mask_pp = at_v
                if np.any(mask_pp):
                    y_pp = d_v[mask_pp]
                    P_pp = np.column_stack(
                        [
                            oof_km[valid_rows][mask_pp],
                            oof_ph[best_ph_lam][valid_rows][mask_pp],
                            oof_nph[best_nph_lam][valid_rows][mask_pp],
                        ]
                    )
                    if float(np.std(y_pp)) > 1e-12:
                        w_stack = _solve_simplex_logloss(P_pp, y_pp, l2_reg=1e-3)

        if self.v34_exact_rmst and is_censor and self.ce_z_proj is not None:
            Z_full = self._apply_z(bf_a, *self.ce_z_proj, is_train=True)
        else:
            assert self.jb_t is not None and self.jb_ev is not None
            Z_full = self._apply_z(bf_a, self.jb_t, self.jb_ev, self.adapter, is_train=self.v34_exact_rmst)
        if self.v34_exact_rmst:
            l0_ph_f, c_ph_f = fit_compact(
                Z_full, risk_all, hit_r_all, hit_p_all, n_risk_all, d_sum_all, None, best_ph_lam
            )
            l0_nph_f, c_nph_f = fit_compact(
                Z_full, risk_all, hit_r_all, hit_p_all, n_risk_all, d_sum_all, phi_g, best_nph_lam
            )
            b_eval_full = self._build_interval_eval_edges(t_a, ev_a, is_censor=is_censor)
            lgb_full = (
                self._fit_lgb_discrete_hazard(
                    Z_full,
                    t_a,
                    ev_a,
                    is_censor=is_censor,
                    seed=self.seed + 751 + (17 if is_censor else 0),
                    edges_override=b_eval_full,
                    use_r9_nonlinear_screen=self.use_r9_nonlinear_screen,
                )
                if (len(w_stack) > 3 and float(w_stack[3]) > 1e-6)
                else None
            )
            if lgb_full is None and len(w_stack) > 3:
                w_stack[3] = 0.0

            inter_spec_f: dict[str, Any] | None = None
            l0_inter_f = c_inter_f = None
            if len(w_stack) > 4 and float(w_stack[4]) > 1e-6:
                M1_full, _ = self._nelson_aalen_martingale_residuals(t_a, ev_a, is_censor=is_censor)
                inter_spec_f = self._fit_cox_inter_spec(
                    Z_full, M1_full, max_k=(8 if self.use_r9_nonlinear_screen else 6),
                    use_r9_nonlinear_screen=self.use_r9_nonlinear_screen,
                )
                if inter_spec_f is not None:
                    Zi_full = self._apply_cox_inter_spec(Z_full, inter_spec_f)
                    l0_inter_f, c_inter_f = fit_compact(
                        Zi_full, risk_all, hit_r_all, hit_p_all, n_risk_all, d_sum_all, None, best_inter_lam
                    )
                else:
                    w_stack[4] = 0.0

            p_ctx_ref = pooled_ctx if pooled_ctx is not None else (pooled_ce_ctx if is_censor else None)
            pooled_refit = (
                p_ctx_ref.get("refit_model")
                if (p_ctx_ref is not None)
                else None
            )
            pooled_sign = float(p_ctx_ref["arm_sign"]) if (p_ctx_ref is not None) else 0.0
            if pooled_refit is None or not pooled_refit.has_cox:
                w_stack[5] = 0.0
            if pooled_refit is None or not pooled_refit.has_lgb:
                w_stack[6] = 0.0
            ws_tot = float(np.sum(w_stack))
            if ws_tot > 1e-12:
                w_stack = w_stack / ws_tot
            else:
                w_stack = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

            return {
                "mode": "stacked",
                "mix_survival": True,
                "km": km_all,
                "l0_ph": l0_ph_f,
                "c_ph": c_ph_f,
                "l0_nph": l0_nph_f,
                "c_nph": c_nph_f,
                "lgb_model": lgb_full,
                "inter_spec": inter_spec_f,
                "l0_inter": l0_inter_f,
                "c_inter": c_inter_f,
                "pooled_model": pooled_refit if (float(w_stack[5]) > 1e-6 or float(w_stack[6]) > 1e-6) else None,
                "pooled_sign": pooled_sign,
                "ws": w_stack,
            }
        assert at_all is not None and d_all is not None
        l0_ph_f, c_ph_f = self._fit_breslow_beta(Z_full, at_all, d_all, None, best_ph_lam)
        l0_nph_f, c_nph_f = self._fit_breslow_beta(Z_full, at_all, d_all, phi_g, best_nph_lam)
        return {
            "mode": "stacked",
            "mix_survival": False,
            "km": km_all,
            "l0_ph": l0_ph_f,
            "c_ph": c_ph_f,
            "l0_nph": l0_nph_f,
            "c_nph": c_nph_f,
            "ws": w_stack,
        }

    def _pred_h(
        self,
        Z: np.ndarray,
        grid: np.ndarray,
        bnd: dict[str, Any],
        *,
        Z_pool: np.ndarray | None = None,
    ) -> np.ndarray:
        n = Z.shape[0]
        K = len(grid)
        if K == 0 or bnd.get("mode") == "empty":
            return np.zeros((n, 0), dtype=np.float64)
        H_km = np.broadcast_to(bnd["km"][None, :], (n, K)).copy()
        if bnd["mode"] == "km":
            return H_km
        ws = bnd["ws"]
        if bnd.get("mix_survival", False):
            # Exact survival-mixture combination matching the proper mixture survival NLL objective:
            # S_mix(t|x) = sum_c w_c * S_c(t|x), converted back to compatible discrete hazard h_out.
            S_mix = np.zeros((n, K), dtype=np.float64)
            if float(ws[0]) > 1e-6:
                S_km_1d = np.cumprod(1.0 - np.clip(bnd["km"], 0.0, 1.0 - 1e-6))
                S_mix += float(ws[0]) * S_km_1d[None, :]
            if float(ws[1]) > 1e-6:
                h_ph = self._pred_breslow_h(Z, grid, bnd["l0_ph"], bnd["c_ph"], False)
                S_mix += float(ws[1]) * np.cumprod(1.0 - h_ph, axis=1)
            if float(ws[2]) > 1e-6:
                h_nph = self._pred_breslow_h(Z, grid, bnd["l0_nph"], bnd["c_nph"], True)
                S_mix += float(ws[2]) * np.cumprod(1.0 - h_nph, axis=1)
            if len(ws) > 3 and float(ws[3]) > 1e-6 and bnd.get("lgb_model") is not None:
                S_lgb = self._eval_lgb_surv_at_times(Z, bnd["lgb_model"], grid, rowwise=False)
                S_mix += float(ws[3]) * S_lgb
            if (
                len(ws) > 4
                and float(ws[4]) > 1e-6
                and bnd.get("inter_spec") is not None
                and bnd.get("l0_inter") is not None
                and bnd.get("c_inter") is not None
            ):
                Zi = self._apply_cox_inter_spec(Z, bnd["inter_spec"])
                h_in = self._pred_breslow_h(Zi, grid, bnd["l0_inter"], bnd["c_inter"], False)
                S_mix += float(ws[4]) * np.cumprod(1.0 - h_in, axis=1)
            if (
                len(ws) > 6
                and (float(ws[5]) > 1e-6 or float(ws[6]) > 1e-6)
                and bnd.get("pooled_model") is not None
                and Z_pool is not None
            ):
                S_pc, S_pl = bnd["pooled_model"].predict_surv_from_z(
                    Z_pool, grid, arm_sign=float(bnd.get("pooled_sign", 0.0))
                )
                if float(ws[5]) > 1e-6 and S_pc is not None:
                    S_mix += float(ws[5]) * S_pc
                if float(ws[6]) > 1e-6 and S_pl is not None:
                    S_mix += float(ws[6]) * S_pl
            S_mix = np.clip(S_mix, 1e-8, 1.0)
            S_prev = np.ones((n, K), dtype=np.float64)
            if K > 1:
                S_prev[:, 1:] = S_mix[:, :-1]
            return np.clip(1.0 - S_mix / np.maximum(S_prev, 1e-12), 0.0, 1.0 - 1e-6)
        h_out = ws[0] * H_km
        if ws[1] > 1e-6:
            h_out = h_out + ws[1] * self._pred_breslow_h(Z, grid, bnd["l0_ph"], bnd["c_ph"], False)
        if ws[2] > 1e-6:
            h_out = h_out + ws[2] * self._pred_breslow_h(Z, grid, bnd["l0_nph"], bnd["c_nph"], True)
        return np.clip(h_out, 0.0, 1.0 - 1e-6)

    def fit(
        self,
        bf_a: _BlockBundle,
        t_a: np.ndarray,
        ev_a: np.ndarray,
        loc_folds: np.ndarray,
        *,
        pooled_ce_ctx: Mapping[str, Any] | None = None,
        pooled_ev_ctx: Mapping[str, Any] | None = None,
    ) -> _ExactTimeRMSTArmModel:
        t_a = np.clip(np.asarray(t_a, dtype=np.float64), 0.0, 1.0)
        at_h = t_a >= 1.0 - 1e-12
        t_a = np.where(at_h, 1.0, t_a)
        ev_a = np.where(at_h, 0, np.asarray(ev_a, dtype=np.int8)).astype(np.int8)
        self.jb_t, self.jb_ev, self.adapter = self._fit_z(bf_a, t_a, ev_a, is_censor=False)
        if self.v34_exact_rmst:
            self.ce_z_proj = self._fit_z(bf_a, t_a, ev_a, is_censor=True)
        else:
            self.ce_z_proj = None
        self.ev_grid = self._extract_exact_grid(t_a, ev_a, is_censor=False)
        self.ce_grid = self._extract_exact_grid(t_a, ev_a, is_censor=True)
        self.ev_bundle = self._fit_hazard_cv(
            bf_a, t_a, ev_a, self.ev_grid, loc_folds, is_censor=False, pooled_ctx=pooled_ev_ctx
        )
        self.ce_bundle = self._fit_hazard_cv(
            bf_a, t_a, ev_a, self.ce_grid, loc_folds, is_censor=True, pooled_ce_ctx=pooled_ce_ctx
        )
        return self

    def _eval_survival_and_m(
        self,
        h_ev: np.ndarray,
        eval_times: np.ndarray,
        *,
        rowwise: bool = False,
        right_limit: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact step-integral RMST(x) and exact m(u|x) at any u in [0,1].

        When ``right_limit=True`` (V3.4 event-before-censoring tie order), evaluates
        post-event ``m+(u|x) = E[min(T, 1) | T > u, x]`` using right-continuous ``S(u+|x)``
        so simultaneous event-and-censoring ties satisfy exact martingale unbiasedness.
        """
        n = h_ev.shape[0]
        K = len(self.ev_grid)
        if K == 0:
            rmst = np.ones(n, dtype=np.float64)
            m_u = np.ones(n, dtype=np.float64) if rowwise else np.ones((n, len(eval_times)), dtype=np.float64)
            return rmst, m_u

        # S_all[:, j] = S(t_j | x) for j=1..K; S_all[:, 0] = S(0-) = 1.0
        S_all = np.ones((n, K + 1), dtype=np.float64)
        S_all[:, 1:] = np.cumprod(1.0 - h_ev, axis=1)
        # Interval lengths: [0, t_1], [t_1, t_2], ..., [t_K, 1.0]
        pts = np.concatenate([[0.0], self.ev_grid, [1.0]])
        dt = np.diff(pts)  # (K + 1,)
        # Tail integrals tail_int[:, j] = integral_{pts[j]}^1 S(v|x) dv for j=0..K+1
        seg_areas = S_all * dt[None, :]  # (n, K + 1)
        tail_int = np.zeros((n, K + 2), dtype=np.float64)
        tail_int[:, : K + 1] = np.cumsum(seg_areas[:, ::-1], axis=1)[:, ::-1]
        rmst = np.clip(tail_int[:, 0], 1e-6, 1.0 - 1e-6)

        if eval_times.size == 0:
            return rmst, (np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64))

        side = "right" if right_limit else "left"
        if not rowwise:
            # Broadcast evaluation at fixed grid u_1, ..., u_L for all n rows
            u_arr = np.clip(eval_times, 0.0, 1.0)
            idx = np.searchsorted(self.ev_grid, u_arr, side=side)  # in 0..K
            s_val = S_all[:, idx]  # (n, L) = S(u_l+ | x) if right_limit else S(u_l- | x)
            next_t = pts[idx + 1]  # (L,)
            int_u_1 = s_val * (next_t - u_arr)[None, :] + tail_int[:, idx + 1]
            m_u = u_arr[None, :] + int_u_1 / np.maximum(s_val, 1e-8)
            return rmst, np.clip(m_u, u_arr[None, :], 1.0)

        # Row-wise evaluation at per-patient u_i (length n)
        u_arr = np.clip(eval_times, 0.0, 1.0)
        idx = np.searchsorted(self.ev_grid, u_arr, side=side)  # (n,) in 0..K
        rows = np.arange(n, dtype=np.int64)
        s_val = S_all[rows, idx]
        next_t = pts[idx + 1]
        int_u_1 = s_val * (next_t - u_arr) + tail_int[rows, idx + 1]
        m_u = u_arr + int_u_1 / np.maximum(s_val, 1e-8)
        return rmst, np.clip(m_u, u_arr, 1.0)

    def _eval_ev_mix_survival_and_m(
        self,
        Z_ev: np.ndarray,
        eval_times: np.ndarray,
        *,
        rowwise: bool = False,
        right_limit: bool = True,
        Z_pool_ev: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact linear-mixture component-law RMST(x) and m+(u|x) (Astra 8cbc0ed6 §2.1 / A8C-2).

        Evaluates every active event-survival component under its OWN exact time law — exact step
        integrals on ``self.ev_grid`` for discrete/Breslow components (KM, PH, NPH, Cox-inter)
        and exact analytical piecewise-exponential integrals for Poisson-LGB — and combines
        ``S_mix(u+) = sum_c w_c S_c(u+)`` and ``int_u^1 S_mix(v) dv = sum_c w_c int_u^1 S_c(v) dv``
        linearly before forming ``m_mix+(u|x) = u + (int_u^1 S_mix(v) dv) / S_mix(u+)``.
        """
        n = Z_ev.shape[0]
        bnd = self.ev_bundle
        u_arr = np.clip(np.asarray(eval_times, dtype=np.float64), 0.0, 1.0)
        if (not bnd.get("mix_survival", False)) or bnd.get("mode") in ("empty", "km"):
            h_ev = self._pred_h(Z_ev, self.ev_grid, bnd)
            return self._eval_survival_and_m(h_ev, u_arr, rowwise=rowwise, right_limit=right_limit)

        ws = bnd["ws"]
        K = len(self.ev_grid)
        rmst_mix = np.zeros(n, dtype=np.float64)
        if u_arr.size == 0:
            s_mix = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
            int_mix = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
        elif rowwise:
            s_mix = np.zeros(n, dtype=np.float64)
            int_mix = np.zeros(n, dtype=np.float64)
        else:
            s_mix = np.zeros((n, len(u_arr)), dtype=np.float64)
            int_mix = np.zeros((n, len(u_arr)), dtype=np.float64)

        # 1. Exact step-component sum on self.ev_grid (linear combination of step curves is exact!)
        w_step = 0.0
        S_step_all = np.zeros((n, K + 1), dtype=np.float64)
        if float(ws[0]) > 1e-6:
            w0 = float(ws[0])
            w_step += w0
            S_step_all[:, 0] += w0
            if K > 0:
                S_step_all[:, 1:] += w0 * np.cumprod(1.0 - np.clip(bnd["km"], 0.0, 1.0 - 1e-6))[None, :]
        if float(ws[1]) > 1e-6:
            w1 = float(ws[1])
            w_step += w1
            S_step_all[:, 0] += w1
            if K > 0:
                h_ph = self._pred_breslow_h(Z_ev, self.ev_grid, bnd["l0_ph"], bnd["c_ph"], False)
                S_step_all[:, 1:] += w1 * np.cumprod(1.0 - h_ph, axis=1)
        if float(ws[2]) > 1e-6:
            w2 = float(ws[2])
            w_step += w2
            S_step_all[:, 0] += w2
            if K > 0:
                h_nph = self._pred_breslow_h(Z_ev, self.ev_grid, bnd["l0_nph"], bnd["c_nph"], True)
                S_step_all[:, 1:] += w2 * np.cumprod(1.0 - h_nph, axis=1)
        if (
            len(ws) > 4
            and float(ws[4]) > 1e-6
            and bnd.get("inter_spec") is not None
            and bnd.get("l0_inter") is not None
            and bnd.get("c_inter") is not None
        ):
            w4 = float(ws[4])
            w_step += w4
            S_step_all[:, 0] += w4
            if K > 0:
                Zi = self._apply_cox_inter_spec(Z_ev, bnd["inter_spec"])
                h_in = self._pred_breslow_h(Zi, self.ev_grid, bnd["l0_inter"], bnd["c_inter"], False)
                S_step_all[:, 1:] += w4 * np.cumprod(1.0 - h_in, axis=1)

        if w_step > 0.0:
            if K == 0:
                rmst_mix += w_step
                if u_arr.size > 0:
                    s_mix += w_step
                    if rowwise:
                        int_mix += w_step * np.maximum(1.0 - u_arr, 0.0)
                    else:
                        int_mix += w_step * np.maximum(1.0 - u_arr, 0.0)[None, :]
            else:
                pts = np.concatenate([[0.0], self.ev_grid, [1.0]])
                dt = np.diff(pts)
                seg_areas = S_step_all * dt[None, :]
                tail_int = np.zeros((n, K + 2), dtype=np.float64)
                tail_int[:, : K + 1] = np.cumsum(seg_areas[:, ::-1], axis=1)[:, ::-1]
                rmst_mix += tail_int[:, 0]
                if u_arr.size > 0:
                    side = "right" if right_limit else "left"
                    idx = np.searchsorted(self.ev_grid, u_arr, side=side)
                    next_t = pts[idx + 1]
                    if rowwise:
                        rows = np.arange(n, dtype=np.int64)
                        sv = S_step_all[rows, idx]
                        s_mix += sv
                        int_mix += sv * (next_t - u_arr) + tail_int[rows, idx + 1]
                    else:
                        sv = S_step_all[:, idx]
                        s_mix += sv
                        int_mix += sv * (next_t - u_arr)[None, :] + tail_int[:, idx + 1]

        # 2. Exact analytical continuous piecewise-exponential Poisson-LGB component
        if len(ws) > 3 and float(ws[3]) > 1e-6 and bnd.get("lgb_model") is not None:
            w3 = float(ws[3])
            rmst_l, s_l, int_l = self._eval_lgb_surv_and_tail_int(
                Z_ev, bnd["lgb_model"], u_arr, rowwise=rowwise
            )
            rmst_mix += w3 * rmst_l
            if u_arr.size > 0:
                s_mix += w3 * s_l
                int_mix += w3 * int_l

        # 3. Exact swap-symmetric pooled event-survival components (pool_cox, pool_lgb)
        if (
            len(ws) > 6
            and (float(ws[5]) > 1e-6 or float(ws[6]) > 1e-6)
            and bnd.get("pooled_model") is not None
            and Z_pool_ev is not None
        ):
            pc_res, pl_res = bnd["pooled_model"].predict_surv_and_tail_int_from_z(
                Z_pool_ev,
                u_arr,
                arm_sign=float(bnd.get("pooled_sign", 0.0)),
                rowwise=rowwise,
                right_limit=right_limit,
            )
            if float(ws[5]) > 1e-6 and pc_res is not None:
                w5 = float(ws[5])
                rmst_mix += w5 * pc_res[0]
                if u_arr.size > 0:
                    s_mix += w5 * pc_res[1]
                    int_mix += w5 * pc_res[2]
            if float(ws[6]) > 1e-6 and pl_res is not None:
                w6 = float(ws[6])
                rmst_mix += w6 * pl_res[0]
                if u_arr.size > 0:
                    s_mix += w6 * pl_res[1]
                    int_mix += w6 * pl_res[2]

        rmst = np.clip(rmst_mix, 1e-6, 1.0 - 1e-6)
        if u_arr.size == 0:
            return rmst, (np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64))
        if rowwise:
            m_u = u_arr + int_mix / np.maximum(s_mix, 1e-8)
            return rmst, np.clip(m_u, u_arr, 1.0)
        m_u = u_arr[None, :] + int_mix / np.maximum(s_mix, 1e-8)
        return rmst, np.clip(m_u, u_arr[None, :], 1.0)

    def _build_ce_eval_grid(self) -> np.ndarray:
        """Union censoring evaluation grid preserving arm jumps, pooled-only jumps, and continuous Poisson bins."""
        bnd = self.ce_bundle
        if bnd.get("mode") == "empty":
            return np.zeros(0, dtype=np.float64)
        if (not self.v34_exact_rmst) or (not bnd.get("mix_survival", False)):
            return self.ce_grid
        ws = bnd["ws"]
        parts: list[np.ndarray] = []
        if len(self.ce_grid) > 0:
            parts.append(self.ce_grid)
        pm = bnd.get("pooled_model")
        if pm is not None and len(ws) > 6 and (float(ws[5]) > 1e-6 or float(ws[6]) > 1e-6):
            if len(pm.ce_grid) > 0:
                parts.append(pm.ce_grid)
        has_cont_ce = bool(
            (len(ws) > 3 and float(ws[3]) > 1e-6 and bnd.get("lgb_model") is not None)
            or (len(ws) > 6 and float(ws[6]) > 1e-6 and pm is not None and pm.has_lgb)
        )
        if has_cont_ce:
            if bnd.get("lgb_model") is not None:
                e_loc = bnd["lgb_model"]["edges"]
                if len(e_loc) > 2:
                    parts.append(e_loc[1:-1])
            if pm is not None and pm.has_lgb and pm.lgb_pos is not None:
                e_pl = pm.lgb_pos["edges"]
                if len(e_pl) > 2:
                    parts.append(e_pl[1:-1])
            parts.append(np.linspace(0.0, 1.0, 65, dtype=np.float64)[1:-1])
        if not parts:
            return np.zeros(0, dtype=np.float64)
        merged = np.unique(np.concatenate(parts))
        return merged[(merged >= 0.0) & (merged < 1.0 - 1e-12)]

    def _eval_ce_mix_on_grid(
        self,
        Z_ce: np.ndarray,
        ce_eval_grid: np.ndarray,
        *,
        Z_pool_ce: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact linear-mixture censoring survival G_mix(u | X) at ``ce_eval_grid``."""
        n = Z_ce.shape[0]
        L = len(ce_eval_grid)
        bnd = self.ce_bundle
        if L == 0 or n == 0 or bnd.get("mode") == "empty":
            return np.ones((n, L), dtype=np.float64)
        if (not bnd.get("mix_survival", False)) or bnd.get("mode") == "km":
            S_km_1d = np.concatenate([[1.0], np.cumprod(1.0 - np.clip(bnd["km"], 0.0, 1.0 - 1e-6))])
            idx_c = np.searchsorted(self.ce_grid, ce_eval_grid, side="right")
            return np.broadcast_to(S_km_1d[idx_c][None, :], (n, L)).copy()

        ws = bnd["ws"]
        G_mix = np.zeros((n, L), dtype=np.float64)
        if float(ws[0]) > 1e-6:
            S_km_1d = np.concatenate([[1.0], np.cumprod(1.0 - np.clip(bnd["km"], 0.0, 1.0 - 1e-6))])
            G_mix += float(ws[0]) * S_km_1d[np.searchsorted(self.ce_grid, ce_eval_grid, side="right")][None, :]
        if float(ws[1]) > 1e-6:
            G_mix += float(ws[1]) * self._eval_breslow_at_checkpoints_chunked(
                Z_ce, self.ce_grid, bnd["l0_ph"], bnd["c_ph"], False, ce_eval_grid
            )
        if float(ws[2]) > 1e-6:
            G_mix += float(ws[2]) * self._eval_breslow_at_checkpoints_chunked(
                Z_ce, self.ce_grid, bnd["l0_nph"], bnd["c_nph"], True, ce_eval_grid
            )
        if len(ws) > 3 and float(ws[3]) > 1e-6 and bnd.get("lgb_model") is not None:
            G_mix += float(ws[3]) * self._eval_lgb_surv_at_times(
                Z_ce, bnd["lgb_model"], ce_eval_grid, rowwise=False
            )
        if (
            len(ws) > 4
            and float(ws[4]) > 1e-6
            and bnd.get("inter_spec") is not None
            and bnd.get("l0_inter") is not None
            and bnd.get("c_inter") is not None
        ):
            Zi = self._apply_cox_inter_spec(Z_ce, bnd["inter_spec"])
            G_mix += float(ws[4]) * self._eval_breslow_at_checkpoints_chunked(
                Zi, self.ce_grid, bnd["l0_inter"], bnd["c_inter"], False, ce_eval_grid
            )
        if (
            len(ws) > 6
            and (float(ws[5]) > 1e-6 or float(ws[6]) > 1e-6)
            and bnd.get("pooled_model") is not None
            and Z_pool_ce is not None
        ):
            S_pc, S_pl = bnd["pooled_model"].predict_surv_from_z(
                Z_pool_ce, ce_eval_grid, arm_sign=float(bnd.get("pooled_sign", 0.0))
            )
            if float(ws[5]) > 1e-6 and S_pc is not None:
                G_mix += float(ws[5]) * S_pc
            if float(ws[6]) > 1e-6 and S_pl is not None:
                G_mix += float(ws[6]) * S_pl
        G_mix = np.clip(G_mix, 1e-8, 1.0)
        return np.minimum.accumulate(G_mix, axis=1)

    def _predict_mu_and_pseudo_chunk(
        self,
        Z_ev: np.ndarray,
        t_norm: np.ndarray | None = None,
        ev: np.ndarray | None = None,
        *,
        Z_ce: np.ndarray | None = None,
        Z_pool_ce: np.ndarray | None = None,
        Z_pool_ev: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        n = Z_ev.shape[0]
        if self.v34_exact_rmst:
            if t_norm is None or ev is None:
                rmst, _ = self._eval_ev_mix_survival_and_m(
                    Z_ev, np.zeros(0, dtype=np.float64), right_limit=True, Z_pool_ev=Z_pool_ev
                )
                return rmst, None, 0.0

            t_arr = np.asarray(t_norm, dtype=np.float64)
            ev_arr = np.asarray(ev, dtype=np.int8)
            t_til = np.minimum(t_arr, 1.0)
            delta_H = ((ev_arr == 1) | (t_arr >= 1.0)).astype(np.float64)

            ce_grid_use = self._build_ce_eval_grid()
            L = len(ce_grid_use)
            rmst, m_at_ce = self._eval_ev_mix_survival_and_m(
                Z_ev, ce_grid_use, right_limit=True, Z_pool_ev=Z_pool_ev
            )
            _, m_row = self._eval_ev_mix_survival_and_m(
                Z_ev, t_til, rowwise=True, right_limit=True, Z_pool_ev=Z_pool_ev
            )
            if L == 0:
                # Zero censoring in training arm -> exact G === 1 limit: observed t_til when complete,
                # conditional residual life m+(t_til | X) (NOT unconditional rmst!) when censored!
                return rmst, np.where(delta_H > 0.5, t_til, m_row), 0.0

            G_grid = self._eval_ce_mix_on_grid(
                Z_ev if Z_ce is None else Z_ce, ce_grid_use, Z_pool_ce=Z_pool_ce
            )
            G_raw = np.ones((n, L + 1), dtype=np.float64)
            G_raw[:, 1:] = G_grid
            g_floor_rate = float(np.mean(G_raw[:, 1:] < self.eta_g))
            G_eff = np.maximum(G_raw, self.eta_g)
            h_ce_use = np.clip(1.0 - G_eff[:, 1:] / np.maximum(G_eff[:, :-1], 1e-12), 0.0, 1.0 - 1e-12)
            increments = (m_at_ce * h_ce_use) / G_eff[:, 1:]
            cum_int = np.zeros((n, L + 1), dtype=np.float64)
            cum_int[:, 1:] = np.cumsum(increments, axis=1)

            k_ev = np.searchsorted(ce_grid_use, t_til, side="left")
            k_ce = np.searchsorted(ce_grid_use, t_til, side="right")
            rows = np.arange(n, dtype=np.int64)
            term1 = np.where(delta_H > 0.5, t_til / G_eff[rows, k_ev], 0.0)
            term2 = np.where(delta_H < 0.5, m_row / G_eff[rows, k_ce], 0.0)
            k_risk = np.where(delta_H > 0.5, k_ev, k_ce)
            y_rr = term1 + term2 - cum_int[rows, k_risk]
            return rmst, y_rr, g_floor_rate

        h_ev = self._pred_h(Z_ev, self.ev_grid, self.ev_bundle)
        if t_norm is None or ev is None:
            rmst, _ = self._eval_survival_and_m(h_ev, np.zeros(0, dtype=np.float64))
            return rmst, None, 0.0

        t_arr = np.asarray(t_norm, dtype=np.float64)
        ev_arr = np.asarray(ev, dtype=np.int8)
        t_til = np.minimum(t_arr, 1.0)
        delta_H = ((ev_arr == 1) | (t_arr >= 1.0)).astype(np.float64)

        L = len(self.ce_grid)
        rmst, m_at_ce = self._eval_survival_and_m(
            h_ev, self.ce_grid, right_limit=False
        )
        _, m_row = self._eval_survival_and_m(
            h_ev, t_til, rowwise=True, right_limit=False
        )
        if L == 0:
            return rmst, np.where(delta_H > 0.5, t_til, m_row), 0.0

        h_ce = self._pred_h(
            Z_ev if Z_ce is None else Z_ce, self.ce_grid, self.ce_bundle, Z_pool=Z_pool_ce
        )  # (n, L)
        G_raw = np.ones((n, L + 1), dtype=np.float64)
        G_raw[:, 1:] = np.cumprod(1.0 - h_ce, axis=1)
        g_floor_rate = float(np.mean(G_raw[:, 1:] < self.eta_g))
        G_eff = np.maximum(G_raw, self.eta_g)

        increments = (m_at_ce * h_ce) / G_eff[:, 1:]  # (n, L)
        cum_int = np.zeros((n, L + 1), dtype=np.float64)
        cum_int[:, 1:] = np.cumsum(increments, axis=1)

        k_ev = np.searchsorted(self.ce_grid, t_til, side="left")
        k_ce = np.searchsorted(self.ce_grid, t_til, side="right")
        rows = np.arange(n, dtype=np.int64)
        term1 = np.where(delta_H > 0.5, t_til / G_eff[rows, k_ev], 0.0)
        term2 = np.where(delta_H < 0.5, m_row / G_eff[rows, k_ce], 0.0)
        k_risk = np.where(delta_H > 0.5, k_ev, k_ce)
        y_rr = term1 + term2 - cum_int[rows, k_risk]
        return rmst, y_rr, g_floor_rate

    def predict_mu_and_pseudo(
        self, bf: _BlockBundle, t_norm: np.ndarray | None = None, ev: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, float]:
        assert self.jb_t is not None and self.jb_ev is not None
        if t_norm is not None and ev is not None:
            t_norm = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
            at_h_p = t_norm >= 1.0 - 1e-12
            t_norm = np.where(at_h_p, 1.0, t_norm)
            ev = np.where(at_h_p, 0, np.asarray(ev, dtype=np.int8)).astype(np.int8)
        Z_ev = self._apply_z(bf, self.jb_t, self.jb_ev, self.adapter)
        Z_ce = (
            self._apply_z(bf, *self.ce_z_proj)
            if (self.ce_z_proj is not None and t_norm is not None and ev is not None)
            else Z_ev
        )
        pm = self.ce_bundle.get("pooled_model") if (t_norm is not None and ev is not None) else None
        Z_pool_ce = pm.transform_z(bf) if pm is not None else None
        pm_ev = self.ev_bundle.get("pooled_model")
        Z_pool_ev = pm_ev.transform_z(bf) if pm_ev is not None else None
        n = Z_ev.shape[0]
        k_max = max(len(self.ev_grid), len(self._build_ce_eval_grid()), 1)
        max_elems = 1_000_000
        if n == 0 or n * k_max <= max_elems:
            return self._predict_mu_and_pseudo_chunk(
                Z_ev, t_norm, ev, Z_ce=Z_ce, Z_pool_ce=Z_pool_ce, Z_pool_ev=Z_pool_ev
            )
        row_bs = max(16, max_elems // k_max)
        rmst_out = np.zeros(n, dtype=np.float64)
        y_out = np.zeros(n, dtype=np.float64) if (t_norm is not None and ev is not None) else None
        g_rate_acc = 0.0
        for i0 in range(0, n, row_bs):
            i1 = min(n, i0 + row_bs)
            t_sl = None if t_norm is None else t_norm[i0:i1]
            e_sl = None if ev is None else ev[i0:i1]
            zp_sl = None if Z_pool_ce is None else Z_pool_ce[i0:i1]
            zpe_sl = None if Z_pool_ev is None else Z_pool_ev[i0:i1]
            r_b, y_b, gr_b = self._predict_mu_and_pseudo_chunk(
                Z_ev[i0:i1], t_sl, e_sl, Z_ce=Z_ce[i0:i1], Z_pool_ce=zp_sl, Z_pool_ev=zpe_sl
            )
            rmst_out[i0:i1] = r_b
            if y_out is not None and y_b is not None:
                y_out[i0:i1] = y_b
            g_rate_acc += float(i1 - i0) * float(gr_b)
        return rmst_out, y_out, g_rate_acc / float(max(n, 1))

    def predict_g_at_t(self, bf: _BlockBundle, t_norm: np.ndarray) -> np.ndarray:
        """Predict left-limit censoring survival G(t_i^- | X_i) strictly OOF."""
        assert self.jb_t is not None and self.jb_ev is not None
        t_til = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
        t_til = np.where(t_til >= 1.0 - 1e-12, 1.0, t_til)
        Z_ev = self._apply_z(bf, self.jb_t, self.jb_ev, self.adapter)
        Z_ce = self._apply_z(bf, *self.ce_z_proj) if self.ce_z_proj is not None else Z_ev
        pm = self.ce_bundle.get("pooled_model")
        Z_pool_ce = pm.transform_z(bf) if pm is not None else None
        n = Z_ev.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.v34_exact_rmst:
            ce_grid_use = self._build_ce_eval_grid()
            L = len(ce_grid_use)
            if L == 0:
                return np.ones(n, dtype=np.float64)
            G_grid = self._eval_ce_mix_on_grid(Z_ce, ce_grid_use, Z_pool_ce=Z_pool_ce)
            G_raw = np.ones((n, L + 1), dtype=np.float64)
            G_raw[:, 1:] = G_grid
            G_eff = np.maximum(G_raw, self.eta_g)
            k_ev = np.searchsorted(ce_grid_use, t_til, side="left")
            return G_eff[np.arange(n, dtype=np.int64), k_ev]
        L = len(self.ce_grid)
        if L == 0:
            return np.ones(n, dtype=np.float64)
        h_ce = self._pred_h(Z_ce, self.ce_grid, self.ce_bundle, Z_pool=Z_pool_ce)
        G_raw = np.ones((n, L + 1), dtype=np.float64)
        G_raw[:, 1:] = np.cumprod(1.0 - h_ce, axis=1)
        G_eff = np.maximum(G_raw, self.eta_g)
        k_ev = np.searchsorted(self.ce_grid, t_til, side="left")
        return G_eff[np.arange(n, dtype=np.int64), k_ev]


class _PooledRMSTCensorModel:
    """Exact arm-swap-symmetric pooled censoring survival model G(u | X, A) across both arms.

    Shares statistical strength across arms under covariate-dependent informative censoring while
    allowing arm main effects and arm-by-covariate interactions ``[Z, s, s * Z_top8]`` with
    ``s = 2*A - 1``. Symmetrizing predictions over ``(+s, -s)`` guarantees exact bit-level
    treatment-swap invariance (``rmst_swap_max_err < 1e-12``) and exact post-horizon invariance.
    """

    def __init__(
        self,
        *,
        max_times: int = 100_000,
        seed: int = 0,
        v35_enhanced: bool = False,
        is_censor: bool = True,
        use_r9_nonlinear_screen: bool = False,
    ) -> None:
        self.v35_enhanced = bool(v35_enhanced)
        self.is_censor = bool(is_censor)
        self.use_r9_nonlinear_screen = bool(use_r9_nonlinear_screen)
        self.max_times = max(32, int(max_times))
        self.seed = int(seed)
        self.z_proj: tuple[ExactJointBlockRidgeModel, ExactJointBlockRidgeModel, _CanonicalFeatureAdapter] | None = None
        self.int_cols = np.zeros(0, dtype=np.int64)
        self.int_mu = np.zeros(0, dtype=np.float64)
        self.int_sd = np.ones(0, dtype=np.float64)
        self.ce_grid = np.zeros(0, dtype=np.float64)
        self.cox_pos: tuple[np.ndarray, np.ndarray | _ClippedBreslowCoefficients] | None = None
        self.cox_neg: tuple[np.ndarray, np.ndarray | _ClippedBreslowCoefficients] | None = None
        self.lgb_pos: dict[str, Any] | None = None
        self.lgb_neg: dict[str, Any] | None = None
        self.has_cox: bool = False
        self.has_lgb: bool = False

    def _make_design(self, Z: np.ndarray, s_vec: np.ndarray) -> np.ndarray:
        s_col = s_vec[:, None]
        if self.int_cols.size > 0:
            Zi = np.clip((Z[:, self.int_cols] - self.int_mu[None, :]) / self.int_sd[None, :], -6.0, 6.0)
            return np.hstack([Z, s_col, s_col * Zi])
        return np.hstack([Z, s_col])

    def fit(self, bf: _BlockBundle, a_bin: np.ndarray, t_norm: np.ndarray, ev: np.ndarray) -> _PooledRMSTCensorModel:
        n = bf.n_rows
        if n < 36:
            return self
        t_norm = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
        at_h_c = t_norm >= 1.0 - 1e-12
        t_norm = np.where(at_h_c, 1.0, t_norm)
        ev = np.where(at_h_c, 0, np.asarray(ev, dtype=np.int8)).astype(np.int8)
        helper = _ExactTimeRMSTArmModel(
            max_times=self.max_times,
            seed=self.seed,
            v34_exact_rmst=True,
            use_r9_nonlinear_screen=self.use_r9_nonlinear_screen,
        )
        grid = helper._extract_exact_grid(t_norm, ev, is_censor=self.is_censor)
        if len(grid) == 0:
            return self
        r_end, hit_r, hit_p, n_risk, d_sum = helper._event_counts_and_risk_compact(
            t_norm, ev, grid, is_censor=self.is_censor, include_zero=True
        )
        if int(np.sum(d_sum)) < 12:
            return self
        # Strictly A-independent projection & interaction column selection -> exact swap symmetry!
        self.z_proj = helper._fit_z(bf, t_norm, ev, is_censor=self.is_censor)
        Z = helper._apply_z(bf, *self.z_proj, is_train=True)
        if Z.shape[1] == 0:
            return self
        M1_ce, _ = helper._nelson_aalen_martingale_residuals(t_norm, ev, is_censor=self.is_censor)
        stds = np.std(Z, axis=0)
        valid_c = [j for j in range(Z.shape[1]) if float(stds[j]) > 1e-8]
        if valid_c:
            sc = _marginal_relevance_scores(Z, M1_ce) if float(np.std(M1_ce)) > 1e-12 else np.ones(Z.shape[1])
            keys = _canonical_col_keys(Z, sign_canonicalize=True)
            ord_c = sorted(valid_c, key=lambda j: (-round(float(sc[j]), 7), keys[j]))
            self.int_cols = np.asarray(ord_c[: min(8, len(ord_c))], dtype=np.int64)
            self.int_mu = np.mean(Z[:, self.int_cols], axis=0)
            self.int_sd = np.maximum(np.std(Z[:, self.int_cols] - self.int_mu[None, :], axis=0), 1e-8)

        self.ce_grid = grid
        s_all = np.where(np.asarray(a_bin, dtype=np.float64) >= 0.5, 1.0, -1.0)
        X_pos = self._make_design(Z, s_all)
        X_neg = self._make_design(Z, -s_all)
        # Breslow L2 partial likelihood is algebraically exact-symmetric under s -> -s;
        # LGB trees (and event Cox) are symmetrized across (+s, -s) for bit-exact symmetry.
        cox_lam = 16.0 if ((not self.is_censor) and self.use_r9_nonlinear_screen) else 4.0
        self.cox_pos = helper._fit_breslow_beta_compact(
            X_pos, r_end, hit_r, hit_p, n_risk, d_sum, None, cox_lam, preserve_clipping=self.v35_enhanced
        )
        self.cox_neg = (
            helper._fit_breslow_beta_compact(
                X_neg, r_end, hit_r, hit_p, n_risk, d_sum, None, cox_lam, preserve_clipping=self.v35_enhanced
            )
            if (not self.is_censor)
            else None
        )
        self.has_cox = True
        self.lgb_pos = helper._fit_lgb_discrete_hazard(
            X_pos, t_norm, ev, is_censor=self.is_censor, seed=self.seed + 811,
            use_r9_nonlinear_screen=False,
        )
        self.lgb_neg = helper._fit_lgb_discrete_hazard(
            X_neg, t_norm, ev, is_censor=self.is_censor, seed=self.seed + 811,
            use_r9_nonlinear_screen=False,
        )
        self.has_lgb = bool(self.lgb_pos is not None and self.lgb_neg is not None)
        return self

    def transform_z(self, bf: _BlockBundle) -> np.ndarray | None:
        if self.z_proj is None:
            return None
        return _ExactTimeRMSTArmModel._apply_z(bf, *self.z_proj)

    def predict_surv_from_z(
        self,
        Z: np.ndarray,
        checkpoints: np.ndarray,
        *,
        arm_sign: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        n = Z.shape[0]
        if n == 0 or len(checkpoints) == 0:
            return None, None
        s_pos = np.full(n, float(arm_sign), dtype=np.float64)
        X_pos = self._make_design(Z, s_pos)
        X_neg = self._make_design(Z, -s_pos)
        S_cox: np.ndarray | None = None
        if self.has_cox and self.cox_pos is not None:
            S1 = _ExactTimeRMSTArmModel._eval_breslow_at_checkpoints_chunked(
                X_pos, self.ce_grid, self.cox_pos[0], self.cox_pos[1], False, checkpoints
            )
            if self.cox_neg is not None:
                S2 = _ExactTimeRMSTArmModel._eval_breslow_at_checkpoints_chunked(
                    X_neg, self.ce_grid, self.cox_neg[0], self.cox_neg[1], False, checkpoints
                )
                S_cox = np.clip(0.5 * (S1 + S2), 1e-8, 1.0)
            else:
                S_cox = np.clip(S1, 1e-8, 1.0)
        S_lgb: np.ndarray | None = None
        if self.has_lgb and self.lgb_pos is not None and self.lgb_neg is not None:
            L1 = _ExactTimeRMSTArmModel._eval_lgb_surv_at_times(X_pos, self.lgb_pos, checkpoints, rowwise=False)
            L2 = _ExactTimeRMSTArmModel._eval_lgb_surv_at_times(X_neg, self.lgb_neg, checkpoints, rowwise=False)
            S_lgb = np.clip(0.5 * (L1 + L2), 1e-8, 1.0)
        return S_cox, S_lgb

    def predict_surv_and_tail_int_from_z(
        self,
        Z: np.ndarray,
        eval_times: np.ndarray,
        *,
        arm_sign: float,
        rowwise: bool = False,
        right_limit: bool = True,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ]:
        """Exact step (pooled Cox) and analytical piecewise-exp (pooled LGB) RMST & tail integrals."""
        n = Z.shape[0]
        u_arr = np.clip(np.asarray(eval_times, dtype=np.float64), 0.0, 1.0)
        if n == 0:
            z1 = np.zeros(0, dtype=np.float64)
            z2 = np.zeros(0, dtype=np.float64) if rowwise else np.zeros((0, len(u_arr)), dtype=np.float64)
            return ((z1, z2, z2) if self.has_cox else None), ((z1, z2, z2) if self.has_lgb else None)
        s_pos = np.full(n, float(arm_sign), dtype=np.float64)
        X_pos = self._make_design(Z, s_pos)
        X_neg = self._make_design(Z, -s_pos)

        cox_res: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if self.has_cox and self.cox_pos is not None:
            K = len(self.ce_grid)
            if K == 0:
                rmst_c = np.ones(n, dtype=np.float64)
                if u_arr.size == 0:
                    s_c = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
                    i_c = s_c.copy()
                elif rowwise:
                    s_c = np.ones(n, dtype=np.float64)
                    i_c = np.maximum(1.0 - u_arr, 0.0)
                else:
                    s_c = np.ones((n, len(u_arr)), dtype=np.float64)
                    i_c = np.broadcast_to(np.maximum(1.0 - u_arr, 0.0)[None, :], (n, len(u_arr))).copy()
                cox_res = (rmst_c, s_c, i_c)
            else:
                S_all = np.ones((n, K + 1), dtype=np.float64)
                h1 = _ExactTimeRMSTArmModel._pred_breslow_h(
                    X_pos, self.ce_grid, self.cox_pos[0], self.cox_pos[1], False
                )
                S1 = np.cumprod(1.0 - h1, axis=1)
                if self.cox_neg is not None:
                    h2 = _ExactTimeRMSTArmModel._pred_breslow_h(
                        X_neg, self.ce_grid, self.cox_neg[0], self.cox_neg[1], False
                    )
                    S_all[:, 1:] = 0.5 * (S1 + np.cumprod(1.0 - h2, axis=1))
                else:
                    S_all[:, 1:] = S1
                pts = np.concatenate([[0.0], self.ce_grid, [1.0]])
                dt = np.diff(pts)
                seg_areas = S_all * dt[None, :]
                tail_int = np.zeros((n, K + 2), dtype=np.float64)
                tail_int[:, : K + 1] = np.cumsum(seg_areas[:, ::-1], axis=1)[:, ::-1]
                rmst_c = tail_int[:, 0]
                if u_arr.size == 0:
                    s_c = np.zeros(n, dtype=np.float64) if rowwise else np.zeros((n, 0), dtype=np.float64)
                    i_c = s_c.copy()
                else:
                    side = "right" if right_limit else "left"
                    idx = np.searchsorted(self.ce_grid, u_arr, side=side)
                    next_t = pts[idx + 1]
                    if rowwise:
                        rows = np.arange(n, dtype=np.int64)
                        s_c = S_all[rows, idx]
                        i_c = s_c * (next_t - u_arr) + tail_int[rows, idx + 1]
                    else:
                        s_c = S_all[:, idx]
                        i_c = s_c * (next_t - u_arr)[None, :] + tail_int[:, idx + 1]
                cox_res = (rmst_c, s_c, i_c)

        lgb_res: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if self.has_lgb and self.lgb_pos is not None and self.lgb_neg is not None:
            r1, s1, i1 = _ExactTimeRMSTArmModel._eval_lgb_surv_and_tail_int(
                X_pos, self.lgb_pos, u_arr, rowwise=rowwise
            )
            r2, s2, i2 = _ExactTimeRMSTArmModel._eval_lgb_surv_and_tail_int(
                X_neg, self.lgb_neg, u_arr, rowwise=rowwise
            )
            lgb_res = (0.5 * (r1 + r2), 0.5 * (s1 + s2), 0.5 * (i1 + i2))
        return cox_res, lgb_res

    def predict_surv_at_checkpoints(
        self,
        bf: _BlockBundle,
        checkpoints: np.ndarray,
        *,
        arm_sign: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        Z = self.transform_z(bf)
        if Z is None:
            return None, None
        return self.predict_surv_from_z(Z, checkpoints, arm_sign=arm_sign)


def _fit_rmst_arm_pair_v34(
    bf_fit: _BlockBundle,
    a_fit: np.ndarray,
    t_fit: np.ndarray,
    ev_fit: np.ndarray,
    loc_folds_fit: np.ndarray | None,
    *,
    max_times: int,
    seed: int,
    v34_exact_rmst: bool = True,
    use_pooled_ce: bool = True,
    v35_enhanced: bool = False,
    use_r9_nonlinear_screen: bool = False,
) -> tuple[_ExactTimeRMSTArmModel, _ExactTimeRMSTArmModel]:
    """Fit arm-0 and arm-1 exact-time RMST models with optional swap-symmetric pooled censoring."""
    a_arr = np.asarray(a_fit, dtype=np.float64)
    loc0 = np.where(a_arr < 0.5)[0]
    loc1 = np.where(a_arr >= 0.5)[0]
    if loc_folds_fit is not None:
        f0 = np.asarray(loc_folds_fit[loc0], dtype=np.int64)
        f1 = np.asarray(loc_folds_fit[loc1], dtype=np.int64)
    else:
        f0 = np.arange(len(loc0), dtype=np.int64) % 2
        f1 = np.arange(len(loc1), dtype=np.int64) % 2

    p0_ctx: dict[str, Any] | None = None
    p1_ctx: dict[str, Any] | None = None
    ev0_ctx: dict[str, Any] | None = None
    ev1_ctx: dict[str, Any] | None = None
    if v34_exact_rmst and use_pooled_ce and bf_fit.n_rows >= 48 and len(loc0) >= 16 and len(loc1) >= 16:
        cv_all = np.zeros(bf_fit.n_rows, dtype=np.int64)
        cv_all[loc0] = f0 % 2
        cv_all[loc1] = f1 % 2
        oof_models: dict[int, _PooledRMSTCensorModel] = {}
        for ik in (0, 1):
            itr_p = np.where(cv_all != ik)[0]
            if len(itr_p) >= 36:
                pm_ik = _PooledRMSTCensorModel(
                    max_times=max_times, seed=seed + 613 + ik * 7, v35_enhanced=v35_enhanced
                ).fit(
                    bf_fit.slice_rows(itr_p), a_arr[itr_p], t_fit[itr_p], ev_fit[itr_p]
                )
                if pm_ik.has_cox or pm_ik.has_lgb:
                    oof_models[ik] = pm_ik
        pm_ref = _PooledRMSTCensorModel(
            max_times=max_times, seed=seed + 641, v35_enhanced=v35_enhanced
        ).fit(
            bf_fit, a_arr, t_fit, ev_fit
        )
        if oof_models and (pm_ref.has_cox or pm_ref.has_lgb):
            p0_ctx = {"oof_models": oof_models, "refit_model": pm_ref, "arm_sign": -1.0}
            p1_ctx = {"oof_models": oof_models, "refit_model": pm_ref, "arm_sign": 1.0}

        if use_r9_nonlinear_screen:
            oof_ev_models: dict[int, _PooledRMSTCensorModel] = {}
            for ik in (0, 1):
                itr_p = np.where(cv_all != ik)[0]
                if len(itr_p) >= 36:
                    pev_ik = _PooledRMSTCensorModel(
                        max_times=max_times,
                        seed=seed + 673 + ik * 7,
                        v35_enhanced=v35_enhanced,
                        is_censor=False,
                        use_r9_nonlinear_screen=True,
                    ).fit(bf_fit.slice_rows(itr_p), a_arr[itr_p], t_fit[itr_p], ev_fit[itr_p])
                    if pev_ik.has_cox or pev_ik.has_lgb:
                        oof_ev_models[ik] = pev_ik
            pev_ref = _PooledRMSTCensorModel(
                max_times=max_times,
                seed=seed + 697,
                v35_enhanced=v35_enhanced,
                is_censor=False,
                use_r9_nonlinear_screen=True,
            ).fit(bf_fit, a_arr, t_fit, ev_fit)
            if oof_ev_models and (pev_ref.has_cox or pev_ref.has_lgb):
                ev0_ctx = {"oof_models": oof_ev_models, "refit_model": pev_ref, "arm_sign": -1.0}
                ev1_ctx = {"oof_models": oof_ev_models, "refit_model": pev_ref, "arm_sign": 1.0}

    s0 = _ExactTimeRMSTArmModel(
        max_times=max_times, seed=seed, v34_exact_rmst=v34_exact_rmst, fast_subfold=not use_pooled_ce,
        v35_enhanced=v35_enhanced, use_r9_nonlinear_screen=use_r9_nonlinear_screen,
    ).fit(bf_fit.slice_rows(loc0), t_fit[loc0], ev_fit[loc0], f0, pooled_ce_ctx=p0_ctx, pooled_ev_ctx=ev0_ctx)
    s1 = _ExactTimeRMSTArmModel(
        max_times=max_times, seed=seed, v34_exact_rmst=v34_exact_rmst, fast_subfold=not use_pooled_ce,
        v35_enhanced=v35_enhanced, use_r9_nonlinear_screen=use_r9_nonlinear_screen,
    ).fit(bf_fit.slice_rows(loc1), t_fit[loc1], ev_fit[loc1], f1, pooled_ce_ctx=p1_ctx, pooled_ev_ctx=ev1_ctx)
    return s0, s1


# ---------------------------------------------------------------------------
# 7. Exact TMLE, Boundary-Aware Rare-Event Variance & Balance Diagnostics (§2.1)
# ---------------------------------------------------------------------------


def _rmst_target_masses(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted distances to the two endpoints, retaining small deficits from one."""
    return math.fsum(w * y), math.fsum(w * (1.0 - y))


def _target_rmst_arm_v35(
    eta: np.ndarray, mask: np.ndarray, y: np.ndarray, w: np.ndarray, eps_bound: float,
) -> tuple[float, np.ndarray, float, bool]:
    """Solve an interior logit-intercept score or take the appropriate endpoint limit."""
    n = len(eta)
    low, high = _rmst_target_masses(y, w)
    if min(low, high) <= 0.0:
        # For an impossible score the nearest achievable weighted mean is
        # the endpoint. Keep the actual score discrepancy visible.
        value = 0.0 if low <= 0.0 else 1.0
        return value, np.full_like(eta, value), abs(min(low, high)) / n, True

    # Solve for the smaller of the weighted mean and its complement. This
    # preserves deficits that would vanish on subtracting a rounded mean
    # from one. The log scale also covers very small positive time ratios.
    flip = high < low
    offset = -eta[mask] if flip else eta[mask]
    log_target = math.log(min(low, high))
    target_logit = log_target - math.log(max(low, high))
    log_w = np.log(w)

    def score(shift: float) -> float:
        return float(logsumexp(log_w - np.logaddexp(0.0, -offset - shift))) - log_target

    # All fitted probabilities lie below the target at the left endpoint
    # and above it at the right. The one-logit padding avoids rounded ties.
    lo = target_logit - float(np.max(offset)) - 1.0
    hi = target_logit - float(np.min(offset)) + 1.0
    shift = float(brentq(score, lo, hi, xtol=1e-13, rtol=1e-15))
    linear = eta - shift if flip else eta + shift
    tail = np.exp(-np.logaddexp(0.0, np.abs(linear)))
    mu_star = np.where(linear > 0.0, 1.0 - tail, tail)
    psi = math.fsum(mu_star) / n
    if psi > 0.5:
        psi = 1.0 - math.fsum(1.0 - mu_star) / n
    score_res = abs(math.fsum(w * (y - mu_star[mask]))) / n
    boundary = abs(shift) >= float(eps_bound) - 1e-9 or score_res > 1e-6
    return psi, mu_star, score_res, boundary


def _tmle_arm_exact(
    y: np.ndarray,
    a_ind: np.ndarray,
    mu_init: np.ndarray,
    e_arm: np.ndarray,
    *,
    outcome_type: str,
    eps_bound: float = 20.0,
    post_clip_residual: bool = False,
    v35_enhanced: bool = False,
) -> tuple[float, np.ndarray, float, bool]:
    """TMLE arm update. V3.5 RMST retains eps_bound as a diagnostic threshold."""
    n = len(y)
    mask = a_ind > 0.5
    if not np.any(mask):
        return float(np.mean(mu_init)), mu_init.copy(), 0.0, True

    w = 1.0 / np.clip(e_arm[mask], 1e-4, 1.0)
    if outcome_type == "continuous":
        eps = float(np.sum(w * (y[mask] - mu_init[mask])) / np.sum(w))
        mu_star = mu_init + eps
        score_res = float(abs(np.sum(w * (y[mask] - mu_star[mask])) / max(n, 1)))
        return float(np.mean(mu_star)), mu_star, score_res, False

    mu_c = np.clip(mu_init, 1e-6, 1.0 - 1e-6)
    eta = logit(mu_c)
    eta_m, y_m = eta[mask], y[mask]
    if v35_enhanced and outcome_type == "rmst":
        return _target_rmst_arm_v35(eta, mask, y_m, w, eps_bound)
    y_bar_w = float(np.sum(w * y_m) / np.sum(w))

    # For unclipped RMST pseudo-outcomes, weighted arm mean could rarely exit (0, 1)
    if outcome_type == "rmst" and not (1e-6 < y_bar_w < 1.0 - 1e-6):
        eps_lin = float(np.sum(w * (y_m - mu_c[mask])) / np.sum(w))
        mu_star = mu_c + eps_lin
        if post_clip_residual:
            mu_clipped = np.clip(mu_star, 0.0, 1.0)
            score_res = float(abs(np.sum(w * (y_m - mu_clipped[mask])) / max(n, 1)))
            return float(np.mean(mu_clipped)), mu_clipped, score_res, True
        score_res = float(abs(np.sum(w * (y_m - mu_star[mask])) / max(n, 1)))
        return float(np.clip(np.mean(mu_star), 0.0, 1.0)), np.clip(mu_star, 0.0, 1.0), score_res, True

    lo, hi = -float(eps_bound), float(eps_bound)

    def f_score(ep: float) -> float:
        return float(np.sum(w * (expit(np.clip(eta_m + ep, -40.0, 40.0)) - y_m)))

    f_lo, f_hi = f_score(lo), f_score(hi)
    boundary_hit = False
    if f_lo >= 0.0:
        eps, boundary_hit = lo, True
    elif f_hi <= 0.0:
        eps, boundary_hit = hi, True
    else:
        try:
            eps = float(brentq(f_score, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=100))
        except ValueError:
            eps = 0.0
            for _ in range(50):
                p = expit(np.clip(eta_m + eps, -40.0, 40.0))
                f_v = float(np.sum(w * (p - y_m)))
                if abs(f_v) < 1e-12:
                    break
                df_v = float(np.sum(w * p * (1.0 - p)))
                if f_v > 0.0:
                    hi = eps
                else:
                    lo = eps
                cand = eps - f_v / df_v if df_v > 1e-14 else 0.5 * (lo + hi)
                eps = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        if eps <= -float(eps_bound) + 1e-9 or eps >= float(eps_bound) - 1e-9:
            boundary_hit = True

    mu_star = np.clip(expit(np.clip(eta + eps, -40.0, 40.0)), 0.0, 1.0)
    score_res = float(abs(np.sum(w * (y_m - mu_star[mask])) / max(n, 1)))
    if score_res > 1e-6:
        boundary_hit = True
    return float(np.mean(mu_star)), mu_star, score_res, boundary_hit


def _newcombe_wilson_se_floor(
    p0: float, n_eff_0: float, p1: float, n_eff_1: float, *, z: float = _Z_975
) -> float:
    """Exact textbook Newcombe (1998) Method-10 Wilson score interval SE floor for p1 - p0."""
    z2 = z * z

    def _wilson(p_hat: float, n_eff: float) -> tuple[float, float]:
        ne = max(float(n_eff), 1.0)
        ph = float(np.clip(p_hat, 0.0, 1.0))
        denom = 1.0 + z2 / ne
        center = (ph + 0.5 * z2 / ne) / denom
        half = (z / denom) * math.sqrt(max(ph * (1.0 - ph) / ne + 0.25 * z2 / (ne * ne), 0.0))
        return max(0.0, center - half), min(1.0, center + half)

    l0, u0 = _wilson(p0, n_eff_0)
    l1, u1 = _wilson(p1, n_eff_1)
    d_lo = math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    d_hi = math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return float(max(d_lo, d_hi) / z)


def _target_linearization(
    a: np.ndarray,
    y: np.ndarray,
    weight0: np.ndarray,
    weight1: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    *,
    bounded: bool,
    boundary: bool,
) -> dict[str, float | None]:
    """Sensitivity of an interior pooled update, freezing fitted functions.

    This empirical-law derivative re-solves the two final scalar scores
    only. It omits first-stage uncertainty and bias, and is not substituted
    for the population influence function in the reported interval.
    """
    unavailable: dict[str, float | None] = {"se_fixed_target": None, "target_factor0": None, "target_factor1": None}
    if boundary or len(y) < 2:
        return unavailable
    factors = []
    values = mu1 - mu0
    for arm, mu, weight in ((0, mu0, weight0), (1, mu1, weight1)):
        h = weight * (a == arm)
        d = mu * (1.0 - mu) if bounded else np.ones_like(mu)
        denom = float(np.sum(h * d))
        if not denom > 0.0 or not np.isfinite(denom):
            return unavailable
        factor = float(np.sum(d)) / denom
        if not np.isfinite(factor):
            return unavailable
        factors.append(factor)
        values = values + (2 * arm - 1) * factor * h * (y - mu)
    se = float(np.std(values - values[0], ddof=1)) / math.sqrt(len(values))
    if not np.isfinite(se):
        return unavailable
    return {"se_fixed_target": se, "target_factor0": factors[0], "target_factor1": factors[1]}


def _honest_tmle_ate_and_ci(
    A: np.ndarray,
    Y: np.ndarray,
    e_oof: np.ndarray,
    mu0_oof: np.ndarray,
    mu1_oof: np.ndarray,
    folds: np.ndarray,
    *,
    outcome_type: str,
    eta_clip: float,
    post_clip_residual: bool = False,
    use_newcombe_wilson_floor: bool = False,
    t_norm_ctx: np.ndarray | None = None,
    ev_ctx: np.ndarray | None = None,
    use_rmst_boundary_floor: bool = False,
    alpha0_oof: np.ndarray | None = None,
    alpha1_oof: np.ndarray | None = None,
    relative_continuous: bool = False,
    report_target_sensitivity: bool = False,
    v35_enhanced: bool = False,
) -> dict[str, Any]:
    """Cross-fitted exact TMLE ATE + separate raw SE / t_crit + binary rare-event floor."""
    n = len(A)
    use_riesz = bool(
        alpha0_oof is not None
        and alpha1_oof is not None
        and len(alpha0_oof) == n
        and len(alpha1_oof) == n
        and np.all(np.isfinite(alpha0_oof))
        and np.all(np.isfinite(alpha1_oof))
    )
    if use_riesz:
        assert alpha0_oof is not None and alpha1_oof is not None
        a_max_r = min(1.0 / max(eta_clip, 1e-4), 50.0)
        al0 = np.clip(np.asarray(alpha0_oof, dtype=np.float64), 1.0, a_max_r)
        al1 = np.clip(np.asarray(alpha1_oof, dtype=np.float64), 1.0, a_max_r)
        e0_tmle = np.clip(1.0 / al0, 1e-4, 1.0)
        e1_tmle = np.clip(1.0 / al1, 1e-4, 1.0)
    else:
        e1_tmle = e_oof
        e0_tmle = 1.0 - e_oof
        al1 = 1.0 / np.clip(e1_tmle, 1e-4, 1.0)
        al0 = 1.0 / np.clip(e0_tmle, 1e-4, 1.0)

    psi1, mu1_s, res1, bhit1 = _tmle_arm_exact(
        Y, A, mu1_oof, e1_tmle, outcome_type=outcome_type, post_clip_residual=post_clip_residual,
        v35_enhanced=v35_enhanced,
    )
    psi0, mu0_s, res0, bhit0 = _tmle_arm_exact(
        Y, 1.0 - A, mu0_oof, e0_tmle, outcome_type=outcome_type, post_clip_residual=post_clip_residual,
        v35_enhanced=v35_enhanced,
    )
    ate = psi1 - psi0
    infeasible = bool((bhit0 or bhit1) and max(res0, res1) > 1e-6)
    if v35_enhanced and outcome_type == "rmst" and (bhit0 or bhit1):
        # Distinguish an impossible target from an exact endpoint or a
        # finite root beyond the former shift limit, even for small excesses.
        for hit, mask, arm_e in ((bhit0, A < 0.5, e0_tmle), (bhit1, A > 0.5, e1_tmle)):
            if hit:
                w = 1.0 / np.clip(arm_e[mask], 1e-4, 1.0)
                if min(_rmst_target_masses(Y[mask], w)) < 0.0:
                    infeasible = True

    phi_i = (mu1_s - mu0_s) + (A * al1) * (Y - mu1_s) - ((1.0 - A) * al0) * (Y - mu0_s)
    # For continuous V3.5 outcomes the influence function is in the
    # original units. Absolute thresholds on its variance and fourth
    # moment would change the interval under a mere change of units.
    scaled = relative_continuous and outcome_type == "continuous"
    unit = 1.0
    if scaled:
        shifted = phi_i - phi_i[0]
        z_i = shifted - float(np.mean(shifted))
        unit = float(np.max(np.abs(z_i)))
        if unit > 0:
            z_i = z_i / unit
        fold_values = z_i
    else:
        z_i = phi_i - float(np.mean(phi_i))
        fold_values = phi_i
    v_eif = float(np.sum(z_i * z_i)) / max(n * (n - 1), 1)
    uniq = np.unique(folds)
    v_fold = (
        float(np.var([float(np.mean(fold_values[folds == k])) for k in uniq], ddof=1)) / len(uniq)
        if len(uniq) >= 2
        else 0.0
    )

    # Binary boundary-aware rare-event variance floor per sparse arm
    sparse_warning = False
    v_floor_total = 0.0
    v_eif_adj = v_eif
    if outcome_type == "binary":
        if use_newcombe_wilson_floor:
            arm_info: dict[int, tuple[float, float, float, float]] = {}
            any_sparse = False
            for arm_val, al_a, mu_a_s in ((0, al0, mu0_s), (1, al1, mu1_s)):
                m_a = (A < 0.5) if arm_val == 0 else (A >= 0.5)
                n_a = int(np.sum(m_a))
                if n_a <= 0:
                    arm_info[arm_val] = (0.5, 1.0, 0.0, 0.0)
                    any_sparse = True
                    continue
                k_a = float(np.sum(Y[m_a]))
                w_a = al_a[m_a]
                n_eff_a = min(float(n_a), max(1.0, float((np.sum(w_a) ** 2) / max(float(np.sum(w_a * w_a)), 1e-12))))
                p_hat_a = float(np.clip(float(np.sum(w_a * Y[m_a]) / max(float(np.sum(w_a)), 1e-12)), 0.0, 1.0))
                resid_a = (Y[m_a] - mu_a_s[m_a]) * w_a
                v_resid_a = float(np.sum(resid_a * resid_a)) / max(n * (n - 1), 1)
                if min(k_a, float(n_a) - k_a) < 5.0:
                    any_sparse = True
                arm_info[arm_val] = (p_hat_a, n_eff_a, k_a, v_resid_a)
            if any_sparse or v_eif < 1e-10:
                sparse_warning = True
                se_nw = _newcombe_wilson_se_floor(
                    arm_info[0][0], arm_info[0][1], arm_info[1][0], arm_info[1][1]
                )
                v_floor_total = se_nw * se_nw
                v_eif_adj = max(v_eif, v_floor_total)
        else:
            for arm_val, al_a, mu_a_s in ((0, al0, mu0_s), (1, al1, mu1_s)):
                m_a = (A < 0.5) if arm_val == 0 else (A >= 0.5)
                n_a = int(np.sum(m_a))
                if n_a <= 0:
                    continue
                k_a = float(np.sum(Y[m_a]))
                p_j = (k_a + 0.5) / (float(n_a) + 1.0)
                w_a = al_a[m_a]
                n_eff_a = max(1.0, float((np.sum(w_a) ** 2) / max(float(np.sum(w_a * w_a)), 1e-12)))
                # Jeffreys boundary variance floor (effective-sample-size adjusted)
                v_arm_floor = max(p_j * (1.0 - p_j) / float(n_a), p_j * (1.0 - p_j) / n_eff_a)
                # Arm empirical residual variance contribution to V_EIF
                resid_a = (Y[m_a] - mu_a_s[m_a]) * w_a
                v_resid_a = float(np.sum(resid_a * resid_a)) / max(n * (n - 1), 1)
                is_sparse_arm = min(k_a, float(n_a) - k_a) < 5.0
                if is_sparse_arm:
                    sparse_warning = True
                    v_floor_total += v_arm_floor
                    if v_resid_a < v_arm_floor:
                        v_eif_adj += v_arm_floor - v_resid_a
                elif v_eif < 1e-10 and v_resid_a < v_arm_floor:
                    sparse_warning = True
                    v_floor_total += v_arm_floor
                    v_eif_adj += v_arm_floor - v_resid_a
    elif outcome_type == "rmst" and use_rmst_boundary_floor:
        arm_info_r: dict[int, tuple[float, float]] = {}
        any_sparse_r = False
        for arm_val, al_a, psi_a in ((0, al0, psi0), (1, al1, psi1)):
            m_a = (A < 0.5) if arm_val == 0 else (A >= 0.5)
            n_a = int(np.sum(m_a))
            if n_a <= 0:
                arm_info_r[arm_val] = (0.5, 1.0)
                any_sparse_r = True
                continue
            if ev_ctx is not None and t_norm_ctx is not None:
                k_ev_a = float(np.sum((ev_ctx[m_a] == 1) & (t_norm_ctx[m_a] < 1.0 - 1e-12)))
                m_obs_a = m_a & ((ev_ctx == 1) | (t_norm_ctx >= 1.0 - 1e-12))
            else:
                k_ev_a = 0.0 if v_eif < 1e-10 else 10.0
                m_obs_a = m_a
            n_obs_a = int(np.sum(m_obs_a))
            if n_obs_a <= 0:
                n_eff_a = 1.0
                any_sparse_r = True
            else:
                w_obs = al_a[m_obs_a]
                n_eff_a = min(
                    float(n_obs_a),
                    max(1.0, float((np.sum(w_obs) ** 2) / max(float(np.sum(w_obs * w_obs)), 1e-12))),
                )
            if k_ev_a < 5.0 or n_obs_a < 5:
                any_sparse_r = True
            arm_info_r[arm_val] = (float(np.clip(psi_a, 0.0, 1.0)), n_eff_a)
        if any_sparse_r or v_eif < 1e-10:
            sparse_warning = True
            se_nw_r = _newcombe_wilson_se_floor(
                arm_info_r[0][0], arm_info_r[0][1], arm_info_r[1][0], arm_info_r[1][1]
            )
            v_floor_total = se_nw_r * se_nw_r
            v_eif_adj = max(v_eif, v_floor_total)

    zero_influence = bool(scaled and unit == 0.0)
    if zero_influence:
        # A constant empirical influence has no observed dispersion. Do
        # not create spurious precision or uncertainty in arbitrary units.
        sparse_warning = True
    v_ate = max(v_eif_adj, v_fold, v_floor_total, 0.0 if scaled else 1e-12)
    se_raw = unit * math.sqrt(v_ate)

    w_ipw = A * al1 + (1.0 - A) * al0
    nu_ipw = float((np.sum(w_ipw) ** 2) / max(float(np.sum(w_ipw * w_ipw)), 1e-12))
    m0_arm = A < 0.5
    m1_arm = A >= 0.5
    al0_arm = al0[m0_arm]
    al1_arm = al1[m1_arm]
    riesz_ess_arm0_within = (
        float((np.sum(al0_arm) ** 2) / max(float(np.sum(al0_arm * al0_arm)), 1e-12))
        if al0_arm.size > 0
        else 0.0
    )
    riesz_ess_arm1_within = (
        float((np.sum(al1_arm) ** 2) / max(float(np.sum(al1_arm * al1_arm)), 1e-12))
        if al1_arm.size > 0
        else 0.0
    )
    riesz_bal_res0 = float(np.mean((1.0 - A) * al0) - 1.0)
    riesz_bal_res1 = float(np.mean(A * al1) - 1.0)
    inv_sum_dev = np.abs(1.0 / np.maximum(al0, 1e-6) + 1.0 / np.maximum(al1, 1e-6) - 1.0)
    riesz_sum_inv_med_dev = float(np.median(inv_sum_dev)) if inv_sum_dev.size > 0 else 0.0
    riesz_sum_inv_max_dev = float(np.max(inv_sum_dev)) if inv_sum_dev.size > 0 else 0.0
    sensitivity = (
        _target_linearization(
            A, Y, al0, al1, mu0_s, mu1_s,
            bounded=outcome_type != "continuous", boundary=bhit0 or bhit1,
        )
        if report_target_sensitivity else {}
    )
    z2s = float(np.sum(z_i * z_i))
    if z2s > 1e-14:
        nu_if = 3.0 * (z2s * z2s) / max(float(np.sum(z_i**4)), 1e-18) - 1.0
    else:
        nu_if = float(max(n - 1, 4))
    nu_eff = float(np.clip(min(nu_ipw - 2.0, nu_if), 4.0, max(float(n - 1), 4.0)))
    t_crit = float(sp_stats.t.ppf(0.975, df=nu_eff))
    ess_ate = 4.0 * float(n) / max(float(np.mean(al0 + al1)), 4.0)
    clip_rate = float(np.mean((e_oof <= eta_clip + 1e-9) | (e_oof >= 1.0 - eta_clip - 1e-9)))
    max_ipw = float(np.max(w_ipw))

    return {
        "psi0": psi0,
        "psi1": psi1,
        "ate": ate,
        "ate_se_raw": se_raw,
        "t_crit": t_crit,
        "nu_eff": nu_eff,
        "nu_ipw": nu_ipw,
        "ess_ate": ess_ate,
        "ess_ate_harmonic_diag": ess_ate,
        "ess_ate_note": "harmonic_form_diagnostic_not_exact_when_inv_al0_plus_inv_al1_neq_1",
        "riesz_ess_arm0_within": riesz_ess_arm0_within,
        "riesz_ess_arm1_within": riesz_ess_arm1_within,
        "riesz_balance_residual_arm0": riesz_bal_res0,
        "riesz_balance_residual_arm1": riesz_bal_res1,
        "riesz_sum_inv_median_dev": riesz_sum_inv_med_dev,
        "riesz_sum_inv_max_dev": riesz_sum_inv_max_dev,
        "ci_low": ate - t_crit * se_raw,
        "ci_high": ate + t_crit * se_raw,
        "se_eif_raw": unit * math.sqrt(max(v_eif, 0.0)),
        "se_fold_raw": unit * math.sqrt(max(v_fold, 0.0)),
        "zero_influence_warning": zero_influence,
        **sensitivity,
        "se_boundary_floor_raw": math.sqrt(max(v_floor_total, 0.0)),
        "sparse_outcome_warning": sparse_warning,
        "tmle_score_residual": max(res0, res1),
        "tmle_boundary_hit": bool(bhit0 or bhit1),
        "tmle_boundary_infeasible": infeasible,
        "propensity_clip_rate": clip_rate,
        "max_ipw_weight": max_ipw,
        "phi_i": phi_i,
    }


def _compute_weighted_balance_diagnostics(
    X_ctx: np.ndarray | None, A: np.ndarray, e_oof: np.ndarray
) -> dict[str, float]:
    """Weighted linear and nonlinear standardized mean difference diagnostics."""
    if X_ctx is None or X_ctx.ndim != 2 or X_ctx.shape[1] == 0 or len(A) < 4:
        return {"max_std_mean_diff_linear": 0.0, "max_std_mean_diff_nonlinear": 0.0}
    X = np.asarray(X_ctx, dtype=np.float64)
    X = np.where(np.isfinite(X), X, 0.0)
    m0, m1 = A < 0.5, A >= 0.5
    if not np.any(m0) or not np.any(m1):
        return {"max_std_mean_diff_linear": 0.0, "max_std_mean_diff_nonlinear": 0.0}
    w0 = 1.0 / np.clip(1.0 - e_oof[m0], 1e-4, 1.0)
    w1 = 1.0 / np.clip(e_oof[m1], 1e-4, 1.0)
    w0 /= max(float(np.sum(w0)), 1e-12)
    w1 /= max(float(np.sum(w1)), 1e-12)

    def _max_smd(M: np.ndarray) -> float:
        if M.shape[1] == 0:
            return 0.0
        sd = np.std(M, axis=0)
        ok = sd > 1e-8
        if not np.any(ok):
            return 0.0
        mu0_w = w0 @ M[m0][:, ok]
        mu1_w = w1 @ M[m1][:, ok]
        return float(np.max(np.abs(mu1_w - mu0_w) / sd[ok]))

    smd_lin = _max_smd(X)

    # Nonlinear test basis: squares, pairwise products, and deterministic Fourier features
    p = X.shape[1]
    sd_x = np.maximum(np.std(X, axis=0), 1e-8)
    Xs = (X - np.mean(X, axis=0, keepdims=True)) / sd_x[None, :]
    d_sub = min(p, 12)
    Xsub = Xs[:, :d_sub]
    nl_parts = [Xsub * Xsub]
    if d_sub >= 2:
        pairs = [Xsub[:, i] * Xsub[:, j] for i in range(d_sub - 1) for j in range(i + 1, d_sub)]
        if pairs:
            nl_parts.append(np.column_stack(pairs))
    if d_sub >= 3:
        # Order-3 products over up to first 8 standardized columns
        d3 = min(d_sub, 8)
        triples = [
            Xsub[:, i] * Xsub[:, j] * Xsub[:, k]
            for i in range(d3 - 2)
            for j in range(i + 1, d3 - 1)
            for k in range(j + 1, d3)
        ]
        if triples:
            nl_parts.append(np.column_stack(triples))
    rng_rff = np.random.default_rng(202603)
    W_rff = rng_rff.standard_normal((d_sub, 24)) / math.sqrt(float(d_sub))
    b_rff = rng_rff.uniform(0.0, 2.0 * math.pi, size=24)
    nl_parts.append(np.cos(Xsub @ W_rff + b_rff[None, :]))
    M_nl = np.hstack(nl_parts)
    smd_nl = _max_smd(M_nl)
    return {"max_std_mean_diff_linear": smd_lin, "max_std_mean_diff_nonlinear": smd_nl}


def _compute_full_adjustment_balance_diagnostics(
    Z_adj: np.ndarray | None,
    feature_names: Sequence[str],
    A: np.ndarray,
    e_oof: np.ndarray,
    *,
    max_mmd_n: int | None = None,
    symmetric_cap: bool = False,
) -> dict[str, Any]:
    """Full-adjustment-set balance and overlap using inverse propensities.

    Returns explicit ``"unavailable"`` (never ``0.0``) when ``Z_adj`` has 0 columns.
    When ``max_mmd_n`` is set and ``n > max_mmd_n`` (V3.4), computes RBF MMD^2 on a
    deterministic arm-stratified subsample of size ``max_mmd_n`` to prevent O(n^2) memory blowup.
    """
    m0, m1 = A < 0.5, A >= 0.5
    q_grid = (0.05, 0.25, 0.50, 0.75, 0.95)
    if np.any(m0):
        w0_raw = 1.0 / np.clip(1.0 - e_oof[m0], 1e-4, 1.0)
        ess0 = float((np.sum(w0_raw) ** 2) / max(float(np.sum(w0_raw * w0_raw)), 1e-12))
        eq0 = {f"q{int(round(100 * q)):02d}": float(np.quantile(e_oof[m0], q)) for q in q_grid}
    else:
        w0_raw, ess0, eq0 = np.zeros(0), 0.0, {}
    if np.any(m1):
        w1_raw = 1.0 / np.clip(e_oof[m1], 1e-4, 1.0)
        ess1 = float((np.sum(w1_raw) ** 2) / max(float(np.sum(w1_raw * w1_raw)), 1e-12))
        eq1 = {f"q{int(round(100 * q)):02d}": float(np.quantile(e_oof[m1], q)) for q in q_grid}
    else:
        w1_raw, ess1, eq1 = np.zeros(0), 0.0, {}

    if (
        Z_adj is None
        or Z_adj.ndim != 2
        or Z_adj.shape[1] == 0
        or len(A) < 4
        or not np.any(m0)
        or not np.any(m1)
    ):
        return {
            "max_std_mean_diff_linear": "unavailable",
            "max_std_mean_diff_nonlinear": "unavailable",
            "balance_max_smd_all": "unavailable",
            "balance_rms_smd_all": "unavailable",
            "balance_missingness_max_smd": "unavailable",
            "balance_rbf_mmd2": "unavailable",
            "balance_rbf_mmd2_z": "unavailable",
            "ess_arm0": ess0,
            "ess_arm1": ess1,
            "e_quantiles_arm0": eq0,
            "e_quantiles_arm1": eq1,
        }

    Z = np.asarray(Z_adj, dtype=np.float64)
    Z = np.where(np.isfinite(Z), Z, 0.0)
    n, p = Z.shape
    w0 = w0_raw / max(float(np.sum(w0_raw)), 1e-12)
    w1 = w1_raw / max(float(np.sum(w1_raw)), 1e-12)

    sd = np.std(Z, axis=0)
    ok = sd > 1e-8
    if not np.any(ok):
        return {
            "max_std_mean_diff_linear": "unavailable",
            "max_std_mean_diff_nonlinear": "unavailable",
            "balance_max_smd_all": "unavailable",
            "balance_rms_smd_all": "unavailable",
            "balance_missingness_max_smd": "unavailable",
            "balance_rbf_mmd2": "unavailable",
            "balance_rbf_mmd2_z": "unavailable",
            "ess_arm0": ess0,
            "ess_arm1": ess1,
            "e_quantiles_arm0": eq0,
            "e_quantiles_arm1": eq1,
        }

    smds = np.abs((w1 @ Z[m1][:, ok] - w0 @ Z[m0][:, ok]) / sd[ok])
    max_smd_all = float(np.max(smds))
    rms_smd_all = float(np.sqrt(np.mean(smds * smds)))

    # Missingness columns SMD (if any)
    miss_idx = [
        j
        for j, nm in enumerate(feature_names[:p])
        if ok[j] and any(tok in nm.lower() for tok in ("missing", "isnan", "_miss", "na_ind"))
    ]
    if miss_idx:
        m_smds = np.abs((w1 @ Z[m1][:, miss_idx] - w0 @ Z[m0][:, miss_idx]) / sd[miss_idx])
        miss_max_smd: float | str = float(np.max(m_smds))
    else:
        miss_max_smd = "unavailable"

    # Regularized, truncated whitening for a multiscale RBF diagnostic.
    # A tied subspace at the truncation boundary or dropping near-constant
    # columns can change the result under a feature rotation.
    if max_mmd_n is not None and n > int(max_mmd_n):
        m_cap = max(32, int(max_mmd_n))
        rng_mmd = np.random.default_rng(20261220)
        i0_all = np.where(m0)[0]
        i1_all = np.where(m1)[0]
        if symmetric_cap:
            # Fix which *rows* receive the first random draw, even when
            # treatment labels are reversed or an odd cap creates a tie.
            if i1_all[0] < i0_all[0]:
                i0_all, i1_all = i1_all, i0_all
            m_cap = min(n, max(2, int(max_mmd_n)))
            lo = max(min(2, len(i0_all), m_cap // 2), m_cap - len(i1_all))
            hi = min(len(i0_all), m_cap - min(2, len(i1_all), m_cap // 2))
            n0_sub = min(hi, max(lo, int(round(m_cap * len(i0_all) / n))))
            n1_sub = m_cap - n0_sub
        else:
            n0_sub = max(2, min(len(i0_all), int(round(m_cap * len(i0_all) / float(n)))))
            n1_sub = max(2, min(len(i1_all), m_cap - n0_sub))
        sub_idx = np.sort(
            np.concatenate(
                [
                    rng_mmd.choice(i0_all, size=n0_sub, replace=False),
                    rng_mmd.choice(i1_all, size=n1_sub, replace=False),
                ]
            )
        )
        Z_mmd_in = Z[sub_idx][:, ok]
        m0_s = m0[sub_idx]
        m1_s = m1[sub_idx]
        w0_s = 1.0 / np.clip(1.0 - e_oof[sub_idx][m0_s], 1e-4, 1.0)
        w1_s = 1.0 / np.clip(e_oof[sub_idx][m1_s], 1e-4, 1.0)
        w0_s /= max(float(np.sum(w0_s)), 1e-12)
        w1_s /= max(float(np.sum(w1_s)), 1e-12)
        n_mmd = len(sub_idx)
    else:
        Z_mmd_in = Z[:, ok]
        m0_s, m1_s = m0, m1
        w0_s, w1_s = w0, w1
        n_mmd = n

    Zc = Z_mmd_in - np.mean(Z_mmd_in, axis=0, keepdims=True)
    # Cap the dimension at 128 with the leading singular vectors.
    U_svd, s_svd, _ = np.linalg.svd(Zc, full_matrices=False)
    k_use = min(len(s_svd), 128)
    s_top = s_svd[:k_use]
    U_top = U_svd[:, :k_use]
    # Regularize small singular values before whitening.
    s_reg = np.sqrt(s_top * s_top + (1e-3 * max(float(s_top[0]), 1e-8)) ** 2)
    Z_wh = (U_top * (s_top / s_reg)[None, :]) * math.sqrt(float(n_mmd))

    a2 = np.sum(Z_wh * Z_wh, axis=1, keepdims=True)
    d2 = np.maximum(a2 + a2.T - 2.0 * (Z_wh @ Z_wh.T), 0.0)
    pos_d2 = d2[np.triu_indices(n_mmd, k=1)]
    pos_d2 = pos_d2[pos_d2 > 1e-12]
    med_d2 = max(float(np.median(pos_d2)) if pos_d2.size > 0 else 1.0, 1e-6)
    K_mat = (
        np.exp(-0.5 * d2 / med_d2)
        + np.exp(-1.0 * d2 / med_d2)
        + np.exp(-2.0 * d2 / med_d2)
    ) / 3.0

    s_vec = np.zeros(n_mmd, dtype=np.float64)
    s_vec[m1_s] = w1_s
    s_vec[m0_s] = -w0_s
    mmd2 = float(max(0.0, s_vec @ (K_mat @ s_vec)))

    # Centered kernel null expectation and permutation variance under signed weights s_vec
    k_row = np.mean(K_mat, axis=1, keepdims=True)
    k_bar = float(np.mean(K_mat))
    Kc = K_mat - k_row - k_row.T + k_bar
    s2 = float(np.sum(s_vec * s_vec))
    mu_0 = float(s2 * float(np.mean(np.diag(Kc))))
    off_sq = float(np.sum(Kc * Kc) - np.sum(np.diag(Kc) ** 2)) / max(float(n_mmd * (n_mmd - 1)), 1.0)
    var_0 = max(2.0 * (s2 * s2) * off_sq, 1e-18)
    mmd2_z = float((mmd2 - mu_0) / math.sqrt(var_0))

    return {
        "max_std_mean_diff_linear": max_smd_all,
        "max_std_mean_diff_nonlinear": mmd2_z,
        "balance_max_smd_all": max_smd_all,
        "balance_rms_smd_all": rms_smd_all,
        "balance_missingness_max_smd": miss_max_smd,
        "balance_rbf_mmd2": mmd2,
        "balance_rbf_mmd2_z": mmd2_z,
        "balance_mmd_n_used": int(n_mmd),
        "ess_arm0": ess0,
        "ess_arm1": ess1,
        "e_quantiles_arm0": eq0,
        "e_quantiles_arm1": eq1,
    }


# ---------------------------------------------------------------------------
# 8. Exact Joint Box+Moment Coherence (§2.4) & Unified Deployed-Rule Selector (§2.3)
# ---------------------------------------------------------------------------


def _solve_1d_box_moment_shift(u: np.ndarray, target_mean: float, lo: float, hi: float) -> float:
    """Exact dual Lagrange multiplier lambda solving mean(clip(u + lambda, lo, hi)) == target_mean."""
    u_arr = np.asarray(u, dtype=np.float64)
    if len(u_arr) == 0:
        return 0.0
    t = float(np.clip(target_mean, lo, hi))
    if t <= lo + 1e-15:
        return float(lo - float(np.max(u_arr)) - 1.0)
    if t >= hi - 1e-15:
        return float(hi - float(np.min(u_arr)) + 1.0)
    lam_lo = float(lo - float(np.max(u_arr)) - 1.0)
    lam_hi = float(hi - float(np.min(u_arr)) + 1.0)
    for _ in range(72):
        mid = 0.5 * (lam_lo + lam_hi)
        if float(np.mean(np.clip(u_arr + mid, lo, hi))) < t:
            lam_lo = mid
        else:
            lam_hi = mid
    return 0.5 * (lam_lo + lam_hi)


def project_joint_box_and_moments(
    u0_ref: np.ndarray,
    u1_ref: np.ndarray,
    u0_eval: np.ndarray,
    u1_eval: np.ndarray,
    psi0: float,
    psi1: float,
    *,
    is_bounded: bool,
    lo: float = 0.0,
    hi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-Lagrange-multiplier convex projection onto {mu0, mu1 in [lo, hi], mean(mu_a) == psi_a}.

    Dual multipliers (lam0, lam1) are solved strictly on the standardization
    population (u0_ref, u1_ref) and applied row-independently to (u0_eval, u1_eval),
    guaranteeing:
    - Exact pointwise coherence ``mu1 - mu0 == cate`` everywhere;
    - Exact box feasibility ``lo <= mu0, mu1 <= hi`` everywhere;
    - Exact marginal arm & ATE moments on the standardization population
      (``mean(mu0_ref) == psi0``, ``mean(mu1_ref) == psi1``, ``mean(cate_ref) == psi1 - psi0``)
      even when raw contrasts exceed bounds;
    - Exact row-wise query-batch independence & treatment-swap equivariance.
    """
    u0_r = np.asarray(u0_ref, dtype=np.float64)
    u1_r = np.asarray(u1_ref, dtype=np.float64)
    u0_e = np.asarray(u0_eval, dtype=np.float64)
    u1_e = np.asarray(u1_eval, dtype=np.float64)
    if not is_bounded:
        lam0 = float(psi0 - float(np.mean(u0_r)))
        lam1 = float(psi1 - float(np.mean(u1_r)))
        mu0 = u0_e + lam0
        mu1 = u1_e + lam1
        return mu0, mu1, mu1 - mu0

    lam0 = _solve_1d_box_moment_shift(u0_r, psi0, lo, hi)
    lam1 = _solve_1d_box_moment_shift(u1_r, psi1, lo, hi)
    mu0 = np.clip(u0_e + lam0, lo, hi)
    mu1 = np.clip(u1_e + lam1, lo, hi)
    return mu0, mu1, mu1 - mu0


def project_constant_contrast_box_and_moments(
    u0_ref: np.ndarray,
    u1_ref: np.ndarray,
    u0_eval: np.ndarray,
    u1_eval: np.ndarray,
    psi0: float,
    psi1: float,
    *,
    is_bounded: bool,
    lo: float = 0.0,
    hi: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V3.3 exact feasible constant-contrast box + moment projection (guarantees std(cate) == 0.0).

    Projects the raw prognostic baseline ``m = 0.5*(u0 + u1 - tau_const)`` onto the exact
    feasible constant-contrast interval ``[L_0, U_0] = [max(lo, lo - tau_const), min(hi, hi - tau_const)]``
    with exact standardization mean ``psi0`` via 1D water-filling bisection, then sets
    ``mu1 = mu0 + tau_const`` and ``cate = full(tau_const)``.
    """
    u0_r = np.asarray(u0_ref, dtype=np.float64)
    u1_r = np.asarray(u1_ref, dtype=np.float64)
    u0_e = np.asarray(u0_eval, dtype=np.float64)
    u1_e = np.asarray(u1_eval, dtype=np.float64)
    if not is_bounded:
        tau_c = float(psi1 - psi0)
        m_r = 0.5 * (u0_r + u1_r - tau_c)
        m_e = 0.5 * (u0_e + u1_e - tau_c)
        lam = float(psi0 - float(np.mean(m_r)))
        mu0 = m_e + lam
        mu1 = mu0 + tau_c
        return mu0, mu1, np.full(len(mu0), tau_c, dtype=np.float64)

    p0 = float(np.clip(psi0, lo, hi))
    p1 = float(np.clip(psi1, lo, hi))
    # Fit the arm with the smaller target in either coding. When the dual
    # has a flat interval, translating both its bounds and its target by
    # tau can move a rounded comparison to the opposite end of the interval.
    tau_c = float(p1 - p0)
    gap = abs(tau_c)
    upper = float(hi) - gap
    if upper + gap > hi:
        upper = math.nextafter(upper, -math.inf)
    upper = max(float(lo), upper)
    m_r = 0.5 * (u0_r + u1_r - gap)
    m_e = 0.5 * (u0_e + u1_e - gap)
    lam = _solve_1d_box_moment_shift(m_r, min(p0, p1), lo, upper)
    lower_arm = np.clip(m_e + lam, lo, upper)
    upper_arm = lower_arm + gap
    mu0, mu1 = (lower_arm, upper_arm) if tau_c >= 0.0 else (upper_arm, lower_arm)
    return mu0, mu1, np.full(len(mu0), tau_c, dtype=np.float64)


def project_midpoint_preserving_arms(
    u0_ref: np.ndarray,
    u1_ref: np.ndarray,
    u0_eval: np.ndarray,
    u1_eval: np.ndarray,
    psi0: float,
    psi1: float,
    *,
    is_bounded: bool,
    lo: float = 0.0,
    hi: float = 1.0,
    relative_continuous: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V3.4 continuous, midpoint-preserving, treatment-swap-equivariant box+moment projection.

    Starts from the exact feasible constant-contrast baseline ``(m0, m1)`` with midpoint
    ``b0 = 0.5 * (m0 + m1)`` and constant contrast ``tau_c = psi1 - psi0``, then adds a
    zero-mean symmetric heterogeneity perturbation ``(-0.5 * d, +0.5 * d)`` projected via
    exact 1D water-filling onto the per-point feasibility box
    ``[-2 * min(hi - m0, m1 - lo), +2 * min(m0 - lo, hi - m1)]``.

    Guarantees simultaneously:
      - Exact continuity as heterogeneity ``d -> 0`` (eliminates the V3.3 ``alpha = 1e-10`` jump);
      - Exact midpoint invariance ``0.5 * (mu0 + mu1) == b0`` (to machine precision) across ALL ``alpha``;
      - Exact box feasibility ``lo <= mu0, mu1 <= hi`` and pointwise coherence ``mu1 - mu0 == cate``;
      - Exact arm & ATE standardization moments ``mean(mu0_ref) == psi0``, ``mean(mu1_ref) == psi1``;
      - Exact ``std(cate) == 0.0`` when ``u1 - u0`` is constant and exact treatment-swap equivariance.
    """
    u0_r = np.asarray(u0_ref, dtype=np.float64)
    u1_r = np.asarray(u1_ref, dtype=np.float64)
    u0_e = np.asarray(u0_eval, dtype=np.float64)
    u1_e = np.asarray(u1_eval, dtype=np.float64)

    m0_e, m1_e, _ = project_constant_contrast_box_and_moments(
        u0_r, u1_r, u0_e, u1_e, psi0, psi1, is_bounded=is_bounded, lo=lo, hi=hi
    )
    p0 = float(np.clip(psi0, lo, hi)) if is_bounded else float(psi0)
    p1 = float(np.clip(psi1, lo, hi)) if is_bounded else float(psi1)
    tau_c = float(p1 - p0)

    d_raw_r = (u1_r - u0_r) - tau_c
    # Learn the fallback from the reference population alone. A singleton
    # query has zero spread regardless of its contrast.
    flat = len(u0_r) == 0
    if not flat:
        if relative_continuous and not is_bounded:
            # The gate already confirmed a varying direction on its own
            # residual scale. An absolute floor here could silently undo it.
            flat = bool(np.ptp(d_raw_r) == 0.0)
        else:
            flat = float(np.std(d_raw_r)) <= 1e-15
    if flat:
        return m0_e, m1_e, np.full(len(m0_e), tau_c, dtype=np.float64)

    d_raw_e = (u1_e - u0_e) - tau_c
    if not is_bounded:
        shift = -float(np.mean(d_raw_r))
        d_e = d_raw_e + shift
        mu0 = m0_e - 0.5 * d_e
        mu1 = m1_e + 0.5 * d_e
        return mu0, mu1, mu1 - mu0

    m0_r, m1_r, _ = project_constant_contrast_box_and_moments(
        u0_r, u1_r, u0_r, u1_r, psi0, psi1, is_bounded=True, lo=lo, hi=hi
    )
    d_lo_r = np.minimum(0.0, -2.0 * np.minimum(hi - m0_r, m1_r - lo))
    d_hi_r = np.maximum(0.0, 2.0 * np.minimum(m0_r - lo, hi - m1_r))
    d_lo_e = np.minimum(0.0, -2.0 * np.minimum(hi - m0_e, m1_e - lo))
    d_hi_e = np.maximum(0.0, 2.0 * np.minimum(m0_e - lo, hi - m1_e))

    # If all rows saturate, a whole interval of shifts can have zero
    # residual. Bisect from zero towards the closest root, so reversing
    # treatment reverses the shift even when the dual is not unique.
    at_zero = float(np.mean(np.clip(d_raw_r, d_lo_r, d_hi_r)))
    tol = 8.0 * np.finfo(np.float64).eps * (hi - lo)
    lam_d = 0.0
    if abs(at_zero) > tol:
        direction = -1.0 if at_zero > 0.0 else 1.0
        near = 0.0
        far = float(np.max(d_raw_r - d_lo_r if direction < 0 else d_hi_r - d_raw_r))
        for _ in range(72):
            mid = 0.5 * (near + far)
            residual = float(np.mean(np.clip(d_raw_r + direction * mid, d_lo_r, d_hi_r)))
            if direction * residual < -tol:
                near = mid
            else:
                far = mid
        lam_d = direction * (0.5 * (near + far))
    d_e = np.clip(d_raw_e + lam_d, d_lo_e, d_hi_e)
    mu0 = np.clip(m0_e - 0.5 * d_e, lo, hi)
    mu1 = np.clip(m1_e + 0.5 * d_e, lo, hi)
    return mu0, mu1, mu1 - mu0


def _residual_midpoints(
    baseline: tuple[np.ndarray, np.ndarray, np.ndarray],
    directions: tuple[np.ndarray, np.ndarray, np.ndarray],
    propensity: tuple[np.ndarray, np.ndarray, np.ndarray],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use a training-centered direction in the observational-mean parametrization.

    The arm increments before any support or moment projection are
    (a - e(x)) times the centered change in contrast. No evaluation-set
    means enter this calculation.
    """
    center = float(np.mean(directions[0]))
    tr, va, query = (
        mid + (0.5 - e) * alpha * (d - center)
        for mid, d, e in zip(baseline, directions, propensity, strict=True)
    )
    return tr, va, query


def _reconstruct_deployed_arms_fold(
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_q: np.ndarray,
    tau_tr: np.ndarray,
    tau_va: np.ndarray,
    tau_q: np.ndarray,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    e_tr: np.ndarray,
    psi0_tr: float,
    psi1_tr: float,
    *,
    outcome_type: str,
    force_constant_contrast: bool = False,
    skip_binary_recal: bool = False,
    midpoint_preserving_proj: bool = False,
    use_logit_moment_proj: bool = False,
    use_deployed_arm_cal: bool = False,
    arm_cal_in_folds: np.ndarray | None = None,
    arm_cal_weights0: np.ndarray | None = None,
    arm_cal_weights1: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complete fold-local deployed arm rule (strictly fitted on tr, evaluated on va & q)."""
    is_bnd = outcome_type in ("binary", "rmst")
    bc_tr, bc_va, bc_q = b_tr.copy(), b_va.copy(), b_q.copy()

    # Optional fold-local counterfactual logit recalibration for binary outcomes
    if outcome_type == "binary" and not skip_binary_recal:
        zc_tr = logit(np.clip(bc_tr, 1e-4, 1.0 - 1e-4))
        zc_va = logit(np.clip(bc_va, 1e-4, 1.0 - 1e-4))
        zc_q = logit(np.clip(bc_q, 1e-4, 1.0 - 1e-4))
        if float(np.std(zc_tr)) > 1e-4 and len(Y_tr) >= 30 and float(np.std(Y_tr)) > 1e-12:
            wr = 0.5 * (A_tr / np.clip(e_tr, 0.01, 0.99) + (1.0 - A_tr) / np.clip(1.0 - e_tr, 0.01, 0.99))
            wcf = np.minimum(wr, float(np.quantile(wr, 0.98)))
            wcf /= max(float(np.mean(wcf)), 1e-12)
            tc_clip = np.clip(tau_tr, -0.98, 0.98)
            ash = (A_tr - 0.5) * tc_clip

            def cf_nll(par: np.ndarray) -> float:
                b_cal = expit(np.clip(float(par[0]) + float(par[1]) * zc_tr, -20.0, 20.0))
                pf = np.clip(b_cal + ash, 1e-5, 1.0 - 1e-5)
                return (
                    -float(np.mean(wcf * (Y_tr * np.log(pf) + (1.0 - Y_tr) * np.log1p(-pf))))
                    + 1e-4 * float(par[0]) ** 2
                    + 5e-4 * (float(par[1]) - 1.0) ** 2
                )

            res = minimize(cf_nll, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0), (0.40, 2.40)])
            if res.success and np.all(np.isfinite(res.x)):
                a_c, b_c = float(res.x[0]), float(res.x[1])
                bc_tr = expit(np.clip(a_c + b_c * zc_tr, -25.0, 25.0))
                bc_va = expit(np.clip(a_c + b_c * zc_va, -25.0, 25.0))
                bc_q = expit(np.clip(a_c + b_c * zc_q, -25.0, 25.0))

    u0_tr, u1_tr = bc_tr - 0.5 * tau_tr, bc_tr + 0.5 * tau_tr
    u0_va, u1_va = bc_va - 0.5 * tau_va, bc_va + 0.5 * tau_va
    u0_q, u1_q = bc_q - 0.5 * tau_q, bc_q + 0.5 * tau_q

    if use_deployed_arm_cal and not force_constant_contrast:
        (u0_tr, u0_va, u0_q), (u1_tr, u1_va, u1_q), _ = calibrate_deployed_arm_pair(
            u0_tr,
            u1_tr,
            A_tr,
            Y_tr,
            arm_cal_weights0,
            arm_cal_weights1,
            arm_cal_in_folds,
            (u0_tr, u0_va, u0_q),
            (u1_tr, u1_va, u1_q),
            outcome_type=outcome_type,
        )

    if force_constant_contrast:
        mu0_va, mu1_va, _ = project_constant_contrast_box_and_moments(
            u0_tr, u1_tr, u0_va, u1_va, psi0_tr, psi1_tr, is_bounded=is_bnd, lo=0.0, hi=1.0
        )
        mu0_q, mu1_q, _ = project_constant_contrast_box_and_moments(
            u0_tr, u1_tr, u0_q, u1_q, psi0_tr, psi1_tr, is_bounded=is_bnd, lo=0.0, hi=1.0
        )
        return mu0_va, mu1_va, mu0_q, mu1_q

    if use_logit_moment_proj and is_bnd:
        mu0_va, mu1_va, _ = project_logit_moment_arms(u0_tr, u1_tr, u0_va, u1_va, psi0_tr, psi1_tr)
        mu0_q, mu1_q, _ = project_logit_moment_arms(u0_tr, u1_tr, u0_q, u1_q, psi0_tr, psi1_tr)
        return mu0_va, mu1_va, mu0_q, mu1_q

    if midpoint_preserving_proj:
        proj_fn = project_midpoint_preserving_arms
    else:
        proj_fn = project_joint_box_and_moments
    if is_bnd and outcome_type == "binary" and (arm_cal_in_folds is not None):
        lo_b = min(1e-5, float(psi0_tr), float(psi1_tr))
        hi_b = max(1.0 - 1e-5, float(psi0_tr), float(psi1_tr))
    else:
        lo_b, hi_b = 0.0, 1.0
    mu0_va, mu1_va, _ = proj_fn(
        u0_tr, u1_tr, u0_va, u1_va, psi0_tr, psi1_tr, is_bounded=is_bnd, lo=lo_b, hi=hi_b
    )
    mu0_q, mu1_q, _ = proj_fn(
        u0_tr, u1_tr, u0_q, u1_q, psi0_tr, psi1_tr, is_bounded=is_bnd, lo=lo_b, hi=hi_b
    )
    return mu0_va, mu1_va, mu0_q, mu1_q


def _has_refitted_direction_v35(
    nested: np.ndarray,
    attenuation: float,
    weights: Mapping[str, float],
    inner_predictions: Mapping[str, np.ndarray],
) -> bool:
    """Check both training-side directions before calibrating a varying rule.

    The nested predictions are obtained using different, smaller training
    sets. They can vary even when the final outer training fit selected a
    constant. In that case moment projection would still subtract a fitted
    offset from a zero direction. No outer validation or query rows enter.
    """
    if attenuation <= 0.0 or float(np.std(nested)) <= 1e-8:
        return False
    refit = np.zeros_like(nested, dtype=np.float64)
    for name, weight in weights.items():
        if name != "null_anchor" and weight > 0.0:
            refit += weight * inner_predictions[name]
    return bool(np.std(attenuation * refit) > 1e-8)


def _select_deployed_rule_oof(
    alpha_grid: Sequence[float],
    deployed_oof: Mapping[float, tuple[np.ndarray, np.ndarray]],
    A_ctx: np.ndarray,
    Y_eval: np.ndarray,
    *,
    outcome_type: str,
    z_margin: float = 0.75,
    require_candidate_accepted: bool = False,
    e_oof: np.ndarray | None = None,
    require_orthogonal_rloss: bool = False,
    unweighted_orth_rloss: bool = False,
    orth_rloss_z_ratio: float = 1.0,
    arms_ok_z: float = 1.0,
    oof_folds: np.ndarray | None = None,
    relative_continuous: bool = False,
    select_best_once_gate_passes: bool = False,
    max_alpha_allowed: float | None = None,
    cate_bag_var_oof: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Score the exact complete deployed arm rules on untouched outer-OOF factual observations.

    When ``require_orthogonal_rloss=True`` and ``e_oof`` is supplied (V3.4/V3.5), any candidate
    ``alpha > 0`` must ALSO improve propensity-orthogonalized R-loss relative to the
    constant-contrast path (protecting against spurious factual loss reduction when the
    baseline prognostic midpoint is misspecified under confounding). When
    ``unweighted_orth_rloss=True`` (V3.5), uses unweighted Robinson R-loss to avoid extreme
    inverse-variance leverage blow-up on binary outcomes while preserving exact orthogonality.
    """
    is_bin = outcome_type == "binary"
    m0, m1 = A_ctx < 0.5, A_ctx >= 0.5
    mu0_0, mu1_0 = deployed_oof[0.0]
    # Use one common unit for all candidates. Only immutable out-of-fold
    # residuals of the flat comparator enter this scale. A constant shift
    # in one arm therefore has no effect on the numerical guards.
    unit = 1.0
    scaled = relative_continuous and outcome_type == "continuous"
    if scaled:
        baseline_residual = Y_eval - np.where(m1, mu1_0, mu0_0)
        peak = float(np.max(np.abs(baseline_residual), initial=0.0))
        if peak > 0.0:
            unit = peak * math.sqrt(float(np.mean((baseline_residual / peak) ** 2)))

    def _row_loss(mu0: np.ndarray, mu1: np.ndarray) -> np.ndarray:
        pf = np.where(m1, mu1, mu0)
        if is_bin:
            pc = np.clip(pf, 1e-5, 1.0 - 1e-5)
            return -(Y_eval * np.log(pc) + (1.0 - Y_eval) * np.log1p(-pc))
        squared: np.ndarray = ((Y_eval - pf) / unit) ** 2
        return squared

    groups = []
    if oof_folds is not None:
        if oof_folds.shape != A_ctx.shape or oof_folds.dtype.kind not in "iu":
            raise ValueError("Expected one integer validation fold per context row")
        groups = [oof_folds == k for k in np.unique(oof_folds)]
    l0 = _row_loss(mu0_0, mu1_0)
    tau_0 = mu1_0 - mu0_0
    use_orth = bool(require_orthogonal_rloss and e_oof is not None)
    if use_orth:
        assert e_oof is not None
        m0_marg = (1.0 - e_oof) * mu0_0 + e_oof * mu1_0
        W_orth = A_ctx - e_oof
        R_orth = Y_eval - m0_marg
        # Exact incremental Robinson R-loss baseline residual includes baseline contrast tau_0:
        #   R0 = (Y - m) - (A - e) * tau_0  =>  R - W * (tau_0 + d_tau) == R0 - W * d_tau
        # Preserves exact treatment-offset invariance (Y -> Y + c*A, mu1 -> mu1 + c).
        R0_orth = R_orth - W_orth * tau_0
        if scaled:
            # Algebraically identical, without two avoidable subtractions.
            R0_orth = baseline_residual / unit
        if is_bin and not unweighted_orth_rloss:
            wp_orth = 1.0 / np.clip(m0_marg * (1.0 - m0_marg), 0.025, 0.25)
            wp_orth = wp_orth / max(float(np.mean(wp_orth)), 1e-12)
        else:
            wp_orth = np.ones(len(A_ctx), dtype=np.float64)
        lr0 = wp_orth * (R0_orth ** 2)
    else:
        W_orth = R_orth = R0_orth = wp_orth = lr0 = np.zeros(0, dtype=np.float64)

    diag: dict[str, Any] = {
        "z_margin": float(z_margin),
        "require_orthogonal_rloss": use_orth,
        "alpha_scores": {},
    }
    # Krogh & Vedelsby (1995) exact squared-error ensemble ambiguity (continuous) and
    # Heskes (1998) exact 2nd-order KL/Bregman ensemble ambiguity (binary) for K-fold bagged query:
    # Used ONLY to rank eligible alpha candidates AFTER the unmodified 1-fold null gate passes
    # (zero change to null testing, zero post-selection query multiplier, zero query contact).
    bag_amb_unit = 0.0
    if (
        select_best_once_gate_passes
        and outcome_type in ("continuous", "binary")
        and cate_bag_var_oof is not None
        and e_oof is not None
        and len(cate_bag_var_oof) == len(A_ctx)
        and np.all(np.isfinite(cate_bag_var_oof))
    ):
        if outcome_type == "continuous":
            bag_amb_unit = float(
                np.mean(((A_ctx - e_oof) ** 2) * np.maximum(cate_bag_var_oof, 0.0))
            ) / (unit * unit)
        else:
            p0_obs = np.clip(np.where(m1, mu1_0, mu0_0), 1e-4, 1.0 - 1e-4)
            v0_obs = np.clip(p0_obs * (1.0 - p0_obs), 0.04, 0.25)
            bag_amb_unit = float(
                np.mean(((A_ctx - e_oof) ** 2) * np.maximum(cate_bag_var_oof, 0.0) / (2.0 * v0_obs))
            )
        if not math.isfinite(bag_amb_unit) or bag_amb_unit < 0.0:
            bag_amb_unit = 0.0
    if bag_amb_unit > 0.0:
        diag["krogh_vedelsby_bag_amb_unit"] = float(bag_amb_unit)
    any_gate_passed = False
    candidates_ok: list[tuple[float, float]] = []  # (mean_diff, alpha)
    scale_loss_out = (unit * unit) if scaled else 1.0
    l0_mean_out = float(np.mean(l0)) * scale_loss_out
    alpha_grid_list = [float(a) for a in alpha_grid]
    oof_loss_by_alpha: list[float] = []
    oof_r_loss_gain_by_alpha: list[float] = []

    for alpha in alpha_grid:
        if alpha <= 0.0:
            oof_loss_by_alpha.append(l0_mean_out)
            oof_r_loss_gain_by_alpha.append(0.0)
            continue
        mu0_a, mu1_a = deployed_oof[alpha]
        # Validate the combined out-of-fold policy only after every arm
        # prediction is final. Offsets between fitted folds do not establish
        # heterogeneity within any fitted model. No centering is applied
        # to the predictions used to evaluate the actual deployment loss.
        change = ((mu1_a - mu0_a) - tau_0) / unit
        no_spread = float(np.std(change)) <= 1e-9
        if no_spread or (groups and all(float(np.std(change[g])) <= 1e-9 for g in groups)):
            diag["alpha_scores"][str(alpha)] = {
                "mean_diff": 0.0,
                "se_diff": None,
                "z_improv": 0.0,
                "arms_ok": None,
                "accepted": False,
                "skip_reason": "constant_change" if no_spread else "fold_offsets_only",
                "orth_rloss_mean_diff": None,
                "orth_rloss_se_diff": None,
                "orth_rloss_z_improv": None,
                "orth_rloss_ok": None,
            }
            oof_loss_by_alpha.append(l0_mean_out)
            oof_r_loss_gain_by_alpha.append(0.0)
            continue
        la = _row_loss(mu0_a, mu1_a)
        # Paired loss difference (negative = improvement over constant-effect path)
        diff = la - l0
        mean_diff = float(np.mean(diff))
        se_diff = float(np.std(diff, ddof=1)) / math.sqrt(max(len(diff), 1)) if len(diff) > 1 else 0.0
        z_improv = -mean_diff / max(se_diff, 1e-12)

        # Neither arm may significantly degrade relative to the separately fitted constant-effect path
        arms_ok = True
        arms_z_thr = max(0.0, float(arms_ok_z))
        for ma in (m0, m1):
            na = int(np.sum(ma))
            if na >= 10:
                da = diff[ma]
                se_a = max(float(np.std(da, ddof=1)) / math.sqrt(na), 1e-8)
                if float(np.mean(da)) > arms_z_thr * se_a:
                    arms_ok = False
                    break

        orth_ok = True
        orth_mean_diff = 0.0
        orth_se_diff = 0.0
        orth_z_improv = 0.0
        if use_orth:
            lra = wp_orth * ((R0_orth - W_orth * change) ** 2)
            diff_r = lra - lr0
            orth_mean_diff = float(np.mean(diff_r))
            orth_se_diff = float(np.std(diff_r, ddof=1)) / math.sqrt(max(len(diff_r), 1)) if len(diff_r) > 1 else 0.0
            orth_z_improv = -orth_mean_diff / max(orth_se_diff, 1e-12)
            orth_ok = bool(orth_mean_diff < -(float(z_margin) * float(orth_rloss_z_ratio)) * orth_se_diff)

        gate_hit = bool(mean_diff < -float(z_margin) * se_diff and arms_ok and orth_ok)
        # Keep null-gate testing strictly on alpha <= 1.0 (zero extra multiple testing on nulls).
        if gate_hit and (not select_best_once_gate_passes or float(alpha) <= 1.0 + 1e-12):
            any_gate_passed = True
        alpha_within_cap = max_alpha_allowed is None or float(alpha) <= float(max_alpha_allowed) + 1e-12
        if select_best_once_gate_passes:
            # Once heterogeneity passes the strict outer-OOF gate, choose the risk-minimizing
            # alpha whose factual loss, orthogonal R-loss, and arm losses all stay valid
            # (incorporating the exact Krogh-Vedelsby K-fold bagged ambiguity term for
            # continuous squared error so 1-fold OOF selection matches the K-fold bagged rule).
            orth_improved = (not use_orth) or (orth_mean_diff < 0.0)
            if alpha_within_cap and arms_ok and mean_diff < 0.0 and orth_improved:
                risk_rank = float(mean_diff) - (float(alpha) ** 2) * bag_amb_unit
                candidates_ok.append((risk_rank, float(alpha)))
        elif require_candidate_accepted:
            if gate_hit and alpha_within_cap:
                candidates_ok.append((mean_diff, float(alpha)))
        elif arms_ok and orth_ok and mean_diff < 0.0 and alpha_within_cap:
            candidates_ok.append((mean_diff, float(alpha)))
        score_rec: dict[str, Any] = {
            "mean_diff": float(mean_diff),
            "se_diff": float(se_diff),
            "z_improv": float(z_improv),
            "arms_ok": bool(arms_ok),
            "accepted": bool(gate_hit),
            "skip_reason": None,
            "orth_rloss_mean_diff": float(orth_mean_diff) if use_orth else None,
            "orth_rloss_se_diff": float(orth_se_diff) if use_orth else None,
            "orth_rloss_z_improv": float(orth_z_improv) if use_orth else None,
            "orth_rloss_ok": bool(orth_ok) if use_orth else None,
        }
        if scaled:
            # Retain the historical diagnostics in squared outcome units.
            for key in ("mean_diff", "se_diff", "orth_rloss_mean_diff", "orth_rloss_se_diff"):
                if score_rec.get(key) is not None:
                    score_rec[key] = float(score_rec[key]) * unit * unit
        diag["alpha_scores"][str(alpha)] = score_rec
        oof_loss_by_alpha.append(float(np.mean(la)) * scale_loss_out)
        oof_r_loss_gain_by_alpha.append(float(-orth_mean_diff) * scale_loss_out if use_orth else 0.0)

    # Once heterogeneity passes the outer-OOF gate, choose the arms-ok alpha minimizing OOF risk
    best_alpha = min(candidates_ok, key=lambda t: t[0])[1] if (any_gate_passed and candidates_ok) else 0.0
    diag["alpha_grid"] = alpha_grid_list
    diag["selected_alpha_pre_collapse"] = float(best_alpha)
    diag["selected_alpha"] = float(best_alpha)
    diag["collapsed_to_s2"] = False
    diag["oof_loss_by_alpha"] = oof_loss_by_alpha
    diag["oof_r_loss_gain_by_alpha"] = oof_r_loss_gain_by_alpha
    diag["opened"] = bool(best_alpha > 0.0)
    return best_alpha, diag


# ---------------------------------------------------------------------------
# 9. Hermetically Sealed Outer-Fold Universe (Exact 0.0 Isolation, §1.1 & §1.2)
# ---------------------------------------------------------------------------


@dataclass
class _OuterFoldResult:
    """All held-out pre-targeting and deployed predictions produced by fold k (strictly from tr)."""

    e_va: np.ndarray
    e_q: np.ndarray
    mu0_va: np.ndarray
    mu1_va: np.ndarray
    mu0_q: np.ndarray
    mu1_q: np.ndarray
    cate_experts_va: dict[str, np.ndarray]
    cate_experts_q: dict[str, np.ndarray]
    delta_va: np.ndarray
    delta_q: np.ndarray
    deployed_va: dict[float, tuple[np.ndarray, np.ndarray]]
    deployed_q: dict[float, tuple[np.ndarray, np.ndarray]]
    cate_weights: dict[str, float]
    gamma_eb_in: float
    t_het_in: float
    eta_clip_k: float
    rmst_models: tuple[_RMSTArmModel, _RMSTArmModel] | None = None
    fallbacks: list[dict[str, Any]] = field(default_factory=list)
    midpoint_recal: dict[str, Any] = field(default_factory=dict)
    prop_weights: dict[str, float] = field(default_factory=dict)
    outcome_arm0_weights: dict[str, float] = field(default_factory=dict)
    outcome_arm1_weights: dict[str, float] = field(default_factory=dict)
    mil_sl_active: bool = False
    alpha0_va: np.ndarray | None = None
    alpha1_va: np.ndarray | None = None
    riesz_weights_arm0: dict[str, float] = field(default_factory=dict)
    riesz_weights_arm1: dict[str, float] = field(default_factory=dict)
    riesz_ess_arm0: float = 0.0
    riesz_ess_arm1: float = 0.0
    phrase_basis: dict[str, Any] = field(default_factory=dict)
    attached_widths: dict[str, int] = field(default_factory=dict)
    attached_encounter_tiers: dict[str, int] = field(default_factory=dict)
    inner_encounter_maps: int = 0
    inner_encounter_widths: tuple[dict[str, int], ...] = ()
    e_va_raw: np.ndarray | None = None
    arm_cal_diag: dict[str, Any] = field(default_factory=dict)
    cate_bag_var_va: np.ndarray | None = None


def _attach_text_embed_set_if_active(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    sent_tr: SentenceSetSplit | None,
    sent_va: SentenceSetSplit | None,
    sent_q: SentenceSetSplit | None,
) -> tuple[_BlockBundle, _BlockBundle, _BlockBundle | None]:
    """Attach strictly tr-fitted bounded ``text_embed_set`` block outside _COMPACT_SET."""
    if sent_tr is None or not sent_tr.active:
        return bf_tr, bf_va, bf_q
    ev_list: list[SentenceSetSplit | None] = [sent_va]
    if bf_q is not None:
        ev_list.append(sent_q)
    Z_tr, Z_evs, nms = fit_transform_sentence_set_blocks(
        sent_tr, ev_list, max_rank_all=32, max_rank_novel=16
    )
    if Z_tr.shape[1] == 0:
        return bf_tr, bf_va, bf_q
    bf_tr_o = _attach_single_mil_block(bf_tr, Z_tr, nms, block_name="text_embed_set")
    bf_va_o = _attach_single_mil_block(bf_va, Z_evs[0], nms, block_name="text_embed_set")
    bf_q_o = (
        _attach_single_mil_block(bf_q, Z_evs[1], nms, block_name="text_embed_set")
        if bf_q is not None
        else None
    )
    return bf_tr_o, bf_va_o, bf_q_o


def _drop_mil_blocks_from_bundle(bf: _BlockBundle) -> _BlockBundle:
    """Return a copy of bf excluding supervised neural_mil blocks (Guardrail G-1)."""
    mil_names = frozenset({"neural_mil", "neural_mil_repr"})
    if not any(k in mil_names for k in bf.blocks):
        return bf
    nb = {k: v for k, v in bf.blocks.items() if k not in mil_names}
    nn = {k: v for k, v in bf.feature_names.items() if k not in mil_names}
    ord_n = tuple(k for k in bf.block_order if k not in mil_names)
    return _BlockBundle(nb, nn, ord_n)


@_with_r9_canon_tiebreak
def _fit_propensity_models_set(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    A_tr: np.ndarray,
    y_surr_tr: np.ndarray,
    inner_cv_folds: np.ndarray | None,
    *,
    mode: str,
    is_refit: bool,
    seed: int,
    v33_deep: bool = False,
    screen_highdim: bool = False,
    enable_d5_lgb: bool = False,
    fallbacks: list[dict[str, Any]] | None = None,
    stage_label: str = "prop",
    sent_tr: SentenceSetSplit | None = None,
    sent_va: SentenceSetSplit | None = None,
    sent_q: SentenceSetSplit | None = None,
    use_centered_tensor: bool = False,
    use_r9_nonlinear_screen: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Fit propensity candidate library strictly on bf_tr with complete key coverage."""
    cad_w = _outcome_adaptive_cadence_weights(bf_tr, A_tr, y_surr_tr)
    if cad_w is not None:
        bf_tr = bf_tr.with_scaled_block("cadence", cad_w)
        bf_va = bf_va.with_scaled_block("cadence", cad_w)
        if bf_q is not None:
            bf_q = bf_q.with_scaled_block("cadence", cad_w)

    pb = float(np.clip(np.mean(A_tr), 1e-4, 1.0 - 1e-4))
    n_va = bf_va.n_rows
    n_q = 0 if bf_q is None else bf_q.n_rows
    use_d5 = bool(enable_d5_lgb and mode == "full" and v33_deep)
    if use_d5 and sent_tr is not None and sent_tr.active:
        bf_tr, bf_va, bf_q = _attach_text_embed_set_if_active(
            bf_tr, bf_va, bf_q, sent_tr, sent_va, sent_q
        )
    use_small_sparse = bool(mode == "small" and screen_highdim)
    if mode == "small":
        keys_expected: tuple[str, ...] = (
            ("e_block", "e_lgb", "e_et", "e_iso_rbf", "e_screen_logit")
            if use_small_sparse
            else ("e_block", "e_lgb", "e_et", "e_iso_rbf")
        )
    elif v33_deep:
        keys_expected = (
            ("e_block", "e_l1", "e_pair_spline", "e_ard_kernel", "e_ms_kernel", "e_resmlp", "e_et", "e_lgb", "e_lgb_d5", "e_mkl_tensor")
            if use_d5
            else ("e_block", "e_l1", "e_pair_spline", "e_ard_kernel", "e_ms_kernel", "e_resmlp", "e_et", "e_lgb")
        )
        if use_r9_nonlinear_screen and mode == "full":
            keys_expected = (*keys_expected, "e_add_gam")
    else:
        keys_expected = ("e_block", "e_l1", "e_pair_spline", "e_ard_kernel", "e_iso_rbf", "e_et", "e_lgb")
    if len(A_tr) < 10 or float(np.std(A_tr)) < 1e-12:
        const_pair = (np.full(n_va, pb), np.full(n_q, pb) if bf_q is not None else None)
        return {k: const_pair for k in keys_expected}

    Xc_tr = bf_tr.compact_matrix()
    Xc_va = bf_va.compact_matrix()
    Xc_q = bf_q.compact_matrix() if bf_q is not None else None
    use_3way = (mode == "full") and (not v33_deep)
    marg_a = _marginal_relevance_scores(Xc_tr, A_tr)
    if use_r9_nonlinear_screen:
        marg_a = np.maximum(marg_a, np.maximum(_harmonic_1d_marginal_scores(Xc_tr, A_tr), _quantile_bin_1d_marginal_scores(Xc_tr, A_tr)))
    rel = _interaction_augmented_scores(
        Xc_tr,
        marg_a,
        A_tr - float(np.mean(A_tr)),
        include_3way=use_3way,
        use_wide_2way=use_r9_nonlinear_screen,
    )
    do_hd_screen = bool((v33_deep or screen_highdim) and Xc_tr.shape[1] > 64)
    n_cblocks = len(bf_tr.compact_block_slices())
    if do_hd_screen:
        if use_d5:
            m1_a = A_tr >= 0.5
            m0_a = ~m1_a
            y_m0 = float(np.mean(y_surr_tr[m0_a])) if np.any(m0_a) else 0.0
            y_m1 = float(np.mean(y_surr_tr[m1_a])) if np.any(m1_a) else 0.0
            y_arm_c = y_surr_tr - np.where(m1_a, y_m1, y_m0)
            aux_y = _marginal_relevance_scores(Xc_tr, y_arm_c)
            if use_r9_nonlinear_screen:
                aux_y = np.maximum(aux_y, np.maximum(_harmonic_1d_marginal_scores(Xc_tr, y_arm_c), _quantile_bin_1d_marginal_scores(Xc_tr, y_arm_c)))
        else:
            aux_y = _marginal_relevance_scores(Xc_tr, y_surr_tr)
            if use_r9_nonlinear_screen:
                aux_y = np.maximum(aux_y, np.maximum(_harmonic_1d_marginal_scores(Xc_tr, y_surr_tr), _quantile_bin_1d_marginal_scores(Xc_tr, y_surr_tr)))
        hd_cols = _modality_balanced_screen_cols(
            bf_tr, Xc_tr, rel, aux_scores=aux_y, mult=1.7, min_k=4, max_k=32
        )
        Xc_tr_nl = Xc_tr[:, hd_cols]
        Xc_va_nl = Xc_va[:, hd_cols]
        Xc_q_nl = Xc_q[:, hd_cols] if Xc_q is not None else None
        rel_nl = rel[hd_cols]
        ad = _CanonicalFeatureAdapter(max_cols=32)
        Xt_tr = ad.fit_transform(Xc_tr_nl, scores=rel_nl)
        Xt_va = ad.transform(Xc_va_nl)
        Xt_q = ad.transform(Xc_q_nl) if Xc_q_nl is not None else None
        if use_d5 and n_cblocks >= 2:
            hd_wide = _modality_balanced_screen_cols(
                bf_tr, Xc_tr, rel, aux_scores=aux_y, mult=1.5, min_k=8, max_k=64
            )
            Xc_tr_w = Xc_tr[:, hd_wide]
            Xc_va_w = Xc_va[:, hd_wide]
            Xc_q_w = Xc_q[:, hd_wide] if Xc_q is not None else None
            rel_w = rel[hd_wide]
            ad_w = _CanonicalFeatureAdapter(max_cols=64)
            Xt_tr_w = ad_w.fit_transform(Xc_tr_w, scores=rel_w)
            Xt_va_w = ad_w.transform(Xc_va_w)
            Xt_q_w = ad_w.transform(Xc_q_w) if Xc_q_w is not None else None
        else:
            Xc_tr_w, Xc_va_w, Xc_q_w, rel_w = Xc_tr_nl, Xc_va_nl, Xc_q_nl, rel_nl
            Xt_tr_w, Xt_va_w, Xt_q_w = Xt_tr, Xt_va, Xt_q
    else:
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, rel_nl = Xc_tr, Xc_va, Xc_q, rel
        ad = _CanonicalFeatureAdapter(max_cols=48)
        Xt_tr = ad.fit_transform(Xc_tr, scores=rel)
        Xt_va = ad.transform(Xc_va)
        Xt_q = ad.transform(Xc_q) if Xc_q is not None else None
        Xc_tr_w, Xc_va_w, Xc_q_w, rel_w = Xc_tr_nl, Xc_va_nl, Xc_q_nl, rel_nl
        Xt_tr_w, Xt_va_w, Xt_q_w = Xt_tr, Xt_va, Xt_q

    cv_l1 = (
        inner_cv_folds
        if (inner_cv_folds is not None or not v33_deep)
        else _swap_symmetric_folds((A_tr > 0.5).astype(np.int8), 2, seed=seed + 3)
    )
    n_et = 40 if is_refit else 20
    n_lgb = 50 if is_refit else 30
    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    out["e_block"] = _fit_joint_block_logistic(
        bf_tr, bf_va, bf_q, A_tr, inner_cv_folds, swap_symmetrize=False
    )[:2]
    out["e_lgb"] = _fit_lgb_binary(Xt_tr, Xt_va, Xt_q, A_tr, n_estimators=n_lgb, seed=seed, swap_symmetrize=True)
    if use_d5:
        if use_r9_nonlinear_screen:
            mc_d5 = max(10, int(round(0.02 * float(len(A_tr)))))
            n_lgb_d5 = 80 if is_refit else 45
        else:
            mc_d5 = max(15, int(round(0.04 * float(len(A_tr)))))
            n_lgb_d5 = n_lgb
        out["e_lgb_d5"] = _fit_lgb_binary(
            Xt_tr_w, Xt_va_w, Xt_q_w, A_tr,
            n_estimators=n_lgb_d5, max_depth=5, num_leaves=15,
            min_child_samples=mc_d5, reg_lambda_mult=1.5,
            seed=seed + 131, swap_symmetrize=True,
        )
        # Round 3 Memo #3: Per-modality structured + bounded K_T_set + Schur-product MKL-Tensor
        ev_b_mkl: list[Mapping[str, np.ndarray] | None] = [bf_va.blocks]
        ev_s_mkl: list[SentenceSetSplit | None] = [sent_va]
        if bf_q is not None:
            ev_b_mkl.append(bf_q.blocks)
            ev_s_mkl.append(sent_q)
        kb_tr_e, kb_evs_e, kfn_e, kord_e = build_mkl_tensor_feature_dicts(
            bf_tr.blocks, ev_b_mkl, sent_tr, ev_s_mkl,
            max_rank_struct=32, max_rank_text=48, max_rank_tensor=32,
            use_centered_tensor=use_centered_tensor,
            include_sem_and_struct_tensors=use_r9_nonlinear_screen,
        )
        if kord_e:
            bf_mkl_tr = _BlockBundle(kb_tr_e, kfn_e, kord_e)
            bf_mkl_va = _BlockBundle(kb_evs_e[0], kfn_e, kord_e)
            bf_mkl_q = _BlockBundle(kb_evs_e[1], kfn_e, kord_e) if bf_q is not None else None
            out["e_mkl_tensor"] = _fit_joint_block_logistic(
                bf_mkl_tr, bf_mkl_va, bf_mkl_q, A_tr, inner_cv_folds if is_refit else None, swap_symmetrize=True
            )[:2]
        else:
            out["e_mkl_tensor"] = (np.full(n_va, pb), np.full(n_q, pb) if bf_q is not None else None)
    out["e_et"] = _fit_extratrees_binary(
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, A_tr, scores=rel_nl, n_estimators=n_et, max_depth=6, seed=seed + 19,
        r9_smooth_max_features=use_r9_nonlinear_screen,
    )
    if v33_deep:
        out["e_ms_kernel"] = _fit_multiscale_rbf_laplacian_model(
            Xc_tr_w, Xc_va_w, Xc_q_w, A_tr, inner_cv_folds, is_binary=True, scores=rel_w, swap_symmetrize=True
        )[1:]
        out["e_resmlp"] = _fit_residual_mlp_model(
            Xc_tr_nl, Xc_va_nl, Xc_q_nl, A_tr, is_binary=True, scores=rel_nl, is_refit=is_refit, seed=seed + 29, swap_symmetrize=True,
            fallbacks=fallbacks, stage_label=f"{stage_label}_e_resmlp",
        )[1:]
    else:
        out["e_iso_rbf"] = _fit_nystrom_kernel_model(
            Xc_tr_nl if do_hd_screen else Xc_tr,
            Xc_va_nl if do_hd_screen else Xc_va,
            Xc_q_nl if do_hd_screen else Xc_q,
            A_tr, inner_cv_folds, is_binary=True, isotropic=True, swap_symmetrize=False
        )[1:]
    if use_small_sparse:
        if Xt_tr.shape[1] > 0:
            b0_p, w_p = _fit_l2_logistic_cv(Xt_tr, A_tr, inner_cv_folds, lam_grid=(24.0, 6.0, 1.5))
            b0_n, w_n = _fit_l2_logistic_cv(Xt_tr, 1.0 - A_tr, inner_cv_folds, lam_grid=(24.0, 6.0, 1.5))
            pv_s = 0.5 * (
                np.clip(expit(np.clip(b0_p + Xt_va @ w_p, -30.0, 30.0)), _EPS, 1.0 - _EPS)
                + (1.0 - np.clip(expit(np.clip(b0_n + Xt_va @ w_n, -30.0, 30.0)), _EPS, 1.0 - _EPS))
            )
            pq_s = (
                0.5 * (
                    np.clip(expit(np.clip(b0_p + _row_indep_matvec(Xt_q, w_p), -30.0, 30.0)), _EPS, 1.0 - _EPS)
                    + (1.0 - np.clip(expit(np.clip(b0_n + _row_indep_matvec(Xt_q, w_n), -30.0, 30.0)), _EPS, 1.0 - _EPS))
                )
                if Xt_q is not None
                else None
            )
            out["e_screen_logit"] = (pv_s, pq_s)
        else:
            out["e_screen_logit"] = (np.full(n_va, pb), np.full(n_q, pb) if bf_q is not None else None)
    if mode == "full":
        out["e_l1"] = _fit_sparse_l1_logistic(
            bf_tr.concat(),
            bf_va.concat(),
            bf_q.concat() if bf_q is not None else None,
            A_tr,
            cv_l1,
            swap_symmetrize=True,
        )
        out["e_pair_spline"] = _fit_pair_spline_model(
            Xc_tr_nl, Xc_va_nl, Xc_q_nl, A_tr, inner_cv_folds, is_binary=True, rel_scores=rel_nl,
            include_3way=use_3way, swap_symmetrize=False, use_rich_1d_basis=use_r9_nonlinear_screen,
        )[1:]
        out["e_ard_kernel"] = _fit_nystrom_kernel_model(
            Xc_tr_w, Xc_va_w, Xc_q_w, A_tr, inner_cv_folds, is_binary=True, ard_scores=rel_w, isotropic=False, swap_symmetrize=False
        )[1:]
        if use_r9_nonlinear_screen and v33_deep:
            rel_e_gam = np.maximum(rel, aux_y) if do_hd_screen else rel
            out["e_add_gam"] = _fit_additive_multiscale_1d_rkhs_model(
                Xc_tr, Xc_va, Xc_q, A_tr, inner_cv_folds, is_binary=True,
                rel_scores=rel_e_gam, swap_symmetrize=True,
            )[1:]
    return out


@_with_r9_canon_tiebreak
def _fit_arm_outcome_models_set(
    bf_a: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    y_a: np.ndarray,
    inner_cv_folds: np.ndarray | None,
    *,
    is_binary: bool,
    mode: str,
    is_refit: bool,
    seed: int,
    fallbacks: list[dict[str, Any]],
    stage_label: str,
    v33_deep: bool = False,
    screen_highdim: bool = False,
    enable_d5_lgb: bool = False,
    sent_a: SentenceSetSplit | None = None,
    sent_va: SentenceSetSplit | None = None,
    sent_q: SentenceSetSplit | None = None,
    use_r9_nonlinear_screen: bool = False,
    use_r9_anti_sym: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Fit arm outcome candidate library strictly on bf_a with 100% complete keys (declared fallback)."""
    use_d5 = bool(enable_d5_lgb and mode == "full" and v33_deep)
    if use_d5 and sent_a is not None and sent_a.active:
        bf_a, bf_va, bf_q = _attach_text_embed_set_if_active(
            bf_a, bf_va, bf_q, sent_a, sent_va, sent_q
        )
    use_small_sparse = bool(mode == "small" and screen_highdim)
    if mode == "small":
        keys_expected: tuple[str, ...] = (
            ("m_block", "m_lgb", "m_et", "m_iso_rbf", "m_sparse_fast")
            if use_small_sparse
            else ("m_block", "m_lgb", "m_et", "m_iso_rbf")
        )
    elif is_binary:
        if v33_deep:
            keys_expected = (
                ("m_block", "m_l1", "m_pair_spline", "m_ard_kernel", "m_ms_kernel", "m_resmlp", "m_et", "m_lgb", "m_lgb_d5")
                if use_d5
                else ("m_block", "m_l1", "m_pair_spline", "m_ard_kernel", "m_ms_kernel", "m_resmlp", "m_et", "m_lgb")
            )
            if use_r9_nonlinear_screen and mode == "full":
                keys_expected = (*keys_expected, "m_add_gam")
        else:
            keys_expected = ("m_block", "m_l1", "m_pair_spline", "m_ard_kernel", "m_iso_rbf", "m_et", "m_lgb")
    else:
        if v33_deep:
            base_c: tuple[str, ...] = (
                "m_block",
                "m_sparse",
                "m_lasso",
                "m_pair_spline",
                "m_ard_kernel",
                "m_ms_kernel",
                "m_resmlp",
                "m_et",
                "m_lgb",
                "m_mr_huber_lin",
                "m_mr_huber_lgb",
            )
            keys_expected = base_c + (("m_lgb_d5",) if use_d5 else ()) + (("m_add_gam",) if (use_r9_nonlinear_screen and mode == "full") else ())
        else:
            keys_expected = (
                "m_block",
                "m_sparse",
                "m_pair_spline",
                "m_ard_kernel",
                "m_iso_rbf",
                "m_et",
                "m_lgb",
                "m_mr_huber_lin",
                "m_mr_huber_lgb",
            )

    n_va = bf_va.n_rows
    n_q = 0 if bf_q is None else bf_q.n_rows
    ym = float(np.clip(np.mean(y_a), 1e-4, 1.0 - 1e-4)) if is_binary else float(np.mean(y_a))
    if len(y_a) < 8 or float(np.std(y_a)) < 1e-12:
        reason = "too_few_arm_rows" if len(y_a) < 8 else "constant_arm_outcome"
        fallbacks.append({"stage": stage_label, "candidate": "all_arm_models", "reason": reason, "n_arm": int(len(y_a))})
        const_pair = (np.full(n_va, ym, dtype=np.float64), np.full(n_q, ym, dtype=np.float64) if bf_q is not None else None)
        return {k: const_pair for k in keys_expected}

    Xa_all = bf_a.concat()
    Xv_all = bf_va.concat()
    Xq_all = bf_q.concat() if bf_q is not None else None
    Xc_a = bf_a.compact_matrix()
    Xc_v = bf_va.compact_matrix()
    Xc_q = bf_q.compact_matrix() if bf_q is not None else None

    use_3way = (mode == "full") and (not v33_deep)
    marg_y = _marginal_relevance_scores(Xc_a, y_a)
    if use_r9_nonlinear_screen:
        marg_y = np.maximum(marg_y, np.maximum(_harmonic_1d_marginal_scores(Xc_a, y_a), _quantile_bin_1d_marginal_scores(Xc_a, y_a)))
    rel = _interaction_augmented_scores(
        Xc_a,
        marg_y,
        y_a - float(np.mean(y_a)),
        include_3way=use_3way,
        use_wide_2way=use_r9_nonlinear_screen,
    )
    do_hd_screen = bool((v33_deep or screen_highdim) and Xc_a.shape[1] > 64)
    n_cblocks_a = len(bf_a.compact_block_slices())
    if do_hd_screen:
        hd_cols = _modality_balanced_screen_cols(
            bf_a, Xc_a, rel, mult=1.7, min_k=4, max_k=32
        )
        Xc_a_nl = Xc_a[:, hd_cols]
        Xc_v_nl = Xc_v[:, hd_cols]
        Xc_q_nl = Xc_q[:, hd_cols] if Xc_q is not None else None
        rel_nl = rel[hd_cols]
        ad = _CanonicalFeatureAdapter(max_cols=32)
        Xt_a = ad.fit_transform(Xc_a_nl, scores=rel_nl)
        Xt_v = ad.transform(Xc_v_nl)
        Xt_q = ad.transform(Xc_q_nl) if Xc_q_nl is not None else None
        if use_d5 and n_cblocks_a >= 2:
            hd_wide_a = _modality_balanced_screen_cols(
                bf_a, Xc_a, rel, mult=1.5, min_k=8, max_k=64
            )
            Xc_a_w = Xc_a[:, hd_wide_a]
            Xc_v_w = Xc_v[:, hd_wide_a]
            Xc_q_w = Xc_q[:, hd_wide_a] if Xc_q is not None else None
            rel_w = rel[hd_wide_a]
            ad_wa = _CanonicalFeatureAdapter(max_cols=64)
            Xt_a_w = ad_wa.fit_transform(Xc_a_w, scores=rel_w)
            Xt_v_w = ad_wa.transform(Xc_v_w)
            Xt_q_w = ad_wa.transform(Xc_q_w) if Xc_q_w is not None else None
        else:
            Xc_a_w, Xc_v_w, Xc_q_w, rel_w = Xc_a_nl, Xc_v_nl, Xc_q_nl, rel_nl
            Xt_a_w, Xt_v_w, Xt_q_w = Xt_a, Xt_v, Xt_q
    else:
        Xc_a_nl, Xc_v_nl, Xc_q_nl, rel_nl = Xc_a, Xc_v, Xc_q, rel
        ad = _CanonicalFeatureAdapter(max_cols=48)
        Xt_a = ad.fit_transform(Xc_a, scores=rel)
        Xt_v = ad.transform(Xc_v)
        Xt_q = ad.transform(Xc_q) if Xc_q is not None else None
        Xc_a_w, Xc_v_w, Xc_q_w, rel_w = Xc_a_nl, Xc_v_nl, Xc_q_nl, rel_nl
        Xt_a_w, Xt_v_w, Xt_q_w = Xt_a, Xt_v, Xt_q

    cv_sp = (
        inner_cv_folds
        if (inner_cv_folds is not None or not v33_deep)
        else (
            _swap_symmetric_folds((y_a > 0.5).astype(np.int8), 2, seed=seed + 5)
            if is_binary
            else (np.arange(len(y_a), dtype=np.int64) % 2)
        )
    )
    n_et = 40 if is_refit else 20
    n_lgb = 50 if is_refit else 30
    if use_r9_nonlinear_screen:
        mc_d5 = max(10, int(round(0.02 * float(len(y_a)))))
        n_lgb_d5 = 80 if is_refit else 45
    else:
        mc_d5 = max(15, int(round(0.04 * float(len(y_a)))))
        n_lgb_d5 = n_lgb
    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    if is_binary:
        out["m_block"] = _fit_joint_block_logistic(bf_a, bf_va, bf_q, y_a, inner_cv_folds)[:2]
        out["m_lgb"] = _fit_lgb_binary(Xt_a, Xt_v, Xt_q, y_a, n_estimators=n_lgb, seed=seed)
        if use_d5:
            out["m_lgb_d5"] = _fit_lgb_binary(
                Xt_a_w, Xt_v_w, Xt_q_w, y_a,
                n_estimators=n_lgb_d5, max_depth=5, num_leaves=15,
                min_child_samples=mc_d5, reg_lambda_mult=1.5, seed=seed + 131,
            )
        out["m_et"] = _fit_extratrees_binary(
            Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, scores=rel_nl, n_estimators=n_et, max_depth=6, seed=seed + 19,
            r9_smooth_max_features=use_r9_nonlinear_screen,
        )
        if v33_deep:
            out["m_ms_kernel"] = _fit_multiscale_rbf_laplacian_model(
                Xc_a_w, Xc_v_w, Xc_q_w, y_a, inner_cv_folds, is_binary=True, scores=rel_w
            )[1:]
            out["m_resmlp"] = _fit_residual_mlp_model(
                Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, is_binary=True, scores=rel_nl, is_refit=is_refit, seed=seed + 29,
                fallbacks=fallbacks, stage_label=f"{stage_label}_m_resmlp",
            )[1:]
        else:
            out["m_iso_rbf"] = _fit_nystrom_kernel_model(
                Xc_a_nl if do_hd_screen else Xc_a,
                Xc_v_nl if do_hd_screen else Xc_v,
                Xc_q_nl if do_hd_screen else Xc_q,
                y_a, inner_cv_folds, is_binary=True, isotropic=True
            )[1:]
        if use_small_sparse:
            if Xt_a.shape[1] > 0:
                b0_m, w_m = _fit_l2_logistic_cv(Xt_a, y_a, inner_cv_folds, lam_grid=(24.0, 6.0, 1.5))
                pv_m = np.clip(expit(np.clip(b0_m + Xt_v @ w_m, -30.0, 30.0)), _EPS, 1.0 - _EPS)
                pq_m = np.clip(expit(np.clip(b0_m + _row_indep_matvec(Xt_q, w_m), -30.0, 30.0)), _EPS, 1.0 - _EPS) if Xt_q is not None else None
                out["m_sparse_fast"] = (pv_m, pq_m)
            else:
                out["m_sparse_fast"] = (np.full(n_va, ym), np.full(n_q, ym) if bf_q is not None else None)
        if mode == "full":
            out["m_l1"] = _fit_sparse_l1_logistic(Xa_all, Xv_all, Xq_all, y_a, cv_sp)
            out["m_pair_spline"] = _fit_pair_spline_model(
                Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, inner_cv_folds, is_binary=True, rel_scores=rel_nl,
                include_3way=use_3way, use_rich_1d_basis=use_r9_nonlinear_screen,
            )[1:]
            out["m_ard_kernel"] = _fit_nystrom_kernel_model(
                Xc_a_w, Xc_v_w, Xc_q_w, y_a, inner_cv_folds, is_binary=True, ard_scores=rel_w, isotropic=False
            )[1:]
            if use_r9_nonlinear_screen and v33_deep:
                out["m_add_gam"] = _fit_additive_multiscale_1d_rkhs_model(
                    Xc_a, Xc_v, Xc_q, y_a, inner_cv_folds, is_binary=True, rel_scores=rel
                )[1:]
        return out

    jb_m = _fit_joint_block_ridge(bf_a, y_a, allow_null_primary=True)
    out["m_block"] = (jb_m.predict(bf_va), jb_m.predict(bf_q) if bf_q is not None else None)
    _, lgb_v, lgb_q = _fit_lgb_reg(Xt_a, Xt_v, Xt_q, y_a, n_estimators=n_lgb, seed=seed)
    out["m_lgb"] = (lgb_v, lgb_q)
    if use_d5:
        _, lgb5_v, lgb5_q = _fit_lgb_reg(
            Xt_a_w, Xt_v_w, Xt_q_w, y_a,
            n_estimators=n_lgb_d5, max_depth=5, num_leaves=15,
            min_child_samples=mc_d5, reg_lambda_mult=1.5, seed=seed + 131,
        )
        out["m_lgb_d5"] = (lgb5_v, lgb5_q)
    out["m_et"] = _fit_extratrees_reg(
        Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, scores=rel_nl, n_estimators=n_et, max_depth=6, seed=seed + 19,
    )[1:]
    if v33_deep:
        out["m_ms_kernel"] = _fit_multiscale_rbf_laplacian_model(
            Xc_a_w, Xc_v_w, Xc_q_w, y_a, inner_cv_folds, is_binary=False, scores=rel_w
        )[1:]
        out["m_resmlp"] = _fit_residual_mlp_model(
            Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, is_binary=False, scores=rel_nl, is_refit=is_refit, seed=seed + 29,
            anti_symmetrize=bool(use_r9_nonlinear_screen or use_r9_anti_sym), fallbacks=fallbacks, stage_label=f"{stage_label}_m_resmlp",
        )[1:]
    else:
        out["m_iso_rbf"] = _fit_nystrom_kernel_model(
            Xc_a_nl if do_hd_screen else Xc_a,
            Xc_v_nl if do_hd_screen else Xc_v,
            Xc_q_nl if do_hd_screen else Xc_q,
            y_a, inner_cv_folds, is_binary=False, isotropic=True
        )[1:]
    if use_small_sparse:
        out["m_sparse_fast"] = _fit_js_isis_ridge(
            Xa_all, Xv_all, Xq_all, y_a, np.ones(len(y_a), dtype=np.float64), c_thr=1.50
        )[1:]
    if mode == "full":
        out["m_sparse"] = _fit_sparse_elasticnet(Xa_all, Xv_all, Xq_all, y_a, cv_sp)[1:]
        if v33_deep:
            out["m_lasso"] = _fit_sparse_lasso_v33(Xa_all, Xv_all, Xq_all, y_a, cv_sp)[1:]
        out["m_pair_spline"] = _fit_pair_spline_model(
            Xc_a_nl, Xc_v_nl, Xc_q_nl, y_a, inner_cv_folds, is_binary=False, rel_scores=rel_nl,
            include_3way=use_3way, use_rich_1d_basis=use_r9_nonlinear_screen,
        )[1:]
        out["m_ard_kernel"] = _fit_nystrom_kernel_model(
            Xc_a_w, Xc_v_w, Xc_q_w, y_a, inner_cv_folds, is_binary=False, ard_scores=rel_w, isotropic=False
        )[1:]
        if use_r9_nonlinear_screen and v33_deep:
            out["m_add_gam"] = _fit_additive_multiscale_1d_rkhs_model(
                Xc_a, Xc_v, Xc_q, y_a, inner_cv_folds, is_binary=False, rel_scores=rel
            )[1:]
        out["m_mr_huber_lin"] = _fit_mr_huber_linear(jb_m, bf_a, bf_va, bf_q, y_a, inner_cv_folds)
        out["m_mr_huber_lgb"] = _fit_mr_huber_lgb(Xt_a, Xt_v, Xt_q, y_a, n_estimators=n_lgb, seed=seed + 17)
    return out


@_with_r9_canon_tiebreak
def _fit_pooled_s_outcome_candidates(
    bf_sub: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    a_sub: np.ndarray,
    y_sub: np.ndarray,
    inner_cv_folds: np.ndarray | None,
    *,
    is_binary: bool,
    is_refit: bool,
    seed: int,
    sent_sub: SentenceSetSplit | None = None,
    sent_va: SentenceSetSplit | None = None,
    sent_q: SentenceSetSplit | None = None,
    use_centered_tensor: bool = False,
    use_mkl_signed_interactions: bool | None = None,
    use_r9_nonlinear_screen: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray | None]], dict[str, tuple[np.ndarray, np.ndarray | None]]]:
    """Swap-symmetric pooled S-learner outcome candidates (m_block_pool, m_lgb_pool, m_mkl_tensor_pool) on full n_sub.

    Borrows full two-arm sample size for shared high-order confounding while allowing separate
    penalties on treatment main effect (``s_arm_main``) and treatment-covariate interactions
    (``s_arm_inter``). Symmetrizing over ``+s`` and ``-s`` guarantees exact ``A <-> 1 - A``
    equivariance and zero downside when HTE is strong (gated by inner-CV simplex stacking).
    """
    n_sub = bf_sub.n_rows
    n_va = bf_va.n_rows
    n_q = 0 if bf_q is None else bf_q.n_rows
    a_arr = np.asarray(a_sub, dtype=np.float64)
    m0_s = a_arr < 0.5
    m1_s = ~m0_s
    y_mean_all = float(np.clip(np.mean(y_sub), 1e-4, 1.0 - 1e-4)) if is_binary else float(np.mean(y_sub))
    y0_c = float(np.clip(np.mean(y_sub[m0_s]), 1e-4, 1.0 - 1e-4)) if (is_binary and np.any(m0_s)) else (
        float(np.mean(y_sub[m0_s])) if np.any(m0_s) else y_mean_all
    )
    y1_c = float(np.clip(np.mean(y_sub[m1_s]), 1e-4, 1.0 - 1e-4)) if (is_binary and np.any(m1_s)) else (
        float(np.mean(y_sub[m1_s])) if np.any(m1_s) else y_mean_all
    )
    if n_sub < 20 or int(np.sum(m0_s)) < 4 or int(np.sum(m1_s)) < 4 or float(np.std(y_sub)) < 1e-12:
        c0 = (np.full(n_va, y0_c, dtype=np.float64), np.full(n_q, y0_c, dtype=np.float64) if bf_q is not None else None)
        c1 = (np.full(n_va, y1_c, dtype=np.float64), np.full(n_q, y1_c, dtype=np.float64) if bf_q is not None else None)
        d0_fb = {"m_block_pool": c0, "m_lgb_pool": c0, "m_kernel_pool": c0, "m_ps_pool": c0, "m_mkl_tensor_pool": c0}
        d1_fb = {"m_block_pool": c1, "m_lgb_pool": c1, "m_kernel_pool": c1, "m_ps_pool": c1, "m_mkl_tensor_pool": c1}
        if use_r9_nonlinear_screen and is_binary:
            d0_fb["m_et_pool"] = c0
            d0_fb["m_ard_pool"] = c0
            d1_fb["m_et_pool"] = c1
            d1_fb["m_ard_pool"] = c1
        return d0_fb, d1_fb

    if sent_sub is not None and sent_sub.active:
        bf_sub, bf_va, bf_q = _attach_text_embed_set_if_active(
            bf_sub, bf_va, bf_q, sent_sub, sent_va, sent_q
        )

    s_sub = np.where(m1_s, 1.0, -1.0)
    Xc_sub = bf_sub.compact_matrix()
    Xc_va = bf_va.compact_matrix()
    Xc_q = bf_q.compact_matrix() if bf_q is not None else None
    marg_yp = _marginal_relevance_scores(Xc_sub, y_sub)
    if use_r9_nonlinear_screen:
        marg_yp = np.maximum(marg_yp, np.maximum(_harmonic_1d_marginal_scores(Xc_sub, y_sub), _quantile_bin_1d_marginal_scores(Xc_sub, y_sub)))
    rel_y = _interaction_augmented_scores(
        Xc_sub, marg_yp, y_sub - float(np.mean(y_sub)), include_3way=False, use_wide_2way=use_r9_nonlinear_screen
    )
    rel_a = _marginal_relevance_scores(Xc_sub, s_sub)
    if use_r9_nonlinear_screen:
        rel_a = np.maximum(rel_a, np.maximum(_harmonic_1d_marginal_scores(Xc_sub, s_sub), _quantile_bin_1d_marginal_scores(Xc_sub, s_sub)))
        rel_a = _interaction_augmented_scores(Xc_sub, rel_a, s_sub - float(np.mean(s_sub)), include_3way=False, use_wide_2way=True)

    # 1. Pooled block-penalized linear/logistic S-learner (separate penalties for s_arm_main & s_arm_inter)
    k_int = min(12, Xc_sub.shape[1])
    if k_int > 0:
        comb_r = np.maximum(rel_y, 0.7 * rel_a)
        keys_c = _canonical_col_keys(Xc_sub, sign_canonicalize=True)
        int_cols = np.asarray(
            sorted(range(Xc_sub.shape[1]), key=lambda j: (-round(float(comb_r[j]), 7), keys_c[j]))[:k_int],
            dtype=np.int64,
        )
        mu_i = np.mean(Xc_sub[:, int_cols], axis=0)
        sd_i = np.maximum(np.std(Xc_sub[:, int_cols] - mu_i[None, :], axis=0), 1e-8)
        Zi_sub = np.clip((Xc_sub[:, int_cols] - mu_i[None, :]) / sd_i[None, :], -6.0, 6.0)
        Zi_va = np.clip((Xc_va[:, int_cols] - mu_i[None, :]) / sd_i[None, :], -6.0, 6.0)
        Zi_q = np.clip((Xc_q[:, int_cols] - mu_i[None, :]) / sd_i[None, :], -6.0, 6.0) if Xc_q is not None else None
    else:
        Zi_sub = np.zeros((n_sub, 0), dtype=np.float64)
        Zi_va = np.zeros((n_va, 0), dtype=np.float64)
        Zi_q = np.zeros((n_q, 0), dtype=np.float64) if Xc_q is not None else None

    def _with_s(bf_b: _BlockBundle, Zi_b: np.ndarray, s_vec: np.ndarray) -> _BlockBundle:
        bf_1 = _attach_single_mil_block(bf_b, s_vec[:, None], ["s_arm_main__0"], block_name="s_arm_main")
        if Zi_b.shape[1] > 0:
            inter = s_vec[:, None] * Zi_b
            bf_1 = _attach_single_mil_block(
                bf_1, inter, [f"s_arm_inter__{j:02d}" for j in range(Zi_b.shape[1])], block_name="s_arm_inter"
            )
        return bf_1

    s_va_neg = np.full(n_va, -1.0, dtype=np.float64)
    s_va_pos = np.full(n_va, 1.0, dtype=np.float64)
    s_q_neg = np.full(n_q, -1.0, dtype=np.float64)
    s_q_pos = np.full(n_q, 1.0, dtype=np.float64)

    # Single exact-symmetric block-penalized ridge/logistic fit: s_arm_main and s_arm_inter
    # strictly negate as entire blocks under A <-> 1 - A, leaving Gram matrices, LOO lambdas,
    # and L2-penalized logistic solutions algebraically identical with negated arm weights!
    bf_tr_s = _with_s(bf_sub, Zi_sub, s_sub)
    bf_va_0 = _with_s(bf_va, Zi_va, s_va_neg)
    bf_va_1 = _with_s(bf_va, Zi_va, s_va_pos)
    bf_q_0 = _with_s(bf_q, Zi_q, s_q_neg) if (bf_q is not None and Zi_q is not None) else None
    bf_q_1 = _with_s(bf_q, Zi_q, s_q_pos) if (bf_q is not None and Zi_q is not None) else None
    jb_s = _fit_joint_block_ridge(bf_tr_s, y_sub, allow_null_primary=True)
    if is_binary:
        X_tr_bs, lam_ref_s = jb_s.build_scaled_matrix(bf_tr_s)
        X_va_0s, _ = jb_s.build_scaled_matrix(bf_va_0)
        X_va_1s, _ = jb_s.build_scaled_matrix(bf_va_1)
        X_q_0s = jb_s.build_scaled_matrix(bf_q_0)[0] if bf_q_0 is not None else None
        X_q_1s = jb_s.build_scaled_matrix(bf_q_1)[0] if bf_q_1 is not None else None
        base_s = float(np.clip(lam_ref_s * 0.25, 0.25, 80.0))
        grid_s = (base_s * 8.0, base_s * 2.0, base_s * 0.5, base_s * 0.15)
        cv_s = inner_cv_folds if is_refit else None
        b0_s, w_s = _fit_l2_logistic_cv(X_tr_bs, y_sub, cv_s, lam_grid=grid_s)
        blk_0 = (
            np.clip(expit(np.clip(b0_s + X_va_0s @ w_s, -30.0, 30.0)), _EPS, 1.0 - _EPS),
            np.clip(expit(np.clip(b0_s + _row_indep_matvec(X_q_0s, w_s), -30.0, 30.0)), _EPS, 1.0 - _EPS) if X_q_0s is not None else None,
        )
        blk_1 = (
            np.clip(expit(np.clip(b0_s + X_va_1s @ w_s, -30.0, 30.0)), _EPS, 1.0 - _EPS),
            np.clip(expit(np.clip(b0_s + _row_indep_matvec(X_q_1s, w_s), -30.0, 30.0)), _EPS, 1.0 - _EPS) if X_q_1s is not None else None,
        )
    else:
        blk_0 = (jb_s.predict(bf_va_0), jb_s.predict(bf_q_0) if bf_q_0 is not None else None)
        blk_1 = (jb_s.predict(bf_va_1), jb_s.predict(bf_q_1) if bf_q_1 is not None else None)

    # 2. Pooled nonlinear S-learners (m_lgb_pool, m_kernel_pool, m_ps_pool) with exact (+s, -s)
    #    swap symmetrization: adapt X FIRST via _CanonicalFeatureAdapter and append uncentered
    #    s in {-1, +1} afterwards so treatment-imbalance centering never breaks A <-> 1 - A symmetry.
    n_cblocks_p = len(bf_sub.compact_block_slices())
    comb_sc_p = np.maximum(rel_y, 0.5 * rel_a)
    if Xc_sub.shape[1] > 64:
        max_kp = 64 if n_cblocks_p >= 2 else 32
        hd_p = _modality_balanced_screen_cols(
            bf_sub, Xc_sub, rel_y, aux_scores=rel_a, mult=(1.5 if n_cblocks_p >= 2 else 1.7), min_k=(8 if n_cblocks_p >= 2 else 4), max_k=max_kp
        )
        ad_p = _CanonicalFeatureAdapter(max_cols=max_kp)
        Xt_sub = ad_p.fit_transform(Xc_sub[:, hd_p], scores=comb_sc_p[hd_p])
        Xt_va = ad_p.transform(Xc_va[:, hd_p])
        Xt_q = ad_p.transform(Xc_q[:, hd_p]) if Xc_q is not None else None
        rel_p_w = comb_sc_p[hd_p]
        hd_ps = _modality_balanced_screen_cols(bf_sub, Xc_sub, rel_y, aux_scores=rel_a, mult=1.7, min_k=4, max_k=32)
        ad_ps = _CanonicalFeatureAdapter(max_cols=32)
        Xps_sub = ad_ps.fit_transform(Xc_sub[:, hd_ps], scores=comb_sc_p[hd_ps])
        Xps_va = ad_ps.transform(Xc_va[:, hd_ps])
        Xps_q = ad_ps.transform(Xc_q[:, hd_ps]) if Xc_q is not None else None
        rel_ps = comb_sc_p[hd_ps]
    else:
        ad_p = _CanonicalFeatureAdapter(max_cols=48)
        Xt_sub = ad_p.fit_transform(Xc_sub, scores=comb_sc_p)
        Xt_va = ad_p.transform(Xc_va)
        Xt_q = ad_p.transform(Xc_q) if Xc_q is not None else None
        rel_p_w = comb_sc_p
        Xps_sub, Xps_va, Xps_q, rel_ps = Xt_sub, Xt_va, Xt_q, comb_sc_p

    n_lgb_p = 55 if is_refit else 35
    mc_p = max(15, int(round(0.03 * float(n_sub))))

    def _fit_one_lgb_s(sign_flip: float) -> tuple[tuple[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]:
        X_tr_p = np.column_stack([Xt_sub, sign_flip * s_sub])
        X_va_both = np.vstack(
            [np.column_stack([Xt_va, sign_flip * s_va_neg]), np.column_stack([Xt_va, sign_flip * s_va_pos])]
        )
        X_q_both = (
            np.vstack([np.column_stack([Xt_q, sign_flip * s_q_neg]), np.column_stack([Xt_q, sign_flip * s_q_pos])])
            if Xt_q is not None
            else None
        )
        if is_binary:
            pv_b, pq_b = _fit_lgb_binary(
                X_tr_p, X_va_both, X_q_both, y_sub,
                n_estimators=n_lgb_p, max_depth=5, num_leaves=15,
                min_child_samples=mc_p, reg_lambda_mult=1.5, seed=seed + 173,
            )
        else:
            _, pv_b, pq_b = _fit_lgb_reg(
                X_tr_p, X_va_both, X_q_both, y_sub,
                n_estimators=n_lgb_p, max_depth=5, num_leaves=15,
                min_child_samples=mc_p, reg_lambda_mult=1.5, seed=seed + 173,
            )
        p0v_l, p1v_l = pv_b[:n_va], pv_b[n_va:]
        p0q_l = pq_b[:n_q] if pq_b is not None else None
        p1q_l = pq_b[n_q:] if pq_b is not None else None
        return (p0v_l, p0q_l), (p1v_l, p1q_l)

    (l0v_p, l0q_p), (l1v_p, l1q_p) = _fit_one_lgb_s(1.0)
    (l0v_n, l0q_n), (l1v_n, l1q_n) = _fit_one_lgb_s(-1.0)
    lgb_0 = (
        0.5 * (l0v_p + l0v_n),
        0.5 * (l0q_p + l0q_n) if (l0q_p is not None and l0q_n is not None) else None,
    )
    lgb_1 = (
        0.5 * (l1v_p + l1v_n),
        0.5 * (l1q_p + l1q_n) if (l1q_p is not None and l1q_n is not None) else None,
    )

    # 3. Pooled multi-scale RBF+Laplacian kernel S-learner (m_kernel_pool) & Pair+3-way spline
    #    S-learner (m_ps_pool), both strictly (+s, -s) symmetrized for exact A <-> 1 - A invariance.
    def _fit_one_kernel_s(sign_flip: float) -> tuple[tuple[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]:
        X_tr_k = np.column_stack([Xt_sub, sign_flip * s_sub])
        X_va_both = np.vstack(
            [np.column_stack([Xt_va, sign_flip * s_va_neg]), np.column_stack([Xt_va, sign_flip * s_va_pos])]
        )
        X_q_both = (
            np.vstack([np.column_stack([Xt_q, sign_flip * s_q_neg]), np.column_stack([Xt_q, sign_flip * s_q_pos])])
            if Xt_q is not None
            else None
        )
        s_max = float(np.max(rel_p_w)) if rel_p_w.size > 0 else 1.0
        sc_k = np.concatenate([_marginal_relevance_scores(Xt_sub, y_sub), [s_max]])
        _, pv_b, pq_b = _fit_multiscale_rbf_laplacian_model(
            X_tr_k, X_va_both, X_q_both, y_sub, inner_cv_folds if is_refit else None,
            is_binary=is_binary, scores=sc_k,
        )
        p0v_k, p1v_k = pv_b[:n_va], pv_b[n_va:]
        p0q_k = pq_b[:n_q] if pq_b is not None else None
        p1q_k = pq_b[n_q:] if pq_b is not None else None
        return (p0v_k, p0q_k), (p1v_k, p1q_k)

    (k0v_p, k0q_p), (k1v_p, k1q_p) = _fit_one_kernel_s(1.0)
    (k0v_n, k0q_n), (k1v_n, k1q_n) = _fit_one_kernel_s(-1.0)
    ker_0 = (
        0.5 * (k0v_p + k0v_n),
        0.5 * (k0q_p + k0q_n) if (k0q_p is not None and k0q_n is not None) else None,
    )
    ker_1 = (
        0.5 * (k1v_p + k1v_n),
        0.5 * (k1q_p + k1q_n) if (k1q_p is not None and k1q_n is not None) else None,
    )

    def _fit_one_ps_s(sign_flip: float) -> tuple[tuple[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]:
        X_tr_ps = np.column_stack([Xps_sub, sign_flip * s_sub])
        X_va_both = np.vstack(
            [np.column_stack([Xps_va, sign_flip * s_va_neg]), np.column_stack([Xps_va, sign_flip * s_va_pos])]
        )
        X_q_both = (
            np.vstack([np.column_stack([Xps_q, sign_flip * s_q_neg]), np.column_stack([Xps_q, sign_flip * s_q_pos])])
            if Xps_q is not None
            else None
        )
        s_max_ps = float(np.max(rel_ps)) if rel_ps.size > 0 else 1.0
        sc_ps = np.concatenate([rel_ps if use_r9_nonlinear_screen else _marginal_relevance_scores(Xps_sub, y_sub), [s_max_ps]])
        _, pv_b, pq_b = _fit_pair_spline_model(
            X_tr_ps, X_va_both, X_q_both, y_sub, inner_cv_folds if is_refit else None,
            is_binary=is_binary, rel_scores=sc_ps, include_3way=True,
            use_rich_1d_basis=use_r9_nonlinear_screen,
        )
        p0v_s, p1v_s = pv_b[:n_va], pv_b[n_va:]
        p0q_s = pq_b[:n_q] if pq_b is not None else None
        p1q_s = pq_b[n_q:] if pq_b is not None else None
        return (p0v_s, p0q_s), (p1v_s, p1q_s)

    (ps0v_p, ps0q_p), (ps1v_p, ps1q_p) = _fit_one_ps_s(1.0)
    (ps0v_n, ps0q_n), (ps1v_n, ps1q_n) = _fit_one_ps_s(-1.0)
    ps_0 = (
        0.5 * (ps0v_p + ps0v_n),
        0.5 * (ps0q_p + ps0q_n) if (ps0q_p is not None and ps0q_n is not None) else None,
    )
    ps_1 = (
        0.5 * (ps1v_p + ps1v_n),
        0.5 * (ps1q_p + ps1q_n) if (ps1q_p is not None and ps1q_n is not None) else None,
    )
    # 4. Round 3 Memo #3: Per-modality MKL-Tensor pooled S-learner (m_mkl_tensor_pool),
    #    algebraically exact-symmetric under A <-> 1 - A via s_arm_main & s_arm_inter!
    ev_b_mp: list[Mapping[str, np.ndarray] | None] = [bf_va.blocks]
    ev_s_mp: list[SentenceSetSplit | None] = [sent_va]
    if bf_q is not None:
        ev_b_mp.append(bf_q.blocks)
        ev_s_mp.append(sent_q)
    # None preserves the original bundled opt-in. Explicit booleans permit
    # independent comparisons with either structured-kernel representation.
    if use_mkl_signed_interactions is None:
        use_mkl_signed_interactions = use_centered_tensor
    sentence_spectra: dict[str, list[float]] = {}
    kb_tr_m, kb_evs_m, kfn_m, kord_m = build_mkl_tensor_feature_dicts(
        bf_sub.blocks, ev_b_mp, sent_sub, ev_s_mp,
        max_rank_struct=32, max_rank_text=48, max_rank_tensor=32,
        use_centered_tensor=use_centered_tensor,
        sentence_spectra_out=sentence_spectra if use_mkl_signed_interactions else None,
        include_sem_and_struct_tensors=use_r9_nonlinear_screen,
    )
    if kord_m:
        bf_mkl_sub = _BlockBundle(kb_tr_m, kfn_m, kord_m)
        bf_mkl_va = _BlockBundle(kb_evs_m[0], kfn_m, kord_m)
        bf_mkl_q = _BlockBundle(kb_evs_m[1], kfn_m, kord_m) if bf_q is not None else None

        # Two leading training axes per sentence or product block (at most 12).
        # Keep the training spectral scaling and let block ridge penalize or drop
        # the entire signed block independently of the main and raw interactions.
        signed_axes: list[tuple[str, int]] = []
        for key, spectrum in sentence_spectra.items():
            stop = min(2, len(spectrum))
            # A partial eigenspace would depend on the arbitrary eigenbasis.
            # Use the same relative resolution as the spectral feature map.
            while 0 < stop < len(spectrum) and spectrum[stop - 1] - spectrum[stop] <= 1e-6 * spectrum[0]:
                stop -= 1
            signed_axes.extend((key, j) for j in range(stop))

        def _with_mkl_s(bf: _BlockBundle, Zi: np.ndarray, s: np.ndarray) -> _BlockBundle:
            out = _with_s(bf, Zi, s)
            if not signed_axes:
                return out
            Z = np.column_stack([bf.blocks[key][:, j] for key, j in signed_axes])
            return _attach_single_mil_block(
                out, s[:, None] * Z, [f"s_arm_{kfn_m[key][j]}" for key, j in signed_axes],
                block_name="s_arm_mkl",
            )

        bf_ms_tr = _with_mkl_s(bf_mkl_sub, Zi_sub, s_sub)
        bf_ms_v0 = _with_mkl_s(bf_mkl_va, Zi_va, s_va_neg)
        bf_ms_v1 = _with_mkl_s(bf_mkl_va, Zi_va, s_va_pos)
        bf_ms_q0 = _with_mkl_s(bf_mkl_q, Zi_q, s_q_neg) if (bf_mkl_q is not None and Zi_q is not None) else None
        bf_ms_q1 = _with_mkl_s(bf_mkl_q, Zi_q, s_q_pos) if (bf_mkl_q is not None and Zi_q is not None) else None
        jb_ms = _fit_joint_block_ridge(bf_ms_tr, y_sub, allow_null_primary=True)
        if is_binary:
            X_tr_ms, lam_ref_ms = jb_ms.build_scaled_matrix(bf_ms_tr)
            X_v0_ms, _ = jb_ms.build_scaled_matrix(bf_ms_v0)
            X_v1_ms, _ = jb_ms.build_scaled_matrix(bf_ms_v1)
            X_q0_ms = jb_ms.build_scaled_matrix(bf_ms_q0)[0] if bf_ms_q0 is not None else None
            X_q1_ms = jb_ms.build_scaled_matrix(bf_ms_q1)[0] if bf_ms_q1 is not None else None
            base_ms = float(np.clip(lam_ref_ms * 0.25, 0.25, 80.0))
            grid_ms = (base_ms * 8.0, base_ms * 2.0, base_ms * 0.5, base_ms * 0.15)
            b0_ms, w_ms = _fit_l2_logistic_cv(X_tr_ms, y_sub, inner_cv_folds if is_refit else None, lam_grid=grid_ms)
            mkl_0 = (
                np.clip(expit(np.clip(b0_ms + X_v0_ms @ w_ms, -30.0, 30.0)), _EPS, 1.0 - _EPS),
                np.clip(expit(np.clip(b0_ms + _row_indep_matvec(X_q0_ms, w_ms), -30.0, 30.0)), _EPS, 1.0 - _EPS) if X_q0_ms is not None else None,
            )
            mkl_1 = (
                np.clip(expit(np.clip(b0_ms + X_v1_ms @ w_ms, -30.0, 30.0)), _EPS, 1.0 - _EPS),
                np.clip(expit(np.clip(b0_ms + _row_indep_matvec(X_q1_ms, w_ms), -30.0, 30.0)), _EPS, 1.0 - _EPS) if X_q1_ms is not None else None,
            )
        else:
            mkl_0 = (jb_ms.predict(bf_ms_v0), jb_ms.predict(bf_ms_q0) if bf_ms_q0 is not None else None)
            mkl_1 = (jb_ms.predict(bf_ms_v1), jb_ms.predict(bf_ms_q1) if bf_ms_q1 is not None else None)
    else:
        mkl_0, mkl_1 = blk_0, blk_1

    out0_pool = {"m_block_pool": blk_0, "m_lgb_pool": lgb_0, "m_kernel_pool": ker_0, "m_ps_pool": ps_0, "m_mkl_tensor_pool": mkl_0}
    out1_pool = {"m_block_pool": blk_1, "m_lgb_pool": lgb_1, "m_kernel_pool": ker_1, "m_ps_pool": ps_1, "m_mkl_tensor_pool": mkl_1}
    if use_r9_nonlinear_screen and is_binary:
        # Exact (+s, -s) swap-symmetrized pooled ExtraTrees & ARD-Kernel S-learners for binary
        # outcomes: eliminates arm-split regularization-induced confounding on skewed/RIC binary laws.
        n_et_p = 40 if is_refit else 20
        marg_xt_p = _marginal_relevance_scores(Xt_sub, y_sub)
        s_top_p = max(float(np.max(marg_xt_p)) if marg_xt_p.size > 0 else 0.0, float(np.max(rel_p_w)) if rel_p_w.size > 0 else 0.0) + 1.0
        sc_et_p = np.concatenate([marg_xt_p, [s_top_p]])
        sc_ard_p = np.concatenate([marg_xt_p, [max(float(np.max(marg_xt_p)) if marg_xt_p.size > 0 else 1.0, float(np.max(rel_p_w)) if rel_p_w.size > 0 else 1.0)]])

        def _fit_one_et_s(sign_flip: float) -> tuple[tuple[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]:
            X_tr_e = np.column_stack([Xt_sub, sign_flip * s_sub])
            X_va_both = np.vstack(
                [np.column_stack([Xt_va, sign_flip * s_va_neg]), np.column_stack([Xt_va, sign_flip * s_va_pos])]
            )
            X_q_both = (
                np.vstack([np.column_stack([Xt_q, sign_flip * s_q_neg]), np.column_stack([Xt_q, sign_flip * s_q_pos])])
                if Xt_q is not None
                else None
            )
            pv_b, pq_b = _fit_extratrees_binary(
                X_tr_e, X_va_both, X_q_both, y_sub,
                scores=sc_et_p, n_estimators=n_et_p, max_depth=6, seed=seed + 193,
                r9_smooth_max_features=True,
            )
            return (pv_b[:n_va], pq_b[:n_q] if pq_b is not None else None), (pv_b[n_va:], pq_b[n_q:] if pq_b is not None else None)

        (et0v_p, et0q_p), (et1v_p, et1q_p) = _fit_one_et_s(1.0)
        (et0v_n, et0q_n), (et1v_n, et1q_n) = _fit_one_et_s(-1.0)
        out0_pool["m_et_pool"] = (
            0.5 * (et0v_p + et0v_n),
            0.5 * (et0q_p + et0q_n) if (et0q_p is not None and et0q_n is not None) else None,
        )
        out1_pool["m_et_pool"] = (
            0.5 * (et1v_p + et1v_n),
            0.5 * (et1q_p + et1q_n) if (et1q_p is not None and et1q_n is not None) else None,
        )

        def _fit_one_ard_s(sign_flip: float) -> tuple[tuple[np.ndarray, np.ndarray | None], tuple[np.ndarray, np.ndarray | None]]:
            X_tr_a = np.column_stack([Xt_sub, sign_flip * s_sub])
            X_va_both = np.vstack(
                [np.column_stack([Xt_va, sign_flip * s_va_neg]), np.column_stack([Xt_va, sign_flip * s_va_pos])]
            )
            X_q_both = (
                np.vstack([np.column_stack([Xt_q, sign_flip * s_q_neg]), np.column_stack([Xt_q, sign_flip * s_q_pos])])
                if Xt_q is not None
                else None
            )
            _, pv_b, pq_b = _fit_nystrom_kernel_model(
                X_tr_a, X_va_both, X_q_both, y_sub, inner_cv_folds if is_refit else None,
                is_binary=True, ard_scores=sc_ard_p, isotropic=False,
            )
            return (pv_b[:n_va], pq_b[:n_q] if pq_b is not None else None), (pv_b[n_va:], pq_b[n_q:] if pq_b is not None else None)

        (a0v_p, a0q_p), (a1v_p, a1q_p) = _fit_one_ard_s(1.0)
        (a0v_n, a0q_n), (a1v_n, a1q_n) = _fit_one_ard_s(-1.0)
        out0_pool["m_ard_pool"] = (
            0.5 * (a0v_p + a0v_n),
            0.5 * (a0q_p + a0q_n) if (a0q_p is not None and a0q_n is not None) else None,
        )
        out1_pool["m_ard_pool"] = (
            0.5 * (a1v_p + a1v_n),
            0.5 * (a1q_p + a1q_n) if (a1q_p is not None and a1q_n is not None) else None,
        )

    return out0_pool, out1_pool


def _susie_main_effect_r_fit(
    D: np.ndarray,
    y: np.ndarray,
    prior_w: np.ndarray,
    *,
    pi_tot: float = 0.80,
    n_comp: int = 6,
    g_mults: tuple[float, ...] = (0.02, 0.08, 0.30),
    n_sweeps: int = 8,
) -> np.ndarray:
    """Scale-mixture Sum-of-Single-Effects (SuSiE) main-effect R-learner backfitting.

    Operates on unit-Euclidean-norm columns ``D`` against orthogonal target ``y``.
    Strictly invariant to target scaling (including negative c < 0), sign flips,
    treatment swap A <-> 1-A, and column permutations (via canonical column ordering).
    """
    n, p = D.shape
    y_norm2 = float(np.dot(y, y))
    if p == 0 or n < 4 or not math.isfinite(y_norm2) or y_norm2 <= 1e-24:
        return np.zeros(p, dtype=np.float64)
    v0 = y_norm2 / float(n)
    var = v0
    g = float(n) * np.asarray(g_mults, dtype=np.float64)
    shrink = g / (1.0 + g)
    pw = np.asarray(prior_w, dtype=np.float64)
    pw_sum = float(np.sum(pw))
    if pw_sum <= 1e-12:
        return np.zeros(p, dtype=np.float64)
    pw = pw / pw_sum
    log_m = np.log(np.maximum(float(pi_tot) * pw[:, None] / float(len(g)), 1e-300)) - 0.5 * np.log1p(g)
    log_0 = math.log(max(1.0 - float(pi_tot), 1e-12))
    k = min(int(n_comp), p)
    parts = np.zeros((k, p), dtype=np.float64)
    fitted = np.zeros((k, n), dtype=np.float64)
    err = y.copy()
    for _ in range(int(n_sweeps)):
        chg = 0.0
        for c in range(k):
            err += fitted[c]
            inn = D.T @ err
            logits = log_m + 0.5 * ((inn[:, None] ** 2) / max(var, 1e-24)) * shrink
            sh = max(log_0, float(np.max(logits)))
            prob = np.exp(logits - sh)
            denom = math.exp(log_0 - sh) + float(np.sum(prob))
            if denom > 0.0 and math.isfinite(denom):
                prob /= denom
            else:
                prob[:] = 0.0
            upd = inn * (prob @ shrink)
            chg += float(np.sum((upd - parts[c]) ** 2))
            parts[c] = upd
            fitted[c] = D @ upd
            err -= fitted[c]
        err_v = float(np.dot(err, err)) / float(n)
        var = 0.1 * v0 + 0.9 * max(err_v, 0.3 * v0)
        if chg <= 1e-6 * v0:
            break
    return np.sum(parts, axis=0)


def _fit_wide_two_tier_lasso_r(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_q: np.ndarray | None,
    keep_mask: np.ndarray,
    A_tr: np.ndarray,
    W_tr: np.ndarray,
    R_tr: np.ndarray,
    w_prec_tr: np.ndarray,
    inner_cv_folds: np.ndarray | None,
    *,
    seed: int,
    screened_penalty_ratio: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fold-local two-stage Empirical Bayes SuSiE main-effect R-learner on full manual block.

    Stage 1 applies SuSiE scale-mixture spike-and-slab backfitting on wide-screen-selected
    columns ``S`` (shrinking non-modifier confounders/noise columns in ``S`` toward zero
    while preserving true modifiers without L1 bias). Stage 2 applies main-effect SuSiE on
    the complement columns ``S^c`` targeting the orthogonal Stage-1 residual, smoothly
    recovering moderate pure CATE modifiers missed by hard screening without quadratic
    prior dilution or winner's curse. Strictly swap-, affine-scale- (incl. c < 0),
    column-permutation-, and exact 0.0 query-batch-invariant.
    """
    del A_tr, inner_cv_folds, seed, screened_penalty_ratio
    n_tr = X_tr.shape[0]
    n_va = X_va.shape[0]
    n_q = 0 if X_q is None else X_q.shape[0]
    z_tr_0 = np.zeros(n_tr, dtype=np.float64)
    z_va_0 = np.zeros(n_va, dtype=np.float64)
    z_q_0 = np.zeros(n_q, dtype=np.float64) if X_q is not None else None
    if n_tr < 24 or X_tr.ndim != 2 or X_tr.shape[1] == 0:
        return z_tr_0, z_va_0, z_q_0

    sw = np.sqrt(np.maximum(w_prec_tr, 1e-12))
    v = sw * W_tr
    v2 = float(np.dot(v, v))
    if not math.isfinite(v2) or v2 <= 1e-10:
        return z_tr_0, z_va_0, z_q_0
    u_raw = sw * R_tr
    u = u_raw - v * (float(np.dot(v, u_raw)) / v2)
    if float(np.dot(u, u)) <= 1e-24:
        return z_tr_0, z_va_0, z_q_0

    # Strictly training-fold standardization + constant-column removal
    fin_tr = np.isfinite(X_tr)
    keep_m = np.asarray(keep_mask, dtype=bool).reshape(-1)
    if keep_m.size != X_tr.shape[1]:
        keep_m = np.ones(X_tr.shape[1], dtype=bool)
    cols_tr: list[np.ndarray] = []
    cols_va: list[np.ndarray] = []
    cols_q: list[np.ndarray] = []
    col_is_scr: list[bool] = []
    for j in range(X_tr.shape[1]):
        ft = fin_tr[:, j]
        if int(np.sum(ft)) < 4:
            continue
        obs = X_tr[ft, j]
        c_lo, c_hi = float(np.min(obs)), float(np.max(obs))
        if not (math.isfinite(c_lo) and math.isfinite(c_hi)) or c_hi <= c_lo:
            continue
        mu_j = float(np.mean(obs))
        zt = np.where(ft, X_tr[:, j] - mu_j, 0.0)
        sd_j = math.sqrt(float(np.mean(zt * zt)))
        if not math.isfinite(sd_j) or sd_j <= 1e-10:
            continue
        cols_tr.append(np.clip(zt / sd_j, -5.0, 5.0))
        zv = np.where(np.isfinite(X_va[:, j]), X_va[:, j] - mu_j, 0.0)
        cols_va.append(np.clip(zv / sd_j, -5.0, 5.0))
        if X_q is not None:
            zq = np.where(np.isfinite(X_q[:, j]), X_q[:, j] - mu_j, 0.0)
            cols_q.append(np.clip(zq / sd_j, -5.0, 5.0))
        col_is_scr.append(bool(keep_m[j]))
    if not cols_tr:
        return z_tr_0, z_va_0, z_q_0

    Zt = np.column_stack(cols_tr)
    Zv = np.column_stack(cols_va)
    Zq = np.column_stack(cols_q) if X_q is not None else None
    scr_arr = np.asarray(col_is_scr, dtype=bool)
    idx_s = np.flatnonzero(scr_arr)
    idx_c = np.flatnonzero(~scr_arr)
    v_w2 = v * v

    def _fit_stage_susie(
        idx_sub: np.ndarray,
        target_u: np.ndarray,
        *,
        pi_tot: float,
        n_comp: int,
        g_mults: tuple[float, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if idx_sub.size == 0:
            return z_tr_0, z_va_0, z_q_0
        Z_t = Zt[:, idx_sub]
        Z_v = Zv[:, idx_sub]
        Z_q = Zq[:, idx_sub] if Zq is not None else None
        # Canonical sign-invariant column order for bit-exact permutation invariance
        ck = _canonical_col_keys(Z_t, sign_canonicalize=True)
        ord_sub = sorted(range(Z_t.shape[1]), key=lambda idx: ck[idx])
        Z_t = Z_t[:, ord_sub]
        Z_v = Z_v[:, ord_sub]
        if Z_q is not None:
            Z_q = Z_q[:, ord_sub]

        # Remove weighted constant contrast & normalize design columns
        Z_cent = Z_t - (v_w2 @ Z_t) / v2
        D = v[:, None] * Z_cent
        norms = np.linalg.norm(D, axis=0)
        valid = norms > 1e-8 * math.sqrt(v2)
        if not np.any(valid):
            return z_tr_0, z_va_0, z_q_0
        D_v = D[:, valid] / norms[valid]
        d_val = int(D_v.shape[1])
        prior_w = np.full(d_val, 1.0 / float(d_val), dtype=np.float64)
        coef_v = _susie_main_effect_r_fit(
            D_v, target_u, prior_w, pi_tot=pi_tot, n_comp=min(n_comp, d_val), g_mults=g_mults
        ) / norms[valid]
        if not np.all(np.isfinite(coef_v)) or float(np.max(np.abs(coef_v))) <= 1e-15:
            return z_tr_0, z_va_0, z_q_0
        pt_o = Z_t[:, valid] @ coef_v
        mu_o = float(np.mean(pt_o))
        pt_o = pt_o - mu_o
        pv_o = (Z_v[:, valid] @ coef_v) - mu_o
        pq_o = (_row_indep_matvec(Z_q[:, valid], coef_v) - mu_o) if Z_q is not None else None
        return pt_o, pv_o, pq_o

    # Stage 1: Empirical Bayes SuSiE on screened set S
    pt_s, pv_s, pq_s = _fit_stage_susie(
        idx_s,
        u,
        pi_tot=(0.90 if idx_c.size > 0 else 0.75),
        n_comp=min(6 if idx_c.size > 0 else 8, max(int(idx_s.size), 1)),
        g_mults=(0.05, 0.25, 1.0, 4.0),
    )

    # Stage 2: Empirical Bayes SuSiE on complement set S^c targeting orthogonal residual
    if idx_c.size > 0:
        u_rem = u - v * pt_s
        u_rem = u_rem - v * (float(np.dot(v, u_rem)) / v2)
        pt_c, pv_c, pq_c = _fit_stage_susie(
            idx_c,
            u_rem,
            pi_tot=0.55,
            n_comp=4,
            g_mults=(0.015, 0.05, 0.15),
        )
    else:
        pt_c, pv_c, pq_c = z_tr_0, z_va_0, z_q_0

    pt = pt_s + pt_c
    pv = pv_s + pv_c
    pq = (pq_s + pq_c) if (pq_s is not None and pq_c is not None) else None
    return pt, pv, pq


@_with_r9_canon_tiebreak
def _fit_cate_experts_set(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle | None,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    e_tr: np.ndarray,
    e_va: np.ndarray,
    e_q: np.ndarray | None,
    mu0_tr: np.ndarray,
    mu1_tr: np.ndarray,
    mu0_va: np.ndarray,
    mu1_va: np.ndarray,
    mu0_q: np.ndarray | None,
    mu1_q: np.ndarray | None,
    W_tr: np.ndarray,
    R_tr: np.ndarray,
    w_prec_tr: np.ndarray,
    phi_dr_tr: np.ndarray,
    inner_cv_folds: np.ndarray | None,
    *,
    outcome_type: str,
    mode: str,
    is_refit: bool,
    cf_trees: int,
    seed: int,
    fallbacks: list[dict[str, Any]],
    stage_label: str,
    use_sparse_effect: bool = False,
    use_sparse_prior: bool = False,
    sparse_view: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    wide_cate_view: tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray] | None = None,
    v33_deep: bool = False,
    v35_enhanced: bool = False,
    use_r9_nonlinear_screen: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Fit CATE expert library strictly on bf_tr, returning fold-centered predictions (complete keys)."""
    is_bin = outcome_type == "binary"
    is_bnd = outcome_type in ("binary", "rmst")
    n_tr, n_va = bf_tr.n_rows, bf_va.n_rows
    n_q = 0 if bf_q is None else bf_q.n_rows

    if mode == "small":
        expected: tuple[str, ...] = ("block_r", "block_dr", "et_r", "lgb_r")
    elif v33_deep:
        expected = (
            "block_r",
            "block_dr",
            "x_learner",
            "sparse_r",
            "lasso_r",
            "pair_spline_r",
            "ard_kernel_r",
            "ms_kernel_r",
            "resmlp_r",
            "et_r",
            "lgb_r",
            "causal_forest",
            "dina_bin" if is_bin else "huber_r",
            "t_plug_stack",
        )
    else:
        expected = (
            "block_r",
            "block_dr",
            "x_learner",
            "sparse_r",
            "pair_spline_r",
            "ard_kernel_r",
            "et_r",
            "lgb_r",
            "causal_forest",
            "dina_bin" if is_bin else "huber_r",
            "t_plug_stack",
        )

    if use_sparse_effect and mode == "full":
        expected = (*expected, "sparse_score_r")
    if use_sparse_prior and mode == "full":
        expected = (*expected, "sparse_prior_r")
    if wide_cate_view is not None and mode == "full":
        expected = (*expected, "wide_2tier_r")
    if use_r9_nonlinear_screen and mode == "full" and v33_deep:
        expected = (*expected, "lgb_d5_r", "add_gam_r")
    zeros_pair = (np.zeros(n_va, dtype=np.float64), np.zeros(n_q, dtype=np.float64) if bf_q is not None else None)
    if n_tr < 12 or float(np.sum(W_tr * W_tr)) < 1e-8 or float(np.std(R_tr)) < 1e-12:
        fallbacks.append({"stage": stage_label, "candidate": "all_cate_experts", "reason": "insufficient_signal_or_n"})
        return {k: zeros_pair for k in expected}

    w_r = w_prec_tr * np.maximum(W_tr * W_tr, 1e-8)
    safe_W = np.where(np.abs(W_tr) > 1e-4, W_tr, np.where(W_tr >= 0.0, 1e-4, -1e-4))
    yr_cap = 20.0 if is_bnd else 12.0 * _robust_spread(R_tr)
    dr_cap = 12.0 * _robust_spread(phi_dr_tr)
    yr_tr = np.clip(R_tr / safe_W, -yr_cap, yr_cap)
    dr_tr = np.clip(phi_dr_tr, -dr_cap, dr_cap)

    out: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    def _center_store(nm: str, pt_tr: np.ndarray, pv: np.ndarray, pq: np.ndarray | None) -> None:
        _check_evaluation_predictions(nm, pv, pq)
        if not np.isfinite(pt_tr).all():
            fallbacks.append({"stage": stage_label, "candidate": nm, "reason": "non_finite_prediction"})
            out[nm] = zeros_pair
            return
        mu = float(np.mean(pt_tr))
        out[nm] = (pv - mu, (pq - mu) if pq is not None else None)

    jb_r = _fit_joint_block_ridge(bf_tr, yr_tr, sample_weight=w_r, allow_null_primary=True)
    _center_store("block_r", jb_r.predict(bf_tr), jb_r.predict(bf_va), jb_r.predict(bf_q) if bf_q is not None else None)

    jb_dr = _fit_joint_block_ridge(bf_tr, dr_tr, allow_null_primary=True)
    _center_store("block_dr", jb_dr.predict(bf_tr), jb_dr.predict(bf_va), jb_dr.predict(bf_q) if bf_q is not None else None)

    Xc_tr = bf_tr.compact_matrix()
    Xc_va = bf_va.compact_matrix()
    Xc_q = bf_q.compact_matrix() if bf_q is not None else None
    psi_r_tr = float(np.dot(w_prec_tr * W_tr, R_tr) / max(float(np.sum(w_r)), 1e-12))
    score_vec_tr = w_prec_tr * W_tr * (R_tr - W_tr * psi_r_tr)
    use_3way = (mode == "full") and (not v33_deep)
    rao_base = _cate_rao_scores(Xc_tr, W_tr, R_tr, w_prec_tr)
    if use_r9_nonlinear_screen:
        rao_base = np.maximum(
            rao_base,
            np.maximum(
                _harmonic_1d_cate_rao_scores(Xc_tr, W_tr, R_tr, w_prec_tr),
                _quantile_bin_1d_cate_rao_scores(Xc_tr, W_tr, R_tr, w_prec_tr),
            ),
        )
    rao_int = _interaction_augmented_scores(
        Xc_tr, rao_base, score_vec_tr, include_3way=use_3way, use_wide_2way=use_r9_nonlinear_screen
    )

    if v33_deep and Xc_tr.shape[1] > 64:
        # Strictly swap-symmetric prognostic augmentation (max of arm-0 & arm-1 relevance)
        # paired with modality-balanced screening so cross-modal modifiers reach nonlinear experts
        # without wide blocks (e.g., neural_mil / longitudinal_ts) crowding out other modalities.
        aux_prog = np.maximum(
            _marginal_relevance_scores(Xc_tr, mu0_tr),
            _marginal_relevance_scores(Xc_tr, mu1_tr),
        )
        if use_r9_nonlinear_screen:
            aux_prog = np.maximum(
                aux_prog,
                np.maximum(
                    np.maximum(_harmonic_1d_marginal_scores(Xc_tr, mu0_tr), _quantile_bin_1d_marginal_scores(Xc_tr, mu0_tr)),
                    np.maximum(_harmonic_1d_marginal_scores(Xc_tr, mu1_tr), _quantile_bin_1d_marginal_scores(Xc_tr, mu1_tr)),
                ),
            )
        tree_cols = _modality_balanced_screen_cols(
            bf_tr, Xc_tr, rao_int, aux_scores=aux_prog, mult=1.7, min_k=4, max_k=32
        )
        ad_c = _CanonicalFeatureAdapter(max_cols=32)
        Xt_tr = ad_c.fit_transform(Xc_tr[:, tree_cols]) if len(tree_cols) else np.zeros((n_tr, 0))
        Xt_va = ad_c.transform(Xc_va[:, tree_cols]) if len(tree_cols) else np.zeros((n_va, 0))
        Xt_q = (ad_c.transform(Xc_q[:, tree_cols]) if len(tree_cols) else np.zeros((n_q, 0))) if Xc_q is not None else None
        Xc_tr_nl = Xc_tr[:, tree_cols]
        Xc_va_nl = Xc_va[:, tree_cols]
        Xc_q_nl = Xc_q[:, tree_cols] if Xc_q is not None else None
        rao_nl = rao_int[tree_cols]
    else:
        tree_cols = _universal_screen_cols(
            Xc_tr,
            rao_int,
            mult=1.4,
            min_k=max(6, int(round(24.0 / (1.0 + float(Xc_tr.shape[1]) / 48.0)))),
            max_k=24,
        )
        ad_c = _CanonicalFeatureAdapter(max_cols=24)
        Xt_tr = ad_c.fit_transform(Xc_tr[:, tree_cols]) if len(tree_cols) else np.zeros((n_tr, 0))
        Xt_va = ad_c.transform(Xc_va[:, tree_cols]) if len(tree_cols) else np.zeros((n_va, 0))
        Xt_q = (ad_c.transform(Xc_q[:, tree_cols]) if len(tree_cols) else np.zeros((n_q, 0))) if Xc_q is not None else None
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, rao_nl = Xc_tr, Xc_va, Xc_q, rao_int

    n_et = 40 if is_refit else 20
    n_lgb = 45 if is_refit else 28

    et_t, et_v, et_q = _fit_extratrees_reg(
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, yr_tr, sample_weight=w_r, scores=rao_nl,
        n_estimators=n_et, max_depth=6, seed=seed + 31,
        r9_anti_sym=use_r9_nonlinear_screen,
    )
    _center_store("et_r", et_t, et_v, et_q)

    lgb_t, lgb_v, lgb_q = _fit_lgb_reg(
        Xt_tr, Xt_va, Xt_q, yr_tr, sample_weight=w_r, is_cate=True, n_estimators=n_lgb, seed=seed + 71, anti_symmetrize=True
    )
    _center_store("lgb_r", lgb_t, lgb_v, lgb_q)

    if mode == "small":
        return out

    if use_r9_nonlinear_screen and v33_deep:
        mc_c5 = max(10, int(round(0.02 * float(n_tr))))
        n_lgb_c5 = 80 if is_refit else 45
        lgb5_t, lgb5_v, lgb5_q = _fit_lgb_reg(
            Xt_tr, Xt_va, Xt_q, yr_tr, sample_weight=w_r, is_cate=True,
            n_estimators=n_lgb_c5, max_depth=5, num_leaves=15,
            min_child_samples=mc_c5, reg_lambda_mult=1.2,
            seed=seed + 173, anti_symmetrize=True,
        )
        _center_store("lgb_d5_r", lgb5_t, lgb5_v, lgb5_q)
        ag_t, ag_v, ag_q = _fit_additive_multiscale_1d_rkhs_model(
            Xc_tr, Xc_va, Xc_q, yr_tr, inner_cv_folds, is_binary=False,
            sample_weight=w_r, rel_scores=rao_int, allow_null=True, anti_symmetrize=True,
        )
        _center_store("add_gam_r", ag_t, ag_v, ag_q)

    if use_sparse_effect or use_sparse_prior:
        from oci.swarm_pipeline.sparse_score import augment_sparse_view

        sparse_view = augment_sparse_view((Xc_tr, Xc_va, Xc_q), sparse_view)
    if use_sparse_effect:
        assert sparse_view is not None
        # Fold-specific residuals and training-only dictionary. The returned
        # contrasts are already centered using these same training rows.
        from oci.swarm_pipeline.sparse_score import sparse_effect

        _, sv, sq = sparse_effect(*sparse_view, W_tr, R_tr, w_prec_tr)
        out["sparse_score_r"] = (sv, sq)
    if use_sparse_prior:
        from oci.swarm_pipeline.sparse_prior import sparse_prior_effect

        assert sparse_view is not None
        _, pv, pq = sparse_prior_effect(
            *sparse_view, W_tr, R_tr, w_prec_tr,
            treatment=A_tr, outcome=Y_tr,
        )
        out["sparse_prior_r"] = (pv, pq)
    if wide_cate_view is not None:
        wf_tr, wf_va, wf_q, wf_keep = wide_cate_view
        wt_t, wt_v, wt_q = _fit_wide_two_tier_lasso_r(
            wf_tr, wf_va, wf_q, wf_keep,
            A_tr, W_tr, R_tr, w_prec_tr, inner_cv_folds,
            seed=seed + 131,
        )
        _center_store("wide_2tier_r", wt_t, wt_v, wt_q)

    # Full V3 CATE library
    m1_tr = A_tr > 0.5
    if int(np.sum(m1_tr)) >= 8 and int(np.sum(~m1_tr)) >= 8:
        bf_tr0 = bf_tr.slice_rows(np.where(~m1_tr)[0])
        bf_tr1 = bf_tr.slice_rows(np.where(m1_tr)[0])
        if is_refit and (wide_cate_view is None):
            # On refit (legacy path), mu0_tr and mu1_tr are strictly inner-OOF on tr (zero leakage from va!)
            imp_1 = Y_tr[m1_tr] - mu0_tr[m1_tr]
            imp_0 = mu1_tr[~m1_tr] - Y_tr[~m1_tr]
        else:
            # Fit disjoint cross-arm nuisances STRICTLY on opposite arm rows (zero self-row leakage
            # and identical inner-CV vs outer-refit semantics when wide_cate_view is active!).
            m0_d = _fit_joint_block_ridge(bf_tr0, Y_tr[~m1_tr], allow_null_primary=True)
            m1_d = _fit_joint_block_ridge(bf_tr1, Y_tr[m1_tr], allow_null_primary=True)
            imp_1 = Y_tr[m1_tr] - (np.clip(m0_d.predict(bf_tr1), 1e-5, 1.0 - 1e-5) if is_bnd else m0_d.predict(bf_tr1))
            imp_0 = (np.clip(m1_d.predict(bf_tr0), 1e-5, 1.0 - 1e-5) if is_bnd else m1_d.predict(bf_tr0)) - Y_tr[~m1_tr]
        x1 = _fit_joint_block_ridge(bf_tr1, imp_1, allow_null_primary=False)
        x0 = _fit_joint_block_ridge(bf_tr0, imp_0, allow_null_primary=False)
        xt_t = (1.0 - e_tr) * x1.predict(bf_tr) + e_tr * x0.predict(bf_tr)
        xt_v = (1.0 - e_va) * x1.predict(bf_va) + e_va * x0.predict(bf_va)
        xt_q = ((1.0 - e_q) * x1.predict(bf_q) + e_q * x0.predict(bf_q)) if (bf_q is not None and e_q is not None) else None
        _center_store("x_learner", xt_t, xt_v, xt_q)
    else:
        fallbacks.append({"stage": stage_label, "candidate": "x_learner", "reason": "min_arm_lt_8"})
        out["x_learner"] = zeros_pair

    cv_sp_c = (
        inner_cv_folds
        if (inner_cv_folds is not None or not v33_deep)
        else (np.arange(n_tr, dtype=np.int64) % 2)
    )
    sp_t, sp_v, sp_q = _fit_sparse_elasticnet(
        bf_tr.concat(), bf_va.concat(), bf_q.concat() if bf_q is not None else None, yr_tr, cv_sp_c,
        sample_weight=w_r, allow_null=False, rao_W=W_tr, rao_R=R_tr, rao_wp=w_prec_tr,
    )
    _center_store("sparse_r", sp_t, sp_v, sp_q)

    if v33_deep:
        ls_t, ls_v, ls_q = _fit_sparse_lasso_v33(
            bf_tr.concat(), bf_va.concat(), bf_q.concat() if bf_q is not None else None, yr_tr, cv_sp_c,
            sample_weight=w_r, rao_W=W_tr, rao_R=R_tr, rao_wp=w_prec_tr,
        )
        _center_store("lasso_r", ls_t, ls_v, ls_q)

    ps_t, ps_v, ps_q = _fit_pair_spline_model(
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, yr_tr, inner_cv_folds, is_binary=False, sample_weight=w_r,
        rel_scores=rao_nl, score_vec_tr=score_vec_tr, allow_null=True, include_3way=use_3way,
        use_rich_1d_basis=use_r9_nonlinear_screen,
    )
    _center_store("pair_spline_r", ps_t, ps_v, ps_q)

    ak_t, ak_v, ak_q = _fit_nystrom_kernel_model(
        Xc_tr_nl, Xc_va_nl, Xc_q_nl, yr_tr, inner_cv_folds, is_binary=False, sample_weight=w_r,
        ard_scores=rao_nl, isotropic=False, allow_null=True,
    )
    _center_store("ard_kernel_r", ak_t, ak_v, ak_q)

    if v33_deep:
        mk_t, mk_v, mk_q = _fit_multiscale_rbf_laplacian_model(
            Xc_tr_nl, Xc_va_nl, Xc_q_nl, yr_tr, inner_cv_folds, is_binary=False, sample_weight=w_r, scores=rao_nl, allow_null=True
        )
        _center_store("ms_kernel_r", mk_t, mk_v, mk_q)
        rm_t, rm_v, rm_q = _fit_residual_mlp_model(
            Xc_tr_nl, Xc_va_nl, Xc_q_nl, yr_tr, is_binary=False, sample_weight=w_r, scores=rao_nl,
            is_refit=is_refit, seed=seed + 83, anti_symmetrize=True,
            fallbacks=fallbacks, stage_label=f"{stage_label}_resmlp_r",
        )
        _center_store("resmlp_r", rm_t, rm_v, rm_q)

    # Anti-symmetrized honest CausalForest (exact treatment-swap equivariance!)
    if Xt_tr.shape[1] > 0 and n_tr >= 60:
        try:
            msl = min(max(5, int(round(2.5 + 0.5 * math.sqrt(n_tr)))), max(5, n_tr // 6))
            half_trees = max(20, (cf_trees if is_refit else max(40, cf_trees // 2)) // 2)
            # The pipeline consumes point predictions only. EconML's
            # covariance estimator requires groups of four trees and
            # rejects the default inner/refit counts of 25 and 50.
            cf_pos = CausalForest(
                n_estimators=half_trees, max_depth=5, min_samples_leaf=msl, honest=True,
                max_features=1.0, n_jobs=1, random_state=seed + 150, inference=not v35_enhanced,
            ).fit(Xt_tr, W_tr[:, None], R_tr)
            cf_neg = CausalForest(
                n_estimators=half_trees, max_depth=5, min_samples_leaf=msl, honest=True,
                max_features=1.0, n_jobs=1, random_state=seed + 150, inference=not v35_enhanced,
            ).fit(Xt_tr, (-W_tr)[:, None], R_tr)
            cft = 0.5 * (np.asarray(cf_pos.predict(Xt_tr), float).ravel() - np.asarray(cf_neg.predict(Xt_tr), float).ravel())
        except Exception as exc:
            fallbacks.append({"stage": stage_label, "candidate": "causal_forest", "reason": f"exception:{type(exc).__name__}"})
            out["causal_forest"] = zeros_pair
        else:
            cfv = 0.5 * (np.asarray(cf_pos.predict(Xt_va), float).ravel() - np.asarray(cf_neg.predict(Xt_va), float).ravel())
            cfq = (
                0.5 * (np.asarray(cf_pos.predict(Xt_q), float).ravel() - np.asarray(cf_neg.predict(Xt_q), float).ravel())
                if Xt_q is not None
                else None
            )
            _center_store("causal_forest", cft, cfv, cfq)
    else:
        fallbacks.append({"stage": stage_label, "candidate": "causal_forest", "reason": "n_tr_lt_60_or_empty_x"})
        out["causal_forest"] = zeros_pair

    if is_bin:
        Xd_tr, _ = jb_r.build_scaled_matrix(bf_tr)
        Xd_va, _ = jb_r.build_scaled_matrix(bf_va)
        Xd_q = jb_r.build_scaled_matrix(bf_q)[0] if bf_q is not None else None
        if Xd_tr.shape[1] > 0 and n_tr >= 24 and float(np.std(Y_tr)) > 1e-12:
            if Xd_tr.shape[1] > 80:
                ad_d = _CanonicalFeatureAdapter(max_cols=80)
                Xd_tr = ad_d.fit_transform(Xd_tr, scores=_cate_rao_scores(Xd_tr, W_tr, R_tr, w_prec_tr))
                Xd_va = ad_d.transform(Xd_va)
                Xd_q = ad_d.transform(Xd_q) if Xd_q is not None else None
            dn_tr = dina_mod.nuisances(e_tr, mu0_tr, mu1_tr)
            dn_va = dina_mod.nuisances(e_va, mu0_va, mu1_va)
            dn_q = dina_mod.nuisances(e_q, mu0_q, mu1_q) if (e_q is not None and mu0_q is not None and mu1_q is not None) else None
            a_t, nu_t = dn_tr["a"], dn_tr["nu"]
            best_r = 0.12
            if inner_cv_folds is not None and len(np.unique(inner_cv_folds)) >= 2 and n_tr >= 36:
                best_l = float("inf")
                for rv in (0.5, 0.12, 0.03):
                    ls = []
                    for ik in np.unique(inner_cv_folds):
                        itr, iva = inner_cv_folds != ik, inner_cv_folds == ik
                        try:
                            dm = dina_mod.fit(Xd_tr[itr], Y_tr[itr], A_tr[itr], a_t[itr], nu_t[itr], regularization=rv, max_iter=150, tolerance=1e-5)
                            ls.append(float(np.mean(dina_mod.loss(Y_tr[iva], A_tr[iva], a_t[iva], nu_t[iva], dm.predict(Xd_tr[iva])))))
                        except Exception:
                            ls = []
                            break
                    if ls and float(np.mean(ls)) < best_l:
                        best_l, best_r = float(np.mean(ls)), rv
            try:
                dm_f = dina_mod.fit(Xd_tr, Y_tr, A_tr, a_t, nu_t, regularization=best_r, max_iter=300, tolerance=1e-6)
                p0t, p1t = dina_mod.counterfactuals(dm_f.predict(Xd_tr), a_t, nu_t)
            except Exception as exc:
                fallbacks.append({"stage": stage_label, "candidate": "dina_bin", "reason": f"exception:{type(exc).__name__}"})
                out["dina_bin"] = zeros_pair
            else:
                p0v, p1v = dina_mod.counterfactuals(dm_f.predict(Xd_va), dn_va["a"], dn_va["nu"])
                if Xd_q is not None and dn_q is not None:
                    d_q_lin = _row_indep_matvec(Xd_q, dm_f.coefficients) + float(dm_f.intercept)
                    p0q, p1q = dina_mod.counterfactuals(d_q_lin, dn_q["a"], dn_q["nu"])
                    dq = p1q - p0q
                else:
                    dq = None
                _center_store("dina_bin", p1t - p0t, p1v - p0v, dq)
        else:
            fallbacks.append({"stage": stage_label, "candidate": "dina_bin", "reason": "insufficient_support"})
            out["dina_bin"] = zeros_pair
    else:
        ht, hv, hq = _fit_huber_r_learner(jb_r, bf_tr, bf_va, bf_q, W_tr, R_tr, inner_cv_folds)
        _center_store("huber_r", ht, hv, hq)

    # Strictly inner-OOF stacked T-learner expert (centered strictly on tr!)
    t_tr = mu1_tr - mu0_tr
    t_va = mu1_va - mu0_va
    t_q = (mu1_q - mu0_q) if (mu1_q is not None and mu0_q is not None) else None
    _center_store("t_plug_stack", t_tr, t_va, t_q)
    return out


@dataclass(frozen=True)
class _MidpointCalibrationFold:
    """One candidate comparison in raw units, before training-local scaling."""

    train_x: np.ndarray
    train_y: np.ndarray
    held_x: np.ndarray
    held_y: np.ndarray
    output_scale: float

    def residuals(self, fit: Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]) -> np.ndarray:
        loc, scale = _robust_continuous_scale(self.train_y, relative=True)
        xv = (self.held_x - loc) / scale
        yv = (self.held_y - loc) / scale
        pred = xv
        if len(self.train_x) >= 10:
            predict = fit((self.train_x - loc) / scale, (self.train_y - loc) / scale)
            pred = predict(xv)
        # All candidates and folds are scored in the same working units.
        residuals: np.ndarray = (yv - pred) * (scale / self.output_scale)
        return residuals


def _fit_inner_cv_monotone_recalibrator(
    x_in: np.ndarray,
    y_in: np.ndarray,
    in_folds: np.ndarray,
    *,
    min_rows: int = 60,
    nonneg_linear_slope: bool = False,
    calibration_folds: Mapping[int, _MidpointCalibrationFold] | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    """V3.1 strictly inside-tr inner-CV-gated continuous recalibration map g(x).

    Candidates (all mean-proper squared-error fits of ``E[y | x]``):
    ``identity`` (g(x) = x), ``linear`` (OLS slope/intercept), and ``isotonic``
    (monotone non-decreasing PAVA fit with linear interpolation and flat
    clipping outside the training range). Each candidate is scored by honest
    inner-CV squared error on ``in_folds`` (calibrator fitted on ``in_folds != m``
    and evaluated on ``in_folds == m``); the minimiser of inner-CV MSE is refit on
    all rows. Because ``E[y | g*(x)]`` with ``g*(x) = E[y | x]`` removes the
    calibration term of the calibration-refinement MSE decomposition, the map
    targets reliability-curve miscalibration (attenuated OR monotone S-shaped)
    without touching the ranking information of ``x``.
    """
    x = np.asarray(x_in, dtype=np.float64)
    y = np.asarray(y_in, dtype=np.float64)
    uniq = np.unique(in_folds)
    diag: dict[str, Any] = {"chosen": "identity", "cv_mse": {}}

    def _ident(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64).copy()

    if len(x) < int(min_rows) or len(uniq) < 2 or float(np.std(x)) < 1e-10 or float(np.std(y)) < 1e-12:
        diag["reason"] = "insufficient_rows_or_signal"
        return _ident, diag

    def _fit_lin(xf: np.ndarray, yf: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        vx = float(np.var(xf))
        if vx < 1e-14:
            c = float(np.mean(yf))
            return lambda z: np.full(len(z), c, dtype=np.float64)
        sl = float(np.mean((xf - np.mean(xf)) * (yf - np.mean(yf)))) / vx
        if nonneg_linear_slope:
            sl = max(0.0, sl)
        ic = float(np.mean(yf)) - sl * float(np.mean(xf))
        return lambda z: ic + sl * np.asarray(z, dtype=np.float64)

    def _fit_iso(xf: np.ndarray, yf: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(xf, yf)
        return lambda z: np.asarray(iso.predict(np.asarray(z, dtype=np.float64)), dtype=np.float64)

    fitters: dict[str, Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
        "identity": lambda xf, yf: _ident,
        "linear": _fit_lin,
        "isotonic": _fit_iso,
    }
    sq_err: dict[str, np.ndarray] = {}
    for nm, fit_fn in fitters.items():
        residual: np.ndarray = np.full(len(x), np.nan, dtype=np.float64)
        for m in uniq:
            itr, iva = in_folds != m, in_folds == m
            if calibration_folds is None:
                pred = x[iva] if int(np.sum(itr)) < 10 else fit_fn(x[itr], y[itr])(x[iva])
                residual[iva] = y[iva] - pred
            else:
                residual[iva] = calibration_folds[int(m)].residuals(fit_fn)
        if not np.all(np.isfinite(residual)):
            continue
        sq_err[nm] = residual ** 2
        diag["cv_mse"][nm] = float(np.mean(sq_err[nm]))
    best = min(sq_err, key=lambda k: (float(np.mean(sq_err[k])), k != "identity"))
    diag["chosen"] = best
    if best == "identity":
        return _ident, diag
    return fitters[best](x, y), diag


def _solve_simplex_binary_cf_nll(
    B_mat: np.ndarray,
    A_sub: np.ndarray,
    Y_sub: np.ndarray,
    tau_sub: np.ndarray,
    e_sub: np.ndarray,
    *,
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Simplex weights minimizing smooth logit-shift counterfactual Bernoulli log-loss (swap-symmetric)."""
    n_r, k = B_mat.shape
    if k <= 1:
        return np.ones(k, dtype=np.float64)
    if n_r < 12 or float(np.std(Y_sub)) < 1e-12:
        return np.full(k, 1.0 / float(k), dtype=np.float64)
    e_c = np.clip(np.asarray(e_sub, dtype=np.float64), 0.01, 0.99)
    a_f = np.asarray(A_sub, dtype=np.float64)
    y_f = np.asarray(Y_sub, dtype=np.float64)
    wr = 0.5 * (a_f / e_c + (1.0 - a_f) / (1.0 - e_c))
    wcf = np.minimum(wr, float(np.quantile(wr, 0.98)))
    wcf /= max(float(np.mean(wcf)), 1e-12)
    b_ref = np.clip(np.asarray(B_mat[:, 0], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    tau_c = np.clip(np.asarray(tau_sub, dtype=np.float64), -0.98, 0.98)
    eta0 = logit(np.clip(b_ref - 0.5 * tau_c, 1e-4, 1.0 - 1e-4))
    eta1 = logit(np.clip(b_ref + 0.5 * tau_c, 1e-4, 1.0 - 1e-4))
    delta_eta = np.clip(eta1 - eta0, -6.0, 6.0)
    ash_eta = (a_f - 0.5) * delta_eta
    inv_k = 1.0 / float(k)

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        b_raw = B_mat @ w
        bw = np.clip(b_raw, 1e-4, 1.0 - 1e-4)
        eta_f = np.clip(logit(bw) + ash_eta, -20.0, 20.0)
        pf = np.clip(expit(eta_f), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(wcf * (y_f * np.log(pf) + (1.0 - y_f) * np.log1p(-pf))))
        loss = nll + float(l2_reg) * float(np.sum((w - inv_k) ** 2))
        d_bw = (wcf * (pf - y_f) / (bw * (1.0 - bw))) / float(n_r)
        active = (
            ((b_raw > 1e-4) & (b_raw < 1.0 - 1e-4))
            | ((b_raw <= 1e-4) & (y_f > 0.5))
            | ((b_raw >= 1.0 - 1e-4) & (y_f < 0.5))
        )
        grad = B_mat.T @ np.where(active, d_bw, 0.0) + 2.0 * float(l2_reg) * (w - inv_k)
        return loss, grad

    return _solve_simplex_slsqp(k, _obj)


@_with_r9_canon_tiebreak
def _fit_pooled_midpoint_inside_tr(
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    mu0_in: np.ndarray,
    mu1_in: np.ndarray,
    mu0_va: np.ndarray,
    mu1_va: np.ndarray,
    mu0_q: np.ndarray,
    mu1_q: np.ndarray,
    tau_tr: np.ndarray,
    in_folds: np.ndarray,
    *,
    outcome_type: str,
    mode: str,
    seed: int,
    continuous_recal: bool = False,
    nonneg_linear_slope: bool = False,
    recal_diag: dict[str, Any] | None = None,
    recal_map: Callable[[np.ndarray], np.ndarray] | None = None,
    recal_map_out: list[Callable[[np.ndarray], np.ndarray]] | None = None,
    v33_deep: bool = False,
    inner_bundle_fn: Callable[[int, np.ndarray, np.ndarray], tuple[_BlockBundle, _BlockBundle]] | None = None,
    inner_ym_fn: Callable[[int, np.ndarray], tuple[np.ndarray, float, float]] | None = None,
    tau_refit: np.ndarray | None = None,
    v34_nested_b_in: bool = False,
    inner_arm_mid_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
    A_tr_int_nested: np.ndarray | None = None,
    extra_mid_cands: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    extra_mid_mj_raw: Mapping[str, Mapping[int, np.ndarray]] | None = None,
    single_bundle_fn: Callable[[int, np.ndarray, np.ndarray], tuple[_BlockBundle, _BlockBundle]] | None = None,
    subpair_fn: Callable[[_BlockBundle, np.ndarray, np.ndarray], tuple[_BlockBundle, _BlockBundle]] | None = None,
    base_bundle_tr: _BlockBundle | None = None,
    inner_sub_splits: Mapping[int, np.ndarray] | None = None,
    inner_sub_ym_arm_fn: Callable[
        [int, np.ndarray, int, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray] | None,
    ] | None = None,
    calibration_target_raw: np.ndarray | None = None,
    initial_midpoints_raw: Mapping[str, np.ndarray] | None = None,
    relative_continuous: bool = False,
    binary_nll_e_tr: np.ndarray | None = None,
    use_r9_nonlinear_screen: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit pooled midpoint b(X) strictly inside tr using inner-CV simplex stacking."""
    is_bnd = outcome_type in ("binary", "rmst")
    is_cont = outcome_type == "continuous"
    n_tr = bf_tr.n_rows
    tau_full = tau_tr if tau_refit is None else tau_refit
    ym_tr = Y_tr - (A_tr - 0.5) * (np.clip(tau_full, -0.96, 0.96) if is_bnd else tau_full)
    arm_mid_in = 0.5 * (mu0_in + mu1_in)
    arm_mid_va = 0.5 * (mu0_va + mu1_va)
    arm_mid_q = 0.5 * (mu0_q + mu1_q)

    if n_tr < 20 or float(np.std(ym_tr)) < 1e-12:
        return arm_mid_in, arm_mid_va, arm_mid_q

    extra_names = tuple(sorted(extra_mid_cands.keys())) if extra_mid_cands else ()
    small_n_mid_r9 = bool(use_r9_nonlinear_screen and n_tr < 50)
    if small_n_mid_r9:
        base_cands: tuple[str, ...] = ("b_arm_mid", "b_block")
    elif mode == "small":
        base_cands = ("b_arm_mid", "b_block", "b_lgb")
    else:
        base_cands = (
            ("b_arm_mid", "b_block", "b_sparse", "b_pair_spline", "b_lgb", "b_mr_huber_lin")
            if is_cont
            else ("b_arm_mid", "b_block", "b_sparse", "b_pair_spline", "b_lgb")
        )
    cand_names = base_cands + extra_names
    use_3way = (mode == "full") and (not v33_deep)

    def _fit_mid_base(bf_i: _BlockBundle, bf_v: _BlockBundle, bf_qv: _BlockBundle | None, y_i: np.ndarray, is_ref: bool) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        if is_cont:
            loc_m, sc_m = _robust_continuous_scale(y_i, relative=relative_continuous)
            y_fit = (y_i - loc_m) / sc_m
        else:
            loc_m, sc_m = 0.0, 1.0
            y_fit = y_i
        jb = _fit_joint_block_ridge(bf_i, y_fit, allow_null_primary=True)
        if small_n_mid_r9:
            res_m: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
                "b_block": (jb.predict(bf_v), jb.predict(bf_qv) if bf_qv is not None else None),
            }
            if is_cont:
                res_m = {
                    nm: (pv * sc_m + loc_m, (pq * sc_m + loc_m) if pq is not None else None)
                    for nm, (pv, pq) in res_m.items()
                }
            return res_m
        Xc_i, Xc_v = bf_i.compact_matrix(), bf_v.compact_matrix()
        Xc_qv = bf_qv.compact_matrix() if bf_qv is not None else None
        rel = _interaction_augmented_scores(
            Xc_i,
            _marginal_relevance_scores(Xc_i, y_fit),
            y_fit - float(np.mean(y_fit)),
            include_3way=use_3way,
        )
        if v33_deep and Xc_i.shape[1] > 64:
            hd_m = _modality_balanced_screen_cols(bf_i, Xc_i, rel, mult=1.7, min_k=4, max_k=32)
            Xc_i_nl, Xc_v_nl = Xc_i[:, hd_m], Xc_v[:, hd_m]
            Xc_qv_nl = Xc_qv[:, hd_m] if Xc_qv is not None else None
            rel_nl = rel[hd_m]
            ad_b = _CanonicalFeatureAdapter(max_cols=32)
            Xt_i = ad_b.fit_transform(Xc_i_nl, scores=rel_nl)
            Xt_v = ad_b.transform(Xc_v_nl)
            Xt_qv = ad_b.transform(Xc_qv_nl) if Xc_qv_nl is not None else None
        else:
            Xc_i_nl, Xc_v_nl, Xc_qv_nl, rel_nl = Xc_i, Xc_v, Xc_qv, rel
            ad_b = _CanonicalFeatureAdapter(max_cols=48)
            Xt_i = ad_b.fit_transform(Xc_i, scores=rel)
            Xt_v = ad_b.transform(Xc_v)
            Xt_qv = ad_b.transform(Xc_qv) if Xc_qv is not None else None
        res_m = {
            "b_block": (jb.predict(bf_v), jb.predict(bf_qv) if bf_qv is not None else None),
            "b_lgb": _fit_lgb_reg(Xt_i, Xt_v, Xt_qv, y_fit, n_estimators=50 if is_ref else 30, seed=seed + 11)[1:],
        }
        if mode == "full":
            res_m["b_sparse"] = _fit_sparse_elasticnet(bf_i.concat(), bf_v.concat(), bf_qv.concat() if bf_qv is not None else None, y_fit, None)[1:]
            res_m["b_pair_spline"] = _fit_pair_spline_model(Xc_i_nl, Xc_v_nl, Xc_qv_nl, y_fit, None, is_binary=False, rel_scores=rel_nl, include_3way=use_3way)[1:]
            if is_cont:
                res_m["b_mr_huber_lin"] = _fit_mr_huber_linear(jb, bf_i, bf_v, bf_qv, y_fit, None)
        if is_cont:
            res_m = {
                nm: (pv * sc_m + loc_m, (pq * sc_m + loc_m) if pq is not None else None)
                for nm, (pv, pq) in res_m.items()
            }
        return res_m

    uniq = np.unique(in_folds)
    in_oof = {nm: np.full(n_tr, np.nan, dtype=np.float64) for nm in cand_names}
    # For V3.5 continuous calibration retain raw predictions. Reconstructing
    # them after a global working-scale transform loses precision when a
    # held-out outcome perturbation is large.
    raw_in = dict(initial_midpoints_raw) if initial_midpoints_raw is not None else {}
    cal_folds: dict[int, _MidpointCalibrationFold] = {}
    in_oof["b_arm_mid"][:] = arm_mid_in
    if extra_mid_cands:
        for enm, (e_in, _, _) in extra_mid_cands.items():
            in_oof[enm][:] = e_in
    for m in uniq:
        itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
        if inner_bundle_fn is not None:
            bf_i_m, bf_v_m = inner_bundle_fn(int(m), itr, iva)
        else:
            bf_i_m, bf_v_m = bf_tr.slice_rows(itr), bf_tr.slice_rows(iva)
        if inner_ym_fn is not None:
            ym_i_raw, y_loc_out, y_scale_out = inner_ym_fn(int(m), itr)
            preds_m = _fit_mid_base(bf_i_m, bf_v_m, None, ym_i_raw, is_ref=False)
            for nm, (pv, _) in preds_m.items():
                in_oof[nm][iva] = (pv - y_loc_out) / y_scale_out
                if calibration_target_raw is not None:
                    if nm not in raw_in:
                        raw_in[nm] = np.full(n_tr, np.nan)
                    raw_in[nm][iva] = pv
        else:
            preds_m = _fit_mid_base(bf_i_m, bf_v_m, None, ym_tr[itr], is_ref=False)
            for nm, (pv, _) in preds_m.items():
                in_oof[nm][iva] = pv

    _assert_complete_fold_dict(in_oof, cand_names, n_tr, stage="midpoint_inner_cv")
    if calibration_target_raw is not None:
        _assert_complete_fold_dict(raw_in, cand_names, n_tr, stage="midpoint_calibration")
    B_in = np.column_stack([in_oof[nm] for nm in cand_names])
    if is_bnd:
        B_in = np.clip(B_in, 1e-4, 1.0 - 1e-4)
    if outcome_type == "binary" and binary_nll_e_tr is not None:
        w_mid = _solve_simplex_binary_cf_nll(
            B_in, A_tr, Y_tr, tau_tr, binary_nll_e_tr, l2_reg=1e-4
        )
    else:
        w_mid = _solve_simplex_mse(B_in, ym_tr, l2_reg=1e-4)

    ref_m = _fit_mid_base(bf_tr, bf_va, bf_q, ym_tr, is_ref=True)
    ref_va = {"b_arm_mid": arm_mid_va, **{nm: pv for nm, (pv, _) in ref_m.items()}}
    ref_q = {"b_arm_mid": arm_mid_q, **{nm: pq for nm, (_, pq) in ref_m.items() if pq is not None}}
    if extra_mid_cands:
        for enm, (_, e_va, e_q) in extra_mid_cands.items():
            ref_va[enm] = e_va
            ref_q[enm] = e_q
    B_va = np.column_stack([ref_va[nm] for nm in cand_names])
    B_q = np.column_stack([ref_q[nm] for nm in cand_names])
    if is_bnd:
        B_va = np.clip(B_va, 1e-4, 1.0 - 1e-4)
        B_q = np.clip(B_q, 1e-4, 1.0 - 1e-4)

    if v34_nested_b_in and inner_ym_fn is not None and inner_arm_mid_fn is not None:
        # Strictly I_m-decoupled nested b_in_out for continuous recalibration and Stage 6
        # inner-fold isolation: for each m, simplex weights w_mid_m are estimated ONLY on
        # itr = (in_folds != m) using I_m-free base bundles, arm midpoints, and targets.
        b_in_out = np.full(n_tr, np.nan, dtype=np.float64)
        for m in uniq:
            mi = int(m)
            itr = np.where(in_folds != m)[0]
            iva = np.where(in_folds == m)[0]
            ym_i_raw, y_loc_out, y_scale_out = inner_ym_fn(mi, itr)
            arm_mid_mj_raw = inner_arm_mid_fn(mi, itr)
            if calibration_target_raw is not None:
                # Use the same arm-midpoint fallback as b_in_out whenever
                # a nested fit is unavailable on this complement.
                cal_folds[mi] = _MidpointCalibrationFold(
                    arm_mid_mj_raw, ym_i_raw, raw_in["b_arm_mid"][iva], calibration_target_raw[iva], y_scale_out
                )
            if len(itr) < 16 or (
                np.ptp(ym_i_raw) == 0.0 if relative_continuous else float(np.std(ym_i_raw)) < 1e-12
            ):
                b_in_out[iva] = in_oof["b_arm_mid"][iva]
                continue
            if len(uniq) == 3:
                sf_m = in_folds[itr]
            elif inner_sub_splits is not None and mi in inner_sub_splits and len(inner_sub_splits[mi]) == len(itr):
                sf_m = np.asarray(inner_sub_splits[mi], dtype=np.int64)
            elif A_tr_int_nested is not None:
                sf_m = _swap_symmetric_folds(A_tr_int_nested[itr], 2, seed=seed + 71 + mi * 7)
            else:
                sf_m = np.arange(len(itr), dtype=np.int64) % 2
            uniq_sf_m = np.unique(sf_m)
            if len(uniq_sf_m) < 2:
                b_in_out[iva] = in_oof["b_arm_mid"][iva]
                continue
            if is_cont:
                loc_mj, sc_mj = _robust_continuous_scale(ym_i_raw, relative=relative_continuous)
                ym_mj_sc = (ym_i_raw - loc_mj) / sc_mj
            else:
                loc_mj, sc_mj = 0.0, 1.0
                ym_mj_sc = ym_i_raw
            # Keep ALL nested Stage 6 candidate predictions in RAW s_tr-only units inside mj_oof
            # (Astra 4915faa0 §5.1 / F49-3 & #494 #1): zero s_va contamination via ate_raw,
            # Stage 3 b_arm_mid cross-half weights, or continuous loc_mj/sc_mj rescaling!
            mj_oof = {nm: np.full(len(itr), np.nan, dtype=np.float64) for nm in cand_names}
            if inner_sub_ym_arm_fn is None:
                mj_oof["b_arm_mid"][:] = arm_mid_mj_raw
            if extra_mid_mj_raw:
                for enm, fold_map in extra_mid_mj_raw.items():
                    if enm in mj_oof and mi in fold_map and len(fold_map[mi]) == len(itr):
                        mj_oof[enm][:] = fold_map[mi]
            sub_mid_ok = True
            for sf_v in uniq_sf_m:
                s_tr = np.where(sf_m != sf_v)[0]
                s_va = np.where(sf_m == sf_v)[0]
                if len(s_tr) < 4 or len(s_va) < 1:
                    sub_mid_ok = False
                    break
                if len(uniq) == 3 and single_bundle_fn is not None:
                    ai_s = int(sf_m[s_tr[0]])
                    ia_g = np.where(in_folds == ai_s)[0]
                    oth_g = np.where(in_folds != ai_s)[0]
                    bf_s_tr_m, bf_oth_m = single_bundle_fn(ai_s, ia_g, oth_g)
                    pos_sva_m = np.searchsorted(oth_g, itr[s_va])
                    bf_s_va_m = bf_oth_m.slice_rows(pos_sva_m)
                else:
                    bf_src_m = base_bundle_tr if base_bundle_tr is not None else bf_tr
                    if subpair_fn is not None:
                        bf_s_tr_m, bf_s_va_m = subpair_fn(bf_src_m, itr[s_tr], itr[s_va])
                    else:
                        bf_s_tr_m = bf_src_m.slice_rows(itr[s_tr])
                        bf_s_va_m = bf_src_m.slice_rows(itr[s_va])
                if inner_sub_ym_arm_fn is not None:
                    sub_pair = inner_sub_ym_arm_fn(mi, itr, int(sf_v), s_tr, s_va)
                    if sub_pair is None:
                        sub_mid_ok = False
                        break
                    ym_s_tr_use, arm_mid_sva_raw = sub_pair
                    mj_oof["b_arm_mid"][s_va] = arm_mid_sva_raw
                else:
                    ym_s_tr_use = ym_i_raw[s_tr]
                preds_sub = _fit_mid_base(
                    bf_s_tr_m, bf_s_va_m, None, ym_s_tr_use, is_ref=False
                )
                for nm, (pv, _) in preds_sub.items():
                    mj_oof[nm][s_va] = pv
            if not sub_mid_ok or any(not np.all(np.isfinite(mj_oof[nm])) for nm in cand_names):
                b_in_out[iva] = in_oof["b_arm_mid"][iva]
                continue
            B_mj_raw = np.column_stack([mj_oof[nm] for nm in cand_names])
            B_mj = (B_mj_raw - loc_mj) / sc_mj if is_cont else B_mj_raw
            if is_bnd:
                B_mj = np.clip(B_mj, 1e-4, 1.0 - 1e-4)
            if outcome_type == "binary" and binary_nll_e_tr is not None:
                tau_mj_c = np.where(A_tr[itr] >= 0.5, 2.0 * (Y_tr[itr] - ym_mj_sc), -2.0 * (Y_tr[itr] - ym_mj_sc))
                w_mid_m = _solve_simplex_binary_cf_nll(
                    B_mj, A_tr[itr], Y_tr[itr], tau_mj_c, binary_nll_e_tr[itr], l2_reg=1e-4
                )
            else:
                w_mid_m = _solve_simplex_mse_core(B_mj, ym_mj_sc, l2_reg=1e-4)
            b_in_out[iva] = B_in[iva] @ w_mid_m
            if calibration_target_raw is not None:
                # The fitted stack is valid for iva. The calibration training
                # rows instead use the fixed mean of their subfold predictions.
                held_raw = np.column_stack([raw_in[nm][iva] for nm in cand_names]) @ w_mid_m
                cal_folds[mi] = _MidpointCalibrationFold(
                    np.mean(B_mj_raw, axis=1), ym_i_raw, held_raw, calibration_target_raw[iva], y_scale_out
                )
    else:
        b_in_out = B_in @ w_mid
    b_va_out = B_va @ w_mid
    b_q_out = _row_indep_matvec(B_q, w_mid)
    if continuous_recal and is_cont:
        # V3.1: strictly inside-tr inner-CV-gated monotone/linear reliability recalibration
        # of the continuous pooled midpoint (fitted on inner-OOF b_in vs ym_tr ONLY). When a
        # map is supplied (heterogeneous path), the SAME map fitted on the constant-effect path
        # is reused so the outer-OOF CATE gate compares paths sharing one calibration map.
        if recal_map is None:
            g_map, g_diag = _fit_inner_cv_monotone_recalibrator(
                b_in_out, ym_tr, in_folds, nonneg_linear_slope=nonneg_linear_slope,
                calibration_folds=cal_folds or None,
            )
            if recal_map_out is not None:
                recal_map_out.append(g_map)
        else:
            g_map, g_diag = recal_map, {"chosen": "shared_const_path_map"}
        b_in_out, b_va_out, b_q_out = g_map(b_in_out), g_map(b_va_out), g_map(b_q_out)
        if recal_diag is not None:
            recal_diag.update(g_diag)
    if is_bnd:
        return np.clip(b_in_out, 1e-4, 1.0 - 1e-4), np.clip(b_va_out, 1e-4, 1.0 - 1e-4), np.clip(b_q_out, 1e-4, 1.0 - 1e-4)
    return b_in_out, b_va_out, b_q_out


def _calibrate_binary_midpoint_once(
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_q: np.ndarray,
    tau_tr: np.ndarray,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    e_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V3.3 single shared fold-local binary counterfactual midpoint calibration (fixed across alphas)."""
    bc_tr, bc_va, bc_q = b_tr.copy(), b_va.copy(), b_q.copy()
    zc_tr = logit(np.clip(bc_tr, 1e-4, 1.0 - 1e-4))
    zc_va = logit(np.clip(bc_va, 1e-4, 1.0 - 1e-4))
    zc_q = logit(np.clip(bc_q, 1e-4, 1.0 - 1e-4))
    if float(np.std(zc_tr)) > 1e-4 and len(Y_tr) >= 30 and float(np.std(Y_tr)) > 1e-12:
        wr = 0.5 * (A_tr / np.clip(e_tr, 0.01, 0.99) + (1.0 - A_tr) / np.clip(1.0 - e_tr, 0.01, 0.99))
        wcf = np.minimum(wr, float(np.quantile(wr, 0.98)))
        wcf /= max(float(np.mean(wcf)), 1e-12)
        tc_clip = np.clip(tau_tr, -0.98, 0.98)
        ash = (A_tr - 0.5) * tc_clip

        def cf_nll(par: np.ndarray) -> float:
            b_cal = expit(np.clip(float(par[0]) + float(par[1]) * zc_tr, -20.0, 20.0))
            pf = np.clip(b_cal + ash, 1e-5, 1.0 - 1e-5)
            return (
                -float(np.mean(wcf * (Y_tr * np.log(pf) + (1.0 - Y_tr) * np.log1p(-pf))))
                + 1e-4 * float(par[0]) ** 2
                + 5e-4 * (float(par[1]) - 1.0) ** 2
            )

        res = minimize(cf_nll, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0), (0.40, 2.40)])
        if res.success and np.all(np.isfinite(res.x)):
            a_c, b_c = float(res.x[0]), float(res.x[1])
            bc_tr = expit(np.clip(a_c + b_c * zc_tr, -25.0, 25.0))
            bc_va = expit(np.clip(a_c + b_c * zc_va, -25.0, 25.0))
            bc_q = expit(np.clip(a_c + b_c * zc_q, -25.0, 25.0))
    return bc_tr, bc_va, bc_q


def _calibrate_binary_midpoint_r9(
    b_tr: np.ndarray,
    b_va: np.ndarray,
    b_q: np.ndarray,
    tau_tr: np.ndarray,
    A_tr: np.ndarray,
    Y_tr: np.ndarray,
    e_tr: np.ndarray,
    in_folds: np.ndarray | None,
    *,
    z_min_override: Mapping[str, float] | None = None,
    constant_contrast: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Inner-CV-gated Round 9 binary counterfactual midpoint calibration (#924 P1-04 / #1024 P1-03B).

    Proposes candidates ``{identity, intercept_only, temperature (beta in [0.55, 1.50]),
    platt (beta in [0.55, 1.50])}`` via strictly convex logit-shift counterfactual NLL on each
    inner training split ``itr``, then scores EVERY candidate strictly through the EXACT
    deployed arm reconstruction & moment projection (``project_constant_contrast_box_and_moments``
    when ``constant_contrast`` or ``std(tau) <= 1e-12``, else ``project_midpoint_preserving_arms``)
    evaluated on held-out ``iva`` using strictly ``itr``-fitted IPW arm moments. Selects a
    calibrator iff deployed paired inner-CV NLL improves (DOF-tiered z-gate) AND deployed
    weighted inner-CV Brier does not worsen (``<= id_brier + 1e-12``). Exact swap-symmetric
    under ``A <-> 1 - A``, label-swap equivariant under ``Y <-> 1 - Y``, and ``0.0`` query-batch
    independent.
    """
    bc_tr = np.clip(np.asarray(b_tr, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    bc_va = np.clip(np.asarray(b_va, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    bc_q = np.clip(np.asarray(b_q, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    zc_tr = logit(bc_tr)
    zc_va = logit(bc_va)
    zc_q = logit(bc_q)
    n_tr = len(Y_tr)
    if (
        n_tr < 36
        or float(np.std(zc_tr)) <= 1e-4
        or float(np.std(Y_tr)) <= 1e-12
        or in_folds is None
    ):
        return bc_tr, bc_va, bc_q, {"chosen": "identity", "reason": "insufficient_binary_midpoint_support"}
    uniq = np.unique(in_folds)
    if len(uniq) < 2:
        return bc_tr, bc_va, bc_q, {"chosen": "identity", "reason": "single_cv_fold"}

    a_arr = np.asarray(A_tr, dtype=np.float64)
    y_arr = np.asarray(Y_tr, dtype=np.float64)
    wr = 0.5 * (a_arr / np.clip(e_tr, 0.01, 0.99) + (1.0 - a_arr) / np.clip(1.0 - e_tr, 0.01, 0.99))
    wcf = np.minimum(wr, float(np.quantile(wr, 0.98)))
    wcf /= max(float(np.mean(wcf)), 1e-12)
    pos_all = y_arr > 0.5
    wp_all, wn_all = wcf[pos_all], wcf[~pos_all]
    k_eff_all = min(
        float((np.sum(wp_all) ** 2) / max(float(np.sum(wp_all * wp_all)), 1e-12)) if wp_all.size > 0 else 0.0,
        float((np.sum(wn_all) ** 2) / max(float(np.sum(wn_all * wn_all)), 1e-12)) if wn_all.size > 0 else 0.0,
    )
    if k_eff_all < 10.0:
        return bc_tr, bc_va, bc_q, {"chosen": "identity", "reason": "low_effective_binary_events"}

    # Midpoint-preserving arithmetic counterfactual NLL matching the exact deployed
    # reconstruction p_i = b_cal_i + (A_i - 0.5) * clip(tau_i, -t_lim_i, +t_lim_i) where
    # t_lim_i = 2 * min(b_cal_i - eps, 1 - eps - b_cal_i): exact A <-> 1 - A swap symmetry,
    # exact Y <-> 1 - Y label-swap equivariance (enforced by fwd/rev symmetrization), and
    # exact alignment with deployed CV scoring (P1-03B).
    tc = np.clip(np.asarray(tau_tr, dtype=np.float64), -0.98, 0.98)

    def _fit_cand_one(
        z_sub: np.ndarray,
        y_sub: np.ndarray,
        a_sub: np.ndarray,
        t_sub: np.ndarray,
        w_n: np.ndarray,
        mode: str,
    ) -> tuple[float, float, float]:
        inv_ns = 1.0 / float(max(len(y_sub), 1))
        eps_b = 1e-5
        s_arm = a_sub - 0.5

        def _nll_and_dtheta(th: np.ndarray) -> tuple[float, np.ndarray]:
            th_c = np.clip(th, -25.0, 25.0)
            b_cal = expit(th_c)
            db_dth = b_cal * (1.0 - b_cal)
            t_lim = np.maximum(2.0 * np.minimum(b_cal - eps_b, 1.0 - eps_b - b_cal), 0.0)
            t_eff = np.clip(t_sub, -t_lim, t_lim)
            pf = np.clip(b_cal + s_arm * t_eff, eps_b, 1.0 - eps_b)
            nll = float(np.sum(w_n * (-(y_sub * np.log(pf) + (1.0 - y_sub) * np.log1p(-pf))))) * inv_ns
            # Exact piecewise subgradient d(pf)/d(b_cal)
            inside = np.abs(t_sub) < t_lim
            lo_half = b_cal <= 0.5
            same_sign = (s_arm * np.sign(t_sub)) > 0.0
            dpf_db = np.where(
                inside,
                1.0,
                np.where(lo_half, np.where(same_sign, 2.0, 0.0), np.where(same_sign, 0.0, 2.0)),
            )
            dl_dpf = -(y_sub / pf) + ((1.0 - y_sub) / (1.0 - pf))
            d_th = w_n * dl_dpf * dpf_db * db_dth * inv_ns
            return nll, d_th

        if mode == "intercept_only":
            def _obj_ic(par: np.ndarray) -> tuple[float, np.ndarray]:
                a_v = float(par[0])
                val, d_th = _nll_and_dtheta(a_v + z_sub)
                return val + 1e-4 * a_v * a_v, np.array([float(np.sum(d_th)) + 2e-4 * a_v], dtype=np.float64)

            v0_ic = _obj_ic(np.array([0.0]))[0]
            res = minimize(
                _obj_ic, np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-3.0, 3.0)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
            )
            if np.all(np.isfinite(res.x)) and float(res.fun) <= v0_ic + 1e-12:
                return float(np.clip(res.x[0], -3.0, 3.0)), 1.0, 0.0
            return 0.0, 1.0, 0.0

        p_m_s = y_sub > 0.5
        wp_s, wn_s = w_n[p_m_s], w_n[~p_m_s]
        k_eff_s = min(
            float((np.sum(wp_s) ** 2) / max(float(np.sum(wp_s * wp_s)), 1e-12)) if wp_s.size > 0 else 0.0,
            float((np.sum(wn_s) ** 2) / max(float(np.sum(wn_s * wn_s)), 1e-12)) if wn_s.size > 0 else 0.0,
        )
        lam_b_s = max(1e-3, 0.5 / max(k_eff_s, 10.0))

        if mode == "temperature":
            z_bar = float(np.sum(w_n * z_sub) / max(float(np.sum(w_n)), 1e-12))
            dz = z_sub - z_bar

            def _obj_tp(par: np.ndarray) -> tuple[float, np.ndarray]:
                b_v = float(par[0])
                val, d_th = _nll_and_dtheta(z_bar + b_v * dz)
                return (
                    val + 0.5 * lam_b_s * (b_v - 1.0) ** 2,
                    np.array([float(np.sum(d_th * dz)) + lam_b_s * (b_v - 1.0)], dtype=np.float64),
                )

            v0_tp = _obj_tp(np.array([1.0]))[0]
            res = minimize(
                _obj_tp, np.array([1.0]), jac=True, method="L-BFGS-B", bounds=[(0.55, 1.50)],
                options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
            )
            if np.all(np.isfinite(res.x)) and float(res.fun) <= v0_tp + 1e-12:
                return z_bar, float(np.clip(res.x[0], 0.55, 1.50)), z_bar
            return z_bar, 1.0, z_bar

        def _obj_pl(par: np.ndarray) -> tuple[float, np.ndarray]:
            a_v, b_v = float(par[0]), float(par[1])
            val, d_th = _nll_and_dtheta(a_v + b_v * z_sub)
            return (
                val + 1e-4 * a_v * a_v + 0.5 * lam_b_s * (b_v - 1.0) ** 2,
                np.array(
                    [float(np.sum(d_th)) + 2e-4 * a_v, float(np.sum(d_th * z_sub)) + lam_b_s * (b_v - 1.0)],
                    dtype=np.float64,
                ),
            )

        v0_pl = _obj_pl(np.array([0.0, 1.0]))[0]
        res = minimize(
            _obj_pl, np.array([0.0, 1.0]), jac=True, method="L-BFGS-B", bounds=[(-3.0, 3.0), (0.55, 1.50)],
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200},
        )
        if np.all(np.isfinite(res.x)) and float(res.fun) <= v0_pl + 1e-12:
            return float(np.clip(res.x[0], -3.0, 3.0)), float(np.clip(res.x[1], 0.55, 1.50)), 0.0
        return 0.0, 1.0, 0.0

    def _fit_cand(z_sub: np.ndarray, y_sub: np.ndarray, a_sub: np.ndarray, t_sub: np.ndarray, w_sub: np.ndarray, mode: str) -> tuple[float, float, float]:
        w_n = w_sub / max(float(np.mean(w_sub)), 1e-12)
        af, bf, cf = _fit_cand_one(z_sub, y_sub, a_sub, t_sub, w_n, mode)
        ar, br, cr = _fit_cand_one(-z_sub, 1.0 - y_sub, a_sub, -t_sub, w_n, mode)
        return 0.5 * (af - ar), 0.5 * (bf + br), 0.5 * (cf - cr)

    is_const_tau = bool(constant_contrast or float(np.std(tc)) <= 1e-12)
    # Under constant_contrast=True, fitting a logit slope on Y ~ b + (A-0.5)*tau_const suffers
    # omitted-CATE attenuation bias (b < 1) whenever Var(tau(X)) > 0; arm-specific slope
    # calibration belongs in Stage A (arm_calibration.py), while Stage B only corrects intercept.
    mid_cands: tuple[str, ...] = ("intercept_only",) if is_const_tau else ("intercept_only", "temperature", "platt")
    e_clip_arr = np.clip(np.asarray(e_tr, dtype=np.float64), 0.01, 0.99)
    oof_pf: dict[str, np.ndarray] = {
        nm: np.clip(bc_tr + (a_arr - 0.5) * tc, 1e-5, 1.0 - 1e-5)
        for nm in ("identity", *mid_cands)
    }
    for fv in uniq:
        itr = in_folds != fv
        iva = in_folds == fv
        if int(np.sum(itr)) < 16 or float(np.std(y_arr[itr])) <= 1e-12:
            continue
        # Strictly itr-only IPW arm target moments (exact A <-> 1 - A & Y <-> 1 - Y equivariance)
        a_i_arr = a_arr[itr]
        y_i_arr = y_arr[itr]
        e_i_arr = e_clip_arr[itr]
        w0_i = (1.0 - a_i_arr) / (1.0 - e_i_arr)
        w1_i = a_i_arr / e_i_arr
        s0_i = float(np.sum(w0_i))
        s1_i = float(np.sum(w1_i))
        p_bar_i = float(np.clip(np.mean(y_i_arr), 1e-4, 1.0 - 1e-4))
        p0_i = float(np.clip(np.sum(w0_i * y_i_arr) / s0_i, 1e-4, 1.0 - 1e-4)) if s0_i > 1e-12 else p_bar_i
        p1_i = float(np.clip(np.sum(w1_i * y_i_arr) / s1_i, 1e-4, 1.0 - 1e-4)) if s1_i > 1e-12 else p_bar_i
        lo_b_i = min(1e-5, p0_i, p1_i)
        hi_b_i = max(1.0 - 1e-5, p0_i, p1_i)

        def _deploy_fold_pf(b_tr_c: np.ndarray, b_va_c: np.ndarray) -> np.ndarray:
            u0_tr_c = b_tr_c - 0.5 * tc[itr]
            u1_tr_c = b_tr_c + 0.5 * tc[itr]
            u0_va_c = b_va_c - 0.5 * tc[iva]
            u1_va_c = b_va_c + 0.5 * tc[iva]
            if is_const_tau:
                m0_c, m1_c, _ = project_constant_contrast_box_and_moments(
                    u0_tr_c, u1_tr_c, u0_va_c, u1_va_c, p0_i, p1_i, is_bounded=True, lo=0.0, hi=1.0
                )
            else:
                m0_c, m1_c, _ = project_midpoint_preserving_arms(
                    u0_tr_c, u1_tr_c, u0_va_c, u1_va_c, p0_i, p1_i, is_bounded=True, lo=lo_b_i, hi=hi_b_i
                )
            return np.clip(np.where(a_arr[iva] >= 0.5, m1_c, m0_c), 1e-5, 1.0 - 1e-5)

        oof_pf["identity"][iva] = _deploy_fold_pf(bc_tr[itr], bc_tr[iva])
        for nm in mid_cands:
            a_i, b_i, c_i = _fit_cand(zc_tr[itr], y_arr[itr], a_arr[itr], tc[itr], wcf[itr], nm)
            b_itr_cand = np.clip(expit(np.clip(a_i + b_i * (zc_tr[itr] - c_i), -25.0, 25.0)), 1e-5, 1.0 - 1e-5)
            b_iva_cand = np.clip(expit(np.clip(a_i + b_i * (zc_tr[iva] - c_i), -25.0, 25.0)), 1e-5, 1.0 - 1e-5)
            oof_pf[nm][iva] = _deploy_fold_pf(b_itr_cand, b_iva_cand)

    nll_rows: dict[str, np.ndarray] = {}
    brier_means: dict[str, float] = {}
    nll_means: dict[str, float] = {}
    for nm, pf in oof_pf.items():
        pf_c = np.clip(pf, 1e-5, 1.0 - 1e-5)
        nll_rows[nm] = wcf * (-(y_arr * np.log(pf_c) + (1.0 - y_arr) * np.log1p(-pf_c)))
        nll_means[nm] = float(np.mean(nll_rows[nm]))
        brier_means[nm] = float(np.mean(wcf * (y_arr - pf_c) ** 2))

    chosen = "identity"
    best_nll = nll_means["identity"]
    id_brier = brier_means["identity"]
    z_min_mid = (
        dict(z_min_override)
        if z_min_override is not None
        else {"intercept_only": 1.00, "temperature": 1.00, "platt": 1.25}
    )
    for nm in mid_cands:
        diff = nll_rows["identity"] - nll_rows[nm]
        imp = float(np.mean(diff))
        sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        se_d = sd_d / math.sqrt(float(len(diff))) if sd_d > 0.0 else 0.0
        z_imp = (imp / se_d) if se_d > 1e-12 else (float("inf") if imp > 0.0 else 0.0)
        if (
            imp > 0.0
            and z_imp >= z_min_mid[nm]
            and brier_means[nm] <= id_brier + 1e-12
            and nll_means[nm] < best_nll - 1e-12
        ):
            chosen = nm
            best_nll = nll_means[nm]

    if chosen == "identity":
        return bc_tr, bc_va, bc_q, {"chosen": "identity", "cv_nll": nll_means, "cv_brier": brier_means}

    a_f, b_f, c_f = _fit_cand(zc_tr, y_arr, a_arr, tc, wcf, chosen)
    return (
        np.clip(expit(np.clip(a_f + b_f * (zc_tr - c_f), -25.0, 25.0)), 1e-5, 1.0 - 1e-5),
        np.clip(expit(np.clip(a_f + b_f * (zc_va - c_f), -25.0, 25.0)), 1e-5, 1.0 - 1e-5),
        np.clip(expit(np.clip(a_f + b_f * (zc_q - c_f), -25.0, 25.0)), 1e-5, 1.0 - 1e-5),
        {"chosen": chosen, "alpha": a_f, "beta": b_f, "z_center": c_f, "cv_nll": nll_means, "cv_brier": brier_means},
    )


def _fit_outer_fold_universe(
    *,
    fold_k: int,
    bf_tr: _BlockBundle,
    bf_va: _BlockBundle,
    bf_q: _BlockBundle,
    A_tr_int: np.ndarray,
    Y_tr_raw: np.ndarray,
    t_tr_norm: np.ndarray | None,
    ev_tr: np.ndarray | None,
    outcome_type: str,
    mode: str,
    alpha_grid: tuple[float, ...],
    rmst_n_bins: int,
    cf_trees: int,
    seed: int,
    continuous_midpoint_recal: bool = False,
    exact_unrounded_rmst_edges: bool = False,
    nonneg_linear_recal: bool = False,
    tr_only_het_activation: bool = False,
    v33_deep: bool = False,
    v34_hardened: bool = False,
    v35_enhanced: bool = False,
    in_folds_override: np.ndarray | None = None,
    bf_tr_base: _BlockBundle | None = None,
    mil_feature_names: Sequence[str] | None = None,
    mil_inner_bundles: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    mil_single_bundles: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
    mil_inner_sub_splits: Mapping[int, np.ndarray] | None = None,
    mil_inner_sub_tr_means: Mapping[int, Mapping[int, Mapping[str, float]]] | None = None,
    mil_integration_mode: str = "concat_legacy",
    mil_repr_dim: int = 6,
    mil_Z_tr: np.ndarray | None = None,
    mil_Z_va: np.ndarray | None = None,
    mil_Z_q: np.ndarray | None = None,
    sent_tr: SentenceSetSplit | None = None,
    sent_va: SentenceSetSplit | None = None,
    sent_q: SentenceSetSplit | None = None,
    use_centered_tensor: bool = False,
    use_mkl_signed_interactions: bool | None = None,
    use_sparse_effect: bool = False,
    use_sparse_prior: bool = False,
    use_residual_midpoint: bool = False,
    phrase_data: tuple[PhraseInputs, PhraseInputs, PhraseInputs] | None = None,
    sparse_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    use_phrase_balance: bool = False,
    phrase_encoder: Callable[[str], np.ndarray] | None = None,
    encounter_inner: NestedEncounters | None = None,
    mod_presence_inner: NestedModalityPresence | None = None,
    wide_inner: WideScreen | None = None,
    full_manual_va: np.ndarray | None = None,
    full_manual_q: np.ndarray | None = None,
    outer_wide_keep: np.ndarray | None = None,
    use_wide_two_tier_cate: bool = False,
    use_cross_modal_riesz: bool = False,
    use_arm_calibration: bool = False,
    use_r9_nonlinear_screen: bool = False,
    raw_manual_va: np.ndarray | None = None,
    n_outer_folds: int = 5,
) -> _OuterFoldResult:
    """Hermetically sealed outer-fold universe: NEVER receives Y_va or A_va!

    Every scaling parameter, inner CV split, base nuisance model, simplex
    stacking weight, Platt calibrator, small-arm pooled weight, RMST hazard,
    CATE expert (incl. t_plug_stack), convex-simplex CATE weight, EB shrinkage,
    midpoint model, and binary counterfactual calibrator is fitted STRICTLY on
    ``tr`` and applied ONCE to ``va`` and ``q``.
    When ``v33_deep=True``, inner-fold stacking, Platt calibration, continuous
    scaling, and RMST grids also use a 3-fold pairwise nested sub-split so
    each inner fold ``I_j`` is 100% decoupled (exact ``0.0`` perturbation).
    """
    fallbacks: list[dict[str, Any]] = []
    n_tr, n_va, n_q = bf_tr.n_rows, bf_va.n_rows, bf_q.n_rows
    A_tr = A_tr_int.astype(np.float64)
    is_bin = outcome_type == "binary"
    is_rmst = outcome_type == "rmst"
    is_bnd = is_bin or is_rmst
    crossfit_aux = v35_enhanced and v34_hardened and v33_deep

    # 1. Strictly fold-k-local outcome scaling (ZERO leakage from va!; on v33_deep continuous
    #    nuisances scale strictly inside each subset fit so inner folds I_j stay 0.0-decoupled!)
    if is_bin or is_rmst or v33_deep:
        y_loc_k, y_scale_k = 0.0, 1.0
        Y_tr_s = Y_tr_raw.astype(np.float64)
        y_surr_tr = np.minimum(t_tr_norm, 1.0) if (is_rmst and t_tr_norm is not None) else Y_tr_s
    else:
        y_loc_k, y_scale_k = _robust_continuous_scale(Y_tr_raw, relative=v35_enhanced)
        Y_tr_s = (Y_tr_raw - y_loc_k) / y_scale_k
        y_surr_tr = Y_tr_s

    n0_tr, n1_tr = int(np.sum(A_tr < 0.5)), int(np.sum(A_tr >= 0.5))
    n_min_tr = min(n0_tr, n1_tr)
    if in_folds_override is not None and len(in_folds_override) == n_tr:
        in_folds = np.asarray(in_folds_override, dtype=np.int64)
        M_in = int(len(np.unique(in_folds)))
    else:
        M_in = 3 if (n_min_tr >= 12 and n_tr >= 60) else 2
        in_folds = _swap_symmetric_folds(A_tr_int, M_in, seed=seed + 101 + fold_k * 31)
    uniq_in = np.unique(in_folds)

    pi_min_tr = min(float(np.mean(A_tr)), 1.0 - float(np.mean(A_tr)))
    # General Gate-I1 small-n regime (opt-in Round 9 mode only; bare V35_BASE unchanged):
    # when n_tr < 50 or min(n0_tr, n1_tr) < 20, restrict propensity/outcome stacks strictly to
    # low-DOF regularized linear/ridge learners and apply an adaptive prevalence-scaled propensity
    # floor min(0.15, 0.45 * pi_min_tr) to reduce variance of small-arm fits.
    small_n_r9 = bool(use_arm_calibration and (n_tr < 50 or n_min_tr < 20))
    eta_clip_k = max(0.005, min(0.015, 0.10 * pi_min_tr, 0.5 / math.sqrt(max(float(n_tr), 1.0))))
    if small_n_r9:
        eta_clip_k = max(eta_clip_k, min(0.15, 0.45 * pi_min_tr))

    # Strictly I_m-free inner-fold MIL feature helpers (EXACT 0.0 downstream inner-fold decoupling!)
    # - "superlearner": MIL predictions (e_mil, m_mil, mil_eff, mil_t, b_mil) enter strictly as
    #   SuperLearner stacker candidates (ZERO feature columns in bf_tr -> ZERO feature crowding!).
    # - "superlearner_repr": SuperLearner stacking PLUS a separately penalized orthogonalized SVD
    #   block ``neural_mil_repr`` (<= mil_repr_dim cols, capped at <= 4 nonlinear screen slots).
    # - "concat_legacy": legacy 30d ``neural_mil`` block concatenation into bf_tr.
    _canon_mil = None
    if bf_tr_base is not None and mil_integration_mode == "concat_legacy":
        from oci.swarm_pipeline.neural_mil import canonicalize_mil_matrix_for_arms as _canon_mil

    mil_has_raw = bool(
        mil_integration_mode in ("superlearner", "superlearner_repr")
        and mil_Z_tr is not None
        and mil_Z_va is not None
        and mil_Z_q is not None
        and mil_Z_tr.shape[1] > 0
        and mil_feature_names
    )
    mil_inner_complete = bool(
        mil_has_raw
        and mil_inner_bundles is not None
        and all(
            int(u) in mil_inner_bundles
            and mil_inner_bundles[int(u)][0].shape[0] == int(np.sum(in_folds != u))
            and mil_inner_bundles[int(u)][1].shape[0] == int(np.sum(in_folds == u))
            for u in uniq_in
        )
    )
    mil_single_complete = bool(
        mil_inner_complete
        and mil_single_bundles is not None
        and all(
            int(u) in mil_single_bundles
            and mil_single_bundles[int(u)][0].shape[0] == int(np.sum(in_folds == u))
            and mil_single_bundles[int(u)][1].shape[0] == int(np.sum(in_folds != u))
            for u in uniq_in
        )
    )
    mil_subsplit_complete = bool(
        mil_inner_complete
        and mil_inner_sub_splits is not None
        and mil_inner_sub_tr_means is not None
        and all(
            int(u) in mil_inner_sub_splits
            and len(mil_inner_sub_splits[int(u)]) == int(np.sum(in_folds != u))
            and int(u) in mil_inner_sub_tr_means
            and 0 in mil_inner_sub_tr_means[int(u)]
            and 1 in mil_inner_sub_tr_means[int(u)]
            for u in uniq_in
        )
    )
    mil_sl_active = bool(
        mil_inner_complete
        and (
            (mil_single_complete if len(uniq_in) == 3 else mil_subsplit_complete)
            or (not v33_deep)
        )
    )
    mil_tr_p = _extract_mil_sl_preds(mil_Z_tr, mil_feature_names, outcome_type) if (mil_sl_active and mil_Z_tr is not None and mil_feature_names) else None
    mil_va_p = _extract_mil_sl_preds(mil_Z_va, mil_feature_names, outcome_type) if (mil_sl_active and mil_Z_va is not None and mil_feature_names) else None
    mil_q_p = _extract_mil_sl_preds(mil_Z_q, mil_feature_names, outcome_type) if (mil_sl_active and mil_Z_q is not None and mil_feature_names) else None
    mil_in_p: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    mil_sg_p: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    if mil_sl_active and mil_inner_bundles is not None and mil_feature_names:
        for u in uniq_in:
            ui = int(u)
            z_itr_u, z_iva_u = mil_inner_bundles[ui]
            mil_in_p[ui] = (
                _extract_mil_sl_preds(z_itr_u, mil_feature_names, outcome_type),
                _extract_mil_sl_preds(z_iva_u, mil_feature_names, outcome_type),
            )
        if mil_single_complete and mil_single_bundles is not None:
            for u in uniq_in:
                ui = int(u)
                z_ia_u, z_oth_u = mil_single_bundles[ui]
                mil_sg_p[ui] = (
                    _extract_mil_sl_preds(z_ia_u, mil_feature_names, outcome_type),
                    _extract_mil_sl_preds(z_oth_u, mil_feature_names, outcome_type),
                )

    def _get_mj_subsplit(m_id: int, idx_mj_arr: np.ndarray, fallback_seed: int) -> np.ndarray:
        """Canonical 2-fold sub-split inside tr \\ I_m shared identically across MIL and Stages 2/3/5/6."""
        mi_k = int(m_id)
        if (
            mil_sl_active
            and mil_inner_sub_splits is not None
            and mi_k in mil_inner_sub_splits
            and len(mil_inner_sub_splits[mi_k]) == len(idx_mj_arr)
        ):
            return np.asarray(mil_inner_sub_splits[mi_k], dtype=np.int64)
        return _swap_symmetric_folds(A_tr_int[idx_mj_arr], 2, seed=fallback_seed)

    def _inner_before_views(m_id: int, itr_idx: np.ndarray, iva_idx: np.ndarray) -> tuple[_BlockBundle, _BlockBundle]:
        if bf_tr_base is None:
            return bf_tr.slice_rows(itr_idx), bf_tr.slice_rows(iva_idx)
        mi = int(m_id)
        if mil_integration_mode == "superlearner":
            return bf_tr_base.slice_rows(itr_idx), bf_tr_base.slice_rows(iva_idx)
        if mil_inner_bundles is not None and mi in mil_inner_bundles and mil_feature_names:
            z_itr_m, z_iva_m = mil_inner_bundles[mi]
            if z_itr_m.shape[0] == len(itr_idx) and z_iva_m.shape[0] == len(iva_idx):
                if mil_integration_mode == "superlearner_repr":
                    proj_m = _fit_mil_repr_projector(z_itr_m, mil_feature_names, outcome_type, max_dim=mil_repr_dim)
                    r_itr, r_nms = _apply_mil_repr_projector(z_itr_m, proj_m)
                    r_iva, _ = _apply_mil_repr_projector(z_iva_m, proj_m)
                    return (
                        _attach_single_mil_block(bf_tr_base.slice_rows(itr_idx), r_itr, r_nms, block_name="neural_mil_repr"),
                        _attach_single_mil_block(bf_tr_base.slice_rows(iva_idx), r_iva, r_nms, block_name="neural_mil_repr"),
                    )
                assert _canon_mil is not None
                a_ref_m = A_tr_int[itr_idx]
                return (
                    _attach_single_mil_block(
                        bf_tr_base.slice_rows(itr_idx),
                        _canon_mil(z_itr_m, a_ref_m, outcome_type),
                        mil_feature_names,
                    ),
                    _attach_single_mil_block(
                        bf_tr_base.slice_rows(iva_idx),
                        _canon_mil(z_iva_m, a_ref_m, outcome_type),
                        mil_feature_names,
                    ),
                )
        return bf_tr_base.slice_rows(itr_idx), bf_tr_base.slice_rows(iva_idx)

    def _single_before_views(a_id: int, ia_idx: np.ndarray, oth_idx: np.ndarray) -> tuple[_BlockBundle, _BlockBundle]:
        if bf_tr_base is None:
            return bf_tr.slice_rows(ia_idx), bf_tr.slice_rows(oth_idx)
        ai = int(a_id)
        if mil_integration_mode == "superlearner":
            return bf_tr_base.slice_rows(ia_idx), bf_tr_base.slice_rows(oth_idx)
        if mil_single_bundles is not None and ai in mil_single_bundles and mil_feature_names:
            z_ia, z_oth = mil_single_bundles[ai]
            if z_ia.shape[0] == len(ia_idx) and z_oth.shape[0] == len(oth_idx):
                if mil_integration_mode == "superlearner_repr":
                    proj_a = _fit_mil_repr_projector(z_ia, mil_feature_names, outcome_type, max_dim=mil_repr_dim)
                    r_ia, r_nms = _apply_mil_repr_projector(z_ia, proj_a)
                    r_oth, _ = _apply_mil_repr_projector(z_oth, proj_a)
                    return (
                        _attach_single_mil_block(bf_tr_base.slice_rows(ia_idx), r_ia, r_nms, block_name="neural_mil_repr"),
                        _attach_single_mil_block(bf_tr_base.slice_rows(oth_idx), r_oth, r_nms, block_name="neural_mil_repr"),
                    )
                assert _canon_mil is not None
                a_ref_a = A_tr_int[ia_idx]
                return (
                    _attach_single_mil_block(
                        bf_tr_base.slice_rows(ia_idx),
                        _canon_mil(z_ia, a_ref_a, outcome_type),
                        mil_feature_names,
                    ),
                    _attach_single_mil_block(
                        bf_tr_base.slice_rows(oth_idx),
                        _canon_mil(z_oth, a_ref_a, outcome_type),
                        mil_feature_names,
                    ),
                )
        return bf_tr_base.slice_rows(ia_idx), bf_tr_base.slice_rows(oth_idx)

    def _wide_cate_view(
        rows: np.ndarray, hold: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray] | None:
        if not use_wide_two_tier_cate or wide_inner is None or full_manual_va is None or outer_wide_keep is None:
            return None
        if hold is None:
            return wide_inner.manual, full_manual_va, full_manual_q, outer_wide_keep
        xm_w, xh_w, _, km_w = wide_inner.pair(rows, hold)
        return xm_w, xh_w, None, km_w

    def _refit_split_views(
        rows: np.ndarray, hold: np.ndarray, train: _BlockBundle, evaluate: _BlockBundle,
    ) -> tuple[_BlockBundle, _BlockBundle]:
        if wide_inner is not None:
            xm, xh, names, keep = wide_inner.pair(rows, hold)
            train = _with_selected_manual(train, xm, names, keep)
            evaluate = _with_selected_manual(evaluate, xh, names, keep)
        if encounter_inner is not None:
            a, b = encounter_inner.pair(rows, hold)
            train, evaluate = _with_encounters(train, a), _with_encounters(evaluate, b)
        if mod_presence_inner is not None:
            am, bm = mod_presence_inner.pair(rows, hold)
            train, evaluate = _with_modality_presence(train, am), _with_modality_presence(evaluate, bm)
        return train, evaluate

    def _get_inner_bundles(m_id: int, itr_idx: np.ndarray, iva_idx: np.ndarray) -> tuple[_BlockBundle, _BlockBundle]:
        return _refit_split_views(itr_idx, iva_idx, *_inner_before_views(m_id, itr_idx, iva_idx))

    def _get_single_bundles(a_id: int, ia_idx: np.ndarray, oth_idx: np.ndarray) -> tuple[_BlockBundle, _BlockBundle]:
        return _refit_split_views(ia_idx, oth_idx, *_single_before_views(a_id, ia_idx, oth_idx))

    def _subpair(
        base: _BlockBundle, rows: np.ndarray, hold: np.ndarray, parent: np.ndarray | None = None,
    ) -> tuple[_BlockBundle, _BlockBundle]:
        src, ev = (rows, hold) if parent is None else (parent[rows], parent[hold])
        return _refit_split_views(src, ev, base.slice_rows(rows), base.slice_rows(hold))

    def _get_mj_bundle(j_id: int, idx_mj_arr: np.ndarray) -> _BlockBundle:
        if bf_tr_base is None:
            return bf_tr.slice_rows(idx_mj_arr)
        ji = int(j_id)
        if mil_integration_mode == "superlearner":
            return bf_tr_base.slice_rows(idx_mj_arr)
        if mil_inner_bundles is not None and ji in mil_inner_bundles and mil_feature_names:
            z_itr_j, _ = mil_inner_bundles[ji]
            if z_itr_j.shape[0] == len(idx_mj_arr):
                if mil_integration_mode == "superlearner_repr":
                    proj_j = _fit_mil_repr_projector(z_itr_j, mil_feature_names, outcome_type, max_dim=mil_repr_dim)
                    r_j, r_nms = _apply_mil_repr_projector(z_itr_j, proj_j)
                    return _attach_single_mil_block(
                        bf_tr_base.slice_rows(idx_mj_arr), r_j, r_nms, block_name="neural_mil_repr"
                    )
                assert _canon_mil is not None
                return _attach_single_mil_block(
                    bf_tr_base.slice_rows(idx_mj_arr),
                    _canon_mil(z_itr_j, A_tr_int[idx_mj_arr], outcome_type),
                    mil_feature_names,
                )
        return bf_tr_base.slice_rows(idx_mj_arr)

    # 2. Propensity: strictly inner M-fold CV -> inner simplex weights -> inner Platt -> refit on tr
    def _slice_sent(idx_arr: np.ndarray) -> SentenceSetSplit | None:
        if sent_tr is None or not sent_tr.active:
            return None
        return sent_tr.slice_rows(idx_arr)

    # Assignment and pooled outcomes reuse a fit only for identical training
    # AND evaluation indices. In the two-fold branch their subsplits can differ.
    phrase_cache: dict[tuple[bytes, bytes | None], PhrasePredictions] = {}

    def _phrase_fit(sub: np.ndarray, hold: np.ndarray | None) -> PhrasePredictions:
        assert phrase_data is not None
        train, held, query = phrase_data
        key = (sub.tobytes(), None if hold is None else hold.tobytes())
        if key not in phrase_cache:
            evaluation = held.append(query) if hold is None else train.take(hold)
            phrase_cache[key] = fit_phrase_candidates(
                train.take(sub),
                evaluation,
                A_tr[sub],
                None if is_rmst else Y_tr_raw[sub],
                binary=is_bin,
                encode=phrase_encoder,
                balance=use_phrase_balance,
            )
        return phrase_cache[key]

    def _sparse_view(
        sub: np.ndarray, hold: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
        # Use the same fold-local structured and factor basis in the two
        # experimental sparse regressions. No outcome columns or fitted
        # predictions from the phrase models enter this design.
        if phrase_data is None or not (use_sparse_effect or use_sparse_prior):
            return None
        basis = _phrase_fit(sub, hold).basis
        if basis is None or not basis.shape[1]:
            return None
        va_end = len(sub) + (len(hold) if hold is not None else n_va)
        return basis[:len(sub)], basis[len(sub):va_end], basis[va_end:] if hold is None else None

    if sparse_data is not None:
        from oci.swarm_pipeline.sparse_propensity import sparse_propensity_fold

    prop_fb = fallbacks if v34_hardened else None
    # Reuse the small Stage 5 propensity fits for calibration *inside* each
    # half. Never train a calibrator using predictions from the opposite fit.
    e_aux_cache: dict[tuple[bytes, bytes, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # Canonical physical-arm orientation for propensity fitting when cross-modal Riesz is active (P1-D08):
    # A_phys[i] = 1{A_tr[i] != A_tr[0]} is bit-for-bit invariant under A <-> 1 - A, yielding exact 0.0 ULP
    # swap invariance for propensity and cross-modal Riesz screening regardless of residual conditioning.
    flip_prop_phys = bool(use_cross_modal_riesz and n_tr > 0 and float(A_tr[0]) > 0.5)
    A_prop_tr = (1.0 - A_tr) if flip_prop_phys else A_tr
    A_prop_int = (1 - A_tr_int) if flip_prop_phys else A_tr_int

    def _orient_prop_pred(p_arr: np.ndarray) -> np.ndarray:
        return (1.0 - p_arr) if flip_prop_phys else p_arr

    def _screen_outcome(rows: np.ndarray | slice) -> np.ndarray:
        """Keep the propensity screen on the same scale at every fit depth."""
        y = y_surr_tr[rows]
        if not v35_enhanced or is_bnd:
            return y
        treated = A_prop_tr[rows] >= 0.5
        y0 = float(np.mean(y[~treated])) if np.any(~treated) else 0.0
        y1 = float(np.mean(y[treated])) if np.any(treated) else 0.0
        centered = y - np.where(treated, y1, y0)
        scaled: np.ndarray = centered / _robust_continuous_scale(centered, relative=True)[1]
        return scaled

    def _auxiliary_propensities(
        src: np.ndarray, hold: np.ndarray, run_seed: int, label: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return source OOF, stacked holdout, and holdout base predictions."""
        key = (src.tobytes(), hold.tobytes(), run_seed)
        if key in e_aux_cache:
            return e_aux_cache[key]
        # A supervised representation on src can depend on both halves of src.
        bf_base = bf_tr_base if bf_tr_base is not None else bf_tr
        a_src = A_prop_tr[src]
        eta_src = _auxiliary_clip(a_src, small_n_floor=use_arm_calibration)
        e_source = np.full(len(src), 0.5)
        cols: dict[str, np.ndarray] = {}

        def _fit_small(rows: np.ndarray, ev: np.ndarray, offset: int, suffix: str) -> dict[str, np.ndarray]:
            y = _screen_outcome(rows)
            train_sf, ev_sf = _subpair(bf_base, rows, ev)
            fitted = _fit_propensity_models_set(
                train_sf, ev_sf, None, A_prop_tr[rows], y, None,
                mode="small", is_refit=False, seed=run_seed + offset, screen_highdim=True,
                fallbacks=prop_fb, stage_label=f"{label}_e_{suffix}",
            )
            if small_n_r9:
                low_fit = {nm: v[0] for nm, v in fitted.items() if nm in ("e_block", "e_l1")}
                if low_fit:
                    return low_fit
            return {nm: v[0] for nm, v in fitted.items()}

        if len(src) >= 2:
            sf = _auxiliary_partition(_swap_symmetric_folds(A_prop_int[src], 2, seed=run_seed + 13))
            for sk in (0, 1):
                tr, va = sf != sk, sf == sk
                floor = _auxiliary_clip(a_src[tr], small_n_floor=use_arm_calibration)
                if len(src) >= 12:
                    base = _fit_small(src[tr], src[va], 53 + sk * 5, f"s{sk}")
                    for nm, pv in base.items():
                        if nm not in cols:
                            cols[nm] = np.full(len(src), np.nan)
                        cols[nm][va] = pv
                    pred = np.mean(np.column_stack([base[nm] for nm in sorted(base)]), axis=1)
                else:
                    pred = np.mean(a_src[tr])
                e_source[va] = np.clip(pred, floor, 1.0 - floor)
        if cols:
            names = sorted(cols)
            ref = _fit_small(src, hold, 67, "ref")
            _assert_complete_fold_dict(cols, names, len(src), stage=f"{label}_e_train")
            _assert_complete_fold_dict(ref, names, len(hold), stage=f"{label}_e_hold")
            w = _fit_simplex_weights(np.column_stack([cols[nm] for nm in names]), a_src, is_binary=True)
            held_cols = np.column_stack([ref[nm] for nm in names])
            e_held = np.clip(held_cols @ w, eta_src, 1.0 - eta_src)
        else:
            e_held = np.full(len(hold), np.clip(np.mean(a_src), eta_src, 1.0 - eta_src))
            held_cols = e_held[:, None]
        result = (e_source, e_held, held_cols)
        e_aux_cache[key] = result
        return result

    sub_calibration: dict[int, CalibrationFolds] = {}
    e_mj_by_fold: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if crossfit_aux:
        for m in uniq_in:
            mi = int(m)
            itr = np.flatnonzero(in_folds != m)
            if len(uniq_in) == 3:
                sub = in_folds[itr]
            else:
                # Keep the existing outcome split, including any MIL alignment.
                # The separate propensity split remains in the main stack fit.
                sub = _auxiliary_partition(_get_mj_subsplit(mi, itr, seed + 419 + fold_k * 19 + mi))
            training: dict[int, np.ndarray] = {}
            clips: dict[int, float] = {}
            e_aux = np.full(len(itr), np.nan)
            for pos, g in enumerate(np.unique(sub)):
                src, hold = itr[sub != g], itr[sub == g]
                if len(uniq_in) == 3:
                    ai = int(in_folds[src[0]])
                    hold = np.flatnonzero(in_folds != ai)
                    run_seed = seed + 541 + fold_k * 23 + ai * 11
                    label = f"fold{fold_k}_s5single{ai}"
                else:
                    run_seed = seed + 541 + fold_k * 23 + mi * 11 + pos * 3
                    label = f"fold{fold_k}_in{mi}_s5sub{pos}"
                e_src, _, held_cols = _auxiliary_propensities(src, hold, run_seed, label)
                training[int(g)] = e_src
                floor = clips[int(g)] = _auxiliary_clip(A_prop_tr[src], small_n_floor=use_arm_calibration)
                if len(uniq_in) != 3:
                    # Equal weights on the small refits, plus the existing
                    # source-only phrase and MIL columns where available.
                    parts = [held_cols]
                    if phrase_data is not None:
                        parts.append(_orient_prop_pred(_phrase_fit(src, hold).propensity))
                    if sparse_data is not None:
                        parts.append(sparse_propensity_fold(sparse_data, A_prop_tr, src, hold)[0])
                    if mil_sl_active and mi in mil_in_p:
                        parts.append(_orient_prop_pred(mil_in_p[mi][0]["e"][sub == g]))
                    e_aux[sub == g] = np.clip(np.mean(np.column_stack(parts), axis=1), floor, 1.0 - floor)
            sub_calibration[mi] = CalibrationFolds(sub, training, clips)
            if len(uniq_in) != 3:
                e_mj_by_fold[mi] = (itr, e_aux)

    # Flag & cached inner-itr-only validation bundle for strictly itr_m-isolated bagged-risk
    # ranking (P1-02B: external va nuisance predictions come ONLY from itr_m fits, zero iva contact).
    compute_kv_bag_va = bool(
        v34_hardened
        and use_wide_two_tier_cate
        and (not is_rmst)
        and (outer_wide_keep is not None)
        and (set(bf_va.blocks.keys()) <= {"manual"})
        and len(uniq_in) >= 2
        and (phrase_data is None or not (use_sparse_effect or use_sparse_prior))
    )
    _inner_va_bundle_cache: dict[int, tuple[_BlockBundle | None, np.ndarray | None]] = {}

    def _get_inner_va_bundle(m_id: int, itr_idx: np.ndarray) -> tuple[_BlockBundle | None, np.ndarray | None]:
        if not compute_kv_bag_va:
            return None, None
        if m_id in _inner_va_bundle_cache:
            return _inner_va_bundle_cache[m_id]
        bf_c_itr_chk, _ = _get_inner_bundles(m_id, itr_idx, np.where(in_folds == m_id)[0])
        cand_va: _BlockBundle | None = bf_va
        x_va_ext_w: np.ndarray | None = None
        if wide_inner is not None:
            if raw_manual_va is not None:
                x_va_ext_w, names_wm, keep_wm = wide_inner.transform_external(itr_idx, raw_manual_va)
                cand_va = _with_selected_manual(bf_va, x_va_ext_w, names_wm, keep_wm)
            else:
                cand_va = None
        out_b: _BlockBundle | None = None
        if cand_va is not None and set(cand_va.blocks.keys()) == set(bf_c_itr_chk.blocks.keys()):
            if all(cand_va.blocks[bk].shape[1] == bf_c_itr_chk.blocks[bk].shape[1] for bk in bf_c_itr_chk.blocks):
                out_b = cand_va
        _inner_va_bundle_cache[m_id] = (out_b, x_va_ext_w if out_b is not None else None)
        return _inner_va_bundle_cache[m_id]

    e_in_base: dict[str, np.ndarray] = {}
    e_va_in_base: dict[int, dict[str, np.ndarray]] = {}
    writes_e = np.zeros(n_tr, dtype=np.int64)
    for m in uniq_in:
        itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
        writes_e[iva] += 1
        bf_itr_m, bf_iva_m = _get_inner_bundles(int(m), itr, iva)
        bf_va_m_ext, _ = _get_inner_va_bundle(int(m), itr)
        res_em = _fit_propensity_models_set(
            bf_itr_m, bf_iva_m, bf_va_m_ext,
            A_prop_tr[itr], _screen_outcome(itr), None,
            mode=mode, is_refit=False, seed=seed + 307 + fold_k * 17 + int(m),
            v33_deep=v33_deep, enable_d5_lgb=v35_enhanced,
            use_centered_tensor=use_centered_tensor,
            use_r9_nonlinear_screen=use_r9_nonlinear_screen,
            fallbacks=prop_fb, stage_label=f"fold{fold_k}_in{int(m)}_prop",
            sent_tr=_slice_sent(itr), sent_va=_slice_sent(iva),
        )
        if phrase_data is not None:
            res_em["e_phrase"] = (_orient_prop_pred(_phrase_fit(itr, iva).propensity), None)
        if sparse_data is not None:
            res_em["e_sparse_propensity"] = sparse_propensity_fold(sparse_data, A_prop_tr, itr, iva)
        if bf_va_m_ext is not None:
            e_va_in_base[int(m)] = {}
        for nm, (pv, pq) in res_em.items():
            if nm not in e_in_base:
                e_in_base[nm] = np.full(n_tr, np.nan, dtype=np.float64)
            e_in_base[nm][iva] = pv
            if bf_va_m_ext is not None and pq is not None:
                e_va_in_base[int(m)][nm] = pq
        if mil_sl_active and mil_tr_p is not None:
            if "e_mil" not in e_in_base:
                e_in_base["e_mil"] = np.full(n_tr, np.nan, dtype=np.float64)
            e_in_base["e_mil"][iva] = _orient_prop_pred(mil_tr_p["e"][iva])
    if not np.all(writes_e == 1):
        raise RuntimeError(f"[fold {fold_k}] Propensity inner-CV write count violation")
    e_names = sorted(e_in_base)
    if small_n_r9:
        _e_low_dof = [nm for nm in e_names if nm in ("e_block", "e_l1")]
        if _e_low_dof:
            e_names = _e_low_dof
    _assert_complete_fold_dict(e_in_base, e_names, n_tr, stage=f"fold{fold_k}_prop_in")
    E_in_mat = np.column_stack([e_in_base[nm] for nm in e_names])

    eta_mj_by_fold: dict[int, float] = {}
    e_va_ext_by_fold: dict[int, np.ndarray] = {}
    if v33_deep:
        # V3.3/V3.4 exact 0.0 inner-fold outcome & assignment decoupling via pairwise nested sub-split
        e_in = np.full(n_tr, np.nan, dtype=np.float64)
        e_in_raw: np.ndarray = np.full(n_tr, np.nan, dtype=np.float64)
        if len(uniq_in) == 3:
            e_single: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
            for a_f in uniq_in:
                ia = np.where(in_folds == a_f)[0]
                oth = np.where(in_folds != a_f)[0]
                bf_ia_s, bf_oth_s = _get_single_bundles(int(a_f), ia, oth)
                res_s = _fit_propensity_models_set(
                    bf_ia_s, bf_oth_s, None,
                    A_prop_tr[ia], _screen_outcome(ia), None,
                    mode=mode, is_refit=False, seed=seed + 311 + fold_k * 17 + int(a_f),
                    v33_deep=True, enable_d5_lgb=v35_enhanced,
                    use_centered_tensor=use_centered_tensor,
                    use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                    fallbacks=prop_fb, stage_label=f"fold{fold_k}_s{int(a_f)}_prop",
                    sent_tr=_slice_sent(ia), sent_va=_slice_sent(oth),
                )
                if phrase_data is not None:
                    res_s["e_phrase"] = (_orient_prop_pred(_phrase_fit(ia, oth).propensity), None)
                if sparse_data is not None:
                    res_s["e_sparse_propensity"] = sparse_propensity_fold(sparse_data, A_prop_tr, ia, oth)
                es_map = {nm: res_s[nm][0] for nm in res_s}
                if mil_sl_active and int(a_f) in mil_sg_p:
                    es_map["e_mil"] = _orient_prop_pred(mil_sg_p[int(a_f)][1]["e"])
                e_single[int(a_f)] = (oth, {nm: es_map[nm] for nm in e_names})
            for j_f in uniq_in:
                a_f, b_f = [int(u) for u in uniq_in if u != j_f]
                idx_a = np.where(in_folds == a_f)[0]
                idx_b = np.where(in_folds == b_f)[0]
                idx_j = np.where(in_folds == j_f)[0]
                oth_b, map_b = e_single[b_f]
                oth_a, map_a = e_single[a_f]
                pos_a_in_ob = np.searchsorted(oth_b, idx_a)
                pos_b_in_oa = np.searchsorted(oth_a, idx_b)
                E_a_from_b = np.column_stack([map_b[nm][pos_a_in_ob] for nm in e_names])
                E_b_from_a = np.column_stack([map_a[nm][pos_b_in_oa] for nm in e_names])
                E_mj = np.vstack([E_a_from_b, E_b_from_a])
                idx_mj = np.concatenate([idx_a, idx_b])
                A_mj = A_prop_tr[idx_mj]
                f_mj = in_folds[idx_mj]
                w_ej = _fit_simplex_weights(E_mj, A_mj, is_binary=True)
                pi_min_mj = min(float(np.mean(A_mj)), 1.0 - float(np.mean(A_mj)))
                eta_mj = max(0.005, min(0.015, 0.10 * pi_min_mj, 0.5 / math.sqrt(max(float(len(A_mj)), 1.0))))
                if use_arm_calibration and (len(A_mj) < 50 or min(int(np.sum(A_mj < 0.5)), int(np.sum(A_mj >= 0.5))) < 20):
                    eta_mj = max(eta_mj, 0.10)
                eta_mj_by_fold[int(j_f)] = eta_mj
                if crossfit_aux:
                    # A weight learned on b from predictions fitted on a leaks
                    # a's labels back into a. Only j may use the learned stack.
                    cal = sub_calibration[int(j_f)]
                    order = np.argsort(idx_mj)
                    e_mj_raw = np.mean(E_mj[order], axis=1)
                    floor = np.where(cal.folds == a_f, cal.clip[a_f], cal.clip[b_f])
                    e_mj_by_fold[int(j_f)] = (idx_mj[order], np.clip(e_mj_raw, floor, 1.0 - floor))
                    use_pj, paj, pbj, _ = _fit_inner_platt_gate(
                        e_mj_raw, A_mj[order], cal.folds, eta_mj, calibration=cal
                    )
                else:
                    w_ea = _fit_simplex_weights(E_a_from_b, A_prop_tr[idx_a], is_binary=True)
                    w_eb = _fit_simplex_weights(E_b_from_a, A_prop_tr[idx_b], is_binary=True)
                    e_mj_raw = np.concatenate(
                        [
                            np.clip(E_a_from_b @ w_eb, 1e-5, 1.0 - 1e-5),
                            np.clip(E_b_from_a @ w_ea, 1e-5, 1.0 - 1e-5),
                        ]
                    )
                    use_pj, paj, pbj, e_mj_cal = _fit_inner_platt_gate(e_mj_raw, A_mj, f_mj, eta_mj)
                    if v34_hardened:
                        e_mj_by_fold[int(j_f)] = (idx_mj, e_mj_cal)
                e_j_raw = np.clip(E_in_mat[idx_j] @ w_ej, 1e-5, 1.0 - 1e-5)
                e_in_raw[idx_j] = e_j_raw
                if use_pj:
                    e_in[idx_j] = np.clip(expit(np.clip(paj + pbj * logit(e_j_raw), -25.0, 25.0)), eta_mj, 1.0 - eta_mj)
                else:
                    e_in[idx_j] = np.clip(e_j_raw, eta_mj, 1.0 - eta_mj)
                if int(j_f) in e_va_in_base and all(nm in e_va_in_base[int(j_f)] for nm in e_names):
                    ev_j_raw = np.clip(
                        np.column_stack([e_va_in_base[int(j_f)][nm] for nm in e_names]) @ w_ej,
                        1e-5,
                        1.0 - 1e-5,
                    )
                    if use_pj:
                        e_va_ext_by_fold[int(j_f)] = np.clip(
                            expit(np.clip(paj + pbj * logit(ev_j_raw), -25.0, 25.0)), eta_mj, 1.0 - eta_mj
                        )
                    else:
                        e_va_ext_by_fold[int(j_f)] = np.clip(ev_j_raw, eta_mj, 1.0 - eta_mj)
        else:
            for j_f in uniq_in:
                idx_mj = np.where(in_folds != j_f)[0]
                idx_j = np.where(in_folds == j_f)[0]
                A_mj = A_prop_tr[idx_mj]
                pi_min_mj = min(float(np.mean(A_mj)), 1.0 - float(np.mean(A_mj)))
                eta_mj = max(0.005, min(0.015, 0.10 * pi_min_mj, 0.5 / math.sqrt(max(float(len(A_mj)), 1.0))))
                if use_arm_calibration and (len(A_mj) < 50 or min(int(np.sum(A_mj < 0.5)), int(np.sum(A_mj >= 0.5))) < 20):
                    eta_mj = max(eta_mj, 0.10)
                eta_mj_by_fold[int(j_f)] = eta_mj
                n0_mj, n1_mj = int(np.sum(A_mj < 0.5)), int(np.sum(A_mj >= 0.5))
                if min(n0_mj, n1_mj) >= 4 and len(idx_mj) >= 16:
                    # Strictly sub-split-clean base bundle + canonical MIL-aligned 2-fold partition (A8C-4)
                    bf_mj_j = bf_tr_base.slice_rows(idx_mj) if bf_tr_base is not None else _get_mj_bundle(int(j_f), idx_mj)
                    sf = _get_mj_subsplit(int(j_f), idx_mj, seed + 313 + fold_k * 17 + int(j_f))
                    E_sub = {nm: np.full(len(idx_mj), np.nan, dtype=np.float64) for nm in e_names}
                    for s_k in (0, 1):
                        loc_tr = np.where(sf != s_k)[0]
                        loc_va = np.where(sf == s_k)[0]
                        s_tr = idx_mj[loc_tr]
                        bf_st, bf_sv = _subpair(bf_mj_j, loc_tr, loc_va, idx_mj)
                        r_s = _fit_propensity_models_set(
                            bf_st, bf_sv, None,
                            A_prop_tr[s_tr], _screen_outcome(s_tr), None,
                            mode=mode, is_refit=False, seed=seed + 317 + fold_k * 17 + int(j_f) * 3 + s_k,
                            v33_deep=True, enable_d5_lgb=v35_enhanced,
                            use_centered_tensor=use_centered_tensor,
                            use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                            fallbacks=prop_fb, stage_label=f"fold{fold_k}_sub{int(j_f)}_{s_k}_prop",
                            sent_tr=_slice_sent(s_tr), sent_va=_slice_sent(idx_mj[loc_va]),
                        )
                        if phrase_data is not None:
                            pred = _phrase_fit(s_tr, idx_mj[loc_va])
                            r_s["e_phrase"] = (_orient_prop_pred(pred.propensity), None)
                        if sparse_data is not None:
                            r_s["e_sparse_propensity"] = sparse_propensity_fold(sparse_data, A_prop_tr, s_tr, idx_mj[loc_va])
                        for nm in r_s:
                            if nm in E_sub:
                                E_sub[nm][sf == s_k] = r_s[nm][0]
                    if mil_sl_active and int(j_f) in mil_in_p and "e_mil" in E_sub:
                        E_sub["e_mil"][:] = _orient_prop_pred(mil_in_p[int(j_f)][0]["e"])
                    E_mj_mat = np.column_stack([E_sub[nm] for nm in e_names])
                    w_ej = _fit_simplex_weights(E_mj_mat, A_mj, is_binary=True)
                    if v34_hardened and not crossfit_aux:
                        e_mj_oof = np.full(len(idx_mj), np.nan, dtype=np.float64)
                        for s_k in (0, 1):
                            w_es = _fit_simplex_weights(E_mj_mat[sf != s_k], A_mj[sf != s_k], is_binary=True)
                            e_mj_oof[sf == s_k] = np.clip(E_mj_mat[sf == s_k] @ w_es, eta_mj, 1.0 - eta_mj)
                        e_mj_by_fold[int(j_f)] = (idx_mj, e_mj_oof)
                else:
                    w_ej = np.full(len(e_names), 1.0 / len(e_names), dtype=np.float64)
                    if v34_hardened and not crossfit_aux:
                        p_mj = float(np.clip(np.mean(A_mj), eta_mj, 1.0 - eta_mj))
                        e_mj_by_fold[int(j_f)] = (idx_mj, np.full(len(idx_mj), p_mj, dtype=np.float64))
                e_in_raw[idx_j] = np.clip(E_in_mat[idx_j] @ w_ej, 1e-5, 1.0 - 1e-5)
                e_in[idx_j] = np.clip(e_in_raw[idx_j], eta_mj, 1.0 - eta_mj)
                if int(j_f) in e_va_in_base and all(nm in e_va_in_base[int(j_f)] for nm in e_names):
                    ev_j_raw = np.clip(
                        np.column_stack([e_va_in_base[int(j_f)][nm] for nm in e_names]) @ w_ej,
                        1e-5,
                        1.0 - 1e-5,
                    )
                    e_va_ext_by_fold[int(j_f)] = np.clip(ev_j_raw, eta_mj, 1.0 - eta_mj)

        # Full-tr stacker & Platt strictly from tr for va & q
        outer_calibration = None
        if crossfit_aux:
            # Keep the genuine pre-Platt validation predictions above. Slicing
            # the other rows of E_in_mat would train on models that saw m.
            outer_calibration = CalibrationFolds(
                in_folds, {k: p for k, (_, p) in e_mj_by_fold.items()}, eta_mj_by_fold
            )
        else:
            for m in uniq_in:
                itr_m, iva_m = in_folds != m, in_folds == m
                w_em = _fit_simplex_weights(E_in_mat[itr_m], A_prop_tr[itr_m], is_binary=True)
                e_in_raw[iva_m] = np.clip(E_in_mat[iva_m] @ w_em, 1e-5, 1.0 - 1e-5)
        w_e_k = _fit_simplex_weights(E_in_mat, A_prop_tr, is_binary=True)
        use_platt, platt_a, platt_b, _ = _fit_inner_platt_gate(
            e_in_raw, A_prop_tr, in_folds, eta_clip_k, calibration=outer_calibration
        )
    else:
        # Strictly inner-nested propensity stack on tr (each inner fold m weighted from in_folds != m)
        e_in_raw = np.full(n_tr, np.nan, dtype=np.float64)
        for m in uniq_in:
            itr_m, iva_m = in_folds != m, in_folds == m
            w_em = _fit_simplex_weights(E_in_mat[itr_m], A_prop_tr[itr_m], is_binary=True)
            e_in_raw[iva_m] = np.clip(E_in_mat[iva_m] @ w_em, 1e-5, 1.0 - 1e-5)
        w_e_k = _fit_simplex_weights(E_in_mat, A_prop_tr, is_binary=True)
        use_platt, platt_a, platt_b, e_in = _fit_inner_platt_gate(e_in_raw, A_prop_tr, in_folds, eta_clip_k)

    # Refit propensity models once on ALL of tr -> predict ONCE onto va & q
    ref_cv = in_folds if mode == "full" else None
    e_ref = _fit_propensity_models_set(
        bf_tr, bf_va, bf_q, A_prop_tr, _screen_outcome(slice(None)), ref_cv,
        mode=mode, is_refit=True, seed=seed + 353 + fold_k * 17,
        v33_deep=v33_deep, enable_d5_lgb=v35_enhanced,
        use_centered_tensor=use_centered_tensor,
        use_r9_nonlinear_screen=use_r9_nonlinear_screen,
        fallbacks=prop_fb, stage_label=f"fold{fold_k}_refit_prop",
        sent_tr=sent_tr, sent_va=sent_va, sent_q=sent_q,
    )
    phrase_basis: dict[str, Any] = {}
    if phrase_data is not None:
        ph_ref = _phrase_fit(np.arange(n_tr, dtype=np.int64), None)
        e_phrase = _orient_prop_pred(ph_ref.propensity)
        transported = ph_ref.transported
        phrase_basis = {
            "transfer_enabled": phrase_encoder is not None,
            "balance_enabled": bool(use_phrase_balance),
            "fitted": ph_ref.basis is not None,
            "assignment_extra_columns": int(ph_ref.assignment_extra_columns),
            "width": 0 if ph_ref.basis is None else int(ph_ref.basis.shape[1]),
            "transported_validation": 0 if transported is None else int(transported[:n_va].sum()),
            "transported_query": 0 if transported is None else int(transported[n_va:].sum()),
        }
        e_ref["e_phrase"] = (e_phrase[:n_va], e_phrase[n_va:])
    if sparse_data is not None:
        e_ref["e_sparse_propensity"] = sparse_propensity_fold(sparse_data, A_prop_tr, np.arange(n_tr), None)
    if mil_sl_active and mil_va_p is not None and mil_q_p is not None:
        e_ref["e_mil"] = (_orient_prop_pred(mil_va_p["e"]), _orient_prop_pred(mil_q_p["e"]))
    e_va_raw = np.clip(np.column_stack([e_ref[nm][0] for nm in e_names]) @ w_e_k, 1e-5, 1.0 - 1e-5)
    e_q_raw = np.clip(_row_indep_matvec(np.column_stack([e_ref[nm][1] for nm in e_names]), w_e_k), 1e-5, 1.0 - 1e-5)
    if use_platt:
        e_va_unclipped = np.clip(expit(np.clip(platt_a + platt_b * logit(e_va_raw), -25.0, 25.0)), 1e-4, 1.0 - 1e-4)
        e_va = np.clip(e_va_unclipped, eta_clip_k, 1.0 - eta_clip_k)
        e_q = np.clip(expit(np.clip(platt_a + platt_b * logit(e_q_raw), -25.0, 25.0)), eta_clip_k, 1.0 - eta_clip_k)
    else:
        e_va_unclipped = np.clip(e_va_raw, 1e-4, 1.0 - 1e-4)
        e_va = np.clip(e_va_raw, eta_clip_k, 1.0 - eta_clip_k)
        e_q = np.clip(e_q_raw, eta_clip_k, 1.0 - eta_clip_k)

    e_phys_in = e_in
    e_phys_va = e_va
    e_phys_mj_by_fold = e_mj_by_fold
    sub_calibration_phys = sub_calibration
    if flip_prop_phys:
        e_in = 1.0 - e_phys_in
        e_va = 1.0 - e_phys_va
        e_va_unclipped = 1.0 - e_va_unclipped
        e_q = 1.0 - e_q
        e_va_ext_by_fold = {int(kf): 1.0 - arr_j for kf, arr_j in e_va_ext_by_fold.items()}
        e_mj_by_fold = {
            int(kf): (idx_j, 1.0 - np.asarray(arr_j, dtype=np.float64))
            for kf, (idx_j, arr_j) in e_phys_mj_by_fold.items()
        }
        sub_calibration = {int(kf): cal.opposite() for kf, cal in sub_calibration_phys.items()}

    # 2b. Round 3 Target 1B: Arm-specific Calibrated Riesz Representer SuperLearner (A60-2/A60-3):
    #     Direct balancing basis Phi(X) uses strictly (X,A)-only features (MIL blocks dropped,
    #     zero direct Y features). Base propensity anchor e_in/e_va inherits tr-fold-only
    #     Shortreed-Ertefaie cadence scaling (when exclude_cadence=False) and e_mil (when
    #     use_neural_mil=True). Exact 0.0 holdout isolation holds on BOTH outer (Y_va, A_va)
    #     and inner fold m (Y_iva, A_iva) via nested itr-only sub-fits anchored to e_mj_by_fold!
    alpha0_va_k: np.ndarray | None = None
    alpha1_va_k: np.ndarray | None = None
    alpha0_in_k: np.ndarray | None = None
    alpha1_in_k: np.ndarray | None = None
    riesz_w0_k: dict[str, float] = {}
    riesz_w1_k: dict[str, float] = {}
    riesz_ess0_k = 0.0
    riesz_ess1_k = 0.0
    if v35_enhanced and mode == "full":
        bf_xa_tr_r = _drop_mil_blocks_from_bundle(bf_tr_base if bf_tr_base is not None else bf_tr)
        bf_xa_va_r = _drop_mil_blocks_from_bundle(bf_va)
        # The optional wide screen can depend on training outcomes. Restore
        # unscreened manual columns for the direct calibration basis. Only
        # the cross-fitted propensity anchor inherits the supervised screen.
        if wide_inner is not None:
            if full_manual_va is None:
                raise ValueError("Missing complete validation design for direct balance")
            all_manual = np.ones(len(wide_inner.names), dtype=bool)
            bf_xa_tr_r = _with_selected_manual(bf_xa_tr_r, wide_inner.manual, wide_inner.names, all_manual)
            bf_xa_va_r = _with_selected_manual(bf_xa_va_r, full_manual_va, wide_inner.names, all_manual)
        X_tr_xa_r = bf_xa_tr_r.compact_matrix()
        X_va_xa_r = bf_xa_va_r.compact_matrix()
        _riesz_pool_map = {
            "manual": "tab",
            "modality_presence": "tab",
            "longitudinal_ts": "ts",
            "text_numeric": "tnum",
            "text_num_neural": "tnum",
            "encounter": "enc",
            "text_embed_sem": "txt",
            "text_embed_drift": "txt",
            "text_svd": "txt",
        }

        def _riesz_pool_slices_of(bundle: _BlockBundle) -> list[tuple[str, int, int]]:
            return [(_riesz_pool_map.get(b_nm, b_nm), s0, s1) for b_nm, s0, s1 in bundle.compact_block_slices()]

        riesz_pools_outer = _riesz_pool_slices_of(bf_xa_tr_r)

        def _riesz_pool_split(rows: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, int]]]:
            x = bf_xa_tr_r.slice_rows(rows)
            y = bf_xa_tr_r.slice_rows(hold)
            if encounter_inner is not None:
                a, b = encounter_inner.pair(rows, hold)
                x, y = _with_encounters(x, a), _with_encounters(y, b)
            if mod_presence_inner is not None:
                am, bm = mod_presence_inner.pair(rows, hold)
                x, y = _with_modality_presence(x, am), _with_modality_presence(y, bm)
            return x.compact_matrix(), y.compact_matrix(), _riesz_pool_slices_of(x)

        has_nested_riesz_views = (encounter_inner is not None) or (mod_presence_inner is not None)

        def _ck_fn_r(mat_c: np.ndarray) -> list[tuple[float, ...]]:
            return _canonical_col_keys(mat_c, sign_canonicalize=True)

        e_mj_arm1 = e_mj_by_fold if e_mj_by_fold else None
        e_mj_arm0 = (
            e_phys_mj_by_fold
            if (flip_prop_phys and e_phys_mj_by_fold)
            else (
                {int(kf): (idx_j, 1.0 - np.asarray(arr_j, dtype=np.float64)) for kf, (idx_j, arr_j) in e_mj_by_fold.items()}
                if e_mj_by_fold
                else None
            )
        )
        sub_cal_arm1 = sub_calibration or None
        sub_cal_arm0 = (
            (sub_calibration_phys or None)
            if flip_prop_phys
            else ({k: cal.opposite() for k, cal in sub_calibration.items()} or None)
        )
        e_arm0_in = e_phys_in if flip_prop_phys else (1.0 - e_in)
        e_arm0_va = e_phys_va if flip_prop_phys else (1.0 - e_va)
        phys_kw = (
            {
                "t_phys_tr": A_prop_tr,
                "e_phys_tr_in": e_phys_in,
                "e_phys_mj_by_fold": e_phys_mj_by_fold or None,
                "sub_calibration_phys": sub_calibration_phys or None,
            }
            if use_cross_modal_riesz
            else {}
        )
        alpha1_va_k, alpha1_in_k, riesz_w1_k, riesz_ess1_k = fit_calibrated_riesz_sl_arm(
            X_tr_xa_r,
            X_va_xa_r,
            e_in,
            e_va,
            A_tr,
            in_folds,
            eta_clip=eta_clip_k,
            solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            canonical_keys_fn=_ck_fn_r,
            pool_slices=riesz_pools_outer if use_cross_modal_riesz else None,
            pool_pair=(_riesz_pool_split if (has_nested_riesz_views and use_cross_modal_riesz) else None),
            feature_pair=(
                (lambda r, h: _riesz_pool_split(r, h)[:2])
                if (has_nested_riesz_views and not use_cross_modal_riesz)
                else None
            ),
            sent_tr=sent_tr,
            sent_va=sent_va,
            e_arm_mj_by_fold=e_mj_arm1,
            eta_clip_by_fold=eta_mj_by_fold or None,
            sub_calibration=sub_cal_arm1,
            include_cross_modal_interactions=use_cross_modal_riesz,
            **phys_kw,
        )
        alpha0_va_k, alpha0_in_k, riesz_w0_k, riesz_ess0_k = fit_calibrated_riesz_sl_arm(
            X_tr_xa_r,
            X_va_xa_r,
            e_arm0_in,
            e_arm0_va,
            1.0 - A_tr,
            in_folds,
            eta_clip=eta_clip_k,
            solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            canonical_keys_fn=_ck_fn_r,
            pool_slices=riesz_pools_outer if use_cross_modal_riesz else None,
            pool_pair=(_riesz_pool_split if (has_nested_riesz_views and use_cross_modal_riesz) else None),
            feature_pair=(
                (lambda r, h: _riesz_pool_split(r, h)[:2])
                if (has_nested_riesz_views and not use_cross_modal_riesz)
                else None
            ),
            sent_tr=sent_tr,
            sent_va=sent_va,
            e_arm_mj_by_fold=e_mj_arm0,
            eta_clip_by_fold=eta_mj_by_fold or None,
            sub_calibration=sub_cal_arm0,
            include_cross_modal_interactions=use_cross_modal_riesz,
            **phys_kw,
        )

    # 3. Arm Outcomes (Binary / Continuous / Unclipped RMST): strictly inner M-fold CV -> refit on tr
    rmst_models_k: tuple[Any, Any] | None = None
    mu_mj_by_fold: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if is_rmst:
        assert t_tr_norm is not None and ev_tr is not None
        mu0_in = np.full(n_tr, np.nan, dtype=np.float64)
        mu1_in = np.full(n_tr, np.nan, dtype=np.float64)
        Y_in_eff = np.full(n_tr, np.nan, dtype=np.float64)
        if v33_deep:
            # V3.3/V3.4 exact-event-time non-PH Breslow-cloglog + Poisson-offset RMST with
            # strictly I_j-free grids & fits + swap-symmetric pooled censoring candidate!
            rmst_max_t = 100_000 if v34_hardened else 256
            for m in uniq_in:
                itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
                bf_itr_m, bf_iva = _get_inner_bundles(int(m), itr, iva)
                s0_i, s1_i = _fit_rmst_arm_pair_v34(
                    bf_itr_m, A_tr[itr], t_tr_norm[itr], ev_tr[itr], None,
                    max_times=rmst_max_t, seed=seed + 401 + fold_k * 19 + int(m),
                    v34_exact_rmst=v34_hardened, use_pooled_ce=v34_hardened,
                    v35_enhanced=v35_enhanced,
                    use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                )
                mu0_in[iva] = s0_i.predict_mu_and_pseudo(bf_iva)[0]
                mu1_in[iva] = s1_i.predict_mu_and_pseudo(bf_iva)[0]
                for arm_v, sm in ((0, s0_i), (1, s1_i)):
                    vm = (A_tr[iva] < 0.5) if arm_v == 0 else (A_tr[iva] >= 0.5)
                    if np.any(vm):
                        vi = iva[vm]
                        _, yrr_i, _ = sm.predict_mu_and_pseudo(
                            bf_iva.slice_rows(np.where(vm)[0]), t_tr_norm[vi], ev_tr[vi]
                        )
                        assert yrr_i is not None
                        Y_in_eff[vi] = yrr_i
            if not (np.all(np.isfinite(mu0_in)) and np.all(np.isfinite(mu1_in)) and np.all(np.isfinite(Y_in_eff))):
                raise RuntimeError(f"[fold {fold_k}] Incomplete inner exact-time RMST predictions")
            if v34_hardened:
                # Strictly I_j-free RMST nuisances & pseudo-outcomes on tr \ I_j for Stage 5 CATE experts!
                def _auxiliary_rmst_pair(
                    bf_source: _BlockBundle, src: np.ndarray, run_seed: int,
                ) -> tuple[_ExactTimeRMSTArmModel, _ExactTimeRMSTArmModel]:
                    assert t_tr_norm is not None and ev_tr is not None
                    if crossfit_aux and np.ptp(A_tr[src]) == 0:
                        # No arm contrast is estimable within this tiny source.
                        # Share its event and censor models across the arms.
                        fallbacks.append({
                            "stage": f"fold{fold_k}_aux_rmst", "candidate": "rmst",
                            "reason": "single_arm_source", "n_source": int(len(src)),
                        })
                        pooled = _ExactTimeRMSTArmModel(
                            max_times=rmst_max_t, seed=run_seed, v34_exact_rmst=True, v35_enhanced=v35_enhanced
                        ).fit(bf_source, t_tr_norm[src], ev_tr[src], np.arange(len(src)) % 2)
                        return pooled, pooled
                    return _fit_rmst_arm_pair_v34(
                        bf_source, A_tr[src], t_tr_norm[src], ev_tr[src], None,
                        max_times=rmst_max_t, seed=run_seed, v34_exact_rmst=True, use_pooled_ce=True,
                        v35_enhanced=v35_enhanced,
                        use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                    )

                if len(uniq_in) == 3:
                    rmst_single: dict[int, tuple[Any, Any, np.ndarray, _BlockBundle]] = {}
                    for a_f in uniq_in:
                        ia = np.where(in_folds == a_f)[0]
                        oth = np.where(in_folds != a_f)[0]
                        bf_ia_s, bf_oth_s = _get_single_bundles(int(a_f), ia, oth)
                        sm0, sm1 = _auxiliary_rmst_pair(bf_ia_s, ia, seed + 409 + fold_k * 19 + int(a_f))
                        rmst_single[int(a_f)] = (sm0, sm1, oth, bf_oth_s)
                    for j_f in uniq_in:
                        a_f, b_f = [int(u) for u in uniq_in if u != j_f]
                        idx_a = np.where(in_folds == a_f)[0]
                        idx_b = np.where(in_folds == b_f)[0]
                        idx_mj = np.concatenate([idx_a, idx_b])
                        mu0_parts: list[np.ndarray] = []
                        mu1_parts: list[np.ndarray] = []
                        ye_parts: list[np.ndarray] = []
                        for eval_idx, src_f in ((idx_a, b_f), (idx_b, a_f)):
                            sm0, sm1, oth_src, bf_oth_src = rmst_single[src_f]
                            pos_ev = np.searchsorted(oth_src, eval_idx)
                            bf_ev = bf_oth_src.slice_rows(pos_ev)
                            mu0_parts.append(sm0.predict_mu_and_pseudo(bf_ev)[0])
                            mu1_parts.append(sm1.predict_mu_and_pseudo(bf_ev)[0])
                            ye_p = np.full(len(eval_idx), np.nan, dtype=np.float64)
                            for arm_v, sm in ((0, sm0), (1, sm1)):
                                vm = (A_tr[eval_idx] < 0.5) if arm_v == 0 else (A_tr[eval_idx] >= 0.5)
                                if np.any(vm):
                                    vi = eval_idx[vm]
                                    _, yrr_p, _ = sm.predict_mu_and_pseudo(
                                        bf_ev.slice_rows(np.where(vm)[0]), t_tr_norm[vi], ev_tr[vi]
                                    )
                                    assert yrr_p is not None
                                    ye_p[vm] = yrr_p
                            ye_parts.append(ye_p)
                        mu_mj_by_fold[int(j_f)] = (
                            idx_mj,
                            np.concatenate(mu0_parts),
                            np.concatenate(mu1_parts),
                            np.concatenate(ye_parts),
                        )
                else:
                    for j_f in uniq_in:
                        idx_mj = np.where(in_folds != j_f)[0]
                        bf_mj_j = bf_tr_base.slice_rows(idx_mj) if bf_tr_base is not None else _get_mj_bundle(int(j_f), idx_mj)
                        sf = sub_calibration[int(j_f)].folds if crossfit_aux else _get_mj_subsplit(
                            int(j_f), idx_mj, seed + 419 + fold_k * 19 + int(j_f)
                        )
                        mu0_mj = np.full(len(idx_mj), np.nan, dtype=np.float64)
                        mu1_mj = np.full(len(idx_mj), np.nan, dtype=np.float64)
                        ye_mj = np.full(len(idx_mj), np.nan, dtype=np.float64)
                        for s_k in (0, 1):
                            loc_tr = np.where(sf != s_k)[0]
                            loc_va = np.where(sf == s_k)[0]
                            s_tr = idx_mj[loc_tr]
                            s_va = idx_mj[loc_va]
                            bf_st, bf_sv = _subpair(bf_mj_j, loc_tr, loc_va, idx_mj)
                            sm0, sm1 = _auxiliary_rmst_pair(
                                bf_st, s_tr, seed + 421 + fold_k * 19 + int(j_f) * 3 + s_k
                            )
                            mu0_mj[loc_va] = sm0.predict_mu_and_pseudo(bf_sv)[0]
                            mu1_mj[loc_va] = sm1.predict_mu_and_pseudo(bf_sv)[0]
                            for arm_v, sm in ((0, sm0), (1, sm1)):
                                vm = (A_tr[s_va] < 0.5) if arm_v == 0 else (A_tr[s_va] >= 0.5)
                                if np.any(vm):
                                    vi = s_va[vm]
                                    _, yrr_p, _ = sm.predict_mu_and_pseudo(
                                        bf_sv.slice_rows(np.where(vm)[0]), t_tr_norm[vi], ev_tr[vi]
                                    )
                                    assert yrr_p is not None
                                    ye_mj[loc_va[vm]] = yrr_p
                        mu_mj_by_fold[int(j_f)] = (idx_mj, mu0_mj, mu1_mj, ye_mj)
            s0_k, s1_k = _fit_rmst_arm_pair_v34(
                bf_tr, A_tr, t_tr_norm, ev_tr, in_folds,
                max_times=rmst_max_t, seed=seed + 433 + fold_k * 19,
                v34_exact_rmst=v34_hardened, use_pooled_ce=v34_hardened,
                v35_enhanced=v35_enhanced,
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
            )
        else:
            edges_k, bin_locs_k = _build_fold_rmst_grid_and_locs(
                t_tr_norm, ev_tr, max_bins=rmst_n_bins, exact_unrounded_edges=exact_unrounded_rmst_edges
            )
            for m in uniq_in:
                itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
                loc_itr0 = np.where(A_tr[itr] < 0.5)[0]
                loc_itr1 = np.where(A_tr[itr] >= 0.5)[0]
                itr0, itr1 = itr[loc_itr0], itr[loc_itr1]
                bf_itr_m, bf_iva = _get_inner_bundles(int(m), itr, iva)
                # Fit inner RMST arm models strictly on itr0 / itr1
                s0_i = _RMSTArmModel(edges_k, bin_locs_k, use_lgb=(mode == "full"), seed=seed + 401 + fold_k * 19 + int(m))
                s1_i = _RMSTArmModel(edges_k, bin_locs_k, use_lgb=(mode == "full"), seed=seed + 401 + fold_k * 19 + int(m))
                loc0_i = np.arange(len(itr0), dtype=np.int64) % 2
                loc1_i = np.arange(len(itr1), dtype=np.int64) % 2
                s0_i.fit(bf_itr_m.slice_rows(loc_itr0), t_tr_norm[itr0], ev_tr[itr0], loc0_i)
                s1_i.fit(bf_itr_m.slice_rows(loc_itr1), t_tr_norm[itr1], ev_tr[itr1], loc1_i)
                mu0_in[iva] = s0_i.predict_mu_and_pseudo(bf_iva)[0]
                mu1_in[iva] = s1_i.predict_mu_and_pseudo(bf_iva)[0]
                for arm_v, sm in ((0, s0_i), (1, s1_i)):
                    vm = (A_tr[iva] < 0.5) if arm_v == 0 else (A_tr[iva] >= 0.5)
                    if np.any(vm):
                        vi = iva[vm]
                        _, yrr_i, _ = sm.predict_mu_and_pseudo(bf_iva.slice_rows(np.where(vm)[0]), t_tr_norm[vi], ev_tr[vi])
                        assert yrr_i is not None
                        Y_in_eff[vi] = yrr_i  # UNCLIPPED!
            if not (np.all(np.isfinite(mu0_in)) and np.all(np.isfinite(mu1_in)) and np.all(np.isfinite(Y_in_eff))):
                raise RuntimeError(f"[fold {fold_k}] Incomplete inner RMST predictions")

            # Refit arm 0 and arm 1 RMST models on ALL of tr
            i0_all, i1_all = np.where(A_tr < 0.5)[0], np.where(A_tr >= 0.5)[0]
            s0_k = _RMSTArmModel(edges_k, bin_locs_k, use_lgb=(mode == "full"), seed=seed + 433 + fold_k * 19).fit(
                bf_tr.slice_rows(i0_all), t_tr_norm[i0_all], ev_tr[i0_all], in_folds[i0_all]
            )
            s1_k = _RMSTArmModel(edges_k, bin_locs_k, use_lgb=(mode == "full"), seed=seed + 433 + fold_k * 19).fit(
                bf_tr.slice_rows(i1_all), t_tr_norm[i1_all], ev_tr[i1_all], in_folds[i1_all]
            )
        mu0_va_s = s0_k.predict_mu_and_pseudo(bf_va)[0]
        mu1_va_s = s1_k.predict_mu_and_pseudo(bf_va)[0]
        mu0_q_s = s0_k.predict_mu_and_pseudo(bf_q)[0]
        mu1_q_s = s1_k.predict_mu_and_pseudo(bf_q)[0]
        rmst_models_k = (s0_k, s1_k)
    else:
        Y_in_eff = Y_tr_s

        def _fit_arm_pair_v33(
            sub_idx: np.ndarray,
            bf_eval: _BlockBundle,
            bf_q_eval: _BlockBundle | None,
            *,
            cv_override: np.ndarray | None,
            is_ref: bool,
            run_seed: int,
            lbl: str,
            phrase_eval_idx: np.ndarray | None,
            bf_sub: _BlockBundle | None = None,
            sent_eval: SentenceSetSplit | None = None,
            sent_q_eval: SentenceSetSplit | None = None,
        ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray | None]], dict[str, tuple[np.ndarray, np.ndarray | None]]]:
            if is_bin:
                loc_s, sc_s = 0.0, 1.0
                y_sub = Y_tr_s[sub_idx]
            else:
                loc_s, sc_s = _robust_continuous_scale(Y_tr_s[sub_idx], relative=v35_enhanced)
                y_sub = (Y_tr_s[sub_idx] - loc_s) / sc_s
            a_sub = A_tr[sub_idx]
            i0_loc = np.where(a_sub < 0.5)[0]
            i1_loc = np.where(a_sub >= 0.5)[0]
            bf_src_all = bf_sub if bf_sub is not None else bf_tr.slice_rows(sub_idx)
            bf_src_0 = bf_src_all.slice_rows(i0_loc)
            bf_src_1 = bf_src_all.slice_rows(i1_loc)
            cv0 = cv_override[i0_loc] if cv_override is not None else None
            cv1 = cv_override[i1_loc] if cv_override is not None else None
            sent_sub_all = _slice_sent(sub_idx)
            sent_sub_0 = _slice_sent(sub_idx[i0_loc])
            sent_sub_1 = _slice_sent(sub_idx[i1_loc])
            r0 = _fit_arm_outcome_models_set(
                bf_src_0, bf_eval, bf_q_eval, y_sub[i0_loc], cv0,
                is_binary=is_bin, mode=mode, is_refit=is_ref, seed=run_seed,
                fallbacks=fallbacks, stage_label=f"{lbl}_arm0", v33_deep=True,
                enable_d5_lgb=v35_enhanced,
                sent_a=sent_sub_0, sent_va=sent_eval, sent_q=sent_q_eval,
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                use_r9_anti_sym=bool(use_r9_nonlinear_screen or use_arm_calibration or use_cross_modal_riesz),
            ) if len(i0_loc) or not crossfit_aux else {}
            r1 = _fit_arm_outcome_models_set(
                bf_src_1, bf_eval, bf_q_eval, y_sub[i1_loc], cv1,
                is_binary=is_bin, mode=mode, is_refit=is_ref, seed=run_seed,
                fallbacks=fallbacks, stage_label=f"{lbl}_arm1", v33_deep=True,
                enable_d5_lgb=v35_enhanced,
                sent_a=sent_sub_1, sent_va=sent_eval, sent_q=sent_q_eval,
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                use_r9_anti_sym=bool(use_r9_nonlinear_screen or use_arm_calibration or use_cross_modal_riesz),
            ) if len(i1_loc) or not crossfit_aux else {}
            if crossfit_aux and (not len(i0_loc) or not len(i1_loc)):
                # A fixed partition can lose one arm in a training source.
                # Preserve column coverage with the source-only intercept.
                observed, missing = (r0, r1) if len(i0_loc) else (r1, r0)
                value = float(np.mean(y_sub))
                if is_bin:
                    value = float(np.clip(value, 1e-4, 1.0 - 1e-4))
                for key in observed:
                    missing[key] = (
                        np.full(bf_eval.n_rows, value),
                        np.full(bf_q_eval.n_rows, value) if bf_q_eval is not None else None,
                    )
                fallbacks.append({
                    "stage": lbl, "candidate": "all_arm_models", "reason": "single_arm_source",
                    "n_source": int(len(sub_idx)),
                })
            if v35_enhanced and mode == "full":
                rp0, rp1 = _fit_pooled_s_outcome_candidates(
                    bf_src_all, bf_eval, bf_q_eval, a_sub, y_sub, cv_override,
                    is_binary=is_bin, is_refit=is_ref, seed=run_seed,
                    sent_sub=sent_sub_all, sent_va=sent_eval, sent_q=sent_q_eval,
                    use_centered_tensor=use_centered_tensor,
                    use_mkl_signed_interactions=use_mkl_signed_interactions,
                    use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                )
                r0.update(rp0)
                r1.update(rp1)
            if not is_bin:
                r0 = {nm: (pv * sc_s + loc_s, (pq * sc_s + loc_s) if pq is not None else None) for nm, (pv, pq) in r0.items()}
                r1 = {nm: (pv * sc_s + loc_s, (pq * sc_s + loc_s) if pq is not None else None) for nm, (pv, pq) in r1.items()}
            if phrase_data is not None:
                # The candidate fits its own continuous scale on the subset and
                # returns predictions in the original outcome units.
                ph = _phrase_fit(sub_idx, phrase_eval_idx)
                assert ph.mu0 is not None and ph.mu1 is not None
                if is_ref:
                    r0["m_phrase"] = (ph.mu0[:n_va], ph.mu0[n_va:])
                    r1["m_phrase"] = (ph.mu1[:n_va], ph.mu1[n_va:])
                else:
                    r0["m_phrase"] = (ph.mu0, None)
                    r1["m_phrase"] = (ph.mu1, None)
            return r0, r1

        m0_in_base: dict[str, np.ndarray] = {}
        m1_in_base: dict[str, np.ndarray] = {}
        m0_va_in_base: dict[int, dict[str, np.ndarray]] = {}
        m1_va_in_base: dict[int, dict[str, np.ndarray]] = {}
        mu0_va_ext_by_fold: dict[int, np.ndarray] = {}
        mu1_va_ext_by_fold: dict[int, np.ndarray] = {}
        writes_m = np.zeros(n_tr, dtype=np.int64)
        for m in uniq_in:
            itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
            writes_m[iva] += 1
            bf_itr_m, bf_iva = _get_inner_bundles(int(m), itr, iva)
            bf_va_m_ext, _ = _get_inner_va_bundle(int(m), itr)
            if v33_deep:
                cv_itr = in_folds[itr] if (mode == "full" and len(uniq_in) >= 3) else None
                r0_m, r1_m = _fit_arm_pair_v33(
                    itr, bf_iva, bf_va_m_ext, cv_override=cv_itr, is_ref=False,
                    run_seed=seed + 401 + fold_k * 19 + int(m), lbl=f"fold{fold_k}_in{int(m)}",
                    bf_sub=bf_itr_m, sent_eval=_slice_sent(iva), phrase_eval_idx=iva,
                )
            else:
                loc_itr0 = np.where(A_tr[itr] < 0.5)[0]
                loc_itr1 = np.where(A_tr[itr] >= 0.5)[0]
                itr0, itr1 = itr[loc_itr0], itr[loc_itr1]
                cv0 = in_folds[itr0] if (mode == "full" and len(uniq_in) >= 3) else None
                cv1 = in_folds[itr1] if (mode == "full" and len(uniq_in) >= 3) else None
                r0_m = _fit_arm_outcome_models_set(
                    bf_itr_m.slice_rows(loc_itr0), bf_iva, bf_va_m_ext, Y_tr_s[itr0], cv0,
                    is_binary=is_bin, mode=mode, is_refit=False, seed=seed + 401 + fold_k * 19 + int(m),
                    fallbacks=fallbacks, stage_label=f"fold{fold_k}_in{int(m)}_arm0",
                    use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                )
                r1_m = _fit_arm_outcome_models_set(
                    bf_itr_m.slice_rows(loc_itr1), bf_iva, bf_va_m_ext, Y_tr_s[itr1], cv1,
                    is_binary=is_bin, mode=mode, is_refit=False, seed=seed + 401 + fold_k * 19 + int(m),
                    fallbacks=fallbacks, stage_label=f"fold{fold_k}_in{int(m)}_arm1",
                    use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                )
            if bf_va_m_ext is not None:
                m0_va_in_base[int(m)] = {}
                m1_va_in_base[int(m)] = {}
            for nm, (pv, pq) in r0_m.items():
                if nm not in m0_in_base:
                    m0_in_base[nm] = np.full(n_tr, np.nan, dtype=np.float64)
                m0_in_base[nm][iva] = pv
                if bf_va_m_ext is not None and pq is not None:
                    m0_va_in_base[int(m)][nm] = pq
            for nm, (pv, pq) in r1_m.items():
                if nm not in m1_in_base:
                    m1_in_base[nm] = np.full(n_tr, np.nan, dtype=np.float64)
                m1_in_base[nm][iva] = pv
                if bf_va_m_ext is not None and pq is not None:
                    m1_va_in_base[int(m)][nm] = pq
            if mil_sl_active and mil_tr_p is not None:
                if "m_mil" not in m0_in_base:
                    m0_in_base["m_mil"] = np.full(n_tr, np.nan, dtype=np.float64)
                    m1_in_base["m_mil"] = np.full(n_tr, np.nan, dtype=np.float64)
                m0_in_base["m_mil"][iva] = mil_tr_p["mu0"][iva]
                m1_in_base["m_mil"][iva] = mil_tr_p["mu1"][iva]

        if not np.all(writes_m == 1):
            raise RuntimeError(f"[fold {fold_k}] Outcome inner-CV write count violation")
        m_names = sorted(set(m0_in_base) & set(m1_in_base))
        if small_n_r9:
            _m_low_dof = [nm for nm in m_names if nm in ("m_block", "m_block_pool", "m_l1", "m_sparse", "m_lasso")]
            if _m_low_dof:
                m_names = _m_low_dof
        _assert_complete_fold_dict(m0_in_base, m_names, n_tr, stage=f"fold{fold_k}_arm0_in")
        _assert_complete_fold_dict(m1_in_base, m_names, n_tr, stage=f"fold{fold_k}_arm1_in")
        M0_in = np.column_stack([m0_in_base[nm] for nm in m_names])
        M1_in = np.column_stack([m1_in_base[nm] for nm in m_names])

        use_logit_bin_stack = bool(is_bin and use_arm_calibration)

        def _combine_arm_stack(
            M_mat: np.ndarray, w_vec: np.ndarray, *, use_logit: bool = False, row_indep: bool = False
        ) -> np.ndarray:
            if use_logit:
                L_mat = logit(np.clip(np.asarray(M_mat, dtype=np.float64), 1e-4, 1.0 - 1e-4))
                eta_c = _row_indep_matvec(L_mat, w_vec) if row_indep else (L_mat @ w_vec)
                return np.clip(expit(np.clip(eta_c, -25.0, 25.0)), 1e-5, 1.0 - 1e-5)
            return _row_indep_matvec(M_mat, w_vec) if row_indep else (M_mat @ w_vec)

        def _fit_arm_w_one(
            M_sub: np.ndarray,
            y_sub: np.ndarray,
            sw_sub: np.ndarray | None,
            *,
            force_pool: bool | None = None,
        ) -> tuple[np.ndarray, bool]:
            if use_logit_bin_stack:
                k_m = M_sub.shape[1]
                if k_m <= 1 or len(y_sub) < 8 or float(np.std(y_sub)) < 1e-12:
                    return np.full(k_m, 1.0 / max(k_m, 1), dtype=np.float64), False
                if force_pool is True:
                    return _solve_simplex_logit_logloss(M_sub, y_sub, sample_weight=sw_sub), True
                if force_pool is False:
                    return _fit_simplex_weights(M_sub, y_sub, is_binary=True, sample_weight=sw_sub), False
                # Compete linear probability pooling vs Ranjan-Gneiting log-odds pooling strictly
                # on out-of-fold weighted Bernoulli NLL + L2 (exact same K-simplex DOF, exact
                # A <-> 1-A & Y <-> 1-Y equivariance, picks prob-pool on over-confident bases and
                # logit-pool on under-confident bases).
                w_p = _fit_simplex_weights(M_sub, y_sub, is_binary=True, sample_weight=sw_sub)
                w_l = _solve_simplex_logit_logloss(M_sub, y_sub, sample_weight=sw_sub)
                y_f = np.asarray(y_sub, dtype=np.float64)
                if sw_sub is None:
                    wn = np.full(len(y_f), 1.0 / float(max(len(y_f), 1)), dtype=np.float64)
                else:
                    wp_s = np.maximum(np.asarray(sw_sub, dtype=np.float64), 1e-12)
                    wn = wp_s / max(float(np.sum(wp_s)), 1e-12)
                p_p = np.clip(np.clip(M_sub, _EPS, 1.0 - _EPS) @ w_p, _EPS, 1.0 - _EPS)
                l_p = float(np.dot(wn, -(y_f * np.log(p_p) + (1.0 - y_f) * np.log1p(-p_p)))) + 5e-5 * float(np.dot(w_p, w_p))
                eta_l = np.clip(logit(np.clip(M_sub, 1e-4, 1.0 - 1e-4)) @ w_l, -25.0, 25.0)
                l_l = float(np.dot(wn, np.logaddexp(0.0, eta_l) - y_f * eta_l)) + 5e-5 * float(np.dot(w_l, w_l))
                if math.isfinite(l_l) and l_l < l_p - 1e-9:
                    return w_l, True
                return w_p, False
            return _fit_simplex_weights(M_sub, y_sub, is_binary=is_bin, sample_weight=sw_sub), False

        def _arm_weights_from_mats(
            M0_sub: np.ndarray,
            M1_sub: np.ndarray,
            A_sub: np.ndarray,
            Y_sub: np.ndarray,
            w0_obs: np.ndarray | None = None,
            w1_obs: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
            if is_bin:
                M0_sc, M1_sc, Y_sc = M0_sub, M1_sub, Y_sub
            else:
                loc_w, sc_w = _robust_continuous_scale(Y_sub, relative=v35_enhanced)
                M0_sc = (M0_sub - loc_w) / sc_w
                M1_sc = (M1_sub - loc_w) / sc_w
                Y_sc = (Y_sub - loc_w) / sc_w
            m0_s = A_sub < 0.5
            m1_s = A_sub >= 0.5
            sw0 = w0_obs[m0_s] if w0_obs is not None else None
            sw1 = w1_obs[m1_s] if w1_obs is not None else None
            w0, u0 = _fit_arm_w_one(M0_sc[m0_s], Y_sc[m0_s], sw0)
            w1, u1 = _fit_arm_w_one(M1_sc[m1_s], Y_sc[m1_s], sw1)
            n0_s, n1_s = float(np.sum(m0_s)), float(np.sum(m1_s))
            if min(n0_s, n1_s) < 120.0 and len(A_sub) >= 16:
                M_fact = np.where((A_sub >= 0.5)[:, None], M1_sc, M0_sc)
                sw_pool = (
                    np.where(m1_s, w1_obs, w0_obs)
                    if (w0_obs is not None and w1_obs is not None)
                    else None
                )
                w_pool_0, _ = _fit_arm_w_one(M_fact, Y_sc, sw_pool, force_pool=u0)
                w_pool_1 = w_pool_0 if u1 == u0 else _fit_arm_w_one(M_fact, Y_sc, sw_pool, force_pool=u1)[0]
                w0 = (n0_s * w0 + 30.0 * w_pool_0) / (n0_s + 30.0)
                w1 = (n1_s * w1 + 30.0 * w_pool_1) / (n1_s + 30.0)
            return w0, w1, u0, u1

        def _mj_ipw_weights_for_fold(j_f_id: int, idx_mj_target: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
            if not (v35_enhanced and v34_hardened and int(j_f_id) in e_mj_by_fold):
                return None, None
            idx_e_j, e_mj_j = e_mj_by_fold[int(j_f_id)]
            if len(idx_e_j) != len(idx_mj_target):
                return None, None
            if np.array_equal(idx_e_j, idx_mj_target):
                e_al = e_mj_j
            else:
                e_map_j = {int(ii): float(ee) for ii, ee in zip(idx_e_j, e_mj_j, strict=True)}
                e_al = np.array([e_map_j[int(ii)] for ii in idx_mj_target], dtype=np.float64)
            w0_j_obs = np.clip(1.0 / np.clip(1.0 - e_al, 0.10, 1.0), 1.0, 10.0)
            w1_j_obs = np.clip(1.0 / np.clip(e_al, 0.10, 1.0), 1.0, 10.0)
            return w0_j_obs, w1_j_obs

        if v33_deep:
            # V3.3 exact 0.0 inner-fold outcome decoupling via 3-fold pairwise nested sub-split
            mu0_in = np.full(n_tr, np.nan, dtype=np.float64)
            mu1_in = np.full(n_tr, np.nan, dtype=np.float64)
            if len(uniq_in) == 3:
                m_single: dict[int, tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
                for a_f in uniq_in:
                    ia = np.where(in_folds == a_f)[0]
                    oth = np.where(in_folds != a_f)[0]
                    bf_ia_s, bf_oth_s = _get_single_bundles(int(a_f), ia, oth)
                    r0_s, r1_s = _fit_arm_pair_v33(
                        ia, bf_oth_s, None, cv_override=None, is_ref=False,
                        run_seed=seed + 409 + fold_k * 19 + int(a_f), lbl=f"fold{fold_k}_s{int(a_f)}",
                        bf_sub=bf_ia_s, sent_eval=_slice_sent(oth), phrase_eval_idx=oth,
                    )
                    m0_s_map = {nm: r0_s[nm][0] for nm in r0_s}
                    m1_s_map = {nm: r1_s[nm][0] for nm in r1_s}
                    if mil_sl_active and int(a_f) in mil_sg_p:
                        m0_s_map["m_mil"] = mil_sg_p[int(a_f)][1]["mu0"]
                        m1_s_map["m_mil"] = mil_sg_p[int(a_f)][1]["mu1"]
                    m_single[int(a_f)] = (
                        oth,
                        {nm: m0_s_map[nm] for nm in m_names},
                        {nm: m1_s_map[nm] for nm in m_names},
                    )
                for j_f in uniq_in:
                    a_f, b_f = [int(u) for u in uniq_in if u != j_f]
                    idx_a = np.where(in_folds == a_f)[0]
                    idx_b = np.where(in_folds == b_f)[0]
                    idx_j = np.where(in_folds == j_f)[0]
                    oth_b, m0_b, m1_b = m_single[b_f]
                    oth_a, m0_a, m1_a = m_single[a_f]
                    pa = np.searchsorted(oth_b, idx_a)
                    pb = np.searchsorted(oth_a, idx_b)
                    M0_a_from_b = np.column_stack([m0_b[nm][pa] for nm in m_names])
                    M0_b_from_a = np.column_stack([m0_a[nm][pb] for nm in m_names])
                    M1_a_from_b = np.column_stack([m1_b[nm][pa] for nm in m_names])
                    M1_b_from_a = np.column_stack([m1_a[nm][pb] for nm in m_names])
                    M0_mj = np.vstack([M0_a_from_b, M0_b_from_a])
                    M1_mj = np.vstack([M1_a_from_b, M1_b_from_a])
                    idx_mj = np.concatenate([idx_a, idx_b])
                    w0_mj_obs, w1_mj_obs = _mj_ipw_weights_for_fold(int(j_f), idx_mj)
                    w0_j, w1_j, u0_j, u1_j = _arm_weights_from_mats(
                        M0_mj, M1_mj, A_tr[idx_mj], Y_tr_s[idx_mj], w0_obs=w0_mj_obs, w1_obs=w1_mj_obs
                    )
                    mu0_in[idx_j] = _combine_arm_stack(M0_in[idx_j], w0_j, use_logit=u0_j)
                    mu1_in[idx_j] = _combine_arm_stack(M1_in[idx_j], w1_j, use_logit=u1_j)
                    if (
                        int(j_f) in m0_va_in_base
                        and int(j_f) in m1_va_in_base
                        and all(nm in m0_va_in_base[int(j_f)] and nm in m1_va_in_base[int(j_f)] for nm in m_names)
                    ):
                        M0_va_j = np.column_stack([m0_va_in_base[int(j_f)][nm] for nm in m_names])
                        M1_va_j = np.column_stack([m1_va_in_base[int(j_f)][nm] for nm in m_names])
                        mv0_j = _combine_arm_stack(M0_va_j, w0_j, use_logit=u0_j)
                        mv1_j = _combine_arm_stack(M1_va_j, w1_j, use_logit=u1_j)
                        if is_bin:
                            mv0_j = np.clip(mv0_j, 1e-5, 1.0 - 1e-5)
                            mv1_j = np.clip(mv1_j, 1e-5, 1.0 - 1e-5)
                        mu0_va_ext_by_fold[int(j_f)] = mv0_j
                        mu1_va_ext_by_fold[int(j_f)] = mv1_j
                    if v34_hardened:
                        if crossfit_aux:
                            mu0_mj_out = np.mean(M0_mj, axis=1)
                            mu1_mj_out = np.mean(M1_mj, axis=1)
                        else:
                            w0_a, w1_a, u0_a, u1_a = _arm_weights_from_mats(M0_a_from_b, M1_a_from_b, A_tr[idx_a], Y_tr_s[idx_a])
                            w0_b, w1_b, u0_b, u1_b = _arm_weights_from_mats(M0_b_from_a, M1_b_from_a, A_tr[idx_b], Y_tr_s[idx_b])
                            mu0_mj_out = np.concatenate([
                                _combine_arm_stack(M0_a_from_b, w0_b, use_logit=u0_b),
                                _combine_arm_stack(M0_b_from_a, w0_a, use_logit=u0_a),
                            ])
                            mu1_mj_out = np.concatenate([
                                _combine_arm_stack(M1_a_from_b, w1_b, use_logit=u1_b),
                                _combine_arm_stack(M1_b_from_a, w1_a, use_logit=u1_a),
                            ])
                        if is_bin:
                            mu0_mj_out = np.clip(mu0_mj_out, 1e-5, 1.0 - 1e-5)
                            mu1_mj_out = np.clip(mu1_mj_out, 1e-5, 1.0 - 1e-5)
                        mu_mj_by_fold[int(j_f)] = (idx_mj, mu0_mj_out, mu1_mj_out, Y_tr_s[idx_mj])
            else:
                for j_f in uniq_in:
                    idx_mj = np.where(in_folds != j_f)[0]
                    idx_j = np.where(in_folds == j_f)[0]
                    A_mj = A_tr[idx_mj]
                    if crossfit_aux:
                        sf = sub_calibration[int(j_f)].folds
                        mu0_mj_out, mu1_mj_out = _auxiliary_arm_means(A_mj, Y_tr_s[idx_mj], sf)
                    if min(int(np.sum(A_mj < 0.5)), int(np.sum(A_mj >= 0.5))) >= 4 and len(idx_mj) >= 16:
                        # Strictly sub-split-clean base bundle + canonical MIL-aligned 2-fold partition (A8C-4)
                        bf_mj_j = bf_tr_base.slice_rows(idx_mj) if bf_tr_base is not None else _get_mj_bundle(int(j_f), idx_mj)
                        if not crossfit_aux:
                            sf = _get_mj_subsplit(int(j_f), idx_mj, seed + 419 + fold_k * 19 + int(j_f))
                        M0_s = {nm: np.full(len(idx_mj), np.nan, dtype=np.float64) for nm in m_names}
                        M1_s = {nm: np.full(len(idx_mj), np.nan, dtype=np.float64) for nm in m_names}
                        for s_k in (0, 1):
                            loc_tr = np.where(sf != s_k)[0]
                            loc_va = np.where(sf == s_k)[0]
                            s_tr = idx_mj[loc_tr]
                            bf_st, bf_sv = _subpair(bf_mj_j, loc_tr, loc_va, idx_mj)
                            r0_s, r1_s = _fit_arm_pair_v33(
                                s_tr, bf_sv, None, cv_override=None, is_ref=False,
                                run_seed=seed + 421 + fold_k * 19 + int(j_f) * 3 + s_k,
                                lbl=f"fold{fold_k}_sub{int(j_f)}_{s_k}",
                                bf_sub=bf_st, sent_eval=_slice_sent(idx_mj[loc_va]),
                                phrase_eval_idx=idx_mj[loc_va],
                            )
                            for nm in r0_s:
                                if nm in M0_s:
                                    M0_s[nm][sf == s_k] = r0_s[nm][0]
                                    M1_s[nm][sf == s_k] = r1_s[nm][0]
                        if mil_sl_active and int(j_f) in mil_in_p and "m_mil" in M0_s:
                            M0_s["m_mil"][:] = mil_in_p[int(j_f)][0]["mu0"]
                            M1_s["m_mil"][:] = mil_in_p[int(j_f)][0]["mu1"]
                        M0_s_mat = np.column_stack([M0_s[nm] for nm in m_names])
                        M1_s_mat = np.column_stack([M1_s[nm] for nm in m_names])
                        w0_mj_obs, w1_mj_obs = _mj_ipw_weights_for_fold(int(j_f), idx_mj)
                        w0_j, w1_j, u0_j, u1_j = _arm_weights_from_mats(
                            M0_s_mat, M1_s_mat, A_mj, Y_tr_s[idx_mj], w0_obs=w0_mj_obs, w1_obs=w1_mj_obs
                        )
                        if crossfit_aux:
                            # Apply the four-per-arm availability rule to the
                            # source alone. Otherwise the scored half can move
                            # a forecast across the preceding fallback boundary.
                            for sk in (0, 1):
                                src_a = A_mj[sf != sk]
                                if min(np.sum(src_a < 0.5), np.sum(src_a >= 0.5)) >= 4:
                                    mu0_mj_out[sf == sk] = np.mean(M0_s_mat[sf == sk], axis=1)
                                    mu1_mj_out[sf == sk] = np.mean(M1_s_mat[sf == sk], axis=1)
                        elif v34_hardened:
                            mu0_mj_out = np.full(len(idx_mj), np.nan, dtype=np.float64)
                            mu1_mj_out = np.full(len(idx_mj), np.nan, dtype=np.float64)
                            for s_k in (0, 1):
                                w0_s, w1_s, u0_s, u1_s = _arm_weights_from_mats(
                                    M0_s_mat[sf != s_k], M1_s_mat[sf != s_k], A_mj[sf != s_k], Y_tr_s[idx_mj][sf != s_k]
                                )
                                mu0_mj_out[sf == s_k] = _combine_arm_stack(M0_s_mat[sf == s_k], w0_s, use_logit=u0_s)
                                mu1_mj_out[sf == s_k] = _combine_arm_stack(M1_s_mat[sf == s_k], w1_s, use_logit=u1_s)
                            if is_bin:
                                mu0_mj_out = np.clip(mu0_mj_out, 1e-5, 1.0 - 1e-5)
                                mu1_mj_out = np.clip(mu1_mj_out, 1e-5, 1.0 - 1e-5)
                            mu_mj_by_fold[int(j_f)] = (idx_mj, mu0_mj_out, mu1_mj_out, Y_tr_s[idx_mj])
                    else:
                        w0_j = np.full(len(m_names), 1.0 / len(m_names), dtype=np.float64)
                        w1_j = w0_j.copy()
                        u0_j, u1_j = False, False
                        if v34_hardened and not crossfit_aux:
                            m0_c = float(np.mean(Y_tr_s[idx_mj][A_mj < 0.5])) if np.any(A_mj < 0.5) else float(np.mean(Y_tr_s[idx_mj]))
                            m1_c = float(np.mean(Y_tr_s[idx_mj][A_mj >= 0.5])) if np.any(A_mj >= 0.5) else float(np.mean(Y_tr_s[idx_mj]))
                            if is_bin:
                                m0_c = float(np.clip(m0_c, 1e-5, 1.0 - 1e-5))
                                m1_c = float(np.clip(m1_c, 1e-5, 1.0 - 1e-5))
                            mu_mj_by_fold[int(j_f)] = (
                                idx_mj,
                                np.full(len(idx_mj), m0_c, dtype=np.float64),
                                np.full(len(idx_mj), m1_c, dtype=np.float64),
                                Y_tr_s[idx_mj],
                            )
                    if crossfit_aux:
                        if is_bin:
                            mu0_mj_out = np.clip(mu0_mj_out, 1e-5, 1.0 - 1e-5)
                            mu1_mj_out = np.clip(mu1_mj_out, 1e-5, 1.0 - 1e-5)
                        mu_mj_by_fold[int(j_f)] = (idx_mj, mu0_mj_out, mu1_mj_out, Y_tr_s[idx_mj])
                    mu0_in[idx_j] = _combine_arm_stack(M0_in[idx_j], w0_j, use_logit=u0_j)
                    mu1_in[idx_j] = _combine_arm_stack(M1_in[idx_j], w1_j, use_logit=u1_j)
                    if (
                        int(j_f) in m0_va_in_base
                        and int(j_f) in m1_va_in_base
                        and all(nm in m0_va_in_base[int(j_f)] and nm in m1_va_in_base[int(j_f)] for nm in m_names)
                    ):
                        M0_va_j = np.column_stack([m0_va_in_base[int(j_f)][nm] for nm in m_names])
                        M1_va_j = np.column_stack([m1_va_in_base[int(j_f)][nm] for nm in m_names])
                        mv0_j = _combine_arm_stack(M0_va_j, w0_j, use_logit=u0_j)
                        mv1_j = _combine_arm_stack(M1_va_j, w1_j, use_logit=u1_j)
                        if is_bin:
                            mv0_j = np.clip(mv0_j, 1e-5, 1.0 - 1e-5)
                            mv1_j = np.clip(mv1_j, 1e-5, 1.0 - 1e-5)
                        mu0_va_ext_by_fold[int(j_f)] = mv0_j
                        mu1_va_ext_by_fold[int(j_f)] = mv1_j
            if is_bin:
                mu0_in = np.clip(mu0_in, 1e-5, 1.0 - 1e-5)
                mu1_in = np.clip(mu1_in, 1e-5, 1.0 - 1e-5)
            w0_ref_obs = np.clip(alpha0_in_k, 1.0, 10.0) if (v35_enhanced and alpha0_in_k is not None) else None
            w1_ref_obs = np.clip(alpha1_in_k, 1.0, 10.0) if (v35_enhanced and alpha1_in_k is not None) else None
            w_m0_k, w_m1_k, u_m0_k, u_m1_k = _arm_weights_from_mats(
                M0_in, M1_in, A_tr, Y_tr_s, w0_obs=w0_ref_obs, w1_obs=w1_ref_obs
            )
            r0_f, r1_f = _fit_arm_pair_v33(
                np.arange(n_tr, dtype=np.int64), bf_va, bf_q,
                cv_override=in_folds if mode == "full" else None,
                is_ref=True, run_seed=seed + 433 + fold_k * 19, lbl=f"fold{fold_k}_refit",
                sent_eval=sent_va, sent_q_eval=sent_q, phrase_eval_idx=None,
            )
            if mil_sl_active and mil_va_p is not None and mil_q_p is not None:
                r0_f["m_mil"] = (mil_va_p["mu0"], mil_q_p["mu0"])
                r1_f["m_mil"] = (mil_va_p["mu1"], mil_q_p["mu1"])
        else:
            def _arm_weights_on_subset(sub_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                m0_sub = sub_mask & (A_tr < 0.5)
                m1_sub = sub_mask & (A_tr >= 0.5)
                w0 = _fit_simplex_weights(M0_in[m0_sub], Y_tr_s[m0_sub], is_binary=is_bin)
                w1 = _fit_simplex_weights(M1_in[m1_sub], Y_tr_s[m1_sub], is_binary=is_bin)
                n0_s, n1_s = float(np.sum(m0_sub)), float(np.sum(m1_sub))
                if min(n0_s, n1_s) < 120.0 and int(np.sum(sub_mask)) >= 16:
                    M_fact = np.where((A_tr >= 0.5)[:, None], M1_in, M0_in)
                    w_pool = _fit_simplex_weights(M_fact[sub_mask], Y_tr_s[sub_mask], is_binary=is_bin)
                    w0 = (n0_s * w0 + 30.0 * w_pool) / (n0_s + 30.0)
                    w1 = (n1_s * w1 + 30.0 * w_pool) / (n1_s + 30.0)
                return w0, w1

            # Inner-nested arm predictions on tr (strictly out-of-fold inside tr!)
            mu0_in = np.full(n_tr, np.nan, dtype=np.float64)
            mu1_in = np.full(n_tr, np.nan, dtype=np.float64)
            for m in uniq_in:
                itr_m, iva_m = in_folds != m, in_folds == m
                w0_m, w1_m = _arm_weights_on_subset(itr_m)
                mu0_in[iva_m] = M0_in[iva_m] @ w0_m
                mu1_in[iva_m] = M1_in[iva_m] @ w1_m
            if is_bin:
                mu0_in = np.clip(mu0_in, 1e-5, 1.0 - 1e-5)
                mu1_in = np.clip(mu1_in, 1e-5, 1.0 - 1e-5)

            w_m0_k, w_m1_k = _arm_weights_on_subset(np.ones(n_tr, dtype=bool))
            u_m0_k, u_m1_k = False, False

            # Refit arm 0 & arm 1 models on ALL of tr -> predict ONCE onto va & q
            i0_all, i1_all = np.where(A_tr < 0.5)[0], np.where(A_tr >= 0.5)[0]
            r0_f = _fit_arm_outcome_models_set(
                bf_tr.slice_rows(i0_all), bf_va, bf_q, Y_tr_s[i0_all], in_folds[i0_all] if mode == "full" else None,
                is_binary=is_bin, mode=mode, is_refit=True, seed=seed + 433 + fold_k * 19,
                fallbacks=fallbacks, stage_label=f"fold{fold_k}_refit_arm0",
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
            )
            r1_f = _fit_arm_outcome_models_set(
                bf_tr.slice_rows(i1_all), bf_va, bf_q, Y_tr_s[i1_all], in_folds[i1_all] if mode == "full" else None,
                is_binary=is_bin, mode=mode, is_refit=True, seed=seed + 433 + fold_k * 19,
                fallbacks=fallbacks, stage_label=f"fold{fold_k}_refit_arm1",
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
            )

        mu0_va_s = _combine_arm_stack(np.column_stack([r0_f[nm][0] for nm in m_names]), w_m0_k, use_logit=u_m0_k)
        mu0_q_s = _combine_arm_stack(np.column_stack([r0_f[nm][1] for nm in m_names]), w_m0_k, use_logit=u_m0_k, row_indep=True)
        mu1_va_s = _combine_arm_stack(np.column_stack([r1_f[nm][0] for nm in m_names]), w_m1_k, use_logit=u_m1_k)
        mu1_q_s = _combine_arm_stack(np.column_stack([r1_f[nm][1] for nm in m_names]), w_m1_k, use_logit=u_m1_k, row_indep=True)
        if is_bin:
            mu0_va_s = np.clip(mu0_va_s, 1e-5, 1.0 - 1e-5)
            mu0_q_s = np.clip(mu0_q_s, 1e-5, 1.0 - 1e-5)
            mu1_va_s = np.clip(mu1_va_s, 1e-5, 1.0 - 1e-5)
            mu1_q_s = np.clip(mu1_q_s, 1e-5, 1.0 - 1e-5)

    # 3b. Round 9 Stage-A strictly fold-honest, I_m-decoupled arm nuisance calibration
    arm_cal_diag_k: dict[str, Any] = {}
    w0_cal_ref_k: np.ndarray | None = None
    w1_cal_ref_k: np.ndarray | None = None
    if use_arm_calibration:
        mu0_in_pre = mu0_in.copy()
        mu1_in_pre = mu1_in.copy()
        w0_cal_ref_k = (
            np.asarray(alpha0_in_k, dtype=np.float64)
            if (alpha0_in_k is not None and np.all(np.isfinite(alpha0_in_k)))
            else 1.0 / np.clip(1.0 - e_in, 0.05, 1.0)
        )
        w1_cal_ref_k = (
            np.asarray(alpha1_in_k, dtype=np.float64)
            if (alpha1_in_k is not None and np.all(np.isfinite(alpha1_in_k)))
            else 1.0 / np.clip(e_in, 0.05, 1.0)
        )
        cal_ref_0 = calibrate_arm_predictions(
            mu0_in_pre,
            Y_in_eff,
            A_tr < 0.5,
            w0_cal_ref_k,
            in_folds,
            (mu0_va_s, mu0_q_s),
            outcome_type=outcome_type,
        )
        cal_ref_1 = calibrate_arm_predictions(
            mu1_in_pre,
            Y_in_eff,
            A_tr >= 0.5,
            w1_cal_ref_k,
            in_folds,
            (mu1_va_s, mu1_q_s),
            outcome_type=outcome_type,
        )
        mu0_va_s, mu0_q_s = cal_ref_0.transformed
        mu1_va_s, mu1_q_s = cal_ref_1.transformed

        # Strictly I_m-decoupled inner-OOF arm calibration (zero iva contact!)
        if mu_mj_by_fold:
            mu0_in_cal = mu0_in_pre.copy()
            mu1_in_cal = mu1_in_pre.copy()
            for m_f in uniq_in:
                mi_f = int(m_f)
                iva_f = np.where(in_folds == m_f)[0]
                if mi_f not in mu_mj_by_fold:
                    continue
                idx_mj, m0_mj, m1_mj, y_mj = mu_mj_by_fold[mi_f]
                w0_mj: np.ndarray | None = None
                w1_mj: np.ndarray | None = None
                if mi_f in e_mj_by_fold:
                    idx_e_m, e_mj_m = e_mj_by_fold[mi_f]
                    if len(idx_e_m) == len(idx_mj):
                        if np.array_equal(idx_e_m, idx_mj):
                            e_al_m = e_mj_m
                        else:
                            e_map_m = {int(ii): float(ee) for ii, ee in zip(idx_e_m, e_mj_m, strict=True)}
                            e_al_m = np.array([e_map_m[int(ii)] for ii in idx_mj], dtype=np.float64)
                        w0_mj = 1.0 / np.clip(1.0 - e_al_m, 0.05, 1.0)
                        w1_mj = 1.0 / np.clip(e_al_m, 0.05, 1.0)
                if len(uniq_in) == 3:
                    sub_f_cal: np.ndarray | None = in_folds[idx_mj]
                elif crossfit_aux and mi_f in sub_calibration and len(sub_calibration[mi_f].folds) == len(idx_mj):
                    sub_f_cal = sub_calibration[mi_f].folds
                else:
                    sub_f_cal = None
                evals_0 = (
                    (mu0_in_pre[iva_f], mu0_va_ext_by_fold[mi_f])
                    if ((not is_rmst) and mi_f in mu0_va_ext_by_fold)
                    else (mu0_in_pre[iva_f],)
                )
                evals_1 = (
                    (mu1_in_pre[iva_f], mu1_va_ext_by_fold[mi_f])
                    if ((not is_rmst) and mi_f in mu1_va_ext_by_fold)
                    else (mu1_in_pre[iva_f],)
                )
                c0_m = calibrate_arm_predictions(
                    m0_mj,
                    y_mj,
                    A_tr[idx_mj] < 0.5,
                    w0_mj,
                    sub_f_cal,
                    evals_0,
                    outcome_type=outcome_type,
                )
                c1_m = calibrate_arm_predictions(
                    m1_mj,
                    y_mj,
                    A_tr[idx_mj] >= 0.5,
                    w1_mj,
                    sub_f_cal,
                    evals_1,
                    outcome_type=outcome_type,
                )
                mu0_in_cal[iva_f] = c0_m.transformed[0]
                mu1_in_cal[iva_f] = c1_m.transformed[0]
                if len(c0_m.transformed) > 1:
                    mu0_va_ext_by_fold[mi_f] = c0_m.transformed[1]
                if len(c1_m.transformed) > 1:
                    mu1_va_ext_by_fold[mi_f] = c1_m.transformed[1]
            mu0_in = mu0_in_cal
            mu1_in = mu1_in_cal

        arm_cal_diag_k = {
            "stage_a_arm0": cal_ref_0.chosen,
            "stage_a_arm1": cal_ref_1.chosen,
            "stage_a_arm0_params": cal_ref_0.params,
            "stage_a_arm1_params": cal_ref_1.params,
        }

    # 4. Inner-OOF TMLE & Orthogonal Residuals strictly inside tr (ZERO va contact!)
    mu0_in_raw = mu0_in.copy()
    mu1_in_raw = mu1_in.copy()
    psi1_in, mu1_in_s, _, _ = _tmle_arm_exact(
        Y_in_eff, A_tr, mu1_in, e_in, outcome_type=outcome_type, post_clip_residual=v33_deep,
        v35_enhanced=v35_enhanced,
    )
    psi0_in, mu0_in_s, _, _ = _tmle_arm_exact(
        Y_in_eff, 1.0 - A_tr, mu0_in, 1.0 - e_in, outcome_type=outcome_type, post_clip_residual=v33_deep,
        v35_enhanced=v35_enhanced,
    )

    # On V3.3/V3.4 continuous outcomes, standardize strictly AFTER the inner-OOF TMLE calls
    # (preserving exact 0.0 inner-fold decoupling on mu0_in/mu1_in AND exact affine equivariance for CATE/midpoint!)
    if v33_deep and (not is_bin) and (not is_rmst):
        y_loc_k, y_scale_k = _robust_continuous_scale(Y_tr_raw, relative=v35_enhanced)
        Y_in_eff = (Y_in_eff - y_loc_k) / y_scale_k
        mu0_in = (mu0_in - y_loc_k) / y_scale_k
        mu1_in = (mu1_in - y_loc_k) / y_scale_k
        mu0_in_s = (mu0_in_s - y_loc_k) / y_scale_k
        mu1_in_s = (mu1_in_s - y_loc_k) / y_scale_k
        psi0_in = (psi0_in - y_loc_k) / y_scale_k
        psi1_in = (psi1_in - y_loc_k) / y_scale_k
        mu0_va_s = (mu0_va_s - y_loc_k) / y_scale_k
        mu1_va_s = (mu1_va_s - y_loc_k) / y_scale_k
        mu0_q_s = (mu0_q_s - y_loc_k) / y_scale_k
        mu1_q_s = (mu1_q_s - y_loc_k) / y_scale_k

    ate_in = psi1_in - psi0_in
    m_in = (1.0 - e_in) * mu0_in + e_in * mu1_in
    W_in = A_tr - e_in
    R_in = Y_in_eff - m_in
    phi_dr_in = (mu1_in_s - mu0_in_s) + (A_tr / e_in) * (Y_in_eff - mu1_in_s) - ((1.0 - A_tr) / (1.0 - e_in)) * (Y_in_eff - mu0_in_s)
    w_prec_in = (1.0 / np.clip(m_in * (1.0 - m_in), 0.025, 0.25)) if is_bin else np.ones(n_tr, dtype=np.float64)
    w_prec_in /= max(float(np.mean(w_prec_in)), 1e-12)

    # 5. Strictly Inner-CV CATE Experts + Convex Simplex Stacking + EB Attenuation inside tr!
    c_in_base: dict[str, np.ndarray] = {}
    c_in_base_raw: dict[str, np.ndarray] = {}
    c_va_in_sub: dict[int, dict[str, np.ndarray]] = {}
    stage5_mj: dict[int, dict[str, Any]] = {}
    writes_c = np.zeros(n_tr, dtype=np.int64)
    for m in uniq_in:
        itr, iva = np.where(in_folds != m)[0], np.where(in_folds == m)[0]
        writes_c[iva] += 1
        sub_cv = in_folds[itr] if (mode == "full" and len(uniq_in) >= 3) else None
        if v34_hardened:
            # V3.4 exact 0.0 inner-fold CATE decoupling: use strictly I_m-free nuisances,
            # continuous scaling, TMLE targeting, and orthogonal residuals on tr \ I_m!
            idx_em, e_mj_arr = e_mj_by_fold[int(m)]
            ord_e = np.argsort(idx_em)
            e_tr_m = e_mj_arr[ord_e]
            idx_mm, mu0_mj_arr, mu1_mj_arr, ye_mj_arr = mu_mj_by_fold[int(m)]
            ord_m = np.argsort(idx_mm)
            mu0_tr_raw_m = mu0_mj_arr[ord_m]
            mu1_tr_raw_m = mu1_mj_arr[ord_m]
            ye_tr_raw_m = ye_mj_arr[ord_m]
            if (not is_bin) and (not is_rmst):
                loc_m, sc_m = _robust_continuous_scale(ye_tr_raw_m, relative=v35_enhanced)
                Y_m_s = (ye_tr_raw_m - loc_m) / sc_m
                mu0_m_s = (mu0_tr_raw_m - loc_m) / sc_m
                mu1_m_s = (mu1_tr_raw_m - loc_m) / sc_m
                mu0_va_m_s = (mu0_in_raw[iva] - loc_m) / sc_m
                mu1_va_m_s = (mu1_in_raw[iva] - loc_m) / sc_m
            else:
                loc_m, sc_m = 0.0, 1.0
                Y_m_s = ye_tr_raw_m
                mu0_m_s = mu0_tr_raw_m
                mu1_m_s = mu1_tr_raw_m
                mu0_va_m_s = mu0_in_raw[iva]
                mu1_va_m_s = mu1_in_raw[iva]
            psi1_m_s, mu1_m_star, _, _ = _tmle_arm_exact(
                Y_m_s, A_tr[itr], mu1_m_s, e_tr_m, outcome_type=outcome_type, post_clip_residual=True,
                v35_enhanced=v35_enhanced,
            )
            psi0_m_s, mu0_m_star, _, _ = _tmle_arm_exact(
                Y_m_s, 1.0 - A_tr[itr], mu0_m_s, 1.0 - e_tr_m, outcome_type=outcome_type, post_clip_residual=True,
                v35_enhanced=v35_enhanced,
            )
            ate_m_s = float(psi1_m_s - psi0_m_s)
            m_m = (1.0 - e_tr_m) * mu0_m_s + e_tr_m * mu1_m_s
            W_m = A_tr[itr] - e_tr_m
            R_m = Y_m_s - m_m
            phi_dr_m = (
                (mu1_m_star - mu0_m_star)
                + (A_tr[itr] / e_tr_m) * (Y_m_s - mu1_m_star)
                - ((1.0 - A_tr[itr]) / (1.0 - e_tr_m)) * (Y_m_s - mu0_m_star)
            )
            wp_m = (1.0 / np.clip(m_m * (1.0 - m_m), 0.025, 0.25)) if is_bin else np.ones(len(itr), dtype=np.float64)
            wp_m /= max(float(np.mean(wp_m)), 1e-12)
            bf_c_itr, bf_c_iva = _get_inner_bundles(int(m), itr, iva)
            stage5_mj[int(m)] = {
                "itr": itr,
                "iva": iva,
                "loc_m": float(loc_m),
                "sc_m": float(sc_m),
                "ye_raw": ye_tr_raw_m,
                "Y_s": Y_m_s,
                "e": e_tr_m,
                "mu0_s": mu0_m_s,
                "mu1_s": mu1_m_s,
                "ate_s": ate_m_s,
                "ate_raw": float(ate_m_s * sc_m),
                "W": W_m,
                "R": R_m,
                "r_const": R_m - W_m * ate_m_s,
                "w_prec": wp_m,
                "phi_dr": phi_dr_m,
                "bf_itr": bf_c_itr,
            }
            # Optional read-only evaluation of ALREADY-fitted itr-only CATE experts on held-out va
            # using STRICTLY itr-only external nuisances (e_va_ext_by_fold[m], mu0/mu1_va_ext_by_fold[m];
            # zero iva contact, zero outer-tr nuisance leakage, zero query contact — P1-02B).
            bf_c_va_m: _BlockBundle | None = None
            wcv_m = _wide_cate_view(itr, iva)
            e_va_ext_m: np.ndarray | None = None
            mu0_va_ext_m: np.ndarray | None = None
            mu1_va_ext_m: np.ndarray | None = None
            if (
                compute_kv_bag_va
                and (not is_rmst)
                and int(m) in e_va_ext_by_fold
                and int(m) in mu0_va_ext_by_fold
                and int(m) in mu1_va_ext_by_fold
            ):
                bf_c_va_m, x_va_ext_w = _get_inner_va_bundle(int(m), itr)
                if bf_c_va_m is not None:
                    if wcv_m is not None and x_va_ext_w is not None:
                        wcv_m = (wcv_m[0], wcv_m[1], x_va_ext_w, wcv_m[3])
                    e_va_ext_m = e_va_ext_by_fold[int(m)]
                    mu0_va_ext_m = (mu0_va_ext_by_fold[int(m)] - loc_m) / sc_m
                    mu1_va_ext_m = (mu1_va_ext_by_fold[int(m)] - loc_m) / sc_m
            res_cm = _fit_cate_experts_set(
                bf_c_itr, bf_c_iva, bf_c_va_m,
                A_tr[itr], Y_m_s,
                e_tr_m, e_in[iva], e_va_ext_m,
                mu0_m_s, mu1_m_s, mu0_va_m_s, mu1_va_m_s, mu0_va_ext_m, mu1_va_ext_m,
                W_m, R_m, wp_m, phi_dr_m, sub_cv,
                outcome_type=outcome_type, mode=mode, is_refit=False, cf_trees=cf_trees,
                seed=seed + 503 + fold_k * 23 + int(m),
                fallbacks=fallbacks, stage_label=f"fold{fold_k}_in{int(m)}_cate",
                v33_deep=v33_deep, v35_enhanced=v35_enhanced, use_sparse_effect=use_sparse_effect, use_sparse_prior=use_sparse_prior,
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                sparse_view=_sparse_view(itr, iva),
                wide_cate_view=wcv_m,
            )
            if bf_c_va_m is not None:
                c_va_in_sub[int(m)] = {}
            for nm, (pv, pq_va) in res_cm.items():
                if nm not in c_in_base:
                    c_in_base[nm] = np.full(n_tr, np.nan, dtype=np.float64)
                    c_in_base_raw[nm] = np.full(n_tr, np.nan, dtype=np.float64)
                c_in_base[nm][iva] = pv * sc_m
                c_in_base_raw[nm][iva] = pv * sc_m
                if bf_c_va_m is not None and pq_va is not None:
                    c_va_in_sub[int(m)][nm] = pq_va * sc_m
            if mil_sl_active and mil_tr_p is not None and int(m) in mil_in_p:
                for c_key, p_key in (("mil_eff", "eff"), ("mil_t", "t_diff")):
                    if c_key not in c_in_base:
                        c_in_base[c_key] = np.full(n_tr, np.nan, dtype=np.float64)
                        c_in_base_raw[c_key] = np.full(n_tr, np.nan, dtype=np.float64)
                    mu_c_m = float(np.mean(mil_in_p[int(m)][0][p_key]))
                    cv_m = mil_tr_p[p_key][iva] - mu_c_m
                    c_in_base[c_key][iva] = cv_m
                    c_in_base_raw[c_key][iva] = cv_m
        else:
            bf_c_itr, bf_c_iva = _get_inner_bundles(int(m), itr, iva)
            res_cm = _fit_cate_experts_set(
                bf_c_itr, bf_c_iva, None,
                A_tr[itr], Y_in_eff[itr],
                e_in[itr], e_in[iva], None,
                mu0_in[itr], mu1_in[itr], mu0_in[iva], mu1_in[iva], None, None,
                W_in[itr], R_in[itr], w_prec_in[itr], phi_dr_in[itr], sub_cv,
                outcome_type=outcome_type, mode=mode, is_refit=False, cf_trees=cf_trees,
                seed=seed + 503 + fold_k * 23 + int(m),
                fallbacks=fallbacks, stage_label=f"fold{fold_k}_in{int(m)}_cate",
                v33_deep=v33_deep, v35_enhanced=v35_enhanced, use_sparse_effect=use_sparse_effect, use_sparse_prior=use_sparse_prior,
                use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                sparse_view=_sparse_view(itr, iva),
                wide_cate_view=_wide_cate_view(itr, iva),
            )
            for nm, (pv, _) in res_cm.items():
                if nm not in c_in_base:
                    c_in_base[nm] = np.full(n_tr, np.nan, dtype=np.float64)
                c_in_base[nm][iva] = pv
    if v34_hardened and (not is_bin) and (not is_rmst):
        for nm in list(c_in_base):
            c_in_base[nm] = c_in_base[nm] / y_scale_k
    if not np.all(writes_c == 1):
        raise RuntimeError(f"[fold {fold_k}] CATE inner-CV write count violation")
    c_names = sorted(c_in_base)
    _assert_complete_fold_dict(c_in_base, c_names, n_tr, stage=f"fold{fold_k}_cate_in")

    # Refit CATE experts once on ALL of tr -> predict ONCE onto va & q
    c_ref = _fit_cate_experts_set(
        bf_tr, bf_va, bf_q,
        A_tr, Y_in_eff,
        e_in, e_va, e_q,
        mu0_in, mu1_in, mu0_va_s, mu1_va_s, mu0_q_s, mu1_q_s,
        W_in, R_in, w_prec_in, phi_dr_in, in_folds if mode == "full" else None,
        outcome_type=outcome_type, mode=mode, is_refit=True, cf_trees=cf_trees,
        seed=seed + 577 + fold_k * 23,
        fallbacks=fallbacks, stage_label=f"fold{fold_k}_refit_cate",
        v33_deep=v33_deep, v35_enhanced=v35_enhanced, use_sparse_effect=use_sparse_effect, use_sparse_prior=use_sparse_prior,
        use_r9_nonlinear_screen=use_r9_nonlinear_screen,
        sparse_view=_sparse_view(np.arange(n_tr, dtype=np.int64), None),
        wide_cate_view=_wide_cate_view(np.arange(n_tr, dtype=np.int64), None),
    )
    if mil_sl_active and mil_tr_p is not None and mil_va_p is not None and mil_q_p is not None:
        c_div = y_scale_k if ((not is_bin) and (not is_rmst)) else 1.0
        for c_key, p_key in (("mil_eff", "eff"), ("mil_t", "t_diff")):
            if c_key in c_in_base:
                mu_c_tr = float(np.mean(mil_tr_p[p_key]))
                c_ref[c_key] = (
                    (mil_va_p[p_key] - mu_c_tr) / c_div,
                    (mil_q_p[p_key] - mu_c_tr) / c_div,
                )

    # Normalized convex simplex stacking with explicit null anchor (ZERO 1/sd explosion!)
    active_c = [
        nm
        for nm in c_names
        if float(np.std(c_in_base[nm])) > 1e-8
    ]
    for nm in active_c:
        if c_ref[nm][1] is None:
            raise ValueError(f"Missing {nm} query predictions")
        _check_evaluation_predictions(nm, *c_ref[nm])
    r_const_in = R_in - W_in * ate_in

    # Strictly I_m-free nested CATE simplex weights, centering, and attenuation for v34_hardened
    # (exact 0.0 held-out inner-fold outcome isolation through Stages 5 AND 6!).
    w_cate_mj_all: dict[int, np.ndarray] = {}
    d_va_sub_raw_by_fold: dict[int, np.ndarray] = {}
    d_in_nested_v34: np.ndarray | None = None
    delta_in_v34: np.ndarray | None = None
    delta_itr_raw_by_fold: dict[int, np.ndarray] = {}
    sub_single_cache: dict[int, tuple[np.ndarray, np.ndarray, _BlockBundle, _BlockBundle, dict[str, Any]]] = {}
    sub_nuis_cache: dict[tuple[int, bytes, bytes], tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}
    stage5_sub_splits: dict[int, np.ndarray] = {}
    _fit_subfold_str_nuisances_ref: Callable[..., dict[str, Any]] | None = None
    if v34_hardened:
        def _fit_subfold_str_nuisances(
            s_tr_glob: np.ndarray,
            s_va_glob: np.ndarray,
            bf_s_tr: _BlockBundle,
            bf_s_va: _BlockBundle,
            run_seed: int,
            lbl_prefix: str,
        ) -> dict[str, Any]:
            """Fit strictly s_tr-only 2-fold nuisances & residuals (EXACT 0.0 s_va outcome contact!)."""
            n_s = len(s_tr_glob)
            n_sva = bf_s_va.n_rows
            A_s = A_tr[s_tr_glob]
            A_s_int = A_tr_int[s_tr_glob]
            n0_s = int(np.sum(A_s_int == 0))
            n1_s = int(np.sum(A_s_int == 1))
            pi_min_s = min(float(np.mean(A_s)), 1.0 - float(np.mean(A_s)))
            eta_s = max(0.005, min(0.015, 0.10 * pi_min_s, 0.5 / math.sqrt(max(float(n_s), 1.0))))

            use_2f = bool(n_s >= 12 and (crossfit_aux or min(n0_s, n1_s) >= 4))
            ss_f = _swap_symmetric_folds(A_s_int, 2, seed=run_seed + 13) if (use_2f or crossfit_aux) else np.zeros(n_s, dtype=np.int64)
            bf_ss = bf_s_tr
            if crossfit_aux:
                ss_f = _auxiliary_partition(ss_f)
                bf_ss = _drop_mil_blocks_from_bundle(bf_s_tr)
            elif use_2f:
                for sk in (0, 1):
                    mk = ss_f != sk
                    if min(int(np.sum(A_s_int[mk] == 0)), int(np.sum(A_s_int[mk] == 1))) < 2:
                        use_2f = False
                        break

            # 1. Strictly s_tr-only outcome nuisances & scaling
            if is_rmst:
                assert t_tr_norm is not None and ev_tr is not None
                loc_s, sc_s = 0.0, 1.0
                if use_2f:
                    mu0_str = np.full(n_s, np.nan, dtype=np.float64)
                    mu1_str = np.full(n_s, np.nan, dtype=np.float64)
                    ye_str = np.full(n_s, np.nan, dtype=np.float64)
                    for sk in (0, 1):
                        l_tr = np.where(ss_f != sk)[0]
                        l_va = np.where(ss_f == sk)[0]
                        g_tr = s_tr_glob[l_tr]
                        g_va = s_tr_glob[l_va]
                        if crossfit_aux and min(np.sum(A_s[l_tr] == 0), np.sum(A_s[l_tr] == 1)) < 2:
                            # Match the existing tiny-cell restricted-time proxy
                            # using only this source's arm means.
                            t_s = np.minimum(t_tr_norm[s_tr_glob], 1.0)
                            m0_t, m1_t = _auxiliary_arm_means(A_s, t_s, ss_f)
                            mu0_str[l_va], mu1_str[l_va] = m0_t[l_va], m1_t[l_va]
                            ye_str[l_va] = t_s[l_va]
                            continue
                        bf_ltr, bf_lva = _subpair(bf_ss, l_tr, l_va, s_tr_glob)
                        sm0_s, sm1_s = _fit_rmst_arm_pair_v34(
                            bf_ltr, A_s[l_tr], t_tr_norm[g_tr], ev_tr[g_tr], None,
                            max_times=rmst_max_t, seed=run_seed + 17 + sk * 3,
                            v34_exact_rmst=True, use_pooled_ce=False,
                            v35_enhanced=v35_enhanced,
                        )
                        mu0_str[l_va] = sm0_s.predict_mu_and_pseudo(bf_lva)[0]
                        mu1_str[l_va] = sm1_s.predict_mu_and_pseudo(bf_lva)[0]
                        for arm_v, sm_a in ((0, sm0_s), (1, sm1_s)):
                            vm = (A_s[l_va] < 0.5) if arm_v == 0 else (A_s[l_va] >= 0.5)
                            if np.any(vm):
                                gi = g_va[vm]
                                _, yrr_p, _ = sm_a.predict_mu_and_pseudo(bf_lva.slice_rows(np.where(vm)[0]), t_tr_norm[gi], ev_tr[gi])
                                assert yrr_p is not None
                                ye_str[l_va[vm]] = yrr_p
                    sm0_f, sm1_f = _fit_rmst_arm_pair_v34(
                        bf_s_tr, A_s, t_tr_norm[s_tr_glob], ev_tr[s_tr_glob], ss_f,
                        max_times=rmst_max_t, seed=run_seed + 29,
                        v34_exact_rmst=True, use_pooled_ce=False,
                        v35_enhanced=v35_enhanced,
                    )
                    mu0_sva = sm0_f.predict_mu_and_pseudo(bf_s_va)[0]
                    mu1_sva = sm1_f.predict_mu_and_pseudo(bf_s_va)[0]
                    Y_s_str = ye_str
                    y_surr_s = np.minimum(t_tr_norm[s_tr_glob], 1.0)
                else:
                    y_surr_s = np.minimum(t_tr_norm[s_tr_glob], 1.0)
                    Y_s_str = y_surr_s.copy()
                    m0_c = float(np.mean(Y_s_str[A_s < 0.5])) if np.any(A_s < 0.5) else float(np.mean(Y_s_str))
                    m1_c = float(np.mean(Y_s_str[A_s >= 0.5])) if np.any(A_s >= 0.5) else float(np.mean(Y_s_str))
                    mu0_str = np.full(n_s, m0_c, dtype=np.float64)
                    mu1_str = np.full(n_s, m1_c, dtype=np.float64)
                    mu0_sva = np.full(n_sva, m0_c, dtype=np.float64)
                    mu1_sva = np.full(n_sva, m1_c, dtype=np.float64)
            else:
                Y_s_raw = Y_tr_raw[s_tr_glob].astype(np.float64)
                if is_bin:
                    loc_s, sc_s = 0.0, 1.0
                    Y_s_str = Y_s_raw
                else:
                    loc_s, sc_s = _robust_continuous_scale(Y_s_raw, relative=v35_enhanced)
                    Y_s_str = (Y_s_raw - loc_s) / sc_s
                y_surr_s = Y_s_str
                if use_2f:
                    m0_ss: dict[str, np.ndarray] = {}
                    m1_ss: dict[str, np.ndarray] = {}
                    mu0_str = np.full(n_s, np.nan)
                    mu1_str = np.full(n_s, np.nan)
                    for sk in (0, 1):
                        l_tr = np.where(ss_f != sk)[0]
                        l_va = np.where(ss_f == sk)[0]
                        l_tr0 = l_tr[A_s[l_tr] < 0.5]
                        l_tr1 = l_tr[A_s[l_tr] >= 0.5]
                        y_fit = Y_s_str
                        if crossfit_aux:
                            if not len(l_tr0):
                                l_tr0 = l_tr
                            if not len(l_tr1):
                                l_tr1 = l_tr
                            if not is_bin:
                                loc_l, sc_l = _robust_continuous_scale(Y_s_raw[l_tr], relative=v35_enhanced)
                                y_fit = (Y_s_raw - loc_l) / sc_l
                        bf_ltr, bf_lva = _subpair(bf_ss, l_tr, l_va, s_tr_glob)
                        r0_sk = _fit_arm_outcome_models_set(
                            bf_ltr.slice_rows(np.searchsorted(l_tr, l_tr0)), bf_lva, None, y_fit[l_tr0], None,
                            is_binary=is_bin, mode="small", is_refit=False, seed=run_seed + 31 + sk * 5,
                            fallbacks=fallbacks, stage_label=f"{lbl_prefix}_m0_s{sk}", v33_deep=False,
                            screen_highdim=True,
                        )
                        r1_sk = _fit_arm_outcome_models_set(
                            bf_ltr.slice_rows(np.searchsorted(l_tr, l_tr1)), bf_lva, None, y_fit[l_tr1], None,
                            is_binary=is_bin, mode="small", is_refit=False, seed=run_seed + 31 + sk * 5,
                            fallbacks=fallbacks, stage_label=f"{lbl_prefix}_m1_s{sk}", v33_deep=False,
                            screen_highdim=True,
                        )
                        if crossfit_aux:
                            # Return local predictions to the common working
                            # units only after the local fit and prediction.
                            for fitted, out in ((r0_sk, mu0_str), (r1_sk, mu1_str)):
                                if not is_bin:
                                    for key, (pv, _) in fitted.items():
                                        fitted[key] = ((pv * sc_l + loc_l - loc_s) / sc_s, None)
                                out[l_va] = np.mean(np.column_stack([fitted[k][0] for k in sorted(fitted)]), axis=1)
                        for nm_m, (pv_m, _) in r0_sk.items():
                            if nm_m not in m0_ss:
                                m0_ss[nm_m] = np.full(n_s, np.nan, dtype=np.float64)
                            m0_ss[nm_m][l_va] = pv_m
                        for nm_m, (pv_m, _) in r1_sk.items():
                            if nm_m not in m1_ss:
                                m1_ss[nm_m] = np.full(n_s, np.nan, dtype=np.float64)
                            m1_ss[nm_m][l_va] = pv_m
                    l0_all = np.where(A_s < 0.5)[0]
                    l1_all = np.where(A_s >= 0.5)[0]
                    r0_sf = _fit_arm_outcome_models_set(
                        bf_s_tr.slice_rows(l0_all), bf_s_va, None, Y_s_str[l0_all], None,
                        is_binary=is_bin, mode="small", is_refit=False, seed=run_seed + 41,
                        fallbacks=fallbacks, stage_label=f"{lbl_prefix}_m0_ref", v33_deep=False,
                        screen_highdim=True,
                    )
                    r1_sf = _fit_arm_outcome_models_set(
                        bf_s_tr.slice_rows(l1_all), bf_s_va, None, Y_s_str[l1_all], None,
                        is_binary=is_bin, mode="small", is_refit=False, seed=run_seed + 41,
                        fallbacks=fallbacks, stage_label=f"{lbl_prefix}_m1_ref", v33_deep=False,
                        screen_highdim=True,
                    )
                    mn_ss = sorted(
                        nm_m
                        for nm_m in (set(m0_ss) & set(m1_ss) & set(r0_sf) & set(r1_sf))
                        if np.all(np.isfinite(m0_ss[nm_m]))
                        and np.all(np.isfinite(m1_ss[nm_m]))
                        and np.all(np.isfinite(r0_sf[nm_m][0]))
                        and np.all(np.isfinite(r1_sf[nm_m][0]))
                    )
                    if mn_ss:
                        M0_ss = np.column_stack([m0_ss[nm_m] for nm_m in mn_ss])
                        M1_ss = np.column_stack([m1_ss[nm_m] for nm_m in mn_ss])
                        w0_ss = _fit_simplex_weights(M0_ss[A_s < 0.5], Y_s_str[A_s < 0.5], is_binary=is_bin)
                        w1_ss = _fit_simplex_weights(M1_ss[A_s >= 0.5], Y_s_str[A_s >= 0.5], is_binary=is_bin)
                        if not crossfit_aux:
                            mu0_str = M0_ss @ w0_ss
                            mu1_str = M1_ss @ w1_ss
                        mu0_sva = np.column_stack([r0_sf[nm_m][0] for nm_m in mn_ss]) @ w0_ss
                        mu1_sva = np.column_stack([r1_sf[nm_m][0] for nm_m in mn_ss]) @ w1_ss
                    else:
                        m0_c = float(np.mean(Y_s_str[A_s < 0.5])) if np.any(A_s < 0.5) else float(np.mean(Y_s_str))
                        m1_c = float(np.mean(Y_s_str[A_s >= 0.5])) if np.any(A_s >= 0.5) else float(np.mean(Y_s_str))
                        if not crossfit_aux:
                            mu0_str = np.full(n_s, m0_c, dtype=np.float64)
                            mu1_str = np.full(n_s, m1_c, dtype=np.float64)
                        mu0_sva = np.full(n_sva, m0_c, dtype=np.float64)
                        mu1_sva = np.full(n_sva, m1_c, dtype=np.float64)
                    if is_bin:
                        mu0_str = np.clip(mu0_str, 1e-5, 1.0 - 1e-5)
                        mu1_str = np.clip(mu1_str, 1e-5, 1.0 - 1e-5)
                        mu0_sva = np.clip(mu0_sva, 1e-5, 1.0 - 1e-5)
                        mu1_sva = np.clip(mu1_sva, 1e-5, 1.0 - 1e-5)
                else:
                    m0_c = float(np.mean(Y_s_str[A_s < 0.5])) if np.any(A_s < 0.5) else float(np.mean(Y_s_str))
                    m1_c = float(np.mean(Y_s_str[A_s >= 0.5])) if np.any(A_s >= 0.5) else float(np.mean(Y_s_str))
                    if is_bin:
                        m0_c = float(np.clip(m0_c, 1e-5, 1.0 - 1e-5))
                        m1_c = float(np.clip(m1_c, 1e-5, 1.0 - 1e-5))
                    mu0_str = np.full(n_s, m0_c, dtype=np.float64)
                    mu1_str = np.full(n_s, m1_c, dtype=np.float64)
                    mu0_sva = np.full(n_sva, m0_c, dtype=np.float64)
                    mu1_sva = np.full(n_sva, m1_c, dtype=np.float64)

            # 2. Strictly s_tr-only propensity nuisances
            if crossfit_aux:
                if not use_2f:
                    raw = y_surr_s if is_rmst else Y_s_raw
                    m0_t, m1_t = _auxiliary_arm_means(A_s, raw, ss_f)
                    mu0_str, mu1_str = (m0_t - loc_s) / sc_s, (m1_t - loc_s) / sc_s
                    if is_bin:
                        mu0_str = np.clip(mu0_str, 1e-5, 1.0 - 1e-5)
                        mu1_str = np.clip(mu1_str, 1e-5, 1.0 - 1e-5)
                e_str, e_sva, _ = _auxiliary_propensities(s_tr_glob, s_va_glob, run_seed, lbl_prefix)
                if flip_prop_phys:
                    e_str = 1.0 - e_str
                    e_sva = 1.0 - e_sva
            elif use_2f:
                e_ss: dict[str, np.ndarray] = {}
                for sk in (0, 1):
                    l_tr = np.where(ss_f != sk)[0]
                    l_va = np.where(ss_f == sk)[0]
                    bf_ltr, bf_lva = _subpair(bf_s_tr, l_tr, l_va, s_tr_glob)
                    re_sk = _fit_propensity_models_set(
                        bf_ltr, bf_lva, None,
                        A_s[l_tr], y_surr_s[l_tr], None,
                        mode="small", is_refit=False, seed=run_seed + 53 + sk * 5,
                        v33_deep=False, screen_highdim=True, fallbacks=prop_fb, stage_label=f"{lbl_prefix}_e_s{sk}",
                    )
                    for nm_e, (pv_e, _) in re_sk.items():
                        if nm_e not in e_ss:
                            e_ss[nm_e] = np.full(n_s, np.nan, dtype=np.float64)
                        e_ss[nm_e][l_va] = pv_e
                re_sf = _fit_propensity_models_set(
                    bf_s_tr, bf_s_va, None, A_s, y_surr_s, None,
                    mode="small", is_refit=False, seed=run_seed + 67,
                    v33_deep=False, screen_highdim=True, fallbacks=prop_fb, stage_label=f"{lbl_prefix}_e_ref",
                )
                en_ss = sorted(
                    nm_e
                    for nm_e in (set(e_ss) & set(re_sf))
                    if np.all(np.isfinite(e_ss[nm_e])) and np.all(np.isfinite(re_sf[nm_e][0]))
                )
                if en_ss:
                    E_ss = np.column_stack([e_ss[nm_e] for nm_e in en_ss])
                    we_ss = _fit_simplex_weights(E_ss, A_s, is_binary=True)
                    e_str = np.clip(E_ss @ we_ss, eta_s, 1.0 - eta_s)
                    e_sva = np.clip(np.column_stack([re_sf[nm_e][0] for nm_e in en_ss]) @ we_ss, eta_s, 1.0 - eta_s)
                else:
                    p_c = float(np.clip(np.mean(A_s), eta_s, 1.0 - eta_s))
                    e_str = np.full(n_s, p_c, dtype=np.float64)
                    e_sva = np.full(n_sva, p_c, dtype=np.float64)
            else:
                p_c = float(np.clip(np.mean(A_s), eta_s, 1.0 - eta_s))
                e_str = np.full(n_s, p_c, dtype=np.float64)
                e_sva = np.full(n_sva, p_c, dtype=np.float64)

            # 3. Strictly s_tr-only TMLE targeting & orthogonal residuals
            _, mu1_star_s, _, _ = _tmle_arm_exact(
                Y_s_str, A_s, mu1_str, e_str, outcome_type=outcome_type, post_clip_residual=True,
                v35_enhanced=v35_enhanced,
            )
            _, mu0_star_s, _, _ = _tmle_arm_exact(
                Y_s_str, 1.0 - A_s, mu0_str, 1.0 - e_str, outcome_type=outcome_type, post_clip_residual=True,
                v35_enhanced=v35_enhanced,
            )
            m_s = (1.0 - e_str) * mu0_str + e_str * mu1_str
            W_s = A_s - e_str
            R_s = Y_s_str - m_s
            phi_dr_s = (
                (mu1_star_s - mu0_star_s)
                + (A_s / e_str) * (Y_s_str - mu1_star_s)
                - ((1.0 - A_s) / (1.0 - e_str)) * (Y_s_str - mu0_star_s)
            )
            wp_s = (1.0 / np.clip(m_s * (1.0 - m_s), 0.025, 0.25)) if is_bin else np.ones(n_s, dtype=np.float64)
            wp_s /= max(float(np.mean(wp_s)), 1e-12)
            return {
                "Y_s": Y_s_str,
                "loc_s": float(loc_s),
                "sc_s": float(sc_s),
                "e_tr": e_str,
                "e_va": e_sva,
                "mu0_tr": mu0_str,
                "mu1_tr": mu1_str,
                "mu0_va": mu0_sva,
                "mu1_va": mu1_sva,
                "W": W_s,
                "R": R_s,
                "wp": wp_s,
                "phi_dr": phi_dr_s,
            }

        _fit_subfold_str_nuisances_ref = _fit_subfold_str_nuisances
        # Cache strictly single-fold nuisances when M_in == 3 (only 3 fast fits per outer fold!)
        if len(uniq_in) == 3:
            for a_f in uniq_in:
                ai = int(a_f)
                ia = np.where(in_folds == a_f)[0]
                oth = np.where(in_folds != a_f)[0]
                if len(ia) >= 6 and min(int(np.sum(A_tr[ia] < 0.5)), int(np.sum(A_tr[ia] >= 0.5))) >= 2:
                    bf_ia_s, bf_oth_s = _get_single_bundles(ai, ia, oth)
                    nuis_ia = _fit_subfold_str_nuisances(
                        ia, oth, bf_ia_s, bf_oth_s,
                        run_seed=seed + 541 + fold_k * 23 + ai * 11,
                        lbl_prefix=f"fold{fold_k}_s5single{ai}",
                    )
                    sub_single_cache[ai] = (ia, oth, bf_ia_s, bf_oth_s, nuis_ia)

    if v34_hardened and c_names:
        d_in_nested_v34 = np.zeros(n_tr, dtype=np.float64)
        delta_in_v34 = np.zeros(n_tr, dtype=np.float64)
        pen_mask_all = np.ones(len(c_names) + 1, dtype=np.float64)
        pen_mask_all[0] = 0.0
        assert _fit_subfold_str_nuisances_ref is not None
        for m in uniq_in:
            mi = int(m)
            info = stage5_mj[mi]
            itr_m: np.ndarray = info["itr"]
            iva_m: np.ndarray = info["iva"]
            sc_m_val: float = info["sc_m"]
            A_itr_m = A_tr[itr_m]
            W_m_a: np.ndarray = info["W"]
            rc_m_a: np.ndarray = info["r_const"]
            wp_m_a: np.ndarray = info["w_prec"]

            w0_m = np.zeros(len(c_names) + 1, dtype=np.float64)
            w0_m[0] = 1.0
            if len(itr_m) < 16 or min(int(np.sum(A_itr_m < 0.5)), int(np.sum(A_itr_m >= 0.5))) < 4:
                w_cate_mj_all[mi] = w0_m
                delta_itr_raw_by_fold[mi] = np.zeros(len(itr_m), dtype=np.float64)
                continue

            if len(uniq_in) == 3:
                sub_f_m = in_folds[itr_m]
            else:
                sub_f_m = sub_calibration[mi].folds if crossfit_aux else _get_mj_subsplit(
                    mi, itr_m, seed + 547 + fold_k * 23 + mi
                )
                stage5_sub_splits[mi] = sub_f_m.copy()
            uniq_sub_m = np.unique(sub_f_m)
            c_sub_m: dict[str, np.ndarray] = {nm: np.full(len(itr_m), np.nan, dtype=np.float64) for nm in c_names}
            sub_ok = len(uniq_sub_m) >= 2
            if sub_ok:
                for s_pos, sf_v in enumerate(uniq_sub_m):
                    s_tr = np.where(sub_f_m != sf_v)[0]
                    s_va = np.where(sub_f_m == sf_v)[0]
                    if min(int(np.sum(A_itr_m[s_tr] < 0.5)), int(np.sum(A_itr_m[s_tr] >= 0.5))) < 2:
                        sub_ok = False
                        break
                    s_tr_glob = itr_m[s_tr]
                    s_va_glob = itr_m[s_va]
                    if len(uniq_in) == 3 and int(sub_f_m[s_tr[0]]) in sub_single_cache:
                        ai_s = int(sub_f_m[s_tr[0]])
                        ia_s, oth_s, bf_s_tr, bf_oth_s, sn = sub_single_cache[ai_s]
                        pos_sva = np.searchsorted(oth_s, s_va_glob)
                        bf_s_va = bf_oth_s.slice_rows(pos_sva)
                        e_sva_use = sn["e_va"][pos_sva]
                        mu0_sva_use = sn["mu0_va"][pos_sva]
                        mu1_sva_use = sn["mu1_va"][pos_sva]
                    else:
                        bf_src_sub = bf_tr_base if bf_tr_base is not None else bf_tr
                        bf_s_tr, bf_s_va = _subpair(bf_src_sub, s_tr_glob, s_va_glob)
                        sn = _fit_subfold_str_nuisances_ref(
                            s_tr_glob, s_va_glob, bf_s_tr, bf_s_va,
                            run_seed=seed + 541 + fold_k * 23 + mi * 11 + s_pos * 3,
                            lbl_prefix=f"fold{fold_k}_in{mi}_s5sub{s_pos}",
                        )
                        e_sva_use = sn["e_va"]
                        mu0_sva_use = sn["mu0_va"]
                        mu1_sva_use = sn["mu1_va"]
                    sub_nuis_cache[
                        (int(mi), np.asarray(s_tr_glob, dtype=np.int64).tobytes(), np.asarray(s_va_glob, dtype=np.int64).tobytes())
                    ] = (sn, mu0_sva_use, mu1_sva_use)

                    res_sub = _fit_cate_experts_set(
                        bf_s_tr, bf_s_va, None,
                        A_itr_m[s_tr], sn["Y_s"],
                        sn["e_tr"], e_sva_use, None,
                        sn["mu0_tr"], sn["mu1_tr"], mu0_sva_use, mu1_sva_use, None, None,
                        sn["W"], sn["R"], sn["wp"], sn["phi_dr"], None,
                        outcome_type=outcome_type, mode=mode, is_refit=False, cf_trees=cf_trees,
                        seed=seed + 557 + fold_k * 23 + mi * 5 + s_pos,
                        fallbacks=fallbacks, stage_label=f"fold{fold_k}_in{mi}_sub{s_pos}_cate",
                        v33_deep=v33_deep, v35_enhanced=v35_enhanced, use_sparse_effect=use_sparse_effect, use_sparse_prior=use_sparse_prior,
                        use_r9_nonlinear_screen=use_r9_nonlinear_screen,
                        sparse_view=_sparse_view(s_tr_glob, s_va_glob),
                        wide_cate_view=_wide_cate_view(s_tr_glob, s_va_glob),
                    )
                    sc_ratio = float(sn["sc_s"]) / float(sc_m_val)
                    for nm in c_names:
                        if nm in res_sub:
                            c_sub_m[nm][s_va] = res_sub[nm][0] * sc_ratio
                    if mil_sl_active and len(uniq_in) == 3 and int(sub_f_m[s_tr[0]]) in mil_sg_p:
                        ai_s_mil = int(sub_f_m[s_tr[0]])
                        oth_s_mil = np.where(in_folds != ai_s_mil)[0]
                        pos_sva_m = np.searchsorted(oth_s_mil, s_va_glob)
                        p_ia_m, p_oth_m = mil_sg_p[ai_s_mil]
                        for c_key, p_key in (("mil_eff", "eff"), ("mil_t", "t_diff")):
                            if c_key in c_sub_m:
                                mu_ia_c = float(np.mean(p_ia_m[p_key]))
                                c_sub_m[c_key][s_va] = (p_oth_m[p_key][pos_sva_m] - mu_ia_c) / float(sc_m_val)
                    elif (
                        mil_sl_active
                        and len(uniq_in) != 3
                        and mi in mil_in_p
                        and mil_inner_sub_tr_means is not None
                        and mi in mil_inner_sub_tr_means
                        and int(sf_v) in mil_inner_sub_tr_means[mi]
                    ):
                        # Strictly aligned s_tr-only MIL predictions & s_tr-only centering (A8C-4: 0.0 s_va leak!)
                        p_itr_m = mil_in_p[mi][0]
                        tr_means_sk = mil_inner_sub_tr_means[mi][int(sf_v)]
                        for c_key, p_key in (("mil_eff", "eff"), ("mil_t", "t_diff")):
                            if c_key in c_sub_m and p_key in tr_means_sk:
                                c_sub_m[c_key][s_va] = (p_itr_m[p_key][s_va] - float(tr_means_sk[p_key])) / float(sc_m_val)

            if not sub_ok:
                w_cate_mj_all[mi] = w0_m
                delta_itr_raw_by_fold[mi] = np.zeros(len(itr_m), dtype=np.float64)
                continue

            cols_itr = [np.zeros(len(itr_m), dtype=np.float64)]
            cols_iva = [np.zeros(len(iva_m), dtype=np.float64)]
            va_sub_m = c_va_in_sub.get(mi)
            has_va_sub_m = va_sub_m is not None and len(va_sub_m) > 0
            cols_va_ext = [np.zeros(n_va, dtype=np.float64)] if has_va_sub_m else None
            any_act_m = False
            for nm in c_names:
                v_tr = c_sub_m[nm]
                v_va = c_in_base_raw[nm][iva_m] / sc_m_val
                if np.all(np.isfinite(v_tr)) and float(np.std(v_tr)) > 1e-8 and np.all(np.isfinite(v_va)):
                    cols_itr.append(v_tr)
                    cols_iva.append(v_va)
                    if cols_va_ext is not None:
                        v_ext = va_sub_m.get(nm) if va_sub_m is not None else None
                        if v_ext is not None and len(v_ext) == n_va and np.all(np.isfinite(v_ext)):
                            cols_va_ext.append(v_ext / sc_m_val)
                        else:
                            cols_va_ext = None
                    any_act_m = True
                else:
                    cols_itr.append(np.zeros(len(itr_m), dtype=np.float64))
                    cols_iva.append(np.zeros(len(iva_m), dtype=np.float64))
                    if cols_va_ext is not None:
                        cols_va_ext.append(np.zeros(n_va, dtype=np.float64))
            if not any_act_m:
                w_cate_mj_all[mi] = w0_m
                delta_itr_raw_by_fold[mi] = np.zeros(len(itr_m), dtype=np.float64)
                continue

            C_itr_m = np.column_stack(cols_itr)
            C_iva_m = np.column_stack(cols_iva)
            w2_bar_m = max(float(np.mean(wp_m_a * W_m_a * W_m_a)), 1e-4)
            l2_m = 1e-4 * w2_bar_m
            has_wide_2tier_m = bool(
                use_wide_two_tier_cate
                and ("wide_2tier_r" in c_names)
                and float(np.std(C_itr_m[:, 1 + c_names.index("wide_2tier_r")])) > 1e-8
            )
            if has_wide_2tier_m:
                w_m = _fit_wide_view_balanced_gibbs(
                    C_itr_m[:, 1:] * W_m_a[:, None],
                    C_itr_m[:, 1:],
                    rc_m_a,
                    wp_m_a,
                    c_names,
                    non_wide_temp_mult=8.0,
                )
            elif use_wide_two_tier_cate and (not is_bin) and (not is_rmst):
                # Bag-adjusted Shrunk-Proper Leung-Barron Gibbs (T = 4 * l0 / n) on non-wide continuous:
                # preserves full amplitude on calibrated experts (b_o >= 0.58) while damping
                # over-dispersed experts on exact deployed proper R-loss.
                w_m = _fit_wide_view_balanced_gibbs(
                    C_itr_m[:, 1:] * W_m_a[:, None],
                    C_itr_m[:, 1:],
                    rc_m_a,
                    wp_m_a,
                    c_names,
                    non_wide_temp_mult=4.0,
                    shrunk_proper=True,
                )
            elif use_wide_two_tier_cate:
                # Round 9 non-wide binary/RMST un-anchored proper-R-loss convex simplex stacking:
                # reduces fold variance on noisy bounded R-loss without null_anchor double-shrinkage.
                P_act_m = C_itr_m[:, 1:] * W_m_a[:, None]
                wp_sum_m = max(float(np.sum(wp_m_a)), 1e-12)
                l0_m = float(np.sum(wp_m_a * (rc_m_a * rc_m_a))) / wp_sum_m
                cov_m = (wp_m_a * rc_m_a) @ P_act_m
                w_m = np.zeros(C_itr_m.shape[1], dtype=np.float64)
                if l0_m > 1e-18 and float(np.max(cov_m)) > 1e-12 * l0_m * wp_sum_m:
                    w_m[1:] = _solve_simplex_mse(
                        P_act_m, rc_m_a, sample_weight=wp_m_a, l2_reg=l2_m
                    )
                else:
                    w_m[0] = 1.0
            else:
                w_m = _solve_simplex_mse(
                    C_itr_m * W_m_a[:, None], rc_m_a, sample_weight=wp_m_a, l2_reg=l2_m, penalize_mask=pen_mask_all
                )
            w_cate_mj_all[mi] = w_m

            d_itr_raw_m = C_itr_m @ w_m
            d_iva_raw_m = C_iva_m @ w_m
            # Center STRICTLY on itr_m (NEVER global mean across tr including iva_m!)
            mu_d_m = float(np.mean(d_itr_raw_m))
            d_itr_c = d_itr_raw_m - mu_d_m
            d_iva_c = d_iva_raw_m - mu_d_m
            d_in_nested_v34[iva_m] = (d_iva_c * sc_m_val) / y_scale_k

            # Strictly itr_m-only inner EB attenuation for delta_in[iva_m]
            u_m = W_m_a * d_itr_c
            s_m = wp_m_a * rc_m_a * u_m
            sc_s_m = s_m - float(np.mean(s_m))
            s2s_m = float(np.sum(sc_s_m * sc_s_m))
            sd_d_m = float(np.std(d_itr_c))
            t_het_m = float(np.sum(s_m)) / math.sqrt(s2s_m) if (s2s_m > 1e-16 and sd_d_m > 1e-8) else 0.0
            max_sd_m = 0.45 if is_bnd else max(2.5 * _robust_spread(rc_m_a), 1.5)
            gamma_eb_m = min(1.0, max_sd_m / max(sd_d_m, 1e-8)) if t_het_m > 0.0 else 0.0
            delta_in_v34[iva_m] = (gamma_eb_m * d_iva_c * sc_m_val) / y_scale_k
            delta_itr_raw_by_fold[mi] = gamma_eb_m * d_itr_c * sc_m_val
            if cols_va_ext is not None:
                C_va_ext_m = np.column_stack(cols_va_ext)
                d_va_ext_c = (C_va_ext_m @ w_m) - mu_d_m
                if has_wide_2tier_m:
                    g_bag_m = (
                        (min(1.0, max_sd_m / max(sd_d_m, 1e-8)) if sd_d_m > 1e-8 else 1.0)
                        if float(np.sum(w_m[1:])) > 1e-6
                        else 0.0
                    )
                else:
                    g_bag_m = gamma_eb_m
                d_va_sub_raw_by_fold[mi] = g_bag_m * d_va_ext_c * sc_m_val

    has_wide_2tier_k = bool(use_wide_two_tier_cate and ("wide_2tier_r" in active_c))

    def _fit_cate_simplex(sub_mask: np.ndarray) -> np.ndarray:
        if v34_hardened and w_cate_mj_all:
            for mi_chk, w_mi in w_cate_mj_all.items():
                if np.array_equal(sub_mask, in_folds != mi_chk):
                    return w_mi.copy()
        if not active_c or int(np.sum(sub_mask)) < 16:
            w0 = np.zeros(len(active_c) + 1, dtype=np.float64)
            w0[0] = 1.0
            return w0
        C_sub = np.column_stack([np.zeros(int(np.sum(sub_mask)), dtype=np.float64)] + [c_in_base[nm][sub_mask] for nm in active_c])
        W_sub = W_in[sub_mask]
        rc_sub = r_const_in[sub_mask]
        wp_sub = w_prec_in[sub_mask]
        # Weighted orthogonal R-loss design matrix: [0, W * c_1, ..., W * c_K]
        P_r = C_sub * W_sub[:, None]
        pen_mask = np.ones(len(active_c) + 1, dtype=np.float64)
        pen_mask[0] = 0.0  # Never penalize the exact null anchor!
        # Scale L2 tie-breaker to orthogonal R-loss curvature (never flattening simplex weights!)
        w2_bar = max(float(np.mean(wp_sub * W_sub * W_sub)), 1e-4)
        l2_c = 1e-4 * w2_bar
        if has_wide_2tier_k:
            return _fit_wide_view_balanced_gibbs(
                P_r[:, 1:],
                C_sub[:, 1:],
                rc_sub,
                wp_sub,
                active_c,
                non_wide_temp_mult=8.0,
            )
        if use_wide_two_tier_cate and (not is_bin) and (not is_rmst):
            return _fit_wide_view_balanced_gibbs(
                P_r[:, 1:],
                C_sub[:, 1:],
                rc_sub,
                wp_sub,
                active_c,
                non_wide_temp_mult=4.0,
                shrunk_proper=True,
            )
        if use_wide_two_tier_cate:
            P_act = P_r[:, 1:]
            wp_sum_s = max(float(np.sum(wp_sub)), 1e-12)
            l0_s = float(np.sum(wp_sub * (rc_sub * rc_sub))) / wp_sum_s
            cov_s = (wp_sub * rc_sub) @ P_act
            w_out = np.zeros(len(active_c) + 1, dtype=np.float64)
            if l0_s > 1e-18 and float(np.max(cov_s)) > 1e-12 * l0_s * wp_sum_s:
                w_out[1:] = _solve_simplex_mse(
                    P_act, rc_sub, sample_weight=wp_sub, l2_reg=l2_c
                )
            else:
                w_out[0] = 1.0
            return w_out
        return _solve_simplex_mse(P_r, rc_sub, sample_weight=wp_sub, l2_reg=l2_c, penalize_mask=pen_mask)

    if active_c:
        if v34_hardened and d_in_nested_v34 is not None and delta_in_v34 is not None:
            d_in_nested = d_in_nested_v34
            delta_in = delta_in_v34
        else:
            # Inner-nested CATE direction inside tr for unbiased inner EB shrinkage
            d_in_nested = np.full(n_tr, np.nan, dtype=np.float64)
            C_in_full = np.column_stack([np.zeros(n_tr, dtype=np.float64)] + [c_in_base[nm] for nm in active_c])
            for m in uniq_in:
                itr_m, iva_m = in_folds != m, in_folds == m
                wm = _fit_cate_simplex(itr_m)
                d_in_nested[iva_m] = C_in_full[iva_m] @ wm
            d_in_nested -= float(np.mean(d_in_nested))

        w_cate_k = _fit_cate_simplex(np.ones(n_tr, dtype=bool))
        C_va_full = np.column_stack([np.zeros(n_va, dtype=np.float64)] + [c_ref[nm][0] for nm in active_c])
        C_q_full = np.column_stack([np.zeros(n_q, dtype=np.float64)] + [c_ref[nm][1] for nm in active_c])
        d_va_raw = C_va_full @ w_cate_k
        d_q_raw = _row_indep_matvec(C_q_full, w_cate_k)

        # Pure convex-simplex CATE direction strictly from tr (null_anchor in simplex
        # provides fold-local shrinkage; full-n outer-OOF deployed-rule selection provides
        # the exact attenuation gate — zero double/triple shrinkage and zero 1/sd explosion!)
        d_in_for_eb = d_in_nested - float(np.mean(d_in_nested))
        u_in = W_in * d_in_for_eb
        s_i = w_prec_in * r_const_in * u_in
        s_c = s_i - float(np.mean(s_i))
        s2s = float(np.sum(s_c * s_c))
        sd_d_in = float(np.std(d_in_for_eb))
        t_het_in = float(np.sum(s_i)) / math.sqrt(s2s) if (s2s > 1e-16 and sd_d_in > 1e-8) else 0.0
        # Physical amplitude ceiling strictly from tr (never touches va statistics!)
        max_sd = 0.45 if is_bnd else max(2.5 * _robust_spread(r_const_in), 1.5)
        if has_wide_2tier_k:
            # Avoid discontinuous per-fold zeroing (g_eb=0 on 1/5 folds inflates fold variance);
            # rely on full-n outer-OOF gate + physical amplitude ceiling strictly from tr.
            gamma_eb_in = (
                (min(1.0, max_sd / max(sd_d_in, 1e-8)) if sd_d_in > 1e-8 else 1.0)
                if float(np.sum(w_cate_k[1:])) > 1e-6
                else 0.0
            )
        else:
            gamma_eb_in = min(1.0, max_sd / max(sd_d_in, 1e-8)) if t_het_in > 0.0 else 0.0

        if not (v34_hardened and delta_in_v34 is not None):
            delta_in = gamma_eb_in * d_in_nested
        delta_va_s = gamma_eb_in * d_va_raw
        delta_q_s = gamma_eb_in * d_q_raw
        cate_w_dict = {"null_anchor": float(w_cate_k[0])}
        for nm in c_names:
            cate_w_dict[nm] = 0.0
        for j, nm in enumerate(active_c):
            cate_w_dict[nm] = float(w_cate_k[j + 1])
    else:
        t_het_in, gamma_eb_in = 0.0, 0.0
        delta_in = np.zeros(n_tr, dtype=np.float64)
        delta_va_s = np.zeros(n_va, dtype=np.float64)
        delta_q_s = np.zeros(n_q, dtype=np.float64)
        cate_w_dict = {"null_anchor": 1.0, **{nm: 0.0 for nm in c_names}}

    # 6. Complete Deployed Arm Rules strictly inside tr:
    #    (a) Separately fitted constant-effect midpoint path (alpha == 0.0)
    #    (b) Separately fitted heterogeneous midpoint path (alpha > 0.0)
    tau_const_tr = np.full(n_tr, ate_in, dtype=np.float64)
    tau_const_va = np.full(n_va, ate_in, dtype=np.float64)
    tau_const_q = np.full(n_q, ate_in, dtype=np.float64)
    if v34_hardened and stage5_mj:
        tau_const_tr_oof = np.full(n_tr, ate_in, dtype=np.float64)
        for mi, info in stage5_mj.items():
            tau_const_tr_oof[info["iva"]] = info["ate_raw"] / y_scale_k

        def _inner_ym_const_fn(m_f: int, itr_idx: np.ndarray) -> tuple[np.ndarray, float, float]:
            info = stage5_mj[int(m_f)]
            ate_raw_m = info["ate_raw"]
            tau_raw_m = np.full(len(itr_idx), np.clip(ate_raw_m, -0.96, 0.96) if is_bnd else ate_raw_m, dtype=np.float64)
            ym_raw_m = info["ye_raw"] - (A_tr[itr_idx] - 0.5) * tau_raw_m
            return ym_raw_m, float(y_loc_k), float(y_scale_k)

        def _inner_ym_het_fn(m_f: int, itr_idx: np.ndarray) -> tuple[np.ndarray, float, float]:
            info = stage5_mj[int(m_f)]
            d_raw_m = delta_itr_raw_by_fold.get(int(m_f), np.zeros(len(itr_idx), dtype=np.float64))
            tau_raw_m = info["ate_raw"] + d_raw_m
            if is_bnd:
                tau_raw_m = np.clip(tau_raw_m, -0.96, 0.96)
            ym_raw_m = info["ye_raw"] - (A_tr[itr_idx] - 0.5) * tau_raw_m
            return ym_raw_m, float(y_loc_k), float(y_scale_k)

        def _inner_arm_mid_raw_fn(m_f: int, itr_idx: np.ndarray) -> np.ndarray:
            info = stage5_mj[int(m_f)]
            return 0.5 * (info["mu0_s"] + info["mu1_s"]) * info["sc_m"] + info["loc_m"]

        def _inner_sub_ym_arm_fn(
            m_f: int,
            itr_idx: np.ndarray,
            sf_v: int,
            s_tr: np.ndarray,
            s_va: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray] | None:
            """Strictly s_tr-only transformed outcome & arm midpoint for Stage 6 (EXACT 0.0 s_va contact!)."""
            s_tr_glob = np.asarray(itr_idx[s_tr], dtype=np.int64)
            s_va_glob = np.asarray(itr_idx[s_va], dtype=np.int64)
            key_c = (int(m_f), s_tr_glob.tobytes(), s_va_glob.tobytes())
            if key_c in sub_nuis_cache:
                sn_u, mu0_sva_u, mu1_sva_u = sub_nuis_cache[key_c]
            elif len(uniq_in) == 3 and int(in_folds[s_tr_glob[0]]) in sub_single_cache:
                ai_s = int(in_folds[s_tr_glob[0]])
                _, oth_s, _, _, sn_u = sub_single_cache[ai_s]
                pos_sva = np.searchsorted(oth_s, s_va_glob)
                mu0_sva_u = sn_u["mu0_va"][pos_sva]
                mu1_sva_u = sn_u["mu1_va"][pos_sva]
            elif _fit_subfold_str_nuisances_ref is not None:
                if min(int(np.sum(A_tr[s_tr_glob] < 0.5)), int(np.sum(A_tr[s_tr_glob] >= 0.5))) < 2:
                    return None
                bf_src_sub = bf_tr_base if bf_tr_base is not None else bf_tr
                bf_s_tr, bf_s_va = _subpair(bf_src_sub, s_tr_glob, s_va_glob)
                sn_u = _fit_subfold_str_nuisances_ref(
                    s_tr_glob,
                    s_va_glob,
                    bf_s_tr,
                    bf_s_va,
                    run_seed=seed + 541 + fold_k * 23 + int(m_f) * 11 + int(sf_v) * 3,
                    lbl_prefix=f"fold{fold_k}_in{int(m_f)}_s6sub{int(sf_v)}",
                )
                mu0_sva_u = sn_u["mu0_va"]
                mu1_sva_u = sn_u["mu1_va"]
                sub_nuis_cache[key_c] = (sn_u, mu0_sva_u, mu1_sva_u)
            else:
                return None
            ye_s_tr_raw = np.asarray(sn_u["Y_s"], dtype=np.float64) * float(sn_u["sc_s"]) + float(sn_u["loc_s"])
            ate_s_tr_raw = float(np.mean(sn_u["phi_dr"])) * float(sn_u["sc_s"])
            tau_s_tr_scalar = float(np.clip(ate_s_tr_raw, -0.96, 0.96)) if is_bnd else ate_s_tr_raw
            ym_s_tr_raw = ye_s_tr_raw - (A_tr[s_tr_glob] - 0.5) * tau_s_tr_scalar
            arm_mid_sva_raw = 0.5 * (mu0_sva_u + mu1_sva_u) * float(sn_u["sc_s"]) + float(sn_u["loc_s"])
            return ym_s_tr_raw, arm_mid_sva_raw
    else:
        tau_const_tr_oof = tau_const_tr
        _inner_ym_const_fn = None
        _inner_ym_het_fn = None
        _inner_arm_mid_raw_fn = None
        _inner_sub_ym_arm_fn = None

    extra_mid_cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
    extra_mid_mj_raw: dict[str, dict[int, np.ndarray]] | None = None
    if mil_sl_active and mil_tr_p is not None and mil_va_p is not None and mil_q_p is not None:
        bm_in = (mil_tr_p["mid"] - y_loc_k) / y_scale_k if ((not is_bin) and (not is_rmst)) else mil_tr_p["mid"]
        bm_va = (mil_va_p["mid"] - y_loc_k) / y_scale_k if ((not is_bin) and (not is_rmst)) else mil_va_p["mid"]
        bm_q = (mil_q_p["mid"] - y_loc_k) / y_scale_k if ((not is_bin) and (not is_rmst)) else mil_q_p["mid"]
        extra_mid_cands = {"b_mil": (bm_in, bm_va, bm_q)}
        extra_mid_mj_raw = {"b_mil": {int(u): mil_in_p[int(u)][0]["mid"] for u in uniq_in if int(u) in mil_in_p}}

    recal_diag_0: dict[str, Any] = {}
    recal_diag_1: dict[str, Any] = {}
    recal_maps: list[Callable[[np.ndarray], np.ndarray]] = []
    calibration_target_raw: np.ndarray | None = None
    initial_midpoints_raw = None
    if crossfit_aux and continuous_midpoint_recal and not is_bnd:
        # Keep the full-training transformed response for the final refit.
        # Each map's held-out loss uses the ATE estimated without that fold.
        calibration_target_raw = Y_tr_raw.astype(np.float64, copy=True)
        for info in stage5_mj.values():
            iva = info["iva"]
            calibration_target_raw[iva] -= (A_tr[iva] - 0.5) * info["ate_raw"]
        initial_midpoints_raw = {"b_arm_mid": 0.5 * (mu0_in_raw + mu1_in_raw)}
        if extra_mid_cands and mil_tr_p is not None:
            initial_midpoints_raw["b_mil"] = mil_tr_p["mid"]
    stage6_sub_splits = mil_inner_sub_splits if mil_sl_active else (stage5_sub_splits if stage5_sub_splits else None)
    if outcome_type == "binary" and use_arm_calibration:
        # Round 9 binary fixed midpoint: use the Stage-3/3b stacked & calibrated logistic arm
        # midpoint directly (avoiding unclipped MSE regression on binary pseudo-outcomes and
        # ensuring exact model identity between b0_in, b0_va, and b0_q for Stage B calibration
        # & moment matching; strictly I_m-decoupled and exact A <-> 1-A swap symmetric).
        b0_in = np.clip(0.5 * (mu0_in + mu1_in), 1e-4, 1.0 - 1e-4)
        b0_va = np.clip(0.5 * (mu0_va_s + mu1_va_s), 1e-4, 1.0 - 1e-4)
        b0_q = np.clip(0.5 * (mu0_q_s + mu1_q_s), 1e-4, 1.0 - 1e-4)
    else:
        b0_in, b0_va, b0_q = _fit_pooled_midpoint_inside_tr(
            bf_tr, bf_va, bf_q, A_tr, Y_in_eff,
            mu0_in, mu1_in, mu0_va_s, mu1_va_s, mu0_q_s, mu1_q_s,
            tau_const_tr_oof, in_folds, outcome_type=outcome_type, mode=mode, seed=seed + 809 + fold_k * 29,
            continuous_recal=continuous_midpoint_recal, nonneg_linear_slope=nonneg_linear_recal,
            recal_diag=recal_diag_0, recal_map_out=recal_maps, v33_deep=v33_deep,
            inner_bundle_fn=_get_inner_bundles,
            inner_ym_fn=_inner_ym_const_fn,
            tau_refit=tau_const_tr,
            v34_nested_b_in=bool(v34_hardened and _inner_arm_mid_raw_fn is not None),
            inner_arm_mid_fn=_inner_arm_mid_raw_fn,
            A_tr_int_nested=A_tr_int,
            extra_mid_cands=extra_mid_cands,
            extra_mid_mj_raw=extra_mid_mj_raw,
            single_bundle_fn=_get_single_bundles, subpair_fn=_subpair,
            base_bundle_tr=bf_tr_base,
            inner_sub_splits=stage6_sub_splits,
            inner_sub_ym_arm_fn=_inner_sub_ym_arm_fn,
            calibration_target_raw=calibration_target_raw,
            initial_midpoints_raw=initial_midpoints_raw,
            relative_continuous=v35_enhanced and not is_bnd,
            use_r9_nonlinear_screen=use_r9_nonlinear_screen,
        )

    if v35_enhanced:
        has_het_dir = _has_refitted_direction_v35(delta_in, gamma_eb_in, cate_w_dict, c_in_base)
    elif tr_only_het_activation:
        has_het_dir = float(np.std(delta_in)) > 1e-8
    else:
        has_het_dir = float(np.std(delta_in)) > 1e-8 and float(np.std(delta_va_s)) > 1e-8

    if v33_deep:
        # V3.3 Fixed-Midpoint Gate + Exact Constant-Contrast Projection:
        # Hold the SINGLE calibrated prognostic midpoint (bc0) fixed across alpha=0 and ALL alpha>0
        # so a midpoint improvement can NEVER trigger the CATE gate under a constant effect!
        if outcome_type == "binary" and use_arm_calibration:
            bc0_in, bc0_va, bc0_q, bin_mid_diag = _calibrate_binary_midpoint_r9(
                b0_in, b0_va, b0_q, tau_const_tr, A_tr, Y_in_eff, e_in, in_folds, constant_contrast=True
            )
            arm_cal_diag_k["binary_midpoint"] = bin_mid_diag
        elif outcome_type == "binary":
            bc0_in, bc0_va, bc0_q = _calibrate_binary_midpoint_once(
                b0_in, b0_va, b0_q, tau_const_tr, A_tr, Y_in_eff, e_in
            )
        elif outcome_type == "rmst" and use_arm_calibration:
            bc0_in, bc0_va, bc0_q, rmst_mid_diag = calibrate_rmst_midpoint_once(
                b0_in, b0_va, b0_q, tau_const_tr, A_tr, Y_in_eff, e_in, in_folds
            )
            arm_cal_diag_k["rmst_midpoint"] = rmst_mid_diag
        elif (not is_bnd) and use_arm_calibration:
            bc0_in, bc0_va, bc0_q, cont_mid_diag = calibrate_continuous_midpoint_once(
                b0_in, b0_va, b0_q, tau_const_tr, A_tr, Y_in_eff, e_in, in_folds
            )
            arm_cal_diag_k["continuous_midpoint"] = cont_mid_diag
        else:
            bc0_in, bc0_va, bc0_q = b0_in, b0_va, b0_q
        recal_diag_1.update({"chosen": "fixed_const_midpoint"})
        deployed_va: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        deployed_q: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for alpha in alpha_grid:
            if alpha <= 0.0 or not has_het_dir:
                m0v, m1v, m0q, m1q = _reconstruct_deployed_arms_fold(
                    bc0_in, bc0_va, bc0_q, tau_const_tr, tau_const_va, tau_const_q,
                    A_tr, Y_in_eff, e_in, psi0_in, psi1_in, outcome_type=outcome_type,
                    force_constant_contrast=True, skip_binary_recal=True,
                )
            else:
                mid = (bc0_in, bc0_va, bc0_q)
                if use_residual_midpoint and not is_rmst:
                    # Vary the contrast holding the predicted observational
                    # mean fixed before standardizing marginal arm means.
                    mid = _residual_midpoints(
                        mid, (delta_in, delta_va_s, delta_q_s), (e_in, e_va, e_q), alpha
                    )
                m0v, m1v, m0q, m1q = _reconstruct_deployed_arms_fold(
                    *mid,
                    ate_in + alpha * delta_in,
                    ate_in + alpha * delta_va_s,
                    ate_in + alpha * delta_q_s,
                    A_tr, Y_in_eff, e_in, psi0_in, psi1_in, outcome_type=outcome_type,
                    force_constant_contrast=False, skip_binary_recal=True,
                    midpoint_preserving_proj=v34_hardened,
                    use_logit_moment_proj=bool(use_arm_calibration and is_rmst),
                    use_deployed_arm_cal=False,
                    arm_cal_in_folds=in_folds if use_arm_calibration else None,
                    arm_cal_weights0=w0_cal_ref_k,
                    arm_cal_weights1=w1_cal_ref_k,
                )
            deployed_va[alpha] = (m0v * y_scale_k + y_loc_k, m1v * y_scale_k + y_loc_k)
            deployed_q[alpha] = (m0q * y_scale_k + y_loc_k, m1q * y_scale_k + y_loc_k)
    else:
        if has_het_dir:
            b1_in, b1_va, b1_q = _fit_pooled_midpoint_inside_tr(
                bf_tr, bf_va, bf_q, A_tr, Y_in_eff,
                mu0_in, mu1_in, mu0_va_s, mu1_va_s, mu0_q_s, mu1_q_s,
                tau_const_tr_oof + delta_in, in_folds, outcome_type=outcome_type, mode=mode, seed=seed + 853 + fold_k * 29,
                continuous_recal=continuous_midpoint_recal, nonneg_linear_slope=nonneg_linear_recal,
                recal_diag=recal_diag_1, recal_map=recal_maps[0] if recal_maps else None,
                inner_bundle_fn=_get_inner_bundles,
                inner_ym_fn=_inner_ym_het_fn,
                tau_refit=ate_in + delta_in,
                v34_nested_b_in=bool(v34_hardened and _inner_arm_mid_raw_fn is not None),
                inner_arm_mid_fn=_inner_arm_mid_raw_fn,
                A_tr_int_nested=A_tr_int,
                extra_mid_cands=extra_mid_cands,
                extra_mid_mj_raw=extra_mid_mj_raw,
                single_bundle_fn=_get_single_bundles, subpair_fn=_subpair,
                base_bundle_tr=bf_tr_base,
                inner_sub_splits=stage6_sub_splits,
                inner_sub_ym_arm_fn=_inner_sub_ym_arm_fn,
            )
        else:
            b1_in, b1_va, b1_q = b0_in, b0_va, b0_q

        deployed_va = {}
        deployed_q = {}
        for alpha in alpha_grid:
            if alpha <= 0.0 or not has_het_dir:
                m0v, m1v, m0q, m1q = _reconstruct_deployed_arms_fold(
                    b0_in, b0_va, b0_q, tau_const_tr, tau_const_va, tau_const_q,
                    A_tr, Y_in_eff, e_in, psi0_in, psi1_in, outcome_type=outcome_type,
                )
            else:
                w_b = min(1.0, float(alpha))
                ba_in = (1.0 - w_b) * b0_in + w_b * b1_in
                ba_va = (1.0 - w_b) * b0_va + w_b * b1_va
                ba_q = (1.0 - w_b) * b0_q + w_b * b1_q
                m0v, m1v, m0q, m1q = _reconstruct_deployed_arms_fold(
                    ba_in, ba_va, ba_q,
                    ate_in + alpha * delta_in,
                    ate_in + alpha * delta_va_s,
                    ate_in + alpha * delta_q_s,
                    A_tr, Y_in_eff, e_in, psi0_in, psi1_in, outcome_type=outcome_type,
                )
            # Unscale back to original outcome units (for continuous; no-op for binary/normalized RMST)
            deployed_va[alpha] = (m0v * y_scale_k + y_loc_k, m1v * y_scale_k + y_loc_k)
            deployed_q[alpha] = (m0q * y_scale_k + y_loc_k, m1q * y_scale_k + y_loc_k)

    # Unscale all returned predictions to original units before leaving fold k!
    cate_va_unscaled = {nm: c_ref[nm][0] * y_scale_k for nm in c_names}
    cate_q_unscaled = {nm: (c_ref[nm][1] * y_scale_k if c_ref[nm][1] is not None else np.zeros(n_q)) for nm in c_names}
    prop_w_dict = {nm: float(w_e_k[j]) for j, nm in enumerate(e_names)}
    if not is_rmst:
        m0_w_dict = {nm: float(w_m0_k[j]) for j, nm in enumerate(m_names)}
        m1_w_dict = {nm: float(w_m1_k[j]) for j, nm in enumerate(m_names)}
    else:
        m0_w_dict, m1_w_dict = {}, {}
    # Independently record the blocks received by the actual model fits.
    # A requested mode and an emitted nonzero column are different claims.
    attached = {}
    for block in ("encounter", "manual"):
        names = tuple(bf_tr.feature_names.get(block, ()))
        for bundle in (bf_tr, bf_va, bf_q):
            arr = bundle.blocks.get(block)
            if (0 if arr is None else arr.shape[1]) != len(names) or tuple(bundle.feature_names.get(block, ())) != names:
                raise ValueError(f"Mismatched {block} blocks on validation or query")
        attached[block] = len(names)
    encounter_names = bf_tr.feature_names.get("encounter", ())
    tiers = {
        tier: sum(nm.startswith(f"encounter__{tier}__") for nm in encounter_names)
        for tier in ("presence", "bag", "sequence")
    }
    if sum(tiers.values()) != attached["encounter"]:
        raise ValueError("Unclassified encounter features")
    cate_bag_var_va_k: np.ndarray | None = None
    if compute_kv_bag_va and len(d_va_sub_raw_by_fold) >= 2:
        m_sub = len(d_va_sub_raw_by_fold)
        k_out = max(int(n_outer_folds), 2)
        d_sub_mat = np.vstack([d_va_sub_raw_by_fold[mi] for mi in sorted(d_va_sub_raw_by_fold)])
        if np.all(np.isfinite(d_sub_mat)):
            # Exact Krogh-Vedelsby (1995) K-fold bagging ambiguity factor (K - 1) / K
            # applied to the strictly tr-only held-out inner-fold sample variance (ddof=1).
            comb_ratio = float(k_out - 1) / float(k_out)
            cate_bag_var_va_k = comb_ratio * np.var(d_sub_mat, axis=0, ddof=1)
    return _OuterFoldResult(
        attached_widths=attached,
        attached_encounter_tiers=tiers,
        inner_encounter_maps=encounter_inner.fitted_maps if encounter_inner is not None else 0,
        inner_encounter_widths=encounter_inner.widths if encounter_inner is not None else (),
        e_va=e_va,
        e_q=e_q,
        e_va_raw=e_va_unclipped,
        mu0_va=mu0_va_s * y_scale_k + y_loc_k,
        mu1_va=mu1_va_s * y_scale_k + y_loc_k,
        mu0_q=mu0_q_s * y_scale_k + y_loc_k,
        mu1_q=mu1_q_s * y_scale_k + y_loc_k,
        cate_experts_va=cate_va_unscaled,
        cate_experts_q=cate_q_unscaled,
        delta_va=delta_va_s * y_scale_k,
        delta_q=delta_q_s * y_scale_k,
        deployed_va=deployed_va,
        deployed_q=deployed_q,
        cate_weights=cate_w_dict,
        gamma_eb_in=gamma_eb_in,
        t_het_in=t_het_in,
        eta_clip_k=eta_clip_k,
        rmst_models=rmst_models_k,
        fallbacks=fallbacks,
        midpoint_recal=(
            {"const_path": recal_diag_0, "het_path": recal_diag_1} if continuous_midpoint_recal else {}
        ),
        prop_weights=prop_w_dict,
        outcome_arm0_weights=m0_w_dict,
        outcome_arm1_weights=m1_w_dict,
        mil_sl_active=bool(mil_sl_active),
        alpha0_va=alpha0_va_k,
        alpha1_va=alpha1_va_k,
        riesz_weights_arm0=riesz_w0_k,
        riesz_weights_arm1=riesz_w1_k,
        riesz_ess_arm0=riesz_ess0_k,
        riesz_ess_arm1=riesz_ess1_k,
        phrase_basis=phrase_basis,
        arm_cal_diag=arm_cal_diag_k,
        cate_bag_var_va=cate_bag_var_va_k,
    )


_ORIG_FIT_OUTER_FOLD_UNIVERSE = _fit_outer_fold_universe


def _init_outer_fold_worker() -> None:
    """Pin single-threaded BLAS/OpenMP/PyTorch inside spawned outer-fold workers."""
    for env_k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = "1"
    try:
        import torch as _torch_w

        _torch_w.set_num_threads(1)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits as _tp_limits

        _tp_limits(limits=1)
    except Exception:
        pass


def _worker_startup_probe() -> bool:
    """Minimal picklable probe verifying spawned worker processes can start cleanly."""
    return True


def _run_outer_fold_worker(fold_kwargs: dict[str, Any]) -> _OuterFoldResult:
    """Top-level picklable entrypoint executing one hermetically sealed outer fold."""
    return _ORIG_FIT_OUTER_FOLD_UNIVERSE(**fold_kwargs)


def _execute_outer_fold_universes(
    fold_kwargs_list: list[dict[str, Any]],
    *,
    n_fold_jobs: int,
) -> tuple[list[_OuterFoldResult], str, str | None]:
    """Execute independent outer folds sequentially or in spawned processes with exact ordering.

    Never falls back to shared-memory threads (which race on PyTorch global RNG/threads).
    Distinguishes ProcessPoolExecutor startup failures (cleanly falling back to deterministic
    sequential execution with an explicit logged reason) from exceptions raised inside a fold
    fit (which propagate unmodified).
    """
    K = len(fold_kwargs_list)
    eff_jobs = max(1, min(int(n_fold_jobs), K))
    if eff_jobs <= 1 or _fit_outer_fold_universe is not _ORIG_FIT_OUTER_FOLD_UNIVERSE:
        return [_fit_outer_fold_universe(**kw) for kw in fold_kwargs_list], "sequential", None

    thread_env_keys = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    saved_env = {k: os.environ.get(k) for k in thread_env_keys}
    pool: ProcessPoolExecutor | None = None
    fallback_reason: str | None = None
    try:
        for k in thread_env_keys:
            os.environ[k] = "1"
        ctx = mp.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=eff_jobs,
            mp_context=ctx,
            initializer=_init_outer_fold_worker,
        )
        # Verify worker boot strictly inside startup guard so fold execution errors are never masked
        pool.submit(_worker_startup_probe).result()
    except (OSError, PermissionError, RuntimeError) as exc:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
            pool = None
        fallback_reason = f"{type(exc).__name__}: {exc}"

    try:
        if pool is not None:
            with pool:
                results = list(pool.map(_run_outer_fold_worker, fold_kwargs_list))
            return results, "process_spawn", None
        return (
            [_fit_outer_fold_universe(**kw) for kw in fold_kwargs_list],
            "sequential_fallback",
            fallback_reason,
        )
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# ---------------------------------------------------------------------------
# 10. Base Outside-In Engine & Public Estimators
# ---------------------------------------------------------------------------


class _OutsideInCausalPipelineBase:
    """Shared strictly outside-in nested cross-fitting driver for V3 & NestedSmallBaseline."""

    name: str = "outside_in_base"
    _mode: str = "small"
    _alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    # V3.1 switches (default OFF -> NestedSmallBaseline / V3 are bit-for-bit identical to 1d0a2da)
    _continuous_midpoint_recal: bool = False
    # V3.2 hardening switches (default OFF -> SmallB / V3 / V3.1 are bit-for-bit identical to 7609efd)
    _v32_hardened: bool = False
    # V3.3 deep structural switches (default OFF -> SmallB / V3 / V3.1 / V3.2 are bit-for-bit identical to e3bb9335)
    _v33_deep: bool = False
    # V3.4 structural fixes (default OFF -> SmallB / V3 / V3.1 / V3.2 / V3.3 are bit-for-bit identical to 79ab6f45)
    _v34_hardened: bool = False
    # V3.5 note pooling + unweighted orthogonal R-loss guard + exact alpha==0 flatness (V3..V3.4 bit-for-bit preserved)
    _v35_enhanced: bool = False

    def _oof_gate_margin(self, n_ctx: int) -> float:
        """Outer-OOF deployed-rule gate margin (V3: fixed ``oof_select_z_margin``)."""
        return self.oof_select_z_margin

    def _prepare_neural_numeric_cache(self, study: FactualStudy) -> Any | None:
        """Opt-in Stage 1 neural numeric cache (None on SmallB / V3 / V3.1)."""
        return None

    def _v32_extra_fields(
        self,
        num_cache: Any | None,
        fold_clusters: Sequence[int],
        fold_coverages: Sequence[float],
        fold_cols: Sequence[int],
        gate_margin: float,
        *,
        abstained: bool = False,
        abstention_reason: str | None = None,
        alpha_open: bool = False,
        cate_nonflat_after_proj: bool = False,
        tmle_boundary_infeasible: bool = False,
    ) -> dict[str, Any]:
        """Opt-in V3.2 provenance fields (empty on SmallB / V3 / V3.1)."""
        return {}

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = False,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float = 0.75,
        n_fold_jobs: int = 1,
    ) -> None:
        self.n_folds = max(2, int(n_folds))
        self.use_neural_text = bool(use_neural_text)
        self.note_embedder = note_embedder
        self.neural_device = str(neural_device)
        self.rmst_n_bins = max(8, int(rmst_n_bins))
        self.cf_trees = max(40, int(cf_trees))
        self.oof_select_z_margin = float(oof_select_z_margin)
        self.n_fold_jobs = max(1, int(n_fold_jobs))
        self._cached_embedder: Any | None = None
        self._cached_support_embedder: Any | None = None

    def _resolve_support_note_embedder(self, study: FactualStudy) -> Any | None:
        """Resolve label-free RMST support embedder strictly independent of MIL/NumKM/SPLADE (D22-3)."""
        has_notes = study.histories_ctx is not None and any(len(h.notes) > 0 for h in study.histories_ctx)
        if not has_notes:
            return None
        if self.note_embedder is not None:
            return self.note_embedder
        if not self.use_neural_text:
            return None
        if self._cached_embedder is not None:
            return self._cached_embedder
        if self._cached_support_embedder is not None:
            return self._cached_support_embedder
        try:
            import torch
            from oci.swarm_pipeline.neural_text import (
                DEFAULT_CLINICAL_ENCODER_PATH,
                FrozenClinicalNoteEmbedder,
            )

            model_path = str(DEFAULT_CLINICAL_ENCODER_PATH)
            if not Path(model_path).exists():
                return None
            if self.neural_device == "auto" and not bool(torch.cuda.is_available()):
                n_uniq = len({nt.text for h in (study.histories_ctx or ()) for nt in h.notes})
                if n_uniq > 64:
                    return None
            self._cached_support_embedder = FrozenClinicalNoteEmbedder(
                model_name_or_path="tinyoncbert",
                pooling=str(getattr(self, "note_pooling", "mean")),  # type: ignore[arg-type]
                chunk_pooling=str(getattr(self, "note_chunk_pooling", "max")),  # type: ignore[arg-type]
                patient_pooling=str(getattr(self, "note_patient_pooling", "mean_max")),  # type: ignore[arg-type]
                max_length=int(getattr(self, "note_max_length", 256)),
                max_chunks_per_note=int(getattr(self, "note_max_chunks_per_note", 16)),
                chunk_overlap=int(getattr(self, "note_chunk_overlap", 24)),
                semantic_mean_dim=32,
                semantic_max_dim=24,
                semantic_recency_dim=16,
                drift_svd_dim=16,
                novel_svd_dim=12,
                enable_positional_chunk_pooling=bool(getattr(self, "use_long_note_pos_pooling", False)),
                use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                device=self.neural_device,
                semantic_block_name="text_embed_sem",
                drift_block_name="text_embed_drift",
                release_model_after_encode=False,
                use_global_cache=True,
            )
            return self._cached_support_embedder
        except Exception:
            return None

    def _resolve_note_embedder_with_provenance(self, study: FactualStudy) -> _NeuralResolution:
        """Resolve optional neural note embedder with explicit provenance & zero silent fallbacks."""
        has_notes = study.histories_ctx is not None and any(len(h.notes) > 0 for h in study.histories_ctx)
        if not has_notes:
            return _NeuralResolution(
                embedder=None,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason="no_notes_in_study",
            )
        if self.note_embedder is not None:
            m_path = getattr(self.note_embedder, "model_name_or_path", "custom_callable")
            dev_u = getattr(self.note_embedder, "device", "custom_callable")
            fp = getattr(self.note_embedder, "encoder_fingerprint", None)
            sha = _compute_model_dir_sha256(m_path) if isinstance(m_path, (str, Path)) and m_path != "custom_callable" else None
            return _NeuralResolution(
                embedder=self.note_embedder,
                active=True,
                model_path=str(m_path),
                weights_sha256=sha,
                device_used=str(dev_u),
                fallback_reason=None,
                encoder_fingerprint=fp,
            )
        if not self.use_neural_text or (
            bool(getattr(self, "use_neural_mil", False))
            and bool(getattr(self, "mil_replace_note_embedder", True))
        ):
            return _NeuralResolution(
                embedder=None,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason=(
                    "replaced_by_neural_mil"
                    if (
                        self.use_neural_text
                        and bool(getattr(self, "use_neural_mil", False))
                        and bool(getattr(self, "mil_replace_note_embedder", True))
                    )
                    else "disabled_by_config"
                ),
            )

        try:
            import torch
            from oci.swarm_pipeline.neural_text import (
                DEFAULT_CLINICAL_ENCODER_PATH,
                FrozenClinicalNoteEmbedder,
            )

            model_path = str(DEFAULT_CLINICAL_ENCODER_PATH)
            if not Path(model_path).exists():
                return _NeuralResolution(
                    embedder=None,
                    active=False,
                    model_path=model_path,
                    weights_sha256=None,
                    device_used=None,
                    fallback_reason=f"model_path_missing:{model_path}",
                )
            cuda_avail = bool(torch.cuda.is_available())
            if self.neural_device == "auto" and not cuda_avail:
                n_uniq = len({nt.text for h in (study.histories_ctx or ()) for nt in h.notes})
                if n_uniq > 64:
                    return _NeuralResolution(
                        embedder=None,
                        active=False,
                        model_path=model_path,
                        weights_sha256=_compute_model_dir_sha256(model_path),
                        device_used=None,
                        fallback_reason=f"cpu_note_budget_exceeded:{n_uniq}",
                    )
            if self._cached_embedder is None:
                if self._v35_enhanced:
                    self._cached_embedder = FrozenClinicalNoteEmbedder(
                        model_name_or_path="tinyoncbert",
                        pooling=str(getattr(self, "note_pooling", "mean")),  # type: ignore[arg-type]
                        chunk_pooling=str(getattr(self, "note_chunk_pooling", "max")),  # type: ignore[arg-type]
                        patient_pooling=str(getattr(self, "note_patient_pooling", "mean_max")),  # type: ignore[arg-type]
                        max_length=int(getattr(self, "note_max_length", 256)),
                        max_chunks_per_note=int(getattr(self, "note_max_chunks_per_note", 16)),
                        chunk_overlap=int(getattr(self, "note_chunk_overlap", 24)),
                        semantic_mean_dim=32,
                        semantic_max_dim=24,
                        semantic_recency_dim=16,
                        drift_svd_dim=16,
                        novel_svd_dim=12,
                        enable_positional_chunk_pooling=bool(getattr(self, "use_long_note_pos_pooling", False)),
                        use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                        device=self.neural_device,
                        semantic_block_name="text_embed_sem",
                        drift_block_name="text_embed_drift",
                        release_model_after_encode=False,
                        use_global_cache=True,
                    )
                else:
                    self._cached_embedder = FrozenClinicalNoteEmbedder(
                        model_name_or_path="tinyoncbert",
                        device=self.neural_device,
                        semantic_block_name="text_embed_sem",
                        drift_block_name="text_embed_drift",
                        release_model_after_encode=False,
                        use_global_cache=True,
                    )
            dev_resolved = self._cached_embedder._resolve_torch_device_and_dtype(torch)[0]
            return _NeuralResolution(
                embedder=self._cached_embedder,
                active=True,
                model_path=model_path,
                weights_sha256=_compute_model_dir_sha256(model_path),
                device_used=str(dev_resolved),
                fallback_reason=None,
                encoder_fingerprint=self._cached_embedder.encoder_fingerprint,
            )
        except Exception as exc:
            return _NeuralResolution(
                embedder=None,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason=f"load_error:{type(exc).__name__}:{exc}",
            )

    def _r9_default_diag_extra(
        self,
        n_q: int,
        *,
        use_mil: bool = False,
        prop_w: Mapping[str, float] | None = None,
        arm0_w: Mapping[str, float] | None = None,
        arm1_w: Mapping[str, float] | None = None,
        cate_w: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Canonical M1i P1-D09 deterministic diagnostic & capture-state defaults for strict digest_v2."""
        def _mil_sum(wdict: Mapping[str, float] | None) -> tuple[float | None, bool]:
            if (not use_mil) or (not isinstance(wdict, Mapping)) or len(wdict) == 0:
                return None, False
            return float(sum(float(v) for k, v in wdict.items() if "mil" in str(k).lower())), True

        pw, pe = _mil_sum(prop_w)
        a0w, a0e = _mil_sum(arm0_w)
        a1w, a1e = _mil_sum(arm1_w)
        cw, ce = _mil_sum(cate_w)
        return {
            "oof_selection": None,
            "prop_weights": None,
            "outcome_arm0_weights": None,
            "outcome_arm1_weights": None,
            "cate_weights": None,
            "riesz_weights_arm0": None,
            "riesz_weights_arm1": None,
            "neural_text_active": False,
            "neural_numeric_active": False,
            "n_text_num_neural_cols_mean": 0.0,
            "sentence_nystrom_active": False,
            "balance_max_smd": None,
            "propensity_clip_rate": None,
            "riesz_ess_arm0": None,
            "riesz_ess_arm1": None,
            "riesz_balance_residual_arm0": None,
            "riesz_balance_residual_arm1": None,
            "riesz_sum_inv_median_dev": None,
            "riesz_sum_inv_max_dev": None,
            "nu_ipw": None,
            "ess_ate_harmonic_diag": None,
            "query_positivity_supported": None,
            "followup_unsupported_query_mask": None,
            "rmst_support_lrt_diag": None,
            "unassessed_small_cell_warning": None,
            "neural_mil_active": False,
            "neural_mil_requested_mode": None,
            "neural_mil_mode": None,
            "neural_mil_integration_mode": None,
            "neural_mil_inner_folds": None,
            "neural_mil_sl_active_folds": None,
            "neural_mil_effective_unfreeze_layers": None,
            "neural_mil_n_features": None,
            "neural_mil_dina_accepted_folds": None,
            "neural_mil_dina_accepted_fits": None,
            "neural_mil_dina_total_fits": None,
            "neural_mil_weights_sha256": None,
            "neural_mil_tokenizer_sha256": None,
            "mil_weight_summary": {
                "prop_mil_weight": pw,
                "prop_stack_eligible": pe,
                "arm0_mil_weight": a0w,
                "arm0_stack_eligible": a0e,
                "arm1_mil_weight": a1w,
                "arm1_stack_eligible": a1e,
                "cate_mil_weight": cw,
                "cate_stack_eligible": ce,
            },
            "n_num_km_clusters_mean": None,
            "num_km_anisotropy_centering_applied": None,
            "num_km_eff_sim_threshold": None,
            "num_km_eff_seed_stop_sim": None,
            "num_km_eff_merge_sim": None,
            "capture_state_shift": {
                "per_stream": {
                    s: {"ctx_rate": 0.0, "q_rate": 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                    for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
                },
                "unseen_modality_capture_query_mask": [False] * n_q,
                "unseen_joint_pattern_query_mask": [False] * n_q,
                "any_unseen_query_capture_state": False,
                "cohort_shift_warning": False,
            },
        }

    def _abstain_sparse_support(
        self,
        study: FactualStudy,
        a_int: np.ndarray,
        y_raw: np.ndarray,
        neural_res: _NeuralResolution,
        *,
        reason: str = "min_arm_lt_2",
        stratified_bounds: Mapping[str, Any] | None = None,
        feasibility_extra: Mapping[str, Any] | None = None,
    ) -> CausalPrediction:
        """Explicit, honest sparse-support fallback when arm support cannot sustain cross-fitting."""
        ot = study.outcome_type
        n_q = study.n_q
        A = a_int.astype(np.float64)
        m0, m1 = A < 0.5, A >= 0.5
        n0, n1 = int(np.sum(m0)), int(np.sum(m1))
        if self._v35_enhanced:
            # Cross-fitting was impossible. Do not publish the legacy
            # unadjusted means (including times at withdrawal) as effects.
            bounds = dict(stratified_bounds) if stratified_bounds is not None else _assignment_support_bounds(study, sparse=True)
            return CausalPrediction(
                mu0=np.full(n_q, np.nan),
                mu1=np.full(n_q, np.nan),
                cate=np.full(n_q, np.nan),
                ate=float("nan"),
                ate_se=float("nan"),
                ate_ci_low=float("nan"),
                ate_ci_high=float("nan"),
                propensity_q=np.full(n_q, float(np.mean(A))),
                extra={
                    **(self._r9_default_diag_extra(n_q) if feasibility_extra is not None else {}),
                    "abstained": True,
                    "point_estimate_withheld": True,
                    "abstention_reason": reason,
                    "identification_bounds": bounds,
                    "manski_ate_bound": bounds.get("manski_ate_bound"),
                    "ate_bound_low": bounds.get("ate_bound_low"),
                    "ate_bound_high": bounds.get("ate_bound_high"),
                    "n0_ctx": n0,
                    "n1_ctx": n1,
                    "sparse_outcome_warning": True,
                    "propensity_source": "marginal_treatment_fraction",
                    "t_crit": None,
                    "nu_eff": None,
                    "tmle_score_residual": None,
                    "selected_alpha": 0.0,
                    "cate_gate_evaluated": False,
                    "cate_weights": {},
                    "fallbacks": [{"stage": "root", "candidate": "pipeline", "reason": reason}],
                    **(
                        {
                            "query_structural_supported": [False] * n_q,
                            "ctx_mu0_proj": None,
                            "ctx_mu1_proj": None,
                            "ctx_cate_proj": None,
                            "ctx_ate_coherence_err": None,
                        }
                        if feasibility_extra is not None
                        else {}
                    ),
                    **(dict(feasibility_extra) if feasibility_extra is not None else {}),
                    **self._v32_extra_fields(
                        None, (), (), (), self._oof_gate_margin(study.n_ctx),
                        abstained=True, abstention_reason=reason,
                    ),
                    **neural_res.to_extra(include_pooling=self._v35_enhanced),
                },
            )
        if ot == "rmst":
            assert study.rmst_horizon is not None and study.event_time_ctx is not None
            H = float(study.rmst_horizon)
            t_c = np.minimum(np.asarray(study.event_time_ctx, dtype=np.float64), H)
            psi0 = float(np.mean(t_c[m0]))
            psi1 = float(np.mean(t_c[m1]))
            v0 = max(float(np.var(t_c[m0])), (0.25 * H) ** 2) / max(n0, 1)
            v1 = max(float(np.var(t_c[m1])), (0.25 * H) ** 2) / max(n1, 1)
        elif ot == "binary":
            k0, k1 = float(np.sum(y_raw[m0])), float(np.sum(y_raw[m1]))
            psi0, psi1 = k0 / n0, k1 / n1
            pj0, pj1 = (k0 + 0.5) / (n0 + 1.0), (k1 + 0.5) / (n1 + 1.0)
            v0, v1 = pj0 * (1.0 - pj0) / n0, pj1 * (1.0 - pj1) / n1
        else:
            psi0, psi1 = float(np.mean(y_raw[m0])), float(np.mean(y_raw[m1]))
            sd_all = max(float(np.std(y_raw)), 1e-3)
            v0 = max(float(np.var(y_raw[m0])), sd_all * sd_all) / max(n0, 1)
            v1 = max(float(np.var(y_raw[m1])), sd_all * sd_all) / max(n1, 1)
        ate = psi1 - psi0
        se_raw = math.sqrt(max(v0 + v1, 1e-12))
        t_crit = float(sp_stats.t.ppf(0.975, df=4.0))
        pi_hat = float(np.clip(np.mean(A), 0.01, 0.99))
        return CausalPrediction(
            mu0=np.full(n_q, psi0, dtype=np.float64),
            mu1=np.full(n_q, psi1, dtype=np.float64),
            cate=np.full(n_q, ate, dtype=np.float64),
            ate=ate,
            ate_se=se_raw,
            ate_ci_low=ate - t_crit * se_raw,
            ate_ci_high=ate + t_crit * se_raw,
            propensity_q=np.full(n_q, pi_hat, dtype=np.float64),
            extra={
                "abstained": True,
                "abstention_reason": reason,
                "n0_ctx": n0,
                "n1_ctx": n1,
                "t_crit": t_crit,
                "nu_eff": 4.0,
                "ess_ate": float(4.0 * n0 * n1 / max(n0 + n1, 1)),
                "sparse_outcome_warning": True,
                "tmle_score_residual": 0.0,
                "tmle_boundary_hit": False,
                "propensity_clip_rate": 0.0,
                "max_ipw_weight": max(1.0 / pi_hat, 1.0 / (1.0 - pi_hat)),
                "max_std_mean_diff_linear": 0.0,
                "max_std_mean_diff_nonlinear": 0.0,
                "selected_alpha": 0.0,
                "gamma_star": 0.0,
                "cate_weights": {"null_anchor": 1.0},
                "fallbacks": [{"stage": "root", "candidate": "pipeline", "reason": reason}],
                **self._v32_extra_fields(
                    None,
                    (),
                    (),
                    (),
                    self._oof_gate_margin(study.n_ctx),
                    abstained=True,
                    abstention_reason=reason,
                ),
                **neural_res.to_extra(include_pooling=self._v35_enhanced),
            },
        )

    def _abstain_insufficient_followup(
        self,
        study: FactualStudy,
        a_int: np.ndarray,
        neural_res: _NeuralResolution,
    ) -> CausalPrediction:
        """Honest V3.2 abstention when RMST follow-up ends before horizon H with unresolved censoring."""
        assert study.rmst_horizon is not None
        H = float(study.rmst_horizon)
        n_q = study.n_q
        A = a_int.astype(np.float64)
        n0, n1 = int(np.sum(a_int == 0)), int(np.sum(a_int == 1))
        pi_hat = float(np.clip(np.mean(A), 0.01, 0.99))
        reason = "insufficient_followup_support"
        return CausalPrediction(
            mu0=np.full(n_q, 0.5 * H, dtype=np.float64),
            mu1=np.full(n_q, 0.5 * H, dtype=np.float64),
            cate=np.zeros(n_q, dtype=np.float64),
            ate=0.0,
            ate_se=H,
            ate_ci_low=-H,
            ate_ci_high=H,
            propensity_q=np.full(n_q, pi_hat, dtype=np.float64),
            extra={
                "abstained": True,
                "abstention_reason": reason,
                "n0_ctx": n0,
                "n1_ctx": n1,
                "t_crit": 1.0,
                "nu_eff": 4.0,
                "ess_ate": float(4.0 * n0 * n1 / max(n0 + n1, 1)),
                "sparse_outcome_warning": True,
                "tmle_score_residual": 0.0,
                "tmle_boundary_hit": False,
                "propensity_clip_rate": 0.0,
                "max_ipw_weight": max(1.0 / pi_hat, 1.0 / (1.0 - pi_hat)),
                "max_std_mean_diff_linear": 0.0,
                "max_std_mean_diff_nonlinear": 0.0,
                "selected_alpha": 0.0,
                "gamma_star": 0.0,
                "cate_weights": {"null_anchor": 1.0},
                "fallbacks": [{"stage": "root", "candidate": "rmst_support", "reason": reason}],
                **self._v32_extra_fields(
                    None,
                    (),
                    (),
                    (),
                    self._oof_gate_margin(study.n_ctx),
                    abstained=True,
                    abstention_reason=reason,
                ),
                **neural_res.to_extra(include_pooling=self._v35_enhanced),
            },
        )

    def _abstain_insufficient_followup_v33(
        self,
        study: FactualStudy,
        a_int: np.ndarray,
        t_norm_ctx: np.ndarray,
        ev_ctx: np.ndarray,
        neural_res: _NeuralResolution,
    ) -> CausalPrediction:
        """V3.3 honest RMST abstention with exact sharp nonparametric Manski/Frechet identification bounds."""
        assert study.rmst_horizon is not None
        H = float(study.rmst_horizon)
        n_q = study.n_q
        A = a_int.astype(np.float64)
        m0, m1 = a_int == 0, a_int == 1
        n0, n1 = int(np.sum(m0)), int(np.sum(m1))
        pi_hat = float(np.clip(np.mean(A), 0.01, 0.99))

        r0_min, r0_max, g0_h, _ = _compute_sharp_rmst_bounds(t_norm_ctx[m0], ev_ctx[m0], horizon=H)
        r1_min, r1_max, g1_h, _ = _compute_sharp_rmst_bounds(t_norm_ctx[m1], ev_ctx[m1], horizon=H)
        ate_lo = float(r1_min - r0_max)
        ate_hi = float(r1_max - r0_min)
        reason = "insufficient_followup_support"
        return CausalPrediction(
            mu0=np.full(n_q, np.nan, dtype=np.float64),
            mu1=np.full(n_q, np.nan, dtype=np.float64),
            cate=np.full(n_q, np.nan, dtype=np.float64),
            ate=float("nan"),
            ate_se=float("nan"),
            ate_ci_low=float("nan"),
            ate_ci_high=float("nan"),
            propensity_q=np.full(n_q, pi_hat, dtype=np.float64),
            extra={
                "abstained": True,
                "point_estimate_withheld": True,
                "abstention_reason": reason,
                "ate_bound_low": ate_lo,
                "ate_bound_high": ate_hi,
                "rmst0_bound": [r0_min, r0_max],
                "rmst1_bound": [r1_min, r1_max],
                "rmst_g_km_h_minus": {"arm0": g0_h, "arm1": g1_h},
                "exclude_cadence": bool(getattr(self, "exclude_cadence", False)),
                "n0_ctx": n0,
                "n1_ctx": n1,
                "t_crit": 1.0,
                "nu_eff": 4.0,
                "ess_ate": float(4.0 * n0 * n1 / max(n0 + n1, 1)),
                "sparse_outcome_warning": True,
                "tmle_score_residual": 0.0,
                "tmle_boundary_hit": False,
                "propensity_clip_rate": 0.0,
                "max_ipw_weight": max(1.0 / pi_hat, 1.0 / (1.0 - pi_hat)),
                "max_std_mean_diff_linear": "unavailable",
                "max_std_mean_diff_nonlinear": "unavailable",
                "selected_alpha": 0.0,
                "gamma_star": 0.0,
                "cate_weights": {"null_anchor": 1.0},
                "fallbacks": [{"stage": "root", "candidate": "rmst_support", "reason": reason}],
                **self._v32_extra_fields(
                    None,
                    (),
                    (),
                    (),
                    self._oof_gate_margin(study.n_ctx),
                    abstained=True,
                    abstention_reason=reason,
                ),
                **neural_res.to_extra(include_pooling=self._v35_enhanced),
            },
        )

    def _abstain_insufficient_followup_v34(
        self,
        study: FactualStudy,
        a_int: np.ndarray,
        support_diag: Mapping[str, Any],
        neural_res: _NeuralResolution,
        num_cache: Any | None = None,
        *,
        stratified_bounds: Mapping[str, Any] | None = None,
        feasibility_extra: Mapping[str, Any] | None = None,
        capture_shift_diag: Mapping[str, Any] | None = None,
    ) -> CausalPrediction:
        """V3.4 honest RMST abstention: withholds point estimates as NaN & quarantines standardized bounds."""
        n_q = study.n_q
        A = a_int.astype(np.float64)
        n0, n1 = int(np.sum(a_int == 0)), int(np.sum(a_int == 1))
        pi_hat = float(np.clip(np.mean(A), 0.01, 0.99))
        reason = str(support_diag.get("abstention_reason") or "insufficient_followup_support")
        id_bounds = dict(support_diag.get("identification_bounds") or {})
        if stratified_bounds is not None:
            id_bounds.update(stratified_bounds)
        q_struct_fu: dict[str, Any] = {}
        if feasibility_extra is not None:
            q_struct_fu["ctx_mu0_proj"] = None
            q_struct_fu["ctx_mu1_proj"] = None
            q_struct_fu["ctx_cate_proj"] = None
            q_struct_fu["ctx_ate_coherence_err"] = None
            if bool(support_diag.get("marginal_failed", False)):
                q_struct_fu["query_structural_supported"] = [False] * n_q
            else:
                fu_q_m = support_diag.get("followup_unsupported_query_mask")
                if fu_q_m is not None and len(fu_q_m) == n_q:
                    q_struct_fu["query_structural_supported"] = [not bool(v) for v in fu_q_m]
                else:
                    q_struct_fu["query_structural_supported"] = [False] * n_q
        return CausalPrediction(
            mu0=np.full(n_q, np.nan, dtype=np.float64),
            mu1=np.full(n_q, np.nan, dtype=np.float64),
            cate=np.full(n_q, np.nan, dtype=np.float64),
            ate=float("nan"),
            ate_se=float("nan"),
            ate_ci_low=float("nan"),
            ate_ci_high=float("nan"),
            propensity_q=np.full(n_q, pi_hat, dtype=np.float64),
            extra={
                **(self._r9_default_diag_extra(n_q) if feasibility_extra is not None else {}),
                **(
                    {
                        "capture_state_shift": dict(capture_shift_diag),
                        "unseen_modality_capture_query_mask": list(
                            capture_shift_diag["unseen_modality_capture_query_mask"]
                        ),
                    }
                    if capture_shift_diag is not None
                    else {}
                ),
                "abstained": True,
                "point_estimate_withheld": True,
                "abstention_reason": reason,
                "identification_bounds": id_bounds,
                "conditional_support_diag": {
                    "marginal_failed": bool(support_diag.get("marginal_failed", False)),
                    "conditional_failed": bool(support_diag.get("conditional_failed", False)),
                    "rmst_g_km_h_minus": support_diag.get("rmst_g_km_h_minus"),
                    "rmst_n_at_risk_h": support_diag.get("rmst_n_at_risk_h"),
                    "worst_conditional_g_km_h_minus": support_diag.get("worst_conditional_g_km_h_minus"),
                    "max_supported_horizon_by_arm": support_diag.get("max_supported_horizon_by_arm"),
                    "union_pop_unid_rmst_impact_by_arm": support_diag.get("union_pop_unid_rmst_impact_by_arm"),
                    "n_followup_unsupported_queries": support_diag.get("n_followup_unsupported_queries"),
                    "followup_unsupported_query_share": support_diag.get("followup_unsupported_query_share"),
                    "failed_leaves": support_diag.get("failed_leaves", []),
                    "worst_observed_stratum": support_diag.get("worst_observed_stratum"),
                    "rmst_support_lrt_diag": support_diag.get("rmst_support_lrt_diag"),
                    "unassessed_small_cell_warning": bool(support_diag.get("unassessed_small_cell_warning", False)),
                    "prespecified_rmst_strata": support_diag.get("prespecified_rmst_strata", []),
                },
                "unassessed_small_cell_warning": bool(support_diag.get("unassessed_small_cell_warning", False)),
                "prespecified_rmst_strata": support_diag.get("prespecified_rmst_strata", []),
                "rmst_support_lrt_diag": support_diag.get("rmst_support_lrt_diag"),
                "max_supported_horizon_by_arm": support_diag.get("max_supported_horizon_by_arm"),
                "union_pop_unid_rmst_impact_by_arm": support_diag.get("union_pop_unid_rmst_impact_by_arm"),
                "n_followup_unsupported_queries": support_diag.get("n_followup_unsupported_queries"),
                "followup_unsupported_query_share": support_diag.get("followup_unsupported_query_share"),
                "followup_unsupported_query_mask": support_diag.get("followup_unsupported_query_mask"),
                **({"followup_support": support_diag["followup_support"]} if "followup_support" in support_diag else {}),
                "ate_bound_low": id_bounds.get("ate_bound_low"),
                "ate_bound_high": id_bounds.get("ate_bound_high"),
                "manski_ate_bound": id_bounds.get("manski_ate_bound"),
                "rmst0_bound": id_bounds.get("rmst0_bound"),
                "rmst1_bound": id_bounds.get("rmst1_bound"),
                "rmst_g_km_h_minus": support_diag.get("rmst_g_km_h_minus"),
                "exclude_cadence": bool(getattr(self, "exclude_cadence", False)),
                "n0_ctx": n0,
                "n1_ctx": n1,
                "t_crit": None,
                "nu_eff": None,
                "ess_ate": float(4.0 * n0 * n1 / max(n0 + n1, 1)),
                "sparse_outcome_warning": True,
                "tmle_score_residual": None,
                "tmle_boundary_hit": False,
                "propensity_clip_rate": 0.0,
                "max_ipw_weight": max(1.0 / pi_hat, 1.0 / (1.0 - pi_hat)),
                "max_std_mean_diff_linear": "unavailable",
                "max_std_mean_diff_nonlinear": "unavailable",
                "selected_alpha": 0.0,
                "gamma_star": 0.0,
                "cate_weights": {"null_anchor": 1.0},
                "fallbacks": [{"stage": "root", "candidate": "rmst_support", "reason": reason}],
                **q_struct_fu,
                **(dict(feasibility_extra) if feasibility_extra is not None else {}),
                **self._v32_extra_fields(
                    None,
                    (),
                    (),
                    (),
                    self._oof_gate_margin(study.n_ctx),
                    abstained=True,
                    abstention_reason=reason,
                ),
                **(_numeric_cache_record(num_cache) if self._v35_enhanced else {}),
                **neural_res.to_extra(include_pooling=self._v35_enhanced),
            },
        )

    def fit_predict(
        self,
        study: FactualStudy,
        *,
        seed: int = 0,
        prespecified_strata_ctx: np.ndarray | None = None,
        prespecified_strata_q: np.ndarray | None = None,
        structural_exclusion_strata: Sequence[Any] | None = None,
        prespecified_empty_arm_policy: str = "abstain",
    ) -> CausalPrediction:
        a_int, y_raw = _validate_study_strict(study)
        encounters = EncounterSplits(
            getattr(self, "encounter_mode", "off"), study.histories_ctx, study.histories_q,
            study.n_ctx, study.n_q,
            rich=bool(getattr(self, "encounter_rich_features", False)),
        )
        if getattr(self, "_implicit_encounter_mode", False) and study.has_encounter_feed:
            warnings.warn(
                "Encounter data supplied with the default encounter_mode. Set encounter_mode='sequence' "
                "to use the visits, or 'off' to ignore them explicitly.",
                UserWarning, stacklevel=2,
            )
        screening: list[dict[str, Any]] | None = [] if getattr(self, "use_wide_screen", False) else None
        result = self._fit_valid_study(
            study, a_int, y_raw, encounters, screening, seed=seed,
            prespecified_strata_ctx=prespecified_strata_ctx,
            prespecified_strata_q=prespecified_strata_q,
            structural_exclusion_strata=structural_exclusion_strata,
            prespecified_empty_arm_policy=prespecified_empty_arm_policy,
        )
        if self._v35_enhanced:
            extra = {**result.extra, "encounters": encounters.report()}
            if getattr(self, "encounter_mode", "off") != "off":
                extra["unseen_encounter_feed_query_mask"] = encounters.unseen_query_feed_mask().tolist()
            if getattr(self, "use_modality_presence", False) and "unseen_modality_capture_query_mask" not in extra:
                mod_diag_fallback = compute_capture_state_shift(prepare_modality_presence_cache(study))
                extra["capture_state_shift"] = mod_diag_fallback
                extra["unseen_modality_capture_query_mask"] = mod_diag_fallback[
                    "unseen_modality_capture_query_mask"
                ]
            if screening is not None:
                extra["wide_screen"] = screening
            return replace(result, extra=extra)
        return result

    def _fit_valid_study(
        self,
        study: FactualStudy,
        a_int: np.ndarray,
        y_raw: np.ndarray,
        encounters: EncounterSplits,
        screening: list[dict[str, Any]] | None,
        *,
        seed: int,
        prespecified_strata_ctx: np.ndarray | None,
        prespecified_strata_q: np.ndarray | None,
        structural_exclusion_strata: Sequence[Any] | None,
        prespecified_empty_arm_policy: str,
    ) -> CausalPrediction:
        if self._v35_enhanced:
            for matrix in (study.X_manual_ctx, study.X_manual_q):
                if matrix is not None and np.isinf(matrix).any():
                    raise ValueError("Infinite manual measurement in context or query")
        n, n_q, ot = study.n_ctx, study.n_q, study.outcome_type
        ps_ctx_valid = _validate_prespecified_strata(prespecified_strata_ctx, n, "prespecified_strata_ctx")
        ps_q_valid = _validate_prespecified_strata(
            prespecified_strata_q, n_q, "prespecified_strata_q", reference=ps_ctx_valid
        )
        if ps_q_valid is not None and ps_ctx_valid is None:
            raise ValueError("prespecified_strata_q requires prespecified_strata_ctx")
        if prespecified_empty_arm_policy not in ("abstain", "warn_only"):
            raise ValueError(
                f"prespecified_empty_arm_policy must be 'abstain' or 'warn_only', got {prespecified_empty_arm_policy!r}"
            )
        if structural_exclusion_strata is not None:
            if isinstance(structural_exclusion_strata, (str, bytes)):
                raise ValueError(
                    "structural_exclusion_strata must be a sequence of stratum labels (e.g. ['groupA']), "
                    "not a bare str/bytes"
                )
            if ps_ctx_valid is None:
                raise ValueError("structural_exclusion_strata requires prespecified_strata_ctx")
            structural_exclusion_strata = _validate_prespecified_strata(
                structural_exclusion_strata, len(structural_exclusion_strata),
                "structural_exclusion_strata", reference=ps_ctx_valid,
            )
        structural_exclusion_set = set(structural_exclusion_strata) if structural_exclusion_strata is not None else set()
        neural_res = self._resolve_note_embedder_with_provenance(study)
        A = a_int.astype(np.float64)
        n0, n1 = int(np.sum(a_int == 0)), int(np.sum(a_int == 1))
        n_min_arm = min(n0, n1)
        use_feas_gates = bool(self._v35_enhanced and getattr(self, "use_feasibility_gates", False))
        use_strat_bnds = bool(self._v35_enhanced and getattr(self, "use_stratified_bounds", False))
        is_rmst = ot == "rmst"
        is_bnd = ot in ("binary", "rmst")
        rmst_H = float(study.rmst_horizon) if is_rmst and study.rmst_horizon is not None else 1.0
        if is_rmst and study.event_time_ctx is not None and study.event_indicator_ctx is not None:
            t_raw_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / rmst_H
            ev_raw = np.asarray(study.event_indicator_ctx, dtype=np.int8)
            # Exact horizon RMST(H) convention (F49-6): survival to or beyond H (t >= H) has
            # restricted survival time H identically regardless of event status at/after H.
            ev_ctx: np.ndarray | None = np.where(t_raw_norm >= 1.0 - 1e-12, np.int8(0), ev_raw).astype(np.int8)
            t_norm_ctx: np.ndarray | None = np.clip(t_raw_norm, 0.0, 1.0)
            y_raw = t_norm_ctx * rmst_H
        else:
            t_norm_ctx = (
                np.asarray(study.event_time_ctx, dtype=np.float64) / rmst_H
                if is_rmst and study.event_time_ctx is not None
                else None
            )
            ev_ctx = (
                np.asarray(study.event_indicator_ctx, dtype=np.int8)
                if is_rmst and study.event_indicator_ctx is not None
                else None
            )

        def _global_prefit_abstain(reason_str: str, pf_res: Any | None = None) -> CausalPrediction:
            strat_b = None
            feas_ex = None
            reasons_list = list(pf_res.ate_abstention_reasons) if (pf_res is not None and pf_res.ate_abstention_reasons) else [reason_str]
            if use_strat_bnds:
                from .stratified_bounds import compute_stratified_identification_bounds

                k_pf = self.n_folds if n_min_arm >= 20 else (3 if n_min_arm >= 10 else 2)
                folds_pf = (
                    _swap_symmetric_folds(a_int, k_pf, seed=seed + 17)
                    if n_min_arm >= 2
                    else np.zeros(n, dtype=np.int64)
                )
                strat_b = compute_stratified_identification_bounds(
                    outcome_type=ot,
                    a_int=a_int,
                    y_raw=y_raw,
                    t_norm_ctx=t_norm_ctx,
                    ev_ctx=ev_ctx,
                    horizon=rmst_H if is_rmst else None,
                    X_ctx=None,
                    abstention_reasons=reasons_list,
                    positivity_failed=False,
                    seed=seed,
                    folds=folds_pf,
                    fold_split_seed_effective=int(seed) + 17,
                )
            if use_feas_gates:
                from .feasibility import build_feasibility_extra, compute_shape_diagnostics

                sh_d = compute_shape_diagnostics(
                    study.X_manual_ctx,
                    a_int,
                    y_raw,
                    outcome_type=ot,
                    t_norm_ctx=t_norm_ctx,
                    ev_ctx=ev_ctx,
                )
                met_d = {**(pf_res.metrics if pf_res is not None else {"n_ctx": n, "n0": n0, "n1": n1}), **sh_d}
                feas_ex = build_feasibility_extra(
                    ate_abstained=True,
                    ate_abstention_reasons=reasons_list,
                    ate_warnings=pf_res.ate_warnings if pf_res is not None else (),
                    cate_feasible=False,
                    cate_abstained=True,
                    cate_abstention_reason="ate_abstained",
                    cate_warnings=(),
                    metrics=met_d,
                )
            return self._abstain_sparse_support(
                study, a_int, y_raw, neural_res, reason=reason_str,
                stratified_bounds=strat_b, feasibility_extra=feas_ex,
            )

        prefit_feas = None
        if use_feas_gates:
            from .feasibility import evaluate_prefit_feasibility

            prefit_feas = evaluate_prefit_feasibility(study, a_int, y_raw, t_norm_ctx, ev_ctx)

        if n_min_arm < 2:
            return _global_prefit_abstain("min_arm_lt_2", prefit_feas)
        if prefit_feas is not None and prefit_feas.ate_abstained:
            return _global_prefit_abstain(prefit_feas.ate_abstention_reasons[0], prefit_feas)

        K = self.n_folds if n_min_arm >= 20 else (3 if n_min_arm >= 10 else 2)
        if self._v32_hardened:
            if n_min_arm < max(4, 2 * K):
                return _global_prefit_abstain("insufficient_arm_support_for_cv", prefit_feas)
            if is_rmst and not self._v34_hardened:
                assert t_norm_ctx is not None and ev_ctx is not None
                if self._v33_deep:
                    for arm_v in (0, 1):
                        ma = a_int == arm_v
                        _, _, _, failed = _compute_sharp_rmst_bounds(
                            t_norm_ctx[ma], ev_ctx[ma], horizon=rmst_H
                        )
                        if failed:
                            return self._abstain_insufficient_followup_v33(
                                study, a_int, t_norm_ctx, ev_ctx, neural_res
                            )
                else:
                    for arm_v in (0, 1):
                        ma = a_int == arm_v
                        if float(np.max(t_norm_ctx[ma])) < 1.0 - 1e-12 and bool(np.any(ev_ctx[ma] == 0)):
                            return self._abstain_insufficient_followup(study, a_int, neural_res)

        folds = _swap_symmetric_folds(a_int, K, seed=seed + 17)

        # Strip embedded administrative headers BEFORE SI unit canonicalization so header regexes
        # never corrupt canonical decimals or age/severity prose!
        excl_cad = bool(self._v33_deep and getattr(self, "exclude_cadence", False))
        study_feat = (
            _strip_cadence_from_study(study, strip_embedded_headers=self._v34_hardened)
            if excl_cad
            else study
        )
        if self._v32_hardened and bool(getattr(self, "use_neural_numeric", False)):
            from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units

            r9_num_syntax = bool(
                getattr(self, "use_copy_forward_dedup", False)
                or getattr(self, "use_paraphrase_numkm", False)
            )
            study_feat = canonicalize_study_notes_units(
                study_feat,
                extended_units=r9_num_syntax,
                allow_kv_ratios=r9_num_syntax,
            )

        use_mod_pres = bool(getattr(self, "use_modality_presence", False))
        mod_cache = prepare_modality_presence_cache(study_feat) if use_mod_pres else None
        capture_shift_diag = compute_capture_state_shift(mod_cache) if mod_cache is not None else None
        base_feat = MultimodalLongitudinalFeaturizerV2(
            note_embedder=neural_res.embedder,
            min_numeric_key_fraction=(0.02 if use_mod_pres else 0.03),
            use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
        )
        cache = base_feat.prepare_cache(study_feat)
        num_cache = self._prepare_neural_numeric_cache(study_feat)
        mil_cache = None
        if bool(getattr(self, "use_neural_mil", False)):
            from oci.swarm_pipeline.neural_mil import prepare_mil_chunk_cache
            from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH

            mil_mode_u = str(getattr(self, "mil_mode", "tier1_frozen"))
            mil_model_u = str(getattr(self, "mil_model_path", None) or DEFAULT_CLINICAL_ENCODER_PATH)
            mil_cache = prepare_mil_chunk_cache(
                study_feat,
                model_path=mil_model_u,
                device=str(getattr(self, "neural_device", "auto")),
                max_chunks_per_patient=int(getattr(self, "mil_max_chunks_per_patient", 1024)),
                need_token_ids=(mil_mode_u == "tier2_unfrozen"),
                exclude_cadence=excl_cad,
                encode_fn=getattr(self, "mil_encode_fn", None),
            )

        fold_sent_cache = (
            prepare_sentence_set_cache(
                study_feat,
                neural_res.embedder,
                use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
            )
            if (self._v35_enhanced and neural_res.active and neural_res.embedder is not None)
            else SentenceSetStudyCache(ctx=None, q=None, active=False)
        )

        encounters.prepare_diagnostics()
        support_diag: dict[str, Any] | None = None
        if self._v34_hardened and is_rmst:
            assert t_norm_ctx is not None and ev_ctx is not None
            bf_sup: _BlockBundle | None = None
            bf_sup_q: _BlockBundle | None = None
            sup_sent_cache = SentenceSetStudyCache(ctx=None, q=None, active=False)
            if study_feat.histories_ctx is None:
                Z_support_ctx = study_feat.X_manual_ctx
                Z_support_q = study_feat.X_manual_q
                support_block_slices = None
                if self._v35_enhanced and study_feat.X_manual_ctx.shape[1] > 0:
                    m_nms_s = [f"manual__{j:03d}" for j in range(study_feat.X_manual_ctx.shape[1])]
                    bf_sup = _sanitize_blocks(
                        _BlockBundle({"manual": study_feat.X_manual_ctx}, {"manual": m_nms_s}, ("manual",)), n
                    )
                    bf_sup_q = _sanitize_blocks(
                        _BlockBundle({"manual": study_feat.X_manual_q}, {"manual": m_nms_s}, ("manual",)), n_q
                    )
            else:
                # Encoder-invariant primary RMST follow-up support assessment (Astra dd3ae76a §2.2 / D22-3):
                # Base clinical/longitudinal/lexical features stay note_embedder=None (zero MIL/NumKM/SPLADE
                # contact), and Stage 2c sentence-set OOF censoring proposals share a single label-free
                # support embedder independent of MIL switches so default V3.5 and all MIL variants
                # share the exact same support matrix, multiplicity (M_tot=144), and verdict.
                all_sup_idx = np.arange(n, dtype=np.int64)
                sup_feat = MultimodalLongitudinalFeaturizerV2(
                    note_embedder=None,
                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                )
                b_sup_all, _, b_sup_q = sup_feat.fit_transform_fold_with_query(
                    study_feat, all_sup_idx, all_sup_idx[:1], cache=cache
                )
                bf_sup = _sanitize_blocks(b_sup_all, n)
                bf_sup_q = _sanitize_blocks(b_sup_q, n_q)
                if excl_cad:
                    bf_sup = _strip_cadence_from_bundle(bf_sup)
                    bf_sup_q = _strip_cadence_from_bundle(bf_sup_q)
                if encounters.diagnostics is not None:
                    bf_sup = _with_encounters(bf_sup, encounters.diagnostics[0])
                    bf_sup_q = _with_encounters(bf_sup_q, encounters.diagnostics[1])
                Z_support_ctx = bf_sup.compact_matrix()
                Z_support_q = bf_sup_q.compact_matrix()
                support_block_slices = bf_sup.compact_block_slices()
                if self._v35_enhanced:
                    sup_embedder = self._resolve_support_note_embedder(study_feat)
                    if sup_embedder is not None:
                        if sup_embedder is neural_res.embedder and fold_sent_cache.active:
                            sup_sent_cache = fold_sent_cache
                        else:
                            sup_sent_cache = prepare_sentence_set_cache(
                                study_feat,
                                sup_embedder,
                                use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                            )
            followup_screen = None
            if self._v35_enhanced and getattr(self, "use_followup_support", False):
                from oci.swarm_pipeline.followup_support import screen_followup_support

                followup_screen = screen_followup_support(
                    study_feat,
                    a_int,
                    t_norm_ctx,
                    ev_ctx,
                    folds=folds,
                    encounter_mode=self.encounter_mode,
                    encounter_rich=bool(getattr(self, "encounter_rich_features", False)),
                    interaction_screen=bool(
                        getattr(self, "use_feasibility_gates", False)
                        or getattr(self, "use_stratified_bounds", False)
                    ),
                    compute_fold_partitions=not bool(use_strat_bnds),
                )
            support_diag = _check_conditional_rmst_support_and_bounds(
                Z_support_ctx,
                a_int,
                t_norm_ctx,
                ev_ctx,
                horizon=rmst_H,
                g_min_threshold=0.03,
                min_at_risk_h=5,
                seed=seed,
                block_slices=support_block_slices,
                prespecified_strata=ps_ctx_valid,
                Z_q=Z_support_q,
                prespecified_strata_q=ps_q_valid,
                bf_sup=bf_sup if self._v35_enhanced else None,
                bf_sup_q=bf_sup_q if self._v35_enhanced else None,
                sent_ctx=sup_sent_cache.ctx if (self._v35_enhanced and sup_sent_cache.active) else None,
                sent_q=sup_sent_cache.q if (self._v35_enhanced and sup_sent_cache.active) else None,
                followup_screen=followup_screen,
                direct=(
                    _direct_rmst_inputs(support_block_slices, study_feat, encounters)
                    if self._v35_enhanced and support_block_slices else None
                ),
                v35_enhanced=self._v35_enhanced,
            )
            u0_rmst_sup = support_diag.pop("_unsupported_mask_arm0", None)
            u1_rmst_sup = support_diag.pop("_unsupported_mask_arm1", None)
            u0_non_fu = support_diag.pop("_non_fu_mask_arm0", None)
            u1_non_fu = support_diag.pop("_non_fu_mask_arm1", None)
            fu_fp_map = support_diag.pop("_fu_fold_partitions", {})
            if support_diag["support_failed"]:
                strat_b_rmst = None
                feas_ex_rmst = None
                rmst_reason = str(support_diag.get("abstention_reason") or "insufficient_followup_support")
                if use_strat_bnds:
                    from .encounter_features import fit_encounter_features as _fit_enc_fl
                    from .encounter_splits import View as _EncView
                    from .followup_support import fit_fold_local_followup_partitions
                    from .stratified_bounds import compute_stratified_identification_bounds

                    # Audit #2a P0-01 & P0-02: Build strictly D_{-k}-local follow-up/non-followup/marginal
                    # partitions AND strictly D_{-k}-local adjustment covariates (ZERO full-context leakage!).
                    fp_rmst_0, fp_rmst_1, wl_rmst_0, wl_rmst_1 = fit_fold_local_followup_partitions(
                        study_feat,
                        a_int,
                        t_norm_ctx,
                        ev_ctx,
                        folds=folds,
                        encounter_mode=self.encounter_mode,
                        encounter_rich=bool(getattr(self, "encounter_rich_features", False)),
                        interaction_screen=bool(
                            getattr(self, "use_feasibility_gates", False)
                            or getattr(self, "use_stratified_bounds", False)
                        ),
                        prespecified_strata=ps_ctx_valid,
                        g_min_threshold=0.03,
                        min_at_risk_h=5,
                    )
                    fold_x_blocks_rmst: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[str, int, int]]]] = {}
                    for kf in np.unique(folds):
                        ki = int(kf)
                        tr_k = np.flatnonzero(folds != kf)
                        va_k = np.flatnonzero(folds == kf)
                        if tr_k.size == 0 or va_k.size == 0:
                            continue
                        if study_feat.modality == "tabular" and not study_feat.has_histories:
                            x_m_tr = np.where(np.isfinite(study_feat.X_manual_ctx[tr_k]), study_feat.X_manual_ctx[tr_k], 0.0) if study_feat.X_manual_ctx is not None else np.zeros((tr_k.size, 0), dtype=np.float64)
                            x_m_va = np.where(np.isfinite(study_feat.X_manual_ctx[va_k]), study_feat.X_manual_ctx[va_k], 0.0) if study_feat.X_manual_ctx is not None else np.zeros((va_k.size, 0), dtype=np.float64)
                            bs_k = [("manual", 0, int(x_m_tr.shape[1]))] if x_m_tr.shape[1] > 0 else []
                            fold_x_blocks_rmst[ki] = (x_m_tr, x_m_va, bs_k)
                        else:
                            sup_f_k = MultimodalLongitudinalFeaturizerV2(
                                note_embedder=None,
                                use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                            )
                            b_tr_k, b_va_k, _ = sup_f_k.fit_transform_fold_with_query(
                                study_feat, tr_k, va_k, cache=cache
                            )
                            bf_tr_k = _sanitize_blocks(b_tr_k, int(tr_k.size))
                            bf_va_k = _sanitize_blocks(b_va_k, int(va_k.size))
                            if excl_cad:
                                bf_tr_k = _strip_cadence_from_bundle(bf_tr_k)
                                bf_va_k = _strip_cadence_from_bundle(bf_va_k)
                            if encounters.available and encounters.ctx:
                                tr_h_e = tuple(encounters.ctx[int(i)] for i in tr_k)
                                va_h_e = tuple(encounters.ctx[int(i)] for i in va_k)
                                if any(h.encounters is not None for h in tr_h_e):
                                    if not encounters.rich and encounters.max_terms is None:
                                        em_k = _fit_enc_fl(tr_h_e, mode=encounters.mode)
                                    else:
                                        em_k = _fit_enc_fl(
                                            tr_h_e,
                                            mode=encounters.mode,
                                            rich=encounters.rich,
                                            max_terms=encounters.max_terms,
                                        )
                                    if em_k.names:
                                        bf_tr_k = _with_encounters(bf_tr_k, _EncView.transform(em_k, tr_h_e))
                                        bf_va_k = _with_encounters(bf_va_k, _EncView.transform(em_k, va_h_e))
                            fold_x_blocks_rmst[ki] = (
                                bf_tr_k.compact_matrix(),
                                bf_va_k.compact_matrix(),
                                bf_tr_k.compact_block_slices(),
                            )

                    strat_b_rmst = compute_stratified_identification_bounds(
                        outcome_type="rmst",
                        a_int=a_int,
                        y_raw=y_raw,
                        t_norm_ctx=t_norm_ctx,
                        ev_ctx=ev_ctx,
                        horizon=rmst_H,
                        X_ctx=None,
                        unsupported_mask_arm0=None,
                        unsupported_mask_arm1=None,
                        fold_partitions_arm0=fp_rmst_0,
                        fold_partitions_arm1=fp_rmst_1,
                        withdrawal_leaf_partitions_arm0=wl_rmst_0,
                        withdrawal_leaf_partitions_arm1=wl_rmst_1,
                        abstention_reasons=[rmst_reason],
                        positivity_failed=False,
                        seed=seed,
                        folds=folds,
                        fold_split_seed_effective=int(seed) + 17,
                        fold_x_blocks=fold_x_blocks_rmst,
                        require_explicit_fold_partitions=True,
                    )
                if use_feas_gates:
                    from .feasibility import (
                        _standardize_shape_matrix,
                        build_feasibility_extra,
                        compute_shape_diagnostics,
                    )

                    x_sh_rmst = (
                        study.X_manual_ctx
                        if (study.X_manual_ctx is not None and _standardize_shape_matrix(study.X_manual_ctx).shape[1] > 0)
                        else Z_support_ctx
                    )
                    sh_r = compute_shape_diagnostics(
                        x_sh_rmst,
                        a_int,
                        y_raw,
                        outcome_type="rmst",
                        t_norm_ctx=t_norm_ctx,
                        ev_ctx=ev_ctx,
                    )
                    met_r = {**(prefit_feas.metrics if prefit_feas is not None else {"n_ctx": n, "n0": n0, "n1": n1}), **sh_r}
                    feas_ex_rmst = build_feasibility_extra(
                        ate_abstained=True,
                        ate_abstention_reasons=[rmst_reason],
                        ate_warnings=prefit_feas.ate_warnings if prefit_feas is not None else (),
                        cate_feasible=False,
                        cate_abstained=True,
                        cate_abstention_reason="ate_abstained",
                        cate_warnings=(),
                        metrics=met_r,
                        primary_reason=rmst_reason,
                    )
                return self._abstain_insufficient_followup_v34(
                    study, a_int, support_diag, neural_res, num_cache,
                    stratified_bounds=strat_b_rmst, feasibility_extra=feas_ex_rmst,
                    capture_shift_diag=capture_shift_diag,
                )

        if use_feas_gates:
            from .feasibility import R9_EXPANDED_ALPHA_GRID

            alpha_grid_use: tuple[float, ...] = R9_EXPANDED_ALPHA_GRID
        else:
            alpha_grid_use = self._alpha_grid

        # Initialize ALL outer-fold arrays with NaN sentinels + write-once counters (ZERO np.empty!)
        e_oof = np.full(n, np.nan, dtype=np.float64)
        e_oof_raw = np.full(n, np.nan, dtype=np.float64)
        g_at_t_oof: np.ndarray | None = np.full(n, np.nan, dtype=np.float64) if is_rmst else None
        alpha0_oof = np.full(n, np.nan, dtype=np.float64)
        alpha1_oof = np.full(n, np.nan, dtype=np.float64)
        mu0_oof = np.full(n, np.nan, dtype=np.float64)
        mu1_oof = np.full(n, np.nan, dtype=np.float64)
        delta_oof = np.full(n, np.nan, dtype=np.float64)
        cate_bag_var_oof = np.full(n, np.nan, dtype=np.float64)
        Y_eval_oof = np.full(n, np.nan, dtype=np.float64) if is_rmst else y_raw.copy()

        e_qf = np.full((K, n_q), np.nan, dtype=np.float64)
        mu0_qf = np.full((K, n_q), np.nan, dtype=np.float64)
        mu1_qf = np.full((K, n_q), np.nan, dtype=np.float64)
        delta_qf = np.full((K, n_q), np.nan, dtype=np.float64)

        deployed_oof: dict[float, tuple[np.ndarray, np.ndarray]] = {
            a: (np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64))
            for a in alpha_grid_use
        }
        deployed_qf: dict[float, tuple[np.ndarray, np.ndarray]] = {
            a: (np.full((K, n_q), np.nan, dtype=np.float64), np.full((K, n_q), np.nan, dtype=np.float64))
            for a in alpha_grid_use
        }
        cate_experts_oof: dict[str, np.ndarray] = {}
        writes_outer = np.zeros(n, dtype=np.int64)
        all_fallbacks: list[dict[str, Any]] = []
        fold_cate_weights: list[dict[str, float]] = []
        fold_prop_weights: list[dict[str, float]] = []
        fold_m0_weights: list[dict[str, float]] = []
        fold_m1_weights: list[dict[str, float]] = []
        fold_riesz_w0: list[dict[str, float]] = []
        fold_riesz_w1: list[dict[str, float]] = []
        fold_riesz_ess0: list[float] = []
        fold_riesz_ess1: list[float] = []
        fold_mil_sl_active: list[bool] = []
        fold_gamma_eb: list[float] = []
        fold_t_het: list[float] = []
        fold_eta_clips: list[float] = []
        rmst_floor_rates: list[float] = []
        fold_midpoint_recal: list[dict[str, Any]] = []
        fold_num_clusters: list[int] = []
        fold_num_covs: list[float] = []
        fold_num_cols: list[int] = []
        fold_num_center_applied: list[bool] = []
        fold_num_eff_sim: list[float] = []
        fold_num_eff_seed: list[float] = []
        fold_num_eff_merge: list[float] = []
        fold_mil_cols: list[int] = []
        fold_mil_dina_acc: list[bool] = []
        fold_mil_dina_acc_fits: list[int] = []
        fold_mil_dina_tot_fits: list[int] = []
        fold_mil_times: list[float] = []
        fold_mil_inner_m: list[int] = []
        fold_mil_eff_modes: list[str] = []
        fold_mil_eff_unfreeze: list[int] = []
        fold_mil_epochs: list[float] = []
        fold_mil_splits: list[dict[str, int]] = []
        X_bal_ctx, X_bal_q = study.X_manual_ctx, study.X_manual_q
        if encounters.support is not None:
            X_bal_ctx = _join_support(X_bal_ctx, encounters.support[0])
            X_bal_q = _join_support(X_bal_q, encounters.support[1])

        phrase_ctx = phrase_query = phrase_encoder = None
        if (
            getattr(self, "use_phrase_adjustment", False)
            and study_feat.histories_ctx is not None
            and study_feat.histories_q is not None
        ):
            _use_cf_phrase = bool(getattr(self, "use_copy_forward_dedup", False))
            phrase_ctx = prepare_phrase_inputs(
                study_feat.histories_ctx,
                study_feat.X_manual_ctx,
                exclude_cadence=excl_cad,
                use_copy_forward_dedup=_use_cf_phrase,
            )
            if phrase_ctx.active:
                phrase_query = prepare_phrase_inputs(
                    study_feat.histories_q,
                    study_feat.X_manual_q,
                    exclude_cadence=excl_cad,
                    use_copy_forward_dedup=_use_cf_phrase,
                )
                if getattr(self, "use_phrase_transport", False) and neural_res.active:
                    from .phrase_transport import SentenceEncoder

                    phrase_encoder = SentenceEncoder()

        fold_meta: list[tuple[int, np.ndarray, _BlockBundle]] = []
        fold_kwargs_list: list[dict[str, Any]] = []
        for k in range(K):
            tr = np.where(folds != k)[0]
            va = np.where(folds == k)[0]
            writes_outer[va] += 1

            b_tr, b_va, b_q = base_feat.clone().fit_transform_fold_with_query(study_feat, tr, va, cache=cache)
            bf_tr = _sanitize_blocks(b_tr, len(tr))
            bf_va = _sanitize_blocks(b_va, len(va))
            bf_q = _sanitize_blocks(b_q, n_q)
            if excl_cad:
                bf_tr = _strip_cadence_from_bundle(bf_tr)
                bf_va = _strip_cadence_from_bundle(bf_va)
                bf_q = _strip_cadence_from_bundle(bf_q)

            wide_inner = None
            full_manual_va = None
            full_manual_q = None
            outer_wide_keep = None
            if screening is not None:
                zm = bf_tr.blocks.get("manual")
                width = 0 if zm is None else zm.shape[1]
                reason = "narrow"
                chosen = width
                # Gate on the supplied schema, independent of missing indicators
                # discovered on the wider outer fit.
                if zm is not None and study.d_manual > max(32, math.ceil(math.sqrt(len(tr)))):
                    names = tuple(bf_tr.feature_names["manual"])
                    full_manual_va = bf_va.blocks["manual"]
                    full_manual_q = bf_q.blocks["manual"]
                    _r9_wide_guard = bool(
                        getattr(self, "use_r9_nonlinear_screen", False)
                        or getattr(self, "use_feasibility_gates", False)
                    )
                    wide_inner = WideScreen(
                        zm,
                        names,
                        a_int[tr],
                        y_raw[tr],
                        np.asarray(study.X_manual_ctx[tr], dtype=np.float64),
                        event=(ev_ctx[tr] if (is_rmst and ev_ctx is not None) else None),
                        horizon=(rmst_H if is_rmst else None),
                        min_n_total=(80 if _r9_wide_guard else 20),
                        min_arm_n=(25 if _r9_wide_guard else 4),
                        use_correlated_screen=_r9_wide_guard,
                    )
                    keep, reason = wide_inner.outer()
                    outer_wide_keep = keep
                    chosen = int(keep.sum())
                    bf_tr = _with_selected_manual(bf_tr, zm, names, keep)
                    bf_va = _with_selected_manual(bf_va, bf_va.blocks["manual"], names, keep)
                    bf_q = _with_selected_manual(bf_q, bf_q.blocks["manual"], names, keep)
                screening.append({"fold": k, "input": width, "selected": chosen, "reason": reason})

            encounter_views, encounter_inner = encounters.outer(k, tr, va)
            if encounter_views is not None:
                bf_tr = _with_encounters(bf_tr, encounter_views[0])
                bf_va = _with_encounters(bf_va, encounter_views[1])
                bf_q = _with_encounters(bf_q, encounter_views[2])

            mod_presence_inner: NestedModalityPresence | None = None
            if mod_cache is not None and not excl_cad:
                tr_mod_rows = tuple(mod_cache.ctx[int(i)] for i in tr)
                va_mod_rows = tuple(mod_cache.ctx[int(i)] for i in va)
                mod_map_k = fit_modality_presence_map(tr_mod_rows)
                mod_presence_inner = NestedModalityPresence(tr_mod_rows)
                bf_tr = _with_modality_presence(bf_tr, ModalityPresenceView.transform(mod_map_k, tr_mod_rows))
                bf_va = _with_modality_presence(bf_va, ModalityPresenceView.transform(mod_map_k, va_mod_rows))
                bf_q = _with_modality_presence(bf_q, ModalityPresenceView.transform(mod_map_k, mod_cache.query))

            if num_cache is not None and num_cache.active:
                from oci.swarm_pipeline.neural_numeric import fit_transform_fold_num_km

                fn_res = fit_transform_fold_num_km(
                    num_cache.ctx,
                    num_cache.query,
                    tr,
                    va,
                    max_clusters=int(getattr(self, "num_km_max_clusters", 32)),
                    sim_threshold=float(getattr(self, "num_km_sim_threshold", 0.70)),
                    lexical_num_tr=bf_tr.blocks.get("text_numeric"),
                    enable_anisotropy_centering=bool(getattr(self, "num_km_enable_anisotropy_centering", True)),
                    preserve_nominal_thresholds=bool(getattr(self, "num_km_preserve_nominal_thresholds", False)),
                    use_paraphrase_numkm=bool(getattr(self, "use_paraphrase_numkm", False)),
                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                )
                bf_tr, bf_va, bf_q = _attach_fold_num_km_to_bundles(
                    bf_tr, bf_va, bf_q, fn_res, include_cadence=(not excl_cad)
                )
                fold_num_clusters.append(int(fn_res.n_clusters_kept))
                fold_num_covs.append(float(fn_res.mean_coverage))
                fold_num_cols.append(int(fn_res.Z_tr.shape[1]))
                fold_num_center_applied.append(bool(fn_res.anisotropy_centering_applied))
                fold_num_eff_sim.append(float(fn_res.eff_sim_threshold))
                fold_num_eff_seed.append(float(fn_res.eff_seed_stop_sim))
                fold_num_eff_merge.append(float(fn_res.eff_merge_sim))

            in_folds_k: np.ndarray | None = None
            bf_tr_base_k: _BlockBundle | None = None
            mil_fnames_k: list[str] | None = None
            mil_inner_k: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
            mil_single_k: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
            mil_sub_splits_k: dict[int, np.ndarray] | None = None
            mil_sub_tr_means_k: dict[int, dict[int, dict[str, float]]] | None = None
            mil_int_mode = str(getattr(self, "mil_integration_mode", "concat_legacy"))
            mil_repr_d = int(getattr(self, "mil_repr_dim", 6))
            mil_z_tr_k: np.ndarray | None = None
            mil_z_va_k: np.ndarray | None = None
            mil_z_q_k: np.ndarray | None = None
            if mil_cache is not None and mil_cache.active:
                from oci.swarm_pipeline.neural_mil import fit_transform_fold_mil

                a_tr_k = a_int[tr]
                n_tr_k = len(tr)
                n_min_tr_k = int(min(np.sum(a_tr_k == 0), np.sum(a_tr_k == 1)))
                req_m = max(2, int(getattr(self, "mil_inner_folds", 3)))
                if n_min_tr_k >= 4 * req_m and n_tr_k >= 16 * req_m:
                    m_in_k = req_m
                elif n_min_tr_k >= 12 and n_tr_k >= 60:
                    m_in_k = 3
                else:
                    m_in_k = 2
                in_folds_k = _swap_symmetric_folds(a_tr_k, m_in_k, seed=seed + 101 + k * 31)
                mil_res = fit_transform_fold_mil(
                    mil_cache,
                    tr,
                    va,
                    a_tr_k,
                    y_raw[tr],
                    ot,
                    in_folds_k,
                    t_tr_norm=t_norm_ctx[tr] if t_norm_ctx is not None else None,
                    ev_tr=ev_ctx[tr] if ev_ctx is not None else None,
                    mode=str(getattr(self, "mil_mode", "tier1_frozen")),  # type: ignore[arg-type]
                    device=str(getattr(self, "neural_device", "auto")),
                    top_k_chunks=int(getattr(self, "mil_top_k_chunks", 32)),
                    unfreeze_layers=int(getattr(self, "mil_unfreeze_layers", 6)),
                    max_epochs_tier1=int(getattr(self, "mil_max_epochs_tier1", 32)),
                    max_epochs_tier2=int(getattr(self, "mil_max_epochs_tier2", 10)),
                    seed=seed,
                    fold_k=k,
                    z_cens_tr=bf_tr.compact_matrix() if ot == "rmst" else None,
                )
                if mil_res.Z_tr.shape[1] > 0:
                    bf_tr_base_k = bf_tr
                    mil_fnames_k = list(mil_res.feature_names)
                    mil_inner_k = mil_res.inner_fold_bundles
                    mil_single_k = mil_res.single_fold_bundles
                    mil_sub_splits_k = mil_res.inner_sub_splits
                    mil_sub_tr_means_k = mil_res.inner_sub_tr_means
                    if mil_int_mode == "concat_legacy":
                        from oci.swarm_pipeline.neural_mil import canonicalize_mil_matrix_for_arms

                        bf_tr = _attach_single_mil_block(
                            bf_tr, canonicalize_mil_matrix_for_arms(mil_res.Z_tr, a_tr_k, ot), mil_fnames_k
                        )
                        bf_va = _attach_single_mil_block(
                            bf_va, canonicalize_mil_matrix_for_arms(mil_res.Z_va, a_tr_k, ot), mil_fnames_k
                        )
                        bf_q = _attach_single_mil_block(
                            bf_q, canonicalize_mil_matrix_for_arms(mil_res.Z_q, a_tr_k, ot), mil_fnames_k
                        )
                    else:
                        mil_z_tr_k = mil_res.Z_tr
                        mil_z_va_k = mil_res.Z_va
                        mil_z_q_k = mil_res.Z_q
                        if mil_int_mode == "superlearner_repr":
                            proj_k = _fit_mil_repr_projector(
                                mil_res.Z_tr, mil_fnames_k, ot, max_dim=mil_repr_d
                            )
                            r_tr_k, r_nms_k = _apply_mil_repr_projector(mil_res.Z_tr, proj_k)
                            r_va_k, _ = _apply_mil_repr_projector(mil_res.Z_va, proj_k)
                            r_q_k, _ = _apply_mil_repr_projector(mil_res.Z_q, proj_k)
                            bf_tr = _attach_single_mil_block(bf_tr, r_tr_k, r_nms_k, block_name="neural_mil_repr")
                            bf_va = _attach_single_mil_block(bf_va, r_va_k, r_nms_k, block_name="neural_mil_repr")
                            bf_q = _attach_single_mil_block(bf_q, r_q_k, r_nms_k, block_name="neural_mil_repr")
                fold_mil_cols.append(int(mil_res.Z_tr.shape[1]))
                fold_mil_dina_acc.append(bool(mil_res.dina_accepted))
                fold_mil_dina_acc_fits.append(int(mil_res.dina_accepted_fits))
                fold_mil_dina_tot_fits.append(int(mil_res.dina_total_fits))
                fold_mil_times.append(float(mil_res.fit_time_s))
                fold_mil_inner_m.append(int(m_in_k))
                if mil_res.effective_mode is not None:
                    fold_mil_eff_modes.append(str(mil_res.effective_mode))
                if mil_res.effective_unfreeze_layers is not None:
                    fold_mil_eff_unfreeze.append(int(mil_res.effective_unfreeze_layers))
                fold_mil_epochs.append(float(mil_res.mean_inner_epochs))
                fold_mil_splits.extend(mil_res.split_counts)

            # Hermetically sealed outer-fold kwargs: Y_ctx[va] and A_ctx[va] are NOT PASSED!
            phrase_data = None
            if phrase_ctx is not None and phrase_query is not None:
                phrase_tr = phrase_ctx.take(tr)
                if phrase_tr.active:
                    phrase_data = (phrase_tr, phrase_ctx.take(va), phrase_query)
            sparse_data = None
            if getattr(self, "use_sparse_propensity", False) and study_feat.d_manual:
                assert study_feat.X_manual_ctx is not None and study_feat.X_manual_q is not None
                sparse_data = (study_feat.X_manual_ctx[tr], study_feat.X_manual_ctx[va], study_feat.X_manual_q)
            fold_meta.append((k, va, bf_va))
            fold_kwargs_list.append(
                {
                    "fold_k": k,
                    "bf_tr": bf_tr,
                    "bf_va": bf_va,
                    "bf_q": bf_q,
                    "A_tr_int": a_int[tr],
                    "Y_tr_raw": y_raw[tr],
                    "t_tr_norm": t_norm_ctx[tr] if t_norm_ctx is not None else None,
                    "ev_tr": ev_ctx[tr] if ev_ctx is not None else None,
                    "outcome_type": ot,
                    "mode": self._mode,
                    "alpha_grid": alpha_grid_use,
                    "rmst_n_bins": self.rmst_n_bins,
                    "cf_trees": self.cf_trees,
                    "seed": seed,
                    "continuous_midpoint_recal": self._continuous_midpoint_recal,
                    "exact_unrounded_rmst_edges": self._v32_hardened,
                    "nonneg_linear_recal": self._v32_hardened,
                    "tr_only_het_activation": self._v32_hardened,
                    "v33_deep": self._v33_deep,
                    "v34_hardened": self._v34_hardened,
                    "v35_enhanced": self._v35_enhanced,
                    "use_centered_tensor": getattr(self, "use_centered_tensor", False),
                    "use_mkl_signed_interactions": getattr(self, "use_mkl_signed_interactions", False),
                    "use_sparse_effect": getattr(self, "use_sparse_effect", False),
                    "use_sparse_prior": getattr(self, "use_sparse_prior", False),
                    "use_residual_midpoint": getattr(self, "use_residual_midpoint", False),
                    "phrase_data": phrase_data,
                    "sparse_data": sparse_data,
                    "phrase_encoder": phrase_encoder,
                    "use_phrase_balance": getattr(self, "use_phrase_balance", False),
                    "in_folds_override": in_folds_k,
                    "encounter_inner": encounter_inner,
                    "mod_presence_inner": mod_presence_inner,
                    "wide_inner": wide_inner,
                    "full_manual_va": full_manual_va,
                    "full_manual_q": full_manual_q,
                    "outer_wide_keep": outer_wide_keep,
                    "use_wide_two_tier_cate": bool(use_feas_gates),
                    "use_cross_modal_riesz": bool(getattr(self, "use_cross_modal_riesz", False)),
                    "use_arm_calibration": bool(getattr(self, "use_arm_calibration", False)),
                    "use_r9_nonlinear_screen": bool(getattr(self, "use_r9_nonlinear_screen", False)),
                    "raw_manual_va": (
                        np.asarray(study.X_manual_ctx[va], dtype=np.float64)
                        if (wide_inner is not None and study.X_manual_ctx is not None)
                        else None
                    ),
                    "n_outer_folds": int(K),
                    "bf_tr_base": bf_tr_base_k,
                    "mil_feature_names": mil_fnames_k,
                    "mil_inner_bundles": mil_inner_k,
                    "mil_single_bundles": mil_single_k,
                    "mil_inner_sub_splits": mil_sub_splits_k,
                    "mil_inner_sub_tr_means": mil_sub_tr_means_k,
                    "mil_integration_mode": mil_int_mode,
                    "mil_repr_dim": mil_repr_d,
                    "mil_Z_tr": mil_z_tr_k,
                    "mil_Z_va": mil_z_va_k,
                    "mil_Z_q": mil_z_q_k,
                    "sent_tr": (
                        fold_sent_cache.ctx.slice_rows(tr)
                        if (fold_sent_cache.active and fold_sent_cache.ctx is not None)
                        else None
                    ),
                    "sent_va": (
                        fold_sent_cache.ctx.slice_rows(va)
                        if (fold_sent_cache.active and fold_sent_cache.ctx is not None)
                        else None
                    ),
                    "sent_q": fold_sent_cache.q if fold_sent_cache.active else None,
                }
            )

        fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(
            fold_kwargs_list,
            n_fold_jobs=int(getattr(self, "n_fold_jobs", 1)),
        )
        if fold_parallel_fallback_reason is not None:
            all_fallbacks.append(
                {
                    "stage": "outer_fold_dispatch",
                    "candidate": "process_spawn",
                    "reason": fold_parallel_fallback_reason,
                }
            )

        for (k, va, bf_va), fk in zip(fold_meta, fold_results, strict=True):
            e_oof[va], e_qf[k] = fk.e_va, fk.e_q
            e_oof_raw[va] = fk.e_va_raw if fk.e_va_raw is not None else fk.e_va
            if fk.alpha0_va is not None and fk.alpha1_va is not None:
                alpha0_oof[va] = fk.alpha0_va
                alpha1_oof[va] = fk.alpha1_va
            mu0_oof[va], mu0_qf[k] = fk.mu0_va, fk.mu0_q
            mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q
            delta_oof[va], delta_qf[k] = fk.delta_va, fk.delta_q
            if fk.cate_bag_var_va is not None:
                cate_bag_var_oof[va] = fk.cate_bag_var_va

            for nm, arr_v in fk.cate_experts_va.items():
                if nm not in cate_experts_oof:
                    cate_experts_oof[nm] = np.full(n, np.nan, dtype=np.float64)
                cate_experts_oof[nm][va] = arr_v

            for a in alpha_grid_use:
                deployed_oof[a][0][va], deployed_oof[a][1][va] = fk.deployed_va[a]
                deployed_qf[a][0][k], deployed_qf[a][1][k] = fk.deployed_q[a]

            fold_cate_weights.append(fk.cate_weights)
            fold_prop_weights.append(fk.prop_weights)
            fold_m0_weights.append(fk.outcome_arm0_weights)
            fold_m1_weights.append(fk.outcome_arm1_weights)
            if fk.riesz_weights_arm0:
                fold_riesz_w0.append(fk.riesz_weights_arm0)
            if fk.riesz_weights_arm1:
                fold_riesz_w1.append(fk.riesz_weights_arm1)
            if fk.riesz_ess_arm0 > 0.0:
                fold_riesz_ess0.append(float(fk.riesz_ess_arm0))
            if fk.riesz_ess_arm1 > 0.0:
                fold_riesz_ess1.append(float(fk.riesz_ess_arm1))
            fold_mil_sl_active.append(bool(fk.mil_sl_active))
            fold_gamma_eb.append(fk.gamma_eb_in)
            fold_t_het.append(fk.t_het_in)
            fold_eta_clips.append(fk.eta_clip_k)
            all_fallbacks.extend(fk.fallbacks)
            fold_midpoint_recal.append(fk.midpoint_recal)

            if is_rmst:
                assert fk.rmst_models is not None and t_norm_ctx is not None and ev_ctx is not None
                s0_k, s1_k = fk.rmst_models
                for arm_v, sm in ((0, s0_k), (1, s1_k)):
                    vm = (A[va] < 0.5) if arm_v == 0 else (A[va] >= 0.5)
                    if np.any(vm):
                        vi = va[vm]
                        bf_va_arm = bf_va.slice_rows(np.where(vm)[0])
                        _, yrr_va, fl_r = sm.predict_mu_and_pseudo(
                            bf_va_arm, t_norm_ctx[vi], ev_ctx[vi]
                        )
                        assert yrr_va is not None
                        Y_eval_oof[vi] = yrr_va  # UNCLIPPED!
                        if g_at_t_oof is not None and hasattr(sm, "predict_g_at_t"):
                            g_at_t_oof[vi] = sm.predict_g_at_t(bf_va_arm, t_norm_ctx[vi])
                        rmst_floor_rates.append(fl_r)

        # Strict completeness assertions across all outer folds
        if not np.all(writes_outer == 1):
            raise RuntimeError("Outer fold write-once integrity check failed")
        for nm_arr, arr in (
            ("e_oof", e_oof),
            ("mu0_oof", mu0_oof),
            ("mu1_oof", mu1_oof),
            ("delta_oof", delta_oof),
            ("Y_eval_oof", Y_eval_oof),
            ("e_qf", e_qf),
            ("mu0_qf", mu0_qf),
            ("mu1_qf", mu1_qf),
            ("delta_qf", delta_qf),
        ):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite / unwritten cells detected in {nm_arr}")
        _assert_complete_fold_dict(cate_experts_oof, sorted(cate_experts_oof), n, stage="outer_cate_experts")

        eta_clip_eff = float(np.mean(fold_eta_clips))
        phrase_diagnostics = [r.phrase_basis for r in fold_results if r.phrase_basis]
        pos_diag_extra: dict[str, Any] = {}
        bal_diag_precomputed: dict[str, Any] | None = None
        Z_adj_diag_precomputed: np.ndarray | None = None
        Z_adj_diag_block_slices: dict[str, slice] | None = None
        postfit_feas: Any | None = None
        # Stage 1.5 (V3.4+): Treatment positivity / complete & partial separation support gate!
        # Withholds full-population ATE/CATE point estimates under demonstrable zero-overlap
        # strata (removing the discontinuous 15% cliff via exact zero-counterfactual tail tests)
        # and ALWAYS exports unsupported context/query mass diagnostics.
        if self._v34_hardened:
            # Each context row has exactly one held-out prediction. Only the
            # query predictions are averaged over all outer folds.
            eta_ctx = np.asarray(fold_eta_clips)[folds] if self._v35_enhanced else eta_clip_eff
            at_lo = e_oof <= eta_ctx + 1e-9
            at_hi = e_oof >= 1.0 - eta_ctx - 1e-9
            clip_rate_pos = float(np.mean(at_lo | at_hi))
            ov_margin = max(2.0 * eta_clip_eff, 0.025)
            in_ov = (e_oof > ov_margin) & (e_oof < 1.0 - ov_margin)
            overlap_mass = float(np.mean(in_ov))
            e_q_pos_diag = np.clip(np.mean(e_qf, axis=0), eta_clip_eff, 1.0 - eta_clip_eff)
            q_unsup_lo = e_q_pos_diag <= eta_clip_eff + 1e-9
            q_unsup_hi = e_q_pos_diag >= 1.0 - eta_clip_eff - 1e-9
            q_unsup_mask = q_unsup_lo | q_unsup_hi
            n_q_unsup = int(np.sum(q_unsup_mask))
            n_q_unsup_lo = int(np.sum(q_unsup_lo))
            n_q_unsup_hi = int(np.sum(q_unsup_hi))
            q_unsup_share = float(np.mean(q_unsup_mask)) if n_q > 0 else 0.0
            # Overlap-subpopulation AIPW diagnostic (separating overlap estimand from full-population extrapolation)
            ov_scale = rmst_H if is_rmst else 1.0
            ov_ate_est: float | None = None
            ov_ate_se: float | None = None
            if int(np.sum(in_ov)) >= 12 and int(np.sum(in_ov & (a_int == 0))) >= 4 and int(np.sum(in_ov & (a_int == 1))) >= 4:
                e_ov = e_oof[in_ov]
                a_ov = A[in_ov]
                y_ov = Y_eval_oof[in_ov]
                m0_ov = mu0_oof[in_ov]
                m1_ov = mu1_oof[in_ov]
                if_ov = (m1_ov - m0_ov) + (a_ov / e_ov) * (y_ov - m1_ov) - ((1.0 - a_ov) / (1.0 - e_ov)) * (y_ov - m0_ov)
                if np.all(np.isfinite(if_ov)):
                    ov_ate_est = float(np.mean(if_ov) * ov_scale)
                    ov_ate_se = float(np.std(if_ov, ddof=1) / math.sqrt(float(len(if_ov))) * ov_scale)
            # Exact tie-aware Mann-Whitney U AUROC (no sklearn NameError)
            n1_u = int(np.sum(a_int == 1))
            n0_u = int(np.sum(a_int == 0))
            if n1_u > 0 and n0_u > 0:
                ord_u = np.argsort(e_oof, kind="mergesort")
                s_u = e_oof[ord_u]
                rk_u = np.arange(1.0, len(s_u) + 1.0, dtype=np.float64)
                i_u = 0
                m_u = len(s_u)
                while i_u < m_u:
                    j_u = i_u + 1
                    while j_u < m_u and s_u[j_u] == s_u[i_u]:
                        j_u += 1
                    if j_u > i_u + 1:
                        rk_u[i_u:j_u] = 0.5 * (i_u + 1 + j_u)
                    i_u = j_u
                pos_auroc = float((float(np.sum(rk_u[a_int[ord_u] == 1])) - 0.5 * n1_u * (n1_u + 1)) / float(n1_u * n0_u))
            else:
                pos_auroc = 0.5
            n_lo_clip = int(np.sum(at_lo))
            n_hi_clip = int(np.sum(at_hi))
            n1_in_lo = int(np.sum(a_int[at_lo] == 1)) if n_lo_clip > 0 else 0
            n0_in_hi = int(np.sum(a_int[at_hi] == 0)) if n_hi_clip > 0 else 0
            p1_marg = float(n1_u) / float(max(n, 1))
            p0_marg = 1.0 - p1_marg
            # Context-only strong-positivity smooth tail test against H0: e(x) in [0.04, 0.96]
            # (two-sided Bonferroni alpha = 0.05; testing against a positivity floor rather than
            # marginal treatment rate prevents false abstentions on identifiable smooth weak overlap
            # such as e in [0.04, 0.96] while still rejecting massive zero-counterfactual tails).
            e_pos_floor = 0.04
            p_pos_lo = ((1.0 - e_pos_floor) ** n_lo_clip) if n_lo_clip > 0 else 1.0
            p_pos_hi = ((1.0 - e_pos_floor) ** n_hi_clip) if n_hi_clip > 0 else 1.0
            unrepresented_lo = bool(
                n_lo_clip >= 15
                and (float(n_lo_clip) / float(max(n, 1))) >= 0.03
                and n1_in_lo == 0
                and (2.0 * p_pos_lo < 0.05)
            )
            unrepresented_hi = bool(
                n_hi_clip >= 15
                and (float(n_hi_clip) / float(max(n, 1))) >= 0.03
                and n0_in_hi == 0
                and (2.0 * p_pos_hi < 0.05)
            )
            # Context-only scale-invariant discrete zero-counterfactual stratum check (ZERO query-batch
            # dependence!): checks 1D AND joint low-cardinality cells (catching multi-way discrete
            # conjunctions such as 3-bit all-ones zero-arm cells), combines exact Fisher separation
            # vs complement + materiality, and always records worst_observed_subgroup diagnostics.
            discrete_zero_cell_violation = False
            discrete_zero_cells: list[dict[str, Any]] = []
            observed_empty_arm_strata: list[dict[str, Any]] = []
            detected_discrete_cell_specs: list[tuple[tuple[int, ...], tuple[float, ...], tuple[tuple[float, float], ...]]] = []
            worst_observed_subgroup: dict[str, Any] | None = None
            worst_sub_key: tuple[int, float, float, int] | None = None

            def _record_observed_subgroup(
                source: str,
                n_c: int,
                n0_c: int,
                n1_c: int,
                mean_e_c: float,
            ) -> None:
                nonlocal worst_observed_subgroup, worst_sub_key
                min_arm_c = min(n0_c, n1_c)
                mass_c = float(n_c) / float(max(n, 1))
                ext_score = abs(float(mean_e_c) - 0.5) * 2.0
                cand_k = (
                    1 if min_arm_c == 0 else 0,
                    round(ext_score, 6),
                    round(mass_c, 6),
                    n_c,
                )
                if worst_sub_key is None or cand_k > worst_sub_key:
                    worst_sub_key = cand_k
                    worst_observed_subgroup = {
                        "source": source,
                        "n_cell": int(n_c),
                        "mass_ctx": mass_c,
                        "n0_cell": int(n0_c),
                        "n1_cell": int(n1_c),
                        "min_arm_count": int(min_arm_c),
                        "mean_e_oof": float(mean_e_c),
                        "extrapolation_risk": float(ext_score),
                    }
                if min_arm_c == 0:
                    observed_empty_arm_strata.append(
                        {
                            "source": source,
                            "n_cell": int(n_c),
                            "mass_ctx": mass_c,
                            "missing_arm": 0 if n0_c == 0 else 1,
                            "mean_e_oof": float(mean_e_c),
                        }
                    )

            u0_pos = np.zeros(n, dtype=bool)
            u1_pos = np.zeros(n, dtype=bool)
            if unrepresented_lo:
                u1_pos |= at_lo
                _record_observed_subgroup(
                    "oof_clipped_tail_low", n_lo_clip, n_lo_clip - n1_in_lo, n1_in_lo, float(np.mean(e_oof[at_lo]))
                )
            if unrepresented_hi:
                u0_pos |= at_hi
                _record_observed_subgroup(
                    "oof_clipped_tail_high", n_hi_clip, n0_in_hi, n_hi_clip - n0_in_hi, float(np.mean(e_oof[at_hi]))
                )

            pos_q_thr_hi: float | None = None
            pos_q_thr_lo: float | None = None
            if self._v35_enhanced and n >= 48:
                # Round 3 context-only OOF propensity-quantile zero-arm screening heuristic (#621/#628/A60-5):
                # Bonferroni-adjusted screening heuristic across 12 tail thresholds (e_floor=0.05; NOT an
                # exact selection-adjusted finite-sample FWER test because e_oof uses overlapping folds).
                e_q_pos_grid = (0.04, 0.06, 0.08, 0.12, 0.16, 0.20)
                m_eq_pos = 2 * len(e_q_pos_grid)
                e_q_pos_floor = 0.05
                for q_p in e_q_pos_grid:
                    thr_hi = float(np.quantile(e_oof, 1.0 - q_p))
                    m_hi = e_oof >= thr_hi - 1e-12
                    n_hi_q = int(np.sum(m_hi))
                    n0_hi_q = int(np.sum(a_int[m_hi] == 0))
                    mean_e_hi = float(np.mean(e_oof[m_hi])) if n_hi_q > 0 else 0.5
                    if (
                        n_hi_q >= 15
                        and n_hi_q < n
                        and (float(n_hi_q) / float(n)) >= 0.03
                        and n0_hi_q == 0
                        and mean_e_hi >= 0.85
                        and (float(m_eq_pos) * ((1.0 - e_q_pos_floor) ** n_hi_q) < 0.01)
                    ):
                        unrepresented_hi = True
                        pos_q_thr_hi = thr_hi
                        _record_observed_subgroup(
                            f"oof_prop_quantile_hi_q{int(round(100 * q_p))}",
                            n_hi_q,
                            0,
                            n_hi_q,
                            mean_e_hi,
                        )
                        break
                for q_p in e_q_pos_grid:
                    thr_lo = float(np.quantile(e_oof, q_p))
                    m_lo = e_oof <= thr_lo + 1e-12
                    n_lo_q = int(np.sum(m_lo))
                    n1_lo_q = int(np.sum(a_int[m_lo] == 1))
                    mean_e_lo = float(np.mean(e_oof[m_lo])) if n_lo_q > 0 else 0.5
                    if (
                        n_lo_q >= 15
                        and n_lo_q < n
                        and (float(n_lo_q) / float(n)) >= 0.03
                        and n1_lo_q == 0
                        and mean_e_lo <= 0.15
                        and (float(m_eq_pos) * ((1.0 - e_q_pos_floor) ** n_lo_q) < 0.01)
                    ):
                        unrepresented_lo = True
                        pos_q_thr_lo = thr_lo
                        _record_observed_subgroup(
                            f"oof_prop_quantile_lo_q{int(round(100 * q_p))}",
                            n_lo_q,
                            n_lo_q,
                            0,
                            mean_e_lo,
                        )
                        break

            X_pos_clean: np.ndarray | None = None
            discrete_q: dict[int, np.ndarray] = {}
            discrete_ctx: dict[int, np.ndarray] = {}
            joint_pool_truncated = False
            excluded_small_cell_mass = 0.0
            n_joint_cells_tested = 0
            n_1d_cells_tested = 0
            n_prespecified_strata_tested = 0
            detected_oof_tree_rules: list[tuple[list[tuple[Any, np.ndarray | None, np.ndarray | None, set[int], set[int]]], int, np.ndarray]] = []
            oof_tree_depths_tested: list[int] = []
            p0_cap = min(max(p0_marg, 0.05), 0.90)
            p1_cap = min(max(p1_marg, 0.05), 0.90)

            # 0. Optional caller-prespecified clinical strata (Astra 4915faa0 §1.1 + Astra 0b017be1 §1.2):
            #    literal empirical empty-arm detection (NEVER gated on a relative-to-rest Fisher test
            #    that vanishes under imbalanced background allocation!); supports caller-declared
            #    structural_exclusion_strata and explicit prespecified_empty_arm_policy.
            prespec_empty_mass = 0.0
            prespec_small_mass = 0.0
            if ps_ctx_valid is not None:
                # The partition counts each context patient once, even across
                # many individually immaterial cells.
                labels, index, counts = np.unique(ps_ctx_valid, return_inverse=True, return_counts=True)
                n_prespecified_strata_tested = len(labels)
                treated = np.bincount(index, weights=a_int).astype(np.int64)
                mean_prop = np.bincount(index, weights=e_oof) / counts
                empty = (treated == 0) | (treated == counts)
                prespec_empty_mass = float(counts[empty].sum()) / n
                prespec_small_mass = float(counts[counts < 10].sum()) / n
                for i, ps_val in enumerate(labels):
                    n_c = int(counts[i])
                    n1_c = int(treated[i])
                    n0_c = n_c - n1_c
                    mean_e_c = float(mean_prop[i])
                    _record_observed_subgroup("prespecified_stratum", n_c, n0_c, n1_c, mean_e_c)
                    is_declared_excl = ps_val in structural_exclusion_set
                    if empty[i] and (is_declared_excl or prespec_empty_mass >= 0.02):
                        mass_c = float(n_c) / n
                        n1_rest = n1_u - n1_c
                        n0_rest = n0_u - n0_c
                        alt_ps = "greater" if n0_c == 0 else "less"
                        tbl_ps = [[n1_c, 0], [n1_rest, n0_rest]] if n0_c == 0 else [[0, n0_c], [n1_rest, n0_rest]]
                        p_fish = float(sp_stats.fisher_exact(tbl_ps, alternative=alt_ps).pvalue)
                        p_fish_bonf = float(max(1, n_prespecified_strata_tested)) * p_fish
                        if is_declared_excl or prespecified_empty_arm_policy == "abstain":
                            discrete_zero_cell_violation = True
                            discrete_zero_cells.append(
                                {
                                    "source": "prespecified_stratum",
                                    "trigger": "caller_structural_exclusion" if is_declared_excl else "prespecified_empty_arm",
                                    "stratum": str(ps_val),
                                    "n_cell": n_c,
                                    "mass_ctx": mass_c,
                                    "missing_arm": 0 if n0_c == 0 else 1,
                                    "mean_e_oof": mean_e_c,
                                    "p_fisher_bonf_diag": float(p_fish_bonf),
                                }
                            )

            if X_bal_ctx is not None and X_bal_ctx.ndim == 2 and X_bal_ctx.shape[0] == n and X_bal_ctx.shape[1] > 0:
                X_pos_clean = np.where(np.isfinite(X_bal_ctx), np.asarray(X_bal_ctx, dtype=np.float64), 0.0)
                lc_pos_cols: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
                for j_p, raw_col, raw_query in _support_columns(
                    study.X_manual_ctx, study.X_manual_q, encounters.support,
                ):
                    if self._v35_enhanced:
                        code_pair = _direct_support_codes(raw_col, raw_query)
                        if code_pair is not None:
                            ctx_codes, q_codes = code_pair
                            discrete_ctx[j_p] = ctx_codes
                            lc_pos_cols.append((j_p, ctx_codes, np.unique(ctx_codes), 0.0, 1.0))
                            if q_codes is not None:
                                discrete_q[j_p] = q_codes
                        continue
                    col_p = X_pos_clean[:, j_p]
                    cmin_p, cmax_p = float(np.min(col_p)), float(np.max(col_p))
                    span_p = cmax_p - cmin_p
                    if not math.isfinite(span_p) or span_p <= 0.0:
                        continue
                    col_norm = np.round((col_p - cmin_p) / span_p, 6)
                    uvals = np.unique(col_norm)
                    if 2 <= uvals.size <= 4:
                        lc_pos_cols.append((j_p, col_norm, uvals, cmin_p, span_p))
                        if len(lc_pos_cols) >= 32:
                            break
                n_pos_cells_tested = sum(int(uvals.size) for _, _, uvals, _, _ in lc_pos_cols)
                n_1d_cells_tested = int(n_pos_cells_tested)
                if n_pos_cells_tested > 0:
                    for j_p, col_norm, uvals, cmin_p, span_p in lc_pos_cols:
                        for uv in uvals:
                            cm = col_norm == uv
                            n_c = int(np.sum(cm))
                            if n_c < 10 or n_c >= n:
                                continue
                            n0_c = int(np.sum(a_int[cm] == 0))
                            n1_c = n_c - n0_c
                            mass_c = float(n_c) / float(max(n, 1))
                            mean_e_c = float(np.mean(e_oof[cm]))
                            _record_observed_subgroup(f"1d_col{j_p}", n_c, n0_c, n1_c, mean_e_c)
                            n1_rest = n1_u - n1_c
                            n0_rest = n0_u - n0_c
                            n_rest = max(n1_rest + n0_rest, 1)
                            p1_rest = float(n1_rest) / float(n_rest)
                            if n0_c == 0:
                                p_cell = float(n_pos_cells_tested) * (p1_cap ** n_c)
                                p_fish = float(
                                    sp_stats.fisher_exact([[n1_c, 0], [n1_rest, n0_rest]], alternative="greater").pvalue
                                )
                                p_fish_bonf = float(n_pos_cells_tested) * p_fish
                                sep_ok = mean_e_c >= max(0.88, p1_rest + 0.03)
                                # Empirical zero-arm detection decoupled from modeled-propensity veto (F49-1)
                                emp_hit = bool(n_c >= 24 and mass_c >= 0.04 and p_fish_bonf < 1e-5 and p_cell < 1e-4)
                                stat_or_mat = bool(
                                    emp_hit
                                    or (p_cell < 1e-3 and mean_e_c >= 0.90)
                                    or (sep_ok and p_fish_bonf < 0.01 and n_c >= 14)
                                    or (sep_ok and p_fish_bonf < 0.05 and n_c >= 25 and mass_c >= 0.05)
                                )
                                if stat_or_mat:
                                    discrete_zero_cell_violation = True
                                    discrete_zero_cells.append(
                                        {
                                            "source": "1d_lowcard_cell",
                                            "col": int(j_p),
                                            "n_cell": n_c,
                                            "mass_ctx": mass_c,
                                            "missing_arm": 0,
                                            "mean_e_oof": mean_e_c,
                                            "empirical_without_model_veto": emp_hit,
                                            "p_bonf": float(p_cell),
                                            "p_fisher_bonf": float(p_fish_bonf),
                                        }
                                    )
                                    detected_discrete_cell_specs.append(
                                        ((int(j_p),), (float(uv),), ((cmin_p, span_p),))
                                    )
                            elif n1_c == 0:
                                p_cell = float(n_pos_cells_tested) * (p0_cap ** n_c)
                                p_fish = float(
                                    sp_stats.fisher_exact([[0, n0_c], [n1_rest, n0_rest]], alternative="less").pvalue
                                )
                                p_fish_bonf = float(n_pos_cells_tested) * p_fish
                                sep_ok = mean_e_c <= min(0.12, p1_rest - 0.03)
                                emp_hit = bool(n_c >= 24 and mass_c >= 0.04 and p_fish_bonf < 1e-5 and p_cell < 1e-4)
                                stat_or_mat = bool(
                                    emp_hit
                                    or (p_cell < 1e-3 and mean_e_c <= 0.10)
                                    or (sep_ok and p_fish_bonf < 0.01 and n_c >= 14)
                                    or (sep_ok and p_fish_bonf < 0.05 and n_c >= 25 and mass_c >= 0.05)
                                )
                                if stat_or_mat:
                                    discrete_zero_cell_violation = True
                                    discrete_zero_cells.append(
                                        {
                                            "source": "1d_lowcard_cell",
                                            "col": int(j_p),
                                            "n_cell": n_c,
                                            "mass_ctx": mass_c,
                                            "missing_arm": 1,
                                            "mean_e_oof": mean_e_c,
                                            "empirical_without_model_veto": emp_hit,
                                            "p_bonf": float(p_cell),
                                            "p_fisher_bonf": float(p_fish_bonf),
                                        }
                                    )
                                    detected_discrete_cell_specs.append(
                                        ((int(j_p),), (float(uv),), ((cmin_p, span_p),))
                                    )

                # Exact hierarchical low-cardinality discrete cell check (Astra 8cbc0ed6 §1.1 / A8C-1
                # + Astra 4915faa0 §1.1 / F49-1): ALWAYS includes 2-way & 3-way parents alongside
                # the full joint table (<= 64 cells) AND decouples empirical zero-arm confirmation
                # from modeled-propensity veto so oversmoothed propensity models cannot suppress
                # a materially empty discrete stratum (e.g. 32/512 treated-only 4-bit conjunction).
                if len(lc_pos_cols) >= 2:
                    joint_subsets: list[list[int]] = []
                    all_lc_mat = np.column_stack([cn for _, cn, _, _, _ in lc_pos_cols])
                    if len(lc_pos_cols) <= 8:
                        sub_pool = list(range(len(lc_pos_cols)))
                    elif self._v35_enhanced:
                        joint_pool_truncated = True
                        ranks = [_support_partition_rank(c[1], a_int) for c in lc_pos_cols]
                        ordered = sorted(range(len(ranks)), key=ranks.__getitem__)
                        # Never split an unresolved tie by column or patient order.
                        # The supplementary pair search still considers every pair.
                        cutoff = ranks[ordered[8]]
                        sub_pool = [i for i in ordered[:8] if ranks[i] < cutoff]
                    else:
                        a_cent = A - float(np.mean(A))
                        a_nrm = max(float(np.linalg.norm(a_cent)), 1e-12)
                        lc_mat_all = all_lc_mat
                        lc_keys = _canonical_col_keys(lc_mat_all, sign_canonicalize=True)
                        lc_corrs: list[float] = []
                        for li in range(len(lc_pos_cols)):
                            vc = lc_mat_all[:, li] - float(np.mean(lc_mat_all[:, li]))
                            lc_corrs.append(abs(float(vc @ a_cent)) / max(float(np.linalg.norm(vc)) * a_nrm, 1e-12))
                        sub_pool = sorted(
                            range(len(lc_pos_cols)),
                            key=lambda li: (-round(lc_corrs[li], 7), lc_keys[li]),
                        )[:8]

                    for ia_l in range(len(sub_pool)):
                        for ib_l in range(ia_l + 1, len(sub_pool)):
                            joint_subsets.append([sub_pool[ia_l], sub_pool[ib_l]])
                    if len(sub_pool) >= 3:
                        for ia_l in range(len(sub_pool)):
                            for ib_l in range(ia_l + 1, len(sub_pool)):
                                for ic_l in range(ib_l + 1, len(sub_pool)):
                                    joint_subsets.append([sub_pool[ia_l], sub_pool[ib_l], sub_pool[ic_l]])

                    full_cell_probe: dict[bytes | tuple[float, ...], list[int]] = {}
                    for row_i in range(n):
                        row_key = (all_lc_mat[row_i].tobytes() if self._v35_enhanced
                                   else tuple(float(v) for v in all_lc_mat[row_i]))
                        full_cell_probe.setdefault(row_key, []).append(row_i)
                    excluded_small_cell_mass = float(
                        sum(len(rlist) for rlist in full_cell_probe.values() if len(rlist) < 12)
                    ) / float(max(n, 1))
                    if 4 <= len(lc_pos_cols) <= 8 and len(full_cell_probe) <= 64:
                        joint_subsets.append(list(range(len(lc_pos_cols))))

                    joint_cell_records: list[
                        tuple[tuple[int, ...], tuple[float, ...], tuple[tuple[float, float], ...], np.ndarray]
                    ] = []
                    seen_row_masks: set[bytes] = set()
                    aliased_specs: dict[bytes, list[tuple[Any, ...]]] = {}
                    for sub_ids in joint_subsets:
                        sub_mat = np.column_stack([lc_pos_cols[li][1] for li in sub_ids])
                        cmap: dict[tuple[float, ...], list[int]] = {}
                        for row_i in range(n):
                            cmap.setdefault(tuple(float(v) for v in sub_mat[row_i]), []).append(row_i)
                        if len(cmap) > 64:
                            continue
                        col_orig_t = tuple(int(lc_pos_cols[li][0]) for li in sub_ids)
                        scale_t = tuple((float(lc_pos_cols[li][3]), float(lc_pos_cols[li][4])) for li in sub_ids)
                        for ckey in sorted(cmap.keys()):
                            r_idx = np.asarray(cmap[ckey], dtype=np.int64)
                            msig = r_idx.tobytes()
                            if msig in seen_row_masks:
                                if self._v35_enhanced:
                                    aliased_specs.setdefault(msig, []).append((col_orig_t, ckey, scale_t))
                                continue
                            seen_row_masks.add(msig)
                            joint_cell_records.append((col_orig_t, ckey, scale_t, r_idx))

                    n_joint_tested = len(joint_cell_records)
                    n_joint_cells_tested = int(n_joint_tested)
                    flagged_joint_rows = np.zeros(n, dtype=bool)
                    if n_joint_tested > 0:
                        for col_orig_t, ckey, scale_t, r_idx in joint_cell_records:
                            n_c = int(r_idx.size)
                            if n_c < 12 or n_c >= n:
                                continue
                            n0_c = int(np.sum(a_int[r_idx] == 0))
                            n1_c = n_c - n0_c
                            mass_c = float(n_c) / float(max(n, 1))
                            mean_e_c = float(np.mean(e_oof[r_idx]))
                            _record_observed_subgroup("joint_lowcard_cell", n_c, n0_c, n1_c, mean_e_c)
                            if n0_c != 0 and n1_c != 0:
                                continue
                            if not self._v35_enhanced and bool(np.all(flagged_joint_rows[r_idx])):
                                continue
                            n1_rest = n1_u - n1_c
                            n0_rest = n0_u - n0_c
                            p1_rest = float(n1_rest) / float(max(n1_rest + n0_rest, 1))
                            if n0_c == 0:
                                p_cell = float(n_joint_tested) * (p1_cap ** n_c)
                                p_fish = float(
                                    sp_stats.fisher_exact([[n1_c, 0], [n1_rest, n0_rest]], alternative="greater").pvalue
                                )
                                p_fish_bonf = float(n_joint_tested) * p_fish
                                sep_ok = mean_e_c >= max(0.85, p1_rest + 0.05)
                                emp_hit_j = bool(
                                    n_c >= 24
                                    and mass_c >= 0.04
                                    and p_fish_bonf < 1e-5
                                    and p_cell < 1e-4
                                )
                                hit_j = bool(
                                    emp_hit_j
                                    or (p_cell < 1e-3 and mean_e_c >= 0.88 and n_c >= 16 and mass_c >= 0.04)
                                    or (sep_ok and p_fish_bonf < 0.005 and n_c >= 16 and mass_c >= 0.04)
                                    or (
                                        mean_e_c >= max(0.75, p1_rest + 0.10)
                                        and p_fish_bonf < 1e-5
                                        and p_cell < 1e-4
                                        and n_c >= 24
                                        and mass_c >= 0.05
                                    )
                                )
                                if hit_j:
                                    discrete_zero_cell_violation = True
                                    flagged_joint_rows[r_idx] = True
                                    discrete_zero_cells.append(
                                        {
                                            "source": "joint_lowcard_cell",
                                            "cols": list(col_orig_t),
                                            "n_cell": n_c,
                                            "mass_ctx": mass_c,
                                            "missing_arm": 0,
                                            "mean_e_oof": mean_e_c,
                                            "empirical_without_model_veto": emp_hit_j,
                                            "p_bonf": float(p_cell),
                                            "p_fisher_bonf": float(p_fish_bonf),
                                        }
                                    )
                                    detected_discrete_cell_specs.append((col_orig_t, ckey, scale_t))
                                    if self._v35_enhanced:
                                        detected_discrete_cell_specs.extend(aliased_specs.get(r_idx.tobytes(), ()))
                            else:
                                p_cell = float(n_joint_tested) * (p0_cap ** n_c)
                                p_fish = float(
                                    sp_stats.fisher_exact([[0, n0_c], [n1_rest, n0_rest]], alternative="less").pvalue
                                )
                                p_fish_bonf = float(n_joint_tested) * p_fish
                                sep_ok = mean_e_c <= min(0.15, p1_rest - 0.05)
                                emp_hit_j = bool(
                                    n_c >= 24
                                    and mass_c >= 0.04
                                    and p_fish_bonf < 1e-5
                                    and p_cell < 1e-4
                                )
                                hit_j = bool(
                                    emp_hit_j
                                    or (p_cell < 1e-3 and mean_e_c <= 0.12 and n_c >= 16 and mass_c >= 0.04)
                                    or (sep_ok and p_fish_bonf < 0.005 and n_c >= 16 and mass_c >= 0.04)
                                    or (
                                        mean_e_c <= min(0.25, p1_rest - 0.10)
                                        and p_fish_bonf < 1e-5
                                        and p_cell < 1e-4
                                        and n_c >= 24
                                        and mass_c >= 0.05
                                    )
                                )
                                if hit_j:
                                    discrete_zero_cell_violation = True
                                    flagged_joint_rows[r_idx] = True
                                    discrete_zero_cells.append(
                                        {
                                            "source": "joint_lowcard_cell",
                                            "cols": list(col_orig_t),
                                            "n_cell": n_c,
                                            "mass_ctx": mass_c,
                                            "missing_arm": 1,
                                            "mean_e_oof": mean_e_c,
                                            "empirical_without_model_veto": emp_hit_j,
                                            "p_bonf": float(p_cell),
                                            "p_fisher_bonf": float(p_fish_bonf),
                                        }
                                    )
                                    detected_discrete_cell_specs.append((col_orig_t, ckey, scale_t))
                                    if self._v35_enhanced:
                                        detected_discrete_cell_specs.extend(aliased_specs.get(r_idx.tobytes(), ()))

            # Context-only arm-swap-symmetric K=5 OOF continuous/mixed stable threshold positivity
            # trees at depths {2, 3, 4} on BOTH raw features and unsupervised training-fold 1D
            # Otsu (2-means variance-reduction) threshold partitions (Astra 4915faa0 §1.1 / F49-1):
            # catches continuous cutoffs AND jittered/monotone-recoded multi-way conjunctions
            # without rounding heuristics, modeled-propensity veto, or query-batch dependence!
            def _otsu_threshold_1d_pos(col_v: np.ndarray) -> float:
                s_c = np.sort(col_v)
                n_s = int(s_c.size)
                if n_s < 4 or float(s_c[-1]) <= float(s_c[0]):
                    return float(np.median(s_c)) if n_s > 0 else 0.0
                cs_c = np.cumsum(s_c, dtype=np.float64)
                tot_c = float(cs_c[-1])
                k_c = np.arange(1, n_s, dtype=np.float64)
                valid_c = s_c[:-1] < s_c[1:]
                if not np.any(valid_c):
                    return float(np.median(s_c))
                m1_c = cs_c[:-1] / k_c
                m2_c = (tot_c - cs_c[:-1]) / (float(n_s) - k_c)
                vb_c = np.where(valid_c, k_c * (float(n_s) - k_c) * ((m1_c - m2_c) ** 2), -1.0)
                best_i = int(np.argmax(vb_c))
                return 0.5 * (float(s_c[best_i]) + float(s_c[best_i + 1]))

            if X_pos_clean is not None and n >= 60 and min(n0_u, n1_u) >= 10:
                keep_pos_c = np.ptp(X_pos_clean, axis=0) > 0.0
                if np.any(keep_pos_c):
                    X_pos_u = X_pos_clean[:, keep_pos_c]
                    pos_folds = _swap_symmetric_folds(a_int, 5, seed=seed + 733)
                    pos_tree_depths = (2, 3, 4)
                    oof_tree_depths_tested = list(pos_tree_depths)
                    tree_views = (("otsu", True), ("raw", False))
                    n_tree_tests = 2 * len(pos_tree_depths) * len(tree_views)
                    for d_pos in pos_tree_depths:
                        for view_nm, use_otsu_v in tree_views:
                            in_zero0_oof = np.zeros(n, dtype=bool)
                            in_zero1_oof = np.zeros(n, dtype=bool)
                            fold_trees_d: list[tuple[Any, np.ndarray | None, np.ndarray | None, set[int], set[int]]] = []
                            for k_p in range(5):
                                tr_p = np.where(pos_folds != k_p)[0]
                                va_p = np.where(pos_folds == k_p)[0]
                                if len(tr_p) < 24 or np.unique(a_int[tr_p]).size < 2:
                                    continue
                                msl_p = max(12 if use_otsu_v else 16, int(round((0.03 if use_otsu_v else 0.04) * len(tr_p))))
                                if 2 * msl_p > len(tr_p):
                                    continue
                                X_tr_p = X_pos_u[tr_p]
                                X_va_p = X_pos_u[va_p]
                                sel_p: np.ndarray | None = None
                                if X_tr_p.shape[1] > 24:
                                    sc_p = _marginal_relevance_scores(X_tr_p, a_int[tr_p].astype(np.float64))
                                    sel_p = _universal_screen_cols(X_tr_p, sc_p, mult=1.2, min_k=8, max_k=24)
                                    X_tr_p = X_tr_p[:, sel_p]
                                    X_va_p = X_va_p[:, sel_p]
                                otsu_thrs: np.ndarray | None = None
                                if use_otsu_v:
                                    otsu_thrs = np.array(
                                        [_otsu_threshold_1d_pos(X_tr_p[:, jj]) for jj in range(X_tr_p.shape[1])],
                                        dtype=np.float64,
                                    )
                                    X_tr_p = (X_tr_p > otsu_thrs[None, :]).astype(np.float64)
                                    X_va_p = (X_va_p > otsu_thrs[None, :]).astype(np.float64)
                                clf_p = DecisionTreeClassifier(
                                    max_depth=int(d_pos),
                                    min_samples_leaf=msl_p,
                                    random_state=seed + 739 + 19 * k_p + 7 * int(d_pos) + (101 if use_otsu_v else 0),
                                )
                                clf_p.fit(X_tr_p, a_int[tr_p])
                                tr_lids_p = clf_p.apply(X_tr_p)
                                va_lids_p = clf_p.apply(X_va_p)
                                z0_lids: set[int] = set()
                                z1_lids: set[int] = set()
                                for lid_p in np.unique(tr_lids_p):
                                    ml_p = tr_lids_p == lid_p
                                    n_lp = int(np.sum(ml_p))
                                    if n_lp < msl_p:
                                        continue
                                    n0_lp = int(np.sum(a_int[tr_p[ml_p]] == 0))
                                    if n0_lp == 0:
                                        z0_lids.add(int(lid_p))
                                    elif n0_lp == n_lp:
                                        z1_lids.add(int(lid_p))
                                if z0_lids:
                                    in_zero0_oof[va_p[np.isin(va_lids_p, list(z0_lids))]] = True
                                if z1_lids:
                                    in_zero1_oof[va_p[np.isin(va_lids_p, list(z1_lids))]] = True
                                fold_trees_d.append((clf_p, sel_p, otsu_thrs, z0_lids, z1_lids))

                            for miss_arm, oof_m in ((0, in_zero0_oof), (1, in_zero1_oof)):
                                n_m = int(np.sum(oof_m))
                                mass_m = float(n_m) / float(max(n, 1))
                                if n_m >= 10 and n_m < n:
                                    n0_obs_m = int(np.sum(a_int[oof_m] == 0))
                                    _record_observed_subgroup(
                                        f"oof_positivity_tree_{view_nm}_d{d_pos}",
                                        n_m,
                                        n0_obs_m,
                                        n_m - n0_obs_m,
                                        float(np.mean(e_oof[oof_m])),
                                    )
                                # A smaller but corroborated empty side can
                                # still warn queries without forcing abstention.
                                if n_m < 12 or n_m >= n:
                                    continue
                                n0_m = int(np.sum(a_int[oof_m] == 0))
                                n1_m = n_m - n0_m
                                if (miss_arm == 0 and n0_m != 0) or (miss_arm == 1 and n1_m != 0):
                                    continue
                                n1_rest = n1_u - n1_m
                                n0_rest = n0_u - n0_m
                                p1_rest = float(n1_rest) / float(max(n1_rest + n0_rest, 1))
                                mean_e_m = float(np.mean(e_oof[oof_m]))
                                if miss_arm == 0:
                                    p_f = float(sp_stats.fisher_exact([[n1_m, 0], [n1_rest, n0_rest]], alternative="greater").pvalue)
                                    p_cell_t = float(n_tree_tests) * (p1_cap ** n_m)
                                    e_ok = mean_e_m >= max(0.85, p1_rest + 0.05)
                                    e_hi_ok = mean_e_m >= 0.94
                                else:
                                    p_f = float(sp_stats.fisher_exact([[0, n0_m], [n1_rest, n0_rest]], alternative="less").pvalue)
                                    p_cell_t = float(n_tree_tests) * (p0_cap ** n_m)
                                    e_ok = mean_e_m <= min(0.15, p1_rest - 0.05)
                                    e_hi_ok = mean_e_m <= 0.06
                                p_f_bonf = float(n_tree_tests) * p_f
                                p_floor_m = (1.0 - 0.05) ** n_m
                                emp_tree_hit = bool(
                                    n_m >= 24
                                    and mass_m >= 0.04
                                    and p_f_bonf < 1e-5
                                    and p_cell_t < 1e-4
                                )
                                mod_tree_hit = bool(
                                    e_ok
                                    and p_f_bonf < 1e-4
                                    and ((float(n_tree_tests) * p_floor_m < 0.25) or (n_m >= 32 and e_hi_ok))
                                )
                                hard_hit = n_m >= 24 and mass_m >= 0.04 and (emp_tree_hit or mod_tree_hit)
                                if hard_hit or (e_ok and p_f_bonf < 0.01 and p_cell_t < 1e-3):
                                    detected_oof_tree_rules.append((fold_trees_d, int(miss_arm), keep_pos_c))
                                if hard_hit:
                                    discrete_zero_cell_violation = True
                                    if miss_arm == 0:
                                        u0_pos |= oof_m
                                    else:
                                        u1_pos |= oof_m
                                    discrete_zero_cells.append(
                                        {
                                            "source": f"oof_positivity_tree_{view_nm}_d{d_pos}",
                                            "depth": int(d_pos),
                                            "view": view_nm,
                                            "n_cell": n_m,
                                            "mass_ctx": mass_m,
                                            "missing_arm": int(miss_arm),
                                            "mean_e_oof": mean_e_m,
                                            "empirical_without_model_veto": emp_tree_hit,
                                            "p_fisher_bonf": float(p_f_bonf),
                                            "p_cell_bonf": float(p_cell_t),
                                            "p_pos_floor_005": float(p_floor_m),
                                        }
                                    )

            # Context-only domain-agnostic discrete binary lexical indicator check (ZERO keywords,
            # ZERO query dependence, exact exclude_cadence=True invariance & swap symmetry):
            # checks unique high-prevalence single-token presence strata for deterministic
            # zero-counterfactual separation confirmed by BOTH cross-fitted e_oof and Bonferroni
            # multiplicity on BOTH marginal and positivity-floor probabilities.
            # Finish the search after other triggers to localize every
            # qualifying context term in the query population.
            detected_lexical_indices: list[int] = []
            if cache is not None and cache.ctx_csr is not None:
                M_pos_csr = cache.ctx_csr.all_log_tf
                if M_pos_csr.shape[0] == n and M_pos_csr.shape[1] > 0:
                    df_pos = np.bincount(M_pos_csr.indices, minlength=M_pos_csr.shape[1])
                    min_df_pos = max(25, int(0.05 * n))
                    max_df_pos = int(0.95 * n)
                    cand_lex = [
                        int(j_t)
                        for j_t in np.where((df_pos >= min_df_pos) & (df_pos <= max_df_pos))[0].tolist()
                        if (
                            j_t < len(cache.ctx_symbols)
                            and not cache.ctx_symbols[j_t].startswith("PFX_")
                            and "_" not in cache.ctx_symbols[j_t]
                        )
                    ]
                    if cand_lex:
                        # Vectorized exact zero-arm scan across ALL eligible non-prefix single tokens
                        # (no arbitrary truncation cap; honest Bonferroni denominator over all tested tokens).
                        M_sub_csc = M_pos_csr[:, cand_lex].tocsc()
                        M_bin = M_sub_csc.copy()
                        M_bin.data = np.ones_like(M_bin.data)
                        n_all_c = np.asarray(df_pos[cand_lex], dtype=np.int64)
                        n1_all_c = np.asarray(M_bin.T @ (a_int == 1).astype(np.int64), dtype=np.int64).ravel()
                        n0_all_c = n_all_c - n1_all_c
                        zero_locs = np.where((n0_all_c == 0) | (n1_all_c == 0))[0]
                        if zero_locs.size > 0:
                            n_lex_tested = len(cand_lex)
                            p0_cap = min(max(p0_marg, 0.05), 0.90)
                            p1_cap = min(max(p1_marg, 0.05), 0.90)
                            e_lex_floor = 0.08
                            # Deterministic canonical order: largest stratum first, then token name
                            zero_ord = sorted(
                                zero_locs.tolist(),
                                key=lambda li: (-int(n_all_c[li]), cache.ctx_symbols[cand_lex[li]]),
                            )
                            for loc_i in zero_ord:
                                j_t = cand_lex[loc_i]
                                rows_t = M_sub_csc.indices[M_sub_csc.indptr[loc_i] : M_sub_csc.indptr[loc_i + 1]]
                                n_c = int(rows_t.size)
                                n0_c = int(n0_all_c[loc_i])
                                n1_c = int(n1_all_c[loc_i])
                                n1_rest = n1_u - n1_c
                                n0_rest = n0_u - n0_c
                                p1_rest = float(n1_rest) / float(max(n1_rest + n0_rest, 1))
                                if n0_c == 0:
                                    p_marg_bonf = float(n_lex_tested) * (p1_cap ** n_c)
                                    p_floor_bonf = float(n_lex_tested) * ((1.0 - e_lex_floor) ** n_c)
                                    mean_e_c = float(np.mean(e_oof[rows_t]))
                                    if p_marg_bonf < 1e-4 and p_floor_bonf < 0.05 and mean_e_c >= max(0.85, p1_rest + 0.05):
                                        discrete_zero_cell_violation = True
                                        _record_observed_subgroup("lexical_zero_arm_token", n_c, n0_c, n1_c, mean_e_c)
                                        discrete_zero_cells.append(
                                            {
                                                "lexical_idx": int(j_t),
                                                "n_cell": n_c,
                                                "missing_arm": 0,
                                                "mean_e_oof": mean_e_c,
                                                "p_bonf": float(p_marg_bonf),
                                                "p_pos_floor_bonf": float(p_floor_bonf),
                                            }
                                        )
                                        detected_lexical_indices.append(j_t)
                                elif n1_c == 0:
                                    p_marg_bonf = float(n_lex_tested) * (p0_cap ** n_c)
                                    p_floor_bonf = float(n_lex_tested) * ((1.0 - e_lex_floor) ** n_c)
                                    mean_e_c = float(np.mean(e_oof[rows_t]))
                                    if p_marg_bonf < 1e-4 and p_floor_bonf < 0.05 and mean_e_c <= min(0.15, p1_rest - 0.05):
                                        discrete_zero_cell_violation = True
                                        _record_observed_subgroup("lexical_zero_arm_token", n_c, n0_c, n1_c, mean_e_c)
                                        discrete_zero_cells.append(
                                            {
                                                "lexical_idx": int(j_t),
                                                "n_cell": n_c,
                                                "missing_arm": 1,
                                                "mean_e_oof": mean_e_c,
                                                "p_bonf": float(p_marg_bonf),
                                                "p_pos_floor_bonf": float(p_floor_bonf),
                                            }
                                        )
                                        detected_lexical_indices.append(j_t)
            # Both sparse matrices use the context vocabulary. Check presence
            # after fitting the screen, without changing the study decision.
            if detected_lexical_indices and cache.q_csr is not None:
                q_terms = cache.q_csr.all_log_tf[:, detected_lexical_indices]
                q_unsup_mask |= q_terms.getnnz(axis=1) > 0

            joint_diag = None
            enc_sup_names = (
                encounters.diagnostics[0].names
                if (self._v35_enhanced and encounters.diagnostics is not None)
                else None
            )
            if getattr(self, "use_joint_support", False) or use_feas_gates:
                from .joint_support import joint_assignment_screen

                joint_diag, joint_warning = joint_assignment_screen(
                    study_feat,
                    cache,
                    e_oof=e_oof,
                    encounter_support=encounters.support if self._v35_enhanced else None,
                    encounter_support_names=enc_sup_names,
                    include_univariate_monotone=bool(use_feas_gates),
                    level=(0.025 if use_feas_gates else 0.05),
                )
                q_unsup_mask |= joint_warning
                discrete_zero_cell_violation |= joint_diag["hard"]
                if "context_hit_arm0" in joint_diag:
                    u0_pos |= np.asarray(joint_diag["context_hit_arm0"], dtype=bool)
                if "context_hit_arm1" in joint_diag:
                    u1_pos |= np.asarray(joint_diag["context_hit_arm1"], dtype=bool)
                for family in ("lexical", "factors", "univariate_monotone"):
                    fam_obj = joint_diag.get(family)
                    if not isinstance(fam_obj, Mapping):
                        continue
                    hit = fam_obj.get("strongest")
                    if hit is None:
                        continue
                    n_group = hit["n_cell"]
                    n0_group = n_group if hit["missing_arm"] == 1 else 0
                    _record_observed_subgroup(
                        "joint_" + family, n_group, n0_group, n_group - n0_group, hit["mean_e_oof"]
                    )
                    discrete_zero_cells.append({"source": "joint_" + family, **hit})
            # A separate full two-way scan protects against a zero-marginal
            # interaction missing the capped joint search. Its materiality
            # check sees only context cells. Queries only localize the result.
            material_pairs = _MaterialPairs()
            if self._v35_enhanced:
                pair_warning, pair_diag = _empty_pair_warnings(
                    study.X_manual_ctx, study.X_manual_q, a_int, n_q,
                    material=material_pairs, extra=encounters.support,
                )
                if material_pairs.strongest is not None and not discrete_zero_cell_violation:
                    j, k, vj, vk, absent, tail, marginal = material_pairs.strongest
                    ii = ((discrete_ctx[j] == vj) & (discrete_ctx[k] == vk))
                    count = int(np.sum(ii))
                    mean_e = float(np.mean(e_oof[ii]))
                    if absent == 0:
                        u0_pos |= ii
                    else:
                        u1_pos |= ii
                    _record_observed_subgroup("pair_lowcard_cell", count, count * absent, count * (1-absent), mean_e)
                    discrete_zero_cells.append({
                        "source": "pair_lowcard_cell", "cols": [int(j), int(k)], "n_cell": count,
                        "mass_ctx": count / n, "missing_arm": absent, "mean_e_oof": mean_e,
                        "empirical_without_model_veto": True, "p_bonf": marginal, "p_fisher_bonf": tail,
                    })
                    discrete_zero_cell_violation = True
            else:
                pair_warning, pair_diag = _legacy_empty_pair_warnings(X_bal_ctx, study.X_manual_q, a_int, n_q)
            q_unsup_mask |= pair_warning
            # Read-only query diagnostic: flag query rows falling into any context-detected
            # prespecified (observed empty OR abstention-triggering), discrete, or continuous-OOF-tree
            # zero-arm stratum (NEVER influences context abstention or predictions; strictly row-independent!).
            if ps_q_valid is not None and ps_ctx_valid is not None:
                # A query needs observed rows in both arms of its declared stratum,
                # even for cells below the population-level materiality thresholds.
                for arm in (0, 1):
                    q_unsup_mask |= ~np.isin(ps_q_valid, ps_ctx_valid[a_int == arm])
            if (detected_discrete_cell_specs or detected_oof_tree_rules) and X_bal_q is not None and X_bal_q.shape[0] == n_q:
                X_pos_q_clean = np.where(
                    np.isfinite(X_bal_q), np.asarray(X_bal_q, dtype=np.float64), 0.0
                )
                for col_orig_t, ckey, scale_t in detected_discrete_cell_specs:
                    q_in_cell = np.ones(n_q, dtype=bool)
                    for col_idx_q, uv_t, (cmin_q, span_q) in zip(col_orig_t, ckey, scale_t):
                        if self._v35_enhanced:
                            q_in_cell &= discrete_q[col_idx_q] == uv_t
                        elif col_idx_q < X_pos_q_clean.shape[1] and span_q > 0.0:
                            q_norm = np.round((X_pos_q_clean[:, col_idx_q] - cmin_q) / span_q, 6)
                            q_in_cell &= q_norm == uv_t
                        else:
                            q_in_cell[:] = False
                    q_unsup_mask = q_unsup_mask | q_in_cell
                for fold_trees_d, miss_arm_d, keep_pos_d in detected_oof_tree_rules:
                    if X_pos_q_clean.shape[1] == len(keep_pos_d) and fold_trees_d:
                        Xq_u = X_pos_q_clean[:, keep_pos_d]
                        votes_q = np.zeros(n_q, dtype=np.int64)
                        for clf_p, sel_p, otsu_thrs, z0_lids, z1_lids in fold_trees_d:
                            target_lids = z0_lids if miss_arm_d == 0 else z1_lids
                            if not target_lids:
                                continue
                            Xq_in = Xq_u[:, sel_p] if sel_p is not None else Xq_u
                            if otsu_thrs is not None:
                                Xq_in = (Xq_in > otsu_thrs[None, :]).astype(np.float64)
                            q_lids = clf_p.apply(Xq_in)
                            votes_q += np.isin(q_lids, list(target_lids)).astype(np.int64)
                        min_v_q = max(1, (len(fold_trees_d) + 1) // 2)
                        q_unsup_mask = q_unsup_mask | (votes_q >= min_v_q)
            if pos_q_thr_hi is not None:
                q_unsup_mask = q_unsup_mask | (e_q_pos_diag >= pos_q_thr_hi - 1e-12)
            if pos_q_thr_lo is not None:
                q_unsup_mask = q_unsup_mask | (e_q_pos_diag <= pos_q_thr_lo + 1e-12)
            n_q_unsup = int(np.sum(q_unsup_mask))
            q_unsup_share = float(np.mean(q_unsup_mask)) if n_q > 0 else 0.0

            if worst_observed_subgroup is None and n >= 20:
                # Continuous/pure-embedding designs without discrete cells: record swap-symmetric
                # 5% low/high OOF propensity tail strata so worst_observed_subgroup is always populated.
                k_tail = max(10, int(round(0.05 * float(n))))
                if k_tail < n:
                    ord_e_pos = np.argsort(e_oof, kind="mergesort")
                    for tail_lbl, t_idx in (
                        ("oof_propensity_tail_5pct", ord_e_pos[:k_tail]),
                        ("oof_propensity_tail_5pct", ord_e_pos[-k_tail:]),
                    ):
                        n_t = int(len(t_idx))
                        n0_t = int(np.sum(a_int[t_idx] == 0))
                        _record_observed_subgroup(tail_lbl, n_t, n0_t, n_t - n0_t, float(np.mean(e_oof[t_idx])))

            unassessed_small_cell_warning = bool(excluded_small_cell_mass > 0.25 or prespec_small_mass > 0)
            observed_empty_arm_present = bool(
                len(observed_empty_arm_strata) > 0
                or len(discrete_zero_cells) > 0
                or unrepresented_lo
                or unrepresented_hi
                or (worst_observed_subgroup is not None and int(worst_observed_subgroup["min_arm_count"]) == 0)
            )
            observed_support_diag = {
                "observed_empty_arm_present": observed_empty_arm_present,
                "empirical_zero_arm_detected": observed_empty_arm_present,
                "positivity_abstention_policy_triggered": bool(
                    discrete_zero_cell_violation or unrepresented_lo or unrepresented_hi
                ),
                "prespecified_empty_arm_policy": str(prespecified_empty_arm_policy),
                "n_prespecified_strata_tested": int(n_prespecified_strata_tested),
                "prespecified_empty_arm_mass_ctx": prespec_empty_mass,
                "prespecified_small_cell_mass_ctx": prespec_small_mass,
                "n_1d_cells_tested": int(n_1d_cells_tested),
                **({
                    "joint_screen_truncated": joint_pool_truncated,
                    "material_pair_cells": material_pairs.count,
                } if self._v35_enhanced else {}),
                "n_joint_cells_tested": int(n_joint_cells_tested),
                "oof_tree_depths_tested": list(oof_tree_depths_tested),
                "worst_observed_subgroup": worst_observed_subgroup,
                "observed_empty_arm_strata": observed_empty_arm_strata,
                "discrete_zero_cells": discrete_zero_cells,
            }
            modeled_support_diag = {
                "overlap_population_mass": overlap_mass,
                "overlap_ate_estimate": ov_ate_est,
                "overlap_ate_se": ov_ate_se,
                "unsupported_mass_ctx": clip_rate_pos,
                "n_clipped_low_ctx": n_lo_clip,
                "n_clipped_high_ctx": n_hi_clip,
                "propensity_oof_auroc": pos_auroc,
            }
            pos_diag_extra = {
                "overlap_population_mass": overlap_mass,
                "overlap_ate_estimate": ov_ate_est,
                "overlap_ate_se": ov_ate_se,
                "unsupported_mass_ctx": clip_rate_pos,
                "n_clipped_low_ctx": n_lo_clip,
                "n_clipped_high_ctx": n_hi_clip,
                "n_unsupported_queries": n_q_unsup,
                "unsupported_query_share": q_unsup_share,
                "query_positivity_supported": (~q_unsup_mask).tolist() if n_q > 0 else [],
                "query_empty_pair_warning": pair_warning.tolist(),
                "query_pair_screen": pair_diag,
                "propensity_oof_auroc": pos_auroc,
                "observed_empty_arm_present": observed_empty_arm_present,
                "discrete_zero_cell_violation": discrete_zero_cell_violation,
                "excluded_small_cell_mass": float(excluded_small_cell_mass),
                "n_joint_cells_tested": int(n_joint_cells_tested),
                "unassessed_small_cell_warning": unassessed_small_cell_warning,
                "unassessed_support_note": (
                    "Finite search (prespecified, <=3-way discrete, depth<=4 OOF trees) cannot certify "
                    "positivity when excluded_small_cell_mass is high or for hidden high-order parity."
                ),
                "observed_support": observed_support_diag,
                "modeled_support": modeled_support_diag,
                "worst_observed_subgroup": worst_observed_subgroup,
            }
            if self._v35_enhanced:
                pos_diag_extra["eta_clip_by_fold"] = list(fold_eta_clips)
            if self._v35_enhanced:
                # Preserve fitted activity even on a post-fit withholding.
                # A missing candidate is distinct from an eligible one given
                # zero ensemble weight. The terminal withheld rule is flat.
                numeric_widths = fold_num_cols or [0] * K
                pos_diag_extra["fold_activity"] = [
                    {
                        "numeric_columns": int(width),
                        "attached_widths": r.attached_widths,
                        "attached_encounter_tiers": r.attached_encounter_tiers,
                        "inner_encounter_maps": r.inner_encounter_maps,
                        "inner_encounter_widths": list(r.inner_encounter_widths),
                        "e_phrase": r.prop_weights.get("e_phrase"),
                        "e_sparse_propensity": r.prop_weights.get("e_sparse_propensity"),
                        "m_phrase0": r.outcome_arm0_weights.get("m_phrase"),
                        "m_phrase1": r.outcome_arm1_weights.get("m_phrase"),
                        "sparse_score_r": (
                            r.cate_weights.get("sparse_score_r", 0.0)
                            if "sparse_score_r" in r.cate_experts_va else None
                        ),
                        "sparse_prior_r": (
                            r.cate_weights.get("sparse_prior_r", 0.0)
                            if "sparse_prior_r" in r.cate_experts_va else None
                        ),
                        "effect_attenuation": float(r.gamma_eb_in),
                        "fallbacks": len(r.fallbacks),
                    }
                    for r, width in zip(fold_results, numeric_widths, strict=True)
                ]
            if phrase_diagnostics:
                pos_diag_extra["phrase_adjustment"] = phrase_diagnostics
            if joint_diag is not None:
                pos_diag_extra["support_screen"] = joint_diag
                pos_diag_extra["query_joint_warning"] = joint_warning.tolist()
                pos_diag_extra["query_joint_advisory"] = joint_diag["query_ambiguous"]
            if support_diag is not None:
                pos_diag_extra["conditional_support_diag"] = {
                    "marginal_failed": bool(support_diag.get("marginal_failed", False)),
                    "conditional_failed": bool(support_diag.get("conditional_failed", False)),
                    "rmst_g_km_h_minus": support_diag.get("rmst_g_km_h_minus"),
                    "rmst_n_at_risk_h": support_diag.get("rmst_n_at_risk_h"),
                    "worst_conditional_g_km_h_minus": support_diag.get("worst_conditional_g_km_h_minus"),
                    "max_supported_horizon_by_arm": support_diag.get("max_supported_horizon_by_arm"),
                    "union_pop_unid_rmst_impact_by_arm": support_diag.get("union_pop_unid_rmst_impact_by_arm"),
                    "n_followup_unsupported_queries": support_diag.get("n_followup_unsupported_queries"),
                    "followup_unsupported_query_share": support_diag.get("followup_unsupported_query_share"),
                    "worst_observed_stratum": support_diag.get("worst_observed_stratum"),
                }
                pos_diag_extra["max_supported_horizon_by_arm"] = support_diag.get("max_supported_horizon_by_arm")
                pos_diag_extra["union_pop_unid_rmst_impact_by_arm"] = support_diag.get("union_pop_unid_rmst_impact_by_arm")
                pos_diag_extra["n_followup_unsupported_queries"] = support_diag.get("n_followup_unsupported_queries")
                pos_diag_extra["followup_unsupported_query_share"] = support_diag.get("followup_unsupported_query_share")
                pos_diag_extra["followup_unsupported_query_mask"] = support_diag.get("followup_unsupported_query_mask")
                if "followup_support" in support_diag:
                    pos_diag_extra["followup_support"] = support_diag["followup_support"]
                pos_diag_extra["rmst_support_lrt_diag"] = support_diag.get("rmst_support_lrt_diag")
                pos_diag_extra["prespecified_rmst_strata"] = support_diag.get("prespecified_rmst_strata", [])
                if bool(support_diag.get("unassessed_small_cell_warning", False)):
                    pos_diag_extra["unassessed_small_cell_warning"] = True
            # Strictly context-only positivity gate (NEVER depends on query rows or q_unsup_share!)
            positivity_failed = bool(
                overlap_mass < 0.50
                or clip_rate_pos >= 0.50
                or (pos_auroc >= 0.995 and clip_rate_pos >= 0.25)
                or unrepresented_lo
                or unrepresented_hi
                or discrete_zero_cell_violation
            )

            # Collect full context unsupported masks (u0_pos, u1_pos) for stratified bounds
            if positivity_failed or use_strat_bnds:
                if pos_q_thr_hi is not None:
                    u0_pos |= e_oof >= pos_q_thr_hi - 1e-12
                if pos_q_thr_lo is not None:
                    u1_pos |= e_oof <= pos_q_thr_lo + 1e-12
                if ps_ctx_valid is not None:
                    for dz in discrete_zero_cells:
                        if dz.get("source") == "prespecified_stratum" and "stratum" in dz:
                            pm_c = np.asarray([str(v) == dz["stratum"] for v in ps_ctx_valid], dtype=bool)
                            if int(dz.get("missing_arm", -1)) == 0:
                                u0_pos |= pm_c
                            elif int(dz.get("missing_arm", -1)) == 1:
                                u1_pos |= pm_c
                if detected_discrete_cell_specs and X_pos_clean is not None:
                    for col_orig_t, ckey, scale_t in detected_discrete_cell_specs:
                        c_in_cell = np.ones(n, dtype=bool)
                        for col_idx_c, uv_t, (cmin_c, span_c) in zip(col_orig_t, ckey, scale_t):
                            if self._v35_enhanced and col_idx_c in discrete_ctx:
                                c_in_cell &= discrete_ctx[col_idx_c] == uv_t
                            elif col_idx_c < X_pos_clean.shape[1] and span_c > 0.0:
                                c_in_cell &= np.round((X_pos_clean[:, col_idx_c] - cmin_c) / span_c, 6) == uv_t
                            else:
                                c_in_cell[:] = False
                        if np.any(c_in_cell):
                            if int(np.sum(a_int[c_in_cell] == 0)) == 0:
                                u0_pos |= c_in_cell
                            if int(np.sum(a_int[c_in_cell] == 1)) == 0:
                                u1_pos |= c_in_cell
                if detected_lexical_indices and cache is not None and cache.ctx_csr is not None:
                    c_terms = cache.ctx_csr.all_log_tf[:, detected_lexical_indices]
                    c_lex_m = c_terms.getnnz(axis=1) > 0
                    if np.any(c_lex_m):
                        for j_t in detected_lexical_indices:
                            col_l = cache.ctx_csr.all_log_tf[:, j_t]
                            rm_l = col_l.getnnz(axis=1) > 0
                            if np.any(rm_l):
                                if int(np.sum(a_int[rm_l] == 0)) == 0:
                                    u0_pos |= rm_l
                                if int(np.sum(a_int[rm_l] == 1)) == 0:
                                    u1_pos |= rm_l
                if overlap_mass < 0.50 or clip_rate_pos >= 0.50 or (pos_auroc >= 0.995 and clip_rate_pos >= 0.25):
                    u1_pos |= e_oof <= ov_margin
                    u0_pos |= e_oof >= 1.0 - ov_margin

            # Precompute balance diagnostics + post-fit ATE feasibility gates (I2/I3) when enabled
            if use_feas_gates:
                from .feasibility import (
                    build_feasibility_extra,
                    compute_shape_diagnostics,
                    evaluate_postfit_ate_feasibility,
                )

                all_idx_f = np.arange(n, dtype=np.int64)
                b_d_all, _, b_d_q = base_feat.clone().fit_transform_fold_with_query(
                    study_feat, all_idx_f, all_idx_f[:1], cache=cache
                )
                bf_d = _sanitize_blocks(b_d_all, n)
                bf_d_q = _sanitize_blocks(b_d_q, n_q)
                if excl_cad:
                    bf_d = _strip_cadence_from_bundle(bf_d)
                    bf_d_q = _strip_cadence_from_bundle(bf_d_q)
                if num_cache is not None and num_cache.active:
                    from oci.swarm_pipeline.neural_numeric import fit_transform_fold_num_km

                    fn_df = fit_transform_fold_num_km(
                        num_cache.ctx,
                        num_cache.query,
                        all_idx_f,
                        all_idx_f[:1],
                        max_clusters=int(getattr(self, "num_km_max_clusters", 32)),
                        sim_threshold=float(getattr(self, "num_km_sim_threshold", 0.70)),
                        lexical_num_tr=bf_d.blocks.get("text_numeric"),
                        enable_anisotropy_centering=bool(getattr(self, "num_km_enable_anisotropy_centering", True)),
                        preserve_nominal_thresholds=bool(getattr(self, "num_km_preserve_nominal_thresholds", False)),
                        use_paraphrase_numkm=bool(getattr(self, "use_paraphrase_numkm", False)),
                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                    )
                    bf_d, _, _ = _attach_fold_num_km_to_bundles(
                        bf_d, bf_d.slice_rows(all_idx_f[:1]), bf_d_q,
                        fn_df, include_cadence=(not excl_cad),
                    )
                if encounters.diagnostics is not None:
                    bf_d = _with_encounters(bf_d, encounters.diagnostics[0])
                if mod_cache is not None and not excl_cad:
                    mod_diag_map_p = fit_modality_presence_map(mod_cache.ctx)
                    bf_d = _with_modality_presence(
                        bf_d, ModalityPresenceView.transform(mod_diag_map_p, mod_cache.ctx)
                    )
                Z_adj_diag_precomputed = bf_d.concat()
                Z_adj_diag_block_slices = {}
                adj_nms_f: list[str] = []
                _off_d = 0
                for blk_k in bf_d.block_order:
                    _w_d = int(bf_d.blocks[blk_k].shape[1])
                    if _w_d > 0:
                        Z_adj_diag_block_slices[str(blk_k)] = slice(_off_d, _off_d + _w_d)
                        _off_d += _w_d
                        adj_nms_f.extend(
                            bf_d.feature_names.get(blk_k, [f"{blk_k}__{j}" for j in range(_w_d)])
                        )
                bal_diag_precomputed = _compute_full_adjustment_balance_diagnostics(
                    Z_adj_diag_precomputed,
                    adj_nms_f,
                    A,
                    e_oof,
                    max_mmd_n=(1500 if self._v34_hardened else None),
                    symmetric_cap=self._v35_enhanced,
                )
                from .feasibility import _standardize_shape_matrix

                if (
                    study.X_manual_ctx is not None
                    and study.X_manual_ctx.shape[1] > 0
                    and _standardize_shape_matrix(study.X_manual_ctx).shape[1] > 0
                ):
                    X_shape_in: np.ndarray | None = study.X_manual_ctx
                else:
                    non_text_parts = [
                        bf_d.blocks[bk]
                        for bk in ("longitudinal_ts", "encounter", "text_numeric")
                        if bk in bf_d.blocks and bf_d.blocks[bk].shape[1] > 0
                    ]
                    X_shape_in = np.hstack(non_text_parts) if non_text_parts else None
                shape_diag_pf = compute_shape_diagnostics(
                    X_shape_in,
                    a_int,
                    y_raw,
                    outcome_type=ot,
                    t_norm_ctx=t_norm_ctx,
                    ev_ctx=ev_ctx,
                )
                n_wide_red = sum(1 for rec in (screening or []) if rec.get("reason") == "reduced")
                wide_reduced_maj = bool(
                    screening is not None
                    and len(screening) > 0
                    and n_wide_red >= math.ceil(0.8 * len(screening))
                )
                # Swap-symmetric outer-OOF arm outcome skill (R^2 / Brier skill vs arm mean)
                skill_arms: list[float] = []
                for arm_s in (0, 1):
                    ms_a = a_int == arm_s
                    if int(np.sum(ms_a)) >= 4:
                        ya_s = Y_eval_oof[ms_a]
                        pa_s = mu0_oof[ms_a] if arm_s == 0 else mu1_oof[ms_a]
                        v_null = float(np.var(ya_s))
                        if v_null > 1e-12:
                            mse_a = float(np.mean((ya_s - pa_s) ** 2))
                            skill_arms.append(1.0 - mse_a / v_null)
                out_oof_skill = float(np.mean(skill_arms)) if skill_arms else 0.0
                has_r_pf = bool(np.all(np.isfinite(alpha0_oof)) and np.all(np.isfinite(alpha1_oof)))
                raw_smd_pf = bal_diag_precomputed.get("balance_max_smd_all")
                smd_pf_num = (
                    float(raw_smd_pf)
                    if isinstance(raw_smd_pf, (int, float, np.integer, np.floating))
                    and not isinstance(raw_smd_pf, (bool, np.bool_))
                    and math.isfinite(float(raw_smd_pf))
                    else None
                )
                raw_mmd_pf = bal_diag_precomputed.get("balance_rbf_mmd2_z")
                mmd_pf_num = (
                    float(raw_mmd_pf)
                    if isinstance(raw_mmd_pf, (int, float, np.integer, np.floating))
                    and not isinstance(raw_mmd_pf, (bool, np.bool_))
                    and math.isfinite(float(raw_mmd_pf))
                    else 0.0
                )
                postfit_feas = evaluate_postfit_ate_feasibility(
                    a_int=a_int,
                    outcome_type=ot,
                    e_oof=e_oof,
                    e_oof_raw=e_oof_raw,
                    alpha0_oof=alpha0_oof if has_r_pf else None,
                    alpha1_oof=alpha1_oof if has_r_pf else None,
                    eta_clip=eta_clip_eff,
                    shape_diag=shape_diag_pf,
                    wide_screen_reduced=wide_reduced_maj,
                    prop_auroc=pos_auroc,
                    clip_rate=clip_rate_pos,
                    max_smd=0.0 if smd_pf_num is None else smd_pf_num,
                    rbf_mmd2_z=mmd_pf_num,
                    outcome_oof_skill=out_oof_skill,
                    t_norm_ctx=t_norm_ctx,
                    ev_ctx=ev_ctx,
                    g_at_t_oof=g_at_t_oof,
                    X_bal_ctx=Z_adj_diag_precomputed,
                    solver_failed=False,
                )

            postfit_ate_failed = bool(postfit_feas is not None and postfit_feas.ate_abstained)
            if positivity_failed or postfit_ate_failed:
                all_ate_reasons: list[str] = []
                if positivity_failed:
                    all_ate_reasons.append("treatment_positivity_violation")
                if postfit_feas is not None:
                    all_ate_reasons.extend(postfit_feas.ate_abstention_reasons)
                all_ate_reasons = sorted(set(all_ate_reasons))
                if use_feas_gates:
                    from .feasibility import arbitrate_gate_i3_vs_i4

                    gate_i3_hit = bool(
                        postfit_feas is not None
                        and "collapsed_ess_infeasible" in postfit_feas.ate_abstention_reasons
                    )
                    other_r = [
                        r
                        for r in all_ate_reasons
                        if r not in ("collapsed_ess_infeasible", "treatment_positivity_violation")
                    ]
                    arb_res = arbitrate_gate_i3_vs_i4(
                        gate_i3_triggered=gate_i3_hit,
                        gate_i4_triggered=positivity_failed,
                        a_int=a_int,
                        e_oof_raw=e_oof_raw if np.all(np.isfinite(e_oof_raw)) else e_oof,
                        unsupported_mask_arm0=u0_pos,
                        unsupported_mask_arm1=u1_pos,
                        other_reasons=other_r,
                    )
                    primary_reason = str(arb_res["primary_reason"] or all_ate_reasons[0])
                    force_regime_a = bool(arb_res["force_regime_a"])
                    emp_status = str(arb_res["empirical_support_status"])
                else:
                    primary_reason = (
                        "treatment_positivity_violation"
                        if positivity_failed
                        else all_ate_reasons[0]
                    )
                    force_regime_a = bool(postfit_ate_failed and not positivity_failed)
                    emp_status = None
                id_b_pos: dict[str, Any] = {
                    "overlap_population_mass": overlap_mass,
                    "overlap_ate_estimate": ov_ate_est,
                    "overlap_ate_se": ov_ate_se,
                    "unsupported_mass_ctx": clip_rate_pos,
                    "propensity_clip_rate": clip_rate_pos,
                    "propensity_oof_auroc": pos_auroc,
                    "n_clipped_low": n_lo_clip,
                    "n_clipped_high": n_hi_clip,
                    "n_unsupported_queries": n_q_unsup,
                    "unsupported_query_share": q_unsup_share,
                    "excluded_small_cell_mass": float(excluded_small_cell_mass),
                    "n_joint_cells_tested": int(n_joint_cells_tested),
                    "unassessed_small_cell_warning": unassessed_small_cell_warning,
                    "observed_support": observed_support_diag,
                    "modeled_support": modeled_support_diag,
                    "discrete_zero_cells": discrete_zero_cells,
                }
                if use_strat_bnds:
                    from .encounter_features import fit_encounter_features as _fit_enc_pos
                    from .encounter_splits import View as _EncViewPos
                    from .joint_support import fit_fold_local_positivity_partitions_full
                    from .stratified_bounds import compute_stratified_identification_bounds

                    fp0_pos: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
                    fp1_pos: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
                    fold_x_blocks_pos: dict[int, tuple[np.ndarray, np.ndarray, dict[str, slice]]] | None = None
                    if positivity_failed and (not force_regime_a):
                        # Audit #2a P0-02: Build strictly D_{-k}-local adjustment covariates AND
                        # strictly D_{-k}-local positivity partitions (ZERO full-context leakage!).
                        fold_x_blocks_pos = {}
                        for kf in np.unique(folds):
                            ki = int(kf)
                            tr_k = np.flatnonzero(folds != kf)
                            va_k = np.flatnonzero(folds == kf)
                            if tr_k.size == 0 or va_k.size == 0:
                                continue
                            b_tr_p, b_va_p, b_q_p = base_feat.clone().fit_transform_fold_with_query(
                                study_feat, tr_k, va_k, cache=cache
                            )
                            bf_tr_p = _sanitize_blocks(b_tr_p, int(tr_k.size))
                            bf_va_p = _sanitize_blocks(b_va_p, int(va_k.size))
                            bf_q_p = _sanitize_blocks(b_q_p, n_q)
                            if excl_cad:
                                bf_tr_p = _strip_cadence_from_bundle(bf_tr_p)
                                bf_va_p = _strip_cadence_from_bundle(bf_va_p)
                                bf_q_p = _strip_cadence_from_bundle(bf_q_p)
                            if num_cache is not None and num_cache.active:
                                from oci.swarm_pipeline.neural_numeric import fit_transform_fold_num_km

                                fn_kp = fit_transform_fold_num_km(
                                    num_cache.ctx,
                                    num_cache.query,
                                    tr_k,
                                    va_k,
                                    max_clusters=int(getattr(self, "num_km_max_clusters", 32)),
                                    sim_threshold=float(getattr(self, "num_km_sim_threshold", 0.70)),
                                    lexical_num_tr=bf_tr_p.blocks.get("text_numeric"),
                                    enable_anisotropy_centering=bool(
                                        getattr(self, "num_km_enable_anisotropy_centering", True)
                                    ),
                                    preserve_nominal_thresholds=bool(
                                        getattr(self, "num_km_preserve_nominal_thresholds", False)
                                    ),
                                    use_paraphrase_numkm=bool(getattr(self, "use_paraphrase_numkm", False)),
                                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                                )
                                bf_tr_p, bf_va_p, _ = _attach_fold_num_km_to_bundles(
                                    bf_tr_p, bf_va_p, bf_q_p, fn_kp, include_cadence=(not excl_cad)
                                )
                            if encounters.available and encounters.ctx:
                                tr_h_ep = tuple(encounters.ctx[int(i)] for i in tr_k)
                                va_h_ep = tuple(encounters.ctx[int(i)] for i in va_k)
                                if any(h.encounters is not None for h in tr_h_ep):
                                    if not encounters.rich and encounters.max_terms is None:
                                        em_kp = _fit_enc_pos(tr_h_ep, mode=encounters.mode)
                                    else:
                                        em_kp = _fit_enc_pos(
                                            tr_h_ep,
                                            mode=encounters.mode,
                                            rich=encounters.rich,
                                            max_terms=encounters.max_terms,
                                        )
                                    if em_kp.names:
                                        bf_tr_p = _with_encounters(bf_tr_p, _EncViewPos.transform(em_kp, tr_h_ep))
                                        bf_va_p = _with_encounters(bf_va_p, _EncViewPos.transform(em_kp, va_h_ep))
                            if mod_cache is not None and not excl_cad:
                                tr_mod_p = tuple(mod_cache.ctx[int(i)] for i in tr_k)
                                va_mod_p = tuple(mod_cache.ctx[int(i)] for i in va_k)
                                mm_kp = fit_modality_presence_map(tr_mod_p)
                                bf_tr_p = _with_modality_presence(bf_tr_p, ModalityPresenceView.transform(mm_kp, tr_mod_p))
                                bf_va_p = _with_modality_presence(bf_va_p, ModalityPresenceView.transform(mm_kp, va_mod_p))
                            bs_kp: dict[str, slice] = {}
                            off_kp = 0
                            for blk_kp in bf_tr_p.block_order:
                                w_kp = int(bf_tr_p.blocks[blk_kp].shape[1])
                                if w_kp > 0:
                                    bs_kp[str(blk_kp)] = slice(off_kp, off_kp + w_kp)
                                    off_kp += w_kp
                            fold_x_blocks_pos[ki] = (bf_tr_p.concat(), bf_va_p.concat(), bs_kp)

                        fp0_pos, fp1_pos = fit_fold_local_positivity_partitions_full(
                            study_feat,
                            cache,
                            folds,
                            encounters=encounters if self._v35_enhanced else None,
                            prespecified_strata=ps_ctx_valid,
                            fold_x_blocks=fold_x_blocks_pos,
                            ov_margin=ov_margin,
                        )
                    bnd_reasons = all_ate_reasons if force_regime_a else ["treatment_positivity_violation"]
                    id_b_pos.update(
                        compute_stratified_identification_bounds(
                            outcome_type=ot,
                            a_int=a_int,
                            y_raw=y_raw,
                            t_norm_ctx=t_norm_ctx,
                            ev_ctx=ev_ctx,
                            horizon=rmst_H if is_rmst else None,
                            X_ctx=None if fold_x_blocks_pos is not None else (Z_adj_diag_precomputed if Z_adj_diag_precomputed is not None else X_bal_ctx),
                            unsupported_mask_arm0=None if (positivity_failed and not force_regime_a) else u0_pos,
                            unsupported_mask_arm1=None if (positivity_failed and not force_regime_a) else u1_pos,
                            fold_partitions_arm0=fp0_pos,
                            fold_partitions_arm1=fp1_pos,
                            abstention_reasons=bnd_reasons,
                            positivity_failed=positivity_failed,
                            seed=seed,
                            folds=folds,
                            fold_split_seed_effective=int(seed) + 17,
                            block_slices=(Z_adj_diag_block_slices if Z_adj_diag_precomputed is not None else None),
                            fold_x_blocks=fold_x_blocks_pos,
                            require_explicit_fold_partitions=bool(positivity_failed and (not force_regime_a)),
                        )
                    )
                else:
                    id_b_pos.update(_assignment_support_bounds(study))
                feas_ex_pos: dict[str, Any] = {}
                if use_feas_gates and postfit_feas is not None:
                    from .feasibility import build_feasibility_extra

                    pf_warns = list(prefit_feas.ate_warnings) if prefit_feas is not None else []
                    pf_warns.extend(postfit_feas.ate_warnings)
                    feas_ex_pos = build_feasibility_extra(
                        ate_abstained=True,
                        ate_abstention_reasons=all_ate_reasons,
                        ate_warnings=pf_warns,
                        cate_feasible=False,
                        cate_abstained=True,
                        cate_abstention_reason="ate_abstained",
                        cate_warnings=(),
                        metrics=postfit_feas.metrics,
                        empirical_support_status=emp_status,
                        primary_reason=primary_reason,
                    )
                    if force_regime_a:
                        q_struct_pos = [False] * n_q
                    else:
                        fu_q_unsup = np.zeros(n_q, dtype=bool)
                        if support_diag is not None:
                            fu_m_raw = support_diag.get("followup_unsupported_query_mask")
                            if fu_m_raw is not None and len(fu_m_raw) == n_q:
                                fu_q_unsup = np.asarray(fu_m_raw, dtype=bool)
                        q_struct_pos = (~(q_unsup_mask | fu_q_unsup)).tolist() if n_q > 0 else []
                    feas_ex_pos["query_structural_supported"] = q_struct_pos
                    feas_ex_pos["ctx_mu0_proj"] = None
                    feas_ex_pos["ctx_mu1_proj"] = None
                    feas_ex_pos["ctx_cate_proj"] = None
                    feas_ex_pos["ctx_ate_coherence_err"] = None
                    feas_ex_pos["balance_max_smd"] = smd_pf_num
                return CausalPrediction(
                    mu0=np.full(n_q, np.nan, dtype=np.float64),
                    mu1=np.full(n_q, np.nan, dtype=np.float64),
                    cate=np.full(n_q, np.nan, dtype=np.float64),
                    ate=float("nan"),
                    ate_se=float("nan"),
                    ate_ci_low=float("nan"),
                    ate_ci_high=float("nan"),
                    propensity_q=e_q_pos_diag,
                    extra={
                        **(self._r9_default_diag_extra(n_q) if use_feas_gates else {}),
                        **(
                            {
                                "capture_state_shift": capture_shift_diag,
                                "unseen_modality_capture_query_mask": capture_shift_diag[
                                    "unseen_modality_capture_query_mask"
                                ],
                            }
                            if capture_shift_diag is not None
                            else {}
                        ),
                        "abstained": True,
                        "point_estimate_withheld": True,
                        "abstention_reason": primary_reason,
                        "propensity_clip_rate": clip_rate_pos,
                        "identification_bounds": id_b_pos,
                        "manski_ate_bound": id_b_pos.get("manski_ate_bound"),
                        "ate_bound_low": id_b_pos.get("ate_bound_low"),
                        "ate_bound_high": id_b_pos.get("ate_bound_high"),
                        "exclude_cadence": excl_cad,
                        "n0_ctx": n0,
                        "n1_ctx": n1,
                        **pos_diag_extra,
                        **feas_ex_pos,
                        "eta_clip": eta_clip_eff,
                        "selected_alpha": 0.0,
                        "cate_weights": {"null_anchor": 1.0},
                        "fallbacks": [
                            *all_fallbacks,
                            {"stage": "root", "candidate": "feasibility" if not positivity_failed else "positivity", "reason": primary_reason},
                        ],
                        **self._v32_extra_fields(
                            num_cache,
                            (),
                            (),
                            (),
                            self._oof_gate_margin(n),
                            abstained=True,
                            abstention_reason=primary_reason,
                        ),
                        **(_numeric_cache_record(num_cache) if self._v35_enhanced else {}),
                        **neural_res.to_extra(include_pooling=self._v35_enhanced),
                    },
                )

        # Stage 2: Exact cross-fitted TMLE ATE + boundary-aware variance on untouched outer-OOF predictions
        has_riesz_oof = bool(
            self._v35_enhanced and np.all(np.isfinite(alpha0_oof)) and np.all(np.isfinite(alpha1_oof))
        )
        ate_res = _honest_tmle_ate_and_ci(
            A,
            Y_eval_oof,
            e_oof,
            mu0_oof,
            mu1_oof,
            folds,
            outcome_type=ot,
            eta_clip=eta_clip_eff,
            post_clip_residual=self._v32_hardened,
            use_newcombe_wilson_floor=self._v33_deep,
            t_norm_ctx=t_norm_ctx,
            ev_ctx=ev_ctx,
            use_rmst_boundary_floor=self._v34_hardened,
            alpha0_oof=alpha0_oof if has_riesz_oof else None,
            alpha1_oof=alpha1_oof if has_riesz_oof else None,
            relative_continuous=self._v35_enhanced,
            report_target_sensitivity=self._v35_enhanced,
            v35_enhanced=self._v35_enhanced,
        )
        psi0, psi1, ate_s = ate_res["psi0"], ate_res["psi1"], ate_res["ate"]

        # Stage 3: Unified Deployed-Rule Outer-OOF Selection (exact deployed rule vs constant path)
        gate_margin = self._oof_gate_margin(n)
        out_scale_pre = rmst_H if is_rmst else 1.0
        cate_feas: Any | None = None
        if use_feas_gates:
            from .feasibility import evaluate_cate_feasibility_and_blp

            mu0_c0_oof, mu1_c0_oof = deployed_oof[0.0]
            # Exact unweighted marginal-P_X DR pseudo-outcome for P1-04 DR-BLP calibration slope
            al0_blp = (
                np.clip(alpha0_oof, 1.0, min(1.0 / max(eta_clip_eff, 1e-4), 50.0))
                if has_riesz_oof
                else (1.0 / np.clip(1.0 - e_oof, eta_clip_eff, 1.0))
            )
            al1_blp = (
                np.clip(alpha1_oof, 1.0, min(1.0 / max(eta_clip_eff, 1e-4), 50.0))
                if has_riesz_oof
                else (1.0 / np.clip(e_oof, eta_clip_eff, 1.0))
            )
            phi_dr_blp_oof = (
                (mu1_oof - mu0_oof)
                + A * al1_blp * (Y_eval_oof - mu1_oof)
                - (1.0 - A) * al0_blp * (Y_eval_oof - mu0_oof)
            )
            cate_feas = evaluate_cate_feasibility_and_blp(
                a_int=a_int,
                y_raw=y_raw,
                outcome_type=ot,
                e_oof=e_oof,
                mu0_const_oof=mu0_c0_oof,
                mu1_const_oof=mu1_c0_oof,
                y_eval_oof=Y_eval_oof,
                delta_oof=delta_oof,
                postfit_metrics=postfit_feas.metrics if postfit_feas is not None else {},
                phi_dr_oof=phi_dr_blp_oof,
                out_scale=out_scale_pre,
                t_norm_ctx=t_norm_ctx,
                ev_ctx=ev_ctx,
            )
            if not cate_feas.cate_feasible:
                alpha_star = 0.0
                select_diag = {
                    "z_margin": float(gate_margin),
                    "require_orthogonal_rloss": bool(self._v34_hardened),
                    "alpha_scores": {},
                    "alpha_grid": [float(a) for a in alpha_grid_use],
                    "selected_alpha_pre_collapse": 0.0,
                    "selected_alpha": 0.0,
                    "collapsed_to_s2": False,
                    "oof_loss_by_alpha": [0.0 for _ in alpha_grid_use],
                    "oof_r_loss_gain_by_alpha": [0.0 for _ in alpha_grid_use],
                    "opened": False,
                    "skipped_by_cate_feasibility": list(cate_feas.cate_structural_reasons),
                }
            else:
                alpha_star, select_diag = _select_deployed_rule_oof(
                    alpha_grid_use,
                    deployed_oof,
                    A,
                    Y_eval_oof,
                    outcome_type=ot,
                    z_margin=gate_margin,
                    require_candidate_accepted=self._v32_hardened,
                    e_oof=e_oof if self._v34_hardened else None,
                    require_orthogonal_rloss=self._v34_hardened,
                    unweighted_orth_rloss=self._v35_enhanced,
                    orth_rloss_z_ratio=(0.5 if self._v35_enhanced else 1.0),
                    arms_ok_z=float(getattr(self, "arms_ok_z", 1.0)),
                    oof_folds=folds if self._v35_enhanced else None,
                    relative_continuous=self._v35_enhanced,
                    select_best_once_gate_passes=True,
                    max_alpha_allowed=1.0,
                    cate_bag_var_oof=(cate_bag_var_oof if np.all(np.isfinite(cate_bag_var_oof)) else None),
                )
        else:
            alpha_star, select_diag = _select_deployed_rule_oof(
                alpha_grid_use,
                deployed_oof,
                A,
                Y_eval_oof,
                outcome_type=ot,
                z_margin=gate_margin,
                require_candidate_accepted=self._v32_hardened,
                e_oof=e_oof if self._v34_hardened else None,
                require_orthogonal_rloss=self._v34_hardened,
                unweighted_orth_rloss=self._v35_enhanced,
                orth_rloss_z_ratio=(0.5 if self._v35_enhanced else 1.0),
                arms_ok_z=float(getattr(self, "arms_ok_z", 1.0)),
                oof_folds=folds if self._v35_enhanced else None,
                relative_continuous=self._v35_enhanced,
            )

        # Stage 4: Exact Joint Box + Moment Coherence Projection (context standardization -> query)
        out_scale = rmst_H if is_rmst else 1.0
        ctx_outcome_scale_ref = (
            rmst_H if is_rmst else (1.0 if ot == "binary" else max(float(np.std(y_raw)), 1e-12))
        )

        def _project_pair(u0_c: np.ndarray, u1_c: np.ndarray, u0_e: np.ndarray, u1_e: np.ndarray, a_sel: float):
            if self._v35_enhanced and a_sel <= 0.0:
                return project_constant_contrast_box_and_moments(
                    u0_c, u1_c, u0_e, u1_e, psi0, psi1, is_bounded=is_bnd, lo=0.0, hi=1.0
                )
            if bool(getattr(self, "use_arm_calibration", False)) and a_sel > 0.0 and is_rmst:
                return project_logit_moment_arms(
                    u0_c, u1_c, u0_e, u1_e, psi0, psi1
                )
            if self._v34_hardened:
                if ot == "binary" and bool(getattr(self, "use_arm_calibration", False)):
                    lo_b = min(1e-5, float(psi0), float(psi1))
                    hi_b = max(1.0 - 1e-5, float(psi0), float(psi1))
                else:
                    lo_b, hi_b = 0.0, 1.0
                return project_midpoint_preserving_arms(
                    u0_c, u1_c, u0_e, u1_e, psi0, psi1, is_bounded=is_bnd, lo=lo_b, hi=hi_b,
                    relative_continuous=self._v35_enhanced,
                )
            if self._v33_deep and a_sel <= 0.0:
                return project_constant_contrast_box_and_moments(
                    u0_c, u1_c, u0_e, u1_e, psi0, psi1, is_bounded=is_bnd, lo=0.0, hi=1.0
                )
            return project_joint_box_and_moments(
                u0_c, u1_c, u0_e, u1_e, psi0, psi1, is_bounded=is_bnd, lo=0.0, hi=1.0
            )

        u0_ctx_sel, u1_ctx_sel = deployed_oof[alpha_star]
        u0_q_sel = np.mean(deployed_qf[alpha_star][0], axis=0)
        u1_q_sel = np.mean(deployed_qf[alpha_star][1], axis=0)

        mu0_ctx_proj, mu1_ctx_proj, tau_ctx_proj = _project_pair(
            u0_ctx_sel, u1_ctx_sel, u0_ctx_sel, u1_ctx_sel, alpha_star
        )
        collapsed_flat_cate = False
        # M1i §2.5 (P0-F01 / P1-D09): Translation-invariant centered-dispersion S2/S3 opening check
        # separated strictly from float64 arm-subtraction coherence!
        if use_feas_gates and alpha_star > 0.0 and float(np.ptp(tau_ctx_proj * out_scale)) <= 1e-7 * ctx_outcome_scale_ref:
            alpha_pre_col = float(alpha_star)
            alpha_star = 0.0
            collapsed_flat_cate = True
            if isinstance(select_diag, dict):
                select_diag["selected_alpha_pre_collapse"] = alpha_pre_col
                select_diag["selected_alpha"] = 0.0
                select_diag["collapsed_to_s2"] = True
                select_diag["opened"] = False
            u0_ctx_sel, u1_ctx_sel = deployed_oof[0.0]
            u0_q_sel = np.mean(deployed_qf[0.0][0], axis=0)
            u1_q_sel = np.mean(deployed_qf[0.0][1], axis=0)
            mu0_ctx_proj, mu1_ctx_proj, tau_ctx_proj = _project_pair(
                u0_ctx_sel, u1_ctx_sel, u0_ctx_sel, u1_ctx_sel, 0.0
            )

        mu0_q_out, mu1_q_out, tau_q_out = _project_pair(
            u0_ctx_sel, u1_ctx_sel, u0_q_sel, u1_q_sel, alpha_star
        )
        ate_scaled_val = float(ate_s * out_scale)
        ctx_mu0_scaled = (mu0_ctx_proj * out_scale).astype(np.float64, copy=False)
        ctx_mu1_scaled = (mu1_ctx_proj * out_scale).astype(np.float64, copy=False)
        ctx_cate_scaled = (
            np.full(n, ate_scaled_val, dtype=np.float64)
            if (use_feas_gates and alpha_star <= 0.0)
            else (tau_ctx_proj * out_scale).astype(np.float64, copy=False)
        )
        tau_q_scaled = (
            np.full(n_q, ate_scaled_val, dtype=np.float64)
            if (use_feas_gates and alpha_star <= 0.0)
            else (tau_q_out * out_scale).astype(np.float64, copy=False)
        )
        ctx_ate_coherence_err = float(abs(float(np.mean(ctx_cate_scaled)) - ate_scaled_val))
        e_q_out = np.clip(np.mean(e_qf, axis=0), eta_clip_eff, 1.0 - eta_clip_eff)

        # Aggregate propensity, arm-outcome, and CATE simplex weights across folds cleanly.
        # Preserve explicit 0.0 for every active candidate in an eligible stack (Astra 0b017be1 §3.3 / A0B-3);
        # ineligible stacks (e.g. RMST arm-outcome models) remain empty {}.
        def _mean_weight_dict(dicts: list[dict[str, float]]) -> dict[str, float]:
            keys_all = sorted({k for d in dicts for k in d})
            if not dicts or not keys_all:
                return {}
            return {
                k: float(np.mean([d.get(k, 0.0) for d in dicts]))
                for k in keys_all
            }

        mean_cate_w = _mean_weight_dict(fold_cate_weights)
        mean_prop_w = _mean_weight_dict(fold_prop_weights)
        mean_m0_w = _mean_weight_dict(fold_m0_weights)
        mean_m1_w = _mean_weight_dict(fold_m1_weights)
        mean_riesz_w0 = _mean_weight_dict(fold_riesz_w0)
        mean_riesz_w1 = _mean_weight_dict(fold_riesz_w1)
        v33_extra: dict[str, Any] = {}
        if self._v33_deep:
            # Read-only post-prediction full-adjustment-set balance diagnostics (never touches predictions!)
            if self._v34_hardened and bal_diag_precomputed is not None:
                bal_diag = bal_diag_precomputed
            else:
                all_idx = np.arange(n, dtype=np.int64)
                b_diag_all, _, b_diag_q = base_feat.clone().fit_transform_fold_with_query(
                    study_feat, all_idx, all_idx[:1], cache=cache
                )
                bf_diag = _sanitize_blocks(b_diag_all, n)
                bf_diag_q = _sanitize_blocks(b_diag_q, n_q)
                if excl_cad:
                    bf_diag = _strip_cadence_from_bundle(bf_diag)
                    bf_diag_q = _strip_cadence_from_bundle(bf_diag_q)
                if num_cache is not None and num_cache.active:
                    from oci.swarm_pipeline.neural_numeric import fit_transform_fold_num_km

                    fn_d = fit_transform_fold_num_km(
                        num_cache.ctx,
                        num_cache.query,
                        all_idx,
                        all_idx[:1],
                        max_clusters=int(getattr(self, "num_km_max_clusters", 32)),
                        sim_threshold=float(getattr(self, "num_km_sim_threshold", 0.70)),
                        lexical_num_tr=bf_diag.blocks.get("text_numeric"),
                        enable_anisotropy_centering=bool(getattr(self, "num_km_enable_anisotropy_centering", True)),
                        preserve_nominal_thresholds=bool(getattr(self, "num_km_preserve_nominal_thresholds", False)),
                        use_paraphrase_numkm=bool(getattr(self, "use_paraphrase_numkm", False)),
                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                    )
                    bf_diag, _, _ = _attach_fold_num_km_to_bundles(
                        bf_diag, bf_diag.slice_rows(all_idx[:1]), bf_diag_q,
                        fn_d, include_cadence=(not excl_cad),
                    )
                if encounters.diagnostics is not None:
                    bf_diag = _with_encounters(bf_diag, encounters.diagnostics[0])
                if mod_cache is not None and not excl_cad:
                    mod_diag_map = fit_modality_presence_map(mod_cache.ctx)
                    bf_diag = _with_modality_presence(
                        bf_diag, ModalityPresenceView.transform(mod_diag_map, mod_cache.ctx)
                    )
                Z_adj_diag = bf_diag.concat()
                adj_names: list[str] = []
                for blk_k in bf_diag.block_order:
                    if bf_diag.blocks[blk_k].shape[1] > 0:
                        adj_names.extend(bf_diag.feature_names.get(blk_k, [f"{blk_k}__{j}" for j in range(bf_diag.blocks[blk_k].shape[1])]))
                bal_diag = _compute_full_adjustment_balance_diagnostics(
                    Z_adj_diag,
                    adj_names,
                    A,
                    e_oof,
                    max_mmd_n=(1500 if self._v34_hardened else None),
                    symmetric_cap=self._v35_enhanced,
                )
            se_floor_method: str | None = None
            if ot == "binary":
                se_floor_method = "newcombe_wilson"
            elif ot == "rmst" and self._v34_hardened:
                se_floor_method = "newcombe_wilson_rmst"
            v33_extra = {
                "exclude_cadence": excl_cad,
                "n_fold_jobs": int(getattr(self, "n_fold_jobs", 1)),
                "fold_parallel_backend": fold_parallel_backend,
                "point_estimate_withheld": False,
                "ate_bound_low": None,
                "ate_bound_high": None,
                "se_boundary_floor_method": se_floor_method,
                "balance_max_smd_all": bal_diag["balance_max_smd_all"],
                "balance_rms_smd_all": bal_diag["balance_rms_smd_all"],
                "balance_missingness_max_smd": bal_diag["balance_missingness_max_smd"],
                "balance_rbf_mmd2": bal_diag["balance_rbf_mmd2"],
                "balance_rbf_mmd2_z": bal_diag["balance_rbf_mmd2_z"],
                "ess_arm0": bal_diag["ess_arm0"],
                "ess_arm1": bal_diag["ess_arm1"],
                "e_quantiles_arm0": bal_diag["e_quantiles_arm0"],
                "e_quantiles_arm1": bal_diag["e_quantiles_arm1"],
            }
            if self._v34_hardened:
                v33_extra["balance_mmd_n_used"] = bal_diag.get("balance_mmd_n_used")
                if support_diag is not None:
                    v33_extra["rmst_support_diag"] = support_diag
                v33_extra["num_km_anisotropy_centering_enabled"] = bool(
                    getattr(self, "num_km_enable_anisotropy_centering", True)
                )
                v33_extra["num_km_preserve_nominal_thresholds"] = bool(
                    getattr(self, "num_km_preserve_nominal_thresholds", False)
                )
                v33_extra["num_km_anisotropy_centering_applied"] = (
                    any(fold_num_center_applied) if fold_num_center_applied else False
                )
                v33_extra["num_km_eff_sim_threshold"] = (
                    float(np.mean(fold_num_eff_sim)) if fold_num_eff_sim else float(getattr(self, "num_km_sim_threshold", 0.70))
                )
                v33_extra["num_km_eff_seed_stop_sim"] = (
                    float(np.mean(fold_num_eff_seed)) if fold_num_eff_seed else None
                )
                v33_extra["num_km_eff_merge_sim"] = (
                    float(np.mean(fold_num_eff_merge)) if fold_num_eff_merge else None
                )
            if self._v35_enhanced:
                v33_extra["balance_weight_source"] = "inverse_propensity"
                v33_extra["target_factor0"] = ate_res["target_factor0"]
                v33_extra["target_factor1"] = ate_res["target_factor1"]
                se_fixed = ate_res["se_fixed_target"]
                v33_extra["se_fixed_target"] = None if se_fixed is None else se_fixed * out_scale
                v33_extra["riesz_weights_arm0"] = mean_riesz_w0
                if ot == "continuous":
                    v33_extra["zero_influence_warning"] = ate_res["zero_influence_warning"]
                v33_extra["riesz_weights_arm1"] = mean_riesz_w1
                v33_extra["riesz_ess_arm0"] = float(ate_res["riesz_ess_arm0_within"])
                v33_extra["riesz_ess_arm1"] = float(ate_res["riesz_ess_arm1_within"])
                v33_extra["riesz_balance_residual_arm0"] = float(ate_res["riesz_balance_residual_arm0"])
                v33_extra["riesz_balance_residual_arm1"] = float(ate_res["riesz_balance_residual_arm1"])
                v33_extra["riesz_sum_inv_median_dev"] = float(ate_res["riesz_sum_inv_median_dev"])
                v33_extra["riesz_sum_inv_max_dev"] = float(ate_res["riesz_sum_inv_max_dev"])
                v33_extra["nu_ipw"] = float(ate_res["nu_ipw"])
                v33_extra["ess_ate_harmonic_diag"] = float(ate_res["ess_ate_harmonic_diag"])
                v33_extra["ess_ate_note"] = str(ate_res["ess_ate_note"])
                max_tr_sent_uniq = 0
                if fold_sent_cache.active and fold_sent_cache.ctx is not None:
                    _pall_c = fold_sent_cache.ctx.pat_all
                    for _kf in range(K):
                        _tr_ids = np.where(folds != _kf)[0]
                        _u_k = len({u for _ii in _tr_ids for u in _pall_c[int(_ii)]})
                        if _u_k > max_tr_sent_uniq:
                            max_tr_sent_uniq = _u_k
                v33_extra["sentence_nystrom_active"] = bool(max_tr_sent_uniq > SENTENCE_SET_MAX_EXACT_SENTENCES)
                v33_extra["sentence_nystrom_max_tr_unique"] = int(max_tr_sent_uniq)
                v33_extra["sentence_nystrom_max_exact_sentences"] = int(SENTENCE_SET_MAX_EXACT_SENTENCES)
                v33_extra["_oof_audit_arrays"] = {
                    "e_oof": np.asarray(e_oof, dtype=np.float64).tolist(),
                    "alpha0_oof": (
                        np.asarray(alpha0_oof, dtype=np.float64)
                        if has_riesz_oof
                        else np.clip(1.0 / np.clip(1.0 - e_oof, eta_clip_eff, 1.0), 1.0, 50.0)
                    ).tolist(),
                    "alpha1_oof": (
                        np.asarray(alpha1_oof, dtype=np.float64)
                        if has_riesz_oof
                        else np.clip(1.0 / np.clip(e_oof, eta_clip_eff, 1.0), 1.0, 50.0)
                    ).tolist(),
                    "mu0_oof": (np.asarray(mu0_oof, dtype=np.float64) * out_scale).tolist(),
                    "mu1_oof": (np.asarray(mu1_oof, dtype=np.float64) * out_scale).tolist(),
                }
                if mil_cache is not None:
                    mil_actually_active = bool(mil_cache.active and any(c > 0 for c in fold_mil_cols))
                    mil_fb_reason = mil_cache.fallback_reason
                    if mil_cache.active and not mil_actually_active and mil_fb_reason is None:
                        mil_fb_reason = "insufficient_tr_rows_for_mil"
                    v33_extra["neural_mil_active"] = mil_actually_active
                    v33_extra["neural_mil_requested_mode"] = str(getattr(self, "mil_mode", "tier1_frozen"))
                    v33_extra["neural_mil_integration_mode"] = str(getattr(self, "mil_integration_mode", "superlearner"))
                    v33_extra["neural_mil_sl_active_folds"] = int(sum(fold_mil_sl_active))
                    v33_extra["neural_mil_mode"] = (
                        fold_mil_eff_modes[0] if (mil_actually_active and fold_mil_eff_modes) else None
                    )
                    v33_extra["neural_mil_effective_unfreeze_layers"] = (
                        int(fold_mil_eff_unfreeze[0]) if (mil_actually_active and fold_mil_eff_unfreeze) else None
                    )
                    v33_extra["neural_mil_model_path"] = mil_cache.model_path
                    v33_extra["neural_mil_weights_sha256"] = mil_cache.weights_sha256
                    v33_extra["neural_mil_tokenizer_sha256"] = mil_cache.tokenizer_sha256
                    v33_extra["neural_mil_device_used"] = mil_cache.device_used
                    v33_extra["neural_mil_fallback_reason"] = mil_fb_reason
                    v33_extra["neural_mil_inner_folds"] = (
                        int(fold_mil_inner_m[0]) if (mil_actually_active and fold_mil_inner_m) else None
                    )
                    v33_extra["neural_mil_n_features"] = int(max(fold_mil_cols)) if fold_mil_cols else 0
                    v33_extra["neural_mil_n_unique_chunks"] = int(len(mil_cache.uniq_chunks))
                    v33_extra["neural_mil_max_length"] = int(mil_cache.max_length)
                    v33_extra["neural_mil_dina_accepted_folds"] = int(sum(fold_mil_dina_acc))
                    v33_extra["neural_mil_dina_accepted_fits"] = int(sum(fold_mil_dina_acc_fits))
                    v33_extra["neural_mil_dina_total_fits"] = int(sum(fold_mil_dina_tot_fits))
                    v33_extra["neural_mil_mean_inner_epochs"] = (
                        round(float(np.mean(fold_mil_epochs)), 2) if fold_mil_epochs else 0.0
                    )
                    v33_extra["neural_mil_split_counts"] = fold_mil_splits
                    v33_extra["neural_mil_encode_time_s"] = round(float(mil_cache.encode_time_s), 2)
                    v33_extra["neural_mil_fit_time_s"] = round(float(sum(fold_mil_times)), 2)
                else:
                    v33_extra["neural_mil_active"] = False
                    v33_extra["neural_mil_mode"] = None
                    v33_extra["neural_mil_effective_unfreeze_layers"] = None
        else:
            bal_diag = _compute_weighted_balance_diagnostics(X_bal_ctx, A, e_oof)
        v31_extra: dict[str, Any] = {}
        if self._continuous_midpoint_recal:
            v31_extra["midpoint_recalibration"] = fold_midpoint_recal
            v31_extra["oof_gate_margin"] = float(gate_margin)
        if bool(getattr(self, "use_arm_calibration", False)):
            _qf0_sel = np.asarray(deployed_qf[alpha_star][0], dtype=np.float64)
            _qf1_sel = np.asarray(deployed_qf[alpha_star][1], dtype=np.float64)
            _fold_disp = float(
                max(
                    float(np.mean(np.std(_qf0_sel, axis=0))) if _qf0_sel.size > 0 else 0.0,
                    float(np.mean(np.std(_qf1_sel, axis=0))) if _qf1_sel.size > 0 else 0.0,
                )
            )
            _final_shift = (
                float(
                    max(
                        float(np.max(np.abs(mu0_q_out - u0_q_sel))),
                        float(np.max(np.abs(mu1_q_out - u1_q_sel))),
                    )
                )
                if len(mu0_q_out) > 0
                else 0.0
            )
            v31_extra["arm_calibration"] = {
                "enabled": True,
                "folds": [fk.arm_cal_diag for fk in fold_results],
                "projection_mode": (
                    "constant_contrast_box"
                    if alpha_star <= 0.0
                    else (
                        "logit_moment"
                        if is_rmst
                        else ("midpoint_preserving" if is_bnd else "affine_moment")
                    )
                ),
                "stage_b_fold_dispersion": _fold_disp,
                "stage_b_final_targeting_shift": _final_shift,
            }
        if capture_shift_diag is not None:
            v31_extra["capture_state_shift"] = capture_shift_diag
            v31_extra["unseen_modality_capture_query_mask"] = capture_shift_diag["unseen_modality_capture_query_mask"]
        feas_rel_extra: dict[str, Any] = {}
        if use_feas_gates:
            from .feasibility import build_feasibility_extra

            ate_w_all = list(prefit_feas.ate_warnings) if prefit_feas is not None else []
            if postfit_feas is not None:
                ate_w_all.extend(postfit_feas.ate_warnings)
            if bool(ate_res.get("sparse_outcome_warning", False)):
                ate_w_all.append("sparse_outcome_warning")
            met_all = dict(postfit_feas.metrics) if postfit_feas is not None else {"n_ctx": n, "n0": n0, "n1": n1}
            if cate_feas is not None:
                met_all.update(
                    {
                        "n_eff_cate_overlap": cate_feas.n_eff_cate_overlap,
                        "cate_mdes_oracle_1dof_lb": cate_feas.cate_mdes_oracle_1dof_lb,
                        "cate_oof_dr_blp_slope": cate_feas.dr_blp_slope,
                        "cate_oof_dr_blp_se": cate_feas.dr_blp_se,
                        "cate_oof_rob_blp_slope": cate_feas.rob_blp_slope,
                        "cate_oof_rob_blp_se": cate_feas.rob_blp_se,
                    }
                )
            cate_ab_flag = bool(alpha_star <= 0.0)
            if cate_feas is not None and not cate_feas.cate_feasible:
                cate_ab_reason: str | None = cate_feas.cate_structural_reasons[0]
            elif collapsed_flat_cate:
                cate_ab_reason = "degenerate_flat_ctx_cate"
            elif cate_ab_flag:
                cate_ab_reason = "null_or_underpowered_hte_gate_closed"
            else:
                cate_ab_reason = None
            extra_w_rel: list[str] = []
            if getattr(self, "encounter_mode", "off") != "off" and encounters.unseen_query_feed_states():
                extra_w_rel.append("unseen_encounter_feed_query_warning")
            feas_rel_extra = build_feasibility_extra(
                ate_abstained=False,
                ate_abstention_reasons=(),
                ate_warnings=ate_w_all,
                cate_feasible=bool(cate_feas.cate_feasible) if cate_feas is not None else True,
                cate_abstained=cate_ab_flag,
                cate_abstention_reason=cate_ab_reason,
                cate_warnings=cate_feas.cate_warnings if cate_feas is not None else (),
                metrics=met_all,
                extra_warnings=extra_w_rel,
            )
            feas_rel_extra["point_estimate_withheld"] = False
            feas_rel_extra["identification_bounds"] = None
            feas_rel_extra["ctx_mu0_proj"] = ctx_mu0_scaled.tolist()
            feas_rel_extra["ctx_mu1_proj"] = ctx_mu1_scaled.tolist()
            feas_rel_extra["ctx_cate_proj"] = ctx_cate_scaled.tolist()
            feas_rel_extra["ctx_ate_coherence_err"] = ctx_ate_coherence_err
            raw_smd_rel = bal_diag.get("balance_max_smd_all")
            feas_rel_extra["balance_max_smd"] = (
                float(raw_smd_rel)
                if isinstance(raw_smd_rel, (int, float, np.integer, np.floating))
                and not isinstance(raw_smd_rel, (bool, np.bool_))
                and math.isfinite(float(raw_smd_rel))
                else None
            )
            q_pos_ok = np.ones(n_q, dtype=bool)
            q_pos_raw = pos_diag_extra.get("query_positivity_supported")
            if q_pos_raw is not None and len(q_pos_raw) == n_q:
                q_pos_ok = np.asarray(q_pos_raw, dtype=bool)
            q_fu_unsup = np.zeros(n_q, dtype=bool)
            if support_diag is not None:
                fu_m_rel = support_diag.get("followup_unsupported_query_mask")
                if fu_m_rel is not None and len(fu_m_rel) == n_q:
                    q_fu_unsup = np.asarray(fu_m_rel, dtype=bool)
            feas_rel_extra["query_structural_supported"] = (q_pos_ok & (~q_fu_unsup)).tolist() if n_q > 0 else []

        return CausalPrediction(
            mu0=mu0_q_out * out_scale,
            mu1=mu1_q_out * out_scale,
            cate=tau_q_scaled,
            ate=ate_scaled_val,
            ate_se=ate_res["ate_se_raw"] * out_scale,
            ate_ci_low=ate_res["ci_low"] * out_scale,
            ate_ci_high=ate_res["ci_high"] * out_scale,
            propensity_q=e_q_out,
            extra={
                **(
                    self._r9_default_diag_extra(
                        n_q,
                        use_mil=bool(getattr(self, "use_neural_mil", False) or v33_extra.get("neural_mil_active", False)),
                        prop_w=mean_prop_w,
                        arm0_w=mean_m0_w,
                        arm1_w=mean_m1_w,
                        cate_w=mean_cate_w,
                    )
                    if use_feas_gates
                    else {}
                ),
                "abstained": False,
                "abstention_reason": None,
                "n0_ctx": n0,
                "n1_ctx": n1,
                "eta_clip": eta_clip_eff,
                "t_crit": ate_res["t_crit"],
                "nu_eff": ate_res["nu_eff"],
                "ess_ate": ate_res["ess_ate"],
                "se_eif_raw": ate_res["se_eif_raw"] * out_scale,
                "se_fold_raw": ate_res["se_fold_raw"] * out_scale,
                "se_boundary_floor_raw": ate_res["se_boundary_floor_raw"] * out_scale,
                "sparse_outcome_warning": ate_res["sparse_outcome_warning"],
                "tmle_score_residual": ate_res["tmle_score_residual"] * out_scale,
                "tmle_boundary_hit": ate_res["tmle_boundary_hit"],
                "propensity_clip_rate": clip_rate_pos if self._v35_enhanced else ate_res["propensity_clip_rate"],
                "max_ipw_weight": ate_res["max_ipw_weight"],
                "max_std_mean_diff_linear": bal_diag["max_std_mean_diff_linear"],
                "max_std_mean_diff_nonlinear": bal_diag["max_std_mean_diff_nonlinear"],
                "selected_alpha": alpha_star,
                "gamma_eb_mean": float(np.mean(fold_gamma_eb)),
                "gamma_star": float(alpha_star * float(np.mean(fold_gamma_eb))),
                "t_het_mean": float(np.mean(fold_t_het)),
                "prop_weights": mean_prop_w,
                "outcome_arm0_weights": mean_m0_w,
                "outcome_arm1_weights": mean_m1_w,
                "cate_weights": mean_cate_w,
                "oof_selection": select_diag,
                "rmst_g_floor_rate": float(np.mean(rmst_floor_rates)) if rmst_floor_rates else 0.0,
                "fallbacks": all_fallbacks,
                **pos_diag_extra,
                **v31_extra,
                **v33_extra,
                **feas_rel_extra,
                **self._v32_extra_fields(
                    num_cache,
                    fold_num_clusters,
                    fold_num_covs,
                    fold_num_cols,
                    gate_margin,
                    alpha_open=bool(alpha_star > 0.0),
                    cate_nonflat_after_proj=bool(float(np.std(tau_q_out)) > 1e-8),
                    tmle_boundary_infeasible=bool(ate_res["tmle_boundary_infeasible"]),
                ),
                **(_numeric_cache_record(num_cache) if self._v35_enhanced else {}),
                **neural_res.to_extra(include_pooling=self._v35_enhanced),
            },
        )


class NestedSmallBaseline(_OutsideInCausalPipelineBase):
    """Lean strictly outside-in nested 3-family causal baseline (honest control)."""

    name: str = "nested_small_baseline"
    _mode: str = "small"

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = False,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 24,
        oof_select_z_margin: float = 0.75,
    ) -> None:
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=40,
            oof_select_z_margin=oof_select_z_margin,
        )


class UnifiedCausalPipelineV3(_OutsideInCausalPipelineBase):
    """V3 Strictly Outside-In Nested Generalist Causal Pipeline."""

    name: str = "unified_causal_pipeline_v3"
    _mode: str = "full"

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = True,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float = 0.75,
    ) -> None:
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=cf_trees,
            oof_select_z_margin=oof_select_z_margin,
        )


class UnifiedCausalPipelineV31(UnifiedCausalPipelineV3):
    """V3.1: V3 + two principled, strictly fold-local statistical cleanups.

    1. Continuous pooled-midpoint reliability recalibration (Wart 1): inside every
       outer fold, the continuous midpoint ``b(X)`` (which sets the deployed arm
       levels ``mu_a = b +/- tau / 2``) is passed through an inner-CV-gated
       ``{identity, linear, isotonic}`` calibration map fitted ONLY on the inner-OOF
       midpoint vs pseudo-midpoint outcomes of ``tr`` (exact ``0.0`` outer-fold
       isolation preserved; CATE ``mu1 - mu0`` is untouched).
    2. Multiplicity-adjusted outer-OOF CATE gate (Wart 2): the heterogeneous
       deployed rule replaces the constant-effect rule only if some grid point's
       paired outer-OOF loss improvement ``d_i = L(0)_i - L(alpha)_i`` exceeds a
       one-sided Student-t critical value at family-wise level ``oof_gate_level``
       with Bonferroni correction over the ``m`` non-zero grid points
       (``t_{1 - level / m, n - 1}``; ``~2.24`` for ``m = 4``), instead of the loose
       fixed ``z = 0.75`` margin (``~23%`` per-test null false-open rate).
    """

    name: str = "unified_causal_pipeline_v3_1"
    _mode: str = "full"
    _continuous_midpoint_recal: bool = True

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = True,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float | None = None,
        oof_gate_level: float = 0.05,
    ) -> None:
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=cf_trees,
            oof_select_z_margin=0.0 if oof_select_z_margin is None else float(oof_select_z_margin),
        )
        if not (0.0 < float(oof_gate_level) < 0.5):
            raise ValueError(f"oof_gate_level must lie in (0, 0.5), got {oof_gate_level}")
        self.oof_gate_level = float(oof_gate_level)
        self._fixed_z_margin = None if oof_select_z_margin is None else float(oof_select_z_margin)

    def _oof_gate_margin(self, n_ctx: int) -> float:
        """One-sided Bonferroni Student-t margin over the non-zero alpha grid (or fixed override)."""
        if self._fixed_z_margin is not None:
            return self._fixed_z_margin
        m_grid = max(1, sum(1 for a in self._alpha_grid if a > 0.0))
        df = max(float(n_ctx) - 1.0, 1.0)
        return float(sp_stats.t.ppf(1.0 - self.oof_gate_level / float(m_grid), df=df))


class UnifiedCausalPipelineV32(UnifiedCausalPipelineV31):
    """V3.2: V3.1 + label-free [MASK]-anchored NumKM numeric-text encoder & 1-ray CATE gate.

    1. Label-free Stage 1 + strictly fold-local Stage 2 ``NumKM`` (``neural_numeric.py``):
       extracts pre-index numeric mentions from unstructured clinical notes, encodes unique
       ``[MASK]``-replaced templates via frozen ``TinyOncBERT`` (``local_files_only=True``,
       fixed padding ``max_length=96``, separate context vs query encoding), fits
       deterministic ``log1p(count)``-weighted spherical k-means strictly on ``tr``, emits
       value-only ``text_num_neural`` features (``last`` + longitudinal ``mean/delta/min/max``
       when repeated across visits, ``|r| > 0.98`` dedup against lexical ``text_numeric`` on
       ``tr``), and isolates cluster missingness & mention counts into ``cadence``.
    2. Single-ray one-sided Student-t CATE gate (``cate_gate_bonferroni=1`` -> ``t_{0.95, n-1}``
       ≈ 1.65 along the correlated 1D ray ``alpha in {0.25, 0.50, 0.75, 1.0}``; pass
       ``cate_gate_bonferroni=4`` to match V3.1's exact gate for isolated ablation).
    """

    name: str = "unified_causal_pipeline_v3_2"
    _mode: str = "full"
    _continuous_midpoint_recal: bool = True
    _v32_hardened: bool = True

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = True,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float | None = None,
        oof_gate_level: float = 0.05,
        use_neural_numeric: bool = True,
        num_km_max_clusters: int = 32,
        num_km_sim_threshold: float = 0.70,
        cate_gate_bonferroni: int = 1,
        numeric_embedder: Any | None = None,
    ) -> None:
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=cf_trees,
            oof_select_z_margin=oof_select_z_margin,
            oof_gate_level=oof_gate_level,
        )
        if int(num_km_max_clusters) < 1:
            raise ValueError(f"num_km_max_clusters must be >= 1, got {num_km_max_clusters}")
        if not (-1.0 <= float(num_km_sim_threshold) <= 1.0):
            raise ValueError(f"num_km_sim_threshold must lie in [-1, 1], got {num_km_sim_threshold}")
        if int(cate_gate_bonferroni) < 1:
            raise ValueError(f"cate_gate_bonferroni must be >= 1, got {cate_gate_bonferroni}")
        self.use_neural_numeric = bool(use_neural_numeric)
        self.num_km_max_clusters = int(num_km_max_clusters)
        self.num_km_sim_threshold = float(num_km_sim_threshold)
        self.cate_gate_bonferroni = int(cate_gate_bonferroni)
        self.numeric_embedder = numeric_embedder
        self._cached_numeric_encoder: Any | None = None

    def _oof_gate_margin(self, n_ctx: int) -> float:
        """One-sided Student-t margin with configurable Bonferroni factor (default 1 = 1D ray)."""
        if self._fixed_z_margin is not None:
            return self._fixed_z_margin
        m_eff = max(1, int(self.cate_gate_bonferroni))
        df = max(float(n_ctx) - 1.0, 1.0)
        return float(sp_stats.t.ppf(1.0 - self.oof_gate_level / float(m_eff), df=df))

    def _prepare_neural_numeric_cache(self, study: FactualStudy) -> Any | None:
        from oci.swarm_pipeline.neural_numeric import (
            EncodedMentionSet,
            NeuralNumericMentionEncoder,
            NumericStudyCache,
        )

        if not self.use_neural_numeric:
            empty_ctx = EncodedMentionSet(
                unique_anchors=(),
                unique_embs=np.zeros((0, 0), dtype=np.float64),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=study.n_ctx,
                embed_dim=0,
                n_unique_templates=0,
            )
            empty_q = EncodedMentionSet(
                unique_anchors=(),
                unique_embs=np.zeros((0, 0), dtype=np.float64),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=study.n_q,
                embed_dim=0,
                n_unique_templates=0,
            )
            return NumericStudyCache(
                ctx=empty_ctx,
                query=empty_q,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason="disabled_by_config",
            )
        if self.numeric_embedder is not None:
            enc = self.numeric_embedder
        else:
            if self._cached_numeric_encoder is None:
                self._cached_numeric_encoder = NeuralNumericMentionEncoder(
                    device=self.neural_device,
                    use_global_cache=True,
                    use_copy_forward_dedup=bool(getattr(self, "use_copy_forward_dedup", False)),
                    use_paraphrase_numkm=bool(getattr(self, "use_paraphrase_numkm", False)),
                )
            enc = self._cached_numeric_encoder
        return enc.prepare_study_cache(study)

    def _v32_extra_fields(
        self,
        num_cache: Any | None,
        fold_clusters: Sequence[int],
        fold_coverages: Sequence[float],
        fold_cols: Sequence[int],
        gate_margin: float,
        *,
        abstained: bool = False,
        abstention_reason: str | None = None,
        alpha_open: bool = False,
        cate_nonflat_after_proj: bool = False,
        tmle_boundary_infeasible: bool = False,
    ) -> dict[str, Any]:
        if abstained or num_cache is None:
            reason = (
                f"abstained_{abstention_reason or 'min_arm_lt_2'}"
                if abstained
                else ("disabled_by_config" if not self.use_neural_numeric else "not_initialized")
            )
            return {
                "neural_numeric_active": False,
                "neural_numeric_model": None,
                "neural_numeric_weights_sha256": None,
                "neural_numeric_device": None,
                "neural_numeric_fallback_reason": reason,
                "n_num_km_clusters_mean": 0.0,
                "n_unique_masked_templates": 0,
                "num_km_mean_coverage": 0.0,
                "n_text_num_neural_cols_mean": 0.0,
                "n_folds_using_neural_numeric": 0,
                "cate_gate_bonferroni": int(self.cate_gate_bonferroni),
                "cate_gate_z_eff": float(gate_margin),
                "alpha_open": False,
                "cate_nonflat_after_proj": False,
                "tmle_boundary_infeasible": False,
            }
        return {
            "neural_numeric_active": bool(num_cache.active),
            "neural_numeric_model": num_cache.model_path,
            "neural_numeric_weights_sha256": num_cache.weights_sha256,
            "neural_numeric_device": num_cache.device_used,
            "neural_numeric_fallback_reason": num_cache.fallback_reason,
            "n_num_km_clusters_mean": float(np.mean(fold_clusters)) if fold_clusters else 0.0,
            "n_unique_masked_templates": int(num_cache.ctx.n_unique_templates),
            "num_km_mean_coverage": float(np.mean(fold_coverages)) if fold_coverages else 0.0,
            "n_text_num_neural_cols_mean": float(np.mean(fold_cols)) if fold_cols else 0.0,
            "n_folds_using_neural_numeric": int(sum(1 for c in fold_cols if c > 0)),
            "cate_gate_bonferroni": int(self.cate_gate_bonferroni),
            "cate_gate_z_eff": float(gate_margin),
            "alpha_open": bool(alpha_open),
            "cate_nonflat_after_proj": bool(cate_nonflat_after_proj),
            "tmle_boundary_infeasible": bool(tmle_boundary_infeasible),
        }


class UnifiedCausalPipelineV33(UnifiedCausalPipelineV32):
    """V3.3: Deep structural hardening on top of V3.2 (strictly opt-in; V3..V3.2 bit-for-bit preserved).

    1. Exact ``0.0`` inner-fold outcome & assignment decoupling via 3-fold pairwise nested sub-splits
       inside every outer fold (eliminating inner-stacker/Platt/scale/grid leakage).
    2. Exact-event-time non-PH Breslow-cloglog survival + continuous-time martingale AIPCW RMST
       (no 32-bin pooled midpoint collapse) + sharp nonparametric KM/Manski RMST bounds on
       insufficient follow-up support (``point_estimate_withheld=True``).
    3. Textbook Newcombe-Wilson effective-sample-size rare-event binary variance floor.
    4. Exact constant-contrast joint box projection (guaranteeing ``std(cate) == 0.0`` when
       ``selected_alpha == 0``) + fixed calibrated prognostic midpoint across all gate alphas.
    5. Rotation- & order-invariant general learners (PyTorch ``ResidualMLP`` + multi-scale isotropic
       ``RBF + Euclidean-Laplacian`` kernel + strong L1/relaxed Lasso; brittle 3-way index scanner
       removed) and permutation-/rotation-invariant full-adjustment-set balance diagnostics (SMD +
       Mahalanobis-whitened multi-scale RBF MMD^2 + per-arm overlap ESS/quantiles).
    6. Public end-to-end ``exclude_cadence: bool = False`` switch removing visit counts, bursts,
       note types, and raw timestamps across every pipeline stage (exact ``0.0`` burst invariance).
    """

    name: str = "unified_causal_pipeline_v3_3"
    _mode: str = "full"
    _continuous_midpoint_recal: bool = True
    _v32_hardened: bool = True
    _v33_deep: bool = True

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = True,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float | None = None,
        oof_gate_level: float = 0.05,
        use_neural_numeric: bool = True,
        num_km_max_clusters: int = 32,
        num_km_sim_threshold: float = 0.70,
        cate_gate_bonferroni: int = 1,
        numeric_embedder: Any | None = None,
        exclude_cadence: bool = False,
        n_fold_jobs: int = 5,
    ) -> None:
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=cf_trees,
            oof_select_z_margin=oof_select_z_margin,
            oof_gate_level=oof_gate_level,
            use_neural_numeric=use_neural_numeric,
            num_km_max_clusters=num_km_max_clusters,
            num_km_sim_threshold=num_km_sim_threshold,
            cate_gate_bonferroni=cate_gate_bonferroni,
            numeric_embedder=numeric_embedder,
        )
        self.exclude_cadence = bool(exclude_cadence)
        self.n_fold_jobs = max(1, int(n_fold_jobs))


class UnifiedCausalPipelineV34(UnifiedCausalPipelineV33):
    """V3.4: Structural correctness fixes addressing verified defects in V3.3.

    Note on legacy classes (§7.4 provenance): legacy estimator classes (``V3``–``V3.3``) preserve
    their own control-flow branches inside ``unified_v3.py``, but share updated helper modules
    (such as ``neural_numeric.py`` unit canonicalization and regex exclusions). Reproduce historical
    baselines from pinned commits/manifests rather than assuming shared helper modules are frozen.

    1. Survival / RMST exactness:
       - Compatible floored censoring hazard ``h_ce_eff = 1 - G_eff(t)/G_eff(t-)`` preserving the
         exact AIPCW telescoping identity when ``G_raw < eta_g`` (eliminating manufactured effects).
       - Right-limit post-event ``m+(u|x)`` under event-before-censoring ties, exact ``t = 0``
         event handling, uncapped exact jump grid (``max_times = 100_000``), and continuous-time
         integrated IPCW survival Brier CV (valid when all jump times are unique).
       - Marginal + covariate-conditional subgroup follow-up support detection with withheld ``NaN``
         point estimates/intervals and quarantined covariate-standardized identification bounds.
       - Rare-event Newcombe-Wilson SE floor extended cleanly to sparse-event / zero-event RMST.
    2. Complete inner-fold CATE decoupling:
       - Supplies strictly ``I_j``-free nuisances, continuous scaling, TMLE targeting, and residuals
         to all 14 inner-CV CATE experts (exact ``0.0`` held-out inner-fold perturbation).
    3. Continuous midpoint-preserving bounded projection + propensity-orthogonalized R-loss gate:
       - ``project_midpoint_preserving_arms`` eliminates the ``alpha -> 0+`` bounded projection
         discontinuity while preserving exact box feasibility, exact arm moments, exact midpoint
         invariance, and exact treatment-swap equivariance.
       - ``_select_deployed_rule_oof`` requires accepted ``alpha > 0`` to pass BOTH factual loss
         and propensity-orthogonalized outer-OOF R-loss (blocking misspecified-prognosis false opens).
    4. Scalability, cadence hygiene & deterministic dispatch:
       - Memory-capped (``max_mmd_n = 1500``) RBF MMD^2 balance diagnostics.
       - Embedded day/date/visit/registry header stripping when ``exclude_cadence=True``.
       - Deterministic sequential fallback (never shared-memory threads) on process-pool startup
         errors, with explicit fallback logging for both dispatch and ``ResidualMLP``.
    """

    name: str = "unified_causal_pipeline_v3_4"
    _mode: str = "full"
    _continuous_midpoint_recal: bool = True
    _v32_hardened: bool = True
    _v33_deep: bool = True
    _v34_hardened: bool = True


class UnifiedCausalPipelineV35(UnifiedCausalPipelineV34):
    """V3.5 research estimator with longitudinal pooling and a residual-loss check.

    The usual frozen TinyOncBERT settings pool token embeddings by mean,
    long-note chunks by maximum and longitudinal histories by mean and
    maximum. Multiple-instance learning is optional and off by default.

    The gate requires factual and arm checks and uses an unweighted
    propensity-residualized loss with half the factual margin. A closed
    gate uses the constant-contrast projection. Equal array entries can
    still produce a tiny nonzero floating-point standard deviation.
    With either decision, outcome and assignment misspecification can
    leave residual bias, and nominal interval coverage can fail.

    Opt in with ``use_centered_tensor=True`` to center the structured and sentence
    kernel factors on training rows with notes in the propensity and pooled outcome
    candidates. Set use_mkl_signed_interactions to enable or disable
    treatment interactions with the leading sentence and tensor axes in the
    binary/continuous pooled outcome model. None inherits use_centered_tensor
    for compatibility. Neither option directly adds terms to the RMST outcome,
    censoring, calibration or final CATE learners. Changes to nuisances can
    propagate to downstream estimates and propensity-based support warnings.

    use_sparse_propensity adds a training-only assignment candidate
    using baseline measurements and their products. Its weight is recorded
    under e_sparse_propensity. It is disabled by default.

    use_sparse_effect adds a residual-regression candidate with a
    fold-local dictionary of linear terms and products. use_sparse_prior
    adds a separate expert with a common prognostic adjustment and
    variable inclusion weights from training data. The experimental
    use_residual_midpoint option holds the observational mean fixed before
    the arm moment projection for binary and continuous outcomes.
    use_joint_support checks for large empty treatment cells in text
    subgroups ordered by baseline measurements. All are off by default.
    Set use_phrase_adjustment=True to include a training-local phrase incidence
    and product learner in the assignment and binary/continuous pooled outcome
    stacks. For RMST only the assignment model is affected directly. The
    e_phrase and m_phrase weights report the contribution of these candidates.
    With phrase adjustment active, use_phrase_balance=True also refits the
    selected products with bounded factors and allows curved assignment log odds.
    When phrase adjustment is paired with sparse experts they use the same compact
    fold-local inputs. use_phrase_transport adds a soft frozen-encoder
    projection for unfamiliar sentences to that basis. It never supplies
    observed support groups. It requires the default neural text pathway.
    Set use_followup_support to supplement RMST screening with a conditional
    withdrawal-timing test and flag possible matches under unfamiliar text.

    encounter_mode is opt-in. "presence" uses feed, utilization and recording
    patterns. "bag" adds unordered clinical content and "sequence" adds
    chronology. The default ignores encounters and warns on a supplied feed.
    Pass "off" explicitly to run the original comparison without the warning.
    use_wide_screen optionally reduces wide manual inputs for the binary
    and continuous stacks. Empirical support retains the raw columns.
    """

    name: str = "unified_causal_pipeline_v3_5"
    _mode: str = "full"
    _continuous_midpoint_recal: bool = True
    _v32_hardened: bool = True
    _v33_deep: bool = True
    _v34_hardened: bool = True
    _v35_enhanced: bool = True

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_neural_text: bool = True,
        note_embedder: Any | None = None,
        neural_device: str = "auto",
        rmst_n_bins: int = 32,
        cf_trees: int = 100,
        oof_select_z_margin: float | None = None,
        oof_gate_level: float = 0.05,
        use_neural_numeric: bool = True,
        num_km_max_clusters: int = 32,
        num_km_sim_threshold: float = 0.70,
        cate_gate_bonferroni: int = 1,
        numeric_embedder: Any | None = None,
        exclude_cadence: bool = False,
        n_fold_jobs: int = 5,
        note_pooling: str = "mean",
        note_chunk_pooling: str = "max",
        note_patient_pooling: str = "mean_max",
        note_max_length: int = 256,
        note_max_chunks_per_note: int = 16,
        note_chunk_overlap: int = 24,
        use_neural_mil: bool = False,
        mil_mode: str = "tier1_frozen",
        mil_model_path: str | None = None,
        mil_integration_mode: str = "superlearner",
        mil_repr_dim: int = 6,
        mil_replace_note_embedder: bool | None = None,
        mil_inner_folds: int = 3,
        mil_max_chunks_per_patient: int = 1024,
        mil_top_k_chunks: int = 32,
        mil_unfreeze_layers: int = 6,
        mil_max_epochs_tier1: int = 32,
        mil_max_epochs_tier2: int = 10,
        mil_encode_fn: Any | None = None,
        num_km_enable_anisotropy_centering: bool = True,
        num_km_preserve_nominal_thresholds: bool = False,
        arms_ok_z: float = 1.0,
        use_centered_tensor: bool = False,
        use_mkl_signed_interactions: bool | None = None,
        use_sparse_effect: bool = False,
        use_sparse_prior: bool = False,
        use_sparse_propensity: bool = False,
        use_residual_midpoint: bool = False,
        use_joint_support: bool = False,
        use_phrase_adjustment: bool = False,
        use_phrase_balance: bool = False,
        use_phrase_transport: bool = False,
        use_followup_support: bool = False,
        encounter_mode: EncounterMode | None = None,
        encounter_rich_features: bool = False,
        use_wide_screen: bool = False,
        use_cross_modal_riesz: bool = False,
        use_feasibility_gates: bool = False,
        use_stratified_bounds: bool = False,
        use_arm_calibration: bool = False,
        use_modality_presence: bool = False,
        use_long_note_pos_pooling: bool = False,
        use_copy_forward_dedup: bool = False,
        use_paraphrase_numkm: bool = False,
        use_r9_nonlinear_screen: bool = False,
    ) -> None:
        self._implicit_encounter_mode = encounter_mode is None
        if encounter_mode is None:
            encounter_mode = "off"
        if not isinstance(encounter_mode, str) or encounter_mode not in ENCOUNTER_MODES:
            raise ValueError(f"Unknown encounter_mode {encounter_mode!r}")
        if exclude_cadence and encounter_mode != "off":
            raise ValueError("Active encounter_mode includes timing and conflicts with exclude_cadence")
        self.encounter_mode = encounter_mode
        self.encounter_rich_features = bool(encounter_rich_features)
        self.use_wide_screen = bool(use_wide_screen)
        self.use_cross_modal_riesz = bool(use_cross_modal_riesz)
        self.use_feasibility_gates = bool(use_feasibility_gates)
        self.use_stratified_bounds = bool(use_stratified_bounds)
        self.use_arm_calibration = bool(use_arm_calibration)
        self.use_modality_presence = bool(use_modality_presence)
        self.use_long_note_pos_pooling = bool(use_long_note_pos_pooling)
        self.use_copy_forward_dedup = bool(use_copy_forward_dedup)
        self.use_paraphrase_numkm = bool(use_paraphrase_numkm)
        self.use_r9_nonlinear_screen = bool(use_r9_nonlinear_screen)
        if str(mil_integration_mode) not in _VALID_MIL_INTEGRATION_MODES:
            raise ValueError(
                f"Invalid mil_integration_mode {mil_integration_mode!r}; expected one of {sorted(_VALID_MIL_INTEGRATION_MODES)}"
            )
        if bool(use_neural_mil):
            from oci.swarm_pipeline.neural_mil import validate_mil_config

            mil_mode = validate_mil_config(mil_mode, has_custom_encode_fn=(mil_encode_fn is not None))
        super().__init__(
            n_folds=n_folds,
            use_neural_text=use_neural_text,
            note_embedder=note_embedder,
            neural_device=neural_device,
            rmst_n_bins=rmst_n_bins,
            cf_trees=cf_trees,
            oof_select_z_margin=oof_select_z_margin,
            oof_gate_level=oof_gate_level,
            use_neural_numeric=use_neural_numeric,
            num_km_max_clusters=num_km_max_clusters,
            num_km_sim_threshold=num_km_sim_threshold,
            cate_gate_bonferroni=cate_gate_bonferroni,
            numeric_embedder=numeric_embedder,
            exclude_cadence=exclude_cadence,
            n_fold_jobs=n_fold_jobs,
        )
        self.note_pooling = str(note_pooling)
        self.note_chunk_pooling = str(note_chunk_pooling)
        self.note_patient_pooling = str(note_patient_pooling)
        self.note_max_length = max(32, int(note_max_length))
        self.note_max_chunks_per_note = max(1, int(note_max_chunks_per_note))
        self.note_chunk_overlap = max(0, int(note_chunk_overlap))
        self.use_neural_mil = bool(use_neural_mil)
        self.mil_mode = str(mil_mode)
        self.mil_model_path = mil_model_path
        self.mil_integration_mode = str(mil_integration_mode)
        self.mil_repr_dim = max(0, min(int(mil_repr_dim), 6))
        self.mil_replace_note_embedder = (
            (self.mil_integration_mode == "concat_legacy")
            if mil_replace_note_embedder is None
            else bool(mil_replace_note_embedder)
        )
        self.mil_inner_folds = max(2, int(mil_inner_folds))
        self.mil_max_chunks_per_patient = max(32, int(mil_max_chunks_per_patient))
        self.mil_top_k_chunks = max(4, int(mil_top_k_chunks))
        self.mil_unfreeze_layers = max(0, int(mil_unfreeze_layers))
        self.mil_max_epochs_tier1 = max(2, int(mil_max_epochs_tier1))
        self.mil_max_epochs_tier2 = max(1, int(mil_max_epochs_tier2))
        self.mil_encode_fn = mil_encode_fn
        self.num_km_enable_anisotropy_centering = bool(num_km_enable_anisotropy_centering)
        self.num_km_preserve_nominal_thresholds = bool(num_km_preserve_nominal_thresholds)
        self.arms_ok_z = max(0.0, float(arms_ok_z))
        self.use_phrase_adjustment = bool(use_phrase_adjustment)
        self.use_phrase_balance = bool(use_phrase_balance)
        if self.use_phrase_balance and not self.use_phrase_adjustment:
            raise ValueError("Phrase balance requires phrase adjustment")
        self.use_phrase_transport = bool(use_phrase_transport)
        if self.use_phrase_transport and not (self.use_phrase_adjustment and use_neural_text and note_embedder is None):
            raise ValueError("Phrase transport requires phrase adjustment and the built-in neural text encoder")
        self.use_centered_tensor = bool(use_centered_tensor)
        self.use_sparse_effect = bool(use_sparse_effect)
        self.use_sparse_prior = bool(use_sparse_prior)
        self.use_sparse_propensity = bool(use_sparse_propensity)
        self.use_residual_midpoint = bool(use_residual_midpoint)
        self.use_joint_support = bool(use_joint_support)
        self.use_followup_support = bool(use_followup_support)
        self.use_mkl_signed_interactions = (
            self.use_centered_tensor if use_mkl_signed_interactions is None else bool(use_mkl_signed_interactions)
        )

    @classmethod
    def round9_unified(cls, **overrides: Any) -> UnifiedCausalPipelineV35:
        """Frozen Round 9 unified entrypoint enabling integrated Track A + Track B upgrades."""
        defaults: dict[str, Any] = {
            "use_arm_calibration": True,
            "use_modality_presence": True,
            "encounter_mode": "sequence",
            "encounter_rich_features": True,
            "use_cross_modal_riesz": True,
            "use_wide_screen": True,
            "use_long_note_pos_pooling": True,
            "use_copy_forward_dedup": True,
            "use_paraphrase_numkm": True,
            "use_r9_nonlinear_screen": True,
            "note_max_chunks_per_note": 20,
            "use_feasibility_gates": True,
            "use_stratified_bounds": True,
            "use_joint_support": True,
            "use_followup_support": True,
        }
        defaults.update(overrides)
        if defaults.get("exclude_cadence") and "encounter_mode" not in overrides:
            defaults["encounter_mode"] = "off"
        return cls(**defaults)


__all__ = [
    "ExactJointBlockRidgeModel",
    "NestedSmallBaseline",
    "UnifiedCausalPipelineV3",
    "UnifiedCausalPipelineV31",
    "UnifiedCausalPipelineV32",
    "UnifiedCausalPipelineV33",
    "UnifiedCausalPipelineV34",
    "UnifiedCausalPipelineV35",
    "compute_rmst_pseudo_outcome",
    "eval_exact_joint_block_ridge_loo",
    "project_constant_contrast_box_and_moments",
    "project_joint_box_and_moments",
    "project_midpoint_preserving_arms",
]
