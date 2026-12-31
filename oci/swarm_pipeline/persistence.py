"""Zero-pickle atomic persistence (.save / .load) for fitted OCI causal pipelines.

Archive format (``format_version == "oci_causal_v1"``):
- Default (recommended for concurrent production interchange): single atomic ``.zip`` archive
  written to a temporary sibling file with ``fsync`` + single-syscall ``os.replace``.
- Directory mode: supported when target path is an existing directory, ends with ``/``,
  or ``as_directory=True``. Directory saves stage all three members inside a fresh sibling
  directory (with ``fsync``) and publish via atomic ``os.rename`` (fresh target) or
  transactional backup-swap with rollback on failure (overwrite). For concurrent readers,
  single-file ``.zip`` remains the strongly recommended interchange container.
- Strictly whitelisted members: ``{"manifest.json", "arrays.npz", "lgb_models.json"}``.
- Strict RFC-8259 JSON (``allow_nan=False``) with SHA-256 verification of BOTH
  ``arrays.npz`` and ``lgb_models.json`` BEFORE calling ``np.load(..., allow_pickle=False)``
  or ``lgb.Booster(model_str=...)``.
- Zero ``pickle``, ``copyreg``, ``joblib``, ``dill``, ``vars``, ``asdict``, ``inspect``,
  or ``importlib``.
- Zero ``n_ctx``-length audit/outcome/raw arrays persisted to disk (nonzero-weight MKL /
  non-Nyström sentence kernels persist strictly standardized fold-training ``n_tr`` support
  matrices / sentence embeddings with zero raw note text, ``Y_ctx``, ``A_ctx``, or ``n_ctx``
  audit arrays).
- Fail-closed offline neural encoder provenance & dual R9-02 SHA-256 checksum verification.

Three-layer verification model (explicitly separated):
1. **Structural validation**: strict zip/directory member whitelists, internal NPZ/LGB
   structure & complete member-consumption checks, exact class-versioned config schemas,
   and recursive non-coercing decoder validation for stacks, weights, calibrators,
   projections, folds, and predictors.
2. **Inferential consistency**: fail-closed checks on coupled cohort summaries derivable
   from persisted training summaries (sample sizes ``n0_ctx``/``n1_ctx``, ``nu_eff``/``nu_ipw``/
   ``ess_ate`` sample-size bounds, exact SE-component & Newcombe–Wilson boundary-floor laws,
   ``t_crit``/CI coupling, exact projection dual/boundary invariants across all 4 modes, and
   withheld/abstention consistency). Because training rows ``(Y_ctx, A_ctx)`` are
   intentionally stripped for privacy, structural + inferential validation cannot re-derive
   training outcomes from scratch or detect a fully coordinated substitution of all coupled
   summaries.
3. **Externally anchored model authenticity (trusted interchange)**:
   ``compute_saved_state_digest()`` produces a format-independent 64-hex SHA-256 digest over
   canonical state + arrays + LGB payloads, and ``build_release_manifest()`` /
   ``verify_release_manifest()`` bind that digest alongside class, method, config SHA-256,
   outcome/modality, and encoder provenance in a portable RFC-8259 JSON manifest (zero raw
   training rows). For trusted model interchange, callers SHOULD use
   ``load_trusted_fitted_state()`` / ``UnifiedCausalPipelineV35.load_trusted()`` (or pass
   ``expected_digest=...`` / ``expected_release_manifest=...`` with
   ``require_expected_digest=True``) so every coordinated substitution is caught fail-closed.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, Mapping
import zipfile

import numpy as np
from scipy import stats as sp_stats

from .encounter_features import ENCOUNTER_MODES, EncounterFeatureMap
from .fitted_predict import (
    Additive1DGridSpec,
    Additive1DRKHSPredictor,
    BinnedRMSTArmPredictor,
    BlockLinearPredictor,
    BreslowCoefSpec,
    CalibratorSpec,
    CandidateStackSpec,
    CanonicalAdapterSpec,
    CaptureShiftSpec,
    ConstPredictor,
    CoxInterSpec,
    CrossModalBilinearSpec,
    DinaLogitPredictor,
    DirectSupportColMapSpec,
    EmptyPairRuleSpec,
    EncounterFeedSpec,
    ExactLGBHazardSpec,
    ExactRMSTArmPredictor,
    FittedCohortState,
    FittedFoldState,
    FittedNumKMSpec,
    FittedSentenceSetSpec,
    FoldScalerSpec,
    HuberRLearnerPredictor,
    KernelBlockPredictor,
    LinearPredictor,
    MKLGramProjSpec,
    MKLSentenceKernelSpec,
    MKLStructKernelSpec,
    MKLTransformSpec,
    MeanRecenterHuberPredictor,
    NeuralEncoderProvenance,
    NystromKernelMapSpec,
    OOFPosTreeRuleSpec,
    PackedGRFForest,
    PairSplinePredictorV2,
    PooledRMSTEvSpec,
    PooledSBlockPredictor,
    PooledSMKLPredictor,
    PooledSWrapperPredictor,
    ProjectionParams,
    PureCausalForestPredictor,
    PureLGBMPredictor,
    PureResMLPPredictor,
    PureTreeForestPredictor,
    QueryPositivitySpec,
    RMSTFollowupQuerySpec,
    SentenceSetAxisSpec,
    Spline1DRBFSpec,
    XLearnerPredictor,
)
from .modality_presence import ModalityPresenceMap

FORMAT_VERSION = "oci_causal_v1"
RELEASE_MANIFEST_VERSION = "oci_release_manifest_v1"
_ALLOWED_RELEASE_MANIFEST_KEYS = frozenset(
    {
        "release_manifest_version",
        "format_version",
        "archive_digest",
        "estimator_class",
        "method_name",
        "estimator_config_sha256",
        "outcome_type",
        "rmst_horizon",
        "modality",
        "abstained",
        "cate_abstained",
        "note_encoder_prov",
        "numeric_encoder_prov",
        "metadata",
    }
)
_ALLOWED_ARCHIVE_MEMBERS = frozenset({"manifest.json", "arrays.npz", "lgb_models.json"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NPZ_MEMBER_RE = re.compile(r"^a\d{6}\.npy$")
_LGB_KEY_RE = re.compile(r"^lgb\d{6}$")
_REQUIRED_MANIFEST_KEYS = frozenset(
    {"format_version", "arrays_sha256", "lgb_models_sha256", "state_sha256", "state"}
)
_ALLOWED_ESTIMATOR_CLASSES = frozenset(
    {
        "NestedSmallBaseline",
        "UnifiedCausalPipelineV3",
        "UnifiedCausalPipelineV31",
        "UnifiedCausalPipelineV32",
        "UnifiedCausalPipelineV33",
        "UnifiedCausalPipelineV34",
        "UnifiedCausalPipelineV35",
    }
)
_ALLOWED_OUTCOME_TYPES = frozenset({"binary", "continuous", "rmst"})
_ALLOWED_PROJECTION_MODES = frozenset(
    {"joint_box", "constant_contrast_box", "logit_moment", "midpoint_preserving"}
)
_ALLOWED_ADAPTER_KEYS = frozenset({"keep_idx", "col_order", "flip_mask", "max_cols"})
_ALLOWED_CALIBRATOR_KEYS = frozenset(
    {
        "kind",
        "a",
        "b",
        "b2",
        "z_center",
        "loc",
        "scale",
        "clip_lo",
        "clip_hi",
        "logit_eps",
        "logit_cap",
        "x_thresholds",
        "y_thresholds",
        "logodds_terms",
    }
)
_ALLOWED_CALIBRATOR_KINDS = frozenset(
    {
        "identity",
        "const",
        "linear",
        "scaled_affine",
        "isotonic",
        "scaled_isotonic",
        "clipped_isotonic",
        "logit_affine",
        "smooth_identity",
        "smooth_logit_affine",
        "logit_platt",
        "beta_cal",
        "monotone_spline",
        "logodds_stack",
    }
)
_ALLOWED_LOGODDS_SUBKINDS = frozenset({"identity", "temperature", "platt", "beta_cal", "monotone_spline"})
_ALLOWED_STACK_KEYS = frozenset(
    {
        "names",
        "weights",
        "models",
        "cadence_weights",
        "sent_set_spec",
        "xmodal_spec",
        "mkl_spec",
        "hd_cols",
        "hd_wide",
        "adapter",
        "adapter_wide",
        "cate_centers",
        "loc_m",
        "sc_m",
        "calibrator",
        "clip_lo",
        "clip_hi",
        "clip_cand_lo",
        "clip_cand_hi",
        "flip_prob_output",
        "use_logit_pool",
    }
)
_ALLOWED_FOLD_SCALER_KEYS = frozenset(
    {"n_in", "clip_value", "medians", "loc1", "scale1", "loc2", "scale2", "keep_mask"}
)
_ALLOWED_MIL_INTEGRATION_MODES = frozenset(
    {"superlearner", "superlearner_repr", "concat_legacy"}
)
_UNSUPPORTED_EXPERIMENTAL_FLAGS = (
    "use_neural_mil",
    "use_phrase_adjustment",
    "use_sparse_propensity",
    "use_sparse_effect",
    "use_sparse_prior",
)
_Z_975_NW = float(sp_stats.norm.ppf(0.975))
_ALLOWED_STATE_KEYS = frozenset(
    {
        "estimator_class",
        "method_name",
        "estimator_config",
        "outcome_type",
        "rmst_horizon",
        "modality",
        "d_manual",
        "manual_feature_names",
        "has_manual",
        "has_histories",
        "study_id",
        "seed",
        "exclude_cadence",
        "use_copy_forward_dedup",
        "use_neural_numeric",
        "r9_num_syntax",
        "v34_hardened",
        "abstained",
        "abstention_reason",
        "cate_abstained",
        "cate_abstention_reason",
        "selected_alpha",
        "gamma_bag_deploy",
        "out_scale",
        "is_bounded",
        "v35_enhanced",
        "use_feasibility_gates",
        "eta_clip_eff",
        "ate",
        "ate_se",
        "ate_ci_low",
        "ate_ci_high",
        "psi0",
        "psi1",
        "pi_hat_const",
        "stage4_projection",
        "folds",
        "positivity_spec",
        "capture_shift_spec",
        "encounter_feed_spec",
        "rmst_followup_spec",
        "note_encoder_prov",
        "numeric_encoder_prov",
        "base_extra_template",
    }
)
_ALLOWED_CAPTURE_SHIFT_KEYS = frozenset(
    {"active", "n_ctx", "ctx_stream_state_counts", "ctx_joint_states"}
)
_ALLOWED_ENCOUNTER_FEED_KEYS = frozenset(
    {"encounter_mode", "ctx_seen_has_enc", "ctx_seen_populated"}
)
_ALLOWED_RMST_FOLLOWUP_KEYS = frozenset(
    {
        "active",
        "marginal_failed",
        "conditional_failed",
        "failed_prespecified_strata",
        "seen_prespecified_strata",
        "failed_manual_rules",
        "followup_screen_spec",
        "followup_tnum_specs",
    }
)
_ALLOWED_ENCODER_PROV_KEYS = frozenset(
    {
        "active",
        "role",
        "model_path",
        "weights_sha256",
        "tokenizer_bundle_sha256",
        "tokenizer_json_sha256",
        "pooling",
        "max_length",
        "chunk_overlap",
        "external_custom",
    }
)
_ALLOWED_POSITIVITY_KEYS = frozenset(
    {
        "active",
        "eta_clip_eff",
        "pos_q_thr_hi",
        "pos_q_thr_lo",
        "v35_enhanced",
        "use_feas_gates",
        "force_regime_a",
        "prespecified_both_arms",
        "detected_discrete_cell_specs",
        "direct_col_maps",
        "oof_tree_rules",
        "detected_lexical_tokens",
        "empty_pair_rules",
        "encounter_support_map",
        "joint_univariate_rules",
        "joint_lexical_rules",
    }
)
_ALLOWED_PROJECTION_KEYS = frozenset(
    {
        "mode",
        "is_bounded",
        "lo",
        "hi",
        "psi0",
        "psi1",
        "lam0",
        "lam1",
        "c0_override",
        "c1_override",
        "lam_const",
        "tau_c",
        "upper_const",
        "flat",
        "shift_unbounded",
        "lam_d",
        "logit_eps",
        "pre_bin_recal",
        "residual_mid_center",
    }
)
_ALLOWED_FOLD_KEYS = frozenset(
    {
        "fold_k",
        "featurizer_state",
        "exclude_cadence",
        "num_km_spec",
        "encounter_map",
        "modality_presence_map",
        "wide_keep_mask",
        "wide_feature_names",
        "y_loc_k",
        "y_scale_k",
        "eta_clip_k",
        "prop_stack",
        "prop_xmodal_spec",
        "arm0_stack",
        "arm1_stack",
        "arm0_pool_models",
        "arm1_pool_models",
        "pooled_s_sent_set_spec",
        "rmst_arm0",
        "rmst_arm1",
        "arm0_cal",
        "arm1_cal",
        "cate_stack",
        "gamma_eb_in",
        "has_het_dir",
        "ate_in",
        "use_fixed_midpoint_v33",
        "use_binary_arm_mid_direct",
        "mid_const_stack",
        "mid_const_recal",
        "mid_const_post_cal",
        "mid_het_stack",
        "mid_het_recal",
        "stage6_projections",
        "use_residual_midpoint",
        "is_rmst",
        "is_binary",
        "wide_cate_keep_mask",
    }
)

# Context-length arrays stripped from extra before saving to disk
_STRIP_TOP_EXTRA_NONE = frozenset({"ctx_mu0_proj", "ctx_mu1_proj", "ctx_cate_proj"})
_STRIP_TOP_EXTRA_DROP = frozenset(
    {
        "_oof_audit_arrays",
        "query_positivity_supported",
        "query_structural_supported",
        "query_empty_pair_warning",
        "query_joint_warning",
        "query_joint_advisory",
        "followup_unsupported_query_mask",
        "unseen_modality_capture_query_mask",
        "unseen_encounter_feed_query_mask",
        "capture_state_shift",
    }
)
_STRIP_IB_NONE = frozenset(
    {
        "ctx_supported_mask_arm0",
        "ctx_supported_mask_arm1",
        "ctx_fold_ids",
        "ctx_arm0_score_lo",
        "ctx_arm0_score_hi",
        "ctx_arm1_score_lo",
        "ctx_arm1_score_hi",
        "ctx_tier1_ub_arm0_score_lo",
        "ctx_tier1_ub_arm0_score_hi",
        "ctx_tier1_ub_arm1_score_lo",
        "ctx_tier1_ub_arm1_score_hi",
        "ctx_targ_weights_arm0",
        "ctx_targ_weights_arm1",
        "ctx_row_t_max_arm0",
        "ctx_row_t_max_arm1",
        "ctx_row_horizon_class_arm0",
        "ctx_row_horizon_class_arm1",
    }
)


# ---------------------------------------------------------------------------
# 1. Array & LightGBM String Table Builders
# ---------------------------------------------------------------------------


class _ArrayStoreWriter:
    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self._counter = 0

    def put(self, arr: np.ndarray | None) -> str | None:
        if arr is None:
            return None
        key = f"a{self._counter:06d}"
        self._counter += 1
        self.arrays[key] = np.ascontiguousarray(arr)
        return key


class _LGBStoreWriter:
    def __init__(self) -> None:
        self.models: dict[str, str] = {}
        self._counter = 0

    def put(self, model_str: str | None) -> str | None:
        if not model_str:
            return None
        key = f"lgb{self._counter:06d}"
        self._counter += 1
        self.models[key] = str(model_str)
        return key


class _TrackingStore(Mapping[str, Any]):
    """Read-only mapping that records every accessed key to reject unreferenced archive entries."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.used: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        val = self._data[key]
        self.used.add(key)
        return val

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _get_arr(arrs: Mapping[str, np.ndarray], key: str | None) -> np.ndarray | None:
    if key is None:
        return None
    if not isinstance(key, str):
        raise ValueError(f"Array key must be a string or None, got {type(key).__name__}")
    if key not in arrs:
        raise ValueError(f"Missing array key {key!r} in arrays.npz")
    return np.ascontiguousarray(arrs[key])


def _get_lgb(lgbs: Mapping[str, str], key: str | None) -> str:
    if key is None:
        return ""
    if not isinstance(key, str):
        raise ValueError(f"LightGBM model key must be a string or None, got {type(key).__name__}")
    if key not in lgbs:
        raise ValueError(f"Missing LightGBM model key {key!r} in lgb_models.json")
    return str(lgbs[key])


# ---------------------------------------------------------------------------
# 2. Strict RFC-8259 JSON Sanitization & Context-Array Stripping
# ---------------------------------------------------------------------------


def _opt_float_enc(v: float | None) -> float | None:
    if v is None:
        return None
    fv = float(v)
    return None if not math.isfinite(fv) else fv


def _opt_float_dec(v: Any, *, default_nan: bool = False) -> float:
    if v is None:
        return float("nan") if default_nan else 0.0
    return float(v)


def _json_safe(obj: Any) -> Any:
    """Convert nested plain structures to strict RFC-8259 JSON (fail-closed on non-finite floats)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            return None
        return fv
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    raise TypeError(f"Non-serializable object of type {type(obj).__name__} in manifest")


def _strip_extra_for_disk(extra: Mapping[str, Any]) -> dict[str, Any]:
    """Strip ALL n_ctx-length and training-time query-length arrays from extra before saving."""
    out: dict[str, Any] = {}
    for k, v in extra.items():
        if k in _STRIP_TOP_EXTRA_DROP:
            continue
        if k in _STRIP_TOP_EXTRA_NONE:
            out[k] = None
            continue
        if k == "identification_bounds" and isinstance(v, Mapping):
            ib_clean: dict[str, Any] = {}
            for ib_k, ib_v in v.items():
                if ib_k in _STRIP_IB_NONE:
                    ib_clean[ib_k] = None
                else:
                    ib_clean[ib_k] = _json_safe(ib_v)
            out[k] = ib_clean
            continue
        if k == "support_screen" and isinstance(v, Mapping):
            ss_clean: dict[str, Any] = {}
            for sk, sv in v.items():
                if sk in ("context_hit_arm0", "context_hit_arm1", "query_localized", "query_ambiguous", "predicates"):
                    continue
                if isinstance(sv, Mapping):
                    ss_clean[sk] = {
                        sub_k: _json_safe(sub_v)
                        for sub_k, sub_v in sv.items()
                        if sub_k not in (
                            "query_localized",
                            "query_ambiguous",
                            "predicates",
                            "rules",
                            "context_hit_arm0",
                            "context_hit_arm1",
                            "query_hit_arm0",
                            "query_hit_arm1",
                        )
                    }
                else:
                    ss_clean[sk] = _json_safe(sv)
            out[k] = ss_clean
            continue
        if k == "rmst_support_diag" and isinstance(v, Mapping):
            rs_clean = {
                rk: _json_safe(rv)
                for rk, rv in v.items()
                if not str(rk).startswith("_") and rk != "followup_unsupported_query_mask"
            }
            out[k] = rs_clean
            continue
        out[k] = _json_safe(v)
    return out


# ---------------------------------------------------------------------------
# 3. Explicit Whitelisted Encoders / Decoders for Every Pure-Data Spec
# ---------------------------------------------------------------------------


def _enc_adapter(ad: CanonicalAdapterSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if ad is None:
        return None
    return {
        "keep_idx": aw.put(ad.keep_idx),
        "col_order": aw.put(ad.col_order),
        "flip_mask": aw.put(ad.flip_mask),
        "max_cols": int(ad.max_cols),
    }


def _dec_adapter(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    *,
    ctx: str = "adapter",
) -> CanonicalAdapterSpec | None:
    if d is None:
        return None
    _check_exact_keys(d, _ALLOWED_ADAPTER_KEYS, ctx)
    keep_idx = _get_arr(arrs, _req_str(d, "keep_idx", ctx, non_empty=True))
    col_order = _get_arr(arrs, _req_str(d, "col_order", ctx, non_empty=True))
    flip_mask = _get_arr(arrs, _req_str(d, "flip_mask", ctx, non_empty=True))
    assert keep_idx is not None and col_order is not None and flip_mask is not None
    if keep_idx.ndim != 1 or col_order.ndim != 1 or flip_mask.ndim != 1:
        raise ValueError(f"{ctx} arrays must be 1D")
    return CanonicalAdapterSpec(
        keep_idx=keep_idx,
        col_order=col_order,
        flip_mask=flip_mask,
        max_cols=_req_int(d, "max_cols", ctx, min_val=0),
    )


def _enc_calibrator(cal: CalibratorSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if cal is None:
        return None
    return {
        "kind": str(cal.kind),
        "a": float(cal.a),
        "b": float(cal.b),
        "b2": float(cal.b2),
        "z_center": float(cal.z_center),
        "loc": float(cal.loc),
        "scale": float(cal.scale),
        "clip_lo": _opt_float_enc(cal.clip_lo),
        "clip_hi": _opt_float_enc(cal.clip_hi),
        "logit_eps": float(cal.logit_eps),
        "logit_cap": float(cal.logit_cap),
        "x_thresholds": aw.put(cal.x_thresholds),
        "y_thresholds": aw.put(cal.y_thresholds),
        "logodds_terms": [
            [float(w), str(sk), [float(p) for p in ps]]
            for w, sk, ps in cal.logodds_terms
        ],
    }


def _dec_calibrator(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    *,
    ctx: str = "calibrator",
) -> CalibratorSpec | None:
    if d is None:
        return None
    _check_exact_keys(d, _ALLOWED_CALIBRATOR_KEYS, ctx)
    kind = _req_str(d, "kind", ctx, allowed=_ALLOWED_CALIBRATOR_KINDS)
    a_v = _req_float(d, "a", ctx)
    b_v = _req_float(d, "b", ctx)
    b2_v = _req_float(d, "b2", ctx)
    z_center = _req_float(d, "z_center", ctx)
    loc = _req_float(d, "loc", ctx)
    scale = _req_float(d, "scale", ctx)
    clip_lo = _opt_float(d, "clip_lo", ctx)
    clip_hi = _opt_float(d, "clip_hi", ctx)
    if clip_lo is not None and clip_hi is not None and clip_lo > clip_hi:
        raise ValueError(f"{ctx}.clip_lo ({clip_lo}) > {ctx}.clip_hi ({clip_hi})")
    logit_eps = _req_float(d, "logit_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True)
    logit_cap = _req_float(d, "logit_cap", ctx, strictly_pos=True)
    x_thr = _get_arr(arrs, _opt_str(d, "x_thresholds", ctx, non_empty=True))
    y_thr = _get_arr(arrs, _opt_str(d, "y_thresholds", ctx, non_empty=True))
    if kind in ("isotonic", "scaled_isotonic", "clipped_isotonic"):
        if x_thr is None or y_thr is None:
            raise ValueError(f"{ctx} kind={kind!r} requires non-null x_thresholds and y_thresholds")
        if (
            x_thr.ndim != 1
            or y_thr.ndim != 1
            or x_thr.size < 1
            or x_thr.shape != y_thr.shape
            or (not np.all(np.isfinite(x_thr)))
            or (not np.all(np.isfinite(y_thr)))
        ):
            raise ValueError(f"{ctx} isotonic threshold arrays must be finite 1D arrays of equal length >= 1")
    if kind == "monotone_spline":
        if scale <= 0.0:
            raise ValueError(f"{ctx} kind='monotone_spline' requires scale > 0, got {scale}")
        if b_v < 0.0:
            raise ValueError(f"{ctx} kind='monotone_spline' requires b >= 0, got {b_v}")
        if x_thr is None or y_thr is None:
            raise ValueError(f"{ctx} kind='monotone_spline' requires non-null x_thresholds and y_thresholds")
        if (
            x_thr.ndim != 1
            or y_thr.ndim != 1
            or x_thr.size != 4
            or y_thr.size != 4
            or (not np.all(np.isfinite(x_thr)))
            or (not np.all(np.isfinite(y_thr)))
            or bool(np.any(y_thr < -1e-12))
        ):
            raise ValueError(
                f"{ctx} kind='monotone_spline' requires finite 1D length-4 x_thresholds and non-negative length-4 y_thresholds"
            )
    lo_terms_raw = _req_list(d, "logodds_terms", ctx)
    lo_terms: list[tuple[float, str, list[float]]] = []
    for idx_t, item in enumerate(lo_terms_raw):
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError(f"{ctx}.logodds_terms[{idx_t}] must be [weight, sub_kind, params]")
        w_t, sk_t, ps_t = item
        if isinstance(w_t, bool) or not isinstance(w_t, (int, float)) or not math.isfinite(float(w_t)) or float(w_t) < -1e-12:
            raise ValueError(f"{ctx}.logodds_terms[{idx_t}] invalid weight {w_t!r}")
        if not isinstance(sk_t, str) or sk_t not in _ALLOWED_LOGODDS_SUBKINDS:
            raise ValueError(f"{ctx}.logodds_terms[{idx_t}] invalid sub_kind {sk_t!r}")
        if not isinstance(ps_t, list):
            raise ValueError(f"{ctx}.logodds_terms[{idx_t}] params must be a list")
        ps_f: list[float] = []
        for pv in ps_t:
            if isinstance(pv, bool) or not isinstance(pv, (int, float)) or not math.isfinite(float(pv)):
                raise ValueError(f"{ctx}.logodds_terms[{idx_t}] non-finite param {pv!r}")
            ps_f.append(float(pv))
        if sk_t == "monotone_spline":
            if len(ps_f) != 12 or ps_f[1] < 0.0 or ps_f[3] <= 0.0 or any(c_v < -1e-12 for c_v in ps_f[8:12]):
                raise ValueError(f"{ctx}.logodds_terms[{idx_t}] invalid monotone_spline params")
        elif sk_t != "identity" and len(ps_f) < 3:
            raise ValueError(f"{ctx}.logodds_terms[{idx_t}] sub_kind={sk_t!r} requires 3 params, got {len(ps_f)}")
        lo_terms.append((float(w_t), sk_t, ps_f))
    if kind == "logodds_stack":
        if not lo_terms or sum(t[0] for t in lo_terms) <= 0.0:
            raise ValueError(f"{ctx} kind='logodds_stack' requires positive-weight logodds_terms")
    return CalibratorSpec(
        kind=kind,
        a=a_v,
        b=b_v,
        b2=b2_v,
        z_center=z_center,
        loc=loc,
        scale=scale,
        clip_lo=clip_lo,
        clip_hi=clip_hi,
        logit_eps=logit_eps,
        logit_cap=logit_cap,
        x_thresholds=x_thr,
        y_thresholds=y_thr,
        logodds_terms=lo_terms,
    )


def _enc_projection(pr: ProjectionParams | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if pr is None:
        return None
    out = {
        "mode": str(pr.mode),
        "is_bounded": bool(pr.is_bounded),
        "lo": float(pr.lo),
        "hi": float(pr.hi),
        "psi0": float(pr.psi0),
        "psi1": float(pr.psi1),
        "lam0": float(pr.lam0),
        "lam1": float(pr.lam1),
        "c0_override": _opt_float_enc(pr.c0_override),
        "c1_override": _opt_float_enc(pr.c1_override),
        "lam_const": float(pr.lam_const),
        "tau_c": float(pr.tau_c),
        "upper_const": float(pr.upper_const),
        "flat": bool(pr.flat),
        "shift_unbounded": float(pr.shift_unbounded),
        "lam_d": float(pr.lam_d),
        "logit_eps": float(pr.logit_eps),
        "pre_bin_recal": _enc_calibrator(pr.pre_bin_recal, aw),
        "residual_mid_center": _opt_float_enc(pr.residual_mid_center),
    }
    if pr.pre_bin_recal_arm1 is not None:
        out["pre_bin_recal_arm1"] = _enc_calibrator(pr.pre_bin_recal_arm1, aw)
    return out


def _dec_projection(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    *,
    ctx: str = "projection",
) -> ProjectionParams | None:
    if d is None:
        return None
    return ProjectionParams(
        mode=_req_str(d, "mode", ctx, allowed=_ALLOWED_PROJECTION_MODES),
        is_bounded=_req_bool(d, "is_bounded", ctx),
        lo=_req_float(d, "lo", ctx),
        hi=_req_float(d, "hi", ctx),
        psi0=_req_float(d, "psi0", ctx),
        psi1=_req_float(d, "psi1", ctx),
        lam0=_req_float(d, "lam0", ctx),
        lam1=_req_float(d, "lam1", ctx),
        c0_override=_opt_float(d, "c0_override", ctx),
        c1_override=_opt_float(d, "c1_override", ctx),
        lam_const=_req_float(d, "lam_const", ctx),
        tau_c=_req_float(d, "tau_c", ctx),
        upper_const=_req_float(d, "upper_const", ctx),
        flat=_req_bool(d, "flat", ctx),
        shift_unbounded=_req_float(d, "shift_unbounded", ctx),
        lam_d=_req_float(d, "lam_d", ctx),
        logit_eps=_req_float(d, "logit_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
        pre_bin_recal=_dec_calibrator(d.get("pre_bin_recal"), arrs, ctx=f"{ctx}.pre_bin_recal"),
        pre_bin_recal_arm1=_dec_calibrator(d.get("pre_bin_recal_arm1"), arrs, ctx=f"{ctx}.pre_bin_recal_arm1"),
        residual_mid_center=_opt_float(d, "residual_mid_center", ctx),
    )


def _enc_sent_axis(ax: SentenceSetAxisSpec, aw: _ArrayStoreWriter) -> dict[str, Any]:
    return {
        "use_novel": bool(ax.use_novel),
        "use_late_intra": bool(ax.use_late_intra),
        "gammas": [float(g) for g in ax.gammas],
        "med_u": float(ax.med_u),
        "tr_unique_embeds": aw.put(ax.tr_unique_embeds),
        "W_sent": aw.put(ax.W_sent),
        "w_tr_mean": aw.put(ax.w_tr_mean),
        "offset_vec": aw.put(ax.offset_vec),
        "sum_inv_sq": aw.put(ax.sum_inv_sq),
        "s_fac": float(ax.s_fac),
        "tied_blocks": [[int(lo), int(hi)] for lo, hi in ax.tied_blocks],
        "feat_names": list(ax.feat_names),
        "nystrom_mode": bool(ax.nystrom_mode),
        "ny_landmarks": aw.put(ax.ny_landmarks),
        "ny_W_L": aw.put(ax.ny_W_L),
        "ny_W_phi": aw.put(ax.ny_W_phi),
        "ny_phi_mean": aw.put(ax.ny_phi_mean),
    }


def _dec_sent_axis(d: Mapping[str, Any], arrs: Mapping[str, np.ndarray]) -> SentenceSetAxisSpec:
    ctx = "sent_axis"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    gammas_raw = _req_list(d, "gammas", ctx)
    gammas_f: list[float] = []
    for g in gammas_raw:
        if isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(float(g)):
            raise ValueError(f"{ctx}.gammas contains non-finite value {g!r}")
        gammas_f.append(float(g))
    return SentenceSetAxisSpec(
        use_novel=_req_bool(d, "use_novel", ctx),
        use_late_intra=_req_bool(d, "use_late_intra", ctx),
        gammas=tuple(gammas_f),
        med_u=_req_float(d, "med_u", ctx),
        tr_unique_embeds=_get_arr(arrs, _req_str(d, "tr_unique_embeds", ctx, non_empty=True)),  # type: ignore[arg-type]
        W_sent=_get_arr(arrs, _req_str(d, "W_sent", ctx, non_empty=True)),  # type: ignore[arg-type]
        w_tr_mean=_get_arr(arrs, _req_str(d, "w_tr_mean", ctx, non_empty=True)),  # type: ignore[arg-type]
        offset_vec=_get_arr(arrs, _req_str(d, "offset_vec", ctx, non_empty=True)),  # type: ignore[arg-type]
        sum_inv_sq=_get_arr(arrs, _req_str(d, "sum_inv_sq", ctx, non_empty=True)),  # type: ignore[arg-type]
        s_fac=_req_float(d, "s_fac", ctx),
        tied_blocks=[
            (
                _as_int(_req_list_len(tb, 2, f"{ctx}.tied_blocks[{i}]")[0], f"{ctx}.tied_blocks[{i}][0]", min_val=0),
                _as_int(tb[1], f"{ctx}.tied_blocks[{i}][1]", min_val=0),
            )
            for i, tb in enumerate(_req_list(d, "tied_blocks", ctx))
        ],
        feat_names=[_as_str(s, f"{ctx}.feat_names[{i}]") for i, s in enumerate(_req_list(d, "feat_names", ctx))],
        nystrom_mode=_req_bool(d, "nystrom_mode", ctx),
        ny_landmarks=_get_arr(arrs, _opt_str(d, "ny_landmarks", ctx, non_empty=True)),
        ny_W_L=_get_arr(arrs, _opt_str(d, "ny_W_L", ctx, non_empty=True)),
        ny_W_phi=_get_arr(arrs, _opt_str(d, "ny_W_phi", ctx, non_empty=True)),
        ny_phi_mean=_get_arr(arrs, _opt_str(d, "ny_phi_mean", ctx, non_empty=True)),
    )


def _enc_xmodal(xm: CrossModalBilinearSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if xm is None:
        return None
    enc_hits: list[dict[str, Any]] = []
    for sp in xm.hit_specs:
        vtag = str(sp[0])
        if vtag in ("lin", "lin_nl", "nl_lin", "nl_nl"):
            _, nm_a, nm_b, M0, w0, sd0, M1, w1, sd1, sgn = sp
            enc_hits.append(
                {
                    "vtag": vtag,
                    "nm_a": str(nm_a),
                    "nm_b": str(nm_b),
                    "M0": aw.put(M0),
                    "w0": aw.put(w0),
                    "sd0": float(sd0),
                    "M1": aw.put(M1),
                    "w1": aw.put(w1),
                    "sd1": float(sd1),
                    "sgn": float(sgn),
                }
            )
        else:
            _, nm_a, nm_b, sp0, wsp0, aa0, ab0, wh0, sd0, sp1, wsp1, aa1, ab1, wh1, sd1, sgn = sp
            enc_hits.append(
                {
                    "vtag": vtag,
                    "nm_a": str(nm_a),
                    "nm_b": str(nm_b),
                    "sp0": [[int(ii), int(jj)] for ii, jj in sp0],
                    "wsp0": aw.put(np.asarray(wsp0, dtype=np.float64)),
                    "aa0": [int(x) for x in aa0],
                    "ab0": [int(x) for x in ab0],
                    "wh0": aw.put(wh0),
                    "sd0": float(sd0),
                    "sp1": [[int(ii), int(jj)] for ii, jj in sp1],
                    "wsp1": aw.put(np.asarray(wsp1, dtype=np.float64)),
                    "aa1": [int(x) for x in aa1],
                    "ab1": [int(x) for x in ab1],
                    "wh1": aw.put(wh1),
                    "sd1": float(sd1),
                    "sgn": float(sgn),
                }
            )
    return {
        "pool_block_map": {str(k): [str(b) for b in v] for k, v in xm.pool_block_map.items()},
        "lin_specs": {
            str(k): {
                "mu_raw": aw.put(v[0]),
                "rms_row": float(v[1]),
                "mu_z": aw.put(v[2]),
                "W_proj": aw.put(v[3]),
                "out_dim": int(v[4]),
                "top_r2": int(v[5]),
            }
            for k, v in xm.lin_specs.items()
        },
        "quad_specs": {
            str(k): {
                "r2": int(v[0]),
                "W_orth": aw.put(v[1]),
                "mu_q": aw.put(v[2]),
                "rms_q": float(v[3]),
                "mu_qc": aw.put(v[4]),
                "W_proj": aw.put(v[5]),
                "out_dim": int(v[6]),
            }
            for k, v in xm.quad_specs.items()
        },
        "sp_specs": {
            str(k): {
                "keep_mask": aw.put(v[0]),
                "mu0": aw.put(v[1]),
                "sd_k": aw.put(v[2]),
                "ord_sp": [int(x) for x in v[3]],
            }
            for k, v in xm.sp_specs.items()
        },
        "hit_specs": enc_hits,
        "parent_specs": [
            {
                "nm_p": str(nm_p),
                "u_avg": aw.put(u_avg),
                "mu_p": float(mu_p),
                "sd_p": float(sd_p),
                "sgn_p": float(sgn_p),
            }
            for nm_p, u_avg, mu_p, sd_p, sgn_p in xm.parent_specs
        ],
        "sent_pool_spec": (
            {"axes": [_enc_sent_axis(ax, aw) for ax in xm.sent_pool_spec.axes]}
            if xm.sent_pool_spec is not None
            else None
        ),
    }


def _dec_xmodal(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> CrossModalBilinearSpec | None:
    if d is None:
        return None
    ctx = "xmodal_spec"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    lin_specs = {
        _as_str(k, f"{ctx}.lin_specs.key"): (
            _get_arr(arrs, _req_str(v, "mu_raw", f"{ctx}.lin_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _req_float(v, "rms_row", f"{ctx}.lin_specs[{k!r}]"),
            _get_arr(arrs, _req_str(v, "mu_z", f"{ctx}.lin_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _get_arr(arrs, _req_str(v, "W_proj", f"{ctx}.lin_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _req_int(v, "out_dim", f"{ctx}.lin_specs[{k!r}]", min_val=0),
            _req_int(v, "top_r2", f"{ctx}.lin_specs[{k!r}]", min_val=0),
        )
        for k, v in _req_dict(d, "lin_specs", ctx).items()
    }
    quad_specs = {
        _as_str(k, f"{ctx}.quad_specs.key"): (
            _req_int(v, "r2", f"{ctx}.quad_specs[{k!r}]", min_val=0),
            _get_arr(arrs, _req_str(v, "W_orth", f"{ctx}.quad_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _get_arr(arrs, _req_str(v, "mu_q", f"{ctx}.quad_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _req_float(v, "rms_q", f"{ctx}.quad_specs[{k!r}]"),
            _get_arr(arrs, _req_str(v, "mu_qc", f"{ctx}.quad_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _get_arr(arrs, _req_str(v, "W_proj", f"{ctx}.quad_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _req_int(v, "out_dim", f"{ctx}.quad_specs[{k!r}]", min_val=0),
        )
        for k, v in _req_dict(d, "quad_specs", ctx).items()
    }
    sp_specs = {
        _as_str(k, f"{ctx}.sp_specs.key"): (
            _get_arr(arrs, _req_str(v, "keep_mask", f"{ctx}.sp_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _get_arr(arrs, _req_str(v, "mu0", f"{ctx}.sp_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            _get_arr(arrs, _req_str(v, "sd_k", f"{ctx}.sp_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
            [_as_int(x, f"{ctx}.sp_specs[{k!r}].ord_sp[{xi}]", min_val=0) for xi, x in enumerate(_req_list(v, "ord_sp", f"{ctx}.sp_specs[{k!r}]"))],
        )
        for k, v in _req_dict(d, "sp_specs", ctx).items()
    }
    hit_specs: list[tuple[Any, ...]] = []
    for hi_i, h in enumerate(_req_list(d, "hit_specs", ctx)):
        h_ctx = f"{ctx}.hit_specs[{hi_i}]"
        if not isinstance(h, dict):
            raise ValueError(f"{h_ctx} must be a JSON object")
        vtag = _req_str(h, "vtag", h_ctx, non_empty=True)
        if vtag in ("lin", "lin_nl", "nl_lin", "nl_nl"):
            hit_specs.append(
                (
                    vtag,
                    _req_str(h, "nm_a", h_ctx),
                    _req_str(h, "nm_b", h_ctx),
                    _get_arr(arrs, _opt_str(h, "M0", h_ctx, non_empty=True)),
                    _get_arr(arrs, _opt_str(h, "w0", h_ctx, non_empty=True)),
                    _req_float(h, "sd0", h_ctx),
                    _get_arr(arrs, _opt_str(h, "M1", h_ctx, non_empty=True)),
                    _get_arr(arrs, _opt_str(h, "w1", h_ctx, non_empty=True)),
                    _req_float(h, "sd1", h_ctx),
                    _req_float(h, "sgn", h_ctx),
                )
            )
        else:
            sp0_l: list[tuple[int, int]] = []
            for pi, pr in enumerate(_req_list(h, "sp0", h_ctx)):
                if not isinstance(pr, list) or len(pr) != 2:
                    raise ValueError(f"{h_ctx}.sp0[{pi}] must be a 2-element list")
                sp0_l.append((_as_int(pr[0], f"{h_ctx}.sp0[{pi}][0]", min_val=0), _as_int(pr[1], f"{h_ctx}.sp0[{pi}][1]", min_val=0)))
            sp1_l: list[tuple[int, int]] = []
            for pi, pr in enumerate(_req_list(h, "sp1", h_ctx)):
                if not isinstance(pr, list) or len(pr) != 2:
                    raise ValueError(f"{h_ctx}.sp1[{pi}] must be a 2-element list")
                sp1_l.append((_as_int(pr[0], f"{h_ctx}.sp1[{pi}][0]", min_val=0), _as_int(pr[1], f"{h_ctx}.sp1[{pi}][1]", min_val=0)))
            hit_specs.append(
                (
                    vtag,
                    _req_str(h, "nm_a", h_ctx),
                    _req_str(h, "nm_b", h_ctx),
                    sp0_l,
                    _get_arr(arrs, _opt_str(h, "wsp0", h_ctx, non_empty=True)),
                    [_as_int(x, f"{h_ctx}.aa0[{xi}]", min_val=0) for xi, x in enumerate(_req_list(h, "aa0", h_ctx))],
                    [_as_int(x, f"{h_ctx}.ab0[{xi}]", min_val=0) for xi, x in enumerate(_req_list(h, "ab0", h_ctx))],
                    _get_arr(arrs, _opt_str(h, "wh0", h_ctx, non_empty=True)),
                    _req_float(h, "sd0", h_ctx),
                    sp1_l,
                    _get_arr(arrs, _opt_str(h, "wsp1", h_ctx, non_empty=True)),
                    [_as_int(x, f"{h_ctx}.aa1[{xi}]", min_val=0) for xi, x in enumerate(_req_list(h, "aa1", h_ctx))],
                    [_as_int(x, f"{h_ctx}.ab1[{xi}]", min_val=0) for xi, x in enumerate(_req_list(h, "ab1", h_ctx))],
                    _get_arr(arrs, _opt_str(h, "wh1", h_ctx, non_empty=True)),
                    _req_float(h, "sd1", h_ctx),
                    _req_float(h, "sgn", h_ctx),
                )
            )
    parent_specs = [
        (
            _req_str(p, "nm_p", f"{ctx}.parent_specs[{pi}]"),
            _get_arr(arrs, _req_str(p, "u_avg", f"{ctx}.parent_specs[{pi}]", non_empty=True)),  # type: ignore[arg-type]
            _req_float(p, "mu_p", f"{ctx}.parent_specs[{pi}]"),
            _req_float(p, "sd_p", f"{ctx}.parent_specs[{pi}]"),
            _req_float(p, "sgn_p", f"{ctx}.parent_specs[{pi}]"),
        )
        for pi, p in enumerate(_req_list(d, "parent_specs", ctx))
    ]
    sp_d = d.get("sent_pool_spec")
    sent_pool_spec = (
        FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in _req_list(sp_d, "axes", f"{ctx}.sent_pool_spec")])
        if sp_d is not None
        else None
    )
    return CrossModalBilinearSpec(
        pool_block_map={
            _as_str(k, f"{ctx}.pool_block_map.key"): [_as_str(b, f"{ctx}.pool_block_map[{k!r}][{bi}]") for bi, b in enumerate(v)]
            for k, v in _req_dict(d, "pool_block_map", ctx).items()
        },
        lin_specs=lin_specs,
        quad_specs=quad_specs,
        sp_specs=sp_specs,
        hit_specs=hit_specs,
        parent_specs=parent_specs,
        sent_pool_spec=sent_pool_spec,
    )


def _enc_mkl(mkl: MKLTransformSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if mkl is None:
        return None

    def _enc_st(sp: MKLStructKernelSpec) -> dict[str, Any]:
        return {
            "block_name": str(sp.block_name),
            "keep_mask": aw.put(sp.keep_mask),
            "mu": aw.put(sp.mu),
            "sd": aw.put(sp.sd),
            "Xt": aw.put(sp.Xt),
            "a2_t": aw.put(sp.a2_t),
            "med_d2": float(sp.med_d2),
            "med_d": float(sp.med_d),
            "lex_mu_raw": aw.put(sp.lex_mu_raw),
            "lex_rms_row": float(sp.lex_rms_row),
            "lex_mu_z": aw.put(sp.lex_mu_z),
            "lex_W_proj": aw.put(sp.lex_W_proj),
        }

    return {
        "struct_specs": {k: _enc_st(v) for k, v in mkl.struct_specs.items()},
        "text_struct_specs": {k: _enc_st(v) for k, v in mkl.text_struct_specs.items()},
        "sent_specs": {
            k: {
                "kind": str(v.kind),
                "gammas": [float(g) for g in v.gammas],
                "med_u": float(v.med_u),
                "tr_unique_embeds": aw.put(v.tr_unique_embeds),
                "tr_row_sent_weights": aw.put(v.tr_row_sent_weights),
                "h_tr": aw.put(v.h_tr),
                "nystrom_mode": bool(v.nystrom_mode),
                "ny_landmarks": aw.put(v.ny_landmarks),
                "ny_W_L": aw.put(v.ny_W_L),
                "ny_Z_pat_tr": aw.put(v.ny_Z_pat_tr),
            }
            for k, v in mkl.sent_specs.items()
        },
        "gram_projs": [
            {
                "name": str(gp.name),
                "src_kind": str(gp.src_kind),
                "src_a": str(gp.src_a),
                "src_b": str(gp.src_b),
                "use_centered_left": bool(gp.use_centered_left),
                "use_has_mask": bool(gp.use_has_mask),
                "tr_col_mean": aw.put(gp.tr_col_mean),
                "tr_grand_mean": float(gp.tr_grand_mean),
                "h_tr": aw.put(gp.h_tr),
                "lm_idx": aw.put(gp.lm_idx),
                "inv_sq": aw.put(gp.inv_sq),
                "s_fac": float(gp.s_fac),
                "tied_blocks": [[int(lo), int(hi)] for lo, hi in gp.tied_blocks],
            }
            for gp in mkl.gram_projs
        ],
        "block_order": list(mkl.block_order),
    }


def _dec_mkl(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> MKLTransformSpec | None:
    if d is None:
        return None
    ctx = "mkl_spec"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")

    def _dec_st(sd: Mapping[str, Any], s_ctx: str) -> MKLStructKernelSpec:
        if not isinstance(sd, dict):
            raise ValueError(f"{s_ctx} must be a JSON object")
        return MKLStructKernelSpec(
            block_name=_req_str(sd, "block_name", s_ctx),
            keep_mask=_get_arr(arrs, _req_str(sd, "keep_mask", s_ctx, non_empty=True)),  # type: ignore[arg-type]
            mu=_get_arr(arrs, _req_str(sd, "mu", s_ctx, non_empty=True)),  # type: ignore[arg-type]
            sd=_get_arr(arrs, _req_str(sd, "sd", s_ctx, non_empty=True)),  # type: ignore[arg-type]
            Xt=_get_arr(arrs, _req_str(sd, "Xt", s_ctx, non_empty=True)),  # type: ignore[arg-type]
            a2_t=_get_arr(arrs, _req_str(sd, "a2_t", s_ctx, non_empty=True)),  # type: ignore[arg-type]
            med_d2=_req_float(sd, "med_d2", s_ctx),
            med_d=_req_float(sd, "med_d", s_ctx),
            lex_mu_raw=_get_arr(arrs, _opt_str(sd, "lex_mu_raw", s_ctx, non_empty=True) if "lex_mu_raw" in sd else None),
            lex_rms_row=_as_float(sd.get("lex_rms_row", 1.0), f"{s_ctx}.lex_rms_row"),
            lex_mu_z=_get_arr(arrs, _opt_str(sd, "lex_mu_z", s_ctx, non_empty=True) if "lex_mu_z" in sd else None),
            lex_W_proj=_get_arr(arrs, _opt_str(sd, "lex_W_proj", s_ctx, non_empty=True) if "lex_W_proj" in sd else None),
        )

    gram_projs: list[MKLGramProjSpec] = []
    for gi, gp in enumerate(_req_list(d, "gram_projs", ctx)):
        g_ctx = f"{ctx}.gram_projs[{gi}]"
        if not isinstance(gp, dict):
            raise ValueError(f"{g_ctx} must be a JSON object")
        tb_l: list[tuple[int, int]] = []
        for ti, tb in enumerate(_req_list(gp, "tied_blocks", g_ctx)):
            if not isinstance(tb, list) or len(tb) != 2:
                raise ValueError(f"{g_ctx}.tied_blocks[{ti}] must be a 2-element list")
            tb_l.append((_as_int(tb[0], f"{g_ctx}.tied_blocks[{ti}][0]", min_val=0), _as_int(tb[1], f"{g_ctx}.tied_blocks[{ti}][1]", min_val=0)))
        gram_projs.append(
            MKLGramProjSpec(
                name=_req_str(gp, "name", g_ctx),
                src_kind=_req_str(gp, "src_kind", g_ctx),
                src_a=_req_str(gp, "src_a", g_ctx),
                src_b=_req_str(gp, "src_b", g_ctx),
                use_centered_left=_req_bool(gp, "use_centered_left", g_ctx),
                use_has_mask=_req_bool(gp, "use_has_mask", g_ctx),
                tr_col_mean=_get_arr(arrs, _req_str(gp, "tr_col_mean", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                tr_grand_mean=_req_float(gp, "tr_grand_mean", g_ctx),
                h_tr=_get_arr(arrs, _opt_str(gp, "h_tr", g_ctx, non_empty=True) if "h_tr" in gp else None),
                lm_idx=_get_arr(arrs, _opt_str(gp, "lm_idx", g_ctx, non_empty=True) if "lm_idx" in gp else None),
                inv_sq=_get_arr(arrs, _req_str(gp, "inv_sq", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                s_fac=_req_float(gp, "s_fac", g_ctx),
                tied_blocks=tb_l,
            )
        )

    return MKLTransformSpec(
        struct_specs={_as_str(k, f"{ctx}.struct_specs.key"): _dec_st(v, f"{ctx}.struct_specs[{k!r}]") for k, v in _req_dict(d, "struct_specs", ctx).items()},
        text_struct_specs={_as_str(k, f"{ctx}.text_struct_specs.key"): _dec_st(v, f"{ctx}.text_struct_specs[{k!r}]") for k, v in _req_dict(d, "text_struct_specs", ctx).items()},
        sent_specs={
            _as_str(k, f"{ctx}.sent_specs.key"): MKLSentenceKernelSpec(
                kind=_req_str(v, "kind", f"{ctx}.sent_specs[{k!r}]"),
                gammas=tuple(_as_float(g, f"{ctx}.sent_specs[{k!r}].gammas[{gi}]") for gi, g in enumerate(_req_list(v, "gammas", f"{ctx}.sent_specs[{k!r}]"))),
                med_u=_req_float(v, "med_u", f"{ctx}.sent_specs[{k!r}]"),
                tr_unique_embeds=_get_arr(arrs, _req_str(v, "tr_unique_embeds", f"{ctx}.sent_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
                tr_row_sent_weights=_get_arr(arrs, _req_str(v, "tr_row_sent_weights", f"{ctx}.sent_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
                h_tr=_get_arr(arrs, _req_str(v, "h_tr", f"{ctx}.sent_specs[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
                nystrom_mode=_as_bool(v.get("nystrom_mode", False), f"{ctx}.sent_specs[{k!r}].nystrom_mode"),
                ny_landmarks=_get_arr(arrs, _opt_str(v, "ny_landmarks", f"{ctx}.sent_specs[{k!r}]", non_empty=True) if "ny_landmarks" in v else None),
                ny_W_L=_get_arr(arrs, _opt_str(v, "ny_W_L", f"{ctx}.sent_specs[{k!r}]", non_empty=True) if "ny_W_L" in v else None),
                ny_Z_pat_tr=_get_arr(arrs, _opt_str(v, "ny_Z_pat_tr", f"{ctx}.sent_specs[{k!r}]", non_empty=True) if "ny_Z_pat_tr" in v else None),
            )
            for k, v in _req_dict(d, "sent_specs", ctx).items()
        },
        gram_projs=gram_projs,
        block_order=tuple(_as_str(b, f"{ctx}.block_order[{bi}]") for bi, b in enumerate(_req_list(d, "block_order", ctx))),
    )


def _enc_predictor(m: Any, aw: _ArrayStoreWriter, lw: _LGBStoreWriter) -> dict[str, Any] | None:
    if m is None:
        return None
    k = str(m.kind)
    extra_meta: dict[str, Any] = {}
    if hasattr(m, "_input_bundle"):
        extra_meta["_input_bundle"] = str(m._input_bundle)
    if hasattr(m, "_input_mat"):
        extra_meta["_input_mat"] = str(m._input_mat)

    if k == "const":
        return {"kind": k, "value": float(m.value), **extra_meta}
    if k == "linear":
        return {
            "kind": k,
            "w": aw.put(m.w),
            "b0": float(m.b0),
            "is_binary": bool(m.is_binary),
            "clip_eps": float(m.clip_eps),
            "col_idx": aw.put(m.col_idx),
            "adapter": _enc_adapter(m.adapter, aw),
            "center": aw.put(m.center),
            "scale": aw.put(m.scale),
            "clip_val": _opt_float_enc(m.clip_val),
            "w_sym": aw.put(m.w_sym),
            "b0_sym": _opt_float_enc(m.b0_sym),
            "anti_sym": bool(m.anti_sym),
            "input_source": str(m.input_source),
            **extra_meta,
        }
    if k == "block_linear":
        return {
            "kind": k,
            "block_order": list(m.block_order),
            "means": {bk: aw.put(v) for bk, v in m.means.items()},
            "scales": {bk: aw.put(v) for bk, v in m.scales.items()},
            "lambdas": {bk: _opt_float_enc(v) for bk, v in m.lambdas.items()},
            "coef": aw.put(m.coef),
            "intercept": float(m.intercept),
            "clip_val": _opt_float_enc(m.clip_val),
            "is_binary": bool(m.is_binary),
            "use_scaled_w": bool(m.use_scaled_w),
            "coef_sym": aw.put(m.coef_sym),
            "intercept_sym": _opt_float_enc(m.intercept_sym),
            "clip_eps": float(m.clip_eps),
            **extra_meta,
        }
    if k == "lgbm":
        return {
            "kind": k,
            "model_key": lw.put(m.model_str),
            "is_binary": bool(m.is_binary),
            "sym_model_key": lw.put(m.sym_model_str),
            "sym_mode": str(m.sym_mode),
            "y_loc": float(m.y_loc),
            "y_scale": float(m.y_scale),
            "clip_eps": float(m.clip_eps),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "tree_forest":
        return {
            "kind": k,
            "children_left": aw.put(m.children_left),
            "children_right": aw.put(m.children_right),
            "feature": aw.put(m.feature),
            "threshold": aw.put(m.threshold),
            "value": aw.put(m.value),
            "tree_offsets": aw.put(m.tree_offsets),
            "is_binary": bool(m.is_binary),
            "clip_eps": float(m.clip_eps),
            "anti_sym_forest": _enc_predictor(m.anti_sym_forest, aw, lw),
            "y_mean": float(m.y_mean),
            "y_scale": float(m.y_scale),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "causal_forest":
        def _enc_grf(g: PackedGRFForest) -> dict[str, Any]:
            return {
                "children_left": aw.put(g.children_left),
                "children_right": aw.put(g.children_right),
                "feature": aw.put(g.feature),
                "threshold": aw.put(g.threshold),
                "precond": aw.put(g.precond),
                "jac": aw.put(g.jac),
                "tree_offsets": aw.put(g.tree_offsets),
            }
        return {
            "kind": k,
            "cf_pos": _enc_grf(m.cf_pos),
            "cf_neg": _enc_grf(m.cf_neg),
            "y_scale": float(m.y_scale),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "resmlp":
        return {
            "kind": k,
            "weights": {wk: aw.put(wv) for wk, wv in m.weights.items()},
            "is_binary": bool(m.is_binary),
            "y_loc": float(m.y_loc),
            "y_scale": float(m.y_scale),
            "clip_eps": float(m.clip_eps),
            "sym_weights": {wk: aw.put(wv) for wk, wv in m.sym_weights.items()} if m.sym_weights is not None else None,
            "sym_mode": str(m.sym_mode),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "pair_spline_v2":
        return {
            "kind": k,
            "scan_idx": aw.put(m.scan_idx),
            "lin_idx": aw.put(m.lin_idx),
            "sp_specs": [[int(c), int(ks), float(mu), float(sd), float(q)] for c, ks, mu, sd, q in m.sp_specs],
            "pair_specs": [[int(i), int(j), float(mu), float(sd)] for i, j, mu, sd in m.pair_specs],
            "tri_mode": str(m.tri_mode),
            "tri_s3_idx": aw.put(m.tri_s3_idx),
            "tri_m3": aw.put(m.tri_m3),
            "tri_sd3": aw.put(m.tri_sd3),
            "tri_dedup": aw.put(m.tri_dedup),
            "tri_flips": aw.put(m.tri_flips),
            "tri_specs": [[int(i), int(j), int(kk), float(mu), float(sd)] for i, j, kk, mu, sd in m.tri_specs],
            "spline1d_specs": [
                {
                    "col_in_scan": int(sp1.col_in_scan),
                    "qs": aw.put(sp1.qs),
                    "hs": aw.put(sp1.hs),
                    "mu": aw.put(sp1.mu),
                    "sd": aw.put(sp1.sd),
                }
                for sp1 in m.spline1d_specs
            ],
            "head": _enc_predictor(m.head, aw, lw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "kernel_block":
        return {
            "kind": k,
            "adapter": _enc_adapter(m.adapter, aw),
            "mu_x": aw.put(m.mu_x),
            "scale_x": aw.put(m.scale_x),
            "maps": [
                {
                    "name": str(bnm),
                    "kind": str(km.kind),
                    "gamma": float(km.gamma),
                    "sqrt_w": aw.put(km.sqrt_w),
                    "landmarks": aw.put(km.landmarks),
                    "proj": aw.put(km.proj),
                    "rms": float(km.rms),
                }
                for bnm, km in m.maps
            ],
            "head": _enc_predictor(m.head, aw, lw),
            "include_lin_block": bool(m.include_lin_block),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "additive_1d_rkhs":
        return {
            "kind": k,
            "sel_cols": aw.put(m.sel_cols),
            "mu_j": aw.put(m.mu_j),
            "sd_j": aw.put(m.sd_j),
            "blocks": [
                {
                    "name": str(bnm),
                    "blk_rms": float(brms),
                    "grids": [
                        {
                            "col_loc": int(g.col_loc),
                            "bw": float(g.bw),
                            "grid": aw.put(g.grid),
                            "W_g": aw.put(g.W_g),
                            "mu_p": aw.put(g.mu_p),
                            "rms": float(g.rms),
                        }
                        for g in grids
                    ],
                }
                for bnm, brms, grids in m.blocks
            ],
            "head": _enc_predictor(m.head, aw, lw),
            "anti_sym_head": _enc_predictor(m.anti_sym_head, aw, lw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "mr_huber":
        return {
            "kind": k,
            "base_block": _enc_predictor(m.base_block, aw, lw),
            "base_lgb": _enc_predictor(m.base_lgb, aw, lw),
            "d0": float(m.d0),
            "med_r": float(m.med_r),
            "d_aux": int(m.d_aux),
            "b0_s": float(m.b0_s),
            "w_s": aw.put(m.w_s),
            "b0_d": float(m.b0_d),
            "w_d": aw.put(m.w_d),
            "huber_coef": aw.put(m.huber_coef),
            "huber_intercept": float(m.huber_intercept),
            "use_huber_linear": bool(m.use_huber_linear),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            **extra_meta,
        }
    if k == "huber_r":
        return {
            "kind": k,
            "jb": _enc_predictor(m.jb, aw, lw),
            "adapter": _enc_adapter(m.adapter, aw),
            "psi_r": float(m.psi_r),
            "coef": aw.put(m.coef),
            **extra_meta,
        }
    if k == "x_learner":
        return {
            "kind": k,
            "x0": _enc_predictor(m.x0, aw, lw),
            "x1": _enc_predictor(m.x1, aw, lw),
            **extra_meta,
        }
    if k == "dina_logit":
        return {
            "kind": k,
            "mode": str(m.mode),
            "jb": _enc_predictor(m.jb, aw, lw),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            "w": aw.put(m.w),
            "b0": float(m.b0),
            "w_neg": aw.put(m.w_neg),
            "b0_neg": float(m.b0_neg),
            "top_ds": aw.put(m.top_ds),
            "mu_ds": aw.put(m.mu_ds),
            "sd_ds": aw.put(m.sd_ds),
            "ecdf_specs": [
                {
                    "j_loc": int(jl),
                    "u_vals": aw.put(uv),
                    "cdf_v": aw.put(cv),
                    "norm_specs": [[int(ih), float(mb), float(sb)] for ih, mb, sb in ns],
                }
                for jl, uv, cv, ns in m.ecdf_specs
            ],
            "pair_specs": [[int(i), int(j), float(mp), float(sp)] for i, j, mp, sp in m.pair_specs],
            "th0": float(m.th0),
            "n_steps": int(m.n_steps),
            "eta": float(m.eta),
            "gbdt_steps": [_enc_predictor(st, aw, lw) for st in m.gbdt_steps],
            **extra_meta,
        }
    if k == "pooled_s_block":
        return {
            "kind": k,
            "int_cols": aw.put(m.int_cols),
            "mu_i": aw.put(m.mu_i),
            "sd_i": aw.put(m.sd_i),
            "head": _enc_predictor(m.head, aw, lw),
            "xmodal_spec": _enc_xmodal(m.xmodal_spec, aw),
            **extra_meta,
        }
    if k == "pooled_s_wrapper":
        return {
            "kind": k,
            "pos_model": _enc_predictor(m.pos_model, aw, lw),
            "neg_model": _enc_predictor(m.neg_model, aw, lw),
            "adapter": _enc_adapter(m.adapter, aw),
            "col_idx": aw.put(m.col_idx),
            "xmodal_spec": _enc_xmodal(m.xmodal_spec, aw),
            "append_xmodal_parents": bool(m.append_xmodal_parents),
            **extra_meta,
        }
    if k == "pooled_s_mkl":
        return {
            "kind": k,
            "mkl_spec": _enc_mkl(m.mkl_spec, aw),
            "int_cols": aw.put(m.int_cols),
            "mu_i": aw.put(m.mu_i),
            "sd_i": aw.put(m.sd_i),
            "signed_axes": [[str(bnm), int(j_ax)] for bnm, j_ax in m.signed_axes],
            "head": _enc_predictor(m.head, aw, lw),
            **extra_meta,
        }
    if k == "rmst_binned":
        return {
            "kind": k,
            "jb_t": _enc_predictor(m.jb_t, aw, lw),
            "jb_ev": _enc_predictor(m.jb_ev, aw, lw),
            "adapter": _enc_adapter(m.adapter, aw),
            "bin_locs": aw.put(m.bin_locs),
            "ev_mode": str(m.ev_mode),
            "km": aw.put(m.km),
            "b0": float(m.b0),
            "w": aw.put(m.w),
            "lgb_model_key": lw.put(m.lgb_model_str),
            "ws": aw.put(m.ws),
            **extra_meta,
        }
    if k == "rmst_exact":
        def _enc_bc(bc: BreslowCoefSpec | None) -> dict[str, Any] | None:
            if bc is None:
                return None
            return {
                "is_clipped": bool(bc.is_clipped),
                "coef": aw.put(bc.coef),
                "center": aw.put(bc.center),
                "scale": aw.put(bc.scale),
            }

        def _enc_ci(ci: CoxInterSpec | None) -> dict[str, Any] | None:
            if ci is None:
                return None
            return {
                "cols": aw.put(ci.cols),
                "flips": aw.put(ci.flips),
                "mu": aw.put(ci.mu),
                "sd": aw.put(ci.sd),
            }

        def _enc_lgbh(lh: ExactLGBHazardSpec | None) -> dict[str, Any] | None:
            if lh is None:
                return None
            return {
                "edges": aw.put(lh.edges),
                "is_poisson": bool(lh.is_poisson),
                "base_rate": float(lh.base_rate),
                "bin_rates": aw.put(lh.bin_rates),
                "model_key": lw.put(lh.model_str),
            }

        def _enc_pev(pe: PooledRMSTEvSpec | None) -> dict[str, Any] | None:
            if pe is None:
                return None
            return {
                "jb_t": _enc_predictor(pe.jb_t, aw, lw),
                "jb_ev": _enc_predictor(pe.jb_ev, aw, lw),
                "adapter": _enc_adapter(pe.adapter, aw),
                "xmodal_spec": _enc_xmodal(pe.xmodal_spec, aw),
                "z_keep_cols": aw.put(pe.z_keep_cols),
                "int_cols": aw.put(pe.int_cols),
                "int_mu": aw.put(pe.int_mu),
                "int_sd": aw.put(pe.int_sd),
                "ce_grid": aw.put(pe.ce_grid),
                "pooled_sign": float(pe.pooled_sign),
                "cox_pos_l0": aw.put(pe.cox_pos_l0),
                "cox_pos_c": _enc_bc(pe.cox_pos_c),
                "cox_neg_l0": aw.put(pe.cox_neg_l0),
                "cox_neg_c": _enc_bc(pe.cox_neg_c),
                "lgb_pos": _enc_lgbh(pe.lgb_pos),
                "lgb_neg": _enc_lgbh(pe.lgb_neg),
                "gam_t": _enc_predictor(pe.gam_t, aw, lw),
                "gam_ev": _enc_predictor(pe.gam_ev, aw, lw),
            }

        return {
            "kind": k,
            "jb_t": _enc_predictor(m.jb_t, aw, lw),
            "jb_ev": _enc_predictor(m.jb_ev, aw, lw),
            "adapter": _enc_adapter(m.adapter, aw),
            "xmodal_spec": _enc_xmodal(m.xmodal_spec, aw),
            "ev_grid": aw.put(m.ev_grid),
            "v34_exact_rmst": bool(m.v34_exact_rmst),
            "mix_survival": bool(m.mix_survival),
            "ev_mode": str(m.ev_mode),
            "ws": aw.put(m.ws),
            "km": aw.put(m.km),
            "ph_cols": aw.put(m.ph_cols),
            "l0_ph": aw.put(m.l0_ph),
            "c_ph": _enc_bc(m.c_ph),
            "l0_nph": aw.put(m.l0_nph),
            "c_nph": _enc_bc(m.c_nph),
            "inter_spec": _enc_ci(m.inter_spec),
            "l0_inter": aw.put(m.l0_inter),
            "c_inter": _enc_bc(m.c_inter),
            "lgb_spec": _enc_lgbh(m.lgb_spec),
            "pooled_ev": _enc_pev(m.pooled_ev),
            "gam_t": _enc_predictor(m.gam_t, aw, lw),
            "gam_ev": _enc_predictor(m.gam_ev, aw, lw),
            "lowdof_cols": aw.put(m.lowdof_cols),
            "l0_lowdof": aw.put(m.l0_lowdof),
            "c_lowdof": _enc_bc(m.c_lowdof),
            "l0_nph_lowdof": aw.put(m.l0_nph_lowdof),
            "c_nph_lowdof": _enc_bc(m.c_nph_lowdof),
            "ipcw_gam": _enc_predictor(m.ipcw_gam, aw, lw),
            "ipcw_gam_w": float(m.ipcw_gam_w),
            **extra_meta,
        }
    raise ValueError(f"Unsupported predictor kind for serialization: {k!r}")


_PREDICTOR_META_KEYS = frozenset({"_input_bundle", "_input_mat"})
_PREDICTOR_REQUIRED_KEYS_BY_KIND: dict[str, frozenset[str]] = {
    "const": frozenset({"kind", "value"}),
    "linear": frozenset(
        {
            "kind", "w", "b0", "is_binary", "clip_eps", "col_idx", "adapter",
            "center", "scale", "clip_val", "w_sym", "b0_sym", "anti_sym", "input_source",
        }
    ),
    "block_linear": frozenset(
        {
            "kind", "block_order", "means", "scales", "lambdas", "coef", "intercept",
            "clip_val", "is_binary", "use_scaled_w", "coef_sym", "intercept_sym", "clip_eps",
        }
    ),
    "lgbm": frozenset(
        {
            "kind", "model_key", "is_binary", "sym_model_key", "sym_mode",
            "y_loc", "y_scale", "clip_eps", "adapter", "col_idx",
        }
    ),
    "tree_forest": frozenset(
        {
            "kind", "children_left", "children_right", "feature", "threshold", "value",
            "tree_offsets", "is_binary", "clip_eps", "anti_sym_forest",
            "y_mean", "y_scale", "adapter", "col_idx",
        }
    ),
    "causal_forest": frozenset({"kind", "cf_pos", "cf_neg", "y_scale", "adapter", "col_idx"}),
    "resmlp": frozenset(
        {
            "kind", "weights", "is_binary", "y_loc", "y_scale", "clip_eps",
            "sym_weights", "sym_mode", "adapter", "col_idx",
        }
    ),
    "pair_spline_v2": frozenset(
        {
            "kind", "scan_idx", "lin_idx", "sp_specs", "pair_specs", "tri_mode",
            "tri_s3_idx", "tri_m3", "tri_sd3", "tri_dedup", "tri_flips",
            "tri_specs", "spline1d_specs", "head", "col_idx",
        }
    ),
    "kernel_block": frozenset(
        {"kind", "adapter", "mu_x", "scale_x", "maps", "head", "include_lin_block", "col_idx"}
    ),
    "additive_1d_rkhs": frozenset(
        {"kind", "sel_cols", "mu_j", "sd_j", "blocks", "head", "anti_sym_head", "col_idx"}
    ),
    "mr_huber": frozenset(
        {
            "kind", "base_block", "base_lgb", "d0", "med_r", "d_aux", "b0_s", "w_s",
            "b0_d", "w_d", "huber_coef", "huber_intercept", "use_huber_linear",
            "adapter", "col_idx",
        }
    ),
    "huber_r": frozenset({"kind", "jb", "adapter", "psi_r", "coef"}),
    "x_learner": frozenset({"kind", "x0", "x1"}),
    "dina_logit": frozenset(
        {
            "kind", "mode", "jb", "adapter", "col_idx", "w", "b0", "w_neg", "b0_neg",
            "top_ds", "mu_ds", "sd_ds", "ecdf_specs", "pair_specs",
            "th0", "n_steps", "eta", "gbdt_steps",
        }
    ),
    "pooled_s_block": frozenset({"kind", "int_cols", "mu_i", "sd_i", "head", "xmodal_spec"}),
    "pooled_s_wrapper": frozenset(
        {"kind", "pos_model", "neg_model", "adapter", "col_idx", "xmodal_spec", "append_xmodal_parents"}
    ),
    "pooled_s_mkl": frozenset(
        {"kind", "mkl_spec", "int_cols", "mu_i", "sd_i", "signed_axes", "head"}
    ),
    "rmst_binned": frozenset(
        {
            "kind", "jb_t", "jb_ev", "adapter", "bin_locs", "ev_mode",
            "km", "b0", "w", "lgb_model_key", "ws",
        }
    ),
    "rmst_exact": frozenset(
        {
            "kind", "jb_t", "jb_ev", "adapter", "xmodal_spec", "ev_grid",
            "v34_exact_rmst", "mix_survival", "ev_mode", "ws", "km",
            "ph_cols", "l0_ph", "c_ph", "l0_nph", "c_nph", "inter_spec",
            "l0_inter", "c_inter", "lgb_spec", "pooled_ev", "gam_t", "gam_ev",
            "lowdof_cols", "l0_lowdof", "c_lowdof", "l0_nph_lowdof",
            "c_nph_lowdof", "ipcw_gam", "ipcw_gam_w",
        }
    ),
}


def _dec_predictor(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    lgbs: Mapping[str, str],
    *,
    ctx: str = "predictor",
) -> Any:
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(d).__name__}")
    k = _req_str(d, "kind", ctx, non_empty=True)
    req_p_keys = _PREDICTOR_REQUIRED_KEYS_BY_KIND.get(k)
    if req_p_keys is None:
        raise ValueError(f"Unsupported predictor kind in archive: {k!r}")
    _check_exact_keys(d, req_p_keys | _PREDICTOR_META_KEYS, ctx, required=req_p_keys)
    obj: Any
    if k == "const":
        obj = ConstPredictor(value=_req_float(d, "value", ctx))
    elif k == "linear":
        obj = LinearPredictor(
            w=_get_arr(arrs, _req_str(d, "w", ctx, non_empty=True)),  # type: ignore[arg-type]
            b0=_req_float(d, "b0", ctx),
            is_binary=_req_bool(d, "is_binary", ctx),
            clip_eps=_req_float(d, "clip_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            center=_get_arr(arrs, _opt_str(d, "center", ctx, non_empty=True)),
            scale=_get_arr(arrs, _opt_str(d, "scale", ctx, non_empty=True)),
            clip_val=_opt_float(d, "clip_val", ctx),
            w_sym=_get_arr(arrs, _opt_str(d, "w_sym", ctx, non_empty=True)),
            b0_sym=_opt_float(d, "b0_sym", ctx),
            anti_sym=_req_bool(d, "anti_sym", ctx),
            input_source=_req_str(d, "input_source", ctx, non_empty=True),
        )
    elif k == "block_linear":
        bl_ord = _req_list(d, "block_order", ctx)
        if not all(isinstance(b, str) and b.strip() for b in bl_ord):
            raise ValueError(f"{ctx}.block_order must contain non-empty strings")
        means_d = _req_dict(d, "means", ctx)
        lambdas_d = _req_dict(d, "lambdas", ctx)
        scales_d = _req_dict(d, "scales", ctx) if "scales" in d else {}
        lam_out: dict[str, float] = {}
        for bk, lv in lambdas_d.items():
            if not isinstance(bk, str):
                raise ValueError(f"{ctx}.lambdas keys must be strings")
            if lv is None:
                lam_out[bk] = float("inf")
            elif isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(float(lv)):
                raise ValueError(f"{ctx}.lambdas[{bk!r}] must be a finite number or null, got {lv!r}")
            else:
                lam_out[bk] = float(lv)
        obj = BlockLinearPredictor(
            block_order=tuple(bl_ord),
            means={str(bk): _get_arr(arrs, ak) for bk, ak in means_d.items()},  # type: ignore[misc]
            lambdas=lam_out,
            coef=_get_arr(arrs, _req_str(d, "coef", ctx, non_empty=True)),  # type: ignore[arg-type]
            intercept=_req_float(d, "intercept", ctx),
            scales={str(bk): _get_arr(arrs, ak) for bk, ak in scales_d.items()},  # type: ignore[misc]
            clip_val=_opt_float(d, "clip_val", ctx),
            is_binary=_req_bool(d, "is_binary", ctx),
            use_scaled_w=_req_bool(d, "use_scaled_w", ctx),
            coef_sym=_get_arr(arrs, _opt_str(d, "coef_sym", ctx, non_empty=True)),
            intercept_sym=_opt_float(d, "intercept_sym", ctx),
            clip_eps=_req_float(d, "clip_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
        )
    elif k == "lgbm":
        obj = PureLGBMPredictor(
            model_str=_get_lgb(lgbs, d.get("model_key")),
            is_binary=_req_bool(d, "is_binary", ctx),
            sym_model_str=_get_lgb(lgbs, d.get("sym_model_key")) or None,
            sym_mode=_req_str(d, "sym_mode", ctx, non_empty=True),
            y_loc=_req_float(d, "y_loc", ctx),
            y_scale=_req_float(d, "y_scale", ctx, strictly_pos=True),
            clip_eps=_req_float(d, "clip_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "tree_forest":
        obj = PureTreeForestPredictor(
            children_left=_get_arr(arrs, _req_str(d, "children_left", ctx, non_empty=True)),  # type: ignore[arg-type]
            children_right=_get_arr(arrs, _req_str(d, "children_right", ctx, non_empty=True)),  # type: ignore[arg-type]
            feature=_get_arr(arrs, _req_str(d, "feature", ctx, non_empty=True)),  # type: ignore[arg-type]
            threshold=_get_arr(arrs, _req_str(d, "threshold", ctx, non_empty=True)),  # type: ignore[arg-type]
            value=_get_arr(arrs, _req_str(d, "value", ctx, non_empty=True)),  # type: ignore[arg-type]
            tree_offsets=_get_arr(arrs, _req_str(d, "tree_offsets", ctx, non_empty=True)),  # type: ignore[arg-type]
            is_binary=_req_bool(d, "is_binary", ctx),
            clip_eps=_req_float(d, "clip_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
            anti_sym_forest=_dec_predictor(d.get("anti_sym_forest"), arrs, lgbs, ctx=f"{ctx}.anti_sym_forest"),
            y_mean=_req_float(d, "y_mean", ctx),
            y_scale=_req_float(d, "y_scale", ctx, strictly_pos=True),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "causal_forest":
        def _dec_grf(gd: Mapping[str, Any], g_ctx: str) -> PackedGRFForest:
            if not isinstance(gd, dict):
                raise ValueError(f"{g_ctx} must be a JSON object")
            return PackedGRFForest(
                children_left=_get_arr(arrs, _req_str(gd, "children_left", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                children_right=_get_arr(arrs, _req_str(gd, "children_right", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                feature=_get_arr(arrs, _req_str(gd, "feature", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                threshold=_get_arr(arrs, _req_str(gd, "threshold", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                precond=_get_arr(arrs, _req_str(gd, "precond", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                jac=_get_arr(arrs, _req_str(gd, "jac", g_ctx, non_empty=True)),  # type: ignore[arg-type]
                tree_offsets=_get_arr(arrs, _req_str(gd, "tree_offsets", g_ctx, non_empty=True)),  # type: ignore[arg-type]
            )
        obj = PureCausalForestPredictor(
            cf_pos=_dec_grf(_req_dict(d, "cf_pos", ctx), f"{ctx}.cf_pos"),
            cf_neg=_dec_grf(_req_dict(d, "cf_neg", ctx), f"{ctx}.cf_neg"),
            y_scale=_req_float(d, "y_scale", ctx, strictly_pos=True) if "y_scale" in d else 1.0,
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "resmlp":
        w_d = _req_dict(d, "weights", ctx)
        sw_d = d.get("sym_weights")
        if sw_d is not None and not isinstance(sw_d, dict):
            raise ValueError(f"{ctx}.sym_weights must be a JSON object or null")
        obj = PureResMLPPredictor(
            weights={str(wk): _get_arr(arrs, ak) for wk, ak in w_d.items()},  # type: ignore[misc]
            is_binary=_req_bool(d, "is_binary", ctx),
            y_loc=_req_float(d, "y_loc", ctx),
            y_scale=_req_float(d, "y_scale", ctx, strictly_pos=True),
            clip_eps=_req_float(d, "clip_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
            sym_weights=(
                {str(wk): _get_arr(arrs, ak) for wk, ak in sw_d.items()}  # type: ignore[misc]
                if sw_d is not None
                else None
            ),
            sym_mode=_req_str(d, "sym_mode", ctx, non_empty=True),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "pair_spline_v2":
        obj = PairSplinePredictorV2(
            scan_idx=_get_arr(arrs, _req_str(d, "scan_idx", ctx, non_empty=True)),  # type: ignore[arg-type]
            lin_idx=_get_arr(arrs, _req_str(d, "lin_idx", ctx, non_empty=True)),  # type: ignore[arg-type]
            sp_specs=[
                (
                    _as_int(_req_list_len(it, 5, f"{ctx}.sp_specs[{si}]")[0], f"{ctx}.sp_specs[{si}][0]", min_val=0),
                    _as_int(it[1], f"{ctx}.sp_specs[{si}][1]", min_val=0),
                    _as_float(it[2], f"{ctx}.sp_specs[{si}][2]"),
                    _as_float(it[3], f"{ctx}.sp_specs[{si}][3]"),
                    _as_float(it[4], f"{ctx}.sp_specs[{si}][4]"),
                )
                for si, it in enumerate(_req_list(d, "sp_specs", ctx))
            ],
            pair_specs=[
                (
                    _as_int(_req_list_len(it, 4, f"{ctx}.pair_specs[{si}]")[0], f"{ctx}.pair_specs[{si}][0]", min_val=0),
                    _as_int(it[1], f"{ctx}.pair_specs[{si}][1]", min_val=0),
                    _as_float(it[2], f"{ctx}.pair_specs[{si}][2]"),
                    _as_float(it[3], f"{ctx}.pair_specs[{si}][3]"),
                )
                for si, it in enumerate(_req_list(d, "pair_specs", ctx))
            ],
            tri_mode=_req_str(d, "tri_mode", ctx, non_empty=True),
            tri_s3_idx=_get_arr(arrs, _opt_str(d, "tri_s3_idx", ctx, non_empty=True)),
            tri_m3=_get_arr(arrs, _opt_str(d, "tri_m3", ctx, non_empty=True)),
            tri_sd3=_get_arr(arrs, _opt_str(d, "tri_sd3", ctx, non_empty=True)),
            tri_dedup=_get_arr(arrs, _opt_str(d, "tri_dedup", ctx, non_empty=True)),
            tri_flips=_get_arr(arrs, _opt_str(d, "tri_flips", ctx, non_empty=True)),
            tri_specs=[
                (
                    _as_int(_req_list_len(it, 5, f"{ctx}.tri_specs[{si}]")[0], f"{ctx}.tri_specs[{si}][0]", min_val=0),
                    _as_int(it[1], f"{ctx}.tri_specs[{si}][1]", min_val=0),
                    _as_int(it[2], f"{ctx}.tri_specs[{si}][2]", min_val=0),
                    _as_float(it[3], f"{ctx}.tri_specs[{si}][3]"),
                    _as_float(it[4], f"{ctx}.tri_specs[{si}][4]"),
                )
                for si, it in enumerate(_req_list(d, "tri_specs", ctx))
            ],
            spline1d_specs=[
                Spline1DRBFSpec(
                    col_in_scan=_req_int(sp1, "col_in_scan", f"{ctx}.spline1d_specs", min_val=0),
                    qs=_get_arr(arrs, _req_str(sp1, "qs", f"{ctx}.spline1d_specs", non_empty=True)),  # type: ignore[arg-type]
                    hs=_get_arr(arrs, _req_str(sp1, "hs", f"{ctx}.spline1d_specs", non_empty=True)),  # type: ignore[arg-type]
                    mu=_get_arr(arrs, _req_str(sp1, "mu", f"{ctx}.spline1d_specs", non_empty=True)),  # type: ignore[arg-type]
                    sd=_get_arr(arrs, _req_str(sp1, "sd", f"{ctx}.spline1d_specs", non_empty=True)),  # type: ignore[arg-type]
                )
                for sp1 in _req_list(d, "spline1d_specs", ctx)
            ],
            head=_dec_predictor(d["head"], arrs, lgbs, ctx=f"{ctx}.head"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "kernel_block":
        obj = KernelBlockPredictor(
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            mu_x=_get_arr(arrs, _opt_str(d, "mu_x", ctx, non_empty=True)),
            scale_x=_get_arr(arrs, _opt_str(d, "scale_x", ctx, non_empty=True)),
            maps=[
                (
                    _req_str(md, "name", f"{ctx}.maps", non_empty=True),
                    NystromKernelMapSpec(
                        kind=_req_str(md, "kind", f"{ctx}.maps", non_empty=True),
                        gamma=_req_float(md, "gamma", f"{ctx}.maps"),
                        sqrt_w=_get_arr(arrs, _opt_str(md, "sqrt_w", f"{ctx}.maps", non_empty=True)),
                        landmarks=_get_arr(arrs, _req_str(md, "landmarks", f"{ctx}.maps", non_empty=True)),  # type: ignore[arg-type]
                        proj=_get_arr(arrs, _req_str(md, "proj", f"{ctx}.maps", non_empty=True)),  # type: ignore[arg-type]
                        rms=_req_float(md, "rms", f"{ctx}.maps"),
                    ),
                )
                for md in _req_list(d, "maps", ctx)
            ],
            head=_dec_predictor(d["head"], arrs, lgbs, ctx=f"{ctx}.head"),
            include_lin_block=_req_bool(d, "include_lin_block", ctx),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "additive_1d_rkhs":
        obj = Additive1DRKHSPredictor(
            sel_cols=_get_arr(arrs, _req_str(d, "sel_cols", ctx, non_empty=True)),  # type: ignore[arg-type]
            mu_j=_get_arr(arrs, _req_str(d, "mu_j", ctx, non_empty=True)),  # type: ignore[arg-type]
            sd_j=_get_arr(arrs, _req_str(d, "sd_j", ctx, non_empty=True)),  # type: ignore[arg-type]
            blocks=[
                (
                    _req_str(bd, "name", f"{ctx}.blocks", non_empty=True),
                    _req_float(bd, "blk_rms", f"{ctx}.blocks"),
                    [
                        Additive1DGridSpec(
                            col_loc=_req_int(g, "col_loc", f"{ctx}.blocks.grids", min_val=0),
                            bw=_req_float(g, "bw", f"{ctx}.blocks.grids", strictly_pos=True),
                            grid=_get_arr(arrs, _req_str(g, "grid", f"{ctx}.blocks.grids", non_empty=True)),  # type: ignore[arg-type]
                            W_g=_get_arr(arrs, _req_str(g, "W_g", f"{ctx}.blocks.grids", non_empty=True)),  # type: ignore[arg-type]
                            mu_p=_get_arr(arrs, _req_str(g, "mu_p", f"{ctx}.blocks.grids", non_empty=True)),  # type: ignore[arg-type]
                            rms=_req_float(g, "rms", f"{ctx}.blocks.grids"),
                        )
                        for g in _req_list(bd, "grids", f"{ctx}.blocks")
                    ],
                )
                for bd in _req_list(d, "blocks", ctx)
            ],
            head=_dec_predictor(d["head"], arrs, lgbs, ctx=f"{ctx}.head"),
            anti_sym_head=_dec_predictor(d.get("anti_sym_head"), arrs, lgbs, ctx=f"{ctx}.anti_sym_head"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "mr_huber":
        obj = MeanRecenterHuberPredictor(
            base_block=_dec_predictor(d.get("base_block"), arrs, lgbs, ctx=f"{ctx}.base_block"),
            base_lgb=_dec_predictor(d.get("base_lgb"), arrs, lgbs, ctx=f"{ctx}.base_lgb"),
            d0=_req_float(d, "d0", ctx),
            med_r=_req_float(d, "med_r", ctx),
            d_aux=_req_int(d, "d_aux", ctx, min_val=0),
            b0_s=_req_float(d, "b0_s", ctx),
            w_s=_get_arr(arrs, _opt_str(d, "w_s", ctx, non_empty=True)),
            b0_d=_req_float(d, "b0_d", ctx),
            w_d=_get_arr(arrs, _opt_str(d, "w_d", ctx, non_empty=True)),
            huber_coef=_get_arr(arrs, _opt_str(d, "huber_coef", ctx, non_empty=True)),
            huber_intercept=_req_float(d, "huber_intercept", ctx) if "huber_intercept" in d else 0.0,
            use_huber_linear=_req_bool(d, "use_huber_linear", ctx) if "use_huber_linear" in d else False,
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
        )
    elif k == "huber_r":
        obj = HuberRLearnerPredictor(
            jb=_dec_predictor(d["jb"], arrs, lgbs, ctx=f"{ctx}.jb"),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            psi_r=_req_float(d, "psi_r", ctx),
            coef=_get_arr(arrs, _req_str(d, "coef", ctx, non_empty=True)),  # type: ignore[arg-type]
        )
    elif k == "x_learner":
        obj = XLearnerPredictor(
            x0=_dec_predictor(d["x0"], arrs, lgbs, ctx=f"{ctx}.x0"),
            x1=_dec_predictor(d["x1"], arrs, lgbs, ctx=f"{ctx}.x1"),
        )
    elif k == "dina_logit":
        obj = DinaLogitPredictor(
            mode=_req_str(d, "mode", ctx, non_empty=True),
            jb=_dec_predictor(d.get("jb"), arrs, lgbs, ctx=f"{ctx}.jb"),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
            w=_get_arr(arrs, _opt_str(d, "w", ctx, non_empty=True)),
            b0=_req_float(d, "b0", ctx),
            w_neg=_get_arr(arrs, _opt_str(d, "w_neg", ctx, non_empty=True)),
            b0_neg=_req_float(d, "b0_neg", ctx),
            top_ds=_get_arr(arrs, _opt_str(d, "top_ds", ctx, non_empty=True)),
            mu_ds=_get_arr(arrs, _opt_str(d, "mu_ds", ctx, non_empty=True)),
            sd_ds=_get_arr(arrs, _opt_str(d, "sd_ds", ctx, non_empty=True)),
            ecdf_specs=[
                (
                    _req_int(es, "j_loc", f"{ctx}.ecdf_specs", min_val=0),
                    _get_arr(arrs, _req_str(es, "u_vals", f"{ctx}.ecdf_specs", non_empty=True)),  # type: ignore[misc]
                    _get_arr(arrs, _req_str(es, "cdf_v", f"{ctx}.ecdf_specs", non_empty=True)),  # type: ignore[misc]
                    [
                        (
                            _as_int(_req_list_len(ns_i, 3, f"{ctx}.ecdf_specs.norm_specs[{ni}]")[0], f"{ctx}.ecdf_specs.norm_specs[{ni}][0]", min_val=0),
                            _as_float(ns_i[1], f"{ctx}.ecdf_specs.norm_specs[{ni}][1]"),
                            _as_float(ns_i[2], f"{ctx}.ecdf_specs.norm_specs[{ni}][2]"),
                        )
                        for ni, ns_i in enumerate(_req_list(es, "norm_specs", f"{ctx}.ecdf_specs"))
                    ],
                )
                for es in _req_list(d, "ecdf_specs", ctx)
            ],
            pair_specs=[
                (
                    _as_int(_req_list_len(ps_i, 4, f"{ctx}.pair_specs[{pi}]")[0], f"{ctx}.pair_specs[{pi}][0]", min_val=0),
                    _as_int(ps_i[1], f"{ctx}.pair_specs[{pi}][1]", min_val=0),
                    _as_float(ps_i[2], f"{ctx}.pair_specs[{pi}][2]"),
                    _as_float(ps_i[3], f"{ctx}.pair_specs[{pi}][3]"),
                )
                for pi, ps_i in enumerate(_req_list(d, "pair_specs", ctx))
            ],
            th0=_req_float(d, "th0", ctx),
            n_steps=_req_int(d, "n_steps", ctx, min_val=0),
            eta=_req_float(d, "eta", ctx),
            gbdt_steps=[
                _dec_predictor(st, arrs, lgbs, ctx=f"{ctx}.gbdt_steps[{si}]")
                for si, st in enumerate(_req_list(d, "gbdt_steps", ctx))
            ],
        )
    elif k == "pooled_s_block":
        obj = PooledSBlockPredictor(
            int_cols=_get_arr(arrs, _req_str(d, "int_cols", ctx, non_empty=True)),  # type: ignore[arg-type]
            mu_i=_get_arr(arrs, _req_str(d, "mu_i", ctx, non_empty=True)),  # type: ignore[arg-type]
            sd_i=_get_arr(arrs, _req_str(d, "sd_i", ctx, non_empty=True)),  # type: ignore[arg-type]
            head=_dec_predictor(d["head"], arrs, lgbs, ctx=f"{ctx}.head"),
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
        )
    elif k == "pooled_s_wrapper":
        obj = PooledSWrapperPredictor(
            pos_model=_dec_predictor(d["pos_model"], arrs, lgbs, ctx=f"{ctx}.pos_model"),
            neg_model=_dec_predictor(d["neg_model"], arrs, lgbs, ctx=f"{ctx}.neg_model"),
            adapter=_dec_adapter(d.get("adapter"), arrs, ctx=f"{ctx}.adapter"),
            col_idx=_get_arr(arrs, _opt_str(d, "col_idx", ctx, non_empty=True)),
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
            append_xmodal_parents=_req_bool(d, "append_xmodal_parents", ctx),
        )
    elif k == "pooled_s_mkl":
        obj = PooledSMKLPredictor(
            mkl_spec=_dec_mkl(d["mkl_spec"], arrs),  # type: ignore[arg-type]
            int_cols=_get_arr(arrs, _req_str(d, "int_cols", ctx, non_empty=True)),  # type: ignore[arg-type]
            mu_i=_get_arr(arrs, _req_str(d, "mu_i", ctx, non_empty=True)),  # type: ignore[arg-type]
            sd_i=_get_arr(arrs, _req_str(d, "sd_i", ctx, non_empty=True)),  # type: ignore[arg-type]
            signed_axes=[
                (
                    _as_str(_req_list_len(sa, 2, f"{ctx}.signed_axes[{si}]")[0], f"{ctx}.signed_axes[{si}][0]"),
                    _as_int(sa[1], f"{ctx}.signed_axes[{si}][1]", min_val=0),
                )
                for si, sa in enumerate(_req_list(d, "signed_axes", ctx))
            ],
            head=_dec_predictor(d["head"], arrs, lgbs, ctx=f"{ctx}.head"),
        )
    elif k == "rmst_binned":
        obj = BinnedRMSTArmPredictor(
            jb_t=_dec_predictor(d["jb_t"], arrs, lgbs, ctx=f"{ctx}.jb_t"),
            jb_ev=_dec_predictor(d["jb_ev"], arrs, lgbs, ctx=f"{ctx}.jb_ev"),
            adapter=_dec_adapter(d["adapter"], arrs, ctx=f"{ctx}.adapter"),  # type: ignore[arg-type]
            bin_locs=_get_arr(arrs, _req_str(d, "bin_locs", ctx, non_empty=True)),  # type: ignore[arg-type]
            ev_mode=_req_str(d, "ev_mode", ctx, non_empty=True),
            km=_get_arr(arrs, _req_str(d, "km", ctx, non_empty=True)),  # type: ignore[arg-type]
            b0=_req_float(d, "b0", ctx) if "b0" in d else 0.0,
            w=_get_arr(arrs, _opt_str(d, "w", ctx, non_empty=True)),
            lgb_model_str=_get_lgb(lgbs, d.get("lgb_model_key")),
            ws=_get_arr(arrs, _opt_str(d, "ws", ctx, non_empty=True)),
        )
    elif k == "rmst_exact":
        def _dec_bc(bd: Mapping[str, Any] | None, b_ctx: str) -> BreslowCoefSpec | None:
            if bd is None:
                return None
            if not isinstance(bd, dict):
                raise ValueError(f"{b_ctx} must be a JSON object")
            return BreslowCoefSpec(
                is_clipped=_req_bool(bd, "is_clipped", b_ctx),
                coef=_get_arr(arrs, _req_str(bd, "coef", b_ctx, non_empty=True)),  # type: ignore[arg-type]
                center=_get_arr(arrs, _opt_str(bd, "center", b_ctx, non_empty=True)),
                scale=_get_arr(arrs, _opt_str(bd, "scale", b_ctx, non_empty=True)),
            )

        def _dec_ci(cd: Mapping[str, Any] | None, c_ctx: str) -> CoxInterSpec | None:
            if cd is None:
                return None
            if not isinstance(cd, dict):
                raise ValueError(f"{c_ctx} must be a JSON object")
            return CoxInterSpec(
                cols=_get_arr(arrs, _req_str(cd, "cols", c_ctx, non_empty=True)),  # type: ignore[arg-type]
                flips=_get_arr(arrs, _req_str(cd, "flips", c_ctx, non_empty=True)),  # type: ignore[arg-type]
                mu=_get_arr(arrs, _req_str(cd, "mu", c_ctx, non_empty=True)),  # type: ignore[arg-type]
                sd=_get_arr(arrs, _req_str(cd, "sd", c_ctx, non_empty=True)),  # type: ignore[arg-type]
            )

        def _dec_lgbh(ld: Mapping[str, Any] | None, l_ctx: str) -> ExactLGBHazardSpec | None:
            if ld is None:
                return None
            if not isinstance(ld, dict):
                raise ValueError(f"{l_ctx} must be a JSON object")
            return ExactLGBHazardSpec(
                edges=_get_arr(arrs, _req_str(ld, "edges", l_ctx, non_empty=True)),  # type: ignore[arg-type]
                is_poisson=_req_bool(ld, "is_poisson", l_ctx),
                base_rate=_req_float(ld, "base_rate", l_ctx),
                bin_rates=_get_arr(arrs, _opt_str(ld, "bin_rates", l_ctx, non_empty=True)),
                model_str=_get_lgb(lgbs, ld.get("model_key")),
            )

        def _dec_pev(pd: Mapping[str, Any] | None, p_ctx: str) -> PooledRMSTEvSpec | None:
            if pd is None:
                return None
            if not isinstance(pd, dict):
                raise ValueError(f"{p_ctx} must be a JSON object")
            return PooledRMSTEvSpec(
                jb_t=_dec_predictor(pd["jb_t"], arrs, lgbs, ctx=f"{p_ctx}.jb_t"),
                jb_ev=_dec_predictor(pd["jb_ev"], arrs, lgbs, ctx=f"{p_ctx}.jb_ev"),
                adapter=_dec_adapter(pd["adapter"], arrs, ctx=f"{p_ctx}.adapter"),  # type: ignore[arg-type]
                xmodal_spec=_dec_xmodal(pd.get("xmodal_spec"), arrs),
                z_keep_cols=_get_arr(arrs, _opt_str(pd, "z_keep_cols", p_ctx, non_empty=True)),
                int_cols=_get_arr(arrs, _req_str(pd, "int_cols", p_ctx, non_empty=True)),  # type: ignore[arg-type]
                int_mu=_get_arr(arrs, _req_str(pd, "int_mu", p_ctx, non_empty=True)),  # type: ignore[arg-type]
                int_sd=_get_arr(arrs, _req_str(pd, "int_sd", p_ctx, non_empty=True)),  # type: ignore[arg-type]
                ce_grid=_get_arr(arrs, _req_str(pd, "ce_grid", p_ctx, non_empty=True)),  # type: ignore[arg-type]
                pooled_sign=_req_float(pd, "pooled_sign", p_ctx),
                cox_pos_l0=_get_arr(arrs, _opt_str(pd, "cox_pos_l0", p_ctx, non_empty=True)),
                cox_pos_c=_dec_bc(pd.get("cox_pos_c"), f"{p_ctx}.cox_pos_c"),
                cox_neg_l0=_get_arr(arrs, _opt_str(pd, "cox_neg_l0", p_ctx, non_empty=True)),
                cox_neg_c=_dec_bc(pd.get("cox_neg_c"), f"{p_ctx}.cox_neg_c"),
                lgb_pos=_dec_lgbh(pd.get("lgb_pos"), f"{p_ctx}.lgb_pos"),
                lgb_neg=_dec_lgbh(pd.get("lgb_neg"), f"{p_ctx}.lgb_neg"),
                gam_t=_dec_predictor(pd.get("gam_t"), arrs, lgbs, ctx=f"{p_ctx}.gam_t"),
                gam_ev=_dec_predictor(pd.get("gam_ev"), arrs, lgbs, ctx=f"{p_ctx}.gam_ev"),
            )

        obj = ExactRMSTArmPredictor(
            jb_t=_dec_predictor(d["jb_t"], arrs, lgbs, ctx=f"{ctx}.jb_t"),
            jb_ev=_dec_predictor(d["jb_ev"], arrs, lgbs, ctx=f"{ctx}.jb_ev"),
            adapter=_dec_adapter(d["adapter"], arrs, ctx=f"{ctx}.adapter"),  # type: ignore[arg-type]
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
            ev_grid=_get_arr(arrs, _req_str(d, "ev_grid", ctx, non_empty=True)),  # type: ignore[arg-type]
            v34_exact_rmst=_req_bool(d, "v34_exact_rmst", ctx),
            mix_survival=_req_bool(d, "mix_survival", ctx),
            ev_mode=_req_str(d, "ev_mode", ctx, non_empty=True),
            ws=_get_arr(arrs, _req_str(d, "ws", ctx, non_empty=True)),  # type: ignore[arg-type]
            km=_get_arr(arrs, _req_str(d, "km", ctx, non_empty=True)),  # type: ignore[arg-type]
            ph_cols=_get_arr(arrs, _opt_str(d, "ph_cols", ctx, non_empty=True)),
            l0_ph=_get_arr(arrs, _opt_str(d, "l0_ph", ctx, non_empty=True)),
            c_ph=_dec_bc(d.get("c_ph"), f"{ctx}.c_ph"),
            l0_nph=_get_arr(arrs, _opt_str(d, "l0_nph", ctx, non_empty=True)),
            c_nph=_dec_bc(d.get("c_nph"), f"{ctx}.c_nph"),
            inter_spec=_dec_ci(d.get("inter_spec"), f"{ctx}.inter_spec"),
            l0_inter=_get_arr(arrs, _opt_str(d, "l0_inter", ctx, non_empty=True)),
            c_inter=_dec_bc(d.get("c_inter"), f"{ctx}.c_inter"),
            lgb_spec=_dec_lgbh(d.get("lgb_spec"), f"{ctx}.lgb_spec"),
            pooled_ev=_dec_pev(d.get("pooled_ev"), f"{ctx}.pooled_ev"),
            gam_t=_dec_predictor(d.get("gam_t"), arrs, lgbs, ctx=f"{ctx}.gam_t"),
            gam_ev=_dec_predictor(d.get("gam_ev"), arrs, lgbs, ctx=f"{ctx}.gam_ev"),
            lowdof_cols=_get_arr(arrs, _opt_str(d, "lowdof_cols", ctx, non_empty=True)),
            l0_lowdof=_get_arr(arrs, _opt_str(d, "l0_lowdof", ctx, non_empty=True)),
            c_lowdof=_dec_bc(d.get("c_lowdof"), f"{ctx}.c_lowdof"),
            l0_nph_lowdof=_get_arr(arrs, _opt_str(d, "l0_nph_lowdof", ctx, non_empty=True)),
            c_nph_lowdof=_dec_bc(d.get("c_nph_lowdof"), f"{ctx}.c_nph_lowdof"),
            ipcw_gam=_dec_predictor(d.get("ipcw_gam"), arrs, lgbs, ctx=f"{ctx}.ipcw_gam"),
            ipcw_gam_w=_req_float(d, "ipcw_gam_w", ctx) if "ipcw_gam_w" in d else 0.0,
        )
    else:
        raise ValueError(f"Unsupported predictor kind in archive: {k!r}")

    if "_input_bundle" in d:
        obj._input_bundle = _req_str(d, "_input_bundle", ctx, non_empty=True)
    if "_input_mat" in d:
        obj._input_mat = _req_str(d, "_input_mat", ctx, non_empty=True)
    return obj


def _enc_stack(st: CandidateStackSpec | None, aw: _ArrayStoreWriter, lw: _LGBStoreWriter) -> dict[str, Any] | None:
    if st is None:
        return None
    return {
        "names": list(st.names),
        "weights": aw.put(st.weights),
        "models": {nm: _enc_predictor(m, aw, lw) for nm, m in st.models.items()},
        "cadence_weights": aw.put(st.cadence_weights),
        "sent_set_spec": (
            {"axes": [_enc_sent_axis(ax, aw) for ax in st.sent_set_spec.axes]}
            if st.sent_set_spec is not None
            else None
        ),
        "xmodal_spec": _enc_xmodal(st.xmodal_spec, aw),
        "mkl_spec": _enc_mkl(st.mkl_spec, aw),
        "hd_cols": aw.put(st.hd_cols),
        "hd_wide": aw.put(st.hd_wide),
        "adapter": _enc_adapter(st.adapter, aw),
        "adapter_wide": _enc_adapter(st.adapter_wide, aw),
        "cate_centers": {str(k): float(v) for k, v in st.cate_centers.items()},
        "loc_m": float(st.loc_m),
        "sc_m": float(st.sc_m),
        "calibrator": _enc_calibrator(st.calibrator, aw),
        "clip_lo": _opt_float_enc(st.clip_lo),
        "clip_hi": _opt_float_enc(st.clip_hi),
        "clip_cand_lo": _opt_float_enc(st.clip_cand_lo),
        "clip_cand_hi": _opt_float_enc(st.clip_cand_hi),
        "flip_prob_output": bool(st.flip_prob_output),
        "use_logit_pool": bool(st.use_logit_pool),
    }


def _dec_stack(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    lgbs: Mapping[str, str],
    *,
    ctx: str = "stack",
    allowed_external_names: frozenset[str] = frozenset(),
    allow_flip_prob: bool = False,
    allow_logit_pool: bool = True,
    expected_clip_lo: float | None = None,
    expected_clip_hi: float | None = None,
) -> CandidateStackSpec | None:
    if d is None:
        return None
    _check_exact_keys(d, _ALLOWED_STACK_KEYS, ctx)
    names_raw = _req_list(d, "names", ctx)
    if len(names_raw) < 1:
        raise ValueError(f"{ctx}.names must be a non-empty list of candidate names")
    names: list[str] = []
    seen_names: set[str] = set()
    for idx_n, s in enumerate(names_raw):
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"{ctx}.names[{idx_n}] must be a non-empty string, got {s!r}")
        if s in seen_names:
            raise ValueError(f"{ctx}.names contains duplicate candidate name {s!r}")
        seen_names.add(s)
        names.append(s)

    w_key = _req_str(d, "weights", ctx, non_empty=True)
    weights = _get_arr(arrs, w_key)
    assert weights is not None
    if weights.ndim != 1 or weights.dtype == np.bool_ or not np.issubdtype(weights.dtype, np.number):
        raise ValueError(f"{ctx}.weights must be a 1D numeric array, got shape={weights.shape}, dtype={weights.dtype}")
    if int(weights.shape[0]) != len(names):
        raise ValueError(
            f"{ctx}.weights length ({int(weights.shape[0])}) != len({ctx}.names) ({len(names)})"
        )
    w_f = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(w_f)):
        raise ValueError(f"{ctx}.weights contains non-finite values")
    if np.any(w_f < -1e-12):
        raise ValueError(f"{ctx}.weights contains negative value ({float(np.min(w_f))})")
    w_sum = float(np.sum(w_f))
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"{ctx}.weights must be simplex-normalized (sum == 1.0), got sum={w_sum}")

    models_raw = _req_dict(d, "models", ctx)
    models: dict[str, Any] = {}
    for nm, md in models_raw.items():
        if not isinstance(nm, str) or nm not in seen_names:
            raise ValueError(f"{ctx}.models contains unknown candidate key {nm!r} not in {ctx}.names")
        if not isinstance(md, dict):
            raise ValueError(f"{ctx}.models[{nm!r}] must be a JSON object")
        models[nm] = _dec_predictor(md, arrs, lgbs, ctx=f"{ctx}.models[{nm!r}]")
    for nm, w_j in zip(names, w_f, strict=True):
        if abs(float(w_j)) > 0.0 and (nm not in models) and (nm not in allowed_external_names):
            raise ValueError(
                f"{ctx} positive-weight candidate {nm!r} (w={float(w_j):.6g}) missing from models and allowed external inputs"
            )

    cw = _get_arr(arrs, _opt_str(d, "cadence_weights", ctx, non_empty=True))
    if cw is not None:
        if cw.ndim != 1 or cw.dtype == np.bool_ or not np.issubdtype(cw.dtype, np.number):
            raise ValueError(f"{ctx}.cadence_weights must be a 1D numeric array")
        cw_f = np.asarray(cw, dtype=np.float64)
        if (not np.all(np.isfinite(cw_f))) or np.any(cw_f < 0.0):
            raise ValueError(f"{ctx}.cadence_weights must contain finite non-negative numbers")

    ss_d = d["sent_set_spec"]
    if ss_d is not None:
        _check_exact_keys(ss_d, frozenset({"axes"}), f"{ctx}.sent_set_spec")
        ss_axes_raw = _req_list(ss_d, "axes", f"{ctx}.sent_set_spec")
        sent_set_spec = FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in ss_axes_raw])
    else:
        sent_set_spec = None

    hd_cols = _get_arr(arrs, _opt_str(d, "hd_cols", ctx, non_empty=True))
    if hd_cols is not None:
        if hd_cols.ndim != 1 or hd_cols.dtype == np.bool_ or not np.issubdtype(hd_cols.dtype, np.integer):
            raise ValueError(f"{ctx}.hd_cols must be a 1D integer array")
        if hd_cols.size > 0 and int(np.min(hd_cols)) < 0:
            raise ValueError(f"{ctx}.hd_cols must contain non-negative indices")
    hd_wide = _get_arr(arrs, _opt_str(d, "hd_wide", ctx, non_empty=True))
    if hd_wide is not None:
        if hd_wide.ndim != 1 or hd_wide.dtype == np.bool_ or not np.issubdtype(hd_wide.dtype, np.integer):
            raise ValueError(f"{ctx}.hd_wide must be a 1D integer array")
        if hd_wide.size > 0 and int(np.min(hd_wide)) < 0:
            raise ValueError(f"{ctx}.hd_wide must contain non-negative indices")

    cc_raw = _req_dict(d, "cate_centers", ctx)
    cate_centers: dict[str, float] = {}
    for ck, cv in cc_raw.items():
        if not isinstance(ck, str) or ck not in seen_names:
            raise ValueError(f"{ctx}.cate_centers key {ck!r} is not in {ctx}.names")
        if isinstance(cv, bool) or not isinstance(cv, (int, float)) or not math.isfinite(float(cv)):
            raise ValueError(f"{ctx}.cate_centers[{ck!r}] must be a finite number, got {cv!r}")
        cate_centers[ck] = float(cv)

    loc_m = _req_float(d, "loc_m", ctx)
    sc_m = _req_float(d, "sc_m", ctx, strictly_pos=True)
    clip_lo = _opt_float(d, "clip_lo", ctx)
    clip_hi = _opt_float(d, "clip_hi", ctx)
    if clip_lo is not None and clip_hi is not None and clip_lo > clip_hi:
        raise ValueError(f"{ctx}.clip_lo ({clip_lo}) > {ctx}.clip_hi ({clip_hi})")
    if expected_clip_lo is not None:
        if clip_lo is None or abs(clip_lo - expected_clip_lo) > 1e-12:
            raise ValueError(f"{ctx}.clip_lo ({clip_lo!r}) inconsistent with expected {expected_clip_lo}")
    if expected_clip_hi is not None:
        if clip_hi is None or abs(clip_hi - expected_clip_hi) > 1e-12:
            raise ValueError(f"{ctx}.clip_hi ({clip_hi!r}) inconsistent with expected {expected_clip_hi}")
    clip_cand_lo = _opt_float(d, "clip_cand_lo", ctx)
    clip_cand_hi = _opt_float(d, "clip_cand_hi", ctx)
    if clip_cand_lo is not None and clip_cand_hi is not None and clip_cand_lo > clip_cand_hi:
        raise ValueError(f"{ctx}.clip_cand_lo ({clip_cand_lo}) > {ctx}.clip_cand_hi ({clip_cand_hi})")
    flip_prob_output = _req_bool(d, "flip_prob_output", ctx)
    if (not allow_flip_prob) and flip_prob_output:
        raise ValueError(f"{ctx}.flip_prob_output must be False for this stack stage")
    use_logit_pool = _req_bool(d, "use_logit_pool", ctx)
    if (not allow_logit_pool) and use_logit_pool:
        raise ValueError(f"{ctx}.use_logit_pool must be False for this stack stage")

    return CandidateStackSpec(
        names=names,
        weights=weights,
        models=models,
        cadence_weights=cw,
        sent_set_spec=sent_set_spec,
        xmodal_spec=_dec_xmodal(d["xmodal_spec"], arrs),
        mkl_spec=_dec_mkl(d["mkl_spec"], arrs),
        hd_cols=hd_cols,
        hd_wide=hd_wide,
        adapter=_dec_adapter(d["adapter"], arrs, ctx=f"{ctx}.adapter"),
        adapter_wide=_dec_adapter(d["adapter_wide"], arrs, ctx=f"{ctx}.adapter_wide"),
        cate_centers=cate_centers,
        loc_m=loc_m,
        sc_m=sc_m,
        calibrator=_dec_calibrator(d["calibrator"], arrs, ctx=f"{ctx}.calibrator"),
        clip_lo=clip_lo,
        clip_hi=clip_hi,
        clip_cand_lo=clip_cand_lo,
        clip_cand_hi=clip_cand_hi,
        flip_prob_output=flip_prob_output,
        use_logit_pool=use_logit_pool,
    )


def _enc_fold_scaler(sc: FoldScalerSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if sc is None:
        return None
    return {
        "n_in": int(sc.n_in),
        "clip_value": float(sc.clip_value),
        "medians": aw.put(sc.medians),
        "loc1": aw.put(sc.loc1),
        "scale1": aw.put(sc.scale1),
        "loc2": aw.put(sc.loc2),
        "scale2": aw.put(sc.scale2),
        "keep_mask": aw.put(sc.keep_mask),
    }


def _dec_fold_scaler(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    *,
    ctx: str = "fold_scaler",
) -> FoldScalerSpec | None:
    if d is None:
        return None
    _check_exact_keys(d, _ALLOWED_FOLD_SCALER_KEYS, ctx)
    return FoldScalerSpec(
        n_in=_req_int(d, "n_in", ctx, min_val=0),
        clip_value=_req_float(d, "clip_value", ctx, strictly_pos=True),
        medians=_get_arr(arrs, _req_str(d, "medians", ctx, non_empty=True)),  # type: ignore[arg-type]
        loc1=_get_arr(arrs, _req_str(d, "loc1", ctx, non_empty=True)),  # type: ignore[arg-type]
        scale1=_get_arr(arrs, _req_str(d, "scale1", ctx, non_empty=True)),  # type: ignore[arg-type]
        loc2=_get_arr(arrs, _req_str(d, "loc2", ctx, non_empty=True)),  # type: ignore[arg-type]
        scale2=_get_arr(arrs, _req_str(d, "scale2", ctx, non_empty=True)),  # type: ignore[arg-type]
        keep_mask=_get_arr(arrs, _req_str(d, "keep_mask", ctx, non_empty=True)),  # type: ignore[arg-type]
    )


def _enc_num_km(nk: FittedNumKMSpec | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if nk is None:
        return None
    return {
        "active": bool(nk.active),
        "center_mu": aw.put(nk.center_mu),
        "embs": aw.put(nk.embs),
        "unit_families": list(nk.unit_families),
        "slog_meds": aw.put(nk.slog_meds),
        "slog_iqrs": aw.put(nk.slog_iqrs),
        "is_tight": [bool(x) for x in nk.is_tight],
        "priors": aw.put(nk.priors),
        "eff_sim_threshold": float(nk.eff_sim_threshold),
        "use_vmf_bipartite": bool(nk.use_vmf_bipartite),
        "use_copy_forward_dedup": bool(nk.use_copy_forward_dedup),
        "use_wide_unit_scale": bool(nk.use_wide_unit_scale),
        "use_r10_tight_scale": bool(nk.use_r10_tight_scale),
        "cand_clusters": [int(c) for c in nk.cand_clusters],
        "kept_multi": [bool(m) for m in nk.kept_multi],
        "kept_bounds": [[float(lo), float(hi), bool(ul)] for lo, hi, ul in nk.kept_bounds],
        "kept_pos_log_bounds": [
            None if pb is None else [float(pb[0]), float(pb[1])]
            for pb in nk.kept_pos_log_bounds
        ],
        "val_scaler": _enc_fold_scaler(nk.val_scaler, aw),
        "cad_scaler": _enc_fold_scaler(nk.cad_scaler, aw),
        "r10_scale_aware": bool(nk.r10_scale_aware),
        **({"r11_hier_dual_stats": True} if bool(nk.r11_hier_dual_stats) else {}),
        "is_pos_scale": [bool(x) for x in nk.is_pos_scale],
        "is_const_sink": [bool(x) for x in nk.is_const_sink],
        "proto_embs": aw.put(nk.proto_embs),
        "proto_cluster_ids": aw.put(nk.proto_cluster_ids),
        "coarse_ecdf_specs": [[int(j), aw.put(u), aw.put(c)] for j, u, c in nk.coarse_ecdf_specs],
        "coarse_ec_scaler": _enc_fold_scaler(nk.coarse_ec_scaler, aw),
        "coarse_rbf_specs": [
            [int(j), aw.put(u), aw.put(c), [float(x) for x in ks], [float(x) for x in bws]]
            for j, u, c, ks, bws in nk.coarse_rbf_specs
        ],
        "coarse_rbf_scaler": _enc_fold_scaler(nk.coarse_rbf_scaler, aw),
        "fine_embs": aw.put(nk.fine_embs),
        "fine_unit_families": list(nk.fine_unit_families),
        "fine_slog_meds": aw.put(nk.fine_slog_meds),
        "fine_slog_iqrs": aw.put(nk.fine_slog_iqrs),
        "fine_is_tight": [bool(x) for x in nk.fine_is_tight],
        "fine_priors": aw.put(nk.fine_priors),
        "fine_cand": [int(c) for c in nk.fine_cand],
        "fine_bounds": [[float(lo), float(hi), bool(ul)] for lo, hi, ul in nk.fine_bounds],
        "fine_val_scaler": _enc_fold_scaler(nk.fine_val_scaler, aw),
        "fine_ecdf_specs": [[int(j), aw.put(u), aw.put(c)] for j, u, c in nk.fine_ecdf_specs],
        "fine_ec_scaler": _enc_fold_scaler(nk.fine_ec_scaler, aw),
        "keep_cols": [int(j) for j in nk.keep_cols],
        "val_names": list(nk.val_names),
        "cad_names": list(nk.cad_names),
        "include_cadence": bool(nk.include_cadence),
    }


_ALLOWED_NUM_KM_BASE_KEYS = frozenset(
    {
        "active",
        "center_mu",
        "embs",
        "unit_families",
        "slog_meds",
        "slog_iqrs",
        "is_tight",
        "priors",
        "eff_sim_threshold",
        "use_vmf_bipartite",
        "use_copy_forward_dedup",
        "use_wide_unit_scale",
        "use_r10_tight_scale",
        "cand_clusters",
        "kept_multi",
        "kept_bounds",
        "kept_pos_log_bounds",
        "val_scaler",
        "cad_scaler",
        "r10_scale_aware",
        "is_pos_scale",
        "is_const_sink",
        "proto_embs",
        "proto_cluster_ids",
        "coarse_ecdf_specs",
        "coarse_ec_scaler",
        "coarse_rbf_specs",
        "coarse_rbf_scaler",
        "fine_embs",
        "fine_unit_families",
        "fine_slog_meds",
        "fine_slog_iqrs",
        "fine_is_tight",
        "fine_priors",
        "fine_cand",
        "fine_bounds",
        "fine_val_scaler",
        "fine_ecdf_specs",
        "fine_ec_scaler",
        "keep_cols",
        "val_names",
        "cad_names",
        "include_cadence",
    }
)


def _dec_num_km(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    *,
    ctx: str = "num_km_spec",
    allow_r11_hier_dual_stats: bool = False,
) -> FittedNumKMSpec | None:
    if d is None:
        return None
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(d).__name__}")
    allowed_k = (
        (_ALLOWED_NUM_KM_BASE_KEYS | frozenset({"r11_hier_dual_stats"}))
        if allow_r11_hier_dual_stats
        else _ALLOWED_NUM_KM_BASE_KEYS
    )
    _check_exact_keys(d, allowed_k, ctx, required=_ALLOWED_NUM_KM_BASE_KEYS)
    r11_dual = False
    if "r11_hier_dual_stats" in d:
        r11_dual = _req_bool(d, "r11_hier_dual_stats", ctx)
        if not r11_dual:
            raise ValueError(f"{ctx}.r11_hier_dual_stats must be True when present (omitted when False)")
    def _dec_bounds3(raw_items: list[Any], b_ctx: str) -> list[tuple[float, float, bool]]:
        out_b: list[tuple[float, float, bool]] = []
        for bi, item in enumerate(raw_items):
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"{b_ctx}[{bi}] must be a 3-element list [lo, hi, use_log]")
            lo_v = _as_float(item[0], f"{b_ctx}[{bi}][0]")
            hi_v = _as_float(item[1], f"{b_ctx}[{bi}][1]")
            if lo_v > hi_v:
                raise ValueError(f"{b_ctx}[{bi}] has lo ({lo_v}) > hi ({hi_v})")
            ul_v = _as_bool(item[2], f"{b_ctx}[{bi}][2]")
            out_b.append((lo_v, hi_v, ul_v))
        return out_b

    def _dec_pos_log_bounds(raw_items: list[Any], b_ctx: str) -> list[tuple[float, float] | None]:
        out_p: list[tuple[float, float] | None] = []
        for bi, pb in enumerate(raw_items):
            if pb is None:
                out_p.append(None)
                continue
            if not isinstance(pb, list) or len(pb) != 2:
                raise ValueError(f"{b_ctx}[{bi}] must be null or a 2-element list [lo, hi]")
            lo_v = _as_float(pb[0], f"{b_ctx}[{bi}][0]")
            hi_v = _as_float(pb[1], f"{b_ctx}[{bi}][1]")
            if lo_v > hi_v:
                raise ValueError(f"{b_ctx}[{bi}] has lo ({lo_v}) > hi ({hi_v})")
            out_p.append((lo_v, hi_v))
        return out_p

    def _dec_ecdf_specs(raw_items: list[Any], e_ctx: str) -> list[tuple[int, np.ndarray, np.ndarray]]:
        out_e: list[tuple[int, np.ndarray, np.ndarray]] = []
        for ei, item in enumerate(raw_items):
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError(f"{e_ctx}[{ei}] must be a 3-element list [col, u_key, c_key]")
            j_v = _as_int(item[0], f"{e_ctx}[{ei}][0]", min_val=0)
            uk_v = _as_str(item[1], f"{e_ctx}[{ei}][1]", non_empty=True)
            ck_v = _as_str(item[2], f"{e_ctx}[{ei}][2]", non_empty=True)
            out_e.append((j_v, _get_arr(arrs, uk_v), _get_arr(arrs, ck_v)))  # type: ignore[arg-type]
        return out_e

    def _dec_rbf_specs(
        raw_items: list[Any], r_ctx: str
    ) -> list[tuple[int, np.ndarray, np.ndarray, list[float], list[float]]]:
        out_r: list[tuple[int, np.ndarray, np.ndarray, list[float], list[float]]] = []
        for ri, item in enumerate(raw_items):
            if not isinstance(item, list) or len(item) != 5:
                raise ValueError(f"{r_ctx}[{ri}] must be a 5-element list [col, u_key, c_key, knots, bws]")
            j_v = _as_int(item[0], f"{r_ctx}[{ri}][0]", min_val=0)
            uk_v = _as_str(item[1], f"{r_ctx}[{ri}][1]", non_empty=True)
            ck_v = _as_str(item[2], f"{r_ctx}[{ri}][2]", non_empty=True)
            if not isinstance(item[3], list) or not isinstance(item[4], list):
                raise ValueError(f"{r_ctx}[{ri}] knots and bandwidths must be lists")
            ks_v = [_as_float(x, f"{r_ctx}[{ri}].knots[{ki}]") for ki, x in enumerate(item[3])]
            bws_v = [_as_float(x, f"{r_ctx}[{ri}].bws[{bi}]", min_val=0.0) for bi, x in enumerate(item[4])]
            out_r.append((j_v, _get_arr(arrs, uk_v), _get_arr(arrs, ck_v), ks_v, bws_v))  # type: ignore[arg-type]
        return out_r

    return FittedNumKMSpec(
        active=_req_bool(d, "active", ctx),
        center_mu=_get_arr(arrs, _opt_str(d, "center_mu", ctx, non_empty=True)),
        embs=_get_arr(arrs, _req_str(d, "embs", ctx, non_empty=True)),  # type: ignore[arg-type]
        unit_families=[_as_str(s, f"{ctx}.unit_families[{i}]") for i, s in enumerate(_req_list(d, "unit_families", ctx))],
        slog_meds=_get_arr(arrs, _req_str(d, "slog_meds", ctx, non_empty=True)),  # type: ignore[arg-type]
        slog_iqrs=_get_arr(arrs, _req_str(d, "slog_iqrs", ctx, non_empty=True)),  # type: ignore[arg-type]
        is_tight=[_as_bool(x, f"{ctx}.is_tight[{i}]") for i, x in enumerate(_req_list(d, "is_tight", ctx))],
        priors=_get_arr(arrs, _opt_str(d, "priors", ctx, non_empty=True)),
        eff_sim_threshold=_req_float(d, "eff_sim_threshold", ctx, min_val=-1.0, max_val=1.0),
        use_vmf_bipartite=_req_bool(d, "use_vmf_bipartite", ctx),
        use_copy_forward_dedup=_req_bool(d, "use_copy_forward_dedup", ctx),
        use_wide_unit_scale=_req_bool(d, "use_wide_unit_scale", ctx),
        use_r10_tight_scale=_req_bool(d, "use_r10_tight_scale", ctx),
        cand_clusters=[_as_int(c, f"{ctx}.cand_clusters[{i}]", min_val=0) for i, c in enumerate(_req_list(d, "cand_clusters", ctx))],
        kept_multi=[_as_bool(m, f"{ctx}.kept_multi[{i}]") for i, m in enumerate(_req_list(d, "kept_multi", ctx))],
        kept_bounds=_dec_bounds3(_req_list(d, "kept_bounds", ctx), f"{ctx}.kept_bounds"),
        kept_pos_log_bounds=_dec_pos_log_bounds(_req_list(d, "kept_pos_log_bounds", ctx), f"{ctx}.kept_pos_log_bounds"),
        val_scaler=_dec_fold_scaler(d["val_scaler"], arrs, ctx=f"{ctx}.val_scaler"),  # type: ignore[arg-type]
        cad_scaler=_dec_fold_scaler(d["cad_scaler"], arrs, ctx=f"{ctx}.cad_scaler"),  # type: ignore[arg-type]
        r10_scale_aware=_req_bool(d, "r10_scale_aware", ctx),
        r11_hier_dual_stats=r11_dual,
        is_pos_scale=[_as_bool(x, f"{ctx}.is_pos_scale[{i}]") for i, x in enumerate(_req_list(d, "is_pos_scale", ctx))],
        is_const_sink=[_as_bool(x, f"{ctx}.is_const_sink[{i}]") for i, x in enumerate(_req_list(d, "is_const_sink", ctx))],
        proto_embs=_get_arr(arrs, _opt_str(d, "proto_embs", ctx, non_empty=True)),
        proto_cluster_ids=_get_arr(arrs, _opt_str(d, "proto_cluster_ids", ctx, non_empty=True)),
        coarse_ecdf_specs=_dec_ecdf_specs(_req_list(d, "coarse_ecdf_specs", ctx), f"{ctx}.coarse_ecdf_specs"),
        coarse_ec_scaler=_dec_fold_scaler(d["coarse_ec_scaler"], arrs, ctx=f"{ctx}.coarse_ec_scaler"),
        coarse_rbf_specs=_dec_rbf_specs(_req_list(d, "coarse_rbf_specs", ctx), f"{ctx}.coarse_rbf_specs"),
        coarse_rbf_scaler=_dec_fold_scaler(d["coarse_rbf_scaler"], arrs, ctx=f"{ctx}.coarse_rbf_scaler"),
        fine_embs=_get_arr(arrs, _opt_str(d, "fine_embs", ctx, non_empty=True)),
        fine_unit_families=[_as_str(s, f"{ctx}.fine_unit_families[{i}]") for i, s in enumerate(_req_list(d, "fine_unit_families", ctx))],
        fine_slog_meds=_get_arr(arrs, _opt_str(d, "fine_slog_meds", ctx, non_empty=True)),
        fine_slog_iqrs=_get_arr(arrs, _opt_str(d, "fine_slog_iqrs", ctx, non_empty=True)),
        fine_is_tight=[_as_bool(x, f"{ctx}.fine_is_tight[{i}]") for i, x in enumerate(_req_list(d, "fine_is_tight", ctx))],
        fine_priors=_get_arr(arrs, _opt_str(d, "fine_priors", ctx, non_empty=True)),
        fine_cand=[_as_int(c, f"{ctx}.fine_cand[{i}]", min_val=0) for i, c in enumerate(_req_list(d, "fine_cand", ctx))],
        fine_bounds=_dec_bounds3(_req_list(d, "fine_bounds", ctx), f"{ctx}.fine_bounds"),
        fine_val_scaler=_dec_fold_scaler(d["fine_val_scaler"], arrs, ctx=f"{ctx}.fine_val_scaler"),
        fine_ecdf_specs=_dec_ecdf_specs(_req_list(d, "fine_ecdf_specs", ctx), f"{ctx}.fine_ecdf_specs"),
        fine_ec_scaler=_dec_fold_scaler(d["fine_ec_scaler"], arrs, ctx=f"{ctx}.fine_ec_scaler"),
        keep_cols=[_as_int(j, f"{ctx}.keep_cols[{i}]", min_val=0) for i, j in enumerate(_req_list(d, "keep_cols", ctx))],
        val_names=[_as_str(s, f"{ctx}.val_names[{i}]") for i, s in enumerate(_req_list(d, "val_names", ctx))],
        cad_names=[_as_str(s, f"{ctx}.cad_names[{i}]") for i, s in enumerate(_req_list(d, "cad_names", ctx))],
        include_cadence=_req_bool(d, "include_cadence", ctx),
    )


def _enc_enc_map(em: EncounterFeatureMap | None) -> dict[str, Any] | None:
    if em is None:
        return None
    return {
        "names": list(em.names),
        "groups": list(em.groups),
        "mode": str(em._mode),
        "terms": [[int(src), str(val)] for src, val in em._terms],
        "keep": [int(j) for j in em._keep],
        "means": [float(v) for v in em._means],
        "scales": [float(v) for v in em._scales],
        "rich": bool(em._rich),
        "pairs": [[str(a), str(b)] for a, b in em._pairs],
        "rate_priors": [float(v) for v in em._rate_priors],
    }


def _dec_enc_map(d: Mapping[str, Any] | None) -> EncounterFeatureMap | None:
    if d is None:
        return None
    ctx = "encounter_map"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    terms_l: list[tuple[int, str]] = []
    for ti, item in enumerate(_req_list(d, "terms", ctx)):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"{ctx}.terms[{ti}] must be a 2-element list")
        terms_l.append((_as_int(item[0], f"{ctx}.terms[{ti}][0]", min_val=0), _as_str(item[1], f"{ctx}.terms[{ti}][1]")))
    pairs_l: list[tuple[str, str]] = []
    for pi, item in enumerate(_req_list(d, "pairs", ctx)):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"{ctx}.pairs[{pi}] must be a 2-element list")
        pairs_l.append((_as_str(item[0], f"{ctx}.pairs[{pi}][0]"), _as_str(item[1], f"{ctx}.pairs[{pi}][1]")))
    return EncounterFeatureMap(
        names=tuple(_as_str(s, f"{ctx}.names[{i}]") for i, s in enumerate(_req_list(d, "names", ctx))),
        groups=tuple(_as_str(s, f"{ctx}.groups[{i}]") for i, s in enumerate(_req_list(d, "groups", ctx))),
        _mode=_req_str(d, "mode", ctx, allowed=ENCOUNTER_MODES),
        _terms=tuple(terms_l),
        _keep=tuple(_as_int(j, f"{ctx}.keep[{i}]", min_val=0) for i, j in enumerate(_req_list(d, "keep", ctx))),
        _means=tuple(_as_float(v, f"{ctx}.means[{i}]") for i, v in enumerate(_req_list(d, "means", ctx))),
        _scales=tuple(_as_float(v, f"{ctx}.scales[{i}]", min_val=0.0) for i, v in enumerate(_req_list(d, "scales", ctx))),
        _rich=_req_bool(d, "rich", ctx),
        _pairs=tuple(pairs_l),
        _rate_priors=tuple(_as_float(v, f"{ctx}.rate_priors[{i}]") for i, v in enumerate(_req_list(d, "rate_priors", ctx))),
    )


def _enc_mod_map(mm: ModalityPresenceMap | None) -> dict[str, Any] | None:
    if mm is None:
        return None
    return {
        "names": list(mm.names),
        "ts_universe": [list(u) for u in mm._ts_universe],
        "selected_ts_channels": [[int(s_idx), str(ch)] for s_idx, ch in mm._selected_ts_channels],
        "selected_tnum_keys": list(mm._selected_tnum_keys),
        "keep": [int(j) for j in mm._keep],
        "means": [float(v) for v in mm._means],
        "scales": [float(v) for v in mm._scales],
        "clip": float(mm._clip),
    }


def _dec_mod_map(d: Mapping[str, Any] | None) -> ModalityPresenceMap | None:
    if d is None:
        return None
    ctx = "modality_presence_map"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    ts_u = d.get("ts_universe", [[], [], []])
    if not isinstance(ts_u, list) or len(ts_u) != 3 or not all(isinstance(u, list) for u in ts_u):
        raise ValueError(f"{ctx}.ts_universe must be a 3-element list of string lists")
    sel_ts_raw = d.get("selected_ts_channels", [])
    if not isinstance(sel_ts_raw, list):
        raise ValueError(f"{ctx}.selected_ts_channels must be a list")
    sel_ts: list[tuple[int, str]] = []
    for si, item in enumerate(sel_ts_raw):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"{ctx}.selected_ts_channels[{si}] must be a 2-element list")
        sel_ts.append((_as_int(item[0], f"{ctx}.selected_ts_channels[{si}][0]", min_val=0), _as_str(item[1], f"{ctx}.selected_ts_channels[{si}][1]")))
    sel_tnum_raw = d.get("selected_tnum_keys", [])
    if not isinstance(sel_tnum_raw, list):
        raise ValueError(f"{ctx}.selected_tnum_keys must be a list")
    means_v = [_as_float(v, f"{ctx}.means[{i}]") for i, v in enumerate(_req_list(d, "means", ctx))]
    scales_v = [_as_float(v, f"{ctx}.scales[{i}]", min_val=0.0) for i, v in enumerate(_req_list(d, "scales", ctx))]
    clip_v = _as_float(d.get("clip", 6.0), f"{ctx}.clip", strictly_pos=True)
    return ModalityPresenceMap(
        names=tuple(_as_str(s, f"{ctx}.names[{i}]") for i, s in enumerate(_req_list(d, "names", ctx))),
        _ts_universe=(
            tuple(_as_str(s, f"{ctx}.ts_universe[0][{i}]") for i, s in enumerate(ts_u[0])),
            tuple(_as_str(s, f"{ctx}.ts_universe[1][{i}]") for i, s in enumerate(ts_u[1])),
            tuple(_as_str(s, f"{ctx}.ts_universe[2][{i}]") for i, s in enumerate(ts_u[2])),
        ),
        _selected_ts_channels=tuple(sel_ts),
        _selected_tnum_keys=tuple(_as_str(k, f"{ctx}.selected_tnum_keys[{i}]") for i, k in enumerate(sel_tnum_raw)),
        _keep=tuple(_as_int(j, f"{ctx}.keep[{i}]", min_val=0) for i, j in enumerate(_req_list(d, "keep", ctx))),
        _means=np.asarray(means_v, dtype=np.float64),
        _scales=np.asarray(scales_v, dtype=np.float64),
        _clip=clip_v,
    )


def _enc_feat_state(fs: Mapping[str, Any], aw: _ArrayStoreWriter) -> dict[str, Any]:
    """Encode featurizer_v2 state dict, routing all np.ndarray leaves into arrays.npz."""
    def _walk(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"__arr__": aw.put(obj)}
        if isinstance(obj, dict):
            return {str(k): _walk(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return {"__tuple__": [_walk(x) for x in obj]}
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, slice):
            return {"__slice__": [obj.start, obj.stop, obj.step]}
        return obj

    return _walk(dict(fs))


def _dec_feat_state(d: Mapping[str, Any], arrs: Mapping[str, np.ndarray]) -> dict[str, Any]:
    def _walk(obj: Any) -> Any:
        if isinstance(obj, dict):
            if len(obj) == 1 and "__arr__" in obj:
                return _get_arr(arrs, obj["__arr__"])
            if len(obj) == 1 and "__tuple__" in obj:
                return tuple(_walk(x) for x in obj["__tuple__"])
            if len(obj) == 1 and "__slice__" in obj:
                s0, s1, s2 = obj["__slice__"]
                return slice(s0, s1, s2)
            return {str(k): _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(x) for x in obj]
        return obj

    return _walk(d)


def _enc_fold(fold: FittedFoldState, aw: _ArrayStoreWriter, lw: _LGBStoreWriter) -> dict[str, Any]:
    return {
        "fold_k": int(fold.fold_k),
        "featurizer_state": _enc_feat_state(fold.featurizer_state, aw),
        "exclude_cadence": bool(fold.exclude_cadence),
        "num_km_spec": _enc_num_km(fold.num_km_spec, aw),
        "encounter_map": _enc_enc_map(fold.encounter_map),
        "modality_presence_map": _enc_mod_map(fold.modality_presence_map),
        "wide_keep_mask": aw.put(fold.wide_keep_mask),
        "wide_feature_names": list(fold.wide_feature_names),
        "y_loc_k": float(fold.y_loc_k),
        "y_scale_k": float(fold.y_scale_k),
        "eta_clip_k": float(fold.eta_clip_k),
        "prop_stack": _enc_stack(fold.prop_stack, aw, lw),
        "prop_xmodal_spec": _enc_xmodal(fold.prop_xmodal_spec, aw),
        "arm0_stack": _enc_stack(fold.arm0_stack, aw, lw),
        "arm1_stack": _enc_stack(fold.arm1_stack, aw, lw),
        "arm0_pool_models": {nm: _enc_predictor(m, aw, lw) for nm, m in fold.arm0_pool_models.items()},
        "arm1_pool_models": {nm: _enc_predictor(m, aw, lw) for nm, m in fold.arm1_pool_models.items()},
        "pooled_s_sent_set_spec": (
            {"axes": [_enc_sent_axis(ax, aw) for ax in fold.pooled_s_sent_set_spec.axes]}
            if fold.pooled_s_sent_set_spec is not None
            else None
        ),
        "rmst_arm0": _enc_predictor(fold.rmst_arm0, aw, lw),
        "rmst_arm1": _enc_predictor(fold.rmst_arm1, aw, lw),
        "arm0_cal": _enc_calibrator(fold.arm0_cal, aw),
        "arm1_cal": _enc_calibrator(fold.arm1_cal, aw),
        "cate_stack": _enc_stack(fold.cate_stack, aw, lw),
        "gamma_eb_in": float(fold.gamma_eb_in),
        "has_het_dir": bool(fold.has_het_dir),
        "ate_in": float(fold.ate_in),
        "use_fixed_midpoint_v33": bool(fold.use_fixed_midpoint_v33),
        "use_binary_arm_mid_direct": bool(fold.use_binary_arm_mid_direct),
        "mid_const_stack": _enc_stack(fold.mid_const_stack, aw, lw),
        "mid_const_recal": _enc_calibrator(fold.mid_const_recal, aw),
        "mid_const_post_cal": _enc_calibrator(fold.mid_const_post_cal, aw),
        "mid_het_stack": _enc_stack(fold.mid_het_stack, aw, lw),
        "mid_het_recal": _enc_calibrator(fold.mid_het_recal, aw),
        "stage6_projections": [
            [float(a), _enc_projection(pr, aw)] for a, pr in sorted(fold.stage6_projections.items())
        ],
        "use_residual_midpoint": bool(fold.use_residual_midpoint),
        "is_rmst": bool(fold.is_rmst),
        "is_binary": bool(fold.is_binary),
        "wide_cate_keep_mask": aw.put(fold.wide_cate_keep_mask),
    }


def _dec_fold(
    d: Mapping[str, Any],
    arrs: Mapping[str, np.ndarray],
    lgbs: Mapping[str, str],
    *,
    ctx: str = "fold",
    allow_r11_hier_dual_stats: bool = False,
) -> FittedFoldState:
    eta_clip_k = _req_float(d, "eta_clip_k", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True)
    is_binary = _req_bool(d, "is_binary", ctx)
    arm0_pool_d = _req_dict(d, "arm0_pool_models", ctx)
    arm1_pool_d = _req_dict(d, "arm1_pool_models", ctx)
    arm0_pool = {
        _as_str(nm, f"{ctx}.arm0_pool_models.key"): _dec_predictor(md, arrs, lgbs, ctx=f"{ctx}.arm0_pool_models[{nm!r}]")
        for nm, md in arm0_pool_d.items()
    }
    arm1_pool = {
        _as_str(nm, f"{ctx}.arm1_pool_models.key"): _dec_predictor(md, arrs, lgbs, ctx=f"{ctx}.arm1_pool_models[{nm!r}]")
        for nm, md in arm1_pool_d.items()
    }
    s6_projs: dict[float, Stage6ProjectionSpec] = {}
    for pi, item in enumerate(_req_list(d, "stage6_projections", ctx)):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"{ctx}.stage6_projections[{pi}] must be a 2-element list [alpha, spec]")
        a_v = _as_float(item[0], f"{ctx}.stage6_projections[{pi}][0]", min_val=0.0)
        s6_projs[a_v] = _dec_projection(item[1], arrs, ctx=f"{ctx}.stage6_projections[{a_v}]")  # type: ignore[assignment]
    return FittedFoldState(
        fold_k=_req_int(d, "fold_k", ctx, min_val=0),
        featurizer_state=_dec_feat_state(_req_dict(d, "featurizer_state", ctx), arrs),
        exclude_cadence=_req_bool(d, "exclude_cadence", ctx),
        num_km_spec=_dec_num_km(
            d["num_km_spec"],
            arrs,
            ctx=f"{ctx}.num_km_spec",
            allow_r11_hier_dual_stats=allow_r11_hier_dual_stats,
        ),
        encounter_map=_dec_enc_map(d["encounter_map"]),
        modality_presence_map=_dec_mod_map(d["modality_presence_map"]),
        wide_keep_mask=_get_arr(arrs, _opt_str(d, "wide_keep_mask", ctx, non_empty=True)),
        wide_feature_names=[_as_str(s, f"{ctx}.wide_feature_names[{i}]") for i, s in enumerate(_req_list(d, "wide_feature_names", ctx))],
        y_loc_k=_req_float(d, "y_loc_k", ctx),
        y_scale_k=_req_float(d, "y_scale_k", ctx, strictly_pos=True),
        eta_clip_k=eta_clip_k,
        prop_stack=_dec_stack(
            d["prop_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.prop_stack",
            allowed_external_names=frozenset(),
            allow_flip_prob=True,
            allow_logit_pool=False,
            expected_clip_lo=eta_clip_k,
            expected_clip_hi=1.0 - eta_clip_k,
        ),
        prop_xmodal_spec=_dec_xmodal(d["prop_xmodal_spec"], arrs),
        arm0_stack=_dec_stack(
            d["arm0_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.arm0_stack",
            allowed_external_names=frozenset(arm0_pool.keys()),
            allow_flip_prob=False,
            allow_logit_pool=is_binary,
        ),
        arm1_stack=_dec_stack(
            d["arm1_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.arm1_stack",
            allowed_external_names=frozenset(arm1_pool.keys()),
            allow_flip_prob=False,
            allow_logit_pool=is_binary,
        ),
        arm0_pool_models=arm0_pool,
        arm1_pool_models=arm1_pool,
        pooled_s_sent_set_spec=(
            FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in _req_list(d["pooled_s_sent_set_spec"], "axes", f"{ctx}.pooled_s_sent_set_spec")])
            if d["pooled_s_sent_set_spec"] is not None
            else None
        ),
        rmst_arm0=_dec_predictor(d["rmst_arm0"], arrs, lgbs, ctx=f"{ctx}.rmst_arm0"),
        rmst_arm1=_dec_predictor(d["rmst_arm1"], arrs, lgbs, ctx=f"{ctx}.rmst_arm1"),
        arm0_cal=_dec_calibrator(d["arm0_cal"], arrs, ctx=f"{ctx}.arm0_cal"),
        arm1_cal=_dec_calibrator(d["arm1_cal"], arrs, ctx=f"{ctx}.arm1_cal"),
        cate_stack=_dec_stack(
            d["cate_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.cate_stack",
            allowed_external_names=frozenset({"null_anchor", "t_plug_stack"}),
            allow_flip_prob=False,
            allow_logit_pool=False,
        ),
        gamma_eb_in=_req_float(d, "gamma_eb_in", ctx, min_val=0.0),
        has_het_dir=_req_bool(d, "has_het_dir", ctx),
        ate_in=_req_float(d, "ate_in", ctx),
        use_fixed_midpoint_v33=_req_bool(d, "use_fixed_midpoint_v33", ctx),
        use_binary_arm_mid_direct=_req_bool(d, "use_binary_arm_mid_direct", ctx),
        mid_const_stack=_dec_stack(
            d["mid_const_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.mid_const_stack",
            allowed_external_names=frozenset({"b_arm_mid"}),
            allow_flip_prob=False,
            allow_logit_pool=False,
        ),
        mid_const_recal=_dec_calibrator(d["mid_const_recal"], arrs, ctx=f"{ctx}.mid_const_recal"),
        mid_const_post_cal=_dec_calibrator(d["mid_const_post_cal"], arrs, ctx=f"{ctx}.mid_const_post_cal"),
        mid_het_stack=_dec_stack(
            d["mid_het_stack"],
            arrs,
            lgbs,
            ctx=f"{ctx}.mid_het_stack",
            allowed_external_names=frozenset({"b_arm_mid"}),
            allow_flip_prob=False,
            allow_logit_pool=False,
        ),
        mid_het_recal=_dec_calibrator(d["mid_het_recal"], arrs, ctx=f"{ctx}.mid_het_recal"),
        stage6_projections=s6_projs,
        use_residual_midpoint=_req_bool(d, "use_residual_midpoint", ctx),
        is_rmst=_req_bool(d, "is_rmst", ctx),
        is_binary=is_binary,
        wide_cate_keep_mask=_get_arr(arrs, _opt_str(d, "wide_cate_keep_mask", ctx, non_empty=True)),
    )


def _enc_positivity(ps: QueryPositivitySpec, aw: _ArrayStoreWriter, lw: _LGBStoreWriter) -> dict[str, Any]:
    return {
        "active": bool(ps.active),
        "eta_clip_eff": float(ps.eta_clip_eff),
        "pos_q_thr_hi": _opt_float_enc(ps.pos_q_thr_hi),
        "pos_q_thr_lo": _opt_float_enc(ps.pos_q_thr_lo),
        "v35_enhanced": bool(ps.v35_enhanced),
        "use_feas_gates": bool(ps.use_feas_gates),
        "force_regime_a": bool(ps.force_regime_a),
        "prespecified_both_arms": None if ps.prespecified_both_arms is None else list(ps.prespecified_both_arms),
        "detected_discrete_cell_specs": [
            [[int(c) for c in cols], [float(v) for v in vals], [[float(lo), float(sp)] for lo, sp in scs]]
            for cols, vals, scs in ps.detected_discrete_cell_specs
        ],
        "direct_col_maps": {
            str(k): {
                "col_idx": int(cm.col_idx),
                "source": str(cm.source),
                "raw_idx": int(cm.raw_idx),
                "unique_vals": aw.put(cm.unique_vals),
                "has_nan_code": bool(cm.has_nan_code),
                "nan_code": float(cm.nan_code),
            }
            for k, cm in ps.direct_col_maps.items()
        },
        "oof_tree_rules": [
            {
                "forests": [_enc_predictor(f, aw, lw) for f in r.forests],
                "sel_cols": [aw.put(sc) for sc in r.sel_cols],
                "otsu_thrs": [aw.put(ot) for ot in r.otsu_thrs],
                "target_lids": [[int(x) for x in tl] for tl in r.target_lids],
                "keep_pos_mask": aw.put(r.keep_pos_mask),
            }
            for r in ps.oof_tree_rules
        ],
        "detected_lexical_tokens": list(ps.detected_lexical_tokens),
        "empty_pair_rules": [
            {"col_j": int(r.col_j), "col_k": int(r.col_k), "val_j": float(r.val_j), "val_k": float(r.val_k)}
            for r in ps.empty_pair_rules
        ],
        "encounter_support_map": _enc_enc_map(ps.encounter_support_map),
        "joint_univariate_rules": _json_safe(ps.joint_univariate_rules),
        "joint_lexical_rules": _json_safe(ps.joint_lexical_rules),
    }


def _dec_positivity(
    d: Mapping[str, Any],
    arrs: Mapping[str, np.ndarray],
    lgbs: Mapping[str, str],
    *,
    expected_d_manual: int | None = None,
    has_histories: bool = False,
) -> QueryPositivitySpec:
    ctx = "positivity_spec"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    disc_specs: list[tuple[list[int], list[float], list[tuple[float, float]]]] = []
    for di, item in enumerate(_req_list(d, "detected_discrete_cell_specs", ctx) if "detected_discrete_cell_specs" in d else []):
        if not isinstance(item, list) or len(item) != 3 or not all(isinstance(part, list) for part in item):
            raise ValueError(f"{ctx}.detected_discrete_cell_specs[{di}] must be a 3-element list")
        cols_v = [_as_int(c, f"{ctx}.detected_discrete_cell_specs[{di}].cols[{ci}]", min_val=0) for ci, c in enumerate(item[0])]
        vals_v = [_as_float(v, f"{ctx}.detected_discrete_cell_specs[{di}].vals[{vi}]") for vi, v in enumerate(item[1])]
        scs_v: list[tuple[float, float]] = []
        for si, sc in enumerate(item[2]):
            if not isinstance(sc, list) or len(sc) != 2:
                raise ValueError(f"{ctx}.detected_discrete_cell_specs[{di}].scs[{si}] must be a 2-element list")
            scs_v.append((_as_float(sc[0], f"{ctx}.detected_discrete_cell_specs[{di}].scs[{si}][0]"), _as_float(sc[1], f"{ctx}.detected_discrete_cell_specs[{di}].scs[{si}][1]")))
        disc_specs.append((cols_v, vals_v, scs_v))
    enc_sup_map = _dec_enc_map(d.get("encounter_support_map"))
    ps_active = _req_bool(d, "active", ctx)
    ps_v35 = _req_bool(d, "v35_enhanced", ctx)
    oof_rules_raw = _req_list(d, "oof_tree_rules", ctx) if "oof_tree_rules" in d else []
    oof_tree_rules: list[OOFPosTreeRuleSpec] = []
    for ri, r in enumerate(oof_rules_raw):
        r_ctx = f"{ctx}.oof_tree_rules[{ri}]"
        if not isinstance(r, dict):
            raise ValueError(f"{r_ctx} must be a JSON object")
        f_raw = _req_list(r, "forests", r_ctx)
        sc_raw = _req_list(r, "sel_cols", r_ctx)
        ot_raw = _req_list(r, "otsu_thrs", r_ctx)
        tl_raw = _req_list(r, "target_lids", r_ctx)
        if not (len(sc_raw) == len(f_raw) and len(ot_raw) == len(f_raw) and len(tl_raw) == len(f_raw)):
            raise ValueError(
                f"{r_ctx} parallel lists must have equal lengths, got "
                f"forests={len(f_raw)}, sel_cols={len(sc_raw)}, "
                f"otsu_thrs={len(ot_raw)}, target_lids={len(tl_raw)}"
            )
        forests_dec = []
        for fi, f in enumerate(f_raw):
            f_obj = _dec_predictor(f, arrs, lgbs, ctx=f"{r_ctx}.forests[{fi}]")
            if not isinstance(f_obj, PureTreeForestPredictor):
                raise ValueError(f"{r_ctx}.forests[{fi}] must be a tree_forest predictor, got {type(f_obj).__name__}")
            forests_dec.append(f_obj)
        sel_cols_dec = [
            None
            if sc is None
            else _get_arr(arrs, _as_str(sc, f"{r_ctx}.sel_cols[{si}]", non_empty=True))
            for si, sc in enumerate(sc_raw)
        ]
        otsu_thrs_dec = [
            None
            if ot is None
            else _get_arr(arrs, _as_str(ot, f"{r_ctx}.otsu_thrs[{oi}]", non_empty=True))
            for oi, ot in enumerate(ot_raw)
        ]
        target_lids_dec: list[list[int]] = []
        for ti, tl in enumerate(tl_raw):
            if not isinstance(tl, list):
                raise ValueError(f"{r_ctx}.target_lids[{ti}] must be a list")
            target_lids_dec.append(
                [_as_int(x, f"{r_ctx}.target_lids[{ti}][{xi}]", min_val=0) for xi, x in enumerate(tl)]
            )
        keep_mask = _get_arr(arrs, _req_str(r, "keep_pos_mask", r_ctx, non_empty=True))  # type: ignore[arg-type]
        rule_spec = OOFPosTreeRuleSpec(
            forests=forests_dec,
            sel_cols=sel_cols_dec,
            otsu_thrs=otsu_thrs_dec,
            target_lids=target_lids_dec,
            keep_pos_mask=keep_mask,
        )
        if expected_d_manual is not None and ps_active:
            d_enc_sup = len(enc_sup_map.names) if (enc_sup_map is not None and enc_sup_map.names) else 0
            exp_width = int(expected_d_manual) + d_enc_sup
            if ps_v35 or (not has_histories):
                if int(rule_spec.keep_pos_mask.size) != exp_width:
                    raise ValueError(
                        f"{r_ctx}.keep_pos_mask length ({rule_spec.keep_pos_mask.size}) "
                        f"does not match support feature width ({exp_width})"
                    )
            elif int(rule_spec.keep_pos_mask.size) < int(expected_d_manual):
                raise ValueError(
                    f"{r_ctx}.keep_pos_mask length ({rule_spec.keep_pos_mask.size}) "
                    f"is smaller than d_manual ({expected_d_manual})"
                )
        oof_tree_rules.append(rule_spec)
    return QueryPositivitySpec(
        active=ps_active,
        eta_clip_eff=_req_float(d, "eta_clip_eff", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True),
        pos_q_thr_hi=_opt_float(d, "pos_q_thr_hi", ctx) if "pos_q_thr_hi" in d else None,
        pos_q_thr_lo=_opt_float(d, "pos_q_thr_lo", ctx) if "pos_q_thr_lo" in d else None,
        v35_enhanced=ps_v35,
        use_feas_gates=_req_bool(d, "use_feas_gates", ctx),
        force_regime_a=_req_bool(d, "force_regime_a", ctx),
        prespecified_both_arms=(
            None
            if d.get("prespecified_both_arms") is None
            else [_as_str(s, f"{ctx}.prespecified_both_arms[{i}]") for i, s in enumerate(_req_list(d, "prespecified_both_arms", ctx))]
        ),
        detected_discrete_cell_specs=disc_specs,
        direct_col_maps={
            int(k): DirectSupportColMapSpec(
                col_idx=_req_int(cm, "col_idx", f"positivity_spec.direct_col_maps[{k!r}]", min_val=0),
                source=_req_str(cm, "source", f"positivity_spec.direct_col_maps[{k!r}]", allowed=frozenset({"manual", "encounter"})),
                raw_idx=_req_int(cm, "raw_idx", f"positivity_spec.direct_col_maps[{k!r}]", min_val=0),
                unique_vals=_get_arr(arrs, _req_str(cm, "unique_vals", f"positivity_spec.direct_col_maps[{k!r}]", non_empty=True)),  # type: ignore[arg-type]
                has_nan_code=_req_bool(cm, "has_nan_code", f"positivity_spec.direct_col_maps[{k!r}]"),
                nan_code=_req_float(cm, "nan_code", f"positivity_spec.direct_col_maps[{k!r}]"),
            )
            for k, cm in d.get("direct_col_maps", {}).items()
        },
        oof_tree_rules=oof_tree_rules,
        detected_lexical_tokens=[_as_str(s, f"{ctx}.detected_lexical_tokens[{i}]") for i, s in enumerate(d.get("detected_lexical_tokens", []))],
        empty_pair_rules=[
            EmptyPairRuleSpec(
                col_j=_req_int(r, "col_j", "positivity_spec.empty_pair_rules", min_val=0),
                col_k=_req_int(r, "col_k", "positivity_spec.empty_pair_rules", min_val=0),
                val_j=_req_float(r, "val_j", "positivity_spec.empty_pair_rules"),
                val_k=_req_float(r, "val_k", "positivity_spec.empty_pair_rules"),
            )
            for r in d.get("empty_pair_rules", [])
        ],
        encounter_support_map=enc_sup_map,
        joint_univariate_rules=list(d.get("joint_univariate_rules", [])),
        joint_lexical_rules=list(d.get("joint_lexical_rules", [])),
    )


def _enc_prov(p: NeuralEncoderProvenance) -> dict[str, Any]:
    return {
        "active": bool(p.active),
        "role": str(p.role),
        "model_path": p.model_path,
        "weights_sha256": p.weights_sha256,
        "tokenizer_bundle_sha256": p.tokenizer_bundle_sha256,
        "tokenizer_json_sha256": p.tokenizer_json_sha256,
        "pooling": p.pooling,
        "max_length": p.max_length,
        "chunk_overlap": p.chunk_overlap,
        "external_custom": bool(p.external_custom),
    }


def _dec_prov(d: Mapping[str, Any]) -> NeuralEncoderProvenance:
    ctx = "encoder_prov"
    if not isinstance(d, dict):
        raise ValueError(f"{ctx} must be a JSON object")
    return NeuralEncoderProvenance(
        active=_req_bool(d, "active", ctx),
        role=_req_str(d, "role", ctx, non_empty=True),
        model_path=_opt_str(d, "model_path", ctx) if "model_path" in d else None,
        weights_sha256=_opt_str(d, "weights_sha256", ctx) if "weights_sha256" in d else None,
        tokenizer_bundle_sha256=_opt_str(d, "tokenizer_bundle_sha256", ctx) if "tokenizer_bundle_sha256" in d else None,
        tokenizer_json_sha256=_opt_str(d, "tokenizer_json_sha256", ctx) if "tokenizer_json_sha256" in d else None,
        pooling=_opt_str(d, "pooling", ctx) if "pooling" in d else None,
        max_length=_opt_int(d, "max_length", ctx, min_val=1) if "max_length" in d else None,
        chunk_overlap=_opt_int(d, "chunk_overlap", ctx, min_val=0) if "chunk_overlap" in d else None,
        external_custom=_as_bool(d.get("external_custom", False), f"{ctx}.external_custom"),
    )


# ---------------------------------------------------------------------------
# 4. Dual R9-02 Neural Encoder Checksum Verification Helper
# ---------------------------------------------------------------------------


def compute_single_file_tokenizer_sha256(model_dir: str | Path) -> str | None:
    """Compute SHA-256 of standalone tokenizer.json if present (dual R9-02 hash)."""
    p = Path(model_dir) / "tokenizer.json"
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_resolve_encoder_dir(
    prov: NeuralEncoderProvenance,
    *,
    model_path_overrides: Mapping[str, str | Path] | None = None,
    verify_checksums: bool = True,
) -> str | None:
    """Resolve and fail-closed verify offline neural encoder weights & dual R9-02 tokenizer hashes."""
    if not prov.active or prov.external_custom:
        return None
    resolved = prov.model_path
    if model_path_overrides is not None:
        if prov.role in model_path_overrides:
            resolved = str(model_path_overrides[prov.role])
        elif prov.model_path and prov.model_path in model_path_overrides:
            resolved = str(model_path_overrides[prov.model_path])
    if not resolved:
        raise ValueError(f"Active neural {prov.role} encoder has no saved model_path and no override")
    p_dir = Path(resolved)
    if not p_dir.exists():
        raise FileNotFoundError(f"Offline neural {prov.role} encoder path does not exist: {resolved!r}")
    if verify_checksums:
        from .neural_numeric import compute_encoder_weights_sha256, compute_tokenizer_sha256

        if not isinstance(prov.weights_sha256, str) or not prov.weights_sha256.strip():
            raise ValueError(
                f"Active neural {prov.role} encoder missing required weights_sha256 while verify_checksums=True"
            )
        got_w = compute_encoder_weights_sha256(p_dir)
        if got_w != prov.weights_sha256:
            raise ValueError(
                f"Neural {prov.role} encoder weights SHA-256 mismatch at {resolved!r}: "
                f"expected {prov.weights_sha256}, got {got_w}"
            )
        if not isinstance(prov.tokenizer_bundle_sha256, str) or not prov.tokenizer_bundle_sha256.strip():
            raise ValueError(
                f"Active neural {prov.role} encoder missing required tokenizer_bundle_sha256 while verify_checksums=True"
            )
        got_tb = compute_tokenizer_sha256(p_dir)
        if got_tb != prov.tokenizer_bundle_sha256:
            raise ValueError(
                f"Neural {prov.role} encoder tokenizer-bundle SHA-256 mismatch at {resolved!r}: "
                f"expected {prov.tokenizer_bundle_sha256}, got {got_tb}"
            )
        got_tj = compute_single_file_tokenizer_sha256(p_dir)
        if got_tj is not None or prov.tokenizer_json_sha256 is not None:
            if got_tj != prov.tokenizer_json_sha256:
                raise ValueError(
                    f"Neural {prov.role} encoder tokenizer.json SHA-256 mismatch at {resolved!r}: "
                    f"expected {prov.tokenizer_json_sha256}, got {got_tj}"
                )
    return str(p_dir)


# ---------------------------------------------------------------------------
# 5. Public save_fitted_state / load_fitted_state (Atomic .zip & Directory)
# ---------------------------------------------------------------------------


def save_fitted_state(
    state: FittedCohortState,
    path: str | Path,
    *,
    allow_external_embedders: bool = False,
    as_directory: bool | None = None,
) -> Path:
    """Persist FittedCohortState with zero pickle and SHA-256 integrity.

    Single-file ``.zip`` (default, ``as_directory=False``) uses a single-syscall ``os.replace``
    and is recommended for concurrent production interchange. Directory mode
    (``as_directory=True``) stages all members inside a sibling directory with ``fsync`` and
    publishes via atomic ``os.rename`` (new target) or transactional backup-swap with rollback
    (existing directory target).
    """
    if not allow_external_embedders:
        if state.note_encoder_prov.active and state.note_encoder_prov.external_custom:
            raise ValueError(
                "Refusing to save model fitted with external custom note_embedder; "
                "pass allow_external_embedders=True to save and supply note_embedder at load()."
            )
        if state.numeric_encoder_prov.active and state.numeric_encoder_prov.external_custom:
            raise ValueError(
                "Refusing to save model fitted with external custom numeric_embedder; "
                "pass allow_external_embedders=True to save and supply numeric_embedder at load()."
            )

    aw = _ArrayStoreWriter()
    lw = _LGBStoreWriter()

    body = {
        "estimator_class": str(state.estimator_class),
        "method_name": str(state.method_name),
        "estimator_config": _json_safe(state.estimator_config),
        "outcome_type": str(state.outcome_type),
        "rmst_horizon": _opt_float_enc(state.rmst_horizon),
        "modality": str(state.modality),
        "d_manual": int(state.d_manual),
        "manual_feature_names": list(state.manual_feature_names),
        "has_manual": bool(state.has_manual),
        "has_histories": bool(state.has_histories),
        "study_id": str(state.study_id),
        "seed": int(state.seed),
        "exclude_cadence": bool(state.exclude_cadence),
        "use_copy_forward_dedup": bool(state.use_copy_forward_dedup),
        "use_neural_numeric": bool(state.use_neural_numeric),
        "r9_num_syntax": bool(state.r9_num_syntax),
        "v34_hardened": bool(state.v34_hardened),
        "abstained": bool(state.abstained),
        "abstention_reason": state.abstention_reason,
        "cate_abstained": bool(state.cate_abstained),
        "cate_abstention_reason": state.cate_abstention_reason,
        "selected_alpha": float(state.selected_alpha),
        "gamma_bag_deploy": float(state.gamma_bag_deploy),
        "out_scale": float(state.out_scale),
        "is_bounded": bool(state.is_bounded),
        "v35_enhanced": bool(state.v35_enhanced),
        "use_feasibility_gates": bool(state.use_feasibility_gates),
        "eta_clip_eff": float(state.eta_clip_eff),
        "ate": _opt_float_enc(state.ate),
        "ate_se": _opt_float_enc(state.ate_se),
        "ate_ci_low": _opt_float_enc(state.ate_ci_low),
        "ate_ci_high": _opt_float_enc(state.ate_ci_high),
        "psi0": _opt_float_enc(state.psi0),
        "psi1": _opt_float_enc(state.psi1),
        "pi_hat_const": float(state.pi_hat_const),
        "stage4_projection": _enc_projection(state.stage4_projection, aw),
        "folds": [_enc_fold(f, aw, lw) for f in state.folds],
        "positivity_spec": _enc_positivity(state.positivity_spec, aw, lw),
        "capture_shift_spec": {
            "active": bool(state.capture_shift_spec.active),
            "n_ctx": int(state.capture_shift_spec.n_ctx),
            "ctx_stream_state_counts": [
                {str(k): int(v) for k, v in d_s.items()}
                for d_s in state.capture_shift_spec.ctx_stream_state_counts
            ],
            "ctx_joint_states": [list(st) for st in state.capture_shift_spec.ctx_joint_states],
        },
        "encounter_feed_spec": {
            "encounter_mode": str(state.encounter_feed_spec.encounter_mode),
            "ctx_seen_has_enc": [bool(x) for x in state.encounter_feed_spec.ctx_seen_has_enc],
            "ctx_seen_populated": [bool(x) for x in state.encounter_feed_spec.ctx_seen_populated],
        },
        "rmst_followup_spec": {
            "active": bool(state.rmst_followup_spec.active),
            "marginal_failed": bool(state.rmst_followup_spec.marginal_failed),
            "conditional_failed": bool(state.rmst_followup_spec.conditional_failed),
            "failed_prespecified_strata": list(state.rmst_followup_spec.failed_prespecified_strata),
            "seen_prespecified_strata": list(state.rmst_followup_spec.seen_prespecified_strata),
            "failed_manual_rules": _json_safe(state.rmst_followup_spec.failed_manual_rules),
            "followup_screen_spec": _json_safe(state.rmst_followup_spec.followup_screen_spec),
            "followup_tnum_specs": [
                _enc_num_km(nk, aw) for nk in state.rmst_followup_spec.followup_tnum_specs
            ],
        },
        "note_encoder_prov": _enc_prov(state.note_encoder_prov),
        "numeric_encoder_prov": _enc_prov(state.numeric_encoder_prov),
        "base_extra_template": _strip_extra_for_disk(state.base_extra_template),
    }

    # Build deterministic NPZ bytes
    npz_buf = io.BytesIO()
    np.savez_compressed(npz_buf, **aw.arrays)
    npz_bytes = npz_buf.getvalue()
    arrays_sha256 = hashlib.sha256(npz_bytes).hexdigest()

    # Build strict RFC-8259 lgb_models.json bytes
    lgb_bytes = json.dumps(lw.models, sort_keys=True, allow_nan=False, indent=2).encode("utf-8")
    lgb_sha256 = hashlib.sha256(lgb_bytes).hexdigest()
    state_sha256 = _canonical_json_sha256(body)

    manifest = {
        "format_version": FORMAT_VERSION,
        "arrays_sha256": arrays_sha256,
        "lgb_models_sha256": lgb_sha256,
        "state_sha256": state_sha256,
        "state": body,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2).encode("utf-8")

    raw_str = str(path)
    target = Path(path)
    # ASTRA11-M2-P1-03: Reject symlink targets BEFORE resolution (including dangling symlinks
    # where target.exists() is False, which would otherwise be followed and written through!).
    if target.is_symlink():
        raise ValueError(f"Save target cannot be a symlink (including dangling symlinks): {target}")
    use_dir = (
        bool(as_directory)
        if as_directory is not None
        else (raw_str.endswith(os.sep) or (target.exists() and target.is_dir()))
    )

    if use_dir:
        target_parent_abs = target.parent.resolve()
        target_abs = (target_parent_abs / target.name) if target.name else target.resolve()
        if target_abs.is_symlink():
            raise ValueError(f"Directory save target cannot be a symlink: {target}")
        if target_abs.exists() and not target_abs.is_dir():
            raise ValueError(f"Directory save target exists and is not a directory: {target}")
        target_abs.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(
            tempfile.mkdtemp(prefix=f".{target_abs.name}.stage.", dir=str(target_abs.parent))
        )
        backup_parent: Path | None = None
        backup_dir: Path | None = None
        swapped_out = False
        try:
            for fname, payload in (
                ("arrays.npz", npz_bytes),
                ("lgb_models.json", lgb_bytes),
                ("manifest.json", manifest_bytes),
            ):
                fp = stage_dir / fname
                with open(fp, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
            try:
                dir_fd = os.open(str(stage_dir), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass

            if not target_abs.exists():
                os.rename(stage_dir, target_abs)
            else:
                backup_parent = Path(
                    tempfile.mkdtemp(prefix=f".{target_abs.name}.bak.", dir=str(target_abs.parent))
                )
                backup_dir = backup_parent / "prev"
                os.rename(target_abs, backup_dir)
                swapped_out = True
                os.rename(stage_dir, target_abs)
                swapped_out = False
                shutil.rmtree(backup_parent, ignore_errors=True)
                backup_parent = None
                backup_dir = None
        except Exception as exc:
            # ASTRA11-M2-P1-02: Never destroy the previous valid archive if restoration fails!
            # Retain backup_dir on disk and report its exact recoverable path in the raised error.
            preserve_backup = False
            rollback_err: OSError | None = None
            if swapped_out and backup_dir is not None:
                if backup_dir.exists() and not target_abs.exists():
                    try:
                        os.rename(backup_dir, target_abs)
                        swapped_out = False
                    except OSError as rb_exc:
                        rollback_err = rb_exc
                        preserve_backup = True
                elif backup_dir.exists():
                    preserve_backup = True
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            if (not preserve_backup) and backup_parent is not None and backup_parent.exists():
                shutil.rmtree(backup_parent, ignore_errors=True)
            if rollback_err is not None:
                raise OSError(
                    f"Directory publication failed ({exc}) and rollback to {target_abs} failed ({rollback_err}); "
                    f"previous valid archive preserved at {backup_dir}"
                ) from exc
            raise
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_zip = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            with zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("manifest.json", manifest_bytes)
                zf.writestr("arrays.npz", npz_bytes)
                zf.writestr("lgb_models.json", lgb_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_zip, target)
    except Exception:
        try:
            os.unlink(tmp_zip)
        except OSError:
            pass
        raise
    return target


def _validate_zip_members_strict(zf: zipfile.ZipFile) -> None:
    """Fail-closed zip archive safety check: whitelist, no duplicates, no ZipSlip, no symlinks."""
    infos = zf.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)):
        raise ValueError("Archive contains duplicate zip member entries")
    for info in infos:
        nm = info.filename
        if "\\" in nm or nm.startswith("/") or ".." in Path(nm).parts:
            raise ValueError(f"Unsafe zip member path rejected: {nm!r}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(f"Symlink zip member rejected: {nm!r}")
    name_set = set(names)
    if name_set != _ALLOWED_ARCHIVE_MEMBERS:
        extra = sorted(name_set - _ALLOWED_ARCHIVE_MEMBERS)
        missing = sorted(_ALLOWED_ARCHIVE_MEMBERS - name_set)
        raise ValueError(f"Archive member whitelist mismatch (extra={extra}, missing={missing})")


def _assert_json_finite(obj: Any, label: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite JSON float {obj!r} rejected in {label}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_json_finite(v, label)
    elif isinstance(obj, list):
        for v in obj:
            _assert_json_finite(v, label)


def _strict_json_loads(raw_bytes: bytes, label: str) -> Any:
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} rejected in {label}")

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} rejected in {label}")
            out[k] = v
        return out

    parsed = json.loads(
        raw_bytes.decode("utf-8"),
        parse_constant=_reject_const,
        object_pairs_hook=_reject_dup_keys,
    )
    _assert_json_finite(parsed, label)
    return parsed


def _decode_cohort_scalar(body: Mapping[str, Any], key: str, *, abstained: bool) -> float:
    val = body.get(key)
    if not abstained:
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"Non-abstained saved model requires finite numeric {key!r}, got {val!r}")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Non-abstained saved model requires finite {key!r}, got {val!r}")
        return fv
    return _opt_float_dec(val, default_nan=True)


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_archive_digest(
    *,
    format_version: str,
    state_sha256: str,
    arrays_sha256: str,
    lgb_models_sha256: str,
) -> str:
    return _canonical_json_sha256(
        {
            "arrays_sha256": arrays_sha256,
            "format_version": format_version,
            "lgb_models_sha256": lgb_models_sha256,
            "state_sha256": state_sha256,
        }
    )


def _check_exact_keys(
    obj: Mapping[str, Any],
    allowed: frozenset[str],
    ctx: str,
    *,
    required: frozenset[str] | None = None,
) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{ctx} must be a JSON object, got {type(obj).__name__}")
    keys = set(obj.keys())
    extra = sorted(keys - allowed)
    if extra:
        raise ValueError(f"Unexpected key(s) in {ctx}: {extra}")
    req = allowed if required is None else required
    missing = sorted(req - keys)
    if missing:
        raise ValueError(f"Missing required key(s) in {ctx}: {missing}")


def _as_bool(val: Any, ctx: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{ctx} must be a boolean, got {type(val).__name__} ({val!r})")
    return val


def _as_int(
    val: Any,
    ctx: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"{ctx} must be an integer, got {type(val).__name__} ({val!r})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{ctx} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{ctx} must be <= {max_val}, got {val}")
    return val


def _as_float(
    val: Any,
    ctx: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_pos: bool = False,
    strictly_lt_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx} must be a finite number, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{ctx} must be finite, got {val!r}")
    if strictly_pos and fv <= 0.0:
        raise ValueError(f"{ctx} must be > 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{ctx} must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strictly_lt_max and fv >= max_val:
            raise ValueError(f"{ctx} must be < {max_val}, got {fv}")
        if (not strictly_lt_max) and fv > max_val:
            raise ValueError(f"{ctx} must be <= {max_val}, got {fv}")
    return fv


def _as_str(val: Any, ctx: str, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{ctx} must be a string, got {type(val).__name__} ({val!r})")
    if non_empty and not val.strip():
        raise ValueError(f"{ctx} must be a non-empty string")
    return val


def _req_list_len(val: Any, expected_len: int, ctx: str) -> list[Any]:
    if not isinstance(val, list) or len(val) != expected_len:
        raise ValueError(f"{ctx} must be a {expected_len}-element list, got {val!r}")
    return val


def _req_bool(obj: Mapping[str, Any], key: str, ctx: str) -> bool:
    if key not in obj:
        raise ValueError(f"Missing required boolean {ctx}.{key}")
    val = obj[key]
    if type(val) is not bool:
        raise ValueError(f"{ctx}.{key} must be a boolean, got {type(val).__name__} ({val!r})")
    return val


def _req_int(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in obj:
        raise ValueError(f"Missing required integer {ctx}.{key}")
    val = obj[key]
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"{ctx}.{key} must be an integer, got {type(val).__name__} ({val!r})")
    if min_val is not None and val < min_val:
        raise ValueError(f"{ctx}.{key} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{ctx}.{key} must be <= {max_val}, got {val}")
    return val


def _opt_int(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if key not in obj:
        raise ValueError(f"Missing required field {ctx}.{key}")
    val = obj[key]
    if val is None:
        return None
    return _req_int(obj, key, ctx, min_val=min_val, max_val=max_val)


def _req_float(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_pos: bool = False,
    strictly_lt_max: bool = False,
) -> float:
    if key not in obj:
        raise ValueError(f"Missing required number {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{ctx}.{key} must be a finite number, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{ctx}.{key} must be finite, got {val!r}")
    if strictly_pos and fv <= 0.0:
        raise ValueError(f"{ctx}.{key} must be > 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{ctx}.{key} must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strictly_lt_max and fv >= max_val:
            raise ValueError(f"{ctx}.{key} must be < {max_val}, got {fv}")
        if (not strictly_lt_max) and fv > max_val:
            raise ValueError(f"{ctx}.{key} must be <= {max_val}, got {fv}")
    return fv


def _opt_float(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_pos: bool = False,
    strictly_lt_max: bool = False,
) -> float | None:
    if key not in obj:
        raise ValueError(f"Missing required field {ctx}.{key}")
    val = obj[key]
    if val is None:
        return None
    return _req_float(
        obj,
        key,
        ctx,
        min_val=min_val,
        max_val=max_val,
        strictly_pos=strictly_pos,
        strictly_lt_max=strictly_lt_max,
    )


def _req_str(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    non_empty: bool = False,
    allowed: frozenset[str] | None = None,
) -> str:
    if key not in obj:
        raise ValueError(f"Missing required string {ctx}.{key}")
    val = obj[key]
    if not isinstance(val, str):
        raise ValueError(f"{ctx}.{key} must be a string, got {type(val).__name__} ({val!r})")
    if non_empty and not val.strip():
        raise ValueError(f"{ctx}.{key} must be a non-empty string")
    if allowed is not None and val not in allowed:
        raise ValueError(f"Invalid {ctx}.{key}={val!r}; expected one of {sorted(allowed)}")
    return val


def _opt_str(
    obj: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    non_empty: bool = False,
) -> str | None:
    if key not in obj:
        raise ValueError(f"Missing required field {ctx}.{key}")
    val = obj[key]
    if val is None:
        return None
    return _req_str(obj, key, ctx, non_empty=non_empty)


def _req_sha256(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    s = _req_str(obj, key, ctx, non_empty=True)
    if _SHA256_RE.fullmatch(s) is None:
        raise ValueError(f"{ctx}.{key} must be a 64-char lowercase hex SHA-256 digest, got {s!r}")
    return s


def _opt_sha256(obj: Mapping[str, Any], key: str, ctx: str) -> str | None:
    if key not in obj:
        raise ValueError(f"Missing required field {ctx}.{key}")
    val = obj[key]
    if val is None:
        return None
    return _req_sha256(obj, key, ctx)


def _req_list(obj: Mapping[str, Any], key: str, ctx: str) -> list[Any]:
    if key not in obj:
        raise ValueError(f"Missing required list {ctx}.{key}")
    val = obj[key]
    if not isinstance(val, list):
        raise ValueError(f"{ctx}.{key} must be a list, got {type(val).__name__}")
    return val


def _req_dict(obj: Mapping[str, Any], key: str, ctx: str) -> dict[str, Any]:
    if key not in obj:
        raise ValueError(f"Missing required object {ctx}.{key}")
    val = obj[key]
    if not isinstance(val, dict):
        raise ValueError(f"{ctx}.{key} must be a JSON object, got {type(val).__name__}")
    return val


def _load_npz_strict(npz_bytes: bytes) -> dict[str, np.ndarray]:
    """Fail-closed internal NPZ validation: no duplicate/unsafe/non-.npy/object members."""
    if not zipfile.is_zipfile(io.BytesIO(npz_bytes)):
        raise ValueError("arrays.npz is not a valid zip-format NPZ archive")
    arrs: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(io.BytesIO(npz_bytes), mode="r") as npz_zf:
        infos = npz_zf.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("arrays.npz contains duplicate internal zip member entries")
        for info in infos:
            nm = info.filename
            if info.is_dir():
                raise ValueError(f"Directory entry rejected inside arrays.npz: {nm!r}")
            if "/" in nm or "\\" in nm or ".." in Path(nm).parts:
                raise ValueError(f"Unsafe internal path rejected inside arrays.npz: {nm!r}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink member rejected inside arrays.npz: {nm!r}")
            if _NPZ_MEMBER_RE.fullmatch(nm) is None:
                raise ValueError(f"Unexpected internal member rejected inside arrays.npz: {nm!r}")
            raw_npy = npz_zf.read(nm)
            arr = np.lib.format.read_array(io.BytesIO(raw_npy), allow_pickle=False)
            if arr.dtype == object or arr.dtype.hasobject:
                raise ValueError(f"Object-dtype array rejected inside arrays.npz: {nm!r}")
            arrs[nm[:-4]] = np.ascontiguousarray(arr)
    return arrs


def _min_newcombe_wilson_se_floor(n0: int, n1: int) -> float:
    """Exact provable lower bound on Newcombe-Wilson SE floor over all p0,p1 in [0,1] and n_eff_a <= n_a."""
    z = _Z_975_NW
    z2 = z * z

    def _arm_min_sq(n_arm: int) -> float:
        na = max(float(n_arm), 1.0)
        denom = na + z2
        return min((z2 / denom) ** 2, 0.5 * z2 / denom)

    return math.sqrt(0.5 * (_arm_min_sq(n0) + _arm_min_sq(n1))) / z


def _validate_projection_dict(
    d: Mapping[str, Any],
    ctx: str,
    *,
    expected_bounded: bool | None = None,
    expected_mode: str | None = None,
    expected_lo: float | None = None,
    expected_hi: float | None = None,
    allow_pre_bin_recal_arm1: bool = False,
) -> None:
    allowed_k = (
        (_ALLOWED_PROJECTION_KEYS | frozenset({"pre_bin_recal_arm1"}))
        if allow_pre_bin_recal_arm1
        else _ALLOWED_PROJECTION_KEYS
    )
    _check_exact_keys(d, allowed_k, ctx, required=_ALLOWED_PROJECTION_KEYS)
    mode = _req_str(d, "mode", ctx, allowed=_ALLOWED_PROJECTION_MODES)
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"{ctx}.mode={mode!r} inconsistent with expected mode {expected_mode!r}")
    is_b = _req_bool(d, "is_bounded", ctx)
    if expected_bounded is not None and is_b != expected_bounded:
        raise ValueError(f"{ctx}.is_bounded={is_b!r} contradicts state.is_bounded={expected_bounded!r}")
    lo = _req_float(d, "lo", ctx)
    hi = _req_float(d, "hi", ctx)
    if lo > hi or (is_b and lo >= hi):
        raise ValueError(f"{ctx} invalid bounds [lo={lo}, hi={hi}] (is_bounded={is_b})")
    if expected_lo is not None and abs(lo - expected_lo) > 1e-9:
        raise ValueError(f"{ctx}.lo ({lo}) inconsistent with expected {expected_lo}")
    if expected_hi is not None and abs(hi - expected_hi) > 1e-9:
        raise ValueError(f"{ctx}.hi ({hi}) inconsistent with expected {expected_hi}")
    psi0 = _req_float(d, "psi0", ctx)
    psi1 = _req_float(d, "psi1", ctx)
    lam0 = _req_float(d, "lam0", ctx)
    lam1 = _req_float(d, "lam1", ctx)
    lam_const = _req_float(d, "lam_const", ctx)
    tau_c = _req_float(d, "tau_c", ctx)
    upper_const = _req_float(d, "upper_const", ctx)
    shift_unbounded = _req_float(d, "shift_unbounded", ctx)
    lam_d = _req_float(d, "lam_d", ctx)
    _req_float(d, "logit_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True)
    flat = _req_bool(d, "flat", ctx)
    c0_ov = _opt_float(d, "c0_override", ctx)
    c1_ov = _opt_float(d, "c1_override", ctx)
    _opt_float(d, "residual_mid_center", ctx)
    pbr = d["pre_bin_recal"]
    if pbr is not None and not isinstance(pbr, dict):
        raise ValueError(f"{ctx}.pre_bin_recal must be an object or null")
    if "pre_bin_recal_arm1" in d:
        pbr1 = d["pre_bin_recal_arm1"]
        if not isinstance(pbr1, dict):
            raise ValueError(f"{ctx}.pre_bin_recal_arm1 must be a JSON object when present (omitted when None)")
        if pbr is None:
            raise ValueError(f"{ctx}.pre_bin_recal_arm1 requires non-null pre_bin_recal")
        if pbr.get("kind") != "logit_platt" or pbr1.get("kind") != "logit_platt":
            raise ValueError(
                f"{ctx}.pre_bin_recal_arm1 requires kind='logit_platt' on both pre_bin_recal and pre_bin_recal_arm1"
            )

    # Enforce coupled ProjectionParams dual/moment & unused-field invariants across all 4 modes
    if mode in ("constant_contrast_box", "midpoint_preserving"):
        if lam0 != 0.0 or lam1 != 0.0 or c0_ov is not None or c1_ov is not None:
            raise ValueError(f"{ctx} mode={mode!r} forbids non-default lam0/lam1/c0_override/c1_override")
        if mode == "constant_contrast_box":
            if flat or shift_unbounded != 0.0 or lam_d != 0.0:
                raise ValueError(f"{ctx} mode='constant_contrast_box' forbids non-default flat/shift_unbounded/lam_d")
        else:
            if flat and (shift_unbounded != 0.0 or lam_d != 0.0):
                raise ValueError(f"{ctx} flat midpoint_preserving projection forbids nonzero shift_unbounded/lam_d")
            if (not is_b) and lam_d != 0.0:
                raise ValueError(f"{ctx} unbounded midpoint_preserving projection forbids nonzero lam_d")
            if is_b and shift_unbounded != 0.0:
                raise ValueError(f"{ctx} bounded midpoint_preserving projection forbids nonzero shift_unbounded")
        if not is_b:
            exp_tau = psi1 - psi0
            if abs(tau_c - exp_tau) > 1e-9 * max(1.0, abs(psi0), abs(psi1)):
                raise ValueError(f"{ctx}.tau_c ({tau_c}) inconsistent with psi1 - psi0 ({exp_tau})")
            if abs(upper_const - hi) > 1e-9 * max(1.0, abs(hi)):
                raise ValueError(f"{ctx}.upper_const ({upper_const}) inconsistent with hi ({hi})")
        else:
            if not (lo - 1e-9 <= psi0 <= hi + 1e-9 and lo - 1e-9 <= psi1 <= hi + 1e-9):
                raise ValueError(f"{ctx} bounded psi0/psi1 ({psi0}, {psi1}) outside [{lo}, {hi}]")
            p0 = min(max(psi0, lo), hi)
            p1 = min(max(psi1, lo), hi)
            exp_tau = p1 - p0
            span = max(1.0, hi - lo)
            if abs(tau_c - exp_tau) > 1e-9 * span:
                raise ValueError(f"{ctx}.tau_c ({tau_c}) inconsistent with bounded psi1 - psi0 ({exp_tau})")
            gap = abs(tau_c)
            exp_upper = max(lo, hi - gap)
            if abs(upper_const - exp_upper) > 1e-9 * span or upper_const + gap > hi + 1e-12:
                raise ValueError(
                    f"{ctx}.upper_const ({upper_const}) inconsistent with bounded hi - |tau_c| ({exp_upper})"
                )
    elif mode == "logit_moment":
        if not is_b:
            raise ValueError(f"{ctx} mode='logit_moment' requires is_bounded=True")
        if abs(lo) > 1e-12 or abs(hi - 1.0) > 1e-12:
            raise ValueError(f"{ctx} mode='logit_moment' requires [lo, hi] == [0.0, 1.0], got [{lo}, {hi}]")
        if not (-1e-9 <= psi0 <= 1.0 + 1e-9 and -1e-9 <= psi1 <= 1.0 + 1e-9):
            raise ValueError(f"{ctx} logit_moment psi0/psi1 ({psi0}, {psi1}) outside [0, 1]")
        if lam_const != 0.0 or tau_c != 0.0 or abs(upper_const - 1.0) > 1e-12 or flat or shift_unbounded != 0.0 or lam_d != 0.0:
            raise ValueError(
                f"{ctx} mode='logit_moment' forbids non-default lam_const/tau_c/upper_const/flat/shift_unbounded/lam_d"
            )
        for arm_lbl, psi_a, lam_a, c_ov in (("0", psi0, lam0, c0_ov), ("1", psi1, lam1, c1_ov)):
            t_a = min(max(psi_a, 0.0), 1.0)
            if t_a <= 1e-15:
                if c_ov != 0.0 or lam_a != 0.0:
                    raise ValueError(
                        f"{ctx} logit_moment boundary psi{arm_lbl}={psi_a} requires "
                        f"c{arm_lbl}_override == 0.0 and lam{arm_lbl} == 0.0, got "
                        f"c{arm_lbl}_override={c_ov!r}, lam{arm_lbl}={lam_a}"
                    )
            elif t_a >= 1.0 - 1e-15:
                if c_ov != 1.0 or lam_a != 0.0:
                    raise ValueError(
                        f"{ctx} logit_moment boundary psi{arm_lbl}={psi_a} requires "
                        f"c{arm_lbl}_override == 1.0 and lam{arm_lbl} == 0.0, got "
                        f"c{arm_lbl}_override={c_ov!r}, lam{arm_lbl}={lam_a}"
                    )
            elif c_ov is not None:
                raise ValueError(
                    f"{ctx}.c{arm_lbl}_override ({c_ov}) is forbidden for interior psi{arm_lbl} ({psi_a}); "
                    "only boundary overrides {0.0, 1.0} with lam == 0.0 are valid"
                )
    elif mode == "joint_box":
        if c0_ov is not None or c1_ov is not None or lam_const != 0.0 or tau_c != 0.0 or abs(upper_const - 1.0) > 1e-12 or flat or shift_unbounded != 0.0 or lam_d != 0.0:
            raise ValueError(
                f"{ctx} mode='joint_box' forbids non-default c0_override/c1_override/lam_const/tau_c/upper_const/flat/shift_unbounded/lam_d"
            )
        if is_b and not (lo - 1e-9 <= psi0 <= hi + 1e-9 and lo - 1e-9 <= psi1 <= hi + 1e-9):
            raise ValueError(f"{ctx} joint_box bounded psi0/psi1 ({psi0}, {psi1}) outside [{lo}, {hi}]")


def _validate_encoder_prov_dict(d: Mapping[str, Any], ctx: str, *, expected_role: str) -> None:
    _check_exact_keys(d, _ALLOWED_ENCODER_PROV_KEYS, ctx)
    _req_bool(d, "active", ctx)
    role = _req_str(d, "role", ctx, non_empty=True)
    if role != expected_role:
        raise ValueError(f"{ctx}.role={role!r}, expected {expected_role!r}")
    _opt_str(d, "model_path", ctx, non_empty=True)
    _opt_sha256(d, "weights_sha256", ctx)
    _opt_sha256(d, "tokenizer_bundle_sha256", ctx)
    _opt_sha256(d, "tokenizer_json_sha256", ctx)
    _opt_str(d, "pooling", ctx, non_empty=True)
    _opt_int(d, "max_length", ctx, min_val=1)
    _opt_int(d, "chunk_overlap", ctx, min_val=0)
    _req_bool(d, "external_custom", ctx)


_ESTIMATOR_CFG_BOOL_KEYS = frozenset(
    {
        "use_neural_text",
        "use_neural_numeric",
        "exclude_cadence",
        "use_neural_mil",
        "mil_replace_note_embedder",
        "num_km_enable_anisotropy_centering",
        "num_km_preserve_nominal_thresholds",
        "use_centered_tensor",
        "use_mkl_signed_interactions",
        "use_sparse_effect",
        "use_sparse_prior",
        "use_sparse_propensity",
        "use_residual_midpoint",
        "use_joint_support",
        "use_phrase_adjustment",
        "use_phrase_balance",
        "use_phrase_transport",
        "use_followup_support",
        "encounter_rich_features",
        "use_wide_screen",
        "use_cross_modal_riesz",
        "use_feasibility_gates",
        "use_stratified_bounds",
        "use_arm_calibration",
        "use_modality_presence",
        "use_long_note_pos_pooling",
        "use_copy_forward_dedup",
        "use_paraphrase_numkm",
        "use_r9_nonlinear_screen",
        "use_r10_xmodal_bilin",
        "use_r10_scale_aware_numkm",
        "use_r10_logit_dina_cate",
        "use_r10_iv_gate_i3",
        "use_r10_followup_wall",
        "use_r10_min_complement_mass",
        "use_r10_small_n_rmst",
        "use_r10_cate_family_eb",
        "use_r10_bin_logodds_cal",
        "use_r10_prop_null_cand",
        "use_r11_xmodal_k5_riesz",
        "use_r11_ate_breadth_guard",
        "use_r11_hier_numkm",
        "use_r11_followup_wall_sharp",
        "use_r11_positivity_wall_sharp",
        "use_r11_arm_calibration",
    }
)
_ESTIMATOR_CFG_INT_KEYS = frozenset(
    {
        "n_folds",
        "rmst_n_bins",
        "cf_trees",
        "num_km_max_clusters",
        "cate_gate_bonferroni",
        "n_fold_jobs",
        "note_max_length",
        "note_max_chunks_per_note",
        "note_chunk_overlap",
        "mil_repr_dim",
        "mil_inner_folds",
        "mil_max_chunks_per_patient",
        "mil_top_k_chunks",
        "mil_unfreeze_layers",
        "mil_max_epochs_tier1",
        "mil_max_epochs_tier2",
    }
)
_ESTIMATOR_CFG_FLOAT_KEYS = frozenset(
    {
        "oof_gate_level",
        "num_km_sim_threshold",
        "arms_ok_z",
    }
)
_ESTIMATOR_CFG_OPT_FLOAT_KEYS = frozenset({"oof_select_z_margin"})
_ESTIMATOR_CFG_STR_KEYS = frozenset(
    {
        "neural_device",
        "note_pooling",
        "note_chunk_pooling",
        "note_patient_pooling",
        "mil_mode",
        "mil_integration_mode",
    }
)
_ESTIMATOR_CFG_OPT_STR_KEYS = frozenset({"encounter_mode", "mil_model_path"})


_BASE_CFG_KEYS: frozenset[str] = frozenset(
    {"n_folds", "use_neural_text", "neural_device", "rmst_n_bins", "oof_select_z_margin"}
)
_V3_CFG_KEYS: frozenset[str] = _BASE_CFG_KEYS | frozenset({"cf_trees"})
_V31_CFG_KEYS: frozenset[str] = _V3_CFG_KEYS | frozenset({"oof_gate_level"})
_V32_CFG_KEYS: frozenset[str] = _V31_CFG_KEYS | frozenset(
    {"use_neural_numeric", "num_km_max_clusters", "num_km_sim_threshold", "cate_gate_bonferroni"}
)
_V33_CFG_KEYS: frozenset[str] = _V32_CFG_KEYS | frozenset({"exclude_cadence", "n_fold_jobs"})
_V35_CFG_KEYS: frozenset[str] = _V33_CFG_KEYS | frozenset(
    {
        "note_pooling",
        "note_chunk_pooling",
        "note_patient_pooling",
        "note_max_length",
        "note_max_chunks_per_note",
        "note_chunk_overlap",
        "use_neural_mil",
        "mil_mode",
        "mil_model_path",
        "mil_integration_mode",
        "mil_repr_dim",
        "mil_replace_note_embedder",
        "mil_inner_folds",
        "mil_max_chunks_per_patient",
        "mil_top_k_chunks",
        "mil_unfreeze_layers",
        "mil_max_epochs_tier1",
        "mil_max_epochs_tier2",
        "num_km_enable_anisotropy_centering",
        "num_km_preserve_nominal_thresholds",
        "arms_ok_z",
        "use_centered_tensor",
        "use_mkl_signed_interactions",
        "use_sparse_effect",
        "use_sparse_prior",
        "use_sparse_propensity",
        "use_residual_midpoint",
        "use_joint_support",
        "use_phrase_adjustment",
        "use_phrase_balance",
        "use_phrase_transport",
        "use_followup_support",
        "encounter_mode",
        "encounter_rich_features",
        "use_wide_screen",
        "use_cross_modal_riesz",
        "use_feasibility_gates",
        "use_stratified_bounds",
        "use_arm_calibration",
        "use_modality_presence",
        "use_long_note_pos_pooling",
        "use_copy_forward_dedup",
        "use_paraphrase_numkm",
        "use_r9_nonlinear_screen",
        "use_r10_xmodal_bilin",
        "use_r10_scale_aware_numkm",
        "use_r10_logit_dina_cate",
        "use_r10_iv_gate_i3",
        "use_r10_followup_wall",
        "use_r10_min_complement_mass",
        "use_r10_small_n_rmst",
        "use_r10_cate_family_eb",
        "use_r10_bin_logodds_cal",
        "use_r10_prop_null_cand",
    }
)
_OPTIONAL_V35_CFG_KEYS: frozenset[str] = frozenset(
    {
        "use_r11_xmodal_k5_riesz",
        "use_r11_ate_breadth_guard",
        "use_r11_hier_numkm",
        "use_r11_followup_wall_sharp",
        "use_r11_positivity_wall_sharp",
        "use_r11_arm_calibration",
    }
)
_REQUIRED_CFG_KEYS_BY_CLASS: dict[str, frozenset[str]] = {
    "NestedSmallBaseline": _BASE_CFG_KEYS,
    "UnifiedCausalPipelineV3": _V3_CFG_KEYS,
    "UnifiedCausalPipelineV31": _V31_CFG_KEYS,
    "UnifiedCausalPipelineV32": _V32_CFG_KEYS,
    "UnifiedCausalPipelineV33": _V33_CFG_KEYS,
    "UnifiedCausalPipelineV34": _V33_CFG_KEYS,
    "UnifiedCausalPipelineV35": _V35_CFG_KEYS,
}
_OPTIONAL_CFG_KEYS_BY_CLASS: dict[str, frozenset[str]] = {
    "UnifiedCausalPipelineV35": _OPTIONAL_V35_CFG_KEYS,
}


def _validate_estimator_config(est_cls: str, est_cfg: Mapping[str, Any]) -> None:
    """Enforce exact class-versioned estimator_config schema, types, value domains, & flag rules."""
    ctx = "manifest.state.estimator_config"
    req_keys = _REQUIRED_CFG_KEYS_BY_CLASS[est_cls]
    opt_keys = _OPTIONAL_CFG_KEYS_BY_CLASS.get(est_cls, frozenset())
    allowed_keys = req_keys | opt_keys
    if not all(isinstance(k, str) for k in est_cfg.keys()):
        raise ValueError(f"{ctx} keys must be strings")
    cfg_keys = set(est_cfg.keys())
    disallowed = sorted(cfg_keys - allowed_keys)
    if disallowed:
        raise ValueError(f"Disallowed estimator_config keys for {est_cls}: {disallowed}")
    missing = sorted(req_keys - cfg_keys)
    if missing:
        raise ValueError(f"Missing required estimator_config keys for {est_cls}: {missing}")

    for k, v in est_cfg.items():
        if k in _ESTIMATOR_CFG_BOOL_KEYS:
            if type(v) is not bool:
                raise ValueError(f"{ctx}.{k} must be a boolean, got {type(v).__name__} ({v!r})")
        elif k in _ESTIMATOR_CFG_INT_KEYS:
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"{ctx}.{k} must be an integer, got {type(v).__name__} ({v!r})")
        elif k in _ESTIMATOR_CFG_FLOAT_KEYS:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{ctx}.{k} must be a finite number, got {type(v).__name__} ({v!r})")
        elif k in _ESTIMATOR_CFG_OPT_FLOAT_KEYS:
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))):
                raise ValueError(f"{ctx}.{k} must be a finite number or null, got {type(v).__name__} ({v!r})")
        elif k in _ESTIMATOR_CFG_STR_KEYS:
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{ctx}.{k} must be a non-empty string, got {type(v).__name__} ({v!r})")
        elif k in _ESTIMATOR_CFG_OPT_STR_KEYS:
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise ValueError(f"{ctx}.{k} must be a non-empty string or null, got {type(v).__name__} ({v!r})")
        else:
            raise ValueError(f"Disallowed estimator_config keys for {est_cls}: [{k!r}]")

    for exp_flag in _UNSUPPORTED_EXPERIMENTAL_FLAGS:
        if est_cfg.get(exp_flag) is True:
            raise ValueError(f"Saved model config enables unsupported experimental flag {exp_flag}=True")

    if est_cfg["n_folds"] < 2:
        raise ValueError(f"{ctx}.n_folds must be >= 2, got {est_cfg['n_folds']}")
    if est_cfg["rmst_n_bins"] < 1:
        raise ValueError(f"{ctx}.rmst_n_bins must be >= 1, got {est_cfg['rmst_n_bins']}")
    if est_cls in ("NestedSmallBaseline", "UnifiedCausalPipelineV3") and est_cfg["oof_select_z_margin"] is None:
        raise ValueError(f"{ctx}.oof_select_z_margin must be finite (non-null) for {est_cls}")
    if "cf_trees" in est_cfg and est_cfg["cf_trees"] < 1:
        raise ValueError(f"{ctx}.cf_trees must be >= 1, got {est_cfg['cf_trees']}")
    if "oof_gate_level" in est_cfg and not (0.0 < float(est_cfg["oof_gate_level"]) < 0.5):
        raise ValueError(f"{ctx}.oof_gate_level must lie in (0, 0.5), got {est_cfg['oof_gate_level']}")
    if "num_km_max_clusters" in est_cfg and est_cfg["num_km_max_clusters"] < 1:
        raise ValueError(f"{ctx}.num_km_max_clusters must be >= 1, got {est_cfg['num_km_max_clusters']}")
    if "num_km_sim_threshold" in est_cfg and not (-1.0 <= float(est_cfg["num_km_sim_threshold"]) <= 1.0):
        raise ValueError(f"{ctx}.num_km_sim_threshold must lie in [-1, 1], got {est_cfg['num_km_sim_threshold']}")
    if "cate_gate_bonferroni" in est_cfg and est_cfg["cate_gate_bonferroni"] < 1:
        raise ValueError(f"{ctx}.cate_gate_bonferroni must be >= 1, got {est_cfg['cate_gate_bonferroni']}")
    if "n_fold_jobs" in est_cfg and est_cfg["n_fold_jobs"] < 1:
        raise ValueError(f"{ctx}.n_fold_jobs must be >= 1, got {est_cfg['n_fold_jobs']}")
    if est_cls == "UnifiedCausalPipelineV35":
        if est_cfg["note_max_length"] < 32:
            raise ValueError(f"{ctx}.note_max_length must be >= 32, got {est_cfg['note_max_length']}")
        if est_cfg["note_max_chunks_per_note"] < 1:
            raise ValueError(f"{ctx}.note_max_chunks_per_note must be >= 1")
        if est_cfg["note_chunk_overlap"] < 0:
            raise ValueError(f"{ctx}.note_chunk_overlap must be >= 0")
        if est_cfg["mil_integration_mode"] not in _ALLOWED_MIL_INTEGRATION_MODES:
            raise ValueError(f"Invalid {ctx}.mil_integration_mode={est_cfg['mil_integration_mode']!r}")
        if not (0 <= est_cfg["mil_repr_dim"] <= 6):
            raise ValueError(f"{ctx}.mil_repr_dim must lie in [0, 6], got {est_cfg['mil_repr_dim']}")
        for mk in (
            "mil_inner_folds",
            "mil_max_chunks_per_patient",
            "mil_top_k_chunks",
            "mil_max_epochs_tier1",
            "mil_max_epochs_tier2",
        ):
            if est_cfg[mk] < 1:
                raise ValueError(f"{ctx}.{mk} must be >= 1, got {est_cfg[mk]}")
        if est_cfg["mil_unfreeze_layers"] < 0:
            raise ValueError(f"{ctx}.mil_unfreeze_layers must be >= 0")
        if float(est_cfg["arms_ok_z"]) < 0.0:
            raise ValueError(f"{ctx}.arms_ok_z must be >= 0, got {est_cfg['arms_ok_z']}")
        enc_m = est_cfg["encounter_mode"]
        if enc_m is not None and enc_m not in ENCOUNTER_MODES:
            raise ValueError(f"Invalid {ctx}.encounter_mode={enc_m!r}")
        if est_cfg["exclude_cadence"] and enc_m not in (None, "off"):
            raise ValueError(f"{ctx}.exclude_cadence=True conflicts with encounter_mode={enc_m!r}")


def _validate_saved_state_schema(body: Mapping[str, Any]) -> None:
    """Validate complete saved-state schema, cross-field invariants, and coupled inferential consistency."""
    _check_exact_keys(body, _ALLOWED_STATE_KEYS, "manifest.state")

    est_cls = _req_str(body, "estimator_class", "manifest.state", non_empty=True)
    if est_cls not in _ALLOWED_ESTIMATOR_CLASSES:
        raise ValueError(f"Disallowed or unknown saved estimator_class: {est_cls!r}")
    _req_str(body, "method_name", "manifest.state", non_empty=True)
    est_cfg = _req_dict(body, "estimator_config", "manifest.state")
    _validate_estimator_config(est_cls, est_cfg)

    exp_v32 = est_cls in {
        "UnifiedCausalPipelineV32",
        "UnifiedCausalPipelineV33",
        "UnifiedCausalPipelineV34",
        "UnifiedCausalPipelineV35",
    }
    exp_v33 = est_cls in {
        "UnifiedCausalPipelineV33",
        "UnifiedCausalPipelineV34",
        "UnifiedCausalPipelineV35",
    }
    exp_v34 = est_cls in {"UnifiedCausalPipelineV34", "UnifiedCausalPipelineV35"}
    exp_v35 = est_cls == "UnifiedCausalPipelineV35"

    outcome_type = _req_str(body, "outcome_type", "manifest.state", allowed=_ALLOWED_OUTCOME_TYPES)
    rmst_horizon = _opt_float(body, "rmst_horizon", "manifest.state", strictly_pos=True)
    if outcome_type == "rmst":
        if rmst_horizon is None:
            raise ValueError("manifest.state.rmst_horizon is required and must be > 0 for RMST models")
    elif rmst_horizon is not None:
        raise ValueError(f"manifest.state.rmst_horizon must be null for outcome_type={outcome_type!r}")

    _req_str(body, "modality", "manifest.state", non_empty=True)
    d_manual = _req_int(body, "d_manual", "manifest.state", min_val=0)
    has_manual = _req_bool(body, "has_manual", "manifest.state")
    has_histories = _req_bool(body, "has_histories", "manifest.state")
    if (not has_manual) and d_manual != 0:
        raise ValueError(f"manifest.state.d_manual must be 0 when has_manual=False, got {d_manual}")
    if (not has_manual) and (not has_histories):
        raise ValueError("manifest.state must enable at least one of has_manual or has_histories")
    man_names = _req_list(body, "manual_feature_names", "manifest.state")
    if not all(isinstance(s, str) for s in man_names):
        raise ValueError("manifest.state.manual_feature_names must contain only strings")
    if len(man_names) not in (0, d_manual):
        raise ValueError(
            f"manifest.state.manual_feature_names length ({len(man_names)}) inconsistent with d_manual={d_manual}"
        )

    _req_str(body, "study_id", "manifest.state")
    _req_int(body, "seed", "manifest.state")
    for bkey in (
        "exclude_cadence",
        "use_copy_forward_dedup",
        "use_neural_numeric",
        "r9_num_syntax",
        "v34_hardened",
        "v35_enhanced",
        "use_feasibility_gates",
    ):
        _req_bool(body, bkey, "manifest.state")

    # Cross-check state flags against estimator_class & estimator_config
    if body["v35_enhanced"] != exp_v35:
        raise ValueError(
            f"manifest.state.v35_enhanced={body['v35_enhanced']!r} contradicts estimator_class={est_cls!r}"
        )
    if body["v34_hardened"] != exp_v34:
        raise ValueError(
            f"manifest.state.v34_hardened={body['v34_hardened']!r} contradicts estimator_class={est_cls!r}"
        )
    exp_feas = bool(est_cfg["use_feasibility_gates"]) if exp_v35 else False
    if body["use_feasibility_gates"] != exp_feas:
        raise ValueError(
            f"manifest.state.use_feasibility_gates={body['use_feasibility_gates']!r} contradicts "
            f"estimator_config.use_feasibility_gates={exp_feas!r}"
        )
    exp_cf_dedup = bool(est_cfg["use_copy_forward_dedup"]) if exp_v35 else False
    if body["use_copy_forward_dedup"] != exp_cf_dedup:
        raise ValueError(
            f"manifest.state.use_copy_forward_dedup={body['use_copy_forward_dedup']!r} contradicts estimator_config"
        )
    exp_excl_cad = bool(est_cfg["exclude_cadence"]) if exp_v33 else False
    if body["exclude_cadence"] != exp_excl_cad:
        raise ValueError(
            f"manifest.state.exclude_cadence={body['exclude_cadence']!r} contradicts estimator_config"
        )
    exp_num_nn = bool(est_cfg["use_neural_numeric"]) if exp_v32 else False
    if body["use_neural_numeric"] != exp_num_nn:
        raise ValueError(
            f"manifest.state.use_neural_numeric={body['use_neural_numeric']!r} contradicts estimator_config"
        )
    exp_r9_num = (
        bool(
            est_cfg["use_copy_forward_dedup"]
            or est_cfg["use_paraphrase_numkm"]
            or est_cfg["use_r10_scale_aware_numkm"]
            or bool(est_cfg.get("use_r11_hier_numkm", False))
        )
        if exp_v35
        else False
    )
    if body["r9_num_syntax"] != exp_r9_num:
        raise ValueError(
            f"manifest.state.r9_num_syntax={body['r9_num_syntax']!r} contradicts estimator_config ({exp_r9_num!r})"
        )

    is_bounded = _req_bool(body, "is_bounded", "manifest.state")
    exp_bounded = outcome_type in ("binary", "rmst")
    if is_bounded != exp_bounded:
        raise ValueError(
            f"manifest.state.is_bounded={is_bounded!r} inconsistent with outcome_type={outcome_type!r}"
        )

    abstained = _req_bool(body, "abstained", "manifest.state")
    abstention_reason = _opt_str(body, "abstention_reason", "manifest.state", non_empty=True)
    cate_abstained = _req_bool(body, "cate_abstained", "manifest.state")
    cate_abstention_reason = _opt_str(body, "cate_abstention_reason", "manifest.state", non_empty=True)
    selected_alpha = _req_float(body, "selected_alpha", "manifest.state", min_val=0.0, max_val=1.0)
    gamma_bag_deploy = _req_float(body, "gamma_bag_deploy", "manifest.state", min_val=0.0)
    out_scale = _req_float(body, "out_scale", "manifest.state", strictly_pos=True)
    eta_clip_eff = _req_float(
        body, "eta_clip_eff", "manifest.state", strictly_pos=True, max_val=0.5, strictly_lt_max=True
    )
    pi_hat_const = _req_float(body, "pi_hat_const", "manifest.state", min_val=0.0, max_val=1.0)

    if outcome_type == "binary" and abs(out_scale - 1.0) > 1e-12:
        raise ValueError(f"Binary saved model must have out_scale == 1.0, got {out_scale}")
    if outcome_type == "rmst" and rmst_horizon is not None:
        if abs(out_scale - rmst_horizon) > 1e-9 * max(1.0, rmst_horizon):
            raise ValueError(
                f"RMST saved model out_scale ({out_scale}) must match rmst_horizon ({rmst_horizon})"
            )

    if abstained:
        if abstention_reason is None:
            raise ValueError("Abstained saved model requires non-empty abstention_reason")
        if not cate_abstained:
            raise ValueError("Abstained saved model must have cate_abstained=True")
        if selected_alpha != 0.0:
            raise ValueError(f"Abstained saved model must have selected_alpha == 0.0, got {selected_alpha}")
    else:
        if abstention_reason is not None:
            raise ValueError(f"Non-abstained saved model must have abstention_reason=None, got {abstention_reason!r}")
        if cate_abstained != (selected_alpha <= 0.0):
            raise ValueError(
                f"Non-abstained saved model cate_abstained={cate_abstained!r} inconsistent with "
                f"selected_alpha={selected_alpha}"
            )
        if cate_abstained and cate_abstention_reason is None:
            raise ValueError("cate_abstained=True requires non-empty cate_abstention_reason")
        if (not cate_abstained) and cate_abstention_reason is not None:
            raise ValueError("cate_abstained=False requires cate_abstention_reason=None")

    # Validate sub-object schemas strictly
    _validate_encoder_prov_dict(
        _req_dict(body, "note_encoder_prov", "manifest.state"), "manifest.state.note_encoder_prov", expected_role="note"
    )
    _validate_encoder_prov_dict(
        _req_dict(body, "numeric_encoder_prov", "manifest.state"),
        "manifest.state.numeric_encoder_prov",
        expected_role="numeric",
    )

    cs_d = _req_dict(body, "capture_shift_spec", "manifest.state")
    _check_exact_keys(cs_d, _ALLOWED_CAPTURE_SHIFT_KEYS, "manifest.state.capture_shift_spec")
    cs_active = _req_bool(cs_d, "active", "manifest.state.capture_shift_spec")
    cs_n_ctx = _req_int(cs_d, "n_ctx", "manifest.state.capture_shift_spec", min_val=0)
    cs_counts = _req_list(cs_d, "ctx_stream_state_counts", "manifest.state.capture_shift_spec")
    for idx_s, item_s in enumerate(cs_counts):
        if not isinstance(item_s, dict):
            raise ValueError(f"capture_shift_spec.ctx_stream_state_counts[{idx_s}] must be an object")
        for sk, sv in item_s.items():
            if not isinstance(sk, str) or not isinstance(sv, int) or isinstance(sv, bool) or sv < 0:
                raise ValueError(f"Invalid capture_shift_spec count entry ({sk!r}: {sv!r})")
    cs_joint = _req_list(cs_d, "ctx_joint_states", "manifest.state.capture_shift_spec")
    for idx_j, item_j in enumerate(cs_joint):
        if not isinstance(item_j, list) or not all(isinstance(x, str) for x in item_j):
            raise ValueError(f"capture_shift_spec.ctx_joint_states[{idx_j}] must be a list of strings")
    if cs_active:
        if not (exp_v35 and est_cfg["use_modality_presence"]):
            raise ValueError("capture_shift_spec.active=True contradicts estimator_config.use_modality_presence")
        if cs_n_ctx < 1:
            raise ValueError(f"capture_shift_spec.n_ctx must be >= 1 when active, got {cs_n_ctx}")
        if len(cs_counts) != 6:
            raise ValueError(f"capture_shift_spec.ctx_stream_state_counts must have 6 streams, got {len(cs_counts)}")

    ef_d = _req_dict(body, "encounter_feed_spec", "manifest.state")
    _check_exact_keys(ef_d, _ALLOWED_ENCOUNTER_FEED_KEYS, "manifest.state.encounter_feed_spec")
    ef_mode = _req_str(ef_d, "encounter_mode", "manifest.state.encounter_feed_spec", allowed=ENCOUNTER_MODES)
    exp_enc_mode = (est_cfg["encounter_mode"] or "off") if exp_v35 else "off"
    if ef_mode != exp_enc_mode:
        raise ValueError(
            f"encounter_feed_spec.encounter_mode={ef_mode!r} contradicts estimator_config ({exp_enc_mode!r})"
        )
    ef_has = _req_list(ef_d, "ctx_seen_has_enc", "manifest.state.encounter_feed_spec")
    ef_pop = _req_list(ef_d, "ctx_seen_populated", "manifest.state.encounter_feed_spec")
    if not all(type(x) is bool for x in ef_has) or not all(type(x) is bool for x in ef_pop):
        raise ValueError("encounter_feed_spec ctx_seen lists must contain only booleans")
    if len(ef_has) != len(ef_pop):
        raise ValueError("encounter_feed_spec.ctx_seen_has_enc and ctx_seen_populated lengths must match")

    rf_d = _req_dict(body, "rmst_followup_spec", "manifest.state")
    _check_exact_keys(rf_d, _ALLOWED_RMST_FOLLOWUP_KEYS, "manifest.state.rmst_followup_spec")
    for rk in ("active", "marginal_failed", "conditional_failed"):
        _req_bool(rf_d, rk, "manifest.state.rmst_followup_spec")
    if outcome_type != "rmst" and rf_d["active"]:
        raise ValueError(f"rmst_followup_spec.active=True invalid for outcome_type={outcome_type!r}")
    for rk in ("failed_prespecified_strata", "seen_prespecified_strata"):
        rlist = _req_list(rf_d, rk, "manifest.state.rmst_followup_spec")
        if not all(isinstance(x, str) for x in rlist):
            raise ValueError(f"rmst_followup_spec.{rk} must contain only strings")
    _req_list(rf_d, "failed_manual_rules", "manifest.state.rmst_followup_spec")
    if rf_d["followup_screen_spec"] is not None and not isinstance(rf_d["followup_screen_spec"], dict):
        raise ValueError("rmst_followup_spec.followup_screen_spec must be an object or null")
    _req_list(rf_d, "followup_tnum_specs", "manifest.state.rmst_followup_spec")

    ps_d = _req_dict(body, "positivity_spec", "manifest.state")
    _check_exact_keys(ps_d, _ALLOWED_POSITIVITY_KEYS, "manifest.state.positivity_spec")
    for pk in ("active", "v35_enhanced", "use_feas_gates", "force_regime_a"):
        _req_bool(ps_d, pk, "manifest.state.positivity_spec")
    ps_eta = _req_float(
        ps_d, "eta_clip_eff", "manifest.state.positivity_spec", strictly_pos=True, max_val=0.5, strictly_lt_max=True
    )
    ps_hi = _opt_float(ps_d, "pos_q_thr_hi", "manifest.state.positivity_spec", min_val=0.0, max_val=1.0)
    ps_lo = _opt_float(ps_d, "pos_q_thr_lo", "manifest.state.positivity_spec", min_val=0.0, max_val=1.0)
    if ps_lo is not None and ps_hi is not None and ps_lo > ps_hi:
        raise ValueError(f"positivity_spec.pos_q_thr_lo ({ps_lo}) > pos_q_thr_hi ({ps_hi})")
    if ps_d["active"]:
        if ps_d["v35_enhanced"] != exp_v35:
            raise ValueError(
                f"positivity_spec.v35_enhanced={ps_d['v35_enhanced']!r} contradicts state.v35_enhanced={exp_v35!r}"
            )
        if ps_d["use_feas_gates"] != exp_feas:
            raise ValueError(
                f"positivity_spec.use_feas_gates={ps_d['use_feas_gates']!r} contradicts state.use_feasibility_gates={exp_feas!r}"
            )
        if abs(ps_eta - eta_clip_eff) > 1e-12:
            raise ValueError(
                f"positivity_spec.eta_clip_eff ({ps_eta}) contradicts state.eta_clip_eff ({eta_clip_eff})"
            )
    if ps_d["prespecified_both_arms"] is not None:
        pba = _req_list(ps_d, "prespecified_both_arms", "manifest.state.positivity_spec")
        if not all(isinstance(x, str) for x in pba):
            raise ValueError("positivity_spec.prespecified_both_arms must contain only strings")
    _req_list(ps_d, "detected_discrete_cell_specs", "manifest.state.positivity_spec")
    _req_dict(ps_d, "direct_col_maps", "manifest.state.positivity_spec")
    oof_rules_m = _req_list(ps_d, "oof_tree_rules", "manifest.state.positivity_spec")
    for ri, r_m in enumerate(oof_rules_m):
        r_m_ctx = f"manifest.state.positivity_spec.oof_tree_rules[{ri}]"
        if not isinstance(r_m, dict):
            raise ValueError(f"{r_m_ctx} must be a JSON object")
        rf_l = _req_list(r_m, "forests", r_m_ctx)
        rs_l = _req_list(r_m, "sel_cols", r_m_ctx)
        ro_l = _req_list(r_m, "otsu_thrs", r_m_ctx)
        rt_l = _req_list(r_m, "target_lids", r_m_ctx)
        if not (len(rs_l) == len(rf_l) and len(ro_l) == len(rf_l) and len(rt_l) == len(rf_l)):
            raise ValueError(
                f"{r_m_ctx} parallel lists must have equal lengths, got "
                f"forests={len(rf_l)}, sel_cols={len(rs_l)}, otsu_thrs={len(ro_l)}, target_lids={len(rt_l)}"
            )
        _req_str(r_m, "keep_pos_mask", r_m_ctx, non_empty=True)
    tok_l = _req_list(ps_d, "detected_lexical_tokens", "manifest.state.positivity_spec")
    if not all(isinstance(x, str) for x in tok_l):
        raise ValueError("positivity_spec.detected_lexical_tokens must contain only strings")
    _req_list(ps_d, "empty_pair_rules", "manifest.state.positivity_spec")
    if ps_d["encounter_support_map"] is not None and not isinstance(ps_d["encounter_support_map"], dict):
        raise ValueError("positivity_spec.encounter_support_map must be an object or null")
    _req_list(ps_d, "joint_univariate_rules", "manifest.state.positivity_spec")
    _req_list(ps_d, "joint_lexical_rules", "manifest.state.positivity_spec")

    extra = _req_dict(body, "base_extra_template", "manifest.state")
    if not all(isinstance(k, str) for k in extra.keys()):
        raise ValueError("manifest.state.base_extra_template keys must be strings")
    forbidden_extra = sorted(set(extra.keys()) & _STRIP_TOP_EXTRA_DROP)
    if forbidden_extra:
        raise ValueError(f"Forbidden stripped keys present in base_extra_template: {forbidden_extra}")
    for nk in _STRIP_TOP_EXTRA_NONE:
        if nk in extra and extra[nk] is not None:
            raise ValueError(f"base_extra_template.{nk} must be null on disk, got {type(extra[nk]).__name__}")

    if "exclude_cadence" in extra:
        ex_cad = _req_bool(extra, "exclude_cadence", "manifest.state.base_extra_template")
        if ex_cad != body["exclude_cadence"]:
            raise ValueError(
                f"base_extra_template.exclude_cadence={ex_cad!r} contradicts state.exclude_cadence={body['exclude_cadence']!r}"
            )
    if exp_feas:
        if not isinstance(extra.get("feasibility"), dict):
            raise ValueError("use_feasibility_gates=True requires dict base_extra_template.feasibility")
    elif "feasibility" in extra:
        raise ValueError("use_feasibility_gates=False contradicts presence of base_extra_template.feasibility")

    if "point_estimate_withheld" in extra and type(extra["point_estimate_withheld"]) is not bool:
        raise ValueError(
            f"base_extra_template.point_estimate_withheld must be a boolean, got {extra['point_estimate_withheld']!r}"
        )

    # Validate stage4_projection (including exact class/config-determined mode & bounds!)
    s4_d = body["stage4_projection"]
    if not abstained:
        if not isinstance(s4_d, dict):
            raise ValueError("Non-abstained saved model requires non-null stage4_projection object")
        use_arm_cal = bool(est_cfg["use_arm_calibration"]) if exp_v35 else False
        use_r10_bin_cal = bool(est_cfg["use_r10_bin_logodds_cal"]) if exp_v35 else False
        if exp_v35 and selected_alpha <= 0.0:
            exp_p4_mode, exp_p4_lo, exp_p4_hi = "constant_contrast_box", 0.0, 1.0
        elif use_arm_cal and selected_alpha > 0.0 and (
            outcome_type == "rmst" or (outcome_type == "binary" and use_r10_bin_cal)
        ):
            exp_p4_mode, exp_p4_lo, exp_p4_hi = "logit_moment", 0.0, 1.0
        elif exp_v34:
            exp_p4_mode = "midpoint_preserving"
            if outcome_type == "binary" and use_arm_cal:
                psi0_pre = _decode_cohort_scalar(body, "psi0", abstained=False)
                psi1_pre = _decode_cohort_scalar(body, "psi1", abstained=False)
                exp_p4_lo = min(1e-5, psi0_pre, psi1_pre)
                exp_p4_hi = max(1.0 - 1e-5, psi0_pre, psi1_pre)
            else:
                exp_p4_lo, exp_p4_hi = 0.0, 1.0
        elif exp_v33 and selected_alpha <= 0.0:
            exp_p4_mode, exp_p4_lo, exp_p4_hi = "constant_contrast_box", 0.0, 1.0
        else:
            exp_p4_mode, exp_p4_lo, exp_p4_hi = "joint_box", 0.0, 1.0
        use_r11_arm_cal = bool(est_cfg.get("use_r11_arm_calibration", False)) if exp_v35 else False
        _validate_projection_dict(
            s4_d,
            "manifest.state.stage4_projection",
            expected_bounded=is_bounded,
            expected_mode=exp_p4_mode,
            expected_lo=exp_p4_lo,
            expected_hi=exp_p4_hi,
            allow_pre_bin_recal_arm1=bool(
                outcome_type == "binary"
                and use_r10_bin_cal
                and use_r11_arm_cal
                and selected_alpha > 0.0
            ),
        )
        if s4_d["pre_bin_recal"] is not None and not (
            (outcome_type == "binary" and use_r10_bin_cal)
            or (outcome_type == "rmst" and use_r11_arm_cal)
        ):
            raise ValueError(
                "stage4_projection.pre_bin_recal is only valid for binary models with "
                "use_r10_bin_logodds_cal=True or RMST models with use_r11_arm_calibration=True"
            )
    elif s4_d is not None:
        raise ValueError("Abstained saved model must have stage4_projection=None")

    # Validate fold count, fold indices, required stacks, & Stage-6 projection coverage
    folds_raw = _req_list(body, "folds", "manifest.state")
    n_folds_cfg = int(est_cfg["n_folds"])
    if len(folds_raw) > n_folds_cfg:
        raise ValueError(
            f"Serialized fold count ({len(folds_raw)}) exceeds configured estimator_config.n_folds ({n_folds_cfg})"
        )
    n0_ctx: int | None = None
    n1_ctx: int | None = None
    if not abstained:
        n0_ctx = _req_int(extra, "n0_ctx", "manifest.state.base_extra_template", min_val=2)
        n1_ctx = _req_int(extra, "n1_ctx", "manifest.state.base_extra_template", min_val=2)
    else:
        if "n0_ctx" in extra and extra["n0_ctx"] is not None:
            n0_ctx = _req_int(extra, "n0_ctx", "manifest.state.base_extra_template", min_val=0)
        if "n1_ctx" in extra and extra["n1_ctx"] is not None:
            n1_ctx = _req_int(extra, "n1_ctx", "manifest.state.base_extra_template", min_val=0)

    expected_K: int | None = None
    if n0_ctx is not None and n1_ctx is not None and min(n0_ctx, n1_ctx) >= 2:
        n_min_arm = min(n0_ctx, n1_ctx)
        n_tot_ctx = n0_ctx + n1_ctx
        k_base = n_folds_cfg if n_min_arm >= 20 else (min(n_folds_cfg, 3) if n_min_arm >= 10 else 2)
        expected_K = max(2, min(k_base, n_tot_ctx))

    if not abstained:
        if len(folds_raw) < 2:
            raise ValueError(f"Non-abstained saved model requires at least 2 fitted folds, got {len(folds_raw)}")
        if expected_K is not None and len(folds_raw) != expected_K:
            raise ValueError(
                f"Serialized fold count ({len(folds_raw)}) inconsistent with expected CV folds ({expected_K}) "
                f"for n_folds={n_folds_cfg}, n0_ctx={n0_ctx}, n1_ctx={n1_ctx}"
            )
    elif len(folds_raw) > 0 and expected_K is not None and len(folds_raw) != expected_K:
        raise ValueError(
            f"Abstained post-fit serialized fold count ({len(folds_raw)}) inconsistent with expected CV folds ({expected_K})"
        )

    need_alpha0 = bool((not abstained) and (selected_alpha <= 0.0 or gamma_bag_deploy > 1.0 + 1e-9))
    req_s6_alphas: set[float] = (
        ({float(selected_alpha)} | ({0.0} if need_alpha0 else set())) if not abstained else set()
    )
    exp_res_mid = bool(est_cfg["use_residual_midpoint"]) if exp_v35 else False

    seen_fold_k: set[int] = set()
    for f_idx, fd in enumerate(folds_raw):
        f_ctx = f"manifest.state.folds[{f_idx}]"
        if not isinstance(fd, dict):
            raise ValueError(f"{f_ctx} must be a JSON object")
        _check_exact_keys(fd, _ALLOWED_FOLD_KEYS, f_ctx)
        fk_val = _req_int(fd, "fold_k", f_ctx, min_val=0)
        if fk_val in seen_fold_k:
            raise ValueError(f"Duplicate fold_k={fk_val} in manifest.state.folds")
        seen_fold_k.add(fk_val)
        _req_dict(fd, "featurizer_state", f_ctx)
        for fb in (
            "exclude_cadence",
            "has_het_dir",
            "use_fixed_midpoint_v33",
            "use_binary_arm_mid_direct",
            "use_residual_midpoint",
            "is_rmst",
            "is_binary",
        ):
            _req_bool(fd, fb, f_ctx)
        if fd["exclude_cadence"] != body["exclude_cadence"]:
            raise ValueError(f"{f_ctx}.exclude_cadence contradicts state.exclude_cadence")
        if fd["use_fixed_midpoint_v33"] != exp_v33:
            raise ValueError(f"{f_ctx}.use_fixed_midpoint_v33 contradicts estimator_class={est_cls!r}")
        if fd["use_residual_midpoint"] != exp_res_mid:
            raise ValueError(f"{f_ctx}.use_residual_midpoint contradicts estimator_config")
        if fd["is_binary"] != (outcome_type == "binary") or fd["is_rmst"] != (outcome_type == "rmst"):
            raise ValueError(f"{f_ctx} outcome flags inconsistent with state.outcome_type={outcome_type!r}")
        _req_float(fd, "y_loc_k", f_ctx)
        _req_float(fd, "y_scale_k", f_ctx, strictly_pos=True)
        _req_float(fd, "eta_clip_k", f_ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True)
        _req_float(fd, "gamma_eb_in", f_ctx, min_val=0.0)
        _req_float(fd, "ate_in", f_ctx)
        wf_names = _req_list(fd, "wide_feature_names", f_ctx)
        if not all(isinstance(x, str) for x in wf_names):
            raise ValueError(f"{f_ctx}.wide_feature_names must contain only strings")
        a0_pool_d = _req_dict(fd, "arm0_pool_models", f_ctx)
        a1_pool_d = _req_dict(fd, "arm1_pool_models", f_ctx)
        if not isinstance(fd["prop_stack"], dict):
            raise ValueError(f"{f_ctx}.prop_stack must be a non-null stack object")

        if not abstained:
            if outcome_type == "rmst":
                if not isinstance(fd["rmst_arm0"], dict) or not isinstance(fd["rmst_arm1"], dict):
                    raise ValueError(f"{f_ctx} non-abstained RMST fold requires rmst_arm0 and rmst_arm1")
                if fd["arm0_stack"] is not None or fd["arm1_stack"] is not None:
                    raise ValueError(f"{f_ctx} RMST fold must have arm0_stack=None and arm1_stack=None")
            else:
                if not isinstance(fd["arm0_stack"], dict) or not isinstance(fd["arm1_stack"], dict):
                    raise ValueError(f"{f_ctx} non-abstained fold requires arm0_stack and arm1_stack")
                if fd["rmst_arm0"] is not None or fd["rmst_arm1"] is not None:
                    raise ValueError(f"{f_ctx} non-RMST fold must have rmst_arm0=None and rmst_arm1=None")
            if selected_alpha <= 0.0:
                if fd["cate_stack"] is not None or fd["mid_het_stack"] is not None or fd["mid_het_recal"] is not None:
                    raise ValueError(
                        f"{f_ctx} selected_alpha == 0.0 requires cate_stack=mid_het_stack=mid_het_recal=None"
                    )
        else:
            for null_k in (
                "arm0_stack",
                "arm1_stack",
                "rmst_arm0",
                "rmst_arm1",
                "cate_stack",
                "mid_const_stack",
                "mid_het_stack",
            ):
                if fd[null_k] is not None:
                    raise ValueError(f"{f_ctx}.{null_k} must be null on an abstained model")
            if a0_pool_d or a1_pool_d:
                raise ValueError(f"{f_ctx} arm pool models must be empty on an abstained model")

        s6_list = _req_list(fd, "stage6_projections", f_ctx)
        s6_alphas: set[float] = set()
        for s6_i, s6_pair in enumerate(s6_list):
            if (
                not isinstance(s6_pair, list)
                or len(s6_pair) != 2
                or isinstance(s6_pair[0], bool)
                or not isinstance(s6_pair[0], (int, float))
                or not math.isfinite(float(s6_pair[0]))
                or not isinstance(s6_pair[1], dict)
            ):
                raise ValueError(f"{f_ctx}.stage6_projections[{s6_i}] must be [finite_alpha, projection_obj]")
            a_f = float(s6_pair[0])
            if not (0.0 <= a_f <= 1.0):
                raise ValueError(f"{f_ctx}.stage6_projections[{s6_i}] alpha ({a_f}) outside [0, 1]")
            if a_f in s6_alphas:
                raise ValueError(f"{f_ctx}.stage6_projections contains duplicate alpha={a_f}")
            s6_alphas.add(a_f)
            _validate_projection_dict(
                s6_pair[1], f"{f_ctx}.stage6_projections[{s6_i}][1]", expected_bounded=is_bounded
            )
        if s6_alphas != req_s6_alphas:
            missing_a = sorted(req_s6_alphas - s6_alphas)
            extra_a = sorted(s6_alphas - req_s6_alphas)
            raise ValueError(
                f"{f_ctx}.stage6_projections alphas mismatch (missing={missing_a}, extra={extra_a}, "
                f"selected_alpha={selected_alpha})"
            )

    if len(folds_raw) > 0 and sorted(seen_fold_k) != list(range(len(folds_raw))):
        raise ValueError(
            f"manifest.state.folds fold_k indices ({sorted(seen_fold_k)}) must be contiguous 0..{len(folds_raw) - 1}"
        )

    # Coupled inferential validation (ATE, SE, CI, psi0, psi1, t_crit, nu_eff, sample sizes, SE components)
    if "abstained" in extra and type(extra["abstained"]) is not bool:
        raise ValueError("base_extra_template.abstained must be a boolean")
    if "abstained" in extra and extra["abstained"] != abstained:
        raise ValueError(
            f"base_extra_template.abstained={extra['abstained']!r} contradicts state.abstained={abstained!r}"
        )
    if "abstention_reason" in extra and extra["abstention_reason"] != abstention_reason:
        raise ValueError(
            f"base_extra_template.abstention_reason={extra['abstention_reason']!r} contradicts "
            f"state.abstention_reason={abstention_reason!r}"
        )
    if "selected_alpha" in extra:
        ex_alpha = _req_float(extra, "selected_alpha", "manifest.state.base_extra_template", min_val=0.0, max_val=1.0)
        if abs(ex_alpha - selected_alpha) > 1e-12:
            raise ValueError(
                f"base_extra_template.selected_alpha ({ex_alpha}) contradicts state.selected_alpha ({selected_alpha})"
            )
    if "alpha_open" in extra:
        ex_aopen = _req_bool(extra, "alpha_open", "manifest.state.base_extra_template")
        exp_aopen = (not abstained) and (selected_alpha > 0.0)
        if ex_aopen != exp_aopen:
            raise ValueError(
                f"base_extra_template.alpha_open={ex_aopen!r} contradicts state (expected {exp_aopen!r})"
            )
    if (not abstained) and isinstance(extra.get("oof_selection"), dict):
        oof_sel = extra["oof_selection"]
        if "selected_alpha" in oof_sel:
            oof_a = _req_float(oof_sel, "selected_alpha", "manifest.state.base_extra_template.oof_selection", min_val=0.0, max_val=1.0)
            if abs(oof_a - selected_alpha) > 1e-12:
                raise ValueError(
                    f"base_extra_template.oof_selection.selected_alpha ({oof_a}) contradicts state.selected_alpha ({selected_alpha})"
                )
    if "eta_clip" in extra:
        ex_eta = _req_float(
            extra, "eta_clip", "manifest.state.base_extra_template", strictly_pos=True, max_val=0.5, strictly_lt_max=True
        )
        if abs(ex_eta - eta_clip_eff) > 1e-12:
            raise ValueError(
                f"base_extra_template.eta_clip ({ex_eta}) contradicts state.eta_clip_eff ({eta_clip_eff})"
            )

    if not abstained:
        assert n0_ctx is not None and n1_ctx is not None
        n_ctx = n0_ctx + n1_ctx

        # Reject contradictory withheld / bounds state on a released model
        if exp_v33:
            if extra.get("point_estimate_withheld") is not False:
                raise ValueError(
                    f"Non-abstained {est_cls} model requires base_extra_template.point_estimate_withheld=False, "
                    f"got {extra.get('point_estimate_withheld')!r}"
                )
        elif extra.get("point_estimate_withheld") is True:
            raise ValueError("Non-abstained saved model contradicts base_extra_template.point_estimate_withheld=True")
        if extra.get("identification_bounds") is not None:
            raise ValueError("Non-abstained saved model must have base_extra_template.identification_bounds=None")
        if extra.get("ate_bound_low") is not None or extra.get("ate_bound_high") is not None:
            raise ValueError("Non-abstained saved model must have ate_bound_low=ate_bound_high=None")

        # Cross-check persisted sample size across base_extra_template, feasibility, capture_shift_spec, & pi_hat_const
        exp_pi_const = min(max(float(n1_ctx) / float(n_ctx), eta_clip_eff), 1.0 - eta_clip_eff)
        if abs(pi_hat_const - exp_pi_const) > 1e-9:
            raise ValueError(
                f"Saved pi_hat_const ({pi_hat_const}) inconsistent with n0_ctx={n0_ctx}, n1_ctx={n1_ctx}, "
                f"eta_clip_eff={eta_clip_eff} (expected {exp_pi_const})"
            )
        if cs_active:
            if cs_n_ctx != n_ctx:
                raise ValueError(f"capture_shift_spec.n_ctx ({cs_n_ctx}) contradicts n0_ctx + n1_ctx ({n_ctx})")
            for s_idx_c, s_map in enumerate(cs_counts):
                if s_map and sum(s_map.values()) != n_ctx:
                    raise ValueError(
                        f"capture_shift_spec.ctx_stream_state_counts[{s_idx_c}] sum ({sum(s_map.values())}) != n_ctx ({n_ctx})"
                    )
        if exp_feas and isinstance(extra.get("feasibility"), dict):
            feas_d = extra["feasibility"]
            if feas_d.get("ate_abstained") is not False:
                raise ValueError("Non-abstained saved model contradicts base_extra_template.feasibility.ate_abstained")
            if "cate_abstained" in feas_d and feas_d["cate_abstained"] is not cate_abstained:
                raise ValueError("Non-abstained saved model contradicts base_extra_template.feasibility.cate_abstained")
            if "cate_abstention_reason" in feas_d and feas_d["cate_abstention_reason"] != cate_abstention_reason:
                raise ValueError(
                    "Non-abstained saved model contradicts base_extra_template.feasibility.cate_abstention_reason"
                )
            f_met = feas_d.get("metrics")
            if isinstance(f_met, dict):
                if "n0" in f_met and (isinstance(f_met["n0"], bool) or f_met["n0"] != n0_ctx):
                    raise ValueError(f"feasibility.metrics.n0 ({f_met['n0']!r}) contradicts n0_ctx={n0_ctx}")
                if "n1" in f_met and (isinstance(f_met["n1"], bool) or f_met["n1"] != n1_ctx):
                    raise ValueError(f"feasibility.metrics.n1 ({f_met['n1']!r}) contradicts n1_ctx={n1_ctx}")
                if "n_ctx" in f_met and (isinstance(f_met["n_ctx"], bool) or f_met["n_ctx"] != n_ctx):
                    raise ValueError(f"feasibility.metrics.n_ctx ({f_met['n_ctx']!r}) contradicts n_ctx={n_ctx}")

        if exp_v35 and est_cfg["use_arm_calibration"]:
            ac_d = extra.get("arm_calibration")
            if not isinstance(ac_d, dict) or ac_d.get("enabled") is not True:
                raise ValueError("use_arm_calibration=True requires enabled base_extra_template.arm_calibration")
            ac_pm = ac_d.get("projection_mode")
            exp_ac_pm = (
                "affine_moment"
                if (not is_bounded and exp_p4_mode == "midpoint_preserving")
                else exp_p4_mode
            )
            if ac_pm != exp_ac_pm:
                raise ValueError(
                    f"base_extra_template.arm_calibration.projection_mode={ac_pm!r} contradicts {exp_ac_pm!r}"
                )

        ate = _decode_cohort_scalar(body, "ate", abstained=False)
        ate_se = _decode_cohort_scalar(body, "ate_se", abstained=False)
        ate_ci_low = _decode_cohort_scalar(body, "ate_ci_low", abstained=False)
        ate_ci_high = _decode_cohort_scalar(body, "ate_ci_high", abstained=False)
        psi0 = _decode_cohort_scalar(body, "psi0", abstained=False)
        psi1 = _decode_cohort_scalar(body, "psi1", abstained=False)

        assert isinstance(s4_d, dict)
        s4_psi0 = float(s4_d["psi0"])
        s4_psi1 = float(s4_d["psi1"])
        if abs(s4_psi0 - psi0) > 1e-9 * max(1.0, abs(psi0)) or abs(s4_psi1 - psi1) > 1e-9 * max(1.0, abs(psi1)):
            raise ValueError(
                f"Saved psi0/psi1 ({psi0}, {psi1}) inconsistent with stage4_projection ({s4_psi0}, {s4_psi1})"
            )
        ate_from_psi = (psi1 - psi0) * out_scale
        tol_ate = 1e-7 * max(1.0, abs(ate), abs(psi0 * out_scale), abs(psi1 * out_scale))
        if abs(ate - ate_from_psi) > tol_ate:
            raise ValueError(
                f"Saved ate ({ate}) inconsistent with (psi1 - psi0) * out_scale ({ate_from_psi})"
            )
        if outcome_type == "binary":
            if not (-1e-9 <= psi0 <= 1.0 + 1e-9 and -1e-9 <= psi1 <= 1.0 + 1e-9):
                raise ValueError(f"Binary saved model psi0/psi1 out of [0, 1]: ({psi0}, {psi1})")
            if not (-1.0 - 1e-9 <= ate <= 1.0 + 1e-9):
                raise ValueError(f"Binary saved model ate out of [-1, 1]: {ate}")
        elif outcome_type == "rmst" and rmst_horizon is not None:
            if not (-1e-9 <= psi0 <= 1.0 + 1e-9 and -1e-9 <= psi1 <= 1.0 + 1e-9):
                raise ValueError(f"RMST saved model normalized psi0/psi1 out of [0, 1]: ({psi0}, {psi1})")
            if not (-rmst_horizon * (1.0 + 1e-9) <= ate <= rmst_horizon * (1.0 + 1e-9)):
                raise ValueError(f"RMST saved model ate out of [-H, H]: {ate} (H={rmst_horizon})")

        if ate_se < 0.0:
            raise ValueError(f"Non-abstained saved model ate_se must be >= 0, got {ate_se}")
        nu_eff_max = max(float(n_ctx - 1), 4.0)
        nu_eff = _req_float(
            extra,
            "nu_eff",
            "manifest.state.base_extra_template",
            min_val=4.0,
            max_val=nu_eff_max + 1e-9,
        )
        if "nu_ipw" in extra and extra["nu_ipw"] is not None:
            nu_ipw = _req_float(
                extra,
                "nu_ipw",
                "manifest.state.base_extra_template",
                min_val=1.0 - 1e-6,
                max_val=float(n_ctx) + 1e-6,
            )
            if nu_eff > max(4.0, nu_ipw - 2.0) + 1e-6:
                raise ValueError(
                    f"Saved base_extra_template.nu_eff ({nu_eff}) exceeds max(4.0, nu_ipw - 2.0) "
                    f"({max(4.0, nu_ipw - 2.0)})"
                )
        if "ess_ate" in extra and extra["ess_ate"] is not None:
            _req_float(
                extra,
                "ess_ate",
                "manifest.state.base_extra_template",
                strictly_pos=True,
                max_val=float(n_ctx) + 1e-6,
            )
        if "riesz_ess_arm0" in extra and extra["riesz_ess_arm0"] is not None:
            _req_float(
                extra,
                "riesz_ess_arm0",
                "manifest.state.base_extra_template",
                strictly_pos=True,
                max_val=float(n0_ctx) + 1e-6,
            )
        if "riesz_ess_arm1" in extra and extra["riesz_ess_arm1"] is not None:
            _req_float(
                extra,
                "riesz_ess_arm1",
                "manifest.state.base_extra_template",
                strictly_pos=True,
                max_val=float(n1_ctx) + 1e-6,
            )
        if "ess_arm0" in extra and extra["ess_arm0"] is not None:
            _req_float(
                extra,
                "ess_arm0",
                "manifest.state.base_extra_template",
                min_val=0.0,
                max_val=float(n0_ctx) + 1e-6,
            )
        if "ess_arm1" in extra and extra["ess_arm1"] is not None:
            _req_float(
                extra,
                "ess_arm1",
                "manifest.state.base_extra_template",
                min_val=0.0,
                max_val=float(n1_ctx) + 1e-6,
            )

        t_crit = _req_float(extra, "t_crit", "manifest.state.base_extra_template", strictly_pos=True)
        t_crit_exp = float(sp_stats.t.ppf(0.975, df=nu_eff))
        if abs(t_crit - t_crit_exp) > 1e-6:
            raise ValueError(
                f"Saved base_extra_template.t_crit ({t_crit}) inconsistent with t.ppf(0.975, df={nu_eff}) ({t_crit_exp})"
            )

        se_eif_raw = _req_float(extra, "se_eif_raw", "manifest.state.base_extra_template", min_val=0.0)
        se_fold_raw = _req_float(extra, "se_fold_raw", "manifest.state.base_extra_template", min_val=0.0)
        se_floor_raw = _req_float(extra, "se_boundary_floor_raw", "manifest.state.base_extra_template", min_val=0.0)
        sparse_warn = _req_bool(extra, "sparse_outcome_warning", "manifest.state.base_extra_template")

        use_nw_floor = bool((outcome_type == "binary" and exp_v33) or (outcome_type == "rmst" and exp_v34))
        use_jeffreys_floor = bool(outcome_type == "binary" and (not exp_v33))
        scaled_cont = bool(outcome_type == "continuous" and exp_v35)
        min_v_ate_se = 0.0 if scaled_cont else (1e-6 * out_scale)

        if (not use_nw_floor) and (not use_jeffreys_floor):
            if se_floor_raw > 1e-15:
                raise ValueError(
                    f"Saved se_boundary_floor_raw ({se_floor_raw}) must be 0.0 for outcome_type={outcome_type!r} "
                    f"and estimator_class={est_cls!r}"
                )
        else:
            if se_floor_raw > 0.0:
                if not sparse_warn:
                    raise ValueError(
                        f"Saved se_boundary_floor_raw ({se_floor_raw}) > 0 contradicts sparse_outcome_warning=False"
                    )
                max_floor = (0.60 if use_nw_floor else 0.75) * out_scale
                if se_floor_raw > max_floor:
                    raise ValueError(
                        f"Saved se_boundary_floor_raw ({se_floor_raw}) exceeds theoretical maximum ({max_floor})"
                    )
            if use_nw_floor:
                min_nw_se = _min_newcombe_wilson_se_floor(n0_ctx, n1_ctx) * out_scale
                if se_eif_raw < (1e-5 - 1e-12) * out_scale and not sparse_warn:
                    raise ValueError(
                        f"Saved se_eif_raw ({se_eif_raw}) < 1e-5 * out_scale requires sparse_outcome_warning=True "
                        f"and Newcombe-Wilson boundary floor (>= {min_nw_se:.6g})"
                    )
                if sparse_warn:
                    if se_floor_raw < min_nw_se * (1.0 - 1e-9):
                        raise ValueError(
                            f"Saved se_boundary_floor_raw ({se_floor_raw}) is below exact Newcombe-Wilson "
                            f"lower bound ({min_nw_se:.6g}) for n0_ctx={n0_ctx}, n1_ctx={n1_ctx}"
                        )
                elif se_floor_raw > 0.0:
                    raise ValueError(
                        f"Saved se_boundary_floor_raw ({se_floor_raw}) > 0 contradicts sparse_outcome_warning=False"
                    )

        if exp_v33 and "se_boundary_floor_method" in extra:
            exp_fm: str | None = (
                "newcombe_wilson"
                if outcome_type == "binary"
                else ("newcombe_wilson_rmst" if (outcome_type == "rmst" and exp_v34) else None)
            )
            if extra["se_boundary_floor_method"] != exp_fm:
                raise ValueError(
                    f"base_extra_template.se_boundary_floor_method={extra['se_boundary_floor_method']!r} "
                    f"contradicts expected {exp_fm!r}"
                )

        if exp_feas and isinstance(extra.get("feasibility"), dict):
            feas_d = extra["feasibility"]
            ate_warns = feas_d.get("ate_warnings", [])
            if not isinstance(ate_warns, list) or not all(isinstance(w, str) for w in ate_warns):
                raise ValueError("manifest.state.base_extra_template.feasibility.ate_warnings must be a list of strings")
            has_sp_w = "sparse_outcome_warning" in ate_warns
            if has_sp_w != sparse_warn:
                raise ValueError(
                    f"feasibility.ate_warnings sparse_outcome_warning={has_sp_w!r} contradicts "
                    f"base_extra_template.sparse_outcome_warning={sparse_warn!r}"
                )
            has_sp_ev = "sparse_rmst_events_warning" in ate_warns
            has_low_rk = "low_horizon_risk_set_warning" in ate_warns
            if has_sp_ev and outcome_type != "rmst":
                raise ValueError(
                    f"feasibility.ate_warnings sparse_rmst_events_warning=True invalid for outcome_type={outcome_type!r}"
                )
            if has_low_rk and outcome_type != "rmst":
                raise ValueError(
                    f"feasibility.ate_warnings low_horizon_risk_set_warning=True invalid for outcome_type={outcome_type!r}"
                )
            if has_sp_ev and exp_v34 and not sparse_warn:
                raise ValueError(
                    "feasibility.ate_warnings sparse_rmst_events_warning=True contradicts "
                    "base_extra_template.sparse_outcome_warning=False under RMST boundary floor"
                )
            if "warnings" in extra:
                top_warns = extra["warnings"]
                if not isinstance(top_warns, list) or not all(isinstance(w, str) for w in top_warns):
                    raise ValueError("manifest.state.base_extra_template.warnings must be a list of strings")
                top_w_set = set(top_warns)
                ate_w_set = set(ate_warns)
                missing_top = sorted(ate_w_set - top_w_set)
                if missing_top:
                    raise ValueError(
                        f"feasibility.ate_warnings entries {missing_top} missing from base_extra_template.warnings"
                    )
                for ate_key in (
                    "sparse_outcome_warning",
                    "sparse_rmst_events_warning",
                    "low_horizon_risk_set_warning",
                    "small_sample_size_warning",
                    "low_ess_warning",
                ):
                    if (ate_key in top_w_set) != (ate_key in ate_w_set):
                        raise ValueError(
                            f"base_extra_template.warnings {ate_key}={ate_key in top_w_set!r} contradicts "
                            f"feasibility.ate_warnings {ate_key}={ate_key in ate_w_set!r}"
                        )

        se_comp_max = max(se_eif_raw, se_fold_raw, se_floor_raw, min_v_ate_se)
        if not use_jeffreys_floor:
            tol_se = 1e-8 * max(1.0, ate_se, se_comp_max)
            if ate_se + tol_se < se_comp_max:
                raise ValueError(
                    f"Saved ate_se ({ate_se}) is below recorded SE component lower bound ({se_comp_max})"
                )
            if ate_se - tol_se > se_comp_max:
                raise ValueError(
                    f"Saved ate_se ({ate_se}) exceeds recorded SE component upper bound ({se_comp_max})"
                )
        else:
            se_comp_upper = max(math.hypot(se_eif_raw, se_floor_raw), se_fold_raw, min_v_ate_se)
            tol_se = 1e-8 * max(1.0, ate_se, se_comp_upper)
            if ate_se + tol_se < se_comp_max:
                raise ValueError(
                    f"Saved ate_se ({ate_se}) is below recorded SE component lower bound ({se_comp_max})"
                )
            if ate_se - tol_se > se_comp_upper:
                raise ValueError(
                    f"Saved ate_se ({ate_se}) exceeds recorded SE component upper bound ({se_comp_upper})"
                )

        if ate_se <= 0.0:
            zero_inf_ok = (
                scaled_cont
                and extra.get("zero_influence_warning") is True
                and sparse_warn
                and se_comp_max == 0.0
            )
            if not zero_inf_ok:
                raise ValueError(
                    f"Non-abstained saved model requires strictly positive ate_se (got {ate_se})"
                )
        if ate_ci_low > ate or ate > ate_ci_high:
            raise ValueError(
                f"Saved ate ({ate}) must lie within [ate_ci_low, ate_ci_high] ([{ate_ci_low}, {ate_ci_high}])"
            )
        half_exp = t_crit * ate_se
        tol_ci = 1e-6 * max(1.0, abs(ate), half_exp)
        if abs(ate_ci_low - (ate - half_exp)) > tol_ci or abs(ate_ci_high - (ate + half_exp)) > tol_ci:
            raise ValueError(
                f"Saved ATE CI [{ate_ci_low}, {ate_ci_high}] inconsistent with "
                f"ate +/- t_crit * ate_se ({ate} +/- {t_crit} * {ate_se})"
            )
        if ate_se > 0.0 and not (ate_ci_low < ate < ate_ci_high):
            raise ValueError(
                f"Saved ATE CI [{ate_ci_low}, {ate_ci_high}] is degenerate for positive ate_se={ate_se}"
            )
    else:
        if exp_v35 and extra.get("point_estimate_withheld") is not True:
            raise ValueError(
                f"Abstained {est_cls} model requires base_extra_template.point_estimate_withheld=True, "
                f"got {extra.get('point_estimate_withheld')!r}"
            )
        if exp_feas and isinstance(extra.get("feasibility"), dict):
            if extra["feasibility"].get("ate_abstained") is not True:
                raise ValueError("Abstained saved model contradicts base_extra_template.feasibility.ate_abstained")
        if n0_ctx is not None and n1_ctx is not None and (n0_ctx + n1_ctx) > 0:
            raw_pi = float(n1_ctx) / float(n0_ctx + n1_ctx)
            cand_pis = (
                raw_pi,
                min(max(raw_pi, eta_clip_eff), 1.0 - eta_clip_eff),
                min(max(raw_pi, 0.01), 0.99),
            )
            if min(abs(pi_hat_const - cp) for cp in cand_pis) > 1e-9:
                raise ValueError(
                    f"Abstained pi_hat_const ({pi_hat_const}) inconsistent with n0_ctx={n0_ctx}, n1_ctx={n1_ctx}"
                )
        withheld = bool(exp_v35 or extra.get("point_estimate_withheld") is True)
        scalar_vals = [body[k] for k in ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "psi0", "psi1")]
        if withheld:
            for k in ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "psi0", "psi1"):
                if body[k] is not None:
                    raise ValueError(
                        f"Withheld abstained saved model must have {k}=None, got {body[k]!r}"
                    )
        else:
            all_none = all(v is None for v in scalar_vals)
            if extra.get("point_estimate_withheld") is False and all_none:
                raise ValueError(
                    "Abstained model with point_estimate_withheld=False cannot withhold all cohort scalars as None"
                )
            if not all_none:
                ate = _req_float(body, "ate", "manifest.state")
                ate_se = _req_float(body, "ate_se", "manifest.state", strictly_pos=True)
                ate_ci_low = _req_float(body, "ate_ci_low", "manifest.state")
                ate_ci_high = _req_float(body, "ate_ci_high", "manifest.state")
                _req_float(body, "psi0", "manifest.state")
                _req_float(body, "psi1", "manifest.state")
                t_crit = _req_float(extra, "t_crit", "manifest.state.base_extra_template", strictly_pos=True)
                half_exp = t_crit * ate_se
                tol_ci = 1e-6 * max(1.0, abs(ate), half_exp)
                if abs(ate_ci_low - (ate - half_exp)) > tol_ci or abs(ate_ci_high - (ate + half_exp)) > tol_ci:
                    raise ValueError(
                        f"Abstained saved ATE CI [{ate_ci_low}, {ate_ci_high}] inconsistent with "
                        f"ate +/- t_crit * ate_se ({ate} +/- {t_crit} * {ate_se})"
                    )


def _read_and_verify_archive(
    path: str | Path,
    *,
    expected_digest: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str], str]:
    """Read, SHA-256-verify, and strictly validate archive members, NPZ, LGB, and state schema."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Saved model path does not exist: {src}")

    if src.is_dir():
        present = {p.name for p in src.iterdir()}
        if present != _ALLOWED_ARCHIVE_MEMBERS:
            extra = sorted(present - _ALLOWED_ARCHIVE_MEMBERS)
            missing = sorted(_ALLOWED_ARCHIVE_MEMBERS - present)
            raise ValueError(f"Directory member whitelist mismatch (extra={extra}, missing={missing})")
        for fname in _ALLOWED_ARCHIVE_MEMBERS:
            fp = src / fname
            if fp.is_symlink() or not fp.is_file():
                raise ValueError(f"Unsafe or non-file member in model directory: {fname!r}")
        manifest_bytes = (src / "manifest.json").read_bytes()
        npz_bytes = (src / "arrays.npz").read_bytes()
        lgb_bytes = (src / "lgb_models.json").read_bytes()
    else:
        if not zipfile.is_zipfile(src):
            raise ValueError(f"Saved model file is not a valid zip archive: {src}")
        with zipfile.ZipFile(src, mode="r") as zf:
            _validate_zip_members_strict(zf)
            manifest_bytes = zf.read("manifest.json")
            npz_bytes = zf.read("arrays.npz")
            lgb_bytes = zf.read("lgb_models.json")

    manifest = _strict_json_loads(manifest_bytes, "manifest.json")
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json root must be a JSON object")
    fv = manifest.get("format_version")
    if fv != FORMAT_VERSION:
        raise ValueError(f"Unsupported saved model format_version={fv!r} (expected {FORMAT_VERSION!r})")
    _check_exact_keys(manifest, _REQUIRED_MANIFEST_KEYS, "manifest.json")

    # Verify SHA-256 of arrays.npz, lgb_models.json, AND canonical state BEFORE parsing binary/LGB payloads!
    exp_arr_sha = _req_sha256(manifest, "arrays_sha256", "manifest.json")
    exp_lgb_sha = _req_sha256(manifest, "lgb_models_sha256", "manifest.json")
    exp_state_sha = _req_sha256(manifest, "state_sha256", "manifest.json")
    got_arr_sha = hashlib.sha256(npz_bytes).hexdigest()
    got_lgb_sha = hashlib.sha256(lgb_bytes).hexdigest()
    if exp_arr_sha != got_arr_sha:
        raise ValueError(f"arrays.npz SHA-256 mismatch: expected {exp_arr_sha!r}, got {got_arr_sha!r}")
    if exp_lgb_sha != got_lgb_sha:
        raise ValueError(f"lgb_models.json SHA-256 mismatch: expected {exp_lgb_sha!r}, got {got_lgb_sha!r}")

    body = _req_dict(manifest, "state", "manifest.json")
    got_state_sha = _canonical_json_sha256(body)
    if exp_state_sha != got_state_sha:
        raise ValueError(f"manifest state_sha256 mismatch: expected {exp_state_sha!r}, got {got_state_sha!r}")

    archive_digest = _compute_archive_digest(
        format_version=FORMAT_VERSION,
        state_sha256=got_state_sha,
        arrays_sha256=got_arr_sha,
        lgb_models_sha256=got_lgb_sha,
    )
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or _SHA256_RE.fullmatch(expected_digest) is None:
            raise ValueError(f"expected_digest must be a 64-char lowercase hex SHA-256 digest, got {expected_digest!r}")
        if archive_digest != expected_digest:
            raise ValueError(
                f"Saved model archive digest mismatch: expected {expected_digest!r}, got {archive_digest!r}"
            )

    # Strictly validate internal NPZ structure (reject duplicates, unsafe paths, non-.npy, object dtype)
    arrs = _load_npz_strict(npz_bytes)

    lgbs_raw = _strict_json_loads(lgb_bytes, "lgb_models.json")
    if not isinstance(lgbs_raw, dict):
        raise ValueError("lgb_models.json must be a JSON object")
    for k, v in lgbs_raw.items():
        if not isinstance(k, str) or _LGB_KEY_RE.fullmatch(k) is None or not isinstance(v, str) or not v:
            raise ValueError(f"Invalid lgb_models.json entry key={k!r}")
    lgbs: dict[str, str] = dict(lgbs_raw)

    # Validate complete saved-state schema & coupled inferential invariants BEFORE object construction
    _validate_saved_state_schema(body)
    return body, arrs, lgbs, archive_digest


def _load_fitted_state_with_digest(
    path: str | Path,
    *,
    expected_digest: str | None = None,
) -> tuple[FittedCohortState, str]:
    """Load, decode, and fully verify FittedCohortState (including _TrackingStore consumption) + canonical digest."""
    body, raw_arrs, raw_lgbs, archive_digest = _read_and_verify_archive(path, expected_digest=expected_digest)
    arrs = _TrackingStore(raw_arrs)
    lgbs = _TrackingStore(raw_lgbs)

    abstained = body["abstained"]
    cs_d = body["capture_shift_spec"]
    ef_d = body["encounter_feed_spec"]
    rf_d = body["rmst_followup_spec"]

    state = FittedCohortState(
        estimator_class=body["estimator_class"],
        method_name=body["method_name"],
        estimator_config=dict(body["estimator_config"]),
        outcome_type=body["outcome_type"],
        rmst_horizon=None if body["rmst_horizon"] is None else float(body["rmst_horizon"]),
        modality=body["modality"],
        d_manual=body["d_manual"],
        manual_feature_names=tuple(body["manual_feature_names"]),
        has_manual=body["has_manual"],
        has_histories=body["has_histories"],
        study_id=body["study_id"],
        seed=body["seed"],
        exclude_cadence=body["exclude_cadence"],
        use_copy_forward_dedup=body["use_copy_forward_dedup"],
        use_neural_numeric=body["use_neural_numeric"],
        r9_num_syntax=body["r9_num_syntax"],
        v34_hardened=body["v34_hardened"],
        abstained=abstained,
        abstention_reason=body["abstention_reason"],
        cate_abstained=body["cate_abstained"],
        cate_abstention_reason=body["cate_abstention_reason"],
        selected_alpha=float(body["selected_alpha"]),
        gamma_bag_deploy=float(body["gamma_bag_deploy"]),
        out_scale=float(body["out_scale"]),
        is_bounded=body["is_bounded"],
        v35_enhanced=body["v35_enhanced"],
        use_feasibility_gates=body["use_feasibility_gates"],
        eta_clip_eff=float(body["eta_clip_eff"]),
        ate=_decode_cohort_scalar(body, "ate", abstained=abstained),
        ate_se=_decode_cohort_scalar(body, "ate_se", abstained=abstained),
        ate_ci_low=_decode_cohort_scalar(body, "ate_ci_low", abstained=abstained),
        ate_ci_high=_decode_cohort_scalar(body, "ate_ci_high", abstained=abstained),
        psi0=_decode_cohort_scalar(body, "psi0", abstained=abstained),
        psi1=_decode_cohort_scalar(body, "psi1", abstained=abstained),
        pi_hat_const=float(body["pi_hat_const"]),
        stage4_projection=_dec_projection(
            body["stage4_projection"], arrs, ctx="manifest.state.stage4_projection"
        ),
        folds=[
            _dec_fold(
                fd,
                arrs,
                lgbs,
                ctx=f"manifest.state.folds[{i}]",
                allow_r11_hier_dual_stats=bool(body["estimator_config"].get("use_r11_hier_numkm", False)),
            )
            for i, fd in enumerate(body["folds"])
        ],
        positivity_spec=_dec_positivity(
            body["positivity_spec"],
            arrs,
            lgbs,
            expected_d_manual=(int(body["d_manual"]) if body["has_manual"] else 0),
            has_histories=bool(body["has_histories"]),
        ),
        capture_shift_spec=CaptureShiftSpec(
            active=cs_d["active"],
            n_ctx=cs_d["n_ctx"],
            ctx_stream_state_counts=[
                {str(k): int(v) for k, v in d_s.items()}
                for d_s in cs_d["ctx_stream_state_counts"]
            ],
            ctx_joint_states=[tuple(st) for st in cs_d["ctx_joint_states"]],
        ),
        encounter_feed_spec=EncounterFeedSpec(
            encounter_mode=ef_d["encounter_mode"],
            ctx_seen_has_enc=list(ef_d["ctx_seen_has_enc"]),
            ctx_seen_populated=list(ef_d["ctx_seen_populated"]),
        ),
        rmst_followup_spec=RMSTFollowupQuerySpec(
            active=rf_d["active"],
            marginal_failed=rf_d["marginal_failed"],
            conditional_failed=rf_d["conditional_failed"],
            failed_prespecified_strata=list(rf_d["failed_prespecified_strata"]),
            seen_prespecified_strata=list(rf_d["seen_prespecified_strata"]),
            failed_manual_rules=list(rf_d["failed_manual_rules"]),
            followup_screen_spec=rf_d["followup_screen_spec"],
            followup_tnum_specs=[
                _dec_num_km(
                    nk_d,
                    arrs,
                    ctx=f"manifest.state.rmst_followup_spec.followup_tnum_specs[{i}]",
                    allow_r11_hier_dual_stats=False,
                )
                for i, nk_d in enumerate(rf_d["followup_tnum_specs"])
            ],
        ),
        note_encoder_prov=_dec_prov(body["note_encoder_prov"]),
        numeric_encoder_prov=_dec_prov(body["numeric_encoder_prov"]),
        base_extra_template=dict(body["base_extra_template"]),
        is_loaded_from_disk=True,
    )

    unused_arr = sorted(set(raw_arrs.keys()) - arrs.used)
    if unused_arr:
        raise ValueError(f"Unexpected unreferenced internal arrays.npz member(s): {unused_arr}")
    unused_lgb = sorted(set(raw_lgbs.keys()) - lgbs.used)
    if unused_lgb:
        raise ValueError(f"Unexpected unreferenced lgb_models.json entry(ies): {unused_lgb}")
    return state, archive_digest


def _parse_and_validate_release_manifest(
    manifest: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Strictly parse and schema-validate an external release manifest (dict or RFC-8259 JSON path)."""
    ctx = "release_manifest"
    if isinstance(manifest, (str, Path)):
        mp = Path(manifest)
        if not mp.exists() or not mp.is_file():
            raise FileNotFoundError(f"Release manifest file does not exist: {mp}")
        parsed = _strict_json_loads(mp.read_bytes(), str(mp))
    elif isinstance(manifest, Mapping):
        raw = json.dumps(dict(manifest), sort_keys=True, allow_nan=False).encode("utf-8")
        parsed = _strict_json_loads(raw, ctx)
    else:
        raise TypeError(f"expected_release_manifest must be a mapping or file path, got {type(manifest).__name__}")

    if not isinstance(parsed, dict):
        raise ValueError("release_manifest root must be a JSON object")
    _check_exact_keys(parsed, _ALLOWED_RELEASE_MANIFEST_KEYS, ctx)
    rmv = _req_str(parsed, "release_manifest_version", ctx, non_empty=True)
    if rmv != RELEASE_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported release_manifest_version={rmv!r} (expected {RELEASE_MANIFEST_VERSION!r})"
        )
    fv = _req_str(parsed, "format_version", ctx, non_empty=True)
    if fv != FORMAT_VERSION:
        raise ValueError(f"Unsupported release_manifest format_version={fv!r} (expected {FORMAT_VERSION!r})")
    _req_sha256(parsed, "archive_digest", ctx)
    est_cls = _req_str(parsed, "estimator_class", ctx, non_empty=True)
    if est_cls not in _ALLOWED_ESTIMATOR_CLASSES:
        raise ValueError(f"Disallowed estimator_class in release_manifest: {est_cls!r}")
    _req_str(parsed, "method_name", ctx, non_empty=True)
    _req_sha256(parsed, "estimator_config_sha256", ctx)
    ot = _req_str(parsed, "outcome_type", ctx, allowed=_ALLOWED_OUTCOME_TYPES)
    rh = _opt_float(parsed, "rmst_horizon", ctx, strictly_pos=True)
    if ot == "rmst" and rh is None:
        raise ValueError("release_manifest.rmst_horizon is required for outcome_type='rmst'")
    if ot != "rmst" and rh is not None:
        raise ValueError(f"release_manifest.rmst_horizon must be null for outcome_type={ot!r}")
    _req_str(parsed, "modality", ctx, non_empty=True)
    _req_bool(parsed, "abstained", ctx)
    _req_bool(parsed, "cate_abstained", ctx)
    _validate_encoder_prov_dict(
        _req_dict(parsed, "note_encoder_prov", ctx), f"{ctx}.note_encoder_prov", expected_role="note"
    )
    _validate_encoder_prov_dict(
        _req_dict(parsed, "numeric_encoder_prov", ctx), f"{ctx}.numeric_encoder_prov", expected_role="numeric"
    )
    meta = _req_dict(parsed, "metadata", ctx)
    if not all(isinstance(k, str) for k in meta.keys()):
        raise ValueError("release_manifest.metadata keys must be strings")
    return parsed


def _verify_state_against_release_manifest(
    state: FittedCohortState,
    archive_digest: str,
    rel_m: Mapping[str, Any],
) -> None:
    """Fail-closed cross-check of a loaded FittedCohortState against a validated release manifest."""
    if archive_digest != rel_m["archive_digest"]:
        raise ValueError(
            f"Release manifest archive_digest mismatch: expected {rel_m['archive_digest']!r}, got {archive_digest!r}"
        )
    if state.estimator_class != rel_m["estimator_class"]:
        raise ValueError(
            f"Release manifest estimator_class mismatch: expected {rel_m['estimator_class']!r}, got {state.estimator_class!r}"
        )
    if state.method_name != rel_m["method_name"]:
        raise ValueError(
            f"Release manifest method_name mismatch: expected {rel_m['method_name']!r}, got {state.method_name!r}"
        )
    got_cfg_sha = _canonical_json_sha256(state.estimator_config)
    if got_cfg_sha != rel_m["estimator_config_sha256"]:
        raise ValueError(
            f"Release manifest estimator_config_sha256 mismatch: expected {rel_m['estimator_config_sha256']!r}, got {got_cfg_sha!r}"
        )
    if state.outcome_type != rel_m["outcome_type"]:
        raise ValueError(
            f"Release manifest outcome_type mismatch: expected {rel_m['outcome_type']!r}, got {state.outcome_type!r}"
        )
    exp_rh = rel_m["rmst_horizon"]
    if (exp_rh is None) != (state.rmst_horizon is None):
        raise ValueError(
            f"Release manifest rmst_horizon mismatch: expected {exp_rh!r}, got {state.rmst_horizon!r}"
        )
    if exp_rh is not None and state.rmst_horizon is not None:
        if abs(float(state.rmst_horizon) - float(exp_rh)) > 1e-12 * max(1.0, abs(float(exp_rh))):
            raise ValueError(
                f"Release manifest rmst_horizon mismatch: expected {exp_rh}, got {state.rmst_horizon}"
            )
    if state.modality != rel_m["modality"]:
        raise ValueError(
            f"Release manifest modality mismatch: expected {rel_m['modality']!r}, got {state.modality!r}"
        )
    if bool(state.abstained) != bool(rel_m["abstained"]):
        raise ValueError(
            f"Release manifest abstained mismatch: expected {rel_m['abstained']!r}, got {state.abstained!r}"
        )
    if bool(state.cate_abstained) != bool(rel_m["cate_abstained"]):
        raise ValueError(
            f"Release manifest cate_abstained mismatch: expected {rel_m['cate_abstained']!r}, got {state.cate_abstained!r}"
        )
    if _enc_prov(state.note_encoder_prov) != rel_m["note_encoder_prov"]:
        raise ValueError("Release manifest note_encoder_prov mismatch")
    if _enc_prov(state.numeric_encoder_prov) != rel_m["numeric_encoder_prov"]:
        raise ValueError("Release manifest numeric_encoder_prov mismatch")


def build_release_manifest(
    path: str | Path,
    *,
    output_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an externally retainable release manifest binding a verified archive digest & provenance.

    Contains zero raw training rows. Retain/transmit this manifest over an authenticated channel
    and pass it to ``verify_release_manifest()`` / ``load_trusted_fitted_state()`` /
    ``UnifiedCausalPipelineV35.load_trusted()`` to defeat coordinated inferential substitution.
    """
    state, archive_digest = _load_fitted_state_with_digest(path)
    if metadata is None:
        clean_meta: dict[str, Any] = {}
    else:
        if not isinstance(metadata, Mapping) or not all(isinstance(k, str) for k in metadata.keys()):
            raise ValueError("release manifest metadata must be a mapping with string keys")
        raw_meta = json.dumps(_json_safe(dict(metadata)), sort_keys=True, allow_nan=False).encode("utf-8")
        clean_meta = _strict_json_loads(raw_meta, "release_manifest.metadata")

    rel_manifest: dict[str, Any] = {
        "release_manifest_version": RELEASE_MANIFEST_VERSION,
        "format_version": FORMAT_VERSION,
        "archive_digest": archive_digest,
        "estimator_class": str(state.estimator_class),
        "method_name": str(state.method_name),
        "estimator_config_sha256": _canonical_json_sha256(state.estimator_config),
        "outcome_type": str(state.outcome_type),
        "rmst_horizon": _opt_float_enc(state.rmst_horizon),
        "modality": str(state.modality),
        "abstained": bool(state.abstained),
        "cate_abstained": bool(state.cate_abstained),
        "note_encoder_prov": _enc_prov(state.note_encoder_prov),
        "numeric_encoder_prov": _enc_prov(state.numeric_encoder_prov),
        "metadata": clean_meta,
    }
    _parse_and_validate_release_manifest(rel_manifest)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_bytes = json.dumps(rel_manifest, sort_keys=True, allow_nan=False, indent=2).encode("utf-8")
        fd, tmp_nm = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(out_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_nm, out_p)
        except Exception:
            try:
                os.unlink(tmp_nm)
            except OSError:
                pass
            raise
    return rel_manifest


def verify_release_manifest(
    path: str | Path,
    manifest: Mapping[str, Any] | str | Path,
) -> str:
    """Verify a saved archive against an external release manifest; return its canonical SHA-256 digest."""
    rel_m = _parse_and_validate_release_manifest(manifest)
    state, archive_digest = _load_fitted_state_with_digest(path, expected_digest=rel_m["archive_digest"])
    _verify_state_against_release_manifest(state, archive_digest, rel_m)
    return archive_digest


def compute_saved_state_digest(path: str | Path) -> str:
    """Compute an independently retainable SHA-256 digest over canonical state + arrays + LGB payloads.

    Produces the exact same 64-hex digest for atomic ``.zip`` and directory saves of the same state,
    after enforcing full fail-closed structural validation (archive/NPZ/LGB/member-consumption,
    class-versioned config schema, recursive stack/predictor decoding) and inferential consistency
    validation. Retain this digest externally and pass it as ``expected_digest=...`` to
    ``load_trusted_fitted_state()`` / ``.load_trusted()`` (or ``load_fitted_state()`` / ``.load()``)
    for externally anchored model authenticity.
    """
    _, archive_digest = _load_fitted_state_with_digest(path)
    return archive_digest


def load_fitted_state(
    path: str | Path,
    *,
    expected_digest: str | None = None,
    require_expected_digest: bool = False,
    expected_release_manifest: Mapping[str, Any] | str | Path | None = None,
) -> FittedCohortState:
    """Load and verify FittedCohortState from atomic .zip archive or directory.

    Enforces (1) structural validation, (2) inferential consistency checks derivable from
    persisted summaries, and (3)—when ``expected_digest`` or ``expected_release_manifest`` is
    provided (or enforced via ``require_expected_digest=True`` / ``load_trusted_fitted_state()``)—
    externally anchored SHA-256 model authenticity against ``compute_saved_state_digest()`` /
    ``build_release_manifest()``.
    """
    rel_m: dict[str, Any] | None = None
    eff_digest = expected_digest
    if expected_release_manifest is not None:
        rel_m = _parse_and_validate_release_manifest(expected_release_manifest)
        man_digest = str(rel_m["archive_digest"])
        if eff_digest is not None:
            if not isinstance(eff_digest, str) or _SHA256_RE.fullmatch(eff_digest) is None:
                raise ValueError(
                    f"expected_digest must be a 64-char lowercase hex SHA-256 digest, got {eff_digest!r}"
                )
            if eff_digest != man_digest:
                raise ValueError(
                    f"expected_digest ({eff_digest!r}) disagrees with "
                    f"expected_release_manifest.archive_digest ({man_digest!r})"
                )
        eff_digest = man_digest
    if require_expected_digest and eff_digest is None:
        raise ValueError(
            "Trusted model loading requires an external expected_digest or expected_release_manifest"
        )
    state, archive_digest = _load_fitted_state_with_digest(path, expected_digest=eff_digest)
    if rel_m is not None:
        _verify_state_against_release_manifest(state, archive_digest, rel_m)
    return state


def load_trusted_fitted_state(
    path: str | Path,
    *,
    expected_digest: str | None = None,
    expected_release_manifest: Mapping[str, Any] | str | Path | None = None,
) -> FittedCohortState:
    """Fail-closed trusted-interchange loader requiring an external digest or release manifest."""
    return load_fitted_state(
        path,
        expected_digest=expected_digest,
        require_expected_digest=True,
        expected_release_manifest=expected_release_manifest,
    )


__all__ = [
    "FORMAT_VERSION",
    "RELEASE_MANIFEST_VERSION",
    "build_release_manifest",
    "compute_saved_state_digest",
    "compute_single_file_tokenizer_sha256",
    "load_fitted_state",
    "load_trusted_fitted_state",
    "save_fitted_state",
    "verify_and_resolve_encoder_dir",
    "verify_release_manifest",
]
