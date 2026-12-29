"""Zero-pickle atomic persistence (.save / .load) for fitted OCI causal pipelines.

Archive format (``format_version == "oci_causal_v1"``):
- Default: single atomic ``.zip`` archive (written to temp sibling + ``os.replace``).
- Directory mode: supported when target path is an existing directory, ends with ``/``,
  or ``as_directory=True``.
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
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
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


def _dec_adapter(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> CanonicalAdapterSpec | None:
    if d is None:
        return None
    return CanonicalAdapterSpec(
        keep_idx=_get_arr(arrs, d["keep_idx"]),  # type: ignore[arg-type]
        col_order=_get_arr(arrs, d["col_order"]),  # type: ignore[arg-type]
        flip_mask=_get_arr(arrs, d["flip_mask"]),  # type: ignore[arg-type]
        max_cols=int(d["max_cols"]),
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


def _dec_calibrator(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> CalibratorSpec | None:
    if d is None:
        return None
    return CalibratorSpec(
        kind=str(d["kind"]),
        a=float(d["a"]),
        b=float(d["b"]),
        b2=float(d.get("b2", 1.0)),
        z_center=float(d["z_center"]),
        loc=float(d["loc"]),
        scale=float(d["scale"]),
        clip_lo=None if d.get("clip_lo") is None else float(d["clip_lo"]),
        clip_hi=None if d.get("clip_hi") is None else float(d["clip_hi"]),
        logit_eps=float(d["logit_eps"]),
        logit_cap=float(d["logit_cap"]),
        x_thresholds=_get_arr(arrs, d.get("x_thresholds")),
        y_thresholds=_get_arr(arrs, d.get("y_thresholds")),
        logodds_terms=[
            (float(w), str(sk), [float(p) for p in ps])
            for w, sk, ps in d.get("logodds_terms", [])
        ],
    )


def _enc_projection(pr: ProjectionParams | None, aw: _ArrayStoreWriter) -> dict[str, Any] | None:
    if pr is None:
        return None
    return {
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


def _dec_projection(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> ProjectionParams | None:
    if d is None:
        return None
    return ProjectionParams(
        mode=str(d["mode"]),
        is_bounded=bool(d["is_bounded"]),
        lo=float(d["lo"]),
        hi=float(d["hi"]),
        psi0=float(d["psi0"]),
        psi1=float(d["psi1"]),
        lam0=float(d["lam0"]),
        lam1=float(d["lam1"]),
        c0_override=None if d.get("c0_override") is None else float(d["c0_override"]),
        c1_override=None if d.get("c1_override") is None else float(d["c1_override"]),
        lam_const=float(d["lam_const"]),
        tau_c=float(d["tau_c"]),
        upper_const=float(d["upper_const"]),
        flat=bool(d["flat"]),
        shift_unbounded=float(d["shift_unbounded"]),
        lam_d=float(d["lam_d"]),
        logit_eps=float(d["logit_eps"]),
        pre_bin_recal=_dec_calibrator(d.get("pre_bin_recal"), arrs),
        residual_mid_center=None if d.get("residual_mid_center") is None else float(d["residual_mid_center"]),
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
    return SentenceSetAxisSpec(
        use_novel=bool(d["use_novel"]),
        use_late_intra=bool(d["use_late_intra"]),
        gammas=tuple(float(g) for g in d["gammas"]),
        med_u=float(d["med_u"]),
        tr_unique_embeds=_get_arr(arrs, d["tr_unique_embeds"]),  # type: ignore[arg-type]
        W_sent=_get_arr(arrs, d["W_sent"]),  # type: ignore[arg-type]
        w_tr_mean=_get_arr(arrs, d["w_tr_mean"]),  # type: ignore[arg-type]
        offset_vec=_get_arr(arrs, d["offset_vec"]),  # type: ignore[arg-type]
        sum_inv_sq=_get_arr(arrs, d["sum_inv_sq"]),  # type: ignore[arg-type]
        s_fac=float(d["s_fac"]),
        tied_blocks=[(int(lo), int(hi)) for lo, hi in d["tied_blocks"]],
        feat_names=[str(s) for s in d["feat_names"]],
        nystrom_mode=bool(d["nystrom_mode"]),
        ny_landmarks=_get_arr(arrs, d.get("ny_landmarks")),
        ny_W_L=_get_arr(arrs, d.get("ny_W_L")),
        ny_W_phi=_get_arr(arrs, d.get("ny_W_phi")),
        ny_phi_mean=_get_arr(arrs, d.get("ny_phi_mean")),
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
    lin_specs = {
        str(k): (
            _get_arr(arrs, v["mu_raw"]),  # type: ignore[arg-type]
            float(v["rms_row"]),
            _get_arr(arrs, v["mu_z"]),  # type: ignore[arg-type]
            _get_arr(arrs, v["W_proj"]),  # type: ignore[arg-type]
            int(v["out_dim"]),
            int(v["top_r2"]),
        )
        for k, v in d["lin_specs"].items()
    }
    quad_specs = {
        str(k): (
            int(v["r2"]),
            _get_arr(arrs, v["W_orth"]),  # type: ignore[arg-type]
            _get_arr(arrs, v["mu_q"]),  # type: ignore[arg-type]
            float(v["rms_q"]),
            _get_arr(arrs, v["mu_qc"]),  # type: ignore[arg-type]
            _get_arr(arrs, v["W_proj"]),  # type: ignore[arg-type]
            int(v["out_dim"]),
        )
        for k, v in d["quad_specs"].items()
    }
    sp_specs = {
        str(k): (
            _get_arr(arrs, v["keep_mask"]),  # type: ignore[arg-type]
            _get_arr(arrs, v["mu0"]),  # type: ignore[arg-type]
            _get_arr(arrs, v["sd_k"]),  # type: ignore[arg-type]
            [int(x) for x in v["ord_sp"]],
        )
        for k, v in d["sp_specs"].items()
    }
    hit_specs: list[tuple[Any, ...]] = []
    for h in d["hit_specs"]:
        vtag = str(h["vtag"])
        if vtag in ("lin", "lin_nl", "nl_lin", "nl_nl"):
            hit_specs.append(
                (
                    vtag,
                    str(h["nm_a"]),
                    str(h["nm_b"]),
                    _get_arr(arrs, h["M0"]),
                    _get_arr(arrs, h["w0"]),
                    float(h["sd0"]),
                    _get_arr(arrs, h["M1"]),
                    _get_arr(arrs, h["w1"]),
                    float(h["sd1"]),
                    float(h["sgn"]),
                )
            )
        else:
            hit_specs.append(
                (
                    vtag,
                    str(h["nm_a"]),
                    str(h["nm_b"]),
                    [(int(ii), int(jj)) for ii, jj in h["sp0"]],
                    _get_arr(arrs, h["wsp0"]),
                    [int(x) for x in h["aa0"]],
                    [int(x) for x in h["ab0"]],
                    _get_arr(arrs, h["wh0"]),
                    float(h["sd0"]),
                    [(int(ii), int(jj)) for ii, jj in h["sp1"]],
                    _get_arr(arrs, h["wsp1"]),
                    [int(x) for x in h["aa1"]],
                    [int(x) for x in h["ab1"]],
                    _get_arr(arrs, h["wh1"]),
                    float(h["sd1"]),
                    float(h["sgn"]),
                )
            )
    parent_specs = [
        (
            str(p["nm_p"]),
            _get_arr(arrs, p["u_avg"]),  # type: ignore[arg-type]
            float(p["mu_p"]),
            float(p["sd_p"]),
            float(p["sgn_p"]),
        )
        for p in d["parent_specs"]
    ]
    sp_d = d.get("sent_pool_spec")
    sent_pool_spec = (
        FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in sp_d["axes"]])
        if sp_d is not None
        else None
    )
    return CrossModalBilinearSpec(
        pool_block_map={str(k): [str(b) for b in v] for k, v in d["pool_block_map"].items()},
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

    def _dec_st(sd: Mapping[str, Any]) -> MKLStructKernelSpec:
        return MKLStructKernelSpec(
            block_name=str(sd["block_name"]),
            keep_mask=_get_arr(arrs, sd["keep_mask"]),  # type: ignore[arg-type]
            mu=_get_arr(arrs, sd["mu"]),  # type: ignore[arg-type]
            sd=_get_arr(arrs, sd["sd"]),  # type: ignore[arg-type]
            Xt=_get_arr(arrs, sd["Xt"]),  # type: ignore[arg-type]
            a2_t=_get_arr(arrs, sd["a2_t"]),  # type: ignore[arg-type]
            med_d2=float(sd["med_d2"]),
            med_d=float(sd["med_d"]),
            lex_mu_raw=_get_arr(arrs, sd.get("lex_mu_raw")),
            lex_rms_row=float(sd.get("lex_rms_row", 1.0)),
            lex_mu_z=_get_arr(arrs, sd.get("lex_mu_z")),
            lex_W_proj=_get_arr(arrs, sd.get("lex_W_proj")),
        )

    return MKLTransformSpec(
        struct_specs={str(k): _dec_st(v) for k, v in d["struct_specs"].items()},
        text_struct_specs={str(k): _dec_st(v) for k, v in d["text_struct_specs"].items()},
        sent_specs={
            str(k): MKLSentenceKernelSpec(
                kind=str(v["kind"]),
                gammas=tuple(float(g) for g in v["gammas"]),
                med_u=float(v["med_u"]),
                tr_unique_embeds=_get_arr(arrs, v["tr_unique_embeds"]),  # type: ignore[arg-type]
                tr_row_sent_weights=_get_arr(arrs, v["tr_row_sent_weights"]),  # type: ignore[arg-type]
                h_tr=_get_arr(arrs, v["h_tr"]),  # type: ignore[arg-type]
                nystrom_mode=bool(v.get("nystrom_mode", False)),
                ny_landmarks=_get_arr(arrs, v.get("ny_landmarks")),
                ny_W_L=_get_arr(arrs, v.get("ny_W_L")),
                ny_Z_pat_tr=_get_arr(arrs, v.get("ny_Z_pat_tr")),
            )
            for k, v in d["sent_specs"].items()
        },
        gram_projs=[
            MKLGramProjSpec(
                name=str(gp["name"]),
                src_kind=str(gp["src_kind"]),
                src_a=str(gp["src_a"]),
                src_b=str(gp["src_b"]),
                use_centered_left=bool(gp["use_centered_left"]),
                use_has_mask=bool(gp["use_has_mask"]),
                tr_col_mean=_get_arr(arrs, gp["tr_col_mean"]),  # type: ignore[arg-type]
                tr_grand_mean=float(gp["tr_grand_mean"]),
                h_tr=_get_arr(arrs, gp.get("h_tr")),
                lm_idx=_get_arr(arrs, gp.get("lm_idx")),
                inv_sq=_get_arr(arrs, gp["inv_sq"]),  # type: ignore[arg-type]
                s_fac=float(gp["s_fac"]),
                tied_blocks=[(int(lo), int(hi)) for lo, hi in gp["tied_blocks"]],
            )
            for gp in d["gram_projs"]
        ],
        block_order=tuple(str(b) for b in d["block_order"]),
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


def _dec_predictor(
    d: Mapping[str, Any] | None,
    arrs: Mapping[str, np.ndarray],
    lgbs: Mapping[str, str],
) -> Any:
    if d is None:
        return None
    k = str(d["kind"])
    obj: Any
    if k == "const":
        obj = ConstPredictor(value=float(d["value"]))
    elif k == "linear":
        obj = LinearPredictor(
            w=_get_arr(arrs, d["w"]),  # type: ignore[arg-type]
            b0=float(d["b0"]),
            is_binary=bool(d["is_binary"]),
            clip_eps=float(d["clip_eps"]),
            col_idx=_get_arr(arrs, d.get("col_idx")),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            center=_get_arr(arrs, d.get("center")),
            scale=_get_arr(arrs, d.get("scale")),
            clip_val=None if d.get("clip_val") is None else float(d["clip_val"]),
            w_sym=_get_arr(arrs, d.get("w_sym")),
            b0_sym=None if d.get("b0_sym") is None else float(d["b0_sym"]),
            anti_sym=bool(d["anti_sym"]),
            input_source=str(d["input_source"]),
        )
    elif k == "block_linear":
        obj = BlockLinearPredictor(
            block_order=tuple(str(b) for b in d["block_order"]),
            means={str(bk): _get_arr(arrs, ak) for bk, ak in d["means"].items()},  # type: ignore[misc]
            lambdas={str(bk): (float("inf") if v is None else float(v)) for bk, v in d["lambdas"].items()},
            coef=_get_arr(arrs, d["coef"]),  # type: ignore[arg-type]
            intercept=float(d["intercept"]),
            scales={str(bk): _get_arr(arrs, ak) for bk, ak in d.get("scales", {}).items()},  # type: ignore[misc]
            clip_val=None if d.get("clip_val") is None else float(d["clip_val"]),
            is_binary=bool(d["is_binary"]),
            use_scaled_w=bool(d["use_scaled_w"]),
            coef_sym=_get_arr(arrs, d.get("coef_sym")),
            intercept_sym=None if d.get("intercept_sym") is None else float(d["intercept_sym"]),
            clip_eps=float(d["clip_eps"]),
        )
    elif k == "lgbm":
        obj = PureLGBMPredictor(
            model_str=_get_lgb(lgbs, d.get("model_key")),
            is_binary=bool(d["is_binary"]),
            sym_model_str=_get_lgb(lgbs, d.get("sym_model_key")) or None,
            sym_mode=str(d["sym_mode"]),
            y_loc=float(d["y_loc"]),
            y_scale=float(d["y_scale"]),
            clip_eps=float(d["clip_eps"]),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "tree_forest":
        obj = PureTreeForestPredictor(
            children_left=_get_arr(arrs, d["children_left"]),  # type: ignore[arg-type]
            children_right=_get_arr(arrs, d["children_right"]),  # type: ignore[arg-type]
            feature=_get_arr(arrs, d["feature"]),  # type: ignore[arg-type]
            threshold=_get_arr(arrs, d["threshold"]),  # type: ignore[arg-type]
            value=_get_arr(arrs, d["value"]),  # type: ignore[arg-type]
            tree_offsets=_get_arr(arrs, d["tree_offsets"]),  # type: ignore[arg-type]
            is_binary=bool(d["is_binary"]),
            clip_eps=float(d["clip_eps"]),
            anti_sym_forest=_dec_predictor(d.get("anti_sym_forest"), arrs, lgbs),
            y_mean=float(d["y_mean"]),
            y_scale=float(d["y_scale"]),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "causal_forest":
        def _dec_grf(gd: Mapping[str, Any]) -> PackedGRFForest:
            return PackedGRFForest(
                children_left=_get_arr(arrs, gd["children_left"]),  # type: ignore[arg-type]
                children_right=_get_arr(arrs, gd["children_right"]),  # type: ignore[arg-type]
                feature=_get_arr(arrs, gd["feature"]),  # type: ignore[arg-type]
                threshold=_get_arr(arrs, gd["threshold"]),  # type: ignore[arg-type]
                precond=_get_arr(arrs, gd["precond"]),  # type: ignore[arg-type]
                jac=_get_arr(arrs, gd["jac"]),  # type: ignore[arg-type]
                tree_offsets=_get_arr(arrs, gd["tree_offsets"]),  # type: ignore[arg-type]
            )
        obj = PureCausalForestPredictor(
            cf_pos=_dec_grf(d["cf_pos"]),
            cf_neg=_dec_grf(d["cf_neg"]),
            y_scale=float(d.get("y_scale", 1.0)),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "resmlp":
        obj = PureResMLPPredictor(
            weights={str(wk): _get_arr(arrs, ak) for wk, ak in d["weights"].items()},  # type: ignore[misc]
            is_binary=bool(d["is_binary"]),
            y_loc=float(d["y_loc"]),
            y_scale=float(d["y_scale"]),
            clip_eps=float(d["clip_eps"]),
            sym_weights=(
                {str(wk): _get_arr(arrs, ak) for wk, ak in d["sym_weights"].items()}  # type: ignore[misc]
                if d.get("sym_weights") is not None
                else None
            ),
            sym_mode=str(d["sym_mode"]),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "pair_spline_v2":
        obj = PairSplinePredictorV2(
            scan_idx=_get_arr(arrs, d["scan_idx"]),  # type: ignore[arg-type]
            lin_idx=_get_arr(arrs, d["lin_idx"]),  # type: ignore[arg-type]
            sp_specs=[(int(c), int(ks), float(mu), float(sd), float(q)) for c, ks, mu, sd, q in d["sp_specs"]],
            pair_specs=[(int(i), int(j), float(mu), float(sd)) for i, j, mu, sd in d["pair_specs"]],
            tri_mode=str(d["tri_mode"]),
            tri_s3_idx=_get_arr(arrs, d.get("tri_s3_idx")),
            tri_m3=_get_arr(arrs, d.get("tri_m3")),
            tri_sd3=_get_arr(arrs, d.get("tri_sd3")),
            tri_dedup=_get_arr(arrs, d.get("tri_dedup")),
            tri_flips=_get_arr(arrs, d.get("tri_flips")),
            tri_specs=[(int(i), int(j), int(kk), float(mu), float(sd)) for i, j, kk, mu, sd in d["tri_specs"]],
            spline1d_specs=[
                Spline1DRBFSpec(
                    col_in_scan=int(sp1["col_in_scan"]),
                    qs=_get_arr(arrs, sp1["qs"]),  # type: ignore[arg-type]
                    hs=_get_arr(arrs, sp1["hs"]),  # type: ignore[arg-type]
                    mu=_get_arr(arrs, sp1["mu"]),  # type: ignore[arg-type]
                    sd=_get_arr(arrs, sp1["sd"]),  # type: ignore[arg-type]
                )
                for sp1 in d.get("spline1d_specs", [])
            ],
            head=_dec_predictor(d["head"], arrs, lgbs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "kernel_block":
        obj = KernelBlockPredictor(
            adapter=_dec_adapter(d.get("adapter"), arrs),
            mu_x=_get_arr(arrs, d.get("mu_x")),
            scale_x=_get_arr(arrs, d.get("scale_x")),
            maps=[
                (
                    str(md["name"]),
                    NystromKernelMapSpec(
                        kind=str(md["kind"]),
                        gamma=float(md["gamma"]),
                        sqrt_w=_get_arr(arrs, md.get("sqrt_w")),
                        landmarks=_get_arr(arrs, md["landmarks"]),  # type: ignore[arg-type]
                        proj=_get_arr(arrs, md["proj"]),  # type: ignore[arg-type]
                        rms=float(md["rms"]),
                    ),
                )
                for md in d["maps"]
            ],
            head=_dec_predictor(d["head"], arrs, lgbs),
            include_lin_block=bool(d["include_lin_block"]),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "additive_1d_rkhs":
        obj = Additive1DRKHSPredictor(
            sel_cols=_get_arr(arrs, d["sel_cols"]),  # type: ignore[arg-type]
            mu_j=_get_arr(arrs, d["mu_j"]),  # type: ignore[arg-type]
            sd_j=_get_arr(arrs, d["sd_j"]),  # type: ignore[arg-type]
            blocks=[
                (
                    str(bd["name"]),
                    float(bd["blk_rms"]),
                    [
                        Additive1DGridSpec(
                            col_loc=int(g["col_loc"]),
                            bw=float(g["bw"]),
                            grid=_get_arr(arrs, g["grid"]),  # type: ignore[arg-type]
                            W_g=_get_arr(arrs, g["W_g"]),  # type: ignore[arg-type]
                            mu_p=_get_arr(arrs, g["mu_p"]),  # type: ignore[arg-type]
                            rms=float(g["rms"]),
                        )
                        for g in bd["grids"]
                    ],
                )
                for bd in d["blocks"]
            ],
            head=_dec_predictor(d["head"], arrs, lgbs),
            anti_sym_head=_dec_predictor(d.get("anti_sym_head"), arrs, lgbs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "mr_huber":
        obj = MeanRecenterHuberPredictor(
            base_block=_dec_predictor(d.get("base_block"), arrs, lgbs),
            base_lgb=_dec_predictor(d.get("base_lgb"), arrs, lgbs),
            d0=float(d["d0"]),
            med_r=float(d["med_r"]),
            d_aux=int(d["d_aux"]),
            b0_s=float(d["b0_s"]),
            w_s=_get_arr(arrs, d.get("w_s")),
            b0_d=float(d["b0_d"]),
            w_d=_get_arr(arrs, d.get("w_d")),
            huber_coef=_get_arr(arrs, d.get("huber_coef")),
            huber_intercept=float(d.get("huber_intercept", 0.0)),
            use_huber_linear=bool(d.get("use_huber_linear", False)),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
        )
    elif k == "huber_r":
        obj = HuberRLearnerPredictor(
            jb=_dec_predictor(d["jb"], arrs, lgbs),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            psi_r=float(d["psi_r"]),
            coef=_get_arr(arrs, d["coef"]),  # type: ignore[arg-type]
        )
    elif k == "x_learner":
        obj = XLearnerPredictor(
            x0=_dec_predictor(d["x0"], arrs, lgbs),
            x1=_dec_predictor(d["x1"], arrs, lgbs),
        )
    elif k == "dina_logit":
        obj = DinaLogitPredictor(
            mode=str(d["mode"]),
            jb=_dec_predictor(d.get("jb"), arrs, lgbs),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
            w=_get_arr(arrs, d.get("w")),
            b0=float(d["b0"]),
            w_neg=_get_arr(arrs, d.get("w_neg")),
            b0_neg=float(d["b0_neg"]),
            top_ds=_get_arr(arrs, d.get("top_ds")),
            mu_ds=_get_arr(arrs, d.get("mu_ds")),
            sd_ds=_get_arr(arrs, d.get("sd_ds")),
            ecdf_specs=[
                (
                    int(es["j_loc"]),
                    _get_arr(arrs, es["u_vals"]),  # type: ignore[misc]
                    _get_arr(arrs, es["cdf_v"]),  # type: ignore[misc]
                    [(int(ih), float(mb), float(sb)) for ih, mb, sb in es["norm_specs"]],
                )
                for es in d.get("ecdf_specs", [])
            ],
            pair_specs=[(int(i), int(j), float(mp), float(sp)) for i, j, mp, sp in d.get("pair_specs", [])],
            th0=float(d["th0"]),
            n_steps=int(d["n_steps"]),
            eta=float(d["eta"]),
            gbdt_steps=[_dec_predictor(st, arrs, lgbs) for st in d.get("gbdt_steps", [])],
        )
    elif k == "pooled_s_block":
        obj = PooledSBlockPredictor(
            int_cols=_get_arr(arrs, d["int_cols"]),  # type: ignore[arg-type]
            mu_i=_get_arr(arrs, d["mu_i"]),  # type: ignore[arg-type]
            sd_i=_get_arr(arrs, d["sd_i"]),  # type: ignore[arg-type]
            head=_dec_predictor(d["head"], arrs, lgbs),
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
        )
    elif k == "pooled_s_wrapper":
        obj = PooledSWrapperPredictor(
            pos_model=_dec_predictor(d["pos_model"], arrs, lgbs),
            neg_model=_dec_predictor(d["neg_model"], arrs, lgbs),
            adapter=_dec_adapter(d.get("adapter"), arrs),
            col_idx=_get_arr(arrs, d.get("col_idx")),
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
            append_xmodal_parents=bool(d["append_xmodal_parents"]),
        )
    elif k == "pooled_s_mkl":
        obj = PooledSMKLPredictor(
            mkl_spec=_dec_mkl(d["mkl_spec"], arrs),  # type: ignore[arg-type]
            int_cols=_get_arr(arrs, d["int_cols"]),  # type: ignore[arg-type]
            mu_i=_get_arr(arrs, d["mu_i"]),  # type: ignore[arg-type]
            sd_i=_get_arr(arrs, d["sd_i"]),  # type: ignore[arg-type]
            signed_axes=[(str(bnm), int(j_ax)) for bnm, j_ax in d.get("signed_axes", [])],
            head=_dec_predictor(d["head"], arrs, lgbs),
        )
    elif k == "rmst_binned":
        obj = BinnedRMSTArmPredictor(
            jb_t=_dec_predictor(d["jb_t"], arrs, lgbs),
            jb_ev=_dec_predictor(d["jb_ev"], arrs, lgbs),
            adapter=_dec_adapter(d["adapter"], arrs),  # type: ignore[arg-type]
            bin_locs=_get_arr(arrs, d["bin_locs"]),  # type: ignore[arg-type]
            ev_mode=str(d["ev_mode"]),
            km=_get_arr(arrs, d["km"]),  # type: ignore[arg-type]
            b0=float(d.get("b0", 0.0)),
            w=_get_arr(arrs, d.get("w")),
            lgb_model_str=_get_lgb(lgbs, d.get("lgb_model_key")),
            ws=_get_arr(arrs, d.get("ws")),
        )
    elif k == "rmst_exact":
        def _dec_bc(bd: Mapping[str, Any] | None) -> BreslowCoefSpec | None:
            if bd is None:
                return None
            return BreslowCoefSpec(
                is_clipped=bool(bd["is_clipped"]),
                coef=_get_arr(arrs, bd["coef"]),  # type: ignore[arg-type]
                center=_get_arr(arrs, bd.get("center")),
                scale=_get_arr(arrs, bd.get("scale")),
            )

        def _dec_ci(cd: Mapping[str, Any] | None) -> CoxInterSpec | None:
            if cd is None:
                return None
            return CoxInterSpec(
                cols=_get_arr(arrs, cd["cols"]),  # type: ignore[arg-type]
                flips=_get_arr(arrs, cd["flips"]),  # type: ignore[arg-type]
                mu=_get_arr(arrs, cd["mu"]),  # type: ignore[arg-type]
                sd=_get_arr(arrs, cd["sd"]),  # type: ignore[arg-type]
            )

        def _dec_lgbh(ld: Mapping[str, Any] | None) -> ExactLGBHazardSpec | None:
            if ld is None:
                return None
            return ExactLGBHazardSpec(
                edges=_get_arr(arrs, ld["edges"]),  # type: ignore[arg-type]
                is_poisson=bool(ld["is_poisson"]),
                base_rate=float(ld["base_rate"]),
                bin_rates=_get_arr(arrs, ld.get("bin_rates")),
                model_str=_get_lgb(lgbs, ld.get("model_key")),
            )

        def _dec_pev(pd: Mapping[str, Any] | None) -> PooledRMSTEvSpec | None:
            if pd is None:
                return None
            return PooledRMSTEvSpec(
                jb_t=_dec_predictor(pd["jb_t"], arrs, lgbs),
                jb_ev=_dec_predictor(pd["jb_ev"], arrs, lgbs),
                adapter=_dec_adapter(pd["adapter"], arrs),  # type: ignore[arg-type]
                xmodal_spec=_dec_xmodal(pd.get("xmodal_spec"), arrs),
                z_keep_cols=_get_arr(arrs, pd.get("z_keep_cols")),
                int_cols=_get_arr(arrs, pd["int_cols"]),  # type: ignore[arg-type]
                int_mu=_get_arr(arrs, pd["int_mu"]),  # type: ignore[arg-type]
                int_sd=_get_arr(arrs, pd["int_sd"]),  # type: ignore[arg-type]
                ce_grid=_get_arr(arrs, pd["ce_grid"]),  # type: ignore[arg-type]
                pooled_sign=float(pd["pooled_sign"]),
                cox_pos_l0=_get_arr(arrs, pd.get("cox_pos_l0")),
                cox_pos_c=_dec_bc(pd.get("cox_pos_c")),
                cox_neg_l0=_get_arr(arrs, pd.get("cox_neg_l0")),
                cox_neg_c=_dec_bc(pd.get("cox_neg_c")),
                lgb_pos=_dec_lgbh(pd.get("lgb_pos")),
                lgb_neg=_dec_lgbh(pd.get("lgb_neg")),
                gam_t=_dec_predictor(pd.get("gam_t"), arrs, lgbs),
                gam_ev=_dec_predictor(pd.get("gam_ev"), arrs, lgbs),
            )

        obj = ExactRMSTArmPredictor(
            jb_t=_dec_predictor(d["jb_t"], arrs, lgbs),
            jb_ev=_dec_predictor(d["jb_ev"], arrs, lgbs),
            adapter=_dec_adapter(d["adapter"], arrs),  # type: ignore[arg-type]
            xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
            ev_grid=_get_arr(arrs, d["ev_grid"]),  # type: ignore[arg-type]
            v34_exact_rmst=bool(d["v34_exact_rmst"]),
            mix_survival=bool(d["mix_survival"]),
            ev_mode=str(d["ev_mode"]),
            ws=_get_arr(arrs, d["ws"]),  # type: ignore[arg-type]
            km=_get_arr(arrs, d["km"]),  # type: ignore[arg-type]
            ph_cols=_get_arr(arrs, d.get("ph_cols")),
            l0_ph=_get_arr(arrs, d.get("l0_ph")),
            c_ph=_dec_bc(d.get("c_ph")),
            l0_nph=_get_arr(arrs, d.get("l0_nph")),
            c_nph=_dec_bc(d.get("c_nph")),
            inter_spec=_dec_ci(d.get("inter_spec")),
            l0_inter=_get_arr(arrs, d.get("l0_inter")),
            c_inter=_dec_bc(d.get("c_inter")),
            lgb_spec=_dec_lgbh(d.get("lgb_spec")),
            pooled_ev=_dec_pev(d.get("pooled_ev")),
            gam_t=_dec_predictor(d.get("gam_t"), arrs, lgbs),
            gam_ev=_dec_predictor(d.get("gam_ev"), arrs, lgbs),
            lowdof_cols=_get_arr(arrs, d.get("lowdof_cols")),
            l0_lowdof=_get_arr(arrs, d.get("l0_lowdof")),
            c_lowdof=_dec_bc(d.get("c_lowdof")),
            l0_nph_lowdof=_get_arr(arrs, d.get("l0_nph_lowdof")),
            c_nph_lowdof=_dec_bc(d.get("c_nph_lowdof")),
            ipcw_gam=_dec_predictor(d.get("ipcw_gam"), arrs, lgbs),
            ipcw_gam_w=float(d.get("ipcw_gam_w", 0.0)),
        )
    else:
        raise ValueError(f"Unsupported predictor kind in archive: {k!r}")

    if "_input_bundle" in d:
        obj._input_bundle = str(d["_input_bundle"])
    if "_input_mat" in d:
        obj._input_mat = str(d["_input_mat"])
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
) -> CandidateStackSpec | None:
    if d is None:
        return None
    ss_d = d.get("sent_set_spec")
    return CandidateStackSpec(
        names=[str(s) for s in d["names"]],
        weights=_get_arr(arrs, d["weights"]),  # type: ignore[arg-type]
        models={str(nm): _dec_predictor(md, arrs, lgbs) for nm, md in d["models"].items()},
        cadence_weights=_get_arr(arrs, d.get("cadence_weights")),
        sent_set_spec=(
            FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in ss_d["axes"]])
            if ss_d is not None
            else None
        ),
        xmodal_spec=_dec_xmodal(d.get("xmodal_spec"), arrs),
        mkl_spec=_dec_mkl(d.get("mkl_spec"), arrs),
        hd_cols=_get_arr(arrs, d.get("hd_cols")),
        hd_wide=_get_arr(arrs, d.get("hd_wide")),
        adapter=_dec_adapter(d.get("adapter"), arrs),
        adapter_wide=_dec_adapter(d.get("adapter_wide"), arrs),
        cate_centers={str(k): float(v) for k, v in d.get("cate_centers", {}).items()},
        loc_m=float(d["loc_m"]),
        sc_m=float(d["sc_m"]),
        calibrator=_dec_calibrator(d.get("calibrator"), arrs),
        clip_lo=None if d.get("clip_lo") is None else float(d["clip_lo"]),
        clip_hi=None if d.get("clip_hi") is None else float(d["clip_hi"]),
        clip_cand_lo=None if d.get("clip_cand_lo") is None else float(d["clip_cand_lo"]),
        clip_cand_hi=None if d.get("clip_cand_hi") is None else float(d["clip_cand_hi"]),
        flip_prob_output=bool(d["flip_prob_output"]),
        use_logit_pool=bool(d.get("use_logit_pool", False)),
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


def _dec_fold_scaler(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> FoldScalerSpec | None:
    if d is None:
        return None
    return FoldScalerSpec(
        n_in=int(d["n_in"]),
        clip_value=float(d["clip_value"]),
        medians=_get_arr(arrs, d["medians"]),  # type: ignore[arg-type]
        loc1=_get_arr(arrs, d["loc1"]),  # type: ignore[arg-type]
        scale1=_get_arr(arrs, d["scale1"]),  # type: ignore[arg-type]
        loc2=_get_arr(arrs, d["loc2"]),  # type: ignore[arg-type]
        scale2=_get_arr(arrs, d["scale2"]),  # type: ignore[arg-type]
        keep_mask=_get_arr(arrs, d["keep_mask"]),  # type: ignore[arg-type]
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


def _dec_num_km(d: Mapping[str, Any] | None, arrs: Mapping[str, np.ndarray]) -> FittedNumKMSpec | None:
    if d is None:
        return None
    return FittedNumKMSpec(
        active=bool(d["active"]),
        center_mu=_get_arr(arrs, d.get("center_mu")),
        embs=_get_arr(arrs, d["embs"]),  # type: ignore[arg-type]
        unit_families=[str(s) for s in d["unit_families"]],
        slog_meds=_get_arr(arrs, d["slog_meds"]),  # type: ignore[arg-type]
        slog_iqrs=_get_arr(arrs, d["slog_iqrs"]),  # type: ignore[arg-type]
        is_tight=[bool(x) for x in d["is_tight"]],
        priors=_get_arr(arrs, d.get("priors")),
        eff_sim_threshold=float(d["eff_sim_threshold"]),
        use_vmf_bipartite=bool(d["use_vmf_bipartite"]),
        use_copy_forward_dedup=bool(d["use_copy_forward_dedup"]),
        use_wide_unit_scale=bool(d["use_wide_unit_scale"]),
        use_r10_tight_scale=bool(d["use_r10_tight_scale"]),
        cand_clusters=[int(c) for c in d["cand_clusters"]],
        kept_multi=[bool(m) for m in d["kept_multi"]],
        kept_bounds=[(float(lo), float(hi), bool(ul)) for lo, hi, ul in d["kept_bounds"]],
        kept_pos_log_bounds=[
            None if pb is None else (float(pb[0]), float(pb[1]))
            for pb in d["kept_pos_log_bounds"]
        ],
        val_scaler=_dec_fold_scaler(d["val_scaler"], arrs),  # type: ignore[arg-type]
        cad_scaler=_dec_fold_scaler(d["cad_scaler"], arrs),  # type: ignore[arg-type]
        r10_scale_aware=bool(d["r10_scale_aware"]),
        is_pos_scale=[bool(x) for x in d.get("is_pos_scale", [])],
        is_const_sink=[bool(x) for x in d.get("is_const_sink", [])],
        proto_embs=_get_arr(arrs, d.get("proto_embs")),
        proto_cluster_ids=_get_arr(arrs, d.get("proto_cluster_ids")),
        coarse_ecdf_specs=[
            (int(j), _get_arr(arrs, uk), _get_arr(arrs, ck))  # type: ignore[misc]
            for j, uk, ck in d.get("coarse_ecdf_specs", [])
        ],
        coarse_ec_scaler=_dec_fold_scaler(d.get("coarse_ec_scaler"), arrs),
        coarse_rbf_specs=[
            (int(j), _get_arr(arrs, uk), _get_arr(arrs, ck), [float(x) for x in ks], [float(x) for x in bws])  # type: ignore[misc]
            for j, uk, ck, ks, bws in d.get("coarse_rbf_specs", [])
        ],
        coarse_rbf_scaler=_dec_fold_scaler(d.get("coarse_rbf_scaler"), arrs),
        fine_embs=_get_arr(arrs, d.get("fine_embs")),
        fine_unit_families=[str(s) for s in d.get("fine_unit_families", [])],
        fine_slog_meds=_get_arr(arrs, d.get("fine_slog_meds")),
        fine_slog_iqrs=_get_arr(arrs, d.get("fine_slog_iqrs")),
        fine_is_tight=[bool(x) for x in d.get("fine_is_tight", [])],
        fine_priors=_get_arr(arrs, d.get("fine_priors")),
        fine_cand=[int(c) for c in d.get("fine_cand", [])],
        fine_bounds=[(float(lo), float(hi), bool(ul)) for lo, hi, ul in d.get("fine_bounds", [])],
        fine_val_scaler=_dec_fold_scaler(d.get("fine_val_scaler"), arrs),
        fine_ecdf_specs=[
            (int(j), _get_arr(arrs, uk), _get_arr(arrs, ck))  # type: ignore[misc]
            for j, uk, ck in d.get("fine_ecdf_specs", [])
        ],
        fine_ec_scaler=_dec_fold_scaler(d.get("fine_ec_scaler"), arrs),
        keep_cols=[int(j) for j in d.get("keep_cols", [])],
        val_names=[str(s) for s in d.get("val_names", [])],
        cad_names=[str(s) for s in d.get("cad_names", [])],
        include_cadence=bool(d.get("include_cadence", True)),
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
    return EncounterFeatureMap(
        names=tuple(str(s) for s in d["names"]),
        groups=tuple(str(s) for s in d["groups"]),
        _mode=d["mode"],
        _terms=tuple((int(src), str(val)) for src, val in d["terms"]),
        _keep=tuple(int(j) for j in d["keep"]),
        _means=tuple(float(v) for v in d["means"]),
        _scales=tuple(float(v) for v in d["scales"]),
        _rich=bool(d["rich"]),
        _pairs=tuple((str(a), str(b)) for a, b in d["pairs"]),
        _rate_priors=tuple(float(v) for v in d["rate_priors"]),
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
    ts_u = d.get("ts_universe", [[], [], []])
    return ModalityPresenceMap(
        names=tuple(str(s) for s in d["names"]),
        _ts_universe=(
            tuple(str(s) for s in ts_u[0]),
            tuple(str(s) for s in ts_u[1]),
            tuple(str(s) for s in ts_u[2]),
        ),
        _selected_ts_channels=tuple((int(s_idx), str(ch)) for s_idx, ch in d.get("selected_ts_channels", [])),
        _selected_tnum_keys=tuple(str(k) for k in d.get("selected_tnum_keys", [])),
        _keep=tuple(int(j) for j in d["keep"]),
        _means=np.asarray(d["means"], dtype=np.float64),
        _scales=np.asarray(d["scales"], dtype=np.float64),
        _clip=float(d.get("clip", 6.0)),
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


def _dec_fold(d: Mapping[str, Any], arrs: Mapping[str, np.ndarray], lgbs: Mapping[str, str]) -> FittedFoldState:
    return FittedFoldState(
        fold_k=int(d["fold_k"]),
        featurizer_state=_dec_feat_state(d["featurizer_state"], arrs),
        exclude_cadence=bool(d["exclude_cadence"]),
        num_km_spec=_dec_num_km(d.get("num_km_spec"), arrs),
        encounter_map=_dec_enc_map(d.get("encounter_map")),
        modality_presence_map=_dec_mod_map(d.get("modality_presence_map")),
        wide_keep_mask=_get_arr(arrs, d.get("wide_keep_mask")),
        wide_feature_names=[str(s) for s in d.get("wide_feature_names", [])],
        y_loc_k=float(d["y_loc_k"]),
        y_scale_k=float(d["y_scale_k"]),
        eta_clip_k=float(d["eta_clip_k"]),
        prop_stack=_dec_stack(d.get("prop_stack"), arrs, lgbs),
        prop_xmodal_spec=_dec_xmodal(d.get("prop_xmodal_spec"), arrs),
        arm0_stack=_dec_stack(d.get("arm0_stack"), arrs, lgbs),
        arm1_stack=_dec_stack(d.get("arm1_stack"), arrs, lgbs),
        arm0_pool_models={str(nm): _dec_predictor(md, arrs, lgbs) for nm, md in d.get("arm0_pool_models", {}).items()},
        arm1_pool_models={str(nm): _dec_predictor(md, arrs, lgbs) for nm, md in d.get("arm1_pool_models", {}).items()},
        pooled_s_sent_set_spec=(
            FittedSentenceSetSpec(axes=[_dec_sent_axis(ax, arrs) for ax in d["pooled_s_sent_set_spec"]["axes"]])
            if d.get("pooled_s_sent_set_spec") is not None
            else None
        ),
        rmst_arm0=_dec_predictor(d.get("rmst_arm0"), arrs, lgbs),
        rmst_arm1=_dec_predictor(d.get("rmst_arm1"), arrs, lgbs),
        arm0_cal=_dec_calibrator(d.get("arm0_cal"), arrs),
        arm1_cal=_dec_calibrator(d.get("arm1_cal"), arrs),
        cate_stack=_dec_stack(d.get("cate_stack"), arrs, lgbs),
        gamma_eb_in=float(d["gamma_eb_in"]),
        has_het_dir=bool(d["has_het_dir"]),
        ate_in=float(d["ate_in"]),
        use_fixed_midpoint_v33=bool(d["use_fixed_midpoint_v33"]),
        use_binary_arm_mid_direct=bool(d["use_binary_arm_mid_direct"]),
        mid_const_stack=_dec_stack(d.get("mid_const_stack"), arrs, lgbs),
        mid_const_recal=_dec_calibrator(d.get("mid_const_recal"), arrs),
        mid_const_post_cal=_dec_calibrator(d.get("mid_const_post_cal"), arrs),
        mid_het_stack=_dec_stack(d.get("mid_het_stack"), arrs, lgbs),
        mid_het_recal=_dec_calibrator(d.get("mid_het_recal"), arrs),
        stage6_projections={
            float(a): _dec_projection(pr_d, arrs)  # type: ignore[misc]
            for a, pr_d in d.get("stage6_projections", [])
        },
        use_residual_midpoint=bool(d["use_residual_midpoint"]),
        is_rmst=bool(d["is_rmst"]),
        is_binary=bool(d["is_binary"]),
        wide_cate_keep_mask=_get_arr(arrs, d.get("wide_cate_keep_mask")),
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


def _dec_positivity(d: Mapping[str, Any], arrs: Mapping[str, np.ndarray], lgbs: Mapping[str, str]) -> QueryPositivitySpec:
    return QueryPositivitySpec(
        active=bool(d["active"]),
        eta_clip_eff=float(d["eta_clip_eff"]),
        pos_q_thr_hi=None if d.get("pos_q_thr_hi") is None else float(d["pos_q_thr_hi"]),
        pos_q_thr_lo=None if d.get("pos_q_thr_lo") is None else float(d["pos_q_thr_lo"]),
        v35_enhanced=bool(d["v35_enhanced"]),
        use_feas_gates=bool(d["use_feas_gates"]),
        force_regime_a=bool(d["force_regime_a"]),
        prespecified_both_arms=(
            None if d.get("prespecified_both_arms") is None else [str(s) for s in d["prespecified_both_arms"]]
        ),
        detected_discrete_cell_specs=[
            ([int(c) for c in cols], [float(v) for v in vals], [(float(lo), float(sp)) for lo, sp in scs])
            for cols, vals, scs in d.get("detected_discrete_cell_specs", [])
        ],
        direct_col_maps={
            int(k): DirectSupportColMapSpec(
                col_idx=int(cm["col_idx"]),
                source=str(cm["source"]),
                raw_idx=int(cm["raw_idx"]),
                unique_vals=_get_arr(arrs, cm["unique_vals"]),  # type: ignore[arg-type]
                has_nan_code=bool(cm["has_nan_code"]),
                nan_code=float(cm["nan_code"]),
            )
            for k, cm in d.get("direct_col_maps", {}).items()
        },
        oof_tree_rules=[
            OOFPosTreeRuleSpec(
                forests=[_dec_predictor(f, arrs, lgbs) for f in r["forests"]],
                sel_cols=[_get_arr(arrs, sc) for sc in r["sel_cols"]],
                otsu_thrs=[_get_arr(arrs, ot) for ot in r["otsu_thrs"]],
                target_lids=[[int(x) for x in tl] for tl in r["target_lids"]],
                keep_pos_mask=_get_arr(arrs, r["keep_pos_mask"]),  # type: ignore[arg-type]
            )
            for r in d.get("oof_tree_rules", [])
        ],
        detected_lexical_tokens=[str(s) for s in d.get("detected_lexical_tokens", [])],
        empty_pair_rules=[
            EmptyPairRuleSpec(
                col_j=int(r["col_j"]),
                col_k=int(r["col_k"]),
                val_j=float(r["val_j"]),
                val_k=float(r["val_k"]),
            )
            for r in d.get("empty_pair_rules", [])
        ],
        encounter_support_map=_dec_enc_map(d.get("encounter_support_map")),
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
    return NeuralEncoderProvenance(
        active=bool(d["active"]),
        role=str(d["role"]),
        model_path=d.get("model_path"),
        weights_sha256=d.get("weights_sha256"),
        tokenizer_bundle_sha256=d.get("tokenizer_bundle_sha256"),
        tokenizer_json_sha256=d.get("tokenizer_json_sha256"),
        pooling=d.get("pooling"),
        max_length=None if d.get("max_length") is None else int(d["max_length"]),
        chunk_overlap=None if d.get("chunk_overlap") is None else int(d["chunk_overlap"]),
        external_custom=bool(d.get("external_custom", False)),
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
    """Persist FittedCohortState atomically with zero pickle and SHA-256 integrity."""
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
    use_dir = (
        bool(as_directory)
        if as_directory is not None
        else (raw_str.endswith(os.sep) or (target.exists() and target.is_dir()))
    )

    if use_dir:
        target.mkdir(parents=True, exist_ok=True)
        for fname, payload in (
            ("arrays.npz", npz_bytes),
            ("lgb_models.json", lgb_bytes),
            ("manifest.json", manifest_bytes),
        ):
            fd, tmp_nm = tempfile.mkstemp(prefix=f".{fname}.", suffix=".tmp", dir=str(target))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_nm, target / fname)
            except Exception:
                try:
                    os.unlink(tmp_nm)
                except OSError:
                    pass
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


def _validate_projection_dict(d: Mapping[str, Any], ctx: str, *, expected_bounded: bool | None = None) -> None:
    _check_exact_keys(d, _ALLOWED_PROJECTION_KEYS, ctx)
    _req_str(d, "mode", ctx, allowed=_ALLOWED_PROJECTION_MODES)
    is_b = _req_bool(d, "is_bounded", ctx)
    if expected_bounded is not None and is_b != expected_bounded:
        raise ValueError(f"{ctx}.is_bounded={is_b!r} contradicts state.is_bounded={expected_bounded!r}")
    lo = _req_float(d, "lo", ctx)
    hi = _req_float(d, "hi", ctx)
    if lo > hi:
        raise ValueError(f"{ctx}.lo ({lo}) > {ctx}.hi ({hi})")
    for k in ("psi0", "psi1", "lam0", "lam1", "lam_const", "tau_c", "upper_const", "shift_unbounded", "lam_d"):
        _req_float(d, k, ctx)
    _req_float(d, "logit_eps", ctx, strictly_pos=True, max_val=0.5, strictly_lt_max=True)
    _req_bool(d, "flat", ctx)
    _opt_float(d, "c0_override", ctx)
    _opt_float(d, "c1_override", ctx)
    _opt_float(d, "residual_mid_center", ctx)
    pbr = d["pre_bin_recal"]
    if pbr is not None and not isinstance(pbr, dict):
        raise ValueError(f"{ctx}.pre_bin_recal must be an object or null")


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


def _validate_estimator_config_types(est_cfg: Mapping[str, Any]) -> None:
    ctx = "manifest.state.estimator_config"
    for k, v in est_cfg.items():
        if not isinstance(k, str):
            raise ValueError(f"{ctx} keys must be strings")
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
            raise ValueError(f"Disallowed estimator_config keys in {ctx}: [{k!r}]")


def _validate_saved_state_schema(body: Mapping[str, Any]) -> None:
    """Validate complete saved-state schema, scalar types, ranges, and coupled inferential fields."""
    _check_exact_keys(body, _ALLOWED_STATE_KEYS, "manifest.state")

    est_cls = _req_str(body, "estimator_class", "manifest.state", non_empty=True)
    if est_cls not in _ALLOWED_ESTIMATOR_CLASSES:
        raise ValueError(f"Disallowed or unknown saved estimator_class: {est_cls!r}")
    _req_str(body, "method_name", "manifest.state", non_empty=True)
    est_cfg = _req_dict(body, "estimator_config", "manifest.state")
    _validate_estimator_config_types(est_cfg)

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
    _req_float(body, "gamma_bag_deploy", "manifest.state", min_val=0.0)
    out_scale = _req_float(body, "out_scale", "manifest.state", strictly_pos=True)
    eta_clip_eff = _req_float(
        body, "eta_clip_eff", "manifest.state", strictly_pos=True, max_val=0.5, strictly_lt_max=True
    )
    _req_float(body, "pi_hat_const", "manifest.state", min_val=0.0, max_val=1.0)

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
        if cate_abstained and cate_abstention_reason is None:
            raise ValueError("cate_abstained=True requires non-empty cate_abstention_reason")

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
    _req_bool(cs_d, "active", "manifest.state.capture_shift_spec")
    _req_int(cs_d, "n_ctx", "manifest.state.capture_shift_spec", min_val=0)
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

    ef_d = _req_dict(body, "encounter_feed_spec", "manifest.state")
    _check_exact_keys(ef_d, _ALLOWED_ENCOUNTER_FEED_KEYS, "manifest.state.encounter_feed_spec")
    _req_str(ef_d, "encounter_mode", "manifest.state.encounter_feed_spec", allowed=ENCOUNTER_MODES)
    for ek in ("ctx_seen_has_enc", "ctx_seen_populated"):
        elist = _req_list(ef_d, ek, "manifest.state.encounter_feed_spec")
        if not all(type(x) is bool for x in elist):
            raise ValueError(f"encounter_feed_spec.{ek} must contain only booleans")

    rf_d = _req_dict(body, "rmst_followup_spec", "manifest.state")
    _check_exact_keys(rf_d, _ALLOWED_RMST_FOLLOWUP_KEYS, "manifest.state.rmst_followup_spec")
    for rk in ("active", "marginal_failed", "conditional_failed"):
        _req_bool(rf_d, rk, "manifest.state.rmst_followup_spec")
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
    _req_float(
        ps_d, "eta_clip_eff", "manifest.state.positivity_spec", strictly_pos=True, max_val=0.5, strictly_lt_max=True
    )
    _opt_float(ps_d, "pos_q_thr_hi", "manifest.state.positivity_spec", min_val=0.0, max_val=1.0)
    _opt_float(ps_d, "pos_q_thr_lo", "manifest.state.positivity_spec", min_val=0.0, max_val=1.0)
    if ps_d["prespecified_both_arms"] is not None:
        pba = _req_list(ps_d, "prespecified_both_arms", "manifest.state.positivity_spec")
        if not all(isinstance(x, str) for x in pba):
            raise ValueError("positivity_spec.prespecified_both_arms must contain only strings")
    _req_list(ps_d, "detected_discrete_cell_specs", "manifest.state.positivity_spec")
    _req_dict(ps_d, "direct_col_maps", "manifest.state.positivity_spec")
    _req_list(ps_d, "oof_tree_rules", "manifest.state.positivity_spec")
    tok_l = _req_list(ps_d, "detected_lexical_tokens", "manifest.state.positivity_spec")
    if not all(isinstance(x, str) for x in tok_l):
        raise ValueError("positivity_spec.detected_lexical_tokens must contain only strings")
    _req_list(ps_d, "empty_pair_rules", "manifest.state.positivity_spec")
    if ps_d["encounter_support_map"] is not None and not isinstance(ps_d["encounter_support_map"], dict):
        raise ValueError("positivity_spec.encounter_support_map must be an object or null")
    _req_list(ps_d, "joint_univariate_rules", "manifest.state.positivity_spec")
    _req_list(ps_d, "joint_lexical_rules", "manifest.state.positivity_spec")

    s4_d = body["stage4_projection"]
    if not abstained:
        if not isinstance(s4_d, dict):
            raise ValueError("Non-abstained saved model requires non-null stage4_projection object")
        _validate_projection_dict(s4_d, "manifest.state.stage4_projection", expected_bounded=is_bounded)
    elif s4_d is not None:
        raise ValueError("Abstained saved model must have stage4_projection=None")

    folds_raw = _req_list(body, "folds", "manifest.state")
    if (not abstained) and len(folds_raw) < 1:
        raise ValueError("Non-abstained saved model requires at least 1 fitted fold")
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
        _req_dict(fd, "arm0_pool_models", f_ctx)
        _req_dict(fd, "arm1_pool_models", f_ctx)
        s6_list = _req_list(fd, "stage6_projections", f_ctx)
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
            _validate_projection_dict(
                s6_pair[1], f"{f_ctx}.stage6_projections[{s6_i}][1]", expected_bounded=is_bounded
            )

    extra = _req_dict(body, "base_extra_template", "manifest.state")
    if not all(isinstance(k, str) for k in extra.keys()):
        raise ValueError("manifest.state.base_extra_template keys must be strings")
    forbidden_extra = sorted(set(extra.keys()) & _STRIP_TOP_EXTRA_DROP)
    if forbidden_extra:
        raise ValueError(f"Forbidden stripped keys present in base_extra_template: {forbidden_extra}")
    for nk in _STRIP_TOP_EXTRA_NONE:
        if nk in extra and extra[nk] is not None:
            raise ValueError(f"base_extra_template.{nk} must be null on disk, got {type(extra[nk]).__name__}")

    # Coupled inferential validation (ATE, SE, CI, psi0, psi1, t_crit, nu_eff, SE components)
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
    if "eta_clip" in extra:
        ex_eta = _req_float(
            extra, "eta_clip", "manifest.state.base_extra_template", strictly_pos=True, max_val=0.5, strictly_lt_max=True
        )
        if abs(ex_eta - eta_clip_eff) > 1e-12:
            raise ValueError(
                f"base_extra_template.eta_clip ({ex_eta}) contradicts state.eta_clip_eff ({eta_clip_eff})"
            )

    if not abstained:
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
        nu_eff = _req_float(extra, "nu_eff", "manifest.state.base_extra_template", min_val=4.0)
        t_crit = _req_float(extra, "t_crit", "manifest.state.base_extra_template", strictly_pos=True)
        t_crit_exp = float(sp_stats.t.ppf(0.975, df=nu_eff))
        if abs(t_crit - t_crit_exp) > 1e-6:
            raise ValueError(
                f"Saved base_extra_template.t_crit ({t_crit}) inconsistent with t.ppf(0.975, df={nu_eff}) ({t_crit_exp})"
            )
        se_eif_raw = _req_float(extra, "se_eif_raw", "manifest.state.base_extra_template", min_val=0.0)
        se_fold_raw = _req_float(extra, "se_fold_raw", "manifest.state.base_extra_template", min_val=0.0)
        se_floor_raw = _req_float(extra, "se_boundary_floor_raw", "manifest.state.base_extra_template", min_val=0.0)
        se_comp_max = max(se_eif_raw, se_fold_raw, se_floor_raw)
        se_comp_upper = max(math.hypot(se_eif_raw, se_floor_raw), se_fold_raw, 1e-6 * out_scale)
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
                outcome_type == "continuous"
                and extra.get("zero_influence_warning") is True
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
        if body["use_feasibility_gates"] and isinstance(extra.get("feasibility"), dict):
            if extra["feasibility"].get("ate_abstained") is not False:
                raise ValueError("Non-abstained saved model contradicts base_extra_template.feasibility.ate_abstained")
    else:
        withheld = bool(body["v35_enhanced"] or extra.get("point_estimate_withheld") is True)
        scalar_vals = [body[k] for k in ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "psi0", "psi1")]
        if withheld:
            for k in ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "psi0", "psi1"):
                if body[k] is not None:
                    raise ValueError(
                        f"Withheld abstained saved model must have {k}=None, got {body[k]!r}"
                    )
        else:
            all_none = all(v is None for v in scalar_vals)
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
        stage4_projection=_dec_projection(body["stage4_projection"], arrs),
        folds=[_dec_fold(fd, arrs, lgbs) for fd in body["folds"]],
        positivity_spec=_dec_positivity(body["positivity_spec"], arrs, lgbs),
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
                _dec_num_km(nk_d, arrs) for nk_d in rf_d["followup_tnum_specs"]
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


def compute_saved_state_digest(path: str | Path) -> str:
    """Compute an independently retainable SHA-256 digest covering canonical state + arrays + LGB payloads.

    Produces the exact same 64-hex digest for atomic ``.zip`` and directory saves of the same state,
    after enforcing full fail-closed archive, NPZ, LightGBM, schema, decode, and member-consumption validation.
    """
    _, archive_digest = _load_fitted_state_with_digest(path)
    return archive_digest


def load_fitted_state(
    path: str | Path,
    *,
    expected_digest: str | None = None,
) -> FittedCohortState:
    """Load and SHA-256-verify FittedCohortState from atomic .zip archive or directory."""
    state, _ = _load_fitted_state_with_digest(path, expected_digest=expected_digest)
    return state


__all__ = [
    "FORMAT_VERSION",
    "compute_saved_state_digest",
    "compute_single_file_tokenizer_sha256",
    "load_fitted_state",
    "save_fitted_state",
    "verify_and_resolve_encoder_dir",
]
