#!/usr/bin/env python3
"""Reusable, auditable evaluation driver & summary builder for future frozen sealed suites (Astra 0b017be1 §5.3 / A0B-6).

Governance & Reproducibility Guarantees:
  1. The retirement registry excludes all consumed suites from blind evaluation.
     Explicitly authorized regression shards carry
     `blind_sealed_status = "RETIRED_CONSUMED_NOT_BLIND"`.
  2. Exact Wall-Time & Concurrency Accounting: Records per-shard `start_utc`, `end_utc`,
     `wall_time_sec`, `cuda_visible_devices`, `worker_concurrency_slot`, and top-level
     `calendar_wall_time_sec` separately from `sum_shard_wall_sec` (NEVER conflating summed
     concurrent shard wall-minutes with exclusive GPU-minutes!).
  3. Verifiable Per-Query Prediction Export: Optional `--save-predictions-dir` saves exact
     per-query arrays (`mu0`, `mu1`, `cate`, `propensity_q`) and summary scalars in `.npz` +
     metadata alongside `prediction_sha256` verification so an independent auditor can recompute
     `CausalPrediction.prediction_sha256()` and every score directly from disk.
  4. Explicit Conditional Denominators & Unconditional MIL Weight Medians: Summarizes every
     conditional metric (`ite_r`, `cate_cal_slope`) alongside its explicit `(n_defined, n_released)`
     denominator, CATE dispersion ratio (`pred_cate_sd / true_cate_sd`), flat-prediction collapse
     frequency, and unconditional MIL stack weights counting `0.0` in all eligible stacks while
     preserving `None` strictly for ineligible stacks (e.g., RMST arm-outcome models).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

import numpy as np

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy
from scripts.swarm.eval_multimodal_mil_baseline import (
    _STANDARD_PLAN_VERSION,
    _build_estimator,
    _extract_record,
    _method_name_for_variant,
    _peak_vram_gib,
    _planned_variants_for_study,
    _reset_peak_vram,
    _sanitize_json,
    _study_has_ctx_notes,
    _validate_and_sig_provenance,
    _validate_record_payload,
    capture_code_provenance,
)

# All consumed sealed_eval suites are permanently retired from blind evaluation.
# R1..R4/Power retired at 5ba62876 / 0b017be1; R5 v1 retired at 1e9b8a84 / 6012fbcd (Entry 32, runs: 0->1).
# R6 v1 was retired after the Round 4 trial.
RETIRED_CONSUMED_SEALED_SUITES: frozenset[str] = frozenset(
    {
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_power_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
        "adv_r5_sealed",
        "adv_r6_sealed",
        # Permanently closed in this legacy API. The dedicated Round 7
        # protocol alone authorizes one prospective launch and no reruns.
        "adv_r7_sealed",
        # Round 8 has a separate worker, authorization and evidence format.
        "adv_r8_sealed",
        # Round 9 sealed evaluation consumed on 2026-12-27 (26c2d843 + USER Option-B a60fe84f
        # 8-draw serialization hotfix addendum); permanently retired from blind evaluation.
        "adv_r9_sealed",
        # Round 10 sealed evaluation consumed on 2026-12-29 (4c2e7506, 768/768 ok, recovery_count=1,
        # authoritative_sealed_verified=True); permanently retired from blind evaluation.
        "adv_r10_sealed",
    }
)

# Active untouched fresh sealed suites (empty until a new locked suite is minted)
ACTIVE_FRESH_SEALED_SUITES: frozenset[str] = frozenset()

# Independently frozen suite authorization metadata (manifest key, canonical draw count, seed, MIL folds).
# NEVER trust submitted shard `n_draws` or arbitrary manifest-value membership for authoritative certification (P0-D04)!
ACTIVE_SUITE_SPECS: dict[str, dict[str, Any]] = {}
_READONLY_HISTORICAL_SUITE_SPECS: dict[str, dict[str, Any]] = {
    "adv_r5_sealed": {
        "expected_n_draws": 2,
        "manifest_key": "r5_manifest_sha256",
        "expected_truth_tier": "adversarial_healthcare_r5_sealed_eval",
        "expected_mil_inner_folds": 3,
        "expected_seed": 0,
    },
    "adv_r5_dev": {
        "expected_n_draws": 2,
        "manifest_key": "adv_r5_dev",
        "expected_truth_tier": "adversarial_healthcare_r5_dev",
        "expected_mil_inner_folds": 3,
        "expected_seed": 0,
    },
}


def _load_active_sealed_suite_laws(suite_name: str) -> list[Any]:
    raise ValueError(
        f"Unknown or retired sealed suite {suite_name!r}; active fresh suites={sorted(ACTIVE_FRESH_SEALED_SUITES)}"
    )


def _load_suite_laws_for_readonly_oracle_check(suite_name: str) -> list[Any] | None:
    """Load suite law objects strictly for read-only `.npz` score cross-checking (ZERO estimator runs)."""
    if suite_name == "adv_r5_sealed":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
            get_adversarial_healthcare_r5_sealed_eval_laws,
        )

        return list(get_adversarial_healthcare_r5_sealed_eval_laws())
    if suite_name == "adv_r5_dev":
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
            get_adversarial_healthcare_r5_dev_laws,
        )

        return list(get_adversarial_healthcare_r5_dev_laws())
    return None


def _evaluate_frozen_text_controls_for_study(study: FactualStudy, truth: Any, *, law_id: str, draw_idx: int) -> dict[str, Any]:
    """Run BOTH content_free_text_controls and tokenizer_surface_controls on a note-bearing study."""
    from benchmarks.swarm_bench_v1.content_free_text_controls import evaluate_content_free_surface_controls
    from benchmarks.swarm_bench_v1.tokenizer_surface_controls import evaluate_tokenizer_surface_controls

    has_partial_notes = bool(
        study.histories_ctx is not None
        and any(len(h.notes) == 0 for h in study.histories_ctx)
    )
    cf = evaluate_content_free_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    ts = evaluate_tokenizer_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    return _sanitize_json(
        {
            "study_id": study.study_id,
            "law_id": str(law_id),
            "draw_idx": int(draw_idx),
            "content_free_text_controls": cf,
            "tokenizer_surface_controls": ts,
        }
    )


def compute_unconditional_mil_weight_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Compute MIL weight summary preserving explicit 0.0 for eligible MIL stacks and None for non-MIL/ineligible stacks."""
    cfg = rec.get("estimator_config") if isinstance(rec.get("estimator_config"), Mapping) else {}
    is_mil_method = bool(cfg.get("use_neural_mil", False) or "mil" in str(rec.get("method", "")).lower())
    if not is_mil_method:
        return {
            "prop_mil_weight": None,
            "prop_stack_eligible": False,
            "arm0_mil_weight": None,
            "arm0_stack_eligible": False,
            "arm1_mil_weight": None,
            "arm1_stack_eligible": False,
            "cate_mil_weight": None,
            "cate_stack_eligible": False,
        }

    def _stack_mil_sum(wdict: Any) -> tuple[float | None, bool]:
        if not isinstance(wdict, Mapping) or len(wdict) == 0:
            return None, False  # Ineligible / empty stack (e.g., RMST arm-outcome models)
        return float(sum(float(v) for k, v in wdict.items() if "mil" in str(k).lower())), True

    prop_w, prop_elig = _stack_mil_sum(rec.get("prop_weights"))
    arm0_w, arm0_elig = _stack_mil_sum(rec.get("outcome_arm0_weights"))
    arm1_w, arm1_elig = _stack_mil_sum(rec.get("outcome_arm1_weights"))
    cate_w, cate_elig = _stack_mil_sum(rec.get("cate_weights"))
    return {
        "prop_mil_weight": prop_w,
        "prop_stack_eligible": prop_elig,
        "arm0_mil_weight": arm0_w,
        "arm0_stack_eligible": arm0_elig,
        "arm1_mil_weight": arm1_w,
        "arm1_stack_eligible": arm1_elig,
        "cate_mil_weight": cate_w,
        "cate_stack_eligible": cate_elig,
    }


_AUDIT_DIAG_SCHEMA_VERSION = "sealed_audit_diag_v2"
_RECORD_AUDIT_DIAG_KEYS = (
    "selected_alpha",
    "prop_weights",
    "outcome_arm0_weights",
    "outcome_arm1_weights",
    "cate_weights",
    "neural_text_active",
    "neural_numeric_active",
    "neural_mil_active",
    "neural_mil_inner_folds",
    "neural_mil_weights_sha256",
    "neural_mil_tokenizer_sha256",
    "balance_max_smd",
    # M1i P0-D04 (#857 M1h-MERGER): ALL 17 remaining `_extract_record` `pred.extra` fields!
    "neural_mil_requested_mode",
    "neural_mil_mode",
    "neural_mil_integration_mode",
    "neural_mil_sl_active_folds",
    "neural_mil_effective_unfreeze_layers",
    "neural_mil_device_used",
    "neural_mil_n_features",
    "neural_mil_dina_accepted_folds",
    "neural_mil_dina_accepted_fits",
    "neural_mil_dina_total_fits",
    "neural_mil_encode_time_s",
    "neural_mil_fit_time_s",
    "n_num_km_clusters_mean",
    "num_km_anisotropy_centering_applied",
    "num_km_eff_sim_threshold",
    "num_km_eff_seed_stop_sim",
    "num_km_eff_merge_sim",
)
_EXACT_AUDIT_DIAG_KEYS = frozenset(
    {
        "schema_version",
        "oof_selection",
        *_RECORD_AUDIT_DIAG_KEYS,
        "riesz_weights_arm0",
        "riesz_weights_arm1",
        "riesz_ess_arm0",
        "riesz_ess_arm1",
        "riesz_balance_residual_arm0",
        "riesz_balance_residual_arm1",
        "riesz_sum_inv_median_dev",
        "riesz_sum_inv_max_dev",
        "nu_ipw",
        "ess_ate_harmonic_diag",
        "query_positivity_supported",
        "followup_unsupported_query_mask",
        "rmst_support_lrt_diag",
        "unassessed_small_cell_warning",
        "sentence_nystrom_active",
    }
)
_REQUIRED_AUDIT_DIAG_KEYS = _EXACT_AUDIT_DIAG_KEYS
_STANDARD_ARTIFACT_INVENTORY_KEYS = frozenset(
    {
        "file",
        "study_id",
        "method",
        "seed",
        "prediction_sha256",
        "audit_diagnostics_sha256",
        "prediction_bundle_sha256",
        "npz_file_sha256",
        "abstained",
        "n_q",
    }
)
_ORACLE_SCORE_CHECK_KEYS = (
    "input_digest",
    "n_ctx",
    "n_q",
    "d_manual",
    "has_notes",
    "is_null_cate",
    "outcome_type",
    "modality",
    "outcome_scale",
    "hte_power_regime",
    "identification_stratum",
    "abstained",
    "abstention_reason",
    "manski_ate_bound",
    "manski_covers_ate_pop",
    "manski_bound_width",
    "ate_true_pop",
    "ate_true_query",
    "ate_pred",
    "ate_bias_pop",
    "ate_abs_err_pop",
    "ate_se",
    "ate_ci_low",
    "ate_ci_high",
    "ate_cov_pop",
    "ate_cov_query",
    "ate_eif_se_n",
    "prop_r",
    "prop_r2",
    "mu0_r",
    "mu1_r",
    "ite_r",
    "ite_spearman",
    "pehe",
    "flat_pehe",
    "centered_pehe",
    "query_cate_mean_pred",
    "query_cate_mean_true",
    "query_cate_mean_bias",
    "het_skill",
    "cate_r2",
    "cate_cal_slope",
    "qini_ratio",
    "autoc_ratio",
    "pred_cate_sd",
    "true_cate_sd",
    "arm_auroc_ratio",
    "arm_excess_brier",
    "arm_ece_mean_norm",
    "arm_r2_ratio",
    "cont_r2_ratio",
    "rmst_r2_ratio",
)
# Closed 96-key ACTIVE record schema (M1j P0-D04: kills extra conflicting keys like `oof_selection` /
# `riesz_weights_arm0` AND omitted required keys like `suite`, `seed`, `runtime_sec`, `peak_vram_gib`!)
_ACTIVE_RECORD_EXACT_KEYS = frozenset(
    {
        "study_id",
        "method",
        "seed",
        "suite",
        "law_id",
        "draw_idx",
        "prediction_sha256",
        "runtime_sec",
        "peak_vram_gib",
        "use_neural_text_effective",
        "estimator_config",
        "code_provenance",
        "mil_weight_summary",
        "audit_diagnostics_sha256",
        "prediction_bundle_sha256",
        *_ORACLE_SCORE_CHECK_KEYS,
        *_RECORD_AUDIT_DIAG_KEYS,
    }
)
_ALLOWED_MIL_MODES = frozenset({"tier1_frozen", "tier2_unfrozen"})
_ALLOWED_MIL_INTEGRATION_MODES = frozenset({"superlearner", "superlearner_repr", "concat_legacy"})
_EMISSION_COMMITMENT_SCHEMA_VERSION = "emission_commitment_v1"


def _is_valid_json_nested_value(val: Any, *, depth: int = 0) -> bool:
    """Validate finite JSON-safe recursive diagnostic values (handles nested dicts/lists like `rmst_support_lrt_diag`)."""
    if depth > 12:
        return False
    if val is None or type(val) is bool or _is_strict_int(val) or isinstance(val, str):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    if type(val) is list:
        return all(_is_valid_json_nested_value(el, depth=depth + 1) for el in val)
    if isinstance(val, Mapping):
        return all(isinstance(k, str) and _is_valid_json_nested_value(v, depth=depth + 1) for k, v in val.items())
    return False


def _validate_simplex_weight_dict(
    wdict: Any,
    *,
    field_name: str,
    rk_art: Any,
    allow_mil_keys: bool,
) -> None:
    """Strictly validate a stack/Riesz weight dict (`None`, empty `{}`, or `str -> float in [0, 1]` summing to 1.0)."""
    if wdict is None:
        return
    if not isinstance(wdict, Mapping):
        raise ValueError(f"ACTIVE {field_name} must be mapping or None for {rk_art}, got {type(wdict).__name__}")
    for w_name, w_val in wdict.items():
        if (
            not isinstance(w_name, str)
            or not w_name.strip()
            or isinstance(w_val, bool)
            or not isinstance(w_val, float)
            or not math.isfinite(w_val)
            or not (0.0 <= w_val <= 1.0)
        ):
            raise ValueError(
                f"ACTIVE {field_name}[{w_name!r}] must be non-empty str->finite float in [0.0, 1.0] for {rk_art}, got={w_val!r}"
            )
        if not allow_mil_keys and "mil" in w_name.lower():
            raise ValueError(
                f"ACTIVE non-MIL method cannot contain MIL weight key {w_name!r} in {field_name} for {rk_art}"
            )
    if len(wdict) > 0:
        w_sum = float(sum(wdict.values()))
        if not math.isclose(w_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"ACTIVE {field_name} weights must sum to 1.0 for {rk_art}, got sum={w_sum!r}")


_OOF_SELECTION_ALLOWED_KEYS = frozenset(
    {
        "z_margin",
        "require_orthogonal_rloss",
        "selected_alpha_pre_collapse",
        "selected_alpha",
        "collapsed_to_s2",
        "alpha_scores",
        "alpha_grid",
        "oof_loss_by_alpha",
        "oof_r_loss_gain_by_alpha",
        "opened",
        "bag_amb_unit",
        "krogh_vedelsby_bag_amb_unit",
    }
)
_OOF_ALPHA_SCORE_ALLOWED_KEYS = frozenset(
    {
        "mean_diff",
        "se_diff",
        "z_improv",
        "arms_ok",
        "accepted",
        "skip_reason",
        "orth_rloss_mean_diff",
        "orth_rloss_se_diff",
        "orth_rloss_z_improv",
        "orth_rloss_ok",
    }
)
_RMST_LRT_EXACT_KEYS = frozenset(
    {
        "active",
        "calibration_note",
        "n_arms",
        "n_streams",
        "streams",
        "q_grid",
        "checkpoints",
        "m_tot",
        "m_b1",
        "m_b2_lrt",
        "m_b2_comp",
        "n_hits",
        "best_observed",
    }
)
_R9_SCHEMA_MARKERS = (
    "feasibility",
    "query_structural_supported",
    "cate_abstained",
    "capture_state_shift",
    "ctx_ate_coherence_err",
    "ctx_mu0_proj",
)


def _is_r9_extra(ex: Any) -> bool:
    return bool(isinstance(ex, Mapping) and any(rk in ex for rk in _R9_SCHEMA_MARKERS))


def _validate_oof_selection_schema(oof_sel: Any, *, rk_art: Any) -> None:
    """Strictly validate nested oof_selection semantic schema (P0-03B Part B)."""
    if not isinstance(oof_sel, Mapping) or not _is_valid_json_nested_value(oof_sel):
        raise ValueError(
            f"ACTIVE oof_selection must be valid JSON mapping or None for {rk_art}, got={type(oof_sel).__name__}"
        )
    extra_keys = set(oof_sel.keys()) - _OOF_SELECTION_ALLOWED_KEYS
    if extra_keys:
        raise ValueError(
            f"ACTIVE oof_selection contains unexpected keys {sorted(extra_keys)} for {rk_art}"
        )
    if "z_margin" in oof_sel:
        zm = oof_sel["z_margin"]
        if isinstance(zm, bool) or not isinstance(zm, (int, float)) or not math.isfinite(float(zm)) or float(zm) < 0.0:
            raise ValueError(f"ACTIVE oof_selection.z_margin invalid for {rk_art}: {zm!r}")
    for bk in ("require_orthogonal_rloss", "collapsed_to_s2", "opened"):
        if bk in oof_sel and type(oof_sel[bk]) is not bool:
            raise ValueError(f"ACTIVE oof_selection.{bk} must be strict bool for {rk_art}, got={oof_sel[bk]!r}")
    for ak in ("selected_alpha", "selected_alpha_pre_collapse"):
        if ak in oof_sel and oof_sel[ak] is not None:
            av = oof_sel[ak]
            if isinstance(av, bool) or not isinstance(av, (int, float)) or not math.isfinite(float(av)) or not (0.0 <= float(av) <= 1.0):
                raise ValueError(f"ACTIVE oof_selection.{ak} must be finite float in [0, 1] for {rk_art}, got={av!r}")
    for bak in ("bag_amb_unit", "krogh_vedelsby_bag_amb_unit"):
        if bak in oof_sel and oof_sel[bak] is not None:
            bv = oof_sel[bak]
            if isinstance(bv, bool) or not isinstance(bv, (int, float)) or not math.isfinite(float(bv)) or float(bv) < 0.0:
                raise ValueError(f"ACTIVE oof_selection.{bak} invalid for {rk_art}: {bv!r}")
    for lk in ("alpha_grid", "oof_loss_by_alpha", "oof_r_loss_gain_by_alpha"):
        if lk in oof_sel and oof_sel[lk] is not None:
            lv = oof_sel[lk]
            if type(lv) is not list or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
                for x in lv
            ):
                raise ValueError(f"ACTIVE oof_selection.{lk} must be list[finite float] for {rk_art}")
    if "alpha_scores" in oof_sel:
        asc = oof_sel["alpha_scores"]
        if not isinstance(asc, Mapping):
            raise ValueError(
                f"ACTIVE oof_selection.alpha_scores must be mapping for {rk_art}, got={type(asc).__name__}"
            )
        for alpha_k, entry in asc.items():
            if not isinstance(alpha_k, str) or not isinstance(entry, Mapping):
                raise ValueError(
                    f"ACTIVE oof_selection.alpha_scores[{alpha_k!r}] must be str->mapping for {rk_art}"
                )
            bad_e = set(entry.keys()) - _OOF_ALPHA_SCORE_ALLOWED_KEYS
            if bad_e:
                raise ValueError(
                    f"ACTIVE oof_selection.alpha_scores[{alpha_k!r}] unexpected keys {sorted(bad_e)} for {rk_art}"
                )
            for nb_k in ("mean_diff", "se_diff", "z_improv", "orth_rloss_mean_diff", "orth_rloss_se_diff", "orth_rloss_z_improv"):
                if nb_k in entry and entry[nb_k] is not None:
                    nv = entry[nb_k]
                    if isinstance(nv, bool) or not isinstance(nv, (int, float)) or not math.isfinite(float(nv)):
                        raise ValueError(
                            f"ACTIVE oof_selection.alpha_scores[{alpha_k!r}].{nb_k} invalid for {rk_art}: {nv!r}"
                        )
            for bb_k in ("arms_ok", "accepted", "orth_rloss_ok"):
                if bb_k in entry and entry[bb_k] is not None and type(entry[bb_k]) is not bool:
                    raise ValueError(
                        f"ACTIVE oof_selection.alpha_scores[{alpha_k!r}].{bb_k} must be bool/None for {rk_art}"
                    )
            if "skip_reason" in entry and entry["skip_reason"] is not None and not isinstance(entry["skip_reason"], str):
                raise ValueError(
                    f"ACTIVE oof_selection.alpha_scores[{alpha_k!r}].skip_reason must be str/None for {rk_art}"
                )


def _validate_rmst_support_lrt_diag_schema(rmst_lrt: Any, *, rk_art: Any) -> None:
    """Strictly validate exact 13-key rmst_support_lrt_diag semantic schema (P0-03B Part B)."""
    if not isinstance(rmst_lrt, Mapping) or not _is_valid_json_nested_value(rmst_lrt):
        raise ValueError(
            f"ACTIVE rmst_support_lrt_diag must be valid JSON mapping or None for {rk_art}, got={type(rmst_lrt).__name__}"
        )
    got_k = set(rmst_lrt.keys())
    if got_k != _RMST_LRT_EXACT_KEYS:
        raise ValueError(
            f"ACTIVE rmst_support_lrt_diag schema mismatch for {rk_art}: "
            f"missing={sorted(_RMST_LRT_EXACT_KEYS - got_k)}, extra={sorted(got_k - _RMST_LRT_EXACT_KEYS)}"
        )
    if type(rmst_lrt["active"]) is not bool:
        raise ValueError(f"ACTIVE rmst_support_lrt_diag.active must be bool for {rk_art}")
    if not isinstance(rmst_lrt["calibration_note"], str):
        raise ValueError(f"ACTIVE rmst_support_lrt_diag.calibration_note must be str for {rk_art}")
    for ik in ("n_arms", "n_streams", "m_tot", "m_b1", "m_b2_lrt", "m_b2_comp", "n_hits"):
        iv = rmst_lrt[ik]
        if not _is_strict_int(iv) or iv < 0:
            raise ValueError(f"ACTIVE rmst_support_lrt_diag.{ik} must be non-negative int for {rk_art}, got={iv!r}")
    for flk in ("q_grid", "checkpoints"):
        lv = rmst_lrt[flk]
        if type(lv) is not list or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x))
            for x in lv
        ):
            raise ValueError(f"ACTIVE rmst_support_lrt_diag.{flk} must be list[finite float] for {rk_art}")
    st_v = rmst_lrt["streams"]
    if st_v is not None and not isinstance(st_v, (list, Mapping)):
        raise ValueError(f"ACTIVE rmst_support_lrt_diag.streams must be list/mapping/None for {rk_art}")
    bo_v = rmst_lrt["best_observed"]
    if bo_v is not None:
        if not isinstance(bo_v, Mapping) or any(
            not isinstance(bk, str) or isinstance(bv, (list, Mapping))
            for bk, bv in bo_v.items()
        ):
            raise ValueError(f"ACTIVE rmst_support_lrt_diag.best_observed must be str->scalar mapping/None for {rk_art}")


def _compute_audit_diagnostics_sha256(audit_diag: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over the versioned inference-relevant audit_diagnostics_json payload (M1h P0-D04)."""
    blob = json.dumps(_sanitize_json(dict(audit_diag)), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _compute_prediction_bundle_sha256(pred_digest: str, audit_diag_sha256: str) -> str:
    """Bind prediction array digest + versioned diagnostic digest into a single SHA-256 commitment (M1h P0-D04)."""
    return hashlib.sha256(f"{pred_digest}|{audit_diag_sha256}".encode("utf-8")).hexdigest()


def save_prediction_artifact(
    pred: CausalPrediction,
    out_dir: Path,
    *,
    suite: str,
    study_id: str,
    method: str,
    seed: int,
) -> dict[str, Any]:
    """Persist per-query prediction arrays & digest metadata for exact independent hash/score verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = f"{suite}__{study_id}__{method}__s{int(seed)}".replace("/", "_")
    npz_path = out_dir / f"{safe_stem}.npz"
    ex = pred.extra if isinstance(pred.extra, Mapping) else {}
    digest_extra = {
        "abstained": bool(ex.get("abstained", False)),
        "point_estimate_withheld": bool(ex.get("point_estimate_withheld", False)),
        "abstention_reason": ex.get("abstention_reason"),
        "identification_bounds": ex.get("identification_bounds"),
    }
    has_prop = pred.propensity_q is not None
    # Extended versioned read-only audit payload (M1i P0-D04): backward-compatible with archived R5
    # `.npz` files while authenticating the COMPLETE 46-key closed inference-relevant diagnostic payload on ACTIVE runs!
    audit_diag = _sanitize_json(
        {
            "schema_version": _AUDIT_DIAG_SCHEMA_VERSION,
            "selected_alpha": ex.get("selected_alpha"),
            "oof_selection": ex.get("oof_selection"),
            "prop_weights": ex.get("prop_weights"),
            "outcome_arm0_weights": ex.get("outcome_arm0_weights"),
            "outcome_arm1_weights": ex.get("outcome_arm1_weights"),
            "cate_weights": ex.get("cate_weights"),
            "neural_text_active": ex.get("neural_text_active"),
            "neural_numeric_active": ex.get("neural_numeric_active"),
            "neural_mil_active": ex.get("neural_mil_active"),
            "neural_mil_inner_folds": ex.get("neural_mil_inner_folds"),
            "neural_mil_weights_sha256": ex.get("neural_mil_weights_sha256"),
            "neural_mil_tokenizer_sha256": ex.get("neural_mil_tokenizer_sha256"),
            "balance_max_smd": ex.get("balance_max_smd_all"),
            "neural_mil_requested_mode": ex.get("neural_mil_requested_mode"),
            "neural_mil_mode": ex.get("neural_mil_mode"),
            "neural_mil_integration_mode": ex.get("neural_mil_integration_mode"),
            "neural_mil_sl_active_folds": ex.get("neural_mil_sl_active_folds"),
            "neural_mil_effective_unfreeze_layers": ex.get("neural_mil_effective_unfreeze_layers"),
            "neural_mil_device_used": ex.get("neural_mil_device_used"),
            "neural_mil_n_features": ex.get("neural_mil_n_features"),
            "neural_mil_dina_accepted_folds": ex.get("neural_mil_dina_accepted_folds"),
            "neural_mil_dina_accepted_fits": ex.get("neural_mil_dina_accepted_fits"),
            "neural_mil_dina_total_fits": ex.get("neural_mil_dina_total_fits"),
            "neural_mil_encode_time_s": ex.get("neural_mil_encode_time_s"),
            "neural_mil_fit_time_s": ex.get("neural_mil_fit_time_s"),
            "n_num_km_clusters_mean": ex.get("n_num_km_clusters_mean"),
            "num_km_anisotropy_centering_applied": ex.get("num_km_anisotropy_centering_applied"),
            "num_km_eff_sim_threshold": ex.get("num_km_eff_sim_threshold"),
            "num_km_eff_seed_stop_sim": ex.get("num_km_eff_seed_stop_sim"),
            "num_km_eff_merge_sim": ex.get("num_km_eff_merge_sim"),
            "riesz_weights_arm0": ex.get("riesz_weights_arm0"),
            "riesz_weights_arm1": ex.get("riesz_weights_arm1"),
            "riesz_ess_arm0": ex.get("riesz_ess_arm0"),
            "riesz_ess_arm1": ex.get("riesz_ess_arm1"),
            "riesz_balance_residual_arm0": ex.get("riesz_balance_residual_arm0"),
            "riesz_balance_residual_arm1": ex.get("riesz_balance_residual_arm1"),
            "riesz_sum_inv_median_dev": ex.get("riesz_sum_inv_median_dev"),
            "riesz_sum_inv_max_dev": ex.get("riesz_sum_inv_max_dev"),
            "nu_ipw": ex.get("nu_ipw"),
            "ess_ate_harmonic_diag": ex.get("ess_ate_harmonic_diag"),
            "query_positivity_supported": ex.get("query_positivity_supported"),
            "followup_unsupported_query_mask": ex.get("followup_unsupported_query_mask"),
            "rmst_support_lrt_diag": ex.get("rmst_support_lrt_diag"),
            "unassessed_small_cell_warning": ex.get("unassessed_small_cell_warning"),
            "sentence_nystrom_active": ex.get("sentence_nystrom_active"),
        }
    )
    is_r9 = _is_r9_extra(ex)
    pred_digest_v2: str | None = None
    pred_digest_v3: str | None = None
    pred_digest_version: str | None = None
    if is_r9:
        dig_params = inspect.signature(pred.digest).parameters
        if "version" not in dig_params or "strict" not in dig_params:
            raise ValueError(
                f"R9 prediction artifact for {study_id}:{method} requires CausalPrediction.digest(..., version=..., strict=True)"
            )
        # P0-04C: Separate explicit strict v2 and strict v3 digests cleanly — never store v3 under v2!
        pred_digest_v2 = str(pred.digest(study_id, method, version="v2", strict=True))
        pred_digest_v3 = str(pred.digest(study_id, method, version="v3", strict=True))
        pred_digest_version = "v3"
        pred_sha = pred_digest_v3
        r9_extra_str = json.dumps(dict(ex), sort_keys=True, separators=(",", ":"), allow_nan=False)
    else:
        pred_sha = pred.digest(study_id, method)
        r9_extra_str = None
    audit_diag_sha = _compute_audit_diagnostics_sha256(audit_diag)
    bundle_sha = _compute_prediction_bundle_sha256(pred_sha, audit_diag_sha)
    oof_raw = ex.get("_oof_audit_arrays") if isinstance(ex.get("_oof_audit_arrays"), Mapping) else {}
    digest_meta_payload: dict[str, Any] = {
        "study_id": study_id,
        "method": method,
        "extra": digest_extra,
        "audit_diagnostics_sha256": audit_diag_sha,
        "prediction_bundle_sha256": bundle_sha,
    }
    if pred_digest_version is not None:
        digest_meta_payload["prediction_digest_version"] = pred_digest_version
    if pred_digest_v2 is not None:
        digest_meta_payload["prediction_digest_v2"] = pred_digest_v2
    if pred_digest_v3 is not None:
        digest_meta_payload["prediction_digest_v3"] = pred_digest_v3
    save_kw: dict[str, Any] = {
        "mu0": np.asarray(pred.mu0, dtype=np.float64),
        "mu1": np.asarray(pred.mu1, dtype=np.float64),
        "cate": np.asarray(pred.cate, dtype=np.float64),
        "propensity_q": np.asarray(pred.propensity_q, dtype=np.float64) if has_prop else np.zeros(0, dtype=np.float64),
        "has_propensity_q": np.asarray([1 if has_prop else 0], dtype=np.int8),
        "scalars": np.asarray(
            [float(pred.ate), float(pred.ate_se), float(pred.ate_ci_low), float(pred.ate_ci_high)],
            dtype=np.float64,
        ),
        "digest_meta_json": np.asarray(
            json.dumps(
                _sanitize_json(digest_meta_payload),
                sort_keys=True,
                allow_nan=False,
            )
        ),
        "audit_diagnostics_json": np.asarray(json.dumps(audit_diag, sort_keys=True, allow_nan=False)),
    }
    if r9_extra_str is not None:
        save_kw["r9_extra_json"] = np.asarray(r9_extra_str)
    for arr_k in ("e_oof", "alpha0_oof", "alpha1_oof", "mu0_oof", "mu1_oof"):
        if arr_k in oof_raw and oof_raw[arr_k] is not None:
            save_kw[arr_k] = np.asarray(oof_raw[arr_k], dtype=np.float64)
    np.savez_compressed(npz_path, **save_kw)
    npz_file_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    art_out: dict[str, Any] = {
        "file": npz_path.name,
        "study_id": study_id,
        "method": method,
        "seed": int(seed),
        "prediction_sha256": pred_sha,
        "audit_diagnostics_sha256": audit_diag_sha,
        "prediction_bundle_sha256": bundle_sha,
        "npz_file_sha256": npz_file_sha,
        "abstained": bool(digest_extra["abstained"]),
        "n_q": int(len(pred.cate)),
    }
    if pred_digest_v2 is not None:
        art_out["prediction_digest_v2"] = pred_digest_v2
    if pred_digest_v3 is not None:
        art_out["prediction_digest_v3"] = pred_digest_v3
    return art_out


def _load_prediction_from_npz(npz_path: Path) -> tuple[CausalPrediction, dict[str, Any]]:
    with np.load(npz_path, allow_pickle=False) as z:
        sc = np.asarray(z["scalars"], dtype=np.float64).reshape(-1)
        has_prop = bool(int(np.asarray(z["has_propensity_q"]).reshape(-1)[0]))
        meta = json.loads(str(z["digest_meta_json"].item()))
        if "r9_extra_json" in z:
            loaded_extra = json.loads(str(z["r9_extra_json"].item()))
        else:
            loaded_extra = meta["extra"]
        pred = CausalPrediction(
            mu0=np.asarray(z["mu0"], dtype=np.float64),
            mu1=np.asarray(z["mu1"], dtype=np.float64),
            cate=np.asarray(z["cate"], dtype=np.float64),
            propensity_q=np.asarray(z["propensity_q"], dtype=np.float64) if has_prop else None,
            ate=float(sc[0]),
            ate_se=float(sc[1]),
            ate_ci_low=float(sc[2]),
            ate_ci_high=float(sc[3]),
            extra=loaded_extra,
        )
    return pred, meta


def _load_audit_diagnostics_from_npz(npz_path: Path) -> dict[str, Any] | None:
    """Load optional audit_diagnostics_json payload from a saved prediction artifact (M1g P0-D04)."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "audit_diagnostics_json" not in z:
            return None
        parsed = json.loads(str(z["audit_diagnostics_json"].item()))
        return dict(parsed) if isinstance(parsed, Mapping) else None


def verify_prediction_artifact(npz_path: Path, expected_sha256: str) -> bool:
    """Recompute CausalPrediction.digest(study_id, method) directly from saved `.npz` arrays & metadata."""
    pred, meta = _load_prediction_from_npz(npz_path)
    return pred.digest(meta["study_id"], meta["method"]) == str(expected_sha256)


def summarize_frozen_text_controls(text_controls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize frozen surface & tokenizer controls separating raw all, raw full-note, and partial-note delta (A60-8)."""
    out: dict[str, Any] = {"n_studies": len(text_controls)}
    for ctrl_key in ("content_free_text_controls", "tokenizer_surface_controls"):
        raw_all_ac: list[float] = []
        raw_all_wi: list[float] = []
        raw_full_ac: list[float] = []
        raw_full_wi: list[float] = []
        delta_part_ac: list[float] = []
        delta_part_wi: list[float] = []
        for entry in text_controls:
            cblk = entry.get(ctrl_key)
            if not isinstance(cblk, Mapping):
                continue
            fams = cblk.get("families")
            if not isinstance(fams, Mapping):
                continue
            for fv in fams.values():
                if not isinstance(fv, Mapping):
                    continue
                is_partial = "delta_prop_r2_above_has_notes" in fv
                if fv.get("prop_r2") is not None:
                    raw_all_ac.append(float(fv["prop_r2"]))
                    if not is_partial:
                        raw_full_ac.append(float(fv["prop_r2"]))
                if fv.get("within_ctx_prop_r2") is not None:
                    raw_all_wi.append(float(fv["within_ctx_prop_r2"]))
                    if not is_partial:
                        raw_full_wi.append(float(fv["within_ctx_prop_r2"]))
                if is_partial:
                    if fv.get("delta_prop_r2_above_has_notes") is not None:
                        delta_part_ac.append(float(fv["delta_prop_r2_above_has_notes"]))
                    if fv.get("within_ctx_delta_prop_r2_above_has_notes") is not None:
                        delta_part_wi.append(float(fv["within_ctx_delta_prop_r2_above_has_notes"]))
        out[ctrl_key] = {
            "raw_all_max_across_prop_r2": max(raw_all_ac) if raw_all_ac else None,
            "raw_all_max_within_prop_r2": max(raw_all_wi) if raw_all_wi else None,
            "raw_full_note_max_across_prop_r2": max(raw_full_ac) if raw_full_ac else None,
            "raw_full_note_max_within_prop_r2": max(raw_full_wi) if raw_full_wi else None,
            "delta_above_has_notes_partial_max_across_prop_r2": max(delta_part_ac) if delta_part_ac else None,
            "delta_above_has_notes_partial_max_within_prop_r2": max(delta_part_wi) if delta_part_wi else None,
        }
    return out


def summarize_by_hte_power_regime(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Build stratified regime summaries with explicit denominators, dispersion/slope, and unconditional MIL weights."""
    def _norm_reg(r: Mapping[str, Any]) -> str:
        rg = str(r.get("hte_power_regime") or "unclassified")
        return "null" if rg == "null_cate" else rg

    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        grouped[_norm_reg(r)][str(r["method"])].append(r)

    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for reg in sorted(grouped):
        summary[reg] = {}
        for meth in sorted(grouped[reg]):
            rows = grouped[reg][meth]
            rel = [r for r in rows if not r.get("abstained")]
            abst = [r for r in rows if r.get("abstained")]

            def _mean_or_none(vals: list[float]) -> float | None:
                return float(np.mean(vals)) if vals else None

            def _med_or_none(vals: list[float]) -> float | None:
                return float(np.median(vals)) if vals else None

            ite_rs = [float(r["ite_r"]) for r in rel if r.get("ite_r") is not None]
            slopes = [float(r["cate_cal_slope"]) for r in rel if r.get("cate_cal_slope") is not None]
            disp_ratios = [
                float(r["pred_cate_sd"]) / float(r["true_cate_sd"])
                for r in rel
                if r.get("pred_cate_sd") is not None and r.get("true_cate_sd") is not None and float(r["true_cate_sd"]) > 1e-12
            ]
            flat_count = sum(
                1 for r in rel if r.get("pred_cate_sd") is not None and float(r["pred_cate_sd"]) < 1e-12
            )
            pehe_ratios = [
                float(r["pehe"]) / float(r["flat_pehe"])
                for r in rel
                if r.get("pehe") is not None and r.get("flat_pehe") is not None and float(r["flat_pehe"]) > 1e-12
            ]
            pop_covs = [1.0 if r.get("ate_cov_pop") else 0.0 for r in rel if r.get("ate_cov_pop") is not None]
            q_covs = [1.0 if r.get("ate_cov_query") else 0.0 for r in rel if r.get("ate_cov_query") is not None]
            norm_biases = [
                float(r["ate_bias_pop"]) / float(r["outcome_scale"])
                for r in rel
                if r.get("ate_bias_pop") is not None and r.get("outcome_scale")
            ]
            norm_abs = [abs(x) for x in norm_biases]
            manski_covs = [
                1.0 if r.get("manski_covers_ate_pop") else 0.0
                for r in abst
                if r.get("manski_covers_ate_pop") is not None
            ]
            # Unconditional MIL weight medians across ALL eligible stacks (explicitly counting 0.0!)
            mil_prop_all: list[float] = []
            mil_arm_all: list[float] = []
            mil_cate_all: list[float] = []
            for r in rel:
                mws = compute_unconditional_mil_weight_summary(r)
                if mws["prop_stack_eligible"] and mws["prop_mil_weight"] is not None:
                    mil_prop_all.append(float(mws["prop_mil_weight"]))
                if mws["arm0_stack_eligible"] and mws["arm0_mil_weight"] is not None:
                    mil_arm_all.append(float(mws["arm0_mil_weight"]))
                if mws["arm1_stack_eligible"] and mws["arm1_mil_weight"] is not None:
                    mil_arm_all.append(float(mws["arm1_mil_weight"]))
                if mws["cate_stack_eligible"] and mws["cate_mil_weight"] is not None:
                    mil_cate_all.append(float(mws["cate_mil_weight"]))

            runtimes = [float(r["runtime_sec"]) for r in rows if r.get("runtime_sec") is not None]
            summary[reg][meth] = {
                "n_total": len(rows),
                "n_released": len(rel),
                "n_abstained": len(abst),
                "ate_cov_pop_rate": _mean_or_none(pop_covs),
                "ate_cov_pop_hits": int(sum(pop_covs)),
                "ate_cov_query_rate": _mean_or_none(q_covs),
                "ate_cov_query_hits": int(sum(q_covs)),
                "manski_cov_pop_rate": _mean_or_none(manski_covs),
                "manski_cov_n_bounded": len(manski_covs),
                "manski_n_domain_unknown": len(abst) - len(manski_covs),
                "ate_bias_norm_mean": _mean_or_none(norm_biases),
                "ate_abs_err_norm_mean": _mean_or_none(norm_abs),
                "ite_r_n_defined": len(ite_rs),
                "ite_r_n_released": len(rel),
                "ite_r_mean_defined": _mean_or_none(ite_rs),
                "ite_r_median_defined": _med_or_none(ite_rs),
                "flat_prediction_count": flat_count,
                "flat_prediction_rate": float(flat_count) / float(len(rel)) if rel else None,
                "cate_dispersion_ratio_n": len(disp_ratios),
                "cate_dispersion_ratio_median": _med_or_none(disp_ratios),
                "cate_dispersion_below_half_count": sum(1 for x in disp_ratios if x < 0.5),
                "cate_cal_slope_n_defined": len(slopes),
                "cate_cal_slope_median_defined": _med_or_none(slopes),
                "pehe_over_flat_mean": _mean_or_none(pehe_ratios),
                "pehe_over_flat_median": _med_or_none(pehe_ratios),
                "mil_prop_w_n_eligible": len(mil_prop_all),
                "mil_prop_w_median_unconditional": _med_or_none(mil_prop_all),
                "mil_arm_w_n_eligible": len(mil_arm_all),
                "mil_arm_w_median_unconditional": _med_or_none(mil_arm_all),
                "mil_cate_w_n_eligible": len(mil_cate_all),
                "mil_cate_w_median_unconditional": _med_or_none(mil_cate_all),
                "runtime_sec_sum": round(float(sum(runtimes)), 2),
                "runtime_sec_median": _med_or_none(runtimes),
            }
    return summary


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Canonical frozen text-control family rosters (kills invented control families & out-of-range R^2 in P0-D04!)
_CANONICAL_CF_FAMILIES: frozenset[str] = frozenset(
    {"combined_all_surface", "max_word_len", "pooled_word_lens", "sentence_len", "sorted_word_lens"}
)
_CANONICAL_TS_FAMILIES: frozenset[str] = frozenset(
    {"ordered_word_lens", "subtoken_pieces_per_word", "total_subtokens", "word_len_and_subtoken_pieces"}
)


def _is_strict_int(v: Any) -> bool:
    """Return True iff v is a real int and NOT a bool (closes M1g P0-D04 bool coercion bypass!)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _json_values_match(submitted: Any, fresh: Any, *, path: str = "", tol: float = 1e-9) -> tuple[bool, str]:
    """Recursively verify exact key-set and strict type-identity value equality (M1h P0-D04:
    rejects bool==int AND int==float coercion; pinned tol=1e-9 strictly for floats)."""
    if fresh is None or submitted is None:
        if fresh is None and submitted is None:
            return True, "ok"
        return False, f"{path}: submitted={submitted!r} vs recomputed={fresh!r}"
    if isinstance(fresh, bool) or isinstance(submitted, bool):
        if type(fresh) is bool and type(submitted) is bool and fresh is submitted:
            return True, "ok"
        return False, f"{path}: strict bool mismatch submitted={submitted!r} ({type(submitted).__name__}) vs recomputed={fresh!r} ({type(fresh).__name__})"
    if _is_strict_int(fresh) or _is_strict_int(submitted):
        if _is_strict_int(fresh) and _is_strict_int(submitted) and submitted == fresh:
            return True, "ok"
        return False, f"{path}: strict int mismatch submitted={submitted!r} ({type(submitted).__name__}) vs recomputed={fresh!r} ({type(fresh).__name__})"
    if isinstance(fresh, float) and isinstance(submitted, float):
        if not (math.isfinite(submitted) and math.isfinite(fresh)):
            return False, f"{path}: non-finite submitted={submitted!r} vs recomputed={fresh!r}"
        if not math.isclose(submitted, fresh, rel_tol=tol, abs_tol=tol):
            return False, f"{path}: float mismatch submitted={submitted} vs recomputed={fresh}"
        return True, "ok"
    if isinstance(fresh, str) and isinstance(submitted, str):
        if submitted != fresh:
            return False, f"{path}: str mismatch submitted={submitted!r} vs recomputed={fresh!r}"
        return True, "ok"
    if isinstance(fresh, Mapping) and isinstance(submitted, Mapping):
        if set(submitted.keys()) != set(fresh.keys()):
            extra_k = sorted(set(submitted.keys()) - set(fresh.keys()))
            miss_k = sorted(set(fresh.keys()) - set(submitted.keys()))
            return False, f"{path}: key set mismatch extra={extra_k[:4]} missing={miss_k[:4]}"
        for k in sorted(fresh.keys(), key=str):
            ok, msg = _json_values_match(submitted[k], fresh[k], path=f"{path}.{k}" if path else str(k), tol=tol)
            if not ok:
                return False, msg
        return True, "ok"
    if (type(fresh) is list and type(submitted) is list) or (type(fresh) is tuple and type(submitted) is tuple):
        if len(submitted) != len(fresh):
            return False, f"{path}: length mismatch submitted={len(submitted)} vs recomputed={len(fresh)}"
        for idx, (sv_i, fv_i) in enumerate(zip(submitted, fresh)):
            ok, msg = _json_values_match(sv_i, fv_i, path=f"{path}[{idx}]", tol=tol)
            if not ok:
                return False, msg
        return True, "ok"
    if type(submitted) is not type(fresh) or submitted != fresh:
        return False, f"{path}: type/value mismatch submitted={submitted!r} ({type(submitted).__name__}) vs recomputed={fresh!r} ({type(fresh).__name__})"
    return True, "ok"


def _strict_prov_sig(prov: Mapping[str, Any] | None, *, context: str) -> tuple[Any, ...]:
    """Canonical provenance signature INCLUDING git_dirty & git_modified_count (closes P0-D04 record-level bypass!)."""
    base_sig = _validate_and_sig_provenance(prov, context=context)
    assert isinstance(prov, Mapping)
    git_dirty = prov.get("git_dirty")
    mod_cnt = prov.get("git_modified_count")
    if not isinstance(git_dirty, bool):
        raise ValueError(f"Missing or non-bool git_dirty in code_provenance ({context}): {git_dirty!r}")
    if not _is_strict_int(mod_cnt) or mod_cnt < 0:
        raise ValueError(f"Invalid git_modified_count in code_provenance ({context}): {mod_cnt!r}")
    return (*base_sig, git_dirty, mod_cnt)


def _validate_frozen_text_control_entry(tc: Any) -> tuple[bool, str]:
    """Authenticate frozen_text_controls structure, canonical families, non-negative draw, and bounded R^2 (P0-D04)."""
    if not isinstance(tc, Mapping):
        return False, "frozen_text_controls entry must be a mapping"
    sid_tc = tc.get("study_id")
    if not isinstance(sid_tc, str) or not sid_tc.strip():
        return False, "frozen_text_controls entry missing string study_id"
    lid_tc = tc.get("law_id")
    if not isinstance(lid_tc, str) or not lid_tc.strip():
        return False, f"{sid_tc}: frozen_text_controls entry missing string law_id"
    di_tc = tc.get("draw_idx")
    if not _is_strict_int(di_tc) or di_tc < 0:
        return False, f"{sid_tc}: frozen_text_controls entry has invalid draw_idx={di_tc!r}"
    for ctrl_key, expected_fams in (
        ("content_free_text_controls", _CANONICAL_CF_FAMILIES),
        ("tokenizer_surface_controls", _CANONICAL_TS_FAMILIES),
    ):
        cblk = tc.get(ctrl_key)
        if not isinstance(cblk, Mapping):
            return False, f"{sid_tc}: missing or non-mapping {ctrl_key}"
        fams = cblk.get("families")
        if not isinstance(fams, Mapping) or set(fams.keys()) != expected_fams:
            return False, (
                f"{sid_tc}: {ctrl_key}.families keys mismatch "
                f"(got {sorted(fams.keys()) if isinstance(fams, Mapping) else type(fams).__name__}, "
                f"expected {sorted(expected_fams)})"
            )
        for fk, fv in fams.items():
            if not isinstance(fv, Mapping):
                return False, f"{sid_tc}: {ctrl_key}.families[{fk!r}] is not a mapping"
            for r2_key in ("prop_r2", "within_ctx_prop_r2"):
                rv = fv.get(r2_key)
                if (
                    rv is None
                    or isinstance(rv, bool)
                    or not isinstance(rv, (int, float))
                    or not math.isfinite(float(rv))
                    or float(rv) > 1.0 + 1e-6
                ):
                    return False, f"{sid_tc}: {ctrl_key}.families[{fk!r}] has invalid {r2_key}={rv!r}"
    return True, "ok"


def _verify_text_control_matches_fresh(submitted: Mapping[str, Any], fresh: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify submitted frozen_text_controls matches independently recomputed controls across EVERY nested key to 1e-9 (M1g P0-D04)."""
    for id_k in ("study_id", "law_id", "draw_idx"):
        sv_id, fv_id = submitted.get(id_k), fresh.get(id_k)
        if type(sv_id) is not type(fv_id) or sv_id != fv_id:
            return False, f"text-control {id_k} mismatch: submitted={sv_id!r} vs fresh={fv_id!r}"
    return _json_values_match(submitted, fresh, path="text_control", tol=1e-9)


def _check_clean_frozen_provenance(
    prov: Mapping[str, Any] | None,
    *,
    expected_git_head: str | None = None,
    expected_encoder_weights_sha256: str | None = None,
    expected_encoder_tokenizer_sha256: str | None = None,
    require_live_git_ok: bool = False,
) -> tuple[bool, str]:
    """Fail-closed check for clean, complete, non-unknown frozen provenance & pinned encoder digests (M1g P0-D04)."""
    if not isinstance(prov, Mapping) or not prov:
        return False, "missing code_provenance"
    raw_head = prov.get("git_head")
    if not isinstance(raw_head, str) or not _HEX40_RE.match(raw_head.strip()):
        return False, f"invalid or non-str git_head={raw_head!r}"
    git_head = raw_head.strip()
    if expected_git_head is not None:
        if not isinstance(expected_git_head, str) or not _HEX40_RE.match(expected_git_head.strip()):
            return False, f"invalid expected_git_head={expected_git_head!r}"
        if git_head != expected_git_head.strip():
            return False, f"git_head mismatch: got {git_head!r}, expected {expected_git_head.strip()!r}"
    if prov.get("git_dirty") is not False:
        return False, f"git_dirty must be exact False, got {prov.get('git_dirty')!r}"
    mod_cnt = prov.get("git_modified_count")
    if not _is_strict_int(mod_cnt) or mod_cnt != 0:
        return False, f"git_modified_count must be exact int 0, got {mod_cnt!r}"
    raw_diff = prov.get("git_diff_sha256")
    raw_untr = prov.get("untracked_files_sha256")
    raw_wt = prov.get("worktree_content_sha256")
    if not isinstance(raw_diff, str) or raw_diff.strip() != "clean":
        return False, f"git_diff_sha256 must be 'clean', got {raw_diff!r}"
    if not isinstance(raw_untr, str) or raw_untr.strip() != "none":
        return False, f"untracked_files_sha256 must be 'none', got {raw_untr!r}"
    diff_sha, untracked_sha = raw_diff.strip(), raw_untr.strip()
    expected_wt = hashlib.sha256(f"{git_head}|{diff_sha}|{untracked_sha}".encode("utf-8")).hexdigest()
    if not isinstance(raw_wt, str) or raw_wt.strip() != expected_wt:
        return False, f"worktree_content_sha256 mismatch: {raw_wt!r} != {expected_wt!r}"
    bm = prov.get("benchmark_manifests")
    if not isinstance(bm, Mapping) or not bm:
        return False, "missing benchmark_manifests"
    enc = prov.get("clinical_encoder_provenance")
    if not isinstance(enc, Mapping):
        return False, "missing clinical_encoder_provenance"
    raw_w = enc.get("weights_sha256")
    raw_t = enc.get("tokenizer_sha256")
    if (
        not isinstance(raw_w, str)
        or not isinstance(raw_t, str)
        or not _HEX64_RE.match(raw_w.strip())
        or not _HEX64_RE.match(raw_t.strip())
    ):
        return False, f"invalid clinical_encoder_provenance SHA-256 digests (weights={raw_w!r}, tokenizer={raw_t!r})"
    if expected_encoder_weights_sha256 is not None:
        if not isinstance(expected_encoder_weights_sha256, str) or not _HEX64_RE.match(expected_encoder_weights_sha256.strip()):
            return False, f"invalid expected_encoder_weights_sha256={expected_encoder_weights_sha256!r}"
        if raw_w.strip() != expected_encoder_weights_sha256.strip():
            return False, (
                f"clinical_encoder_provenance weights_sha256 mismatch: got {raw_w.strip()!r}, "
                f"expected {expected_encoder_weights_sha256.strip()!r}"
            )
    if expected_encoder_tokenizer_sha256 is not None:
        if not isinstance(expected_encoder_tokenizer_sha256, str) or not _HEX64_RE.match(expected_encoder_tokenizer_sha256.strip()):
            return False, f"invalid expected_encoder_tokenizer_sha256={expected_encoder_tokenizer_sha256!r}"
        if raw_t.strip() != expected_encoder_tokenizer_sha256.strip():
            return False, (
                f"clinical_encoder_provenance tokenizer_sha256 mismatch: got {raw_t.strip()!r}, "
                f"expected {expected_encoder_tokenizer_sha256.strip()!r}"
            )
    if require_live_git_ok:
        import subprocess
        if not (REPO_ROOT / ".git").exists():
            return False, f"invalid REPO_ROOT (missing .git): {REPO_ROOT}"
        res_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        live_head = res_head.stdout.strip()
        if res_head.returncode != 0 or not _HEX40_RE.match(live_head):
            return False, f"live git rev-parse HEAD failed (rc={res_head.returncode})"
        if live_head != git_head:
            return False, f"live git HEAD mismatch: live={live_head!r} != provenance={git_head!r}"
        res_st = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "oci",
                "scripts",
                "benchmarks",
                "tests",
                "docs/swarm/round9",
                "docs/swarm/honesty_guard_log.md",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if res_st.returncode != 0:
            return False, f"live git status failed (rc={res_st.returncode})"
        dirty_lines = [ln for ln in res_st.stdout.splitlines() if ln.strip()]
        if dirty_lines:
            return False, f"live worktree dirty ({len(dirty_lines)} modified/untracked governance or code files)"
    return True, "ok"


def _make_emission_commitment_entry(
    art: Mapping[str, Any],
    *,
    suite: str,
    code_provenance: Mapping[str, Any] | None = None,
    manifest_key: str | None = None,
) -> dict[str, Any]:
    """Build one canonical emission-time commitment record binding prediction + diagnostics + file bytes + provenance (M1j P0-D04)."""
    out: dict[str, Any] = {
        "schema_version": _EMISSION_COMMITMENT_SCHEMA_VERSION,
        "suite": str(suite),
        "study_id": str(art["study_id"]),
        "method": str(art["method"]),
        "seed": int(art["seed"]),
        "prediction_sha256": str(art["prediction_sha256"]),
        "audit_diagnostics_sha256": str(art["audit_diagnostics_sha256"]),
        "prediction_bundle_sha256": str(art["prediction_bundle_sha256"]),
        "npz_file_sha256": str(art["npz_file_sha256"]),
        "emitted_utc": datetime.now(timezone.utc).isoformat(),
    }
    if isinstance(code_provenance, Mapping):
        gh = code_provenance.get("git_head")
        if isinstance(gh, str) and _HEX40_RE.match(gh.strip()):
            out["git_head"] = gh.strip()
        bm = code_provenance.get("benchmark_manifests")
        if isinstance(bm, Mapping):
            mk = manifest_key or str(suite)
            mv = bm.get(mk)
            if isinstance(mv, str) and _HEX64_RE.match(mv.strip()):
                out["manifest_sha256"] = mv.strip()
        enc = code_provenance.get("clinical_encoder_provenance")
        if isinstance(enc, Mapping):
            ew, et = enc.get("weights_sha256"), enc.get("tokenizer_sha256")
            if isinstance(ew, str) and _HEX64_RE.match(ew.strip()):
                out["encoder_weights_sha256"] = ew.strip()
            if isinstance(et, str) and _HEX64_RE.match(et.strip()):
                out["encoder_tokenizer_sha256"] = et.strip()
    return _sanitize_json(out)


def _validate_and_normalize_emission_commitments(
    source: Mapping[tuple[str, str, int], Mapping[str, Any]] | Path,
    *,
    expected_suite: str | None = None,
    expected_file_sha256: str | None = None,
    expected_git_head: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_encoder_weights_sha256: str | None = None,
    expected_encoder_tokenizer_sha256: str | None = None,
) -> tuple[dict[tuple[str, str, int], dict[str, str]], str | None]:
    """Authenticate an independently retained emission-time commitment ledger (file or mapping, M1j P0-D04)."""
    file_sha: str | None = None
    out: dict[tuple[str, str, int], dict[str, str]] = {}

    def _check_digests(k: tuple[str, str, int], entry: Mapping[str, Any]) -> dict[str, str]:
        req_hash_keys = (
            "prediction_sha256",
            "audit_diagnostics_sha256",
            "prediction_bundle_sha256",
            "npz_file_sha256",
        )
        norm: dict[str, str] = {}
        for hk in req_hash_keys:
            hv = entry.get(hk)
            if not isinstance(hv, str) or not _HEX64_RE.match(hv):
                raise ValueError(f"Invalid emission commitment {hk!r} for {k}: {hv!r}")
            norm[hk] = hv
        for prov_k, exp_v in (
            ("git_head", expected_git_head),
            ("manifest_sha256", expected_manifest_sha256),
            ("encoder_weights_sha256", expected_encoder_weights_sha256),
            ("encoder_tokenizer_sha256", expected_encoder_tokenizer_sha256),
        ):
            if prov_k in entry and exp_v is not None:
                got_v = entry.get(prov_k)
                if not isinstance(got_v, str) or got_v.strip() != exp_v.strip():
                    raise ValueError(
                        f"Emission commitment provenance mismatch for {k} ({prov_k}): got={got_v!r}, expected={exp_v!r}"
                    )
        return norm

    if isinstance(source, Path):
        if not source.is_file():
            raise ValueError(f"Missing emission commitments file: {source}")
        raw_bytes = source.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        if expected_file_sha256 is not None:
            if not isinstance(expected_file_sha256, str) or file_sha != expected_file_sha256.strip():
                raise ValueError(
                    f"Emission commitments file SHA-256 mismatch: got {file_sha!r}, expected {expected_file_sha256!r}"
                )
        text = raw_bytes.decode("utf-8").strip()
        if not text:
            raise ValueError(f"Empty emission commitments file: {source}")
        if text.startswith("["):
            entries = json.loads(text)
            if not isinstance(entries, list):
                raise ValueError(f"Emission commitments JSON must be a list or JSONL: {source}")
        else:
            entries = [json.loads(line) for line in text.splitlines() if line.strip()]
        for ent in entries:
            if not isinstance(ent, Mapping):
                raise ValueError("Emission commitment entry must be a mapping")
            if ent.get("schema_version") != _EMISSION_COMMITMENT_SCHEMA_VERSION:
                raise ValueError(f"Invalid emission commitment schema_version: {ent.get('schema_version')!r}")
            if expected_suite is not None and str(ent.get("suite") or "") != expected_suite:
                raise ValueError(
                    f"Emission commitment suite mismatch: got {ent.get('suite')!r}, expected {expected_suite!r}"
                )
            sid_e, meth_e, seed_e = ent.get("study_id"), ent.get("method"), ent.get("seed")
            if not isinstance(sid_e, str) or not sid_e.strip() or not isinstance(meth_e, str) or not meth_e.strip():
                raise ValueError(f"Invalid emission commitment study_id/method: {ent!r}")
            if not _is_strict_int(seed_e):
                raise ValueError(f"Invalid emission commitment seed={seed_e!r}")
            ek = (sid_e, meth_e, int(seed_e))
            if ek in out:
                raise ValueError(f"Duplicate emission commitment key {ek}")
            out[ek] = _check_digests(ek, ent)
        return out, file_sha

    if expected_file_sha256 is not None:
        raise ValueError(
            "ACTIVE_SUITE_SPECS pins emission_commitments_sha256, requiring a Path emission commitments file"
        )
    if not isinstance(source, Mapping):
        raise ValueError(f"emission_commitments must be a Mapping or Path, got {type(source).__name__}")
    for ek, ent in source.items():
        if (
            not isinstance(ek, tuple)
            or len(ek) != 3
            or not isinstance(ek[0], str)
            or not isinstance(ek[1], str)
            or not _is_strict_int(ek[2])
            or not isinstance(ent, Mapping)
        ):
            raise ValueError(f"Malformed emission commitment key/value: {ek!r}")
        out[(ek[0], ek[1], int(ek[2]))] = _check_digests(ek, ent)
    return out, None


def run_laws_shard(
    suite_name: str,
    laws: Sequence[Any],
    *,
    seed: int = 0,
    mil_inner_folds: int = 3,
    n_draws: int = 2,
    save_predictions_dir: Path | None = None,
    emission_commitments_path: Path | None = None,
    worker_concurrency_slot: int = 0,
    total_concurrent_workers_on_device: int = 1,
    allow_retired_regression_only: bool = False,
    confirm_frozen_clean_head: bool = False,
    expected_git_head: str | None = None,
    include_text_controls: bool = False,
    variants_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute one auditable shard with UTC start/stop timing, concurrency metadata, and optional `.npz` export."""
    if suite_name in RETIRED_CONSUMED_SEALED_SUITES:
        raise RuntimeError(
            f"Suite {suite_name!r} is permanently retired from estimator execution, including regression runs."
        )
    if suite_name not in ACTIVE_FRESH_SEALED_SUITES:
        raise RuntimeError(
            f"Refusing unauthorized or retired suite {suite_name!r}: not in ACTIVE_FRESH_SEALED_SUITES="
            f"{sorted(ACTIVE_FRESH_SEALED_SUITES)}."
        )
    if not isinstance(allow_retired_regression_only, bool):
        raise RuntimeError(f"allow_retired_regression_only must be a strict bool, got {allow_retired_regression_only!r}")
    if not isinstance(confirm_frozen_clean_head, bool) or confirm_frozen_clean_head is not True:
        raise RuntimeError(
            f"Refusing programmatic execution of active fresh sealed suite {suite_name!r} without "
            "confirm_frozen_clean_head=True (strict bool)."
        )
    # M1g P0-D04: Preflight immutable registry, strict int types, manifest, encoder, & canonical roster checks BEFORE any draw!
    active_spec = ACTIVE_SUITE_SPECS.get(suite_name)
    if not isinstance(active_spec, Mapping):
        raise RuntimeError(
            f"Refusing execution of active fresh sealed suite {suite_name!r}: missing immutable entry in ACTIVE_SUITE_SPECS."
        )
    spec_head = active_spec.get("expected_git_head")
    if not isinstance(spec_head, str) or not _HEX40_RE.match(spec_head.strip()):
        raise RuntimeError(f"ACTIVE_SUITE_SPECS[{suite_name!r}] missing valid 40-hex expected_git_head")
    spec_manifest_key = active_spec.get("manifest_key")
    spec_manifest_sha = active_spec.get("manifest_sha256")
    if not isinstance(spec_manifest_key, str) or not spec_manifest_key.strip():
        raise RuntimeError(f"ACTIVE_SUITE_SPECS[{suite_name!r}] missing manifest_key")
    if not isinstance(spec_manifest_sha, str) or not _HEX64_RE.match(spec_manifest_sha.strip()):
        raise RuntimeError(f"ACTIVE_SUITE_SPECS[{suite_name!r}] missing valid 64-hex manifest_sha256")
    spec_enc_w = active_spec.get("expected_encoder_weights_sha256")
    spec_enc_t = active_spec.get("expected_encoder_tokenizer_sha256")
    if not isinstance(spec_enc_w, str) or not _HEX64_RE.match(spec_enc_w.strip()):
        raise RuntimeError(f"ACTIVE_SUITE_SPECS[{suite_name!r}] missing valid 64-hex expected_encoder_weights_sha256")
    if not isinstance(spec_enc_t, str) or not _HEX64_RE.match(spec_enc_t.strip()):
        raise RuntimeError(f"ACTIVE_SUITE_SPECS[{suite_name!r}] missing valid 64-hex expected_encoder_tokenizer_sha256")
    if expected_git_head is not None and (
        not isinstance(expected_git_head, str) or expected_git_head.strip() != spec_head.strip()
    ):
        raise RuntimeError(
            f"Caller expected_git_head={expected_git_head!r} contradicts frozen ACTIVE_SUITE_SPECS head {spec_head!r}"
        )
    if not _is_strict_int(seed) or seed != int(active_spec.get("expected_seed", 0)):
        raise RuntimeError(
            f"Refusing active execution with invalid/altered seed={seed!r} "
            f"(frozen plan requires int {active_spec.get('expected_seed', 0)})"
        )
    if not _is_strict_int(mil_inner_folds) or mil_inner_folds != int(active_spec.get("expected_mil_inner_folds", 3)):
        raise RuntimeError(
            f"Refusing active execution with invalid/altered mil_inner_folds={mil_inner_folds!r} "
            f"(frozen plan requires int {active_spec.get('expected_mil_inner_folds', 3)})"
        )
    if not _is_strict_int(n_draws) or n_draws != int(active_spec["expected_n_draws"]):
        raise RuntimeError(
            f"Refusing active execution with invalid/altered n_draws={n_draws!r} "
            f"(frozen plan requires int {active_spec['expected_n_draws']})"
        )
    if variants_override is not None:
        raise RuntimeError("Refusing active fresh sealed execution with caller variants_override")
    if save_predictions_dir is None:
        raise RuntimeError("Refusing active fresh sealed execution without save_predictions_dir (Required Fix #9)")
    if not isinstance(include_text_controls, bool) or include_text_controls is not True:
        raise RuntimeError(
            "Refusing active fresh sealed execution without include_text_controls=True (strict bool, M1h P0-D04)."
        )
    prov = capture_code_provenance()
    clean_ok, clean_reason = _check_clean_frozen_provenance(
        prov,
        expected_git_head=spec_head.strip(),
        expected_encoder_weights_sha256=spec_enc_w.strip(),
        expected_encoder_tokenizer_sha256=spec_enc_t.strip(),
        require_live_git_ok=True,
    )
    if not clean_ok:
        raise RuntimeError(
            f"Refusing programmatic execution of active fresh sealed suite {suite_name!r} on dirty or unverified worktree "
            f"({clean_reason})."
        )
    # Authenticate actual generator manifest BEFORE constructing any estimator (mandatory live manifest_fn)!
    bm_run = prov.get("benchmark_manifests") if isinstance(prov.get("benchmark_manifests"), Mapping) else {}
    got_m_run = bm_run.get(spec_manifest_key.strip())
    if not isinstance(got_m_run, str) or got_m_run.strip() != spec_manifest_sha.strip():
        raise RuntimeError(
            f"Refusing active execution: live provenance manifest {spec_manifest_key!r}={got_m_run!r} "
            f"does not match frozen ACTIVE_SUITE_SPECS commitment {spec_manifest_sha.strip()!r}"
        )
    manifest_fn = active_spec.get("manifest_fn")
    if not callable(manifest_fn):
        raise RuntimeError(
            f"Refusing active execution: ACTIVE_SUITE_SPECS[{suite_name!r}] missing mandatory callable manifest_fn (M1h P0-D04)"
        )
    live_m_obj = manifest_fn()
    live_m_sha = live_m_obj.get("manifest_sha256") if isinstance(live_m_obj, Mapping) else None
    if not isinstance(live_m_sha, str) or live_m_sha.strip() != spec_manifest_sha.strip():
        raise RuntimeError(
            f"Refusing active execution: live generator manifest_fn SHA {live_m_sha!r} "
            f"contradicts frozen commitment {spec_manifest_sha.strip()!r}"
        )
    # Resolve actual LawSpec generator objects EXCLUSIVELY from the authenticated canonical roster (M1h P0-D04:
    # NEVER sample caller-supplied replacement law objects merely carrying a matching law_id!).
    canonical_laws = _load_suite_laws_for_readonly_oracle_check(suite_name)
    if canonical_laws is None:
        raise RuntimeError(f"Refusing active execution: cannot load canonical law roster for {suite_name!r}")
    canonical_by_id: dict[str, Any] = {}
    for cl in canonical_laws:
        clid = str(getattr(cl, "law_id", ""))
        if clid:
            canonical_by_id[clid] = cl
    resolved_laws: list[Any] = []
    seen_shard_law_ids: set[str] = set()
    for law in laws:
        lid_chk = str(getattr(law, "law_id", ""))
        if not lid_chk or lid_chk not in canonical_by_id:
            raise RuntimeError(
                f"Refusing active execution: unauthorized or non-canonical law_id {lid_chk!r} for suite {suite_name!r}"
            )
        if lid_chk in seen_shard_law_ids:
            raise RuntimeError(f"Refusing active execution: duplicate law_id {lid_chk!r} in shard")
        seen_shard_law_ids.add(lid_chk)
        resolved_laws.append(canonical_by_id[lid_chk])
    exp_tier_run = str(active_spec.get("expected_truth_tier") or suite_name)
    shard_start_utc = datetime.now(timezone.utc).isoformat()
    t_shard0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    pred_artifacts: list[dict[str, Any]] = []
    text_controls: list[dict[str, Any]] = []

    for law in resolved_laws:
        for d in range(int(n_draws)):
            study, truth = law.sample_draw(d)
            truth_tier = getattr(truth, "tier", None)
            if truth_tier in RETIRED_CONSUMED_SEALED_SUITES:
                raise RuntimeError(
                    f"Truth tier {truth_tier!r} is permanently retired in the shared launcher"
                )
            if truth_tier != exp_tier_run:
                raise RuntimeError(
                    f"Refusing unauthorized or mismatched truth tier {truth_tier!r} for suite "
                    f"{suite_name!r} (expected={exp_tier_run!r})"
                )
            has_notes = _study_has_ctx_notes(study)
            if include_text_controls and has_notes:
                text_controls.append(
                    _evaluate_frozen_text_controls_for_study(
                        study, truth, law_id=getattr(law, "law_id", study.study_id), draw_idx=int(d)
                    )
                )
            variants = (
                tuple(variants_override)
                if variants_override is not None
                else _planned_variants_for_study(has_notes)
            )
            for v in variants:
                est, cfg = _build_estimator(v, mil_inner_folds=mil_inner_folds, n_fold_jobs=5)
                mname = _method_name_for_variant(v, mil_inner_folds=mil_inner_folds)
                _reset_peak_vram()
                t0 = time.perf_counter()
                pred = est.fit_predict(study, seed=seed)
                dt = time.perf_counter() - t0
                rec = _extract_record(
                    study,
                    pred,
                    truth,
                    method_name=mname,
                    runtime_sec=dt,
                    peak_vram_gib=_peak_vram_gib(),
                    seed=seed,
                    identification_stratum=getattr(law, "identification_stratum", "identifiable"),
                    estimator_config=cfg,
                    code_provenance=prov,
                    extra_meta={
                        "suite": suite_name,
                        "law_id": getattr(law, "law_id", study.study_id),
                        "draw_idx": int(d),
                    },
                )
                rec["mil_weight_summary"] = compute_unconditional_mil_weight_summary(rec)
                if save_predictions_dir is not None:
                    art = save_prediction_artifact(
                        pred,
                        save_predictions_dir,
                        suite=suite_name,
                        study_id=study.study_id,
                        method=mname,
                        seed=seed,
                    )
                    rec["audit_diagnostics_sha256"] = art["audit_diagnostics_sha256"]
                    rec["prediction_bundle_sha256"] = art["prediction_bundle_sha256"]
                    if "prediction_digest_v2" in art:
                        rec["prediction_digest_v2"] = art["prediction_digest_v2"]
                    if "prediction_digest_v3" in art:
                        rec["prediction_digest_v3"] = art["prediction_digest_v3"]
                    pred_artifacts.append(art)
                    # M1i P0-D04: Immediately record independent emission-time commitment ledger line!
                    comm_path = (
                        emission_commitments_path
                        if emission_commitments_path is not None
                        else (save_predictions_dir / f"{suite_name}__emission_commitments.jsonl")
                    )
                    comm_path.parent.mkdir(parents=True, exist_ok=True)
                    comm_entry = _make_emission_commitment_entry(
                        art, suite=suite_name, code_provenance=prov, manifest_key=spec_manifest_key.strip()
                    )
                    with comm_path.open("a", encoding="utf-8") as cfp:
                        cfp.write(json.dumps(comm_entry, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                records.append(rec)

    shard_wall_sec = round(time.perf_counter() - t_shard0, 2)
    shard_end_utc = datetime.now(timezone.utc).isoformat()
    return _sanitize_json(
        {
            "schema_version": "auditable_sealed_eval_shard_v2",
            "plan_version": _STANDARD_PLAN_VERSION,
            "suite": suite_name,
            "blind_sealed_status": (
                "RETIRED_CONSUMED_NOT_BLIND" if suite_name in RETIRED_CONSUMED_SEALED_SUITES else "ACTIVE"
            ),
            "n_draws": int(n_draws),
            "seed": int(seed),
            "mil_inner_folds": int(mil_inner_folds),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "pid": int(os.getpid()),
            "worker_concurrency_slot": int(worker_concurrency_slot),
            "total_concurrent_workers_on_device": int(total_concurrent_workers_on_device),
            "start_utc": shard_start_utc,
            "end_utc": shard_end_utc,
            "wall_time_sec": shard_wall_sec,
            "code_provenance": prov,
            "prediction_artifacts": pred_artifacts,
            "frozen_text_controls": text_controls,
            "hte_power_regime_summary": summarize_by_hte_power_regime(records),
            "records": records,
        }
    )


def merge_sealed_shards(
    shard_paths: Sequence[Path],
    out_path: Path,
    *,
    predictions_dir: Path | None = None,
    emission_commitments: Mapping[tuple[str, str, int], Mapping[str, Any]] | Path | None = None,
    allow_retired_regression_only: bool = False,
    require_text_controls: bool | None = None,
    verify_against_suite_oracles: bool = True,
    expected_git_head: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Strictly validate provenance, keys, digests, payloads, 1-to-1 `.npz` joins, controls, status, and roster (A60-4)."""
    all_records: list[dict[str, Any]] = []
    all_text_controls: list[dict[str, Any]] = []
    all_artifacts_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    seen_artifact_files: set[str] = set()
    shards_meta: list[dict[str, Any]] = []
    starts: list[datetime] = []
    ends: list[datetime] = []
    provs: list[dict[str, Any]] = []
    prov_sigs: set[tuple[str, ...]] = set()
    seen_keys: set[tuple[str, str, int, str]] = set()
    study_digests: dict[tuple[str, int], str] = {}
    blind_statuses: set[str] = set()
    suites_seen: set[str] = set()
    n_draws_seen: set[int] = set()
    mil_folds_seen: set[int] = set()
    seeds_seen: set[int] = set()
    plan_versions_seen: set[str] = set()
    payload_errors: list[str] = []
    pred_artifacts_verified = 0
    note_bearing_study_ids: set[str] = set()
    note_bearing_study_meta: dict[str, tuple[str, int]] = {}
    saw_text_controls_field = False

    for sp in shard_paths:
        d = json.loads(sp.read_text(encoding="utf-8"))
        shard_prov = d.get("code_provenance")
        if shard_prov is not None:
            sig = _strict_prov_sig(shard_prov, context=f"shard:{sp.name}")
            if sig not in prov_sigs:
                prov_sigs.add(sig)
                provs.append(shard_prov)

        # Enforce and preserve blind_sealed_status across shards (A60-4 / P1-C08)
        bs = d.get("blind_sealed_status")
        if bs is not None:
            bs_str = str(bs)
            if bs_str not in ("ACTIVE", "RETIRED_CONSUMED_NOT_BLIND", "DEV_REPLAY_NOT_BLIND"):
                raise ValueError(f"Invalid blind_sealed_status {bs_str!r} in {sp.name}")
            if bs_str == "RETIRED_CONSUMED_NOT_BLIND" and not allow_retired_regression_only:
                raise ValueError(
                    f"Refusing to merge RETIRED_CONSUMED_NOT_BLIND shard {sp.name} without allow_retired_regression_only=True"
                )
        elif d.get("schema_version") is not None:
            raise ValueError(f"Missing blind_sealed_status in schema-stamped shard {sp.name}")

        st_name = str(d.get("suite") or "")
        # Positive suite authorization in merger (P1-R10 / P1-C08):
        #   - ACTIVE is ONLY permitted for positively registered ACTIVE_FRESH_SEALED_SUITES with clean frozen provenance!
        #   - Development replay suites NEVER receive ACTIVE blind status regardless of shard field!
        record_suites = {str(r.get("suite") or st_name) for r in d.get("records", []) if (r.get("suite") or st_name)}
        all_shard_suites = record_suites | ({st_name} if st_name else set())
        if not all_shard_suites:
            raise ValueError(f"Missing suite identifier in shard {sp.name}")
        if "adv_r8_sealed" in all_shard_suites:
            raise ValueError("Round 8 is permanently retired in the shared merger")
        if "adv_r9_sealed" in all_shard_suites:
            raise ValueError("Round 9 is permanently retired in the shared merger")
        if "adv_r10_sealed" in all_shard_suites:
            raise ValueError("Round 10 is permanently retired in the shared merger")
        known_dev_replay = frozenset({"adv_r5_dev"})
        authorized_merger_suites = ACTIVE_FRESH_SEALED_SUITES | RETIRED_CONSUMED_SEALED_SUITES | known_dev_replay
        unknown_suites = all_shard_suites - authorized_merger_suites
        if unknown_suites:
            raise ValueError(
                f"Refusing unknown or unauthorized suite(s) {sorted(unknown_suites)} in shard {sp.name}"
            )
        if all_shard_suites & RETIRED_CONSUMED_SEALED_SUITES:
            if not allow_retired_regression_only:
                raise ValueError(f"Refusing to merge a retired suite in {sp.name} as blind")
            blind_statuses.add("RETIRED_CONSUMED_NOT_BLIND")
        elif all_shard_suites <= known_dev_replay:
            # P1-C08 / P0-D04: Development replays NEVER receive ACTIVE blind status; preserve explicit
            # RETIRED_CONSUMED_NOT_BLIND only when authorized, otherwise emit DEV_REPLAY_NOT_BLIND.
            if str(bs or "") == "RETIRED_CONSUMED_NOT_BLIND":
                blind_statuses.add("RETIRED_CONSUMED_NOT_BLIND")
            else:
                blind_statuses.add("DEV_REPLAY_NOT_BLIND")
        elif all_shard_suites <= ACTIVE_FRESH_SEALED_SUITES:
            if len(all_shard_suites) != 1:
                raise ValueError(f"Refusing mixed active suites {sorted(all_shard_suites)} in {sp.name}")
            act_suite_nm = next(iter(all_shard_suites))
            act_spec = ACTIVE_SUITE_SPECS.get(act_suite_nm)
            if not isinstance(act_spec, Mapping):
                raise ValueError(
                    f"Refusing ACTIVE fresh sealed merge for {act_suite_nm!r}: missing immutable ACTIVE_SUITE_SPECS entry"
                )
            reg_head = act_spec.get("expected_git_head")
            if not isinstance(reg_head, str) or not _HEX40_RE.match(reg_head.strip()):
                raise ValueError(f"ACTIVE_SUITE_SPECS[{act_suite_nm!r}] missing valid 40-hex expected_git_head")
            reg_enc_w = act_spec.get("expected_encoder_weights_sha256")
            reg_enc_t = act_spec.get("expected_encoder_tokenizer_sha256")
            if not isinstance(reg_enc_w, str) or not _HEX64_RE.match(reg_enc_w.strip()):
                raise ValueError(f"ACTIVE_SUITE_SPECS[{act_suite_nm!r}] missing valid 64-hex expected_encoder_weights_sha256")
            if not isinstance(reg_enc_t, str) or not _HEX64_RE.match(reg_enc_t.strip()):
                raise ValueError(f"ACTIVE_SUITE_SPECS[{act_suite_nm!r}] missing valid 64-hex expected_encoder_tokenizer_sha256")
            if expected_git_head is not None and (
                not isinstance(expected_git_head, str) or expected_git_head.strip() != reg_head.strip()
            ):
                raise ValueError(
                    f"Caller expected_git_head={expected_git_head!r} contradicts immutable registry head {reg_head!r}"
                )
            clean_ok_sh, clean_reason_sh = _check_clean_frozen_provenance(
                shard_prov,
                expected_git_head=reg_head.strip(),
                expected_encoder_weights_sha256=reg_enc_w.strip(),
                expected_encoder_tokenizer_sha256=reg_enc_t.strip(),
                require_live_git_ok=False,
            )
            if not clean_ok_sh:
                raise ValueError(
                    f"Refusing ACTIVE fresh sealed merge for {sp.name} without verified clean frozen provenance "
                    f"({clean_reason_sh})"
                )
            if str(bs or "") != "ACTIVE":
                raise ValueError(f"Active fresh sealed shard {sp.name} must carry blind_sealed_status='ACTIVE'")
            # M1g P0-D04: Mandatory non-omittable plan metadata on EVERY ACTIVE shard!
            for req_plan_k in ("plan_version", "n_draws", "seed", "mil_inner_folds"):
                if d.get(req_plan_k) is None:
                    raise ValueError(f"ACTIVE shard {sp.name} missing required plan header {req_plan_k!r}")
            blind_statuses.add("ACTIVE")
        else:
            raise ValueError(
                f"Refusing mixed or unauthorized suite classification for {sorted(all_shard_suites)} in {sp.name}"
            )
        if st_name and record_suites - {st_name}:
            raise ValueError(f"Inconsistent record and shard suites in {sp.name}")
        if st_name:
            suites_seen.add(st_name)
        if d.get("n_draws") is not None:
            if not _is_strict_int(d["n_draws"]) or d["n_draws"] < 1:
                raise ValueError(f"Invalid n_draws={d['n_draws']!r} in {sp.name}")
            n_draws_seen.add(int(d["n_draws"]))
        if d.get("mil_inner_folds") is not None:
            if not _is_strict_int(d["mil_inner_folds"]) or d["mil_inner_folds"] < 1:
                raise ValueError(f"Invalid mil_inner_folds={d['mil_inner_folds']!r} in {sp.name}")
            mil_folds_seen.add(int(d["mil_inner_folds"]))
        if d.get("seed") is not None:
            if not _is_strict_int(d["seed"]):
                raise ValueError(f"Invalid seed={d['seed']!r} in {sp.name}")
            seeds_seen.add(int(d["seed"]))
        if d.get("plan_version") is not None:
            if not isinstance(d["plan_version"], str) or not d["plan_version"].strip():
                raise ValueError(f"Invalid plan_version={d['plan_version']!r} in {sp.name}")
            plan_versions_seen.add(d["plan_version"].strip())

        recs = d.get("records", [])
        raw_shard_seed = d.get("seed", 0)
        if not _is_strict_int(raw_shard_seed):
            raise ValueError(f"Invalid shard seed={raw_shard_seed!r} in {sp.name}")
        shard_seed = int(raw_shard_seed)
        is_active_shard = bool(all_shard_suites <= ACTIVE_FRESH_SEALED_SUITES)
        act_spec_rec = ACTIVE_SUITE_SPECS.get(next(iter(all_shard_suites))) if is_active_shard else None
        for r in recs:
            r_prov = r.get("code_provenance")
            if is_active_shard and r_prov is None:
                raise ValueError(
                    f"Refusing ACTIVE fresh sealed record {r.get('study_id')}:{r.get('method')} in {sp.name} "
                    "without explicit record-level code_provenance"
                )
            r_prov_eff = r_prov if r_prov is not None else shard_prov
            rsig = _strict_prov_sig(
                r_prov_eff, context=f"record:{r.get('study_id')}:{r.get('method')} in {sp.name}"
            )
            if is_active_shard:
                r_clean_ok, r_clean_reason = _check_clean_frozen_provenance(
                    r_prov_eff,
                    expected_git_head=str(act_spec_rec["expected_git_head"]).strip() if act_spec_rec else expected_git_head,
                    expected_encoder_weights_sha256=(
                        str(act_spec_rec["expected_encoder_weights_sha256"]).strip() if act_spec_rec else None
                    ),
                    expected_encoder_tokenizer_sha256=(
                        str(act_spec_rec["expected_encoder_tokenizer_sha256"]).strip() if act_spec_rec else None
                    ),
                    require_live_git_ok=False,
                )
                if not r_clean_ok:
                    raise ValueError(
                        f"Refusing ACTIVE fresh sealed record {r.get('study_id')}:{r.get('method')} in {sp.name} "
                        f"without verified clean frozen provenance ({r_clean_reason})"
                    )
            if rsig not in prov_sigs:
                prov_sigs.add(rsig)
                provs.append(r_prov_eff)
            if is_active_shard:
                if "suite" not in r or not isinstance(r["suite"], str) or r["suite"] != st_name:
                    raise ValueError(f"ACTIVE record missing or mismatched explicit suite in {sp.name}: {r.get('suite')!r}")
                if "seed" not in r or not _is_strict_int(r["seed"]) or int(r["seed"]) != shard_seed:
                    raise ValueError(f"ACTIVE record missing or mismatched explicit seed in {sp.name}: {r.get('seed')!r}")
                if "runtime_sec" not in r or isinstance(r["runtime_sec"], bool) or not isinstance(r["runtime_sec"], (int, float)) or not math.isfinite(float(r["runtime_sec"])) or float(r["runtime_sec"]) < 0.0:
                    raise ValueError(f"ACTIVE record missing or invalid non-negative runtime_sec in {sp.name}: {r.get('runtime_sec')!r}")
                if "peak_vram_gib" not in r:
                    raise ValueError(f"ACTIVE record missing required peak_vram_gib key in {sp.name}")
                pv_r = r["peak_vram_gib"]
                if pv_r is not None and (isinstance(pv_r, bool) or not isinstance(pv_r, (int, float)) or not math.isfinite(float(pv_r)) or float(pv_r) < 0.0):
                    raise ValueError(f"ACTIVE record invalid peak_vram_gib in {sp.name}: {pv_r!r}")
                r_suite = r["suite"]
                r_seed = int(r["seed"])
            else:
                r_suite = str(r.get("suite") or st_name)
                raw_r_seed = r.get("seed", shard_seed)
                if not _is_strict_int(raw_r_seed):
                    raise ValueError(f"Invalid record seed={raw_r_seed!r} for {r.get('study_id')} in {sp.name}")
                r_seed = int(raw_r_seed)
            if r.get("draw_idx") is not None and (not _is_strict_int(r["draw_idx"]) or r["draw_idx"] < 0):
                raise ValueError(f"Invalid record draw_idx={r['draw_idx']!r} for {r.get('study_id')} in {sp.name}")
            rk = (str(r["study_id"]), str(r["method"]), r_seed, r_suite)
            if rk in seen_keys:
                raise ValueError(f"Duplicate merged shard record key {rk} in {sp.name}")
            seen_keys.add(rk)
            dig = str(r.get("input_digest") or "")
            if not dig:
                raise ValueError(f"Missing input_digest for {rk} in {sp.name}")
            sk = (str(r["study_id"]), r_seed)
            if sk in study_digests and study_digests[sk] != dig:
                raise ValueError(f"Conflicting input_digest for {sk}: {study_digests[sk]} vs {dig} in {sp.name}")
            study_digests[sk] = dig
            payload_errors.extend(_validate_record_payload(r, context=f"{rk} in {sp.name}"))
            # Algebraic exact invariant: R^2(y, y_hat) <= r(y, y_hat)^2 ALWAYS!
            pr_val = r.get("prop_r")
            pr2_val = r.get("prop_r2")
            if pr_val is not None and pr2_val is not None:
                if float(pr2_val) > float(pr_val) * float(pr_val) + 1e-6:
                    payload_errors.append(
                        f"{rk} in {sp.name}: prop_r2={float(pr2_val):.6f} exceeds prop_r^2={float(pr_val)**2:.6f}"
                    )
            mod_low = str(r.get("modality", "")).lower()
            if (
                bool(r.get("neural_text_active"))
                or ("text" in mod_low)
                or ("multimodal" in mod_low)
                or (
                    r.get("neural_fallback_reason") not in (None, "no_notes_in_study")
                    and mod_low != "tabular_only"
                )
            ):
                sid_nb = str(r["study_id"])
                note_bearing_study_ids.add(sid_nb)
                if r.get("law_id") is not None and r.get("draw_idx") is not None:
                    note_bearing_study_meta[sid_nb] = (str(r["law_id"]), int(r["draw_idx"]))
            all_records.append(r)

        if "frozen_text_controls" in d:
            saw_text_controls_field = True
        all_text_controls.extend(d.get("frozen_text_controls", []))

        # Strict 1-to-1 artifact join & duplicate detection when predictions_dir is provided (A60-4)
        shard_arts = d.get("prediction_artifacts", [])
        if predictions_dir is not None:
            if len(shard_arts) != len(recs):
                raise ValueError(
                    f"Artifact count mismatch in {sp.name}: {len(shard_arts)} prediction_artifacts vs {len(recs)} records"
                )
            for art in shard_arts:
                fname = str(art.get("file") or "")
                if not fname:
                    raise ValueError(f"Missing artifact filename in {sp.name}")
                if fname in seen_artifact_files:
                    raise ValueError(f"Duplicate prediction artifact filename {fname!r} across merged shards")
                seen_artifact_files.add(fname)
                raw_art_seed = art.get("seed", shard_seed)
                if not _is_strict_int(raw_art_seed):
                    raise ValueError(f"Invalid artifact seed={raw_art_seed!r} in {sp.name}")
                ak = (str(art["study_id"]), str(art["method"]), int(raw_art_seed))
                if ak in all_artifacts_by_key:
                    raise ValueError(f"Duplicate prediction artifact key {ak} in {sp.name}")
                all_artifacts_by_key[ak] = dict(art)

        raw_wt_sh = d.get("wall_time_sec")
        if raw_wt_sh is not None:
            if (
                isinstance(raw_wt_sh, bool)
                or not isinstance(raw_wt_sh, (int, float))
                or not math.isfinite(float(raw_wt_sh))
                or float(raw_wt_sh) < 0.0
            ):
                raise ValueError(
                    f"Invalid negative or non-finite shard wall_time_sec={raw_wt_sh!r} in {sp.name}"
                )
        elif is_active_shard:
            raise ValueError(f"ACTIVE shard {sp.name} missing required wall_time_sec")
        st_dt = datetime.fromisoformat(d["start_utc"]) if d.get("start_utc") else None
        en_dt = datetime.fromisoformat(d["end_utc"]) if d.get("end_utc") else None
        if st_dt is not None and en_dt is not None and en_dt < st_dt:
            raise ValueError(f"Shard {sp.name} end_utc ({en_dt.isoformat()}) precedes start_utc ({st_dt.isoformat()})")
        if st_dt is not None:
            starts.append(st_dt)
        if en_dt is not None:
            ends.append(en_dt)
        shards_meta.append(
            {
                "file": sp.name,
                "suite": d.get("suite"),
                "blind_sealed_status": bs,
                "cuda_visible_devices": d.get("cuda_visible_devices"),
                "worker_concurrency_slot": d.get("worker_concurrency_slot"),
                "total_concurrent_workers_on_device": d.get("total_concurrent_workers_on_device"),
                "start_utc": d.get("start_utc"),
                "end_utc": d.get("end_utc"),
                "wall_time_sec": d.get("wall_time_sec"),
                "n_records": len(recs),
                "n_prediction_artifacts": len(shard_arts),
            }
        )

    if len(all_records) == 0:
        raise ValueError("Refusing to merge empty shard set with 0 records.")
    if len(prov_sigs) != 1:
        raise ValueError(
            f"Refusing to merge shards with mixed or missing code_provenance ({len(prov_sigs)} distinct signatures); "
            "all shards in a frozen evaluation must share identical code, manifest, and encoder provenance."
        )
    if len(blind_statuses) > 1:
        raise ValueError(f"Refusing to merge shards with mixed blind_sealed_status values: {sorted(blind_statuses)}")
    if payload_errors:
        raise ValueError(
            f"Refusing to merge shards with {len(payload_errors)} invalid record payload(s), e.g. {payload_errors[:4]}"
        )

    # Enforce frozen text controls coverage when note-bearing sealed shards are merged (A60-4 / P0-D04)
    merged_blind_status_pre = next(iter(blind_statuses)) if blind_statuses else None
    if merged_blind_status_pre == "ACTIVE" and require_text_controls is False:
        raise ValueError("Refusing to disable frozen_text_controls enforcement on ACTIVE fresh sealed suites")
    if merged_blind_status_pre == "ACTIVE" and not verify_against_suite_oracles:
        raise ValueError("Refusing to disable suite oracle verification on ACTIVE fresh sealed suites")
    enforce_controls = (
        True
        if merged_blind_status_pre == "ACTIVE"
        else (
            bool(require_text_controls)
            if require_text_controls is not None
            else bool(note_bearing_study_ids and (predictions_dir is not None or saw_text_controls_field))
        )
    )
    tc_by_sid: dict[str, Mapping[str, Any]] = {}
    if enforce_controls and note_bearing_study_ids:
        for tc in all_text_controls:
            tc_ok, tc_reason = _validate_frozen_text_control_entry(tc)
            if not tc_ok:
                raise ValueError(f"Invalid frozen_text_controls entry ({tc_reason})")
            sid_k = str(tc["study_id"]).strip()
            if sid_k in tc_by_sid:
                raise ValueError(f"Duplicate frozen_text_controls entry for study_id={sid_k!r}")
            if sid_k in note_bearing_study_meta:
                exp_lid, exp_di = note_bearing_study_meta[sid_k]
                if str(tc["law_id"]).strip() != exp_lid or int(tc["draw_idx"]) != exp_di:
                    raise ValueError(
                        f"frozen_text_controls (law_id, draw_idx) mismatch for {sid_k!r}: "
                        f"got ({tc['law_id']!r}, {tc['draw_idx']!r}), expected ({exp_lid!r}, {exp_di!r})"
                    )
            tc_by_sid[sid_k] = tc
        missing_tc = sorted(note_bearing_study_ids - set(tc_by_sid))
        if missing_tc:
            raise ValueError(
                f"Missing frozen_text_controls for {len(missing_tc)} note-bearing study(ies), e.g. {missing_tc[:4]}"
            )
        extra_tc = sorted(set(tc_by_sid) - note_bearing_study_ids)
        if merged_blind_status_pre == "ACTIVE" and extra_tc:
            raise ValueError(f"Unexpected extraneous frozen_text_controls entries: {extra_tc[:4]}")

    # Full 1-to-1 record <-> .npz verification + scalar/oracle score cross-checking (A60-4 / M1j P0-D04)
    oracle_verified = False
    emission_commitments_verified = False
    emission_commitments_consistency_ok = False
    emission_commitments_trust_status = "not_applicable"
    emission_commitments_sha256: str | None = None
    authenticated_fresh_controls: list[dict[str, Any]] | None = None
    published_records: list[dict[str, Any]] | None = None
    text_controls_verified = bool(
        (not note_bearing_study_ids)
        or (merged_blind_status_pre != "ACTIVE" and enforce_controls and note_bearing_study_ids == set(tc_by_sid))
    )
    if merged_blind_status_pre == "ACTIVE" and predictions_dir is None:
        raise ValueError(
            "Refusing ACTIVE sealed merge without predictions_dir and independently pinned emission_commitments (M1j P0-D04)"
        )
    if predictions_dir is not None:
        if len(all_artifacts_by_key) != len(all_records):
            raise ValueError(
                f"Global artifact bijection mismatch: {len(all_artifacts_by_key)} unique artifacts vs {len(all_records)} records"
            )
        # M1j P0-D04: Resolve & authenticate emission-time commitments; ONLY an independently pinned registry
        # commitment (pinned `emission_commitments_sha256` or in-registry `emission_commitments` in ACTIVE_SUITE_SPECS)
        # can confer `emission_commitments_verified=True` and `authoritative_sealed_verified=True`!
        act_spec_pre = (
            ACTIVE_SUITE_SPECS.get(next(iter(suites_seen)))
            if (merged_blind_status_pre == "ACTIVE" and len(suites_seen) == 1)
            else None
        )
        eff_commitments_map: dict[tuple[str, str, int], dict[str, str]] | None = None
        emission_commitments_pinned = False
        if merged_blind_status_pre == "ACTIVE":
            reg_comm_src = act_spec_pre.get("emission_commitments") if isinstance(act_spec_pre, Mapping) else None
            reg_comm_sha = (
                act_spec_pre.get("emission_commitments_sha256") if isinstance(act_spec_pre, Mapping) else None
            )
            if reg_comm_sha is not None and (not isinstance(reg_comm_sha, str) or not _HEX64_RE.match(reg_comm_sha.strip())):
                raise ValueError(f"ACTIVE_SUITE_SPECS has invalid emission_commitments_sha256={reg_comm_sha!r}")
            suite_comm_nm = next(iter(suites_seen)) if len(suites_seen) == 1 else None
            comm_prov_kw = {
                "expected_suite": suite_comm_nm,
                "expected_file_sha256": reg_comm_sha.strip() if isinstance(reg_comm_sha, str) else None,
                "expected_git_head": str(act_spec_pre["expected_git_head"]).strip() if isinstance(act_spec_pre, Mapping) and isinstance(act_spec_pre.get("expected_git_head"), str) else None,
                "expected_manifest_sha256": str(act_spec_pre["manifest_sha256"]).strip() if isinstance(act_spec_pre, Mapping) and isinstance(act_spec_pre.get("manifest_sha256"), str) else None,
                "expected_encoder_weights_sha256": str(act_spec_pre["expected_encoder_weights_sha256"]).strip() if isinstance(act_spec_pre, Mapping) and isinstance(act_spec_pre.get("expected_encoder_weights_sha256"), str) else None,
                "expected_encoder_tokenizer_sha256": str(act_spec_pre["expected_encoder_tokenizer_sha256"]).strip() if isinstance(act_spec_pre, Mapping) and isinstance(act_spec_pre.get("expected_encoder_tokenizer_sha256"), str) else None,
            }
            if reg_comm_src is not None:
                # P0-03B Part A: Mutable pathname in ACTIVE_SUITE_SPECS MUST carry an independently
                # pinned 64-hex emission_commitments_sha256; never self-authenticate a bare Path!
                if isinstance(reg_comm_src, (Path, str)):
                    if not isinstance(reg_comm_sha, str) or not _HEX64_RE.match(reg_comm_sha.strip()):
                        raise ValueError(
                            "ACTIVE_SUITE_SPECS pathname emission_commitments requires an independent "
                            "64-hex emission_commitments_sha256 (P0-03B)"
                        )
                    reg_comm_src = Path(reg_comm_src)
                reg_map, reg_fsha = _validate_and_normalize_emission_commitments(reg_comm_src, **comm_prov_kw)
                if emission_commitments is not None:
                    caller_map, _ = _validate_and_normalize_emission_commitments(emission_commitments, **comm_prov_kw)
                    if caller_map != reg_map:
                        raise ValueError("Caller emission_commitments contradicts immutable ACTIVE_SUITE_SPECS commitments")
                eff_commitments_map = reg_map
                emission_commitments_sha256 = reg_fsha
                emission_commitments_pinned = True
            elif emission_commitments is not None:
                eff_commitments_map, emission_commitments_sha256 = _validate_and_normalize_emission_commitments(
                    emission_commitments, **comm_prov_kw
                )
                # Caller-supplied ledger is independently pinned ONLY when ACTIVE_SUITE_SPECS pins its exact SHA-256!
                emission_commitments_pinned = bool(
                    isinstance(reg_comm_sha, str)
                    and _HEX64_RE.match(reg_comm_sha.strip())
                    and emission_commitments_sha256 == reg_comm_sha.strip()
                )
            else:
                raise ValueError(
                    "Refusing ACTIVE sealed merge without independently retained emission_commitments "
                    "(pin emission_commitments_sha256 or emission_commitments in ACTIVE_SUITE_SPECS; M1j P0-D04)"
                )
            if set(eff_commitments_map.keys()) != set(all_artifacts_by_key.keys()):
                raise ValueError(
                    f"ACTIVE emission_commitments key set mismatch: {len(eff_commitments_map)} commitments vs "
                    f"{len(all_artifacts_by_key)} artifacts"
                )
        oracle_lookup: dict[tuple[str, int], tuple[Any, Any, str]] = {}
        oracle_by_sid: dict[str, tuple[Any, Any, str, int]] = {}
        if verify_against_suite_oracles and len(suites_seen) == 1:
            suite_only = next(iter(suites_seen))
            suite_spec_chk = ACTIVE_SUITE_SPECS.get(suite_only) or _READONLY_HISTORICAL_SUITE_SPECS.get(suite_only)
            exp_truth_tier = (
                str(suite_spec_chk["expected_truth_tier"])
                if (suite_spec_chk and suite_spec_chk.get("expected_truth_tier"))
                else suite_only
            )
            laws_chk = _load_suite_laws_for_readonly_oracle_check(suite_only)
            if laws_chk is not None:
                present_sids = {str(r["study_id"]) for r in all_records}
                draws_needed = {int(r["draw_idx"]) for r in all_records if r.get("draw_idx") is not None}
                for law in laws_chk:
                    lid = str(getattr(law, "law_id", ""))
                    istr = str(getattr(law, "identification_stratum", "identifiable"))
                    for di in sorted(draws_needed):
                        st_o, tr_o = law.sample_draw(di)
                        if getattr(tr_o, "tier", None) != exp_truth_tier:
                            raise ValueError(
                                f"Oracle truth tier mismatch for {suite_only} ({lid}, draw={di}): "
                                f"got {getattr(tr_o, 'tier', None)!r}, expected {exp_truth_tier!r}"
                            )
                        oracle_lookup[(lid, di)] = (st_o, tr_o, istr)
                        if str(st_o.study_id) in present_sids:
                            oracle_by_sid[str(st_o.study_id)] = (st_o, tr_o, lid, di)
                            if _study_has_ctx_notes(st_o):
                                note_bearing_study_ids.add(str(st_o.study_id))
                                note_bearing_study_meta[str(st_o.study_id)] = (lid, di)
        enforce_controls_post = (
            True
            if merged_blind_status_pre == "ACTIVE"
            else (
                bool(require_text_controls)
                if require_text_controls is not None
                else bool(note_bearing_study_ids and (predictions_dir is not None or saw_text_controls_field))
            )
        )
        if enforce_controls_post and note_bearing_study_ids:
            tc_post_map: dict[str, Mapping[str, Any]] = {}
            for tc in all_text_controls:
                tc_ok, tc_reason = _validate_frozen_text_control_entry(tc)
                if not tc_ok:
                    raise ValueError(f"Invalid frozen_text_controls entry ({tc_reason})")
                sid_p = str(tc["study_id"]).strip()
                if sid_p in tc_post_map:
                    raise ValueError(f"Duplicate frozen_text_controls entry for study_id={sid_p!r}")
                if sid_p in note_bearing_study_meta:
                    exp_lid, exp_di = note_bearing_study_meta[sid_p]
                    if str(tc["law_id"]).strip() != exp_lid or int(tc["draw_idx"]) != exp_di:
                        raise ValueError(
                            f"frozen_text_controls (law_id, draw_idx) mismatch for {sid_p!r}: "
                            f"got ({tc['law_id']!r}, {tc['draw_idx']!r}), expected ({exp_lid!r}, {exp_di!r})"
                        )
                tc_post_map[sid_p] = tc
            missing_tc_post = sorted(note_bearing_study_ids - set(tc_post_map))
            if missing_tc_post:
                raise ValueError(
                    f"Missing frozen_text_controls for {len(missing_tc_post)} note-bearing study(ies), e.g. {missing_tc_post[:4]}"
                )
            extra_tc_post = sorted(set(tc_post_map) - note_bearing_study_ids)
            if merged_blind_status_pre == "ACTIVE" and extra_tc_post:
                raise ValueError(f"Unexpected extraneous frozen_text_controls entries: {extra_tc_post[:4]}")
            # M1g P0-D04: On ACTIVE suites, independently recompute & authenticate EVERY nested key/value to 1e-9,
            # AND publish summaries strictly from independently recomputed controls!
            if merged_blind_status_pre == "ACTIVE":
                if not oracle_by_sid:
                    raise ValueError("Cannot authenticate ACTIVE frozen_text_controls without read-only suite oracles")
                authenticated_fresh_controls = []
                for sid_nb in sorted(note_bearing_study_ids):
                    if sid_nb not in oracle_by_sid:
                        raise ValueError(f"Missing read-only oracle study for note-bearing {sid_nb!r}")
                    st_nb, tr_nb, lid_nb, di_nb = oracle_by_sid[sid_nb]
                    fresh_tc = _evaluate_frozen_text_controls_for_study(
                        st_nb, tr_nb, law_id=lid_nb, draw_idx=di_nb
                    )
                    m_ok, m_reason = _verify_text_control_matches_fresh(tc_post_map[sid_nb], fresh_tc)
                    if not m_ok:
                        raise ValueError(f"Authenticated frozen_text_controls check failed for {sid_nb!r}: {m_reason}")
                    authenticated_fresh_controls.append(fresh_tc)
            text_controls_verified = True
        elif not note_bearing_study_ids:
            text_controls_verified = True
        else:
            text_controls_verified = False

        from scripts.swarm.eval_multimodal_mil_baseline import _expected_config_fields_for_method

        act_spec_loop = (
            ACTIVE_SUITE_SPECS.get(next(iter(suites_seen)))
            if (merged_blind_status_pre == "ACTIVE" and len(suites_seen) == 1)
            else None
        )
        exp_mil_loop = int(act_spec_loop.get("expected_mil_inner_folds", 3)) if act_spec_loop else None
        regenerated_active_records: list[dict[str, Any]] = []
        for r in all_records:
            rk_art = (str(r["study_id"]), str(r["method"]), int(r.get("seed", 0)))
            art = all_artifacts_by_key.get(rk_art)
            if art is None:
                raise ValueError(f"Record {rk_art} has no matching entry in prediction_artifacts")
            rec_sha = str(r.get("prediction_sha256") or "")
            art_sha = str(art.get("prediction_sha256") or "")
            if not rec_sha or rec_sha != art_sha:
                raise ValueError(
                    f"Record/artifact prediction_sha256 mismatch for {rk_art}: record={rec_sha!r} vs artifact={art_sha!r}"
                )
            npz_p = predictions_dir / str(art["file"])
            if not npz_p.exists():
                raise ValueError(f"Missing prediction artifact {npz_p}")
            pred_npz, meta_npz = _load_prediction_from_npz(npz_p)
            audit_diag_npz = _load_audit_diagnostics_from_npz(npz_p)
            if (str(meta_npz.get("study_id")), str(meta_npz.get("method"))) != (str(r["study_id"]), str(r["method"])):
                raise ValueError(
                    f"NPZ metadata mismatch in {npz_p.name}: got {(meta_npz.get('study_id'), meta_npz.get('method'))}, "
                    f"expected {(r['study_id'], r['method'])}"
                )
            is_r9_npz = _is_r9_extra(pred_npz.extra)
            if is_r9_npz:
                # P2-03D: Require explicit, valid, non-contradictory prediction_digest_version in NPZ metadata!
                declared_dver = meta_npz.get("prediction_digest_version")
                if not isinstance(declared_dver, str) or declared_dver not in ("v2", "v3"):
                    raise ValueError(
                        f"Missing or invalid NPZ digest_meta_json.prediction_digest_version={declared_dver!r} "
                        f"for R9 artifact {rk_art} (must be exact 'v2' or 'v3')"
                    )
                has_v3_present = any(
                    ("prediction_digest_v3" in d and d["prediction_digest_v3"] is not None)
                    for d in (r, art, meta_npz)
                )
                if declared_dver == "v2":
                    if has_v3_present:
                        raise ValueError(
                            f"Contradictory NPZ prediction_digest_version='v2' while prediction_digest_v3 "
                            f"is present for {rk_art}"
                        )
                    v2_meta = meta_npz.get("prediction_digest_v2")
                    if not isinstance(v2_meta, str) or not _HEX64_RE.match(v2_meta):
                        raise ValueError(
                            f"NPZ prediction_digest_version='v2' missing valid prediction_digest_v2 for {rk_art}"
                        )
                else:
                    v3_meta = meta_npz.get("prediction_digest_v3")
                    if not isinstance(v3_meta, str) or not _HEX64_RE.match(v3_meta):
                        raise ValueError(
                            f"NPZ prediction_digest_version='v3' missing valid prediction_digest_v3 for {rk_art}"
                        )
                recomputed_pred_sha = pred_npz.digest(
                    meta_npz["study_id"], meta_npz["method"], version=declared_dver, strict=True
                )
                if declared_dver == "v3" and meta_npz["prediction_digest_v3"] != recomputed_pred_sha:
                    raise ValueError(
                        f"NPZ digest_meta_json.prediction_digest_v3 mismatch for {rk_art}"
                    )
                if declared_dver == "v2" and meta_npz["prediction_digest_v2"] != recomputed_pred_sha:
                    raise ValueError(
                        f"NPZ digest_meta_json.prediction_digest_v2 mismatch for {rk_art}"
                    )
            else:
                recomputed_pred_sha = pred_npz.digest(meta_npz["study_id"], meta_npz["method"])
            if recomputed_pred_sha != rec_sha:
                raise ValueError(f"Prediction artifact SHA-256 verification failed for {npz_p}")
            # Cross-check EVERY artifact inventory field against reconstructed prediction & record (M1i P0-D04)!
            ab_npz = bool(meta_npz.get("extra", {}).get("abstained", False))
            if ab_npz != bool(r.get("abstained", False)):
                raise ValueError(f"Abstention mismatch between record and {npz_p.name} for {rk_art}")
            if "abstained" in art:
                if type(art["abstained"]) is not bool or art["abstained"] is not ab_npz:
                    raise ValueError(
                        f"Artifact inventory abstained mismatch for {rk_art}: art={art['abstained']!r} vs npz={ab_npz!r}"
                    )
            elif merged_blind_status_pre == "ACTIVE":
                raise ValueError(f"ACTIVE artifact inventory missing abstained for {rk_art}")
            if "n_q" in art:
                if (
                    not _is_strict_int(art["n_q"])
                    or art["n_q"] != len(pred_npz.cate)
                    or art["n_q"] != len(pred_npz.mu0)
                    or art["n_q"] != len(pred_npz.mu1)
                    or ("n_q" in r and (not _is_strict_int(r["n_q"]) or art["n_q"] != r["n_q"]))
                ):
                    raise ValueError(
                        f"Artifact inventory n_q mismatch for {rk_art}: art={art['n_q']!r}, npz={len(pred_npz.cate)}, rec={r.get('n_q')!r}"
                    )
            elif merged_blind_status_pre == "ACTIVE":
                raise ValueError(f"ACTIVE artifact inventory missing n_q for {rk_art}")
            if not ab_npz:
                for rec_k, npz_v in (
                    ("ate_pred", float(pred_npz.ate)),
                    ("ate_se", float(pred_npz.ate_se)),
                    ("ate_ci_low", float(pred_npz.ate_ci_low)),
                    ("ate_ci_high", float(pred_npz.ate_ci_high)),
                    ("pred_cate_sd", float(np.std(pred_npz.cate))),
                ):
                    rv = r.get(rec_k)
                    if rv is None or isinstance(rv, bool) or not math.isclose(float(rv), npz_v, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError(
                            f"Score mismatch against {npz_p.name} for {rk_art} field {rec_k}: record={rv} vs npz={npz_v}"
                        )
            # M1i P0-D04: On ACTIVE merges, enforce exact closed 46-key audit_diagnostics_json schema (ALL 29
            # `_extract_record` `pred.extra` fields!), strict artifact inventory keys, independently retained
            # emission-time commitments (killing coordinated self-rehash!), simplex [0, 1] weight bounds &
            # method-specific activation/MIL constraints, AND fail-closed mandatory `prediction_digest_v2`!
            if merged_blind_status_pre == "ACTIVE":
                req_v2_pre = bool(act_spec_loop.get("require_pred_digest_v2", False)) if act_spec_loop else False
                req_v3_pre = bool(act_spec_loop.get("require_pred_digest_v3", False)) if act_spec_loop else False
                has_v3_key = bool(
                    req_v3_pre
                    or ("prediction_digest_v3" in r)
                    or ("prediction_digest_v3" in art)
                )
                has_v2_key = bool(
                    req_v2_pre
                    or ("prediction_digest_v2" in r)
                    or ("prediction_digest_v2" in art)
                    or (is_r9_npz and not has_v3_key)
                )
                extra_dig_keys: set[str] = set()
                if has_v2_key:
                    extra_dig_keys.add("prediction_digest_v2")
                if has_v3_key:
                    extra_dig_keys.add("prediction_digest_v3")
                allowed_rec_keys = _ACTIVE_RECORD_EXACT_KEYS | extra_dig_keys
                if set(r.keys()) != allowed_rec_keys:
                    raise ValueError(
                        f"ACTIVE record closed schema mismatch for {rk_art}: "
                        f"extra={sorted(set(r.keys()) - allowed_rec_keys)}, "
                        f"missing={sorted(allowed_rec_keys - set(r.keys()))}"
                    )
                allowed_art_keys = _STANDARD_ARTIFACT_INVENTORY_KEYS | extra_dig_keys
                if set(art.keys()) != allowed_art_keys:
                    raise ValueError(
                        f"ACTIVE artifact inventory key mismatch for {rk_art}: "
                        f"extra={sorted(set(art.keys()) - allowed_art_keys)}, "
                        f"missing={sorted(allowed_art_keys - set(art.keys()))}"
                    )
                if type(r.get("abstained")) is not bool:
                    raise ValueError(f"ACTIVE record abstained must be strict bool for {rk_art}, got={r.get('abstained')!r}")
                exp_cfg_m = _expected_config_fields_for_method(str(r["method"]))
                if act_spec_loop and isinstance(act_spec_loop.get("expected_estimator_configs"), Mapping):
                    exp_cfg_m = act_spec_loop["expected_estimator_configs"].get(str(r["method"]), exp_cfg_m)
                if exp_cfg_m is None:
                    raise ValueError(f"ACTIVE merge cannot resolve expected estimator_config for method {r['method']!r}")
                got_cfg = r.get("estimator_config")
                if not isinstance(got_cfg, Mapping):
                    raise ValueError(f"ACTIVE estimator_config missing or non-mapping for {rk_art}: got={got_cfg!r}")
                cfg_ok, cfg_msg = _json_values_match(dict(got_cfg), dict(exp_cfg_m), path="estimator_config", tol=0.0)
                if not cfg_ok:
                    raise ValueError(f"ACTIVE estimator_config mismatch for {rk_art}: {cfg_msg}")

                if audit_diag_npz is None:
                    raise ValueError(
                        f"ACTIVE prediction artifact {npz_p.name} missing required audit_diagnostics_json for {rk_art}"
                    )
                if audit_diag_npz.get("schema_version") != _AUDIT_DIAG_SCHEMA_VERSION:
                    raise ValueError(
                        f"ACTIVE audit_diagnostics_json invalid schema_version for {rk_art}: "
                        f"got={audit_diag_npz.get('schema_version')!r}, expected={_AUDIT_DIAG_SCHEMA_VERSION!r}"
                    )
                got_diag_keys = set(audit_diag_npz.keys())
                if got_diag_keys != _EXACT_AUDIT_DIAG_KEYS:
                    missing_diag_keys = sorted(_EXACT_AUDIT_DIAG_KEYS - got_diag_keys)
                    extra_diag_keys = sorted(got_diag_keys - _EXACT_AUDIT_DIAG_KEYS)
                    raise ValueError(
                        f"ACTIVE audit_diagnostics_json exact schema mismatch for {rk_art}: "
                        f"missing={missing_diag_keys}, unexpected={extra_diag_keys}"
                    )

                # Cryptographic commitment verification over audit_diagnostics_json, .npz artifact bytes,
                # AND the independently retained emission-time commitment anchor!
                fresh_diag_sha = _compute_audit_diagnostics_sha256(audit_diag_npz)
                fresh_bundle_sha = _compute_prediction_bundle_sha256(rec_sha, fresh_diag_sha)
                fresh_npz_sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()
                if str(meta_npz.get("audit_diagnostics_sha256") or "") != fresh_diag_sha:
                    raise ValueError(
                        f"ACTIVE digest_meta_json.audit_diagnostics_sha256 mismatch for {rk_art}"
                    )
                if str(meta_npz.get("prediction_bundle_sha256") or "") != fresh_bundle_sha:
                    raise ValueError(
                        f"ACTIVE digest_meta_json.prediction_bundle_sha256 mismatch for {rk_art}"
                    )
                if str(art.get("audit_diagnostics_sha256") or "") != fresh_diag_sha:
                    raise ValueError(
                        f"ACTIVE prediction_artifacts.audit_diagnostics_sha256 mismatch for {rk_art}"
                    )
                if str(art.get("prediction_bundle_sha256") or "") != fresh_bundle_sha:
                    raise ValueError(
                        f"ACTIVE prediction_artifacts.prediction_bundle_sha256 mismatch for {rk_art}"
                    )
                if str(art.get("npz_file_sha256") or "") != fresh_npz_sha:
                    raise ValueError(
                        f"ACTIVE prediction_artifacts.npz_file_sha256 mismatch for {rk_art}"
                    )
                if str(r.get("audit_diagnostics_sha256") or "") != fresh_diag_sha:
                    raise ValueError(
                        f"ACTIVE record.audit_diagnostics_sha256 mismatch for {rk_art}"
                    )
                if str(r.get("prediction_bundle_sha256") or "") != fresh_bundle_sha:
                    raise ValueError(
                        f"ACTIVE record.prediction_bundle_sha256 mismatch for {rk_art}"
                    )
                assert eff_commitments_map is not None
                comm_e = eff_commitments_map[rk_art]
                for comm_k, fresh_h in (
                    ("prediction_sha256", rec_sha),
                    ("audit_diagnostics_sha256", fresh_diag_sha),
                    ("prediction_bundle_sha256", fresh_bundle_sha),
                    ("npz_file_sha256", fresh_npz_sha),
                ):
                    if comm_e[comm_k] != fresh_h:
                        raise ValueError(
                            f"ACTIVE independent emission_commitment mismatch for {rk_art} ({comm_k}): "
                            f"recomputed={fresh_h!r} vs committed={comm_e[comm_k]!r}"
                        )

                # Verify ALL 29 `_extract_record` `pred.extra` diagnostic fields match with EXACT equality (tol=0.0!)
                # between record & authenticated `.npz` (M1j P0-D04: kills `1.0000000005` vs `1.0` out-of-simplex drift!)
                for diag_k in _RECORD_AUDIT_DIAG_KEYS:
                    if diag_k not in r:
                        raise ValueError(f"ACTIVE record missing mandatory diagnostic field {diag_k!r} for {rk_art}")
                    d_ok, d_msg = _json_values_match(
                        r[diag_k], audit_diag_npz[diag_k], path=f"audit_diag.{diag_k}", tol=0.0
                    )
                    if not d_ok:
                        raise ValueError(f"ACTIVE audit_diagnostics exact mismatch for {rk_art}: {d_msg}")

                # Strict type, nested-schema, simplex-weight, domain, & method-specific checks on diagnostics!
                is_mil_m = bool(exp_cfg_m.get("use_neural_mil", False))
                has_notes_rec = bool(r.get("has_notes", False))

                # Strict nested semantic schema validation for `oof_selection`, `rmst_support_lrt_diag`, & `riesz_weights_arm{0,1}` (P0-03B Part B!)
                oof_sel = audit_diag_npz["oof_selection"]
                if oof_sel is not None:
                    _validate_oof_selection_schema(oof_sel, rk_art=rk_art)
                rmst_lrt = audit_diag_npz["rmst_support_lrt_diag"]
                if rmst_lrt is not None:
                    _validate_rmst_support_lrt_diag_schema(rmst_lrt, rk_art=rk_art)
                for rwk in ("riesz_weights_arm0", "riesz_weights_arm1"):
                    _validate_simplex_weight_dict(audit_diag_npz[rwk], field_name=rwk, rk_art=rk_art, allow_mil_keys=is_mil_m)
                for wk in ("prop_weights", "outcome_arm0_weights", "outcome_arm1_weights", "cate_weights"):
                    _validate_simplex_weight_dict(audit_diag_npz[wk], field_name=wk, rk_art=rk_art, allow_mil_keys=is_mil_m)

                bsmd = audit_diag_npz["balance_max_smd"]
                if bsmd is not None:
                    if isinstance(bsmd, bool) or not isinstance(bsmd, float) or not math.isfinite(bsmd) or bsmd < 0.0:
                        raise ValueError(
                            f"ACTIVE balance_max_smd must be finite non-negative float or None for {rk_art}, got={bsmd!r}"
                        )
                if not ab_npz:
                    sa_val = audit_diag_npz["selected_alpha"]
                    if isinstance(sa_val, bool) or not isinstance(sa_val, float) or not math.isfinite(sa_val) or not (0.0 <= sa_val <= 1.0):
                        raise ValueError(
                            f"ACTIVE selected_alpha must be finite float in [0.0, 1.0] for {rk_art}, got={sa_val!r}"
                        )
                    if sa_val == 0.0 and float(np.ptp(pred_npz.cate)) > 1e-12:
                        raise ValueError(
                            f"ACTIVE selected_alpha=0.0 contradicts non-flat pred.cate (ptp={float(np.ptp(pred_npz.cate))}) for {rk_art}"
                        )
                    if isinstance(oof_sel, Mapping) and "selected_alpha" in oof_sel and oof_sel["selected_alpha"] is not None:
                        if isinstance(oof_sel["selected_alpha"], bool) or not isinstance(oof_sel["selected_alpha"], float) or not math.isclose(
                            oof_sel["selected_alpha"], sa_val, rel_tol=1e-9, abs_tol=1e-9
                        ):
                            raise ValueError(
                                f"ACTIVE selected_alpha={sa_val!r} contradicts oof_selection.selected_alpha={oof_sel['selected_alpha']!r} for {rk_art}"
                            )
                    for bool_k in ("neural_text_active", "neural_numeric_active", "neural_mil_active"):
                        if type(audit_diag_npz[bool_k]) is not bool:
                            raise ValueError(
                                f"ACTIVE {bool_k} must be strict bool for non-abstained {rk_art}, got={audit_diag_npz[bool_k]!r}"
                            )
                    if not has_notes_rec:
                        for nk in ("neural_text_active", "neural_numeric_active", "neural_mil_active"):
                            if audit_diag_npz[nk] is not False:
                                raise ValueError(f"ACTIVE note-free study must have {nk}=False for {rk_art}")
                    if not bool(exp_cfg_m.get("use_neural_text", False)) and audit_diag_npz["neural_text_active"] is not False:
                        raise ValueError(f"ACTIVE config use_neural_text=False contradicts neural_text_active=True for {rk_art}")
                    if not bool(exp_cfg_m.get("use_neural_numeric", False)) and audit_diag_npz["neural_numeric_active"] is not False:
                        raise ValueError(
                            f"ACTIVE config use_neural_numeric=False contradicts neural_numeric_active=True for {rk_art}"
                        )
                    if has_notes_rec and bool(exp_cfg_m.get("use_neural_text", False)) and audit_diag_npz["neural_text_active"] is not True:
                        raise ValueError(f"ACTIVE note-bearing study with use_neural_text=True must have neural_text_active=True for {rk_art}")
                    if "use_neural_text_effective" not in r or type(r["use_neural_text_effective"]) is not bool or r["use_neural_text_effective"] is not audit_diag_npz["neural_text_active"]:
                        raise ValueError(
                            f"ACTIVE use_neural_text_effective={r.get('use_neural_text_effective')!r} contradicts neural_text_active={audit_diag_npz['neural_text_active']!r} for {rk_art}"
                        )
                else:
                    # Explicit abstained-state diagnostic validation (M1j P0-D04)
                    sa_ab = audit_diag_npz["selected_alpha"]
                    if sa_ab is not None and (isinstance(sa_ab, bool) or not isinstance(sa_ab, float) or not math.isfinite(sa_ab) or not (0.0 <= sa_ab <= 1.0)):
                        raise ValueError(f"ACTIVE abstained selected_alpha invalid for {rk_art}: {sa_ab!r}")
                    for bool_k in ("neural_text_active", "neural_numeric_active", "neural_mil_active"):
                        if audit_diag_npz[bool_k] is not None and type(audit_diag_npz[bool_k]) is not bool:
                            raise ValueError(f"ACTIVE abstained {bool_k} must be bool or None for {rk_art}, got={audit_diag_npz[bool_k]!r}")
                    exp_eff_ab = bool(audit_diag_npz["neural_text_active"]) if type(audit_diag_npz["neural_text_active"]) is bool else False
                    if type(r.get("use_neural_text_effective")) is not bool or r["use_neural_text_effective"] is not exp_eff_ab:
                        raise ValueError(f"ACTIVE abstained use_neural_text_effective mismatch for {rk_art}")

                # Strict type checks on nullable extended MIL, num_km, Riesz, and support-mask diagnostics
                for int_nn_k in (
                    "neural_mil_sl_active_folds",
                    "neural_mil_effective_unfreeze_layers",
                    "neural_mil_n_features",
                    "neural_mil_dina_accepted_folds",
                    "neural_mil_dina_accepted_fits",
                    "neural_mil_dina_total_fits",
                ):
                    iv = audit_diag_npz[int_nn_k]
                    if iv is not None and (not _is_strict_int(iv) or iv < 0):
                        raise ValueError(f"ACTIVE {int_nn_k} must be non-negative strict int or None for {rk_art}, got={iv!r}")
                if (
                    audit_diag_npz["neural_mil_dina_accepted_fits"] is not None
                    and audit_diag_npz["neural_mil_dina_total_fits"] is not None
                    and audit_diag_npz["neural_mil_dina_accepted_fits"] > audit_diag_npz["neural_mil_dina_total_fits"]
                ):
                    raise ValueError(f"ACTIVE neural_mil_dina_accepted_fits exceeds total_fits for {rk_art}")
                for flt_nn_k in (
                    "neural_mil_encode_time_s",
                    "neural_mil_fit_time_s",
                    "n_num_km_clusters_mean",
                    "riesz_ess_arm0",
                    "riesz_ess_arm1",
                    "riesz_balance_residual_arm0",
                    "riesz_balance_residual_arm1",
                    "riesz_sum_inv_median_dev",
                    "riesz_sum_inv_max_dev",
                    "nu_ipw",
                    "ess_ate_harmonic_diag",
                ):
                    fv_d = audit_diag_npz[flt_nn_k]
                    if fv_d is not None and (
                        isinstance(fv_d, bool) or not isinstance(fv_d, (int, float)) or not math.isfinite(float(fv_d)) or float(fv_d) < 0.0
                    ):
                        raise ValueError(f"ACTIVE {flt_nn_k} must be finite non-negative number or None for {rk_art}, got={fv_d!r}")
                for sim_k in ("num_km_eff_sim_threshold", "num_km_eff_seed_stop_sim", "num_km_eff_merge_sim"):
                    sv_d = audit_diag_npz[sim_k]
                    if sv_d is not None and (
                        isinstance(sv_d, bool) or not isinstance(sv_d, (int, float)) or not math.isfinite(float(sv_d)) or not (-1.0 <= float(sv_d) <= 1.0)
                    ):
                        raise ValueError(f"ACTIVE {sim_k} must be finite float in [-1, 1] or None for {rk_art}, got={sv_d!r}")
                for opt_bool_k in (
                    "num_km_anisotropy_centering_applied",
                    "unassessed_small_cell_warning",
                    "sentence_nystrom_active",
                ):
                    bv_d = audit_diag_npz[opt_bool_k]
                    if bv_d is not None and type(bv_d) is not bool:
                        raise ValueError(f"ACTIVE {opt_bool_k} must be strict bool or None for {rk_art}, got={bv_d!r}")
                for opt_str_k in (
                    "neural_mil_requested_mode",
                    "neural_mil_mode",
                    "neural_mil_integration_mode",
                    "neural_mil_device_used",
                ):
                    stv_d = audit_diag_npz[opt_str_k]
                    if stv_d is not None and (not isinstance(stv_d, str) or not stv_d.strip()):
                        raise ValueError(f"ACTIVE {opt_str_k} must be non-empty str or None for {rk_art}, got={stv_d!r}")
                for mask_k in ("query_positivity_supported", "followup_unsupported_query_mask"):
                    mv_d = audit_diag_npz[mask_k]
                    if mv_d is not None:
                        if (
                            type(mv_d) is not list
                            or len(mv_d) != len(pred_npz.cate)
                            or not all(type(el) is bool for el in mv_d)
                        ):
                            raise ValueError(f"ACTIVE {mask_k} must be list[bool] of length n_q or None for {rk_art}")

                # Mandatory non-null MIL provenance whenever method enables MIL (and strict None/False when disabled)!
                exp_enc_w_loop = (
                    str(act_spec_loop["expected_encoder_weights_sha256"]).strip()
                    if (act_spec_loop and isinstance(act_spec_loop.get("expected_encoder_weights_sha256"), str))
                    else None
                )
                exp_enc_t_loop = (
                    str(act_spec_loop["expected_encoder_tokenizer_sha256"]).strip()
                    if (act_spec_loop and isinstance(act_spec_loop.get("expected_encoder_tokenizer_sha256"), str))
                    else None
                )
                if is_mil_m:
                    got_mil_rec = r["neural_mil_inner_folds"]
                    if (not _is_strict_int(got_mil_rec)) or (exp_mil_loop is None) or (got_mil_rec != exp_mil_loop):
                        raise ValueError(
                            f"ACTIVE MIL record must have non-null strict int neural_mil_inner_folds={exp_mil_loop!r} "
                            f"for {rk_art}, got={got_mil_rec!r}"
                        )
                    if not isinstance(r["neural_mil_weights_sha256"], str) or (
                        exp_enc_w_loop is not None and r["neural_mil_weights_sha256"] != exp_enc_w_loop
                    ):
                        raise ValueError(
                            f"ACTIVE MIL record neural_mil_weights_sha256 mismatch for {rk_art}: "
                            f"got={r['neural_mil_weights_sha256']!r}, expected={exp_enc_w_loop!r}"
                        )
                    if not isinstance(r["neural_mil_tokenizer_sha256"], str) or (
                        exp_enc_t_loop is not None and r["neural_mil_tokenizer_sha256"] != exp_enc_t_loop
                    ):
                        raise ValueError(
                            f"ACTIVE MIL record neural_mil_tokenizer_sha256 mismatch for {rk_art}: "
                            f"got={r['neural_mil_tokenizer_sha256']!r}, expected={exp_enc_t_loop!r}"
                        )
                    if has_notes_rec and not ab_npz and r["neural_mil_active"] is not True:
                        raise ValueError(
                            f"ACTIVE MIL note-bearing non-abstained record must have neural_mil_active=True for {rk_art}"
                        )
                    # Enforce permitted MIL mode & integration mode strictly against method configuration (Astra #1i §3.3 D!)
                    exp_mil_mode = exp_cfg_m.get("mil_mode")
                    exp_mil_int = exp_cfg_m.get("mil_integration_mode")
                    req_mode_v = r["neural_mil_requested_mode"]
                    eff_mode_v = r["neural_mil_mode"]
                    int_mode_v = r["neural_mil_integration_mode"]
                    if req_mode_v is not None and (req_mode_v not in _ALLOWED_MIL_MODES or (exp_mil_mode is not None and req_mode_v != exp_mil_mode)):
                        raise ValueError(
                            f"ACTIVE MIL neural_mil_requested_mode={req_mode_v!r} contradicts method config mil_mode={exp_mil_mode!r} for {rk_art}"
                        )
                    if eff_mode_v is not None:
                        allowed_eff = {exp_mil_mode} if exp_mil_mode == "tier1_frozen" else _ALLOWED_MIL_MODES
                        if eff_mode_v not in allowed_eff:
                            raise ValueError(
                                f"ACTIVE MIL neural_mil_mode={eff_mode_v!r} not permitted for method config mil_mode={exp_mil_mode!r} on {rk_art}"
                            )
                    if int_mode_v is not None and (int_mode_v not in _ALLOWED_MIL_INTEGRATION_MODES or (exp_mil_int is not None and int_mode_v != exp_mil_int)):
                        raise ValueError(
                            f"ACTIVE MIL neural_mil_integration_mode={int_mode_v!r} contradicts method config mil_integration_mode={exp_mil_int!r} for {rk_art}"
                        )
                else:
                    for non_mil_null_k in (
                        "neural_mil_inner_folds",
                        "neural_mil_weights_sha256",
                        "neural_mil_tokenizer_sha256",
                        "neural_mil_requested_mode",
                        "neural_mil_mode",
                        "neural_mil_integration_mode",
                        "neural_mil_sl_active_folds",
                        "neural_mil_effective_unfreeze_layers",
                        "neural_mil_device_used",
                        "neural_mil_n_features",
                        "neural_mil_dina_accepted_folds",
                        "neural_mil_dina_accepted_fits",
                        "neural_mil_dina_total_fits",
                        "neural_mil_encode_time_s",
                        "neural_mil_fit_time_s",
                    ):
                        if r[non_mil_null_k] is not None:
                            raise ValueError(
                                f"ACTIVE non-MIL record must have {non_mil_null_k}=None for {rk_art}, got={r[non_mil_null_k]!r}"
                            )
                    if not ab_npz and r["neural_mil_active"] is not False:
                        raise ValueError(
                            f"ACTIVE non-MIL record must have neural_mil_active=False for {rk_art}, got={r['neural_mil_active']!r}"
                        )

                # Independently reconstruct & verify mil_weight_summary from authenticated .npz weights!
                if "mil_weight_summary" not in r:
                    raise ValueError(f"ACTIVE record missing mandatory mil_weight_summary for {rk_art}")
                exp_mil_summary = _sanitize_json(
                    compute_unconditional_mil_weight_summary(
                        {
                            "method": r["method"],
                            "estimator_config": exp_cfg_m,
                            "prop_weights": audit_diag_npz["prop_weights"],
                            "outcome_arm0_weights": audit_diag_npz["outcome_arm0_weights"],
                            "outcome_arm1_weights": audit_diag_npz["outcome_arm1_weights"],
                            "cate_weights": audit_diag_npz["cate_weights"],
                        }
                    )
                )
                ms_ok, ms_msg = _json_values_match(
                    r["mil_weight_summary"], exp_mil_summary, path="mil_weight_summary", tol=1e-9
                )
                if not ms_ok:
                    raise ValueError(f"ACTIVE mil_weight_summary mismatch for {rk_art}: {ms_msg}")

                # P0-04C + P2-03D: Fail-closed version-separated R9 digest verification strictly consistent with NPZ declaration!
                req_v2 = bool(act_spec_loop.get("require_pred_digest_v2", False)) if act_spec_loop else False
                req_v3 = bool(act_spec_loop.get("require_pred_digest_v3", False)) if act_spec_loop else False
                is_r9_pred = _is_r9_extra(pred_npz.extra)
                declared_dver_act = meta_npz.get("prediction_digest_version") if is_r9_pred else None
                if is_r9_pred:
                    if not isinstance(declared_dver_act, str) or declared_dver_act not in ("v2", "v3"):
                        raise ValueError(
                            f"ACTIVE R9 artifact has missing or invalid prediction_digest_version={declared_dver_act!r} for {rk_art}"
                        )
                    if req_v3 and declared_dver_act != "v3":
                        raise ValueError(
                            f"ACTIVE suite requires prediction_digest_version='v3' for {rk_art}, got {declared_dver_act!r}"
                        )
                check_v3 = bool(
                    req_v3
                    or (declared_dver_act == "v3")
                    or ("prediction_digest_v3" in r)
                    or ("prediction_digest_v3" in art)
                )
                check_v2 = bool(
                    req_v2
                    or (declared_dver_act == "v2")
                    or ("prediction_digest_v2" in r)
                    or ("prediction_digest_v2" in art)
                    or (is_r9_pred and not check_v3)
                )
                if is_r9_pred and declared_dver_act == "v2" and check_v3:
                    raise ValueError(
                        f"ACTIVE R9 artifact has contradictory prediction_digest_version='v2' with v3 digest present for {rk_art}"
                    )
                if check_v2 or check_v3:
                    dig_params = inspect.signature(pred_npz.digest).parameters
                    if "version" not in dig_params or "strict" not in dig_params:
                        raise ValueError(
                            f"ACTIVE versioned prediction_digest verification required for {rk_art} but "
                            "CausalPrediction.digest(..., version=..., strict=True) is unavailable"
                        )
                if check_v2:
                    v2_rec = r.get("prediction_digest_v2")
                    v2_art = art.get("prediction_digest_v2")
                    if not isinstance(v2_rec, str) or not _HEX64_RE.match(v2_rec) or v2_rec != v2_art:
                        raise ValueError(f"ACTIVE prediction_digest_v2 missing or mismatched for {rk_art}")
                    if is_r9_pred and str(meta_npz.get("prediction_digest_v2") or "") != v2_rec:
                        raise ValueError(f"ACTIVE NPZ digest_meta_json.prediction_digest_v2 mismatch for {rk_art}")
                    recomputed_v2 = pred_npz.digest(
                        meta_npz["study_id"], meta_npz["method"], version="v2", strict=True
                    )
                    if not isinstance(recomputed_v2, str) or not _HEX64_RE.match(recomputed_v2) or recomputed_v2 != v2_rec:
                        raise ValueError(f"ACTIVE prediction_digest_v2 verification failed for {rk_art}")
                if check_v3:
                    v3_rec = r.get("prediction_digest_v3")
                    v3_art = art.get("prediction_digest_v3")
                    if not isinstance(v3_rec, str) or not _HEX64_RE.match(v3_rec) or v3_rec != v3_art:
                        raise ValueError(f"ACTIVE prediction_digest_v3 missing or mismatched for {rk_art}")
                    if is_r9_pred and str(meta_npz.get("prediction_digest_v3") or "") != v3_rec:
                        raise ValueError(f"ACTIVE NPZ digest_meta_json.prediction_digest_v3 mismatch for {rk_art}")
                    recomputed_v3 = pred_npz.digest(
                        meta_npz["study_id"], meta_npz["method"], version="v3", strict=True
                    )
                    if not isinstance(recomputed_v3, str) or not _HEX64_RE.match(recomputed_v3) or recomputed_v3 != v3_rec:
                        raise ValueError(f"ACTIVE prediction_digest_v3 verification failed for {rk_art}")
            # Read-only oracle rescore cross-check when suite laws are available (authenticates ALL deterministic fields!)
            if oracle_lookup:
                lid_r = str(r.get("law_id") or "")
                di_r = r.get("draw_idx")
                if not _is_strict_int(di_r) or (lid_r, int(di_r)) not in oracle_lookup:
                    raise ValueError(
                        f"Record {rk_art} has missing or unknown (law_id={lid_r!r}, draw_idx={di_r!r}) "
                        "for suite oracle rescore cross-check"
                    )
                st_o, tr_o, istr_o = oracle_lookup[(lid_r, int(di_r))]
                if str(st_o.study_id) != str(r["study_id"]):
                    raise ValueError(
                        f"Oracle study_id mismatch for {rk_art}: record={r['study_id']!r} vs suite={st_o.study_id!r}"
                    )
                fresh_rec = _sanitize_json(
                    _extract_record(
                        st_o,
                        pred_npz,
                        tr_o,
                        method_name=str(r["method"]),
                        runtime_sec=float(r.get("runtime_sec") or 0.0),
                        peak_vram_gib=r.get("peak_vram_gib"),
                        identification_stratum=istr_o,
                    )
                )
                for chk_k in _ORACLE_SCORE_CHECK_KEYS:
                    if chk_k not in fresh_rec and chk_k not in r:
                        continue
                    if merged_blind_status_pre == "ACTIVE":
                        if chk_k not in r:
                            raise ValueError(f"ACTIVE record missing required field {chk_k!r} for {rk_art}")
                        if chk_k not in fresh_rec:
                            raise ValueError(
                                f"ACTIVE record has unexpected field {chk_k!r} absent from fresh oracle record for {rk_art}"
                            )
                    fv = fresh_rec.get(chk_k)
                    rv = r.get(chk_k)
                    ok_f, msg_f = _json_values_match(rv, fv, path=chk_k, tol=1e-9)
                    if not ok_f:
                        raise ValueError(f"Oracle score mismatch for {rk_art} field {chk_k}: {msg_f}")
                oracle_verified = True
                # M1j P0-D04: Independently regenerate published ACTIVE records directly from authenticated
                # artifacts, oracle rescore, immutable config, & verified provenance (NEVER echoing unverified keys!)
                if merged_blind_status_pre == "ACTIVE":
                    assert audit_diag_npz is not None
                    pub_rec = dict(fresh_rec)
                    pub_rec.update(
                        {
                            "seed": int(r["seed"]),
                            "suite": str(r["suite"]),
                            "law_id": lid_r,
                            "draw_idx": int(di_r),
                            "runtime_sec": float(r["runtime_sec"]),
                            "peak_vram_gib": r["peak_vram_gib"],
                            "estimator_config": dict(exp_cfg_m),
                            "code_provenance": provs[0],
                            "mil_weight_summary": exp_mil_summary,
                            "audit_diagnostics_sha256": fresh_diag_sha,
                            "prediction_bundle_sha256": fresh_bundle_sha,
                            "use_neural_text_effective": (
                                bool(audit_diag_npz["neural_text_active"])
                                if type(audit_diag_npz["neural_text_active"]) is bool
                                else False
                            ),
                        }
                    )
                    for diag_k in _RECORD_AUDIT_DIAG_KEYS:
                        pub_rec[diag_k] = audit_diag_npz[diag_k]
                    if "prediction_digest_v2" in r:
                        pub_rec["prediction_digest_v2"] = r["prediction_digest_v2"]
                    if "prediction_digest_v3" in r:
                        pub_rec["prediction_digest_v3"] = r["prediction_digest_v3"]
                    regenerated_active_records.append(_sanitize_json(pub_rec))
            pred_artifacts_verified += 1
        if merged_blind_status_pre == "ACTIVE" and eff_commitments_map is not None:
            emission_commitments_consistency_ok = True
            if emission_commitments_pinned:
                emission_commitments_verified = True
                emission_commitments_trust_status = "independently_pinned_registry_verified"
            else:
                emission_commitments_verified = False
                emission_commitments_trust_status = "unpinned_caller_ledger_not_authoritative"
            if len(regenerated_active_records) == len(all_records):
                published_records = regenerated_active_records

    # Canonical suite roster completeness classification (status="complete" vs "custom_subset") — P0-D04:
    # NEVER trust submitted shard `n_draws` to shrink expected draw coverage! Derive expected draw count,
    # seed, MIL folds, and manifest key strictly from independently frozen suite specs or law definitions.
    n_canonical_expected: int | None = None
    roster_complete = False
    suite_only = next(iter(suites_seen)) if len(suites_seen) == 1 else None
    suite_spec = (
        ACTIVE_SUITE_SPECS.get(suite_only) or _READONLY_HISTORICAL_SUITE_SPECS.get(suite_only)
        if suite_only is not None
        else None
    )
    if suite_only is not None and len(n_draws_seen) == 1:
        laws_roster = _load_suite_laws_for_readonly_oracle_check(suite_only)
        if laws_roster is not None:
            exp_nd: int | None = None
            exp_seed: int = 0
            exp_mil_folds: int = 3
            if suite_spec is not None:
                exp_nd = int(suite_spec["expected_n_draws"])
                exp_seed = int(suite_spec.get("expected_seed", 0))
                exp_mil_folds = int(suite_spec.get("expected_mil_inner_folds", 3))
            elif all(hasattr(law, "draws") and isinstance(law.draws, (tuple, list)) for law in laws_roster):
                draw_lens = {len(law.draws) for law in laws_roster}
                if len(draw_lens) == 1:
                    exp_nd = int(next(iter(draw_lens)))
            if exp_nd is not None and exp_nd >= 1:
                exp_keys: set[tuple[str, str, int, str]] = set()
                for law in laws_roster:
                    for di in range(exp_nd):
                        st_r, _ = law.sample_draw(di)
                        for v_r in _planned_variants_for_study(_study_has_ctx_notes(st_r)):
                            exp_keys.add(
                                (
                                    st_r.study_id,
                                    _method_name_for_variant(v_r, mil_inner_folds=exp_mil_folds),
                                    exp_seed,
                                    suite_only,
                                )
                            )
                n_canonical_expected = len(exp_keys)
                exp_plan = str(suite_spec.get("expected_plan_version") or _STANDARD_PLAN_VERSION) if suite_spec else _STANDARD_PLAN_VERSION
                if merged_blind_status_pre == "ACTIVE":
                    plan_meta_ok = bool(
                        mil_folds_seen == {exp_mil_folds}
                        and seeds_seen == {exp_seed}
                        and plan_versions_seen == {exp_plan}
                    )
                else:
                    plan_meta_ok = bool(
                        (not mil_folds_seen or mil_folds_seen == {exp_mil_folds})
                        and (not seeds_seen or seeds_seen == {exp_seed})
                        and (not plan_versions_seen or plan_versions_seen == {exp_plan})
                    )
                roster_complete = bool(
                    seen_keys == exp_keys
                    and n_draws_seen == {exp_nd}
                    and plan_meta_ok
                )

    merged_status = "complete" if roster_complete else "custom_subset"
    merged_blind_status = next(iter(blind_statuses)) if blind_statuses else None
    # P0-D04: Immutable registry takes absolute precedence; caller expected_git_head / expected_manifest_sha256
    # MUST NOT override a contradictory frozen registry commitment!
    reg_head_final = (
        str(suite_spec["expected_git_head"]).strip()
        if (suite_spec and isinstance(suite_spec.get("expected_git_head"), str) and suite_spec.get("expected_git_head").strip())
        else None
    )
    if reg_head_final is not None and expected_git_head is not None and str(expected_git_head).strip() != reg_head_final:
        raise ValueError(
            f"Caller expected_git_head={expected_git_head!r} contradicts immutable registry head {reg_head_final!r}"
        )
    eff_expected_head = reg_head_final if reg_head_final is not None else expected_git_head
    reg_enc_w_final = (
        str(suite_spec["expected_encoder_weights_sha256"]).strip()
        if (suite_spec and isinstance(suite_spec.get("expected_encoder_weights_sha256"), str))
        else None
    )
    reg_enc_t_final = (
        str(suite_spec["expected_encoder_tokenizer_sha256"]).strip()
        if (suite_spec and isinstance(suite_spec.get("expected_encoder_tokenizer_sha256"), str))
        else None
    )
    if merged_blind_status == "ACTIVE" and eff_expected_head is None:
        raise ValueError("Refusing ACTIVE sealed merge without an independently pinned expected_git_head in ACTIVE_SUITE_SPECS")
    clean_prov_ok, clean_prov_reason = _check_clean_frozen_provenance(
        provs[0],
        expected_git_head=eff_expected_head,
        expected_encoder_weights_sha256=reg_enc_w_final if merged_blind_status == "ACTIVE" else None,
        expected_encoder_tokenizer_sha256=reg_enc_t_final if merged_blind_status == "ACTIVE" else None,
        require_live_git_ok=False,
    )
    # P0-D04: Bind manifest verification strictly to authorized suite key AND immutable registry commitment!
    bm_map = provs[0].get("benchmark_manifests") if isinstance(provs[0].get("benchmark_manifests"), Mapping) else {}
    manifest_key = str(suite_spec["manifest_key"]) if (suite_spec and suite_spec.get("manifest_key")) else (suite_only or "")
    raw_suite_manifest = bm_map.get(manifest_key) if manifest_key else None
    suite_manifest_sha = raw_suite_manifest.strip() if isinstance(raw_suite_manifest, str) else ""
    reg_manifest_sha = (
        str(suite_spec["manifest_sha256"]).strip()
        if (suite_spec and isinstance(suite_spec.get("manifest_sha256"), str) and suite_spec.get("manifest_sha256").strip())
        else None
    )
    if reg_manifest_sha is not None and expected_manifest_sha256 is not None and str(expected_manifest_sha256).strip() != reg_manifest_sha:
        raise ValueError(
            f"Caller expected_manifest_sha256={expected_manifest_sha256!r} contradicts immutable registry "
            f"manifest_sha256={reg_manifest_sha!r}"
        )
    req_manifest_sha = reg_manifest_sha if reg_manifest_sha is not None else (
        str(expected_manifest_sha256).strip() if isinstance(expected_manifest_sha256, str) else None
    )
    if merged_blind_status == "ACTIVE":
        if reg_manifest_sha is None or not _HEX64_RE.match(reg_manifest_sha):
            raise ValueError("Refusing ACTIVE sealed merge without an immutable 64-hex manifest_sha256 in ACTIVE_SUITE_SPECS")
        manifest_verified = bool(_HEX64_RE.match(suite_manifest_sha) and suite_manifest_sha == reg_manifest_sha)
        if not manifest_verified:
            raise ValueError(
                f"Refusing ACTIVE sealed merge: suite manifest key {manifest_key!r} SHA {suite_manifest_sha!r} "
                f"does not match immutable registry commitment {reg_manifest_sha!r}"
            )
    elif req_manifest_sha is not None:
        manifest_verified = bool(_HEX64_RE.match(suite_manifest_sha) and suite_manifest_sha == req_manifest_sha)
    else:
        manifest_verified = bool(_HEX64_RE.match(suite_manifest_sha)) if manifest_key else False
    if merged_blind_status == "ACTIVE" and not clean_prov_ok:
        raise ValueError(f"Refusing ACTIVE sealed merge with unverified provenance ({clean_prov_reason})")
    # P1-C08 / P0-D04: Never emit provenance_verified=True on dirty/unknown/incomplete provenance!
    provenance_verified = bool(clean_prov_ok and manifest_verified)
    authoritative_sealed_verified = bool(
        merged_blind_status == "ACTIVE"
        and provenance_verified
        and roster_complete
        and predictions_dir is not None
        and emission_commitments_verified
        and oracle_verified
        and text_controls_verified
    )
    sum_shard_wall_sec = round(sum(float(s.get("wall_time_sec") or 0.0) for s in shards_meta), 2)
    calendar_wall_sec = (
        round((max(ends) - min(starts)).total_seconds(), 2) if (starts and ends) else None
    )
    published_text_controls = (
        authenticated_fresh_controls if authenticated_fresh_controls is not None else all_text_controls
    )
    final_records = published_records if published_records is not None else all_records
    merged = _sanitize_json(
        {
            "schema_version": "auditable_sealed_eval_merged_v2",
            "plan_version": _STANDARD_PLAN_VERSION,
            "status": merged_status,
            "roster_complete": bool(roster_complete),
            "n_canonical_suite_expected": n_canonical_expected,
            "blind_sealed_status": merged_blind_status,
            "provenance_verified": provenance_verified,
            "clean_frozen_provenance": clean_prov_ok,
            "provenance_check_detail": clean_prov_reason,
            "manifest_verified": manifest_verified,
            "authoritative_sealed_verified": authoritative_sealed_verified,
            "payloads_verified": True,
            "emission_commitments_verified": bool(emission_commitments_verified),
            "emission_commitments_consistency_ok": bool(emission_commitments_consistency_ok),
            "emission_commitments_trust_status": emission_commitments_trust_status,
            "emission_commitments_sha256": emission_commitments_sha256,
            "text_controls_verified": bool(text_controls_verified),
            "oracle_rescore_verified": bool(oracle_verified),
            "prediction_artifacts_verified": int(pred_artifacts_verified),
            "run_start_utc": min(starts).isoformat() if starts else None,
            "run_end_utc": max(ends).isoformat() if ends else None,
            "calendar_wall_time_sec": calendar_wall_sec,
            "sum_shard_wall_time_sec": sum_shard_wall_sec,
            "runtime_accounting_note": (
                "sum_shard_wall_time_sec adds elapsed times across concurrent shards and is NOT "
                "exclusive GPU time; calendar_wall_time_sec measures wall-clock span from first start to last stop."
            ),
            "code_provenance": provs[0],
            "shards": shards_meta,
            "frozen_text_controls_summary": summarize_frozen_text_controls(published_text_controls),
            "frozen_text_controls": published_text_controls,
            "hte_power_regime_summary": summarize_by_hte_power_regime(final_records),
            "n_records": len(final_records),
            "records": final_records,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auditable Sealed Evaluation Driver & Plan Verifier (A0B-6 / R5).")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print provenance & retired-suite guard without running.")
    parser.add_argument("--suite", type=str, default=None)
    parser.add_argument("--allow-retired-regression-only", action="store_true")
    parser.add_argument(
        "--confirm-frozen-clean-head",
        action="store_true",
        help="Required explicit confirmation to execute an active untouched sealed_eval suite on clean frozen HEAD.",
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--n-draws", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mil-inner-folds", type=int, default=3)
    parser.add_argument("--save-predictions-dir", type=Path, default=None)
    parser.add_argument("--worker-concurrency-slot", type=int, default=0)
    parser.add_argument("--total-concurrent-workers-on-device", type=int, default=1)
    parser.add_argument("--include-text-controls", action="store_true")
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    parser.add_argument("--predictions-dir", type=Path, default=None)
    parser.add_argument("--emission-commitments", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run_plan:
        plan = _sanitize_json(
            {
                "schema_version": "auditable_sealed_eval_plan_v2",
                "plan_version": _STANDARD_PLAN_VERSION,
                "active_fresh_sealed_suites": sorted(ACTIVE_FRESH_SEALED_SUITES),
                "retired_consumed_sealed_suites": sorted(RETIRED_CONSUMED_SEALED_SUITES),
                "code_provenance": capture_code_provenance(),
            }
        )
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    if args.merge:
        if args.json_out is None:
            raise SystemExit("--json-out is required with --merge")
        merge_sealed_shards(
            args.merge,
            args.json_out,
            predictions_dir=args.predictions_dir,
            emission_commitments=args.emission_commitments,
            allow_retired_regression_only=bool(args.allow_retired_regression_only),
        )
        return 0

    if args.suite in RETIRED_CONSUMED_SEALED_SUITES:
        raise SystemExit(
            f"ERROR: Suite {args.suite!r} is permanently retired from estimator execution (including regression runs). "
            "Do not re-run estimators on consumed sealed_eval splits."
        )
    if args.suite is not None and args.suite not in ACTIVE_FRESH_SEALED_SUITES:
        raise SystemExit(
            f"ERROR: Refusing unauthorized suite {args.suite!r}: not in ACTIVE_FRESH_SEALED_SUITES="
            f"{sorted(ACTIVE_FRESH_SEALED_SUITES)}."
        )
    if args.suite in ACTIVE_FRESH_SEALED_SUITES:
        if not args.confirm_frozen_clean_head:
            raise SystemExit(
                f"ERROR: Refusing to run active untouched sealed suite {args.suite!r} without "
                "--confirm-frozen-clean-head (one-shot post-freeze execution only)."
            )
        prov_now = capture_code_provenance()
        cli_clean_ok, cli_clean_reason = _check_clean_frozen_provenance(prov_now, require_live_git_ok=True)
        if not cli_clean_ok:
            raise SystemExit(
                f"ERROR: Refusing to run active untouched sealed suite {args.suite!r} on dirty or unverified worktree "
                f"({cli_clean_reason}). Commit cleanly first."
            )
        if args.json_out is None:
            raise SystemExit("--json-out is required when running a sealed shard")
        all_laws = _load_active_sealed_suite_laws(args.suite)
        shard_laws = [
            law for idx, law in enumerate(all_laws) if idx % max(1, int(args.n_shards)) == int(args.shard_idx)
        ]
        res = run_laws_shard(
            args.suite,
            shard_laws,
            seed=int(args.seed),
            mil_inner_folds=int(args.mil_inner_folds),
            n_draws=int(args.n_draws),
            save_predictions_dir=args.save_predictions_dir,
            worker_concurrency_slot=int(args.worker_concurrency_slot),
            total_concurrent_workers_on_device=int(args.total_concurrent_workers_on_device),
            confirm_frozen_clean_head=True,
            include_text_controls=bool(args.include_text_controls),
        )
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0
    raise SystemExit("Pass --dry-run-plan, --suite <active-suite> --confirm-frozen-clean-head, or --merge <shards...> --json-out <path>.")


if __name__ == "__main__":
    raise SystemExit(main())
