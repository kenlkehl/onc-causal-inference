"""Mocked unit, relocation, companion-attestation, and tamper-resistance tests for
scripts/swarm/run_r11_sealed_eval.py.

STRICT GOVERNANCE:
  - Uses ONLY tiny synthetic studies and mocked predictions.
  - NEVER imports or calls the real `get_adversarial_healthcare_r11_sealed_laws()` or
    samples any `adv_r11_sealed` study/draw!
  - Every test is 100% isolated (passes both combined and individually via `-k <test>`).

Covers Round 11 M1 custody & harness deliverables:
  - Canonical 880-job Round 11 sealed roster constants (34 laws x 8 draws x 3 variants + 64 ablations);
  - R11-01 (Astra Priority 6): Portable authenticated relocated `--verify-only` via public
    `claim_root` + `expected_claim_sha256` + byte-identical external claim + `ledger_head.json`
    + full `completed_jobs.jsonl` hash chain + explicit `relocation_binding`, emitting
    `verification_mode` in `{"native_authoritative", "relocated_authoritative", "structural_only"}`
    and resolving `authoritative_sealed_verified == True` locally with ZERO path-mismatch false
    failures (and failing closed on every tamper / split-brain / unpinned-relocation vector);
  - R11-02 (Astra Priority 7): Pre-claim fail-closed validation of `--companion-attestations-json`,
    end-to-end cryptographic binding into `companion_attestations.json`, `gate6_probes.json`,
    `run_meta.json`, `one_shot_execution_claim.json`, and `scorecard_r11_strict.json`, and
    offline tamper rejection;
  - Permanent retirement guardrails: live `11/11` retired suites intact + simulated `12/12`
    retirement of `adv_r11_sealed` blocking BOTH fresh and `--resume-interrupted-run`;
  - Crash/resume claim continuity (`recovery_count`, `known_run_nonces`, monotonic ledger),
    dual tokenizer SHA-256 verification, strict RFC-3339 timestamps, and read-only `--verify-only`.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy, PatientHistory, PatientNote
from scripts.swarm import run_r11_dev_sweep as dev_adj
from scripts.swarm import run_r11_sealed_eval as mod


# ---------------------------------------------------------------------------
# Synthetic Fixtures (100% Mocked — ZERO adv_r11_sealed Contact)
# ---------------------------------------------------------------------------

_MOCK_HEAD = mod.FROZEN_R10_BASELINE_COMMIT
_MOCK_OCI_TREE = mod.FROZEN_R10_OCI_TREE_SHA1
_MOCK_FROZEN_COMMIT = mod.FROZEN_R10_BASELINE_COMMIT
_MOCK_MANIFEST = "a" * 64
_MOCK_GENERATOR = "b" * 64
_MOCK_R11_CFG = (
    dev_adj._live_candidate_config_sha256({})
    or hashlib.sha256(b"mock_r11_candidate_config_v1").hexdigest()
)
_MOCK_ENC_W = mod.EXPECTED_ENCODER_WEIGHTS_SHA256
_MOCK_ENC_TOK_BUNDLE = mod.EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256
_MOCK_ENC_TOK_JSON = mod.EXPECTED_ENCODER_TOKENIZER_JSON_SHA256


def _mock_clean_provenance() -> dict[str, Any]:
    wt = mod.compute_worktree_content_sha256(_MOCK_HEAD, "clean", "none")
    return {
        "suite": mod.SUITE_NAME,
        "git_head": _MOCK_HEAD,
        "git_dirty": False,
        "git_modified_count": 0,
        "git_diff_sha256": "clean",
        "untracked_files_count": 0,
        "untracked_files": [],
        "untracked_files_sha256": "none",
        "worktree_content_sha256": wt,
        "oci_tree_sha1": _MOCK_OCI_TREE,
        "archival_r10_baseline_commit": mod.FROZEN_R10_BASELINE_COMMIT,
        "archival_r10_oci_tree_sha1": mod.FROZEN_R10_OCI_TREE_SHA1,
        "archival_r9_baseline_commit": mod.FROZEN_R9_BASELINE_COMMIT,
        "archival_r9_oci_tree_sha1": mod.FROZEN_R9_OCI_TREE_SHA1,
        "frozen_estimator_commit": _MOCK_FROZEN_COMMIT,
        "estimator_tree_matches_frozen": True,
        "baseline_config_provenance": {
            "v35_base_default_config_sha256": mod.FROZEN_V35_DEFAULT_CONFIG_SHA256,
            "round9_unified_default_config_sha256": mod.FROZEN_R9_DEFAULT_CONFIG_SHA256,
            "round10_unified_default_config_sha256": mod.FROZEN_R10_DEFAULT_CONFIG_SHA256,
            "round11_unified_default_config_sha256": _MOCK_R11_CFG,
            "archival_r10_oci_tree_sha1": mod.FROZEN_R10_OCI_TREE_SHA1,
            "archival_r9_oci_tree_sha1": mod.FROZEN_R9_OCI_TREE_SHA1,
        },
        "clinical_encoder_provenance": {
            "model_path": "/mock/tinyoncbert_6l_384d",
            "weights_sha256": _MOCK_ENC_W,
            "tokenizer_bundle_sha256": _MOCK_ENC_TOK_BUNDLE,
            "tokenizer_json_sha256": _MOCK_ENC_TOK_JSON,
        },
        "adv_r11_sealed_manifest_sha256": _MOCK_MANIFEST,
        "adv_r11_sealed_generator_sha256": _MOCK_GENERATOR,
    }


def _cfg_sha_for_variant(variant: str) -> str:
    if variant == "v35_base":
        return mod.FROZEN_V35_DEFAULT_CONFIG_SHA256
    if variant == "round9_unified":
        return mod.FROZEN_R9_DEFAULT_CONFIG_SHA256
    if variant == "round10_unified":
        return mod.FROZEN_R10_DEFAULT_CONFIG_SHA256
    if variant == "round11_unified":
        return _MOCK_R11_CFG
    return hashlib.sha256(f"mock|{variant}".encode("utf-8")).hexdigest()


def _stamp_mock_job_prov(
    rec: dict[str, Any],
    *,
    prov: dict[str, Any],
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_digest: str,
    prefix_digest: str = "",
) -> dict[str, Any]:
    est_cfg = _cfg_sha_for_variant(variant)
    rec["overrides"] = {}
    rec["manifest_sha256"] = str(prov["adv_r11_sealed_manifest_sha256"])
    rec["oci_tree_sha1"] = str(prov["oci_tree_sha1"])
    rec["estimator_config_sha256"] = est_cfg
    rec["checkpoint_config_sha256"] = dev_adj._compute_checkpoint_config_sha256(
        suite=mod.SUITE_NAME,
        variant=variant,
        overrides={},
        law_id=law_id,
        draw_idx=draw_idx,
        control_kind=control_kind,
        seed=mod.EXPECTED_SEED,
        commit_sha=str(prov["git_head"]),
        study_input_digest=study_digest,
        manifest_sha256=rec["manifest_sha256"],
        estimator_config_sha256=est_cfg,
        oci_tree_sha1=rec["oci_tree_sha1"],
        prefix_study_input_digest=prefix_digest,
    )
    return rec


def _mock_strict_extra(*, state: str, n_ctx: int = 8, n_q: int = 4, outcome_type: str = "binary") -> dict[str, Any]:
    n_ctx_eff = 40 if state == "S1" else n_ctx
    n0 = n_ctx_eff // 2
    n1 = n_ctx_eff - n0
    n_loo0 = n0 if n0 <= 2 else n0 - 1
    n_loo1 = n1 if n1 <= 2 else n1 - 1
    diag_base: dict[str, Any] = {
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
        "balance_max_smd": 0.05,
        "propensity_clip_rate": 0.0,
        "riesz_ess_arm0": float(n0) * 0.8,
        "riesz_ess_arm1": float(n1) * 0.8,
        "riesz_balance_residual_arm0": 0.01,
        "riesz_balance_residual_arm1": 0.01,
        "riesz_sum_inv_median_dev": 0.0,
        "riesz_sum_inv_max_dev": 0.0,
        "nu_ipw": float(n_ctx_eff) * 0.8,
        "ess_ate_harmonic_diag": float(min(n0, n1)) * 0.8,
        "query_positivity_supported": None,
        "followup_unsupported_query_mask": None,
        "rmst_support_lrt_diag": None,
        "unassessed_small_cell_warning": False,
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
            "prop_mil_weight": None,
            "prop_stack_eligible": False,
            "arm0_mil_weight": None,
            "arm0_stack_eligible": False,
            "arm1_mil_weight": None,
            "arm1_stack_eligible": False,
            "cate_mil_weight": None,
            "cate_stack_eligible": False,
        },
        "n_num_km_clusters_mean": None,
        "num_km_anisotropy_centering_applied": None,
        "num_km_eff_sim_threshold": None,
        "num_km_eff_seed_stop_sim": None,
        "num_km_eff_merge_sim": None,
    }
    feas_metrics: dict[str, Any] = {
        "n_ctx": n_ctx_eff,
        "n0": n0,
        "n1": n1,
        "d_manual_varying": 4,
        "effective_rank": 3.5,
        "p_eff_over_n_min": 3.5 / max(min(n0, n1), 1),
        "wide_screen_reduced": False,
        "global_treat_p": 0.5,
        "global_shared_conf_p": 0.5,
        "ess_arm0": float(n0) * 0.8,
        "ess_arm1": float(n1) * 0.8,
        "ess_ratio_arm0": 0.8,
        "ess_ratio_arm1": 0.8,
        "ess_raw_loo1_arm0": float(n_loo0) * 0.8,
        "ess_raw_loo1_arm1": float(n_loo1) * 0.8,
        "ess_raw_loo1_ratio_arm0": 0.8,
        "ess_raw_loo1_ratio_arm1": 0.8,
        "ess_rmst_arm0": None,
        "ess_rmst_arm1": None,
        "max_weight_share_arm0": min(0.95, 1.5 / max(n0, 1)),
        "max_weight_share_arm1": min(0.95, 1.5 / max(n1, 1)),
        "n_eff_cate_overlap": float(n_ctx_eff) * 0.2,
        "cate_mdes_oracle_1dof_lb": 0.1,
        "cate_oof_dr_blp_slope": 1.0,
        "cate_oof_dr_blp_se": 0.1,
        "cate_oof_rob_blp_slope": 1.0,
        "cate_oof_rob_blp_se": 0.1,
    }
    per_stream = {
        s: {"ctx_rate": 1.0, "q_rate": 1.0, "abs_shift": 0.0, "unseen_q_count": 0}
        for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
    }
    if state == "S1":
        from oci.swarm_pipeline.stratified_bounds import _sparse_boundary_valid_ci

        n_sup_rows = (3 * n_ctx_eff) // 4
        n_unsup_rows = n_ctx_eff - n_sup_rows
        n_tr_arm_k = (n_ctx_eff - (n_ctx_eff // 5)) // 2
        n_sup_arm_tr_k = (3 * n_tr_arm_k) // 4
        sup_mask = [True] * n_sup_rows + [False] * n_unsup_rows
        fold_ids = [i % 5 for i in range(n_ctx_eff)]
        fold_sup_cnts = [
            [
                sum(1 for i in range(n_ctx_eff) if fold_ids[i] == fk and sup_mask[i]),
                sum(1 for i in range(n_ctx_eff) if fold_ids[i] == fk and sup_mask[i]),
            ]
            for fk in range(5)
        ]
        tr_metric_ok = {
            "n_sup_tr": n_sup_arm_tr_k,
            "ess_rb_tr": 0.85,
            "f_ext_tr": 0.0,
            "km_g_h_tr": None,
            "has_residual_wall_tr": False,
            "global_arm_failed_tr": False,
            "n_unsup_arm_tr": n_tr_arm_k - n_sup_arm_tr_k,
            "ess_unsup_tr": None,
            "t_pool_tr": None,
            "min_elig_t_raw_tr": None,
            "t_fb_tr": None,
            "min_t_max_tr": None,
            "all_full_demoted_tr": False,
            "case_ua_eligible_tr": False,
            "has_censoring_tr": False,
            "n_at_risk_h_tr": None,
        }
        a0_lo = np.array([0.4] * n_sup_rows + [0.0] * n_unsup_rows, dtype=np.float64)
        a0_hi = np.array([0.4] * n_sup_rows + [1.0] * n_unsup_rows, dtype=np.float64)
        a1_lo = np.array([0.2] * n_sup_rows + [0.0] * n_unsup_rows, dtype=np.float64)
        a1_hi = np.array([0.2] * n_sup_rows + [1.0] * n_unsup_rows, dtype=np.float64)
        s_cl, s_ch, s_sl, s_sh = _sparse_boundary_valid_ci(
            a1_lo - a0_hi, a1_hi - a0_lo, n_eff=float(n_sup_rows), h_scale=1.0, alpha=0.05
        )
        return {
            **diag_base,
            "abstained": True,
            "point_estimate_withheld": True,
            "abstention_reason": "treatment_positivity_violation",
            "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained",
            "selected_alpha": 0.0,
            "empirical_support_status": "partially_identified_positivity",
            "query_structural_supported": [True, True, False, False][:n_q],
            "ctx_ate_coherence_err": None,
            "ctx_mu0_proj": None,
            "ctx_mu1_proj": None,
            "ctx_cate_proj": None,
            "warnings": [],
            "feasibility": {
                "empirical_support_status": "partially_identified_positivity",
                "ate_feasible": False,
                "ate_abstained": True,
                "ate_abstention_reasons": ["treatment_positivity_violation"],
                "ate_warnings": [],
                "cate_feasible": False,
                "cate_abstained": True,
                "cate_abstention_reason": "ate_abstained",
                "cate_warnings": [],
                "metrics": feas_metrics,
            },
            "identification_bounds": {
                "regime": "B",
                "n_folds_effective": 5,
                "fold_split_seed_effective": 17,
                "manski_ate_bound": [-0.6, 0.4],
                "manski_ate_ci_bound": [-1.0, 1.0],
                "stratified_ate_bound": [-0.4, 0.1],
                "stratified_ate_ci_bound": [float(s_cl), float(s_ch)],
                "identified_set_ci_bound": [float(s_sl), float(s_sh)],
                "ate_bound_low": -0.4,
                "ate_bound_high": 0.1,
                "bound_width_manski": 1.0,
                "bound_width_stratified": 0.5,
                "bound_width_ci": float(s_ch) - float(s_cl),
                "width_reduction_vs_manski": 0.5,
                "pre_fallback_ate_bound": [-0.4, 0.1],
                "pre_fallback_arm0_bound": [0.3, 0.55],
                "pre_fallback_arm1_bound": [0.15, 0.4],
                "tier1_ub_ate_bound": None,
                "ctx_arm0_score_lo": [0.4] * n_sup_rows + [0.0] * n_unsup_rows,
                "ctx_arm0_score_hi": [0.4] * n_sup_rows + [1.0] * n_unsup_rows,
                "ctx_arm1_score_lo": [0.2] * n_sup_rows + [0.0] * n_unsup_rows,
                "ctx_arm1_score_hi": [0.2] * n_sup_rows + [1.0] * n_unsup_rows,
                "ctx_tier1_ub_arm0_score_lo": None,
                "ctx_tier1_ub_arm0_score_hi": None,
                "ctx_tier1_ub_arm1_score_lo": None,
                "ctx_tier1_ub_arm1_score_hi": None,
                "ctx_targ_weights_arm0": [1.0] * n_ctx_eff,
                "ctx_targ_weights_arm1": [1.0] * n_ctx_eff,
                "ctx_row_t_max_arm0": None,
                "ctx_row_t_max_arm1": None,
                "ctx_row_horizon_class_arm0": None,
                "ctx_row_horizon_class_arm1": None,
                "supported_mass_arm0": float(n_sup_rows) / float(n_ctx_eff),
                "supported_mass_arm1": float(n_sup_rows) / float(n_ctx_eff),
                "ctx_supported_mask_arm0": list(sup_mask),
                "ctx_supported_mask_arm1": list(sup_mask),
                "ctx_fold_ids": fold_ids,
                "fold_arm_supported_counts": fold_sup_cnts,
                "fold_demoted_arms": [[False, False] for _ in range(5)],
                "fold_arm_tr_support_metrics": [[dict(tr_metric_ok), dict(tr_metric_ok)] for _ in range(5)],
                "crossover_fallback": False,
                "degenerate_fallback": False,
                "stratified_assumptions": "positivity_wall",
                "overlap_ate_estimate": None,
                "overlap_ate_se": None,
                "overlap_population_mass": 0.5,
            },
            "capture_state_shift": {
                "per_stream": per_stream,
                "unseen_modality_capture_query_mask": [False] * n_q,
                "unseen_joint_pattern_query_mask": [False] * n_q,
                "any_unseen_query_capture_state": False,
                "cohort_shift_warning": False,
            },
        }

    is_s3 = state == "S3"
    c0 = [0.25] * n_ctx_eff
    c1 = [0.375 + (0.125 if (is_s3 and i % 2 == 0) else 0.0) for i in range(n_ctx_eff)]
    cc = [b - a for a, b in zip(c0, c1)]
    return {
        **diag_base,
        "abstained": False,
        "point_estimate_withheld": False,
        "abstention_reason": None,
        "cate_abstained": not is_s3,
        "cate_abstention_reason": None if is_s3 else "null_or_underpowered",
        "selected_alpha": 1.0 if is_s3 else 0.0,
        "empirical_support_status": "supported_point_identified",
        "query_structural_supported": [True] * n_q,
        "ctx_ate_coherence_err": 0.0,
        "ctx_mu0_proj": c0,
        "ctx_mu1_proj": c1,
        "ctx_cate_proj": cc,
        "warnings": [],
        "feasibility": {
            "empirical_support_status": "supported_point_identified",
            "ate_feasible": True,
            "ate_abstained": False,
            "ate_abstention_reasons": [],
            "ate_warnings": [],
            "cate_feasible": is_s3,
            "cate_abstained": not is_s3,
            "cate_abstention_reason": None if is_s3 else "null_or_underpowered",
            "cate_warnings": [],
            "metrics": feas_metrics,
        },
        "identification_bounds": {
            "regime": None,
            "n_folds_effective": None,
            "fold_split_seed_effective": None,
            "manski_ate_bound": [-0.5, 0.5] if outcome_type == "binary" else None,
            "manski_ate_ci_bound": [-0.6, 0.6] if outcome_type == "binary" else None,
            "stratified_ate_bound": None,
            "stratified_ate_ci_bound": None,
            "identified_set_ci_bound": None,
            "ate_bound_low": None,
            "ate_bound_high": None,
            "bound_width_manski": 1.0 if outcome_type == "binary" else None,
            "bound_width_stratified": None,
            "bound_width_ci": None,
            "width_reduction_vs_manski": None,
            "pre_fallback_ate_bound": None,
            "pre_fallback_arm0_bound": None,
            "pre_fallback_arm1_bound": None,
            "tier1_ub_ate_bound": None,
            "ctx_arm0_score_lo": None,
            "ctx_arm0_score_hi": None,
            "ctx_arm1_score_lo": None,
            "ctx_arm1_score_hi": None,
            "ctx_tier1_ub_arm0_score_lo": None,
            "ctx_tier1_ub_arm0_score_hi": None,
            "ctx_tier1_ub_arm1_score_lo": None,
            "ctx_tier1_ub_arm1_score_hi": None,
            "ctx_targ_weights_arm0": None,
            "ctx_targ_weights_arm1": None,
            "ctx_row_t_max_arm0": None,
            "ctx_row_t_max_arm1": None,
            "ctx_row_horizon_class_arm0": None,
            "ctx_row_horizon_class_arm1": None,
            "supported_mass_arm0": 1.0,
            "supported_mass_arm1": 1.0,
            "ctx_supported_mask_arm0": None,
            "ctx_supported_mask_arm1": None,
            "ctx_fold_ids": None,
            "fold_arm_supported_counts": None,
            "fold_demoted_arms": None,
            "fold_arm_tr_support_metrics": None,
            "crossover_fallback": False,
            "degenerate_fallback": False,
            "stratified_assumptions": None,
            "overlap_ate_estimate": None,
            "overlap_ate_se": None,
            "overlap_population_mass": None,
        },
        "capture_state_shift": {
            "per_stream": per_stream,
            "unseen_modality_capture_query_mask": [False] * n_q,
            "unseen_joint_pattern_query_mask": [False] * n_q,
            "any_unseen_query_capture_state": False,
            "cohort_shift_warning": False,
        },
    }


def _mock_pred(state: str, *, n_ctx: int = 8, n_q: int = 4, ate_shift: float = 0.0) -> CausalPrediction:
    extra = _mock_strict_extra(state=state, n_ctx=n_ctx, n_q=n_q)
    if state == "S1":
        nan_arr = np.full(n_q, np.nan, dtype=np.float64)
        return CausalPrediction(
            mu0=nan_arr.copy(),
            mu1=nan_arr.copy(),
            cate=nan_arr.copy(),
            propensity_q=np.full(n_q, 0.5, dtype=np.float64),
            ate=float("nan"),
            ate_se=float("nan"),
            ate_ci_low=float("nan"),
            ate_ci_high=float("nan"),
            extra=extra,
        )
    mu0 = np.full(n_q, 0.25, dtype=np.float64)
    if state == "S2":
        mu1 = np.full(n_q, 0.375 + ate_shift, dtype=np.float64)
        cate = mu1 - mu0
        ate = float(cate[0])
        extra["ctx_mu1_proj"] = [float(mu1[0])] * n_ctx
        extra["ctx_cate_proj"] = [ate] * n_ctx
    else:
        mu1 = np.array([0.50 + ate_shift, 0.375 + ate_shift, 0.50 + ate_shift, 0.375 + ate_shift][:n_q], dtype=np.float64)
        cate = mu1 - mu0
        ate = float(np.mean(cate))
        extra["ctx_mu1_proj"] = [
            float(mu1[0] if i % 2 == 0 else mu1[1]) for i in range(n_ctx)
        ]
        extra["ctx_cate_proj"] = [b - 0.25 for b in extra["ctx_mu1_proj"]]
    return CausalPrediction(
        mu0=mu0,
        mu1=mu1,
        cate=cate,
        propensity_q=np.full(n_q, 0.5, dtype=np.float64),
        ate=ate,
        ate_se=0.05,
        ate_ci_low=ate - 1.96 * 0.05,
        ate_ci_high=ate + 1.96 * 0.05,
        extra=extra,
    )


def _mock_text_control(
    study_id: str,
    law_id: str,
    draw_idx: int,
    *,
    tokenizer_json_sha: str = _MOCK_ENC_TOK_JSON,
) -> dict[str, Any]:
    return {
        "study_id": study_id,
        "law_id": law_id,
        "draw_idx": draw_idx,
        "content_free_text_controls": {
            "families": {
                fk: {"prop_r2": 0.01, "within_ctx_prop_r2": 0.005}
                for fk in sorted(mod._CANONICAL_CF_FAMILIES)
            }
        },
        "tokenizer_surface_controls": {
            "tokenizer_provenance": {
                "tokenizer_source": "/mock/tinyoncbert_6l_384d/tokenizer.json",
                "tokenizer_sha256": tokenizer_json_sha,
                "uses_model_weights": False,
                "uses_token_ids": False,
            },
            "families": {
                fk: {"prop_r2": 0.02, "within_ctx_prop_r2": 0.008}
                for fk in sorted(mod._CANONICAL_TS_FAMILIES)
            },
        },
    }


def _write_companion_and_gate6(
    root: Path,
    *,
    prov: dict[str, Any],
    static_ok: bool = True,
    legacy_ok: bool = True,
    golden_ok: bool = True,
    include_companion: bool = True,
) -> tuple[str, str | None, dict[str, Any]]:
    ca_sha: str | None = None
    promo_ev: dict[str, bool | None] = {
        "static_source_audit_passed": None,
        "legacy_regression_passed": None,
        "golden_v2_digests_passed": None,
    }
    ca_path = root / mod.COMPANION_ATTESTATIONS_FILENAME
    ca_doc_loaded: dict[str, Any] | None = None
    if include_companion:
        ca_doc = {
            "schema_version": dev_adj.COMPANION_ATTESTATIONS_SCHEMA_VERSION,
            "git_head": prov["git_head"],
            "commit_sha": prov["git_head"],
            "oci_tree_sha1": prov["oci_tree_sha1"],
            "estimator_config_sha256": _MOCK_R11_CFG,
            "variant": "round11_unified",
            "static_source_audit_passed": static_ok,
            "legacy_regression_passed": legacy_ok,
            "golden_v2_digests_passed": golden_ok,
            "attested_utc": "2026-12-30T12:00:00Z",
        }
        ca_bytes = (json.dumps(ca_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ca_sha = mod._durable_write_raw_bytes(ca_path, ca_bytes)
        ca_doc_loaded = dev_adj.validate_and_load_companion_attestations(
            ca_path,
            expected_commit_sha=prov["git_head"],
            expected_oci_tree_sha1=prov["oci_tree_sha1"],
            expected_estimator_config_sha256=_MOCK_R11_CFG,
            expected_variant="round11_unified",
            expected_sha256=ca_sha,
        )
        promo_ev = {
            "static_source_audit_passed": static_ok,
            "legacy_regression_passed": legacy_ok,
            "golden_v2_digests_passed": golden_ok,
        }

    per_seed = [
        {
            "seed": ref["seed"],
            "study_seed": ref["study_seed"],
            "pehe_clean": 0.27,
            "pehe_noisy": 0.33,
            "flat_pehe": ref["flat_pehe"],
            "eif_se_n": ref["eif_se_n"],
            "ate_err_clean": 0.05,
            "ate_err_noisy": 0.06,
        }
        for ref in dev_adj.FROZEN_R11_PROBE6_REFERENCE_PER_SEED
    ]
    mean_flat = float(np.mean([r["flat_pehe"] for r in per_seed]))
    mean_eif = float(np.mean([r["eif_se_n"] for r in per_seed]))
    details_by_name: dict[str, dict[str, Any]] = {
        "treatment_swap_equivariance": {
            "by_outcome": {"binary": 0.0, "continuous": 0.0},
            "max_norm_err": 0.0,
            "tol": 1e-3,
        },
        "continuous_affine_equivariance": {
            "by_transform": {
                "pos": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
                "neg": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
            },
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0, "ate_se": 0.0},
            "include_negative": True,
            "max_norm_err": 0.0,
            "tol": 2e-3,
        },
        "column_permutation_and_coding_invariance": {
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0},
            "max_err": 0.0,
            "tol": 2e-3,
        },
        "query_batch_independence": {
            "components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0},
            "max_err": 0.0,
            "tol": 0.0,
        },
        "confounded_null_and_prognostic_pair_falsification": {
            k: {
                "ate": 0.0,
                "eif_se_n": v,
                "ate_limit": max(3.2 * v, 0.065),
                "false_het_sd": 0.0,
                "passed": True,
            }
            for k, v in dev_adj.FROZEN_R11_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        }
        | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {
            "boilerplate_shift": 0.001,
            "note_order_max_err": 0.0,
            "tol": 0.05,
        },
        "small_n_stability": {
            k: {"ate_err": 0.02, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in dev_adj.FROZEN_R11_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {
            "horizon_scale_norm_err": 0.0,
            "swap_norm_err": 0.0,
            "tol": 2e-3,
        },
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": dev_adj.FROZEN_R11_PROBE6_BASELINE_ID,
            "baseline_git_head": dev_adj.FROZEN_R11_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": dev_adj.FROZEN_R11_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": dev_adj.FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": dev_adj.FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_NOISY,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "seeds": [0, 1, 2, 3, 4],
            "n_seeds": 5,
            "per_seed": per_seed,
            "mean_pehe_clean": 0.27,
            "mean_pehe_noisy": 0.33,
            "mean_flat_pehe": mean_flat,
            "mean_ate_err_clean": 0.05,
            "mean_ate_err_noisy": 0.06,
            "mean_eif_se_n": mean_eif,
            "all_ate_clean_ok": True,
            "all_ate_noisy_ok": True,
            "mean_ate_clean_ok": True,
            "mean_ate_noisy_ok": True,
            "all_ate_ok": True,
            "all_clean_nonflat_080": True,
            "mean_clean_nonflat_054_passed": True,
            "mean_clean_beats_base_passed": True,
            "all_noisy_nonflat_078": True,
            "mean_noisy_nonflat_068_passed": True,
            "mean_noisy_beats_base_078_passed": True,
            "n_seeds_noisy_le_068_flat": 5,
            "seeds_noisy_068_ge3_passed": True,
        },
    }
    probes = [
        {"name": pname, "passed": True, "mandatory": True, "details": details_by_name[pname]}
        for pname in dev_adj.FROZEN_R11_GATE6_MANDATORY_PROBES
    ]
    raw_g6: dict[str, Any] = {
        "commit_sha": prov["git_head"],
        "variant": "round11_unified",
        "oci_tree_sha1": prov["oci_tree_sha1"],
        "estimator_config_sha256": _MOCK_R11_CFG,
        "passed": True,
        "probes": probes,
        "promotion_evidence": promo_ev,
    }
    if ca_sha is not None:
        raw_g6["companion_attestations_sha256"] = ca_sha
        raw_g6["companion_attestations_source_path"] = str(ca_path)
    g6_norm = dev_adj._normalize_gate6_report(
        raw_g6,
        expected_commit_sha=prov["git_head"],
        expected_variant="round11_unified",
        expected_oci_tree_sha1=prov["oci_tree_sha1"],
        expected_estimator_config_sha256=_MOCK_R11_CFG,
        expected_companion_attestations_sha256=ca_sha,
        verified_companion_attestations=ca_doc_loaded,
    )
    g6_path = root / "gate6_probes.json"
    mod._atomic_write_json(g6_path, g6_norm)
    g6_sha = mod._sha256_file(g6_path)
    g6_loaded = dev_adj._load_gate6_json(
        g6_path,
        expected_commit_sha=prov["git_head"],
        expected_variant="round11_unified",
        expected_oci_tree_sha1=prov["oci_tree_sha1"],
        expected_estimator_config_sha256=_MOCK_R11_CFG,
        expected_companion_attestations_sha256=ca_sha,
        verified_companion_attestations=ca_doc_loaded,
    )
    return g6_sha, ca_sha, g6_loaded


def _fmt_verdict_block(
    *,
    role: str,
    verdict: str,
    head: str,
    oci_tree: str,
    round_num: int = 11,
    milestone: str = "M3_PREFREEZE",
    open_p0: int = 0,
    open_p1: int = 0,
    cycles_used: Any = None,
    verdict_utc: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_version": "oci_audit_verdict_v1",
        "round": round_num,
        "milestone": milestone,
        "role": role,
        "verdict": verdict,
        "open_p0": open_p0,
        "open_p1": open_p1,
        "execution_head": head,
        "frozen_estimator_commit": head,
        "oci_tree_sha1": oci_tree,
    }
    if cycles_used is not None:
        payload["cycles_used"] = cycles_used
    if verdict_utc is not None:
        payload["verdict_utc"] = verdict_utc
    return "```json\n" + json.dumps(payload, indent=2, sort_keys=True) + "\n```\n"


def _make_mock_sealed_auth_repo(tmp_path: Path, *, prov: Mapping[str, Any], name: str = "mock_sealed_repo") -> Path:
    """Create a self-contained tmp_path repo mirror with all 5 live locked artifacts,
    3 canonical Round 11 M3 approval reports (with terminal EOF oci_audit_verdict_v1 blocks),
    and 3 unrelated dummy docs (zero REPO_ROOT writes!)."""
    mr = tmp_path / name
    mr.mkdir(parents=True, exist_ok=True)
    for rel in mod._LOCKED_ARTIFACT_RELPATHS.values():
        dst = mr / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    head = str(prov["git_head"])
    oci = str(prov["oci_tree_sha1"])
    for rel, body in (
        ("docs/swarm/round11/honesty_r11.md", f"# Honesty R11\n\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head, oci_tree=oci)}"),
        ("docs/swarm/round11/internal_audit_03_prefreeze.md", f"# Internal Audit 03\n\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head, oci_tree=oci)}"),
        ("docs/swarm/round11/astra_audit_03_prefreeze.md", f"# PASS — Round 11 M3\n\n{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head, oci_tree=oci, cycles_used=2)}"),
        ("README.md", "# unrelated readme\n"),
        ("NOTES.md", "# unrelated notes\n"),
        ("OTHER.md", "# unrelated other\n"),
    ):
        fp = mr / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(body, encoding="utf-8")
    return mr


def _write_mock_auth_record(
    dest_path: Path,
    *,
    prov: dict[str, Any],
    repo_root: Path = REPO_ROOT,
    execution_host: str | None = None,
    durable_root: Path | None = None,
    use_live_repo_hashes: bool = False,
    authorized_utc: str = "2020-01-01T00:00:00Z",
    expires_utc: str = "2099-01-01T00:00:00Z",
    overrides: dict[str, Any] | None = None,
) -> str:
    import socket as _sock

    eh = execution_host if execution_host is not None else _sock.gethostname()
    dr = str((durable_root or (REPO_ROOT.resolve().parent / ".r11_sealed_one_shot_claims")).resolve())
    if use_live_repo_hashes:
        locked = {
            k: hashlib.sha256((repo_root / rel).read_bytes()).hexdigest()
            for k, rel in mod._LOCKED_ARTIFACT_RELPATHS.items()
        }
    else:
        git_locked = mod._git_locked_artifact_sha256s_for_commit(str(prov["git_head"]), repo_root=REPO_ROOT)
        locked = {
            k: git_locked.get(k, hashlib.sha256(f"mock_locked_{k}".encode("utf-8")).hexdigest())
            for k in mod._LOCKED_ARTIFACT_RELPATHS
        }
        locked["dgp_generator"] = str(prov["adv_r11_sealed_generator_sha256"])

    rp_hon = "docs/swarm/round11/honesty_r11.md"
    rp_aud = "docs/swarm/round11/internal_audit_03_prefreeze.md"
    rp_ast = "docs/swarm/round11/astra_audit_03_prefreeze.md"

    def _rsha(rel_p: str, fallback: bytes) -> str:
        fp = repo_root / rel_p
        return hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else hashlib.sha256(fallback).hexdigest()

    doc: dict[str, Any] = {
        "schema_version": mod.AUTHORIZATION_RECORD_SCHEMA_VERSION,
        "round": mod.EXPECTED_ROUND_NUMBER,
        "milestone": mod.EXPECTED_AUTHORIZATION_MILESTONE,
        "execution_head": str(prov["git_head"]),
        "frozen_estimator_commit": str(prov["frozen_estimator_commit"]),
        "oci_tree_sha1": str(prov["oci_tree_sha1"]),
        "locked_artifact_sha256s": locked,
        "verdicts": {
            "honesty": {
                "status": "APPROVED",
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_hon,
                "report_sha256": _rsha(rp_hon, b"mock_honesty_r11"),
            },
            "auditor": {
                "status": "APPROVED",
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_aud,
                "report_sha256": _rsha(rp_aud, b"mock_auditor_r11"),
            },
            "astra_bridge": {
                "status": "PASS",
                "cycles_used": 2,
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_ast,
                "report_sha256": _rsha(rp_ast, b"mock_astra_r11"),
            },
        },
        "prior_dev_disposition": {
            "status": "COMPLETE_NO_FLAGS",
            "summary_sha256": hashlib.sha256(b"mock_prior_dev_r11").hexdigest(),
            "human_disposition": "N/A",
        },
        "claim_custody_authority": {
            "durable_root": dr,
            "execution_host": eh,
            "continuity_mode": "pull_and_verify_sha256_before_stop",
        },
        "coordinator_authorization": "[UNSEAL_AUTHORIZED]",
        "authorized_utc": authorized_utc,
        "expires_utc": expires_utc,
    }
    if overrides:
        doc.update(overrides)
    raw_b = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return mod._durable_write_raw_bytes(dest_path, raw_b)


def _populate_mock_r11_sealed_run(
    root: Path,
    *,
    claim_reg: Path | None = None,
    include_gate6: bool = True,
    include_companion: bool = True,
) -> dict[str, Any]:
    """Build a complete miniature 3-variant (`round11_unified`, `v35_base`, `round10_unified`) mocked R11 sealed archive."""
    prov = _mock_clean_provenance()
    pred_dir = root / "predictions"
    jobs_root = root / "jobs"
    commits_dir = root / "commitments"
    reg_dir = (
        claim_reg
        if claim_reg is not None
        else (root.parent / f"_claim_holder_{root.name}" / ".r11_sealed_one_shot_claims")
    )
    handle = mod._acquire_one_shot_execution_claim(
        root, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    expected_keys: set[tuple[str, str, int, str]] = set()
    commitments: list[dict[str, Any]] = []
    tc_entries: list[dict[str, Any]] = []

    cases = [
        ("mock_law_s3", 0, "factual", "S3", True),
        ("mock_law_s2", 0, "factual", "S2", False),
        ("mock_law_s1", 0, "factual", "S1", False),
    ]
    for law_id, d, ctrl, st, has_notes in cases:
        sid = f"r11_mock_{law_id}_{d}"
        sdig = hashlib.sha256(f"{sid}|{ctrl}".encode()).hexdigest()
        if has_notes:
            tc_entries.append(_mock_text_control(sid, law_id, d))
        for variant in mod.EXPECTED_VARIANTS:
            is_strict = variant in mod.STRICT_V3_VARIANTS
            shift = 0.0 if variant == "round11_unified" else 0.02
            pred = (
                _mock_pred(st, ate_shift=shift)
                if is_strict
                else CausalPrediction(
                    mu0=np.full(4, 0.35),
                    mu1=np.full(4, 0.45),
                    cate=np.full(4, 0.10),
                    propensity_q=np.full(4, 0.5),
                    ate=0.10,
                    ate_se=0.06,
                    ate_ci_low=-0.02,
                    ate_ci_high=0.22,
                    extra={"abstained": False, "dummy_arr": np.array([1.0, 2.0])},
                )
            )
            art = mod.save_r11_prediction_npz(
                pred,
                pred_dir,
                suite=mod.SUITE_NAME,
                variant=variant,
                law_id=law_id,
                draw_idx=d,
                control_kind=ctrl,
                study_id=sid,
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=is_strict,
            )
            comm = mod.make_emission_commitment(
                art,
                suite=mod.SUITE_NAME,
                provenance=prov,
                claim_id=handle.claim_id,
                claim_nonce=handle.run_nonce,
                runtime_sec=1.5,
            )
            commitments.append(comm)
            expected_keys.add((variant, law_id, d, ctrl))
            ab = bool(pred.extra.get("abstained", False))
            job_key = f"{law_id}__d{d}__{ctrl}"
            rec = {
                "job_key": job_key,
                "suite": mod.SUITE_NAME,
                "status": "ok",
                "error": None,
                "traceback": None,
                "variant": variant,
                "seed": 0,
                "law_id": law_id,
                "draw_idx": d,
                "control_kind": ctrl,
                "study_id": sid,
                "study_input_digest": sdig,
                "commit_sha": prov["git_head"],
                "worktree_content_sha256": prov["worktree_content_sha256"],
                "claim_id": handle.claim_id,
                "claim_nonce": handle.run_nonce,
                "outcome_type": "binary",
                "has_ctx_notes": has_notes,
                "runtime_sec": 1.5,
                "oracle": {"horizon": None},
                "validation": {
                    "validate_ok": True,
                    "full_arg_validated": is_strict,
                    "strict_digest_ok": True if is_strict else None,
                    "digest_sha256": art["prediction_digest"],
                    "state": st if is_strict else "S2",
                },
                "decision": {"abstained": ab},
                "metrics": (
                    {}
                    if ab
                    else {
                        "ate_pred": float(pred.ate),
                        "ate_se": float(pred.ate_se),
                        "ate_ci_low": float(pred.ate_ci_low),
                        "ate_ci_high": float(pred.ate_ci_high),
                    }
                ),
                "arrays": (
                    {}
                    if ab
                    else {
                        "mu0_pred": pred.mu0.tolist(),
                        "mu1_pred": pred.mu1.tolist(),
                        "cate_pred": pred.cate.tolist(),
                    }
                ),
                "diagnostics": {"abstained": ab},
                "prediction_artifact": art,
            }
            _stamp_mock_job_prov(
                rec, prov=prov, variant=variant, law_id=law_id, draw_idx=d, control_kind=ctrl, study_digest=sdig
            )
            j_path = jobs_root / variant / f"{job_key}.json"
            c_path = commits_dir / f"{variant}__{job_key}.json"
            mod._durable_atomic_write_json(j_path, rec)
            mod._durable_atomic_write_json(c_path, comm, sanitize=False)
            mod._record_completed_job_in_ledger(
                handle,
                job_path=j_path,
                commit_path=c_path,
                predictions_dir=pred_dir,
                comm=comm,
            )

    comm_path = root / "emission_commitments.jsonl"
    comm_lines = [
        json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for c in sorted(
            commitments,
            key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]),
        )
    ]
    comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
    comm_sha = mod._sha256_file(comm_path)

    tc_path = root / "frozen_text_controls.json"
    mod._atomic_write_json(
        tc_path,
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": len(tc_entries),
            "summary": mod.summarize_frozen_text_controls(tc_entries),
            "entries": tc_entries,
        },
    )
    tc_sha = mod._sha256_file(tc_path)

    g6_sha: str | None = None
    ca_sha: str | None = None
    if include_gate6:
        g6_sha, ca_sha, _ = _write_companion_and_gate6(
            root, prov=prov, include_companion=include_companion
        )
    auth_sha = _write_mock_auth_record(
        root / mod.AUTHORIZATION_RECORD_FILENAME, prov=prov, durable_root=reg_dir
    )

    now_iso = mod._utc_now_iso()
    meta_path = root / "run_meta.json"
    mod._atomic_write_json(
        meta_path,
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "seed": mod.EXPECTED_SEED,
            "n_laws": 3,
            "n_draws": 1,
            "n_jobs_expected": len(commitments),
            "n_jobs_committed": len(commitments),
            "n_errors": 0,
            "n_resumed": 0,
            "workers": 4,
            "run_start_utc": now_iso,
            "run_end_utc": now_iso,
            "calendar_wall_time_sec": 3.0,
            "sum_job_wall_time_sec": round(1.5 * len(commitments), 2),
            "emission_commitments_sha256": comm_sha,
            "gate6_probes_sha256": g6_sha,
            "companion_attestations_sha256": ca_sha,
            "authorization_record_sha256": auth_sha,
            "code_provenance": prov,
        },
    )
    meta_sha = mod._sha256_file(meta_path)
    mod._lock_one_shot_claim_for_scoring(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha,
        gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha,
        authorization_record_sha256=auth_sha,
    )
    claim_sha = mod._complete_one_shot_execution_claim(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha,
        gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha,
        authorization_record_sha256=auth_sha,
    )
    return {
        "expected_keys": expected_keys,
        "comm_sha": comm_sha,
        "reg_dir": reg_dir,
        "claim_sha": claim_sha,
        "g6_sha": g6_sha,
        "ca_sha": ca_sha,
        "auth_sha": auth_sha,
        "prov": prov,
    }


def _verify_kw(info: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kw: dict[str, Any] = dict(
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
        expected_commitments_sha256=info["comm_sha"],
        expected_claim_sha256=info["claim_sha"],
        expected_gate6_sha256=info["g6_sha"],
        expected_companion_attestations_sha256=info["ca_sha"],
        expected_auth_record_sha256=info.get("auth_sha"),
        expected_job_keys=info["expected_keys"],
        require_text_controls=True,
        recompute_scorecard=False,
        claim_root=info["reg_dir"],
    )
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# 1. Source Guards, Canonical 880 Roster Constants, & Fail-Closed Unseal Guard
# ---------------------------------------------------------------------------


def test_r11_sealed_source_guards_and_canonical_880_roster_constants(tmp_path: Path) -> None:
    src_path = REPO_ROOT / "scripts" / "swarm" / "run_r11_sealed_eval.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "adversarial_healthcare_r11_dgps" not in node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "adversarial_healthcare_r11_dgps" not in alias.name

    assert mod.SUITE_NAME == "adv_r11_sealed"
    assert mod.EXPECTED_MANIFEST_SHA256 == "a843e640ffc208bd4bac1a63a09cc4a3ccfb045ee5cabe4cd8ee0ad61c59f489"
    assert mod.EXPECTED_GENERATOR_SHA256 == "3915e8d0379390d061399aa8b70205bdb7fdc5480329e60ac6fe78fca751b22a"
    gen_bytes_sha = hashlib.sha256(
        (REPO_ROOT / "benchmarks" / "swarm_bench_v1" / "adversarial_healthcare_r11_dgps.py").read_bytes()
    ).hexdigest()
    assert gen_bytes_sha == mod.EXPECTED_GENERATOR_SHA256
    assert mod.EXPECTED_N_LAWS == 34
    assert mod.EXPECTED_N_DRAWS == 8
    assert mod.EXPECTED_VARIANTS == ("round11_unified", "v35_base", "round10_unified")
    assert mod.EXPECTED_NUMERIC_ABLATION_LAWS == 4
    assert mod.EXPECTED_NUMERIC_ABLATIONS == 64
    assert mod.EXPECTED_TOTAL_JOBS == 880
    assert mod._ONE_SHOT_CLAIM_REGISTRY_DIR == REPO_ROOT.resolve().parent / ".r11_sealed_one_shot_claims"

    # Fail-closed unseal guard & invalid git head guard
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal"):
        mod.run_r11_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal=False,
            expected_git_head=_MOCK_HEAD,
        )
    with pytest.raises(ValueError, match="expected_git_head"):
        mod.run_r11_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal=True,
            expected_git_head="not_a_sha",
        )

    # Archived R10 runners remain intact
    assert (REPO_ROOT / "scripts" / "swarm" / "run_r10_dev_sweep.py").is_file()
    assert (REPO_ROOT / "scripts" / "swarm" / "run_r10_sealed_eval.py").is_file()


# ---------------------------------------------------------------------------
# 2. R11-01: Portable Authenticated Relocated `--verify-only` + Native & Full Authoritative
# ---------------------------------------------------------------------------


def test_r11_01_relocated_verification_tamper_split_brain_and_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_out = tmp_path / "spot_vm_disk" / "r11_sealed_eval"
    orig_claims = tmp_path / "spot_vm_disk" / ".r11_sealed_one_shot_claims"
    info = _populate_mock_r11_sealed_run(orig_out, claim_reg=orig_claims)

    # Native structural verification using canonical `_ONE_SHOT_CLAIM_REGISTRY_DIR`!
    monkeypatch.setattr(mod, "_ONE_SHOT_CLAIM_REGISTRY_DIR", orig_claims)
    before_files = sorted(p.relative_to(orig_out) for p in orig_out.rglob("*"))
    rep_native = mod.verify_sealed_run(orig_out, **_verify_kw(info))
    monkeypatch.undo()
    after_files = sorted(p.relative_to(orig_out) for p in orig_out.rglob("*"))
    assert before_files == after_files, "--verify-only default must be strictly read-only!"
    assert rep_native["structural_integrity_verified"] is True
    assert rep_native["used_test_hooks"] is False
    assert rep_native["claim_location_mode"] == "native"
    assert rep_native["relocation_binding"] is None
    assert rep_native["one_shot_claim_verified"] is True
    assert rep_native["one_shot_claim_independently_anchored"] is True
    assert rep_native["external_ledger_verified"] is True
    assert rep_native["companion_attestations_verified"] is True
    assert rep_native["companion_attestations_sha256"] == info["ca_sha"]

    # Simulate Spot VM -> local workstation archive + claim pull (relocate BOTH and delete originals!)
    pulled_out = tmp_path / "local_workstation" / "r11_sealed_pulled"
    pulled_claims = tmp_path / "local_workstation" / ".r11_sealed_one_shot_claims"
    shutil.copytree(orig_out, pulled_out)
    shutil.copytree(orig_claims, pulled_claims)
    shutil.rmtree(orig_out)
    shutil.rmtree(orig_claims)

    # Relocated verification WITH --claim-root + --expected-claim-sha256 succeeds with ZERO path errors!
    report_out = tmp_path / "local_workstation" / "relocated_verify_report.json"
    rep_reloc = mod.verify_sealed_run(
        pulled_out,
        **_verify_kw(info, claim_root=pulled_claims, report_out=report_out),
    )
    assert rep_reloc["structural_integrity_verified"] is True
    assert rep_reloc["used_test_hooks"] is False
    assert rep_reloc["claim_location_mode"] == "relocated"
    assert rep_reloc["external_ledger_verified"] is True
    assert rep_reloc["one_shot_claim_verified"] is True
    assert rep_reloc["one_shot_claim_independently_anchored"] is True
    assert "relocated_verification_requires_expected_claim_sha256" not in rep_reloc["authoritative_missing_requirements"]
    assert "external_ledger_not_verified" not in rep_reloc["authoritative_missing_requirements"]
    rb = rep_reloc["relocation_binding"]
    assert isinstance(rb, dict) and rb["relocated"] is True
    assert rb["original_output_dir"] == str(orig_out.resolve())
    assert rb["verified_output_dir"] == str(pulled_out.resolve())
    assert rb["claim_sha256"] == info["claim_sha"]
    assert report_out.is_file()
    assert not (pulled_out / "verification_report.json").exists()

    # Relocated verification WITHOUT --expected-claim-sha256 degrades cleanly to structural_only!
    rep_no_pin = mod.verify_sealed_run(
        pulled_out,
        **_verify_kw(info, claim_root=pulled_claims, expected_claim_sha256=None),
    )
    assert rep_no_pin["structural_integrity_verified"] is True
    assert rep_no_pin["verification_mode"] == "structural_only"
    assert rep_no_pin["authoritative_sealed_verified"] is False
    assert "relocated_verification_requires_expected_claim_sha256" in rep_no_pin["authoritative_missing_requirements"]

    # Tamper 1: claim_root placed inside output_dir MUST fail closed
    inside_claims = pulled_out / ".nested_claims"
    shutil.copytree(pulled_claims, inside_claims)
    try:
        with pytest.raises(mod.SealedVerificationError):
            mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=inside_claims))
    finally:
        shutil.rmtree(inside_claims)

    # Tamper 2: Split-brain conflicting claim at the original host claim path MUST fail closed!
    orig_claims.mkdir(parents=True, exist_ok=True)
    orig_claim_file = orig_claims / f"{mod.SUITE_NAME}.claim.json"
    bad_orig_doc = json.loads((pulled_claims / f"{mod.SUITE_NAME}.claim.json").read_text(encoding="utf-8"))
    bad_orig_doc["pid"] = int(bad_orig_doc["pid"]) + 1
    orig_claim_file.write_text(json.dumps(bad_orig_doc), encoding="utf-8")
    try:
        with pytest.raises(mod.SealedVerificationError, match="Split-brain"):
            mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=pulled_claims))
    finally:
        shutil.rmtree(orig_claims)

    # Tamper 3: Missing claim under explicit --claim-root MUST fail closed
    empty_claims = tmp_path / "empty_claims"
    empty_claims.mkdir()
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=empty_claims))

    # Tamper 4: External claim byte tamper (append trailing space) MUST fail closed
    tampered_claims = tmp_path / "tampered_claims"
    shutil.copytree(pulled_claims, tampered_claims)
    cf = tampered_claims / f"{mod.SUITE_NAME}.claim.json"
    cf.write_bytes(cf.read_bytes() + b" ")
    with pytest.raises(mod.SealedVerificationError, match="byte/content mismatch"):
        mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=tampered_claims))

    # Tamper 5: Missing ledger_head.json in relocated claim dir MUST fail closed
    no_head_claims = tmp_path / "no_head_claims"
    shutil.copytree(pulled_claims, no_head_claims)
    (no_head_claims / f"{mod.SUITE_NAME}.ledger_head.json").unlink()
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=no_head_claims))

    # Tamper 6: Truncated completed_jobs.jsonl in relocated claim dir MUST fail closed
    trunc_claims = tmp_path / "trunc_claims"
    shutil.copytree(pulled_claims, trunc_claims)
    lp = trunc_claims / f"{mod.SUITE_NAME}.completed_jobs.jsonl"
    lines = lp.read_text(encoding="utf-8").splitlines()
    lp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=trunc_claims))


def test_r11_01_full_native_and_relocated_authoritative_sealed_verified_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end zero-test-hook verification resolving BOTH `native_authoritative` AND
    `relocated_authoritative` with `authoritative_sealed_verified == True` locally on a
    100%-synthetic 1-law/1-draw/3-job mock sealed suite (ZERO contact with real adv_r11_sealed!)."""
    @dataclass(frozen=True)
    class _MiniTruth:
        ate_pop: float
        ate_query: float
        outcome_scale: float
        eif_se_n: float
        horizon: float | None
        mu0_q: np.ndarray
        mu1_q: np.ndarray
        cate_q: np.ndarray
        metadata: dict[str, Any]
        sigma0_sq_q: np.ndarray | None = None
        sigma1_sq_q: np.ndarray | None = None

    def _build_mini_study_and_truth() -> tuple[FactualStudy, _MiniTruth]:
        n_ctx, n_q = 8, 4
        x_ctx = np.array([[float(i % 2), float(i) / 8.0, 0.5, -0.2] for i in range(n_ctx)], dtype=np.float64)
        a_ctx = np.array([i % 2 for i in range(n_ctx)], dtype=np.int64)
        y_ctx = np.array([0.0 if (i % 2 == 0) else 1.0 for i in range(n_ctx)], dtype=np.float64)
        x_q = np.array([[0.0, 0.1, 0.5, -0.2], [1.0, 0.3, 0.5, -0.2], [0.0, 0.6, 0.5, -0.2], [1.0, 0.9, 0.5, -0.2]], dtype=np.float64)
        study = FactualStudy(
            study_id="r11_mini_auth_s3_d0",
            outcome_type="binary",
            modality="tabular_only",
            A_ctx=a_ctx,
            Y_ctx=y_ctx,
            n_q=n_q,
            X_manual_ctx=x_ctx,
            X_manual_q=x_q,
            manual_feature_names=("x0", "x1", "x2", "x3"),
        )
        mu0_q = np.full(n_q, 0.25, dtype=np.float64)
        mu1_q = np.array([0.48, 0.38, 0.48, 0.38], dtype=np.float64)
        cate_q = mu1_q - mu0_q
        truth = _MiniTruth(
            ate_pop=float(np.mean(cate_q)),
            ate_query=float(np.mean(cate_q)),
            outcome_scale=1.0,
            eif_se_n=0.05,
            horizon=None,
            mu0_q=mu0_q,
            mu1_q=mu1_q,
            cate_q=cate_q,
            metadata={"unsupported_query_mask": [False] * n_q},
        )
        return study, truth

    mini_study, mini_truth = _build_mini_study_and_truth()

    @dataclass(frozen=True)
    class _MiniSealedLaw:
        law_id: str = "mini_auth_bin"
        family_id: str = "f1_skewed_bin"
        stress_family: str = "F1"
        evaluation_group: str = "calibration_hte"
        outcome_type: str = "binary"
        modality: str = "tabular_only"
        draws: tuple[int, ...] = (0,)
        structurally_identified: bool = True
        identification_status: str = "point_identified"
        ate_feasible: bool = True
        ate_infeasibility_kind: str | None = None
        cate_feasible: bool = True
        cate_is_null_or_underpowered: bool = False
        has_unseen_capture_shift: bool = False
        has_numeric_ablations: bool = False
        numeric_unit_regime: str | None = None
        cate_structure: str = "none"
        manifest_sha256: str = _MOCK_MANIFEST

        def sample_draw(self, draw_idx: int) -> tuple[FactualStudy, _MiniTruth]:
            assert int(draw_idx) == 0
            return mini_study, mini_truth

    mini_law = _MiniSealedLaw()

    # Inject purely synthetic mock module so verify_sealed_run uses ZERO test-hook kwargs!
    fake_mod = types.ModuleType("benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps")
    fake_mod.get_adversarial_healthcare_r11_sealed_laws = lambda: (mini_law,)  # type: ignore[attr-defined]
    fake_mod.apply_r11_numeric_control = lambda study, **kw: study  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps", fake_mod)
    monkeypatch.setattr(mod, "EXPECTED_N_LAWS", 1)
    monkeypatch.setattr(mod, "EXPECTED_N_DRAWS", 1)
    monkeypatch.setattr(mod, "EXPECTED_TOTAL_JOBS", 3)

    orig_out = tmp_path / "vm_run" / "sealed_out"
    orig_claims = tmp_path / "vm_run" / ".r11_sealed_one_shot_claims"
    live_r11_head = dev_adj._git_head_sha()
    live_r11_oci = dev_adj._git_oci_tree_sha1(live_r11_head)
    live_r11_locked = mod._git_locked_artifact_sha256s_for_commit(live_r11_head, repo_root=REPO_ROOT)
    assert set(live_r11_locked.keys()) == set(mod._LOCKED_ARTIFACT_RELPATHS.keys())
    monkeypatch.setattr(dev_adj, "FROZEN_CANDIDATE_FREEZE_COMMIT", live_r11_head)
    prov = _mock_clean_provenance()
    prov["git_head"] = live_r11_head
    prov["oci_tree_sha1"] = live_r11_oci
    prov["frozen_estimator_commit"] = live_r11_head
    prov["worktree_content_sha256"] = mod.compute_worktree_content_sha256(live_r11_head, "clean", "none")
    prov["adv_r11_sealed_generator_sha256"] = live_r11_locked["dgp_generator"]
    prov["locked_artifact_sha256s"] = dict(live_r11_locked)
    handle = mod._acquire_one_shot_execution_claim(
        orig_out, provenance=prov, resume_interrupted_run=False, _claim_root_override=orig_claims
    )

    pred_dir = orig_out / "predictions"
    jobs_root = orig_out / "jobs"
    commits_dir = orig_out / "commitments"
    sdig = mini_study.input_digest()

    commitments: list[dict[str, Any]] = []
    recs_by_var: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in mod.EXPECTED_VARIANTS}
    for variant in mod.EXPECTED_VARIANTS:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        if variant == "round11_unified":
            pred = _mock_pred("S3", n_ctx=8, n_q=4, ate_shift=0.0)
        elif variant == "round10_unified":
            pred = _mock_pred("S3", n_ctx=8, n_q=4, ate_shift=0.03)
        else:
            pred = CausalPrediction(
                mu0=np.full(4, 0.30, dtype=np.float64),
                mu1=np.full(4, 0.40, dtype=np.float64),
                cate=np.full(4, 0.10, dtype=np.float64),
                propensity_q=np.full(4, 0.5, dtype=np.float64),
                ate=0.10,
                ate_se=0.06,
                ate_ci_low=-0.02,
                ate_ci_high=0.22,
                extra={"abstained": False},
            )
        art = mod.save_r11_prediction_npz(
            pred,
            pred_dir,
            suite=mod.SUITE_NAME,
            variant=variant,
            law_id=mini_law.law_id,
            draw_idx=0,
            control_kind="factual",
            study_id=mini_study.study_id,
            seed=0,
            study_input_digest=sdig,
            require_v3_strict=is_strict,
        )
        comm = mod.make_emission_commitment(
            art,
            suite=mod.SUITE_NAME,
            provenance=prov,
            claim_id=handle.claim_id,
            claim_nonce=handle.run_nonce,
            runtime_sec=1.2,
        )
        commitments.append(comm)
        rec = dev_adj._json_safe(
            dev_adj._evaluate_single_prediction(
                law=mini_law,
                draw_idx=0,
                control_kind="factual",
                study=mini_study,
                truth=mini_truth,
                pred=pred,
                variant=variant,
                runtime_sec=1.2,
                commit_sha=prov["git_head"],
                study_digest=sdig,
            )
        )
        rec["suite"] = mod.SUITE_NAME
        rec["seed"] = mod.EXPECTED_SEED
        rec["study_id"] = mini_study.study_id
        rec["error"] = None
        rec["traceback"] = None
        rec["has_ctx_notes"] = False
        rec["runtime_sec"] = 1.2
        rec["prediction_artifact"] = art
        rec["worktree_content_sha256"] = prov["worktree_content_sha256"]
        rec["claim_id"] = handle.claim_id
        rec["claim_nonce"] = handle.run_nonce
        _stamp_mock_job_prov(
            rec, prov=prov, variant=variant, law_id=mini_law.law_id, draw_idx=0, control_kind="factual", study_digest=sdig
        )
        job_key = f"{mini_law.law_id}__d0__factual"
        recs_by_var[variant][job_key] = rec
        j_path = jobs_root / variant / f"{job_key}.json"
        c_path = commits_dir / f"{variant}__{job_key}.json"
        mod._durable_atomic_write_json(j_path, rec)
        mod._durable_atomic_write_json(c_path, comm, sanitize=False)
        mod._record_completed_job_in_ledger(
            handle, job_path=j_path, commit_path=c_path, predictions_dir=pred_dir, comm=comm
        )

    comm_path = orig_out / "emission_commitments.jsonl"
    comm_lines = [
        json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
    ]
    comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
    comm_sha = mod._sha256_file(comm_path)

    tc_path = orig_out / "frozen_text_controls.json"
    mod._atomic_write_json(
        tc_path,
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": 0,
            "summary": mod.summarize_frozen_text_controls([]),
            "entries": [],
        },
    )
    tc_sha = mod._sha256_file(tc_path)

    g6_sha, ca_sha, g6_norm = _write_companion_and_gate6(orig_out, prov=prov, include_companion=True)
    ca_loaded_nat = dev_adj.validate_and_load_companion_attestations(
        orig_out / mod.COMPANION_ATTESTATIONS_FILENAME
    )
    auth_sha_nat = _write_mock_auth_record(
        orig_out / mod.AUTHORIZATION_RECORD_FILENAME, prov=prov, durable_root=orig_claims
    )

    now_iso = mod._utc_now_iso()
    meta_path = orig_out / "run_meta.json"
    mod._atomic_write_json(
        meta_path,
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "seed": mod.EXPECTED_SEED,
            "n_laws": 1,
            "n_draws": 1,
            "n_jobs_expected": 3,
            "n_jobs_committed": 3,
            "n_errors": 0,
            "n_resumed": 0,
            "workers": 1,
            "run_start_utc": now_iso,
            "run_end_utc": now_iso,
            "calendar_wall_time_sec": 3.6,
            "sum_job_wall_time_sec": 3.6,
            "emission_commitments_sha256": comm_sha,
            "gate6_probes_sha256": g6_sha,
            "companion_attestations_sha256": ca_sha,
            "authorization_record_sha256": auth_sha_nat,
            "code_provenance": prov,
        },
    )
    meta_sha = mod._sha256_file(meta_path)

    sc = dev_adj.score_records(
        recs_by_var["round11_unified"],
        recs_by_var["v35_base"],
        r10_base_all=recs_by_var["round10_unified"],
        laws=(mini_law,),
        threshold_profile="r11_strict",
        gate6_report=g6_norm,
        suite_label=mod.SUITE_NAME,
        manifest_sha256=_MOCK_MANIFEST,
        cand_dir_str=str(jobs_root / "round11_unified"),
        base_dir_str=str(jobs_root / "v35_base"),
        r10_base_dir_str=str(jobs_root / "round10_unified"),
        execution_n_errors=0,
        n_committed_override=1,
        expected_candidate_commit_sha=live_r11_head,
        expected_v35_commit_sha=live_r11_head,
        expected_r10_commit_sha=live_r11_head,
        expected_frozen_candidate_commit_sha=live_r11_head,
        expected_baseline_oci_tree_sha1=live_r11_oci,
        companion_attestations=ca_loaded_nat,
    )
    mod._write_r11_scorecard_files(orig_out, sc)
    sc_sha = mod._sha256_file(orig_out / "scorecard_r11_strict.json")

    mod._lock_one_shot_claim_for_scoring(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha,
        gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha,
        authorization_record_sha256=auth_sha_nat,
    )
    claim_sha = mod._complete_one_shot_execution_claim(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha,
        gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha,
        authorization_record_sha256=auth_sha_nat,
        scorecard_sha256=sc_sha,
    )

    # 1) Native full verification -> native_authoritative & authoritative_sealed_verified == True!
    orig_canonical_reg = mod._ONE_SHOT_CLAIM_REGISTRY_DIR
    monkeypatch.setattr(mod, "_ONE_SHOT_CLAIM_REGISTRY_DIR", orig_claims)
    rep_nat = mod.verify_sealed_run(
        orig_out,
        expected_git_head=live_r11_head,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=live_r11_locked["dgp_generator"],
        expected_frozen_estimator_commit=live_r11_head,
        expected_commitments_sha256=comm_sha,
        expected_claim_sha256=claim_sha,
        expected_gate6_sha256=g6_sha,
        expected_companion_attestations_sha256=ca_sha,
        expected_auth_record_sha256=auth_sha_nat,
        require_text_controls=True,
        recompute_scorecard=True,
        claim_root=orig_claims,
    )
    monkeypatch.setattr(mod, "_ONE_SHOT_CLAIM_REGISTRY_DIR", orig_canonical_reg)
    assert rep_nat["authoritative_sealed_verified"] is True, rep_nat["authoritative_missing_requirements"]
    assert rep_nat["verification_mode"] == "native_authoritative"
    assert rep_nat["claim_location_mode"] == "native"
    assert rep_nat["used_test_hooks"] is False
    assert rep_nat["companion_attestations_verified"] is True
    assert rep_nat["authorization_record_verified"] is True

    # 2) Relocate archive + claim directory to brand-new paths and delete originals!
    pulled_out = tmp_path / "local_host" / "pulled_sealed_out"
    pulled_claims = tmp_path / "local_host" / ".r11_sealed_one_shot_claims"
    shutil.copytree(orig_out, pulled_out)
    shutil.copytree(orig_claims, pulled_claims)
    shutil.rmtree(orig_out)
    shutil.rmtree(orig_claims)

    rep_rel = mod.verify_sealed_run(
        pulled_out,
        expected_git_head=live_r11_head,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=live_r11_locked["dgp_generator"],
        expected_frozen_estimator_commit=live_r11_head,
        expected_commitments_sha256=comm_sha,
        expected_claim_sha256=claim_sha,
        expected_gate6_sha256=g6_sha,
        expected_companion_attestations_sha256=ca_sha,
        expected_auth_record_sha256=auth_sha_nat,
        require_text_controls=True,
        recompute_scorecard=True,
        claim_root=pulled_claims,
    )
    assert rep_rel["authoritative_sealed_verified"] is True, rep_rel["authoritative_missing_requirements"]
    assert rep_rel["verification_mode"] == "relocated_authoritative"
    assert rep_rel["claim_location_mode"] == "relocated"
    assert rep_rel["relocation_binding"]["relocated"] is True
    assert rep_rel["used_test_hooks"] is False
    assert rep_rel["companion_attestations_verified"] is True
    assert rep_rel["authorization_record_verified"] is True
    assert rep_rel["full_scorecard_verified"] is True

    # 3) Relocated WITHOUT expected_claim_sha256 degrades cleanly to structural_only!
    rep_rel_unpinned = mod.verify_sealed_run(
        pulled_out,
        expected_git_head=live_r11_head,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=live_r11_locked["dgp_generator"],
        expected_frozen_estimator_commit=live_r11_head,
        expected_commitments_sha256=comm_sha,
        expected_claim_sha256=None,
        expected_gate6_sha256=g6_sha,
        expected_companion_attestations_sha256=ca_sha,
        expected_auth_record_sha256=auth_sha_nat,
        require_text_controls=True,
        recompute_scorecard=True,
        claim_root=pulled_claims,
    )
    assert rep_rel_unpinned["structural_integrity_verified"] is True
    assert rep_rel_unpinned["authoritative_sealed_verified"] is False
    assert rep_rel_unpinned["verification_mode"] == "structural_only"
    assert "relocated_verification_requires_expected_claim_sha256" in rep_rel_unpinned["authoritative_missing_requirements"]


# ---------------------------------------------------------------------------
# 3. R11-02: Inline Companion Attestations Pre-Claim Guards & Tamper Rejection
# ---------------------------------------------------------------------------


def test_r11_02_companion_attestations_preclaim_guards_and_offline_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Guard 1: --companion-attestations-json without --run-gate6-probes fails BEFORE touching provenance/claim
    dummy_ca = tmp_path / "dummy_ca.json"
    dummy_ca.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="without --run-gate6-probes"):
        mod.run_r11_sealed_evaluation(
            tmp_path / "out_no_g6",
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            run_gate6_probes=False,
            companion_attestations_json=dummy_ca,
        )

    # Guard 2: Mismatched companion attestations fails BEFORE _acquire_one_shot_execution_claim is called!
    prov = _mock_clean_provenance()
    claim_called = {"called": False}

    def _fail_if_claim_called(*a: Any, **kw: Any) -> Any:
        claim_called["called"] = True
        raise AssertionError("Claim must NOT be acquired when companion attestations fail validation!")

    monkeypatch.setattr(mod, "capture_r11_sealed_provenance", lambda *a, **kw: prov)
    monkeypatch.setattr(mod, "verify_clean_frozen_provenance", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(mod, "_acquire_one_shot_execution_claim", _fail_if_claim_called)

    bad_ca = tmp_path / "mismatched_ca.json"
    bad_ca.write_text(
        json.dumps(
            {
                "schema_version": dev_adj.COMPANION_ATTESTATIONS_SCHEMA_VERSION,
                "git_head": "f" * 40,  # mismatch vs prov["git_head"]!
                "oci_tree_sha1": prov["oci_tree_sha1"],
                "estimator_config_sha256": _MOCK_R11_CFG,
                "variant": "round11_unified",
                "static_source_audit_passed": True,
                "legacy_regression_passed": True,
                "golden_v2_digests_passed": True,
            }
        ),
        encoding="utf-8",
    )
    mock_repo_ca = _make_mock_sealed_auth_repo(tmp_path, prov=prov, name="mock_repo_ca")
    monkeypatch.setattr(mod, "REPO_ROOT", mock_repo_ca)
    valid_auth_p = tmp_path / "valid_auth_preclaim.json"
    _write_mock_auth_record(valid_auth_p, prov=prov, repo_root=mock_repo_ca, use_live_repo_hashes=True)
    with pytest.raises(ValueError, match="git_head"):
        mod.run_r11_sealed_evaluation(
            tmp_path / "out_bad_ca",
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            auth_record_json=valid_auth_p,
            run_gate6_probes=True,
            companion_attestations_json=bad_ca,
        )
    assert claim_called["called"] is False

    # Offline tamper checks on a completed archive
    monkeypatch.undo()
    run_dir = tmp_path / "r11_ca_tamper"
    info = _populate_mock_r11_sealed_run(run_dir, include_gate6=True, include_companion=True)

    # Wrong expected_companion_attestations_sha256 pin MUST fail
    with pytest.raises(mod.SealedVerificationError, match="companion_attestations_sha256 mismatch"):
        mod.verify_sealed_run(run_dir, **_verify_kw(info, expected_companion_attestations_sha256="0" * 64))

    # Tampering companion_attestations.json on disk MUST fail
    tamper_dir = tmp_path / "r11_ca_byte_tamper"
    shutil.copytree(run_dir, tamper_dir)
    ca_f = tamper_dir / mod.COMPANION_ATTESTATIONS_FILENAME
    ca_f.write_bytes(ca_f.read_bytes() + b"\n")
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(tamper_dir, **_verify_kw(info, expected_companion_attestations_sha256=None))

    # Deleting companion_attestations.json when referenced by run_meta/claim/gate6 MUST fail
    del_dir = tmp_path / "r11_ca_deleted"
    shutil.copytree(run_dir, del_dir)
    (del_dir / mod.COMPANION_ATTESTATIONS_FILENAME).unlink()
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(del_dir, **_verify_kw(info, expected_companion_attestations_sha256=None))

    # Deleting gate6_probes.json while companion_attestations.json remains MUST fail
    no_g6_dir = tmp_path / "r11_ca_without_g6"
    shutil.copytree(run_dir, no_g6_dir)
    (no_g6_dir / "gate6_probes.json").unlink()
    rm_p = no_g6_dir / "run_meta.json"
    rm_d = json.loads(rm_p.read_text(encoding="utf-8"))
    rm_d["gate6_probes_sha256"] = None
    rm_p.write_text(json.dumps(rm_d), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="without gate6_probes.json"):
        mod.verify_sealed_run(no_g6_dir, **_verify_kw(info, expected_gate6_sha256=None))

    # Strict RFC-8259 duplicate-key smuggling on run_meta.json & companion_attestations.json MUST fail closed!
    dup_meta_dir = tmp_path / "r11_dup_meta"
    shutil.copytree(run_dir, dup_meta_dir)
    rm_raw = (dup_meta_dir / "run_meta.json").read_text(encoding="utf-8").strip()
    assert rm_raw.endswith("}")
    (dup_meta_dir / "run_meta.json").write_text(rm_raw[:-1] + ', "n_errors": 0}', encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="Duplicate JSON object key"):
        mod.verify_sealed_run(dup_meta_dir, **_verify_kw(info))

    dup_ca_p = tmp_path / "dup_ca_preclaim.json"
    dup_ca_p.write_text(
        '{"schema_version": "r11_companion_attestations_v1", '
        f'"git_head": "{_MOCK_HEAD}", "oci_tree_sha1": "{_MOCK_OCI_TREE}", '
        f'"estimator_config_sha256": "{_MOCK_R11_CFG}", "variant": "round11_unified", '
        '"static_source_audit_passed": false, "static_source_audit_passed": true, '
        '"legacy_regression_passed": true, "golden_v2_digests_passed": true}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        dev_adj.validate_and_load_companion_attestations(dup_ca_p)

    # AUD11-M1-P1-02 regression: forging promotion_evidence={True,True,True} inside gate6_probes.json
    # WITHOUT companion_attestations.json (and omitting companion_attestations_sha256) MUST fail closed!
    forged_dir = tmp_path / "r11_forged_promo_ev_no_ca"
    forged_claims = tmp_path / "forged_holder" / ".r11_sealed_one_shot_claims"
    info_no_ca = _populate_mock_r11_sealed_run(
        forged_dir, claim_reg=forged_claims, include_gate6=True, include_companion=False
    )
    assert info_no_ca["ca_sha"] is None
    assert not (forged_dir / mod.COMPANION_ATTESTATIONS_FILENAME).exists()
    # Forge promotion_evidence inside gate6_probes.json and re-sign run_meta + claim hashes!
    g6_fp = forged_dir / "gate6_probes.json"
    g6_fd = json.loads(g6_fp.read_text(encoding="utf-8"))
    g6_fd["promotion_evidence"] = {
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
    }
    g6_fd["promotion_evidence_complete"] = True
    mod._atomic_write_json(g6_fp, g6_fd)
    new_g6_sha = mod._sha256_file(g6_fp)
    rm_fp = forged_dir / "run_meta.json"
    rm_fd = json.loads(rm_fp.read_text(encoding="utf-8"))
    rm_fd["gate6_probes_sha256"] = new_g6_sha
    mod._atomic_write_json(rm_fp, rm_fd)
    new_rm_sha = mod._sha256_file(rm_fp)
    cl_fp = forged_dir / mod.ONE_SHOT_CLAIM_FILENAME
    cl_fd = json.loads(cl_fp.read_text(encoding="utf-8"))
    cl_fd["gate6_probes_sha256"] = new_g6_sha
    cl_fd["run_meta_sha256"] = new_rm_sha
    cl_raw = (json.dumps(cl_fd, indent=2, sort_keys=True) + "\n").encode("utf-8")
    cl_fp.write_bytes(cl_raw)
    (forged_claims / f"{mod.SUITE_NAME}.claim.json").write_bytes(cl_raw)
    new_cl_sha = mod._sha256_file(cl_fp)
    with pytest.raises(mod.SealedVerificationError, match="authenticated companion attestations|unauthenticated promotion_evidence"):
        mod.verify_sealed_run(
            forged_dir,
            **_verify_kw(
                info_no_ca,
                claim_root=forged_claims,
                expected_claim_sha256=new_cl_sha,
                expected_gate6_sha256=new_g6_sha,
                expected_companion_attestations_sha256=None,
            ),
        )


# ---------------------------------------------------------------------------
# 4. Permanent Retirement Guardrails (Live 11/11 + Simulated 12/12 R11 Retirement)
# ---------------------------------------------------------------------------


def test_r11_permanent_retirement_guard_live_11_and_simulated_r11(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retired = mod._get_retired_sealed_suites(REPO_ROOT)
    expected_11 = {
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
        "adv_r5_sealed",
        "adv_r6_sealed",
        "adv_r7_sealed",
        "adv_r8_sealed",
        "adv_r9_sealed",
        "adv_r10_sealed",
        "adv_power_sealed",
    }
    assert expected_11.issubset(retired)
    assert len(retired) >= 11
    assert mod.SUITE_NAME not in retired

    # Simulate post-M4 retirement of adv_r11_sealed -> BOTH fresh AND resume refused!
    monkeypatch.setattr(mod, "_get_retired_sealed_suites", lambda repo_root=REPO_ROOT: retired | {mod.SUITE_NAME})
    for resume_flag in (False, True):
        with pytest.raises(RuntimeError, match="permanently retired"):
            mod.run_r11_sealed_evaluation(
                tmp_path / f"retired_r11_{resume_flag}",
                confirm_sealed_unseal=True,
                expected_git_head=_MOCK_HEAD,
                resume_interrupted_run=resume_flag,
            )


# ---------------------------------------------------------------------------
# 5. Crash/Resume Claim Continuity, Dual Tokenizer Pin, & Strict RFC-3339 UTC
# ---------------------------------------------------------------------------


def test_r11_claim_interrupt_resume_continuity_and_rfc3339_dual_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Strict RFC-3339 UTC checks
    assert mod.parse_canonical_utc_timestamp("2026-12-30T12:34:56Z", label="test_ts") is not None
    assert mod.parse_canonical_utc_timestamp("2026-12-30T12:34:56.123456+00:00", label="test_ts") is not None
    for bad_ts in ("2026-12-30 12:34:56Z", "2026-12-30T12:34:56+00:75", "2026-12-30T12:34:56", "not-a-ts"):
        with pytest.raises(ValueError):
            mod.parse_canonical_utc_timestamp(bad_ts, label="test_ts")

    # Crash/resume one-shot claim continuity across 2 run nonces
    out_dir = tmp_path / "resume_out"
    reg_dir = tmp_path / ".r11_resume_claims"
    prov = _mock_clean_provenance()
    pred_dir = out_dir / "predictions"
    jobs_root = out_dir / "jobs"
    commits_dir = out_dir / "commitments"

    h1 = mod._acquire_one_shot_execution_claim(
        out_dir, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    nonce1 = h1.run_nonce
    expected_keys: set[tuple[str, str, int, str]] = set()
    commitments: list[dict[str, Any]] = []

    def _emit_one(handle: Any, variant: str, law_id: str, d: int, st: str) -> None:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        sid = f"r11_res_{law_id}_{d}"
        sdig = hashlib.sha256(f"{sid}|factual".encode()).hexdigest()
        pred = (
            _mock_pred(st)
            if is_strict
            else CausalPrediction(
                mu0=np.full(4, 0.35),
                mu1=np.full(4, 0.45),
                cate=np.full(4, 0.10),
                propensity_q=np.full(4, 0.5),
                ate=0.10,
                ate_se=0.06,
                ate_ci_low=-0.02,
                ate_ci_high=0.22,
                extra={"abstained": False},
            )
        )
        art = mod.save_r11_prediction_npz(
            pred,
            pred_dir,
            suite=mod.SUITE_NAME,
            variant=variant,
            law_id=law_id,
            draw_idx=d,
            control_kind="factual",
            study_id=sid,
            seed=0,
            study_input_digest=sdig,
            require_v3_strict=is_strict,
        )
        comm = mod.make_emission_commitment(
            art,
            suite=mod.SUITE_NAME,
            provenance=prov,
            claim_id=handle.claim_id,
            claim_nonce=handle.run_nonce,
            runtime_sec=1.0,
        )
        commitments.append(comm)
        expected_keys.add((variant, law_id, d, "factual"))
        job_key = f"{law_id}__d{d}__factual"
        rec = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": d,
            "control_kind": "factual",
            "study_id": sid,
            "study_input_digest": sdig,
            "commit_sha": prov["git_head"],
            "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": handle.claim_id,
            "claim_nonce": handle.run_nonce,
            "outcome_type": "binary",
            "has_ctx_notes": False,
            "runtime_sec": 1.0,
            "oracle": {"horizon": None},
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": art["prediction_digest"],
                "state": st if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {"ate_pred": float(pred.ate), "ate_se": float(pred.ate_se), "ate_ci_low": float(pred.ate_ci_low), "ate_ci_high": float(pred.ate_ci_high)},
            "arrays": {"mu0_pred": pred.mu0.tolist(), "mu1_pred": pred.mu1.tolist(), "cate_pred": pred.cate.tolist()},
            "diagnostics": {"abstained": False},
            "prediction_artifact": art,
        }
        _stamp_mock_job_prov(
            rec, prov=prov, variant=variant, law_id=law_id, draw_idx=d, control_kind="factual", study_digest=sdig
        )
        jp = jobs_root / variant / f"{job_key}.json"
        cp = commits_dir / f"{variant}__{job_key}.json"
        mod._durable_atomic_write_json(jp, rec)
        mod._durable_atomic_write_json(cp, comm, sanitize=False)
        mod._record_completed_job_in_ledger(handle, job_path=jp, commit_path=cp, predictions_dir=pred_dir, comm=comm)

    # Attempt 1 writes 1 job, then gets interrupted (e.g. Spot VM preemption!)
    _emit_one(h1, "round11_unified", "mock_resume_law", 0, "S3")
    mod._mark_one_shot_claim_interrupted(h1, reason="spot_preemption_test")
    h1.release()

    # Attempt 2 resumes cleanly under a new run_nonce with recovery_count == 1
    h2 = mod._acquire_one_shot_execution_claim(
        out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
    )
    assert h2.claim_id == h1.claim_id
    assert h2.run_nonce != nonce1
    assert set(h2.known_run_nonces) == {nonce1, h2.run_nonce}

    _emit_one(h2, "v35_base", "mock_resume_law", 0, "S2")
    _emit_one(h2, "round10_unified", "mock_resume_law", 0, "S3")

    comm_path = out_dir / "emission_commitments.jsonl"
    comm_lines = [
        json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
    ]
    comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
    comm_sha = mod._sha256_file(comm_path)

    tc_path = out_dir / "frozen_text_controls.json"
    mod._atomic_write_json(
        tc_path,
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": 0,
            "summary": mod.summarize_frozen_text_controls([]),
            "entries": [],
        },
    )
    tc_sha = mod._sha256_file(tc_path)
    now_iso = mod._utc_now_iso()
    meta_path = out_dir / "run_meta.json"
    mod._atomic_write_json(
        meta_path,
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "seed": mod.EXPECTED_SEED,
            "n_laws": 1,
            "n_draws": 1,
            "n_jobs_expected": 3,
            "n_jobs_committed": 3,
            "n_errors": 0,
            "n_resumed": 1,
            "workers": 1,
            "run_start_utc": now_iso,
            "run_end_utc": now_iso,
            "calendar_wall_time_sec": 3.0,
            "sum_job_wall_time_sec": 3.0,
            "emission_commitments_sha256": comm_sha,
            "gate6_probes_sha256": None,
            "companion_attestations_sha256": None,
            "code_provenance": prov,
        },
    )
    meta_sha = mod._sha256_file(meta_path)
    mod._lock_one_shot_claim_for_scoring(
        h2, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=tc_sha
    )
    claim_sha = mod._complete_one_shot_execution_claim(
        h2, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=tc_sha
    )
    h2.release()

    # Verify both native AND relocated after crash/resume!
    monkeypatch.setattr(mod, "_ONE_SHOT_CLAIM_REGISTRY_DIR", reg_dir)
    rep = mod.verify_sealed_run(
        out_dir,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
        expected_commitments_sha256=comm_sha,
        expected_claim_sha256=claim_sha,
        expected_job_keys=expected_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        claim_root=reg_dir,
    )
    monkeypatch.undo()
    assert rep["structural_integrity_verified"] is True
    assert rep["external_ledger_verified"] is True
    assert rep["claim_location_mode"] == "native"

    # R9-02 dual tokenizer pin check: substituting tokenizer_bundle_sha256 for single-file tokenizer_json_sha256 fails!
    tok_dir = tmp_path / "tok_tamper"
    info_tok = _populate_mock_r11_sealed_run(tok_dir, include_gate6=False, include_companion=False)
    tc_p = tok_dir / "frozen_text_controls.json"
    tc_doc = json.loads(tc_p.read_text(encoding="utf-8"))
    tc_doc["entries"][0]["tokenizer_surface_controls"]["tokenizer_provenance"]["tokenizer_sha256"] = _MOCK_ENC_TOK_BUNDLE
    tc_p.write_text(json.dumps(tc_doc), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError):
        mod.verify_sealed_run(tok_dir, **_verify_kw(info_tok))


# ---------------------------------------------------------------------------
# 6. External Astra M1 Cycle-2 Adversarial Regression Suite (P0-07, P0-08, P1-04, P1-05)
# ---------------------------------------------------------------------------


def test_astra11_m1_p0_07_sealed_runner_auth_record_enforcement_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-P0-07: Live --confirm-sealed-unseal MUST require an authenticated oci_round_auth_v1
    --auth-record validated against live repo artifacts, host, claim root, and temporal window BEFORE
    acquiring the one-shot claim."""
    prov = _mock_clean_provenance()
    claim_called = {"called": False}

    def _fail_if_claim(*a: Any, **kw: Any) -> Any:
        claim_called["called"] = True
        raise AssertionError("One-shot claim must NOT be acquired when --auth-record is missing or invalid!")

    monkeypatch.setattr(mod, "capture_r11_sealed_provenance", lambda *a, **kw: prov)
    monkeypatch.setattr(mod, "verify_clean_frozen_provenance", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(mod, "_acquire_one_shot_execution_claim", _fail_if_claim)

    # 1. Missing --auth-record fails closed BEFORE claim acquisition
    with pytest.raises(RuntimeError, match="--auth-record"):
        mod.run_r11_sealed_evaluation(
            tmp_path / "out_no_auth",
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            auth_record_json=None,
        )
    assert claim_called["called"] is False

    # 2. Valid live auth record passes validate_and_load_authorization_record cleanly!
    mock_repo_auth = _make_mock_sealed_auth_repo(tmp_path, prov=prov, name="mock_repo_auth")
    monkeypatch.setattr(mod, "REPO_ROOT", mock_repo_auth)
    good_auth = tmp_path / "good_live_auth.json"
    _write_mock_auth_record(good_auth, prov=prov, repo_root=mock_repo_auth, use_live_repo_hashes=True)
    loaded = mod.validate_and_load_authorization_record(
        good_auth,
        expected_git_head=prov["git_head"],
        expected_oci_tree_sha1=prov["oci_tree_sha1"],
        expected_frozen_estimator_commit=prov["frozen_estimator_commit"],
        repo_root=mock_repo_auth,
        expected_claim_root=mod._ONE_SHOT_CLAIM_REGISTRY_DIR,
        verify_live_artifact_hashes=True,
    )
    assert loaded["round"] == 11 and loaded["milestone"] == "M4_SEALED_EVAL"

    # 3. Every invalid mutation fails closed BEFORE claim acquisition!
    base_doc = json.loads(good_auth.read_text(encoding="utf-8"))

    def _bad(name: str, fn: Any) -> Path:
        d = json.loads(json.dumps(base_doc))
        fn(d)
        p = tmp_path / f"bad_sealed_auth_{name}.json"
        p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        return p

    mutations: list[Path] = [
        _bad("wrong_round", lambda d: d.__setitem__("round", 10)),
        _bad("wrong_milestone", lambda d: d.__setitem__("milestone", "M2_DEV")),
        _bad("zero_artifact_sha", lambda d: d["locked_artifact_sha256s"].__setitem__("sealed_runner", "0" * 64)),
        _bad("stale_artifact_sha", lambda d: d["locked_artifact_sha256s"].__setitem__("sealed_runner", "e" * 64)),
        _bad("dup_verdict_sha", lambda d: d["verdicts"]["astra_bridge"].__setitem__("report_sha256", d["verdicts"]["honesty"]["report_sha256"])),
        _bad("bool_open_p1", lambda d: d["verdicts"]["auditor"].__setitem__("open_p1", False)),
        _bad("wrong_host", lambda d: d["claim_custody_authority"].__setitem__("execution_host", "different-host.example")),
        _bad("bad_continuity", lambda d: d["claim_custody_authority"].__setitem__("continuity_mode", "unlisted_mode")),
        _bad("in_repo_durable_root", lambda d: d["claim_custody_authority"].__setitem__("durable_root", str(REPO_ROOT / ".r11_sealed_one_shot_claims"))),
        _bad("astra_cycles_3", lambda d: d["verdicts"]["astra_bridge"].__setitem__("cycles_used", 3)),
        _bad("astra_cycles_missing", lambda d: d["verdicts"]["astra_bridge"].pop("cycles_used", None)),
        _bad("astra_cycles_bool", lambda d: d["verdicts"]["astra_bridge"].__setitem__("cycles_used", True)),
        _bad("abs_report_path", lambda d: d["verdicts"]["honesty"].__setitem__("report_path", "/etc/hostname")),
        _bad("traversal_report_path", lambda d: d["verdicts"]["honesty"].__setitem__("report_path", "../outside.md")),
        _bad("future_auth_utc", lambda d: d.__setitem__("authorized_utc", "2098-01-01T00:00:00Z")),
        _bad("expired_utc", lambda d: d.__setitem__("expires_utc", "2020-01-02T00:00:00Z")),
    ]
    for bad_p in mutations:
        with pytest.raises(ValueError):
            mod.run_r11_sealed_evaluation(
                tmp_path / f"out_{bad_p.stem}",
                confirm_sealed_unseal=True,
                expected_git_head=_MOCK_HEAD,
                auth_record_json=bad_p,
            )
    assert claim_called["called"] is False

    # HG11-P3-P1-01(c): In-repo durable_root MUST fail closed even when expected_claim_root=None!
    in_repo_p = next(p for p in mutations if "in_repo_durable_root" in p.name)
    with pytest.raises(ValueError, match="strictly outside repo_root"):
        mod.validate_and_load_authorization_record(
            in_repo_p,
            expected_git_head=prov["git_head"],
            expected_oci_tree_sha1=prov["oci_tree_sha1"],
            expected_frozen_estimator_commit=prov["frozen_estimator_commit"],
            repo_root=REPO_ROOT,
            expected_claim_root=None,
            verify_live_artifact_hashes=False,
        )


def test_astra11_m1_p0_08_hostname_relocation_and_3file_split_brain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-P0-08:
    1. Same filesystem paths on a DIFFERENT hostname MUST classify as `relocated` (NOT `native`)
       and require `--expected-claim-sha256` for authoritative clearance;
    2. Split-brain conflicts on ANY of the 3 original external files (`claim.json`, `ledger_head.json`,
       `completed_jobs.jsonl`) MUST fail closed during relocated verification!"""
    orig_out = tmp_path / "vm_disk" / "r11_sealed_out"
    orig_claims = tmp_path / "vm_disk" / ".r11_sealed_one_shot_claims"
    info = _populate_mock_r11_sealed_run(orig_out, claim_reg=orig_claims)

    # 1. Identical paths on a DIFFERENT hostname -> MUST be 'relocated', NEVER 'native'!
    monkeypatch.setattr(mod.socket, "gethostname", lambda: "completely-different-workstation")
    rep_diff_host = mod.verify_sealed_run(
        orig_out, **_verify_kw(info, expected_claim_sha256=None)
    )
    assert rep_diff_host["claim_location_mode"] == "relocated"
    assert rep_diff_host["relocation_binding"]["relocated"] is True
    assert rep_diff_host["relocation_binding"]["verified_hostname"] == "completely-different-workstation"
    assert rep_diff_host["authoritative_sealed_verified"] is False
    assert "relocated_verification_requires_expected_claim_sha256" in rep_diff_host["authoritative_missing_requirements"]
    monkeypatch.undo()

    # 2. Relocate archive + claims, then plant split-brain conflicts in original ledger_head.json & completed_jobs.jsonl!
    pulled_out = tmp_path / "local_ws" / "r11_pulled"
    pulled_claims = tmp_path / "local_ws" / ".r11_sealed_one_shot_claims"
    shutil.copytree(orig_out, pulled_out)
    shutil.copytree(orig_claims, pulled_claims)
    shutil.rmtree(orig_out)
    shutil.rmtree(orig_claims)

    # Split-brain A: conflicting original ledger_head.json
    orig_claims.mkdir(parents=True, exist_ok=True)
    orig_head = orig_claims / f"{mod.SUITE_NAME}.ledger_head.json"
    bad_head = json.loads((pulled_claims / f"{mod.SUITE_NAME}.ledger_head.json").read_text(encoding="utf-8"))
    bad_head["completed_jobs_count"] = int(bad_head["completed_jobs_count"]) + 1
    orig_head.write_text(json.dumps(bad_head), encoding="utf-8")
    try:
        with pytest.raises(mod.SealedVerificationError, match="Split-brain"):
            mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=pulled_claims))
    finally:
        shutil.rmtree(orig_claims)

    # Split-brain B: conflicting original completed_jobs.jsonl
    orig_claims.mkdir(parents=True, exist_ok=True)
    orig_led = orig_claims / f"{mod.SUITE_NAME}.completed_jobs.jsonl"
    orig_led.write_bytes((pulled_claims / f"{mod.SUITE_NAME}.completed_jobs.jsonl").read_bytes() + b"\n")
    try:
        with pytest.raises(mod.SealedVerificationError, match="Split-brain"):
            mod.verify_sealed_run(pulled_out, **_verify_kw(info, claim_root=pulled_claims))
    finally:
        shutil.rmtree(orig_claims)


def test_astra11_m1_p1_04_strict_rfc8259_1e999_and_dup_keys_across_artifacts(tmp_path: Path) -> None:
    """ASTRA11-M1-P1-04: Reject 1e999 float overflow, NaN/Infinity, and duplicate keys across
    _strict_rfc8259_loads, NPZ extra/meta JSON, publication_bundle.json, and authorization_record.json."""
    for bad_txt in ('{"x": 1e999}', '{"x": -1e999}', '{"x": NaN}', '{"x": 1, "x": 2}'):
        with pytest.raises(ValueError):
            mod._strict_rfc8259_loads(bad_txt, label="test_payload")
        with pytest.raises(ValueError):
            dev_adj._strict_rfc8259_loads(bad_txt, label="test_payload")

    # NPZ extra_json containing 1e999 float overflow MUST be rejected by load_r11_prediction_npz!
    bad_npz = tmp_path / "overflow_pred.npz"
    np.savez(
        bad_npz,
        mu0=np.zeros(2, dtype=np.float64),
        mu1=np.zeros(2, dtype=np.float64),
        cate=np.zeros(2, dtype=np.float64),
        propensity_q=np.zeros(0, dtype=np.float64),
        has_propensity_q=np.array([0], dtype=np.int8),
        scalars=np.array([0.0, 0.1, -0.2, 0.2], dtype=np.float64),
        extra_json=np.array('{"overflow": 1e999}'),
        meta_json=np.array('{"variant": "v35_base"}'),
    )
    with pytest.raises(ValueError, match="Non-finite JSON float"):
        mod.load_r11_prediction_npz(bad_npz)

    # publication_bundle.json with duplicate key MUST be rejected by _validate_publication_bundle_doc!
    bad_bundle = tmp_path / "publication_bundle.json"
    bad_bundle.write_text('{"suite": "adv_r11_sealed", "suite": "adv_r11_sealed"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Duplicate JSON object key"):
        mod._validate_publication_bundle_doc(
            bad_bundle,
            expected_bundle={"suite": "adv_r11_sealed"},
            stage_label="test_stage",
        )


def test_astra11_m1_p1_05_pre_claim_companion_reconciliation_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-P1-05: On --resume-interrupted-run, pre-existing companion_attestations.json in
    output_dir MUST be reconciled BEFORE acquiring/resuming claim and BEFORE running ANY jobs!"""
    prov = _mock_clean_provenance()
    claim_called = {"called": False}

    def _fail_if_claim(*a: Any, **kw: Any) -> Any:
        claim_called["called"] = True
        raise AssertionError("Must fail closed reconciling companion_attestations.json BEFORE acquiring claim!")

    monkeypatch.setattr(mod, "capture_r11_sealed_provenance", lambda *a, **kw: prov)
    monkeypatch.setattr(mod, "verify_clean_frozen_provenance", lambda *a, **kw: (True, "ok"))
    monkeypatch.setattr(mod, "_acquire_one_shot_execution_claim", _fail_if_claim)

    mock_repo_res = _make_mock_sealed_auth_repo(tmp_path, prov=prov, name="mock_repo_res")
    monkeypatch.setattr(mod, "REPO_ROOT", mock_repo_res)
    auth_p = tmp_path / "auth_resume.json"
    _write_mock_auth_record(auth_p, prov=prov, repo_root=mock_repo_res, use_live_repo_hashes=True)

    out_dir = tmp_path / "resumed_out"
    out_dir.mkdir()
    orig_ca_doc = {
        "schema_version": dev_adj.COMPANION_ATTESTATIONS_SCHEMA_VERSION,
        "git_head": prov["git_head"],
        "commit_sha": prov["git_head"],
        "oci_tree_sha1": prov["oci_tree_sha1"],
        "estimator_config_sha256": _MOCK_R11_CFG,
        "variant": "round11_unified",
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
        "attested_utc": "2026-12-30T12:00:00Z",
    }
    orig_bytes = (json.dumps(orig_ca_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    existing_ca = out_dir / mod.COMPANION_ATTESTATIONS_FILENAME
    existing_ca.write_bytes(orig_bytes)

    # Case 1: Resuming WITHOUT --companion-attestations-json when archive already has one -> fails BEFORE claim!
    with pytest.raises(RuntimeError, match="requires matching --companion-attestations-json"):
        mod.run_r11_sealed_evaluation(
            out_dir,
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            auth_record_json=auth_p,
            resume_interrupted_run=True,
            run_gate6_probes=True,
            companion_attestations_json=None,
        )
    assert claim_called["called"] is False

    # Case 2: Resuming WITH conflicting --companion-attestations-json -> fails BEFORE claim & NEVER overwrites!
    diff_ca_doc = dict(orig_ca_doc, legacy_regression_passed=False)
    diff_ca_p = tmp_path / "conflicting_ca.json"
    diff_ca_p.write_text(json.dumps(diff_ca_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="conflicting companion_attestations.json"):
        mod.run_r11_sealed_evaluation(
            out_dir,
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            auth_record_json=auth_p,
            resume_interrupted_run=True,
            run_gate6_probes=True,
            companion_attestations_json=diff_ca_p,
        )
    assert claim_called["called"] is False
    assert existing_ca.read_bytes() == orig_bytes


def test_hg11_p3_p0_01_noncanonical_claim_root_and_offline_auth_bindings(tmp_path: Path) -> None:
    """HG11-P3-P0-01:
    1. A synthetic archive on the CURRENT host using a custom/non-canonical `claim_root`
       (`!= _ONE_SHOT_CLAIM_REGISTRY_DIR`) with `expected_claim_sha256=None` MUST classify as
       `'relocated'` (NEVER `'native'`) and fail authoritative verification with
       `'relocated_verification_requires_expected_claim_sha256'`!
    2. Offline `verify_sealed_run()` MUST reject an `authorization_record.json` whose
       `claim_custody_authority.durable_root` disagrees with `claim.claim_registry_path` OR whose
       `locked_artifact_sha256s.dgp_generator` disagrees with `expected_generator_sha256`, even
       when re-hashed consistently into `run_meta.json` and `one_shot_execution_claim.json`!"""
    # 1) Non-canonical claim_root on current hostname with expected_claim_sha256=None -> relocated, NOT native!
    orig_out = tmp_path / "custom_host" / "r11_sealed_out"
    custom_claims = tmp_path / "custom_host" / ".r11_sealed_one_shot_claims"
    info = _populate_mock_r11_sealed_run(orig_out, claim_reg=custom_claims)
    assert custom_claims.resolve() != mod._ONE_SHOT_CLAIM_REGISTRY_DIR.resolve()
    rep_spoof = mod.verify_sealed_run(
        orig_out, **_verify_kw(info, expected_claim_sha256=None)
    )
    assert rep_spoof["claim_location_mode"] == "relocated"
    assert rep_spoof["relocation_binding"] is not None
    assert rep_spoof["authoritative_sealed_verified"] is False
    assert "relocated_verification_requires_expected_claim_sha256" in rep_spoof["authoritative_missing_requirements"]

    # Helper: mutate authorization_record.json AND re-sign run_meta + claim + external claim so ONLY
    # the semantic custody/generator binding check inside offline verify_sealed_run() can catch it!
    def _resign_with_tampered_auth(case_name: str, mut_fn: Any) -> tuple[Path, dict[str, Any]]:
        out_c = tmp_path / f"tamper_{case_name}" / "r11_sealed_out"
        clm_c = tmp_path / f"tamper_{case_name}" / ".r11_sealed_one_shot_claims"
        inf_c = _populate_mock_r11_sealed_run(out_c, claim_reg=clm_c)
        auth_p = out_c / mod.AUTHORIZATION_RECORD_FILENAME
        adoc = json.loads(auth_p.read_text(encoding="utf-8"))
        mut_fn(adoc)
        new_auth_sha = mod._durable_write_raw_bytes(
            auth_p, (json.dumps(adoc, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        meta_p = out_c / "run_meta.json"
        mdoc = json.loads(meta_p.read_text(encoding="utf-8"))
        mdoc["authorization_record_sha256"] = new_auth_sha
        mod._atomic_write_json(meta_p, mdoc)
        new_meta_sha = mod._sha256_file(meta_p)
        for cp in (out_c / mod.ONE_SHOT_CLAIM_FILENAME, clm_c / f"{mod.SUITE_NAME}.claim.json"):
            cdoc = json.loads(cp.read_text(encoding="utf-8"))
            cdoc["authorization_record_sha256"] = new_auth_sha
            cdoc["run_meta_sha256"] = new_meta_sha
            mod._atomic_write_json(cp, cdoc)
        inf_c["auth_sha"] = new_auth_sha
        inf_c["claim_sha"] = mod._sha256_file(out_c / mod.ONE_SHOT_CLAIM_FILENAME)
        return out_c, inf_c

    # 2a) Mismatched durable_root in authorization_record.json -> offline verify_sealed_run MUST fail!
    out_dr, inf_dr = _resign_with_tampered_auth(
        "bad_durable_root",
        lambda d: d["claim_custody_authority"].__setitem__(
            "durable_root", "/completely/different/host/.r11_sealed_one_shot_claims"
        ),
    )
    with pytest.raises(mod.SealedVerificationError, match="durable_root"):
        mod.verify_sealed_run(out_dr, **_verify_kw(inf_dr))

    # 2b) Mismatched locked_artifact_sha256s.dgp_generator in authorization_record.json -> offline verify MUST fail!
    out_gen, inf_gen = _resign_with_tampered_auth(
        "bad_dgp_generator",
        lambda d: d["locked_artifact_sha256s"].__setitem__("dgp_generator", "9" * 64),
    )
    with pytest.raises(mod.SealedVerificationError, match="dgp_generator"):
        mod.verify_sealed_run(out_gen, **_verify_kw(inf_gen))


# ---------------------------------------------------------------------------
# 7. External Astra M1 Cycle-3 Targeted Regression Suite (P0-04, P0-07, C2-P1-07)
# ---------------------------------------------------------------------------


def test_astra11_c3_p0_04_variant_loader_rejects_duplicate_and_bad_keys(tmp_path: Path) -> None:
    """ASTRA11-M1-P0-04 (Cycle 3 + Cycle 4): _load_variant_jobs MUST reject colliding job_keys
    across files, filename/job_key mismatches, non-strict-int draw_idx, AND distinct filename-matching
    declared keys that encode identical canonical (law_id, draw_idx, control_kind) components!"""
    vdir = tmp_path / "jobs" / "round11_unified"
    vdir.mkdir(parents=True)
    (vdir / "law1__d0__factual.json").write_text(
        json.dumps({"job_key": "law1__d0__factual", "law_id": "law1", "draw_idx": 0, "control_kind": "factual"}),
        encoding="utf-8",
    )
    (vdir / "law1__d0__factual_dup.json").write_text(
        json.dumps({"job_key": "law1__d0__factual", "law_id": "law1", "draw_idx": 0, "control_kind": "factual"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate job_key"):
        mod._load_variant_jobs(vdir)

    vdir2 = tmp_path / "jobs2" / "round11_unified"
    vdir2.mkdir(parents=True)
    (vdir2 / "law1__d0__factual.json").write_text(
        json.dumps({"job_key": "law1__d0__factual", "law_id": "law1", "draw_idx": "0", "control_kind": "factual"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-strict-int"):
        mod._load_variant_jobs(vdir2)

    # Cycle 4: Two distinct filename-matching declared keys encoding identical (law_id, draw_idx, control_kind)!
    vdir3 = tmp_path / "jobs3" / "round11_unified"
    vdir3.mkdir(parents=True)
    (vdir3 / "law1__d0__factual.json").write_text(
        json.dumps({"job_key": "law1__d0__factual", "law_id": "law1", "draw_idx": 0, "control_kind": "factual"}),
        encoding="utf-8",
    )
    (vdir3 / "alias_law1_d0.json").write_text(
        json.dumps({"job_key": "alias_law1_d0", "law_id": "law1", "draw_idx": 0, "control_kind": "factual"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees with canonical tuple key|Duplicate canonical job tuple"):
        mod._load_variant_jobs(vdir3)


def test_astra11_c3_p0_07_approval_reports_chronology_and_5artifact_offline_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-P0-07 (Cycle 3):
    1. Unrelated repo docs with matching SHA-256s MUST be rejected by validate_and_load_authorization_record!
    2. Initial claim acquisition binds authorization_record_sha256 AND --resume-interrupted-run rejects swapping it!
    3. Offline verify_sealed_run() MUST reject archives with jobs completed/emitted BEFORE authorized_utc!
    4. Offline verify_sealed_run() MUST reject archives where ANY of the 4 non-generator locked_artifact_sha256s
       disagrees with immutable git <exp_head> blobs (even when run_meta & claim hashes are rebuilt)!"""
    # 1) Unrelated repo docs with matching SHA-256s rejected!
    prov = _mock_clean_provenance()
    mr = _make_mock_sealed_auth_repo(tmp_path, prov=prov, name="mock_repo_c3_p0_07")
    unrel_auth = tmp_path / "unrel_auth.json"
    _write_mock_auth_record(unrel_auth, prov=prov, repo_root=mr, use_live_repo_hashes=True)
    udoc = json.loads(unrel_auth.read_text(encoding="utf-8"))
    for role, rel in (("honesty", "README.md"), ("auditor", "NOTES.md"), ("astra_bridge", "OTHER.md")):
        udoc["verdicts"][role]["report_path"] = rel
        udoc["verdicts"][role]["report_sha256"] = hashlib.sha256((mr / rel).read_bytes()).hexdigest()
    unrel_auth.write_text(json.dumps(udoc, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="canonical round 11"):
        mod.validate_and_load_authorization_record(
            unrel_auth,
            expected_git_head=prov["git_head"],
            expected_oci_tree_sha1=prov["oci_tree_sha1"],
            expected_frozen_estimator_commit=prov["frozen_estimator_commit"],
            repo_root=mr,
            verify_live_artifact_hashes=True,
        )

    # 2) Initial claim binds authorization_record_sha256 & blocks swapping on resume!
    res_out = tmp_path / "claim_bind_out"
    res_reg = tmp_path / "claim_bind_holder" / ".r11_sealed_one_shot_claims"
    auth_sha_a = "a" * 64
    auth_sha_b = "b" * 64
    h1 = mod._acquire_one_shot_execution_claim(
        res_out,
        provenance=prov,
        resume_interrupted_run=False,
        authorization_record_sha256=auth_sha_a,
        _claim_root_override=res_reg,
    )
    claim_disk = json.loads((res_reg / f"{mod.SUITE_NAME}.claim.json").read_text(encoding="utf-8"))
    assert claim_disk["authorization_record_sha256"] == auth_sha_a
    mod._mark_one_shot_claim_interrupted(h1, reason="preemption")
    h1.release()
    with pytest.raises(RuntimeError, match="authorization_record_sha256 mismatch"):
        mod._acquire_one_shot_execution_claim(
            res_out,
            provenance=prov,
            resume_interrupted_run=True,
            authorization_record_sha256=auth_sha_b,
            _claim_root_override=res_reg,
        )

    # Helper to build a live-HEAD archive with all 5 real git-authenticated locked artifact SHAs
    live_head = dev_adj._git_head_sha()
    live_oci = dev_adj._git_oci_tree_sha1(live_head)
    live_locked = mod._git_locked_artifact_sha256s_for_commit(live_head, repo_root=REPO_ROOT)

    def _build_live_head_archive(subname: str) -> tuple[Path, Path, dict[str, Any]]:
        out_c = tmp_path / subname / "r11_out"
        clm_c = tmp_path / subname / ".r11_sealed_one_shot_claims"
        prov_l = _mock_clean_provenance()
        prov_l["git_head"] = live_head
        prov_l["oci_tree_sha1"] = live_oci
        prov_l["frozen_estimator_commit"] = live_head
        prov_l["worktree_content_sha256"] = mod.compute_worktree_content_sha256(live_head, "clean", "none")
        prov_l["adv_r11_sealed_generator_sha256"] = live_locked["dgp_generator"]
        prov_l["locked_artifact_sha256s"] = dict(live_locked)
        monkeypatch.setattr(
            sys.modules[__name__], "_mock_clean_provenance", lambda: json.loads(json.dumps(prov_l))
        )
        inf_c = _populate_mock_r11_sealed_run(out_c, claim_reg=clm_c)
        monkeypatch.undo()
        return out_c, clm_c, inf_c

    # 3) Jobs/claim completed BEFORE authorized_utc (even when run_start_utc >= authorized_utc!) MUST fail!
    out_chr, clm_chr, inf_chr = _build_live_head_archive("chronology_attack")
    auth_p = out_chr / mod.AUTHORIZATION_RECORD_FILENAME
    adoc = json.loads(auth_p.read_text(encoding="utf-8"))
    adoc["authorized_utc"] = "2035-01-01T00:00:00Z"
    new_auth_sha = mod._durable_write_raw_bytes(
        auth_p, (json.dumps(adoc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    meta_p = out_chr / "run_meta.json"
    mdoc = json.loads(meta_p.read_text(encoding="utf-8"))
    mdoc["authorization_record_sha256"] = new_auth_sha
    mdoc["run_start_utc"] = "2035-01-01T00:05:00Z"
    mdoc["run_end_utc"] = "2035-01-01T00:05:03Z"
    mod._atomic_write_json(meta_p, mdoc)
    new_meta_sha = mod._sha256_file(meta_p)
    for cp in (out_chr / mod.ONE_SHOT_CLAIM_FILENAME, clm_chr / f"{mod.SUITE_NAME}.claim.json"):
        cdoc = json.loads(cp.read_text(encoding="utf-8"))
        cdoc["authorization_record_sha256"] = new_auth_sha
        cdoc["run_meta_sha256"] = new_meta_sha
        mod._atomic_write_json(cp, cdoc)
    inf_chr["auth_sha"] = new_auth_sha
    inf_chr["claim_sha"] = mod._sha256_file(out_chr / mod.ONE_SHOT_CLAIM_FILENAME)
    with pytest.raises(mod.SealedVerificationError, match="not yet valid|outside authorization window|precedes"):
        mod.verify_sealed_run(
            out_chr,
            **_verify_kw(
                inf_chr,
                expected_git_head=live_head,
                expected_generator_sha256=live_locked["dgp_generator"],
                expected_frozen_estimator_commit=live_head,
            ),
        )
    # 3b) Even if claimed_utc is ALSO forged inside [authorized_utc, expires_utc], pre-auth commitment/ledger timestamps MUST fail!
    for cp in (out_chr / mod.ONE_SHOT_CLAIM_FILENAME, clm_chr / f"{mod.SUITE_NAME}.claim.json"):
        cdoc = json.loads(cp.read_text(encoding="utf-8"))
        cdoc["claimed_utc"] = "2035-01-01T00:05:00Z"
        cdoc["scoring_locked_utc"] = "2035-01-01T00:05:02Z"
        cdoc["completed_utc"] = "2035-01-01T00:05:03Z"
        mod._atomic_write_json(cp, cdoc)
    inf_chr["claim_sha"] = mod._sha256_file(out_chr / mod.ONE_SHOT_CLAIM_FILENAME)
    with pytest.raises(mod.SealedVerificationError, match="not yet valid|outside authorization window|precedes"):
        mod.verify_sealed_run(
            out_chr,
            **_verify_kw(
                inf_chr,
                expected_git_head=live_head,
                expected_generator_sha256=live_locked["dgp_generator"],
                expected_frozen_estimator_commit=live_head,
            ),
        )

    # 4) Inconsistent non-generator locked_artifact_sha256s (protocol/anti_cheating/dev_runner/sealed_runner) MUST fail!
    out_art, clm_art, inf_art = _build_live_head_archive("non_gen_artifact_attack")
    auth_p2 = out_art / mod.AUTHORIZATION_RECORD_FILENAME
    adoc2 = json.loads(auth_p2.read_text(encoding="utf-8"))
    for k_ng in ("protocol", "anti_cheating", "dev_runner", "sealed_runner"):
        adoc2["locked_artifact_sha256s"][k_ng] = "7" * 64
    new_auth_sha2 = mod._durable_write_raw_bytes(
        auth_p2, (json.dumps(adoc2, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    meta_p2 = out_art / "run_meta.json"
    mdoc2 = json.loads(meta_p2.read_text(encoding="utf-8"))
    mdoc2["authorization_record_sha256"] = new_auth_sha2
    mod._atomic_write_json(meta_p2, mdoc2)
    new_meta_sha2 = mod._sha256_file(meta_p2)
    for cp in (out_art / mod.ONE_SHOT_CLAIM_FILENAME, clm_art / f"{mod.SUITE_NAME}.claim.json"):
        cdoc2 = json.loads(cp.read_text(encoding="utf-8"))
        cdoc2["authorization_record_sha256"] = new_auth_sha2
        cdoc2["run_meta_sha256"] = new_meta_sha2
        mod._atomic_write_json(cp, cdoc2)
    inf_art["auth_sha"] = new_auth_sha2
    inf_art["claim_sha"] = mod._sha256_file(out_art / mod.ONE_SHOT_CLAIM_FILENAME)
    with pytest.raises(mod.SealedVerificationError, match="locked_artifact_sha256s"):
        mod.verify_sealed_run(
            out_art,
            **_verify_kw(
                inf_art,
                expected_git_head=live_head,
                expected_generator_sha256=live_locked["dgp_generator"],
                expected_frozen_estimator_commit=live_head,
            ),
        )


def test_astra11_c3_p1_07_byte_exact_scorecard_reconstruction_rejects_5e10_perturbation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-C2-P1-07 (Cycle 3): A 5e-10 perturbation in scorecard_r11_strict.json (or 1-byte
    edit in scorecard_r11_strict.md / per_law_r11_strict.csv) MUST fail offline verify_sealed_run()!"""
    mini_study = FactualStudy(
        study_id="r11_c3_exact_sc_0",
        outcome_type="binary",
        modality="tabular_only",
        X_manual_ctx=np.linspace(-1.0, 1.0, 8, dtype=np.float64).reshape(8, 1),
        X_manual_q=np.linspace(-0.8, 0.8, 4, dtype=np.float64).reshape(4, 1),
        manual_feature_names=("x0",),
        A_ctx=np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64),
        Y_ctx=np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64),
        n_q=4,
    )

    @dataclass(frozen=True)
    class _MiniTruthExact:
        ate_pop: float = 0.10
        ate_query: float = 0.10
        mu0_q: np.ndarray = None  # type: ignore[assignment]
        mu1_q: np.ndarray = None  # type: ignore[assignment]
        cate_q: np.ndarray = None  # type: ignore[assignment]
        propensity_q: np.ndarray = None  # type: ignore[assignment]
        outcome_scale: float = 0.50
        eif_se_n: float = 0.05
        eif_se_available: bool = True
        structurally_identified: bool = True
        identification_status: str = "point_identified"
        ate_feasible: bool = True
        ate_infeasibility_kind: str | None = None
        cate_feasible: bool = True
        cate_is_null_or_underpowered: bool = False
        has_unseen_capture_shift: bool = False
        unseen_capture_mask_q: np.ndarray | None = None
        unsupported_query_mask_q: np.ndarray | None = None
        horizon: float | None = None
        sharp_stratified_ate_bound: tuple[float, float] | None = None
        unstratified_manski_ate_bound: tuple[float, float] | None = (-0.4, 0.6)
        sigma0_sq_q: np.ndarray | None = None
        sigma1_sq_q: np.ndarray | None = None
        metadata: dict[str, Any] = None  # type: ignore[assignment]

    mini_truth = _MiniTruthExact(
        mu0_q=np.array([0.30, 0.35, 0.40, 0.45], dtype=np.float64),
        mu1_q=np.array([0.40, 0.45, 0.50, 0.55], dtype=np.float64),
        cate_q=np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float64),
        propensity_q=np.full(4, 0.5, dtype=np.float64),
        metadata={"cate_structure": "none"},
    )

    @dataclass(frozen=True)
    class _MiniLawExact:
        law_id: str = "mock_c3_exact_law"
        family_id: str = "f1_skewed_bin"
        stress_family: str = "F1"
        evaluation_group: str = "calibration_hte"
        outcome_type: str = "binary"
        modality: str = "tabular_only"
        draws: tuple[int, ...] = (0,)
        structurally_identified: bool = True
        identification_status: str = "point_identified"
        ate_feasible: bool = True
        ate_infeasibility_kind: str | None = None
        cate_feasible: bool = True
        cate_is_null_or_underpowered: bool = False
        has_unseen_capture_shift: bool = False
        has_numeric_ablations: bool = False
        numeric_unit_regime: str | None = None
        cate_structure: str = "none"
        manifest_sha256: str = _MOCK_MANIFEST

        def sample_draw(self, draw_idx: int) -> tuple[FactualStudy, _MiniTruthExact]:
            return mini_study, mini_truth

    mini_law = _MiniLawExact()
    fake_mod = types.ModuleType("benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps")
    fake_mod.get_adversarial_healthcare_r11_sealed_laws = lambda: (mini_law,)  # type: ignore[attr-defined]
    fake_mod.apply_r11_numeric_control = lambda study, **kw: study  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps", fake_mod)
    monkeypatch.setattr(mod, "EXPECTED_N_LAWS", 1)
    monkeypatch.setattr(mod, "EXPECTED_N_DRAWS", 1)
    monkeypatch.setattr(mod, "EXPECTED_TOTAL_JOBS", 3)

    live_head = dev_adj._git_head_sha()
    live_oci = dev_adj._git_oci_tree_sha1(live_head)
    live_locked = mod._git_locked_artifact_sha256s_for_commit(live_head, repo_root=REPO_ROOT)
    monkeypatch.setattr(dev_adj, "FROZEN_CANDIDATE_FREEZE_COMMIT", live_head)
    prov = _mock_clean_provenance()
    prov["git_head"] = live_head
    prov["oci_tree_sha1"] = live_oci
    prov["frozen_estimator_commit"] = live_head
    prov["worktree_content_sha256"] = mod.compute_worktree_content_sha256(live_head, "clean", "none")
    prov["adv_r11_sealed_generator_sha256"] = live_locked["dgp_generator"]
    prov["locked_artifact_sha256s"] = dict(live_locked)

    orig_out = tmp_path / "exact_vm" / "sealed_out"
    orig_claims = tmp_path / "exact_vm" / ".r11_sealed_one_shot_claims"
    handle = mod._acquire_one_shot_execution_claim(
        orig_out, provenance=prov, resume_interrupted_run=False, _claim_root_override=orig_claims
    )
    pred_dir, jobs_root, commits_dir = orig_out / "predictions", orig_out / "jobs", orig_out / "commitments"
    sdig = mini_study.input_digest()
    commitments: list[dict[str, Any]] = []
    recs_by_var: dict[str, dict[str, dict[str, Any]]] = {v: {} for v in mod.EXPECTED_VARIANTS}
    for variant in mod.EXPECTED_VARIANTS:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        pred = (
            _mock_pred("S3", n_ctx=8, n_q=4, ate_shift=0.0 if variant == "round11_unified" else 0.03)
            if is_strict
            else CausalPrediction(
                mu0=np.full(4, 0.30, dtype=np.float64),
                mu1=np.full(4, 0.40, dtype=np.float64),
                cate=np.full(4, 0.10, dtype=np.float64),
                propensity_q=np.full(4, 0.5, dtype=np.float64),
                ate=0.10, ate_se=0.06, ate_ci_low=-0.02, ate_ci_high=0.22,
                extra={"abstained": False},
            )
        )
        art = mod.save_r11_prediction_npz(
            pred, pred_dir, suite=mod.SUITE_NAME, variant=variant, law_id=mini_law.law_id,
            draw_idx=0, control_kind="factual", study_id=mini_study.study_id, seed=0,
            study_input_digest=sdig, require_v3_strict=is_strict,
        )
        comm = mod.make_emission_commitment(
            art, suite=mod.SUITE_NAME, provenance=prov, claim_id=handle.claim_id,
            claim_nonce=handle.run_nonce, runtime_sec=1.0,
        )
        commitments.append(comm)
        rec = dev_adj._json_safe(
            dev_adj._evaluate_single_prediction(
                law=mini_law, draw_idx=0, control_kind="factual", study=mini_study,
                truth=mini_truth, pred=pred, variant=variant, runtime_sec=1.0,
                commit_sha=live_head, study_digest=sdig,
            )
        )
        rec.update({
            "suite": mod.SUITE_NAME, "seed": mod.EXPECTED_SEED, "study_id": mini_study.study_id,
            "error": None, "traceback": None, "has_ctx_notes": False, "runtime_sec": 1.0,
            "prediction_artifact": art, "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": handle.claim_id, "claim_nonce": handle.run_nonce,
        })
        _stamp_mock_job_prov(
            rec, prov=prov, variant=variant, law_id=mini_law.law_id, draw_idx=0,
            control_kind="factual", study_digest=sdig,
        )
        jk = f"{mini_law.law_id}__d0__factual"
        recs_by_var[variant][jk] = rec
        jp, cp = jobs_root / variant / f"{jk}.json", commits_dir / f"{variant}__{jk}.json"
        mod._durable_atomic_write_json(jp, rec)
        mod._durable_atomic_write_json(cp, comm, sanitize=False)
        mod._record_completed_job_in_ledger(handle, job_path=jp, commit_path=cp, predictions_dir=pred_dir, comm=comm)

    comm_path = orig_out / "emission_commitments.jsonl"
    comm_path.write_text(
        "\n".join(
            json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        ) + "\n",
        encoding="utf-8",
    )
    comm_sha = mod._sha256_file(comm_path)
    tc_path = orig_out / "frozen_text_controls.json"
    mod._atomic_write_json(
        tc_path,
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION, "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": 0, "summary": mod.summarize_frozen_text_controls([]), "entries": [],
        },
    )
    tc_sha = mod._sha256_file(tc_path)
    g6_sha, ca_sha, g6_norm = _write_companion_and_gate6(orig_out, prov=prov, include_companion=True)
    ca_loaded = dev_adj.validate_and_load_companion_attestations(orig_out / mod.COMPANION_ATTESTATIONS_FILENAME)
    auth_sha = _write_mock_auth_record(orig_out / mod.AUTHORIZATION_RECORD_FILENAME, prov=prov, durable_root=orig_claims)
    now_iso = mod._utc_now_iso()
    meta_path = orig_out / "run_meta.json"
    mod._atomic_write_json(
        meta_path,
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION, "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE", "seed": mod.EXPECTED_SEED,
            "n_laws": 1, "n_draws": 1, "n_jobs_expected": 3, "n_jobs_committed": 3,
            "n_errors": 0, "n_resumed": 0, "workers": 1, "run_start_utc": now_iso,
            "run_end_utc": now_iso, "calendar_wall_time_sec": 3.0, "sum_job_wall_time_sec": 3.0,
            "emission_commitments_sha256": comm_sha, "gate6_probes_sha256": g6_sha,
            "companion_attestations_sha256": ca_sha, "authorization_record_sha256": auth_sha,
            "code_provenance": prov,
        },
    )
    meta_sha = mod._sha256_file(meta_path)
    sc = dev_adj.score_records(
        recs_by_var["round11_unified"], recs_by_var["v35_base"],
        r10_base_all=recs_by_var["round10_unified"], laws=(mini_law,), threshold_profile="r11_strict",
        gate6_report=g6_norm, suite_label=mod.SUITE_NAME, manifest_sha256=_MOCK_MANIFEST,
        cand_dir_str=str(jobs_root / "round11_unified"), base_dir_str=str(jobs_root / "v35_base"),
        r10_base_dir_str=str(jobs_root / "round10_unified"), execution_n_errors=0,
        n_committed_override=1, expected_candidate_commit_sha=live_head, expected_v35_commit_sha=live_head,
        expected_r10_commit_sha=live_head, expected_frozen_candidate_commit_sha=live_head,
        expected_baseline_oci_tree_sha1=live_oci, companion_attestations=ca_loaded,
    )
    mod._write_r11_scorecard_files(orig_out, sc)
    sc_p = orig_out / "scorecard_r11_strict.json"
    md_p = orig_out / "scorecard_r11_strict.md"
    csv_p = orig_out / "per_law_r11_strict.csv"
    orig_sc_bytes = sc_p.read_bytes()
    orig_md_bytes = md_p.read_bytes()
    orig_csv_bytes = csv_p.read_bytes()
    orig_sc_sha = mod._sha256_file(sc_p)

    mod._lock_one_shot_claim_for_scoring(
        handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha, gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha, authorization_record_sha256=auth_sha,
    )
    claim_sha = mod._complete_one_shot_execution_claim(
        handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
        text_controls_sha256=tc_sha, gate6_probes_sha256=g6_sha,
        companion_attestations_sha256=ca_sha, authorization_record_sha256=auth_sha,
        scorecard_sha256=orig_sc_sha,
    )
    handle.release()

    def _run_verify(out_dir: Path, clm_dir: Path, exp_claim_sha: str) -> dict[str, Any]:
        return mod.verify_sealed_run(
            out_dir,
            expected_git_head=live_head,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=live_locked["dgp_generator"],
            expected_frozen_estimator_commit=live_head,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=exp_claim_sha,
            expected_gate6_sha256=g6_sha,
            expected_companion_attestations_sha256=ca_sha,
            expected_auth_record_sha256=auth_sha,
            require_text_controls=True,
            recompute_scorecard=True,
            claim_root=clm_dir,
        )

    # 1) Unmodified exact scorecard passes byte-exact offline reconstruction with authoritative_sealed_verified == True!
    rep_ok = _run_verify(orig_out, orig_claims, claim_sha)
    assert rep_ok["scorecard_recomputed"] is True
    assert rep_ok["full_scorecard_verified"] is True
    assert rep_ok["authoritative_sealed_verified"] is True

    # 2) 1-byte tamper AND complete deletion of scorecard_r11_strict.md MUST fail closed with full_scorecard_verified=False!
    md_p.write_bytes(orig_md_bytes + b" ")
    try:
        with pytest.raises(mod.SealedVerificationError, match="Byte-exact.*md|scorecard_r11_strict.md") as exc_md_t:
            _run_verify(orig_out, orig_claims, claim_sha)
        assert exc_md_t.value.accounting["full_scorecard_verified"] is False
        assert exc_md_t.value.accounting["authoritative_sealed_verified"] is False
        md_p.unlink()
        with pytest.raises(mod.SealedVerificationError, match="Missing required scorecard_r11_strict.md") as exc_md_m:
            _run_verify(orig_out, orig_claims, claim_sha)
        assert exc_md_m.value.accounting["full_scorecard_verified"] is False
        assert exc_md_m.value.accounting["authoritative_sealed_verified"] is False
    finally:
        md_p.write_bytes(orig_md_bytes)

    # 3) 1-byte tamper AND complete deletion of per_law_r11_strict.csv MUST fail closed with full_scorecard_verified=False!
    csv_p.write_bytes(orig_csv_bytes + b" ")
    try:
        with pytest.raises(mod.SealedVerificationError, match="Byte-exact.*csv|per_law_r11_strict.csv") as exc_csv_t:
            _run_verify(orig_out, orig_claims, claim_sha)
        assert exc_csv_t.value.accounting["full_scorecard_verified"] is False
        assert exc_csv_t.value.accounting["authoritative_sealed_verified"] is False
        csv_p.unlink()
        with pytest.raises(mod.SealedVerificationError, match="Missing required per_law_r11_strict.csv") as exc_csv_m:
            _run_verify(orig_out, orig_claims, claim_sha)
        assert exc_csv_m.value.accounting["full_scorecard_verified"] is False
        assert exc_csv_m.value.accounting["authoritative_sealed_verified"] is False
    finally:
        csv_p.write_bytes(orig_csv_bytes)

    # 3b) Relocated copy with missing .md or .csv MUST ALSO fail closed with full_scorecard_verified=False!
    reloc_miss_out = tmp_path / "reloc_miss_art" / "sealed_out"
    reloc_miss_claims = tmp_path / "reloc_miss_art" / ".r11_sealed_one_shot_claims"
    shutil.copytree(orig_out, reloc_miss_out)
    shutil.copytree(orig_claims, reloc_miss_claims)
    for miss_name in ("scorecard_r11_strict.md", "per_law_r11_strict.csv"):
        mp = reloc_miss_out / miss_name
        mb = mp.read_bytes()
        mp.unlink()
        try:
            with pytest.raises(mod.SealedVerificationError, match=f"Missing required {miss_name}") as exc_rm:
                _run_verify(reloc_miss_out, reloc_miss_claims, claim_sha)
            assert exc_rm.value.accounting["full_scorecard_verified"] is False
            assert exc_rm.value.accounting["authoritative_sealed_verified"] is False
        finally:
            mp.write_bytes(mb)

    # 4) 5e-10 perturbation in scorecard_r11_strict.json (with re-hashed scorecard_sha256 in claim!)
    # MUST fail closed BOTH natively AND when relocated with explicit full_scorecard_verified=False!
    sc_tampered = json.loads(orig_sc_bytes.decode("utf-8"))
    sc_tampered["gates"]["gate1"]["ate_mae_ident"]["cand_common"] = float(
        sc_tampered["gates"]["gate1"]["ate_mae_ident"]["cand_common"]
    ) + 5e-10
    mod._atomic_write_json(sc_p, sc_tampered)
    sc_sha_tampered = mod._sha256_file(sc_p)
    for cp in (orig_out / mod.ONE_SHOT_CLAIM_FILENAME, orig_claims / f"{mod.SUITE_NAME}.claim.json"):
        cd = json.loads(cp.read_text(encoding="utf-8"))
        cd["scorecard_sha256"] = sc_sha_tampered
        mod._atomic_write_json(cp, cd)
    tampered_claim_sha = mod._sha256_file(orig_out / mod.ONE_SHOT_CLAIM_FILENAME)

    with pytest.raises(mod.SealedVerificationError, match="exact mismatch|Byte-exact") as exc_nat5:
        _run_verify(orig_out, orig_claims, tampered_claim_sha)
    assert exc_nat5.value.accounting["full_scorecard_verified"] is False
    assert exc_nat5.value.accounting["authoritative_sealed_verified"] is False

    # Relocated copy with the same 5e-10 perturbation MUST ALSO fail closed with full_scorecard_verified=False!
    reloc_out = tmp_path / "reloc_exact" / "sealed_out"
    reloc_claims = tmp_path / "reloc_exact" / ".r11_sealed_one_shot_claims"
    shutil.copytree(orig_out, reloc_out)
    shutil.copytree(orig_claims, reloc_claims)
    shutil.rmtree(orig_out)
    shutil.rmtree(orig_claims)
    with pytest.raises(mod.SealedVerificationError, match="exact mismatch|Byte-exact") as exc_rel5:
        _run_verify(reloc_out, reloc_claims, tampered_claim_sha)
    assert exc_rel5.value.accounting["full_scorecard_verified"] is False
    assert exc_rel5.value.accounting["authoritative_sealed_verified"] is False


def test_hg11_p6_p0_01_markdown_emphasis_verdict_and_block_parity(tmp_path: Path) -> None:
    """HG11-P6-P0-01 + #1614: Inline Markdown bold/italic/backtick emphasis and bullet/blockquote
    prefixes MUST NOT bypass BLOCK/VETO detection or false-reject valid bold PASS verdicts across
    ALL 3 oci_round_auth_v1 validators (check_round_hygiene.py, run_r11_sealed_eval.py, launch_sweep.sh)."""
    import importlib.util
    import os
    import subprocess

    hygiene_path = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "check_round_hygiene.py"
    spec_h = importlib.util.spec_from_file_location("crh_p6_mod", hygiene_path)
    assert spec_h is not None and spec_h.loader is not None
    crh_mod = importlib.util.module_from_spec(spec_h)
    spec_h.loader.exec_module(crh_mod)

    launcher = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "launch_sweep.sh"
    prov = _mock_clean_provenance()
    mr = _make_mock_sealed_auth_repo(tmp_path, prov=prov, name="mock_repo_p6_md")
    (mr / "oci").mkdir(parents=True, exist_ok=True)
    (mr / "oci" / "placeholder.py").write_text("# mock oci\n", encoding="utf-8")
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(mr), env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(mr), env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "mock p6 freeze"], cwd=str(mr), env=git_env, check=True)
    head_p6 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(mr), capture_output=True, text=True, check=True).stdout.strip()
    oci_p6 = subprocess.run(["git", "rev-parse", "HEAD:oci"], cwd=str(mr), capture_output=True, text=True, check=True).stdout.strip()
    prov["git_head"] = head_p6
    prov["frozen_estimator_commit"] = head_p6
    prov["oci_tree_sha1"] = oci_p6
    valid_dr = (tmp_path / "custody_p6" / ".r11_sealed_one_shot_claims").resolve()

    hon_p = mr / "docs/swarm/round11/honesty_r11.md"
    aud_p = mr / "docs/swarm/round11/internal_audit_03_prefreeze.md"
    ast_p = mr / "docs/swarm/round11/astra_audit_03_prefreeze.md"

    def _reset_valid_reports() -> None:
        hon_p.write_text(
            f"# Honesty R11\n\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head_p6, oci_tree=oci_p6)}",
            encoding="utf-8",
        )
        aud_p.write_text(
            f"# Internal Audit 03 Pre-Freeze\n\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p6, oci_tree=oci_p6)}",
            encoding="utf-8",
        )
        ast_p.write_text(
            f"## **PASS — Round 11 Pre-Freeze**\n\n{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head_p6, oci_tree=oci_p6, cycles_used=2)}",
            encoding="utf-8",
        )

    def _eval_all_three(tag: str) -> tuple[bool, bool, bool]:
        ap = tmp_path / f"auth_{tag}.json"
        _write_mock_auth_record(ap, prov=prov, durable_root=valid_dr, repo_root=mr, use_live_repo_hashes=True)
        doc = json.loads(ap.read_text(encoding="utf-8"))
        doc["claim_custody_authority"]["execution_host"] = "mock-vm"
        ap.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ok_crh = crh_mod.check_authorization_record(mr, ap, round_num=11).get("status") == "PASS"
        try:
            mod.validate_and_load_authorization_record(
                ap,
                expected_git_head=head_p6,
                expected_oci_tree_sha1=oci_p6,
                expected_frozen_estimator_commit=head_p6,
                repo_root=mr,
                verify_live_artifact_hashes=True,
            )
            ok_sr = True
        except ValueError:
            ok_sr = False
        lp = subprocess.run(
            [
                "bash",
                str(launcher),
                "--mode",
                "gcp-spot",
                "--vm",
                "mock-vm",
                "--repo",
                str(mr),
                "--round",
                "11",
                "--auth-record",
                str(ap),
                "--dry-run",
                "--command",
                "echo ok",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return ok_crh, ok_sr, (lp.returncode == 0)

    # 1. Clean terminal oci_audit_verdict_v1 reports (including multi-pass Pass 1 HOLD -> Pass 2 APPROVED at EOF) -> ALL ACCEPT!
    _reset_valid_reports()
    assert _eval_all_three("clean_json_verdict_ok") == (True, True, True)
    aud_p.write_text(
        f"# Auditor\n## Pass 1\n{_fmt_verdict_block(role='auditor', verdict='HOLD', head=head_p6, oci_tree=oci_p6, open_p0=1)}\n"
        f"## Pass 2\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p6, oci_tree=oci_p6)}\n  \n",
        encoding="utf-8",
    )
    assert _eval_all_three("multipass_json_ok") == (True, True, True)

    # 2. EVERY Cycle-3 P0-07 trailing revocation attack across ALL 3 roles -> ALL REJECT across ALL 3 validators!
    for role_lbl, rp_target, base_role, base_verdict, cyc in (
        ("hon", hon_p, "honesty", "APPROVED", None),
        ("aud", aud_p, "auditor", "APPROVED", None),
        ("ast", ast_p, "astra_bridge", "PASS", 2),
    ):
        valid_body = f"# Report\n\n{_fmt_verdict_block(role=base_role, verdict=base_verdict, head=head_p6, oci_tree=oci_p6, cycles_used=cyc)}"
        for rev_tag, rev_tail in (
            ("verdict_withdrawn", "\n**Verdict:** WITHDRAWN\n"),
            ("verdict_hold", "\n**Verdict:** HOLD\n"),
            ("approval_revoked", "\n**Approval revoked.**\n"),
            ("bullet_block", "\n- **BLOCK**\n"),
            ("blockquote_block", "\n> ## **BLOCK**\n"),
            ("trailing_veto", "\n> **`[VETO/HOLD: R11_SEALED_UNSEAL]` — STRICTLY ACTIVE**\n"),
            ("superseding_hold_block", f"\n{_fmt_verdict_block(role=base_role, verdict='HOLD', head=head_p6, oci_tree=oci_p6, open_p0=1, cycles_used=cyc)}"),
        ):
            _reset_valid_reports()
            rp_target.write_text(valid_body + rev_tail, encoding="utf-8")
            assert _eval_all_three(f"{role_lbl}_{rev_tag}") == (False, False, False), f"{role_lbl}/{rev_tag} falsely accepted!"

    # 3. Prose-only report (no terminal JSON block), swapped role, non-zero open_p0, wrong commit -> ALL REJECT!
    _reset_valid_reports()
    hon_p.write_text(f"# Honesty\n[APPROVED: R11_SEALED_UNSEAL]\nHEAD: {head_p6}\nOCI: {oci_p6}\n", encoding="utf-8")
    assert _eval_all_three("hon_prose_only") == (False, False, False)

    _reset_valid_reports()
    hon_p.write_text(f"# Honesty\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p6, oci_tree=oci_p6)}", encoding="utf-8")
    assert _eval_all_three("hon_swapped_role") == (False, False, False)

    _reset_valid_reports()
    ast_p.write_text(f"# Astra\n{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head_p6, oci_tree=oci_p6, open_p0=1, cycles_used=2)}", encoding="utf-8")
    assert _eval_all_three("ast_nonzero_p0") == (False, False, False)

    _reset_valid_reports()
    aud_p.write_text(f"# Auditor\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head='1' * 40, oci_tree=oci_p6)}", encoding="utf-8")
    assert _eval_all_three("aud_wrong_head") == (False, False, False)

    # 4. AUD11-P8-P0-02 + AUD11-P8-P1-01: 3-validator parity on optional verdict_utc (valid ACCEPTED,
    # impossible calendar date REJECTED) AND rejection of `cycles_used` on non-astra_bridge roles!
    _reset_valid_reports()
    hon_p.write_text(
        f"# Honesty\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head_p6, oci_tree=oci_p6, verdict_utc='2026-12-30T18:00:00Z')}",
        encoding="utf-8",
    )
    aud_p.write_text(
        f"# Auditor\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p6, oci_tree=oci_p6, verdict_utc='2026-12-30T18:00:01Z')}",
        encoding="utf-8",
    )
    ast_p.write_text(
        f"# Astra\n{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head_p6, oci_tree=oci_p6, cycles_used=2, verdict_utc='2026-12-30T18:00:02Z')}",
        encoding="utf-8",
    )
    assert _eval_all_three("valid_verdict_utc_all3") == (True, True, True)

    _reset_valid_reports()
    hon_p.write_text(
        f"# Honesty\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head_p6, oci_tree=oci_p6, verdict_utc='2026-02-30T25:99:99Z')}",
        encoding="utf-8",
    )
    assert _eval_all_three("impossible_verdict_utc") == (False, False, False)

    for bad_cu in ("garbage", 1):
        _reset_valid_reports()
        hon_p.write_text(
            f"# Honesty\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head_p6, oci_tree=oci_p6, cycles_used=bad_cu)}",
            encoding="utf-8",
        )
        assert _eval_all_three(f"hon_extra_cycles_{bad_cu}") == (False, False, False)

        _reset_valid_reports()
        aud_p.write_text(
            f"# Auditor\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p6, oci_tree=oci_p6, cycles_used=bad_cu)}",
            encoding="utf-8",
        )
        assert _eval_all_three(f"aud_extra_cycles_{bad_cu}") == (False, False, False)

    # 5. ASTRA11-M1-P0-07 (Audit #2 residual): ALL 3 validators MUST reject illegal RFC-8259
    #    control / Unicode line-separator characters (U+000B vertical tab, U+000C form feed,
    #    U+0085 NEL, U+2028 LS, U+2029 PS) inside the terminal JSON verdict block OR on/after
    #    fence lines (NO splitlines() normalization!), AND reject invalid UTF-8 bytes, while
    #    accepting valid CRLF (\r\n) terminal JSON verdict blocks!
    valid_hon_blk = _fmt_verdict_block(role="honesty", verdict="APPROVED", head=head_p6, oci_tree=oci_p6)
    assert "{\n" in valid_hon_blk
    for sep_lbl, sep_ch in (
        ("vt_u000b", "\x0b"),
        ("ff_u000c", "\x0c"),
        ("nel_u0085", "\x85"),
        ("ls_u2028", "\u2028"),
        ("ps_u2029", "\u2029"),
    ):
        # (a) Astra's exact counterexample: replace first opening-brace newline with illegal separator
        _reset_valid_reports()
        bad_body = "# Honesty\n\n" + valid_hon_blk.replace("{\n", "{" + sep_ch, 1)
        hon_p.write_bytes(bad_body.encode("utf-8"))
        assert _eval_all_three(f"hon_illegal_sep_body_{sep_lbl}") == (False, False, False), (
            f"Illegal JSON separator {sep_lbl!r} falsely accepted!"
        )
        # (b) Illegal separator trailing after closing fence
        _reset_valid_reports()
        hon_p.write_bytes(("# Honesty\n\n" + valid_hon_blk.rstrip("\n") + sep_ch + "\n").encode("utf-8"))
        assert _eval_all_three(f"hon_illegal_sep_tail_{sep_lbl}") == (False, False, False)
        # (c) Illegal separator between opening fence and JSON body
        _reset_valid_reports()
        hon_p.write_bytes(("# Honesty\n\n" + valid_hon_blk.replace("```json\n", "```json" + sep_ch, 1)).encode("utf-8"))
        assert _eval_all_three(f"hon_illegal_sep_fence_{sep_lbl}") == (False, False, False)

    # (d) Invalid UTF-8 bytes in report -> REJECT across all 3 validators (no errors='replace' masking!)
    _reset_valid_reports()
    hon_p.write_bytes(b"# Honesty \xff\xfe\n\n" + valid_hon_blk.encode("utf-8"))
    assert _eval_all_three("hon_invalid_utf8") == (False, False, False)

    # (e) Positive control: valid CRLF (\r\n) line endings -> ACCEPTED across all 3 validators!
    _reset_valid_reports()
    crlf_hon = ("# Honesty\n\n" + valid_hon_blk).replace("\n", "\r\n")
    hon_p.write_bytes(crlf_hon.encode("utf-8"))
    assert _eval_all_three("hon_valid_crlf") == (True, True, True)
