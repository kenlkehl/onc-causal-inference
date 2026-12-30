"""Mocked unit & tamper-resistance tests for scripts/swarm/run_r10_sealed_eval.py.

STRICT GOVERNANCE:
  - Uses ONLY tiny synthetic studies and mocked predictions.
  - NEVER calls `get_adversarial_healthcare_r10_sealed_eval_laws()` or samples
    any `adv_r10_sealed` study/draw!
  - Every test is 100% isolated (P2-03F: passes both combined and via `-k <test>`).

Covers ALL Round 10 Track C1 custody & harness closures:
  - R9-02: Separate single-file `tokenizer.json` SHA-256 vs combined tokenizer-bundle SHA-256;
  - P1-02F: External hash-chained completion ledger + independent external `ledger_head.json`
    completeness anchor + `run_nonce` verification (missing/empty/truncated/modified-nonce fails closed);
  - P2-01F: Per-job AND per-commitment `claim_id` & `claim_nonce` authentication in `verify_sealed_run`;
  - P2-02F: Strict canonical RFC-3339 UTC timestamp parser rejecting noncanonical separators
    and invalid offsets like `+00:75`;
  - R9-10: Consistent `n_errors` & explicit attempted/committed/scored/failed/missing counts;
  - R9-13: Read-only `--verify-only` default (`write_report=False`);
  - Dual-baseline 3-variant sealed roster (`round10_unified` strict v3 + `v35_base` v1 + `round9_unified` strict v3).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy, PatientHistory, PatientNote
from scripts.swarm import run_r10_dev_sweep as dev_adj  # P2-03F: preloaded cleanly for isolation
from scripts.swarm import run_r10_sealed_eval as mod

# ---------------------------------------------------------------------------
# Synthetic Fixtures (100% Mocked — ZERO adv_r10_sealed Contact)
# ---------------------------------------------------------------------------

_MOCK_HEAD = mod.FROZEN_R9_BASELINE_COMMIT
_MOCK_FROZEN_COMMIT = mod.FROZEN_R9_BASELINE_COMMIT
_MOCK_MANIFEST = "a" * 64
_MOCK_GENERATOR = "b" * 64
_MOCK_ENC_W = mod.EXPECTED_ENCODER_WEIGHTS_SHA256
_MOCK_ENC_TOK_BUNDLE = mod.EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256
_MOCK_ENC_TOK_JSON = mod.EXPECTED_ENCODER_TOKENIZER_JSON_SHA256


def _stamp_mock_sealed_job_prov(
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
    """Attach canonical M1e deterministic provenance fields + rebuilt checkpoint_config_sha256."""
    est_cfg = (
        mod.FROZEN_V35_DEFAULT_CONFIG_SHA256
        if variant == "v35_base"
        else (
            mod.FROZEN_R9_DEFAULT_CONFIG_SHA256
            if variant == "round9_unified"
            else (
                mod.FROZEN_R10_DEFAULT_CONFIG_SHA256
                if variant == "round10_unified"
                else hashlib.sha256(f"mock|{variant}|{prov['git_head']}".encode("utf-8")).hexdigest()
            )
        )
    )
    rec["overrides"] = {}
    rec["manifest_sha256"] = str(prov["adv_r10_sealed_manifest_sha256"])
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
        "oci_tree_sha1": mod.FROZEN_R9_OCI_TREE_SHA1,
        "archival_r9_baseline_commit": mod.FROZEN_R9_BASELINE_COMMIT,
        "archival_r9_oci_tree_sha1": mod.FROZEN_R9_OCI_TREE_SHA1,
        "frozen_estimator_commit": _MOCK_FROZEN_COMMIT,
        "estimator_tree_matches_frozen": True,
        "baseline_config_provenance": {
            "v35_base_default_config_sha256": mod.FROZEN_V35_DEFAULT_CONFIG_SHA256,
            "round9_unified_default_config_sha256": mod.FROZEN_R9_DEFAULT_CONFIG_SHA256,
            "round10_unified_default_config_sha256": mod.FROZEN_R10_DEFAULT_CONFIG_SHA256,
            "archival_r9_oci_tree_sha1": mod.FROZEN_R9_OCI_TREE_SHA1,
        },
        "clinical_encoder_provenance": {
            "model_path": "/mock/tinyoncbert_6l_384d",
            "weights_sha256": _MOCK_ENC_W,
            "tokenizer_bundle_sha256": _MOCK_ENC_TOK_BUNDLE,
            "tokenizer_json_sha256": _MOCK_ENC_TOK_JSON,
        },
        "adv_r10_sealed_manifest_sha256": _MOCK_MANIFEST,
        "adv_r10_sealed_generator_sha256": _MOCK_GENERATOR,
    }


def _mock_strict_extra(
    *, state: str, n_ctx: int | None = None, n_q: int = 4, outcome_type: str = "binary"
) -> dict[str, Any]:
    """Physically exact, JSON-clean pred.extra passing strict v3 AND P2-04F/P2-05F constraints."""
    n_ctx_eff = (40 if state == "S1" else 8) if n_ctx is None else int(n_ctx)
    n_ctx = n_ctx_eff
    n0 = n_ctx // 2
    n1 = n_ctx - n0
    n_loo0 = n0 if n0 <= 2 else n0 - 1
    n_loo1 = n1 if n1 <= 2 else n1 - 1
    m_share0 = min(0.95, 1.5 / max(n0, 1))
    m_share1 = min(0.95, 1.5 / max(n1, 1))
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
        "nu_ipw": float(n_ctx) * 0.8,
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
        "n_ctx": n_ctx,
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
        "max_weight_share_arm0": m_share0,
        "max_weight_share_arm1": m_share1,
        "n_eff_cate_overlap": float(n_ctx) * 0.2,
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
    n_sup_rows = (3 * n_ctx) // 4
    n_unsup_rows = n_ctx - n_sup_rows
    n_tr_arm_k = (n_ctx - (n_ctx // 5)) // 2  # 16 for n_ctx=40
    n_sup_arm_tr_k = (3 * n_tr_arm_k) // 4  # 12 for n_ctx=40
    tr_metric_ok: dict[str, Any] = {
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
    if state == "S1":
        from oci.swarm_pipeline.stratified_bounds import _sparse_boundary_valid_ci

        sup_mask = [True] * n_sup_rows + [False] * n_unsup_rows
        fold_ids = [i % 5 for i in range(n_ctx)]
        fold_sup_cnts = [
            [
                sum(1 for i in range(n_ctx) if fold_ids[i] == fk and sup_mask[i]),
                sum(1 for i in range(n_ctx) if fold_ids[i] == fk and sup_mask[i]),
            ]
            for fk in range(5)
        ]
        a0_lo_v = np.array([0.4] * n_sup_rows + [0.0] * n_unsup_rows, dtype=np.float64)
        a0_hi_v = np.array([0.4] * n_sup_rows + [1.0] * n_unsup_rows, dtype=np.float64)
        a1_lo_v = np.array([0.2] * n_sup_rows + [0.0] * n_unsup_rows, dtype=np.float64)
        a1_hi_v = np.array([0.2] * n_sup_rows + [1.0] * n_unsup_rows, dtype=np.float64)
        s_cl, s_ch, s_sl, s_sh = _sparse_boundary_valid_ci(
            a1_lo_v - a0_hi_v, a1_hi_v - a0_lo_v, n_eff=float(n_sup_rows), h_scale=1.0, alpha=0.05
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
                "ctx_targ_weights_arm0": [1.0] * n_ctx,
                "ctx_targ_weights_arm1": [1.0] * n_ctx,
                "ctx_row_t_max_arm0": None,
                "ctx_row_t_max_arm1": None,
                "ctx_row_horizon_class_arm0": None,
                "ctx_row_horizon_class_arm1": None,
                "supported_mass_arm0": float(n_sup_rows) / float(n_ctx),
                "supported_mass_arm1": float(n_sup_rows) / float(n_ctx),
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
    c0 = [0.25] * n_ctx
    c1 = [0.375 + (0.125 if (is_s3 and i % 2 == 0) else 0.0) for i in range(n_ctx)]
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


def _mock_pred(state: str, n_q: int = 4) -> CausalPrediction:
    extra = _mock_strict_extra(state=state, n_q=n_q)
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
        mu1 = np.full(n_q, 0.375, dtype=np.float64)
        ate = 0.125
    else:
        mu1 = np.array([0.50, 0.375, 0.50, 0.375][:n_q], dtype=np.float64)
        ate = 0.1875
    cate = mu1 - mu0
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


def _populate_mock_sealed_run(
    root: Path,
    *,
    claim_reg: Path | None = None,
    include_r9_baseline: bool = True,
) -> tuple[set[tuple[str, str, int, str]], str, Path, str]:
    """Build a complete miniature 3-variant mocked R10 sealed run directory on disk."""
    prov = _mock_clean_provenance()
    pred_dir = root / "predictions"
    jobs_root = root / "jobs"
    commits_dir = root / "commitments"
    reg_dir = claim_reg if claim_reg is not None else (root.parent / f"_claim_reg_{root.name}")
    handle = mod._acquire_one_shot_execution_claim(
        root, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    expected_keys: set[tuple[str, str, int, str]] = set()
    commitments: list[dict[str, Any]] = []
    tc_entries: list[dict[str, Any]] = []

    variants = ("round10_unified", "v35_base", "round9_unified") if include_r9_baseline else ("round10_unified", "v35_base")
    cases = [
        ("mock_law_s3", 0, "factual", "S3", True),
        ("mock_law_s2", 0, "factual", "S2", False),
        ("mock_law_s1", 0, "factual", "S1", False),
    ]
    for law_id, d, ctrl, st, has_notes in cases:
        sid = f"r10_mock_{law_id}_{d}"
        sdig = hashlib.sha256(f"{sid}|{ctrl}".encode()).hexdigest()
        if has_notes:
            tc_entries.append(_mock_text_control(sid, law_id, d))
        for variant in variants:
            is_strict = variant in mod.STRICT_V3_VARIANTS
            pred = _mock_pred(st) if is_strict else CausalPrediction(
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
            art = mod.save_r10_prediction_npz(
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
            _stamp_mock_sealed_job_prov(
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

    mod._atomic_write_json(
        root / "frozen_text_controls.json",
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": len(tc_entries),
            "summary": mod.summarize_frozen_text_controls(tc_entries),
            "entries": tc_entries,
        },
    )
    now_iso = mod._utc_now_iso()
    mod._atomic_write_json(
        root / "run_meta.json",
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
            "gate6_probes_sha256": None,
            "code_provenance": prov,
        },
    )
    mod._lock_one_shot_claim_for_scoring(handle, emission_commitments_sha256=comm_sha)
    claim_sha = mod._complete_one_shot_execution_claim(handle, emission_commitments_sha256=comm_sha)
    return expected_keys, comm_sha, reg_dir, claim_sha


def _verify_mock_kw(
    *,
    comm_sha: str,
    exp_keys: set[tuple[str, str, int, str]],
    reg_dir: Path,
    **overrides: Any,
) -> dict[str, Any]:
    kw: dict[str, Any] = dict(
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        _claim_root_override=reg_dir,
    )
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# 1. R9-02: Separate Single-File tokenizer.json vs Combined Tokenizer Bundle
# ---------------------------------------------------------------------------


def test_r9_02_separate_tokenizer_json_and_bundle_pins(tmp_path: Path) -> None:
    """R9-02: Single-file tokenizer.json SHA (`9355eae8...`) validates cleanly against
    tokenizer_surface_controls while combined bundle SHA (`34a7a2a4...`) validates independently;
    mixing the two conventions or altering either hash FAILS CLOSED!"""
    assert _MOCK_ENC_TOK_BUNDLE != _MOCK_ENC_TOK_JSON
    prov = _mock_clean_provenance()
    ok, msg = mod.verify_clean_frozen_provenance(
        prov,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok is True and msg == "ok"

    # Swapping bundle SHA into tokenizer_json_sha256 -> REJECT!
    prov_swap = json.loads(json.dumps(prov))
    prov_swap["clinical_encoder_provenance"]["tokenizer_json_sha256"] = _MOCK_ENC_TOK_BUNDLE
    ok_s, msg_s = mod.verify_clean_frozen_provenance(
        prov_swap,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_s is False and "tokenizer_json_sha256" in msg_s

    # Altering tokenizer_bundle_sha256 -> REJECT!
    prov_b = json.loads(json.dumps(prov))
    prov_b["clinical_encoder_provenance"]["tokenizer_bundle_sha256"] = "0" * 64
    ok_b, msg_b = mod.verify_clean_frozen_provenance(
        prov_b,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_b is False and "tokenizer_bundle_sha256" in msg_b

    # End-to-end sealed run: genuine tokenizer.json SHA in frozen_text_controls PASSES,
    # whereas putting the combined bundle SHA there FAILS CLOSED!
    run_dir = tmp_path / "run_r9_02"
    exp_keys, comm_sha, reg_dir, _ = _populate_mock_sealed_run(run_dir)
    rep = mod.verify_sealed_run(run_dir, **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_dir))
    assert rep["structural_integrity_verified"] is True
    assert rep["encoder_tokenizer_bundle_sha256"] == _MOCK_ENC_TOK_BUNDLE
    assert rep["encoder_tokenizer_json_sha256"] == _MOCK_ENC_TOK_JSON

    tc_path = run_dir / "frozen_text_controls.json"
    tc_obj = json.loads(tc_path.read_text(encoding="utf-8"))
    tc_obj["entries"][0]["tokenizer_surface_controls"]["tokenizer_provenance"]["tokenizer_sha256"] = _MOCK_ENC_TOK_BUNDLE
    tc_path.write_text(json.dumps(tc_obj), encoding="utf-8")
    # Unrehashed tamper is caught immediately at claim-binding check...
    with pytest.raises(ValueError, match="text_controls_sha256"):
        mod.verify_sealed_run(run_dir, **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_dir))
    # ...and EVEN IF an attacker re-hashes run_meta + claim to match the forged text controls file,
    # R9-02 specifically catches the tokenizer_json_sha256 mismatch (bundle SHA != single-file tokenizer.json SHA)!
    new_tc_sha = mod._sha256_file(tc_path)
    meta_p = run_dir / "run_meta.json"
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_obj["text_controls_sha256"] = new_tc_sha
    meta_p.write_text(json.dumps(meta_obj, indent=2, sort_keys=True), encoding="utf-8")
    new_meta_sha = mod._sha256_file(meta_p)
    ext_claim_p = reg_dir / f"{mod.SUITE_NAME}.claim.json"
    for cp in (run_dir / "one_shot_execution_claim.json", ext_claim_p):
        c_obj = json.loads(cp.read_text(encoding="utf-8"))
        c_obj["text_controls_sha256"] = new_tc_sha
        c_obj["run_meta_sha256"] = new_meta_sha
        cp.write_text(json.dumps(c_obj, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_json_sha256 mismatch"):
        mod.verify_sealed_run(run_dir, **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_dir))


# ---------------------------------------------------------------------------
# 2. P2-02F: Strict Canonical RFC-3339 / ISO-8601 UTC Timestamp Parser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "good_ts",
    [
        "2026-12-27T18:50:10Z",
        "2026-12-27T18:50:10+00:00",
        "2026-12-27T18:50:10.123456Z",
        "2026-12-27T18:50:10.123456+00:00",
        "2026-12-27T00:00:00.5+00:00",
    ],
)
def test_p2_02f_canonical_utc_timestamp_accepts_valid(good_ts: str) -> None:
    parsed = mod.parse_canonical_utc_timestamp(good_ts, label="test_ts")
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0.0


@pytest.mark.parametrize(
    "bad_ts",
    [
        "invalid",
        "",
        None,
        12345,
        "2026-12-27 18:50:10+00:00",  # space separator
        "2026-12-27X18:50:10+00:00",  # nonstandard 'X' separator (Astra P2-02F!)
        "2026-12-27t18:50:10+00:00",  # lowercase 't'
        "2026-12-27T18:50:10+00:75",  # invalid +00:75 offset (Astra P2-02F!)
        "2026-12-27T18:50:10+01:00",  # non-UTC offset
        "2026-12-27T18:50:10-00:00",  # noncanonical -00:00
        "2026-12-27T18:50:10+0000",   # missing colon in offset
        "2026-12-27T18:50:10z",       # lowercase 'z'
        "2026-12-27T18:50:10",        # naive (no tz)
        " 2026-12-27T18:50:10Z",      # leading whitespace
        "2026-12-27T18:50:10Z ",      # trailing whitespace
        "2026-02-30T18:50:10Z",       # invalid calendar date
        "2026-12-27T24:00:00Z",       # hour 24
        "2026-12-27T18:50:60Z",       # second 60
        "2026-12-27T18:50:10.1234567Z",  # > 6 fractional digits
        "2026-12-27T18:50:10Z\n",     # Astra P2-01: terminal newline
        "\u0662\u0660\u0662\u0666-12-27T18:50:10Z",  # Astra P2-01: non-ASCII Arabic-Indic digits
    ],
)
def test_p2_02f_canonical_utc_timestamp_rejects_malformed(bad_ts: Any) -> None:
    with pytest.raises(ValueError):
        mod.parse_canonical_utc_timestamp(bad_ts, label="test_ts")


# ---------------------------------------------------------------------------
# 3. P1-02F: External Completion-Ledger Completeness Anchor + run_nonce Auth
# ---------------------------------------------------------------------------


def test_p1_02f_external_ledger_loss_truncation_and_run_nonce_tamper_fail_closed(tmp_path: Path) -> None:
    """P1-02F: Missing ledger, 0-byte truncated ledger, partial-line truncated ledger,
    modified ledger `run_nonce`, downward claim tampering, and noncanonical interrupted_utc
    ALL fail closed BEFORE estimator construction!"""
    prov = _mock_clean_provenance()
    reg_dir = tmp_path / "reg_p102f"
    out_dir = tmp_path / "out_p102f"

    h1 = mod._acquire_one_shot_execution_claim(
        out_dir, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    try:
        j_dir = out_dir / "jobs" / "round10_unified"
        c_dir = out_dir / "commitments"
        p_dir = out_dir / "predictions"
        for d in (j_dir, c_dir, p_dir):
            d.mkdir(parents=True, exist_ok=True)
        for d_idx in (0, 1):
            pred_ok = _mock_pred("S3")
            sdig = hashlib.sha256(f"s_{d_idx}".encode()).hexdigest()
            art = mod.save_r10_prediction_npz(
                pred_ok,
                p_dir,
                suite=mod.SUITE_NAME,
                variant="round10_unified",
                law_id="law_p102f",
                draw_idx=d_idx,
                control_kind="factual",
                study_id=f"sid_{d_idx}",
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=True,
            )
            comm = mod.make_emission_commitment(
                art,
                suite=mod.SUITE_NAME,
                provenance=prov,
                claim_id=h1.claim_id,
                claim_nonce=h1.run_nonce,
                runtime_sec=1.0,
            )
            j_p = j_dir / f"law_p102f__d{d_idx}__factual.json"
            c_p = c_dir / f"round10_unified__law_p102f__d{d_idx}__factual.json"
            mod._durable_atomic_write_json(
                j_p,
                {
                    "status": "ok",
                    "claim_id": h1.claim_id,
                    "claim_nonce": h1.run_nonce,
                    "variant": "round10_unified",
                    "commit_sha": prov["git_head"],
                    "study_input_digest": sdig,
                },
            )
            mod._durable_atomic_write_json(c_p, comm, sanitize=False)
            mod._record_completed_job_in_ledger(
                h1, job_path=j_p, commit_path=c_p, predictions_dir=p_dir, comm=comm
            )
        mod._mark_one_shot_claim_interrupted(h1, reason="Spot preemption")
    finally:
        h1.release()

    claim_p, _ = mod._suite_claim_paths(reg_dir)
    ledger_p, head_p = mod._suite_ledger_paths(reg_dir)
    ledger_orig = ledger_p.read_bytes()
    claim_orig = claim_p.read_text(encoding="utf-8")
    head_orig = head_p.read_text(encoding="utf-8")

    # Attack 1 (Astra P1-02F): Delete ledger file completely -> MUST fail closed!
    ledger_p.unlink()
    with pytest.raises(RuntimeError, match="missing external completed-job ledger"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )

    # Attack 2 (Astra P1-02F): Truncate ledger to 0 bytes -> MUST fail closed!
    ledger_p.write_bytes(b"")
    with pytest.raises(RuntimeError, match="truncated"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )

    # Attack 3: Truncate ledger from 2 lines down to 1 line -> MUST fail closed!
    first_line = ledger_orig.splitlines(keepends=True)[0]
    ledger_p.write_bytes(first_line)
    with pytest.raises(RuntimeError, match="truncated"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )

    # Attack 4 (Astra P1-02F): Mutate `run_nonce` inside ledger entry (keeping claim_id unchanged!) -> MUST fail closed!
    lines_mod = [json.loads(ln.decode("utf-8")) for ln in ledger_orig.splitlines()]
    lines_mod[0]["run_nonce"] = "f" * 32
    ledger_p.write_bytes(
        b"".join(
            (json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            for e in lines_mod
        )
    )
    with pytest.raises(RuntimeError, match="unauthorized run_nonce"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )
    ledger_p.write_bytes(ledger_orig)

    # Attack 5: Tamper claim.json progress downward to 0 while external ledger_head still commits 2 -> MUST fail closed!
    c_down = json.loads(claim_orig)
    c_down["completed_jobs_count"] = 0
    c_down["completed_jobs_ledger_size_bytes"] = 0
    c_down["completed_jobs_ledger_sha256"] = mod._EMPTY_FILE_SHA256
    c_down["completed_jobs_chain_sha256"] = mod._genesis_ledger_chain_sha256(c_down["claim_id"])
    claim_p.write_text(json.dumps(c_down), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Contradictory progress anchor counts"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )
    claim_p.write_text(claim_orig, encoding="utf-8")

    # Attack 6 (Astra P2-02F): Noncanonical separator & +00:75 offset on interrupted_utc -> MUST fail closed!
    for bad_ts in ("2026-12-27X18:50:10+00:00", "2026-12-27T18:50:10+00:75", "2026-12-27 18:50:10+00:00"):
        c_ts = json.loads(claim_orig)
        c_ts["interrupted_utc"] = bad_ts
        claim_p.write_text(json.dumps(c_ts), encoding="utf-8")
        with pytest.raises(ValueError, match="Noncanonical or invalid RFC-3339 UTC"):
            mod._acquire_one_shot_execution_claim(
                out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
            )
    claim_p.write_text(claim_orig, encoding="utf-8")

    # Attack 7: Missing ledger_head.json -> MUST fail closed!
    head_p.unlink()
    with pytest.raises(RuntimeError, match="missing external ledger_head"):
        mod._acquire_one_shot_execution_claim(
            out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )
    head_p.write_text(head_orig, encoding="utf-8")

    # Clean recovery succeeds and preserves both completed jobs + appends new run_nonce to known_run_nonces!
    h2 = mod._acquire_one_shot_execution_claim(
        out_dir, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
    )
    try:
        assert h2.completed_jobs_count == 2
        assert len(h2.known_run_nonces) == 2
        assert h2.run_nonce == h2.known_run_nonces[-1]
    finally:
        h2.release()


# ---------------------------------------------------------------------------
# 4. P2-01F: Per-Job claim_id & claim_nonce Authentication in verify_sealed_run
# ---------------------------------------------------------------------------


def test_p2_01f_job_and_commitment_claim_identity_authenticated(tmp_path: Path) -> None:
    """P2-01F: Altering `claim_id` OR `claim_nonce` in ANY single job JSON MUST immediately
    fail `verify_sealed_run` (both offline-pinned AND registry-anchored)!"""
    run_dir = tmp_path / "run_p201f"
    exp_keys, comm_sha, reg_dir, claim_sha = _populate_mock_sealed_run(run_dir)
    empty_reg = tmp_path / "absent_reg"

    # Baseline passes offline pinned
    rep = mod.verify_sealed_run(
        run_dir,
        **_verify_mock_kw(
            comm_sha=comm_sha,
            exp_keys=exp_keys,
            reg_dir=empty_reg,
            expected_claim_sha256=claim_sha,
        ),
    )
    assert rep["structural_integrity_verified"] is True
    assert rep["job_claim_identity_verified"] is True
    assert rep["one_shot_claim_independently_anchored"] is True
    assert rep["dual_baseline_verified"] is True
    assert rep["r10_strict_v3_verified"] == 3
    assert rep["r9_strict_v3_verified"] == 3

    job_p = run_dir / "jobs" / "round10_unified" / "mock_law_s3__d0__factual.json"
    job_orig = job_p.read_text(encoding="utf-8")

    # Attack 1 (Astra P2-01F): Mutate job `claim_id` -> REJECT!
    j_bad_cid = json.loads(job_orig)
    j_bad_cid["claim_id"] = "e" * 32
    job_p.write_text(json.dumps(j_bad_cid), encoding="utf-8")
    with pytest.raises(ValueError, match="Job claim_id mismatch"):
        mod.verify_sealed_run(
            run_dir,
            **_verify_mock_kw(
                comm_sha=comm_sha,
                exp_keys=exp_keys,
                reg_dir=empty_reg,
                expected_claim_sha256=claim_sha,
            ),
        )

    # Attack 2 (Astra P2-01F): Mutate job `claim_nonce` -> REJECT!
    j_bad_cn = json.loads(job_orig)
    j_bad_cn["claim_nonce"] = "d" * 32
    job_p.write_text(json.dumps(j_bad_cn), encoding="utf-8")
    with pytest.raises(ValueError, match="Job claim_nonce mismatch"):
        mod.verify_sealed_run(
            run_dir,
            **_verify_mock_kw(
                comm_sha=comm_sha,
                exp_keys=exp_keys,
                reg_dir=empty_reg,
                expected_claim_sha256=claim_sha,
            ),
        )

    # Attack 3: Delete job `claim_id` / `claim_nonce` -> REJECT!
    j_del = json.loads(job_orig)
    j_del.pop("claim_nonce", None)
    job_p.write_text(json.dumps(j_del), encoding="utf-8")
    with pytest.raises(ValueError, match="Job claim_nonce mismatch"):
        mod.verify_sealed_run(
            run_dir,
            **_verify_mock_kw(
                comm_sha=comm_sha,
                exp_keys=exp_keys,
                reg_dir=empty_reg,
                expected_claim_sha256=claim_sha,
            ),
        )
    job_p.write_text(job_orig, encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. R9-13: Read-Only `--verify-only` Default + Explicit `--report-out`
# ---------------------------------------------------------------------------


def test_r9_13_verify_only_is_strictly_readonly_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R9-13: `verify_sealed_run` and CLI `--verify-only` MUST NOT create `verification_report.json`
    inside an archive directory unless `write_report=True` / `--write-report` is explicitly passed."""
    run_dir = tmp_path / "run_readonly"
    exp_keys, comm_sha, reg_dir, claim_sha = _populate_mock_sealed_run(run_dir)
    rep_in_archive = run_dir / "verification_report.json"
    assert not rep_in_archive.exists()

    # Default Python call is read-only
    rep = mod.verify_sealed_run(
        run_dir,
        **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_dir),
    )
    assert rep["structural_integrity_verified"] is True
    assert not rep_in_archive.exists()

    # Default CLI --verify-only is read-only (and supports --report-out outside archive!)
    ext_report = tmp_path / "external_verify_report.json"
    monkeypatch.setattr(mod, "EXPECTED_MANIFEST_SHA256", _MOCK_MANIFEST)
    monkeypatch.setattr(mod, "EXPECTED_GENERATOR_SHA256", _MOCK_GENERATOR)
    monkeypatch.setattr(mod, "FROZEN_ESTIMATOR_BASELINE_COMMIT", _MOCK_FROZEN_COMMIT)
    monkeypatch.setattr(mod, "EXPECTED_TOTAL_JOBS", len(exp_keys))
    monkeypatch.setattr(mod, "_ONE_SHOT_CLAIM_REGISTRY_DIR", reg_dir)

    rc = mod.main(
        [
            "--verify-only",
            "--structural-only",
            "--output-dir",
            str(run_dir),
            "--expected-git-head",
            _MOCK_HEAD,
            "--expected-commitments-sha256",
            comm_sha,
            "--expected-claim-sha256",
            claim_sha,
            "--report-out",
            str(ext_report),
        ]
    )
    assert rc == 0
    assert not rep_in_archive.exists()
    assert ext_report.is_file()
    ext_doc = json.loads(ext_report.read_text(encoding="utf-8"))
    assert ext_doc["structural_integrity_verified"] is True
    assert ext_doc["n_errors"] == 0


# ---------------------------------------------------------------------------
# 6. Dual-Baseline Oracle Rescore, Unseal Guard, Retirement, & AST Hygiene
# ---------------------------------------------------------------------------


def test_fail_closed_unseal_guard_and_unpinned_constants(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r10_sealed_evaluation(
            tmp_path / "out", confirm_sealed_unseal=False, expected_git_head=_MOCK_HEAD
        )
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r10_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal="True",  # type: ignore[arg-type]
            expected_git_head=_MOCK_HEAD,
        )
    # Default unpinned PENDING_* manifest/freeze constants fail closed in verify_clean_frozen_provenance!
    prov = _mock_clean_provenance()
    ok_unp, msg_unp = mod.verify_clean_frozen_provenance(prov, expected_git_head=_MOCK_HEAD)
    assert ok_unp is False
    assert "unpinned" in msg_unp or "mismatch" in msg_unp


def test_source_has_no_top_level_sealed_import() -> None:
    src = (REPO_ROOT / "scripts" / "swarm" / "run_r10_sealed_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_name = getattr(node, "module", "") or ""
            assert "adversarial_healthcare_r10_dgps" not in mod_name
            for alias in node.names:
                assert "sealed_eval_laws" not in alias.name
                assert "R10_SEALED" not in alias.name


def test_p1_01f_sealed_runner_rmst_normalized_horizon_parity() -> None:
    for h_val in (1e-30, 1e-14, 1e-12, 1e-6, 1.0, 1000.0):
        t_obs = np.full(8, 0.3 * h_val, dtype=np.float64)
        st = FactualStudy(
            study_id=f"r10_sealed_p1_01f_{h_val}",
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=np.array([0, 1] * 4, dtype=np.int8),
            Y_ctx=t_obs.copy(),
            n_q=2,
            event_time_ctx=t_obs.copy(),
            event_indicator_ctx=np.ones(8, dtype=np.int8),
            rmst_horizon=h_val,
            X_manual_ctx=np.ones((8, 1)),
            X_manual_q=np.ones((2, 1)),
        )
        s_lo, s_hi = mod._ctx_bounds_for_validate(st)
        d_lo, d_hi = dev_adj._ctx_bounds_for_validate(st)
        assert s_lo is not None and s_hi is not None and d_lo is not None and d_hi is not None
        assert np.array_equal(s_lo, d_lo)
        assert np.array_equal(s_hi, d_hi)
        assert np.array_equal(s_lo, s_hi)


def test_repo_wide_cleanliness_catches_root_untracked(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    prov_clean = mod.capture_r10_sealed_provenance(repo, include_live_manifest=False)
    assert prov_clean["git_dirty"] is False
    assert prov_clean["git_modified_count"] == 0
    assert prov_clean["clinical_encoder_provenance"]["tokenizer_bundle_sha256"] == _MOCK_ENC_TOK_BUNDLE
    assert prov_clean["clinical_encoder_provenance"]["tokenizer_json_sha256"] == _MOCK_ENC_TOK_JSON

    (repo / "stray_root_file.txt").write_text("oops\n", encoding="utf-8")
    prov_dirty = mod.capture_r10_sealed_provenance(repo, include_live_manifest=False)
    assert prov_dirty["git_dirty"] is True
    ok_d, _ = mod.verify_clean_frozen_provenance(
        prov_dirty, require_manifest=False, require_estimator_tree_match=False
    )
    assert ok_d is False


def test_full_3variant_oracle_rescore_and_canonical_768_roster_check(tmp_path: Path) -> None:
    """Verify full 3-variant dual-baseline oracle rescore + canonical 768-job roster enforcement."""
    run_dir = tmp_path / "run_3v_oracle"
    reg_dir = tmp_path / "reg_3v_oracle"
    prov = _mock_clean_provenance()
    pred_dir = run_dir / "predictions"
    jobs_root = run_dir / "jobs"
    commits_dir = run_dir / "commitments"

    a_ctx = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
    y_ctx = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    h_ctx = tuple(
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="prog", text=f"Note {i}."),), labs={}, vitals={}, pros={})
        for i in range(8)
    )
    h_q = tuple(
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="prog", text=f"Q note {i}."),), labs={}, vitals={}, pros={})
        for i in range(4)
    )
    st_s3 = FactualStudy(
        study_id="r10_synth_oracle_s3",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=a_ctx,
        Y_ctx=y_ctx,
        n_q=4,
        X_manual_ctx=np.zeros((8, 2)),
        X_manual_q=np.zeros((4, 2)),
        histories_ctx=h_ctx,
        histories_q=h_q,
    )
    sdig = st_s3.input_digest()

    pred_strict = _mock_pred("S3", n_q=4)
    pred_strict.extra["identification_bounds"]["manski_ate_bound"] = [-0.25, 0.75]
    pred_strict.extra["identification_bounds"]["manski_ate_ci_bound"] = [-0.45, 0.95]
    pred_strict.extra["identification_bounds"]["bound_width_manski"] = 1.0
    pred_v35 = CausalPrediction(
        mu0=np.full(4, 0.25),
        mu1=np.full(4, 0.375),
        cate=np.full(4, 0.125),
        propensity_q=np.full(4, 0.5),
        ate=0.125,
        ate_se=0.06,
        ate_ci_low=0.005,
        ate_ci_high=0.245,
        extra={"abstained": False},
    )

    def _mock_eval(
        *,
        law: Any,
        draw_idx: int,
        control_kind: str,
        study: FactualStudy,
        truth: Any,
        pred: CausalPrediction,
        variant: str,
        runtime_sec: float,
        commit_sha: str,
        study_digest: str,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        dver = "v3" if is_strict else "v1"
        return {
            "job_key": f"{law}__d{draw_idx}__{control_kind}",
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": str(law),
            "draw_idx": int(draw_idx),
            "control_kind": control_kind,
            "study_id": study.study_id,
            "study_input_digest": study_digest,
            "commit_sha": commit_sha,
            "worktree_content_sha256": prov["worktree_content_sha256"],
            "outcome_type": study.outcome_type,
            "has_ctx_notes": bool(mod._study_has_ctx_notes(study)),
            "runtime_sec": float(runtime_sec),
            "oracle": {"horizon": None},
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": pred.digest(study.study_id, variant, version=dver, strict=is_strict),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False, "cate_abstained": not is_strict},
            "metrics": {
                "ate_pred": float(pred.ate),
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
                "pehe_scaled": 0.15 if variant == "round10_unified" else 0.25,
            },
            "diagnostics": {"selected_alpha": 1.0 if is_strict else 0.0},
            "arrays": {
                "mu0_pred": pred.mu0.tolist(),
                "mu1_pred": pred.mu1.tolist(),
                "cate_pred": pred.cate.tolist(),
            },
            "wall_eval": None,
            "manski_ci_eval": None,
        }

    def _mock_scorer(
        cand_recs: dict[str, Any], base_recs: dict[str, Any], r9_recs: dict[str, Any] | None
    ) -> dict[str, Any]:
        return {
            "gates": {
                f"gate{i}": {
                    "passed": True,
                    "checks": {
                        "cand_ok": bool(cand_recs),
                        "base_ok": bool(base_recs),
                        "r9_ok": bool(r9_recs),
                    },
                }
                for i in range(1, 6)
            }
        }

    def _mock_tc_fn(study: FactualStudy, truth: Any, *, law_id: str, draw_idx: int) -> dict[str, Any]:
        return _mock_text_control(study.study_id, law_id, draw_idx)

    claim_h = mod._acquire_one_shot_execution_claim(
        run_dir, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    commitments: list[dict[str, Any]] = []
    exp_keys: set[tuple[str, str, int, str]] = set()
    by_var: dict[str, dict[str, Any]] = {"round10_unified": {}, "v35_base": {}, "round9_unified": {}}
    for variant, pred in (
        ("round10_unified", pred_strict),
        ("v35_base", pred_v35),
        ("round9_unified", pred_strict),
    ):
        is_strict = variant in mod.STRICT_V3_VARIANTS
        art = mod.save_r10_prediction_npz(
            pred,
            pred_dir,
            suite=mod.SUITE_NAME,
            variant=variant,
            law_id="mock_s3",
            draw_idx=0,
            control_kind="factual",
            study_id=st_s3.study_id,
            seed=0,
            study_input_digest=sdig,
            require_v3_strict=is_strict,
        )
        comm = mod.make_emission_commitment(
            art,
            suite=mod.SUITE_NAME,
            provenance=prov,
            claim_id=claim_h.claim_id,
            claim_nonce=claim_h.run_nonce,
            runtime_sec=1.0,
        )
        commitments.append(comm)
        exp_keys.add((variant, "mock_s3", 0, "factual"))
        rec = _mock_eval(
            law="mock_s3",
            draw_idx=0,
            control_kind="factual",
            study=st_s3,
            truth=None,
            pred=pred,
            variant=variant,
            runtime_sec=1.0,
            commit_sha=prov["git_head"],
            study_digest=sdig,
        )
        rec["prediction_artifact"] = art
        rec["claim_id"] = claim_h.claim_id
        rec["claim_nonce"] = claim_h.run_nonce
        _stamp_mock_sealed_job_prov(
            rec, prov=prov, variant=variant, law_id="mock_s3", draw_idx=0, control_kind="factual", study_digest=sdig
        )
        j_p = jobs_root / variant / "mock_s3__d0__factual.json"
        c_p = commits_dir / f"{variant}__mock_s3__d0__factual.json"
        mod._durable_atomic_write_json(j_p, rec)
        mod._durable_atomic_write_json(c_p, comm, sanitize=False)
        mod._record_completed_job_in_ledger(
            claim_h, job_path=j_p, commit_path=c_p, predictions_dir=pred_dir, comm=comm
        )
        by_var[variant]["mock_s3__d0__factual"] = rec

    comm_path = run_dir / "emission_commitments.jsonl"
    comm_path.write_text(
        "\n".join(
            json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for c in sorted(commitments, key=lambda x: x["variant"])
        )
        + "\n",
        encoding="utf-8",
    )
    comm_sha = mod._sha256_file(comm_path)
    mod._atomic_write_json(
        run_dir / "scorecard_d8_strict.json",
        _mock_scorer(by_var["round10_unified"], by_var["v35_base"], by_var["round9_unified"]),
    )
    tc_valid = [_mock_tc_fn(st_s3, None, law_id="mock_s3", draw_idx=0)]
    mod._atomic_write_json(
        run_dir / "frozen_text_controls.json",
        {
            "schema_version": mod.FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "n_note_bearing_studies": 1,
            "summary": mod.summarize_frozen_text_controls(tc_valid),
            "entries": tc_valid,
        },
    )
    now_iso = mod._utc_now_iso()
    mod._atomic_write_json(
        run_dir / "run_meta.json",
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
            "workers": 3,
            "run_start_utc": now_iso,
            "run_end_utc": now_iso,
            "calendar_wall_time_sec": 2.0,
            "sum_job_wall_time_sec": 3.0,
            "emission_commitments_sha256": comm_sha,
            "gate6_probes_sha256": None,
            "code_provenance": prov,
        },
    )
    mod._lock_one_shot_claim_for_scoring(claim_h, emission_commitments_sha256=comm_sha)
    mod._complete_one_shot_execution_claim(claim_h, emission_commitments_sha256=comm_sha)

    rep = mod.verify_sealed_run(
        run_dir,
        **_verify_mock_kw(
            comm_sha=comm_sha,
            exp_keys=exp_keys,
            reg_dir=reg_dir,
            recompute_scorecard=True,
            oracle_provider=lambda lid, di, ck: (lid, st_s3, None),
            evaluator_fn=_mock_eval,
            scorer_fn=_mock_scorer,
            text_control_fn=_mock_tc_fn,
        ),
    )
    assert rep["structural_integrity_verified"] is True
    assert rep["oracle_rescore_verified"] is True
    assert rep["full_scorecard_verified"] is True
    assert rep["dual_baseline_verified"] is True
    assert rep["external_ledger_verified"] is True
    assert rep["job_claim_identity_verified"] is True
    assert rep["oracle_rescore_full_arg_count"] == 2  # BOTH round10_unified AND round9_unified!
    assert rep["authoritative_sealed_verified"] is False
    assert "injected_test_hooks_used" in rep["authoritative_missing_requirements"]
    assert "canonical_768_roster_not_independently_verified" in rep["authoritative_missing_requirements"]

    # Caller-supplied expected_job_keys MUST NOT suppress canonical 768-job check when oracle_provider is None!
    orig_dgps = sys.modules.get("benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps")
    fake_dgps = types.ModuleType("benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps")

    class _StubLaw:
        def __init__(self, lid: str, fid: str, has_num: bool) -> None:
            self.law_id = lid
            self.family_id = fid
            self.draws = tuple(range(8))
            self.has_numeric_ablations = has_num

    stub_laws = tuple(
        _StubLaw(
            f"stub_law_{i}",
            f"f3_numeric_notes_{['bin', 'cont', 'rmst'][i]}" if i < 3 else "f1_skewed_bin",
            i < 3,
        )
        for i in range(30)
    )
    fake_dgps.get_adversarial_healthcare_r10_sealed_eval_laws = lambda: stub_laws  # type: ignore[attr-defined]
    sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps"] = fake_dgps
    try:
        with pytest.raises(ValueError, match="does not match canonical 768-job adv_r10_sealed roster"):
            mod.verify_sealed_run(
                run_dir,
                **_verify_mock_kw(
                    comm_sha=comm_sha,
                    exp_keys=exp_keys,
                    reg_dir=reg_dir,
                    recompute_scorecard=True,
                    oracle_provider=None,
                ),
            )
    finally:
        if orig_dgps is None:
            sys.modules.pop("benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps", None)
        else:
            sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps"] = orig_dgps


# ---------------------------------------------------------------------------
# 10. P1-02F Crash-Boundary 1-Unanchored-Tail Recovery + Permanent Retirement Sync
# ---------------------------------------------------------------------------


def test_p1_02f_crash_boundary_one_unanchored_tail_vs_two_tails(tmp_path: Path) -> None:
    """P1-02F: Resume cleanly tolerates at most ONE crash-boundary unanchored tail entry
    (crash between ledger append and head update), while TWO unanchored tails FAIL CLOSED!"""
    run_dir = tmp_path / "run_crash_boundary"
    reg_dir = tmp_path / "claim_reg_crash"
    prov = _mock_clean_provenance()
    claim_h = mod._acquire_one_shot_execution_claim(
        run_dir,
        provenance=prov,
        resume_interrupted_run=False,
        _claim_root_override=reg_dir,
    )
    preds_dir = run_dir / "predictions"
    jobs_dir = run_dir / "jobs" / "round10_unified"
    comms_dir = run_dir / "commitments"
    preds_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    comms_dir.mkdir(parents=True, exist_ok=True)

    def _mk_job(d_idx: int) -> tuple[Path, Path, dict[str, Any]]:
        npz_name = f"round10_unified__law_a__d{d_idx}__factual.npz"
        (preds_dir / npz_name).write_bytes(f"npz-{d_idx}".encode("utf-8"))
        jp = jobs_dir / f"law_a__d{d_idx}__factual.json"
        cp = comms_dir / f"round10_unified__law_a__d{d_idx}__factual.json"
        jp.write_text(json.dumps({"d": d_idx}), encoding="utf-8")
        cp.write_text(json.dumps({"d": d_idx}), encoding="utf-8")
        comm = {
            "variant": "round10_unified",
            "law_id": "law_a",
            "draw_idx": d_idx,
            "control_kind": "factual",
            "npz_file": npz_name,
            "bundle_sha256": f"{d_idx + 1}" * 64,
            "runtime_sec": 0.25,
        }
        return jp, cp, comm

    try:
        jp0, cp0, c0 = _mk_job(0)
        mod._record_completed_job_in_ledger(claim_h, job_path=jp0, commit_path=cp0, predictions_dir=preds_dir, comm=c0)
        head1 = json.loads(claim_h.ledger_head_path.read_text(encoding="utf-8"))

        # Append job 1 (simulating crash BEFORE ledger_head.json updated past job 0)
        jp1, cp1, c1 = _mk_job(1)
        mod._record_completed_job_in_ledger(claim_h, job_path=jp1, commit_path=cp1, predictions_dir=preds_dir, comm=c1)
        assert claim_h.ledger_path is not None

        # Strict mode (allow_one_unanchored_tail=False) MUST fail closed!
        with pytest.raises(RuntimeError, match="allowed maximum 1"):
            mod._load_completed_jobs_ledger(
                claim_h.ledger_path,
                expected_claim_id=claim_h.claim_id,
                expected_valid_run_nonces=claim_h.known_run_nonces,
                expected_count=head1["completed_jobs_count"],
                expected_ledger_sha256=head1["completed_jobs_ledger_sha256"],
                expected_ledger_size_bytes=head1["completed_jobs_ledger_size_bytes"],
                expected_chain_sha256=head1["completed_jobs_chain_sha256"],
                allow_one_unanchored_tail=False,
            )

        # Resume mode (allow_one_unanchored_tail=True) MUST recover cleanly with both jobs!
        rec_1, actual_1 = mod._load_completed_jobs_ledger(
            claim_h.ledger_path,
            expected_claim_id=claim_h.claim_id,
            expected_valid_run_nonces=claim_h.known_run_nonces,
            expected_count=head1["completed_jobs_count"],
            expected_ledger_sha256=head1["completed_jobs_ledger_sha256"],
            expected_ledger_size_bytes=head1["completed_jobs_ledger_size_bytes"],
            expected_chain_sha256=head1["completed_jobs_chain_sha256"],
            allow_one_unanchored_tail=True,
        )
        assert len(rec_1) == 2 and actual_1["completed_jobs_count"] == 2

        # Appending a SECOND unanchored tail without advancing head MUST fail closed even in resume mode!
        jp2, cp2, c2 = _mk_job(2)
        mod._record_completed_job_in_ledger(claim_h, job_path=jp2, commit_path=cp2, predictions_dir=preds_dir, comm=c2)
        with pytest.raises(RuntimeError, match="allowed maximum 2"):
            mod._load_completed_jobs_ledger(
                claim_h.ledger_path,
                expected_claim_id=claim_h.claim_id,
                expected_valid_run_nonces=claim_h.known_run_nonces,
                expected_count=head1["completed_jobs_count"],
                expected_ledger_sha256=head1["completed_jobs_ledger_sha256"],
                expected_ledger_size_bytes=head1["completed_jobs_ledger_size_bytes"],
                expected_chain_sha256=head1["completed_jobs_chain_sha256"],
                allow_one_unanchored_tail=True,
            )
    finally:
        claim_h.release()


def test_permanent_retirement_guard_blocks_after_protocol_retires(
    tmp_path: Path,
) -> None:
    """Post-M4 permanent retirement: adv_r10_sealed is permanently locked in
    RETIRED_CONSUMED_SEALED_SUITES (11/11), causing fail-closed refusal on fresh,
    resumed, and CLI execution while keeping read-only verify_sealed_run operational."""
    from scripts.swarm import run_sealed_eval as rse

    live_retired = mod._get_retired_sealed_suites(REPO_ROOT)
    assert len(live_retired) == 11
    assert mod.SUITE_NAME in live_retired
    assert mod.SUITE_NAME in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert len(rse.RETIRED_CONSUMED_SEALED_SUITES) == 11
    assert rse.ACTIVE_FRESH_SEALED_SUITES == frozenset()
    assert rse.ACTIVE_SUITE_SPECS == {}

    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.run_r10_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
        )
    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.run_r10_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal=True,
            resume_interrupted_run=True,
            expected_git_head=_MOCK_HEAD,
        )
    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.main(
            [
                "--confirm-sealed-unseal",
                "--expected-git-head",
                _MOCK_HEAD,
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )

    # Read-only historical verification stays operational after permanent retirement!
    run_dir = tmp_path / "retired_verify_ok"
    exp_keys, comm_sha, reg_dir, _claim_sha = _populate_mock_sealed_run(run_dir)
    rep = mod.verify_sealed_run(
        run_dir,
        **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_dir),
    )
    assert rep["structural_integrity_verified"] is True


# ---------------------------------------------------------------------------
# 10. M1 Internal Audit #1 Regressions (AUD10-M1-P1-01, P2-02, P2-03)
# ---------------------------------------------------------------------------


def test_aud10_m1_p1_01_resume_adopts_unrecorded_prior_nonce_before_fresh_jobs(
    tmp_path: Path,
) -> None:
    """AUD10-M1-P1-01: Unrecorded nonce_1 checkpoints are adopted & ledgered BEFORE fresh nonce_2 jobs run."""
    run_dir = tmp_path / "run_resume_order"
    reg_dir = tmp_path / "claim_reg_resume_order"
    prov = _mock_clean_provenance()

    # Run 1 (nonce_1): acquire claim, write unrecorded checkpoint for job 0, then crash (interrupted)
    h1 = mod._acquire_one_shot_execution_claim(
        run_dir,
        provenance=prov,
        resume_interrupted_run=False,
        _claim_root_override=reg_dir,
    )
    nonce_1 = h1.run_nonce
    claim_id = h1.claim_id
    preds_dir = run_dir / "predictions"
    jobs_dir = run_dir / "jobs" / "round10_unified"
    comms_dir = run_dir / "commitments"
    preds_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    comms_dir.mkdir(parents=True, exist_ok=True)

    npz0_name = "round10_unified__law_a__d0__factual.npz"
    npz0_p = preds_dir / npz0_name
    npz0_p.write_bytes(b"npz-job-0-nonce1")
    npz0_sha = mod._sha256_file(npz0_p)
    jp0 = jobs_dir / "law_a__d0__factual.json"
    cp0 = comms_dir / "round10_unified__law_a__d0__factual.json"
    study_dig_0 = "1" * 64
    job0 = {
        "status": "ok",
        "variant": "round10_unified",
        "law_id": "law_a",
        "draw_idx": 0,
        "control_kind": "factual",
        "commit_sha": _MOCK_HEAD,
        "study_input_digest": study_dig_0,
        "claim_id": claim_id,
        "claim_nonce": nonce_1,
    }
    comm0 = {
        "variant": "round10_unified",
        "law_id": "law_a",
        "draw_idx": 0,
        "control_kind": "factual",
        "study_input_digest": study_dig_0,
        "git_head": _MOCK_HEAD,
        "worktree_content_sha256": prov["worktree_content_sha256"],
        "npz_file": npz0_name,
        "npz_file_sha256": npz0_sha,
        "bundle_sha256": "a" * 64,
        "runtime_sec": 0.4,
        "claim_id": claim_id,
        "claim_nonce": nonce_1,
    }
    jp0.write_text(json.dumps(job0), encoding="utf-8")
    cp0.write_text(json.dumps(comm0), encoding="utf-8")
    mod._mark_one_shot_claim_interrupted(h1, reason="simulated_crash_before_ledger_append")
    h1.release()

    # Run 2 (nonce_2): resume; adopt unrecorded nonce_1 checkpoint synchronously BEFORE fresh job 1 runs
    h2 = mod._acquire_one_shot_execution_claim(
        run_dir,
        provenance=prov,
        resume_interrupted_run=True,
        _claim_root_override=reg_dir,
    )
    try:
        nonce_2 = h2.run_nonce
        assert h2.known_run_nonces == [nonce_1, nonce_2]
        ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        tasks = [
            {
                "variant": "round10_unified",
                "law_id": "law_a",
                "draw_idx": 0,
                "control_kind": "factual",
                "job_path": str(jp0),
                "commit_path": str(cp0),
            },
            {
                "variant": "round10_unified",
                "law_id": "law_a",
                "draw_idx": 1,
                "control_kind": "factual",
                "job_path": str(jobs_dir / "law_a__d1__factual.json"),
                "commit_path": str(comms_dir / "round10_unified__law_a__d1__factual.json"),
            },
        ]
        remaining, adopted, n_adopted, adopted_wall = mod._adopt_unrecorded_prior_checkpoints(
            tasks,
            claim_handle=h2,
            ext_ledger=ext_ledger,
            predictions_dir=preds_dir,
            provenance=prov,
            study_digest_resolver=lambda lid, di, ck: study_dig_0 if di == 0 else "2" * 64,
        )
        assert n_adopted == 1
        assert abs(adopted_wall - 0.4) < 1e-12
        assert ("round10_unified", "law_a", 0, "factual") in adopted
        assert ("round10_unified", "law_a", 0, "factual") in ext_ledger
        assert len(remaining) == 1 and remaining[0]["draw_idx"] == 1

        # Now fresh job 1 finishes under nonce_2 and appends cleanly after nonce_1!
        npz1_name = "round10_unified__law_a__d1__factual.npz"
        (preds_dir / npz1_name).write_bytes(b"npz-job-1-nonce2")
        jp1 = Path(remaining[0]["job_path"])
        cp1 = Path(remaining[0]["commit_path"])
        jp1.write_text(json.dumps({"status": "ok", "claim_id": claim_id, "claim_nonce": nonce_2}), encoding="utf-8")
        comm1 = {
            "variant": "round10_unified",
            "law_id": "law_a",
            "draw_idx": 1,
            "control_kind": "factual",
            "npz_file": npz1_name,
            "bundle_sha256": "b" * 64,
            "runtime_sec": 0.5,
            "claim_id": claim_id,
            "claim_nonce": nonce_2,
        }
        cp1.write_text(json.dumps(comm1), encoding="utf-8")
        mod._record_completed_job_in_ledger(h2, job_path=jp1, commit_path=cp1, predictions_dir=preds_dir, comm=comm1)

        # Ledger MUST load strictly with monotonic nonces [nonce_1, nonce_2]!
        assert h2.ledger_path is not None
        loaded, _ = mod._load_completed_jobs_ledger(
            h2.ledger_path,
            expected_claim_id=claim_id,
            expected_valid_run_nonces=h2.known_run_nonces,
            expected_count=h2.completed_jobs_count,
            expected_ledger_sha256=h2.ledger_sha256,
            expected_ledger_size_bytes=h2.ledger_size_bytes,
            expected_chain_sha256=h2.ledger_chain_sha256,
            allow_one_unanchored_tail=False,
        )
        assert len(loaded) == 2
        assert loaded[("round10_unified", "law_a", 0, "factual")]["run_nonce"] == nonce_1
        assert loaded[("round10_unified", "law_a", 1, "factual")]["run_nonce"] == nonce_2

        # Attempting an out-of-order nonce_1 append after nonce_2 MUST fail closed!
        with pytest.raises(RuntimeError, match="non-monotonic run_nonce"):
            mod._record_completed_job_in_ledger(
                h2,
                job_path=jp0,
                commit_path=cp0,
                predictions_dir=preds_dir,
                comm=dict(comm0, draw_idx=2),
            )
    finally:
        h2.release()


def test_aud10_m1_p2_02_and_p2_03_ledger_head_commitments_tok_prov_and_claim_flag(
    tmp_path: Path,
) -> None:
    """AUD10-M1-P2-02 & P2-03: Strict ledger_head metadata, commitments dir, tokenizer_provenance, & claim flag."""
    # (1) AUD10-M1-P2-02: Tampering ledger_head metadata fails verify_sealed_run!
    for field_name, bad_val, err_pat in (
        ("schema_version", "wrong_schema_v99", "Invalid ledger_head schema_version"),
        ("suite", "wrong_suite", "suite/claim_id mismatch"),
        ("run_nonce", "f" * 32, "ledger_head run_nonce"),
        ("updated_utc", "2026-01-01 00:00:00+00:00", "RFC-3339"),
    ):
        run_d = tmp_path / f"run_lh_{field_name}"
        reg_d = tmp_path / f"reg_lh_{field_name}"
        exp_keys, comm_sha, reg_out, _ = _populate_mock_sealed_run(run_d, claim_reg=reg_d)
        _, head_p = mod._suite_ledger_paths(reg_out)
        head_obj = json.loads(head_p.read_text(encoding="utf-8"))
        head_obj[field_name] = bad_val
        head_p.write_text(json.dumps(head_obj), encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            mod.verify_sealed_run(
                run_d,
                **_verify_mock_kw(comm_sha=comm_sha, exp_keys=exp_keys, reg_dir=reg_out),
            )

    # (2) AUD10-M1-P2-03b: Deleting commitments/*.json when external ledger is authenticated MUST fail!
    run_c = tmp_path / "run_missing_commit_json"
    reg_c = tmp_path / "reg_missing_commit_json"
    exp_keys_c, comm_sha_c, reg_out_c, _ = _populate_mock_sealed_run(run_c, claim_reg=reg_c)
    first_comm = next((run_c / "commitments").glob("*.json"))
    first_comm.unlink()
    with pytest.raises(ValueError, match="Missing required individual commitment JSON"):
        mod.verify_sealed_run(
            run_c,
            **_verify_mock_kw(comm_sha=comm_sha_c, exp_keys=exp_keys_c, reg_dir=reg_out_c),
        )

    # (3) AUD10-M1-P2-03c: Omitting tokenizer_provenance on note-bearing entry MUST fail even with recompute_scorecard=False!
    run_tp = tmp_path / "run_missing_tok_prov"
    reg_tp = tmp_path / "reg_missing_tok_prov"
    exp_keys_tp, comm_sha_tp, reg_out_tp, _ = _populate_mock_sealed_run(run_tp, claim_reg=reg_tp)
    tc_p = run_tp / "frozen_text_controls.json"
    tc_doc = json.loads(tc_p.read_text(encoding="utf-8"))
    del tc_doc["entries"][0]["tokenizer_surface_controls"]["tokenizer_provenance"]
    tc_p.write_text(json.dumps(tc_doc), encoding="utf-8")
    # Also update run_meta & claim's text_controls_sha256 so we isolate the structural tokenizer_provenance guard
    new_tc_sha = mod._sha256_file(tc_p)
    meta_p = run_tp / "run_meta.json"
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_obj["text_controls_sha256"] = new_tc_sha
    meta_p.write_text(json.dumps(meta_obj, indent=2, sort_keys=True), encoding="utf-8")
    new_meta_sha = mod._sha256_file(meta_p)
    for cp in (run_tp / mod.ONE_SHOT_CLAIM_FILENAME, mod._suite_claim_paths(reg_out_tp)[0]):
        cd = json.loads(cp.read_text(encoding="utf-8"))
        cd["text_controls_sha256"] = new_tc_sha
        cd["run_meta_sha256"] = new_meta_sha
        cp.write_text(json.dumps(cd, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required tokenizer_provenance"):
        mod.verify_sealed_run(
            run_tp,
            **_verify_mock_kw(comm_sha=comm_sha_tp, exp_keys=exp_keys_tp, reg_dir=reg_out_tp),
        )

    # (4) AUD10-M1-P2-03a: When one-shot claim receipt is absent, job_claim_identity_verified MUST be False!
    run_nc = tmp_path / "run_no_claim"
    reg_nc = tmp_path / "reg_no_claim"
    exp_keys_nc, comm_sha_nc, reg_out_nc, _ = _populate_mock_sealed_run(run_nc, claim_reg=reg_nc)
    (run_nc / mod.ONE_SHOT_CLAIM_FILENAME).unlink()
    rep_nc = mod.verify_sealed_run(
        run_nc,
        **_verify_mock_kw(comm_sha=comm_sha_nc, exp_keys=exp_keys_nc, reg_dir=reg_out_nc),
    )
    assert rep_nc["one_shot_claim_verified"] is False
    assert rep_nc["job_claim_identity_verified"] is False
    assert rep_nc["authoritative_sealed_verified"] is False
    # P1-07: Without oracle rescoring (recompute_scorecard=False), n_jobs_scored MUST be 0 (not len(commitments)!)
    assert rep_nc["n_jobs_committed"] == len(exp_keys_nc)
    assert rep_nc["n_jobs_validated"] == len(exp_keys_nc)
    assert rep_nc["n_jobs_oracle_rescored"] == 0
    assert rep_nc["n_jobs_scored"] == 0


# ---------------------------------------------------------------------------
# 11. External Astra M1b Re-Audit #1b Regressions (P0-03, P1-06, P1-07, M1b-03, P2 #3)
# ---------------------------------------------------------------------------


def test_astra_m1c_m1b_03_crash_safe_nonce_turnover_and_p2_03_ledger_head_hardening(
    tmp_path: Path,
) -> None:
    """M1b-03 & P2 #3: Recover cleanly across EVERY durable write boundary during resume,
    and reject extra fields or claim-predating timestamps in ledger_head.json on BOTH resume & verification!"""
    prov = _mock_clean_provenance()

    # (1) M1b-03 Boundary 1 (Astra's exact repro): interrupt IMMEDIATELY AFTER writing new ledger_head
    # and BEFORE replacing claim_path -> second resume MUST succeed cleanly without nonce-mismatch deadlock!
    run_b1 = tmp_path / "run_b1"
    reg_b1 = tmp_path / "reg_b1"
    h1 = mod._acquire_one_shot_execution_claim(run_b1, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b1)
    n1 = h1.run_nonce
    mod._mark_one_shot_claim_interrupted(h1, reason="crash_before_resume")
    h1.release()

    # Simulate aborted resume that wrote new ledger_head with n_aborted, then crashed before replacing claim_path!
    claim_p, _ = mod._suite_claim_paths(reg_b1)
    _, head_p = mod._suite_ledger_paths(reg_b1)
    head_doc = json.loads(head_p.read_text(encoding="utf-8"))
    aborted_nonce = "d" * 32
    head_doc["run_nonce"] = aborted_nonce
    head_doc["known_run_nonces"] = [n1, aborted_nonce]
    head_doc["updated_utc"] = mod._utc_now_iso()
    head_p.write_text(json.dumps(head_doc, indent=2, sort_keys=True), encoding="utf-8")

    # Second resume MUST idempotently adopt pending aborted_nonce so known_run_nonces validates 1-to-1!
    h2 = mod._acquire_one_shot_execution_claim(run_b1, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_b1)
    try:
        assert len(h2.known_run_nonces) == 2
        assert h2.known_run_nonces == [n1, aborted_nonce]
        assert h2.run_nonce == aborted_nonce
        claim_after = json.loads(claim_p.read_text(encoding="utf-8"))
        assert claim_after["known_run_nonces"] == h2.known_run_nonces
        assert claim_after["recovery_history"][-1]["adopted_pending_turnover_nonce"] == aborted_nonce
        assert mod._validate_known_run_nonces_for_claim(claim_after) == [n1, aborted_nonce]
    finally:
        h2.release()

    # (2) M1b-03 Boundary 2: crash right AFTER claim_path & ledger_head replaced, BEFORE mirror_path replaced!
    run_b2 = tmp_path / "run_b2"
    reg_b2 = tmp_path / "reg_b2"
    hb2 = mod._acquire_one_shot_execution_claim(run_b2, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b2)
    nb1 = hb2.run_nonce
    mod._mark_one_shot_claim_interrupted(hb2, reason="crash_1")
    hb2.release()
    mirror_p2 = run_b2 / mod.ONE_SHOT_CLAIM_FILENAME
    mirror_before = mirror_p2.read_text(encoding="utf-8")
    hb2_res = mod._acquire_one_shot_execution_claim(run_b2, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_b2)
    nb2 = hb2_res.run_nonce
    mod._mark_one_shot_claim_interrupted(hb2_res, reason="crash_before_mirror")
    hb2_res.release()
    # Revert mirror to pre-turnover snapshot to simulate crash between claim write and mirror write
    mirror_p2.write_text(mirror_before, encoding="utf-8")
    hb2_ok = mod._acquire_one_shot_execution_claim(run_b2, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_b2)
    try:
        assert hb2_ok.known_run_nonces[:2] == [nb1, nb2]
        assert len(hb2_ok.known_run_nonces) == 3
    finally:
        hb2_ok.release()

    # (3) Fail closed on unknown state: >1 nonce jump OR unrelated nonce in ledger_head!
    run_bad = tmp_path / "run_bad_jump"
    reg_bad = tmp_path / "reg_bad_jump"
    hbad = mod._acquire_one_shot_execution_claim(run_bad, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_bad)
    nbad1 = hbad.run_nonce
    mod._mark_one_shot_claim_interrupted(hbad, reason="crash")
    hbad.release()
    _, head_bad_p = mod._suite_ledger_paths(reg_bad)
    hd_bad = json.loads(head_bad_p.read_text(encoding="utf-8"))
    hd_bad["known_run_nonces"] = [nbad1, "e" * 32, "f" * 32]
    hd_bad["run_nonce"] = "f" * 32
    head_bad_p.write_text(json.dumps(hd_bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagrees with claim"):
        mod._acquire_one_shot_execution_claim(run_bad, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_bad)

    # (4) P2 #3: Extra unknown field in ledger_head.json rejected on BOTH completed verification AND resume!
    run_ex = tmp_path / "run_extra_lh"
    reg_ex = tmp_path / "reg_extra_lh"
    exp_k_ex, comm_sha_ex, reg_out_ex, _ = _populate_mock_sealed_run(run_ex, claim_reg=reg_ex)
    _, head_ex_p = mod._suite_ledger_paths(reg_out_ex)
    hd_ex = json.loads(head_ex_p.read_text(encoding="utf-8"))
    hd_ex["unexpected_field"] = "tamper"
    head_ex_p.write_text(json.dumps(hd_ex), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected extra field"):
        mod.verify_sealed_run(run_ex, **_verify_mock_kw(comm_sha=comm_sha_ex, exp_keys=exp_k_ex, reg_dir=reg_out_ex))

    # (5) P2 #3: Extra field AND syntactically valid timestamp predating claim.claimed_utc rejected on RESUME!
    for tamper_kind, err_pat in (
        ("extra_field", "unexpected extra field"),
        ("predates_claim", "precedes claim.claimed_utc"),
    ):
        run_r = tmp_path / f"run_res_{tamper_kind}"
        reg_r = tmp_path / f"reg_res_{tamper_kind}"
        hr = mod._acquire_one_shot_execution_claim(run_r, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_r)
        mod._mark_one_shot_claim_interrupted(hr, reason="crash")
        hr.release()
        _, hp = mod._suite_ledger_paths(reg_r)
        hd = json.loads(hp.read_text(encoding="utf-8"))
        if tamper_kind == "extra_field":
            hd["rogue_key"] = 123
        else:
            hd["updated_utc"] = "1999-01-01T00:00:00.000000+00:00"
        hp.write_text(json.dumps(hd), encoding="utf-8")
        with pytest.raises(RuntimeError, match=err_pat):
            mod._acquire_one_shot_execution_claim(run_r, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_r)


def test_astra_m1c_p1_06_structural_prefix_verification_and_p1_07_exception_accounting(
    tmp_path: Path,
) -> None:
    """P1-06 & P1-07: Structural mode verifies capture-shift prefix .npz files, and verify errors emit accounting!"""
    # (1) P1-07: Verification exception carries structured accounting via SealedVerificationError (subclass of ValueError)
    run_err = tmp_path / "run_err_acct"
    reg_err = tmp_path / "reg_err_acct"
    exp_keys_e, comm_sha_e, reg_out_e, _ = _populate_mock_sealed_run(run_err, claim_reg=reg_err)
    meta_p = run_err / "run_meta.json"
    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_obj["n_errors"] = 2
    meta_p.write_text(json.dumps(meta_obj, indent=2, sort_keys=True), encoding="utf-8")
    out_rep_p = tmp_path / "fail_report.json"
    with pytest.raises(mod.SealedVerificationError) as exc_info:
        mod.verify_sealed_run(
            run_err,
            **_verify_mock_kw(comm_sha=comm_sha_e, exp_keys=exp_keys_e, reg_dir=reg_out_e),
            report_out=out_rep_p,
        )
    assert isinstance(exc_info.value, ValueError)
    acct = exc_info.value.accounting
    assert acct["verification_failed"] is True
    assert acct["submitted_run_meta_n_errors"] == 2
    assert acct["n_errors"] == 0
    assert acct["metadata_invalid"] is True
    assert acct["n_jobs_expected"] == len(exp_keys_e)
    assert out_rep_p.is_file()
    disk_fail = json.loads(out_rep_p.read_text(encoding="utf-8"))
    assert disk_fail["submitted_run_meta_n_errors"] == 2 and disk_fail["n_errors"] == 0 and disk_fail["verification_failed"] is True

    # (2) P1-06: Structural mode (recompute_scorecard=False) verifies capture-shift prefix .npz files!
    run_cs = tmp_path / "run_cap_shift_struct"
    reg_cs = tmp_path / "reg_cap_shift_struct"
    exp_keys_cs, comm_sha_cs, reg_out_cs, _ = _populate_mock_sealed_run(run_cs, claim_reg=reg_cs)
    # Pick a RELEASED (non-abstained) round10_unified factual job from the mock archive
    r10_key = None
    for ck in sorted(exp_keys_cs):
        if ck[0] == "round10_unified" and ck[3] == "factual":
            jp_cand = run_cs / "jobs" / "round10_unified" / f"{ck[1]}__d{ck[2]}__{ck[3]}.json"
            if json.loads(jp_cand.read_text(encoding="utf-8")).get("decision", {}).get("abstained") is False:
                r10_key = ck
                break
    assert r10_key is not None
    _, lid_cs, di_cs, ck_cs = r10_key
    job_p = run_cs / "jobs" / "round10_unified" / f"{lid_cs}__d{di_cs}__{ck_cs}.json"
    job_doc = json.loads(job_p.read_text(encoding="utf-8"))
    comm_p = run_cs / "commitments" / f"round10_unified__{lid_cs}__d{di_cs}__{ck_cs}.json"
    comm_doc = json.loads(comm_p.read_text(encoding="utf-8"))
    full_npz_p = run_cs / "predictions" / str(comm_doc["npz_file"])
    pred_full, _, _ = mod.load_r10_prediction_npz(full_npz_p)

    # Create a matching valid 2-row prefix prediction NPZ (full n_q=4 -> k_prefix=2)
    k_pref = max(1, int(comm_doc["n_q"]) // 2)
    st_full = str(job_doc.get("validation", {}).get("state") or "S3")
    extra_pref = _mock_strict_extra(state=st_full, n_q=k_pref, outcome_type=str(job_doc["outcome_type"]))
    extra_pref["capture_state_shift"]["unseen_modality_capture_query_mask"] = list(
        pred_full.extra["capture_state_shift"]["unseen_modality_capture_query_mask"][:k_pref]
    )
    extra_pref["unseen_modality_capture_query_mask"] = list(
        pred_full.extra["capture_state_shift"]["unseen_modality_capture_query_mask"][:k_pref]
    )
    pred_pref = CausalPrediction(
        ate=float(pred_full.ate),
        ate_se=float(pred_full.ate_se),
        ate_ci_low=float(pred_full.ate_ci_low),
        ate_ci_high=float(pred_full.ate_ci_high),
        cate=np.asarray(pred_full.cate[:k_pref], dtype=np.float64),
        mu0=np.asarray(pred_full.mu0[:k_pref], dtype=np.float64),
        mu1=np.asarray(pred_full.mu1[:k_pref], dtype=np.float64),
        propensity_q=(
            np.asarray(pred_full.propensity_q[:k_pref], dtype=np.float64)
            if pred_full.propensity_q is not None
            else None
        ),
        extra=extra_pref,
    )
    pref_dir = run_cs / "batch_indep_predictions"
    pref_dig = "7" * 64
    pref_art = mod.save_r10_prediction_npz(
        pred_pref,
        pref_dir,
        suite=mod.SUITE_NAME,
        variant="round10_unified",
        law_id=lid_cs,
        draw_idx=di_cs,
        control_kind="capture_shift_prefix",
        study_id=str(comm_doc["study_id"]),
        seed=mod.EXPECTED_SEED,
        study_input_digest=pref_dig,
        require_v3_strict=True,
    )
    # Attach capture_shift_batch_indep to job JSON & verify structural check directly AND via verify_sealed_run!
    bi_ok = dev_adj._evaluate_capture_shift_batch_independence(
        pred_full,
        pred_pref,
        k_prefix=k_pref,
        full_study_input_digest=str(comm_doc["study_input_digest"]),
        prefix_study_input_digest=pref_dig,
    )
    bi_ok["prefix_artifact"] = pref_art
    job_doc["oracle"]["has_unseen_capture_shift"] = True
    job_doc["capture_shift_batch_indep"] = bi_ok
    stale_ckpt_sha = str(job_doc["checkpoint_config_sha256"])
    _stamp_mock_sealed_job_prov(
        job_doc,
        prov=_mock_clean_provenance(),
        variant="round10_unified",
        law_id=lid_cs,
        draw_idx=di_cs,
        control_kind="factual",
        study_digest=str(comm_doc["study_input_digest"]),
        prefix_digest=pref_dig,
    )
    job_p.write_text(json.dumps(job_doc, indent=2, sort_keys=True), encoding="utf-8")

    # Remove claim receipt so we exercise verify_sealed_run(recompute_scorecard=False) directly on the updated job!
    (run_cs / mod.ONE_SHOT_CLAIM_FILENAME).unlink()
    rep_struct_ok = mod.verify_sealed_run(
        run_cs,
        **_verify_mock_kw(comm_sha=comm_sha_cs, exp_keys=exp_keys_cs, reg_dir=reg_out_cs),
    )
    assert rep_struct_ok["structural_integrity_verified"] is True

    # AUD10-M1E-P2-02: Restoring stale pre-prefix checkpoint_config_sha256 MUST fail structural-only verification!
    rebuilt_ckpt_sha = str(job_doc["checkpoint_config_sha256"])
    assert stale_ckpt_sha != rebuilt_ckpt_sha
    job_doc["checkpoint_config_sha256"] = stale_ckpt_sha
    job_p.write_text(json.dumps(job_doc, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="checkpoint_config_sha256 mismatch"):
        mod.verify_sealed_run(
            run_cs,
            **_verify_mock_kw(comm_sha=comm_sha_cs, exp_keys=exp_keys_cs, reg_dir=reg_out_cs),
        )
    job_doc["checkpoint_config_sha256"] = rebuilt_ckpt_sha
    job_p.write_text(json.dumps(job_doc, indent=2, sort_keys=True), encoding="utf-8")

    # Altered prefix NPZ fails verify_sealed_run(recompute_scorecard=False) immediately!
    pref_npz_path = pref_dir / str(pref_art["npz_file"])
    orig_bytes = pref_npz_path.read_bytes()
    pref_npz_path.write_bytes(orig_bytes + b"X")
    with pytest.raises(mod.SealedVerificationError, match="SHA-256 tamper"):
        mod.verify_sealed_run(
            run_cs,
            **_verify_mock_kw(comm_sha=comm_sha_cs, exp_keys=exp_keys_cs, reg_dir=reg_out_cs),
        )

    # Missing prefix NPZ fails verify_sealed_run(recompute_scorecard=False) immediately!
    pref_npz_path.unlink()
    with pytest.raises(mod.SealedVerificationError, match="Missing capture-shift prefix NPZ"):
        mod.verify_sealed_run(
            run_cs,
            **_verify_mock_kw(comm_sha=comm_sha_cs, exp_keys=exp_keys_cs, reg_dir=reg_out_cs),
        )

    # (3) P0-03: Baseline config provenance mismatch fails verify_clean_frozen_provenance!
    bad_prov = _mock_clean_provenance()
    bad_prov["baseline_config_provenance"]["round9_unified_default_config_sha256"] = "0" * 64
    ok_bp, msg_bp = mod.verify_clean_frozen_provenance(
        bad_prov,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_bp is False and "round9_unified_default_config_sha256" in msg_bp
    # AUD10-M1M-P1-01: round10_unified_default_config_sha256 tampering MUST also fail closed!
    bad_prov_r10 = _mock_clean_provenance()
    bad_prov_r10["baseline_config_provenance"]["round10_unified_default_config_sha256"] = "0" * 64
    ok_r10p, msg_r10p = mod.verify_clean_frozen_provenance(
        bad_prov_r10,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_r10p is False and "round10_unified_default_config_sha256" in msg_r10p


# ---------------------------------------------------------------------------
# 12. External Astra M1c Re-Audit #1c Regressions (M1d: M1b-03 9/9 Matrix, P0-03, P1-07)
# ---------------------------------------------------------------------------


def _complete_synthetic_three_variant_from_handle(
    root: Path,
    handle: mod._OneShotClaimHandle,
    prov: dict[str, Any],
) -> tuple[
    set[tuple[str, str, int, str]],
    str,
    str,
    dict[tuple[str, int, str], tuple[Any, FactualStudy, Any]],
]:
    """Complete a minimal 3-variant sealed archive on an already-acquired (or recovered) claim handle."""
    pred_dir = root / "predictions"
    jobs_root = root / "jobs"
    commits_dir = root / "commitments"
    law_id, draw_idx, ctrl = "mock_law_rec", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    expected_keys: set[tuple[str, str, int, str]] = set()
    commitments: list[dict[str, Any]] = []
    for variant in ("round10_unified", "v35_base", "round9_unified"):
        is_strict = variant in mod.STRICT_V3_VARIANTS
        pred = _mock_pred("S3") if is_strict else CausalPrediction(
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
        art = mod.save_r10_prediction_npz(
            pred,
            pred_dir,
            suite=mod.SUITE_NAME,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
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
            runtime_sec=1.0,
        )
        commitments.append(comm)
        expected_keys.add((variant, law_id, draw_idx, ctrl))
        job_key = f"{law_id}__d{draw_idx}__{ctrl}"
        rec = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "control_kind": ctrl,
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
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred.ate),
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred.mu0.tolist(),
                "mu1_pred": pred.mu1.tolist(),
                "cate_pred": pred.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
            "prediction_artifact": art,
        }
        _stamp_mock_sealed_job_prov(
            rec, prov=prov, variant=variant, law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig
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
        for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
    ]
    comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
    comm_sha = mod._sha256_file(comm_path)

    now_iso = mod._utc_now_iso()
    run_meta = {
        "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
        "suite": mod.SUITE_NAME,
        "blind_sealed_status": "ACTIVE",
        "seed": 0,
        "n_laws": 1,
        "n_draws": 1,
        "n_jobs_expected": 3,
        "n_jobs_committed": 3,
        "n_resumed": 0,
        "n_errors": 0,
        "workers": 1,
        "run_start_utc": now_iso,
        "run_end_utc": now_iso,
        "calendar_wall_time_sec": 0.1,
        "sum_job_wall_time_sec": 3.0,
        "emission_commitments_sha256": comm_sha,
        "code_provenance": prov,
    }
    meta_p = root / "run_meta.json"
    mod._durable_atomic_write_json(meta_p, run_meta)
    meta_sha = mod._sha256_file(meta_p)

    mod._lock_one_shot_claim_for_scoring(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=None,
        gate6_probes_sha256=None,
    )
    sc_stub = {
        "suite": mod.SUITE_NAME,
        "generated_utc": now_iso,
        "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
    }
    sc_p = root / "scorecard_d8_strict.json"
    mod._durable_atomic_write_json(sc_p, sc_stub)
    sc_sha = mod._sha256_file(sc_p)
    claim_sha = mod._complete_one_shot_execution_claim(
        handle,
        emission_commitments_sha256=comm_sha,
        run_meta_sha256=meta_sha,
        text_controls_sha256=None,
        gate6_probes_sha256=None,
        scorecard_sha256=sc_sha,
    )
    handle.release()
    return expected_keys, comm_sha, claim_sha, {(law_id, draw_idx, ctrl): (types.SimpleNamespace(law_id=law_id), study, None)}


def _make_mock_rescore_hooks(
    oracle_map: dict[tuple[str, int, str], tuple[Any, FactualStudy, Any]],
    *,
    ate_bump_variant: str | None = None,
    scorecard_mismatch: bool = False,
) -> dict[str, Any]:
    def _oracle_provider(lid: str, di: int, ctrl_k: str) -> tuple[Any, FactualStudy, Any]:
        return oracle_map[(lid, di, ctrl_k)]

    def _eval_fn(
        *,
        law: Any,
        draw_idx: int,
        control_kind: str,
        study: FactualStudy,
        truth: Any,
        pred: CausalPrediction,
        variant: str,
        runtime_sec: float,
        commit_sha: str,
        study_digest: str,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        ate_val = float(pred.ate) + (0.1 if (ate_bump_variant is not None and variant == ate_bump_variant) else 0.0)
        return {
            "job_key": f"{law.law_id}__d{draw_idx}__{control_kind}",
            "status": "ok",
            "variant": variant,
            "commit_sha": commit_sha,
            "study_input_digest": study_digest,
            "runtime_sec": runtime_sec,
            "law_id": law.law_id,
            "draw_idx": draw_idx,
            "control_kind": control_kind,
            "outcome_type": "binary",
            "oracle": {"horizon": None},
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(
                    pred.digest(study.study_id, variant, version=("v3" if is_strict else "v1"), strict=is_strict)
                ),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": ate_val,
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred.mu0.tolist(),
                "mu1_pred": pred.mu1.tolist(),
                "cate_pred": pred.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }

    def _scorer_fn(c_all: Any, b_all: Any, r9_all: Any = None) -> dict[str, Any]:
        return {
            "suite": mod.SUITE_NAME,
            "generated_utc": mod._utc_now_iso(),
            "gates": {
                f"gate{i}": {"passed": (False if (scorecard_mismatch and i == 1) else True), "checks": {}}
                for i in range(1, 6)
            },
        }

    return {
        "oracle_provider": _oracle_provider,
        "evaluator_fn": _eval_fn,
        "scorer_fn": _scorer_fn,
    }


def test_astra_m1d_m1b_03_all_9_two_interruption_pairs_and_completion_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1b-03 (M1d): Exercise ALL 9 ordered pairs of consecutive resume interruptions
    `{after_head, after_claim, after_mirror} x {after_head, after_claim, after_mirror}` through
    immediate validation, synthetic 3-variant completion, AND BOTH structural & full `verify_sealed_run`!"""
    prov = _mock_clean_provenance()
    orig_write = mod._durable_atomic_write_json

    def _run_interrupted_resume(
        run_d: Path, reg_d: Path, crash_target: str
    ) -> None:
        claim_p, _ = mod._suite_claim_paths(reg_d)
        _, head_p = mod._suite_ledger_paths(reg_d)
        mirror_p = run_d / mod.ONE_SHOT_CLAIM_FILENAME
        target_p = {"head": head_p, "claim": claim_p, "mirror": mirror_p}[crash_target].resolve()
        saw_head = False

        def _crash_after_target(path: Path, payload: Any, *, sanitize: bool = True) -> None:
            nonlocal saw_head
            orig_write(path, payload, sanitize=sanitize)
            p_res = Path(path).resolve()
            if p_res == head_p.resolve():
                saw_head = True
            # For crash_target='mirror', trigger on the turnover mirror write (after head), or on repair write!
            if p_res == target_p and (crash_target != "mirror" or saw_head):
                raise RuntimeError(f"injected_crash_after_{crash_target}")

        monkeypatch.setattr(mod, "_durable_atomic_write_json", _crash_after_target)
        try:
            with pytest.raises(RuntimeError, match=f"injected_crash_after_{crash_target}"):
                mod._acquire_one_shot_execution_claim(
                    run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
                )
        finally:
            monkeypatch.setattr(mod, "_durable_atomic_write_json", orig_write)
        # Simulate dead prior owner on claim if status became in_progress after a claim crash
        c_doc = json.loads(claim_p.read_text(encoding="utf-8"))
        if c_doc.get("status") == "in_progress":
            c_doc["pid"] = 999999999
            orig_write(claim_p, c_doc, sanitize=False)
            if crash_target == "mirror":
                orig_write(mirror_p, c_doc, sanitize=False)

    for first_pt in ("head", "claim", "mirror"):
        for second_pt in ("head", "claim", "mirror"):
            run_d = tmp_path / f"pair_{first_pt}_{second_pt}"
            reg_d = tmp_path / f"reg_{first_pt}_{second_pt}"
            h0 = mod._acquire_one_shot_execution_claim(
                run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
            )
            mod._mark_one_shot_claim_interrupted(h0, reason="initial_crash")
            h0.release()

            # Inject TWO consecutive resume interruptions!
            _run_interrupted_resume(run_d, reg_d, first_pt)
            _run_interrupted_resume(run_d, reg_d, second_pt)

            # Third resume MUST recover cleanly, validate immediately, complete 3-variant archive, & pass BOTH verifiers!
            h_ok = mod._acquire_one_shot_execution_claim(
                run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
            )
            claim_p, _ = mod._suite_claim_paths(reg_d)
            claim_doc = json.loads(claim_p.read_text(encoding="utf-8"))
            assert mod._validate_known_run_nonces_for_claim(claim_doc) == h_ok.known_run_nonces

            exp_keys, comm_sha, claim_sha, oracle_map = _complete_synthetic_three_variant_from_handle(
                run_d, h_ok, prov
            )
            hooks = _make_mock_rescore_hooks(oracle_map)
            kw_common = dict(
                expected_git_head=_MOCK_HEAD,
                expected_manifest_sha256=_MOCK_MANIFEST,
                expected_generator_sha256=_MOCK_GENERATOR,
                expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
                expected_commitments_sha256=comm_sha,
                expected_claim_sha256=claim_sha,
                expected_job_keys=exp_keys,
                expected_total_jobs=3,
                require_text_controls=False,
                _claim_root_override=reg_d,
            )
            rep_struct = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_common)
            assert rep_struct["structural_integrity_verified"] is True
            assert rep_struct["one_shot_claim_verified"] is True
            assert rep_struct["n_jobs_validated"] == 3 and rep_struct["n_jobs_scored"] == 0

            rep_full = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_common)
            assert rep_full["oracle_rescore_verified"] is True
            assert rep_full["full_scorecard_verified"] is True
            assert rep_full["n_jobs_scored"] == 3 and rep_full["n_jobs_failed"] == 0


def test_astra_m1d_p0_03_mandatory_baseline_prov_and_p1_07_exclusive_verification_accounting(
    tmp_path: Path,
) -> None:
    """P0-03 & P1-07 (M1d): Mandatory baseline_config_provenance; zero double-count on late oracle/scorecard mismatch;
    never allow attempted > expected or adopt untrusted run_meta.n_jobs_expected=999!"""
    # (1) P0-03: Removing baseline_config_provenance OR setting it to None MUST fail verify_clean_frozen_provenance!
    for mode in ("delete", "none"):
        p_bad = _mock_clean_provenance()
        if mode == "delete":
            del p_bad["baseline_config_provenance"]
        else:
            p_bad["baseline_config_provenance"] = None
        ok_p, msg_p = mod.verify_clean_frozen_provenance(
            p_bad,
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
        )
        assert ok_p is False and "baseline_config_provenance" in msg_p

    # (2) P1-07 #1a: Late oracle mismatch on final baseline (job 3/3) MUST report scored=2, failed=1, missing=0 (NO 3+1=4!)
    prov = _mock_clean_provenance()
    run_3 = tmp_path / "run_late_oracle"
    reg_3 = tmp_path / "reg_late_oracle"
    h3 = mod._acquire_one_shot_execution_claim(run_3, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_3)
    exp_keys3, comm_sha3, claim_sha3, oracle_map3 = _complete_synthetic_three_variant_from_handle(run_3, h3, prov)
    hooks_bad_last = _make_mock_rescore_hooks(oracle_map3, ate_bump_variant="v35_base")
    kw3 = dict(
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
        expected_commitments_sha256=comm_sha3,
        expected_claim_sha256=claim_sha3,
        expected_job_keys=exp_keys3,
        expected_total_jobs=3,
        require_text_controls=False,
        _claim_root_override=reg_3,
    )
    with pytest.raises(mod.SealedVerificationError, match="Oracle rescore mismatch") as exc_ora:
        mod.verify_sealed_run(run_3, recompute_scorecard=True, **hooks_bad_last, **kw3)
    ac_ora = exc_ora.value.accounting
    assert ac_ora["n_jobs_expected"] == 3
    assert ac_ora["n_jobs_attempted"] == 3
    assert ac_ora["n_jobs_validated"] == 3
    assert ac_ora["n_jobs_scored"] == 2
    assert ac_ora["n_jobs_failed"] == 1
    assert ac_ora["n_jobs_missing"] == 0
    assert ac_ora["n_jobs_scored"] + ac_ora["n_jobs_failed"] + ac_ora["n_jobs_missing"] == ac_ora["n_jobs_expected"]

    # (3) P1-07 #1b: Final scorecard mismatch AFTER all 3/3 jobs rescored -> scored=3, failed=0, archive_level_failure=True!
    hooks_bad_sc = _make_mock_rescore_hooks(oracle_map3, scorecard_mismatch=True)
    with pytest.raises(mod.SealedVerificationError, match="scorecard_d8_strict mismatch") as exc_sc:
        mod.verify_sealed_run(run_3, recompute_scorecard=True, **hooks_bad_sc, **kw3)
    ac_sc = exc_sc.value.accounting
    assert ac_sc["n_jobs_expected"] == 3
    assert ac_sc["n_jobs_scored"] == 3
    assert ac_sc["n_jobs_failed"] == 0
    assert ac_sc["n_jobs_missing"] == 0
    assert ac_sc["archive_level_failure"] is True
    assert ac_sc["failure_stage"] == "scorecard"
    assert ac_sc["n_jobs_scored"] + ac_sc["n_jobs_failed"] + ac_sc["n_jobs_missing"] == ac_sc["n_jobs_expected"]

    # (4) P1-07 #2a: 9-job fixture with run_meta.n_errors=2 -> attempted <= 9 (NEVER 11!) & exact conservation!
    run_9 = tmp_path / "run_9_meta_err"
    reg_9 = tmp_path / "reg_9_meta_err"
    exp_keys9, comm_sha9, reg_out9, _ = _populate_mock_sealed_run(run_9, claim_reg=reg_9)
    assert len(exp_keys9) == 9
    mp9 = run_9 / "run_meta.json"
    m9 = json.loads(mp9.read_text(encoding="utf-8"))
    m9["n_errors"] = 2
    mp9.write_text(json.dumps(m9, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="n_errors") as exc_m9:
        mod.verify_sealed_run(run_9, **_verify_mock_kw(comm_sha=comm_sha9, exp_keys=exp_keys9, reg_dir=reg_out9))
    ac_m9 = exc_m9.value.accounting
    assert ac_m9["n_jobs_expected"] == 9
    assert ac_m9["n_jobs_attempted"] <= 9
    assert ac_m9["n_jobs_scored"] + ac_m9["n_jobs_failed"] + ac_m9["n_jobs_missing"] == 9
    assert ac_m9["submitted_run_meta_n_errors"] == 2 and ac_m9["n_errors"] == 0 and ac_m9["metadata_invalid"] is True

    # (5) P1-07 #2b: 9-job fixture with run_meta.n_jobs_expected=999 -> preserves authoritative expected=9 (NEVER 999!)
    m9_exp = json.loads(mp9.read_text(encoding="utf-8"))
    m9_exp["n_errors"] = 0
    m9_exp["n_jobs_expected"] = 999
    mp9.write_text(json.dumps(m9_exp, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="n_jobs_expected") as exc_e999:
        mod.verify_sealed_run(run_9, **_verify_mock_kw(comm_sha=comm_sha9, exp_keys=exp_keys9, reg_dir=reg_out9))
    ac_999 = exc_e999.value.accounting
    assert ac_999["n_jobs_expected"] == 9
    assert ac_999["submitted_run_meta_n_jobs_expected"] == 999
    assert ac_999["n_jobs_attempted"] <= 9
    assert ac_999["metadata_invalid"] is True


# ---------------------------------------------------------------------------
# 16. External Astra M1d Re-Audit #1d Regressions (M1e Closure: 16/16 M1b-03 + P0-03 + P1-07)
# ---------------------------------------------------------------------------


def test_astra_m1e_m1b_03_all_16_combined_progress_and_turnover_crash_sequences(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1b-03 (M1e): Exercise ALL 16 combined {progress crash} x {resume turnover crash} sequences
    PLUS mid-Phase-1 progress-reconciliation crashes, reusing the committed job #1 through full
    3-variant archive completion AND BOTH structural & full `verify_sealed_run`!"""
    prov = _mock_clean_provenance()
    orig_write = mod._durable_atomic_write_json

    law_id, draw_idx, ctrl = "mock_law_rec", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()

    def _emit_single_variant_job(
        root: Path, handle: mod._OneShotClaimHandle, variant: str
    ) -> tuple[dict[str, Any], Path, Path]:
        pred_dir = root / "predictions"
        jobs_root = root / "jobs"
        commits_dir = root / "commitments"
        is_strict = variant in mod.STRICT_V3_VARIANTS
        pred = _mock_pred("S3") if is_strict else CausalPrediction(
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
        art = mod.save_r10_prediction_npz(
            pred,
            pred_dir,
            suite=mod.SUITE_NAME,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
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
            runtime_sec=1.0,
        )
        job_key = f"{law_id}__d{draw_idx}__{ctrl}"
        rec: dict[str, Any] = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "control_kind": ctrl,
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
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred.ate),
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred.mu0.tolist(),
                "mu1_pred": pred.mu1.tolist(),
                "cate_pred": pred.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
            "prediction_artifact": art,
        }
        _stamp_mock_sealed_job_prov(
            rec, prov=prov, variant=variant, law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig
        )
        j_p = jobs_root / variant / f"{job_key}.json"
        c_p = commits_dir / f"{variant}__{job_key}.json"
        orig_write(j_p, rec)
        orig_write(c_p, comm, sanitize=False)
        return comm, j_p, c_p

    # Matrix: 4 first-interruption boundaries during job #1 recording x 4 resume-turnover boundaries
    # PLUS 2 extra mid-Phase-1 interruption boundaries!
    prog_stops = ("after_ledger_append", "after_prog_head", "after_prog_claim", "after_prog_mirror")
    resume_stops = ("none", "after_turnover_head", "after_turnover_claim", "after_turnover_mirror")
    cases_to_run: list[tuple[str, str]] = [(p, r) for p in prog_stops for r in resume_stops]
    cases_to_run.extend([("after_ledger_append", "after_phase1_head"), ("after_ledger_append", "after_phase1_claim")])

    for prog_pt, res_pt in cases_to_run:
        run_d = tmp_path / f"comb_{prog_pt}__{res_pt}"
        reg_d = tmp_path / f"reg_{prog_pt}__{res_pt}"
        claim_p, _ = mod._suite_claim_paths(reg_d)
        _, head_p = mod._suite_ledger_paths(reg_d)
        mirror_p = run_d / mod.ONE_SHOT_CLAIM_FILENAME

        # Step 1: Acquire initial claim & commit job #1 (`round10_unified`) crashing at `prog_pt`!
        h0 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
        )
        comm0, jp0, cp0 = _emit_single_variant_job(run_d, h0, "round10_unified")

        if prog_pt == "after_prog_mirror":
            mod._record_completed_job_in_ledger(
                h0, job_path=jp0, commit_path=cp0, predictions_dir=run_d / "predictions", comm=comm0
            )
            h0.release()
        else:
            def _crash_on_prog(path: Path, payload: Any, *, sanitize: bool = True) -> None:
                p_res = Path(path).resolve()
                if prog_pt == "after_ledger_append" and p_res == head_p.resolve():
                    raise RuntimeError("injected_prog_crash_before_head")
                orig_write(path, payload, sanitize=sanitize)
                if prog_pt == "after_prog_head" and p_res == head_p.resolve():
                    raise RuntimeError("injected_prog_crash_after_head")
                if prog_pt == "after_prog_claim" and p_res == claim_p.resolve():
                    raise RuntimeError("injected_prog_crash_after_claim")

            monkeypatch.setattr(mod, "_durable_atomic_write_json", _crash_on_prog)
            try:
                with pytest.raises(RuntimeError, match="injected_prog_crash"):
                    mod._record_completed_job_in_ledger(
                        h0, job_path=jp0, commit_path=cp0, predictions_dir=run_d / "predictions", comm=comm0
                    )
            finally:
                monkeypatch.setattr(mod, "_durable_atomic_write_json", orig_write)
                h0.release()

        # Simulate genuine dead prior owner PID on claim/mirror without losing progress lag!
        c_dead = json.loads(claim_p.read_text(encoding="utf-8"))
        c_dead["pid"] = 999999999
        orig_write(claim_p, c_dead, sanitize=False)
        m_dead = json.loads(mirror_p.read_text(encoding="utf-8"))
        m_dead["pid"] = 999999999
        orig_write(mirror_p, m_dead, sanitize=False)

        # Step 2: Optional second interruption during Resume #1 (either Phase 1 or Phase 2 turnover)!
        if res_pt != "none":
            pre_len = len(c_dead["known_run_nonces"])

            def _crash_on_resume(path: Path, payload: Any, *, sanitize: bool = True) -> None:
                orig_write(path, payload, sanitize=sanitize)
                p_res = Path(path).resolve()
                is_turnover = isinstance(payload, dict) and len(payload.get("known_run_nonces") or []) > pre_len
                if res_pt == "after_phase1_head" and p_res == head_p.resolve() and not is_turnover:
                    raise RuntimeError("injected_res_crash")
                if res_pt == "after_phase1_claim" and p_res == claim_p.resolve() and not is_turnover:
                    raise RuntimeError("injected_res_crash")
                if res_pt == "after_turnover_head" and p_res == head_p.resolve() and is_turnover:
                    raise RuntimeError("injected_res_crash")
                if res_pt == "after_turnover_claim" and p_res == claim_p.resolve() and is_turnover:
                    raise RuntimeError("injected_res_crash")
                if res_pt == "after_turnover_mirror" and p_res == mirror_p.resolve() and is_turnover:
                    raise RuntimeError("injected_res_crash")

            monkeypatch.setattr(mod, "_durable_atomic_write_json", _crash_on_resume)
            try:
                with pytest.raises(RuntimeError, match="injected_res_crash"):
                    mod._acquire_one_shot_execution_claim(
                        run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
                    )
            finally:
                monkeypatch.setattr(mod, "_durable_atomic_write_json", orig_write)

            c_dead2 = json.loads(claim_p.read_text(encoding="utf-8"))
            if c_dead2.get("status") == "in_progress":
                c_dead2["pid"] = 999999999
                orig_write(claim_p, c_dead2, sanitize=False)
                if res_pt == "after_turnover_mirror":
                    orig_write(mirror_p, c_dead2, sanitize=False)

        # Step 3: Final recovery MUST succeed, retain job #1 (count==1), finish remaining 2 jobs, & pass BOTH verifiers!
        h_ok = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
        )
        assert h_ok.completed_jobs_count == 1, f"{prog_pt}__{res_pt}: lost committed job #1"

        commitments = [comm0]
        for rem_var in ("v35_base", "round9_unified"):
            c_rem, jp_rem, cp_rem = _emit_single_variant_job(run_d, h_ok, rem_var)
            mod._record_completed_job_in_ledger(
                h_ok, job_path=jp_rem, commit_path=cp_rem, predictions_dir=run_d / "predictions", comm=c_rem
            )
            commitments.append(c_rem)
        assert h_ok.completed_jobs_count == 3

        comm_path = run_d / "emission_commitments.jsonl"
        comm_lines = [
            json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        ]
        comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        orig_write(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 1,
                "n_errors": 0,
                "workers": 1,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": 3.0,
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            h_ok, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        orig_write(sc_p, {"suite": mod.SUITE_NAME, "generated_utc": now_iso, "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)}})
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            h_ok, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha
        )
        h_ok.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (types.SimpleNamespace(law_id=law_id), study, None)})
        kw_v = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        rep_s = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_v)
        assert rep_s["structural_integrity_verified"] is True and rep_s["n_jobs_validated"] == 3
        rep_f = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_v)
        assert rep_f["oracle_rescore_verified"] is True and rep_f["n_jobs_scored"] == 3


def test_astra_m1e_p0_03_provenance_tree_and_p1_07_untrusted_meta_and_list_json(
    tmp_path: Path,
) -> None:
    """P0-03 & P1-07 (M1e): Reject unrelated oci_tree_sha1 & Git tree objects in provenance;
    enforce new provenance keys in deterministic rescore; keep run_meta.n_errors=999 & n_jobs_expected=999
    out of authoritative accounting; handle top-level list JSON with structured SealedVerificationError!"""
    # (1) P0-03: Replacing oci_tree_sha1 with an unrelated 40-hex string MUST fail verify_clean_frozen_provenance!
    p_bad_tree = _mock_clean_provenance()
    p_bad_tree["oci_tree_sha1"] = "f" * 40
    ok_t, msg_t = mod.verify_clean_frozen_provenance(
        p_bad_tree,
        expected_git_head=_MOCK_HEAD,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_t is False and "oci_tree_sha1 mismatch" in msg_t

    # (2) P0-03: Passing a Git root tree object as git_head MUST fail verify_clean_frozen_provenance!
    root_tree_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=str(REPO_ROOT), text=True
    ).strip()
    p_tree_head = _mock_clean_provenance()
    p_tree_head["git_head"] = root_tree_sha
    p_tree_head["worktree_content_sha256"] = mod.compute_worktree_content_sha256(root_tree_sha, "clean", "none")
    ok_th, msg_th = mod.verify_clean_frozen_provenance(
        p_tree_head,
        expected_git_head=root_tree_sha,
        expected_manifest_sha256=_MOCK_MANIFEST,
        expected_generator_sha256=_MOCK_GENERATOR,
        expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
    )
    assert ok_th is False and "git commit object" in msg_th

    # (3) P0-03: Tampering deterministic provenance fields (e.g. manifest_sha256/oci_tree_sha1) caught during full rescore!
    prov = _mock_clean_provenance()
    run_p = tmp_path / "run_det_prov"
    reg_p = tmp_path / "reg_det_prov"
    hp = mod._acquire_one_shot_execution_claim(run_p, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_p)
    exp_kp, comm_shap, claim_shap, omap_p = _complete_synthetic_three_variant_from_handle(run_p, hp, prov)
    hooks_p = _make_mock_rescore_hooks(omap_p)
    # Tamper oci_tree_sha1 in job JSON (without touching ledger to test unanchored rescore check via _claim_root_override=None)
    jp_t = run_p / "jobs" / "v35_base" / "mock_law_rec__d0__factual.json"
    jdoc_t = json.loads(jp_t.read_text(encoding="utf-8"))
    jdoc_t["oci_tree_sha1"] = "e" * 40
    jp_t.write_text(json.dumps(jdoc_t, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="oci_tree_sha1"):
        mod.verify_sealed_run(
            run_p,
            recompute_scorecard=True,
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_shap,
            expected_job_keys=exp_kp,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=tmp_path / "unused_reg",
            **hooks_p,
        )

    # (4) P1-07: run_meta.n_errors=999 MUST NOT populate authoritative acct['n_errors']!
    run_9 = tmp_path / "run_m1e_999"
    reg_9 = tmp_path / "reg_m1e_999"
    exp_k9, comm_s9, reg_o9, _ = _populate_mock_sealed_run(run_9, claim_reg=reg_9)
    mp9 = run_9 / "run_meta.json"
    m9 = json.loads(mp9.read_text(encoding="utf-8"))
    m9["n_errors"] = 999
    mp9.write_text(json.dumps(m9, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="n_errors") as exc_999:
        mod.verify_sealed_run(run_9, **_verify_mock_kw(comm_sha=comm_s9, exp_keys=exp_k9, reg_dir=reg_o9))
    ac_999 = exc_999.value.accounting
    assert ac_999["submitted_run_meta_n_errors"] == 999
    assert ac_999["n_errors"] == 0
    assert ac_999["metadata_invalid"] is True

    # (5) P1-07: Even with expected_total_jobs=None & expected_job_keys=None, untrusted run_meta.n_jobs_expected=999 MUST NOT become authoritative!
    m9["n_errors"] = 0
    m9["n_jobs_expected"] = 999
    mp9.write_text(json.dumps(m9, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="n_jobs_expected") as exc_noexp:
        mod.verify_sealed_run(
            run_9,
            **_verify_mock_kw(comm_sha=comm_s9, exp_keys=exp_k9, reg_dir=reg_o9, expected_job_keys=None, expected_total_jobs=None),
        )
    ac_noexp = exc_noexp.value.accounting
    assert ac_noexp["submitted_run_meta_n_jobs_expected"] == 999
    assert ac_noexp["n_jobs_expected"] is None
    assert ac_noexp["metadata_invalid"] is True

    # (6) P1-07: Malformed top-level JSON list in job file raises structured SealedVerificationError (NEVER AttributeError)!
    run_lst = tmp_path / "run_m1e_list_json"
    reg_lst = tmp_path / "reg_m1e_list_json"
    exp_kl, comm_sl, _, _ = _populate_mock_sealed_run(run_lst, claim_reg=reg_lst)
    first_jp = sorted((run_lst / "jobs").glob("*/*.json"))[0]
    first_jp.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(mod.SealedVerificationError, match="expected JSON object") as exc_lst:
        mod.verify_sealed_run(
            run_lst,
            **_verify_mock_kw(comm_sha=comm_sl, exp_keys=exp_kl, reg_dir=tmp_path / "unused_reg_lst"),
        )
    assert exc_lst.value.accounting["verification_failed"] is True
    assert exc_lst.value.accounting["n_jobs_expected"] == len(exp_kl)


# ---------------------------------------------------------------------------
# 17. External Astra M1e Re-Audit #1e Regressions (M1f: AUD10-M1E-P1-01 + P2-02 + P0-03)
# ---------------------------------------------------------------------------


def test_astra_m1f_p1_01_worker_publication_boundaries_child_process_recovery_and_orphan_refusal(
    tmp_path: Path,
) -> None:
    """AUD10-M1E-P1-01 (M1f): Exercise EVERY adjacent worker-publication boundary via real child-process
    termination (`os._exit(137)`), across BOTH ordinary AND capture-shift-prefix jobs, plus direct
    job-without-commitment injection, through full 3-variant archive completion and BOTH verifier modes;
    also verify fail-closed refusal on bare orphan `.npz`, tampered bundles, and leftover staging dirs!"""
    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "mock_pub_law", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    from scripts.swarm import run_r10_dev_sweep as dev_adj

    k_pref = 2
    study_pref = dev_adj._slice_study_query_prefix(study, k_pref)
    pref_dig = study_pref.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"

    # Child script that runs `publish_sealed_job_artifacts` and calls `os._exit(137)` right after
    # the exact requested publication boundary (ZERO estimator fits!).
    child_code = r"""
import json, os, sys
from pathlib import Path
import numpy as np
from oci.swarm_pipeline.schema import CausalPrediction
import scripts.swarm.run_r10_sealed_eval as mod
import scripts.swarm.run_r10_dev_sweep as dev_adj
from tests.test_r10_sealed_runner import _mock_pred, _stamp_mock_sealed_job_prov

cfg = json.loads(sys.argv[1])
run_d = Path(cfg["run_dir"])
stop_at = cfg["stop_at"]
with_prefix = bool(cfg["with_prefix"])
prov = cfg["prov"]
claim_id = cfg["claim_id"]
claim_nonce = cfg["claim_nonce"]
law_id = cfg["law_id"]
draw_idx = int(cfg["draw_idx"])
ctrl = cfg["ctrl"]
sid = cfg["sid"]
sdig = cfg["sdig"]
pref_dig = cfg["pref_dig"]
k_pref = int(cfg["k_pref"])

pred = _mock_pred("S3")
pred_pref = None
if with_prefix:
    ex_p = json.loads(json.dumps(pred.extra))
    ex_p["query_structural_supported"] = list(pred.extra["query_structural_supported"][:k_pref])
    ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
    ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
    pred_pref = CausalPrediction(
        mu0=np.asarray(pred.mu0[:k_pref], dtype=np.float64),
        mu1=np.asarray(pred.mu1[:k_pref], dtype=np.float64),
        cate=np.asarray(pred.cate[:k_pref], dtype=np.float64),
        propensity_q=np.asarray(pred.propensity_q[:k_pref], dtype=np.float64),
        ate=float(pred.ate),
        ate_se=float(pred.ate_se),
        ate_ci_low=float(pred.ate_ci_low),
        ate_ci_high=float(pred.ate_ci_high),
        extra=ex_p,
    )

job_key = f"{law_id}__d{draw_idx}__{ctrl}"
rec = {
    "job_key": job_key,
    "suite": mod.SUITE_NAME,
    "status": "ok",
    "error": None,
    "traceback": None,
    "variant": "round10_unified",
    "seed": 0,
    "law_id": law_id,
    "draw_idx": draw_idx,
    "control_kind": ctrl,
    "study_id": sid,
    "study_input_digest": sdig,
    "commit_sha": prov["git_head"],
    "worktree_content_sha256": prov["worktree_content_sha256"],
    "claim_id": claim_id,
    "claim_nonce": claim_nonce,
    "outcome_type": "binary",
    "has_ctx_notes": False,
    "runtime_sec": 1.25,
    "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
    "validation": {
        "validate_ok": True,
        "full_arg_validated": True,
        "strict_digest_ok": True,
        "digest_sha256": str(pred.digest(sid, "round10_unified", version="v3", strict=True)),
        "state": "S3",
    },
    "decision": {"abstained": False},
    "metrics": {
        "ate_pred": float(pred.ate),
        "ate_se": float(pred.ate_se),
        "ate_ci_low": float(pred.ate_ci_low),
        "ate_ci_high": float(pred.ate_ci_high),
    },
    "arrays": {
        "mu0_pred": pred.mu0.tolist(),
        "mu1_pred": pred.mu1.tolist(),
        "cate_pred": pred.cate.tolist(),
    },
    "diagnostics": {"abstained": False},
}
_stamp_mock_sealed_job_prov(
    rec,
    prov=prov,
    variant="round10_unified",
    law_id=law_id,
    draw_idx=draw_idx,
    control_kind=ctrl,
    study_digest=sdig,
    prefix_digest=pref_dig if with_prefix else "",
)

orig_save_npz = mod.save_r10_prediction_npz
orig_write_json = mod._durable_atomic_write_json
orig_install = mod._durable_install_file

npz_calls = [0]

def _hook_save_npz(*a, **kw):
    out = orig_save_npz(*a, **kw)
    npz_calls[0] += 1
    if stop_at == "before_bundle_after_staged_npz" and npz_calls[0] == 1:
        os._exit(137)
    return out

def _hook_write_json(path, payload, *, sanitize=True):
    orig_write_json(path, payload, sanitize=sanitize)
    nm = Path(path).name
    if stop_at == "before_bundle_after_staged_job" and nm == "job.json":
        os._exit(137)
    if stop_at == "before_bundle_after_staged_commit" and nm == "commitment.json":
        os._exit(137)
    if stop_at == "after_bundle_before_final_npz" and nm == "publication_bundle.json":
        os._exit(137)

def _hook_install(src, dst, *, expected_sha256):
    orig_install(src, dst, expected_sha256=expected_sha256)
    dst_p = Path(dst)
    if stop_at == "after_final_npz" and dst_p.parent.name == "predictions":
        os._exit(137)
    if stop_at == "after_final_prefix_npz" and dst_p.parent.name == "batch_indep_predictions":
        os._exit(137)
    if stop_at == "after_final_job" and dst_p.parent.name == "round10_unified":
        os._exit(137)
    if stop_at == "after_final_commit" and dst_p.parent.name == "commitments":
        os._exit(137)

orig_cleanup = mod._ordered_cleanup_committed_stage_dir

def _hook_cleanup(*a, **kw):
    orig_cleanup(*a, **kw)
    if stop_at == "after_stage_cleanup_before_ledger":
        os._exit(137)

mod.save_r10_prediction_npz = _hook_save_npz
mod._durable_atomic_write_json = _hook_write_json
mod._durable_install_file = _hook_install
mod._ordered_cleanup_committed_stage_dir = _hook_cleanup

mod.publish_sealed_job_artifacts(
    pred=pred,
    record=rec,
    provenance=prov,
    claim_id=claim_id,
    claim_nonce=claim_nonce,
    suite=mod.SUITE_NAME,
    variant="round10_unified",
    law_id=law_id,
    draw_idx=draw_idx,
    control_kind=ctrl,
    study_id=sid,
    seed=0,
    study_input_digest=sdig,
    require_v3_strict=True,
    runtime_sec=1.25,
    predictions_dir=run_d / "predictions",
    job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
    commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
    pred_pref=pred_pref,
    prefix_study_id=sid if with_prefix else None,
    prefix_study_input_digest=pref_dig if with_prefix else None,
    prefix_k=k_pref if with_prefix else None,
)
"""

    def _finish_v35_and_r9_and_verify(
        run_d: Path,
        reg_d: Path,
        handle: mod._OneShotClaimHandle,
        r10_comm: dict[str, Any],
        *,
        with_prefix: bool,
    ) -> None:
        commitments = [r10_comm]
        for rem_var in ("v35_base", "round9_unified"):
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = _mock_pred("S3") if is_strict else CausalPrediction(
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
            rec_v: dict[str, Any] = {
                "job_key": job_key,
                "suite": mod.SUITE_NAME,
                "status": "ok",
                "error": None,
                "traceback": None,
                "variant": rem_var,
                "seed": 0,
                "law_id": law_id,
                "draw_idx": draw_idx,
                "control_kind": ctrl,
                "study_id": sid,
                "study_input_digest": sdig,
                "commit_sha": prov["git_head"],
                "worktree_content_sha256": prov["worktree_content_sha256"],
                "claim_id": handle.claim_id,
                "claim_nonce": handle.run_nonce,
                "outcome_type": "binary",
                "has_ctx_notes": False,
                "runtime_sec": 1.0,
                "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
                "validation": {
                    "validate_ok": True,
                    "full_arg_validated": is_strict,
                    "strict_digest_ok": True if is_strict else None,
                    "digest_sha256": str(pred_v.digest(sid, rem_var, version=("v3" if is_strict else "v1"), strict=is_strict)),
                    "state": "S3" if is_strict else "S2",
                },
                "decision": {"abstained": False},
                "metrics": {
                    "ate_pred": float(pred_v.ate),
                    "ate_se": float(pred_v.ate_se),
                    "ate_ci_low": float(pred_v.ate_ci_low),
                    "ate_ci_high": float(pred_v.ate_ci_high),
                },
                "arrays": {
                    "mu0_pred": pred_v.mu0.tolist(),
                    "mu1_pred": pred_v.mu1.tolist(),
                    "cate_pred": pred_v.cate.tolist(),
                },
                "diagnostics": {"abstained": False},
            }
            _stamp_mock_sealed_job_prov(
                rec_v, prov=prov, variant=rem_var, law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig
            )
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v,
                record=rec_v,
                provenance=prov,
                claim_id=handle.claim_id,
                claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME,
                variant=rem_var,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=ctrl,
                study_id=sid,
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=is_strict,
                runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=jp_v,
                commit_path=cp_v,
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments.append(comm_v)

        comm_path = run_d / "emission_commitments.jsonl"
        comm_lines = [
            json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        ]
        comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 1,
                "n_errors": 0,
                "workers": 1,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in commitments), 2),
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(
            sc_p, {"suite": mod.SUITE_NAME, "generated_utc": now_iso, "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)}}
        )
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha
        )
        handle.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_ns = types.SimpleNamespace(law_id=law_id, has_unseen_capture_shift=with_prefix)
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_ns, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_with_cap(**kw: Any) -> dict[str, Any]:
                out = orig_eval(**kw)
                out["oracle"]["has_unseen_capture_shift"] = True
                return out

            hooks["evaluator_fn"] = _eval_with_cap
        kw_v = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        rep_s = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_v)
        assert rep_s["structural_integrity_verified"] is True and rep_s["n_jobs_validated"] == 3
        rep_f = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_v)
        assert rep_f["oracle_rescore_verified"] is True and rep_f["n_jobs_scored"] == 3

    # Full matrix of ALL adjacent publication boundaries via genuine child-process exit(137)!
    scenarios: list[tuple[str, bool, bool]] = [
        ("before_bundle_after_staged_npz", False, False),
        ("before_bundle_after_staged_job", False, False),
        ("before_bundle_after_staged_commit", False, False),
        ("after_bundle_before_final_npz", False, True),
        ("after_final_npz", False, True),
        ("after_final_npz", True, True),
        ("after_final_prefix_npz", True, True),
        ("after_final_job", True, True),
        ("after_final_commit", True, True),
        ("after_stage_cleanup_before_ledger", False, True),
    ]
    env_child = dict(os.environ)
    env_child["PYTHONPATH"] = str(REPO_ROOT)
    env_child["PYTHONDONTWRITEBYTECODE"] = "1"

    for stop_at, with_prefix, expect_adopted in scenarios:
        tag = f"pub_{stop_at}_{'pref' if with_prefix else 'plain'}"
        run_d = tmp_path / tag
        reg_d = tmp_path / f"reg_{tag}"
        h1 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
        )
        nonce_1 = h1.run_nonce
        cfg_json = json.dumps(
            {
                "run_dir": str(run_d),
                "stop_at": stop_at,
                "with_prefix": with_prefix,
                "prov": prov,
                "claim_id": h1.claim_id,
                "claim_nonce": nonce_1,
                "law_id": law_id,
                "draw_idx": draw_idx,
                "ctrl": ctrl,
                "sid": sid,
                "sdig": sdig,
                "pref_dig": pref_dig,
                "k_pref": k_pref,
            }
        )
        cp = subprocess.run(
            [sys.executable, "-c", child_code, cfg_json],
            cwd=str(REPO_ROOT),
            env=env_child,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp.returncode == 137, f"{tag}: expected child exit 137, got {cp.returncode}: {cp.stderr}"
        # Record pre-recovery final .npz bytes when already installed to verify zero overwrite!
        pre_npzs = list((run_d / "predictions").glob("*.npz")) if (run_d / "predictions").is_dir() else []
        pre_npz_sha = mod._sha256_file(pre_npzs[0]) if pre_npzs else None
        if not expect_adopted:
            assert len(pre_npzs) == 0, f"{tag}: uncommitted staging leaked final NPZ!"
        mod._mark_one_shot_claim_interrupted(h1, reason=f"child_crash_{stop_at}")
        h1.release()

        # Resume under fresh nonce_2!
        h2 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
        )
        ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        tasks = [
            {
                "variant": "round10_unified",
                "law_id": law_id,
                "draw_idx": draw_idx,
                "control_kind": ctrl,
                "job_path": str(run_d / "jobs" / "round10_unified" / f"{job_key}.json"),
                "commit_path": str(run_d / "commitments" / f"round10_unified__{job_key}.json"),
            }
        ]
        rem, adopted, n_ad, _ = mod._adopt_unrecorded_prior_checkpoints(
            tasks,
            claim_handle=h2,
            ext_ledger=ext_ledger,
            predictions_dir=run_d / "predictions",
            provenance=prov,
            study_digest_resolver=lambda lid, di, ck: sdig,
            study_identity_resolver=(
                (lambda lid, di, ck: (sid, sid, True, pref_dig))
                if with_prefix
                else (lambda lid, di, ck: (sid, None, False, None))
            ),
        )
        if expect_adopted:
            assert n_ad == 1 and len(rem) == 0, f"{tag}: expected deterministic adoption without re-fit"
            r10_comm = adopted[("round10_unified", law_id, draw_idx, ctrl)]
            # Original claim_id & nonce_1 MUST be preserved!
            assert r10_comm["claim_id"] == h2.claim_id and r10_comm["claim_nonce"] == nonce_1
            if pre_npz_sha is not None:
                assert r10_comm["npz_file_sha256"] == pre_npz_sha
        else:
            assert n_ad == 0 and len(rem) == 1, f"{tag}: expected clean retry of uncommitted staging"
            # Execute fresh publication under nonce_2 now that uncommitted staging was cleaned
            pred_f = _mock_pred("S3")
            rec_f = {
                "job_key": job_key,
                "suite": mod.SUITE_NAME,
                "status": "ok",
                "error": None,
                "traceback": None,
                "variant": "round10_unified",
                "seed": 0,
                "law_id": law_id,
                "draw_idx": draw_idx,
                "control_kind": ctrl,
                "study_id": sid,
                "study_input_digest": sdig,
                "commit_sha": prov["git_head"],
                "worktree_content_sha256": prov["worktree_content_sha256"],
                "claim_id": h2.claim_id,
                "claim_nonce": h2.run_nonce,
                "outcome_type": "binary",
                "has_ctx_notes": False,
                "runtime_sec": 1.25,
                "oracle": {"horizon": None},
                "validation": {
                    "validate_ok": True,
                    "full_arg_validated": True,
                    "strict_digest_ok": True,
                    "digest_sha256": str(pred_f.digest(sid, "round10_unified", version="v3", strict=True)),
                    "state": "S3",
                },
                "decision": {"abstained": False},
                "metrics": {
                    "ate_pred": float(pred_f.ate),
                    "ate_se": float(pred_f.ate_se),
                    "ate_ci_low": float(pred_f.ate_ci_low),
                    "ate_ci_high": float(pred_f.ate_ci_high),
                },
                "arrays": {
                    "mu0_pred": pred_f.mu0.tolist(),
                    "mu1_pred": pred_f.mu1.tolist(),
                    "cate_pred": pred_f.cate.tolist(),
                },
                "diagnostics": {"abstained": False},
            }
            _stamp_mock_sealed_job_prov(
                rec_f, prov=prov, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig
            )
            jp_f = Path(rem[0]["job_path"])
            cp_f = Path(rem[0]["commit_path"])
            _, r10_comm, _ = mod.publish_sealed_job_artifacts(
                pred=pred_f,
                record=rec_f,
                provenance=prov,
                claim_id=h2.claim_id,
                claim_nonce=h2.run_nonce,
                suite=mod.SUITE_NAME,
                variant="round10_unified",
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=ctrl,
                study_id=sid,
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=True,
                runtime_sec=1.25,
                predictions_dir=run_d / "predictions",
                job_path=jp_f,
                commit_path=cp_f,
            )
            mod._record_completed_job_in_ledger(
                h2, job_path=jp_f, commit_path=cp_f, predictions_dir=run_d / "predictions", comm=r10_comm
            )

        _finish_v35_and_r9_and_verify(run_d, reg_d, h2, r10_comm, with_prefix=with_prefix)

    # Direct fault-injection Case A (Astra §8.1 exact): .npz + job.json WITHOUT commitment.json & WITHOUT staging -> recovers cleanly!
    run_jnc = tmp_path / "direct_job_no_commit"
    reg_jnc = tmp_path / "reg_direct_job_no_commit"
    h_j1 = mod._acquire_one_shot_execution_claim(run_jnc, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_jnc)
    n_j1 = h_j1.run_nonce
    pred_j = _mock_pred("S3")
    art_j = mod.save_r10_prediction_npz(
        pred_j, run_jnc / "predictions", suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
        control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
    )
    rec_j: dict[str, Any] = {
        "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok", "error": None, "traceback": None,
        "variant": "round10_unified", "seed": 0, "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
        "study_id": sid, "study_input_digest": sdig, "commit_sha": prov["git_head"],
        "worktree_content_sha256": prov["worktree_content_sha256"], "claim_id": h_j1.claim_id,
        "claim_nonce": n_j1, "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.5,
        "oracle": {"horizon": None},
        "validation": {"validate_ok": True, "full_arg_validated": True, "strict_digest_ok": True, "digest_sha256": art_j["prediction_digest"], "state": "S3"},
        "decision": {"abstained": False},
        "metrics": {"ate_pred": float(pred_j.ate), "ate_se": float(pred_j.ate_se), "ate_ci_low": float(pred_j.ate_ci_low), "ate_ci_high": float(pred_j.ate_ci_high)},
        "arrays": {"mu0_pred": pred_j.mu0.tolist(), "mu1_pred": pred_j.mu1.tolist(), "cate_pred": pred_j.cate.tolist()},
        "diagnostics": {"abstained": False}, "prediction_artifact": art_j,
    }
    _stamp_mock_sealed_job_prov(rec_j, prov=prov, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig)
    jp_j = run_jnc / "jobs" / "round10_unified" / f"{job_key}.json"
    cp_j = run_jnc / "commitments" / f"round10_unified__{job_key}.json"
    mod._durable_atomic_write_json(jp_j, rec_j)
    assert not cp_j.exists()
    mod._mark_one_shot_claim_interrupted(h_j1, reason="injected_job_without_commit")
    h_j1.release()

    h_j2 = mod._acquire_one_shot_execution_claim(run_jnc, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_jnc)
    rem_j, ad_j, n_ad_j, _ = mod._adopt_unrecorded_prior_checkpoints(
        [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl, "job_path": str(jp_j), "commit_path": str(cp_j)}],
        claim_handle=h_j2, ext_ledger={}, predictions_dir=run_jnc / "predictions", provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
    )
    assert n_ad_j == 1 and len(rem_j) == 0 and cp_j.is_file()
    r10_c_j = ad_j[("round10_unified", law_id, draw_idx, ctrl)]
    assert r10_c_j["claim_id"] == h_j2.claim_id and r10_c_j["claim_nonce"] == n_j1
    _finish_v35_and_r9_and_verify(run_jnc, reg_jnc, h_j2, r10_c_j, with_prefix=False)

    # Direct fault-injection Case B (Astra §8.1 exact): bare orphan .npz WITHOUT bundle or job.json -> MUST FAIL CLOSED (NEVER requeue/overwrite!)
    run_orp = tmp_path / "orphan_npz_refused"
    reg_orp = tmp_path / "reg_orphan_npz_refused"
    h_o1 = mod._acquire_one_shot_execution_claim(run_orp, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_orp)
    mod.save_r10_prediction_npz(
        pred_j, run_orp / "predictions", suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
        control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
    )
    # Direct overwrite attempt via save_r10_prediction_npz MUST also refuse!
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        mod.save_r10_prediction_npz(
            pred_j, run_orp / "predictions", suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
            control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
        )
    mod._mark_one_shot_claim_interrupted(h_o1, reason="orphan_npz_injected")
    h_o1.release()
    h_o2 = mod._acquire_one_shot_execution_claim(run_orp, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_orp)
    try:
        with pytest.raises(RuntimeError, match="unauthenticated/orphan artifact"):
            mod._adopt_unrecorded_prior_checkpoints(
                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                  "job_path": str(run_orp / "jobs" / "round10_unified" / f"{job_key}.json"),
                  "commit_path": str(run_orp / "commitments" / f"round10_unified__{job_key}.json")}],
                claim_handle=h_o2, ext_ledger={}, predictions_dir=run_orp / "predictions", provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
            )
    finally:
        h_o2.release()

    # Negative check: leftover `.job_publication_staging` entry in completed archive fails verify_sealed_run!
    leftover_dir = run_jnc / mod.JOB_PUBLICATION_STAGING_DIRNAME / "stale_entry"
    leftover_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(mod.SealedVerificationError, match="Leftover uncommitted job publication staging"):
        mod.verify_sealed_run(
            run_jnc,
            recompute_scorecard=False,
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_jnc,
        )
    shutil.rmtree(run_jnc / mod.JOB_PUBLICATION_STAGING_DIRNAME)


def test_astra_m1f_p0_03_sealed_wall_eif_canonical_rescore_roundtrip() -> None:
    """P0-03 (M1f): Verify real structural-wall study (`truth.eif_se_n == +inf`) produces bit-identical
    canonical `eif_se_n=None, eif_se_available=False` across dev producer, sealed serializer, and fresh rescore."""
    from scripts.swarm import run_r10_dev_sweep as dev_adj

    wall_laws = [lw for lw in dev_adj._get_r10_dev_laws() if not lw.structurally_identified]
    assert len(wall_laws) == 2
    for lw in wall_laws:
        st, tr = lw.sample_draw(0)
        assert math.isinf(float(tr.eif_se_n)) and float(tr.eif_se_n) > 0.0
        # Zero-fit simple legacy released prediction on wall (testing producer + serializer + rescore parity)
        pred_w = CausalPrediction(
            mu0=np.full(st.n_q, 0.3 if lw.outcome_type == "binary" else 100.0),
            mu1=np.full(st.n_q, 0.4 if lw.outcome_type == "binary" else 110.0),
            cate=np.full(st.n_q, 0.1 if lw.outcome_type == "binary" else 10.0),
            propensity_q=np.full(st.n_q, 0.5),
            ate=0.1 if lw.outcome_type == "binary" else 10.0,
            ate_se=0.05 if lw.outcome_type == "binary" else 5.0,
            ate_ci_low=-0.1 if lw.outcome_type == "binary" else -5.0,
            ate_ci_high=0.3 if lw.outcome_type == "binary" else 25.0,
            extra={"abstained": False},
        )
        rec_worker = mod._json_safe(
            dev_adj._evaluate_single_prediction(
                law=lw, draw_idx=0, control_kind="factual", study=st, truth=tr, pred=pred_w,
                variant="v35_base", runtime_sec=1.0, commit_sha=_MOCK_HEAD, study_digest=st.input_digest(),
            )
        )
        rec_disk = json.loads(json.dumps(rec_worker, allow_nan=False))
        rec_rescore = mod._json_safe(
            dev_adj._evaluate_single_prediction(
                law=lw, draw_idx=0, control_kind="factual", study=st, truth=tr, pred=pred_w,
                variant="v35_base", runtime_sec=1.0, commit_sha=_MOCK_HEAD, study_digest=st.input_digest(),
            )
        )
        assert rec_disk["oracle"]["eif_se_n"] is None
        assert rec_disk["oracle"]["eif_se_available"] is False
        assert rec_disk["oracle"]["structurally_identified"] is False
        ok_m, msg_m = mod._json_values_match(rec_disk["oracle"], rec_rescore["oracle"], path="wall.oracle", tol=1e-9)
        assert ok_m is True, msg_m


# ---------------------------------------------------------------------------
# 18. External Astra M1f Re-Audit #1f Regressions (M1g: Ordered Cleanup + Post-Commit Exceptions)
# ---------------------------------------------------------------------------


def test_astra_m1g_p1_01_individual_cleanup_interruptions_and_post_commit_worker_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD10-M1E-P1-01 & AUD10-M1F-P1-01 (M1g):
    1. Interrupt child processes (`os._exit(137)`) after EVERY individual file removal during
       ordered staging cleanup (4 ordinary + 5 prefix + empty-dir pre-rmdir + arbitrary out-of-order
       partial cleanup), completing each 3-variant archive and passing BOTH verifier modes!
    2. Inject transient storage exceptions in ACTUAL `_worker_run_sealed_estimator_job` across ALL 6
       post-commit installation/cleanup locations (3 ordinary + 3 prefix), verifying committed job
       preservation, separate operational error diagnostics, zero-refit recovery, 3-variant archive
       completion, and BOTH verifier modes — plus genuine pre-publication error preservation!"""
    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "mock_m1g_law", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    k_pref = 2
    study_pref = dev_adj._slice_study_query_prefix(study, k_pref)
    pref_dig = study_pref.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"

    def _finish_archive_and_verify(
        run_d: Path,
        reg_d: Path,
        handle: mod._OneShotClaimHandle,
        r10_comm: dict[str, Any],
        *,
        with_prefix: bool,
    ) -> None:
        commitments = [r10_comm]
        for rem_var in ("v35_base", "round9_unified"):
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = _mock_pred("S3") if is_strict else CausalPrediction(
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
            rec_v: dict[str, Any] = {
                "job_key": job_key,
                "suite": mod.SUITE_NAME,
                "status": "ok",
                "error": None,
                "traceback": None,
                "variant": rem_var,
                "seed": 0,
                "law_id": law_id,
                "draw_idx": draw_idx,
                "control_kind": ctrl,
                "study_id": sid,
                "study_input_digest": sdig,
                "commit_sha": prov["git_head"],
                "worktree_content_sha256": prov["worktree_content_sha256"],
                "claim_id": handle.claim_id,
                "claim_nonce": handle.run_nonce,
                "outcome_type": "binary",
                "has_ctx_notes": False,
                "runtime_sec": 1.0,
                "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
                "validation": {
                    "validate_ok": True,
                    "full_arg_validated": is_strict,
                    "strict_digest_ok": True if is_strict else None,
                    "digest_sha256": str(pred_v.digest(sid, rem_var, version=("v3" if is_strict else "v1"), strict=is_strict)),
                    "state": "S3" if is_strict else "S2",
                },
                "decision": {"abstained": False},
                "metrics": {
                    "ate_pred": float(pred_v.ate),
                    "ate_se": float(pred_v.ate_se),
                    "ate_ci_low": float(pred_v.ate_ci_low),
                    "ate_ci_high": float(pred_v.ate_ci_high),
                },
                "arrays": {
                    "mu0_pred": pred_v.mu0.tolist(),
                    "mu1_pred": pred_v.mu1.tolist(),
                    "cate_pred": pred_v.cate.tolist(),
                },
                "diagnostics": {"abstained": False},
            }
            _stamp_mock_sealed_job_prov(
                rec_v, prov=prov, variant=rem_var, law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig
            )
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v,
                record=rec_v,
                provenance=prov,
                claim_id=handle.claim_id,
                claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME,
                variant=rem_var,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=ctrl,
                study_id=sid,
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=is_strict,
                runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=jp_v,
                commit_path=cp_v,
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments.append(comm_v)

        comm_path = run_d / "emission_commitments.jsonl"
        comm_lines = [
            json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for c in sorted(commitments, key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        ]
        comm_path.write_text("\n".join(comm_lines) + "\n", encoding="utf-8")
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 1,
                "n_errors": 0,
                "workers": 1,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in commitments), 2),
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(
            sc_p, {"suite": mod.SUITE_NAME, "generated_utc": now_iso, "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)}}
        )
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha, text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha
        )
        handle.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_ns = types.SimpleNamespace(law_id=law_id, has_unseen_capture_shift=with_prefix)
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_ns, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_with_cap(**kw: Any) -> dict[str, Any]:
                out = orig_eval(**kw)
                out["oracle"]["has_unseen_capture_shift"] = True
                return out

            hooks["evaluator_fn"] = _eval_with_cap
        kw_v = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        rep_s = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_v)
        assert rep_s["structural_integrity_verified"] is True and rep_s["n_jobs_validated"] == 3
        rep_f = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_v)
        assert rep_f["oracle_rescore_verified"] is True and rep_f["n_jobs_scored"] == 3

    # --- PART A: Individual cleanup-removal interruptions via real child process (`os._exit(137)`) ---
    child_cleanup_code = r"""
import json, os, sys
from pathlib import Path
import numpy as np
from oci.swarm_pipeline.schema import CausalPrediction
import scripts.swarm.run_r10_sealed_eval as mod
from tests.test_r10_sealed_runner import _mock_pred, _stamp_mock_sealed_job_prov

cfg = json.loads(sys.argv[1])
run_d = Path(cfg["run_dir"])
stop_unlink_idx = int(cfg["stop_unlink_idx"])
stop_after_rmdir = bool(cfg["stop_after_rmdir"])
with_prefix = bool(cfg["with_prefix"])
prov = cfg["prov"]
claim_id = cfg["claim_id"]
claim_nonce = cfg["claim_nonce"]
law_id = cfg["law_id"]
draw_idx = int(cfg["draw_idx"])
ctrl = cfg["ctrl"]
sid = cfg["sid"]
sdig = cfg["sdig"]
pref_dig = cfg["pref_dig"]
k_pref = int(cfg["k_pref"])

pred = _mock_pred("S3")
pred_pref = None
if with_prefix:
    ex_p = json.loads(json.dumps(pred.extra))
    ex_p["query_structural_supported"] = list(pred.extra["query_structural_supported"][:k_pref])
    ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
    ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
    pred_pref = CausalPrediction(
        mu0=np.asarray(pred.mu0[:k_pref], dtype=np.float64),
        mu1=np.asarray(pred.mu1[:k_pref], dtype=np.float64),
        cate=np.asarray(pred.cate[:k_pref], dtype=np.float64),
        propensity_q=np.asarray(pred.propensity_q[:k_pref], dtype=np.float64),
        ate=float(pred.ate),
        ate_se=float(pred.ate_se),
        ate_ci_low=float(pred.ate_ci_low),
        ate_ci_high=float(pred.ate_ci_high),
        extra=ex_p,
    )

job_key = f"{law_id}__d{draw_idx}__{ctrl}"
rec = {
    "job_key": job_key,
    "suite": mod.SUITE_NAME,
    "status": "ok",
    "error": None,
    "traceback": None,
    "variant": "round10_unified",
    "seed": 0,
    "law_id": law_id,
    "draw_idx": draw_idx,
    "control_kind": ctrl,
    "study_id": sid,
    "study_input_digest": sdig,
    "commit_sha": prov["git_head"],
    "worktree_content_sha256": prov["worktree_content_sha256"],
    "claim_id": claim_id,
    "claim_nonce": claim_nonce,
    "outcome_type": "binary",
    "has_ctx_notes": False,
    "runtime_sec": 1.25,
    "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
    "validation": {
        "validate_ok": True,
        "full_arg_validated": True,
        "strict_digest_ok": True,
        "digest_sha256": str(pred.digest(sid, "round10_unified", version="v3", strict=True)),
        "state": "S3",
    },
    "decision": {"abstained": False},
    "metrics": {
        "ate_pred": float(pred.ate),
        "ate_se": float(pred.ate_se),
        "ate_ci_low": float(pred.ate_ci_low),
        "ate_ci_high": float(pred.ate_ci_high),
    },
    "arrays": {
        "mu0_pred": pred.mu0.tolist(),
        "mu1_pred": pred.mu1.tolist(),
        "cate_pred": pred.cate.tolist(),
    },
    "diagnostics": {"abstained": False},
}
_stamp_mock_sealed_job_prov(
    rec, prov=prov, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
    study_digest=sdig, prefix_digest=pref_dig if with_prefix else "",
)

orig_unlink = os.unlink
orig_rmdir = os.rmdir
unlink_cnt = [0]
rmdir_cnt = [0]

def _hook_unlink(p, *a, **kw):
    orig_unlink(p, *a, **kw)
    if mod.JOB_PUBLICATION_STAGING_DIRNAME in str(p):
        unlink_cnt[0] += 1
        if stop_unlink_idx > 0 and unlink_cnt[0] == stop_unlink_idx:
            os._exit(137)

def _hook_rmdir(p, *a, **kw):
    orig_rmdir(p, *a, **kw)
    if mod.JOB_PUBLICATION_STAGING_DIRNAME in str(p):
        rmdir_cnt[0] += 1
        if stop_after_rmdir and rmdir_cnt[0] == 1:
            os._exit(137)

os.unlink = _hook_unlink
os.rmdir = _hook_rmdir

mod.publish_sealed_job_artifacts(
    pred=pred,
    record=rec,
    provenance=prov,
    claim_id=claim_id,
    claim_nonce=claim_nonce,
    suite=mod.SUITE_NAME,
    variant="round10_unified",
    law_id=law_id,
    draw_idx=draw_idx,
    control_kind=ctrl,
    study_id=sid,
    seed=0,
    study_input_digest=sdig,
    require_v3_strict=True,
    runtime_sec=1.25,
    predictions_dir=run_d / "predictions",
    job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
    commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
    pred_pref=pred_pref,
    prefix_study_id=sid if with_prefix else None,
    prefix_study_input_digest=pref_dig if with_prefix else None,
    prefix_k=k_pref if with_prefix else None,
)
"""

    env_child = dict(os.environ)
    env_child["PYTHONPATH"] = str(REPO_ROOT)
    env_child["PYTHONDONTWRITEBYTECODE"] = "1"

    # Ordinary: 4 individual unlinks (npz, job, commit, bundle->empty dir) + after job_stage_dir rmdir
    # Prefix: 5 individual unlinks (npz, prefix_npz, job, commit, bundle->empty dir) + after job_stage_dir rmdir
    cleanup_cases: list[tuple[bool, int, bool]] = (
        [(False, k, False) for k in (1, 2, 3, 4)]
        + [(False, 0, True)]
        + [(True, k, False) for k in (1, 2, 3, 4, 5)]
        + [(True, 0, True)]
    )
    for with_prefix, stop_u, stop_r in cleanup_cases:
        tag = f"cln_{'pref' if with_prefix else 'ord'}_u{stop_u}_r{int(stop_r)}"
        run_d = tmp_path / tag
        reg_d = tmp_path / f"reg_{tag}"
        h1 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
        )
        n1 = h1.run_nonce
        cfg_json = json.dumps(
            {
                "run_dir": str(run_d),
                "stop_unlink_idx": stop_u,
                "stop_after_rmdir": stop_r,
                "with_prefix": with_prefix,
                "prov": prov,
                "claim_id": h1.claim_id,
                "claim_nonce": n1,
                "law_id": law_id,
                "draw_idx": draw_idx,
                "ctrl": ctrl,
                "sid": sid,
                "sdig": sdig,
                "pref_dig": pref_dig,
                "k_pref": k_pref,
            }
        )
        cp = subprocess.run(
            [sys.executable, "-c", child_cleanup_code, cfg_json],
            cwd=str(REPO_ROOT),
            env=env_child,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cp.returncode == 137, f"{tag}: expected 137, got {cp.returncode}: {cp.stderr}"
        # Every live artifact MUST already be installed and byte-preserved across recovery!
        live_npzs = list((run_d / "predictions").glob("*.npz"))
        assert len(live_npzs) == 1
        live_npz_sha = mod._sha256_file(live_npzs[0])
        mod._mark_one_shot_claim_interrupted(h1, reason=f"cleanup_crash_{tag}")
        h1.release()

        h2 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
        )
        ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        tasks = [
            {
                "variant": "round10_unified",
                "law_id": law_id,
                "draw_idx": draw_idx,
                "control_kind": ctrl,
                "job_path": str(run_d / "jobs" / "round10_unified" / f"{job_key}.json"),
                "commit_path": str(run_d / "commitments" / f"round10_unified__{job_key}.json"),
            }
        ]
        rem, adopted, n_ad, _ = mod._adopt_unrecorded_prior_checkpoints(
            tasks,
            claim_handle=h2,
            ext_ledger=ext_ledger,
            predictions_dir=run_d / "predictions",
            provenance=prov,
            study_digest_resolver=lambda lid, di, ck: sdig,
            study_identity_resolver=(
                (lambda lid, di, ck: (sid, sid, True, pref_dig))
                if with_prefix
                else (lambda lid, di, ck: (sid, None, False, None))
            ),
        )
        assert n_ad == 1 and len(rem) == 0, f"{tag}: failed to adopt interrupted cleanup!"
        r10_comm = adopted[("round10_unified", law_id, draw_idx, ctrl)]
        assert r10_comm["claim_id"] == h2.claim_id and r10_comm["claim_nonce"] == n1
        assert r10_comm["npz_file_sha256"] == live_npz_sha
        assert not (run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).exists()
        _finish_archive_and_verify(run_d, reg_d, h2, r10_comm, with_prefix=with_prefix)

    # Negative check: foreign unexpected entry in remnant staging dir MUST fail closed!
    run_for = tmp_path / "foreign_remnant"
    reg_for = tmp_path / "reg_foreign_remnant"
    h_f1 = mod._acquire_one_shot_execution_claim(run_for, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_for)
    pred_f = _mock_pred("S3")
    rec_f = {
        "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok", "error": None, "traceback": None,
        "variant": "round10_unified", "seed": 0, "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
        "study_id": sid, "study_input_digest": sdig, "commit_sha": prov["git_head"],
        "worktree_content_sha256": prov["worktree_content_sha256"], "claim_id": h_f1.claim_id,
        "claim_nonce": h_f1.run_nonce, "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
        "oracle": {"horizon": None},
        "validation": {"validate_ok": True, "full_arg_validated": True, "strict_digest_ok": True,
                       "digest_sha256": str(pred_f.digest(sid, "round10_unified", version="v3", strict=True)), "state": "S3"},
        "decision": {"abstained": False},
        "metrics": {"ate_pred": float(pred_f.ate), "ate_se": float(pred_f.ate_se), "ate_ci_low": float(pred_f.ate_ci_low), "ate_ci_high": float(pred_f.ate_ci_high)},
        "arrays": {"mu0_pred": pred_f.mu0.tolist(), "mu1_pred": pred_f.mu1.tolist(), "cate_pred": pred_f.cate.tolist()},
        "diagnostics": {"abstained": False},
    }
    _stamp_mock_sealed_job_prov(rec_f, prov=prov, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig)
    mod.publish_sealed_job_artifacts(
        pred=pred_f, record=rec_f, provenance=prov, claim_id=h_f1.claim_id, claim_nonce=h_f1.run_nonce,
        suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
        study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True, runtime_sec=1.0,
        predictions_dir=run_for / "predictions",
        job_path=run_for / "jobs" / "round10_unified" / f"{job_key}.json",
        commit_path=run_for / "commitments" / f"round10_unified__{job_key}.json",
    )
    bogus_stage = run_for / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
    bogus_stage.mkdir(parents=True, exist_ok=True)
    (bogus_stage / "rogue.tmp").write_text("rogue", encoding="utf-8")
    mod._mark_one_shot_claim_interrupted(h_f1, reason="rogue_remnant")
    h_f1.release()
    h_f2 = mod._acquire_one_shot_execution_claim(run_for, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_for)
    try:
        with pytest.raises(RuntimeError, match="unexpected remnant entry"):
            mod._adopt_unrecorded_prior_checkpoints(
                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                  "job_path": str(run_for / "jobs" / "round10_unified" / f"{job_key}.json"),
                  "commit_path": str(run_for / "commitments" / f"round10_unified__{job_key}.json")}],
                claim_handle=h_f2, ext_ledger={}, predictions_dir=run_for / "predictions", provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
            )
    finally:
        h_f2.release()

    # --- PART B: AUD10-M1F-P1-01 — ALL 6 post-commit worker exception locations (3 ordinary + 3 prefix) ---
    import signal
    import time
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    pred_full_stub = _mock_pred("S3")
    ex_p_stub = json.loads(json.dumps(pred_full_stub.extra))
    ex_p_stub["query_structural_supported"] = list(pred_full_stub.extra["query_structural_supported"][:k_pref])
    ex_p_stub["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
    ex_p_stub["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
    pred_pref_stub = CausalPrediction(
        mu0=np.asarray(pred_full_stub.mu0[:k_pref], dtype=np.float64),
        mu1=np.asarray(pred_full_stub.mu1[:k_pref], dtype=np.float64),
        cate=np.asarray(pred_full_stub.cate[:k_pref], dtype=np.float64),
        propensity_q=np.asarray(pred_full_stub.propensity_q[:k_pref], dtype=np.float64),
        ate=float(pred_full_stub.ate),
        ate_se=float(pred_full_stub.ate_se),
        ate_ci_low=float(pred_full_stub.ate_ci_low),
        ate_ci_high=float(pred_full_stub.ate_ci_high),
        extra=ex_p_stub,
    )

    class _ZeroFitStubEst:
        def fit_predict(self, st: FactualStudy, seed: int = 0) -> CausalPrediction:
            return pred_pref_stub if st.n_q == k_pref else pred_full_stub

    truth_stub = types.SimpleNamespace(
        tier=mod.SUITE_NAME,
        ate_pop=0.10,
        outcome_scale=1.0,
        eif_se_n=0.05,
        horizon=None,
    )

    def _mock_eval_for_worker(**kw: Any) -> dict[str, Any]:
        p_in = kw["pred"]
        v_in = kw["variant"]
        st_in = kw["study"]
        lw_in = kw["law"]
        return {
            "job_key": f"{lw_in.law_id}__d{int(kw['draw_idx'])}__{kw['control_kind']}",
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": v_in,
            "commit_sha": kw["commit_sha"],
            "study_input_digest": kw["study_digest"],
            "runtime_sec": float(kw["runtime_sec"]),
            "law_id": lw_in.law_id,
            "draw_idx": int(kw["draw_idx"]),
            "control_kind": kw["control_kind"],
            "outcome_type": "binary",
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if bool(lw_in.has_unseen_capture_shift) else {"horizon": None}),
            "validation": {
                "validate_ok": True,
                "full_arg_validated": True,
                "strict_digest_ok": True,
                "digest_sha256": str(p_in.digest(st_in.study_id, v_in, version="v3", strict=True)),
                "state": "S3",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(p_in.ate),
                "ate_se": float(p_in.ate_se),
                "ate_ci_low": float(p_in.ate_ci_low),
                "ate_ci_high": float(p_in.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": p_in.mu0.tolist(),
                "mu1_pred": p_in.mu1.tolist(),
                "cate_pred": p_in.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }

    orig_install_fn = mod._durable_install_file
    orig_cleanup_fn = mod._ordered_cleanup_committed_stage_dir
    monkeypatch.setattr(mod, "_build_r10_estimator", lambda v: _ZeroFitStubEst())
    monkeypatch.setattr(dev_adj, "_evaluate_single_prediction", _mock_eval_for_worker)
    monkeypatch.setattr(
        dev_adj,
        "_compute_estimator_config_sha256",
        lambda est, v: (
            mod.FROZEN_V35_DEFAULT_CONFIG_SHA256
            if v == "v35_base"
            else (mod.FROZEN_R9_DEFAULT_CONFIG_SHA256 if v == "round9_unified" else mod.FROZEN_R10_DEFAULT_CONFIG_SHA256)
        ),
    )

    exc_locations = ("before_live_npz", "during_commit_install", "after_commit_before_return")
    for with_prefix in (False, True):
        synth_law = types.SimpleNamespace(
            law_id=law_id,
            family_id="mock_fam",
            stress_family="F2" if with_prefix else "F1",
            evaluation_group="missingness_shift" if with_prefix else "calibration_hte",
            outcome_type="binary",
            modality="tabular_only",
            structurally_identified=True,
            ate_feasible=True,
            ate_infeasibility_kind=None,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=with_prefix,
            sample_draw=lambda d_idx: (study, truth_stub),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_law: (_lw,))

        for exc_loc in exc_locations:
            tag = f"exc_{'pref' if with_prefix else 'ord'}_{exc_loc}"
            run_d = tmp_path / tag
            reg_d = tmp_path / f"reg_{tag}"
            h1 = mod._acquire_one_shot_execution_claim(
                run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
            )
            n1 = h1.run_nonce
            jp1 = run_d / "jobs" / "round10_unified" / f"{job_key}.json"
            cp1 = run_d / "commitments" / f"round10_unified__{job_key}.json"

            def _faulty_install(src: Path, dst: Path, *, expected_sha256: str, _loc: str = exc_loc) -> None:
                if _loc == "before_live_npz" and Path(dst).parent.name == "predictions":
                    raise OSError("transient_io_before_live_npz")
                if _loc == "during_commit_install" and Path(dst).parent.name == "commitments":
                    raise OSError("transient_io_during_commit_install")
                orig_install_fn(src, dst, expected_sha256=expected_sha256)

            def _faulty_cleanup(stage_d: Path, *, payload_names: Any, _loc: str = exc_loc) -> None:
                if _loc == "after_commit_before_return":
                    raise OSError("transient_io_after_commit_cleanup")
                orig_cleanup_fn(stage_d, payload_names=payload_names)

            monkeypatch.setattr(mod, "_durable_install_file", _faulty_install)
            monkeypatch.setattr(mod, "_ordered_cleanup_committed_stage_dir", _faulty_cleanup)
            try:
                res_w = mod._worker_run_sealed_estimator_job(
                    {
                        "variant": "round10_unified",
                        "law_id": law_id,
                        "draw_idx": draw_idx,
                        "control_kind": ctrl,
                        "seed": 0,
                        "provenance": prov,
                        "job_path": str(jp1),
                        "commit_path": str(cp1),
                        "predictions_dir": str(run_d / "predictions"),
                        "allow_resume": False,
                        "claim_id": h1.claim_id,
                        "claim_nonce": n1,
                        "valid_run_nonces": [n1],
                        "expected_ledger_entry": None,
                    }
                )
            finally:
                monkeypatch.setattr(mod, "_durable_install_file", orig_install_fn)
                monkeypatch.setattr(mod, "_ordered_cleanup_committed_stage_dir", orig_cleanup_fn)

            assert res_w["status"] == "error", f"{tag}: expected error status"
            assert res_w["error_phase"] == "post_commit_publication"
            assert res_w["committed_publication_preserved"] is True
            assert res_w["operational_error_persisted"] is True
            assert res_w["operational_error_persist_error"] is None
            op_err_p = Path(res_w["operational_error_path"])
            assert op_err_p.is_file() and op_err_p.parent.name == mod.OPERATIONAL_ERRORS_DIRNAME
            # Live job JSON MUST NEVER be overwritten with an error record!
            if exc_loc == "before_live_npz":
                assert not jp1.exists(), f"{tag}: error record leaked into live jobs/ path!"
            else:
                assert jp1.is_file()
                live_jdoc = json.loads(jp1.read_text(encoding="utf-8"))
                assert live_jdoc["status"] == "ok", f"{tag}: live job JSON overwritten by error record!"

            mod._mark_one_shot_claim_interrupted(h1, reason=f"post_commit_exc_{tag}")
            h1.release()

            # Recovery MUST adopt committed publication WITHOUT re-fitting & pass BOTH verifier modes!
            h2 = mod._acquire_one_shot_execution_claim(
                run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
            )
            ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]] = {}
            rem, adopted, n_ad, _ = mod._adopt_unrecorded_prior_checkpoints(
                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                  "job_path": str(jp1), "commit_path": str(cp1)}],
                claim_handle=h2, ext_ledger=ext_ledger, predictions_dir=run_d / "predictions",
                provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
            )
            assert n_ad == 1 and len(rem) == 0, f"{tag}: post-commit exception blocked recovery!"
            r10_comm = adopted[("round10_unified", law_id, draw_idx, ctrl)]
            assert r10_comm["claim_id"] == h2.claim_id and r10_comm["claim_nonce"] == n1
            assert not (run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).exists()
            _finish_archive_and_verify(run_d, reg_d, h2, r10_comm, with_prefix=with_prefix)

    # Pre-publication error (before bundle exists) MUST still write structured error record to job_path!
    run_pre = tmp_path / "pre_pub_err"
    reg_pre = tmp_path / "reg_pre_pub_err"
    h_pre = mod._acquire_one_shot_execution_claim(run_pre, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_pre)
    try:
        monkeypatch.setattr(mod, "_build_r10_estimator", lambda v: (_ for _ in ()).throw(RuntimeError("pre_pub_boom")))
        jp_pre = run_pre / "jobs" / "round10_unified" / f"{job_key}.json"
        res_pre = mod._worker_run_sealed_estimator_job(
            {
                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                "seed": 0, "provenance": prov, "job_path": str(jp_pre),
                "commit_path": str(run_pre / "commitments" / f"round10_unified__{job_key}.json"),
                "predictions_dir": str(run_pre / "predictions"), "allow_resume": False,
                "claim_id": h_pre.claim_id, "claim_nonce": h_pre.run_nonce,
                "valid_run_nonces": [h_pre.run_nonce], "expected_ledger_entry": None,
            }
        )
        assert res_pre["status"] == "error" and res_pre["error_phase"] == "pre_publication"
        assert res_pre["committed_publication_preserved"] is False
        assert jp_pre.is_file() and json.loads(jp_pre.read_text(encoding="utf-8"))["status"] == "error"
    finally:
        h_pre.release()


# ---------------------------------------------------------------------------
# 19. External Astra M1g Re-Audit #1g Regressions (M1h: Concurrency, Remnant Auth,
#     Archive Cleanliness, & Diagnostic Persistence Accounting)
# ---------------------------------------------------------------------------


def test_astra_m1h_concurrent_staging_remnant_auth_cleanliness_and_diag_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1G-P1-01 + AUD10-M1E-P1-01 + AUD10-M1G-P2-01 + AUD10-M1G-P2-02 (M1h):
    1. Real 2-process concurrent publication scheduling (ordinary + prefix) verifying parent-owned
       shared `.job_publication_staging` lifecycle eliminates worker `FileNotFoundError` race.
    2. ALL 8 contradictory/foreign remnant negative constructions across missing-commitment
       reconstruction AND externally reloaded previously-ledgered jobs (ordinary + prefix),
       verifying fail-closed refusal + evidence preservation, plus clean matching controls.
    3. Completed-archive cleanliness rejecting empty `.job_publication_staging` AND abandoned
       hidden installation temp files (while keeping `operational_errors/*.error.json` distinct),
       plus real child-process pre-`os.replace` crash temp cleanup and exception-path temp cleanup.
    4. Secondary diagnostic-write `OSError` reporting (`operational_error_persisted=False`,
       `operational_error_path=None`, explicit `operational_error_persist_error`, original error
       retained, committed publication recovered & verified).
    """
    import signal
    import time
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1h", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    k_pref = 2
    pref_dig = dev_adj._slice_study_query_prefix(study, k_pref).input_digest()

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35),
            mu1=np.full(4, 0.45),
            cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5),
            ate=0.10,
            ate_se=0.05,
            ate_ci_low=0.0,
            ate_ci_high=0.20,
            extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate),
            ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low),
            ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str,
        pred_obj: CausalPrediction,
        *,
        claim_id: str,
        claim_nonce: str,
        with_prefix: bool,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "control_kind": ctrl,
            "study_id": sid,
            "study_input_digest": sdig,
            "commit_sha": prov["git_head"],
            "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": claim_id,
            "claim_nonce": claim_nonce,
            "outcome_type": "binary",
            "has_ctx_notes": False,
            "runtime_sec": 1.0,
            "oracle": (
                {"horizon": None, "has_unseen_capture_shift": True}
                if with_prefix
                else {"horizon": None}
            ),
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(
                    pred_obj.digest(sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)
                ),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate),
                "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low),
                "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(),
                "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec,
            prov=prov,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=ctrl,
            study_digest=sdig,
            prefix_digest=(pref_dig if (with_prefix and variant == "round10_unified") else ""),
        )
        return rec

    def _finish_archive_and_verify(
        run_d: Path,
        reg_d: Path,
        handle: Any,
        existing_comms: dict[str, dict[str, Any]],
        *,
        with_prefix: bool,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        commitments = dict(existing_comms)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            if rem_var in commitments:
                continue
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = _make_variant_pred(rem_var)
            rec_v = _make_record(
                rem_var,
                pred_v,
                claim_id=handle.claim_id,
                claim_nonce=handle.run_nonce,
                with_prefix=with_prefix,
            )
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v,
                record=rec_v,
                provenance=prov,
                claim_id=handle.claim_id,
                claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME,
                variant=rem_var,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=ctrl,
                study_id=sid,
                seed=0,
                study_input_digest=sdig,
                require_v3_strict=is_strict,
                runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=jp_v,
                commit_path=cp_v,
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v

        comm_list = sorted(
            commitments.values(),
            key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]),
        )
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 1,
                "n_errors": 0,
                "workers": 2,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle,
            emission_commitments_sha256=comm_sha,
            run_meta_sha256=meta_sha,
            text_controls_sha256=None,
            gate6_probes_sha256=None,
        )
        assert not (run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).exists()
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(
            sc_p,
            {
                "suite": mod.SUITE_NAME,
                "generated_utc": now_iso,
                "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
            },
        )
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle,
            emission_commitments_sha256=comm_sha,
            run_meta_sha256=meta_sha,
            text_controls_sha256=None,
            gate6_probes_sha256=None,
            scorecard_sha256=sc_sha,
        )
        handle.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id,
            has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary",
            draws=(0,),
            has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_with_cap(**kw: Any) -> dict[str, Any]:
                out = orig_eval(**kw)
                out["oracle"]["has_unseen_capture_shift"] = True
                return out

            hooks["evaluator_fn"] = _eval_with_cap
        kw_v = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        rep_s = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_v)
        assert rep_s["structural_integrity_verified"] is True and rep_s["n_jobs_validated"] == 3
        rep_f = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_v)
        assert rep_f["oracle_rescore_verified"] is True and rep_f["n_jobs_scored"] == 3
        return comm_sha, claim_sha, kw_v, hooks

    env_child = dict(os.environ)
    env_child["PYTHONPATH"] = str(REPO_ROOT)
    env_child["PYTHONDONTWRITEBYTECODE"] = "1"

    # --- PART A: AUD10-M1G-P1-01 — 2-Process Concurrent Scheduling (Ordinary + Prefix) ---
    concurrent_child_code = r"""
import json, sys, time
from pathlib import Path
import numpy as np
from oci.swarm_pipeline.schema import CausalPrediction
from scripts.swarm import run_r10_sealed_eval as mod
from tests.test_r10_sealed_runner import _mock_pred, _stamp_mock_sealed_job_prov

cfg = json.loads(sys.argv[1])
run_d = Path(cfg["run_dir"])
role = cfg["role"]
variant = cfg["variant"]
with_prefix = bool(cfg["with_prefix"])
prov = cfg["prov"]
law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
sid, sdig, pref_dig, k_pref = cfg["sid"], cfg["sdig"], cfg["pref_dig"], int(cfg["k_pref"])
job_key = f"{law_id}__d{draw_idx}__{ctrl}"
sync_dir = Path(cfg["sync_dir"])
w1_root_flag = sync_dir / "w1_created_root.flag"
w2_done_flag = sync_dir / "w2_done.flag"

is_strict = variant in mod.STRICT_V3_VARIANTS
pred = (
    _mock_pred("S3")
    if is_strict
    else CausalPrediction(
        mu0=np.full(4, 0.35),
        mu1=np.full(4, 0.45),
        cate=np.full(4, 0.10),
        propensity_q=np.full(4, 0.5),
        ate=0.10,
        ate_se=0.05,
        ate_ci_low=0.0,
        ate_ci_high=0.20,
        extra={"abstained": False},
    )
)
pred_pref = None
if with_prefix and variant == "round10_unified":
    ex_p = json.loads(json.dumps(pred.extra))
    ex_p["query_structural_supported"] = list(pred.extra["query_structural_supported"][:k_pref])
    ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
    ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
    pred_pref = CausalPrediction(
        mu0=np.asarray(pred.mu0[:k_pref], dtype=np.float64),
        mu1=np.asarray(pred.mu1[:k_pref], dtype=np.float64),
        cate=np.asarray(pred.cate[:k_pref], dtype=np.float64),
        propensity_q=np.asarray(pred.propensity_q[:k_pref], dtype=np.float64),
        ate=float(pred.ate),
        ate_se=float(pred.ate_se),
        ate_ci_low=float(pred.ate_ci_low),
        ate_ci_high=float(pred.ate_ci_high),
        extra=ex_p,
    )

rec = {
    "job_key": job_key,
    "suite": mod.SUITE_NAME,
    "status": "ok",
    "error": None,
    "traceback": None,
    "variant": variant,
    "seed": 0,
    "law_id": law_id,
    "draw_idx": draw_idx,
    "control_kind": ctrl,
    "study_id": sid,
    "study_input_digest": sdig,
    "commit_sha": prov["git_head"],
    "worktree_content_sha256": prov["worktree_content_sha256"],
    "claim_id": cfg["claim_id"],
    "claim_nonce": cfg["claim_nonce"],
    "outcome_type": "binary",
    "has_ctx_notes": False,
    "runtime_sec": 1.0,
    "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
    "validation": {
        "validate_ok": True,
        "full_arg_validated": is_strict,
        "strict_digest_ok": True if is_strict else None,
        "digest_sha256": str(pred.digest(sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)),
        "state": "S3" if is_strict else "S2",
    },
    "decision": {"abstained": False},
    "metrics": {
        "ate_pred": float(pred.ate),
        "ate_se": float(pred.ate_se),
        "ate_ci_low": float(pred.ate_ci_low),
        "ate_ci_high": float(pred.ate_ci_high),
    },
    "arrays": {
        "mu0_pred": pred.mu0.tolist(),
        "mu1_pred": pred.mu1.tolist(),
        "cate_pred": pred.cate.tolist(),
    },
    "diagnostics": {"abstained": False},
}
_stamp_mock_sealed_job_prov(
    rec,
    prov=prov,
    variant=variant,
    law_id=law_id,
    draw_idx=draw_idx,
    control_kind=ctrl,
    study_digest=sdig,
    prefix_digest=(pref_dig if pred_pref is not None else ""),
)

orig_mkdir = Path.mkdir
def _sched_mkdir(self, *args, **kwargs):
    res = orig_mkdir(self, *args, **kwargs)
    if role == "worker1" and self.name == mod.JOB_PUBLICATION_STAGING_DIRNAME:
        w1_root_flag.write_text("created", encoding="utf-8")
        deadline = time.monotonic() + 20.0
        while not w2_done_flag.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for worker2")
            time.sleep(0.01)
    return res

if role == "worker1":
    Path.mkdir = _sched_mkdir
else:
    deadline = time.monotonic() + 20.0
    while not w1_root_flag.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for worker1 root creation")
        time.sleep(0.01)

_, comm, _ = mod.publish_sealed_job_artifacts(
    pred=pred,
    record=rec,
    provenance=prov,
    claim_id=cfg["claim_id"],
    claim_nonce=cfg["claim_nonce"],
    suite=mod.SUITE_NAME,
    variant=variant,
    law_id=law_id,
    draw_idx=draw_idx,
    control_kind=ctrl,
    study_id=sid,
    seed=0,
    study_input_digest=sdig,
    require_v3_strict=is_strict,
    runtime_sec=1.0,
    predictions_dir=run_d / "predictions",
    job_path=run_d / "jobs" / variant / f"{job_key}.json",
    commit_path=run_d / "commitments" / f"{variant}__{job_key}.json",
    pred_pref=pred_pref,
    prefix_study_id=(sid if pred_pref is not None else None),
    prefix_study_input_digest=(pref_dig if pred_pref is not None else None),
    prefix_k=(k_pref if pred_pref is not None else None),
)
if role == "worker2":
    assert (run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).is_dir(), "Worker2 MUST NOT remove shared staging root!"
    w2_done_flag.write_text("done", encoding="utf-8")
print(json.dumps(comm))
"""

    completed_archives: dict[bool, tuple[Path, Path, dict[str, Any], dict[str, Any]]] = {}
    for with_prefix in (False, True):
        tag = f"conc_{'pref' if with_prefix else 'ord'}"
        run_d = tmp_path / tag
        reg_d = tmp_path / f"reg_{tag}"
        sync_d = tmp_path / f"sync_{tag}"
        sync_d.mkdir(parents=True, exist_ok=True)
        h = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
        )
        base_cfg = {
            "run_dir": str(run_d),
            "sync_dir": str(sync_d),
            "with_prefix": with_prefix,
            "prov": prov,
            "claim_id": h.claim_id,
            "claim_nonce": h.run_nonce,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "ctrl": ctrl,
            "sid": sid,
            "sdig": sdig,
            "pref_dig": pref_dig,
            "k_pref": k_pref,
        }
        p1 = subprocess.Popen(
            [sys.executable, "-c", concurrent_child_code, json.dumps({**base_cfg, "role": "worker1", "variant": "round10_unified"})],
            cwd=str(REPO_ROOT), env=env_child, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        p2 = subprocess.Popen(
            [sys.executable, "-c", concurrent_child_code, json.dumps({**base_cfg, "role": "worker2", "variant": "v35_base"})],
            cwd=str(REPO_ROOT), env=env_child, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        out1, err1 = p1.communicate(timeout=30)
        out2, err2 = p2.communicate(timeout=30)
        assert p1.returncode == 0, f"{tag} worker1 failed: {err1}"
        assert p2.returncode == 0, f"{tag} worker2 failed: {err2}"
        # Shared staging root remains owned by parent until quiescent archive finalization!
        assert (run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).is_dir()
        assert list((run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME).iterdir()) == []
        comm1 = json.loads(out1.strip().splitlines()[-1])
        comm2 = json.loads(out2.strip().splitlines()[-1])
        for v_c, c_obj in (("round10_unified", comm1), ("v35_base", comm2)):
            mod._record_completed_job_in_ledger(
                h,
                job_path=run_d / "jobs" / v_c / f"{job_key}.json",
                commit_path=run_d / "commitments" / f"{v_c}__{job_key}.json",
                predictions_dir=run_d / "predictions",
                comm=c_obj,
            )
        _, _, kw_v, hooks = _finish_archive_and_verify(
            run_d, reg_d, h, {"round10_unified": comm1, "v35_base": comm2}, with_prefix=with_prefix
        )
        completed_archives[with_prefix] = (run_d, reg_d, kw_v, hooks)

    # --- PART B: AUD10-M1E-P1-01 — ALL 8 Contradictory Remnant Negative Constructions + Controls ---
    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        # B1 & B2: Missing-commitment reconstruction (`_reconstruct_commitment_from_unrecorded_job`)
        for bad_kind in ("foreign_file", "differing_staged_job", "clean_matching"):
            run_b = tmp_path / f"rec_nocomm_{mode}_{bad_kind}"
            reg_b = tmp_path / f"reg_rec_nocomm_{mode}_{bad_kind}"
            hb1 = mod._acquire_one_shot_execution_claim(
                run_b, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b
            )
            n_b1 = hb1.run_nonce
            pf_b, pp_b = _make_pred_and_pref(with_prefix)
            rec_b = _make_record(
                "round10_unified", pf_b, claim_id=hb1.claim_id, claim_nonce=n_b1, with_prefix=with_prefix
            )
            jp_b = run_b / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_b = run_b / "commitments" / f"round10_unified__{job_key}.json"
            _, _, _ = mod.publish_sealed_job_artifacts(
                pred=pf_b, record=rec_b, provenance=prov, claim_id=hb1.claim_id, claim_nonce=n_b1,
                suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                runtime_sec=1.0, predictions_dir=run_b / "predictions", job_path=jp_b, commit_path=cp_b,
                pred_pref=pp_b, prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            cp_b.unlink()
            stage_b = run_b / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            stage_b.mkdir(parents=True, exist_ok=True)
            if bad_kind == "foreign_file":
                ev_p = stage_b / "foreign_remnant.txt"
                ev_p.write_text("contradictory foreign evidence", encoding="utf-8")
            elif bad_kind == "differing_staged_job":
                ev_p = stage_b / "job.json"
                tampered_j = json.loads(jp_b.read_text(encoding="utf-8"))
                tampered_j["runtime_sec"] = 999.0
                ev_p.write_text(json.dumps(tampered_j, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                ev_p = stage_b / "job.json"
                ev_p.write_bytes(jp_b.read_bytes())

            mod._mark_one_shot_claim_interrupted(hb1, reason=f"nocomm_{bad_kind}")
            hb1.release()
            hb2 = mod._acquire_one_shot_execution_claim(
                run_b, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_b
            )
            task_b = [{
                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                "job_path": str(jp_b), "commit_path": str(cp_b),
            }]
            if bad_kind != "clean_matching":
                try:
                    with pytest.raises(RuntimeError, match="Refusing recovery cleanup"):
                        mod._adopt_unrecorded_prior_checkpoints(
                            task_b, claim_handle=hb2, ext_ledger={}, predictions_dir=run_b / "predictions",
                            provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                        )
                    # Conflicting evidence MUST be preserved AND commit_path MUST NOT have been created!
                    assert ev_p.is_file(), f"{mode}/{bad_kind}: contradictory evidence was deleted!"
                    assert not cp_b.exists(), f"{mode}/{bad_kind}: commit_path written despite bad staging!"
                finally:
                    hb2.release()
            else:
                rem_b, ad_b, n_ad_b, _ = mod._adopt_unrecorded_prior_checkpoints(
                    task_b, claim_handle=hb2, ext_ledger={}, predictions_dir=run_b / "predictions",
                    provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                )
                assert n_ad_b == 1 and len(rem_b) == 0 and cp_b.is_file() and not stage_b.exists()
                _finish_archive_and_verify(
                    run_b, reg_b, hb2, {"round10_unified": ad_b[("round10_unified", law_id, draw_idx, ctrl)]},
                    with_prefix=with_prefix,
                )

        # B3 & B4: Previously ledgered job (with actual claim release, recovery claim, & `_load_completed_jobs_ledger`!)
        for bad_kind in ("foreign_file", "contradicting_bundle", "clean_matching_bundle"):
            run_l = tmp_path / f"rec_ledgered_{mode}_{bad_kind}"
            reg_l = tmp_path / f"reg_rec_ledgered_{mode}_{bad_kind}"
            hl1 = mod._acquire_one_shot_execution_claim(
                run_l, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_l
            )
            n_l1 = hl1.run_nonce
            pf_l, pp_l = _make_pred_and_pref(with_prefix)
            rec_l = _make_record(
                "round10_unified", pf_l, claim_id=hl1.claim_id, claim_nonce=n_l1, with_prefix=with_prefix
            )
            jp_l = run_l / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_l = run_l / "commitments" / f"round10_unified__{job_key}.json"
            _, comm_l, _ = mod.publish_sealed_job_artifacts(
                pred=pf_l, record=rec_l, provenance=prov, claim_id=hl1.claim_id, claim_nonce=n_l1,
                suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                runtime_sec=1.0, predictions_dir=run_l / "predictions", job_path=jp_l, commit_path=cp_l,
                pred_pref=pp_l, prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            mod._record_completed_job_in_ledger(
                hl1, job_path=jp_l, commit_path=cp_l, predictions_dir=run_l / "predictions", comm=comm_l
            )
            stage_l = run_l / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            stage_l.mkdir(parents=True, exist_ok=True)
            live_j_obj = json.loads(jp_l.read_text(encoding="utf-8"))
            pref_name_l = (
                live_j_obj["capture_shift_batch_indep"]["prefix_artifact"]["npz_file"]
                if with_prefix else None
            )
            pref_sha_l = (
                live_j_obj["capture_shift_batch_indep"]["prefix_artifact"]["npz_file_sha256"]
                if with_prefix else None
            )
            bundle_l = mod._expected_publication_bundle_fields(
                variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                claim_id=hl1.claim_id, claim_nonce=n_l1, provenance=prov, study_id=sid,
                study_input_digest=sdig, npz_file=comm_l["npz_file"], npz_file_sha256=comm_l["npz_file_sha256"],
                prefix_npz_file=pref_name_l, prefix_npz_file_sha256=pref_sha_l,
                job_file_sha256=mod._sha256_file(jp_l), commit_file_sha256=mod._sha256_file(cp_l),
                prediction_digest=comm_l["prediction_digest"], extra_sha256=comm_l["extra_sha256"],
                bundle_sha256=comm_l["bundle_sha256"], runtime_sec=float(comm_l["runtime_sec"]),
            )
            bundle_l["staged_utc"] = mod._utc_now_iso()
            if bad_kind == "foreign_file":
                ev_l = stage_l / "rogue_ledgered.txt"
                ev_l.write_text("rogue ledgered file", encoding="utf-8")
            elif bad_kind == "contradicting_bundle":
                ev_l = stage_l / "publication_bundle.json"
                bad_b = dict(bundle_l)
                bad_b["npz_file_sha256"] = "0" * 64
                ev_l.write_text(json.dumps(bad_b, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            else:
                ev_l = stage_l / "publication_bundle.json"
                ev_l.write_text(json.dumps(bundle_l, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                (stage_l / "job.json").write_bytes(jp_l.read_bytes())

            mod._mark_one_shot_claim_interrupted(hl1, reason=f"ledgered_{bad_kind}")
            hl1.release()
            hl2 = mod._acquire_one_shot_execution_claim(
                run_l, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_l
            )
            ext_ledger_reloaded, _ = mod._load_completed_jobs_ledger(
                hl2.ledger_path,
                expected_claim_id=hl2.claim_id,
                expected_valid_run_nonces=hl2.known_run_nonces,
                expected_count=hl2.completed_jobs_count,
                expected_ledger_sha256=hl2.ledger_sha256,
                expected_ledger_size_bytes=hl2.ledger_size_bytes,
                expected_chain_sha256=hl2.ledger_chain_sha256,
                allow_one_unanchored_tail=False,
            )
            task_l = [{
                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                "job_path": str(jp_l), "commit_path": str(cp_l),
            }]
            if bad_kind != "clean_matching_bundle":
                try:
                    with pytest.raises(RuntimeError, match="Refusing recovery cleanup"):
                        mod._adopt_unrecorded_prior_checkpoints(
                            task_l, claim_handle=hl2, ext_ledger=ext_ledger_reloaded,
                            predictions_dir=run_l / "predictions", provenance=prov,
                            study_digest_resolver=lambda lid, di, ck: sdig,
                        )
                    assert ev_l.is_file(), f"{mode}/{bad_kind}: ledgered contradictory staging evidence deleted!"
                finally:
                    hl2.release()
            else:
                rem_l, _, n_ad_l, _ = mod._adopt_unrecorded_prior_checkpoints(
                    task_l, claim_handle=hl2, ext_ledger=ext_ledger_reloaded,
                    predictions_dir=run_l / "predictions", provenance=prov,
                    study_digest_resolver=lambda lid, di, ck: sdig,
                )
                assert n_ad_l == 0 and len(rem_l) == 1 and not stage_l.exists()
                _finish_archive_and_verify(
                    run_l, reg_l, hl2, {"round10_unified": comm_l}, with_prefix=with_prefix
                )

    # --- PART C: AUD10-M1G-P2-01 — Empty Staging Root + Abandoned Hidden Temp Rejection + Cleanup ---
    for with_prefix in (False, True):
        run_c, _, kw_c, hooks_c = completed_archives[with_prefix]
        # 1. Empty `.job_publication_staging` root alone MUST be rejected in BOTH verifier modes!
        empty_stg = run_c / mod.JOB_PUBLICATION_STAGING_DIRNAME
        empty_stg.mkdir(parents=False, exist_ok=False)
        for recomp in (False, True):
            with pytest.raises(mod.SealedVerificationError, match="Leftover uncommitted job publication staging"):
                mod.verify_sealed_run(
                    run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_c
                )
        empty_stg.rmdir()

        # 2. Abandoned hidden temp files in root, predictions, batch_indep, jobs, commitments, operational_errors
        temp_targets = [
            run_c / ".run_meta.json.tmp.99999.1",
            run_c / "predictions" / ".round10_unified__law_m1h__d0__factual.npz.tmp.99999.1",
            run_c / "jobs" / "round10_unified" / f".{job_key}.json.tmp.99999.1",
            run_c / "commitments" / f".round10_unified__{job_key}.json.tmp.99999.1",
        ]
        if with_prefix:
            temp_targets.append(
                run_c / "batch_indep_predictions" / ".round10_unified__law_m1h__d0__capture_shift_prefix.npz.tmp.99999.1"
            )
        for tmp_f in temp_targets:
            tmp_f.write_text("abandoned temp", encoding="utf-8")
            try:
                for recomp in (False, True):
                    with pytest.raises(mod.SealedVerificationError, match="Abandoned temporary"):
                        mod.verify_sealed_run(
                            run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_c
                        )
            finally:
                tmp_f.unlink()

        # 3. Legitimate operational_errors/*.error.json MUST pass BOTH verifiers, while hidden temp inside it FAILS!
        op_dir = run_c / mod.OPERATIONAL_ERRORS_DIRNAME
        op_dir.mkdir(exist_ok=True)
        op_legit = op_dir / f"round10_unified__{job_key}__deadbeef.error.json"
        op_legit.write_text('{"status":"error"}\n', encoding="utf-8")
        assert mod.verify_sealed_run(run_c, recompute_scorecard=False, **kw_c)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_c, recompute_scorecard=True, **hooks_c, **kw_c)["oracle_rescore_verified"] is True
        op_tmp = op_dir / ".err.tmp.99999.1"
        op_tmp.write_text("bad", encoding="utf-8")
        for recomp in (False, True):
            with pytest.raises(mod.SealedVerificationError, match="Abandoned temporary"):
                mod.verify_sealed_run(
                    run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_c
                )
        op_tmp.unlink()

    # 4. Real child-process `os._exit(137)` AFTER `os.fsync` BEFORE `os.replace` -> recovery cleans dead temp!
    child_pre_replace_crash = r"""
import json, os, sys
from pathlib import Path
from scripts.swarm import run_r10_sealed_eval as mod
from tests.test_r10_sealed_runner import _mock_pred, _stamp_mock_sealed_job_prov

cfg = json.loads(sys.argv[1])
run_d = Path(cfg["run_dir"])
prov = cfg["prov"]
law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
sid, sdig = cfg["sid"], cfg["sdig"]
job_key = f"{law_id}__d{draw_idx}__{ctrl}"
pred = _mock_pred("S3")
rec = {
    "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok", "error": None, "traceback": None,
    "variant": "round10_unified", "seed": 0, "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
    "study_id": sid, "study_input_digest": sdig, "commit_sha": prov["git_head"],
    "worktree_content_sha256": prov["worktree_content_sha256"], "claim_id": cfg["claim_id"],
    "claim_nonce": cfg["claim_nonce"], "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
    "oracle": {"horizon": None},
    "validation": {"validate_ok": True, "full_arg_validated": True, "strict_digest_ok": True,
                   "digest_sha256": str(pred.digest(sid, "round10_unified", version="v3", strict=True)), "state": "S3"},
    "decision": {"abstained": False},
    "metrics": {"ate_pred": float(pred.ate), "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low), "ate_ci_high": float(pred.ate_ci_high)},
    "arrays": {"mu0_pred": pred.mu0.tolist(), "mu1_pred": pred.mu1.tolist(), "cate_pred": pred.cate.tolist()},
    "diagnostics": {"abstained": False},
}
_stamp_mock_sealed_job_prov(rec, prov=prov, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_digest=sdig)

orig_replace = os.replace
def _crash_before_live_npz_replace(src, dst):
    if Path(dst).parent.name == "predictions" and Path(dst).suffix == ".npz":
        os._exit(137)
    return orig_replace(src, dst)
os.replace = _crash_before_live_npz_replace

mod.publish_sealed_job_artifacts(
    pred=pred, record=rec, provenance=prov, claim_id=cfg["claim_id"], claim_nonce=cfg["claim_nonce"],
    suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
    study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True, runtime_sec=1.0,
    predictions_dir=run_d / "predictions",
    job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
    commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
)
"""
    run_tmpc = tmp_path / "pre_replace_crash"
    reg_tmpc = tmp_path / "reg_pre_replace_crash"
    ht1 = mod._acquire_one_shot_execution_claim(
        run_tmpc, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_tmpc
    )
    nt1 = ht1.run_nonce
    cp_tr = subprocess.run(
        [sys.executable, "-c", child_pre_replace_crash, json.dumps({
            "run_dir": str(run_tmpc), "prov": prov, "claim_id": ht1.claim_id, "claim_nonce": nt1,
            "law_id": law_id, "draw_idx": draw_idx, "ctrl": ctrl, "sid": sid, "sdig": sdig,
        })],
        cwd=str(REPO_ROOT), env=env_child, capture_output=True, text=True, check=False,
    )
    assert cp_tr.returncode == 137
    abandoned_tmps = [p for p in (run_tmpc / "predictions").iterdir() if p.name.startswith(".")]
    assert len(abandoned_tmps) == 1, f"Expected 1 abandoned temp file before recovery, got {abandoned_tmps}"
    mod._mark_one_shot_claim_interrupted(ht1, reason="pre_replace_crash")
    ht1.release()
    ht2 = mod._acquire_one_shot_execution_claim(
        run_tmpc, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_tmpc
    )
    rem_t, ad_t, n_ad_t, _ = mod._adopt_unrecorded_prior_checkpoints(
        [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
          "job_path": str(run_tmpc / "jobs" / "round10_unified" / f"{job_key}.json"),
          "commit_path": str(run_tmpc / "commitments" / f"round10_unified__{job_key}.json")}],
        claim_handle=ht2, ext_ledger={}, predictions_dir=run_tmpc / "predictions",
        provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
    )
    assert n_ad_t == 1 and len(rem_t) == 0
    assert [p for p in (run_tmpc / "predictions").iterdir() if p.name.startswith(".")] == []
    _finish_archive_and_verify(
        run_tmpc, reg_tmpc, ht2, {"round10_unified": ad_t[("round10_unified", law_id, draw_idx, ctrl)]},
        with_prefix=False,
    )

    # 5. Transient `OSError` injected at `os.replace` inside `_durable_install_file` MUST immediately unlink `.tmp.`!
    tmp_err_dir = tmp_path / "durable_install_replace_err"
    tmp_err_dir.mkdir(parents=True, exist_ok=True)
    src_f = tmp_err_dir / "src.bin"
    dst_f = tmp_err_dir / "dst.bin"
    src_f.write_bytes(b"durable payload bytes")
    src_sha = mod._sha256_file(src_f)
    orig_os_replace = os.replace

    def _boom_replace(a: Any, b: Any) -> None:
        if Path(b) == dst_f:
            raise OSError("transient_replace_boom")
        orig_os_replace(a, b)

    monkeypatch.setattr(os, "replace", _boom_replace)
    try:
        with pytest.raises(OSError, match="transient_replace_boom"):
            mod._durable_install_file(src_f, dst_f, expected_sha256=src_sha)
    finally:
        monkeypatch.setattr(os, "replace", orig_os_replace)
    assert not dst_f.exists()
    assert [p for p in tmp_err_dir.iterdir() if p.name.startswith(".")] == []

    # --- PART D: AUD10-M1G-P2-02 — Secondary Diagnostic-Storage Failure (Ordinary + Prefix) ---
    orig_install_fn = mod._durable_install_file
    orig_atomic_write = mod._atomic_write_json
    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        run_d = tmp_path / f"diag_fail_{mode}"
        reg_d = tmp_path / f"reg_diag_fail_{mode}"
        h1 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_d
        )
        n1 = h1.run_nonce
        pf_d, pp_d = _make_pred_and_pref(with_prefix)

        class _StubEstD:
            def fit_predict(self, st: Any, seed: int = 0) -> CausalPrediction:
                return pp_d if (with_prefix and st.n_q == k_pref) else pf_d

        truth_d = types.SimpleNamespace(
            tier=mod.SUITE_NAME,
            ate_pop=0.10,
            outcome_scale=1.0,
            eif_se_n=0.05,
            horizon=None,
        )
        synth_law_d = types.SimpleNamespace(
            law_id=law_id,
            family_id="mock_fam",
            stress_family="F2" if with_prefix else "F1",
            evaluation_group="missingness_shift" if with_prefix else "calibration_hte",
            outcome_type="binary",
            modality="tabular_only",
            structurally_identified=True,
            ate_feasible=True,
            ate_infeasibility_kind=None,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=bool(with_prefix),
            draws=(0,),
            has_numeric_notes=False,
            sample_draw=lambda di, _tr=truth_d: (study, _tr),
        )

        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_law_d: [_lw])
        monkeypatch.setattr(mod, "_build_r10_estimator", lambda v: _StubEstD())
        from scripts.swarm import run_r10_dev_sweep as dev_adj_d

        monkeypatch.setattr(
            dev_adj_d,
            "_evaluate_single_prediction",
            lambda **kw: {
                "job_key": job_key, "status": "ok", "variant": kw["variant"],
                "law_id": kw["law"].law_id, "draw_idx": int(kw["draw_idx"]), "control_kind": kw["control_kind"],
                "study_input_digest": kw["study_digest"], "commit_sha": kw["commit_sha"],
                "outcome_type": "binary", "runtime_sec": float(kw["runtime_sec"]),
                "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
                "validation": {
                    "validate_ok": True, "full_arg_validated": True, "strict_digest_ok": True,
                    "digest_sha256": str(kw["pred"].digest(sid, kw["variant"], version="v3", strict=True)),
                    "state": "S3",
                },
                "decision": {"abstained": False},
                "metrics": {
                    "ate_pred": float(kw["pred"].ate), "ate_se": float(kw["pred"].ate_se),
                    "ate_ci_low": float(kw["pred"].ate_ci_low), "ate_ci_high": float(kw["pred"].ate_ci_high),
                },
                "arrays": {
                    "mu0_pred": kw["pred"].mu0.tolist(), "mu1_pred": kw["pred"].mu1.tolist(),
                    "cate_pred": kw["pred"].cate.tolist(),
                },
                "diagnostics": {"abstained": False},
            },
        )
        monkeypatch.setattr(
            dev_adj_d,
            "_compute_estimator_config_sha256",
            lambda est, v: (
                mod.FROZEN_V35_DEFAULT_CONFIG_SHA256
                if v == "v35_base"
                else (mod.FROZEN_R9_DEFAULT_CONFIG_SHA256 if v == "round9_unified" else mod.FROZEN_R10_DEFAULT_CONFIG_SHA256)
            ),
        )

        def _fail_commit_install(src: Path, dst: Path, *, expected_sha256: str) -> None:
            if dst.parent.name == "commitments":
                raise OSError("primary_post_commit_install_io_error")
            orig_install_fn(src, dst, expected_sha256=expected_sha256)

        def _fail_op_diag_write(path: Path, payload: Any, *, sanitize: bool = True) -> None:
            if path.parent.name == mod.OPERATIONAL_ERRORS_DIRNAME:
                raise OSError("diag_disk_full")
            orig_atomic_write(path, payload, sanitize=sanitize)

        jp_d = run_d / "jobs" / "round10_unified" / f"{job_key}.json"
        cp_d = run_d / "commitments" / f"round10_unified__{job_key}.json"
        monkeypatch.setattr(mod, "_durable_install_file", _fail_commit_install)
        monkeypatch.setattr(mod, "_atomic_write_json", _fail_op_diag_write)
        try:
            res_d = mod._worker_run_sealed_estimator_job(
                {
                    "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                    "control_kind": ctrl, "seed": 0, "provenance": prov,
                    "job_path": str(jp_d), "commit_path": str(cp_d),
                    "predictions_dir": str(run_d / "predictions"), "allow_resume": False,
                    "claim_id": h1.claim_id, "claim_nonce": n1,
                    "valid_run_nonces": [n1], "expected_ledger_entry": None,
                }
            )
        finally:
            monkeypatch.setattr(mod, "_durable_install_file", orig_install_fn)
            monkeypatch.setattr(mod, "_atomic_write_json", orig_atomic_write)

        assert res_d["status"] == "error"
        assert res_d["error_phase"] == "post_commit_publication"
        assert res_d["committed_publication_preserved"] is True
        assert res_d["operational_error_persisted"] is False
        assert res_d["operational_error_path"] is None
        assert isinstance(res_d["operational_error_persist_error"], str)
        assert "diag_disk_full" in res_d["operational_error_persist_error"]
        assert "primary_post_commit_install_io_error" in str(res_d["error"])
        # Live job JSON preserved & recoverable!
        assert jp_d.is_file() and json.loads(jp_d.read_text(encoding="utf-8"))["status"] == "ok"

        mod._mark_one_shot_claim_interrupted(h1, reason=f"diag_fail_{mode}")
        h1.release()
        h2 = mod._acquire_one_shot_execution_claim(
            run_d, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_d
        )
        rem_d, ad_d, n_ad_d, _ = mod._adopt_unrecorded_prior_checkpoints(
            [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
              "job_path": str(jp_d), "commit_path": str(cp_d)}],
            claim_handle=h2, ext_ledger={}, predictions_dir=run_d / "predictions",
            provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
        )
        assert n_ad_d == 1 and len(rem_d) == 0
        _finish_archive_and_verify(
            run_d, reg_d, h2, {"round10_unified": ad_d[("round10_unified", law_id, draw_idx, ctrl)]},
            with_prefix=with_prefix,
        )


# ---------------------------------------------------------------------------
# 20. External Astra M1h Re-Audit #1h Regressions (M1i: Cross-Attempt Spawned
#     Quiescence, Unified Strict Marker Auth, Zero rmtree, & Complete Cleanliness)
# ---------------------------------------------------------------------------


def test_astra_m1i_cross_attempt_quiescence_strict_marker_auth_zero_rmtree_and_cleanliness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1G-P1-01 + AUD10-M1E-P1-01 + AUD10-M1G-P2-01 (M1i):
    1. Real `multiprocessing.get_context('spawn')` abrupt parent death (`os._exit(137)`) while
       a spawned worker is paused (a) pre-publication after shared-root check and (b) mid-live
       install with active `.tmp.` file (ordinary + prefix): recovery MUST fail closed with
       `SealedExecutionError` preserving staging & active temp while worker is alive, and MUST
       adopt & verify cleanly once the worker finishes.
    2. Unified strict marker authentication in `_authenticate_and_complete_staged_bundle` (parent
       & worker) rejecting contradictory `manifest_sha256`, `study_id`, `runtime_sec`, and extra
       unknown keys on BOTH unledgered complete-live checkpoints (16/16) AND genuine post-marker-crash
       interrupted publications (4/4), with repeat refusal & evidence preservation.
    3. Post-install staged payload & marker byte verification refusing mutated staged `job.json` or
       mutated `publication_bundle.json` right after final commitment install (4/4).
    4. ZERO `shutil.rmtree` in `run_r10_sealed_eval.py`: bounded uncommitted cleanup preserves foreign
       files across all 4 uncommitted paths (8/8) while cleanly recovering recognized Phase-1 files.
    5. Complete archive cleanliness: visible `*.tmp*` at root/subdirs rejected, leftover
       `.publisher_quiescence.lock` rejected, unconditional offline individual commitment bijection
       enforced without registry (4/4), and pre-scoring finalizer cleans abandoned temps under LOCK_EX.
    """
    import signal
    import time
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    # Source guard: ZERO `rmtree` anywhere in `scripts/swarm/run_r10_sealed_eval.py`!
    sealed_src = (REPO_ROOT / "scripts" / "swarm" / "run_r10_sealed_eval.py").read_text(encoding="utf-8")
    assert "rmtree" not in sealed_src, "run_r10_sealed_eval.py MUST NOT contain any rmtree call!"

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1i", 0, "factual"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    k_pref = 2
    pref_dig = dev_adj._slice_study_query_prefix(study, k_pref).input_digest()

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35),
            mu1=np.full(4, 0.45),
            cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5),
            ate=0.10,
            ate_se=0.05,
            ate_ci_low=0.0,
            ate_ci_high=0.20,
            extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate),
            ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low),
            ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str,
        pred_obj: CausalPrediction,
        *,
        claim_id: str,
        claim_nonce: str,
        with_prefix: bool,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "control_kind": ctrl,
            "study_id": sid,
            "study_input_digest": sdig,
            "commit_sha": prov["git_head"],
            "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": claim_id,
            "claim_nonce": claim_nonce,
            "outcome_type": "binary",
            "has_ctx_notes": False,
            "runtime_sec": 1.0,
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(
                    pred_obj.digest(sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)
                ),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate),
                "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low),
                "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(),
                "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec,
            prov=prov,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=ctrl,
            study_digest=sdig,
            prefix_digest=(pref_dig if (with_prefix and variant == "round10_unified") else ""),
        )
        return rec

    def _finish_archive_and_verify(
        run_d: Path,
        reg_d: Path,
        handle: Any,
        existing_comms: dict[str, dict[str, Any]],
        *,
        with_prefix: bool,
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        commitments = dict(existing_comms)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            if rem_var in commitments:
                continue
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = _make_variant_pred(rem_var)
            rec_v = _make_record(
                rem_var, pred_v, claim_id=handle.claim_id, claim_nonce=handle.run_nonce, with_prefix=with_prefix
            )
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v, record=rec_v, provenance=prov, claim_id=handle.claim_id, claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME, variant=rem_var, law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=is_strict, runtime_sec=1.0,
                predictions_dir=run_d / "predictions", job_path=jp_v, commit_path=cp_v,
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v

        comm_list = sorted(
            commitments.values(),
            key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]),
        )
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 1,
                "n_errors": 0,
                "workers": 2,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None,
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(
            sc_p,
            {
                "suite": mod.SUITE_NAME,
                "generated_utc": now_iso,
                "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
            },
        )
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha,
        )
        handle.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id, has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary", draws=(0,), has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_with_cap(**kw: Any) -> dict[str, Any]:
                out = orig_eval(**kw)
                out["oracle"]["has_unseen_capture_shift"] = True
                return out

            hooks["evaluator_fn"] = _eval_with_cap
        kw_v = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        rep_s = mod.verify_sealed_run(run_d, recompute_scorecard=False, **kw_v)
        assert rep_s["structural_integrity_verified"] is True and rep_s["n_jobs_validated"] == 3
        rep_f = mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **kw_v)
        assert rep_f["oracle_rescore_verified"] is True and rep_f["n_jobs_scored"] == 3
        return comm_sha, claim_sha, kw_v, hooks

    env_child = dict(os.environ)
    env_child["PYTHONPATH"] = str(REPO_ROOT)
    env_child["PYTHONDONTWRITEBYTECODE"] = "1"

    # --- PART A: AUD10-M1G-P1-01 — Real `spawn` ProcessPoolExecutor Abrupt Parent Death (Ordinary + Prefix) ---
    # Write a small importable helper script in tmp_path so `mp.get_context("spawn")` can pickle the worker!
    spawn_harness = tmp_path / "m1i_spawn_parent_death.py"
    spawn_harness.write_text(
        r'''
import hashlib, json, multiprocessing as mp, os, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod
from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy
from scripts.swarm import run_r10_dev_sweep as dev_adj, run_r10_sealed_eval as mod
from tests.test_r10_sealed_runner import _mock_pred


def _spawned_worker(cfg):
    run_d = Path(cfg["run_dir"])
    sync_d = Path(cfg["sync_dir"])
    pause_mode = cfg["pause_mode"]
    with_prefix = bool(cfg["with_prefix"])
    prov = cfg["prov"]
    law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
    sid = cfg["sid"]
    k_pref = int(cfg["k_pref"])
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    paused_flag = sync_d / "worker_paused.json"
    release_flag = sync_d / "release_worker.flag"

    study = FactualStudy(
        study_id=sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8), Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4, X_manual_ctx=np.zeros((8, 2), dtype=np.float64), X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    pf = _mock_pred("S3")
    pp = None
    if with_prefix:
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64), mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64), propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate), ate_se=float(pf.ate_se), ate_ci_low=float(pf.ate_ci_low), ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )

    class _StubEst:
        def fit_predict(self, st, seed=0):
            return pp if (with_prefix and st.n_q == k_pref) else pf

    truth = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)
    lw = types.SimpleNamespace(
        law_id=law_id, family_id="mock_fam", stress_family=("F2" if with_prefix else "F1"),
        evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
        outcome_type="binary", modality="tabular_only", structurally_identified=True,
        ate_feasible=True, ate_infeasibility_kind=None, cate_feasible=True,
        cate_is_null_or_underpowered=False, has_unseen_capture_shift=with_prefix,
        draws=(0,), has_numeric_notes=False, sample_draw=lambda di: (study, truth),
    )
    dgps_mod.get_adversarial_healthcare_r10_sealed_eval_laws = lambda: [lw]
    mod._build_r10_estimator = lambda v: _StubEst()
    dev_adj._evaluate_single_prediction = lambda **kw: {
        "job_key": job_key, "status": "ok", "variant": kw["variant"],
        "law_id": kw["law"].law_id, "draw_idx": int(kw["draw_idx"]), "control_kind": kw["control_kind"],
        "study_input_digest": kw["study_digest"], "commit_sha": kw["commit_sha"],
        "outcome_type": "binary", "runtime_sec": float(kw["runtime_sec"]),
        "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
        "validation": {
            "validate_ok": True, "full_arg_validated": True, "strict_digest_ok": True,
            "digest_sha256": str(kw["pred"].digest(sid, kw["variant"], version="v3", strict=True)), "state": "S3",
        },
        "decision": {"abstained": False},
        "metrics": {"ate_pred": float(kw["pred"].ate), "ate_se": float(kw["pred"].ate_se),
                    "ate_ci_low": float(kw["pred"].ate_ci_low), "ate_ci_high": float(kw["pred"].ate_ci_high)},
        "arrays": {"mu0_pred": kw["pred"].mu0.tolist(), "mu1_pred": kw["pred"].mu1.tolist(), "cate_pred": kw["pred"].cate.tolist()},
        "diagnostics": {"abstained": False},
    }
    dev_adj._compute_estimator_config_sha256 = lambda est, v: (
        mod.FROZEN_V35_DEFAULT_CONFIG_SHA256
        if v == "v35_base"
        else (mod.FROZEN_R9_DEFAULT_CONFIG_SHA256 if v == "round9_unified" else mod.FROZEN_R10_DEFAULT_CONFIG_SHA256)
    )

    def _wait_release():
        paused_flag.write_text(json.dumps({"worker_pid": os.getpid()}), encoding="utf-8")
        deadline = time.monotonic() + 25.0
        while not release_flag.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for release_worker.flag")
            time.sleep(0.01)

    if pause_mode == "after_root_check":
        orig_mkdir = Path.mkdir
        paused_once = [False]
        def _hook_mkdir(self, *a, **kw):
            res = orig_mkdir(self, *a, **kw)
            if not paused_once[0] and self.name == mod.JOB_PUBLICATION_STAGING_DIRNAME:
                paused_once[0] = True
                _wait_release()
            return res
        Path.mkdir = _hook_mkdir
    elif pause_mode == "before_live_npz_replace":
        orig_replace = os.replace
        paused_once = [False]
        def _hook_replace(src, dst):
            if not paused_once[0] and Path(dst).parent.name == "predictions" and Path(dst).suffix == ".npz":
                paused_once[0] = True
                _wait_release()
            return orig_replace(src, dst)
        os.replace = _hook_replace

    res = mod._worker_run_sealed_estimator_job({
        "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
        "seed": 0, "provenance": prov,
        "job_path": str(run_d / "jobs" / "round10_unified" / f"{job_key}.json"),
        "commit_path": str(run_d / "commitments" / f"round10_unified__{job_key}.json"),
        "predictions_dir": str(run_d / "predictions"), "allow_resume": False,
        "claim_id": cfg["claim_id"], "claim_nonce": cfg["claim_nonce"],
        "valid_run_nonces": [cfg["claim_nonce"]], "expected_ledger_entry": None,
    })
    (sync_d / "worker_result.json").write_text(json.dumps(res), encoding="utf-8")
    return res


def main():
    cfg = json.loads(sys.argv[1])
    run_d = Path(cfg["run_dir"])
    reg_d = Path(cfg["reg_dir"])
    sync_d = Path(cfg["sync_dir"])
    h = mod._acquire_one_shot_execution_claim(
        run_d, provenance=cfg["prov"], resume_interrupted_run=False, _claim_root_override=reg_d
    )
    mod._durable_mkdir(run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME)
    cfg["claim_id"] = h.claim_id
    cfg["claim_nonce"] = h.run_nonce
    (sync_d / "parent_claim.json").write_text(
        json.dumps({"claim_id": h.claim_id, "claim_nonce": h.run_nonce, "parent_pid": os.getpid()}),
        encoding="utf-8",
    )
    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
    pool.submit(_spawned_worker, cfg)
    paused_flag = sync_d / "worker_paused.json"
    deadline = time.monotonic() + 25.0
    while not paused_flag.exists():
        if time.monotonic() > deadline:
            os._exit(99)
        time.sleep(0.01)
    # Abrupt parent death WITHOUT shutting down the spawned ProcessPoolExecutor!
    os._exit(137)


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    env_spawn = dict(env_child)
    env_spawn["PYTHONPATH"] = f"{REPO_ROOT}:{tmp_path}"
    completed_clean_archives: dict[bool, tuple[Path, Path, dict[str, Any], dict[str, Any]]] = {}

    for pause_mode in ("after_root_check", "before_live_npz_replace"):
        for with_prefix in (False, True):
            tag = f"spawn_die_{pause_mode}_{'pref' if with_prefix else 'ord'}"
            run_s = tmp_path / tag
            reg_s = tmp_path / f"reg_{tag}"
            sync_s = tmp_path / f"sync_{tag}"
            sync_s.mkdir(parents=True, exist_ok=True)
            cfg_s = {
                "run_dir": str(run_s), "reg_dir": str(reg_s), "sync_dir": str(sync_s),
                "pause_mode": pause_mode, "with_prefix": with_prefix, "prov": prov,
                "law_id": law_id, "draw_idx": draw_idx, "ctrl": ctrl, "sid": sid, "k_pref": k_pref,
            }
            p_par = subprocess.Popen(
                [sys.executable, str(spawn_harness), json.dumps(cfg_s)],
                cwd=str(REPO_ROOT), env=env_spawn,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            par_rc = p_par.wait(timeout=30)
            assert par_rc == 137, f"{tag}: expected parent 137, got {par_rc}"
            w_info = json.loads((sync_s / "worker_paused.json").read_text(encoding="utf-8"))
            p_info = json.loads((sync_s / "parent_claim.json").read_text(encoding="utf-8"))
            w_pid = int(w_info["worker_pid"])
            assert mod._pid_is_alive(w_pid), f"{tag}: spawned worker {w_pid} unexpectedly dead"

            try:
                # While spawned worker is ALIVE: recovery claim acquisition & temp cleanup MUST FAIL CLOSED!
                with pytest.raises(mod.SealedExecutionError, match="active publisher"):
                    mod._acquire_one_shot_execution_claim(
                        run_s, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_s
                    )
                with pytest.raises(mod.SealedExecutionError, match="active publisher"):
                    mod._cleanup_abandoned_install_temp_files(run_s)
                with pytest.raises(mod.SealedExecutionError, match="active publisher"):
                    mod._finalize_archive_cleanliness_before_scoring(run_s)
                # Shared staging root & any active installation temp MUST be 100% preserved!
                assert (run_s / mod.JOB_PUBLICATION_STAGING_DIRNAME).is_dir()
                if pause_mode == "before_live_npz_replace":
                    active_tmps = [p for p in (run_s / "predictions").iterdir() if p.name.startswith(".")]
                    assert len(active_tmps) == 1, f"{tag}: active temp was deleted prematurely!"
            finally:
                # Release spawned worker and wait for it to finish & drop LOCK_SH!
                (sync_s / "release_worker.flag").write_text("go", encoding="utf-8")
                dl = time.monotonic() + 25.0
                while not (sync_s / "worker_result.json").exists():
                    assert time.monotonic() < dl, f"{tag}: spawned worker did not complete"
                    time.sleep(0.02)
                # Wait briefly for worker process to release LOCK_SH & exit cleanly
                dl_exit = time.monotonic() + 15.0
                while mod._pid_is_alive(w_pid) and time.monotonic() < dl_exit:
                    time.sleep(0.02)
                if mod._pid_is_alive(w_pid):
                    # Spawned pool worker stays idle waiting on dead pool pipe after finishing `_worker_run_sealed_estimator_job`
                    # (its `_publisher_shared_guard` has ALREADY released `LOCK_SH` in `finally:`!)
                    try:
                        os.kill(w_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            w_res = json.loads((sync_s / "worker_result.json").read_text(encoding="utf-8"))
            assert w_res["status"] == "ok", f"{tag}: spawned worker failed instead of succeeding: {w_res}"

            # Now publisher quiescence IS established: recovery adopts committed job cleanly WITHOUT re-fitting!
            h2 = mod._acquire_one_shot_execution_claim(
                run_s, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_s
            )
            rem_s, ad_s, n_ad_s, _ = mod._adopt_unrecorded_prior_checkpoints(
                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                  "job_path": str(run_s / "jobs" / "round10_unified" / f"{job_key}.json"),
                  "commit_path": str(run_s / "commitments" / f"round10_unified__{job_key}.json")}],
                claim_handle=h2, ext_ledger={}, predictions_dir=run_s / "predictions",
                provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
            )
            assert n_ad_s == 1 and len(rem_s) == 0
            r10_c = ad_s[("round10_unified", law_id, draw_idx, ctrl)]
            assert r10_c["claim_id"] == p_info["claim_id"] and r10_c["claim_nonce"] == p_info["claim_nonce"]
            _, _, kw_s, hooks_s = _finish_archive_and_verify(
                run_s, reg_s, h2, {"round10_unified": r10_c}, with_prefix=with_prefix
            )
            if pause_mode == "after_root_check":
                completed_clean_archives[with_prefix] = (run_s, reg_s, kw_s, hooks_s)

    # --- PART B: AUD10-M1E-P1-01 — Unified Strict Marker Auth + Post-Install Byte Auth + 0 rmtree ---
    truth_b = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)
    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        pf_b, pp_b = _make_pred_and_pref(with_prefix)
        synth_lw = types.SimpleNamespace(
            law_id=law_id, family_id="mock_fam", stress_family=("F2" if with_prefix else "F1"),
            evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
            outcome_type="binary", modality="tabular_only", structurally_identified=True,
            ate_feasible=True, ate_infeasibility_kind=None, cate_feasible=True,
            cate_is_null_or_underpowered=False, has_unseen_capture_shift=bool(with_prefix),
            draws=(0,), has_numeric_notes=False, sample_draw=lambda di, _tr=truth_b: (study, _tr),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_lw: [_lw])

        # B1: Unledgered complete-live surviving marker with ALL 4 Astra §5.6 discrepancies (parent + worker)
        for mut_kind in ("manifest_sha256", "study_id", "runtime_sec", "extra_field"):
            run_m = tmp_path / f"b1_live_marker_{mode}_{mut_kind}"
            reg_m = tmp_path / f"reg_b1_{mode}_{mut_kind}"
            hm1 = mod._acquire_one_shot_execution_claim(
                run_m, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_m
            )
            nm1 = hm1.run_nonce
            rec_m = _make_record("round10_unified", pf_b, claim_id=hm1.claim_id, claim_nonce=nm1, with_prefix=with_prefix)
            jp_m = run_m / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_m = run_m / "commitments" / f"round10_unified__{job_key}.json"
            _, comm_m, _ = mod.publish_sealed_job_artifacts(
                pred=pf_b, record=rec_m, provenance=prov, claim_id=hm1.claim_id, claim_nonce=nm1,
                suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                runtime_sec=1.0, predictions_dir=run_m / "predictions", job_path=jp_m, commit_path=cp_m,
                pred_pref=pp_b, prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            stage_m = run_m / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            stage_m.mkdir(parents=True, exist_ok=True)
            live_jm = json.loads(jp_m.read_text(encoding="utf-8"))
            bdoc_m = mod._expected_publication_bundle_fields(
                variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                claim_id=hm1.claim_id, claim_nonce=nm1, provenance=prov, study_id=sid,
                study_input_digest=sdig, npz_file=comm_m["npz_file"], npz_file_sha256=comm_m["npz_file_sha256"],
                prefix_npz_file=(live_jm["capture_shift_batch_indep"]["prefix_artifact"]["npz_file"] if with_prefix else None),
                prefix_npz_file_sha256=(live_jm["capture_shift_batch_indep"]["prefix_artifact"]["npz_file_sha256"] if with_prefix else None),
                job_file_sha256=mod._sha256_file(jp_m), commit_file_sha256=mod._sha256_file(cp_m),
                prediction_digest=comm_m["prediction_digest"], extra_sha256=comm_m["extra_sha256"],
                bundle_sha256=comm_m["bundle_sha256"], runtime_sec=float(comm_m["runtime_sec"]),
            )
            bdoc_m["staged_utc"] = mod._utc_now_iso()
            if mut_kind == "manifest_sha256":
                bdoc_m["manifest_sha256"] = "f" * 64
            elif mut_kind == "study_id":
                bdoc_m["study_id"] = "wrong_study_id"
            elif mut_kind == "runtime_sec":
                bdoc_m["runtime_sec"] = 999.0
            else:
                bdoc_m["unexpected_extra"] = "tampered"
            bp_m = stage_m / "publication_bundle.json"
            bp_m.write_text(json.dumps(bdoc_m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            bp_sha_orig = mod._sha256_file(bp_m)
            mod._mark_one_shot_claim_interrupted(hm1, reason=f"b1_{mut_kind}")
            hm1.release()

            hm2 = mod._acquire_one_shot_execution_claim(
                run_m, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_m
            )
            try:
                # Parent synchronous adoption MUST refuse TWICE & preserve contradictory marker!
                for _attempt in range(2):
                    with pytest.raises(RuntimeError, match="publication_bundle.json"):
                        mod._adopt_unrecorded_prior_checkpoints(
                            [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                              "control_kind": ctrl, "job_path": str(jp_m), "commit_path": str(cp_m)}],
                            claim_handle=hm2, ext_ledger={}, predictions_dir=run_m / "predictions",
                            provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                        )
                    assert bp_m.is_file() and mod._sha256_file(bp_m) == bp_sha_orig
                # Worker recovery MUST ALSO refuse TWICE & preserve contradictory marker!
                for _attempt in range(2):
                    with pytest.raises(RuntimeError, match="publication_bundle.json"):
                        mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_m), "commit_path": str(cp_m),
                            "predictions_dir": str(run_m / "predictions"), "allow_resume": True,
                            "claim_id": hm2.claim_id, "claim_nonce": hm2.run_nonce,
                            "valid_run_nonces": list(hm2.known_run_nonces), "expected_ledger_entry": None,
                        })
                    assert bp_m.is_file() and mod._sha256_file(bp_m) == bp_sha_orig
            finally:
                hm2.release()

        # B2: Genuine post-marker-crash interrupted publication (ZERO live artifacts) with contradictory manifest_sha256
        run_b2 = tmp_path / f"b2_post_marker_crash_{mode}"
        reg_b2 = tmp_path / f"reg_b2_{mode}"
        hb2_1 = mod._acquire_one_shot_execution_claim(
            run_b2, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b2
        )
        nb2_1 = hb2_1.run_nonce
        rec_b2 = _make_record("round10_unified", pf_b, claim_id=hb2_1.claim_id, claim_nonce=nb2_1, with_prefix=with_prefix)
        jp_b2 = run_b2 / "jobs" / "round10_unified" / f"{job_key}.json"
        cp_b2 = run_b2 / "commitments" / f"round10_unified__{job_key}.json"
        orig_inst_b2 = mod._install_committed_publication_bundle
        monkeypatch.setattr(mod, "_install_committed_publication_bundle", lambda **kw: (_ for _ in ()).throw(RuntimeError("stop_right_after_bundle")))
        try:
            with pytest.raises(RuntimeError, match="stop_right_after_bundle"):
                mod.publish_sealed_job_artifacts(
                    pred=pf_b, record=rec_b2, provenance=prov, claim_id=hb2_1.claim_id, claim_nonce=nb2_1,
                    suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                    control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                    runtime_sec=1.0, predictions_dir=run_b2 / "predictions", job_path=jp_b2, commit_path=cp_b2,
                    pred_pref=pp_b, prefix_study_id=(sid if with_prefix else None),
                    prefix_study_input_digest=(pref_dig if with_prefix else None),
                    prefix_k=(k_pref if with_prefix else None),
                )
        finally:
            monkeypatch.setattr(mod, "_install_committed_publication_bundle", orig_inst_b2)
        assert not jp_b2.exists() and not cp_b2.exists()
        bp_b2 = run_b2 / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}" / "publication_bundle.json"
        b2_obj = json.loads(bp_b2.read_text(encoding="utf-8"))
        b2_obj["manifest_sha256"] = "e" * 64
        bp_b2.write_text(json.dumps(b2_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        bp_b2_sha = mod._sha256_file(bp_b2)
        mod._mark_one_shot_claim_interrupted(hb2_1, reason="b2_manifest_mismatch")
        hb2_1.release()
        hb2_2 = mod._acquire_one_shot_execution_claim(
            run_b2, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_b2
        )
        try:
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="contradicting publication_bundle.json field 'manifest_sha256'"):
                    mod._adopt_unrecorded_prior_checkpoints(
                        [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                          "control_kind": ctrl, "job_path": str(jp_b2), "commit_path": str(cp_b2)}],
                        claim_handle=hb2_2, ext_ledger={}, predictions_dir=run_b2 / "predictions",
                        provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                    )
                assert bp_b2.is_file() and mod._sha256_file(bp_b2) == bp_b2_sha and not jp_b2.exists()
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="contradicting publication_bundle.json field 'manifest_sha256'"):
                    mod._worker_run_sealed_estimator_job({
                        "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                        "control_kind": ctrl, "seed": 0, "provenance": prov,
                        "job_path": str(jp_b2), "commit_path": str(cp_b2),
                        "predictions_dir": str(run_b2 / "predictions"), "allow_resume": True,
                        "claim_id": hb2_2.claim_id, "claim_nonce": hb2_2.run_nonce,
                        "valid_run_nonces": list(hb2_2.known_run_nonces), "expected_ledger_entry": None,
                    })
                assert bp_b2.is_file() and mod._sha256_file(bp_b2) == bp_b2_sha and not jp_b2.exists()
        finally:
            hb2_2.release()

        # B3: Post-install staging mutation right after final commitment install before cleanup (Astra §5.9)
        orig_dur_inst = mod._durable_install_file
        for mut_target in ("marker_manifest", "staged_job_bytes"):
            run_b3 = tmp_path / f"b3_post_install_mut_{mode}_{mut_target}"
            reg_b3 = tmp_path / f"reg_b3_{mode}_{mut_target}"
            hb3 = mod._acquire_one_shot_execution_claim(
                run_b3, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b3
            )
            rec_b3 = _make_record("round10_unified", pf_b, claim_id=hb3.claim_id, claim_nonce=hb3.run_nonce, with_prefix=with_prefix)
            jp_b3 = run_b3 / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_b3 = run_b3 / "commitments" / f"round10_unified__{job_key}.json"
            stage_b3 = run_b3 / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"

            def _mutate_after_commit_install(src: Path, dst: Path, *, expected_sha256: str, _mt: str = mut_target, _sd: Path = stage_b3) -> None:
                orig_dur_inst(src, dst, expected_sha256=expected_sha256)
                if dst.parent.name == "commitments":
                    if _mt == "marker_manifest":
                        bp3 = _sd / "publication_bundle.json"
                        bd3 = json.loads(bp3.read_text(encoding="utf-8"))
                        bd3["manifest_sha256"] = "d" * 64
                        bp3.write_text(json.dumps(bd3, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    else:
                        (_sd / "job.json").write_text('{"mutated": true}\n', encoding="utf-8")

            monkeypatch.setattr(mod, "_durable_install_file", _mutate_after_commit_install)
            try:
                with pytest.raises(RuntimeError, match="Refusing (staging|recovery) cleanup"):
                    mod.publish_sealed_job_artifacts(
                        pred=pf_b, record=rec_b3, provenance=prov, claim_id=hb3.claim_id, claim_nonce=hb3.run_nonce,
                        suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                        control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                        runtime_sec=1.0, predictions_dir=run_b3 / "predictions", job_path=jp_b3, commit_path=cp_b3,
                        pred_pref=pp_b, prefix_study_id=(sid if with_prefix else None),
                        prefix_study_input_digest=(pref_dig if with_prefix else None),
                        prefix_k=(k_pref if with_prefix else None),
                    )
                # Mutated staging evidence MUST be preserved untouched!
                assert (stage_b3 / "publication_bundle.json").is_file()
                assert (stage_b3 / "job.json").is_file()
            finally:
                monkeypatch.setattr(mod, "_durable_install_file", orig_dur_inst)
                hb3.release()

        # B4: ALL 4 previously-rmtree strictly uncommitted paths MUST preserve foreign files (Astra §5.11)!
        for path_kind in ("parent_adopt", "worker_resume", "direct_publish", "pre_pub_exception"):
            run_b4 = tmp_path / f"b4_uncommitted_foreign_{mode}_{path_kind}"
            reg_b4 = tmp_path / f"reg_b4_{mode}_{path_kind}"
            hb4 = mod._acquire_one_shot_execution_claim(
                run_b4, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_b4
            )
            stage_b4 = run_b4 / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            stage_b4.mkdir(parents=True, exist_ok=True)
            foreign_f = stage_b4 / "foreign_evidence.txt"
            foreign_f.write_text("must not be deleted", encoding="utf-8")
            jp_b4 = run_b4 / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_b4 = run_b4 / "commitments" / f"round10_unified__{job_key}.json"
            try:
                if path_kind == "parent_adopt":
                    with pytest.raises(RuntimeError, match="unexpected foreign entry"):
                        mod._adopt_unrecorded_prior_checkpoints(
                            [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                              "control_kind": ctrl, "job_path": str(jp_b4), "commit_path": str(cp_b4)}],
                            claim_handle=hb4, ext_ledger={}, predictions_dir=run_b4 / "predictions",
                            provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                            study_identity_resolver=(
                                (lambda lid, di, ck: (sid, sid, True, pref_dig))
                                if with_prefix
                                else (lambda lid, di, ck: (sid, None, False, None))
                            ),
                        )
                elif path_kind == "worker_resume":
                    with pytest.raises(RuntimeError, match="unexpected foreign entry"):
                        mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_b4), "commit_path": str(cp_b4),
                            "predictions_dir": str(run_b4 / "predictions"), "allow_resume": True,
                            "claim_id": hb4.claim_id, "claim_nonce": hb4.run_nonce,
                            "valid_run_nonces": [hb4.run_nonce], "expected_ledger_entry": None,
                        })
                elif path_kind == "direct_publish":
                    rec_b4 = _make_record("round10_unified", pf_b, claim_id=hb4.claim_id, claim_nonce=hb4.run_nonce, with_prefix=with_prefix)
                    with pytest.raises(RuntimeError, match="unexpected foreign entry"):
                        mod.publish_sealed_job_artifacts(
                            pred=pf_b, record=rec_b4, provenance=prov, claim_id=hb4.claim_id, claim_nonce=hb4.run_nonce,
                            suite=mod.SUITE_NAME, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                            control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig, require_v3_strict=True,
                            runtime_sec=1.0, predictions_dir=run_b4 / "predictions", job_path=jp_b4, commit_path=cp_b4,
                            pred_pref=pp_b, prefix_study_id=(sid if with_prefix else None),
                            prefix_study_input_digest=(pref_dig if with_prefix else None),
                            prefix_k=(k_pref if with_prefix else None),
                        )
                else:
                    # Pre-publication worker exception inside `try:` (plant foreign file right as estimator throws)
                    foreign_f.unlink()
                    stage_b4.rmdir()
                    def _boom_est_planting_foreign(_v: str, _sd: Path = stage_b4, _ff: Path = foreign_f) -> Any:
                        _sd.mkdir(parents=True, exist_ok=True)
                        _ff.write_text("must not be deleted", encoding="utf-8")
                        raise RuntimeError("pre_pub_boom_with_foreign")
                    monkeypatch.setattr(mod, "_build_r10_estimator", _boom_est_planting_foreign)
                    res_b4 = mod._worker_run_sealed_estimator_job({
                        "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                        "control_kind": ctrl, "seed": 0, "provenance": prov,
                        "job_path": str(jp_b4), "commit_path": str(cp_b4),
                        "predictions_dir": str(run_b4 / "predictions"), "allow_resume": False,
                        "claim_id": hb4.claim_id, "claim_nonce": hb4.run_nonce,
                        "valid_run_nonces": [hb4.run_nonce], "expected_ledger_entry": None,
                    })
                    assert res_b4["status"] == "error" and res_b4["error_phase"] == "pre_publication"
                assert foreign_f.is_file(), f"{mode}/{path_kind}: foreign file in uncommitted stage dir was DELETED!"
            finally:
                hb4.release()

        # Clean Phase-1 uncommitted control (only authenticated/truncated staged files -> cleaned deterministically!)
        run_p1ok = tmp_path / f"b4_clean_phase1_{mode}"
        reg_p1ok = tmp_path / f"reg_b4_clean_{mode}"
        hp1 = mod._acquire_one_shot_execution_claim(
            run_p1ok, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_p1ok
        )
        try:
            st_p1 = run_p1ok / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            st_p1.mkdir(parents=True, exist_ok=True)
            (st_p1 / ".job.json.tmp.99999.1").write_text('{"claim_id": "', encoding="utf-8")
            (st_p1 / ".publication_bundle.json.tmp.99999.1").write_text('{"schema_version": "', encoding="utf-8")
            rem_p1, _, n_p1, _ = mod._adopt_unrecorded_prior_checkpoints(
                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                  "control_kind": ctrl, "job_path": str(run_p1ok / "jobs" / "round10_unified" / f"{job_key}.json"),
                  "commit_path": str(run_p1ok / "commitments" / f"round10_unified__{job_key}.json")}],
                claim_handle=hp1, ext_ledger={}, predictions_dir=run_p1ok / "predictions",
                provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                study_identity_resolver=(
                    (lambda lid, di, ck: (sid, sid, True, pref_dig))
                    if with_prefix
                    else (lambda lid, di, ck: (sid, None, False, None))
                ),
            )
            assert n_p1 == 0 and len(rem_p1) == 1 and not st_p1.exists()
        finally:
            hp1.release()

    # --- PART C: AUD10-M1G-P2-01 — Complete Cleanliness + Unconditional Offline Commitment Bijection ---
    for with_prefix in (False, True):
        run_c, reg_c, kw_c, hooks_c = completed_clean_archives[with_prefix]
        # C1: Visible `*.tmp*` at root AND subdirs + leftover `.publisher_quiescence.lock` MUST be rejected!
        bad_files = [
            run_c / "run_meta.json.tmp",
            run_c / "run_meta.json.tmp.99999.1",
            run_c / mod.PUBLISHER_QUIESCENCE_LOCK_FILENAME,
            run_c / "predictions" / "visible.tmp.npz",
            run_c / "jobs" / "round10_unified" / "visible.tmp.json",
        ]
        for bf in bad_files:
            bf.write_text("bad", encoding="utf-8")
            try:
                for recomp in (False, True):
                    with pytest.raises(mod.SealedVerificationError, match="Abandoned temporary"):
                        mod.verify_sealed_run(
                            run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_c
                        )
            finally:
                bf.unlink()

        # C2: Pre-scoring finalizer cleans production-shaped abandoned installation temps under LOCK_EX,
        # removes empty staging root & `.publisher_quiescence.lock`, preserves receipt & operational diagnostics!
        ab_tmp = run_c / "predictions" / ".round10_unified__law_m1i__d0__factual.npz.tmp.99999.1"
        ab_tmp.write_text("stale tmp", encoding="utf-8")
        (run_c / mod.JOB_PUBLICATION_STAGING_DIRNAME).mkdir(exist_ok=True)
        op_dir_c = run_c / mod.OPERATIONAL_ERRORS_DIRNAME
        op_dir_c.mkdir(exist_ok=True)
        op_keep = op_dir_c / f"round10_unified__{job_key}__deadbeef.error.json"
        op_keep.write_text('{"status":"error"}\n', encoding="utf-8")
        mod._finalize_archive_cleanliness_before_scoring(run_c)
        assert not ab_tmp.exists()
        assert not (run_c / mod.JOB_PUBLICATION_STAGING_DIRNAME).exists()
        assert not (run_c / mod.PUBLISHER_QUIESCENCE_LOCK_FILENAME).exists()
        assert (run_c / mod.ONE_SHOT_CLAIM_FILENAME).is_file()
        assert op_keep.is_file()
        assert mod.verify_sealed_run(run_c, recompute_scorecard=False, **kw_c)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_c, recompute_scorecard=True, **hooks_c, **kw_c)["oracle_rescore_verified"] is True

        # C3: Missing individual commitment JSON MUST fail BOTH verifier modes even offline WITHOUT registry!
        missing_reg = tmp_path / f"no_registry_{'pref' if with_prefix else 'ord'}"
        kw_offline = dict(kw_c)
        kw_offline["_claim_root_override"] = missing_reg
        # Positive offline control (all commitments present -> PASSES structural & full!)
        assert mod.verify_sealed_run(run_c, recompute_scorecard=False, **kw_offline)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_c, recompute_scorecard=True, **hooks_c, **kw_offline)["oracle_rescore_verified"] is True
        # Remove one individual commitment -> BOTH offline structural & full MUST reject!
        victim_comm = run_c / "commitments" / f"round10_unified__{job_key}.json"
        saved_comm_bytes = victim_comm.read_bytes()
        victim_comm.unlink()
        try:
            for recomp in (False, True):
                with pytest.raises(mod.SealedVerificationError, match="Missing required individual commitment JSON"):
                    mod.verify_sealed_run(
                        run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_offline
                    )
        finally:
            victim_comm.write_bytes(saved_comm_bytes)


# ---------------------------------------------------------------------------
# AUD10-M1E-P1-01 + AUD10-M1G-P2-01 (M1j): Study-authenticated uncommitted
# Phase-1 staging cleanup across all 4 callers + complete `*.tmp*` policy &
# strict type-preserving offline commitment equality
# ---------------------------------------------------------------------------


def test_astra_m1j_study_authenticated_uncommitted_cleanup_and_archive_polish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1E-P1-01 + AUD10-M1G-P2-01 (M1j):
    1. Study-authenticated uncommitted Phase-1 staging cleanup across ALL 4 callers
       (direct publish, standalone resumed worker, pre-publication exception handler,
       and parent synchronous adoption — both digest-only and identity-resolved):
       - Genuine Phase-1 interruption (`os._exit(137)` right after staged full/prefix NPZ
         write before `publication_bundle.json`) with ONLY legitimate files cleanly recovers
         through 3-variant archive completion & BOTH verifier modes (ordinary + prefix).
       - Wrong-study prediction (written via `save_r10_prediction_npz` for a different
         synthetic study) ALONE OR ALONGSIDE genuine interrupted Phase-1 staged files is
         REFUSED TWICE & PRESERVED (exact bytes + inode) across all 4 callers (ordinary + prefix).
       - Pre-publication exception handler preserves wrong-study & genuine staged files while
         retaining structured `error_phase="pre_publication"` accounting.
    2. Complete `*.tmp*` visible suffix policy at archive root & subdirs (`.tmp123`, `.tmp~`,
       `.TMP9`) rejected in BOTH structural and full verifier modes (ordinary + prefix).
    3. Strict type-preserving JSON equality (`_strict_json_equal`) rejects offline individual
       commitment Boolean-to-integer (`abstained: false -> 0`) substitution without registry
       in BOTH structural and full verifier modes (ordinary + prefix), while clean archive passes.
    """
    import subprocess
    import sys
    import textwrap
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    sealed_src = (REPO_ROOT / "scripts" / "swarm" / "run_r10_sealed_eval.py").read_text(encoding="utf-8")
    assert "rmtree" not in sealed_src, "run_r10_sealed_eval.py MUST NOT contain any rmtree!"
    assert "shutil" not in sealed_src, "run_r10_sealed_eval.py MUST NOT import or use shutil!"
    assert "np.empty(" not in sealed_src, "run_r10_sealed_eval.py MUST NOT contain np.empty(!"

    # Unit check on `_strict_json_equal`
    assert mod._strict_json_equal({"abstained": False, "n": 4, "r": 1.0}, {"abstained": False, "n": 4, "r": 1.0})
    assert not mod._strict_json_equal({"abstained": False}, {"abstained": 0})
    assert not mod._strict_json_equal({"abstained": True}, {"abstained": 1})
    assert not mod._strict_json_equal({"n": 1}, {"n": 1.0})

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1j", 0, "factual"
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    wrong_sid = "r10_mock_different_study_99"

    study = FactualStudy(
        study_id=sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    wrong_study = FactualStudy(
        study_id=wrong_sid,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([1, 0] * 4, dtype=np.int8),
        Y_ctx=np.array([1.0, 0.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.ones((8, 2), dtype=np.float64),
        X_manual_q=np.ones((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    wrong_sdig = wrong_study.input_digest()
    k_pref = 2
    study_pref = dev_adj._slice_study_query_prefix(study, k_pref)
    wrong_study_pref = dev_adj._slice_study_query_prefix(wrong_study, k_pref)
    pref_dig = study_pref.input_digest()
    wrong_pref_dig = wrong_study_pref.input_digest()
    assert sdig != wrong_sdig and pref_dig != wrong_pref_dig

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35),
            mu1=np.full(4, 0.45),
            cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5),
            ate=0.10,
            ate_se=0.05,
            ate_ci_low=0.0,
            ate_ci_high=0.20,
            extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate),
            ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low),
            ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str,
        pred_obj: CausalPrediction,
        *,
        claim_id: str,
        claim_nonce: str,
        with_prefix: bool,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key,
            "suite": mod.SUITE_NAME,
            "status": "ok",
            "error": None,
            "traceback": None,
            "variant": variant,
            "seed": 0,
            "law_id": law_id,
            "draw_idx": draw_idx,
            "control_kind": ctrl,
            "study_id": sid,
            "study_input_digest": sdig,
            "commit_sha": prov["git_head"],
            "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": claim_id,
            "claim_nonce": claim_nonce,
            "outcome_type": "binary",
            "has_ctx_notes": False,
            "runtime_sec": 1.0,
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
            "validation": {
                "validate_ok": True,
                "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(
                    pred_obj.digest(sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)
                ),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate),
                "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low),
                "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(),
                "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec,
            prov=prov,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=ctrl,
            study_digest=sdig,
            prefix_digest=(pref_dig if (with_prefix and variant == "round10_unified") else ""),
        )
        return rec

    def _spawn_genuine_phase1_crash(
        run_d: Path, *, claim_id: str, claim_nonce: str, with_prefix: bool
    ) -> Path:
        """Spawn a real child process running `publish_sealed_job_artifacts` and kill via `os._exit(137)`
        right after the applicable Phase-1 `.npz` artifact(s) are written (before `job.json` / marker)."""
        crash_script = textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path
            import numpy as np
            from scripts.swarm import run_r10_sealed_eval as mod
            from scripts.swarm import run_r10_dev_sweep as dev_adj
            from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy

            cfg = json.loads(sys.argv[1])
            run_d = Path(cfg["run_d"])
            with_prefix = bool(cfg["with_prefix"])
            law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
            sid, sdig, pref_dig = cfg["sid"], cfg["sdig"], cfg["pref_dig"]
            k_pref = int(cfg["k_pref"])
            prov = cfg["prov"]
            job_key = f"{law_id}__d{draw_idx}__{ctrl}"

            pf = CausalPrediction(
                mu0=np.full(4, 0.35),
                mu1=np.full(4, 0.45),
                cate=np.full(4, 0.10),
                propensity_q=np.full(4, 0.5),
                ate=0.10, ate_se=0.05, ate_ci_low=0.0, ate_ci_high=0.20,
                extra=cfg["pf_extra"],
            )
            pp = None
            if with_prefix:
                pp = CausalPrediction(
                    mu0=np.full(k_pref, 0.35),
                    mu1=np.full(k_pref, 0.45),
                    cate=np.full(k_pref, 0.10),
                    propensity_q=np.full(k_pref, 0.5),
                    ate=0.10, ate_se=0.05, ate_ci_low=0.0, ate_ci_high=0.20,
                    extra=cfg["pp_extra"],
                )

            orig_save = mod.save_r10_prediction_npz
            calls = [0]
            target_calls = 2 if with_prefix else 1

            def _crash_after_phase1_npz(*a, **kw):
                res = orig_save(*a, **kw)
                calls[0] += 1
                if calls[0] == target_calls:
                    os._exit(137)
                return res

            mod.save_r10_prediction_npz = _crash_after_phase1_npz
            rec = {
                "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok",
                "error": None, "traceback": None, "variant": "round10_unified",
                "seed": 0, "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
                "study_id": sid, "study_input_digest": sdig,
                "commit_sha": prov["git_head"], "worktree_content_sha256": prov["worktree_content_sha256"],
                "claim_id": cfg["claim_id"], "claim_nonce": cfg["claim_nonce"],
                "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
                "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
                "decision": {"abstained": False},
            }
            mod.publish_sealed_job_artifacts(
                pred=pf, record=rec, provenance=prov,
                claim_id=cfg["claim_id"], claim_nonce=cfg["claim_nonce"],
                suite=mod.SUITE_NAME, variant="round10_unified",
                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=True, runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
                commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
                pred_pref=pp,
                prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            """
        )
        _pf_c, _pp_c = _make_pred_and_pref(with_prefix)
        cfg_json = json.dumps(
            {
                "run_d": str(run_d),
                "with_prefix": bool(with_prefix),
                "law_id": law_id,
                "draw_idx": draw_idx,
                "ctrl": ctrl,
                "sid": sid,
                "sdig": sdig,
                "pref_dig": pref_dig,
                "k_pref": k_pref,
                "prov": prov,
                "claim_id": claim_id,
                "claim_nonce": claim_nonce,
                "pf_extra": _pf_c.extra,
                "pp_extra": (_pp_c.extra if _pp_c is not None else None),
            }
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.Popen(
            [sys.executable, "-c", crash_script, cfg_json],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out_s, err_s = p.communicate(timeout=30)
        rc = p.returncode
        assert rc == 137, f"Expected genuine os._exit(137), got rc={rc}; stderr={err_s[-400:]}"
        stage_d = run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
        assert stage_d.is_dir()
        assert not (stage_d / "publication_bundle.json").exists()
        assert not (run_d / "jobs" / "round10_unified" / f"{job_key}.json").exists()
        assert not (run_d / "commitments" / f"round10_unified__{job_key}.json").exists()
        return stage_d

    def _plant_wrong_study_npz(stage_d: Path, *, with_prefix: bool) -> Path:
        pf_w, pp_w = _make_pred_and_pref(with_prefix)
        stage_d.mkdir(parents=True, exist_ok=True)
        if with_prefix:
            assert pp_w is not None
            art_w = mod.save_r10_prediction_npz(
                pp_w,
                stage_d,
                suite=mod.SUITE_NAME,
                variant="round10_unified",
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind="capture_shift_prefix",
                study_id=wrong_sid,
                seed=0,
                study_input_digest=wrong_pref_dig,
                require_v3_strict=True,
            )
        else:
            art_w = mod.save_r10_prediction_npz(
                pf_w,
                stage_d,
                suite=mod.SUITE_NAME,
                variant="round10_unified",
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=ctrl,
                study_id=wrong_sid,
                seed=0,
                study_input_digest=wrong_sdig,
                require_v3_strict=True,
            )
        return stage_d / str(art_w["npz_file"])

    def _snapshot_files(stage_d: Path) -> dict[str, tuple[int, bytes]]:
        return {
            p.name: (p.stat().st_ino, p.read_bytes())
            for p in sorted(stage_d.iterdir())
        }

    def _finish_archive_and_verify(
        run_d: Path,
        reg_d: Path,
        handle: Any,
        existing_comms: dict[str, dict[str, Any]],
        *,
        with_prefix: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        commitments = dict(existing_comms)
        pf_full, pp_full = _make_pred_and_pref(with_prefix)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            if rem_var in commitments:
                continue
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = pf_full if rem_var == "round10_unified" else _make_variant_pred(rem_var)
            rec_v = _make_record(
                rem_var, pred_v, claim_id=handle.claim_id, claim_nonce=handle.run_nonce, with_prefix=with_prefix
            )
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            use_pref = bool(with_prefix and rem_var == "round10_unified")
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v, record=rec_v, provenance=prov,
                claim_id=handle.claim_id, claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME, variant=rem_var, law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=is_strict, runtime_sec=1.0,
                predictions_dir=run_d / "predictions", job_path=jp_v, commit_path=cp_v,
                pred_pref=(pp_full if use_pref else None),
                prefix_study_id=(sid if use_pref else None),
                prefix_study_input_digest=(pref_dig if use_pref else None),
                prefix_k=(k_pref if use_pref else None),
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v

        mod._finalize_archive_cleanliness_before_scoring(run_d)
        comm_list = sorted(
            commitments.values(),
            key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]),
        )
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(
            meta_p,
            {
                "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
                "suite": mod.SUITE_NAME,
                "blind_sealed_status": "ACTIVE",
                "seed": 0,
                "n_laws": 1,
                "n_draws": 1,
                "n_jobs_expected": 3,
                "n_jobs_committed": 3,
                "n_resumed": 0,
                "n_errors": 0,
                "workers": 1,
                "run_start_utc": now_iso,
                "run_end_utc": now_iso,
                "calendar_wall_time_sec": 0.1,
                "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
                "emission_commitments_sha256": comm_sha,
                "code_provenance": prov,
            },
        )
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None,
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(
            sc_p,
            {
                "suite": mod.SUITE_NAME,
                "generated_utc": now_iso,
                "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
            },
        )
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha,
        )
        handle.release()

        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id, has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary", draws=(0,), has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_with_cap(**kw: Any) -> dict[str, Any]:
                out_e = orig_eval(**kw)
                out_e["oracle"]["has_unseen_capture_shift"] = True
                return out_e

            hooks["evaluator_fn"] = _eval_with_cap
        verify_kw = dict(
            expected_git_head=_MOCK_HEAD,
            expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR,
            expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys,
            expected_total_jobs=3,
            require_text_controls=False,
            _claim_root_override=reg_d,
        )
        assert mod.verify_sealed_run(run_d, recompute_scorecard=False, **verify_kw)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **verify_kw)["oracle_rescore_verified"] is True
        return verify_kw, hooks

    completed_clean_archives: dict[bool, tuple[Path, Path, dict[str, Any], dict[str, Any]]] = {}
    truth_m = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)

    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        pf_m, pp_m = _make_pred_and_pref(with_prefix)
        synth_lw = types.SimpleNamespace(
            law_id=law_id,
            family_id="mock_fam",
            stress_family=("F2" if with_prefix else "F1"),
            evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
            outcome_type="binary",
            modality="tabular_only",
            structurally_identified=True,
            ate_feasible=True,
            ate_infeasibility_kind=None,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=bool(with_prefix),
            draws=(0,),
            has_numeric_notes=False,
            sample_draw=lambda _di, _st=study, _tr=truth_m: (_st, _tr),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_lw: [_lw])
        monkeypatch.setattr(mod, "apply_paired_numeric_control", lambda st, **kw: st)

        # --- PART A1: Wrong-study prediction (ALONE and ALONGSIDE genuine interrupted Phase-1) across ALL 4 callers ---
        for layout in ("wrong_alone", "wrong_alongside_genuine"):
            for route in (
                "direct_publish",
                "worker_resume",
                "pre_pub_exception",
                "parent_adopt_digest_only",
                "parent_adopt_with_identity",
            ):
                run_w = tmp_path / f"m1j_{mode}_{layout}_{route}"
                reg_w = tmp_path / f"reg_m1j_{mode}_{layout}_{route}"
                hw = mod._acquire_one_shot_execution_claim(
                    run_w, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_w
                )
                jp_w = run_w / "jobs" / "round10_unified" / f"{job_key}.json"
                cp_w = run_w / "commitments" / f"round10_unified__{job_key}.json"
                stage_w = run_w / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
                try:
                    if route == "pre_pub_exception":
                        # Fresh worker (`allow_resume=False`) enters `try:`, where Phase-1 staging + wrong-study
                        # evidence materialize before a pre-publication exception triggers the `except` cleanup path!
                        snap_before_box: list[dict[str, tuple[int, bytes]]] = []

                        def _boom_est_with_staging(_v: str) -> Any:
                            st_loc = stage_w
                            if layout == "wrong_alongside_genuine":
                                st_loc = _spawn_genuine_phase1_crash(
                                    run_w, claim_id=hw.claim_id, claim_nonce=hw.run_nonce, with_prefix=with_prefix
                                )
                            w_npz = _plant_wrong_study_npz(st_loc, with_prefix=with_prefix)
                            assert w_npz.is_file()
                            snap_loc = _snapshot_files(st_loc)
                            assert w_npz.name in snap_loc
                            if layout == "wrong_alongside_genuine":
                                assert len(snap_loc) >= (3 if with_prefix else 2)
                            snap_before_box.append(snap_loc)
                            raise RuntimeError("m1j_pre_pub_boom")

                        with monkeypatch.context() as mp:
                            mp.setattr(mod, "_build_r10_estimator", _boom_est_with_staging)
                            res_exc = mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_w), "commit_path": str(cp_w),
                                "predictions_dir": str(run_w / "predictions"), "allow_resume": False,
                                "claim_id": hw.claim_id, "claim_nonce": hw.run_nonce,
                                "valid_run_nonces": [hw.run_nonce], "expected_ledger_entry": None,
                            })
                        assert len(snap_before_box) == 1
                        assert res_exc["status"] == "error"
                        assert res_exc["error_phase"] == "pre_publication"
                        assert res_exc["committed_publication_preserved"] is False
                        assert _snapshot_files(stage_w) == snap_before_box[0]
                        continue

                    if layout == "wrong_alongside_genuine":
                        stage_w = _spawn_genuine_phase1_crash(
                            run_w, claim_id=hw.claim_id, claim_nonce=hw.run_nonce, with_prefix=with_prefix
                        )
                    wrong_npz = _plant_wrong_study_npz(stage_w, with_prefix=with_prefix)
                    assert wrong_npz.is_file()
                    snap_before = _snapshot_files(stage_w)
                    assert wrong_npz.name in snap_before
                    if layout == "wrong_alongside_genuine":
                        assert len(snap_before) >= (3 if with_prefix else 2)

                    if route == "direct_publish":
                        rec_w = _make_record(
                            "round10_unified", pf_m, claim_id=hw.claim_id, claim_nonce=hw.run_nonce, with_prefix=with_prefix
                        )
                        for _attempt in range(2):
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod.publish_sealed_job_artifacts(
                                    pred=pf_m, record=rec_w, provenance=prov,
                                    claim_id=hw.claim_id, claim_nonce=hw.run_nonce,
                                    suite=mod.SUITE_NAME, variant="round10_unified",
                                    law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                                    study_id=sid, seed=0, study_input_digest=sdig,
                                    require_v3_strict=True, runtime_sec=1.0,
                                    predictions_dir=run_w / "predictions", job_path=jp_w, commit_path=cp_w,
                                    pred_pref=pp_m,
                                    prefix_study_id=(sid if with_prefix else None),
                                    prefix_study_input_digest=(pref_dig if with_prefix else None),
                                    prefix_k=(k_pref if with_prefix else None),
                                )
                            assert _snapshot_files(stage_w) == snap_before

                    elif route == "worker_resume":
                        for _attempt in range(2):
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._worker_run_sealed_estimator_job({
                                    "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                    "control_kind": ctrl, "seed": 0, "provenance": prov,
                                    "job_path": str(jp_w), "commit_path": str(cp_w),
                                    "predictions_dir": str(run_w / "predictions"), "allow_resume": True,
                                    "claim_id": hw.claim_id, "claim_nonce": hw.run_nonce,
                                    "valid_run_nonces": [hw.run_nonce], "expected_ledger_entry": None,
                                })
                            assert _snapshot_files(stage_w) == snap_before

                    elif route == "parent_adopt_digest_only":
                        for _attempt in range(2):
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._adopt_unrecorded_prior_checkpoints(
                                    [{
                                        "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                        "control_kind": ctrl, "job_path": str(jp_w), "commit_path": str(cp_w),
                                    }],
                                    claim_handle=hw, ext_ledger={}, predictions_dir=run_w / "predictions",
                                    provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                                )
                            assert _snapshot_files(stage_w) == snap_before

                    else:
                        # parent_adopt_with_identity (production `run_r10_sealed_evaluation` path)
                        def _id_res(lid: str, di: int, ck: str, _wp: bool = with_prefix) -> tuple[str, str | None, bool, str | None]:
                            if _wp:
                                return sid, sid, True, pref_dig
                            return sid, None, False, None

                        for _attempt in range(2):
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._adopt_unrecorded_prior_checkpoints(
                                    [{
                                        "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                        "control_kind": ctrl, "job_path": str(jp_w), "commit_path": str(cp_w),
                                    }],
                                    claim_handle=hw, ext_ledger={}, predictions_dir=run_w / "predictions",
                                    provenance=prov,
                                    study_digest_resolver=lambda lid, di, ck: sdig,
                                    study_identity_resolver=_id_res,
                                )
                            assert _snapshot_files(stage_w) == snap_before
                finally:
                    hw.release()

        # --- PART A2: Clean genuine Phase-1 interruption recovery control (ordinary + prefix) ---
        # Verify digest-only parent adoption WITHOUT `study_identity_resolver` fails closed preserving
        # staging (zero wildcard fallback!), while identity-resolved parent adoption cleans legitimate
        # Phase-1 artifacts (including truncated exact-study temp) and completes a verified 3-variant archive!
        for adopt_mode in ("digest_only", "with_identity"):
            run_ok = tmp_path / f"m1j_clean_p1_{mode}_{adopt_mode}"
            reg_ok = tmp_path / f"reg_m1j_clean_p1_{mode}_{adopt_mode}"
            hok = mod._acquire_one_shot_execution_claim(
                run_ok, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_ok
            )
            jp_ok = run_ok / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_ok = run_ok / "commitments" / f"round10_unified__{job_key}.json"
            try:
                st_ok = _spawn_genuine_phase1_crash(
                    run_ok, claim_id=hok.claim_id, claim_nonce=hok.run_nonce, with_prefix=with_prefix
                )
                id_resolver_ok = (
                    (lambda lid, di, ck: (sid, sid, True, pref_dig))
                    if with_prefix
                    else (lambda lid, di, ck: (sid, None, False, None))
                )
                if adopt_mode == "digest_only":
                    snap_do = _snapshot_files(st_ok)
                    with pytest.raises(RuntimeError, match="insufficient independent study identity"):
                        mod._adopt_unrecorded_prior_checkpoints(
                            [{
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "job_path": str(jp_ok), "commit_path": str(cp_ok),
                            }],
                            claim_handle=hok, ext_ledger={}, predictions_dir=run_ok / "predictions",
                            provenance=prov,
                            study_digest_resolver=lambda lid, di, ck: sdig,
                            study_identity_resolver=None,
                        )
                    assert _snapshot_files(st_ok) == snap_do
                else:
                    # Also add a legitimate truncated partial temp for the exact study!
                    exact_npz_nm = f"round10_unified__{law_id}__d{draw_idx}__{ctrl}__{sid}__s0.npz"
                    (st_ok / f".{exact_npz_nm}.tmp.99999.12345.npz").write_bytes(b"PK\x03\x04partial-write")
                    rem_ok, ad_ok, n_ad_ok, _ = mod._adopt_unrecorded_prior_checkpoints(
                        [{
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "job_path": str(jp_ok), "commit_path": str(cp_ok),
                        }],
                        claim_handle=hok, ext_ledger={}, predictions_dir=run_ok / "predictions",
                        provenance=prov,
                        study_digest_resolver=lambda lid, di, ck: sdig,
                        study_identity_resolver=id_resolver_ok,
                    )
                    assert n_ad_ok == 0 and len(rem_ok) == 1 and not st_ok.exists()
                    vkw_ok, hooks_ok = _finish_archive_and_verify(
                        run_ok, reg_ok, hok, {}, with_prefix=with_prefix
                    )
                    completed_clean_archives[with_prefix] = (run_ok, reg_ok, vkw_ok, hooks_ok)
            finally:
                hok.release()

        # Also verify clean genuine Phase-1 recovery via direct_publish & worker_resume, plus clean pre-pub cleanup!
        for clean_route in ("direct_publish", "worker_resume", "clean_pre_pub_exception"):
            run_cr = tmp_path / f"m1j_clean_route_{mode}_{clean_route}"
            reg_cr = tmp_path / f"reg_m1j_clean_route_{mode}_{clean_route}"
            hcr = mod._acquire_one_shot_execution_claim(
                run_cr, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_cr
            )
            jp_cr = run_cr / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_cr = run_cr / "commitments" / f"round10_unified__{job_key}.json"
            st_cr = run_cr / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            try:
                if clean_route == "direct_publish":
                    st_cr = _spawn_genuine_phase1_crash(
                        run_cr, claim_id=hcr.claim_id, claim_nonce=hcr.run_nonce, with_prefix=with_prefix
                    )
                    rec_cr = _make_record(
                        "round10_unified", pf_m, claim_id=hcr.claim_id, claim_nonce=hcr.run_nonce, with_prefix=with_prefix
                    )
                    _, comm_cr, _ = mod.publish_sealed_job_artifacts(
                        pred=pf_m, record=rec_cr, provenance=prov,
                        claim_id=hcr.claim_id, claim_nonce=hcr.run_nonce,
                        suite=mod.SUITE_NAME, variant="round10_unified",
                        law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                        study_id=sid, seed=0, study_input_digest=sdig,
                        require_v3_strict=True, runtime_sec=1.0,
                        predictions_dir=run_cr / "predictions", job_path=jp_cr, commit_path=cp_cr,
                        pred_pref=pp_m,
                        prefix_study_id=(sid if with_prefix else None),
                        prefix_study_input_digest=(pref_dig if with_prefix else None),
                        prefix_k=(k_pref if with_prefix else None),
                    )
                    assert comm_cr["study_id"] == sid and not st_cr.exists()
                elif clean_route == "worker_resume":
                    st_cr = _spawn_genuine_phase1_crash(
                        run_cr, claim_id=hcr.claim_id, claim_nonce=hcr.run_nonce, with_prefix=with_prefix
                    )

                    class _StubEstM1j:
                        def fit_predict(self, st_arg: Any, seed: int = 0) -> CausalPrediction:
                            return pp_m if (with_prefix and st_arg.n_q == k_pref and pp_m is not None) else pf_m

                    with monkeypatch.context() as mp:
                        mp.setattr(mod, "_build_r10_estimator", lambda _v: _StubEstM1j())
                        mp.setattr(
                            dev_adj,
                            "_evaluate_single_prediction",
                            lambda **kw: _make_record(
                                str(kw["variant"]),
                                kw["pred"],
                                claim_id=hcr.claim_id,
                                claim_nonce=hcr.run_nonce,
                                with_prefix=with_prefix,
                            ),
                        )
                        res_wr = mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_cr), "commit_path": str(cp_cr),
                            "predictions_dir": str(run_cr / "predictions"), "allow_resume": True,
                            "claim_id": hcr.claim_id, "claim_nonce": hcr.run_nonce,
                            "valid_run_nonces": [hcr.run_nonce], "expected_ledger_entry": None,
                        })
                    assert res_wr["status"] == "ok", f"worker_resume failed: {res_wr}"
                    assert not st_cr.exists()
                else:
                    def _boom_clean_p1(_v: str) -> Any:
                        _spawn_genuine_phase1_crash(
                            run_cr, claim_id=hcr.claim_id, claim_nonce=hcr.run_nonce, with_prefix=with_prefix
                        )
                        raise RuntimeError("m1j_clean_pre_pub_boom")

                    with monkeypatch.context() as mp:
                        mp.setattr(mod, "_build_r10_estimator", _boom_clean_p1)
                        res_cp = mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_cr), "commit_path": str(cp_cr),
                            "predictions_dir": str(run_cr / "predictions"), "allow_resume": False,
                            "claim_id": hcr.claim_id, "claim_nonce": hcr.run_nonce,
                            "valid_run_nonces": [hcr.run_nonce], "expected_ledger_entry": None,
                        })
                    assert res_cp["status"] == "error" and res_cp["error_phase"] == "pre_publication"
                    assert not st_cr.exists(), f"{mode}: legitimate Phase-1 staging should clean on clean pre-pub error!"
            finally:
                hcr.release()

    # --- PART B: AUD10-M1G-P2-01 — Complete `*.tmp*` Suffixes + Strict Offline Type Equality ---
    for with_prefix in (False, True):
        run_c, reg_c, kw_c, hooks_c = completed_clean_archives[with_prefix]

        # B1: Extended visible temporary suffix forms at archive root & artifact subdirs MUST fail BOTH modes!
        extended_bad_temps = [
            run_c / "run_meta.json.tmp123",
            run_c / "run_meta.json.tmp~",
            run_c / "run_meta.json.TMP9",
            run_c / "predictions" / "extra.tmp123.npz",
            run_c / "commitments" / "extra.tmp~.json",
            run_c / "jobs" / "round10_unified" / "extra.tmp123.json",
        ]
        for bf in extended_bad_temps:
            bf.write_text("bad_tmp", encoding="utf-8")
            try:
                for recomp in (False, True):
                    with pytest.raises(mod.SealedVerificationError, match="Abandoned temporary"):
                        mod.verify_sealed_run(
                            run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_c
                        )
            finally:
                bf.unlink()

        # B2: Pinned offline verification (WITHOUT registry) MUST reject individual commitment
        # Boolean-to-integer substitution (`abstained: false -> 0`) in BOTH structural & full modes!
        missing_reg = tmp_path / f"m1j_no_registry_{'pref' if with_prefix else 'ord'}"
        kw_offline = dict(kw_c)
        kw_offline["_claim_root_override"] = missing_reg
        # Positive offline baseline
        assert mod.verify_sealed_run(run_c, recompute_scorecard=False, **kw_offline)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_c, recompute_scorecard=True, **hooks_c, **kw_offline)["oracle_rescore_verified"] is True

        victim_comm = run_c / "commitments" / f"round10_unified__{job_key}.json"
        saved_comm_bytes = victim_comm.read_bytes()
        mutated_doc = json.loads(saved_comm_bytes.decode("utf-8"))
        assert mutated_doc["abstained"] is False
        mutated_doc["abstained"] = 0  # Python 0 == False under non-strict `==`, MUST fail strict type check!
        victim_comm.write_text(
            json.dumps(mutated_doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        try:
            for recomp in (False, True):
                with pytest.raises(mod.SealedVerificationError, match="Individual commitment JSON disagrees"):
                    mod.verify_sealed_run(
                        run_c, recompute_scorecard=recomp, **(hooks_c if recomp else {}), **kw_offline
                    )
        finally:
            victim_comm.write_bytes(saved_comm_bytes)

        # Restored archive MUST pass both offline structural & full verification again!
        assert mod.verify_sealed_run(run_c, recompute_scorecard=False, **kw_offline)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_c, recompute_scorecard=True, **hooks_c, **kw_offline)["oracle_rescore_verified"] is True


# ---------------------------------------------------------------------------
# AUD10-M1E-P1-01 (M1k): Complete closure — Zero wildcard study-name fallback,
# strict authentication of readable staged JSON temporaries, and cross-entry
# cryptographic consistency across ALL 4 callers & both parent configurations
# ---------------------------------------------------------------------------


def test_astra_m1k_strict_json_temp_auth_and_zero_wildcard_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1E-P1-01 (M1k):
    1. Source guard: ZERO `full_digest_re` / `pref_digest_re` wildcard fallbacks, ZERO `rmtree`,
       ZERO `shutil`, ZERO `np.empty(` in `scripts/swarm/run_r10_sealed_eval.py`.
    2. Readable production-format wrong-study JSON temporaries (`.job.json.tmp.*`,
       `.commitment.json.tmp.*`, `.publication_bundle.json.tmp.*` created by real `os._exit(137)`
       before `os.replace`) alongside genuine Phase-1 staging are REFUSED TWICE & PRESERVED
       (exact bytes + inode) across ALL 4 callers (direct publish, standalone resumed worker,
       pre-publication exception handler, identity-resolved parent, AND digest-only parent)
       for BOTH ordinary and prefix jobs (30/30)!
    3. Hostile JSON temporaries (non-dict JSON, empty `{}`, non-JSON foreign text, wrong claim_id,
       unauthorized claim_nonce, duplicate JSON keys, conflicting prediction_digest) are REFUSED
       TWICE & PRESERVED.
    4. All 3 Astra #1j incompatible-prefix constructions — (a) same-ID prefix with different
       factual inputs/digest, (b) inapplicable prefix on ordinary job, (c) genuine full+prefix
       alongside readable incompatible same-ID prefix `.tmp.*.npz` — are REFUSED TWICE &
       PRESERVED across ALL 4 callers AND BOTH parent configs (digest-only & identity-resolved)!
    5. Genuine truncated own-production temporaries (`BadZipFile` exact-study NPZ temp, truncated
       JSON `{...` temp, 0-byte JSON temp) AND genuine readable matching pre-replace JSON temps
       recover cleanly via identity-resolved parent adoption through 3-variant archive completion
       & BOTH verifier modes (ordinary + prefix)!
    """
    import subprocess
    import sys
    import textwrap
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    sealed_src = (REPO_ROOT / "scripts" / "swarm" / "run_r10_sealed_eval.py").read_text(encoding="utf-8")
    assert "full_digest_re" not in sealed_src, "Wildcard full_digest_re MUST be removed!"
    assert "pref_digest_re" not in sealed_src, "Wildcard pref_digest_re MUST be removed!"
    assert "rmtree" not in sealed_src and "shutil" not in sealed_src and "np.empty(" not in sealed_src

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1k", 0, "factual"
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    wrong_sid = "r10_mock_wrong_study_m1k"
    k_pref = 2

    study = FactualStudy(
        study_id=sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    wrong_study = FactualStudy(
        study_id=wrong_sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([1, 0] * 4, dtype=np.int8),
        Y_ctx=np.array([1.0, 0.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.ones((8, 2), dtype=np.float64),
        X_manual_q=np.ones((4, 2), dtype=np.float64),
    )
    # Same study_id as `study`, DIFFERENT factual inputs -> distinct prefix digest!
    same_id_diff_input_study = FactualStudy(
        study_id=sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.full((8, 2), 2.5, dtype=np.float64),
        X_manual_q=np.full((4, 2), 3.5, dtype=np.float64),
    )
    sdig = study.input_digest()
    wrong_sdig = wrong_study.input_digest()
    pref_dig = dev_adj._slice_study_query_prefix(study, k_pref).input_digest()
    wrong_pref_dig = dev_adj._slice_study_query_prefix(wrong_study, k_pref).input_digest()
    alt_same_id_pref_dig = dev_adj._slice_study_query_prefix(same_id_diff_input_study, k_pref).input_digest()
    assert len({sdig, wrong_sdig, pref_dig, wrong_pref_dig, alt_same_id_pref_dig}) == 5

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35), mu1=np.full(4, 0.45), cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5), ate=0.10, ate_se=0.05,
            ate_ci_low=0.0, ate_ci_high=0.20, extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate), ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low), ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str, pred_obj: CausalPrediction, *, claim_id: str, claim_nonce: str,
        with_prefix: bool, rec_sid: str = sid, rec_sdig: str = sdig, rec_pdig: str = pref_dig,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok",
            "error": None, "traceback": None, "variant": variant, "seed": 0,
            "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
            "study_id": rec_sid, "study_input_digest": rec_sdig,
            "commit_sha": prov["git_head"], "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": claim_id, "claim_nonce": claim_nonce,
            "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
            "validation": {
                "validate_ok": True, "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(pred_obj.digest(rec_sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate), "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low), "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(), "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec, prov=prov, variant=variant, law_id=law_id, draw_idx=draw_idx,
            control_kind=ctrl, study_digest=rec_sdig,
            prefix_digest=(rec_pdig if (with_prefix and variant == "round10_unified") else ""),
        )
        return rec

    def _spawn_phase1_crash_at(
        run_d: Path, *, claim_id: str, claim_nonce: str, with_prefix: bool,
        stop_kind: str, use_sid: str = sid, use_sdig: str = sdig, use_pdig: str = pref_dig,
    ) -> Path:
        """Spawn a real child exiting via `os._exit(137)` at:
        - `after_npz`: right after full (+ prefix if with_prefix) NPZ write
        - `pre_replace_job` / `pre_replace_commit` / `pre_replace_bundle`: right before `os.replace`
          of that JSON file (leaving a genuine, fsynced, readable `.tmp.<pid>.<ns>` JSON temp!)
        - `pre_replace_prefix_npz`: right before `os.replace` of prefix `.npz` (leaving readable `.tmp.*.npz`!)
        """
        pf_c, pp_c = _make_pred_and_pref(with_prefix)
        rec_c = _make_record(
            "round10_unified", pf_c, claim_id=claim_id, claim_nonce=claim_nonce,
            with_prefix=with_prefix, rec_sid=use_sid, rec_sdig=use_sdig, rec_pdig=use_pdig,
        )
        child_script = textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path
            import numpy as np
            from scripts.swarm import run_r10_sealed_eval as mod
            from oci.swarm_pipeline.schema import CausalPrediction

            cfg = json.loads(sys.argv[1])
            run_d = Path(cfg["run_d"])
            with_prefix = bool(cfg["with_prefix"])
            stop_kind = cfg["stop_kind"]
            law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
            sid, sdig, pref_dig = cfg["sid"], cfg["sdig"], cfg["pref_dig"]
            k_pref = int(cfg["k_pref"])
            prov = cfg["prov"]
            job_key = f"{law_id}__d{draw_idx}__{ctrl}"

            pf = CausalPrediction(
                mu0=np.asarray(cfg["pf_mu0"], dtype=np.float64),
                mu1=np.asarray(cfg["pf_mu1"], dtype=np.float64),
                cate=np.asarray(cfg["pf_cate"], dtype=np.float64),
                propensity_q=np.asarray(cfg["pf_prop"], dtype=np.float64),
                ate=float(cfg["pf_ate"]), ate_se=float(cfg["pf_ate_se"]),
                ate_ci_low=float(cfg["pf_ci_lo"]), ate_ci_high=float(cfg["pf_ci_hi"]),
                extra=cfg["pf_extra"],
            )
            pp = None
            if with_prefix:
                pp = CausalPrediction(
                    mu0=np.asarray(cfg["pp_mu0"], dtype=np.float64),
                    mu1=np.asarray(cfg["pp_mu1"], dtype=np.float64),
                    cate=np.asarray(cfg["pp_cate"], dtype=np.float64),
                    propensity_q=np.asarray(cfg["pp_prop"], dtype=np.float64),
                    ate=float(cfg["pp_ate"]), ate_se=float(cfg["pp_ate_se"]),
                    ate_ci_low=float(cfg["pp_ci_lo"]), ate_ci_high=float(cfg["pp_ci_hi"]),
                    extra=cfg["pp_extra"],
                )

            orig_save = mod.save_r10_prediction_npz
            orig_replace = os.replace
            calls = [0]
            target_calls = 2 if with_prefix else 1

            def _hook_save(*a, **kw):
                res = orig_save(*a, **kw)
                calls[0] += 1
                if stop_kind == "after_npz" and calls[0] == target_calls:
                    os._exit(137)
                return res

            def _hook_replace(src, dst):
                dnm = Path(dst).name
                if stop_kind == "pre_replace_job" and dnm == "job.json":
                    os._exit(137)
                if stop_kind == "pre_replace_commit" and dnm == "commitment.json":
                    os._exit(137)
                if stop_kind == "pre_replace_bundle" and dnm == "publication_bundle.json":
                    os._exit(137)
                if stop_kind == "pre_replace_prefix_npz" and "capture_shift_prefix" in dnm and dnm.endswith(".npz"):
                    os._exit(137)
                return orig_replace(src, dst)

            mod.save_r10_prediction_npz = _hook_save
            os.replace = _hook_replace

            mod.publish_sealed_job_artifacts(
                pred=pf, record=cfg["rec"], provenance=prov,
                claim_id=cfg["claim_id"], claim_nonce=cfg["claim_nonce"],
                suite=mod.SUITE_NAME, variant="round10_unified",
                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=True, runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
                commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
                pred_pref=pp,
                prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            """
        )
        cfg_json = json.dumps({
            "run_d": str(run_d), "with_prefix": bool(with_prefix), "stop_kind": stop_kind,
            "law_id": law_id, "draw_idx": draw_idx, "ctrl": ctrl,
            "sid": use_sid, "sdig": use_sdig, "pref_dig": use_pdig, "k_pref": k_pref,
            "prov": prov, "claim_id": claim_id, "claim_nonce": claim_nonce,
            "pf_extra": pf_c.extra, "pp_extra": (pp_c.extra if pp_c is not None else None),
            "pf_mu0": pf_c.mu0.tolist(), "pf_mu1": pf_c.mu1.tolist(),
            "pf_cate": pf_c.cate.tolist(), "pf_prop": pf_c.propensity_q.tolist(),
            "pf_ate": float(pf_c.ate), "pf_ate_se": float(pf_c.ate_se),
            "pf_ci_lo": float(pf_c.ate_ci_low), "pf_ci_hi": float(pf_c.ate_ci_high),
            "pp_mu0": (pp_c.mu0.tolist() if pp_c is not None else None),
            "pp_mu1": (pp_c.mu1.tolist() if pp_c is not None else None),
            "pp_cate": (pp_c.cate.tolist() if pp_c is not None else None),
            "pp_prop": (pp_c.propensity_q.tolist() if pp_c is not None else None),
            "pp_ate": (float(pp_c.ate) if pp_c is not None else None),
            "pp_ate_se": (float(pp_c.ate_se) if pp_c is not None else None),
            "pp_ci_lo": (float(pp_c.ate_ci_low) if pp_c is not None else None),
            "pp_ci_hi": (float(pp_c.ate_ci_high) if pp_c is not None else None),
            "rec": rec_c,
        })
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.Popen(
            [sys.executable, "-c", child_script, cfg_json],
            cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        _, err_s = p.communicate(timeout=30)
        assert p.returncode == 137, f"{stop_kind}: expected 137, got {p.returncode}; stderr={err_s[-400:]}"
        stage_d = run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
        assert stage_d.is_dir() and not (stage_d / "publication_bundle.json").exists()
        return stage_d

    def _snapshot(stage_d: Path) -> dict[str, tuple[int, bytes]]:
        return {p.name: (p.stat().st_ino, p.read_bytes()) for p in sorted(stage_d.iterdir())}

    def _finish_archive_and_verify(run_d: Path, reg_d: Path, handle: Any, *, with_prefix: bool) -> None:
        commitments: dict[str, dict[str, Any]] = {}
        pf_full, pp_full = _make_pred_and_pref(with_prefix)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = pf_full if rem_var == "round10_unified" else _make_variant_pred(rem_var)
            rec_v = _make_record(rem_var, pred_v, claim_id=handle.claim_id, claim_nonce=handle.run_nonce, with_prefix=with_prefix)
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            use_pref = bool(with_prefix and rem_var == "round10_unified")
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v, record=rec_v, provenance=prov,
                claim_id=handle.claim_id, claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME, variant=rem_var, law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=is_strict, runtime_sec=1.0,
                predictions_dir=run_d / "predictions", job_path=jp_v, commit_path=cp_v,
                pred_pref=(pp_full if use_pref else None),
                prefix_study_id=(sid if use_pref else None),
                prefix_study_input_digest=(pref_dig if use_pref else None),
                prefix_k=(k_pref if use_pref else None),
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v
        mod._finalize_archive_cleanliness_before_scoring(run_d)
        comm_list = sorted(commitments.values(), key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(meta_p, {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION, "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE", "seed": 0, "n_laws": 1, "n_draws": 1,
            "n_jobs_expected": 3, "n_jobs_committed": 3, "n_resumed": 0, "n_errors": 0, "workers": 1,
            "run_start_utc": now_iso, "run_end_utc": now_iso, "calendar_wall_time_sec": 0.1,
            "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
            "emission_commitments_sha256": comm_sha, "code_provenance": prov,
        })
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None,
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(sc_p, {
            "suite": mod.SUITE_NAME, "generated_utc": now_iso,
            "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
        })
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha,
        )
        handle.release()
        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id, has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary", draws=(0,), has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_cap(**kw: Any) -> dict[str, Any]:
                out_e = orig_eval(**kw)
                out_e["oracle"]["has_unseen_capture_shift"] = True
                return out_e

            hooks["evaluator_fn"] = _eval_cap
        vkw = dict(
            expected_git_head=_MOCK_HEAD, expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR, expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha, expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys, expected_total_jobs=3,
            require_text_controls=False, _claim_root_override=reg_d,
        )
        assert mod.verify_sealed_run(run_d, recompute_scorecard=False, **vkw)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **vkw)["oracle_rescore_verified"] is True

    truth_k = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)

    def _assert_all_5_routes_refuse_and_preserve(
        *, tag: str, with_prefix: bool, setup_stage_fn: Any
    ) -> None:
        pf_m, pp_m = _make_pred_and_pref(with_prefix)
        id_res = (
            (lambda lid, di, ck: (sid, sid, True, pref_dig))
            if with_prefix
            else (lambda lid, di, ck: (sid, None, False, None))
        )
        for route in (
            "direct_publish",
            "worker_resume",
            "pre_pub_exception",
            "parent_adopt_with_identity",
            "parent_adopt_digest_only",
        ):
            run_r = tmp_path / f"m1k_{tag}_{route}"
            reg_r = tmp_path / f"reg_m1k_{tag}_{route}"
            hr = mod._acquire_one_shot_execution_claim(
                run_r, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_r
            )
            jp_r = run_r / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_r = run_r / "commitments" / f"round10_unified__{job_key}.json"
            try:
                if route == "pre_pub_exception":
                    snap_box: list[tuple[Path, dict[str, tuple[int, bytes]]]] = []

                    def _boom_k(_v: str) -> Any:
                        st_loc = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                        snap_box.append((st_loc, _snapshot(st_loc)))
                        raise RuntimeError("m1k_pre_pub_boom")

                    with monkeypatch.context() as mp:
                        mp.setattr(mod, "_build_r10_estimator", _boom_k)
                        res_e = mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_r), "commit_path": str(cp_r),
                            "predictions_dir": str(run_r / "predictions"), "allow_resume": False,
                            "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                            "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                        })
                    assert len(snap_box) == 1
                    assert res_e["status"] == "error" and res_e["error_phase"] == "pre_publication"
                    assert res_e["committed_publication_preserved"] is False
                    assert _snapshot(snap_box[0][0]) == snap_box[0][1]
                    continue

                stage_r = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                snap_before = _snapshot(stage_r)
                assert len(snap_before) >= 1
                for _attempt in range(2):
                    if route == "direct_publish":
                        rec_r = _make_record("round10_unified", pf_m, claim_id=hr.claim_id, claim_nonce=hr.run_nonce, with_prefix=with_prefix)
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod.publish_sealed_job_artifacts(
                                pred=pf_m, record=rec_r, provenance=prov,
                                claim_id=hr.claim_id, claim_nonce=hr.run_nonce,
                                suite=mod.SUITE_NAME, variant="round10_unified",
                                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                                study_id=sid, seed=0, study_input_digest=sdig,
                                require_v3_strict=True, runtime_sec=1.0,
                                predictions_dir=run_r / "predictions", job_path=jp_r, commit_path=cp_r,
                                pred_pref=pp_m,
                                prefix_study_id=(sid if with_prefix else None),
                                prefix_study_input_digest=(pref_dig if with_prefix else None),
                                prefix_k=(k_pref if with_prefix else None),
                            )
                    elif route == "worker_resume":
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_r), "commit_path": str(cp_r),
                                "predictions_dir": str(run_r / "predictions"), "allow_resume": True,
                                "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                            })
                    elif route == "parent_adopt_with_identity":
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._adopt_unrecorded_prior_checkpoints(
                                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                  "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                provenance=prov,
                                study_digest_resolver=lambda lid, di, ck: sdig,
                                study_identity_resolver=id_res,
                            )
                    else:
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._adopt_unrecorded_prior_checkpoints(
                                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                  "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                provenance=prov,
                                study_digest_resolver=lambda lid, di, ck: sdig,
                                study_identity_resolver=None,
                            )
                    assert _snapshot(stage_r) == snap_before, f"{tag}/{route}: evidence modified on refusal!"
            finally:
                hr.release()

    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        synth_lw = types.SimpleNamespace(
            law_id=law_id, family_id="mock_fam",
            stress_family=("F2" if with_prefix else "F1"),
            evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
            outcome_type="binary", modality="tabular_only",
            structurally_identified=True, ate_feasible=True, ate_infeasibility_kind=None,
            cate_feasible=True, cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=bool(with_prefix), draws=(0,), has_numeric_notes=False,
            sample_draw=lambda _di, _st=study, _tr=truth_k: (_st, _tr),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_lw: [_lw])
        monkeypatch.setattr(mod, "apply_paired_numeric_control", lambda st, **kw: st)

        # --- PART A: Production-format readable wrong-study JSON temporaries (job / commit / bundle) ---
        # Pre-generate authentic wrong-study JSON temporary bytes using real `os._exit(137)` children!
        wrong_temp_templates: dict[str, tuple[str, bytes]] = {}
        for stop_k, prefix_nm in (
            ("pre_replace_job", ".job.json.tmp."),
            ("pre_replace_commit", ".commitment.json.tmp."),
            ("pre_replace_bundle", ".publication_bundle.json.tmp."),
        ):
            donor_run = tmp_path / f"m1k_donor_{mode}_{stop_k}"
            donor_reg = tmp_path / f"reg_m1k_donor_{mode}_{stop_k}"
            hd = mod._acquire_one_shot_execution_claim(
                donor_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=donor_reg
            )
            try:
                donor_st = _spawn_phase1_crash_at(
                    donor_run, claim_id=hd.claim_id, claim_nonce=hd.run_nonce,
                    with_prefix=with_prefix, stop_kind=stop_k,
                    use_sid=wrong_sid, use_sdig=wrong_sdig, use_pdig=wrong_pref_dig,
                )
                matches = [p for p in donor_st.iterdir() if p.name.startswith(prefix_nm)]
                assert len(matches) == 1, f"Expected 1 {prefix_nm} temp in donor, got {matches}"
                tbytes = matches[0].read_bytes()
                tdoc = json.loads(tbytes.decode("utf-8"))
                assert tdoc["study_id"] == wrong_sid and tdoc["study_input_digest"] == wrong_sdig
                wrong_temp_templates[stop_k] = (matches[0].name, tbytes)
            finally:
                hd.release()

        for stop_k, (tname, tbytes) in wrong_temp_templates.items():
            def _setup_wrong_json_tmp(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _tn: str = tname, _tb: bytes = tbytes,
            ) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_npz"
                )
                # Stamp matching claim_id/claim_nonce so ONLY study_id/digest differs (strongest test!)
                doc_w = json.loads(_tb.decode("utf-8"))
                doc_w["claim_id"] = cid
                doc_w["claim_nonce"] = cnonce
                (st / _tn).write_text(
                    json.dumps(doc_w, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag=f"{mode}_{stop_k}", with_prefix=with_prefix, setup_stage_fn=_setup_wrong_json_tmp
            )

        # --- PART A2: Hostile JSON temporaries (non-dict, empty {}, non-JSON text, wrong claim/nonce, dup key) ---
        hostile_json_payloads = [
            ("non_dict_list", ".job.json.tmp.99999.1", b"[1, 2, 3]\n"),
            ("empty_obj", ".job.json.tmp.99999.2", b"{}\n"),
            ("non_json_text", ".commitment.json.tmp.99999.3", b"foreign evidence not json\n"),
            ("dup_key", ".job.json.tmp.99999.4", b'{"study_id":"a","study_id":"b"}\n'),
        ]
        for htag, hname, hbytes in hostile_json_payloads:
            def _setup_hostile(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _hn: str = hname, _hb: bytes = hbytes,
            ) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_npz"
                )
                (st / _hn).write_bytes(_hb)
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag=f"{mode}_hostile_{htag}", with_prefix=with_prefix, setup_stage_fn=_setup_hostile
            )

        # Also check wrong claim_id, unauthorized claim_nonce, and conflicting prediction_digest on readable commitment temp!
        donor_ok_run = tmp_path / f"m1k_donor_ok_comm_{mode}"
        donor_ok_reg = tmp_path / f"reg_m1k_donor_ok_comm_{mode}"
        h_dok = mod._acquire_one_shot_execution_claim(
            donor_ok_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=donor_ok_reg
        )
        try:
            st_dok = _spawn_phase1_crash_at(
                donor_ok_run, claim_id=h_dok.claim_id, claim_nonce=h_dok.run_nonce,
                with_prefix=with_prefix, stop_kind="pre_replace_commit",
            )
            c_tmps = [p for p in st_dok.iterdir() if p.name.startswith(".commitment.json.tmp.")]
            assert len(c_tmps) == 1
            ok_comm_tmp_name = c_tmps[0].name
            ok_comm_tmp_doc = json.loads(c_tmps[0].read_text(encoding="utf-8"))
        finally:
            h_dok.release()

        for mut_tag in ("wrong_claim_id", "conflicting_pred_digest"):
            def _setup_comm_mut(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _mt: str = mut_tag,
                _cnm: str = ok_comm_tmp_name, _base_doc: dict[str, Any] = ok_comm_tmp_doc,
            ) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_npz"
                )
                doc_m = dict(_base_doc)
                doc_m["claim_id"] = ("f" * 32 if cid != "f" * 32 else "e" * 32) if _mt == "wrong_claim_id" else cid
                doc_m["claim_nonce"] = cnonce
                if _mt == "conflicting_pred_digest":
                    doc_m["prediction_digest"] = "0" * 64 if doc_m["prediction_digest"] != "0" * 64 else "1" * 64
                (st / _cnm).write_text(
                    json.dumps(doc_m, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag=f"{mode}_{mut_tag}", with_prefix=with_prefix, setup_stage_fn=_setup_comm_mut
            )

        # Unauthorized claim_nonce on readable commitment temp (enforced by worker_resume, pre_pub_exception, parent_adopt!)
        run_un = tmp_path / f"m1k_unauth_nonce_{mode}"
        reg_un = tmp_path / f"reg_m1k_unauth_nonce_{mode}"
        hun = mod._acquire_one_shot_execution_claim(
            run_un, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_un
        )
        try:
            st_un = _spawn_phase1_crash_at(
                run_un, claim_id=hun.claim_id, claim_nonce=hun.run_nonce, with_prefix=with_prefix, stop_kind="after_npz"
            )
            doc_un = dict(ok_comm_tmp_doc)
            doc_un["claim_id"] = hun.claim_id
            doc_un["claim_nonce"] = "a" * 32 if hun.run_nonce != "a" * 32 else "b" * 32
            (st_un / ok_comm_tmp_name).write_text(
                json.dumps(doc_un, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                encoding="utf-8",
            )
            snap_un = _snapshot(st_un)
            id_res_un = (
                (lambda lid, di, ck: (sid, sid, True, pref_dig))
                if with_prefix
                else (lambda lid, di, ck: (sid, None, False, None))
            )
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="unauthorized claim_nonce"):
                    mod._adopt_unrecorded_prior_checkpoints(
                        [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                          "control_kind": ctrl,
                          "job_path": str(run_un / "jobs" / "round10_unified" / f"{job_key}.json"),
                          "commit_path": str(run_un / "commitments" / f"round10_unified__{job_key}.json")}],
                        claim_handle=hun, ext_ledger={}, predictions_dir=run_un / "predictions",
                        provenance=prov, study_digest_resolver=lambda lid, di, ck: sdig,
                        study_identity_resolver=id_res_un,
                    )
                assert _snapshot(st_un) == snap_un
        finally:
            hun.release()

        # --- PART B: All 3 Astra #1j Incompatible-Prefix Constructions ---
        _, pp_alt = _make_pred_and_pref(True)
        assert pp_alt is not None
        if with_prefix:
            # B1: Same-ID prefix with DIFFERENT factual inputs/digest alongside genuine full NPZ
            def _setup_same_id_diff_pref(run_d: Path, cid: str, cnonce: str) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=False, stop_kind="after_npz"
                )
                mod.save_r10_prediction_npz(
                    pp_alt, st, suite=mod.SUITE_NAME, variant="round10_unified",
                    law_id=law_id, draw_idx=draw_idx, control_kind="capture_shift_prefix",
                    study_id=sid, seed=0, study_input_digest=alt_same_id_pref_dig, require_v3_strict=True,
                )
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag="same_id_diff_pref", with_prefix=True, setup_stage_fn=_setup_same_id_diff_pref
            )

            # B3: Genuine full + genuine prefix alongside readable incompatible same-ID prefix `.tmp.*.npz`!
            donor_p_run = tmp_path / "m1k_donor_alt_pref_tmp"
            donor_p_reg = tmp_path / "reg_m1k_donor_alt_pref_tmp"
            hdp = mod._acquire_one_shot_execution_claim(
                donor_p_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=donor_p_reg
            )
            try:
                donor_p_st = _spawn_phase1_crash_at(
                    donor_p_run, claim_id=hdp.claim_id, claim_nonce=hdp.run_nonce,
                    with_prefix=True, stop_kind="pre_replace_prefix_npz",
                    use_sid=sid, use_sdig=sdig, use_pdig=alt_same_id_pref_dig,
                )
                p_tmps = [p for p in donor_p_st.iterdir() if "capture_shift_prefix" in p.name and ".tmp." in p.name]
                assert len(p_tmps) == 1
                alt_pref_tmp_name, alt_pref_tmp_bytes = p_tmps[0].name, p_tmps[0].read_bytes()
            finally:
                hdp.release()

            def _setup_genuine_plus_alt_pref_tmp(
                run_d: Path, cid: str, cnonce: str,
                _nm: str = alt_pref_tmp_name, _by: bytes = alt_pref_tmp_bytes,
            ) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=True, stop_kind="after_npz"
                )
                (st / _nm).write_bytes(_by)
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag="genuine_plus_alt_pref_tmp", with_prefix=True, setup_stage_fn=_setup_genuine_plus_alt_pref_tmp
            )
        else:
            # B2: Inapplicable prefix accompanying an ordinary job!
            def _setup_inapplicable_pref(run_d: Path, cid: str, cnonce: str) -> Path:
                st = _spawn_phase1_crash_at(
                    run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=False, stop_kind="after_npz"
                )
                mod.save_r10_prediction_npz(
                    pp_alt, st, suite=mod.SUITE_NAME, variant="round10_unified",
                    law_id=law_id, draw_idx=draw_idx, control_kind="capture_shift_prefix",
                    study_id=sid, seed=0, study_input_digest=pref_dig, require_v3_strict=True,
                )
                return st

            _assert_all_5_routes_refuse_and_preserve(
                tag="inapplicable_pref_on_ord", with_prefix=False, setup_stage_fn=_setup_inapplicable_pref
            )

        # --- PART C: Genuine truncated temporaries + genuine readable pre-replace JSON temps recover cleanly! ---
        id_res_c = (
            (lambda lid, di, ck: (sid, sid, True, pref_dig))
            if with_prefix
            else (lambda lid, di, ck: (sid, None, False, None))
        )
        for clean_kind in ("truncated_temps", "readable_pre_replace_bundle_tmp"):
            run_c = tmp_path / f"m1k_clean_{mode}_{clean_kind}"
            reg_c = tmp_path / f"reg_m1k_clean_{mode}_{clean_kind}"
            hc = mod._acquire_one_shot_execution_claim(
                run_c, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_c
            )
            jp_c = run_c / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_c = run_c / "commitments" / f"round10_unified__{job_key}.json"
            try:
                if clean_kind == "truncated_temps":
                    st_c = _spawn_phase1_crash_at(
                        run_c, claim_id=hc.claim_id, claim_nonce=hc.run_nonce,
                        with_prefix=with_prefix, stop_kind="after_npz",
                    )
                    exact_npz = f"round10_unified__{law_id}__d{draw_idx}__{ctrl}__{sid}__s0.npz"
                    (st_c / f".{exact_npz}.tmp.99999.1.npz").write_bytes(b"PK\x03\x04truncated")
                    (st_c / ".job.json.tmp.99999.2").write_bytes(b'{"claim_id":"ab')
                    (st_c / ".commitment.json.tmp.99999.3").write_bytes(b"")
                    (st_c / ".publication_bundle.json.tmp.99999.4").write_bytes(b'{"schema_version":"r10')
                else:
                    st_c = _spawn_phase1_crash_at(
                        run_c, claim_id=hc.claim_id, claim_nonce=hc.run_nonce,
                        with_prefix=with_prefix, stop_kind="pre_replace_bundle",
                    )
                    assert any(p.name.startswith(".publication_bundle.json.tmp.") for p in st_c.iterdir())
                rem_c, _, n_ad_c, _ = mod._adopt_unrecorded_prior_checkpoints(
                    [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                      "control_kind": ctrl, "job_path": str(jp_c), "commit_path": str(cp_c)}],
                    claim_handle=hc, ext_ledger={}, predictions_dir=run_c / "predictions",
                    provenance=prov,
                    study_digest_resolver=lambda lid, di, ck: sdig,
                    study_identity_resolver=id_res_c,
                )
                assert n_ad_c == 0 and len(rem_c) == 1 and not st_c.exists()
                _finish_archive_and_verify(run_c, reg_c, hc, with_prefix=with_prefix)
            finally:
                hc.release()


# ---------------------------------------------------------------------------
# AUD10-M1E-P1-01 (M1l): 100% shared-validator parity for uncommitted Phase-1
# staging cleanup (all 4 callers authorized nonces, all 6 provenance fields +
# checkpoint_config_sha256, prefix/validation/repeated-doc cross-entry checks,
# strict RFC-8259 truncation classifier, and recursive math.isfinite guard)
# ---------------------------------------------------------------------------


def test_astra_m1l_shared_validator_parity_nonce_provenance_and_strict_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1E-P1-01 (M1l): Closes ALL 5 Astra #1k parity gaps in uncommitted Phase-1 cleanup:
    1. Authorized `valid_run_nonces` enforced across ALL 4 callers including `publish_sealed_job_artifacts`
       (rejects rogue nonces in job/commitment/bundle temps 6/6 on direct pub & all other routes;
       preserves legitimate cross-nonce direct-pub retry via receipt history; fails closed if empty/None).
    2. Complete 6-field provenance (`git_head`, `worktree_content_sha256`, `manifest_sha256`,
       `oci_tree_sha1`, `encoder_weights_sha256`, `encoder_tokenizer_bundle_sha256`,
       `encoder_tokenizer_json_sha256`) + canonical `checkpoint_config_sha256` verification,
       including genuine unedited production-writer provenance contradictions after claim turnover (16/16).
    3. Complete prefix (`prediction_digest`, `extra_sha256`, `bundle_sha256`, `n_q`/`k_prefix`) +
       `validation.digest_sha256` + strict full consistency across repeated readable job/commitment docs.
    4. Exact RFC-8259 streaming truncation classifier (`_validate_truncated_json_object_prefix`) +
       `raw_decode` rejecting complete JSON followed by trailing garbage bytes (10/10), mid-stream
       syntax errors, and truncated wrong-study JSON with completed contradicting fields, while
       passing EVERY proper byte-prefix truncation of legitimate own-production JSON objects.
    5. Recursive `math.isfinite` guard rejecting numeric overflow (`1e500` -> `inf`) in staged JSON.
    """
    import subprocess
    import sys
    import textwrap
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1l", 0, "factual"
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    wrong_sid = "r10_mock_wrong_study_m1l"
    k_pref = 2

    study = FactualStudy(
        study_id=sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    wrong_study = FactualStudy(
        study_id=wrong_sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([1, 0] * 4, dtype=np.int8),
        Y_ctx=np.array([1.0, 0.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.ones((8, 2), dtype=np.float64),
        X_manual_q=np.ones((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    wrong_sdig = wrong_study.input_digest()
    pref_dig = dev_adj._slice_study_query_prefix(study, k_pref).input_digest()
    wrong_pref_dig = dev_adj._slice_study_query_prefix(wrong_study, k_pref).input_digest()

    # --- UNIT PROOF: Exact RFC-8259 streaming prefix validator ---
    sample_obj_str = json.dumps(
        {
            "abstained": False,
            "claim_id": "a" * 32,
            "nested": {"arr": [1, -2.5, 1e-4, True, None, "esc\"\\/\n\u0041"]},
            "study_id": sid,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    for cut in range(1, len(sample_obj_str)):
        ok_cut, _ = mod._validate_truncated_json_object_prefix(sample_obj_str[:cut])
        assert ok_cut is True, f"Legitimate prefix cut={cut} rejected: {sample_obj_str[:cut]!r}"
    # Complete object is NOT a proper truncated prefix, trailing garbage & syntax errors MUST fail!
    assert mod._validate_truncated_json_object_prefix(sample_obj_str)[0] is False
    assert mod._validate_truncated_json_object_prefix(sample_obj_str + " trailing")[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": ???')[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": 1, "a": 2')[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": 1e500')[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": NaN')[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": [1, 2}')[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": 1, }')[0] is False

    # Fail-closed check: `_cleanup_uncommitted_stage_dir` refuses when valid_run_nonces is None or empty!
    dummy_stage = tmp_path / "dummy_stage_no_nonce"
    dummy_stage.mkdir()
    (dummy_stage / ".job.json.tmp.1.1").write_bytes(b"")
    for bad_nonces in (None, set()):
        with pytest.raises(RuntimeError, match="insufficient independent study identity/digest/claim/nonce/provenance"):
            mod._cleanup_uncommitted_stage_dir(
                dummy_stage, variant="round10_unified", law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, allow_prefix=False, expected_study_digest=sdig,
                expected_claim_id="a" * 32, valid_run_nonces=bad_nonces, expected_provenance=prov,
            )
    assert (dummy_stage / ".job.json.tmp.1.1").is_file()

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35), mu1=np.full(4, 0.45), cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5), ate=0.10, ate_se=0.05,
            ate_ci_low=0.0, ate_ci_high=0.20, extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate), ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low), ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str, pred_obj: CausalPrediction, *, claim_id: str, claim_nonce: str,
        with_prefix: bool, rec_sid: str = sid, rec_sdig: str = sdig, rec_pdig: str = pref_dig,
        rec_prov: Mapping[str, Any] = prov,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok",
            "error": None, "traceback": None, "variant": variant, "seed": 0,
            "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
            "study_id": rec_sid, "study_input_digest": rec_sdig,
            "commit_sha": rec_prov["git_head"], "worktree_content_sha256": rec_prov["worktree_content_sha256"],
            "claim_id": claim_id, "claim_nonce": claim_nonce,
            "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
            "validation": {
                "validate_ok": True, "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(pred_obj.digest(rec_sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate), "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low), "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(), "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec, prov=rec_prov, variant=variant, law_id=law_id, draw_idx=draw_idx,
            control_kind=ctrl, study_digest=rec_sdig,
            prefix_digest=(rec_pdig if (with_prefix and variant == "round10_unified") else ""),
        )
        return rec

    def _spawn_phase1_at(
        run_d: Path, *, claim_id: str, claim_nonce: str, with_prefix: bool, stop_kind: str,
        use_sid: str = sid, use_sdig: str = sdig, use_pdig: str = pref_dig,
        use_prov: Mapping[str, Any] = prov,
    ) -> Path:
        pf_c, pp_c = _make_pred_and_pref(with_prefix)
        rec_c = _make_record(
            "round10_unified", pf_c, claim_id=claim_id, claim_nonce=claim_nonce,
            with_prefix=with_prefix, rec_sid=use_sid, rec_sdig=use_sdig, rec_pdig=use_pdig, rec_prov=use_prov,
        )
        child_script = textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path
            import numpy as np
            from scripts.swarm import run_r10_sealed_eval as mod
            from oci.swarm_pipeline.schema import CausalPrediction

            cfg = json.loads(sys.argv[1])
            run_d = Path(cfg["run_d"])
            with_prefix = bool(cfg["with_prefix"])
            stop_kind = cfg["stop_kind"]
            law_id, draw_idx, ctrl = cfg["law_id"], int(cfg["draw_idx"]), cfg["ctrl"]
            sid, sdig, pref_dig = cfg["sid"], cfg["sdig"], cfg["pref_dig"]
            k_pref = int(cfg["k_pref"])
            prov = cfg["prov"]
            job_key = f"{law_id}__d{draw_idx}__{ctrl}"

            pf = CausalPrediction(
                mu0=np.asarray(cfg["pf_mu0"], dtype=np.float64),
                mu1=np.asarray(cfg["pf_mu1"], dtype=np.float64),
                cate=np.asarray(cfg["pf_cate"], dtype=np.float64),
                propensity_q=np.asarray(cfg["pf_prop"], dtype=np.float64),
                ate=float(cfg["pf_ate"]), ate_se=float(cfg["pf_ate_se"]),
                ate_ci_low=float(cfg["pf_ci_lo"]), ate_ci_high=float(cfg["pf_ci_hi"]),
                extra=cfg["pf_extra"],
            )
            pp = None
            if with_prefix:
                pp = CausalPrediction(
                    mu0=np.asarray(cfg["pp_mu0"], dtype=np.float64),
                    mu1=np.asarray(cfg["pp_mu1"], dtype=np.float64),
                    cate=np.asarray(cfg["pp_cate"], dtype=np.float64),
                    propensity_q=np.asarray(cfg["pp_prop"], dtype=np.float64),
                    ate=float(cfg["pp_ate"]), ate_se=float(cfg["pp_ate_se"]),
                    ate_ci_low=float(cfg["pp_ci_lo"]), ate_ci_high=float(cfg["pp_ci_hi"]),
                    extra=cfg["pp_extra"],
                )

            orig_save = mod.save_r10_prediction_npz
            orig_replace = os.replace
            orig_write = mod._durable_atomic_write_json
            calls = [0]
            target_calls = 2 if with_prefix else 1

            def _hook_save(*a, **kw):
                res = orig_save(*a, **kw)
                calls[0] += 1
                if stop_kind == "after_npz" and calls[0] == target_calls:
                    os._exit(137)
                return res

            def _hook_replace(src, dst):
                dnm = Path(dst).name
                if stop_kind == "pre_replace_job" and dnm == "job.json":
                    os._exit(137)
                if stop_kind == "pre_replace_commit" and dnm == "commitment.json":
                    os._exit(137)
                if stop_kind == "pre_replace_bundle" and dnm == "publication_bundle.json":
                    os._exit(137)
                return orig_replace(src, dst)

            def _hook_write(path, payload, *, sanitize=True):
                orig_write(path, payload, sanitize=sanitize)
                dnm = Path(path).name
                if stop_kind == "after_job" and dnm == "job.json":
                    os._exit(137)
                if stop_kind == "after_commit" and dnm == "commitment.json":
                    os._exit(137)

            mod.save_r10_prediction_npz = _hook_save
            os.replace = _hook_replace
            mod._durable_atomic_write_json = _hook_write

            mod.publish_sealed_job_artifacts(
                pred=pf, record=cfg["rec"], provenance=prov,
                claim_id=cfg["claim_id"], claim_nonce=cfg["claim_nonce"],
                suite=mod.SUITE_NAME, variant="round10_unified",
                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=True, runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=run_d / "jobs" / "round10_unified" / f"{job_key}.json",
                commit_path=run_d / "commitments" / f"round10_unified__{job_key}.json",
                pred_pref=pp,
                prefix_study_id=(sid if with_prefix else None),
                prefix_study_input_digest=(pref_dig if with_prefix else None),
                prefix_k=(k_pref if with_prefix else None),
            )
            """
        )
        cfg_json = json.dumps({
            "run_d": str(run_d), "with_prefix": bool(with_prefix), "stop_kind": stop_kind,
            "law_id": law_id, "draw_idx": draw_idx, "ctrl": ctrl,
            "sid": use_sid, "sdig": use_sdig, "pref_dig": use_pdig, "k_pref": k_pref,
            "prov": dict(use_prov), "claim_id": claim_id, "claim_nonce": claim_nonce,
            "pf_extra": pf_c.extra, "pp_extra": (pp_c.extra if pp_c is not None else None),
            "pf_mu0": pf_c.mu0.tolist(), "pf_mu1": pf_c.mu1.tolist(),
            "pf_cate": pf_c.cate.tolist(), "pf_prop": pf_c.propensity_q.tolist(),
            "pf_ate": float(pf_c.ate), "pf_ate_se": float(pf_c.ate_se),
            "pf_ci_lo": float(pf_c.ate_ci_low), "pf_ci_hi": float(pf_c.ate_ci_high),
            "pp_mu0": (pp_c.mu0.tolist() if pp_c is not None else None),
            "pp_mu1": (pp_c.mu1.tolist() if pp_c is not None else None),
            "pp_cate": (pp_c.cate.tolist() if pp_c is not None else None),
            "pp_prop": (pp_c.propensity_q.tolist() if pp_c is not None else None),
            "pp_ate": (float(pp_c.ate) if pp_c is not None else None),
            "pp_ate_se": (float(pp_c.ate_se) if pp_c is not None else None),
            "pp_ci_lo": (float(pp_c.ate_ci_low) if pp_c is not None else None),
            "pp_ci_hi": (float(pp_c.ate_ci_high) if pp_c is not None else None),
            "rec": rec_c,
        })
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.Popen(
            [sys.executable, "-c", child_script, cfg_json],
            cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        _, err_s = p.communicate(timeout=30)
        assert p.returncode == 137, f"{stop_kind}: expected 137, got {p.returncode}; stderr={err_s[-400:]}"
        stage_d = run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
        assert stage_d.is_dir() and not (stage_d / "publication_bundle.json").exists()
        return stage_d

    def _snap(stage_d: Path) -> dict[str, tuple[int, bytes]]:
        return {p.name: (p.stat().st_ino, p.read_bytes()) for p in sorted(stage_d.iterdir())}

    def _finish_and_verify(run_d: Path, reg_d: Path, handle: Any, *, with_prefix: bool) -> None:
        commitments: dict[str, dict[str, Any]] = {}
        pf_full, pp_full = _make_pred_and_pref(with_prefix)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = pf_full if rem_var == "round10_unified" else _make_variant_pred(rem_var)
            rec_v = _make_record(rem_var, pred_v, claim_id=handle.claim_id, claim_nonce=handle.run_nonce, with_prefix=with_prefix)
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            use_pref = bool(with_prefix and rem_var == "round10_unified")
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v, record=rec_v, provenance=prov,
                claim_id=handle.claim_id, claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME, variant=rem_var, law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=is_strict, runtime_sec=1.0,
                predictions_dir=run_d / "predictions", job_path=jp_v, commit_path=cp_v,
                pred_pref=(pp_full if use_pref else None),
                prefix_study_id=(sid if use_pref else None),
                prefix_study_input_digest=(pref_dig if use_pref else None),
                prefix_k=(k_pref if use_pref else None),
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v
        mod._finalize_archive_cleanliness_before_scoring(run_d)
        comm_list = sorted(commitments.values(), key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(meta_p, {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION, "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE", "seed": 0, "n_laws": 1, "n_draws": 1,
            "n_jobs_expected": 3, "n_jobs_committed": 3, "n_resumed": 0, "n_errors": 0, "workers": 1,
            "run_start_utc": now_iso, "run_end_utc": now_iso, "calendar_wall_time_sec": 0.1,
            "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
            "emission_commitments_sha256": comm_sha, "code_provenance": prov,
        })
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None,
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(sc_p, {
            "suite": mod.SUITE_NAME, "generated_utc": now_iso,
            "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
        })
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha,
        )
        handle.release()
        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id, has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary", draws=(0,), has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_cap(**kw: Any) -> dict[str, Any]:
                out_e = orig_eval(**kw)
                out_e["oracle"]["has_unseen_capture_shift"] = True
                return out_e

            hooks["evaluator_fn"] = _eval_cap
        vkw = dict(
            expected_git_head=_MOCK_HEAD, expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR, expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha, expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys, expected_total_jobs=3,
            require_text_controls=False, _claim_root_override=reg_d,
        )
        assert mod.verify_sealed_run(run_d, recompute_scorecard=False, **vkw)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **vkw)["oracle_rescore_verified"] is True

    truth_l = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)

    def _assert_all_routes_refuse_twice(
        *, tag: str, with_prefix: bool, setup_stage_fn: Any,
        routes: tuple[str, ...] = ("direct_publish", "worker_resume", "pre_pub_exception", "parent_adopt_with_identity"),
    ) -> None:
        pf_m, pp_m = _make_pred_and_pref(with_prefix)
        id_res = (
            (lambda lid, di, ck: (sid, sid, True, pref_dig))
            if with_prefix
            else (lambda lid, di, ck: (sid, None, False, None))
        )
        for route in routes:
            run_r = tmp_path / f"m1l_{tag}_{route}"
            reg_r = tmp_path / f"reg_m1l_{tag}_{route}"
            hr = mod._acquire_one_shot_execution_claim(
                run_r, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_r
            )
            jp_r = run_r / "jobs" / "round10_unified" / f"{job_key}.json"
            cp_r = run_r / "commitments" / f"round10_unified__{job_key}.json"
            try:
                if route == "pre_pub_exception":
                    snap_box: list[tuple[Path, dict[str, tuple[int, bytes]]]] = []

                    def _boom_l(_v: str) -> Any:
                        st_loc = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                        snap_box.append((st_loc, _snap(st_loc)))
                        raise RuntimeError("m1l_pre_pub_boom")

                    with monkeypatch.context() as mp:
                        mp.setattr(mod, "_build_r10_estimator", _boom_l)
                        res_e = mod._worker_run_sealed_estimator_job({
                            "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                            "control_kind": ctrl, "seed": 0, "provenance": prov,
                            "job_path": str(jp_r), "commit_path": str(cp_r),
                            "predictions_dir": str(run_r / "predictions"), "allow_resume": False,
                            "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                            "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                        })
                    assert len(snap_box) == 1
                    assert res_e["status"] == "error" and res_e["error_phase"] == "pre_publication"
                    assert res_e["committed_publication_preserved"] is False
                    assert _snap(snap_box[0][0]) == snap_box[0][1]
                    continue

                stage_r = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                snap_before = _snap(stage_r)
                for _attempt in range(2):
                    if route == "direct_publish":
                        rec_r = _make_record("round10_unified", pf_m, claim_id=hr.claim_id, claim_nonce=hr.run_nonce, with_prefix=with_prefix)
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod.publish_sealed_job_artifacts(
                                pred=pf_m, record=rec_r, provenance=prov,
                                claim_id=hr.claim_id, claim_nonce=hr.run_nonce,
                                suite=mod.SUITE_NAME, variant="round10_unified",
                                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                                study_id=sid, seed=0, study_input_digest=sdig,
                                require_v3_strict=True, runtime_sec=1.0,
                                predictions_dir=run_r / "predictions", job_path=jp_r, commit_path=cp_r,
                                pred_pref=pp_m,
                                prefix_study_id=(sid if with_prefix else None),
                                prefix_study_input_digest=(pref_dig if with_prefix else None),
                                prefix_k=(k_pref if with_prefix else None),
                            )
                    elif route == "worker_resume":
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_r), "commit_path": str(cp_r),
                                "predictions_dir": str(run_r / "predictions"), "allow_resume": True,
                                "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                            })
                    else:
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._adopt_unrecorded_prior_checkpoints(
                                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                  "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                provenance=prov,
                                study_digest_resolver=lambda lid, di, ck: sdig,
                                study_identity_resolver=id_res,
                            )
                    assert _snap(stage_r) == snap_before, f"{tag}/{route}: evidence modified on refusal!"
            finally:
                hr.release()

    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        pf_m, pp_m = _make_pred_and_pref(with_prefix)
        synth_lw = types.SimpleNamespace(
            law_id=law_id, family_id="mock_fam",
            stress_family=("F2" if with_prefix else "F1"),
            evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
            outcome_type="binary", modality="tabular_only",
            structurally_identified=True, ate_feasible=True, ate_infeasibility_kind=None,
            cate_feasible=True, cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=bool(with_prefix), draws=(0,), has_numeric_notes=False,
            sample_draw=lambda _di, _st=study, _tr=truth_l: (_st, _tr),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_lw: [_lw])
        monkeypatch.setattr(mod, "apply_paired_numeric_control", lambda st, **kw: st)
        id_res_m = (
            (lambda lid, di, ck: (sid, sid, True, pref_dig))
            if with_prefix
            else (lambda lid, di, ck: (sid, None, False, None))
        )

        # Pre-generate authentic donor templates for matching study (job, commit, bundle temps)
        donor_templates: dict[str, tuple[str, bytes]] = {}
        for stop_k, pref_nm in (
            ("pre_replace_job", ".job.json.tmp."),
            ("pre_replace_commit", ".commitment.json.tmp."),
            ("pre_replace_bundle", ".publication_bundle.json.tmp."),
        ):
            d_run = tmp_path / f"m1l_donor_{mode}_{stop_k}"
            d_reg = tmp_path / f"reg_m1l_donor_{mode}_{stop_k}"
            hd = mod._acquire_one_shot_execution_claim(
                d_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=d_reg
            )
            try:
                dst = _spawn_phase1_at(
                    d_run, claim_id=hd.claim_id, claim_nonce=hd.run_nonce,
                    with_prefix=with_prefix, stop_kind=stop_k,
                )
                ms = [p for p in dst.iterdir() if p.name.startswith(pref_nm)]
                assert len(ms) == 1
                donor_templates[stop_k] = (ms[0].name, ms[0].read_bytes())
            finally:
                hd.release()

        # --- GAP 1: Unauthorized nonce in ALL 3 JSON temp roles via DIRECT PUBLICATION (+ all routes)! ---
        for stop_k, (tname, tbytes) in donor_templates.items():
            def _setup_rogue_nonce(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _tn: str = tname, _tb: bytes = tbytes,
            ) -> Path:
                st = _spawn_phase1_at(run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_npz")
                doc_n = json.loads(_tb.decode("utf-8"))
                doc_n["claim_id"] = cid
                doc_n["claim_nonce"] = "c" * 32 if cnonce != "c" * 32 else "d" * 32
                (st / _tn).write_text(
                    json.dumps(doc_n, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return st

            _assert_all_routes_refuse_twice(
                tag=f"{mode}_rogue_nonce_{stop_k}", with_prefix=with_prefix, setup_stage_fn=_setup_rogue_nonce
            )

        # --- GAP 2: Genuine UNEDITED production-writer provenance contradictions after claim turnover (16/16)! ---
        bad_provs: list[tuple[str, dict[str, Any], tuple[str, ...]]] = []
        p_oci = json.loads(json.dumps(prov))
        p_oci["oci_tree_sha1"] = "f" * 40 if prov["oci_tree_sha1"] != "f" * 40 else "e" * 40
        bad_provs.append(("oci_tree", p_oci, ("pre_replace_job", "after_job")))
        for enc_k in ("weights_sha256", "tokenizer_bundle_sha256", "tokenizer_json_sha256"):
            p_enc = json.loads(json.dumps(prov))
            p_enc["clinical_encoder_provenance"][enc_k] = "9" * 64 if p_enc["clinical_encoder_provenance"][enc_k] != "9" * 64 else "8" * 64
            bad_provs.append((enc_k, p_enc, ("pre_replace_commit", "after_commit")))

        for ptag, bad_p, stop_kinds in bad_provs:
            for sk in stop_kinds:
                run_gp = tmp_path / f"m1l_genprov_{mode}_{ptag}_{sk}"
                reg_gp = tmp_path / f"reg_m1l_genprov_{mode}_{ptag}_{sk}"
                h1 = mod._acquire_one_shot_execution_claim(
                    run_gp, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_gp
                )
                n1 = h1.run_nonce
                st_gp = _spawn_phase1_at(
                    run_gp, claim_id=h1.claim_id, claim_nonce=n1,
                    with_prefix=with_prefix, stop_kind=sk, use_prov=bad_p,
                )
                mod._mark_one_shot_claim_interrupted(h1, reason="prov_turnover_test")
                h1.release()
                h2 = mod._acquire_one_shot_execution_claim(
                    run_gp, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_gp
                )
                try:
                    snap_gp = _snap(st_gp)
                    for _attempt in range(2):
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._adopt_unrecorded_prior_checkpoints(
                                [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                  "control_kind": ctrl,
                                  "job_path": str(run_gp / "jobs" / "round10_unified" / f"{job_key}.json"),
                                  "commit_path": str(run_gp / "commitments" / f"round10_unified__{job_key}.json")}],
                                claim_handle=h2, ext_ledger={}, predictions_dir=run_gp / "predictions",
                                provenance=prov,
                                study_digest_resolver=lambda lid, di, ck: sdig,
                                study_identity_resolver=id_res_m,
                            )
                        assert _snap(st_gp) == snap_gp
                finally:
                    h2.release()

        # --- GAP 3: Validation digest, checkpoint_config_sha256, prefix nested digests/count, & repeated-job discrepancy ---
        j_tname, j_tbytes = donor_templates["pre_replace_job"]
        job_muts: list[tuple[str, Any]] = [
            ("val_digest", lambda d: d["validation"].__setitem__("digest_sha256", "0" * 64)),
            ("ckpt_cfg", lambda d: d.__setitem__("checkpoint_config_sha256", "0" * 64)),
            ("repeated_job_runtime", lambda d: d.__setitem__("runtime_sec", 9.5)),
        ]
        if with_prefix:
            job_muts.extend([
                ("pref_pred_digest", lambda d: d["capture_shift_batch_indep"]["prefix_artifact"].__setitem__("prediction_digest", "0" * 64)),
                ("pref_extra_sha", lambda d: d["capture_shift_batch_indep"]["prefix_artifact"].__setitem__("extra_sha256", "0" * 64)),
                ("pref_bundle_sha", lambda d: d["capture_shift_batch_indep"]["prefix_artifact"].__setitem__("bundle_sha256", "0" * 64)),
                ("pref_count", lambda d: (d["capture_shift_batch_indep"].__setitem__("k_prefix", 1), d["capture_shift_batch_indep"]["prefix_artifact"].__setitem__("n_q", 1))),
            ])
        for mtag, mut_fn in job_muts:
            def _setup_job_mut(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _fn: Any = mut_fn, _jtn: str = j_tname, _jtb: bytes = j_tbytes,
            ) -> Path:
                # Retain genuine finalized `job.json` + genuine NPZs AND add contradictory readable job temp!
                st = _spawn_phase1_at(run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_job")
                doc_m = json.loads(_jtb.decode("utf-8"))
                doc_m["claim_id"] = cid
                doc_m["claim_nonce"] = cnonce
                _fn(doc_m)
                (st / _jtn).write_text(
                    json.dumps(doc_m, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return st

            _assert_all_routes_refuse_twice(
                tag=f"{mode}_jmut_{mtag}", with_prefix=with_prefix, setup_stage_fn=_setup_job_mut
            )

        # --- GAP 4: Complete wrong-study JSON + trailing bytes AND truncated wrong-study JSON ---
        d_wrong_run = tmp_path / f"m1l_wrong_donor_{mode}"
        d_wrong_reg = tmp_path / f"reg_m1l_wrong_donor_{mode}"
        hdw = mod._acquire_one_shot_execution_claim(
            d_wrong_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=d_wrong_reg
        )
        try:
            st_dw = _spawn_phase1_at(
                d_wrong_run, claim_id=hdw.claim_id, claim_nonce=hdw.run_nonce,
                with_prefix=with_prefix, stop_kind="pre_replace_job",
                use_sid=wrong_sid, use_sdig=wrong_sdig, use_pdig=wrong_pref_dig,
            )
            w_ms = [p for p in st_dw.iterdir() if p.name.startswith(".job.json.tmp.")]
            assert len(w_ms) == 1
            w_tname, w_tbytes = w_ms[0].name, w_ms[0].read_bytes()
        finally:
            hdw.release()

        for trunc_tag, suffix_mode in (
            ("wrong_plus_trailing", "trailing"),
            ("wrong_truncated_before_brace", "strip_brace"),
            ("matching_plus_trailing", "matching_trailing"),
            ("numeric_overflow_1e500", "overflow"),
        ):
            def _setup_trunc_or_overflow(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _sm: str = suffix_mode,
                _wtn: str = w_tname, _wtb: bytes = w_tbytes, _jtb: bytes = j_tbytes,
            ) -> Path:
                st = _spawn_phase1_at(run_d, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, stop_kind="after_npz")
                if _sm == "trailing":
                    doc_t = json.loads(_wtb.decode("utf-8"))
                    doc_t["claim_id"] = cid
                    doc_t["claim_nonce"] = cnonce
                    raw = json.dumps(doc_t, sort_keys=True, separators=(",", ":"), allow_nan=False) + " TRAILING_GARBAGE"
                    (st / _wtn).write_text(raw, encoding="utf-8")
                elif _sm == "strip_brace":
                    doc_t = json.loads(_wtb.decode("utf-8"))
                    doc_t["claim_id"] = cid
                    doc_t["claim_nonce"] = cnonce
                    raw = json.dumps(doc_t, sort_keys=True, separators=(",", ":"), allow_nan=False)[:-1]
                    (st / _wtn).write_text(raw, encoding="utf-8")
                elif _sm == "matching_trailing":
                    doc_t = json.loads(_jtb.decode("utf-8"))
                    doc_t["claim_id"] = cid
                    doc_t["claim_nonce"] = cnonce
                    raw = json.dumps(doc_t, sort_keys=True, separators=(",", ":"), allow_nan=False) + " TRAILING_GARBAGE"
                    (st / _wtn).write_text(raw, encoding="utf-8")
                else:
                    doc_t = json.loads(_jtb.decode("utf-8"))
                    doc_t["claim_id"] = cid
                    doc_t["claim_nonce"] = cnonce
                    doc_t["metrics"]["ate_pred"] = 999999.0
                    raw = json.dumps(doc_t, sort_keys=True, separators=(",", ":"), allow_nan=False).replace("999999.0", "1e500")
                    (st / _wtn).write_text(raw + "\n", encoding="utf-8")
                return st

            _assert_all_routes_refuse_twice(
                tag=f"{mode}_{trunc_tag}", with_prefix=with_prefix, setup_stage_fn=_setup_trunc_or_overflow
            )

        # --- POSITIVE CONTROL: Cross-nonce direct-publication retry after claim turnover + genuine truncated prefix ---
        run_pos = tmp_path / f"m1l_pos_turnover_direct_{mode}"
        reg_pos = tmp_path / f"reg_m1l_pos_turnover_direct_{mode}"
        hp1 = mod._acquire_one_shot_execution_claim(
            run_pos, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_pos
        )
        n1_p = hp1.run_nonce
        st_pos = _spawn_phase1_at(
            run_pos, claim_id=hp1.claim_id, claim_nonce=n1_p,
            with_prefix=with_prefix, stop_kind="pre_replace_bundle",
        )
        mod._mark_one_shot_claim_interrupted(hp1, reason="legit_pre_bundle_crash")
        hp1.release()
        hp2 = mod._acquire_one_shot_execution_claim(
            run_pos, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_pos
        )
        assert hp2.run_nonce != n1_p and n1_p in hp2.known_run_nonces
        try:
            # Direct `publish_sealed_job_artifacts` under nonce_2 cleans legitimate nonce_1 pre-bundle staging!
            _finish_and_verify(run_pos, reg_pos, hp2, with_prefix=with_prefix)
            assert not st_pos.exists()
        finally:
            hp2.release()


def test_astra_m1m_receipt_history_partial_fields_and_exact_rfc_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD10-M1E-P1-01 (M1m): Closes ALL 3 final External Astra Audit #1l edge cases across ALL 6 routes:
    1. Authoritative publication-nonce history (`_resolve_authorized_nonces_for_direct_publish`):
       invokes canonical `_validate_known_run_nonces_for_claim` AND reconciles against the
       authoritative external claim & ledger_head (`_reconcile_external_progress_anchors`); refuses
       fail-closed (preserving bytes, inode, and mtime_ns across repeated attempts) on inconsistent
       `known_run_nonces`, self-consistent forged mirror receipts, and corrupt/mismatched receipts
       for all 3 JSON roles x {ordinary, prefix}, while preserving clean turnover recovery.
    2. Complete partial-JSON field validation (`_validate_truncated_json_object_prefix`,
       `_check_partial_json_contradictions`, `_partial_json_matches_complete`): validates ALL
       completed top-level & nested fields (including `checkpoint_config_sha256`,
       `estimator_config_sha256`, `validation.digest_sha256`, container-typed `claim_id: {}` and
       still-open `{"claim_id": {`, `capture_shift_batch_indep.prefix_artifact.*`, `metrics.*`,
       `arrays.*`, fixed-schema unknown keys, and truncated-vs-finalized sibling contradictions),
       including genuine unedited interrupted-writer confirmation, while accepting 100% of proper
       character prefixes of actual production-writer JSON outputs.
    3. Exact RFC-3629 1..3-byte incomplete UTF-8 tail check (`_is_valid_incomplete_utf8_tail`) +
       escape-position guard + strict RFC-8259 trailing whitespace ` \\t\\r\\n` ONLY: refuses invalid
       terminal UTF-8 (`0xFF`, `0x80`, `0xC0`, `0xED 0xA0`, `0xF0 0x80`, `0xF4 0x90`, `\\` + `0xC3`)
       and non-RFC whitespace (`\\x0b`, `\\x0c`, `\\x1c`, `\\x85`, `\\xa0`, `\\u2000`, `\\u3000`), while
       recovering genuine truncated multibyte UTF-8 strings and valid RFC-8259 trailing whitespace.
    """
    import subprocess
    import sys
    import textwrap
    import benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps as dgps_mod

    # --- UNIT PROOFS: Exact RFC-3629 incomplete UTF-8 tail + escape position + strict ASCII digits ---
    for good_tail in (
        b"\xc2", b"\xc3", b"\xdf", b"\xe0", b"\xe2", b"\xed", b"\xef", b"\xf0", b"\xf1", b"\xf4",
        b"\xe0\xa0", b"\xe0\xbf", b"\xe2\x80", b"\xed\x80", b"\xed\x9f",
        b"\xf0\x90", b"\xf0\xbf", b"\xf1\x80", b"\xf4\x80", b"\xf4\x8f",
        b"\xf0\x90\x80", b"\xf1\x80\xbf", b"\xf4\x8f\xbf",
    ):
        assert mod._is_valid_incomplete_utf8_tail(good_tail) is True, f"Valid tail rejected: {good_tail!r}"
    for bad_tail in (
        b"", b"\x00", b"\x7f", b"\x80", b"\xbf", b"\xc0", b"\xc1", b"\xf5", b"\xff",
        b"\xc2\x80", b"\xe0\x80", b"\xe0\x9f", b"\xed\xa0", b"\xed\xbf",
        b"\xf0\x80", b"\xf0\x8f", b"\xf4\x90", b"\xf4\xbf", b"\xf0\x90\x80\x80",
    ):
        assert mod._is_valid_incomplete_utf8_tail(bad_tail) is False, f"Invalid tail accepted: {bad_tail!r}"
    assert mod._validate_truncated_json_object_prefix('{"a": "ok', require_open_string_at_eof=True)[0] is True
    assert mod._validate_truncated_json_object_prefix('{"a": "\\', require_open_string_at_eof=True)[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": "\\u00', require_open_string_at_eof=True)[0] is False
    assert mod._validate_truncated_json_object_prefix('{"a": 1\u0660')[0] is False
    ok_ct, p_ct = mod._validate_truncated_json_object_prefix('{"claim_id": {}, "x": 1')
    assert ok_ct is True and p_ct is not None and p_ct.completed["claim_id"] == {}
    ok_open, p_open = mod._validate_truncated_json_object_prefix('{"claim_id": {')
    assert ok_open is True and p_open is not None and p_open.incomplete_key == "claim_id" and p_open.incomplete_value_kind == "obj"

    prov = _mock_clean_provenance()
    law_id, draw_idx, ctrl = "law_m1m", 0, "factual"
    job_key = f"{law_id}__d{draw_idx}__{ctrl}"
    sid = f"r10_mock_{law_id}_{draw_idx}"
    k_pref = 2
    study = FactualStudy(
        study_id=sid, outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 4, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
    )
    sdig = study.input_digest()
    pref_dig = dev_adj._slice_study_query_prefix(study, k_pref).input_digest()

    def _make_variant_pred(variant: str) -> CausalPrediction:
        if variant in mod.STRICT_V3_VARIANTS:
            return _mock_pred("S3")
        return CausalPrediction(
            mu0=np.full(4, 0.35), mu1=np.full(4, 0.45), cate=np.full(4, 0.10),
            propensity_q=np.full(4, 0.5), ate=0.10, ate_se=0.05,
            ate_ci_low=0.0, ate_ci_high=0.20, extra={"abstained": False},
        )

    def _make_pred_and_pref(with_prefix: bool) -> tuple[CausalPrediction, CausalPrediction | None]:
        pf = _mock_pred("S3")
        if not with_prefix:
            return pf, None
        ex_p = json.loads(json.dumps(pf.extra))
        ex_p["query_structural_supported"] = list(pf.extra["query_structural_supported"][:k_pref])
        ex_p["capture_state_shift"]["unseen_modality_capture_query_mask"] = [False] * k_pref
        ex_p["capture_state_shift"]["unseen_joint_pattern_query_mask"] = [False] * k_pref
        pp = CausalPrediction(
            mu0=np.asarray(pf.mu0[:k_pref], dtype=np.float64),
            mu1=np.asarray(pf.mu1[:k_pref], dtype=np.float64),
            cate=np.asarray(pf.cate[:k_pref], dtype=np.float64),
            propensity_q=np.asarray(pf.propensity_q[:k_pref], dtype=np.float64),
            ate=float(pf.ate), ate_se=float(pf.ate_se),
            ate_ci_low=float(pf.ate_ci_low), ate_ci_high=float(pf.ate_ci_high),
            extra=ex_p,
        )
        return pf, pp

    def _make_record(
        variant: str, pred_obj: CausalPrediction, *, claim_id: str, claim_nonce: str,
        with_prefix: bool, ckpt_override: str | None = None,
    ) -> dict[str, Any]:
        is_strict = variant in mod.STRICT_V3_VARIANTS
        rec = {
            "job_key": job_key, "suite": mod.SUITE_NAME, "status": "ok",
            "error": None, "traceback": None, "variant": variant, "seed": 0,
            "law_id": law_id, "draw_idx": draw_idx, "control_kind": ctrl,
            "study_id": sid, "study_input_digest": sdig,
            "commit_sha": prov["git_head"], "worktree_content_sha256": prov["worktree_content_sha256"],
            "claim_id": claim_id, "claim_nonce": claim_nonce,
            "outcome_type": "binary", "has_ctx_notes": False, "runtime_sec": 1.0,
            "oracle": ({"horizon": None, "has_unseen_capture_shift": True} if with_prefix else {"horizon": None}),
            "validation": {
                "validate_ok": True, "full_arg_validated": is_strict,
                "strict_digest_ok": True if is_strict else None,
                "digest_sha256": str(pred_obj.digest(sid, variant, version=("v3" if is_strict else "v1"), strict=is_strict)),
                "state": "S3" if is_strict else "S2",
            },
            "decision": {"abstained": False},
            "metrics": {
                "ate_pred": float(pred_obj.ate), "ate_se": float(pred_obj.ate_se),
                "ate_ci_low": float(pred_obj.ate_ci_low), "ate_ci_high": float(pred_obj.ate_ci_high),
            },
            "arrays": {
                "mu0_pred": pred_obj.mu0.tolist(), "mu1_pred": pred_obj.mu1.tolist(),
                "cate_pred": pred_obj.cate.tolist(),
            },
            "diagnostics": {"abstained": False},
        }
        _stamp_mock_sealed_job_prov(
            rec, prov=prov, variant=variant, law_id=law_id, draw_idx=draw_idx,
            control_kind=ctrl, study_digest=sdig,
            prefix_digest=(pref_dig if (with_prefix and variant == "round10_unified") else ""),
        )
        if ckpt_override is not None:
            rec["checkpoint_config_sha256"] = ckpt_override
        return rec

    def _snap(stage_d: Path) -> dict[str, tuple[int, int, bytes]]:
        out_s: dict[str, tuple[int, int, bytes]] = {}
        for p in sorted(stage_d.iterdir()):
            st_i = p.stat()
            out_s[p.name] = (st_i.st_ino, st_i.st_mtime_ns, p.read_bytes())
        return out_s

    def _seed_stage_npzs(run_d: Path, *, with_prefix: bool) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
        pf_s, pp_s = _make_pred_and_pref(with_prefix)
        stage_d = run_d / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
        stage_d.mkdir(parents=True, exist_ok=True)
        art_f = mod.save_r10_prediction_npz(
            pf_s, stage_d, suite=mod.SUITE_NAME, variant="round10_unified",
            law_id=law_id, draw_idx=draw_idx, control_kind=ctrl, study_id=sid,
            seed=0, study_input_digest=sdig, require_v3_strict=True,
        )
        art_p = None
        if with_prefix and pp_s is not None:
            art_p = mod.save_r10_prediction_npz(
                pp_s, stage_d, suite=mod.SUITE_NAME, variant="round10_unified",
                law_id=law_id, draw_idx=draw_idx, control_kind="capture_shift_prefix", study_id=sid,
                seed=0, study_input_digest=pref_dig, require_v3_strict=True,
            )
        return stage_d, art_f, art_p

    def _build_matching_docs(
        stage_d: Path, *, claim_id: str, claim_nonce: str, with_prefix: bool,
        art_f: dict[str, Any], art_p: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        pf_s, pp_s = _make_pred_and_pref(with_prefix)
        rec = _make_record("round10_unified", pf_s, claim_id=claim_id, claim_nonce=claim_nonce, with_prefix=with_prefix)
        rec["prediction_artifact"] = dict(art_f)
        if with_prefix and pp_s is not None and art_p is not None:
            bi_r = dev_adj._evaluate_capture_shift_batch_independence(
                pf_s, pp_s, k_prefix=k_pref, full_study_input_digest=sdig, prefix_study_input_digest=pref_dig
            )
            bi_r["prefix_artifact"] = dict(art_p)
            rec["capture_shift_batch_indep"] = bi_r
        comm = mod.make_emission_commitment(
            art_f, suite=mod.SUITE_NAME, provenance=prov, claim_id=claim_id, claim_nonce=claim_nonce, runtime_sec=1.0
        )
        j_bytes = (json.dumps(rec, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        c_bytes = (json.dumps(comm, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        bnd = mod._expected_publication_bundle_fields(
            variant="round10_unified", law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
            claim_id=claim_id, claim_nonce=claim_nonce, provenance=prov, study_id=sid,
            study_input_digest=sdig, npz_file=art_f["npz_file"], npz_file_sha256=art_f["npz_file_sha256"],
            prefix_npz_file=(art_p["npz_file"] if art_p is not None else None),
            prefix_npz_file_sha256=(art_p["npz_file_sha256"] if art_p is not None else None),
            job_file_sha256=mod._sha256_bytes(j_bytes), commit_file_sha256=mod._sha256_bytes(c_bytes),
            prediction_digest=art_f["prediction_digest"], extra_sha256=art_f["extra_sha256"],
            bundle_sha256=art_f["bundle_sha256"], runtime_sec=1.0,
        )
        bnd["staged_utc"] = mod._utc_now_iso()
        return rec, comm, bnd

    def _finish_and_verify(run_d: Path, reg_d: Path, handle: Any, *, with_prefix: bool) -> None:
        commitments: dict[str, dict[str, Any]] = {}
        pf_full, pp_full = _make_pred_and_pref(with_prefix)
        for rem_var in ("round10_unified", "v35_base", "round9_unified"):
            is_strict = rem_var in mod.STRICT_V3_VARIANTS
            pred_v = pf_full if rem_var == "round10_unified" else _make_variant_pred(rem_var)
            rec_v = _make_record(rem_var, pred_v, claim_id=handle.claim_id, claim_nonce=handle.run_nonce, with_prefix=with_prefix)
            jp_v = run_d / "jobs" / rem_var / f"{job_key}.json"
            cp_v = run_d / "commitments" / f"{rem_var}__{job_key}.json"
            use_pref = bool(with_prefix and rem_var == "round10_unified")
            _, comm_v, _ = mod.publish_sealed_job_artifacts(
                pred=pred_v, record=rec_v, provenance=prov,
                claim_id=handle.claim_id, claim_nonce=handle.run_nonce,
                suite=mod.SUITE_NAME, variant=rem_var, law_id=law_id, draw_idx=draw_idx,
                control_kind=ctrl, study_id=sid, seed=0, study_input_digest=sdig,
                require_v3_strict=is_strict, runtime_sec=1.0,
                predictions_dir=run_d / "predictions", job_path=jp_v, commit_path=cp_v,
                pred_pref=(pp_full if use_pref else None),
                prefix_study_id=(sid if use_pref else None),
                prefix_study_input_digest=(pref_dig if use_pref else None),
                prefix_k=(k_pref if use_pref else None),
            )
            mod._record_completed_job_in_ledger(
                handle, job_path=jp_v, commit_path=cp_v, predictions_dir=run_d / "predictions", comm=comm_v
            )
            commitments[rem_var] = comm_v
        mod._finalize_archive_cleanliness_before_scoring(run_d)
        comm_list = sorted(commitments.values(), key=lambda x: (x["variant"], x["law_id"], x["draw_idx"], x["control_kind"]))
        comm_path = run_d / "emission_commitments.jsonl"
        comm_path.write_text(
            "\n".join(json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False) for c in comm_list) + "\n",
            encoding="utf-8",
        )
        comm_sha = mod._sha256_file(comm_path)
        now_iso = mod._utc_now_iso()
        meta_p = run_d / "run_meta.json"
        mod._durable_atomic_write_json(meta_p, {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION, "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE", "seed": 0, "n_laws": 1, "n_draws": 1,
            "n_jobs_expected": 3, "n_jobs_committed": 3, "n_resumed": 0, "n_errors": 0, "workers": 1,
            "run_start_utc": now_iso, "run_end_utc": now_iso, "calendar_wall_time_sec": 0.1,
            "sum_job_wall_time_sec": round(sum(float(c["runtime_sec"]) for c in comm_list), 2),
            "emission_commitments_sha256": comm_sha, "code_provenance": prov,
        })
        meta_sha = mod._sha256_file(meta_p)
        mod._lock_one_shot_claim_for_scoring(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None,
        )
        sc_p = run_d / "scorecard_d8_strict.json"
        mod._durable_atomic_write_json(sc_p, {
            "suite": mod.SUITE_NAME, "generated_utc": now_iso,
            "gates": {f"gate{i}": {"passed": True, "checks": {}} for i in range(1, 6)},
        })
        sc_sha = mod._sha256_file(sc_p)
        claim_sha = mod._complete_one_shot_execution_claim(
            handle, emission_commitments_sha256=comm_sha, run_meta_sha256=meta_sha,
            text_controls_sha256=None, gate6_probes_sha256=None, scorecard_sha256=sc_sha,
        )
        handle.release()
        exp_keys = {(v, law_id, draw_idx, ctrl) for v in ("round10_unified", "v35_base", "round9_unified")}
        lw_obj = types.SimpleNamespace(
            law_id=law_id, has_unseen_capture_shift=bool(with_prefix),
            outcome_type="binary", draws=(0,), has_numeric_notes=False,
        )
        hooks = _make_mock_rescore_hooks({(law_id, draw_idx, ctrl): (lw_obj, study, None)})
        if with_prefix:
            orig_eval = hooks["evaluator_fn"]

            def _eval_cap(**kw: Any) -> dict[str, Any]:
                out_e = orig_eval(**kw)
                out_e["oracle"]["has_unseen_capture_shift"] = True
                return out_e

            hooks["evaluator_fn"] = _eval_cap
        vkw = dict(
            expected_git_head=_MOCK_HEAD, expected_manifest_sha256=_MOCK_MANIFEST,
            expected_generator_sha256=_MOCK_GENERATOR, expected_frozen_estimator_commit=_MOCK_FROZEN_COMMIT,
            expected_commitments_sha256=comm_sha, expected_claim_sha256=claim_sha,
            expected_job_keys=exp_keys, expected_total_jobs=3,
            require_text_controls=False, _claim_root_override=reg_d,
        )
        assert mod.verify_sealed_run(run_d, recompute_scorecard=False, **vkw)["structural_integrity_verified"] is True
        assert mod.verify_sealed_run(run_d, recompute_scorecard=True, **hooks, **vkw)["oracle_rescore_verified"] is True

    truth_m = types.SimpleNamespace(tier=mod.SUITE_NAME, ate_pop=0.10, outcome_scale=1.0, eif_se_n=0.05, horizon=None)
    all_six_routes = (
        "direct_publish",
        "worker_resume",
        "pre_pub_exception",
        "parent_adopt_with_identity",
        "parent_adopt_prod_resolver",
        "parent_adopt_digest_only",
    )

    for with_prefix in (False, True):
        mode = "pref" if with_prefix else "ord"
        pf_m, pp_m = _make_pred_and_pref(with_prefix)
        synth_lw = types.SimpleNamespace(
            law_id=law_id, family_id="mock_fam",
            stress_family=("F2" if with_prefix else "F1"),
            evaluation_group=("missingness_shift" if with_prefix else "calibration_hte"),
            outcome_type="binary", modality="tabular_only",
            structurally_identified=True, ate_feasible=True, ate_infeasibility_kind=None,
            cate_feasible=True, cate_is_null_or_underpowered=False,
            has_unseen_capture_shift=bool(with_prefix), draws=(0,), has_numeric_notes=False,
            sample_draw=lambda _di, _st=study, _tr=truth_m: (_st, _tr),
        )
        monkeypatch.setattr(dgps_mod, "get_adversarial_healthcare_r10_sealed_eval_laws", lambda _lw=synth_lw: [_lw])
        monkeypatch.setattr(mod, "apply_paired_numeric_control", lambda st, **kw: st)
        id_res_explicit = (
            (lambda lid, di, ck: (sid, sid, True, pref_dig))
            if with_prefix
            else (lambda lid, di, ck: (sid, None, False, None))
        )

        # Actual nested production-style study identity & digest resolvers
        sealed_by_id_m = {law_id: synth_lw}
        st_cache_m: dict[tuple[str, int, str], Any] = {}

        def _prod_resolve_obj(lid: str, di: int, ck: str) -> Any:
            k_o = (lid, int(di), ck)
            if k_o not in st_cache_m:
                st_b, _ = sealed_by_id_m[lid].sample_draw(int(di))
                st_cache_m[k_o] = mod.apply_paired_numeric_control(st_b, control_kind=ck)
            return st_cache_m[k_o]

        def _prod_resolve_dig(lid: str, di: int, ck: str) -> str:
            return _prod_resolve_obj(lid, di, ck).input_digest()

        def _prod_resolve_id(lid: str, di: int, ck: str) -> tuple[str, str | None, bool, str | None]:
            st_c = _prod_resolve_obj(lid, di, ck)
            lw_c = sealed_by_id_m[lid]
            has_p = bool(bool(getattr(lw_c, "has_unseen_capture_shift", False)) and ck == "factual" and st_c.n_q >= 2)
            if has_p:
                st_p = dev_adj._slice_study_query_prefix(st_c, max(1, int(st_c.n_q) // 2))
                return str(st_c.study_id), str(st_p.study_id), True, st_p.input_digest()
            return str(st_c.study_id), None, False, None

        # --- EXHAUSTIVE PROPER-PREFIX ACCEPTANCE: 100% of character prefixes on ALL 3 writer roles ---
        ex_run = tmp_path / f"m1m_exhaustive_{mode}"
        ex_reg = tmp_path / f"reg_m1m_exhaustive_{mode}"
        hex_h = mod._acquire_one_shot_execution_claim(
            ex_run, provenance=prov, resume_interrupted_run=False, _claim_root_override=ex_reg
        )
        try:
            ex_st, ex_af, ex_ap = _seed_stage_npzs(ex_run, with_prefix=with_prefix)
            ex_jdoc, ex_cdoc, ex_bdoc = _build_matching_docs(
                ex_st, claim_id=hex_h.claim_id, claim_nonce=hex_h.run_nonce,
                with_prefix=with_prefix, art_f=ex_af, art_p=ex_ap,
            )
            full_nm = str(ex_af["npz_file"])
            pref_nm = str(ex_ap["npz_file"]) if ex_ap is not None else None
            for role_e, doc_e, excl_e in (
                ("job", ex_jdoc, frozenset()),
                ("commitment", ex_cdoc, frozenset({"emitted_utc"})),
                ("publication_bundle", ex_bdoc, frozenset({"staged_utc"})),
            ):
                ser_e = json.dumps(doc_e, indent=2, sort_keys=True, allow_nan=False)
                for cut_i in range(1, len(ser_e)):
                    ok_e, pobj_e = mod._validate_truncated_json_object_prefix(ser_e[:cut_i])
                    assert ok_e is True and pobj_e is not None, f"{mode}/{role_e} cut={cut_i} rejected"
                    mod._check_partial_json_contradictions(
                        pobj_e, json_role=role_e, variant="round10_unified",
                        law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                        study_id=sid, expected_study_digest=sdig, allow_prefix=with_prefix,
                        prefix_study_id=(sid if with_prefix else None),
                        expected_prefix_study_digest=(pref_dig if with_prefix else None),
                        full_exact_name=full_nm, pref_exact_name=pref_nm,
                        expected_claim_id=hex_h.claim_id, valid_run_nonces={hex_h.run_nonce},
                        expected_provenance=prov, entry_name=f".{role_e}.json.tmp.1.1", stage_dir=ex_st,
                    )
                    assert mod._partial_json_matches_complete(pobj_e, doc_e, exclude_top_keys=excl_e) is True
        finally:
            hex_h.release()

        def _assert_all_6_routes_refuse_twice(
            *, tag: str, setup_stage_fn: Any, routes: tuple[str, ...] = all_six_routes
        ) -> None:
            for route in routes:
                run_r = tmp_path / f"m1m_{mode}_{tag}_{route}"
                reg_r = tmp_path / f"reg_m1m_{mode}_{tag}_{route}"
                hr = mod._acquire_one_shot_execution_claim(
                    run_r, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_r
                )
                jp_r = run_r / "jobs" / "round10_unified" / f"{job_key}.json"
                cp_r = run_r / "commitments" / f"round10_unified__{job_key}.json"
                try:
                    if route == "pre_pub_exception":
                        snap_box: list[tuple[Path, dict[str, tuple[int, int, bytes]]]] = []

                        def _boom_m(_v: str) -> Any:
                            st_loc = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                            snap_box.append((st_loc, _snap(st_loc)))
                            raise RuntimeError("m1m_pre_pub_boom")

                        with monkeypatch.context() as mp:
                            mp.setattr(mod, "_build_r10_estimator", _boom_m)
                            res_e = mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_r), "commit_path": str(cp_r),
                                "predictions_dir": str(run_r / "predictions"), "allow_resume": False,
                                "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                            })
                        assert len(snap_box) == 1
                        st_exc, snap_exc = snap_box[0]
                        assert res_e["status"] == "error" and res_e["error_phase"] == "pre_publication"
                        assert res_e["committed_publication_preserved"] is False
                        assert _snap(st_exc) == snap_exc, f"{tag}/{route}: evidence modified on exception attempt 1!"
                        # Second attempt against the EXACT retained staging dir (after clearing error record):
                        # both fresh-execution guard and resumed-worker cleanup refuse & preserve bytes/ino/mtime_ns!
                        if jp_r.exists():
                            jp_r.unlink()
                        with pytest.raises(RuntimeError, match="Refusing fresh execution"):
                            mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_r), "commit_path": str(cp_r),
                                "predictions_dir": str(run_r / "predictions"), "allow_resume": False,
                                "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                            })
                        assert _snap(st_exc) == snap_exc
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod._worker_run_sealed_estimator_job({
                                "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                "control_kind": ctrl, "seed": 0, "provenance": prov,
                                "job_path": str(jp_r), "commit_path": str(cp_r),
                                "predictions_dir": str(run_r / "predictions"), "allow_resume": True,
                                "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                            })
                        assert _snap(st_exc) == snap_exc
                        continue

                    stage_r = setup_stage_fn(run_r, hr.claim_id, hr.run_nonce)
                    snap_before = _snap(stage_r)
                    for _attempt in range(2):
                        if route == "direct_publish":
                            rec_r = _make_record("round10_unified", pf_m, claim_id=hr.claim_id, claim_nonce=hr.run_nonce, with_prefix=with_prefix)
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod.publish_sealed_job_artifacts(
                                    pred=pf_m, record=rec_r, provenance=prov,
                                    claim_id=hr.claim_id, claim_nonce=hr.run_nonce,
                                    suite=mod.SUITE_NAME, variant="round10_unified",
                                    law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                                    study_id=sid, seed=0, study_input_digest=sdig,
                                    require_v3_strict=True, runtime_sec=1.0,
                                    predictions_dir=run_r / "predictions", job_path=jp_r, commit_path=cp_r,
                                    pred_pref=pp_m,
                                    prefix_study_id=(sid if with_prefix else None),
                                    prefix_study_input_digest=(pref_dig if with_prefix else None),
                                    prefix_k=(k_pref if with_prefix else None),
                                )
                        elif route == "worker_resume":
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._worker_run_sealed_estimator_job({
                                    "variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                    "control_kind": ctrl, "seed": 0, "provenance": prov,
                                    "job_path": str(jp_r), "commit_path": str(cp_r),
                                    "predictions_dir": str(run_r / "predictions"), "allow_resume": True,
                                    "claim_id": hr.claim_id, "claim_nonce": hr.run_nonce,
                                    "valid_run_nonces": [hr.run_nonce], "expected_ledger_entry": None,
                                })
                        elif route == "parent_adopt_with_identity":
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._adopt_unrecorded_prior_checkpoints(
                                    [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                      "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                    claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                    provenance=prov,
                                    study_digest_resolver=lambda lid, di, ck: sdig,
                                    study_identity_resolver=id_res_explicit,
                                )
                        elif route == "parent_adopt_prod_resolver":
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._adopt_unrecorded_prior_checkpoints(
                                    [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                      "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                    claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                    provenance=prov,
                                    study_digest_resolver=_prod_resolve_dig,
                                    study_identity_resolver=_prod_resolve_id,
                                )
                        else:  # parent_adopt_digest_only
                            with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                                mod._adopt_unrecorded_prior_checkpoints(
                                    [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                                      "control_kind": ctrl, "job_path": str(jp_r), "commit_path": str(cp_r)}],
                                    claim_handle=hr, ext_ledger={}, predictions_dir=run_r / "predictions",
                                    provenance=prov,
                                    study_digest_resolver=lambda lid, di, ck: sdig,
                                )
                        assert _snap(stage_r) == snap_before, f"{tag}/{route}: evidence modified on attempt {_attempt}!"
                finally:
                    hr.release()

        # =====================================================================
        # ITEM (a): Inconsistent & forged mirror receipt history (6/6 + 6/6)
        # =====================================================================
        for receipt_mode in ("known_only_tamper", "forged_self_consistent_mirror"):
            for role_a, tmp_a in (
                ("job", ".job.json.tmp.101.1"),
                ("commitment", ".commitment.json.tmp.101.2"),
                ("publication_bundle", ".publication_bundle.json.tmp.101.3"),
            ):
                run_a = tmp_path / f"m1m_rcpt_{mode}_{receipt_mode}_{role_a}"
                reg_a = tmp_path / f"reg_m1m_rcpt_{mode}_{receipt_mode}_{role_a}"
                ha1 = mod._acquire_one_shot_execution_claim(
                    run_a, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_a
                )
                mod._mark_one_shot_claim_interrupted(ha1, reason="m1m_receipt_turnover")
                ha1.release()
                ha2 = mod._acquire_one_shot_execution_claim(
                    run_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_a
                )
                try:
                    rogue_nonce = "a" * 32 if ha2.run_nonce != "a" * 32 and ha1.run_nonce != "a" * 32 else "b" * 32
                    st_a, af_a, ap_a = _seed_stage_npzs(run_a, with_prefix=with_prefix)
                    jd_a, cd_a, bd_a = _build_matching_docs(
                        st_a, claim_id=ha2.claim_id, claim_nonce=rogue_nonce,
                        with_prefix=with_prefix, art_f=af_a, art_p=ap_a,
                    )
                    doc_role = {"job": jd_a, "commitment": cd_a, "publication_bundle": bd_a}[role_a]
                    (st_a / tmp_a).write_text(
                        json.dumps(doc_role, indent=2, sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                    # Tamper ONLY the output-dir mirror receipt while external claim & ledger_head stay intact!
                    rcpt_p = run_a / mod.ONE_SHOT_CLAIM_FILENAME
                    rdoc_t = json.loads(rcpt_p.read_text(encoding="utf-8"))
                    if receipt_mode == "known_only_tamper":
                        rdoc_t["known_run_nonces"] = [ha1.run_nonce, rogue_nonce, ha2.run_nonce]
                        with pytest.raises(ValueError):
                            mod._validate_known_run_nonces_for_claim(rdoc_t)
                    else:
                        rdoc_t["known_run_nonces"] = [ha1.run_nonce, rogue_nonce, ha2.run_nonce]
                        rdoc_t["recovery_history"] = list(rdoc_t["recovery_history"]) + [{
                            "prior_run_nonce": rogue_nonce,
                            "prior_pid": 99999,
                            "evidence": "explicit_interrupted",
                            "recovered_utc": mod._utc_now_iso(),
                        }]
                        rdoc_t["recovery_count"] = len(rdoc_t["recovery_history"])
                        assert mod._validate_known_run_nonces_for_claim(rdoc_t) == [
                            ha1.run_nonce, rogue_nonce, ha2.run_nonce
                        ]
                    rcpt_p.write_text(json.dumps(rdoc_t, indent=2, sort_keys=True) + "\n", encoding="utf-8")

                    snap_a = _snap(st_a)
                    rec_pub = _make_record("round10_unified", pf_m, claim_id=ha2.claim_id, claim_nonce=ha2.run_nonce, with_prefix=with_prefix)
                    for _attempt in range(2):
                        with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                            mod.publish_sealed_job_artifacts(
                                pred=pf_m, record=rec_pub, provenance=prov,
                                claim_id=ha2.claim_id, claim_nonce=ha2.run_nonce,
                                suite=mod.SUITE_NAME, variant="round10_unified",
                                law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                                study_id=sid, seed=0, study_input_digest=sdig,
                                require_v3_strict=True, runtime_sec=1.0,
                                predictions_dir=run_a / "predictions",
                                job_path=run_a / "jobs" / "round10_unified" / f"{job_key}.json",
                                commit_path=run_a / "commitments" / f"round10_unified__{job_key}.json",
                                pred_pref=pp_m,
                                prefix_study_id=(sid if with_prefix else None),
                                prefix_study_input_digest=(pref_dig if with_prefix else None),
                                prefix_k=(k_pref if with_prefix else None),
                            )
                        assert _snap(st_a) == snap_a
                finally:
                    ha2.release()

        # A3: Corrupt / provenance-mismatched receipt refuses fail-closed even for a valid active-nonce temp!
        run_a3 = tmp_path / f"m1m_rcpt_corrupt_{mode}"
        reg_a3 = tmp_path / f"reg_m1m_rcpt_corrupt_{mode}"
        ha3 = mod._acquire_one_shot_execution_claim(
            run_a3, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_a3
        )
        try:
            st_a3, _, _ = _seed_stage_npzs(run_a3, with_prefix=with_prefix)
            (st_a3 / ".job.json.tmp.105.1").write_bytes(b"")
            rcpt_a3 = run_a3 / mod.ONE_SHOT_CLAIM_FILENAME
            rdoc_a3 = json.loads(rcpt_a3.read_text(encoding="utf-8"))
            rdoc_a3["manifest_sha256"] = "0" * 64
            rcpt_a3.write_text(json.dumps(rdoc_a3, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            snap_a3 = _snap(st_a3)
            rec_a3 = _make_record("round10_unified", pf_m, claim_id=ha3.claim_id, claim_nonce=ha3.run_nonce, with_prefix=with_prefix)
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                    mod.publish_sealed_job_artifacts(
                        pred=pf_m, record=rec_a3, provenance=prov,
                        claim_id=ha3.claim_id, claim_nonce=ha3.run_nonce,
                        suite=mod.SUITE_NAME, variant="round10_unified",
                        law_id=law_id, draw_idx=draw_idx, control_kind=ctrl,
                        study_id=sid, seed=0, study_input_digest=sdig,
                        require_v3_strict=True, runtime_sec=1.0,
                        predictions_dir=run_a3 / "predictions",
                        job_path=run_a3 / "jobs" / "round10_unified" / f"{job_key}.json",
                        commit_path=run_a3 / "commitments" / f"round10_unified__{job_key}.json",
                        pred_pref=pp_m,
                        prefix_study_id=(sid if with_prefix else None),
                        prefix_study_input_digest=(pref_dig if with_prefix else None),
                        prefix_k=(k_pref if with_prefix else None),
                    )
                assert _snap(st_a3) == snap_a3
        finally:
            ha3.release()

        # =====================================================================
        # ITEM (b): Completed & still-open contradictions inside truncated JSON
        # =====================================================================
        trunc_cases: list[tuple[str, Any, bool]] = [
            # (tag, mutator(jdoc) -> raw_bytes, include_finalized_job)
            (
                "trunc_ckpt_only",
                lambda d: (json.dumps({**d, "checkpoint_config_sha256": "0" * 64}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                False,
            ),
            (
                "trunc_ckpt_with_final",
                lambda d: (json.dumps({**d, "checkpoint_config_sha256": "0" * 64}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                True,
            ),
            (
                "trunc_val_digest_only",
                lambda d: (json.dumps({**d, "validation": {**d["validation"], "digest_sha256": "0" * 64}}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                False,
            ),
            (
                "trunc_val_digest_with_final",
                lambda d: (json.dumps({**d, "validation": {**d["validation"], "digest_sha256": "0" * 64}}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                True,
            ),
            (
                "trunc_claim_id_obj",
                lambda d: (json.dumps({**d, "claim_id": {}}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                False,
            ),
            (
                "trunc_claim_id_open_obj",
                lambda _d: b'{"claim_id": {"nested": 1',
                False,
            ),
            (
                "trunc_est_cfg_with_final",
                lambda d: (json.dumps({**d, "estimator_config_sha256": "f" * 64}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                True,
            ),
            # AUD10-M1M-P1-01: round10_unified job temp with wrong completed checkpoint_config_sha256
            # truncated between 'c' (checkpoint_config_sha256) and 'e' (estimator_config_sha256),
            # WITHOUT any final job.json present -> MUST refuse deletion via pinned FROZEN_R10_DEFAULT_CONFIG_SHA256!
            (
                "trunc_r10_ckpt_before_est_cfg",
                lambda d: (
                    '{\n  "checkpoint_config_sha256": "'
                    + ("a" * 64)
                    + '",\n  "claim_id": "'
                    + str(d["claim_id"])
                    + '"'
                ).encode("utf-8"),
                False,
            ),
            (
                "trunc_metrics_ate_only",
                lambda d: (json.dumps({**d, "metrics": {**d["metrics"], "ate_pred": 9.99}}, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                False,
            ),
            (
                "trunc_partial_array_cate",
                lambda _d: b'{"arrays": {"cate_pred": [9.99, 0.1',
                False,
            ),
        ]
        if with_prefix:
            trunc_cases.extend([
                (
                    "trunc_pref_digest_only",
                    lambda d: (json.dumps({
                        **d,
                        "capture_shift_batch_indep": {
                            **d["capture_shift_batch_indep"],
                            "prefix_artifact": {**d["capture_shift_batch_indep"]["prefix_artifact"], "prediction_digest": "0" * 64},
                        },
                    }, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                    False,
                ),
                (
                    "trunc_pref_kprefix_only",
                    lambda d: (json.dumps({
                        **d,
                        "capture_shift_batch_indep": {
                            **d["capture_shift_batch_indep"],
                            "k_prefix": 1,
                            "prefix_artifact": {**d["capture_shift_batch_indep"]["prefix_artifact"], "n_q": 1},
                        },
                    }, indent=2, sort_keys=True, allow_nan=False)[:-1]).encode("utf-8"),
                    False,
                ),
            ])

        for ttag, tfn, with_final_j in trunc_cases:
            def _setup_trunc_b(
                run_d: Path, cid: str, cnonce: str,
                _wp: bool = with_prefix, _tfn: Any = tfn, _wfj: bool = with_final_j,
            ) -> Path:
                st_b, af_b, ap_b = _seed_stage_npzs(run_d, with_prefix=_wp)
                jd_b, _, _ = _build_matching_docs(
                    st_b, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, art_f=af_b, art_p=ap_b
                )
                if _wfj:
                    (st_b / "job.json").write_text(
                        json.dumps(jd_b, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
                    )
                (st_b / ".job.json.tmp.202.1").write_bytes(_tfn(jd_b))
                return st_b

            _assert_all_6_routes_refuse_twice(tag=ttag, setup_stage_fn=_setup_trunc_b)

        # Truncated commitment with unknown extra key & invalid timestamp
        for ctag, craw in (
            ("trunc_commit_extra_key", b'{"rogue_extra": 1'),
            ("trunc_commit_bad_ts", b'{"emitted_utc": "2026-01-01 00:00:00+00:75", "seed": 0'),
        ):
            def _setup_trunc_c(
                run_d: Path, cid: str, cnonce: str, _wp: bool = with_prefix, _cr: bytes = craw
            ) -> Path:
                st_c, _, _ = _seed_stage_npzs(run_d, with_prefix=_wp)
                (st_c / ".commitment.json.tmp.203.1").write_bytes(_cr)
                return st_c

            _assert_all_6_routes_refuse_twice(
                tag=ctag, setup_stage_fn=_setup_trunc_c,
                routes=("direct_publish", "worker_resume", "parent_adopt_prod_resolver"),
            )

        # Genuine interrupted-writer confirmation for contradictory checkpoint_config_sha256 (unedited writer bytes!)
        run_iw = tmp_path / f"m1m_intwriter_ckpt_{mode}"
        reg_iw = tmp_path / f"reg_m1m_intwriter_ckpt_{mode}"
        hiw1 = mod._acquire_one_shot_execution_claim(
            run_iw, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_iw
        )
        rec_bad_ckpt = _make_record(
            "round10_unified", pf_m, claim_id=hiw1.claim_id, claim_nonce=hiw1.run_nonce,
            with_prefix=with_prefix, ckpt_override="0" * 64,
        )
        iw_script = textwrap.dedent(
            """\
            import json, os, sys
            from pathlib import Path
            import numpy as np
            from scripts.swarm import run_r10_sealed_eval as mod
            from oci.swarm_pipeline.schema import CausalPrediction

            cfg = json.loads(sys.argv[1])
            run_d = Path(cfg["run_d"])
            with_prefix = bool(cfg["with_prefix"])
            pf = CausalPrediction(
                mu0=np.asarray(cfg["pf_mu0"], dtype=np.float64),
                mu1=np.asarray(cfg["pf_mu1"], dtype=np.float64),
                cate=np.asarray(cfg["pf_cate"], dtype=np.float64),
                propensity_q=np.asarray(cfg["pf_prop"], dtype=np.float64),
                ate=float(cfg["pf_ate"]), ate_se=float(cfg["pf_ate_se"]),
                ate_ci_low=float(cfg["pf_ci_lo"]), ate_ci_high=float(cfg["pf_ci_hi"]),
                extra=cfg["pf_extra"],
            )
            pp = None
            if with_prefix:
                pp = CausalPrediction(
                    mu0=np.asarray(cfg["pp_mu0"], dtype=np.float64),
                    mu1=np.asarray(cfg["pp_mu1"], dtype=np.float64),
                    cate=np.asarray(cfg["pp_cate"], dtype=np.float64),
                    propensity_q=np.asarray(cfg["pp_prop"], dtype=np.float64),
                    ate=float(cfg["pp_ate"]), ate_se=float(cfg["pp_ate_se"]),
                    ate_ci_low=float(cfg["pp_ci_lo"]), ate_ci_high=float(cfg["pp_ci_hi"]),
                    extra=cfg["pp_extra"],
                )
            orig_write_fn = mod._durable_atomic_write_json

            def _interrupt_mid_job_write(path, payload, *, sanitize=True):
                p = Path(path)
                if p.name == "job.json":
                    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}.999"
                    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\\n").encode("utf-8")
                    # Interrupt before final closing brace + newline!
                    tmp.write_bytes(raw[:-2])
                    os._exit(137)
                return orig_write_fn(path, payload, sanitize=sanitize)

            mod._durable_atomic_write_json = _interrupt_mid_job_write
            mod.publish_sealed_job_artifacts(
                pred=pf, record=cfg["rec"], provenance=cfg["prov"],
                claim_id=cfg["claim_id"], claim_nonce=cfg["claim_nonce"],
                suite=mod.SUITE_NAME, variant="round10_unified",
                law_id=cfg["law_id"], draw_idx=int(cfg["draw_idx"]), control_kind=cfg["ctrl"],
                study_id=cfg["sid"], seed=0, study_input_digest=cfg["sdig"],
                require_v3_strict=True, runtime_sec=1.0,
                predictions_dir=run_d / "predictions",
                job_path=run_d / "jobs" / "round10_unified" / f"{cfg['job_key']}.json",
                commit_path=run_d / "commitments" / f"round10_unified__{cfg['job_key']}.json",
                pred_pref=pp,
                prefix_study_id=(cfg["sid"] if with_prefix else None),
                prefix_study_input_digest=(cfg["pref_dig"] if with_prefix else None),
                prefix_k=(int(cfg["k_pref"]) if with_prefix else None),
            )
            """
        )
        iw_cfg = json.dumps({
            "run_d": str(run_iw), "with_prefix": bool(with_prefix),
            "law_id": law_id, "draw_idx": draw_idx, "ctrl": ctrl, "job_key": job_key,
            "sid": sid, "sdig": sdig, "pref_dig": pref_dig, "k_pref": k_pref,
            "prov": dict(prov), "claim_id": hiw1.claim_id, "claim_nonce": hiw1.run_nonce,
            "pf_extra": pf_m.extra, "pp_extra": (pp_m.extra if pp_m is not None else None),
            "pf_mu0": pf_m.mu0.tolist(), "pf_mu1": pf_m.mu1.tolist(),
            "pf_cate": pf_m.cate.tolist(), "pf_prop": pf_m.propensity_q.tolist(),
            "pf_ate": float(pf_m.ate), "pf_ate_se": float(pf_m.ate_se),
            "pf_ci_lo": float(pf_m.ate_ci_low), "pf_ci_hi": float(pf_m.ate_ci_high),
            "pp_mu0": (pp_m.mu0.tolist() if pp_m is not None else None),
            "pp_mu1": (pp_m.mu1.tolist() if pp_m is not None else None),
            "pp_cate": (pp_m.cate.tolist() if pp_m is not None else None),
            "pp_prop": (pp_m.propensity_q.tolist() if pp_m is not None else None),
            "pp_ate": (float(pp_m.ate) if pp_m is not None else None),
            "pp_ate_se": (float(pp_m.ate_se) if pp_m is not None else None),
            "pp_ci_lo": (float(pp_m.ate_ci_low) if pp_m is not None else None),
            "pp_ci_hi": (float(pp_m.ate_ci_high) if pp_m is not None else None),
            "rec": rec_bad_ckpt,
        })
        iw_env = dict(os.environ)
        iw_env["PYTHONPATH"] = str(REPO_ROOT)
        iw_env["PYTHONDONTWRITEBYTECODE"] = "1"
        p_iw = subprocess.Popen(
            [sys.executable, "-c", iw_script, iw_cfg],
            cwd=str(REPO_ROOT), env=iw_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        _, iw_err = p_iw.communicate(timeout=30)
        assert p_iw.returncode == 137, f"expected 137, got {p_iw.returncode}; stderr={iw_err[-400:]}"
        mod._mark_one_shot_claim_interrupted(hiw1, reason="m1m_iw_ckpt")
        hiw1.release()
        hiw2 = mod._acquire_one_shot_execution_claim(
            run_iw, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_iw
        )
        try:
            st_iw = run_iw / mod.JOB_PUBLICATION_STAGING_DIRNAME / f"round10_unified__{job_key}"
            snap_iw = _snap(st_iw)
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="Refusing uncommitted staging cleanup"):
                    mod._adopt_unrecorded_prior_checkpoints(
                        [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                          "control_kind": ctrl,
                          "job_path": str(run_iw / "jobs" / "round10_unified" / f"{job_key}.json"),
                          "commit_path": str(run_iw / "commitments" / f"round10_unified__{job_key}.json")}],
                        claim_handle=hiw2, ext_ledger={}, predictions_dir=run_iw / "predictions",
                        provenance=prov,
                        study_digest_resolver=_prod_resolve_dig,
                        study_identity_resolver=_prod_resolve_id,
                    )
                assert _snap(st_iw) == snap_iw
        finally:
            hiw2.release()

        # =====================================================================
        # ITEM (c): Invalid terminal UTF-8 & non-RFC-8259 trailing whitespace
        # =====================================================================
        for u_tag, bad_tail_b in (
            ("utf8_ff", b'{"diagnostics": {"note": "x\xff'),
            ("utf8_cont80", b'{"diagnostics": {"note": "x\x80'),
            ("utf8_overlong_c0", b'{"diagnostics": {"note": "x\xc0'),
            ("utf8_surrogate_ed_a0", b'{"diagnostics": {"note": "x\xed\xa0'),
            ("utf8_overlong_f0_80", b'{"diagnostics": {"note": "x\xf0\x80'),
            ("utf8_after_backslash", b'{"diagnostics": {"note": "x\\\xc3'),
        ):
            def _setup_bad_utf8(
                run_d: Path, cid: str, cnonce: str, _wp: bool = with_prefix, _bt: bytes = bad_tail_b
            ) -> Path:
                st_u, _, _ = _seed_stage_npzs(run_d, with_prefix=_wp)
                (st_u / ".job.json.tmp.301.1").write_bytes(_bt)
                return st_u

            _assert_all_6_routes_refuse_twice(tag=u_tag, setup_stage_fn=_setup_bad_utf8)

        for ws_tag, ws_suf in (
            ("ws_vtab_0b", "\x0b"),
            ("ws_ff_0c", "\x0c"),
            ("ws_nel_85", "\x85"),
            ("ws_nbsp_a0", "\xa0"),
            ("ws_unicode_2000", "\u2000"),
        ):
            def _setup_non_rfc_ws(
                run_d: Path, cid: str, cnonce: str, _wp: bool = with_prefix, _ws: str = ws_suf
            ) -> Path:
                st_w, af_w, ap_w = _seed_stage_npzs(run_d, with_prefix=_wp)
                jd_w, _, _ = _build_matching_docs(
                    st_w, claim_id=cid, claim_nonce=cnonce, with_prefix=_wp, art_f=af_w, art_p=ap_w
                )
                raw_w = json.dumps(jd_w, indent=2, sort_keys=True, allow_nan=False) + _ws
                (st_w / ".job.json.tmp.302.1").write_text(raw_w, encoding="utf-8")
                return st_w

            _assert_all_6_routes_refuse_twice(tag=ws_tag, setup_stage_fn=_setup_non_rfc_ws)

        # --- POSITIVE CONTROLS: Valid truncated UTF-8 multibyte tail + valid RFC-8259 trailing ws + clean turnover ---
        for pos_tag, pos_bytes_fn in (
            ("valid_utf8_1b", lambda _d: b'{"diagnostics": {"note": "ok\xc3'),
            ("valid_utf8_2b", lambda _d: b'{"diagnostics": {"note": "ok\xe2\x80'),
            ("valid_utf8_3b", lambda _d: b'{"diagnostics": {"note": "ok\xf0\x9f\x98'),
            ("valid_rfc_ws", lambda d: (json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + " \t\r\n").encode("utf-8")),
        ):
            run_p = tmp_path / f"m1m_pos_{mode}_{pos_tag}"
            reg_p = tmp_path / f"reg_m1m_pos_{mode}_{pos_tag}"
            hp1 = mod._acquire_one_shot_execution_claim(
                run_p, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_p
            )
            st_p, af_p, ap_p = _seed_stage_npzs(run_p, with_prefix=with_prefix)
            jd_p, _, _ = _build_matching_docs(
                st_p, claim_id=hp1.claim_id, claim_nonce=hp1.run_nonce,
                with_prefix=with_prefix, art_f=af_p, art_p=ap_p,
            )
            (st_p / ".job.json.tmp.401.1").write_bytes(pos_bytes_fn(jd_p))
            mod._mark_one_shot_claim_interrupted(hp1, reason=f"m1m_pos_{pos_tag}")
            hp1.release()
            hp2 = mod._acquire_one_shot_execution_claim(
                run_p, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_p
            )
            try:
                # Authenticated parent adoption cleans genuine partial UTF-8 / RFC-ws temp, then 3-variant archive verifies!
                rem_t, _, n_ad, _ = mod._adopt_unrecorded_prior_checkpoints(
                    [{"variant": "round10_unified", "law_id": law_id, "draw_idx": draw_idx,
                      "control_kind": ctrl,
                      "job_path": str(run_p / "jobs" / "round10_unified" / f"{job_key}.json"),
                      "commit_path": str(run_p / "commitments" / f"round10_unified__{job_key}.json")}],
                    claim_handle=hp2, ext_ledger={}, predictions_dir=run_p / "predictions",
                    provenance=prov,
                    study_digest_resolver=_prod_resolve_dig,
                    study_identity_resolver=_prod_resolve_id,
                )
                assert n_ad == 0 and len(rem_t) == 1 and not st_p.exists()
                _finish_and_verify(run_p, reg_p, hp2, with_prefix=with_prefix)
            finally:
                hp2.release()

