"""Mocked unit & tamper-resistance tests for scripts/swarm/run_r9_sealed_eval.py.

STRICT GOVERNANCE:
  - Uses ONLY tiny synthetic studies and mocked predictions.
  - NEVER calls `get_adversarial_healthcare_r9_sealed_eval_laws()` or samples
    any `adv_r9_sealed` study/draw (metadata-only manifest SHA-256 hash check only)!
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy, PatientHistory, PatientNote
from scripts.swarm import run_r9_sealed_eval as mod


# ---------------------------------------------------------------------------
# Synthetic Fixtures (100% Mocked — ZERO adv_r9_sealed Contact)
# ---------------------------------------------------------------------------

_MOCK_HEAD = "1" * 40
_MOCK_MANIFEST = mod.EXPECTED_MANIFEST_SHA256
_MOCK_GENERATOR = mod.EXPECTED_GENERATOR_SHA256
_MOCK_ENC_W = mod.EXPECTED_ENCODER_WEIGHTS_SHA256
_MOCK_ENC_T = mod.EXPECTED_ENCODER_TOKENIZER_SHA256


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
        "frozen_estimator_commit": mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
        "estimator_tree_matches_frozen": True,
        "clinical_encoder_provenance": {
            "model_path": "/mock/tinyoncbert_6l_384d",
            "weights_sha256": _MOCK_ENC_W,
            "tokenizer_sha256": _MOCK_ENC_T,
        },
        "adv_r9_sealed_manifest_sha256": _MOCK_MANIFEST,
        "adv_r9_sealed_generator_sha256": _MOCK_GENERATOR,
    }


def _mock_r9_extra(
    *, state: str, n_ctx: int | None = None, n_q: int = 4, outcome_type: str = "binary"
) -> dict[str, Any]:
    """Build a schema-complete, JSON-clean R9 pred.extra passing strict r9_pred_digest_v3 & P1-02D bounds."""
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
    def _tr_metric_for(fk_i: int, n_arm_tot: int) -> dict[str, Any]:
        n_va_a = (n_arm_tot // 5) + (1 if fk_i < (n_arm_tot % 5) else 0)
        n_tr_a = max(0, n_arm_tot - n_va_a)
        n_sup_a = min(n_tr_a, max(10, (3 * n_tr_a) // 4)) if n_tr_a >= 10 else n_tr_a
        return {
            "n_sup_tr": n_sup_a,
            "ess_rb_tr": 0.85,
            "f_ext_tr": 0.0,
            "km_g_h_tr": None,
            "has_residual_wall_tr": False,
            "global_arm_failed_tr": False,
            "n_unsup_arm_tr": max(0, n_tr_a - n_sup_a),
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
                "fold_arm_tr_support_metrics": [[_tr_metric_for(fk, n0), _tr_metric_for(fk, n1)] for fk in range(5)],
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
    extra = _mock_r9_extra(state=state, n_q=n_q)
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


def _mock_text_control(study_id: str, law_id: str, draw_idx: int) -> dict[str, Any]:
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
            "families": {
                fk: {"prop_r2": 0.02, "within_ctx_prop_r2": 0.008}
                for fk in sorted(mod._CANONICAL_TS_FAMILIES)
            }
        },
    }


def _populate_mock_sealed_run(
    root: Path, *, claim_reg: Path | None = None
) -> tuple[set[tuple[str, str, int, str]], str, Path]:
    """Build a complete miniature mocked sealed run directory on disk."""
    prov = _mock_clean_provenance()
    pred_dir = root / "predictions"
    jobs_root = root / "jobs"
    reg_dir = claim_reg if claim_reg is not None else (root.parent / f"_claim_reg_{root.name}")
    # P0-02D: Acquire fresh one-shot claim on clean empty root BEFORE populating files!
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
        sid = f"r9_mock_{law_id}_{d}"
        sdig = hashlib.sha256(f"{sid}|{ctrl}".encode()).hexdigest()
        if has_notes:
            tc_entries.append(_mock_text_control(sid, law_id, d))
        for variant in ("round9_unified", "v35_base"):
            is_r9 = variant == "round9_unified"
            pred = _mock_pred(st) if is_r9 else CausalPrediction(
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
            art = mod.save_r9_prediction_npz(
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
                require_v2_strict=is_r9,
            )
            comm = mod.make_emission_commitment(
                art, suite=mod.SUITE_NAME, provenance=prov, runtime_sec=1.5
            )
            commitments.append(comm)
            expected_keys.add((variant, law_id, d, ctrl))
            ab = bool(pred.extra.get("abstained", False))
            rec = {
                "job_key": f"{law_id}__d{d}__{ctrl}",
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
                "outcome_type": "binary",
                "has_ctx_notes": has_notes,
                "runtime_sec": 1.5,
                "oracle": {"horizon": None},
                "validation": {
                    "validate_ok": True,
                    "full_arg_validated": is_r9,
                    "strict_digest_ok": True if is_r9 else None,
                    "digest_sha256": art["prediction_digest"],
                    "state": st if is_r9 else "S2",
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
            mod._atomic_write_json(
                jobs_root / variant / f"{law_id}__d{d}__{ctrl}.json", rec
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
            "schema_version": "r9_frozen_text_controls_v1",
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
    mod._complete_one_shot_execution_claim(handle, emission_commitments_sha256=comm_sha)
    return expected_keys, comm_sha, reg_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fail_closed_without_confirm_flag(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r9_sealed_evaluation(
            tmp_path / "out", confirm_sealed_unseal=False, expected_git_head=_MOCK_HEAD
        )
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r9_sealed_evaluation(
            tmp_path / "out",
            confirm_sealed_unseal="True",  # type: ignore[arg-type]
            expected_git_head=_MOCK_HEAD,
        )
    with pytest.raises(SystemExit):
        mod.main(["--output-dir", str(tmp_path / "out")])


def test_clean_provenance_fail_closed_checks() -> None:
    good = _mock_clean_provenance()
    ok, msg = mod.verify_clean_frozen_provenance(
        good, expected_git_head=_MOCK_HEAD, require_estimator_tree_match=True
    )
    assert ok is True and msg == "ok"

    # Dirty worktree rejected
    dirty = dict(good, git_dirty=True)
    assert mod.verify_clean_frozen_provenance(dirty)[0] is False

    # Non-zero modified count rejected
    mod1 = dict(good, git_modified_count=1)
    assert mod.verify_clean_frozen_provenance(mod1)[0] is False

    # Tampered worktree_content_sha256 rejected
    bad_wt = dict(good, worktree_content_sha256="0" * 64)
    assert mod.verify_clean_frozen_provenance(bad_wt)[0] is False

    # Wrong git_head rejected
    assert mod.verify_clean_frozen_provenance(good, expected_git_head="2" * 40)[0] is False

    # Wrong encoder weights hash rejected
    bad_enc = dict(
        good,
        clinical_encoder_provenance={
            "model_path": "/mock",
            "weights_sha256": "a" * 64,
            "tokenizer_sha256": _MOCK_ENC_T,
        },
    )
    assert mod.verify_clean_frozen_provenance(bad_enc)[0] is False

    # Wrong manifest hash rejected
    bad_man = dict(good, adv_r9_sealed_manifest_sha256="b" * 64)
    assert mod.verify_clean_frozen_provenance(bad_man)[0] is False

    # Mismatched oci/benchmarks tree rejected when required
    bad_tree = dict(good, estimator_tree_matches_frozen=False)
    assert (
        mod.verify_clean_frozen_provenance(bad_tree, require_estimator_tree_match=True)[0]
        is False
    )


def test_npz_roundtrip_strict_v2_and_v1(tmp_path: Path) -> None:
    for st in ("S1", "S2", "S3"):
        pred = _mock_pred(st)
        sid = f"r9_synth_{st}"
        live_dig = pred.digest(sid, "round9_unified", version="v3", strict=True)
        assert live_dig == pred.digest(sid, "round9_unified", strict=True)
        art = mod.save_r9_prediction_npz(
            pred,
            tmp_path / "preds",
            suite=mod.SUITE_NAME,
            variant="round9_unified",
            law_id="mock_law",
            draw_idx=0,
            control_kind="factual",
            study_id=sid,
            seed=0,
            study_input_digest="c" * 64,
            require_v2_strict=True,
        )
        assert art["prediction_digest"] == live_dig
        assert art["digest_version"] == "v3"
        rt_pred, rt_meta, _ = mod.load_r9_prediction_npz(tmp_path / "preds" / art["npz_file"])
        assert rt_pred.digest(sid, "round9_unified", version="v3", strict=True) == live_dig
        assert rt_pred.digest(sid, "round9_unified", version="v2", strict=True) == pred.digest(
            sid, "round9_unified", version="v2", strict=True
        )
        assert rt_meta["abstained"] is (st == "S1")


def test_split_agnostic_paired_numeric_ablations() -> None:
    templates = {
        "ctx": {
            "role_a": ["Alpha reading {val}."],
            "role_b": ["Beta score {val}."],
            "role_c": ["Gamma level {val}."],
        },
        "q": {
            "role_a": ["Q-alpha {val}."],
            "role_b": ["Q-beta {val}."],
            "role_c": ["Q-gamma {val}."],
        },
    }
    hs = tuple(
        PatientHistory(
            notes=(
                PatientNote(
                    -30.0,
                    "prog",
                    f"Alpha reading {10 + i}.5 mg. Beta score {20 + i}.2 cm. Gamma level {30 + i}.1 mL. Ward room 404.",
                ),
                PatientNote(
                    -5.0,
                    "prog",
                    f"Alpha reading {15 + i}.0 mg. Beta score {25 + i}.4 cm. Gamma level {35 + i}.8 mL. Ward room 404.",
                ),
            ),
            labs={},
            vitals={},
            pros={},
        )
        for i in range(6)
    )
    # 1. Digit-blind: masks ONLY patient literals preserving width, keeps distractors & units
    db = mod.build_paired_numeric_ablation_histories(
        hs, templates_by_split=templates, draw_idx=2, is_q=False, control_kind="numeric_digit_blind"
    )
    assert "Alpha reading 00.0 mg." in db[0].notes[0].text
    assert "Beta score 00.0 cm." in db[0].notes[0].text
    assert "Gamma level 00.0 mL." in db[0].notes[0].text
    assert "Ward room 404." in db[0].notes[0].text

    # 2. Value-rand: deterministic permutation within (visit, role, unit), preserves multiset & distractors
    vr1 = mod.build_paired_numeric_ablation_histories(
        hs, templates_by_split=templates, draw_idx=2, is_q=False, control_kind="numeric_value_rand"
    )
    vr2 = mod.build_paired_numeric_ablation_histories(
        hs, templates_by_split=templates, draw_idx=2, is_q=False, control_kind="numeric_value_rand"
    )
    assert [n.text for h in vr1 for n in h.notes] == [n.text for h in vr2 for n in h.notes]
    orig_early = sorted(h.notes[0].text.split("Alpha reading ")[1].split(" mg")[0] for h in hs)
    rand_early = sorted(h.notes[0].text.split("Alpha reading ")[1].split(" mg")[0] for h in vr1)
    assert orig_early == rand_early
    assert all("Ward room 404." in h.notes[0].text for h in vr1)


def test_verify_sealed_run_pass_and_tamper_rejection(tmp_path: Path) -> None:
    run_dir = tmp_path / "sealed_run"
    exp_keys, comm_sha, reg_dir = _populate_mock_sealed_run(run_dir)

    # P0-04C Experiment A: Structural-only verification MUST NOT claim authoritative_sealed_verified=True!
    rep = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        _claim_root_override=reg_dir,
        write_report=True,
    )
    assert rep["structural_integrity_verified"] is True
    assert rep["authoritative_sealed_verified"] is False
    assert "oracle_rescore_not_performed" in rep["authoritative_missing_requirements"]
    assert rep["npz_artifacts_verified"] == len(exp_keys)
    assert rep["r9_strict_v2_verified"] == 3
    assert rep["text_controls_verified"] is True
    assert rep["one_shot_claim_verified"] is True
    assert (run_dir / "verification_report.json").is_file()

    # Tamper 1: wrong pinned commitments SHA
    with pytest.raises(ValueError, match="Pinned emission_commitments_sha256 mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256="f" * 64,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )

    # Tamper 2: mutate ate_pred in one job JSON
    j_path = run_dir / "jobs" / "round9_unified" / "mock_law_s3__d0__factual.json"
    j_orig = j_path.read_text(encoding="utf-8")
    j_obj = json.loads(j_orig)
    j_obj["metrics"]["ate_pred"] = 0.9999
    j_path.write_text(json.dumps(j_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Scalar tamper/mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    j_path.write_text(j_orig, encoding="utf-8")

    # Tamper 2b (P0-04C): mutate prediction array mu0_pred in job JSON -> caught even in structural mode!
    j_arr = json.loads(j_orig)
    j_arr["arrays"]["mu0_pred"][0] = 0.99
    j_path.write_text(json.dumps(j_arr), encoding="utf-8")
    with pytest.raises(ValueError, match="Prediction array tamper/mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    j_path.write_text(j_orig, encoding="utf-8")

    # Tamper 2c (P0-01D): mutate runtime_sec in job JSON -> caught against emission commitment!
    j_rt = json.loads(j_orig)
    j_rt["runtime_sec"] = 999.0
    j_path.write_text(json.dumps(j_rt), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime_sec mismatch vs emission commitment"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    j_path.write_text(j_orig, encoding="utf-8")

    # Tamper 3: flip a byte in one .npz file
    npz_file = next((run_dir / "predictions").glob("round9_unified__mock_law_s3*.npz"))
    npz_orig = npz_file.read_bytes()
    npz_file.write_bytes(npz_orig + b"\x00")
    with pytest.raises(ValueError, match="NPZ byte SHA-256 tamper"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    npz_file.write_bytes(npz_orig)

    # Tamper 4: dirty git_dirty=True OR estimator_tree_matches_frozen=False in run_meta.json
    meta_path = run_dir / "run_meta.json"
    meta_orig = meta_path.read_text(encoding="utf-8")
    m_obj = json.loads(meta_orig)
    m_obj["code_provenance"]["git_dirty"] = True
    meta_path.write_text(json.dumps(m_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Provenance verification failed"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    m_tree = json.loads(meta_orig)
    m_tree["code_provenance"]["estimator_tree_matches_frozen"] = False
    meta_path.write_text(json.dumps(m_tree), encoding="utf-8")
    with pytest.raises(ValueError, match="estimator_tree_matches_frozen must be True"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    meta_path.write_text(meta_orig, encoding="utf-8")

    # Tamper 5: drop frozen_text_controls entry
    tc_path = run_dir / "frozen_text_controls.json"
    tc_orig = tc_path.read_text(encoding="utf-8")
    tc_obj = json.loads(tc_orig)
    tc_obj["entries"] = []
    tc_obj["n_note_bearing_studies"] = 0
    tc_obj["summary"] = mod.summarize_frozen_text_controls([])
    tc_path.write_text(json.dumps(tc_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing frozen_text_controls"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    tc_path.write_text(tc_orig, encoding="utf-8")


def test_source_has_no_top_level_sealed_import() -> None:
    """Importing run_r9_sealed_eval must NEVER import adv_r9_sealed generator at module top level."""
    src = (REPO_ROOT / "scripts" / "swarm" / "run_r9_sealed_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_name = getattr(node, "module", "") or ""
            assert "adversarial_healthcare_r9_dgps" not in mod_name
            for alias in node.names:
                assert "sealed_eval_laws" not in alias.name
                assert "R9_SEALED" not in alias.name


def test_hg9_m4_1_oracle_rescore_full_arg_and_non_ate_tamper(tmp_path: Path) -> None:
    """HG9-M4-1 + P0-01D: Independent oracle rescore checks study_input_digest, full-arg validate,
    non-ATE metrics, paired runtime tampering, text-control reconstruction & R^2 tamper, Gate 6
    tampering, claim lifecycle fields, run_meta fields, and zero-test-hook authoritative gate."""
    run_dir = tmp_path / "sealed_oracle"
    reg_dir = tmp_path / "_claim_reg_oracle"
    prov = _mock_clean_provenance()
    pred_dir = run_dir / "predictions"
    jobs_root = run_dir / "jobs"

    # Build a tiny real NOTE-BEARING synthetic FactualStudy (n_ctx=8, n_q=4, binary)
    a_ctx = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
    y_ctx = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    h_ctx = tuple(
        PatientHistory(
            notes=(PatientNote(day=-5.0, note_type="prog", text=f"Clinical note patient {i}."),),
            labs={},
            vitals={},
            pros={},
        )
        for i in range(8)
    )
    h_q = tuple(
        PatientHistory(
            notes=(PatientNote(day=-5.0, note_type="prog", text=f"Query note patient {i}."),),
            labs={},
            vitals={},
            pros={},
        )
        for i in range(4)
    )
    st_s3 = FactualStudy(
        study_id="r9_synth_oracle_s3",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=a_ctx,
        Y_ctx=y_ctx,
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
        manual_feature_names=(),
        histories_ctx=h_ctx,
        histories_q=h_q,
    )
    sdig = st_s3.input_digest()

    pred_r9 = _mock_pred("S3", n_q=4)
    pred_r9.extra["identification_bounds"]["manski_ate_bound"] = [-0.25, 0.75]
    pred_r9.extra["identification_bounds"]["manski_ate_ci_bound"] = [-0.45, 0.95]
    pred_r9.extra["identification_bounds"]["bound_width_manski"] = 1.0

    pred_base = CausalPrediction(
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
        is_r9 = variant == "round9_unified"
        dver = "v3" if is_r9 else "v1"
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
                "full_arg_validated": is_r9,
                "strict_digest_ok": True if is_r9 else None,
                "digest_sha256": pred.digest(study.study_id, variant, version=dver, strict=is_r9),
                "state": "S3" if is_r9 else "S2",
            },
            "decision": {"abstained": False, "cate_abstained": not is_r9},
            "metrics": {
                "ate_pred": float(pred.ate),
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
                "pehe_scaled": float(np.mean((pred.cate - 0.125) ** 2) ** 0.5),
                "binary_ece": 0.021 if is_r9 else 0.055,
            },
            "diagnostics": {"selected_alpha": 1.0 if is_r9 else 0.0},
            "arrays": {
                "mu0_pred": pred.mu0.tolist(),
                "mu1_pred": pred.mu1.tolist(),
                "cate_pred": pred.cate.tolist(),
            },
            "wall_eval": None,
            "manski_ci_eval": None,
        }

    def _mock_scorer(
        cand_recs: dict[str, Any], base_recs: dict[str, Any]
    ) -> dict[str, Any]:
        pehe_c = cand_recs["mock_s3__d0__factual"]["metrics"]["pehe_scaled"]
        ece_c = cand_recs["mock_s3__d0__factual"]["metrics"]["binary_ece"]
        return {
            "gates": {
                f"gate{i}": {
                    "passed": True,
                    "binary": {"ece": {"cand_full": ece_c}} if i == 3 else None,
                    "checks": {"mock_pehe_ok": pehe_c < 0.5, "base_present": bool(base_recs)},
                }
                for i in range(1, 6)
            }
        }

    def _mock_tc_fn(
        study: FactualStudy, truth: Any, *, law_id: str, draw_idx: int
    ) -> dict[str, Any]:
        return _mock_text_control(study.study_id, law_id, draw_idx)

    # P0-02D: Acquire claim on clean empty run_dir BEFORE writing artifacts!
    claim_h = mod._acquire_one_shot_execution_claim(
        run_dir, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    commitments: list[dict[str, Any]] = []
    exp_keys: set[tuple[str, str, int, str]] = set()
    cand_recs_disk: dict[str, Any] = {}
    base_recs_disk: dict[str, Any] = {}
    for variant, pred in (("round9_unified", pred_r9), ("v35_base", pred_base)):
        is_r9 = variant == "round9_unified"
        art = mod.save_r9_prediction_npz(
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
            require_v2_strict=is_r9,
        )
        comm = mod.make_emission_commitment(
            art, suite=mod.SUITE_NAME, provenance=prov, runtime_sec=1.0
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
        mod._atomic_write_json(jobs_root / variant / "mock_s3__d0__factual.json", rec)
        if is_r9:
            cand_recs_disk["mock_s3__d0__factual"] = rec
        else:
            base_recs_disk["mock_s3__d0__factual"] = rec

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
        run_dir / "scorecard_d8_strict.json", _mock_scorer(cand_recs_disk, base_recs_disk)
    )
    tc_valid = [_mock_tc_fn(st_s3, None, law_id="mock_s3", draw_idx=0)]
    mod._atomic_write_json(
        run_dir / "frozen_text_controls.json",
        {
            "schema_version": "r9_frozen_text_controls_v1",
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
            "n_jobs_expected": 2,
            "n_jobs_committed": 2,
            "n_errors": 0,
            "n_resumed": 0,
            "workers": 2,
            "run_start_utc": now_iso,
            "run_end_utc": now_iso,
            "calendar_wall_time_sec": 2.0,
            "sum_job_wall_time_sec": 2.0,
            "emission_commitments_sha256": comm_sha,
            "gate6_probes_sha256": None,
            "code_provenance": prov,
        },
    )
    mod._lock_one_shot_claim_for_scoring(claim_h, emission_commitments_sha256=comm_sha)
    claim_sha = mod._complete_one_shot_execution_claim(
        claim_h, emission_commitments_sha256=comm_sha
    )

    def _provider(lid: str, di: int, ck: str) -> tuple[Any, FactualStudy, Any]:
        return lid, st_s3, None

    def _run_verify(**kw: Any) -> dict[str, Any]:
        base_kw: dict[str, Any] = dict(
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=True,
            recompute_scorecard=True,
            oracle_provider=_provider,
            evaluator_fn=_mock_eval,
            scorer_fn=_mock_scorer,
            text_control_fn=_mock_tc_fn,
            _claim_root_override=reg_dir,
        )
        base_kw.update(kw)
        return mod.verify_sealed_run(run_dir, **base_kw)

    # 1. Clean pass with independent oracle rescore + text-control authentication + claim.
    #    Because test hooks are injected, authoritative_sealed_verified MUST remain False!
    rep = _run_verify()
    assert rep["structural_integrity_verified"] is True
    assert rep["oracle_rescore_verified"] is True
    assert rep["full_scorecard_verified"] is True
    assert rep["text_controls_oracle_authenticated"] is True
    assert rep["one_shot_claim_verified"] is True
    assert rep["oracle_rescore_full_arg_count"] == 1
    assert rep["used_test_hooks"] is True
    assert rep["authoritative_sealed_verified"] is False
    assert "injected_test_hooks_used" in rep["authoritative_missing_requirements"]
    assert "canonical_432_roster_not_independently_verified" in rep["authoritative_missing_requirements"]

    # 1b: Unpinned expected_commitments_sha256 or expected_git_head flagged
    rep_unpinned = _run_verify(expected_git_head=None, expected_commitments_sha256=None)
    assert rep_unpinned["authoritative_sealed_verified"] is False
    assert "unpinned_expected_git_head" in rep_unpinned["authoritative_missing_requirements"]
    assert "unpinned_expected_commitments_sha256" in rep_unpinned["authoritative_missing_requirements"]

    # 2. Tamper NON-ATE metric (binary_ece) & diagnostics -> REJECT!
    j_r9_path = jobs_root / "round9_unified" / "mock_s3__d0__factual.json"
    j_base_path = jobs_root / "v35_base" / "mock_s3__d0__factual.json"
    j_r9_orig = j_r9_path.read_text(encoding="utf-8")
    j_base_orig = j_base_path.read_text(encoding="utf-8")

    j_bad = json.loads(j_r9_orig)
    j_bad["metrics"]["binary_ece"] = 0.0001
    j_r9_path.write_text(json.dumps(j_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Oracle rescore mismatch/tamper"):
        _run_verify()
    j_r9_path.write_text(j_r9_orig, encoding="utf-8")

    j_diag = json.loads(j_r9_orig)
    j_diag["diagnostics"]["selected_alpha"] = 0.0
    j_r9_path.write_text(json.dumps(j_diag), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostics"):
        _run_verify()
    j_r9_path.write_text(j_r9_orig, encoding="utf-8")

    # 3 (P0-01D): Change paired job runtimes from 1.0, 1.0 to 1.9, 0.1 (keeping sum=2.0!) -> REJECT!
    jr1 = json.loads(j_r9_orig)
    jb1 = json.loads(j_base_orig)
    jr1["runtime_sec"] = 1.9
    jb1["runtime_sec"] = 0.1
    j_r9_path.write_text(json.dumps(jr1), encoding="utf-8")
    j_base_path.write_text(json.dumps(jb1), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime_sec mismatch vs emission commitment"):
        _run_verify()
    j_r9_path.write_text(j_r9_orig, encoding="utf-8")
    j_base_path.write_text(j_base_orig, encoding="utf-8")

    # 4 (P0-01D): Remove both runtimes AND aggregate runtime -> REJECT!
    meta_path = run_dir / "run_meta.json"
    meta_orig = meta_path.read_text(encoding="utf-8")
    jr2 = json.loads(j_r9_orig)
    jb2 = json.loads(j_base_orig)
    jr2.pop("runtime_sec", None)
    jb2.pop("runtime_sec", None)
    m_nort = json.loads(meta_orig)
    m_nort.pop("sum_job_wall_time_sec", None)
    j_r9_path.write_text(json.dumps(jr2), encoding="utf-8")
    j_base_path.write_text(json.dumps(jb2), encoding="utf-8")
    meta_path.write_text(json.dumps(m_nort), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required run_meta.sum_job_wall_time_sec"):
        _run_verify()
    meta_path.write_text(meta_orig, encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid job runtime_sec"):
        _run_verify()
    j_r9_path.write_text(j_r9_orig, encoding="utf-8")
    j_base_path.write_text(j_base_orig, encoding="utf-8")

    # 5 (P0-01D): Tamper run_meta to claim 300 errors, 0 committed jobs, or wrong suite -> REJECT!
    for field, bad_v, pat in (
        ("n_errors", 300, "run_meta.n_errors"),
        ("n_jobs_committed", 0, "run_meta.n_jobs_committed"),
        ("suite", "other_suite", "run_meta.suite"),
    ):
        mb = json.loads(meta_orig)
        mb[field] = bad_v
        meta_path.write_text(json.dumps(mb), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            _run_verify()
    meta_path.write_text(meta_orig, encoding="utf-8")

    # 6 (P0-01D): Insert Gate 6 evidence containing error 999 into scorecard_d8_strict.json -> REJECT!
    sc_path = run_dir / "scorecard_d8_strict.json"
    sc_orig = sc_path.read_text(encoding="utf-8")
    sc_g6 = json.loads(sc_orig)
    sc_g6["gates"]["gate6"] = {"passed": True, "probes": [{"name": "treatment_swap_equivariance", "passed": True, "mandatory": True, "details": {"max_norm_err": 999.0}}]}
    sc_path.write_text(json.dumps(sc_g6), encoding="utf-8")
    with pytest.raises(ValueError, match="without authenticated gate6_probes.json"):
        _run_verify()
    # Even if gate6_probes.json ALSO exists on disk with error 999 -> REJECT!
    g6_bad_path = run_dir / "gate6_probes.json"
    g6_bad_path.write_text(json.dumps(sc_g6["gates"]["gate6"]), encoding="utf-8")
    with pytest.raises(ValueError, match="probe roster mismatch"):
        _run_verify()
    g6_bad_path.unlink()
    sc_path.write_text(sc_orig, encoding="utf-8")

    # 7 (P0-01D): Remove claim nonce, PID, hostname, or lifecycle timestamps -> REJECT!
    rcpt_path = run_dir / mod.ONE_SHOT_CLAIM_FILENAME
    reg_claim_path = reg_dir / f"{mod.SUITE_NAME}.claim.json"
    rcpt_orig = rcpt_path.read_text(encoding="utf-8")
    reg_orig = reg_claim_path.read_text(encoding="utf-8")
    for c_fld in ("run_nonce", "pid", "hostname", "claimed_utc", "completed_utc"):
        cb = json.loads(rcpt_orig)
        cb.pop(c_fld, None)
        rcpt_path.write_text(json.dumps(cb), encoding="utf-8")
        reg_claim_path.write_text(json.dumps(cb), encoding="utf-8")
        with pytest.raises(ValueError):
            _run_verify()
    rcpt_path.write_text(rcpt_orig, encoding="utf-8")
    reg_claim_path.write_text(reg_orig, encoding="utf-8")

    # 8 (P0-01D): Text controls attacks on note-bearing FactualStudy -> ALL REJECTED!
    tc_path = run_dir / "frozen_text_controls.json"
    tc_orig = tc_path.read_text(encoding="utf-8")
    # 8a: Add an unrelated text-control entry -> REJECT!
    tc_extra = json.loads(tc_orig)
    tc_extra["entries"].append(_mock_text_control("unrelated_sid", "unrelated_law", 0))
    tc_extra["n_note_bearing_studies"] = 2
    tc_extra["summary"] = mod.summarize_frozen_text_controls(tc_extra["entries"])
    tc_path.write_text(json.dumps(tc_extra), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected extra frozen_text_controls"):
        _run_verify()
    # 8b: Alter control R^2 value to 0.999 -> REJECT!
    tc_r2 = json.loads(tc_orig)
    tc_r2["entries"][0]["content_free_text_controls"]["families"]["sentence_len"]["prop_r2"] = 0.999
    tc_r2["summary"] = mod.summarize_frozen_text_controls(tc_r2["entries"])
    tc_path.write_text(json.dumps(tc_r2), encoding="utf-8")
    with pytest.raises(ValueError, match="Oracle frozen_text_controls value tamper/mismatch"):
        _run_verify()
    # 8c: Remove both submitted has_ctx_notes indicators AND all control entries -> REJECT!
    jr_nh = json.loads(j_r9_orig)
    jb_nh = json.loads(j_base_orig)
    jr_nh.pop("has_ctx_notes", None)
    jb_nh.pop("has_ctx_notes", None)
    j_r9_path.write_text(json.dumps(jr_nh), encoding="utf-8")
    j_base_path.write_text(json.dumps(jb_nh), encoding="utf-8")
    tc_empty = {
        "schema_version": "r9_frozen_text_controls_v1",
        "suite": mod.SUITE_NAME,
        "n_note_bearing_studies": 0,
        "summary": mod.summarize_frozen_text_controls([]),
        "entries": [],
    }
    tc_path.write_text(json.dumps(tc_empty), encoding="utf-8")
    with pytest.raises(ValueError, match="missing strict boolean has_ctx_notes"):
        _run_verify()
    # Even if submitted has_ctx_notes is lied to as False on both jobs -> oracle FactualStudy catches it!
    jr_nh["has_ctx_notes"] = False
    jb_nh["has_ctx_notes"] = False
    j_r9_path.write_text(json.dumps(jr_nh), encoding="utf-8")
    j_base_path.write_text(json.dumps(jb_nh), encoding="utf-8")
    with pytest.raises(ValueError, match="Oracle has_ctx_notes mismatch"):
        _run_verify()
    j_r9_path.write_text(j_r9_orig, encoding="utf-8")
    j_base_path.write_text(j_base_orig, encoding="utf-8")
    tc_path.write_text(tc_orig, encoding="utf-8")

    # 9. Tamper numeric Gate 3 scorecard & gate checks -> REJECT!
    sc_num = json.loads(sc_orig)
    sc_num["gates"]["gate3"]["binary"]["ece"]["cand_full"] = 0.0001
    sc_path.write_text(json.dumps(sc_num), encoding="utf-8")
    with pytest.raises(ValueError, match="Recomputed scorecard_d8_strict mismatch"):
        _run_verify()
    sc_bad = json.loads(sc_orig)
    sc_bad["gates"]["gate2"]["checks"]["mock_pehe_ok"] = False
    sc_path.write_text(json.dumps(sc_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="gate2.checks"):
        _run_verify()
    sc_path.write_text(sc_orig, encoding="utf-8")

    # 10. Oracle study_input_digest mismatch -> REJECT!
    st_mut = FactualStudy(
        study_id=st_s3.study_id,
        outcome_type="binary",
        modality="multimodal",
        A_ctx=a_ctx,
        Y_ctx=1.0 - y_ctx,
        n_q=4,
        X_manual_ctx=st_s3.X_manual_ctx,
        X_manual_q=st_s3.X_manual_q,
        manual_feature_names=(),
        histories_ctx=h_ctx,
        histories_q=h_q,
    )
    with pytest.raises(ValueError, match="Oracle study_input_digest mismatch"):
        _run_verify(oracle_provider=lambda lid, di, ck: (lid, st_mut, None))

    # 11 (P0-01D): Caller-supplied expected_job_keys MUST NOT suppress canonical 432-job check when oracle_provider is None!
    import types

    orig_dgps_mod = sys.modules.get("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps")
    fake_dgps = types.ModuleType("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps")

    class _StubLaw:
        def __init__(self, lid: str, fid: str) -> None:
            self.law_id = lid
            self.family_id = fid
            self.draws = tuple(range(8))

    stub_laws = tuple(
        _StubLaw(f"stub_law_{i}", "f3_numeric_notes" if i == 0 else "f1_skewed_bin")
        for i in range(26)
    )
    fake_dgps.get_adversarial_healthcare_r9_sealed_eval_laws = lambda: stub_laws  # type: ignore[attr-defined]
    fake_dgps.R9_SEALED_NUMERIC_TEMPLATES = {}  # type: ignore[attr-defined]
    sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps"] = fake_dgps
    try:
        with pytest.raises(ValueError, match="does not match canonical 432-job adv_r9_sealed roster"):
            mod.verify_sealed_run(
                run_dir,
                expected_git_head=_MOCK_HEAD,
                expected_commitments_sha256=comm_sha,
                expected_job_keys=exp_keys,  # 2-job subset MUST NOT suppress 432-job canonical check!
                require_text_controls=True,
                recompute_scorecard=True,
                oracle_provider=None,
                _claim_root_override=reg_dir,
            )
    finally:
        if orig_dgps_mod is None:
            sys.modules.pop("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps", None)
        else:
            sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps"] = orig_dgps_mod


def test_hg9_m4_2_retirement_guard_blocks_run_but_allows_verify(tmp_path: Path) -> None:
    """HG9-M4-2 (Post-M4 Retirement): adv_r9_sealed is permanently in
    run_sealed_eval.RETIRED_CONSUMED_SEALED_SUITES; BOTH run_r9_sealed_eval.py and
    run_sealed_eval.py unconditionally refuse execution while verify_sealed_run stays operational."""
    run_dir = tmp_path / "retired_run"
    exp_keys, comm_sha, reg_dir = _populate_mock_sealed_run(run_dir)

    # 1. Live registry (and AST parser) MUST contain R1..R9 including adv_r9_sealed, and NOT active!
    live_retired = mod._get_retired_sealed_suites(REPO_ROOT)
    assert "adv_r8_sealed" in live_retired
    assert mod.SUITE_NAME in live_retired
    rse = _import_run_sealed_eval_for_test()
    assert mod.SUITE_NAME in rse.RETIRED_CONSUMED_SEALED_SUITES
    assert mod.SUITE_NAME not in rse.ACTIVE_FRESH_SEALED_SUITES

    # 2. Dedicated R9 runner MUST unconditionally refuse fresh, resumed, and CLI execution!
    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.run_r9_sealed_evaluation(
            run_dir, confirm_sealed_unseal=True, expected_git_head=_MOCK_HEAD
        )
    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.run_r9_sealed_evaluation(
            run_dir,
            confirm_sealed_unseal=True,
            expected_git_head=_MOCK_HEAD,
            resume_interrupted_run=True,
        )
    with pytest.raises(RuntimeError, match="permanently retired"):
        mod.main(
            [
                "--confirm-sealed-unseal",
                "--expected-git-head",
                _MOCK_HEAD,
                "--output-dir",
                str(run_dir),
            ]
        )

    # 3. Shared runner MUST unconditionally refuse CLI, shard execution (even regression), and merger!
    with pytest.raises(SystemExit, match="permanently retired"):
        rse.main(["--suite", mod.SUITE_NAME, "--confirm-frozen-clean-head"])
    with pytest.raises(RuntimeError, match="permanently retired"):
        rse.run_laws_shard(mod.SUITE_NAME, [])
    with pytest.raises(RuntimeError, match="permanently retired"):
        rse.run_laws_shard(mod.SUITE_NAME, [], allow_retired_regression_only=True)
    forged_shard = tmp_path / "forged_r9_shard.json"
    forged_shard.write_text(
        json.dumps({"suite": mod.SUITE_NAME, "blind_sealed_status": "ACTIVE"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="permanently retired"):
        rse.merge_sealed_shards([forged_shard], tmp_path / "merged.json")
    with pytest.raises(ValueError, match="permanently retired"):
        rse.merge_sealed_shards(
            [forged_shard], tmp_path / "merged.json", allow_retired_regression_only=True
        )

    # 4. Read-only offline verification of archived outputs MUST remain operational!
    rep = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        recompute_scorecard=False,
        _claim_root_override=reg_dir,
    )
    assert rep["structural_integrity_verified"] is True


def test_hg9_m4_3_repo_wide_cleanliness_catches_root_untracked(tmp_path: Path) -> None:
    """HG9-M4-3: An untracked file at repo root MUST mark git_dirty=True and fail verification."""
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    prov_clean = mod.capture_r9_sealed_provenance(repo, include_live_manifest=False)
    assert prov_clean["git_dirty"] is False
    assert prov_clean["git_modified_count"] == 0
    assert prov_clean["untracked_files_sha256"] == "none"

    # Drop an untracked file OUTSIDE oci/scripts/benchmarks/tests at repo root!
    (repo / "stray_root_file.txt").write_text("oops\n", encoding="utf-8")
    prov_dirty = mod.capture_r9_sealed_provenance(repo, include_live_manifest=False)
    assert prov_dirty["git_dirty"] is True
    assert prov_dirty["git_modified_count"] >= 1
    assert "stray_root_file.txt" in prov_dirty["untracked_files"]
    ok_d, _ = mod.verify_clean_frozen_provenance(prov_dirty, require_manifest=False)
    assert ok_d is False


def _import_run_sealed_eval_for_test():
    """Import scripts.swarm.run_sealed_eval (stubbing legacy eval_multimodal_mil_baseline only if sklearn is absent)."""
    try:
        from scripts.swarm import run_sealed_eval as rse

        return rse
    except ImportError:
        import types

        stub_name = "scripts.swarm.eval_multimodal_mil_baseline"
        if stub_name not in sys.modules:
            stub = types.ModuleType(stub_name)
            stub._STANDARD_PLAN_VERSION = "stub"  # type: ignore[attr-defined]
            stub._sanitize_json = mod._json_safe  # type: ignore[attr-defined]
            for fn in (
                "_build_estimator",
                "_expected_config_fields_for_method",
                "_extract_record",
                "_method_name_for_variant",
                "_peak_vram_gib",
                "_planned_variants_for_study",
                "_reset_peak_vram",
                "_study_has_ctx_notes",
                "_validate_and_sig_provenance",
                "_validate_record_payload",
                "capture_code_provenance",
            ):
                setattr(stub, fn, lambda *a, **k: None)
            sys.modules[stub_name] = stub
        from scripts.swarm import run_sealed_eval as rse

        return rse


def test_p0_03b_run_sealed_eval_r9_5state_roundtrip_and_nested_validators(tmp_path: Path) -> None:
    """P0-03B Parts B & C: Verify save_prediction_artifact -> _load_prediction_from_npz
    bit-exact strict v2 round-trip across ALL 5 R9 states (S1-A, S1-B, S1-C, S2, S3),
    plus nested oof_selection & rmst_support_lrt_diag rejection of malformed payloads."""
    rse = _import_run_sealed_eval_for_test()

    # Build synthetic predictions covering all 5 canonical R9 states: S1-A, S1-B, S1-C, S2, S3
    s1_a = _mock_pred("S1")
    s1_a.extra["identification_bounds"]["regime"] = "A"
    s1_a.extra["identification_bounds"]["stratified_ate_bound"] = None
    s1_a.extra["identification_bounds"]["stratified_ate_ci_bound"] = None
    s1_a.extra["identification_bounds"]["bound_width_stratified"] = None
    s1_a.extra["identification_bounds"]["width_reduction_vs_manski"] = None
    s1_a.extra["identification_bounds"]["identified_set_ci_bound"] = [-1.0, 1.0]
    s1_a.extra["identification_bounds"]["ate_bound_low"] = -0.6
    s1_a.extra["identification_bounds"]["ate_bound_high"] = 0.4
    s1_a.extra["identification_bounds"]["bound_width_ci"] = 2.0
    s1_a.extra["identification_bounds"]["pre_fallback_ate_bound"] = None
    s1_a.extra["identification_bounds"]["pre_fallback_arm0_bound"] = None
    s1_a.extra["identification_bounds"]["pre_fallback_arm1_bound"] = None
    s1_a.extra["identification_bounds"]["ctx_arm0_score_lo"] = None
    s1_a.extra["identification_bounds"]["ctx_arm0_score_hi"] = None
    s1_a.extra["identification_bounds"]["ctx_arm1_score_lo"] = None
    s1_a.extra["identification_bounds"]["ctx_arm1_score_hi"] = None
    s1_a.extra["identification_bounds"]["ctx_supported_mask_arm0"] = [False] * 40
    s1_a.extra["identification_bounds"]["ctx_supported_mask_arm1"] = [False] * 40
    s1_a.extra["identification_bounds"]["ctx_targ_weights_arm0"] = None
    s1_a.extra["identification_bounds"]["ctx_targ_weights_arm1"] = None
    s1_a.extra["identification_bounds"]["ctx_fold_ids"] = [i % 5 for i in range(40)]
    s1_a.extra["identification_bounds"]["fold_arm_supported_counts"] = [[0, 0] for _ in range(5)]
    s1_a.extra["identification_bounds"]["fold_demoted_arms"] = [[True, True] for _ in range(5)]
    s1_a.extra["identification_bounds"]["fold_arm_tr_support_metrics"] = None
    s1_a.extra["identification_bounds"]["stratified_assumptions"] = None
    s1_a.extra["identification_bounds"]["supported_mass_arm0"] = 0.0
    s1_a.extra["identification_bounds"]["supported_mass_arm1"] = 0.0

    s1_b = _mock_pred("S1")  # Regime B positivity
    s1_c = _mock_pred("S1")
    s1_c.extra["identification_bounds"]["regime"] = "C"
    s1_c.extra["identification_bounds"]["stratified_assumptions"] = "rmst_followup_wall"
    s1_c.extra["identification_bounds"]["rmst0_bound"] = [0.3, 0.55]
    s1_c.extra["identification_bounds"]["rmst1_bound"] = [0.15, 0.4]
    s1_c.extra["identification_bounds"]["manski_rmst0_bound"] = [0.3, 0.8]
    s1_c.extra["identification_bounds"]["manski_rmst1_bound"] = [0.2, 0.7]
    s1_c.extra["identification_bounds"]["ctx_row_t_max_arm0"] = [1.0] * 30 + [0.0] * 10
    s1_c.extra["identification_bounds"]["ctx_row_t_max_arm1"] = [1.0] * 30 + [0.0] * 10
    s1_c.extra["identification_bounds"]["ctx_row_horizon_class_arm0"] = [2] * 30 + [0] * 10
    s1_c.extra["identification_bounds"]["ctx_row_horizon_class_arm1"] = [2] * 30 + [0] * 10
    for fold_pair in s1_c.extra["identification_bounds"]["fold_arm_tr_support_metrics"]:
        for arm_m in fold_pair:
            arm_m["km_g_h_tr"] = 0.9
            arm_m["has_censoring_tr"] = True
            arm_m["n_at_risk_h_tr"] = 10

    s2 = _mock_pred("S2")
    s3 = _mock_pred("S3")

    for label, pred in (("S1_A", s1_a), ("S1_B", s1_b), ("S1_C", s1_c), ("S2", s2), ("S3", s3)):
        sid = f"r9_5state_{label}"
        expected_v3 = pred.digest(sid, "round9_unified", version="v3", strict=True)
        expected_v2 = pred.digest(sid, "round9_unified", version="v2", strict=True)
        assert expected_v2 != expected_v3
        art = rse.save_prediction_artifact(
            pred,
            tmp_path / "rse_preds",
            suite=mod.SUITE_NAME,
            study_id=sid,
            method="round9_unified",
            seed=0,
        )
        # P0-04C Part 1: Separate authentic strict v2 and strict v3 fields cleanly!
        assert art["prediction_digest_v2"] == expected_v2
        assert art["prediction_digest_v3"] == expected_v3
        assert art["prediction_sha256"] == expected_v3
        pred_rt, meta_rt = rse._load_prediction_from_npz(tmp_path / "rse_preds" / art["file"])
        assert meta_rt["prediction_digest_version"] == "v3"
        assert meta_rt["prediction_digest_v2"] == expected_v2
        assert meta_rt["prediction_digest_v3"] == expected_v3
        assert pred_rt.digest(sid, "round9_unified") == expected_v3
        assert pred_rt.digest(sid, "round9_unified", version="v3", strict=True) == expected_v3
        assert pred_rt.digest(sid, "round9_unified", version="v2", strict=True) == expected_v2

    # P0-03B Part B: malformed oof_selection & rmst_support_lrt_diag MUST be rejected!
    with pytest.raises(ValueError, match="alpha_scores must be mapping"):
        rse._validate_oof_selection_schema({"alpha_scores": "not_a_dict"}, rk_art="mock")
    with pytest.raises(ValueError, match="unexpected keys"):
        rse._validate_oof_selection_schema({"bogus_key": 123}, rk_art="mock")
    rse._validate_oof_selection_schema(
        {
            "z_margin": 0.75,
            "require_orthogonal_rloss": True,
            "selected_alpha_pre_collapse": 1.0,
            "selected_alpha": 1.0,
            "collapsed_to_s2": False,
            "alpha_scores": {
                "1.0": {
                    "mean_diff": -0.05,
                    "se_diff": 0.01,
                    "z_improv": 5.0,
                    "arms_ok": True,
                    "accepted": True,
                    "skip_reason": None,
                    "orth_rloss_mean_diff": -0.02,
                    "orth_rloss_se_diff": 0.01,
                    "orth_rloss_z_improv": 2.0,
                    "orth_rloss_ok": True,
                }
            },
        },
        rk_art="mock",
    )

    with pytest.raises(ValueError, match="rmst_support_lrt_diag schema mismatch"):
        rse._validate_rmst_support_lrt_diag_schema({"unrelated": "string"}, rk_art="mock")
    rse._validate_rmst_support_lrt_diag_schema(
        {
            "active": True,
            "calibration_note": "ok",
            "n_arms": 2,
            "n_streams": 4,
            "streams": None,
            "q_grid": [0.25, 0.5],
            "checkpoints": [180.0, 360.0],
            "m_tot": 8,
            "m_b1": 4,
            "m_b2_lrt": 2,
            "m_b2_comp": 2,
            "n_hits": 0,
            "best_observed": None,
        },
        rk_art="mock",
    )

    # P0-03B Part A & B: Live merge_sealed_shards refusal on negative wall_time_sec AND unpinned Path!
    src = (REPO_ROOT / "scripts" / "swarm" / "run_sealed_eval.py").read_text(encoding="utf-8")
    assert "pred_npz.digest_v2" not in src

    prov_fake = {
        "git_head": _MOCK_HEAD,
        "git_dirty": False,
        "git_modified_count": 0,
        "git_diff_sha256": "clean",
        "untracked_files_sha256": "none",
        "worktree_content_sha256": mod.compute_worktree_content_sha256(_MOCK_HEAD, "clean", "none"),
        "benchmark_manifests": {"mock_key": _MOCK_MANIFEST},
        "clinical_encoder_provenance": {
            "weights_sha256": _MOCK_ENC_W,
            "tokenizer_sha256": _MOCK_ENC_T,
        },
    }
    orig_active = rse.ACTIVE_FRESH_SEALED_SUITES
    orig_specs = dict(rse.ACTIVE_SUITE_SPECS)
    orig_vsig = rse._validate_and_sig_provenance
    orig_vpay = rse._validate_record_payload
    try:
        rse._validate_and_sig_provenance = lambda p, context="": (
            p["git_head"],
            p["worktree_content_sha256"],
        )
        rse._validate_record_payload = lambda r, context="": []
        rse.ACTIVE_FRESH_SEALED_SUITES = frozenset({"mock_active_suite"})
        comm_file = tmp_path / "comm.jsonl"
        comm_file.write_text("{}\n", encoding="utf-8")
        rse.ACTIVE_SUITE_SPECS["mock_active_suite"] = {
            "expected_git_head": _MOCK_HEAD,
            "expected_encoder_weights_sha256": _MOCK_ENC_W,
            "expected_encoder_tokenizer_sha256": _MOCK_ENC_T,
            "manifest_key": "mock_key",
            "manifest_sha256": _MOCK_MANIFEST,
            "expected_n_draws": 1,
            "emission_commitments": comm_file,  # bare Path WITHOUT emission_commitments_sha256!
        }

        def _write_shard(wt_val: float) -> Path:
            sp = tmp_path / f"shard_{wt_val}.json"
            sp.write_text(
                json.dumps(
                    {
                        "schema_version": "auditable_sealed_eval_shard_v2",
                        "plan_version": "p",
                        "suite": "mock_active_suite",
                        "blind_sealed_status": "ACTIVE",
                        "n_draws": 1,
                        "seed": 0,
                        "mil_inner_folds": 3,
                        "wall_time_sec": wt_val,
                        "code_provenance": prov_fake,
                        "prediction_artifacts": [
                            {
                                "file": "a.npz",
                                "study_id": "s1",
                                "method": "m1",
                                "seed": 0,
                                "prediction_sha256": "a" * 64,
                                "audit_diagnostics_sha256": "b" * 64,
                                "prediction_bundle_sha256": "c" * 64,
                                "npz_file_sha256": "d" * 64,
                                "abstained": False,
                                "n_q": 2,
                            }
                        ],
                        "frozen_text_controls": [],
                        "records": [
                            {
                                "suite": "mock_active_suite",
                                "study_id": "s1",
                                "method": "m1",
                                "seed": 0,
                                "runtime_sec": 1.0,
                                "peak_vram_gib": None,
                                "input_digest": "e" * 64,
                                "modality": "tabular_only",
                                "code_provenance": prov_fake,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            return sp

        # Live test 1: negative shard wall_time_sec MUST be rejected!
        sp_neg = _write_shard(-5.0)
        with pytest.raises(ValueError, match="Invalid negative or non-finite shard wall_time_sec"):
            rse.merge_sealed_shards([sp_neg], tmp_path / "m_neg.json", predictions_dir=tmp_path)

        # Live test 2: bare Path emission_commitments WITHOUT emission_commitments_sha256 MUST be rejected!
        sp_pos = _write_shard(12.5)
        with pytest.raises(
            ValueError, match="pathname emission_commitments requires an independent 64-hex"
        ):
            rse.merge_sealed_shards([sp_pos], tmp_path / "m_pos.json", predictions_dir=tmp_path)
    finally:
        rse.ACTIVE_FRESH_SEALED_SUITES = orig_active
        rse.ACTIVE_SUITE_SPECS.clear()
        rse.ACTIVE_SUITE_SPECS.update(orig_specs)
        rse._validate_and_sig_provenance = orig_vsig
        rse._validate_record_payload = orig_vpay


def test_hg9_m4_4_generator_sha_and_live_manifest_provenance() -> None:
    """HG9-M4-4: capture_r9_sealed_provenance(..., include_live_manifest=True) hashes
    adversarial_healthcare_r9_dgps.py directly and accurately reports estimator-tree match
    against the pre-unseal frozen baseline de812e63 (True on unmodified r9-freeze @ 26c2d843;
    False after the post-M4 Option-B a60fe84f 1-line round3_components.py hotfix)."""
    assert mod.FROZEN_ESTIMATOR_BASELINE_COMMIT == "de812e63c16080665e4b991f292b1c42bdcb970b"
    prov_repo = mod.capture_r9_sealed_provenance(
        REPO_ROOT,
        include_live_manifest=True,
        frozen_estimator_commit=mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
    )
    assert prov_repo["adv_r9_sealed_manifest_sha256"] == mod.EXPECTED_MANIFEST_SHA256
    assert prov_repo["adv_r9_sealed_generator_sha256"] == mod.EXPECTED_GENERATOR_SHA256
    diff_repo = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "diff",
            "--quiet",
            mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
            "--",
            "oci",
            "benchmarks",
        ],
        capture_output=True,
        check=False,
    )
    assert prov_repo["estimator_tree_matches_frozen"] is (diff_repo.returncode == 0)

    r9_freeze = Path("/data1/ken/pcori_dev/r9-freeze")
    if (r9_freeze / ".git").exists():
        is_desc = subprocess.run(
            [
                "git",
                "-C",
                str(r9_freeze),
                "merge-base",
                "--is-ancestor",
                mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
                "HEAD",
            ],
            capture_output=True,
            check=False,
        )
        if is_desc.returncode == 0:
            diff_frz = subprocess.run(
                [
                    "git",
                    "-C",
                    str(r9_freeze),
                    "diff",
                    "--quiet",
                    mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
                    "--",
                    "oci",
                    "benchmarks",
                ],
                capture_output=True,
                check=False,
            )
            prov_frz = mod.capture_r9_sealed_provenance(
                r9_freeze,
                include_live_manifest=True,
                frozen_estimator_commit=mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
            )
            ok_f, msg_f = mod.verify_clean_frozen_provenance(
                prov_frz,
                expected_manifest_sha256=mod.EXPECTED_MANIFEST_SHA256,
                expected_generator_sha256=mod.EXPECTED_GENERATOR_SHA256,
                require_manifest=True,
                require_estimator_tree_match=True,
            )
            if diff_frz.returncode == 0:
                assert ok_f is True, f"Expected clean frozen r9-freeze provenance, got: {msg_f}"
                assert msg_f == "ok"
            else:
                assert ok_f is False and "estimator_tree_matches_frozen" in msg_f


def test_p1_04c_hardcoded_baseline_and_durable_one_shot_claim(tmp_path: Path) -> None:
    """P1-04C + P0-02D: Suite-global durable exclusive one-shot claim OUTSIDE output_dir and REPO_ROOT;
    blocks cross-directory execution (B/C), blocks concurrent flock recovery while owner is active,
    requires positive interruption evidence, and persists via file+dir fsync."""
    # 1. CLI MUST reject removed --frozen-estimator-commit, --force, and any claim-override flag
    with pytest.raises(SystemExit):
        mod.main(["--dry-run-plan", "--frozen-estimator-commit", ""])
    with pytest.raises(SystemExit):
        mod.main(
            [
                "--confirm-sealed-unseal",
                "--output-dir",
                str(tmp_path / "x"),
                "--expected-git-head",
                _MOCK_HEAD,
                "--force",
            ]
        )
    with pytest.raises(SystemExit):
        mod.main(["--confirm-sealed-unseal", "--output-dir", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="expected_git_head"):
        mod.run_r9_sealed_evaluation(
            tmp_path / "x", confirm_sealed_unseal=True, expected_git_head=""
        )

    # Default suite claim registry MUST lie OUTSIDE REPO_ROOT so git status never dirties!
    assert not mod._is_path_inside(mod._ONE_SHOT_CLAIM_REGISTRY_DIR, mod.REPO_ROOT)

    # 2. Provenance verification MUST reject tampered frozen_estimator_commit
    bad_fec = _mock_clean_provenance()
    bad_fec["frozen_estimator_commit"] = "0" * 40
    ok_fec, msg_fec = mod.verify_clean_frozen_provenance(
        bad_fec, expected_git_head=_MOCK_HEAD, require_estimator_tree_match=True
    )
    assert ok_fec is False and "frozen_estimator_commit mismatch" in msg_fec

    # 3 (P0-02D): Reproduce Astra's exact 7-step cross-directory & concurrent-resume experiment!
    reg_dir = tmp_path / "suite_claim_registry"
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_c = tmp_path / "dir_c"
    prov = _mock_clean_provenance()

    # Step 1: Initial acquisition in directory A -> Accepted (stored OUTSIDE dir_a!)
    h_a = mod._acquire_one_shot_execution_claim(
        dir_a, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
    )
    try:
        assert h_a.claim_path == reg_dir.resolve() / f"{mod.SUITE_NAME}.claim.json"
        assert not mod._is_path_inside(h_a.claim_path, dir_a)
        assert h_a.claim_path.is_file() and h_a.active
        c0 = json.loads(h_a.claim_path.read_text(encoding="utf-8"))
        assert c0["status"] == "in_progress" and c0["recovery_count"] == 0

        # Step 2: Ordinary second acquisition in A -> REJECTED!
        with pytest.raises(RuntimeError, match="exclusive suite one-shot lock"):
            mod._acquire_one_shot_execution_claim(
                dir_a, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
            )

        # Step 3: Resume A while original claimant remains active -> REJECTED by flock!
        with pytest.raises(RuntimeError, match="exclusive suite one-shot lock"):
            mod._acquire_one_shot_execution_claim(
                dir_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
            )

        # Step 4: Fresh acquisition in directory B while A is active -> REJECTED!
        with pytest.raises(RuntimeError, match="exclusive suite one-shot lock"):
            mod._acquire_one_shot_execution_claim(
                dir_b, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
            )

        # Even if handle A releases flock WITHOUT marking interrupted while same PID is alive -> REJECTED!
        h_a.release()
        with pytest.raises(RuntimeError, match="no evidence of interruption"):
            mod._acquire_one_shot_execution_claim(
                dir_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
            )
        # Fresh acquisition in directory B when A is unlocked in_progress -> STILL REJECTED!
        with pytest.raises(RuntimeError, match="durable one-shot claim already exists"):
            mod._acquire_one_shot_execution_claim(
                dir_b, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
            )
    finally:
        h_a.release()

    # Simulate dead prior owner (crashed process / Spot preemption) by spawning a real child
    # that dies immediately -> test BOTH real dead PID AND explicit interrupt!
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = dead_proc.pid
    dead_proc.wait()
    doc_dead = json.loads((reg_dir / f"{mod.SUITE_NAME}.claim.json").read_text(encoding="utf-8"))
    doc_dead["pid"] = int(dead_pid)
    mod._durable_atomic_write_json(
        reg_dir / f"{mod.SUITE_NAME}.claim.json", doc_dead, sanitize=False
    )

    # Recovery into DIFFERENT directory B -> REJECTED (output_dir mismatch)!
    with pytest.raises(RuntimeError, match="output_dir mismatch"):
        mod._acquire_one_shot_execution_claim(
            dir_b, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )

    # Recovery with mismatched provenance -> REJECTED!
    prov_other = dict(prov, git_head="9" * 40)
    with pytest.raises(RuntimeError, match="claim provenance mismatch"):
        mod._acquire_one_shot_execution_claim(
            dir_a, provenance=prov_other, resume_interrupted_run=True, _claim_root_override=reg_dir
        )

    # Genuine dead-PID recovery in directory A -> ACCEPTED (recovery_count: 0 -> 1, evidence="prior_pid_dead")!
    h_rec1 = mod._acquire_one_shot_execution_claim(
        dir_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
    )
    try:
        c1 = json.loads(h_rec1.claim_path.read_text(encoding="utf-8"))
        assert c1["status"] == "in_progress" and c1["recovery_count"] == 1
        assert c1["recovery_history"][-1]["evidence"] == "prior_pid_dead"
        # Explicit interruption + release -> second recovery succeeds with evidence="explicit_interrupted"!
        mod._mark_one_shot_claim_interrupted(h_rec1, reason="Simulated Spot SIGTERM")
    finally:
        h_rec1.release()

    h_rec2 = mod._acquire_one_shot_execution_claim(
        dir_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
    )
    try:
        c2 = json.loads(h_rec2.claim_path.read_text(encoding="utf-8"))
        assert c2["status"] == "in_progress" and c2["recovery_count"] == 2
        assert c2["recovery_history"][-1]["evidence"] == "explicit_interrupted"

        # Complete directory A -> permanently locks suite claim + writes receipt to dir_a!
        mod._complete_one_shot_execution_claim(h_rec2, emission_commitments_sha256="a" * 64)
        assert not h_rec2.active
        c_done = json.loads(h_rec2.claim_path.read_text(encoding="utf-8"))
        assert c_done["status"] == "completed" and c_done["emission_commitments_sha256"] == "a" * 64
        assert json.loads((dir_a / mod.ONE_SHOT_CLAIM_FILENAME).read_text(encoding="utf-8")) == c_done
    finally:
        h_rec2.release()

    # Step 7: Fresh acquisition in directory C AFTER A completed -> REJECTED!
    with pytest.raises(RuntimeError, match="durable one-shot claim already exists"):
        mod._acquire_one_shot_execution_claim(
            dir_c, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_dir
        )
    # Resume in directory A AFTER completion -> REJECTED!
    with pytest.raises(RuntimeError, match="terminal/scoring-locked runs can NEVER be re-executed"):
        mod._acquire_one_shot_execution_claim(
            dir_a, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_dir
        )


def test_p0_04c_run_sealed_eval_v2_and_v3_merge_separation(tmp_path: Path) -> None:
    """P0-04C Part 1: Verify run_sealed_eval.merge_sealed_shards accepts genuine strict v2
    AND genuine strict v3 across all 5 canonical R9 states, and REJECTS cross-version tamper."""
    rse = _import_run_sealed_eval_for_test()
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()

    s1_a = _mock_pred("S1")
    s1_a.extra["identification_bounds"].update(
        {
            "regime": "A",
            "stratified_ate_bound": None,
            "stratified_ate_ci_bound": None,
            "bound_width_stratified": None,
            "width_reduction_vs_manski": None,
            "identified_set_ci_bound": [-1.0, 1.0],
            "ate_bound_low": -0.6,
            "ate_bound_high": 0.4,
            "bound_width_ci": 2.0,
            "pre_fallback_ate_bound": None,
            "pre_fallback_arm0_bound": None,
            "pre_fallback_arm1_bound": None,
            "ctx_arm0_score_lo": None,
            "ctx_arm0_score_hi": None,
            "ctx_arm1_score_lo": None,
            "ctx_arm1_score_hi": None,
            "ctx_supported_mask_arm0": [False] * 40,
            "ctx_supported_mask_arm1": [False] * 40,
            "ctx_targ_weights_arm0": None,
            "ctx_targ_weights_arm1": None,
            "ctx_fold_ids": [i % 5 for i in range(40)],
            "fold_arm_supported_counts": [[0, 0] for _ in range(5)],
            "fold_demoted_arms": [[True, True] for _ in range(5)],
            "fold_arm_tr_support_metrics": None,
            "stratified_assumptions": None,
            "supported_mass_arm0": 0.0,
            "supported_mass_arm1": 0.0,
        }
    )
    s1_b = _mock_pred("S1")
    s1_c = _mock_pred("S1")
    s1_c.extra["identification_bounds"].update(
        {
            "regime": "C",
            "stratified_assumptions": "rmst_followup_wall",
            "rmst0_bound": [0.3, 0.55],
            "rmst1_bound": [0.15, 0.4],
            "manski_rmst0_bound": [0.3, 0.8],
            "manski_rmst1_bound": [0.2, 0.7],
            "ctx_row_t_max_arm0": [1.0] * 30 + [0.0] * 10,
            "ctx_row_t_max_arm1": [1.0] * 30 + [0.0] * 10,
            "ctx_row_horizon_class_arm0": [2] * 30 + [0] * 10,
            "ctx_row_horizon_class_arm1": [2] * 30 + [0] * 10,
        }
    )
    for fold_pair in s1_c.extra["identification_bounds"]["fold_arm_tr_support_metrics"]:
        for arm_m in fold_pair:
            arm_m["km_g_h_tr"] = 0.9
            arm_m["has_censoring_tr"] = True
            arm_m["n_at_risk_h_tr"] = 10
    states = (("S1_A", s1_a), ("S1_B", s1_b), ("S1_C", s1_c), ("S2", _mock_pred("S2")), ("S3", _mock_pred("S3")))

    # Build both genuine v3 (from save_prediction_artifact) and genuine v2-only .npz artifacts
    for label, pred in states:
        sid = f"r9_merge_{label}"
        art_v3 = rse.save_prediction_artifact(
            pred, preds_dir, suite="mock_r9", study_id=sid, method="round9_unified", seed=0
        )
        v2_exp = pred.digest(sid, "round9_unified", version="v2", strict=True)
        v3_exp = pred.digest(sid, "round9_unified", version="v3", strict=True)
        assert art_v3["prediction_digest_v2"] == v2_exp
        assert art_v3["prediction_digest_v3"] == v3_exp
        assert art_v3["prediction_sha256"] == v3_exp
        # Verify cross-version inequality holds on all 5 states
        assert v2_exp != v3_exp
        # Verify genuine v2-only NPZ round-trip matches explicit version="v2"
        pred_rt, meta_rt = rse._load_prediction_from_npz(preds_dir / art_v3["file"])
        assert pred_rt.digest(sid, "round9_unified", version="v2", strict=True) == v2_exp
        assert pred_rt.digest(sid, "round9_unified", version="v3", strict=True) == v3_exp
        assert meta_rt["prediction_digest_v2"] == v2_exp
        assert meta_rt["prediction_digest_v3"] == v3_exp

    # Live merge_sealed_shards check for genuine v2-only, genuine v3-dual, AND cross-version rejection!
    prov_fake = {
        "git_head": _MOCK_HEAD,
        "git_dirty": False,
        "git_modified_count": 0,
        "git_diff_sha256": "clean",
        "untracked_files_sha256": "none",
        "worktree_content_sha256": mod.compute_worktree_content_sha256(_MOCK_HEAD, "clean", "none"),
        "benchmark_manifests": {"mock_key": _MOCK_MANIFEST},
        "clinical_encoder_provenance": {
            "weights_sha256": _MOCK_ENC_W,
            "tokenizer_sha256": _MOCK_ENC_T,
        },
    }
    orig_active = rse.ACTIVE_FRESH_SEALED_SUITES
    orig_specs = dict(rse.ACTIVE_SUITE_SPECS)
    orig_vsig = rse._validate_and_sig_provenance
    orig_vpay = rse._validate_record_payload
    try:
        rse._validate_and_sig_provenance = lambda p, context="": (
            p["git_head"],
            p["worktree_content_sha256"],
        )
        rse._validate_record_payload = lambda r, context="": []
        rse.ACTIVE_FRESH_SEALED_SUITES = frozenset({"mock_r9_ver"})

        def _run_merge_case(case_name: str, *, mode: str, pred_in: CausalPrediction | None = None) -> None:
            cdir = tmp_path / f"case_{case_name}"
            pdir = cdir / "preds"
            pdir.mkdir(parents=True)
            pred = pred_in if pred_in is not None else _mock_pred("S3")
            sid = f"sid_{case_name}"
            method = "round9_unified"
            art = rse.save_prediction_artifact(
                pred, pdir, suite="mock_r9_ver", study_id=sid, method=method, seed=0
            )
            v2_exp = pred.digest(sid, method, version="v2", strict=True)
            v3_exp = pred.digest(sid, method, version="v3", strict=True)
            if mode == "v2_only":
                # Re-pack NPZ digest_meta_json as a genuine v2-only artifact
                npz_p = pdir / art["file"]
                with np.load(npz_p, allow_pickle=False) as z:
                    kw = {k: z[k] for k in z.files}
                dm = json.loads(str(kw["digest_meta_json"].item()))
                dm.pop("prediction_digest_v3", None)
                dm["prediction_digest_version"] = "v2"
                dm["prediction_digest_v2"] = v2_exp
                b_sha = rse._compute_prediction_bundle_sha256(v2_exp, dm["audit_diagnostics_sha256"])
                dm["prediction_bundle_sha256"] = b_sha
                kw["digest_meta_json"] = np.asarray(json.dumps(dm, sort_keys=True, allow_nan=False))
                np.savez_compressed(npz_p, **kw)
                art = dict(art)
                art.pop("prediction_digest_v3", None)
                art["prediction_digest_v2"] = v2_exp
                art["prediction_sha256"] = v2_exp
                art["prediction_bundle_sha256"] = b_sha
                art["npz_file_sha256"] = hashlib.sha256(npz_p.read_bytes()).hexdigest()
            elif mode == "cross_v3_in_v2":
                # Stuff v3 digest into prediction_digest_v2 -> MUST be rejected!
                art = dict(art)
                art["prediction_digest_v2"] = v3_exp
            elif mode == "cross_v2_in_v3":
                # Stuff v2 digest into prediction_digest_v3 -> MUST be rejected!
                art = dict(art)
                art["prediction_digest_v3"] = v2_exp
            elif mode in ("decl_v2_on_dual", "decl_invalid", "decl_omitted"):
                # P2-03D: Repack dual-digest NPZ with contradictory/invalid/missing prediction_digest_version!
                npz_p = pdir / art["file"]
                with np.load(npz_p, allow_pickle=False) as z:
                    kw = {k: z[k] for k in z.files}
                dm = json.loads(str(kw["digest_meta_json"].item()))
                if mode == "decl_v2_on_dual":
                    dm["prediction_digest_version"] = "v2"
                elif mode == "decl_invalid":
                    dm["prediction_digest_version"] = "v999_invalid"
                else:
                    dm.pop("prediction_digest_version", None)
                kw["digest_meta_json"] = np.asarray(json.dumps(dm, sort_keys=True, allow_nan=False))
                np.savez_compressed(npz_p, **kw)
                art = dict(art)
                art["npz_file_sha256"] = hashlib.sha256(npz_p.read_bytes()).hexdigest()

            # Build minimal shard record matching _ACTIVE_RECORD_EXACT_KEYS
            pred_rt, _ = rse._load_prediction_from_npz(pdir / art["file"])
            adiag = rse._load_audit_diagnostics_from_npz(pdir / art["file"])
            ab_case = bool(pred_rt.extra.get("abstained", False))
            exp_cfg = {"mock_cfg": True}
            mil_sum = rse._sanitize_json(
                rse.compute_unconditional_mil_weight_summary(
                    {
                        "method": method,
                        "estimator_config": exp_cfg,
                        "prop_weights": adiag["prop_weights"],
                        "outcome_arm0_weights": adiag["outcome_arm0_weights"],
                        "outcome_arm1_weights": adiag["outcome_arm1_weights"],
                        "cate_weights": adiag["cate_weights"],
                    }
                )
            )
            rec = {k: None for k in rse._ACTIVE_RECORD_EXACT_KEYS}
            rec.update(
                {
                    "suite": "mock_r9_ver",
                    "study_id": sid,
                    "law_id": "law_0",
                    "draw_idx": 0,
                    "method": method,
                    "seed": 0,
                    "modality": "tabular_only",
                    "outcome_type": "binary",
                    "identification_stratum": "identified",
                    "n_ctx": int(pred_rt.extra["feasibility"]["metrics"]["n_ctx"]),
                    "n_q": 4,
                    "abstained": ab_case,
                    "ate_pred": None if ab_case else float(pred_rt.ate),
                    "ate_se": None if ab_case else float(pred_rt.ate_se),
                    "ate_ci_low": None if ab_case else float(pred_rt.ate_ci_low),
                    "ate_ci_high": None if ab_case else float(pred_rt.ate_ci_high),
                    "pred_cate_sd": None if ab_case else float(np.std(pred_rt.cate)),
                    "ate_true": 0.1875,
                    "ate_err": None if ab_case else 0.0,
                    "ate_abs_err": None if ab_case else 0.0,
                    "ate_abs_err_scaled": None if ab_case else 0.0,
                    "ci_covers": None if ab_case else True,
                    "ci_width": None if ab_case else float(pred_rt.ate_ci_high - pred_rt.ate_ci_low),
                    "pehe": None if ab_case else 0.0,
                    "pehe_scaled": None if ab_case else 0.0,
                    "flat_pehe": None if ab_case else 0.1,
                    "beats_flat": None if ab_case else True,
                    "runtime_sec": 1.0,
                    "peak_vram_gib": None,
                    "input_digest": "e" * 64,
                    "prediction_sha256": art["prediction_sha256"],
                    "audit_diagnostics_sha256": art["audit_diagnostics_sha256"],
                    "prediction_bundle_sha256": art["prediction_bundle_sha256"],
                    "estimator_config": exp_cfg,
                    "code_provenance": prov_fake,
                    "mil_weight_summary": mil_sum,
                    "use_neural_text_effective": False,
                }
            )
            for dk in rse._RECORD_AUDIT_DIAG_KEYS:
                rec[dk] = adiag[dk]
            rec = {k: v for k, v in rec.items() if k in rse._ACTIVE_RECORD_EXACT_KEYS}
            if "prediction_digest_v2" in art:
                rec["prediction_digest_v2"] = art["prediction_digest_v2"]
            if "prediction_digest_v3" in art:
                rec["prediction_digest_v3"] = art["prediction_digest_v3"]

            comm_ent = rse._make_emission_commitment_entry(
                art, suite="mock_r9_ver", code_provenance=prov_fake, manifest_key="mock_key"
            )
            comm_p = cdir / "comm.jsonl"
            comm_p.write_text(json.dumps(comm_ent, sort_keys=True) + "\n", encoding="utf-8")
            comm_sha = hashlib.sha256(comm_p.read_bytes()).hexdigest()
            rse.ACTIVE_SUITE_SPECS["mock_r9_ver"] = {
                "expected_git_head": _MOCK_HEAD,
                "expected_encoder_weights_sha256": _MOCK_ENC_W,
                "expected_encoder_tokenizer_sha256": _MOCK_ENC_T,
                "manifest_key": "mock_key",
                "manifest_sha256": _MOCK_MANIFEST,
                "expected_n_draws": 1,
                "expected_mil_inner_folds": 3,
                "expected_estimator_configs": {method: exp_cfg},
                "emission_commitments": comm_p,
                "emission_commitments_sha256": comm_sha,
            }
            sp = cdir / "shard.json"
            sp.write_text(
                json.dumps(
                    {
                        "schema_version": "auditable_sealed_eval_shard_v2",
                        "plan_version": "p",
                        "suite": "mock_r9_ver",
                        "blind_sealed_status": "ACTIVE",
                        "n_draws": 1,
                        "seed": 0,
                        "mil_inner_folds": 3,
                        "wall_time_sec": 2.0,
                        "code_provenance": prov_fake,
                        "prediction_artifacts": [art],
                        "frozen_text_controls": [],
                        "records": [rec],
                    }
                ),
                encoding="utf-8",
            )
            rse.merge_sealed_shards([sp], cdir / "merged.json", predictions_dir=pdir)

        for label, pred_st in states:
            _run_merge_case(f"v3_dual_{label}", mode="v3_dual", pred_in=pred_st)
            _run_merge_case(f"v2_only_{label}", mode="v2_only", pred_in=pred_st)
            # P2-03D: Repacked dual-digest artifacts with false/invalid/omitted version MUST fail across all 5 states!
            with pytest.raises(ValueError, match="Contradictory NPZ prediction_digest_version='v2'"):
                _run_merge_case(f"decl_v2_on_dual_{label}", mode="decl_v2_on_dual", pred_in=pred_st)
            with pytest.raises(ValueError, match="Missing or invalid NPZ digest_meta_json.prediction_digest_version"):
                _run_merge_case(f"decl_invalid_{label}", mode="decl_invalid", pred_in=pred_st)
            with pytest.raises(ValueError, match="Missing or invalid NPZ digest_meta_json.prediction_digest_version"):
                _run_merge_case(f"decl_omitted_{label}", mode="decl_omitted", pred_in=pred_st)
        with pytest.raises(ValueError, match="prediction_digest_v2"):
            _run_merge_case("cross_v3_in_v2", mode="cross_v3_in_v2")
        with pytest.raises(ValueError, match="prediction_digest_v3"):
            _run_merge_case("cross_v2_in_v3", mode="cross_v2_in_v3")
    finally:
        rse.ACTIVE_FRESH_SEALED_SUITES = orig_active
        rse.ACTIVE_SUITE_SPECS.clear()
        rse.ACTIVE_SUITE_SPECS.update(orig_specs)
        rse._validate_and_sig_provenance = orig_vsig
        rse._validate_record_payload = orig_vpay


def test_audit2e_p0_01d_and_p0_02d_closures(tmp_path: Path) -> None:
    """Audit #2e P0-01D & P0-02D: Kill EVERY residual offline verification and recovery counterexample."""
    import shutil
    import types

    # --- PART A: P0-01D (unanchored receipt, unchecked job fields, timing/metadata, Gate 6 anchoring) ---
    run_dir = tmp_path / "run_p01d"
    exp_keys, comm_sha, reg_dir = _populate_mock_sealed_run(run_dir)
    rcpt_path = run_dir / mod.ONE_SHOT_CLAIM_FILENAME
    rcpt_orig = rcpt_path.read_text(encoding="utf-8")
    rcpt_sha = mod._sha256_file(rcpt_path)
    meta_path = run_dir / "run_meta.json"
    meta_orig = meta_path.read_text(encoding="utf-8")
    job_path = run_dir / "jobs" / "round9_unified" / "mock_law_s3__d0__factual.json"
    job_orig = job_path.read_text(encoding="utf-8")

    # 1. With accessible registry -> independently anchored!
    rep_anc = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        _claim_root_override=reg_dir,
    )
    assert rep_anc["one_shot_claim_verified"] is True
    assert rep_anc["one_shot_claim_independently_anchored"] is True
    assert rep_anc["one_shot_claim_sha256"] == rcpt_sha

    # 2. Remove registry access + modify receipt nonce/hostname/PID/paths WITHOUT pinned expected_claim_sha256:
    #    MUST NEVER be independently anchored (authoritative_sealed_verified MUST be False)!
    empty_reg = tmp_path / "absent_registry"
    rcpt_tampered = json.loads(rcpt_orig)
    rcpt_tampered["run_nonce"] = "f" * 32
    rcpt_tampered["hostname"] = "forged-host"
    rcpt_tampered["pid"] = 999999
    fake_reg_file = tmp_path / "forged_reg" / "fake.claim.json"
    fake_reg_file.parent.mkdir(parents=True, exist_ok=True)
    rcpt_tampered["claim_registry_path"] = str(fake_reg_file)
    rcpt_path.write_text(json.dumps(rcpt_tampered), encoding="utf-8")
    fake_reg_file.write_text(json.dumps(rcpt_tampered), encoding="utf-8")
    rep_unanc = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        _claim_root_override=empty_reg,
    )
    assert rep_unanc["one_shot_claim_independently_anchored"] is False
    assert rep_unanc["authoritative_sealed_verified"] is False
    assert "one_shot_claim_not_independently_anchored" in rep_unanc["authoritative_missing_requirements"]
    # With pinned expected_claim_sha256, tampered receipt IMMEDIATELY raises ValueError!
    with pytest.raises(ValueError, match="Pinned one-shot claim SHA-256 mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_claim_sha256=rcpt_sha,
            expected_job_keys=exp_keys,
            require_text_controls=True,
            recompute_scorecard=False,
            _claim_root_override=empty_reg,
        )
    # Restore genuine receipt: pinned expected_claim_sha256 anchors cleanly offline even without registry!
    rcpt_path.write_text(rcpt_orig, encoding="utf-8")
    rep_pin = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_claim_sha256=rcpt_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        _claim_root_override=empty_reg,
    )
    assert rep_pin["one_shot_claim_independently_anchored"] is True

    # 3. Contradictory run timing (1s timestamps vs 1e12s duration) and omitted workers/n_resumed -> REJECT!
    m_time = json.loads(meta_orig)
    m_time["calendar_wall_time_sec"] = 1e12
    meta_path.write_text(json.dumps(m_time), encoding="utf-8")
    with pytest.raises(ValueError, match="Contradictory run_meta timing"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=True,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    for req_mk in ("workers", "n_resumed"):
        m_miss = json.loads(meta_orig)
        m_miss.pop(req_mk, None)
        meta_path.write_text(json.dumps(m_miss), encoding="utf-8")
        with pytest.raises(ValueError, match=f"Missing or invalid required run_meta.{req_mk}"):
            mod.verify_sealed_run(
                run_dir,
                expected_git_head=_MOCK_HEAD,
                expected_commitments_sha256=comm_sha,
                expected_job_keys=exp_keys,
                require_text_controls=True,
                recompute_scorecard=False,
                _claim_root_override=reg_dir,
            )
    meta_path.write_text(meta_orig, encoding="utf-8")

    # 4. False job suite, false study_id, non-empty error/traceback, missing prediction_artifact -> ALL REJECT!
    for j_mut, err_pat in (
        ({"suite": "wrong_suite"}, "Job suite mismatch"),
        ({"study_id": "wrong_study"}, "Job study_id mismatch"),
        ({"error": "RuntimeError: boom"}, "Non-null job error field"),
        ({"traceback": "Traceback ..."}, "Non-null job traceback field"),
        ({"prediction_artifact": None}, "Missing required job prediction_artifact"),
    ):
        jb = json.loads(job_orig)
        jb.update(j_mut)
        job_path.write_text(json.dumps(jb), encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            mod.verify_sealed_run(
                run_dir,
                expected_git_head=_MOCK_HEAD,
                expected_commitments_sha256=comm_sha,
                expected_job_keys=exp_keys,
                require_text_controls=True,
                recompute_scorecard=False,
                _claim_root_override=reg_dir,
            )
    job_path.write_text(job_orig, encoding="utf-8")

    # 5. Unanchored / mismatched Gate 6 file -> REJECT!
    g6_p = run_dir / "gate6_probes.json"
    g6_p.write_text('{"passed": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="run_meta.gate6_probes_sha256 mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=True,
            recompute_scorecard=False,
            _claim_root_override=reg_dir,
        )
    g6_p.unlink()

    # --- PART B: P0-02D (recovery cannot recreate absent dir, lose checkpoints, adopt fresh files,
    #             accept invalid interrupted_utc, or resume after scoring_locked) ---
    prov = _mock_clean_provenance()

    # 6. Fresh acquisition against a prepopulated output_dir -> REJECT!
    reg_pre = tmp_path / "reg_prepop"
    prepop_dir = tmp_path / "prepop_out"
    prepop_dir.mkdir(parents=True)
    (prepop_dir / "stray_preexisting.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-empty / contains pre-existing artifacts"):
        mod._acquire_one_shot_execution_claim(
            prepop_dir, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_pre
        )

    # 7. Exact Astra Audit #2e recovery counterexample:
    #    Acquire claim -> persist completed job + record in external ledger -> mark interrupted ->
    #    move output dir away -> resume MUST fail WITHOUT recreating empty output_dir!
    reg_rec = tmp_path / "reg_rec"
    out_rec = tmp_path / "out_rec"
    h1 = mod._acquire_one_shot_execution_claim(
        out_rec, provenance=prov, resume_interrupted_run=False, _claim_root_override=reg_rec
    )
    try:
        j_dir = out_rec / "jobs" / "round9_unified"
        c_dir = out_rec / "commitments"
        p_dir = out_rec / "predictions"
        j_dir.mkdir(parents=True, exist_ok=True)
        c_dir.mkdir(parents=True, exist_ok=True)
        p_dir.mkdir(parents=True, exist_ok=True)
        pred_ok = _mock_pred("S3")
        sdig_ok = "c" * 64
        art_ok = mod.save_r9_prediction_npz(
            pred_ok, p_dir, suite=mod.SUITE_NAME, variant="round9_unified",
            law_id="law_rec", draw_idx=0, control_kind="factual",
            study_id="sid_rec", seed=0, study_input_digest=sdig_ok, require_v2_strict=True,
        )
        comm_ok = mod.make_emission_commitment(art_ok, suite=mod.SUITE_NAME, provenance=prov, runtime_sec=1.0)
        comm_ok["claim_id"] = h1.claim_id
        j_p = j_dir / "law_rec__d0__factual.json"
        c_p = c_dir / "round9_unified__law_rec__d0__factual.json"
        mod._durable_atomic_write_json(j_p, {"status": "ok", "claim_id": h1.claim_id, "variant": "round9_unified"})
        mod._durable_atomic_write_json(c_p, comm_ok, sanitize=False)
        led_ent = mod._record_completed_job_in_ledger(
            h1, job_path=j_p, commit_path=c_p, predictions_dir=p_dir, comm=comm_ok
        )
        mod._mark_one_shot_claim_interrupted(h1, reason="Spot preemption")
    finally:
        h1.release()

    # 7a. Invalid interrupted_utc="invalid" -> REJECT!
    claim_doc_p = reg_rec / f"{mod.SUITE_NAME}.claim.json"
    claim_valid_txt = claim_doc_p.read_text(encoding="utf-8")
    claim_bad_ts = json.loads(claim_valid_txt)
    claim_bad_ts["interrupted_utc"] = "invalid"
    claim_doc_p.write_text(json.dumps(claim_bad_ts), encoding="utf-8")
    with pytest.raises(ValueError, match="claim.interrupted_utc"):
        mod._acquire_one_shot_execution_claim(
            out_rec, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_rec
        )
    claim_doc_p.write_text(claim_valid_txt, encoding="utf-8")

    # 7b. Move out_rec away -> resume MUST fail and MUST NOT recreate out_rec!
    moved_dir = tmp_path / "out_rec_preserved"
    shutil.move(str(out_rec), str(moved_dir))
    assert not out_rec.exists()
    with pytest.raises(RuntimeError, match="does not exist or was moved"):
        mod._acquire_one_shot_execution_claim(
            out_rec, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_rec
        )
    assert not out_rec.exists()

    # 7c. Even if an empty out_rec is manually recreated -> external ledger blocks resume!
    out_rec.mkdir()
    with pytest.raises(RuntimeError, match="missing checkpoint artifact"):
        mod._acquire_one_shot_execution_claim(
            out_rec, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_rec
        )
    out_rec.rmdir()
    shutil.move(str(moved_dir), str(out_rec))

    # 7d. Worker guard: missing ledger checkpoint fails BEFORE reaching _build_r9_estimator;
    #     fresh worker (allow_resume=False) refuses pre-existing checkpoint!
    # P2-03F: Pre-import dev adjudicator BEFORE substituting fake_dgps_m into sys.modules so
    # this test passes identically when invoked in complete isolation (`-k test_audit2e...`).
    from scripts.swarm import run_r9_dev_sweep as _preloaded_dev_adj  # noqa: F401

    orig_dgps_m = sys.modules.get("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps")
    fake_dgps_m = types.ModuleType("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps")
    st_stub = FactualStudy(
        study_id="sid_rec", outcome_type="binary", modality="tabular_only",
        A_ctx=np.array([0, 1] * 4, dtype=np.int8), Y_ctx=np.array([0, 1] * 4, dtype=np.float64),
        n_q=4, X_manual_ctx=np.zeros((8, 2)), X_manual_q=np.zeros((4, 2)),
    )

    class _FakeLawW:
        law_id = "law_rec"
        def sample_draw(self, di: int) -> tuple[FactualStudy, Any]:
            return st_stub, types.SimpleNamespace(tier=mod.SUITE_NAME)

    fake_dgps_m.get_adversarial_healthcare_r9_sealed_eval_laws = lambda: (_FakeLawW(),)  # type: ignore[attr-defined]
    fake_dgps_m.R9_SEALED_NUMERIC_TEMPLATES = {}  # type: ignore[attr-defined]
    orig_build_est = mod._build_r9_estimator
    est_called = {"count": 0}

    def _sentinel_est(variant: str) -> Any:
        est_called["count"] += 1
        raise AssertionError("Estimator MUST NOT be constructed when checkpoint is invalid/fresh-existing!")

    sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps"] = fake_dgps_m
    mod._build_r9_estimator = _sentinel_est  # type: ignore[assignment]
    try:
        # Fresh worker with allow_resume=False refuses pre-existing job_path!
        with pytest.raises(RuntimeError, match="pre-existing job/commitment file"):
            mod._worker_run_sealed_estimator_job(
                {
                    "variant": "round9_unified", "law_id": "law_rec", "draw_idx": 0,
                    "control_kind": "factual", "seed": 0, "provenance": prov,
                    "job_path": str(j_p), "commit_path": str(c_p), "predictions_dir": str(p_dir),
                    "allow_resume": False, "claim_id": h1.claim_id,
                }
            )
        # Recovery worker with missing expected ledger checkpoint fails BEFORE estimator!
        with pytest.raises(RuntimeError, match="externally recorded completed checkpoint missing"):
            mod._worker_run_sealed_estimator_job(
                {
                    "variant": "round9_unified", "law_id": "law_rec", "draw_idx": 0,
                    "control_kind": "factual", "seed": 0, "provenance": prov,
                    "job_path": str(out_rec / "jobs" / "round9_unified" / "missing.json"),
                    "commit_path": str(c_p), "predictions_dir": str(p_dir),
                    "allow_resume": True, "claim_id": h1.claim_id,
                    "expected_ledger_entry": led_ent,
                }
            )
        assert est_called["count"] == 0
    finally:
        mod._build_r9_estimator = orig_build_est  # type: ignore[assignment]
        if orig_dgps_m is None:
            sys.modules.pop("benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps", None)
        else:
            sys.modules["benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps"] = orig_dgps_m

    # 7e. Valid recovery -> scoring_locked is PERMANENTLY non-resumable & immune to interrupt downgrade!
    h2 = mod._acquire_one_shot_execution_claim(
        out_rec, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_rec
    )
    try:
        mod._lock_one_shot_claim_for_scoring(h2, emission_commitments_sha256="b" * 64)
        # Interrupt handler MUST NOT downgrade scoring_locked back to interrupted!
        mod._mark_one_shot_claim_interrupted(h2, reason="crash during scorecard write")
        c_locked = json.loads(h2.claim_path.read_text(encoding="utf-8"))
        assert c_locked["status"] == "scoring_locked"
    finally:
        h2.release()
    with pytest.raises(RuntimeError, match="terminal/scoring-locked runs can NEVER be re-executed"):
        mod._acquire_one_shot_execution_claim(
            out_rec, provenance=prov, resume_interrupted_run=True, _claim_root_override=reg_rec
        )


def test_p1_01f_sealed_runner_rmst_normalized_horizon_full_arg_validate() -> None:
    """Audit #2f P1-01F: Sealed runner `_ctx_bounds_for_validate` and
    `validate_prediction_full_args` MUST use normalized RMST horizon membership
    (`t / H < 1.0 - 1e-12`) consistent with the estimator and dev runner."""
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
    from scripts.swarm import run_r9_dev_sweep as dev_adj

    est = UnifiedCausalPipelineV35.round9_unified(n_fold_jobs=1, neural_device="cpu")
    a_ctx = np.array([0, 1] * 8, dtype=np.int8)
    x_ctx = np.ones((16, 1), dtype=np.float64)
    x_q = np.ones((2, 1), dtype=np.float64)
    ev_all = np.ones(16, dtype=np.int8)

    cases: list[tuple[str, float, np.ndarray, tuple[float, float] | None]] = [
        ("h_1e-30", 1e-30, np.full(16, 0.3 * 1e-30, dtype=np.float64), (-0.5e-30, 0.5e-30)),
        ("h_1e-14", 1e-14, np.full(16, 0.3 * 1e-14, dtype=np.float64), (-0.5e-14, 0.5e-14)),
        ("h_1e-12", 1e-12, np.full(16, 0.3 * 1e-12, dtype=np.float64), (-0.5e-12, 0.5e-12)),
        ("h_1e-10", 1e-10, np.full(16, 0.3 * 1e-10, dtype=np.float64), (-0.5e-10, 0.5e-10)),
        ("h_1e-6_near_horizon_5e-13", 1e-6, np.full(16, 1e-6 - 5e-13, dtype=np.float64), None),
        ("h_1.0", 1.0, np.full(16, 0.3, dtype=np.float64), (-0.5, 0.5)),
        ("h_1000.0", 1000.0, np.full(16, 300.0, dtype=np.float64), (-500.0, 500.0)),
    ]

    for label, h_val, ev_t, expected_manski in cases:
        study = FactualStudy(
            study_id=f"p1_01f_sealed_{label}",
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=a_ctx,
            Y_ctx=ev_t.copy(),
            n_q=2,
            event_time_ctx=ev_t.copy(),
            event_indicator_ctx=ev_all.copy(),
            rmst_horizon=h_val,
            X_manual_ctx=x_ctx,
            X_manual_q=x_q,
        )
        s_lo, s_hi = mod._ctx_bounds_for_validate(study)
        d_lo, d_hi = dev_adj._ctx_bounds_for_validate(study)
        assert s_lo is not None and s_hi is not None and d_lo is not None and d_hi is not None
        assert np.array_equal(s_lo, d_lo), label
        assert np.array_equal(s_hi, d_hi), label
        assert np.array_equal(s_hi, s_lo), label

        pred = est.fit_predict(study, seed=0)
        if expected_manski is not None:
            mb = pred.extra["identification_bounds"]["manski_ate_bound"]
            assert np.isclose(float(mb[0]), expected_manski[0], rtol=1e-12, atol=0.0), label
            assert np.isclose(float(mb[1]), expected_manski[1], rtol=1e-12, atol=0.0), label

        full_arg = mod.validate_prediction_full_args(pred, study, seed=0, n_folds=5)
        assert full_arg is True, label
        dig = pred.digest(study.study_id, "round9_unified", strict=True)
        assert isinstance(dig, str) and len(dig) == 64, label

    # Non-positive / non-finite horizon MUST fail closed in both runners
    bad_study = FactualStudy(
        study_id="p1_01f_bad_h",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=np.array([0, 1], dtype=np.int8),
        Y_ctx=np.array([0.0, 0.0], dtype=np.float64),
        n_q=1,
        event_time_ctx=np.array([0.0, 0.0], dtype=np.float64),
        event_indicator_ctx=np.array([1, 1], dtype=np.int8),
        rmst_horizon=0.0,
        X_manual_ctx=np.ones((2, 1), dtype=np.float64),
        X_manual_q=np.ones((1, 1), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="RMST horizon must be finite and > 0"):
        mod._ctx_bounds_for_validate(bad_study)
    with pytest.raises(ValueError, match="RMST horizon must be finite and > 0"):
        dev_adj._ctx_bounds_for_validate(bad_study)
