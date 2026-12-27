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
    *, state: str, n_ctx: int = 8, n_q: int = 4, outcome_type: str = "binary"
) -> dict[str, Any]:
    """Build a schema-complete, JSON-clean R9 pred.extra passing strict r9_pred_digest_v2."""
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
        "riesz_ess_arm0": float(n_ctx) * 0.8,
        "riesz_ess_arm1": float(n_ctx) * 0.8,
        "riesz_balance_residual_arm0": 0.01,
        "riesz_balance_residual_arm1": 0.01,
        "riesz_sum_inv_median_dev": 0.0,
        "riesz_sum_inv_max_dev": 0.0,
        "nu_ipw": 0.0,
        "ess_ate_harmonic_diag": float(n_ctx) * 0.8,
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
        "n0": n_ctx // 2,
        "n1": n_ctx - n_ctx // 2,
        "d_manual_varying": 4,
        "effective_rank": 3.5,
        "p_eff_over_n_min": 0.5,
        "wide_screen_reduced": False,
        "global_treat_p": 0.5,
        "global_shared_conf_p": 0.5,
        "ess_arm0": float(n_ctx) * 0.4,
        "ess_arm1": float(n_ctx) * 0.4,
        "ess_ratio_arm0": 0.8,
        "ess_ratio_arm1": 0.8,
        "ess_raw_loo1_arm0": float(n_ctx) * 0.4,
        "ess_raw_loo1_arm1": float(n_ctx) * 0.4,
        "ess_raw_loo1_ratio_arm0": 0.8,
        "ess_raw_loo1_ratio_arm1": 0.8,
        "ess_rmst_arm0": None,
        "ess_rmst_arm1": None,
        "max_weight_share_arm0": 0.25,
        "max_weight_share_arm1": 0.25,
        "n_eff_cate_overlap": float(n_ctx) * 0.4,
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
    tr_metric_ok: dict[str, Any] = {
        "n_sup_tr": 20,
        "ess_rb_tr": 18.0,
        "f_ext_tr": 0.0,
        "km_g_h_tr": None,
        "has_residual_wall_tr": False,
        "global_arm_failed_tr": False,
        "n_unsup_arm_tr": 0,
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
                "stratified_ate_ci_bound": [-0.9474162797496046, 0.8419894574829963],
                "identified_set_ci_bound": [-0.9649577065775845, 0.8808314964147754],
                "ate_bound_low": -0.4,
                "ate_bound_high": 0.1,
                "bound_width_manski": 1.0,
                "bound_width_stratified": 0.5,
                "bound_width_ci": 0.8419894574829963 - (-0.9474162797496046),
                "width_reduction_vs_manski": 0.5,
                "pre_fallback_ate_bound": [-0.4, 0.1],
                "pre_fallback_arm0_bound": [0.3, 0.55],
                "pre_fallback_arm1_bound": [0.15, 0.4],
                "tier1_ub_ate_bound": None,
                "ctx_arm0_score_lo": ([0.4] * 6 + [0.0] * 2)[:n_ctx],
                "ctx_arm0_score_hi": ([0.4] * 6 + [1.0] * 2)[:n_ctx],
                "ctx_arm1_score_lo": ([0.2] * 6 + [0.0] * 2)[:n_ctx],
                "ctx_arm1_score_hi": ([0.2] * 6 + [1.0] * 2)[:n_ctx],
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
                "supported_mass_arm0": 0.75,
                "supported_mass_arm1": 0.75,
                "ctx_supported_mask_arm0": [True, True, True, True, True, True, False, False][:n_ctx],
                "ctx_supported_mask_arm1": [True, True, True, True, True, True, False, False][:n_ctx],
                "ctx_fold_ids": [i % 5 for i in range(n_ctx)],
                "fold_arm_supported_counts": [[2, 2], [1, 1], [1, 1], [1, 1], [1, 1]],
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


def _populate_mock_sealed_run(root: Path) -> tuple[set[tuple[str, str, int, str]], str]:
    """Build a complete miniature mocked sealed run directory on disk."""
    prov = _mock_clean_provenance()
    pred_dir = root / "predictions"
    jobs_root = root / "jobs"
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
            comm = mod.make_emission_commitment(art, suite=mod.SUITE_NAME, provenance=prov)
            commitments.append(comm)
            expected_keys.add((variant, law_id, d, ctrl))
            ab = bool(pred.extra.get("abstained", False))
            rec = {
                "job_key": f"{law_id}__d{d}__{ctrl}",
                "suite": mod.SUITE_NAME,
                "status": "ok",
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
    mod._atomic_write_json(
        root / "run_meta.json",
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "emission_commitments_sha256": comm_sha,
            "code_provenance": prov,
        },
    )
    return expected_keys, comm_sha


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fail_closed_without_confirm_flag(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r9_sealed_evaluation(tmp_path / "out", confirm_sealed_unseal=False)
    with pytest.raises(RuntimeError, match="confirm_sealed_unseal=True"):
        mod.run_r9_sealed_evaluation(tmp_path / "out", confirm_sealed_unseal="True")  # type: ignore[arg-type]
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
    exp_keys, comm_sha = _populate_mock_sealed_run(run_dir)

    rep = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=True,
        recompute_scorecard=False,
        write_report=True,
    )
    assert rep["authoritative_sealed_verified"] is True
    assert rep["npz_artifacts_verified"] == len(exp_keys)
    assert rep["r9_strict_v2_verified"] == 3
    assert rep["text_controls_verified"] is True
    assert (run_dir / "verification_report.json").is_file()

    # Tamper 1: wrong pinned commitments SHA
    with pytest.raises(ValueError, match="Pinned emission_commitments_sha256 mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256="f" * 64,
            expected_job_keys=exp_keys,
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
        )
    npz_file.write_bytes(npz_orig)

    # Tamper 4: dirty git_dirty=True in run_meta.json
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
        )
    meta_path.write_text(meta_orig, encoding="utf-8")

    # Tamper 5: drop frozen_text_controls entry
    tc_path = run_dir / "frozen_text_controls.json"
    tc_orig = tc_path.read_text(encoding="utf-8")
    tc_obj = json.loads(tc_orig)
    tc_obj["entries"] = []
    tc_path.write_text(json.dumps(tc_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing frozen_text_controls"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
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
    """HG9-M4-1: Independent oracle rescore checks study_input_digest, full-arg validate,
    non-ATE metrics (pehe/bin_ece/strat_bound_width), and scorecard checks."""
    run_dir = tmp_path / "sealed_oracle"
    prov = _mock_clean_provenance()
    pred_dir = run_dir / "predictions"
    jobs_root = run_dir / "jobs"

    # Build a tiny real synthetic FactualStudy (n_ctx=8, n_q=4, binary)
    a_ctx = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
    y_ctx = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    st_s3 = FactualStudy(
        study_id="r9_synth_oracle_s3",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a_ctx,
        Y_ctx=y_ctx,
        n_q=4,
        X_manual_ctx=np.zeros((8, 2), dtype=np.float64),
        X_manual_q=np.zeros((4, 2), dtype=np.float64),
        manual_feature_names=(),
    )
    sdig = st_s3.input_digest()

    # Make S3 pred valid for full-arg validate against st_s3 (manski_ate_bound matches Y_ctx/A_ctx!)
    # a0 indices [0,2,4,6] -> y=[0,0,0,1]; a1 indices [1,3,5,7] -> y=[1,1,0,1]
    # y0_lo = (1 + 0)/8 = 0.125, y0_hi = (1 + 4)/8 = 0.625
    # y1_lo = (3 + 0)/8 = 0.375, y1_hi = (3 + 4)/8 = 0.875
    # manski = [y1_lo - y0_hi, y1_hi - y0_lo] = [-0.25, 0.75]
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
            "has_ctx_notes": False,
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
            "wall_eval": None,
            "manski_ci_eval": None,
        }

    def _mock_scorer(
        cand_recs: dict[str, Any], base_recs: dict[str, Any]
    ) -> dict[str, Any]:
        pehe_c = cand_recs["mock_s3__d0__factual"]["metrics"]["pehe_scaled"]
        return {
            "gates": {
                f"gate{i}": {
                    "passed": True,
                    "checks": {"mock_pehe_ok": pehe_c < 0.5, "base_present": bool(base_recs)},
                }
                for i in range(1, 6)
            }
        }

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
        comm = mod.make_emission_commitment(art, suite=mod.SUITE_NAME, provenance=prov)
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
    mod._atomic_write_json(
        run_dir / "run_meta.json",
        {
            "schema_version": mod.SEALED_RUN_SCHEMA_VERSION,
            "suite": mod.SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "emission_commitments_sha256": comm_sha,
            "code_provenance": prov,
        },
    )

    def _provider(lid: str, di: int, ck: str) -> tuple[Any, FactualStudy, Any]:
        return lid, st_s3, None

    # 1. Clean pass with independent oracle rescore + full-arg validate
    rep = mod.verify_sealed_run(
        run_dir,
        expected_git_head=_MOCK_HEAD,
        expected_commitments_sha256=comm_sha,
        expected_job_keys=exp_keys,
        require_text_controls=False,
        recompute_scorecard=True,
        oracle_provider=_provider,
        evaluator_fn=_mock_eval,
        scorer_fn=_mock_scorer,
    )
    assert rep["authoritative_sealed_verified"] is True
    assert rep["oracle_rescore_verified"] is True
    assert rep["oracle_rescore_full_arg_count"] == 1

    # 2. Tamper a NON-ATE metric (binary_ece) inside jobs/*.json -> MUST be caught!
    j_path = jobs_root / "round9_unified" / "mock_s3__d0__factual.json"
    j_orig = j_path.read_text(encoding="utf-8")
    j_bad = json.loads(j_orig)
    j_bad["metrics"]["binary_ece"] = 0.0001
    j_path.write_text(json.dumps(j_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Oracle rescore mismatch/tamper"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=False,
            recompute_scorecard=True,
            oracle_provider=_provider,
            evaluator_fn=_mock_eval,
            scorer_fn=_mock_scorer,
        )
    j_path.write_text(j_orig, encoding="utf-8")

    # 3. Tamper scorecard_d8_strict.json gate checks dict -> MUST be caught!
    sc_path = run_dir / "scorecard_d8_strict.json"
    sc_orig = sc_path.read_text(encoding="utf-8")
    sc_bad = json.loads(sc_orig)
    sc_bad["gates"]["gate2"]["checks"]["mock_pehe_ok"] = False
    sc_path.write_text(json.dumps(sc_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="gate2.checks mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=False,
            recompute_scorecard=True,
            oracle_provider=_provider,
            evaluator_fn=_mock_eval,
            scorer_fn=_mock_scorer,
        )
    sc_path.write_text(sc_orig, encoding="utf-8")

    # 4. Oracle study_input_digest mismatch -> MUST be caught!
    st_mut = FactualStudy(
        study_id=st_s3.study_id,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=a_ctx,
        Y_ctx=1.0 - y_ctx,
        n_q=4,
        X_manual_ctx=st_s3.X_manual_ctx,
        X_manual_q=st_s3.X_manual_q,
        manual_feature_names=(),
    )
    with pytest.raises(ValueError, match="Oracle study_input_digest mismatch"):
        mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
            require_text_controls=False,
            recompute_scorecard=True,
            oracle_provider=lambda lid, di, ck: (lid, st_mut, None),
            evaluator_fn=_mock_eval,
            scorer_fn=_mock_scorer,
        )


def test_hg9_m4_2_retirement_guard_blocks_run_but_allows_verify(tmp_path: Path) -> None:
    """HG9-M4-2: Adding adv_r9_sealed to run_sealed_eval.RETIRED_CONSUMED_SEALED_SUITES
    permanently blocks execution while verify_sealed_run stays operational."""
    import types

    run_dir = tmp_path / "retired_run"
    exp_keys, comm_sha = _populate_mock_sealed_run(run_dir)
    # Verify real registry currently contains R1..R8 and NOT adv_r9_sealed
    live_retired = mod._get_retired_sealed_suites(REPO_ROOT)
    assert "adv_r8_sealed" in live_retired and mod.SUITE_NAME not in live_retired

    mod_key = "scripts.swarm.run_sealed_eval"
    had_mod = mod_key in sys.modules
    orig_mod = sys.modules.get(mod_key)
    try:
        try:
            from scripts.swarm import run_sealed_eval as shared_sealed

            orig_retired = shared_sealed.RETIRED_CONSUMED_SEALED_SUITES
            shared_sealed.RETIRED_CONSUMED_SEALED_SUITES = orig_retired | {mod.SUITE_NAME}
            restore_attr = (shared_sealed, orig_retired)
        except ImportError:
            fake_mod = types.ModuleType(mod_key)
            fake_mod.RETIRED_CONSUMED_SEALED_SUITES = live_retired | {mod.SUITE_NAME}  # type: ignore[attr-defined]
            sys.modules[mod_key] = fake_mod
            restore_attr = None

        with pytest.raises(RuntimeError, match="permanently retired"):
            mod.run_r9_sealed_evaluation(run_dir, confirm_sealed_unseal=True)
        rep = mod.verify_sealed_run(
            run_dir,
            expected_git_head=_MOCK_HEAD,
            expected_commitments_sha256=comm_sha,
            expected_job_keys=exp_keys,
        )
        assert rep["authoritative_sealed_verified"] is True
    finally:
        if restore_attr is not None:
            restore_attr[0].RETIRED_CONSUMED_SEALED_SUITES = restore_attr[1]
        elif not had_mod:
            sys.modules.pop(mod_key, None)
        else:
            sys.modules[mod_key] = orig_mod  # type: ignore[assignment]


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
    s1_a.extra["identification_bounds"]["identified_set_ci_bound"] = [-0.7, 0.5]
    s1_a.extra["identification_bounds"]["ate_bound_low"] = -0.6
    s1_a.extra["identification_bounds"]["ate_bound_high"] = 0.4
    s1_a.extra["identification_bounds"]["bound_width_ci"] = 1.2
    s1_a.extra["identification_bounds"]["pre_fallback_ate_bound"] = None
    s1_a.extra["identification_bounds"]["pre_fallback_arm0_bound"] = None
    s1_a.extra["identification_bounds"]["pre_fallback_arm1_bound"] = None
    s1_a.extra["identification_bounds"]["ctx_arm0_score_lo"] = None
    s1_a.extra["identification_bounds"]["ctx_arm0_score_hi"] = None
    s1_a.extra["identification_bounds"]["ctx_arm1_score_lo"] = None
    s1_a.extra["identification_bounds"]["ctx_arm1_score_hi"] = None
    s1_a.extra["identification_bounds"]["ctx_supported_mask_arm0"] = None
    s1_a.extra["identification_bounds"]["ctx_supported_mask_arm1"] = None
    s1_a.extra["identification_bounds"]["ctx_targ_weights_arm0"] = None
    s1_a.extra["identification_bounds"]["ctx_targ_weights_arm1"] = None
    s1_a.extra["identification_bounds"]["ctx_fold_ids"] = None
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
    s1_c.extra["identification_bounds"]["ctx_row_t_max_arm0"] = [1.0] * 6 + [0.5] * 2
    s1_c.extra["identification_bounds"]["ctx_row_t_max_arm1"] = [1.0] * 6 + [0.5] * 2
    s1_c.extra["identification_bounds"]["ctx_row_horizon_class_arm0"] = [1] * 6 + [0] * 2
    s1_c.extra["identification_bounds"]["ctx_row_horizon_class_arm1"] = [1] * 6 + [0] * 2

    s2 = _mock_pred("S2")
    s3 = _mock_pred("S3")

    for label, pred in (("S1_A", s1_a), ("S1_B", s1_b), ("S1_C", s1_c), ("S2", s2), ("S3", s3)):
        sid = f"r9_5state_{label}"
        expected_v3 = pred.digest(sid, "round9_unified", version="v3", strict=True)
        expected_v2 = pred.digest(sid, "round9_unified", version="v2", strict=True)
        art = rse.save_prediction_artifact(
            pred,
            tmp_path / "rse_preds",
            suite=mod.SUITE_NAME,
            study_id=sid,
            method="round9_unified",
            seed=0,
        )
        assert art["prediction_digest_v2"] == expected_v3
        assert art["prediction_sha256"] == expected_v3
        pred_rt, meta_rt = rse._load_prediction_from_npz(tmp_path / "rse_preds" / art["file"])
        assert meta_rt["prediction_digest_v2"] == expected_v3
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
    adversarial_healthcare_r9_dgps.py directly and passes verify_clean_frozen_provenance
    on clean frozen r9-freeze (strictly read-only metadata check; ZERO adv_r9_sealed fits)."""
    assert mod.FROZEN_ESTIMATOR_BASELINE_COMMIT == "7ee4de968727cc1a384bd422c2e7635e7781d7bb"
    prov_repo = mod.capture_r9_sealed_provenance(
        REPO_ROOT,
        include_live_manifest=True,
        frozen_estimator_commit=mod.FROZEN_ESTIMATOR_BASELINE_COMMIT,
    )
    assert prov_repo["adv_r9_sealed_manifest_sha256"] == mod.EXPECTED_MANIFEST_SHA256
    assert prov_repo["adv_r9_sealed_generator_sha256"] == mod.EXPECTED_GENERATOR_SHA256
    assert prov_repo["estimator_tree_matches_frozen"] is True

    r9_freeze = Path("/data1/ken/pcori_dev/r9-freeze")
    if (r9_freeze / ".git").exists():
        import subprocess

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
            assert ok_f is True, f"Expected clean frozen r9-freeze provenance, got: {msg_f}"
            assert msg_f == "ok"
