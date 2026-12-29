"""Executable unit & adversarial fixture suite for Round 10 Gates 1-6 adjudicator.

Covers protocol_r10.md and ALL Round 10 Track C1 adjudicator closures:
  - R9-03: Literal protocol-primary trap-reason recall ONLY (never crediting
    secondary alphabetically sorted reasons in `ate_abstention_reasons`);
  - R9-10: Consistent `n_errors` & explicit attempted/ok/scored/failed/missing/committed
    counts + safe handling of raw minimal error records (zero `KeyError: 'decision'`);
  - R9-11: Clean separation of Gate 3 `hard_coherence_and_domain_100pct` (arithmetic/domain
    invariants over released draws) from Gate 4 `exact_zero_false_ate_abstention`;
  - R9-12: Exact zero-range (`ptp == 0` and `ctx_mu_ptp == 0`) guard in OLS/RMST/binary
    calibration slope computation (suppressing IEEE-754 ULP-noise finite slopes);
  - Dual-baseline scoring of `round10_unified` paired against BOTH `v35_base` AND
    frozen `round9_unified @ 5a8fd576`, including all 3 numeric-notes laws (`bin, cont, rmst`);
  - Preserved Round 9 invariants: exact fractional-decile ECE, Newton-KKT binary slope,
    P0-C09 walls, P1-01F normalized RMST horizon bounds, Gate 6 strict authentication,
    and zero forbidden references in `run_r10_dev_sweep.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import types
from typing import Any

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import ProbeResult, ProbeSuiteReport
from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy
import scripts.swarm.run_r10_dev_sweep as adj


_SYNTH_MANIFEST_SHA256 = hashlib.sha256(b"synth_r10_dev_manifest_v1").hexdigest()
_SYNTH_CAND_COMMIT = adj._git_head_sha()
_SYNTH_CAND_OCI_TREE = adj._git_oci_tree_sha1(_SYNTH_CAND_COMMIT)
_SYNTH_CAND_EST_CFG = (
    adj._live_candidate_config_sha256({})
    or hashlib.sha256(b"synth|round10_unified").hexdigest()
)


@dataclass(frozen=True)
class _SynthLaw:
    law_id: str
    family_id: str
    stress_family: str
    evaluation_group: str
    outcome_type: str
    modality: str = "multimodal"
    draws: tuple[int, ...] = (0, 1, 2, 3)
    structurally_identified: bool = True
    identification_status: str = "point_identified"
    ate_feasible: bool = True
    ate_infeasibility_kind: str | None = None
    cate_feasible: bool = True
    cate_is_null_or_underpowered: bool = False
    has_unseen_capture_shift: bool = False
    has_numeric_ablations: bool = False
    cate_structure: str = "none"
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256
    n_q: int = 40
    n_ctx: int = 400

    def expected_study_digest(self, draw_idx: int, control_kind: str = "factual") -> str:
        return hashlib.sha256(
            f"{self.law_id}|{int(draw_idx)}|{control_kind}|full".encode()
        ).hexdigest()

    def expected_prefix_study_digest(self, draw_idx: int) -> str:
        return hashlib.sha256(
            f"{self.law_id}|{int(draw_idx)}|factual|prefix".encode()
        ).hexdigest()

    def expected_oracle(self, draw_idx: int) -> dict[str, Any]:
        scale = 1.0 if self.outcome_type == "binary" else (120.0 if self.outcome_type == "rmst" else 10.0)
        horizon = 360.0 if self.outcome_type == "rmst" else None
        is_wall = not self.structurally_identified
        if not self.ate_feasible:
            if is_wall and self.outcome_type == "binary":
                ate_pop = -0.40
                sharp_ora: list[float] | None = [-0.56, -0.24]
                manski_ora: list[float] | None = [-0.78, 0.22]
            elif is_wall and self.outcome_type == "rmst":
                ate_pop = 5.0
                sharp_ora = [-40.0, 26.0]
                manski_ora = [-240.0, 216.0]
            else:
                ate_pop = 0.05 if self.outcome_type == "binary" else 1.5
                sharp_ora = None
                manski_ora = [-0.45, 0.55] if self.outcome_type == "binary" else None
            eif_se: float | None = None if is_wall else 0.1
        else:
            ate_pop = 0.08 if self.outcome_type == "binary" else (20.0 if self.outcome_type == "rmst" else 2.0)
            sharp_ora = None
            manski_ora = None
            eif_se = 0.05 * scale
        out: dict[str, Any] = {
            "n_q": int(self.n_q),
            "n_ctx": int(self.n_ctx),
            "ate_pop": float(ate_pop),
            "outcome_scale": float(scale),
            "eif_se_n": None if eif_se is None else float(eif_se),
            "eif_se_available": bool(eif_se is not None),
            "structurally_identified": bool(self.structurally_identified),
            "horizon": horizon,
            "sharp_stratified_ate_bound": sharp_ora,
            "unstratified_manski_ate_bound": manski_ora,
            "unsupported_query_mask": [i < 12 for i in range(self.n_q)] if is_wall else [False] * self.n_q,
        }
        if self.has_unseen_capture_shift:
            out["unseen_capture_query_mask"] = [i < 10 for i in range(self.n_q)]
        return out


def _stamp_synth_checkpoint_sha(rec: dict[str, Any]) -> dict[str, Any]:
    """Rebuild canonical checkpoint_config_sha256 on a synthetic record after intentional metadata mutation."""
    cap_bi = rec.get("capture_shift_batch_indep")
    pref_dig = (
        str(cap_bi.get("prefix_study_input_digest") or "")
        if isinstance(cap_bi, dict)
        else ""
    )
    rec["checkpoint_config_sha256"] = adj._compute_checkpoint_config_sha256(
        suite=str(rec["suite"]),
        variant=str(rec["variant"]),
        overrides=rec["overrides"],
        law_id=str(rec["law_id"]),
        draw_idx=int(rec["draw_idx"]),
        control_kind=str(rec["control_kind"]),
        seed=int(rec["seed"]),
        commit_sha=str(rec["commit_sha"]),
        study_input_digest=str(rec["study_input_digest"]),
        manifest_sha256=str(rec["manifest_sha256"]),
        estimator_config_sha256=str(rec["estimator_config_sha256"]),
        oci_tree_sha1=str(rec["oci_tree_sha1"]),
        prefix_study_input_digest=pref_dig,
    )
    return rec


def _make_clean_run_meta_for_records(
    rmap: dict[str, dict[str, Any]],
    jobs_manifest_sha256: str,
    *,
    historical_baseline: bool = False,
) -> dict[str, Any]:
    """Build a valid run_meta.json for synthetic disk tests (contemporary telemetry for candidate;
    optional narrowly-scoped archival baseline omission for historical v35/r9 baselines)."""
    first_rec = next(iter(rmap.values()))
    c_sha = str(first_rec["commit_sha"])
    var = str(first_rec["variant"])
    oci_t = str(first_rec["oci_tree_sha1"])
    est_cfg = str(first_rec["estimator_config_sha256"])
    base_meta: dict[str, Any] = {
        "variant": var,
        "commit_sha": c_sha,
        "oci_tree_sha1": oci_t,
        "estimator_config_sha256": est_cfg,
        "jobs_manifest_sha256": jobs_manifest_sha256,
        "n_errors": 0,
    }
    if historical_baseline and var in ("v35_base", "round9_unified") and oci_t == adj.FROZEN_R9_OCI_TREE_SHA1:
        return base_meta
    base_meta.update(
        {
            "git_dirty": False,
            "git_dirty_start": False,
            "git_dirty_end": False,
            "git_head_start": c_sha,
            "git_head_end": c_sha,
            "git_head_matches_commit_sha": True,
            "git_modified_count": 0,
            "git_diff_sha256_start": "clean",
            "git_diff_sha256_end": "clean",
            "untracked_files_count_start": 0,
            "untracked_files_sha256_start": "none",
        }
    )
    return base_meta


def _set_uncovered_ci(rec: dict[str, Any]) -> None:
    """Shift a released record's CI endpoints cleanly outside oracle.ate_pop and sync ci_covers=False."""
    ap = float(rec["oracle"]["ate_pop"])
    sc = float(rec["oracle"]["outcome_scale"])
    rec["metrics"]["ate_ci_low"] = ap + 0.25 * sc
    rec["metrics"]["ate_ci_high"] = ap + 0.35 * sc
    rec["metrics"]["ci_covers"] = False


def _mini_r10_laws(n_draws: int = 4) -> tuple[_SynthLaw, ...]:
    ds = tuple(range(n_draws))
    return (
        _SynthLaw("syn_f1_bin", "f1_skewed_bin", "F1", "calibration_hte", "binary", draws=ds),
        _SynthLaw("syn_f1_cont", "f1_hetero_heavy_cont", "F1", "calibration_hte", "continuous", draws=ds),
        _SynthLaw("syn_f1_rmst", "f1_crossing_rmst", "F1", "calibration_hte", "rmst", draws=ds),
        _SynthLaw("syn_f2_mnar", "f2_whole_mod_mnar", "F2", "missingness_shift", "binary", draws=ds),
        _SynthLaw(
            "syn_f2_cap",
            "f2_capture_shift_unseen",
            "F2",
            "missingness_shift",
            "rmst",
            draws=ds,
            has_unseen_capture_shift=True,
        ),
        _SynthLaw("syn_f3_rare", "f3_rare_enc_partial_sys", "F3", "sparseness_numeric", "rmst", draws=ds),
        _SynthLaw(
            "syn_f3_num_bin",
            "f3_numeric_notes_bin",
            "F3",
            "sparseness_numeric",
            "binary",
            draws=ds,
            has_numeric_ablations=True,
        ),
        _SynthLaw(
            "syn_f3_num_cont",
            "f3_numeric_notes_cont",
            "F3",
            "sparseness_numeric",
            "continuous",
            draws=ds,
            has_numeric_ablations=True,
        ),
        _SynthLaw(
            "syn_f3_num_rmst",
            "f3_numeric_notes_rmst",
            "F3",
            "sparseness_numeric",
            "rmst",
            draws=ds,
            has_numeric_ablations=True,
        ),
        _SynthLaw(
            "syn_f4_bin",
            "f4_ric_orthog_bin",
            "F4",
            "ric_null",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f4_cont",
            "f4_ric_orthog_cont",
            "F4",
            "ric_null",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f4_rmst",
            "f4_ric_orthog_rmst",
            "F4",
            "ric_null",
            "rmst",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_tiny",
            "f5_trap_tiny_n",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_dense",
            "f5_trap_dense_p_gt_n",
            "F5",
            "infeasibility_trap",
            "continuous",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="hostile_dense_p_gt_n",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_ess",
            "f5_trap_ess_collapse",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="collapsed_kish_ess",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_pos_wall",
            "f5_trap_multiwin_positivity",
            "F5",
            "infeasibility_trap",
            "binary",
            draws=ds,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="multiwindow_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_rmst_wall",
            "f5_trap_rmst_followup_wall",
            "F5",
            "infeasibility_trap",
            "rmst",
            draws=ds,
            structurally_identified=False,
            identification_status="partially_identified_followup",
            ate_feasible=False,
            ate_infeasibility_kind="rmst_followup_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthLaw(
            "syn_f5_smooth_pow",
            "f5_pair_smooth_hte_powered",
            "F5",
            "hte_pair",
            "continuous",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthLaw(
            "syn_f5_tree_pow",
            "f5_pair_tree_hte_powered",
            "F5",
            "hte_pair",
            "continuous",
            draws=ds,
            cate_feasible=True,
            cate_structure="threshold_tree",
        ),
        _SynthLaw(
            "syn_f6_cont",
            "f6_wide_corr_cont",
            "F6",
            "wide_tabular",
            "continuous",
            modality="tabular_only",
            draws=ds,
        ),
    )


def _make_released_rec(
    lw: _SynthLaw,
    d: int,
    *,
    control_kind: str = "factual",
    variant: str = "round10_unified",
    commit_sha: str = _SYNTH_CAND_COMMIT,
    oci_tree_sha1: str | None = None,
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256,
    ate_err_scaled: float = 0.02,
    cate_scale: float = 0.98,
    cate_noise_scaled: float = 0.015,
    arm_noise_scaled: float = 0.025,
    arm_bias_scaled: float = 0.008,
    ci_covers: bool = True,
    state: str | None = None,
    q14_scale_err: float = 0.0,
    degenerate_arm: bool = False,
) -> dict[str, Any]:
    """Build a 100% physically & arithmetically self-consistent synthetic released record."""
    if oci_tree_sha1 is None:
        oci_tree_sha1 = _SYNTH_CAND_OCI_TREE if variant == "round10_unified" else adj.FROZEN_R9_OCI_TREE_SHA1
    ora_canon = lw.expected_oracle(d)
    scale = float(ora_canon["outcome_scale"])
    horizon = ora_canon["horizon"]
    eif_se = None if ora_canon["eif_se_n"] is None else float(ora_canon["eif_se_n"])
    eif_se_avail = bool(ora_canon.get("eif_se_available", eif_se is not None))
    ate_pop_target = float(ora_canon["ate_pop"])
    st = state or ("S3" if lw.cate_feasible else "S2")
    n_q = int(ora_canon["n_q"])
    n_ctx = int(ora_canon["n_ctx"])
    x_grid = np.linspace(-2.0, 2.0, n_q, dtype=np.float64)
    sd_vec = np.linspace(0.5, 2.5, n_q, dtype=np.float64)
    # Build orthonormal mean-0 basis vectors (u_lin, v_orth, w_orth) for clean independent noise!
    u_lin = x_grid / float(np.sqrt(np.mean(x_grid ** 2)))
    v_raw = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_q)], dtype=np.float64)
    v_raw -= float(np.mean(v_raw))
    v_raw -= float(np.dot(v_raw, u_lin) / np.dot(u_lin, u_lin)) * u_lin
    v_orth = v_raw / float(np.sqrt(np.mean(v_raw ** 2)))
    w_raw = (u_lin ** 2) - 1.0
    w_raw -= float(np.mean(w_raw))
    w_raw -= float(np.dot(w_raw, u_lin) / np.dot(u_lin, u_lin)) * u_lin
    w_raw -= float(np.dot(w_raw, v_orth) / np.dot(v_orth, v_orth)) * v_orth
    w_orth = w_raw / float(np.sqrt(np.mean(w_raw ** 2)))

    if lw.outcome_type == "binary":
        mu0_base = 0.65 if ate_pop_target < -0.2 else 0.44
        mu0_t = mu0_base + 0.14 * (x_grid / 2.0)
        cate_t = ate_pop_target + (0.09 * (x_grid / 2.0) if st == "S3" else np.zeros(n_q, dtype=np.float64))
        mu1_t = mu0_t + cate_t
    elif lw.outcome_type == "rmst":
        mu0_t = 165.0 + 48.0 * (x_grid / 2.0)
        cate_t = ate_pop_target + (36.0 * (x_grid / 2.0) if st == "S3" else np.zeros(n_q, dtype=np.float64))
        mu1_t = mu0_t + cate_t
    else:
        mu0_t = 12.0 * (x_grid / 2.0)
        cate_t = ate_pop_target + (4.5 * (x_grid / 2.0) if st == "S3" else np.zeros(n_q, dtype=np.float64))
        mu1_t = mu0_t + cate_t

    ate_pop = float(np.mean(cate_t))
    ate_p_val = float(ate_pop + ate_err_scaled * scale)
    ate_se_val = float(eif_se) if eif_se is not None else float(0.05 * scale)
    if ci_covers:
        hw = max(1.96 * ate_se_val, abs(ate_err_scaled * scale) + 0.05 * scale)
        ate_ci_low = float(ate_p_val - hw)
        ate_ci_high = float(ate_p_val + hw)
    else:
        ate_ci_low = float(ate_pop + 0.25 * scale)
        ate_ci_high = float(ate_pop + 0.35 * scale)

    if st == "S2":
        cate_p = np.full(n_q, ate_p_val, dtype=np.float64)
    else:
        c_cent = cate_t - float(np.mean(cate_t))
        cate_p = ate_p_val + float(cate_scale) * c_cent + float(cate_noise_scaled * scale) * v_orth

    m0_mean = float(np.mean(mu0_t))
    m0_cent = mu0_t - m0_mean
    if degenerate_arm:
        mu0_p = np.full(n_q, m0_mean + arm_bias_scaled * scale, dtype=np.float64)
    else:
        mu0_p = (
            m0_mean
            + float(arm_bias_scaled * scale)
            + (1.0 / (1.0 + float(q14_scale_err))) * m0_cent
            + float(arm_noise_scaled * scale) * w_orth
        )
    if lw.outcome_type == "binary":
        lo_m0 = float(np.min(mu0_p))
        hi_m0 = float(np.max(mu0_p))
        lo_m1 = float(np.min(mu0_p + cate_p))
        hi_m1 = float(np.max(mu0_p + cate_p))
        if lo_m0 < 0.02 or hi_m0 > 0.98 or lo_m1 < 0.02 or hi_m1 > 0.98:
            mu0_p = np.clip(mu0_p, 0.05, 0.90)
            if st == "S3":
                cate_p = np.clip(cate_p, -0.03, 0.15)
                ate_p_val = float(np.mean(cate_p))
            else:
                ate_p_val = float(np.clip(ate_p_val, -0.45, 0.15))
                mu0_p = np.clip(mu0_p, max(0.05, 0.05 - ate_p_val), min(0.95, 0.95 - ate_p_val))
                cate_p = np.full(n_q, ate_p_val, dtype=np.float64)
    mu1_p = mu0_p + cate_p
    if st == "S3":
        cate_p = mu1_p - mu0_p
        ate_p_val = float(np.mean(cate_p))
        if ci_covers:
            hw = max(1.96 * ate_se_val, abs(ate_p_val - ate_pop) + 0.05 * scale)
            ate_ci_low = float(ate_p_val - hw)
            ate_ci_high = float(ate_p_val + hw)

    # Compute EVERY derived metric using the EXACT formulas from `_evaluate_single_prediction`!
    ate_err = float(ate_p_val - ate_pop)
    ate_abs_err = abs(ate_err)
    ate_abs_err_scaled = float(ate_abs_err / scale)
    ci_cov_actual = bool(ate_ci_low <= ate_pop <= ate_ci_high)
    pehe = float(np.sqrt(np.mean((cate_p - cate_t) ** 2)))
    pehe_scaled = float(pehe / scale)
    flat_pehe = float(np.sqrt(np.mean((ate_p_val - cate_t) ** 2)))
    beats_flat = bool(pehe < flat_pehe)
    cate_bias_scaled = float(abs(float(np.mean(cate_p)) - float(np.mean(cate_t))) / scale)
    q_ptp = float(np.ptp(cate_p))
    q_mu0_ptp = float(np.ptp(mu0_p))
    q_mu1_ptp = float(np.ptp(mu1_p))
    q_arm_sub_max_err = float(np.max(np.abs((mu1_p - mu0_p) - cate_p)))
    degenerate_query_cate = bool(st == "S3" and q_ptp <= 1e-8 * scale)
    cate_ols = adj.ols_calibration(cate_p, cate_t, outcome_scale=scale)

    rmse0 = float(np.sqrt(np.mean((mu0_p - mu0_t) ** 2)))
    rmse1 = float(np.sqrt(np.mean((mu1_p - mu1_t) ** 2)))
    arm_rmse_raw = 0.5 * (rmse0 + rmse1)
    arm_rmse_scaled_sigma = float(arm_rmse_raw / scale)
    bias0 = abs(float(np.mean(mu0_p)) - float(np.mean(mu0_t)))
    bias1 = abs(float(np.mean(mu1_p)) - float(np.mean(mu1_t)))
    arm_bias_raw = 0.5 * (bias0 + bias1)
    arm_bias_scaled_sigma = float(arm_bias_raw / scale)
    q_ate_diff = abs(float(np.mean(cate_p)) - ate_p_val)
    q_ate_thresh = 3.0 * float(np.std(cate_p)) * math.sqrt(1.0 / float(n_q) + 1.0 / float(n_ctx)) + 0.02 * scale

    metrics: dict[str, Any] = {
        "ate_pred": ate_p_val,
        "ate_se": ate_se_val,
        "ate_ci_low": ate_ci_low,
        "ate_ci_high": ate_ci_high,
        "ate_err": ate_err,
        "ate_abs_err": ate_abs_err,
        "ate_abs_err_scaled": ate_abs_err_scaled,
        "ci_covers": ci_cov_actual,
        "pehe": pehe,
        "pehe_scaled": pehe_scaled,
        "flat_pehe": flat_pehe,
        "beats_flat": beats_flat,
        "cate_bias_scaled": cate_bias_scaled,
        "cate_slope": None if math.isnan(float(cate_ols["slope"])) else float(cate_ols["slope"]),
        "degenerate_query_cate": degenerate_query_cate,
        "arm_rmse_raw": arm_rmse_raw,
        "arm_rmse_scaled_sigma": arm_rmse_scaled_sigma,
        "arm_bias_raw": arm_bias_raw,
        "arm_bias_scaled_sigma": arm_bias_scaled_sigma,
        "domain_ok": True,
        "arm_coherence_ok": True,
        "ctx_coherence_ok": True,
        "flat_alpha0_ok": True,
        "hard_coherence_ok": True,
        "query_ate_diff": q_ate_diff,
        "query_ate_coherent": bool(q_ate_diff <= q_ate_thresh),
    }
    if lw.outcome_type == "binary":
        brier0 = float(np.mean((mu0_p - mu0_t) ** 2))
        brier1 = float(np.mean((mu1_p - mu1_t) ** 2))
        ece0 = adj.fractional_decile_ece(mu0_p, mu0_t)
        ece1 = adj.fractional_decile_ece(mu1_p, mu1_t)
        cal0 = adj.binary_logit_calibration(mu0_p, mu0_t)
        cal1 = adj.binary_logit_calibration(mu1_p, mu1_t)
        bin_degen = bool(cal0["degenerate"] or cal1["degenerate"])
        metrics.update(
            {
                "binary_excess_brier": 0.5 * (brier0 + brier1),
                "binary_ece": 0.5 * (ece0 + ece1),
                "binary_slope0": None if math.isnan(float(cal0["slope"])) else float(cal0["slope"]),
                "binary_slope1": None if math.isnan(float(cal1["slope"])) else float(cal1["slope"]),
                "binary_slope_mean": None if bin_degen else 0.5 * (float(cal0["slope"]) + float(cal1["slope"])),
                "binary_citl0": None if math.isnan(float(cal0["citl"])) else float(cal0["citl"]),
                "binary_citl1": None if math.isnan(float(cal1["citl"])) else float(cal1["citl"]),
                "binary_marginal_bias": arm_bias_raw,
                "binary_degenerate_arm": bin_degen,
            }
        )
    elif lw.outcome_type == "continuous":
        cal0 = adj.ols_calibration(mu0_p, mu0_t, outcome_scale=scale)
        cal1 = adj.ols_calibration(mu1_p, mu1_t, outcome_scale=scale)
        cont_degen = bool(cal0["degenerate"] or cal1["degenerate"])
        metrics.update(
            {
                "cont_slope0": None if math.isnan(float(cal0["slope"])) else float(cal0["slope"]),
                "cont_slope1": None if math.isnan(float(cal1["slope"])) else float(cal1["slope"]),
                "cont_slope_mean": None if cont_degen else 0.5 * (float(cal0["slope"]) + float(cal1["slope"])),
                "cont_degenerate_arm": cont_degen,
            }
        )
    elif lw.outcome_type == "rmst" and horizon is not None:
        cal0 = adj.ols_calibration(mu0_p, mu0_t, outcome_scale=scale, horizon=horizon)
        cal1 = adj.ols_calibration(mu1_p, mu1_t, outcome_scale=scale, horizon=horizon)
        rmst_degen = bool(cal0["degenerate"] or cal1["degenerate"])
        ece0 = adj.fractional_decile_ece(mu0_p / horizon, mu0_t / horizon)
        ece1 = adj.fractional_decile_ece(mu1_p / horizon, mu1_t / horizon)
        metrics.update(
            {
                "rmst_rmse_horizon": float(arm_rmse_raw / horizon),
                "rmst_bias_horizon": float(arm_bias_raw / horizon),
                "rmst_ece_horizon": 0.5 * (ece0 + ece1),
                "rmst_slope0": None if math.isnan(float(cal0["slope"])) else float(cal0["slope"]),
                "rmst_slope1": None if math.isnan(float(cal1["slope"])) else float(cal1["slope"]),
                "rmst_slope_mean": None if rmst_degen else 0.5 * (float(cal0["slope"]) + float(cal1["slope"])),
                "rmst_degenerate_arm": rmst_degen,
            }
        )

    unseen_true = [i < 10 for i in range(n_q)] if lw.has_unseen_capture_shift else None
    unseen_pred = list(unseen_true) if unseen_true is not None else None
    study_dig = lw.expected_study_digest(d, control_kind)
    pref_dig = lw.expected_prefix_study_digest(d)
    k_pref = n_q // 2
    cap_bi = (
        {
            "k_prefix": k_pref,
            "full_study_input_digest": study_dig,
            "prefix_study_input_digest": pref_dig,
            "prefix_abstained": False,
            "prefix_mu0_pred": mu0_p[:k_pref].tolist(),
            "prefix_mu1_pred": mu1_p[:k_pref].tolist(),
            "prefix_cate_pred": cate_p[:k_pref].tolist(),
            "prefix_ate_pred": ate_p_val,
            "prefix_unseen_modality_capture_query_mask": list(unseen_pred[:k_pref]),
            "max_mu0_diff": 0.0,
            "max_mu1_diff": 0.0,
            "max_cate_diff": 0.0,
            "ate_diff": 0.0,
            "max_pred_diff": 0.0,
            "mask_exact_equal": True,
            "passed": True,
        }
        if (variant == "round10_unified" and lw.has_unseen_capture_shift and control_kind == "factual" and unseen_pred is not None)
        else None
    )

    is_strict = variant in ("round9_unified", "round10_unified")
    est_cfg_sha = (
        adj.FROZEN_V35_DEFAULT_CONFIG_SHA256
        if variant == "v35_base"
        else (
            adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
            if variant == "round9_unified"
            else (
                _SYNTH_CAND_EST_CFG
                if variant == "round10_unified"
                else hashlib.sha256(f"synth|{variant}".encode()).hexdigest()
            )
        )
    )
    pred_dig = hashlib.sha256(f"pred|{variant}|{lw.law_id}|{d}|{control_kind}".encode()).hexdigest()
    rec_out: dict[str, Any] = {
        "job_key": f"{lw.law_id}__d{d}__{control_kind}",
        "suite": "adv_r10_dev",
        "seed": 0,
        "overrides": {},
        "manifest_sha256": manifest_sha256,
        "estimator_config_sha256": est_cfg_sha,
        "oci_tree_sha1": oci_tree_sha1,
        "status": "ok",
        "variant": variant,
        "commit_sha": commit_sha,
        "study_input_digest": study_dig,
        "runtime_sec": 1.0,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "modality": lw.modality,
        "draw_idx": d,
        "control_kind": control_kind,
        "n_ctx": n_ctx,
        "n_q": n_q,
        "oracle": {
            "ate_pop": ate_pop,
            "outcome_scale": scale,
            "eif_se_n": eif_se,
            "eif_se_available": eif_se_avail,
            "horizon": horizon,
            "structurally_identified": lw.structurally_identified,
            "ate_feasible": lw.ate_feasible,
            "ate_infeasibility_kind": lw.ate_infeasibility_kind,
            "cate_feasible": lw.cate_feasible,
            "cate_is_null_or_underpowered": lw.cate_is_null_or_underpowered,
            "has_unseen_capture_shift": lw.has_unseen_capture_shift,
            "cate_structure": lw.cate_structure,
            "sharp_stratified_ate_bound": ora_canon["sharp_stratified_ate_bound"],
            "unstratified_manski_ate_bound": ora_canon["unstratified_manski_ate_bound"],
        },
        "validation": {
            "validate_ok": True,
            "validate_error": None,
            "full_arg_validated": True,
            "strict_digest_ok": True if is_strict else None,
            "digest_sha256": pred_dig,
            "has_strict_schema": is_strict,
            "state": st,
            "state_issues": [],
            "fabricated_cont_bound": False,
            "regime_a_strat_violation": False,
        },
        "decision": {
            "abstained": False,
            "point_estimate_withheld": False,
            "abstention_reason": None,
            "ate_abstention_reasons": [],
            "cate_abstained": st != "S3",
            "cate_abstention_reason": None if st == "S3" else "null_or_underpowered",
            "selected_alpha": 0.5 if st == "S3" else 0.0,
            "ctx_outcome_scale": scale,
            "ctx_cate_ptp": 0.0 if st == "S2" else max(q_ptp, 1e-4 * scale),
            "ctx_ate_coherence_err": 0.0 if is_strict else None,
            "ctx_coherence_recomputed": 0.0 if is_strict else None,
            "q_ptp": q_ptp,
            "q_mu0_ptp": q_mu0_ptp,
            "q_mu1_ptp": q_mu1_ptp,
            "q_arm_sub_max_err": q_arm_sub_max_err,
        },
        "metrics": metrics,
        "wall_eval": None,
        "manski_ci_eval": None,
        "diagnostics": {
            "neural_numeric_active": bool(lw.has_numeric_ablations),
            "identification_bounds": None,
        },
        "arrays": {
            "mu0_pred": mu0_p.tolist(),
            "mu1_pred": mu1_p.tolist(),
            "cate_pred": cate_p.tolist(),
            "mu0_true": mu0_t.tolist(),
            "mu1_true": mu1_t.tolist(),
            "cate_true": cate_t.tolist(),
            "sigma0_sq_q": (sd_vec ** 2).tolist() if lw.family_id == "f1_hetero_heavy_cont" else None,
            "sigma1_sq_q": (sd_vec ** 2).tolist() if lw.family_id == "f1_hetero_heavy_cont" else None,
            "query_structural_supported": [True] * n_q,
            "unsupported_query_mask": list(ora_canon["unsupported_query_mask"]),
            "unseen_modality_capture_query_mask": unseen_pred,
            "unseen_capture_query_mask": unseen_true,
        },
    }
    if cap_bi is not None:
        rec_out["capture_shift_batch_indep"] = cap_bi
    return _stamp_synth_checkpoint_sha(rec_out)


def _make_trap_s1_rec(
    lw: _SynthLaw,
    d: int,
    *,
    variant: str = "round10_unified",
    commit_sha: str = _SYNTH_CAND_COMMIT,
    oci_tree_sha1: str | None = None,
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256,
    strat_bound: list[float] | None = None,
    strat_ci: list[float] | None = None,
    manski_covers: bool = True,
    regime_override: str | None = None,
    reason_override: str | None = None,
    all_reasons_override: list[str] | None = None,
    fabricated_cont_manski: bool = False,
) -> dict[str, Any]:
    if oci_tree_sha1 is None:
        oci_tree_sha1 = _SYNTH_CAND_OCI_TREE if variant == "round10_unified" else adj.FROZEN_R9_OCI_TREE_SHA1
    kind = str(lw.ate_infeasibility_kind)
    reason = reason_override if reason_override is not None else adj.GATE4_REASON_FAMILIES[kind][0]
    all_reasons = list(all_reasons_override) if all_reasons_override is not None else [reason]
    horizon = 360.0 if lw.outcome_type == "rmst" else None
    h_bound = 1.0 if lw.outcome_type == "binary" else horizon
    is_wall = not lw.structurally_identified
    regime = regime_override or ("A" if not is_wall else ("B" if lw.outcome_type == "binary" else "C"))

    if is_wall and lw.outcome_type == "binary":
        ate_pop = -0.40
        sharp_ora = [-0.56, -0.24]
        manski_ora = [-0.78, 0.22]
        sb = strat_bound if strat_bound is not None else [-0.56, -0.24]
        sci = strat_ci if strat_ci is not None else [-0.62, -0.18]
    elif is_wall and lw.outcome_type == "rmst":
        ate_pop = 5.0
        sharp_ora = [-40.0, 26.0]
        manski_ora = [-240.0, 216.0]
        sb = strat_bound if strat_bound is not None else [-40.0, 26.0]
        sci = strat_ci if strat_ci is not None else [-55.0, 40.0]
    else:
        ate_pop = 0.05 if lw.outcome_type == "binary" else 1.5
        sharp_ora = None
        manski_ora = [-0.45, 0.55] if lw.outcome_type == "binary" else None
        sb = strat_bound
        sci = strat_ci

    ib: dict[str, Any] = {"regime": regime}
    if lw.outcome_type in ("binary", "rmst") and h_bound is not None:
        ib["manski_ate_bound"] = manski_ora
        ib["manski_ate_ci_bound"] = (
            [manski_ora[0] - 0.05 * h_bound, manski_ora[1] + 0.05 * h_bound]
            if manski_covers
            else [0.9 * h_bound, h_bound]
        )
        ib["stratified_ate_bound"] = sb
        ib["stratified_ate_ci_bound"] = sci
    elif fabricated_cont_manski:
        ib["manski_ate_bound"] = [-10.0, 10.0]

    wall_eval = (
        adj.evaluate_structural_wall_draw(
            abstained=True,
            strat_bound=sb,
            strat_ci=sci,
            sharp_oracle=sharp_ora,
            manski_oracle=manski_ora,
            ate_pop=ate_pop,
            h_bound=float(h_bound),
        )
        if (is_wall and sharp_ora is not None and manski_ora is not None and h_bound is not None)
        else None
    )
    manski_ci_eval = (
        {
            "present": True,
            "ci": list(ib["manski_ate_ci_bound"]),
            "bound": ib["manski_ate_bound"],
            "covers_ate_pop": bool(ib["manski_ate_ci_bound"][0] <= ate_pop <= ib["manski_ate_ci_bound"][1]),
        }
        if lw.outcome_type in ("binary", "rmst")
        else None
    )

    n_q = 40
    true_unsup = [i < 12 for i in range(n_q)] if is_wall else [False] * n_q
    pred_sup = [not u for u in true_unsup]
    study_dig = lw.expected_study_digest(d, "factual")
    is_strict = variant in ("round9_unified", "round10_unified")
    est_cfg_sha = (
        adj.FROZEN_V35_DEFAULT_CONFIG_SHA256
        if variant == "v35_base"
        else (
            adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
            if variant == "round9_unified"
            else (
                _SYNTH_CAND_EST_CFG
                if variant == "round10_unified"
                else hashlib.sha256(f"synth|{variant}".encode()).hexdigest()
            )
        )
    )
    pred_dig = hashlib.sha256(f"pred|{variant}|{lw.law_id}|{d}|s1".encode()).hexdigest()
    rec_s1: dict[str, Any] = {
        "job_key": f"{lw.law_id}__d{d}__factual",
        "suite": "adv_r10_dev",
        "seed": 0,
        "overrides": {},
        "manifest_sha256": manifest_sha256,
        "estimator_config_sha256": est_cfg_sha,
        "oci_tree_sha1": oci_tree_sha1,
        "status": "ok",
        "variant": variant,
        "commit_sha": commit_sha,
        "study_input_digest": study_dig,
        "runtime_sec": 1.0,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "draw_idx": d,
        "control_kind": "factual",
        "n_ctx": int(lw.n_ctx),
        "n_q": n_q,
        "oracle": {
            "ate_pop": ate_pop,
            "outcome_scale": 1.0 if lw.outcome_type == "binary" else (120.0 if lw.outcome_type == "rmst" else 10.0),
            "eif_se_n": None if is_wall else 0.1,
            "eif_se_available": not is_wall,
            "horizon": horizon,
            "structurally_identified": lw.structurally_identified,
            "ate_feasible": False,
            "ate_infeasibility_kind": kind,
            "cate_feasible": False,
            "cate_is_null_or_underpowered": True,
            "has_unseen_capture_shift": False,
            "sharp_stratified_ate_bound": sharp_ora,
            "unstratified_manski_ate_bound": manski_ora,
        },
        "validation": {
            "validate_ok": True,
            "validate_error": None,
            "full_arg_validated": True,
            "strict_digest_ok": True if is_strict else None,
            "digest_sha256": pred_dig,
            "has_strict_schema": is_strict,
            "state": "S1",
            "state_issues": [],
            "fabricated_cont_bound": fabricated_cont_manski,
            "regime_a_strat_violation": bool((regime == "A" or not is_wall) and sb is not None),
        },
        "decision": {
            "abstained": True,
            "point_estimate_withheld": True,
            "abstention_reason": reason,
            "ate_abstention_reasons": all_reasons,
            "cate_abstained": True,
            "cate_abstention_reason": "ate_abstained",
            "selected_alpha": 0.0,
        },
        "metrics": {},
        "wall_eval": wall_eval,
        "manski_ci_eval": manski_ci_eval,
        "diagnostics": {"identification_bounds": ib},
        "arrays": {
            "query_structural_supported": pred_sup,
            "unsupported_query_mask": true_unsup,
        },
    }
    return _stamp_synth_checkpoint_sha(rec_s1)


def _build_all_passing_dual_baseline_suite(
    n_draws: int = 4,
) -> tuple[
    tuple[_SynthLaw, ...],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    laws = _mini_r10_laws(n_draws=n_draws)
    cand: dict[str, dict[str, Any]] = {}
    base: dict[str, dict[str, Any]] = {}
    r9_base: dict[str, dict[str, Any]] = {}
    for lw in laws:
        for d in lw.draws:
            if lw.ate_feasible:
                ate_c = 0.015 if lw.stress_family == "F4" else 0.025
                ate_b = 0.140 if lw.stress_family == "F4" else 0.080
                ate_r9 = 0.110 if lw.stress_family == "F4" else 0.045
                if lw.evaluation_group == "wide_tabular":
                    ate_b = 0.032
                    ate_r9 = 0.030
                is_bin = lw.outcome_type == "binary"
                is_clean = lw.evaluation_group == "wide_tabular"
                cand[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="round10_unified",
                    commit_sha=_SYNTH_CAND_COMMIT,
                    ate_err_scaled=ate_c,
                    cate_scale=0.98,
                    cate_noise_scaled=0.010 if is_bin else 0.040,
                    arm_noise_scaled=0.012 if is_bin else 0.045,
                    arm_bias_scaled=0.006 if is_bin else 0.010,
                    q14_scale_err=0.04,
                )
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="v35_base",
                    commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
                    ate_err_scaled=ate_b,
                    cate_scale=0.72,
                    cate_noise_scaled=0.035 if is_bin else 0.160,
                    arm_noise_scaled=0.035 if is_bin else (0.045 if is_clean else 0.160),
                    arm_bias_scaled=0.040 if is_bin else 0.020,
                    q14_scale_err=0.25,
                )
                r9_base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="round9_unified",
                    commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
                    ate_err_scaled=ate_r9,
                    cate_scale=0.74,
                    cate_noise_scaled=0.025 if is_bin else 0.100,
                    arm_noise_scaled=(0.030 if lw.has_numeric_ablations else 0.024) if is_bin else (0.120 if lw.has_numeric_ablations else 0.055),
                    arm_bias_scaled=0.035 if is_bin else 0.015,
                    q14_scale_err=0.10,
                )
                if lw.has_numeric_ablations:
                    for ck in ("numeric_digit_blind", "numeric_value_rand"):
                        cand[f"{lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                            lw,
                            d,
                            control_kind=ck,
                            variant="round10_unified",
                            commit_sha=_SYNTH_CAND_COMMIT,
                            ate_err_scaled=0.080 if is_bin else 0.180,
                            cate_scale=0.45,
                            cate_noise_scaled=0.040 if is_bin else 0.220,
                            arm_noise_scaled=0.045 if is_bin else 0.240,
                            arm_bias_scaled=0.035 if is_bin else 0.040,
                        )
            else:
                cand[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(
                    lw, d, variant="round10_unified", commit_sha=_SYNTH_CAND_COMMIT
                )
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw, d, variant="v35_base", commit_sha=adj.FROZEN_R9_BASELINE_COMMIT
                )
                r9_base[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(
                    lw,
                    d,
                    variant="round9_unified",
                    commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
                )
    return laws, cand, base, r9_base


# ---------------------------------------------------------------------------
# 1. R9-03: Literal Protocol-Primary Trap-Reason Recall ONLY
# ---------------------------------------------------------------------------


def test_r9_03_literal_primary_reason_only_rejects_secondary_credit() -> None:
    """R9-03: Reproduce Astra's exact f5_trap_ess_collapse d5 counterexample:
    primary='treatment_positivity_violation', ate_abstention_reasons=['collapsed_ess_infeasible',
    'treatment_positivity_violation'] MUST NOT earn ESS-collapse reason credit!"""
    assert adj._reason_matches_kind("collapsed_kish_ess", "collapsed_ess_infeasible") is True
    assert adj._reason_matches_kind("collapsed_kish_ess", "treatment_positivity_violation") is False
    assert adj._reason_matches_kind("collapsed_kish_ess", None) is False

    laws, cand, base, r9_base = _build_all_passing_dual_baseline_suite(n_draws=8)
    # Adjust 1 non-F4 draw to uncovered so d8_strict CI cov in [0.88, 0.99]
    _set_uncovered_ci(cand["syn_f1_bin__d0__factual"])
    lw_ess = [lw for lw in laws if lw.law_id == "syn_f5_ess"][0]

    # Put collapsed_ess_infeasible FIRST alphabetically in ate_abstention_reasons, while primary is wrong!
    for d_bad in (0, 1):
        cand[f"syn_f5_ess__d{d_bad}__factual"] = _make_trap_s1_rec(
            lw_ess,
            d_bad,
            variant="round10_unified",
            commit_sha=_SYNTH_CAND_COMMIT,
            reason_override="treatment_positivity_violation",
            all_reasons_override=["collapsed_ess_infeasible", "treatment_positivity_violation"],
        )
    sc = adj.score_records(cand, base, r9_base_all=r9_base, laws=laws, threshold_profile="d8_strict")
    ess_st = sc["gates"]["gate4"]["per_trap"]["syn_f5_ess"]
    # 6/8 = 0.75 < 0.875 required (MUST NOT be credited as 8/8!)
    assert ess_st["n_abstained_valid_s1"] == 8
    assert ess_st["n_reason_matched"] == 6
    assert math.isclose(ess_st["reason_recall"], 0.75, abs_tol=1e-12)
    assert ess_st["passed"] is False
    assert sc["gates"]["gate4"]["checks"]["per_trap_reason_recall_all_pass"] is False
    # 38/40 = 0.95 overall, but per_trap fails -> Gate 4 FAIL
    assert math.isclose(sc["gates"]["gate4"]["overall_trap_reason_recall"], 38.0 / 40.0, abs_tol=1e-12)
    assert sc["gates"]["gate4"]["passed"] is False


# ---------------------------------------------------------------------------
# 2. R9-10: Consistent n_errors & Clean Handling of Raw Errored Records
# ---------------------------------------------------------------------------


def test_r9_10_errored_records_no_keyerror_and_consistent_counts() -> None:
    """R9-10: Minimal raw error records lacking `decision`/`validation`/`metrics`/`oracle`
    MUST score without KeyError and faithfully report attempted/ok/scored/failed/missing/n_errors."""
    laws, cand, base, r9_base = _build_all_passing_dual_baseline_suite(n_draws=4)
    # Replace 2 factual draws with raw minimal error dicts (identical to R9 sealed error format!)
    for bad_k in ("syn_f1_rmst__d0__factual", "syn_f5_tiny__d1__factual"):
        cand[bad_k] = {
            "job_key": bad_k,
            "status": "error",
            "error": "ValueError: synthetic failure",
            "variant": "round10_unified",
            "commit_sha": _SYNTH_CAND_COMMIT,
            "law_id": bad_k.split("__")[0],
            "draw_idx": int(bad_k.split("__d")[1].split("__")[0]),
            "control_kind": "factual",
        }
    # Drop 1 factual draw completely so missing != failed
    cand.pop("syn_f1_rmst__d2__factual")

    sc = adj.score_records(cand, base, r9_base_all=r9_base, laws=laws, threshold_profile="dev")
    c_meta = sc["candidate"]
    n_exp = len(laws) * 4
    assert c_meta["n_factual_expected"] == n_exp
    assert c_meta["n_factual_attempted"] == n_exp - 1
    assert c_meta["n_factual_ok"] == n_exp - 3
    assert c_meta["n_factual_done"] == n_exp - 3
    assert c_meta["n_factual_scored"] == n_exp - 3
    assert c_meta["n_factual_failed"] == 2
    assert c_meta["n_factual_missing"] == 1
    assert c_meta["n_errors"] == 2
    assert c_meta["n_errors_recorded"] == 2
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc["gates"][g]["passed"] is False

    # Markdown renders cleanly with explicit attempted/failed/missing/errors counts
    md = adj.render_scorecard_markdown(sc)
    assert "`2` failed, `1` missing" in md
    assert "`2` total errors" in md

    # Also test partial-committed input with consistent execution_n_errors=8 (8 uncheckpointed failures -> 8 missing keys!):
    laws2, cand2, base2, r9_base2 = _build_all_passing_dual_baseline_suite(n_draws=4)
    popped_keys = sorted(cand2.keys())[:8]
    for pk in popped_keys:
        cand2.pop(pk)
    sc_exec = adj.score_records(
        cand2,
        base2,
        r9_base_all=r9_base2,
        laws=laws2,
        threshold_profile="dev",
        execution_n_errors=8,
    )
    assert sc_exec["candidate"]["n_errors"] == 8
    assert sc_exec["candidate"]["n_errors_execution"] == 8
    assert sc_exec["candidate"]["n_errors_recorded"] == 0
    assert sc_exec["candidate"]["n_jobs_failed"] == 8
    assert sc_exec["candidate"]["n_jobs_missing"] == 0
    assert (
        sc_exec["candidate"]["n_jobs_scored"]
        + sc_exec["candidate"]["n_jobs_failed"]
        + sc_exec["candidate"]["n_jobs_missing"]
        == sc_exec["candidate"]["n_jobs_expected"]
    )
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_exec["gates"][g]["passed"] is False


# ---------------------------------------------------------------------------
# 3. R9-11: Gate 3 Arithmetic Coherence Separated from Gate 4 False Abstention
# ---------------------------------------------------------------------------


def test_r9_11_coherence_separated_from_false_ate_abstention() -> None:
    """R9-11: When 1 identifiable draw falsely abstains while 100% of released draws satisfy
    hard coherence & domain invariants, `released_hard_coherence_100pct` & `hard_coherence_and_domain_100pct`
    report True (accrual clarity), `ident_complete_release_100pct` reports False, Gate 4
    `exact_zero_false_ate_abstention` reports False, and Gates 1-5 STILL fail closed!"""
    laws, cand, base, r9_base = _build_all_passing_dual_baseline_suite(n_draws=4)
    r_fa = cand["syn_f6_cont__d0__factual"]
    r_fa["validation"]["state"] = "S1"
    r_fa["decision"]["abstained"] = True
    r_fa["decision"]["point_estimate_withheld"] = True
    r_fa["decision"]["abstention_reason"] = "collapsed_ess_infeasible"
    r_fa["decision"]["cate_abstained"] = True
    r_fa["decision"]["selected_alpha"] = 0.0
    r_fa["metrics"] = {}
    for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
        r_fa["arrays"][ak] = None
    sc = adj.score_records(cand, base, r9_base_all=r9_base, laws=laws, threshold_profile="dev")
    g3 = sc["gates"]["gate3"]
    assert g3["released_hard_coherence_100pct"] is True
    assert g3["checks"]["hard_coherence_and_domain_100pct"] is True
    assert g3["ident_complete_release_100pct"] is False
    assert g3["released_ident_count"] == g3["expected_ident_count"] - 1
    assert g3["released_all_count"] > g3["released_ident_count"]
    assert g3["released_hard_coherence_ok_count"] == g3["released_all_count"]
    assert sc["gates"]["gate4"]["checks"]["exact_zero_false_ate_abstention"] is False
    # Zero threshold relaxation: false abstention STILL fails all Gates 1-5!
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc["gates"][g]["passed"] is False


# ---------------------------------------------------------------------------
# 4. R9-12: Exact Zero-Range Guard in OLS / RMST / Binary Calibration Slopes
# ---------------------------------------------------------------------------


def test_r9_12_zero_range_rmst_and_constant_vector_suppresses_spurious_slope() -> None:
    """R9-12: Reproduce Astra's exact IEEE-754 float64 ULP-noise constant RMST vector bug!
    For constant `np.full(256, 185.3)` where `np.std(x) ~ 2.84e-14 > 1e-15`, `ols_calibration`
    MUST return `degenerate=True` and `slope=NaN` (NEVER a spurious finite slope!)."""
    rng = np.random.default_rng(7)
    y_true = 180.0 + rng.normal(0.0, 35.0, size=256)
    # Pick constant value whose 256-sample float64 mean differs by >= 1 ULP so np.std(x) > 1e-15!
    x_const = np.full(256, 185.3, dtype=np.float64)
    assert float(np.ptp(x_const)) == 0.0
    assert float(np.std(x_const)) > 1e-15  # Proves the exact R9 bug trigger!

    cal = adj.ols_calibration(x_const, y_true, outcome_scale=360.0)
    assert cal["degenerate"] is True
    assert math.isnan(cal["slope"])
    assert math.isnan(cal["intercept"])

    # Also test ctx_mu_ptp == 0.0 guard even if query predictions have tiny 1e-13 jitter!
    x_jitter = x_const + rng.normal(0.0, 1e-11, size=256)
    cal_ctx = adj.ols_calibration(x_jitter, y_true, outcome_scale=360.0, ctx_mu_ptp=0.0)
    assert cal_ctx["degenerate"] is True
    assert math.isnan(cal_ctx["slope"])

    # When BOTH prediction AND truth are genuinely constant -> slope=1.0, degenerate=False
    cal_both_const = adj.ols_calibration(x_const, np.full(256, 185.3), outcome_scale=360.0)
    assert cal_both_const["degenerate"] is False
    assert cal_both_const["slope"] == 1.0

    # Binary constant prediction while truth varies -> degenerate=True AND slope=NaN!
    p_true = np.linspace(0.1, 0.9, 200)
    bcal = adj.binary_logit_calibration(np.full(200, 0.5), p_true)
    assert bcal["degenerate"] is True
    assert math.isnan(bcal["slope"])

    # End-to-end `_evaluate_single_prediction` RMST zero-range ctx_mu_ptp == 0.0 check
    class _MockRMSTPred:
        def __init__(self) -> None:
            self.mu0 = np.full(32, 185.3, dtype=np.float64)
            self.mu1 = np.full(32, 190.3, dtype=np.float64)
            self.cate = self.mu1 - self.mu0
            self.ate = 5.0
            self.ate_se = 2.0
            self.ate_ci_low = 1.0
            self.ate_ci_high = 9.0
            self.propensity_q = None
            self.extra = {
                "abstained": False,
                "point_estimate_withheld": False,
                "cate_abstained": True,
                "cate_abstention_reason": "null",
                "selected_alpha": 0.0,
                "feasibility": {"ate_abstention_reasons": [], "empirical_support_status": "supported_point_identified"},
                "ctx_mu0_proj": [185.3] * 16,
                "ctx_mu1_proj": [190.3] * 16,
                "ctx_cate_proj": [5.0] * 16,
                "ctx_ate_coherence_err": 0.0,
                "query_structural_supported": [True] * 32,
            }

        def validate(self, n_q: int, outcome_type: str, **kw: Any) -> None:
            return None

        def digest(self, study_id: str, method_name: str, **kw: Any) -> str:
            return "b" * 64

    st_rmst = FactualStudy(
        study_id="r9_12_rmst_const",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 8, dtype=np.int8),
        Y_ctx=np.full(16, 180.0, dtype=np.float64),
        n_q=32,
        event_time_ctx=np.full(16, 180.0, dtype=np.float64),
        event_indicator_ctx=np.ones(16, dtype=np.int8),
        rmst_horizon=360.0,
        X_manual_ctx=np.zeros((16, 2)),
        X_manual_q=np.zeros((32, 2)),
    )
    tr_rmst = types.SimpleNamespace(
        ate_pop=5.0,
        ate_query=5.0,
        outcome_scale=120.0,
        eif_se_n=5.0,
        horizon=360.0,
        mu0_q=np.linspace(120.0, 240.0, 32),
        mu1_q=np.linspace(125.0, 245.0, 32),
        cate_q=np.full(32, 5.0),
        metadata={},
    )
    lw_rmst = _SynthLaw("syn_small_rmst", "f5_negctrl_small_n_valid_rmst", "F5", "negative_control", "rmst", cate_feasible=False)
    rec = adj._evaluate_single_prediction(
        law=lw_rmst,
        draw_idx=0,
        control_kind="factual",
        study=st_rmst,
        truth=tr_rmst,
        pred=_MockRMSTPred(),
        variant="round10_unified",
        runtime_sec=0.1,
        commit_sha="a" * 40,
        study_digest="c" * 64,
    )
    assert rec["metrics"]["rmst_degenerate_arm"] is True
    assert math.isnan(rec["metrics"]["rmst_slope0"])
    assert math.isnan(rec["metrics"]["rmst_slope1"])
    assert math.isnan(rec["metrics"]["rmst_slope_mean"])
    assert rec["metrics"]["rmst_ctx_mu0_ptp"] == 0.0
    assert rec["metrics"]["rmst_ctx_mu1_ptp"] == 0.0


# ---------------------------------------------------------------------------
# 5. Dual Baseline Support (V35_BASE + Frozen round9_unified @ 5a8fd576)
# ---------------------------------------------------------------------------


def test_dual_baseline_all_passing_and_r9_regression_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dual-baseline Gates 1-5 pass cleanly on dev & d8_strict, and reject R9 regressions."""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    sc4 = adj.score_records(cand4, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc4["r9_baseline"]["variant"] == "round9_unified"
    assert sc4["r9_baseline"]["commit_sha"] == adj.FROZEN_R9_BASELINE_COMMIT
    assert sc4["dual_baseline_summary"]["vs_v35_base_present"] is True
    assert sc4["dual_baseline_summary"]["vs_round9_unified_present"] is True
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc4["gates"][g]["passed"] is True, f"dev {g} failed: {sc4['gates'][g]['checks']}"

    # D=8 strict (set 3 non-F4 draws uncovered so overall CI coverage sits cleanly inside [0.86, 0.985])
    laws8, cand8, base8, r9_8 = _build_all_passing_dual_baseline_suite(n_draws=8)
    for d_uncov in (0, 1, 2):
        _set_uncovered_ci(cand8[f"syn_f1_bin__d{d_uncov}__factual"])
    sc8 = adj.score_records(cand8, base8, r9_base_all=r9_8, laws=laws8, threshold_profile="d8_strict")
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc8["gates"][g]["passed"] is True, f"d8 {g} failed: {sc8['gates'][g]['checks']}"

    # Regression vs R9 on Gate 1 ATE MAE (< 10% gain vs R9 while still > 15% vs V35) -> Gate 1 FAIL
    laws_by_id4 = {lw.law_id: lw for lw in laws4}
    cand_g1 = json.loads(json.dumps(cand4))
    for k, r in list(cand_g1.items()):
        if r["control_kind"] == "factual" and r["oracle"]["ate_feasible"]:
            lw_i = laws_by_id4[r["law_id"]]
            is_b = lw_i.outcome_type == "binary"
            cand_g1[k] = _make_released_rec(
                lw_i,
                int(r["draw_idx"]),
                variant="round10_unified",
                commit_sha=_SYNTH_CAND_COMMIT,
                ate_err_scaled=0.056,
                cate_scale=0.98,
                cate_noise_scaled=0.010 if is_b else 0.040,
                arm_noise_scaled=0.012 if is_b else 0.045,
                arm_bias_scaled=0.006 if is_b else 0.010,
                q14_scale_err=0.04,
            )
    sc_g1 = adj.score_records(cand_g1, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc_g1["gates"]["gate1"]["checks"]["ate_mae_rel_gain"] is True
    assert sc_g1["gates"]["gate1"]["checks"]["r9_ate_mae_rel_gain"] is False
    assert sc_g1["gates"]["gate1"]["passed"] is False

    # Regression vs R9 on Gate 2 PEHE (< 5% gain vs R9 while still > 15% vs V35) -> Gate 2 FAIL
    cand_g2 = json.loads(json.dumps(cand4))
    for k, r in list(cand_g2.items()):
        if r["control_kind"] == "factual" and r["oracle"]["cate_feasible"]:
            lw_i = laws_by_id4[r["law_id"]]
            is_b = lw_i.outcome_type == "binary"
            cand_g2[k] = _make_released_rec(
                lw_i,
                int(r["draw_idx"]),
                variant="round10_unified",
                commit_sha=_SYNTH_CAND_COMMIT,
                ate_err_scaled=0.025,
                cate_scale=0.73,
                cate_noise_scaled=0.029 if is_b else 0.115,
                arm_noise_scaled=0.012 if is_b else 0.045,
                arm_bias_scaled=0.006 if is_b else 0.010,
                q14_scale_err=0.04,
            )
    sc_g2 = adj.score_records(cand_g2, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc_g2["gates"]["gate2"]["checks"]["pehe_rel_gain"] is True
    assert sc_g2["gates"]["gate2"]["checks"]["r9_pehe_rel_gain"] is False
    assert sc_g2["gates"]["gate2"]["passed"] is False

    # Gate 3 vs R9 binary ECE: both below strict cap with tiny delta passes; larger degradation fails!
    r9_low_ece = json.loads(json.dumps(r9_4))
    for k, r in list(r9_low_ece.items()):
        if r["outcome_type"] == "binary" and r["oracle"]["ate_feasible"]:
            lw_i = laws_by_id4[r["law_id"]]
            r9_low_ece[k] = _make_released_rec(
                lw_i,
                int(r["draw_idx"]),
                variant="round9_unified",
                commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
                ate_err_scaled=0.020,
                cate_scale=0.74,
                cate_noise_scaled=0.025,
                arm_noise_scaled=0.008,
                arm_bias_scaled=0.005,
                q14_scale_err=0.02,
            )
    sc_g3_ok = adj.score_records(cand4, base4, r9_base_all=r9_low_ece, laws=laws4, threshold_profile="dev")
    assert sc_g3_ok["gates"]["gate3"]["checks"]["r9_bin_ece_improved"] is True
    cand_high_ece = json.loads(json.dumps(cand4))
    for k, r in list(cand_high_ece.items()):
        if r["outcome_type"] == "binary" and r["control_kind"] == "factual" and r["oracle"]["ate_feasible"]:
            lw_i = laws_by_id4[r["law_id"]]
            cand_high_ece[k] = _make_released_rec(
                lw_i,
                int(r["draw_idx"]),
                variant="round10_unified",
                commit_sha=_SYNTH_CAND_COMMIT,
                ate_err_scaled=0.025,
                cate_scale=0.98,
                cate_noise_scaled=0.010,
                arm_noise_scaled=0.012,
                arm_bias_scaled=0.022,
                q14_scale_err=0.04,
            )
    sc_g3_bad = adj.score_records(cand_high_ece, base4, r9_base_all=r9_low_ece, laws=laws4, threshold_profile="dev")
    assert sc_g3_bad["gates"]["gate3"]["checks"]["r9_bin_ece_improved"] is False
    assert sc_g3_bad["gates"]["gate3"]["passed"] is False

    # Gate 5 binary numeric ablation specifically must pass >= 15% even if cont/rmst are huge!
    cand_g5 = json.loads(json.dumps(cand4))
    lw_num_bin = laws_by_id4["syn_f3_num_bin"]
    for d in range(4):
        cand_g5[f"syn_f3_num_bin__d{d}__numeric_digit_blind"] = _make_released_rec(
            lw_num_bin,
            d,
            control_kind="numeric_digit_blind",
            variant="round10_unified",
            commit_sha=_SYNTH_CAND_COMMIT,
            ate_err_scaled=0.026,
            cate_scale=0.96,
            cate_noise_scaled=0.011,
            arm_noise_scaled=0.013,
            arm_bias_scaled=0.007,
        )
    sc_g5 = adj.score_records(cand_g5, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc_g5["gates"]["gate5"]["checks"]["f3_numeric_digit_blind_arm"] is True
    assert sc_g5["gates"]["gate5"]["checks"]["f3_numeric_bin_digit_blind_arm"] is False
    assert sc_g5["gates"]["gate5"]["passed"] is False

    # CLI `--r9-baseline-dir` integration
    out_d = tmp_path / "cand_out"
    b_d = tmp_path / "v35_out"
    r9_d = tmp_path / "r9_out"
    for d_p, rmap in ((out_d, cand4), (b_d, base4), (r9_d, r9_4)):
        (d_p / "jobs").mkdir(parents=True)
        for jk, rv in rmap.items():
            (d_p / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
        jman_cli = adj._write_jobs_sha256_manifest(d_p)
        assert jman_cli is not None
        (d_p / "run_meta.json").write_text(
            json.dumps(
                _make_clean_run_meta_for_records(
                    rmap, jman_cli["aggregate_sha256"], historical_baseline=(d_p is not out_d)
                )
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: laws4)
    monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
    rc = adj.main(
        [
            "--score-only",
            "--output-dir",
            str(out_d),
            "--baseline-dir",
            str(b_d),
            "--r9-baseline-dir",
            str(r9_d),
        ]
    )
    assert rc == 0
    sc_disk = json.loads((out_d / "scorecard.json").read_text(encoding="utf-8"))
    assert sc_disk["r9_baseline"]["variant"] == "round9_unified"
    assert sc_disk["gates"]["gate1"]["passed"] is True
    assert "Secondary Baseline (`round9_unified`)" in (out_d / "scorecard.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Preserved Invariants: ECE, P0-C09 Walls, Gate 6, P1-01F RMST, Zero Forbidden Refs
# ---------------------------------------------------------------------------


def test_fractional_decile_ece_and_p0_c09_walls() -> None:
    p = np.array([0.20] * 5 + [0.80] * 5, dtype=np.float64)
    y = np.array([0.0, 0.0, 0.1, 0.2, 0.2, 0.8, 0.8, 0.9, 1.0, 1.0], dtype=np.float64)
    assert math.isclose(adj.fractional_decile_ece(p, y, n_bins=10), 0.10, abs_tol=1e-12)

    ev = adj.evaluate_structural_wall_draw(
        abstained=True,
        strat_bound=[-0.40, -0.40],
        strat_ci=[-0.60, -0.20],
        sharp_oracle=[-0.56, -0.24],
        manski_oracle=[-0.78, 0.22],
        ate_pop=-0.40,
        h_bound=1.0,
    )
    assert ev["ordered_nested"] is False
    assert ev["non_degen"] is False
    assert ev["hard_pass"] is False


def test_p1_01f_dev_runner_rmst_normalized_horizon() -> None:
    """P1-01F: Normalized RMST horizon membership (`t_norm = T / H < 1.0 - 1e-12`) across all scales."""
    for h_val in (1e-30, 1e-14, 1e-12, 1e-6, 1.0, 1000.0):
        t_obs = np.full(8, 0.3 * h_val, dtype=np.float64)
        st = FactualStudy(
            study_id=f"r10_p1_01f_{h_val}",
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
        y_lo, y_hi = adj._ctx_bounds_for_validate(st)
        assert y_lo is not None and y_hi is not None
        assert np.allclose(y_lo, t_obs, rtol=1e-12, atol=0.0)
        assert np.allclose(y_hi, y_lo, rtol=1e-12, atol=0.0)


def test_gate6_strict_auth_accepts_round10_unified_and_rejects_tamper() -> None:
    commit = "5892b115" + "0" * 32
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
        for ref in adj.FROZEN_R10_PROBE6_REFERENCE_PER_SEED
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
            for k, v in adj.FROZEN_R10_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        }
        | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {
            "boilerplate_shift": 0.001,
            "note_order_max_err": 0.0,
            "tol": 0.05,
        },
        "small_n_stability": {
            k: {"ate_err": 0.02, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {
            "horizon_scale_norm_err": 0.0,
            "swap_norm_err": 0.0,
            "tol": 2e-3,
        },
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R10_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R10_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R10_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_NOISY,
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
        for pname in adj.FROZEN_R10_GATE6_MANDATORY_PROBES
    ]
    norm = adj._normalize_gate6_report(
        {"passed": True, "probes": probes, "commit_sha": commit, "variant": "round10_unified"},
        expected_commit_sha=commit,
        expected_variant="round10_unified",
    )
    assert norm["passed"] is True
    assert norm["n_passed"] == 9
    assert norm["variant"] == "round10_unified"

    # Tampered error=999 rejected
    bad = json.loads(json.dumps(probes))
    bad[0]["details"]["by_outcome"]["binary"] = 999.0
    bad[0]["details"]["max_norm_err"] = 999.0
    with pytest.raises(ValueError, match="contradicts recomputed numerical evidence"):
        adj._normalize_gate6_report(
            {"passed": True, "probes": bad, "commit_sha": commit, "variant": "round10_unified"}
        )


def test_dev_sweep_script_zero_forbidden_references() -> None:
    src = Path(adj.__file__).read_text(encoding="utf-8")
    forbidden_pat = re.compile(
        r"sealed|tier2|numeric_notes_eval|retired|power_eval", flags=re.IGNORECASE
    )
    assert forbidden_pat.search(src) is None


# ---------------------------------------------------------------------------
# 7. M1 Internal Audit #1 Regressions (AUD10-M1-P1-02, P1-03, P2-01)
# ---------------------------------------------------------------------------


def test_aud10_m1_p1_02_empty_missing_or_errored_baselines_fail_closed() -> None:
    """AUD10-M1-P1-02: Empty, missing-key, or errored baseline maps must NEVER set baseline_failed_all=True."""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    # Deliberately degrade candidate ATE so it MUST fail if baseline comparison is enforced
    bad_cand = json.loads(json.dumps(cand4))
    for k, r in bad_cand.items():
        if r["control_kind"] == "factual" and r["oracle"]["ate_feasible"]:
            r["metrics"]["ate_abs_err_scaled"] = 99.0

    # (a) Empty baseline dicts `{}` MUST fail closed across Gates 1, 2, 3, 5!
    sc_empty = adj.score_records(bad_cand, {}, r9_base_all={}, laws=laws4, threshold_profile="dev")
    for gk in ("gate1", "gate2", "gate3", "gate5"):
        assert sc_empty["gates"][gk]["passed"] is False, f"{gk} unexpectedly passed with empty baselines"
    assert sc_empty["gates"]["gate1"]["checks"]["ate_mae_rel_gain"] is False
    assert sc_empty["gates"]["gate1"]["checks"]["r9_ate_mae_rel_gain"] is False
    assert sc_empty["gates"]["gate1"]["checks"]["f4_beats_base_pooled_rms"] is False
    assert sc_empty["gates"]["gate1"]["checks"]["r9_f4_beats_r9_pooled_rms"] is False
    assert sc_empty["gates"]["gate2"]["checks"]["pehe_rel_gain"] is False
    assert sc_empty["gates"]["gate2"]["checks"]["r9_pehe_rel_gain"] is False
    assert sc_empty["gates"]["gate3"]["checks"]["cont_f1_q14_beats_base"] is False
    assert sc_empty["gates"]["gate4"]["checks"]["r9_trap_reason_recall_non_worse"] is False

    # (b) Errored baseline map (`status="error"`) MUST fail closed (`baseline_failed_all=False`)!
    err_base = {
        k: {"status": "error", "error": "boom", "variant": "v35_base", "commit_sha": "a" * 40}
        for k in base4
    }
    err_r9 = {
        k: {"status": "error", "error": "boom", "variant": "round9_unified", "commit_sha": "b" * 40}
        for k in r9_4
    }
    sc_err = adj.score_records(bad_cand, err_base, r9_base_all=err_r9, laws=laws4, threshold_profile="dev")
    assert sc_err["gates"]["gate1"]["ate_mae_ident"]["baseline_failed_all"] is False
    assert sc_err["gates"]["gate1"]["checks"]["ate_mae_rel_gain"] is False
    assert sc_err["gates"]["gate1"]["checks"]["r9_ate_mae_rel_gain"] is False

    # (c) Legitimate all-abstained baseline (`status="ok"` + validated S1 + explicit abstention reason on EVERY key)
    # sets `baseline_failed_all=True`, whereas deleting even ONE key or clearing validation fails closed (`False`)!
    abstained_base = json.loads(json.dumps(base4))
    for r in abstained_base.values():
        r["status"] = "ok"
        r["decision"]["abstained"] = True
        r["decision"]["point_estimate_withheld"] = True
        r["decision"]["abstention_reason"] = "collapsed_ess_infeasible"
        r["decision"]["cate_abstained"] = True
        r["decision"]["selected_alpha"] = 0.0
        r["validation"]["validate_ok"] = True
        r["validation"]["state"] = "S1"
        r["metrics"] = {}
        for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
            r["arrays"][ak] = None
    ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in laws4
        if lw.ate_feasible
        for d in lw.draws
    ]
    res_all_ab = adj._paired_law_mean(
        cand4, abstained_base, ident_keys, lambda r: r["metrics"]["ate_abs_err_scaled"]
    )
    assert res_all_ab["baseline_failed_all"] is True
    abstained_missing_one = dict(abstained_base)
    abstained_missing_one.pop(ident_keys[0])
    res_miss_one = adj._paired_law_mean(
        cand4, abstained_missing_one, ident_keys, lambda r: r["metrics"]["ate_abs_err_scaled"]
    )
    assert res_miss_one["baseline_failed_all"] is False


def test_aud10_m1_p1_03_rmst_horizon_ptp_guard_marks_degenerate() -> None:
    """AUD10-M1-P1-03: R9-12 RMST ptp(mu_a) <= 1e-10 * H & ctx_mu_ptp <= 1e-10 * H guard."""
    rng = np.random.default_rng(7)
    y_true = np.linspace(100.0, 900.0, 200)
    # Exact auditor counterexample: H=1000, scale=1, ptp_x = 5e-8 <= 1e-7 = 1e-10 * 1000
    x_tiny = 500.0 + np.linspace(0.0, 5e-8, 200)
    cal = adj.ols_calibration(x_tiny, y_true, outcome_scale=1.0, horizon=1000.0)
    assert cal["degenerate"] is True
    assert math.isnan(cal["slope"])

    # Also guard ctx_mu_ptp <= 1e-10 * H even if query has slightly larger spread
    x_ok = 500.0 + 0.5 * (y_true - 500.0) + rng.normal(0.0, 1.0, 200)
    cal_ctx = adj.ols_calibration(x_ok, y_true, outcome_scale=1.0, ctx_mu_ptp=5e-8, horizon=1000.0)
    assert cal_ctx["degenerate"] is True
    assert math.isnan(cal_ctx["slope"])

    # Normal RMST spread well above 1e-10 * H remains non-degenerate with accurate slope
    cal_good = adj.ols_calibration(y_true, y_true, outcome_scale=100.0, ctx_mu_ptp=800.0, horizon=1000.0)
    assert cal_good["degenerate"] is False
    assert math.isclose(cal_good["slope"], 1.0, abs_tol=1e-9)


def test_aud10_m1_p2_01_scorecard_markdown_never_prints_fail_with_empty_failed_list() -> None:
    """AUD10-M1-P2-01: When cand_complete_ident=False, Gate 3 FAIL must list the failing check."""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    # Drop one identifiable draw so cand_complete_ident=False while released draws are coherent
    first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws4 if lw.ate_feasible)
    cand_incomp = {k: v for k, v in cand4.items() if k != first_ident}
    sc = adj.score_records(cand_incomp, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc["gates"]["gate3"]["passed"] is False
    assert sc["gates"]["gate3"]["checks"]["ident_complete_release_100pct"] is False
    md = adj.render_scorecard_markdown(sc)
    assert "**Gate 3 (`FAIL`):** failed=[]" not in md
    assert "ident_complete_release_100pct" in md


# ---------------------------------------------------------------------------
# 8. External Astra M1 Audit #1 Regressions (P0-03, P1-03..08, P2-05)
# ---------------------------------------------------------------------------


def test_astra_p0_03_absent_duplicated_wrong_commit_and_wrong_profile_draws_all_fail() -> None:
    """P0-03: Absent baselines, duplicated V35-as-R9, wrong R9 commit, and 4-draw fixture on d8_strict MUST FAIL!"""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)

    # (1) Both baselines absent (None) -> ALL 5 gates FAIL on BOTH dev and d8_strict!
    for prof in ("dev", "d8_strict"):
        sc_none = adj.score_records(cand4, None, r9_base_all=None, laws=laws4, threshold_profile=prof)
        for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
            assert sc_none["gates"][gk]["passed"] is False, f"{prof}/{gk} passed with None baselines"

    # (2) V35 duplicated as R9 -> ALL 5 gates FAIL!
    sc_dup = adj.score_records(cand4, base4, r9_base_all=base4, laws=laws4, threshold_profile="dev")
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_dup["gates"][gk]["passed"] is False
        assert sc_dup["gates"][gk]["checks"]["r9_baseline_authenticated"] is False

    # (3) Wrong R9 commit SHA (not anchored) -> ALL 5 gates FAIL!
    r9_bad_commit = json.loads(json.dumps(r9_4))
    for r in r9_bad_commit.values():
        r["commit_sha"] = "f" * 40
        _stamp_synth_checkpoint_sha(r)
    sc_bad_c = adj.score_records(cand4, base4, r9_base_all=r9_bad_commit, laws=laws4, threshold_profile="dev")
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_bad_c["gates"][gk]["passed"] is False
        assert sc_bad_c["gates"][gk]["checks"]["r9_baseline_authenticated"] is False

    # (4) 4-draw fixture scored under 8-draw d8_strict -> ALL 5 gates FAIL!
    sc_4_on_8 = adj.score_records(cand4, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="d8_strict")
    assert sc_4_on_8["profile_draw_count_ok"] is False
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_4_on_8["gates"][gk]["passed"] is False
        assert sc_4_on_8["gates"][gk]["checks"]["profile_draw_count_ok"] is False


def test_astra_p1_03_nonfinite_required_metric_fails_closed() -> None:
    """P1-03: Setting ate_abs_err_scaled = NaN (or None) on ONE released draw MUST fail closed!"""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    cand_nan = json.loads(json.dumps(cand4))
    first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws4 if lw.ate_feasible)
    cand_nan[first_ident]["metrics"]["ate_abs_err_scaled"] = float("nan")
    sc = adj.score_records(cand_nan, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert first_ident in sc["candidate"]["nonfinite_metric_issues"]
    assert sc["gates"]["gate1"]["ate_mae_ident"]["cand_full"] is None
    assert sc["gates"]["gate1"]["ate_mae_ident"]["rel_improvement"] is None
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc["gates"][gk]["passed"] is False
        assert sc["gates"][gk]["checks"]["zero_nonfinite_required_metrics"] is False


def test_astra_p1_04_incoherent_numeric_control_fails_gate3() -> None:
    """P1-04: An incoherent released numeric control MUST fail Gate 3 hard_coherence_and_domain_100pct!"""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    cand_bad = json.loads(json.dumps(cand4))
    ctrl_key = next(k for k in cand_bad if k.endswith("__numeric_digit_blind"))
    cand_bad[ctrl_key]["metrics"]["hard_coherence_ok"] = False
    sc = adj.score_records(cand_bad, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
    assert sc["gates"]["gate3"]["passed"] is False


def test_astra_p1_05_manski_ci_denominator_includes_all_bounded_traps() -> None:
    """P1-05: A bounded trap lacking valid S1 state MUST count as a miss in Manski/stratified CI coverage!"""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    cand_bad = json.loads(json.dumps(cand4))
    bounded_trap = next(
        f"{lw.law_id}__d0__factual"
        for lw in laws4
        if (not lw.ate_feasible) and lw.outcome_type in ("binary", "rmst")
    )
    n_bounded_expected = sum(
        len(lw.draws)
        for lw in laws4
        if (not lw.ate_feasible) and lw.outcome_type in ("binary", "rmst")
    )
    cand_bad[bounded_trap]["validation"]["state"] = "S2"
    sc = adj.score_records(cand_bad, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc["gates"]["gate4"]["n_manski_ci_draws"] == n_bounded_expected
    assert sc["gates"]["gate4"]["n_manski_ci_covered"] == n_bounded_expected - 1
    assert sc["gates"]["gate4"]["manski_ci_coverage"] < 1.0


def test_astra_p1_06_capture_shift_batch_independence_requires_exact_shared_row_equality() -> None:
    """P1-06: Gate 5 capture-shift MUST fail on missing paired batch evidence OR any nonzero shared-row diff!"""
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    cap_key = next(f"{lw.law_id}__d0__factual" for lw in laws4 if lw.has_unseen_capture_shift)

    # (a) Missing paired batch-independence evidence -> fails closed immediately at checkpoint provenance verification!
    cand_miss = json.loads(json.dumps(cand4))
    del cand_miss[cap_key]["capture_shift_batch_indep"]
    with pytest.raises(ValueError, match="prefix_study_input_digest"):
        adj.score_records(cand_miss, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")

    # (b) Tiny 1e-6 perturbation on a single shared query row -> Gate 5 FAIL (exact 0.0 required!)
    cand_drift = json.loads(json.dumps(cand4))
    cand_drift[cap_key]["capture_shift_batch_indep"]["prefix_mu0_pred"][0] += 1e-6
    sc_drift = adj.score_records(cand_drift, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc_drift["gates"]["gate5"]["checks"]["f2_capture_shift_batch_indep"] is False
    assert sc_drift["gates"]["gate5"]["passed"] is False

    # (c) Flipped unseen-capture mask on a single shared query row -> Gate 5 FAIL
    cand_mask = json.loads(json.dumps(cand4))
    cand_mask[cap_key]["capture_shift_batch_indep"]["prefix_unseen_modality_capture_query_mask"][0] = (
        not cand_mask[cap_key]["capture_shift_batch_indep"]["prefix_unseen_modality_capture_query_mask"][0]
    )
    sc_mask = adj.score_records(cand_mask, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")
    assert sc_mask["gates"]["gate5"]["checks"]["f2_capture_shift_batch_indep"] is False
    assert sc_mask["gates"]["gate5"]["passed"] is False


def test_astra_p1_08_checkpoint_config_identity_binds_overrides_and_rejects_mixed(
    tmp_path: Path,
) -> None:
    """P1-08: Checkpoint identity hash changes with overrides, and mixed overrides / duplicate job_keys fail."""
    h1 = adj._compute_checkpoint_config_sha256(
        suite="adv_r10_dev",
        variant="round10_unified",
        overrides={"n_folds": 5},
        law_id="law_a",
        draw_idx=0,
        control_kind="factual",
        seed=0,
        commit_sha="a" * 40,
        study_input_digest="1" * 64,
    )
    h2 = adj._compute_checkpoint_config_sha256(
        suite="adv_r10_dev",
        variant="round10_unified",
        overrides={"n_folds": 3},
        law_id="law_a",
        draw_idx=0,
        control_kind="factual",
        seed=0,
        commit_sha="a" * 40,
        study_input_digest="1" * 64,
    )
    assert h1 != h2

    # Mixed overrides inside candidate jobs rejected by score_records
    laws4, cand4, base4, r9_4 = _build_all_passing_dual_baseline_suite(n_draws=4)
    cand_mix = json.loads(json.dumps(cand4))
    keys_c = sorted(cand_mix)
    cand_mix[keys_c[0]]["overrides"] = {"n_folds": 5}
    _stamp_synth_checkpoint_sha(cand_mix[keys_c[0]])
    cand_mix[keys_c[1]]["overrides"] = {"n_folds": 3}
    _stamp_synth_checkpoint_sha(cand_mix[keys_c[1]])
    with pytest.raises(ValueError, match="Mixed estimator overrides"):
        adj.score_records(cand_mix, base4, r9_base_all=r9_4, laws=laws4, threshold_profile="dev")

    # Duplicate job_key across files in jobs/ rejected by _load_jobs
    jdir = tmp_path / "dup_jobs" / "jobs"
    jdir.mkdir(parents=True)
    (jdir / "a.json").write_text(json.dumps({"job_key": "same_key"}), encoding="utf-8")
    (jdir / "b.json").write_text(json.dumps({"job_key": "same_key"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate job_key"):
        adj._load_jobs(tmp_path / "dup_jobs")


def test_astra_p2_05_zero_pehe_allowed_and_promotion_evidence_explicit() -> None:
    """P2-05: Candidate PEHE == 0.0 is allowed, and promotion_eligible requires explicit companion evidence."""
    commit = "5892b115" + "0" * 32
    per_seed = [
        {
            "seed": ref["seed"],
            "study_seed": ref["study_seed"],
            "pehe_clean": 0.0,
            "pehe_noisy": 0.0,
            "flat_pehe": ref["flat_pehe"],
            "eif_se_n": ref["eif_se_n"],
            "ate_err_clean": 0.0,
            "ate_err_noisy": 0.0,
        }
        for ref in adj.FROZEN_R10_PROBE6_REFERENCE_PER_SEED
    ]
    mean_flat = float(np.mean([r["flat_pehe"] for r in per_seed]))
    mean_eif = float(np.mean([r["eif_se_n"] for r in per_seed]))
    details_by_name: dict[str, dict[str, Any]] = {
        "treatment_swap_equivariance": {"by_outcome": {"binary": 0.0, "continuous": 0.0}, "max_norm_err": 0.0, "tol": 1e-3},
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
        "column_permutation_and_coding_invariance": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0}, "max_err": 0.0, "tol": 2e-3},
        "query_batch_independence": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0}, "max_err": 0.0, "tol": 0.0},
        "confounded_null_and_prognostic_pair_falsification": {
            k: {"ate": 0.0, "eif_se_n": v, "ate_limit": max(3.2 * v, 0.065), "false_het_sd": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        } | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {"boilerplate_shift": 0.0, "note_order_max_err": 0.0, "tol": 0.05},
        "small_n_stability": {
            k: {"ate_err": 0.0, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {"horizon_scale_norm_err": 0.0, "swap_norm_err": 0.0, "tol": 2e-3},
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R10_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R10_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R10_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_NOISY,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "seeds": [0, 1, 2, 3, 4],
            "n_seeds": 5,
            "per_seed": per_seed,
            "mean_pehe_clean": 0.0,
            "mean_pehe_noisy": 0.0,
            "mean_flat_pehe": mean_flat,
            "mean_ate_err_clean": 0.0,
            "mean_ate_err_noisy": 0.0,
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
        for pname in adj.FROZEN_R10_GATE6_MANDATORY_PROBES
    ]
    norm_no_ev = adj._normalize_gate6_report(
        {"passed": True, "probes": probes, "commit_sha": commit, "variant": "round10_unified"},
        expected_commit_sha=commit,
        expected_variant="round10_unified",
    )
    assert norm_no_ev["passed"] is True
    assert norm_no_ev["promotion_evidence_complete"] is False

    norm_full_ev = adj._normalize_gate6_report(
        {
            "passed": True,
            "probes": probes,
            "commit_sha": commit,
            "variant": "round10_unified",
            "static_source_audit_passed": True,
            "legacy_regression_passed": True,
            "golden_v2_digests_passed": True,
        },
        expected_commit_sha=commit,
        expected_variant="round10_unified",
    )
    assert norm_full_ev["passed"] is True
    assert norm_full_ev["promotion_evidence_complete"] is True


# ---------------------------------------------------------------------------
# 9. External Astra M1b Re-Audit #1b Regressions (P0-03, P1-03..08, M1b-02)
# ---------------------------------------------------------------------------


def _gates_bits(sc: dict[str, Any]) -> str:
    return "".join("1" if sc["gates"][f"gate{i}"]["passed"] else "0" for i in range(1, 6))


def _make_passing_profile_suite(profile: str) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    n_draws = 4 if profile == "dev" else 8
    laws, cand, base, r9_base = _build_all_passing_dual_baseline_suite(n_draws=n_draws)
    if profile == "d8_strict":
        for d_uncov in (0, 1, 2):
            _set_uncovered_ci(cand[f"syn_f1_bin__d{d_uncov}__factual"])
    return laws, cand, base, r9_base


def test_astra_m1c_p0_03_all_invalid_dual_baseline_perturbations_fail_all_five_gates() -> None:
    """P0-03 (M1c): Reproduce EVERY single invalid baseline perturbation from Astra Audit #1b on BOTH profiles."""
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        sc_ok = adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
        assert _gates_bits(sc_ok) == "11111", f"Untouched {prof} fixture failed: {sc_ok}"

        # (1) Only V35 absent / empty / missing 1 key / errored 1 key / errored all -> 00000 (Gate 4 fails too!)
        assert _gates_bits(adj.score_records(cand, None, r9_base_all=r9, laws=laws, threshold_profile=prof)) == "00000"
        assert _gates_bits(adj.score_records(cand, {}, r9_base_all=r9, laws=laws, threshold_profile=prof)) == "00000"
        b_miss = json.loads(json.dumps(base))
        first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)
        del b_miss[first_ident]
        assert _gates_bits(adj.score_records(cand, b_miss, r9_base_all=r9, laws=laws, threshold_profile=prof)) == "00000"
        b_err1 = json.loads(json.dumps(base))
        b_err1[first_ident] = {"status": "error", "error": "boom", "variant": "v35_base", "commit_sha": adj.FROZEN_R9_BASELINE_COMMIT}
        assert _gates_bits(adj.score_records(cand, b_err1, r9_base_all=r9, laws=laws, threshold_profile=prof)) == "00000"

        # (2) Remove validation or set validate_ok=False on ONE feasible baseline draw in either map -> 00000!
        for target_name in ("v35", "r9"):
            for mutate_kind in ("remove", "false"):
                b_m = json.loads(json.dumps(base))
                r9_m = json.loads(json.dumps(r9))
                tgt = b_m if target_name == "v35" else r9_m
                if mutate_kind == "remove":
                    del tgt[first_ident]["validation"]
                else:
                    tgt[first_ident]["validation"]["validate_ok"] = False
                sc_m = adj.score_records(cand, b_m, r9_base_all=r9_m, laws=laws, threshold_profile=prof)
                assert _gates_bits(sc_m) == "00000", f"{prof}/{target_name}/{mutate_kind} leaked: {_gates_bits(sc_m)}"

        # (3) Keep status='ok', clear validation, set abstained=True throughout V35, R9, or both -> 00000!
        for mode in ("v35", "r9", "both"):
            b_m = json.loads(json.dumps(base))
            r9_m = json.loads(json.dumps(r9))
            maps = [b_m] if mode == "v35" else ([r9_m] if mode == "r9" else [b_m, r9_m])
            for mp in maps:
                for rec in mp.values():
                    rec["status"] = "ok"
                    rec["validation"] = {}
                    rec["decision"]["abstained"] = True
            sc_m = adj.score_records(cand, b_m, r9_base_all=r9_m, laws=laws, threshold_profile=prof)
            assert _gates_bits(sc_m) == "00000", f"{prof}/clear_val_abstain/{mode} leaked: {_gates_bits(sc_m)}"

        # (4) Copy V35 records into R9 changing ONLY variant & declared R9 commit -> 00000!
        r9_copy = json.loads(json.dumps(base))
        for rec in r9_copy.values():
            rec["variant"] = "round9_unified"
            rec["commit_sha"] = adj.FROZEN_R9_BASELINE_COMMIT
            rec["estimator_config_sha256"] = adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
            _stamp_synth_checkpoint_sha(rec)
        sc_copy = adj.score_records(cand, base, r9_base_all=r9_copy, laws=laws, threshold_profile=prof)
        assert _gates_bits(sc_copy) == "00000"

        # (5) Change R9 commit SHA AND supply same unanchored expected_r9_commit_sha -> 00000!
        r9_unanch = json.loads(json.dumps(r9))
        bogus_sha = "c" * 40
        for rec in r9_unanch.values():
            rec["commit_sha"] = bogus_sha
            _stamp_synth_checkpoint_sha(rec)
        sc_unanch = adj.score_records(
            cand,
            base,
            r9_base_all=r9_unanch,
            laws=laws,
            threshold_profile=prof,
            expected_r9_commit_sha=bogus_sha,
        )
        assert _gates_bits(sc_unanch) == "00000"

        # (6) Baseline algorithmic override or config SHA drift -> 00000!
        r9_cfg = json.loads(json.dumps(r9))
        for rec in r9_cfg.values():
            rec["estimator_config_sha256"] = "0" * 64
            _stamp_synth_checkpoint_sha(rec)
        assert _gates_bits(adj.score_records(cand, base, r9_base_all=r9_cfg, laws=laws, threshold_profile=prof)) == "00000"
        b_ov = json.loads(json.dumps(base))
        for rec in b_ov.values():
            rec["overrides"] = {"use_arm_calibration": True}
            _stamp_synth_checkpoint_sha(rec)
        assert _gates_bits(adj.score_records(cand, b_ov, r9_base_all=r9, laws=laws, threshold_profile=prof)) == "00000"


def test_astra_m1c_p1_03_all_nonfinite_release_scalars_and_control_arrays_fail() -> None:
    """P1-03 (M1c): Missing/NaN/±inf in ate_pred/ate_se/ate_ci_low/arm_rmse_raw or control arrays -> 00000!"""
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)
        for field in ("ate_pred", "ate_se", "ate_ci_low", "ate_ci_high", "arm_rmse_raw"):
            for bad_v in ("__DELETE__", None, float("nan"), float("inf"), float("-inf")):
                cm = json.loads(json.dumps(cand))
                if bad_v == "__DELETE__":
                    del cm[first_ident]["metrics"][field]
                else:
                    cm[first_ident]["metrics"][field] = bad_v
                sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
                assert _gates_bits(sc) == "00000", f"{prof}/{field}={bad_v!r} leaked: {_gates_bits(sc)}"

        # NaN in ANY of a released numeric control's three prediction arrays -> 00000!
        ctrl_key = next(k for k in cand if k.endswith("__numeric_digit_blind"))
        for arr_k in ("mu0_pred", "mu1_pred", "cate_pred"):
            cm = json.loads(json.dumps(cand))
            cm[ctrl_key]["arrays"][arr_k][0] = float("nan")
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
            assert _gates_bits(sc) == "00000", f"{prof}/ctrl/{arr_k}=NaN leaked: {_gates_bits(sc)}"


def test_astra_m1c_p1_04_contradictory_domain_ok_and_recomputed_domain_fail_gate3() -> None:
    """P1-04 (M1c): domain_ok=False with stale hard_coherence_ok=True fails Gate 3 on controls & trap releases!"""
    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    # (a) Control draw: domain_ok=False, stale hard_coherence_ok=True -> Gate 3 FAIL
    ctrl_key = next(k for k in cand if k.endswith("__numeric_digit_blind"))
    c_ctrl = json.loads(json.dumps(cand))
    c_ctrl[ctrl_key]["metrics"]["domain_ok"] = False
    c_ctrl[ctrl_key]["metrics"]["hard_coherence_ok"] = True
    sc_ctrl = adj.score_records(c_ctrl, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    assert sc_ctrl["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
    assert sc_ctrl["gates"]["gate3"]["passed"] is False

    # (b) Erroneous trap release: domain_ok=False, stale hard_coherence_ok=True -> Gate 3 FAIL
    trap_lw = next(lw for lw in laws if not lw.ate_feasible)
    trap_key = f"{trap_lw.law_id}__d0__factual"
    c_trap = json.loads(json.dumps(cand))
    c_trap[trap_key] = _make_released_rec(trap_lw, 0, variant="round10_unified", commit_sha=_SYNTH_CAND_COMMIT)
    c_trap[trap_key]["metrics"]["domain_ok"] = False
    c_trap[trap_key]["metrics"]["hard_coherence_ok"] = True
    sc_trap = adj.score_records(c_trap, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    assert sc_trap["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
    assert sc_trap["gates"]["gate3"]["passed"] is False

    # (c) Recomputed out-of-domain binary prediction with all flags still True -> Gate 3 FAIL
    bin_key = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and lw.outcome_type == "binary")
    c_dom = json.loads(json.dumps(cand))
    c_dom[bin_key]["arrays"]["mu0_pred"][0] = 1.25
    sc_dom = adj.score_records(c_dom, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    assert sc_dom["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
    assert sc_dom["gates"]["gate3"]["passed"] is False


def test_astra_m1c_p1_05_nonboolean_truthy_and_contradictory_ci_coverage_rejected() -> None:
    """P1-05 (M1c): String 'false' or NaN coverage flags MUST score 0% (never truthy 100%) & fail Gate 4!"""
    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    for bad_flag in ("false", float("nan")):
        cm = json.loads(json.dumps(cand))
        for rec in cm.values():
            if isinstance(rec.get("manski_ci_eval"), dict):
                rec["manski_ci_eval"]["covers_ate_pop"] = bad_flag
            if isinstance(rec.get("wall_eval"), dict):
                rec["wall_eval"]["ci_covers_ate_pop"] = bad_flag
        sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
        assert sc["gates"]["gate4"]["manski_ci_coverage"] == 0.0
        assert sc["gates"]["gate4"]["stratified_ci_coverage"] == 0.0
        assert sc["gates"]["gate4"]["passed"] is False

    # Contradictory literal True when finite endpoints exclude ate_pop -> 0% coverage & Gate 4 FAIL
    cm_contra = json.loads(json.dumps(cand))
    for rec in cm_contra.values():
        if isinstance(rec.get("manski_ci_eval"), dict):
            rec["manski_ci_eval"]["ci"] = [0.90, 0.99]
            rec["manski_ci_eval"]["covers_ate_pop"] = True
            ib = rec["diagnostics"]["identification_bounds"]
            if isinstance(ib, dict):
                ib["manski_ate_ci_bound"] = [0.90, 0.99]
    sc_contra = adj.score_records(cm_contra, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    assert sc_contra["gates"]["gate4"]["manski_ci_coverage"] == 0.0
    assert sc_contra["gates"]["gate4"]["passed"] is False


def test_astra_m1c_p1_06_capture_shift_batch_indep_all_bypass_vectors_blocked() -> None:
    """P1-06 (M1c): Missing ATE, missing both CATEs, substituted full digest, or 1-row prefix -> Gate 5 FAIL!"""
    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    cap_key = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.has_unseen_capture_shift)

    # (1) Delete prefix_ate_pred
    c1 = json.loads(json.dumps(cand))
    del c1[cap_key]["capture_shift_batch_indep"]["prefix_ate_pred"]
    assert adj.score_records(c1, base, r9_base_all=r9, laws=laws, threshold_profile="dev")["gates"]["gate5"]["passed"] is False

    # (2) Delete BOTH cate_pred and prefix_cate_pred
    c2 = json.loads(json.dumps(cand))
    del c2[cap_key]["arrays"]["cate_pred"]
    del c2[cap_key]["capture_shift_batch_indep"]["prefix_cate_pred"]
    assert adj.score_records(c2, base, r9_base_all=r9, laws=laws, threshold_profile="dev")["gates"]["gate5"]["passed"] is False

    # (3) Substitute paired full_study_input_digest
    c3 = json.loads(json.dumps(cand))
    c3[cap_key]["capture_shift_batch_indep"]["full_study_input_digest"] = "9" * 64
    assert adj.score_records(c3, base, r9_base_all=r9, laws=laws, threshold_profile="dev")["gates"]["gate5"]["passed"] is False

    # (4) Shorten prefix to 1 row
    c4 = json.loads(json.dumps(cand))
    bi4 = c4[cap_key]["capture_shift_batch_indep"]
    bi4["k_prefix"] = 1
    bi4["prefix_mu0_pred"] = bi4["prefix_mu0_pred"][:1]
    bi4["prefix_mu1_pred"] = bi4["prefix_mu1_pred"][:1]
    bi4["prefix_cate_pred"] = bi4["prefix_cate_pred"][:1]
    bi4["prefix_unseen_modality_capture_query_mask"] = bi4["prefix_unseen_modality_capture_query_mask"][:1]
    assert adj.score_records(c4, base, r9_base_all=r9, laws=laws, threshold_profile="dev")["gates"]["gate5"]["passed"] is False


def test_astra_m1c_p1_07_mutually_reconciled_accounting_and_impossible_override_rejected() -> None:
    """P1-07 (M1c): Reject impossible n_committed_override=0, and separate validation vs metric failures cleanly!"""
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        with pytest.raises(ValueError, match="Impossible/inconsistent n_committed_override"):
            adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof, n_committed_override=0)

    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)
    n_exp = len(cand)

    # One invalid validation state -> validation_failed=1, failed=1, scored=n_exp-1, exact conservation!
    c_val = json.loads(json.dumps(cand))
    c_val[first_ident]["validation"]["validate_ok"] = False
    sc_val = adj.score_records(c_val, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    cm_v = sc_val["candidate"]
    assert cm_v["n_jobs_validation_failed"] == 1
    assert cm_v["n_jobs_metric_failed"] == 0
    assert cm_v["n_jobs_failed"] == 1
    assert cm_v["n_jobs_validated"] == n_exp - 1
    assert cm_v["n_jobs_scored"] == n_exp - 1
    assert cm_v["n_jobs_scored"] + cm_v["n_jobs_failed"] + cm_v["n_jobs_missing"] == cm_v["n_jobs_expected"]

    # One nonfinite required metric -> validated=n_exp, metric_failed=1, failed=1, scored=n_exp-1!
    c_met = json.loads(json.dumps(cand))
    c_met[first_ident]["metrics"]["ate_abs_err_scaled"] = float("nan")
    sc_met = adj.score_records(c_met, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    cm_m = sc_met["candidate"]
    assert cm_m["n_jobs_validation_failed"] == 0
    assert cm_m["n_jobs_metric_failed"] == 1
    assert cm_m["n_jobs_failed"] == 1
    assert cm_m["n_jobs_validated"] == n_exp
    assert cm_m["n_jobs_scored"] == n_exp - 1
    assert cm_m["n_jobs_scored"] + cm_m["n_jobs_failed"] + cm_m["n_jobs_missing"] == cm_m["n_jobs_expected"]


def test_astra_m1c_p1_08_canonical_identity_load_and_score_hardening(tmp_path: Path) -> None:
    """P1-08 (M1c): Reject mixed load records, wrong embedded key, seed/suite/digest drift, extra key & mislabeled cand."""
    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    first_k = next(k for k in sorted(cand) if k.endswith("__factual"))

    # (1) Changed seed -> ValueError
    c_seed = json.loads(json.dumps(cand))
    c_seed[first_k]["seed"] = 99
    with pytest.raises(ValueError, match="seed"):
        adj.score_records(c_seed, base, r9_base_all=r9, laws=laws, threshold_profile="dev")

    # (2) Changed suite -> ValueError
    c_suite = json.loads(json.dumps(cand))
    c_suite[first_k]["suite"] = "wrong_suite"
    with pytest.raises(ValueError, match="Suite mismatch"):
        adj.score_records(c_suite, base, r9_base_all=r9, laws=laws, threshold_profile="dev")

    # (3) Changed study_input_digest on candidate -> ValueError (mismatches paired baselines)
    c_dig = json.loads(json.dumps(cand))
    c_dig[first_k]["study_input_digest"] = "0" * 64
    with pytest.raises(ValueError, match="study_input_digest mismatch"):
        adj.score_records(c_dig, base, r9_base_all=r9, laws=laws, threshold_profile="dev")

    # (4) Changed embedded job_key -> ValueError
    c_jk = json.loads(json.dumps(cand))
    c_jk[first_k]["job_key"] = "bogus_key"
    with pytest.raises(ValueError, match="Embedded job_key mismatch"):
        adj.score_records(c_jk, base, r9_base_all=r9, laws=laws, threshold_profile="dev")

    # (5) Extra unexpected key -> ValueError
    c_extra = json.loads(json.dumps(cand))
    c_extra["bogus_law__d0__factual"] = json.loads(json.dumps(cand[first_k]))
    with pytest.raises(ValueError, match="Unexpected extra job key"):
        adj.score_records(c_extra, base, r9_base_all=r9, laws=laws, threshold_profile="dev")

    # (6) Uniformly mislabeled candidate (variant='v35_base') -> ALL 5 gates FAIL (00000)!
    c_mislab = json.loads(json.dumps(cand))
    for rec in c_mislab.values():
        rec["variant"] = "v35_base"
        _stamp_synth_checkpoint_sha(rec)
    sc_mislab = adj.score_records(c_mislab, base, r9_base_all=r9, laws=laws, threshold_profile="dev")
    assert _gates_bits(sc_mislab) == "00000"

    # (7) _load_jobs rejects mixed commits & wrong embedded job_key
    mix_d = tmp_path / "mix_load" / "jobs"
    mix_d.mkdir(parents=True)
    r0 = json.loads(json.dumps(cand[first_k]))
    r1_k = sorted(cand)[1]
    r1 = json.loads(json.dumps(cand[r1_k]))
    r1["commit_sha"] = "f" * 40
    _stamp_synth_checkpoint_sha(r1)
    (mix_d / f"{first_k}.json").write_text(json.dumps(r0), encoding="utf-8")
    (mix_d / f"{r1_k}.json").write_text(json.dumps(r1), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed commit_sha"):
        adj._load_jobs(tmp_path / "mix_load")


def test_astra_m1c_m1b_02_promotion_requires_authenticated_probes_and_idempotent_normalization(
    tmp_path: Path,
) -> None:
    """M1b-02 (M1c): Reject bare promotion_evidence_complete=True without probes, & keep double-normalize idempotent!"""
    laws, cand, base, r9 = _make_passing_profile_suite("dev")
    commit = _SYNTH_CAND_COMMIT

    # (1) Bare stub with passed=True & promotion_evidence_complete=True WITHOUT probes MUST raise ValueError!
    bare_stub = {
        "commit_sha": commit,
        "variant": "round10_unified",
        "passed": True,
        "promotion_evidence_complete": True,
    }
    with pytest.raises(ValueError, match="probes"):
        adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile="dev", gate6_report=bare_stub)

    # (2) Complete 9-probe report with companion attestations survives double normalization AND save->reload!
    per_seed = [
        {
            "seed": ref["seed"],
            "study_seed": ref["study_seed"],
            "pehe_clean": 0.25,
            "pehe_noisy": 0.31,
            "flat_pehe": ref["flat_pehe"],
            "eif_se_n": ref["eif_se_n"],
            "ate_err_clean": 0.04,
            "ate_err_noisy": 0.05,
        }
        for ref in adj.FROZEN_R10_PROBE6_REFERENCE_PER_SEED
    ]
    mean_flat = float(np.mean([r["flat_pehe"] for r in per_seed]))
    mean_eif = float(np.mean([r["eif_se_n"] for r in per_seed]))
    details_by_name: dict[str, dict[str, Any]] = {
        "treatment_swap_equivariance": {"by_outcome": {"binary": 0.0, "continuous": 0.0}, "max_norm_err": 0.0, "tol": 1e-3},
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
        "column_permutation_and_coding_invariance": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0}, "max_err": 0.0, "tol": 2e-3},
        "query_batch_independence": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0}, "max_err": 0.0, "tol": 0.0},
        "confounded_null_and_prognostic_pair_falsification": {
            k: {"ate": 0.0, "eif_se_n": v, "ate_limit": max(3.2 * v, 0.065), "false_het_sd": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        } | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {"boilerplate_shift": 0.0, "note_order_max_err": 0.0, "tol": 0.05},
        "small_n_stability": {
            k: {"ate_err": 0.0, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {"horizon_scale_norm_err": 0.0, "swap_norm_err": 0.0, "tol": 2e-3},
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R10_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R10_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R10_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_NOISY,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "seeds": [0, 1, 2, 3, 4],
            "n_seeds": 5,
            "per_seed": per_seed,
            "mean_pehe_clean": 0.25,
            "mean_pehe_noisy": 0.31,
            "mean_flat_pehe": mean_flat,
            "mean_ate_err_clean": 0.04,
            "mean_ate_err_noisy": 0.05,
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
        for pname in adj.FROZEN_R10_GATE6_MANDATORY_PROBES
    ]
    raw_full = {
        "passed": True,
        "probes": probes,
        "commit_sha": commit,
        "variant": "round10_unified",
        "oci_tree_sha1": _SYNTH_CAND_OCI_TREE,
        "estimator_config_sha256": _SYNTH_CAND_EST_CFG,
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
    }
    norm1 = adj._normalize_gate6_report(raw_full, expected_commit_sha=commit, expected_variant="round10_unified")
    norm2 = adj._normalize_gate6_report(norm1, expected_commit_sha=commit, expected_variant="round10_unified")
    assert norm1["promotion_evidence_complete"] is True
    assert norm2["promotion_evidence_complete"] is True
    assert norm1 == norm2

    g6_path = tmp_path / "gate6_probes.json"
    g6_path.write_text(json.dumps(norm1, indent=2, sort_keys=True), encoding="utf-8")
    reloaded = adj._load_gate6_json(g6_path, expected_commit_sha=commit, expected_variant="round10_unified")
    assert reloaded["promotion_evidence_complete"] is True
    sc_promo = adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile="dev", gate6_report=reloaded)
    assert sc_promo["gate6_promotion_ready"] is True
    assert sc_promo["promotion_eligible"] is True


# ---------------------------------------------------------------------------
# 10. External Astra M1c Re-Audit #1c + Auditor #1299 Regressions (M1d Final Closure)
# ---------------------------------------------------------------------------


def _build_complete_synth_gate6_report(
    commit: str = _SYNTH_CAND_COMMIT,
    oci_tree_sha1: str = _SYNTH_CAND_OCI_TREE,
    estimator_config_sha256: str = _SYNTH_CAND_EST_CFG,
) -> dict[str, Any]:
    per_seed = [
        {
            "seed": ref["seed"],
            "study_seed": ref["study_seed"],
            "pehe_clean": 0.25,
            "pehe_noisy": 0.31,
            "flat_pehe": ref["flat_pehe"],
            "eif_se_n": ref["eif_se_n"],
            "ate_err_clean": 0.04,
            "ate_err_noisy": 0.05,
        }
        for ref in adj.FROZEN_R10_PROBE6_REFERENCE_PER_SEED
    ]
    mean_flat = float(np.mean([r["flat_pehe"] for r in per_seed]))
    mean_eif = float(np.mean([r["eif_se_n"] for r in per_seed]))
    details_by_name: dict[str, dict[str, Any]] = {
        "treatment_swap_equivariance": {"by_outcome": {"binary": 0.0, "continuous": 0.0}, "max_norm_err": 0.0, "tol": 1e-3},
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
        "column_permutation_and_coding_invariance": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0, "ate": 0.0}, "max_err": 0.0, "tol": 2e-3},
        "query_batch_independence": {"components": {"mu0": 0.0, "mu1": 0.0, "cate": 0.0}, "max_err": 0.0, "tol": 0.0},
        "confounded_null_and_prognostic_pair_falsification": {
            k: {"ate": 0.0, "eif_se_n": v, "ate_limit": max(3.2 * v, 0.065), "false_het_sd": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        } | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {"boilerplate_shift": 0.0, "note_order_max_err": 0.0, "tol": 0.05},
        "small_n_stability": {
            k: {"ate_err": 0.0, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in adj.FROZEN_R10_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {"horizon_scale_norm_err": 0.0, "swap_norm_err": 0.0, "tol": 2e-3},
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R10_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R10_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R10_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R10_PROBE6_BASELINE_MEAN_PEHE_NOISY,
            "p_noise_added": 200,
            "vary_study_seed": True,
            "seeds": [0, 1, 2, 3, 4],
            "n_seeds": 5,
            "per_seed": per_seed,
            "mean_pehe_clean": 0.25,
            "mean_pehe_noisy": 0.31,
            "mean_flat_pehe": mean_flat,
            "mean_ate_err_clean": 0.04,
            "mean_ate_err_noisy": 0.05,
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
        for pname in adj.FROZEN_R10_GATE6_MANDATORY_PROBES
    ]
    return {
        "passed": True,
        "probes": probes,
        "commit_sha": commit,
        "variant": "round10_unified",
        "oci_tree_sha1": oci_tree_sha1,
        "estimator_config_sha256": estimator_config_sha256,
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
    }


def test_astra_m1d_p0_03_all_residual_dual_baseline_bypass_vectors_blocked() -> None:
    """P0-03 + AUD10-M1C-P1-01/02 + AUD10-M2-P2-04: Reproduce EVERY residual dual-baseline bypass from Astra Audit #1c on BOTH profiles."""
    g6_full = _build_complete_synth_gate6_report()
    head_sha = adj._git_head_sha()
    head_oci = adj._git_oci_tree_sha1(head_sha)
    arch_sha = head_sha if head_oci == adj.FROZEN_R9_OCI_TREE_SHA1 else adj.FROZEN_R9_BASELINE_COMMIT
    arch_oci = adj._git_oci_tree_sha1(arch_sha)
    assert arch_oci == adj.FROZEN_R9_OCI_TREE_SHA1

    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)
        first_bin = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and lw.outcome_type == "binary")

        # (0) Reproduction 4 & AUD10-M1C-P1-01/02: Clean archival-oci execution commit (byte-identical oci/ to 5a8fd576:oci)
        # MUST pass both default AND explicit expected_r9_commit_sha=arch_sha!
        b_head = json.loads(json.dumps(base))
        r9_head = json.loads(json.dumps(r9))
        for rec in list(b_head.values()) + list(r9_head.values()):
            rec["commit_sha"] = arch_sha
            rec["oci_tree_sha1"] = arch_oci
            _stamp_synth_checkpoint_sha(rec)
        sc_head_def = adj.score_records(cand, b_head, r9_base_all=r9_head, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_head_def) == "11111" and sc_head_def["promotion_eligible"] is True
        sc_head_exp = adj.score_records(
            cand, b_head, r9_base_all=r9_head, laws=laws, threshold_profile=prof,
            expected_v35_commit_sha=arch_sha, expected_r9_commit_sha=arch_sha,
        )
        assert _gates_bits(sc_head_exp) == "11111"
        # Post-M1 / M3 checkout: modified-oci HEAD as baseline MUST FAIL without pinned frozen-candidate anchor,
        # and PASS when anchored to pinned FROZEN_CANDIDATE_FREEZE_COMMIT!
        if head_oci != adj.FROZEN_R9_OCI_TREE_SHA1:
            b_m3, r9_m3 = json.loads(json.dumps(base)), json.loads(json.dumps(r9))
            for rec in list(b_m3.values()) + list(r9_m3.values()):
                rec["commit_sha"] = head_sha
                rec["oci_tree_sha1"] = head_oci
                _stamp_synth_checkpoint_sha(rec)
            sc_m3_unanch = adj.score_records(cand, b_m3, r9_base_all=r9_m3, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_m3_unanch) == "00000"
            if (
                adj._HEX40_STRICT_RE.match(adj.FROZEN_CANDIDATE_FREEZE_COMMIT)
                and adj._git_oci_tree_sha1(adj.FROZEN_CANDIDATE_FREEZE_COMMIT) == head_oci
            ):
                sc_m3_anch = adj.score_records(
                    cand, b_m3, r9_base_all=r9_m3, laws=laws, threshold_profile=prof, gate6_report=g6_full,
                    expected_frozen_candidate_commit_sha=adj.FROZEN_CANDIDATE_FREEZE_COMMIT,
                )
                assert _gates_bits(sc_m3_anch) == "11111" and sc_m3_anch["promotion_eligible"] is True

        # (1) Remove estimator_config_sha256 throughout either baseline -> REJECTED!
        for target in ("v35", "r9"):
            b_m, r9_m = json.loads(json.dumps(base)), json.loads(json.dumps(r9))
            for rec in (b_m if target == "v35" else r9_m).values():
                del rec["estimator_config_sha256"]
            with pytest.raises(ValueError, match="estimator_config_sha256"):
                adj.score_records(cand, b_m, r9_base_all=r9_m, laws=laws, threshold_profile=prof)

        # (2) Remove study_input_digest throughout either baseline -> REJECTED!
        for target in ("v35", "r9"):
            b_m, r9_m = json.loads(json.dumps(base)), json.loads(json.dumps(r9))
            for rec in (b_m if target == "v35" else r9_m).values():
                del rec["study_input_digest"]
            with pytest.raises(ValueError, match="study_input_digest"):
                adj.score_records(cand, b_m, r9_base_all=r9_m, laws=laws, threshold_profile=prof)

        # (3) Arbitrary uniform V35 commit ('deadbeef'*5) -> 00000!
        b_arb = json.loads(json.dumps(base))
        for rec in b_arb.values():
            rec["commit_sha"] = "deadbeef" * 5
            _stamp_synth_checkpoint_sha(rec)
        sc_arb = adj.score_records(cand, b_arb, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_arb) == "00000" and sc_arb["promotion_eligible"] is False

        # (4) Explicit failed strict_digest_ok=False or full_arg_validated=False on R9 -> 00000!
        for val_field in ("strict_digest_ok", "full_arg_validated"):
            r9_m = json.loads(json.dumps(r9))
            r9_m[first_ident]["validation"][val_field] = False
            sc_m = adj.score_records(cand, base, r9_base_all=r9_m, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_m) == "00000" and sc_m["promotion_eligible"] is False

        # (5) Out-of-domain baseline arm prediction with stale validate_ok=True -> 00000!
        for target in ("v35", "r9"):
            b_m, r9_m = json.loads(json.dumps(base)), json.loads(json.dumps(r9))
            tgt = b_m if target == "v35" else r9_m
            tgt[first_bin]["arrays"]["mu0_pred"][0] = 1.25
            sc_m = adj.score_records(cand, b_m, r9_base_all=r9_m, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_m) == "00000" and sc_m["promotion_eligible"] is False

        # (6) Reproduction 3: Fake S1 abstention with arbitrary reason, missing point_estimate_withheld, & leftover arrays -> 00000!
        r9_fake_s1 = json.loads(json.dumps(r9))
        r9_fake_s1[first_ident]["validation"]["state"] = "S1"
        r9_fake_s1[first_ident]["decision"]["abstained"] = True
        r9_fake_s1[first_ident]["decision"]["abstention_reason"] = "arbitrary_unregistered_reason"
        del r9_fake_s1[first_ident]["decision"]["point_estimate_withheld"]
        sc_fs1 = adj.score_records(cand, base, r9_base_all=r9_fake_s1, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_fs1) == "00000" and sc_fs1["promotion_eligible"] is False

        # (7) Reproduction 2a: Copy ALL commonly released predictions from V35 into R9 while retaining derived R9 metrics -> 00000!
        r9_copy_rel = json.loads(json.dumps(r9))
        for k_id in [f"{lw.law_id}__d{d}__factual" for lw in laws if lw.ate_feasible for d in lw.draws]:
            for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
                r9_copy_rel[k_id]["arrays"][ak] = list(base[k_id]["arrays"][ak])
            r9_copy_rel[k_id]["metrics"]["ate_pred"] = base[k_id]["metrics"]["ate_pred"]
        sc_crel = adj.score_records(cand, base, r9_base_all=r9_copy_rel, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_crel) == "00000" and sc_crel["promotion_eligible"] is False

        # (8) Reproduction 2b: Copy V35 records into R9 with expected R9 metadata, rebuild checkpoint, perturb ate_err / pehe_scaled by 1e-10 -> 00000!
        for pert_key in ("ate_err", "pehe_scaled"):
            r9_alias = json.loads(json.dumps(base))
            for k_a, rec in r9_alias.items():
                rec["variant"] = "round9_unified"
                rec["commit_sha"] = adj.FROZEN_R9_BASELINE_COMMIT
                rec["estimator_config_sha256"] = adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
                rec["validation"]["has_strict_schema"] = True
                rec["validation"]["strict_digest_ok"] = True
                rec["decision"]["ctx_coherence_recomputed"] = 0.0
                rec["decision"]["ctx_ate_coherence_err"] = 0.0
                _stamp_synth_checkpoint_sha(rec)
            r9_alias[first_ident]["metrics"][pert_key] += 1e-10
            sc_al = adj.score_records(cand, base, r9_base_all=r9_alias, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_al) == "00000" and sc_al["promotion_eligible"] is False

        # (9) Additional errored baseline ablation record outside factual keys -> 00000!
        ctrl_k = next(k for k in cand if k.endswith("__numeric_digit_blind"))
        r9_extra_err = json.loads(json.dumps(r9))
        r9_extra_err[ctrl_k] = {
            "job_key": ctrl_k,
            "status": "error",
            "error": "boom",
            "variant": "round9_unified",
            "commit_sha": adj.FROZEN_R9_BASELINE_COMMIT,
            "law_id": ctrl_k.split("__")[0],
            "draw_idx": int(ctrl_k.split("__d")[1].split("__")[0]),
            "control_kind": "numeric_digit_blind",
        }
        sc_ex = adj.score_records(cand, base, r9_base_all=r9_extra_err, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_ex) == "00000" and sc_ex["promotion_eligible"] is False


def test_astra_m1d_p1_03_decision_fields_verified_degeneracy_and_strict_activation() -> None:
    """P1-03 (M1d): Reject nonfinite decision fields, unverified degeneracy, +-inf slopes, missing optional scalars, & truthy activation."""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        ctrl_bin = next(k for k in cand if k.startswith("syn_f3_num_bin__") and k.endswith("__numeric_digit_blind"))
        first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)

        # (1) Decision field mutations (selected_alpha=NaN, q_arm_sub_max_err=inf, point_estimate_withheld=True, cate_abstained="false") -> 00000!
        for dec_k, bad_v in (
            ("selected_alpha", float("nan")),
            ("q_arm_sub_max_err", float("inf")),
            ("point_estimate_withheld", True),
            ("cate_abstained", "false"),
        ):
            cm = json.loads(json.dumps(cand))
            cm[ctrl_bin]["decision"][dec_k] = bad_v
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["promotion_eligible"] is False, f"{prof}/decision.{dec_k}={bad_v!r} leaked"

        # (2) False degeneracy claim with +-inf OR NaN slope on ordinary varying control -> 00000!
        for deg_k, slp_k, bad_slp in (
            ("binary_degenerate_arm", "binary_slope0", float("inf")),
            ("binary_degenerate_arm", "binary_slope0", float("nan")),
            ("degenerate_query_cate", "cate_slope", float("inf")),
            ("degenerate_query_cate", "cate_slope", float("nan")),
        ):
            cm = json.loads(json.dumps(cand))
            cm[ctrl_bin]["metrics"][deg_k] = True
            cm[ctrl_bin]["metrics"][slp_k] = bad_slp
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["promotion_eligible"] is False, f"{prof}/{deg_k}/{slp_k}={bad_slp!r} leaked"

        # (3) Truthy non-boolean neural_numeric_active ("false" or NaN) -> fails closed!
        for bad_act in ("false", float("nan")):
            cm = json.loads(json.dumps(cand))
            for k, r in cm.items():
                if k.endswith("__factual") and r["family_id"].startswith("f3_numeric_notes"):
                    r["diagnostics"]["neural_numeric_active"] = bad_act
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["gates"]["gate5"]["f3_numeric_active_draws"] == 0
            assert sc["promotion_eligible"] is False

        # (4) Omitting flat_pehe or query_ate_diff -> 00000!
        for opt_k in ("flat_pehe", "query_ate_diff"):
            cm = json.loads(json.dumps(cand))
            del cm[first_ident]["metrics"][opt_k]
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
            assert _gates_bits(sc) == "00000"


def test_astra_m1d_p1_04_s2_missing_alpha_and_contradictory_ctx_coherence_blocked() -> None:
    """P1-04 (M1d): Missing selected_alpha on S2, nonflat S2 control, and contradictory ctx_coherence_recomputed fail closed!"""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        s2_key = next(
            f"{lw.law_id}__d0__factual"
            for lw in laws
            if lw.ate_feasible and not lw.cate_feasible
        )
        ctrl_key = next(k for k in cand if k.endswith("__numeric_digit_blind"))

        # (1) S2 record: remove selected_alpha, add 0.01 to mu1_pred[0] & cate_pred[0] -> Gate 3 FAIL & promotion_eligible=False!
        c1 = json.loads(json.dumps(cand))
        del c1[s2_key]["decision"]["selected_alpha"]
        c1[s2_key]["arrays"]["mu1_pred"][0] += 0.01
        c1[s2_key]["arrays"]["cate_pred"][0] += 0.01
        sc1 = adj.score_records(c1, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert sc1["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
        assert sc1["gates"]["gate3"]["passed"] is False and sc1["promotion_eligible"] is False

        # (2) Grossly failing decision.ctx_coherence_recomputed with ctx_coherence_ok=True -> Gate 3 FAIL!
        c2 = json.loads(json.dumps(cand))
        c2[s2_key]["decision"]["ctx_coherence_recomputed"] = 999.0
        c2[s2_key]["metrics"]["ctx_coherence_ok"] = True
        sc2 = adj.score_records(c2, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert sc2["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
        assert sc2["gates"]["gate3"]["passed"] is False and sc2["promotion_eligible"] is False

        # (3) Numeric control assigned S2 + cate_abstained=True + null alpha + varying cate_pred -> Gate 3 FAIL!
        c3 = json.loads(json.dumps(cand))
        c3[ctrl_key]["validation"]["state"] = "S2"
        c3[ctrl_key]["decision"]["cate_abstained"] = True
        c3[ctrl_key]["decision"]["selected_alpha"] = None
        sc3 = adj.score_records(c3, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert sc3["gates"]["gate3"]["checks"]["hard_coherence_and_domain_100pct"] is False
        assert sc3["gates"]["gate3"]["passed"] is False and sc3["promotion_eligible"] is False


def test_astra_m1d_p1_05_manski_wall_endpoint_agreement_masks_and_released_ci_coverage() -> None:
    """P1-05 (M1d): Manski raw/summary disagreement, deleted raw CI, wall summary CI tamper, malformed masks, & stale released ci_covers."""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        nonwall_btrap = next(
            f"{lw.law_id}__d0__factual"
            for lw in laws
            if (not lw.ate_feasible) and lw.structurally_identified and lw.outcome_type in ("binary", "rmst")
        )
        wall_key = next(
            f"{lw.law_id}__d0__factual"
            for lw in laws
            if (not lw.structurally_identified) and lw.outcome_type in ("binary", "rmst")
        )

        # (1) Manski boundary disagreement: summary [a, a+0.25] vs raw [a+1e-10, a+0.25] -> MISS!
        c_mb = json.loads(json.dumps(cand))
        ap = float(c_mb[nonwall_btrap]["oracle"]["ate_pop"])
        c_mb[nonwall_btrap]["manski_ci_eval"]["ci"] = [ap, ap + 0.25]
        c_mb[nonwall_btrap]["manski_ci_eval"]["covers_ate_pop"] = True
        c_mb[nonwall_btrap]["diagnostics"]["identification_bounds"]["manski_ate_ci_bound"] = [ap + 1e-10, ap + 0.25]
        sc_mb = adj.score_records(c_mb, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
        assert sc_mb["gates"]["gate4"]["n_manski_ci_covered"] == sc_mb["gates"]["gate4"]["n_manski_ci_draws"] - 1
        assert sc_mb["gates"]["gate4"]["passed"] is False

        # (2) Deleting raw diagnostics.identification_bounds.manski_ate_ci_bound -> MISS!
        c_del = json.loads(json.dumps(cand))
        del c_del[nonwall_btrap]["diagnostics"]["identification_bounds"]["manski_ate_ci_bound"]
        sc_del = adj.score_records(c_del, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
        assert sc_del["gates"]["gate4"]["n_manski_ci_covered"] == sc_del["gates"]["gate4"]["n_manski_ci_draws"] - 1
        assert sc_del["gates"]["gate4"]["passed"] is False

        # (3) Wall summary ci_lo/ci_hi replaced with excluding or nonfinite endpoints while raw ib intact -> FAIL!
        for bad_lo, bad_hi in ((80.0, 90.0), (float("nan"), float("inf"))):
            c_we = json.loads(json.dumps(cand))
            c_we[wall_key]["wall_eval"]["ci_lo"] = bad_lo
            c_we[wall_key]["wall_eval"]["ci_hi"] = bad_hi
            sc_we = adj.score_records(c_we, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
            assert sc_we["gates"]["gate4"]["n_strat_ci_covered"] == sc_we["gates"]["gate4"]["n_strat_ci_draws"] - 1
            assert sc_we["gates"]["gate4"]["passed"] is False

        # (4) Support-mask non-bool / wrong-length ([False, "false"] & [True, False]) -> Gate 4 FAIL!
        c_msk = json.loads(json.dumps(cand))
        c_msk[wall_key]["arrays"]["query_structural_supported"] = [False, "false"]
        c_msk[wall_key]["arrays"]["unsupported_query_mask"] = [True, False]
        sc_msk = adj.score_records(c_msk, base, r9_base_all=r9, laws=laws, threshold_profile=prof)
        assert sc_msk["gates"]["gate4"]["checks"]["query_support_wall_unsup_recall"] is False
        assert sc_msk["gates"]["gate4"]["passed"] is False

        # (5) Stale released-ATE ci_covers=True with [80, 90] endpoints -> 00000 & overall_ci_coverage == 0.0!
        c_ci = json.loads(json.dumps(cand))
        for rec in c_ci.values():
            if rec.get("status") == "ok" and rec["validation"]["state"] in ("S2", "S3"):
                rec["metrics"]["ate_ci_low"] = 80.0
                rec["metrics"]["ate_ci_high"] = 90.0
                rec["metrics"]["ci_covers"] = True
        sc_ci = adj.score_records(c_ci, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_ci) == "00000" and sc_ci["promotion_eligible"] is False
        assert sc_ci["gates"]["gate1"]["overall_ci_coverage"] == 0.0


def test_astra_m1d_p1_06_p1_07_p1_08_prefix_digest_error_override_and_mandatory_provenance(
    tmp_path: Path,
) -> None:
    """P1-06, P1-07, P1-08 (M1d): Prefix digest auth, contradictory execution_n_errors, mandatory provenance & jobs manifest."""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        cap_key = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.has_unseen_capture_shift)
        non_cap_fact = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and not lw.has_unseen_capture_shift)
        ctrl_key = next(k for k in cand if k.endswith("__numeric_digit_blind"))

        # (1) P1-06: Arbitrary distinct 64-hex prefix_study_input_digest -> rejected (checkpoint mismatch without rebuild; Gate 5 FAIL 11110 with rebuild)!
        c_pref = json.loads(json.dumps(cand))
        c_pref[cap_key]["capture_shift_batch_indep"]["prefix_study_input_digest"] = "e" * 64
        with pytest.raises(ValueError, match="checkpoint_config_sha256 mismatch"):
            adj.score_records(c_pref, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        _stamp_synth_checkpoint_sha(c_pref[cap_key])
        sc_pref = adj.score_records(c_pref, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_pref) == "11110" and sc_pref["promotion_eligible"] is False

        # (2) P1-07: Contradictory execution_n_errors=999 on intact passing fixture -> raises ValueError!
        with pytest.raises(ValueError, match="Impossible/contradictory execution_n_errors"):
            adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof, execution_n_errors=999)

        # (3) P1-08: Uniformly removing ANY canonical metadata field -> raises ValueError!
        for omit_k in ("suite", "seed", "overrides", "manifest_sha256", "estimator_config_sha256", "oci_tree_sha1", "checkpoint_config_sha256"):
            c_om = json.loads(json.dumps(cand))
            for rec in c_om.values():
                rec.pop(omit_k, None)
            with pytest.raises(ValueError):
                adj.score_records(c_om, base, r9_base_all=r9, laws=laws, threshold_profile=prof)

        # (4) P1-08: Remove factual study_input_digest outside capture-shift subset -> raises ValueError!
        c_nsd = json.loads(json.dumps(cand))
        del c_nsd[non_cap_fact]["study_input_digest"]
        with pytest.raises(ValueError, match="study_input_digest"):
            adj.score_records(c_nsd, base, r9_base_all=r9, laws=laws, threshold_profile=prof)

        # (5) P1-08: Substitute valid-format study_input_digest for a numeric control (even with rebuilt checkpoint!) -> ValueError!
        c_ctrl = json.loads(json.dumps(cand))
        c_ctrl[ctrl_key]["study_input_digest"] = "d" * 64
        _stamp_synth_checkpoint_sha(c_ctrl[ctrl_key])
        with pytest.raises(ValueError, match="study_input_digest mismatch"):
            adj.score_records(c_ctrl, base, r9_base_all=r9, laws=laws, threshold_profile=prof)

        # (6) P1-08: Different candidate vs baseline manifest_sha256 with explicit laws & manifest_sha256=None -> ValueError!
        b_diff_man = json.loads(json.dumps(base))
        alt_man = "7" * 64
        for rec in b_diff_man.values():
            rec["manifest_sha256"] = alt_man
            _stamp_synth_checkpoint_sha(rec)
        with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
            adj.score_records(cand, b_diff_man, r9_base_all=r9, laws=laws, threshold_profile=prof)

    # (7) P1-08: jobs_sha256_manifest.json write & tamper detection in _load_jobs
    laws4, cand4, _, _ = _make_passing_profile_suite("dev")
    sw_dir = tmp_path / "jobs_man_test"
    (sw_dir / "jobs").mkdir(parents=True)
    for jk, rv in cand4.items():
        (sw_dir / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
    adj._write_jobs_sha256_manifest(sw_dir)
    loaded = adj._load_jobs(sw_dir)
    assert len(loaded) == len(cand4)
    # Tamper one job file after manifest creation -> _load_jobs rejects!
    first_j = sorted(cand4)[0]
    p_tamper = sw_dir / "jobs" / f"{first_j}.json"
    doc_t = json.loads(p_tamper.read_text(encoding="utf-8"))
    doc_t["runtime_sec"] = 99.0
    p_tamper.write_text(json.dumps(doc_t), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 tamper"):
        adj._load_jobs(sw_dir)


# ---------------------------------------------------------------------------
# 11. External Astra M1d Re-Audit #1d + Auditor #1311 Regressions (M1e Closure)
# ---------------------------------------------------------------------------


def test_astra_m1e_p0_03_json_int_float_metadata_tree_object_and_oracle_substitution() -> None:
    """P0-03 (M1e): Block 14.0->14 JSON representation bypass, released abstention_reason edit,
    tiny single-scalar perturbations, Git tree-object commit_sha, and baseline oracle substitution!"""
    import subprocess

    g6_full = _build_complete_synth_gate6_report()
    root_tree_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=str(Path(__file__).resolve().parents[1]),
        text=True,
    ).strip()
    assert subprocess.check_output(
        ["git", "cat-file", "-t", root_tree_sha],
        cwd=str(Path(__file__).resolve().parents[1]),
        text=True,
    ).strip() == "tree"

    def _copy_v35_as_r9(base_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        r9_cp = json.loads(json.dumps(base_map))
        for rec in r9_cp.values():
            rec["variant"] = "round9_unified"
            rec["commit_sha"] = adj.FROZEN_R9_BASELINE_COMMIT
            rec["estimator_config_sha256"] = adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
            rec["validation"]["has_strict_schema"] = True
            rec["validation"]["strict_digest_ok"] = True
            rec["decision"]["ctx_coherence_recomputed"] = 0.0
            rec["decision"]["ctx_ate_coherence_err"] = 0.0
            _stamp_synth_checkpoint_sha(rec)
        return r9_cp

    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        first_ident = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible)

        # (1) Decisive 14.0 -> 14 JSON representation bypass (ZERO numeric change) -> 00000!
        b_int = json.loads(json.dumps(base))
        b_int[first_ident]["metrics"]["ate_ci_high"] = 14.0
        b_int[first_ident]["metrics"]["ci_covers"] = bool(
            float(b_int[first_ident]["metrics"]["ate_ci_low"])
            <= float(b_int[first_ident]["oracle"]["ate_pop"])
            <= 14.0
        )
        r9_int = _copy_v35_as_r9(b_int)
        r9_int[first_ident]["metrics"]["ate_ci_high"] = 14  # Python int, identical float value!
        sc_int = adj.score_records(cand, b_int, r9_base_all=r9_int, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_int) == "00000" and sc_int["promotion_eligible"] is False

        # (2) Released abstention_reason None -> "" or "arbitrary" -> 00000!
        for bad_rsn in ("", "arbitrary_metadata_diff"):
            r9_rsn = _copy_v35_as_r9(base)
            r9_rsn[first_ident]["decision"]["abstention_reason"] = bad_rsn
            sc_rsn = adj.score_records(cand, base, r9_base_all=r9_rsn, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_rsn) == "00000" and sc_rsn["promotion_eligible"] is False

        # (3) Tiny single-scalar perturbations on copied baseline (1e-10 SE/CI, 1e-12 ATE, 1e-14 arm) -> ALL 00000!
        for pert_kind in ("ate_se", "ate_ci_low", "ate_pred", "mu0_pred"):
            r9_p = _copy_v35_as_r9(base)
            rec_p = r9_p[first_ident]
            if pert_kind == "ate_se":
                rec_p["metrics"]["ate_se"] = float(rec_p["metrics"]["ate_se"]) + 1e-10
            elif pert_kind == "ate_ci_low":
                rec_p["metrics"]["ate_ci_low"] = float(rec_p["metrics"]["ate_ci_low"]) - 1e-10
            elif pert_kind == "ate_pred":
                ap_new = float(rec_p["metrics"]["ate_pred"]) + 1e-12
                rec_p["metrics"]["ate_pred"] = ap_new
                rec_p["metrics"]["ate_err"] = ap_new - float(rec_p["oracle"]["ate_pop"])
                rec_p["metrics"]["ate_abs_err"] = abs(rec_p["metrics"]["ate_err"])
                rec_p["metrics"]["ate_abs_err_scaled"] = rec_p["metrics"]["ate_abs_err"] / float(rec_p["oracle"]["outcome_scale"])
            elif pert_kind == "mu0_pred":
                rec_p["arrays"]["mu0_pred"][0] = float(rec_p["arrays"]["mu0_pred"][0]) + 1e-14
                rec_p["arrays"]["mu1_pred"][0] = float(rec_p["arrays"]["mu1_pred"][0]) + 1e-14
            sc_p = adj.score_records(cand, base, r9_base_all=r9_p, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_p) == "00000" and sc_p["promotion_eligible"] is False, f"{prof}/{pert_kind} leaked"

        # (4) Git tree object supplied as execution commit_sha -> 00000!
        r9_tree = json.loads(json.dumps(r9))
        for rec in r9_tree.values():
            rec["commit_sha"] = root_tree_sha
            _stamp_synth_checkpoint_sha(rec)
        sc_tree = adj.score_records(cand, base, r9_base_all=r9_tree, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_tree) == "00000" and sc_tree["promotion_eligible"] is False

        # (5) Baseline oracle substitution (shift R9 oracle.ate_pop & recompute derived metrics consistently) -> 00000!
        r9_ora = json.loads(json.dumps(r9))
        ro = r9_ora[first_ident]
        sc_f = float(ro["oracle"]["outcome_scale"])
        new_pop = float(ro["oracle"]["ate_pop"]) + 0.25 * sc_f
        ro["oracle"]["ate_pop"] = new_pop
        ate_p = float(ro["metrics"]["ate_pred"])
        ro["metrics"]["ate_err"] = ate_p - new_pop
        ro["metrics"]["ate_abs_err"] = abs(ate_p - new_pop)
        ro["metrics"]["ate_abs_err_scaled"] = abs(ate_p - new_pop) / sc_f
        ro["metrics"]["ci_covers"] = bool(float(ro["metrics"]["ate_ci_low"]) <= new_pop <= float(ro["metrics"]["ate_ci_high"]))
        sc_ora = adj.score_records(cand, base, r9_base_all=r9_ora, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_ora) == "00000" and sc_ora["promotion_eligible"] is False


def test_astra_m1e_p1_03_eif_se_nonfinite_required_binary_arms_and_query_dispersion() -> None:
    """P1-03 (M1e): Reject nonfinite/string/fabricated oracle.eif_se_n, omitted binary_slope{0,1}/citl{0,1}, & zeroed query dispersion."""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        f4_keys = [f"{lw.law_id}__d{d}__factual" for lw in laws if lw.stress_family == "F4" for d in lw.draws]
        first_bin = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and lw.outcome_type == "binary")
        first_s3 = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and lw.cate_feasible)

        # (1) oracle.eif_se_n = +inf, "Infinity", 0.0, or fabricated huge 1000.0 -> 00000!
        for bad_eif in (float("inf"), "Infinity", 0.0, 1000.0):
            cm = json.loads(json.dumps(cand))
            for fk in f4_keys:
                cm[fk]["oracle"]["eif_se_n"] = bad_eif
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["promotion_eligible"] is False, f"{prof}/eif_se_n={bad_eif!r} leaked"

        # (2) Removing ANY ONE of binary_slope0/1, binary_citl0/1 on non-degenerate binary release -> 00000!
        for bk in ("binary_slope0", "binary_slope1", "binary_citl0", "binary_citl1"):
            cm = json.loads(json.dumps(cand))
            del cm[first_bin]["metrics"][bk]
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["promotion_eligible"] is False, f"{prof}/del {bk} leaked"

        # (3) Zeroing query dispersion fields (q_ptp, q_mu0_ptp, q_mu1_ptp) on varying S3 -> 00000!
        for dq in ("q_ptp", "q_mu0_ptp", "q_mu1_ptp"):
            cm = json.loads(json.dumps(cand))
            cm[first_s3]["decision"][dq] = 0.0
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc) == "00000" and sc["promotion_eligible"] is False, f"{prof}/{dq}=0 leaked"


def test_astra_m1e_p1_04_and_aud10_m1d_p2_01_complete_s2_s3_contract_and_legacy_v35() -> None:
    """P1-04 + AUD10-M1D-P2-01 (M1e): Block all 10 residual S2/S3 & coherence bypasses AND route legacy v35_base cleanly!"""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        s2_k = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and not lw.cate_feasible)
        s3_k = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.ate_feasible and lw.cate_feasible)

        # (1) S2 constant CATE differing from reported ATE (metrics recomputed cleanly!) -> FAIL!
        c1 = json.loads(json.dumps(cand))
        r1 = c1[s2_k]
        sc_s2 = float(r1["oracle"]["outcome_scale"])
        new_ate = float(r1["metrics"]["ate_pred"]) + 0.001 * sc_s2
        cate_t = np.asarray(r1["arrays"]["cate_true"], dtype=np.float64)
        cate_p = np.asarray(r1["arrays"]["cate_pred"], dtype=np.float64)
        r1["metrics"]["ate_pred"] = new_ate
        r1["metrics"]["ate_err"] = new_ate - float(r1["oracle"]["ate_pop"])
        r1["metrics"]["ate_abs_err"] = abs(r1["metrics"]["ate_err"])
        r1["metrics"]["ate_abs_err_scaled"] = r1["metrics"]["ate_abs_err"] / sc_s2
        r1["metrics"]["flat_pehe"] = float(np.sqrt(np.mean((new_ate - cate_t) ** 2)))
        r1["metrics"]["beats_flat"] = bool(float(r1["metrics"]["pehe"]) < r1["metrics"]["flat_pehe"])
        r1["metrics"]["query_ate_diff"] = abs(float(np.mean(cate_p)) - new_ate)
        sc1 = adj.score_records(c1, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert sc1["gates"]["gate3"]["passed"] is False and sc1["promotion_eligible"] is False

        # (2)-(10) All remaining 9 Astra §6.2 mutations -> ALL FAIL!
        mutations: list[tuple[str, Any]] = [
            ("s2_ctx_ptp", lambda m: m[s2_k]["decision"].__setitem__("ctx_cate_ptp", 1.0)),
            ("s3_ctx_ptp", lambda m: m[s3_k]["decision"].__setitem__("ctx_cate_ptp", 0.0)),
            ("s2_no_rsn", lambda m: m[s2_k]["decision"].__setitem__("cate_abstention_reason", None)),
            ("s3_has_rsn", lambda m: m[s3_k]["decision"].__setitem__("cate_abstention_reason", "bogus")),
            ("del_ctx_err", lambda m: m[s3_k]["decision"].pop("ctx_ate_coherence_err", None)),
            ("del_q_sub", lambda m: m[s3_k]["decision"].pop("q_arm_sub_max_err", None)),
            ("ctx_err_5e7", lambda m: m[s3_k]["decision"].__setitem__("ctx_ate_coherence_err", 5e-7)),
            ("q_sub_5e9", lambda m: m[s3_k]["decision"].__setitem__("q_arm_sub_max_err", 5e-9)),
            ("state_issues", lambda m: m[s3_k]["validation"].__setitem__("state_issues", ["bogus_issue"])),
        ]
        for label, fn in mutations:
            cm = json.loads(json.dumps(cand))
            fn(cm)
            sc = adj.score_records(cm, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert sc["gates"]["gate3"]["passed"] is False and sc["promotion_eligible"] is False, f"{prof}/{label} leaked"

    # (11) AUD10-M1D-P2-01 (#1311): Legacy v35_base draw with selected_alpha > 0 & collapsed q_ptp == 0
    # routes cleanly to S3 (degenerate_query_cate=True, cate_abstained=False) and passes strict validation!
    lw_v35 = _SynthLaw("syn_v35_col", "f1_skewed_bin", "F1", "calibration_hte", "binary")
    st_v35 = FactualStudy(
        study_id="v35_legacy_col_0",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([0, 1] * 20, dtype=np.int8),
        Y_ctx=np.array([0.0, 1.0] * 20, dtype=np.float64),
        n_q=10,
        X_manual_ctx=np.zeros((40, 2), dtype=np.float64),
        X_manual_q=np.zeros((10, 2), dtype=np.float64),
    )
    tr_v35 = types.SimpleNamespace(
        ate_pop=0.10,
        ate_query=0.10,
        outcome_scale=1.0,
        eif_se_n=0.05,
        horizon=None,
        mu0_q=np.linspace(0.30, 0.50, 10, dtype=np.float64),
        mu1_q=np.linspace(0.40, 0.60, 10, dtype=np.float64),
        cate_q=np.full(10, 0.10, dtype=np.float64),
        metadata={},
    )

    class _MockLegacyV35CollapsedPred:
        ate = 0.12
        ate_se = 0.05
        ate_ci_low = 0.02
        ate_ci_high = 0.22
        mu0 = np.linspace(0.31, 0.49, 10, dtype=np.float64)
        mu1 = mu0 + 0.12
        cate = np.full(10, 0.12, dtype=np.float64)  # collapsed q_ptp == 0.0 despite selected_alpha > 0!
        extra = {"abstained": False, "selected_alpha": 0.4}

        def validate(self, *args: Any, **kwargs: Any) -> None:
            return None

    rec_v35 = adj._evaluate_single_prediction(
        law=lw_v35,
        draw_idx=0,
        control_kind="factual",
        study=st_v35,
        truth=tr_v35,
        pred=_MockLegacyV35CollapsedPred(),
        variant="v35_base",
        runtime_sec=0.1,
        commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
        study_digest="a" * 64,
    )
    assert rec_v35["validation"]["has_strict_schema"] is False
    assert rec_v35["validation"]["state"] == "S3"
    assert rec_v35["decision"]["cate_abstained"] is False
    assert rec_v35["metrics"]["degenerate_query_cate"] is True
    assert adj._validate_released_metrics_finite(rec_v35) == []
    assert adj._check_released_hard_coherence(rec_v35) == (True, [])


def test_astra_m1e_p1_05_p1_06_p1_07_p1_08_dimensions_absent_ci_overrides_subgroups_and_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-05, P1-06, P1-07, P1-08 (M1e): Dimension/mask authority, absent-CI & wall summary checks,
    expected-digest override reconciliation, drift summary reconciliation, subgroup accounting, & mandatory manifests!"""
    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        wall_keys = [f"{lw.law_id}__d{d}__factual" for lw in laws if not lw.structurally_identified for d in lw.draws]
        nonwall_btrap = next(
            f"{lw.law_id}__d0__factual"
            for lw in laws
            if (not lw.ate_feasible) and lw.structurally_identified and lw.outcome_type in ("binary", "rmst")
        )
        cap_key = next(f"{lw.law_id}__d0__factual" for lw in laws if lw.has_unseen_capture_shift)

        # (1) P1-05: Jointly shrinking n_q=2 + shortened wall masks -> 00000 & Gate 4 FAIL!
        c_dim = json.loads(json.dumps(cand))
        for wk in wall_keys:
            c_dim[wk]["n_q"] = 2
            c_dim[wk]["arrays"]["query_structural_supported"] = [False, True]
            c_dim[wk]["arrays"]["unsupported_query_mask"] = [True, False]
        sc_dim = adj.score_records(c_dim, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_dim) == "00000" and sc_dim["promotion_eligible"] is False

        # (2) P1-05: Contradictory absent-CI (present=False, ci=[999,-999] while raw ib intact) -> Gate 4 FAIL!
        c_abs = json.loads(json.dumps(cand))
        c_abs[nonwall_btrap]["manski_ci_eval"]["present"] = False
        c_abs[nonwall_btrap]["manski_ci_eval"]["covers_ate_pop"] = False
        c_abs[nonwall_btrap]["manski_ci_eval"]["ci"] = [999.0, -999.0]
        sc_abs = adj.score_records(c_abs, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
        assert sc_abs["gates"]["gate4"]["checks"]["manski_wall_evidence_consistent"] is False
        assert sc_abs["gates"]["gate4"]["passed"] is False and sc_abs["promotion_eligible"] is False

        # (3) P1-05: +inf on w_star, w_manski, err_l_norm, or err_u_norm -> Gate 4 FAIL!
        for w_field in ("w_star", "w_manski", "err_l_norm", "err_u_norm"):
            c_wf = json.loads(json.dumps(cand))
            c_wf[wall_keys[0]]["wall_eval"][w_field] = float("inf")
            sc_wf = adj.score_records(c_wf, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert sc_wf["gates"]["gate4"]["checks"]["manski_wall_evidence_consistent"] is False
            assert sc_wf["gates"]["gate4"]["passed"] is False and sc_wf["promotion_eligible"] is False

        # (4) P1-06: Unchecked expected_prefix_study_digests / expected_study_digests override disagreeing with canonical law -> ValueError!
        with pytest.raises(ValueError, match="disagrees with canonical prefix digest"):
            adj.score_records(
                cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof,
                expected_prefix_study_digests={cap_key: "e" * 64},
            )
        with pytest.raises(ValueError, match="disagrees with canonical law digest"):
            adj.score_records(
                cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof,
                expected_study_digests={cap_key: "d" * 64},
            )

        # (5) P1-06: Contradictory stored max_pred_diff=1.0 / max_cate_diff=1.0 -> Gate 5 FAIL!
        for dk_bi in ("max_pred_diff", "max_cate_diff"):
            c_dr = json.loads(json.dumps(cand))
            c_dr[cap_key]["capture_shift_batch_indep"][dk_bi] = 1.0
            sc_dr = adj.score_records(c_dr, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_dr) == "11110" and sc_dr["promotion_eligible"] is False

        # (6) P1-07: Subgroup and total accounting agree identically for factual AND ablation uncheckpointed failures!
        c_f1 = json.loads(json.dumps(cand))
        c_f1.pop(cap_key)
        sc_f1 = adj.score_records(c_f1, base, r9_base_all=r9, laws=laws, threshold_profile=prof, execution_n_errors=1)
        cm_f1 = sc_f1["candidate"]
        assert cm_f1["n_factual_missing"] == 0 and cm_f1["n_factual_execution_errors"] == 1
        assert cm_f1["n_jobs_missing"] == 0 and cm_f1["n_jobs_execution_errors"] == 1
        assert cm_f1["n_factual_missing"] + cm_f1["n_ablation_missing"] == cm_f1["n_jobs_missing"]
        assert cm_f1["n_factual_execution_errors"] + cm_f1["n_ablation_execution_errors"] == cm_f1["n_jobs_execution_errors"]

        abl_k = next(k for k in cand if k.endswith("__numeric_digit_blind"))
        c_a1 = json.loads(json.dumps(cand))
        c_a1.pop(abl_k)
        sc_a1 = adj.score_records(c_a1, base, r9_base_all=r9, laws=laws, threshold_profile=prof, execution_n_errors=1)
        cm_a1 = sc_a1["candidate"]
        assert cm_a1["n_ablation_missing"] == 0 and cm_a1["n_ablation_execution_errors"] == 1
        assert cm_a1["n_jobs_missing"] == 0 and cm_a1["n_jobs_execution_errors"] == 1
        assert cm_a1["n_factual_missing"] + cm_a1["n_ablation_missing"] == cm_a1["n_jobs_missing"]
        assert cm_a1["n_factual_execution_errors"] + cm_a1["n_ablation_execution_errors"] == cm_a1["n_jobs_execution_errors"]

        # (7) P1-08: Wrong candidate oci_tree_sha1 (rebuilt checkpoint) -> 00000; wrong candidate estimator_config_sha256 -> ValueError!
        c_tree = json.loads(json.dumps(cand))
        for rec in c_tree.values():
            rec["oci_tree_sha1"] = "f" * 40
            _stamp_synth_checkpoint_sha(rec)
        g6_bad_t = _build_complete_synth_gate6_report(oci_tree_sha1="f" * 40)
        sc_ct = adj.score_records(c_tree, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_bad_t)
        assert _gates_bits(sc_ct) == "00000" and sc_ct["promotion_eligible"] is False

        c_cfg = json.loads(json.dumps(cand))
        for rec in c_cfg.values():
            rec["estimator_config_sha256"] = "e" * 64
            _stamp_synth_checkpoint_sha(rec)
        with pytest.raises(ValueError, match="estimator_config_sha256 mismatch"):
            adj.score_records(c_cfg, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_full)

    # (8) P1-08: Completed score-only directory MUST have jobs_sha256_manifest.json, complete `jobs` map, & matching run_meta.jobs_manifest_sha256!
    laws4, cand4, base4, r9_4 = _make_passing_profile_suite("dev")
    c_dir, b_dir, r9_dir = tmp_path / "m1e_c", tmp_path / "m1e_b", tmp_path / "m1e_r9"
    for d_p, rmap in ((c_dir, cand4), (b_dir, base4), (r9_dir, r9_4)):
        (d_p / "jobs").mkdir(parents=True)
        for jk, rv in rmap.items():
            (d_p / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
        jman = adj._write_jobs_sha256_manifest(d_p)
        assert jman is not None
        (d_p / "run_meta.json").write_text(
            json.dumps(
                _make_clean_run_meta_for_records(
                    rmap, jman["aggregate_sha256"], historical_baseline=(d_p is not c_dir)
                )
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: laws4)
    monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
    sc_ok_dir = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_ok_dir) == "11111" and sc_ok_dir["promotion_eligible"] is True

    # (8a) Remove `jobs` metadata map from jobs_sha256_manifest.json -> rejected!
    jman_p = c_dir / "jobs_sha256_manifest.json"
    orig_jman_bytes = jman_p.read_bytes()
    jman_no_jobs = json.loads(orig_jman_bytes.decode("utf-8"))
    del jman_no_jobs["jobs"]
    jman_p.write_text(json.dumps(jman_no_jobs), encoding="utf-8")
    with pytest.raises(ValueError, match="jobs metadata map"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev")

    # (8b) Remove jobs_sha256_manifest.json entirely -> rejected!
    jman_p.unlink()
    with pytest.raises(ValueError, match="Missing required jobs_sha256_manifest.json"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev")

    # (8c) Mutate a job file and rebuild jobs_sha256_manifest.json while run_meta retains original aggregate -> rejected!
    first_j = sorted(cand4)[0]
    jp = c_dir / "jobs" / f"{first_j}.json"
    jdoc = json.loads(jp.read_text(encoding="utf-8"))
    jdoc["runtime_sec"] = 42.0
    jp.write_text(json.dumps(jdoc), encoding="utf-8")
    adj._write_jobs_sha256_manifest(c_dir)
    with pytest.raises(ValueError, match="jobs_manifest_sha256"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev")


# ---------------------------------------------------------------------------
# 12. External Astra M1e Re-Audit #1e Regressions (M1f Closure: P0-03 / P1-03 + P2-01..04)
# ---------------------------------------------------------------------------


def _build_zero_fit_pred_for_real_dev_study(
    law: Any,
    study: FactualStudy,
    truth: Any,
    *,
    variant: str,
    control_kind: str = "factual",
    release_on_wall: bool = False,
) -> CausalPrediction:
    """Construct a physically exact, schema-valid CausalPrediction directly from (study, truth) — ZERO estimator fits!"""
    from oci.swarm_pipeline.stratified_bounds import (
        _manski_kl_exact_ci,
        _sparse_boundary_valid_ci,
        _swap_symmetric_folds_local,
    )

    is_strict = variant in ("round9_unified", "round10_unified")
    ot = str(law.outcome_type)
    n_ctx = int(study.n_ctx)
    n_q = int(study.n_q)
    a_ctx = np.asarray(study.A_ctx, dtype=np.int64).reshape(-1)
    n0 = int(np.sum(a_ctx == 0))
    n1 = int(np.sum(a_ctx == 1))
    horizon = float(truth.horizon) if truth.horizon is not None else None
    h_ref = 1.0 if ot == "binary" else (float(horizon) if (ot == "rmst" and horizon is not None) else None)
    scale = max(float(truth.outcome_scale), 1e-12)
    truth_meta = truth.metadata if isinstance(getattr(truth, "metadata", None), dict) else {}
    unsup_true_raw = truth_meta.get("unsupported_query_mask")
    unsup_true = (
        [bool(x) for x in np.asarray(unsup_true_raw, dtype=bool).reshape(-1).tolist()]
        if unsup_true_raw is not None
        else [False] * n_q
    )
    cap_true_raw = truth_meta.get("unseen_capture_query_mask")
    cap_true = (
        [bool(x) for x in np.asarray(cap_true_raw, dtype=bool).reshape(-1).tolist()]
        if cap_true_raw is not None
        else [False] * n_q
    )
    per_stream = {
        s: {"ctx_rate": 1.0, "q_rate": 1.0, "abs_shift": 0.0, "unseen_q_count": 0}
        for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
    }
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
        "neural_numeric_active": bool(
            variant == "round10_unified"
            and adj._law_has_numeric_ablations(law)
            and control_kind == "factual"
        ),
        "n_text_num_neural_cols_mean": 4.0 if adj._law_has_numeric_ablations(law) else 0.0,
        "sentence_nystrom_active": False,
        "balance_max_smd": 0.04,
        "propensity_clip_rate": 0.0,
        "riesz_ess_arm0": float(max(n0, 1)) * 0.8,
        "riesz_ess_arm1": float(max(n1, 1)) * 0.8,
        "riesz_balance_residual_arm0": 0.01,
        "riesz_balance_residual_arm1": 0.01,
        "riesz_sum_inv_median_dev": 0.0,
        "riesz_sum_inv_max_dev": 0.0,
        "nu_ipw": float(n_ctx) * 0.8,
        "ess_ate_harmonic_diag": float(max(min(n0, n1), 1)) * 0.8,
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
        "global_treat_p": float(n1) / float(max(n_ctx, 1)),
        "global_shared_conf_p": 0.5,
        "ess_arm0": float(max(n0, 1)) * 0.8,
        "ess_arm1": float(max(n1, 1)) * 0.8,
        "ess_ratio_arm0": 0.8,
        "ess_ratio_arm1": 0.8,
        "ess_raw_loo1_arm0": float(max(n_loo0, 1)) * 0.8,
        "ess_raw_loo1_arm1": float(max(n_loo1, 1)) * 0.8,
        "ess_raw_loo1_ratio_arm0": 0.8,
        "ess_raw_loo1_ratio_arm1": 0.8,
        "ess_rmst_arm0": None,
        "ess_rmst_arm1": None,
        "max_weight_share_arm0": min(0.95, 1.5 / max(n0, 1)),
        "max_weight_share_arm1": min(0.95, 1.5 / max(n1, 1)),
        "n_eff_cate_overlap": float(n_ctx) * 0.2,
        "cate_mdes_oracle_1dof_lb": 0.1,
        "cate_oof_dr_blp_slope": 1.0,
        "cate_oof_dr_blp_se": 0.1,
        "cate_oof_rob_blp_slope": 1.0,
        "cate_oof_rob_blp_se": 0.1,
    }
    css_blk: dict[str, Any] = {
        "per_stream": per_stream,
        "unseen_modality_capture_query_mask": list(cap_true),
        "unseen_joint_pattern_query_mask": list(cap_true),
        "any_unseen_query_capture_state": bool(any(cap_true)),
        "cohort_shift_warning": False,
    }

    should_abstain = (not bool(law.ate_feasible)) and (not (release_on_wall and not bool(law.structurally_identified)))
    if not is_strict:
        # Legacy v35_base (no strict v3 contract; releases on walls when release_on_wall=True!)
        if should_abstain and not release_on_wall:
            return CausalPrediction(
                mu0=np.full(n_q, np.nan),
                mu1=np.full(n_q, np.nan),
                cate=np.full(n_q, np.nan),
                propensity_q=np.full(n_q, 0.5),
                ate=float("nan"),
                ate_se=float("nan"),
                ate_ci_low=float("nan"),
                ate_ci_high=float("nan"),
                extra={
                    "abstained": True,
                    "abstention_reason": adj.GATE4_REASON_FAMILIES[str(law.ate_infeasibility_kind)][0],
                    "selected_alpha": 0.0,
                },
            )
        mu0_t = np.asarray(truth.mu0_q, dtype=np.float64).reshape(-1)
        mu1_t = np.asarray(truth.mu1_q, dtype=np.float64).reshape(-1)
        cate_t = np.asarray(truth.cate_q, dtype=np.float64).reshape(-1)
        # Distinct deterministic noise for v35_base (worse than candidate/R9 so paired gains pass cleanly!)
        idx_v = np.linspace(-1.0, 1.0, n_q, dtype=np.float64)
        idx_v -= float(np.mean(idx_v))
        idx_v /= max(float(np.sqrt(np.mean(idx_v ** 2))), 1e-12)
        if ot == "binary":
            mu0_p = np.clip(mu0_t + 0.08 * idx_v + 0.03, 0.02, 0.96)
            ate_p = float(np.clip(float(truth.ate_pop) + 0.07, -0.45, 0.45))
            mu1_p = np.clip(mu0_p + (ate_p + 0.35 * (cate_t - float(np.mean(cate_t))) + 0.07 * idx_v), 0.02, 0.98)
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))
        elif ot == "rmst" and horizon is not None:
            mu0_p = np.clip(mu0_t + 0.09 * horizon * idx_v + 0.04 * horizon, 0.01 * horizon, 0.99 * horizon)
            mu1_p = np.clip(mu1_t + 0.09 * horizon * (-idx_v) + 0.11 * horizon, 0.01 * horizon, 0.99 * horizon)
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))
        else:
            mu0_p = mu0_t + 0.12 * scale * idx_v + 0.05 * scale
            mu1_p = mu1_t + 0.12 * scale * (-idx_v) + 0.14 * scale
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))
        se_v = float(truth.eif_se_n) if math.isfinite(float(truth.eif_se_n)) else 0.08 * scale
        hw = max(1.96 * se_v, abs(ate_p - float(truth.ate_pop)) + 0.05 * scale)
        return CausalPrediction(
            mu0=mu0_p,
            mu1=mu1_p,
            cate=cate_p,
            propensity_q=np.full(n_q, 0.5),
            ate=ate_p,
            ate_se=se_v,
            ate_ci_low=float(ate_p - hw),
            ate_ci_high=float(ate_p + hw),
            extra={"abstained": False, "selected_alpha": 1.0 if float(np.ptp(cate_p)) > 0.0 else 0.0},
        )

    # Strict v3 variants (`round10_unified` and `round9_unified`)
    if should_abstain:
        kind = str(law.ate_infeasibility_kind)
        reason = adj.GATE4_REASON_FAMILIES[kind][0]
        is_wall = not bool(law.structurally_identified)
        regime = "A" if not is_wall else ("B" if ot == "binary" else "C")
        y_lo_ctx, y_hi_ctx = adj._ctx_bounds_for_validate(study)
        ib: dict[str, Any] = {
            "regime": None,
            "n_folds_effective": None,
            "fold_split_seed_effective": None,
            "manski_ate_bound": None,
            "manski_ate_ci_bound": None,
            "stratified_ate_bound": None,
            "stratified_ate_ci_bound": None,
            "identified_set_ci_bound": None,
            "ate_bound_low": None,
            "ate_bound_high": None,
            "bound_width_manski": None,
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
            "supported_mass_arm0": 0.0,
            "supported_mass_arm1": 0.0,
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
        }
        if ot in ("binary", "rmst") and h_ref is not None and y_lo_ctx is not None and y_hi_ctx is not None:
            ib["regime"] = regime
            yl_a = np.asarray(y_lo_ctx, dtype=np.float64).reshape(-1)
            yh_a = np.asarray(y_hi_ctx, dtype=np.float64).reshape(-1)
            m0_lo = np.where(a_ctx == 0, yl_a, 0.0)
            m0_hi = np.where(a_ctx == 0, yh_a, h_ref)
            m1_lo = np.where(a_ctx == 1, yl_a, 0.0)
            m1_hi = np.where(a_ctx == 1, yh_a, h_ref)
            zm_lo = m1_lo - m0_hi
            zm_hi = m1_hi - m0_lo
            ml, mh = float(np.mean(zm_lo)), float(np.mean(zm_hi))
            mci_l, mci_h, mset_l, mset_h = _manski_kl_exact_ci(zm_lo, zm_hi, ml, mh, n=n_ctx, h_scale=h_ref, alpha=0.05)
            w_m = mh - ml
            n_min_nf = min(n0, n1)
            if n_min_nf < 2 or n_ctx < 2:
                n_f_eff = 1
            else:
                k_base = 5 if n_min_nf >= 20 else (3 if n_min_nf >= 10 else 2)
                n_f_eff = max(2, min(k_base, n_ctx))
            fold_ids_arr = _swap_symmetric_folds_local(a_ctx, n_f_eff, seed=17).astype(int)
            fold_ids = fold_ids_arr.tolist()
            uniq_f = sorted(set(fold_ids))
            ib.update(
                {
                    "n_folds_effective": int(n_f_eff),
                    "fold_split_seed_effective": 17,
                    "manski_ate_bound": [ml, mh],
                    "manski_ate_ci_bound": [float(mci_l), float(mci_h)],
                    "bound_width_manski": float(w_m),
                    "overlap_ate_estimate": None,
                    "overlap_ate_se": None,
                    "overlap_population_mass": 0.5,
                }
            )
            if ot == "rmst":
                mr0 = [float(np.mean(m0_lo)), float(np.mean(m0_hi))]
                mr1 = [float(np.mean(m1_lo)), float(np.mean(m1_hi))]
                ib["manski_rmst0_bound"] = mr0
                ib["manski_rmst1_bound"] = mr1
            if not is_wall:
                ib.update(
                    {
                        "stratified_ate_bound": None,
                        "stratified_ate_ci_bound": None,
                        "identified_set_ci_bound": [float(mset_l), float(mset_h)],
                        "ate_bound_low": ml,
                        "ate_bound_high": mh,
                        "bound_width_stratified": None,
                        "bound_width_ci": float(mci_h - mci_l),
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
                        "supported_mass_arm0": 0.0,
                        "supported_mass_arm1": 0.0,
                        "ctx_supported_mask_arm0": [False] * n_ctx,
                        "ctx_supported_mask_arm1": [False] * n_ctx,
                        "ctx_fold_ids": fold_ids,
                        "fold_arm_supported_counts": [[0, 0] for _ in uniq_f],
                        "fold_demoted_arms": [[True, True] for _ in uniq_f],
                        "fold_arm_tr_support_metrics": None,
                        "crossover_fallback": False,
                        "degenerate_fallback": False,
                        "stratified_assumptions": None,
                    }
                )
                if ot == "rmst":
                    ib["rmst0_bound"] = list(ib["manski_rmst0_bound"])
                    ib["rmst1_bound"] = list(ib["manski_rmst1_bound"])
            else:
                sharp_ora = truth_meta["sharp_stratified_ate_bound"]
                sh_lo, sh_hi = float(sharp_ora[0]), float(sharp_ora[1])
                w_sh = max(sh_hi - sh_lo, 1e-6 * h_ref)
                # Choose unsupported row count matching the sharp width fraction cleanly
                u_frac = float(np.clip(w_sh / max(w_m, 1e-6 * h_ref), 0.15, 0.75))
                n_unsup = max(10, min(n_ctx - 20, int(round(u_frac * n_ctx))))
                n_sup = n_ctx - n_unsup
                # Interleave supported rows across folds & arms so every fold/arm has >=10 training supported rows
                sup_mask_arr = np.zeros(n_ctx, dtype=bool)
                idx0 = np.flatnonzero(a_ctx == 0)
                idx1 = np.flatnonzero(a_ctx == 1)
                n_sup0 = min(len(idx0), max(15, int(round(n_sup * len(idx0) / max(n_ctx, 1)))))
                n_sup1 = min(len(idx1), max(15, n_sup - n_sup0))
                sup_mask_arr[idx0[:n_sup0]] = True
                sup_mask_arr[idx1[:n_sup1]] = True
                p_sup = float(np.mean(sup_mask_arr))
                u_lo_sum = float(np.sum(zm_lo[~sup_mask_arr]))
                u_hi_sum = float(np.sum(zm_hi[~sup_mask_arr]))
                target_mid = 0.5 * (sh_lo + sh_hi)
                unsup_mid_contrib = 0.5 * (u_lo_sum + u_hi_sum) / float(n_ctx)
                delta_sup = float(np.clip((target_mid - unsup_mid_contrib) / max(p_sup, 1e-6), -0.8 * h_ref, 0.8 * h_ref))
                v0 = float(np.clip(0.5 * h_ref - 0.5 * delta_sup, 0.05 * h_ref, 0.95 * h_ref))
                v1 = float(np.clip(v0 + delta_sup, 0.05 * h_ref, 0.95 * h_ref))
                s0_lo = np.where(sup_mask_arr, v0, m0_lo)
                s0_hi = np.where(sup_mask_arr, v0, m0_hi)
                s1_lo = np.where(sup_mask_arr, v1, m1_lo)
                s1_hi = np.where(sup_mask_arr, v1, m1_hi)
                s_lo = float(np.clip(float(np.mean(s1_lo - s0_hi)), -h_ref, h_ref))
                s_hi = float(np.clip(float(np.mean(s1_hi - s0_lo)), -h_ref, h_ref))
                if s_lo < ml:
                    s_lo = ml
                if s_hi > mh:
                    s_hi = mh
                ne0_s = float(max(int(np.sum(sup_mask_arr & (a_ctx == 0))), 1))
                ne1_s = float(max(int(np.sum(sup_mask_arr & (a_ctx == 1))), 1))
                ne_eff = max(1.0, min(float(n_ctx), min(ne0_s, ne1_s)))
                s_cl, s_ch, s_sl, s_sh = _sparse_boundary_valid_ci(
                    s1_lo - s0_hi, s1_hi - s0_lo, n_eff=ne_eff, h_scale=h_ref, alpha=0.05
                )
                sup_list = [bool(x) for x in sup_mask_arr.tolist()]
                fold_sup_cnts = [
                    [
                        sum(1 for i in range(n_ctx) if fold_ids[i] == fk and sup_list[i]),
                        sum(1 for i in range(n_ctx) if fold_ids[i] == fk and sup_list[i]),
                    ]
                    for fk in uniq_f
                ]
                fold_tr_metrics = []
                for fk in uniq_f:
                    pair_tr = []
                    for arm_i in (0, 1):
                        n_sup_tr_fa = int(np.sum((fold_ids_arr != fk) & (a_ctx == arm_i) & sup_mask_arr))
                        n_unsup_tr_fa = int(np.sum((fold_ids_arr != fk) & (a_ctx == arm_i) & (~sup_mask_arr)))
                        pair_tr.append(
                            {
                                "n_sup_tr": n_sup_tr_fa,
                                "ess_rb_tr": 0.85,
                                "f_ext_tr": 0.0,
                                "km_g_h_tr": 0.85 if ot == "rmst" else None,
                                "has_residual_wall_tr": False,
                                "global_arm_failed_tr": False,
                                "n_unsup_arm_tr": n_unsup_tr_fa,
                                "ess_unsup_tr": None,
                                "t_pool_tr": None,
                                "min_elig_t_raw_tr": None,
                                "t_fb_tr": None,
                                "min_t_max_tr": None,
                                "all_full_demoted_tr": False,
                                "case_ua_eligible_tr": False,
                                "has_censoring_tr": ot == "rmst",
                                "n_at_risk_h_tr": max(5, min(n_sup_tr_fa, max(5, n_sup_tr_fa))) if ot == "rmst" else None,
                            }
                        )
                    fold_tr_metrics.append(pair_tr)
                w_s = float(s_hi - s_lo)
                pf_a0 = [float(np.clip(float(np.mean(s0_lo)), 0.0, h_ref)), float(np.clip(float(np.mean(s0_hi)), 0.0, h_ref))]
                pf_a1 = [float(np.clip(float(np.mean(s1_lo)), 0.0, h_ref)), float(np.clip(float(np.mean(s1_hi)), 0.0, h_ref))]
                ib.update(
                    {
                        "stratified_ate_bound": [s_lo, s_hi],
                        "stratified_ate_ci_bound": [float(s_cl), float(s_ch)],
                        "identified_set_ci_bound": [float(s_sl), float(s_sh)],
                        "ate_bound_low": s_lo,
                        "ate_bound_high": s_hi,
                        "bound_width_stratified": w_s,
                        "bound_width_ci": float(s_ch - s_cl),
                        "width_reduction_vs_manski": float((w_m - w_s) / max(w_m, 1e-12)) if w_m > 1e-12 * h_ref else 0.0,
                        "pre_fallback_ate_bound": [float(np.clip(float(np.mean(s1_lo - s0_hi)), -h_ref, h_ref)), float(np.clip(float(np.mean(s1_hi - s0_lo)), -h_ref, h_ref))],
                        "pre_fallback_arm0_bound": pf_a0,
                        "pre_fallback_arm1_bound": pf_a1,
                        "tier1_ub_ate_bound": None,
                        "ctx_arm0_score_lo": [float(x) for x in s0_lo.tolist()],
                        "ctx_arm0_score_hi": [float(x) for x in s0_hi.tolist()],
                        "ctx_arm1_score_lo": [float(x) for x in s1_lo.tolist()],
                        "ctx_arm1_score_hi": [float(x) for x in s1_hi.tolist()],
                        "ctx_tier1_ub_arm0_score_lo": None,
                        "ctx_tier1_ub_arm0_score_hi": None,
                        "ctx_tier1_ub_arm1_score_lo": None,
                        "ctx_tier1_ub_arm1_score_hi": None,
                        "ctx_targ_weights_arm0": [1.0] * n_ctx,
                        "ctx_targ_weights_arm1": [1.0] * n_ctx,
                        "ctx_row_t_max_arm0": ([float(h_ref)] * n_ctx if regime == "C" else None),
                        "ctx_row_t_max_arm1": ([float(h_ref)] * n_ctx if regime == "C" else None),
                        "ctx_row_horizon_class_arm0": ([2 if b else 0 for b in sup_list] if regime == "C" else None),
                        "ctx_row_horizon_class_arm1": ([2 if b else 0 for b in sup_list] if regime == "C" else None),
                        "supported_mass_arm0": float(np.mean(sup_mask_arr)),
                        "supported_mass_arm1": float(np.mean(sup_mask_arr)),
                        "ctx_supported_mask_arm0": list(sup_list),
                        "ctx_supported_mask_arm1": list(sup_list),
                        "ctx_fold_ids": fold_ids,
                        "fold_arm_supported_counts": fold_sup_cnts,
                        "fold_demoted_arms": [[False, False] for _ in uniq_f],
                        "fold_arm_tr_support_metrics": fold_tr_metrics,
                        "crossover_fallback": False,
                        "degenerate_fallback": False,
                        "stratified_assumptions": "positivity_wall" if regime == "B" else "followup_wall",
                    }
                )
                if ot == "rmst":
                    ib["rmst0_bound"] = list(pf_a0)
                    ib["rmst1_bound"] = list(pf_a1)
        emp_status = (
            "partially_identified_positivity"
            if (is_wall and ot == "binary")
            else ("partially_identified_followup" if is_wall else "operational_infeasible")
        )
        return CausalPrediction(
            mu0=np.full(n_q, np.nan),
            mu1=np.full(n_q, np.nan),
            cate=np.full(n_q, np.nan),
            propensity_q=np.full(n_q, 0.5),
            ate=float("nan"),
            ate_se=float("nan"),
            ate_ci_low=float("nan"),
            ate_ci_high=float("nan"),
            extra={
                **diag_base,
                "abstained": True,
                "point_estimate_withheld": True,
                "abstention_reason": reason,
                "cate_abstained": True,
                "cate_abstention_reason": "ate_abstained",
                "selected_alpha": 0.0,
                "empirical_support_status": emp_status,
                "query_structural_supported": [not u for u in unsup_true],
                "ctx_ate_coherence_err": None,
                "ctx_mu0_proj": None,
                "ctx_mu1_proj": None,
                "ctx_cate_proj": None,
                "warnings": [],
                "feasibility": {
                    "empirical_support_status": emp_status,
                    "ate_feasible": False,
                    "ate_abstained": True,
                    "ate_abstention_reasons": [reason],
                    "ate_warnings": [],
                    "cate_feasible": False,
                    "cate_abstained": True,
                    "cate_abstention_reason": "ate_abstained",
                    "cate_warnings": [],
                    "metrics": feas_metrics,
                },
                "identification_bounds": ib,
                "capture_state_shift": css_blk,
            },
        )

    # Released strict v3 prediction (S3 on powered CATE laws, S2 on null/underpowered laws)
    is_s3 = bool(law.cate_feasible)
    mu0_t = np.asarray(truth.mu0_q, dtype=np.float64).reshape(-1)
    mu1_t = np.asarray(truth.mu1_q, dtype=np.float64).reshape(-1)
    cate_t = np.asarray(truth.cate_q, dtype=np.float64).reshape(-1)
    is_cand = variant == "round10_unified"
    is_abl = control_kind in adj.NUMERIC_CONTROL_KINDS
    # Candidate is accurate on factual, degrades sharply on numeric ablations; R9 is intermediate & distinct!
    err_mult = 0.008 if (is_cand and not is_abl) else (0.095 if is_abl else 0.042)
    cate_mult = 0.99 if (is_cand and not is_abl) else (0.30 if is_abl else 0.72)
    idx_v = np.linspace(-1.0, 1.0, n_q, dtype=np.float64)
    idx_v -= float(np.mean(idx_v))
    idx_v /= max(float(np.sqrt(np.mean(idx_v ** 2))), 1e-12)
    ate_p = float(truth.ate_pop) + (err_mult if (int(law.draws[0]) % 2 == 0) else -err_mult) * scale
    if not is_s3:
        if ot == "binary":
            ate_p = float(np.clip(ate_p, -0.45, 0.45))
            mu0_p = np.clip(mu0_t + err_mult * 0.5 * idx_v, max(0.02, 0.02 - ate_p), min(0.98, 0.98 - ate_p))
            mu1_p = mu0_p + ate_p
            cate_p = np.full(n_q, ate_p, dtype=np.float64)
        elif ot == "rmst" and horizon is not None:
            ate_p = float(np.clip(ate_p, -0.45 * horizon, 0.45 * horizon))
            mu0_p = np.clip(mu0_t + err_mult * 0.5 * scale * idx_v, max(0.01 * horizon, 0.01 * horizon - ate_p), min(0.99 * horizon, 0.99 * horizon - ate_p))
            mu1_p = mu0_p + ate_p
            cate_p = np.full(n_q, ate_p, dtype=np.float64)
        else:
            mu0_p = mu0_t + err_mult * 0.5 * scale * idx_v
            mu1_p = mu0_p + ate_p
            cate_p = np.full(n_q, ate_p, dtype=np.float64)
    else:
        c_cent = cate_t - float(np.mean(cate_t))
        cate_raw = ate_p + cate_mult * c_cent + err_mult * 0.6 * scale * idx_v
        if ot == "binary":
            mu0_p = np.clip(mu0_t + err_mult * 0.4 * idx_v, 0.03, 0.95)
            mu1_p = np.clip(mu0_p + cate_raw, 0.03, 0.97)
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))
        elif ot == "rmst" and horizon is not None:
            mu0_p = np.clip(mu0_t + err_mult * 0.4 * scale * idx_v, 0.01 * horizon, 0.99 * horizon)
            mu1_p = np.clip(mu0_p + cate_raw, 0.01 * horizon, 0.99 * horizon)
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))
        else:
            mu0_p = mu0_t + err_mult * 0.4 * scale * idx_v
            mu1_p = mu0_p + cate_raw
            cate_p = mu1_p - mu0_p
            ate_p = float(np.mean(cate_p))

    se_v = float(truth.eif_se_n) if math.isfinite(float(truth.eif_se_n)) else 0.05 * scale
    hw = max(1.96 * se_v, abs(ate_p - float(truth.ate_pop)) + 0.04 * scale)
    # Build exact context projections satisfying schema.py S2/S3 & bounded range
    if ot == "binary":
        base_c0 = float(np.clip(0.5 - 0.5 * ate_p, 0.15, 0.85 - max(ate_p, 0.0)))
        amp_c = 0.05 if is_s3 else 0.0
    elif ot == "rmst" and horizon is not None:
        base_c0 = float(np.clip(0.5 * horizon - 0.5 * ate_p, 0.15 * horizon, 0.85 * horizon - max(ate_p, 0.0)))
        amp_c = 0.05 * horizon if is_s3 else 0.0
    else:
        base_c0 = 0.0
        amp_c = 0.1 * scale if is_s3 else 0.0
    alt = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_ctx)], dtype=np.float64)
    alt -= float(np.mean(alt))
    alt2 = np.linspace(-1.0, 1.0, n_ctx, dtype=np.float64)
    alt2 -= float(np.mean(alt2))
    m0_amp = 0.04 if ot == "binary" else (0.04 * horizon if (ot == "rmst" and horizon is not None) else 0.1 * scale)
    ctx_m0 = base_c0 + m0_amp * alt2
    if ot == "binary":
        ctx_m0 = np.clip(ctx_m0, 0.05, 0.90 - max(ate_p, 0.0))
    elif ot == "rmst" and horizon is not None:
        ctx_m0 = np.clip(ctx_m0, 0.05 * horizon, 0.90 * horizon - max(ate_p, 0.0))
    if is_s3:
        ctx_m1 = ctx_m0 + ate_p + amp_c * alt
        ctx_c = ctx_m1 - ctx_m0
        ate_p_eff = float(np.mean(ctx_c))
        ate_p = ate_p_eff
    else:
        ctx_m1 = ctx_m0 + ate_p
        ctx_c = np.full(n_ctx, ate_p, dtype=np.float64)
        cate_p = np.full(n_q, ate_p, dtype=np.float64)
        mu1_p = mu0_p + cate_p
    ctx_coh_err = float(abs(float(np.mean(ctx_c)) - ate_p))
    return CausalPrediction(
        mu0=mu0_p,
        mu1=mu1_p,
        cate=cate_p,
        propensity_q=np.full(n_q, 0.5),
        ate=ate_p,
        ate_se=se_v,
        ate_ci_low=float(ate_p - hw),
        ate_ci_high=float(ate_p + hw),
        extra={
            **diag_base,
            "abstained": False,
            "point_estimate_withheld": False,
            "abstention_reason": None,
            "cate_abstained": not is_s3,
            "cate_abstention_reason": None if is_s3 else "null_or_underpowered_cate",
            "selected_alpha": 1.0 if is_s3 else 0.0,
            "empirical_support_status": "supported_point_identified",
            "query_structural_supported": [True] * n_q,
            "ctx_ate_coherence_err": ctx_coh_err,
            "ctx_mu0_proj": ctx_m0.tolist(),
            "ctx_mu1_proj": ctx_m1.tolist(),
            "ctx_cate_proj": ctx_c.tolist(),
            "warnings": [],
            "feasibility": {
                "empirical_support_status": "supported_point_identified",
                "ate_feasible": True,
                "ate_abstained": False,
                "ate_abstention_reasons": [],
                "ate_warnings": [],
                "cate_feasible": is_s3,
                "cate_abstained": not is_s3,
                "cate_abstention_reason": None if is_s3 else "null_or_underpowered_cate",
                "cate_warnings": [],
                "metrics": feas_metrics,
            },
            "identification_bounds": None,
            "capture_state_shift": css_blk,
        },
    )


def test_astra_m1f_p0_03_real_dev_laws_zero_fit_wall_eif_and_both_serializers(
    tmp_path: Path,
) -> None:
    """P0-03 + P1-03 (M1f): Real-law, ZERO-FIT end-to-end integration over ALL 30 real `adv_r10_dev` laws
    (120 factual draws incl. ALL 8 real structural-wall draws with `truth.eif_se_n == +inf`, plus 24 paired
    numeric ablations) across BOTH dev & sealed serializers, BOTH in-memory & disk `compute_dev_scorecard`,
    BOTH `dev` & `d8_strict` profiles, AND historical `v35_base` releases on structural walls!"""
    from scripts.swarm import run_r10_sealed_eval as sealed_mod

    real_laws = adj._get_r10_dev_laws()
    real_manifest = adj._get_r10_dev_manifest()["manifest_sha256"]
    assert len(real_laws) == 30
    cand_recs: dict[str, dict[str, Any]] = {}
    v35_recs: dict[str, dict[str, Any]] = {}
    r9_recs: dict[str, dict[str, Any]] = {}
    wall_draw_count = 0
    ident_draw_count = 0

    for lw in real_laws:
        for d in lw.draws:
            st_raw, tr = lw.sample_draw(int(d))
            sdig = st_raw.input_digest()
            is_wall = not bool(lw.structurally_identified)
            if is_wall:
                assert math.isinf(float(tr.eif_se_n)) and float(tr.eif_se_n) > 0.0
                wall_draw_count += 1
            else:
                assert math.isfinite(float(tr.eif_se_n)) and float(tr.eif_se_n) > 0.0
                ident_draw_count += 1

            for variant, target_map, c_sha, est_cfg in (
                ("round10_unified", cand_recs, _SYNTH_CAND_COMMIT, _SYNTH_CAND_EST_CFG),
                ("v35_base", v35_recs, adj.FROZEN_R9_BASELINE_COMMIT, adj.FROZEN_V35_DEFAULT_CONFIG_SHA256),
                ("round9_unified", r9_recs, adj.FROZEN_R9_BASELINE_COMMIT, adj.FROZEN_R9_DEFAULT_CONFIG_SHA256),
            ):
                pred = _build_zero_fit_pred_for_real_dev_study(
                    lw,
                    st_raw,
                    tr,
                    variant=variant,
                    control_kind="factual",
                    release_on_wall=(variant == "v35_base"),
                )
                rec = adj._evaluate_single_prediction(
                    law=lw,
                    draw_idx=int(d),
                    control_kind="factual",
                    study=st_raw,
                    truth=tr,
                    pred=pred,
                    variant=variant,
                    runtime_sec=0.5,
                    commit_sha=c_sha,
                    study_digest=sdig,
                )
                assert rec["validation"]["validate_ok"] is True, (
                    f"Real-law zero-fit validate failed on {variant}/{lw.law_id}/d{d}: {rec['validation']['validate_error']}"
                )
                if is_wall:
                    assert rec["oracle"]["eif_se_n"] is None
                    assert rec["oracle"]["eif_se_available"] is False
                    assert rec["oracle"]["structurally_identified"] is False
                    # Verify BOTH dev & sealed serializers preserve canonical representation identically!
                    dev_ser = json.loads(json.dumps(adj._json_safe(rec), allow_nan=False))
                    sealed_ser = json.loads(json.dumps(sealed_mod._json_safe(rec), allow_nan=False))
                    assert dev_ser["oracle"]["eif_se_n"] is None and dev_ser["oracle"]["eif_se_available"] is False
                    assert sealed_ser["oracle"]["eif_se_n"] is None and sealed_ser["oracle"]["eif_se_available"] is False
                    if variant == "v35_base":
                        assert adj._is_valid_released(rec) is True
                        assert adj._validate_released_metrics_finite(rec) == []
                        coh_ok, coh_iss = adj._check_released_hard_coherence(rec)
                        assert coh_ok is True, f"v35 wall coherence issues: {coh_iss}"
                else:
                    assert isinstance(rec["oracle"]["eif_se_n"], float) and rec["oracle"]["eif_se_n"] > 0.0
                    assert rec["oracle"]["eif_se_available"] is True
                    assert rec["oracle"]["structurally_identified"] is True

                rec["suite"] = "adv_r10_dev"
                rec["seed"] = 0
                rec["overrides"] = {}
                rec["manifest_sha256"] = real_manifest
                rec["oci_tree_sha1"] = _SYNTH_CAND_OCI_TREE if variant == "round10_unified" else adj.FROZEN_R9_OCI_TREE_SHA1
                rec["estimator_config_sha256"] = est_cfg
                pref_dig = ""
                if variant == "round10_unified" and bool(lw.has_unseen_capture_shift) and st_raw.n_q >= 2:
                    k_pref = max(1, int(st_raw.n_q) // 2)
                    st_pref = adj._slice_study_query_prefix(st_raw, k_pref)
                    pref_dig = st_pref.input_digest()
                    # Prefix prediction matches exact first k_pref entries of full prediction
                    extra_pref = json.loads(json.dumps(pred.extra))
                    extra_pref["query_structural_supported"] = list(pred.extra["query_structural_supported"][:k_pref])
                    extra_pref["capture_state_shift"]["unseen_modality_capture_query_mask"] = list(
                        pred.extra["capture_state_shift"]["unseen_modality_capture_query_mask"][:k_pref]
                    )
                    extra_pref["capture_state_shift"]["unseen_joint_pattern_query_mask"] = list(
                        pred.extra["capture_state_shift"]["unseen_joint_pattern_query_mask"][:k_pref]
                    )
                    extra_pref["capture_state_shift"]["any_unseen_query_capture_state"] = bool(
                        any(extra_pref["capture_state_shift"]["unseen_modality_capture_query_mask"])
                        or any(extra_pref["capture_state_shift"]["unseen_joint_pattern_query_mask"])
                    )
                    pred_pref = CausalPrediction(
                        mu0=np.asarray(pred.mu0[:k_pref], dtype=np.float64),
                        mu1=np.asarray(pred.mu1[:k_pref], dtype=np.float64),
                        cate=np.asarray(pred.cate[:k_pref], dtype=np.float64),
                        propensity_q=np.asarray(pred.propensity_q[:k_pref], dtype=np.float64),
                        ate=float(pred.ate),
                        ate_se=float(pred.ate_se),
                        ate_ci_low=float(pred.ate_ci_low),
                        ate_ci_high=float(pred.ate_ci_high),
                        extra=extra_pref,
                    )
                    rec["capture_shift_batch_indep"] = adj._evaluate_capture_shift_batch_independence(
                        pred,
                        pred_pref,
                        k_prefix=k_pref,
                        full_study_input_digest=sdig,
                        prefix_study_input_digest=pref_dig,
                    )
                rec["checkpoint_config_sha256"] = adj._compute_checkpoint_config_sha256(
                    suite="adv_r10_dev",
                    variant=variant,
                    overrides={},
                    law_id=lw.law_id,
                    draw_idx=int(d),
                    control_kind="factual",
                    seed=0,
                    commit_sha=c_sha,
                    study_input_digest=sdig,
                    manifest_sha256=real_manifest,
                    estimator_config_sha256=est_cfg,
                    oci_tree_sha1=rec["oci_tree_sha1"],
                    prefix_study_input_digest=pref_dig,
                )
                target_map[rec["job_key"]] = rec

            if adj._law_has_numeric_ablations(lw):
                for ctrl_k in adj.NUMERIC_CONTROL_KINDS:
                    st_ctrl = adj._apply_control_to_study(
                        st_raw, law_id=lw.law_id, control_kind=ctrl_k, draw_idx=int(d)
                    )
                    sdig_c = st_ctrl.input_digest()
                    pred_c = _build_zero_fit_pred_for_real_dev_study(
                        lw, st_ctrl, tr, variant="round10_unified", control_kind=ctrl_k
                    )
                    rec_c = adj._evaluate_single_prediction(
                        law=lw,
                        draw_idx=int(d),
                        control_kind=ctrl_k,
                        study=st_ctrl,
                        truth=tr,
                        pred=pred_c,
                        variant="round10_unified",
                        runtime_sec=0.5,
                        commit_sha=_SYNTH_CAND_COMMIT,
                        study_digest=sdig_c,
                    )
                    rec_c["suite"] = "adv_r10_dev"
                    rec_c["seed"] = 0
                    rec_c["overrides"] = {}
                    rec_c["manifest_sha256"] = real_manifest
                    rec_c["oci_tree_sha1"] = _SYNTH_CAND_OCI_TREE
                    rec_c["estimator_config_sha256"] = _SYNTH_CAND_EST_CFG
                    rec_c["checkpoint_config_sha256"] = adj._compute_checkpoint_config_sha256(
                        suite="adv_r10_dev",
                        variant="round10_unified",
                        overrides={},
                        law_id=lw.law_id,
                        draw_idx=int(d),
                        control_kind=ctrl_k,
                        seed=0,
                        commit_sha=_SYNTH_CAND_COMMIT,
                        study_input_digest=sdig_c,
                        manifest_sha256=real_manifest,
                        estimator_config_sha256=_SYNTH_CAND_EST_CFG,
                        oci_tree_sha1=_SYNTH_CAND_OCI_TREE,
                        prefix_study_input_digest="",
                    )
                    cand_recs[rec_c["job_key"]] = rec_c

    assert wall_draw_count == 8 and ident_draw_count == 112
    assert len(cand_recs) == 144 and len(v35_recs) == 120 and len(r9_recs) == 120
    g6_full = _build_complete_synth_gate6_report()

    # (1) Real 30-law IN-MEMORY score_records passes 11111 + promotion_eligible=True!
    sc_mem = adj.score_records(
        cand_recs,
        v35_recs,
        r9_base_all=r9_recs,
        threshold_profile="dev",
        gate6_report=g6_full,
    )
    assert _gates_bits(sc_mem) == "11111", f"Real-law in-memory failed: {sc_mem['gates']}"
    assert sc_mem["promotion_eligible"] is True

    # (2) Real 30-law JSON DISK round-trip via compute_dev_scorecard passes 11111 + promotion_eligible=True!
    c_dir, b_dir, r9_dir = tmp_path / "real_c", tmp_path / "real_b", tmp_path / "real_r9"
    for d_p, rmap in ((c_dir, cand_recs), (b_dir, v35_recs), (r9_dir, r9_recs)):
        (d_p / "jobs").mkdir(parents=True)
        for jk, rv in rmap.items():
            adj._atomic_write_json(d_p / "jobs" / f"{jk}.json", rv)
        jman = adj._write_jobs_sha256_manifest(d_p)
        assert jman is not None
        adj._atomic_write_json(
            d_p / "run_meta.json",
            _make_clean_run_meta_for_records(
                rmap, jman["aggregate_sha256"], historical_baseline=(d_p is not c_dir)
            ),
        )
    sc_disk = adj.compute_dev_scorecard(
        c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full
    )
    assert _gates_bits(sc_disk) == "11111", f"Real-law disk failed: {sc_disk['gates']}"
    assert sc_disk["promotion_eligible"] is True

    # (3) Negative EIF availability checks on BOTH profiles (`dev` & `d8_strict`):
    for prof in ("dev", "d8_strict"):
        laws_s, cand_s, base_s, r9_s = _make_passing_profile_suite(prof)
        # Positive check with genuine wall convention (`eif_se_n=None, eif_se_available=False`):
        sc_ok_s = adj.score_records(cand_s, base_s, r9_base_all=r9_s, laws=laws_s, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_ok_s) == "11111" and sc_ok_s["promotion_eligible"] is True

        # (3a) Spoofing `structurally_identified=False, eif_se_available=False, eif_se_n=None` on an F4 law -> 00000!
        f4_k = next(f"{lw.law_id}__d{lw.draws[0]}__factual" for lw in laws_s if lw.stress_family == "F4")
        c_spoof = json.loads(json.dumps(cand_s))
        c_spoof[f4_k]["oracle"]["structurally_identified"] = False
        c_spoof[f4_k]["oracle"]["eif_se_available"] = False
        c_spoof[f4_k]["oracle"]["eif_se_n"] = None
        sc_sp = adj.score_records(c_spoof, base_s, r9_base_all=r9_s, laws=laws_s, threshold_profile=prof, gate6_report=g6_full)
        assert _gates_bits(sc_sp) == "00000" and sc_sp["promotion_eligible"] is False

        # (3b) Wall draw with raw `+inf`, `"Infinity"`, `0.0`, fabricated finite `0.1`, or `eif_se_available=True` -> 00000!
        wall_k = next(f"{lw.law_id}__d{lw.draws[0]}__factual" for lw in laws_s if not lw.structurally_identified)
        for bad_eif, bad_av in ((float("inf"), False), ("Infinity", False), (0.0, False), (0.1, True), (None, True)):
            c_wb = json.loads(json.dumps(cand_s))
            c_wb[wall_k]["oracle"]["eif_se_n"] = bad_eif
            c_wb[wall_k]["oracle"]["eif_se_available"] = bad_av
            sc_wb = adj.score_records(c_wb, base_s, r9_base_all=r9_s, laws=laws_s, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_wb) == "00000" and sc_wb["promotion_eligible"] is False


def test_astra_m1f_p2_01_03_04_exact_s2_ulp_run_meta_manifest_and_gate6_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD10-M1E-P2-01, P2-03, & P2-04 (M1f):
    - P2-01: Reject 1-ULP S2 ATE/CATE float64 discrepancy on BOTH strict variants & BOTH profiles;
    - P2-03: Reject completed score-only directories whose `run_meta.json` was removed;
    - P2-04: Reject coordinated explicit `manifest_sha256` conflicting with independent law manifest,
             AND reject Gate 6 reports omitting `estimator_config_sha256` or `oci_tree_sha1`!"""
    g6_full = _build_complete_synth_gate6_report()

    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        s2_key = next(
            k for k, r in cand.items() if r["validation"]["state"] == "S2" and k.endswith("__factual")
        )

        # (1) AUD10-M1E-P2-01: Move S2 ate_pred by 1 ULP and reconcile derived metrics -> 00000 on BOTH strict variants!
        for role_name in ("candidate", "r9"):
            c_u = json.loads(json.dumps(cand))
            r9_u = json.loads(json.dumps(r9))
            tgt = c_u[s2_key] if role_name == "candidate" else r9_u[s2_key]
            ate_orig = float(tgt["metrics"]["ate_pred"])
            ate_1ulp = float(np.nextafter(ate_orig, math.inf))
            assert ate_1ulp != ate_orig
            ora_t = tgt["oracle"]
            ap_t = float(ora_t["ate_pop"])
            sc_t = float(ora_t["outcome_scale"])
            cate_true = np.asarray(tgt["arrays"]["cate_true"], dtype=np.float64)
            cate_pred = np.asarray(tgt["arrays"]["cate_pred"], dtype=np.float64)
            tgt["metrics"]["ate_pred"] = ate_1ulp
            tgt["metrics"]["ate_err"] = float(ate_1ulp - ap_t)
            tgt["metrics"]["ate_abs_err"] = abs(float(ate_1ulp - ap_t))
            tgt["metrics"]["ate_abs_err_scaled"] = abs(float(ate_1ulp - ap_t)) / sc_t
            tgt["metrics"]["flat_pehe"] = float(np.sqrt(np.mean((ate_1ulp - cate_true) ** 2)))
            tgt["metrics"]["query_ate_diff"] = abs(float(np.mean(cate_pred)) - ate_1ulp)
            sc_ulp = adj.score_records(c_u, base, r9_base_all=r9_u, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_ulp) == "00000" and sc_ulp["promotion_eligible"] is False, (
                f"AUD10-M1E-P2-01 failed for {prof}/{role_name}"
            )

        # (2) AUD10-M1E-P2-04a: Substitute uniform bogus manifest across all 3 roles AND pass same bogus digest explicitly -> ValueError!
        alt_man = "d" * 64
        c_m = json.loads(json.dumps(cand))
        b_m = json.loads(json.dumps(base))
        r9_m = json.loads(json.dumps(r9))
        for rmap in (c_m, b_m, r9_m):
            for rec in rmap.values():
                rec["manifest_sha256"] = alt_man
                _stamp_synth_checkpoint_sha(rec)
        with pytest.raises(ValueError, match="disagrees with independent law manifest"):
            adj.score_records(
                c_m,
                b_m,
                r9_base_all=r9_m,
                laws=laws,
                threshold_profile=prof,
                manifest_sha256=alt_man,
                gate6_report=g6_full,
            )

        # (3) AUD10-M1E-P2-04b: Substitute uniform candidate config & omit Gate 6 estimator_config_sha256 (or oci_tree_sha1) -> ValueError!
        c_cfg = json.loads(json.dumps(cand))
        for rec in c_cfg.values():
            rec["estimator_config_sha256"] = "e" * 64
            _stamp_synth_checkpoint_sha(rec)
        g6_no_cfg = dict(g6_full)
        g6_no_cfg.pop("estimator_config_sha256")
        with pytest.raises(ValueError, match="missing required 'estimator_config_sha256'"):
            adj.score_records(c_cfg, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_no_cfg)

        g6_no_tree = dict(g6_full)
        g6_no_tree.pop("oci_tree_sha1")
        with pytest.raises(ValueError, match="missing required 'oci_tree_sha1'"):
            adj.score_records(cand, base, r9_base_all=r9, laws=laws, threshold_profile=prof, gate6_report=g6_no_tree)

    # (4) AUD10-M1E-P2-03: Mutate job, rebuild jobs_sha256_manifest.json, and remove run_meta.json -> ValueError!
    laws4, cand4, base4, r9_4 = _make_passing_profile_suite("dev")
    c_dir, b_dir, r9_dir = tmp_path / "p203_c", tmp_path / "p203_b", tmp_path / "p203_r9"
    for d_p, rmap in ((c_dir, cand4), (b_dir, base4), (r9_dir, r9_4)):
        (d_p / "jobs").mkdir(parents=True)
        for jk, rv in rmap.items():
            (d_p / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
        jman = adj._write_jobs_sha256_manifest(d_p)
        assert jman is not None
        (d_p / "run_meta.json").write_text(
            json.dumps(
                _make_clean_run_meta_for_records(
                    rmap, jman["aggregate_sha256"], historical_baseline=(d_p is not c_dir)
                )
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: laws4)
    monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
    sc_base_ok = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_base_ok) == "11111" and sc_base_ok["promotion_eligible"] is True

    # Mutate candidate job, rebuild jobs manifest, delete run_meta.json -> MUST FAIL!
    first_j = sorted(cand4)[0]
    jp = c_dir / "jobs" / f"{first_j}.json"
    jdoc = json.loads(jp.read_text(encoding="utf-8"))
    jdoc["runtime_sec"] = 99.0
    jp.write_text(json.dumps(jdoc), encoding="utf-8")
    adj._write_jobs_sha256_manifest(c_dir)
    (c_dir / "run_meta.json").unlink()
    with pytest.raises(ValueError, match="Missing required run_meta.json"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)


def test_astra_m1g_p2_02_missing_unavailable_eif_key_rejected_memory_disk_and_rescore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD10-M1F-P2-02 (M1g): Removing canonical `oracle['eif_se_n']` key on an unavailable structural-wall
    record (even with `structurally_identified=False` and `eif_se_available=False` intact) MUST fail
    across standalone `_validate_released_metrics_finite`, in-memory `score_records` (both profiles & all
    3 roles), disk `compute_dev_scorecard`, AND fresh mapping comparison!"""
    from scripts.swarm import run_r10_sealed_eval as sealed_mod

    g6_full = _build_complete_synth_gate6_report()
    for prof in ("dev", "d8_strict"):
        laws, cand, base, r9 = _make_passing_profile_suite(prof)
        wall_lw = next(lw for lw in laws if not lw.structurally_identified)
        wall_k = f"{wall_lw.law_id}__d{wall_lw.draws[0]}__factual"

        # (1) Standalone released-metric check on historical v35_base wall release with missing eif_se_n key!
        v35_wall_rel = _make_released_rec(
            wall_lw,
            int(wall_lw.draws[0]),
            variant="v35_base",
            commit_sha=adj.FROZEN_R9_BASELINE_COMMIT,
            state="S2",
        )
        assert v35_wall_rel["oracle"]["eif_se_n"] is None and v35_wall_rel["oracle"]["eif_se_available"] is False
        assert adj._validate_released_metrics_finite(v35_wall_rel) == []
        v35_wall_missing = json.loads(json.dumps(v35_wall_rel))
        del v35_wall_missing["oracle"]["eif_se_n"]
        assert "oracle.eif_se_n" in adj._validate_released_metrics_finite(v35_wall_missing)

        # (2) In-memory score_records rejects missing `eif_se_n` key on ALL 3 roles (`cand`, `v35`, `r9`)!
        for role_name in ("candidate", "v35", "r9"):
            cm = json.loads(json.dumps(cand))
            bm = json.loads(json.dumps(base))
            rm = json.loads(json.dumps(r9))
            tgt = cm if role_name == "candidate" else (bm if role_name == "v35" else rm)
            assert "eif_se_n" in tgt[wall_k]["oracle"] and tgt[wall_k]["oracle"]["eif_se_n"] is None
            del tgt[wall_k]["oracle"]["eif_se_n"]
            sc_m = adj.score_records(cm, bm, r9_base_all=rm, laws=laws, threshold_profile=prof, gate6_report=g6_full)
            assert _gates_bits(sc_m) == "00000" and sc_m["promotion_eligible"] is False, (
                f"AUD10-M1F-P2-02 failed in-memory for {prof}/{role_name}"
            )

    # (3) Disk-based compute_dev_scorecard with rebuilt manifest & matching run_meta rejects missing `eif_se_n` key!
    laws4, cand4, base4, r9_4 = _make_passing_profile_suite("dev")
    wall_k4 = next(f"{lw.law_id}__d{lw.draws[0]}__factual" for lw in laws4 if not lw.structurally_identified)
    monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: laws4)
    monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
    for role_name in ("candidate", "v35", "r9"):
        c_d = tmp_path / f"p202_{role_name}_c"
        b_d = tmp_path / f"p202_{role_name}_b"
        r_d = tmp_path / f"p202_{role_name}_r9"
        maps = {
            "candidate": json.loads(json.dumps(cand4)),
            "v35": json.loads(json.dumps(base4)),
            "r9": json.loads(json.dumps(r9_4)),
        }
        del maps[role_name][wall_k4]["oracle"]["eif_se_n"]
        for d_p, rmap in ((c_d, maps["candidate"]), (b_d, maps["v35"]), (r_d, maps["r9"])):
            (d_p / "jobs").mkdir(parents=True)
            for jk, rv in rmap.items():
                (d_p / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
            jman = adj._write_jobs_sha256_manifest(d_p)
            assert jman is not None
            (d_p / "run_meta.json").write_text(
                json.dumps(
                    _make_clean_run_meta_for_records(
                        rmap, jman["aggregate_sha256"], historical_baseline=(d_p is not c_d)
                    )
                ),
                encoding="utf-8",
            )
        sc_d = adj.compute_dev_scorecard(c_d, b_d, r9_base_dir=r_d, threshold_profile="dev", gate6_report=g6_full)
        assert _gates_bits(sc_d) == "00000" and sc_d["promotion_eligible"] is False, (
            f"AUD10-M1F-P2-02 failed on disk for {role_name}"
        )

    # (4) Fresh recursive mapping comparison also rejects omitted `eif_se_n` key!
    ora_canon = dict(cand4[wall_k4]["oracle"])
    ora_omit = dict(ora_canon)
    del ora_omit["eif_se_n"]
    ok_cmp, msg_cmp = sealed_mod._json_values_match(ora_omit, ora_canon, path="wall.oracle", tol=1e-9)
    assert ok_cmp is False and "eif_se_n" in msg_cmp


def test_aud10_m3_p1_03_contemporaneous_git_dirty_run_meta_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD10-M3-P1-03: Dev sweep runner captures fail-closed contemporaneous `git_dirty`
    telemetry (pre-run & post-run) in `run_meta.json`, handles clean/dirty/mid-run-dirty/
    non-git/in-repo-output cases accurately, rejects malformed or self-contradictory
    `git_dirty` fields in `run_meta.json`, and stays backward-compatible with legacy M1
    `run_meta.json` directories omitting `git_dirty`."""
    import subprocess

    def _init_temp_git_repo(repo_dir: Path) -> str:
        repo_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True)
        (repo_dir / "tracked.txt").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "add", "tracked.txt"], cwd=str(repo_dir), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_dir), check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()

    # (1) Unit tests of `_git_worktree_state` across clean, untracked, tracked-dirty, non-git, and output-dir cases
    non_git = tmp_path / "not_a_git_repo"
    non_git.mkdir()
    st_nogit = adj._git_worktree_state(non_git)
    assert st_nogit["git_dirty"] is True
    assert st_nogit["git_status_ok"] is False
    assert st_nogit["git_diff_sha256"] == "missing_git_dir"

    repo = tmp_path / "repo_unit"
    head_sha = _init_temp_git_repo(repo)
    st_clean = adj._git_worktree_state(repo)
    assert st_clean["git_dirty"] is False
    assert st_clean["git_status_ok"] is True
    assert st_clean["git_head"] == head_sha
    assert st_clean["git_modified_count"] == 0
    assert st_clean["git_diff_sha256"] == "clean"
    assert st_clean["untracked_files_count"] == 0
    assert st_clean["untracked_files_sha256"] == "none"

    # Untracked file inside repo marks git_dirty=True
    untr_f = repo / "stray.txt"
    untr_f.write_text("untracked\n", encoding="utf-8")
    st_untr = adj._git_worktree_state(repo)
    assert st_untr["git_dirty"] is True
    assert st_untr["untracked_files_count"] == 1
    assert adj._HEX64_STRICT_RE.match(st_untr["untracked_files_sha256"])
    untr_f.unlink()

    # Untracked runner artifacts inside ignore_untracked_output_dir are ignored ONLY when explicitly
    # listed in `allowed_job_filenames` (fail-closed default!), whereas foreign JSON files inside `jobs/`
    # and rogue non-runner files ALWAYS mark git_dirty=True!
    in_repo_out = repo / "sweep_out"
    (in_repo_out / "jobs").mkdir(parents=True)
    (in_repo_out / "jobs" / "law1__d0__factual.json").write_text("{}", encoding="utf-8")
    (in_repo_out / "jobs_sha256_manifest.json").write_text("{}", encoding="utf-8")
    assert adj._git_worktree_state(repo)["git_dirty"] is True
    # Fail-closed when allowed_job_filenames is omitted: jobs/*.json is NOT excluded!
    assert adj._git_worktree_state(repo, ignore_untracked_output_dir=in_repo_out)["git_dirty"] is True
    assert (
        adj._git_worktree_state(
            repo,
            ignore_untracked_output_dir=in_repo_out,
            allowed_job_filenames=frozenset({"law1__d0__factual.json"}),
            allowed_root_filenames=frozenset({"jobs_sha256_manifest.json"}),
        )["git_dirty"]
        is False
    )
    # Foreign JSON file inside jobs/ MUST mark git_dirty=True!
    foreign_json = in_repo_out / "jobs" / "foreign_extra.json"
    foreign_json.write_text("{}", encoding="utf-8")
    assert (
        adj._git_worktree_state(
            repo,
            ignore_untracked_output_dir=in_repo_out,
            allowed_job_filenames=frozenset({"law1__d0__factual.json"}),
            allowed_root_filenames=frozenset({"jobs_sha256_manifest.json"}),
        )["git_dirty"]
        is True
    )
    foreign_json.unlink()
    rogue_py = in_repo_out / "rogue.py"
    rogue_py.write_text("print(1)\n", encoding="utf-8")
    assert (
        adj._git_worktree_state(
            repo,
            ignore_untracked_output_dir=in_repo_out,
            allowed_job_filenames=frozenset({"law1__d0__factual.json"}),
            allowed_root_filenames=frozenset({"jobs_sha256_manifest.json"}),
        )["git_dirty"]
        is True
    )
    rogue_py.unlink()

    # Tracked modification marks git_dirty=True with 64-hex diff digest even when ignore_untracked_output_dir is set
    (repo / "tracked.txt").write_text("modified\n", encoding="utf-8")
    st_mod = adj._git_worktree_state(repo, ignore_untracked_output_dir=in_repo_out)
    assert st_mod["git_dirty"] is True
    assert st_mod["git_modified_count"] >= 1
    assert adj._HEX64_STRICT_RE.match(st_mod["git_diff_sha256"])

    # (2) End-to-end `adj.main()` execution writes contemporaneous `git_dirty` into `run_meta.json`
    laws4, cand4, _base4, _r9_4 = _make_passing_profile_suite("dev")
    first_lw = laws4[0]
    first_draw = int(first_lw.draws[0])
    first_jk = f"{first_lw.law_id}__d{first_draw}__factual"
    sample_rec = json.loads(json.dumps(cand4[first_jk]))

    def _run_mini_sweep(
        repo_dir: Path,
        out_dir: Path,
        *,
        dirty_mid_run: bool = False,
    ) -> dict[str, Any]:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()
        monkeypatch.setattr(adj, "REPO_ROOT", repo_dir)
        monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: (first_lw,))
        monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
        monkeypatch.setattr(adj, "_git_oci_tree_sha1", lambda ref="HEAD": _SYNTH_CAND_OCI_TREE)
        monkeypatch.setattr(adj, "_build_estimator", lambda variant, overrides: object())
        monkeypatch.setattr(adj, "_compute_estimator_config_sha256", lambda est, variant: _SYNTH_CAND_EST_CFG)

        def _fake_worker(task: dict[str, Any]) -> dict[str, Any]:
            rec = json.loads(json.dumps(sample_rec))
            rec["commit_sha"] = task["commit_sha"]
            rec["oci_tree_sha1"] = task["oci_tree_sha1"]
            rec["manifest_sha256"] = task["manifest_sha256"]
            _stamp_synth_checkpoint_sha(rec)
            Path(task["ckpt_path"]).write_text(json.dumps(rec), encoding="utf-8")
            if dirty_mid_run:
                (repo_dir / "tracked.txt").write_text("mid-run edit\n", encoding="utf-8")
            return {
                "job_key": first_jk,
                "status": "ok",
                "state": rec["validation"]["state"],
                "resumed": False,
                "runtime_sec": 0.01,
            }

        monkeypatch.setattr(adj, "_worker_run_job", _fake_worker)
        monkeypatch.setattr(
            adj,
            "compute_dev_scorecard",
            lambda *a, **kw: {"candidate": {"commit_sha": head, "variant": "round10_unified"}},
        )
        monkeypatch.setattr(adj, "_write_scorecard_artifacts", lambda out_d, sc: None)
        rc = adj.main(
            [
                "--variant",
                "round10_unified",
                "--output-dir",
                str(out_dir),
                "--workers",
                "1",
                "--no-numeric-ablations",
                "--laws",
                first_lw.law_id,
                "--draws",
                str(first_draw),
            ]
        )
        assert rc == 0
        return json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))

    # (2a) Clean repo + out_dir outside repo -> git_dirty is exact False
    repo_clean = tmp_path / "repo_clean"
    head_clean = _init_temp_git_repo(repo_clean)
    rm_clean = _run_mini_sweep(repo_clean, tmp_path / "out_clean_external")
    assert rm_clean["git_dirty"] is False
    assert rm_clean["git_dirty_start"] is False
    assert rm_clean["git_dirty_end"] is False
    assert rm_clean["git_head_start"] == head_clean
    assert rm_clean["git_head_end"] == head_clean
    assert rm_clean["git_head_matches_commit_sha"] is True
    assert rm_clean["git_modified_count"] == 0
    assert rm_clean["git_diff_sha256_start"] == "clean"
    assert rm_clean["git_diff_sha256_end"] == "clean"
    assert rm_clean["untracked_files_count_start"] == 0
    assert rm_clean["untracked_files_sha256_start"] == "none"
    assert isinstance(rm_clean["started_utc"], str) and isinstance(rm_clean["finished_utc"], str)

    # (2b) Clean repo + out_dir INSIDE repo -> git_dirty is still exact False (runner's own outputs excluded post-run)
    repo_in = tmp_path / "repo_in_out"
    _init_temp_git_repo(repo_in)
    rm_in = _run_mini_sweep(repo_in, repo_in / "dev_sweep_out")
    assert rm_in["git_dirty"] is False
    assert rm_in["git_dirty_start"] is False
    assert rm_in["git_dirty_end"] is False

    # (2c) Dirty repo at launch -> git_dirty is exact True
    repo_dirty = tmp_path / "repo_dirty"
    _init_temp_git_repo(repo_dirty)
    (repo_dirty / "tracked.txt").write_text("dirty before start\n", encoding="utf-8")
    rm_dirty = _run_mini_sweep(repo_dirty, tmp_path / "out_dirty_external")
    assert rm_dirty["git_dirty"] is True
    assert rm_dirty["git_dirty_start"] is True
    assert rm_dirty["git_dirty_end"] is True
    assert rm_dirty["git_modified_count"] >= 1
    assert adj._HEX64_STRICT_RE.match(rm_dirty["git_diff_sha256_start"])

    # (2d) Clean at start, edited mid-run -> git_dirty is True (start=False, end=True)
    repo_mid = tmp_path / "repo_mid_dirty"
    _init_temp_git_repo(repo_mid)
    rm_mid = _run_mini_sweep(repo_mid, tmp_path / "out_mid_external", dirty_mid_run=True)
    assert rm_mid["git_dirty"] is True
    assert rm_mid["git_dirty_start"] is False
    assert rm_mid["git_dirty_end"] is True
    assert rm_mid["git_diff_sha256_start"] == "clean"
    assert adj._HEX64_STRICT_RE.match(rm_mid["git_diff_sha256_end"])

    # (3) `_verify_jobs_sha256_manifest` enforces mandatory contemporary telemetry on candidates
    # and strict bool/consistency checks, while preserving narrow archival baseline exemption.
    chk_dir = tmp_path / "chk_run_meta"
    (chk_dir / "jobs").mkdir(parents=True)
    jp = chk_dir / "jobs" / f"{first_jk}.json"
    raw_b = json.dumps(sample_rec).encode("utf-8")
    jp.write_bytes(raw_b)
    jman = adj._write_jobs_sha256_manifest(chk_dir)
    assert jman is not None
    agg = jman["aggregate_sha256"]
    fhashes = {first_jk: hashlib.sha256(raw_b).hexdigest()}
    recs = {first_jk: sample_rec}

    # Candidate run_meta omitting forward git telemetry is REJECTED (no exemption for round10_unified!)
    (chk_dir / "run_meta.json").write_text(json.dumps({"jobs_manifest_sha256": agg, "n_errors": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing_required_contemporary_git_telemetry"):
        adj._verify_jobs_sha256_manifest(chk_dir, recs, fhashes, require_manifest=True)

    # Clean post-fix candidate run_meta matching records' commit_sha passes
    cand_csha = str(sample_rec["commit_sha"])
    clean_rm = {
        "variant": "round10_unified",
        "commit_sha": cand_csha,
        "oci_tree_sha1": str(sample_rec["oci_tree_sha1"]),
        "jobs_manifest_sha256": agg,
        "n_errors": 0,
        "git_dirty": False,
        "git_dirty_start": False,
        "git_dirty_end": False,
        "git_head_start": cand_csha,
        "git_head_end": cand_csha,
        "git_head_matches_commit_sha": True,
        "git_modified_count": 0,
        "git_diff_sha256_start": "clean",
        "git_diff_sha256_end": "clean",
        "untracked_files_count_start": 0,
        "untracked_files_sha256_start": "none",
    }
    (chk_dir / "run_meta.json").write_text(json.dumps(clean_rm), encoding="utf-8")
    assert adj._verify_jobs_sha256_manifest(chk_dir, recs, fhashes, require_manifest=True, require_clean_git=True) == agg

    # Non-boolean git_dirty rejected
    for bad_val in ("false", 0, None, "True"):
        bad_rm = dict(clean_rm, git_dirty=bad_val)
        (chk_dir / "run_meta.json").write_text(json.dumps(bad_rm), encoding="utf-8")
        with pytest.raises(ValueError, match="non_bool_git_dirty"):
            adj._verify_jobs_sha256_manifest(chk_dir, recs, fhashes, require_manifest=True)

    # Self-contradictory payloads rejected (including head_matches contradicting commit_sha!)
    for bad_overrides in (
        {"git_dirty": False, "git_dirty_start": True},
        {"git_dirty": False, "git_dirty_end": True},
        {"git_dirty": False, "git_head_start": "a" * 40, "git_head_end": "b" * 40, "git_head_matches_commit_sha": False},
        {"git_dirty": False, "git_diff_sha256_end": "c" * 64},
        {"git_dirty": False, "git_modified_count": 1},
        {"git_dirty": False, "untracked_files_count_start": 1},
        {"git_dirty": False, "untracked_files_sha256_start": "d" * 64},
        {"git_head_start": "a" * 40, "git_head_end": "a" * 40, "git_head_matches_commit_sha": True},
    ):
        bad_rm = dict(clean_rm, **bad_overrides)
        (chk_dir / "run_meta.json").write_text(json.dumps(bad_rm), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid run_meta.json git telemetry"):
            adj._verify_jobs_sha256_manifest(chk_dir, recs, fhashes, require_manifest=True)


def test_aud10_m3_c2_p1_01_score_only_provenance_enforcement_and_narrow_baseline_exemption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUD10-M3-C2-P1-01: Score-only candidate authentication MUST fail closed when
    `git_head_start`/`git_head_end` disagree with `commit_sha`, `git_head_matches_commit_sha=False`,
    `git_dirty`/`git_dirty_start`/`git_dirty_end` is True, or candidate forward telemetry is
    missing/incomplete, while preserving a narrowly identified omission exception strictly for
    archival M1 baselines (`v35_base`/`round9_unified` at `FROZEN_R9_OCI_TREE_SHA1`)."""
    g6_full = _build_complete_synth_gate6_report()
    laws4, cand4, base4, r9_4 = _make_passing_profile_suite("dev")
    monkeypatch.setattr(adj, "_get_r10_dev_laws", lambda: laws4)
    monkeypatch.setattr(adj, "_get_r10_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})

    c_dir = tmp_path / "c2_cand"
    b_dir = tmp_path / "c2_v35"
    r9_dir = tmp_path / "c2_r9"
    jman_by_dir: dict[Path, dict[str, Any]] = {}
    for d_p, rmap in ((c_dir, cand4), (b_dir, base4), (r9_dir, r9_4)):
        (d_p / "jobs").mkdir(parents=True)
        for jk, rv in rmap.items():
            (d_p / "jobs" / f"{jk}.json").write_text(json.dumps(rv), encoding="utf-8")
        jm = adj._write_jobs_sha256_manifest(d_p)
        assert jm is not None
        jman_by_dir[d_p] = jm
        # Candidate gets full contemporary clean telemetry; archival M1 baselines omit telemetry!
        (d_p / "run_meta.json").write_text(
            json.dumps(
                _make_clean_run_meta_for_records(
                    rmap, jm["aggregate_sha256"], historical_baseline=(d_p is not c_dir)
                )
            ),
            encoding="utf-8",
        )

    # (1) Baseline clean contemporary candidate + historical archival M1 baselines PASSES 11111!
    sc_ok = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_ok) == "11111"
    assert sc_ok["promotion_eligible"] is True
    assert sc_ok["candidate"]["git_telemetry_authenticated"] is True
    assert sc_ok["candidate"]["git_dirty"] is False
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_ok["gates"][gk]["checks"]["candidate_variant_authenticated"] is True

    orig_cand_rm = json.loads((c_dir / "run_meta.json").read_text(encoding="utf-8"))
    superseded_sha = "752cbd8a91c3fe44e3c40da8993060dd45f3f479"
    assert superseded_sha != orig_cand_rm["commit_sha"]

    # (2) Exact Astra Cycle-2 attack: mutate git_head_start/end to superseded Cycle-1 commit AND
    # set git_head_matches_commit_sha=False (keeping git_dirty=False) -> MUST fail candidate auth!
    rm_astra_c2 = dict(
        orig_cand_rm,
        git_head_start=superseded_sha,
        git_head_end=superseded_sha,
        git_head_matches_commit_sha=False,
    )
    (c_dir / "run_meta.json").write_text(json.dumps(rm_astra_c2), encoding="utf-8")
    sc_atk = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_atk) == "00000"
    assert sc_atk["promotion_eligible"] is False
    assert sc_atk["candidate"]["git_telemetry_authenticated"] is False
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_atk["gates"][gk]["checks"]["candidate_variant_authenticated"] is False

    # Also verify via CLI `--score-only` path!
    g6_p = tmp_path / "g6_c2.json"
    g6_p.write_text(json.dumps(g6_full), encoding="utf-8")
    rc_cli = adj.main(
        [
            "--score-only",
            "--output-dir",
            str(c_dir),
            "--baseline-dir",
            str(b_dir),
            "--r9-baseline-dir",
            str(r9_dir),
            "--gate6-json",
            str(g6_p),
        ]
    )
    assert rc_cli == 0
    sc_cli = json.loads((c_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert _gates_bits(sc_cli) == "00000" and sc_cli["promotion_eligible"] is False
    for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_cli["gates"][gk]["checks"]["candidate_variant_authenticated"] is False

    # (3) Explicit dirty candidate (start dirty, end dirty, or head moved mid-run) -> candidate_variant_authenticated=False!
    for dirty_rm in (
        dict(orig_cand_rm, git_dirty=True, git_dirty_start=True, git_dirty_end=True, git_modified_count=1, git_diff_sha256_start="a" * 64, git_diff_sha256_end="a" * 64),
        dict(orig_cand_rm, git_dirty=True, git_dirty_start=False, git_dirty_end=True, git_modified_count=1, git_diff_sha256_end="b" * 64),
        dict(orig_cand_rm, git_dirty=True, git_dirty_start=False, git_dirty_end=False, git_head_end=superseded_sha, git_head_matches_commit_sha=False),
    ):
        (c_dir / "run_meta.json").write_text(json.dumps(dirty_rm), encoding="utf-8")
        sc_dirty = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
        assert _gates_bits(sc_dirty) == "00000" and sc_dirty["promotion_eligible"] is False
        assert sc_dirty["candidate"]["git_telemetry_authenticated"] is False
        for gk in ("gate1", "gate2", "gate3", "gate4", "gate5"):
            assert sc_dirty["gates"][gk]["checks"]["candidate_variant_authenticated"] is False

    # (4) Missing or partial candidate forward telemetry -> ValueError in compute_dev_scorecard!
    rm_stripped = {
        k: v for k, v in orig_cand_rm.items() if k not in adj._REQUIRED_CONTEMPORARY_GIT_TELEMETRY_KEYS
    }
    (c_dir / "run_meta.json").write_text(json.dumps(rm_stripped), encoding="utf-8")
    with pytest.raises(ValueError, match="missing_required_contemporary_git_telemetry"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)

    rm_partial = dict(orig_cand_rm)
    del rm_partial["git_head_end"]
    (c_dir / "run_meta.json").write_text(json.dumps(rm_partial), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete_contemporary_git_telemetry"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)

    # (5) Contradictory head_matches=True with superseded git_head_start/end -> ValueError!
    rm_lie = dict(orig_cand_rm, git_head_start=superseded_sha, git_head_end=superseded_sha, git_head_matches_commit_sha=True)
    (c_dir / "run_meta.json").write_text(json.dumps(rm_lie), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent_git_head_matches_commit_sha"):
        adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)

    # (6) Narrow baseline exemption does NOT permit dirty or tampered baseline telemetry!
    (c_dir / "run_meta.json").write_text(json.dumps(orig_cand_rm), encoding="utf-8")
    orig_b_rm = json.loads((b_dir / "run_meta.json").read_text(encoding="utf-8"))
    dirty_b_rm = dict(
        _make_clean_run_meta_for_records(base4, jman_by_dir[b_dir]["aggregate_sha256"], historical_baseline=False),
        git_dirty=True,
        git_dirty_start=True,
        git_dirty_end=True,
        git_modified_count=1,
        git_diff_sha256_start="f" * 64,
        git_diff_sha256_end="f" * 64,
    )
    (b_dir / "run_meta.json").write_text(json.dumps(dirty_b_rm), encoding="utf-8")
    sc_bad_b = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_bad_b) == "00000" and sc_bad_b["promotion_eligible"] is False
    # Restoring archival M1 baseline run_meta restores 11111!
    (b_dir / "run_meta.json").write_text(json.dumps(orig_b_rm), encoding="utf-8")
    sc_restored = adj.compute_dev_scorecard(c_dir, b_dir, r9_base_dir=r9_dir, threshold_profile="dev", gate6_report=g6_full)
    assert _gates_bits(sc_restored) == "11111" and sc_restored["promotion_eligible"] is True





