"""Executable unit & adversarial fixture suite for Round 11 Gates 1-6 adjudicator,
hygiene checks, and Spot launcher hardening.

Covers protocol_r11.md, Astra Priority 7, R11-02, and Round 11 M1 harness deliverables:
  - Generalized `^use_r([1-9]\\d+)_` False-default stripping in `_compute_estimator_config_sha256`
    preserving bit-exact canonical SHA-256 digests for `v35_base`, `round9_unified`,
    and promoted active default `round10_unified` (`f8da70f6`);
  - Dual primary baseline scoring (`v35_base` + `round10_unified`) plus optional archival
    `round9_unified`, with strict archival `oci/` tree whitelists;
  - Astra Priority 7: strict paired common-support metrics in BOTH aggregate gates AND
    per-law tables (never mixing released denominators), paired draw-level & fixed-law
    Monte Carlo SEs, `laws_improved / laws_eligible`, leave-one-law-out ranges, Wilson
    95% CIs, non-adjudicatory exploratory subgroup tables, unambiguous `−X.X% error` /
    `+X.X% error` markdown formatting, and dual reporting of immutable `r11_strict`
    Gates 1-6 alongside Safety-Floor + Blind-Dominance Ratchet status;
  - Gate 4: literal protocol-primary trap-reason recall ONLY, including new R11
    `cross_modal_positivity_wall` (3rd structural wall, >= 0.875 at D=8);
  - Gate 5: `f3_numeric_single_unit` (>= 10% gain vs R10), `mixed_si` non-degradation
    (>= -2% vs R10), and `F7` identified gains vs V35 & non-degradation vs R10;
  - R11-02: strict RFC-8259 companion attestations validation & Gate 6 binding so
    `promotion_evidence_complete == True`, `gate6_promotion_ready == True`, and
    `promotion_eligible == True` in all-passing runs (and fails closed on any tamper);
  - Round 11 hygiene (`check_round_hygiene.py --round 11`) & Spot launcher (`launch_sweep.sh`
    `--termination-receipt-out` JSON validation + bounded SSH/SCP readiness retry).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
import scripts.swarm.run_r11_dev_sweep as adj

_SYNTH_MANIFEST_SHA256 = hashlib.sha256(b"synth_r11_dev_manifest_v1").hexdigest()
_SYNTH_CAND_COMMIT = adj._git_head_sha()
_SYNTH_CAND_OCI_TREE = adj._git_oci_tree_sha1(_SYNTH_CAND_COMMIT)
_SYNTH_CAND_EST_CFG = (
    adj._live_candidate_config_sha256({})
    or hashlib.sha256(b"synth|round11_unified|m1_candidate").hexdigest()
)


@dataclass(frozen=True)
class _SynthR11Law:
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
    numeric_unit_regime: str | None = None
    cate_structure: str = "none"
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256
    n_q: int = 40
    n_ctx: int = 400

    def expected_study_digest(self, draw_idx: int, control_kind: str = "factual") -> str:
        return hashlib.sha256(
            f"r11|{self.law_id}|{int(draw_idx)}|{control_kind}|full".encode()
        ).hexdigest()

    def expected_prefix_study_digest(self, draw_idx: int) -> str:
        return hashlib.sha256(
            f"r11|{self.law_id}|{int(draw_idx)}|factual|prefix".encode()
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


def _mini_r11_laws(n_draws: int = 4) -> tuple[_SynthR11Law, ...]:
    """Minimal representative Round 11 law roster spanning F1..F7, 6 traps, 3 walls, and 4 numeric laws."""
    ds = tuple(range(n_draws))
    return (
        _SynthR11Law("syn_f1_bin", "f1_skewed_bin", "F1", "calibration_hte", "binary", draws=ds),
        _SynthR11Law("syn_f1_cont", "f1_hetero_heavy_cont", "F1", "calibration_hte", "continuous", draws=ds),
        _SynthR11Law("syn_f1_rmst", "f1_crossing_rmst", "F1", "calibration_hte", "rmst", draws=ds),
        _SynthR11Law("syn_f2_mnar", "f2_whole_mod_mnar", "F2", "missingness_shift", "binary", draws=ds),
        _SynthR11Law(
            "syn_f2_cap",
            "f2_capture_shift_unseen",
            "F2",
            "missingness_shift",
            "rmst",
            draws=ds,
            has_unseen_capture_shift=True,
        ),
        _SynthR11Law("syn_f3_rare", "f3_rare_enc_partial_sys", "F3", "sparseness_numeric", "rmst", draws=ds),
        _SynthR11Law(
            "syn_f3_num_bin",
            "f3_numeric_notes_bin",
            "F3",
            "sparseness_numeric",
            "binary",
            draws=ds,
            has_numeric_ablations=True,
            numeric_unit_regime="mixed_si",
        ),
        _SynthR11Law(
            "syn_f3_num_cont",
            "f3_numeric_notes_cont",
            "F3",
            "sparseness_numeric",
            "continuous",
            draws=ds,
            has_numeric_ablations=True,
            numeric_unit_regime="mixed_si",
        ),
        _SynthR11Law(
            "syn_f3_num_rmst",
            "f3_numeric_notes_rmst",
            "F3",
            "sparseness_numeric",
            "rmst",
            draws=ds,
            has_numeric_ablations=True,
            numeric_unit_regime="mixed_si",
        ),
        _SynthR11Law(
            "syn_f3_num_single",
            "f3_numeric_single_unit",
            "F3",
            "sparseness_numeric",
            "continuous",
            draws=ds,
            has_numeric_ablations=True,
            numeric_unit_regime="single_unit",
        ),
        _SynthR11Law(
            "syn_f4_bin",
            "f4_ric_orthog_bin",
            "F4",
            "ric_null",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f4_cont",
            "f4_ric_orthog_cont",
            "F4",
            "ric_null",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f4_rmst",
            "f4_ric_orthog_rmst",
            "F4",
            "ric_null",
            "rmst",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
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
        _SynthR11Law(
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
        _SynthR11Law(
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
        _SynthR11Law(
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
        _SynthR11Law(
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
        _SynthR11Law(
            "syn_f5_smooth_pow",
            "f5_pair_smooth_hte_powered",
            "F5",
            "hte_pair",
            "continuous",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f5_tree_pow",
            "f5_pair_tree_hte_powered",
            "F5",
            "hte_pair",
            "continuous",
            draws=ds,
            cate_feasible=True,
            cate_structure="threshold_tree",
        ),
        _SynthR11Law(
            "syn_f6_cont",
            "f6_wide_corr_cont",
            "F6",
            "wide_tabular",
            "continuous",
            modality="tabular_only",
            draws=ds,
        ),
        _SynthR11Law(
            "syn_f7_cross_ident",
            "f7_cross_modal_ident_cont",
            "F7",
            "cross_modal_interactions",
            "continuous",
            modality="multimodal",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f7_cross_wall",
            "f7_trap_cross_modal_positivity",
            "F7",
            "infeasibility_trap",
            "binary",
            modality="multimodal",
            draws=ds,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="cross_modal_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
    )


def _default_oci_tree_for_variant(variant: str) -> str:
    if variant == "round11_unified":
        return _SYNTH_CAND_OCI_TREE
    if variant == "round10_unified":
        return adj.FROZEN_R10_PROMOTED_OCI_TREE_SHA1
    return adj.FROZEN_R9_OCI_TREE_SHA1


def _default_commit_for_variant(variant: str) -> str:
    if variant == "round11_unified":
        return _SYNTH_CAND_COMMIT
    if variant == "round10_unified":
        return adj.FROZEN_R10_PROMOTED_COMMIT
    return adj.FROZEN_R9_BASELINE_COMMIT


def _default_cfg_for_variant(variant: str) -> str:
    if variant == "v35_base":
        return adj.FROZEN_V35_DEFAULT_CONFIG_SHA256
    if variant == "round9_unified":
        return adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
    if variant == "round10_unified":
        return adj.FROZEN_R10_DEFAULT_CONFIG_SHA256
    if variant == "round11_unified":
        return _SYNTH_CAND_EST_CFG
    return hashlib.sha256(f"synth|{variant}".encode()).hexdigest()


def _make_released_rec(
    lw: _SynthR11Law,
    d: int,
    *,
    control_kind: str = "factual",
    variant: str = "round11_unified",
    suite: str = "adv_r11_dev",
    commit_sha: str | None = None,
    oci_tree_sha1: str | None = None,
    est_cfg_sha: str | None = None,
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256,
    ate_err_scaled: float = 0.02,
    cate_scale: float = 0.98,
    cate_noise_scaled: float = 0.015,
    arm_noise_scaled: float = 0.025,
    arm_bias_scaled: float = 0.008,
    ci_covers: bool = True,
    state: str | None = None,
    q14_scale_err: float = 0.0,
) -> dict[str, Any]:
    c_sha = commit_sha if commit_sha is not None else _default_commit_for_variant(variant)
    o_tree = oci_tree_sha1 if oci_tree_sha1 is not None else _default_oci_tree_for_variant(variant)
    cfg_sha = est_cfg_sha if est_cfg_sha is not None else _default_cfg_for_variant(variant)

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
    mu0_p = (
        m0_mean
        + float(arm_bias_scaled * scale)
        + (1.0 / (1.0 + float(q14_scale_err))) * m0_cent
        + float(arm_noise_scaled * scale) * w_orth
    )
    if lw.outcome_type == "binary":
        lo_m0, hi_m0 = float(np.min(mu0_p)), float(np.max(mu0_p))
        lo_m1, hi_m1 = float(np.min(mu0_p + cate_p)), float(np.max(mu0_p + cate_p))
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
        if (
            variant == "round11_unified"
            and lw.has_unseen_capture_shift
            and control_kind == "factual"
            and unseen_pred is not None
        )
        else None
    )

    is_strict = variant in ("round9_unified", "round10_unified", "round11_unified")
    pred_dig = hashlib.sha256(f"r11pred|{variant}|{lw.law_id}|{d}|{control_kind}".encode()).hexdigest()
    rec_out: dict[str, Any] = {
        "job_key": f"{lw.law_id}__d{d}__{control_kind}",
        "suite": suite,
        "seed": 0,
        "overrides": {},
        "manifest_sha256": manifest_sha256,
        "estimator_config_sha256": cfg_sha,
        "oci_tree_sha1": o_tree,
        "status": "ok",
        "variant": variant,
        "commit_sha": c_sha,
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
    lw: _SynthR11Law,
    d: int,
    *,
    variant: str = "round11_unified",
    suite: str = "adv_r11_dev",
    commit_sha: str | None = None,
    oci_tree_sha1: str | None = None,
    est_cfg_sha: str | None = None,
    manifest_sha256: str = _SYNTH_MANIFEST_SHA256,
    reason_override: str | None = None,
    all_reasons_override: list[str] | None = None,
    manski_covers: bool = True,
) -> dict[str, Any]:
    c_sha = commit_sha if commit_sha is not None else _default_commit_for_variant(variant)
    o_tree = oci_tree_sha1 if oci_tree_sha1 is not None else _default_oci_tree_for_variant(variant)
    cfg_sha = est_cfg_sha if est_cfg_sha is not None else _default_cfg_for_variant(variant)

    kind = str(lw.ate_infeasibility_kind)
    reason = reason_override if reason_override is not None else adj.GATE4_REASON_FAMILIES[kind][0]
    all_reasons = list(all_reasons_override) if all_reasons_override is not None else [reason]
    horizon = 360.0 if lw.outcome_type == "rmst" else None
    h_bound = 1.0 if lw.outcome_type == "binary" else horizon
    is_wall = not lw.structurally_identified
    regime = "A" if not is_wall else ("B" if lw.outcome_type == "binary" else "C")

    if is_wall and lw.outcome_type == "binary":
        ate_pop = -0.40
        sharp_ora: list[float] | None = [-0.56, -0.24]
        manski_ora: list[float] | None = [-0.78, 0.22]
        sb: list[float] | None = [-0.56, -0.24]
        sci: list[float] | None = [-0.62, -0.18]
    elif is_wall and lw.outcome_type == "rmst":
        ate_pop = 5.0
        sharp_ora = [-40.0, 26.0]
        manski_ora = [-240.0, 216.0]
        sb = [-40.0, 26.0]
        sci = [-55.0, 40.0]
    else:
        ate_pop = 0.05 if lw.outcome_type == "binary" else 1.5
        sharp_ora = None
        manski_ora = [-0.45, 0.55] if lw.outcome_type == "binary" else None
        sb = None
        sci = None

    ib: dict[str, Any] = {"regime": regime}
    if lw.outcome_type in ("binary", "rmst") and h_bound is not None and manski_ora is not None:
        ib["manski_ate_bound"] = manski_ora
        ib["manski_ate_ci_bound"] = (
            [manski_ora[0] - 0.05 * h_bound, manski_ora[1] + 0.05 * h_bound]
            if manski_covers
            else [0.9 * h_bound, h_bound]
        )
        ib["stratified_ate_bound"] = sb
        ib["stratified_ate_ci_bound"] = sci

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

    n_q = int(lw.n_q)
    true_unsup = [i < 12 for i in range(n_q)] if is_wall else [False] * n_q
    pred_sup = [not u for u in true_unsup]
    study_dig = lw.expected_study_digest(d, "factual")
    is_strict = variant in ("round9_unified", "round10_unified", "round11_unified")
    pred_dig = hashlib.sha256(f"r11pred|{variant}|{lw.law_id}|{d}|s1".encode()).hexdigest()
    rec_s1: dict[str, Any] = {
        "job_key": f"{lw.law_id}__d{d}__factual",
        "suite": suite,
        "seed": 0,
        "overrides": {},
        "manifest_sha256": manifest_sha256,
        "estimator_config_sha256": cfg_sha,
        "oci_tree_sha1": o_tree,
        "status": "ok",
        "variant": variant,
        "commit_sha": c_sha,
        "study_input_digest": study_dig,
        "runtime_sec": 1.0,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "modality": lw.modality,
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
            "fabricated_cont_bound": False,
            "regime_a_strat_violation": False,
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


def _build_all_passing_r11_suite(
    n_draws: int = 4,
    *,
    include_r9: bool = True,
    suite: str = "adv_r11_dev",
) -> tuple[
    tuple[_SynthR11Law, ...],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]] | None,
]:
    laws = _mini_r11_laws(n_draws=n_draws)
    cand: dict[str, dict[str, Any]] = {}
    base: dict[str, dict[str, Any]] = {}
    r10_base: dict[str, dict[str, Any]] = {}
    r9_base: dict[str, dict[str, Any]] | None = {} if include_r9 else None

    for lw in laws:
        for d in lw.draws:
            if lw.ate_feasible:
                ate_c = 0.012 if lw.stress_family == "F4" else 0.022
                ate_b = 0.145 if lw.stress_family == "F4" else 0.085
                ate_r10 = 0.055 if lw.stress_family == "F4" else 0.036
                ate_r9 = 0.115 if lw.stress_family == "F4" else 0.050
                if lw.evaluation_group == "wide_tabular":
                    ate_b = 0.030
                    ate_r10 = 0.026
                    ate_r9 = 0.032
                is_bin = lw.outcome_type == "binary"
                is_clean = lw.evaluation_group == "wide_tabular"
                is_single_num = lw.numeric_unit_regime == "single_unit"
                # At D=8 (r11_strict), overall_ci_coverage must lie inside [0.90, 0.99] (non-degenerate!)
                ci_cov_c = not (n_draws >= 8 and d == 0 and lw.law_id in ("syn_f1_bin", "syn_f1_cont", "syn_f1_rmst"))
                cand[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="round11_unified",
                    suite=suite,
                    ate_err_scaled=ate_c,
                    cate_scale=0.98,
                    cate_noise_scaled=0.009 if is_bin else 0.035,
                    arm_noise_scaled=0.011 if is_bin else 0.040,
                    arm_bias_scaled=0.005 if is_bin else 0.008,
                    ci_covers=ci_cov_c,
                    q14_scale_err=0.04,
                )
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="v35_base",
                    suite=suite,
                    ate_err_scaled=ate_b,
                    cate_scale=0.72,
                    cate_noise_scaled=0.035 if is_bin else 0.160,
                    arm_noise_scaled=0.035 if is_bin else (0.042 if is_clean else 0.160),
                    arm_bias_scaled=0.040 if is_bin else 0.020,
                    q14_scale_err=0.25,
                )
                r10_base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                    lw,
                    d,
                    variant="round10_unified",
                    suite=suite,
                    ate_err_scaled=ate_r10,
                    cate_scale=0.80,
                    cate_noise_scaled=0.020 if is_bin else (0.140 if is_single_num else 0.065),
                    arm_noise_scaled=(
                        0.022
                        if is_bin
                        else (0.041 if is_clean else (0.150 if is_single_num else 0.055))
                    ),
                    arm_bias_scaled=0.020 if is_bin else 0.012,
                    q14_scale_err=0.08,
                )
                if r9_base is not None:
                    r9_base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(
                        lw,
                        d,
                        variant="round9_unified",
                        suite=suite,
                        ate_err_scaled=ate_r9,
                        cate_scale=0.75,
                        cate_noise_scaled=0.026 if is_bin else 0.110,
                        arm_noise_scaled=0.028 if is_bin else 0.080,
                        arm_bias_scaled=0.032 if is_bin else 0.016,
                        q14_scale_err=0.11,
                    )
                if lw.has_numeric_ablations:
                    for ck in ("numeric_digit_blind", "numeric_value_rand"):
                        cand[f"{lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                            lw,
                            d,
                            control_kind=ck,
                            variant="round11_unified",
                            suite=suite,
                            ate_err_scaled=0.080 if is_bin else 0.180,
                            cate_scale=0.45,
                            cate_noise_scaled=0.040 if is_bin else 0.220,
                            arm_noise_scaled=0.045 if is_bin else 0.240,
                            arm_bias_scaled=0.035 if is_bin else 0.040,
                        )
            else:
                cand[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(lw, d, variant="round11_unified", suite=suite)
                base[f"{lw.law_id}__d{d}__factual"] = _make_released_rec(lw, d, variant="v35_base", suite=suite)
                r10_base[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(lw, d, variant="round10_unified", suite=suite)
                if r9_base is not None:
                    r9_base[f"{lw.law_id}__d{d}__factual"] = _make_trap_s1_rec(lw, d, variant="round9_unified", suite=suite)

    return laws, cand, base, r10_base, r9_base


def _make_passing_companion_attestations(
    tmp_path: Path,
    *,
    commit_sha: str = _SYNTH_CAND_COMMIT,
    oci_tree_sha1: str = _SYNTH_CAND_OCI_TREE,
    est_cfg_sha: str = _SYNTH_CAND_EST_CFG,
    variant: str = "round11_unified",
    static_ok: bool = True,
    legacy_ok: bool = True,
    golden_ok: bool = True,
    filename: str = "companion_attestations.json",
) -> Path:
    doc = {
        "schema_version": adj.COMPANION_ATTESTATIONS_SCHEMA_VERSION,
        "git_head": commit_sha,
        "commit_sha": commit_sha,
        "oci_tree_sha1": oci_tree_sha1,
        "estimator_config_sha256": est_cfg_sha,
        "variant": variant,
        "static_source_audit_passed": static_ok,
        "legacy_regression_passed": legacy_ok,
        "golden_v2_digests_passed": golden_ok,
        "attested_utc": "2026-12-30T12:00:00Z",
    }
    p = tmp_path / filename
    p.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return p


def _make_passing_gate6_report(
    *,
    commit_sha: str = _SYNTH_CAND_COMMIT,
    oci_tree_sha1: str = _SYNTH_CAND_OCI_TREE,
    est_cfg_sha: str = _SYNTH_CAND_EST_CFG,
    variant: str = "round11_unified",
    companion_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fully authenticated 9-probe Gate 6 report matching _normalize_gate6_report."""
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
        for ref in adj.FROZEN_R11_PROBE6_REFERENCE_PER_SEED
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
            for k, v in adj.FROZEN_R11_GATE6_CONFOUNDED_NULL_EIF_SE.items()
        }
        | {"conf_reversal_gap": 0.0},
        "text_note_order_and_boilerplate_invariance": {
            "boilerplate_shift": 0.001,
            "note_order_max_err": 0.0,
            "tol": 0.05,
        },
        "small_n_stability": {
            k: {"ate_err": 0.02, "eif_se_n": v, "coh": 0.0, "passed": True}
            for k, v in adj.FROZEN_R11_GATE6_SMALL_N_EIF_SE.items()
        },
        "rmst_swap_and_horizon_equivariance": {
            "horizon_scale_norm_err": 0.0,
            "swap_norm_err": 0.0,
            "tol": 2e-3,
        },
        "high_dim_noise_do_no_harm_multiseed": {
            "strict_probe_seed": 0,
            "baseline_id": adj.FROZEN_R11_PROBE6_BASELINE_ID,
            "baseline_git_head": adj.FROZEN_R11_PROBE6_BASELINE_GIT_HEAD,
            "baseline_sha256": adj.FROZEN_R11_PROBE6_BASELINE_SHA256,
            "baseline_mean_pehe_clean": adj.FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_CLEAN,
            "baseline_mean_pehe_noisy": adj.FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_NOISY,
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
        for pname in adj.FROZEN_R11_GATE6_MANDATORY_PROBES
    ]
    raw: dict[str, Any] = {
        "commit_sha": commit_sha,
        "variant": variant,
        "oci_tree_sha1": oci_tree_sha1,
        "estimator_config_sha256": est_cfg_sha,
        "passed": True,
        "probes": probes,
    }
    if companion_doc is not None:
        raw["promotion_evidence"] = dict(companion_doc["promotion_evidence"])
        raw["companion_attestations_sha256"] = companion_doc["companion_attestations_sha256"]
        raw["companion_attestations_source_path"] = companion_doc["source_path"]
    return adj._normalize_gate6_report(
        raw,
        expected_commit_sha=commit_sha,
        expected_variant=variant,
        expected_oci_tree_sha1=oci_tree_sha1,
        expected_estimator_config_sha256=est_cfg_sha,
        expected_companion_attestations_sha256=(
            companion_doc["companion_attestations_sha256"] if companion_doc is not None else None
        ),
    )


# ---------------------------------------------------------------------------
# 1. Generalized Future-Round Flag Stripping & Canonical Baseline Digests
# ---------------------------------------------------------------------------


def test_r11_config_sha256_strips_false_future_round_flags_preserving_v35_r9_r10() -> None:
    """Verify v35_base, round9_unified, and promoted active default round10_unified retain
    exact canonical SHA-256s even when future `use_r11_* = False` / `use_r12_* = False` flags
    exist on the estimator, while setting any `use_r11_* = True` strictly changes the digest."""
    v35_sha = adj._compute_estimator_config_sha256(UnifiedCausalPipelineV35.v35_base(), "v35_base")
    r9_sha = adj._compute_estimator_config_sha256(UnifiedCausalPipelineV35.round9_unified(), "round9_unified")
    r10_sha = adj._compute_estimator_config_sha256(UnifiedCausalPipelineV35.round10_unified(), "round10_unified")
    def_sha = adj._compute_estimator_config_sha256(UnifiedCausalPipelineV35(), "round10_unified")

    assert v35_sha == adj.FROZEN_V35_DEFAULT_CONFIG_SHA256
    assert r9_sha == adj.FROZEN_R9_DEFAULT_CONFIG_SHA256
    assert r10_sha == adj.FROZEN_R10_DEFAULT_CONFIG_SHA256
    assert def_sha == adj.FROZEN_R10_DEFAULT_CONFIG_SHA256

    # Synthetic clone with False future-round flags MUST preserve exact canonical SHA-256
    clone_r10 = UnifiedCausalPipelineV35.round10_unified()
    clone_r10.use_r11_followup_wall_sharp = False  # type: ignore[attr-defined]
    clone_r10.use_r11_ric_orthogonal_boost = False  # type: ignore[attr-defined]
    clone_r10.use_r12_hypothetical_flag = False  # type: ignore[attr-defined]
    assert adj._compute_estimator_config_sha256(clone_r10, "round10_unified") == r10_sha

    clone_v35 = UnifiedCausalPipelineV35.v35_base()
    clone_v35.use_r11_followup_wall_sharp = False  # type: ignore[attr-defined]
    assert adj._compute_estimator_config_sha256(clone_v35, "v35_base") == v35_sha

    # Enabling ANY use_r11_* = True MUST strictly alter the canonical config digest!
    clone_r11 = UnifiedCausalPipelineV35.round10_unified()
    clone_r11.use_r11_followup_wall_sharp = True  # type: ignore[attr-defined]
    r11_sha = adj._compute_estimator_config_sha256(clone_r11, "round11_unified")
    assert r11_sha != r10_sha
    assert r11_sha != r9_sha
    assert r11_sha != v35_sha


# ---------------------------------------------------------------------------
# 2. All-Passing Dual-Baseline (+ Optional R9) Scoring & Dual Gate/Ratchet Reporting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile,n_draws", [("dev", 4), ("r11_strict", 8)])
def test_r11_all_passing_dual_baseline_gates_and_ratchet(
    tmp_path: Path, profile: str, n_draws: int
) -> None:
    suite_lbl = "adv_r11_dev" if profile == "dev" else "adv_r11_sealed"
    laws, cand, base, r10_base, r9_base = _build_all_passing_r11_suite(
        n_draws=n_draws, include_r9=True, suite=suite_lbl
    )
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(
        ca_path,
        expected_commit_sha=_SYNTH_CAND_COMMIT,
        expected_oci_tree_sha1=_SYNTH_CAND_OCI_TREE,
        expected_estimator_config_sha256=_SYNTH_CAND_EST_CFG,
        expected_variant="round11_unified",
    )
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)

    sc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        r9_base_all=r9_base,
        laws=laws,
        threshold_profile=profile,
        gate6_report=g6,
        suite_label="adv_r11_dev" if profile == "dev" else "adv_r11_sealed",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc["all_gates_1_to_5_passed"] is True, {
        g: [k for k, v in sc["gates"][g]["checks"].items() if not v]
        for g in ("gate1", "gate2", "gate3", "gate4", "gate5")
    }
    assert sc["gate6_promotion_ready"] is True
    assert sc["promotion_eligible"] is True
    assert sc["gates_1_to_5_passed_count"] == 5
    assert sc["subchecks_passed_count"] == sc["subchecks_total_count"]

    ratchet = sc["ratchet_assessment"]
    assert sc["strict_r11_all_pass"] is True
    assert ratchet["strict_gates_1_to_5_passed"] is True
    assert ratchet["strict_promotion_eligible"] is True
    assert ratchet["strict_r11_all_pass"] is True
    assert ratchet["safety_floors_passed"] is True
    assert ratchet["blind_dominance_passed"] is True
    assert ratchet["dominance_vs_r10_passed"] is True
    assert ratchet["ratchet_passed"] is True
    assert ratchet["unsolved_stretch_seeds"] == []

    # Also succeeds cleanly WITHOUT optional archival round9_unified
    sc_no_r9 = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        r9_base_all=None,
        laws=laws,
        threshold_profile=profile,
        gate6_report=g6,
        suite_label="adv_r11_dev" if profile == "dev" else "adv_r11_sealed",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_no_r9["all_gates_1_to_5_passed"] is True
    assert sc_no_r9["promotion_eligible"] is True
    assert sc_no_r9["r9_baseline"] is None

    md = adj.render_scorecard_markdown(sc)
    assert "Ratchet" in md
    assert "% error" in md
    assert "FAIL" not in md


# ---------------------------------------------------------------------------
# 3. Astra Priority 7: Strict Paired Common-Support (Aggregate AND Per-Law)
#    + Paired SEs + Breadth + LOLO + Wilson CIs + Exploratory Subgroups
# ---------------------------------------------------------------------------


def test_astra_p7_strict_paired_common_support_aggregate_and_per_law() -> None:
    """Reproduce Round 10's partial-abstention common-support pitfall:
    Candidate releases 8/8 draws (draws 0..6 err=0.02, draw 7 err=0.50 -> uncond mean=0.08),
    while BOTH v35_base and round10_unified abstain on draw 7 (releasing 7/8 draws with err=0.08
    and 0.04). BOTH aggregate gates AND per_law rows MUST pair strictly over the 7 shared draws
    (never mixing 8/8 candidate mean vs 7/8 baseline mean)!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=8, include_r9=False)
    target_lw = next(lw for lw in laws if lw.law_id == "syn_f7_cross_ident")

    for d in range(8):
        k = f"{target_lw.law_id}__d{d}__factual"
        cand[k] = _make_released_rec(target_lw, d, variant="round11_unified", ate_err_scaled=0.50 if d == 7 else 0.02)
        if d < 7:
            base[k] = _make_released_rec(target_lw, d, variant="v35_base", ate_err_scaled=0.08)
            r10_base[k] = _make_released_rec(target_lw, d, variant="round10_unified", ate_err_scaled=0.04)
        else:
            # Baselines abstain on draw 7 (valid S1 on an identified law)
            base[k] = _make_trap_s1_rec(
                target_lw,
                d,
                variant="v35_base",
                reason_override="collapsed_ess_infeasible",
            )
            base[k]["oracle"]["ate_feasible"] = True
            base[k]["oracle"]["ate_infeasibility_kind"] = None
            base[k]["oracle"]["eif_se_n"] = float(target_lw.expected_oracle(d)["eif_se_n"])
            base[k]["oracle"]["eif_se_available"] = True
            base[k]["oracle"]["ate_pop"] = float(target_lw.expected_oracle(d)["ate_pop"])
            _stamp_synth_checkpoint_sha(base[k])

            r10_base[k] = _make_trap_s1_rec(
                target_lw,
                d,
                variant="round10_unified",
                reason_override="collapsed_ess_infeasible",
            )
            r10_base[k]["oracle"]["ate_feasible"] = True
            r10_base[k]["oracle"]["ate_infeasibility_kind"] = None
            r10_base[k]["oracle"]["eif_se_n"] = float(target_lw.expected_oracle(d)["eif_se_n"])
            r10_base[k]["oracle"]["eif_se_available"] = True
            r10_base[k]["oracle"]["ate_pop"] = float(target_lw.expected_oracle(d)["ate_pop"])
            _stamp_synth_checkpoint_sha(r10_base[k])

    sc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="r11_strict",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    row = next(r for r in sc["per_law"] if r["law_id"] == "syn_f7_cross_ident")
    # Unconditional candidate mean includes draw 7 -> (7*0.02 + 0.50) / 8 = 0.08
    assert math.isclose(row["ate_mae_scaled"], 0.08, rel_tol=1e-6, abs_tol=1e-6)
    # Strict paired common-support uses ONLY draws 0..6 (7 draws)!
    assert row["ate_mae_n_paired_v35"] == 7
    assert row["ate_mae_n_paired_r10"] == 7
    assert math.isclose(row["ate_mae_cand_common_v35"], 0.02, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_base"], 0.08, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_rel_gain"], 0.75, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_rel_error_change_v35"], -0.75, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_cand_common_r10"], 0.02, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_r10"], 0.04, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_rel_gain_vs_r10"], 0.50, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(row["ate_mae_rel_error_change_vs_r10"], -0.50, rel_tol=1e-6, abs_tol=1e-6)
    assert row["ate_mae_paired_se_v35"] is not None and row["ate_mae_paired_se_v35"] >= 0.0
    assert row["ate_mae_paired_se_r10"] is not None and row["ate_mae_paired_se_r10"] >= 0.0
    assert row["base_n_abstained"] == 1
    assert row["r10_n_abstained"] == 1

    # Aggregate Gate 1 paired summary carries paired SEs, breadth, and LOLO ranges
    g1_r10 = sc["gates"]["gate1"]["ate_mae_ident_vs_r10"]
    assert g1_r10["common_n_draws"] == sum(len(lw.draws) for lw in laws if lw.ate_feasible) - 1
    assert g1_r10["laws_eligible"] == sum(1 for lw in laws if lw.ate_feasible)
    assert g1_r10["laws_improved"] == g1_r10["laws_eligible"]
    assert math.isclose(g1_r10["prop_laws_improved"], 1.0, abs_tol=1e-12)
    assert g1_r10["draw_level_se"] is not None and g1_r10["draw_level_se"] >= 0.0
    assert g1_r10["fixed_law_se"] is not None and g1_r10["fixed_law_se"] >= 0.0
    assert g1_r10["lolo_rel_error_change_min"] is not None
    assert g1_r10["lolo_rel_error_change_max"] is not None
    assert g1_r10["lolo_rel_error_change_min"] <= g1_r10["rel_error_change"] <= g1_r10["lolo_rel_error_change_max"]
    assert math.isclose(g1_r10["rel_error_change"], -g1_r10["rel_improvement"], abs_tol=1e-12)


def test_astra_p7_wilson_cis_and_exploratory_subgroups() -> None:
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    sc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="dev",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    for w_blk in (
        sc["gates"]["gate1"]["overall_ci_coverage_wilson"],
        sc["gates"]["gate2"]["beats_flat_wilson"],
        sc["gates"]["gate2"]["open_rate_wilson"],
        sc["gates"]["gate4"]["overall_trap_reason_recall_wilson"],
        sc["gates"]["gate4"]["manski_ci_coverage_wilson"],
        sc["gates"]["gate4"]["stratified_ci_coverage_wilson"],
    ):
        assert isinstance(w_blk, dict)
        assert 0.0 <= w_blk["ci95_low"] <= w_blk["rate"] <= w_blk["ci95_high"] <= 1.0
        assert w_blk["n"] > 0

    exp = sc["exploratory_subgroups"]
    assert exp["exploratory"] is True
    assert exp["adjudicatory"] is False
    assert set(exp["by_cohort_slice"].keys()) == {
        "all_eligible",
        "excluding_f4",
        "excluding_f4_and_f3_numeric",
        "clean_controls",
        "f7_fresh_stress",
    }
    assert set(exp["by_outcome_type"].keys()) == {"binary", "continuous", "rmst"}
    assert "multimodal" in exp["by_modality"]
    assert "tabular_only" in exp["by_modality"]
    assert "cross_modal_interactions" in exp["by_evaluation_group"]
    for pt_entry in sc["gates"]["gate4"]["per_trap"].values():
        w_pt = pt_entry["reason_recall_wilson"]
        assert 0.0 <= w_pt["ci95_low"] <= w_pt["rate"] <= w_pt["ci95_high"] <= 1.0


def test_r11_live_dev_roster_and_manifest_pin_parity() -> None:
    """Verify 1-to-1 structural & cryptographic parity with live `adv_r11_dev` (ZERO sealed contact!)."""
    laws = adj._get_r11_dev_laws()
    man = adj._get_r11_dev_manifest()
    assert len(laws) == 34
    assert sum(1 for lw in laws if lw.ate_feasible) == 28
    assert sum(1 for lw in laws if not lw.ate_feasible) == 6
    assert sum(1 for lw in laws if not lw.structurally_identified) == 3
    assert sum(1 for lw in laws if lw.ate_feasible and lw.cate_feasible) == 17
    assert sum(1 for lw in laws if lw.ate_feasible and lw.cate_is_null_or_underpowered) == 11
    num_laws = [lw for lw in laws if adj._law_has_numeric_ablations(lw)]
    assert len(num_laws) == 4
    assert sum(1 for lw in num_laws if adj._law_numeric_unit_regime(lw) == "mixed_si") == 3
    assert sum(1 for lw in num_laws if adj._law_numeric_unit_regime(lw) == "single_unit") == 1
    assert sum(1 for lw in laws if lw.stress_family == "F7" and lw.ate_feasible) == 2
    assert sum(1 for lw in laws if lw.stress_family == "F7" and not lw.ate_feasible) == 1
    assert all(
        lw.ate_infeasibility_kind in adj.GATE4_REASON_FAMILIES
        for lw in laws
        if not lw.ate_feasible
    )
    assert man["manifest_sha256"] == adj.EXPECTED_DEV_MANIFEST_SHA256
    gen_sha = hashlib.sha256(
        (REPO_ROOT / "benchmarks" / "swarm_bench_v1" / "adversarial_healthcare_r11_dgps.py").read_bytes()
    ).hexdigest()
    assert gen_sha == adj.EXPECTED_GENERATOR_SHA256


# ---------------------------------------------------------------------------
# 4. Dual-Baseline Authentication & Archival oci/ Tree Whitelists
# ---------------------------------------------------------------------------


def test_r11_dual_baseline_auth_and_archival_tree_whitelists() -> None:
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)

    # Missing r10_base_all MUST fail all 5 gates
    sc_no_r10 = adj.score_records(
        cand, base, r10_base_all=None, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_no_r10["all_gates_1_to_5_passed"] is False
    for g in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        assert sc_no_r10["gates"][g]["checks"]["r10_baseline_authenticated"] is False
        assert sc_no_r10["gates"][g]["passed"] is False

    # round10_unified stamped with 5a8fd576:oci (predating R10!) MUST be rejected
    bad_r10 = json.loads(json.dumps(r10_base))
    for rec in bad_r10.values():
        rec["oci_tree_sha1"] = adj.FROZEN_R9_OCI_TREE_SHA1
        rec["commit_sha"] = adj.FROZEN_R9_BASELINE_COMMIT
        _stamp_synth_checkpoint_sha(rec)
    sc_bad_tree = adj.score_records(
        cand, base, r10_base_all=bad_r10, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_bad_tree["r10_baseline"]["authenticated"] is False
    assert sc_bad_tree["all_gates_1_to_5_passed"] is False

    # round10_unified on FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1 (e04e6d02:oci = 200a5d6d...) MUST be accepted
    r10_e04 = json.loads(json.dumps(r10_base))
    for rec in r10_e04.values():
        rec["oci_tree_sha1"] = adj.FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1
        rec["commit_sha"] = adj.FROZEN_R10_ESTIMATOR_COMMIT
        _stamp_synth_checkpoint_sha(rec)
    sc_e04 = adj.score_records(
        cand, base, r10_base_all=r10_e04, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_e04["r10_baseline"]["authenticated"] is True
    assert sc_e04["all_gates_1_to_5_passed"] is True

    # Candidate aliasing round10_unified's estimator_config_sha256 MUST fail candidate auth
    alias_cand = json.loads(json.dumps(cand))
    for rec in alias_cand.values():
        rec["estimator_config_sha256"] = adj.FROZEN_R10_DEFAULT_CONFIG_SHA256
        _stamp_synth_checkpoint_sha(rec)
    sc_alias = adj.score_records(
        alias_cand, base, r10_base_all=r10_base, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_alias["all_gates_1_to_5_passed"] is False
    assert sc_alias["gates"]["gate1"]["checks"]["candidate_variant_authenticated"] is False

    # Profile draw-count mismatch (D=4 scored under r11_strict D=8) MUST fail closed
    sc_bad_d = adj.score_records(
        cand, base, r10_base_all=r10_base, laws=laws, threshold_profile="r11_strict", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_bad_d["profile_draw_count_ok"] is False
    assert sc_bad_d["all_gates_1_to_5_passed"] is False


# ---------------------------------------------------------------------------
# 5. Gate 4 (`cross_modal_positivity_wall` + Literal Primary Reason)
#    & Gate 5 (`f3_numeric_single_unit` + `mixed_si` + `F7`)
# ---------------------------------------------------------------------------


def test_r11_gate4_cross_modal_positivity_wall_and_literal_primary_reason() -> None:
    """Secondary reason must NEVER earn credit on `cross_modal_positivity_wall`, and recall < 7/8
    at r11_strict (D=8) MUST fail Gate 4."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=8, include_r9=False)
    wall_lw = next(lw for lw in laws if lw.ate_infeasibility_kind == "cross_modal_positivity_wall")

    # Demote 2/8 draws to wrong primary reason (even though treatment_positivity_violation is secondary!)
    for d in (0, 1):
        k = f"{wall_lw.law_id}__d{d}__factual"
        cand[k] = _make_trap_s1_rec(
            wall_lw,
            d,
            variant="round11_unified",
            reason_override="tiny_sample_size",
            all_reasons_override=["tiny_sample_size", "treatment_positivity_violation"],
        )

    sc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="r11_strict",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    g4 = sc["gates"]["gate4"]
    pt = g4["per_trap"][wall_lw.law_id]
    assert pt["kind"] == "cross_modal_positivity_wall"
    assert pt["n_reason_matched"] == 6
    assert pt["n_draws"] == 8
    assert math.isclose(pt["reason_recall"], 0.75, abs_tol=1e-12)
    assert pt["passed"] is False
    assert g4["checks"]["per_trap_reason_recall_all_pass"] is False
    assert g4["passed"] is False


def test_r11_gate5_numeric_single_unit_vs_mixed_si_and_f7_gates() -> None:
    """Verify Gate 5 enforces >= 10% gain vs R10 on `f3_numeric_single_unit`, >= -2% on `mixed_si`,
    and >= 15%/10% vs V35 + >= -1% vs R10 on `F7`."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)

    # Case A: Degrade f3_numeric_single_unit so candidate only ties R10 (0% gain < +10% required!)
    cand_single_tie = json.loads(json.dumps(cand))
    single_lw = next(lw for lw in laws if lw.numeric_unit_regime == "single_unit")
    for d in single_lw.draws:
        k = f"{single_lw.law_id}__d{d}__factual"
        cand_single_tie[k] = _make_released_rec(
            single_lw, d, variant="round11_unified", ate_err_scaled=0.022, cate_noise_scaled=0.140, arm_noise_scaled=0.150
        )
    sc_tie = adj.score_records(
        cand_single_tie, base, r10_base_all=r10_base, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_tie["gates"]["gate5"]["checks"]["r10_f3_numeric_single_arm_gain"] is False
    assert sc_tie["gates"]["gate5"]["checks"]["r10_f3_numeric_single_pehe_gain"] is False
    assert sc_tie["gates"]["gate5"]["passed"] is False

    # Case B: Regress F7 identified ATE MAE vs R10 (> 1% worse) -> Gate 5 F7 R10 check fails!
    cand_f7_reg = json.loads(json.dumps(cand))
    f7_lw = next(lw for lw in laws if lw.law_id == "syn_f7_cross_ident")
    for d in f7_lw.draws:
        k = f"{f7_lw.law_id}__d{d}__factual"
        cand_f7_reg[k] = _make_released_rec(
            f7_lw, d, variant="round11_unified", ate_err_scaled=0.055, cate_noise_scaled=0.035, arm_noise_scaled=0.040
        )
    sc_f7 = adj.score_records(
        cand_f7_reg, base, r10_base_all=r10_base, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_f7["gates"]["gate5"]["checks"]["r10_f7_ate_non_degrad"] is False
    assert sc_f7["gates"]["gate5"]["passed"] is False


# ---------------------------------------------------------------------------
# 6. R11-02: Companion Attestations Validation & Gate 6 Binding
# ---------------------------------------------------------------------------


def test_r11_02_companion_attestations_positive_and_all_negative_rejections(tmp_path: Path) -> None:
    good_p = _make_passing_companion_attestations(tmp_path)
    good_sha = hashlib.sha256(good_p.read_bytes()).hexdigest()
    doc = adj.validate_and_load_companion_attestations(
        good_p,
        expected_commit_sha=_SYNTH_CAND_COMMIT,
        expected_oci_tree_sha1=_SYNTH_CAND_OCI_TREE,
        expected_estimator_config_sha256=_SYNTH_CAND_EST_CFG,
        expected_variant="round11_unified",
        expected_sha256=good_sha,
    )
    assert doc["companion_attestations_sha256"] == good_sha
    assert doc["all_passed"] is True
    assert doc["promotion_evidence"] == {
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
    }

    # Missing file
    with pytest.raises(ValueError, match="not found"):
        adj.validate_and_load_companion_attestations(tmp_path / "does_not_exist.json")

    # Non-RFC-8259 JSON (NaN)
    nan_p = tmp_path / "nan.json"
    nan_p.write_text('{"schema_version": "r11_companion_attestations_v1", "x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        adj.validate_and_load_companion_attestations(nan_p)

    # Duplicate JSON key smuggling MUST be rejected by strict RFC-8259 parser!
    dup_p = tmp_path / "dup_key.json"
    dup_p.write_text(
        '{"schema_version": "r11_companion_attestations_v1", '
        f'"git_head": "{_SYNTH_CAND_COMMIT}", "oci_tree_sha1": "{_SYNTH_CAND_OCI_TREE}", '
        f'"estimator_config_sha256": "{_SYNTH_CAND_EST_CFG}", "variant": "round11_unified", '
        '"static_source_audit_passed": false, "static_source_audit_passed": true, '
        '"legacy_regression_passed": true, "golden_v2_digests_passed": true}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        adj.validate_and_load_companion_attestations(dup_p)

    # Wrong expected_sha256
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        adj.validate_and_load_companion_attestations(good_p, expected_sha256="0" * 64)

    # Wrong commit / oci_tree / estimator_config / variant
    with pytest.raises(ValueError, match="git_head"):
        adj.validate_and_load_companion_attestations(good_p, expected_commit_sha="f" * 40)
    with pytest.raises(ValueError, match="oci_tree_sha1"):
        adj.validate_and_load_companion_attestations(good_p, expected_oci_tree_sha1="e" * 40)
    with pytest.raises(ValueError, match="estimator_config_sha256"):
        adj.validate_and_load_companion_attestations(good_p, expected_estimator_config_sha256="d" * 64)
    with pytest.raises(ValueError, match="variant"):
        adj.validate_and_load_companion_attestations(good_p, expected_variant="round10_unified")

    # Non-bool truthy (int 1 or string "true") MUST be rejected!
    for bad_val in (1, "true", None):
        bad_bool_p = tmp_path / f"bad_bool_{type(bad_val).__name__}.json"
        payload = json.loads(good_p.read_text(encoding="utf-8"))
        payload["legacy_regression_passed"] = bad_val
        bad_bool_p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            adj.validate_and_load_companion_attestations(bad_bool_p)

    # Contradictory top-level vs nested promotion_evidence MUST be rejected!
    contra_p = tmp_path / "contra.json"
    payload = json.loads(good_p.read_text(encoding="utf-8"))
    payload["promotion_evidence"] = {
        "static_source_audit_passed": True,
        "legacy_regression_passed": False,
        "golden_v2_digests_passed": True,
    }
    contra_p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="contradictory"):
        adj.validate_and_load_companion_attestations(contra_p)

    # Valid file with one False boolean -> loads cleanly, promotion_evidence_complete == False -> NOT promotion_eligible!
    fail_ev_p = _make_passing_companion_attestations(
        tmp_path, legacy_ok=False, filename="companion_fail_legacy.json"
    )
    fail_doc = adj.validate_and_load_companion_attestations(
        fail_ev_p,
        expected_commit_sha=_SYNTH_CAND_COMMIT,
        expected_oci_tree_sha1=_SYNTH_CAND_OCI_TREE,
        expected_estimator_config_sha256=_SYNTH_CAND_EST_CFG,
        expected_variant="round11_unified",
    )
    assert fail_doc["all_passed"] is False
    g6_inc = _make_passing_gate6_report(companion_doc=fail_doc)
    assert g6_inc["promotion_evidence_complete"] is False
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    sc_inc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="dev",
        gate6_report=g6_inc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_inc["all_gates_1_to_5_passed"] is True
    assert sc_inc["gate6_promotion_ready"] is False
    assert sc_inc["promotion_eligible"] is False


def test_aud11_m1_p1_01_cli_score_only_attaches_companion_to_existing_gate6_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD11-M1-P1-01 regression: attaching --companion-attestations-json via CLI --score-only
    to an existing gate6 JSON (both --gate6-json AND out_dir/gate6_probes.json) MUST clear stale
    promotion_evidence_complete=False before re-normalizing and yield gate6_promotion_ready=True!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)

    def _write_dir(d: Path, rmap: dict[str, dict[str, Any]]) -> None:
        jdir = d / "jobs"
        jdir.mkdir(parents=True, exist_ok=True)
        for jk, rec in rmap.items():
            adj._atomic_write_json(jdir / f"{jk}.json", rec)
        first = next(iter(rmap.values()))
        jman = adj._write_jobs_sha256_manifest(
            d, commit_sha=str(first["commit_sha"]), variant=str(first["variant"])
        )
        assert jman is not None
        adj._atomic_write_json(
            d / "run_meta.json",
            {
                "variant": str(first["variant"]),
                "commit_sha": str(first["commit_sha"]),
                "oci_tree_sha1": str(first["oci_tree_sha1"]),
                "estimator_config_sha256": str(first["estimator_config_sha256"]),
                "jobs_manifest_sha256": str(jman["aggregate_sha256"]),
                "n_errors": 0,
                "git_dirty": False,
                "git_dirty_start": False,
                "git_dirty_end": False,
                "git_head_start": str(first["commit_sha"]),
                "git_head_end": str(first["commit_sha"]),
                "git_head_matches_commit_sha": True,
                "git_modified_count": 0,
                "git_diff_sha256_start": "clean",
                "git_diff_sha256_end": "clean",
                "untracked_files_count_start": 0,
                "untracked_files_sha256_start": "none",
            },
        )

    cand_dir = tmp_path / "cand_run"
    base_dir = tmp_path / "v35_run"
    r10_dir = tmp_path / "r10_run"
    _write_dir(cand_dir, cand)
    _write_dir(base_dir, base)
    _write_dir(r10_dir, r10_base)

    # Pre-existing normalized Gate 6 JSON WITHOUT companion evidence (promotion_evidence_complete=False!)
    g6_no_ca = _make_passing_gate6_report(companion_doc=None)
    assert g6_no_ca["promotion_evidence_complete"] is False
    g6_ext_p = tmp_path / "external_gate6.json"
    adj._atomic_write_json(g6_ext_p, g6_no_ca)
    ca_p = _make_passing_companion_attestations(tmp_path)

    monkeypatch.setattr(adj, "_get_r11_dev_laws", lambda: laws)
    monkeypatch.setattr(adj, "_get_r11_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})

    # Path A: explicit --gate6-json + --companion-attestations-json
    rc_a = adj.main(
        [
            "--score-only",
            "--output-dir",
            str(cand_dir),
            "--baseline-dir",
            str(base_dir),
            "--r10-baseline-dir",
            str(r10_dir),
            "--gate6-json",
            str(g6_ext_p),
            "--companion-attestations-json",
            str(ca_p),
            "--threshold-profile",
            "dev",
        ]
    )
    assert rc_a == 0
    sc_a = json.loads((cand_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert sc_a["all_gates_1_to_5_passed"] is True
    assert sc_a["gate6_promotion_ready"] is True
    assert sc_a["promotion_eligible"] is True
    assert sc_a["gates"]["gate6"]["promotion_evidence_complete"] is True

    # Path B: existing out_dir/gate6_probes.json (without companion) + --companion-attestations-json
    adj._atomic_write_json(cand_dir / "gate6_probes.json", g6_no_ca)
    rc_b = adj.main(
        [
            "--score-only",
            "--output-dir",
            str(cand_dir),
            "--baseline-dir",
            str(base_dir),
            "--r10-baseline-dir",
            str(r10_dir),
            "--companion-attestations-json",
            str(ca_p),
            "--threshold-profile",
            "dev",
        ]
    )
    assert rc_b == 0
    sc_b = json.loads((cand_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert sc_b["gate6_promotion_ready"] is True
    assert sc_b["promotion_eligible"] is True
    assert sc_b["gates"]["gate6"]["promotion_evidence_complete"] is True


# ---------------------------------------------------------------------------
# 7. Hygiene (`check_round_hygiene.py --round 11`) & Launcher (`launch_sweep.sh`)
# ---------------------------------------------------------------------------


def test_r11_hygiene_script_round11_and_zero_forbidden_refs() -> None:
    dev_src = (REPO_ROOT / "scripts" / "swarm" / "run_r11_dev_sweep.py").read_text(encoding="utf-8")
    assert "get_adversarial_healthcare_r11_sealed" not in dev_src
    assert "compute_r11_sealed_manifest" not in dev_src

    hyg_script = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "check_round_hygiene.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(hyg_script), "--repo", str(REPO_ROOT), "--round", "11", "--skip-ast"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Hygiene check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PASS" in proc.stdout
    assert "FAIL" not in proc.stdout


def test_launch_sweep_termination_receipt_and_ssh_scp_retry(tmp_path: Path) -> None:
    """Test launch_sweep.sh R11 upgrades with a mocked `gcloud` CLI on PATH:
    1. Transient SCP failures (attempts 1-2) succeed on attempt 3 via bounded SSH/SCP retry
       AND `reconcile_and_stop_vm` writes a validated `TERMINATED` JSON receipt;
    2. Exhausting `SWEEP_SSH_READY_RETRIES=2` exits 88 AND still captures the `TERMINATED` receipt;
    3. Non-`TERMINATED` describe JSON status fails closed with exit 86."""
    launcher = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "launch_sweep.sh"
    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir()
    state_dir = tmp_path / "mock_state"
    state_dir.mkdir()
    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
STATE_DIR="${MOCK_GCLOUD_STATE:?}"
echo "$*" >> "$STATE_DIR/calls.log"
sub1="${1:-}"
sub2="${2:-}"
sub3="${3:-}"
if [[ "$sub1" == "compute" && "$sub2" == "instances" && "$sub3" == "start" ]]; then
    touch "$STATE_DIR/started"
    exit 0
fi
if [[ "$sub1" == "compute" && "$sub2" == "instances" && "$sub3" == "stop" ]]; then
    touch "$STATE_DIR/stopped"
    exit 0
fi
if [[ "$sub1" == "compute" && "$sub2" == "instances" && "$sub3" == "describe" ]]; then
    if [[ "$*" == *"--format=json"* ]]; then
        st="${MOCK_RECEIPT_STATUS:-TERMINATED}"
        printf '{"name":"mock-vm","status":"%s","zone":"us-central1-a"}\\n' "$st"
        exit 0
    fi
    if [[ -f "$STATE_DIR/stopped" ]]; then
        echo "TERMINATED"
    elif [[ -f "$STATE_DIR/started" ]]; then
        echo "RUNNING"
    else
        echo "TERMINATED"
    fi
    exit 0
fi
if [[ "$sub1" == "compute" && "$sub2" == "scp" ]]; then
    cnt_file="$STATE_DIR/scp_count"
    n=0
    if [[ -f "$cnt_file" ]]; then n=$(cat "$cnt_file"); fi
    n=$((n + 1))
    echo "$n" > "$cnt_file"
    fail_n="${MOCK_SCP_FAIL_COUNT:-0}"
    if (( n <= fail_n )); then
        echo "ssh: connect to host mock port 22: Connection refused" >&2
        exit 255
    fi
    exit 0
fi
if [[ "$sub1" == "compute" && "$sub2" == "ssh" ]]; then
    exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)

    base_env = dict(os.environ)
    base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"
    base_env["SWEEP_SSH_READY_INTERVAL_SEC"] = "0"

    # Case 1: 2 transient SCP failures -> 3rd attempt succeeds, validated TERMINATED receipt written
    s1 = state_dir / "case1"
    s1.mkdir()
    r1 = tmp_path / "receipt_case1.json"
    env1 = {**base_env, "MOCK_GCLOUD_STATE": str(s1), "MOCK_SCP_FAIL_COUNT": "2", "SWEEP_SSH_READY_RETRIES": "4"}
    p1 = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--zone",
            "us-central1-a",
            "--script-dir",
            str(tmp_path / "scripts_case1"),
            "--termination-receipt-out",
            str(r1),
            "--command",
            "echo hello",
        ],
        env=env1,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"Case 1 failed ({p1.returncode}):\n{p1.stdout}\n{p1.stderr}"
    assert int((s1 / "scp_count").read_text(encoding="utf-8").strip()) == 3
    assert r1.is_file()
    r1_doc = json.loads(r1.read_text(encoding="utf-8"))
    assert r1_doc["status"] == "TERMINATED"

    # Case 2: SCP retries exhausted -> exit 88 AND termination receipt still captured cleanly!
    s2 = state_dir / "case2"
    s2.mkdir()
    r2 = tmp_path / "receipt_case2.json"
    env2 = {**base_env, "MOCK_GCLOUD_STATE": str(s2), "MOCK_SCP_FAIL_COUNT": "99", "SWEEP_SSH_READY_RETRIES": "2"}
    p2 = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--zone",
            "us-central1-a",
            "--script-dir",
            str(tmp_path / "scripts_case2"),
            "--termination-receipt-out",
            str(r2),
            "--command",
            "echo hello",
        ],
        env=env2,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 88, f"Expected exit 88 on SCP retry exhaustion, got {p2.returncode}:\n{p2.stderr}"
    assert int((s2 / "scp_count").read_text(encoding="utf-8").strip()) == 2
    assert r2.is_file()
    assert json.loads(r2.read_text(encoding="utf-8"))["status"] == "TERMINATED"

    # Case 3: Non-TERMINATED final describe JSON status -> fail-closed exit 86
    s3 = state_dir / "case3"
    s3.mkdir()
    r3 = tmp_path / "receipt_case3.json"
    env3 = {
        **base_env,
        "MOCK_GCLOUD_STATE": str(s3),
        "MOCK_SCP_FAIL_COUNT": "0",
        "MOCK_RECEIPT_STATUS": "RUNNING",
        "SWEEP_SSH_READY_RETRIES": "2",
    }
    p3 = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--zone",
            "us-central1-a",
            "--script-dir",
            str(tmp_path / "scripts_case3"),
            "--termination-receipt-out",
            str(r3),
            "--command",
            "echo hello",
        ],
        env=env3,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 86, f"Expected exit 86 on non-TERMINATED receipt, got {p3.returncode}:\n{p3.stderr}"
