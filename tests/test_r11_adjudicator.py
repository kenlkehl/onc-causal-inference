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

import copy
import dataclasses
from dataclasses import dataclass
import hashlib
import importlib.util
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
            "f5_tiny_n",
            "F5",
            "infeasibility_trap",
            "rmst",
            draws=ds,
            structurally_identified=True,
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_dense",
            "f5_dense_p_gt_n",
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
            "f5_ess_collapse",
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
            "f5_multiwin_positivity",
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
            "f5_rmst_followup_wall",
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
            "f5_pair_smooth_powered",
            "F5",
            "hte_power_pair",
            "continuous",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f5_smooth_under",
            "f5_pair_smooth_underpowered",
            "F5",
            "hte_power_pair",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f5_tree_pow",
            "f5_pair_tree_powered",
            "F5",
            "hte_power_pair",
            "binary",
            draws=ds,
            cate_feasible=True,
            cate_structure="threshold_tree",
        ),
        _SynthR11Law(
            "syn_f5_tree_under",
            "f5_pair_tree_underpowered",
            "F5",
            "hte_power_pair",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="threshold_tree",
        ),
        _SynthR11Law(
            "syn_f5_negctrl_sparse_rmst",
            "f5_negctrl_sparse_rmst",
            "F5",
            "negative_control",
            "rmst",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_negctrl_sparse_pos",
            "f5_negctrl_sparse_positivity",
            "F5",
            "negative_control",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_negctrl_highdim_rct",
            "f5_negctrl_highdim_rct",
            "F5",
            "negative_control",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_negctrl_supported_ov",
            "f5_negctrl_supported_overlap",
            "F5",
            "negative_control",
            "binary",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_negctrl_highdim_iv",
            "f5_negctrl_highdim_strong_iv",
            "F5",
            "negative_control",
            "continuous",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f5_negctrl_small_n_rmst",
            "f5_negctrl_small_n_valid_rmst",
            "F5",
            "negative_control",
            "rmst",
            draws=ds,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        _SynthR11Law(
            "syn_f6_cont",
            "f6_wide_cont",
            "F6",
            "wide_tabular",
            "continuous",
            modality="tabular_only",
            draws=ds,
        ),
        _SynthR11Law(
            "syn_f6_bin",
            "f6_wide_bin",
            "F6",
            "wide_tabular",
            "binary",
            modality="tabular_only",
            draws=ds,
        ),
        _SynthR11Law(
            "syn_f6_rmst",
            "f6_wide_rmst",
            "F6",
            "wide_tabular",
            "rmst",
            modality="multimodal",
            draws=ds,
        ),
        _SynthR11Law(
            "syn_f7_cross_ident",
            "f7_copyforward_confound",
            "F7",
            "r11_adversarial_stress",
            "binary",
            modality="multimodal",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f7_infocens_rmst",
            "f7_infocens_longit_num_rmst",
            "F7",
            "r11_adversarial_stress",
            "rmst",
            modality="multimodal",
            draws=ds,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        _SynthR11Law(
            "syn_f7_cross_wall",
            "f7_partial_obs_positivity_wall",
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
            "numeric_control_family": lw.family_id if lw.has_numeric_ablations else None,
            "numeric_unit_regime": lw.numeric_unit_regime,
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
        manski_ora = (
            [-0.45, 0.55]
            if lw.outcome_type == "binary"
            else ([-250.0, 240.0] if lw.outcome_type == "rmst" else None)
        )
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
            "numeric_control_family": lw.family_id if lw.has_numeric_ablations else None,
            "numeric_unit_regime": lw.numeric_unit_regime,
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
        verified_companion_attestations=companion_doc,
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
        companion_attestations=ca_doc,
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
    assert ratchet["numerical_safety_floors_passed"] is True
    assert ratchet["safety_floors_passed"] is True
    assert ratchet["numerical_blind_dominance_passed"] is True
    assert ratchet["blind_dominance_passed"] is True
    assert ratchet["dominance_vs_r10_passed"] is True
    assert ratchet["numerical_ratchet_passed"] is True
    assert ratchet["ratchet_passed"] is True
    assert ratchet["external_governance_closure"]["verified"] is False
    assert ratchet["external_governance_closure"]["status"] == "pending_external_closure"
    assert ratchet["promotion_ratchet_fully_cleared"] is False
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
        companion_attestations=ca_doc,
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
    target_lw = next(lw for lw in laws if lw.law_id == "syn_f6_cont")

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
            base[k]["oracle"]["cate_feasible"] = target_lw.cate_feasible
            base[k]["oracle"]["cate_is_null_or_underpowered"] = target_lw.cate_is_null_or_underpowered
            base[k]["oracle"]["has_unseen_capture_shift"] = target_lw.has_unseen_capture_shift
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
            r10_base[k]["oracle"]["cate_feasible"] = target_lw.cate_feasible
            r10_base[k]["oracle"]["cate_is_null_or_underpowered"] = target_lw.cate_is_null_or_underpowered
            r10_base[k]["oracle"]["has_unseen_capture_shift"] = target_lw.has_unseen_capture_shift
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
    row = next(r for r in sc["per_law"] if r["law_id"] == "syn_f6_cont")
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
    assert "r11_adversarial_stress" in exp["by_evaluation_group"]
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
        companion_attestations=fail_doc,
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


# ---------------------------------------------------------------------------
# 8. External Astra M1 Cycle-2 Adversarial Regression Suite (P0-02..P0-09, P1-03..P1-06)
# ---------------------------------------------------------------------------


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
    cycles_used: int | None = None,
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
    return "```json\n" + json.dumps(payload, indent=2, sort_keys=True) + "\n```\n"


def _make_mock_git_repo_for_auth(tmp_path: Path, *, dirname: str = "mock_auth_repo") -> tuple[Path, str, str]:
    """Create a minimal clean git repository in tmp_path containing the 5 locked Round 11
    artifacts, oci/ tree, canonical Round 11 M3 approval reports (with terminal EOF
    oci_audit_verdict_v1 JSON blocks), and unrelated dummy docs."""
    repo = tmp_path / dirname
    repo.mkdir(parents=True, exist_ok=True)
    for rel, body in (
        ("oci/placeholder.py", "# mock oci tree\n"),
        ("docs/swarm/round11/protocol_r11.md", "# mock protocol r11\n"),
        ("benchmarks/swarm_bench_v1/adversarial_healthcare_r11_dgps.py", "# mock r11 generator\n"),
        ("benchmarks/swarm_bench_v1/anti_cheating.py", "# mock anti_cheating\n"),
        ("scripts/swarm/run_r11_dev_sweep.py", "# mock dev runner\n"),
        ("scripts/swarm/run_r11_sealed_eval.py", "# mock sealed runner\n"),
        ("README.md", "# unrelated readme\n"),
        ("NOTES.md", "# unrelated notes\n"),
        ("OTHER.md", "# unrelated other doc\n"),
    ):
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(body, encoding="utf-8")
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(repo), env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "mock freeze"], cwd=str(repo), env=git_env, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True).stdout.strip()
    oci_tree = subprocess.run(["git", "rev-parse", "HEAD:oci"], cwd=str(repo), capture_output=True, text=True, check=True).stdout.strip()

    # Write canonical Round 11 M3 approval reports terminating in oci_audit_verdict_v1 JSON blocks!
    for rel, body in (
        (
            "docs/swarm/round11/honesty_r11.md",
            f"# Honesty Guard R11\n\n{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head, oci_tree=oci_tree)}",
        ),
        (
            "docs/swarm/round11/internal_audit_03_prefreeze.md",
            f"# Internal Audit 03 Pre-Freeze\n\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head, oci_tree=oci_tree)}",
        ),
        (
            "docs/swarm/round11/astra_audit_03_prefreeze.md",
            f"# PASS — Round 11 M3 Pre-Freeze\n\n{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head, oci_tree=oci_tree, cycles_used=2)}",
        ),
    ):
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(body, encoding="utf-8")
    return repo, head, oci_tree


def _make_valid_r11_auth_record(
    tmp_path: Path,
    *,
    repo_root: Path | None = None,
    head_override: str | None = None,
    oci_tree_override: str | None = None,
    filename: str = "auth_r11.json",
    execution_host: str = "mock-vm",
    durable_root: str = "/tmp/external_custody/.r11_sealed_one_shot_claims",
    round_num: int = 11,
    milestone: str = "M4_SEALED_EVAL",
    continuity_mode: str = "pull_and_verify_sha256_before_stop",
    authorized_utc: str = "2020-01-01T00:00:00Z",
    expires_utc: str = "2099-01-01T00:00:00Z",
    overrides: dict[str, Any] | None = None,
) -> Path:
    rr = repo_root if repo_root is not None else REPO_ROOT
    head = head_override if head_override is not None else adj._git_head_sha()
    oci_tree = oci_tree_override if oci_tree_override is not None else adj._git_oci_tree_sha1(head)
    art_paths = {
        "protocol": rr / f"docs/swarm/round{round_num}/protocol_r{round_num}.md",
        "dgp_generator": rr / f"benchmarks/swarm_bench_v1/adversarial_healthcare_r{round_num}_dgps.py",
        "anti_cheating": rr / "benchmarks/swarm_bench_v1/anti_cheating.py",
        "dev_runner": rr / f"scripts/swarm/run_r{round_num}_dev_sweep.py",
        "sealed_runner": rr / f"scripts/swarm/run_r{round_num}_sealed_eval.py",
    }
    locked = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in art_paths.items()}
    rp_hon = f"docs/swarm/round{round_num}/honesty_r{round_num}.md"
    rp_aud = f"docs/swarm/round{round_num}/internal_audit_03_prefreeze.md"
    rp_ast = f"docs/swarm/round{round_num}/astra_audit_03_prefreeze.md"

    def _rsha(rel_p: str, fallback: bytes) -> str:
        fp = rr / rel_p
        return hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else hashlib.sha256(fallback).hexdigest()

    doc: dict[str, Any] = {
        "schema_version": "oci_round_auth_v1",
        "round": round_num,
        "milestone": milestone,
        "execution_head": head,
        "frozen_estimator_commit": head,
        "oci_tree_sha1": oci_tree,
        "locked_artifact_sha256s": locked,
        "verdicts": {
            "honesty": {
                "status": "APPROVED",
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_hon,
                "report_sha256": _rsha(rp_hon, b"honesty_r11_report"),
            },
            "auditor": {
                "status": "APPROVED",
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_aud,
                "report_sha256": _rsha(rp_aud, b"auditor_r11_report"),
            },
            "astra_bridge": {
                "status": "PASS",
                "cycles_used": 2,
                "open_p0": 0,
                "open_p1": 0,
                "report_path": rp_ast,
                "report_sha256": _rsha(rp_ast, b"astra_r11_report"),
            },
        },
        "prior_dev_disposition": {
            "status": "COMPLETE_NO_FLAGS",
            "summary_sha256": hashlib.sha256(b"prior_dev_r11_summary").hexdigest(),
            "human_disposition": "N/A",
        },
        "claim_custody_authority": {
            "durable_root": durable_root,
            "execution_host": execution_host,
            "continuity_mode": continuity_mode,
        },
        "coordinator_authorization": "[UNSEAL_AUTHORIZED]",
        "authorized_utc": authorized_utc,
        "expires_utc": expires_utc,
    }
    if overrides:
        doc.update(overrides)
    out_p = tmp_path / filename
    out_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_p


def _make_ident_s1_abstain_rec(
    lw: _SynthR11Law,
    d: int,
    *,
    variant: str = "round10_unified",
    primary_reason: str = "treatment_positivity_violation",
) -> dict[str, Any]:
    """Build a valid S1 abstention record on an identifiable law preserving exact canonical oracle."""
    ora = lw.expected_oracle(d)
    n_q = int(ora["n_q"])
    rec: dict[str, Any] = {
        "job_key": f"{lw.law_id}__d{d}__factual",
        "suite": "adv_r11_dev",
        "seed": 0,
        "status": "ok",
        "error": None,
        "traceback": None,
        "law_id": lw.law_id,
        "family_id": lw.family_id,
        "stress_family": lw.stress_family,
        "evaluation_group": lw.evaluation_group,
        "outcome_type": lw.outcome_type,
        "modality": lw.modality,
        "draw_idx": int(d),
        "control_kind": "factual",
        "variant": variant,
        "overrides": {},
        "commit_sha": _default_commit_for_variant(variant),
        "oci_tree_sha1": _default_oci_tree_for_variant(variant),
        "estimator_config_sha256": _default_cfg_for_variant(variant),
        "manifest_sha256": _SYNTH_MANIFEST_SHA256,
        "study_input_digest": lw.expected_study_digest(d, "factual"),
        "runtime_sec": 0.4,
        "n_ctx": int(ora["n_ctx"]),
        "n_q": n_q,
        "oracle": {
            "ate_pop": ora["ate_pop"],
            "outcome_scale": ora["outcome_scale"],
            "eif_se_n": ora["eif_se_n"],
            "eif_se_available": ora["eif_se_available"],
            "structurally_identified": ora["structurally_identified"],
            "horizon": ora["horizon"],
            "sharp_stratified_ate_bound": ora["sharp_stratified_ate_bound"],
            "unstratified_manski_ate_bound": ora["unstratified_manski_ate_bound"],
            "cate_structure": lw.cate_structure,
            "numeric_control_family": lw.family_id if lw.has_numeric_ablations else None,
            "numeric_unit_regime": lw.numeric_unit_regime,
        },
        "validation": {
            "validate_ok": True,
            "validate_error": None,
            "state": "S1",
            "state_issues": [],
            "has_strict_schema": variant in ("round11_unified", "round10_unified", "round9_unified"),
            "full_arg_validated": variant in ("round11_unified", "round10_unified", "round9_unified"),
            "strict_digest_ok": variant in ("round11_unified", "round10_unified", "round9_unified"),
            "digest_sha256": hashlib.sha256(f"s1:{lw.law_id}:{d}:{variant}".encode("utf-8")).hexdigest(),
        },
        "decision": {
            "abstained": True,
            "point_estimate_withheld": True,
            "abstention_reason": primary_reason,
            "ate_abstention_reasons": [primary_reason],
            "cate_abstained": True,
            "selected_alpha": 0.0,
        },
        "metrics": {},
        "arrays": {
            "query_structural_supported": [True] * n_q,
            "unsupported_query_mask": list(ora["unsupported_query_mask"]),
        },
        "diagnostics": {"abstained": True, "identification_bounds": {"regime": "A"}},
    }
    return _stamp_synth_checkpoint_sha(rec)


def test_astra11_m1_p0_02_zero_common_support_fails_closed() -> None:
    """ASTRA11-M1-P0-02: When baseline legitimately abstains on ALL draws of a mandatory subset
    (common_n_draws == 0), every mandatory paired gate & blind-dominance check MUST fail closed!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    single_law = next(lw for lw in laws if lw.family_id == "f3_numeric_single_unit")
    # Make R10 legitimately abstain on ALL draws of f3_numeric_single_unit while degrading candidate!
    r10_abstained = dict(r10_base)
    cand_degraded = dict(cand)
    for d in single_law.draws:
        k = f"{single_law.law_id}__d{d}__factual"
        r10_abstained[k] = _make_ident_s1_abstain_rec(
            single_law,
            d,
            variant="round10_unified",
            primary_reason="treatment_positivity_violation",
        )
        cand_degraded[k] = _make_released_rec(
            single_law,
            d,
            variant="round11_unified",
            ate_err_scaled=0.50,
            arm_noise_scaled=0.90,
            cate_noise_scaled=0.90,
        )
    sc = adj.score_records(
        cand_degraded,
        base,
        r10_base_all=r10_abstained,
        laws=laws,
        threshold_profile="dev",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    g5 = sc["gates"]["gate5"]
    assert g5["f3_numeric_single_arm_rmse_vs_r10"]["common_n_draws"] == 0
    assert g5["f3_numeric_single_arm_rmse_vs_r10"]["baseline_failed_all"] is True
    assert g5["checks"]["r10_f3_numeric_single_arm_gain"] is False
    assert g5["checks"]["r10_f3_numeric_single_pehe_gain"] is False
    assert g5["passed"] is False
    assert sc["ratchet_assessment"]["dominance_vs_r10"]["f3_numeric_single_unit_gain_vs_r10"] is False
    assert sc["ratchet_assessment"]["numerical_blind_dominance_passed"] is False


def test_astra11_m1_p0_03_common_support_cate_slope_per_law_cov_and_markdown() -> None:
    """ASTRA11-M1-P0-03: Strict paired common-support on r10_cate_slope_non_worse, per-law CI
    coverage, and Markdown per-law arm/ATE/CI tables (zero mixed denominators!)."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    pow_laws = [lw for lw in laws if lw.ate_feasible and lw.cate_feasible]
    cand_mod = dict(cand)
    r10_mod = dict(r10_base)

    # Set ALL powered laws out-of-band so r10_cate_slope_non_worse depends on |cand - 1| <= |r10 - 1|.
    # On draws 0,1: R10 abstains legitimately while cand has low slope (1.196 -> pulls uncond mean down to ~1.416).
    # On draws 2,3 (common support): cand has worse slope (1.6364) than R10 (1.4703)!
    for lw in pow_laws:
        for d in lw.draws:
            k = f"{lw.law_id}__d{d}__factual"
            if d in (0, 1):
                r10_mod[k] = _make_ident_s1_abstain_rec(
                    lw, d, variant="round10_unified", primary_reason="treatment_positivity_violation"
                )
                rec_c = json.loads(json.dumps(cand_mod[k]))
                rec_c["metrics"]["cate_slope"] = 1.1962
                cand_mod[k] = rec_c
            else:
                rec_c = json.loads(json.dumps(cand_mod[k]))
                rec_c["metrics"]["cate_slope"] = 1.6364
                cand_mod[k] = rec_c
                rec_r = json.loads(json.dumps(r10_mod[k]))
                rec_r["metrics"]["cate_slope"] = 1.4703
                r10_mod[k] = rec_r

    # Also test per-law CI coverage common-support denominator separation on first powered law:
    # cand covers draws 0,1 (where R10 abstained) and misses draws 2,3; R10 covers draws 2,3.
    first_lw = pow_laws[0]
    for d in first_lw.draws:
        k = f"{first_lw.law_id}__d{d}__factual"
        if d in (2, 3):
            cand_mod[k] = _make_released_rec(first_lw, d, variant="round11_unified", ci_covers=False)
            rec_c2 = json.loads(json.dumps(cand_mod[k]))
            rec_c2["metrics"]["cate_slope"] = 1.6364
            cand_mod[k] = rec_c2

    sc = adj.score_records(
        cand_mod,
        base,
        r10_base_all=r10_mod,
        laws=laws,
        threshold_profile="dev",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    g2 = sc["gates"]["gate2"]
    assert g2["cond_slope_law_mean"] < g2["r10_cond_slope_law_mean"]
    assert g2["cond_slope_common_r10_cand"] > g2["cond_slope_common_r10_base"]
    assert g2["checks"]["r10_cate_slope_non_worse"] is False

    row0 = next(r for r in sc["per_law"] if r["law_id"] == first_lw.law_id)
    assert row0["ci_cov"] == pytest.approx(0.50)
    assert row0["ci_cov_cand_common_r10"] == pytest.approx(0.0)
    assert row0["ci_cov_r10"] == pytest.approx(1.0)
    assert row0["ci_cov_n_paired_r10"] == 2
    assert row0["ci_cov_delta_r10"] == pytest.approx(-1.0)

    md = adj.render_scorecard_markdown(sc)
    assert "Arm Primary (Cand vs V35, Δ%)" in md
    assert "Arm Primary (Cand vs R10, Δ%)" in md
    assert "zero mixed denominators" in md


def test_astra11_m1_p0_04_duplicate_law_id_and_duplicate_draw_rejected() -> None:
    """ASTRA11-M1-P0-04: Reject duplicate law_id and duplicate per-law draws in score_records."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    with pytest.raises(ValueError, match="Duplicate law_id"):
        adj.score_records(
            cand, base, r10_base_all=r10_base, laws=(laws[0], laws[0]), threshold_profile="dev"
        )
    dup_draw_law = _SynthR11Law(
        "syn_dup_draw", "f1_skewed_bin", "F1", "calibration_hte", "binary", draws=(0, 1, 1, 2)
    )
    with pytest.raises(ValueError, match="duplicate draw index"):
        adj.score_records(
            cand, base, r10_base_all=r10_base, laws=(dup_draw_law,), threshold_profile="dev"
        )


def test_astra11_m1_p0_05_unauthenticated_gate6_promotion_evidence_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ASTRA11-M1-P0-05: Synthetic Gate 6 JSON asserting affirmative promotion_evidence booleans
    WITHOUT an authenticated companion attestations file MUST fail closed on EVERY ingestion path!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    g6_raw = _make_passing_gate6_report(companion_doc=None)
    forged_no_sha = dict(g6_raw)
    forged_no_sha["promotion_evidence"] = {
        "static_source_audit_passed": True,
        "legacy_regression_passed": True,
        "golden_v2_digests_passed": True,
    }
    forged_no_sha["promotion_evidence_complete"] = True
    forged_no_sha.pop("companion_attestations_authenticated", None)

    # Path 1: Direct score_records() without companion_attestations MUST reject!
    with pytest.raises(ValueError, match="authenticated companion attestations"):
        adj.score_records(
            cand,
            base,
            r10_base_all=r10_base,
            laws=laws,
            threshold_profile="dev",
            gate6_report=forged_no_sha,
            manifest_sha256=_SYNTH_MANIFEST_SHA256,
        )

    # Path 2: Even with a forged 64-hex companion_attestations_sha256 and NO companion file -> MUST reject!
    forged_with_sha = dict(forged_no_sha, companion_attestations_sha256="a" * 64)
    with pytest.raises(ValueError, match="authenticated companion attestations"):
        adj.score_records(
            cand,
            base,
            r10_base_all=r10_base,
            laws=laws,
            threshold_profile="dev",
            gate6_report=forged_with_sha,
            manifest_sha256=_SYNTH_MANIFEST_SHA256,
        )

    # Path 3: CLI --score-only --gate6-json with forged promotion_evidence & no companion file -> MUST reject!
    cand_dir = tmp_path / "cand_forged_g6"
    base_dir = tmp_path / "base_forged_g6"
    r10_dir = tmp_path / "r10_forged_g6"
    for d_dir, rmap in ((cand_dir, cand), (base_dir, base), (r10_dir, r10_base)):
        jdir = d_dir / "jobs"
        jdir.mkdir(parents=True, exist_ok=True)
        for jk, rec in rmap.items():
            adj._atomic_write_json(jdir / f"{jk}.json", rec)
        first = next(iter(rmap.values()))
        jman = adj._write_jobs_sha256_manifest(
            d_dir, commit_sha=str(first["commit_sha"]), variant=str(first["variant"])
        )
        assert jman is not None
        adj._atomic_write_json(
            d_dir / "run_meta.json",
            {
                "variant": str(first["variant"]),
                "commit_sha": str(first["commit_sha"]),
                "oci_tree_sha1": str(first["oci_tree_sha1"]),
                "estimator_config_sha256": str(first["estimator_config_sha256"]),
                "jobs_manifest_sha256": jman["aggregate_sha256"],
                "git_dirty": False,
                "git_dirty_start": False,
                "git_dirty_end": False,
                "git_head_start": str(first["commit_sha"]),
                "git_head_end": str(first["commit_sha"]),
                "git_head_matches_commit_sha": True,
                "git_modified_count": 0,
                "n_errors": 0,
            },
        )
    forged_p = tmp_path / "forged_gate6.json"
    adj._atomic_write_json(forged_p, forged_no_sha)
    monkeypatch.setattr(adj, "_get_r11_dev_laws", lambda: laws)
    monkeypatch.setattr(adj, "_get_r11_dev_manifest", lambda: {"manifest_sha256": _SYNTH_MANIFEST_SHA256})
    with pytest.raises(ValueError, match="authenticated companion attestations"):
        adj.main(
            [
                "--score-only",
                "--output-dir",
                str(cand_dir),
                "--baseline-dir",
                str(base_dir),
                "--r10-baseline-dir",
                str(r10_dir),
                "--gate6-json",
                str(forged_p),
                "--threshold-profile",
                "dev",
            ]
        )


def test_astra11_m1_p0_06_ratchet_auth_ablations_ceiling_ties_and_governance_separation(
    tmp_path: Path,
) -> None:
    """ASTRA11-M1-P0-06: Both numerical ratchet prongs enforce candidate auth + ablation completeness,
    strictly reject sub-ceiling ties on F4 coverage & RMST wall Jaccard, and separate numerical
    ratchet pass from external governance closure."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)

    # 1. Config aliasing R10 -> candidate_variant_authenticated == False -> BOTH ratchet prongs FAIL!
    cand_alias = {}
    for k, rec in cand.items():
        r2 = json.loads(json.dumps(rec))
        r2["estimator_config_sha256"] = adj.FROZEN_R10_DEFAULT_CONFIG_SHA256
        _stamp_synth_checkpoint_sha(r2)
        cand_alias[k] = r2
    sc_alias = adj.score_records(
        cand_alias, base, r10_base_all=r10_base, laws=laws, threshold_profile="dev", manifest_sha256=_SYNTH_MANIFEST_SHA256
    )
    assert sc_alias["ratchet_assessment"]["safety_floors"]["candidate_variant_authenticated"] is False
    assert sc_alias["ratchet_assessment"]["dominance_vs_r10"]["candidate_variant_authenticated"] is False
    assert sc_alias["ratchet_assessment"]["numerical_safety_floors_passed"] is False
    assert sc_alias["ratchet_assessment"]["numerical_blind_dominance_passed"] is False

    # 2. Missing 1 mandatory numeric ablation control -> BOTH ratchet prongs FAIL!
    cand_miss_abl = {k: v for k, v in cand.items() if not k.endswith("__numeric_digit_blind")}
    sc_miss = adj.score_records(
        cand_miss_abl,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="dev",
        gate6_report=g6,
        companion_attestations=ca_doc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_miss["ratchet_assessment"]["safety_floors"]["ablation_controls_complete_and_valid"] is False
    assert sc_miss["ratchet_assessment"]["dominance_vs_r10"]["ablation_controls_complete_and_valid"] is False
    assert sc_miss["ratchet_assessment"]["numerical_safety_floors_passed"] is False
    assert sc_miss["ratchet_assessment"]["numerical_blind_dominance_passed"] is False

    # 3. Sub-ceiling F4 CI coverage tie (both 10/12 = 0.833 < 0.92 dev cap) -> f4_ci_cov_improved_vs_r10 == False!
    f4_laws = [lw for lw in laws if lw.stress_family == "F4"]
    cand_f4_tie = dict(cand)
    r10_f4_tie = dict(r10_base)
    for lw in f4_laws[:2]:
        k0 = f"{lw.law_id}__d0__factual"
        cand_f4_tie[k0] = _make_released_rec(lw, 0, variant="round11_unified", ate_err_scaled=0.005, ci_covers=False)
        r10_f4_tie[k0] = _make_released_rec(lw, 0, variant="round10_unified", ate_err_scaled=0.04, ci_covers=False)
    sc_f4_tie = adj.score_records(
        cand_f4_tie,
        base,
        r10_base_all=r10_f4_tie,
        laws=laws,
        threshold_profile="dev",
        gate6_report=g6,
        companion_attestations=ca_doc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_f4_tie["ratchet_assessment"]["dominance_vs_r10"]["f4_ci_cov_improved_vs_r10"] is False

    # 4. Sub-ceiling RMST wall Jaccard tie (both recall=1.00 and same wall bounds with Jaccard ~0.805 < 0.99) -> False!
    rmst_wall_lw = next(lw for lw in laws if lw.ate_infeasibility_kind == "rmst_followup_wall")
    cand_wall_tie = dict(cand)
    r10_wall_tie = dict(r10_base)
    for d in rmst_wall_lw.draws:
        kw = f"{rmst_wall_lw.law_id}__d{d}__factual"
        ora_w = rmst_wall_lw.expected_oracle(d)
        sub_sb = [-48.0, 34.0]  # W_hat=82 vs W*=66 -> Jaccard = 66/82 = 0.8049 < 0.99 (sub-ceiling!)
        sub_sci = [-62.0, 48.0]
        sub_we = adj.evaluate_structural_wall_draw(
            abstained=True,
            strat_bound=sub_sb,
            strat_ci=sub_sci,
            sharp_oracle=ora_w["sharp_stratified_ate_bound"],
            manski_oracle=ora_w["unstratified_manski_ate_bound"],
            ate_pop=float(ora_w["ate_pop"]),
            h_bound=float(ora_w["horizon"]),
        )
        assert sub_we["hard_pass"] is True and 0.60 <= sub_we["jaccard"] < 0.99
        for rmap_w in (cand_wall_tie, r10_wall_tie):
            rw = json.loads(json.dumps(rmap_w[kw]))
            rw["diagnostics"]["identification_bounds"]["stratified_ate_bound"] = list(sub_sb)
            rw["diagnostics"]["identification_bounds"]["stratified_ate_ci_bound"] = list(sub_sci)
            rw["wall_eval"] = dict(sub_we)
            rmap_w[kw] = rw
    sc_wall_tie = adj.score_records(
        cand_wall_tie,
        base,
        r10_base_all=r10_wall_tie,
        laws=laws,
        threshold_profile="dev",
        gate6_report=g6,
        companion_attestations=ca_doc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_wall_tie["ratchet_assessment"]["dominance_vs_r10"]["rmst_wall_recall_and_sharpness_vs_r10"] is False


def test_astra11_m1_p1_03_dual_baseline_markdown_uncertainty_wilson_and_exploratory_tables(
    tmp_path: Path,
) -> None:
    """ASTRA11-M1-P1-03: Full dual-baseline Markdown uncertainty/breadth/LOLO tables (vs V35 AND R10),
    Wilson 95% CIs + precision note, non-adjudicatory exploratory subgroup table, and Gate 5 V35 numeric JSON."""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)
    sc = adj.score_records(
        cand,
        base,
        r10_base_all=r10_base,
        laws=laws,
        threshold_profile="dev",
        gate6_report=g6,
        companion_attestations=ca_doc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    g5 = sc["gates"]["gate5"]
    for k_v35 in (
        "f3_numeric_arm_rmse_vs_v35",
        "f3_numeric_pehe_vs_v35",
        "f3_numeric_mixed_arm_rmse_vs_v35",
        "f3_numeric_mixed_pehe_vs_v35",
        "f3_numeric_single_arm_rmse_vs_v35",
        "f3_numeric_single_pehe_vs_v35",
    ):
        assert k_v35 in g5 and g5[k_v35]["common_n_draws"] > 0

    md = adj.render_scorecard_markdown(sc)
    assert "Paired Uncertainty, Breadth & LOLO vs Archival Baseline (`v35_base`)" in md
    assert "Paired Uncertainty, Breadth & LOLO vs Promoted Default (`round10_unified`)" in md
    for endpoint in (
        "Identifiable ATE MAE",
        "Clean-Control ATE MAE",
        "Powered CATE PEHE",
        "Primary Arm Error (All Identifiable)",
        "Binary Excess Brier",
        "Binary ECE",
        "Continuous Arm RMSE",
        "RMST Arm RMSE/H",
        "F3 Mixed-SI Arm RMSE",
        "F3 Single-Unit Arm RMSE",
        "F7 Identifiable ATE MAE",
        "F7 Identifiable Arm RMSE",
    ):
        assert md.count(f"| {endpoint} |") >= 2, f"Missing dual-baseline row for {endpoint}"
    assert "Binomial Wilson 95% CIs & Prospective Precision Note" in md
    assert "12.50 pp" in md and "4.17 pp" in md
    assert "Exploratory Subgroup Breakdowns (Non-Adjudicatory Diagnostic Only)" in md
    for sl_name in ("all_eligible", "excluding_f4", "excluding_f4_and_f3_numeric", "clean_controls", "f7_fresh_stress"):
        assert f"| `{sl_name}` |" in md


def test_astra11_m1_p0_07_p1_04_auth_record_hardening_hygiene_and_launcher(tmp_path: Path) -> None:
    """ASTRA11-M1-P0-07 + P1-04: Both check_round_hygiene.py and launch_sweep.sh accept valid
    oci_round_auth_v1 records with canonical approval reports and reject every forged/stale/
    unrelated-doc/overflow/duplicate-key mutation."""
    hyg_script = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "check_round_hygiene.py"
    launcher = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "launch_sweep.sh"
    mock_repo, head, oci_tree = _make_mock_git_repo_for_auth(tmp_path)

    good_auth = _make_valid_r11_auth_record(
        tmp_path,
        repo_root=mock_repo,
        head_override=head,
        oci_tree_override=oci_tree,
        execution_host="mock-vm",
    )

    # Load check_round_hygiene module once to validate directly against mock_repo cleanly
    hyg_spec = importlib.util.spec_from_file_location("_test_check_round_hygiene", hyg_script)
    assert hyg_spec is not None and hyg_spec.loader is not None
    hyg_mod = importlib.util.module_from_spec(hyg_spec)
    hyg_spec.loader.exec_module(hyg_mod)

    # Positive: both hygiene validator & launcher --dry-run accept valid auth record with canonical reports!
    hyg_ok = hyg_mod.check_authorization_record(
        mock_repo,
        good_auth,
        round_num=11,
        expected_execution_host="mock-vm",
    )
    assert hyg_ok["status"] == "PASS", f"Valid auth rejected by hygiene: {hyg_ok}"

    p_lch_ok = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--repo",
            str(mock_repo),
            "--round",
            "11",
            "--expected-git-head",
            head,
            "--expected-oci-tree",
            oci_tree,
            "--auth-record",
            str(good_auth),
            "--command",
            "echo ok",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_lch_ok.returncode == 0, f"Valid auth rejected by launcher:\n{p_lch_ok.stdout}\n{p_lch_ok.stderr}"

    # Negative mutations — EVERY ONE MUST FAIL in BOTH check_round_hygiene.py AND launch_sweep.sh!
    base_doc = json.loads(good_auth.read_text(encoding="utf-8"))

    def _mut(name: str, mut_fn: Any) -> Path:
        d = json.loads(json.dumps(base_doc))
        mut_fn(d)
        p = tmp_path / f"bad_auth_{name}.json"
        p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        return p

    def _use_unrelated_docs(d: dict[str, Any]) -> None:
        for role, rel in (("honesty", "README.md"), ("auditor", "NOTES.md"), ("astra_bridge", "OTHER.md")):
            d["verdicts"][role]["report_path"] = rel
            d["verdicts"][role]["report_sha256"] = hashlib.sha256((mock_repo / rel).read_bytes()).hexdigest()

    # Create a canonical-path BLOCK report for astra_bridge to ensure semantic verdict parsing works!
    blk_rel = "docs/swarm/round11/astra_audit_03_prefreeze_c2.md"
    (mock_repo / blk_rel).write_text(
        f"# BLOCK — Round 11 M3\nHEAD: {head}\nOCI: {oci_tree}\n**FINAL VERDICT — BLOCK**\n",
        encoding="utf-8",
    )
    blk_sha = hashlib.sha256((mock_repo / blk_rel).read_bytes()).hexdigest()

    bad_cases: list[tuple[str, Path]] = [
        ("wrong_round", _mut("wrong_round", lambda d: d.__setitem__("round", 10))),
        ("wrong_milestone", _mut("wrong_milestone", lambda d: d.__setitem__("milestone", "M3_FREEZE"))),
        ("zero_digest", _mut("zero_digest", lambda d: d["locked_artifact_sha256s"].__setitem__("protocol", "0" * 64))),
        ("stale_artifact", _mut("stale_artifact", lambda d: d["locked_artifact_sha256s"].__setitem__("protocol", "f" * 64))),
        ("dup_verdict_sha", _mut("dup_verdict_sha", lambda d: d["verdicts"]["auditor"].__setitem__("report_sha256", d["verdicts"]["honesty"]["report_sha256"]))),
        ("bool_open_p0", _mut("bool_open_p0", lambda d: d["verdicts"]["honesty"].__setitem__("open_p0", False))),
        ("bad_continuity", _mut("bad_continuity", lambda d: d["claim_custody_authority"].__setitem__("continuity_mode", "fictional_mode"))),
        ("bad_durable_root", _mut("bad_durable_root", lambda d: d["claim_custody_authority"].__setitem__("durable_root", "/tmp/wrong_name"))),
        ("in_repo_durable_root", _mut("in_repo_durable_root", lambda d: d["claim_custody_authority"].__setitem__("durable_root", str(mock_repo / ".r11_sealed_one_shot_claims")))),
        ("fictional_frozen_commit", _mut("fictional_frozen_commit", lambda d: d.__setitem__("frozen_estimator_commit", "deadbeef" * 5))),
        ("astra_cycles_3", _mut("astra_cycles_3", lambda d: d["verdicts"]["astra_bridge"].__setitem__("cycles_used", 3))),
        ("astra_cycles_missing", _mut("astra_cycles_missing", lambda d: d["verdicts"]["astra_bridge"].pop("cycles_used", None))),
        ("astra_cycles_bool", _mut("astra_cycles_bool", lambda d: d["verdicts"]["astra_bridge"].__setitem__("cycles_used", True))),
        ("abs_report_path", _mut("abs_report_path", lambda d: d["verdicts"]["honesty"].__setitem__("report_path", "/etc/hostname"))),
        ("traversal_report_path", _mut("traversal_report_path", lambda d: d["verdicts"]["honesty"].__setitem__("report_path", "../outside.md"))),
        ("missing_report_path", _mut("missing_report_path", lambda d: d["verdicts"]["honesty"].pop("report_path", None))),
        ("unrelated_repo_docs", _mut("unrelated_repo_docs", _use_unrelated_docs)),
        ("astra_block_report", _mut("astra_block_report", lambda d: (d["verdicts"]["astra_bridge"].__setitem__("report_path", blk_rel), d["verdicts"]["astra_bridge"].__setitem__("report_sha256", blk_sha)))),
        ("future_auth_utc", _mut("future_auth_utc", lambda d: d.__setitem__("authorized_utc", "2098-01-01T00:00:00Z"))),
        ("expired", _mut("expired", lambda d: d.__setitem__("expires_utc", "2020-01-02T00:00:00Z"))),
    ]
    # Add 1e999 overflow and duplicate-key raw JSON payloads
    ovf_p = tmp_path / "bad_auth_1e999.json"
    ovf_p.write_text(good_auth.read_text(encoding="utf-8").strip()[:-1] + ', "overflow_test": 1e999}\n', encoding="utf-8")
    bad_cases.append(("float_overflow_1e999", ovf_p))

    dup_p = tmp_path / "bad_auth_dup_key.json"
    dup_p.write_text(good_auth.read_text(encoding="utf-8").strip()[:-1] + ', "round": 11}\n', encoding="utf-8")
    bad_cases.append(("duplicate_key", dup_p))

    for idx_case, (cname, bad_p) in enumerate(bad_cases):
        hyg_res = hyg_mod.check_authorization_record(
            mock_repo,
            bad_p,
            round_num=11,
            expected_execution_host="mock-vm",
        )
        assert hyg_res["status"] == "FAIL", f"Hygiene unexpectedly accepted invalid auth ({cname})!"
        if idx_case == 0:
            ph = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(hyg_script),
                    "--repo",
                    str(REPO_ROOT),
                    "--round",
                    "11",
                    "--auth-record",
                    str(bad_p),
                    "--expected-execution-host",
                    "mock-vm",
                    "--skip-ast",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert ph.returncode != 0, f"Hygiene CLI unexpectedly accepted invalid auth ({cname})!"
        pl = subprocess.run(
            [
                "bash",
                str(launcher),
                "--mode",
                "gcp-spot",
                "--vm",
                "mock-vm",
                "--repo",
                str(mock_repo),
                "--round",
                "11",
                "--expected-git-head",
                head,
                "--expected-oci-tree",
                oci_tree,
                "--auth-record",
                str(bad_p),
                "--command",
                "echo ok",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert pl.returncode != 0, f"Launcher unexpectedly accepted invalid auth ({cname})!"

    # HG11-P3-P1-01(a): Omitting --expected-git-head / --expected-oci-tree in launch_sweep.sh MUST:
    # (1) STILL reject fictional execution_head == "deadbeef"*5 against live git HEAD; AND
    # (2) Backfill ACTUAL_HEAD & ACTUAL_OCI checks from authenticated --auth-record on valid runs!
    bad_exec = _mut("fictional_exec_head", lambda d: d.__setitem__("execution_head", "deadbeef" * 5))
    pl_no_pin_bad = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--repo",
            str(mock_repo),
            "--round",
            "11",
            "--auth-record",
            str(bad_exec),
            "--command",
            "echo ok",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pl_no_pin_bad.returncode != 0, "Launcher accepted fictional execution_head when --expected-git-head omitted!"

    pl_no_pin_ok = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--repo",
            str(mock_repo),
            "--round",
            "11",
            "--auth-record",
            str(good_auth),
            "--command",
            "echo ok",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pl_no_pin_ok.returncode == 0, f"Launcher failed valid auth with omitted CLI pins:\n{pl_no_pin_ok.stderr}"
    assert f'ACTUAL_HEAD" != "{head}"' in pl_no_pin_ok.stdout
    assert f'ACTUAL_OCI" != "{oci_tree}"' in pl_no_pin_ok.stdout


def test_aud11_p3_p1_01_cate_slope_s2_vs_s3_common_support_no_reversal() -> None:
    """AUD11-P3-P1-01: common_powered_r10_keys MUST filter to draws where BOTH candidate and R10 are
    opened (state == 'S3') with finite cate_slope so partial S2-vs-S3 opening NEVER reverses direction!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    pow_laws = [lw for lw in laws if lw.ate_feasible and lw.cate_feasible]
    target_law = pow_laws[0]
    cand_mod = dict(cand)
    r10_mod = dict(r10_base)

    # Other powered laws tied at 1.45 (out-of-band so r10_cate_slope_non_worse compares |cand-1| vs |r10-1|).
    # On target_law:
    # - Candidate opens S3 on ALL 4 draws: [1.60, 1.60, 1.00, 1.00] (unconditional mean = 1.30 < 1.40).
    # - R10 opens S3 ONLY on {0, 1} ([1.40, 1.40]) and validly stays flat S2 on {2, 3} (cate_slope=None).
    # True common-S3 mean on target_law is 1.60 (cand) vs 1.40 (R10) -> cand is WORSE!
    for lw in pow_laws:
        for d in lw.draws:
            k = f"{lw.law_id}__d{d}__factual"
            rec_c = json.loads(json.dumps(cand_mod[k]))
            rec_r = json.loads(json.dumps(r10_mod[k]))
            if lw.law_id == target_law.law_id:
                rec_c["metrics"]["cate_slope"] = 1.60 if d in (0, 1) else 1.00
                if d in (0, 1):
                    rec_r["metrics"]["cate_slope"] = 1.40
                else:
                    rec_r["validation"]["state"] = "S2"
                    rec_r["decision"]["cate_abstained"] = True
                    rec_r["metrics"]["cate_slope"] = None
                    n_q = len(rec_r["arrays"]["cate_pred"])
                    rec_r["arrays"]["cate_pred"] = [float(rec_r["metrics"]["ate_pred"])] * n_q
            else:
                rec_c["metrics"]["cate_slope"] = 1.45
                rec_r["metrics"]["cate_slope"] = 1.45
            cand_mod[k] = rec_c
            r10_mod[k] = rec_r

    sc = adj.score_records(
        cand_mod,
        base,
        r10_base_all=r10_mod,
        laws=laws,
        threshold_profile="dev",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    g2 = sc["gates"]["gate2"]
    assert g2["cond_slope_common_r10_n_draws"] == len(pow_laws) * 4 - 2
    assert g2["cond_slope_common_r10_cand"] > g2["cond_slope_common_r10_base"] + 0.005
    assert g2["checks"]["r10_cate_slope_non_worse"] is False


def test_astra11_m1_p0_09_p1_06_launcher_extra_file_rejection_and_nonzero_custody_pull(
    tmp_path: Path,
) -> None:
    """ASTRA11-M1-P0-09 & P1-06:
    1. Extra unmanifested file injected into pulled staging directory MUST fail custody with exit 87
       and promote NOTHING into local destination!
    2. Remote workload exiting nonzero (exit 14) MUST STILL generate the remote SHA-256 custody
       manifest via EXIT trap, pull & verify partial output + claim archives BEFORE stopping VM,
       write TERMINATED receipt, and preserve nonzero exit code 14!"""
    launcher = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "launch_sweep.sh"
    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir()
    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        r"""#!/usr/bin/env bash
set -euo pipefail
STATE_DIR="${MOCK_GCLOUD_STATE:?}"
REMOTE_HOME="${MOCK_REMOTE_HOME:?}"
mkdir -p "$REMOTE_HOME"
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
        printf '{"name":"mock-vm","status":"TERMINATED","zone":"us-central1-a"}\n'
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
    shift 2
    recurse=0
    args=()
    for a in "$@"; do
        if [[ "$a" == "--recurse" ]]; then recurse=1
        elif [[ "$a" == --* ]]; then :
        else args+=("$a")
        fi
    done
    src="${args[0]}"
    dst="${args[1]}"
    if [[ "$dst" == mock-vm:* ]]; then
        rel="${dst#mock-vm:}"
        rel="${rel#\~/}"
        cp "$src" "$REMOTE_HOME/$rel"
    elif [[ "$src" == mock-vm:* ]]; then
        rel="${src#mock-vm:}"
        if [[ "$rel" == "~/"* ]]; then
            real_src="$REMOTE_HOME/${rel#\~/}"
        else
            real_src="$rel"
        fi
        if [[ "$recurse" -eq 1 ]]; then
            cp -r "$real_src" "$dst"
            if [[ "${MOCK_INJECT_EXTRA_FILE:-0}" == "1" && "$dst" == *"out_extra"* ]]; then
                base="$(basename "$real_src")"
                echo "unmanifested rogue payload" > "$dst/$base/rogue_unmanifested.txt"
            fi
        else
            cp "$real_src" "$dst"
        fi
    fi
    exit 0
fi
if [[ "$sub1" == "compute" && "$sub2" == "ssh" ]]; then
    cmd_arg=""
    for a in "$@"; do
        if [[ "$a" == --command=* ]]; then
            cmd_arg="${a#--command=}"
        fi
    done
    HOME="$REMOTE_HOME" bash -c "$cmd_arg"
    exit $?
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)

    base_env = dict(os.environ)
    base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '')}"
    base_env["SWEEP_SSH_READY_INTERVAL_SEC"] = "0"

    # Case A (ASTRA11-M1-P0-09): Extra unmanifested file injected into pulled output -> exit 87, ZERO promotion!
    s_a = tmp_path / "state_a"
    s_a.mkdir()
    rhome_a = tmp_path / "rhome_a"
    rwork_a = rhome_a / "work"
    rwork_a.mkdir(parents=True)
    out_dst_a = tmp_path / "out_extra_dst"
    receipt_a = tmp_path / "receipt_a.json"
    env_a = {
        **base_env,
        "MOCK_GCLOUD_STATE": str(s_a),
        "MOCK_REMOTE_HOME": str(rhome_a),
        "MOCK_INJECT_EXTRA_FILE": "1",
    }
    pa = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--workdir",
            str(rwork_a),
            "--script-dir",
            str(tmp_path / "scripts_a"),
            "--pull-src",
            "~/out_src",
            "--pull-dst",
            str(out_dst_a),
            "--termination-receipt-out",
            str(receipt_a),
            "--command",
            "mkdir -p ~/out_src && echo legitimate > ~/out_src/good.txt",
        ],
        env=env_a,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pa.returncode == 87, f"Expected exit 87 on extra unmanifested file, got {pa.returncode}:\n{pa.stdout}\n{pa.stderr}"
    assert "extra_unmanifested" in pa.stderr
    assert not out_dst_a.exists(), "Unverified staging with extra file must NEVER be promoted!"
    assert receipt_a.is_file() and json.loads(receipt_a.read_text(encoding="utf-8"))["status"] == "TERMINATED"

    # Case B (ASTRA11-M1-P1-06): Remote exits 14 after writing partial output + claim -> BOTH recovered, VM stopped, exit 14!
    s_b = tmp_path / "state_b"
    s_b.mkdir()
    rhome_b = tmp_path / "rhome_b"
    rwork_b = rhome_b / "work"
    rwork_b.mkdir(parents=True)
    out_dst_b = tmp_path / "out_partial_dst"
    claim_dst_b = tmp_path / "claim_partial_dst"
    receipt_b = tmp_path / "receipt_b.json"
    env_b = {
        **base_env,
        "MOCK_GCLOUD_STATE": str(s_b),
        "MOCK_REMOTE_HOME": str(rhome_b),
    }
    pb = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--workdir",
            str(rwork_b),
            "--script-dir",
            str(tmp_path / "scripts_b"),
            "--pull-src",
            "~/partial_out",
            "--pull-dst",
            str(out_dst_b),
            "--pull-claim-src",
            "~/.r11_sealed_one_shot_claims",
            "--pull-claim-dst",
            str(claim_dst_b),
            "--termination-receipt-out",
            str(receipt_b),
            "--command",
            "mkdir -p ~/partial_out ~/.r11_sealed_one_shot_claims && "
            "echo partial_job > ~/partial_out/job1.json && "
            "echo interrupted_claim > ~/.r11_sealed_one_shot_claims/adv_r11_sealed.claim.json && "
            "exit 14",
        ],
        env=env_b,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pb.returncode == 14, f"Expected preserved remote exit 14, got {pb.returncode}:\n{pb.stdout}\n{pb.stderr}"
    assert (out_dst_b / "job1.json").read_text(encoding="utf-8").strip() == "partial_job"
    assert (claim_dst_b / "adv_r11_sealed.claim.json").read_text(encoding="utf-8").strip() == "interrupted_claim"
    assert receipt_b.is_file() and json.loads(receipt_b.read_text(encoding="utf-8"))["status"] == "TERMINATED"

    # Case C (ASTRA11-M1-C2-P0-10): Authorized launch where --pull-claim-src designates an unrelated
    # directory with matching basename `.r11_sealed_one_shot_claims` -> REJECTED, ZERO promotion!
    s_c = tmp_path / "state_c"
    s_c.mkdir()
    rhome_c = tmp_path / "rhome_c"
    rwork_c, head_c, oci_c = _make_mock_git_repo_for_auth(rhome_c, dirname="work")
    auth_claim_dir_c = rhome_c / ".r11_sealed_one_shot_claims"
    wrong_claim_dir_c = rhome_c / "rogue_parent" / ".r11_sealed_one_shot_claims"
    wrong_claim_dir_c.mkdir(parents=True)
    (wrong_claim_dir_c / "adv_r11_sealed.claim.json").write_text('{"rogue": true}\n', encoding="utf-8")
    auth_c = _make_valid_r11_auth_record(
        tmp_path,
        repo_root=rwork_c,
        head_override=head_c,
        oci_tree_override=oci_c,
        filename="auth_c.json",
        execution_host="mock-vm",
        durable_root=str(auth_claim_dir_c),
    )
    out_dst_c = tmp_path / "out_c_dst"
    claim_dst_c = tmp_path / "claim_c_dst"
    receipt_c = tmp_path / "receipt_c.json"
    env_c = {**base_env, "MOCK_GCLOUD_STATE": str(s_c), "MOCK_REMOTE_HOME": str(rhome_c)}
    pc = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--repo",
            str(rwork_c),
            "--workdir",
            str(rwork_c),
            "--round",
            "11",
            "--auth-record",
            str(auth_c),
            "--script-dir",
            str(tmp_path / "scripts_c"),
            "--pull-src",
            "~/out_c",
            "--pull-dst",
            str(out_dst_c),
            "--pull-claim-src",
            str(wrong_claim_dir_c),
            "--pull-claim-dst",
            str(claim_dst_c),
            "--termination-receipt-out",
            str(receipt_c),
            "--command",
            "mkdir -p ~/out_c && echo ok > ~/out_c/f.txt",
        ],
        env=env_c,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pc.returncode != 0, f"Launcher unexpectedly promoted unrelated claim root:\n{pc.stdout}\n{pc.stderr}"
    assert not claim_dst_c.exists(), "Unrelated claim root must NEVER be promoted!"

    # Case D (ASTRA11-M1-P1-06 Cycle 2 exec bypass): Authorized launch with default MAX_RUNTIME_SEC=0
    # whose remote workload invokes `exec bash -c "exit 23"` -> supervisory shell preserves EXIT trap,
    # generates manifest, recovers BOTH partial output + authorized claim, stops VM, exits 23!
    s_d = tmp_path / "state_d"
    s_d.mkdir()
    rhome_d = tmp_path / "rhome_d"
    rwork_d, head_d, oci_d = _make_mock_git_repo_for_auth(rhome_d, dirname="work")
    # Remove untracked approval reports from remote workdir after capturing auth_d (use separate local repo for auth!)
    local_repo_d, head_ld, oci_ld = _make_mock_git_repo_for_auth(tmp_path, dirname="local_repo_d")
    # Clone clean committed snapshot of local_repo_d to rhome_d/work_clean so remote git status is clean!
    rwork_d_clean = rhome_d / "work_clean"
    subprocess.run(["git", "clone", "-q", str(local_repo_d), str(rwork_d_clean)], check=True)
    auth_claim_dir_d = rhome_d / ".r11_sealed_one_shot_claims"
    auth_d = _make_valid_r11_auth_record(
        tmp_path,
        repo_root=local_repo_d,
        head_override=head_ld,
        oci_tree_override=oci_ld,
        filename="auth_d.json",
        execution_host="mock-vm",
        durable_root=str(auth_claim_dir_d),
    )
    out_dst_d = tmp_path / "out_exec_dst"
    claim_dst_d = tmp_path / "claim_exec_dst"
    receipt_d = tmp_path / "receipt_d.json"
    env_d = {**base_env, "MOCK_GCLOUD_STATE": str(s_d), "MOCK_REMOTE_HOME": str(rhome_d)}
    pd = subprocess.run(
        [
            "bash",
            str(launcher),
            "--mode",
            "gcp-spot",
            "--vm",
            "mock-vm",
            "--repo",
            str(local_repo_d),
            "--workdir",
            str(rwork_d_clean),
            "--round",
            "11",
            "--auth-record",
            str(auth_d),
            "--script-dir",
            str(tmp_path / "scripts_d"),
            "--pull-src",
            "~/exec_out",
            "--pull-dst",
            str(out_dst_d),
            "--pull-claim-src",
            str(auth_claim_dir_d),
            "--pull-claim-dst",
            str(claim_dst_d),
            "--termination-receipt-out",
            str(receipt_d),
            "--command",
            "mkdir -p ~/exec_out ~/.r11_sealed_one_shot_claims && "
            "echo exec_partial > ~/exec_out/p.json && "
            "echo exec_claim > ~/.r11_sealed_one_shot_claims/adv_r11_sealed.claim.json && "
            'exec bash -c "exit 23"',
        ],
        env=env_d,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pd.returncode == 23, f"Expected preserved exec exit 23 with custody recovery, got {pd.returncode}:\n{pd.stdout}\n{pd.stderr}"
    assert (out_dst_d / "p.json").read_text(encoding="utf-8").strip() == "exec_partial"
    assert (claim_dst_d / "adv_r11_sealed.claim.json").read_text(encoding="utf-8").strip() == "exec_claim"
    assert receipt_d.is_file() and json.loads(receipt_d.read_text(encoding="utf-8"))["status"] == "TERMINATED"

    # Case E (Cycle 4 ASTRA11-M1-C2-P0-10): Under alternative continuity modes
    # (`single_host_durable_claim` and `relocated_authenticated_claim`), omitting --pull-claim-src
    # with a tilde --workdir whose sibling disagrees with authorized durable_root MUST fail BEFORE
    # workload executes, promote ZERO output, and capture TERMINATED receipt!
    for cm_alt in ("single_host_durable_claim", "relocated_authenticated_claim"):
        s_e = tmp_path / f"state_e_{cm_alt}"
        s_e.mkdir()
        rhome_e = tmp_path / f"rhome_e_{cm_alt}"
        rwork_e_wrong = rhome_e / "wrong_subdir" / "repo_clean"
        rwork_e_wrong.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", str(local_repo_d), str(rwork_e_wrong)], check=True)
        auth_dr_e = rhome_e / ".r11_sealed_one_shot_claims"
        auth_e = _make_valid_r11_auth_record(
            tmp_path,
            repo_root=local_repo_d,
            head_override=head_ld,
            oci_tree_override=oci_ld,
            filename=f"auth_e_{cm_alt}.json",
            execution_host="mock-vm",
            durable_root=str(auth_dr_e),
            continuity_mode=cm_alt,
        )
        out_dst_e = tmp_path / f"out_dst_e_{cm_alt}"
        receipt_e = tmp_path / f"receipt_e_{cm_alt}.json"
        sentinel_e = rhome_e / "workload_ran.sentinel"
        env_e = {**base_env, "MOCK_GCLOUD_STATE": str(s_e), "MOCK_REMOTE_HOME": str(rhome_e)}
        pe = subprocess.run(
            [
                "bash",
                str(launcher),
                "--mode",
                "gcp-spot",
                "--vm",
                "mock-vm",
                "--repo",
                str(local_repo_d),
                "--workdir",
                "~/wrong_subdir/repo_clean",
                "--round",
                "11",
                "--auth-record",
                str(auth_e),
                "--script-dir",
                str(tmp_path / f"scripts_e_{cm_alt}"),
                "--pull-src",
                "~/out_e",
                "--pull-dst",
                str(out_dst_e),
                "--termination-receipt-out",
                str(receipt_e),
                "--command",
                "touch ~/workload_ran.sentinel && mkdir -p ~/out_e && echo ran > ~/out_e/x.txt",
            ],
            env=env_e,
            capture_output=True,
            text=True,
            check=False,
        )
        assert pe.returncode != 0, f"{cm_alt} unauthorized tilde workdir unexpectedly exited 0!"
        assert not sentinel_e.exists(), f"{cm_alt} unauthorized tilde workdir executed workload!"
        assert not out_dst_e.exists(), f"{cm_alt} unauthorized tilde workdir promoted output!"
        assert receipt_e.is_file() and json.loads(receipt_e.read_text(encoding="utf-8"))["status"] == "TERMINATED"


# ---------------------------------------------------------------------------
# 9. External Astra M1 Cycle-3 Targeted Regression Suite (P0-02/03/04/06)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile,n_draws", [("dev", 4), ("r11_strict", 8)])
def test_astra11_c3_p0_02_every_mandatory_zero_support_fails_numerical_ratchet(
    tmp_path: Path, profile: str, n_draws: int
) -> None:
    """ASTRA11-M1-P0-02 (Cycle 3): Zero common support on ANY mandatory V35 or R10 comparison
    (MNAR, F1 binary, clean controls, or R10 S2-only powered CATE) MUST fail numerical dominance
    and the combined numerical ratchet under BOTH dev and r11_strict profiles!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=n_draws, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)

    # Sanity: unmodified full 34-law suite passes numerical ratchet!
    sc_ok = adj.score_records(
        cand, base, r10_base_all=r10_base, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_ok["ratchet_assessment"]["mandatory_common_support_complete"] is True
    assert sc_ok["ratchet_assessment"]["numerical_ratchet_passed"] is True

    # Case 1: V35 legitimately abstains on ALL MNAR draws
    base_mnar = dict(base)
    mnar_lw = next(lw for lw in laws if lw.family_id == "f2_whole_mod_mnar")
    for d in mnar_lw.draws:
        base_mnar[f"{mnar_lw.law_id}__d{d}__factual"] = _make_ident_s1_abstain_rec(mnar_lw, d, variant="v35_base")
    sc_mnar = adj.score_records(
        cand, base_mnar, r10_base_all=r10_base, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_mnar["ratchet_assessment"]["mandatory_common_support_complete"] is False
    assert "v35_f2_mnar_ate" in sc_mnar["ratchet_assessment"]["unavailable_mandatory_comparisons"]
    assert sc_mnar["all_gates_1_to_5_passed"] is False
    assert sc_mnar["promotion_eligible"] is False
    assert sc_mnar["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_mnar["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
    assert sc_mnar["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # Case 2: V35 legitimately abstains on ALL F1 skewed binary draws
    base_f1b = dict(base)
    f1b_lw = next(lw for lw in laws if lw.family_id == "f1_skewed_bin")
    for d in f1b_lw.draws:
        base_f1b[f"{f1b_lw.law_id}__d{d}__factual"] = _make_ident_s1_abstain_rec(f1b_lw, d, variant="v35_base")
    sc_f1b = adj.score_records(
        cand, base_f1b, r10_base_all=r10_base, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_f1b["ratchet_assessment"]["mandatory_common_support_complete"] is False
    assert "v35_f1_bin_brier" in sc_f1b["ratchet_assessment"]["unavailable_mandatory_comparisons"]
    assert sc_f1b["all_gates_1_to_5_passed"] is False
    assert sc_f1b["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_f1b["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # Case 3: V35 legitimately abstains on ALL clean-control draws
    base_clean = dict(base)
    for lw in laws:
        if lw.ate_feasible and lw.evaluation_group in ("wide_tabular", "negative_control"):
            for d in lw.draws:
                base_clean[f"{lw.law_id}__d{d}__factual"] = _make_ident_s1_abstain_rec(lw, d, variant="v35_base")
    sc_clean = adj.score_records(
        cand, base_clean, r10_base_all=r10_base, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_clean["ratchet_assessment"]["mandatory_common_support_complete"] is False
    assert "v35_clean_controls_ate" in sc_clean["ratchet_assessment"]["unavailable_mandatory_comparisons"]
    assert sc_clean["all_gates_1_to_5_passed"] is False
    assert sc_clean["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_clean["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # Case 3b (Cycle 4 P0-02): V35 abstains on ALL single-unit numeric draws -> Gate 5, strict eligibility,
    # safety floors, dominance, AND combined ratchet MUST ALL FAIL under BOTH profiles!
    base_su = dict(base)
    su_lw = next(lw for lw in laws if lw.family_id == "f3_numeric_single_unit")
    for d in su_lw.draws:
        base_su[f"{su_lw.law_id}__d{d}__factual"] = _make_ident_s1_abstain_rec(su_lw, d, variant="v35_base")
    sc_su = adj.score_records(
        cand, base_su, r10_base_all=r10_base, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_su["gates"]["gate5"]["checks"]["v35_f3_numeric_support_complete"] is False
    assert sc_su["gates"]["gate5"]["passed"] is False
    assert sc_su["all_gates_1_to_5_passed"] is False
    assert sc_su["promotion_eligible"] is False
    assert sc_su["ratchet_assessment"]["mandatory_common_support_complete"] is False
    assert "v35_f3_numeric_single_arm" in sc_su["ratchet_assessment"]["unavailable_mandatory_comparisons"]
    assert sc_su["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_su["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
    assert sc_su["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # Case 4: R10 validly stays flat S2 on ALL powered CATE draws (zero common S3 draws!)
    r10_s2 = dict(r10_base)
    for lw in laws:
        if lw.ate_feasible and lw.cate_feasible:
            for d in lw.draws:
                k = f"{lw.law_id}__d{d}__factual"
                rec = json.loads(json.dumps(r10_s2[k]))
                rec["validation"]["state"] = "S2"
                rec["decision"]["cate_abstained"] = True
                rec["metrics"]["cate_slope"] = None
                rec["arrays"]["cate_pred"] = [float(rec["metrics"]["ate_pred"])] * len(rec["arrays"]["cate_pred"])
                r10_s2[k] = rec
    sc_s2 = adj.score_records(
        cand, base, r10_base_all=r10_s2, laws=laws, threshold_profile=profile,
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_s2["ratchet_assessment"]["mandatory_common_support_complete"] is False
    assert "r10_powered_cate_cond_slope" in sc_s2["ratchet_assessment"]["unavailable_mandatory_comparisons"]
    assert sc_s2["all_gates_1_to_5_passed"] is False
    assert sc_s2["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_s2["ratchet_assessment"]["numerical_ratchet_passed"] is False


def test_astra11_c3_p0_03_markdown_separates_full_release_from_paired_denominators() -> None:
    """ASTRA11-M1-P0-03 (Cycle 3): Markdown Gate Overview, Paired Uncertainty tables, AND Per-Law
    tables MUST separate full-release diagnostics from baseline-specific common-support paired means
    and expose complete `(n_cand_released, n_ref_released, n_common)` release counts!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    target_lw = next(lw for lw in laws if lw.family_id == "f1_hetero_heavy_cont")
    cand_mod = dict(cand)
    r10_mod = dict(r10_base)

    # Partial R10 abstention on draws 2,3 while candidate degrades heavily on draws 2,3!
    for d in (2, 3):
        k = f"{target_lw.law_id}__d{d}__factual"
        r10_mod[k] = _make_ident_s1_abstain_rec(target_lw, d, variant="round10_unified")
        cand_mod[k] = _make_released_rec(
            target_lw, d, variant="round11_unified", ate_err_scaled=0.386, arm_noise_scaled=0.55, ci_covers=(d == 2)
        )

    sc = adj.score_records(
        cand_mod, base, r10_base_all=r10_mod, laws=laws, threshold_profile="dev",
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    c3_r10 = sc["gates"]["gate3"]["continuous"]["rmse_scaled_vs_r10"]
    assert c3_r10["n_cand_released"] > c3_r10["n_ref_released"] == c3_r10["n_common"]

    row = next(r for r in sc["per_law"] if r["law_id"] == target_lw.law_id)
    assert row["n_cand_released"] == 4
    assert row["n_r10_released"] == 2
    assert row["ate_mae_n_paired_r10"] == 2
    assert row["ate_mae_scaled"] > row["ate_mae_cand_common_r10"] + 0.10

    md = adj.render_scorecard_markdown(sc)
    assert "Full-Release Candidate Diagnostics" in md
    assert "Strict Paired Common-Support vs `v35_base`" in md
    assert "Strict Paired Common-Support vs `round10_unified`" in md
    assert "Draws (C/V35/Com)" in md and "Draws (C/R10/Com)" in md
    assert f"4/2/2" in md
    # Gate 3 overview must show paired common-support candidate & R10 means right beside rel_error_change!
    assert f"{c3_r10['cand_common']:.4f} vs {c3_r10['base_common']:.4f}" in md
    # Per-law R10 paired row must show paired candidate & R10 ATE means (NOT full-release mean beside R10 delta!)
    assert f"{row['ate_mae_cand_common_r10']:.4f} vs {row['ate_mae_r10']:.4f}" in md


def test_astra11_c3_p0_04_mixed_type_draw_collision_and_coherent_law_omission(tmp_path: Path) -> None:
    """ASTRA11-M1-P0-04 (Cycle 3):
    1. Mixed-type draw indices (0 vs '0', booleans) MUST raise ValueError before canonical key mapping!
    2. Coherent removal of an entire mandatory law (f3_numeric_single_unit) + all its candidate,
       baseline, and control records MUST fail canonical_roster_complete, all 5 strict gates,
       safety_floors_passed, blind_dominance_passed, and numerical_ratchet_passed!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)

    # 1. Mixed-type draw index collision (0 vs "0")
    bad_lw = _SynthR11Law(
        laws[0].law_id, laws[0].family_id, laws[0].stress_family, laws[0].evaluation_group,
        laws[0].outcome_type, draws=(0, "0", 1, 2),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="non-strict-int"):
        adj.score_records(
            cand, base, r10_base_all=r10_base, laws=(bad_lw,) + laws[1:], threshold_profile="dev",
            manifest_sha256=_SYNTH_MANIFEST_SHA256,
        )

    # 2. Coherent omission of f3_numeric_single_unit + all its records & controls
    omitted_id = next(lw.law_id for lw in laws if lw.numeric_unit_regime == "single_unit")
    reduced_laws = tuple(lw for lw in laws if lw.law_id != omitted_id)
    cand_red = {k: v for k, v in cand.items() if not k.startswith(f"{omitted_id}__")}
    base_red = {k: v for k, v in base.items() if not k.startswith(f"{omitted_id}__")}
    r10_red = {k: v for k, v in r10_base.items() if not k.startswith(f"{omitted_id}__")}
    sc_red = adj.score_records(
        cand_red, base_red, r10_base_all=r10_red, laws=reduced_laws, threshold_profile="dev",
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_red["canonical_roster_complete"] is False
    assert sc_red["all_gates_1_to_5_passed"] is False
    assert sc_red["promotion_eligible"] is False
    assert sc_red["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_red["ratchet_assessment"]["blind_dominance_passed"] is False
    assert sc_red["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 3. Cycle-4 P0-04: Count-preserving substitution of f3_numeric_notes_rmst with a 2nd continuous
    # numeric law (even keeping the original family_id or duplicating f3_numeric_notes_cont!) MUST FAIL!
    rmst_idx = next(i for i, lw in enumerate(laws) if lw.family_id == "f3_numeric_notes_rmst")
    rmst_orig = laws[rmst_idx]
    for sub_fid in ("f3_numeric_notes_cont", "f3_numeric_notes_rmst"):
        sub_lw = _SynthR11Law(
            rmst_orig.law_id,
            sub_fid,
            "F3",
            "sparseness_numeric",
            "continuous",
            draws=rmst_orig.draws,
            has_numeric_ablations=True,
            numeric_unit_regime="mixed_si",
            cate_structure="threshold_tree",
        )
        sub_laws = laws[:rmst_idx] + (sub_lw,) + laws[rmst_idx + 1 :]
        cand_sub, base_sub, r10_sub = dict(cand), dict(base), dict(r10_base)
        for d in sub_lw.draws:
            fk = f"{sub_lw.law_id}__d{d}__factual"
            cand_sub[fk] = _make_released_rec(sub_lw, d, variant="round11_unified", ate_err_scaled=0.022, arm_noise_scaled=0.035, cate_noise_scaled=0.035)
            base_sub[fk] = _make_released_rec(sub_lw, d, variant="v35_base", ate_err_scaled=0.085, arm_noise_scaled=0.14, cate_noise_scaled=0.16)
            r10_sub[fk] = _make_released_rec(sub_lw, d, variant="round10_unified", ate_err_scaled=0.036, arm_noise_scaled=0.075, cate_noise_scaled=0.095)
            for ck in adj.NUMERIC_CONTROL_KINDS:
                cand_sub[f"{sub_lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                    sub_lw, d, control_kind=ck, variant="round11_unified", ate_err_scaled=0.09, arm_noise_scaled=0.16, cate_noise_scaled=0.18
                )
        sc_sub = adj.score_records(
            cand_sub, base_sub, r10_base_all=r10_sub, laws=sub_laws, threshold_profile="dev",
            gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
        )
        assert sc_sub["canonical_roster_complete"] is False
        assert sc_sub["all_gates_1_to_5_passed"] is False
        assert sc_sub["promotion_eligible"] is False
        assert sc_sub["ratchet_assessment"]["safety_floors_passed"] is False
        assert sc_sub["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 4. Cycle-4 P0-04 (Astra §4.3 dev-ID-preserving experiment): Exact 34 public `r11_dev_*`
    # law IDs + EXPECTED_DEV_MANIFEST_SHA256 with a mutated scientific property on a single law
    # MUST fail `dev_law_property_mismatch_*`, `canonical_roster_complete`, Gates 1-5, and ratchet!
    live_dev_by_fid = {lw.family_id: lw for lw in adj._get_r11_dev_laws()}
    dev_id_laws = tuple(
        _SynthR11Law(
            live_dev_by_fid[lw.family_id].law_id,
            lw.family_id,
            lw.stress_family,
            lw.evaluation_group,
            # Mutate ONLY f3_numeric_notes_rmst from canonical rmst -> continuous while keeping exact r11_dev_* ID!
            "continuous" if lw.family_id == "f3_numeric_notes_rmst" else live_dev_by_fid[lw.family_id].outcome_type,
            draws=lw.draws,
            modality=live_dev_by_fid[lw.family_id].modality,
            structurally_identified=live_dev_by_fid[lw.family_id].structurally_identified,
            ate_feasible=live_dev_by_fid[lw.family_id].ate_feasible,
            ate_infeasibility_kind=live_dev_by_fid[lw.family_id].ate_infeasibility_kind,
            cate_feasible=live_dev_by_fid[lw.family_id].cate_feasible,
            cate_is_null_or_underpowered=live_dev_by_fid[lw.family_id].cate_is_null_or_underpowered,
            has_unseen_capture_shift=bool(getattr(live_dev_by_fid[lw.family_id], "has_unseen_capture_shift", False)),
            has_numeric_ablations=adj._law_has_numeric_ablations(live_dev_by_fid[lw.family_id]),
            numeric_unit_regime=adj._law_numeric_unit_regime(live_dev_by_fid[lw.family_id]),
            manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
        )
        for lw in laws
    )
    cand_dev_sub: dict[str, dict[str, Any]] = {}
    base_dev_sub: dict[str, dict[str, Any]] = {}
    r10_dev_sub: dict[str, dict[str, Any]] = {}
    for lw in dev_id_laws:
        for d in lw.draws:
            fk = f"{lw.law_id}__d{d}__factual"
            if lw.ate_feasible:
                cand_dev_sub[fk] = _make_released_rec(
                    lw, d, variant="round11_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                    ate_err_scaled=0.018, arm_noise_scaled=0.035, cate_noise_scaled=0.035,
                )
                base_dev_sub[fk] = _make_released_rec(
                    lw, d, variant="v35_base", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                    ate_err_scaled=0.085, arm_noise_scaled=0.14, cate_noise_scaled=0.16,
                )
                r10_dev_sub[fk] = _make_released_rec(
                    lw, d, variant="round10_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                    ate_err_scaled=0.036, arm_noise_scaled=0.075, cate_noise_scaled=0.095,
                )
                if lw.has_numeric_ablations:
                    for ck in adj.NUMERIC_CONTROL_KINDS:
                        cand_dev_sub[f"{lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                            lw, d, control_kind=ck, variant="round11_unified",
                            manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                            ate_err_scaled=0.09, arm_noise_scaled=0.16, cate_noise_scaled=0.18,
                        )
            else:
                cand_dev_sub[fk] = _make_trap_s1_rec(
                    lw, d, variant="round11_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                )
                base_dev_sub[fk] = _make_trap_s1_rec(
                    lw, d, variant="v35_base", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                )
                r10_dev_sub[fk] = _make_trap_s1_rec(
                    lw, d, variant="round10_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                )
    sc_dev_sub = adj.score_records(
        cand_dev_sub, base_dev_sub, r10_base_all=r10_dev_sub, laws=dev_id_laws,
        threshold_profile="dev", gate6_report=g6, companion_attestations=ca_doc,
        manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
    )
    assert sc_dev_sub["canonical_roster_complete"] is False
    assert any(
        m.startswith("dev_law_property_mismatch_") for m in sc_dev_sub["roster_missing_requirements"]
    )
    assert sc_dev_sub["all_gates_1_to_5_passed"] is False
    assert sc_dev_sub["promotion_eligible"] is False
    assert sc_dev_sub["ratchet_assessment"]["safety_floors_passed"] is False
    assert sc_dev_sub["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 5. ASTRA11-M1-P0-04 (Audit #2 exact 3-case regression across BOTH `dev` & `r11_strict` profiles
    #    AND public `r11_dev_*` dev-identity control!):
    #    (a) Malformed `"unrecognized"` numeric_unit_regime on a numeric law -> MUST FAIL!
    #    (b) Missing (`None` OR omitted attribute) numeric_unit_regime on a numeric law -> MUST FAIL!
    #        (While explicit `None` on non-numeric laws remains valid!)
    #    (c) Conflicting factual record metadata (`stress_family`, `family_id`, `evaluation_group`,
    #        `modality`, `oracle.numeric_unit_regime`, `oracle.numeric_control_family`) on a valid
    #        canonical 34-law roster -> MUST RAISE ValueError!
    from types import SimpleNamespace

    for prof_p04, n_d_p04 in (("dev", 4), ("r11_strict", 8)):
        laws_p, cand_p, base_p, r10_p, _ = _build_all_passing_r11_suite(n_draws=n_d_p04, include_r9=False)
        num_idx = next(i for i, lw in enumerate(laws_p) if lw.family_id == "f3_numeric_notes_bin")
        num_orig = laws_p[num_idx]
        non_num_lw = next(lw for lw in laws_p if lw.family_id == "f1_skewed_bin")

        # (a) & (b): Unrecognized ("unrecognized") and missing (None) numeric_unit_regime on numeric law
        for bad_reg in ("unrecognized", None):
            bad_reg_lw = _SynthR11Law(
                num_orig.law_id,
                num_orig.family_id,
                num_orig.stress_family,
                num_orig.evaluation_group,
                num_orig.outcome_type,
                draws=num_orig.draws,
                modality=num_orig.modality,
                has_numeric_ablations=True,
                numeric_unit_regime=bad_reg,
                cate_structure=num_orig.cate_structure,
            )
            bad_laws_p = laws_p[:num_idx] + (bad_reg_lw,) + laws_p[num_idx + 1 :]
            # (i) Law-only mutation without updating records conflicts with record oracle.numeric_unit_regime -> ValueError!
            with pytest.raises(ValueError, match="numeric_unit_regime"):
                adj.score_records(
                    cand_p, base_p, r10_base_all=r10_p, laws=bad_laws_p, threshold_profile=prof_p04,
                    gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
                )
            # (ii) Coherent mutation of BOTH law and records -> roster & ratchet MUST FAIL!
            cand_m, base_m, r10_m = dict(cand_p), dict(base_p), dict(r10_p)
            for d in bad_reg_lw.draws:
                fk = f"{bad_reg_lw.law_id}__d{d}__factual"
                cand_m[fk] = copy.deepcopy(cand_p[fk])
                cand_m[fk]["oracle"]["numeric_unit_regime"] = bad_reg
                base_m[fk] = copy.deepcopy(base_p[fk])
                base_m[fk]["oracle"]["numeric_unit_regime"] = bad_reg
                r10_m[fk] = copy.deepcopy(r10_p[fk])
                r10_m[fk]["oracle"]["numeric_unit_regime"] = bad_reg
                for ck in adj.NUMERIC_CONTROL_KINDS:
                    ck_k = f"{bad_reg_lw.law_id}__d{d}__{ck}"
                    cand_m[ck_k] = copy.deepcopy(cand_p[ck_k])
                    cand_m[ck_k]["oracle"]["numeric_unit_regime"] = bad_reg
            sc_bad_reg = adj.score_records(
                cand_m, base_m, r10_base_all=r10_m, laws=bad_laws_p, threshold_profile=prof_p04,
                gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
            )
            assert sc_bad_reg["canonical_roster_complete"] is False
            assert f"numeric_unit_regime_mismatch_{num_orig.family_id}" in sc_bad_reg["roster_missing_requirements"]
            assert sc_bad_reg["all_gates_1_to_5_passed"] is False
            assert sc_bad_reg["promotion_eligible"] is False
            assert sc_bad_reg["ratchet_assessment"]["safety_floors_passed"] is False
            assert sc_bad_reg["ratchet_assessment"]["blind_dominance_passed"] is False
            assert sc_bad_reg["ratchet_assessment"]["numerical_ratchet_passed"] is False

        # (b-extra): Completely omitted numeric_unit_regime attribute on a numeric law -> ValueError!
        ns_dict = {f.name: getattr(num_orig, f.name) for f in dataclasses.fields(num_orig) if f.name != "numeric_unit_regime"}
        ns_dict["expected_study_digest"] = num_orig.expected_study_digest
        ns_dict["expected_prefix_study_digest"] = num_orig.expected_prefix_study_digest
        ns_dict["expected_oracle"] = num_orig.expected_oracle
        omitted_attr_lw = SimpleNamespace(**ns_dict)
        omitted_laws_p = laws_p[:num_idx] + (omitted_attr_lw,) + laws_p[num_idx + 1 :]
        with pytest.raises(ValueError, match="numeric_unit_regime"):
            adj.score_records(
                cand_p, base_p, r10_base_all=r10_p, laws=omitted_laws_p, threshold_profile=prof_p04,
                gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
            )

        # (c): Conflicting factual record metadata on a valid canonical 34-law roster -> ValueError!
        fk_num = f"{num_orig.law_id}__d0__factual"
        fk_non = f"{non_num_lw.law_id}__d0__factual"
        for mut_lbl, target_k, mut_fn in (
            ("stress_family_conflict", fk_num, lambda r: r.__setitem__("stress_family", "F1")),
            ("family_id_conflict", fk_num, lambda r: r.__setitem__("family_id", "f1_skewed_bin")),
            ("eval_group_conflict", fk_num, lambda r: r.__setitem__("evaluation_group", "calibration_hte")),
            ("modality_conflict", fk_num, lambda r: r.__setitem__("modality", "tabular_only")),
            ("oracle_regime_unrecognized", fk_num, lambda r: r["oracle"].__setitem__("numeric_unit_regime", "unrecognized")),
            ("oracle_regime_null_on_numeric", fk_num, lambda r: r["oracle"].__setitem__("numeric_unit_regime", None)),
            ("oracle_regime_swapped", fk_num, lambda r: r["oracle"].__setitem__("numeric_unit_regime", "single_unit")),
            ("oracle_regime_deleted", fk_num, lambda r: r["oracle"].pop("numeric_unit_regime", None)),
            ("oracle_ncf_conflict", fk_num, lambda r: r["oracle"].__setitem__("numeric_control_family", "f3_numeric_single_unit")),
            ("non_numeric_spurious_regime", fk_non, lambda r: r["oracle"].__setitem__("numeric_unit_regime", "mixed_si")),
            ("non_numeric_unrecognized_regime", fk_non, lambda r: r["oracle"].__setitem__("numeric_unit_regime", "unrecognized")),
            (
                "stress_and_regime_combo",
                fk_num,
                lambda r: (r.__setitem__("stress_family", "F1"), r["oracle"].__setitem__("numeric_unit_regime", "unrecognized")),
            ),
        ):
            cand_conf = dict(cand_p)
            cand_conf[target_k] = copy.deepcopy(cand_p[target_k])
            mut_fn(cand_conf[target_k])
            with pytest.raises(ValueError, match=r"mismatch|Missing required"):
                adj.score_records(
                    cand_conf, base_p, r10_base_all=r10_p, laws=laws_p, threshold_profile=prof_p04,
                    gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
                )

    # (d): Public `r11_dev_*` dev-identity control with malformed `"unrecognized"` or `None` regime
    #      MUST fail `dev_law_property_mismatch_*`, `numeric_unit_regime_mismatch_*`, `canonical_roster_complete`,
    #      Gates 1-5, and numerical ratchet!
    for bad_dev_reg in ("unrecognized", None):
        dev_bad_laws = tuple(
            _SynthR11Law(
                live_dev_by_fid[lw.family_id].law_id,
                lw.family_id,
                lw.stress_family,
                lw.evaluation_group,
                live_dev_by_fid[lw.family_id].outcome_type,
                draws=lw.draws,
                modality=live_dev_by_fid[lw.family_id].modality,
                structurally_identified=live_dev_by_fid[lw.family_id].structurally_identified,
                ate_feasible=live_dev_by_fid[lw.family_id].ate_feasible,
                ate_infeasibility_kind=live_dev_by_fid[lw.family_id].ate_infeasibility_kind,
                cate_feasible=live_dev_by_fid[lw.family_id].cate_feasible,
                cate_is_null_or_underpowered=live_dev_by_fid[lw.family_id].cate_is_null_or_underpowered,
                has_unseen_capture_shift=bool(live_dev_by_fid[lw.family_id].has_unseen_capture_shift),
                has_numeric_ablations=bool(live_dev_by_fid[lw.family_id].has_numeric_ablations),
                numeric_unit_regime=(
                    bad_dev_reg if lw.family_id == "f3_numeric_notes_bin" else live_dev_by_fid[lw.family_id].numeric_unit_regime
                ),
                manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
            )
            for lw in laws
        )
        cand_db: dict[str, dict[str, Any]] = {}
        base_db: dict[str, dict[str, Any]] = {}
        r10_db: dict[str, dict[str, Any]] = {}
        for lw in dev_bad_laws:
            for d in lw.draws:
                fk = f"{lw.law_id}__d{d}__factual"
                if lw.ate_feasible:
                    cand_db[fk] = _make_released_rec(
                        lw, d, variant="round11_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                        ate_err_scaled=0.018, arm_noise_scaled=0.035, cate_noise_scaled=0.035,
                    )
                    base_db[fk] = _make_released_rec(
                        lw, d, variant="v35_base", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                        ate_err_scaled=0.085, arm_noise_scaled=0.14, cate_noise_scaled=0.16,
                    )
                    r10_db[fk] = _make_released_rec(
                        lw, d, variant="round10_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                        ate_err_scaled=0.036, arm_noise_scaled=0.075, cate_noise_scaled=0.095,
                    )
                    if lw.has_numeric_ablations:
                        for ck in adj.NUMERIC_CONTROL_KINDS:
                            cand_db[f"{lw.law_id}__d{d}__{ck}"] = _make_released_rec(
                                lw, d, control_kind=ck, variant="round11_unified",
                                manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
                                ate_err_scaled=0.09, arm_noise_scaled=0.16, cate_noise_scaled=0.18,
                            )
                else:
                    cand_db[fk] = _make_trap_s1_rec(lw, d, variant="round11_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256)
                    base_db[fk] = _make_trap_s1_rec(lw, d, variant="v35_base", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256)
                    r10_db[fk] = _make_trap_s1_rec(lw, d, variant="round10_unified", manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256)
        sc_db = adj.score_records(
            cand_db, base_db, r10_base_all=r10_db, laws=dev_bad_laws, threshold_profile="dev",
            gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=adj.EXPECTED_DEV_MANIFEST_SHA256,
        )
        assert sc_db["canonical_roster_complete"] is False
        assert "numeric_unit_regime_mismatch_f3_numeric_notes_bin" in sc_db["roster_missing_requirements"]
        assert any(m.startswith("dev_law_property_mismatch_") for m in sc_db["roster_missing_requirements"])
        assert sc_db["all_gates_1_to_5_passed"] is False
        assert sc_db["promotion_eligible"] is False
        assert sc_db["ratchet_assessment"]["safety_floors_passed"] is False
        assert sc_db["ratchet_assessment"]["numerical_ratchet_passed"] is False


def test_astra11_c3_p0_06_strict_section5_calibration_improvement_in_dominance(tmp_path: Path) -> None:
    """ASTRA11-M1-P0-06 (Cycle 3): protocol_r11.md §5 requires strict improvement on binary ECE and
    continuous bias vs R10 in blind_dominance_passed — regressions within Gate 3's +0.005 tolerance
    AND non-zero exact ties MUST fail numerical dominance!"""
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)

    # 1. Binary ECE regression within Gate 3's +0.005 tolerance AND exact non-zero tie ->
    # Gate 3 keeps its pre-registered §4 tolerance while §5 strict dominance MUST fail closed!
    for r10_bin_bias in (0.012, 0.015):
        cand_b = dict(cand)
        r10_b = dict(r10_base)
        for lw in laws:
            if lw.ate_feasible and lw.outcome_type == "binary":
                for d in lw.draws:
                    k = f"{lw.law_id}__d{d}__factual"
                    cand_b[k] = _make_released_rec(
                        lw,
                        d,
                        variant="round11_unified",
                        ate_err_scaled=0.012 if lw.stress_family == "F4" else 0.018,
                        arm_noise_scaled=0.010,
                        arm_bias_scaled=0.015,
                        cate_noise_scaled=0.035,
                        q14_scale_err=0.01,
                    )
                    r10_b[k] = _make_released_rec(
                        lw,
                        d,
                        variant="round10_unified",
                        ate_err_scaled=0.012 if lw.stress_family == "F4" else 0.018,
                        arm_noise_scaled=0.010,
                        arm_bias_scaled=r10_bin_bias,
                        cate_noise_scaled=0.035,
                        q14_scale_err=0.01,
                    )
        sc_b = adj.score_records(
            cand_b, base, r10_base_all=r10_b, laws=laws, threshold_profile="dev",
            gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
        )
        ece_pair = sc_b["gates"]["gate3"]["binary"]["ece_vs_r10"]
        assert ece_pair["cand_common"] >= ece_pair["base_common"] - 1e-12
        assert ece_pair["cand_common"] <= ece_pair["base_common"] + 0.005
        # Gate 3 keeps its pre-registered +0.005 rule, while §5 dominance MUST fail closed!
        assert sc_b["gates"]["gate3"]["checks"]["r10_bin_ece_improved"] is True
        assert sc_b["ratchet_assessment"]["dominance_vs_r10"]["bin_ece_improved_vs_r10"] is False
        assert sc_b["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
        assert sc_b["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 2. Continuous scaled bias exact non-zero tie (0.018 vs 0.018) -> §5 dominance MUST fail closed!
    cand_c = dict(cand)
    r10_c = dict(r10_base)
    for lw in laws:
        if lw.ate_feasible and lw.outcome_type == "continuous":
            for d in lw.draws:
                k = f"{lw.law_id}__d{d}__factual"
                cand_c[k] = _make_released_rec(
                    lw,
                    d,
                    variant="round11_unified",
                    ate_err_scaled=0.012 if lw.stress_family == "F4" else 0.022,
                    arm_noise_scaled=0.035,
                    arm_bias_scaled=0.018,
                    cate_noise_scaled=0.035,
                    q14_scale_err=0.02,
                )
                r10_c[k] = _make_released_rec(
                    lw,
                    d,
                    variant="round10_unified",
                    ate_err_scaled=0.012 if lw.stress_family == "F4" else 0.022,
                    arm_noise_scaled=0.075,
                    arm_bias_scaled=0.018,
                    cate_noise_scaled=0.095,
                    q14_scale_err=0.05,
                )
    sc_c = adj.score_records(
        cand_c, base, r10_base_all=r10_c, laws=laws, threshold_profile="dev",
        gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    bias_pair = sc_c["gates"]["gate3"]["continuous"]["bias_scaled_vs_r10"]
    assert bias_pair["cand_common"] > 0.01 and bias_pair["cand_common"] == pytest.approx(bias_pair["base_common"], abs=1e-9)
    assert sc_c["ratchet_assessment"]["dominance_vs_r10"]["cont_bias_improved_vs_r10"] is False
    assert sc_c["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
    assert sc_c["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 3. ASTRA11-M1-P0-06 (Audit #2 exact 3-row table across BOTH `dev` & `r11_strict` profiles!):
    #    Pure strict `<` (NO exact-zero 0 == 0 exception, NO 1e-12 forgiveness):
    #    (0.0, 0.0), (2e-13, 2e-13), AND (6e-13, 2e-13) MUST ALL FAIL both binary ECE and
    #    continuous bias strict-improvement predicates, blind dominance, and numerical ratchet!
    for prof_p06, n_d_p06 in (("dev", 4), ("r11_strict", 8)):
        laws_p6, cand_p6, base_p6, r10_p6, _ = _build_all_passing_r11_suite(n_draws=n_d_p06, include_r9=False)
        for cand_err_v, r10_err_v in ((0.0, 0.0), (2e-13, 2e-13), (6e-13, 2e-13)):
            cand_tb = dict(cand_p6)
            r10_tb = dict(r10_p6)
            for lw in laws_p6:
                if lw.ate_feasible and lw.outcome_type == "binary":
                    for d in lw.draws:
                        k = f"{lw.law_id}__d{d}__factual"
                        cand_tb[k] = _make_released_rec(
                            lw, d, variant="round11_unified",
                            ate_err_scaled=0.0, cate_scale=1.0, arm_noise_scaled=0.0, arm_bias_scaled=cand_err_v,
                            cate_noise_scaled=0.0, q14_scale_err=0.0,
                        )
                        r10_tb[k] = _make_released_rec(
                            lw, d, variant="round10_unified",
                            ate_err_scaled=0.0, cate_scale=1.0, arm_noise_scaled=0.0, arm_bias_scaled=r10_err_v,
                            cate_noise_scaled=0.0, q14_scale_err=0.0,
                        )
            sc_tb = adj.score_records(
                cand_tb, base_p6, r10_base_all=r10_tb, laws=laws_p6, threshold_profile=prof_p06,
                gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
            )
            ep = sc_tb["gates"]["gate3"]["binary"]["ece_vs_r10"]
            if cand_err_v == 0.0:
                assert ep["cand_common"] == 0.0 and ep["base_common"] == 0.0
            else:
                assert 0.0 < ep["base_common"] < 1e-12 and ep["cand_common"] >= ep["base_common"]
            assert sc_tb["ratchet_assessment"]["dominance_vs_r10"]["bin_ece_improved_vs_r10"] is False
            assert sc_tb["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
            assert sc_tb["ratchet_assessment"]["numerical_ratchet_passed"] is False

            cand_tc = dict(cand_p6)
            r10_tc = dict(r10_p6)
            for lw in laws_p6:
                if lw.ate_feasible and lw.outcome_type == "continuous":
                    for d in lw.draws:
                        k = f"{lw.law_id}__d{d}__factual"
                        cand_tc[k] = _make_released_rec(
                            lw, d, variant="round11_unified",
                            ate_err_scaled=0.0, cate_scale=1.0, arm_noise_scaled=0.0, arm_bias_scaled=cand_err_v,
                            cate_noise_scaled=0.0, q14_scale_err=0.0,
                        )
                        r10_tc[k] = _make_released_rec(
                            lw, d, variant="round10_unified",
                            ate_err_scaled=0.0, cate_scale=1.0, arm_noise_scaled=0.0, arm_bias_scaled=r10_err_v,
                            cate_noise_scaled=0.0, q14_scale_err=0.0,
                        )
            sc_tc = adj.score_records(
                cand_tc, base_p6, r10_base_all=r10_tc, laws=laws_p6, threshold_profile=prof_p06,
                gate6_report=g6, companion_attestations=ca_doc, manifest_sha256=_SYNTH_MANIFEST_SHA256,
            )
            bp = sc_tc["gates"]["gate3"]["continuous"]["bias_scaled_vs_r10"]
            if cand_err_v == 0.0:
                assert bp["cand_common"] == 0.0 and bp["base_common"] == 0.0
            else:
                assert 0.0 < bp["base_common"] < 1e-12 and bp["cand_common"] >= bp["base_common"]
            assert sc_tc["ratchet_assessment"]["dominance_vs_r10"]["cont_bias_improved_vs_r10"] is False
            assert sc_tc["ratchet_assessment"]["numerical_blind_dominance_passed"] is False
            assert sc_tc["ratchet_assessment"]["numerical_ratchet_passed"] is False


def test_pass5_p0_01_p1_01_p1_02_holding_honesty_multipass_auditor_clean9_and_mixed_tilde(
    tmp_path: Path,
) -> None:
    """Pass-5 Regression Suite (`AUD11-P5-P0-01` / `HG11-P5-P0-01`, `HG11-P5-P1-01`, `HG11-P5-P1-02`):
    1. All 3 auth validators (`check_round_hygiene.py`, `launch_sweep.sh`, `run_r11_sealed_eval.py`) MUST:
       (a) REJECT a holding `honesty_r11.md` modeled on our live M1 report (standing veto banner +
           Gate-3 table row mentioning `[APPROVED: R11_SEALED_UNSEAL]` alongside `HOLD`), AND a
           withdrawn `honesty_r11.md` (Pass 1 `[APPROVED]` superseded by `WITHDRAWN` / `[VETO/HOLD]`);
       (b) ACCEPT a multi-pass `internal_audit_03_prefreeze.md` (`Pass 1 [HOLD]` -> `Pass 2 Final
           LIFTS its pre-freeze hold and emits [APPROVED: R11_M3_INTERNAL_AUDIT]`) and letter-suffixed
           `astra_audit_03b_prefreeze_c2.md`;
       (c) REJECT an `astra_bridge` report containing `Verdict: BLOCK` or `withhold [APPROVED: ...]`.
    2. `HG11-P5-P1-01`: Swapping 1 clean-control law for an extra `calibration_hte` law (`n_clean=8 != 9`)
       MUST fail `canonical_roster_complete`, Gates 1-5, and `numerical_ratchet_passed`.
    3. `HG11-P5-P1-02`: `launch_sweep.sh --mode gcp-spot --dry-run` MUST reject mixed `~` vs absolute
       `--workdir` and `--pull-claim-src` directly in local preflight."""
    import importlib.util

    hygiene_path = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "check_round_hygiene.py"
    spec_h = importlib.util.spec_from_file_location("crh_pass5_mod", hygiene_path)
    assert spec_h is not None and spec_h.loader is not None
    crh_mod = importlib.util.module_from_spec(spec_h)
    spec_h.loader.exec_module(crh_mod)

    from scripts.swarm import run_r11_sealed_eval as sealed_mod

    launcher = REPO_ROOT / ".agents" / "skills" / "causal-round-iteration" / "scripts" / "launch_sweep.sh"
    repo_p5, head_p5, oci_p5 = _make_mock_git_repo_for_auth(tmp_path, dirname="mock_repo_pass5")
    valid_dr = str((tmp_path / "custody_pass5" / ".r11_sealed_one_shot_claims").resolve())

    def _check_all_three(auth_p: Path) -> tuple[bool, bool, bool]:
        h_res = crh_mod.check_authorization_record(
            repo_p5,
            auth_p,
            round_num=11,
        )
        ok_hygiene = h_res.get("status") == "PASS"
        try:
            sealed_mod.validate_and_load_authorization_record(
                auth_p,
                expected_git_head=head_p5,
                expected_oci_tree_sha1=oci_p5,
                expected_frozen_estimator_commit=head_p5,
                repo_root=repo_p5,
                verify_live_artifact_hashes=True,
            )
            ok_sealed = True
        except ValueError:
            ok_sealed = False
        lp = subprocess.run(
            [
                "bash",
                str(launcher),
                "--mode",
                "gcp-spot",
                "--vm",
                "mock-vm",
                "--repo",
                str(repo_p5),
                "--round",
                "11",
                "--auth-record",
                str(auth_p),
                "--dry-run",
                "--command",
                "echo ok",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        ok_launcher = lp.returncode == 0
        return ok_hygiene, ok_sealed, ok_launcher

    def _write_auth_with_reports(name: str, *, astra_rel: str = "docs/swarm/round11/astra_audit_03_prefreeze.md") -> Path:
        ap = _make_valid_r11_auth_record(
            tmp_path,
            repo_root=repo_p5,
            head_override=head_p5,
            oci_tree_override=oci_p5,
            filename=name,
            durable_root=valid_dr,
        )
        doc = json.loads(ap.read_text(encoding="utf-8"))
        for role, rel in (
            ("honesty", "docs/swarm/round11/honesty_r11.md"),
            ("auditor", "docs/swarm/round11/internal_audit_03_prefreeze.md"),
            ("astra_bridge", astra_rel),
        ):
            doc["verdicts"][role]["report_path"] = rel
            doc["verdicts"][role]["report_sha256"] = hashlib.sha256((repo_p5 / rel).read_bytes()).hexdigest()
        ap.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ap

    hon_p = repo_p5 / "docs/swarm/round11/honesty_r11.md"
    aud_p = repo_p5 / "docs/swarm/round11/internal_audit_03_prefreeze.md"
    ast_p = repo_p5 / "docs/swarm/round11/astra_audit_03_prefreeze.md"
    orig_hon = hon_p.read_text(encoding="utf-8")
    orig_aud = aud_p.read_text(encoding="utf-8")
    orig_ast = ast_p.read_text(encoding="utf-8")

    # 1a-i) Live-style HOLDING honesty_r11.md (veto banner + Gate-3 table row with [APPROVED: R11_SEALED_UNSEAL] & HOLD)
    hon_p.write_text(
        f"# Round 11 Honesty Guard\n"
        f"> - **`[VETO/HOLD: R11_SEALED_UNSEAL]` — STRICTLY ACTIVE (`adv_r11_sealed_runs: 0`)**\n"
        f"HEAD: {head_p5}\nOCI: {oci_p5}\n"
        f"| Gate | Desc | Status |\n|---|---|---|\n"
        f"| **Gate 3 — M3b `[APPROVED: R11_SEALED_UNSEAL]`** | freeze | **HOLD (`[VETO/HOLD: R11_SEALED_UNSEAL]` active)** |\n",
        encoding="utf-8",
    )
    assert _check_all_three(_write_auth_with_reports("auth_hold_hon.json")) == (False, False, False)

    # 1a-ii) Withdrawn honesty_r11.md (Pass 1 [APPROVED] later superseded by WITHDRAWN + [VETO/HOLD])
    hon_p.write_text(
        f"# Round 11 Honesty Guard\nHEAD: {head_p5}\nOCI: {oci_p5}\n"
        f"- Pass 1: honesty-r11 emits `[APPROVED: R11_SEALED_UNSEAL]`.\n"
        f"- Pass 2: Conditional approval is FORMALLY WITHDRAWN; `[VETO/HOLD: R11_SEALED_UNSEAL]` REMAINS ACTIVE.\n",
        encoding="utf-8",
    )
    assert _check_all_three(_write_auth_with_reports("auth_withdrawn_hon.json")) == (False, False, False)
    hon_p.write_text(
        f"# Round 11 Honesty Guard\nHEAD: {head_p5}\nOCI: {oci_p5}\n"
        f"- Final M3b Ruling: `honesty-r11` LIFTS its standing pre-freeze hold and emits `[APPROVED: R11_SEALED_UNSEAL]`.\n\n"
        f"{_fmt_verdict_block(role='honesty', verdict='APPROVED', head=head_p5, oci_tree=oci_p5)}",
        encoding="utf-8",
    )

    # 1b) Multi-pass auditor (earlier Pass 1 HOLD JSON block -> Pass 2 Final APPROVED JSON block at EOF!) + letter-suffixed Astra
    aud_p.write_text(
        f"# Internal Audit 03 Pre-Freeze\n"
        f"## Pass 1\n{_fmt_verdict_block(role='auditor', verdict='HOLD', head=head_p5, oci_tree=oci_p5, open_p0=1)}\n"
        f"## Pass 2 Final Verdict\n{_fmt_verdict_block(role='auditor', verdict='APPROVED', head=head_p5, oci_tree=oci_p5)}",
        encoding="utf-8",
    )
    ast_b_rel = "docs/swarm/round11/astra_audit_03b_prefreeze_c2.md"
    (repo_p5 / ast_b_rel).write_text(
        f"# PASS — Round 11 M3 Pre-Freeze Cycle 2\n\n"
        f"{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head_p5, oci_tree=oci_p5, cycles_used=2)}",
        encoding="utf-8",
    )
    assert _check_all_three(_write_auth_with_reports("auth_multipass_ok.json", astra_rel=ast_b_rel)) == (True, True, True)

    # 1c) Trailing revocation text AFTER a valid terminal block MUST be rejected by ALL 3 validators!
    valid_ast_txt = (
        f"# PASS — Round 11 M3\n\n"
        f"{_fmt_verdict_block(role='astra_bridge', verdict='PASS', head=head_p5, oci_tree=oci_p5, cycles_used=2)}"
    )
    for tag_rev, suffix in (
        ("verdict_withdrawn", "\n**Verdict:** WITHDRAWN\n"),
        ("verdict_hold", "\n**Verdict:** HOLD\n"),
        ("approval_revoked", "\n**Approval revoked.**\n"),
        ("bullet_block", "\n- **BLOCK**\n"),
        ("blockquote_block", "\n> ## **BLOCK**\n"),
    ):
        ast_p.write_text(valid_ast_txt + suffix, encoding="utf-8")
        assert _check_all_three(_write_auth_with_reports(f"auth_astra_{tag_rev}.json")) == (False, False, False)
    hon_p.write_text(orig_hon, encoding="utf-8")
    aud_p.write_text(orig_aud, encoding="utf-8")
    ast_p.write_text(orig_ast, encoding="utf-8")

    # 2) HG11-P5-P1-01: Swapping 1 wide_tabular clean control for calibration_hte -> n_clean=8 != 9 MUST FAIL!
    laws, cand, base, r10_base, _ = _build_all_passing_r11_suite(n_draws=4, include_r9=False)
    ca_path = _make_passing_companion_attestations(tmp_path)
    ca_doc = adj.validate_and_load_companion_attestations(ca_path)
    g6 = _make_passing_gate6_report(companion_doc=ca_doc)
    swapped_laws = list(laws)
    wt_idx = next(i for i, lw in enumerate(swapped_laws) if lw.evaluation_group == "wide_tabular")
    wt_orig = swapped_laws[wt_idx]
    swapped_laws[wt_idx] = _SynthR11Law(
        wt_orig.law_id,
        wt_orig.family_id,
        wt_orig.stress_family,
        "calibration_hte",
        wt_orig.outcome_type,
        modality=wt_orig.modality,
        draws=wt_orig.draws,
        structurally_identified=wt_orig.structurally_identified,
        ate_feasible=wt_orig.ate_feasible,
        cate_feasible=wt_orig.cate_feasible,
        cate_is_null_or_underpowered=wt_orig.cate_is_null_or_underpowered,
    )
    # Coherently update records' evaluation_group to match the swapped law so canonical_roster_complete
    # catches n_clean=8 != 9 even when records match the swapped roster metadata!
    cand_sw, base_sw, r10_sw = dict(cand), dict(base), dict(r10_base)
    for d in wt_orig.draws:
        fk_sw = f"{wt_orig.law_id}__d{d}__factual"
        for mp in (cand_sw, base_sw, r10_sw):
            mp[fk_sw] = copy.deepcopy(mp[fk_sw])
            mp[fk_sw]["evaluation_group"] = "calibration_hte"
    sc_cl8 = adj.score_records(
        cand_sw,
        base_sw,
        r10_base_all=r10_sw,
        laws=tuple(swapped_laws),
        threshold_profile="dev",
        gate6_report=g6,
        companion_attestations=ca_doc,
        manifest_sha256=_SYNTH_MANIFEST_SHA256,
    )
    assert sc_cl8["canonical_roster_complete"] is False
    assert "expected_9_clean_control_laws_got_8" in sc_cl8["roster_missing_requirements"]
    assert sc_cl8["all_gates_1_to_5_passed"] is False
    assert sc_cl8["ratchet_assessment"]["numerical_ratchet_passed"] is False

    # 3) HG11-P5-P1-02: Mixed absolute --workdir and tilde --pull-claim-src MUST fail in local preflight!
    auth_good = _write_auth_with_reports("auth_mixed_tilde.json")
    for bad_wd, bad_cs in (
        ("/tmp/fake_repo", "~/.r11_sealed_one_shot_claims"),
        (str(Path(valid_dr).parent / "repo_work"), "~/.r11_sealed_one_shot_claims"),
        ("~/repo_work", valid_dr),
    ):
        pmix = subprocess.run(
            [
                "bash",
                str(launcher),
                "--mode",
                "gcp-spot",
                "--vm",
                "mock-vm",
                "--repo",
                str(repo_p5),
                "--workdir",
                bad_wd,
                "--pull-claim-src",
                bad_cs,
                "--round",
                "11",
                "--auth-record",
                str(auth_good),
                "--dry-run",
                "--command",
                "echo ok",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert pmix.returncode != 0, f"Mixed tilde/abs ({bad_wd}, {bad_cs}) unexpectedly passed local preflight!"
