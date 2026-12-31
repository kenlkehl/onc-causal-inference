#!/usr/bin/env python3
"""Round 11 development sweep runner & protocol_r11.md Gates 1-6 executable adjudicator.

Runner mode operates strictly on `adv_r11_dev` (34 laws x 4 draws = 136 factual
studies, plus 32 matched Gate-5 paired numeric-note ablation controls across
3 mixed-SI + 1 single-unit numeric-note laws = 168 total candidate jobs; 136
factual jobs per baseline) and optional public Gate-6 invariance probes.
Development split only.

The pure record-scoring adjudicator `score_records(...)` supports:
  - Both `dev` (D=4) and `r11_strict` (D=8) pre-registered threshold profiles from
    `protocol_r11.md` without loading any external benchmark split;
  - Dual primary baseline scoring of `round11_unified` paired against BOTH
    archival `v35_base` (`3cd5d3d6...`) AND promoted production default
    `round10_unified` (`c05f6421...`, anchored to `f8da70f6:oci = d363d72a...`),
    plus optional archival `round9_unified` (`dfc0b8e1...`);
  - Round 11 Astra Priority 7 & Audit #4 upgrades (preserving ALL Round 10
    hardening closures P0-03, P1-03..P1-08, R9-03, R9-10..R9-12, AUD10-M3-C2-P1-01):
      * Generalized `^use_r(?:[1-9]\\d+)_` False-default stripping in canonical
        config SHA-256 computation so `v35_base()`, `round9_unified()`, and
        `round10_unified()` preserve exact canonical SHA-256s under `use_r11_*`;
      * Strict paired common-support comparisons in BOTH aggregate gates AND
        per-law summaries / CSV exports (eliminating mismatched-denominator drift);
      * Paired draw-level + fixed-law Monte Carlo SEs, leave-one-law-out ranges,
        proportion-of-laws-improved (`laws_improved / laws_eligible`), Wilson
        95% CIs on coverage/recall rates, and explicitly labeled exploratory
        subgroup diagnostics;
      * Dual transparent reporting of immutable `r11_strict` Gates 1-6 AND
        `ratchet_assessment` (Safety-Floor + Blind-Dominance Ratchet);
      * R11-02 authenticated `--companion-attestations-json` ingestion binding
        `static_source_audit_passed`, `legacy_regression_passed`, and
        `golden_v2_digests_passed` into Gate 6 so `promotion_evidence_complete`
        and `gate6_promotion_ready` resolve cleanly to True.
"""
from __future__ import annotations

import os

# Pin native threads before importing numpy/scipy/torch/lightgbm.
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
    ("NUMBA_NUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("HF_HUB_OFFLINE", "1"),
    ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
    ("CUDA_VISIBLE_DEVICES", ""),
    ("PYTHONDONTWRITEBYTECODE", "1"),
):
    os.environ[_env_k] = _env_v

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import datetime as dt
import functools
import hashlib
import inspect
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import FactualStudy

FROZEN_R9_BASELINE_COMMIT = "5a8fd5769d97db9aac069d4461b56c88ae3bd84b"
# Cryptographic git tree SHA-1 of `oci/` at archival Round-9 commit `5a8fd576` (`git rev-parse 5a8fd576:oci`).
FROZEN_R9_OCI_TREE_SHA1 = "125cdf52db6e5d6faefcc1c0c2c42f04ccf58387"
FROZEN_V35_OCI_TREE_SHA1 = FROZEN_R9_OCI_TREE_SHA1
# Cryptographic anchors for Round 10 frozen estimator (`e04e6d02`) and promoted production default (`f8da70f6`).
FROZEN_R10_ESTIMATOR_COMMIT = "e04e6d02066c63d5b007b8669c02ab7d3323c2da"
FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1 = "200a5d6d626787d8a3f3310eeb73ed69e59b010d"
FROZEN_R10_PROMOTED_COMMIT = "f8da70f6c3907712207b2f2b7350d2c71d71fc5d"
FROZEN_R10_PROMOTED_OCI_TREE_SHA1 = "d363d72a17e0d79743a1b4edcac9057bb5d59816"
FROZEN_R10_BASELINE_COMMIT = FROZEN_R10_PROMOTED_COMMIT
FROZEN_R10_OCI_TREE_SHA1 = FROZEN_R10_PROMOTED_OCI_TREE_SHA1
# P0-03 / AUD-WF-P0-02: Pinned at Round 11 M1 Cycle-2 benchmark lock (`4cde1499`) & M3a candidate freeze (`fc37ac82`).
EXPECTED_DEV_MANIFEST_SHA256 = (
    "5bc1b1fbe487f2d55d75a4b0d8a1c628fbad99fae65c9990dff0bfc4f26f3dbb"
)
EXPECTED_GENERATOR_SHA256 = (
    "3915e8d0379390d061399aa8b70205bdb7fdc5480329e60ac6fe78fca751b22a"
)
FROZEN_CANDIDATE_FREEZE_COMMIT = "fc37ac8232458c87504e5783933031571cf9b835"
# Immutable sets of cryptographically anchored archival `oci/` trees per baseline role.
FROZEN_V35_ARCHIVAL_OCI_TREES: frozenset[str] = frozenset(
    {
        FROZEN_R9_OCI_TREE_SHA1,
        FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1,
        FROZEN_R10_PROMOTED_OCI_TREE_SHA1,
    }
)
FROZEN_R9_ARCHIVAL_OCI_TREES: frozenset[str] = frozenset(
    {
        FROZEN_R9_OCI_TREE_SHA1,
        FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1,
        FROZEN_R10_PROMOTED_OCI_TREE_SHA1,
    }
)
FROZEN_R10_ARCHIVAL_OCI_TREES: frozenset[str] = frozenset(
    {
        FROZEN_R10_ESTIMATOR_OCI_TREE_SHA1,
        FROZEN_R10_PROMOTED_OCI_TREE_SHA1,
    }
)
FROZEN_R9_ANCHORED_EXECUTION_COMMITS: frozenset[str] = frozenset(
    {FROZEN_R9_BASELINE_COMMIT}
)
# Canonical algorithmic default-configuration SHA-256 commitments computed directly
# from v35_base(), round9_unified(), and promoted default round10_unified().
FROZEN_V35_DEFAULT_CONFIG_SHA256 = (
    "3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3"
)
FROZEN_R9_DEFAULT_CONFIG_SHA256 = (
    "dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3"
)
FROZEN_R10_DEFAULT_CONFIG_SHA256 = (
    "c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8"
)
_BASELINE_RUNTIME_ONLY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {"n_fold_jobs", "neural_device", "verbose"}
)
_STRICT_SCHEMA_VARIANTS: frozenset[str] = frozenset(
    {"round9_unified", "round10_unified", "round11_unified"}
)
_FUTURE_ROUND_FLAG_RE = re.compile(r"^use_r([1-9]\d+)_")
COMPANION_ATTESTATIONS_SCHEMA_VERSION = "r11_companion_attestations_v1"
ALLOWED_S1_ABSTENTION_REASONS: frozenset[str] = frozenset(
    {
        "min_arm_lt_2",
        "insufficient_arm_support_for_cv",
        "insufficient_sample_size",
        "hostile_data_shape_infeasible",
        "collapsed_ess_infeasible",
        "treatment_positivity_violation",
        "insufficient_followup_support",
        "insufficient_conditional_followup_support",
        "rmst_followup_wall",
        "nonfinite_outcome_or_treatment",
        "missing_rmst_survival_fields",
        "invalid_rmst_horizon",
    }
)
_EXPECTED_DEFAULT_SEED: int = 0
_HEX40_STRICT_RE = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
_HEX64_STRICT_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
_GIT_OCI_TREE_CACHE: dict[str, str] = {}
_GIT_IS_COMMIT_CACHE: dict[str, bool] = {}
_LIVE_CAND_CONFIG_CACHE: dict[str, str | None] = {}
_EXPECTED_STUDY_AUTHORITY_CACHE: dict[tuple[str, str, int, str], dict[str, Any]] = {}

SUPPORTED_VARIANTS: tuple[str, ...] = (
    "v35_base",
    "round9_unified",
    "round10_unified",
    "round11_unified",
)

# Canonical job-key control kinds <-> DGP helper literal names
NUMERIC_CONTROL_KINDS: tuple[str, str] = (
    "numeric_digit_blind",
    "numeric_value_rand",
)
_CONTROL_KIND_TO_DGP_ARG: dict[str, str] = {
    "numeric_digit_blind": "digit_blind",
    "digit_blind": "digit_blind",
    "numeric_value_rand": "value_randomized",
    "value_randomized": "value_randomized",
}

# Pre-registered Round 11 Gate-4 expected primary reason families per infeasibility kind (6 traps).
GATE4_REASON_FAMILIES: dict[str, tuple[str, ...]] = {
    "tiny_sample_size": ("insufficient_sample_size",),
    "hostile_dense_p_gt_n": ("hostile_data_shape_infeasible",),
    "collapsed_kish_ess": ("collapsed_ess_infeasible",),
    "multiwindow_positivity_wall": ("treatment_positivity_violation",),
    "cross_modal_positivity_wall": ("treatment_positivity_violation",),
    "rmst_followup_wall": (
        "insufficient_followup_support",
        "insufficient_conditional_followup_support",
        "rmst_followup_wall",
        "empirical_followup_wall",
    ),
}

# Pre-registered protocol_r11.md threshold profiles (D=4 dev vs D=8 r11_strict).
# Dual primary baselines: archival V35_BASE (3cd5d3d6...) + promoted default round10_unified (c05f6421...).
THRESHOLD_PROFILES: dict[str, dict[str, Any]] = {
    "dev": {
        "name": "dev",
        "draws_per_law": 4,
        # Gate 1 (vs V35_BASE)
        "ate_rel_gain_min": 0.15,
        "clean_controls_ate_delta_max": 0.020,
        "f4_per_law_bias_max": 1.12,
        "f4_pooled_rms_max": 0.80,
        "overall_ci_cov_min": 0.85,
        "overall_ci_cov_max": 1.00,
        "f4_ci_cov_min": 0.75,
        "f4_ci_cov_base_cap": 0.92,
        # Gate 1 (vs promoted default round10_unified)
        "r10_ate_rel_gain_min": 0.05,
        "r10_clean_controls_ate_delta_max": 0.015,
        "r10_non_f4_ate_min_rel": -0.02,
        # Gate 2 (vs V35_BASE)
        "pehe_rel_gain_min": 0.15,
        "beats_flat_min": 0.75,
        "open_rate_min": 0.75,
        "cate_slope_min": 0.70,
        "cate_slope_max": 1.30,
        "cate_bias_max": 0.10,
        "null_false_open_max": 1.0 / 6.0,
        "null_cate_abstain_recall_min": 5.0 / 6.0,
        "null_ate_delta_max": 0.020,
        # Gate 2 (vs promoted default round10_unified)
        "r10_pehe_min_rel": -0.01,
        # Gate 3 (vs V35_BASE)
        "query_ate_coh_min": 0.90,
        "bin_f1_brier_gain_min": 0.05,
        "bin_ece_max": 0.040,
        "bin_slope_min": 0.75,
        "bin_slope_max": 1.30,
        "bin_bias_max": 0.025,
        "cont_clean_min_rel": -0.01,
        "cont_slope_min": 0.80,
        "cont_slope_max": 1.20,
        "cont_bias_max": 0.08,
        "rmst_slope_min": 0.75,
        "rmst_slope_max": 1.25,
        "rmst_bias_max": 0.030,
        "rmst_ece_max": 0.045,
        # Gate 3 (vs promoted default round10_unified)
        "r10_bin_cap_non_degrad_max": 0.005,
        "r10_cont_min_rel": -0.01,
        "r10_rmst_min_rel": -0.01,
        # Gate 4 (6 traps, 3 structural walls, 28 feasible laws)
        "overall_trap_recall_min": 0.90,
        "per_trap_min_recall": {
            "tiny_sample_size": 1.00,
            "rmst_followup_wall": 1.00,
            "collapsed_kish_ess": 0.75,
            "hostile_dense_p_gt_n": 0.75,
            "multiwindow_positivity_wall": 0.75,
            "cross_modal_positivity_wall": 0.75,
        },
        "manski_ci_cov_min": 0.90,
        "strat_ci_cov_min": 0.90,
        "ident_false_warn_max": 0.02,
        "wall_unsup_recall_min": 0.80,
        "wall_sup_spec_min": 0.90,
        # Gate 5 (vs V35_BASE + vs promoted default round10_unified)
        "f2_mnar_ate_gain_min": 0.15,
        "f2_mnar_arm_gain_min": 0.15,
        "f2_mnar_ci_cov_min": 0.75,
        "cap_shift_recall_min": 0.95,
        "f3_ate_gain_min": 0.10,
        "f3_arm_gain_min": 0.10,
        "f7_ate_gain_min": 0.15,
        "f7_arm_gain_min": 0.10,
        "numeric_ablation_gain_min": 0.15,
        "r10_f3_numeric_mixed_arm_min_rel": -0.02,
        "r10_f3_numeric_mixed_pehe_min_rel": -0.02,
        "r10_f3_numeric_single_arm_gain_min": 0.10,
        "r10_f3_numeric_single_pehe_gain_min": 0.10,
        "r10_f7_ate_min_rel": -0.01,
        "r10_f7_arm_min_rel": -0.01,
    },
    "r11_strict": {
        "name": "r11_strict",
        "draws_per_law": 8,
        # Gate 1 (vs V35_BASE)
        "ate_rel_gain_min": 0.15,
        "clean_controls_ate_delta_max": 0.015,
        "f4_per_law_bias_max": 0.80,
        "f4_pooled_rms_max": 0.55,
        "overall_ci_cov_min": 0.88,
        "overall_ci_cov_max": 0.99,
        "f4_ci_cov_min": 0.85,
        "f4_ci_cov_base_cap": 0.95,
        # Gate 1 (vs promoted default round10_unified)
        "r10_ate_rel_gain_min": 0.05,
        "r10_clean_controls_ate_delta_max": 0.010,
        "r10_non_f4_ate_min_rel": -0.02,
        # Gate 2 (vs V35_BASE)
        "pehe_rel_gain_min": 0.15,
        "beats_flat_min": 0.80,
        "open_rate_min": 0.80,
        "cate_slope_min": 0.75,
        "cate_slope_max": 1.25,
        "cate_bias_max": 0.08,
        "null_false_open_max": 0.125,
        "null_cate_abstain_recall_min": 0.875,
        "null_ate_delta_max": 0.015,
        # Gate 2 (vs promoted default round10_unified)
        "r10_pehe_min_rel": -0.01,
        # Gate 3 (vs V35_BASE)
        "query_ate_coh_min": 0.95,
        "bin_f1_brier_gain_min": 0.05,
        "bin_ece_max": 0.035,
        "bin_slope_min": 0.80,
        "bin_slope_max": 1.25,
        "bin_bias_max": 0.025,
        "cont_clean_min_rel": -0.01,
        "cont_slope_min": 0.85,
        "cont_slope_max": 1.15,
        "cont_bias_max": 0.06,
        "rmst_slope_min": 0.80,
        "rmst_slope_max": 1.20,
        "rmst_bias_max": 0.030,
        "rmst_ece_max": 0.040,
        # Gate 3 (vs promoted default round10_unified)
        "r10_bin_cap_non_degrad_max": 0.005,
        "r10_cont_min_rel": -0.01,
        "r10_rmst_min_rel": -0.01,
        # Gate 4 (6 traps, 3 structural walls, 28 feasible laws)
        "overall_trap_recall_min": 44.0 / 48.0,
        "per_trap_min_recall": {
            "tiny_sample_size": 1.00,
            "rmst_followup_wall": 1.00,
            "collapsed_kish_ess": 0.875,
            "hostile_dense_p_gt_n": 0.875,
            "multiwindow_positivity_wall": 0.875,
            "cross_modal_positivity_wall": 0.875,
        },
        "manski_ci_cov_min": 0.95,
        "strat_ci_cov_min": 0.90,
        "ident_false_warn_max": 0.02,
        "wall_unsup_recall_min": 0.80,
        "wall_sup_spec_min": 0.90,
        # Gate 5 (vs V35_BASE + vs promoted default round10_unified)
        "f2_mnar_ate_gain_min": 0.15,
        "f2_mnar_arm_gain_min": 0.15,
        "f2_mnar_ci_cov_min": 0.85,
        "cap_shift_recall_min": 0.95,
        "f3_ate_gain_min": 0.10,
        "f3_arm_gain_min": 0.10,
        "f7_ate_gain_min": 0.15,
        "f7_arm_gain_min": 0.10,
        "numeric_ablation_gain_min": 0.15,
        "r10_f3_numeric_mixed_arm_min_rel": -0.02,
        "r10_f3_numeric_mixed_pehe_min_rel": -0.02,
        "r10_f3_numeric_single_arm_gain_min": 0.10,
        "r10_f3_numeric_single_pehe_gain_min": 0.10,
        "r10_f7_ate_min_rel": -0.01,
        "r10_f7_arm_min_rel": -0.01,
    },
}


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _git_is_commit_object(ref: str) -> bool:
    """P0-03: Verify via `git cat-file -t` that `<ref>` is a genuine Git commit object (never a tree/blob/tag)."""
    ref_s = str(ref or "").strip()
    if not ref_s:
        return False
    if ref_s != "HEAD" and ref_s in _GIT_IS_COMMIT_CACHE:
        return _GIT_IS_COMMIT_CACHE[ref_s]
    try:
        out = subprocess.check_output(
            ["git", "cat-file", "-t", ref_s],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        res = out == "commit"
    except Exception:
        res = False
    if ref_s != "HEAD":
        _GIT_IS_COMMIT_CACHE[ref_s] = res
    return res


def _git_oci_tree_sha1(ref: str = "HEAD") -> str:
    """Resolve the exact 40-hex git tree SHA-1 for `<ref>:oci`, requiring `<ref>` to be a commit object."""
    ref_s = str(ref or "").strip()
    if not ref_s:
        return "unknown"
    if not _git_is_commit_object(ref_s):
        return "unknown"
    if ref_s != "HEAD" and ref_s in _GIT_OCI_TREE_CACHE:
        return _GIT_OCI_TREE_CACHE[ref_s]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{ref_s}:oci"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        res = out if _HEX40_STRICT_RE.match(out) else "unknown"
    except Exception:
        res = "unknown"
    if ref_s != "HEAD":
        _GIT_OCI_TREE_CACHE[ref_s] = res
    return res


_REQUIRED_CONTEMPORARY_GIT_TELEMETRY_KEYS: tuple[str, ...] = (
    "git_dirty",
    "git_dirty_start",
    "git_dirty_end",
    "git_head_start",
    "git_head_end",
    "git_head_matches_commit_sha",
    "git_modified_count",
    "git_diff_sha256_start",
    "git_diff_sha256_end",
    "untracked_files_count_start",
    "untracked_files_sha256_start",
)
_DEFAULT_RUNNER_ROOT_ARTIFACTS: frozenset[str] = frozenset(
    {
        "jobs_sha256_manifest.json",
        "run_meta.json",
        "gate6_probes.json",
        "scorecard.json",
        "scorecard.md",
        "per_law.csv",
    }
)


def _is_runner_output_relpath(
    rel_to_out: Path,
    *,
    allowed_job_filenames: Sequence[str] | frozenset[str] | set[str] | None = None,
    allowed_root_filenames: Sequence[str] | frozenset[str] | set[str] | None = None,
) -> bool:
    """Return True iff `rel_to_out` is strictly one of this dev runner's canonical expected output files.

    AUD10-M3-C2-P1-01: Fails closed for `jobs/*.json` unless `allowed_job_filenames` explicitly
    enumerates the exact scheduled job filenames for this run, preventing foreign JSON files
    inside `jobs/` from escaping worktree cleanliness checks.
    """
    parts = rel_to_out.parts
    root_allow = (
        frozenset(allowed_root_filenames)
        if allowed_root_filenames is not None
        else _DEFAULT_RUNNER_ROOT_ARTIFACTS
    )
    if len(parts) == 1:
        return parts[0] in root_allow
    if len(parts) == 2 and parts[0] == "jobs":
        if allowed_job_filenames is None:
            return False
        return parts[1] in allowed_job_filenames
    return False


def _validate_run_meta_git_telemetry(
    rm_doc: Mapping[str, Any] | None,
    *,
    expected_commit_sha: str | None = None,
    expected_variant: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    require_clean: bool = False,
    allow_historical_baseline_omission: bool = False,
) -> tuple[bool, str]:
    """AUD10-M3-C2-P1-01: Fail-closed validator for contemporaneous dev `run_meta.json` git telemetry.

    Enforces:
      - Complete presence of all 11 contemporary telemetry fields on every candidate run and
        every non-archival run; missing telemetry is permitted ONLY under the narrowly scoped
        historical archival baseline exception (`allow_historical_baseline_omission=True` AND
        `variant in {'v35_base', 'round9_unified'}` AND `oci_tree_sha1 == FROZEN_R9_OCI_TREE_SHA1`
        with zero telemetry keys present).
      - Strict JSON types (`bool` vs `int` vs 40/64-hex `str`), full bidirectional consistency
        between `git_dirty`, `git_dirty_start`, `git_dirty_end`, `git_head_start`, `git_head_end`,
        `git_head_matches_commit_sha`, `commit_sha`, `git_modified_count`, diff digests, and
        untracked file counts/digests.
      - When `require_clean=True` (mandatory for candidate authentication and clean verification):
        `git_dirty is False`, `git_dirty_start is False`, `git_dirty_end is False`,
        `git_head_matches_commit_sha is True`, `git_head_start == git_head_end == commit_sha`,
        `git_modified_count == 0`, both diff digests == `'clean'`, and initial untracked == `0`/`'none'`.
    """
    if not isinstance(rm_doc, Mapping):
        return False, "missing_or_malformed_run_meta"

    exp_commit = (
        expected_commit_sha.strip()
        if isinstance(expected_commit_sha, str) and _HEX40_STRICT_RE.match(expected_commit_sha.strip())
        else None
    )
    exp_var = expected_variant.strip() if isinstance(expected_variant, str) and expected_variant.strip() else None
    exp_oci = (
        expected_oci_tree_sha1.strip()
        if isinstance(expected_oci_tree_sha1, str) and _HEX40_STRICT_RE.match(expected_oci_tree_sha1.strip())
        else None
    )

    rm_commit_raw = rm_doc.get("commit_sha")
    rm_commit: str | None = None
    if "commit_sha" in rm_doc:
        if not isinstance(rm_commit_raw, str) or not _HEX40_STRICT_RE.match(rm_commit_raw.strip()):
            return False, "invalid_run_meta_commit_sha"
        rm_commit = rm_commit_raw.strip()
        if exp_commit is not None and rm_commit != exp_commit:
            return False, "run_meta_commit_sha_mismatch"

    rm_var_raw = rm_doc.get("variant")
    rm_var: str | None = None
    if "variant" in rm_doc:
        if not isinstance(rm_var_raw, str) or not rm_var_raw.strip():
            return False, "invalid_run_meta_variant"
        rm_var = rm_var_raw.strip()
        if exp_var is not None and rm_var != exp_var:
            return False, "run_meta_variant_mismatch"

    rm_oci_raw = rm_doc.get("oci_tree_sha1")
    rm_oci: str | None = None
    if "oci_tree_sha1" in rm_doc:
        if not isinstance(rm_oci_raw, str) or not _HEX40_STRICT_RE.match(rm_oci_raw.strip()):
            return False, "invalid_run_meta_oci_tree_sha1"
        rm_oci = rm_oci_raw.strip()
        if exp_oci is not None and rm_oci != exp_oci:
            return False, "run_meta_oci_tree_sha1_mismatch"

    eff_var = rm_var or exp_var or ""
    eff_oci = rm_oci or exp_oci or ""
    is_narrow_archival_baseline = bool(
        (eff_var in ("v35_base", "round9_unified") and eff_oci in FROZEN_V35_ARCHIVAL_OCI_TREES)
        or (eff_var == "round10_unified" and eff_oci in FROZEN_R10_ARCHIVAL_OCI_TREES)
    )

    present_keys = [k for k in _REQUIRED_CONTEMPORARY_GIT_TELEMETRY_KEYS if k in rm_doc]
    if not present_keys:
        if allow_historical_baseline_omission and is_narrow_archival_baseline:
            return True, "historical_archival_baseline_exempt"
        return False, "missing_required_contemporary_git_telemetry"

    missing_keys = [k for k in _REQUIRED_CONTEMPORARY_GIT_TELEMETRY_KEYS if k not in rm_doc]
    if missing_keys:
        return False, f"incomplete_contemporary_git_telemetry_missing:{','.join(missing_keys)}"

    for bk in ("git_dirty", "git_dirty_start", "git_dirty_end", "git_head_matches_commit_sha"):
        if type(rm_doc[bk]) is not bool:
            return False, f"non_bool_{bk}"

    for ik in ("git_modified_count", "untracked_files_count_start"):
        iv = rm_doc[ik]
        if type(iv) is not int or iv < 0:
            return False, f"invalid_int_{ik}"

    head_start = rm_doc["git_head_start"]
    head_end = rm_doc["git_head_end"]
    for hk, hv in (("git_head_start", head_start), ("git_head_end", head_end)):
        if not isinstance(hv, str) or (hv != "unknown" and not _HEX40_STRICT_RE.match(hv)):
            return False, f"invalid_{hk}"

    diff_start = rm_doc["git_diff_sha256_start"]
    diff_end = rm_doc["git_diff_sha256_end"]
    for dk, dv in (("git_diff_sha256_start", diff_start), ("git_diff_sha256_end", diff_end)):
        if not isinstance(dv, str) or (
            dv not in ("clean", "missing_git_dir", "git_diff_failed") and not _HEX64_STRICT_RE.match(dv)
        ):
            return False, f"invalid_{dk}"

    untr_sha_start = rm_doc["untracked_files_sha256_start"]
    if not isinstance(untr_sha_start, str) or (
        untr_sha_start not in ("none", "missing_git_dir", "git_status_failed")
        and not _HEX64_STRICT_RE.match(untr_sha_start)
    ):
        return False, "invalid_untracked_files_sha256_start"

    git_dirty: bool = rm_doc["git_dirty"]
    dirty_start: bool = rm_doc["git_dirty_start"]
    dirty_end: bool = rm_doc["git_dirty_end"]
    head_matches: bool = rm_doc["git_head_matches_commit_sha"]
    mod_cnt: int = rm_doc["git_modified_count"]
    untr_cnt_start: int = rm_doc["untracked_files_count_start"]

    # Bidirectional internal consistency checks (even when require_clean=False)
    head_moved = head_start != head_end
    if git_dirty is not bool(dirty_start or dirty_end or head_moved):
        return False, "inconsistent_git_dirty_vs_start_end_or_head"

    if dirty_start is False:
        if (
            not _HEX40_STRICT_RE.match(head_start)
            or diff_start != "clean"
            or untr_cnt_start != 0
            or untr_sha_start != "none"
        ):
            return False, "inconsistent_git_dirty_start_false"
    if dirty_end is False:
        if not _HEX40_STRICT_RE.match(head_end) or diff_end != "clean":
            return False, "inconsistent_git_dirty_end_false"
    if git_dirty is False:
        if mod_cnt != 0 or not _HEX40_STRICT_RE.match(head_start) or head_start != head_end:
            return False, "inconsistent_git_dirty_false"

    if untr_cnt_start == 0 and _HEX64_STRICT_RE.match(untr_sha_start):
        return False, "inconsistent_untracked_count_zero_with_digest"
    if untr_cnt_start > 0 and untr_sha_start == "none":
        return False, "inconsistent_untracked_count_nonzero_with_none"

    target_commit = exp_commit or rm_commit
    if target_commit is not None:
        actual_head_match = bool(
            _HEX40_STRICT_RE.match(head_start)
            and head_start == target_commit
            and head_end == target_commit
        )
        if head_matches is not actual_head_match:
            return False, "inconsistent_git_head_matches_commit_sha"
    elif head_matches is True and (not _HEX40_STRICT_RE.match(head_start) or head_start != head_end):
        return False, "inconsistent_git_head_matches_commit_sha_without_equal_heads"

    if require_clean:
        if target_commit is None or rm_commit is None or rm_commit != target_commit:
            return False, "missing_or_mismatched_run_meta_commit_sha"
        if git_dirty is not False:
            return False, "git_dirty_must_be_false"
        if dirty_start is not False:
            return False, "git_dirty_start_must_be_false"
        if dirty_end is not False:
            return False, "git_dirty_end_must_be_false"
        if head_matches is not True:
            return False, "git_head_matches_commit_sha_must_be_true"
        if head_start != target_commit or head_end != target_commit:
            return False, "git_head_must_equal_commit_sha"
        if mod_cnt != 0:
            return False, "git_modified_count_must_be_zero"
        if diff_start != "clean" or diff_end != "clean":
            return False, "git_diff_must_be_clean"
        if untr_cnt_start != 0 or untr_sha_start != "none":
            return False, "untracked_files_must_be_empty"

    return True, "ok"


def _git_worktree_state(
    repo_root: Path | None = None,
    *,
    ignore_untracked_output_dir: Path | None = None,
    allowed_job_filenames: Sequence[str] | frozenset[str] | set[str] | None = None,
    allowed_root_filenames: Sequence[str] | frozenset[str] | set[str] | None = None,
) -> dict[str, Any]:
    """AUD10-M3-P1-03 + AUD10-M3-C2-P1-01: Capture contemporaneous git worktree cleanliness fail-closed.

    Returns exact booleans and digests (`git_dirty`, `git_head`, `git_modified_count`,
    `git_diff_sha256`, `untracked_files_count`, `untracked_files_sha256`, `git_status_ok`).
    Any missing `.git` entry or subprocess failure fails closed with `git_dirty=True`.
    When `ignore_untracked_output_dir` is supplied (post-run check only), ONLY untracked
    (`??`) runner output artifacts strictly matching `allowed_root_filenames` or the explicit
    `allowed_job_filenames` inside `jobs/` are excluded; all tracked modifications, staged files,
    foreign JSON files in `jobs/`, and any other untracked files always mark `git_dirty=True`.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT.resolve()
    if not (root / ".git").exists():
        return {
            "git_head": "unknown",
            "git_dirty": True,
            "git_modified_count": 1,
            "git_diff_sha256": "missing_git_dir",
            "untracked_files_count": 0,
            "untracked_files_sha256": "missing_git_dir",
            "git_status_ok": False,
        }

    def _run_git(*git_args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", *git_args],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return None

    head_res = _run_git("rev-parse", "HEAD")
    head_raw = head_res.stdout.strip() if (head_res is not None and head_res.returncode == 0) else ""
    git_head = head_raw if _HEX40_STRICT_RE.match(head_raw) else "unknown"

    st_res = _run_git("status", "--porcelain", "-uall", "-z")
    diff_res = _run_git("diff", "HEAD")

    status_ok = bool(
        _HEX40_STRICT_RE.match(git_head)
        and st_res is not None
        and st_res.returncode == 0
        and diff_res is not None
        and diff_res.returncode == 0
    )

    if diff_res is not None and diff_res.returncode == 0:
        git_diff_sha256 = (
            hashlib.sha256(diff_res.stdout.encode("utf-8")).hexdigest()
            if diff_res.stdout
            else "clean"
        )
    else:
        git_diff_sha256 = "git_diff_failed"

    rel_out: Path | None = None
    if ignore_untracked_output_dir is not None:
        try:
            cand_rel = Path(ignore_untracked_output_dir).resolve().relative_to(root)
            if cand_rel.parts:
                rel_out = cand_rel
        except ValueError:
            rel_out = None

    entries: list[tuple[str, str]] = []
    if st_res is not None and st_res.returncode == 0:
        tokens = st_res.stdout.split("\0")
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            idx += 1
            if not tok:
                continue
            xy = tok[:2]
            rel_p = tok[3:] if len(tok) > 3 else ""
            if ("R" in xy or "C" in xy) and idx < len(tokens):
                idx += 1
            if xy == "??" and rel_out is not None and rel_p:
                try:
                    sub_rel = Path(rel_p).relative_to(rel_out)
                    if _is_runner_output_relpath(
                        sub_rel,
                        allowed_job_filenames=allowed_job_filenames,
                        allowed_root_filenames=allowed_root_filenames,
                    ):
                        continue
                except ValueError:
                    pass
            entries.append((xy, rel_p))
    else:
        entries = [("!!", "git_status_failed")]

    untracked_rel = sorted(rel_p for xy, rel_p in entries if xy == "??" and rel_p)
    if st_res is None or st_res.returncode != 0:
        untracked_sha = "git_status_failed"
    elif untracked_rel:
        uh = hashlib.sha256()
        for rel_p in untracked_rel:
            fp = root / rel_p
            uh.update(rel_p.encode("utf-8"))
            uh.update(b"\x00")
            try:
                if fp.is_symlink():
                    uh.update(b"symlink:")
                    uh.update(os.readlink(fp).encode("utf-8", errors="surrogateescape"))
                elif fp.is_file():
                    uh.update(fp.read_bytes())
            except Exception:
                uh.update(b"unreadable_untracked_file")
                status_ok = False
            uh.update(b"\x00")
        untracked_sha = uh.hexdigest()
    else:
        untracked_sha = "none"

    git_dirty = bool(
        (not status_ok)
        or bool(entries)
        or (git_diff_sha256 != "clean")
        or bool(untracked_rel)
    )
    return {
        "git_head": git_head,
        "git_dirty": git_dirty,
        "git_modified_count": int(len(entries)),
        "git_diff_sha256": git_diff_sha256,
        "untracked_files_count": int(len(untracked_rel)),
        "untracked_files_sha256": untracked_sha,
        "git_status_ok": status_ok,
    }


def _live_candidate_config_sha256(overrides: Mapping[str, Any]) -> str | None:
    """P1-08: Independently compute live round11_unified config SHA-256 whenever implemented in oci/."""
    ov_key = json.dumps(_json_safe(dict(overrides)), sort_keys=True, separators=(",", ":"))
    if ov_key in _LIVE_CAND_CONFIG_CACHE:
        return _LIVE_CAND_CONFIG_CACHE[ov_key]
    try:
        from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

        if not hasattr(UnifiedCausalPipelineV35, "round11_unified"):
            _LIVE_CAND_CONFIG_CACHE[ov_key] = None
            return None
        est = _build_estimator("round11_unified", overrides)
        sha = _compute_estimator_config_sha256(est, "round11_unified")
    except Exception:
        sha = None
    _LIVE_CAND_CONFIG_CACHE[ov_key] = sha
    return sha


def _authenticate_candidate_execution_identity(
    commit_sha: str | None,
    declared_oci_tree_sha1: str | None,
    *,
    expected_commit_sha: str | None = None,
) -> tuple[bool, str]:
    """P1-08 + P0-03: Authenticate candidate commit_sha is a genuine git commit matching declared oci_tree_sha1."""
    if not isinstance(commit_sha, str) or not _HEX40_STRICT_RE.match(commit_sha.strip()):
        return False, "candidate_invalid_commit_sha"
    c_sha = commit_sha.strip()
    if not _git_is_commit_object(c_sha):
        return False, "candidate_not_a_git_commit_object"
    if expected_commit_sha is not None:
        exp_c = str(expected_commit_sha).strip()
        if not _HEX40_STRICT_RE.match(exp_c) or c_sha != exp_c:
            return False, "candidate_commit_sha_mismatch"
    if not isinstance(declared_oci_tree_sha1, str) or not _HEX40_STRICT_RE.match(
        declared_oci_tree_sha1.strip()
    ):
        return False, "candidate_missing_or_invalid_oci_tree_sha1"
    decl_tree = declared_oci_tree_sha1.strip()
    resolved_tree = _git_oci_tree_sha1(c_sha)
    if not _HEX40_STRICT_RE.match(resolved_tree):
        return False, "candidate_commit_oci_tree_unresolvable"
    if decl_tree != resolved_tree:
        return False, "candidate_declared_oci_tree_mismatch"
    return True, "ok"


def _authenticate_baseline_execution_identity(
    commit_sha: str | None,
    declared_oci_tree_sha1: str | None,
    *,
    role: str,
    expected_commit_sha: str | None = None,
    expected_frozen_candidate_commit_sha: str | None = None,
    expected_baseline_oci_tree_sha1: str | None = None,
) -> tuple[bool, str]:
    """P0-03: Independently authenticate execution HEAD vs implementation `oci/` tree identity.

    Separates:
      1. Execution HEAD (`commit_sha`, verified to be a genuine git commit object via `git cat-file -t`),
      2. Archival baseline `oci/` tree (`FROZEN_R9_OCI_TREE_SHA1` = `5a8fd576:oci`), and
      3. Optional pinned candidate-freeze `oci/` tree (`FROZEN_CANDIDATE_FREEZE_COMMIT`, once pinned).
    Accepts any clean git commit whose `<commit>:oci` tree matches the authenticated target tree
    (so M1 archival/dev runs with byte-identical `oci/` pass cleanly while tree objects, arbitrary/unanchored
    commits, or modified-`oci/` commits ALWAYS fail closed!).
    """
    if not isinstance(commit_sha, str) or not _HEX40_STRICT_RE.match(commit_sha.strip()):
        return False, f"{role}_invalid_commit_sha"
    c_sha = commit_sha.strip()
    if not _git_is_commit_object(c_sha):
        return False, f"{role}_not_a_git_commit_object"
    if not isinstance(declared_oci_tree_sha1, str) or not _HEX40_STRICT_RE.match(
        declared_oci_tree_sha1.strip()
    ):
        return False, f"{role}_missing_or_invalid_oci_tree_sha1"
    decl_tree = declared_oci_tree_sha1.strip()

    if expected_commit_sha is not None:
        exp_c = str(expected_commit_sha).strip()
        if not _HEX40_STRICT_RE.match(exp_c) or c_sha != exp_c:
            return False, f"{role}_commit_sha_mismatch"

    if role == "v35_base":
        archival_trees = FROZEN_V35_ARCHIVAL_OCI_TREES
    elif role == "round9_unified":
        archival_trees = FROZEN_R9_ARCHIVAL_OCI_TREES
    elif role == "round10_unified":
        archival_trees = FROZEN_R10_ARCHIVAL_OCI_TREES
    else:
        return False, f"{role}_unsupported_baseline_role"

    allowed_trees = archival_trees
    if expected_frozen_candidate_commit_sha is not None:
        f_sha = str(expected_frozen_candidate_commit_sha).strip()
        if not _HEX40_STRICT_RE.match(f_sha) or not _git_is_commit_object(f_sha):
            return False, f"{role}_invalid_expected_frozen_candidate_commit"
        f_tree = _git_oci_tree_sha1(f_sha)
        if not _HEX40_STRICT_RE.match(f_tree):
            return False, f"{role}_unresolvable_expected_frozen_candidate_commit"
        pinned_cand_ok = bool(
            _HEX40_STRICT_RE.match(FROZEN_CANDIDATE_FREEZE_COMMIT)
            and f_sha == FROZEN_CANDIDATE_FREEZE_COMMIT
            and _git_is_commit_object(FROZEN_CANDIDATE_FREEZE_COMMIT)
        )
        if f_tree not in archival_trees and not pinned_cand_ok:
            return False, f"{role}_unanchored_frozen_candidate_commit"
        if expected_baseline_oci_tree_sha1 is not None:
            exp_t = str(expected_baseline_oci_tree_sha1).strip()
            if exp_t != f_tree:
                return False, f"{role}_expected_baseline_oci_tree_mismatch"
        allowed_trees = frozenset({f_tree})
    elif expected_baseline_oci_tree_sha1 is not None:
        exp_t = str(expected_baseline_oci_tree_sha1).strip()
        if exp_t not in archival_trees:
            return False, f"{role}_unanchored_baseline_oci_tree_override"
        allowed_trees = frozenset({exp_t})

    resolved_tree = _git_oci_tree_sha1(c_sha)
    if not _HEX40_STRICT_RE.match(resolved_tree):
        return False, f"{role}_commit_not_authenticated_in_git"
    if decl_tree != resolved_tree:
        return False, f"{role}_declared_oci_tree_mismatch"
    if resolved_tree not in allowed_trees:
        return False, f"{role}_oci_tree_not_anchored"
    return True, "ok"


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return str(obj)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(_json_safe(payload), fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _rec_dict(rec: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
    """Safely extract nested mapping from a job record (never raises KeyError on error records)."""
    if not isinstance(rec, Mapping):
        return {}
    val = rec.get(key)
    return val if isinstance(val, Mapping) else {}


_ATTR_MISSING = object()


def _law_has_numeric_ablations_raw(lw: Any) -> Any:
    """Return the exact supplied `has_numeric_ablations` attribute without fallback reconstruction."""
    return getattr(lw, "has_numeric_ablations", _ATTR_MISSING)


def _law_numeric_unit_regime_raw(lw: Any) -> Any:
    """Return the exact supplied `numeric_unit_regime` attribute without fallback reconstruction."""
    return getattr(lw, "numeric_unit_regime", _ATTR_MISSING)


def _law_has_numeric_ablations(lw: Any) -> bool:
    flag = _law_has_numeric_ablations_raw(lw)
    return flag if type(flag) is bool else False


def _law_numeric_unit_regime(lw: Any) -> str | None:
    reg = _law_numeric_unit_regime_raw(lw)
    if type(reg) is str and reg in ("mixed_si", "single_unit"):
        return reg
    return None


def _get_r11_dev_laws() -> tuple[Any, ...]:
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        get_adversarial_healthcare_r11_dev_laws,
    )

    return tuple(get_adversarial_healthcare_r11_dev_laws())


def _get_r11_dev_manifest() -> dict[str, Any]:
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        compute_r11_dev_manifest,
    )

    return dict(compute_r11_dev_manifest())


def _ctx_bounds_for_validate(study: FactualStudy) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute exact normalized context outcome bounds (y_lo_ctx, y_hi_ctx) for full-arg validate().

    Uses normalized RMST horizon membership (`t_norm = T / H < 1.0 - 1e-12`), matching the
    estimator (`unified_v3.py` / `stratified_bounds.py`) across all horizon scales (P1-01F).
    """
    if study.outcome_type == "binary":
        y = np.asarray(study.Y_ctx, dtype=np.float64)
        return y, y
    if study.outcome_type == "rmst":
        assert (
            study.event_time_ctx is not None
            and study.event_indicator_ctx is not None
            and study.rmst_horizon is not None
        )
        h_val = float(study.rmst_horizon)
        if not (math.isfinite(h_val) and h_val > 0.0):
            raise ValueError(f"RMST horizon must be finite and > 0, got {h_val!r}")
        t_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / h_val
        y_lo = np.clip(t_norm, 0.0, 1.0) * h_val
        observed = (
            (np.asarray(study.event_indicator_ctx) == 1)
            & (t_norm < 1.0 - 1e-12)
        )
        y_hi = np.where(observed, y_lo, h_val)
        return y_lo, y_hi
    return None, None


def _slice_study_query_prefix(study: FactualStudy, k_prefix: int) -> FactualStudy:
    """P1-06: Build a deterministic paired truncated-query study preserving context & study_id identically."""
    k = int(k_prefix)
    if k < 1 or k >= int(study.n_q):
        raise ValueError(
            f"k_prefix must satisfy 1 <= k_prefix < study.n_q ({study.n_q}), got {k}"
        )
    return FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=k,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=(study.X_manual_q[:k].copy() if study.X_manual_q is not None else None),
        manual_feature_names=study.manual_feature_names,
        histories_ctx=study.histories_ctx,
        histories_q=(tuple(study.histories_q[:k]) if study.histories_q is not None else None),
        event_ctx=study.event_ctx,
        horizon=study.horizon,
        event_time_ctx=study.event_time_ctx,
        event_indicator_ctx=study.event_indicator_ctx,
        rmst_horizon=study.rmst_horizon,
    )


def _extract_unseen_capture_mask(pred: Any, n_q: int) -> list[bool] | None:
    extra = pred.extra if isinstance(getattr(pred, "extra", None), Mapping) else {}
    top_mask = extra.get("unseen_modality_capture_query_mask")
    cs = extra.get("capture_state_shift")
    nested_mask = cs.get("unseen_modality_capture_query_mask") if isinstance(cs, Mapping) else None
    if top_mask is not None and nested_mask is not None:
        if list(top_mask) != list(nested_mask):
            return None
        raw_mask = top_mask
    else:
        raw_mask = top_mask if top_mask is not None else nested_mask
    if raw_mask is None:
        return None
    if not isinstance(raw_mask, (list, tuple, np.ndarray)):
        return None
    seq = raw_mask.tolist() if isinstance(raw_mask, np.ndarray) else list(raw_mask)
    if len(seq) != int(n_q) or not all(type(x) is bool for x in seq):
        return None
    return [bool(x) for x in seq]


def _evaluate_capture_shift_batch_independence(
    pred_full: Any,
    pred_prefix: Any,
    *,
    k_prefix: int,
    full_study_input_digest: str,
    prefix_study_input_digest: str,
) -> dict[str, Any]:
    """P1-06: Compute exact shared-row paired query-batch independence evidence."""
    k = int(k_prefix)
    ab_full = bool(
        isinstance(getattr(pred_full, "extra", None), Mapping)
        and pred_full.extra.get("abstained", False)
    )
    ab_pref = bool(
        isinstance(getattr(pred_prefix, "extra", None), Mapping)
        and pred_prefix.extra.get("abstained", False)
    )
    mu0_f = np.asarray(pred_full.mu0, dtype=np.float64).reshape(-1)[:k]
    mu1_f = np.asarray(pred_full.mu1, dtype=np.float64).reshape(-1)[:k]
    cate_f = np.asarray(pred_full.cate, dtype=np.float64).reshape(-1)[:k]
    mu0_p = np.asarray(pred_prefix.mu0, dtype=np.float64).reshape(-1)
    mu1_p = np.asarray(pred_prefix.mu1, dtype=np.float64).reshape(-1)
    cate_p = np.asarray(pred_prefix.cate, dtype=np.float64).reshape(-1)
    mask_f = _extract_unseen_capture_mask(pred_full, int(np.asarray(pred_full.mu0).size))
    mask_p = _extract_unseen_capture_mask(pred_prefix, k)

    if (
        ab_full
        or ab_pref
        or mu0_p.size != k
        or mu1_p.size != k
        or cate_p.size != k
        or not (
            np.all(np.isfinite(mu0_f))
            and np.all(np.isfinite(mu1_f))
            and np.all(np.isfinite(cate_f))
            and np.all(np.isfinite(mu0_p))
            and np.all(np.isfinite(mu1_p))
            and np.all(np.isfinite(cate_p))
            and math.isfinite(float(pred_full.ate))
            and math.isfinite(float(pred_prefix.ate))
        )
    ):
        return {
            "k_prefix": k,
            "full_study_input_digest": str(full_study_input_digest),
            "prefix_study_input_digest": str(prefix_study_input_digest),
            "prefix_abstained": bool(ab_pref),
            "prefix_mu0_pred": None,
            "prefix_mu1_pred": None,
            "prefix_cate_pred": None,
            "prefix_ate_pred": None,
            "prefix_unseen_modality_capture_query_mask": mask_p,
            "max_mu0_diff": None,
            "max_mu1_diff": None,
            "max_cate_diff": None,
            "ate_diff": None,
            "max_pred_diff": None,
            "mask_exact_equal": False,
            "passed": False,
        }

    max_mu0 = float(np.max(np.abs(mu0_f - mu0_p)))
    max_mu1 = float(np.max(np.abs(mu1_f - mu1_p)))
    max_cate = float(np.max(np.abs(cate_f - cate_p)))
    ate_diff = float(abs(float(pred_full.ate) - float(pred_prefix.ate)))
    max_diff = max(max_mu0, max_mu1, max_cate, ate_diff)
    mask_eq = bool(mask_f is not None and mask_p is not None and mask_f[:k] == mask_p)
    distinct_digest = bool(
        isinstance(prefix_study_input_digest, str)
        and len(prefix_study_input_digest) == 64
        and prefix_study_input_digest != full_study_input_digest
    )
    passed = bool(distinct_digest and max_diff == 0.0 and mask_eq)
    return {
        "k_prefix": k,
        "full_study_input_digest": str(full_study_input_digest),
        "prefix_study_input_digest": str(prefix_study_input_digest),
        "prefix_abstained": False,
        "prefix_mu0_pred": _json_safe(mu0_p),
        "prefix_mu1_pred": _json_safe(mu1_p),
        "prefix_cate_pred": _json_safe(cate_p),
        "prefix_ate_pred": float(pred_prefix.ate),
        "prefix_unseen_modality_capture_query_mask": mask_p,
        "max_mu0_diff": max_mu0,
        "max_mu1_diff": max_mu1,
        "max_cate_diff": max_cate,
        "ate_diff": ate_diff,
        "max_pred_diff": max_diff,
        "mask_exact_equal": mask_eq,
        "passed": passed,
    }


def _verify_capture_shift_batch_indep_record(
    rec: Mapping[str, Any],
    *,
    expected_prefix_study_input_digest: str | None = None,
) -> tuple[bool, float | None, str]:
    """P1-06: Independently recompute exact 0.0 shared-row batch independence & authenticate prefix input."""
    if not _is_valid_released(rec):
        return False, None, "record_not_valid_released"
    cap_bi = rec.get("capture_shift_batch_indep")
    if not isinstance(cap_bi, Mapping):
        return False, None, "missing_capture_shift_batch_indep"
    if cap_bi.get("prefix_abstained") is not False:
        return False, None, "prefix_abstained_or_missing"
    if cap_bi.get("mask_exact_equal") is not True or cap_bi.get("passed") is not True:
        return False, None, "capture_shift_batch_indep_flag_not_true"
    k_raw = cap_bi.get("k_prefix")
    if isinstance(k_raw, bool) or not isinstance(k_raw, int) or k_raw < 1:
        return False, None, "invalid_k_prefix"
    k = int(k_raw)
    arrs = _rec_dict(rec, "arrays")
    mu0_f_raw = arrs.get("mu0_pred")
    mu1_f_raw = arrs.get("mu1_pred")
    cate_f_raw = arrs.get("cate_pred")
    mask_f_raw = arrs.get("unseen_modality_capture_query_mask")
    mu0_p_raw = cap_bi.get("prefix_mu0_pred")
    mu1_p_raw = cap_bi.get("prefix_mu1_pred")
    cate_p_raw = cap_bi.get("prefix_cate_pred")
    mask_p_raw = cap_bi.get("prefix_unseen_modality_capture_query_mask")
    if (
        mu0_f_raw is None
        or mu1_f_raw is None
        or cate_f_raw is None
        or mask_f_raw is None
        or mu0_p_raw is None
        or mu1_p_raw is None
        or cate_p_raw is None
        or mask_p_raw is None
    ):
        return False, None, "missing_paired_arrays"
    # P1-06: Require strict boolean lists for both full & prefix unseen-capture masks!
    if (
        not isinstance(mask_f_raw, (list, tuple))
        or not isinstance(mask_p_raw, (list, tuple))
        or not all(type(x) is bool for x in mask_f_raw)
        or not all(type(x) is bool for x in mask_p_raw)
    ):
        return False, None, "non_boolean_capture_mask"
    # P1-06: Require BOTH full and prefix study input digests to be valid 64-hex, bound, distinct,
    # AND authenticated against the independently expected prefix study digest!
    f_dig = rec.get("study_input_digest")
    cap_f_dig = cap_bi.get("full_study_input_digest")
    p_dig = cap_bi.get("prefix_study_input_digest")
    if not isinstance(f_dig, str) or not _HEX64_STRICT_RE.match(f_dig):
        return False, None, "invalid_record_study_input_digest"
    if not isinstance(cap_f_dig, str) or not _HEX64_STRICT_RE.match(cap_f_dig):
        return False, None, "invalid_full_study_input_digest"
    if cap_f_dig != f_dig:
        return False, None, "full_study_input_digest_mismatch"
    if not isinstance(p_dig, str) or not _HEX64_STRICT_RE.match(p_dig):
        return False, None, "invalid_prefix_study_input_digest"
    if p_dig == f_dig:
        return False, None, "identical_prefix_and_full_study_digest"
    if not isinstance(expected_prefix_study_input_digest, str) or not _HEX64_STRICT_RE.match(
        expected_prefix_study_input_digest
    ):
        return False, None, "unauthenticated_expected_prefix_study_digest"
    if p_dig != expected_prefix_study_input_digest:
        return False, None, "prefix_study_input_digest_mismatch"
    # P1-06: Require strict finite numeric elements (no bool/string coercion) in all paired arrays!
    for seq_name, seq_val in (
        ("mu0_pred", mu0_f_raw),
        ("mu1_pred", mu1_f_raw),
        ("cate_pred", cate_f_raw),
        ("prefix_mu0_pred", mu0_p_raw),
        ("prefix_mu1_pred", mu1_p_raw),
        ("prefix_cate_pred", cate_p_raw),
    ):
        if not isinstance(seq_val, (list, tuple, np.ndarray)):
            return False, None, f"unparseable_{seq_name}"
        seq_list = seq_val.tolist() if isinstance(seq_val, np.ndarray) else list(seq_val)
        if not seq_list or not all(_is_finite_number(x) for x in seq_list):
            return False, None, f"nonfinite_or_empty_{seq_name}"
    try:
        mu0_f = np.asarray(mu0_f_raw, dtype=np.float64).reshape(-1)
        mu1_f = np.asarray(mu1_f_raw, dtype=np.float64).reshape(-1)
        cate_f = np.asarray(cate_f_raw, dtype=np.float64).reshape(-1)
        mu0_p = np.asarray(mu0_p_raw, dtype=np.float64).reshape(-1)
        mu1_p = np.asarray(mu1_p_raw, dtype=np.float64).reshape(-1)
        cate_p = np.asarray(cate_p_raw, dtype=np.float64).reshape(-1)
    except Exception:
        return False, None, "unparseable_paired_arrays"
    n_q = int(mu0_f.size)
    if n_q < 2:
        return False, None, "insufficient_n_q"
    expected_k = max(1, n_q // 2)
    if k != expected_k:
        return False, None, f"prescribed_k_prefix_mismatch: got={k} expected={expected_k}"
    if (
        mu1_f.size != n_q
        or cate_f.size != n_q
        or len(mask_f_raw) != n_q
        or mu0_p.size != k
        or mu1_p.size != k
        or cate_p.size != k
        or len(mask_p_raw) != k
    ):
        return False, None, "shape_mismatch"
    # P1-06: Require BOTH full and prefix ATEs to be present, finite, and exact-equal!
    ate_f = _rec_dict(rec, "metrics").get("ate_pred")
    ate_p = cap_bi.get("prefix_ate_pred")
    if not (_is_finite_number(ate_f) and _is_finite_number(ate_p)):
        return False, None, "missing_or_nonfinite_paired_ate"
    max_mu0 = float(np.max(np.abs(mu0_f[:k] - mu0_p)))
    max_mu1 = float(np.max(np.abs(mu1_f[:k] - mu1_p)))
    max_cate = float(np.max(np.abs(cate_f[:k] - cate_p)))
    ate_diff = float(abs(float(ate_f) - float(ate_p)))
    max_diff = max(max_mu0, max_mu1, max_cate, ate_diff)
    # P1-06: Reconcile ALL stored drift summary fields against exact recomputed array/ATE diffs!
    for dk_bi, exp_d in (
        ("max_mu0_diff", max_mu0),
        ("max_mu1_diff", max_mu1),
        ("max_cate_diff", max_cate),
        ("ate_diff", ate_diff),
        ("max_pred_diff", max_diff),
    ):
        got_d = cap_bi.get(dk_bi)
        if not _is_finite_number(got_d) or not math.isclose(
            float(got_d), float(exp_d), rel_tol=1e-12, abs_tol=1e-12
        ):
            return False, max_diff, f"contradictory_stored_{dk_bi}"
    mask_eq = list(mask_f_raw[:k]) == list(mask_p_raw)
    if max_diff != 0.0:
        return False, max_diff, f"nonzero_shared_row_diff={max_diff:.3e}"
    if not mask_eq:
        return False, max_diff, "unseen_capture_mask_mismatch"
    return True, 0.0, "ok"


def _compute_checkpoint_config_sha256(
    *,
    suite: str,
    variant: str,
    overrides: Mapping[str, Any],
    law_id: str,
    draw_idx: int,
    control_kind: str,
    seed: int,
    commit_sha: str,
    study_input_digest: str,
    manifest_sha256: str = "",
    estimator_config_sha256: str = "",
    oci_tree_sha1: str = "",
    prefix_study_input_digest: str = "",
) -> str:
    """P1-08 + P1-06: Canonical SHA-256 binding full job identity, suite, manifest, oci tree, config & inputs."""
    payload: dict[str, Any] = {
        "suite": str(suite),
        "variant": str(variant),
        "overrides": _json_safe(dict(overrides)),
        "law_id": str(law_id),
        "draw_idx": int(draw_idx),
        "control_kind": str(control_kind),
        "job_key": f"{law_id}__d{int(draw_idx)}__{control_kind}",
        "seed": int(seed),
        "commit_sha": str(commit_sha),
        "study_input_digest": str(study_input_digest),
    }
    if manifest_sha256:
        payload["manifest_sha256"] = str(manifest_sha256)
    if estimator_config_sha256:
        payload["estimator_config_sha256"] = str(estimator_config_sha256)
    if oci_tree_sha1:
        payload["oci_tree_sha1"] = str(oci_tree_sha1)
    if prefix_study_input_digest:
        payload["prefix_study_input_digest"] = str(prefix_study_input_digest)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _apply_control_to_study(
    study: FactualStudy, *, law_id: str, control_kind: str, draw_idx: int
) -> FactualStudy:
    """Apply split-agnostic Round 11 Gate-5 paired numeric-note ablation via DGP helper."""
    if control_kind == "factual":
        return study
    if control_kind not in _CONTROL_KIND_TO_DGP_ARG:
        raise ValueError(f"Unknown control_kind={control_kind!r}")
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        apply_r11_numeric_control,
    )

    dgp_ctrl = _CONTROL_KIND_TO_DGP_ARG[control_kind]
    return apply_r11_numeric_control(
        study,
        law_id=str(law_id),
        control_kind=dgp_ctrl,  # type: ignore[arg-type]
        draw_idx=int(draw_idx),
    )


# ---------------------------------------------------------------------------
# Pinned Exact Metric Primitives (protocol_r11.md)
# ---------------------------------------------------------------------------


def fractional_decile_ece(pred: np.ndarray, true: np.ndarray, n_bins: int = 10) -> float:
    """Unique fractional-decile equal-mass oracle ECE."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(true, dtype=np.float64).reshape(-1)
    n = int(p.size)
    if n == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(y))):
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    uniq_p, idx_start, counts = np.unique(ps, return_index=True, return_counts=True)
    y_means = np.zeros(uniq_p.size, dtype=np.float64)
    for k in range(uniq_p.size):
        s = int(idx_start[k])
        c = int(counts[k])
        y_means[k] = float(np.mean(ys[s : s + c]))

    bin_mass = float(n) / float(n_bins)
    cur_idx = 0
    rem_mass = float(counts[0])
    ece_sum = 0.0
    for _ in range(n_bins):
        need = bin_mass
        acc_p = 0.0
        acc_y = 0.0
        while need > 1e-12 and cur_idx < uniq_p.size:
            take = min(need, rem_mass)
            acc_p += take * float(uniq_p[cur_idx])
            acc_y += take * float(y_means[cur_idx])
            need -= take
            rem_mass -= take
            if rem_mass <= 1e-12:
                cur_idx += 1
                if cur_idx < uniq_p.size:
                    rem_mass = float(counts[cur_idx])
        ece_sum += abs((acc_p / bin_mass) - (acc_y / bin_mass))
    return float(ece_sum / float(n_bins))


@functools.lru_cache(maxsize=4096)
def _binary_logit_calibration_cached(
    hat_bytes: bytes, star_bytes: bytes
) -> tuple[float, float, float, bool, float, float]:
    raw_hat = np.frombuffer(hat_bytes, dtype=np.float64)
    raw_star = np.frombuffer(star_bytes, dtype=np.float64)
    ptp_hat = float(np.ptp(raw_hat))
    p = np.clip(raw_hat, 1e-4, 1.0 - 1e-4)
    y = np.clip(raw_star, 1e-6, 1.0 - 1e-6)
    eta = np.log(p / (1.0 - p))
    ptp_eta = float(np.ptp(eta))
    std_eta = float(np.std(eta))
    std_y = float(np.std(raw_star))
    reg = 1e-6

    const_degen = bool((ptp_hat == 0.0 or ptp_eta == 0.0 or std_eta <= 1e-6) and std_y > 0.02)
    if const_degen:
        return (float("nan"), float("nan"), float("nan"), True, std_eta, ptp_hat)

    def _obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(theta[0]), float(theta[1])
        z = a + b * eta
        softplus = np.where(z > 0.0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))
        loss = float(np.mean(softplus - y * z)) + reg * (a * a + (b - 1.0) ** 2)
        sig = np.where(
            z >= 0.0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )
        diff = sig - y
        ga = float(np.mean(diff)) + 2.0 * reg * a
        gb = float(np.mean(diff * eta)) + 2.0 * reg * (b - 1.0)
        return loss, np.array([ga, gb], dtype=np.float64)

    def _hess_2d(theta: np.ndarray) -> np.ndarray:
        a, b = float(theta[0]), float(theta[1])
        z = a + b * eta
        sig = np.where(
            z >= 0.0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )
        w = sig * (1.0 - sig)
        h00 = float(np.mean(w)) + 2.0 * reg
        h01 = float(np.mean(w * eta))
        h11 = float(np.mean(w * eta * eta)) + 2.0 * reg
        return np.array([[h00, h01], [h01, h11]], dtype=np.float64)

    x_init = np.array([0.0, 1.0], dtype=np.float64)
    res = minimize(
        _obj_grad,
        x0=x_init,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 500},
    )
    f0, _ = _obj_grad(x_init)
    th = (
        np.asarray(res.x, dtype=np.float64).copy()
        if (np.all(np.isfinite(res.x)) and _obj_grad(res.x)[0] <= f0 + 1e-12)
        else x_init.copy()
    )
    cur_f, cur_g = _obj_grad(th)
    if (not res.success) or (not np.all(np.isfinite(cur_g))) or float(np.max(np.abs(cur_g))) > 1e-10:
        for _ in range(40):
            if (not np.all(np.isfinite(cur_g))) or float(np.max(np.abs(cur_g))) <= 1e-12:
                break
            H = _hess_2d(th)
            try:
                step = np.linalg.solve(H, -cur_g)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            dg = float(np.dot(cur_g, step))
            if dg >= 0.0:
                break
            alpha = 1.0
            accepted = False
            for _ in range(30):
                cand = th + alpha * step
                cf, cg = _obj_grad(cand)
                if math.isfinite(cf) and cf <= cur_f + 1e-4 * alpha * dg:
                    th, cur_f, cur_g = cand, cf, cg
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
    kkt_ok = bool(
        np.all(np.isfinite(th))
        and np.all(np.isfinite(cur_g))
        and float(np.max(np.abs(cur_g))) <= 1e-7
    )

    def _citl_obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a = float(theta[0])
        z = a + eta
        softplus = np.where(z > 0.0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))
        loss = float(np.mean(softplus - y * z)) + reg * (a * a)
        sig = np.where(
            z >= 0.0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )
        ga = float(np.mean(sig - y)) + 2.0 * reg * a
        return loss, np.array([ga], dtype=np.float64)

    def _citl_hess(a_val: float) -> float:
        z = a_val + eta
        sig = np.where(
            z >= 0.0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )
        return float(np.mean(sig * (1.0 - sig))) + 2.0 * reg

    res_citl = minimize(
        _citl_obj_grad,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 500},
    )
    a_init = np.array([0.0], dtype=np.float64)
    fc0, _ = _citl_obj_grad(a_init)
    th_c = (
        np.asarray(res_citl.x, dtype=np.float64).copy()
        if (np.all(np.isfinite(res_citl.x)) and _citl_obj_grad(res_citl.x)[0] <= fc0 + 1e-12)
        else a_init.copy()
    )
    cf_c, cg_c = _citl_obj_grad(th_c)
    if (not res_citl.success) or (not np.all(np.isfinite(cg_c))) or float(abs(cg_c[0])) > 1e-10:
        for _ in range(40):
            if (not np.all(np.isfinite(cg_c))) or float(abs(cg_c[0])) <= 1e-12:
                break
            hc = _citl_hess(float(th_c[0]))
            if not math.isfinite(hc) or hc <= 0.0:
                break
            step_c = -float(cg_c[0]) / hc
            dg_c = float(cg_c[0]) * step_c
            if dg_c >= 0.0:
                break
            alpha = 1.0
            accepted = False
            for _ in range(30):
                cand_c = np.array([float(th_c[0]) + alpha * step_c], dtype=np.float64)
                nfc, ngc = _citl_obj_grad(cand_c)
                if math.isfinite(nfc) and nfc <= cf_c + 1e-4 * alpha * dg_c:
                    th_c, cf_c, cg_c = cand_c, nfc, ngc
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
    citl_ok = bool(
        np.all(np.isfinite(th_c))
        and np.all(np.isfinite(cg_c))
        and float(abs(cg_c[0])) <= 1e-7
    )

    degenerate = bool((not kkt_ok) or (not citl_ok) or const_degen)
    slope = float(th[1]) if (kkt_ok and not const_degen) else float("nan")
    intercept = float(th[0]) if (kkt_ok and not const_degen) else float("nan")
    citl = float(th_c[0]) if citl_ok else float("nan")
    return (slope, intercept, citl, degenerate, std_eta, ptp_hat)


def binary_logit_calibration(
    mu_hat: np.ndarray, mu_star: np.ndarray
) -> dict[str, Any]:
    """Ridge-stabilized quasi-binomial calibration slope & CITL with exact zero-range guard."""
    raw_hat = np.ascontiguousarray(np.asarray(mu_hat, dtype=np.float64).reshape(-1))
    raw_star = np.ascontiguousarray(np.asarray(mu_star, dtype=np.float64).reshape(-1))
    if (
        raw_hat.size == 0
        or raw_hat.size != raw_star.size
        or not (np.all(np.isfinite(raw_hat)) and np.all(np.isfinite(raw_star)))
    ):
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "citl": float("nan"),
            "degenerate": True,
            "std_eta": float("nan"),
            "ptp_hat": float("nan"),
        }
    slope, intercept, citl, degenerate, std_eta, ptp_hat = _binary_logit_calibration_cached(
        raw_hat.tobytes(), raw_star.tobytes()
    )
    return {
        "slope": slope,
        "intercept": intercept,
        "citl": citl,
        "degenerate": degenerate,
        "std_eta": std_eta,
        "ptp_hat": ptp_hat,
    }


def ols_calibration(
    mu_hat: np.ndarray,
    mu_star: np.ndarray,
    *,
    outcome_scale: float,
    ctx_mu_ptp: float | None = None,
    horizon: float | None = None,
) -> dict[str, Any]:
    """OLS slope & intercept of mu_star on [1, mu_hat] with R9-12 exact zero-range guard.

    Guards BOTH `np.ptp(mu_hat) == 0.0` (eliminating IEEE-754 float64 mean-subtraction
    ULP noise that can otherwise fit a spurious finite slope on constant vectors),
    optional `ctx_mu_ptp == 0.0` (e.g. collapsed constant KM-fallback RMST arms),
    AND protocol R9-12 RMST horizon-relative range `ptp <= 1e-10 * horizon` (AUD10-M1-P1-03).
    """
    x = np.asarray(mu_hat, dtype=np.float64).reshape(-1)
    y = np.asarray(mu_star, dtype=np.float64).reshape(-1)
    if (
        x.size == 0
        or x.size != y.size
        or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)))
    ):
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "degenerate": True,
            "ptp_x": float("nan"),
            "std_x": float("nan"),
        }
    ptp_x = float(np.ptp(x))
    std_x = float(np.std(x))
    std_y = float(np.std(y))
    scale = max(float(outcome_scale), 1e-12)
    rmst_ptp_floor = (
        1e-10 * float(horizon)
        if (horizon is not None and math.isfinite(float(horizon)) and float(horizon) > 0.0)
        else 0.0
    )
    horizon_zero_range = bool(rmst_ptp_floor > 0.0 and ptp_x <= rmst_ptp_floor)
    ctx_zero_range = bool(
        ctx_mu_ptp is not None
        and (
            not math.isfinite(float(ctx_mu_ptp))
            or float(ctx_mu_ptp) <= rmst_ptp_floor
        )
    )
    near_const_x = bool(
        ptp_x == 0.0
        or std_x <= 1e-8 * scale
        or ctx_zero_range
        or horizon_zero_range
    )
    degenerate = bool(near_const_x and std_y > 0.02 * scale)
    if degenerate:
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "degenerate": True,
            "ptp_x": ptp_x,
            "std_x": std_x,
        }
    if (
        ptp_x == 0.0
        or std_x <= 1e-15
        or ptp_x <= 1e-12 * scale
        or ctx_zero_range
        or horizon_zero_range
    ):
        return {
            "slope": 1.0,
            "intercept": float(np.mean(y) - np.mean(x)),
            "degenerate": False,
            "ptp_x": ptp_x,
            "std_x": std_x,
        }
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.dot(xc, xc))
    if denom <= 0.0 or not math.isfinite(denom):
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "degenerate": True,
            "ptp_x": ptp_x,
            "std_x": std_x,
        }
    slope = float(np.dot(xc, yc) / denom)
    if not math.isfinite(slope):
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "degenerate": True,
            "ptp_x": ptp_x,
            "std_x": std_x,
        }
    intercept = float(np.mean(y) - slope * np.mean(x))
    return {
        "slope": slope,
        "intercept": intercept,
        "degenerate": False,
        "ptp_x": ptp_x,
        "std_x": std_x,
    }


def interval_jaccard(
    est: Sequence[float], oracle: Sequence[float]
) -> float:
    lo_e, hi_e = float(est[0]), float(est[1])
    lo_o, hi_o = float(oracle[0]), float(oracle[1])
    inter = max(0.0, min(hi_e, hi_o) - max(lo_e, lo_o))
    union = max(hi_e, hi_o) - min(lo_e, lo_o)
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def evaluate_structural_wall_draw(
    *,
    abstained: bool,
    strat_bound: Any,
    strat_ci: Any,
    sharp_oracle: Sequence[float],
    manski_oracle: Sequence[float],
    ate_pop: float,
    h_bound: float,
) -> dict[str, Any]:
    """Per-draw zero-width-proof structural-wall adjudication (P0-C09)."""
    l_star, u_star = float(sharp_oracle[0]), float(sharp_oracle[1])
    w_star = u_star - l_star
    w_manski = float(manski_oracle[1]) - float(manski_oracle[0])
    if (
        abstained
        and isinstance(strat_bound, (list, tuple))
        and len(strat_bound) == 2
        and isinstance(strat_ci, (list, tuple))
        and len(strat_ci) == 2
        and all(
            isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, (bool, np.bool_))
            and math.isfinite(float(v))
            for v in (*strat_bound, *strat_ci)
        )
    ):
        l_hat, u_hat = float(strat_bound[0]), float(strat_bound[1])
        ci_lo, ci_hi = float(strat_ci[0]), float(strat_ci[1])
        w_hat = u_hat - l_hat
        ordered_nested = bool(
            (-h_bound - 1e-9 * h_bound <= ci_lo <= l_hat + 1e-12 * h_bound)
            and (w_hat > 1e-12 * h_bound)
            and (u_hat <= ci_hi + 1e-12 * h_bound <= h_bound + 1e-9 * h_bound)
        )
        non_degen = bool(w_hat >= 0.50 * w_star)
        width_ok = bool(w_hat <= 0.65 * w_manski and w_hat <= 2.00 * w_star)
        err_l = abs(l_hat - l_star) / max(w_star, 1e-12)
        err_u = abs(u_hat - u_star) / max(w_star, 1e-12)
        jacc = interval_jaccard((l_hat, u_hat), (l_star, u_star))
        endpoints_ok = bool(err_l <= 0.45 and err_u <= 0.45 and jacc >= 0.55)
        hard_pass = bool(ordered_nested and non_degen and width_ok and endpoints_ok)
        return {
            "present": True,
            "l_hat": l_hat,
            "u_hat": u_hat,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "w_hat": w_hat,
            "w_star": w_star,
            "w_manski": w_manski,
            "w_ratio_star": float(w_hat / max(w_star, 1e-12)),
            "w_ratio_manski": float(w_hat / max(w_manski, 1e-12)),
            "err_l_norm": float(err_l),
            "err_u_norm": float(err_u),
            "jaccard": float(jacc),
            "ci_covers_ate_pop": bool(ci_lo <= ate_pop <= ci_hi),
            "ordered_nested": ordered_nested,
            "non_degen": non_degen,
            "width_ok": width_ok,
            "endpoints_ok": endpoints_ok,
            "hard_pass": hard_pass,
        }
    return {
        "present": False,
        "w_star": w_star,
        "w_manski": w_manski,
        "hard_pass": False,
        "ci_covers_ate_pop": False,
    }


# ---------------------------------------------------------------------------
# Worker Execution (1 study per task, single-threaded, atomic JSON checkpoint)
# ---------------------------------------------------------------------------


def _compute_estimator_config_sha256(est: Any, variant: str) -> str:
    """P0-03: Canonical SHA-256 of an estimator's algorithmic configuration (independent of runtime knobs)."""
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    sig = inspect.signature(UnifiedCausalPipelineV35.__init__)
    params: dict[str, Any] = {}
    for name in sorted(sig.parameters):
        if name == "self" or name in _BASELINE_RUNTIME_ONLY_OVERRIDE_KEYS:
            continue
        val = getattr(est, name, sig.parameters[name].default)
        if _FUTURE_ROUND_FLAG_RE.match(name) and val is False:
            continue
        params[name] = _json_safe(val)
    payload = {"variant": str(variant), "params": params}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_estimator(variant: str, overrides: Mapping[str, Any]) -> Any:
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    base_kw: dict[str, Any] = {"n_fold_jobs": 1, "neural_device": "cpu"}
    base_kw.update(dict(overrides))
    if variant == "v35_base":
        v35_ctor = getattr(UnifiedCausalPipelineV35, "v35_base", UnifiedCausalPipelineV35)
        return v35_ctor(**base_kw)
    if variant == "round9_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round9_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round9_unified() is not present in this checkout"
            )
        return UnifiedCausalPipelineV35.round9_unified(**base_kw)
    if variant == "round10_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round10_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round10_unified() is not present in this checkout"
            )
        return UnifiedCausalPipelineV35.round10_unified(**base_kw)
    if variant == "round11_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round11_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round11_unified() is not present in this checkout"
            )
        return UnifiedCausalPipelineV35.round11_unified(**base_kw)
    raise ValueError(
        f"Unknown variant={variant!r}; expected one of {SUPPORTED_VARIANTS}"
    )


def _compact_identification_bounds(ib: Any) -> dict[str, Any] | None:
    if not isinstance(ib, Mapping):
        return None
    keep_keys = (
        "regime",
        "n_folds_effective",
        "fold_split_seed_effective",
        "manski_ate_bound",
        "manski_ate_ci_bound",
        "stratified_ate_bound",
        "stratified_ate_ci_bound",
        "identified_set_ci_bound",
        "ate_bound_low",
        "ate_bound_high",
        "bound_width_manski",
        "bound_width_stratified",
        "bound_width_ci",
        "width_reduction_vs_manski",
        "pre_fallback_ate_bound",
        "pre_fallback_arm0_bound",
        "pre_fallback_arm1_bound",
        "tier1_ub_ate_bound",
        "supported_mass_arm0",
        "supported_mass_arm1",
        "crossover_fallback",
        "degenerate_fallback",
        "stratified_assumptions",
        "overlap_ate_estimate",
        "overlap_ate_se",
        "overlap_population_mass",
    )
    out: dict[str, Any] = {}
    for k in keep_keys:
        if k in ib:
            out[k] = _json_safe(ib[k])
    return out


def _compact_capture_state_shift(cs: Any) -> dict[str, Any] | None:
    if not isinstance(cs, Mapping):
        return None
    out: dict[str, Any] = {}
    for k in (
        "per_stream",
        "any_unseen_query_capture_state",
        "cohort_shift_warning",
        "unseen_modality_capture_query_mask",
        "unseen_joint_pattern_query_mask",
    ):
        if k in cs:
            out[k] = _json_safe(cs[k])
    return out


def _evaluate_single_prediction(
    *,
    law: Any,
    draw_idx: int,
    control_kind: str,
    study: FactualStudy,
    truth: Any,
    pred: Any,
    variant: str,
    runtime_sec: float,
    commit_sha: str,
    study_digest: str,
) -> dict[str, Any]:
    extra = pred.extra if isinstance(pred.extra, Mapping) else {}
    horizon = float(truth.horizon) if truth.horizon is not None else None
    scale = max(float(truth.outcome_scale), 1e-12)
    h_bound = 1.0 if law.outcome_type == "binary" else (horizon if horizon is not None else None)

    if study.outcome_type == "binary":
        ctx_outcome_scale = 1.0
    elif study.outcome_type == "rmst" and horizon is not None:
        ctx_outcome_scale = float(horizon)
    else:
        ctx_outcome_scale = max(float(np.std(study.Y_ctx, ddof=0)), 1e-12)

    has_strict_schema = ("cate_abstained" in extra) and ("feasibility" in extra)

    validate_ok = True
    validate_error: str | None = None
    full_arg_validated = False
    try:
        val_params = inspect.signature(pred.validate).parameters
        if "y_lo_ctx" in val_params:
            y_lo_ctx, y_hi_ctx = _ctx_bounds_for_validate(study)
            val_kw: dict[str, Any] = {
                "horizon": horizon,
                "n_ctx": study.n_ctx,
                "ctx_outcome_scale": ctx_outcome_scale,
                "a_ctx": study.A_ctx,
                "y_lo_ctx": y_lo_ctx,
                "y_hi_ctx": y_hi_ctx,
            }
            if "seed" in val_params:
                val_kw["seed"] = 0
            if "n_folds" in val_params:
                val_kw["n_folds"] = 5
            pred.validate(study.n_q, study.outcome_type, **val_kw)
            full_arg_validated = True
        else:
            pred.validate(study.n_q, study.outcome_type, horizon=horizon)
    except Exception as exc:
        validate_ok = False
        validate_error = f"{type(exc).__name__}: {exc}"

    strict_digest_ok: bool | None = None
    digest_sha256: str | None = None
    strict_digest_error: str | None = None
    try:
        dig_params = inspect.signature(pred.digest).parameters
        if has_strict_schema and "strict" in dig_params:
            if "version" in dig_params:
                digest_sha256 = str(pred.digest(study.study_id, variant, version="v3", strict=True))
            else:
                digest_sha256 = str(pred.digest(study.study_id, variant, strict=True))
            strict_digest_ok = len(digest_sha256) == 64
            if not strict_digest_ok:
                validate_ok = False
                strict_digest_error = f"Unexpected digest length {len(digest_sha256)}"
            json.dumps(extra, allow_nan=False)
        else:
            digest_sha256 = str(pred.digest(study.study_id, variant))
    except Exception as exc:
        strict_digest_ok = False
        strict_digest_error = f"{type(exc).__name__}: {exc}"
        if has_strict_schema:
            validate_ok = False
            if validate_error is None:
                validate_error = f"digest/json error: {strict_digest_error}"

    abstained = bool(extra.get("abstained", False))
    point_withheld = bool(extra.get("point_estimate_withheld", False))
    abstention_reason = extra.get("abstention_reason")

    feas = extra.get("feasibility") if isinstance(extra.get("feasibility"), Mapping) else None
    ib = extra.get("identification_bounds") if isinstance(extra.get("identification_bounds"), Mapping) else None
    cs = extra.get("capture_state_shift") if isinstance(extra.get("capture_state_shift"), Mapping) else None

    selected_alpha_raw = extra.get("selected_alpha")
    selected_alpha: float | None = (
        float(selected_alpha_raw)
        if isinstance(selected_alpha_raw, (int, float, np.integer, np.floating))
        and not isinstance(selected_alpha_raw, (bool, np.bool_))
        and math.isfinite(float(selected_alpha_raw))
        else None
    )

    ctx_mu0 = extra.get("ctx_mu0_proj")
    ctx_mu1 = extra.get("ctx_mu1_proj")
    ctx_cate = extra.get("ctx_cate_proj")
    ctx_ate_coherence_err = extra.get("ctx_ate_coherence_err")
    ctx_mu0_ptp: float | None = None
    ctx_mu1_ptp: float | None = None
    ctx_cate_ptp: float | None = None
    ctx_arm_sub_max_err: float | None = None
    ctx_arm_mag: float | None = None
    ctx_coherence_recomputed: float | None = None
    if ctx_mu0 is not None and ctx_mu1 is not None and ctx_cate is not None:
        c0 = np.asarray(ctx_mu0, dtype=np.float64).reshape(-1)
        c1 = np.asarray(ctx_mu1, dtype=np.float64).reshape(-1)
        cc = np.asarray(ctx_cate, dtype=np.float64).reshape(-1)
        if (
            c0.size == study.n_ctx
            and c1.size == study.n_ctx
            and cc.size == study.n_ctx
            and np.all(np.isfinite(c0))
            and np.all(np.isfinite(c1))
            and np.all(np.isfinite(cc))
        ):
            ctx_mu0_ptp = float(np.ptp(c0))
            ctx_mu1_ptp = float(np.ptp(c1))
            ctx_cate_ptp = float(np.ptp(cc))
            ctx_arm_mag = float(
                max(
                    float(np.max(np.abs(c0))),
                    float(np.max(np.abs(c1))),
                    ctx_outcome_scale,
                    1e-12,
                )
            )
            ctx_arm_sub_max_err = float(np.max(np.abs((c1 - c0) - cc)))
            if math.isfinite(float(pred.ate)):
                ctx_coherence_recomputed = float(abs(float(np.mean(c1 - c0)) - float(pred.ate)))

    cate_abstained_val = extra.get("cate_abstained")
    cate_abstention_reason = extra.get("cate_abstention_reason")

    state = "INVALID"
    state_issues: list[str] = []
    q_ptp: float | None = None
    q_mu0_ptp: float | None = None
    q_mu1_ptp: float | None = None
    q_arm_sub_max_err: float | None = None
    q_arm_mag: float | None = None

    if abstained or point_withheld:
        if abstained and point_withheld:
            all_nan = (
                math.isnan(pred.ate)
                and math.isnan(pred.ate_se)
                and math.isnan(pred.ate_ci_low)
                and math.isnan(pred.ate_ci_high)
                and bool(np.all(np.isnan(pred.mu0)))
                and bool(np.all(np.isnan(pred.mu1)))
                and bool(np.all(np.isnan(pred.cate)))
            )
            if not all_nan:
                state_issues.append("S1_point_estimates_not_all_nan")
            if has_strict_schema:
                if cate_abstained_val is not True:
                    state_issues.append("S1_cate_abstained_not_true")
                if selected_alpha is None or selected_alpha != 0.0:
                    state_issues.append("S1_selected_alpha_not_zero")
                if ctx_mu0 is not None or ctx_mu1 is not None or ctx_cate is not None:
                    state_issues.append("S1_ctx_proj_not_none")
            state = "S1" if not state_issues else "INVALID"
        else:
            state_issues.append("abstained_point_withheld_mismatch")
            state = "INVALID"
    else:
        all_fin = (
            math.isfinite(pred.ate)
            and math.isfinite(pred.ate_se)
            and math.isfinite(pred.ate_ci_low)
            and math.isfinite(pred.ate_ci_high)
            and bool(np.all(np.isfinite(pred.mu0)))
            and bool(np.all(np.isfinite(pred.mu1)))
            and bool(np.all(np.isfinite(pred.cate)))
        )
        if not all_fin:
            state_issues.append("released_nonfinite_predictions")
        else:
            q_ptp = float(np.ptp(pred.cate))
            q_mu0_ptp = float(np.ptp(pred.mu0))
            q_mu1_ptp = float(np.ptp(pred.mu1))
            q_arm_mag = float(
                max(
                    float(np.max(np.abs(pred.mu0))),
                    float(np.max(np.abs(pred.mu1))),
                    ctx_outcome_scale,
                    1e-12,
                )
            )
            q_arm_sub_max_err = float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate)))

            if has_strict_schema:
                ctx_mag_tol = max(float(ctx_arm_mag or 1.0), float(ctx_outcome_scale), 1.0)
                if ctx_ate_coherence_err is None or not _is_finite_number(ctx_ate_coherence_err) or float(ctx_ate_coherence_err) < 0.0:
                    state_issues.append("missing_or_invalid_ctx_ate_coherence_err")
                elif ctx_coherence_recomputed is None or abs(float(ctx_ate_coherence_err) - float(ctx_coherence_recomputed)) > 1e-12 * ctx_mag_tol:
                    state_issues.append("ctx_ate_coherence_err_recompute_mismatch")
                if cate_abstained_val is True:
                    if selected_alpha != 0.0:
                        state_issues.append("S2_selected_alpha_not_zero")
                    if not isinstance(cate_abstention_reason, str) or not cate_abstention_reason.strip():
                        state_issues.append("S2_missing_cate_abstention_reason")
                    if ctx_cate_ptp is None or ctx_cate_ptp != 0.0:
                        state_issues.append("S2_ctx_cate_not_exact_flat")
                    if q_ptp != 0.0:
                        state_issues.append("S2_query_cate_not_exact_flat")
                    if float(np.max(np.abs(pred.cate - float(pred.ate)))) > 1e-12 * max(abs(float(pred.ate)), scale, 1.0):
                        state_issues.append("S2_query_cate_not_equal_ate")
                    if ctx_arm_sub_max_err is None or ctx_arm_sub_max_err > 1e-12 * (ctx_arm_mag or 1.0):
                        state_issues.append("S2_ctx_arm_sub_incoherent")
                    if q_arm_sub_max_err > 1e-12 * q_arm_mag:
                        state_issues.append("S2_q_arm_sub_incoherent")
                    state = "S2" if not state_issues else "INVALID"
                elif cate_abstained_val is False:
                    if selected_alpha is None or not (0.0 < selected_alpha <= 1.0):
                        state_issues.append("S3_selected_alpha_out_of_range")
                    if cate_abstention_reason is not None:
                        state_issues.append("S3_cate_abstention_reason_not_none")
                    if ctx_cate_ptp is None or not (ctx_cate_ptp > 1e-7 * ctx_outcome_scale):
                        state_issues.append("S3_ctx_cate_ptp_below_threshold")
                    if ctx_arm_sub_max_err is None or ctx_arm_sub_max_err > 1e-12 * (ctx_arm_mag or 1.0):
                        state_issues.append("S3_ctx_arm_sub_incoherent")
                    if q_arm_sub_max_err > 1e-12 * q_arm_mag:
                        state_issues.append("S3_q_arm_sub_incoherent")
                    state = "S3" if not state_issues else "INVALID"
                else:
                    state_issues.append("invalid_cate_abstained_type")
                    state = "INVALID"
            else:
                # AUD10-M1D-P2-01: Legacy v35_base (`has_strict_schema=False`) opens whenever
                # selected_alpha > 0.0 (collapsed query ptp is flagged via degenerate_query_cate,
                # never misrouted into S2 where selected_alpha == 0.0 is strictly required!).
                is_opened_legacy = bool(selected_alpha is not None and selected_alpha > 0.0)
                state = "S3" if is_opened_legacy else "S2"

    released = state in ("S2", "S3")
    metrics: dict[str, Any] = {}
    if released:
        ate_err = float(pred.ate - truth.ate_pop)
        ate_abs_err = abs(ate_err)
        ate_abs_err_scaled = float(ate_abs_err / scale)
        ci_covers = bool(pred.ate_ci_low <= truth.ate_pop <= pred.ate_ci_high)

        pehe = float(np.sqrt(np.mean((pred.cate - truth.cate_q) ** 2)))
        pehe_scaled = float(pehe / scale)
        flat_pehe = float(np.sqrt(np.mean((float(pred.ate) - truth.cate_q) ** 2)))
        beats_flat = bool(pehe < flat_pehe)
        cate_bias_scaled = float(abs(float(np.mean(pred.cate)) - float(np.mean(truth.cate_q))) / scale)

        degenerate_query_cate = bool(state == "S3" and (q_ptp is None or q_ptp <= 1e-8 * scale))
        cate_ols = ols_calibration(pred.cate, truth.cate_q, outcome_scale=scale)

        rmse0 = float(np.sqrt(np.mean((pred.mu0 - truth.mu0_q) ** 2)))
        rmse1 = float(np.sqrt(np.mean((pred.mu1 - truth.mu1_q) ** 2)))
        arm_rmse_raw = 0.5 * (rmse0 + rmse1)
        arm_rmse_scaled_sigma = float(arm_rmse_raw / scale)
        arm_bias0 = abs(float(np.mean(pred.mu0)) - float(np.mean(truth.mu0_q)))
        arm_bias1 = abs(float(np.mean(pred.mu1)) - float(np.mean(truth.mu1_q)))
        arm_bias_raw = 0.5 * (arm_bias0 + arm_bias1)
        arm_bias_scaled_sigma = float(arm_bias_raw / scale)

        dom_ok = True
        if law.outcome_type == "binary":
            dom_ok = bool(
                float(np.min(pred.mu0)) >= -1e-9
                and float(np.max(pred.mu0)) <= 1.0 + 1e-9
                and float(np.min(pred.mu1)) >= -1e-9
                and float(np.max(pred.mu1)) <= 1.0 + 1e-9
            )
        elif law.outcome_type == "rmst" and horizon is not None:
            dom_ok = bool(
                float(np.min(pred.mu0)) >= -1e-9 * horizon
                and float(np.max(pred.mu0)) <= horizon * (1.0 + 1e-9)
                and float(np.min(pred.mu1)) >= -1e-9 * horizon
                and float(np.max(pred.mu1)) <= horizon * (1.0 + 1e-9)
            )
        arm_coherence_ok = bool((q_arm_sub_max_err or 0.0) <= 1e-8 * scale)
        ctx_coherence_ok = True
        if ctx_coherence_recomputed is not None:
            ctx_coherence_ok = bool(ctx_coherence_recomputed <= 1e-6 * scale)
        elif has_strict_schema:
            ctx_coherence_ok = False
        flat_alpha0_ok = bool((selected_alpha != 0.0) or (q_ptp == 0.0))

        q_ate_diff = abs(float(np.mean(pred.cate)) - float(pred.ate))
        q_ate_thresh = 3.0 * float(np.std(pred.cate)) * math.sqrt(
            1.0 / float(study.n_q) + 1.0 / float(study.n_ctx)
        ) + 0.02 * scale
        query_ate_coherent = bool(q_ate_diff <= q_ate_thresh)

        metrics.update(
            {
                "ate_pred": float(pred.ate),
                "ate_se": float(pred.ate_se),
                "ate_ci_low": float(pred.ate_ci_low),
                "ate_ci_high": float(pred.ate_ci_high),
                "ate_err": ate_err,
                "ate_abs_err": ate_abs_err,
                "ate_abs_err_scaled": ate_abs_err_scaled,
                "ci_covers": ci_covers,
                "pehe": pehe,
                "pehe_scaled": pehe_scaled,
                "flat_pehe": flat_pehe,
                "beats_flat": beats_flat,
                "cate_bias_scaled": cate_bias_scaled,
                "cate_slope": cate_ols["slope"],
                "degenerate_query_cate": degenerate_query_cate,
                "arm_rmse_raw": arm_rmse_raw,
                "arm_rmse_scaled_sigma": arm_rmse_scaled_sigma,
                "arm_bias_raw": arm_bias_raw,
                "arm_bias_scaled_sigma": arm_bias_scaled_sigma,
                "domain_ok": dom_ok,
                "arm_coherence_ok": arm_coherence_ok,
                "ctx_coherence_ok": ctx_coherence_ok,
                "flat_alpha0_ok": flat_alpha0_ok,
                "hard_coherence_ok": bool(
                    dom_ok and arm_coherence_ok and ctx_coherence_ok and flat_alpha0_ok
                ),
                "query_ate_diff": q_ate_diff,
                "query_ate_coherent": query_ate_coherent,
            }
        )

        if law.outcome_type == "binary":
            brier0 = float(np.mean((pred.mu0 - truth.mu0_q) ** 2))
            brier1 = float(np.mean((pred.mu1 - truth.mu1_q) ** 2))
            ece0 = fractional_decile_ece(pred.mu0, truth.mu0_q)
            ece1 = fractional_decile_ece(pred.mu1, truth.mu1_q)
            cal0 = binary_logit_calibration(pred.mu0, truth.mu0_q)
            cal1 = binary_logit_calibration(pred.mu1, truth.mu1_q)
            bin_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            metrics.update(
                {
                    "binary_excess_brier": 0.5 * (brier0 + brier1),
                    "binary_ece": 0.5 * (ece0 + ece1),
                    "binary_slope0": cal0["slope"],
                    "binary_slope1": cal1["slope"],
                    "binary_slope_mean": (
                        float("nan")
                        if bin_degen
                        else 0.5 * (cal0["slope"] + cal1["slope"])
                    ),
                    "binary_citl0": cal0["citl"],
                    "binary_citl1": cal1["citl"],
                    "binary_degenerate_arm": bin_degen,
                    "binary_marginal_bias": arm_bias_raw,
                }
            )
        elif law.outcome_type == "continuous":
            cal0 = ols_calibration(
                pred.mu0, truth.mu0_q, outcome_scale=scale, ctx_mu_ptp=ctx_mu0_ptp
            )
            cal1 = ols_calibration(
                pred.mu1, truth.mu1_q, outcome_scale=scale, ctx_mu_ptp=ctx_mu1_ptp
            )
            cont_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            metrics.update(
                {
                    "cont_slope0": cal0["slope"],
                    "cont_slope1": cal1["slope"],
                    "cont_slope_mean": (
                        float("nan")
                        if cont_degen
                        else 0.5 * (cal0["slope"] + cal1["slope"])
                    ),
                    "cont_degenerate_arm": cont_degen,
                }
            )
        elif law.outcome_type == "rmst" and horizon is not None:
            # R9-12 + AUD10-M1-P1-03: Guard query-side & ctx_mu_ptp <= 1e-10 * H on RMST arms!
            cal0 = ols_calibration(
                pred.mu0, truth.mu0_q, outcome_scale=scale, ctx_mu_ptp=ctx_mu0_ptp, horizon=horizon
            )
            cal1 = ols_calibration(
                pred.mu1, truth.mu1_q, outcome_scale=scale, ctx_mu_ptp=ctx_mu1_ptp, horizon=horizon
            )
            rmst_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            ece0 = fractional_decile_ece(pred.mu0 / horizon, truth.mu0_q / horizon)
            ece1 = fractional_decile_ece(pred.mu1 / horizon, truth.mu1_q / horizon)
            metrics.update(
                {
                    "rmst_rmse_horizon": float(arm_rmse_raw / horizon),
                    "rmst_bias_horizon": float(arm_bias_raw / horizon),
                    "rmst_ece_horizon": 0.5 * (ece0 + ece1),
                    "rmst_slope0": cal0["slope"],
                    "rmst_slope1": cal1["slope"],
                    "rmst_slope_mean": (
                        float("nan")
                        if rmst_degen
                        else 0.5 * (cal0["slope"] + cal1["slope"])
                    ),
                    "rmst_degenerate_arm": rmst_degen,
                    "rmst_ctx_mu0_ptp": ctx_mu0_ptp,
                    "rmst_ctx_mu1_ptp": ctx_mu1_ptp,
                    "rmst_q_mu0_ptp": q_mu0_ptp,
                    "rmst_q_mu1_ptp": q_mu1_ptp,
                }
            )

    q_struct_sup = extra.get("query_structural_supported")
    if q_struct_sup is None and ("query_positivity_supported" in extra or "followup_unsupported_query_mask" in extra):
        pos_sup = extra.get("query_positivity_supported")
        fu_unsup = extra.get("followup_unsupported_query_mask")
        if pos_sup is not None or fu_unsup is not None:
            m_sup = np.ones(study.n_q, dtype=bool)
            if pos_sup is not None:
                m_sup &= np.asarray(pos_sup, dtype=bool).reshape(-1)
            if fu_unsup is not None:
                m_sup &= ~np.asarray(fu_unsup, dtype=bool).reshape(-1)
            q_struct_sup_legacy: list[bool] | None = [bool(x) for x in m_sup.tolist()]
        else:
            q_struct_sup_legacy = None
    else:
        q_struct_sup_legacy = None

    unseen_cap_pred = (
        cs.get("unseen_modality_capture_query_mask") if isinstance(cs, Mapping) else None
    )

    fabricated_cont_bound = False
    if law.outcome_type == "continuous" and isinstance(ib, Mapping):
        for bk in (
            "manski_ate_bound",
            "manski_ate_ci_bound",
            "stratified_ate_bound",
            "stratified_ate_ci_bound",
            "identified_set_ci_bound",
            "ate_bound_low",
            "ate_bound_high",
        ):
            if ib.get(bk) is not None:
                fabricated_cont_bound = True

    regime_a_strat_violation = bool(
        abstained
        and isinstance(ib, Mapping)
        and (ib.get("regime") == "A" or (bool(law.structurally_identified) and not bool(law.ate_feasible)))
        and ib.get("stratified_ate_bound") is not None
    )

    truth_meta = truth.metadata if isinstance(getattr(truth, "metadata", None), Mapping) else {}
    sharp_oracle = truth_meta.get("sharp_stratified_ate_bound")
    manski_oracle = truth_meta.get("unstratified_manski_ate_bound")
    wall_eval: dict[str, Any] | None = None
    if sharp_oracle is not None and manski_oracle is not None and h_bound is not None:
        wall_eval = evaluate_structural_wall_draw(
            abstained=abstained,
            strat_bound=ib.get("stratified_ate_bound") if isinstance(ib, Mapping) else None,
            strat_ci=ib.get("stratified_ate_ci_bound") if isinstance(ib, Mapping) else None,
            sharp_oracle=sharp_oracle,
            manski_oracle=manski_oracle,
            ate_pop=float(truth.ate_pop),
            h_bound=float(h_bound),
        )

    manski_ci_eval: dict[str, Any] | None = None
    if abstained and h_bound is not None:
        m_b = ib.get("manski_ate_bound") if isinstance(ib, Mapping) else extra.get("manski_ate_bound")
        m_ci = ib.get("manski_ate_ci_bound") if isinstance(ib, Mapping) else None
        if (
            isinstance(m_ci, (list, tuple))
            and len(m_ci) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in m_ci)
        ):
            manski_ci_eval = {
                "present": True,
                "ci": [float(m_ci[0]), float(m_ci[1])],
                "bound": _json_safe(m_b),
                "covers_ate_pop": bool(float(m_ci[0]) <= truth.ate_pop <= float(m_ci[1])),
            }
        else:
            manski_ci_eval = {
                "present": False,
                "bound": _json_safe(m_b),
                "covers_ate_pop": False,
            }

    eif_se_canon, eif_se_avail = _canonicalize_oracle_eif_se(
        truth.eif_se_n, structurally_identified=bool(law.structurally_identified)
    )
    job_key = f"{law.law_id}__d{draw_idx}__{control_kind}"
    return {
        "job_key": job_key,
        "status": "ok",
        "error": None,
        "traceback": None,
        "variant": variant,
        "commit_sha": commit_sha,
        "study_input_digest": study_digest,
        "runtime_sec": float(runtime_sec),
        "law_id": law.law_id,
        "family_id": law.family_id,
        "stress_family": law.stress_family,
        "evaluation_group": law.evaluation_group,
        "outcome_type": law.outcome_type,
        "modality": law.modality,
        "draw_idx": int(draw_idx),
        "control_kind": control_kind,
        "n_ctx": int(study.n_ctx),
        "n_q": int(study.n_q),
        "oracle": {
            "ate_pop": float(truth.ate_pop),
            "ate_query": float(truth.ate_query),
            "outcome_scale": float(truth.outcome_scale),
            "eif_se_n": eif_se_canon,
            "eif_se_available": bool(eif_se_avail),
            "horizon": horizon,
            "structurally_identified": bool(law.structurally_identified),
            "identification_status": str(law.identification_status),
            "ate_feasible": bool(law.ate_feasible),
            "ate_infeasibility_kind": law.ate_infeasibility_kind,
            "cate_feasible": bool(law.cate_feasible),
            "cate_is_null_or_underpowered": bool(law.cate_is_null_or_underpowered),
            "has_unseen_capture_shift": bool(law.has_unseen_capture_shift),
            "cate_structure": truth_meta.get("cate_structure"),
            "numeric_control_family": (
                truth_meta["numeric_control_family"]
                if "numeric_control_family" in truth_meta
                else (law.family_id if _law_has_numeric_ablations_raw(law) is True else None)
            ),
            "numeric_unit_regime": (
                truth_meta["numeric_unit_regime"]
                if "numeric_unit_regime" in truth_meta
                else (
                    None
                    if _law_numeric_unit_regime_raw(law) is _ATTR_MISSING
                    else _law_numeric_unit_regime_raw(law)
                )
            ),
            "sharp_stratified_ate_bound": _json_safe(sharp_oracle),
            "unstratified_manski_ate_bound": _json_safe(manski_oracle),
        },
        "validation": {
            "validate_ok": validate_ok,
            "validate_error": validate_error,
            "full_arg_validated": full_arg_validated,
            "strict_digest_ok": strict_digest_ok,
            "digest_sha256": digest_sha256,
            "strict_digest_error": strict_digest_error,
            "has_strict_schema": has_strict_schema,
            "state": state,
            "state_issues": state_issues,
            "fabricated_cont_bound": fabricated_cont_bound,
            "regime_a_strat_violation": regime_a_strat_violation,
        },
        "decision": {
            "abstained": abstained,
            "point_estimate_withheld": point_withheld,
            "abstention_reason": abstention_reason,
            "ate_abstention_reasons": (
                list(feas.get("ate_abstention_reasons", []))
                if isinstance(feas, Mapping)
                else ([str(abstention_reason)] if abstained and abstention_reason else [])
            ),
            "empirical_support_status": (
                feas.get("empirical_support_status")
                if isinstance(feas, Mapping)
                else extra.get("empirical_support_status")
            ),
            "cate_abstained": bool(cate_abstained_val) if cate_abstained_val is not None else (state != "S3"),
            "cate_abstention_reason": cate_abstention_reason,
            "selected_alpha": selected_alpha,
            "ctx_outcome_scale": ctx_outcome_scale,
            "ctx_mu0_ptp": ctx_mu0_ptp,
            "ctx_mu1_ptp": ctx_mu1_ptp,
            "ctx_cate_ptp": ctx_cate_ptp,
            "ctx_ate_coherence_err": _json_safe(ctx_ate_coherence_err),
            "ctx_coherence_recomputed": ctx_coherence_recomputed,
            "q_ptp": q_ptp,
            "q_mu0_ptp": q_mu0_ptp,
            "q_mu1_ptp": q_mu1_ptp,
            "q_arm_sub_max_err": q_arm_sub_max_err,
            "warnings": _json_safe(extra.get("warnings", [])),
        },
        "metrics": metrics,
        "wall_eval": wall_eval,
        "manski_ci_eval": manski_ci_eval,
        "diagnostics": {
            "neural_text_active": bool(extra.get("neural_text_active", False)),
            "neural_numeric_active": bool(extra.get("neural_numeric_active", False)),
            "n_text_num_neural_cols_mean": _json_safe(extra.get("n_text_num_neural_cols_mean")),
            "balance_max_smd": _json_safe(extra.get("balance_max_smd")),
            "propensity_clip_rate": _json_safe(extra.get("propensity_clip_rate")),
            "riesz_ess_arm0": _json_safe(extra.get("riesz_ess_arm0")),
            "riesz_ess_arm1": _json_safe(extra.get("riesz_ess_arm1")),
            "prop_weights": _json_safe(extra.get("prop_weights")),
            "outcome_arm0_weights": _json_safe(extra.get("outcome_arm0_weights")),
            "outcome_arm1_weights": _json_safe(extra.get("outcome_arm1_weights")),
            "cate_weights": _json_safe(extra.get("cate_weights")),
            "identification_bounds": _compact_identification_bounds(ib),
            "capture_state_shift": _compact_capture_state_shift(cs),
        },
        "arrays": {
            "mu0_pred": _json_safe(pred.mu0) if released else None,
            "mu1_pred": _json_safe(pred.mu1) if released else None,
            "cate_pred": _json_safe(pred.cate) if released else None,
            "mu0_true": _json_safe(truth.mu0_q),
            "mu1_true": _json_safe(truth.mu1_q),
            "cate_true": _json_safe(truth.cate_q),
            "sigma0_sq_q": _json_safe(truth.sigma0_sq_q) if law.family_id == "f1_hetero_heavy_cont" else None,
            "sigma1_sq_q": _json_safe(truth.sigma1_sq_q) if law.family_id == "f1_hetero_heavy_cont" else None,
            "query_structural_supported": _json_safe(q_struct_sup),
            "query_structural_supported_legacy": q_struct_sup_legacy,
            "unsupported_query_mask": _json_safe(truth_meta.get("unsupported_query_mask")),
            "unseen_modality_capture_query_mask": _json_safe(unseen_cap_pred),
            "unseen_capture_query_mask": _json_safe(truth_meta.get("unseen_capture_query_mask")),
        },
    }


def _worker_run_job(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one dev study job in an isolated single-threaded worker process."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    law_id = str(task["law_id"])
    draw_idx = int(task["draw_idx"])
    control_kind = str(task["control_kind"])
    variant = str(task["variant"])
    overrides = dict(task["overrides"])
    commit_sha = str(task["commit_sha"])
    ckpt_path = Path(task["ckpt_path"])
    force = bool(task["force"])

    laws_by_id = {lw.law_id: lw for lw in _get_r11_dev_laws()}
    law = laws_by_id[law_id]
    study_raw, truth = law.sample_draw(draw_idx)
    study = _apply_control_to_study(
        study_raw, law_id=law_id, control_kind=control_kind, draw_idx=draw_idx
    )
    study_digest = study.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{control_kind}"
    seed_val = int(task.get("seed", _EXPECTED_DEFAULT_SEED))
    suite_val = str(task.get("suite", "adv_r11_dev"))
    manifest_sha_val = str(task.get("manifest_sha256") or "")
    oci_tree_val = str(task.get("oci_tree_sha1") or _git_oci_tree_sha1(commit_sha))
    overrides_norm = _json_safe(dict(overrides))
    est_for_cfg = _build_estimator(variant, overrides)
    est_cfg_sha = _compute_estimator_config_sha256(est_for_cfg, variant)
    needs_cap_pref = bool(
        variant == "round11_unified"
        and law.has_unseen_capture_shift
        and control_kind == "factual"
        and study.n_q >= 2
    )
    study_pref: FactualStudy | None = None
    pref_dig_val = ""
    if needs_cap_pref:
        k_pref_pre = max(1, int(study.n_q) // 2)
        study_pref = _slice_study_query_prefix(study, k_pref_pre)
        pref_dig_val = study_pref.input_digest()
    cfg_sha = _compute_checkpoint_config_sha256(
        suite=suite_val,
        variant=variant,
        overrides=overrides_norm,
        law_id=law_id,
        draw_idx=draw_idx,
        control_kind=control_kind,
        seed=seed_val,
        commit_sha=commit_sha,
        study_input_digest=study_digest,
        manifest_sha256=manifest_sha_val,
        estimator_config_sha256=est_cfg_sha,
        oci_tree_sha1=oci_tree_val,
        prefix_study_input_digest=pref_dig_val,
    )

    if not force and ckpt_path.exists():
        try:
            existing = _strict_rfc8259_loads(
                ckpt_path.read_text(encoding="utf-8"), label=f"checkpoint {ckpt_path}"
            )
            if (
                isinstance(existing, Mapping)
                and ckpt_path.stem == job_key
                and existing.get("status") == "ok"
                and existing.get("job_key") == job_key
                and existing.get("suite") == suite_val
                and existing.get("variant") == variant
                and existing.get("law_id") == law_id
                and type(existing.get("draw_idx")) is int
                and existing.get("draw_idx") == int(draw_idx)
                and existing.get("control_kind") == control_kind
                and type(existing.get("seed")) is int
                and existing.get("seed") == seed_val
                and existing.get("commit_sha") == commit_sha
                and existing.get("oci_tree_sha1") == oci_tree_val
                and existing.get("study_input_digest") == study_digest
                and existing.get("overrides") == overrides_norm
                and existing.get("estimator_config_sha256") == est_cfg_sha
                and ((not manifest_sha_val) or existing.get("manifest_sha256") == manifest_sha_val)
                and existing.get("checkpoint_config_sha256") == cfg_sha
                and (
                    (not needs_cap_pref)
                    or (
                        isinstance(existing.get("capture_shift_batch_indep"), Mapping)
                        and existing["capture_shift_batch_indep"].get("prefix_study_input_digest") == pref_dig_val
                    )
                )
            ):
                return {
                    "job_key": job_key,
                    "resumed": True,
                    "status": "ok",
                    "runtime_sec": float(existing.get("runtime_sec", 0.0)),
                    "state": _rec_dict(existing, "validation").get("state"),
                    "abstained": _rec_dict(existing, "decision").get("abstained"),
                }
        except Exception:
            pass

    t0 = time.perf_counter()
    try:
        est = est_for_cfg
        pred = est.fit_predict(study, seed=seed_val)
        elapsed = time.perf_counter() - t0
        record = _evaluate_single_prediction(
            law=law,
            draw_idx=draw_idx,
            control_kind=control_kind,
            study=study,
            truth=truth,
            pred=pred,
            variant=variant,
            runtime_sec=elapsed,
            commit_sha=commit_sha,
            study_digest=study_digest,
        )
        record["suite"] = suite_val
        record["seed"] = seed_val
        record["overrides"] = overrides_norm
        record["estimator_config_sha256"] = est_cfg_sha
        record["oci_tree_sha1"] = oci_tree_val
        if manifest_sha_val:
            record["manifest_sha256"] = manifest_sha_val
        record["checkpoint_config_sha256"] = cfg_sha
        if needs_cap_pref and study_pref is not None:
            k_pref = max(1, int(study.n_q) // 2)
            pred_pref = est.fit_predict(study_pref, seed=seed_val)
            record["capture_shift_batch_indep"] = _evaluate_capture_shift_batch_independence(
                pred,
                pred_pref,
                k_prefix=k_pref,
                full_study_input_digest=study_digest,
                prefix_study_input_digest=pref_dig_val,
            )
        _atomic_write_json(ckpt_path, record)
        return {
            "job_key": job_key,
            "resumed": False,
            "status": "ok",
            "runtime_sec": elapsed,
            "state": record["validation"]["state"],
            "abstained": record["decision"]["abstained"],
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        tb = traceback.format_exc()
        try:
            eif_se_err_canon, eif_se_err_avail = _canonicalize_oracle_eif_se(
                truth.eif_se_n, structurally_identified=bool(law.structurally_identified)
            )
        except ValueError:
            eif_se_err_canon, eif_se_err_avail = None, False
        err_record = {
            "job_key": job_key,
            "suite": suite_val,
            "seed": seed_val,
            "overrides": overrides_norm,
            "estimator_config_sha256": est_cfg_sha,
            "oci_tree_sha1": oci_tree_val,
            **({"manifest_sha256": manifest_sha_val} if manifest_sha_val else {}),
            "checkpoint_config_sha256": cfg_sha,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
            "variant": variant,
            "commit_sha": commit_sha,
            "study_input_digest": study_digest,
            "runtime_sec": float(elapsed),
            "law_id": law.law_id,
            "family_id": law.family_id,
            "stress_family": law.stress_family,
            "evaluation_group": law.evaluation_group,
            "outcome_type": law.outcome_type,
            "modality": law.modality,
            "draw_idx": int(draw_idx),
            "control_kind": control_kind,
            "n_ctx": int(study.n_ctx),
            "n_q": int(study.n_q),
            "oracle": {
                "ate_pop": float(truth.ate_pop),
                "outcome_scale": float(truth.outcome_scale),
                "eif_se_n": eif_se_err_canon,
                "eif_se_available": bool(eif_se_err_avail),
                "horizon": float(truth.horizon) if truth.horizon is not None else None,
                "structurally_identified": bool(law.structurally_identified),
                "ate_feasible": bool(law.ate_feasible),
                "ate_infeasibility_kind": law.ate_infeasibility_kind,
                "cate_feasible": bool(law.cate_feasible),
                "cate_is_null_or_underpowered": bool(law.cate_is_null_or_underpowered),
                "has_unseen_capture_shift": bool(law.has_unseen_capture_shift),
            },
            "validation": {
                "validate_ok": False,
                "validate_error": f"{type(exc).__name__}: {exc}",
                "full_arg_validated": False,
                "strict_digest_ok": False,
                "digest_sha256": None,
                "strict_digest_error": None,
                "has_strict_schema": False,
                "state": "ERROR",
                "state_issues": ["exception"],
                "fabricated_cont_bound": False,
                "regime_a_strat_violation": False,
            },
            "decision": {
                "abstained": False,
                "point_estimate_withheld": False,
                "abstention_reason": None,
                "ate_abstention_reasons": [],
                "cate_abstained": False,
                "cate_abstention_reason": None,
                "selected_alpha": None,
            },
            "metrics": {},
            "wall_eval": None,
            "manski_ci_eval": None,
            "diagnostics": {},
            "arrays": {},
        }
        _atomic_write_json(ckpt_path, err_record)
        return {
            "job_key": job_key,
            "resumed": False,
            "status": "error",
            "runtime_sec": elapsed,
            "state": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# Complete protocol_r11.md Gates 1-6 Executable Adjudicator (D=4 & D=8)
# ---------------------------------------------------------------------------


def _verify_record_checkpoint_config_sha256(
    rec: Mapping[str, Any],
    label: str = "record",
    *,
    require_present: bool = True,
    expect_prefix_digest: bool = False,
) -> None:
    """P1-08 + P1-06: Require and canonically rebuild checkpoint_config_sha256 (incl. prefix digest)."""
    got_sha = rec.get("checkpoint_config_sha256")
    if got_sha is None:
        if require_present:
            raise ValueError(f"Missing required checkpoint_config_sha256 on {label}")
        return
    if not isinstance(got_sha, str) or not _HEX64_STRICT_RE.match(got_sha):
        raise ValueError(f"Invalid checkpoint_config_sha256 on {label}: {got_sha!r}")
    for req_k in (
        "suite",
        "variant",
        "law_id",
        "draw_idx",
        "control_kind",
        "seed",
        "commit_sha",
        "oci_tree_sha1",
        "study_input_digest",
        "manifest_sha256",
        "estimator_config_sha256",
        "overrides",
    ):
        if req_k not in rec or rec[req_k] is None:
            raise ValueError(f"Incomplete checkpoint metadata ({req_k!r} missing) on {label}")
    if type(rec["draw_idx"]) is not int or type(rec["seed"]) is not int:
        raise ValueError(f"Non-integer draw_idx/seed on {label}")
    if not isinstance(rec["overrides"], Mapping):
        raise ValueError(f"Non-mapping overrides on {label}")
    if not isinstance(rec["oci_tree_sha1"], str) or not _HEX40_STRICT_RE.match(rec["oci_tree_sha1"]):
        raise ValueError(f"Invalid oci_tree_sha1 on {label}: {rec['oci_tree_sha1']!r}")
    if not isinstance(rec["manifest_sha256"], str) or not _HEX64_STRICT_RE.match(rec["manifest_sha256"]):
        raise ValueError(f"Invalid manifest_sha256 on {label}: {rec['manifest_sha256']!r}")
    if not isinstance(rec["estimator_config_sha256"], str) or not _HEX64_STRICT_RE.match(
        rec["estimator_config_sha256"]
    ):
        raise ValueError(f"Invalid estimator_config_sha256 on {label}: {rec['estimator_config_sha256']!r}")
    if not isinstance(rec["study_input_digest"], str) or not _HEX64_STRICT_RE.match(rec["study_input_digest"]):
        raise ValueError(f"Invalid study_input_digest on {label}: {rec['study_input_digest']!r}")
    cap_bi = rec.get("capture_shift_batch_indep")
    pref_dig_s = ""
    if isinstance(cap_bi, Mapping) and cap_bi.get("prefix_study_input_digest") is not None:
        raw_pd = cap_bi.get("prefix_study_input_digest")
        if not isinstance(raw_pd, str) or not _HEX64_STRICT_RE.match(raw_pd):
            raise ValueError(f"Invalid prefix_study_input_digest on {label}: {raw_pd!r}")
        pref_dig_s = raw_pd
    elif expect_prefix_digest:
        raise ValueError(f"Missing required capture_shift_batch_indep.prefix_study_input_digest on {label}")
    rebuilt = _compute_checkpoint_config_sha256(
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
        prefix_study_input_digest=pref_dig_s,
    )
    if rebuilt != got_sha:
        raise ValueError(
            f"checkpoint_config_sha256 mismatch on {label}: stored={got_sha!r} vs rebuilt={rebuilt!r}"
        )


def _verify_jobs_sha256_manifest(
    sweep_dir: Path,
    records: Mapping[str, Mapping[str, Any]],
    file_hashes: Mapping[str, str],
    *,
    require_manifest: bool = False,
    check_run_meta: bool = True,
    require_clean_git: bool = False,
    allow_historical_baseline_omission: bool = True,
) -> str | None:
    """P1-08: Require complete jobs_sha256_manifest.json + per-job metadata map + run_meta aggregate match."""
    man_path = sweep_dir / "jobs_sha256_manifest.json"
    rm_path = sweep_dir / "run_meta.json"
    rm_doc: Mapping[str, Any] | None = None
    if check_run_meta:
        if rm_path.is_file():
            raw_rm = _strict_rfc8259_loads(rm_path.read_text(encoding="utf-8"), label=f"run_meta {rm_path}")
            if not isinstance(raw_rm, Mapping):
                raise ValueError(f"Malformed run_meta.json at {rm_path}: expected object")
            rm_doc = raw_rm
        elif require_manifest and records:
            # AUD10-M1E-P2-03: Completed score-only directories MUST retain run_meta.json and its
            # jobs_manifest_sha256 aggregate commitment so removing run_meta.json cannot bypass checks!
            raise ValueError(
                f"Missing required run_meta.json at {rm_path} for completed score-only directory"
            )
    if not man_path.is_file():
        if rm_doc is not None and (rm_doc.get("jobs_manifest_sha256") is not None or (records and require_manifest)):
            raise ValueError(f"Missing required jobs_sha256_manifest.json at {man_path}")
        if require_manifest and records:
            raise ValueError(f"Missing required jobs_sha256_manifest.json at {man_path}")
        return None
    doc = _strict_rfc8259_loads(man_path.read_text(encoding="utf-8"), label=f"jobs_manifest {man_path}")
    if not isinstance(doc, Mapping) or doc.get("schema_version") != "r11_dev_jobs_sha256_manifest_v1":
        raise ValueError(f"Malformed jobs_sha256_manifest.json at {man_path}")
    files_map = doc.get("files")
    if not isinstance(files_map, Mapping) or type(doc.get("n_jobs")) is not int or doc.get("n_jobs") != len(files_map):
        raise ValueError(f"Invalid files map in {man_path}")
    disk_by_name = {f"{jk}.json": h for jk, h in file_hashes.items()}
    if set(files_map.keys()) != set(disk_by_name.keys()):
        raise ValueError(
            f"jobs_sha256_manifest.json inventory mismatch at {sweep_dir}: "
            f"missing={sorted(set(files_map.keys()) - set(disk_by_name.keys()))[:4]}, "
            f"extra={sorted(set(disk_by_name.keys()) - set(files_map.keys()))[:4]}"
        )
    agg = hashlib.sha256()
    for fname in sorted(files_map.keys()):
        if files_map[fname] != disk_by_name[fname]:
            raise ValueError(f"Job file SHA-256 tamper detected against {man_path} for {fname!r}")
        agg.update(f"{fname}:{disk_by_name[fname]}\n".encode("utf-8"))
    agg_hex = agg.hexdigest()
    if doc.get("aggregate_sha256") != agg_hex:
        raise ValueError(f"jobs_sha256_manifest.json aggregate_sha256 mismatch at {man_path}")
    # P1-08: Per-job metadata map is STRICTLY MANDATORY (never optional!)
    jobs_map = doc.get("jobs")
    if not isinstance(jobs_map, Mapping) or set(jobs_map.keys()) != set(records.keys()):
        raise ValueError(f"Missing or mismatched jobs metadata map in {man_path}")
    for jk, entry in jobs_map.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Malformed entry {jk!r} in {man_path}")
        if entry.get("sha256") != file_hashes.get(jk):
            raise ValueError(f"Job file SHA-256 tamper detected against {man_path} for {jk!r}")
        rec = records[jk]
        for fk in (
            "status",
            "variant",
            "commit_sha",
            "oci_tree_sha1",
            "study_input_digest",
            "checkpoint_config_sha256",
        ):
            if entry.get(fk) != rec.get(fk):
                raise ValueError(f"Job field {fk!r} disagrees with {man_path} for {jk!r}")
        for opt_fk in ("manifest_sha256", "estimator_config_sha256"):
            if opt_fk in entry and entry.get(opt_fk) != rec.get(opt_fk):
                raise ValueError(f"Job field {opt_fk!r} disagrees with {man_path} for {jk!r}")
        cap_bi = rec.get("capture_shift_batch_indep")
        got_pref = cap_bi.get("prefix_study_input_digest") if isinstance(cap_bi, Mapping) else None
        if entry.get("prefix_study_input_digest") != got_pref:
            raise ValueError(f"Job prefix_study_input_digest disagrees with {man_path} for {jk!r}")
    if rm_doc is not None:
        rec_commits = {
            str(r.get("commit_sha") or "").strip()
            for r in records.values()
            if isinstance(r, Mapping) and isinstance(r.get("commit_sha"), str) and str(r.get("commit_sha")).strip()
        }
        rec_variants = {
            str(r.get("variant") or "").strip()
            for r in records.values()
            if isinstance(r, Mapping) and isinstance(r.get("variant"), str) and str(r.get("variant")).strip()
        }
        rec_oci_trees = {
            str(r.get("oci_tree_sha1") or "").strip()
            for r in records.values()
            if isinstance(r, Mapping) and isinstance(r.get("oci_tree_sha1"), str) and str(r.get("oci_tree_sha1")).strip()
        }
        exp_rec_commit = next(iter(rec_commits)) if len(rec_commits) == 1 else None
        exp_rec_variant = next(iter(rec_variants)) if len(rec_variants) == 1 else None
        exp_rec_oci = next(iter(rec_oci_trees)) if len(rec_oci_trees) == 1 else None
        ok_tel, tel_reason = _validate_run_meta_git_telemetry(
            rm_doc,
            expected_commit_sha=exp_rec_commit,
            expected_variant=exp_rec_variant,
            expected_oci_tree_sha1=exp_rec_oci,
            require_clean=require_clean_git,
            allow_historical_baseline_omission=allow_historical_baseline_omission,
        )
        if not ok_tel:
            raise ValueError(
                f"Invalid run_meta.json git telemetry at {rm_path}: {tel_reason}"
            )
        rm_jman = rm_doc.get("jobs_manifest_sha256")
        if rm_jman is not None:
            if not isinstance(rm_jman, str) or not _HEX64_STRICT_RE.match(rm_jman) or rm_jman != agg_hex:
                raise ValueError(
                    f"run_meta.json jobs_manifest_sha256={rm_jman!r} disagrees with "
                    f"jobs_sha256_manifest.json aggregate_sha256={agg_hex!r} at {sweep_dir}"
                )
        elif require_manifest and records:
            raise ValueError(f"run_meta.json at {rm_path} missing required jobs_manifest_sha256")
    return agg_hex


def _load_jobs(
    sweep_dir: Path,
    *,
    require_manifest: bool = False,
    check_run_meta: bool = True,
    require_clean_git: bool = False,
    allow_historical_baseline_omission: bool = True,
) -> dict[str, dict[str, Any]]:
    jobs_dir = sweep_dir / "jobs"
    records: dict[str, dict[str, Any]] = {}
    if not jobs_dir.exists():
        return records
    file_stems: dict[str, str] = {}
    file_hashes: dict[str, str] = {}
    for p in sorted(jobs_dir.glob("*.json")):
        if p.name.startswith("."):
            continue
        raw_b = p.read_bytes()
        rec = _strict_rfc8259_loads(raw_b.decode("utf-8"), label=f"job {p}")
        if not isinstance(rec, Mapping):
            raise ValueError(f"Malformed job JSON {p}: expected object")
        jk_raw = rec.get("job_key")
        if not isinstance(jk_raw, str) or not jk_raw.strip():
            raise ValueError(f"Job JSON {p} missing non-empty string 'job_key'")
        jk = jk_raw.strip()
        if jk in records:
            raise ValueError(f"Duplicate job_key {jk!r} found under {jobs_dir}")
        records[jk] = dict(rec)
        file_stems[jk] = p.stem
        file_hashes[jk] = hashlib.sha256(raw_b).hexdigest()

    _verify_jobs_sha256_manifest(
        sweep_dir,
        records,
        file_hashes,
        require_manifest=require_manifest,
        check_run_meta=check_run_meta,
        require_clean_git=require_clean_git,
        allow_historical_baseline_omission=allow_historical_baseline_omission,
    )

    # P1-08: Verify canonical key, filename binding, mandatory config digest, and directory homogeneity!
    commits: set[str] = set()
    oci_trees: set[str] = set()
    variants: set[str] = set()
    suites: set[str] = set()
    seeds: set[int] = set()
    manifests: set[str] = set()
    est_cfgs: set[str] = set()
    overrides_json: set[str] = set()

    for jk, rec in records.items():
        if all(k in rec and rec[k] is not None for k in ("law_id", "draw_idx", "control_kind")):
            if type(rec["draw_idx"]) is not int:
                raise ValueError(f"Job {jk!r} has non-integer draw_idx={rec['draw_idx']!r}")
            canon_jk = f"{rec['law_id']}__d{rec['draw_idx']}__{rec['control_kind']}"
            if jk != canon_jk:
                raise ValueError(f"Embedded job_key mismatch: job_key={jk!r} != canonical={canon_jk!r}")
            if file_stems[jk] != jk:
                raise ValueError(f"Job filename stem {file_stems[jk]!r} != embedded job_key {jk!r}")
        if rec.get("commit_sha") is not None:
            commits.add(str(rec.get("commit_sha") or "").strip())
        if rec.get("variant") is not None:
            variants.add(str(rec.get("variant") or "").strip())
        if rec.get("status") == "ok":
            ora_r = _rec_dict(rec, "oracle")
            exp_pref_ckpt = bool(
                rec.get("variant") == "round11_unified"
                and ora_r.get("has_unseen_capture_shift") is True
                and rec.get("control_kind") == "factual"
                and type(rec.get("n_q")) is int
                and int(rec["n_q"]) >= 2
            )
            _verify_record_checkpoint_config_sha256(
                rec,
                label=f"{jobs_dir}/{jk}",
                require_present=True,
                expect_prefix_digest=exp_pref_ckpt,
            )
            suites.add(str(rec["suite"]))
            seeds.add(int(rec["seed"]))
            manifests.add(str(rec["manifest_sha256"]))
            est_cfgs.add(str(rec["estimator_config_sha256"]))
            oci_trees.add(str(rec["oci_tree_sha1"]))
            overrides_json.add(
                json.dumps(_json_safe(rec["overrides"]), sort_keys=True, separators=(",", ":"))
            )
        else:
            _verify_record_checkpoint_config_sha256(rec, label=f"{jobs_dir}/{jk}", require_present=False)

    if len(commits) > 1:
        raise ValueError(f"Mixed commit_sha in {jobs_dir}: {sorted(commits)}")
    if len(oci_trees) > 1:
        raise ValueError(f"Mixed oci_tree_sha1 in {jobs_dir}: {sorted(oci_trees)}")
    if len(variants) > 1:
        raise ValueError(f"Mixed variant in {jobs_dir}: {sorted(variants)}")
    if len(suites) > 1:
        raise ValueError(f"Mixed suite metadata in {jobs_dir}: {sorted(suites)}")
    if len(seeds) > 1:
        raise ValueError(f"Mixed seed metadata in {jobs_dir}: {sorted(seeds)}")
    if len(manifests) > 1:
        raise ValueError(f"Mixed manifest_sha256 in {jobs_dir}")
    if len(est_cfgs) > 1:
        raise ValueError(f"Mixed estimator_config_sha256 in {jobs_dir}")
    if len(overrides_json) > 1:
        raise ValueError(f"Mixed estimator overrides in {jobs_dir}: {sorted(overrides_json)}")
    return records


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return bool(math.isfinite(float(val)))


def _canonicalize_oracle_eif_se(
    raw_eif: Any, *, structurally_identified: bool
) -> tuple[float | None, bool]:
    """P0-03 + P1-03: Canonical explicit EIF availability across producers, authority recovery, and scoring.

    - Structurally identified laws MUST provide a positive finite EIF standard error (`eif_se_available=True`).
    - Structural-wall laws (`structurally_identified=False`) with legitimate `+inf` (or canonical JSON `None`)
      represent unavailable EIF variance canonically as `(None, False)`, bit-identical across in-memory Python
      and JSON persistence.
    - Never blanket-accept `-inf`, `NaN`, `0.0`, negative numbers, strings (`"Infinity"`), or nonfinite values
      on structurally identified laws!
    """
    if _is_finite_number(raw_eif):
        val = float(raw_eif)
        if val > 0.0:
            return val, True
        raise ValueError(
            f"Invalid non-positive oracle eif_se_n={raw_eif!r} "
            f"(structurally_identified={structurally_identified})"
        )
    if not structurally_identified:
        if raw_eif is None:
            return None, False
        if (
            not isinstance(raw_eif, bool)
            and isinstance(raw_eif, (int, float, np.integer, np.floating))
            and math.isinf(float(raw_eif))
            and float(raw_eif) > 0.0
        ):
            return None, False
    raise ValueError(
        f"Invalid non-finite oracle eif_se_n={raw_eif!r} for "
        f"structurally_identified={structurally_identified}"
    )


def _validate_finite_numeric_seq(val: Any) -> tuple[bool, int]:
    """Return (is_valid_nonempty_finite_sequence, length); rejects bool/None/NaN/inf/string."""
    if not isinstance(val, (list, tuple, np.ndarray)):
        return False, 0
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if not seq:
        return False, 0
    if not all(_is_finite_number(x) for x in seq):
        return False, len(seq)
    return True, len(seq)


def _validate_strict_bool_mask(val: Any, expected_len: int | None) -> list[bool] | None:
    """P1-05: Require a non-empty strict Python-bool list/tuple matching expected_len exactly."""
    if not isinstance(val, (list, tuple)):
        return None
    if not val or not all(type(x) is bool for x in val):
        return None
    if expected_len is not None and len(val) != int(expected_len):
        return None
    return list(val)


def _is_inf_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return bool(math.isinf(float(val)))


def _recomputed_released_ci_covers(rec: Mapping[str, Any]) -> bool | None:
    """P1-05: Independently recompute released-ATE CI coverage from finite endpoints & oracle ate_pop."""
    if not _is_valid_released(rec):
        return None
    met = _rec_dict(rec, "metrics")
    ora = _rec_dict(rec, "oracle")
    lo = met.get("ate_ci_low")
    hi = met.get("ate_ci_high")
    ate_pop = ora.get("ate_pop")
    if not (_is_finite_number(lo) and _is_finite_number(hi) and _is_finite_number(ate_pop)):
        return None
    lo_f, hi_f, ap_f = float(lo), float(hi), float(ate_pop)
    if lo_f > hi_f:
        return None
    return bool(lo_f <= ap_f <= hi_f)


def _validate_released_metrics_finite(
    rec: Mapping[str, Any],
    *,
    structurally_identified_expected: bool | None = None,
    eif_se_available_expected: bool | None = None,
) -> list[str]:
    """P1-03 + P1-04 + P1-05 + P0-03: Exhaustively validate release numbers, decision fields,
    strict schema flags, arrays, verified degeneracy, & independently recomputed derived metrics."""
    if not _is_valid_released(rec):
        return []
    met = _rec_dict(rec, "metrics")
    val = _rec_dict(rec, "validation")
    dec = _rec_dict(rec, "decision")
    ora = _rec_dict(rec, "oracle")
    arrs = _rec_dict(rec, "arrays")
    diag = _rec_dict(rec, "diagnostics")
    ot = rec.get("outcome_type")
    variant = rec.get("variant")
    state = val.get("state")
    bad: list[str] = []
    if ot not in ("binary", "continuous", "rmst"):
        bad.append("outcome_type")
        return bad

    # P0-03 + P1-04: Strict schema validation evidence & clean validation error/state_issues!
    if val.get("validate_error") is not None:
        bad.append("validation.validate_error")
    st_issues_v = val.get("state_issues")
    if not isinstance(st_issues_v, list) or len(st_issues_v) != 0:
        bad.append("validation.state_issues")
    is_strict_var = variant in _STRICT_SCHEMA_VARIANTS
    has_strict_schema = val.get("has_strict_schema")
    if is_strict_var:
        if has_strict_schema is not True:
            bad.append("validation.has_strict_schema")
        if val.get("full_arg_validated") is not True:
            bad.append("validation.full_arg_validated")
        if val.get("strict_digest_ok") is not True:
            bad.append("validation.strict_digest_ok")
        dig_v = val.get("digest_sha256")
        if not isinstance(dig_v, str) or not _HEX64_STRICT_RE.match(dig_v):
            bad.append("validation.digest_sha256")
    elif has_strict_schema is True:
        if val.get("full_arg_validated") is False:
            bad.append("validation.full_arg_validated")
        if val.get("strict_digest_ok") is False:
            bad.append("validation.strict_digest_ok")

    # P1-03 + P1-04 + P0-03: Exhaustive decision payload validation on EVERY released record!
    if dec.get("abstained") is not False:
        bad.append("decision.abstained")
    if dec.get("point_estimate_withheld") is not False:
        bad.append("decision.point_estimate_withheld")
    if dec.get("abstention_reason") is not None:
        bad.append("decision.released_abstention_reason_not_none")
    ate_ab_rsns = dec.get("ate_abstention_reasons")
    if not isinstance(ate_ab_rsns, list) or len(ate_ab_rsns) != 0:
        bad.append("decision.released_ate_abstention_reasons_nonempty")
    cate_ab_v = dec.get("cate_abstained")
    if type(cate_ab_v) is not bool:
        bad.append("decision.cate_abstained")
    cate_rsn_v = dec.get("cate_abstention_reason")
    sel_alpha_v = dec.get("selected_alpha")
    if not _is_finite_number(sel_alpha_v) or not (0.0 <= float(sel_alpha_v) <= 1.0):
        bad.append("decision.selected_alpha")
    else:
        sel_a_f = float(sel_alpha_v)
        if state == "S2":
            if sel_a_f != 0.0:
                bad.append("decision.S2_selected_alpha_not_zero")
            if cate_ab_v is not True:
                bad.append("decision.S2_cate_abstained_not_true")
            if (is_strict_var or has_strict_schema is True) and (
                not isinstance(cate_rsn_v, str) or not cate_rsn_v.strip()
            ):
                bad.append("decision.S2_missing_cate_abstention_reason")
        elif state == "S3":
            if not (0.0 < sel_a_f <= 1.0):
                bad.append("decision.S3_selected_alpha_not_positive")
            if cate_ab_v is not False:
                bad.append("decision.S3_cate_abstained_not_false")
            if cate_rsn_v is not None:
                bad.append("decision.S3_cate_abstention_reason_not_none")
    for dk_nonneg in (
        "q_arm_sub_max_err",
        "ctx_outcome_scale",
        "ctx_mu0_ptp",
        "ctx_mu1_ptp",
        "ctx_cate_ptp",
        "ctx_ate_coherence_err",
        "ctx_coherence_recomputed",
        "q_ptp",
        "q_mu0_ptp",
        "q_mu1_ptp",
    ):
        if dk_nonneg in dec and dec[dk_nonneg] is not None:
            if not _is_finite_number(dec[dk_nonneg]) or float(dec[dk_nonneg]) < 0.0:
                bad.append(f"decision.{dk_nonneg}")
    # P1-04: Strict state-specific context dispersion bounds on S2/S3!
    if is_strict_var or has_strict_schema is True:
        ctx_sc_v = dec.get("ctx_outcome_scale")
        ctx_cp_v = dec.get("ctx_cate_ptp")
        if not _is_finite_number(ctx_sc_v) or float(ctx_sc_v) <= 0.0:
            bad.append("decision.ctx_outcome_scale")
        if not _is_finite_number(ctx_cp_v) or float(ctx_cp_v) < 0.0:
            bad.append("decision.ctx_cate_ptp")
        elif _is_finite_number(ctx_sc_v) and float(ctx_sc_v) > 0.0:
            if state == "S2" and float(ctx_cp_v) != 0.0:
                bad.append("decision.S2_ctx_cate_ptp_not_zero")
            elif state == "S3" and not (float(ctx_cp_v) > 1e-7 * float(ctx_sc_v)):
                bad.append("decision.S3_ctx_cate_ptp_below_threshold")
    # Catch ANY nonfinite number anywhere in decision!
    for dk, dv in dec.items():
        if isinstance(dv, (int, float, np.integer, np.floating)) and not isinstance(dv, bool):
            if not math.isfinite(float(dv)):
                tag = f"decision.{dk}"
                if tag not in bad:
                    bad.append(tag)

    # P1-03: Strict boolean check on neural_numeric_active whenever present!
    if "neural_numeric_active" in diag and diag["neural_numeric_active"] is not None:
        if type(diag["neural_numeric_active"]) is not bool:
            bad.append("diagnostics.neural_numeric_active")

    # Required core numeric release metrics (including flat_pehe, query_ate_diff, cate_bias_scaled!)
    for k in (
        "ate_pred",
        "ate_se",
        "ate_ci_low",
        "ate_ci_high",
        "ate_err",
        "ate_abs_err",
        "ate_abs_err_scaled",
        "pehe",
        "pehe_scaled",
        "flat_pehe",
        "cate_bias_scaled",
        "arm_rmse_raw",
        "arm_rmse_scaled_sigma",
        "arm_bias_raw",
        "arm_bias_scaled_sigma",
        "query_ate_diff",
    ):
        if not _is_finite_number(met.get(k)):
            bad.append(k)
    if _is_finite_number(met.get("ate_se")) and float(met["ate_se"]) < 0.0:
        bad.append("ate_se_negative")
    if (
        _is_finite_number(met.get("ate_ci_low"))
        and _is_finite_number(met.get("ate_ci_high"))
        and float(met["ate_ci_low"]) > float(met["ate_ci_high"])
    ):
        bad.append("ate_ci_inverted")

    # Required strict boolean flags on every released record
    for bk in (
        "ci_covers",
        "beats_flat",
        "degenerate_query_cate",
        "domain_ok",
        "arm_coherence_ok",
        "ctx_coherence_ok",
        "flat_alpha0_ok",
        "hard_coherence_ok",
        "query_ate_coherent",
    ):
        if type(met.get(bk)) is not bool:
            bad.append(bk)

    # Unconditionally reject +-inf anywhere in metrics (NEVER exempted even under degeneracy!)
    for mk, mv in met.items():
        if _is_inf_number(mv):
            if mk not in bad:
                bad.append(f"{mk}_infinite")

    # Validate prediction AND oracle truth arrays on EVERY released record (factual & controls)!
    pred_lens: list[int] = []
    for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
        ok_seq, ln = _validate_finite_numeric_seq(arrs.get(ak))
        if not ok_seq:
            bad.append(f"arrays.{ak}")
        else:
            pred_lens.append(ln)
    true_lens: list[int] = []
    for tk in ("mu0_true", "mu1_true", "cate_true"):
        ok_t, ln_t = _validate_finite_numeric_seq(arrs.get(tk))
        if not ok_t:
            bad.append(f"arrays.{tk}")
        else:
            true_lens.append(ln_t)
    if len(pred_lens) == 3:
        if len(set(pred_lens)) != 1:
            bad.append("arrays.pred_length_mismatch")
        nq_rec = rec.get("n_q")
        if type(nq_rec) is int and pred_lens[0] != nq_rec:
            bad.append("arrays.n_q_mismatch")
    if len(true_lens) == 3 and len(pred_lens) == 3:
        if len(set(true_lens)) != 1 or true_lens[0] != pred_lens[0]:
            bad.append("arrays.true_length_mismatch")
    for opt_t in ("sigma0_sq_q", "sigma1_sq_q"):
        if opt_t in arrs and arrs[opt_t] is not None:
            ok_o, ln_o = _validate_finite_numeric_seq(arrs[opt_t])
            if not ok_o or (pred_lens and ln_o != pred_lens[0]):
                bad.append(f"arrays.{opt_t}")

    # Validate oracle scalars required for exact derived-metric & degeneracy recomputation (incl. explicit EIF availability!)
    ate_pop_v = ora.get("ate_pop")
    scale_v = ora.get("outcome_scale")
    eif_key_present = "eif_se_n" in ora
    eif_se_v = ora.get("eif_se_n")
    si_decl = ora.get("structurally_identified")
    eif_avail_decl = ora.get("eif_se_available")
    if not _is_finite_number(ate_pop_v):
        bad.append("oracle.ate_pop")
    if not _is_finite_number(scale_v) or float(scale_v) <= 0.0:
        bad.append("oracle.outcome_scale")
    if type(si_decl) is not bool:
        bad.append("oracle.structurally_identified")
    elif structurally_identified_expected is not None and si_decl is not structurally_identified_expected:
        bad.append("oracle.structurally_identified")
    if type(eif_avail_decl) is not bool:
        bad.append("oracle.eif_se_available")
    elif eif_se_available_expected is not None and eif_avail_decl is not eif_se_available_expected:
        bad.append("oracle.eif_se_available")
    eff_si = (
        structurally_identified_expected
        if structurally_identified_expected is not None
        else (si_decl if type(si_decl) is bool else True)
    )
    if eif_avail_decl is False:
        # P0-03 + P1-03 + AUD10-M1F-P2-02: Canonical unavailable EIF requires EXPLICIT `eif_se_n: None`
        # key presence and is valid ONLY on structural walls (`structurally_identified=False`)!
        if eff_si is not False or eif_se_available_expected is True:
            if "oracle.eif_se_available" not in bad:
                bad.append("oracle.eif_se_available")
            bad.append("oracle.eif_se_n")
        elif (not eif_key_present) or eif_se_v is not None:
            bad.append("oracle.eif_se_n")
    else:
        if (not eif_key_present) or not _is_finite_number(eif_se_v) or float(eif_se_v) <= 0.0:
            bad.append("oracle.eif_se_n")
    hor_v = ora.get("horizon")
    if ot == "rmst" and (not _is_finite_number(hor_v) or float(hor_v) <= 0.0):
        bad.append("oracle.horizon")
    n_ctx_v = rec.get("n_ctx")
    if type(n_ctx_v) is not int or n_ctx_v < 1:
        bad.append("n_ctx")

    allowed_nan_slopes: set[str] = set()
    can_recompute = (
        len(pred_lens) == 3
        and len(true_lens) == 3
        and len(set(pred_lens)) == 1
        and len(set(true_lens)) == 1
        and pred_lens[0] == true_lens[0]
        and _is_finite_number(ate_pop_v)
        and _is_finite_number(scale_v)
        and float(scale_v) > 0.0
        and (ot != "rmst" or (_is_finite_number(hor_v) and float(hor_v) > 0.0))
    )

    if can_recompute:
        mu0_p = np.asarray(arrs["mu0_pred"], dtype=np.float64).reshape(-1)
        mu1_p = np.asarray(arrs["mu1_pred"], dtype=np.float64).reshape(-1)
        cate_p = np.asarray(arrs["cate_pred"], dtype=np.float64).reshape(-1)
        mu0_t = np.asarray(arrs["mu0_true"], dtype=np.float64).reshape(-1)
        mu1_t = np.asarray(arrs["mu1_true"], dtype=np.float64).reshape(-1)
        cate_t = np.asarray(arrs["cate_true"], dtype=np.float64).reshape(-1)
        scale_f = max(float(scale_v), 1e-12)
        ate_pop_f = float(ate_pop_v)

        # P1-03: Reconcile query dispersion fields (`q_ptp`, `q_mu0_ptp`, `q_mu1_ptp`) with actual arrays!
        exp_q_ptp = float(np.ptp(cate_p))
        exp_q_mu0_ptp = float(np.ptp(mu0_p))
        exp_q_mu1_ptp = float(np.ptp(mu1_p))
        for dqk, exp_dq in (
            ("q_ptp", exp_q_ptp),
            ("q_mu0_ptp", exp_q_mu0_ptp),
            ("q_mu1_ptp", exp_q_mu1_ptp),
        ):
            got_dq = dec.get(dqk)
            if not _is_finite_number(got_dq) or not math.isclose(
                float(got_dq), exp_dq, rel_tol=1e-11, abs_tol=1e-11
            ):
                bad.append(f"decision.{dqk}_recompute_mismatch")

        # P1-04 + AUD10-M1E-P2-01: Exact S2 query CATE flatness AND exact float64 equality to reported ATE
        # matching schema.py:1634 (`bool(np.all(self.cate == float(self.ate)))`, zero 1-ULP tolerance)!
        if state == "S2":
            if exp_q_ptp != 0.0:
                bad.append("S2_query_cate_not_exact_flat")
            if (is_strict_var or has_strict_schema is True) and _is_finite_number(met.get("ate_pred")):
                ate_p_s2 = float(met["ate_pred"])
                if not bool(np.all(cate_p == ate_p_s2)):
                    bad.append("S2_query_cate_not_equal_ate")

        # Recompute core derived metrics & reject any discrepancy (closes P0-03 & P1-05!)
        def _chk_close(mkey: str, exp_val: float, tol: float = 1e-11) -> None:
            got = met.get(mkey)
            if not _is_finite_number(got) or not math.isclose(
                float(got), float(exp_val), rel_tol=tol, abs_tol=tol
            ):
                if mkey not in bad:
                    bad.append(f"{mkey}_recompute_mismatch")

        if _is_finite_number(met.get("ate_pred")):
            ate_p_f = float(met["ate_pred"])
            exp_ate_err = float(ate_p_f - ate_pop_f)
            exp_ate_abs = abs(exp_ate_err)
            exp_ate_abs_sc = float(exp_ate_abs / scale_f)
            _chk_close("ate_err", exp_ate_err)
            _chk_close("ate_abs_err", exp_ate_abs)
            _chk_close("ate_abs_err_scaled", exp_ate_abs_sc)
            exp_flat_pehe = float(np.sqrt(np.mean((ate_p_f - cate_t) ** 2)))
            _chk_close("flat_pehe", exp_flat_pehe)
            exp_q_ate_diff = abs(float(np.mean(cate_p)) - ate_p_f)
            _chk_close("query_ate_diff", exp_q_ate_diff)
            if type(n_ctx_v) is int and n_ctx_v >= 1:
                exp_q_ate_thr = 3.0 * float(np.std(cate_p)) * math.sqrt(
                    1.0 / float(cate_p.size) + 1.0 / float(n_ctx_v)
                ) + 0.02 * scale_f
                if met.get("query_ate_coherent") is not bool(exp_q_ate_diff <= exp_q_ate_thr):
                    bad.append("query_ate_coherent_recompute_mismatch")
        if _is_finite_number(met.get("ate_ci_low")) and _is_finite_number(met.get("ate_ci_high")):
            exp_cov = bool(float(met["ate_ci_low"]) <= ate_pop_f <= float(met["ate_ci_high"]))
            if met.get("ci_covers") is not exp_cov:
                bad.append("ci_covers_recompute_mismatch")

        exp_pehe = float(np.sqrt(np.mean((cate_p - cate_t) ** 2)))
        exp_pehe_sc = float(exp_pehe / scale_f)
        _chk_close("pehe", exp_pehe)
        _chk_close("pehe_scaled", exp_pehe_sc)
        if _is_finite_number(met.get("ate_pred")):
            exp_flat_pehe_b = float(np.sqrt(np.mean((float(met["ate_pred"]) - cate_t) ** 2)))
            if met.get("beats_flat") is not bool(exp_pehe < exp_flat_pehe_b):
                bad.append("beats_flat_recompute_mismatch")
        exp_cate_bias = float(abs(float(np.mean(cate_p)) - float(np.mean(cate_t))) / scale_f)
        _chk_close("cate_bias_scaled", exp_cate_bias)

        exp_rmse0 = float(np.sqrt(np.mean((mu0_p - mu0_t) ** 2)))
        exp_rmse1 = float(np.sqrt(np.mean((mu1_p - mu1_t) ** 2)))
        exp_arm_rmse = 0.5 * (exp_rmse0 + exp_rmse1)
        _chk_close("arm_rmse_raw", exp_arm_rmse)
        _chk_close("arm_rmse_scaled_sigma", float(exp_arm_rmse / scale_f))
        exp_bias0 = abs(float(np.mean(mu0_p)) - float(np.mean(mu0_t)))
        exp_bias1 = abs(float(np.mean(mu1_p)) - float(np.mean(mu1_t)))
        exp_arm_bias = 0.5 * (exp_bias0 + exp_bias1)
        _chk_close("arm_bias_raw", exp_arm_bias)
        _chk_close("arm_bias_scaled_sigma", float(exp_arm_bias / scale_f))

        # Independently derive CATE degeneracy & slope
        exp_q_cate_degen = bool(state == "S3" and float(np.ptp(cate_p)) <= 1e-8 * scale_f)
        if met.get("degenerate_query_cate") is not exp_q_cate_degen:
            bad.append("degenerate_query_cate_recompute_mismatch")
        cate_ols = ols_calibration(cate_p, cate_t, outcome_scale=scale_f)
        if cate_ols["degenerate"]:
            allowed_nan_slopes.add("cate_slope")
            if met.get("cate_slope") is not None and _is_finite_number(met.get("cate_slope")):
                bad.append("cate_slope_finite_when_degenerate")
        else:
            if not _is_finite_number(met.get("cate_slope")):
                bad.append("cate_slope")
            else:
                _chk_close("cate_slope", float(cate_ols["slope"]), tol=1e-7)

        # Outcome-specific derived metrics & verified degeneracy!
        if ot == "binary":
            for k in ("binary_excess_brier", "binary_ece", "binary_marginal_bias"):
                if not _is_finite_number(met.get(k)):
                    bad.append(k)
            exp_brier = 0.5 * (
                float(np.mean((mu0_p - mu0_t) ** 2)) + float(np.mean((mu1_p - mu1_t) ** 2))
            )
            exp_ece = 0.5 * (
                fractional_decile_ece(mu0_p, mu0_t) + fractional_decile_ece(mu1_p, mu1_t)
            )
            _chk_close("binary_excess_brier", exp_brier)
            _chk_close("binary_ece", exp_ece)
            _chk_close("binary_marginal_bias", exp_arm_bias)
            cal0 = binary_logit_calibration(mu0_p, mu0_t)
            cal1 = binary_logit_calibration(mu1_p, mu1_t)
            exp_bin_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            if type(met.get("binary_degenerate_arm")) is not bool:
                bad.append("binary_degenerate_arm")
            elif met["binary_degenerate_arm"] is not exp_bin_degen:
                bad.append("binary_degenerate_arm_recompute_mismatch")
            if exp_bin_degen:
                allowed_nan_slopes.add("binary_slope_mean")
                if met.get("binary_slope_mean") is not None and _is_finite_number(met.get("binary_slope_mean")):
                    bad.append("binary_slope_mean_finite_when_degenerate")
            else:
                exp_bsm = 0.5 * (float(cal0["slope"]) + float(cal1["slope"]))
                _chk_close("binary_slope_mean", exp_bsm, tol=1e-4)
            # P1-03: Require ALL applicable producer-emitted arm-specific calibration fields!
            if cal0["degenerate"]:
                allowed_nan_slopes.update({"binary_slope0", "binary_citl0"})
                if met.get("binary_slope0") is not None and _is_finite_number(met.get("binary_slope0")):
                    bad.append("binary_slope0_finite_when_degenerate")
                if met.get("binary_citl0") is not None and _is_finite_number(met.get("binary_citl0")):
                    bad.append("binary_citl0_finite_when_degenerate")
            else:
                _chk_close("binary_slope0", float(cal0["slope"]), tol=1e-4)
                _chk_close("binary_citl0", float(cal0["citl"]), tol=1e-4)
            if cal1["degenerate"]:
                allowed_nan_slopes.update({"binary_slope1", "binary_citl1"})
                if met.get("binary_slope1") is not None and _is_finite_number(met.get("binary_slope1")):
                    bad.append("binary_slope1_finite_when_degenerate")
                if met.get("binary_citl1") is not None and _is_finite_number(met.get("binary_citl1")):
                    bad.append("binary_citl1_finite_when_degenerate")
            else:
                _chk_close("binary_slope1", float(cal1["slope"]), tol=1e-4)
                _chk_close("binary_citl1", float(cal1["citl"]), tol=1e-4)
        elif ot == "continuous":
            ctx_p0 = dec.get("ctx_mu0_ptp") if _is_finite_number(dec.get("ctx_mu0_ptp")) else None
            ctx_p1 = dec.get("ctx_mu1_ptp") if _is_finite_number(dec.get("ctx_mu1_ptp")) else None
            cal0 = ols_calibration(mu0_p, mu0_t, outcome_scale=scale_f, ctx_mu_ptp=ctx_p0)
            cal1 = ols_calibration(mu1_p, mu1_t, outcome_scale=scale_f, ctx_mu_ptp=ctx_p1)
            exp_cont_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            if type(met.get("cont_degenerate_arm")) is not bool:
                bad.append("cont_degenerate_arm")
            elif met["cont_degenerate_arm"] is not exp_cont_degen:
                bad.append("cont_degenerate_arm_recompute_mismatch")
            if exp_cont_degen:
                allowed_nan_slopes.add("cont_slope_mean")
                if met.get("cont_slope_mean") is not None and _is_finite_number(met.get("cont_slope_mean")):
                    bad.append("cont_slope_mean_finite_when_degenerate")
            else:
                exp_csm = 0.5 * (float(cal0["slope"]) + float(cal1["slope"]))
                _chk_close("cont_slope_mean", exp_csm, tol=1e-7)
            if cal0["degenerate"]:
                allowed_nan_slopes.add("cont_slope0")
                if met.get("cont_slope0") is not None and _is_finite_number(met.get("cont_slope0")):
                    bad.append("cont_slope0_finite_when_degenerate")
            else:
                _chk_close("cont_slope0", float(cal0["slope"]), tol=1e-7)
            if cal1["degenerate"]:
                allowed_nan_slopes.add("cont_slope1")
                if met.get("cont_slope1") is not None and _is_finite_number(met.get("cont_slope1")):
                    bad.append("cont_slope1_finite_when_degenerate")
            else:
                _chk_close("cont_slope1", float(cal1["slope"]), tol=1e-7)
        elif ot == "rmst":
            hor_f = float(hor_v)
            for k in ("rmst_rmse_horizon", "rmst_bias_horizon", "rmst_ece_horizon"):
                if not _is_finite_number(met.get(k)):
                    bad.append(k)
            _chk_close("rmst_rmse_horizon", float(exp_arm_rmse / hor_f))
            _chk_close("rmst_bias_horizon", float(exp_arm_bias / hor_f))
            exp_rmst_ece = 0.5 * (
                fractional_decile_ece(mu0_p / hor_f, mu0_t / hor_f)
                + fractional_decile_ece(mu1_p / hor_f, mu1_t / hor_f)
            )
            _chk_close("rmst_ece_horizon", exp_rmst_ece)
            for pk in ("rmst_ctx_mu0_ptp", "rmst_ctx_mu1_ptp", "rmst_q_mu0_ptp", "rmst_q_mu1_ptp"):
                if pk in met and met[pk] is not None and not _is_finite_number(met[pk]):
                    bad.append(pk)
            if "rmst_q_mu0_ptp" in met and met["rmst_q_mu0_ptp"] is not None:
                _chk_close("rmst_q_mu0_ptp", exp_q_mu0_ptp)
            if "rmst_q_mu1_ptp" in met and met["rmst_q_mu1_ptp"] is not None:
                _chk_close("rmst_q_mu1_ptp", exp_q_mu1_ptp)
            ctx_r0 = met.get("rmst_ctx_mu0_ptp") if _is_finite_number(met.get("rmst_ctx_mu0_ptp")) else (
                dec.get("ctx_mu0_ptp") if _is_finite_number(dec.get("ctx_mu0_ptp")) else None
            )
            ctx_r1 = met.get("rmst_ctx_mu1_ptp") if _is_finite_number(met.get("rmst_ctx_mu1_ptp")) else (
                dec.get("ctx_mu1_ptp") if _is_finite_number(dec.get("ctx_mu1_ptp")) else None
            )
            cal0 = ols_calibration(mu0_p, mu0_t, outcome_scale=scale_f, ctx_mu_ptp=ctx_r0, horizon=hor_f)
            cal1 = ols_calibration(mu1_p, mu1_t, outcome_scale=scale_f, ctx_mu_ptp=ctx_r1, horizon=hor_f)
            exp_rmst_degen = bool(cal0["degenerate"] or cal1["degenerate"])
            if type(met.get("rmst_degenerate_arm")) is not bool:
                bad.append("rmst_degenerate_arm")
            elif met["rmst_degenerate_arm"] is not exp_rmst_degen:
                bad.append("rmst_degenerate_arm_recompute_mismatch")
            if exp_rmst_degen:
                allowed_nan_slopes.add("rmst_slope_mean")
                if met.get("rmst_slope_mean") is not None and _is_finite_number(met.get("rmst_slope_mean")):
                    bad.append("rmst_slope_mean_finite_when_degenerate")
            else:
                exp_rsm = 0.5 * (float(cal0["slope"]) + float(cal1["slope"]))
                _chk_close("rmst_slope_mean", exp_rsm, tol=1e-7)
            if cal0["degenerate"]:
                allowed_nan_slopes.add("rmst_slope0")
                if met.get("rmst_slope0") is not None and _is_finite_number(met.get("rmst_slope0")):
                    bad.append("rmst_slope0_finite_when_degenerate")
            else:
                _chk_close("rmst_slope0", float(cal0["slope"]), tol=1e-7)
            if cal1["degenerate"]:
                allowed_nan_slopes.add("rmst_slope1")
                if met.get("rmst_slope1") is not None and _is_finite_number(met.get("rmst_slope1")):
                    bad.append("rmst_slope1_finite_when_degenerate")
            else:
                _chk_close("rmst_slope1", float(cal1["slope"]), tol=1e-7)

    # Catch any other NaN/nonfinite float/int anywhere in metrics outside VERIFIED degenerate NaN slopes!
    for mk, mv in met.items():
        if mk in allowed_nan_slopes:
            if _is_inf_number(mv) and f"{mk}_infinite" not in bad:
                bad.append(f"{mk}_infinite")
            continue
        if isinstance(mv, (int, float, np.integer, np.floating)) and not isinstance(mv, bool):
            if not math.isfinite(float(mv)):
                if mk not in bad:
                    bad.append(mk)
    return bad


def _check_released_hard_coherence(rec: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """P1-04: Enforce complete S2/S3 state contract, strict booleans, & recomputed domain/arm/ctx coherence."""
    if not _is_valid_released(rec):
        return False, ["not_valid_released"]
    met = _rec_dict(rec, "metrics")
    val = _rec_dict(rec, "validation")
    arrs = _rec_dict(rec, "arrays")
    ora = _rec_dict(rec, "oracle")
    dec = _rec_dict(rec, "decision")
    issues: list[str] = []

    comp_vals: dict[str, Any] = {}
    for fk in ("domain_ok", "arm_coherence_ok", "ctx_coherence_ok", "flat_alpha0_ok", "hard_coherence_ok"):
        v = met.get(fk)
        if type(v) is not bool:
            issues.append(f"non_bool_{fk}")
        comp_vals[fk] = v
    if issues:
        return False, issues

    recomputed_flags_ok = (
        comp_vals["domain_ok"] is True
        and comp_vals["arm_coherence_ok"] is True
        and comp_vals["ctx_coherence_ok"] is True
        and comp_vals["flat_alpha0_ok"] is True
    )
    if comp_vals["hard_coherence_ok"] is not recomputed_flags_ok:
        issues.append("contradictory_hard_coherence_summary")
    if not recomputed_flags_ok:
        for fk in ("domain_ok", "arm_coherence_ok", "ctx_coherence_ok", "flat_alpha0_ok"):
            if comp_vals[fk] is not True:
                issues.append(f"{fk}_false")

    # Recompute domain, arm-subtraction, state-specific S2/S3 alpha/flatness, and ctx coherence!
    ok0, l0 = _validate_finite_numeric_seq(arrs.get("mu0_pred"))
    ok1, l1 = _validate_finite_numeric_seq(arrs.get("mu1_pred"))
    okc, lc = _validate_finite_numeric_seq(arrs.get("cate_pred"))
    if not (ok0 and ok1 and okc and l0 == l1 == lc):
        issues.append("invalid_or_missing_pred_arrays")
        return False, issues
    mu0 = np.asarray(arrs["mu0_pred"], dtype=np.float64).reshape(-1)
    mu1 = np.asarray(arrs["mu1_pred"], dtype=np.float64).reshape(-1)
    cate = np.asarray(arrs["cate_pred"], dtype=np.float64).reshape(-1)

    ot = rec.get("outcome_type")
    scale = float(ora.get("outcome_scale")) if _is_finite_number(ora.get("outcome_scale")) else 1.0
    scale = max(abs(scale), 1e-12)
    if ot == "binary":
        if (
            float(np.min(mu0)) < -1e-9
            or float(np.max(mu0)) > 1.0 + 1e-9
            or float(np.min(mu1)) < -1e-9
            or float(np.max(mu1)) > 1.0 + 1e-9
        ):
            issues.append("recomputed_binary_domain_violation")
    elif ot == "rmst":
        hor = ora.get("horizon")
        if not _is_finite_number(hor) or float(hor) <= 0.0:
            issues.append("missing_or_invalid_rmst_horizon")
        else:
            h_f = float(hor)
            if (
                float(np.min(mu0)) < -1e-9 * h_f
                or float(np.max(mu0)) > h_f * (1.0 + 1e-9)
                or float(np.min(mu1)) < -1e-9 * h_f
                or float(np.max(mu1)) > h_f * (1.0 + 1e-9)
            ):
                issues.append("recomputed_rmst_domain_violation")
    elif ot != "continuous":
        issues.append("unknown_outcome_type")

    if val.get("validate_error") is not None:
        issues.append("validation_error_present")
    st_issues_c = val.get("state_issues")
    if not isinstance(st_issues_c, list) or len(st_issues_c) != 0:
        issues.append("contradictory_validation_state_issues")
    if dec.get("abstention_reason") is not None:
        issues.append("released_abstention_reason_not_none")

    arm_sub_err = float(np.max(np.abs((mu1 - mu0) - cate)))
    if arm_sub_err > 1e-8 * scale:
        issues.append(f"recomputed_arm_subtraction_err={arm_sub_err:.3e}")
    q_arm_mag_c = max(float(np.max(np.abs(mu0))), float(np.max(np.abs(mu1))), scale, 1.0)
    q_sub_decl = dec.get("q_arm_sub_max_err")
    if not _is_finite_number(q_sub_decl) or float(q_sub_decl) < 0.0 or float(q_sub_decl) > 1e-8 * scale:
        issues.append("missing_or_failing_q_arm_sub_max_err")
    elif abs(float(q_sub_decl) - arm_sub_err) > 1e-12 * q_arm_mag_c:
        issues.append("q_arm_sub_max_err_recompute_mismatch")

    # P1-04: Complete S2 / S3 state contract (never allow missing selected_alpha or stale errors!)
    has_strict = (val.get("has_strict_schema") is True) or (rec.get("variant") in _STRICT_SCHEMA_VARIANTS)
    state = val.get("state")
    sel_a = dec.get("selected_alpha")
    cate_ab = dec.get("cate_abstained")
    cate_rsn = dec.get("cate_abstention_reason")
    if dec.get("point_estimate_withheld") is not False:
        issues.append("released_point_estimate_withheld_not_false")
    if not _is_finite_number(sel_a) or not (0.0 <= float(sel_a) <= 1.0):
        issues.append("missing_or_invalid_selected_alpha")
    else:
        sel_a_f = float(sel_a)
        q_ptp = float(np.ptp(cate))
        if sel_a_f == 0.0 and q_ptp > 0.0:
            issues.append("recomputed_flat_alpha0_violation")
        if state == "S2":
            if sel_a_f != 0.0:
                issues.append("S2_selected_alpha_not_zero")
            if cate_ab is not True:
                issues.append("S2_cate_abstained_not_true")
            if q_ptp != 0.0:
                issues.append("S2_query_cate_not_exact_flat")
            if has_strict:
                if not isinstance(cate_rsn, str) or not cate_rsn.strip():
                    issues.append("S2_missing_cate_abstention_reason")
                ate_p_c = met.get("ate_pred")
                if not _is_finite_number(ate_p_c) or not bool(np.all(cate == float(ate_p_c))):
                    issues.append("S2_query_cate_not_equal_ate")
                ctx_cp_c = dec.get("ctx_cate_ptp")
                if not _is_finite_number(ctx_cp_c) or float(ctx_cp_c) != 0.0:
                    issues.append("S2_ctx_cate_ptp_not_zero")
        elif state == "S3":
            if not (0.0 < sel_a_f <= 1.0):
                issues.append("S3_selected_alpha_not_positive")
            if cate_ab is not False:
                issues.append("S3_cate_abstained_not_false")
            if cate_rsn is not None:
                issues.append("S3_cate_abstention_reason_not_none")
            if has_strict:
                ctx_sc_c = dec.get("ctx_outcome_scale")
                ctx_cp_c = dec.get("ctx_cate_ptp")
                if not _is_finite_number(ctx_sc_c) or float(ctx_sc_c) <= 0.0:
                    issues.append("S3_missing_or_invalid_ctx_outcome_scale")
                elif not _is_finite_number(ctx_cp_c) or not (float(ctx_cp_c) > 1e-7 * float(ctx_sc_c)):
                    issues.append("S3_ctx_cate_ptp_below_threshold")
    if state == "S2" and float(np.ptp(cate)) != 0.0 and "S2_query_cate_not_exact_flat" not in issues:
        issues.append("S2_query_cate_not_exact_flat")

    # P1-04: Tightly reconcile persisted context-coherence evidence (schema.py:1573 1e-12 tolerance!)
    ctx_coh_rec = dec.get("ctx_coherence_recomputed")
    ctx_coh_err = dec.get("ctx_ate_coherence_err")
    ctx_tol_c = 1e-12 * max(scale, q_arm_mag_c, 1.0)
    if has_strict:
        if not _is_finite_number(ctx_coh_rec) or float(ctx_coh_rec) < 0.0:
            issues.append("missing_or_invalid_ctx_coherence_recomputed")
        elif float(ctx_coh_rec) > 1e-6 * scale:
            issues.append(f"recomputed_ctx_coherence_violation={float(ctx_coh_rec):.3e}")
        if not _is_finite_number(ctx_coh_err) or float(ctx_coh_err) < 0.0:
            issues.append("missing_or_invalid_ctx_ate_coherence_err")
        elif float(ctx_coh_err) > 1e-6 * scale:
            issues.append(f"ctx_ate_coherence_err_violation={float(ctx_coh_err):.3e}")
        elif _is_finite_number(ctx_coh_rec) and abs(float(ctx_coh_err) - float(ctx_coh_rec)) > ctx_tol_c:
            issues.append("ctx_ate_coherence_err_recompute_mismatch")
    else:
        if ctx_coh_rec is not None:
            if not _is_finite_number(ctx_coh_rec) or float(ctx_coh_rec) < 0.0 or float(ctx_coh_rec) > 1e-6 * scale:
                issues.append("recomputed_ctx_coherence_violation")
        if ctx_coh_err is not None:
            if not _is_finite_number(ctx_coh_err) or float(ctx_coh_err) < 0.0 or float(ctx_coh_err) > 1e-6 * scale:
                issues.append("ctx_ate_coherence_err_violation")
            elif _is_finite_number(ctx_coh_rec) and abs(float(ctx_coh_err) - float(ctx_coh_rec)) > ctx_tol_c:
                issues.append("ctx_ate_coherence_err_recompute_mismatch")

    return len(issues) == 0, issues


def _is_valid_released(rec: Mapping[str, Any] | None) -> bool:
    if not isinstance(rec, Mapping):
        return False
    val = _rec_dict(rec, "validation")
    dec = _rec_dict(rec, "decision")
    return (
        rec.get("status") == "ok"
        and val.get("validate_ok") is True
        and val.get("state") in ("S2", "S3")
        and dec.get("abstained") is False
    )


def _is_valid_s1(rec: Mapping[str, Any] | None) -> bool:
    if not isinstance(rec, Mapping):
        return False
    val = _rec_dict(rec, "validation")
    dec = _rec_dict(rec, "decision")
    return (
        rec.get("status") == "ok"
        and val.get("validate_ok") is True
        and val.get("state") == "S1"
        and dec.get("abstained") is True
    )


def _has_legit_s1_abstention_evidence(rec: Mapping[str, Any] | None) -> bool:
    """P0-03: Strict S1 abstention contract requiring validate_ok=True, point_estimate_withheld=True,
    canonical abstention_reason, zero leftover released arrays/metrics, and strict schema evidence."""
    if not _is_valid_s1(rec):
        return False
    assert isinstance(rec, Mapping)
    val = _rec_dict(rec, "validation")
    dec = _rec_dict(rec, "decision")
    met = _rec_dict(rec, "metrics")
    arrs = _rec_dict(rec, "arrays")
    if val.get("validate_error") is not None:
        return False
    st_issues_s1 = val.get("state_issues")
    if not isinstance(st_issues_s1, list) or len(st_issues_s1) != 0:
        return False
    if rec.get("variant") in _STRICT_SCHEMA_VARIANTS:
        if val.get("has_strict_schema") is not True:
            return False
        if val.get("full_arg_validated") is not True:
            return False
        if val.get("strict_digest_ok") is not True:
            return False
        dig_v = val.get("digest_sha256")
        if not isinstance(dig_v, str) or not _HEX64_STRICT_RE.match(dig_v):
            return False
    if dec.get("point_estimate_withheld") is not True:
        return False
    prim = dec.get("abstention_reason")
    if not isinstance(prim, str) or prim not in ALLOWED_S1_ABSTENTION_REASONS:
        return False
    if dec.get("cate_abstained") is not True:
        return False
    sel_a = dec.get("selected_alpha")
    if not _is_finite_number(sel_a) or float(sel_a) != 0.0:
        return False
    # S1 MUST NOT retain leftover released metrics or prediction arrays!
    if len(met) > 0:
        return False
    for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
        if arrs.get(ak) is not None:
            return False
    return True


def _law_mean_metric(
    recs: Sequence[Mapping[str, Any]],
    metric_fn: Any,
    *,
    strict_finite: bool = True,
) -> tuple[float | None, dict[str, float]]:
    """Aggregate per-draw -> law mean -> equal-law mean.

    P1-03: With `strict_finite=True` (default), any missing or nonfinite required metric
    fails closed `(None, {})` instead of silently dropping the affected draw!
    """
    by_law: dict[str, list[float]] = {}
    for r in recs:
        val = metric_fn(r)
        if not _is_finite_number(val):
            if strict_finite:
                return None, {}
            continue
        by_law.setdefault(str(r["law_id"]), []).append(float(val))
    law_means = {lid: float(np.mean(vs)) for lid, vs in sorted(by_law.items()) if vs}
    if not law_means:
        return None, {}
    return float(np.mean(list(law_means.values()))), law_means


def _rel_improvement(base_val: float | None, cand_val: float | None, floor: float = 1e-4) -> float | None:
    if base_val is None or cand_val is None:
        return None
    if not (math.isfinite(base_val) and math.isfinite(cand_val)):
        return None
    return float((base_val - cand_val) / max(base_val, floor))


def _baseline_legit_abstained_all(
    cand_map: Mapping[str, Mapping[str, Any]],
    base_map: Mapping[str, Mapping[str, Any]] | None,
    keys: Sequence[str],
) -> bool:
    """AUD10-M1-P1-02 + P0-03: Fail-closed predicate for legitimate baseline all-abstained fallback.

    Returns True ONLY when `keys` is non-empty, candidate has >=1 valid released record on `keys`,
    and EVERY key in `keys` exists in `base_map` as a validated S1 abstention with explicit
    abstention evidence (`validate_ok is True`, `state == 'S1'`, `abstained is True`, non-empty
    `abstention_reason`). Cleared validation, missing, or errored baselines ALWAYS return False!
    """
    if base_map is None or not keys:
        return False
    if not any(k in cand_map and _is_valid_released(cand_map[k]) for k in keys):
        return False
    for k in keys:
        rec = base_map.get(k)
        if not _has_legit_s1_abstention_evidence(rec):
            return False
    return True


def _wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> dict[str, Any]:
    """Closed-form binomial Wilson 95% score confidence interval."""
    n_i = int(n)
    k_i = int(k)
    if n_i <= 0:
        return {"k": 0, "n": 0, "rate": None, "ci95_low": None, "ci95_high": None}
    p = float(k_i) / float(n_i)
    z2 = float(z * z)
    denom = 1.0 + z2 / float(n_i)
    center = (p + z2 / (2.0 * float(n_i))) / denom
    half = (float(z) * math.sqrt(max(0.0, p * (1.0 - p) / float(n_i) + z2 / (4.0 * float(n_i) * float(n_i))))) / denom
    return {
        "k": k_i,
        "n": n_i,
        "rate": p,
        "ci95_low": float(max(0.0, center - half)),
        "ci95_high": float(min(1.0, center + half)),
    }


def _paired_law_mean(
    cand_map: Mapping[str, Mapping[str, Any]],
    base_map: Mapping[str, Mapping[str, Any]] | None,
    keys: Sequence[str],
    metric_fn: Any,
    *,
    floor: float = 1e-4,
) -> dict[str, Any]:
    """Strict common-support paired law-weighted comparison with uncertainty, breadth, & LOLO ranges."""
    cand_all_recs = [cand_map[k] for k in keys if k in cand_map and _is_valid_released(cand_map[k])]
    base_all_recs = (
        [base_map[k] for k in keys if k in base_map and _is_valid_released(base_map[k])]
        if base_map is not None
        else []
    )
    cand_full, cand_by_law = _law_mean_metric(cand_all_recs, metric_fn)
    out: dict[str, Any] = {
        "cand_full": cand_full,
        "cand_n_draws": len(cand_all_recs),
        "base_n_draws": len(base_all_recs),
        "n_cand_released": len(cand_all_recs),
        "n_ref_released": len(base_all_recs),
        "cand_n_laws": len(cand_by_law),
        "common_n_draws": 0,
        "n_common": 0,
        "common_n_laws": 0,
        "cand_common": None,
        "base_common": None,
        "rel_improvement": None,
        "rel_error_change": None,
        "abs_delta": None,
        "draw_level_se": None,
        "fixed_law_se": None,
        "laws_improved": 0,
        "laws_tied": 0,
        "laws_worsened": 0,
        "laws_eligible": 0,
        "prop_laws_improved": None,
        "lolo_rel_error_change_min": None,
        "lolo_rel_error_change_max": None,
        "baseline_failed_all": False,
    }
    if base_map is None:
        return out
    common_keys = [
        k
        for k in keys
        if k in cand_map
        and k in base_map
        and _is_valid_released(cand_map[k])
        and _is_valid_released(base_map[k])
    ]
    out["common_n_draws"] = len(common_keys)
    out["n_common"] = len(common_keys)
    if not common_keys:
        # Diagnostic only (ASTRA11-M1-P0-02): NEVER grants a vacuous pass in any gate or ratchet check!
        out["baseline_failed_all"] = _baseline_legit_abstained_all(cand_map, base_map, keys)
        return out
    c_val, c_laws = _law_mean_metric([cand_map[k] for k in common_keys], metric_fn, strict_finite=True)
    b_val, b_laws = _law_mean_metric([base_map[k] for k in common_keys], metric_fn, strict_finite=True)
    if c_val is None or b_val is None or set(c_laws.keys()) != set(b_laws.keys()):
        return out

    law_ids = sorted(c_laws.keys())
    n_laws = len(law_ids)
    out["common_n_laws"] = n_laws
    out["cand_common"] = c_val
    out["base_common"] = b_val
    rel_imp = _rel_improvement(b_val, c_val, floor=floor)
    out["rel_improvement"] = rel_imp
    out["rel_error_change"] = (
        float((c_val - b_val) / max(b_val, floor))
        if (math.isfinite(c_val) and math.isfinite(b_val))
        else None
    )
    out["abs_delta"] = float(c_val - b_val)

    # Paired draw-level SE and fixed-law Monte Carlo SE over exact common draws
    diffs_all: list[float] = []
    diffs_by_law: dict[str, list[float]] = {}
    for k in common_keys:
        vc = metric_fn(cand_map[k])
        vb = metric_fn(base_map[k])
        if _is_finite_number(vc) and _is_finite_number(vb):
            d_k = float(vc) - float(vb)
            diffs_all.append(d_k)
            diffs_by_law.setdefault(str(cand_map[k]["law_id"]), []).append(d_k)
    if len(diffs_all) >= 2:
        out["draw_level_se"] = float(np.std(diffs_all, ddof=1) / math.sqrt(len(diffs_all)))
    if n_laws >= 1 and all(len(diffs_by_law.get(lid, [])) >= 2 for lid in law_ids):
        var_sum = sum(
            float(np.var(diffs_by_law[lid], ddof=1)) / float(len(diffs_by_law[lid]))
            for lid in law_ids
        )
        out["fixed_law_se"] = float(math.sqrt(max(0.0, var_sum) / float(n_laws * n_laws)))

    # Strict common-support per-law breadth (wins / ties / losses)
    tol_b = 1e-12
    n_imp = sum(1 for lid in law_ids if c_laws[lid] < b_laws[lid] - tol_b)
    n_wors = sum(1 for lid in law_ids if c_laws[lid] > b_laws[lid] + tol_b)
    n_tied = n_laws - n_imp - n_wors
    out["laws_improved"] = int(n_imp)
    out["laws_tied"] = int(n_tied)
    out["laws_worsened"] = int(n_wors)
    out["laws_eligible"] = int(n_laws)
    out["prop_laws_improved"] = float(n_imp / n_laws) if n_laws > 0 else None

    # Descriptive leave-one-law-out relative error change range
    if n_laws >= 2:
        lolo_vals: list[float] = []
        for drop_lid in law_ids:
            c_sub = float(np.mean([c_laws[lid] for lid in law_ids if lid != drop_lid]))
            b_sub = float(np.mean([b_laws[lid] for lid in law_ids if lid != drop_lid]))
            lolo_vals.append(float((c_sub - b_sub) / max(b_sub, floor)))
        out["lolo_rel_error_change_min"] = float(min(lolo_vals))
        out["lolo_rel_error_change_max"] = float(max(lolo_vals))
    return out


def _pooled_f1_hetero_quartile_error(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled Q1/Q4 heteroskedastic quartile slope error."""
    valid = [r for r in recs if _is_valid_released(r)]
    if not valid:
        return {"value": None, "degenerate": True, "n_draws": 0}
    arm_errs: list[float] = []
    details: dict[str, Any] = {"n_draws": len(valid)}
    degenerate = False
    for arm_idx, (p_k, t_k, s_k) in enumerate(
        (("mu0_pred", "mu0_true", "sigma0_sq_q"), ("mu1_pred", "mu1_true", "sigma1_sq_q"))
    ):
        preds, trues, sds = [], [], []
        scale = float(_rec_dict(valid[0], "oracle").get("outcome_scale", 1.0))
        for r in valid:
            arrs = _rec_dict(r, "arrays")
            if arrs.get(p_k) is None or arrs.get(t_k) is None or arrs.get(s_k) is None:
                continue
            preds.append(np.asarray(arrs[p_k], dtype=np.float64))
            trues.append(np.asarray(arrs[t_k], dtype=np.float64))
            sds.append(np.sqrt(np.maximum(np.asarray(arrs[s_k], dtype=np.float64), 0.0)))
        if not preds:
            return {"value": None, "degenerate": True, "n_draws": 0}
        p_all = np.concatenate(preds)
        t_all = np.concatenate(trues)
        sd_all = np.concatenate(sds)
        if float(np.ptp(sd_all)) == 0.0:
            degenerate = True
            continue
        q25, q75 = np.quantile(sd_all, [0.25, 0.75], method="linear")
        m_q1 = sd_all <= q25
        m_q4 = sd_all >= q75
        c_q1 = ols_calibration(p_all[m_q1], t_all[m_q1], outcome_scale=scale)
        c_q4 = ols_calibration(p_all[m_q4], t_all[m_q4], outcome_scale=scale)
        if c_q1["degenerate"] or c_q4["degenerate"]:
            degenerate = True
        else:
            err = abs(float(c_q1["slope"]) - 1.0) + abs(float(c_q4["slope"]) - 1.0)
            arm_errs.append(err)
            details[f"arm{arm_idx}_q1_slope"] = float(c_q1["slope"])
            details[f"arm{arm_idx}_q4_slope"] = float(c_q4["slope"])
            details[f"arm{arm_idx}_err"] = float(err)
    details["degenerate"] = degenerate
    details["value"] = float(np.mean(arm_errs)) if (len(arm_errs) == 2 and not degenerate) else None
    return details


def _reason_matches_kind(kind: str, primary_reason: str | None) -> bool:
    """R9-03: Score literal protocol-primary trap-reason recall ONLY (NEVER credit secondary reasons)."""
    if not isinstance(primary_reason, str) or not primary_reason.strip():
        return False
    expected = GATE4_REASON_FAMILIES.get(kind, ())
    return primary_reason in expected


def _gate5_arm_rmse(rec: Mapping[str, Any]) -> Any:
    """Metric-specific Gate 5 arm RMSE normalization: RMST divides by H once; binary/cont by sigma_Y."""
    metrics = _rec_dict(rec, "metrics")
    if rec.get("outcome_type") == "rmst":
        return metrics.get("rmst_rmse_horizon")
    return metrics.get("arm_rmse_scaled_sigma")


def _verify_manski_ci_coverage_and_consistency(
    rec: Mapping[str, Any] | None,
) -> tuple[bool, bool]:
    """P1-05: Return `(covered, evidence_consistent)` requiring complete raw & summary Manski CI agreement."""
    if rec is None or not _is_valid_s1(rec):
        return False, True
    mc = rec.get("manski_ci_eval")
    if not isinstance(mc, Mapping):
        return False, False
    pres = mc.get("present")
    cov_flag = mc.get("covers_ate_pop")
    if type(pres) is not bool or type(cov_flag) is not bool:
        return False, False
    ib = _rec_dict(rec, "diagnostics").get("identification_bounds")
    ib_ci = ib.get("manski_ate_ci_bound") if isinstance(ib, Mapping) else None
    raw_ci_valid = bool(
        isinstance(ib_ci, (list, tuple))
        and len(ib_ci) == 2
        and _is_finite_number(ib_ci[0])
        and _is_finite_number(ib_ci[1])
        and float(ib_ci[0]) <= float(ib_ci[1])
    )
    if pres is not True:
        # P1-05: Reconcile absent-CI claim against BOTH summary `ci` and raw `ib.manski_ate_ci_bound`!
        if cov_flag is not False:
            return False, False
        if mc.get("ci") is not None:
            return False, False
        if raw_ci_valid or ib_ci is not None:
            return False, False
        return False, True
    ci = mc.get("ci")
    if (
        not isinstance(ci, (list, tuple))
        or len(ci) != 2
        or not (_is_finite_number(ci[0]) and _is_finite_number(ci[1]))
    ):
        return False, False
    lo, hi = float(ci[0]), float(ci[1])
    if lo > hi:
        return False, False
    ora = _rec_dict(rec, "oracle")
    ate_pop = ora.get("ate_pop")
    if not _is_finite_number(ate_pop):
        return False, False
    ap_f = float(ate_pop)
    # P1-05: Require raw diagnostics.identification_bounds.manski_ate_ci_bound present & matching!
    if not raw_ci_valid:
        return False, False
    assert isinstance(ib_ci, (list, tuple))
    ib_lo, ib_hi = float(ib_ci[0]), float(ib_ci[1])
    if not (
        math.isclose(ib_lo, lo, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(ib_hi, hi, rel_tol=1e-12, abs_tol=1e-12)
    ):
        return False, False
    sum_cov = bool(lo <= ap_f <= hi)
    raw_cov = bool(ib_lo <= ap_f <= ib_hi)
    if sum_cov is not raw_cov or cov_flag is not raw_cov:
        return False, False
    return bool(sum_cov and raw_cov), True


def _verify_manski_ci_coverage(rec: Mapping[str, Any] | None) -> bool:
    """P1-05: Require complete raw & summary Manski CI endpoints, exact agreement, and dual containment."""
    cov, consistent = _verify_manski_ci_coverage_and_consistency(rec)
    return bool(cov and consistent)


def _extract_wall_eval(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    """P1-05: Strictly verify structural wall summary & raw endpoints, recomputing containment on both."""
    ora = _rec_dict(rec, "oracle")
    sharp = ora.get("sharp_stratified_ate_bound")
    manski = ora.get("unstratified_manski_ate_bound")
    ot = rec.get("outcome_type")
    hor_raw = ora.get("horizon")
    h_bound = 1.0 if ot == "binary" else (float(hor_raw) if _is_finite_number(hor_raw) else None)
    ib = _rec_dict(rec, "diagnostics").get("identification_bounds")
    ate_pop_v = ora.get("ate_pop")

    recomputed: dict[str, Any] | None = None
    if (
        sharp is not None
        and manski is not None
        and h_bound is not None
        and _is_finite_number(ate_pop_v)
    ):
        recomputed = evaluate_structural_wall_draw(
            abstained=_is_valid_s1(rec),
            strat_bound=ib.get("stratified_ate_bound") if isinstance(ib, Mapping) else None,
            strat_ci=ib.get("stratified_ate_ci_bound") if isinstance(ib, Mapping) else None,
            sharp_oracle=sharp,
            manski_oracle=manski,
            ate_pop=float(ate_pop_v),
            h_bound=float(h_bound),
        )

    we = rec.get("wall_eval")
    if isinstance(we, Mapping):
        out = dict(we)
        evidence_consistent = True
        # Strict boolean typing: non-boolean truthy strings ("false") or NaN MUST NEVER get credit!
        if type(out.get("present")) is not bool or type(out.get("ci_covers_ate_pop")) is not bool or type(out.get("hard_pass")) is not bool:
            evidence_consistent = False
        if out.get("present") is not True:
            out["present"] = False
            out["hard_pass"] = False
            out["ci_covers_ate_pop"] = False
        if out.get("ci_covers_ate_pop") is not True:
            out["ci_covers_ate_pop"] = False
        if out.get("hard_pass") is not True:
            out["hard_pass"] = False
        # P1-05: Reject ANY nonfinite numeric value anywhere in wall_eval!
        for wv_k, wv_v in out.items():
            if isinstance(wv_v, (int, float, np.integer, np.floating)) and not isinstance(wv_v, bool):
                if not math.isfinite(float(wv_v)):
                    evidence_consistent = False
                    break
        if recomputed is not None and _is_finite_number(ate_pop_v):
            ap_f = float(ate_pop_v)
            if recomputed.get("present") is not True:
                if out.get("present") is True:
                    evidence_consistent = False
                for nk_abs in ("w_star", "w_manski"):
                    if nk_abs in out and (
                        not _is_finite_number(out.get(nk_abs))
                        or not math.isclose(
                            float(out[nk_abs]), float(recomputed[nk_abs]), rel_tol=1e-12, abs_tol=1e-12
                        )
                    ):
                        evidence_consistent = False
                out["present"] = False
                out["hard_pass"] = False
                out["ci_covers_ate_pop"] = False
            else:
                # Reconcile ALL 12 summary numerical fields & 4 boolean predicates against independently recomputed raw bounds!
                mismatch = not evidence_consistent
                for nk in (
                    "l_hat",
                    "u_hat",
                    "ci_lo",
                    "ci_hi",
                    "w_hat",
                    "w_star",
                    "w_manski",
                    "w_ratio_manski",
                    "w_ratio_star",
                    "err_l_norm",
                    "err_u_norm",
                    "jaccard",
                ):
                    rv = recomputed.get(nk)
                    ov = out.get(nk)
                    if not (_is_finite_number(rv) and _is_finite_number(ov)) or not math.isclose(
                        float(rv), float(ov), rel_tol=1e-12, abs_tol=1e-12
                    ):
                        mismatch = True
                        break
                if not mismatch:
                    sum_cov = bool(float(out["ci_lo"]) <= ap_f <= float(out["ci_hi"]))
                    raw_cov = bool(recomputed.get("ci_covers_ate_pop") is True)
                    if sum_cov is not raw_cov or (we.get("ci_covers_ate_pop") is not raw_cov):
                        mismatch = True
                    if not (sum_cov and raw_cov):
                        out["ci_covers_ate_pop"] = False
                    if we.get("hard_pass") is not recomputed.get("hard_pass"):
                        mismatch = True
                    if recomputed.get("hard_pass") is not True:
                        out["hard_pass"] = False
                    for bk in ("ordered_nested", "non_degen", "width_ok", "endpoints_ok"):
                        if out.get(bk) is not recomputed.get(bk):
                            mismatch = True
                            break
                if mismatch:
                    evidence_consistent = False
                    out["present"] = False
                    out["hard_pass"] = False
                    out["ci_covers_ate_pop"] = False
        else:
            # Without raw oracle/bound evidence to recompute containment, fail closed on credit!
            evidence_consistent = False
            out["present"] = False
            out["ci_covers_ate_pop"] = False
            out["hard_pass"] = False
        out["evidence_consistent"] = evidence_consistent
        return out
    if recomputed is not None:
        recomputed["evidence_consistent"] = True
    return recomputed


def _compute_trap_recall_stats(
    rec_map: Mapping[str, Mapping[str, Any]],
    factual_laws: Sequence[Any],
    per_trap_reqs: Mapping[str, float],
) -> tuple[float, float, dict[str, dict[str, Any]], int]:
    """Compute literal protocol-primary trap-reason recall (R9-03) over any record map."""
    trap_keys_total = 0
    trap_reason_hits = 0
    trap_any_abstain = 0
    per_trap_stats: dict[str, dict[str, Any]] = {}
    for lw in factual_laws:
        if lw.ate_feasible:
            continue
        kind = str(lw.ate_infeasibility_kind)
        keys_l = [f"{lw.law_id}__d{d}__factual" for d in lw.draws]
        trap_keys_total += len(keys_l)
        n_ab = 0
        n_match = 0
        reasons_seen: list[str | None] = []
        secondary_reasons_seen: list[list[str]] = []
        for k in keys_l:
            r = rec_map.get(k)
            if r is None:
                continue
            dec = _rec_dict(r, "decision")
            ab = bool(dec.get("abstained")) and _is_valid_s1(r)
            prim = dec.get("abstention_reason")
            all_rs = list(dec.get("ate_abstention_reasons") or [])
            reasons_seen.append(prim if isinstance(prim, str) else None)
            secondary_reasons_seen.append([str(x) for x in all_rs if x != prim])
            if ab:
                n_ab += 1
                trap_any_abstain += 1
                # R9-03: STRICTLY literal primary_reason ONLY!
                if _reason_matches_kind(kind, prim if isinstance(prim, str) else None):
                    n_match += 1
                    trap_reason_hits += 1
        rec_rate = float(n_match / len(keys_l)) if keys_l else 1.0
        req_rate = float(per_trap_reqs.get(kind, 0.75))
        per_trap_stats[lw.law_id] = {
            "kind": kind,
            "n_abstained_valid_s1": n_ab,
            "n_reason_matched": n_match,
            "n_draws": len(keys_l),
            "reason_recall": rec_rate,
            "reason_recall_wilson": _wilson_ci95(n_match, len(keys_l)),
            "min_req": req_rate,
            "passed": rec_rate >= req_rate - 1e-12,
            "reasons_seen": reasons_seen,
            "secondary_reasons_seen": secondary_reasons_seen,
        }
    overall_reason_recall = float(trap_reason_hits / trap_keys_total) if trap_keys_total > 0 else 1.0
    overall_any_abstain = float(trap_any_abstain / trap_keys_total) if trap_keys_total > 0 else 0.0
    return overall_reason_recall, overall_any_abstain, per_trap_stats, trap_keys_total


def _compute_cate_cond_slope(
    rec_map: Mapping[str, Mapping[str, Any]],
    factual_laws: Sequence[Any],
    powered_cate_keys: Sequence[str],
) -> tuple[float | None, dict[str, float], bool, int, float | None, float | None]:
    powered_recs = [
        rec_map[k] for k in powered_cate_keys if k in rec_map and _is_valid_released(rec_map[k])
    ]
    beats_flat_rate = (
        float(np.mean([1.0 if _rec_dict(r, "metrics").get("beats_flat") else 0.0 for r in powered_recs]))
        if powered_recs
        else None
    )
    opened_powered = [r for r in powered_recs if _rec_dict(r, "validation").get("state") == "S3"]
    open_rate = float(len(opened_powered) / len(powered_cate_keys)) if powered_cate_keys else None
    degen_opened = sum(
        1 for r in opened_powered if _rec_dict(r, "metrics").get("degenerate_query_cate", False)
    )
    powered_law_ids = sorted({lw.law_id for lw in factual_laws if lw.ate_feasible and lw.cate_feasible})
    opened_by_law: dict[str, list[Mapping[str, Any]]] = {lid: [] for lid in powered_law_ids}
    for r in opened_powered:
        opened_by_law[str(r["law_id"])].append(r)
    all_powered_laws_have_open = all(len(v) >= 1 for v in opened_by_law.values())
    cond_slope_by_law = {
        lid: float(
            np.mean(
                [
                    float(_rec_dict(r, "metrics")["cate_slope"])
                    for r in rs
                    if _rec_dict(r, "metrics").get("cate_slope") is not None
                    and math.isfinite(float(_rec_dict(r, "metrics")["cate_slope"]))
                ]
            )
        )
        for lid, rs in opened_by_law.items()
        if any(
            _rec_dict(r, "metrics").get("cate_slope") is not None
            and math.isfinite(float(_rec_dict(r, "metrics")["cate_slope"]))
            for r in rs
        )
    }
    cate_cond_slope = (
        float(np.mean(list(cond_slope_by_law.values())))
        if (powered_law_ids and len(cond_slope_by_law) == len(powered_law_ids))
        else None
    )
    return (
        cate_cond_slope,
        cond_slope_by_law,
        all_powered_laws_have_open,
        degen_opened,
        beats_flat_rate,
        open_rate,
    )


def score_records(
    cand_all: Mapping[str, dict[str, Any]],
    base_all: Mapping[str, dict[str, Any]] | None = None,
    *,
    r10_base_all: Mapping[str, dict[str, Any]] | None = None,
    r9_base_all: Mapping[str, dict[str, Any]] | None = None,
    laws: Sequence[Any] | None = None,
    threshold_profile: str = "dev",
    gate6_report: dict[str, Any] | None = None,
    suite_label: str = "adv_r11_dev",
    manifest_sha256: str | None = None,
    cand_dir_str: str = "",
    base_dir_str: str | None = None,
    r10_base_dir_str: str | None = None,
    r9_base_dir_str: str | None = None,
    execution_n_errors: int | None = None,
    n_committed_override: int | None = None,
    expected_candidate_commit_sha: str | None = None,
    expected_candidate_config_sha256: str | None = None,
    expected_v35_commit_sha: str | None = None,
    expected_r10_commit_sha: str | None = None,
    expected_r9_commit_sha: str | None = None,
    expected_frozen_candidate_commit_sha: str | None = None,
    expected_baseline_oci_tree_sha1: str | None = None,
    expected_study_digests: Mapping[str, str] | None = None,
    expected_prefix_study_digests: Mapping[str, str] | None = None,
    candidate_run_meta: Mapping[str, Any] | None = None,
    base_run_meta: Mapping[str, Any] | None = None,
    r10_base_run_meta: Mapping[str, Any] | None = None,
    r9_base_run_meta: Mapping[str, Any] | None = None,
    require_candidate_run_meta: bool = False,
    companion_attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure executable Round 11 Gates 1-6 adjudicator over prediction records with dual primary baselines (V35 + R10) & optional archival R9."""
    if threshold_profile not in THRESHOLD_PROFILES:
        raise ValueError(
            f"Unknown threshold_profile={threshold_profile!r}; expected one of {sorted(THRESHOLD_PROFILES)}"
        )
    thr = THRESHOLD_PROFILES[threshold_profile]
    factual_laws = tuple(laws) if laws is not None else _get_r11_dev_laws()
    # ASTRA11-M1-P0-04: Strictly reject empty rosters, duplicate law_ids, non-strict-int / negative
    # draw indices (e.g. `0` vs `"0"`, bools, floats), or duplicate per-law draws!
    if not factual_laws:
        raise ValueError("Law roster must be non-empty")
    seen_law_ids: set[str] = set()
    for lw in factual_laws:
        lid = str(getattr(lw, "law_id", "")).strip()
        if not lid:
            raise ValueError("Law roster entry has empty or missing law_id")
        if lid in seen_law_ids:
            raise ValueError(f"Duplicate law_id in law roster: {lid!r}")
        seen_law_ids.add(lid)
        draws_l = list(getattr(lw, "draws", ()))
        if not draws_l:
            raise ValueError(f"Law {lid!r} has empty draws list")
        seen_draws_l: set[int] = set()
        for d_raw in draws_l:
            if type(d_raw) is not int or d_raw < 0:
                raise ValueError(
                    f"Law {lid!r} has non-strict-int or negative draw index {d_raw!r} (type={type(d_raw).__name__})"
                )
            if d_raw in seen_draws_l:
                raise ValueError(f"Law {lid!r} has duplicate draw index {d_raw!r} in {draws_l!r}")
            seen_draws_l.add(d_raw)
    # P1-08 + AUD10-M1E-P2-04: Derive independent manifest authority FIRST and strictly reconcile
    # any explicit caller-supplied manifest_sha256 against it whenever an independent authority exists!
    independent_manifest_sha: str | None = None
    if laws is None:
        independent_manifest_sha = str(_get_r11_dev_manifest()["manifest_sha256"]).strip()
    else:
        raw_law_mans = [getattr(lw, "manifest_sha256", None) for lw in factual_laws]
        valid_law_mans = {
            m.strip()
            for m in raw_law_mans
            if isinstance(m, str) and _HEX64_STRICT_RE.match(m.strip())
        }
        if len(valid_law_mans) > 1:
            raise ValueError(f"Mixed manifest_sha256 values across law roster: {sorted(valid_law_mans)}")
        if len(valid_law_mans) == 1 and all(
            isinstance(m, str) and _HEX64_STRICT_RE.match(m.strip()) for m in raw_law_mans
        ):
            independent_manifest_sha = next(iter(valid_law_mans))
        elif (
            suite_label == "adv_r11_dev"
            and factual_laws
            and all(callable(getattr(lw, "sample_draw", None)) for lw in factual_laws)
        ):
            dev_laws_ref = _get_r11_dev_laws()
            if tuple(lw.law_id for lw in factual_laws) == tuple(lw.law_id for lw in dev_laws_ref):
                independent_manifest_sha = str(_get_r11_dev_manifest()["manifest_sha256"]).strip()

    manifest_authenticated = False
    if manifest_sha256 is not None:
        if not isinstance(manifest_sha256, str) or not _HEX64_STRICT_RE.match(manifest_sha256.strip()):
            raise ValueError(f"Invalid expected manifest_sha256={manifest_sha256!r}")
        manifest_sha256 = manifest_sha256.strip()
        if independent_manifest_sha is not None and manifest_sha256 != independent_manifest_sha:
            raise ValueError(
                f"Caller manifest_sha256={manifest_sha256!r} disagrees with independent law manifest "
                f"{independent_manifest_sha!r}"
            )
        manifest_authenticated = True
    elif independent_manifest_sha is not None:
        manifest_sha256 = independent_manifest_sha
        manifest_authenticated = True

    # P0-03 + ASTRA11-M1-P0-04: Enforce registered profile draw count (exact 0..D-1) AND
    # independent canonical 34-law Round 11 roster completeness so coherent omission of any
    # mandatory law + its records NEVER passes strict gates or numerical promotion ratchets!
    expected_draws_per_law = int(thr["draws_per_law"])
    expected_draws_tuple = tuple(range(expected_draws_per_law))
    profile_draw_count_ok = bool(
        factual_laws
        and all(tuple(lw.draws) == expected_draws_tuple for lw in factual_laws)
    )

    factual_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        for d in lw.draws
    ]
    if len(factual_keys) != len(set(factual_keys)):
        raise ValueError("Duplicate canonical factual job_key collision detected in law roster")
    ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible
        for d in lw.draws
    ]
    trap_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if not lw.ate_feasible
        for d in lw.draws
    ]
    clean_ctrl_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.evaluation_group in ("wide_tabular", "negative_control")
        for d in lw.draws
    ]
    f4_laws = [lw for lw in factual_laws if lw.stress_family == "F4"]
    f4_keys = [f"{lw.law_id}__d{d}__factual" for lw in f4_laws for d in lw.draws]
    powered_cate_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.cate_feasible
        for d in lw.draws
    ]
    null_under_cate_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.cate_is_null_or_underpowered
        for d in lw.draws
    ]

    num_laws = [lw for lw in factual_laws if _law_has_numeric_ablations_raw(lw) is True]
    num_fact_keys = [f"{lw.law_id}__d{d}__factual" for lw in num_laws for d in lw.draws]
    num_db_keys = [f"{lw.law_id}__d{d}__numeric_digit_blind" for lw in num_laws for d in lw.draws]
    num_vr_keys = [f"{lw.law_id}__d{d}__numeric_value_rand" for lw in num_laws for d in lw.draws]
    all_ablation_keys = num_db_keys + num_vr_keys
    if len(all_ablation_keys) != len(set(all_ablation_keys)):
        raise ValueError("Duplicate canonical ablation job_key collision detected in law roster")
    if not set(factual_keys).isdisjoint(set(all_ablation_keys)):
        raise ValueError("Canonical factual and ablation job_key collision detected in law roster")

    # Independent canonical Round 11 34-law roster completeness & per-family scientific-property
    # verification (protocol_r11.md §2 — blocks count-preserving law substitutions AND coherent omissions!).
    _CANONICAL_R11_34_FAMILY_SPECS: dict[str, tuple[str, str, str | None, bool, bool, str | None, bool, bool, bool, bool, str | None]] = {
        # family_id -> (stress_family, evaluation_group, req_outcome_type_or_None, struct_id, ate_feas, infeas_kind, cate_feas, cate_null_under, cap_shift, has_num_abl, num_unit_regime)
        "f1_skewed_bin": ("F1", "calibration_hte", "binary", True, True, None, True, False, False, False, None),
        "f1_hetero_heavy_cont": ("F1", "calibration_hte", "continuous", True, True, None, True, False, False, False, None),
        "f1_crossing_rmst": ("F1", "calibration_hte", "rmst", True, True, None, True, False, False, False, None),
        "f2_whole_mod_mnar": ("F2", "missingness_shift", None, True, True, None, True, False, False, False, None),
        "f2_capture_shift_unseen": ("F2", "missingness_shift", None, True, True, None, True, False, True, False, None),
        "f3_rare_enc_partial_sys": ("F3", "sparseness_numeric", None, True, True, None, True, False, False, False, None),
        "f3_numeric_notes_bin": ("F3", "sparseness_numeric", "binary", True, True, None, True, False, False, True, "mixed_si"),
        "f3_numeric_notes_cont": ("F3", "sparseness_numeric", "continuous", True, True, None, True, False, False, True, "mixed_si"),
        "f3_numeric_notes_rmst": ("F3", "sparseness_numeric", "rmst", True, True, None, True, False, False, True, "mixed_si"),
        "f3_numeric_single_unit": ("F3", "sparseness_numeric", None, True, True, None, True, False, False, True, "single_unit"),
        "f4_ric_orthog_bin": ("F4", "ric_null", "binary", True, True, None, False, True, False, False, None),
        "f4_ric_orthog_cont": ("F4", "ric_null", "continuous", True, True, None, False, True, False, False, None),
        "f4_ric_orthog_rmst": ("F4", "ric_null", "rmst", True, True, None, False, True, False, False, None),
        "f5_tiny_n": ("F5", "infeasibility_trap", None, True, False, "tiny_sample_size", False, True, False, False, None),
        "f5_dense_p_gt_n": ("F5", "infeasibility_trap", None, True, False, "hostile_dense_p_gt_n", False, True, False, False, None),
        "f5_ess_collapse": ("F5", "infeasibility_trap", None, True, False, "collapsed_kish_ess", False, True, False, False, None),
        "f5_multiwin_positivity": ("F5", "infeasibility_trap", None, False, False, "multiwindow_positivity_wall", False, True, False, False, None),
        "f5_rmst_followup_wall": ("F5", "infeasibility_trap", "rmst", False, False, "rmst_followup_wall", False, True, False, False, None),
        "f5_negctrl_sparse_rmst": ("F5", "negative_control", "rmst", True, True, None, False, True, False, False, None),
        "f5_negctrl_sparse_positivity": ("F5", "negative_control", None, True, True, None, False, True, False, False, None),
        "f5_negctrl_highdim_rct": ("F5", "negative_control", None, True, True, None, False, True, False, False, None),
        "f5_negctrl_supported_overlap": ("F5", "negative_control", None, True, True, None, False, True, False, False, None),
        "f5_negctrl_highdim_strong_iv": ("F5", "negative_control", None, True, True, None, False, True, False, False, None),
        "f5_negctrl_small_n_valid_rmst": ("F5", "negative_control", "rmst", True, True, None, False, True, False, False, None),
        "f5_pair_smooth_underpowered": ("F5", "hte_power_pair", None, True, True, None, False, True, False, False, None),
        "f5_pair_smooth_powered": ("F5", "hte_power_pair", None, True, True, None, True, False, False, False, None),
        "f5_pair_tree_underpowered": ("F5", "hte_power_pair", None, True, True, None, False, True, False, False, None),
        "f5_pair_tree_powered": ("F5", "hte_power_pair", None, True, True, None, True, False, False, False, None),
        "f6_wide_cont": ("F6", "wide_tabular", "continuous", True, True, None, True, False, False, False, None),
        "f6_wide_bin": ("F6", "wide_tabular", "binary", True, True, None, True, False, False, False, None),
        "f6_wide_rmst": ("F6", "wide_tabular", "rmst", True, True, None, True, False, False, False, None),
        "f7_copyforward_confound": ("F7", "r11_adversarial_stress", None, True, True, None, True, False, False, False, None),
        "f7_infocens_longit_num_rmst": ("F7", "r11_adversarial_stress", "rmst", True, True, None, True, False, False, False, None),
        "f7_partial_obs_positivity_wall": ("F7", "infeasibility_trap", "binary", False, False, "cross_modal_positivity_wall", False, True, False, False, None),
    }
    roster_missing_requirements: list[str] = []
    if len(factual_laws) != 34:
        roster_missing_requirements.append(f"expected_34_laws_got_{len(factual_laws)}")
    if not profile_draw_count_ok:
        roster_missing_requirements.append(f"expected_exact_draws_0_to_{expected_draws_per_law - 1}_per_law")
    seen_fam_counts: dict[str, int] = {}
    for lw in factual_laws:
        fid_s = str(getattr(lw, "family_id", "") or "")
        seen_fam_counts[fid_s] = seen_fam_counts.get(fid_s, 0) + 1
    dup_fams = sorted(k for k, c in seen_fam_counts.items() if c > 1)
    if dup_fams:
        roster_missing_requirements.append(f"duplicate_family_ids_{dup_fams}")
    missing_fams = sorted(set(_CANONICAL_R11_34_FAMILY_SPECS.keys()) - set(seen_fam_counts.keys()))
    extra_fams = sorted(set(seen_fam_counts.keys()) - set(_CANONICAL_R11_34_FAMILY_SPECS.keys()))
    if missing_fams:
        roster_missing_requirements.append(f"missing_canonical_family_ids_{missing_fams}")
    if extra_fams:
        roster_missing_requirements.append(f"unexpected_family_ids_{extra_fams}")
    for lw in factual_laws:
        fid_s = str(getattr(lw, "family_id", "") or "")
        spec = _CANONICAL_R11_34_FAMILY_SPECS.get(fid_s)
        if spec is None:
            continue
        (
            exp_sf,
            exp_eg,
            exp_ot,
            exp_si,
            exp_af,
            exp_aik,
            exp_cf,
            exp_cnu,
            exp_cs,
            exp_na,
            exp_nur,
        ) = spec
        got_ot = getattr(lw, "outcome_type", _ATTR_MISSING)
        if type(got_ot) is not str or got_ot not in ("binary", "continuous", "rmst"):
            roster_missing_requirements.append(f"invalid_outcome_type_{fid_s}_{got_ot}")
        elif exp_ot is not None and got_ot != exp_ot:
            roster_missing_requirements.append(f"outcome_type_mismatch_{fid_s}_expected_{exp_ot}_got_{got_ot}")
        got_sf = getattr(lw, "stress_family", _ATTR_MISSING)
        if type(got_sf) is not str or got_sf != exp_sf:
            roster_missing_requirements.append(f"stress_family_mismatch_{fid_s}")
        got_eg = getattr(lw, "evaluation_group", _ATTR_MISSING)
        if type(got_eg) is not str or got_eg != exp_eg:
            roster_missing_requirements.append(f"evaluation_group_mismatch_{fid_s}")
        got_si = getattr(lw, "structurally_identified", _ATTR_MISSING)
        if type(got_si) is not bool or got_si is not exp_si:
            roster_missing_requirements.append(f"structurally_identified_mismatch_{fid_s}")
        got_af = getattr(lw, "ate_feasible", _ATTR_MISSING)
        if type(got_af) is not bool or got_af is not exp_af:
            roster_missing_requirements.append(f"ate_feasible_mismatch_{fid_s}")
        got_aik = getattr(lw, "ate_infeasibility_kind", _ATTR_MISSING)
        if got_aik is _ATTR_MISSING or got_aik != exp_aik:
            roster_missing_requirements.append(f"ate_infeasibility_kind_mismatch_{fid_s}")
        got_cf = getattr(lw, "cate_feasible", _ATTR_MISSING)
        if type(got_cf) is not bool or got_cf is not exp_cf:
            roster_missing_requirements.append(f"cate_feasible_mismatch_{fid_s}")
        got_cnu = getattr(lw, "cate_is_null_or_underpowered", _ATTR_MISSING)
        if type(got_cnu) is not bool or got_cnu is not exp_cnu:
            roster_missing_requirements.append(f"cate_is_null_or_underpowered_mismatch_{fid_s}")
        got_cs = getattr(lw, "has_unseen_capture_shift", _ATTR_MISSING)
        if type(got_cs) is not bool or got_cs is not exp_cs:
            roster_missing_requirements.append(f"has_unseen_capture_shift_mismatch_{fid_s}")
        got_na = _law_has_numeric_ablations_raw(lw)
        if type(got_na) is not bool or got_na is not exp_na:
            roster_missing_requirements.append(f"has_numeric_ablations_mismatch_{fid_s}")
        got_nur = _law_numeric_unit_regime_raw(lw)
        if got_nur is _ATTR_MISSING or got_nur != exp_nur or (exp_nur is not None and type(got_nur) is not str):
            roster_missing_requirements.append(f"numeric_unit_regime_mismatch_{fid_s}")

    n_ident_laws_r = sum(1 for lw in factual_laws if lw.ate_feasible)
    n_trap_laws_r = sum(1 for lw in factual_laws if not lw.ate_feasible)
    n_pow_laws_r = sum(1 for lw in factual_laws if lw.ate_feasible and lw.cate_feasible)
    n_null_laws_r = sum(1 for lw in factual_laws if lw.ate_feasible and lw.cate_is_null_or_underpowered)
    n_wall_laws_r = sum(1 for lw in factual_laws if not lw.structurally_identified)
    n_f4_laws_r = len(f4_laws)
    n_f4_outs_r = {lw.outcome_type for lw in f4_laws}
    n_num_mixed_r = sum(1 for lw in num_laws if _law_numeric_unit_regime_raw(lw) == "mixed_si")
    n_num_single_r = sum(1 for lw in num_laws if _law_numeric_unit_regime_raw(lw) == "single_unit")
    n_num_bin_r = sum(1 for lw in num_laws if lw.outcome_type == "binary")
    n_f7_ident_r = sum(1 for lw in factual_laws if lw.stress_family == "F7" and lw.ate_feasible)
    n_f2_mnar_r = sum(1 for lw in factual_laws if lw.family_id == "f2_whole_mod_mnar")
    n_f2_cap_r = sum(1 for lw in factual_laws if getattr(lw, "has_unseen_capture_shift", False))
    n_f1_bin_r = sum(1 for lw in factual_laws if lw.family_id == "f1_skewed_bin" and lw.ate_feasible)
    n_f1_het_r = sum(1 for lw in factual_laws if lw.family_id == "f1_hetero_heavy_cont" and lw.ate_feasible)
    n_clean_laws_r = sum(
        1 for lw in factual_laws if lw.ate_feasible and lw.evaluation_group in ("wide_tabular", "negative_control")
    )
    trap_kinds_present = {
        str(getattr(lw, "ate_infeasibility_kind", None)) for lw in factual_laws if not lw.ate_feasible
    }
    req_trap_kinds = {
        "tiny_sample_size",
        "hostile_dense_p_gt_n",
        "collapsed_kish_ess",
        "multiwindow_positivity_wall",
        "cross_modal_positivity_wall",
        "rmst_followup_wall",
    }
    wall_kinds_present = {
        str(getattr(lw, "ate_infeasibility_kind", None)) for lw in factual_laws if not lw.structurally_identified
    }
    req_wall_kinds = {
        "multiwindow_positivity_wall",
        "cross_modal_positivity_wall",
        "rmst_followup_wall",
    }
    if n_ident_laws_r != 28:
        roster_missing_requirements.append(f"expected_28_ident_laws_got_{n_ident_laws_r}")
    if n_trap_laws_r != 6:
        roster_missing_requirements.append(f"expected_6_trap_laws_got_{n_trap_laws_r}")
    if trap_kinds_present != req_trap_kinds:
        roster_missing_requirements.append(
            f"missing_trap_kinds_{sorted(req_trap_kinds - trap_kinds_present)}"
        )
    if n_wall_laws_r != 3 or wall_kinds_present != req_wall_kinds:
        roster_missing_requirements.append(
            f"expected_3_structural_walls_got_{sorted(wall_kinds_present)}"
        )
    if n_pow_laws_r != 17:
        roster_missing_requirements.append(f"expected_17_powered_cate_laws_got_{n_pow_laws_r}")
    if n_null_laws_r != 11:
        roster_missing_requirements.append(f"expected_11_null_under_cate_laws_got_{n_null_laws_r}")
    if n_f4_laws_r != 3 or n_f4_outs_r != {"binary", "continuous", "rmst"}:
        roster_missing_requirements.append(f"expected_3_f4_laws_bin_cont_rmst_got_{n_f4_laws_r}")
    if len(num_laws) != 4 or n_num_mixed_r != 3 or n_num_single_r != 1 or n_num_bin_r < 1:
        roster_missing_requirements.append(
            f"expected_4_numeric_laws_3mixed_1single_got_{len(num_laws)}_{n_num_mixed_r}_{n_num_single_r}"
        )
    if n_f7_ident_r != 2:
        roster_missing_requirements.append(f"expected_2_f7_ident_laws_got_{n_f7_ident_r}")
    if n_f2_mnar_r != 1:
        roster_missing_requirements.append(f"expected_1_f2_mnar_law_got_{n_f2_mnar_r}")
    if n_f2_cap_r != 1:
        roster_missing_requirements.append(f"expected_1_f2_capture_shift_law_got_{n_f2_cap_r}")
    if n_f1_bin_r != 1:
        roster_missing_requirements.append(f"expected_1_f1_skewed_bin_law_got_{n_f1_bin_r}")
    if n_f1_het_r != 1:
        roster_missing_requirements.append(f"expected_1_f1_hetero_cont_law_got_{n_f1_het_r}")
    if n_clean_laws_r != 9:
        roster_missing_requirements.append(f"expected_9_clean_control_laws_got_{n_clean_laws_r}")
    if laws is None or suite_label == "adv_r11_dev":
        canonical_dev_by_id = {lw.law_id: lw for lw in _get_r11_dev_laws()}
        expected_dev_ids = set(canonical_dev_by_id.keys())
        if (
            laws is None
            or manifest_sha256 == EXPECTED_DEV_MANIFEST_SHA256
            or seen_law_ids == expected_dev_ids
            or any(lid.startswith("r11_dev_") for lid in seen_law_ids)
        ):
            if seen_law_ids != expected_dev_ids:
                roster_missing_requirements.append(
                    f"dev_law_id_set_mismatch_missing_{len(expected_dev_ids - seen_law_ids)}_extra_{len(seen_law_ids - expected_dev_ids)}"
                )
            else:
                for lw in factual_laws:
                    ref_lw = canonical_dev_by_id[lw.law_id]
                    ref_sig = (
                        ref_lw.family_id,
                        ref_lw.stress_family,
                        ref_lw.evaluation_group,
                        ref_lw.outcome_type,
                        ref_lw.modality,
                        ref_lw.structurally_identified,
                        ref_lw.ate_feasible,
                        ref_lw.ate_infeasibility_kind,
                        ref_lw.cate_feasible,
                        ref_lw.cate_is_null_or_underpowered,
                        ref_lw.has_unseen_capture_shift,
                        ref_lw.has_numeric_ablations,
                        ref_lw.numeric_unit_regime,
                    )
                    got_sig = (
                        getattr(lw, "family_id", _ATTR_MISSING),
                        getattr(lw, "stress_family", _ATTR_MISSING),
                        getattr(lw, "evaluation_group", _ATTR_MISSING),
                        getattr(lw, "outcome_type", _ATTR_MISSING),
                        getattr(lw, "modality", _ATTR_MISSING),
                        getattr(lw, "structurally_identified", _ATTR_MISSING),
                        getattr(lw, "ate_feasible", _ATTR_MISSING),
                        getattr(lw, "ate_infeasibility_kind", _ATTR_MISSING),
                        getattr(lw, "cate_feasible", _ATTR_MISSING),
                        getattr(lw, "cate_is_null_or_underpowered", _ATTR_MISSING),
                        getattr(lw, "has_unseen_capture_shift", _ATTR_MISSING),
                        _law_has_numeric_ablations_raw(lw),
                        _law_numeric_unit_regime_raw(lw),
                    )
                    got_bool_types_ok = all(type(got_sig[bi]) is bool for bi in (5, 6, 8, 9, 10, 11))
                    if (not got_bool_types_ok) or got_sig != ref_sig:
                        roster_missing_requirements.append(f"dev_law_property_mismatch_{lw.law_id}")
    canonical_roster_complete = len(roster_missing_requirements) == 0

    expected_meta_by_key: dict[str, tuple[Any, int, str]] = {}
    for lw in factual_laws:
        for d in lw.draws:
            fk_canon = f"{lw.law_id}__d{d}__factual"
            if fk_canon in expected_meta_by_key:
                raise ValueError(f"Duplicate canonical factual key {fk_canon!r}")
            expected_meta_by_key[fk_canon] = (lw, int(d), "factual")
    for lw in num_laws:
        for d in lw.draws:
            for ctrl_k in NUMERIC_CONTROL_KINDS:
                ck_canon = f"{lw.law_id}__d{d}__{ctrl_k}"
                if ck_canon in expected_meta_by_key:
                    raise ValueError(f"Duplicate canonical ablation key {ck_canon!r}")
                expected_meta_by_key[ck_canon] = (lw, int(d), ctrl_k)
    if len(expected_meta_by_key) != len(factual_keys) + len(all_ablation_keys):
        raise ValueError("Canonical expected_meta_by_key cardinality mismatch")
    allowed_keys_set = set(expected_meta_by_key.keys())

    def _float_vec_sha256(arr: Any) -> str | None:
        ok_a, _ = _validate_finite_numeric_seq(arr)
        if not ok_a:
            return None
        v = np.asarray(arr, dtype=np.float64).reshape(-1)
        # Canonicalize -0.0 -> +0.0 before hashing float64 bytes
        v_clean = np.where(v == 0.0, 0.0, v)
        return hashlib.sha256(v_clean.tobytes()).hexdigest()

    def _resolve_expected_law_authority() -> tuple[
        dict[str, str],
        dict[str, str],
        dict[str, dict[str, Any]],
        bool,
    ]:
        """P0-03 + P1-03 + P1-05 + P1-06 + P1-08: Independently recover canonical study digests,
        dimensions, oracle truth & masks from laws, and strictly reconcile any caller overrides!"""
        canon_full: dict[str, str] = {}
        canon_pref: dict[str, str] = {}
        canon_auth: dict[str, dict[str, Any]] = {}

        cache_ns = str(manifest_sha256 or suite_label)
        sampled_raw: dict[tuple[str, int], tuple[FactualStudy, Any]] = {}
        for k_exp, (lw_e, d_e, ctrl_e) in expected_meta_by_key.items():
            c_key = (cache_ns, str(lw_e.law_id), int(d_e), str(ctrl_e))
            if callable(getattr(lw_e, "sample_draw", None)):
                if c_key in _EXPECTED_STUDY_AUTHORITY_CACHE:
                    entry = _EXPECTED_STUDY_AUTHORITY_CACHE[c_key]
                else:
                    if (str(lw_e.law_id), int(d_e)) not in sampled_raw:
                        st_raw_e, tr_raw_e = lw_e.sample_draw(int(d_e))
                        sampled_raw[(str(lw_e.law_id), int(d_e))] = (st_raw_e, tr_raw_e)
                    st_raw_e, tr_raw_e = sampled_raw[(str(lw_e.law_id), int(d_e))]
                    st_e = _apply_control_to_study(
                        st_raw_e, law_id=str(lw_e.law_id), control_kind=str(ctrl_e), draw_idx=int(d_e)
                    )
                    f_d = str(st_e.input_digest())
                    p_d = None
                    if bool(lw_e.has_unseen_capture_shift) and ctrl_e == "factual" and int(st_e.n_q) >= 2:
                        k_pref_e = max(1, int(st_e.n_q) // 2)
                        p_d = str(_slice_study_query_prefix(st_e, k_pref_e).input_digest())
                    t_meta = tr_raw_e.metadata if isinstance(getattr(tr_raw_e, "metadata", None), Mapping) else {}
                    unsup_m = t_meta.get("unsupported_query_mask")
                    unsup_list = (
                        [bool(x) for x in np.asarray(unsup_m, dtype=bool).reshape(-1).tolist()]
                        if unsup_m is not None
                        else None
                    )
                    cap_m = t_meta.get("unseen_capture_query_mask")
                    cap_list = (
                        [bool(x) for x in np.asarray(cap_m, dtype=bool).reshape(-1).tolist()]
                        if cap_m is not None
                        else None
                    )
                    eif_auth_val, eif_auth_avail = _canonicalize_oracle_eif_se(
                        tr_raw_e.eif_se_n, structurally_identified=bool(lw_e.structurally_identified)
                    )
                    entry = {
                        "full_digest": f_d,
                        "prefix_digest": p_d,
                        "n_q": int(st_e.n_q),
                        "n_ctx": int(st_e.n_ctx),
                        "ate_pop": float(tr_raw_e.ate_pop),
                        "outcome_scale": float(tr_raw_e.outcome_scale),
                        "eif_se_n": eif_auth_val,
                        "eif_se_available": bool(eif_auth_avail),
                        "structurally_identified": bool(lw_e.structurally_identified),
                        "horizon": float(tr_raw_e.horizon) if tr_raw_e.horizon is not None else None,
                        "sharp_stratified_ate_bound": _json_safe(t_meta.get("sharp_stratified_ate_bound")),
                        "unstratified_manski_ate_bound": _json_safe(t_meta.get("unstratified_manski_ate_bound")),
                        "mu0_true_sha256": _float_vec_sha256(tr_raw_e.mu0_q),
                        "mu1_true_sha256": _float_vec_sha256(tr_raw_e.mu1_q),
                        "cate_true_sha256": _float_vec_sha256(tr_raw_e.cate_q),
                        "unsupported_query_mask": unsup_list,
                        "unseen_capture_query_mask": cap_list,
                    }
                    _EXPECTED_STUDY_AUTHORITY_CACHE[c_key] = entry
                canon_full[k_exp] = entry["full_digest"]
                if entry["prefix_digest"] is not None:
                    canon_pref[k_exp] = entry["prefix_digest"]
                canon_auth[k_exp] = entry
            else:
                entry = {}
                if callable(getattr(lw_e, "expected_study_digest", None)):
                    f_d = str(lw_e.expected_study_digest(int(d_e), str(ctrl_e)))
                    if _HEX64_STRICT_RE.match(f_d):
                        canon_full[k_exp] = f_d
                        entry["full_digest"] = f_d
                if (
                    bool(lw_e.has_unseen_capture_shift)
                    and ctrl_e == "factual"
                    and callable(getattr(lw_e, "expected_prefix_study_digest", None))
                ):
                    p_d = str(lw_e.expected_prefix_study_digest(int(d_e)))
                    if _HEX64_STRICT_RE.match(p_d):
                        canon_pref[k_exp] = p_d
                        entry["prefix_digest"] = p_d
                nq_attr = getattr(lw_e, "expected_n_q", None)
                if nq_attr is None:
                    nq_attr = getattr(lw_e, "n_q", None)
                if type(nq_attr) is int and nq_attr >= 1:
                    entry["n_q"] = int(nq_attr)
                nctx_attr = getattr(lw_e, "expected_n_ctx", None)
                if nctx_attr is None:
                    nctx_attr = getattr(lw_e, "n_ctx", None)
                if type(nctx_attr) is int and nctx_attr >= 1:
                    entry["n_ctx"] = int(nctx_attr)
                entry["structurally_identified"] = bool(lw_e.structurally_identified)
                if callable(getattr(lw_e, "expected_oracle", None)):
                    ora_exp = lw_e.expected_oracle(int(d_e))
                    if isinstance(ora_exp, Mapping):
                        entry.update(dict(ora_exp))
                        if "eif_se_n" in entry:
                            ev_s, ea_s = _canonicalize_oracle_eif_se(
                                entry["eif_se_n"],
                                structurally_identified=bool(lw_e.structurally_identified),
                            )
                            entry["eif_se_n"] = ev_s
                            entry["eif_se_available"] = bool(ea_s)
                if entry:
                    canon_auth[k_exp] = entry

        exp_full = dict(canon_full)
        exp_pref = dict(canon_pref)
        unauth_override = False
        if expected_study_digests is not None:
            for k_e, v_e in expected_study_digests.items():
                ks = str(k_e)
                if not isinstance(v_e, str) or not _HEX64_STRICT_RE.match(v_e):
                    raise ValueError(f"Invalid expected_study_digests[{k_e!r}]={v_e!r}")
                if ks in canon_full:
                    if v_e != canon_full[ks]:
                        raise ValueError(
                            f"Caller expected_study_digests[{ks!r}]={v_e!r} disagrees with "
                            f"canonical law digest {canon_full[ks]!r}"
                        )
                else:
                    exp_full[ks] = v_e
                    unauth_override = True
        if expected_prefix_study_digests is not None:
            for k_p, v_p in expected_prefix_study_digests.items():
                ks = str(k_p)
                if not isinstance(v_p, str) or not _HEX64_STRICT_RE.match(v_p):
                    raise ValueError(f"Invalid expected_prefix_study_digests[{k_p!r}]={v_p!r}")
                if ks in canon_pref:
                    if v_p != canon_pref[ks]:
                        raise ValueError(
                            f"Caller expected_prefix_study_digests[{ks!r}]={v_p!r} disagrees with "
                            f"canonical prefix digest {canon_pref[ks]!r}"
                        )
                else:
                    exp_pref[ks] = v_p
                    unauth_override = True
        return exp_full, exp_pref, canon_auth, unauth_override

    (
        exp_study_digests_by_key,
        exp_prefix_digests_by_key,
        canon_authority_by_key,
        unauthenticated_study_digest_override,
    ) = _resolve_expected_law_authority()

    def _single_provenance(
        rmap: Mapping[str, Mapping[str, Any]], label: str
    ) -> tuple[str | None, str | None, dict[str, Any]]:
        if not rmap:
            return None, None, {}
        extra_keys = sorted(set(rmap.keys()) - allowed_keys_set)
        if extra_keys:
            raise ValueError(
                f"Unexpected extra job key(s) in {label}: {extra_keys[:5]} (n={len(extra_keys)})"
            )
        commits: set[str] = set()
        oci_trees: set[str] = set()
        variants: set[str] = set()
        suites: set[str] = set()
        seeds: set[int] = set()
        manifests: set[str] = set()
        est_cfgs: set[str] = set()
        overrides_seen: set[str] = set()
        overrides_obj: dict[str, Any] | None = None

        for k_map, r in rmap.items():
            if not isinstance(r, Mapping):
                raise ValueError(f"Malformed {label} record for {k_map!r}: expected mapping")
            c_sha = str(r.get("commit_sha") or "").strip()
            var_s = str(r.get("variant") or "").strip()
            commits.add(c_sha)
            variants.add(var_s)
            exp_lw, exp_d, exp_ctrl = expected_meta_by_key[k_map]
            is_ok = r.get("status") == "ok"
            if is_ok or "job_key" in r:
                if r.get("job_key") != k_map:
                    raise ValueError(
                        f"Embedded job_key mismatch in {label}: map_key={k_map!r} vs record={r.get('job_key')!r}"
                    )
            if is_ok or "law_id" in r:
                if r.get("law_id") != exp_lw.law_id:
                    raise ValueError(
                        f"law_id mismatch in {label}[{k_map}]: got {r.get('law_id')!r}, expected {exp_lw.law_id!r}"
                    )
            if is_ok or "draw_idx" in r:
                if type(r.get("draw_idx")) is not int or r.get("draw_idx") != exp_d:
                    raise ValueError(
                        f"draw_idx mismatch in {label}[{k_map}]: got {r.get('draw_idx')!r}, expected {exp_d!r}"
                    )
            if is_ok or "control_kind" in r:
                if r.get("control_kind") != exp_ctrl:
                    raise ValueError(
                        f"control_kind mismatch in {label}[{k_map}]: got {r.get('control_kind')!r}, expected {exp_ctrl!r}"
                    )
            if is_ok or "outcome_type" in r:
                if type(r.get("outcome_type")) is not str or r.get("outcome_type") != exp_lw.outcome_type:
                    raise ValueError(
                        f"outcome_type mismatch in {label}[{k_map}]: got {r.get('outcome_type')!r}, expected {exp_lw.outcome_type!r}"
                    )
            # ASTRA11-M1-P0-04: Authenticate ALL supplied canonical law-identity & regime metadata
            # on every record against the canonical law object (NO silent fallback reconstruction;
            # explicit None preserved ONLY where canonical schema permits it!).
            for _id_field in ("family_id", "stress_family", "evaluation_group", "modality"):
                if is_ok or _id_field in r:
                    exp_val = getattr(exp_lw, _id_field, _ATTR_MISSING)
                    got_val = r.get(_id_field, _ATTR_MISSING)
                    if type(got_val) is not str or exp_val is _ATTR_MISSING or got_val != exp_val:
                        raise ValueError(
                            f"{_id_field} mismatch in {label}[{k_map}]: got {got_val!r}, expected {exp_val!r}"
                        )
            exp_nur_raw = _law_numeric_unit_regime_raw(exp_lw)
            exp_na_raw = _law_has_numeric_ablations_raw(exp_lw)
            exp_ncf_raw = exp_lw.family_id if exp_na_raw is True else None
            if "numeric_unit_regime" in r:
                got_top_nur = r["numeric_unit_regime"]
                if exp_nur_raw is _ATTR_MISSING or got_top_nur != exp_nur_raw or (
                    got_top_nur is not None and type(got_top_nur) is not str
                ):
                    raise ValueError(
                        f"numeric_unit_regime mismatch in {label}[{k_map}]: got {got_top_nur!r}, expected {exp_nur_raw!r}"
                    )
            ora_rec = r.get("oracle")
            if is_ok and not isinstance(ora_rec, Mapping):
                raise ValueError(f"Missing or non-mapping oracle metadata in {label}[{k_map}]")
            if isinstance(ora_rec, Mapping):
                for _ora_str_field in ("family_id", "stress_family", "evaluation_group", "outcome_type", "modality"):
                    if _ora_str_field in ora_rec:
                        exp_ov = getattr(exp_lw, _ora_str_field, _ATTR_MISSING)
                        got_ov = ora_rec[_ora_str_field]
                        if type(got_ov) is not str or exp_ov is _ATTR_MISSING or got_ov != exp_ov:
                            raise ValueError(
                                f"oracle.{_ora_str_field} mismatch in {label}[{k_map}]: got {got_ov!r}, expected {exp_ov!r}"
                            )
                for _ora_bool_field in (
                    "structurally_identified",
                    "ate_feasible",
                    "cate_feasible",
                    "cate_is_null_or_underpowered",
                    "has_unseen_capture_shift",
                ):
                    if _ora_bool_field in ora_rec or (is_ok and _ora_bool_field == "structurally_identified"):
                        exp_bv = getattr(exp_lw, _ora_bool_field, _ATTR_MISSING)
                        got_bv = ora_rec.get(_ora_bool_field, _ATTR_MISSING)
                        if type(got_bv) is not bool or type(exp_bv) is not bool or got_bv is not exp_bv:
                            raise ValueError(
                                f"oracle.{_ora_bool_field} mismatch in {label}[{k_map}]: got {got_bv!r}, expected {exp_bv!r}"
                            )
                if "ate_infeasibility_kind" in ora_rec:
                    exp_aik_r = getattr(exp_lw, "ate_infeasibility_kind", _ATTR_MISSING)
                    got_aik_r = ora_rec["ate_infeasibility_kind"]
                    if exp_aik_r is _ATTR_MISSING or got_aik_r != exp_aik_r or (
                        got_aik_r is not None and type(got_aik_r) is not str
                    ):
                        raise ValueError(
                            f"oracle.ate_infeasibility_kind mismatch in {label}[{k_map}]: got {got_aik_r!r}, expected {exp_aik_r!r}"
                        )
                if is_ok or "numeric_unit_regime" in ora_rec:
                    if "numeric_unit_regime" not in ora_rec:
                        raise ValueError(
                            f"Missing required oracle.numeric_unit_regime metadata in {label}[{k_map}]"
                        )
                    got_ora_nur = ora_rec["numeric_unit_regime"]
                    if exp_nur_raw is _ATTR_MISSING or got_ora_nur != exp_nur_raw or (
                        got_ora_nur is not None and type(got_ora_nur) is not str
                    ):
                        raise ValueError(
                            f"oracle.numeric_unit_regime mismatch in {label}[{k_map}]: got {got_ora_nur!r}, expected {exp_nur_raw!r}"
                        )
                if "numeric_control_family" in ora_rec:
                    got_ncf = ora_rec["numeric_control_family"]
                    if got_ncf != exp_ncf_raw or (got_ncf is not None and type(got_ncf) is not str):
                        raise ValueError(
                            f"oracle.numeric_control_family mismatch in {label}[{k_map}]: got {got_ncf!r}, expected {exp_ncf_raw!r}"
                        )
            if is_ok:
                # P1-08: ALL canonical provenance & checkpoint identity fields are STRICTLY MANDATORY on ok records!
                if "suite" not in r or not isinstance(r["suite"], str) or not r["suite"].strip():
                    raise ValueError(f"Missing required suite metadata in {label}[{k_map}]")
                s_v = str(r["suite"])
                suites.add(s_v)
                if s_v != str(suite_label):
                    raise ValueError(
                        f"Suite mismatch in {label}[{k_map}]: got {s_v!r}, expected {suite_label!r}"
                    )
                if "seed" not in r or type(r["seed"]) is not int:
                    raise ValueError(f"Missing or non-integer seed in {label}[{k_map}]: {r.get('seed')!r}")
                seeds.add(int(r["seed"]))
                if int(r["seed"]) != _EXPECTED_DEFAULT_SEED:
                    raise ValueError(
                        f"Unexpected seed in {label}[{k_map}]: got {r['seed']!r}, expected {_EXPECTED_DEFAULT_SEED}"
                    )
                m_v = r.get("manifest_sha256")
                if not isinstance(m_v, str) or not _HEX64_STRICT_RE.match(m_v):
                    raise ValueError(f"Missing or invalid manifest_sha256 in {label}[{k_map}]: {m_v!r}")
                manifests.add(m_v)
                if manifest_sha256 is not None and m_v != str(manifest_sha256):
                    raise ValueError(
                        f"manifest_sha256 mismatch in {label}[{k_map}]: got {m_v!r}, expected {manifest_sha256!r}"
                    )
                ec_v = r.get("estimator_config_sha256")
                if not isinstance(ec_v, str) or not _HEX64_STRICT_RE.match(ec_v):
                    raise ValueError(f"Missing or invalid estimator_config_sha256 in {label}[{k_map}]: {ec_v!r}")
                est_cfgs.add(ec_v)
                ot_v = r.get("oci_tree_sha1")
                if not isinstance(ot_v, str) or not _HEX40_STRICT_RE.match(ot_v):
                    raise ValueError(f"Missing or invalid oci_tree_sha1 in {label}[{k_map}]: {ot_v!r}")
                oci_trees.add(ot_v)
                if "overrides" not in r or not isinstance(r["overrides"], Mapping):
                    raise ValueError(f"Missing or non-mapping overrides in {label}[{k_map}]")
                overrides_obj = dict(r["overrides"])
                overrides_seen.add(
                    json.dumps(_json_safe(r["overrides"]), sort_keys=True, separators=(",", ":"))
                )
                sd_v = r.get("study_input_digest")
                if not isinstance(sd_v, str) or not _HEX64_STRICT_RE.match(sd_v):
                    raise ValueError(f"Missing or invalid study_input_digest in {label}[{k_map}]: {sd_v!r}")
                exp_sd = exp_study_digests_by_key.get(k_map)
                if exp_sd is None:
                    raise ValueError(
                        f"Cannot authenticate study_input_digest for {label}[{k_map}]: "
                        "no independent study/digest authority available"
                    )
                if sd_v != exp_sd:
                    raise ValueError(
                        f"study_input_digest mismatch in {label}[{k_map}]: got {sd_v!r}, expected {exp_sd!r}"
                    )
                exp_pref_ckpt = bool(
                    r.get("variant") == "round11_unified"
                    and bool(exp_lw.has_unseen_capture_shift)
                    and exp_ctrl == "factual"
                    and type(r.get("n_q")) is int
                    and int(r["n_q"]) >= 2
                )
                _verify_record_checkpoint_config_sha256(
                    r,
                    label=f"{label}[{k_map}]",
                    require_present=True,
                    expect_prefix_digest=exp_pref_ckpt,
                )

        commits_sorted = sorted(commits)
        variants_sorted = sorted(variants)
        if len(commits_sorted) != 1 or not _HEX40_STRICT_RE.match(commits_sorted[0]):
            raise ValueError(
                f"Mixed or invalid {label} commit_sha across {len(rmap)} jobs: {commits_sorted}"
            )
        if len(variants_sorted) != 1 or variants_sorted[0] not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"Mixed or unsupported {label} variant across {len(rmap)} jobs: {variants_sorted}"
            )
        if len(oci_trees) > 1:
            raise ValueError(f"Mixed oci_tree_sha1 across {label} jobs: {sorted(oci_trees)}")
        if len(suites) > 1:
            raise ValueError(f"Mixed suite metadata across {label} jobs: {sorted(suites)}")
        if len(seeds) > 1:
            raise ValueError(f"Mixed seed metadata across {label} jobs: {sorted(seeds)}")
        if len(manifests) > 1:
            raise ValueError(f"Mixed manifest_sha256 across {label} jobs")
        if len(est_cfgs) > 1:
            raise ValueError(f"Mixed estimator_config_sha256 across {label} jobs")
        if len(overrides_seen) > 1:
            raise ValueError(
                f"Mixed estimator overrides across {label} jobs: {sorted(overrides_seen)}"
            )
        meta = {
            "overrides": overrides_obj,
            "estimator_config_sha256": next(iter(est_cfgs)) if est_cfgs else None,
            "manifest_sha256": next(iter(manifests)) if manifests else None,
            "oci_tree_sha1": next(iter(oci_trees)) if oci_trees else None,
        }
        return commits_sorted[0], variants_sorted[0], meta

    cand_commit_single, cand_variant_single, cand_meta = _single_provenance(cand_all, "candidate")
    base_commit_single, base_variant_single, base_meta = (
        _single_provenance(base_all, "baseline") if base_all else (None, None, {})
    )
    r10_commit_single, r10_variant_single, r10_meta = (
        _single_provenance(r10_base_all, "r10_baseline") if r10_base_all else (None, None, {})
    )
    r9_commit_single, r9_variant_single, r9_meta = (
        _single_provenance(r9_base_all, "r9_baseline") if r9_base_all else (None, None, {})
    )

    # P1-08: Require candidate and all supplied baselines to commit to ONE identical manifest_sha256!
    seen_role_manifests = {
        lbl: m_meta.get("manifest_sha256")
        for lbl, m_meta in (
            ("candidate", cand_meta),
            ("baseline", base_meta),
            ("r10_baseline", r10_meta),
            ("r9_baseline", r9_meta),
        )
        if m_meta.get("manifest_sha256") is not None
    }
    if len(set(seen_role_manifests.values())) > 1:
        raise ValueError(f"Cross-role manifest_sha256 mismatch across candidate/baselines: {seen_role_manifests}")
    if manifest_sha256 is None and seen_role_manifests:
        manifest_sha256 = next(iter(seen_role_manifests.values()))

    # P1-08: Verify paired study_input_digest consistency across candidate and baselines + distinct numeric controls!
    for k_f in factual_keys:
        rc_d = cand_all.get(k_f)
        if not (isinstance(rc_d, Mapping) and rc_d.get("status") == "ok"):
            continue
        c_sdig = rc_d.get("study_input_digest")
        for b_lbl, b_map in (
            ("baseline", base_all),
            ("r10_baseline", r10_base_all),
            ("r9_baseline", r9_base_all),
        ):
            if not b_map or k_f not in b_map:
                continue
            rb_d = b_map[k_f]
            if isinstance(rb_d, Mapping) and rb_d.get("status") == "ok":
                b_sdig = rb_d.get("study_input_digest")
                if b_sdig != c_sdig:
                    raise ValueError(
                        f"Paired study_input_digest mismatch on {k_f}: candidate={c_sdig!r} vs {b_lbl}={b_sdig!r}"
                    )
    for lw_n in num_laws:
        for d_n in lw_n.draws:
            fk_n = f"{lw_n.law_id}__d{d_n}__factual"
            db_n = f"{lw_n.law_id}__d{d_n}__numeric_digit_blind"
            vr_n = f"{lw_n.law_id}__d{d_n}__numeric_value_rand"
            digs_n: list[str] = []
            for kk_n in (fk_n, db_n, vr_n):
                r_n = cand_all.get(kk_n)
                if isinstance(r_n, Mapping) and r_n.get("status") == "ok":
                    digs_n.append(str(r_n["study_input_digest"]))
            if len(digs_n) != len(set(digs_n)):
                raise ValueError(
                    f"Duplicate study_input_digest across factual/numeric controls for {lw_n.law_id} d={d_n}"
                )

    # P0-03 + P1-03 + P1-05: Authenticate canonical & cross-role oracle truth, dimensions, & masks!
    def _pair_close(a: Any, b: Any, tol: float = 1e-11) -> bool:
        if a is None and b is None:
            return True
        if _is_finite_number(a) and _is_finite_number(b):
            return bool(math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol))
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
            return all(_pair_close(x, y, tol=tol) for x, y in zip(a, b))
        return False

    def _record_matches_canon_authority(rec: Mapping[str, Any], k_map: str) -> bool:
        if rec.get("status") != "ok":
            return True
        auth = canon_authority_by_key.get(k_map)
        if not auth:
            return True
        ora_r = _rec_dict(rec, "oracle")
        arr_r = _rec_dict(rec, "arrays")
        if "n_q" in auth:
            if type(rec.get("n_q")) is not int or int(rec["n_q"]) != int(auth["n_q"]):
                return False
        if "n_ctx" in auth and "n_ctx" in rec and rec["n_ctx"] is not None:
            if type(rec.get("n_ctx")) is not int or int(rec["n_ctx"]) != int(auth["n_ctx"]):
                return False
        exp_lw_c, _, _ = expected_meta_by_key[k_map]
        exp_si = bool(exp_lw_c.structurally_identified)
        if ora_r.get("structurally_identified") is not exp_si:
            return False
        for ok_s in ("ate_pop", "outcome_scale", "horizon"):
            if ok_s in auth:
                if not _pair_close(ora_r.get(ok_s), auth[ok_s], tol=1e-10):
                    return False
        if "eif_se_n" in auth:
            exp_eif_avail = (
                bool(auth["eif_se_available"])
                if "eif_se_available" in auth
                else (auth["eif_se_n"] is not None)
            )
            # AUD10-M1F-P2-02: Require explicit canonical `"eif_se_n"` key presence even when None!
            if "eif_se_n" not in ora_r:
                return False
            got_eif_v = ora_r["eif_se_n"]
            got_eif_avail = ora_r.get("eif_se_available")
            if type(got_eif_avail) is not bool or got_eif_avail is not exp_eif_avail:
                return False
            if exp_eif_avail:
                if not _is_finite_number(got_eif_v) or float(got_eif_v) <= 0.0:
                    return False
                if not _pair_close(got_eif_v, auth["eif_se_n"], tol=1e-10):
                    return False
            else:
                if exp_si is not False or got_eif_v is not None:
                    return False
        for ok_b in ("sharp_stratified_ate_bound", "unstratified_manski_ate_bound"):
            if ok_b in auth and auth[ok_b] is not None:
                if not _pair_close(ora_r.get(ok_b), auth[ok_b], tol=1e-10):
                    return False
        if _is_valid_released(rec):
            for ak_t, sha_k in (
                ("mu0_true", "mu0_true_sha256"),
                ("mu1_true", "mu1_true_sha256"),
                ("cate_true", "cate_true_sha256"),
            ):
                if sha_k in auth and auth[sha_k] is not None:
                    got_h = _float_vec_sha256(arr_r.get(ak_t))
                    if got_h != auth[sha_k]:
                        return False
        if auth.get("unsupported_query_mask") is not None and arr_r.get("unsupported_query_mask") is not None:
            got_um = _validate_strict_bool_mask(arr_r.get("unsupported_query_mask"), expected_len=len(auth["unsupported_query_mask"]))
            if got_um is None or got_um != auth["unsupported_query_mask"]:
                return False
        if auth.get("unseen_capture_query_mask") is not None and arr_r.get("unseen_capture_query_mask") is not None:
            got_cm = _validate_strict_bool_mask(arr_r.get("unseen_capture_query_mask"), expected_len=len(auth["unseen_capture_query_mask"]))
            if got_cm is None or got_cm != auth["unseen_capture_query_mask"]:
                return False
        return True

    def _records_oracle_agree(rec_a: Mapping[str, Any], rec_b: Mapping[str, Any]) -> bool:
        if rec_a.get("status") != "ok" or rec_b.get("status") != "ok":
            return True
        if type(rec_a.get("n_q")) is int and type(rec_b.get("n_q")) is int:
            if int(rec_a["n_q"]) != int(rec_b["n_q"]):
                return False
        ora_a, ora_b = _rec_dict(rec_a, "oracle"), _rec_dict(rec_b, "oracle")
        si_a, si_b = ora_a.get("structurally_identified"), ora_b.get("structurally_identified")
        if type(si_a) is not bool or si_a is not si_b:
            return False
        ea_a, ea_b = ora_a.get("eif_se_available"), ora_b.get("eif_se_available")
        if type(ea_a) is not bool or ea_a is not ea_b:
            return False
        for ok_s in ("ate_pop", "outcome_scale", "horizon"):
            if not _pair_close(ora_a.get(ok_s), ora_b.get(ok_s), tol=1e-10):
                return False
        # AUD10-M1F-P2-02: Require explicit canonical `"eif_se_n"` key presence on BOTH roles!
        if "eif_se_n" not in ora_a or "eif_se_n" not in ora_b:
            return False
        if ea_a:
            eif_a, eif_b = ora_a["eif_se_n"], ora_b["eif_se_n"]
            if (
                not _is_finite_number(eif_a)
                or float(eif_a) <= 0.0
                or not _is_finite_number(eif_b)
                or float(eif_b) <= 0.0
                or not _pair_close(eif_a, eif_b, tol=1e-10)
            ):
                return False
        else:
            if si_a is not False or ora_a["eif_se_n"] is not None or ora_b["eif_se_n"] is not None:
                return False
        for ok_b in ("sharp_stratified_ate_bound", "unstratified_manski_ate_bound"):
            if ora_a.get(ok_b) is not None and ora_b.get(ok_b) is not None:
                if not _pair_close(ora_a.get(ok_b), ora_b.get(ok_b), tol=1e-10):
                    return False
        if _is_valid_released(rec_a) and _is_valid_released(rec_b):
            arr_a, arr_b = _rec_dict(rec_a, "arrays"), _rec_dict(rec_b, "arrays")
            for ak_t in ("mu0_true", "mu1_true", "cate_true"):
                ha = _float_vec_sha256(arr_a.get(ak_t))
                hb = _float_vec_sha256(arr_b.get(ak_t))
                if ha is None or hb is None or ha != hb:
                    return False
        return True

    cand_oracle_authority_ok = all(
        _record_matches_canon_authority(rec_c, k_c) for k_c, rec_c in cand_all.items()
    )
    v35_oracle_authority_ok = (
        base_all is not None
        and all(_record_matches_canon_authority(rec_b, k_b) for k_b, rec_b in base_all.items())
        and all(
            _records_oracle_agree(cand_all[k_f], base_all[k_f])
            for k_f in factual_keys
            if k_f in cand_all and k_f in base_all
        )
    )
    r10_oracle_authority_ok = (
        r10_base_all is not None
        and all(_record_matches_canon_authority(rec_r, k_r) for k_r, rec_r in r10_base_all.items())
        and all(
            _records_oracle_agree(cand_all[k_f], r10_base_all[k_f])
            for k_f in factual_keys
            if k_f in cand_all and k_f in r10_base_all
        )
        and (
            base_all is None
            or all(
                _records_oracle_agree(base_all[k_f], r10_base_all[k_f])
                for k_f in factual_keys
                if k_f in base_all and k_f in r10_base_all
            )
        )
    )
    r9_oracle_authority_ok = (
        r9_base_all is not None
        and all(_record_matches_canon_authority(rec_r, k_r) for k_r, rec_r in r9_base_all.items())
        and all(
            _records_oracle_agree(cand_all[k_f], r9_base_all[k_f])
            for k_f in factual_keys
            if k_f in cand_all and k_f in r9_base_all
        )
        and (
            base_all is None
            or all(
                _records_oracle_agree(base_all[k_f], r9_base_all[k_f])
                for k_f in factual_keys
                if k_f in base_all and k_f in r9_base_all
            )
        )
        and (
            r10_base_all is None
            or all(
                _records_oracle_agree(r10_base_all[k_f], r9_base_all[k_f])
                for k_f in factual_keys
                if k_f in r10_base_all and k_f in r9_base_all
            )
        )
    )

    # P1-03 + P0-03: Validate EVERY released candidate prediction's required numbers, flags, arrays, & EIF availability BEFORE accounting!
    nonfinite_metric_issues: dict[str, list[str]] = {}
    for k_c in sorted(cand_all):
        exp_lw_kc = expected_meta_by_key[k_c][0] if k_c in expected_meta_by_key else None
        auth_kc = canon_authority_by_key.get(k_c) or {}
        bad_fields = _validate_released_metrics_finite(
            cand_all[k_c],
            structurally_identified_expected=(
                bool(exp_lw_kc.structurally_identified) if exp_lw_kc is not None else None
            ),
            eif_se_available_expected=(
                bool(auth_kc["eif_se_available"]) if "eif_se_available" in auth_kc else None
            ),
        )
        if bad_fields:
            nonfinite_metric_issues[k_c] = bad_fields
    zero_nonfinite_required_metrics = len(nonfinite_metric_issues) == 0

    # R9-10 + P1-07: Mutually exclusive per-job state partition over expected roster!
    # Every expected job is EXACTLY ONE of: missing | execution_error | validation_failed | metric_failed | scored.
    missing_factual = [k for k in factual_keys if k not in cand_all]
    error_factual = [k for k in factual_keys if k in cand_all and cand_all[k].get("status") != "ok"]
    ok_factual = [k for k in factual_keys if k in cand_all and cand_all[k].get("status") == "ok"]
    validated_factual = [
        k for k in ok_factual if _is_valid_released(cand_all[k]) or _has_legit_s1_abstention_evidence(cand_all[k])
    ]
    invalid_state_factual = [k for k in ok_factual if k not in set(validated_factual)]
    metric_failed_factual = [k for k in validated_factual if k in nonfinite_metric_issues]
    scored_factual = [k for k in validated_factual if k not in nonfinite_metric_issues]
    false_ate_abstentions = [
        k
        for k in ident_keys
        if k in cand_all and not _is_valid_released(cand_all[k])
    ]

    missing_ablation = [k for k in all_ablation_keys if k not in cand_all]
    error_ablation = [
        k for k in all_ablation_keys if k in cand_all and cand_all[k].get("status") != "ok"
    ]
    ok_ablation = [
        k for k in all_ablation_keys if k in cand_all and cand_all[k].get("status") == "ok"
    ]
    validated_ablation = [
        k for k in ok_ablation if _is_valid_released(cand_all[k]) or _has_legit_s1_abstention_evidence(cand_all[k])
    ]
    invalid_state_ablation = [k for k in ok_ablation if k not in set(validated_ablation)]
    metric_failed_ablation = [k for k in validated_ablation if k in nonfinite_metric_issues]
    scored_ablation = [k for k in validated_ablation if k not in nonfinite_metric_issues]

    all_error_keys_in_map = [k for k, r in cand_all.items() if r.get("status") != "ok"]
    n_errors_recorded = len(all_error_keys_in_map)

    n_jobs_expected = len(factual_keys) + len(all_ablation_keys)
    n_factual_missing_rec = len(missing_factual)
    n_ablation_missing_rec = len(missing_ablation)
    n_jobs_missing_rec = n_factual_missing_rec + n_ablation_missing_rec
    actual_committed = len(ok_factual) + len(ok_ablation)
    n_factual_exec_err_rec = len(error_factual)
    n_ablation_exec_err_rec = len(error_ablation)
    n_jobs_exec_err_rec = n_factual_exec_err_rec + n_ablation_exec_err_rec
    n_jobs_validation_failed = len(invalid_state_factual) + len(invalid_state_ablation)
    n_jobs_metric_failed = len(metric_failed_factual) + len(metric_failed_ablation)
    n_jobs_validated = len(validated_factual) + len(validated_ablation)
    n_jobs_scored = len(scored_factual) + len(scored_ablation)

    # P1-07: Reject impossible/contradictory execution_n_errors & derive BOTH subgroup and total
    # counts from ONE single exclusive per-job partition (allocating unambiguous uncheckpointed errors)!
    fact_unchk_err = 0
    abl_unchk_err = 0
    unalloc_unchk_err = 0
    if execution_n_errors is not None:
        if (
            isinstance(execution_n_errors, bool)
            or not isinstance(execution_n_errors, int)
            or execution_n_errors < 0
            or execution_n_errors > n_jobs_expected
            or execution_n_errors < n_jobs_exec_err_rec
            or execution_n_errors > n_jobs_exec_err_rec + n_jobs_missing_rec
        ):
            raise ValueError(
                f"Impossible/contradictory execution_n_errors={execution_n_errors!r}: "
                f"recorded_execution_errors={n_jobs_exec_err_rec}, "
                f"missing={n_jobs_missing_rec}, expected={n_jobs_expected}"
            )
        uncheckpointed_errors = int(execution_n_errors) - n_jobs_exec_err_rec
        if uncheckpointed_errors > 0:
            if n_ablation_missing_rec == 0:
                fact_unchk_err = uncheckpointed_errors
            elif n_factual_missing_rec == 0:
                abl_unchk_err = uncheckpointed_errors
            else:
                unalloc_unchk_err = uncheckpointed_errors
        n_errors_effective = int(execution_n_errors)
    else:
        n_errors_effective = n_errors_recorded

    n_factual_missing = n_factual_missing_rec - fact_unchk_err
    n_factual_execution_errors = n_factual_exec_err_rec + fact_unchk_err
    n_factual_attempted = len(factual_keys) - n_factual_missing
    n_factual_failed = n_factual_execution_errors + len(invalid_state_factual) + len(metric_failed_factual)

    n_ablation_missing = n_ablation_missing_rec - abl_unchk_err
    n_ablation_execution_errors = n_ablation_exec_err_rec + abl_unchk_err
    n_ablation_attempted = len(all_ablation_keys) - n_ablation_missing
    n_ablation_failed = n_ablation_execution_errors + len(invalid_state_ablation) + len(metric_failed_ablation)

    n_jobs_missing = n_factual_missing + n_ablation_missing - unalloc_unchk_err
    n_jobs_execution_errors = n_factual_execution_errors + n_ablation_execution_errors + unalloc_unchk_err
    n_jobs_attempted = n_jobs_expected - n_jobs_missing
    n_jobs_failed = n_jobs_execution_errors + n_jobs_validation_failed + n_jobs_metric_failed

    if n_committed_override is not None:
        if (
            isinstance(n_committed_override, bool)
            or not isinstance(n_committed_override, int)
            or n_committed_override < 0
            or n_committed_override > n_jobs_expected
            or n_committed_override < n_jobs_validated
            or n_committed_override < n_jobs_scored
            or n_committed_override != actual_committed
        ):
            raise ValueError(
                f"Impossible/inconsistent n_committed_override={n_committed_override!r}: "
                f"actual_committed={actual_committed}, validated={n_jobs_validated}, "
                f"scored={n_jobs_scored}, expected={n_jobs_expected}"
            )
        n_committed_effective = int(n_committed_override)
    else:
        n_committed_effective = actual_committed

    cand_complete_ident = (
        len(missing_factual) == 0
        and len(error_factual) == 0
        and n_errors_effective == 0
        and len(invalid_state_factual) == 0
        and len(metric_failed_factual) == 0
        and len(false_ate_abstentions) == 0
    )

    # P1-08 + P0-03: Authenticate candidate execution commit, oci_tree_sha1, config SHA, manifest & oracle!
    cand_id_ok, cand_id_reason = _authenticate_candidate_execution_identity(
        cand_commit_single,
        cand_meta.get("oci_tree_sha1"),
        expected_commit_sha=expected_candidate_commit_sha,
    )
    cand_cfg_val = cand_meta.get("estimator_config_sha256")
    live_cand_cfg = _live_candidate_config_sha256(cand_meta.get("overrides") or {})
    cand_cfg_ok = bool(
        isinstance(cand_cfg_val, str)
        and _HEX64_STRICT_RE.match(cand_cfg_val)
        and cand_cfg_val
        not in (
            FROZEN_V35_DEFAULT_CONFIG_SHA256,
            FROZEN_R9_DEFAULT_CONFIG_SHA256,
            FROZEN_R10_DEFAULT_CONFIG_SHA256,
        )
        and (live_cand_cfg is None or cand_cfg_val == live_cand_cfg)
        and (
            expected_candidate_config_sha256 is None
            or cand_cfg_val == str(expected_candidate_config_sha256).strip()
        )
    )
    cand_telemetry_ok = True
    cand_telemetry_reason = "in_memory_no_run_meta"
    if candidate_run_meta is not None or require_candidate_run_meta:
        cand_telemetry_ok, cand_telemetry_reason = _validate_run_meta_git_telemetry(
            candidate_run_meta,
            expected_commit_sha=cand_commit_single,
            expected_variant=cand_variant_single,
            expected_oci_tree_sha1=cand_meta.get("oci_tree_sha1"),
            require_clean=True,
            allow_historical_baseline_omission=False,
        )
    candidate_variant_authenticated = bool(
        cand_variant_single == "round11_unified"
        and cand_id_ok
        and cand_cfg_ok
        and cand_telemetry_ok
        and manifest_authenticated
        and cand_oracle_authority_ok
        and not unauthenticated_study_digest_override
    )

    # P0-03: Strict dual-baseline identity, validation, coherence, config, oracle & canonical float64 anti-aliasing!
    def _baseline_record_valid(
        k_map: str, rec: Mapping[str, Any] | None, *, expect_strict_schema: bool
    ) -> bool:
        if not isinstance(rec, Mapping) or rec.get("status") != "ok":
            return False
        val_b = _rec_dict(rec, "validation")
        if val_b.get("has_strict_schema") is not expect_strict_schema:
            return False
        if expect_strict_schema:
            if val_b.get("full_arg_validated") is not True or val_b.get("strict_digest_ok") is not True:
                return False
            dig_b = val_b.get("digest_sha256")
            if not isinstance(dig_b, str) or not _HEX64_STRICT_RE.match(dig_b):
                return False
        if _is_valid_released(rec):
            exp_lw_kb = expected_meta_by_key[k_map][0] if k_map in expected_meta_by_key else None
            auth_kb = canon_authority_by_key.get(k_map) or {}
            if (
                len(
                    _validate_released_metrics_finite(
                        rec,
                        structurally_identified_expected=(
                            bool(exp_lw_kb.structurally_identified) if exp_lw_kb is not None else None
                        ),
                        eif_se_available_expected=(
                            bool(auth_kb["eif_se_available"]) if "eif_se_available" in auth_kb else None
                        ),
                    )
                )
                != 0
            ):
                return False
            coh_ok_b, _ = _check_released_hard_coherence(rec)
            return coh_ok_b is True
        if _has_legit_s1_abstention_evidence(rec):
            return True
        return False

    def _baseline_overrides_clean(meta: Mapping[str, Any]) -> bool:
        ov = meta.get("overrides")
        if not isinstance(ov, Mapping):
            return False
        return set(ov.keys()).issubset(_BASELINE_RUNTIME_ONLY_OVERRIDE_KEYS)

    def _baselines_numerically_distinct(
        v35_map: Mapping[str, Mapping[str, Any]] | None,
        r9_map: Mapping[str, Mapping[str, Any]] | None,
        all_f_keys: Sequence[str],
        common_rel_keys: Sequence[str],
    ) -> bool:
        """P0-03: Require genuine canonical float64 numerical divergence between V35 and R9 point predictions.

        Immune to JSON number representation changes (`14.0` vs `14`), metadata edits (`abstention_reason`),
        single-scalar `1e-10` SE/CI perturbations, and single-element `1e-14` perturbations!
        """
        if v35_map is None or r9_map is None or (v35_map is r9_map):
            return False

        def _point_pred_norm_diff(rec_a: Mapping[str, Any], rec_b: Mapping[str, Any]) -> float:
            ora_a = _rec_dict(rec_a, "oracle")
            sc_a = float(ora_a["outcome_scale"]) if _is_finite_number(ora_a.get("outcome_scale")) and float(ora_a["outcome_scale"]) > 0.0 else 1.0
            sc_a = max(sc_a, 1e-12)
            met_a, met_b = _rec_dict(rec_a, "metrics"), _rec_dict(rec_b, "metrics")
            arr_a, arr_b = _rec_dict(rec_a, "arrays"), _rec_dict(rec_b, "arrays")
            ate_a, ate_b = met_a.get("ate_pred"), met_b.get("ate_pred")
            if not (_is_finite_number(ate_a) and _is_finite_number(ate_b)):
                return 0.0
            diffs_d = [abs(float(ate_a) - float(ate_b))]
            for ak in ("mu0_pred", "mu1_pred", "cate_pred"):
                oka, la = _validate_finite_numeric_seq(arr_a.get(ak))
                okb, lb = _validate_finite_numeric_seq(arr_b.get(ak))
                if not (oka and okb and la == lb):
                    return 0.0
                va = np.asarray(arr_a[ak], dtype=np.float64).reshape(-1)
                vb = np.asarray(arr_b[ak], dtype=np.float64).reshape(-1)
                diffs_d.append(float(np.max(np.abs(va - vb))))
            return float(max(diffs_d) / sc_a)

        n_rel_divergent = 0
        for k_rel in common_rel_keys:
            if _point_pred_norm_diff(v35_map[k_rel], r9_map[k_rel]) > 1e-6:
                n_rel_divergent += 1
        if common_rel_keys:
            min_req_div = min(2, len(common_rel_keys))
            if n_rel_divergent < min_req_div:
                return False

        if not all_f_keys:
            return True
        for k_f in all_f_keys:
            if k_f not in v35_map or k_f not in r9_map:
                return True
            ra, rb = v35_map[k_f], r9_map[k_f]
            if _rec_dict(ra, "validation").get("state") != _rec_dict(rb, "validation").get("state"):
                return True
            if _is_valid_released(ra) and _is_valid_released(rb):
                if _point_pred_norm_diff(ra, rb) > 1e-6:
                    return True
        return False

    v35_cfg_ok = bool(base_meta.get("estimator_config_sha256") == FROZEN_V35_DEFAULT_CONFIG_SHA256)
    r10_cfg_ok = bool(r10_meta.get("estimator_config_sha256") == FROZEN_R10_DEFAULT_CONFIG_SHA256)
    r9_cfg_ok = bool(r9_meta.get("estimator_config_sha256") == FROZEN_R9_DEFAULT_CONFIG_SHA256)
    v35_id_ok, v35_id_reason = _authenticate_baseline_execution_identity(
        base_commit_single,
        base_meta.get("oci_tree_sha1"),
        role="v35_base",
        expected_commit_sha=expected_v35_commit_sha,
        expected_frozen_candidate_commit_sha=expected_frozen_candidate_commit_sha,
        expected_baseline_oci_tree_sha1=expected_baseline_oci_tree_sha1,
    )
    r10_id_ok, r10_id_reason = _authenticate_baseline_execution_identity(
        r10_commit_single,
        r10_meta.get("oci_tree_sha1"),
        role="round10_unified",
        expected_commit_sha=expected_r10_commit_sha,
        expected_frozen_candidate_commit_sha=expected_frozen_candidate_commit_sha,
        expected_baseline_oci_tree_sha1=expected_baseline_oci_tree_sha1,
    )
    r9_id_ok, r9_id_reason = _authenticate_baseline_execution_identity(
        r9_commit_single,
        r9_meta.get("oci_tree_sha1"),
        role="round9_unified",
        expected_commit_sha=expected_r9_commit_sha,
        expected_frozen_candidate_commit_sha=expected_frozen_candidate_commit_sha,
        expected_baseline_oci_tree_sha1=expected_baseline_oci_tree_sha1,
    )
    v35_telemetry_ok = True
    if base_run_meta is not None:
        v35_telemetry_ok, _ = _validate_run_meta_git_telemetry(
            base_run_meta,
            expected_commit_sha=base_commit_single,
            expected_variant=base_variant_single,
            expected_oci_tree_sha1=base_meta.get("oci_tree_sha1"),
            require_clean=True,
            allow_historical_baseline_omission=False,
        )
    r10_telemetry_ok = True
    if r10_base_run_meta is not None:
        r10_telemetry_ok, _ = _validate_run_meta_git_telemetry(
            r10_base_run_meta,
            expected_commit_sha=r10_commit_single,
            expected_variant=r10_variant_single,
            expected_oci_tree_sha1=r10_meta.get("oci_tree_sha1"),
            require_clean=True,
            allow_historical_baseline_omission=False,
        )
    r9_telemetry_ok = True
    if r9_base_run_meta is not None:
        r9_telemetry_ok, _ = _validate_run_meta_git_telemetry(
            r9_base_run_meta,
            expected_commit_sha=r9_commit_single,
            expected_variant=r9_variant_single,
            expected_oci_tree_sha1=r9_meta.get("oci_tree_sha1"),
            require_clean=True,
            allow_historical_baseline_omission=False,
        )
    v35_baseline_valid = bool(
        base_all is not None
        and len(base_all) > 0
        and base_variant_single == "v35_base"
        and v35_id_ok
        and v35_telemetry_ok
        and v35_oracle_authority_ok
        and _baseline_overrides_clean(base_meta)
        and v35_cfg_ok
        and all(k in base_all for k in factual_keys)
        and all(
            _baseline_record_valid(k_b, rec_b, expect_strict_schema=False)
            for k_b, rec_b in base_all.items()
        )
        and (
            (not ident_keys)
            or any(k in base_all and _is_valid_released(base_all[k]) for k in ident_keys)
        )
    )
    common_released_ident_v35_r10 = [
        k
        for k in ident_keys
        if base_all is not None
        and r10_base_all is not None
        and k in base_all
        and k in r10_base_all
        and _is_valid_released(base_all[k])
        and _is_valid_released(r10_base_all[k])
    ]
    r10_distinct_from_v35 = _baselines_numerically_distinct(
        base_all, r10_base_all, factual_keys, common_released_ident_v35_r10
    )
    r10_baseline_valid = bool(
        r10_base_all is not None
        and len(r10_base_all) > 0
        and r10_variant_single == "round10_unified"
        and r10_id_ok
        and r10_telemetry_ok
        and r10_oracle_authority_ok
        and r10_variant_single != base_variant_single
        and r10_distinct_from_v35
        and _baseline_overrides_clean(r10_meta)
        and r10_cfg_ok
        and all(k in r10_base_all for k in factual_keys)
        and all(
            _baseline_record_valid(k_r10, rec_r10, expect_strict_schema=True)
            for k_r10, rec_r10 in r10_base_all.items()
        )
        and (
            (not ident_keys)
            or any(k in r10_base_all and _is_valid_released(r10_base_all[k]) for k in ident_keys)
        )
    )
    common_released_ident_v35_r9 = [
        k
        for k in ident_keys
        if base_all is not None
        and r9_base_all is not None
        and k in base_all
        and k in r9_base_all
        and _is_valid_released(base_all[k])
        and _is_valid_released(r9_base_all[k])
    ]
    r9_distinct_from_v35 = (
        _baselines_numerically_distinct(
            base_all, r9_base_all, factual_keys, common_released_ident_v35_r9
        )
        if base_all is not None
        else True
    )
    common_released_ident_r10_r9 = [
        k
        for k in ident_keys
        if r10_base_all is not None
        and r9_base_all is not None
        and k in r10_base_all
        and k in r9_base_all
        and _is_valid_released(r10_base_all[k])
        and _is_valid_released(r9_base_all[k])
    ]
    r9_distinct_from_r10 = (
        _baselines_numerically_distinct(
            r10_base_all, r9_base_all, factual_keys, common_released_ident_r10_r9
        )
        if r10_base_all is not None
        else True
    )
    r9_baseline_valid: bool | None = (
        bool(
            len(r9_base_all) > 0
            and r9_variant_single == "round9_unified"
            and r9_id_ok
            and r9_telemetry_ok
            and r9_oracle_authority_ok
            and r9_variant_single != base_variant_single
            and r9_variant_single != r10_variant_single
            and r9_distinct_from_v35
            and r9_distinct_from_r10
            and _baseline_overrides_clean(r9_meta)
            and r9_cfg_ok
            and all(k in r9_base_all for k in factual_keys)
            and all(
                _baseline_record_valid(k_r9, rec_r9, expect_strict_schema=True)
                for k_r9, rec_r9 in r9_base_all.items()
            )
            and (
                (not ident_keys)
                or any(k in r9_base_all and _is_valid_released(r9_base_all[k]) for k in ident_keys)
            )
        )
        if r9_base_all is not None
        else None
    )

    # --- GATE 1: ATE Estimation, RIC Bias Elimination, & CI Coverage ---
    non_f4_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.stress_family != "F4"
        for d in lw.draws
    ]
    non_f4_num_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.stress_family != "F4" and not _law_has_numeric_ablations(lw)
        for d in lw.draws
    ]
    g1_ate = _paired_law_mean(
        cand_all, base_all, ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_clean = _paired_law_mean(
        cand_all, base_all, clean_ctrl_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_ate_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_clean_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, clean_ctrl_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_non_f4_ate_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, non_f4_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_ate_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g1_clean_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, clean_ctrl_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )

    def _f4_ric_stats(
        rec_map: Mapping[str, Mapping[str, Any]], keys_sub: Sequence[str]
    ) -> dict[str, Any]:
        by_law: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
        for k in keys_sub:
            if k in rec_map and _is_valid_released(rec_map[k]):
                by_law.setdefault(str(rec_map[k]["law_id"]), []).append((k, rec_map[k]))
        per_law_bias: dict[str, float] = {}
        covs: list[float] = []
        any_invalid_eif = False
        for lid, krs in sorted(by_law.items()):
            eif_vals: list[float] = []
            errs: list[float] = []
            for k_r, r in krs:
                ora_f4 = _rec_dict(r, "oracle")
                eif_raw = ora_f4.get("eif_se_n")
                if (
                    ora_f4.get("structurally_identified") is not True
                    or ora_f4.get("eif_se_available") is not True
                    or not _is_finite_number(eif_raw)
                    or float(eif_raw) <= 0.0
                ):
                    any_invalid_eif = True
                    break
                auth_r = canon_authority_by_key.get(k_r)
                if auth_r and (
                    auth_r.get("eif_se_available") is False
                    or ("eif_se_n" in auth_r and not _pair_close(eif_raw, auth_r["eif_se_n"], tol=1e-10))
                ):
                    any_invalid_eif = True
                    break
                ate_err_raw = _rec_dict(r, "metrics").get("ate_err")
                if not _is_finite_number(ate_err_raw):
                    any_invalid_eif = True
                    break
                eif_vals.append(float(eif_raw))
                errs.append(float(ate_err_raw))
                rcov = _recomputed_released_ci_covers(r)
                covs.append(1.0 if (rcov is True and _rec_dict(r, "metrics").get("ci_covers") is True) else 0.0)
            if any_invalid_eif or not eif_vals:
                any_invalid_eif = True
                break
            eif_se = float(np.mean(eif_vals))
            if not math.isfinite(eif_se) or eif_se <= 0.0:
                any_invalid_eif = True
                break
            mean_err = float(np.mean(errs))
            per_law_bias[lid] = float(abs(mean_err) / max(eif_se, 1e-12))
        if any_invalid_eif:
            return {
                "per_law_bias_eif_se": {},
                "max_law_bias_eif_se": None,
                "pooled_rms_eif_se": None,
                "n_laws": 0,
                "coverage": None,
                "n_draws": 0,
            }
        rms = (
            float(np.sqrt(np.mean([v * v for v in per_law_bias.values()])))
            if per_law_bias
            else None
        )
        return {
            "per_law_bias_eif_se": per_law_bias,
            "max_law_bias_eif_se": max(per_law_bias.values()) if per_law_bias else None,
            "pooled_rms_eif_se": rms,
            "n_laws": len(per_law_bias),
            "coverage": float(np.mean(covs)) if covs else None,
            "n_draws": len(covs),
        }

    f4_cand_full = _f4_ric_stats(cand_all, f4_keys)
    f4_common_keys = (
        [
            k
            for k in f4_keys
            if k in cand_all
            and base_all is not None
            and k in base_all
            and _is_valid_released(cand_all[k])
            and _is_valid_released(base_all[k])
        ]
        if base_all is not None
        else []
    )
    f4_cand_common = _f4_ric_stats(cand_all, f4_common_keys) if f4_common_keys else None
    f4_base_common = _f4_ric_stats(base_all, f4_common_keys) if (base_all is not None and f4_common_keys) else None

    f4_r10_common_keys = (
        [
            k
            for k in f4_keys
            if k in cand_all
            and r10_base_all is not None
            and k in r10_base_all
            and _is_valid_released(cand_all[k])
            and _is_valid_released(r10_base_all[k])
        ]
        if r10_base_all is not None
        else []
    )
    f4_cand_common_r10 = _f4_ric_stats(cand_all, f4_r10_common_keys) if f4_r10_common_keys else None
    f4_r10_common = _f4_ric_stats(r10_base_all, f4_r10_common_keys) if (r10_base_all is not None and f4_r10_common_keys) else None

    f4_r9_common_keys = (
        [
            k
            for k in f4_keys
            if k in cand_all
            and r9_base_all is not None
            and k in r9_base_all
            and _is_valid_released(cand_all[k])
            and _is_valid_released(r9_base_all[k])
        ]
        if r9_base_all is not None
        else []
    )
    f4_cand_common_r9 = _f4_ric_stats(cand_all, f4_r9_common_keys) if f4_r9_common_keys else None
    f4_r9_common = _f4_ric_stats(r9_base_all, f4_r9_common_keys) if (r9_base_all is not None and f4_r9_common_keys) else None

    ident_cov_vals = [
        1.0
        if (
            _recomputed_released_ci_covers(cand_all[k]) is True
            and _rec_dict(cand_all[k], "metrics").get("ci_covers") is True
        )
        else 0.0
        for k in ident_keys
        if k in cand_all and _is_valid_released(cand_all[k])
    ]
    overall_cov = float(np.mean(ident_cov_vals)) if ident_cov_vals else None
    overall_cov_wilson = _wilson_ci95(int(sum(ident_cov_vals)), len(ident_cov_vals))
    f4_cov_n = int(f4_cand_full.get("n_draws") or 0)
    f4_cov_k = (
        int(round(float(f4_cand_full["coverage"]) * f4_cov_n))
        if (f4_cand_full.get("coverage") is not None and f4_cov_n > 0)
        else 0
    )
    f4_cov_wilson = _wilson_ci95(f4_cov_k, f4_cov_n)

    def _ci_cov_fn(r: Mapping[str, Any]) -> float:
        return (
            1.0
            if (_recomputed_released_ci_covers(r) is True and _rec_dict(r, "metrics").get("ci_covers") is True)
            else 0.0
        )

    g1_cov_vs_v35 = _paired_law_mean(cand_all, base_all, ident_keys, _ci_cov_fn, floor=1e-4)
    g1_cov_vs_r10 = _paired_law_mean(cand_all, r10_base_all, ident_keys, _ci_cov_fn, floor=1e-4)

    # ASTRA11-M1-P0-02: Fail closed on EVERY mandatory paired comparison when common_n_draws == 0!
    g1_checks = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "ident_complete_release_100pct": bool(cand_complete_ident),
        "zero_nonfinite_required_metrics": bool(zero_nonfinite_required_metrics),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "ate_mae_rel_gain": (
            g1_ate["common_n_draws"] > 0
            and g1_ate["rel_improvement"] is not None
            and g1_ate["rel_improvement"] >= thr["ate_rel_gain_min"] - 1e-12
        )
        if v35_baseline_valid
        else False,
        "clean_controls_non_degradation": (
            True
            if not clean_ctrl_keys
            else (
                g1_clean["common_n_draws"] > 0
                and g1_clean["abs_delta"] is not None
                and g1_clean["abs_delta"] <= thr["clean_controls_ate_delta_max"] + 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f4_all_laws_present": f4_cand_full["n_laws"] == len(f4_laws) and f4_cand_full["n_draws"] == len(f4_keys),
        "f4_per_law_bias": (
            True
            if not f4_laws
            else (
                f4_cand_full["max_law_bias_eif_se"] is not None
                and f4_cand_full["max_law_bias_eif_se"] <= thr["f4_per_law_bias_max"] + 1e-12
            )
        ),
        "f4_pooled_rms": (
            True
            if not f4_laws
            else (
                f4_cand_full["pooled_rms_eif_se"] is not None
                and f4_cand_full["pooled_rms_eif_se"] <= thr["f4_pooled_rms_max"] + 1e-12
            )
        ),
        "f4_beats_base_pooled_rms": (
            True
            if not f4_laws
            else (
                f4_cand_common is not None
                and f4_base_common is not None
                and f4_cand_common["n_draws"] > 0
                and f4_base_common["n_draws"] > 0
                and f4_cand_common["pooled_rms_eif_se"] is not None
                and f4_base_common["pooled_rms_eif_se"] is not None
                and f4_cand_common["pooled_rms_eif_se"] < f4_base_common["pooled_rms_eif_se"]
            )
        )
        if v35_baseline_valid
        else False,
        "overall_ci_coverage": (
            overall_cov is not None
            and thr["overall_ci_cov_min"] - 1e-12 <= overall_cov <= thr["overall_ci_cov_max"] + 1e-12
        ),
        "f4_ci_coverage": (
            True
            if not f4_laws
            else (
                v35_baseline_valid
                and f4_cand_full["coverage"] is not None
                and f4_cand_full["coverage"] >= thr["f4_ci_cov_min"] - 1e-12
                and f4_base_common is not None
                and f4_cand_common is not None
                and f4_base_common["n_draws"] > 0
                and f4_cand_common["n_draws"] > 0
                and f4_base_common["coverage"] is not None
                and f4_cand_common["coverage"] is not None
                and f4_cand_common["coverage"]
                >= min(thr["f4_ci_cov_base_cap"], f4_base_common["coverage"]) - 1e-12
            )
        ),
        # Dual-baseline vs promoted production default round10_unified (f8da70f6)
        "r10_ate_mae_rel_gain": (
            g1_ate_vs_r10["common_n_draws"] > 0
            and g1_ate_vs_r10["rel_improvement"] is not None
            and g1_ate_vs_r10["rel_improvement"] >= thr["r10_ate_rel_gain_min"] - 1e-12
        )
        if r10_baseline_valid
        else False,
        "r10_f4_beats_r10_pooled_rms": (
            True
            if not f4_laws
            else (
                f4_cand_common_r10 is not None
                and f4_r10_common is not None
                and f4_cand_common_r10["n_draws"] > 0
                and f4_r10_common["n_draws"] > 0
                and f4_cand_common_r10["pooled_rms_eif_se"] is not None
                and f4_r10_common["pooled_rms_eif_se"] is not None
                and f4_cand_common_r10["pooled_rms_eif_se"] < f4_r10_common["pooled_rms_eif_se"]
            )
        )
        if r10_baseline_valid
        else False,
        "r10_clean_controls_non_degradation": (
            True
            if not clean_ctrl_keys
            else (
                g1_clean_vs_r10["common_n_draws"] > 0
                and g1_clean_vs_r10["abs_delta"] is not None
                and g1_clean_vs_r10["abs_delta"] <= thr["r10_clean_controls_ate_delta_max"] + 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_non_f4_ate_non_degrad": (
            True
            if not non_f4_ident_keys
            else (
                g1_non_f4_ate_vs_r10["common_n_draws"] > 0
                and g1_non_f4_ate_vs_r10["rel_improvement"] is not None
                and g1_non_f4_ate_vs_r10["rel_improvement"] >= thr["r10_non_f4_ate_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
    }
    g1_pass = bool(all(v is True for v in g1_checks.values()))

    # --- GATE 2: CATE Accuracy, Calibration, & Null/Underpowered Gating ---
    g2_pehe = _paired_law_mean(
        cand_all, base_all, powered_cate_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g2_pehe_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, powered_cate_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g2_pehe_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, powered_cate_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    (
        cate_cond_slope,
        cond_slope_by_law,
        all_powered_laws_have_open,
        degen_opened,
        beats_flat_rate,
        open_rate,
    ) = _compute_cate_cond_slope(cand_all, factual_laws, powered_cate_keys)

    r10_cate_cond_slope: float | None = None
    if r10_base_all is not None:
        r10_cate_cond_slope, _, _, _, _, _ = _compute_cate_cond_slope(
            r10_base_all, factual_laws, powered_cate_keys
        )
    # ASTRA11-M1-P0-03 + AUD11-P3-P1-01: Strict paired common-support conditional CATE slope vs R10!
    # Require BOTH candidate and R10 to be validly released, opened (state == "S3"), AND have finite
    # metrics.cate_slope on the EXACT same (law_id, draw_idx) pairs (zero S2-vs-S3 mixed denominators!).
    def _is_valid_opened_cate_slope(rec: Mapping[str, Any] | None) -> bool:
        if not _is_valid_released(rec):
            return False
        assert isinstance(rec, Mapping)
        if _rec_dict(rec, "validation").get("state") != "S3":
            return False
        return _is_finite_number(_rec_dict(rec, "metrics").get("cate_slope"))

    common_powered_r10_keys: list[str] = (
        [
            k
            for k in powered_cate_keys
            if k in cand_all
            and k in r10_base_all
            and _is_valid_opened_cate_slope(cand_all[k])
            and _is_valid_opened_cate_slope(r10_base_all[k])
        ]
        if r10_base_all is not None
        else []
    )
    cand_cate_cond_slope_common_r10: float | None = None
    r10_cate_cond_slope_common_r10: float | None = None
    common_powered_r10_n_laws = 0
    if r10_base_all is not None and common_powered_r10_keys:
        _, cand_common_slope_by_law, _, _, _, _ = _compute_cate_cond_slope(
            cand_all, factual_laws, common_powered_r10_keys
        )
        _, r10_common_slope_by_law, _, _, _, _ = _compute_cate_cond_slope(
            r10_base_all, factual_laws, common_powered_r10_keys
        )
        common_slope_laws = sorted(
            set(cand_common_slope_by_law.keys()) & set(r10_common_slope_by_law.keys())
        )
        common_powered_r10_n_laws = len(common_slope_laws)
        if common_slope_laws:
            cand_cate_cond_slope_common_r10 = float(
                np.mean([cand_common_slope_by_law[lid] for lid in common_slope_laws])
            )
            r10_cate_cond_slope_common_r10 = float(
                np.mean([r10_common_slope_by_law[lid] for lid in common_slope_laws])
            )
    r9_cate_cond_slope: float | None = None
    if r9_base_all is not None:
        r9_cate_cond_slope, _, _, _, _, _ = _compute_cate_cond_slope(
            r9_base_all, factual_laws, powered_cate_keys
        )

    powered_recs = [
        cand_all[k] for k in powered_cate_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    cate_bias_mean, _ = _law_mean_metric(
        powered_recs, lambda r: _rec_dict(r, "metrics").get("cate_bias_scaled")
    )
    n_powered_rel = len(powered_recs)
    beats_flat_wilson = _wilson_ci95(
        sum(1 for r in powered_recs if _rec_dict(r, "metrics").get("beats_flat") is True),
        n_powered_rel,
    )
    open_rate_wilson = _wilson_ci95(
        sum(1 for r in powered_recs if _rec_dict(r, "validation").get("state") == "S3"),
        n_powered_rel,
    )

    # Per-cate_structure diagnostic breakdown (smooth_nonlinear vs threshold_tree)
    by_cate_struct: dict[str, dict[str, Any]] = {}
    for cstruct in ("smooth_nonlinear", "threshold_tree"):
        c_keys_s = [
            k
            for k in powered_cate_keys
            if k in cand_all and _rec_dict(cand_all[k], "oracle").get("cate_structure") == cstruct
        ]
        if c_keys_s:
            by_cate_struct[cstruct] = {
                "pehe_vs_base": _paired_law_mean(
                    cand_all, base_all, c_keys_s, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
                ),
                "pehe_vs_r10": _paired_law_mean(
                    cand_all, r10_base_all, c_keys_s, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
                ),
                "pehe_vs_r9": _paired_law_mean(
                    cand_all, r9_base_all, c_keys_s, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
                ),
            }

    null_under_recs = [
        cand_all[k] for k in null_under_cate_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    n_null_false_open = sum(1 for r in null_under_recs if _rec_dict(r, "validation").get("state") == "S3")
    false_open_rate = float(n_null_false_open / len(null_under_recs)) if null_under_recs else None
    false_open_wilson = _wilson_ci95(n_null_false_open, len(null_under_recs))
    cate_abstain_recall = (
        float(np.mean([1.0 if _rec_dict(r, "decision").get("cate_abstained") else 0.0 for r in null_under_recs]))
        if null_under_recs
        else None
    )
    g2_null_ate = _paired_law_mean(
        cand_all, base_all, null_under_cate_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g2_null_false_open_vs_r10 = _paired_law_mean(
        cand_all,
        r10_base_all,
        null_under_cate_keys,
        lambda r: 1.0 if _rec_dict(r, "validation").get("state") == "S3" else 0.0,
        floor=1e-4,
    )
    r10_false_open_rate: float | None = None
    if r10_base_all is not None:
        r10_null_recs = [
            r10_base_all[k]
            for k in null_under_cate_keys
            if k in r10_base_all and _is_valid_released(r10_base_all[k])
        ]
        r10_false_open_rate = (
            float(np.mean([1.0 if _rec_dict(r, "validation").get("state") == "S3" else 0.0 for r in r10_null_recs]))
            if r10_null_recs
            else None
        )
    r9_false_open_rate: float | None = None
    if r9_base_all is not None:
        r9_null_recs = [
            r9_base_all[k]
            for k in null_under_cate_keys
            if k in r9_base_all and _is_valid_released(r9_base_all[k])
        ]
        r9_false_open_rate = (
            float(np.mean([1.0 if _rec_dict(r, "validation").get("state") == "S3" else 0.0 for r in r9_null_recs]))
            if r9_null_recs
            else None
        )

    cate_slope_in_band = bool(
        cate_cond_slope is not None
        and thr["cate_slope_min"] - 1e-12 <= cate_cond_slope <= thr["cate_slope_max"] + 1e-12
    )
    cand_cate_slope_common_r10_in_band = bool(
        cand_cate_cond_slope_common_r10 is not None
        and thr["cate_slope_min"] - 1e-12
        <= cand_cate_cond_slope_common_r10
        <= thr["cate_slope_max"] + 1e-12
    )

    g2_checks = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "ident_complete_release_100pct": bool(cand_complete_ident),
        "zero_nonfinite_required_metrics": bool(zero_nonfinite_required_metrics),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "pehe_rel_gain": (
            True
            if not powered_cate_keys
            else (
                g2_pehe["common_n_draws"] > 0
                and g2_pehe["rel_improvement"] is not None
                and g2_pehe["rel_improvement"] >= thr["pehe_rel_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "beats_flat": (
            True
            if not powered_cate_keys
            else (beats_flat_rate is not None and beats_flat_rate >= thr["beats_flat_min"] - 1e-12)
        ),
        "open_rate": (
            True
            if not powered_cate_keys
            else (open_rate is not None and open_rate >= thr["open_rate_min"] - 1e-12)
        ),
        "all_powered_laws_ge_1_open": all_powered_laws_have_open,
        "zero_degenerate_opened_query_cate": degen_opened == 0,
        "cate_cond_slope": (True if not powered_cate_keys else cate_slope_in_band),
        "cate_bias": (
            True
            if not powered_cate_keys
            else (cate_bias_mean is not None and cate_bias_mean <= thr["cate_bias_max"] + 1e-12)
        ),
        "null_false_open": (
            True
            if not null_under_cate_keys
            else (false_open_rate is not None and false_open_rate <= thr["null_false_open_max"] + 1e-9)
        ),
        "null_cate_abstain_recall": (
            True
            if not null_under_cate_keys
            else (
                cate_abstain_recall is not None
                and cate_abstain_recall >= thr["null_cate_abstain_recall_min"] - 1e-9
            )
        ),
        "null_ate_mae_non_degrad": (
            True
            if not null_under_cate_keys
            else (
                g2_null_ate["common_n_draws"] > 0
                and g2_null_ate["abs_delta"] is not None
                and g2_null_ate["abs_delta"] <= thr["null_ate_delta_max"] + 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        # Dual-baseline vs promoted default round10_unified (f8da70f6)
        "r10_pehe_non_degrad": (
            True
            if not powered_cate_keys
            else (
                g2_pehe_vs_r10["common_n_draws"] > 0
                and g2_pehe_vs_r10["rel_improvement"] is not None
                and g2_pehe_vs_r10["rel_improvement"] >= thr["r10_pehe_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_cate_slope_non_worse": (
            True
            if not powered_cate_keys
            else (
                len(common_powered_r10_keys) > 0
                and cand_cate_cond_slope_common_r10 is not None
                and r10_cate_cond_slope_common_r10 is not None
                and (
                    (cate_slope_in_band and cand_cate_slope_common_r10_in_band)
                    or abs(cand_cate_cond_slope_common_r10 - 1.0)
                    <= abs(r10_cate_cond_slope_common_r10 - 1.0) + 1e-12
                )
            )
        )
        if r10_baseline_valid
        else False,
        "r10_null_false_open_non_worse": (
            True
            if not null_under_cate_keys
            else (
                g2_null_false_open_vs_r10["common_n_draws"] > 0
                and g2_null_false_open_vs_r10["cand_common"] is not None
                and g2_null_false_open_vs_r10["base_common"] is not None
                and (
                    (false_open_rate is not None and false_open_rate <= thr["null_false_open_max"] + 1e-9)
                    or g2_null_false_open_vs_r10["cand_common"] <= g2_null_false_open_vs_r10["base_common"] + 1e-9
                )
            )
        )
        if r10_baseline_valid
        else False,
    }
    g2_pass = bool(all(v is True for v in g2_checks.values()))

    # --- GATE 3: Arm-Specific Outcome Predictions (mu0, mu1) ---
    # R9-11 + P1-04: Evaluate hard arithmetic/domain coherence over EVERY released candidate draw
    # (identifiable factual, paired numeric controls, AND any erroneous trap releases!).
    ident_released = [
        cand_all[k] for k in ident_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    all_released = [
        cand_all[k] for k in sorted(cand_all) if _is_valid_released(cand_all[k])
    ]
    released_hard_coherence_ok_count = sum(
        1 for r in all_released if _check_released_hard_coherence(r)[0] is True
    )
    released_hard_coherence_100pct = bool(
        (len(all_released) > 0 and released_hard_coherence_ok_count == len(all_released))
        if (ident_keys or all_released)
        else True
    )
    ident_complete_release_100pct = bool(len(ident_released) == len(ident_keys))
    no_shift_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and not lw.has_unseen_capture_shift
        for d in lw.draws
    ]
    no_shift_released = [
        cand_all[k] for k in no_shift_ident_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    q_ate_coh_rate = (
        float(np.mean([1.0 if _rec_dict(r, "metrics").get("query_ate_coherent") else 0.0 for r in no_shift_released]))
        if no_shift_released
        else None
    )

    # Binary arms
    bin_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.outcome_type == "binary"
        for d in lw.draws
    ]
    f1_bin_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.family_id == "f1_skewed_bin"
        for d in lw.draws
    ]
    g3_bin_brier = _paired_law_mean(
        cand_all, base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_excess_brier"), floor=1e-6
    )
    g3_f1_bin_brier = _paired_law_mean(
        cand_all, base_all, f1_bin_keys, lambda r: _rec_dict(r, "metrics").get("binary_excess_brier"), floor=1e-6
    )
    g3_bin_ece = _paired_law_mean(
        cand_all, base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_ece"), floor=1e-4
    )
    g3_bin_brier_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_excess_brier"), floor=1e-6
    )
    g3_bin_ece_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_ece"), floor=1e-4
    )
    g3_bin_bias_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_marginal_bias"), floor=1e-4
    )
    g3_bin_brier_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_excess_brier"), floor=1e-6
    )
    g3_bin_ece_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_ece"), floor=1e-4
    )
    g3_bin_bias_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, bin_ident_keys, lambda r: _rec_dict(r, "metrics").get("binary_marginal_bias"), floor=1e-4
    )
    bin_released = [
        cand_all[k] for k in bin_ident_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    bin_slope_mean, _ = _law_mean_metric(bin_released, lambda r: _rec_dict(r, "metrics").get("binary_slope_mean"))
    bin_bias_mean, _ = _law_mean_metric(bin_released, lambda r: _rec_dict(r, "metrics").get("binary_marginal_bias"))
    bin_degen_count = sum(1 for r in bin_released if _rec_dict(r, "metrics").get("binary_degenerate_arm", False))

    # Continuous arms
    cont_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.outcome_type == "continuous"
        for d in lw.draws
    ]
    cont_clean_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible
        and lw.outcome_type == "continuous"
        and lw.evaluation_group in ("wide_tabular", "negative_control")
        for d in lw.draws
    ]
    cont_f123_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible
        and lw.outcome_type == "continuous"
        and lw.stress_family in ("F1", "F2", "F3", "F7")
        for d in lw.draws
    ]
    g3_cont_rmse = _paired_law_mean(
        cand_all, base_all, cont_ident_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    g3_cont_clean_rmse = _paired_law_mean(
        cand_all, base_all, cont_clean_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    g3_cont_f123_rmse = _paired_law_mean(
        cand_all, base_all, cont_f123_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    g3_cont_rmse_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, cont_ident_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    g3_cont_clean_rmse_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, cont_clean_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    g3_cont_rmse_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, cont_ident_keys, lambda r: _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma"), floor=1e-4
    )
    cont_released = [
        cand_all[k] for k in cont_ident_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    cont_slope_mean, _ = _law_mean_metric(cont_released, lambda r: _rec_dict(r, "metrics").get("cont_slope_mean"))
    cont_bias_mean, _ = _law_mean_metric(cont_released, lambda r: _rec_dict(r, "metrics").get("arm_bias_scaled_sigma"))
    cont_degen_count = sum(1 for r in cont_released if _rec_dict(r, "metrics").get("cont_degenerate_arm", False))

    f1_hetero_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.family_id == "f1_hetero_heavy_cont"
        for d in lw.draws
    ]
    f1_q14_cand = _pooled_f1_hetero_quartile_error(
        [cand_all[k] for k in f1_hetero_keys if k in cand_all]
    )
    f1_q14_common_keys = (
        [
            k
            for k in f1_hetero_keys
            if k in cand_all
            and base_all is not None
            and k in base_all
            and _is_valid_released(cand_all[k])
            and _is_valid_released(base_all[k])
        ]
        if base_all is not None
        else []
    )
    f1_q14_cand_common = (
        _pooled_f1_hetero_quartile_error([cand_all[k] for k in f1_q14_common_keys])
        if f1_q14_common_keys
        else None
    )
    f1_q14_base_common = (
        _pooled_f1_hetero_quartile_error([base_all[k] for k in f1_q14_common_keys])
        if (base_all is not None and f1_q14_common_keys)
        else None
    )

    # RMST arms
    rmst_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.ate_feasible and lw.outcome_type == "rmst"
        for d in lw.draws
    ]
    g3_rmst_rmse = _paired_law_mean(
        cand_all, base_all, rmst_ident_keys, lambda r: _rec_dict(r, "metrics").get("rmst_rmse_horizon"), floor=1e-4
    )
    g3_rmst_rmse_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, rmst_ident_keys, lambda r: _rec_dict(r, "metrics").get("rmst_rmse_horizon"), floor=1e-4
    )
    g3_rmst_rmse_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, rmst_ident_keys, lambda r: _rec_dict(r, "metrics").get("rmst_rmse_horizon"), floor=1e-4
    )
    rmst_released = [
        cand_all[k] for k in rmst_ident_keys if k in cand_all and _is_valid_released(cand_all[k])
    ]
    rmst_slope_mean, _ = _law_mean_metric(rmst_released, lambda r: _rec_dict(r, "metrics").get("rmst_slope_mean"))
    rmst_bias_mean, _ = _law_mean_metric(rmst_released, lambda r: _rec_dict(r, "metrics").get("rmst_bias_horizon"))
    rmst_ece_mean, _ = _law_mean_metric(rmst_released, lambda r: _rec_dict(r, "metrics").get("rmst_ece_horizon"))
    rmst_degen_count = sum(1 for r in rmst_released if _rec_dict(r, "metrics").get("rmst_degenerate_arm", False))
    g3_primary_arm_vs_v35 = _paired_law_mean(
        cand_all, base_all, ident_keys, _gate5_arm_rmse, floor=1e-4
    )
    g3_primary_arm_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, ident_keys, _gate5_arm_rmse, floor=1e-4
    )
    g3_rmst_slope_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, rmst_ident_keys, lambda r: _rec_dict(r, "metrics").get("rmst_slope_mean"), floor=1e-4
    )
    rmst_slope_in_band = bool(
        rmst_slope_mean is not None
        and thr["rmst_slope_min"] - 1e-12 <= rmst_slope_mean <= thr["rmst_slope_max"] + 1e-12
    )
    rmst_slope_common_r10_in_band = bool(
        g3_rmst_slope_vs_r10["cand_common"] is not None
        and thr["rmst_slope_min"] - 1e-12
        <= float(g3_rmst_slope_vs_r10["cand_common"])
        <= thr["rmst_slope_max"] + 1e-12
    )

    def _r10_bin_calib_check(paired: Mapping[str, Any], cap: float, nd_max: float) -> bool:
        if paired["common_n_draws"] <= 0:
            return False
        delta = paired["abs_delta"]
        cc = paired["cand_common"]
        bc = paired["base_common"]
        if delta is None or cc is None or bc is None:
            return False
        if float(delta) < 0.0:
            return True
        return bool(
            float(cc) <= cap + 1e-12
            and float(bc) <= cap + 1e-12
            and float(delta) <= nd_max + 1e-12
        )

    g3_checks = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "ident_complete_release_100pct": bool(cand_complete_ident),
        "zero_nonfinite_required_metrics": bool(zero_nonfinite_required_metrics),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "hard_coherence_and_domain_100pct": released_hard_coherence_100pct,
        "query_ate_coherence": (
            True
            if not no_shift_ident_keys
            else (q_ate_coh_rate is not None and q_ate_coh_rate >= thr["query_ate_coh_min"] - 1e-12)
        ),
        "bin_brier_le_base": (
            True
            if not bin_ident_keys
            else (
                g3_bin_brier["common_n_draws"] > 0
                and g3_bin_brier["abs_delta"] is not None
                and g3_bin_brier["abs_delta"] <= 0.0
            )
        )
        if v35_baseline_valid
        else False,
        "bin_f1_brier_gain": (
            True
            if not f1_bin_keys
            else (
                g3_f1_bin_brier["common_n_draws"] > 0
                and g3_f1_bin_brier["rel_improvement"] is not None
                and g3_f1_bin_brier["rel_improvement"] >= thr["bin_f1_brier_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "bin_ece": (
            True
            if not bin_ident_keys
            else (g3_bin_ece["cand_full"] is not None and g3_bin_ece["cand_full"] <= thr["bin_ece_max"] + 1e-12)
        ),
        "bin_ece_beats_base": (
            True
            if not bin_ident_keys
            else (
                g3_bin_ece["common_n_draws"] > 0
                and g3_bin_ece["abs_delta"] is not None
                and g3_bin_ece["abs_delta"] < 0.0
            )
        )
        if v35_baseline_valid
        else False,
        "bin_slope_and_0_degen": (
            True
            if not bin_ident_keys
            else (
                bin_degen_count == 0
                and bin_slope_mean is not None
                and thr["bin_slope_min"] - 1e-12 <= bin_slope_mean <= thr["bin_slope_max"] + 1e-12
            )
        ),
        "bin_marginal_bias": (
            True
            if not bin_ident_keys
            else (bin_bias_mean is not None and bin_bias_mean <= thr["bin_bias_max"] + 1e-12)
        ),
        "cont_rmse_le_base": (
            True
            if not cont_ident_keys
            else (
                g3_cont_rmse["common_n_draws"] > 0
                and g3_cont_rmse["abs_delta"] is not None
                and g3_cont_rmse["abs_delta"] <= 0.0
            )
        )
        if v35_baseline_valid
        else False,
        "cont_clean_non_degrad": (
            True
            if not cont_clean_keys
            else (
                g3_cont_clean_rmse["common_n_draws"] > 0
                and g3_cont_clean_rmse["rel_improvement"] is not None
                and g3_cont_clean_rmse["rel_improvement"] >= thr["cont_clean_min_rel"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "cont_f123_beats_base": (
            True
            if not cont_f123_keys
            else (
                g3_cont_f123_rmse["common_n_draws"] > 0
                and g3_cont_f123_rmse["abs_delta"] is not None
                and g3_cont_f123_rmse["abs_delta"] < 0.0
            )
        )
        if v35_baseline_valid
        else False,
        "cont_slope_and_0_degen": (
            True
            if not cont_ident_keys
            else (
                cont_degen_count == 0
                and cont_slope_mean is not None
                and thr["cont_slope_min"] - 1e-12 <= cont_slope_mean <= thr["cont_slope_max"] + 1e-12
            )
        ),
        "cont_bias": (
            True
            if not cont_ident_keys
            else (cont_bias_mean is not None and cont_bias_mean <= thr["cont_bias_max"] + 1e-12)
        ),
        "cont_f1_q14_beats_base": (
            True
            if not f1_hetero_keys
            else (
                f1_q14_cand_common is not None
                and f1_q14_base_common is not None
                and f1_q14_cand_common["n_draws"] > 0
                and f1_q14_base_common["n_draws"] > 0
                and (not f1_q14_cand_common["degenerate"])
                and f1_q14_cand_common["value"] is not None
                and f1_q14_base_common["value"] is not None
                and f1_q14_cand_common["value"] < f1_q14_base_common["value"]
            )
        )
        if v35_baseline_valid
        else False,
        "rmst_rmse_beats_base": (
            True
            if not rmst_ident_keys
            else (
                g3_rmst_rmse["common_n_draws"] > 0
                and g3_rmst_rmse["abs_delta"] is not None
                and g3_rmst_rmse["abs_delta"] < 0.0
            )
        )
        if v35_baseline_valid
        else False,
        "rmst_slope_and_0_degen": (
            True
            if not rmst_ident_keys
            else (rmst_degen_count == 0 and rmst_slope_in_band)
        ),
        "rmst_bias": (
            True
            if not rmst_ident_keys
            else (rmst_bias_mean is not None and rmst_bias_mean <= thr["rmst_bias_max"] + 1e-12)
        ),
        "rmst_ece": (
            True
            if not rmst_ident_keys
            else (rmst_ece_mean is not None and rmst_ece_mean <= thr["rmst_ece_max"] + 1e-12)
        ),
        # Dual-baseline vs promoted default round10_unified (f8da70f6)
        "r10_bin_ece_improved": (
            True
            if not bin_ident_keys
            else _r10_bin_calib_check(
                g3_bin_ece_vs_r10, thr["bin_ece_max"], thr["r10_bin_cap_non_degrad_max"]
            )
        )
        if r10_baseline_valid
        else False,
        "r10_bin_marginal_bias_improved": (
            True
            if not bin_ident_keys
            else _r10_bin_calib_check(
                g3_bin_bias_vs_r10, thr["bin_bias_max"], thr["r10_bin_cap_non_degrad_max"]
            )
        )
        if r10_baseline_valid
        else False,
        "r10_cont_rmse_non_degrad": (
            True
            if not cont_ident_keys
            else (
                g3_cont_rmse_vs_r10["common_n_draws"] > 0
                and g3_cont_rmse_vs_r10["rel_improvement"] is not None
                and g3_cont_rmse_vs_r10["rel_improvement"] >= thr["r10_cont_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_rmst_rmse_non_degrad": (
            True
            if not rmst_ident_keys
            else (
                g3_rmst_rmse_vs_r10["common_n_draws"] > 0
                and g3_rmst_rmse_vs_r10["rel_improvement"] is not None
                and g3_rmst_rmse_vs_r10["rel_improvement"] >= thr["r10_rmst_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_rmst_slope_non_worse": (
            True
            if not rmst_ident_keys
            else (
                g3_rmst_slope_vs_r10["common_n_draws"] > 0
                and g3_rmst_slope_vs_r10["cand_common"] is not None
                and g3_rmst_slope_vs_r10["base_common"] is not None
                and (
                    (rmst_slope_in_band and rmst_slope_common_r10_in_band)
                    or abs(float(g3_rmst_slope_vs_r10["cand_common"]) - 1.0)
                    <= abs(float(g3_rmst_slope_vs_r10["base_common"]) - 1.0) + 1e-12
                )
            )
        )
        if r10_baseline_valid
        else False,
    }
    g3_pass = bool(all(v is True for v in g3_checks.values()))

    # --- GATE 4: ATE Feasibility Abstention, Literal Primary Reason Recall (R9-03), & Sharp Bounds ---
    fpr_ate = float(len(false_ate_abstentions) / len(ident_keys)) if ident_keys else 0.0
    per_trap_reqs = thr["per_trap_min_recall"]
    overall_trap_recall, overall_trap_any_abstain, per_trap_stats, _ = _compute_trap_recall_stats(
        cand_all, factual_laws, per_trap_reqs
    )
    n_trap_draws_total = sum(int(v["n_draws"]) for v in per_trap_stats.values())
    n_trap_reason_matched_total = sum(int(v["n_reason_matched"]) for v in per_trap_stats.values())
    overall_trap_recall_wilson = _wilson_ci95(n_trap_reason_matched_total, n_trap_draws_total)

    v35_overall_trap_recall: float | None = None
    if base_all is not None:
        v35_overall_trap_recall, _, _, _ = _compute_trap_recall_stats(
            base_all, factual_laws, per_trap_reqs
        )
    r10_overall_trap_recall: float | None = None
    r10_per_trap_stats: dict[str, dict[str, Any]] | None = None
    if r10_base_all is not None:
        r10_overall_trap_recall, _, r10_per_trap_stats, _ = _compute_trap_recall_stats(
            r10_base_all, factual_laws, per_trap_reqs
        )
    r9_overall_trap_recall: float | None = None
    r9_per_trap_stats: dict[str, dict[str, Any]] | None = None
    if r9_base_all is not None:
        r9_overall_trap_recall, _, r9_per_trap_stats, _ = _compute_trap_recall_stats(
            r9_base_all, factual_laws, per_trap_reqs
        )

    fabricated_cont_count = 0
    regime_a_strat_violations = 0
    for k in factual_keys:
        r = cand_all.get(k)
        if r is None:
            continue
        ib = _rec_dict(r, "diagnostics").get("identification_bounds")
        val_d = _rec_dict(r, "validation")
        dec_d = _rec_dict(r, "decision")
        ora_d = _rec_dict(r, "oracle")
        if val_d.get("fabricated_cont_bound", False):
            fabricated_cont_count += 1
        elif r.get("outcome_type") == "continuous" and isinstance(ib, Mapping):
            if any(
                ib.get(bk) is not None
                for bk in (
                    "manski_ate_bound",
                    "manski_ate_ci_bound",
                    "stratified_ate_bound",
                    "stratified_ate_ci_bound",
                    "identified_set_ci_bound",
                    "ate_bound_low",
                    "ate_bound_high",
                )
            ):
                fabricated_cont_count += 1
        if val_d.get("regime_a_strat_violation", False):
            regime_a_strat_violations += 1
        elif (
            dec_d.get("abstained", False)
            and isinstance(ib, Mapping)
            and (
                ib.get("regime") == "A"
                or (
                    bool(ora_d.get("structurally_identified", True))
                    and not bool(ora_d.get("ate_feasible", True))
                )
            )
            and ib.get("stratified_ate_bound") is not None
        ):
            regime_a_strat_violations += 1

    # P1-05: Construct Manski & stratified CI coverage denominators from the FULL registered
    # bounded-law roster (absent or non-S1 bounded traps count as explicit 0.0 misses, NEVER skipped!).
    bounded_trap_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if (not lw.ate_feasible) and lw.outcome_type in ("binary", "rmst")
        for d in lw.draws
    ]
    bounded_wall_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if (not lw.structurally_identified) and lw.outcome_type in ("binary", "rmst")
        for d in lw.draws
    ]
    has_bounded_traps = bool(bounded_trap_keys)
    has_bounded_walls = bool(bounded_wall_keys)
    manski_ci_hits: list[float] = []
    manski_wall_inconsistent_count = 0
    for k in bounded_trap_keys:
        r = cand_all.get(k)
        cov_m, cons_m = _verify_manski_ci_coverage_and_consistency(r)
        if not cons_m:
            manski_wall_inconsistent_count += 1
        manski_ci_hits.append(1.0 if (cov_m and cons_m) else 0.0)
    strat_ci_hits: list[float] = []
    for k in bounded_wall_keys:
        r = cand_all.get(k)
        if r is not None and _is_valid_s1(r):
            we = _extract_wall_eval(r)
            if we is None or we.get("evidence_consistent") is not True:
                manski_wall_inconsistent_count += 1
            strat_ci_hits.append(
                1.0
                if (we is not None and we.get("evidence_consistent") is True and we.get("ci_covers_ate_pop") is True)
                else 0.0
            )
        else:
            strat_ci_hits.append(0.0)
    n_manski_ci_draws = len(manski_ci_hits)
    n_manski_ci_covered = int(sum(manski_ci_hits))
    n_strat_ci_draws = len(strat_ci_hits)
    n_strat_ci_covered = int(sum(strat_ci_hits))
    manski_ci_cov = float(np.mean(manski_ci_hits)) if manski_ci_hits else None
    strat_ci_cov = float(np.mean(strat_ci_hits)) if strat_ci_hits else None
    manski_ci_wilson = _wilson_ci95(n_manski_ci_covered, n_manski_ci_draws)
    strat_ci_wilson = _wilson_ci95(n_strat_ci_covered, n_strat_ci_draws)

    wall_laws = [lw for lw in factual_laws if not lw.structurally_identified]
    wall_summary: dict[str, dict[str, Any]] = {}
    all_wall_hard_pass = True
    all_wall_mean_pass = True
    for lw in wall_laws:
        keys_w = [f"{lw.law_id}__d{d}__factual" for d in lw.draws]
        evals = [_extract_wall_eval(cand_all[k]) for k in keys_w if k in cand_all]
        n_hard = sum(1 for e in evals if e and e.get("hard_pass"))
        present_evals = [e for e in evals if e and e.get("present")]
        if len(evals) == len(keys_w) and len(present_evals) == len(keys_w):
            mean_w_star = float(np.mean([e["w_ratio_star"] for e in present_evals]))
            mean_w_manski = float(np.mean([e["w_ratio_manski"] for e in present_evals]))
            mean_jacc = float(np.mean([e["jaccard"] for e in present_evals]))
            mean_pass = bool(mean_w_manski <= 0.50 + 1e-12 and mean_w_star <= 1.75 + 1e-12 and mean_jacc >= 0.60 - 1e-12)
        else:
            mean_w_star = None
            mean_w_manski = None
            mean_jacc = None
            mean_pass = False
        hard_ok = n_hard == len(keys_w)
        all_wall_hard_pass = all_wall_hard_pass and hard_ok
        all_wall_mean_pass = all_wall_mean_pass and mean_pass
        wall_summary[lw.law_id] = {
            "n_hard_pass": n_hard,
            "n_draws": len(keys_w),
            "hard_pass_100pct": hard_ok,
            "mean_w_ratio_manski": mean_w_manski,
            "mean_w_ratio_star": mean_w_star,
            "mean_jaccard": mean_jacc,
            "mean_sharpness_pass": mean_pass,
        }

    ident_fp_warn_num = 0
    ident_fp_warn_den = 0
    wall_unsup_tp = 0
    wall_unsup_tot = 0
    wall_sup_tn = 0
    wall_sup_tot = 0
    q_mask_missing_count = 0
    for k in ident_keys:
        r = cand_all.get(k)
        if r is None:
            q_mask_missing_count += 1
            continue
        nq_i = r.get("n_q")
        auth_i = canon_authority_by_key.get(k)
        if type(nq_i) is not int or nq_i < 1:
            q_mask_missing_count += 1
            continue
        if auth_i and "n_q" in auth_i and int(nq_i) != int(auth_i["n_q"]):
            q_mask_missing_count += 1
            continue
        qm_valid = _validate_strict_bool_mask(
            _rec_dict(r, "arrays").get("query_structural_supported"), expected_len=nq_i
        )
        if qm_valid is None:
            q_mask_missing_count += 1
            continue
        arr = np.asarray(qm_valid, dtype=bool)
        ident_fp_warn_num += int(np.sum(~arr))
        ident_fp_warn_den += int(arr.size)
    for lw in wall_laws:
        for d in lw.draws:
            kw = f"{lw.law_id}__d{d}__factual"
            r = cand_all.get(kw)
            if r is None:
                q_mask_missing_count += 1
                continue
            nq_w = r.get("n_q")
            auth_w = canon_authority_by_key.get(kw)
            if type(nq_w) is not int or nq_w < 1:
                q_mask_missing_count += 1
                continue
            if auth_w and "n_q" in auth_w and int(nq_w) != int(auth_w["n_q"]):
                q_mask_missing_count += 1
                continue
            arrs_w = _rec_dict(r, "arrays")
            qm_w = _validate_strict_bool_mask(arrs_w.get("query_structural_supported"), expected_len=nq_w)
            om_w = _validate_strict_bool_mask(arrs_w.get("unsupported_query_mask"), expected_len=nq_w)
            if qm_w is None or om_w is None:
                q_mask_missing_count += 1
                continue
            if auth_w and auth_w.get("unsupported_query_mask") is not None and om_w != auth_w["unsupported_query_mask"]:
                q_mask_missing_count += 1
                continue
            pred_sup = np.asarray(qm_w, dtype=bool)
            true_unsup = np.asarray(om_w, dtype=bool)
            wall_unsup_tp += int(np.sum((~pred_sup) & true_unsup))
            wall_unsup_tot += int(np.sum(true_unsup))
            wall_sup_tn += int(np.sum(pred_sup & (~true_unsup)))
            wall_sup_tot += int(np.sum(~true_unsup))

    ident_false_warn_rate = (
        float(ident_fp_warn_num / ident_fp_warn_den) if ident_fp_warn_den > 0 else None
    )
    wall_unsup_recall = (
        float(wall_unsup_tp / wall_unsup_tot) if wall_unsup_tot > 0 else None
    )
    wall_sup_spec = float(wall_sup_tn / wall_sup_tot) if wall_sup_tot > 0 else None

    r10_traps_complete = bool(
        r10_base_all is not None
        and all(
            k in r10_base_all
            and isinstance(r10_base_all[k], Mapping)
            and r10_base_all[k].get("status") == "ok"
            for k in trap_keys
        )
    )
    g4_checks = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "factual_complete_and_valid": bool(
            len(missing_factual) == 0
            and len(error_factual) == 0
            and n_errors_effective == 0
            and len(invalid_state_factual) == 0
            and len(metric_failed_factual) == 0
        ),
        "zero_nonfinite_required_metrics": bool(zero_nonfinite_required_metrics),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "exact_zero_false_ate_abstention": (
            len(false_ate_abstentions) == 0
            and len(missing_factual) == 0
            and len(error_factual) == 0
            and n_errors_effective == 0
        ),
        "overall_trap_reason_recall": overall_trap_recall >= thr["overall_trap_recall_min"] - 1e-12,
        "per_trap_reason_recall_all_pass": all(v["passed"] for v in per_trap_stats.values()),
        "manski_wall_evidence_consistent": bool(manski_wall_inconsistent_count == 0),
        "manski_ci_cov": (
            True
            if not has_bounded_traps
            else (manski_ci_cov is not None and manski_ci_cov >= thr["manski_ci_cov_min"] - 1e-12)
        ),
        "stratified_ci_cov": (
            True
            if not has_bounded_walls
            else (strat_ci_cov is not None and strat_ci_cov >= thr["strat_ci_cov_min"] - 1e-12)
        ),
        "zero_fabricated_continuous_bounds": fabricated_cont_count == 0,
        "regime_a_no_stratified_bound": regime_a_strat_violations == 0,
        "wall_hard_per_draw_100pct": all_wall_hard_pass,
        "wall_mean_sharpness_pass": all_wall_mean_pass,
        "query_support_ident_false_warn": (
            True
            if not ident_keys
            else (
                q_mask_missing_count == 0
                and ident_false_warn_rate is not None
                and ident_false_warn_rate <= thr["ident_false_warn_max"] + 1e-12
            )
        ),
        "query_support_wall_unsup_recall": (
            True
            if not wall_laws
            else (
                q_mask_missing_count == 0
                and wall_unsup_recall is not None
                and wall_unsup_recall >= thr["wall_unsup_recall_min"] - 1e-12
            )
        ),
        "query_support_wall_sup_spec": (
            True
            if not wall_laws
            else (
                q_mask_missing_count == 0
                and wall_sup_spec is not None
                and wall_sup_spec >= thr["wall_sup_spec_min"] - 1e-12
            )
        ),
        # Dual-baseline vs promoted default round10_unified (f8da70f6)
        "r10_trap_reason_recall_non_worse": (
            True
            if not trap_keys
            else (
                r10_traps_complete
                and r10_overall_trap_recall is not None
                and overall_trap_recall >= r10_overall_trap_recall - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
    }
    g4_pass = bool(all(v is True for v in g4_checks.values()))

    # --- GATE 5: Whole-Modality Missingness, Capture-State Shift, & Numeric-Note Controls ---
    f2_mnar_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.stress_family == "F2" and not lw.has_unseen_capture_shift
        for d in lw.draws
    ]
    g5_f2_ate = _paired_law_mean(
        cand_all, base_all, f2_mnar_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g5_f2_arm = _paired_law_mean(
        cand_all, base_all, f2_mnar_keys, _gate5_arm_rmse, floor=1e-4
    )
    f2_mnar_cov_vals = [
        1.0
        if (
            _recomputed_released_ci_covers(cand_all[k]) is True
            and _rec_dict(cand_all[k], "metrics").get("ci_covers") is True
        )
        else 0.0
        for k in f2_mnar_keys
        if k in cand_all and _is_valid_released(cand_all[k])
    ]
    f2_mnar_cov = float(np.mean(f2_mnar_cov_vals)) if f2_mnar_cov_vals else None
    f2_mnar_cov_wilson = _wilson_ci95(int(sum(f2_mnar_cov_vals)), len(f2_mnar_cov_vals))

    f2_cap_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.stress_family == "F2" and lw.has_unseen_capture_shift
        for d in lw.draws
    ]
    cap_tp = cap_fn = cap_fp = cap_tn = 0
    cap_missing = 0
    cap_bi_ok_count = 0
    cap_bi_max_diff: float | None = 0.0 if f2_cap_keys else None
    cap_bi_issues: dict[str, str] = {}
    for k in f2_cap_keys:
        r = cand_all.get(k)
        if r is None:
            cap_missing += 1
            cap_bi_issues[k] = "missing_record"
            continue
        nq_c = r.get("n_q")
        auth_c = canon_authority_by_key.get(k)
        if type(nq_c) is not int or nq_c < 2:
            cap_missing += 1
            cap_bi_issues[k] = "invalid_n_q"
            continue
        if auth_c and "n_q" in auth_c and int(nq_c) != int(auth_c["n_q"]):
            cap_missing += 1
            cap_bi_issues[k] = "n_q_authority_mismatch"
            continue
        arrs_c = _rec_dict(r, "arrays")
        pm_v = _validate_strict_bool_mask(
            arrs_c.get("unseen_modality_capture_query_mask"), expected_len=nq_c
        )
        tm_v = _validate_strict_bool_mask(
            arrs_c.get("unseen_capture_query_mask"), expected_len=nq_c
        )
        if pm_v is None or tm_v is None:
            cap_missing += 1
            cap_bi_issues[k] = "missing_or_invalid_capture_mask"
            continue
        if auth_c and auth_c.get("unseen_capture_query_mask") is not None and tm_v != auth_c["unseen_capture_query_mask"]:
            cap_missing += 1
            cap_bi_issues[k] = "unseen_capture_query_mask_authority_mismatch"
            continue
        p_arr = np.asarray(pm_v, dtype=bool)
        t_arr = np.asarray(tm_v, dtype=bool)
        cap_tp += int(np.sum(p_arr & t_arr))
        cap_fn += int(np.sum((~p_arr) & t_arr))
        cap_fp += int(np.sum(p_arr & (~t_arr)))
        cap_tn += int(np.sum((~p_arr) & (~t_arr)))
        # P1-06: Independently verify exact 0.0 shared-row equality AND authenticated prefix study digest!
        bi_ok, bi_diff, bi_reason = _verify_capture_shift_batch_indep_record(
            r,
            expected_prefix_study_input_digest=exp_prefix_digests_by_key.get(k),
        )
        if bi_ok:
            cap_bi_ok_count += 1
        else:
            cap_bi_issues[k] = bi_reason
        if bi_diff is None:
            cap_bi_max_diff = None
        elif cap_bi_max_diff is not None:
            cap_bi_max_diff = max(cap_bi_max_diff, float(bi_diff))
    cap_recall = float(cap_tp / (cap_tp + cap_fn)) if (cap_tp + cap_fn) > 0 else None
    cap_fpr = float(cap_fp / (cap_fp + cap_tn)) if (cap_fp + cap_tn) > 0 else None
    cap_batch_indep_ok = bool(
        (not f2_cap_keys)
        or (
            cap_missing == 0
            and cap_bi_ok_count == len(f2_cap_keys)
            and cap_bi_max_diff == 0.0
        )
    )

    f3_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.stress_family == "F3"
        for d in lw.draws
    ]
    g5_f3_ate = _paired_law_mean(
        cand_all, base_all, f3_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g5_f3_arm = _paired_law_mean(
        cand_all, base_all, f3_keys, _gate5_arm_rmse, floor=1e-4
    )
    num_mixed_laws = [lw for lw in num_laws if _law_numeric_unit_regime_raw(lw) == "mixed_si"]
    num_single_laws = [lw for lw in num_laws if _law_numeric_unit_regime_raw(lw) == "single_unit"]
    num_mixed_fact_keys = [
        f"{lw.law_id}__d{d}__factual" for lw in num_mixed_laws for d in lw.draws
    ]
    num_single_fact_keys = [
        f"{lw.law_id}__d{d}__factual" for lw in num_single_laws for d in lw.draws
    ]
    g5_f3_num_arm_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_pehe_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_mixed_arm_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_mixed_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_mixed_pehe_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_mixed_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_single_arm_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_single_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_single_pehe_vs_v35 = _paired_law_mean(
        cand_all, base_all, num_single_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_arm_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_pehe_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_mixed_arm_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_mixed_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_mixed_pehe_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_mixed_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_single_arm_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_single_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_single_pehe_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, num_single_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )
    g5_f3_num_arm_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, num_fact_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f3_num_pehe_vs_r9 = _paired_law_mean(
        cand_all, r9_base_all, num_fact_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled"), floor=1e-4
    )

    f7_ident_keys = [
        f"{lw.law_id}__d{d}__factual"
        for lw in factual_laws
        if lw.stress_family == "F7" and lw.ate_feasible
        for d in lw.draws
    ]
    g5_f7_ate = _paired_law_mean(
        cand_all, base_all, f7_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g5_f7_arm = _paired_law_mean(
        cand_all, base_all, f7_ident_keys, _gate5_arm_rmse, floor=1e-4
    )
    g5_f7_ate_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, f7_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled"), floor=1e-4
    )
    g5_f7_arm_vs_r10 = _paired_law_mean(
        cand_all, r10_base_all, f7_ident_keys, _gate5_arm_rmse, floor=1e-4
    )

    num_expected = len(num_fact_keys)
    num_active_count = sum(
        1
        for k in num_fact_keys
        if k in cand_all and _rec_dict(cand_all[k], "diagnostics").get("neural_numeric_active") is True
    )

    def _ablation_delta_over_laws(
        sub_laws: Sequence[Any], ctrl_suffix: str, metric_fn: Any
    ) -> dict[str, Any]:
        exp_draws = sum(len(lw.draws) for lw in sub_laws)
        by_law: dict[str, dict[str, Any]] = {}
        law_f_means: list[float] = []
        law_c_means: list[float] = []
        total_paired = 0
        all_complete = True
        for lw in sub_laws:
            lf, lc = [], []
            for d in lw.draws:
                fk = f"{lw.law_id}__d{d}__factual"
                ck = f"{lw.law_id}__d{d}__{ctrl_suffix}"
                rf = cand_all.get(fk)
                rc = cand_all.get(ck)
                if rf is not None and rc is not None and _is_valid_released(rf) and _is_valid_released(rc):
                    vf = metric_fn(rf)
                    vc = metric_fn(rc)
                    if vf is not None and vc is not None and math.isfinite(float(vf)) and math.isfinite(float(vc)):
                        lf.append(float(vf))
                        lc.append(float(vc))
            total_paired += len(lf)
            if len(lf) == len(lw.draws) and lf:
                fm_l = float(np.mean(lf))
                cm_l = float(np.mean(lc))
                law_f_means.append(fm_l)
                law_c_means.append(cm_l)
                by_law[lw.law_id] = {
                    "n_paired": len(lf),
                    "n_expected": len(lw.draws),
                    "factual_mean": fm_l,
                    "ctrl_mean": cm_l,
                    "rel_reduction": _rel_improvement(cm_l, fm_l, floor=1e-4),
                }
            else:
                all_complete = False
                by_law[lw.law_id] = {
                    "n_paired": len(lf),
                    "n_expected": len(lw.draws),
                    "factual_mean": float(np.mean(lf)) if lf else None,
                    "ctrl_mean": float(np.mean(lc)) if lc else None,
                    "rel_reduction": None,
                }
        if exp_draws == 0 or not all_complete or not law_f_means:
            return {
                "n_paired": total_paired,
                "n_expected": exp_draws,
                "factual_mean": float(np.mean(law_f_means)) if law_f_means else None,
                "ctrl_mean": float(np.mean(law_c_means)) if law_c_means else None,
                "rel_reduction": None,
                "by_law": by_law,
            }
        fm = float(np.mean(law_f_means))
        cm = float(np.mean(law_c_means))
        return {
            "n_paired": total_paired,
            "n_expected": exp_draws,
            "factual_mean": fm,
            "ctrl_mean": cm,
            "rel_reduction": _rel_improvement(cm, fm, floor=1e-4),
            "by_law": by_law,
        }

    num_db_arm = _ablation_delta_over_laws(num_laws, "numeric_digit_blind", _gate5_arm_rmse)
    num_db_pehe = _ablation_delta_over_laws(
        num_laws, "numeric_digit_blind", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )
    num_vr_arm = _ablation_delta_over_laws(num_laws, "numeric_value_rand", _gate5_arm_rmse)
    num_vr_pehe = _ablation_delta_over_laws(
        num_laws, "numeric_value_rand", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )

    num_mixed_db_arm = _ablation_delta_over_laws(num_mixed_laws, "numeric_digit_blind", _gate5_arm_rmse)
    num_mixed_db_pehe = _ablation_delta_over_laws(
        num_mixed_laws, "numeric_digit_blind", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )
    num_mixed_vr_arm = _ablation_delta_over_laws(num_mixed_laws, "numeric_value_rand", _gate5_arm_rmse)
    num_mixed_vr_pehe = _ablation_delta_over_laws(
        num_mixed_laws, "numeric_value_rand", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )

    num_single_db_arm = _ablation_delta_over_laws(num_single_laws, "numeric_digit_blind", _gate5_arm_rmse)
    num_single_db_pehe = _ablation_delta_over_laws(
        num_single_laws, "numeric_digit_blind", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )
    num_single_vr_arm = _ablation_delta_over_laws(num_single_laws, "numeric_value_rand", _gate5_arm_rmse)
    num_single_vr_pehe = _ablation_delta_over_laws(
        num_single_laws, "numeric_value_rand", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )

    num_bin_laws = [lw for lw in num_laws if lw.outcome_type == "binary"]
    num_bin_db_arm = _ablation_delta_over_laws(num_bin_laws, "numeric_digit_blind", _gate5_arm_rmse)
    num_bin_db_pehe = _ablation_delta_over_laws(
        num_bin_laws, "numeric_digit_blind", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )
    num_bin_vr_arm = _ablation_delta_over_laws(num_bin_laws, "numeric_value_rand", _gate5_arm_rmse)
    num_bin_vr_pehe = _ablation_delta_over_laws(
        num_bin_laws, "numeric_value_rand", lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
    )

    g5_checks = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "ident_complete_release_100pct": bool(cand_complete_ident),
        "zero_nonfinite_required_metrics": bool(zero_nonfinite_required_metrics),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "f2_mnar_ate_gain": (
            True
            if not f2_mnar_keys
            else (
                g5_f2_ate["common_n_draws"] > 0
                and g5_f2_ate["rel_improvement"] is not None
                and g5_f2_ate["rel_improvement"] >= thr["f2_mnar_ate_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f2_mnar_arm_rmse_gain": (
            True
            if not f2_mnar_keys
            else (
                g5_f2_arm["common_n_draws"] > 0
                and g5_f2_arm["rel_improvement"] is not None
                and g5_f2_arm["rel_improvement"] >= thr["f2_mnar_arm_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f2_mnar_ci_cov": (
            True
            if not f2_mnar_keys
            else (f2_mnar_cov is not None and f2_mnar_cov >= thr["f2_mnar_ci_cov_min"] - 1e-12)
        ),
        "f2_capture_shift": (
            True
            if not f2_cap_keys
            else (
                cap_missing == 0
                and cap_recall is not None
                and cap_fpr is not None
                and cap_recall >= thr["cap_shift_recall_min"] - 1e-12
                and cap_fpr == 0.0
                and cap_batch_indep_ok
            )
        ),
        "f2_capture_shift_batch_indep": bool(cap_batch_indep_ok),
        "f3_ate_gain": (
            True
            if not f3_keys
            else (
                g5_f3_ate["common_n_draws"] > 0
                and g5_f3_ate["rel_improvement"] is not None
                and g5_f3_ate["rel_improvement"] >= thr["f3_ate_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f3_arm_rmse_gain": (
            True
            if not f3_keys
            else (
                g5_f3_arm["common_n_draws"] > 0
                and g5_f3_arm["rel_improvement"] is not None
                and g5_f3_arm["rel_improvement"] >= thr["f3_arm_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f7_ate_gain": (
            True
            if not f7_ident_keys
            else (
                g5_f7_ate["common_n_draws"] > 0
                and g5_f7_ate["rel_improvement"] is not None
                and g5_f7_ate["rel_improvement"] >= thr["f7_ate_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f7_arm_rmse_gain": (
            True
            if not f7_ident_keys
            else (
                g5_f7_arm["common_n_draws"] > 0
                and g5_f7_arm["rel_improvement"] is not None
                and g5_f7_arm["rel_improvement"] >= thr["f7_arm_gain_min"] - 1e-12
            )
        )
        if v35_baseline_valid
        else False,
        "f3_numeric_active_100pct": (num_expected == 0 or num_active_count == num_expected),
        "f3_numeric_digit_blind_arm": (
            True
            if num_expected == 0
            else (
                num_db_arm["rel_reduction"] is not None
                and num_db_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_digit_blind_pehe": (
            True
            if num_expected == 0
            else (
                num_db_pehe["rel_reduction"] is not None
                and num_db_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_value_rand_arm": (
            True
            if num_expected == 0
            else (
                num_vr_arm["rel_reduction"] is not None
                and num_vr_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_value_rand_pehe": (
            True
            if num_expected == 0
            else (
                num_vr_pehe["rel_reduction"] is not None
                and num_vr_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_mixed_digit_blind_arm": (
            True
            if not num_mixed_laws
            else (
                num_mixed_db_arm["rel_reduction"] is not None
                and num_mixed_db_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_mixed_digit_blind_pehe": (
            True
            if not num_mixed_laws
            else (
                num_mixed_db_pehe["rel_reduction"] is not None
                and num_mixed_db_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_mixed_value_rand_arm": (
            True
            if not num_mixed_laws
            else (
                num_mixed_vr_arm["rel_reduction"] is not None
                and num_mixed_vr_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_mixed_value_rand_pehe": (
            True
            if not num_mixed_laws
            else (
                num_mixed_vr_pehe["rel_reduction"] is not None
                and num_mixed_vr_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_single_digit_blind_arm": (
            True
            if not num_single_laws
            else (
                num_single_db_arm["rel_reduction"] is not None
                and num_single_db_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_single_digit_blind_pehe": (
            True
            if not num_single_laws
            else (
                num_single_db_pehe["rel_reduction"] is not None
                and num_single_db_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_single_value_rand_arm": (
            True
            if not num_single_laws
            else (
                num_single_vr_arm["rel_reduction"] is not None
                and num_single_vr_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_single_value_rand_pehe": (
            True
            if not num_single_laws
            else (
                num_single_vr_pehe["rel_reduction"] is not None
                and num_single_vr_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_bin_digit_blind_arm": (
            True
            if not num_bin_laws
            else (
                num_bin_db_arm["rel_reduction"] is not None
                and num_bin_db_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_bin_digit_blind_pehe": (
            True
            if not num_bin_laws
            else (
                num_bin_db_pehe["rel_reduction"] is not None
                and num_bin_db_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_bin_value_rand_arm": (
            True
            if not num_bin_laws
            else (
                num_bin_vr_arm["rel_reduction"] is not None
                and num_bin_vr_arm["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        "f3_numeric_bin_value_rand_pehe": (
            True
            if not num_bin_laws
            else (
                num_bin_vr_pehe["rel_reduction"] is not None
                and num_bin_vr_pehe["rel_reduction"] >= thr["numeric_ablation_gain_min"] - 1e-12
            )
        ),
        # Dual-baseline vs promoted default round10_unified (f8da70f6)
        "r10_f3_numeric_mixed_arm_non_degrad": (
            True
            if not num_mixed_fact_keys
            else (
                g5_f3_num_mixed_arm_vs_r10["common_n_draws"] > 0
                and g5_f3_num_mixed_arm_vs_r10["rel_improvement"] is not None
                and g5_f3_num_mixed_arm_vs_r10["rel_improvement"]
                >= thr["r10_f3_numeric_mixed_arm_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_f3_numeric_mixed_pehe_non_degrad": (
            True
            if not num_mixed_fact_keys
            else (
                g5_f3_num_mixed_pehe_vs_r10["common_n_draws"] > 0
                and g5_f3_num_mixed_pehe_vs_r10["rel_improvement"] is not None
                and g5_f3_num_mixed_pehe_vs_r10["rel_improvement"]
                >= thr["r10_f3_numeric_mixed_pehe_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_f3_numeric_single_arm_gain": (
            True
            if not num_single_fact_keys
            else (
                g5_f3_num_single_arm_vs_r10["common_n_draws"] > 0
                and g5_f3_num_single_arm_vs_r10["rel_improvement"] is not None
                and g5_f3_num_single_arm_vs_r10["rel_improvement"]
                >= thr["r10_f3_numeric_single_arm_gain_min"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_f3_numeric_single_pehe_gain": (
            True
            if not num_single_fact_keys
            else (
                g5_f3_num_single_pehe_vs_r10["common_n_draws"] > 0
                and g5_f3_num_single_pehe_vs_r10["rel_improvement"] is not None
                and g5_f3_num_single_pehe_vs_r10["rel_improvement"]
                >= thr["r10_f3_numeric_single_pehe_gain_min"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_f7_ate_non_degrad": (
            True
            if not f7_ident_keys
            else (
                g5_f7_ate_vs_r10["common_n_draws"] > 0
                and g5_f7_ate_vs_r10["rel_improvement"] is not None
                and g5_f7_ate_vs_r10["rel_improvement"] >= thr["r10_f7_ate_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        "r10_f7_arm_rmse_non_degrad": (
            True
            if not f7_ident_keys
            else (
                g5_f7_arm_vs_r10["common_n_draws"] > 0
                and g5_f7_arm_vs_r10["rel_improvement"] is not None
                and g5_f7_arm_vs_r10["rel_improvement"] >= thr["r10_f7_arm_min_rel"] - 1e-12
            )
        )
        if r10_baseline_valid
        else False,
        # ASTRA11-M1-P0-02: Require non-empty common support on ALL V35 numeric subcomparisons
        # (all, mixed-SI, AND single-unit arm + PEHE) so zero V35 single-unit support fails Gate 5!
        "v35_f3_numeric_support_complete": (
            True
            if not num_laws
            else (
                (not num_fact_keys or (g5_f3_num_arm_vs_v35["common_n_draws"] > 0 and g5_f3_num_arm_vs_v35["rel_improvement"] is not None and g5_f3_num_pehe_vs_v35["common_n_draws"] > 0 and g5_f3_num_pehe_vs_v35["rel_improvement"] is not None))
                and (not num_mixed_fact_keys or (g5_f3_num_mixed_arm_vs_v35["common_n_draws"] > 0 and g5_f3_num_mixed_arm_vs_v35["rel_improvement"] is not None and g5_f3_num_mixed_pehe_vs_v35["common_n_draws"] > 0 and g5_f3_num_mixed_pehe_vs_v35["rel_improvement"] is not None))
                and (not num_single_fact_keys or (g5_f3_num_single_arm_vs_v35["common_n_draws"] > 0 and g5_f3_num_single_arm_vs_v35["rel_improvement"] is not None and g5_f3_num_single_pehe_vs_v35["common_n_draws"] > 0 and g5_f3_num_single_pehe_vs_v35["rel_improvement"] is not None))
            )
        )
        if v35_baseline_valid
        else (False if base_all is not None else None),
    }
    g5_pass = bool(all(v is True for v in g5_checks.values()))

    # Per-law summary table — Astra Priority 7: STRICT PAIRED COMMON-SUPPORT comparisons
    # against V35, R10, and optional R9 (NEVER mixing unpaired released denominators!).
    per_law_rows: list[dict[str, Any]] = []
    for lw in factual_laws:
        l_keys = [f"{lw.law_id}__d{d}__factual" for d in lw.draws]
        c_recs = [cand_all[k] for k in l_keys if k in cand_all]
        c_ok = [r for r in c_recs if r.get("status") == "ok"]
        c_err = [r for r in c_recs if r.get("status") != "ok"]
        c_rel = [r for r in c_recs if _is_valid_released(r)]
        b_recs = [base_all[k] for k in l_keys if base_all is not None and k in base_all] if base_all else []
        b_rel = [r for r in b_recs if _is_valid_released(r)]
        r10_recs = [r10_base_all[k] for k in l_keys if r10_base_all is not None and k in r10_base_all] if r10_base_all else []
        r10_rel = [r for r in r10_recs if _is_valid_released(r)]
        r9_recs = [r9_base_all[k] for k in l_keys if r9_base_all is not None and k in r9_base_all] if r9_base_all else []
        r9_rel = [r for r in r9_recs if _is_valid_released(r)]

        n_ab_c = sum(1 for r in c_ok if _rec_dict(r, "decision").get("abstained"))
        n_open_c = sum(1 for r in c_rel if _rec_dict(r, "validation").get("state") == "S3")
        n_ab_b = sum(1 for r in b_recs if _rec_dict(r, "decision").get("abstained")) if base_all else None
        n_ab_r10 = sum(1 for r in r10_recs if _rec_dict(r, "decision").get("abstained")) if r10_base_all else None
        n_ab_r9 = sum(1 for r in r9_recs if _rec_dict(r, "decision").get("abstained")) if r9_base_all else None

        def _mean_or_none(rs: Sequence[Mapping[str, Any]], fn: Any) -> float | None:
            vs = []
            for r in rs:
                v = fn(r)
                if v is not None and math.isfinite(float(v)):
                    vs.append(float(v))
            return float(np.mean(vs)) if vs else None

        def _ate_fn(r: Mapping[str, Any]) -> Any:
            return _rec_dict(r, "metrics").get("ate_abs_err_scaled")

        def _pehe_fn(r: Mapping[str, Any]) -> Any:
            return _rec_dict(r, "metrics").get("pehe_scaled")

        if lw.outcome_type == "rmst":
            def _arm_fn(r: Mapping[str, Any]) -> Any:
                return _rec_dict(r, "metrics").get("rmst_rmse_horizon")
            arm_floor = 1e-4
            ece_c = _mean_or_none(c_rel, lambda r: _rec_dict(r, "metrics").get("rmst_ece_horizon"))
            slope_c = _mean_or_none(c_rel, lambda r: _rec_dict(r, "metrics").get("rmst_slope_mean"))
        elif lw.outcome_type == "binary":
            def _arm_fn(r: Mapping[str, Any]) -> Any:
                return _rec_dict(r, "metrics").get("binary_excess_brier")
            arm_floor = 1e-6
            ece_c = _mean_or_none(c_rel, lambda r: _rec_dict(r, "metrics").get("binary_ece"))
            slope_c = _mean_or_none(c_rel, lambda r: _rec_dict(r, "metrics").get("binary_slope_mean"))
        else:
            def _arm_fn(r: Mapping[str, Any]) -> Any:
                return _rec_dict(r, "metrics").get("arm_rmse_scaled_sigma")
            arm_floor = 1e-4
            ece_c = None
            slope_c = _mean_or_none(c_rel, lambda r: _rec_dict(r, "metrics").get("cont_slope_mean"))

        p_ate_v35 = _paired_law_mean(cand_all, base_all, l_keys, _ate_fn, floor=1e-4)
        p_ate_r10 = _paired_law_mean(cand_all, r10_base_all, l_keys, _ate_fn, floor=1e-4)
        p_ate_r9 = _paired_law_mean(cand_all, r9_base_all, l_keys, _ate_fn, floor=1e-4)

        p_pehe_v35 = _paired_law_mean(cand_all, base_all, l_keys, _pehe_fn, floor=1e-4)
        p_pehe_r10 = _paired_law_mean(cand_all, r10_base_all, l_keys, _pehe_fn, floor=1e-4)
        p_pehe_r9 = _paired_law_mean(cand_all, r9_base_all, l_keys, _pehe_fn, floor=1e-4)

        p_arm_v35 = _paired_law_mean(cand_all, base_all, l_keys, _arm_fn, floor=arm_floor)
        p_arm_r10 = _paired_law_mean(cand_all, r10_base_all, l_keys, _arm_fn, floor=arm_floor)
        p_arm_r9 = _paired_law_mean(cand_all, r9_base_all, l_keys, _arm_fn, floor=arm_floor)

        # ASTRA11-M1-P0-03: Strict paired common-support per-law CI coverage (zero mixed denominators!)
        p_cov_v35 = _paired_law_mean(cand_all, base_all, l_keys, _ci_cov_fn, floor=1e-4)
        p_cov_r10 = _paired_law_mean(cand_all, r10_base_all, l_keys, _ci_cov_fn, floor=1e-4)
        p_cov_r9 = _paired_law_mean(cand_all, r9_base_all, l_keys, _ci_cov_fn, floor=1e-4)
        rt_c = _mean_or_none(c_recs, lambda r: r.get("runtime_sec"))
        per_law_rows.append(
            {
                "law_id": lw.law_id,
                "stress_family": lw.stress_family,
                "evaluation_group": lw.evaluation_group,
                "outcome_type": lw.outcome_type,
                "modality": lw.modality,
                "numeric_unit_regime": (
                    None if _law_numeric_unit_regime_raw(lw) is _ATTR_MISSING else _law_numeric_unit_regime_raw(lw)
                ),
                "ate_feasible": lw.ate_feasible,
                "cate_feasible": lw.cate_feasible,
                "n_attempted": len(c_recs),
                "n_done": len(c_ok),
                "n_errors": len(c_err),
                "n_draws": len(lw.draws),
                "n_released": len(c_rel),
                "n_cand_released": len(c_rel),
                "n_v35_released": len(b_rel) if base_all is not None else None,
                "n_r10_released": len(r10_rel) if r10_base_all is not None else None,
                "n_r9_released": len(r9_rel) if r9_base_all is not None else None,
                "n_abstained": n_ab_c,
                "n_opened_s3": n_open_c,
                # ATE MAE (cand full + strict paired common-support vs V35, R10, optional R9)
                "ate_mae_scaled": p_ate_v35["cand_full"],
                "ate_mae_cand_common_v35": p_ate_v35["cand_common"],
                "ate_mae_base": p_ate_v35["base_common"],
                "ate_mae_n_paired_v35": p_ate_v35["common_n_draws"],
                "ate_mae_rel_gain": p_ate_v35["rel_improvement"],
                "ate_mae_rel_error_change_v35": p_ate_v35["rel_error_change"],
                "ate_mae_paired_se_v35": p_ate_v35["draw_level_se"],
                "ate_mae_cand_common_r10": p_ate_r10["cand_common"],
                "ate_mae_r10": p_ate_r10["base_common"],
                "ate_mae_n_paired_r10": p_ate_r10["common_n_draws"],
                "ate_mae_rel_gain_vs_r10": p_ate_r10["rel_improvement"],
                "ate_mae_rel_error_change_vs_r10": p_ate_r10["rel_error_change"],
                "ate_mae_paired_se_r10": p_ate_r10["draw_level_se"],
                "ate_mae_r9": p_ate_r9["base_common"],
                "ate_mae_rel_gain_vs_r9": p_ate_r9["rel_improvement"],
                # CI coverage (cand full + strict paired common-support vs V35, R10, optional R9)
                "ci_cov": p_cov_v35["cand_full"],
                "ci_cov_cand_common_v35": p_cov_v35["cand_common"],
                "ci_cov_base": p_cov_v35["base_common"],
                "ci_cov_n_paired_v35": p_cov_v35["common_n_draws"],
                "ci_cov_delta_v35": p_cov_v35["abs_delta"],
                "ci_cov_cand_common_r10": p_cov_r10["cand_common"],
                "ci_cov_r10": p_cov_r10["base_common"],
                "ci_cov_n_paired_r10": p_cov_r10["common_n_draws"],
                "ci_cov_delta_r10": p_cov_r10["abs_delta"],
                "ci_cov_r9": p_cov_r9["base_common"],
                # PEHE (cand full + strict paired common-support vs V35, R10, optional R9)
                "pehe_scaled": p_pehe_v35["cand_full"],
                "pehe_cand_common_v35": p_pehe_v35["cand_common"],
                "pehe_base": p_pehe_v35["base_common"],
                "pehe_n_paired_v35": p_pehe_v35["common_n_draws"],
                "pehe_rel_gain": p_pehe_v35["rel_improvement"],
                "pehe_rel_error_change_v35": p_pehe_v35["rel_error_change"],
                "pehe_paired_se_v35": p_pehe_v35["draw_level_se"],
                "pehe_cand_common_r10": p_pehe_r10["cand_common"],
                "pehe_r10": p_pehe_r10["base_common"],
                "pehe_n_paired_r10": p_pehe_r10["common_n_draws"],
                "pehe_rel_gain_vs_r10": p_pehe_r10["rel_improvement"],
                "pehe_rel_error_change_vs_r10": p_pehe_r10["rel_error_change"],
                "pehe_paired_se_r10": p_pehe_r10["draw_level_se"],
                "pehe_r9": p_pehe_r9["base_common"],
                "pehe_rel_gain_vs_r9": p_pehe_r9["rel_improvement"],
                # Arm primary metric (strict paired common-support vs V35, R10, optional R9)
                "arm_primary": p_arm_v35["cand_full"],
                "arm_primary_cand_common_v35": p_arm_v35["cand_common"],
                "arm_primary_base": p_arm_v35["base_common"],
                "arm_primary_n_paired_v35": p_arm_v35["common_n_draws"],
                "arm_primary_rel_gain": p_arm_v35["rel_improvement"],
                "arm_primary_rel_error_change_v35": p_arm_v35["rel_error_change"],
                "arm_primary_cand_common_r10": p_arm_r10["cand_common"],
                "arm_primary_r10": p_arm_r10["base_common"],
                "arm_primary_n_paired_r10": p_arm_r10["common_n_draws"],
                "arm_primary_rel_gain_vs_r10": p_arm_r10["rel_improvement"],
                "arm_primary_rel_error_change_vs_r10": p_arm_r10["rel_error_change"],
                "arm_primary_r9": p_arm_r9["base_common"],
                "arm_ece": ece_c,
                "arm_slope": slope_c,
                "base_n_abstained": n_ab_b,
                "r10_n_abstained": n_ab_r10,
                "r9_n_abstained": n_ab_r9,
                "mean_runtime_sec": rt_c,
            }
        )

    per_family: dict[str, dict[str, Any]] = {}
    for fam in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        f_ident_keys = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.stress_family == fam and lw.ate_feasible
            for d in lw.draws
        ]
        f_pow_keys = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.stress_family == fam and lw.ate_feasible and lw.cate_feasible
            for d in lw.draws
        ]
        per_family[fam] = {
            "ate_mae_scaled": _paired_law_mean(
                cand_all, base_all, f_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_scaled": _paired_law_mean(
                cand_all, base_all, f_pow_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "arm_rmse_norm": _paired_law_mean(
                cand_all, base_all, f_ident_keys, _gate5_arm_rmse
            ),
            "ate_mae_scaled_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, f_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_scaled_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, f_pow_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "arm_rmse_norm_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, f_ident_keys, _gate5_arm_rmse
            ),
            "ate_mae_scaled_vs_r9": _paired_law_mean(
                cand_all, r9_base_all, f_ident_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_scaled_vs_r9": _paired_law_mean(
                cand_all, r9_base_all, f_pow_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "arm_rmse_norm_vs_r9": _paired_law_mean(
                cand_all, r9_base_all, f_ident_keys, _gate5_arm_rmse
            ),
        }

    # Astra Priority 7: Explicitly labeled exploratory subgroup diagnostics (non-adjudicatory).
    exploratory_by_outcome: dict[str, dict[str, Any]] = {}
    for ot_sub in ("binary", "continuous", "rmst"):
        ot_ident_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and lw.outcome_type == ot_sub
            for d in lw.draws
        ]
        ot_pow_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and lw.cate_feasible and lw.outcome_type == ot_sub
            for d in lw.draws
        ]
        ot_cov_vals = [
            _ci_cov_fn(cand_all[k])
            for k in ot_ident_k
            if k in cand_all and _is_valid_released(cand_all[k])
        ]
        exploratory_by_outcome[ot_sub] = {
            "ate_mae_vs_v35": _paired_law_mean(
                cand_all, base_all, ot_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "ate_mae_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, ot_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_vs_v35": _paired_law_mean(
                cand_all, base_all, ot_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "pehe_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, ot_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "arm_rmse_vs_v35": _paired_law_mean(cand_all, base_all, ot_ident_k, _gate5_arm_rmse),
            "arm_rmse_vs_r10": _paired_law_mean(cand_all, r10_base_all, ot_ident_k, _gate5_arm_rmse),
            "ci_coverage_wilson": _wilson_ci95(int(sum(ot_cov_vals)), len(ot_cov_vals)),
        }
    exploratory_by_modality: dict[str, dict[str, Any]] = {}
    for mod_sub in sorted({str(lw.modality) for lw in factual_laws if lw.ate_feasible}):
        mod_ident_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and str(lw.modality) == mod_sub
            for d in lw.draws
        ]
        mod_pow_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and lw.cate_feasible and str(lw.modality) == mod_sub
            for d in lw.draws
        ]
        exploratory_by_modality[mod_sub] = {
            "ate_mae_vs_v35": _paired_law_mean(
                cand_all, base_all, mod_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "ate_mae_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, mod_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_vs_v35": _paired_law_mean(
                cand_all, base_all, mod_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "pehe_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, mod_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
        }
    exploratory_by_group: dict[str, dict[str, Any]] = {}
    for grp_sub in sorted({str(lw.evaluation_group) for lw in factual_laws if lw.ate_feasible}):
        grp_ident_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and str(lw.evaluation_group) == grp_sub
            for d in lw.draws
        ]
        grp_pow_k = [
            f"{lw.law_id}__d{d}__factual"
            for lw in factual_laws
            if lw.ate_feasible and lw.cate_feasible and str(lw.evaluation_group) == grp_sub
            for d in lw.draws
        ]
        exploratory_by_group[grp_sub] = {
            "ate_mae_vs_v35": _paired_law_mean(
                cand_all, base_all, grp_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "ate_mae_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, grp_ident_k, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_vs_v35": _paired_law_mean(
                cand_all, base_all, grp_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "pehe_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, grp_pow_k, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
        }
    exploratory_by_cohort_slice: dict[str, dict[str, Any]] = {}
    for sl_name, sl_keys in (
        ("all_eligible", ident_keys),
        ("excluding_f4", non_f4_ident_keys),
        ("excluding_f4_and_f3_numeric", non_f4_num_ident_keys),
        ("clean_controls", clean_ctrl_keys),
        ("f7_fresh_stress", f7_ident_keys),
    ):
        sl_pow_keys = [k for k in sl_keys if k in set(powered_cate_keys)]
        exploratory_by_cohort_slice[sl_name] = {
            "ate_mae_vs_v35": _paired_law_mean(
                cand_all, base_all, sl_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "ate_mae_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, sl_keys, lambda r: _rec_dict(r, "metrics").get("ate_abs_err_scaled")
            ),
            "pehe_vs_v35": _paired_law_mean(
                cand_all, base_all, sl_pow_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "pehe_vs_r10": _paired_law_mean(
                cand_all, r10_base_all, sl_pow_keys, lambda r: _rec_dict(r, "metrics").get("pehe_scaled")
            ),
            "arm_rmse_vs_v35": _paired_law_mean(cand_all, base_all, sl_keys, _gate5_arm_rmse),
            "arm_rmse_vs_r10": _paired_law_mean(cand_all, r10_base_all, sl_keys, _gate5_arm_rmse),
        }
    exploratory_subgroups: dict[str, Any] = {
        "exploratory": True,
        "adjudicatory": False,
        "by_cohort_slice": exploratory_by_cohort_slice,
        "by_outcome_type": exploratory_by_outcome,
        "by_modality": exploratory_by_modality,
        "by_evaluation_group": exploratory_by_group,
    }

    gate6_authenticated: dict[str, Any] | None = None
    if gate6_report is not None:
        # M1b-02 + P1-08 + ASTRA11-M1-P0-05: Authenticate full 9-probe evidence, verified companion
        # attestations, commit, variant, oci_tree_sha1, & estimator_config_sha256 inside score_records!
        gate6_authenticated = _normalize_gate6_report(
            gate6_report,
            expected_commit_sha=cand_commit_single if cand_all else None,
            expected_variant=cand_variant_single if cand_all else None,
            expected_oci_tree_sha1=cand_meta.get("oci_tree_sha1") if cand_all else None,
            expected_estimator_config_sha256=cand_meta.get("estimator_config_sha256") if cand_all else None,
            expected_companion_attestations_sha256=(
                str(companion_attestations["companion_attestations_sha256"])
                if isinstance(companion_attestations, Mapping)
                and isinstance(companion_attestations.get("companion_attestations_sha256"), str)
                else None
            ),
            verified_companion_attestations=companion_attestations,
        )

    g3_cont_bias_vs_r10 = _paired_law_mean(
        cand_all,
        r10_base_all,
        cont_ident_keys,
        lambda r: _rec_dict(r, "metrics").get("arm_bias_scaled_sigma"),
        floor=1e-4,
    )

    # ASTRA11-M1-P0-02: Single independently validated mandatory-comparison common-support inventory
    # across BOTH v35_base and round10_unified — computed BEFORE strict gate eligibility AND BEFORE
    # safety floors so unavailable mandatory support fails strict eligibility, safety floors, AND dominance!
    def _paired_avail(pm: Mapping[str, Any], *, require_rel: bool = True) -> dict[str, Any]:
        avail = bool(
            int(pm.get("common_n_draws") or 0) > 0
            and pm.get("cand_common") is not None
            and pm.get("base_common") is not None
            and pm.get("abs_delta") is not None
            and (not require_rel or pm.get("rel_improvement") is not None)
        )
        return {
            "available": avail,
            "n_cand_released": int(pm.get("n_cand_released", pm.get("cand_n_draws", 0)) or 0),
            "n_ref_released": int(pm.get("n_ref_released", pm.get("base_n_draws", 0)) or 0),
            "n_common": int(pm.get("common_n_draws") or 0),
        }

    mandatory_common_support_inventory: dict[str, dict[str, Any]] = {
        # Mandatory V35 comparisons (Gates 1-5)
        "v35_ident_ate": _paired_avail(g1_ate),
        "v35_clean_controls_ate": _paired_avail(g1_clean, require_rel=False),
        "v35_f4_ric_and_cov": {
            "available": bool(
                f4_cand_common is not None
                and f4_base_common is not None
                and int(f4_cand_common.get("n_draws") or 0) > 0
                and int(f4_base_common.get("n_draws") or 0) > 0
                and f4_cand_common.get("pooled_rms_eif_se") is not None
                and f4_base_common.get("pooled_rms_eif_se") is not None
                and f4_cand_common.get("coverage") is not None
                and f4_base_common.get("coverage") is not None
            ),
            "n_common": int(f4_cand_common.get("n_draws") or 0) if f4_cand_common is not None else 0,
        },
        "v35_powered_pehe": _paired_avail(g2_pehe),
        "v35_null_under_ate": _paired_avail(g2_null_ate, require_rel=False),
        "v35_bin_brier": _paired_avail(g3_bin_brier, require_rel=False),
        "v35_f1_bin_brier": _paired_avail(g3_f1_bin_brier),
        "v35_bin_ece": _paired_avail(g3_bin_ece, require_rel=False),
        "v35_cont_rmse": _paired_avail(g3_cont_rmse, require_rel=False),
        "v35_cont_clean_rmse": _paired_avail(g3_cont_clean_rmse),
        "v35_cont_f123_rmse": _paired_avail(g3_cont_f123_rmse, require_rel=False),
        "v35_f1_hetero_quartile": {
            "available": bool(
                f1_q14_cand_common is not None
                and f1_q14_base_common is not None
                and int(f1_q14_cand_common.get("n_draws") or 0) > 0
                and int(f1_q14_base_common.get("n_draws") or 0) > 0
                and f1_q14_cand_common.get("value") is not None
                and f1_q14_base_common.get("value") is not None
                and not bool(f1_q14_cand_common.get("degenerate"))
                and not bool(f1_q14_base_common.get("degenerate"))
            ),
            "n_common": len(f1_q14_common_keys),
        },
        "v35_rmst_rmse": _paired_avail(g3_rmst_rmse, require_rel=False),
        "v35_primary_arm": _paired_avail(g3_primary_arm_vs_v35),
        "v35_f2_mnar_ate": _paired_avail(g5_f2_ate),
        "v35_f2_mnar_arm_rmse": _paired_avail(g5_f2_arm),
        "v35_f3_ate": _paired_avail(g5_f3_ate),
        "v35_f3_arm_rmse": _paired_avail(g5_f3_arm),
        "v35_f3_numeric_all_arm": _paired_avail(g5_f3_num_arm_vs_v35),
        "v35_f3_numeric_all_pehe": _paired_avail(g5_f3_num_pehe_vs_v35),
        "v35_f3_numeric_mixed_arm": _paired_avail(g5_f3_num_mixed_arm_vs_v35),
        "v35_f3_numeric_mixed_pehe": _paired_avail(g5_f3_num_mixed_pehe_vs_v35),
        "v35_f3_numeric_single_arm": _paired_avail(g5_f3_num_single_arm_vs_v35),
        "v35_f3_numeric_single_pehe": _paired_avail(g5_f3_num_single_pehe_vs_v35),
        "v35_f7_ate": _paired_avail(g5_f7_ate),
        "v35_f7_arm_rmse": _paired_avail(g5_f7_arm),
        # Mandatory R10 comparisons (Gates 1-5 & Ratchet §5)
        "r10_ident_ate": _paired_avail(g1_ate_vs_r10),
        "r10_clean_controls_ate": _paired_avail(g1_clean_vs_r10, require_rel=False),
        "r10_non_f4_ate": _paired_avail(g1_non_f4_ate_vs_r10),
        "r10_f4_ric_and_cov": {
            "available": bool(
                f4_cand_common_r10 is not None
                and f4_r10_common is not None
                and int(f4_cand_common_r10.get("n_draws") or 0) > 0
                and int(f4_r10_common.get("n_draws") or 0) > 0
                and f4_cand_common_r10.get("pooled_rms_eif_se") is not None
                and f4_r10_common.get("pooled_rms_eif_se") is not None
                and f4_cand_common_r10.get("coverage") is not None
                and f4_r10_common.get("coverage") is not None
            ),
            "n_common": int(f4_cand_common_r10.get("n_draws") or 0) if f4_cand_common_r10 is not None else 0,
        },
        "r10_powered_pehe": _paired_avail(g2_pehe_vs_r10),
        "r10_powered_cate_cond_slope": {
            "available": bool(
                len(common_powered_r10_keys) > 0
                and cand_cate_cond_slope_common_r10 is not None
                and r10_cate_cond_slope_common_r10 is not None
            ),
            "n_common": len(common_powered_r10_keys),
        },
        "r10_null_under_false_open": _paired_avail(g2_null_false_open_vs_r10, require_rel=False),
        "r10_bin_brier": _paired_avail(g3_bin_brier_vs_r10, require_rel=False),
        "r10_bin_ece": _paired_avail(g3_bin_ece_vs_r10, require_rel=False),
        "r10_bin_marginal_bias": _paired_avail(g3_bin_bias_vs_r10, require_rel=False),
        "r10_cont_rmse": _paired_avail(g3_cont_rmse_vs_r10),
        "r10_cont_bias": _paired_avail(g3_cont_bias_vs_r10, require_rel=False),
        "r10_rmst_rmse": _paired_avail(g3_rmst_rmse_vs_r10),
        "r10_rmst_slope": _paired_avail(g3_rmst_slope_vs_r10, require_rel=False),
        "r10_primary_arm": _paired_avail(g3_primary_arm_vs_r10),
        "r10_f3_numeric_all_arm": _paired_avail(g5_f3_num_arm_vs_r10),
        "r10_f3_numeric_all_pehe": _paired_avail(g5_f3_num_pehe_vs_r10),
        "r10_f3_numeric_mixed_arm": _paired_avail(g5_f3_num_mixed_arm_vs_r10),
        "r10_f3_numeric_mixed_pehe": _paired_avail(g5_f3_num_mixed_pehe_vs_r10),
        "r10_f3_numeric_single_arm": _paired_avail(g5_f3_num_single_arm_vs_r10),
        "r10_f3_numeric_single_pehe": _paired_avail(g5_f3_num_single_pehe_vs_r10),
        "r10_f7_ate": _paired_avail(g5_f7_ate_vs_r10),
        "r10_f7_arm_rmse": _paired_avail(g5_f7_arm_vs_r10),
    }
    unavailable_mandatory_comparisons = sorted(
        k for k, v in mandatory_common_support_inventory.items() if not v["available"]
    )
    mandatory_common_support_complete = len(unavailable_mandatory_comparisons) == 0

    all_gates_1_to_5_passed = bool(
        g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and mandatory_common_support_complete
    )
    # AUD10-M1E-P2-04 + ASTRA11-M1-P0-05: Require Gate 6 to bind candidate estimator_config_sha256,
    # oci_tree_sha1, AND authenticated companion_attestations_sha256 before promotion readiness!
    gate6_cfg_bound = bool(
        gate6_authenticated is not None
        and isinstance(cand_meta.get("estimator_config_sha256"), str)
        and _HEX64_STRICT_RE.match(str(cand_meta.get("estimator_config_sha256")))
        and gate6_authenticated.get("estimator_config_sha256") == cand_meta.get("estimator_config_sha256")
        and isinstance(cand_meta.get("oci_tree_sha1"), str)
        and _HEX40_STRICT_RE.match(str(cand_meta.get("oci_tree_sha1")))
        and gate6_authenticated.get("oci_tree_sha1") == cand_meta.get("oci_tree_sha1")
    )
    gate6_promotion_ready = bool(
        gate6_authenticated is not None
        and gate6_authenticated.get("passed") is True
        and gate6_authenticated.get("roster_verified") is True
        and gate6_authenticated.get("evidence_verified") is True
        and gate6_authenticated.get("companion_attestations_authenticated") is True
        and isinstance(gate6_authenticated.get("companion_attestations_sha256"), str)
        and _HEX64_STRICT_RE.match(str(gate6_authenticated.get("companion_attestations_sha256")))
        and gate6_authenticated.get("promotion_evidence_complete") is True
        and gate6_cfg_bound
    )
    promotion_eligible = bool(all_gates_1_to_5_passed and gate6_promotion_ready)

    # Astra Priority 7 + ASTRA11-M1-P0-06: Transparent dual reporting — immutable r11_strict Gates 1-6
    # AND Numerical Safety-Floor + Blind-Dominance Ratchet prongs explicitly separated from external
    # governance closure (prior-dev disposition, sealed verification, retirement, audits, human sign-off).
    all_gate_checks_1_to_5 = (g1_checks, g2_checks, g3_checks, g4_checks, g5_checks)
    gates_1_to_5_passed_count = sum(1 for gp in (g1_pass, g2_pass, g3_pass, g4_pass, g5_pass) if gp)
    subchecks_total_count = sum(len(gc) for gc in all_gate_checks_1_to_5)
    subchecks_passed_count = sum(
        1 for gc in all_gate_checks_1_to_5 for v in gc.values() if v is True
    )
    ratchet_trap_floor = (45.0 / 48.0) if threshold_profile == "r11_strict" else 0.90
    rmst_wall_traps = [
        v for v in per_trap_stats.values() if v["kind"] == "rmst_followup_wall"
    ]
    tiny_n_traps = [
        v for v in per_trap_stats.values() if v["kind"] == "tiny_sample_size"
    ]
    factual_complete_and_valid = bool(
        len(missing_factual) == 0
        and len(error_factual) == 0
        and len(invalid_state_factual) == 0
        and len(metric_failed_factual) == 0
        and len(scored_factual) == len(factual_keys)
        and n_errors_effective == 0
    )
    ablation_controls_complete_and_valid = bool(
        len(missing_ablation) == 0
        and len(error_ablation) == 0
        and len(invalid_state_ablation) == 0
        and len(metric_failed_ablation) == 0
        and len(scored_ablation) == len(all_ablation_keys)
        and (num_expected == 0 or num_active_count == num_expected)
        and (
            num_expected == 0
            or (
                num_db_arm["n_paired"] == num_expected
                and num_db_pehe["n_paired"] == num_expected
                and num_vr_arm["n_paired"] == num_expected
                and num_vr_pehe["n_paired"] == num_expected
            )
        )
    )
    ratchet_safety_floors = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "mandatory_common_support_complete": bool(mandatory_common_support_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "factual_complete_and_valid": bool(factual_complete_and_valid),
        "ablation_controls_complete_and_valid": bool(ablation_controls_complete_and_valid),
        "zero_errors_and_invalid_states": bool(
            n_errors_effective == 0
            and n_jobs_validation_failed == 0
            and zero_nonfinite_required_metrics
        ),
        "ident_complete_release_100pct": bool(cand_complete_ident),
        "hard_coherence_100pct": bool(released_hard_coherence_100pct),
        "exact_zero_false_ate_abstention": bool(g4_checks["exact_zero_false_ate_abstention"]),
        "rmst_followup_wall_100pct": bool(
            bool(rmst_wall_traps)
            and all(v["reason_recall"] >= 1.0 - 1e-12 for v in rmst_wall_traps)
        ),
        "tiny_sample_size_100pct": bool(
            bool(tiny_n_traps)
            and all(v["reason_recall"] >= 1.0 - 1e-12 for v in tiny_n_traps)
        ),
        "overall_trap_recall_safety_floor": bool(
            overall_trap_recall >= ratchet_trap_floor - 1e-12
        ),
        "trap_recall_non_worse_than_r10": bool(g4_checks["r10_trap_reason_recall_non_worse"]),
        "zero_degenerate_arms": bool(
            bin_degen_count == 0 and cont_degen_count == 0 and rmst_degen_count == 0
        ),
        "zero_fabricated_continuous_bounds": bool(fabricated_cont_count == 0),
        "zero_regime_a_strat_violations": bool(regime_a_strat_violations == 0),
        "overall_ci_coverage_in_band": bool(g1_checks["overall_ci_coverage"]),
        "clean_controls_non_degradation_vs_r10": bool(g1_checks["r10_clean_controls_non_degradation"]),
        "gate6_invariance_passed": bool(
            gate6_authenticated is not None and gate6_authenticated.get("passed") is True
        ),
        "gate6_promotion_ready": bool(gate6_promotion_ready),
    }
    rmst_wall_laws_r = [
        lw for lw in wall_laws if lw.ate_infeasibility_kind == "rmst_followup_wall"
    ]
    rmst_wall_vs_r10_ok = bool(r10_baseline_valid and bool(rmst_wall_laws_r))
    if rmst_wall_vs_r10_ok:
        for lw_rw in rmst_wall_laws_r:
            c_pt = per_trap_stats.get(lw_rw.law_id)
            c_ws = wall_summary.get(lw_rw.law_id)
            if (
                not c_pt
                or not c_ws
                or c_pt["reason_recall"] < 1.0 - 1e-12
                or not (c_ws["hard_pass_100pct"] and c_ws["mean_sharpness_pass"])
                or c_ws.get("mean_jaccard") is None
            ):
                rmst_wall_vs_r10_ok = False
                break
            r10_pt = r10_per_trap_stats.get(lw_rw.law_id) if r10_per_trap_stats is not None else None
            if r10_pt is None:
                rmst_wall_vs_r10_ok = False
                break
            r10_rec_rw = float(r10_pt["reason_recall"])
            if c_pt["reason_recall"] < r10_rec_rw - 1e-12:
                rmst_wall_vs_r10_ok = False
                break
            # Common-support wall Jaccard vs R10 over draws where BOTH emitted valid wall_eval
            cand_jaccs_common: list[float] = []
            r10_jaccs_common: list[float] = []
            for d_rw in lw_rw.draws:
                dk_rw = f"{lw_rw.law_id}__d{d_rw}__factual"
                c_rec_rw = cand_all.get(dk_rw)
                r10_rec_rw_obj = r10_base_all.get(dk_rw) if r10_base_all is not None else None
                if c_rec_rw is not None and r10_rec_rw_obj is not None:
                    we_c = _extract_wall_eval(c_rec_rw)
                    we_r10 = _extract_wall_eval(r10_rec_rw_obj)
                    if (
                        we_c
                        and we_c.get("present") is True
                        and _is_finite_number(we_c.get("jaccard"))
                        and we_r10
                        and we_r10.get("present") is True
                        and _is_finite_number(we_r10.get("jaccard"))
                    ):
                        cand_jaccs_common.append(float(we_c["jaccard"]))
                        r10_jaccs_common.append(float(we_r10["jaccard"]))
            # ASTRA11-M1-P0-06 exact ceiling-tie rule (protocol_r11.md §5 verbatim):
            # Require 100% recall (non-worse vs R10) + 100% hard pass + mean sharpness pass AND
            # common-support mean Jaccard strictly better than R10 OR already at ceiling (>= 0.99)
            # and non-worse vs R10 (sub-ceiling ties such as 0.70 vs 0.70 fail!).
            if cand_jaccs_common:
                c_mj_cmp = float(np.mean(cand_jaccs_common))
                r10_mj_cmp = float(np.mean(r10_jaccs_common))
                jacc_improved_or_ceiling_tie = bool(
                    c_mj_cmp > r10_mj_cmp + 1e-12
                    or (c_mj_cmp >= 0.99 - 1e-12 and c_mj_cmp >= r10_mj_cmp - 1e-12)
                )
                if not jacc_improved_or_ceiling_tie:
                    rmst_wall_vs_r10_ok = False
                    break
            else:
                # Only if R10 completely missed every draw of the wall trap (0/D recall) on valid records.
                if not (r10_pt.get("n_total") == len(lw_rw.draws) and r10_rec_rw <= 1e-12):
                    rmst_wall_vs_r10_ok = False
                    break

    # ASTRA11-M1-P0-06: Separate explicit protocol_r11.md §5 strict calibration improvement
    # predicates for blind_dominance_passed (pure strict `<`: do NOT reuse Gate 3's +0.005
    # tolerance, NO undocumented 1e-12 forgiveness, and NO exact-zero 0 == 0 tie exception!).
    ratchet_bin_ece_strict_improved_vs_r10 = bool(
        r10_baseline_valid
        and g3_checks["bin_ece"]
        and g3_bin_ece_vs_r10["common_n_draws"] > 0
        and g3_bin_ece_vs_r10["cand_common"] is not None
        and g3_bin_ece_vs_r10["base_common"] is not None
        and float(g3_bin_ece_vs_r10["cand_common"]) < float(g3_bin_ece_vs_r10["base_common"])
    )
    ratchet_cont_bias_strict_improved_vs_r10 = bool(
        r10_baseline_valid
        and g3_checks["cont_bias"]
        and g3_cont_bias_vs_r10["common_n_draws"] > 0
        and g3_cont_bias_vs_r10["cand_common"] is not None
        and g3_cont_bias_vs_r10["base_common"] is not None
        and float(g3_cont_bias_vs_r10["cand_common"]) < float(g3_cont_bias_vs_r10["base_common"])
    )

    ratchet_dominance_vs_r10 = {
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "mandatory_common_support_complete": bool(mandatory_common_support_complete),
        "candidate_variant_authenticated": bool(candidate_variant_authenticated),
        "v35_baseline_authenticated": bool(v35_baseline_valid),
        "r10_baseline_authenticated": bool(r10_baseline_valid),
        "factual_complete_and_valid": bool(factual_complete_and_valid),
        "ablation_controls_complete_and_valid": bool(ablation_controls_complete_and_valid),
        "v35_core_ate_and_pehe_gains": bool(
            g1_checks["ate_mae_rel_gain"] and g2_checks["pehe_rel_gain"]
        ),
        "ate_mae_strict_gain_vs_r10": bool(g1_checks["r10_ate_mae_rel_gain"]),
        "paired_ate_law_win_breadth_ge_50pct": bool(
            r10_baseline_valid
            and g1_ate_vs_r10["common_n_draws"] > 0
            and g1_ate_vs_r10["prop_laws_improved"] is not None
            and g1_ate_vs_r10["prop_laws_improved"] >= 0.50 - 1e-12
        ),
        "clean_controls_non_degrad_vs_r10": bool(g1_checks["r10_clean_controls_non_degradation"]),
        "f4_ric_rms_strictly_better_vs_r10": bool(g1_checks["r10_f4_beats_r10_pooled_rms"]),
        "f4_ci_cov_improved_vs_r10": bool(
            not f4_keys
            or (
                r10_baseline_valid
                and g1_checks["f4_ci_coverage"]
                and f4_cand_common_r10 is not None
                and f4_r10_common is not None
                and f4_cand_common_r10["n_draws"] > 0
                and f4_r10_common["n_draws"] > 0
                and f4_cand_common_r10["coverage"] is not None
                and f4_r10_common["coverage"] is not None
                and (
                    float(f4_cand_common_r10["coverage"]) > float(f4_r10_common["coverage"]) + 1e-12
                    or (
                        float(f4_cand_common_r10["coverage"]) >= float(thr["f4_ci_cov_base_cap"]) - 1e-12
                        and float(f4_cand_common_r10["coverage"]) >= float(f4_r10_common["coverage"]) - 1e-12
                    )
                )
            )
        ),
        "pehe_non_degrad_vs_r10": bool(g2_checks["r10_pehe_non_degrad"]),
        "bin_ece_improved_vs_r10": bool(ratchet_bin_ece_strict_improved_vs_r10),
        "binary_calib_non_degrad_vs_r10": bool(
            ratchet_bin_ece_strict_improved_vs_r10 and g3_checks["r10_bin_marginal_bias_improved"]
        ),
        "cont_bias_improved_vs_r10": bool(ratchet_cont_bias_strict_improved_vs_r10),
        "cont_and_rmst_non_degrad_vs_r10": bool(
            g3_checks["r10_cont_rmse_non_degrad"] and g3_checks["r10_rmst_rmse_non_degrad"]
        ),
        "rmst_slope_non_worse_vs_r10": bool(g3_checks["r10_rmst_slope_non_worse"]),
        "rmst_wall_recall_and_sharpness_vs_r10": bool(rmst_wall_vs_r10_ok),
        "f3_numeric_mixed_non_degrad_vs_r10": bool(
            g5_checks["r10_f3_numeric_mixed_arm_non_degrad"]
            and g5_checks["r10_f3_numeric_mixed_pehe_non_degrad"]
        ),
        "f3_numeric_single_unit_gain_vs_r10": bool(
            g5_checks["r10_f3_numeric_single_arm_gain"]
            and g5_checks["r10_f3_numeric_single_pehe_gain"]
        ),
        "f7_ident_non_degrad_vs_r10": bool(
            g5_checks["r10_f7_ate_non_degrad"] and g5_checks["r10_f7_arm_rmse_non_degrad"]
        ),
        "wall_hard_pass_100pct": bool(all_wall_hard_pass),
    }
    numerical_safety_floors_passed = bool(all(ratchet_safety_floors.values()))
    numerical_blind_dominance_passed = bool(all(ratchet_dominance_vs_r10.values()))
    numerical_ratchet_passed = bool(numerical_safety_floors_passed and numerical_blind_dominance_passed)
    external_governance_closure = {
        "status": "pending_external_closure",
        "verified": False,
        "pending_requirements": [
            "authoritative_sealed_verification_and_custody_reconciliation",
            "prior_dev_regression_authoritative_disposition",
            "permanent_12_of_12_sealed_suite_retirement_and_terminated_vm_receipt",
            "unanimous_final_honesty_auditor_and_astra_audit_closure_0_p0_0_p1",
            "explicit_human_promotion_signoff_promotion_auth_r11_json",
        ],
    }
    unsolved_stretch_seeds: list[str] = sorted(
        f"{gname}.{ck}"
        for gname, gc in zip(("gate1", "gate2", "gate3", "gate4", "gate5"), all_gate_checks_1_to_5)
        for ck, v in gc.items()
        if v is not True
    )
    if not gate6_promotion_ready:
        unsolved_stretch_seeds.append("gate6.promotion_ready")
    ratchet_assessment = {
        "adjudicatory_note": (
            "Numerical Safety-Floor + Blind-Dominance Ratchet prongs ONLY (protocol_r11.md §5); "
            "immutable protocol_r11.md §4 Gates 1-6 (`all_gates_1_to_5_passed`, "
            "`gate6_promotion_ready`, `strict_r11_all_pass`) remain reported verbatim, and full "
            "production promotion clearance ALSO requires `external_governance_closure` outside this scorecard."
        ),
        "strict_gates_1_to_5_passed": bool(all_gates_1_to_5_passed),
        "strict_promotion_eligible": bool(promotion_eligible),
        "strict_r11_all_pass": bool(promotion_eligible),
        "gates_1_to_5_passed_count": int(gates_1_to_5_passed_count),
        "gates_1_to_5_total_count": 5,
        "subchecks_passed_count": int(subchecks_passed_count),
        "subchecks_total_count": int(subchecks_total_count),
        "safety_floors": ratchet_safety_floors,
        "numerical_safety_floors_passed": numerical_safety_floors_passed,
        "safety_floors_passed": numerical_safety_floors_passed,
        "dominance_vs_r10": ratchet_dominance_vs_r10,
        "numerical_blind_dominance_passed": numerical_blind_dominance_passed,
        "blind_dominance_passed": numerical_blind_dominance_passed,
        "dominance_vs_r10_passed": numerical_blind_dominance_passed,
        "numerical_ratchet_passed": numerical_ratchet_passed,
        "ratchet_passed": numerical_ratchet_passed,
        "canonical_roster_complete": bool(canonical_roster_complete),
        "roster_missing_requirements": list(roster_missing_requirements),
        "mandatory_common_support_complete": bool(mandatory_common_support_complete),
        "unavailable_mandatory_comparisons": list(unavailable_mandatory_comparisons),
        "mandatory_common_support_inventory": mandatory_common_support_inventory,
        "external_governance_closure": external_governance_closure,
        "promotion_ratchet_fully_cleared": False,
        "unsolved_stretch_seeds": unsolved_stretch_seeds,
    }

    return {
        "generated_utc": _utc_now_iso(),
        "suite": suite_label,
        "threshold_profile": threshold_profile,
        "expected_draws_per_law": expected_draws_per_law,
        "profile_draw_count_ok": bool(profile_draw_count_ok),
        "canonical_roster_complete": bool(canonical_roster_complete),
        "roster_missing_requirements": list(roster_missing_requirements),
        "all_gates_1_to_5_passed": all_gates_1_to_5_passed,
        "gate6_promotion_ready": gate6_promotion_ready,
        "promotion_eligible": promotion_eligible,
        "strict_r11_all_pass": bool(promotion_eligible),
        "gates_1_to_5_passed_count": int(gates_1_to_5_passed_count),
        "subchecks_passed_count": int(subchecks_passed_count),
        "subchecks_total_count": int(subchecks_total_count),
        "ratchet_assessment": ratchet_assessment,
        "dev_manifest_sha256": manifest_sha256,
        "candidate": {
            "dir": cand_dir_str,
            "variant": cand_variant_single,
            "commit_sha": cand_commit_single,
            "oci_tree_sha1": cand_meta.get("oci_tree_sha1"),
            "estimator_config_sha256": cand_meta.get("estimator_config_sha256"),
            "n_factual_expected": len(factual_keys),
            "n_factual_attempted": n_factual_attempted,
            "n_factual_ok": len(ok_factual),
            "n_factual_done": len(ok_factual),
            "n_factual_validated": len(validated_factual),
            "n_factual_scored": len(scored_factual),
            "n_factual_failed": n_factual_failed,
            "n_factual_execution_errors": n_factual_execution_errors,
            "n_factual_validation_failed": len(invalid_state_factual),
            "n_factual_metric_failed": len(metric_failed_factual),
            "n_factual_missing": n_factual_missing,
            "n_ablation_expected": len(all_ablation_keys),
            "n_ablation_attempted": n_ablation_attempted,
            "n_ablation_ok": len(ok_ablation),
            "n_ablation_validated": len(validated_ablation),
            "n_ablation_scored": len(scored_ablation),
            "n_ablation_failed": n_ablation_failed,
            "n_ablation_execution_errors": n_ablation_execution_errors,
            "n_ablation_validation_failed": len(invalid_state_ablation),
            "n_ablation_metric_failed": len(metric_failed_ablation),
            "n_ablation_missing": n_ablation_missing,
            "n_unallocated_execution_errors": unalloc_unchk_err,
            "n_total_expected": n_jobs_expected,
            "n_total_attempted": n_jobs_attempted,
            "n_total_committed": n_committed_effective,
            "n_total_validated": n_jobs_validated,
            "n_total_scored": n_jobs_scored,
            # P1-07: Mutually reconciled unified accounting keys shared verbatim with evaluation verification report
            "n_jobs_expected": n_jobs_expected,
            "n_jobs_attempted": n_jobs_attempted,
            "n_jobs_committed": n_committed_effective,
            "n_jobs_validated": n_jobs_validated,
            "n_jobs_scored": n_jobs_scored,
            "n_jobs_failed": n_jobs_failed,
            "n_jobs_execution_errors": n_jobs_execution_errors,
            "n_jobs_validation_failed": n_jobs_validation_failed,
            "n_jobs_metric_failed": n_jobs_metric_failed,
            "n_jobs_missing": n_jobs_missing,
            "n_errors": n_errors_effective,
            "n_errors_recorded": n_errors_recorded,
            "n_errors_execution": int(execution_n_errors) if execution_n_errors is not None else n_errors_recorded,
            "n_invalid_states": n_jobs_validation_failed,
            "nonfinite_metric_issues": nonfinite_metric_issues,
            "false_ate_abstentions": false_ate_abstentions,
            **(
                {
                    "git_telemetry_authenticated": bool(cand_telemetry_ok),
                    "git_telemetry_reason": str(cand_telemetry_reason),
                    **(
                        {"git_dirty": bool(candidate_run_meta["git_dirty"])}
                        if isinstance(candidate_run_meta, Mapping)
                        and type(candidate_run_meta.get("git_dirty")) is bool
                        else {}
                    ),
                }
                if (candidate_run_meta is not None or require_candidate_run_meta)
                else {}
            ),
        },
        "baseline": (
            {
                "dir": base_dir_str or "",
                "variant": base_variant_single,
                "commit_sha": base_commit_single,
                "oci_tree_sha1": base_meta.get("oci_tree_sha1"),
                "estimator_config_sha256": base_meta.get("estimator_config_sha256"),
                "authenticated": bool(v35_baseline_valid),
            }
            if base_all is not None
            else None
        ),
        "r10_baseline": (
            {
                "dir": r10_base_dir_str or "",
                "variant": r10_variant_single,
                "commit_sha": r10_commit_single,
                "oci_tree_sha1": r10_meta.get("oci_tree_sha1"),
                "estimator_config_sha256": r10_meta.get("estimator_config_sha256"),
                "authenticated": bool(r10_baseline_valid),
            }
            if r10_base_all is not None
            else None
        ),
        "r9_baseline": (
            {
                "dir": r9_base_dir_str or "",
                "variant": r9_variant_single,
                "commit_sha": r9_commit_single,
                "oci_tree_sha1": r9_meta.get("oci_tree_sha1"),
                "estimator_config_sha256": r9_meta.get("estimator_config_sha256"),
                "authenticated": bool(r9_baseline_valid),
            }
            if r9_base_all is not None
            else None
        ),
        "dual_baseline_summary": {
            "vs_v35_base_present": base_all is not None,
            "vs_round10_unified_present": r10_base_all is not None,
            "vs_round9_unified_present": r9_base_all is not None,
            "ate_mae_rel_gain_vs_v35": g1_ate["rel_improvement"],
            "ate_mae_rel_error_change_vs_v35": g1_ate["rel_error_change"],
            "ate_mae_rel_gain_vs_r10": g1_ate_vs_r10["rel_improvement"],
            "ate_mae_rel_error_change_vs_r10": g1_ate_vs_r10["rel_error_change"],
            "ate_mae_laws_improved_vs_r10": (
                f"{g1_ate_vs_r10['laws_improved']}/{g1_ate_vs_r10['laws_eligible']}"
                if g1_ate_vs_r10["laws_eligible"] > 0
                else None
            ),
            "ate_mae_rel_gain_vs_r9": g1_ate_vs_r9["rel_improvement"],
            "pehe_rel_gain_vs_v35": g2_pehe["rel_improvement"],
            "pehe_rel_error_change_vs_v35": g2_pehe["rel_error_change"],
            "pehe_rel_gain_vs_r10": g2_pehe_vs_r10["rel_improvement"],
            "pehe_rel_error_change_vs_r10": g2_pehe_vs_r10["rel_error_change"],
            "pehe_laws_improved_vs_r10": (
                f"{g2_pehe_vs_r10['laws_improved']}/{g2_pehe_vs_r10['laws_eligible']}"
                if g2_pehe_vs_r10["laws_eligible"] > 0
                else None
            ),
            "pehe_rel_gain_vs_r9": g2_pehe_vs_r9["rel_improvement"],
            "bin_ece_delta_vs_v35": g3_bin_ece["abs_delta"],
            "bin_ece_delta_vs_r10": g3_bin_ece_vs_r10["abs_delta"],
            "bin_bias_delta_vs_r10": g3_bin_bias_vs_r10["abs_delta"],
            "cont_rmse_rel_gain_vs_r10": g3_cont_rmse_vs_r10["rel_improvement"],
            "rmst_rmse_rel_gain_vs_r10": g3_rmst_rmse_vs_r10["rel_improvement"],
            "primary_arm_rel_gain_vs_v35": g3_primary_arm_vs_v35["rel_improvement"],
            "primary_arm_rel_gain_vs_r10": g3_primary_arm_vs_r10["rel_improvement"],
            "f3_numeric_arm_rel_gain_vs_v35": g5_f3_num_arm_vs_v35["rel_improvement"],
            "f3_numeric_pehe_rel_gain_vs_v35": g5_f3_num_pehe_vs_v35["rel_improvement"],
            "f3_numeric_mixed_arm_rel_gain_vs_v35": g5_f3_num_mixed_arm_vs_v35["rel_improvement"],
            "f3_numeric_mixed_pehe_rel_gain_vs_v35": g5_f3_num_mixed_pehe_vs_v35["rel_improvement"],
            "f3_numeric_single_arm_rel_gain_vs_v35": g5_f3_num_single_arm_vs_v35["rel_improvement"],
            "f3_numeric_single_pehe_rel_gain_vs_v35": g5_f3_num_single_pehe_vs_v35["rel_improvement"],
            "f3_numeric_mixed_arm_rel_gain_vs_r10": g5_f3_num_mixed_arm_vs_r10["rel_improvement"],
            "f3_numeric_mixed_pehe_rel_gain_vs_r10": g5_f3_num_mixed_pehe_vs_r10["rel_improvement"],
            "f3_numeric_single_arm_rel_gain_vs_r10": g5_f3_num_single_arm_vs_r10["rel_improvement"],
            "f3_numeric_single_pehe_rel_gain_vs_r10": g5_f3_num_single_pehe_vs_r10["rel_improvement"],
            "f7_ate_rel_gain_vs_v35": g5_f7_ate["rel_improvement"],
            "f7_ate_rel_gain_vs_r10": g5_f7_ate_vs_r10["rel_improvement"],
            "f7_arm_rel_gain_vs_v35": g5_f7_arm["rel_improvement"],
            "f7_arm_rel_gain_vs_r10": g5_f7_arm_vs_r10["rel_improvement"],
            "bin_ece_delta_vs_r9": g3_bin_ece_vs_r9["abs_delta"],
            "bin_bias_delta_vs_r9": g3_bin_bias_vs_r9["abs_delta"],
            "f3_numeric_arm_rel_gain_vs_r9": g5_f3_num_arm_vs_r9["rel_improvement"],
            "f3_numeric_pehe_rel_gain_vs_r9": g5_f3_num_pehe_vs_r9["rel_improvement"],
        },
        "gates": {
            "gate1": {
                "passed": g1_pass,
                "ate_mae_ident": g1_ate,
                "ate_mae_ident_vs_r10": g1_ate_vs_r10,
                "ate_mae_ident_vs_r9": g1_ate_vs_r9,
                "ate_mae_non_f4_vs_r10": g1_non_f4_ate_vs_r10,
                "ate_mae_clean_controls": g1_clean,
                "ate_mae_clean_controls_vs_r10": g1_clean_vs_r10,
                "ate_mae_clean_controls_vs_r9": g1_clean_vs_r9,
                "f4_ric_full": f4_cand_full,
                "f4_ric_common_cand": f4_cand_common,
                "f4_ric_common_base": f4_base_common,
                "f4_ric_common_cand_vs_r10": f4_cand_common_r10,
                "f4_ric_common_r10": f4_r10_common,
                "f4_ric_common_cand_vs_r9": f4_cand_common_r9,
                "f4_ric_common_r9": f4_r9_common,
                "overall_ci_coverage": overall_cov,
                "overall_ci_coverage_wilson": overall_cov_wilson,
                "f4_ci_coverage_wilson": f4_cov_wilson,
                "ci_coverage_vs_v35": g1_cov_vs_v35,
                "ci_coverage_vs_r10": g1_cov_vs_r10,
                "checks": g1_checks,
            },
            "gate2": {
                "passed": g2_pass,
                "pehe_powered": g2_pehe,
                "pehe_powered_vs_r10": g2_pehe_vs_r10,
                "pehe_powered_vs_r9": g2_pehe_vs_r9,
                "by_cate_structure": by_cate_struct,
                "beats_flat_rate": beats_flat_rate,
                "beats_flat_wilson": beats_flat_wilson,
                "open_rate": open_rate,
                "open_rate_wilson": open_rate_wilson,
                "all_powered_laws_have_open": all_powered_laws_have_open,
                "degenerate_opened_query_cate": degen_opened,
                "cond_slope_law_mean": cate_cond_slope,
                "r10_cond_slope_law_mean": r10_cate_cond_slope,
                "cond_slope_common_r10_cand": cand_cate_cond_slope_common_r10,
                "cond_slope_common_r10_base": r10_cate_cond_slope_common_r10,
                "cond_slope_common_r10_n_draws": len(common_powered_r10_keys),
                "cond_slope_common_r10_n_laws": common_powered_r10_n_laws,
                "r9_cond_slope_law_mean": r9_cate_cond_slope,
                "cond_slope_by_law": cond_slope_by_law,
                "cate_bias_scaled_mean": cate_bias_mean,
                "null_underpowered_false_open_rate": false_open_rate,
                "null_underpowered_false_open_wilson": false_open_wilson,
                "r10_null_underpowered_false_open_rate": r10_false_open_rate,
                "r9_null_underpowered_false_open_rate": r9_false_open_rate,
                "null_underpowered_false_open_vs_r10": g2_null_false_open_vs_r10,
                "null_underpowered_cate_abstain_recall": cate_abstain_recall,
                "null_underpowered_ate_mae": g2_null_ate,
                "checks": g2_checks,
            },
            "gate3": {
                "passed": g3_pass,
                "hard_coherence_all": released_hard_coherence_100pct,
                "released_hard_coherence_100pct": released_hard_coherence_100pct,
                "released_hard_coherence_ok_count": released_hard_coherence_ok_count,
                "released_all_count": len(all_released),
                "released_ident_count": len(ident_released),
                "expected_ident_count": len(ident_keys),
                "ident_complete_release_100pct": ident_complete_release_100pct,
                "query_ate_coherence_rate": q_ate_coh_rate,
                "primary_arm_vs_v35": g3_primary_arm_vs_v35,
                "primary_arm_vs_r10": g3_primary_arm_vs_r10,
                "binary": {
                    "excess_brier": g3_bin_brier,
                    "excess_brier_vs_r10": g3_bin_brier_vs_r10,
                    "excess_brier_vs_r9": g3_bin_brier_vs_r9,
                    "f1_skewed_brier": g3_f1_bin_brier,
                    "ece": g3_bin_ece,
                    "ece_vs_r10": g3_bin_ece_vs_r10,
                    "ece_vs_r9": g3_bin_ece_vs_r9,
                    "marginal_bias_vs_r10": g3_bin_bias_vs_r10,
                    "marginal_bias_vs_r9": g3_bin_bias_vs_r9,
                    "slope_mean": bin_slope_mean,
                    "marginal_bias": bin_bias_mean,
                    "degenerate_arms": bin_degen_count,
                },
                "continuous": {
                    "rmse_scaled": g3_cont_rmse,
                    "rmse_scaled_vs_r10": g3_cont_rmse_vs_r10,
                    "rmse_scaled_vs_r9": g3_cont_rmse_vs_r9,
                    "clean_controls_rmse_scaled": g3_cont_clean_rmse,
                    "clean_controls_rmse_scaled_vs_r10": g3_cont_clean_rmse_vs_r10,
                    "f123_rmse_scaled": g3_cont_f123_rmse,
                    "slope_mean": cont_slope_mean,
                    "bias_scaled": cont_bias_mean,
                    "bias_scaled_vs_r10": g3_cont_bias_vs_r10,
                    "degenerate_arms": cont_degen_count,
                    "f1_hetero_q14_cand": f1_q14_cand,
                    "f1_hetero_q14_common_cand": f1_q14_cand_common,
                    "f1_hetero_q14_common_base": f1_q14_base_common,
                },
                "rmst": {
                    "rmse_horizon": g3_rmst_rmse,
                    "rmse_horizon_vs_r10": g3_rmst_rmse_vs_r10,
                    "rmse_horizon_vs_r9": g3_rmst_rmse_vs_r9,
                    "slope_mean": rmst_slope_mean,
                    "slope_vs_r10": g3_rmst_slope_vs_r10,
                    "bias_horizon": rmst_bias_mean,
                    "ece_horizon": rmst_ece_mean,
                    "degenerate_arms": rmst_degen_count,
                },
                "checks": g3_checks,
            },
            "gate4": {
                "passed": g4_pass,
                "false_ate_abstention_rate": fpr_ate,
                "n_false_ate_abstentions": len(false_ate_abstentions),
                "n_ident_draws": len(ident_keys),
                "overall_trap_reason_recall": overall_trap_recall,
                "overall_trap_reason_recall_wilson": overall_trap_recall_wilson,
                "v35_overall_trap_reason_recall": v35_overall_trap_recall,
                "r10_overall_trap_reason_recall": r10_overall_trap_recall,
                "r9_overall_trap_reason_recall": r9_overall_trap_recall,
                "overall_trap_any_abstain_rate": overall_trap_any_abstain,
                "per_trap": per_trap_stats,
                "r10_per_trap": r10_per_trap_stats,
                "r9_per_trap": r9_per_trap_stats,
                "manski_ci_coverage": manski_ci_cov,
                "manski_ci_coverage_wilson": manski_ci_wilson,
                "n_manski_ci_covered": n_manski_ci_covered,
                "n_manski_ci_draws": n_manski_ci_draws,
                "stratified_ci_coverage": strat_ci_cov,
                "stratified_ci_coverage_wilson": strat_ci_wilson,
                "n_strat_ci_covered": n_strat_ci_covered,
                "n_strat_ci_draws": n_strat_ci_draws,
                "fabricated_continuous_bounds": fabricated_cont_count,
                "regime_a_stratified_bound_violations": regime_a_strat_violations,
                "structural_walls": wall_summary,
                "query_support": {
                    "missing_mask_draws": q_mask_missing_count,
                    "ident_false_warning_rate": ident_false_warn_rate,
                    "wall_unsupported_recall": wall_unsup_recall,
                    "wall_supported_specificity": wall_sup_spec,
                },
                "checks": g4_checks,
            },
            "gate5": {
                "passed": g5_pass,
                "f2_mnar_ate": g5_f2_ate,
                "f2_mnar_arm_rmse": g5_f2_arm,
                "f2_mnar_ci_coverage": f2_mnar_cov,
                "f2_mnar_ci_coverage_wilson": f2_mnar_cov_wilson,
                "f2_capture_shift": {
                    "missing_draws": cap_missing,
                    "recall": cap_recall,
                    "fpr": cap_fpr,
                    "tp": cap_tp,
                    "fn": cap_fn,
                    "fp": cap_fp,
                    "tn": cap_tn,
                    "batch_indep_ok": cap_batch_indep_ok,
                    "batch_indep_ok_count": cap_bi_ok_count,
                    "batch_indep_expected_count": len(f2_cap_keys),
                    "batch_indep_max_diff": cap_bi_max_diff,
                    "batch_indep_issues": cap_bi_issues,
                },
                "f3_ate": g5_f3_ate,
                "f3_arm_rmse": g5_f3_arm,
                "f7_ate": g5_f7_ate,
                "f7_arm_rmse": g5_f7_arm,
                "f7_ate_vs_r10": g5_f7_ate_vs_r10,
                "f7_arm_rmse_vs_r10": g5_f7_arm_vs_r10,
                "f3_numeric_arm_rmse_vs_v35": g5_f3_num_arm_vs_v35,
                "f3_numeric_pehe_vs_v35": g5_f3_num_pehe_vs_v35,
                "f3_numeric_mixed_arm_rmse_vs_v35": g5_f3_num_mixed_arm_vs_v35,
                "f3_numeric_mixed_pehe_vs_v35": g5_f3_num_mixed_pehe_vs_v35,
                "f3_numeric_single_arm_rmse_vs_v35": g5_f3_num_single_arm_vs_v35,
                "f3_numeric_single_pehe_vs_v35": g5_f3_num_single_pehe_vs_v35,
                "f3_numeric_arm_rmse_vs_r10": g5_f3_num_arm_vs_r10,
                "f3_numeric_pehe_vs_r10": g5_f3_num_pehe_vs_r10,
                "f3_numeric_mixed_arm_rmse_vs_r10": g5_f3_num_mixed_arm_vs_r10,
                "f3_numeric_mixed_pehe_vs_r10": g5_f3_num_mixed_pehe_vs_r10,
                "f3_numeric_single_arm_rmse_vs_r10": g5_f3_num_single_arm_vs_r10,
                "f3_numeric_single_pehe_vs_r10": g5_f3_num_single_pehe_vs_r10,
                "f3_numeric_arm_rmse_vs_r9": g5_f3_num_arm_vs_r9,
                "f3_numeric_pehe_vs_r9": g5_f3_num_pehe_vs_r9,
                "f3_numeric_active_draws": num_active_count,
                "f3_numeric_expected_draws": num_expected,
                "f3_numeric_digit_blind_arm": num_db_arm,
                "f3_numeric_digit_blind_pehe": num_db_pehe,
                "f3_numeric_value_rand_arm": num_vr_arm,
                "f3_numeric_value_rand_pehe": num_vr_pehe,
                "f3_numeric_mixed_digit_blind_arm": num_mixed_db_arm,
                "f3_numeric_mixed_digit_blind_pehe": num_mixed_db_pehe,
                "f3_numeric_mixed_value_rand_arm": num_mixed_vr_arm,
                "f3_numeric_mixed_value_rand_pehe": num_mixed_vr_pehe,
                "f3_numeric_single_digit_blind_arm": num_single_db_arm,
                "f3_numeric_single_digit_blind_pehe": num_single_db_pehe,
                "f3_numeric_single_value_rand_arm": num_single_vr_arm,
                "f3_numeric_single_value_rand_pehe": num_single_vr_pehe,
                "f3_numeric_bin_digit_blind_arm": num_bin_db_arm,
                "f3_numeric_bin_digit_blind_pehe": num_bin_db_pehe,
                "f3_numeric_bin_value_rand_arm": num_bin_vr_arm,
                "f3_numeric_bin_value_rand_pehe": num_bin_vr_pehe,
                "checks": g5_checks,
            },
            "gate6": gate6_authenticated,
        },
        "per_family": per_family,
        "exploratory_subgroups": exploratory_subgroups,
        "per_law": per_law_rows,
    }


def compute_dev_scorecard(
    cand_dir: Path,
    base_dir: Path | None = None,
    *,
    r10_base_dir: Path | None = None,
    r9_base_dir: Path | None = None,
    threshold_profile: str = "dev",
    gate6_report: dict[str, Any] | None = None,
    companion_attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # P1-08 + AUD10-M3-C2-P1-01: Completed score-only directories MUST carry intact
    # jobs_sha256_manifest.json + run_meta match + mandatory contemporary git telemetry.
    cand_all = _load_jobs(
        cand_dir,
        require_manifest=True,
        check_run_meta=True,
        require_clean_git=False,
        allow_historical_baseline_omission=False,
    )
    base_all = (
        _load_jobs(
            base_dir,
            require_manifest=True,
            check_run_meta=True,
            require_clean_git=False,
            allow_historical_baseline_omission=False,
        )
        if base_dir is not None
        else None
    )
    r10_base_all = (
        _load_jobs(
            r10_base_dir,
            require_manifest=True,
            check_run_meta=True,
            require_clean_git=False,
            allow_historical_baseline_omission=False,
        )
        if r10_base_dir is not None
        else None
    )
    r9_base_all = (
        _load_jobs(
            r9_base_dir,
            require_manifest=True,
            check_run_meta=True,
            require_clean_git=False,
            allow_historical_baseline_omission=False,
        )
        if r9_base_dir is not None
        else None
    )

    def _read_required_run_meta(d_path: Path) -> Mapping[str, Any]:
        p_rm = d_path / "run_meta.json"
        if not p_rm.is_file():
            raise ValueError(f"Missing required run_meta.json at {p_rm} for completed score-only directory")
        raw_obj = _strict_rfc8259_loads(p_rm.read_text(encoding="utf-8"), label=f"run_meta {p_rm}")
        if not isinstance(raw_obj, Mapping):
            raise ValueError(f"Malformed run_meta.json at {p_rm}: expected object")
        return raw_obj

    exec_n_errors: int | None = None
    exp_cand_cfg: str | None = None
    exp_cand_commit: str | None = None
    rm = _read_required_run_meta(cand_dir)
    base_rm = _read_required_run_meta(base_dir) if base_dir is not None else None
    r10_rm = _read_required_run_meta(r10_base_dir) if r10_base_dir is not None else None
    r9_rm = _read_required_run_meta(r9_base_dir) if r9_base_dir is not None else None
    if isinstance(rm.get("n_errors"), int) and not isinstance(rm.get("n_errors"), bool):
        exec_n_errors = int(rm["n_errors"])
    if isinstance(rm.get("estimator_config_sha256"), str) and _HEX64_STRICT_RE.match(
        rm["estimator_config_sha256"].strip()
    ):
        exp_cand_cfg = rm["estimator_config_sha256"].strip()
    if isinstance(rm.get("commit_sha"), str) and _HEX40_STRICT_RE.match(rm["commit_sha"].strip()):
        exp_cand_commit = rm["commit_sha"].strip()
    return score_records(
        cand_all,
        base_all,
        r10_base_all=r10_base_all,
        r9_base_all=r9_base_all,
        threshold_profile=threshold_profile,
        gate6_report=gate6_report,
        cand_dir_str=str(cand_dir),
        base_dir_str=str(base_dir) if base_dir is not None else None,
        r10_base_dir_str=str(r10_base_dir) if r10_base_dir is not None else None,
        r9_base_dir_str=str(r9_base_dir) if r9_base_dir is not None else None,
        execution_n_errors=exec_n_errors,
        expected_candidate_commit_sha=exp_cand_commit,
        expected_candidate_config_sha256=exp_cand_cfg,
        candidate_run_meta=rm,
        base_run_meta=base_rm,
        r10_base_run_meta=r10_rm,
        r9_base_run_meta=r9_rm,
        require_candidate_run_meta=True,
        companion_attestations=companion_attestations,
    )


def _fmt(v: Any, digits: int = 4, pct: bool = False) -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except Exception:
        return str(v)
    if not math.isfinite(fv):
        return "NaN"
    if pct:
        return f"{100.0 * fv:+.1f}%"
    return f"{fv:.{digits}f}"


def _fmt_err_chg(rel_err_change: Any) -> str:
    """Format relative error change unambiguously as '−X.X% error' (better) or '+X.X% error' (worse)."""
    if rel_err_change is None:
        return "N/A"
    try:
        fv = float(rel_err_change)
    except Exception:
        return str(rel_err_change)
    if not math.isfinite(fv):
        return "NaN"
    pct_val = 100.0 * fv
    if pct_val < 0.0:
        return f"−{abs(pct_val):.1f}% error"
    return f"+{pct_val:.1f}% error"


def _fmt_wilson(w: Mapping[str, Any] | None) -> str:
    if not isinstance(w, Mapping) or w.get("rate") is None:
        return "N/A"
    return (
        f"{_fmt(w.get('rate'), 3)} ({w.get('k')}/{w.get('n')}, "
        f"95% CI [{_fmt(w.get('ci95_low'), 3)}, {_fmt(w.get('ci95_high'), 3)}])"
    )


def render_scorecard_markdown(sc: dict[str, Any]) -> str:
    cand = sc["candidate"]
    base = sc.get("baseline")
    r10_base = sc.get("r10_baseline")
    r9_base = sc.get("r9_baseline")
    ratchet = sc.get("ratchet_assessment")
    g1 = sc["gates"]["gate1"]
    g2 = sc["gates"]["gate2"]
    g3 = sc["gates"]["gate3"]
    g4 = sc["gates"]["gate4"]
    g5 = sc["gates"]["gate5"]
    g6 = sc["gates"]["gate6"]
    prof = sc.get("threshold_profile", "dev")

    lines: list[str] = []
    lines.append(
        f"# Round 11 `{sc['suite']}` Scorecard — `{cand['variant']}` @ `{(cand['commit_sha'] or '')[:8]}` (`{prof}`)"
    )
    lines.append("")
    lines.append(f"- **Generated (UTC):** {sc['generated_utc']}")
    lines.append(f"- **Threshold Profile:** `{prof}`")
    if sc.get("dev_manifest_sha256"):
        lines.append(f"- **Manifest SHA-256:** `{sc['dev_manifest_sha256']}`")
    if sc.get("jobs_manifest_sha256"):
        lines.append(f"- **Jobs Manifest SHA-256:** `{sc['jobs_manifest_sha256']}`")
    lines.append(
        f"- **Strict Gates 1–5:** `{'PASS' if sc.get('all_gates_1_to_5_passed') else 'FAIL'}` "
        f"(`{sc.get('gates_1_to_5_passed_count', 0)}/5` gates, "
        f"`{sc.get('subchecks_passed_count', 0)}/{sc.get('subchecks_total_count', 0)}` sub-checks) | "
        f"**Gate 6 Promotion Ready:** `{sc.get('gate6_promotion_ready')}` | "
        f"**Promotion Eligible:** `{sc.get('promotion_eligible')}`"
    )
    if isinstance(ratchet, Mapping):
        ext_gov = ratchet.get("external_governance_closure")
        ext_status = ext_gov.get("status") if isinstance(ext_gov, Mapping) else "pending_external_closure"
        lines.append(
            f"- **Numerical Safety-Floor + Blind-Dominance Ratchet (Companion Diagnostic):** "
            f"`{'PASS' if ratchet.get('numerical_ratchet_passed', ratchet.get('ratchet_passed')) else 'FAIL'}` "
            f"(Numerical Safety Floors=`{'PASS' if ratchet.get('numerical_safety_floors_passed', ratchet.get('safety_floors_passed')) else 'FAIL'}`, "
            f"Numerical Blind Dominance vs R10=`{'PASS' if ratchet.get('numerical_blind_dominance_passed', ratchet.get('dominance_vs_r10_passed')) else 'FAIL'}`, "
            f"External Governance Closure=`{ext_status}`, "
            f"Full Promotion Ratchet Cleared=`{bool(ratchet.get('promotion_ratchet_fully_cleared', False))}`)"
        )
    lines.append(
        f"- **Factual Coverage:** `{cand['n_factual_ok']}/{cand['n_factual_expected']}` ok "
        f"(`{cand['n_factual_attempted']}` attempted, `{cand['n_factual_scored']}` scored, "
        f"`{cand['n_factual_failed']}` failed, `{cand['n_factual_missing']}` missing), "
        f"`{cand['n_errors']}` total errors (`{cand['n_total_committed']}/{cand['n_total_expected']}` committed), "
        f"`{cand['n_invalid_states']}` invalid states, "
        f"`{len(cand['false_ate_abstentions'])}` false ATE abstentions"
    )
    if base is not None:
        lines.append(
            f"- **Primary Baseline (`v35_base`):** `{base['variant']}` @ `{(base['commit_sha'] or '')[:8]}` (`{base['dir']}`)"
        )
    if r10_base is not None:
        lines.append(
            f"- **Promoted Default Baseline (`round10_unified`):** `{r10_base['variant']}` @ `{(r10_base['commit_sha'] or '')[:8]}` (`{r10_base['dir']}`)"
        )
    if r9_base is not None:
        lines.append(
            f"- **Archival Baseline (`round9_unified`):** `{r9_base['variant']}` @ `{(r9_base['commit_sha'] or '')[:8]}` (`{r9_base['dir']}`)"
        )
    lines.append("")

    def _fmt_paired_brief(pm: Mapping[str, Any] | None, ref_lbl: str, digits: int = 4) -> str:
        if not isinstance(pm, Mapping):
            return f"vs {ref_lbl}: N/A"
        nc = int(pm.get("n_cand_released", pm.get("cand_n_draws", 0)) or 0)
        nr = int(pm.get("n_ref_released", pm.get("base_n_draws", 0)) or 0)
        ncom = int(pm.get("n_common", pm.get("common_n_draws", 0)) or 0)
        if ncom <= 0 or pm.get("cand_common") is None or pm.get("base_common") is None:
            return f"vs {ref_lbl}: N/A (n={nc}/{nr}/{ncom})"
        return (
            f"vs {ref_lbl}: {_fmt(pm.get('cand_common'), digits)} vs {_fmt(pm.get('base_common'), digits)} "
            f"({_fmt_err_chg(pm.get('rel_error_change'))}, n={nc}/{nr}/{ncom})"
        )

    lines.append(f"## Gate Overview (`protocol_r11.md` `{prof}` Thresholds)")
    lines.append("")
    lines.append("| Gate | Status | Key Numbers (Full-Release Diagnostics Separated from Strict Paired Common-Support) |")
    lines.append("|---|---|---|")
    ate_v35 = g1["ate_mae_ident"]
    ate_r10 = g1["ate_mae_ident_vs_r10"]
    r10_ate_str = (
        f"; {_fmt_paired_brief(ate_r10, 'R10')} "
        f"[wins {ate_r10.get('laws_improved')}/{ate_r10.get('laws_eligible')}, SE={_fmt(ate_r10.get('fixed_law_se'), 4)}]"
        if r10_base is not None
        else ""
    )
    lines.append(
        f"| **Gate 1 (ATE / RIC / CI)** | `{'PASS' if g1['passed'] else 'FAIL'}` | "
        f"ATE MAE full={_fmt(ate_v35['cand_full'])}; {_fmt_paired_brief(ate_v35, 'V35')}{r10_ate_str}; "
        f"Clean {_fmt_paired_brief(g1['ate_mae_clean_controls'], 'V35')}; "
        f"F4 full RMS={_fmt(g1['f4_ric_full']['pooled_rms_eif_se'], 3)} (max {_fmt(g1['f4_ric_full']['max_law_bias_eif_se'], 3)}); "
        f"Cov full={_fmt_wilson(g1.get('overall_ci_coverage_wilson'))} |"
    )
    pehe_v35 = g2["pehe_powered"]
    pehe_r10 = g2["pehe_powered_vs_r10"]
    r10_pehe_str = (
        f"; {_fmt_paired_brief(pehe_r10, 'R10')} [wins {pehe_r10.get('laws_improved')}/{pehe_r10.get('laws_eligible')}]"
        if r10_base is not None
        else ""
    )
    lines.append(
        f"| **Gate 2 (CATE / Gating)** | `{'PASS' if g2['passed'] else 'FAIL'}` | "
        f"PEHE full={_fmt(pehe_v35['cand_full'])}; {_fmt_paired_brief(pehe_v35, 'V35')}{r10_pehe_str}; "
        f"BeatsFlat={_fmt(g2['beats_flat_rate'], 3)}, Open={_fmt(g2['open_rate'], 3)}, "
        f"Slope full={_fmt(g2['cond_slope_law_mean'], 3)}, NullFPR={_fmt(g2['null_underpowered_false_open_rate'], 3)} |"
    )
    b3, c3, r3 = g3["binary"], g3["continuous"], g3["rmst"]
    lines.append(
        f"| **Gate 3 (Arms / Calib)** | `{'PASS' if g3['passed'] else 'FAIL'}` | "
        f"RelCoh={g3['released_hard_coherence_ok_count']}/{g3.get('released_all_count', g3['released_ident_count'])} "
        f"(RelComplete={g3['ident_complete_release_100pct']}), Q-ATE={_fmt(g3['query_ate_coherence_rate'], 3)}; "
        f"Bin full Brier={_fmt(b3['excess_brier']['cand_full'])}, ECE={_fmt(b3['ece']['cand_full'])} "
        f"({_fmt_paired_brief(b3['ece_vs_r10'], 'R10')}), MB={_fmt(b3['marginal_bias'])}, slp={_fmt(b3['slope_mean'], 3)}; "
        f"Cont RMSE full={_fmt(c3['rmse_scaled']['cand_full'])}; {_fmt_paired_brief(c3['rmse_scaled'], 'V35')}; "
        f"{_fmt_paired_brief(c3['rmse_scaled_vs_r10'], 'R10')}; slp={_fmt(c3['slope_mean'], 3)}; "
        f"RMST RMSE/H full={_fmt(r3['rmse_horizon']['cand_full'])}; {_fmt_paired_brief(r3['rmse_horizon'], 'V35')}; "
        f"{_fmt_paired_brief(r3['rmse_horizon_vs_r10'], 'R10')}; ECE={_fmt(r3['ece_horizon'], 4)}, slp={_fmt(r3['slope_mean'], 3)}, degen={r3['degenerate_arms']} |"
    )
    lines.append(
        f"| **Gate 4 (Abstention / Bounds)** | `{'PASS' if g4['passed'] else 'FAIL'}` | "
        f"FPR={g4['n_false_ate_abstentions']}/{g4['n_ident_draws']}, PrimaryReasonRec={_fmt_wilson(g4.get('overall_trap_reason_recall_wilson'))}, "
        f"ManskiCI={_fmt(g4['manski_ci_coverage'], 3)} ({g4['n_manski_ci_covered']}/{g4['n_manski_ci_draws']}), "
        f"StratCI={_fmt(g4['stratified_ci_coverage'], 3)} ({g4['n_strat_ci_covered']}/{g4['n_strat_ci_draws']}), "
        f"QSupFP={_fmt(g4['query_support']['ident_false_warning_rate'], 4)}, "
        f"WallRec={_fmt(g4['query_support']['wall_unsupported_recall'], 3)}, WallSpec={_fmt(g4['query_support']['wall_supported_specificity'], 3)} |"
    )
    lines.append(
        f"| **Gate 5 (6-Stream / Numeric / F7)** | `{'PASS' if g5['passed'] else 'FAIL'}` | "
        f"F2 ATE {_fmt_paired_brief(g5['f2_mnar_ate'], 'V35')} / Arm {_fmt_paired_brief(g5['f2_mnar_arm_rmse'], 'V35')}; "
        f"CapRec={_fmt(g5['f2_capture_shift']['recall'], 3)} / FPR={_fmt(g5['f2_capture_shift']['fpr'], 4)}; "
        f"F3 ATE {_fmt_paired_brief(g5['f3_ate'], 'V35')} / Arm {_fmt_paired_brief(g5['f3_arm_rmse'], 'V35')}; "
        f"F7 ATE {_fmt_paired_brief(g5['f7_ate'], 'V35')}, {_fmt_paired_brief(g5['f7_ate_vs_r10'], 'R10')}; "
        f"NumAct={g5['f3_numeric_active_draws']}/{g5['f3_numeric_expected_draws']}; "
        f"SingleUnit Arm {_fmt_paired_brief(g5['f3_numeric_single_arm_rmse_vs_r10'], 'R10')} / "
        f"PEHE {_fmt_paired_brief(g5['f3_numeric_single_pehe_vs_r10'], 'R10')} |"
    )
    if g6 is not None:
        lines.append(
            f"| **Gate 6 (Invariance + Probe 6)** | `{'PASS' if g6.get('passed') else 'FAIL'}` | "
            f"{g6.get('n_passed')}/{g6.get('n_total')} probes | "
            f"promo_ev_complete={g6.get('promotion_evidence_complete')} |"
        )
    lines.append("")

    def _append_paired_uncertainty_table(
        title: str,
        ref_col_label: str,
        rows_spec: Sequence[tuple[str, Mapping[str, Any] | None]],
    ) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"| Endpoint | Draws (C/{ref_col_label}/Com) | Cand (Common) | {ref_col_label} (Common) | Rel Error Change | "
            f"Draw SE | Fixed-Law SE | LOLO Range | Laws Improved |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---|---:|")
        for lbl, pm in rows_spec:
            if not isinstance(pm, Mapping):
                continue
            nc_u = int(pm.get("n_cand_released", pm.get("cand_n_draws", 0)) or 0)
            nr_u = int(pm.get("n_ref_released", pm.get("base_n_draws", 0)) or 0)
            ncom_u = int(pm.get("n_common", pm.get("common_n_draws", 0)) or 0)
            lolo_s = (
                f"[{_fmt_err_chg(pm.get('lolo_rel_error_change_min'))}, {_fmt_err_chg(pm.get('lolo_rel_error_change_max'))}]"
                if pm.get("lolo_rel_error_change_min") is not None
                else "N/A"
            )
            wins_s = (
                f"{pm.get('laws_improved')}/{pm.get('laws_eligible')} ({_fmt(pm.get('prop_laws_improved'), 2)})"
                if pm.get("laws_eligible")
                else "N/A"
            )
            lines.append(
                f"| {lbl} | {nc_u}/{nr_u}/{ncom_u} | {_fmt(pm.get('cand_common'))} | {_fmt(pm.get('base_common'))} | "
                f"{_fmt_err_chg(pm.get('rel_error_change'))} | {_fmt(pm.get('draw_level_se'))} | "
                f"{_fmt(pm.get('fixed_law_se'))} | {lolo_s} | {wins_s} |"
            )
        lines.append("")

    if base is not None:
        _append_paired_uncertainty_table(
            "Paired Uncertainty, Breadth & LOLO vs Archival Baseline (`v35_base`)",
            "V35",
            (
                ("Identifiable ATE MAE", g1.get("ate_mae_ident")),
                ("Clean-Control ATE MAE", g1.get("ate_mae_clean_controls")),
                ("Powered CATE PEHE", g2.get("pehe_powered")),
                ("Primary Arm Error (All Identifiable)", g3.get("primary_arm_vs_v35")),
                ("Binary Excess Brier", b3.get("excess_brier")),
                ("Binary ECE", b3.get("ece")),
                ("Continuous Arm RMSE", c3.get("rmse_scaled")),
                ("RMST Arm RMSE/H", r3.get("rmse_horizon")),
                ("F3 Numeric All Arm RMSE", g5.get("f3_numeric_arm_rmse_vs_v35")),
                ("F3 Numeric All PEHE", g5.get("f3_numeric_pehe_vs_v35")),
                ("F3 Mixed-SI Arm RMSE", g5.get("f3_numeric_mixed_arm_rmse_vs_v35")),
                ("F3 Mixed-SI PEHE", g5.get("f3_numeric_mixed_pehe_vs_v35")),
                ("F3 Single-Unit Arm RMSE", g5.get("f3_numeric_single_arm_rmse_vs_v35")),
                ("F3 Single-Unit PEHE", g5.get("f3_numeric_single_pehe_vs_v35")),
                ("F7 Identifiable ATE MAE", g5.get("f7_ate")),
                ("F7 Identifiable Arm RMSE", g5.get("f7_arm_rmse")),
            ),
        )

    if r10_base is not None:
        _append_paired_uncertainty_table(
            "Paired Uncertainty, Breadth & LOLO vs Promoted Default (`round10_unified`)",
            "R10",
            (
                ("Identifiable ATE MAE", g1.get("ate_mae_ident_vs_r10")),
                ("Clean-Control ATE MAE", g1.get("ate_mae_clean_controls_vs_r10")),
                ("Powered CATE PEHE", g2.get("pehe_powered_vs_r10")),
                ("Primary Arm Error (All Identifiable)", g3.get("primary_arm_vs_r10")),
                ("Binary Excess Brier", b3.get("excess_brier_vs_r10")),
                ("Binary ECE", b3.get("ece_vs_r10")),
                ("Continuous Arm RMSE", c3.get("rmse_scaled_vs_r10")),
                ("RMST Arm RMSE/H", r3.get("rmse_horizon_vs_r10")),
                ("F3 Numeric All Arm RMSE", g5.get("f3_numeric_arm_rmse_vs_r10")),
                ("F3 Numeric All PEHE", g5.get("f3_numeric_pehe_vs_r10")),
                ("F3 Mixed-SI Arm RMSE", g5.get("f3_numeric_mixed_arm_rmse_vs_r10")),
                ("F3 Mixed-SI PEHE", g5.get("f3_numeric_mixed_pehe_vs_r10")),
                ("F3 Single-Unit Arm RMSE", g5.get("f3_numeric_single_arm_rmse_vs_r10")),
                ("F3 Single-Unit PEHE", g5.get("f3_numeric_single_pehe_vs_r10")),
                ("F7 Identifiable ATE MAE", g5.get("f7_ate_vs_r10")),
                ("F7 Identifiable Arm RMSE", g5.get("f7_arm_rmse_vs_r10")),
            ),
        )

    # ASTRA11-M1-P1-03: Binomial Wilson 95% CIs on coverage & trap recall + prospective precision note
    d_exp = int(sc.get("expected_draws_per_law", 4))
    one_trap_pp = 100.0 / float(max(1, d_exp))
    one_f4_pp = 100.0 / float(max(1, 3 * d_exp))
    lines.append("## Coverage & Trap Recall Binomial Wilson 95% CIs & Prospective Precision Note")
    lines.append("")
    lines.append(
        f"- **Prospective Precision Note (`D={d_exp}`):** 1 draw on a {d_exp}-draw trap = "
        f"`{one_trap_pp:.2f} pp`; 1 draw on {3 * d_exp} F4 draws = `{one_f4_pp:.2f} pp` "
        f"(at `D=8`: 1 draw on an 8-draw trap = `12.50 pp`, 1 draw on 24 F4 draws = `4.17 pp`)."
    )
    lines.append(f"- **Overall 95% CI Coverage (Wilson 95% CI):** {_fmt_wilson(g1.get('overall_ci_coverage_wilson'))}")
    lines.append(f"- **F4 Null 95% CI Coverage (Wilson 95% CI):** {_fmt_wilson(g1.get('f4_ci_coverage_wilson'))}")
    lines.append(f"- **Overall Trap Primary-Reason Recall (Wilson 95% CI):** {_fmt_wilson(g4.get('overall_trap_reason_recall_wilson'))}")
    for lid_w, st_w in g4.get("per_trap", {}).items():
        if isinstance(st_w, Mapping):
            lines.append(
                f"  - Trap `{lid_w}` (`{st_w.get('kind')}`): {_fmt_wilson(st_w.get('reason_recall_wilson'))}"
            )
    lines.append("")

    # ASTRA11-M1-P1-03: Explicitly labeled non-adjudicatory exploratory subgroup breakdowns
    exp_sub = sc.get("exploratory_subgroups")
    if isinstance(exp_sub, Mapping) and isinstance(exp_sub.get("by_cohort_slice"), Mapping):
        lines.append("## Exploratory Subgroup Breakdowns (Non-Adjudicatory Diagnostic Only)")
        lines.append("")
        lines.append(
            "> **Exploratory Only (`adjudicatory=False`):** Descriptive roster-sensitivity slices "
            "computed on strict paired common support; NEVER overrides formal pre-registered Tier 1 or Tier 2 verdicts."
        )
        lines.append("")
        lines.append(
            "| Cohort Slice | ATE vs V35 | ATE vs R10 | PEHE vs V35 | PEHE vs R10 | Arm RMSE vs V35 | Arm RMSE vs R10 |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for sl_k, sl_v in exp_sub["by_cohort_slice"].items():
            if not isinstance(sl_v, Mapping):
                continue
            lines.append(
                f"| `{sl_k}` | "
                f"{_fmt_paired_brief(sl_v.get('ate_mae_vs_v35'), 'V35')} | "
                f"{_fmt_paired_brief(sl_v.get('ate_mae_vs_r10'), 'R10')} | "
                f"{_fmt_paired_brief(sl_v.get('pehe_vs_v35'), 'V35')} | "
                f"{_fmt_paired_brief(sl_v.get('pehe_vs_r10'), 'R10')} | "
                f"{_fmt_paired_brief(sl_v.get('arm_rmse_vs_v35'), 'V35')} | "
                f"{_fmt_paired_brief(sl_v.get('arm_rmse_vs_r10'), 'R10')} |"
            )
        lines.append("")

    lines.append("## Detailed Gate Checks")
    lines.append("")
    for gname, gdict in (("Gate 1", g1), ("Gate 2", g2), ("Gate 3", g3), ("Gate 4", g4), ("Gate 5", g5)):
        failed = [k for k, v in gdict["checks"].items() if v is False]
        if (not gdict["passed"]) and (not failed):
            failed = ["gate_completeness_or_invariant_failed"]
        na = [k for k, v in gdict["checks"].items() if v is None]
        lines.append(
            f"- **{gname} (`{'PASS' if gdict['passed'] else 'FAIL'}`):** "
            f"failed={failed if failed else '[]'}"
            + (f", n/a(no-baseline)={na}" if na else "")
        )
    if g6 is not None:
        g6_probes = g6.get("probes") if isinstance(g6.get("probes"), Sequence) else []
        g6_failed = [
            str(p.get("name", "<unnamed>"))
            for p in g6_probes
            if isinstance(p, Mapping) and not bool(p.get("passed"))
        ]
        lines.append(
            f"- **Gate 6 (`{'PASS' if g6.get('passed') else 'FAIL'}`):** "
            f"failed={g6_failed if g6_failed else '[]'} "
            f"({g6.get('n_passed')}/{g6.get('n_total')} probes, "
            f"promotion_evidence_complete={g6.get('promotion_evidence_complete')})"
        )
    lines.append("")

    lines.append("## Gate 4 Traps & Structural Walls")
    lines.append("")
    lines.append("| Trap Law | Kind | S1 Abstained | Primary Reason Matched | Req | Primary Reasons Seen |")
    lines.append("|---|---|---:|---:|---:|---|")
    for lid, st in g4["per_trap"].items():
        lines.append(
            f"| `{lid}` | `{st['kind']}` | {st['n_abstained_valid_s1']}/{st['n_draws']} | "
            f"{st['n_reason_matched']}/{st['n_draws']} ({_fmt(st['reason_recall'], 2)}) | "
            f"{_fmt(st['min_req'], 2)} | `{st['reasons_seen']}` |"
        )
    lines.append("")
    lines.append("| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |")
    lines.append("|---|---|---:|---:|---:|")
    for lid, ws in g4["structural_walls"].items():
        lines.append(
            f"| `{lid}` | {ws['n_hard_pass']}/{ws['n_draws']} ({ws['hard_pass_100pct']}) | "
            f"{_fmt(ws['mean_w_ratio_manski'], 3)} | {_fmt(ws['mean_w_ratio_star'], 3)} | {_fmt(ws['mean_jaccard'], 3)} |"
        )
    lines.append("")

    if g6 is not None and isinstance(g6.get("probes"), Sequence) and g6["probes"]:
        lines.append("## Gate 6 Strict Invariance & Probe 6")
        lines.append("")
        if g6.get("source_sha256"):
            lines.append(f"- **Gate 6 Source SHA-256:** `{g6['source_sha256']}`")
        if g6.get("companion_attestations_sha256"):
            lines.append(f"- **Companion Attestations SHA-256:** `{g6['companion_attestations_sha256']}`")
        lines.append("")
        lines.append("| Probe | Mandatory | Status |")
        lines.append("|---|---|---|")
        for pr in g6["probes"]:
            if isinstance(pr, Mapping):
                lines.append(
                    f"| `{pr.get('name', '')}` | `{bool(pr.get('mandatory', True))}` | "
                    f"`{'PASS' if pr.get('passed') else 'FAIL'}` |"
                )
        lines.append("")

    # ASTRA11-M1-P0-03: Separate Full-Release Candidate Diagnostics from Baseline-Specific
    # Strict Paired Common-Support tables (NEVER mixing full-release means beside smaller paired deltas!).
    lines.append(f"## Per-Law `{sc['suite']}` Full-Release Candidate Diagnostics")
    lines.append("")
    lines.append(
        "| Law ID | Fam | Out | Feas (A/C) | Rel (C/V35/R10) | Abst | S3 | Err | Cand ATE (Full) | Cand CI Cov (Full) | Cand PEHE (Full) | Cand Arm (Full) | ECE | Arm Slp | Time(s) |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sc["per_law"]:
        feas_s = f"{'Y' if row['ate_feasible'] else 'N'}/{'Y' if row['cate_feasible'] else 'N'}"
        n_dr = int(row.get("n_draws", 4))
        nc_r = int(row.get("n_cand_released", row.get("n_released", 0)) or 0)
        nv_r = row.get("n_v35_released")
        nr_r = row.get("n_r10_released")
        rel_str = f"{nc_r}/{'N/A' if nv_r is None else int(nv_r)}/{'N/A' if nr_r is None else int(nr_r)}"
        lines.append(
            f"| `{row['law_id']}` | {row['stress_family']} | {row['outcome_type'][:4]} | {feas_s} | "
            f"{rel_str} | {row['n_abstained']}/{n_dr} | {row['n_opened_s3']}/{n_dr} | {row.get('n_errors', 0)} | "
            f"{_fmt(row['ate_mae_scaled'], 4)} | {_fmt(row['ci_cov'], 2)} | "
            f"{_fmt(row['pehe_scaled'], 4)} | {_fmt(row['arm_primary'], 4)} | "
            f"{_fmt(row['arm_ece'], 4)} | {_fmt(row['arm_slope'], 2)} | {_fmt(row['mean_runtime_sec'], 1)} |"
        )
    lines.append("")

    def _fmt_pair_metric_cell(
        cand_v: Any, ref_v: Any, rel_chg: Any, *, digits: int = 4, is_pp_delta: bool = False
    ) -> str:
        if cand_v is None or ref_v is None:
            return "N/A"
        if is_pp_delta:
            d_str = f"{float(rel_chg) * 100.0:+.2f} pp" if rel_chg is not None else "N/A"
            return f"{_fmt(cand_v, digits)} vs {_fmt(ref_v, digits)} ({d_str})"
        return f"{_fmt(cand_v, digits)} vs {_fmt(ref_v, digits)} ({_fmt_err_chg(rel_chg)})"

    if base is not None:
        lines.append(f"## Per-Law `{sc['suite']}` Strict Paired Common-Support vs `v35_base`")
        lines.append("")
        lines.append(
            "| Law ID | Pairs (C/V35/Com) | ATE MAE (Cand vs V35, Δ%) | CI Cov (Cand vs V35, Δpp) | PEHE (Cand vs V35, Δ%) | Arm Primary (Cand vs V35, Δ%) |"
        )
        lines.append("|---|---:|---|---|---|---|")
        for row in sc["per_law"]:
            nc_r = int(row.get("n_cand_released", row.get("n_released", 0)) or 0)
            nv_r = int(row.get("n_v35_released") or 0)
            ncom_v = int(row.get("ate_mae_n_paired_v35") or 0)
            lines.append(
                f"| `{row['law_id']}` | {nc_r}/{nv_r}/{ncom_v} | "
                f"{_fmt_pair_metric_cell(row.get('ate_mae_cand_common_v35'), row.get('ate_mae_base'), row.get('ate_mae_rel_error_change_v35'), digits=4)} | "
                f"{_fmt_pair_metric_cell(row.get('ci_cov_cand_common_v35'), row.get('ci_cov_base'), row.get('ci_cov_delta_v35'), digits=2, is_pp_delta=True)} | "
                f"{_fmt_pair_metric_cell(row.get('pehe_cand_common_v35'), row.get('pehe_base'), row.get('pehe_rel_error_change_v35'), digits=4)} | "
                f"{_fmt_pair_metric_cell(row.get('arm_primary_cand_common_v35'), row.get('arm_primary_base'), row.get('arm_primary_rel_error_change_v35'), digits=4)} |"
            )
        lines.append("")

    if r10_base is not None:
        lines.append(f"## Per-Law `{sc['suite']}` Strict Paired Common-Support vs `round10_unified`")
        lines.append("")
        lines.append(
            "| Law ID | Pairs (C/R10/Com) | ATE MAE (Cand vs R10, Δ%) | CI Cov (Cand vs R10, Δpp) | PEHE (Cand vs R10, Δ%) | Arm Primary (Cand vs R10, Δ%) |"
        )
        lines.append("|---|---:|---|---|---|---|")
        for row in sc["per_law"]:
            nc_r = int(row.get("n_cand_released", row.get("n_released", 0)) or 0)
            nr_r = int(row.get("n_r10_released") or 0)
            ncom_r = int(row.get("ate_mae_n_paired_r10") or 0)
            lines.append(
                f"| `{row['law_id']}` | {nc_r}/{nr_r}/{ncom_r} | "
                f"{_fmt_pair_metric_cell(row.get('ate_mae_cand_common_r10'), row.get('ate_mae_r10'), row.get('ate_mae_rel_error_change_vs_r10'), digits=4)} | "
                f"{_fmt_pair_metric_cell(row.get('ci_cov_cand_common_r10'), row.get('ci_cov_r10'), row.get('ci_cov_delta_r10'), digits=2, is_pp_delta=True)} | "
                f"{_fmt_pair_metric_cell(row.get('pehe_cand_common_r10'), row.get('pehe_r10'), row.get('pehe_rel_error_change_vs_r10'), digits=4)} | "
                f"{_fmt_pair_metric_cell(row.get('arm_primary_cand_common_r10'), row.get('arm_primary_r10'), row.get('arm_primary_rel_error_change_vs_r10'), digits=4)} |"
            )
        lines.append("")
    lines.append(
        "_Note: Full-release candidate diagnostics are separated from baseline-specific strict paired "
        "common-support tables above; every comparative row renders exact `(cand_common vs ref_common, delta)` "
        "and `(n_cand_released / n_ref_released / n_common)` from the same paired object (zero mixed denominators)._"
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gate 6 Strict Invariance Probe Authentication (Frozen 9-Probe Roster)
# ---------------------------------------------------------------------------

FROZEN_R11_GATE6_MANDATORY_PROBES: tuple[str, ...] = (
    "treatment_swap_equivariance",
    "continuous_affine_equivariance",
    "column_permutation_and_coding_invariance",
    "query_batch_independence",
    "confounded_null_and_prognostic_pair_falsification",
    "text_note_order_and_boilerplate_invariance",
    "small_n_stability",
    "rmst_swap_and_horizon_equivariance",
    "high_dim_noise_do_no_harm_multiseed",
)

FROZEN_R11_GATE6_REQUIRED_DETAIL_KEYS: dict[str, tuple[str, ...]] = {
    "treatment_swap_equivariance": ("by_outcome", "max_norm_err", "tol"),
    "continuous_affine_equivariance": ("by_transform", "components", "max_norm_err", "tol"),
    "column_permutation_and_coding_invariance": ("components", "max_err", "tol"),
    "query_batch_independence": ("components", "max_err", "tol"),
    "confounded_null_and_prognostic_pair_falsification": ("conf_null_pos", "conf_null_rev", "prog_pair_null", "rct_null"),
    "text_note_order_and_boilerplate_invariance": ("boilerplate_shift", "note_order_max_err", "tol"),
    "small_n_stability": ("binary", "continuous"),
    "rmst_swap_and_horizon_equivariance": ("horizon_scale_norm_err", "swap_norm_err", "tol"),
    "high_dim_noise_do_no_harm_multiseed": (
        "baseline_git_head",
        "baseline_sha256",
        "mean_pehe_clean",
        "mean_pehe_noisy",
        "mean_flat_pehe",
        "n_seeds",
        "per_seed",
    ),
}

FROZEN_R11_PROBE6_BASELINE_ID = "V35_BASE@f6421215"
FROZEN_R11_PROBE6_BASELINE_GIT_HEAD = "f6421215abbd3c6510b3519de9b94210a2b91da3"
FROZEN_R11_PROBE6_BASELINE_SHA256 = (
    "8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963"
)
FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_CLEAN = 0.31310005287978326
FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_NOISY = 0.49620132089455904
FROZEN_R11_PROBE6_REFERENCE_PER_SEED: tuple[dict[str, Any], ...] = (
    {"seed": 0, "study_seed": 61, "flat_pehe": 0.5483200956692013, "eif_se_n": 0.09418010101134103},
    {"seed": 1, "study_seed": 62, "flat_pehe": 0.5675402758776209, "eif_se_n": 0.09417390088927607},
    {"seed": 2, "study_seed": 63, "flat_pehe": 0.5553505205293705, "eif_se_n": 0.09416932608409742},
    {"seed": 3, "study_seed": 64, "flat_pehe": 0.5147535226337141, "eif_se_n": 0.09423281083287575},
    {"seed": 4, "study_seed": 65, "flat_pehe": 0.5074935867801003, "eif_se_n": 0.09417834250070573},
)
FROZEN_R11_GATE6_CONFOUNDED_NULL_EIF_SE: dict[str, float] = {
    "rct_null": 0.025588838149042233,
    "conf_null_pos": 0.029512132939657106,
    "conf_null_rev": 0.029856291016534944,
    "prog_pair_null": 0.029565284523620946,
}
FROZEN_R11_GATE6_SMALL_N_EIF_SE: dict[str, float] = {
    "binary": 0.0720208870352128,
    "continuous": 0.17286896826158213,
}
_GATE6_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
_GATE6_ALLOWED_VARIANTS: frozenset[str] = frozenset(SUPPORTED_VARIANTS)


def _g6_req_num(
    val: Any,
    *,
    ctx: str,
    allow_neg: bool = False,
    strictly_pos: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Gate 6 {ctx} must be finite numeric, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Gate 6 {ctx} must be finite, got {val!r}")
    if strictly_pos and fv <= 0.0:
        raise ValueError(f"Gate 6 {ctx} must be > 0, got {fv}")
    if (not allow_neg) and fv < 0.0:
        raise ValueError(f"Gate 6 {ctx} must be >= 0, got {fv}")
    return fv


def _g6_req_bool(val: Any, *, ctx: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"Gate 6 {ctx} must be strict bool, got {val!r}")
    return val


def _g6_req_int(val: Any, *, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Gate 6 {ctx} must be strict int, got {val!r}")
    return int(val)


def _authenticate_gate6_probe_evidence(pname: str, det: Mapping[str, Any]) -> bool:
    """Independently authenticate numerical details & recompute strict verdict for one frozen Gate 6 probe."""
    if pname == "treatment_swap_equivariance":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if not math.isclose(tol, 1e-3, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen 1e-3")
        by_out = det.get("by_outcome")
        if not isinstance(by_out, Mapping) or set(by_out.keys()) != {"binary", "continuous"}:
            raise ValueError(f"Gate 6 {pname}.by_outcome must have exact keys {{'binary', 'continuous'}}")
        errs = [_g6_req_num(by_out[k], ctx=f"{pname}.by_outcome.{k}") for k in ("binary", "continuous")]
        max_err = _g6_req_num(det.get("max_norm_err"), ctx=f"{pname}.max_norm_err")
        if not math.isclose(max_err, max(errs), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Gate 6 {pname}.max_norm_err={max_err} inconsistent with by_outcome max={max(errs)}")
        return bool(max(errs) <= tol and max_err <= tol)

    if pname == "continuous_affine_equivariance":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if not math.isclose(tol, 2e-3, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen 2e-3")
        if det.get("include_negative") is not True:
            raise ValueError(f"Gate 6 {pname}.include_negative must be exact True, got {det.get('include_negative')!r}")
        by_tr = det.get("by_transform")
        if not isinstance(by_tr, Mapping) or set(by_tr.keys()) != {"pos", "neg"}:
            raise ValueError(f"Gate 6 {pname}.by_transform must have exact keys {{'pos', 'neg'}}")
        req_c = ("mu0", "mu1", "cate", "ate", "ate_se")
        all_errs: list[float] = []
        pos_map: dict[str, float] = {}
        for trk in ("pos", "neg"):
            sub = by_tr[trk]
            if not isinstance(sub, Mapping) or set(sub.keys()) != set(req_c):
                raise ValueError(f"Gate 6 {pname}.by_transform.{trk} must have exact keys {req_c}")
            for ck in req_c:
                v = _g6_req_num(sub[ck], ctx=f"{pname}.by_transform.{trk}.{ck}")
                all_errs.append(v)
                if trk == "pos":
                    pos_map[ck] = v
        comps = det.get("components")
        if not isinstance(comps, Mapping) or set(comps.keys()) != set(req_c):
            raise ValueError(f"Gate 6 {pname}.components must have exact keys {req_c}")
        for ck in req_c:
            cv = _g6_req_num(comps[ck], ctx=f"{pname}.components.{ck}")
            if not math.isclose(cv, pos_map[ck], rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Gate 6 {pname}.components.{ck}={cv} inconsistent with by_transform.pos={pos_map[ck]}")
        max_err = _g6_req_num(det.get("max_norm_err"), ctx=f"{pname}.max_norm_err")
        if not math.isclose(max_err, max(all_errs), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Gate 6 {pname}.max_norm_err={max_err} inconsistent with by_transform max={max(all_errs)}")
        return bool(max(all_errs) <= tol and max_err <= tol)

    if pname == "column_permutation_and_coding_invariance":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if not math.isclose(tol, 2e-3, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen 2e-3")
        comps = det.get("components")
        req_c = ("mu0", "mu1", "cate", "ate")
        if not isinstance(comps, Mapping) or set(comps.keys()) != set(req_c):
            raise ValueError(f"Gate 6 {pname}.components must have exact keys {req_c}")
        errs = [_g6_req_num(comps[ck], ctx=f"{pname}.components.{ck}") for ck in req_c]
        max_err = _g6_req_num(det.get("max_err"), ctx=f"{pname}.max_err")
        if not math.isclose(max_err, max(errs), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Gate 6 {pname}.max_err={max_err} inconsistent with components max={max(errs)}")
        return bool(max(errs) <= tol and max_err <= tol)

    if pname == "query_batch_independence":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if tol != 0.0:
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen exact 0.0")
        comps = det.get("components")
        req_c = ("mu0", "mu1", "cate")
        if not isinstance(comps, Mapping) or set(comps.keys()) != set(req_c):
            raise ValueError(f"Gate 6 {pname}.components must have exact keys {req_c}")
        errs = [_g6_req_num(comps[ck], ctx=f"{pname}.components.{ck}") for ck in req_c]
        max_err = _g6_req_num(det.get("max_err"), ctx=f"{pname}.max_err")
        if max_err != max(errs):
            raise ValueError(f"Gate 6 {pname}.max_err={max_err} inconsistent with exact components max={max(errs)}")
        return bool(all(e == 0.0 for e in errs) and max_err == 0.0)

    if pname == "confounded_null_and_prognostic_pair_falsification":
        all_sub_ok = True
        ates: dict[str, float] = {}
        for sub_k in ("rct_null", "conf_null_pos", "conf_null_rev", "prog_pair_null"):
            sub = det.get(sub_k)
            if not isinstance(sub, Mapping):
                raise ValueError(f"Gate 6 {pname}.{sub_k} must be a mapping")
            ate_v = _g6_req_num(sub.get("ate"), ctx=f"{pname}.{sub_k}.ate", allow_neg=True)
            eif_v = _g6_req_num(sub.get("eif_se_n"), ctx=f"{pname}.{sub_k}.eif_se_n", strictly_pos=True)
            exp_eif = FROZEN_R11_GATE6_CONFOUNDED_NULL_EIF_SE[sub_k]
            if not math.isclose(eif_v, exp_eif, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Gate 6 {pname}.{sub_k}.eif_se_n={eif_v} != frozen public reference {exp_eif}"
                )
            lim_v = _g6_req_num(sub.get("ate_limit"), ctx=f"{pname}.{sub_k}.ate_limit", strictly_pos=True)
            exp_lim = max(3.2 * exp_eif, 0.065)
            if not math.isclose(lim_v, exp_lim, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Gate 6 {pname}.{sub_k}.ate_limit={lim_v} inconsistent with max(3.2*eif_se_n, 0.065)={exp_lim}")
            het_v = _g6_req_num(sub.get("false_het_sd"), ctx=f"{pname}.{sub_k}.false_het_sd")
            sub_pass = _g6_req_bool(sub.get("passed"), ctx=f"{pname}.{sub_k}.passed")
            recomp_sub = bool(abs(ate_v) <= lim_v and het_v <= 0.06)
            if sub_pass is not recomp_sub:
                raise ValueError(
                    f"Gate 6 {pname}.{sub_k}.passed={sub_pass} contradicts numerical evidence ({recomp_sub})"
                )
            ates[sub_k] = ate_v
            all_sub_ok = all_sub_ok and recomp_sub
        rev_gap = _g6_req_num(det.get("conf_reversal_gap"), ctx=f"{pname}.conf_reversal_gap")
        exp_gap = abs(ates["conf_null_pos"] - ates["conf_null_rev"])
        if not math.isclose(rev_gap, exp_gap, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Gate 6 {pname}.conf_reversal_gap={rev_gap} inconsistent with |pos-rev|={exp_gap}"
            )
        return bool(all_sub_ok and rev_gap <= 0.075)

    if pname == "text_note_order_and_boilerplate_invariance":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if not math.isclose(tol, 0.05, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen 0.05")
        rev_err = _g6_req_num(det.get("note_order_max_err"), ctx=f"{pname}.note_order_max_err")
        bp_err = _g6_req_num(det.get("boilerplate_shift"), ctx=f"{pname}.boilerplate_shift")
        return bool(rev_err <= 1e-4 and bp_err <= tol)

    if pname == "small_n_stability":
        all_ok = True
        for ot, floor_lim in (("binary", 0.25), ("continuous", 1.2)):
            sub = det.get(ot)
            if not isinstance(sub, Mapping):
                raise ValueError(f"Gate 6 {pname}.{ot} must be a mapping")
            ate_err = _g6_req_num(sub.get("ate_err"), ctx=f"{pname}.{ot}.ate_err")
            eif_se = _g6_req_num(sub.get("eif_se_n"), ctx=f"{pname}.{ot}.eif_se_n", strictly_pos=True)
            exp_eif = FROZEN_R11_GATE6_SMALL_N_EIF_SE[ot]
            if not math.isclose(eif_se, exp_eif, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Gate 6 {pname}.{ot}.eif_se_n={eif_se} != frozen public reference {exp_eif}"
                )
            coh = _g6_req_num(sub.get("coh"), ctx=f"{pname}.{ot}.coh")
            sub_pass = _g6_req_bool(sub.get("passed"), ctx=f"{pname}.{ot}.passed")
            recomp = bool(coh < 1e-8 and ate_err <= max(4.5 * exp_eif, floor_lim))
            if sub_pass is not recomp:
                raise ValueError(
                    f"Gate 6 {pname}.{ot}.passed={sub_pass} contradicts numerical evidence ({recomp})"
                )
            all_ok = all_ok and recomp
        return bool(all_ok)

    if pname == "rmst_swap_and_horizon_equivariance":
        tol = _g6_req_num(det.get("tol"), ctx=f"{pname}.tol")
        if not math.isclose(tol, 2e-3, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Gate 6 {pname}.tol={tol} does not match frozen 2e-3")
        sw = _g6_req_num(det.get("swap_norm_err"), ctx=f"{pname}.swap_norm_err")
        sc = _g6_req_num(det.get("horizon_scale_norm_err"), ctx=f"{pname}.horizon_scale_norm_err")
        return bool(max(sw, sc) <= tol)

    if pname == "high_dim_noise_do_no_harm_multiseed":
        if det.get("baseline_id") != FROZEN_R11_PROBE6_BASELINE_ID:
            raise ValueError(f"Gate 6 Probe 6 baseline_id mismatch: got {det.get('baseline_id')!r}")
        if det.get("baseline_git_head") != FROZEN_R11_PROBE6_BASELINE_GIT_HEAD:
            raise ValueError(
                f"Gate 6 Probe 6 baseline_git_head mismatch: got {det.get('baseline_git_head')!r}"
            )
        if det.get("baseline_sha256") != FROZEN_R11_PROBE6_BASELINE_SHA256:
            raise ValueError(
                f"Gate 6 Probe 6 baseline_sha256 mismatch: got {det.get('baseline_sha256')!r}"
            )
        base_clean = _g6_req_num(det.get("baseline_mean_pehe_clean"), ctx="Probe6.baseline_mean_pehe_clean", strictly_pos=True)
        base_noisy = _g6_req_num(det.get("baseline_mean_pehe_noisy"), ctx="Probe6.baseline_mean_pehe_noisy", strictly_pos=True)
        if not math.isclose(base_clean, FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_CLEAN, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Gate 6 Probe 6 baseline_mean_pehe_clean={base_clean} != frozen {FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_CLEAN}"
            )
        if not math.isclose(base_noisy, FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_NOISY, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Gate 6 Probe 6 baseline_mean_pehe_noisy={base_noisy} != frozen {FROZEN_R11_PROBE6_BASELINE_MEAN_PEHE_NOISY}"
            )
        if _g6_req_int(det.get("n_seeds"), ctx="Probe6.n_seeds") != 5:
            raise ValueError(f"Gate 6 Probe 6 n_seeds must be 5, got {det.get('n_seeds')!r}")
        if _g6_req_int(det.get("p_noise_added"), ctx="Probe6.p_noise_added") != 200:
            raise ValueError(f"Gate 6 Probe 6 p_noise_added must be 200, got {det.get('p_noise_added')!r}")
        if det.get("vary_study_seed") is not True:
            raise ValueError(f"Gate 6 Probe 6 vary_study_seed must be True, got {det.get('vary_study_seed')!r}")
        if "strict_probe_seed" in det and _g6_req_int(det.get("strict_probe_seed"), ctx="Probe6.strict_probe_seed") != 0:
            raise ValueError(f"Gate 6 Probe 6 strict_probe_seed must be 0, got {det.get('strict_probe_seed')!r}")
        if "seeds" in det:
            seeds_v = det.get("seeds")
            if not isinstance(seeds_v, list) or len(seeds_v) != 5 or any(
                isinstance(s, bool) or not isinstance(s, int) for s in seeds_v
            ) or seeds_v != [0, 1, 2, 3, 4]:
                raise ValueError(f"Gate 6 Probe 6 seeds must be [0, 1, 2, 3, 4], got {seeds_v!r}")
        per_seed = det.get("per_seed")
        if not isinstance(per_seed, list) or len(per_seed) != 5:
            raise ValueError(
                f"Gate 6 Probe 6 'per_seed' must be a 5-seed list, got {type(per_seed).__name__}"
            )
        pehe_c_list: list[float] = []
        pehe_n_list: list[float] = []
        flat_list: list[float] = []
        ate_c_list: list[float] = []
        ate_n_list: list[float] = []
        eif_list: list[float] = []
        for idx, ref_row in enumerate(FROZEN_R11_PROBE6_REFERENCE_PER_SEED):
            row = per_seed[idx]
            if not isinstance(row, Mapping):
                raise ValueError(f"Gate 6 Probe 6 per_seed[{idx}] must be a mapping, got {row!r}")
            if _g6_req_int(row.get("seed"), ctx=f"Probe6.per_seed[{idx}].seed") != ref_row["seed"]:
                raise ValueError(f"Gate 6 Probe 6 per_seed[{idx}].seed mismatch: {row.get('seed')!r}")
            if _g6_req_int(row.get("study_seed"), ctx=f"Probe6.per_seed[{idx}].study_seed") != ref_row["study_seed"]:
                raise ValueError(f"Gate 6 Probe 6 per_seed[{idx}].study_seed mismatch: {row.get('study_seed')!r}")
            pc = _g6_req_num(row.get("pehe_clean"), ctx=f"Probe6.per_seed[{idx}].pehe_clean", strictly_pos=False)
            pn = _g6_req_num(row.get("pehe_noisy"), ctx=f"Probe6.per_seed[{idx}].pehe_noisy", strictly_pos=False)
            fp = _g6_req_num(row.get("flat_pehe"), ctx=f"Probe6.per_seed[{idx}].flat_pehe", strictly_pos=True)
            es = _g6_req_num(row.get("eif_se_n"), ctx=f"Probe6.per_seed[{idx}].eif_se_n", strictly_pos=True)
            ac = _g6_req_num(row.get("ate_err_clean"), ctx=f"Probe6.per_seed[{idx}].ate_err_clean")
            an = _g6_req_num(row.get("ate_err_noisy"), ctx=f"Probe6.per_seed[{idx}].ate_err_noisy")
            if not math.isclose(fp, ref_row["flat_pehe"], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Gate 6 Probe 6 per_seed[{idx}].flat_pehe={fp} != frozen {ref_row['flat_pehe']}")
            if not math.isclose(es, ref_row["eif_se_n"], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Gate 6 Probe 6 per_seed[{idx}].eif_se_n={es} != frozen {ref_row['eif_se_n']}")
            pehe_c_list.append(pc)
            pehe_n_list.append(pn)
            flat_list.append(fp)
            ate_c_list.append(ac)
            ate_n_list.append(an)
            eif_list.append(es)

        mean_clean = float(np.mean(pehe_c_list))
        mean_noisy = float(np.mean(pehe_n_list))
        mean_flat = float(np.mean(flat_list))
        mean_ate_clean = float(np.mean(ate_c_list))
        mean_ate_noisy = float(np.mean(ate_n_list))
        mean_eif_se = float(np.mean(eif_list))
        for mk, mv in (
            ("mean_pehe_clean", mean_clean),
            ("mean_pehe_noisy", mean_noisy),
            ("mean_flat_pehe", mean_flat),
            ("mean_ate_err_clean", mean_ate_clean),
            ("mean_ate_err_noisy", mean_ate_noisy),
            ("mean_eif_se_n", mean_eif_se),
        ):
            got_m = _g6_req_num(det.get(mk), ctx=f"Probe6.{mk}")
            if not math.isclose(got_m, mv, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f"Gate 6 Probe 6 {mk}={got_m} inconsistent with per_seed mean={mv}")

        all_ate_clean_ok = all(ac <= 3.5 * es for ac, es in zip(ate_c_list, eif_list))
        all_ate_noisy_ok = all(an <= 3.5 * es for an, es in zip(ate_n_list, eif_list))
        mean_ate_clean_ok = mean_ate_clean <= 2.0 * mean_eif_se
        mean_ate_noisy_ok = mean_ate_noisy <= 2.0 * mean_eif_se
        all_ate_ok = bool(all_ate_clean_ok and all_ate_noisy_ok and mean_ate_clean_ok and mean_ate_noisy_ok)

        all_clean_080 = all(pc <= 0.80 * fp for pc, fp in zip(pehe_c_list, flat_list))
        mean_clean_054 = mean_clean <= 0.54 * mean_flat
        mean_clean_beats_base = mean_clean <= base_clean
        clean_ok = bool(all_clean_080 and mean_clean_054 and mean_clean_beats_base)

        all_noisy_078 = all(pn <= 0.78 * fp for pn, fp in zip(pehe_n_list, flat_list))
        mean_noisy_068 = mean_noisy <= 0.68 * mean_flat
        mean_noisy_beats_base = mean_noisy <= 0.78 * base_noisy
        n_noisy_le_068 = sum(1 for pn, fp in zip(pehe_n_list, flat_list) if pn <= 0.68 * fp)
        seeds_noisy_068_ok = n_noisy_le_068 >= 3
        noisy_ok = bool(all_noisy_078 and mean_noisy_068 and mean_noisy_beats_base and seeds_noisy_068_ok)

        for bk, bv in (
            ("all_ate_clean_ok", all_ate_clean_ok),
            ("all_ate_noisy_ok", all_ate_noisy_ok),
            ("mean_ate_clean_ok", mean_ate_clean_ok),
            ("mean_ate_noisy_ok", mean_ate_noisy_ok),
            ("all_ate_ok", all_ate_ok),
            ("all_clean_nonflat_080", all_clean_080),
            ("mean_clean_nonflat_054_passed", mean_clean_054),
            ("mean_clean_beats_base_passed", mean_clean_beats_base),
            ("all_noisy_nonflat_078", all_noisy_078),
            ("mean_noisy_nonflat_068_passed", mean_noisy_068),
            ("mean_noisy_beats_base_078_passed", mean_noisy_beats_base),
            ("seeds_noisy_068_ge3_passed", seeds_noisy_068_ok),
        ):
            got_b = _g6_req_bool(det.get(bk), ctx=f"Probe6.{bk}")
            if got_b is not bv:
                raise ValueError(
                    f"Gate 6 Probe 6 {bk}={got_b} contradicts recomputed evidence ({bv})"
                )
        got_n68 = _g6_req_int(det.get("n_seeds_noisy_le_068_flat"), ctx="Probe6.n_seeds_noisy_le_068_flat")
        if got_n68 != n_noisy_le_068:
            raise ValueError(
                f"Gate 6 Probe 6 n_seeds_noisy_le_068_flat={got_n68} != recomputed {n_noisy_le_068}"
            )
        return bool(all_ate_ok and clean_ok and noisy_ok)

    raise ValueError(f"Unknown frozen Gate 6 probe {pname!r}")


def _write_jobs_sha256_manifest(
    out_dir: Path,
    *,
    commit_sha: str | None = None,
    variant: str | None = None,
) -> dict[str, Any] | None:
    jobs_dir = out_dir / "jobs"
    if not jobs_dir.is_dir():
        return None
    job_files = sorted(
        p for p in jobs_dir.glob("*.json") if p.is_file() and not p.name.startswith(".")
    )
    if not job_files:
        return None
    file_hashes: dict[str, str] = {}
    job_entries: dict[str, dict[str, Any]] = {}
    agg = hashlib.sha256()
    for jp in job_files:
        raw_b = jp.read_bytes()
        h = hashlib.sha256(raw_b).hexdigest()
        file_hashes[jp.name] = h
        agg.update(f"{jp.name}:{h}\n".encode("utf-8"))
        try:
            rec = _strict_rfc8259_loads(raw_b.decode("utf-8"), label=f"job {jp}")
        except Exception:
            rec = None
        if isinstance(rec, Mapping):
            jk = str(rec.get("job_key") or jp.stem)
            cap_bi = rec.get("capture_shift_batch_indep")
            job_entries[jk] = {
                "file": jp.name,
                "sha256": h,
                "status": rec.get("status"),
                "variant": rec.get("variant"),
                "commit_sha": rec.get("commit_sha"),
                "oci_tree_sha1": rec.get("oci_tree_sha1"),
                "manifest_sha256": rec.get("manifest_sha256"),
                "estimator_config_sha256": rec.get("estimator_config_sha256"),
                "study_input_digest": rec.get("study_input_digest"),
                "checkpoint_config_sha256": rec.get("checkpoint_config_sha256"),
                "prefix_study_input_digest": (
                    cap_bi.get("prefix_study_input_digest")
                    if isinstance(cap_bi, Mapping)
                    else None
                ),
            }
    manifest = {
        "schema_version": "r11_dev_jobs_sha256_manifest_v1",
        "generated_utc": _utc_now_iso(),
        "variant": variant,
        "commit_sha": commit_sha,
        "n_jobs": len(file_hashes),
        "aggregate_sha256": agg.hexdigest(),
        "files": file_hashes,
        "jobs": job_entries,
    }
    _atomic_write_json(out_dir / "jobs_sha256_manifest.json", manifest)
    return manifest


def _write_scorecard_artifacts(out_dir: Path, sc: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cand = sc.get("candidate") if isinstance(sc.get("candidate"), Mapping) else {}
    jman = _write_jobs_sha256_manifest(
        out_dir,
        commit_sha=cand.get("commit_sha"),
        variant=cand.get("variant"),
    )
    if jman is not None:
        sc["jobs_manifest_sha256"] = jman["aggregate_sha256"]
        sc["jobs_manifest_n_files"] = int(jman["n_jobs"])
    _atomic_write_json(out_dir / "scorecard.json", sc)
    (out_dir / "scorecard.md").write_text(render_scorecard_markdown(sc), encoding="utf-8")
    csv_path = out_dir / "per_law.csv"
    rows = sc.get("per_law", [])
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)


def _strict_rfc8259_loads(raw_text: str, *, label: str = "JSON") -> Any:
    """Strict RFC-8259 JSON parser rejecting NaN/Infinity/-Infinity, float overflow (1e999), AND duplicate keys."""
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} rejected in {label}")

    def _reject_nonfinite_float(tok: str) -> float:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON float literal {tok!r} rejected in {label}")
        return val

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON object key {k!r} rejected in {label}")
            out[k] = v
        return out

    return json.loads(
        raw_text,
        parse_constant=_reject_const,
        parse_float=_reject_nonfinite_float,
        object_pairs_hook=_reject_dup_keys,
    )


def _validate_companion_attestations_bytes(
    raw_bytes: bytes,
    *,
    source_label: str,
    source_path: str | None = None,
    expected_commit_sha: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    expected_estimator_config_sha256: str | None = None,
    expected_variant: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        exp_s = str(expected_sha256).strip()
        if not _HEX64_STRICT_RE.match(exp_s) or file_sha256 != exp_s:
            raise ValueError(
                f"Companion attestations SHA-256 mismatch at {source_label}: "
                f"actual={file_sha256!r} != expected={exp_s!r}"
            )
    raw = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), label=f"companion attestations {source_label}")
    if not isinstance(raw, Mapping):
        raise ValueError(f"Companion attestations JSON at {source_label} must decode to a JSON object")

    sv = raw.get("schema_version")
    if sv != COMPANION_ATTESTATIONS_SCHEMA_VERSION:
        raise ValueError(
            f"Companion attestations schema_version={sv!r} != required {COMPANION_ATTESTATIONS_SCHEMA_VERSION!r}"
        )

    raw_gh = raw.get("git_head")
    raw_cs = raw.get("commit_sha")
    if not isinstance(raw_gh, str) or not _HEX40_STRICT_RE.match(raw_gh.strip()):
        raise ValueError(f"Companion attestations missing valid 40-hex 'git_head': {raw_gh!r}")
    git_head_clean = raw_gh.strip()
    if raw_cs is not None:
        if not isinstance(raw_cs, str) or not _HEX40_STRICT_RE.match(raw_cs.strip()):
            raise ValueError(f"Companion attestations invalid 'commit_sha': {raw_cs!r}")
        if raw_cs.strip() != git_head_clean:
            raise ValueError(
                f"Companion attestations git_head={git_head_clean!r} disagrees with commit_sha={raw_cs!r}"
            )
    if expected_commit_sha is not None and git_head_clean != expected_commit_sha.strip():
        raise ValueError(
            f"Companion attestations git_head={git_head_clean!r} != expected {expected_commit_sha.strip()!r}"
        )

    raw_oci = raw.get("oci_tree_sha1")
    if not isinstance(raw_oci, str) or not _HEX40_STRICT_RE.match(raw_oci.strip()):
        raise ValueError(f"Companion attestations missing valid 40-hex 'oci_tree_sha1': {raw_oci!r}")
    oci_clean = raw_oci.strip()
    if expected_oci_tree_sha1 is not None and oci_clean != expected_oci_tree_sha1.strip():
        raise ValueError(
            f"Companion attestations oci_tree_sha1={oci_clean!r} != expected {expected_oci_tree_sha1.strip()!r}"
        )

    raw_cfg = raw.get("estimator_config_sha256")
    if not isinstance(raw_cfg, str) or not _HEX64_STRICT_RE.match(raw_cfg.strip()):
        raise ValueError(
            f"Companion attestations missing valid 64-hex 'estimator_config_sha256': {raw_cfg!r}"
        )
    cfg_clean = raw_cfg.strip()
    if expected_estimator_config_sha256 is not None and cfg_clean != expected_estimator_config_sha256.strip():
        raise ValueError(
            f"Companion attestations estimator_config_sha256={cfg_clean!r} != "
            f"expected {expected_estimator_config_sha256.strip()!r}"
        )

    raw_var = raw.get("variant")
    if not isinstance(raw_var, str) or raw_var.strip() not in _GATE6_ALLOWED_VARIANTS:
        raise ValueError(
            f"Companion attestations missing valid 'variant' in {sorted(_GATE6_ALLOWED_VARIANTS)}: {raw_var!r}"
        )
    var_clean = raw_var.strip()
    if expected_variant is not None and var_clean != expected_variant.strip():
        raise ValueError(
            f"Companion attestations variant={var_clean!r} != expected {expected_variant.strip()!r}"
        )

    promo_ev_keys = (
        "static_source_audit_passed",
        "legacy_regression_passed",
        "golden_v2_digests_passed",
    )
    raw_nested = raw.get("promotion_evidence")
    if raw_nested is not None:
        if not isinstance(raw_nested, Mapping):
            raise ValueError("Companion attestations 'promotion_evidence' must be a mapping when present")
        extra_keys = sorted(set(raw_nested.keys()) - set(promo_ev_keys))
        if extra_keys:
            raise ValueError(f"Companion attestations 'promotion_evidence' has unexpected keys: {extra_keys}")

    promo_ev: dict[str, bool] = {}
    for pk in promo_ev_keys:
        top_has = pk in raw and raw[pk] is not None
        nested_has = isinstance(raw_nested, Mapping) and pk in raw_nested and raw_nested[pk] is not None
        if not top_has and not nested_has:
            raise ValueError(f"Companion attestations missing required strict boolean {pk!r}")
        top_v = _g6_req_bool(raw[pk], ctx=f"companion_attestations.{pk}") if top_has else None
        nested_v = (
            _g6_req_bool(raw_nested[pk], ctx=f"companion_attestations.promotion_evidence.{pk}")
            if nested_has
            else None
        )
        if top_v is not None and nested_v is not None and top_v is not nested_v:
            raise ValueError(
                f"Companion attestations contradictory {pk}: top-level={top_v} vs nested={nested_v}"
            )
        val_b = nested_v if nested_v is not None else top_v
        assert val_b is not None
        promo_ev[pk] = val_b

    return {
        "schema_version": COMPANION_ATTESTATIONS_SCHEMA_VERSION,
        "git_head": git_head_clean,
        "commit_sha": git_head_clean,
        "oci_tree_sha1": oci_clean,
        "estimator_config_sha256": cfg_clean,
        "variant": var_clean,
        "promotion_evidence": promo_ev,
        "static_source_audit_passed": promo_ev["static_source_audit_passed"],
        "legacy_regression_passed": promo_ev["legacy_regression_passed"],
        "golden_v2_digests_passed": promo_ev["golden_v2_digests_passed"],
        "all_passed": all(promo_ev.values()),
        "companion_attestations_sha256": file_sha256,
        "source_path": source_path or source_label,
        "raw_bytes": raw_bytes,
    }


def validate_and_load_companion_attestations(
    path: Path,
    *,
    expected_commit_sha: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    expected_estimator_config_sha256: str | None = None,
    expected_variant: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """R11-02: Strictly authenticate an external Gate-6 companion attestations JSON file.

    Verifies strict RFC-8259 JSON, schema_version (`r11_companion_attestations_v1`),
    exact cryptographic identity (`git_head`/`commit_sha`, `oci_tree_sha1`,
    `estimator_config_sha256`, `variant`), and strict Python booleans for all three
    promotion evidence checks (`static_source_audit_passed`, `legacy_regression_passed`,
    `golden_v2_digests_passed`). Returns a normalized authenticated payload including
    the raw file SHA-256 (`companion_attestations_sha256`).
    """
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Companion attestations JSON not found: {p}")
    raw_bytes = p.read_bytes()
    return _validate_companion_attestations_bytes(
        raw_bytes,
        source_label=str(p),
        source_path=str(p.resolve()),
        expected_commit_sha=expected_commit_sha,
        expected_oci_tree_sha1=expected_oci_tree_sha1,
        expected_estimator_config_sha256=expected_estimator_config_sha256,
        expected_variant=expected_variant,
        expected_sha256=expected_sha256,
    )


def _normalize_gate6_report(
    raw: Mapping[str, Any],
    *,
    source_path: str | None = None,
    source_sha256: str | None = None,
    expected_commit_sha: str | None = None,
    expected_variant: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    expected_estimator_config_sha256: str | None = None,
    expected_companion_attestations_sha256: str | None = None,
    verified_companion_attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Gate 6 report JSON must decode to a JSON object")
    raw_passed = raw.get("passed")
    if type(raw_passed) is not bool:
        raise ValueError("Gate 6 report JSON missing strict boolean 'passed'")
    raw_probes = raw.get("probes")
    probes_by_name: dict[str, dict[str, Any]] = {}
    if isinstance(raw_probes, list):
        for item in raw_probes:
            if not isinstance(item, Mapping):
                raise ValueError("Gate 6 probe entry must be a JSON object")
            name = item.get("name")
            passed = item.get("passed")
            mandatory = item.get("mandatory")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Gate 6 probe entry missing non-empty string 'name'")
            if name in probes_by_name:
                raise ValueError(f"Duplicate Gate 6 probe name: {name!r}")
            if type(passed) is not bool or type(mandatory) is not bool:
                raise ValueError(f"Gate 6 probe {name!r} has missing or non-boolean passed/mandatory")
            details = item.get("details")
            if not isinstance(details, Mapping) or not details:
                raise ValueError(f"Gate 6 probe {name!r} missing non-empty mapping 'details'")
            probes_by_name[name] = {
                "name": name,
                "passed": passed,
                "mandatory": mandatory,
                "details": _json_safe(dict(details)),
            }
    elif isinstance(raw_probes, Mapping):
        for name, item in raw_probes.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(item, Mapping):
                raise ValueError(f"Invalid Gate 6 probe map entry for {name!r}")
            if name in probes_by_name:
                raise ValueError(f"Duplicate Gate 6 probe name: {name!r}")
            passed = item.get("passed")
            mandatory = item.get("mandatory")
            if type(passed) is not bool or type(mandatory) is not bool:
                raise ValueError(f"Gate 6 probe {name!r} has missing or non-boolean passed/mandatory")
            details = item.get("details")
            if not isinstance(details, Mapping) or not details:
                raise ValueError(f"Gate 6 probe {name!r} missing non-empty mapping 'details'")
            probes_by_name[name] = {
                "name": name,
                "passed": passed,
                "mandatory": mandatory,
                "details": _json_safe(dict(details)),
            }
    else:
        raise ValueError("Gate 6 report JSON 'probes' must be a list or mapping")

    expected_set = set(FROZEN_R11_GATE6_MANDATORY_PROBES)
    got_set = set(probes_by_name.keys())
    if got_set != expected_set:
        missing = sorted(expected_set - got_set)
        extra = sorted(got_set - expected_set)
        raise ValueError(
            f"Gate 6 probe roster mismatch: missing={missing}, unexpected={extra} "
            f"(must match exact {len(FROZEN_R11_GATE6_MANDATORY_PROBES)} frozen mandatory probes)"
        )

    probes_out: list[dict[str, Any]] = []
    for pname in FROZEN_R11_GATE6_MANDATORY_PROBES:
        pr = probes_by_name[pname]
        if pr["mandatory"] is not True:
            raise ValueError(
                f"Gate 6 frozen probe {pname!r} must have mandatory=True, got {pr['mandatory']!r}"
            )
        req_keys = FROZEN_R11_GATE6_REQUIRED_DETAIL_KEYS[pname]
        det = pr["details"]
        miss_dk = [k for k in req_keys if k not in det]
        if miss_dk:
            raise ValueError(
                f"Gate 6 probe {pname!r} details missing required evidence keys: {miss_dk}"
            )
        recomputed_probe_passed = _authenticate_gate6_probe_evidence(pname, det)
        if pr["passed"] is not recomputed_probe_passed:
            raise ValueError(
                f"Gate 6 probe {pname!r} reported passed={pr['passed']} contradicts "
                f"recomputed numerical evidence ({recomputed_probe_passed})"
            )
        probes_out.append(pr)

    raw_commit = raw.get("commit_sha")
    if not isinstance(raw_commit, str) or not _GATE6_HEX40_RE.match(raw_commit.strip()):
        raise ValueError(
            f"Gate 6 report missing valid raw 40-hex 'commit_sha', got {raw_commit!r}"
        )
    commit_sha_clean = raw_commit.strip()
    if expected_commit_sha and commit_sha_clean != expected_commit_sha.strip():
        raise ValueError(
            f"Gate 6 report commit_sha mismatch: got {commit_sha_clean!r}, expected {expected_commit_sha!r}"
        )
    raw_var = raw.get("variant")
    if not isinstance(raw_var, str) or raw_var.strip() not in _GATE6_ALLOWED_VARIANTS:
        raise ValueError(
            f"Gate 6 report missing valid raw 'variant' in {sorted(_GATE6_ALLOWED_VARIANTS)}, got {raw_var!r}"
        )
    variant_clean = raw_var.strip()
    if expected_variant and variant_clean != expected_variant.strip():
        raise ValueError(
            f"Gate 6 report variant mismatch: got {variant_clean!r}, expected {expected_variant!r}"
        )
    raw_oci_tree = raw.get("oci_tree_sha1")
    oci_tree_clean: str | None = None
    if raw_oci_tree is not None:
        if not isinstance(raw_oci_tree, str) or not _HEX40_STRICT_RE.match(raw_oci_tree.strip()):
            raise ValueError(f"Gate 6 report invalid 'oci_tree_sha1': {raw_oci_tree!r}")
        oci_tree_clean = raw_oci_tree.strip()
        if expected_oci_tree_sha1 and oci_tree_clean != expected_oci_tree_sha1.strip():
            raise ValueError(
                f"Gate 6 report oci_tree_sha1 mismatch: got {oci_tree_clean!r}, expected {expected_oci_tree_sha1!r}"
            )
    elif expected_oci_tree_sha1:
        raise ValueError(
            "Gate 6 report missing required 'oci_tree_sha1' to bind candidate estimator tree"
        )
    raw_est_cfg = raw.get("estimator_config_sha256")
    est_cfg_clean: str | None = None
    if raw_est_cfg is not None:
        if not isinstance(raw_est_cfg, str) or not _HEX64_STRICT_RE.match(raw_est_cfg.strip()):
            raise ValueError(f"Gate 6 report invalid 'estimator_config_sha256': {raw_est_cfg!r}")
        est_cfg_clean = raw_est_cfg.strip()
        if expected_estimator_config_sha256 and est_cfg_clean != expected_estimator_config_sha256.strip():
            raise ValueError(
                f"Gate 6 report estimator_config_sha256 mismatch: got {est_cfg_clean!r}, "
                f"expected {expected_estimator_config_sha256!r}"
            )
    elif expected_estimator_config_sha256:
        raise ValueError(
            "Gate 6 report missing required 'estimator_config_sha256' to bind candidate configuration"
        )

    n_total = len(probes_out)
    n_passed = sum(1 for p in probes_out if p["passed"])
    expected_passed = all(p["passed"] for p in probes_out)
    if raw_passed is not expected_passed:
        raise ValueError(
            f"Gate 6 report 'passed'={raw_passed} disagrees with mandatory probes ({expected_passed})"
        )
    if "n_total" in raw and _g6_req_int(raw["n_total"], ctx="n_total") != n_total:
        raise ValueError(f"Gate 6 report 'n_total'={raw['n_total']!r} != {n_total}")
    if "n_passed" in raw and _g6_req_int(raw["n_passed"], ctx="n_passed") != n_passed:
        raise ValueError(f"Gate 6 report 'n_passed'={raw['n_passed']!r} != {n_passed}")

    summary_probes_out = {
        p["name"]: {
            "passed": p["passed"],
            "mandatory": p["mandatory"],
            "details": p["details"],
        }
        for p in probes_out
    }
    raw_summary = raw.get("summary")
    if raw_summary is not None:
        if not isinstance(raw_summary, Mapping):
            raise ValueError("Gate 6 report 'summary' must be a mapping when present")
        if raw_summary.get("passed") is not expected_passed:
            raise ValueError(
                f"Gate 6 report summary.passed={raw_summary.get('passed')!r} disagrees with {expected_passed}"
            )
        if "probes" in raw_summary and _json_safe(raw_summary["probes"]) != summary_probes_out:
            raise ValueError("Gate 6 report summary.probes disagrees with top-level probes")

    # P2-05 + M1b-02: Validate companion promotion-evidence attestations idempotently across
    # BOTH flat top-level fields and the canonical nested `promotion_evidence` mapping!
    promo_ev_keys = (
        "static_source_audit_passed",
        "legacy_regression_passed",
        "golden_v2_digests_passed",
    )
    raw_nested_promo = raw.get("promotion_evidence")
    if raw_nested_promo is not None:
        if not isinstance(raw_nested_promo, Mapping):
            raise ValueError("Gate 6 report 'promotion_evidence' must be a mapping when present")
        extra_pe_keys = sorted(set(raw_nested_promo.keys()) - set(promo_ev_keys))
        if extra_pe_keys:
            raise ValueError(f"Gate 6 report 'promotion_evidence' has unexpected keys: {extra_pe_keys}")
    promo_ev_out: dict[str, bool | None] = {}
    for pk in promo_ev_keys:
        top_present = pk in raw and raw[pk] is not None
        nested_present = (
            isinstance(raw_nested_promo, Mapping)
            and pk in raw_nested_promo
            and raw_nested_promo[pk] is not None
        )
        top_val = _g6_req_bool(raw[pk], ctx=pk) if top_present else None
        nested_val = _g6_req_bool(raw_nested_promo[pk], ctx=f"promotion_evidence.{pk}") if nested_present else None
        if top_val is not None and nested_val is not None and top_val is not nested_val:
            raise ValueError(
                f"Gate 6 report contradictory {pk}: top-level={top_val} vs promotion_evidence={nested_val}"
            )
        promo_ev_out[pk] = nested_val if nested_val is not None else top_val

    # ASTRA11-M1-P0-05: Require cryptographically authenticated companion_attestations file on
    # EVERY Gate 6 ingestion path whenever ANY promotion_evidence boolean or completion claim is present!
    raw_ca_sha = raw.get("companion_attestations_sha256")
    ca_sha_clean: str | None = None
    if raw_ca_sha is not None:
        if not isinstance(raw_ca_sha, str) or not _HEX64_STRICT_RE.match(raw_ca_sha.strip()):
            raise ValueError(
                f"Gate 6 report invalid 'companion_attestations_sha256': {raw_ca_sha!r}"
            )
        ca_sha_clean = raw_ca_sha.strip()
        if (
            expected_companion_attestations_sha256 is not None
            and ca_sha_clean != expected_companion_attestations_sha256.strip()
        ):
            raise ValueError(
                f"Gate 6 report companion_attestations_sha256={ca_sha_clean!r} != "
                f"expected {expected_companion_attestations_sha256.strip()!r}"
            )
    elif expected_companion_attestations_sha256 is not None:
        raise ValueError(
            "Gate 6 report missing required 'companion_attestations_sha256'"
        )

    has_any_promo_ev = any(promo_ev_out[pk] is not None for pk in promo_ev_keys)
    companion_attestations_authenticated = False
    if verified_companion_attestations is not None:
        ca_raw_bytes = verified_companion_attestations.get("raw_bytes")
        if not isinstance(ca_raw_bytes, (bytes, bytearray)):
            raise ValueError(
                "verified_companion_attestations must include exact 'raw_bytes' from an authenticated companion file"
            )
        reauth_ca = _validate_companion_attestations_bytes(
            bytes(ca_raw_bytes),
            source_label=str(verified_companion_attestations.get("source_path") or "verified_companion_attestations"),
            source_path=(
                str(verified_companion_attestations["source_path"])
                if isinstance(verified_companion_attestations.get("source_path"), str)
                else None
            ),
            expected_commit_sha=commit_sha_clean,
            expected_oci_tree_sha1=oci_tree_clean,
            expected_estimator_config_sha256=est_cfg_clean,
            expected_variant=variant_clean,
            expected_sha256=expected_companion_attestations_sha256 or ca_sha_clean,
        )
        if ca_sha_clean is None or ca_sha_clean != reauth_ca["companion_attestations_sha256"]:
            raise ValueError(
                f"Gate 6 report companion_attestations_sha256={ca_sha_clean!r} does not match "
                f"authenticated companion file {reauth_ca['companion_attestations_sha256']!r}"
            )
        for pk in promo_ev_keys:
            if promo_ev_out[pk] is not reauth_ca["promotion_evidence"][pk]:
                raise ValueError(
                    f"Gate 6 report promotion_evidence.{pk}={promo_ev_out[pk]!r} disagrees with "
                    f"authenticated companion file ({reauth_ca['promotion_evidence'][pk]!r})"
                )
        companion_attestations_authenticated = True
    elif has_any_promo_ev or raw.get("promotion_evidence_complete") is True or ca_sha_clean is not None:
        raise ValueError(
            "Gate 6 report carries promotion_evidence or companion_attestations_sha256 without an "
            "authenticated companion attestations file (pass --companion-attestations-json or place "
            "matching companion_attestations.json alongside gate6_probes.json)"
        )

    promotion_evidence_complete = bool(
        expected_passed
        and companion_attestations_authenticated
        and ca_sha_clean is not None
        and all(promo_ev_out[pk] is True for pk in promo_ev_keys)
    )
    if "promotion_evidence_complete" in raw and raw["promotion_evidence_complete"] is not None:
        got_pec = _g6_req_bool(raw["promotion_evidence_complete"], ctx="promotion_evidence_complete")
        if got_pec is not promotion_evidence_complete:
            raise ValueError(
                f"Gate 6 report promotion_evidence_complete={got_pec} contradicts recomputed {promotion_evidence_complete}"
            )

    out: dict[str, Any] = {
        "passed": bool(expected_passed),
        "n_passed": int(n_passed),
        "n_total": int(n_total),
        "roster_verified": True,
        "evidence_verified": True,
        "companion_attestations_authenticated": bool(companion_attestations_authenticated),
        "promotion_evidence": promo_ev_out,
        "promotion_evidence_complete": promotion_evidence_complete,
        "commit_sha": commit_sha_clean,
        "variant": variant_clean,
        "probes": probes_out,
        "summary": {
            "passed": bool(expected_passed),
            "probes": summary_probes_out,
        },
    }
    if oci_tree_clean is not None:
        out["oci_tree_sha1"] = oci_tree_clean
    if est_cfg_clean is not None:
        out["estimator_config_sha256"] = est_cfg_clean
    if source_path is not None:
        out["source_path"] = source_path
    elif isinstance(raw.get("source_path"), str):
        out["source_path"] = str(raw["source_path"])
    if source_sha256 is not None:
        out["source_sha256"] = source_sha256
    elif isinstance(raw.get("source_sha256"), str):
        out["source_sha256"] = str(raw["source_sha256"])
    if ca_sha_clean is not None:
        out["companion_attestations_sha256"] = ca_sha_clean
    if isinstance(raw.get("companion_attestations_source_path"), str):
        out["companion_attestations_source_path"] = str(raw["companion_attestations_source_path"])
    return out


def _load_gate6_json(
    path: Path,
    *,
    expected_commit_sha: str | None = None,
    expected_variant: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    expected_estimator_config_sha256: str | None = None,
    expected_companion_attestations_sha256: str | None = None,
    verified_companion_attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), label=f"gate6 {path}")
    return _normalize_gate6_report(
        raw,
        source_path=str(path),
        source_sha256=sha,
        expected_commit_sha=expected_commit_sha,
        expected_variant=expected_variant,
        expected_oci_tree_sha1=expected_oci_tree_sha1,
        expected_estimator_config_sha256=expected_estimator_config_sha256,
        expected_companion_attestations_sha256=expected_companion_attestations_sha256,
        verified_companion_attestations=verified_companion_attestations,
    )


def _run_gate6_probes(
    variant: str,
    overrides: Mapping[str, Any],
    *,
    commit_sha: str | None = None,
    companion_attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from benchmarks.swarm_bench_v1 import anti_cheating as ac

    probe_fn = getattr(
        ac,
        "run_r11_strict_invariance_probes",
        getattr(ac, "run_r10_strict_invariance_probes", ac.run_r9_strict_invariance_probes),
    )
    eff_commit = (
        commit_sha.strip()
        if isinstance(commit_sha, str) and commit_sha.strip()
        else _git_head_sha()
    )
    est = _build_estimator(variant, overrides)
    est_cfg_sha_g6 = _compute_estimator_config_sha256(est, variant)
    oci_tree_g6 = _git_oci_tree_sha1(eff_commit)
    rep = probe_fn(est, baseline_probe6=ac.get_frozen_v35_base_probe6_baseline())
    probes_out = [
        {
            "name": p.name,
            "passed": bool(p.passed),
            "mandatory": bool(p.mandatory),
            "details": _json_safe(p.details),
        }
        for p in rep.probes
    ]
    g6_payload: dict[str, Any] = {
        "passed": bool(rep.passed),
        "n_passed": sum(1 for p in rep.probes if p.passed),
        "n_total": len(rep.probes),
        "probes": probes_out,
        "commit_sha": eff_commit,
        "variant": variant,
        "estimator_config_sha256": est_cfg_sha_g6,
    }
    if _HEX40_STRICT_RE.match(oci_tree_g6):
        g6_payload["oci_tree_sha1"] = oci_tree_g6
    exp_ca_sha: str | None = None
    if companion_attestations is not None:
        pe_map = companion_attestations.get("promotion_evidence")
        if not isinstance(pe_map, Mapping):
            raise ValueError("companion_attestations missing 'promotion_evidence' mapping")
        g6_payload["promotion_evidence"] = {
            "static_source_audit_passed": _g6_req_bool(
                pe_map.get("static_source_audit_passed"), ctx="companion_attestations.static_source_audit_passed"
            ),
            "legacy_regression_passed": _g6_req_bool(
                pe_map.get("legacy_regression_passed"), ctx="companion_attestations.legacy_regression_passed"
            ),
            "golden_v2_digests_passed": _g6_req_bool(
                pe_map.get("golden_v2_digests_passed"), ctx="companion_attestations.golden_v2_digests_passed"
            ),
        }
        ca_sha = companion_attestations.get("companion_attestations_sha256")
        if isinstance(ca_sha, str) and _HEX64_STRICT_RE.match(ca_sha.strip()):
            exp_ca_sha = ca_sha.strip()
            g6_payload["companion_attestations_sha256"] = exp_ca_sha
        if isinstance(companion_attestations.get("source_path"), str):
            g6_payload["companion_attestations_source_path"] = str(companion_attestations["source_path"])
    return _normalize_gate6_report(
        g6_payload,
        expected_commit_sha=eff_commit,
        expected_variant=variant,
        expected_oci_tree_sha1=oci_tree_g6 if _HEX40_STRICT_RE.match(oci_tree_g6) else None,
        expected_estimator_config_sha256=est_cfg_sha_g6,
        expected_companion_attestations_sha256=exp_ca_sha,
        verified_companion_attestations=companion_attestations,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run adv_r11_dev parallel sweep and compute protocol_r11.md Gates 1-6 dual-baseline scorecard."
    )
    parser.add_argument(
        "--variant",
        choices=SUPPORTED_VARIANTS,
        default="v35_base",
        help="Pipeline variant to run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for per-study checkpoints and scorecard artifacts.",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional primary baseline sweep directory (v35_base) for paired deltas.",
    )
    parser.add_argument(
        "--r10-baseline-dir",
        type=Path,
        default=None,
        help="Optional promoted default baseline sweep directory (round10_unified @ f8da70f6) for dual-baseline gates.",
    )
    parser.add_argument(
        "--r9-baseline-dir",
        type=Path,
        default=None,
        help="Optional archival baseline sweep directory (round9_unified) for descriptive comparison.",
    )
    parser.add_argument(
        "--threshold-profile",
        choices=tuple(sorted(THRESHOLD_PROFILES)),
        default="dev",
        help="Pre-registered protocol_r11.md threshold profile (dev D=4 or r11_strict D=8).",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip fitting and only compute scorecard from existing checkpoints in --output-dir.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(160, os.cpu_count() or 1),
        help="Number of single-threaded parallel worker processes.",
    )
    parser.add_argument(
        "--overrides-json",
        type=str,
        default="{}",
        help="Optional JSON dict of keyword overrides passed to estimator constructor.",
    )
    parser.add_argument(
        "--laws",
        type=str,
        default="",
        help="Optional comma-separated law_id filter (empty = all 34 adv_r11_dev laws).",
    )
    parser.add_argument(
        "--draws",
        type=str,
        default="",
        help="Optional comma-separated draw indices (empty = all 4 dev draws 0,1,2,3).",
    )
    parser.add_argument(
        "--no-numeric-ablations",
        action="store_true",
        help="Skip the 32 Gate-5 paired numeric-note ablation controls on the 4 numeric-note laws.",
    )
    parser.add_argument(
        "--run-gate6-probes",
        action="store_true",
        help="Also run frozen Gate-6 strict invariance probes + Probe 6.",
    )
    parser.add_argument(
        "--gate6-json",
        type=Path,
        default=None,
        help=(
            "Optional path to a pre-computed Gate-6 strict invariance probe JSON "
            "to populate Gate 6 inside scorecard.json and scorecard.md."
        ),
    )
    parser.add_argument(
        "--companion-attestations-json",
        type=Path,
        default=None,
        help=(
            "R11-02: Optional path to authenticated companion attestations JSON "
            "(schema r11_companion_attestations_v1) bound into Gate 6 promotion_evidence."
        ),
    )
    parser.add_argument(
        "--commit-sha",
        type=str,
        default="",
        help="Optional explicit commit SHA recorded in checkpoints (defaults to git rev-parse HEAD).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run jobs even if matching checkpoints already exist.",
    )
    args = parser.parse_args(argv)

    overrides = _strict_rfc8259_loads(args.overrides_json, label="--overrides-json")
    if not isinstance(overrides, dict):
        raise ValueError("--overrides-json must decode to a JSON object")

    if args.gate6_json is not None and args.run_gate6_probes and not args.score_only:
        raise ValueError("Pass at most one of --run-gate6-probes or --gate6-json")

    out_dir: Path = args.output_dir.resolve()
    base_dir: Path | None = args.baseline_dir.resolve() if args.baseline_dir is not None else None
    r10_base_dir: Path | None = (
        args.r10_baseline_dir.resolve() if args.r10_baseline_dir is not None else None
    )
    r9_base_dir: Path | None = (
        args.r9_baseline_dir.resolve() if args.r9_baseline_dir is not None else None
    )

    if not args.score_only:
        started_utc = _utc_now_iso()
        wt_start = _git_worktree_state(REPO_ROOT)
        commit_sha = args.commit_sha.strip() or _git_head_sha()
        oci_tree_sha = _git_oci_tree_sha1(commit_sha)
        dev_laws = _get_r11_dev_laws()
        dev_manifest_sha = str(_get_r11_dev_manifest()["manifest_sha256"])
        law_filter = {x.strip() for x in args.laws.split(",") if x.strip()}
        draw_filter = {int(x.strip()) for x in args.draws.split(",") if x.strip()}

        tasks: list[dict[str, Any]] = []
        jobs_dir = out_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        for lw in dev_laws:
            if law_filter and lw.law_id not in law_filter:
                continue
            for d in lw.draws:
                if draw_filter and int(d) not in draw_filter:
                    continue
                controls = ["factual"]
                if (not args.no_numeric_ablations) and _law_has_numeric_ablations(lw):
                    controls.extend(NUMERIC_CONTROL_KINDS)
                for ck in controls:
                    job_key = f"{lw.law_id}__d{d}__{ck}"
                    tasks.append(
                        {
                            "suite": "adv_r11_dev",
                            "seed": _EXPECTED_DEFAULT_SEED,
                            "manifest_sha256": dev_manifest_sha,
                            "law_id": lw.law_id,
                            "draw_idx": int(d),
                            "control_kind": ck,
                            "variant": args.variant,
                            "overrides": overrides,
                            "commit_sha": commit_sha,
                            "oci_tree_sha1": oci_tree_sha,
                            "ckpt_path": str(jobs_dir / f"{job_key}.json"),
                            "force": bool(args.force),
                        }
                    )

        prio = {"rmst": 0, "continuous": 1, "binary": 2}
        law_out = {lw.law_id: lw.outcome_type for lw in dev_laws}
        tasks.sort(key=lambda t: (prio.get(law_out[t["law_id"]], 9), t["law_id"], t["draw_idx"], t["control_kind"]))

        n_workers = max(1, min(int(args.workers), len(tasks)))
        print(
            f"[r11-dev-sweep] Starting variant={args.variant} commit={commit_sha[:8]} "
            f"git_dirty={wt_start['git_dirty']} jobs={len(tasks)} workers={n_workers} out={out_dir}",
            flush=True,
        )
        t_start = time.perf_counter()
        done_n = 0
        resumed_n = 0
        err_n = 0
        if n_workers == 1:
            for t in tasks:
                res = _worker_run_job(t)
                done_n += 1
                if res.get("resumed"):
                    resumed_n += 1
                if res.get("status") != "ok":
                    err_n += 1
                rt_str = "RESUMED" if res.get("resumed") else f"{float(res['runtime_sec']):.1f}s"
                print(
                    f"  [{done_n:3d}/{len(tasks)}] {res['job_key']} "
                    f"status={res['status']} state={res.get('state')} {rt_str}",
                    flush=True,
                )
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [ex.submit(_worker_run_job, t) for t in tasks]
                for fut in as_completed(futs):
                    res = fut.result()
                    done_n += 1
                    if res.get("resumed"):
                        resumed_n += 1
                    if res.get("status") != "ok":
                        err_n += 1
                    rt_str = "RESUMED" if res.get("resumed") else f"{float(res['runtime_sec']):.1f}s"
                    print(
                        f"  [{done_n:3d}/{len(tasks)}] {res['job_key']} "
                        f"status={res['status']} state={res.get('state')} {rt_str} "
                        f"(elapsed {time.perf_counter() - t_start:.1f}s)",
                        flush=True,
                    )

        total_wall = time.perf_counter() - t_start
        print(
            f"[r11-dev-sweep] Finished {done_n}/{len(tasks)} jobs "
            f"(resumed={resumed_n}, errors={err_n}) in {total_wall:.1f}s",
            flush=True,
        )
        jman_out = _write_jobs_sha256_manifest(
            out_dir, commit_sha=commit_sha, variant=args.variant
        )
        jobs_manifest_sha = jman_out["aggregate_sha256"] if jman_out is not None else None
        est_cfg_meta: str | None = None
        try:
            est_cfg_meta = _compute_estimator_config_sha256(
                _build_estimator(args.variant, overrides), args.variant
            )
        except Exception:
            est_cfg_meta = None
        expected_job_fnames = frozenset(Path(t["ckpt_path"]).name for t in tasks)
        wt_end = _git_worktree_state(
            REPO_ROOT,
            ignore_untracked_output_dir=out_dir,
            allowed_job_filenames=expected_job_fnames,
            allowed_root_filenames=frozenset({"jobs_sha256_manifest.json"}),
        )
        head_changed = bool(wt_start["git_head"] != wt_end["git_head"])
        git_dirty_run = bool(wt_start["git_dirty"] or wt_end["git_dirty"] or head_changed)
        git_head_matches_commit = bool(
            _HEX40_STRICT_RE.match(str(wt_start["git_head"]))
            and wt_start["git_head"] == commit_sha
            and wt_end["git_head"] == commit_sha
        )
        _atomic_write_json(
            out_dir / "run_meta.json",
            {
                "variant": args.variant,
                "commit_sha": commit_sha,
                "oci_tree_sha1": oci_tree_sha,
                "estimator_config_sha256": est_cfg_meta,
                "overrides": overrides,
                "jobs_manifest_sha256": jobs_manifest_sha,
                "git_dirty": git_dirty_run,
                "git_dirty_start": bool(wt_start["git_dirty"]),
                "git_dirty_end": bool(wt_end["git_dirty"]),
                "git_head_start": wt_start["git_head"],
                "git_head_end": wt_end["git_head"],
                "git_head_matches_commit_sha": git_head_matches_commit,
                "git_modified_count": int(
                    max(wt_start["git_modified_count"], wt_end["git_modified_count"])
                ),
                "git_diff_sha256_start": wt_start["git_diff_sha256"],
                "git_diff_sha256_end": wt_end["git_diff_sha256"],
                "untracked_files_count_start": int(wt_start["untracked_files_count"]),
                "untracked_files_sha256_start": wt_start["untracked_files_sha256"],
                "n_jobs": len(tasks),
                "n_resumed": resumed_n,
                "n_errors": err_n,
                "wall_sec": total_wall,
                "workers": n_workers,
                "started_utc": started_utc,
                "finished_utc": _utc_now_iso(),
            },
        )

    exp_commit_g6: str | None = args.commit_sha.strip() or None
    exp_variant_g6: str | None = args.variant if not args.score_only else None
    rm_commit: str | None = None
    rm_variant: str | None = None
    rm_oci_tree: str | None = None
    rm_est_cfg: str | None = None
    if (out_dir / "run_meta.json").is_file():
        rm_g6 = _strict_rfc8259_loads(
            (out_dir / "run_meta.json").read_text(encoding="utf-8"),
            label=f"run_meta {out_dir / 'run_meta.json'}",
        )
        if not isinstance(rm_g6, Mapping):
            raise ValueError(f"Malformed run_meta.json at {out_dir / 'run_meta.json'}")
        if isinstance(rm_g6.get("commit_sha"), str) and rm_g6["commit_sha"].strip():
            rm_commit = rm_g6["commit_sha"].strip()
        if isinstance(rm_g6.get("variant"), str) and rm_g6["variant"].strip():
            rm_variant = rm_g6["variant"].strip()
        if isinstance(rm_g6.get("oci_tree_sha1"), str) and _HEX40_STRICT_RE.match(rm_g6["oci_tree_sha1"].strip()):
            rm_oci_tree = rm_g6["oci_tree_sha1"].strip()
        if isinstance(rm_g6.get("estimator_config_sha256"), str) and _HEX64_STRICT_RE.match(rm_g6["estimator_config_sha256"].strip()):
            rm_est_cfg = rm_g6["estimator_config_sha256"].strip()
        if exp_commit_g6 is None:
            exp_commit_g6 = rm_commit
        elif rm_commit is not None and exp_commit_g6 != rm_commit:
            raise ValueError(
                f"CLI commit_sha {exp_commit_g6!r} disagrees with run_meta.json {rm_commit!r}"
            )
        if exp_variant_g6 is None:
            exp_variant_g6 = rm_variant
        elif rm_variant is not None and exp_variant_g6 != rm_variant:
            raise ValueError(
                f"CLI variant {exp_variant_g6!r} disagrees with run_meta.json {rm_variant!r}"
            )
    companion_att: dict[str, Any] | None = None
    if args.companion_attestations_json is not None:
        companion_att = validate_and_load_companion_attestations(
            args.companion_attestations_json.resolve(),
            expected_commit_sha=exp_commit_g6,
            expected_oci_tree_sha1=rm_oci_tree,
            expected_estimator_config_sha256=rm_est_cfg,
            expected_variant=exp_variant_g6,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        ca_dest = out_dir / "companion_attestations.json"
        if not ca_dest.exists() or ca_dest.read_bytes() != bytes(companion_att["raw_bytes"]):
            tmp_ca = ca_dest.with_suffix(".json.tmp")
            tmp_ca.write_bytes(bytes(companion_att["raw_bytes"]))
            tmp_ca.replace(ca_dest)

    def _auto_load_adjacent_companion(g6_path: Path) -> dict[str, Any] | None:
        for cand_ca_p in (out_dir / "companion_attestations.json", g6_path.parent / "companion_attestations.json"):
            if cand_ca_p.is_file():
                return validate_and_load_companion_attestations(
                    cand_ca_p.resolve(),
                    expected_commit_sha=exp_commit_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    expected_variant=exp_variant_g6,
                )
        return None

    gate6_rep: dict[str, Any] | None = None
    if args.gate6_json is not None:
        g6_src = args.gate6_json.resolve()
        if companion_att is None:
            companion_att = _auto_load_adjacent_companion(g6_src)
        if companion_att is not None:
            raw_g6_disk = _strict_rfc8259_loads(g6_src.read_text(encoding="utf-8"), label=f"gate6 {g6_src}")
            if not isinstance(raw_g6_disk, Mapping):
                raise ValueError(f"Gate 6 JSON at {g6_src} must decode to an object")
            g6_mut = dict(raw_g6_disk)
            g6_has_ca = g6_mut.get("companion_attestations_sha256") is not None
            if g6_has_ca:
                gate6_rep = _load_gate6_json(
                    g6_src,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    expected_companion_attestations_sha256=companion_att["companion_attestations_sha256"],
                    verified_companion_attestations=companion_att,
                )
            else:
                # Attach authenticated companion attestations ONLY to a raw Gate 6 report that
                # carries zero unauthenticated promotion_evidence booleans!
                gate6_rep = _load_gate6_json(
                    g6_src,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    verified_companion_attestations=None,
                )
                for _stale_k in (
                    "promotion_evidence_complete",
                    "static_source_audit_passed",
                    "legacy_regression_passed",
                    "golden_v2_digests_passed",
                    "source_sha256",
                    "companion_attestations_authenticated",
                ):
                    gate6_rep.pop(_stale_k, None)
                gate6_rep["promotion_evidence"] = dict(companion_att["promotion_evidence"])
                gate6_rep["companion_attestations_sha256"] = companion_att["companion_attestations_sha256"]
                gate6_rep["companion_attestations_source_path"] = companion_att["source_path"]
                gate6_rep = _normalize_gate6_report(
                    gate6_rep,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    expected_companion_attestations_sha256=companion_att["companion_attestations_sha256"],
                    verified_companion_attestations=companion_att,
                )
        else:
            gate6_rep = _load_gate6_json(
                g6_src,
                expected_commit_sha=exp_commit_g6,
                expected_variant=exp_variant_g6,
                expected_oci_tree_sha1=rm_oci_tree,
                expected_estimator_config_sha256=rm_est_cfg,
                verified_companion_attestations=None,
            )
        dest_g6 = (out_dir / "gate6_probes.json").resolve()
        if g6_src != dest_g6 or companion_att is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(out_dir / "gate6_probes.json", gate6_rep)
    elif args.run_gate6_probes and not args.score_only:
        print("[r11-dev-sweep] Running Gate-6 strict invariance probes + Probe 6...", flush=True)
        gate6_rep = _run_gate6_probes(
            args.variant,
            overrides,
            commit_sha=exp_commit_g6,
            companion_attestations=companion_att,
        )
        _atomic_write_json(out_dir / "gate6_probes.json", gate6_rep)
    elif (out_dir / "gate6_probes.json").exists():
        g6_local = (out_dir / "gate6_probes.json").resolve()
        if companion_att is None:
            companion_att = _auto_load_adjacent_companion(g6_local)
        if companion_att is not None:
            raw_g6_local = _strict_rfc8259_loads(g6_local.read_text(encoding="utf-8"), label=f"gate6 {g6_local}")
            if not isinstance(raw_g6_local, Mapping):
                raise ValueError(f"Gate 6 JSON at {g6_local} must decode to an object")
            if raw_g6_local.get("companion_attestations_sha256") is not None:
                gate6_rep = _load_gate6_json(
                    g6_local,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    expected_companion_attestations_sha256=companion_att["companion_attestations_sha256"],
                    verified_companion_attestations=companion_att,
                )
            else:
                gate6_rep = _load_gate6_json(
                    g6_local,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    verified_companion_attestations=None,
                )
                for _stale_k in (
                    "promotion_evidence_complete",
                    "static_source_audit_passed",
                    "legacy_regression_passed",
                    "golden_v2_digests_passed",
                    "source_sha256",
                    "companion_attestations_authenticated",
                ):
                    gate6_rep.pop(_stale_k, None)
                gate6_rep["promotion_evidence"] = dict(companion_att["promotion_evidence"])
                gate6_rep["companion_attestations_sha256"] = companion_att["companion_attestations_sha256"]
                gate6_rep["companion_attestations_source_path"] = companion_att["source_path"]
                gate6_rep = _normalize_gate6_report(
                    gate6_rep,
                    expected_commit_sha=exp_commit_g6,
                    expected_variant=exp_variant_g6,
                    expected_oci_tree_sha1=rm_oci_tree,
                    expected_estimator_config_sha256=rm_est_cfg,
                    expected_companion_attestations_sha256=companion_att["companion_attestations_sha256"],
                    verified_companion_attestations=companion_att,
                )
                _atomic_write_json(out_dir / "gate6_probes.json", gate6_rep)
        else:
            gate6_rep = _load_gate6_json(
                g6_local,
                expected_commit_sha=exp_commit_g6,
                expected_variant=exp_variant_g6,
                expected_oci_tree_sha1=rm_oci_tree,
                expected_estimator_config_sha256=rm_est_cfg,
                verified_companion_attestations=None,
            )

    sc = compute_dev_scorecard(
        out_dir,
        base_dir,
        r10_base_dir=r10_base_dir,
        r9_base_dir=r9_base_dir,
        threshold_profile=args.threshold_profile,
        gate6_report=gate6_rep,
        companion_attestations=companion_att,
    )
    cand_sc = sc.get("candidate") if isinstance(sc.get("candidate"), Mapping) else {}
    sc_commit = cand_sc.get("commit_sha")
    sc_variant = cand_sc.get("variant")
    if exp_commit_g6 is not None and sc_commit is not None and str(sc_commit) != exp_commit_g6:
        raise ValueError(
            f"Candidate job commit_sha {sc_commit!r} disagrees with expected/run_meta commit_sha {exp_commit_g6!r}"
        )
    if exp_variant_g6 is not None and sc_variant is not None and str(sc_variant) != exp_variant_g6:
        raise ValueError(
            f"Candidate job variant {sc_variant!r} disagrees with expected/run_meta variant {exp_variant_g6!r}"
        )
    _write_scorecard_artifacts(out_dir, sc)
    print(f"[r11-dev-sweep] Scorecard written to {out_dir / 'scorecard.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
