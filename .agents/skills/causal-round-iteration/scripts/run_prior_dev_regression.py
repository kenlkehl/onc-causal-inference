#!/usr/bin/env python3
"""Read-only prior-round `*_dev` backward-regression diagnostic evaluator.

Design & Integrity Guarantees:
  1. Static Reviewed Dev-Only Manifest (AUD-WF-P0-04 / P1-10):
     Never scrapes arbitrary benchmark modules. Uses an explicit, versioned,
     SHA-256-pinned dev-only manifest covering R1-R5, Power, R9, and R10 `*_dev`
     suites, plus an explicit exclusion ledger documenting why R6-R8 (sealed-only
     or standalone contrast scripts) and `adv_r9_prose_*` are excluded.
     Unconditionally blocks any sealed/retired/tier2/locked suite and reconciles
     actual executed jobs + imported `sys.modules` against the permitted manifest.
  2. Three Explicit Outcomes (AUD-WF-P0-05):
     - `COMPLETE_NO_FLAGS` (exit 0)
     - `REVIEW_REQUIRED` (exit 0, or exit 3 with `--fail-on-review`)
     - `INVALID_OR_INCOMPLETE` (strict exit 1; NEVER displays a green dashboard)
  3. Strict Paired Common-Support Comparisons (AUD-WF-P0-06 / P1-08 / P1-09 / P2-02):
     All candidate-vs-reference comparisons operate strictly on the paired
     `(suite_name, law_id, draw_idx)` intersection where BOTH models produced
     valid eligible records. Separately tracks per-model release rates,
     supported-case specificity, trap/wall recall, ATE MAE, PEHE, Arm RMSE,
     Arm ECE, Binary Excess Brier, 95% CI coverage, and CATE calibration slope
     deviation (`mean |slope - 1.0|`) using shared pre-registered thresholds with
     `BOUNDARY_EPS = 1e-12`, explicit zero-reference handling, and clean `0.0% error`
     tie formatting.
  4. Authenticated Checkpoints, Immutable Archive & Single-Pass Registry (AUD-WF-P0-07 / P1-03):
     Requires a fresh `--out-dir` unless `--resume` is explicitly passed; writes
     immutable `run_manifest.json`; validates full per-job provenance before reuse;
     never clobbers malformed checkpoints or existing summaries; tracks authoritative
     single-pass runs per `(round, git_head, oci_tree_sha1, candidate_config_sha256)`.
  5. Active Deterministic CPU/Offline Environment (AUD-WF-P1-11):
     Unconditionally overwrites BLAS/OpenMP/tokenizer/offline env vars (including
     `TRANSFORMERS_OFFLINE=1`), enforces CPU-only execution in `--mode authoritative`,
     keeps a single explicit `--n-fold-jobs` policy (default `1`), and sorts all
     records deterministically before aggregation.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

# Actively set (overwrite, never setdefault) deterministic single-thread & offline env vars
# BEFORE importing numpy/scipy/sklearn/torch/lightgbm.
_PINNED_ENV_VARS: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}
for _env_k, _env_v in _PINNED_ENV_VARS.items():
    os.environ[_env_k] = _env_v

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import inspect
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import re
import subprocess
import time
import traceback
from typing import Any, Mapping, Sequence

MANIFEST_VERSION = "prior_dev_manifest_v2"
CHECKPOINT_SCHEMA_VERSION = "prior_dev_job_v2"
SUMMARY_SCHEMA_VERSION = "prior_dev_summary_v2"

AUTHORITATIVE_REGRESSION_THRESHOLD = 0.05
BOUNDARY_EPS = 1e-12
ZERO_REF_ABS_TOL = 1e-4

FORBIDDEN_SUITE_TOKENS: tuple[str, ...] = (
    "sealed",
    "heldout_sealed",
    "tier2",
    "locked",
)

EXPECTED_RETIRED_SEALED_SUITES: frozenset[str] = frozenset(
    {
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_power_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
        "adv_r5_sealed",
        "adv_r6_sealed",
        "adv_r7_sealed",
        "adv_r8_sealed",
        "adv_r9_sealed",
        "adv_r9_prose_sealed",
        "adv_r10_sealed",
    }
)


class SealedSuiteSecurityError(RuntimeError):
    """Raised immediately whenever a sealed, retired, or unapproved suite is requested."""


@dataclass(frozen=True)
class ApprovedDevSuiteSpec:
    suite_name: str
    round_num: int
    module_path: str
    source_file: str
    expected_source_sha256: str
    loader_function: str
    default_draws: int
    expected_law_ids: tuple[str, ...]


# Explicit, reviewed, SHA-256-pinned development-only inventory.
APPROVED_DEV_SUITE_MANIFEST: tuple[ApprovedDevSuiteSpec, ...] = (
    ApprovedDevSuiteSpec(
        suite_name="adv_r1_dev",
        round_num=1,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_dgps.py",
        expected_source_sha256="f66e233d8e8a4d206416939b9f362c60798c9b8f30b6093efdd842d8559b287e",
        loader_function="get_adversarial_healthcare_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "adv01_ehr_cadence_shift_multimodal_bin",
            "adv02_ehr_structured_mar_nomanual_cont",
            "adv03_cross_modal_3way_interaction_bin",
            "adv04_copy_forward_late_onset_text_bin",
            "adv05_informative_censoring_rmst_multimodal",
            "adv06_rmst_subgroup_support_trap",
            "adv07_outlier_artifacts_nonlinear_thresholds_cont",
            "adv08_messy_multimodal_true_null_bin",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r2_dev",
        round_num=2,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_r2_dgps.py",
        expected_source_sha256="4fc2097dfbe1af172d693e083a84f176d6500fc020a5e3bc95d4b606fbadb444",
        loader_function="get_adversarial_healthcare_r2_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "r2_01_midhistory_crisis_recovery_text_bin",
            "r2_02_strong_indication_weak_overlap_bin",
            "r2_03_delayed_separation_nonlinear_rmst",
            "r2_04_prognostic_3way_copyforward_null_bin",
            "r2_05_same_unit_prose_cross_modal_skew_cont",
            "r2_06_text_contraindication_positivity_trap_bin",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_power_dev",
        round_num=2,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_power_dgps.py",
        expected_source_sha256="08ff6637fe619e227c7795990394cdb8095ae33a4d5f16bc8bc9b5532bbb64e9",
        loader_function="get_adversarial_healthcare_power_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "pwr01a_cross_modal_3way_bin_underpowered",
            "pwr01b_cross_modal_3way_bin_powered",
            "pwr02a_messy_notes_cont_underpowered",
            "pwr02b_messy_notes_cont_powered",
            "pwr03a_informative_rmst_underpowered",
            "pwr03b_informative_rmst_powered",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r3_dev",
        round_num=3,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_unseen_text_dgps.py",
        expected_source_sha256="b18673c98bf66847db2035a143bc54f0fb65402bfcaef1d31bf6a715a0d0488b",
        loader_function="get_adversarial_healthcare_r3_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "r3_01_unseen_site_notes_only_hte_bin",
            "r3_02_unseen_site_copyforward_late_null_bin",
            "r3_03_partial_notes_informative_presence_cross_modal_bin",
            "r3_04_unseen_site_informative_rmst_multimodal",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r4_dev",
        round_num=4,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_r4_dgps.py",
        expected_source_sha256="d7efd42a919ab295c0929f87838e069b51c8fa5428004a5b137b12fb967ffa56",
        loader_function="get_adversarial_healthcare_r4_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "r4_01_indep_confounded_null_rand_surface_bin",
            "r4_02_positivity_jittered_mixed_trap_cont",
            "r4_03_positivity_sparse_positive_control_cont",
            "r4_04_rmst_late_horizon_followup_trap",
            "r4_05_rmst_late_censoring_positive_control",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r5_dev",
        round_num=5,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_r5_dgps.py",
        expected_source_sha256="732783b3b64f1d3a1bc3c708cd39d367271982a08e455e313da95c63c6eb1df4",
        loader_function="get_adversarial_healthcare_r5_dev_laws",
        default_draws=5,
        expected_law_ids=(
            "r5_01_mod_align_renal_pro_null_cont",
            "r5_02_strong_align_multimodal_null_bin",
            "r5_03_ool_target_mass_rmst_trap",
            "r5_04_heavy_censoring_rmst_pos_ctrl",
            "r5_05_imbalanced_bg_positivity_trap_bin",
            "r5_06_imbalanced_bg_sparse_pos_ctrl_bin",
            "r5_07_partial_note_mar_hte_underpowered_cont",
            "r5_08_partial_note_mar_hte_powered_cont",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r9_dev",
        round_num=9,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py",
        expected_source_sha256="1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783",
        loader_function="get_adversarial_healthcare_r9_dev_laws",
        default_draws=4,
        expected_law_ids=(
            "r9_dev_f1_skewed_bin",
            "r9_dev_f1_hetero_heavy_cont",
            "r9_dev_f1_crossing_rmst",
            "r9_dev_f2_whole_mod_mnar",
            "r9_dev_f2_capture_shift_unseen",
            "r9_dev_f3_rare_enc_partial_sys",
            "r9_dev_f3_numeric_notes",
            "r9_dev_f4_ric_note_lab_null_bin",
            "r9_dev_f4_ric_enc_text_null_cont",
            "r9_dev_f4_ric_multimodal_null_rmst",
            "r9_dev_f5_trap_tiny_n",
            "r9_dev_f5_trap_dense_p_gt_n",
            "r9_dev_f5_trap_ess_collapse",
            "r9_dev_f5_trap_multiwin_positivity",
            "r9_dev_f5_trap_rmst_followup_wall",
            "r9_dev_f5_negctrl_sparse_rmst",
            "r9_dev_f5_negctrl_sparse_positivity",
            "r9_dev_f5_negctrl_highdim_rct",
            "r9_dev_f5_negctrl_supported_overlap",
            "r9_dev_f5_pair_hte_underpowered",
            "r9_dev_f5_pair_hte_powered",
            "r9_dev_f6_wide_corr_cont",
            "r9_dev_f6_wide_corr_bin",
            "r9_dev_f6_wide_corr_rmst",
            "r9_dev_f5_negctrl_highdim_strong_iv",
            "r9_dev_f5_negctrl_small_n_valid",
        ),
    ),
    ApprovedDevSuiteSpec(
        suite_name="adv_r10_dev",
        round_num=10,
        module_path="benchmarks.swarm_bench_v1.adversarial_healthcare_r10_dgps",
        source_file="benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py",
        expected_source_sha256="5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32",
        loader_function="get_adversarial_healthcare_r10_dev_laws",
        default_draws=4,
        expected_law_ids=(
            "r10_dev_f1_skewed_bin",
            "r10_dev_f1_hetero_heavy_cont",
            "r10_dev_f1_crossing_rmst",
            "r10_dev_f2_whole_mod_mnar",
            "r10_dev_f2_capture_shift_unseen",
            "r10_dev_f3_rare_enc_partial_sys",
            "r10_dev_f3_numeric_notes_bin",
            "r10_dev_f3_numeric_notes_cont",
            "r10_dev_f3_numeric_notes_rmst",
            "r10_dev_f4_ric_orthog_bin",
            "r10_dev_f4_ric_orthog_cont",
            "r10_dev_f4_ric_orthog_rmst",
            "r10_dev_f5_trap_tiny_n",
            "r10_dev_f5_trap_dense_p_gt_n",
            "r10_dev_f5_trap_ess_collapse",
            "r10_dev_f5_trap_multiwin_positivity",
            "r10_dev_f5_trap_rmst_followup_wall",
            "r10_dev_f5_negctrl_sparse_rmst",
            "r10_dev_f5_negctrl_sparse_positivity",
            "r10_dev_f5_negctrl_highdim_rct",
            "r10_dev_f5_negctrl_supported_overlap",
            "r10_dev_f5_negctrl_highdim_strong_iv",
            "r10_dev_f5_negctrl_small_n_valid_rmst",
            "r10_dev_f5_pair_smooth_hte_underpowered",
            "r10_dev_f5_pair_smooth_hte_powered",
            "r10_dev_f5_pair_tree_hte_underpowered",
            "r10_dev_f5_pair_tree_hte_powered",
            "r10_dev_f6_wide_corr_cont",
            "r10_dev_f6_wide_corr_bin",
            "r10_dev_f6_wide_corr_rmst",
        ),
    ),
)

# Explicit historical exclusions so the inventory claim is 100% transparent and auditable.
EXCLUDED_HISTORICAL_ROUNDS: dict[str, str] = {
    "round6": "No `get_*_dev_laws` suite exists (`adversarial_healthcare_r6_dgps.py` contains only permanently retired `adv_r6_sealed`).",
    "round7": "No `get_*_dev_laws` suite exists (`adversarial_healthcare_r7_dgps.py` contains only permanently retired `adv_r7_sealed`; `scripts/swarm/round7_development.py` is a standalone synthetic contrast script rather than a comparable `RepeatedDrawLaw` suite).",
    "round8": "No `get_*_dev_laws` suite exists (`adversarial_healthcare_r8_dgps.py` contains only permanently retired `adv_r8_sealed`; `scripts/swarm/round8_development.py` is a standalone encounter contrast script rather than a comparable `RepeatedDrawLaw` suite).",
    "round9_prose_stress_bank": "Firewalled external prose stress bank (`adv_r9_prose_dev` / untouched `adv_r9_prose_sealed` on separate branch `swarm/r9-prose-rev4`), excluded from core synthetic prior-dev diagnostics.",
}

MANIFEST_BY_NAME: dict[str, ApprovedDevSuiteSpec] = {s.suite_name: s for s in APPROVED_DEV_SUITE_MANIFEST}


def _default_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "benchmarks/swarm_bench_v1").is_dir() and (parent / "oci/swarm_pipeline").is_dir():
            return parent
    return Path.cwd().resolve()


def load_retired_sealed_suites(repo: Path) -> frozenset[str]:
    """Read RETIRED_CONSUMED_SEALED_SUITES via AST from scripts/swarm/run_sealed_eval.py."""
    retired = set(EXPECTED_RETIRED_SEALED_SUITES)
    path = repo / "scripts/swarm/run_sealed_eval.py"
    if path.is_file():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                name = None
                val = None
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    name, val = node.target.id, node.value
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    name, val = node.targets[0].id, node.value
                if name == "RETIRED_CONSUMED_SEALED_SUITES" and val is not None:
                    raw = val.args[0] if (isinstance(val, ast.Call) and val.args) else val
                    lit = ast.literal_eval(raw)
                    if isinstance(lit, (set, frozenset, list, tuple)):
                        retired.update(str(x) for x in lit)
        except Exception:
            pass
    return frozenset(retired)


def assert_suite_allowed(
    suite_name: str,
    retired_suites: frozenset[str],
    *,
    loader_function: str | None = None,
) -> None:
    """Fail-closed security firewall rejecting any sealed, retired, or non-dev suite."""
    low = suite_name.strip().lower()
    if low in {r.lower() for r in retired_suites}:
        raise SealedSuiteSecurityError(
            f"SECURITY BLOCK: Refusing retired sealed suite {suite_name!r} "
            f"(listed in RETIRED_CONSUMED_SEALED_SUITES)."
        )
    for tok in FORBIDDEN_SUITE_TOKENS:
        if tok in low:
            raise SealedSuiteSecurityError(
                f"SECURITY BLOCK: Refusing suite {suite_name!r} containing forbidden token {tok!r}. "
                f"This script executes strictly approved `*_dev` suites ONLY."
            )
    if not low.endswith("_dev"):
        raise SealedSuiteSecurityError(
            f"SECURITY BLOCK: Refusing suite {suite_name!r} — only explicit `*_dev` suites are permitted."
        )
    if loader_function is not None:
        fn_low = loader_function.strip().lower()
        for tok in FORBIDDEN_SUITE_TOKENS:
            if tok in fn_low:
                raise SealedSuiteSecurityError(
                    f"SECURITY BLOCK: Refusing loader {loader_function!r} containing forbidden token {tok!r}."
                )
        if "dev" not in fn_low:
            raise SealedSuiteSecurityError(
                f"SECURITY BLOCK: Refusing non-dev loader function {loader_function!r}."
            )


def _git_identity(repo: Path) -> dict[str, Any]:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    oci = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD:oci"], capture_output=True, text=True, check=False)
    st = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--ignored"], capture_output=True, text=True, check=False
    )
    return {
        "git_head": head.stdout.strip() if head.returncode == 0 else None,
        "oci_tree_sha1": oci.stdout.strip() if oci.returncode == 0 else None,
        "git_dirty_bytes": len(st.stdout.encode("utf-8")) if st.returncode == 0 else -1,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_finite_float(val: Any) -> float | None:
    """Accept ONLY real numeric types (rejecting bool and str); return finite float or None."""
    if val is None or isinstance(val, bool):
        return None
    if not isinstance(val, (int, float)) and type(val).__name__ not in (
        "int64",
        "int32",
        "float64",
        "float32",
        "float16",
    ):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _canonicalize_oracle_eif_se(raw_eif: Any, *, structurally_identified: bool) -> tuple[float | None, bool]:
    """AUD-WF-P1-09: Distinguish legitimate unavailable EIF on non-identified walls from invalid identified EIF."""
    val = _strict_finite_float(raw_eif)
    if val is not None:
        if val > 0.0:
            return val, True
        raise ValueError(f"Non-positive oracle eif_se_n={raw_eif!r} (structurally_identified={structurally_identified})")
    if not structurally_identified:
        if raw_eif is None:
            return None, False
        if not isinstance(raw_eif, bool) and isinstance(raw_eif, (int, float)) and math.isinf(float(raw_eif)) and float(raw_eif) > 0.0:
            return None, False
    raise ValueError(f"Invalid nonfinite/missing oracle eif_se_n={raw_eif!r} for structurally_identified={structurally_identified}")


def _build_estimator_and_config_sha(model_name: str, *, n_fold_jobs: int, neural_device: str) -> tuple[Any, str]:
    import inspect
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    kw: dict[str, Any] = {"n_fold_jobs": int(n_fold_jobs), "neural_device": str(neural_device)}
    norm = model_name.strip()
    if norm.lower() in ("v35_base", "base"):
        v35_ctor = getattr(UnifiedCausalPipelineV35, "v35_base", UnifiedCausalPipelineV35)
        est = v35_ctor(**kw)
        canon_variant = "v35_base"
    elif norm.lower() == "default":
        est = UnifiedCausalPipelineV35(**kw)
        canon_variant = "round10_unified" if bool(getattr(est, "use_r10_xmodal_bilin", False)) else "v35_base"
    elif hasattr(UnifiedCausalPipelineV35, norm) and callable(getattr(UnifiedCausalPipelineV35, norm)):
        est = getattr(UnifiedCausalPipelineV35, norm)(**kw)
        canon_variant = norm
    else:
        raise ValueError(
            f"Unknown model preset {model_name!r}; expected 'V35_BASE', 'default', or a UnifiedCausalPipelineV35 classmethod."
        )

    sig = inspect.signature(UnifiedCausalPipelineV35.__init__)
    params: dict[str, Any] = {}
    for pname in sorted(sig.parameters):
        if pname in ("self", "n_fold_jobs", "neural_device", "verbose"):
            continue
        val = getattr(est, pname, sig.parameters[pname].default)
        if re.match(r"^use_r(?:[1-9]\d+)_", pname) and val is False:
            continue
        if isinstance(val, (int, float, bool, str)) or val is None:
            params[pname] = val
        else:
            params[pname] = str(val)
    raw = json.dumps({"variant": canon_variant, "params": params}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return est, hashlib.sha256(raw).hexdigest()


def _safe_score_prediction(pred: Any, truth: Any, *, model_name: str) -> tuple[dict[str, Any], bool, str | None]:
    """Score a CausalPrediction safely, handling unavailable EIF without TypeError in metrics.py."""
    from benchmarks.swarm_bench_v1.metrics import score_prediction
    import dataclasses

    meta = truth.metadata if isinstance(getattr(truth, "metadata", None), Mapping) else {}
    struct_id = bool(meta.get("structurally_identified", meta.get("identifiable", True)))
    eif_val, eif_avail = _canonicalize_oracle_eif_se(getattr(truth, "eif_se_n", None), structurally_identified=struct_id)

    truth_for_metrics = truth
    if not eif_avail:
        # Guard against TypeError in benchmarks/swarm_bench_v1/metrics.py:411 when eif_se_n is None.
        try:
            truth_for_metrics = dataclasses.replace(truth, eif_se_n=float("nan"))
        except Exception:
            truth_for_metrics = truth

    row = score_prediction(pred, truth_for_metrics, method_name=model_name)
    return row, eif_avail, (None if eif_avail else "structurally_non_identified_wall")


def _detect_sealed_modules_in_process() -> list[str]:
    """Return any sealed/locked/tier2 benchmark module names imported into this process."""
    return sorted(
        m
        for m in sys.modules
        if any(tok in m.lower() for tok in FORBIDDEN_SUITE_TOKENS) and "anti_cheating" not in m.lower()
    )


def _ctx_bounds_for_validate(study: Any) -> tuple[Any, Any]:
    """Compute exact normalized context outcome bounds (y_lo_ctx, y_hi_ctx) for full-arg validate()."""
    import numpy as np

    outcome_type = str(getattr(study, "outcome_type", ""))
    if outcome_type == "binary":
        y = np.asarray(study.Y_ctx, dtype=np.float64)
        return y, y
    if outcome_type == "rmst":
        if (
            getattr(study, "event_time_ctx", None) is None
            or getattr(study, "event_indicator_ctx", None) is None
            or getattr(study, "rmst_horizon", None) is None
        ):
            raise ValueError("RMST study missing event_time_ctx, event_indicator_ctx, or rmst_horizon")
        h_val = float(study.rmst_horizon)
        if not (math.isfinite(h_val) and h_val > 0.0):
            raise ValueError(f"RMST horizon must be finite and > 0, got {h_val!r}")
        t_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / h_val
        y_lo = np.clip(t_norm, 0.0, 1.0) * h_val
        observed = (np.asarray(study.event_indicator_ctx) == 1) & (t_norm < 1.0 - 1e-12)
        y_hi = np.where(observed, y_lo, h_val)
        return y_lo, y_hi
    return None, None


def validate_causal_prediction(
    pred: Any,
    study: Any,
    *,
    truth: Any = None,
    seed: int = 0,
    n_folds: int = 5,
) -> bool:
    """AUD-WF-C2-P1-01: Call CausalPrediction.validate(n_q, outcome_type, ...) matching schema.py."""
    if not hasattr(pred, "validate") or not callable(pred.validate):
        return False

    import numpy as np

    raw_horizon = getattr(truth, "horizon", None) if truth is not None else None
    if raw_horizon is None:
        raw_horizon = getattr(study, "rmst_horizon", None)
    horizon = float(raw_horizon) if raw_horizon is not None else None

    outcome_type = str(study.outcome_type)
    if outcome_type == "binary":
        ctx_outcome_scale = 1.0
    elif outcome_type == "rmst" and horizon is not None:
        ctx_outcome_scale = float(horizon)
    else:
        ctx_outcome_scale = max(float(np.std(study.Y_ctx, ddof=0)), 1e-12)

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
            val_kw["seed"] = int(seed)
        if "n_folds" in val_params:
            val_kw["n_folds"] = int(n_folds)
        pred.validate(study.n_q, study.outcome_type, **val_kw)
    else:
        pred.validate(study.n_q, study.outcome_type, horizon=horizon)
    return True


def _validate_record_scientific_contract(rec: Mapping[str, Any]) -> tuple[bool, str]:
    """AUD-WF-P0-05/07: Enforce outer identity, release consistency & required finite metrics."""
    if not isinstance(rec, Mapping):
        return False, "record is not a mapping"
    status = rec.get("status")
    if status not in ("scored", "abstained"):
        return False, f"record status {status!r} is not valid ('scored'|'abstained')"

    for str_field in ("suite_name", "law_id", "model"):
        v = rec.get(str_field)
        if not isinstance(v, str) or not v.strip():
            return False, f"record missing non-empty string field {str_field!r}"

    draw_idx = rec.get("draw_idx")
    if type(draw_idx) is not int or draw_idx < 0:
        return False, f"record has invalid draw_idx={draw_idx!r}"

    withheld = rec.get("point_estimate_withheld")
    if not isinstance(withheld, bool):
        return False, f"record point_estimate_withheld must be bool, got {withheld!r}"
    if status == "scored" and withheld is not False:
        return False, "contradictory record: status=='scored' with point_estimate_withheld==True"
    if status == "abstained" and withheld is not True:
        return False, "contradictory record: status=='abstained' with point_estimate_withheld==False"

    worker_sealed = rec.get("worker_sealed_modules_imported")
    if worker_sealed is not None:
        if not isinstance(worker_sealed, list) or any(not isinstance(x, str) for x in worker_sealed):
            return False, "record has malformed worker_sealed_modules_imported"
        if worker_sealed:
            return False, f"worker imported forbidden sealed module(s): {worker_sealed}"

    if status == "scored":
        for req_field in ("ate_abs_err_norm", "cov95_pop_ate", "arm_rmse_norm", "arm_ece_norm"):
            if _strict_finite_float(rec.get(req_field)) is None:
                return False, f"scored record missing/nonfinite required metric {req_field!r}"
        cov_val = _strict_finite_float(rec.get("cov95_pop_ate"))
        if cov_val is None or cov_val < -BOUNDARY_EPS or cov_val > 1.0 + BOUNDARY_EPS:
            return False, f"scored record cov95_pop_ate out of [0, 1]: {rec.get('cov95_pop_ate')!r}"
        if not bool(rec.get("is_null_cate", False)):
            if _strict_finite_float(rec.get("pehe_norm")) is None:
                return False, "scored non-null-CATE record missing/nonfinite pehe_norm"
        if str(rec.get("outcome_type", "")) == "binary":
            if _strict_finite_float(rec.get("binary_excess_brier")) is None:
                return False, "scored binary record missing/nonfinite binary_excess_brier"

    return True, "ok"


def _validate_checkpoint_record(rec: Any, expected_prov: Mapping[str, Any]) -> tuple[bool, str]:
    """AUD-WF-P0-07: Strict provenance, outer-identity & scientific-contract check before checkpoint reuse."""
    if not isinstance(rec, dict):
        return False, "checkpoint is not a JSON object"
    if rec.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return False, f"checkpoint schema_version mismatch: {rec.get('schema_version')!r}"
    prov = rec.get("job_provenance")
    if not isinstance(prov, dict):
        return False, "checkpoint missing job_provenance"
    for k, exp_v in expected_prov.items():
        if prov.get(k) != exp_v:
            return False, f"checkpoint provenance mismatch on {k}: got {prov.get(k)!r} expected {exp_v!r}"
    # Outer fields MUST match expected provenance verbatim (prevents outer-field spoofing on resume).
    if rec.get("suite_name") != expected_prov.get("suite_name"):
        return False, f"checkpoint outer suite_name {rec.get('suite_name')!r} != {expected_prov.get('suite_name')!r}"
    if rec.get("law_id") != expected_prov.get("law_id"):
        return False, f"checkpoint outer law_id {rec.get('law_id')!r} != {expected_prov.get('law_id')!r}"
    if type(rec.get("draw_idx")) is not int or rec.get("draw_idx") != int(expected_prov["draw_idx"]):
        return False, f"checkpoint outer draw_idx {rec.get('draw_idx')!r} != {expected_prov.get('draw_idx')!r}"
    if rec.get("model") != expected_prov.get("model"):
        return False, f"checkpoint outer model {rec.get('model')!r} != {expected_prov.get('model')!r}"
    if str(rec.get("eval_condition", "factual")) != str(expected_prov.get("eval_condition", "factual")):
        return False, (
            f"checkpoint outer eval_condition {rec.get('eval_condition')!r} != "
            f"{expected_prov.get('eval_condition', 'factual')!r}"
        )
    ok_contract, reason_contract = _validate_record_scientific_contract(rec)
    if not ok_contract:
        return False, f"checkpoint failed scientific contract: {reason_contract}"
    return True, "ok"


def _run_single_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint for one authenticated (suite, law_id, draw_idx, model) job."""
    for k, v in _PINNED_ENV_VARS.items():
        os.environ[k] = v
    if job["neural_device"] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    repo = Path(job["repo"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    retired = frozenset(job["retired_suites"])
    assert_suite_allowed(job["suite_name"], retired, loader_function=job["loader_function"])

    expected_prov = dict(job["job_provenance"])
    job_file = Path(job["job_file"])

    if job_file.exists():
        if not job.get("resume", False):
            return {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "job_provenance": expected_prov,
                "suite_name": job["suite_name"],
                "law_id": job["law_id"],
                "draw_idx": int(job["draw_idx"]),
                "eval_condition": str(job.get("eval_condition", "factual")),
                "model": job["model"],
                "status": "invalid",
                "error": f"Pre-existing checkpoint {job_file.name} found without --resume",
                "worker_sealed_modules_imported": _detect_sealed_modules_in_process(),
            }
        try:
            cached = json.loads(job_file.read_text(encoding="utf-8"))
        except Exception as exc:
            # Never overwrite malformed checkpoint — fail closed!
            return {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "job_provenance": expected_prov,
                "suite_name": job["suite_name"],
                "law_id": job["law_id"],
                "draw_idx": int(job["draw_idx"]),
                "eval_condition": str(job.get("eval_condition", "factual")),
                "model": job["model"],
                "status": "invalid",
                "error": f"Malformed checkpoint {job_file.name} preserved unmodified: {type(exc).__name__}: {exc}",
                "worker_sealed_modules_imported": _detect_sealed_modules_in_process(),
            }
        ok_cp, reason_cp = _validate_checkpoint_record(cached, expected_prov)
        if not ok_cp:
            # Never silently overwrite mismatched checkpoint — fail closed!
            return {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "job_provenance": expected_prov,
                "suite_name": job["suite_name"],
                "law_id": job["law_id"],
                "draw_idx": int(job["draw_idx"]),
                "eval_condition": str(job.get("eval_condition", "factual")),
                "model": job["model"],
                "status": "invalid",
                "error": f"Checkpoint identity mismatch on {job_file.name}: {reason_cp}",
                "worker_sealed_modules_imported": _detect_sealed_modules_in_process(),
            }
        # Merge current worker's sealed-module audit with cached record without mutating archive file.
        resumed = dict(cached)
        resumed["worker_sealed_modules_imported"] = sorted(
            set(cached.get("worker_sealed_modules_imported") or []) | set(_detect_sealed_modules_in_process())
        )
        return resumed

    t0 = time.perf_counter()
    try:
        mod = __import__(job["module_path"], fromlist=[job["loader_function"]])
        laws = list(getattr(mod, job["loader_function"])())
        law = laws[int(job["law_idx"])]
        actual_law_id = str(getattr(law, "law_id", f"law_{job['law_idx']}"))
        if actual_law_id != job["law_id"]:
            raise RuntimeError(f"Law ID mismatch at index {job['law_idx']}: actual={actual_law_id!r} expected={job['law_id']!r}")
        study, truth = law.sample_draw(int(job["draw_idx"]))

        est, cfg_sha = _build_estimator_and_config_sha(
            job["model"],
            n_fold_jobs=int(job["n_fold_jobs"]),
            neural_device=str(job["neural_device"]),
        )
        if expected_prov.get("model_config_sha256") and cfg_sha != expected_prov["model_config_sha256"]:
            raise RuntimeError(f"Model config digest drift for {job['model']}: {cfg_sha} != {expected_prov['model_config_sha256']}")

        pred = est.fit_predict(study, seed=int(job["seed"]))
        # Full-argument contract validation matching oci/swarm_pipeline/schema.py:443-456.
        validate_causal_prediction(
            pred,
            study,
            truth=truth,
            seed=int(job["seed"]),
            n_folds=int(getattr(est, "n_folds", 5)),
        )

        row, eif_avail, eif_unavail_reason = _safe_score_prediction(pred, truth, model_name=str(job["model"]))

        scale = _strict_finite_float(getattr(truth, "outcome_scale", 1.0))
        if scale is None or scale <= 1e-12:
            raise ValueError(f"Invalid truth.outcome_scale={getattr(truth, 'outcome_scale', None)!r}")

        extra = pred.extra if isinstance(getattr(pred, "extra", None), Mapping) else {}
        withheld = bool(row.get("point_estimate_withheld", extra.get("point_estimate_withheld", False)))
        cate_abstained = bool(extra.get("cate_abstained", extra.get("abstained", False)))
        meta = truth.metadata if isinstance(getattr(truth, "metadata", None), Mapping) else {}
        struct_id = bool(meta.get("structurally_identified", meta.get("identifiable", True)))
        ate_feasible = bool(meta.get("ate_feasible", struct_id))
        outcome_type = str(getattr(truth, "outcome_type", ""))
        is_null_cate = bool(row.get("null_cate", getattr(truth, "is_null_cate", False)))

        # Compute binary excess Brier directly when outcome_type == "binary" on released draws
        bin_excess_brier: float | None = None
        if not withheld and outcome_type == "binary":
            import numpy as np

            mu0_p = np.asarray(pred.mu0, dtype=np.float64)
            mu1_p = np.asarray(pred.mu1, dtype=np.float64)
            mu0_t = np.asarray(truth.mu0_q, dtype=np.float64)
            mu1_t = np.asarray(truth.mu1_q, dtype=np.float64)
            if np.all(np.isfinite(mu0_p)) and np.all(np.isfinite(mu1_p)):
                bin_excess_brier = float(0.5 * (np.mean((mu0_p - mu0_t) ** 2) + np.mean((mu1_p - mu1_t) ** 2)))

        ate_abs_err = _strict_finite_float(row.get("ate_abs_err_pop"))
        ate_abs_err_norm = (ate_abs_err / scale) if ate_abs_err is not None else None
        pehe_norm = _strict_finite_float(row.get("pehe_norm"))
        cov95 = _strict_finite_float(row.get("cov95_pop_ate"))
        arm_rmse_norm = _strict_finite_float(row.get("arm_rmse_norm"))
        arm_ece_norm = _strict_finite_float(row.get("arm_ece_marginal_norm"))
        cate_slope = _strict_finite_float(row.get("cate_cal_slope"))
        cate_slope_abs_err = abs(cate_slope - 1.0) if cate_slope is not None else None

        # On a released draw, core scalar metrics MUST be finite!
        status = "abstained" if withheld else "scored"
        metric_err: str | None = None
        if not withheld:
            missing_req = [
                nm
                for nm, val in (
                    ("ate_abs_err_norm", ate_abs_err_norm),
                    ("cov95_pop_ate", cov95),
                    ("arm_rmse_norm", arm_rmse_norm),
                    ("arm_ece_norm", arm_ece_norm),
                )
                if val is None
            ]
            if not is_null_cate and pehe_norm is None:
                missing_req.append("pehe_norm")
            if outcome_type == "binary" and bin_excess_brier is None:
                missing_req.append("binary_excess_brier")
            if missing_req:
                status = "invalid"
                metric_err = f"Released draw produced nonfinite/missing required metric(s): {missing_req}"

        record: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "job_provenance": expected_prov,
            "suite_name": job["suite_name"],
            "law_id": actual_law_id,
            "draw_idx": int(job["draw_idx"]),
            "eval_condition": str(job.get("eval_condition", "factual")),
            "model": str(job["model"]),
            "status": status,
            "error": metric_err,
            "point_estimate_withheld": withheld,
            "cate_abstained": cate_abstained,
            "outcome_type": outcome_type,
            "modality": str(getattr(truth, "modality", "")),
            "structurally_identified": struct_id,
            "ate_feasible": ate_feasible,
            "is_null_cate": is_null_cate,
            "eif_se_available": eif_avail,
            "eif_se_unavailable_reason": eif_unavail_reason,
            "ate_abs_err_norm": ate_abs_err_norm,
            "pehe_norm": pehe_norm,
            "cov95_pop_ate": cov95,
            "arm_rmse_norm": arm_rmse_norm,
            "arm_ece_norm": arm_ece_norm,
            "binary_excess_brier": bin_excess_brier,
            "cate_cal_slope": cate_slope,
            "cate_cal_slope_abs_err": cate_slope_abs_err,
            "worker_sealed_modules_imported": _detect_sealed_modules_in_process(),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        record = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "job_provenance": expected_prov,
            "suite_name": job["suite_name"],
            "law_id": str(job["law_id"]),
            "draw_idx": int(job["draw_idx"]),
            "eval_condition": str(job.get("eval_condition", "factual")),
            "model": str(job["model"]),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc().splitlines()[-6:],
            "worker_sealed_modules_imported": _detect_sealed_modules_in_process(),
            "wall_sec": round(time.perf_counter() - t0, 3),
        }

    job_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = job_file.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp_path.replace(job_file)
    return record


# ---------------------------------------------------------------------------
# Pure Paired Aggregation, Shared Threshold Decision & Dashboard Engine
# ---------------------------------------------------------------------------


def _mean_strict(vals: Sequence[Any]) -> float | None:
    clean: list[float] = []
    for v in vals:
        f = _strict_finite_float(v)
        if f is None:
            return None  # Never silently drop nonfinite values from eligible observations!
        clean.append(f)
    return (sum(clean) / len(clean)) if clean else None


def format_relative_error_delta(
    cand: float | None, ref: float | None
) -> tuple[float | None, float | None, str]:
    """AUD-WF-P1-08 / P2-02: Unambiguous error delta decoupling full-precision stats from display rounding."""
    c = _strict_finite_float(cand)
    r = _strict_finite_float(ref)
    if c is None or r is None:
        return None, None, "N/A"
    abs_diff = c - r
    if abs(r) < BOUNDARY_EPS:
        if abs(c) < BOUNDARY_EPS:
            return 0.0, 0.0, "0.0% error"
        sign = "+" if abs_diff > 0 else "−"
        return None, abs_diff, f"undefined (ref=0; {sign}{abs(abs_diff):.4f} abs)"
    rel = (c - r) / abs(r)
    if abs(abs_diff) <= BOUNDARY_EPS:
        return 0.0, 0.0, "0.0% error"
    # Display rounding only: suppress signed "-0.0% error" while keeping full-precision rel & abs_diff.
    if round(abs(rel) * 100.0, 1) == 0.0:
        return rel, abs_diff, "0.0% error"
    sign = "+" if rel > 0 else "−"
    return rel, abs_diff, f"{sign}{abs(rel) * 100.0:.1f}% error"


def format_pp_delta(cand: float | None, ref: float | None) -> tuple[float | None, str]:
    c = _strict_finite_float(cand)
    r = _strict_finite_float(ref)
    if c is None or r is None:
        return None, "N/A"
    diff = c - r
    if abs(diff) <= BOUNDARY_EPS:
        return 0.0, "0.0 pp"
    if round(abs(diff) * 100.0, 1) == 0.0:
        return diff, "0.0 pp"
    sign = "+" if diff > 0 else "−"
    return diff, f"{sign}{abs(diff) * 100.0:.1f} pp"


def format_slope_err_delta(cand: float | None, ref: float | None) -> tuple[float | None, str]:
    c = _strict_finite_float(cand)
    r = _strict_finite_float(ref)
    if c is None or r is None:
        return None, "N/A"
    diff = c - r
    if abs(diff) <= BOUNDARY_EPS:
        return 0.0, "0.000 slope-err"
    if round(abs(diff), 3) == 0.0:
        return diff, "0.000 slope-err"
    sign = "+" if diff > 0 else "−"
    return diff, f"{sign}{abs(diff):.3f} slope-err"


def summarize_model_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize one model's own coverage, release, abstention, and error counts."""
    n_total = len(records)
    n_errors = sum(1 for r in records if r.get("status") == "error")
    n_invalid = sum(1 for r in records if r.get("status") == "invalid")
    valid = [r for r in records if r.get("status") in ("scored", "abstained")]
    released = [r for r in valid if r.get("status") == "scored" and not r.get("point_estimate_withheld")]
    abstained = [r for r in valid if r.get("point_estimate_withheld")]

    feasible_valid = [r for r in valid if r.get("ate_feasible", True)]
    infeasible_valid = [r for r in valid if not r.get("ate_feasible", True)]
    feasible_released = [r for r in feasible_valid if r.get("status") == "scored" and not r.get("point_estimate_withheld")]
    infeasible_abstained = [r for r in infeasible_valid if r.get("point_estimate_withheld")]

    return {
        "n_jobs": n_total,
        "n_valid": len(valid),
        "n_released": len(released),
        "n_abstained": len(abstained),
        "n_errors": n_errors,
        "n_invalid": n_invalid,
        "release_rate": (len(released) / len(valid)) if valid else None,
        "abstain_rate": (len(abstained) / len(valid)) if valid else None,
        "n_ate_feasible_valid": len(feasible_valid),
        "supported_specificity": (len(feasible_released) / len(feasible_valid)) if feasible_valid else None,
        "n_ate_infeasible_valid": len(infeasible_valid),
        "trap_recall": (len(infeasible_abstained) / len(infeasible_valid)) if infeasible_valid else None,
    }


def compare_paired_records(
    cand_records: Sequence[Mapping[str, Any]],
    ref_records: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    ref_model: str,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """AUD-WF-P0-06 / P1-08 / P1-09: Strict paired common-support comparison on (suite, law, draw, condition)."""
    cand_map: dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
    ref_map: dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
    for r in cand_records:
        key = (
            str(r["suite_name"]),
            str(r["law_id"]),
            int(r["draw_idx"]),
            str(r.get("eval_condition", "factual")),
        )
        cand_map[key] = r
    for r in ref_records:
        key = (
            str(r["suite_name"]),
            str(r["law_id"]),
            int(r["draw_idx"]),
            str(r.get("eval_condition", "factual")),
        )
        ref_map[key] = r

    common_keys = sorted(set(cand_map) & set(ref_map))
    valid_pairs = [
        (cand_map[k], ref_map[k])
        for k in common_keys
        if _validate_record_scientific_contract(cand_map[k])[0]
        and _validate_record_scientific_contract(ref_map[k])[0]
    ]
    feasible_pairs = [
        (c, r) for c, r in valid_pairs if c.get("ate_feasible", True) and r.get("ate_feasible", True)
    ]
    infeasible_pairs = [
        (c, r) for c, r in valid_pairs if (not c.get("ate_feasible", True)) and (not r.get("ate_feasible", True))
    ]
    # Paired common-support released draws on ATE-feasible laws (eliminates survivorship bias!)
    common_ate_released = [
        (c, r)
        for c, r in feasible_pairs
        if c.get("status") == "scored"
        and not c.get("point_estimate_withheld")
        and r.get("status") == "scored"
        and not r.get("point_estimate_withheld")
    ]
    common_cate_released = [
        (c, r)
        for c, r in common_ate_released
        if (not c.get("is_null_cate", False)) and (not r.get("is_null_cate", False))
    ]
    common_cate_opened = [
        (c, r)
        for c, r in common_cate_released
        if (not c.get("cate_abstained", False)) and (not r.get("cate_abstained", False))
    ]
    common_binary_released = [
        (c, r)
        for c, r in common_ate_released
        if c.get("outcome_type") == "binary" and r.get("outcome_type") == "binary"
    ]
    common_slope_pairs = [
        (c, r)
        for c, r in common_cate_opened
        if _strict_finite_float(c.get("cate_cal_slope_abs_err")) is not None
        and _strict_finite_float(r.get("cate_cal_slope_abs_err")) is not None
    ]

    common_laws_ate = sorted({str(c["law_id"]) for c, _ in common_ate_released})
    cand_own = summarize_model_records(cand_records)
    ref_own = summarize_model_records(ref_records)

    metrics: dict[str, dict[str, Any]] = {}
    flags: list[dict[str, Any]] = []

    # 1. Lower-is-better paired error metrics
    error_specs = (
        ("ate_mae_norm", "Scaled ATE MAE", "ate_abs_err_norm", common_ate_released),
        ("pehe_norm", "Scaled PEHE", "pehe_norm", common_cate_released),
        ("arm_rmse_norm", "Scaled Arm RMSE", "arm_rmse_norm", common_ate_released),
        ("arm_ece_norm", "Scaled Arm ECE", "arm_ece_norm", common_ate_released),
        ("binary_excess_brier", "Binary Excess Brier", "binary_excess_brier", common_binary_released),
    )
    for mkey, label, rec_field, pairs in error_specs:
        c_val = _mean_strict([c.get(rec_field) for c, _ in pairs]) if pairs else None
        r_val = _mean_strict([r.get(rec_field) for _, r in pairs]) if pairs else None
        rel, abs_d, fmt = format_relative_error_delta(c_val, r_val)
        flagged = False
        if pairs:
            if rel is not None and rel > (threshold + BOUNDARY_EPS):
                flagged = True
            elif rel is None and abs_d is not None and abs_d > (ZERO_REF_ABS_TOL + BOUNDARY_EPS):
                flagged = True
        unavail_reason = None
        if not pairs:
            unavail_reason = "no_common_eligible_released_draws"
        elif c_val is None or r_val is None:
            unavail_reason = "nonfinite_or_missing_metric_in_common_draws"
        metrics[mkey] = {
            "label": label,
            "direction": "lower_is_better",
            "n_common": len(pairs),
            "candidate": c_val,
            "reference": r_val,
            "abs_diff": abs_d,
            "rel_change": rel,
            "formatted": fmt,
            "flagged": flagged,
            "unavailable_reason": unavail_reason,
        }
        if flagged:
            flags.append(
                {
                    "scope": scope,
                    "reference": ref_model,
                    "metric": mkey,
                    "label": label,
                    "n_common": len(pairs),
                    "reference_val": r_val,
                    "candidate_val": c_val,
                    "rel_change": rel,
                    "abs_diff": abs_d,
                    "formatted": fmt,
                }
            )

    # 2. Higher-is-better rate metrics (exact absolute percentage-point drop > threshold + BOUNDARY_EPS)
    # Coverage on paired common released ATE-feasible draws
    c_cov = _mean_strict([c.get("cov95_pop_ate") for c, _ in common_ate_released]) if common_ate_released else None
    r_cov = _mean_strict([r.get("cov95_pop_ate") for _, r in common_ate_released]) if common_ate_released else None
    cov_diff, cov_fmt = format_pp_delta(c_cov, r_cov)
    cov_flagged = bool(cov_diff is not None and (-cov_diff) > (threshold + BOUNDARY_EPS))
    metrics["cov95_pop_ate"] = {
        "label": "95% CI Coverage",
        "direction": "higher_is_better",
        "n_common": len(common_ate_released),
        "candidate": c_cov,
        "reference": r_cov,
        "abs_diff": cov_diff,
        "formatted": cov_fmt,
        "flagged": cov_flagged,
        "unavailable_reason": None if (c_cov is not None and r_cov is not None) else "no_common_eligible_released_draws",
    }
    if cov_flagged:
        flags.append(
            {
                "scope": scope,
                "reference": ref_model,
                "metric": "cov95_pop_ate",
                "label": "95% CI Coverage",
                "n_common": len(common_ate_released),
                "reference_val": r_cov,
                "candidate_val": c_cov,
                "abs_diff": cov_diff,
                "formatted": cov_fmt,
            }
        )

    # Supported-case specificity (ate_feasible == True) & trap/wall recall (ate_feasible == False)
    c_spec = (
        sum(1 for c, _ in feasible_pairs if c.get("status") == "scored" and not c.get("point_estimate_withheld"))
        / len(feasible_pairs)
        if feasible_pairs
        else None
    )
    r_spec = (
        sum(1 for _, r in feasible_pairs if r.get("status") == "scored" and not r.get("point_estimate_withheld"))
        / len(feasible_pairs)
        if feasible_pairs
        else None
    )
    spec_diff, spec_fmt = format_pp_delta(c_spec, r_spec)
    spec_flagged = bool(spec_diff is not None and (-spec_diff) > (threshold + BOUNDARY_EPS))
    metrics["supported_specificity"] = {
        "label": "Supported-Case Specificity",
        "direction": "higher_is_better",
        "n_common": len(feasible_pairs),
        "candidate": c_spec,
        "reference": r_spec,
        "abs_diff": spec_diff,
        "formatted": spec_fmt,
        "flagged": spec_flagged,
        "unavailable_reason": None if feasible_pairs else "no_ate_feasible_draws",
    }
    if spec_flagged:
        flags.append(
            {
                "scope": scope,
                "reference": ref_model,
                "metric": "supported_specificity",
                "label": "Supported-Case Specificity",
                "n_common": len(feasible_pairs),
                "reference_val": r_spec,
                "candidate_val": c_spec,
                "abs_diff": spec_diff,
                "formatted": spec_fmt,
            }
        )

    c_rec = (
        sum(1 for c, _ in infeasible_pairs if c.get("point_estimate_withheld")) / len(infeasible_pairs)
        if infeasible_pairs
        else None
    )
    r_rec = (
        sum(1 for _, r in infeasible_pairs if r.get("point_estimate_withheld")) / len(infeasible_pairs)
        if infeasible_pairs
        else None
    )
    rec_diff, rec_fmt = format_pp_delta(c_rec, r_rec)
    rec_flagged = bool(rec_diff is not None and (-rec_diff) > (threshold + BOUNDARY_EPS))
    metrics["trap_recall"] = {
        "label": "Infeasible Trap Recall",
        "direction": "higher_is_better",
        "n_common": len(infeasible_pairs),
        "candidate": c_rec,
        "reference": r_rec,
        "abs_diff": rec_diff,
        "formatted": rec_fmt,
        "flagged": rec_flagged,
        "unavailable_reason": None if infeasible_pairs else "no_ate_infeasible_traps_in_scope",
    }
    if rec_flagged:
        flags.append(
            {
                "scope": scope,
                "reference": ref_model,
                "metric": "trap_recall",
                "label": "Infeasible Trap Recall",
                "n_common": len(infeasible_pairs),
                "reference_val": r_rec,
                "candidate_val": c_rec,
                "abs_diff": rec_diff,
                "formatted": rec_fmt,
            }
        )

    # 3. Target metric: CATE calibration slope absolute deviation mean(|slope - 1.0|)
    # Prevents opposing slopes (0.3 and 1.7) from cancelling to 1.0!
    c_sdev = _mean_strict([c.get("cate_cal_slope_abs_err") for c, _ in common_slope_pairs]) if common_slope_pairs else None
    r_sdev = _mean_strict([r.get("cate_cal_slope_abs_err") for _, r in common_slope_pairs]) if common_slope_pairs else None
    c_sraw = _mean_strict([c.get("cate_cal_slope") for c, _ in common_slope_pairs]) if common_slope_pairs else None
    r_sraw = _mean_strict([r.get("cate_cal_slope") for _, r in common_slope_pairs]) if common_slope_pairs else None
    sdev_diff, sdev_fmt = format_slope_err_delta(c_sdev, r_sdev)
    sdev_flagged = bool(sdev_diff is not None and sdev_diff > (threshold + BOUNDARY_EPS))
    metrics["cate_cal_slope_abs_err"] = {
        "label": "CATE Calibration Slope Error (mean abs slope-1)",
        "direction": "lower_is_better",
        "n_common": len(common_slope_pairs),
        "candidate": c_sdev,
        "reference": r_sdev,
        "candidate_raw_slope_mean": c_sraw,
        "reference_raw_slope_mean": r_sraw,
        "abs_diff": sdev_diff,
        "formatted": sdev_fmt,
        "flagged": sdev_flagged,
        "unavailable_reason": None if common_slope_pairs else "no_common_noncollapsed_cate_slopes",
    }
    if sdev_flagged:
        flags.append(
            {
                "scope": scope,
                "reference": ref_model,
                "metric": "cate_cal_slope_abs_err",
                "label": "CATE Calibration Slope Error",
                "n_common": len(common_slope_pairs),
                "reference_val": r_sdev,
                "candidate_val": c_sdev,
                "abs_diff": sdev_diff,
                "formatted": sdev_fmt,
            }
        )

    abstain_diff = (
        (cand_own["abstain_rate"] - ref_own["abstain_rate"])
        if cand_own["abstain_rate"] is not None and ref_own["abstain_rate"] is not None
        else None
    )

    comp = {
        "scope": scope,
        "reference": ref_model,
        "n_common_keys": len(common_keys),
        "n_valid_pairs": len(valid_pairs),
        "n_common_ate_feasible_pairs": len(feasible_pairs),
        "n_common_ate_released": len(common_ate_released),
        "n_common_laws_ate_released": len(common_laws_ate),
        "n_common_cate_released": len(common_cate_released),
        "n_common_cate_opened": len(common_cate_opened),
        "n_common_binary_released": len(common_binary_released),
        "candidate_coverage": cand_own,
        "reference_coverage": ref_own,
        "abstain_rate_diff_cand_minus_ref": abstain_diff,
        "metrics": metrics,
    }
    return comp, flags


def aggregate_diagnostic_results(
    records: Sequence[Mapping[str, Any]],
    *,
    suites: Sequence[str],
    models: Sequence[str],
    candidate_model: str,
    reference_models: Sequence[str],
    expected_job_count: int,
    threshold: float,
    security_audit: Mapping[str, Any],
    provenance: Mapping[str, Any],
    expected_job_identities: Sequence[tuple[str, str, int, str, str]] | None = None,
) -> dict[str, Any]:
    """Build complete, deterministic diagnostic summary with 3 explicit statuses."""
    # Sort deterministically regardless of parallel worker completion order (AUD-WF-P1-11).
    sorted_recs = sorted(
        records,
        key=lambda r: (
            str(r.get("suite_name", "")),
            str(r.get("law_id", "")),
            int(r.get("draw_idx", -1)) if isinstance(r.get("draw_idx"), int) and not isinstance(r.get("draw_idx"), bool) else -1,
            str(r.get("eval_condition", "factual")),
            str(r.get("model", "")),
        ),
    )

    invalid_reasons: list[str] = []
    if not suites:
        invalid_reasons.append("empty_suite_selection")
    if expected_job_count <= 0:
        invalid_reasons.append("zero_expected_jobs")
    if not reference_models:
        invalid_reasons.append("no_reference_model_supplied")
    if len(sorted_recs) != expected_job_count:
        invalid_reasons.append(f"incomplete_job_count({len(sorted_recs)}/{expected_job_count})")

    n_errors = sum(1 for r in sorted_recs if r.get("status") == "error")
    n_invalid = sum(1 for r in sorted_recs if r.get("status") == "invalid")
    if n_errors > 0:
        invalid_reasons.append(f"errored_jobs({n_errors})")
    if n_invalid > 0:
        invalid_reasons.append(f"invalid_records({n_invalid})")

    # Enforce strict record scientific contract, duplicate-identity check & exact scope membership.
    requested_suite_set = set(suites)
    requested_model_set = set(models)
    seen_identities: set[tuple[str, str, int, str, str]] = set()
    dup_identities: list[str] = []
    unselected_suites_seen: set[str] = set()
    unexpected_models_seen: set[str] = set()
    contract_failures: list[str] = []

    for r in sorted_recs:
        sname_r = str(r.get("suite_name", ""))
        model_r = str(r.get("model", ""))
        if sname_r not in requested_suite_set:
            unselected_suites_seen.add(sname_r)
        if model_r not in requested_model_set:
            unexpected_models_seen.add(model_r)

        d_raw = r.get("draw_idx")
        d_int = d_raw if type(d_raw) is int else -1
        ident = (sname_r, str(r.get("law_id", "")), d_int, str(r.get("eval_condition", "factual")), model_r)
        if ident in seen_identities:
            dup_identities.append(f"{sname_r}/{ident[1]}/d{d_int}/{model_r}")
        else:
            seen_identities.add(ident)

        if r.get("status") not in ("error", "invalid"):
            ok_c, reason_c = _validate_record_scientific_contract(r)
            if not ok_c:
                contract_failures.append(f"{sname_r}/{ident[1]}/d{d_int}/{model_r}: {reason_c}")

    if dup_identities:
        invalid_reasons.append(f"duplicate_job_identity({len(dup_identities)})")
    if unselected_suites_seen:
        invalid_reasons.append(f"unselected_suite_returned({sorted(unselected_suites_seen)})")
    if unexpected_models_seen:
        invalid_reasons.append(f"unexpected_model_returned({sorted(unexpected_models_seen)})")
    if contract_failures:
        invalid_reasons.append(f"invalid_record_contract({len(contract_failures)})")
        n_invalid += len(contract_failures)

    if expected_job_identities is not None:
        exp_set = set(expected_job_identities)
        if seen_identities != exp_set:
            missing_n = len(exp_set - seen_identities)
            extra_n = len(seen_identities - exp_set)
            invalid_reasons.append(f"job_identity_set_mismatch(missing={missing_n},extra={extra_n})")

    # Security audit enforcement inside aggregator as well (prevents silent green dashboards).
    if int(security_audit.get("verified_sealed_jobs_executed", 0)) > 0:
        invalid_reasons.append("runtime_sealed_isolation_violation")
    if security_audit.get("unapproved_suites_executed"):
        invalid_reasons.append("runtime_sealed_isolation_violation")
    for mod_key in ("sealed_modules_imported", "sealed_modules_imported_in_parent", "sealed_modules_imported_in_workers"):
        if security_audit.get(mod_key):
            invalid_reasons.append("runtime_sealed_isolation_violation")

    by_suite_models: dict[str, dict[str, Any]] = {}
    by_suite_paired: dict[str, dict[str, Any]] = {}
    by_law_paired: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []

    total_common_ate_released = 0
    for sname in suites:
        s_recs = [r for r in sorted_recs if r.get("suite_name") == sname]
        by_suite_models[sname] = {}
        for m in models:
            m_recs = [r for r in s_recs if r.get("model") == m]
            if not m_recs:
                invalid_reasons.append(f"missing_model_records({sname}:{m})")
            by_suite_models[sname][m] = summarize_model_records(m_recs)

        cand_s = [r for r in s_recs if r.get("model") == candidate_model]
        cand_keys_s = {
            (str(r.get("suite_name")), str(r.get("law_id")), int(r.get("draw_idx", -1)), str(r.get("eval_condition", "factual")))
            for r in cand_s
            if type(r.get("draw_idx")) is int
        }
        by_suite_paired[sname] = {}
        for ref in reference_models:
            ref_s = [r for r in s_recs if r.get("model") == ref]
            ref_keys_s = {
                (str(r.get("suite_name")), str(r.get("law_id")), int(r.get("draw_idx", -1)), str(r.get("eval_condition", "factual")))
                for r in ref_s
                if type(r.get("draw_idx")) is int
            }
            if cand_keys_s != ref_keys_s:
                invalid_reasons.append(
                    f"missing_paired_model_records({sname}:cand={len(cand_keys_s)},{ref}={len(ref_keys_s)})"
                )
            comp, s_flags = compare_paired_records(
                cand_s, ref_s, scope=f"suite:{sname}", ref_model=ref, threshold=threshold
            )
            by_suite_paired[sname][ref] = comp
            flagged.extend(s_flags)
            total_common_ate_released += comp["n_common_ate_released"]
            # Check for missing/nonfinite required metrics across ALL 6 core paired metrics!
            if comp["n_common_ate_feasible_pairs"] > 0 and comp["n_common_ate_released"] == 0:
                invalid_reasons.append(f"zero_common_released_ate_draws({sname} vs {ref})")
            for mkey in (
                "ate_mae_norm",
                "pehe_norm",
                "arm_rmse_norm",
                "arm_ece_norm",
                "binary_excess_brier",
                "cov95_pop_ate",
            ):
                mobj = comp["metrics"][mkey]
                if mobj["n_common"] > 0 and (mobj["candidate"] is None or mobj["reference"] is None):
                    invalid_reasons.append(f"nonfinite_required_metric({sname}:{mkey} vs {ref})")

        law_ids = sorted({str(r.get("law_id")) for r in s_recs})
        for lid in law_ids:
            l_recs = [r for r in s_recs if r.get("law_id") == lid]
            cand_l = [r for r in l_recs if r.get("model") == candidate_model]
            lkey = f"{sname}/{lid}"
            by_law_paired[lkey] = {}
            for ref in reference_models:
                ref_l = [r for r in l_recs if r.get("model") == ref]
                lcomp, l_flags = compare_paired_records(
                    cand_l, ref_l, scope=f"law:{lkey}", ref_model=ref, threshold=threshold
                )
                by_law_paired[lkey][ref] = lcomp
                flagged.extend(l_flags)
                for mkey in (
                    "ate_mae_norm",
                    "pehe_norm",
                    "arm_rmse_norm",
                    "arm_ece_norm",
                    "binary_excess_brier",
                    "cov95_pop_ate",
                ):
                    mobj = lcomp["metrics"][mkey]
                    if mobj["n_common"] > 0 and (mobj["candidate"] is None or mobj["reference"] is None):
                        invalid_reasons.append(f"nonfinite_required_metric({lkey}:{mkey} vs {ref})")

    if suites and reference_models and total_common_ate_released == 0:
        if "zero_common_released_ate_draws_overall" not in invalid_reasons:
            invalid_reasons.append("zero_common_released_ate_draws_overall")

    if invalid_reasons:
        diagnostic_status = "INVALID_OR_INCOMPLETE"
    elif flagged:
        diagnostic_status = "REVIEW_REQUIRED"
    else:
        diagnostic_status = "COMPLETE_NO_FLAGS"

    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "manifest_version": MANIFEST_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diagnostic_status": diagnostic_status,
        "invalid_reasons": sorted(set(invalid_reasons)),
        "provenance": dict(provenance),
        "suites": list(suites),
        "excluded_historical_rounds": dict(EXCLUDED_HISTORICAL_ROUNDS),
        "models": list(models),
        "candidate_model": candidate_model,
        "reference_models": list(reference_models),
        "regression_threshold": float(threshold),
        "boundary_eps": BOUNDARY_EPS,
        "zero_ref_abs_tol": ZERO_REF_ABS_TOL,
        "security": dict(security_audit),
        "expected_jobs": int(expected_job_count),
        "observed_jobs": len(sorted_recs),
        "total_errors": n_errors,
        "total_invalid": n_invalid,
        "flagged_regressions_count": len(flagged),
        "flagged_regressions": flagged,
        "by_suite_models": by_suite_models,
        "by_suite_paired": by_suite_paired,
        "by_law_paired": by_law_paired,
    }


def _esc_md(text: str) -> str:
    return str(text).replace("|", "\\|")


def _fmt_num(val: float | None, digits: int = 4) -> str:
    f = _strict_finite_float(val)
    return f"{f:.{digits}f}" if f is not None else "—"


def render_markdown_dashboard(summary: Mapping[str, Any]) -> str:
    """Render naive-reader Markdown dashboard displaying BOTH reference & candidate absolutes & status."""
    status = summary["diagnostic_status"]
    cand = summary["candidate_model"]
    refs = summary["reference_models"]
    thr_pct = summary["regression_threshold"] * 100.0
    flags = summary["flagged_regressions"]
    invalid_reasons = summary["invalid_reasons"]

    lines: list[str] = [
        f"# Historical Prior-Dev Backward-Regression Dashboard — `{status}`",
        "",
        f"- **Diagnostic Status:** **`{status}`**",
        f"- **Generated (UTC):** `{summary['generated_utc']}`",
        f"- **Candidate Preset:** `{_esc_md(cand)}`",
        f"- **Reference Baselines:** {', '.join(f'`{_esc_md(r)}`' for r in refs) or 'None'}",
        f"- **Approved Suites Evaluated (`*_dev` ONLY):** {len(summary['suites'])} (`{', '.join(summary['suites'])}`)",
        f"- **Jobs Accounted:** `{summary['observed_jobs']} / {summary['expected_jobs']}` (errors=`{summary['total_errors']}`, invalid=`{summary['total_invalid']}`)",
        f"- **Verified Sealed Jobs Executed:** **`{summary['security'].get('verified_sealed_jobs_executed', 'UNVERIFIED')}`** (hard-blocked `{summary['security'].get('retired_sealed_blocked_count', 0)}` retired suites)",
        f"- **Pre-Registered Review Thresholds:** relative error increase `>{thr_pct:.1f}%`; rate drop `>{thr_pct:.1f} pp`; calibration slope-error increase `>{summary['regression_threshold']:.3f}` (boundary eps `{summary['boundary_eps']}`)",
        "",
    ]

    if status == "INVALID_OR_INCOMPLETE":
        lines.extend(
            [
                f"> **❌ INVALID OR INCOMPLETE DIAGNOSTIC (DO NOT PROCEED TO UNSEAL):** Missing, errored, nonfinite, or non-comparable evidence prevented a valid historical regression review.",
                "",
                "### Blocking Validity Failures",
                "",
            ]
        )
        for reason in invalid_reasons:
            lines.append(f"- `{_esc_md(reason)}`")
        lines.append("")
    elif status == "REVIEW_REQUIRED":
        lines.extend(
            [
                f"> **⚠️ HUMAN REVIEW REQUIRED:** Complete valid evidence detected **`{len(flags)}`** paired common-support regression(s) exceeding pre-registered review thresholds. Record explicit human disposition before approving pre-freeze unsealing.",
                "",
                "## Flagged Regressions (>Threshold)",
                "",
                "| Scope | Metric | Reference | Common n | Ref Value | Cand Value | Paired Delta |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for fl in flags:
            lines.append(
                f"| `{_esc_md(fl['scope'])}` | {_esc_md(fl['label'])} | `{_esc_md(fl['reference'])}` | "
                f"{fl['n_common']} | {_fmt_num(fl['reference_val'])} | {_fmt_num(fl['candidate_val'])} | "
                f"**{_esc_md(fl['formatted'])}** |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                f"> **COMPLETE_NO_FLAGS:** Complete valid paired common-support evidence across all `{len(summary['suites'])}` approved prior-round development suites with `0` regressions exceeding pre-registered thresholds.",
                "",
            ]
        )

    lines.extend(["## Paired Common-Support Suite Summary", ""])
    for ref in refs:
        lines.extend(
            [
                f"### `{_esc_md(cand)}` vs `{_esc_md(ref)}` (Paired Common-Support Draws)",
                "",
                "| Suite | Common Draws (Laws) | Cand Rel | Ref Rel | ATE MAE Ref / Cand (↓) | Δ ATE | PEHE Ref / Cand (↓) | Δ PEHE | Arm RMSE Ref / Cand (↓) | Δ Arm RMSE | 95% Cov Ref / Cand (↑) | Δ Cov |",
                "|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|",
            ]
        )
        for sname in summary["suites"]:
            comp = summary["by_suite_paired"][sname][ref]
            m = comp["metrics"]
            cc = comp["candidate_coverage"]
            rc = comp["reference_coverage"]
            ate = m["ate_mae_norm"]
            pehe = m["pehe_norm"]
            arm = m["arm_rmse_norm"]
            cov = m["cov95_pop_ate"]
            pehe_n_note = f" (n={pehe['n_common']})" if pehe["n_common"] != comp["n_common_ate_released"] else ""
            lines.append(
                f"| `{_esc_md(sname)}` | {comp['n_common_ate_released']} ({comp['n_common_laws_ate_released']}) | "
                f"{cc['n_released']}/{cc['n_jobs']} | {rc['n_released']}/{rc['n_jobs']} | "
                f"{_fmt_num(ate['reference'])} / {_fmt_num(ate['candidate'])} | {_esc_md(ate['formatted'])} | "
                f"{_fmt_num(pehe['reference'])} / {_fmt_num(pehe['candidate'])}{pehe_n_note} | {_esc_md(pehe['formatted'])} | "
                f"{_fmt_num(arm['reference'])} / {_fmt_num(arm['candidate'])} | {_esc_md(arm['formatted'])} | "
                f"{_fmt_num(cov['reference'], 3)} / {_fmt_num(cov['candidate'], 3)} | {_esc_md(cov['formatted'])} |"
            )
        lines.append("")

    lines.extend(["## Explicitly Excluded Historical Rounds", ""])
    for k, reason in summary["excluded_historical_rounds"].items():
        lines.append(f"- **`{_esc_md(k)}`:** {_esc_md(reason)}")
    lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _load_authoritative_registry_strict(reg_path: Path) -> dict[str, Any]:
    """AUD-WF-C2-P1-02: Load single-pass registry strictly; NEVER overwrite a corrupt/unreadable ledger."""
    if not reg_path.exists():
        return {"schema_version": "prior_dev_auth_registry_v1", "runs": []}
    if not reg_path.is_file():
        raise RuntimeError(f"Authoritative registry path is not a regular file: {reg_path}")
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Unreadable or corrupted authoritative registry {reg_path} (refusing to overwrite): "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise RuntimeError(
            f"Malformed authoritative registry {reg_path} (expected JSON object with 'runs' list; refusing to overwrite)"
        )
    return data


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _select_suites(
    *,
    suites_arg: str,
    exclude_arg: str,
    round_num: int | None,
    mode: str,
    retired_suites: frozenset[str],
) -> tuple[list[ApprovedDevSuiteSpec], list[str], list[str]]:
    """Resolve and validate approved dev suites cleanly; reject duplicates, unknowns, or sealed names."""
    excluded_raw = [s.strip() for s in exclude_arg.split(",") if s.strip()]
    if len(excluded_raw) != len(set(excluded_raw)):
        raise ValueError(f"Duplicate entries in --exclude-suites: {excluded_raw}")
    for ex in excluded_raw:
        if ex not in MANIFEST_BY_NAME:
            raise ValueError(f"Unknown suite in --exclude-suites: {ex!r}; known: {sorted(MANIFEST_BY_NAME)}")

    excluded = set(excluded_raw)
    if round_num is not None:
        active_name = f"adv_r{round_num}_dev"
        if active_name in MANIFEST_BY_NAME:
            excluded.add(active_name)

    if mode == "authoritative":
        if round_num is None:
            raise ValueError("--round <N> is REQUIRED in --mode authoritative (excludes active adv_rN_dev and requires all prior suites)")
        if suites_arg.strip().lower() != "all":
            raise ValueError("--suites must be 'all' in --mode authoritative (partial subsets forbidden)")
        selected = [s for s in APPROVED_DEV_SUITE_MANIFEST if s.round_num < round_num and s.suite_name not in excluded]
        expected_prior = [s.suite_name for s in APPROVED_DEV_SUITE_MANIFEST if s.round_num < round_num]
        if [s.suite_name for s in selected] != expected_prior:
            raise ValueError(
                f"Authoritative mode requires complete prior inventory {expected_prior}, got {[s.suite_name for s in selected]}"
            )
    else:
        if suites_arg.strip().lower() == "all":
            selected = [s for s in APPROVED_DEV_SUITE_MANIFEST if s.suite_name not in excluded]
        else:
            req = [s.strip() for s in suites_arg.split(",") if s.strip()]
            if not req:
                raise ValueError("Empty --suites specification")
            if len(req) != len(set(req)):
                raise ValueError(f"Duplicate suites in --suites: {req}")
            selected = []
            for sname in req:
                assert_suite_allowed(sname, retired_suites)
                if sname not in MANIFEST_BY_NAME:
                    raise ValueError(f"Unapproved or unknown dev suite {sname!r}; approved: {list(MANIFEST_BY_NAME)}")
                if sname not in excluded:
                    selected.append(MANIFEST_BY_NAME[sname])

    for spec in selected:
        assert_suite_allowed(spec.suite_name, retired_suites, loader_function=spec.loader_function)

    return selected, sorted(excluded), sorted(retired_suites)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only prior-round *_dev backward-regression diagnostic evaluator (static reviewed dev manifest; hard-blocks ALL sealed suites)."
    )
    parser.add_argument("--repo", type=Path, default=None, help="Repository root (default: auto-detected)")
    parser.add_argument("--mode", choices=("diagnostic", "authoritative"), default="diagnostic", help="authoritative enforces M3 freeze, CPU-only, 3-model roster, full prior inventory, and single-pass registry")
    parser.add_argument("--round", type=int, default=None, help="Active round number (e.g. 10 -> evaluates strictly prior suites < 10)")
    parser.add_argument("--list-suites", action="store_true", help="List static reviewed dev-only manifest and exit")
    parser.add_argument("--suites", type=str, default="all", help="'all' or comma-separated approved *_dev suite names")
    parser.add_argument("--exclude-suites", type=str, default="", help="Optional comma-separated approved *_dev suites to exclude")
    parser.add_argument("--models", type=str, default="V35_BASE,round9_unified,round10_unified", help="Comma-separated distinct estimator presets (default: 3-model M3 roster)")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate preset (default: last entry in --models)")
    parser.add_argument("--max-draws", type=int, default=None, help="Optional draw cap per law (forbidden in --mode authoritative)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent study workers")
    parser.add_argument("--n-fold-jobs", type=int, default=1, help="Outer-fold parallelism per study (default: 1; single-axis rule)")
    parser.add_argument("--neural-device", choices=("cpu", "cuda"), default="cpu", help="TinyOncBERT device (forced 'cpu' in authoritative mode)")
    parser.add_argument("--seed", type=int, default=0, help="Estimator random seed (default: 0)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Fresh output directory for immutable archive")
    parser.add_argument("--resume", action="store_true", help="Explicitly resume an existing archive ONLY when full provenance matches")
    parser.add_argument("--regression-threshold", type=float, default=0.05, help="Pre-registered review threshold (default: 0.05)")
    parser.add_argument("--fail-on-review", action="store_true", help="Exit 3 when diagnostic_status == REVIEW_REQUIRED")
    parser.add_argument("--registry-path", type=Path, default=None, help="Optional path for authoritative single-pass ledger")
    parser.add_argument("--reauthorize-reason", type=str, default="", help="Explicit reason if re-running authoritative pass on identical freeze")
    parser.add_argument("--json", action="store_true", help="Emit JSON output (for --list-suites)")
    args = parser.parse_args(argv)

    repo = (args.repo or _default_repo_root()).resolve()
    retired_suites = load_retired_sealed_suites(repo)

    try:
        selected, excluded, retired_list = _select_suites(
            suites_arg=args.suites,
            exclude_arg=args.exclude_suites,
            round_num=args.round,
            mode=args.mode,
            retired_suites=retired_suites,
        )
    except SealedSuiteSecurityError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.list_suites:
        # Verify on-disk source SHA-256 for every listed dev suite (read-only, zero imports!).
        suite_rows = []
        hash_mismatches = []
        for s in selected:
            src = repo / s.source_file
            actual_sha = _sha256_file(src) if src.is_file() else None
            sha_ok = actual_sha == s.expected_source_sha256
            if not sha_ok:
                hash_mismatches.append(s.suite_name)
            row = asdict(s)
            row["law_count"] = len(s.expected_law_ids)
            row["source_sha256_verified"] = sha_ok
            suite_rows.append(row)

        listing = {
            "manifest_version": MANIFEST_VERSION,
            "repo": str(repo),
            "round_filter": args.round,
            "sealed_suites_permitted": 0,
            "retired_sealed_suites_blocked": retired_list,
            "excluded_dev_suites": excluded,
            "excluded_historical_rounds": EXCLUDED_HISTORICAL_ROUNDS,
            "approved_dev_suites_count": len(suite_rows),
            "total_pinned_laws": sum(r["law_count"] for r in suite_rows),
            "source_hash_mismatches": hash_mismatches,
            "suites": suite_rows,
        }
        if args.json:
            print(json.dumps(listing, indent=2))
        else:
            print(f"Approved Prior-Dev Manifest ({MANIFEST_VERSION}) — {repo}")
            print("-" * 86)
            print(
                f"SECURITY FIREWALL: 0 sealed suites permitted | "
                f"{len(retired_list)} retired sealed suites hard-blocked"
            )
            if excluded:
                print(f"Excluded *_dev suites: {', '.join(excluded)}")
            print("-" * 86)
            print(f"{'Suite':<16} {'Rnd':>3} {'Laws':>5} {'Draws':>6} {'SHA':<4}  {'Loader Function'}")
            for r in suite_rows:
                print(
                    f"{r['suite_name']:<16} {r['round_num']:>3} {r['law_count']:>5} "
                    f"{r['default_draws']:>6} {'OK' if r['source_sha256_verified'] else 'FAIL':<4}  {r['loader_function']}"
                )
            print("-" * 86)
            print(
                f"TOTAL: {len(suite_rows)} approved *_dev suites | "
                f"{listing['total_pinned_laws']} pinned laws | 0 sealed suites"
            )
            print("Excluded historical rounds: " + ", ".join(sorted(EXCLUDED_HISTORICAL_ROUNDS)))
        return 1 if hash_mismatches else 0

    # Execution preflight checks
    if not selected:
        print("ERROR: Empty suite selection — cannot produce a valid diagnostic.", file=sys.stderr)
        return 1
    if args.out_dir is None:
        print("ERROR: --out-dir is required for execution (or pass --list-suites).", file=sys.stderr)
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(models) != len(set(models)):
        print(f"ERROR: Duplicate models in --models: {models}", file=sys.stderr)
        return 1
    if len(models) < 2:
        print("ERROR: --models must include at least 1 reference model and 1 candidate model.", file=sys.stderr)
        return 1
    candidate_model = args.candidate.strip() if args.candidate else models[-1]
    if candidate_model not in models:
        print(f"ERROR: --candidate {candidate_model!r} must be listed in --models ({models}).", file=sys.stderr)
        return 1
    reference_models = [m for m in models if m != candidate_model]

    if args.workers > 1 and args.n_fold_jobs > 1:
        print("ERROR: Single-axis parallelism rule violated: do not combine --workers > 1 with --n-fold-jobs > 1.", file=sys.stderr)
        return 1

    if not math.isfinite(float(args.regression_threshold)) or float(args.regression_threshold) <= 0.0:
        print(f"ERROR: --regression-threshold must be finite and > 0, got {args.regression_threshold!r}.", file=sys.stderr)
        return 1

    git_id = _git_identity(repo)
    if args.mode == "authoritative":
        if abs(float(args.regression_threshold) - AUTHORITATIVE_REGRESSION_THRESHOLD) > BOUNDARY_EPS:
            print(
                f"ERROR: --mode authoritative locks --regression-threshold to "
                f"{AUTHORITATIVE_REGRESSION_THRESHOLD} (refusing override {args.regression_threshold!r}).",
                file=sys.stderr,
            )
            return 1
        if int(args.n_fold_jobs) != 1:
            print(
                f"ERROR: --mode authoritative requires --n-fold-jobs 1 (got {args.n_fold_jobs}).",
                file=sys.stderr,
            )
            return 1
        if args.neural_device != "cpu":
            print("ERROR: --mode authoritative requires CPU-only execution (--neural-device cpu).", file=sys.stderr)
            return 1
        if args.max_draws is not None:
            print("ERROR: --max-draws truncation is forbidden in --mode authoritative.", file=sys.stderr)
            return 1
        if len(models) != 3 or len(reference_models) != 2:
            print(
                "ERROR: --mode authoritative requires exact 3-model roster (2 reference baselines + 1 candidate, "
                "e.g. V35_BASE,round9_unified,round10_unified).",
                file=sys.stderr,
            )
            return 1
        if candidate_model.lower() in ("v35_base", "base", "default"):
            print(
                f"ERROR: --mode authoritative refuses V35_BASE alias as --candidate ({candidate_model!r}).",
                file=sys.stderr,
            )
            return 1
        if git_id["git_dirty_bytes"] != 0:
            print(f"ERROR: --mode authoritative requires a spotless repo (dirty_bytes={git_id['git_dirty_bytes']}).", file=sys.stderr)
            return 1

    if args.neural_device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Verify source SHA-256 of EVERY selected dev benchmark module BEFORE importing!
    for spec in selected:
        src_path = repo / spec.source_file
        if not src_path.is_file():
            print(f"ERROR: Missing approved dev module {spec.source_file}", file=sys.stderr)
            return 1
        actual_sha = _sha256_file(src_path)
        if actual_sha != spec.expected_source_sha256:
            print(
                f"ERROR: Source SHA-256 mismatch on {spec.source_file}: "
                f"actual={actual_sha} expected={spec.expected_source_sha256}",
                file=sys.stderr,
            )
            return 1

    out_dir = args.out_dir.resolve()
    manifest_path = out_dir / "run_manifest.json"
    summary_json_path = out_dir / "summary.json"
    summary_md_path = out_dir / "summary.md"

    if out_dir.exists() and not args.resume:
        print(
            f"ERROR: Archive directory {out_dir} already exists; refusing to overwrite existing evidence. "
            f"Use a fresh --out-dir or pass --resume to continue an identical manifest.",
            file=sys.stderr,
        )
        return 1
    if summary_json_path.exists() ^ summary_md_path.exists():
        print(
            f"ERROR: Interrupted partial summary publication detected in {out_dir} "
            f"(summary.json={summary_json_path.exists()}, summary.md={summary_md_path.exists()}); "
            f"refusing to resume or overwrite partial archive.",
            file=sys.stderr,
        )
        return 1
    if summary_json_path.exists() and summary_md_path.exists():
        print(
            f"ERROR: Published summary already exists in {out_dir}; archives are immutable.",
            file=sys.stderr,
        )
        return 1

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    # Authenticate every requested model preset & its canonical config SHA-256 before running.
    model_config_shas: dict[str, str] = {}
    for m in models:
        try:
            _, cfg_sha = _build_estimator_and_config_sha(
                m, n_fold_jobs=args.n_fold_jobs, neural_device=args.neural_device
            )
            model_config_shas[m] = cfg_sha
        except Exception as exc:
            print(f"ERROR: Failed constructing model preset {m!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    if args.mode == "authoritative" and len(set(model_config_shas.values())) != len(models):
        print(
            f"ERROR: --mode authoritative requires 3 distinct canonical model configs, "
            f"but duplicate config SHA-256 detected: {model_config_shas}",
            file=sys.stderr,
        )
        return 1

    # Single-pass authoritative anti-overfitting registry check (AUD-WF-P1-03 / C2-P1-02):
    # Strictly parse on BOTH fresh and --resume runs; NEVER silently overwrite a corrupt registry!
    reg_path = args.registry_path.resolve() if args.registry_path else (out_dir.parent / ".prior_dev_authoritative_registry.json")
    auth_key = f"r{args.round}|{git_id['git_head']}|{git_id['oci_tree_sha1']}|{candidate_model}|{model_config_shas[candidate_model]}"
    attempt_id: str | None = None
    if args.mode == "authoritative":
        try:
            reg_data = _load_authoritative_registry_strict(reg_path)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        prior_hits = [e for e in reg_data.get("runs", []) if e.get("auth_key") == auth_key]
        if args.resume:
            matching_out = [e for e in prior_hits if e.get("out_dir") == str(out_dir)]
            if not matching_out:
                print(
                    f"ERROR: --resume in --mode authoritative requires a prior in-progress registry entry "
                    f"for {auth_key} at {out_dir} in {reg_path}.",
                    file=sys.stderr,
                )
                return 1
            if any(e.get("status", "completed") == "completed" for e in matching_out):
                print(
                    f"ERROR: Authoritative prior-dev pass for {auth_key} at {out_dir} is ALREADY completed.",
                    file=sys.stderr,
                )
                return 1
            attempt_id = str(matching_out[-1].get("attempt_id") or "")
        else:
            if prior_hits and not args.reauthorize_reason.strip():
                print(
                    f"ERROR: Authoritative prior-dev pass ALREADY registered for {auth_key} "
                    f"(status={prior_hits[-1].get('status', 'completed')}, out_dir={prior_hits[-1].get('out_dir')}). "
                    f"Single-pass anti-overfitting lock active; supply --reauthorize-reason ONLY under explicit human re-authorization.",
                    file=sys.stderr,
                )
                return 1

    # Enumerate concrete job manifest strictly from approved dev specs.
    jobs_dir = out_dir / "jobs"
    job_specs: list[dict[str, Any]] = []
    expected_job_keys: list[str] = []
    expected_job_identities: list[tuple[str, str, int, str, str]] = []

    for spec in selected:
        n_draws = min(spec.default_draws, args.max_draws) if args.max_draws is not None else spec.default_draws
        draws = tuple(range(max(1, n_draws)))
        for law_idx, law_id in enumerate(spec.expected_law_ids):
            for draw_idx in draws:
                for model in models:
                    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
                    jkey = f"{spec.suite_name}__{law_id}__d{draw_idx}__{safe_model}"
                    expected_job_keys.append(jkey)
                    expected_job_identities.append((spec.suite_name, law_id, int(draw_idx), "factual", model))
                    job_prov = {
                        "git_head": git_id["git_head"],
                        "oci_tree_sha1": git_id["oci_tree_sha1"],
                        "suite_name": spec.suite_name,
                        "source_sha256": spec.expected_source_sha256,
                        "loader_function": spec.loader_function,
                        "law_id": law_id,
                        "draw_idx": int(draw_idx),
                        "eval_condition": "factual",
                        "model": model,
                        "model_config_sha256": model_config_shas[model],
                        "seed": int(args.seed),
                        "neural_device": args.neural_device,
                        "n_fold_jobs": int(args.n_fold_jobs),
                    }
                    job_specs.append(
                        {
                            "repo": str(repo),
                            "suite_name": spec.suite_name,
                            "module_path": spec.module_path,
                            "loader_function": spec.loader_function,
                            "law_idx": law_idx,
                            "law_id": law_id,
                            "draw_idx": int(draw_idx),
                            "eval_condition": "factual",
                            "model": model,
                            "seed": int(args.seed),
                            "n_fold_jobs": int(args.n_fold_jobs),
                            "neural_device": args.neural_device,
                            "retired_suites": retired_list,
                            "resume": bool(args.resume),
                            "job_provenance": job_prov,
                            "job_file": str(jobs_dir / f"{jkey}.json"),
                        }
                    )

    run_manifest = {
        "manifest_version": MANIFEST_VERSION,
        "mode": args.mode,
        "round": args.round,
        "repo": str(repo),
        "git_head": git_id["git_head"],
        "oci_tree_sha1": git_id["oci_tree_sha1"],
        "suites": {s.suite_name: s.expected_source_sha256 for s in selected},
        "models": models,
        "candidate_model": candidate_model,
        "model_config_sha256s": model_config_shas,
        "seed": int(args.seed),
        "neural_device": args.neural_device,
        "n_fold_jobs": int(args.n_fold_jobs),
        "regression_threshold": float(args.regression_threshold),
        "expected_job_keys": expected_job_keys,
    }

    if args.resume:
        if not manifest_path.is_file():
            print(f"ERROR: --resume requested but {manifest_path} is missing.", file=sys.stderr)
            return 1
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"ERROR: Corrupted run_manifest.json in {out_dir}: {exc}", file=sys.stderr)
            return 1
        if existing_manifest != run_manifest:
            print(
                "ERROR: --resume rejected because requested run identity/manifest does not match "
                "immutable run_manifest.json in target archive.",
                file=sys.stderr,
            )
            return 1
    else:
        jobs_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(manifest_path, run_manifest)
        # Register authoritative pass BEFORE executing any job (closes interrupted-attempt peeking!).
        if args.mode == "authoritative":
            try:
                reg_obj = _load_authoritative_registry_strict(reg_path)
            except RuntimeError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            attempt_id = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}"
            reg_obj["runs"].append(
                {
                    "attempt_id": attempt_id,
                    "auth_key": auth_key,
                    "status": "in_progress",
                    "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "out_dir": str(out_dir),
                    "reauthorize_reason": args.reauthorize_reason.strip() or None,
                }
            )
            _write_json_atomic(reg_path, reg_obj)

    # Execute jobs
    n_workers = max(1, int(args.workers))
    records: list[dict[str, Any]] = []
    if n_workers == 1:
        for job in job_specs:
            records.append(_run_single_job(job))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futs = [pool.submit(_run_single_job, job) for job in job_specs]
            for fut in as_completed(futs):
                records.append(fut.result())

    # Runtime sealed-isolation accounting across BOTH parent AND all spawned worker processes!
    sealed_mods_parent = _detect_sealed_modules_in_process()
    sealed_mods_workers = sorted(
        {
            str(m)
            for r in records
            for m in (r.get("worker_sealed_modules_imported") or [])
            if isinstance(m, str) and m.strip()
        }
    )
    sealed_mods_all = sorted(set(sealed_mods_parent) | set(sealed_mods_workers))
    selected_suite_names = [s.suite_name for s in selected]
    executed_suites = sorted({str(r.get("suite_name")) for r in records})
    unapproved_executed = sorted(set(executed_suites) - set(selected_suite_names))
    sealed_jobs_executed = sum(
        1
        for r in records
        if any(tok in str(r.get("suite_name", "")).lower() for tok in FORBIDDEN_SUITE_TOKENS)
        or str(r.get("suite_name", "")) in retired_suites
    )

    security_audit = {
        "verified_sealed_jobs_executed": sealed_jobs_executed,
        "sealed_modules_imported": sealed_mods_all,
        "sealed_modules_imported_in_parent": sealed_mods_parent,
        "sealed_modules_imported_in_workers": sealed_mods_workers,
        "unapproved_suites_executed": unapproved_executed,
        "retired_sealed_blocked_count": len(retired_list),
        "all_source_sha256_verified": True,
    }
    provenance = {
        "repo": str(repo),
        "mode": args.mode,
        "round": args.round,
        "git_head": git_id["git_head"],
        "oci_tree_sha1": git_id["oci_tree_sha1"],
        "git_dirty_bytes": git_id["git_dirty_bytes"],
        "model_config_sha256s": model_config_shas,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "seed": int(args.seed),
        "neural_device": args.neural_device,
        "workers": n_workers,
        "n_fold_jobs": int(args.n_fold_jobs),
        "effective_env": {k: os.environ.get(k) for k in sorted(_PINNED_ENV_VARS)},
    }

    summary = aggregate_diagnostic_results(
        records,
        suites=selected_suite_names,
        models=models,
        candidate_model=candidate_model,
        reference_models=reference_models,
        expected_job_count=len(job_specs),
        threshold=float(args.regression_threshold),
        security_audit=security_audit,
        provenance=provenance,
        expected_job_identities=expected_job_identities,
    )

    # Atomic summary publication: stage BOTH temp files completely before replacing either.
    md_text = render_markdown_dashboard(summary)
    tmp_md = summary_md_path.with_suffix(".md.tmp")
    tmp_json = summary_json_path.with_suffix(".json.tmp")
    tmp_md.write_text(md_text, encoding="utf-8")
    tmp_json.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp_md.replace(summary_md_path)
    tmp_json.replace(summary_json_path)

    # Update authoritative pass in single-pass registry strictly (never clobbering a corrupt file).
    if args.mode == "authoritative":
        try:
            reg_obj = _load_authoritative_registry_strict(reg_path)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        updated = False
        for entry in reversed(reg_obj["runs"]):
            if (
                entry.get("auth_key") == auth_key
                and entry.get("out_dir") == str(out_dir)
                and (not attempt_id or entry.get("attempt_id") == attempt_id)
                and entry.get("status") == "in_progress"
            ):
                entry["status"] = "completed"
                entry["completed_utc"] = summary["generated_utc"]
                entry["diagnostic_status"] = summary["diagnostic_status"]
                entry["summary_sha256"] = _sha256_file(summary_json_path)
                updated = True
                break
        if not updated:
            reg_obj["runs"].append(
                {
                    "attempt_id": attempt_id,
                    "auth_key": auth_key,
                    "status": "completed",
                    "completed_utc": summary["generated_utc"],
                    "out_dir": str(out_dir),
                    "diagnostic_status": summary["diagnostic_status"],
                    "summary_sha256": _sha256_file(summary_json_path),
                    "reauthorize_reason": args.reauthorize_reason.strip() or None,
                }
            )
        _write_json_atomic(reg_path, reg_obj)

    status = summary["diagnostic_status"]
    print(
        f"Prior-Dev Diagnostic [{status}]: {summary_json_path} "
        f"(flags={summary['flagged_regressions_count']}, errors={summary['total_errors']}, invalid={summary['total_invalid']})"
    )
    if status == "INVALID_OR_INCOMPLETE":
        return 1
    if status == "REVIEW_REQUIRED" and args.fail_on_review:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
