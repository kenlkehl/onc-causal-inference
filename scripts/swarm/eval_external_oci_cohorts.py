"""Tier 3 External Visible OCI Longitudinal & Multimodal Cohort Validation Harness.

Evaluates causal pipelines on pre-existing, genuinely external visible OCI
evaluation corpora (zero overlap with swarm_bench_v1 Tier 1 or Tier 2 synthetic
generators), scoring ALL THREE targets (ATE, ITE/CATE, arm-specific calibration
+ coherence) with the exact ``benchmarks.swarm_bench_v1.metrics`` functions.

CRITICAL BLINDING & ANTI-CHEATING GUARANTEES
--------------------------------------------
1. NEVER opens, lists, reads, or touches ``/data1/ken/pcori_dev/fm_heldout/``
   or any sealed test tier (``test_iid``, ``test_shift``, ``tier2_locked``).
2. Strict two-stage separation:
   - Stage 1 (``load_factual_study``) uses PyArrow column projection / separate
     input-only files so ZERO oracle columns (``true_*``, ``oracle_*``) are ever
     loaded into memory before all estimator predictions are generated,
     validated, and SHA-256 frozen.
   - Stage 2 (``load_oracle_truth``) loads post-hoc oracle ground truth ONLY
     after every prediction is frozen and its SHA-256 digest is locked, then
     verifies prediction immutability before scoring.
3. Context-only structured encoding for multimodal cohorts (``TabularPreprocessor``
   fitted strictly on context rows only, zero query-batch leakage).
4. Strictly read-only on external corpora; never modifies ``benchmarks/``.

CLI usage (CPU-only, single-threaded BLAS):
    PYTHONPATH=/data1/ken/pcori_dev/onc-causal-inference-swarm-lab \\
    PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES= \\
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    ~/thisenv/bin/python scripts/swarm/eval_external_oci_cohorts.py \\
        --profile standard \\
        --methods arm_mean crossfit_dr_ridge \\
        --estimators oci.swarm_pipeline.engine_nonlinear:NonlinearAdaptiveCausalPipeline \\
                     oci.swarm_pipeline.engine_semiparam:SemiparametricCausalPipeline \\
                     oci.swarm_pipeline.unified:UnifiedCausalPipeline \\
        --json-out /tmp/tier3_external_oci_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from benchmarks.swarm_bench_v1.baselines import BASELINE_REGISTRY, get_baseline
from benchmarks.swarm_bench_v1.metrics import aggregate_results, score_prediction
from benchmarks.swarm_bench_v1.oracles import exact_eif_ate_bounds
from benchmarks.swarm_bench_v1.runner import format_markdown_report
from benchmarks.swarm_bench_v1.schema import (
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    ModalityType,
    OracleTruth,
    OutcomeType,
    PatientHistory,
    PatientNote,
)
from oci.longitudinal.note_types import classify_note_title, note_title
from oci.swarm_pipeline.schema import PatientEncounter
from oci.tabular_pfn.preprocessing import TabularPreprocessor

SWARM_REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_OCI_ARTIFACTS = Path("/data1/ken/pcori_dev/onc-causal-inference/artifacts")
EXAMPLE_DATASETS_ROOT = SWARM_REPO_ROOT / "synthetic_data" / "example_synthetic_datasets"

SourceKind = Literal[
    "llm_eval",
    "llm_complex",
    "example_multimodal",
    "heldout_val",
    "continuous_val",
    "rmst_val",
]

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "fm_heldout",
    "test_iid",
    "test_shift",
    "tier2_locked",
    "tier2b_locked",
)

FORBIDDEN_FACTUAL_COL_PREFIXES: tuple[str, ...] = (
    "true_",
    "oracle_",
    "latent_",
    "ground_truth",
)

_VITAL_KEYS: tuple[str, ...] = (
    "weight_kg",
    "temperature_c",
    "systolic_mmhg",
    "diastolic_mmhg",
    "pulse_bpm",
    "respirations_per_min",
    "spo2_pct",
)

_HISTORY_FEEDS = ("notes", "labs", "vitals", "pros", "encounters")
_TIME_FIELDS = {"day_from_index", "available_day_from_index", "delta_years"}
_CODE_SYSTEMS = {"icd10cm", "cpt"}
# Projecting a parent list with PyArrow also reads *all* its children. Check
# these names against the footer before reading any history values.
_RECORD_FIELDS = {
    "encounters": _TIME_FIELDS | {"setting", *_CODE_SYSTEMS},
    "notes": _TIME_FIELDS | {"text", "note_type", "event_type", "title", "note_title"},
    "labs": _TIME_FIELDS | {"panel", "results"},
    "results": {"component", "unit", "value"},
    "vitals": _TIME_FIELDS | set(_VITAL_KEYS),
    "pros": _TIME_FIELDS | {"instrument", "recall_days", "responses"},
    "responses": {"symptom", "attribute", "score"},
}

# Tail clipping ONLY for EIF variance denominator when external unclipped logistic
# generators draw rare extreme logit tails (raw prop_q is preserved untouched).
EIF_PROP_CLIP = (0.01, 0.99)


def assert_safe_visible_path(path: Path) -> Path:
    """Refuse any path touching sealed or locked roots."""
    raw_str = str(path).lower()
    res_str = str(path.resolve()).lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in raw_str or token in res_str:
            raise RuntimeError(f"Blinding violation: forbidden path token {token!r} in {path}")
    return path


def _assert_no_oracle_columns(cols: Sequence[str], context: str) -> None:
    bad = [
        c
        for c in cols
        if any(str(c).lower().startswith(pref) for pref in FORBIDDEN_FACTUAL_COL_PREFIXES)
    ]
    if bad:
        raise RuntimeError(f"Blinding violation in {context}: oracle columns requested {bad}")


@dataclass(frozen=True)
class ExternalCohortSpec:
    """Descriptor for one pre-existing visible external OCI cohort."""

    study_id: str
    source: SourceKind
    regime: str
    outcome_type: OutcomeType
    modality: ModalityType
    n_ctx: int
    n_q: int
    path: Path
    description: str
    extra: Mapping[str, Any] = field(default_factory=dict)


def get_external_cohort_specs(
    profile: str = "standard",
    *,
    n_ctx_val: int = 800,
    artifacts_root: Path = MAIN_OCI_ARTIFACTS,
    examples_root: Path = EXAMPLE_DATASETS_ROOT,
) -> list[ExternalCohortSpec]:
    """Return curated visible external OCI cohort specs for 'quick' or 'standard' profile."""
    assert_safe_visible_path(artifacts_root)
    assert_safe_visible_path(examples_root)

    all_specs: list[ExternalCohortSpec] = [
        # --- Source 1: Full-LLM Longitudinal Multi-Modal Oncology (4 binary cohorts) ---
        ExternalCohortSpec(
            study_id="oci_llm_bladder_q01_v005",
            source="llm_eval",
            regime="T3_llm_longitudinal_bin",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root / "llm_eval_cohorts" / "bladder_q01_v005" / "dataset.parquet",
            description="Bladder Full-LLM 5-mod EHR (neg ATE, RCT, rare treated risk)",
            extra={"split_seed": 3101},
        ),
        ExternalCohortSpec(
            study_id="oci_llm_cervix_q04_v029",
            source="llm_eval",
            regime="T3_llm_longitudinal_bin",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root / "llm_eval_cohorts" / "cervix_q04_v029" / "dataset.parquet",
            description="Cervix Full-LLM 5-mod EHR (near-zero ATE, strong bidirectional het, obs)",
            extra={"split_seed": 3102},
        ),
        ExternalCohortSpec(
            study_id="oci_llm_myeloma_q03_v049",
            source="llm_eval",
            regime="T3_llm_longitudinal_bin",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root / "llm_eval_cohorts" / "myeloma_q03_v049" / "dataset.parquet",
            description="Myeloma Full-LLM 5-mod EHR (neg ATE, mild het, moderate obs)",
            extra={"split_seed": 3103},
        ),
        ExternalCohortSpec(
            study_id="oci_llm_glioma_q05_v030",
            source="llm_eval",
            regime="T3_llm_longitudinal_bin",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root / "llm_eval_cohorts" / "glioma_q05_v030" / "dataset.parquet",
            description="Glioma Full-LLM 5-mod EHR (pos ATE, mild het, obs)",
            extra={"split_seed": 3104},
        ),
        # --- Source 2: Complex Non-Additive Full-LLM Longitudinal (4 binary cohorts) ---
        ExternalCohortSpec(
            study_id="oci_complex_epistatic_bladder",
            source="llm_complex",
            regime="T3_llm_complex_epistatic",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root
            / "llm_eval_cohorts_complex"
            / "epistatic_s8"
            / "bladder_q03_v027"
            / "dataset.parquet",
            description="Bladder Full-LLM complex epistatic_s8 5-mod EHR",
            extra={"split_seed": 3201},
        ),
        ExternalCohortSpec(
            study_id="oci_complex_nonparam_breast",
            source="llm_complex",
            regime="T3_llm_complex_nonparam",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root
            / "llm_eval_cohorts_complex"
            / "nonparametric_s10"
            / "breast_q02_v047"
            / "dataset.parquet",
            description="Breast Full-LLM complex nonparametric_s10 5-mod EHR",
            extra={"split_seed": 3202},
        ),
        ExternalCohortSpec(
            study_id="oci_complex_dense_liver",
            source="llm_complex",
            regime="T3_llm_complex_dense",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root
            / "llm_eval_cohorts_complex"
            / "dense_50_50"
            / "liver_q05_v050"
            / "dataset.parquet",
            description="Liver Full-LLM complex dense_50_50 5-mod EHR",
            extra={"split_seed": 3203},
        ),
        ExternalCohortSpec(
            study_id="oci_complex_composite_bladder",
            source="llm_complex",
            regime="T3_llm_complex_composite",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=800,
            n_q=200,
            path=artifacts_root
            / "llm_eval_cohorts_complex"
            / "composite_var_width"
            / "bladder_q05_v036"
            / "dataset.parquet",
            description="Bladder Full-LLM complex composite_var_width 5-mod EHR",
            extra={"split_seed": 3204},
        ),
        # --- Source 3: Multimodal Notes + Imperfect Extracted Structured Covariates (2 binary) ---
        ExternalCohortSpec(
            study_id="oci_mm_nsclc_5c5m",
            source="example_multimodal",
            regime="T3_multimodal_notes_plus_extracted",
            outcome_type="binary",
            modality="multimodal",
            n_ctx=800,
            n_q=200,
            path=examples_root
            / "five_confounders_five_effect_modifiers_nsclc_with_structured"
            / "dataset_with_extraction.parquet",
            description="NSCLC 5c5m multi-note narrative + 10 imperfect LLM-extracted covariates",
            extra={"split_seed": 3301, "note_separator": "\n\n<new_note>\n\n"},
        ),
        ExternalCohortSpec(
            study_id="oci_mm_nsclc_1c1m",
            source="example_multimodal",
            regime="T3_multimodal_notes_plus_extracted",
            outcome_type="binary",
            modality="multimodal",
            n_ctx=800,
            n_q=200,
            path=examples_root
            / "one_confounder_one_effect_modifier_nsclc_with_structured"
            / "dataset_with_extraction.parquet",
            description="NSCLC 1c1m multi-note narrative + 2 imperfect LLM-extracted covariates",
            extra={"split_seed": 3302, "note_separator": "\n\n<new_note>\n\n"},
        ),
        # --- Source 4: Official Visible OCI Rich Validation Corpora (3 binary cohorts) ---
        ExternalCohortSpec(
            study_id="oci_val_long_aml02_null",
            source="heldout_val",
            regime="T3_val_rich_longitudinal_null",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "heldout_2026-12-09" / "validation" / "longitudinal" / "aml_older_02",
            description="AML Older 02 rich 5-mod validation EHR (exact confounded null, d00)",
            extra={"dgp": "d00", "view": "longitudinal"},
        ),
        ExternalCohortSpec(
            study_id="oci_val_long_dlbcl01_pos",
            source="heldout_val",
            regime="T3_val_rich_longitudinal",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "heldout_2026-12-09" / "validation" / "longitudinal" / "dlbcl_01",
            description="DLBCL 01 rich 5-mod validation EHR (pos ATE, d00)",
            extra={"dgp": "d00", "view": "longitudinal"},
        ),
        ExternalCohortSpec(
            study_id="oci_val_notes_hnscc01_neg",
            source="heldout_val",
            regime="T3_val_rich_notes_only",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "heldout_2026-12-09" / "validation" / "notes_only" / "hnscc_01",
            description="HNSCC 01 pure notes-only validation corpus (neg ATE, zero labs/vitals/PROs, d00)",
            extra={"dgp": "d00", "view": "notes_only"},
        ),
        # --- Source 5: External OCI Continuous-Outcome Validation (3 continuous tabular) ---
        ExternalCohortSpec(
            study_id="oci_cont_hetero_pos",
            source="continuous_val",
            regime="T3_continuous_tabular",
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_continuous_validation",
            description="OCI continuous validation 1c4e1a49 (p=8, pos heterogeneous ATE, 8% missing)",
            extra={"program": "1c4e1a495d9ef6d5", "draw": "d00"},
        ),
        ExternalCohortSpec(
            study_id="oci_cont_hetero_neg",
            source="continuous_val",
            regime="T3_continuous_tabular",
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_continuous_validation",
            description="OCI continuous validation 84e25b7d (p=9, neg bidirectional CATE, 7% missing)",
            extra={"program": "84e25b7db402fcae", "draw": "d00"},
        ),
        ExternalCohortSpec(
            study_id="oci_cont_null",
            source="continuous_val",
            regime="T3_continuous_tabular_null",
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_continuous_validation",
            description="OCI continuous validation bf53ca53 (p=11, exact confounded null, y_sd=10.2)",
            extra={"program": "bf53ca53a1a7c26d", "draw": "d00"},
        ),
    ]

    # --- Source 6: External OCI Right-Censored RMST Validation (6 RMST tabular cohorts) ---
    rmst_specs: list[ExternalCohortSpec] = [
        ExternalCohortSpec(
            study_id="oci_rmst_crossing_neg_365",
            source="rmst_val",
            regime="T3_rmst_nonph_crossing",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 03043640/d00 (p=9, 26% miss, H=365d, crossing, admin cens 26%, neg ATE)",
            extra={"program": "030436400067728f", "draw": "d00", "horizon_days": 365.0},
        ),
        ExternalCohortSpec(
            study_id="oci_rmst_weibull_diff_180",
            source="rmst_val",
            regime="T3_rmst_differential_cens",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 03043640/d01 (p=9, 26% miss, H=180d, weibull, diff cens 45%, pos ATE)",
            extra={"program": "030436400067728f", "draw": "d01", "horizon_days": 180.0},
        ),
        ExternalCohortSpec(
            study_id="oci_rmst_interact_diff_365",
            source="rmst_val",
            regime="T3_rmst_interaction",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 37797b51/d00 (p=9, H=365d, weibull interaction, diff cens 50%, pos ATE)",
            extra={"program": "37797b51a66e93b8", "draw": "d00", "horizon_days": 365.0},
        ),
        ExternalCohortSpec(
            study_id="oci_rmst_delayed_indep_365",
            source="rmst_val",
            regime="T3_rmst_delayed_effect",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 bf53ca53/d01 (p=11, H=365d, delayed rare-subgroup, indep cens 45%)",
            extra={"program": "bf53ca53a1a7c26d", "draw": "d01", "horizon_days": 365.0},
        ),
        ExternalCohortSpec(
            study_id="oci_rmst_crossing_cov_730",
            source="rmst_val",
            regime="T3_rmst_nonph_crossing",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 ba46cce2/d02 (p=3, H=730d, crossing, cov-dep cens 33%, neg ATE)",
            extra={"program": "ba46cce2e0aab334", "draw": "d02", "horizon_days": 730.0},
        ),
        ExternalCohortSpec(
            study_id="oci_rmst_null_cov_730",
            source="rmst_val",
            regime="T3_rmst_null",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=int(n_ctx_val),
            n_q=200,
            path=artifacts_root / "round_01_rmst_validation_v2",
            description="OCI RMST v2 48a28052/d01 (p=2, H=730d, waning, cov-dep cens 38%, exact null)",
            extra={"program": "48a28052e40dca90", "draw": "d01", "horizon_days": 730.0},
        ),
    ]

    if profile == "standard":
        return all_specs
    if profile == "rmst_external":
        return rmst_specs
    if profile == "standard_plus_rmst":
        return [*all_specs, *rmst_specs]
    if profile == "quick":
        quick_ids = {
            "oci_llm_cervix_q04_v029",
            "oci_complex_nonparam_breast",
            "oci_mm_nsclc_5c5m",
            "oci_cont_hetero_pos",
        }
        return [s for s in all_specs if s.study_id in quick_ids]
    raise ValueError(
        f"Unknown profile {profile!r}; expected 'quick', 'standard', 'rmst_external', or 'standard_plus_rmst'."
    )


# ---------------------------------------------------------------------------
# Helpers: Deterministic splitting & EHR -> PatientHistory conversion
# ---------------------------------------------------------------------------

def _split_indices(n_total: int, n_ctx: int, n_q: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n_ctx + n_q > n_total:
        raise ValueError(f"Requested n_ctx={n_ctx} + n_q={n_q} > n_total={n_total}")
    perm = np.random.default_rng(int(seed)).permutation(n_total)
    return perm[:n_ctx], perm[n_ctx : n_ctx + n_q]


def _classify_note_type_safe(text: str) -> str:
    try:
        title = note_title(text)
        nt = classify_note_title(title) if title else None
        return str(nt) if nt else "clinical_other"
    except Exception:
        return "clinical_other"


def _check_record_fields(name: str, keys: Sequence[str]) -> None:
    names = set(keys)
    if len(keys) != len(names) or not names <= _RECORD_FIELDS[name]:
        _assert_no_oracle_columns(keys, name)
        raise ValueError(f"Unexpected or duplicate nested field in {name}")


def _check_projected_type(name: str, dtype: pa.DataType) -> None:
    """Reject hidden fields, including timing aliases, before decoding the column."""
    if pa.types.is_null(dtype):
        return  # all-null column, including unobserved encounter feeds
    if name in _RECORD_FIELDS or name in _CODE_SYSTEMS:
        if not (
            pa.types.is_list(dtype)
            or pa.types.is_large_list(dtype)
            or pa.types.is_fixed_size_list(dtype)
        ):
            raise ValueError(f"Expected a list for {name}")
        item = dtype.value_type
        if pa.types.is_null(item):
            return  # a list of null type can encode an observed empty feed
        if name in _CODE_SYSTEMS:
            if pa.types.is_dictionary(item):
                item = item.value_type
            if not (pa.types.is_string(item) or pa.types.is_large_string(item)):
                raise ValueError(f"Expected string codes for {name}")
            return
        if not pa.types.is_struct(item):
            raise ValueError(f"Expected {name} records")
        _check_record_fields(name, [child.name for child in item])
        for child in item:
            _check_projected_type(child.name, child.type)
        return
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if pa.types.is_nested(dtype):
        raise ValueError(f"Expected scalar field {name}")


def _check_projection(schema: pa.Schema, columns: Sequence[str], context: str) -> None:
    _assert_no_oracle_columns(columns, context)
    for name in columns:
        if schema.get_field_index(name) < 0:
            raise ValueError(f"Missing or duplicate {name} column in {context}")
        _check_projected_type(name, schema.field(name).type)


def _records(raw: Any, name: str) -> Iterator[Mapping[str, Any]]:
    if raw is None:
        return
    if type(raw) not in (list, tuple):
        raise ValueError(f"Expected a list of {name} records")
    for item in raw:
        if type(item) is not dict:
            raise ValueError(f"Invalid {name} record")
        _check_record_fields(name, list(item))
        for key, value in item.items():
            if (
                key not in _RECORD_FIELDS
                and key not in _CODE_SYSTEMS
                and isinstance(value, (Mapping, list, tuple))
            ):
                raise ValueError(f"Expected scalar field {name}.{key}")
        yield item


def _time_number(raw: Any, field: str) -> float:
    if isinstance(raw, np.generic) and raw.dtype.kind in "iuf":
        raw = raw.item()
    if type(raw) not in (int, float):  # excludes booleans and numeric strings
        raise ValueError(f"Expected numeric {field}")
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(f"Invalid {field}") from exc
    if not math.isfinite(value) or value != raw:
        raise ValueError(f"Invalid {field}")
    return value


def _timed_events(
    raw: Any, name: str
) -> Iterator[tuple[Mapping[str, Any], float, float | None]]:
    """Validate even empty notes and panels before filtering unavailable measurements."""
    previous = None
    has_gap = out_of_order = False
    for item in _records(raw, name):
        day = _time_number(item.get("day_from_index"), f"{name}.day_from_index")
        if day > 0:
            raise ValueError(f"Post-index day_from_index in {name}")
        available = item.get("available_day_from_index")
        if available is not None:
            available = _time_number(available, f"{name}.available_day_from_index")
            if not day <= available <= 0:
                raise ValueError(f"Invalid available_day_from_index in {name}")
        # OCI delta_years is the gap since the preceding visible event in this feed.
        # Unordered events are fine when the feed declares no such gaps.
        if previous is not None and day < previous:
            out_of_order = True
        gap = item.get("delta_years")
        if gap is not None:
            has_gap = True
            years = _time_number(gap, f"{name}.delta_years")
            if (
                previous is None
                or years < 0
                or not math.isclose(years * 365.25, day - previous, rel_tol=0., abs_tol=1e-4)
            ):
                raise ValueError(f"Invalid delta_years in {name}")
        if has_gap and out_of_order:
            raise ValueError(f"Unordered {name} with delta_years")
        previous = day
        yield item, day, available


def _code_tuple(codes: Any, system: str) -> tuple[str, ...] | None:
    if codes is None:
        return None
    if type(codes) not in (list, tuple):
        raise ValueError(f"Expected a list of {system} codes")
    return tuple(codes)  # PatientEncounter validates every string without coercion.


def _encounters(raw: Any) -> tuple[PatientEncounter, ...] | None:
    if raw is None:
        return None
    return tuple(
        PatientEncounter(
            day=day,
            available_day=available,
            setting=item.get("setting"),
            icd10cm=_code_tuple(item.get("icd10cm"), "icd10cm"),
            cpt=_code_tuple(item.get("cpt"), "cpt"),
        )
        for item, day, available in _timed_events(raw, "encounters")
    )


def _row_to_patient_history(
    notes_raw: Any,
    labs_raw: Any,
    vitals_raw: Any,
    pros_raw: Any,
    encounters_raw: Any = None,
) -> PatientHistory:
    """Convert one OCI 5-modality EHR row into a validated pre-index ``PatientHistory``."""
    notes_out: list[PatientNote] = []
    for item, day, _ in _timed_events(notes_raw, "notes"):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        ntype = item.get("note_type") or item.get("event_type") or _classify_note_type_safe(text)
        notes_out.append(PatientNote(day=day, note_type=str(ntype), text=text))
    notes_out.sort(key=lambda nt: nt.day)

    labs_map: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for panel_ev, day, _ in _timed_events(labs_raw, "labs"):
        for res in _records(panel_ev.get("results"), "results"):
            comp = res.get("component")
            val = res.get("value")
            if comp is None or val is None:
                continue
            fval = float(val)
            if math.isfinite(fval):
                labs_map[str(comp).strip().lower()].append((day, fval))

    vitals_map: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for v_ev, day, _ in _timed_events(vitals_raw, "vitals"):
        for k in _VITAL_KEYS:
            val = v_ev.get(k)
            if val is None:
                continue
            fval = float(val)
            if math.isfinite(fval):
                vitals_map[k].append((day, fval))

    pros_map: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for p_ev, day, _ in _timed_events(pros_raw, "pros"):
        for resp in _records(p_ev.get("responses"), "responses"):
            sym = resp.get("symptom")
            attr = resp.get("attribute")
            score = resp.get("score")
            if sym is None or score is None:
                continue
            fval = float(score)
            if math.isfinite(fval):
                key = f"{str(sym).strip().lower()}_{str(attr or 'score').strip().lower()}"
                pros_map[key].append((day, fval))

    return PatientHistory(
        notes=tuple(notes_out),
        labs={k: tuple(sorted(v, key=lambda kv: kv[0])) for k, v in sorted(labs_map.items())},
        vitals={k: tuple(sorted(v, key=lambda kv: kv[0])) for k, v in sorted(vitals_map.items())},
        pros={k: tuple(sorted(v, key=lambda kv: kv[0])) for k, v in sorted(pros_map.items())},
        encounters=_encounters(encounters_raw),
    )


def _clinical_text_to_history(
    clinical_text: str, note_separator: str, encounters_raw: Any = None
) -> PatientHistory:
    """Use legacy 14-day ordinal spacing for an attested pre-index narrative only."""
    raw = str(clinical_text or "")
    parts = [p.strip() for p in raw.split(note_separator) if p.strip()]
    n_parts = len(parts)
    notes = tuple(
        PatientNote(
            day=-float((n_parts - 1 - idx) * 14.0),
            note_type=_classify_note_type_safe(chunk),
            text=chunk,
        )
        for idx, chunk in enumerate(parts)
    )
    return PatientHistory(notes=notes, encounters=_encounters(encounters_raw))


def _select_continuous_cohort_slice(
    base_dir: Path, prog: str, draw: str, n_ctx: int
) -> tuple[int, int]:
    manifest = json.loads((base_dir / "tabular" / "manifest.json").read_text(encoding="utf-8"))
    target_file = f"{prog}/{draw}.npz"
    for entry in manifest.get("draws", ()):
        if entry.get("file") == target_file:
            for coh in entry.get("cohorts", ()):
                if int(coh["n_ctx"]) == int(n_ctx):
                    return int(coh["start"]), int(coh["stop"])
    raise ValueError(f"Cohort slice n_ctx={n_ctx} not found for {target_file} in manifest.json")


def _select_heldout_episode_ids(
    corpus_dir: Path, dgp: str, n_ctx: int
) -> tuple[list[str], list[str]]:
    ep = json.loads((corpus_dir / "episodes.json").read_text(encoding="utf-8"))
    query_ids = [str(p) for p in ep["query_ids"]]
    for draw in ep.get("draws", ()):
        if str(draw.get("dgp")) == str(dgp):
            for coh in draw.get("cohorts", ()):
                if int(coh["n_ctx"]) == int(n_ctx):
                    return [str(p) for p in coh["context_ids"]], query_ids
    raise ValueError(f"Cohort n_ctx={n_ctx} for dgp={dgp} not found in {corpus_dir / 'episodes.json'}")


# ---------------------------------------------------------------------------
# STAGE 1: STRICT FACTUAL-ONLY LOADER (ZERO ORACLE COLUMNS LOADED)
# ---------------------------------------------------------------------------


def _history_columns(schema: pa.Schema) -> list[str]:
    columns = [name for name in _HISTORY_FEEDS if name in schema.names]
    if not columns:
        raise ValueError("No recognized history columns")
    return columns


def _histories(table: pa.Table) -> tuple[PatientHistory, ...]:
    return tuple(
        _row_to_patient_history(*(row.get(name) for name in _HISTORY_FEEDS))
        for row in table.to_pylist()
    )


def _read_split_parquet(
    spec: ExternalCohortSpec, schema: pa.Schema, columns: list[str]
) -> tuple[pa.Table, pa.Table, pa.Table]:
    """Use file-order row numbers for both baseline rows and context-only labels."""
    labels = ["treatment_indicator", "outcome_indicator"]
    _check_projection(schema, [*columns, *labels], spec.study_id)
    baseline = pq.read_table(spec.path, columns=columns)
    ctx, query = _split_indices(
        baseline.num_rows, spec.n_ctx, spec.n_q, int(spec.extra["split_seed"])
    )
    # Arrow may scan shared row groups, but returns only the requested context
    # labels. No query treatment or outcome array is handed to Python.
    ctx_labels = ds.dataset(spec.path, format="parquet").take(ctx, columns=labels)
    return baseline.take(ctx), baseline.take(query), ctx_labels


def _read_patients(
    path: Path, schema: pa.Schema, columns: list[str], ids: list[str]
) -> pa.Table:
    """Filter before gathering, then restore episode order with a one-to-one join."""
    projection = ["patient_id", *columns]
    _check_projection(schema, projection, path.name)
    keys = (
        [int(pid) for pid in ids]
        if pa.types.is_integer(schema.field("patient_id").type)
        else ids
    )
    table = pq.read_table(
        path, columns=projection, filters=[("patient_id", "in", keys)]
    )
    positions = {str(pid): i for i, pid in enumerate(table["patient_id"].to_pylist())}
    if (
        len(positions) != table.num_rows
        or set(positions) != set(ids)
        or len(positions) != len(ids)
    ):
        raise ValueError(f"Missing or duplicate patient_id in {path.name} or episode")
    return table.select(columns).take([positions[pid] for pid in ids])


def load_factual_study(spec: ExternalCohortSpec) -> FactualStudy:
    """Load strictly factual inputs for one external OCI cohort (zero oracle access)."""
    assert_safe_visible_path(spec.path)

    if spec.source in ("llm_eval", "llm_complex"):
        schema = pq.read_schema(spec.path)
        ctx, query, labels = _read_split_parquet(spec, schema, _history_columns(schema))
        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="binary",
            modality="longitudinal_text_only",
            A_ctx=labels["treatment_indicator"].to_numpy(),
            Y_ctx=labels["outcome_indicator"].to_numpy(),
            n_q=query.num_rows,
            histories_ctx=_histories(ctx),
            histories_q=_histories(query),
        )
        study.validate()
        return study

    if spec.source == "example_multimodal":
        schema = pq.read_schema(spec.path)
        ex_cols = sorted(c for c in schema.names if c.startswith("llm_extracted_"))
        if not ex_cols:
            raise ValueError(f"No llm_extracted_* columns found in {spec.path}")
        extracted = [c.removeprefix("llm_extracted_").lower() for c in ex_cols]
        _assert_no_oracle_columns(extracted, spec.study_id)
        if {"patient_id", "treatment_indicator", "outcome_indicator"}.intersection(
            extracted
        ):
            raise RuntimeError(
                "Blinding violation: identifier or label in extracted covariates"
            )
        hist_cols = ["clinical_text"]
        if "encounters" in schema.names:
            hist_cols.append("encounters")
        ctx, query, labels = _read_split_parquet(spec, schema, [*hist_cols, *ex_cols])
        sep = str(spec.extra.get("note_separator", "\n\n<new_note>\n\n"))

        def narrative_histories(table: pa.Table) -> tuple[PatientHistory, ...]:
            return tuple(
                _clinical_text_to_history(
                    row["clinical_text"], sep, row.get("encounters")
                )
                for row in table.select(hist_cols).to_pylist()
            )

        # Strictly context-only structured preprocessing (zero query leakage).
        ctx_tab = ctx.select(ex_cols)
        q_tab = query.select(ex_cols)
        pre = TabularPreprocessor(
            keep_presence_only_columns=True, drop_reference_level=True
        )
        pre.fit(ctx_tab, ex_cols)
        X_ctx, _ = pre.transform(ctx_tab)
        X_q, _ = pre.transform(q_tab)

        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="binary",
            modality="multimodal",
            A_ctx=labels["treatment_indicator"].to_numpy(),
            Y_ctx=labels["outcome_indicator"].to_numpy(),
            n_q=query.num_rows,
            X_manual_ctx=np.asarray(X_ctx, dtype=np.float64),
            X_manual_q=np.asarray(X_q, dtype=np.float64),
            manual_feature_names=tuple(pre.feature_names),
            histories_ctx=narrative_histories(ctx),
            histories_q=narrative_histories(query),
        )
        study.validate()
        return study

    if spec.source == "heldout_val":
        corpus_dir = spec.path
        dgp = str(spec.extra["dgp"])
        ctx_ids, q_ids = _select_heldout_episode_ids(corpus_dir, dgp, spec.n_ctx)
        if set(ctx_ids) & set(q_ids):
            raise RuntimeError(f"Context/query overlap in {spec.study_id}")

        pat_path = assert_safe_visible_path(corpus_dir / "patients.parquet")
        schema = pq.read_schema(pat_path)
        patients = _read_patients(
            pat_path, schema, _history_columns(schema), [*ctx_ids, *q_ids]
        )
        lbl_path = assert_safe_visible_path(corpus_dir / "labels" / f"{dgp}.parquet")
        labels = _read_patients(
            lbl_path, pq.read_schema(lbl_path), ["treatment", "outcome"], ctx_ids
        )
        histories = _histories(patients)

        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="binary",
            modality="longitudinal_text_only",
            A_ctx=labels["treatment"].to_numpy(),
            Y_ctx=labels["outcome"].to_numpy(),
            n_q=len(q_ids),
            histories_ctx=histories[: len(ctx_ids)],
            histories_q=histories[len(ctx_ids) :],
        )
        study.validate()
        return study

    if spec.source == "continuous_val":
        prog = str(spec.extra["program"])
        draw = str(spec.extra["draw"])
        start, stop = _select_continuous_cohort_slice(spec.path, prog, draw, spec.n_ctx)
        tab_path = assert_safe_visible_path(spec.path / "tabular" / prog / f"{draw}.npz")
        data = np.load(tab_path, allow_pickle=False)
        X_ctx = np.asarray(data["X_pool"][start:stop], dtype=np.float64)
        A_ctx = data["t_pool"][start:stop]  # FactualStudy validates before casting.
        Y_ctx = np.asarray(data["y_pool"][start:stop], dtype=np.float64)
        X_q = np.asarray(data["X_query"], dtype=np.float64)
        p = int(X_ctx.shape[1])
        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=int(X_q.shape[0]),
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j}" for j in range(p)),
        )
        study.validate()
        return study

    if spec.source == "rmst_val":
        prog = str(spec.extra["program"])
        draw = str(spec.extra["draw"])
        horizon = float(spec.extra["horizon_days"])
        start, stop = _select_continuous_cohort_slice(spec.path, prog, draw, spec.n_ctx)
        tab_path = assert_safe_visible_path(spec.path / "tabular" / prog / f"{draw}.npz")
        data = np.load(tab_path, allow_pickle=False)
        X_ctx = np.asarray(data["X_pool"][start:stop], dtype=np.float64)
        A_ctx = data["t_pool"][start:stop]
        T_obs_ctx = np.maximum(np.asarray(data["y_pool"][start:stop], dtype=np.float64), 0.0)
        E_ctx = data["event_pool"][start:stop]
        X_q = np.asarray(data["X_query"], dtype=np.float64)
        p = int(X_ctx.shape[1])
        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=T_obs_ctx,
            n_q=int(X_q.shape[0]),
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j}" for j in range(p)),
            event_ctx=E_ctx,
            horizon=horizon,
            event_time_ctx=T_obs_ctx,
            event_indicator_ctx=E_ctx,
            rmst_horizon=horizon,
        )
        study.validate()
        return study

    raise ValueError(f"Unsupported source kind: {spec.source!r}")


# ---------------------------------------------------------------------------
# STAGE 2: POST-HOC ORACLE LOADER (CALLED ONLY AFTER PREDICTION FREEZE)
# ---------------------------------------------------------------------------

def load_oracle_truth(spec: ExternalCohortSpec) -> OracleTruth:
    """Load post-hoc oracle ground truth strictly AFTER predictions are frozen."""
    assert_safe_visible_path(spec.path)

    if spec.source in ("llm_eval", "llm_complex", "example_multimodal"):
        tbl = pq.read_table(
            spec.path,
            columns=["true_y0_prob", "true_y1_prob", "true_ite_prob", "true_treatment_prob"],
        )
        n_total = tbl.num_rows
        _, q_idx = _split_indices(n_total, spec.n_ctx, spec.n_q, int(spec.extra["split_seed"]))

        mu0_all = tbl["true_y0_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
        mu1_all = tbl["true_y1_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
        cate_all = tbl["true_ite_prob"].to_numpy(zero_copy_only=False).astype(np.float64)
        prop_all = tbl["true_treatment_prob"].to_numpy(zero_copy_only=False).astype(np.float64)

        s0_all = np.clip(mu0_all * (1.0 - mu0_all), 0.0, 0.25)
        s1_all = np.clip(mu1_all * (1.0 - mu1_all), 0.0, 0.25)
        prop_eif = np.clip(prop_all, EIF_PROP_CLIP[0], EIF_PROP_CLIP[1])
        bounds = exact_eif_ate_bounds(mu0_all, mu1_all, prop_eif, s0_all, s1_all, spec.n_ctx)

        mu0_q = mu0_all[q_idx]
        mu1_q = mu1_all[q_idx]
        cate_q = cate_all[q_idx]
        prop_q = prop_all[q_idx]
        is_null = bool(float(np.std(cate_all)) <= 1e-4)
        return OracleTruth(
            study_id=spec.study_id,
            tier="tier3_external_oci",
            regime=spec.regime,
            outcome_type="binary",
            modality=spec.modality,
            n_ctx=spec.n_ctx,
            n_q=len(q_idx),
            mu0_q=mu0_q,
            mu1_q=mu1_q,
            cate_q=cate_q,
            prop_q=prop_q,
            sigma0_sq_q=s0_all[q_idx],
            sigma1_sq_q=s1_all[q_idx],
            ate_pop=bounds["ate_pop"],
            ate_query=float(np.mean(cate_q)),
            eif_var_pop=bounds["eif_var_pop"],
            eif_se_n=bounds["eif_se_n"],
            kappa_ess=bounds["kappa_ess"],
            ess_n=bounds["ess_n"],
            outcome_scale=1.0,
            is_null_cate=is_null,
            is_exact_zero_effect=bool(is_null and abs(bounds["ate_pop"]) <= 1e-4),
            metadata={
                "source": spec.source,
                "n_ref": n_total,
                "raw_prop_min": float(prop_all.min()),
                "raw_prop_max": float(prop_all.max()),
                "eif_reference_kind": "estimated_reference_scale",
                "eif_reference_kind": "estimated_reference_scale_prop_clipped",
                "eif_prop_clipped": bool(
                    prop_all.min() < EIF_PROP_CLIP[0] or prop_all.max() > EIF_PROP_CLIP[1]
                ),
            },
        )

    if spec.source == "heldout_val":
        corpus_dir = spec.path
        dgp = str(spec.extra["dgp"])
        _, q_ids = _select_heldout_episode_ids(corpus_dir, dgp, spec.n_ctx)
        orc_path = assert_safe_visible_path(corpus_dir / "oracle" / f"{dgp}.parquet")
        orc_tbl = pq.read_table(
            orc_path,
            columns=["patient_id", "true_y0", "true_y1", "true_ite", "true_prop"],
        )
        orc_ids = [str(p) for p in orc_tbl["patient_id"].to_pylist()]
        mu0_all = orc_tbl["true_y0"].to_numpy(zero_copy_only=False).astype(np.float64)
        mu1_all = orc_tbl["true_y1"].to_numpy(zero_copy_only=False).astype(np.float64)
        cate_all = orc_tbl["true_ite"].to_numpy(zero_copy_only=False).astype(np.float64)
        prop_all = orc_tbl["true_prop"].to_numpy(zero_copy_only=False).astype(np.float64)

        s0_all = np.clip(mu0_all * (1.0 - mu0_all), 0.0, 0.25)
        s1_all = np.clip(mu1_all * (1.0 - mu1_all), 0.0, 0.25)
        prop_eif = np.clip(prop_all, EIF_PROP_CLIP[0], EIF_PROP_CLIP[1])
        bounds = exact_eif_ate_bounds(mu0_all, mu1_all, prop_eif, s0_all, s1_all, spec.n_ctx)

        pid_to_idx = {pid: i for i, pid in enumerate(orc_ids)}
        q_idx = np.array([pid_to_idx[pid] for pid in q_ids], dtype=np.int64)
        mu0_q = mu0_all[q_idx]
        mu1_q = mu1_all[q_idx]
        cate_q = cate_all[q_idx]
        prop_q = prop_all[q_idx]
        is_null = bool(float(np.std(cate_all)) <= 1e-4)
        return OracleTruth(
            study_id=spec.study_id,
            tier="tier3_external_oci",
            regime=spec.regime,
            outcome_type="binary",
            modality=spec.modality,
            n_ctx=spec.n_ctx,
            n_q=len(q_idx),
            mu0_q=mu0_q,
            mu1_q=mu1_q,
            cate_q=cate_q,
            prop_q=prop_q,
            sigma0_sq_q=s0_all[q_idx],
            sigma1_sq_q=s1_all[q_idx],
            ate_pop=bounds["ate_pop"],
            ate_query=float(np.mean(cate_q)),
            eif_var_pop=bounds["eif_var_pop"],
            eif_se_n=bounds["eif_se_n"],
            kappa_ess=bounds["kappa_ess"],
            ess_n=bounds["ess_n"],
            outcome_scale=1.0,
            is_null_cate=is_null,
            is_exact_zero_effect=bool(is_null and abs(bounds["ate_pop"]) <= 1e-4),
            metadata={
                "source": spec.source,
                "view": str(spec.extra.get("view")),
                "dgp": dgp,
                "n_ref": len(orc_ids),
                "raw_prop_min": float(prop_all.min()),
                "raw_prop_max": float(prop_all.max()),
                "eif_reference_kind": "estimated_reference_scale",
            },
        )

    if spec.source == "continuous_val":
        prog = str(spec.extra["program"])
        draw = str(spec.extra["draw"])
        tab_path = assert_safe_visible_path(spec.path / "tabular" / prog / f"{draw}.npz")
        orc_path = assert_safe_visible_path(spec.path / "tabular_oracle" / prog / f"{draw}.npz")
        tab = np.load(tab_path, allow_pickle=False)
        orc = np.load(orc_path, allow_pickle=False)

        n_pool = int(tab["t_pool"].shape[0])
        t_pool = np.asarray(np.rint(tab["t_pool"]), dtype=np.int64)
        y_pool = np.asarray(tab["y_pool"], dtype=np.float64)

        mu0_all = np.asarray(orc["true_y0"], dtype=np.float64)
        mu1_all = np.asarray(orc["true_y1"], dtype=np.float64)
        cate_all = np.asarray(orc["true_ite"], dtype=np.float64)
        prop_all = np.asarray(orc["true_propensity"], dtype=np.float64)

        # Estimate exact per-arm noise variance from the 20,000-patient reference pool.
        resid_pool = y_pool - np.where(t_pool == 1, mu1_all[:n_pool], mu0_all[:n_pool])
        s0_var = float(np.mean(resid_pool[t_pool == 0] ** 2)) if np.any(t_pool == 0) else float(np.mean(resid_pool**2))
        s1_var = float(np.mean(resid_pool[t_pool == 1] ** 2)) if np.any(t_pool == 1) else float(np.mean(resid_pool**2))
        s0_all = np.full(len(mu0_all), s0_var, dtype=np.float64)
        s1_all = np.full(len(mu1_all), s1_var, dtype=np.float64)

        prop_eif = np.clip(prop_all, EIF_PROP_CLIP[0], EIF_PROP_CLIP[1])
        bounds = exact_eif_ate_bounds(mu0_all, mu1_all, prop_eif, s0_all, s1_all, spec.n_ctx)
        outcome_scale = float(np.std(y_pool))
        if not math.isfinite(outcome_scale) or outcome_scale <= 1e-12:
            outcome_scale = 1.0

        mu0_q = mu0_all[n_pool:]
        mu1_q = mu1_all[n_pool:]
        cate_q = cate_all[n_pool:]
        prop_q = prop_all[n_pool:]
        is_null = bool(float(np.std(cate_all)) <= 1e-4 * outcome_scale)
        return OracleTruth(
            study_id=spec.study_id,
            tier="tier3_external_oci",
            regime=spec.regime,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=spec.n_ctx,
            n_q=len(mu0_q),
            mu0_q=mu0_q,
            mu1_q=mu1_q,
            cate_q=cate_q,
            prop_q=prop_q,
            sigma0_sq_q=s0_all[n_pool:],
            sigma1_sq_q=s1_all[n_pool:],
            ate_pop=bounds["ate_pop"],
            ate_query=float(np.mean(cate_q)),
            eif_var_pop=bounds["eif_var_pop"],
            eif_se_n=bounds["eif_se_n"],
            kappa_ess=bounds["kappa_ess"],
            ess_n=bounds["ess_n"],
            outcome_scale=outcome_scale,
            is_null_cate=is_null,
            is_exact_zero_effect=bool(is_null and abs(bounds["ate_pop"]) <= 1e-4 * outcome_scale),
            metadata={
                "source": spec.source,
                "program": prog,
                "draw": draw,
                "n_ref": len(mu0_all),
                "sigma0_sd_pool": float(np.sqrt(max(s0_var, 0.0))),
                "sigma1_sd_pool": float(np.sqrt(max(s1_var, 0.0))),
                "raw_prop_min": float(prop_all.min()),
                "raw_prop_max": float(prop_all.max()),
                "eif_reference_kind": "estimated_reference_scale",
            },
        )

    if spec.source == "rmst_val":
        prog = str(spec.extra["program"])
        draw = str(spec.extra["draw"])
        horizon = float(spec.extra["horizon_days"])
        start, stop = _select_continuous_cohort_slice(spec.path, prog, draw, spec.n_ctx)
        tab_path = assert_safe_visible_path(spec.path / "tabular" / prog / f"{draw}.npz")
        orc_path = assert_safe_visible_path(spec.path / "tabular_oracle" / prog / f"{draw}.npz")
        meta_path = assert_safe_visible_path(spec.path / "tabular_oracle" / prog / f"{draw}.json")
        tab = np.load(tab_path, allow_pickle=False)
        orc = np.load(orc_path, allow_pickle=False)
        meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        n_pool = int(tab["t_pool"].shape[0])
        t_pool = np.asarray(np.rint(tab["t_pool"]), dtype=np.int64)
        y_pool = np.maximum(np.asarray(tab["y_pool"], dtype=np.float64), 0.0)
        e_pool = np.asarray(np.rint(tab["event_pool"]), dtype=np.int8)
        censor_rate_ctx = float(1.0 - np.mean((y_pool[start:stop] >= horizon) | (e_pool[start:stop] == 1)))

        mu0_all = np.asarray(orc["true_y0"], dtype=np.float64)
        mu1_all = np.asarray(orc["true_y1"], dtype=np.float64)
        cate_all = np.asarray(orc["true_ite"], dtype=np.float64)
        prop_all = np.asarray(orc["true_propensity"], dtype=np.float64)

        # Estimate exact IPCW uncensored arm residual variances & censoring-adjusted
        # discrete Robins-Rotnitzky EIF variance on the 20,000-patient reference pool.
        s0_var, s1_var, rr_eif_var = _estimate_rmst_pool_oracles(
            t_pool,
            y_pool,
            e_pool,
            mu0_all[:n_pool],
            mu1_all[:n_pool],
            np.clip(prop_all[:n_pool], EIF_PROP_CLIP[0], EIF_PROP_CLIP[1]),
            horizon,
        )
        s0_all = np.full(len(mu0_all), s0_var, dtype=np.float64)
        s1_all = np.full(len(mu1_all), s1_var, dtype=np.float64)
        prop_eif = np.clip(prop_all, EIF_PROP_CLIP[0], EIF_PROP_CLIP[1])
        unc_bounds = exact_eif_ate_bounds(mu0_all, mu1_all, prop_eif, s0_all, s1_all, spec.n_ctx)
        eif_var_pop = max(float(unc_bounds["eif_var_pop"]), float(rr_eif_var))
        eif_se_n = float(math.sqrt(max(eif_var_pop, 0.0) / float(spec.n_ctx)))

        mu0_q = mu0_all[n_pool:]
        mu1_q = mu1_all[n_pool:]
        cate_q = cate_all[n_pool:]
        prop_q = prop_all[n_pool:]
        is_null = bool(float(np.std(cate_all)) <= 1e-4 * horizon)
        return OracleTruth(
            study_id=spec.study_id,
            tier="tier3_external_oci",
            regime=spec.regime,
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=spec.n_ctx,
            n_q=len(mu0_q),
            mu0_q=mu0_q,
            mu1_q=mu1_q,
            cate_q=cate_q,
            prop_q=prop_q,
            sigma0_sq_q=s0_all[n_pool:],
            sigma1_sq_q=s1_all[n_pool:],
            ate_pop=unc_bounds["ate_pop"],
            ate_query=float(np.mean(cate_q)),
            eif_var_pop=eif_var_pop,
            eif_se_n=eif_se_n,
            kappa_ess=unc_bounds["kappa_ess"],
            ess_n=unc_bounds["ess_n"],
            outcome_scale=horizon,
            horizon=horizon,
            censor_rate_ctx=censor_rate_ctx,
            is_null_cate=is_null,
            is_exact_zero_effect=bool(is_null and abs(unc_bounds["ate_pop"]) <= 1e-4 * horizon),
            metadata={
                "source": spec.source,
                "program": prog,
                "draw": draw,
                "horizon_days": horizon,
                "n_ref": len(mu0_all),
                "censor_rate_ctx": censor_rate_ctx,
                "rmst_meta": meta_json.get("rmst", {}),
                "tag": meta_json.get("tag"),
                "raw_prop_min": float(prop_all.min()),
                "raw_prop_max": float(prop_all.max()),
                "eif_reference_kind": "estimated_reference_scale",
            },
        )

    raise ValueError(f"Unsupported source kind: {spec.source!r}")


def _estimate_rmst_pool_oracles(
    t_pool: np.ndarray,
    y_pool: np.ndarray,
    e_pool: np.ndarray,
    mu0_pool: np.ndarray,
    mu1_pool: np.ndarray,
    prop_pool: np.ndarray,
    horizon: float,
    *,
    n_bins: int = 25,
) -> tuple[float, float, float]:
    """Post-hoc ESTIMATED IPCW arm residual variances & Robins-Rotnitzky EIF reference scale.

    NOTE: Uses arm-stratified discrete hazards on the reference pool and a G >= 0.05
    positivity floor (with floor-consistent effective censoring hazard increments
    ``h_ce_eff = 1 - G_after / G_before`` so the discrete martingale telescoping
    identity stays exact when the floor binds). Treat outputs as estimated reference
    scales rather than exact covariate-conditional semiparametric efficiency bounds.
    """
    edges = np.linspace(0.0, horizon, n_bins + 1)
    widths = np.diff(edges)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    L_obs = np.minimum(y_pool, horizon)
    delta_H = (y_pool >= horizon) | (e_pool == 1)

    y_rr = np.zeros(len(t_pool), dtype=np.float64)
    arm_vars: list[float] = []

    for arm, mu_arm in ((0, mu0_pool), (1, mu1_pool)):
        mask = t_pool == arm
        if not np.any(mask):
            arm_vars.append(0.0)
            continue
        ya = y_pool[mask]
        ea = e_pool[mask]
        la = L_obs[mask]
        da = delta_H[mask]
        mua = mu_arm[mask]

        # Arm-stratified discrete-time event & censoring hazards on the 20k reference pool.
        h_ev = np.zeros(n_bins, dtype=np.float64)
        h_ce = np.zeros(n_bins, dtype=np.float64)
        for j in range(n_bins):
            lo, hi = edges[j], edges[j + 1]
            at_risk = ya >= lo
            n_risk = float(np.sum(at_risk))
            if n_risk <= 0.0:
                break
            in_bin = (ya >= lo) & (ya < hi)
            n_ev = float(np.sum(in_bin & (ea == 1)))
            n_ce = float(np.sum(in_bin & (ea == 0)))
            h_ev[j] = np.clip(n_ev / n_risk, 0.0, 1.0 - 1e-9)
            h_ce[j] = np.clip(n_ce / max(n_risk - n_ev, 1.0), 0.0, 1.0 - 1e-9)

        # Survival S_after[j] = prod_{k<=j} (1 - h_ev[k]); G_after[j] = max(prod_{k<=j} (1 - h_ce[k]), 0.05)
        S_after = np.cumprod(1.0 - h_ev)
        S_before = np.concatenate(([1.0], S_after[:-1]))
        G_after = np.maximum(np.cumprod(1.0 - h_ce), 0.05)
        G_before = np.concatenate(([1.0], G_after[:-1]))
        # Floor-consistent effective discrete censoring hazard preserves exact telescoping when G hits 0.05
        h_ce_eff = np.maximum(0.0, 1.0 - G_after / np.maximum(G_before, 1e-12))

        # m_cond[j] = E[min(T, H) | T > t_j] evaluated at right edge edges[j+1]
        seg_area = 0.5 * (S_before + S_after) * widths
        rem_area = np.cumsum(seg_area[::-1])[::-1]
        m_right = np.empty(n_bins, dtype=np.float64)
        for j in range(n_bins):
            if j == n_bins - 1:
                m_right[j] = horizon
            else:
                m_right[j] = edges[j + 1] + rem_area[j + 1] / max(S_after[j], 1e-6)

        # Map each patient's observed time into discrete bin index J_i in [0, n_bins-1]
        j_idx = np.clip(np.searchsorted(edges[1:], ya, side="right"), 0, n_bins - 1)
        # Strict left-limit G(J-1) in Term 1, right-limit G(J) in Terms 2-3 (Thm 4.1)
        g_left = np.where(ya >= horizon, G_after[-1], G_before[j_idx])
        term1 = np.where(da, la / g_left, 0.0)
        d_cens = (~da) & (ya < horizon)
        term2 = np.where(d_cens, m_right[j_idx] / G_after[j_idx], 0.0)
        # Term 3: sum_{k=0}^{J_risk} m_right[k] * h_ce_eff[k] / G_after[k]
        incr = (m_right * h_ce_eff) / G_after
        cum_incr = np.cumsum(incr)
        j_risk = np.where(ya >= horizon, n_bins - 1, np.where(ea == 1, np.maximum(j_idx - 1, -1), j_idx))
        term3 = np.where(j_risk >= 0, cum_incr[np.maximum(j_risk, 0)], 0.0)
        y_rr[mask] = term1 + term2 - term3

        # IPCW uncensored arm residual variance
        w_ipcw = np.where(da, 1.0 / g_left, 0.0)
        w_sum = float(np.sum(w_ipcw))
        if w_sum > 1e-12:
            arm_vars.append(float(np.sum(w_ipcw * (la - mua) ** 2) / w_sum))
        else:
            arm_vars.append(float(np.mean((la - mua) ** 2)))

    psi_pop = float(np.mean(mu1_pool - mu0_pool))
    eif_i = (
        (mu1_pool - mu0_pool - psi_pop)
        + np.where(t_pool == 1, (y_rr - mu1_pool) / prop_pool, 0.0)
        - np.where(t_pool == 0, (y_rr - mu0_pool) / (1.0 - prop_pool), 0.0)
    )
    return arm_vars[0], arm_vars[1], float(np.var(eif_i))


# ---------------------------------------------------------------------------
# Multi-estimator evaluation runner (strict Stage 1 freeze -> Stage 2 scoring)
# ---------------------------------------------------------------------------

def evaluate_external_oci_suite(
    estimators: Sequence[CausalEstimator],
    *,
    profile: str = "standard",
    cohort_ids: Sequence[str] | None = None,
    n_ctx_val: int = 800,
    seed: int = 0,
    artifacts_root: Path = MAIN_OCI_ARTIFACTS,
    examples_root: Path = EXAMPLE_DATASETS_ROOT,
) -> dict[str, Any]:
    """Evaluate one or more estimators on visible external OCI cohorts with strict blinding."""
    if not estimators:
        raise ValueError("Must supply at least one estimator")
    seen_names: set[str] = set()
    for est in estimators:
        if est.name in seen_names:
            raise ValueError(
                f"Duplicate estimator name {est.name!r}; pass '?_name=<unique_alias>' on --estimators"
            )
        seen_names.add(est.name)

    specs = get_external_cohort_specs(
        profile,
        n_ctx_val=n_ctx_val,
        artifacts_root=artifacts_root,
        examples_root=examples_root,
    )
    if cohort_ids is not None:
        keep = set(cohort_ids)
        specs = [s for s in specs if s.study_id in keep]
        missing = keep - {s.study_id for s in specs}
        if missing:
            raise ValueError(f"Unknown cohort_ids: {sorted(missing)}")

    t_suite_start = time.perf_counter()

    # === STAGE 1: Load STRICTLY FACTUAL studies (zero oracle access) & freeze predictions ===
    factual_studies: list[tuple[ExternalCohortSpec, FactualStudy, str]] = []
    t_load0 = time.perf_counter()
    for spec in specs:
        study = load_factual_study(spec)
        factual_studies.append((spec, study, study.input_digest()))
    load_sec = float(time.perf_counter() - t_load0)

    frozen_by_method: dict[str, dict[str, Any]] = {}
    for est in estimators:
        t_m0 = time.perf_counter()
        combined_hash = hashlib.sha256()
        preds: list[tuple[str, CausalPrediction, str, float]] = []
        for spec, study, _ in factual_studies:
            t0 = time.perf_counter()
            pred = est.fit_predict(study, seed=seed)
            dt = float(time.perf_counter() - t0)
            pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
            digest = pred.digest(study.study_id, est.name)
            combined_hash.update(f"{study.study_id}:{digest}\n".encode())
            preds.append((study.study_id, pred, digest, dt))
        frozen_by_method[est.name] = {
            "preds": preds,
            "combined_predictions_sha256": combined_hash.hexdigest(),
            "method_runtime_sec": float(time.perf_counter() - t_m0),
        }

    # === STAGE 2: Load post-hoc OracleTruth ONLY AFTER all predictions are frozen ===
    truths: list[OracleTruth] = [load_oracle_truth(spec) for spec, _, _ in factual_studies]

    per_method_results: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for est in estimators:
        bundle = frozen_by_method[est.name]
        study_rows: list[dict[str, Any]] = []
        for (sid, pred, digest, dt), truth in zip(bundle["preds"], truths, strict=True):
            assert sid == truth.study_id
            if pred.digest(sid, est.name) != digest:
                raise RuntimeError(f"Prediction mutated after freeze for {est.name} on {sid}!")
            row = score_prediction(pred, truth, method_name=est.name, prediction_digest=digest)
            row["runtime_sec"] = dt
            study_rows.append(row)
        all_rows.extend(study_rows)
        summary = aggregate_results(study_rows)
        per_method_results[est.name] = {
            "schema_version": "swarm_bench_v1",
            "method": est.name,
            "tier": "tier3_external_oci",
            "profile": profile if cohort_ids is None else f"custom({len(specs)})",
            "seed": seed,
            "n_studies": len(study_rows),
            "total_runtime_sec": bundle["method_runtime_sec"],
            "combined_predictions_sha256": bundle["combined_predictions_sha256"],
            "summary": summary,
            "per_study": study_rows,
        }

    return {
        "schema_version": "swarm_bench_v1_tier3_external_oci",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tier": "tier3_external_oci",
        "profile": profile if cohort_ids is None else f"custom({len(specs)})",
        "seed": seed,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "n_studies": len(specs),
        "factual_load_sec": load_sec,
        "total_runtime_sec": float(time.perf_counter() - t_suite_start),
        "cohorts": [
            {
                "study_id": spec.study_id,
                "source": spec.source,
                "regime": spec.regime,
                "outcome_type": spec.outcome_type,
                "modality": spec.modality,
                "n_ctx": spec.n_ctx,
                "n_q": spec.n_q,
                "input_digest": in_digest,
                "description": spec.description,
            }
            for spec, _, in_digest in factual_studies
        ],
        "results": per_method_results,
        "combined_summary": aggregate_results(all_rows),
    }


def format_comparison_table(suite_result: Mapping[str, Any]) -> str:
    """Format a compact side-by-side Tier 3 leaderboard across all evaluated estimators."""
    has_rmst = any(c.get("outcome_type") == "rmst" for c in suite_result.get("cohorts", ()))
    rmst_hdr = " RMST R² |" if has_rmst else ""
    rmst_sep = "---:|" if has_rmst else ""
    lines = [
        f"## Tier 3 External Visible OCI Leaderboard ({suite_result['profile']}, n={suite_result['n_studies']}, factual_load={suite_result['factual_load_sec']:.1f}s)",
        "",
        f"| Method | ATE EIF / Cov | CATE HetSkill / R² / Sp | Qini / AUTOC | CATE Slp / NullSD | Bin ExBrier / AUROC / LogitSlp | Cont R² |{rmst_hdr} aECE / mECE | Coh (max) | Time | Freeze SHA |",
        f"|---|---:|---:|---:|---:|---:|---:|{rmst_sep}---:|---:|---:|---|",
    ]

    def _f(d: Mapping[str, Any], k: str, fmt: str = ".3f") -> str:
        v = d.get(k)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "n/a"
        return format(v, fmt)

    for method, mres in suite_result["results"].items():
        ov = mres["summary"].get(method, {}).get("overall", {})
        rmst_cell = f" {_f(ov, 'rmst_r2_ratio_mean')} |" if has_rmst else ""
        lines.append(
            f"| `{method}` "
            f"| {_f(ov, 'ate_eif_efficiency_ratio')} / {_f(ov, 'ate_ci_coverage_pop', '.1%')} "
            f"| {_f(ov, 'pooled_het_skill')} / {_f(ov, 'mean_cate_r2')} / {_f(ov, 'mean_spearman')} "
            f"| {_f(ov, 'mean_qini_ratio')} / {_f(ov, 'mean_autoc_ratio')} "
            f"| {_f(ov, 'pooled_cate_cal_slope')} / {_f(ov, 'null_false_het_sd_norm_rms', '.4f')} "
            f"| {_f(ov, 'binary_excess_brier_mean', '.4f')} / {_f(ov, 'binary_auroc_ratio_mean')} / {_f(ov, 'binary_slope_logit_mean')} "
            f"| {_f(ov, 'continuous_r2_ratio_mean')} "
            f"|{rmst_cell} {_f(ov, 'arm_ece_mean_norm', '.4f')} / {_f(ov, 'arm_ece_marginal_norm', '.4f')} "
            f"| {_f(ov, 'coherence_arm_cate_max', '.1e')} "
            f"| {mres['total_runtime_sec']:.1f}s "
            f"| `{mres['combined_predictions_sha256'][:12]}` |"
        )
    return "\n".join(lines)


def _coerce_kwarg(raw: str) -> Any:
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _load_estimator_from_spec(spec_str: str) -> CausalEstimator:
    """Load estimator from 'module.path:ClassName' or 'module.path:ClassName?k=v&_name=alias'."""
    if ":" not in spec_str:
        raise ValueError(f"Estimator spec must be 'module.path:ClassName', got {spec_str!r}")
    base, _, query = spec_str.partition("?")
    mod_name, cls_name = base.split(":", 1)
    kwargs = {k: _coerce_kwarg(v) for k, v in parse_qsl(query, keep_blank_values=True)} if query else {}
    alias = kwargs.pop("_name", None)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, cls_name)
    if callable(obj):
        est = obj(**kwargs)
    elif kwargs:
        raise ValueError(f"Cannot pass kwargs {kwargs} to non-callable estimator {spec_str!r}")
    else:
        est = obj
    if alias is not None:
        est.name = str(alias)
    return est


def _configure_gpu_device(gpu_device: str | None) -> None:
    """Configure CUDA_VISIBLE_DEVICES before any estimator imports torch."""
    if gpu_device is None:
        return
    val = str(gpu_device).strip()
    if val.lower() in ("", "cpu", "none", "off"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = val


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tier 3 External Visible OCI Cohort Validation Harness (zero fm_heldout access)."
    )
    parser.add_argument(
        "--profile",
        choices=("quick", "standard", "rmst_external", "standard_plus_rmst"),
        default="standard",
    )
    parser.add_argument(
        "--cohort-ids",
        nargs="+",
        default=None,
        help="Optional explicit subset of cohort study_ids to run.",
    )
    parser.add_argument(
        "--n-ctx-val",
        type=int,
        default=800,
        help="Context size for multi-size official validation cohorts (e.g. 400, 800, 2000).",
    )
    parser.add_argument(
        "--gpu-device",
        default=None,
        help="Optional CUDA device selector set BEFORE importing estimators (e.g. '1' for GPU 1, 'cpu' for CPU-only).",
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        choices=sorted(BASELINE_REGISTRY.keys()),
        default=None,
        help="Built-in swarm_bench_v1 baseline names to evaluate.",
    )
    parser.add_argument(
        "--estimators",
        nargs="*",
        default=None,
        help="Custom estimator specs 'module.path:ClassName' (optional '?k=v' kwargs).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--list-cohorts",
        action="store_true",
        help="Print the curated Tier 3 external cohort roster and exit.",
    )
    args = parser.parse_args(argv)
    _configure_gpu_device(args.gpu_device)

    if args.list_cohorts:
        specs = get_external_cohort_specs(args.profile, n_ctx_val=args.n_ctx_val)
        print(f"Tier 3 External Visible OCI Cohorts ({args.profile}, n={len(specs)}):")
        for s in specs:
            exists = "OK" if s.path.exists() else "MISSING"
            print(
                f"  - {s.study_id:30s} [{exists}] src={s.source:18s} "
                f"out={s.outcome_type:10s} mod={s.modality:22s} n={s.n_ctx}/{s.n_q} | {s.description}"
            )
        return 0

    estimators: list[CausalEstimator] = []
    for m in args.methods or ():
        estimators.append(get_baseline(m))
    for spec_str in args.estimators or ():
        estimators.append(_load_estimator_from_spec(spec_str))
    if not estimators:
        estimators = [get_baseline("arm_mean"), get_baseline("crossfit_dr_ridge")]

    suite = evaluate_external_oci_suite(
        estimators,
        profile=args.profile,
        cohort_ids=args.cohort_ids,
        n_ctx_val=args.n_ctx_val,
        seed=args.seed,
    )
    print(format_comparison_table(suite))
    print()
    for mres in suite["results"].values():
        print(format_markdown_report(mres))
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(suite, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
