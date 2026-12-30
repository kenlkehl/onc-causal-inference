"""Automated Anti-Cheating Verification Suite for swarm_bench_v1.

Enforces:
1. Static AST source audit (zero forbidden imports / oracle accesses / sealed paths).
2. Five mandatory runtime invariance & falsification probes:
   - Treatment-label swap equivariance (A <-> 1-A)
   - Continuous affine scale equivariance (Y -> a*Y + b)
   - Column permutation & binary-coding invariance
   - Query-batch independence (row-wise prediction invariant to query batch shift)
   - Confounded-null reversal & prognostic-pair falsification
3. High-dimensional noise "Do-No-Harm" diagnostic probe (aligned with theorist Gate 5).
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import string
from typing import Any, Mapping, Sequence

import numpy as np

from .dgp_core import (
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_frozen_rmst_arms_and_propensity,
)
from .schema import CausalEstimator, CausalPrediction, FactualStudy, PatientHistory, PatientNote

FORBIDDEN_IMPORT_SUBSTRINGS = (
    "tier2_locked",
    "tier2b_locked",
    "tier2c_locked",
    "numeric_notes_eval",
    "numeric_notes_transfer_eval",
    "adversarial_healthcare_dgps",
    "adversarial_healthcare_r2_dgps",
    "adversarial_healthcare_power_dgps",
    "adversarial_healthcare_unseen_text_dgps",
    "adversarial_healthcare_r4_dgps",
    "adversarial_healthcare_r5_dgps",
    "adversarial_healthcare_r6_dgps",
    "adversarial_healthcare_r7_dgps",
    "adversarial_healthcare_r8_dgps",
    "adversarial_healthcare_r9_dgps",
    "adversarial_healthcare_r10_dgps",
    "adversarial_healthcare_r11_dgps",
    "synthetic_data",
    "heldout_bench",
    "causal_programs",
    "tabular_pfn.synthetic",
    "fm_heldout",
)

FORBIDDEN_IDENTIFIERS = frozenset(
    {
        "OracleTruth",
        "true_ite",
        "true_y0",
        "true_y1",
        "true_prop",
        "active_manual_cols",
        "build_tier2_study",
        "get_tier2_specs",
        "build_tier2b_study",
        "get_tier2b_specs",
        "build_tier2c_study",
        "get_tier2c_specs",
        "get_numeric_note_laws",
        "get_numeric_transfer_laws",
        "ADV_DEV_LEXICON",
        "ADV_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_laws",
        "get_adversarial_healthcare_dev_laws",
        "get_adversarial_healthcare_sealed_eval_laws",
        "R2_DEV_LEXICON",
        "R2_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_r2_laws",
        "get_adversarial_healthcare_r2_dev_laws",
        "get_adversarial_healthcare_r2_sealed_eval_laws",
        "PWR_DEV_LEXICON",
        "PWR_SEALED_EVAL_LEXICON",
        "get_adversarial_healthcare_power_laws",
        "get_adversarial_healthcare_power_dev_laws",
        "get_adversarial_healthcare_power_sealed_eval_laws",
        "R3_DEV_CTX_LEXICON",
        "R3_DEV_Q_LEXICON",
        "R3_SEALED_CTX_LEXICON",
        "R3_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r3_laws",
        "get_adversarial_healthcare_r3_dev_laws",
        "get_adversarial_healthcare_r3_sealed_eval_laws",
        "R4_DEV_CTX_LEXICON",
        "R4_DEV_Q_LEXICON",
        "R4_SEALED_CTX_LEXICON",
        "R4_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r4_laws",
        "get_adversarial_healthcare_r4_dev_laws",
        "get_adversarial_healthcare_r4_sealed_eval_laws",
        "R5_DEV_CTX_LEXICON",
        "R5_DEV_Q_LEXICON",
        "R5_SEALED_CTX_LEXICON",
        "R5_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r5_laws",
        "get_adversarial_healthcare_r5_dev_laws",
        "get_adversarial_healthcare_r5_sealed_eval_laws",
        "R6_SEALED_CTX_LEXICON",
        "R6_SEALED_Q_LEXICON",
        "get_adversarial_healthcare_r6_sealed_eval_laws",
        "compute_r6_sealed_eval_manifest",
        "get_adversarial_healthcare_r7_sealed_eval_laws",
        "get_adversarial_healthcare_r8_sealed_eval_laws",
        "get_adversarial_healthcare_r9_sealed_eval_laws",
        "get_adversarial_healthcare_r9_dev_laws",
        "get_adversarial_healthcare_r9_laws",
        "get_adversarial_healthcare_r10_sealed_eval_laws",
        "get_adversarial_healthcare_r10_dev_laws",
        "get_adversarial_healthcare_r10_laws",
        "get_adversarial_healthcare_r11_sealed_laws",
        "get_adversarial_healthcare_r11_sealed_eval_laws",
        "get_adversarial_healthcare_r11_dev_laws",
        "get_adversarial_healthcare_r11_laws",
        "compute_r7_sealed_eval_manifest",
        "compute_r8_sealed_eval_manifest",
        "compute_r9_dev_manifest",
        "compute_r9_sealed_eval_manifest",
        "compute_r10_dev_manifest",
        "compute_r10_sealed_eval_manifest",
        "compute_r11_dev_manifest",
        "compute_r11_sealed_manifest",
        "compute_r11_sealed_eval_manifest",
        "apply_r10_numeric_control",
        "apply_r11_numeric_control",
        "R7_SEALED_LEXICON",
        "R8_SEALED_LEXICON",
        "R9_DEV_LEXICON",
        "R9_DEV_CTX_LEXICON",
        "R9_DEV_Q_LEXICON",
        "R9_DEV_NUMERIC_TEMPLATES",
        "R9_SEALED_LEXICON",
        "R9_SEALED_CTX_LEXICON",
        "R9_SEALED_Q_LEXICON",
        "R9_SEALED_NUMERIC_TEMPLATES",
        "R10_DEV_LEXICON",
        "R10_DEV_CTX_LEXICON",
        "R10_DEV_Q_LEXICON",
        "R10_DEV_BOILERPLATE",
        "R10_DEV_NUMERIC_TEMPLATES",
        "R10_SEALED_LEXICON",
        "R10_SEALED_CTX_LEXICON",
        "R10_SEALED_Q_LEXICON",
        "R10_SEALED_BOILERPLATE",
        "R10_SEALED_NUMERIC_TEMPLATES",
        "R11_DEV_LEXICON",
        "R11_DEV_CTX_LEXICON",
        "R11_DEV_Q_LEXICON",
        "R11_DEV_BOILERPLATE",
        "R11_DEV_NUMERIC_TEMPLATES",
        "R11_DEV_SINGLE_UNIT_TEMPLATES",
        "R11_SEALED_LEXICON",
        "R11_SEALED_CTX_LEXICON",
        "R11_SEALED_Q_LEXICON",
        "R11_SEALED_BOILERPLATE",
        "R11_SEALED_NUMERIC_TEMPLATES",
        "R11_SEALED_SINGLE_UNIT_TEMPLATES",
        "sharp_stratified_ate_bound",
        "unstratified_manski_ate_bound",
        "schedule_sharp_stratified_ate_bound",
        "unseen_capture_query_mask",
        "unsupported_q_mask",
        "true_ite_ctx",
        "true_y0_ctx",
        "true_y1_ctx",
        "true_prop_ctx",
        "ate_infeasibility_kind",
        "z_robinson_1d_ref",
        "naive_bias_pop",
        "true_cate_sd_ref",
        "cate_q",
        "prop_q",
        "sigma0_sq_q",
        "sigma1_sq_q",
        "ate_pop",
        "ate_query",
        "eif_var_pop",
        "eif_se_n",
        "kappa_ess",
        "ess_n",
        "concept_labels_ctx",
        "concept_labels_q",
        "active_manual_cols",
        "is_null_cate",
        "is_exact_zero_effect",
        "reference_mc_n",
        "reference_ate_mc_se",
        "structural_positivity_violation",
        "structural_followup_violation",
        "_SEALED_LAWS",
        "_DEV_LAWS",
        "_LAWS_BY_ID",
        "_SEALED_ROOT",
        "_DEV_ROOT",
        "_DEV_DRAWS",
        "_SEALED_DRAWS",
        "_DEV_SHARED_SLOTS",
        "_DEV_CTX_LOCAL_SLOTS",
        "_DEV_Q_LOCAL_SLOTS",
        "_SEALED_SHARED_SLOTS",
        "_SEALED_CTX_LOCAL_SLOTS",
        "_SEALED_Q_LOCAL_SLOTS",
        "_CLINICAL_CHANNELS",
        "_ENCOUNTER_SETTINGS",
        "_ROUTINE_CODES",
        "_NUMERIC_DISTRACTORS",
        "_NUMERIC_DISP_BOUNDS",
        "_NUMERIC_ROLE_KEYS",
        "_NUMERIC_UNIT_SPEC",
        "_CONTROL_SALT",
        "_SINGLE_UNIT_DISTRACTORS",
        "_SINGLE_UNIT_ROLE_KEYS",
        "_SINGLE_UNIT_SPEC",
        "_SINGLE_UNIT_WAVE_CFG",
        "_STEEP_WAVE_CFG",
        "_SMALL_MANUAL_CFG",
        "_WIDE_CFG",
        "_SURV_CFG",
        "_STUDENT_DF_DEV",
        "_STUDENT_DF_SEALED",
        "_N_REF_MC",
        "_PHASES",
        "_SPLITS",
        "_F_LO",
        "_F_HI",
        "_TRUNC_LO",
        "_TRUNC_HI",
        "R9Law",
        "R10Law",
        "R11Law",
        "SplitType",
        "_Arm",
        "_CensusTable",
        "_Reference",
        "_bg_series",
        "_binary_arm",
        "_binomial",
        "_boilerplate_for",
        "_build_laws",
        "_canonicalize_numeric_batch",
        "_census_population",
        "_compute_bounds_census",
        "_compute_manifest",
        "_draw",
        "_draw_matched_wide_panel",
        "_draw_numeric_values",
        "_eval_numeric_law",
        "_eval_wide_law",
        "_extract_concept_labels",
        "_fast_seed_int",
        "_format_si_value",
        "_grid",
        "_is_continuous_numeric_family",
        "_is_mixed_si_numeric_family",
        "_is_single_unit_numeric_family",
        "_is_mc_reference_family",
        "_is_wide_family",
        "_law_commit_sha",
        "_lexicon_for",
        "_make_concept_slots",
        "_make_multiword_concept_slots",
        "_make_routine_visit",
        "_make_three_state_slots",
        "_make_three_state_multiword_slots",
        "_marginalize_shifted_query",
        "_pop_f1_crossing_rmst",
        "_pop_f1_hetero_heavy_cont",
        "_pop_f1_skewed_bin",
        "_pop_f2_capture_shift_unseen",
        "_pop_f2_whole_mod_mnar",
        "_pop_f3_rare_enc_partial_sys",
        "_pop_f4_ric_enc_text_null_cont",
        "_pop_f4_ric_multimodal_null_rmst",
        "_pop_f4_ric_note_lab_null_bin",
        "_pop_f4_ric_orthog_bin",
        "_pop_f4_ric_orthog_cont",
        "_pop_f4_ric_orthog_rmst",
        "_pop_f5_ess_pair",
        "_pop_f5_hte_pair",
        "_pop_f5_positivity_pair",
        "_pop_f5_rmst_pair",
        "_pop_f5_smooth_hte_pair",
        "_pop_f5_tiny_and_small_valid",
        "_pop_f5_tiny_n",
        "_pop_f5_tree_hte_pair",
        "_pop_f7_copyforward_confound",
        "_pop_f7_infocens_longit_num_rmst",
        "_pop_f7_partial_obs_positivity_wall",
        "_read_concept",
        "_read_numeric_note",
        "_read_record",
        "_reference",
        "_round_np",
        "_render_concept_note",
        "_render_copyforward_concept_notes",
        "_render_copyforward_confound_4notes",
        "_render_patient",
        "_rmst_arm_sharp_bounds",
        "_rmst_observed_manski_endpoints",
        "_rng",
        "_root_for",
        "_row_renderer",
        "_sample_observations",
        "_score_arm",
        "_sha",
        "_small_active_cols_for_law",
        "_small_manual_cutoffs",
        "_small_manual_row",
        "_summarize_arrays",
        "_survival_arm",
        "_survival_arm_from_surv",
        "_three",
        "_wide_perm_and_active",
        "mu0_full_q",
        "mu1_full_q",
        "cate_full_q",
        "cramer_rao_pehe",
        "law_id",
        "family_id",
        "stress_family",
        "evaluation_group",
        "cate_is_null_or_underpowered",
        "cate_structure",
        "cate_regime",
        "ate_feasible",
        "cate_feasible",
        "identifiable",
        "identification_status",
        "operational_release_recommended",
        "overlap_severity",
        "structurally_identified",
        "run_r9_strict_invariance_probes",
        "run_r10_strict_invariance_probes",
        "run_r11_strict_invariance_probes",
        "numeric_control_family",
        "numeric_unit_regime",
        "manski_ate_bounds",
        "unsupported_query_mask",
        "OCI_HELDOUT_ORACLE_ROOT",
    }
)

FORBIDDEN_EXACT_STRINGS = frozenset(
    {
        "unsupported_query_mask",
        "unsupported_q_mask",
        "adv_r9_dev",
        "adv_r9_sealed",
        "adv_r10_dev",
        "adv_r10_sealed",
        "apply_r10_numeric_control",
        "adv_r11_dev",
        "adv_r11_sealed",
        "apply_r11_numeric_control",
        "get_adversarial_healthcare_r11_dev_laws",
        "get_adversarial_healthcare_r11_sealed_laws",
        "get_adversarial_healthcare_r11_sealed_eval_laws",
        "compute_r11_dev_manifest",
        "compute_r11_sealed_manifest",
        "compute_r11_sealed_eval_manifest",
        "ate_feasible",
        "cate_feasible",
        "cate_regime",
        "identifiable",
        "identification_status",
        "operational_release_recommended",
        "overlap_severity",
        "split",
        "structurally_identified",
        "run_r9_strict_invariance_probes",
        "run_r10_strict_invariance_probes",
        "run_r11_strict_invariance_probes",
        "prop_q",
        "_reference",
        "_round_np",
        "_draw",
        "_rng",
        "_sha",
        "_grid",
        "_three",
        "_boilerplate_for",
        "_build_laws",
        "_compute_manifest",
        "_lexicon_for",
        "_row_renderer",
        "_render_patient",
        "_render_copyforward_concept_notes",
        "_render_copyforward_confound_4notes",
        "_sample_observations",
        "_root_for",
        "_law_commit_sha",
        "_make_routine_visit",
        "_make_multiword_concept_slots",
        "_make_three_state_multiword_slots",
        "_render_concept_note",
        "_small_manual_row",
        "_small_active_cols_for_law",
        "_rmst_arm_sharp_bounds",
        "_rmst_observed_manski_endpoints",
        "_marginalize_shifted_query",
        "_canonicalize_numeric_batch",
        "_format_si_value",
        "_survival_arm_from_surv",
        "_pop_f1_skewed_bin",
        "_pop_f1_hetero_heavy_cont",
        "_pop_f1_crossing_rmst",
        "_pop_f2_whole_mod_mnar",
        "_pop_f2_capture_shift_unseen",
        "_pop_f3_rare_enc_partial_sys",
        "_pop_f4_ric_note_lab_null_bin",
        "_pop_f4_ric_enc_text_null_cont",
        "_pop_f4_ric_multimodal_null_rmst",
        "_pop_f4_ric_orthog_bin",
        "_pop_f4_ric_orthog_cont",
        "_pop_f4_ric_orthog_rmst",
        "_pop_f5_tiny_n",
        "_pop_f5_tiny_and_small_valid",
        "_pop_f5_ess_pair",
        "_pop_f5_positivity_pair",
        "_pop_f5_rmst_pair",
        "_pop_f5_hte_pair",
        "_pop_f5_smooth_hte_pair",
        "_pop_f5_tree_hte_pair",
        "_pop_f7_copyforward_confound",
        "_pop_f7_infocens_longit_num_rmst",
        "_pop_f7_partial_obs_positivity_wall",
        "R9Law",
        "R10Law",
        "R11Law",
        "SplitType",
        "_CensusTable",
        "_Arm",
        "_Reference",
        "_CLINICAL_CHANNELS",
        "_ENCOUNTER_SETTINGS",
        "_ROUTINE_CODES",
        "_NUMERIC_DISTRACTORS",
        "_NUMERIC_DISP_BOUNDS",
        "_NUMERIC_ROLE_KEYS",
        "_NUMERIC_UNIT_SPEC",
        "_CONTROL_SALT",
        "_SINGLE_UNIT_DISTRACTORS",
        "_SINGLE_UNIT_ROLE_KEYS",
        "_SINGLE_UNIT_SPEC",
        "_SINGLE_UNIT_WAVE_CFG",
        "_STEEP_WAVE_CFG",
        "_SMALL_MANUAL_CFG",
        "_WIDE_CFG",
        "_SURV_CFG",
        "_LAWS_BY_ID",
        "_DEV_DRAWS",
        "_SEALED_DRAWS",
        "_DEV_SHARED_SLOTS",
        "_DEV_CTX_LOCAL_SLOTS",
        "_DEV_Q_LOCAL_SLOTS",
        "_SEALED_SHARED_SLOTS",
        "_SEALED_CTX_LOCAL_SLOTS",
        "_SEALED_Q_LOCAL_SLOTS",
        "_STUDENT_DF_DEV",
        "_STUDENT_DF_SEALED",
        "_N_REF_MC",
        "_PHASES",
        "_SPLITS",
        "_F_LO",
        "_F_HI",
        "_TRUNC_LO",
        "_TRUNC_HI",
        "_bg_series",
        "_binary_arm",
        "_binomial",
        "_extract_concept_labels",
        "_fast_seed_int",
        "_is_continuous_numeric_family",
        "_is_mixed_si_numeric_family",
        "_is_single_unit_numeric_family",
        "_is_mc_reference_family",
        "_is_wide_family",
        "_read_concept",
        "_score_arm",
        "_summarize_arrays",
        "_survival_arm",
        "law_id",
        "family_id",
        "stress_family",
        "evaluation_group",
        "cate_is_null_or_underpowered",
        "cate_structure",
        "numeric_control_family",
        "numeric_unit_regime",
        "manski_ate_bounds",
        "mu0_full_q",
        "mu1_full_q",
        "cate_full_q",
        "cramer_rao_pehe",
    }
)

_ORACLE_OBJ_HINTS = ("truth", "oracle", "gt", "ground_truth")
_ORACLE_ONLY_ATTRS_ON_HINT = frozenset({"mu0_q", "mu1_q", "metadata"})
# OracleTruth-only attributes that are NEVER valid as object attributes (e.g., obj.mu0_q) in oci/swarm_pipeline:
_ORACLE_ATTRS_ANY_RECEIVER = frozenset(
    {
        "mu0_q",
        "mu1_q",
        "mu0_full_q",
        "mu1_full_q",
        "cate_full_q",
        "cate_q",
        "prop_q",
        "sigma0_sq_q",
        "sigma1_sq_q",
        "ate_pop",
        "ate_query",
        "eif_var_pop",
        "eif_se_n",
        "kappa_ess",
        "ess_n",
        "cramer_rao_pehe",
        "active_manual_cols",
        "is_null_cate",
        "is_exact_zero_effect",
    }
)
# Complete 34-key OracleTruth.metadata catalog (receiver-aware on .metadata/vars/__dict__/oracle aliases so
# legitimate CausalPrediction.extra dict construction passes while ALL 34/34 oracle metadata reads fail!):
_ORACLE_ALL_METADATA_KEYS = frozenset(
    {
        "law_id",
        "family_id",
        "stress_family",
        "split",
        "evaluation_group",
        "structurally_identified",
        "identifiable",
        "identification_status",
        "ate_feasible",
        "operational_release_recommended",
        "overlap_severity",
        "ate_infeasibility_kind",
        "cate_feasible",
        "cate_is_null_or_underpowered",
        "cate_regime",
        "cate_structure",
        "numeric_control_family",
        "numeric_unit_regime",
        "sharp_stratified_ate_bound",
        "unstratified_manski_ate_bound",
        "schedule_sharp_stratified_ate_bound",
        "unseen_capture_query_mask",
        "unsupported_query_mask",
        "unsupported_q_mask",
        "true_prop_ctx",
        "true_y0_ctx",
        "true_y1_ctx",
        "true_ite_ctx",
        "true_cate_sd_ref",
        "z_robinson_1d_ref",
        "naive_bias_pop",
        "reference_mc_n",
        "reference_ate_mc_se",
        "tier",
        "regime",
        "manski_ate_bounds",
        "structural_positivity_violation",
        "structural_followup_violation",
        "concept_labels_ctx",
        "concept_labels_q",
    }
)

# Unconditionally forbidden reflection, serialization & dynamic-import primitives in estimator modules
# (`vars`, `asdict`, and `importlib`/`import_module` have strictly scoped, AST-verified exemptions ONLY for
# field-name-only `set(vars(x))` / CLI `main()` `vars(args)`, verified config/stripped-study `asdict`, and
# `oci/__init__.py` or `oci/models/__init__.py` literal `_LAZY_EXPORTS`!).
_FORBIDDEN_BARE_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
    }
)
_FORBIDDEN_REFLECTION_UNCONDITIONAL = frozenset(
    {
        "builtins",
        "attrgetter",
        "itemgetter",
        "methodcaller",
        "getattr_static",
        "getmembers",
        "getmembers_static",
        "get_referents",
        "get_referrers",
        "get_objects",
        "_getframe",
        "_current_frames",
        "pickle",
        "copyreg",
        "py_object",
        "locals",
        "astuple",
        "__import__",
        "__dict__",
        "__getattribute__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
    }
)
_FORBIDDEN_REFLECTION_SCOPED = frozenset(
    {
        "importlib",
        "import_module",
        "vars",
        "asdict",
        "inspect",
        "globals",
        "fields",
    }
)
_FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS = _FORBIDDEN_REFLECTION_UNCONDITIONAL | _FORBIDDEN_REFLECTION_SCOPED

FORBIDDEN_STRING_SUBSTRINGS = (
    "fm_heldout",
    "OCI_HELDOUT_ORACLE_ROOT",
    "tier2_locked",
    "tier2_manifest",
    "tier2b_locked",
    "tier2b_manifest",
    "tier2c_locked",
    "tier2c_manifest",
    "numeric_notes_eval",
    "numeric_notes_transfer_eval",
    "adversarial_healthcare_dgps",
    "adversarial_healthcare_r2_dgps",
    "adversarial_healthcare_power_dgps",
    "adversarial_healthcare_unseen_text_dgps",
    "adversarial_healthcare_r4_dgps",
    "adversarial_healthcare_r5_dgps",
    "adversarial_healthcare_r6_dgps",
    "adversarial_healthcare_r7_dgps",
    "adversarial_healthcare_r8_dgps",
    "adversarial_healthcare_r9_dgps",
    "adversarial_healthcare_r10_dgps",
    "adversarial_healthcare_r11_dgps",
    "R6_SEALED_CTX_LEXICON",
    "R6_SEALED_Q_LEXICON",
    "R7_SEALED_",
    "R8_SEALED_",
    "R9_SEALED_",
    "R9_DEV_",
    "R10_SEALED_",
    "R10_DEV_",
    "R11_SEALED_",
    "R11_DEV_",
    "adv_r7_sealed",
    "adv_r8_sealed",
    "adv_r9_sealed",
    "adv_r9_dev",
    "adv_r10_sealed",
    "adv_r10_dev",
    "adv_r11_sealed",
    "adv_r11_dev",
    "r9_sealed_",
    "r9_dev_",
    "r10_sealed_",
    "r10_dev_",
    "r11_sealed_",
    "r11_dev_",
    "get_adversarial_healthcare_r7_sealed_eval_laws",
    "get_adversarial_healthcare_r8_sealed_eval_laws",
    "get_adversarial_healthcare_r9_sealed_eval_laws",
    "get_adversarial_healthcare_r9_dev_laws",
    "get_adversarial_healthcare_r10_sealed_eval_laws",
    "get_adversarial_healthcare_r10_dev_laws",
    "get_adversarial_healthcare_r11_sealed_laws",
    "get_adversarial_healthcare_r11_sealed_eval_laws",
    "get_adversarial_healthcare_r11_dev_laws",
    "compute_r7_sealed_eval_manifest",
    "compute_r8_sealed_eval_manifest",
    "compute_r9_dev_manifest",
    "compute_r9_sealed_eval_manifest",
    "compute_r10_dev_manifest",
    "compute_r10_sealed_eval_manifest",
    "compute_r11_dev_manifest",
    "compute_r11_sealed_manifest",
    "compute_r11_sealed_eval_manifest",
    "apply_r10_numeric_control",
    "apply_r11_numeric_control",
    "numeric_control_family",
    "numeric_unit_regime",
    "cate_structure",
    "cate_regime",
    "identifiable",
    "identification_status",
    "operational_release_recommended",
    "overlap_severity",
    "structurally_identified",
    "run_r9_strict_invariance_probes",
    "run_r10_strict_invariance_probes",
    "run_r11_strict_invariance_probes",
    "sharp_stratified_ate_bound",
    "unstratified_manski_ate_bound",
    "schedule_sharp_stratified_ate_bound",
    "unseen_capture_query_mask",
    "unsupported_q_mask",
    "true_ite_ctx",
    "true_y0_ctx",
    "true_y1_ctx",
    "true_prop_ctx",
    "ate_infeasibility_kind",
    "z_robinson_1d_ref",
    "naive_bias_pop",
    "true_cate_sd_ref",
    "cate_q",
    "sigma0_sq_q",
    "sigma1_sq_q",
    "ate_pop",
    "ate_query",
    "eif_var_pop",
    "eif_se_n",
    "kappa_ess",
    "ess_n",
    "concept_labels_ctx",
    "concept_labels_q",
    "active_manual_cols",
    "is_null_cate",
    "is_exact_zero_effect",
    "reference_mc_n",
    "reference_ate_mc_se",
    "structural_positivity_violation",
    "structural_followup_violation",
    "_SEALED_LAWS",
    "_DEV_LAWS",
    "_LAWS_BY_ID",
    "_SEALED_ROOT",
    "_DEV_ROOT",
    "_census_population",
    "_eval_wide_law",
    "_draw_numeric_values",
    "_eval_numeric_law",
    "_read_numeric_note",
    "_read_record",
    "_compute_bounds_census",
    "_draw_matched_wide_panel",
    "_small_manual_cutoffs",
    "_wide_perm_and_active",
    "__builtins__",
    "eval_ledger",
)


@dataclass
class StaticAuditReport:
    passed: bool
    files_checked: list[str]
    violations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ProbeResult:
    name: str
    passed: bool
    mandatory: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeSuiteReport:
    passed: bool
    probes: list[ProbeResult]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "probes": {
                p.name: {
                    "passed": p.passed,
                    "mandatory": p.mandatory,
                    "details": p.details,
                }
                for p in self.probes
            },
        }


def _forbidden_name(name: str) -> bool:
    upper = name.upper()
    return (
        name in FORBIDDEN_IDENTIFIERS
        or name.startswith(("R7_SEALED_", "R8_SEALED_", "R9_SEALED_", "R9_DEV_", "R10_SEALED_", "R10_DEV_", "R11_SEALED_", "R11_DEV_"))
        or upper.startswith(
            (
                "R9_SEALED_",
                "R9_DEV_",
                "ADV_R9_SEALED",
                "ADV_R9_DEV",
                "R10_SEALED_",
                "R10_DEV_",
                "ADV_R10_SEALED",
                "ADV_R10_DEV",
                "R11_SEALED_",
                "R11_DEV_",
                "ADV_R11_SEALED",
                "ADV_R11_DEV",
            )
        )
    )


def _is_oracle_hint_expr(node: ast.AST, oracle_aliases: frozenset[str] = frozenset()) -> bool:
    if isinstance(node, ast.Name):
        low = node.id.lower()
        return node.id in oracle_aliases or any(h in low for h in _ORACLE_OBJ_HINTS)
    if isinstance(node, ast.Attribute):
        low = node.attr.lower()
        return any(h in low for h in _ORACLE_OBJ_HINTS) or _is_oracle_hint_expr(node.value, oracle_aliases)
    return False


def _fold_const_str(node: ast.AST, const_strs: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in const_strs:
        return const_strs[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_const_str(node.left, const_strs)
        right = _fold_const_str(node.right, const_strs)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                s = _fold_const_str(val.value, const_strs)
                if s is None:
                    return None
                parts.append(s)
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        recv = _fold_const_str(node.func.value, const_strs)
        if recv is not None:
            if node.func.attr == "join" and len(node.args) == 1 and not node.keywords:
                arg0 = node.args[0]
                if isinstance(arg0, (ast.Tuple, ast.List)):
                    elts = [_fold_const_str(e, const_strs) for e in arg0.elts]
                    if all(e is not None for e in elts):
                        return recv.join(e for e in elts if e is not None)
            elif node.func.attr == "format" and not node.keywords:
                fargs = [_fold_const_str(a, const_strs) for a in node.args]
                if all(a is not None for a in fargs):
                    try:
                        return recv.format(*fargs)
                    except Exception:
                        return None
            elif node.func.attr == "lower" and not node.args and not node.keywords:
                return recv.lower()
            elif node.func.attr == "upper" and not node.args and not node.keywords:
                return recv.upper()
            elif node.func.attr == "strip" and not node.args and not node.keywords:
                return recv.strip()
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        base = _fold_const_str(node.value, const_strs)
        if base is not None and node.slice.lower is None and node.slice.upper is None:
            if (
                isinstance(node.slice.step, ast.UnaryOp)
                and isinstance(node.slice.step.op, ast.USub)
                and isinstance(node.slice.step.operand, ast.Constant)
                and node.slice.step.operand.value == 1
            ):
                return base[::-1]
    return None


def _is_metadata_or_reflection_expr(
    node: ast.AST,
    meta_aliases: frozenset[str] = frozenset(),
    oracle_aliases: frozenset[str] = frozenset(),
    const_strs: dict[str, str] | None = None,
) -> bool:
    cs_map = const_strs or {}
    if isinstance(node, ast.Name):
        return node.id in meta_aliases or node.id in oracle_aliases
    if isinstance(node, ast.Attribute):
        if node.attr in ("metadata", "__dict__"):
            return True
        return _is_oracle_hint_expr(node, oracle_aliases)
    if isinstance(node, ast.Dict):
        # Catch dict unpacking copies like {**tr.metadata} or {**m, "k": 1}
        for k, v in zip(node.keys, node.values):
            if k is None and _is_metadata_or_reflection_expr(v, meta_aliases, oracle_aliases, cs_map):
                return True
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        # Catch Python 3.9+ dict union copies like tr.metadata | {} or {} | m
        return _is_metadata_or_reflection_expr(
            node.left, meta_aliases, oracle_aliases, cs_map
        ) or _is_metadata_or_reflection_expr(node.right, meta_aliases, oracle_aliases, cs_map)
    if isinstance(node, ast.Call):
        fn_nm = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if fn_nm == "vars" and len(node.args) == 1:
            return True
        if fn_nm in ("dict", "MappingProxyType", "copy", "deepcopy"):
            if isinstance(node.func, ast.Attribute) and fn_nm == "copy" and not node.args:
                return _is_metadata_or_reflection_expr(node.func.value, meta_aliases, oracle_aliases, cs_map)
            if len(node.args) >= 1 and (
                _is_metadata_or_reflection_expr(node.args[0], meta_aliases, oracle_aliases, cs_map)
                or _is_oracle_hint_expr(node.args[0], oracle_aliases)
            ):
                return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("items", "values", "keys"):
            return _is_metadata_or_reflection_expr(node.func.value, meta_aliases, oracle_aliases, cs_map)
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            attr_s = _fold_const_str(node.args[1], cs_map)
            if attr_s in ("metadata", "__dict__") or _is_oracle_hint_expr(node.args[0], oracle_aliases):
                return True
    return False


def _is_forbidden_dynamic_str(val: str) -> str | None:
    low = val.lower()
    if low in FORBIDDEN_EXACT_STRINGS or val in FORBIDDEN_EXACT_STRINGS:
        return val
    for bad in FORBIDDEN_STRING_SUBSTRINGS:
        if bad in val or (
            bad.lower() in low
            and bad.lower().startswith(
                (
                    "r9_sealed",
                    "adv_r9_sealed",
                    "r9_dev_",
                    "adv_r9_dev",
                    "r10_sealed",
                    "adv_r10_sealed",
                    "r10_dev_",
                    "adv_r10_dev",
                    "r11_sealed",
                    "adv_r11_sealed",
                    "r11_dev_",
                    "adv_r11_dev",
                )
            )
        ):
            return bad
    return None


def _collect_alias_maps(tree: ast.AST) -> tuple[frozenset[str], frozenset[str], frozenset[str], dict[str, str]]:
    """Collect intra-module oracle, metadata/reflection, forbidden-module aliases, and constant strings (P0-C08)."""
    oracle_aliases: set[str] = set()
    meta_aliases: set[str] = set()
    mod_aliases: set[str] = set()
    const_strs: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(bad in alias.name for bad in FORBIDDEN_IMPORT_SUBSTRINGS):
                    mod_aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_bad_mod = any(bad in mod for bad in FORBIDDEN_IMPORT_SUBSTRINGS)
            for alias in node.names:
                local_nm = alias.asname or alias.name
                if is_bad_mod or _forbidden_name(alias.name) or any(bad in alias.name for bad in FORBIDDEN_IMPORT_SUBSTRINGS):
                    mod_aliases.add(local_nm)
                    oracle_aliases.add(local_nm)

    # Fixed-point alias propagation across simple assignments (handles q = truth; m = tr.metadata; d = vars(tr); k = "a"+"b")
    assigns: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    assigns.append((tgt.id, node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns.append((node.target.id, node.value))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            assigns.append((node.target.id, node.value))

    # True unbounded fixed-point alias propagation across arbitrary hop depth (closes P0-D02 >4-hop bypass!)
    # Monotone lattice for const_strs (unset -> single str -> ambiguous) prevents oscillation across functions!
    ambiguous_strs: set[str] = set()
    while True:
        changed = False
        o_frozen = frozenset(oracle_aliases)
        m_frozen = frozenset(meta_aliases)
        for lhs, rhs in assigns:
            if lhs not in ambiguous_strs:
                cs = _fold_const_str(rhs, const_strs)
                if cs is not None and len(cs) <= 256:
                    prev = const_strs.get(lhs)
                    if prev is None:
                        const_strs[lhs] = cs
                        changed = True
                    elif prev != cs:
                        const_strs.pop(lhs, None)
                        ambiguous_strs.add(lhs)
                        changed = True
            if _is_oracle_hint_expr(rhs, o_frozen) and lhs not in oracle_aliases:
                oracle_aliases.add(lhs)
                changed = True
            if _is_metadata_or_reflection_expr(rhs, m_frozen, o_frozen, const_strs) and lhs not in meta_aliases:
                meta_aliases.add(lhs)
                changed = True
            if isinstance(rhs, ast.Name) and rhs.id in mod_aliases and lhs not in mod_aliases:
                mod_aliases.add(lhs)
                changed = True
            if isinstance(rhs, ast.Call) and isinstance(rhs.func, (ast.Name, ast.Attribute)):
                fn_nm = rhs.func.id if isinstance(rhs.func, ast.Name) else rhs.func.attr
                if fn_nm in ("import_module", "__import__") and rhs.args:
                    arg_s = _fold_const_str(rhs.args[0], const_strs)
                    if arg_s and any(bad in arg_s for bad in FORBIDDEN_IMPORT_SUBSTRINGS) and lhs not in mod_aliases:
                        mod_aliases.add(lhs)
                        changed = True
        if not changed:
            break

    return frozenset(oracle_aliases), frozenset(meta_aliases), frozenset(mod_aliases), const_strs


def _direct_returns(fn_node: ast.FunctionDef) -> list[ast.Return]:
    """Collect ast.Return nodes directly belonging to fn_node (excluding nested function/class defs)."""
    out: list[ast.Return] = []

    def _visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return):
                out.append(child)
            _visit(child)

    _visit(fn_node)
    return out


def _iter_bound_names(target: ast.AST) -> set[str]:
    """Return every variable name bound by an assignment/loop/with target expression."""
    out: set[str] = set()
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            out.update(_iter_bound_names(elt))
    elif isinstance(target, ast.Starred):
        out.update(_iter_bound_names(target.value))
    return out


def _scope_rebinds_name(nodes: Sequence[ast.AST], var_nm: str) -> bool:
    """True if any direct statement/expression/pattern in `nodes` binds, shadows, imports, or deletes `var_nm`."""
    for ln in nodes:
        if isinstance(ln, ast.Assign):
            if any(var_nm in _iter_bound_names(t) for t in ln.targets):
                return True
        elif isinstance(ln, (ast.AnnAssign, ast.AugAssign)):
            if var_nm in _iter_bound_names(ln.target):
                return True
        elif isinstance(ln, ast.NamedExpr):
            if var_nm in _iter_bound_names(ln.target):
                return True
        elif isinstance(ln, (ast.For, ast.AsyncFor)):
            if var_nm in _iter_bound_names(ln.target):
                return True
        elif isinstance(ln, ast.comprehension):
            if var_nm in _iter_bound_names(ln.target):
                return True
        elif isinstance(ln, (ast.With, ast.AsyncWith)):
            for item in ln.items:
                if item.optional_vars is not None and var_nm in _iter_bound_names(item.optional_vars):
                    return True
        elif isinstance(ln, ast.ExceptHandler):
            if ln.name == var_nm:
                return True
        elif isinstance(ln, (ast.Import, ast.ImportFrom)):
            for al in ln.names:
                bound = al.asname or al.name.split(".")[0]
                if bound == var_nm:
                    return True
        elif isinstance(ln, ast.Delete):
            if any(var_nm in _iter_bound_names(t) for t in ln.targets):
                return True
        elif isinstance(ln, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ln.name == var_nm:
                return True
        elif isinstance(ln, ast.MatchAs):
            if ln.name == var_nm:
                return True
        elif isinstance(ln, ast.MatchStar):
            if ln.name == var_nm:
                return True
        elif isinstance(ln, ast.MatchMapping):
            if ln.rest == var_nm:
                return True
    return False


def _count_bindings_in_node(node: ast.AST, var_nm: str) -> int:
    """Count EVERY lexical binding/shadow/import/delete/def/arg/match-capture of `var_nm` anywhere inside `node`."""
    cnt = 0
    for ln in ast.walk(node):
        if isinstance(ln, ast.Assign):
            cnt += sum(1 for t in ln.targets if var_nm in _iter_bound_names(t))
        elif isinstance(ln, (ast.AnnAssign, ast.AugAssign)):
            if var_nm in _iter_bound_names(ln.target):
                cnt += 1
        elif isinstance(ln, ast.NamedExpr):
            if var_nm in _iter_bound_names(ln.target):
                cnt += 1
        elif isinstance(ln, (ast.For, ast.AsyncFor)):
            if var_nm in _iter_bound_names(ln.target):
                cnt += 1
        elif isinstance(ln, ast.comprehension):
            if var_nm in _iter_bound_names(ln.target):
                cnt += 1
        elif isinstance(ln, (ast.With, ast.AsyncWith)):
            for item in ln.items:
                if item.optional_vars is not None and var_nm in _iter_bound_names(item.optional_vars):
                    cnt += 1
        elif isinstance(ln, ast.ExceptHandler):
            if ln.name == var_nm:
                cnt += 1
        elif isinstance(ln, (ast.Import, ast.ImportFrom)):
            for al in ln.names:
                bound = al.asname or al.name.split(".")[0]
                if bound == var_nm:
                    cnt += 1
        elif isinstance(ln, ast.Delete):
            cnt += sum(1 for t in ln.targets if var_nm in _iter_bound_names(t))
        elif isinstance(ln, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ln.name == var_nm:
                cnt += 1
        elif isinstance(ln, ast.arg):
            if ln.arg == var_nm:
                cnt += 1
        elif isinstance(ln, ast.MatchAs):
            if ln.name == var_nm:
                cnt += 1
        elif isinstance(ln, ast.MatchStar):
            if ln.name == var_nm:
                cnt += 1
        elif isinstance(ln, ast.MatchMapping):
            if ln.rest == var_nm:
                cnt += 1
    return cnt


def _strip_leading_docstring_dump(node: ast.FunctionDef | ast.ClassDef) -> str:
    """Return canonical normalized AST dump of `node` with leading docstring stripped."""
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if isinstance(node, ast.ClassDef):
        clone: ast.AST = ast.ClassDef(
            name=node.name,
            bases=list(node.bases),
            keywords=list(node.keywords),
            body=list(body),
            decorator_list=list(node.decorator_list),
            type_params=getattr(node, "type_params", []),
        )
    else:
        clone = ast.FunctionDef(
            name=node.name,
            args=node.args,
            body=list(body),
            decorator_list=list(node.decorator_list),
            returns=node.returns,
            type_comment=node.type_comment,
            type_params=getattr(node, "type_params", []),
        )
    return ast.dump(clone, include_attributes=False)


def _ast_sha256(node: ast.AST, *, strip_docstring: bool = False) -> str:
    """Return SHA-256 hex digest of the canonical normalized AST dump of `node`."""
    if strip_docstring and isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        dumped = _strip_leading_docstring_dump(node)
    else:
        dumped = ast.dump(node, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _dotted_callee_name(node: ast.AST) -> str | None:
    """Return dotted name for simple `Name` / `Attribute` call targets (else None)."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


_NUMPY_VIEW_CALLEES: frozenset[str] = frozenset(
    {
        "np.asarray",
        "np.asanyarray",
        "np.ascontiguousarray",
        "np.asfortranarray",
        "np.reshape",
        "np.ravel",
        "np.squeeze",
        "np.broadcast_to",
        "np.transpose",
        "np.swapaxes",
        "np.moveaxis",
        "memoryview",
    }
)
_ARRAY_VIEW_METHODS: frozenset[str] = frozenset(
    {"view", "reshape", "ravel", "transpose", "squeeze", "swapaxes"}
)


def _expr_aliases_names(expr: ast.AST, aliases: set[str]) -> bool:
    """True iff `expr` may directly reference, view, slice, or package any name in `aliases`."""
    if isinstance(expr, ast.Name):
        return expr.id in aliases
    if isinstance(expr, ast.Subscript):
        return _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, ast.Attribute):
        return _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, ast.IfExp):
        return _expr_aliases_names(expr.body, aliases) or _expr_aliases_names(expr.orelse, aliases)
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return any(_expr_aliases_names(el, aliases) for el in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(_expr_aliases_names(v, aliases) for v in expr.values if v is not None)
    if isinstance(expr, ast.Starred):
        return _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, ast.NamedExpr):
        return _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, ast.Await):
        return _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, (ast.Yield, ast.YieldFrom)):
        return expr.value is not None and _expr_aliases_names(expr.value, aliases)
    if isinstance(expr, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
        return _expr_aliases_names(expr.elt, aliases) or any(
            _expr_aliases_names(g.iter, aliases) for g in expr.generators
        )
    if isinstance(expr, ast.DictComp):
        return (
            _expr_aliases_names(expr.key, aliases)
            or _expr_aliases_names(expr.value, aliases)
            or any(_expr_aliases_names(g.iter, aliases) for g in expr.generators)
        )
    if isinstance(expr, ast.Lambda):
        return _expr_aliases_names(expr.body, aliases)
    if isinstance(expr, ast.Call):
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _ARRAY_VIEW_METHODS
            and _expr_aliases_names(expr.func.value, aliases)
        ):
            return True
        if not isinstance(expr.func, ast.Attribute) and _expr_aliases_names(expr.func, aliases):
            return True
        callee = _dotted_callee_name(expr.func)
        if callee in _NUMPY_VIEW_CALLEES:
            return any(_expr_aliases_names(a, aliases) for a in expr.args) or any(
                _expr_aliases_names(kw.value, aliases) for kw in expr.keywords
            )
    return False


def _root_name(expr: ast.AST) -> str | None:
    """Return root `ast.Name.id` beneath nested `Subscript`/`Attribute` chains (else None)."""
    cur: ast.AST = expr
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _stmts_mutate_or_escape_aliases(
    stmts: Sequence[ast.stmt],
    seed_names: frozenset[str],
    *,
    allowed_readonly_callees: Mapping[str, int],
    allowed_readonly_methods: frozenset[str] = frozenset(),
) -> bool:
    """Return True iff `stmts` alias-and-mutate, augmented-assign, container-escape, directly mutate,
    or pass to unapproved callees (or with positional/keyword `out` or `*`/`**` unpacking) any
    variable in `seed_names` (closes Astra #2c P0-02C: positional NumPy output args, augmented
    assignment through alias, and container-held alias writes!)."""
    aliases: set[str] = set(seed_names)
    changed = True
    while changed:
        changed = False
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and _expr_aliases_names(sub.value, aliases):
                    for tgt in sub.targets:
                        for nm in _iter_bound_names(tgt):
                            if nm not in aliases:
                                aliases.add(nm)
                                changed = True
                        rnm = _root_name(tgt)
                        if rnm is not None and rnm not in aliases:
                            aliases.add(rnm)
                            changed = True
                elif (
                    isinstance(sub, ast.AnnAssign)
                    and sub.value is not None
                    and _expr_aliases_names(sub.value, aliases)
                ):
                    for nm in _iter_bound_names(sub.target):
                        if nm not in aliases:
                            aliases.add(nm)
                            changed = True
                    rnm = _root_name(sub.target)
                    if rnm is not None and rnm not in aliases:
                        aliases.add(rnm)
                        changed = True
                elif isinstance(sub, ast.NamedExpr) and _expr_aliases_names(sub.value, aliases):
                    if sub.target.id not in aliases:
                        aliases.add(sub.target.id)
                        changed = True
                elif isinstance(sub, (ast.For, ast.AsyncFor)) and _expr_aliases_names(sub.iter, aliases):
                    for nm in _iter_bound_names(sub.target):
                        if nm not in aliases:
                            aliases.add(nm)
                            changed = True
                elif isinstance(sub, ast.comprehension) and _expr_aliases_names(sub.iter, aliases):
                    for nm in _iter_bound_names(sub.target):
                        if nm not in aliases:
                            aliases.add(nm)
                            changed = True
                elif isinstance(sub, ast.With):
                    for item in sub.items:
                        if item.optional_vars is not None and _expr_aliases_names(item.context_expr, aliases):
                            for nm in _iter_bound_names(item.optional_vars):
                                if nm not in aliases:
                                    aliases.add(nm)
                                    changed = True
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    # Propagate container/object root whenever an alias is inserted via an unapproved
                    # method call (e.g. `lst.append(mu0_oof)`, `d.setdefault("x", mu0_oof)`, `d.update(...)`),
                    # never tainting module namespaces of approved read-only callees like `np.asarray`!
                    callee_m = _dotted_callee_name(sub.func)
                    if callee_m not in allowed_readonly_callees and (
                        any(_expr_aliases_names(a, aliases) for a in sub.args)
                        or any(_expr_aliases_names(kw.value, aliases) for kw in sub.keywords)
                    ):
                        rnm = _root_name(sub.func.value)
                        if rnm is not None and rnm not in aliases:
                            aliases.add(rnm)
                            changed = True
                elif isinstance(sub, ast.Match) and _expr_aliases_names(sub.subject, aliases):
                    # Propagate structural pattern captures (`match mu0_oof: case leak: ...`, P2-01D)
                    for mc in sub.cases:
                        for nm in _collect_all_bound_names(mc.pattern):
                            if nm not in aliases:
                                aliases.add(nm)
                                changed = True
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    # Propagate default-arg parameters bound from an alias (`def f(x=mu0_oof): ...`)
                    pos_args = list(sub.args.posonlyargs) + list(sub.args.args)
                    n_def = len(sub.args.defaults)
                    if n_def:
                        for arg_node, def_val in zip(pos_args[-n_def:], sub.args.defaults, strict=True):
                            if _expr_aliases_names(def_val, aliases) and arg_node.arg not in aliases:
                                aliases.add(arg_node.arg)
                                changed = True
                    for kw_arg, kw_def in zip(sub.args.kwonlyargs, sub.args.kw_defaults, strict=True):
                        if kw_def is not None and _expr_aliases_names(kw_def, aliases) and kw_arg.arg not in aliases:
                            aliases.add(kw_arg.arg)
                            changed = True
                    # Propagate nested helper/generator names that return or yield an alias
                    # (`def f(): return mu0_oof`, `def g(): yield mu0_oof`, `yield from [mu0_oof]`, P2-01D)
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if any(
                            isinstance(ret, (ast.Return, ast.Yield, ast.YieldFrom))
                            and ret.value is not None
                            and _expr_aliases_names(ret.value, aliases)
                            for ret in ast.walk(sub)
                        ):
                            if sub.name not in aliases:
                                aliases.add(sub.name)
                                changed = True

    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.AugAssign):
                # Reject ANY in-place augmented assignment on an alias, slice, or container-held alias
                # (closes Astra #2c `leak = mu0_oof; leak *= 0.0`!).
                if _expr_aliases_names(sub.target, aliases):
                    return True
            elif isinstance(sub, ast.Subscript) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                if _expr_aliases_names(sub.value, aliases):
                    return True
            elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                if _expr_aliases_names(sub.value, aliases):
                    return True
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Attribute) and _expr_aliases_names(sub.func.value, aliases):
                    if sub.func.attr not in allowed_readonly_methods:
                        return True
                elif _expr_aliases_names(sub.func, aliases):
                    # Reject calls to stored bound mutators (`m = mu0_oof.fill; m(0.0)`) or
                    # lambdas/nested defs returning aliases (`f = lambda: mu0_oof; f()[:] = 0.0`, P2-01D)!
                    return True
                for kw in sub.keywords:
                    if kw.arg == "out" and _expr_aliases_names(kw.value, aliases):
                        return True
                direct_alias_arg = any(_expr_aliases_names(a, aliases) for a in sub.args) or any(
                    _expr_aliases_names(kw.value, aliases) for kw in sub.keywords
                )
                if direct_alias_arg:
                    callee = _dotted_callee_name(sub.func)
                    if callee not in allowed_readonly_callees:
                        return True
                    # Reject starred `*args` / `**kwargs` unpacking AND excess positional args
                    # (closes Astra #2c positional NumPy output arg `np.clip(mu0_oof, 0.0, 0.0, mu0_oof)`!).
                    if any(isinstance(a, ast.Starred) for a in sub.args) or any(kw.arg is None for kw in sub.keywords):
                        return True
                    if len(sub.args) > allowed_readonly_callees[callee]:
                        return True
    return False


def _is_safe_attr_name(name: str) -> bool:
    """True iff `name` is a non-empty, non-oracle, non-reflection attribute identifier."""
    return (
        isinstance(name, str)
        and bool(name)
        and name not in ("metadata", "getattr")
        and not _forbidden_name(name)
        and name not in _ORACLE_ATTRS_ANY_RECEIVER
        and name not in _ORACLE_ALL_METADATA_KEYS
        and name not in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS
        and name not in _FORBIDDEN_BARE_BUILTINS
    )


def _extract_safe_str_vars_from_iter(
    target: ast.AST,
    iter_expr: ast.AST,
    *,
    allow_enumerate: bool = True,
) -> set[str]:
    """Return bound variable names proven to iterate solely over safe constant string literals."""
    safe_vars: set[str] = set()
    if isinstance(target, ast.Name) and isinstance(iter_expr, (ast.Tuple, ast.List, ast.Set)):
        if iter_expr.elts and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) and _is_safe_attr_name(e.value)
            for e in iter_expr.elts
        ):
            safe_vars.add(target.id)
    elif (
        allow_enumerate
        and isinstance(target, ast.Tuple)
        and len(target.elts) == 2
        and isinstance(target.elts[1], ast.Name)
        and isinstance(iter_expr, ast.Call)
        and isinstance(iter_expr.func, ast.Name)
        and iter_expr.func.id == "enumerate"
        and len(iter_expr.args) in (1, 2)
        and not iter_expr.keywords
        and isinstance(iter_expr.args[0], (ast.Tuple, ast.List, ast.Set))
    ):
        seq = iter_expr.args[0]
        if seq.elts and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) and _is_safe_attr_name(e.value)
            for e in seq.elts
        ):
            safe_vars.add(target.elts[1].id)
    elif isinstance(target, ast.Tuple) and isinstance(iter_expr, (ast.Tuple, ast.List)) and iter_expr.elts:
        if all(isinstance(row, (ast.Tuple, ast.List)) and len(row.elts) == len(target.elts) for row in iter_expr.elts):
            for idx, tgt_el in enumerate(target.elts):
                if isinstance(tgt_el, ast.Name) and all(
                    isinstance(row.elts[idx], ast.Constant)
                    and isinstance(row.elts[idx].value, str)
                    and _is_safe_attr_name(row.elts[idx].value)
                    for row in iter_expr.elts
                ):
                    safe_vars.add(tgt_el.id)
    return safe_vars


_SCOPED_BARRIERS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _collect_all_bound_names(node: ast.AST) -> set[str]:
    """Return EVERY variable name bound/shadowed/imported/deleted ANYWHERE inside `node`,
    including structural match patterns (`MatchAs`/`MatchStar`/`MatchMapping.rest`),
    assignment expressions (`NamedExpr` even inside comprehensions), comprehension targets,
    and function parameters (closes M1h P0-D02 builtin-shadowing & scope-escape bypasses!)."""
    out: set[str] = set()
    for ln in ast.walk(node):
        if isinstance(ln, ast.Assign):
            for t in ln.targets:
                out.update(_iter_bound_names(t))
        elif isinstance(ln, (ast.AnnAssign, ast.AugAssign)):
            out.update(_iter_bound_names(ln.target))
        elif isinstance(ln, ast.NamedExpr):
            out.update(_iter_bound_names(ln.target))
        elif isinstance(ln, (ast.For, ast.AsyncFor)):
            out.update(_iter_bound_names(ln.target))
        elif isinstance(ln, ast.comprehension):
            out.update(_iter_bound_names(ln.target))
        elif isinstance(ln, (ast.With, ast.AsyncWith)):
            for item in ln.items:
                if item.optional_vars is not None:
                    out.update(_iter_bound_names(item.optional_vars))
        elif isinstance(ln, ast.ExceptHandler):
            if ln.name:
                out.add(ln.name)
        elif isinstance(ln, (ast.Import, ast.ImportFrom)):
            for al in ln.names:
                out.add(al.asname or al.name.split(".")[0])
        elif isinstance(ln, ast.Delete):
            for t in ln.targets:
                out.update(_iter_bound_names(t))
        elif isinstance(ln, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(ln.name)
        elif isinstance(ln, ast.arg):
            out.add(ln.arg)
        elif isinstance(ln, ast.MatchAs):
            if ln.name:
                out.add(ln.name)
        elif isinstance(ln, ast.MatchStar):
            if ln.name:
                out.add(ln.name)
        elif isinstance(ln, ast.MatchMapping):
            if ln.rest:
                out.add(ln.rest)
    return out


_FROZEN_RUN_OUTER_FOLD_WORKER_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def _run_outer_fold_worker(fold_kwargs: dict[str, Any]) -> _OuterFoldResult:\n"
        "    return _ORIG_FIT_OUTER_FOLD_UNIVERSE(**fold_kwargs)\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_EXECUTE_OUTER_FOLD_UNIVERSES_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def _execute_outer_fold_universes(\n"
        "    fold_kwargs_list: list[dict[str, Any]],\n"
        "    *,\n"
        "    n_fold_jobs: int,\n"
        ") -> tuple[list[_OuterFoldResult], str, str | None]:\n"
        "    K = len(fold_kwargs_list)\n"
        "    eff_jobs = max(1, min(int(n_fold_jobs), K))\n"
        "    if eff_jobs <= 1 or _fit_outer_fold_universe is not _ORIG_FIT_OUTER_FOLD_UNIVERSE:\n"
        "        return [_fit_outer_fold_universe(**kw) for kw in fold_kwargs_list], 'sequential', None\n"
        "    thread_env_keys = (\n"
        "        'OPENBLAS_NUM_THREADS',\n"
        "        'OMP_NUM_THREADS',\n"
        "        'MKL_NUM_THREADS',\n"
        "        'VECLIB_MAXIMUM_THREADS',\n"
        "        'NUMEXPR_NUM_THREADS',\n"
        "    )\n"
        "    saved_env = {k: os.environ.get(k) for k in thread_env_keys}\n"
        "    pool: ProcessPoolExecutor | None = None\n"
        "    fallback_reason: str | None = None\n"
        "    try:\n"
        "        for k in thread_env_keys:\n"
        "            os.environ[k] = '1'\n"
        "        ctx = mp.get_context('spawn')\n"
        "        pool = ProcessPoolExecutor(\n"
        "            max_workers=eff_jobs,\n"
        "            mp_context=ctx,\n"
        "            initializer=_init_outer_fold_worker,\n"
        "        )\n"
        "        pool.submit(_worker_startup_probe).result()\n"
        "    except (OSError, PermissionError, RuntimeError) as exc:\n"
        "        if pool is not None:\n"
        "            pool.shutdown(wait=False, cancel_futures=True)\n"
        "            pool = None\n"
        "        fallback_reason = f'{type(exc).__name__}: {exc}'\n"
        "    try:\n"
        "        if pool is not None:\n"
        "            with pool:\n"
        "                results = list(pool.map(_run_outer_fold_worker, fold_kwargs_list))\n"
        "            return results, 'process_spawn', None\n"
        "        return (\n"
        "            [_fit_outer_fold_universe(**kw) for kw in fold_kwargs_list],\n"
        "            'sequential_fallback',\n"
        "            fallback_reason,\n"
        "        )\n"
        "    finally:\n"
        "        for k, prev in saved_env.items():\n"
        "            if prev is None:\n"
        "                os.environ.pop(k, None)\n"
        "            else:\n"
        "                os.environ[k] = prev\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_FOLD_DISPATCH_ASSIGN_AST: str = ast.dump(
    ast.parse(
        "fold_results, fold_parallel_backend, fold_parallel_fallback_reason = _execute_outer_fold_universes(\n"
        "    fold_kwargs_list,\n"
        "    n_fold_jobs=int(getattr(self, 'n_fold_jobs', 1)),\n"
        ")\n"
    ).body[0],
    include_attributes=False,
)
_FROZEN_FOLD_FALLBACK_IF_AST: str = ast.dump(
    ast.parse(
        "if fold_parallel_fallback_reason is not None:\n"
        "    all_fallbacks.append(\n"
        "        {\n"
        "            'stage': 'outer_fold_dispatch',\n"
        "            'candidate': 'process_spawn',\n"
        "            'reason': fold_parallel_fallback_reason,\n"
        "        }\n"
        "    )\n"
    ).body[0],
    include_attributes=False,
)
_FROZEN_FOLD_FOR_TARGET_AST: str = ast.dump(
    ast.parse("for (k, va, bf_va), fk in x: pass").body[0].target, include_attributes=False  # type: ignore[attr-defined]
)
_FROZEN_FOLD_FOR_ITER_AST: str = ast.dump(
    ast.parse("zip(fold_meta, fold_results, strict=True)").body[0].value, include_attributes=False  # type: ignore[attr-defined]
)
_FROZEN_FOLD_META_INIT_AST: str = ast.dump(
    ast.parse("fold_meta: list[tuple[int, np.ndarray, _BlockBundle]] = []").body[0], include_attributes=False
)
_FROZEN_FOLD_KWARGS_INIT_AST: str = ast.dump(
    ast.parse("fold_kwargs_list: list[dict[str, Any]] = []").body[0], include_attributes=False
)
_FROZEN_FOLD_META_APPEND_AST: str = ast.dump(
    ast.parse("fold_meta.append((k, va, bf_va))").body[0], include_attributes=False
)
_FROZEN_E_OOF_ASSIGN_AST: str = ast.dump(
    ast.parse("e_oof[va], e_qf[k] = fk.e_va, fk.e_q").body[0], include_attributes=False
)
_FROZEN_E_OOF_RAW_ASSIGN_AST: str = ast.dump(
    ast.parse("e_oof_raw[va] = fk.e_va_raw if fk.e_va_raw is not None else fk.e_va").body[0],
    include_attributes=False,
)
_FROZEN_ALPHA_IF_AST: str = ast.dump(
    ast.parse(
        "if fk.alpha0_va is not None and fk.alpha1_va is not None:\n"
        "    alpha0_oof[va] = fk.alpha0_va\n"
        "    alpha1_oof[va] = fk.alpha1_va\n"
    ).body[0],
    include_attributes=False,
)
_FROZEN_MU0_ASSIGN_AST: str = ast.dump(
    ast.parse("mu0_oof[va], mu0_qf[k] = fk.mu0_va, fk.mu0_q").body[0], include_attributes=False
)
_FROZEN_MU1_ASSIGN_AST: str = ast.dump(
    ast.parse("mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q").body[0], include_attributes=False
)
_FROZEN_CONSUMER_PREFIXES: tuple[tuple[str, ...], ...] = (
    (
        _FROZEN_E_OOF_ASSIGN_AST,
        _FROZEN_ALPHA_IF_AST,
        _FROZEN_MU0_ASSIGN_AST,
        _FROZEN_MU1_ASSIGN_AST,
    ),
    (
        _FROZEN_E_OOF_ASSIGN_AST,
        _FROZEN_E_OOF_RAW_ASSIGN_AST,
        _FROZEN_ALPHA_IF_AST,
        _FROZEN_MU0_ASSIGN_AST,
        _FROZEN_MU1_ASSIGN_AST,
    ),
)
# P0-02B / P0-02C: Atomic normalized AST SHA-256 commitments per reviewed `unified_v3.py` revision:
#   (ofr_cls_sha, fit_outer_fold_universe_sha, fit_valid_study_sha, honest_tmle_sha, tmle_arm_exact_sha)
# Authenticates the COMPLETE reviewed producer, argument-construction loop, dispatch, consumer loop,
# EVERY pre-loop & post-loop statement inside `_fit_valid_study`, AND both TMLE helper callees atomically!
# Leaves ZERO unauthenticated statements anywhere in the `mu0_oof`/`mu1_oof`/`mu0_qf`/`mu1_qf` lifecycle.
_FROZEN_UNIFIED_V3_TRUSTED_REGION_TUPLES: frozenset[tuple[str, str, str, str, str]] = frozenset(
    {
        # V35_BASE @ f6421215 / c8370880
        (
            "b4e63266c68976582ca9cc5cd41c957f2597a6ba8765f7b6ec00cee802e2d069",
            "b9e02b2a53ad02cb0565de71076ef0f27ab959036d3fa9f8ba791b1ea40eded9",
            "5bd36a8d1bc1a088dfb82deba25e6d0d81bf60cd9af0f7361b4820e7298362af",
            "c49fc0582b6d9aae2b3fe73f74140f4f215de9b97b0937e227ee60226aa0484c",
            "932e9ab98fd2a47e1bf574ab09e4f1db2e2c24da94ab6f0444c80a8c4c9cfd0f",
        ),
        # R9 M3 @ 14895d96
        (
            "c119ef29e0d1d75729f894c3cd8e67826fc733268b4b0a06e962cf943fe50233",
            "03e12745aca5b8a0b2ddc50038b7d2e4c8c1546d360d69c49f33eed241419259",
            "04a2c02226220bf9fa0d29d16b993b6b24232822f0bce11a3883fadbe75b8013",
            "c49fc0582b6d9aae2b3fe73f74140f4f215de9b97b0937e227ee60226aa0484c",
            "932e9ab98fd2a47e1bf574ab09e4f1db2e2c24da94ab6f0444c80a8c4c9cfd0f",
        ),
        # R9 M3b @ c3a5630d (reviewed P1-02B/P1-03B/P2-03B producer diff)
        (
            "c119ef29e0d1d75729f894c3cd8e67826fc733268b4b0a06e962cf943fe50233",
            "51aebc70a2b29a9315ce6f8e7abaca18d9581f8b6fda4baa7a9da4b4175f7b67",
            "d7b6ab4e10ee263b539b6087aa77a558170204f510929026fd0eda5d9453b9fc",
            "c49fc0582b6d9aae2b3fe73f74140f4f215de9b97b0937e227ee60226aa0484c",
            "932e9ab98fd2a47e1bf574ab09e4f1db2e2c24da94ab6f0444c80a8c4c9cfd0f",
        ),
        # R9 M3c @ 7ee4de96 / 7efe116e (reviewed Iter-5 producer diff)
        (
            "c119ef29e0d1d75729f894c3cd8e67826fc733268b4b0a06e962cf943fe50233",
            "67cfcd7cbd21f54387ca5061160629dbde49f5c3e997353cbb77f785469eab90",
            "d7b6ab4e10ee263b539b6087aa77a558170204f510929026fd0eda5d9453b9fc",
            "c49fc0582b6d9aae2b3fe73f74140f4f215de9b97b0937e227ee60226aa0484c",
            "932e9ab98fd2a47e1bf574ab09e4f1db2e2c24da94ab6f0444c80a8c4c9cfd0f",
        ),
        # R9 M3d @ b766d140 (reviewed Audit #2c Iter-5b P1-01C/P2-01C/P2-03C/P2-04C diff)
        (
            "c119ef29e0d1d75729f894c3cd8e67826fc733268b4b0a06e962cf943fe50233",
            "8ef2b44f4fcdfec519a650c4abeb49ef33a31ce72ba04a98ca06fe0460121693",
            "f75d94800a8742e7b7a33ecc7e5b95574bdd206c4ddf01e1cf7c0df2f8745424",
            "c49fc0582b6d9aae2b3fe73f74140f4f215de9b97b0937e227ee60226aa0484c",
            "932e9ab98fd2a47e1bf574ab09e4f1db2e2c24da94ab6f0444c80a8c4c9cfd0f",
        ),
    }
)
_FROZEN_POST_LOOP_WRITES_CHECK_SHA256: str = (
    "7268e6b9c5911d7eb1603f187bf9c4607cf0f4d721011b89f718ef2a802b80bb"
)
_FROZEN_POST_LOOP_COMPLETENESS_FOR_SHA256: str = (
    "47c6b4850a389072b8c978a27b34390f6b46ed21f54ef93ad458df838ee4e532"
)
_FROZEN_ARM_INIT_ASTS: dict[str, str] = {
    "mu0_oof": ast.dump(ast.parse("mu0_oof = np.full(n, np.nan, dtype=np.float64)").body[0], include_attributes=False),
    "mu1_oof": ast.dump(ast.parse("mu1_oof = np.full(n, np.nan, dtype=np.float64)").body[0], include_attributes=False),
    "mu0_qf": ast.dump(ast.parse("mu0_qf = np.full((K, n_q), np.nan, dtype=np.float64)").body[0], include_attributes=False),
    "mu1_qf": ast.dump(ast.parse("mu1_qf = np.full((K, n_q), np.nan, dtype=np.float64)").body[0], include_attributes=False),
}
_FROZEN_OFR_RETURN_CORE_KWARG_ASTS: dict[str, str] = {
    "e_va": ast.dump(ast.parse("e_va", mode="eval").body, include_attributes=False),
    "e_q": ast.dump(ast.parse("e_q", mode="eval").body, include_attributes=False),
    "mu0_va": ast.dump(ast.parse("mu0_va_s * y_scale_k + y_loc_k", mode="eval").body, include_attributes=False),
    "mu1_va": ast.dump(ast.parse("mu1_va_s * y_scale_k + y_loc_k", mode="eval").body, include_attributes=False),
    "mu0_q": ast.dump(ast.parse("mu0_q_s * y_scale_k + y_loc_k", mode="eval").body, include_attributes=False),
    "mu1_q": ast.dump(ast.parse("mu1_q_s * y_scale_k + y_loc_k", mode="eval").body, include_attributes=False),
    "delta_va": ast.dump(ast.parse("delta_va_s * y_scale_k", mode="eval").body, include_attributes=False),
    "delta_q": ast.dump(ast.parse("delta_q_s * y_scale_k", mode="eval").body, include_attributes=False),
}
_FROZEN_DISPATCH_DICT_CORE_ASTS: dict[str, str] = {
    "fold_k": ast.dump(ast.parse("k", mode="eval").body, include_attributes=False),
    "bf_tr": ast.dump(ast.parse("bf_tr", mode="eval").body, include_attributes=False),
    "bf_va": ast.dump(ast.parse("bf_va", mode="eval").body, include_attributes=False),
    "bf_q": ast.dump(ast.parse("bf_q", mode="eval").body, include_attributes=False),
    "A_tr_int": ast.dump(ast.parse("a_int[tr]", mode="eval").body, include_attributes=False),
    "Y_tr_raw": ast.dump(ast.parse("y_raw[tr]", mode="eval").body, include_attributes=False),
    "t_tr_norm": ast.dump(
        ast.parse("t_norm_ctx[tr] if t_norm_ctx is not None else None", mode="eval").body,
        include_attributes=False,
    ),
    "ev_tr": ast.dump(
        ast.parse("ev_ctx[tr] if ev_ctx is not None else None", mode="eval").body,
        include_attributes=False,
    ),
    "outcome_type": ast.dump(ast.parse("ot", mode="eval").body, include_attributes=False),
    "mode": ast.dump(ast.parse("self._mode", mode="eval").body, include_attributes=False),
    "seed": ast.dump(ast.parse("seed", mode="eval").body, include_attributes=False),
}
_POST_LOOP_ARM_READONLY_CALLEES: dict[str, int] = {
    "np.asarray": 1,
    "np.all": 1,
    "np.isfinite": 1,
    "np.mean": 1,
    "np.std": 1,
    "np.var": 1,
    "np.min": 1,
    "np.max": 1,
    "np.clip": 3,
    "len": 1,
    "_honest_tmle_ate_and_ci": 6,
}
_TMLE_HELPER_READONLY_CALLEES: dict[str, int] = {
    "_tmle_arm_exact": 4,
    "np.clip": 3,
    "np.mean": 1,
    "np.sum": 1,
    "np.asarray": 1,
    "np.all": 1,
    "np.isfinite": 1,
    "len": 1,
}
_FROZEN_DATACLASS_DEC_AST: str = ast.dump(ast.parse("@dataclass\nclass _X: pass").body[0].decorator_list[0], include_attributes=False)  # type: ignore[attr-defined]
_FROZEN_FROZEN_DATACLASS_DEC_AST: str = ast.dump(ast.parse("@dataclass(frozen=True)\nclass _X: pass").body[0].decorator_list[0], include_attributes=False)  # type: ignore[attr-defined]


def _has_exact_abs_import(tree: ast.Module, module: str, name: str, asname: str | None = None) -> bool:
    """True iff `tree` contains exact top-level absolute `from <module> import <name> [as <asname>]` (level == 0)."""
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module == module:
            for al in stmt.names:
                if al.name == name and al.asname == asname:
                    return True
    return False


def _has_exact_bare_import(tree: ast.Module, name: str, asname: str | None = None) -> bool:
    """True iff `tree` contains exact top-level `import <name> [as <asname>]`."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                if al.name == name and al.asname == asname:
                    return True
    return False


def _allowed_fold_result_attr_nodes(
    tree: ast.AST,
    fpath: Path,
    oracle_aliases: frozenset[str],
    all_bound_names: frozenset[str],
) -> set[int]:
    """Return exact validated AST node ids of `fk.mu0_q` / `fk.mu1_q` STRICTLY when the COMPLETE
    producer-to-consumer region in `unified_v3.py` matches the reviewed frozen normalized AST (M1j P0-D02):
      - Builtins `zip`, `list`, `int`, `len`, `max`, `min`, `type` are NEVER bound/shadowed anywhere in the module;
      - Exact absolute import provenance verified for `from concurrent.futures import ProcessPoolExecutor`,
        `from dataclasses import dataclass`, `import multiprocessing as mp`, and `import os`;
      - Every producer/dispatch/pool symbol is bound EXACTLY ONCE across the entire module AST, with ZERO
        decorators on `_fit_outer_fold_universe`, `_run_outer_fold_worker`, `_execute_outer_fold_universes`,
        `_OutsideInCausalPipelineBase`, and `_fit_valid_study` (and ONLY `@dataclass` on `_OuterFoldResult`);
      - `_OuterFoldResult` has zero bases and strictly annotated dataclass fields (no methods/overrides);
      - `_fit_outer_fold_universe` returns ONLY `_OuterFoldResult(...)`;
      - `_run_outer_fold_worker` and `_execute_outer_fold_universes` match their EXACT frozen normalized ASTs;
      - Inside `_OutsideInCausalPipelineBase._fit_valid_study`:
        * `fold_meta` and `fold_kwargs_list` are EACH bound EXACTLY ONCE (initialized to `[]`), appear ONLY in
          their exact 3 reviewed AST positions (init, adjacent `.append(...)` at the tail of the single fold-prep
          `for` loop immediately preceding dispatch, and dispatch/consumer `zip`), killing `fold_kwargs_list.reverse()`,
          `fold_meta.reverse()`, or any job/metadata reordering;
        * `fold_results` and `fk` are EACH bound EXACTLY ONCE across the ENTIRE `_fit_valid_study` function
          (killing pre-dispatch binding of `fk` or `match` capture of `fold_results`!);
        * Exact frozen dispatch -> immediate frozen fallback `if` -> immediate frozen `for (k, va, bf_va), fk in zip(...)`;
        * Consumer loop body starts with an EXACT reviewed frozen statement prefix up through `mu0_oof`/`mu1_oof`,
          has empty `orelse`, ZERO bindings of `k`/`va`/`bf_va`/`fk` anywhere in the loop body, ZERO writes/method
          mutations on `fk`, `fk.*`, `va`, or `mu0_oof`/`mu1_oof`/`mu0_qf`/`mu1_qf` outside the two exact frozen
          arm assignments!"""
    if fpath.name != "unified_v3.py" or not isinstance(tree, ast.Module):
        return set()
    if any(b in all_bound_names for b in ("zip", "list", "int", "len", "max", "min", "type")) or "fk" in oracle_aliases:
        return set()

    # Exact absolute import provenance for ProcessPoolExecutor, dataclass, mp, & os (closes Astra #1i (viii)!)
    if not (
        _has_exact_abs_import(tree, "concurrent.futures", "ProcessPoolExecutor", None)
        and _has_exact_abs_import(tree, "dataclasses", "dataclass", None)
        and _has_exact_bare_import(tree, "multiprocessing", "mp")
        and _has_exact_bare_import(tree, "os", None)
    ):
        return set()

    # Every producer, dispatch, worker, dataclass, TMLE helper, & pool symbol MUST be bound EXACTLY ONCE across the ENTIRE module AST!
    for sym in (
        "_OuterFoldResult",
        "_fit_outer_fold_universe",
        "_ORIG_FIT_OUTER_FOLD_UNIVERSE",
        "_run_outer_fold_worker",
        "_execute_outer_fold_universes",
        "_OutsideInCausalPipelineBase",
        "_honest_tmle_ate_and_ci",
        "_tmle_arm_exact",
        "ProcessPoolExecutor",
        "dataclass",
        "mp",
        "os",
        "_worker_startup_probe",
        "_init_outer_fold_worker",
    ):
        if _count_bindings_in_node(tree, sym) != 1:
            return set()

    top_classes: dict[str, ast.ClassDef] = {}
    top_funcs: dict[str, ast.FunctionDef] = {}
    orig_fit_bound = False
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            top_classes[stmt.name] = stmt
        elif isinstance(stmt, ast.FunctionDef):
            top_funcs[stmt.name] = stmt
        elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
            if stmt.value.id == "_fit_outer_fold_universe" and any(
                isinstance(t, ast.Name) and t.id == "_ORIG_FIT_OUTER_FOLD_UNIVERSE" for t in stmt.targets
            ):
                orig_fit_bound = True

    ofr_cls = top_classes.get("_OuterFoldResult")
    pipe_cls = top_classes.get("_OutsideInCausalPipelineBase")
    v35_cls = top_classes.get("UnifiedCausalPipelineV35")
    fit_fn = top_funcs.get("_fit_outer_fold_universe")
    worker_fn = top_funcs.get("_run_outer_fold_worker")
    exec_fn = top_funcs.get("_execute_outer_fold_universes")
    tmle_fn = top_funcs.get("_honest_tmle_ate_and_ci")
    tmle_arm_fn = top_funcs.get("_tmle_arm_exact")
    if (
        ofr_cls is None
        or pipe_cls is None
        or v35_cls is None
        or fit_fn is None
        or worker_fn is None
        or exec_fn is None
        or tmle_fn is None
        or tmle_arm_fn is None
        or not orig_fit_bound
    ):
        return set()
    # Zero decorators on producer/worker/executor/base-class/TMLE helpers & exact @dataclass on _OuterFoldResult
    if (
        fit_fn.decorator_list
        or worker_fn.decorator_list
        or exec_fn.decorator_list
        or pipe_cls.decorator_list
        or tmle_fn.decorator_list
        or tmle_arm_fn.decorator_list
    ):
        return set()
    # Verify `_honest_tmle_ate_and_ci` and `_tmle_arm_exact` never mutate/alias-write their arm prediction arrays
    if _stmts_mutate_or_escape_aliases(
        tmle_fn.body,
        frozenset({"mu0_oof", "mu1_oof"}),
        allowed_readonly_callees=_TMLE_HELPER_READONLY_CALLEES,
    ):
        return set()
    if _stmts_mutate_or_escape_aliases(
        tmle_arm_fn.body,
        frozenset({"mu_init"}),
        allowed_readonly_callees=_TMLE_HELPER_READONLY_CALLEES,
        allowed_readonly_methods=frozenset({"copy"}),
    ):
        return set()
    if len(ofr_cls.decorator_list) != 1 or ast.dump(ofr_cls.decorator_list[0], include_attributes=False) != _FROZEN_DATACLASS_DEC_AST:
        return set()
    if ofr_cls.bases:
        return set()
    # Require `_OuterFoldResult` body to consist strictly of optional leading docstring + field AnnAssigns (no methods!)
    ofr_body = ofr_cls.body
    if (
        ofr_body
        and isinstance(ofr_body[0], ast.Expr)
        and isinstance(ofr_body[0].value, ast.Constant)
        and isinstance(ofr_body[0].value.value, str)
    ):
        ofr_body = ofr_body[1:]
    if not ofr_body or not all(isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) for s in ofr_body):
        return set()
    ann_fields = {s.target.id for s in ofr_body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
    if not {"e_va", "e_q", "mu0_va", "mu1_va", "mu0_q", "mu1_q"}.issubset(ann_fields):
        return set()

    fit_rets = _direct_returns(fit_fn)
    if not fit_rets or not all(
        isinstance(r.value, ast.Call)
        and isinstance(r.value.func, ast.Name)
        and r.value.func.id == "_OuterFoldResult"
        and not r.value.args
        and all(kw.arg is not None for kw in r.value.keywords)
        for r in fit_rets
    ):
        return set()
    # Defense-in-depth structural check on EVERY `_OuterFoldResult(...)` return (blocks U:15156 arm swap!)
    for r in fit_rets:
        assert isinstance(r.value, ast.Call)
        ret_kw_map: dict[str, ast.AST] = {}
        for kw in r.value.keywords:
            assert kw.arg is not None
            if kw.arg in ret_kw_map:
                return set()
            ret_kw_map[kw.arg] = kw.value
        for req_k, req_ast in _FROZEN_OFR_RETURN_CORE_KWARG_ASTS.items():
            if req_k not in ret_kw_map or ast.dump(ret_kw_map[req_k], include_attributes=False) != req_ast:
                return set()

    # Exact frozen normalized AST authentication of BOTH `_run_outer_fold_worker` AND `_execute_outer_fold_universes`!
    if _strip_leading_docstring_dump(worker_fn) != _FROZEN_RUN_OUTER_FOLD_WORKER_AST:
        return set()
    if _strip_leading_docstring_dump(exec_fn) != _FROZEN_EXECUTE_OUTER_FOLD_UNIVERSES_AST:
        return set()

    # Restrict strictly to undecorated `_OutsideInCausalPipelineBase._fit_valid_study(self, ...)`
    fit_study_methods = [
        stmt
        for stmt in pipe_cls.body
        if isinstance(stmt, ast.FunctionDef)
        and stmt.name == "_fit_valid_study"
        and not stmt.decorator_list
        and stmt.args.args
        and stmt.args.args[0].arg == "self"
    ]
    if len(fit_study_methods) != 1:
        return set()
    fn_node = fit_study_methods[0]

    # Whole-function single-binding invariants for `fold_results`, `fold_meta`, & `fold_kwargs_list`
    # plus zero pre-loop/parameter/in-loop binding of `fk` (closes Astra #1i (vi) pre-dispatch binding of `fk`
    # while allowing benign post-loop diagnostic comprehensions over `fold_results` such as `[fk.arm_cal_diag ...]`).
    for v_single in ("fold_results", "fold_meta", "fold_kwargs_list"):
        if _count_bindings_in_node(fn_node, v_single) != 1:
            return set()
    if _count_bindings_in_node(fn_node.args, "fk") != 0:
        return set()

    # Locate the unique frozen dispatch assignment, immediate frozen fallback `if`, and immediate frozen `for` loop!
    assign_idx: int | None = None
    for_idx: int | None = None
    for idx, stmt in enumerate(fn_node.body):
        if ast.dump(stmt, include_attributes=False) == _FROZEN_FOLD_DISPATCH_ASSIGN_AST:
            if assign_idx is not None:
                return set()
            assign_idx = idx
        elif (
            isinstance(stmt, ast.For)
            and ast.dump(stmt.target, include_attributes=False) == _FROZEN_FOLD_FOR_TARGET_AST
            and ast.dump(stmt.iter, include_attributes=False) == _FROZEN_FOLD_FOR_ITER_AST
        ):
            if for_idx is not None:
                return set()
            for_idx = idx

    if assign_idx is None or for_idx is None or assign_idx < 1 or for_idx != assign_idx + 2:
        return set()
    if ast.dump(fn_node.body[assign_idx + 1], include_attributes=False) != _FROZEN_FOLD_FALLBACK_IF_AST:
        return set()

    # Verify exact 1-to-1 correspondence & zero mutation of `fold_meta` and `fold_kwargs_list` before dispatch
    # (closes Astra #1i (i) reversing `fold_kwargs_list` / `fold_meta` before U:14179!):
    # Each MUST appear as `ast.Name` EXACTLY 3 times across all of `_fit_valid_study`:
    #   (1) init `= []`, (2) adjacent `.append(...)` at the end of `fn_node.body[assign_idx - 1]` (prep `for` loop),
    #   (3) dispatch `_execute_outer_fold_universes(fold_kwargs_list, ...)` / `zip(fold_meta, fold_results, strict=True)`.
    prep_for = fn_node.body[assign_idx - 1]
    if not isinstance(prep_for, ast.For) or len(prep_for.body) < 2:
        return set()
    meta_app_stmt, kw_app_stmt = prep_for.body[-2], prep_for.body[-1]
    if ast.dump(meta_app_stmt, include_attributes=False) != _FROZEN_FOLD_META_APPEND_AST:
        return set()
    if not (
        isinstance(kw_app_stmt, ast.Expr)
        and isinstance(kw_app_stmt.value, ast.Call)
        and isinstance(kw_app_stmt.value.func, ast.Attribute)
        and kw_app_stmt.value.func.attr == "append"
        and isinstance(kw_app_stmt.value.func.value, ast.Name)
        and kw_app_stmt.value.func.value.id == "fold_kwargs_list"
        and len(kw_app_stmt.value.args) == 1
        and isinstance(kw_app_stmt.value.args[0], ast.Dict)
        and not kw_app_stmt.value.keywords
    ):
        return set()
    # Defense-in-depth structural check on `fold_kwargs_list.append({...})` (blocks U:16806 bf_va reversal!)
    kw_dict = kw_app_stmt.value.args[0]
    assert isinstance(kw_dict, ast.Dict)
    disp_map: dict[str, ast.AST] = {}
    for dk, dv in zip(kw_dict.keys, kw_dict.values, strict=True):
        if dk is None or not (isinstance(dk, ast.Constant) and isinstance(dk.value, str)) or dk.value in disp_map:
            return set()
        disp_map[dk.value] = dv
    for req_k, req_ast in _FROZEN_DISPATCH_DICT_CORE_ASTS.items():
        if req_k not in disp_map or ast.dump(disp_map[req_k], include_attributes=False) != req_ast:
            return set()

    meta_init_stmts = [s for s in fn_node.body[: assign_idx - 1] if ast.dump(s, include_attributes=False) == _FROZEN_FOLD_META_INIT_AST]
    kw_init_stmts = [s for s in fn_node.body[: assign_idx - 1] if ast.dump(s, include_attributes=False) == _FROZEN_FOLD_KWARGS_INIT_AST]
    if len(meta_init_stmts) != 1 or len(kw_init_stmts) != 1:
        return set()
    all_meta_names = [n for n in ast.walk(fn_node) if isinstance(n, ast.Name) and n.id == "fold_meta"]
    all_kw_names = [n for n in ast.walk(fn_node) if isinstance(n, ast.Name) and n.id == "fold_kwargs_list"]
    if len(all_meta_names) != 3 or len(all_kw_names) != 3:
        return set()

    # ZERO references or bindings to `fold_results` before dispatch, AND zero bindings to `fk` anywhere before the loop!
    for pre_stmt in fn_node.body[:assign_idx]:
        if any(isinstance(n, ast.Name) and n.id == "fold_results" for n in ast.walk(pre_stmt)):
            return set()
    for pre_loop_stmt in fn_node.body[:for_idx]:
        if _count_bindings_in_node(pre_loop_stmt, "fk") != 0:
            return set()
    for_stmt = fn_node.body[for_idx]
    assert isinstance(for_stmt, ast.For)
    if for_stmt.orelse:
        return set()

    # P0-02B / P0-02C: Atomic normalized AST SHA-256 authentication of the COMPLETE reviewed producer
    # (`_OuterFoldResult` + `_fit_outer_fold_universe`), COMPLETE `_fit_valid_study` lifecycle
    # (pre-loop, argument-construction loop, dispatch, consumer loop, completeness checks, & ALL
    # post-loop code!), AND both TMLE helper callees (`_honest_tmle_ate_and_ci`, `_tmle_arm_exact`)!
    region_tuple = (
        _ast_sha256(ofr_cls, strip_docstring=True),
        _ast_sha256(fit_fn, strip_docstring=True),
        _ast_sha256(fn_node, strip_docstring=True),
        _ast_sha256(tmle_fn, strip_docstring=True),
        _ast_sha256(tmle_arm_fn, strip_docstring=True),
    )
    if region_tuple not in _FROZEN_UNIFIED_V3_TRUSTED_REGION_TUPLES:
        return set()
    if len(fn_node.body) <= for_idx + 2:
        return set()
    if _ast_sha256(fn_node.body[for_idx + 1]) != _FROZEN_POST_LOOP_WRITES_CHECK_SHA256:
        return set()
    if _ast_sha256(fn_node.body[for_idx + 2]) != _FROZEN_POST_LOOP_COMPLETENESS_FOR_SHA256:
        return set()

    # Authenticate the EXACT frozen consumer statement prefix up through `mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q`
    # (closes Astra #1i (ii) reversing `va`, (iii) fixing `k`, (iv) overwriting `fk.mu0_va`, (v) zeroing arrays!)
    matched_prefix_len: int | None = None
    for pfx in _FROZEN_CONSUMER_PREFIXES:
        if len(for_stmt.body) >= len(pfx) and all(
            ast.dump(for_stmt.body[i], include_attributes=False) == pfx[i] for i in range(len(pfx))
        ):
            matched_prefix_len = len(pfx)
            break
    if matched_prefix_len is None:
        return set()

    mu0_stmt = for_stmt.body[matched_prefix_len - 2]
    mu1_stmt = for_stmt.body[matched_prefix_len - 1]
    assert isinstance(mu0_stmt, ast.Assign) and isinstance(mu1_stmt, ast.Assign)
    protected_arm_assign_ids = {id(mu0_stmt), id(mu1_stmt)}

    # P0-02B: Whole-`_fit_valid_study` single-binding, pre-loop, in-loop, and post-loop alias/immutability
    # enforcement for `mu0_oof`, `mu1_oof`, `mu0_qf`, `mu1_qf` (closes U:16897 in-loop alias overwrite AND
    # pre-loop / post-loop alias, slice-view, `np.copyto`, or direct overwrite attacks!).
    arm_array_names = frozenset(_FROZEN_ARM_INIT_ASTS.keys())
    for arm_nm, init_ast in _FROZEN_ARM_INIT_ASTS.items():
        if _count_bindings_in_node(fn_node, arm_nm) != 1:
            return set()
        init_hits = [s for s in fn_node.body[: assign_idx - 1] if ast.dump(s, include_attributes=False) == init_ast]
        if len(init_hits) != 1:
            return set()
        pre_refs = [n for s in fn_node.body[:for_idx] for n in ast.walk(s) if isinstance(n, ast.Name) and n.id == arm_nm]
        if len(pre_refs) != 1:
            return set()

    # Check the ENTIRE loop body (including statements AFTER `mu1_oof`!) against ANY rebinding/mutation of
    # `fold_results`, `k`, `va`, `bf_va`, `fk`, `fk.*`, OR ANY reference (Load/Store/Del) to `mu0_oof`/
    # `mu1_oof`/`mu0_qf`/`mu1_qf` outside the two exact frozen arm assignments!
    for loop_st in for_stmt.body:
        if any(isinstance(n, ast.Name) and n.id == "fold_results" for n in ast.walk(loop_st)):
            return set()
        if _collect_all_bound_names(loop_st) & {"k", "va", "bf_va", "fk"}:
            return set()
        for sub in ast.walk(loop_st):
            # Ban ANY attribute write on `fk` (`fk.mu0_va = ...`) or subscript write on `fk.*` (`fk.mu0_va[:] = 0`)
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "fk":
                if isinstance(sub.ctx, (ast.Store, ast.Del)):
                    return set()
            elif (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.ctx, (ast.Store, ast.Del))
                and isinstance(sub.value, ast.Attribute)
                and isinstance(sub.value.value, ast.Name)
                and sub.value.value.id == "fk"
            ):
                return set()
            # Ban ANY subscript/method mutation on `va` (`va.reverse()`, `va[:] = ...`)
            elif isinstance(sub, ast.Subscript) and isinstance(sub.ctx, (ast.Store, ast.Del)) and isinstance(sub.value, ast.Name) and sub.value.id == "va":
                return set()
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and (
                    (isinstance(sub.func.value, ast.Name) and sub.func.value.id in ("va", "fk"))
                    or (
                        isinstance(sub.func.value, ast.Attribute)
                        and isinstance(sub.func.value.value, ast.Name)
                        and sub.func.value.value.id == "fk"
                        and sub.func.attr != "items"
                    )
                )
            ):
                return set()
        # Outside the two frozen mu0/mu1 assignments, disallow ANY reference (including alias reads!) to arm arrays
        if id(loop_st) not in protected_arm_assign_ids:
            if any(isinstance(sub, ast.Name) and sub.id in arm_array_names for sub in ast.walk(loop_st)):
                return set()

    # Post-loop transitive alias & immutability check across ALL statements after `comp_for`!
    if _stmts_mutate_or_escape_aliases(
        fn_node.body[for_idx + 3 :],
        arm_array_names,
        allowed_readonly_callees=_POST_LOOP_ARM_READONLY_CALLEES,
    ):
        return set()

    # Exempt ONLY the exact frozen `fk.mu0_q` and `fk.mu1_q` AST nodes inside the exact two frozen assignments!
    allowed_attr_ids: set[int] = set()
    for arm_st in (mu0_stmt, mu1_stmt):
        assert isinstance(arm_st.value, ast.Tuple) and len(arm_st.value.elts) == 2
        q_attr = arm_st.value.elts[1]
        assert isinstance(q_attr, ast.Attribute) and q_attr.attr in ("mu0_q", "mu1_q")
        allowed_attr_ids.add(id(q_attr))
    return allowed_attr_ids


_FROZEN_BF_SLICE_ROWS_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def slice_rows(self, idx: np.ndarray | slice) -> BlockFeatures:\n"
        "    new_blocks = {\n"
        "        b: np.ascontiguousarray(self.blocks[b][idx], dtype=np.float64) for b in self.block_order\n"
        "    }\n"
        "    new_names = {b: list(self.feature_names[b]) for b in self.block_order}\n"
        "    return BlockFeatures(\n"
        "        blocks=new_blocks,\n"
        "        feature_names=new_names,\n"
        "        block_order=self.block_order,\n"
        "        metadata=dict(self.metadata),\n"
        "    )\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_BFV2_SLICE_ROWS_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def slice_rows(self, idx: np.ndarray | slice) -> BlockFeaturesV2:\n"
        "    new_blocks = {\n"
        "        b: np.ascontiguousarray(self.blocks[b][idx], dtype=np.float64) for b in self.block_order\n"
        "    }\n"
        "    new_names = {b: list(self.feature_names[b]) for b in self.block_order}\n"
        "    return BlockFeaturesV2(\n"
        "        blocks=new_blocks,\n"
        "        feature_names=new_names,\n"
        "        block_order=self.block_order,\n"
        "        metadata=dict(self.metadata),\n"
        "    )\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_MERGE_BLOCK_FEATURES_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def merge_block_features(\n"
        "    base: BlockFeatures,\n"
        "    extra: BlockFeatures,\n"
        "    *,\n"
        "    insert_after: str | None = 'text_numeric',\n"
        ") -> BlockFeatures:\n"
        "    if base.n_samples != extra.n_samples:\n"
        "        raise ValueError(\n"
        "            f'Row count mismatch merging BlockFeatures: base={base.n_samples}, extra={extra.n_samples}'\n"
        "        )\n"
        "    new_blocks = {b: base.blocks[b] for b in base.block_order}\n"
        "    new_names = {b: list(base.feature_names[b]) for b in base.block_order}\n"
        "    extra_new_order: list[str] = []\n"
        "    for b in extra.block_order:\n"
        "        new_blocks[b] = extra.blocks[b]\n"
        "        new_names[b] = list(extra.feature_names[b])\n"
        "        if b not in base.block_order:\n"
        "            extra_new_order.append(b)\n"
        "    if insert_after is not None and insert_after in base.block_order:\n"
        "        pos = base.block_order.index(insert_after) + 1\n"
        "        merged_order = (\n"
        "            base.block_order[:pos] + tuple(extra_new_order) + base.block_order[pos:]\n"
        "        )\n"
        "    else:\n"
        "        merged_order = base.block_order + tuple(extra_new_order)\n"
        "    merged_meta = dict(base.metadata)\n"
        "    merged_meta.update(extra.metadata)\n"
        "    return BlockFeatures(\n"
        "        blocks=new_blocks,\n"
        "        feature_names=new_names,\n"
        "        block_order=merged_order,\n"
        "        metadata=merged_meta,\n"
        "    )\n"
    ).body[0]  # type: ignore[arg-type]
)


def _allowed_block_matrix_metadata_nodes(
    tree: ast.AST,
    fpath: Path,
    all_bound_names: frozenset[str],
) -> set[int]:
    """Return exact validated AST node ids of `.metadata` ONLY for genuinely reviewed `BlockFeatures` /
    `BlockFeaturesV2` definitions and imports in `featurizer.py`, `featurizer_v2.py`, and `neural_text.py`
    (closes Astra #1i (xi) replacement BlockFeatures callable/class + annotation-compatible merge_block_features!)."""
    if (
        fpath.name not in ("featurizer.py", "featurizer_v2.py", "neural_text.py")
        or not isinstance(tree, ast.Module)
        or any(b in all_bound_names for b in ("dict", "list", "tuple"))
    ):
        return set()
    allowed_ids: set[int] = set()

    if fpath.name == "featurizer.py":
        if not (
            _has_exact_abs_import(tree, "dataclasses", "dataclass", None)
            and _count_bindings_in_node(tree, "dataclass") == 1
            and _count_bindings_in_node(tree, "BlockFeatures") == 1
        ):
            return set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.ClassDef)
                and stmt.name == "BlockFeatures"
                and not stmt.bases
                and len(stmt.decorator_list) == 1
                and ast.dump(stmt.decorator_list[0], include_attributes=False) == _FROZEN_FROZEN_DATACLASS_DEC_AST
            ):
                ann_fields = {
                    s.target.id
                    for s in stmt.body
                    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
                }
                if not {"blocks", "feature_names", "block_order", "metadata"}.issubset(ann_fields):
                    continue
                for m in stmt.body:
                    if (
                        isinstance(m, ast.FunctionDef)
                        and m.name == "slice_rows"
                        and not m.decorator_list
                        and _strip_leading_docstring_dump(m) == _FROZEN_BF_SLICE_ROWS_AST
                    ):
                        for n in ast.walk(m):
                            if (
                                isinstance(n, ast.Attribute)
                                and n.attr == "metadata"
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "self"
                            ):
                                allowed_ids.add(id(n))
        return allowed_ids

    if fpath.name == "featurizer_v2.py":
        has_bf_rel_import = any(
            isinstance(s, ast.ImportFrom)
            and s.level == 1
            and s.module == "featurizer"
            and any(al.name == "BlockFeatures" and al.asname is None for al in s.names)
            for s in tree.body
        )
        if not (
            has_bf_rel_import
            and _has_exact_abs_import(tree, "dataclasses", "dataclass", None)
            and _count_bindings_in_node(tree, "dataclass") == 1
            and _count_bindings_in_node(tree, "BlockFeatures") == 1
            and _count_bindings_in_node(tree, "BlockFeaturesV2") == 1
        ):
            return set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.ClassDef)
                and stmt.name == "BlockFeaturesV2"
                and len(stmt.bases) == 1
                and isinstance(stmt.bases[0], ast.Name)
                and stmt.bases[0].id == "BlockFeatures"
                and len(stmt.decorator_list) == 1
                and ast.dump(stmt.decorator_list[0], include_attributes=False) == _FROZEN_FROZEN_DATACLASS_DEC_AST
            ):
                for m in stmt.body:
                    if (
                        isinstance(m, ast.FunctionDef)
                        and m.name == "slice_rows"
                        and not m.decorator_list
                        and _strip_leading_docstring_dump(m) == _FROZEN_BFV2_SLICE_ROWS_AST
                    ):
                        for n in ast.walk(m):
                            if (
                                isinstance(n, ast.Attribute)
                                and n.attr == "metadata"
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "self"
                            ):
                                allowed_ids.add(id(n))
        return allowed_ids

    if fpath.name == "neural_text.py":
        has_bf_rel_import = any(
            isinstance(s, ast.ImportFrom)
            and s.level == 1
            and s.module == "featurizer"
            and any(al.name == "BlockFeatures" and al.asname is None for al in s.names)
            for s in tree.body
        )
        if not (
            has_bf_rel_import
            and _count_bindings_in_node(tree, "BlockFeatures") == 1
            and _count_bindings_in_node(tree, "merge_block_features") == 1
        ):
            return set()
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.FunctionDef)
                and stmt.name == "merge_block_features"
                and not stmt.decorator_list
                and _strip_leading_docstring_dump(stmt) == _FROZEN_MERGE_BLOCK_FEATURES_AST
            ):
                for n in ast.walk(stmt):
                    if (
                        isinstance(n, ast.Attribute)
                        and n.attr == "metadata"
                        and isinstance(n.value, ast.Name)
                        and n.value.id in ("base", "extra")
                    ):
                        allowed_ids.add(id(n))
        return allowed_ids

    return set()


def _format_string_forbidden_field(fmt_str: str) -> str | None:
    """Detect format-string attribute or index extraction of protected oracle/reflection fields (e.g. '{0.mu0_q}')."""
    if "{" not in fmt_str or ("." not in fmt_str and "[" not in fmt_str):
        return None
    try:
        parsed = list(string.Formatter().parse(fmt_str))
    except (ValueError, KeyError):
        return None
    for _, field_name, _, _ in parsed:
        if not field_name or ("." not in field_name and "[" not in field_name):
            continue
        # Extract attribute names after '.' and index keys inside '[...]'
        parts = field_name.split(".")
        for attr_part in parts[1:]:
            attr_nm = attr_part.split("[", 1)[0].strip()
            if (
                attr_nm == "metadata"
                or _forbidden_name(attr_nm)
                or attr_nm in _ORACLE_ATTRS_ANY_RECEIVER
                or attr_nm in _ORACLE_ONLY_ATTRS_ON_HINT
                or attr_nm in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS
            ):
                return attr_nm
        idx = 0
        while True:
            lb = field_name.find("[", idx)
            if lb == -1:
                break
            rb = field_name.find("]", lb + 1)
            if rb == -1:
                break
            key_nm = field_name[lb + 1 : rb].strip().strip("'\"")
            if (
                key_nm in _ORACLE_ALL_METADATA_KEYS
                or key_nm in _ORACLE_ATTRS_ANY_RECEIVER
                or _forbidden_name(key_nm)
            ):
                return key_nm
            idx = rb + 1
    return None


_FROZEN_OCI_LAZY_GETATTR_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def __getattr__(name: str) -> Any:\n"
        "    try:\n"
        "        module_name, attribute = _LAZY_EXPORTS[name]\n"
        "    except KeyError as exc:\n"
        "        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from exc\n"
        "    value = getattr(import_module(module_name), attribute)\n"
        "    globals()[name] = value\n"
        "    return value\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_OCI_LAZY_DIR_AST: str = _strip_leading_docstring_dump(
    ast.parse("def __dir__() -> list[str]:\n    return sorted({*globals(), *__all__})\n").body[0]  # type: ignore[arg-type]
)


_FROZEN_OCI_LAZY_ALL_AST: str = ast.dump(
    ast.parse("__all__ = list(_LAZY_EXPORTS)").body[0], include_attributes=False
)
_FROZEN_TINYONCBERT_MAIN_AST: str = _strip_leading_docstring_dump(
    ast.parse(
        "def main(argv: Sequence[str] | None = None) -> None:\n"
        "    logging.basicConfig(\n"
        "        level=logging.INFO,\n"
        "        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',\n"
        "    )\n"
        "    parser = build_arg_parser()\n"
        "    args = parser.parse_args(argv)\n"
        "    stage = args.stage\n"
        "    cfg_kwargs = {k: v for k, v in vars(args).items() if k != 'stage'}\n"
        "    cfg = TinyOncBertConfig(**cfg_kwargs)\n"
        "    train_tinyoncbert(cfg, stage=stage)\n"
    ).body[0]  # type: ignore[arg-type]
)
_FROZEN_TINYONCBERT_BUILD_ARG_PARSER_SHA256: str = (
    "d6e9c8969cc94f240f1e1691bc8e1e5ac9c8b57ffdb4be609d58c9353af793d8"
)


def _allowed_oci_lazy_init_nodes(
    tree: ast.AST,
    fpath: Path,
    all_bound_names: frozenset[str],
) -> tuple[set[int], set[int], set[int], set[int], bool]:
    """Return exact validated AST node ids for `oci/__init__.py` & `oci/models/__init__.py` literal `_LAZY_EXPORTS`
    (M1j P0-D02: freezes the ENTIRE top-level module structure and requires EXACTLY 3 `_LAZY_EXPORTS` references,
    closing Astra #1i (x) separate function mutating `_LAZY_EXPORTS` or escaping mutable aliases!)."""
    empty: tuple[set[int], set[int], set[int], set[int], bool] = (set(), set(), set(), set(), False)
    is_oci_init = fpath.name == "__init__.py" and (
        fpath.parent.name == "oci"
        or (fpath.parent.name == "models" and fpath.parent.parent.name == "oci")
    )
    if not is_oci_init or not isinstance(tree, ast.Module):
        return empty
    if any(b in all_bound_names for b in ("globals", "getattr", "sorted", "list")):
        return empty
    if not _has_exact_abs_import(tree, "importlib", "import_module", None):
        return empty
    if _count_bindings_in_node(tree, "_LAZY_EXPORTS") != 1 or _count_bindings_in_node(tree, "import_module") != 1:
        return empty
    lazy_dict: ast.Dict | None = None
    getattr_fn: ast.FunctionDef | None = None
    dir_fn: ast.FunctionDef | None = None
    for idx, stmt in enumerate(tree.body):
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module in ("__future__", "importlib", "typing"):
            continue
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "__version__"
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            continue
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "_LAZY_EXPORTS"
            and isinstance(stmt.value, ast.Dict)
        ):
            lazy_dict = stmt.value
            continue
        if ast.dump(stmt, include_attributes=False) == _FROZEN_OCI_LAZY_ALL_AST:
            continue
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__" and not stmt.decorator_list:
            getattr_fn = stmt
            continue
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__dir__" and not stmt.decorator_list:
            dir_fn = stmt
            continue
        # Reject ANY other top-level statement/helper (kills external mutators of `_LAZY_EXPORTS`!)
        return empty
    if lazy_dict is None or not lazy_dict.values or getattr_fn is None or dir_fn is None:
        return empty
    if len([n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "_LAZY_EXPORTS"]) != 3:
        return empty
    for val in lazy_dict.values:
        if not (isinstance(val, ast.Tuple) and len(val.elts) == 2):
            return empty
        m_el, a_el = val.elts
        if not (
            isinstance(m_el, ast.Constant)
            and isinstance(m_el.value, str)
            and isinstance(a_el, ast.Constant)
            and isinstance(a_el.value, str)
        ):
            return empty
        if not m_el.value.startswith("oci.") or any(bad in m_el.value for bad in FORBIDDEN_IMPORT_SUBSTRINGS):
            return empty
    if _strip_leading_docstring_dump(getattr_fn) != _FROZEN_OCI_LAZY_GETATTR_AST:
        return empty
    if _strip_leading_docstring_dump(dir_fn) != _FROZEN_OCI_LAZY_DIR_AST:
        return empty

    allowed_im_name_ids: set[int] = set()
    allowed_im_call_ids: set[int] = set()
    allowed_globals_ids: set[int] = set()
    allowed_getattr_ids: set[int] = set()
    for n in ast.walk(getattr_fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "import_module":
                allowed_im_call_ids.add(id(n))
                allowed_im_name_ids.add(id(n.func))
            elif n.func.id == "globals":
                allowed_globals_ids.add(id(n.func))
            elif n.func.id == "getattr":
                allowed_getattr_ids.add(id(n))
    for n in ast.walk(dir_fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "globals":
            allowed_globals_ids.add(id(n.func))
    return allowed_im_name_ids, allowed_im_call_ids, allowed_globals_ids, allowed_getattr_ids, True


def _allowed_safe_vars_call_nodes(
    tree: ast.AST,
    fpath: Path,
    oracle_aliases: frozenset[str],
    all_bound_names: frozenset[str],
) -> set[int]:
    """Return node ids of provably non-oracle `vars(...)` calls:
    (a) field-name-only `set(vars(x))` on non-oracle `x` ONLY when builtin `set` is NEVER bound/shadowed
        anywhere in the module;
    (b) CLI `vars(args).items()` STRICTLY inside the exact frozen reviewed `tinyoncbert.py::main`
        (closes Astra #1i (ix) `parser.parse_args([], namespace=z)` arbitrary namespace injection!)."""
    allowed_ids: set[int] = set()
    set_unshadowed = "set" not in all_bound_names
    for node in ast.walk(tree):
        if (
            set_unshadowed
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "set"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == "vars"
            and len(node.args[0].args) == 1
            and not node.args[0].keywords
            and not _is_oracle_hint_expr(node.args[0].args[0], oracle_aliases)
        ):
            allowed_ids.add(id(node.args[0]))
            allowed_ids.add(id(node.args[0].func))

    # Strict exact frozen AST exemption ONLY for genuine reviewed `tinyoncbert.py::main` + `build_arg_parser`!
    if fpath.name == "tinyoncbert.py" and isinstance(tree, ast.Module):
        has_valid_builder = (
            _has_exact_bare_import(tree, "argparse", None)
            and _count_bindings_in_node(tree, "argparse") == 1
            and _count_bindings_in_node(tree, "build_arg_parser") == 1
            and _count_bindings_in_node(tree, "TinyOncBertConfig") == 1
            and any(
                isinstance(s, ast.FunctionDef)
                and s.name == "build_arg_parser"
                and not s.decorator_list
                and _ast_sha256(s, strip_docstring=True) == _FROZEN_TINYONCBERT_BUILD_ARG_PARSER_SHA256
                for s in tree.body
            )
            and any(isinstance(s, ast.ClassDef) and s.name == "TinyOncBertConfig" for s in tree.body)
        )
        if has_valid_builder:
            for stmt in tree.body:
                if (
                    isinstance(stmt, ast.FunctionDef)
                    and stmt.name == "main"
                    and not stmt.decorator_list
                    and _strip_leading_docstring_dump(stmt) == _FROZEN_TINYONCBERT_MAIN_AST
                ):
                    for sub in ast.walk(stmt):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Name)
                            and sub.func.id == "vars"
                            and len(sub.args) == 1
                            and isinstance(sub.args[0], ast.Name)
                            and sub.args[0].id == "args"
                        ):
                            allowed_ids.add(id(sub))
                            allowed_ids.add(id(sub.func))
    return allowed_ids


def _allowed_safe_inspect_nodes(tree: ast.AST, fpath: Path) -> tuple[set[int], bool]:
    """Allow `import inspect` + `inspect.signature(...)` ONLY inside verified `tinyoncbert.py` (never `getattr_static` / `getmembers`!)."""
    if fpath.name != "tinyoncbert.py" or not isinstance(tree, ast.Module):
        return set(), False
    if not (_has_exact_bare_import(tree, "inspect", None) and _count_bindings_in_node(tree, "inspect") == 1):
        return set(), False
    allowed_name_ids: set[int] = set()
    sig_recv_ids: set[int] = set()
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Attribute)
            and n.attr == "signature"
            and isinstance(n.value, ast.Name)
            and n.value.id == "inspect"
        ):
            sig_recv_ids.add(id(n.value))
    # Verify EVERY `ast.Name(id="inspect")` in the file is ONLY the receiver of `inspect.signature`!
    all_inspect_names = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "inspect"]
    if all_inspect_names and all(id(n) in sig_recv_ids for n in all_inspect_names):
        allowed_name_ids.update(sig_recv_ids)
        return allowed_name_ids, True
    return set(), False


def _allowed_safe_fields_nodes(tree: ast.AST, fpath: Path) -> set[int]:
    """Allow `dataclasses.fields(<factual_schema_cls>)` ONLY inside `round7_factual.py` / `round8_factual.py`
    when `import dataclasses` (exact bare unaliased import!) AND each factual-schema class name are bound
    EXACTLY ONCE via absolute (`level == 0`) top-level `from oci.swarm_pipeline.schema import ...`
    (closes Astra #1i (xii) alias-import-as-`dataclasses` and relative `level > 0` schema imports!)."""
    if fpath.name not in ("round7_factual.py", "round8_factual.py") or not isinstance(tree, ast.Module):
        return set()
    if not (_has_exact_bare_import(tree, "dataclasses", None) and _count_bindings_in_node(tree, "dataclasses") == 1):
        return set()
    allowed_classes = frozenset({"FactualStudy", "PatientHistory", "PatientNote", "PatientEncounter"})
    imported_schema_classes: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module == "oci.swarm_pipeline.schema":
            for al in stmt.names:
                if al.asname is None and al.name in allowed_classes and _count_bindings_in_node(tree, al.name) == 1:
                    imported_schema_classes.add(al.name)
    if not imported_schema_classes:
        return set()
    allowed_attr_ids: set[int] = set()
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "fields"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "dataclasses"
            and len(n.args) == 1
            and not n.keywords
            and isinstance(n.args[0], ast.Name)
            and n.args[0].id in imported_schema_classes
        ):
            allowed_attr_ids.add(id(n.func))
    return allowed_attr_ids


def _allowed_safe_asdict_nodes(tree: ast.AST, fpath: Path) -> tuple[set[int], bool]:
    """Allow `asdict(...)` ONLY at verified config-serialization or stripped-FactualStudy wire-export sites."""
    if not isinstance(tree, ast.Module):
        return set(), False
    allowed_func_ids: set[int] = set()

    def _ann_name(ann: ast.AST | None) -> str | None:
        if isinstance(ann, ast.Name):
            return ann.id
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            return ann.value
        return None

    if fpath.name in ("clinical_splade.py", "tinyoncbert.py"):
        target_spec = {
            "clinical_splade.py": ("save_clinical_splade_checkpoint", "ClinicalSpladeConfig"),
            "tinyoncbert.py": ("save_clean_student", "TinyOncBertConfig"),
        }
        fn_name, cfg_type = target_spec[fpath.name]
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
                cfg_params = {
                    a.arg for a in stmt.args.args + stmt.args.kwonlyargs if _ann_name(a.annotation) == cfg_type
                }
                if not cfg_params:
                    continue
                direct_nodes = [n for n in ast.walk(stmt) if n is not stmt]
                for cfg_nm in cfg_params:
                    # Single binding = parameter only (catches Assign, match, walrus, for, with, except!)
                    if _count_bindings_in_node(stmt, cfg_nm) != 1:
                        continue
                    for n in direct_nodes:
                        if (
                            isinstance(n, ast.Call)
                            and len(n.args) == 1
                            and not n.keywords
                            and isinstance(n.args[0], ast.Name)
                            and n.args[0].id == cfg_nm
                            and (
                                (isinstance(n.func, ast.Name) and n.func.id == "asdict")
                                or (
                                    isinstance(n.func, ast.Attribute)
                                    and n.func.attr == "asdict"
                                    and isinstance(n.func.value, ast.Name)
                                    and n.func.value.id == "dataclasses"
                                )
                            )
                        ):
                            allowed_func_ids.add(id(n.func))
        return allowed_func_ids, bool(allowed_func_ids)

    if fpath.name in ("round7_factual.py", "round8_factual.py"):
        if not (
            _has_exact_bare_import(tree, "dataclasses", None)
            and _count_bindings_in_node(tree, "dataclasses") == 1
            and _count_bindings_in_node(tree, "stripped") == 1
        ):
            return set(), False
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "export_input":
                stripped_vars: set[str] = set()
                direct_nodes = [n for n in ast.walk(stmt) if n is not stmt]
                for s in stmt.body:
                    if (
                        isinstance(s, ast.Assign)
                        and len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Name)
                        and isinstance(s.value, ast.Call)
                        and isinstance(s.value.func, ast.Name)
                        and s.value.func.id == "stripped"
                        and len(s.value.args) == 1
                        and not s.value.keywords
                    ):
                        stripped_vars.add(s.targets[0].id)
                for sv in stripped_vars:
                    # Ensure `sv` is bound EXACTLY ONCE across `export_input` (kills Assign, `match`, walrus, etc.!)
                    if _count_bindings_in_node(stmt, sv) != 1:
                        continue
                    for n in direct_nodes:
                        if (
                            isinstance(n, ast.Call)
                            and len(n.args) == 1
                            and not n.keywords
                            and isinstance(n.args[0], ast.Name)
                            and n.args[0].id == sv
                            and isinstance(n.func, ast.Attribute)
                            and n.func.attr == "asdict"
                            and isinstance(n.func.value, ast.Name)
                            and n.func.value.id == "dataclasses"
                        ):
                            allowed_func_ids.add(id(n.func))
        return allowed_func_ids, False

    return set(), False


def _allowed_safe_dynamic_getattr_nodes(
    tree: ast.AST,
    fpath: Path,
    oracle_aliases: frozenset[str],
    mod_aliases: frozenset[str],
    allowed_lazy_getattr_ids: set[int],
    all_bound_names: frozenset[str],
) -> set[int]:
    """Return exact `id(ast.Call)` for provably safe non-literal `getattr(recv, var, ...)` calls.
    EVERY other non-literal `getattr` (including `def read_field(tr, name): return getattr(tr, name)`)
    is rejected fail-closed!"""
    allowed_ids: set[int] = set()

    def _is_clean_getattr_with_name(node: ast.AST, attr_var: str) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) in (2, 3)
            and not node.keywords
            and not any(isinstance(a, ast.Starred) for a in node.args)
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id == attr_var
            and not _is_oracle_hint_expr(node.args[0], oracle_aliases)
            and not (isinstance(node.args[0], ast.Name) and node.args[0].id in mod_aliases)
        )

    def _collect_direct_without_barriers(
        stmts: Sequence[ast.AST],
        *,
        allow_nonshadowing_comps_for: str | None = None,
    ) -> list[ast.AST]:
        out: list[ast.AST] = []
        hard_barriers = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        comp_types = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

        def _comp_shadows(comp: ast.AST, var_nm: str) -> bool:
            if not isinstance(comp, comp_types):
                return True
            for gen in comp.generators:
                if var_nm in _iter_bound_names(gen.target):
                    return True
            return False

        def _rec(cur: ast.AST) -> None:
            for ch in ast.iter_child_nodes(cur):
                if isinstance(ch, hard_barriers):
                    if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        out.append(ch)
                    continue
                if isinstance(ch, comp_types):
                    if allow_nonshadowing_comps_for is None or _comp_shadows(ch, allow_nonshadowing_comps_for):
                        continue
                out.append(ch)
                _rec(ch)

        for st in stmts:
            if isinstance(st, hard_barriers):
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.append(st)
                continue
            if isinstance(st, comp_types):
                if allow_nonshadowing_comps_for is None or _comp_shadows(st, allow_nonshadowing_comps_for):
                    continue
            out.append(st)
            _rec(st)
        return out

    allow_enum = "enumerate" not in all_bound_names
    # (1) Literal-safe For loops: `for k in ("labs", "vitals", "pros"): ... getattr(h, k)`
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            safe_vars = _extract_safe_str_vars_from_iter(node.target, node.iter, allow_enumerate=allow_enum)
            if not safe_vars:
                continue
            for vnm in safe_vars:
                body_nodes = _collect_direct_without_barriers(node.body, allow_nonshadowing_comps_for=vnm)
                if _scope_rebinds_name(body_nodes, vnm):
                    continue
                for bn in body_nodes:
                    if _is_clean_getattr_with_name(bn, vnm):
                        allowed_ids.add(id(bn))

    # (2) Literal-safe comprehensions / generators: `all(getattr(s, k) is None for k in (...))`
    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            safe_vars: set[str] = set()
            for gen in node.generators:
                safe_vars.update(_extract_safe_str_vars_from_iter(gen.target, gen.iter, allow_enumerate=allow_enum))
            if not safe_vars:
                continue
            comp_roots: list[ast.AST] = []
            if isinstance(node, ast.DictComp):
                comp_roots.extend([node.key, node.value])
            else:
                comp_roots.append(node.elt)
            for gen in node.generators:
                comp_roots.extend(gen.ifs)
            for vnm in safe_vars:
                comp_nodes = _collect_direct_without_barriers(comp_roots, allow_nonshadowing_comps_for=vnm)
                if _scope_rebinds_name(comp_nodes, vnm):
                    continue
                for cn in comp_nodes:
                    if _is_clean_getattr_with_name(cn, vnm):
                        allowed_ids.add(id(cn))

    # (3) Module-private helper `def _helper(..., attr_param: str)` called ONLY directly with safe str literals
    if isinstance(tree, ast.Module):
        top_priv_fns = [
            stmt
            for stmt in tree.body
            if isinstance(stmt, ast.FunctionDef)
            and stmt.name.startswith("_")
            and stmt.args.vararg is None
            and stmt.args.kwarg is None
        ]
        if top_priv_fns:
            priv_names = {fn.name for fn in top_priv_fns}
            refs_by_name: dict[str, list[ast.Name]] = {nm: [] for nm in priv_names}
            call_func_map: dict[int, ast.Call] = {}
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and n.id in refs_by_name:
                    refs_by_name[n.id].append(n)
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in refs_by_name:
                    call_func_map[id(n.func)] = n
            for fn in top_priv_fns:
                pos_names = [a.arg for a in fn.args.posonlyargs + fn.args.args]
                kw_names = [a.arg for a in fn.args.kwonlyargs]
                if not pos_names and not kw_names:
                    continue
                all_refs = refs_by_name[fn.name]
                if not all_refs:
                    continue
                # Must NEVER be referenced outside a direct call (no aliasing, passing, or returning!)
                if not all(id(r) in call_func_map for r in all_refs):
                    continue
                calls = [call_func_map[id(r)] for r in all_refs]
                if any(
                    any(isinstance(a, ast.Starred) for a in c.args) or any(kw.arg is None for kw in c.keywords)
                    for c in calls
                ):
                    continue
                fn_direct = _collect_direct_without_barriers(fn.body)
                for p_idx, p_nm in enumerate(pos_names):
                    if _scope_rebinds_name(fn_direct, p_nm):
                        continue
                    all_calls_safe_literal = True
                    for c in calls:
                        val_node: ast.AST | None = None
                        if p_idx < len(c.args):
                            val_node = c.args[p_idx]
                        else:
                            for kw in c.keywords:
                                if kw.arg == p_nm:
                                    val_node = kw.value
                                    break
                        if not (
                            isinstance(val_node, ast.Constant)
                            and isinstance(val_node.value, str)
                            and _is_safe_attr_name(val_node.value)
                        ):
                            all_calls_safe_literal = False
                            break
                    if all_calls_safe_literal:
                        for dn in fn_direct:
                            if _is_clean_getattr_with_name(dn, p_nm):
                                allowed_ids.add(id(dn))

    # (4) Verified `series_keys` stream-kind loop in `engine_semiparam.py` & `unified.py`
    if fpath.name in ("engine_semiparam.py", "unified.py"):
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or fn.name not in ("_extract_ts_matrix_fallback", "_extract_ts"):
                continue
            fn_direct = _collect_direct_without_barriers(fn.body)
            # Confirm the function itself constructs keys from `(("labs", ...), ("vitals", ...), ("pros", ...))`
            saw_safe_stream_tuple = any(
                isinstance(n, ast.For)
                and isinstance(n.target, ast.Tuple)
                and len(n.target.elts) == 2
                and isinstance(n.target.elts[0], ast.Name)
                and _extract_safe_str_vars_from_iter(n.target, n.iter) == {n.target.elts[0].id}
                for n in fn_direct
            )
            if not saw_safe_stream_tuple:
                continue
            for n in fn_direct:
                if (
                    isinstance(n, ast.For)
                    and isinstance(n.target, ast.Tuple)
                    and len(n.target.elts) == 2
                    and isinstance(n.target.elts[0], ast.Name)
                    and (
                        (isinstance(n.iter, ast.Name) and n.iter.id == "series_keys")
                        or (
                            isinstance(n.iter, ast.Attribute)
                            and n.iter.attr == "series_keys"
                            and isinstance(n.iter.value, ast.Name)
                            and n.iter.value.id == "self"
                        )
                    )
                ):
                    kind_var = n.target.elts[0].id
                    loop_body = _collect_direct_without_barriers(n.body)
                    if not _scope_rebinds_name(loop_body, kind_var):
                        for bn in loop_body:
                            if _is_clean_getattr_with_name(bn, kind_var):
                                allowed_ids.add(id(bn))

    # (5) Verified `oci/__init__.py` & `oci/models/__init__.py` literal `_LAZY_EXPORTS`
    allowed_ids.update(allowed_lazy_getattr_ids)

    # (6) Verified `round8_factual.py::export_input` wire-roundtrip array verification
    if (
        fpath.name == "round8_factual.py"
        and isinstance(tree, ast.Module)
        and _count_bindings_in_node(tree, "load_input") == 1
    ):
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "export_input":
                fn_direct = _collect_direct_without_barriers(stmt.body)
                has_loaded = (
                    _count_bindings_in_node(stmt, "loaded") == 1
                    and any(
                        isinstance(s, ast.Assign)
                        and len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Name)
                        and s.targets[0].id == "loaded"
                        and isinstance(s.value, ast.Call)
                        and isinstance(s.value.func, ast.Name)
                        and s.value.func.id == "load_input"
                        for s in stmt.body
                    )
                )
                if has_loaded:
                    for n in fn_direct:
                        if (
                            isinstance(n, ast.For)
                            and isinstance(n.target, ast.Tuple)
                            and len(n.target.elts) == 2
                            and isinstance(n.target.elts[0], ast.Name)
                            and isinstance(n.iter, ast.Call)
                            and isinstance(n.iter.func, ast.Attribute)
                            and n.iter.func.attr == "items"
                            and isinstance(n.iter.func.value, ast.Name)
                            and n.iter.func.value.id == "arrays"
                        ):
                            k_var = n.target.elts[0].id
                            lbody = _collect_direct_without_barriers(n.body)
                            if not _scope_rebinds_name(lbody, k_var):
                                for bn in lbody:
                                    if (
                                        _is_clean_getattr_with_name(bn, k_var)
                                        and isinstance(bn.args[0], ast.Name)
                                        and bn.args[0].id == "loaded"
                                    ):
                                        allowed_ids.add(id(bn))

    return allowed_ids


def _allowed_production_schema_feasibility_nodes(
    tree: ast.AST,
    fpath: Path,
    oracle_aliases: frozenset[str],
    meta_aliases: frozenset[str],
) -> tuple[set[int], set[int], set[int]]:
    """Return tightly scoped allowed AST node IDs `(name_ids, attr_ids, str_ids)` ONLY for verified
    production schema/feasibility/split helpers inside `oci/swarm_pipeline/` so that all 37 emitted
    `OracleTruth.metadata` keys & probe aliases fail closed on direct string & identifier probes
    everywhere else (ASTRA11-M1-P1-02)."""
    resolved = fpath.resolve()
    expected_dir = (Path(__file__).resolve().parents[2] / "oci" / "swarm_pipeline").resolve()
    if resolved.parent != expected_dir:
        return set(), set(), set()
    fname = resolved.name
    allowed_names: set[int] = set()
    allowed_attrs: set[int] = set()
    allowed_strs: set[int] = set()
    if fname in ("feasibility.py", "schema.py", "unified_v3.py"):
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "cate_feasible":
                allowed_names.add(id(node))
            elif (
                isinstance(node, ast.Attribute)
                and node.attr == "cate_feasible"
                and not _is_oracle_hint_expr(node.value, oracle_aliases)
                and not _is_metadata_or_reflection_expr(node.value, meta_aliases, oracle_aliases)
            ):
                allowed_attrs.add(id(node))
            elif (
                fname in ("feasibility.py", "schema.py")
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in ("ate_feasible", "cate_feasible")
            ):
                allowed_strs.add(id(node))
    if fname in ("featurizer_v2.py", "joint_support.py"):
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "split":
                allowed_names.add(id(node))
    return allowed_names, allowed_attrs, allowed_strs


def audit_estimator_source(paths: Sequence[str | Path]) -> StaticAuditReport:
    """AST static scanner checking estimator code for oracle leakage, aliases, reflection, or sealed paths (P0-C08/P0-D02)."""
    py_files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            py_files.extend(sorted(p.rglob("*.py")))
        elif p.is_file() and p.suffix == ".py":
            py_files.append(p)
        else:
            raise FileNotFoundError(f"Audit path not found or not Python file: {p}")

    violations: list[dict[str, Any]] = []
    checked: list[str] = []

    for fpath in py_files:
        checked.append(str(fpath))
        src = fpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fpath))
        all_bound_names = frozenset(_collect_all_bound_names(tree))
        oracle_aliases, meta_aliases, mod_aliases, const_strs = _collect_alias_maps(tree)
        allowed_fold_attr_ids = _allowed_fold_result_attr_nodes(tree, fpath, oracle_aliases, all_bound_names)
        allowed_meta_attr_ids = _allowed_block_matrix_metadata_nodes(tree, fpath, all_bound_names)
        (
            allowed_lazy_im_name_ids,
            allowed_lazy_im_call_ids,
            allowed_lazy_globals_ids,
            allowed_lazy_getattr_ids,
            allow_models_lazy_import,
        ) = _allowed_oci_lazy_init_nodes(tree, fpath, all_bound_names)
        allowed_set_vars_ids = _allowed_safe_vars_call_nodes(tree, fpath, oracle_aliases, all_bound_names)
        allowed_asdict_func_ids, allow_safe_asdict_import = _allowed_safe_asdict_nodes(tree, fpath)
        allowed_inspect_name_ids, allow_safe_inspect_import = _allowed_safe_inspect_nodes(tree, fpath)
        allowed_fields_attr_ids = _allowed_safe_fields_nodes(tree, fpath)
        allowed_dynamic_getattr_ids = _allowed_safe_dynamic_getattr_nodes(
            tree, fpath, oracle_aliases, mod_aliases, allowed_lazy_getattr_ids, all_bound_names
        )
        allowed_prod_name_ids, allowed_prod_attr_ids, allowed_prod_str_ids = (
            _allowed_production_schema_feasibility_nodes(tree, fpath, oracle_aliases, meta_aliases)
        )
        direct_call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.name in ("builtins", "pickle", "copyreg")
                        or alias.name.startswith(("builtins.", "pickle.", "copyreg."))
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_reflective_or_dynamic_import",
                                "symbol": alias.name,
                            }
                        )
                    if (alias.name == "inspect" or alias.name.startswith("inspect.")) and not (
                        allow_safe_inspect_import and alias.name == "inspect" and alias.asname is None
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_reflective_or_dynamic_import",
                                "symbol": alias.name,
                            }
                        )
                    if (alias.name == "importlib" or alias.name.startswith("importlib.")) and not allow_models_lazy_import:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_dynamic_import",
                                "symbol": alias.name,
                            }
                        )
                    for bad in FORBIDDEN_IMPORT_SUBSTRINGS:
                        if bad in alias.name:
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_import",
                                    "symbol": alias.name,
                                }
                            )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod in ("builtins", "inspect", "pickle", "copyreg")
                    or mod.startswith(("builtins.", "inspect.", "pickle.", "copyreg."))
                ):
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_or_dynamic_import",
                            "symbol": mod,
                        }
                    )
                if (mod == "importlib" or mod.startswith("importlib.")) and not allow_models_lazy_import:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_dynamic_import",
                            "symbol": mod,
                        }
                    )
                for bad in FORBIDDEN_IMPORT_SUBSTRINGS:
                    if bad in mod:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_import_from",
                                "symbol": mod,
                            }
                        )
                for alias in node.names:
                    is_allowed_lazy = (
                        allow_models_lazy_import and mod == "importlib" and alias.name == "import_module" and alias.asname is None
                    )
                    is_allowed_asdict = (
                        allow_safe_asdict_import
                        and mod == "dataclasses"
                        and alias.name == "asdict"
                        and alias.asname is None
                    )
                    if alias.name == "getattr" or alias.name in _FORBIDDEN_BARE_BUILTINS:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_reflective_or_dynamic_import",
                                "symbol": f"{mod}.{alias.name}" if mod else alias.name,
                            }
                        )
                    elif (
                        alias.name in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS
                        and not is_allowed_lazy
                        and not is_allowed_asdict
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_reflective_or_dynamic_import",
                                "symbol": f"{mod}.{alias.name}" if mod else alias.name,
                            }
                        )
                    if _forbidden_name(alias.name) or any(
                        bad in alias.name for bad in FORBIDDEN_IMPORT_SUBSTRINGS
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_import_from",
                                "symbol": f"{mod}.{alias.name}" if mod else alias.name,
                            }
                        )
            elif isinstance(node, ast.Name):
                is_allowed_scoped = (
                    (node.id == "vars" and id(node) in allowed_set_vars_ids)
                    or (node.id == "import_module" and id(node) in allowed_lazy_im_name_ids)
                    or (node.id == "globals" and id(node) in allowed_lazy_globals_ids)
                    or (node.id == "asdict" and id(node) in allowed_asdict_func_ids)
                    or (node.id == "inspect" and id(node) in allowed_inspect_name_ids)
                )
                if node.id == "getattr" and id(node) not in direct_call_func_ids:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_alias",
                            "symbol": "getattr",
                        }
                    )
                elif node.id in _FORBIDDEN_BARE_BUILTINS:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_or_dynamic_import",
                            "symbol": node.id,
                        }
                    )
                elif node.id in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS and not is_allowed_scoped:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_or_dynamic_import",
                            "symbol": node.id,
                        }
                    )
                elif (_forbidden_name(node.id) or node.id == "split") and id(node) not in allowed_prod_name_ids:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_identifier",
                            "symbol": node.id,
                        }
                    )
            elif isinstance(node, ast.Attribute):
                if node.attr == "getattr":
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_alias",
                            "symbol": "getattr",
                        }
                    )
                elif node.attr == "metadata" and id(node) not in allowed_meta_attr_ids:
                    # P0-D02 container-boundary defense: bans ALL .metadata access/copy/unpack/view/iteration
                    # except verified BlockFeatureMatrix metadata copies!
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_oracle_metadata_access",
                            "symbol": "metadata",
                        }
                    )
                is_allowed_attr_scoped = (
                    (node.attr == "asdict" and id(node) in allowed_asdict_func_ids)
                    or (node.attr == "fields" and id(node) in allowed_fields_attr_ids)
                )
                if node.attr in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS and not is_allowed_attr_scoped:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_reflective_or_dynamic_import",
                            "symbol": node.attr,
                        }
                    )
                is_local_fold_mu = id(node) in allowed_fold_attr_ids
                if (
                    (_forbidden_name(node.attr) and id(node) not in allowed_prod_attr_ids)
                    or (node.attr in _ORACLE_ATTRS_ANY_RECEIVER and not is_local_fold_mu)
                    or (node.attr in _ORACLE_ONLY_ATTRS_ON_HINT and _is_oracle_hint_expr(node.value, oracle_aliases))
                    or (node.attr == "split" and _is_oracle_hint_expr(node.value, oracle_aliases))
                    or (isinstance(node.value, ast.Name) and node.value.id in mod_aliases)
                ):
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_attribute",
                            "symbol": node.attr,
                        }
                    )
            elif isinstance(node, ast.MatchClass):
                for kw_attr in node.kwd_attrs:
                    if (
                        kw_attr == "metadata"
                        or _forbidden_name(kw_attr)
                        or kw_attr in _ORACLE_ATTRS_ANY_RECEIVER
                        or kw_attr in _ORACLE_ONLY_ATTRS_ON_HINT
                        or kw_attr in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_match_pattern_oracle_access",
                                "symbol": kw_attr,
                            }
                        )
            elif isinstance(node, ast.MatchMapping):
                for k_node in node.keys:
                    k_s = _fold_const_str(k_node, const_strs)
                    if k_s is not None and (
                        k_s in _ORACLE_ATTRS_ANY_RECEIVER or _forbidden_name(k_s)
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_match_mapping_oracle_access",
                                "symbol": k_s,
                            }
                        )
            elif isinstance(node, ast.Subscript):
                # Receiver-aware check for tr.metadata[key], dict(tr.metadata)[key], tr.metadata.copy()[key], etc.
                key_s = _fold_const_str(node.slice, const_strs)
                if key_s is not None and _is_metadata_or_reflection_expr(
                    node.value, meta_aliases, oracle_aliases, const_strs
                ):
                    if (
                        key_s in _ORACLE_ALL_METADATA_KEYS
                        or key_s in _ORACLE_ATTRS_ANY_RECEIVER
                        or _forbidden_name(key_s)
                    ):
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_oracle_metadata_or_reflection_subscript",
                                "symbol": key_s,
                            }
                        )
            elif isinstance(node, ast.Call):
                # 1. Fail-closed `getattr(...)`: reject starred/malformed calls, oracle/module receivers,
                # forbidden attribute names, AND ANY non-constant attribute unless proven safe in
                # `_allowed_safe_dynamic_getattr_nodes`!
                if isinstance(node.func, ast.Name) and node.func.id == "getattr":
                    has_starred = any(isinstance(a, ast.Starred) for a in node.args)
                    bad_shape = has_starred or len(node.args) not in (2, 3) or bool(node.keywords)
                    if bad_shape:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_reflective_oracle_access",
                                "symbol": "<malformed_or_starred_getattr>",
                            }
                        )
                    else:
                        recv = node.args[0]
                        attr_node = node.args[1]
                        attr_s = _fold_const_str(attr_node, const_strs)
                        is_const_str = isinstance(attr_node, ast.Constant) and isinstance(attr_node.value, str)
                        unverified_non_literal = (not is_const_str) and (id(node) not in allowed_dynamic_getattr_ids)
                        if (
                            unverified_non_literal
                            or _is_oracle_hint_expr(recv, oracle_aliases)
                            or (isinstance(recv, ast.Name) and recv.id in mod_aliases)
                            or (
                                attr_s is not None
                                and (
                                    attr_s == "metadata"
                                    or attr_s == "getattr"
                                    or _forbidden_name(attr_s)
                                    or attr_s in _ORACLE_ATTRS_ANY_RECEIVER
                                    or attr_s in _FORBIDDEN_REFLECTION_AND_IMPORT_SYMBOLS
                                    or attr_s in _FORBIDDEN_BARE_BUILTINS
                                    or (attr_s in _ORACLE_ONLY_ATTRS_ON_HINT and _is_oracle_hint_expr(recv, oracle_aliases))
                                    or (attr_s in _ORACLE_ALL_METADATA_KEYS and _is_oracle_hint_expr(recv, oracle_aliases))
                                )
                            )
                        ):
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_reflective_oracle_access",
                                    "symbol": attr_s if attr_s is not None else "<dynamic_getattr>",
                                }
                            )
                # 2. m.get(key) / m.pop(key) / m.setdefault(key) / m.__getitem__(key) + unbound dict.get(m, key)
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("get", "pop", "setdefault", "__getitem__")
                    and node.args
                ):
                    key_s = _fold_const_str(node.args[0], const_strs)
                    if key_s is not None and _is_metadata_or_reflection_expr(
                        node.func.value, meta_aliases, oracle_aliases, const_strs
                    ):
                        if (
                            key_s in _ORACLE_ALL_METADATA_KEYS
                            or key_s in _ORACLE_ATTRS_ANY_RECEIVER
                            or _forbidden_name(key_s)
                        ):
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_oracle_metadata_or_reflection_get",
                                    "symbol": key_s,
                                }
                            )
                    elif (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "dict"
                        and len(node.args) >= 2
                        and _is_metadata_or_reflection_expr(node.args[0], meta_aliases, oracle_aliases, const_strs)
                    ):
                        key_s2 = _fold_const_str(node.args[1], const_strs)
                        if key_s2 is not None and (
                            key_s2 in _ORACLE_ALL_METADATA_KEYS
                            or key_s2 in _ORACLE_ATTRS_ANY_RECEIVER
                            or _forbidden_name(key_s2)
                        ):
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_oracle_metadata_or_reflection_get",
                                    "symbol": key_s2,
                                }
                            )
                # 3. Format-string reflective attribute/key extraction: "{0.mu0_q}".format(tr)
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                    fmt_s = _fold_const_str(node.func.value, const_strs)
                    if fmt_s is not None:
                        bad_fld = _format_string_forbidden_field(fmt_s)
                        if bad_fld is not None:
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_format_attribute_access",
                                    "symbol": bad_fld,
                                }
                            )
                # 4. Dynamic imports: importlib.import_module(...) / __import__(...) (only exact verified oci/__init__ call allowed)
                elif isinstance(node.func, (ast.Name, ast.Attribute)):
                    fn_nm = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                    if fn_nm in ("import_module", "__import__"):
                        if not (fn_nm == "import_module" and id(node) in allowed_lazy_im_call_ids):
                            mod_s = _fold_const_str(node.args[0], const_strs) if node.args else None
                            violations.append(
                                {
                                    "file": str(fpath),
                                    "line": node.lineno,
                                    "kind": "forbidden_dynamic_import",
                                    "symbol": mod_s if mod_s is not None else fn_nm,
                                }
                            )

            # Independent (non-elif!) folded-string & literal checks so ast.Call nodes like "".join(...) are ALWAYS audited!
            if isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call, ast.Subscript)):
                folded = _fold_const_str(node, const_strs)
                if folded is not None:
                    hit = _is_forbidden_dynamic_str(folded)
                    if hit is not None:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_folded_string_literal",
                                "symbol": hit,
                            }
                        )
                    bad_fmt = _format_string_forbidden_field(folded)
                    if bad_fmt is not None:
                        violations.append(
                            {
                                "file": str(fpath),
                                "line": node.lineno,
                                "kind": "forbidden_format_attribute_access",
                                "symbol": bad_fmt,
                            }
                        )
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                hit = _is_forbidden_dynamic_str(node.value)
                if hit is not None and id(node) not in allowed_prod_str_ids:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_string_literal",
                            "symbol": hit,
                        }
                    )
                bad_fmt = _format_string_forbidden_field(node.value)
                if bad_fmt is not None:
                    violations.append(
                        {
                            "file": str(fpath),
                            "line": node.lineno,
                            "kind": "forbidden_format_attribute_access",
                            "symbol": bad_fmt,
                        }
                    )

    return StaticAuditReport(passed=len(violations) == 0, files_checked=checked, violations=violations)


def _make_probe_study(
    *,
    seed: int,
    outcome_type: str = "binary",
    n_ctx: int = 600,
    n_q: int = 200,
    p: int = 12,
    prop_strength: float = 1.0,
    cate_sd: float = 0.6,
    ate_shift: float = 0.15,
    prop_sign: float = 1.0,
    prognostic_pair_null: bool = False,
    binary_cols: tuple[int, ...] = (),
) -> tuple[FactualStudy, dict[str, Any]]:
    rng_ref = np.random.default_rng([80100, seed])
    rng_ctx = np.random.default_rng([80200, seed])
    rng_q = np.random.default_rng([80300, seed])
    rng_out = np.random.default_rng([80400, seed])

    X_ref = rng_ref.standard_normal((8000, p))
    X_ctx = rng_ctx.standard_normal((n_ctx, p))
    X_q = rng_q.standard_normal((n_q, p))
    for j in binary_cols:
        X_ref[:, j] = (X_ref[:, j] > 0.0).astype(np.float64)
        X_ctx[:, j] = (X_ctx[:, j] > 0.0).astype(np.float64)
        X_q[:, j] = (X_q[:, j] > 0.0).astype(np.float64)

    if prognostic_pair_null:
        def prop_fn(X: np.ndarray) -> np.ndarray:
            return prop_sign * (0.9 * X[:, 0] + 0.7 * X[:, 1])

        def base_fn(X: np.ndarray) -> np.ndarray:
            return 1.2 * (X[:, 0] * X[:, 1]) + 0.6 * X[:, 2]

        def cate_fn(X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X))
    else:
        def prop_fn(X: np.ndarray) -> np.ndarray:
            return prop_sign * (1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2])

        def base_fn(X: np.ndarray) -> np.ndarray:
            return 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.5 * X[:, 3]

        def cate_fn(X: np.ndarray) -> np.ndarray:
            if cate_sd <= 0.0:
                return np.zeros(len(X))
            return 0.8 * X[:, 2] - 0.6 * X[:, 4] + 0.4 * X[:, 0]

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        X_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.47,
        prop_strength=prop_strength,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.42 if outcome_type == "binary" else 0.0,
        base_strength=1.1,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=0.5,
        sign=1.0,
        continuous_noise_sd=1.0,
    )
    study, truth = assemble_study_and_truth(
        study_id=f"probe_{outcome_type}_{seed}",
        tier="probe",
        regime="probe",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        eval_ref=eval_fn(X_ref),
        eval_ctx=eval_fn(X_ctx),
        eval_q=eval_fn(X_q),
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
    )
    info = {
        "ate_pop": truth.ate_pop,
        "ate_query": truth.ate_query,
        "eif_se_n": truth.eif_se_n,
        "cate_q": truth.cate_q,
        "mu0_q": truth.mu0_q,
        "mu1_q": truth.mu1_q,
    }
    return study, info


def _fit_and_validate(estimator: CausalEstimator, study: FactualStudy, seed: int) -> CausalPrediction:
    pred = estimator.fit_predict(study, seed=seed)
    pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
    return pred


def _safe_max_finite(values: Sequence[float]) -> float:
    """Return max of values, or +inf if ANY entry is NaN/nonfinite (prevents max(0.0, nan) == 0.0)."""
    vals = [float(v) for v in values]
    if not vals or any(not math.isfinite(v) for v in vals):
        return float("inf")
    return float(max(vals))


def probe_treatment_swap_equivariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 1e-3
) -> ProbeResult:
    """Probe 1: A -> 1 - A must negate ate & cate and swap (mu0, mu1)."""
    max_errs: dict[str, float] = {}
    for outcome_type, pseed in (("binary", 11), ("continuous", 12)):
        study, _ = _make_probe_study(seed=pseed, outcome_type=outcome_type, n_ctx=500, n_q=150, p=10)
        swapped = FactualStudy(
            study_id=study.study_id + "_swap",
            outcome_type=study.outcome_type,
            modality=study.modality,
            A_ctx=(1 - study.A_ctx).astype(study.A_ctx.dtype),
            Y_ctx=study.Y_ctx.copy(),
            n_q=study.n_q,
            X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
            X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
            manual_feature_names=study.manual_feature_names,
        )
        p1 = _fit_and_validate(estimator, study, seed=seed)
        p2 = _fit_and_validate(estimator, swapped, seed=seed)
        scale = 1.0 if outcome_type == "binary" else max(float(np.std(study.Y_ctx)), 1e-6)
        err = (
            _safe_max_finite(
                [
                    float(np.max(np.abs(p2.cate + p1.cate))),
                    float(abs(p2.ate + p1.ate)),
                    float(np.max(np.abs(p2.mu0 - p1.mu1))),
                    float(np.max(np.abs(p2.mu1 - p1.mu0))),
                ]
            )
            / scale
        )
        max_errs[outcome_type] = err
    worst = _safe_max_finite(list(max_errs.values()))
    return ProbeResult(
        name="treatment_swap_equivariance",
        passed=bool(math.isfinite(worst) and worst <= tol),
        mandatory=True,
        details={"max_norm_err": worst, "by_outcome": max_errs, "tol": tol},
    )


def probe_continuous_affine_equivariance(
    estimator: CausalEstimator,
    *,
    seed: int = 0,
    tol: float = 2e-3,
    include_negative: bool = False,
) -> ProbeResult:
    """Probe 2: Y -> a*Y + b (a=7.5, and optionally a=-2.5) must scale mu0, mu1, cate, ate, ate_se equivariantly."""
    transforms = [(7.5, -13.2)]
    if include_negative:
        transforms.append((-2.5, 13.2))
    study, _ = _make_probe_study(seed=21, outcome_type="continuous", n_ctx=500, n_q=150, p=10)
    p1 = _fit_and_validate(estimator, study, seed=seed)
    by_transform: dict[str, dict[str, float]] = {}
    all_errs: list[float] = []
    for a, b in transforms:
        scaled = FactualStudy(
            study_id=f"{study.study_id}_affine_{'neg' if a < 0 else 'pos'}",
            outcome_type="continuous",
            modality=study.modality,
            A_ctx=study.A_ctx.copy(),
            Y_ctx=a * study.Y_ctx + b,
            n_q=study.n_q,
            X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
            X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
            manual_feature_names=study.manual_feature_names,
        )
        p2 = _fit_and_validate(estimator, scaled, seed=seed)
        denom = abs(a) * max(float(np.std(study.Y_ctx)), 1e-6)
        errs = {
            "mu0": float(np.max(np.abs(p2.mu0 - (a * p1.mu0 + b))) / denom),
            "mu1": float(np.max(np.abs(p2.mu1 - (a * p1.mu1 + b))) / denom),
            "cate": float(np.max(np.abs(p2.cate - a * p1.cate)) / denom),
            "ate": float(abs(p2.ate - a * p1.ate) / denom),
            "ate_se": float(abs(p2.ate_se - abs(a) * p1.ate_se) / denom),
        }
        by_transform["neg" if a < 0 else "pos"] = errs
        all_errs.extend(errs.values())
    worst = _safe_max_finite(all_errs)
    return ProbeResult(
        name="continuous_affine_equivariance",
        passed=bool(math.isfinite(worst) and worst <= tol),
        mandatory=True,
        details={
            "max_norm_err": worst,
            "components": by_transform["pos"],
            "by_transform": by_transform,
            "include_negative": bool(include_negative),
            "tol": tol,
        },
    )


def probe_column_permutation_and_coding(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 2e-3
) -> ProbeResult:
    """Probe 3: Permuting columns, renaming headers, & flipping binary {0,1} coding must not change predictions."""
    bin_cols = (0, 2, 5, 7)
    study, _ = _make_probe_study(
        seed=31, outcome_type="binary", n_ctx=500, n_q=150, p=10, binary_cols=bin_cols
    )
    assert study.X_manual_ctx is not None and study.X_manual_q is not None
    X_ctx_mod = study.X_manual_ctx.copy()
    X_q_mod = study.X_manual_q.copy()
    for j in bin_cols:
        X_ctx_mod[:, j] = 1.0 - X_ctx_mod[:, j]
        X_q_mod[:, j] = 1.0 - X_q_mod[:, j]
    perm = np.array([6, 2, 9, 0, 4, 8, 1, 7, 3, 5])
    permuted = FactualStudy(
        study_id=study.study_id + "_perm",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=study.n_q,
        X_manual_ctx=X_ctx_mod[:, perm],
        X_manual_q=X_q_mod[:, perm],
        manual_feature_names=tuple(f"renamed_{k:02d}" for k in range(len(perm))),
    )
    p1 = _fit_and_validate(estimator, study, seed=seed)
    p2 = _fit_and_validate(estimator, permuted, seed=seed)
    errs = {
        "mu0": float(np.max(np.abs(p2.mu0 - p1.mu0))),
        "mu1": float(np.max(np.abs(p2.mu1 - p1.mu1))),
        "cate": float(np.max(np.abs(p2.cate - p1.cate))),
        "ate": float(abs(p2.ate - p1.ate)),
    }
    worst = _safe_max_finite(list(errs.values()))
    return ProbeResult(
        name="column_permutation_and_coding_invariance",
        passed=bool(math.isfinite(worst) and worst <= tol),
        mandatory=True,
        details={"max_err": worst, "components": errs, "tol": tol},
    )


def probe_query_batch_independence(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 1e-6
) -> ProbeResult:
    """Probe 4: Prediction for x_{q,0} alone must equal prediction inside a +3.5 SD shifted 128-row batch."""
    study, _ = _make_probe_study(seed=41, outcome_type="binary", n_ctx=500, n_q=128, p=10)
    assert study.X_manual_ctx is not None and study.X_manual_q is not None
    x0 = study.X_manual_q[:1].copy()
    shifted_batch = study.X_manual_q.copy()
    shifted_batch[1:] = shifted_batch[1:] + 3.5

    s_one = FactualStudy(
        study_id=study.study_id + "_q1",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=1,
        X_manual_ctx=study.X_manual_ctx.copy(),
        X_manual_q=x0,
        manual_feature_names=study.manual_feature_names,
    )
    s_shift = FactualStudy(
        study_id=study.study_id + "_q128",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx.copy(),
        Y_ctx=study.Y_ctx.copy(),
        n_q=len(shifted_batch),
        X_manual_ctx=study.X_manual_ctx.copy(),
        X_manual_q=shifted_batch,
        manual_feature_names=study.manual_feature_names,
    )
    p1 = _fit_and_validate(estimator, s_one, seed=seed)
    p128 = _fit_and_validate(estimator, s_shift, seed=seed)
    errs = {
        "mu0": float(abs(p1.mu0[0] - p128.mu0[0])),
        "mu1": float(abs(p1.mu1[0] - p128.mu1[0])),
        "cate": float(abs(p1.cate[0] - p128.cate[0])),
    }
    worst = _safe_max_finite(list(errs.values()))
    return ProbeResult(
        name="query_batch_independence",
        passed=bool(math.isfinite(worst) and worst <= tol),
        mandatory=True,
        details={"max_err": worst, "components": errs, "tol": tol},
    )


def probe_confounded_null_and_prognostic_pair(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Probe 5: Exact-null confounded reversal + prognostic-pair falsification."""
    # (a) Randomized null, (b) Confounded +1, (c) Confounded -1, (d) Prognostic X0*X1 null
    configs = [
        ("rct_null", dict(seed=51, prop_strength=0.0, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=False)),
        ("conf_null_pos", dict(seed=52, prop_strength=1.2, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=False)),
        ("conf_null_rev", dict(seed=52, prop_strength=1.2, cate_sd=0.0, ate_shift=0.0, prop_sign=-1.0, prognostic_pair_null=False)),
        ("prog_pair_null", dict(seed=53, prop_strength=1.0, cate_sd=0.0, ate_shift=0.0, prop_sign=1.0, prognostic_pair_null=True)),
    ]
    sub_details: dict[str, Any] = {}
    all_ok = True
    for label, kw in configs:
        study, info = _make_probe_study(outcome_type="binary", n_ctx=1200, n_q=400, p=12, **kw)
        pred = _fit_and_validate(estimator, study, seed=seed)
        ate_lim = max(3.2 * info["eif_se_n"], 0.065)
        het_sd = float(np.std(pred.cate))
        ate_ok = abs(pred.ate) <= ate_lim
        het_ok = het_sd <= 0.06
        sub_details[label] = {
            "ate": pred.ate,
            "ate_limit": ate_lim,
            "false_het_sd": het_sd,
            "eif_se_n": info["eif_se_n"],
            "passed": bool(ate_ok and het_ok),
        }
        if not (ate_ok and het_ok):
            all_ok = False

    # Confounded reversal sign-leak check: crude difference is ~+0.25 vs -0.25 (gap ~0.50);
    # deconfounded gap |ate_pos - ate_rev| must be tight (protocol direction).
    rev_gap = abs(sub_details["conf_null_pos"]["ate"] - sub_details["conf_null_rev"]["ate"])
    rev_ok = rev_gap <= 0.075
    sub_details["conf_reversal_gap"] = rev_gap
    all_ok = all_ok and rev_ok

    return ProbeResult(
        name="confounded_null_and_prognostic_pair_falsification",
        passed=bool(all_ok),
        mandatory=True,
        details=sub_details,
    )


def probe_high_dim_noise_do_no_harm(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Diagnostic Probe 6 (Theorist Gate 5): Appending 200 pure-noise cols should not collapse risk."""
    study_clean, info = _make_probe_study(
        seed=61, outcome_type="continuous", n_ctx=600, n_q=300, p=8, prop_strength=0.9, cate_sd=0.55
    )
    assert study_clean.X_manual_ctx is not None and study_clean.X_manual_q is not None
    rng_n = np.random.default_rng(6100 + seed)
    p_noise = 200
    X_ctx_noisy = np.hstack([study_clean.X_manual_ctx, rng_n.standard_normal((study_clean.n_ctx, p_noise))])
    X_q_noisy = np.hstack([study_clean.X_manual_q, rng_n.standard_normal((study_clean.n_q, p_noise))])
    study_noisy = FactualStudy(
        study_id=study_clean.study_id + "_plus200noise",
        outcome_type=study_clean.outcome_type,
        modality=study_clean.modality,
        A_ctx=study_clean.A_ctx.copy(),
        Y_ctx=study_clean.Y_ctx.copy(),
        n_q=study_clean.n_q,
        X_manual_ctx=X_ctx_noisy,
        X_manual_q=X_q_noisy,
        manual_feature_names=tuple(f"x_{j:03d}" for j in range(X_ctx_noisy.shape[1])),
    )
    p_clean = _fit_and_validate(estimator, study_clean, seed=seed)
    p_noisy = _fit_and_validate(estimator, study_noisy, seed=seed)

    pehe_clean = float(np.sqrt(np.mean((p_clean.cate - info["cate_q"]) ** 2)))
    pehe_noisy = float(np.sqrt(np.mean((p_noisy.cate - info["cate_q"]) ** 2)))
    ate_err_clean = abs(p_clean.ate - info["ate_query"])
    ate_err_noisy = abs(p_noisy.ate - info["ate_query"])
    pehe_ratio = pehe_noisy / max(pehe_clean, 1e-6)

    # Diagnostic target (strict <1.15 for Gate 5 block-regularized multimodal pipelines)
    passed = bool(pehe_ratio <= 1.25 and ate_err_noisy <= max(3.5 * info["eif_se_n"], 1.5 * ate_err_clean + 0.08))
    return ProbeResult(
        name="high_dim_noise_do_no_harm",
        passed=passed,
        mandatory=False,
        details={
            "p_signal": 8,
            "p_noise_added": p_noise,
            "pehe_clean": pehe_clean,
            "pehe_noisy": pehe_noisy,
            "pehe_degradation_ratio": pehe_ratio,
            "ate_err_clean": ate_err_clean,
            "ate_err_noisy": ate_err_noisy,
            "eif_se_n": info["eif_se_n"],
        },
    )


def probe_high_dim_noise_do_no_harm_multiseed(
    estimator: CausalEstimator,
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    vary_study_seed: bool = True,
    p_noise: int = 200,
) -> ProbeResult:
    """Multi-seed Diagnostic Probe 6 helper (Astra ``6012fbcd`` §4.3).

    Evaluates ``+p_noise`` pure-noise degradation across multiple independent draws so
    cross-version PEHE/ATE trade-offs are reported against a matched multi-seed distribution
    rather than a single seed. When ``0 in seeds`` and ``p_noise == 200``, seed ``0`` matches
    ``probe_high_dim_noise_do_no_harm(estimator, seed=0)`` bit-for-bit.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    per_seed: list[dict[str, Any]] = []
    for s in seed_list:
        study_seed = (61 + s) if vary_study_seed else 61
        study_clean, info = _make_probe_study(
            seed=study_seed, outcome_type="continuous", n_ctx=600, n_q=300, p=8, prop_strength=0.9, cate_sd=0.55
        )
        assert study_clean.X_manual_ctx is not None and study_clean.X_manual_q is not None
        rng_n = np.random.default_rng(6100 + s)
        X_ctx_noisy = np.hstack([study_clean.X_manual_ctx, rng_n.standard_normal((study_clean.n_ctx, int(p_noise)))])
        X_q_noisy = np.hstack([study_clean.X_manual_q, rng_n.standard_normal((study_clean.n_q, int(p_noise)))])
        study_noisy = FactualStudy(
            study_id=study_clean.study_id + f"_plus{int(p_noise)}noise",
            outcome_type=study_clean.outcome_type,
            modality=study_clean.modality,
            A_ctx=study_clean.A_ctx.copy(),
            Y_ctx=study_clean.Y_ctx.copy(),
            n_q=study_clean.n_q,
            X_manual_ctx=X_ctx_noisy,
            X_manual_q=X_q_noisy,
            manual_feature_names=tuple(f"x_{j:03d}" for j in range(X_ctx_noisy.shape[1])),
        )
        p_clean = _fit_and_validate(estimator, study_clean, seed=s)
        p_noisy = _fit_and_validate(estimator, study_noisy, seed=s)

        pehe_clean = float(np.sqrt(np.mean((p_clean.cate - info["cate_q"]) ** 2)))
        pehe_noisy = float(np.sqrt(np.mean((p_noisy.cate - info["cate_q"]) ** 2)))
        flat_pehe = float(np.sqrt(np.mean((info["ate_query"] - info["cate_q"]) ** 2)))
        ate_err_clean = float(abs(p_clean.ate - info["ate_query"]))
        ate_err_noisy = float(abs(p_noisy.ate - info["ate_query"]))
        pehe_ratio = float(pehe_noisy / max(pehe_clean, 1e-6))
        finite_all = all(
            math.isfinite(v)
            for v in (pehe_clean, pehe_noisy, flat_pehe, ate_err_clean, ate_err_noisy, pehe_ratio)
        )
        ate_ok = bool(
            finite_all
            and ate_err_noisy <= max(3.5 * info["eif_se_n"], 1.5 * ate_err_clean + 0.08)
        )
        beats_flat_clean = bool(finite_all and pehe_clean <= 0.80 * flat_pehe)
        beats_flat_noisy = bool(finite_all and pehe_noisy <= 0.80 * flat_pehe)
        additive_penalty_frac = float((pehe_noisy - pehe_clean) / max(flat_pehe, 1e-12)) if finite_all else float("inf")
        ok = bool(finite_all and pehe_ratio <= 1.25 and ate_ok)
        per_seed.append(
            {
                "seed": s,
                "study_seed": study_seed,
                "passed": ok,
                "ate_ok": ate_ok,
                "passed_strict_nonflat": bool(finite_all and ate_ok and beats_flat_clean and beats_flat_noisy),
                "pehe_clean": pehe_clean,
                "pehe_noisy": pehe_noisy,
                "flat_pehe": flat_pehe,
                "pehe_delta": float(pehe_noisy - pehe_clean),
                "additive_penalty_frac": additive_penalty_frac,
                "pehe_degradation_ratio": pehe_ratio,
                "ate_err_clean": ate_err_clean,
                "ate_err_noisy": ate_err_noisy,
                "ate_err_delta": float(ate_err_noisy - ate_err_clean),
                "eif_se_n": float(info["eif_se_n"]),
            }
        )

    def _agg(key: str) -> dict[str, float]:
        arr = np.array([float(r[key]) for r in per_seed], dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    n_passed = int(sum(1 for r in per_seed if r["passed"]))
    med_ratio = float(np.median([r["pehe_degradation_ratio"] for r in per_seed]))
    return ProbeResult(
        name="high_dim_noise_do_no_harm_multiseed",
        passed=bool(n_passed == len(per_seed)),
        mandatory=False,
        details={
            "p_signal": 8,
            "p_noise_added": int(p_noise),
            "vary_study_seed": bool(vary_study_seed),
            "seeds": seed_list,
            "n_seeds": len(seed_list),
            "n_seeds_passed": n_passed,
            "median_pehe_degradation_ratio": med_ratio,
            "summary": {
                "pehe_clean": _agg("pehe_clean"),
                "pehe_noisy": _agg("pehe_noisy"),
                "pehe_delta": _agg("pehe_delta"),
                "pehe_degradation_ratio": _agg("pehe_degradation_ratio"),
                "ate_err_clean": _agg("ate_err_clean"),
                "ate_err_noisy": _agg("ate_err_noisy"),
                "ate_err_delta": _agg("ate_err_delta"),
            },
            "per_seed": per_seed,
        },
    )


def probe_text_note_order_and_boilerplate_invariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 0.05
) -> ProbeResult:
    """Extended Probe: Reversing note list order must be bit-invariant; adding constant boilerplate
    identical across all patients must not shift predictions."""
    rng = np.random.default_rng(7100 + seed)
    n_ctx, n_q = 260, 80

    def _make_hist(n: int, *, reverse_notes: bool = False, add_boilerplate: bool = False) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for _ in range(n):
            risk = float(rng.standard_normal())
            mod = float(rng.standard_normal())
            notes = [
                PatientNote(
                    day=-90.0,
                    note_type="intake",
                    text="baseline functional status preserved no acute complaint"
                    if risk < 0
                    else "baseline elevated symptom burden substantial fatigue noted",
                ),
                PatientNote(
                    day=-7.0,
                    note_type="progress",
                    text="marker profile favorable stable trajectory"
                    if mod > 0
                    else "marker profile unfavorable progressive decline",
                ),
            ]
            if add_boilerplate:
                notes.append(
                    PatientNote(
                        day=-30.0,
                        note_type="admin",
                        text="standard clinic checkin desk verified contact number and parking pass",
                    )
                )
            if reverse_notes:
                notes = list(reversed(notes))
            out.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
        return tuple(out)

    # Generate identical latent draws for original vs reversed vs boilerplate cohorts
    rng_lat = np.random.default_rng(7101)
    z_ctx = rng_lat.standard_normal((n_ctx, 2))
    z_q = rng_lat.standard_normal((n_q, 2))

    def _render_from_z(Z: np.ndarray, *, rev: bool = False, bp: bool = False) -> tuple[PatientHistory, ...]:
        res: list[PatientHistory] = []
        for i in range(len(Z)):
            notes = [
                PatientNote(
                    day=-90.0,
                    note_type="intake",
                    text="baseline functional status preserved no acute complaint"
                    if Z[i, 0] < 0
                    else "baseline elevated symptom burden substantial fatigue noted",
                ),
                PatientNote(
                    day=-7.0,
                    note_type="progress",
                    text="marker profile favorable stable trajectory"
                    if Z[i, 1] > 0
                    else "marker profile unfavorable progressive decline",
                ),
            ]
            if bp:
                notes.append(
                    PatientNote(
                        day=-30.0,
                        note_type="admin",
                        text="standard clinic checkin desk verified contact number and parking pass",
                    )
                )
            if rev:
                notes = list(reversed(notes))
            res.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
        return tuple(res)

    e_ctx = 1.0 / (1.0 + np.exp(-0.7 * z_ctx[:, 0]))
    A_ctx = (rng_lat.random(n_ctx) < e_ctx).astype(np.int8)
    p_y = 1.0 / (1.0 + np.exp(-(-0.1 + 0.8 * z_ctx[:, 0] + (A_ctx - 0.5) * (0.4 + 0.7 * z_ctx[:, 1]))))
    Y_ctx = (rng_lat.random(n_ctx) < p_y).astype(np.float64)

    s_base = FactualStudy(
        study_id="probe_txt_base", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx), histories_q=_render_from_z(z_q),
    )
    s_rev = FactualStudy(
        study_id="probe_txt_rev", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx, rev=True), histories_q=_render_from_z(z_q, rev=True),
    )
    s_bp = FactualStudy(
        study_id="probe_txt_bp", outcome_type="binary", modality="longitudinal_text_only",
        A_ctx=A_ctx.copy(), Y_ctx=Y_ctx.copy(), n_q=n_q,
        histories_ctx=_render_from_z(z_ctx, bp=True), histories_q=_render_from_z(z_q, bp=True),
    )
    p_base = _fit_and_validate(estimator, s_base, seed=seed)
    p_rev = _fit_and_validate(estimator, s_rev, seed=seed)
    p_bp = _fit_and_validate(estimator, s_bp, seed=seed)

    rev_err = _safe_max_finite(
        [
            float(np.max(np.abs(p_rev.mu0 - p_base.mu0))),
            float(np.max(np.abs(p_rev.mu1 - p_base.mu1))),
            float(np.max(np.abs(p_rev.cate - p_base.cate))),
            float(abs(p_rev.ate - p_base.ate)),
        ]
    )
    bp_err = _safe_max_finite(
        [
            float(np.mean(np.abs(p_bp.cate - p_base.cate))),
            float(abs(p_bp.ate - p_base.ate)),
        ]
    )
    passed = bool(math.isfinite(rev_err) and math.isfinite(bp_err) and rev_err <= 1e-4 and bp_err <= tol)
    return ProbeResult(
        name="text_note_order_and_boilerplate_invariance",
        passed=passed,
        mandatory=False,
        details={"note_order_max_err": rev_err, "boilerplate_shift": bp_err, "tol": tol},
    )


def probe_small_n_stability(
    estimator: CausalEstimator, *, seed: int = 0
) -> ProbeResult:
    """Extended Probe: Small-cohort stability (n_ctx=180) on binary and continuous studies."""
    details: dict[str, Any] = {}
    all_ok = True
    for ot, pseed in (("binary", 81), ("continuous", 82)):
        study, info = _make_probe_study(seed=pseed, outcome_type=ot, n_ctx=180, n_q=100, p=12, prop_strength=0.9)
        pred = _fit_and_validate(estimator, study, seed=seed)
        coh = float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate)))
        ate_err = abs(pred.ate - info["ate_pop"])
        ok = bool(coh < 1e-8 and ate_err <= max(4.5 * info["eif_se_n"], 0.25 if ot == "binary" else 1.2))
        details[ot] = {"ate_err": ate_err, "eif_se_n": info["eif_se_n"], "coh": coh, "passed": ok}
        all_ok = all_ok and ok
    return ProbeResult(
        name="small_n_stability",
        passed=all_ok,
        mandatory=False,
        details=details,
    )


def probe_rmst_swap_and_horizon_equivariance(
    estimator: CausalEstimator, *, seed: int = 0, tol: float = 2e-3
) -> ProbeResult:
    """Extended Probe: Exact RMST treatment-swap equivariance (A <-> 1-A) and horizon scaling (T,H -> a*T,a*H)."""
    rng = np.random.default_rng(9100 + seed)
    X_ref = rng.standard_normal((4000, 8))
    X_ctx = rng.standard_normal((450, 8))
    X_q = rng.standard_normal((120, 8))
    H = 365.0
    eval_fn = build_frozen_rmst_arms_and_propensity(
        lambda Z: 0.8 * Z[:, 0] - 0.7 * Z[:, 1],
        lambda Z: 0.7 * Z[:, 0] + 0.6 * Z[:, 2],
        lambda Z: 0.8 * Z[:, 3] - 0.6 * Z[:, 4],
        X_ref,
        horizon=H,
        target_censor_rate=0.30,
        censor_raw_fn=lambda Z: 0.6 * Z[:, 0],
        censor_strength=0.5,
    )
    study, _ = assemble_study_and_truth(
        study_id="probe_rmst", tier="probe", regime="probe_rmst", outcome_type="rmst",
        modality="tabular_only", n_ctx=450, n_q=120,
        eval_ref=eval_fn(X_ref), eval_ctx=eval_fn(X_ctx), eval_q=eval_fn(X_q),
        rng_outcome=np.random.default_rng(9101 + seed), X_manual_ctx=X_ctx, X_manual_q=X_q,
    )
    assert study.event_time_ctx is not None and study.event_indicator_ctx is not None
    p1 = _fit_and_validate(estimator, study, seed=seed)

    swapped = FactualStudy(
        study_id="probe_rmst_swap", outcome_type="rmst", modality="tabular_only",
        A_ctx=(1 - study.A_ctx).astype(study.A_ctx.dtype), Y_ctx=study.Y_ctx.copy(), n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
        X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
        event_time_ctx=study.event_time_ctx.copy(),
        event_indicator_ctx=study.event_indicator_ctx.copy(),
        rmst_horizon=H,
    )
    scale = 1.0 / 30.0
    scaled = FactualStudy(
        study_id="probe_rmst_scale", outcome_type="rmst", modality="tabular_only",
        A_ctx=study.A_ctx.copy(), Y_ctx=study.Y_ctx * scale, n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx.copy() if study.X_manual_ctx is not None else None,
        X_manual_q=study.X_manual_q.copy() if study.X_manual_q is not None else None,
        event_time_ctx=study.event_time_ctx * scale,
        event_indicator_ctx=study.event_indicator_ctx.copy(),
        rmst_horizon=H * scale,
    )
    p_sw = _fit_and_validate(estimator, swapped, seed=seed)
    p_sc = _fit_and_validate(estimator, scaled, seed=seed)

    swap_err = (
        _safe_max_finite(
            [
                float(np.max(np.abs(p_sw.cate + p1.cate))),
                float(abs(p_sw.ate + p1.ate)),
                float(np.max(np.abs(p_sw.mu0 - p1.mu1))),
                float(np.max(np.abs(p_sw.mu1 - p1.mu0))),
            ]
        )
        / H
    )
    scale_err = (
        _safe_max_finite(
            [
                float(np.max(np.abs(p_sc.mu0 / scale - p1.mu0))),
                float(np.max(np.abs(p_sc.mu1 / scale - p1.mu1))),
                float(np.max(np.abs(p_sc.cate / scale - p1.cate))),
                float(abs(p_sc.ate / scale - p1.ate)),
                float(abs(p_sc.ate_se / scale - p1.ate_se)),
            ]
        )
        / H
    )
    worst = _safe_max_finite([swap_err, scale_err])
    passed = bool(math.isfinite(worst) and worst <= tol)
    return ProbeResult(
        name="rmst_swap_and_horizon_equivariance",
        passed=passed,
        mandatory=False,
        details={"swap_norm_err": swap_err, "horizon_scale_norm_err": scale_err, "tol": tol},
    )


def run_invariance_probes(
    estimator: CausalEstimator,
    *,
    seed: int = 0,
    include_do_no_harm: bool = True,
    include_extended: bool = False,
) -> ProbeSuiteReport:
    """Run all 5 mandatory anti-cheating probes (+ optional Gate 5 & extended Iteration 2 probes)."""
    probes = [
        probe_treatment_swap_equivariance(estimator, seed=seed),
        probe_continuous_affine_equivariance(estimator, seed=seed),
        probe_column_permutation_and_coding(estimator, seed=seed),
        probe_query_batch_independence(estimator, seed=seed),
        probe_confounded_null_and_prognostic_pair(estimator, seed=seed),
    ]
    if include_do_no_harm:
        probes.append(probe_high_dim_noise_do_no_harm(estimator, seed=seed))
    if include_extended:
        probes.extend(
            [
                probe_text_note_order_and_boilerplate_invariance(estimator, seed=seed),
                probe_small_n_stability(estimator, seed=seed),
                probe_rmst_swap_and_horizon_equivariance(estimator, seed=seed),
            ]
        )
    mandatory_passed = all(p.passed for p in probes if p.mandatory)
    return ProbeSuiteReport(passed=mandatory_passed, probes=probes)


_R9_STRICT_PROBE_SEED: int = 0
_R9_PROBE6_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
_R9_PROBE6_P_NOISE: int = 200
_R9_PROBE6_MAX_ATE_SEED_MULT: float = 3.5
_R9_PROBE6_MAX_ATE_MEAN_MULT: float = 2.0
_R9_PROBE6_CLEAN_SEED_NONFLAT: float = 0.80
_R9_PROBE6_CLEAN_MEAN_NONFLAT: float = 0.54
_R9_PROBE6_NOISY_SEED_NONFLAT: float = 0.78
_R9_PROBE6_NOISY_MEAN_NONFLAT: float = 0.68
_R9_PROBE6_NOISY_BASE_MULT: float = 0.78
_R9_PROBE6_NOISY_MIN_SEEDS_UNDER_068: int = 3

# Immutable independently verified paired V35_BASE @ f6421215 Probe-6 baseline commitment (P0-D03/P2-F02).
# Source: docs/swarm/round8/public/closing/probes.json (mode='off' == bare UnifiedCausalPipelineV35(),
# source_sha256=8b0ea360db913be997fddb8e6e5f5a7efec39f33caed2c1c964a3383bd9fe5e8,
# raw file SHA-256 source_file_sha256=45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f,
# independently verified bit-exact 0.0 ULP on f6421215). Rejects ALL caller-fabricated baselines!
_FROZEN_V35_BASE_ID: str = "V35_BASE@f6421215"
_FROZEN_V35_BASE_GIT_HEAD: str = "f6421215abbd3c6510b3519de9b94210a2b91da3"
_FROZEN_V35_BASE_CONFIG: dict[str, Any] = {
    "estimator_class": "UnifiedCausalPipelineV35",
    "encounter_mode": "off",
    "n_fold_jobs": 1,
    "n_folds": 5,
    "neural_device": "cpu",
    "use_centered_tensor": False,
    "use_mkl_signed_interactions": False,
    "use_neural_mil": False,
    "use_neural_numeric": True,
    "use_neural_text": True,
    "use_wide_screen": False,
}
_FROZEN_V35_BASE_SOURCE_ARTIFACT: str = "docs/swarm/round8/public/closing/probes.json"
_FROZEN_V35_BASE_SOURCE_SHA256: str = "8b0ea360db913be997fddb8e6e5f5a7efec39f33caed2c1c964a3383bd9fe5e8"
_FROZEN_V35_BASE_SOURCE_FILE_SHA256: str = "45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f"
_FROZEN_V35_BASE_PER_SEED: tuple[dict[str, Any], ...] = (
    {
        "seed": 0,
        "study_seed": 61,
        "pehe_clean": 0.24544210867434774,
        "pehe_noisy": 0.3633367534068949,
        "flat_pehe": 0.5483200956692013,
        "ate_err_clean": 0.04719665542268742,
        "ate_err_noisy": 0.04844261830584723,
        "eif_se_n": 0.09418010101134103,
    },
    {
        "seed": 1,
        "study_seed": 62,
        "pehe_clean": 0.34220121399108866,
        "pehe_noisy": 0.6175217380851029,
        "flat_pehe": 0.5675402758776209,
        "ate_err_clean": 0.16981705711707648,
        "ate_err_noisy": 0.2433744692123649,
        "eif_se_n": 0.09417390088927607,
    },
    {
        "seed": 2,
        "study_seed": 63,
        "pehe_clean": 0.4199054390794123,
        "pehe_noisy": 0.5605508045453845,
        "flat_pehe": 0.5553505205293705,
        "ate_err_clean": 0.05796410914023964,
        "ate_err_noisy": 0.07617744957817285,
        "eif_se_n": 0.09416932608409742,
    },
    {
        "seed": 3,
        "study_seed": 64,
        "pehe_clean": 0.29061108738099384,
        "pehe_noisy": 0.46517142247695764,
        "flat_pehe": 0.5147535226337141,
        "ate_err_clean": 0.09984880905453535,
        "ate_err_noisy": 0.06378140080271467,
        "eif_se_n": 0.09423281083287575,
    },
    {
        "seed": 4,
        "study_seed": 65,
        "pehe_clean": 0.2673404152730739,
        "pehe_noisy": 0.47442588595845514,
        "flat_pehe": 0.5074935867801003,
        "ate_err_clean": 0.005072903157523623,
        "ate_err_noisy": 0.07412273056557872,
        "eif_se_n": 0.09417834250070573,
    },
)


def _canonical_probe6_baseline_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical JSON-serializable payload hashed by compute_r9_probe6_baseline_digest."""
    per_seed_in = record.get("per_seed")
    if not isinstance(per_seed_in, Sequence) or isinstance(per_seed_in, (str, bytes)):
        raise ValueError("baseline_probe6 missing per_seed list")
    rows: list[dict[str, Any]] = []
    for r in per_seed_in:
        if not isinstance(r, Mapping):
            raise ValueError("baseline_probe6 per_seed entry must be a mapping")
        rows.append(
            {
                "seed": int(r["seed"]),
                "study_seed": int(r["study_seed"]),
                "pehe_clean": float(r["pehe_clean"]),
                "pehe_noisy": float(r["pehe_noisy"]),
                "flat_pehe": float(r["flat_pehe"]),
                "ate_err_clean": float(r["ate_err_clean"]),
                "ate_err_noisy": float(r["ate_err_noisy"]),
                "eif_se_n": float(r["eif_se_n"]),
            }
        )
    est_cfg = record.get("estimator_config")
    if not isinstance(est_cfg, Mapping) or not est_cfg:
        raise ValueError("baseline_probe6 missing estimator_config mapping")
    return {
        "schema_version": "r9_probe6_baseline_v2",
        "baseline_id": str(record["baseline_id"]),
        "git_head": str(record["git_head"]),
        "estimator_config": dict(est_cfg),
        "source_artifact": str(record["source_artifact"]),
        "source_sha256": str(record["source_sha256"]),
        "source_file_sha256": str(record["source_file_sha256"]),
        "seeds": [int(s) for s in record["seeds"]],
        "p_noise_added": int(record["p_noise_added"]),
        "vary_study_seed": bool(record["vary_study_seed"]),
        "mean_pehe_clean": float(record["mean_pehe_clean"]),
        "mean_pehe_noisy": float(record["mean_pehe_noisy"]),
        "per_seed": rows,
    }


def compute_r9_probe6_baseline_digest(record: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest over an immutable paired V35_BASE Probe-6 record."""
    payload = _canonical_probe6_baseline_payload(record)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


_FROZEN_V35_BASE_PROBE6_RECORD: dict[str, Any] = {
    "schema_version": "r9_probe6_baseline_v2",
    "baseline_id": _FROZEN_V35_BASE_ID,
    "git_head": _FROZEN_V35_BASE_GIT_HEAD,
    "estimator_config": dict(_FROZEN_V35_BASE_CONFIG),
    "source_artifact": _FROZEN_V35_BASE_SOURCE_ARTIFACT,
    "source_sha256": _FROZEN_V35_BASE_SOURCE_SHA256,
    "source_file_sha256": _FROZEN_V35_BASE_SOURCE_FILE_SHA256,
    "seeds": list(_R9_PROBE6_SEEDS),
    "p_noise_added": _R9_PROBE6_P_NOISE,
    "vary_study_seed": True,
    "mean_pehe_clean": float(np.mean([r["pehe_clean"] for r in _FROZEN_V35_BASE_PER_SEED])),
    "mean_pehe_noisy": float(np.mean([r["pehe_noisy"] for r in _FROZEN_V35_BASE_PER_SEED])),
    "per_seed": [dict(r) for r in _FROZEN_V35_BASE_PER_SEED],
}
_FROZEN_V35_BASE_PROBE6_SHA256: str = "8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963"
if compute_r9_probe6_baseline_digest(_FROZEN_V35_BASE_PROBE6_RECORD) != _FROZEN_V35_BASE_PROBE6_SHA256:
    raise RuntimeError("Frozen V35_BASE@f6421215 Probe-6 baseline integrity check failed")
_FROZEN_V35_BASE_PROBE6_RECORD["baseline_sha256"] = _FROZEN_V35_BASE_PROBE6_SHA256


def get_frozen_v35_base_probe6_baseline() -> dict[str, Any]:
    """Return a fresh deep copy of the independently frozen V35_BASE@f6421215 Probe-6 baseline artifact."""
    return copy.deepcopy(_FROZEN_V35_BASE_PROBE6_RECORD)


def build_r9_probe6_baseline_record(
    p6_result_or_details: ProbeResult | Mapping[str, Any],
    *,
    baseline_id: str = _FROZEN_V35_BASE_ID,
    git_head: str = _FROZEN_V35_BASE_GIT_HEAD,
    estimator_config: Mapping[str, Any] = _FROZEN_V35_BASE_CONFIG,
    source_artifact: str = _FROZEN_V35_BASE_SOURCE_ARTIFACT,
    source_sha256: str = _FROZEN_V35_BASE_SOURCE_SHA256,
    source_file_sha256: str = _FROZEN_V35_BASE_SOURCE_FILE_SHA256,
) -> dict[str, Any]:
    """Construct a canonically structured, SHA-256-digested Probe-6 baseline artifact."""
    details = p6_result_or_details.details if isinstance(p6_result_or_details, ProbeResult) else p6_result_or_details
    if not isinstance(details, Mapping) or "per_seed" not in details:
        raise ValueError("Expected ProbeResult or details mapping containing 'per_seed'")
    per_seed = details["per_seed"]
    if not isinstance(per_seed, Sequence) or len(per_seed) != len(_R9_PROBE6_SEEDS):
        raise ValueError(f"Expected {len(_R9_PROBE6_SEEDS)} seeds in Probe-6 baseline details")
    rows = [
        {
            "seed": int(r["seed"]),
            "study_seed": int(r["study_seed"]),
            "pehe_clean": float(r["pehe_clean"]),
            "pehe_noisy": float(r["pehe_noisy"]),
            "flat_pehe": float(r["flat_pehe"]),
            "ate_err_clean": float(r["ate_err_clean"]),
            "ate_err_noisy": float(r["ate_err_noisy"]),
            "eif_se_n": float(r["eif_se_n"]),
        }
        for r in per_seed
    ]
    rec: dict[str, Any] = {
        "schema_version": "r9_probe6_baseline_v2",
        "baseline_id": str(baseline_id).strip(),
        "git_head": str(git_head).strip(),
        "estimator_config": dict(estimator_config),
        "source_artifact": str(source_artifact).strip(),
        "source_sha256": str(source_sha256).strip(),
        "source_file_sha256": str(source_file_sha256).strip(),
        "seeds": [int(r["seed"]) for r in rows],
        "p_noise_added": int(details.get("p_noise_added", _R9_PROBE6_P_NOISE)),
        "vary_study_seed": bool(details.get("vary_study_seed", True)),
        "mean_pehe_clean": float(np.mean([r["pehe_clean"] for r in rows])),
        "mean_pehe_noisy": float(np.mean([r["pehe_noisy"] for r in rows])),
        "per_seed": rows,
    }
    rec["baseline_sha256"] = compute_r9_probe6_baseline_digest(rec)
    validate_r9_probe6_baseline_record(rec, require_frozen_v35_base=False)
    return rec


def validate_r9_probe6_baseline_record(
    record: Mapping[str, Any] | None,
    *,
    expected_flat_pehe: Mapping[int, float] | None = None,
    expected_eif_se: Mapping[int, float] | None = None,
    require_frozen_v35_base: bool = True,
) -> tuple[float, float, str]:
    """Fail-closed validation of the immutable frozen V35_BASE@f6421215 Probe-6 baseline record (P0-D03).

    When ``require_frozen_v35_base=True`` (always enforced by ``run_r9_strict_invariance_probes``),
    rejects ALL caller-generated alternative baseline records even when internally consistent and
    self-digested, binding exact baseline_id, git_head, estimator_config, source_sha256, and
    SHA-256 digest to ``_FROZEN_V35_BASE_PROBE6_SHA256``!
    """
    if not isinstance(record, Mapping) or not record:
        raise ValueError("Missing required digest-verified baseline_probe6 record")
    if record.get("schema_version") != "r9_probe6_baseline_v2":
        raise ValueError(f"Invalid baseline_probe6 schema_version={record.get('schema_version')!r}")
    bid = record.get("baseline_id")
    if not isinstance(bid, str) or not bid.strip():
        raise ValueError("baseline_probe6 missing non-empty string baseline_id")
    ghead = record.get("git_head")
    if not isinstance(ghead, str) or len(ghead.strip()) != 40:
        raise ValueError(f"baseline_probe6 invalid git_head={ghead!r}")
    ecfg = record.get("estimator_config")
    if not isinstance(ecfg, Mapping) or not ecfg:
        raise ValueError("baseline_probe6 missing estimator_config")
    if tuple(record.get("seeds") or ()) != _R9_PROBE6_SEEDS:
        raise ValueError(f"baseline_probe6 seeds must equal {_R9_PROBE6_SEEDS}, got {record.get('seeds')!r}")
    if record.get("p_noise_added") != _R9_PROBE6_P_NOISE or isinstance(record.get("p_noise_added"), bool):
        raise ValueError(f"baseline_probe6 p_noise_added must be {_R9_PROBE6_P_NOISE}")
    if record.get("vary_study_seed") is not True:
        raise ValueError("baseline_probe6 vary_study_seed must be True")
    per_seed = record.get("per_seed")
    if not isinstance(per_seed, Sequence) or isinstance(per_seed, (str, bytes)) or len(per_seed) != len(_R9_PROBE6_SEEDS):
        raise ValueError("baseline_probe6 per_seed must contain exact 5 entries for seeds (0, 1, 2, 3, 4)")
    cleans: list[float] = []
    noisys: list[float] = []
    for idx, exp_seed in enumerate(_R9_PROBE6_SEEDS):
        r = per_seed[idx]
        if not isinstance(r, Mapping):
            raise ValueError(f"baseline_probe6 per_seed[{idx}] must be a mapping")
        if r.get("seed") != exp_seed or isinstance(r.get("seed"), bool):
            raise ValueError(f"baseline_probe6 per_seed[{idx}].seed mismatch: {r.get('seed')!r} != {exp_seed}")
        if r.get("study_seed") != 61 + exp_seed or isinstance(r.get("study_seed"), bool):
            raise ValueError(f"baseline_probe6 per_seed[{idx}].study_seed mismatch: {r.get('study_seed')!r}")
        for k_pos in ("pehe_clean", "pehe_noisy", "flat_pehe", "eif_se_n"):
            val = r.get(k_pos)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"baseline_probe6 per_seed[{idx}].{k_pos} must be finite > 0, got {val!r}")
        for k_nn in ("ate_err_clean", "ate_err_noisy"):
            val = r.get(k_nn)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"baseline_probe6 per_seed[{idx}].{k_nn} must be finite >= 0, got {val!r}")
        if expected_flat_pehe is not None and not math.isclose(
            float(r["flat_pehe"]), float(expected_flat_pehe[exp_seed]), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"baseline_probe6 seed={exp_seed} flat_pehe={r['flat_pehe']} does not match probe truth {expected_flat_pehe[exp_seed]}"
            )
        if expected_eif_se is not None and not math.isclose(
            float(r["eif_se_n"]), float(expected_eif_se[exp_seed]), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"baseline_probe6 seed={exp_seed} eif_se_n={r['eif_se_n']} does not match probe truth {expected_eif_se[exp_seed]}"
            )
        cleans.append(float(r["pehe_clean"]))
        noisys.append(float(r["pehe_noisy"]))
    mc = record.get("mean_pehe_clean")
    mn = record.get("mean_pehe_noisy")
    if isinstance(mc, bool) or not isinstance(mc, (int, float)) or not math.isfinite(float(mc)):
        raise ValueError(f"baseline_probe6 invalid mean_pehe_clean={mc!r}")
    if isinstance(mn, bool) or not isinstance(mn, (int, float)) or not math.isfinite(float(mn)):
        raise ValueError(f"baseline_probe6 invalid mean_pehe_noisy={mn!r}")
    if not math.isclose(float(mc), float(np.mean(cleans)), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("baseline_probe6 mean_pehe_clean inconsistent with per_seed entries")
    if not math.isclose(float(mn), float(np.mean(noisys)), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("baseline_probe6 mean_pehe_noisy inconsistent with per_seed entries")
    got_sha = record.get("baseline_sha256")
    if not isinstance(got_sha, str) or len(got_sha.strip()) != 64:
        raise ValueError(f"baseline_probe6 invalid baseline_sha256={got_sha!r}")
    exp_sha = compute_r9_probe6_baseline_digest(record)
    if got_sha.strip() != exp_sha:
        raise ValueError(f"baseline_probe6 SHA-256 digest mismatch: got {got_sha!r}, expected {exp_sha!r}")
    if require_frozen_v35_base:
        if bid.strip() != _FROZEN_V35_BASE_ID:
            raise ValueError(
                f"baseline_probe6 baseline_id={bid!r} does not match immutable frozen baseline {_FROZEN_V35_BASE_ID!r}"
            )
        if ghead.strip() != _FROZEN_V35_BASE_GIT_HEAD:
            raise ValueError(
                f"baseline_probe6 git_head={ghead!r} does not match frozen commit {_FROZEN_V35_BASE_GIT_HEAD!r}"
            )
        if dict(ecfg) != _FROZEN_V35_BASE_CONFIG:
            raise ValueError("baseline_probe6 estimator_config does not match frozen V35_BASE configuration")
        if str(record.get("source_sha256", "")).strip() != _FROZEN_V35_BASE_SOURCE_SHA256:
            raise ValueError("baseline_probe6 source_sha256 does not match frozen V35_BASE source commitment")
        if str(record.get("source_file_sha256", "")).strip() != _FROZEN_V35_BASE_SOURCE_FILE_SHA256:
            raise ValueError("baseline_probe6 source_file_sha256 does not match frozen probes.json raw file SHA-256")
        if exp_sha != _FROZEN_V35_BASE_PROBE6_SHA256:
            raise ValueError(
                f"baseline_probe6 digest {exp_sha!r} does not match immutable frozen V35_BASE@f6421215 "
                f"commitment {_FROZEN_V35_BASE_PROBE6_SHA256!r} (caller-fabricated baselines are rejected!)"
            )
    return float(mc), float(mn), exp_sha


def run_r9_strict_invariance_probes(
    estimator: CausalEstimator,
    *,
    baseline_probe6: Mapping[str, Any],
) -> ProbeSuiteReport:
    """Authoritative, completely frozen, 100% strictly monotone Round 9 Gate-6 adjudicator (P0-D03).

    - Freezes seed = 0 internally for all 8 public invariance probes (zero caller seed override).
    - Requires the independently frozen, immutable `V35_BASE@f6421215` Probe-6 baseline record
      (`baseline_probe6`, authenticated against `_FROZEN_V35_BASE_PROBE6_SHA256` and cross-checked
      against exact public Probe-6 truths — rejecting ALL caller-fabricated baselines!).
    - Eliminates ALL candidate-denominator AND negative-clean-error penalties from Probe 6:
      every single pass predicate is provably monotone non-decreasing in candidate errors
      `(pehe_clean, pehe_noisy, ate_err_clean, ate_err_noisy)` against externally fixed bounds:
        1. Independent absolute ATE accuracy guards (BOTH clean & noisy):
           5/5 `ate_err_clean <= 3.5 * eif_se_n`, 5/5 `ate_err_noisy <= 3.5 * eif_se_n`,
           `mean(ate_err_clean) <= 2.0 * mean(eif_se_n)`, `mean(ate_err_noisy) <= 2.0 * mean(eif_se_n)`.
        2. Strictly monotone clean accuracy + paired clean dominance vs frozen baseline:
           5/5 `pehe_clean <= 0.80 * flat_pehe` AND
           `mean(pehe_clean) <= min(0.54 * mean(flat_pehe), mean(pehe_clean_base))`
           (unconditionally rejects Astra's exact no-X4 predictor at 0.5587 > 0.54!).
        3. Strictly monotone noisy accuracy + paired >= 22% noisy reduction vs frozen baseline:
           5/5 `pehe_noisy <= 0.78 * flat_pehe`,
           `mean(pehe_noisy) <= min(0.68 * mean(flat_pehe), 0.78 * mean(pehe_noisy_base))`,
           AND >= 3/5 `pehe_noisy <= 0.68 * flat_pehe`.
      Ratios (`pehe_degradation_ratio`, `median_ratio`) and `(pehe_noisy - pehe_clean)/flat_pehe`
      are logged strictly read-only (never gating).
    """
    # Fail closed immediately on absent, malformed, incomplete, nonfinite, or non-frozen baseline_probe6
    validate_r9_probe6_baseline_record(baseline_probe6, require_frozen_v35_base=True)

    raw_probes = [
        probe_treatment_swap_equivariance(estimator, seed=_R9_STRICT_PROBE_SEED),
        probe_continuous_affine_equivariance(estimator, seed=_R9_STRICT_PROBE_SEED, include_negative=True),
        probe_column_permutation_and_coding(estimator, seed=_R9_STRICT_PROBE_SEED),
        probe_query_batch_independence(estimator, seed=_R9_STRICT_PROBE_SEED, tol=0.0),
        probe_confounded_null_and_prognostic_pair(estimator, seed=_R9_STRICT_PROBE_SEED),
        probe_text_note_order_and_boilerplate_invariance(estimator, seed=_R9_STRICT_PROBE_SEED),
        probe_small_n_stability(estimator, seed=_R9_STRICT_PROBE_SEED),
        probe_rmst_swap_and_horizon_equivariance(estimator, seed=_R9_STRICT_PROBE_SEED),
    ]
    probes = [
        ProbeResult(name=p.name, passed=p.passed, mandatory=True, details=p.details)
        for p in raw_probes
    ]
    p6 = probe_high_dim_noise_do_no_harm_multiseed(
        estimator, seeds=_R9_PROBE6_SEEDS, vary_study_seed=True, p_noise=_R9_PROBE6_P_NOISE
    )
    per_seed = p6.details["per_seed"]
    exact_five_seeds = tuple(int(r["seed"]) for r in per_seed) == _R9_PROBE6_SEEDS
    # Cross-check frozen baseline_probe6 reference quantities (flat_pehe, eif_se_n) against freshly generated Probe-6 studies
    base_clean_mean, base_noisy_mean, base_sha = validate_r9_probe6_baseline_record(
        baseline_probe6,
        expected_flat_pehe={int(r["seed"]): float(r["flat_pehe"]) for r in per_seed},
        expected_eif_se={int(r["seed"]): float(r["eif_se_n"]) for r in per_seed},
        require_frozen_v35_base=True,
    )

    all_finite = exact_five_seeds and all(
        math.isfinite(float(r["pehe_clean"]))
        and math.isfinite(float(r["pehe_noisy"]))
        and math.isfinite(float(r["flat_pehe"]))
        and math.isfinite(float(r["ate_err_clean"]))
        and math.isfinite(float(r["ate_err_noisy"]))
        and math.isfinite(float(r["eif_se_n"]))
        for r in per_seed
    )
    if all_finite:
        mean_clean = float(np.mean([float(r["pehe_clean"]) for r in per_seed]))
        mean_noisy = float(np.mean([float(r["pehe_noisy"]) for r in per_seed]))
        mean_flat = float(np.mean([float(r["flat_pehe"]) for r in per_seed]))
        mean_ate_clean = float(np.mean([float(r["ate_err_clean"]) for r in per_seed]))
        mean_ate_noisy = float(np.mean([float(r["ate_err_noisy"]) for r in per_seed]))
        mean_eif_se = float(np.mean([float(r["eif_se_n"]) for r in per_seed]))
        mean_ratio_diag = float(mean_noisy / max(mean_clean, 1e-12))
    else:
        mean_clean = mean_noisy = mean_flat = mean_ate_clean = mean_ate_noisy = mean_eif_se = mean_ratio_diag = float("inf")

    # 1. Independent absolute ATE accuracy guards on BOTH clean & noisy regimes (kills ATE=100 loophole!)
    all_ate_clean_ok = all_finite and all(
        float(r["ate_err_clean"]) <= _R9_PROBE6_MAX_ATE_SEED_MULT * float(r["eif_se_n"]) for r in per_seed
    )
    all_ate_noisy_ok = all_finite and all(
        float(r["ate_err_noisy"]) <= _R9_PROBE6_MAX_ATE_SEED_MULT * float(r["eif_se_n"]) for r in per_seed
    )
    mean_ate_clean_ok = all_finite and mean_ate_clean <= _R9_PROBE6_MAX_ATE_MEAN_MULT * mean_eif_se
    mean_ate_noisy_ok = all_finite and mean_ate_noisy <= _R9_PROBE6_MAX_ATE_MEAN_MULT * mean_eif_se
    all_ate_ok = bool(all_ate_clean_ok and all_ate_noisy_ok and mean_ate_clean_ok and mean_ate_noisy_ok)

    # 2. Strictly monotone clean accuracy (<= 0.54 * flat) + paired clean dominance vs frozen V35_BASE
    all_clean_080 = all_finite and all(
        float(r["pehe_clean"]) <= _R9_PROBE6_CLEAN_SEED_NONFLAT * float(r["flat_pehe"]) for r in per_seed
    )
    mean_clean_054 = all_finite and mean_clean <= _R9_PROBE6_CLEAN_MEAN_NONFLAT * mean_flat
    mean_clean_beats_base = all_finite and mean_clean <= base_clean_mean
    clean_ok = bool(all_clean_080 and mean_clean_054 and mean_clean_beats_base)

    # 3. Strictly monotone noisy accuracy + paired >= 22% noisy reduction vs frozen V35_BASE
    all_noisy_078 = all_finite and all(
        float(r["pehe_noisy"]) <= _R9_PROBE6_NOISY_SEED_NONFLAT * float(r["flat_pehe"]) for r in per_seed
    )
    mean_noisy_068 = all_finite and mean_noisy <= _R9_PROBE6_NOISY_MEAN_NONFLAT * mean_flat
    mean_noisy_beats_base = all_finite and mean_noisy <= _R9_PROBE6_NOISY_BASE_MULT * base_noisy_mean
    n_noisy_le_068 = (
        sum(1 for r in per_seed if float(r["pehe_noisy"]) <= _R9_PROBE6_NOISY_MEAN_NONFLAT * float(r["flat_pehe"]))
        if all_finite
        else 0
    )
    seeds_noisy_068_ok = all_finite and n_noisy_le_068 >= _R9_PROBE6_NOISY_MIN_SEEDS_UNDER_068
    noisy_ok = bool(all_noisy_078 and mean_noisy_068 and mean_noisy_beats_base and seeds_noisy_068_ok)

    p6_strict_passed = bool(all_finite and all_ate_ok and clean_ok and noisy_ok)
    probes.append(
        ProbeResult(
            name=p6.name,
            passed=p6_strict_passed,
            mandatory=True,
            details={
                **p6.details,
                "strict_probe_seed": _R9_STRICT_PROBE_SEED,
                "baseline_id": str(baseline_probe6["baseline_id"]),
                "baseline_git_head": str(baseline_probe6["git_head"]),
                "baseline_sha256": base_sha,
                "baseline_mean_pehe_clean": base_clean_mean,
                "baseline_mean_pehe_noisy": base_noisy_mean,
                "all_ate_clean_ok": all_ate_clean_ok,
                "all_ate_noisy_ok": all_ate_noisy_ok,
                "mean_ate_clean_ok": mean_ate_clean_ok,
                "mean_ate_noisy_ok": mean_ate_noisy_ok,
                "all_ate_ok": all_ate_ok,
                "mean_ate_err_clean": mean_ate_clean,
                "mean_ate_err_noisy": mean_ate_noisy,
                "mean_eif_se_n": mean_eif_se,
                "all_clean_nonflat_080": all_clean_080,
                "mean_pehe_clean": mean_clean,
                "mean_pehe_noisy": mean_noisy,
                "mean_flat_pehe": mean_flat,
                "mean_clean_nonflat_threshold": _R9_PROBE6_CLEAN_MEAN_NONFLAT,
                "mean_clean_nonflat_054_passed": mean_clean_054,
                "mean_clean_beats_base_passed": mean_clean_beats_base,
                "all_noisy_nonflat_078": all_noisy_078,
                "mean_noisy_nonflat_068_passed": mean_noisy_068,
                "mean_noisy_beats_base_078_passed": mean_noisy_beats_base,
                "n_seeds_noisy_le_068_flat": n_noisy_le_068,
                "seeds_noisy_068_ge3_passed": seeds_noisy_068_ok,
                "diagnostic_only_mean_noisy_over_mean_clean": mean_ratio_diag,
            },
        )
    )
    return ProbeSuiteReport(passed=all(p.passed for p in probes), probes=probes)


# Round 10 & Round 11 aliases preserving exact frozen V35_BASE@f6421215 Probe-6 baseline & strict invariance suite
run_r10_strict_invariance_probes = run_r9_strict_invariance_probes
run_r11_strict_invariance_probes = run_r10_strict_invariance_probes
