"""Named training recipes for SparseTabularCausalPFN (``train --preset NAME``).

Recipe names identify the model class and the outcome mixture, prior round or training date.

* ``SparseTabularCausalPFN``: shared study generator with binary (50%), affine-invariant continuous (25%),
  and direct restricted mean survival time (RMST, 25%) outcomes,
  partial/noisy confounder & modifier role-hint training (50%), gradient-calibrated scale-normalized
  ``rmse_mse`` CATE supervision (``cate_loss_weight=0.85``) plus direct ARD CATE supervision on
  gates/solvers (``ard_cate_loss_weight=0.35``), and periodic gradient-balance probing
  (``grad_probe_studies=6``).
* ``SparseTabularCausalPFN_programs_round01``: the ``SparseTabularCausalPFN_2026-12-09``
  model settings, with context sizes up to 20,000 (log-uniform from 80) and a 20,000-row
  monitor (``eval_large_context_size``), trained on the round-1 program library
  (``benchmarks/prior_rounds/library/round_01.json``: simplicity-weighted grammar
  programs, named small-P programs, and the eight legacy families as macros run with the
  2026-12-09 prior settings), with the small-P model fixes (``small_p_fixes``).
* ``SparseTabularCausalPFN_2026-12-09``: production recipe using the
  8-family prior (adding ``informative_presence_ehr`` for exhaustive
  informative/non-informative missingness, burstiness, dropout, and SES/access
  colliders with nonlinear and interacting mechanisms, over 1-5 modality blocks
  whose sampled set decides which columns exist: ``presence_modality_blocks``), exact fp64 leave-one-out
  ridge residuals with 0.98 leverage masking, and zeroed squared channel on
  two-valued columns.
* ``SparseTabularCausalPFN_2026-12-08``: archived 7-family recipe with exact
  LOO ridge residuals and binary squared-channel zeroing.
* ``SparseTabularCausalPFN_2026-11-29``: archived 7-family baseline recipe
  with legacy clamped fp32 LOO residuals.

Each preset has three parts: ``run`` (arguments of ``run_tabular_training``),
``prior`` (``PriorConfig``), and ``model`` (``TabularModelConfig``). Fields a
preset leaves out take their dataclass defaults. :func:`preset_sha256` leaves out config
fields added after a preset was written while they hold their defaults
(:data:`HASH_OMIT_AT_DEFAULT`), so the archived presets keep their hashes.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict

from .model import TabularModelConfig
from .prior import UNIFIED_LIBRARY, PriorConfig

#: Keys of a preset's ``run`` part that a resumed run must keep unchanged.
RUN_KEYS = (
    "steps", "min_context_size", "context_size", "query_size", "grad_accum_steps", "lr",
    "weight_decay", "warmup_steps", "save_every", "eval_every", "eval_studies",
    "eval_context_size", "eval_num_features", "eval_large_context_size", "eval_large_studies",
    "grad_probe_studies", "seed",
)
#: ``run`` keys added after runs were first recorded, with their defaults: a recorded run
#: without the key holds the default (resume checks), and presets that leave the key out
#: keep their hashes.
RUN_KEY_DEFAULTS = {"eval_large_context_size": 0, "eval_large_studies": 0, "grad_probe_studies": 0}

_BASE_RUN = {
    "steps": 45_000, "min_context_size": 80, "context_size": 8000, "query_size": 128,
    "grad_accum_steps": 12, "lr": 2.5e-4, "weight_decay": 1e-2, "warmup_steps": 800,
    "save_every": 1000, "eval_every": 1000, "eval_studies": 64, "eval_context_size": 800,
    "eval_num_features": 500, "seed": 42,
}
_PRIOR_7_FAMILY = {
    "min_features": 20, "max_features": 3500,
    "family_weights": (0.16, 0.10, 0.16, 0.16, 0.14, 0.14, 0.14, 0.0),
    "null_hte_prob": 0.25, "instrument_prob": 0.70, "unmeasured_conf_prob": 0.25,
    "extraction_noise_prob": 0.40, "fragmented_dup_prob": 0.55, "collider_prob": 0.45,
    "dense_conf_prob": 0.30, "mnar_prob": 0.50, "rd_scale_prob": 0.25, "rct_prob": 0.08,
    "max_treatment_logit_std": 3.2, "design_bank_path": None,
}
_PRIOR_8_FAMILY = {
    **_PRIOR_7_FAMILY,
    "family_weights": (0.14, 0.08, 0.14, 0.14, 0.12, 0.12, 0.12, 0.14),
    "presence_modality_blocks": True,
}
_BASE_MODEL = {
    "col_dim": 320, "study_width": 320, "study_layers": 8, "col_attn_layers": 4, "heads": 8,
    "top_k_nuis": 160, "top_k_cate": 128, "attn_slots": 64, "pair_top_k": 20, "epi_pair_k": 32,
    "ridge_grid_size": 9, "decouple_rlearner_propensity": True, "use_v3_solver_basis": True,
    "use_v4_interactions": True, "use_v5_epistasis": True,
}
#: Round-1 run settings: contexts up to 20,000 rows and a large-context monitor.
_ROUND01_RUN = {**_BASE_RUN, "context_size": 20_000, "eval_large_context_size": 20_000, "eval_large_studies": 8}
#: Round-1 program library (relative to the repository root; its file hash is recorded in
#: ``train_args.json`` and every checkpoint).
ROUND01_LIBRARY = "benchmarks/prior_rounds/library/round_01.json"

PRESETS: dict[str, dict] = {
    "SparseTabularCausalPFN": {
        "description": "Experimental fixed unified study prior supporting binary (50%), "
        "affine-invariant continuous (25%), and direct restricted mean survival time (RMST, 25%) "
        "outcomes, user-designated confounder/modifier candidate hints (50% partial/noisy hint "
        "training), and primary plus auxiliary CATE supervision with gradient-balance "
        "measurements at each evaluation.",
        "checkpoint": "final",
        "run": {**_ROUND01_RUN, "grad_probe_studies": 6},
        "prior": {
            "library_path": UNIFIED_LIBRARY,
            "continuous_outcome_prob": 0.25,
            "survival_outcome_prob": 0.25,
            "survival_estimand": "rmst",
            "role_hint_prob": 0.50,
        },
        "model": {
            **_BASE_MODEL,
            "loo_mode": "exact",
            "loo_max_leverage": 0.98,
            "zero_x2_binary": True,
            "small_p_fixes": True,
            "enable_multi_outcome": True,
            "enable_rmst": True,
            "rmst_full_support": True,
            "enable_role_hints": True,
            "cate_loss_normalize": True,
            "cate_loss_type": "rmse_mse",
            "cate_loss_weight": 0.85,
            "ard_cate_loss_weight": 0.35,
            "rare_rate_anchors": True,
            "ridge_precision": "mixed",
            "attention_precision": "fp32_eval",
        },
    },
    "SparseTabularCausalPFN_programs_round01": {
        "description": "SparseTabularCausalPFN on the round-1 program library (grammar programs, named "
        "small-P programs, and the eight legacy families with the 2026-12-09 prior settings), with the "
        "2026-12-09 model settings plus the small-P model fixes, context sizes 80 to 20,000, and a "
        "20,000-row monitor.",
        "checkpoint": "final",
        "run": _ROUND01_RUN,
        "prior": {**_PRIOR_8_FAMILY, "library_path": ROUND01_LIBRARY},
        "model": {**_BASE_MODEL, "loo_mode": "exact", "loo_max_leverage": 0.98, "zero_x2_binary": True,
                  "small_p_fixes": True},
    },
    "SparseTabularCausalPFN_2026-12-09": {
        "description": "SparseTabularCausalPFN (2026-12-09): 8-family prior with informative_presence_ehr "
        "(bursts, dropout, SES/access colliders, nonlinear/interacting presence), exact fp64 LOO ridge "
        "(leverage mask 0.98), and zeroed squared channel on two-valued columns.",
        "checkpoint": "final",
        "run": _BASE_RUN,
        "prior": _PRIOR_8_FAMILY,
        "model": {**_BASE_MODEL, "loo_mode": "exact", "loo_max_leverage": 0.98, "zero_x2_binary": True},
    },
    "SparseTabularCausalPFN_2026-12-08": {
        "description": "Archived 7-family SparseTabularCausalPFN with exact fp64 LOO ridge (leverage "
        "mask 0.98) and zeroed squared channel on two-valued columns.",
        "checkpoint": "final",
        "run": _BASE_RUN,
        "prior": _PRIOR_7_FAMILY,
        "model": {**_BASE_MODEL, "loo_mode": "exact", "loo_max_leverage": 0.98, "zero_x2_binary": True},
    },
    "SparseTabularCausalPFN_2026-11-29": {
        "description": "Archived 7-family SparseTabularCausalPFN, 45,000 steps, legacy clamped LOO numerics.",
        "checkpoint": "final",
        "run": _BASE_RUN,
        "prior": _PRIOR_7_FAMILY,
        "model": {**_BASE_MODEL, "loo_mode": "clamp_legacy", "zero_x2_binary": False},
    },
}


# Match the active architecture, training budget and endpoints, preserving
# the archived control's covariates and family mixture.
PRESETS["SparseTabularCausalPFN_round01_control"] = {
    **copy.deepcopy(PRESETS["SparseTabularCausalPFN"]),
    "description": "Mixed-outcome matched reference with the original Round 1 measurement settings.",
    "prior": {**_PRIOR_8_FAMILY, **PRESETS["SparseTabularCausalPFN"]["prior"], "library_path": ROUND01_LIBRARY},
}

# Backward-compatible CLI spelling. Resolve both names to one configuration and hash.
PRESETS["SparseTabularCausalPFN_unified"] = PRESETS["SparseTabularCausalPFN"]


def get_preset(name: str) -> dict:
    """A deep copy of preset ``name``, with every config field resolved."""

    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = copy.deepcopy(PRESETS[name])
    preset["name"] = name.removesuffix("_unified")
    preset["prior"] = _jsonable(asdict(PriorConfig(**{**preset["prior"], "design_split": "train"})))
    preset["model"] = asdict(TabularModelConfig(**preset["model"]))
    return preset


#: Config fields added after presets were first recorded, with their defaults. A resolved
#: preset that holds a field's default leaves it out of :func:`preset_sha256`.
HASH_OMIT_AT_DEFAULT = {
    "prior": {
        "presence_modality_blocks": False,
        "library_path": None,
        "continuous_outcome_prob": 0.0,
        "survival_outcome_prob": 0.0,
        "survival_estimand": "log_hr",
        "role_hint_prob": 0.0,
    },
    "model": {
        "rare_rate_anchors": False,
        "ridge_precision": "original",
        "attention_precision": "auto",
        "small_p_fixes": False,
        "small_p_em_min_features": 8,
        "enable_multi_outcome": False,
        "enable_rmst": False,
        "rmst_full_support": False,
        "enable_role_hints": False,
        "cate_loss_normalize": False,
        "cate_loss_type": "mse",
        "ard_cate_loss_weight": 0.0,
    },
}


def effective_unified_fields(data):
    keys = {"library_path", "continuous_outcome_prob", "survival_outcome_prob", "survival_estimand", "role_hint_prob"}
    return {k: v for k, v in data.items() if k in keys}


def preset_sha256(preset: dict) -> str:
    """SHA-256 of a resolved preset's canonical JSON (fields of :data:`HASH_OMIT_AT_DEFAULT`
    that hold their defaults are left out)."""

    body = copy.deepcopy(_jsonable(preset))
    library = body.get("prior", {}).get("library_path")
    if library and library != ROUND01_LIBRARY:
        from .program_prior import UnifiedPrior, load_library

        if library == UNIFIED_LIBRARY or isinstance(load_library(library), UnifiedPrior):
            body["prior"] = effective_unified_fields(body["prior"])
    for part, omit in HASH_OMIT_AT_DEFAULT.items():
        section = body.get(part)
        if isinstance(section, dict):
            for key, default in omit.items():
                if key in section and section[key] == default:
                    del section[key]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


#: ``PriorConfig`` fields with a ``train`` flag (``--prior-library`` for ``library_path``; the
#: other flags are named after their fields).
PRIOR_FLAGS = (
    "min_features", "max_features", "null_hte_prob", "instrument_prob", "unmeasured_conf_prob",
    "extraction_noise_prob", "fragmented_dup_prob", "collider_prob", "dense_conf_prob", "mnar_prob",
    "rd_scale_prob", "rct_prob", "max_treatment_logit_std", "presence_modality_blocks", "library_path",
    "continuous_outcome_prob", "survival_outcome_prob", "survival_estimand", "role_hint_prob",
)


def cli_defaults(preset: dict, *, command: str) -> dict:
    """``argparse`` defaults that a resolved preset supplies to ``train`` or ``resume``.

    ``resume`` takes only the ``run`` part (the model and prior come from the
    checkpoint). Prior fields without a flag must keep their defaults.
    """

    out = dict(preset["run"])
    if command != "train":
        return out
    prior = preset["prior"]
    flagged = set(PRIOR_FLAGS) | {"family_weights", "design_bank_path", "design_split"}
    defaults = _jsonable(asdict(PriorConfig()))
    hidden = {k: v for k, v in prior.items() if k not in flagged and v != defaults[k]}
    if hidden:
        raise ValueError(f"preset {preset['name']!r} sets prior fields that have no flag: {sorted(hidden)}")
    out.update({k: prior[k] for k in PRIOR_FLAGS})
    out["family_weights"] = ",".join(repr(float(w)) for w in prior["family_weights"])
    out["design_bank"] = prior["design_bank_path"]
    out.update(preset["model"])
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value
