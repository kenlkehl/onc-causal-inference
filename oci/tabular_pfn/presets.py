"""Named training recipes for SparseTabularCausalPFN (``train --preset NAME``).

``v5_s45k_legacy`` is the recipe of ``artifacts/tabular_causal_pfn_v5_h200``
(``scripts/run_tabular_pfn_v5_h200.sh``): its saved model, prior, and training
settings equal this preset's. ``v5_fixed`` is the same recipe and seed with the
pre-registered numerical fixes switched on (exact leave-one-out ridge residuals
with leverage masking, and no squared channel on columns with at most two
distinct context values); see ``docs/design_notes/pfn_sealed_preregistration.md``.

Each preset has three parts: ``run`` (arguments of ``run_tabular_training``),
``prior`` (``PriorConfig``), and ``model`` (``TabularModelConfig``). Fields a
preset leaves out take their dataclass defaults.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict

from .model import TabularModelConfig
from .prior import PriorConfig

#: Keys of a preset's ``run`` part that a resumed run must keep unchanged.
RUN_KEYS = (
    "steps", "min_context_size", "context_size", "query_size", "grad_accum_steps", "lr",
    "weight_decay", "warmup_steps", "save_every", "eval_every", "eval_studies",
    "eval_context_size", "eval_num_features", "seed",
)

_V5_RUN = {
    "steps": 45_000, "min_context_size": 80, "context_size": 8000, "query_size": 128,
    "grad_accum_steps": 12, "lr": 2.5e-4, "weight_decay": 1e-2, "warmup_steps": 800,
    "save_every": 1000, "eval_every": 1000, "eval_studies": 64, "eval_context_size": 800,
    "eval_num_features": 500, "seed": 42,
}
_V5_PRIOR = {
    "min_features": 20, "max_features": 3500,
    "family_weights": (0.16, 0.10, 0.16, 0.16, 0.14, 0.14, 0.14),
    "null_hte_prob": 0.25, "instrument_prob": 0.70, "unmeasured_conf_prob": 0.25,
    "extraction_noise_prob": 0.40, "fragmented_dup_prob": 0.55, "collider_prob": 0.45,
    "dense_conf_prob": 0.30, "mnar_prob": 0.50, "rd_scale_prob": 0.25, "rct_prob": 0.08,
    "max_treatment_logit_std": 3.2, "design_bank_path": None,
}
_V5_MODEL = {
    "col_dim": 320, "study_width": 320, "study_layers": 8, "col_attn_layers": 4, "heads": 8,
    "top_k_nuis": 160, "top_k_cate": 128, "attn_slots": 64, "pair_top_k": 20, "epi_pair_k": 32,
    "ridge_grid_size": 9, "decouple_rlearner_propensity": True, "use_v3_solver_basis": True,
    "use_v4_interactions": True, "use_v5_epistasis": True,
}

PRESETS: dict[str, dict] = {
    "v5_s45k_legacy": {
        "description": "SparseTabularCausalPFN v5, 45,000 steps, legacy numerics (format 1 behaviour).",
        "checkpoint": "final",
        "run": _V5_RUN,
        "prior": _V5_PRIOR,
        "model": {**_V5_MODEL, "loo_mode": "clamp_legacy", "zero_x2_binary": False},
    },
    "v5_fixed": {
        "description": "v5 recipe and seed with exact leave-one-out ridge residuals (leverage "
        "mask 0.98) and the squared channel zeroed on columns with at most two distinct context values.",
        "checkpoint": "final",
        "run": _V5_RUN,
        "prior": _V5_PRIOR,
        "model": {**_V5_MODEL, "loo_mode": "exact", "loo_max_leverage": 0.98, "zero_x2_binary": True},
    },
}


def get_preset(name: str) -> dict:
    """A deep copy of preset ``name``, with every config field resolved."""

    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = copy.deepcopy(PRESETS[name])
    preset["name"] = name
    preset["prior"] = _jsonable(asdict(PriorConfig(**{**preset["prior"], "design_split": "train"})))
    preset["model"] = asdict(TabularModelConfig(**preset["model"]))
    return preset


def preset_sha256(preset: dict) -> str:
    """SHA-256 of a resolved preset's canonical JSON."""

    return hashlib.sha256(json.dumps(_jsonable(preset), sort_keys=True).encode()).hexdigest()


#: ``PriorConfig`` fields with a ``train`` flag of the same name.
PRIOR_FLAGS = (
    "min_features", "max_features", "null_hte_prob", "instrument_prob", "unmeasured_conf_prob",
    "extraction_noise_prob", "fragmented_dup_prob", "collider_prob", "dense_conf_prob", "mnar_prob",
    "rd_scale_prob", "rct_prob", "max_treatment_logit_std",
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
