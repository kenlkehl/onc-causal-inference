"""Named Stage-3 training recipes (``python -m oci.longitudinal.option_b train --preset NAME``).

``coadapt_s1200_legacy`` is the recipe of ``artifacts/multimodal_causal_pfn_coadapt``
(the default two-phase co-adaptation of ``scripts/train_multimodal_pfn_h200.sh``,
run when only ``artifacts/mmai_v23_option_b_v8_cache`` existed); its best
checkpoint is step 1,200. ``coadapt_fixed`` is the same recipe and seed with the
changes pre-registered in Part A4 of
``docs/design_notes/pfn_sealed_preregistration.md``:

* it starts from the final checkpoint of ``v5_fixed`` (the tabular head with
  exact leave-one-out ridge residuals and no squared channel on two-valued
  columns, which the hybrid head reads from the head's configuration);
* the Stream-A unmeasured confounder enters treatment and outcome with
  independently drawn signs (``v23_unmeasured_conf_sign="independent"``);
* checkpoint selection adds a ``heldout_bench`` validation subset (16 cohorts
  per generator) as a third, equal-weight part of the selection CATE RMSE.

A preset holds ``train`` argument values keyed by their ``argparse`` names.
Paths are relative to the repository root. Machine settings (``device``,
``num_workers``, ``max_inflight``) and ``run_dir`` are not part of a preset.
"""

from __future__ import annotations

import copy
import hashlib
import json

#: ``train`` arguments a preset may not set (machine settings and the output directory).
MACHINE_KEYS = ("run_dir", "device", "num_workers", "max_inflight", "no_resume", "preset")
#: Preset values that are paths relative to the repository root.
PATH_KEYS = (
    "tabular_init_dir", "backbone_path", "structured_init_dir", "paraphrase_bank", "v23_cache_dir",
    "selection_heldout_root",
)

_COADAPT = {
    "tabular_init_dir": "artifacts/tabular_causal_pfn_v5_h200",
    "tabular_init_checkpoint": "best",
    "backbone_path": "artifacts/tinyoncbert_6l_384d",
    "structured_init_dir": None,
    "paraphrase_bank": "synthetic_data/designs/nemotron_5000_paraphrases.json.gz",
    "feature_preset": "sent_256_num_128_tfidf_192",
    "num_km_tau": 0.70,
    "lex_tfidf_max_corr": 0.60,
    "enable_note_numeric_stream": True,
    "note_numeric_queries": 8,
    "enable_text_adapter": True,
    "text_adapter_bottleneck": 192,
    "learned_temporal_dim": 32,
    "event_width": 128,
    "event_layers": 2,
    "event_heads": 4,
    "temporal_chunk_size": 1024,
    "no_always_screen_learned": False,
    "screen_learned_during_warmup_only": False,
    "freeze_tabular_head": False,
    "freeze_cate_gates": False,
    "steps": 1500,
    "grad_accum_steps": 8,
    "multimodal_prob": 0.25,
    "multimodal_notes_only_prob": 0.35,
    "min_context_size": 100,
    "context_size": 5000,
    "query_size": 64,
    "temporal_lr": 2e-4,
    "tabular_lr": 2e-5,
    "weight_decay": 1e-2,
    "anchor_weight": 2e-4,
    "aux_z_loss_weight": 0.35,
    "learned_gate_floor": 0.20,
    "temporal_warmup_steps": 250,
    "warmup_steps": 30,
    "save_every": 100,
    "eval_every": 100,
    "eval_studies": 32,
    "eval_context_size": 5000,
    "eval_query_size": 64,
    "tabular_eval_studies": 32,
    "tabular_eval_context": 800,
    "tabular_eval_features": 500,
    "seed": 42,
    "precision": "auto",
    "tabular_freeze_steps": 250,
    "detach_head_on_notes_only": True,
    "tabular_min_context": 80,
    "tabular_max_context": 4000,
    "tabular_query_size": 128,
    "tabular_min_features": 20,
    "tabular_max_features": 2500,
    "tabular_weight_decay": 1e-4,
    "v23_cache_dir": "artifacts/mmai_v23_option_b_v8_cache",
    "v23_prob": 0.25,
    "v23_train_split": "train_unseen",
    "v23_eval_split": "validation",
    "v23_eval_studies": 32,
    "v23_eval_context": 800,
    "v23_min_context": 120,
    "v23_max_context": 4000,
    "v23_query_size": 128,
    "v23_notes_only_prob": 0.50,
    "v23_within_cancer_prob": 0.65,
    "v23_numeric_factor_boost": 0.50,
    "v23_unmeasured_conf_sign": "same",
    "selection_heldout_root": None,
    "selection_heldout_cohorts": 16,
}

PRESETS: dict[str, dict] = {
    "coadapt_s1200_legacy": {
        "description": "Two-phase selective co-adaptation on the v5 s45k head (legacy numerics, "
        "same-sign Stream-A confounder, selection on Nemotron and Stream-A episodes).",
        "train": _COADAPT,
    },
    "coadapt_fixed": {
        "description": "The co-adaptation recipe and seed on the v5_fixed final checkpoint, with "
        "independent Stream-A confounder signs and a heldout_bench validation subset in selection.",
        "train": {
            **_COADAPT,
            "tabular_init_dir": "artifacts/tabular_causal_pfn_v5_fixed_h200",
            "tabular_init_checkpoint": "final",
            "v23_unmeasured_conf_sign": "independent",
            "selection_heldout_root": "artifacts/heldout_v1",
            "selection_heldout_cohorts": 16,
        },
    },
}


def get_preset(name: str) -> dict:
    """A deep copy of preset ``name`` with its ``name`` filled in."""

    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    preset = copy.deepcopy(PRESETS[name])
    preset["name"] = name
    bad = sorted(set(preset["train"]) & set(MACHINE_KEYS))
    if bad:
        raise ValueError(f"preset {name!r} sets machine settings {bad}")
    return preset


def preset_sha256(preset: dict) -> str:
    """SHA-256 of a preset's canonical JSON."""

    return hashlib.sha256(json.dumps(preset, sort_keys=True).encode()).hexdigest()
