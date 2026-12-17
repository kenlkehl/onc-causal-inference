"""Named Stage-3 training recipes (``python -m oci.longitudinal.multimodal_pfn train --preset NAME``).

``MultimodalTabularPFN`` initializes from ``SparseTabularCausalPFN`` and inherits its
mixture of binary, continuous, and direct restricted mean survival time (RMST) studies,
role-hint conditioning, and pre-structured tabular fusion across Streams A, B, C and
tabular replay.

``MultimodalTabularPFN_2026-12-09`` trains the presence-aware, 4-d cross-modal-clock
``MultimodalTabularPFN`` starting from the final checkpoint of
``SparseTabularCausalPFN_2026-12-09``:

* explicit feature preset ``multimodal_presence_2026-12-09`` (220-d structured summary +
  64-d within-modality & cross-modal informative-presence features + 256-d SentKM +
  128-d NumKM + 192-d deduplicated TF-IDF + always-on 26-d note timeline & cadence);
* ``StructuredTemporalEncoder`` with ``enable_presence_features=True`` and true 4-d
  cross-modal inter-event clock (``cross_modal_clock_dim=4``);
* Stream-B informative-presence longitudinal episodes across exhaustive non-empty subsets
  of ``{notes, labs, vitals, encounters, pros}`` (including single-modality PROs-only,
  labs-only, vitals-only, encounters-only, notes-only, and no-PROs) with burstiness,
  dropout, access colliders, and nonlinear/interacting causal equations;
* Stream-A MMAI v23 episodes with independent-sign unmeasured confounding, MCAR and
  informative/access-collider note thinning, and 10-d note-cadence features;
* no checkpoint selection (``select_best_checkpoint=False``): periodic in-domain evals are
  logged as diagnostics only and the final ``checkpoint.pt`` (step 1,500) is evaluated
  directly, matching ``SparseTabularCausalPFN_2026-12-09``.

``MultimodalTabularPFN_programs_round01`` is the round-1 recipe of the rolling prior
rounds: the ``MultimodalTabularPFN_2026-12-09`` settings, initialized from the final
checkpoint of ``SparseTabularCausalPFN_programs_round01``
(``artifacts/prior_rounds/round_01/``), with tabular replay drawn from the frozen round-1
prior library (``benchmarks/prior_rounds/library/round_01.json``) and half of the Stream-B
episodes taking their treatment and outcome from library programs bound to the episode's
modality-identifiable features (``stream_b_library_prob=0.5``). It reads long records:

* feature preset ``multimodal_presence_chunks64_rich_2026-12-11``: every lossless 64-token
  chunk of every note (up to 2,048 per patient, failing closed below 95% retention for 90%
  of a cohort's patients), the 15-type note vocabulary of the record realism contract, and
  the chunks in the note stream, pooled within each note by a learned attention score
  (``note_chunk_pooling``) with a learned note-type embedding (``note_type_embedding``);
* Stream C (``rich_prob=0.25``): episodes from a cache of the training-side
  ``rich_records_v1`` corpus (``artifacts/rich_records_cache_chunks64_2026-12-11``, built by
  ``python -m oci.longitudinal.rich_cache prepare``), treatment and outcome from the
  round-1 library over the episode's documented columns;
* Stream A (``v23_prob=0.125``) from the 64-token v23 cache
  (``artifacts/mmai_v23_multimodal_cache_chunks64``) with its notes moved back by
  last-note-to-index gaps drawn from the rich cache's training split
  (``v23_note_day_shift``), Stream B (``multimodal_prob=0.25``), and tabular replay (the
  remaining 3 of 8 micro-steps);
* contexts up to 20,000 patients: Streams A and C and tabular replay draw contexts up to
  20,000 (``v23_max_context``, ``rich_max_context``, ``tabular_max_context``), Stream B up to
  5,000 (``simulated_max_context``, since its text is encoded live), note streams stay on the
  host and reach the device one temporal-encoder block at a time (``host_note_stream``), every
  context patient's encoding gets gradients (``encoder_grad_patients`` unset: on an H200 NVL a
  20,000-patient pass peaks near 90 GiB either way, and full gradients cost about 20% more
  Stage-3 time than a 5,000-patient subset), and a 4-study monitor runs at a 20,000-patient
  context (``eval_large_context_size``, ``eval_large_studies``).

``MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10`` keeps the earlier
round-1 recipe (feature preset ``multimodal_presence_chunks64_2026-12-10``, Streams A and
B and tabular replay, no rich corpus). Each later round adds a
``MultimodalTabularPFN_programs_roundNN`` preset the same way (its tabular run directory,
its library, and, for a warm-started round, nothing else: ``--init-from`` is a launch
flag, not a preset setting); ``scripts/train_programs_round.sh`` uses it when present.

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
    "tabular_init_dir",
    "backbone_path",
    "structured_init_dir",
    "paraphrase_bank",
    "v23_cache_dir",
    "prior_library",
    "rich_cache_dir",
)

_BASE_MULTIMODAL = {
    "tabular_init_dir": "artifacts/SparseTabularCausalPFN_2026-12-09",
    "tabular_init_checkpoint": "final",
    "backbone_path": "artifacts/tinyoncbert_6l_384d",
    "structured_init_dir": None,
    "paraphrase_bank": "synthetic_data/designs/nemotron_5000_paraphrases.json.gz",
    "feature_preset": "multimodal_presence_2026-12-09",
    "num_km_tau": 0.70,
    "lex_tfidf_max_corr": 0.60,
    "enable_note_numeric_stream": True,
    "note_numeric_queries": 8,
    "enable_text_adapter": True,
    "text_adapter_bottleneck": 192,
    "enable_presence_features": True,
    "cross_modal_clock_dim": 4,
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
    "multimodal_notes_only_prob": 0.0,
    "use_informative_presence_stream": True,
    "select_best_checkpoint": False,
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
    "eval_every": 250,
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
    "v23_cache_dir": "artifacts/mmai_v23_multimodal_cache",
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
    "v23_unmeasured_conf_sign": "independent",
    "v23_include_note_cadence": True,
    "v23_note_presence_prob": 0.35,
}

PRESETS: dict[str, dict] = {
    "MultimodalTabularPFN_2026-12-09": {
        "description": (
            "Presence-aware, 4-d cross-modal-clock MultimodalTabularPFN initialized from "
            "SparseTabularCausalPFN_2026-12-09 (final checkpoint), trained across exhaustive "
            "modality subsets and nonlinear/interacting informative-presence dynamics, without "
            "validation checkpoint selection."
        ),
        "train": _BASE_MULTIMODAL,
    },
    "MultimodalTabularPFN_2026-12-03": {
        "description": (
            "Archived 2026-12-03 two-phase MultimodalTabularPFN recipe (3-d clock, no explicit "
            "presence block, initialized from archived SparseTabularCausalPFN_2026-11-29)."
        ),
        "train": {
            **_BASE_MULTIMODAL,
            "tabular_init_dir": "artifacts/archive/SparseTabularCausalPFN_2026-11-29",
            "tabular_init_checkpoint": "best",
            "feature_preset": "sent_256_num_128_tfidf_192",
            "enable_presence_features": False,
            "cross_modal_clock_dim": 3,
            "use_informative_presence_stream": False,
            "multimodal_notes_only_prob": 0.35,
            "v23_unmeasured_conf_sign": "same",
            "v23_include_note_cadence": False,
            "v23_note_presence_prob": 0.0,
            "eval_every": 100,
            "select_best_checkpoint": True,
        },
    },
}


_PROGRAMS_ROUND01_V23 = {
    **_BASE_MULTIMODAL,
    "tabular_init_dir": "artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01",
    "tabular_init_checkpoint": "final",
    "prior_library": "benchmarks/prior_rounds/library/round_01.json",
    "stream_b_library_prob": 0.5,
    "feature_preset": "multimodal_presence_chunks64_2026-12-10",
    "v23_cache_dir": "artifacts/mmai_v23_multimodal_cache_chunks64",
}

PRESETS["MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10"] = {
    "description": (
        "Earlier round-1 program-prior MultimodalTabularPFN: the MultimodalTabularPFN_2026-12-09 recipe "
        "initialized from SparseTabularCausalPFN_programs_round01 (final checkpoint), with tabular "
        "replay from the frozen round-1 prior library, half of the Stream-B episodes driven by "
        "library programs, and 64-token note chunks under the 320-unit cap (no rich corpus)."
    ),
    "train": _PROGRAMS_ROUND01_V23,
}

PRESETS["MultimodalTabularPFN_programs_round01"] = {
    "description": (
        "Round-1 program-prior MultimodalTabularPFN on long records: the round-1 settings with every "
        "64-token note chunk (cap 2,048 per patient), learned within-note chunk pooling and note-type "
        "embeddings, Stream-C rich-records episodes with round-1 library mechanisms, Stream-A notes "
        "moved back by rich-corpus last-note gaps, Stream B, and tabular replay."
    ),
    "train": {
        **_PROGRAMS_ROUND01_V23,
        "feature_preset": "multimodal_presence_chunks64_rich_2026-12-11",
        "note_chunk_pooling": True,
        "note_type_embedding": True,
        "v23_prob": 0.125,
        "v23_note_day_shift": True,
        "rich_cache_dir": "artifacts/rich_records_cache_chunks64_2026-12-11",
        "rich_prob": 0.25,
        "rich_train_split": "train",
        "rich_eval_split": "monitor",
        "rich_eval_studies": 32,
        "rich_eval_context": 800,
        "rich_min_context": 120,
        "rich_max_context": 20000,
        "rich_query_size": 128,
        "rich_notes_only_prob": 0.40,
        "rich_longitudinal_prob": 0.40,
        "rich_within_cohort_prob": 0.65,
        "rich_note_presence_prob": 0.35,
        "rich_capture_prob": 0.15,
        # Contexts up to 20,000 patients (Streams A and C, tabular replay); Stream B, whose text
        # the backbone encodes live, stays at 5,000.
        "context_size": 20000,
        "simulated_max_context": 5000,
        "tabular_max_context": 20000,
        "v23_max_context": 20000,
        "host_note_stream": True,
        "eval_large_context_size": 20000,
        "eval_large_studies": 4,
    },
}

PRESETS["MultimodalTabularPFN"] = {
    "description": (
        "Flagship multi-outcome (binary, continuous, direct restricted mean survival time), "
        "pre-structured tabular-fused multimodal, and role-hint-aware MultimodalTabularPFN "
        "initialized from SparseTabularCausalPFN, inheriting its normalized CATE loss balance, "
        "multi-outcome RMST prior mixture, and role-hint conditioning across Streams A, B, C "
        "(including longitudinal_documented fusion), and tabular replay."
    ),
    "train": {
        **PRESETS["MultimodalTabularPFN_programs_round01"]["train"],
        "feature_preset": "multimodal_presence",
        "tabular_init_dir": "artifacts/SparseTabularCausalPFN",
        "rich_cache_dir": "artifacts/rich_records_cache_mixed_rmst",
        "rich_notes_only_prob": 0.25,
        "rich_longitudinal_prob": 0.25,
        "rich_longitudinal_documented_prob": 0.25,
        "stream_b_tabular_prob": 0.60,
        "prior_library": "benchmarks/prior_rounds/library/unified_v3.json",
        "stream_b_library_prob": 1.0,
    },
}


PRESETS["MultimodalTabularPFN_unified"] = {
    "description": "Unified study mechanisms on v23, informative presence, rich records and tabular replay.",
    "train": {
        **PRESETS["MultimodalTabularPFN"]["train"],
        "tabular_init_dir": "artifacts/SparseTabularCausalPFN_unified",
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
