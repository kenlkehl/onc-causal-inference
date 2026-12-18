"""Checkpoint registration and the per-round methods file.

``register --round N --tabular RUN [--multimodal RUN]`` logs the SHA-256 of each run's
final ``checkpoint.pt`` and writes ``benchmarks/prior_rounds/methods_round_NN.json``
(schema ``oci_sealed_methods_v1``); once the round's val split is scored, the
registration is fixed. Every entry names its cohort ``source``:

* ``tabular`` cohorts: the round-N and round-(N-1) ``SparseTabularCausalPFN`` on raw
  columns (``oci.rounds.tabular:tabular_pfn_raw``) and the raw-X baseline suite on round N's
  own settings file (``benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json``, tuned
  on round N's visible val tabular cohorts; until it exists, ``evaluate`` scores the visible
  val split with the interim ``benchmarks/prior_rounds/baseline_hparams_raw_x.json``,
  :func:`with_interim_raw_x`);
* ``heldout`` cohorts (heldout_bench program draws): the sealed evaluation's methods
  structure with the round-N and round-(N-1) checkpoints of both foundation models
  (``SparseTabularCausalPFN`` on explicit multimodal features and, when registered,
  ``MultimodalTabularPFN``) and both baseline suites, with the rounds' own settings files
  (``benchmarks/prior_rounds/baseline_hparams_text_stream.json`` and
  ``benchmarks/prior_rounds/baseline_hparams_explicit.json``; the single run's files stay
  pinned by its pre-registration); the explicit features are ``ROUND_FEATURE_PRESET``
  (``multimodal_presence_chunks64_rich_2026-12-11``: every 64-token note chunk up to 2,048
  per patient, failing closed unless 90% of a cohort's patients keep 95% of their chunks),
  and ``MultimodalTabularPFN`` featurizes with its checkpoint's own feature preset.

Every settings file is tuned by ``scripts/tune_cate_baselines.py`` with
``benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json`` on visible validation
data; ``prereg`` and ``seal-run`` refuse files that are not ``validation_tuned`` or whose
installed provenance record (:mod:`oci.rounds.provenance`) does not verify.

Model entries carry ``fm`` (``tabular_pfn``, ``sparse_tabular_causal_pfn``,
``multimodal_tabular_pfn``), ``round``, and the ``checkpoint_sha256`` recorded at
registration; ``comparators`` names each source's causal forest.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation.sealed import METHODS_SCHEMA, SealedLog
from oci.rounds import state
from oci.rounds.config import (
    RoundsEnv,
    RoundsError,
    repo_relative,
    round_label,
    sha256_bytes,
    sha256_file,
)

COMPARATORS = {"tabular": "causal_forest_raw_x", "heldout": "causal_forest_explicit"}
#: Explicit multimodal features of the heldout-cohort methods: the long-record preset (lossless
#: 64-token note chunks, 2,048 per patient, a 95% retention floor, the contract note types).
ROUND_FEATURE_PRESET = "multimodal_presence_chunks64_rich_2026-12-11"
HELDOUT_BASELINES = (
    {
        "name": "baselines_text_stream",
        "kind": "baselines",
        "source": "heldout",
        "spec": "benchmarks/prior_rounds/baseline_hparams_text_stream.json",
        "featurizer": {"kind": "python", "factory": "oci.evaluation.sealed_featurizers:text_stream"},
        "role": "baseline",
    },
    {
        "name": "baselines_explicit_multimodal",
        "kind": "baselines",
        "source": "heldout",
        "spec": "benchmarks/prior_rounds/baseline_hparams_explicit.json",
        "featurizer": {
            "kind": "python",
            "factory": "oci.evaluation.sealed_fm_methods:explicit_multimodal",
            "kwargs": {"feature_preset": ROUND_FEATURE_PRESET},
        },
        "role": "baseline",
    },
)


def _model_entries(round_number: int, tabular: Mapping[str, Any], multimodal: Mapping[str, Any] | None
                   ) -> list[dict[str, Any]]:
    tag = f"r{int(round_number):02d}"
    out: list[dict[str, Any]] = [
        {"name": f"tabular_pfn_raw_x_{tag}", "kind": "python", "source": "tabular", "role": "model",
         "fm": "tabular_pfn", "round": int(round_number), "checkpoint_sha256": tabular["checkpoint_sha256"],
         "factory": "oci.rounds.tabular:tabular_pfn_raw",
         "kwargs": {"run_dir": tabular["run_dir"], "checkpoint": "final"}},
        {"name": f"sparse_tabular_causal_pfn_{tag}", "kind": "python", "source": "heldout", "role": "model",
         "fm": "sparse_tabular_causal_pfn", "round": int(round_number),
         "checkpoint_sha256": tabular["checkpoint_sha256"],
         "factory": "oci.evaluation.sealed_fm_methods:sparse_tabular_causal_pfn",
         "kwargs": {"run_dir": tabular["run_dir"], "checkpoint": "final",
                    "feature_preset": ROUND_FEATURE_PRESET}},
    ]
    if multimodal is not None:
        out.append(
            {"name": f"multimodal_tabular_pfn_{tag}", "kind": "python", "source": "heldout", "role": "model",
             "fm": "multimodal_tabular_pfn", "round": int(round_number),
             "checkpoint_sha256": multimodal["checkpoint_sha256"],
             "factory": "oci.evaluation.sealed_fm_methods:multimodal_tabular_pfn",
             "kwargs": {"run_dir": multimodal["run_dir"], "checkpoint": "final"}})
    return out


def _run_record(env: RoundsEnv, run_dir: str | Path) -> dict[str, Any]:
    """The run's final checkpoint: its path, SHA-256, and the provenance its settings record
    (``prior_library_sha256``; ``init_from_sha256`` and ``init_from_step`` of a warm start)."""

    import torch

    path = Path(run_dir)
    path = path if path.is_absolute() else env.repo_root / path
    checkpoint = path / "checkpoint.pt"
    if not checkpoint.is_file():
        raise RoundsError(f"{path} has no final checkpoint.pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = saved.get("settings") if isinstance(saved, Mapping) else None
    settings = settings if isinstance(settings, Mapping) else {}
    provenance = {key: settings.get(key) for key in ("prior_library_sha256", "init_from_sha256")}
    step = settings.get("init_from_step")
    provenance["init_from_step"] = int(step) if isinstance(step, int) and not isinstance(step, bool) else None
    unified = settings.get("unified_generator_sha256")
    return {"run_dir": repo_relative(path, env.repo_root), "checkpoint_sha256": sha256_file(checkpoint),
            **({"engine": unified, "adaptive": bool(settings.get("teacher"))} if unified else {}),
            **{k: (v if v is None or isinstance(v, int) else str(v)) for k, v in provenance.items()}}


def _ledger_record(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A run record for the float-free ledger (hashes and steps; the path stays in the methods file)."""

    return None if record is None else {k: v for k, v in record.items() if k != "run_dir"}


def previous_model_entries(env: RoundsEnv, round_number: int) -> list[dict[str, Any]]:
    """The round-(N-1) models of round N-1's methods file (empty for round 1)."""

    if round_number <= 1:
        return []
    path = env.methods_path(round_number - 1)
    if not path.is_file():
        raise RoundsError(f"{round_label(round_number - 1)} has no methods file; register it first")
    spec = json.loads(path.read_text(encoding="utf-8"))
    return [dict(e) for e in spec.get("methods", [])
            if e.get("role") == "model" and int(e.get("round", -1)) == int(round_number) - 1]


def register(env: RoundsEnv, round_number: int, *, tabular: str | Path, multimodal: str | Path | None = None,
             log: SealedLog | None = None, heldout_methods: Sequence[Mapping[str, Any]] | None = None,
             tabular_methods: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Log the checkpoints and write the round's methods file.

    The round-(N-1) models are copied from round N-1's methods file. Every registered
    checkpoint (the tabular one and, when given, the multimodal one) must record the frozen
    round library's SHA-256 as its ``prior_library_sha256``; any other value, or none, is
    refused. ``heldout_methods`` / ``tabular_methods`` replace the generated entries of a
    source (tests use small stand-ins); the file and the ledger record whatever is written.
    """

    log = log or SealedLog(sealed=True)
    frozen = state.frozen_library(env, round_number)
    if state.last_event(env, "val_scored", round_number) is not None:
        raise RoundsError(f"the {round_label(round_number)} val split was scored with the registered checkpoints; "
                          "the registration is fixed")
    current_tab = _run_record(env, tabular)
    current_mm = None if multimodal is None else _run_record(env, multimodal)
    for label, record in (("tabular", current_tab), ("multimodal", current_mm)):
        if record is not None and "unified_identity" in frozen:
            if record.get("adaptive") or record.get("engine") != frozen["unified_identity"]["engine"]:
                raise RoundsError(f"{label} must use the fixed unified engine frozen for this round")
        if record is not None and record.get("prior_library_sha256") != frozen["library_sha256"]:
            recorded = record.get("prior_library_sha256")
            raise RoundsError(
                f"the {label} checkpoint {record['run_dir']} was trained on "
                f"{'no prior library' if recorded is None else 'prior library ' + str(recorded)[:16]}, not the "
                f"frozen {round_label(round_number)} library {str(frozen['library_sha256'])[:16]}; "
                "only checkpoints trained on the frozen round library can be registered")
    entries = _model_entries(round_number, current_tab, current_mm)
    previous = previous_model_entries(env, round_number)
    entries += previous
    entries.append({"name": "baselines_raw_x", "kind": "baselines", "source": "tabular", "role": "baseline",
                    "spec": repo_relative(env.raw_x_round_baselines_path(round_number), env.repo_root),
                    "featurizer": {"kind": "python", "factory": "oci.rounds.tabular:raw_featurizer"}})
    entries += [dict(e) for e in HELDOUT_BASELINES]
    if tabular_methods is not None:
        entries = [e for e in entries if e["source"] != "tabular"] + [dict(e) for e in tabular_methods]
    if heldout_methods is not None:
        entries = [e for e in entries if e["source"] != "heldout"] + [dict(e) for e in heldout_methods]
    spec = {
        "schema_version": METHODS_SCHEMA,
        "round": int(round_number),
        "description": (f"Methods of {round_label(round_number)} of the prior rounds (python -m oci.rounds): "
                        "round-N and round-(N-1) foundation models and the classical baselines, per cohort source."),
        "comparators": dict(COMPARATORS),
        "methods": entries,
    }
    path = env.methods_path(round_number)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(spec, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    methods_sha = sha256_bytes(data)
    library_matches = all(r is None or r.get("prior_library_sha256") == frozen["library_sha256"]
                          for r in (current_tab, current_mm))
    state.log_event(env, "checkpoints_registered", round_number, tabular=_ledger_record(current_tab),
                    multimodal=_ledger_record(current_mm), previous_models=len(previous),
                    library_matches=library_matches, methods_path=repo_relative(path, env.repo_root),
                    methods_sha256=methods_sha)
    log.emit("registered", round=int(round_number), tabular_checkpoint_sha256=current_tab["checkpoint_sha256"],
             **({"multimodal_checkpoint_sha256": current_mm["checkpoint_sha256"]} if current_mm else {}),
             library_matches=library_matches, methods=len(entries), methods_sha256=methods_sha)
    return {"methods_path": path, "methods_sha256": methods_sha, "entries": entries}


def with_interim_raw_x(env: RoundsEnv, round_number: int, methods_spec: Mapping[str, Any]
                       ) -> tuple[dict[str, Any], list[str]]:
    """The methods spec with the interim raw-X settings in place of round N's own file while that file
    does not exist (the visible val split only), and the names of the entries substituted."""

    own = repo_relative(env.raw_x_round_baselines_path(round_number), env.repo_root)
    interim = repo_relative(env.raw_x_baselines_path, env.repo_root)
    substituted: list[str] = []
    entries = []
    for entry in methods_spec.get("methods", []):
        entry = dict(entry)
        if entry.get("kind") == "baselines" and entry.get("spec") == own and not (env.repo_root / own).is_file():
            entry["spec"] = interim
            substituted.append(str(entry["name"]))
        entries.append(entry)
    return {**dict(methods_spec), "methods": entries}, substituted


def method_sources(methods_spec: Mapping[str, Any]) -> dict[str, str]:
    return {str(e["name"]): str(e.get("source", "heldout")) for e in methods_spec.get("methods", [])}


def scored_methods(methods_spec: Mapping[str, Any], sources: Sequence[str]) -> list[dict[str, Any]]:
    wanted = set(sources)
    return [e for e in methods_spec.get("methods", []) if e.get("source", "heldout") in wanted]
