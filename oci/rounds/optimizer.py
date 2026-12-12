"""Deterministic prior-library update for rounds 2 onward (``library optimize``).

``python -m oci.rounds library optimize --round N`` (the trusted side, :mod:`oci.rounds.cli`)
checks that round N-1 is frozen, unsealed, and folded and that round N is not frozen, exports
an input bundle (``artifacts/prior_rounds/library_candidates/round_NN/inputs/``: round N-1's
frozen library bytes, the update policy, the typed test feedback ``oci_prior_feedback_v1``,
the folded index, specs, and plugins, optional probe results, the round's presets, the rich
cache's documented columns, the policy's standard profile settings, and code hashes, every
file hashed in ``inputs.json``) and runs this module as a subprocess::

    python -m oci.rounds.optimizer run --bundle DIR --out DIR [--jobs J]
    python -m oci.rounds.optimizer verify --bundle DIR --out DIR [--library PATH]

with ``OCI_HELDOUT_ORACLE_ROOT`` and ``OCI_ROUNDS_WORKSPACE`` removed from its environment; it
refuses to start when either is set, never imports the ledger, sealed-root, or evaluation
modules (:data:`FORBIDDEN_MODULES`), never calls an LLM, and never writes the canonical library,
commits, freezes, or trains. Every choice is code and policy data (the update policy's
``optimizer`` block, :func:`oci.rounds.profile.validate_optimizer`):

1. **Replay** (:func:`build_replay`): the control library is round N-1's library with its grammar
   and legacy weights unchanged, the named group's top-level probability at
   ``replay.total_mass``, split within the group between the original named programs, exact
   replays of the folded tabular specs, and fresh seeded variants (``target_grid_step``,
   ``effect_sign``), each share divided equally among tag families; folded record specs go only
   to ``stream_c.record_programs`` (``deferred_stream_c`` with the undocumented columns named
   when the rich cache lacks a column, or when Stream C is inactive). Every folded spec gets a
   disposition; duplicates by canonical hash, non-primary-cell specs, and specs with
   undeclared, mismatched, colliding, or disallowed plugins are ``excluded_with_reason``. Round
   N-1's plugins load first; a folded spec's plugin loads only when its spec is checked, and
   its operators are released again when the spec is not accepted, so a spec may use only its
   own plugin's operators and those of round N-1's library; every operator the run registered
   is released when it ends (:func:`register_plugins`, :func:`release_plugins`). Round N-1's
   carried record programs are checked against the rich cache's documented columns as the
   folded ones are, and round N-1's ``stream_c`` section is carried unchanged when Stream C is
   inactive. The control alone failing a guardrail against round N-1's library stops the run
   with ``review_required``.
2. **Weaknesses** (:func:`select_signals`): tag groups only, sources and models kept apart; a
   ``forest_rmse`` difference needs ``weaknesses.min_independent_programs`` and a positive
   program-level lower bound, ranked by that bound; probe failures beyond the policy's
   tolerances come first; deduplicated by event, at most ``weaknesses.max_distinct``; G1/G2
   regressions, records-only weaknesses, already-common events, unmapped tags, and missing
   probes are flagged. Every signal gets a written reason. With no selected weakness the round
   is a coverage round: each standing target round N-1 misses moves toward its band.
3. **Goals** (:func:`build_goals`): per step of ``steps_pp``, relative to round N-1's values
   (capped at saturation, or at the band boundary in coverage mode); the common goal is round
   N-1's value plus the largest step.
4. **Search**: single-parameter proposals at each factor, joint proposals of the best singles,
   and one refinement, within ``search.max_proposals_per_step`` per step and the factor bounds.
   A parameter path every grammar regime overrides is never searched (:func:`shadowed`), and a
   proposal whose sampling law (:func:`sampling_sha256`: every regime resolved) equals the
   control's or an earlier proposal's is skipped. Factors apply to the round N-1 value of each
   parameter (never compounded); the entries of one probability vector are renormalized once
   over the keys outside the spec's ``hold_fixed``. Proposals are screened on reduced profiles
   (grammar and effective layers; a layer a searched goal needs is never skipped,
   :func:`screen_skip`), the shortlist profiled fully, one finalist per step by closeness to its
   step goals, ties broken by the quantized change size (:func:`change_size`), then the score,
   then the hash. The finalists are written to ``finalists.json`` and each
   ``confirmation_K/lock.json`` before any confirmation profile.
5. **Decision** (:func:`judge` per set, :func:`confirm` over the sets): one objective
   (:func:`oci.rounds.profile.objective_score`) for every candidate; on every confirmation set a
   winner passes every guardrail and functional check, gains on the control, moves every
   selected event in the right direction, and keeps the standing increase bounded; its mean
   gain over the sets reaches the required gain (:func:`required_gain`: ``objective.min_gain``,
   or less when the smallest step can achieve less); and in feedback mode each selected event's
   improvement has a positive Newcombe lower bound on the confirmation draws pooled over the sets
   (``confirmation.event_rule``). Otherwise the control is kept. Seeds are never rerolled.

Outputs under ``--out``: ``screening/``, ``exploration/``, ``confirmation_K/`` (profiles),
``libraries/`` (staged candidate files whose plugin directories point into the bundle),
``finalists.json``, ``decision.json`` (deterministic content only, the same for any job count),
``runtime.json``, and ``proposal/round_NN.json``, ``round_NN.md``, ``round_NN.patch`` (the
proposed library with canonical plugin directories, relative to ``benchmarks/prior_rounds/
library/``). ``verify`` recomputes the whole decision from the saved profiles and staged
libraries without writing anything.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

import causal_programs as cp
from oci.rounds import profile as pr

INPUTS_SCHEMA = "oci_prior_optimizer_inputs_v1"
DECISION_SCHEMA = "oci_prior_optimizer_decision_v1"
FINALISTS_SCHEMA = "oci_prior_optimizer_finalists_v1"
OVERRIDE_SCHEMA = "oci_prior_optimizer_override_v1"
PROBE_SCHEMA = pr.PROBE_SCHEMA
CANDIDATES_DIR = "artifacts/prior_rounds/library_candidates"
LIBRARY_DIR = "benchmarks/prior_rounds/library"
#: Environment variables the worker refuses to start with (the sealed root and the barrier workspace).
SCRUBBED_ENV = ("OCI_HELDOUT_ORACLE_ROOT", "OCI_ROUNDS_WORKSPACE")
#: Modules the worker never imports (ledger, paths with the sealed root, held-out pools, sealed scoring).
FORBIDDEN_MODULES = ("oci.rounds.state", "oci.rounds.config", "oci.rounds.evaluation", "oci.rounds.heldout",
                     "oci.evaluation.sealed")
BASELINE = "baseline"
CONTROL = "control"
OUTCOMES = ("adopt_candidate", "keep_control", "review_required")
DISPOSITIONS = ("replayed_named", "tabular_analogue", "stream_c_record_program", "deferred_stream_c",
                "excluded_with_reason")
SCREEN_SKIP = ("mixture", "realized", "stream_b", "stream_c")
NOTES = ("Round {n:02d} library proposed by python -m oci.rounds library optimize (oci_prior_optimizer_v1); the "
         "decision record is artifacts/prior_rounds/library_candidates/round_{n:02d}/decision.json.")
MODULE_PATH = Path(__file__).resolve()
_HEX = frozenset("0123456789abcdef")
_EPS = 1e-9


class OptimizerError(RuntimeError):
    """The optimizer cannot run or verify as asked."""


class OptimizerInputError(OptimizerError):
    """The input bundle is missing, stale, or malformed (distinct from a valid round with no weakness)."""


class _ProposalInvalid(ValueError):
    pass


class _VerifyStop(Exception):
    pass


# ---------------------------------------------------------------------------
# Hashes and files


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical(obj).encode("utf-8"))


def module_sha256() -> str:
    return sha256_bytes(MODULE_PATH.read_bytes())


def normalized_library(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A library with its plugin directories dropped (their file hashes kept, sorted): staged and
    canonical copies of one library normalize to the same content."""

    out = copy.deepcopy(dict(raw))
    if out.get("plugins"):
        out["plugins"] = sorted(({"sha256": dict(sorted(dict(e["sha256"]).items()))} for e in out["plugins"]),
                                key=canonical)
    return out


def library_content_sha256(raw: Mapping[str, Any]) -> str:
    """SHA-256 of a library's normalized canonical JSON (:func:`normalized_library`)."""

    return sha256_obj(normalized_library(raw))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _safe_rel(rel: str) -> bool:
    p = Path(rel)
    return bool(rel) and not p.is_absolute() and ".." not in p.parts


def _round(x: float) -> float:
    return float(f"{float(x):.6g}")


# ---------------------------------------------------------------------------
# Probe results


_PROBE_KEYS = ("schema", "round", "protocol", "results")
_PROBE_RESULT_KEYS = ("source", "model", "tag", "metric", "value", "simulator", "seed")


def validate_probes(data: Any) -> dict[str, Any]:
    """Check an ``oci_prior_probe_results_v1`` file: aggregate probe results of round N-1's models on
    fresh development simulations (``protocol``: a short description object; each result names its
    source, model, tag, metric among :data:`oci.rounds.profile.PROBE_METRICS`, finite value,
    simulator, and integer seed). Raises :class:`OptimizerInputError`."""

    if not isinstance(data, Mapping) or sorted(data) != sorted(_PROBE_KEYS):
        raise OptimizerInputError(f"probe results must hold exactly the keys {list(_PROBE_KEYS)}")
    if data["schema"] != PROBE_SCHEMA:
        raise OptimizerInputError(f"probe results schema must be {PROBE_SCHEMA!r}")
    if not isinstance(data["round"], int) or isinstance(data["round"], bool) or data["round"] < 1:
        raise OptimizerInputError("probe results round must be a positive integer")
    if not isinstance(data["protocol"], Mapping) or not data["protocol"]:
        raise OptimizerInputError("probe results need a protocol object (provenance)")
    if not isinstance(data["results"], list):
        raise OptimizerInputError("probe results must list results")
    for i, row in enumerate(data["results"]):
        where = f"probe results[{i}]"
        if not isinstance(row, Mapping) or sorted(row) != sorted(_PROBE_RESULT_KEYS):
            raise OptimizerInputError(f"{where} must hold exactly the keys {list(_PROBE_RESULT_KEYS)}")
        if row["source"] not in pr.EVENT_SOURCES or row["metric"] not in pr.PROBE_METRICS:
            raise OptimizerInputError(f"{where}: unknown source or metric")
        for key in ("model", "tag", "simulator"):
            if not isinstance(row[key], str) or not row[key] or len(row[key]) > 96:
                raise OptimizerInputError(f"{where}.{key} must be a short string")
        value = row["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise OptimizerInputError(f"{where}.value must be a finite number")
        if not isinstance(row["seed"], int) or isinstance(row["seed"], bool):
            raise OptimizerInputError(f"{where}.seed must be an integer")
    return dict(data)


# ---------------------------------------------------------------------------
# The input bundle


@dataclass
class Bundle:
    """A loaded and hash-checked input bundle."""

    root: Path
    inputs: dict[str, Any]
    sha256: str
    round: int
    previous: dict[str, Any]
    previous_sha256: str
    policy: dict[str, Any]
    policy_sha256: str
    feedback: dict[str, Any]
    folded: list[dict[str, Any]]
    plugins: list[dict[str, Any]]
    probes: dict[str, Any] | None
    preset: dict[str, Any]
    mm_preset: dict[str, Any]
    rich_cache: dict[str, Any] | None
    p_buckets: list[Any]
    settings: list[dict[str, Any]]
    plugin_ops: dict[str, list[str]] = field(default_factory=dict)
    #: Plugin operator holds this bundle took (released by :func:`release_plugins`).
    held_ops: list[str] = field(default_factory=list)

    @property
    def stream_c_active(self) -> bool:
        return float(self.mm_preset.get("rich_prob") or 0.0) > 0.0

    @property
    def documented(self) -> set[str] | None:
        if not self.rich_cache or self.rich_cache.get("documented_columns") is None:
            return None
        return set(self.rich_cache["documented_columns"])

    def plugin(self, canonical_dir: str) -> dict[str, Any] | None:
        for entry in self.plugins:
            if entry["canonical_dir"] == canonical_dir:
                return entry
        return None


def write_bundle(out: Path, *, round_number: int, previous_bytes: bytes, previous_frozen_sha256: str,
                 previous_path: str, policy_bytes: bytes, feedback: Mapping[str, Any],
                 folded_index_bytes: bytes, folded_specs: Mapping[str, bytes], folded_ledger_sha256: str | None,
                 plugins: Sequence[Mapping[str, Any]], probes: Mapping[str, Any] | None,
                 presets: Mapping[str, Any], rich_cache: Mapping[str, Any] | None, p_buckets: Sequence[Any],
                 settings: Sequence[Mapping[str, Any]], code: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Write an input bundle to the new directory ``out`` and return its ``inputs.json`` content.

    ``plugins``: ``{"canonical_dir", "source_dir", "source", "spec_sha256"}`` (``canonical_dir``
    relative to ``benchmarks/prior_rounds/library/``). Called by the trusted side after its checks."""

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise OptimizerError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    def put(rel: str, data: bytes) -> None:
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[rel] = sha256_bytes(data)

    put("previous_library.json", previous_bytes)
    put("policy.json", policy_bytes)
    put("feedback.json", (json.dumps(feedback, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    put("folded/index.json", folded_index_bytes)
    for sha, data in sorted(folded_specs.items()):
        put(f"folded/specs/{sha}.json", data)
    if probes is not None:
        put("probes.json", (json.dumps(probes, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    plugin_entries = []
    for entry in sorted(plugins, key=lambda e: e["canonical_dir"]):
        rel = f"plugins/{sha256_bytes(str(entry['canonical_dir']).encode())[:16]}"
        source = Path(entry["source_dir"])
        hashes = {}
        for file in sorted(source.glob("*.py")):
            data = file.read_bytes()
            (out / rel).mkdir(parents=True, exist_ok=True)
            (out / rel / file.name).write_bytes(data)
            hashes[file.name] = sha256_bytes(data)
        plugin_entries.append({"canonical_dir": str(entry["canonical_dir"]), "bundle_dir": rel, "sha256": hashes,
                               "source": str(entry["source"]), "spec_sha256": entry.get("spec_sha256")})
    inputs = {
        "schema": INPUTS_SCHEMA, "round": int(round_number), "previous_round": int(round_number) - 1,
        "files": files,
        "previous_library": {"file": "previous_library.json", "frozen_sha256": previous_frozen_sha256,
                             "path": previous_path},
        "policy": {"file": "policy.json", "sha256": sha256_bytes(policy_bytes)},
        "feedback": {"file": "feedback.json", "summary_sha256": feedback.get("summary_sha256")},
        "folded": {"index": "folded/index.json", "ledger_index_sha256": folded_ledger_sha256},
        "probes": None if probes is None else {"file": "probes.json"},
        "plugins": plugin_entries,
        "presets": {"tabular": dict(presets["tabular"]), "multimodal": dict(presets["multimodal"])},
        "rich_cache": None if rich_cache is None else dict(rich_cache),
        "p_buckets": list(p_buckets),
        "settings": [dict(s) for s in settings],
        "code": dict(code) if code is not None else {"source_sha256": pr.source_sha256(pr.source_hashes()),
                                                      "optimizer_sha256": module_sha256()},
    }
    _write_json(out / "inputs.json", inputs)
    return json.loads((out / "inputs.json").read_text(encoding="utf-8"))


def _load_json_file(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OptimizerInputError(f"{what} is unreadable ({type(exc).__name__})") from None


def load_bundle(root: Path) -> Bundle:
    """Load an input bundle, checking every file's hash, the policy's optimizer block, the feedback
    export, probe results, and the code hashes. Raises :class:`OptimizerInputError`."""

    from oci.rounds.report import FeedbackError, validate_feedback

    root = Path(root).resolve()
    inputs_path = root / "inputs.json"
    if not inputs_path.is_file():
        raise OptimizerInputError(f"no inputs.json in {root}")
    raw = inputs_path.read_bytes()
    inputs = _load_json_file(inputs_path, "inputs.json")
    if not isinstance(inputs, dict) or inputs.get("schema") != INPUTS_SCHEMA:
        raise OptimizerInputError(f"inputs.json schema must be {INPUTS_SCHEMA!r}")
    rnd = inputs.get("round")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 2 or inputs.get("previous_round") != rnd - 1:
        raise OptimizerInputError("inputs.json round must be at least 2, with previous_round one less")
    files = inputs.get("files")
    if not isinstance(files, Mapping):
        raise OptimizerInputError("inputs.json lists no files")
    for rel, sha in files.items():
        if not _safe_rel(str(rel)):
            raise OptimizerInputError(f"inputs.json lists an unsafe path {rel!r}")
        path = root / rel
        if not path.is_file():
            raise OptimizerInputError(f"bundle file {rel} is missing")
        if sha256_bytes(path.read_bytes()) != sha:
            raise OptimizerInputError(f"bundle file {rel} does not match its SHA-256 in inputs.json")
    for key in ("previous_library.json", "policy.json", "feedback.json", "folded/index.json"):
        if key not in files:
            raise OptimizerInputError(f"inputs.json does not list {key}")
    prev_bytes = (root / "previous_library.json").read_bytes()
    prev_sha = sha256_bytes(prev_bytes)
    if prev_sha != (inputs.get("previous_library") or {}).get("frozen_sha256"):
        raise OptimizerInputError("the previous library is not the frozen round N-1 library")
    try:
        previous = json.loads(prev_bytes.decode("utf-8"))
    except ValueError:
        raise OptimizerInputError("the previous library is not JSON") from None
    if not isinstance(previous, dict) or not isinstance(previous.get("grammar"), Mapping):
        raise OptimizerInputError("the previous library has no grammar")
    try:
        policy, policy_sha = pr.load_policy(root / "policy.json")
    except (pr.ProfileError, ValueError) as exc:
        raise OptimizerInputError(f"the update policy is invalid: {exc}") from None
    if not policy or "optimizer" not in policy:
        raise OptimizerInputError("the update policy has no optimizer block")
    if int(policy["optimizer"]["applies_from_round"]) > rnd:
        raise OptimizerInputError(f"the policy's optimizer applies from round {policy['optimizer']['applies_from_round']}")
    try:
        feedback = validate_feedback(_load_json_file(root / "feedback.json", "feedback.json"))
    except FeedbackError as exc:
        raise OptimizerInputError(f"the feedback export is malformed: {exc}") from None
    if feedback["round"] != rnd - 1:
        raise OptimizerInputError(f"the feedback is for round {feedback['round']}, not round {rnd - 1}")
    if feedback["summary_sha256"] != (inputs.get("feedback") or {}).get("summary_sha256"):
        raise OptimizerInputError("the feedback's summary hash differs from the exported one")
    index = _load_json_file(root / "folded" / "index.json", "the folded index")
    if not isinstance(index, Mapping) or index.get("round") != rnd - 1 or not isinstance(index.get("specs"), list):
        raise OptimizerInputError(f"the folded index is not round {rnd - 1}'s")
    folded = []
    for entry in index["specs"]:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("spec_sha256"), str):
            raise OptimizerInputError("the folded index has a malformed entry")
        rel = f"folded/specs/{entry['spec_sha256']}.json"
        spec = _load_json_file(root / rel, rel) if rel in files else None
        folded.append({"spec_sha256": entry["spec_sha256"], "split": entry.get("split"), "kind": entry.get("kind"),
                       "tag": entry.get("tag"), "plugin_ops": sorted(entry.get("plugin_ops") or []), "spec": spec})
    plugins = []
    for entry in inputs.get("plugins") or []:
        rel = str(entry.get("bundle_dir", ""))
        if not _safe_rel(rel):
            raise OptimizerInputError(f"inputs.json lists an unsafe plugin directory {rel!r}")
        directory = root / rel
        present = sorted(f.name for f in directory.glob("*.py")) if directory.is_dir() else []
        listed = dict(entry.get("sha256") or {})
        problem = None
        if not listed or present != sorted(listed):
            problem = "plugin files differ from the declared files"
        elif any(sha256_bytes((directory / n).read_bytes()) != h for n, h in listed.items()):
            problem = "plugin hash mismatch"
        record = {"canonical_dir": str(entry["canonical_dir"]), "bundle_dir": directory, "sha256": listed,
                  "source": entry.get("source"), "spec_sha256": entry.get("spec_sha256"), "problem": problem}
        if problem and record["source"] == "previous_library":
            raise OptimizerInputError(f"the previous library's plugin directory {record['canonical_dir']}: {problem}")
        plugins.append(record)
    probes = None
    if inputs.get("probes"):
        if "probes.json" not in files:
            raise OptimizerInputError("inputs.json names probe results it does not list")
        probes = validate_probes(_load_json_file(root / "probes.json", "probes.json"))
    presets = inputs.get("presets") or {}
    if not isinstance(presets.get("tabular"), Mapping) or not isinstance(presets.get("multimodal"), Mapping):
        raise OptimizerInputError("inputs.json lacks the round's presets")
    settings = inputs.get("settings")
    if not isinstance(settings, list) or len(settings) < 2:
        raise OptimizerInputError("inputs.json needs exploration and confirmation profile settings")
    rich_cache = inputs.get("rich_cache")
    if float(presets["multimodal"].get("rich_prob") or 0.0) > 0.0:
        if not isinstance(rich_cache, Mapping) or not isinstance(rich_cache.get("documented_columns"), list):
            raise OptimizerInputError("the round's multimodal preset trains on rich records but the bundle has no "
                                      "rich cache record")
        manifest_sha = rich_cache.get("manifest_sha256")
        if not isinstance(manifest_sha, str) or len(manifest_sha) != 64 or set(manifest_sha) - _HEX:
            raise OptimizerInputError("the bundle's rich cache record has no manifest SHA-256")
        cache_dir, _ = pr.stream_c_cache_dir(presets["multimodal"])
        if pr.rich_manifest_sha256(cache_dir) != manifest_sha:
            raise OptimizerInputError("stale inputs: the rich cache's manifest changed after the export")
    code = inputs.get("code") or {}
    if code.get("optimizer_sha256") != module_sha256():
        raise OptimizerInputError("stale inputs: the optimizer code changed after the export")
    if code.get("source_sha256") != pr.source_sha256(pr.source_hashes()):
        raise OptimizerInputError("stale inputs: the profiler or sampler code changed after the export")
    return Bundle(root=root, inputs=inputs, sha256=sha256_bytes(raw), round=rnd, previous=previous,
                  previous_sha256=prev_sha, policy=policy, policy_sha256=policy_sha, feedback=feedback,
                  folded=folded, plugins=plugins, probes=probes, preset=dict(presets["tabular"]),
                  mm_preset=dict(presets["multimodal"]), rich_cache=rich_cache,
                  p_buckets=list(inputs.get("p_buckets") or []), settings=[dict(s) for s in settings])


def _load_held(b: Bundle, directory: Path) -> list[str]:
    """Register a plugin directory's operators, recording the holds on the bundle; a directory that
    fails part-way releases what it registered (operators already held stay as they were)."""

    from causal_programs.expr import OPS

    before = set(OPS)
    try:
        ops = sorted(cp.load_plugins(directory))
    except Exception:
        new = sorted(set(OPS) - before)
        if new:
            cp.unload_plugins(new)
        raise
    b.held_ops.extend(ops)
    return ops


def _release(b: Bundle, ops: Sequence[str]) -> None:
    for op in ops:
        b.held_ops.remove(op)
    if ops:
        cp.unload_plugins(list(ops))


def release_plugins(b: Bundle) -> None:
    """Release every plugin operator hold the bundle took (the process's registry as before)."""

    held, b.held_ops = list(b.held_ops), []
    if held:
        cp.unload_plugins(held)


def register_plugins(b: Bundle) -> None:
    """Register the previous library's plugin operators first (they must load) and check every folded
    spec's plugin directory against the source allowlist; a folded directory that fails keeps a
    ``problem``. Folded directories are registered one spec at a time by :func:`build_replay`, only
    for specs that pass its other checks, so an excluded spec's operators never collide with or leak
    into another's. :func:`release_plugins` drops the holds."""

    from causal_programs.plugins import check_plugin_source

    ordered = sorted(b.plugins, key=lambda e: (e["source"] != "previous_library", e["canonical_dir"]))
    for entry in ordered:
        if entry["problem"]:
            continue
        try:
            for name in sorted(entry["sha256"]):
                check_plugin_source((entry["bundle_dir"] / name).read_text(encoding="utf-8"), name)
            if entry["source"] == "previous_library":
                b.plugin_ops[entry["canonical_dir"]] = _load_held(b, entry["bundle_dir"])
        except (ValueError, TypeError, OSError, UnicodeDecodeError):
            if entry["source"] == "previous_library":
                raise OptimizerInputError(f"the previous library's plugin directory {entry['canonical_dir']} "
                                          "does not load") from None
            entry["problem"] = "plugin fails the source allowlist or does not load"


def _plugin_ops_used(obj: Any) -> set[str]:
    """The plugin operators (``plugin.*``) an expression tree or program uses."""

    out: set[str] = set()
    if isinstance(obj, Mapping):
        op = obj.get("op")
        if isinstance(op, str) and op.startswith("plugin."):
            out.add(op)
        for value in obj.values():
            out |= _plugin_ops_used(value)
    elif isinstance(obj, list):
        for value in obj:
            out |= _plugin_ops_used(value)
    return out


# ---------------------------------------------------------------------------
# Grammar parameters


def _merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for key, value in over.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _regime(grammar: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    for r in grammar.get("regimes") or []:
        if r.get("name") == name:
            return r
    return None


def effective_value(grammar: Mapping[str, Any], path: str) -> Any:
    """The value a grammar parameter path resolves to: ``base.*`` in the base block, and
    ``regimes.NAME.*`` in the regime's hyperparameters (the base deep-merged with its overrides).
    Raises ``KeyError`` when absent."""

    regime, keys = pr.parse_parameter_path(path)
    if regime is None:
        node: Any = grammar.get("base") or {}
    else:
        r = _regime(grammar, regime)
        if r is None:
            raise KeyError(f"no regime {regime!r}")
        if keys == ["weight"]:
            return r["weight"]
        node = _merge(grammar.get("base") or {}, {k: v for k, v in r.items() if k not in ("name", "weight")})
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            raise KeyError(path)
        node = node[key]
    return node


def set_value(grammar: dict[str, Any], path: str, value: Any) -> None:
    """Write ``value`` at a parameter path: in the base block, or as an override in the named regime
    (created along the path; deep merging keeps the regime's other values)."""

    regime, keys = pr.parse_parameter_path(path)
    if regime is None:
        node = grammar.setdefault("base", {})
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
        return
    r = _regime(grammar, regime)
    if r is None:
        raise KeyError(f"no regime {regime!r}")
    if keys == ["weight"]:
        r["weight"] = value
        return
    node = r
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[keys[-1]] = value


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _overridden(regime: Mapping[str, Any], keys: Sequence[str]) -> bool:
    """Whether a regime's own overrides replace the base value at ``keys`` (deep merging: a
    non-object override, or null, replaces the whole base subtree below it)."""

    node: Any = regime
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return False
        node = node[key]
        if not isinstance(node, Mapping):
            return True
    return True


def shadowed(grammar: Mapping[str, Any], path: str) -> bool:
    """Whether a ``base.*`` parameter is overridden in every regime, so that no draw reads it (a
    grammar samples only through its regimes); for a probability-vector entry, every entry of the
    vector must be overridden (renormalization moves them all)."""

    regime, keys = pr.parse_parameter_path(path)
    regimes = list(grammar.get("regimes") or [])
    if regime is not None or not regimes:
        return False
    return all(_overridden(r, keys) for r in regimes)


def _shadowed_vector(grammar: Mapping[str, Any], path: str) -> bool:
    parent = path.rsplit(".", 1)[0]
    vec = effective_value(grammar, parent)
    return all(shadowed(grammar, f"{parent}.{k}") for k in vec)


def parameter_space(grammar: Mapping[str, Any], policy: Mapping[str, Any], groups: Sequence[str]) -> dict[str, Any]:
    """The searchable parameters of the named groups (in group order, each path once) with their
    round N-1 values, and the paths skipped with a reason (absent from the grammar, a fixed zero,
    not a number, or a ``base.*`` value every regime overrides)."""

    defs = policy["optimizer"]["parameter_groups"]
    params: dict[str, dict[str, Any]] = {}
    absent: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in defs.get(group, []):
            path, kind = item["path"], item["kind"]
            if path in params:
                params[path]["groups"].append(group)
                continue
            if path in absent:
                absent[path]["groups"].append(group)
                continue
            try:
                value = effective_value(grammar, path)
            except KeyError:
                absent[path] = {"path": path, "kind": kind, "groups": [group], "reason": "absent from the grammar"}
                continue
            if not _number(value):
                absent[path] = {"path": path, "kind": kind, "groups": [group], "reason": "not a number"}
                continue
            if float(value) <= 0.0:
                absent[path] = {"path": path, "kind": kind, "groups": [group], "reason": "fixed zero"}
                continue
            if kind == "probability":
                parent = effective_value(grammar, path.rsplit(".", 1)[0])
                if not isinstance(parent, Mapping) or not all(_number(v) for v in parent.values()):
                    absent[path] = {"path": path, "kind": kind, "groups": [group], "reason": "not a probability vector"}
                    continue
            if (_shadowed_vector(grammar, path) if kind == "probability" else shadowed(grammar, path)):
                absent[path] = {"path": path, "kind": kind, "groups": [group], "reason": "shadowed in every regime"}
                continue
            params[path] = {"path": path, "kind": kind, "groups": [group], "value": float(value)}
            if item.get("hold_fixed"):
                params[path]["hold_fixed"] = sorted(item["hold_fixed"])
    return {"parameters": list(params.values()), "absent": list(absent.values())}


def apply_changes(grammar: Mapping[str, Any], space: Mapping[str, Mapping[str, Any]],
                  changes: Sequence[tuple[str, float]], bounds: Mapping[str, Any]) -> tuple[dict[str, Any], list]:
    """The grammar with each ``(path, factor)`` applied and the change records, in the order of
    ``changes``. Every factor applies to round N-1's value of its own path (a base change and an
    inheriting regime's change never compound). Changes to entries of one probability vector are
    applied together and the vector renormalized once to its previous total, over the entries
    the parameter spec does not hold fixed (``hold_fixed``: held entries keep their values); fixed
    zeros stay zero. A record's ``value`` is the final value and ``effective_factor`` its ratio to
    round N-1's. Raises ``_ProposalInvalid`` when a value leaves the factor bounds relative to
    round N-1's grammar, a probability exceeds 1, or the grammar is invalid."""

    lo, hi = float(bounds["min_factor"]), float(bounds["max_factor"])
    g = copy.deepcopy(dict(grammar))
    records: dict[str, dict[str, Any]] = {}
    touched: dict[str, float] = {}
    vectors: dict[str, dict[str, float]] = {}
    held: dict[str, set[str]] = {}
    for path, factor in changes:
        kind = space[path]["kind"]
        if kind == "probability":
            parent, key = path.rsplit(".", 1)
            vectors.setdefault(parent, {})[key] = float(factor)
            held.setdefault(parent, set()).update(space[path].get("hold_fixed") or ())
            continue
        old = float(effective_value(grammar, path))
        new = _round(old * float(factor))
        if kind == "scalar_probability" and new > 1.0:
            raise _ProposalInvalid(f"{path} would exceed 1")
        set_value(g, path, new)
        touched[path] = new
        records[path] = {"path": path, "kind": kind, "factor": float(factor), "previous": old, "value": new,
                         "effective_factor": new / old}
    for parent in sorted(vectors):
        factors = vectors[parent]
        vec = {k: float(v) for k, v in dict(effective_value(grammar, parent)).items()}
        fixed = {k for k in held[parent] if k in vec and k not in factors}
        free = [k for k in vec if k not in fixed]
        scaled = {k: vec[k] * factors.get(k, 1.0) for k in free}
        target = sum(vec.values()) - sum(vec[k] for k in fixed)
        if sum(scaled.values()) <= 0.0 or target <= 0.0:
            raise _ProposalInvalid(f"{parent} has no free mass to renormalize")
        new_vec = {k: (_round(scaled[k] * target / sum(scaled.values())) if k in scaled else vec[k]) for k in vec}
        set_value(g, parent, new_vec)
        for k in free:
            touched[f"{parent}.{k}"] = new_vec[k]
        for key, factor in factors.items():
            path = f"{parent}.{key}"
            records[path] = {"path": path, "kind": "probability", "factor": factor, "previous": vec[key],
                             "value": new_vec[key], "effective_factor": new_vec[key] / vec[key] if vec[key] else None,
                             "renormalized": sorted(f"{parent}.{k}" for k in free if k not in factors),
                             "held_fixed": sorted(f"{parent}.{k}" for k in fixed)}
    for path, value in touched.items():
        prev = float(effective_value(grammar, path))
        if prev <= 0.0:
            if value != 0.0:
                raise _ProposalInvalid(f"{path} is a fixed zero")
            continue
        ratio = value / prev
        if ratio < lo - _EPS or ratio > hi + _EPS:
            raise _ProposalInvalid(f"{path} leaves the bounds [{lo:g}, {hi:g}] (factor {ratio:.4g})")
    try:
        cp.Grammar.from_json(g)
    except (cp.GrammarError, cp.ProgramError) as exc:
        raise _ProposalInvalid(f"invalid grammar ({type(exc).__name__})") from None
    return g, [records[path] for path, _ in changes]


def change_size(changes: Sequence[tuple[str, float]]) -> float:
    """``sum |ln factor|`` over the changed parameters (the practical-tie preference), rounded to 9
    decimals so that reciprocal factors (0.8 and 1.25) are the same size."""

    return round(float(sum(abs(math.log(float(f))) for _, f in changes)), 9)


def sampling_sha256(raw: Mapping[str, Any]) -> str:
    """SHA-256 of what a library samples: its normalized content with the grammar's base block
    replaced by each regime's resolved hyperparameters (a grammar samples only through its
    regimes), so a change that every regime overrides hashes like the control."""

    lib = normalized_library(raw)
    g = dict(lib.get("grammar") or {})
    base = g.pop("base", None) or {}
    g["regimes"] = [{"name": r.get("name"), "weight": r.get("weight"),
                     "resolved": _merge(base, {k: v for k, v in r.items() if k not in ("name", "weight")})}
                    for r in g.get("regimes") or []]
    lib["grammar"] = g
    return sha256_obj(lib)


# ---------------------------------------------------------------------------
# Replay inventory and the control library


def _part_of(program: Mapping[str, Any]) -> str:
    transform = ((program.get("meta") or {}).get("provenance") or {}).get("transform")
    if transform == "exact":
        return "exact_replay"
    if transform in pr.VARIANT_TRANSFORMS:
        return "fresh_variants"
    return "original_named"


def _seed(*parts: Any) -> int:
    return int(sha256_bytes(":".join(str(p) for p in parts).encode())[:8], 16)


def apply_transform(spec: Mapping[str, Any], transform: str, seed: int, grammar: Mapping[str, Any]) -> dict[str, Any]:
    """One seeded variant of a folded spec: ``target_grid_step`` moves ``treat_rate`` and
    ``control_risk`` one step each on round N-1's base target grids; ``effect_sign`` swaps benefit and
    harm. Raises ``_ProposalInvalid`` when the transform does not apply."""

    new = copy.deepcopy(dict(spec))
    targets = dict(new.get("targets") or {})
    if transform == "target_grid_step":
        rng = np.random.default_rng(seed)
        grids = ((grammar.get("base") or {}).get("targets") or {})
        for key in ("treat_rate", "control_risk"):
            grid = sorted(float(v) for v in ((grids.get(key) or {}).get("grid") or []))
            if key not in targets or len(grid) < 2 or not _number(targets[key]):
                raise _ProposalInvalid(f"no {key} grid step")
            i = min(range(len(grid)), key=lambda j: (abs(grid[j] - float(targets[key])), j))
            step = 1 if rng.random() < 0.5 else -1
            j = i + step if 0 <= i + step < len(grid) else i - step
            targets[key] = grid[j]
    elif transform == "effect_sign":
        regime = targets.get("regime")
        if regime not in ("benefit", "harm"):
            raise _ProposalInvalid(f"the {regime} regime has no sign to swap")
        targets["regime"] = "harm" if regime == "benefit" else "benefit"
    else:
        raise _ProposalInvalid(f"unknown transform {transform!r}")
    new["targets"] = targets
    return new


def _family_weights(pools: Mapping[str, list[dict[str, Any]]], split: Mapping[str, float]) -> tuple[list, dict]:
    """``(entry, share)`` of every program in the split's non-empty parts (empty or zero-share
    parts' shares redistributed in proportion), each part divided equally among its tag families
    and equally within a family; and the parts' summary."""

    parts = [p for p in pr.REPLAY_SPLIT_KEYS if pools.get(p) and float(split[p]) > 0.0]
    summary = {p: {"programs": len(pools.get(p) or []), "families": len({e["tag"] for e in pools.get(p) or []}),
                   "share": 0.0, "dropped": bool(pools.get(p)) and p not in parts} for p in pr.REPLAY_SPLIT_KEYS}
    total = sum(float(split[p]) for p in parts)
    out = []
    for part in parts:
        share = float(split[part]) / total
        summary[part]["share"] = share
        families: dict[str, list[dict[str, Any]]] = {}
        for entry in pools[part]:
            families.setdefault(str(entry["tag"]), []).append(entry)
        for tag in sorted(families):
            members = sorted(families[tag], key=lambda e: e["name"])
            for entry in members:
                out.append((entry, share / len(families) / len(members)))
    return out, summary


def build_replay(b: Bundle) -> dict[str, Any]:
    """The replay inventory and the control library (module docstring, step 1)."""

    from causal_programs.binding import record_requires

    prev = b.previous
    policy = b.policy
    replay = policy["replay"]
    folded_round = b.round - 1
    grammar = copy.deepcopy(prev["grammar"])
    macros = list(grammar.get("macros") or [])
    legacy = [m for m in macros if "program" not in m]
    known: dict[str, str] = {}
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {"tabular": {p: [] for p in pr.REPLAY_SPLIT_KEYS},
                                                          "record": {p: [] for p in pr.REPLAY_SPLIT_KEYS}}
    for m in macros:
        if "program" in m:
            known[cp.program_sha256(m["program"])] = m["name"]
            pools["tabular"][_part_of(m["program"])].append(
                {"name": m["name"], "program": m["program"], "tag": (m["program"].get("meta") or {}).get("tag")})
    prev_sc = prev.get("stream_c") or {"record_program_prob": 0.0, "record_programs": []}
    documented = b.documented
    carried = []
    for e in prev_sc.get("record_programs") or []:
        known[cp.program_sha256(e["program"])] = e["name"]
        row = {"name": e["name"], "disposition": "carried"}
        if b.stream_c_active and documented is not None:
            missing = sorted(set(record_requires(e["program"])) - documented)
            if missing:
                # Stage-3 training refuses a library whose record programs read undocumented columns.
                row.update(disposition="deferred_stream_c", columns=missing,
                           reason="reads columns the rich cache does not document")
                carried.append(row)
                continue
        carried.append(row)
        pools["record"][_part_of(e["program"])].append(
            {"name": e["name"], "program": e["program"], "tag": (e["program"].get("meta") or {}).get("tag")})
    prev_ops = sorted({op for entry in b.plugins if entry["source"] == "previous_library"
                       for op in b.plugin_ops.get(entry["canonical_dir"], [])})
    k_variants = int(replay["variants_per_program"])
    transforms = list(replay["variant_transforms"])
    dispositions = []
    unsupported = []
    extra_plugins: dict[str, dict[str, Any]] = {}
    for entry in sorted(b.folded, key=lambda e: e["spec_sha256"]):
        sha, spec, kind, tag = entry["spec_sha256"], entry["spec"], entry["kind"], entry["tag"]
        row: dict[str, Any] = {"spec_sha256": sha, "kind": kind, "tag": tag, "split": entry["split"],
                               "plugin_ops": entry["plugin_ops"]}
        dispositions.append(row)

        def exclude(reason: str, row: dict[str, Any] = row) -> None:
            row.update(disposition="excluded_with_reason", reason=reason)

        if kind not in ("tabular", "record") or not isinstance(tag, str) or not tag:
            exclude("the folded index entry has no kind or tag")
            continue
        if not isinstance(spec, Mapping):
            exclude("the spec file is missing from the bundle")
            continue
        try:
            actual = cp.program_sha256(spec)
        except (cp.ProgramError, ValueError, TypeError, KeyError):
            actual = None
        if actual is None and entry["plugin_ops"]:
            actual = sha
        if actual != sha:
            if actual is None:
                exclude("invalid program (causal_programs rejects it)")
            else:
                exclude("canonical hash differs from the folded index")
            continue
        if sha in known:
            exclude(f"duplicate canonical hash (already in the library as {known[sha]})")
            continue
        plugin = None
        own_ops: list[str] = []
        accepted = False
        try:
            if entry["plugin_ops"]:
                matches = [p for p in b.plugins if p.get("spec_sha256") == sha]
                if not matches:
                    exclude("undeclared plugin (the spec uses plugin operators without a declared directory)")
                    continue
                plugin = matches[0]
                if plugin["problem"]:
                    exclude(plugin["problem"])
                    continue
                try:
                    own_ops = _load_held(b, plugin["bundle_dir"])
                except (ValueError, TypeError, OSError, UnicodeDecodeError):
                    plugin["problem"] = ("plugin does not load (an operator name collides with a registered "
                                         "operator, or a file fails)")
                    exclude(plugin["problem"])
                    continue
                b.plugin_ops[plugin["canonical_dir"]] = own_ops
                if own_ops != entry["plugin_ops"]:
                    exclude("plugin operators differ from the folded index")
                    continue
            elif any(p.get("spec_sha256") == sha for p in b.plugins):
                exclude("undeclared plugin (a plugin directory for a spec the index lists without plugin operators)")
                continue
            stray = sorted(_plugin_ops_used(spec) - set(prev_ops) - set(own_ops))
            if stray:
                exclude("undeclared plugin (uses plugin operators outside its own plugin directory and the previous "
                        "library's)")
                continue
            try:
                cp.validate(spec)
                program_ok = cp.program_sha256(spec) == sha
            except (cp.ProgramError, ValueError, TypeError, KeyError):
                program_ok = False
            if not program_ok:
                exclude("invalid program (causal_programs rejects it)")
                continue
            if spec.get("kind") != kind:
                exclude("the program's kind differs from the folded index")
                continue
            if (spec.get("cell") or "primary") != "primary":
                exclude("not a primary-cell program")
                continue
            program = copy.deepcopy(dict(spec))
            program["meta"] = {"tag": tag, "provenance": {"source_sha256": sha, "transform": "exact",
                                                          "folded_round": folded_round}}
            name = f"replay_r{folded_round:02d}_{sha[:12]}"
            if kind == "tabular":
                pool = pools["tabular"]
                row.update(disposition="replayed_named", name=name)
            else:
                if not b.stream_c_active:
                    row.update(disposition="deferred_stream_c",
                               reason="Stream C is inactive in the round's multimodal preset (rich_prob 0)")
                    continue
                if documented is None:
                    row.update(disposition="deferred_stream_c",
                               reason="the rich cache's documented columns are unknown")
                    continue
                missing = sorted(set(record_requires(program)) - documented)
                if missing:
                    row.update(disposition="deferred_stream_c", columns=missing,
                               reason="reads columns the rich cache does not document")
                    continue
                pool = pools["record"]
                row.update(disposition="stream_c_record_program", name=name)
            accepted = True
        finally:
            if own_ops and not accepted:
                _release(b, own_ops)
        known[sha] = name
        pool["exact_replay"].append({"name": name, "program": program, "tag": tag})
        if plugin is not None:
            extra_plugins[plugin["canonical_dir"]] = {"dir": plugin["canonical_dir"], "sha256": dict(plugin["sha256"])}
        variants = []
        tried = []
        order = list(transforms)
        if order:
            offset = _seed(sha, b.round, "order") % len(order)
            order = order[offset:] + order[:offset]
        for transform in order:
            if len(variants) >= k_variants:
                break
            seed = _seed(sha, transform, b.round)
            try:
                new = apply_transform(spec, transform, seed, prev["grammar"])
                new["meta"] = {"tag": tag, "provenance": {"source_sha256": sha, "transform": transform, "seed": seed}}
                cp.validate(new)
                new_sha = cp.program_sha256(new)
            except _ProposalInvalid as exc:
                tried.append({"transform": transform, "reason": str(exc)})
                continue
            except (cp.ProgramError, ValueError, TypeError, KeyError):
                tried.append({"transform": transform, "reason": "the variant is not a valid program"})
                continue
            if new_sha in known:
                tried.append({"transform": transform, "reason": "the variant equals an existing program"})
                continue
            vname = f"variant_r{folded_round:02d}_{new_sha[:12]}"
            known[new_sha] = vname
            pool["fresh_variants"].append({"name": vname, "program": new, "tag": tag})
            variants.append({"name": vname, "sha256": new_sha, "transform": transform, "seed": seed})
        row["variants"] = variants
        if len(variants) < k_variants:
            row["unsupported_variants"] = tried
            unsupported.append({"spec_sha256": sha, "tag": tag, "kind": kind, "missing": k_variants - len(variants),
                                "tried": tried})
    # Named group: top-level probability total_mass; grammar and legacy weights unchanged.
    split = replay["split"]
    mass = float(replay["total_mass"])
    tab, tab_parts = _family_weights(pools["tabular"], split)
    g_weight = float(grammar.get("grammar_weight", 1.0))
    l_weight = sum(float(m["weight"]) for m in legacy)
    named = []
    if tab and mass > 0.0:
        total_named = mass * (g_weight + l_weight) / (1.0 - mass)
        for entry, share in tab:
            named.append({"name": entry["name"], "weight": share * total_named, "program": entry["program"]})
    rec, rec_parts = _family_weights(pools["record"], split)
    record_programs = [{"name": entry["name"], "weight": share, "program": entry["program"]} for entry, share in rec]
    lib = copy.deepcopy(dict(prev))
    lib["round"] = int(b.round)
    lib["name"] = f"programs_round{int(b.round):02d}"
    lib["notes"] = NOTES.format(n=int(b.round))
    grammar["macros"] = [copy.deepcopy(m) for m in legacy] + named
    lib["grammar"] = grammar
    if not b.stream_c_active and "stream_c" in prev:
        # Stream C does not train this round: its section is round N-1's, unchanged.
        lib["stream_c"] = copy.deepcopy(prev["stream_c"])
        record_programs = list(lib["stream_c"].get("record_programs") or [])
        rec_parts = {p: {"programs": 0, "families": 0, "share": 0.0, "dropped": False} for p in pr.REPLAY_SPLIT_KEYS}
    elif record_programs or "stream_c" in prev:
        lib["stream_c"] = {"record_program_prob": float(replay["record_program_prob"]) if record_programs else 0.0,
                           "record_programs": record_programs}
    plugins = [copy.deepcopy(e) for e in prev.get("plugins") or []]
    have = {e["dir"] for e in plugins}
    plugins += [extra_plugins[d] for d in sorted(extra_plugins) if d not in have]
    if plugins:
        lib["plugins"] = plugins
    else:
        lib.pop("plugins", None)
    total = g_weight + l_weight + sum(m["weight"] for m in named)
    counts = {d: sum(1 for r in dispositions if r.get("disposition") == d) for d in DISPOSITIONS}
    return {
        "library": lib,
        "dispositions": dispositions,
        "counts": counts,
        "unsupported_variants": unsupported,
        "named": {"top_level": (sum(m["weight"] for m in named) / total) if named else 0.0,
                  "programs": len(named), "parts": tab_parts},
        "record": {"programs": len(record_programs), "parts": rec_parts,
                   "record_program_prob": (lib.get("stream_c") or {}).get("record_program_prob", 0.0),
                   "carried": carried},
    }


# ---------------------------------------------------------------------------
# Weaknesses and goals


def _review(review: list[dict[str, Any]], item: str, **detail: Any) -> None:
    entry = {"item": item, **detail}
    if entry not in review:
        review.append(entry)


def select_signals(b: Bundle, baseline_metrics: Mapping[str, float | None],
                   searchable: Callable[[Sequence[str]], bool]) -> dict[str, Any]:
    """Every feedback and probe signal with a reason for its inclusion or exclusion, the selected
    weaknesses (at most ``weaknesses.max_distinct``, deduplicated by event), the flagged G1/G2
    regressions, and the review items (module docstring, step 2)."""

    policy = b.policy
    weak = policy.get("weaknesses") or {}
    min_programs = int(weak.get("min_independent_programs", 5))
    max_distinct = int(weak.get("max_distinct", 2))
    tag_events = pr.tag_event_map(policy)
    specs = policy["optimizer"]["event_specs"]
    review: list[dict[str, Any]] = []
    signals: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    def event_checks(sig: dict[str, Any]) -> bool:
        tag = sig["tag"]
        if tag not in tag_events:
            sig["reason"] = "unmapped tag (no tag_events entry)"
            _review(review, "unmapped_tag", tag=tag)
            return False
        event = tag_events[tag]
        if event is None:
            sig["reason"] = "unmeasured event: no event is measured on grammar draws for this tag (probe instead)"
            _review(review, "unmeasured_event", tag=tag)
            return False
        sig["event"] = event
        if sig["source"] not in specs[event]["sources"]:
            sig["reason"] = (f"records-only weakness: the event spec lists sources {specs[event]['sources']}; a "
                             "rendered-record problem needs evidence connecting it to a grammar change")
            _review(review, "records_only_weakness", tag=tag, event=event)
            return False
        return True

    tolerances = policy["optimizer"]["probes"]["tolerances"]
    if b.probes is None:
        _review(review, "probes_missing", note="no oci_prior_probe_results_v1 file for round N-1: absolute error and "
                                                "calibration failures cannot be prioritized")
    elif tolerances is None:
        _review(review, "missing_probe_tolerances", note="probe results exist but the policy gives no tolerances")
    if b.probes is not None:
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for row in b.probes["results"]:
            groups.setdefault((row["source"], row["model"], row["tag"], row["metric"], row["simulator"]), []).append(row)
        for (source, model, tag, metric, simulator), rows in sorted(groups.items()):
            sig = {"kind": "probe", "source": source, "model": model, "tag": tag, "metric": metric,
                   "simulator": simulator, "seeds": len({r["seed"] for r in rows}), "included": False}
            signals.append(sig)
            rule = (tolerances or {}).get(metric)
            if rule is None:
                sig["reason"] = "no tolerance for this probe metric (flagged for review)"
                _review(review, "missing_probe_tolerances", metric=metric)
                continue
            lo, hi = float(rule.get("min", -math.inf)), float(rule.get("max", math.inf))
            failing = sorted({r["seed"] for r in rows if not lo <= float(r["value"]) <= hi})
            excess = max((max(lo - float(r["value"]), float(r["value"]) - hi) for r in rows), default=0.0)
            sig.update(failing_seeds=len(failing), excess=excess)
            if len(failing) < 2:
                sig["reason"] = "does not recur beyond tolerance on two or more fresh simulation seeds"
                continue
            if not event_checks(sig):
                continue
            sig["rank_key"] = [0, -len(failing), -excess]
            candidates.append(sig)
    for entry in b.feedback["entries"]:
        sig = {"kind": entry["kind"], "source": entry["source"], "model": entry["model"],
               "comparison": entry["comparison"], "group": (entry["source"] if entry["group_prefix"] is None
                                                            else f"{entry['group_prefix']}:{entry['group_value']}"),
               "tag": entry["group_value"] if entry["group_prefix"] == "tag" else None,
               "mean": entry["mean"], "ci": [entry["program_ci_low"], entry["program_ci_high"]],
               "independent_programs": entry["independent_programs"], "included": False}
        signals.append(sig)
        lo, hi = entry["program_ci_low"], entry["program_ci_high"]
        if entry["kind"] in ("G1", "G2"):
            regressed = (entry["kind"] == "G1" and hi is not None and hi < 0.0) or (
                entry["kind"] == "G2" and lo is not None and lo > 0.0)
            if regressed and entry["independent_programs"] >= min_programs:
                sig["reason"] = "progress comparison: a checkpoint regression, flagged separately"
                regressions.append({k: sig[k] for k in ("kind", "source", "model", "comparison", "group", "mean", "ci",
                                                        "independent_programs")})
            else:
                sig["reason"] = "progress comparison: no supported regression"
            continue
        if entry["group_prefix"] is None:
            sig["reason"] = "source-level aggregate: not a mechanism family"
            continue
        if entry["group_prefix"] != "tag":
            sig["reason"] = "not a tag group: description-length, P, and context-size groups re-slice the same studies"
            continue
        if entry["independent_programs"] < min_programs:
            sig["reason"] = f"fewer than {min_programs} independent programs: request development probes"
            continue
        if lo is None:
            sig["reason"] = "no program-level interval"
            continue
        if lo <= 0.0:
            sig["reason"] = "the program-level interval includes zero or favors the PFN"
            continue
        if not event_checks(sig):
            continue
        sig["rank_key"] = [1, -float(lo), 0.0]
        candidates.append(sig)
    if regressions:
        _review(review, "checkpoint_regression", count=len(regressions))
    candidates.sort(key=lambda s: (s["rank_key"], s["tag"], s["source"], s["model"]))
    seen: dict[str, dict[str, Any]] = {}
    selected = []
    for sig in candidates:
        event = sig["event"]
        spec = specs[event]
        if event in seen:
            kept = seen[event]
            sig["reason"] = (f"duplicate event: weaker evidence for {event} than the kept signal "
                             f"({kept['source']}, {kept['model']}, tag {kept['tag']})")
            continue
        seen[event] = sig
        value = baseline_metrics.get(event)
        if value is None:
            sig["reason"] = "the event is not measured in round N-1's profile"
            _review(review, "unmeasured_event", tag=sig["tag"], event=event)
            continue
        common = value >= float(spec["saturation"]) if spec["direction"] == "increase" else (
            value <= float(spec["saturation"]))
        if common:
            sig["reason"] = (f"already common in training draws ({value:.3f} against saturation "
                             f"{float(spec['saturation']):.3f}): investigate estimation or calibration first")
            _review(review, "already_common_event", event=event, value=value)
            continue
        if not spec["parameter_groups"] or not searchable(spec["parameter_groups"]):
            sig["reason"] = "no searchable parameter for the event (unreachable within the search space)"
            _review(review, "no_parameter_group", event=event)
            continue
        if len(selected) >= max_distinct:
            sig["reason"] = f"beyond weaknesses.max_distinct ({max_distinct})"
            continue
        sig["included"] = True
        sig["reason"] = "selected"
        selected.append({"event": event, "tag": sig["tag"], "source": sig["source"], "model": sig["model"],
                         "kind": sig["kind"], "direction": spec["direction"], "tolerance": float(spec["tolerance"]),
                         "saturation": float(spec["saturation"]), "functional": spec.get("functional"),
                         "functional_direction": spec.get("functional_direction", "same"),
                         "parameter_groups": list(spec["parameter_groups"]), "baseline": value})
    for sig in signals:
        sig.pop("rank_key", None)
    return {"signals": signals, "selected": selected, "regressions": regressions, "review": review,
            "mode": "feedback" if selected else "coverage"}


def step_labels(policy: Mapping[str, Any]) -> list[tuple[str, float]]:
    return [(f"step_{int(s) if float(s).is_integer() else s}pp", float(s) / 100.0) for s in policy["steps_pp"]]


def targets_outside(policy: Mapping[str, Any], metrics: Mapping[str, float | None]) -> list[dict[str, Any]]:
    """Standing targets round N-1's library misses (value outside its band)."""

    out = []
    for key, spec in (policy.get("targets") or {}).items():
        value = metrics.get(key)
        lo, hi = pr._bounds(spec)
        if value is None or lo <= value <= hi:
            continue
        out.append({"metric": key, "value": value, "low": None if math.isinf(lo) else lo,
                    "high": None if math.isinf(hi) else hi, "tolerance": float(spec["tolerance"]),
                    "direction": "increase" if value < lo else "decrease", "boundary": lo if value < lo else hi})
    return out


def build_goals(mode: str, selected: Sequence[Mapping[str, Any]], outside: Sequence[Mapping[str, Any]],
                policy: Mapping[str, Any]) -> dict[str, Any]:
    """Per step, a goal for each selected event (round N-1's value plus the step, capped at
    saturation) or, in coverage mode, each missed target (toward its nearest band boundary, capped
    there); the common goals (the largest step) used by the objective; and infeasible goals."""

    steps = step_labels(policy)
    largest = max(s for _, s in steps)
    out: dict[str, Any] = {"steps": {label: {} for label, _ in steps}, "common": {}, "infeasible": []}
    items = ([(e["event"], e["baseline"], e["direction"], e["saturation"], e["tolerance"]) for e in selected]
             if mode == "feedback" else
             [(t["metric"], t["value"], t["direction"], t["boundary"], t["tolerance"]) for t in outside])
    for metric, value, direction, cap, tol in items:
        def goal(step: float, value: float = value, direction: str = direction, cap: float = cap) -> float:
            return min(value + step, cap) if direction == "increase" else max(value - step, cap)

        for label, step in steps:
            g = goal(step)
            out["steps"][label][metric] = {"goal": g, "direction": direction, "tolerance": tol, "baseline": value}
            if abs(g - value) < _EPS:
                out["infeasible"].append({"metric": metric, "step": label, "reason": "no room before the cap"})
        out["common"][metric] = {"goal": goal(largest), "direction": direction, "tolerance": tol, "baseline": value}
    return out


# ---------------------------------------------------------------------------
# Scoring


def restricted_policy(policy: Mapping[str, Any], available: set[str]) -> dict[str, Any]:
    """The policy's targets and guardrails restricted to measures a reduced (screening) profile has."""

    out = copy.deepcopy(dict(policy))
    out["targets"] = {k: v for k, v in (policy.get("targets") or {}).items()
                      if k in available and (not v.get("functional") or v["functional"] in available)}
    out["guardrails"] = {k: v for k, v in (policy.get("guardrails") or {}).items() if k in available}
    return out


def step_score(metrics: Mapping[str, float | None], policy: Mapping[str, Any], mode: str,
               goals: Mapping[str, Mapping[str, Any]]) -> float | None:
    """Closeness to one step's goals: ``sum |value - goal| / tolerance`` over the goals (event weight
    in feedback mode, standing weight in coverage mode) plus the standing distance of the other
    targets (standing weight); None when a measure is missing."""

    w = policy["optimizer"]["objective"]
    standing = 0.0
    for key, spec in (policy.get("targets") or {}).items():
        if key in goals:
            continue
        value = metrics.get(key)
        if value is None:
            return None
        lo, hi = pr._bounds(spec)
        standing += max(0.0, lo - value, value - hi) / float(spec["tolerance"])
    close = 0.0
    for metric, goal in goals.items():
        value = metrics.get(metric)
        if value is None:
            return None
        close += abs(value - float(goal["goal"])) / float(goal["tolerance"])
    weight = float(w["event_weight"] if mode == "feedback" else w["standing_weight"])
    return float(w["standing_weight"]) * standing + weight * close


def evaluate(profile: Mapping[str, Any], baseline: Mapping[str, Any], policy: Mapping[str, Any],
             event_goals: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Targets, guardrails, functional counterparts, and the objective of one profile against round
    N-1's (the reasons a candidate is rejected, as :func:`oci.rounds.profile.rank_candidates`)."""

    metrics = pr.flat_metrics(profile)
    base = pr.flat_metrics(baseline)
    ev = pr.evaluate_targets(metrics, policy, base, inapplicable_layers=pr.inapplicable_layers(profile))
    rejected = list(pr.rank_candidates({"x": ev})["rejected"].get("x", []))
    objective = pr.objective_score(metrics, policy, event_goals)
    if objective["total"] is None and not any(r.startswith("incomplete:") for r in rejected):
        rejected.append("incomplete:objective")
    return {
        "rejected": rejected, "objective": objective, "sum_scaled_distance": ev["sum_scaled_distance"],
        "change_from_baseline": ev["change_from_baseline"],
        "guardrails": [{"metric": g["metric"], "value": g["value"], "baseline": g["baseline"], "ok": g["ok"]}
                       for g in ev["guardrails"]],
        "functional": [{"metric": f["metric"], "counterpart": f["counterpart"], "gain": f["gain"], "ok": f["ok"]}
                       for f in ev["functional"]],
    }


def tie_order(items: Sequence[Mapping[str, Any]], key: str, tie: float) -> list[Mapping[str, Any]]:
    """Order by ``key`` (lower first); among the items within ``tie`` of the best remaining one, the
    smaller change (``size``, compared at 9 decimals) comes first, then the lower ``key``, then the
    content hash."""

    def size(it: Mapping[str, Any]) -> float:
        return round(float(it["size"]), 9)

    remaining = sorted(items, key=lambda it: (float(it[key]), size(it), it["content_sha256"]))
    out = []
    while remaining:
        best = float(remaining[0][key])
        tied = [it for it in remaining if float(it[key]) <= best + tie + _EPS]
        chosen = min(tied, key=lambda it: (size(it), float(it[key]), it["content_sha256"]))
        out.append(chosen)
        remaining.remove(chosen)
    return out


def searched_metrics(mode: str, selected: Sequence[Mapping[str, Any]], outside: Sequence[Mapping[str, Any]],
                     policy: Mapping[str, Any]) -> list[str]:
    """The goal measures the search can move: the selected events (feedback mode) or the missed
    standing targets with a parameter group (coverage mode)."""

    if mode == "feedback":
        return [e["event"] for e in selected]
    tpg = policy["optimizer"]["target_parameter_groups"]
    return [t["metric"] for t in outside if tpg.get(t["metric"])]


def required_gain(goals: Mapping[str, Any], policy: Mapping[str, Any], mode: str, searched: Sequence[str]) -> float:
    """The objective gain a winner needs (``min_gain``, or less when the smallest step cannot reach
    it): the smaller of ``objective.min_gain`` and the gain of reaching the smallest step's goal on
    any one searched goal measure (its move over its tolerance, times the event or standing
    weight). A step goal capped at a band boundary or saturation counts only its capped move, so a
    candidate that brings a target fully into its band, or fully reaches a step goal, can qualify."""

    w = policy["optimizer"]["objective"]
    weight = float(w["event_weight"] if mode == "feedback" else w["standing_weight"])
    smallest = min(step_labels(policy), key=lambda item: item[1])[0]
    reach = [weight * abs(float(g["goal"]) - float(g["baseline"])) / float(g["tolerance"])
             for metric, g in (goals.get("steps") or {}).get(smallest, {}).items()
             if metric in searched and abs(float(g["goal"]) - float(g["baseline"])) >= _EPS]
    return float(min([float(w["min_gain"]), *reach]))


def judge(candidate: Mapping[str, Any], control: Mapping[str, Any], baseline: Mapping[str, Any],
          policy: Mapping[str, Any], mode: str, selected: Sequence[Mapping[str, Any]],
          event_goals: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The per-set checks of a finalist against the control on one confirmation set: every
    guardrail, functional check, and the top-level cap pass against round N-1's library; the
    objective improves (gain above zero); in feedback mode every selected event moves in its
    direction, each event's functional counterpart moves with it (``functional_direction``), and
    the standing score rises by at most ``max_standing_increase``. The gain threshold and the
    events' significance are tested on all sets together (:func:`confirm`)."""

    w = policy["optimizer"]["objective"]
    ev = evaluate(candidate, baseline, policy, event_goals)
    ctrl = pr.objective_score(pr.flat_metrics(control), policy, event_goals)
    reasons = list(ev["rejected"])
    total, ctotal = ev["objective"]["total"], ctrl["total"]
    gain = None if total is None or ctotal is None else ctotal - total
    if gain is None:
        reasons.append("incomplete:objective")
    elif gain <= _EPS:
        reasons.append("no_gain")
    events = {}
    if mode == "feedback":
        c_entries, k_entries = pr.flat_entries(candidate), pr.flat_entries(control)
        c_metrics, k_metrics = pr.flat_metrics(candidate), pr.flat_metrics(control)
        for e in selected:
            c, k = c_entries.get(e["event"]), k_entries.get(e["event"])
            sign = 1.0 if e["direction"] == "increase" else -1.0
            if c is None or k is None or c.get("share") is None or k.get("share") is None:
                reasons.append(f"incomplete:event:{e['event']}")
                events[e["event"]] = {"candidate": None, "control": None, "diff": None}
                continue
            diff = float(c["share"]) - float(k["share"])
            events[e["event"]] = {"candidate": {"k": int(c["k"]), "n": int(c["n"])},
                                  "control": {"k": int(k["k"]), "n": int(k["n"])}, "diff": diff}
            if sign * diff <= 0.0:
                reasons.append(f"event_not_improved:{e['event']}")
            counterpart = e.get("functional")
            if counterpart:
                cv, kv = c_metrics.get(counterpart), k_metrics.get(counterpart)
                expected = sign * pr.FUNCTIONAL_DIRECTIONS[e.get("functional_direction") or "same"]
                if cv is None or kv is None:
                    reasons.append(f"incomplete:event_functional:{counterpart}")
                elif expected * (cv - kv) <= 0.0:
                    reasons.append(f"event_functional:{counterpart}")
        if ev["objective"]["total"] is not None and ctotal is not None:
            rise = ev["objective"]["standing"] - ctrl["standing"]
            if rise > float(w["max_standing_increase"]) + _EPS:
                reasons.append("standing_increase_above_max")
    return {"qualifies": not reasons, "reasons": reasons, "gain": gain, "objective": total,
            "control_objective": ctotal, "standing": ev["objective"]["standing"], "control_standing": ctrl["standing"],
            "events": events, "guardrails": ev["guardrails"]}


def confirm(rows: Sequence[Mapping[str, Any]], mode: str, selected: Sequence[Mapping[str, Any]],
            gain_needed: float) -> dict[str, Any]:
    """Whether a finalist beats the control over all confirmation sets: it passes every per-set check
    (:func:`judge`), its mean objective gain over the sets is at least ``gain_needed``
    (:func:`required_gain`), and, in feedback mode, every selected event's change is supported by a
    Newcombe interval on the sets' pooled draws (counts summed over sets) that excludes zero in the
    event's direction."""

    reasons = sorted({f"set_{i}:{r}" for i, row in enumerate(rows, start=1) for r in row["reasons"]})
    gains = [row["gain"] for row in rows]
    mean_gain = None if not gains or any(g is None for g in gains) else float(np.mean(gains))
    if mean_gain is None:
        reasons.append("incomplete:gain")
    elif mean_gain < float(gain_needed) - _EPS:
        reasons.append("gain_below_required")
    events = {}
    if mode == "feedback":
        for e in selected:
            cells = [row["events"].get(e["event"]) or {} for row in rows]
            if not cells or any(c.get("candidate") is None or c.get("control") is None for c in cells):
                events[e["event"]] = {"diff": None, "ci": None, "supported": False}
                reasons.append(f"event_not_supported:{e['event']}")
                continue
            pooled_c = pr.share(sum(c["candidate"]["k"] for c in cells), sum(c["candidate"]["n"] for c in cells))
            pooled_k = pr.share(sum(c["control"]["k"] for c in cells), sum(c["control"]["n"] for c in cells))
            sup = pr.supported_change(pooled_c, pooled_k, e["direction"])
            events[e["event"]] = {**sup, "candidate": pooled_c, "control": pooled_k}
            if not sup["supported"]:
                reasons.append(f"event_not_supported:{e['event']}")
    return {"qualifies": not reasons, "reasons": reasons, "mean_gain": mean_gain, "required_gain": float(gain_needed),
            "events": events}


# ---------------------------------------------------------------------------
# Profiles: staging, identity, the run and verify profilers


_VOLATILE = (("library", "path"), ("code", "commit"), ("code", "sources_dirty"), ("stream_c", "cache", "dir"))


def _strip_runtime(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip_runtime(v) for k, v in value.items() if k != "runtime_s"}
    if isinstance(value, list):
        return [_strip_runtime(v) for v in value]
    return value


def profile_sha256(profile: Mapping[str, Any]) -> str:
    """SHA-256 of a profile's deterministic content (runtimes, paths, and git state removed)."""

    data = _strip_runtime(profile)
    for path in _VOLATILE:
        node = data
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, Mapping) else None
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return sha256_obj(data)


def staged_path(out: Path, raw: Mapping[str, Any]) -> Path:
    return Path(out) / "libraries" / f"{library_content_sha256(raw)[:24]}.json"


def staged_bytes(raw: Mapping[str, Any], path: Path, b: Bundle) -> bytes:
    """The staged copy of a library: plugin directories rewritten to the bundle's copies, relative to
    the staged file."""

    lib = copy.deepcopy(dict(raw))
    for entry in lib.get("plugins") or []:
        plugin = b.plugin(entry["dir"])
        if plugin is None:
            raise OptimizerError(f"no bundle copy of the plugin directory {entry['dir']}")
        entry["dir"] = os.path.relpath(plugin["bundle_dir"], Path(path).parent)
    return (json.dumps(lib, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _identity_problems(data: Mapping[str, Any], staged: Path, label: str, settings: Mapping[str, Any],
                       skip: Sequence[str], b: Bundle) -> list[str]:
    problems = []
    if data.get("schema") != pr.PROFILE_SCHEMA:
        problems.append("schema")
    if data.get("label") != label:
        problems.append("label")
    if data.get("round") != b.round:
        problems.append("round")
    if data.get("settings") != dict(settings):
        problems.append("settings")
    if data.get("skipped") != sorted(skip):
        problems.append("skipped")
    for key, want in (("preset", b.preset), ("multimodal_preset", b.mm_preset)):
        have = data.get(key) or {}
        if (have.get("name"), have.get("sha256")) != (want.get("name"), want.get("sha256")):
            problems.append(key)
    if (data.get("policy") or {}).get("sha256") != b.policy_sha256:
        problems.append("policy_sha256")
    if b.stream_c_active and "stream_c" not in skip:
        cache = (data.get("stream_c") or {}).get("cache") or {}
        if (cache.get("manifest_sha256") != (b.rich_cache or {}).get("manifest_sha256")
                or cache.get("source") != "multimodal_preset"):
            problems.append("stream_c_cache")
    try:
        problems += pr.profile_status(data, staged)
    except (OSError, KeyError, TypeError):
        problems.append("unreadable")
    return problems


class RunProfiler:
    """Profiles libraries for a run: staged files under ``libraries/``, profiles under their stage
    directory, reused while their identity matches; confirmation profiles are immutable."""

    def __init__(self, b: Bundle, out: Path, jobs: int = 1, log: Callable[[str], None] = print):
        self.b, self.out, self.jobs, self.log = b, Path(out), int(jobs), log
        self.computed = self.reused = 0

    def _stage(self, raw: Mapping[str, Any]) -> Path:
        path = staged_path(self.out, raw)
        data = staged_bytes(raw, path, self.b)
        if not path.is_file() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return path

    def profile(self, stage: str, label: str, raw: Mapping[str, Any], settings: pr.ProfileSettings,
                skip: Sequence[str]) -> dict[str, Any]:
        staged = self._stage(raw)
        settings_json = pr._jsonable(asdict(settings))
        saved = self.out / stage / f"{label}.json"
        if saved.is_file():
            try:
                data = json.loads(saved.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if data is not None and not _identity_problems(data, staged, label, settings_json, skip, self.b):
                self.reused += 1
                return data
            if stage.startswith("confirmation_"):
                raise OptimizerError(f"{stage}/{label}.json exists for other inputs; confirmation outputs are "
                                     "immutable (rerun with --fresh)")
        try:
            data = pr.profile_library(staged, round_number=self.b.round, label=label, settings=settings,
                                      p_buckets=self.b.p_buckets, preset=self.b.preset, mm_preset=self.b.mm_preset,
                                      policy=self.b.policy, policy_sha256=self.b.policy_sha256, skip=skip,
                                      jobs=self.jobs)
        except pr.ProfileError as exc:
            raise OptimizerError(f"profiling {stage}/{label} failed: {exc}") from None
        json_path, _ = pr.save_profile(data, self.out / stage)
        self.computed += 1
        return json.loads(json_path.read_text(encoding="utf-8"))

    def lock(self, finalists: Mapping[str, Any]) -> None:
        path = self.out / "finalists.json"
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != finalists:
                started = sorted(p.name for p in self.out.glob("confirmation_*"))
                if started:
                    raise OptimizerError("finalists.json changed after confirmation started (rerun with --fresh)")
                _write_json(path, finalists)
            return
        _write_json(path, finalists)

    def lock_set(self, k: int, finalists: Mapping[str, Any]) -> None:
        path = self.out / f"confirmation_{k}" / "lock.json"
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != finalists:
                raise OptimizerError(f"confirmation_{k} was locked to other finalists; confirmation outputs are "
                                     "immutable (rerun with --fresh)")
            return
        _write_json(path, finalists)


def _read_json_or_none(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


class SavedProfiler:
    """Loads the saved profiles of a run for :func:`verify` (read-only): each staged library must
    regenerate byte for byte and each profile must match its identity; lock files must precede the
    confirmation profiles."""

    def __init__(self, b: Bundle, out: Path):
        self.b, self.out = b, Path(out)
        self.problems: list[str] = []

    def profile(self, stage: str, label: str, raw: Mapping[str, Any], settings: pr.ProfileSettings,
                skip: Sequence[str]) -> dict[str, Any]:
        staged = staged_path(self.out, raw)
        if not staged.is_file() or staged.read_bytes() != staged_bytes(raw, staged, self.b):
            self.problems.append(f"staged library for {stage}/{label} is missing or differs")
            raise _VerifyStop
        saved = self.out / stage / f"{label}.json"
        if not saved.is_file():
            self.problems.append(f"missing profile {stage}/{label}")
            raise _VerifyStop
        try:
            data = json.loads(saved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.problems.append(f"unreadable profile {stage}/{label}")
            raise _VerifyStop from None
        found = _identity_problems(data, staged, label, pr._jsonable(asdict(settings)), skip, self.b)
        if found:
            self.problems.append(f"profile {stage}/{label} does not match its inputs ({','.join(found)})")
            raise _VerifyStop
        return data

    def lock(self, finalists: Mapping[str, Any]) -> None:
        path = self.out / "finalists.json"
        if _read_json_or_none(path) != finalists:
            self.problems.append("finalists.json is missing, unreadable, or differs from the recomputed finalists")
            raise _VerifyStop

    def lock_set(self, k: int, finalists: Mapping[str, Any]) -> None:
        folder = self.out / f"confirmation_{k}"
        path = folder / "lock.json"
        if _read_json_or_none(path) != finalists:
            self.problems.append(f"confirmation_{k}/lock.json is missing, unreadable, or differs from the finalists")
            raise _VerifyStop
        lock_time = path.stat().st_mtime_ns
        finalists_time = (self.out / "finalists.json").stat().st_mtime_ns
        if finalists_time > lock_time:
            self.problems.append(f"finalists.json was written after confirmation_{k}/lock.json")
        late = sorted(p.name for p in folder.glob("*.json") if p.name != "lock.json"
                      and p.stat().st_mtime_ns < lock_time)
        if late:
            self.problems.append(f"confirmation_{k} profiles predate its lock ({len(late)} files)")


# ---------------------------------------------------------------------------
# The pipeline


def _settings(data: Mapping[str, Any]) -> pr.ProfileSettings:
    return pr.ProfileSettings.from_dict(data)


def _proposal_library(control: Mapping[str, Any], grammar: Mapping[str, Any]) -> dict[str, Any]:
    lib = copy.deepcopy(dict(control))
    lib["grammar"] = copy.deepcopy(dict(grammar))
    return lib


def run_pipeline(b: Bundle, prof: Any) -> dict[str, Any]:
    """The whole decision from a bundle and a profiler (:class:`RunProfiler` or
    :class:`SavedProfiler`); returns ``{"decision", "finalists", "library"}``. The plugin operators
    it registers are released when it returns (training loads of the profiled libraries keep their
    own holds)."""

    try:
        register_plugins(b)
        return _run_pipeline(b, prof)
    finally:
        release_plugins(b)


def screen_skip(metrics: Iterable[str]) -> tuple[str, ...]:
    """The layers a screening profile skips: :data:`SCREEN_SKIP` less those a searched goal measure
    needs (``mixture.*``; ``realized.nN.*`` also needs ``mixture``; ``stream_b.*``, ``stream_c.*``)."""

    need: set[str] = set()
    for metric in metrics:
        layer, _, rest = str(metric).partition(".")
        if layer == "mixture":
            need.add("mixture")
        elif layer == "realized" and rest != "overlap_rows_mean":
            need |= {"mixture", "realized"}
        elif layer in ("stream_b", "stream_c"):
            need.add(layer)
    return tuple(layer for layer in SCREEN_SKIP if layer not in need)


def _run_pipeline(b: Bundle, prof: Any) -> dict[str, Any]:
    policy = b.policy
    opt = policy["optimizer"]
    w = opt["objective"]
    tie = float(w["practical_tie"])
    replay = build_replay(b)
    control_raw = replay["library"]
    control_sha = library_content_sha256(control_raw)
    s_expl = _settings(b.settings[0])
    s_conf = [_settings(s) for s in b.settings[1:]]
    review: list[dict[str, Any]] = []
    decision: dict[str, Any] = {
        "schema": DECISION_SCHEMA, "optimizer": pr.OPTIMIZER_VERSION, "objective": pr.OBJECTIVE_VERSION,
        "round": b.round, "inputs_sha256": b.sha256,
        "inputs": {"previous_library_sha256": b.previous_sha256, "policy_sha256": b.policy_sha256,
                   "feedback_summary_sha256": b.feedback["summary_sha256"],
                   "feedback_sha256": b.inputs["files"]["feedback.json"],
                   "folded_index_sha256": b.inputs["files"]["folded/index.json"],
                   "probes_sha256": b.inputs["files"].get("probes.json"),
                   "rich_cache_manifest_sha256": (b.rich_cache or {}).get("manifest_sha256"),
                   "presets": {k: {f: p.get(f) for f in ("name", "kind", "definitive", "sha256")}
                               for k, p in (("tabular", b.preset), ("multimodal", b.mm_preset))},
                   "code": dict(b.inputs.get("code") or {})},
        "settings": {"exploration": b.settings[0], "confirmation": b.settings[1:]},
        "replay": {k: replay[k] for k in ("dispositions", "counts", "unsupported_variants", "named", "record")},
        "control": {"library_sha256": control_sha},
        "baseline": {"library_sha256": library_content_sha256(b.previous)},
    }
    if replay["unsupported_variants"]:
        _review(review, "unsupported_variants", count=len(replay["unsupported_variants"]))
    if not b.preset.get("definitive"):
        _review(review, "missing_preset", preset=b.preset.get("intended"))
    base_p = prof.profile("exploration", BASELINE, b.previous, s_expl, ())
    ctrl_p = prof.profile("exploration", CONTROL, control_raw, s_expl, ())
    base_m = pr.flat_metrics(base_p)
    profiles = {"exploration": {BASELINE: profile_sha256(base_p), CONTROL: profile_sha256(ctrl_p)}}
    ctrl_eval = evaluate(ctrl_p, base_p, policy, {})
    decision["control"]["exploration"] = ctrl_eval

    def finish(outcome: str, winner_raw: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
        decision.update(extra)
        decision["outcome"] = outcome
        decision["profiles"] = profiles
        decision["review"] = review
        decision["winner"] = decision.get("winner") or {"label": CONTROL, "library_sha256": control_sha,
                                                        "changes": []}
        blockers = []
        if outcome == "review_required":
            blockers.append("the decision requires review")
        if not b.preset.get("definitive"):
            blockers.append(f"no {b.preset.get('intended')} preset (the round's tabular preset)")
        decision["freeze_ready"] = not blockers
        decision["freeze_blockers"] = blockers
        return {"decision": decision, "finalists": decision.get("lock"), "library": copy.deepcopy(dict(winner_raw))}

    if ctrl_eval["rejected"]:
        _review(review, "replay_guardrail_failure", stage="exploration", reasons=ctrl_eval["rejected"])
        return finish("review_required", control_raw, mode=None, reason="the replay control alone fails a check "
                                                                       "against round N-1's library")
    space_cache: dict[tuple[str, ...], dict[str, Any]] = {}

    def space_for(groups: Sequence[str]) -> dict[str, Any]:
        key = tuple(groups)
        if key not in space_cache:
            space_cache[key] = parameter_space(control_raw["grammar"], policy, groups)
        return space_cache[key]

    sel = select_signals(b, base_m, lambda groups: bool(space_for(groups)["parameters"]))
    review.extend(r for r in sel["review"] if r not in review)
    mode = sel["mode"]
    outside = targets_outside(policy, base_m) if mode == "coverage" else []
    goals = build_goals(mode, sel["selected"], outside, policy)
    event_goals = goals["common"] if mode == "feedback" else {}
    groups: list[str] = []
    if mode == "feedback":
        for e in sel["selected"]:
            groups += [g for g in e["parameter_groups"] if g not in groups]
    else:
        tpg = opt["target_parameter_groups"]
        for t in outside:
            names = tpg.get(t["metric"]) or []
            if not names:
                _review(review, "target_without_parameter_group", metric=t["metric"])
            groups += [g for g in names if g not in groups]
    space = space_for(groups)
    if space["absent"]:
        _review(review, "absent_parameters", count=len(space["absent"]))
    searched = searched_metrics(mode, sel["selected"], outside, policy)
    gain_needed = required_gain(goals, policy, mode, searched)
    decision.update(mode=mode, signals=sel["signals"], selected=sel["selected"], regressions=sel["regressions"],
                    goals=goals, parameter_space=space, required_gain=gain_needed)
    for item in goals["infeasible"]:
        _review(review, "unreachable_goal", metric=item["metric"], step=item["step"], reason=item["reason"])
    ctrl_obj = pr.objective_score(pr.flat_metrics(ctrl_p), policy, event_goals)
    decision["control"]["objective"] = ctrl_obj
    if not space["parameters"] or (mode == "coverage" and not outside):
        why = ("every standing target is inside its band" if mode == "coverage" and not outside
               else "no searchable parameter")
        return finish("keep_control", control_raw, search={"performed": False, "reason": why})
    by_path = {p["path"]: p for p in space["parameters"]}
    bounds = opt["bounds"]
    search = opt["search"]
    factors = [float(f) for f in search["factors"]]
    budget = int(search["max_proposals_per_step"])
    joint_top = int(search["joint_top"])
    steps = step_labels(policy)
    s_screen = replace(s_expl, grammar_draws=min(int(search["screen"]["grammar_draws"]), s_expl.grammar_draws),
                       effective_draws=min(int(search["screen"]["effective_draws"]), s_expl.effective_draws))
    skip_s = screen_skip(searched)
    base_s = prof.profile("screening", BASELINE, b.previous, s_screen, skip_s)
    ctrl_s = prof.profile("screening", CONTROL, control_raw, s_screen, skip_s)
    profiles["screening"] = {BASELINE: profile_sha256(base_s), CONTROL: profile_sha256(ctrl_s)}
    available = {k for k, v in pr.flat_metrics(ctrl_s).items() if v is not None} & {
        k for k, v in pr.flat_metrics(base_s).items() if v is not None}
    screen_policy = restricted_policy(policy, available)
    # Goals on measures a screening profile lacks (an unsearched target in a skipped layer) are left
    # out of the screening scores; exploration and confirmation score every goal.
    screen_goals = {lab: {m: g for m, g in goals["steps"][lab].items() if m in available} for lab, _ in steps}
    unscreened = sorted({m for lab, _ in steps for m in goals["steps"][lab] if m not in available})
    control_sampling = sampling_sha256(control_raw)
    registry: dict[str, dict[str, Any]] = {}
    by_changes: dict[tuple, str] = {}
    by_sampling: dict[str, str] = {}
    skipped: list[dict[str, Any]] = []

    def propose(changes: Sequence[tuple[str, float]], reason: str, step: str | None) -> str | None:
        key = tuple(sorted((p, _round(f)) for p, f in changes))
        if key in by_changes:
            label = by_changes[key]
            if label and step and step not in registry[label]["steps"]:
                registry[label]["steps"].append(step)
            return label
        try:
            grammar, records = apply_changes(control_raw["grammar"], by_path, key, bounds)
        except _ProposalInvalid as exc:
            skipped.append({"changes": [list(c) for c in key], "reason": str(exc)})
            by_changes[key] = None
            return None
        lib = _proposal_library(control_raw, grammar)
        sha = library_content_sha256(lib)
        sampling = sampling_sha256(lib)
        if sha == control_sha or sampling == control_sampling:
            skipped.append({"changes": [list(c) for c in key],
                            "reason": "same content as the control" if sha == control_sha else
                            "same sampling law as the control (every regime overrides the changed values)"})
            by_changes[key] = None
            return None
        if sampling in by_sampling:
            label = by_sampling[sampling]
            by_changes[key] = label
            if step and step not in registry[label]["steps"]:
                registry[label]["steps"].append(step)
            return label
        label = f"p{len(registry):03d}"
        registry[label] = {"label": label, "changes": [list(c) for c in key], "records": records, "reason": reason,
                           "content_sha256": sha, "size": change_size(key), "steps": [step] if step else [],
                           "library": lib}
        by_changes[key] = label
        by_sampling[sampling] = label
        return label

    def screen(labels: Iterable[str]) -> None:
        for label in labels:
            item = registry[label]
            if "screening" in item:
                continue
            p = prof.profile("screening", label, item["library"], s_screen, skip_s)
            profiles["screening"][label] = profile_sha256(p)
            ev = evaluate(p, base_s, screen_policy, {})
            metrics = pr.flat_metrics(p)
            item["screening"] = {"rejected": ev["rejected"],
                                 "scores": {lab: step_score(metrics, screen_policy, mode, screen_goals[lab])
                                            for lab, _ in steps}}

    def ranked(labels: Iterable[str], step: str, stage: str) -> list[dict[str, Any]]:
        rows = []
        for label in labels:
            info = registry[label].get(stage) or {}
            score = (info.get("scores") or {}).get(step)
            if info.get("rejected") or score is None:
                continue
            rows.append({"label": label, "score": score, "size": registry[label]["size"],
                         "content_sha256": registry[label]["content_sha256"]})
        return [dict(r) for r in tie_order(rows, "score", tie)]

    reserve = min(budget // 2, joint_top * (joint_top - 1) // 2 + (1 if joint_top > 2 else 0) + 2)
    singles: list[str] = []
    exhausted = 0
    for p in space["parameters"]:
        for f in factors:
            if len(singles) >= max(1, budget - reserve):
                exhausted += 1
                continue
            label = propose([(p["path"], f)], f"single:{p['path']}x{f:g}", None)
            if label and label not in singles:
                singles.append(label)
    if exhausted:
        _review(review, "search_budget_exhausted", singles_not_tried=exhausted)
    screen(singles)
    pools: dict[str, list[str]] = {}
    for step, _ in steps:
        pool = list(singles)
        order = ranked(singles, step, "screening")
        picked: list[tuple[str, float]] = []
        for row in order:
            changes = registry[row["label"]]["changes"]
            path, f = changes[0]
            if path not in {p for p, _ in picked}:
                picked.append((path, float(f)))
            if len(picked) >= joint_top:
                break
        combos = [list(c) for c in combinations(picked, 2)]
        if len(picked) >= 3:
            combos.append(list(picked))
        for combo in combos:
            if len(pool) >= budget:
                break
            label = propose(combo, "joint:" + "+".join(f"{p}x{f:g}" for p, f in combo), step)
            if label and label not in pool:
                pool.append(label)
        screen(pool)
        best = ranked(pool, step, "screening")
        if best and len(pool) < budget:
            base_changes = [(p, float(f)) for p, f in registry[best[0]["label"]]["changes"]]
            lo, hi = float(bounds["min_factor"]), float(bounds["max_factor"])
            for kind, fn in (("squared", lambda f: f * f), ("sqrt", math.sqrt)):
                if len(pool) >= budget:
                    break
                changes = [(p, min(max(fn(f), lo), hi)) for p, f in base_changes]
                label = propose(changes, f"refine:{kind}:{best[0]['label']}", step)
                if label and label not in pool:
                    pool.append(label)
            screen(pool)
        for label in pool:
            if step not in registry[label]["steps"]:
                registry[label]["steps"].append(step)
        pools[step] = pool
    shortlist = {step: [r["label"] for r in ranked(pools[step], step, "screening")[:int(search["shortlist"])]]
                 for step, _ in steps}
    explore = sorted({lab for labels in shortlist.values() for lab in labels})
    for label in explore:
        item = registry[label]
        p = prof.profile("exploration", label, item["library"], s_expl, ())
        profiles["exploration"][label] = profile_sha256(p)
        ev = evaluate(p, base_p, policy, event_goals)
        metrics = pr.flat_metrics(p)
        item["exploration"] = {"rejected": ev["rejected"], "objective": ev["objective"]["total"],
                               "standing": ev["objective"]["standing"],
                               "scores": {lab: step_score(metrics, policy, mode, goals["steps"][lab]) for lab, _ in steps},
                               "achieved": {m: metrics.get(m) for m in goals["common"]},
                               "guardrails": ev["guardrails"]}
    finalists_by_step: dict[str, str | None] = {}
    for step, _ in steps:
        order = ranked(shortlist[step], step, "exploration")
        finalists_by_step[step] = order[0]["label"] if order else None
    for metric, goal in goals["common"].items():
        values = [registry[lab]["exploration"]["achieved"].get(metric) for lab in explore
                  if not registry[lab]["exploration"]["rejected"]]
        values = [v for v in values if v is not None]
        smallest = min((goals["steps"][s][metric]["goal"] for s, _ in steps),
                       key=lambda g: abs(g - goal["baseline"]))
        reached = any((v >= smallest - _EPS) if goal["direction"] == "increase" else (v <= smallest + _EPS)
                      for v in values)
        if not reached:
            best_v = (max(values) if goal["direction"] == "increase" else min(values)) if values else None
            _review(review, "unreachable_goal", metric=metric, step="smallest", best=best_v, goal=smallest)
    finalists = sorted({lab for lab in finalists_by_step.values() if lab})
    decision["search"] = {
        "performed": True, "budget_per_step": budget, "factors": factors,
        "screen_skip": list(skip_s), "unscreened_goals": unscreened,
        "proposals": [{k: v for k, v in item.items() if k != "library"} for item in registry.values()],
        "skipped": skipped, "pools": pools, "shortlist": shortlist, "finalists_by_step": finalists_by_step,
    }
    if not finalists:
        return finish("keep_control", control_raw, reason="no shortlisted proposal passed the exploration checks")
    lock = {"schema": FINALISTS_SCHEMA, "round": b.round, "inputs_sha256": b.sha256, "control": control_sha,
            "finalists": [{"label": lab, "library_sha256": registry[lab]["content_sha256"],
                           "steps": [s for s, f in finalists_by_step.items() if f == lab]} for lab in finalists]}
    lock_sha = sha256_obj(lock)
    lock = {**lock, "lock_sha256": lock_sha}
    decision["lock"] = lock
    prof.lock(lock)
    confirmation = []
    control_failed = []
    for k, s in enumerate(s_conf, start=1):
        stage = f"confirmation_{k}"
        prof.lock_set(k, lock)
        bp = prof.profile(stage, BASELINE, b.previous, s, ())
        cp_ = prof.profile(stage, CONTROL, control_raw, s, ())
        profiles[stage] = {BASELINE: profile_sha256(bp), CONTROL: profile_sha256(cp_)}
        cev = evaluate(cp_, bp, policy, event_goals)
        if cev["rejected"]:
            control_failed.append({"set": k, "reasons": cev["rejected"]})
        rows = {}
        for lab in finalists:
            fp = prof.profile(stage, lab, registry[lab]["library"], s, ())
            profiles[stage][lab] = profile_sha256(fp)
            rows[lab] = judge(fp, cp_, bp, policy, mode, sel["selected"], event_goals)
        confirmation.append({"set": k, "seed": s.seed, "control_rejected": cev["rejected"], "finalists": rows})
    decision["confirmation"] = confirmation
    if control_failed:
        for item in control_failed:
            _review(review, "replay_guardrail_failure", stage=f"confirmation_{item['set']}", reasons=item["reasons"])
        return finish("review_required", control_raw, reason="the replay control alone fails a check on a "
                                                             "confirmation set")
    qualifiers = []
    pooled = {}
    for lab in finalists:
        rows = [c["finalists"][lab] for c in confirmation]
        pooled[lab] = confirm(rows, mode, sel["selected"], gain_needed)
        if pooled[lab]["qualifies"]:
            qualifiers.append({"label": lab, "score": float(np.mean([r["objective"] for r in rows])),
                               "size": registry[lab]["size"], "content_sha256": registry[lab]["content_sha256"]})
    decision["confirmation_pooled"] = pooled
    if not qualifiers:
        if mode == "feedback":
            missing = sorted({r.split(":", 1)[1] for row in pooled.values() for r in row["reasons"]
                              if r.startswith("event_not_supported:")})
            for event in missing:
                _review(review, "inconclusive_event", event=event)
        return finish("keep_control", control_raw,
                      reason="no finalist beat the control on every confirmation set (inconclusive or rejected)")
    winner = tie_order(qualifiers, "score", tie)[0]
    item = registry[winner["label"]]
    decision["winner"] = {"label": winner["label"], "library_sha256": item["content_sha256"],
                          "changes": item["records"], "mean_confirmation_objective": winner["score"],
                          "mean_confirmation_gain": pooled[winner["label"]]["mean_gain"]}
    return finish("adopt_candidate", item["library"], reason="the winner beat the control on every confirmation set")


# ---------------------------------------------------------------------------
# Outputs


def proposal_text(library: Mapping[str, Any]) -> str:
    return json.dumps(library, indent=2) + "\n"


def creation_patch(rel_path: str, text: str) -> str:
    """A ``git apply`` patch creating ``rel_path`` with ``text``."""

    lines = text.splitlines(keepends=True)
    head = (f"diff --git a/{rel_path} b/{rel_path}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel_path}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n")
    return head + "".join("+" + line for line in lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def decision_markdown(decision: Mapping[str, Any]) -> str:
    """The proposal's rationale for the user's review (designer material: parameter paths and tags)."""

    n = decision["round"]
    outcome = (f"Outcome: **{decision['outcome']}**. Mode: {decision.get('mode') or '-'}. "
               f"Winner: {decision['winner']['label']} (library {decision['winner']['library_sha256'][:16]}).")
    lines = [f"# Round {n:02d} library proposal (library optimize)", "", outcome,
             "", f"Reason: {decision.get('reason') or decision.get('search', {}).get('reason') or '-'}", ""]
    if decision.get("selected"):
        lines += ["## Selected weaknesses", "", "| Event | Tag | Source | Model | Round N-1 value | Direction |",
                  "|---|---|---|---|---:|---|"]
        lines += [f"| {e['event']} | {e['tag']} | {e['source']} | {e['model']} | {_fmt(e['baseline'])} | "
                  f"{e['direction']} |" for e in decision["selected"]]
        lines.append("")
    if decision.get("signals"):
        lines += ["## Signals", "", "| Kind | Source | Model | Group | Mean | Program-level CI | Programs | Reason |",
                  "|---|---|---|---|---:|---|---:|---|"]
        for s in decision["signals"]:
            ci = s.get("ci") or [None, None]
            lines.append(f"| {s['kind']} | {s['source']} | {s['model']} | {s.get('group') or s.get('tag')} | "
                         f"{_fmt(s.get('mean'))} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                         f"{s.get('independent_programs', '-')} | {s.get('reason')} |")
        lines.append("")
    goals = decision.get("goals") or {}
    if goals.get("common"):
        lines += ["## Goals (relative to round N-1)", "", "| Measure | Round N-1 | " +
                  " | ".join(goals["steps"]) + " | Common |", "|---|---:|" + "---:|" * (len(goals["steps"]) + 1)]
        for metric, g in goals["common"].items():
            steps = " | ".join(_fmt(goals["steps"][s][metric]["goal"]) for s in goals["steps"])
            lines.append(f"| {metric} | {_fmt(g['baseline'])} | {steps} | {_fmt(g['goal'])} |")
        lines.append("")
    changes = decision["winner"].get("changes") or []
    lines += ["## Parameter diff (winner against round N-1's grammar)", ""]
    if changes:
        lines += ["| Path | Kind | Round N-1 | Proposed | Factor (requested) |", "|---|---|---:|---:|---:|"]
        lines += [f"| {c['path']} | {c['kind']} | {c['previous']:.6g} | {c['value']:.6g} | "
                  f"{_fmt(c.get('effective_factor'), 4)} ({c['factor']:.4g}) |" for c in changes]
    else:
        lines.append("None: the grammar is round N-1's (replay accounting only).")
    lines.append("")
    lock = decision.get("lock") or {}
    if lock.get("finalists"):
        records = {p["label"]: p.get("records") or [] for p in (decision.get("search") or {}).get("proposals") or []}
        lines += [f"## Finalists (locked before confirmation, lock {lock['lock_sha256'][:16]})", "",
                  "| Finalist | Steps | Path | Round N-1 | Proposed | Factor |", "|---|---|---|---:|---:|---:|"]
        for f in lock["finalists"]:
            for c in records.get(f["label"], []):
                lines.append(f"| {f['label']} | {', '.join(f['steps'])} | {c['path']} | {c['previous']:.6g} | "
                             f"{c['value']:.6g} | {c['factor']:.4g} |")
        lines.append("")
    for c in decision.get("confirmation") or []:
        lines += [f"## Confirmation set {c['set']}", "",
                  "| Finalist | Per-set checks | Gain | Objective | Control | Reasons |", "|---|---|---:|---:|---:|---|"]
        for lab, row in c["finalists"].items():
            lines.append(f"| {lab} | {'pass' if row['qualifies'] else 'fail'} | {_fmt(row['gain'])} | "
                         f"{_fmt(row['objective'])} | {_fmt(row['control_objective'])} | "
                         f"{', '.join(row['reasons']) or '-'} |")
        lines.append("")
    if decision.get("confirmation_pooled"):
        lines += ["## Confirmation over all sets", "",
                  f"Required mean gain: {_fmt(decision.get('required_gain'))}.", "",
                  "| Finalist | Qualifies | Mean gain | Reasons |", "|---|---|---:|---|"]
        for lab, row in decision["confirmation_pooled"].items():
            lines.append(f"| {lab} | {'yes' if row['qualifies'] else 'no'} | {_fmt(row['mean_gain'])} | "
                         f"{', '.join(row['reasons']) or '-'} |")
        lines.append("")
    replay = decision["replay"]
    lines += ["## Replay accounting", "", "| Disposition | Specs |", "|---|---:|"]
    lines += [f"| {d} | {k} |" for d, k in replay["counts"].items()]
    named = (f"Named group top-level probability {_fmt(replay['named']['top_level'])} over "
             f"{replay['named']['programs']} programs; {replay['record']['programs']} Stream C record programs "
             f"(record_program_prob {_fmt(replay['record']['record_program_prob'])}).")
    lines += ["", named, ""]
    lines += ["## Review list", ""]
    lines += [f"- {r['item']}: " + ", ".join(f"{k}={v}" for k, v in r.items() if k != "item") for r in decision["review"]]
    if not decision["review"]:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def console_lines(decision: Mapping[str, Any], decision_sha: str) -> list[str]:
    """Aggregates and hashes only (no tags, parameter paths, or program contents)."""

    search = decision.get("search") or {}
    lock = decision.get("lock") or {}
    winner = decision["winner"]
    head = (f"optimize round={decision['round']} mode={decision.get('mode') or '-'} outcome={decision['outcome']} "
            f"signals={len(decision.get('signals') or [])} selected={len(decision.get('selected') or [])} "
            f"regressions={len(decision.get('regressions') or [])}")
    replay = "optimize replay " + " ".join(f"{k}={v}" for k, v in decision["replay"]["counts"].items())
    searched = (f"optimize search performed={'yes' if search.get('performed') else 'no'} "
                f"proposals={len(search.get('proposals') or [])} skipped={len(search.get('skipped') or [])} "
                f"finalists={len(lock.get('finalists') or [])} "
                f"confirmation_sets={len(decision.get('confirmation') or [])}")
    won = (f"optimize winner={winner['label']} library_sha256={winner['library_sha256'][:16]} "
           f"changes={len(winner.get('changes') or [])} review={len(decision['review'])} "
           f"freeze_ready={'yes' if decision['freeze_ready'] else 'no'}")
    hashes = f"optimize decision_sha256={decision_sha[:16]} lock_sha256={(lock.get('lock_sha256') or '-')[:16]}"
    return [head, replay, searched, won, hashes]


def decision_bytes(decision: Mapping[str, Any]) -> bytes:
    return (json.dumps(decision, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _proposal_rel(round_number: int) -> str:
    return f"{LIBRARY_DIR}/round_{int(round_number):02d}.json"


def run(bundle: Path, out: Path, *, jobs: int = 1, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run the optimizer on a bundle; write the outputs under ``out``; return the decision."""

    t0 = time.perf_counter()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    b = load_bundle(bundle)
    out = Path(out)
    prof = RunProfiler(b, out, jobs=jobs, log=log)
    result = run_pipeline(b, prof)
    decision = result["decision"]
    data = decision_bytes(decision)
    out.mkdir(parents=True, exist_ok=True)
    (out / "decision.json").write_bytes(data)
    folder = out / "proposal"
    _write_text(folder / f"round_{b.round:02d}.md", decision_markdown(decision))
    if decision["outcome"] == "review_required":
        # The run stopped: no library is proposed.
        for suffix in ("json", "patch"):
            (folder / f"round_{b.round:02d}.{suffix}").unlink(missing_ok=True)
    else:
        text = proposal_text(result["library"])
        _write_text(folder / f"round_{b.round:02d}.json", text)
        _write_text(folder / f"round_{b.round:02d}.patch", creation_patch(_proposal_rel(b.round), text))
    _write_json(out / "runtime.json", {"started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                       "seconds": time.perf_counter() - t0, "jobs": int(jobs),
                                       "profiles_computed": prof.computed, "profiles_reused": prof.reused,
                                       "bundle": str(Path(bundle).resolve()), "out": str(out.resolve())})
    for line in console_lines(decision, sha256_bytes(data)):
        log(line)
    return decision


def verify(bundle: Path, out: Path, *, library: Path | None = None) -> list[str]:
    """Recompute the decision from the saved profiles and staged libraries (read-only) and compare
    it, the finalists, the lock order, and the proposal with the saved files; with ``library``, also
    the committed library's normalized hash with the winner's. Returns the problems (empty when the
    run verifies)."""

    out = Path(out)
    try:
        b = load_bundle(bundle)
    except OptimizerInputError as exc:
        return [f"inputs: {exc}"]
    saved_decision = out / "decision.json"
    if not saved_decision.is_file():
        return ["decision.json missing"]
    prof = SavedProfiler(b, out)
    try:
        result = run_pipeline(b, prof)
    except _VerifyStop:
        return prof.problems
    except OptimizerError as exc:
        return prof.problems + [str(exc)]
    problems = list(prof.problems)
    decision = result["decision"]
    try:
        saved_bytes = saved_decision.read_bytes()
    except OSError:
        saved_bytes = None
    if decision_bytes(decision) != saved_bytes:
        problems.append("decision.json differs from the recomputed decision (tampered scores or a substituted winner)")
    proposal = out / "proposal" / f"round_{b.round:02d}.json"
    if decision["outcome"] == "review_required":
        if proposal.exists():
            problems.append("a proposal library exists although the decision requires review")
    else:
        try:
            proposal_ok = proposal.is_file() and proposal.read_text(encoding="utf-8") == proposal_text(result["library"])
        except (OSError, UnicodeDecodeError):
            proposal_ok = False
        if not proposal_ok:
            problems.append("proposal library differs from the recomputed winner")
    if library is not None:
        path = Path(library)
        try:
            committed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("the committed library is unreadable")
        else:
            try:
                committed_sha = library_content_sha256(committed)
            except (KeyError, TypeError, ValueError, AttributeError):
                committed_sha = None
            if committed_sha is None:
                problems.append("the committed library is malformed")
            elif committed_sha != decision["winner"]["library_sha256"]:
                problems.append("the committed library differs from the decision's winner")
    return problems


def check_override(data: Any, library_sha256: str) -> list[str]:
    """Why an ``override.json`` (``oci_prior_optimizer_override_v1``: ``library_sha256``, ``reason``,
    ``decided_by``) does not cover the library (empty when it does)."""

    keys = ("schema", "library_sha256", "reason", "decided_by")
    if not isinstance(data, Mapping) or sorted(data) != sorted(keys):
        return [f"override must hold exactly the keys {list(keys)}"]
    problems = []
    if data["schema"] != OVERRIDE_SCHEMA:
        problems.append(f"override schema must be {OVERRIDE_SCHEMA!r}")
    if data["library_sha256"] != library_sha256:
        problems.append("override names another library")
    for key in ("reason", "decided_by"):
        if not isinstance(data[key], str) or not data[key].strip():
            problems.append(f"override {key} must be a non-empty string")
    return problems


# ---------------------------------------------------------------------------
# Command line (the worker)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m oci.rounds.optimizer",
                                     description="deterministic prior-library update (library optimize worker)")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bundle", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--jobs", type=int, default=1)
    v = sub.add_parser("verify")
    v.add_argument("--bundle", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--library", default=None)
    return parser


def forbidden_loaded() -> list[str]:
    return sorted(m for m in FORBIDDEN_MODULES if m in sys.modules)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    present = [k for k in SCRUBBED_ENV if os.environ.get(k)]
    if present:
        print(f"error: the optimizer worker refuses to start with {', '.join(present)} set", file=sys.stderr)
        return 2
    try:
        if args.command == "run":
            run(Path(args.bundle), Path(args.out), jobs=args.jobs)
            code = 0
        else:
            problems = verify(Path(args.bundle), Path(args.out),
                              library=None if args.library is None else Path(args.library))
            for problem in problems:
                print(f"verify problem: {problem}", flush=True)
            print(f"verify {'ok' if not problems else 'FAILED'} problems={len(problems)}", flush=True)
            code = 0 if not problems else 1
    except OptimizerError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        code = 2
    loaded = forbidden_loaded()
    if loaded:
        print(f"error: the optimizer worker imported {', '.join(loaded)}", file=sys.stderr, flush=True)
        return 3
    return code


__all__ = [
    "BASELINE",
    "CANDIDATES_DIR",
    "CONTROL",
    "DECISION_SCHEMA",
    "FINALISTS_SCHEMA",
    "FORBIDDEN_MODULES",
    "INPUTS_SCHEMA",
    "OVERRIDE_SCHEMA",
    "SCRUBBED_ENV",
    "Bundle",
    "OptimizerError",
    "OptimizerInputError",
    "RunProfiler",
    "SavedProfiler",
    "apply_changes",
    "apply_transform",
    "build_goals",
    "build_replay",
    "change_size",
    "check_override",
    "confirm",
    "creation_patch",
    "decision_markdown",
    "effective_value",
    "judge",
    "library_content_sha256",
    "load_bundle",
    "main",
    "normalized_library",
    "parameter_space",
    "profile_sha256",
    "register_plugins",
    "release_plugins",
    "required_gain",
    "run",
    "run_pipeline",
    "sampling_sha256",
    "screen_skip",
    "searched_metrics",
    "select_signals",
    "set_value",
    "shadowed",
    "targets_outside",
    "tie_order",
    "validate_probes",
    "verify",
    "write_bundle",
]


if __name__ == "__main__":
    raise SystemExit(main())
