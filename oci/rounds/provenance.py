"""Provenance of the rounds' tuned baseline settings (schema ``oci_baseline_provenance_v1``).

``scripts/tune_cate_baselines.py run`` writes, beside each selected settings file
``baseline_hparams_selected_<suite>.json``, a provenance record
``baseline_provenance_<suite>.json`` (:func:`build_record`). It ties the selected file's
SHA-256 (``settings_sha256``) to the suite and its ``source``, the settings file it
replaces, the grid's path and SHA-256, the tuning report's SHA-256, and the visible
validation data the tuning reader read (derived from the reader, never from arguments):

* a ``tabular`` suite (raw-X): the ``round`` and ``split`` of the val split's tabular
  manifest and that manifest's SHA-256 (``manifest_sha256``, as the reader reports it);
* a ``heldout`` suite (text-stream, explicit multimodal): the SHA-256 of the validation
  arm's designed-draw inputs among the grid's ``scheduled_draws`` (``designed_inputs_sha256``,
  :func:`designed_inputs_sha256`), the only draws the tuning subset is chosen from. The arm's
  whole manifest SHA-256 is recorded as well but not checked: every round's val
  record-program draws (and any supplement draws appended after the schedule) re-finalize
  that manifest without changing a scheduled designed draw.

No record holds cohort identifiers. Installed records live in
``benchmarks/prior_rounds/baseline_provenance/`` (:func:`installed_relpath`):
``{suite}_round_NN.json`` for a tabular suite, tuned again on every round's val split, and
``{suite}.json`` for a heldout suite, tuned once and valid while its designed inputs and the
grid are unchanged. A tabular suite's settings are installed per round too
(:func:`suite_settings_file`): the grid's ``settings_file`` names the interim file, and round
N's tuned file is ``<stem>_round_NN.json`` beside it, so a later round's tuning never
replaces the file an earlier round's pre-registration pinned.

:func:`evidence` is what ``prereg`` checks and Part B pins (``baseline_provenance``): for
every baseline-settings file the round's methods file references, the record of the grid
suite that selects it must name that suite, source, and file, the approved grid
(:data:`TUNING_GRID`) at its current SHA-256, the installed file's SHA-256, the baseline
preprocessing of now (``cate_baselines.PREPROCESSING_VERSION``), and the inputs of now (round
N's visible val tabular manifest; the validation arm's designed inputs); and the methods
entry must use the grid suite's featurizer (kind, factory, and keyword arguments). Part B
pins each file's preprocessing and featurizer with the rest. The sealed run recomputes the
evidence and refuses when it differs from Part B.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from oci.rounds.config import (
    RoundsEnv,
    RoundsError,
    repo_relative,
    round_label,
    sha256_bytes,
    sha256_file,
)

PROVENANCE_SCHEMA = "oci_baseline_provenance_v1"
#: Where installed provenance records live (repository-relative).
PROVENANCE_DIR = "benchmarks/prior_rounds/baseline_provenance"
#: The grid that tunes the rounds' baseline settings (raw_x, text_stream, explicit_multimodal suites).
TUNING_GRID = "benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json"
#: Version tag hashed first into :func:`designed_inputs_sha256`.
DESIGNED_INPUTS_VERSION = "oci_designed_inputs_v1"
_CORPUS_FILES = frozenset({"episodes.json", "corpus.json"})


def selected_name(suite: str) -> str:
    """The provenance file name the tuning script writes beside ``baseline_hparams_selected_<suite>.json``."""

    return f"baseline_provenance_{suite}.json"


def installed_relpath(suite: str, source: str, round_number: int | None) -> str:
    """Repository-relative path of an installed record: per round for a tabular suite, one per heldout suite."""

    if source == "tabular":
        if not round_number:
            raise RoundsError(f"a tabular suite's provenance names its round ({suite})")
        return f"{PROVENANCE_DIR}/{suite}_{round_label(int(round_number))}.json"
    return f"{PROVENANCE_DIR}/{suite}.json"


def suite_settings_file(settings_file: str, source: str, round_number: int | None) -> str:
    """The settings file a suite's tuning installs: round N's ``<stem>_round_NN.json`` beside the grid's
    ``settings_file`` for a tabular suite, the grid's ``settings_file`` for a heldout suite."""

    if source != "tabular":
        return str(settings_file)
    if not round_number:
        raise RoundsError(f"a tabular suite's settings file names its round ({settings_file})")
    path = PurePosixPath(str(settings_file))
    return str(path.with_name(f"{path.stem}_{round_label(int(round_number))}{path.suffix}"))


def normalized_featurizer(entry: Mapping[str, Any] | None) -> dict[str, Any]:
    """A featurizer entry as it builds a featurizer: ``kind``, ``factory``, and ``kwargs`` (empty when absent)."""

    entry = dict(entry or {})
    return {"kind": entry.get("kind"), "factory": entry.get("factory"),
            "kwargs": dict(sorted(dict(entry.get("kwargs") or {}).items()))}


def _scheduled(dgp: str, scheduled_draws: int | None) -> bool:
    """Whether a designed draw is among the first ``scheduled_draws`` (the tuning script's rule)."""

    if scheduled_draws is None:
        return True
    index = str(dgp).lstrip("d")
    return index.isdigit() and int(index) < int(scheduled_draws)


def designed_inputs_sha256(reader: Any, scheduled_draws: int | None = None) -> str:
    """SHA-256 of the designed-draw inputs of a :class:`~oci.evaluation.heldout_data.HeldoutInputReader`.

    Per arm: the manifest's corpora, the manifest hash of every input file except each
    corpus's ``episodes.json`` and ``corpus.json`` and the labels of other draws, and every
    designed cohort (identifier, parent world, context and query rows); with
    ``scheduled_draws`` (a grid's), only the designed draws among the first that many.
    Program draws, later supplement draws, and the files they rewrite leave it unchanged;
    any change to a counted draw's rows or labels, or to a corpus's patients or question,
    changes it. Read before the reader is closed.
    """

    from oci.evaluation.heldout_data import is_program_draw

    specs = [s for s in reader.cohorts() if not is_program_draw(s.dgp) and _scheduled(s.dgp, scheduled_draws)]
    digest = hashlib.sha256(f"{DESIGNED_INPUTS_VERSION}\nscheduled_draws={scheduled_draws}\n".encode())
    for arm in sorted(reader.arms):
        manifest = reader.manifest(arm)
        mine = sorted((s for s in specs if s.arm == arm), key=lambda s: s.cohort_id)
        designed = {(s.generator, s.corpus, s.dgp) for s in mine}
        digest.update(json.dumps({"arm": arm, "corpora": manifest.get("corpora", [])}, sort_keys=True).encode())
        digest.update(b"\n")
        for rel, entry in sorted((manifest.get("files") or {}).items()):
            parts = str(rel).split("/")
            if len(parts) == 3 and parts[2] in _CORPUS_FILES:
                continue
            if len(parts) == 4 and parts[2] == "labels":
                dgp = parts[3].removesuffix(".parquet")
                if (parts[0], parts[1], dgp) not in designed:
                    continue
            digest.update(f"file\t{rel}\t{(entry or {}).get('sha256')}\n".encode())
        for spec in mine:
            digest.update(json.dumps([spec.cohort_id, spec.derived_from, list(spec.context_ids),
                                      list(spec.query_ids)]).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def reader_inputs(source: str, reader: Any, scheduled_draws: int | None = None) -> dict[str, Any]:
    """The input fields of a record, from the tuning reader (before it is closed); ``scheduled_draws``:
    the grid's, for a heldout suite."""

    if source == "tabular":
        return {"round": int(reader.round_number), "split": str(reader.split),
                "manifest_sha256": dict(reader.manifest_sha256())}
    return {"arms": sorted(reader.arms), "manifest_sha256": dict(reader.manifest_sha256()),
            "scheduled_draws": scheduled_draws,
            "designed_inputs_sha256": designed_inputs_sha256(reader, scheduled_draws)}


def build_record(*, suite: str, source: str, settings_file: str | None, settings_bytes: bytes, grid: str,
                 grid_sha256: str, report_sha256: str, preprocessing: str, inputs: Mapping[str, Any]
                 ) -> dict[str, Any]:
    """A provenance record (``inputs``: :func:`reader_inputs`)."""

    record = {
        "schema_version": PROVENANCE_SCHEMA,
        "suite": suite,
        "source": source,
        "settings_file": settings_file,
        "settings_sha256": sha256_bytes(settings_bytes),
        "grid": grid,
        "grid_sha256": grid_sha256,
        "report_sha256": report_sha256,
        "preprocessing": preprocessing,
        "round": None,
        "split": None,
    }
    record.update(inputs)
    return record


# ---------------------------------------------------------------------------
# Verification (prereg, seal-run, and the sealed run's protocol check)


def grid_settings_suites(grid: Mapping[str, Any], round_number: int | None = None) -> dict[str, tuple[str, str]]:
    """``settings file -> (suite, source)`` of a v3 grid's suites; with ``round_number``, a tabular
    suite's entry is round N's file (:func:`suite_settings_file`), else the grid's interim file."""

    out: dict[str, tuple[str, str]] = {}
    for name, block in (grid.get("suites") or {}).items():
        if block.get("settings_file"):
            source = str(block.get("source", "heldout"))
            rel = (suite_settings_file(block["settings_file"], source, round_number)
                   if round_number is not None else str(block["settings_file"]))
            out[rel] = (str(name), source)
    return out


class _CurrentInputs:
    """The visible validation inputs of now, read once per check."""

    def __init__(self, env: RoundsEnv, round_number: int, arm: str, scheduled_draws: int | None) -> None:
        self.env, self.round_number, self.arm, self.scheduled_draws = env, int(round_number), arm, scheduled_draws
        self._tabular: dict[str, str] | None = None
        self._designed: str | None = None

    def tabular(self) -> dict[str, str]:
        if self._tabular is None:
            from oci.rounds.tabular import TabularCohortReader

            root = self.env.split_dir(self.round_number, "val") / "tabular"
            if not (root / "manifest.json").is_file():
                raise RoundsError(f"{round_label(self.round_number)} has no visible val tabular cohorts "
                                  f"({repo_relative(root, self.env.repo_root)}); the raw-X suite tunes on them")
            self._tabular = dict(TabularCohortReader(root).manifest_sha256())
        return self._tabular

    def designed(self) -> str:
        if self._designed is None:
            from oci.evaluation.heldout_data import HeldoutInputReader

            root = self.env.heldout_root
            if not (root / self.arm / "manifest.json").is_file():
                raise RoundsError(f"the {self.arm} arm is missing under {root}; the heldout suites tune on its "
                                  "designed draws")
            self._designed = designed_inputs_sha256(HeldoutInputReader(root, [self.arm]), self.scheduled_draws)
        return self._designed


def _check_record(record: Any, *, rel: str, prov_rel: str, suite: str, source: str, settings_sha: str,
                  grid_sha: str, round_number: int, current: _CurrentInputs) -> tuple[list[str], dict[str, Any]]:
    """Problems with one installed record and, when there are none, its pinned inputs."""

    if not isinstance(record, Mapping) or record.get("schema_version") != PROVENANCE_SCHEMA:
        return [f"{prov_rel} is not an {PROVENANCE_SCHEMA} record"], {}
    problems = []
    for key, want in (("suite", suite), ("source", source), ("settings_file", rel)):
        if record.get(key) != want:
            problems.append(f"{prov_rel} names {key} {record.get(key)!r}, not {want!r}")
    if record.get("grid") != TUNING_GRID:
        problems.append(f"{prov_rel} was tuned with grid {record.get('grid')!r}, not {TUNING_GRID}")
    elif record.get("grid_sha256") != grid_sha:
        problems.append(f"{TUNING_GRID} changed after the tuning that {prov_rel} records; tune again")
    if record.get("settings_sha256") != settings_sha:
        problems.append(f"{rel} is not the file the tuning selected ({prov_rel} records another SHA-256); "
                        "install the selected file or tune again")
    from oci.evaluation.cate_baselines import PREPROCESSING_VERSION

    if record.get("preprocessing") != PREPROCESSING_VERSION:
        problems.append(f"{prov_rel} was tuned with baseline preprocessing {record.get('preprocessing')!r}, "
                        f"not {PREPROCESSING_VERSION}; tune again")
    pinned: dict[str, Any]
    try:
        if source == "tabular":
            manifest = current.tabular()
            if record.get("round") != int(round_number) or record.get("split") != "val":
                problems.append(f"{prov_rel} records round {record.get('round')!r}, split {record.get('split')!r}: "
                                f"tune the {suite} suite on {round_label(round_number)}'s val split")
            if record.get("manifest_sha256") != manifest:
                problems.append(f"{prov_rel} was tuned on another val tabular manifest than "
                                f"{round_label(round_number)}'s; tune the {suite} suite on it")
            pinned = {"round": int(round_number), "split": "val", "manifest_sha256": manifest}
        else:
            designed = current.designed()
            if record.get("designed_inputs_sha256") != designed:
                problems.append(f"{prov_rel} was tuned on other designed draws of the {current.arm} arm than "
                                "those of now; tune the heldout suites again")
            pinned = {"designed_inputs_sha256": designed}
    except RoundsError as exc:
        problems.append(str(exc))
        pinned = {}
    return problems, pinned


def evidence(env: RoundsEnv, round_number: int, methods_spec: Mapping[str, Any]) -> dict[str, Any]:
    """The verified provenance of every referenced baseline-settings file (Part B ``baseline_provenance``).

    Raises :class:`~oci.rounds.config.RoundsError` listing every problem."""

    from oci.evaluation.sealed import _referenced_spec_files

    root = env.repo_root
    grid_path = root / TUNING_GRID
    if not grid_path.is_file():
        raise RoundsError(f"the tuning grid {TUNING_GRID} is missing")
    grid_bytes = grid_path.read_bytes()
    grid_sha = sha256_bytes(grid_bytes)
    grid = json.loads(grid_bytes)
    suites = grid_settings_suites(grid, round_number)
    current = _CurrentInputs(env, round_number, str(grid.get("arm", "validation")), grid.get("scheduled_draws"))
    entries = {str(e.get("name")): e for e in methods_spec.get("methods", [])}
    files: dict[str, Any] = {}
    problems: list[str] = []
    for name, path in sorted(_referenced_spec_files(methods_spec, root).items()):
        rel = repo_relative(Path(path), root)
        if rel not in suites:
            problems.append(f"no suite of {TUNING_GRID} selects {rel} for {round_label(round_number)}")
            continue
        suite, source = suites[rel]
        featurizer = normalized_featurizer(grid["suites"][suite].get("featurizer"))
        if normalized_featurizer(entries.get(name, {}).get("featurizer")) != featurizer:
            problems.append(f"{name} uses featurizer {normalized_featurizer(entries.get(name, {}).get('featurizer'))}, "
                            f"not the {suite} suite's {featurizer} that {rel} was tuned on")
            continue
        if rel in files:
            continue
        if not Path(path).is_file():
            problems.append(f"{rel} does not exist")
            continue
        prov_rel = installed_relpath(suite, source, round_number)
        prov_path = root / prov_rel
        if not prov_path.is_file():
            problems.append(f"{rel} has no provenance record {prov_rel}" + (
                f" (tune the {suite} suite on {round_label(round_number)}'s val split)" if source == "tabular"
                else " (tune the heldout suites on the validation arm)"))
            continue
        raw = prov_path.read_bytes()
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            problems.append(f"{prov_rel} is not JSON")
            continue
        issues, pinned = _check_record(record, rel=rel, prov_rel=prov_rel, suite=suite, source=source,
                                       settings_sha=sha256_file(path), grid_sha=grid_sha,
                                       round_number=round_number, current=current)
        if issues:
            problems.extend(issues)
            continue
        files[rel] = {"suite": suite, "source": source, "provenance": prov_rel,
                      "provenance_sha256": sha256_bytes(raw), "settings_sha256": record["settings_sha256"],
                      "report_sha256": record.get("report_sha256"), "preprocessing": record["preprocessing"],
                      "featurizer": featurizer, **pinned}
    if problems:
        raise RoundsError("baseline settings provenance: " + "; ".join(problems) + "; " + install_hint())
    return {"schema_version": PROVENANCE_SCHEMA, "grid": TUNING_GRID, "grid_sha256": grid_sha,
            "files": dict(sorted(files.items()))}


def install_hint() -> str:
    return (f"each `scripts/tune_cate_baselines.py run --grid {TUNING_GRID}` writes "
            "baseline_hparams_selected_<suite>.json and baseline_provenance_<suite>.json; install the first as "
            "the settings file its rule names (benchmarks/prior_rounds/baseline_hparams_raw_x_round_NN.json for "
            f"raw-X) and the second as {PROVENANCE_DIR}/<suite>_round_NN.json (raw-X) "
            f"or {PROVENANCE_DIR}/<suite>.json (heldout suites), as the run prints (docs/prior_rounds.md, "
            "\"Baseline settings\")")


__all__ = [
    "DESIGNED_INPUTS_VERSION",
    "PROVENANCE_DIR",
    "PROVENANCE_SCHEMA",
    "TUNING_GRID",
    "build_record",
    "designed_inputs_sha256",
    "evidence",
    "grid_settings_suites",
    "install_hint",
    "installed_relpath",
    "normalized_featurizer",
    "reader_inputs",
    "selected_name",
    "suite_settings_file",
]
