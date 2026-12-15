"""``program`` draws: record causal programs evaluated on rendered corpora (``add-draws``).

A ``program`` draw reuses a finished corpus (no rendering, no LLM cost) with a
mechanism defined by a ``kind: "record"``, ``cell: "primary"`` causal program
(``causal_programs``) over the corpus's documented columns
(:mod:`heldout_bench.program_schema`). For every finished corpus of an arm and
every compatible spec (its ``requires`` documented for the corpus's generator
and context), :func:`add_program_draws` adds ``draws_per_spec`` draws named
``{prefix}{program_sha256[:12]}_d{k:02d}``:

* ``causal_programs.simulate_on_records`` over all the corpus's patients (query
  and pool), with only the documented columns declared observed;
* context-row labels (``labels/{dgp}.parquet``), the draw's context cohorts
  (one per cohort size of the corpus, ``ArmConfig.cohort_sizes``: blocks of a
  fresh permutation of the pool, disjoint while they fit, each with both arms)
  appended to ``episodes.json`` with
  ``"draw_source": "program"``. A cohort is kept only when each arm of its
  context has at least ``MIN_ARM_ROWS`` patients and both outcome values (the
  rule of the prior rounds' tabular cohorts; the cross-fitted baselines cannot
  fit other contexts); a draw with no usable cohort counts as degenerate;
* the oracle (``{dgp}.parquet``: the existing oracle columns, with
  ``true_ite_identified`` equal to ``true_ite`` and every row in overlap) and
  its metadata (``{dgp}.json``: ``mechanism`` and ``draw_source`` ``"program"``,
  ``cell``, ``program_sha256``, ``tag``; never the spec itself) under the
  arm's oracle directory, the sealed root for test arms.

Seeds come from the arm's entropy (the sealed test entropy for test arms), the
generator, the corpus, the prefix, the program hash, and the draw index. Draws
already in ``episodes.json`` are skipped, so a rerun is a no-op and a new spec
set under the same prefix adds only its new draws. The arm manifest is
rewritten when any input file changed.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

import causal_programs
from causal_programs import ProgramError
from heldout_bench import registry
from heldout_bench.export import (
    ArmPaths,
    ExportError,
    _atomic_write,
    _input_files,
    _json_bytes,
    _parquet_bytes,
    arm_paths,
    build_blinded_role_hints,
    context_cohorts,
    finalize_arm,
    sha256_bytes,
)
from heldout_bench.program_schema import all_documented_names, documented_records
from heldout_bench.schema import (
    HINTS_DIR,
    LABEL_COLUMNS,
    SURVIVAL_LABEL_COLUMNS,
    TABULAR_SIDECAR_FILE,
)

DRAW_SOURCE = "program"
#: Fewest context patients per arm for a usable program cohort (with both outcome values).
MIN_ARM_ROWS = 2
PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
#: Oracle columns in the order the scheduled draws write them.
ORACLE_COLUMNS = ("patient_id", "true_prop", "true_y0", "true_y1", "true_ite", "true_in_overlap",
                  "treatment", "outcome", "true_ite_identified")


@dataclass(frozen=True)
class ProgramSpec:
    sha256: str
    program: dict[str, Any]
    requires: frozenset[str]
    tag: str


def _text_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:32], 16)


def draw_name(prefix: str, sha256: str, k: int) -> str:
    return f"{prefix}{sha256[:12]}_d{k:02d}"


def program_rng(entropy: int, arm: str, generator: str, corpus_index: int, purpose: str, prefix: str,
                sha256: str, draw: int) -> np.random.Generator:
    """Seed stream of one program draw (``purpose``: ``program_labels`` or ``program_context``)."""

    words = [int(entropy), registry.ARM_CODES[arm], registry.GENERATOR_CODES[generator], int(corpus_index),
             registry.PURPOSE_CODES[purpose], _text_int(prefix), int(sha256, 16), int(draw)]
    return np.random.default_rng(np.random.SeedSequence(words))


def load_plugins_quietly(directory: str | Path) -> list[str]:
    """Register a directory of ``causal_programs`` operator plugins with their output suppressed."""

    sink = io.StringIO()
    try:
        with redirect_stdout(sink), redirect_stderr(sink):
            return causal_programs.load_plugins(directory)
    except Exception as exc:  # noqa: BLE001 - plugin code is arbitrary; report without its output
        raise ExportError(f"cannot load the operator plugins ({type(exc).__name__})") from None


def load_specs(specs_dir: str | Path) -> tuple[list[ProgramSpec], dict[str, int]]:
    """Primary-cell record programs of a directory, one per canonical hash, sorted by hash.

    Tabular-kind files are skipped (they are for the tabular model). A file that
    is not JSON, fails ``causal_programs.validate`` against the union of
    documented columns, or is a record program outside the primary cell is refused.
    Messages name the file's position and content hash, never its contents.
    """

    directory = Path(specs_dir)
    if not directory.is_dir():
        raise ExportError(f"no spec directory {directory}")
    files = sorted(directory.glob("*.json"))
    observed = sorted(all_documented_names())
    specs: dict[str, ProgramSpec] = {}
    counts = {"spec_files": len(files), "specs_not_record": 0, "specs_duplicate": 0}
    for i, path in enumerate(files):
        raw = path.read_bytes()
        label = f"spec file {i + 1} of {len(files)} (sha256 {sha256_bytes(raw)[:12]})"
        try:
            program = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ExportError(f"{label} is not JSON") from None
        if not isinstance(program, dict):
            raise ExportError(f"{label} is not a JSON object")
        if program.get("kind") == "tabular":
            counts["specs_not_record"] += 1
            continue
        try:
            causal_programs.validate(program, observed_columns=observed)
            canonical = causal_programs.canonicalize(program)
            sha = causal_programs.program_sha256(program)
        except ProgramError:
            raise ExportError(f"{label} fails causal_programs validation against the documented columns") from None
        if canonical["kind"] != "record":
            raise ExportError(f"{label} is not a record program")
        if canonical["cell"] != "primary":
            raise ExportError(f"{label} is not a primary-cell program; program draws are primary cells only")
        if sha in specs:
            counts["specs_duplicate"] += 1
            continue
        requires = frozenset(r if isinstance(r, str) else r["name"] for r in canonical["requires"])
        meta = program.get("meta") if isinstance(program.get("meta"), dict) else {}
        specs[sha] = ProgramSpec(sha, program, requires, str(meta.get("tag", "")))
    return [specs[sha] for sha in sorted(specs)], counts


def finished_corpora(arm: str, paths: ArmPaths, generators: tuple[str, ...]) -> list[tuple[str, int, str, str]]:
    """``(generator, corpus_index, context, corpus)`` of every finished corpus of the arm."""

    out = []
    for generator in generators:
        for index, context, corpus in registry.ARMS[arm].corpora():
            if (paths.corpus_input(generator, corpus) / "corpus.json").is_file():
                out.append((generator, index, context, corpus))
    return out


def _oracle_frame(ids: list[str], sim: dict[str, Any], *, outcome_type: str = "binary") -> pd.DataFrame:
    ite = np.asarray(sim["true_ite"], dtype=np.float64)
    y_arr = np.asarray(sim["y"], dtype=np.int8 if outcome_type == "binary" else np.float64)
    data: dict[str, Any] = {
        "patient_id": ids,
        "true_prop": np.asarray(sim["true_propensity"], dtype=np.float64),
        "true_y0": np.asarray(sim["true_y0"], dtype=np.float64),
        "true_y1": np.asarray(sim["true_y1"], dtype=np.float64),
        "true_ite": ite,
        "true_in_overlap": np.ones(len(ids), dtype=bool),
        "treatment": np.asarray(sim["t"], dtype=np.int8),
        "outcome": y_arr,
        "true_ite_identified": ite.copy(),
    }
    if outcome_type == "survival":
        data["event"] = np.asarray(sim["event"], dtype=np.int8)
    frame = pd.DataFrame(data)
    if outcome_type != "survival":
        assert tuple(frame.columns) == ORACLE_COLUMNS
    return frame


def usable_context(
    context_ids: list[str],
    treatment: dict[str, int],
    outcome: dict[str, Any],
    *,
    outcome_type: str = "binary",
    event: dict[str, int] | None = None,
) -> bool:
    """Each arm has at least ``MIN_ARM_ROWS`` context patients and valid outcome signal."""
    if outcome_type == "survival":
        if event is None:
            return False
        for arm in (0, 1):
            rows = [p for p in context_ids if treatment[p] == arm]
            if len(rows) < MIN_ARM_ROWS:
                return False
            times = np.asarray([float(outcome[p]) for p in rows], dtype=np.float64)
            evs = np.asarray([int(event[p]) for p in rows], dtype=np.int64)
            if not np.all(np.isfinite(times)) or not np.all(times > 0.0) or int(evs.sum()) < 2:
                return False
        return True
    if outcome_type == "continuous":
        for arm in (0, 1):
            ys = np.asarray([float(outcome[p]) for p in context_ids if treatment[p] == arm], dtype=np.float64)
            if len(ys) < MIN_ARM_ROWS or not np.all(np.isfinite(ys)) or float(np.std(ys)) <= 1e-8:
                return False
        return True
    for arm in (0, 1):
        ys = [outcome[p] for p in context_ids if treatment[p] == arm]
        if len(ys) < MIN_ARM_ROWS or len(set(ys)) < 2:
            return False
    return True


def _corpus_draws(arm: str, generator: str, corpus_index: int, context_key: str, corpus: str, *,
                  specs: list[ProgramSpec], prefix: str, draws_per_spec: int, entropy: int,
                  paths: ArmPaths, include_role_hints: bool = False) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """Add the missing program draws of one corpus; returns its counts and, per compatible
    program, its draws added, present, and degenerate and its cohorts added."""

    cfg = registry.ARMS[arm]
    out_in, out_or = paths.corpus_input(generator, corpus), paths.corpus_oracle(generator, corpus)
    counts = {"arm": arm, "generator": generator, "corpus": corpus, "specs_compatible": 0, "draws_added": 0,
              "draws_present": 0, "draws_degenerate": 0, "cohorts_added": 0, "cohorts_unusable": 0}
    episodes = json.loads((out_in / "episodes.json").read_text(encoding="utf-8"))
    present = {entry["dgp"] for entry in episodes["draws"]}
    world: pd.DataFrame | None = None
    records: pd.DataFrame | None = None
    observed: list[str] = []
    ids: list[str] = []
    pool_ids: list[str] = []
    added = []
    compatible: dict[str, dict[str, int]] = {}
    tabular_cols: list[str] | None = None
    if include_role_hints and (out_in / TABULAR_SIDECAR_FILE).is_file():
        tabular_cols = list(pd.read_parquet(out_in / TABULAR_SIDECAR_FILE).columns)

    for spec in specs:
        if records is None:
            world = pd.read_parquet(out_or / "world.parquet")
            query = set(map(str, episodes["query_ids"]))
            if set(world.loc[world["is_query"], "patient_id"].astype(str)) != query:
                raise ExportError(f"{generator}/{corpus}: world.parquet and episodes.json disagree on the query rows")
            world = world.drop(columns=["is_query"]).reset_index(drop=True)
            records = documented_records(world, generator, context_key)
            observed = list(records.columns)
            ids = world["patient_id"].astype(str).tolist()
            pool_ids = sorted(i for i in ids if i not in query)
            if len(pool_ids) != cfg.pool_size_of(corpus):
                raise ExportError(f"{generator}/{corpus}: its pool has {len(pool_ids)} patients, the registry "
                                  f"{cfg.pool_size_of(corpus)}")
        if not spec.requires <= set(observed):
            continue
        counts["specs_compatible"] += 1
        mine = compatible.setdefault(spec.sha256, {"draws_added": 0, "draws_present": 0, "draws_degenerate": 0,
                                                   "cohorts_added": 0})
        otype = causal_programs.schema.link_outcome_type(str(spec.program.get("link", "logit")))
        for k in range(draws_per_spec):
            dgp = draw_name(prefix, spec.sha256, k)
            if dgp in present:
                counts["draws_present"] += 1
                mine["draws_present"] += 1
                continue
            sim = causal_programs.simulate_on_records(
                spec.program, records,
                program_rng(entropy, arm, generator, corpus_index, "program_labels", prefix, spec.sha256, k),
                observed_columns=observed)
            oracle = _oracle_frame(ids, sim, outcome_type=otype)
            treatment = dict(zip(ids, oracle["treatment"].astype(int)))
            try:
                cohorts = context_cohorts(
                    pool_ids, cfg.cohort_sizes(corpus), treatment,
                    program_rng(entropy, arm, generator, corpus_index, "program_context", prefix, spec.sha256, k))
            except ExportError:
                counts["draws_degenerate"] += 1
                mine["draws_degenerate"] += 1
                continue
            outcome_map = dict(
                zip(ids, oracle["outcome"].astype(int if otype == "binary" else float))
            )
            event_map = dict(zip(ids, oracle["event"].astype(int))) if otype == "survival" else None
            usable = [
                c
                for c in cohorts
                if usable_context(c["context_ids"], treatment, outcome_map, outcome_type=otype, event=event_map)
            ]
            counts["cohorts_unusable"] += len(cohorts) - len(usable)
            if not usable:
                counts["draws_degenerate"] += 1
                mine["draws_degenerate"] += 1
                continue
            cohorts = usable
            if otype == "survival":
                labels = oracle.set_index("patient_id").loc[pool_ids, ["treatment", "outcome", "event"]].reset_index()
                labels = labels.astype({"treatment": np.int8, "outcome": np.float64, "event": np.int8})
                assert tuple(labels.columns) == SURVIVAL_LABEL_COLUMNS
            elif otype == "continuous":
                labels = oracle.set_index("patient_id").loc[pool_ids, ["treatment", "outcome"]].reset_index()
                labels = labels.astype({"treatment": np.int8, "outcome": np.float64})
                assert tuple(labels.columns) == LABEL_COLUMNS
            else:
                labels = oracle.set_index("patient_id").loc[pool_ids, ["treatment", "outcome"]].reset_index()
                labels = labels.astype({"treatment": np.int8, "outcome": np.int8})
                assert tuple(labels.columns) == LABEL_COLUMNS
            meta = sim["meta"]
            record: dict[str, Any] = {
                "dgp": dgp, "mechanism": DRAW_SOURCE, "draw_source": DRAW_SOURCE, "cell": "primary",
                "program_sha256": spec.sha256, "tag": spec.tag, "prefix": prefix, "draw_index": k,
                "context": context_key, "corpus": corpus, "arm": arm, "generator": generator,
                "achieved": meta.get("achieved", {}), "is_null_hte": bool(meta.get("is_null_hte", False)),
            }
            if otype != "binary":
                record["outcome_type"] = otype
                if otype == "continuous":
                    record["outcome_scale"] = max(float(np.std(oracle["outcome"].to_numpy(dtype=np.float64))), 1e-3)
                else:
                    record["outcome_scale"] = 1.0
            _atomic_write(out_in / "labels" / f"{dgp}.parquet",
                          _parquet_bytes(pa.Table.from_pandas(labels, preserve_index=False)))
            _atomic_write(out_or / f"{dgp}.parquet", _parquet_bytes(pa.Table.from_pandas(oracle, preserve_index=False)))
            _atomic_write(out_or / f"{dgp}.json", _json_bytes(record))
            ep_entry: dict[str, Any] = {"dgp": dgp, "draw_source": DRAW_SOURCE, "cohorts": cohorts}
            if otype != "binary":
                ep_entry["outcome_type"] = otype
            if include_role_hints and tabular_cols:
                from causal_programs.expr import iter_refs

                t_refs = {name for name, _ in iter_refs(spec.program["treatment"])}
                y_refs = {name for name, _ in iter_refs(spec.program["outcome"])}
                e_refs = {name for name, _ in iter_refs(spec.program["effect"])}
                hint_rng = np.random.default_rng(
                    [int(entropy) & 0xFFFFFFFF, corpus_index, int(spec.sha256[:8], 16), k, 0x48494E54]
                )
                hints = build_blinded_role_hints(tabular_cols, t_refs & y_refs, e_refs, hint_rng)
                hints_rel = f"{HINTS_DIR}/{dgp}.json"
                _atomic_write(out_in / hints_rel, _json_bytes(hints))
                ep_entry["hints_file"] = hints_rel
            added.append(ep_entry)
            counts["draws_added"] += 1
            counts["cohorts_added"] += len(cohorts)
            mine["draws_added"] += 1
            mine["cohorts_added"] += len(cohorts)
    if added:
        episodes["draws"].extend(added)
        _atomic_write(out_in / "episodes.json", _json_bytes(episodes))
        done = out_in / "corpus.json"
        summary = json.loads(done.read_text(encoding="utf-8"))
        n_program = sum(1 for entry in episodes["draws"] if entry.get("draw_source") == DRAW_SOURCE)
        summary = {**summary, "draws": len(episodes["draws"]), "program_draws": n_program}
        _atomic_write(done, _json_bytes(summary))
    return counts, compatible


def _manifest_current(paths: ArmPaths) -> bool:
    path = paths.input_dir / "manifest.json"
    if not path.is_file():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = {}
    for file in _input_files(paths.input_dir):
        data = file.read_bytes()
        files[str(file.relative_to(paths.input_dir))] = {"sha256": sha256_bytes(data), "bytes": len(data)}
    return manifest.get("files") == files


def add_program_draws(
    arm: str,
    *,
    specs_dir: str | Path,
    prefix: str,
    draws_per_spec: int = 2,
    generators: tuple[str, ...] = registry.GENERATORS,
    input_root: str | Path | None = None,
    oracle_root: str | Path | None = None,
    plugins: str | Path | None = None,
    coverage: str | Path | None = None,
    include_role_hints: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Add program draws to every finished corpus of an arm; returns (summary, per-corpus counts).

    Every returned value is an integer, a boolean, or a string (names and hashes). The
    summary counts ``programs_unused`` (no compatible finished corpus) and
    ``programs_degenerate`` (compatible, but no draw of any compatible corpus has a usable
    cohort, and none was present before). ``coverage``, a file path (for the sealed
    programs of a test arm, under the sealed root), receives the per-program record
    (``oci_program_draw_coverage_v1``: per program hash, its compatible corpora and draws
    added, present, and degenerate, and cohorts added); it is never printed.
    """

    if arm not in registry.ARMS:
        raise ExportError(f"unknown arm {arm!r}")
    if not PREFIX_PATTERN.match(prefix):
        raise ExportError(f"the prefix must match {PREFIX_PATTERN.pattern}")
    if draws_per_spec < 1 or draws_per_spec > 99:
        raise ExportError("--draws-per-spec must be between 1 and 99")
    unknown = [g for g in generators if g not in registry.GENERATORS]
    if unknown or not generators:
        raise ExportError(f"unknown generators {unknown}; choose from {list(registry.GENERATORS)}")
    paths = arm_paths(arm, input_root, oracle_root)  # refuses test arms without the sealed root
    corpora = finished_corpora(arm, paths, tuple(generators))
    if not corpora:
        raise ExportError(f"the {arm} arm has no rendered corpora for {list(generators)}")
    try:
        entropy = registry.entropy_for(arm, paths.sealed_root)
    except (FileNotFoundError, ValueError) as exc:
        raise ExportError(f"no seed entropy for the {arm} arm: {exc}") from None
    plugin_ops = load_plugins_quietly(plugins) if plugins else []
    try:
        specs, spec_counts = load_specs(specs_dir)
        per_corpus = []
        per_program: dict[str, dict[str, int]] = {
            spec.sha256: {"compatible_corpora": 0, "draws_added": 0, "draws_present": 0, "draws_degenerate": 0,
                          "cohorts_added": 0} for spec in specs}
        for generator, index, context, corpus in corpora:
            counts, compatible = _corpus_draws(arm, generator, index, context, corpus, specs=specs, prefix=prefix,
                                               draws_per_spec=draws_per_spec, entropy=entropy, paths=paths,
                                               include_role_hints=include_role_hints)
            per_corpus.append(counts)
            for sha, stats in compatible.items():
                per_program[sha]["compatible_corpora"] += 1
                for key, value in stats.items():
                    per_program[sha][key] += value
    finally:
        if plugin_ops:
            causal_programs.unload_plugins(plugin_ops)
    rewritten = not _manifest_current(paths)
    if rewritten:
        finalize_arm(paths)
    manifest_sha = sha256_bytes((paths.input_dir / "manifest.json").read_bytes())
    totals = {key: sum(c[key] for c in per_corpus)
              for key in ("draws_added", "draws_present", "draws_degenerate", "cohorts_added",
                          "cohorts_unusable")}
    summary = {
        "arm": arm,
        **spec_counts,
        "programs": len(specs),
        "programs_unused": sum(1 for stats in per_program.values() if not stats["compatible_corpora"]),
        "programs_degenerate": sum(1 for stats in per_program.values()
                                   if stats["compatible_corpora"] and not stats["draws_added"]
                                   and not stats["draws_present"]),
        "programs_sha256": hashlib.sha256("\n".join(spec.sha256 for spec in specs).encode()).hexdigest(),
        "corpora": len(per_corpus),
        "compatible_pairs": sum(c["specs_compatible"] for c in per_corpus),
        **totals,
        "plugin_ops": len(plugin_ops),
        "manifest_rewritten": rewritten,
        "manifest_sha256": manifest_sha,
    }
    if coverage is not None:
        record = {"schema": "oci_program_draw_coverage_v1", "arm": arm, "prefix": prefix,
                  "draws_per_spec": int(draws_per_spec), "corpora": len(per_corpus), "programs": per_program}
        _atomic_write(Path(coverage), _json_bytes(record))
    return summary, per_corpus
