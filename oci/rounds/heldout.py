"""Held-out spec submission, closing, and generation for a round or the reserve.

Submission (:func:`submit`), for a round whose library is frozen (the reserve, once
round 1's library is frozen, uses the latest frozen library):

1. the spec must be a valid ``causal_program_v1`` of the requested kind and of the
   ``primary`` cell, with a tag from the program's vocabulary; a record program may require
   only documented record columns (``python -m heldout_bench.cli schema --json``, the union
   over generators), may read a column by level only when it is a documented ``categorical``
   column with ``levels`` (and only below its level count), and may read such a column only by
   level;
2. open slots: at most ``targets.tabular`` tabular specs, of which at least
   ``targets.tabular_small_p_min`` have ``P <= targets.small_p_max``, and
   ``targets.record`` record specs (a submission with no open slot is refused without
   being counted);
3. the cap: at most ``submission_cap_multiplier`` times the target submissions per kind;
4. novelty: a spec whose canonical hash equals a named library program, a burned spec,
   or any other round's or the reserve's spec is rejected; a tabular spec is accepted
   when it is out of support under the frozen grammar or its description length is at
   least the grammar's ``novelty.dl_quantile`` percentile; a record spec when its
   mechanism description length (``requires`` pruned to the columns its expressions
   read) is at least the mechanism percentile (out of support only when
   ``novelty.accept_out_of_support.record`` is set);
5. an accepted spec (and its plugins) moves into the sealed pool and the source file is
   deleted; every counted submission is logged (hash, accepted, reason, DL bucket, P
   bucket, tag). The console shows only the decision, the bits (or ``out_of_support``),
   and the submissions remaining.

A record program must also be drawable: on each heldout_bench arm its specs may be drawn
on (the val and test arms of ``corpus_pools`` for a round, the reserve arm for the reserve),
at least one record type (generator, with the arm's contexts for note-bearing generators)
must document every column of ``requires`` together. Non-primary cells and record programs
that no record type supports are refused without being counted.

Closing assigns the pool to val and test by keyed SHA-256 with the sealed entropy
(stratified by kind and, for tabular specs, small versus larger P); the reserve pool is
simply closed. Generation writes the tabular cohorts (:mod:`oci.rounds.tabular`) and
hands the record specs (``meta.tag`` set to the submitted tag) to ``python -m
heldout_bench.cli add-draws`` on the split's arm, with the round's draw prefix (``r01_``,
``reserve_``) and a per-program coverage record under the sealed root; either part can
run first (``parts``), and the heldout part can run again while a program has no
compatible corpus or the coverage record does not account for the arm's finished corpora
and draws, until the split is scored or pre-registered.

:func:`split_completeness` (shared by ``evaluate``, ``prereg``, and ``seal-run``, which
refuse an incomplete split before any prediction or scored ledger event) reconciles a
split's assigned specs with its generated parts, the tabular manifest, the program draws
under the split's prefix, and the coverage record. Specs whose every context is unusable
under the pre-specified rule (``min_arm_rows`` and both outcome values per arm) are
counted as degenerate and do not block; a record program without any draw that had no
compatible corpus, or whose draws are missing or do not add up to the coverage record,
blocks, as does a missing coverage record or one that predates the arm's finished
corpora. Spec identities of the
diagnostics stay under the sealed root; the console and the ledger see counts only.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation.sealed import SealedLog
from oci.rounds import state
from oci.rounds.config import (
    KINDS,
    RESERVE,
    RESERVE_PREFIX,
    RoundsEnv,
    RoundsError,
    draw_prefix,
    load_program,
    p_bucket,
    round_label,
    sha256_bytes,
    submission_cap,
)

SUBMIT_EVENT = {False: "heldout_submitted", True: "reserve_submitted"}
CLOSE_EVENT = {False: "heldout_closed", True: "reserve_closed"}
GENERATE_EVENT = {False: "heldout_generated", True: "reserve_generated"}
RESET_EVENT = {False: "heldout_reset", True: "reserve_reset"}
#: heldout_bench arms whose oracles sit beside their inputs (the others need the sealed root).
VISIBLE_ARMS = ("pilot", "validation")
#: Parts of a split's generation (tabular cohorts, heldout_bench program draws).
PARTS = ("tabular", "heldout")
#: The only cell a round or reserve program may have: treatment, outcome, and effect read observed columns.
PRIMARY_CELL = "primary"
COMPLETENESS_SCHEMA = "oci_prior_rounds_completeness_v1"
COVERAGE_SCHEMA = "oci_program_draw_coverage_v1"


# ---------------------------------------------------------------------------
# heldout_bench (by subprocess: oci never imports it)


def documented_schema(env: RoundsEnv) -> Mapping[str, Any]:
    """``heldout_bench.cli schema --json``: the documented (model-observable) world columns."""

    result = env.heldout_bench(["schema", "--json"], env.repo_root)
    if getattr(result, "returncode", 1) != 0:
        raise RoundsError("heldout_bench schema --json failed; record programs need the documented columns")
    try:
        data = json.loads(result.stdout)
    except (TypeError, json.JSONDecodeError):
        raise RoundsError("heldout_bench schema --json did not return JSON") from None
    if not isinstance(data, Mapping):
        raise RoundsError("heldout_bench schema --json returned an unexpected value")
    return data


def _column_names(value: Any) -> set[str]:
    if isinstance(value, list):
        return {str(c["name"]) for c in value if isinstance(c, Mapping) and "name" in c}
    return set()


def documented_union(env: RoundsEnv, schema: Mapping[str, Any] | None = None) -> set[str]:
    """Every documented column name: per-generator ``columns`` and per-context
    ``context_columns`` (or a plain ``{generator: [columns]}`` mapping)."""

    data = documented_schema(env) if schema is None else schema
    names: set[str] = set()
    generators = data.get("generators")
    if isinstance(generators, Mapping):
        for entry in generators.values():
            names |= _column_names(entry.get("columns") if isinstance(entry, Mapping) else entry)
        contexts = data.get("context_columns")
        if isinstance(contexts, Mapping):
            for entry in contexts.values():
                names |= _column_names(entry)
    else:
        for entry in data.values():
            names |= _column_names(entry)
    if not names:
        raise RoundsError("heldout_bench schema --json lists no documented columns")
    return names


def documented_levels(schema: Mapping[str, Any]) -> dict[str, int]:
    """``{name: level count}`` for the documented columns with a ``levels`` list (the largest
    count when a name is documented more than once)."""

    out: dict[str, int] = {}

    def add(value: Any) -> None:
        if not isinstance(value, list):
            return
        for c in value:
            if isinstance(c, Mapping) and isinstance(c.get("levels"), list) and c["levels"] and "name" in c:
                name = str(c["name"])
                out[name] = max(out.get(name, 0), len(c["levels"]))

    generators = schema.get("generators")
    if isinstance(generators, Mapping):
        for entry in generators.values():
            add(entry.get("columns") if isinstance(entry, Mapping) else entry)
        contexts = schema.get("context_columns")
        if isinstance(contexts, Mapping):
            for entry in contexts.values():
                add(entry)
    else:
        for entry in schema.values():
            add(entry)
    return out


def documented_categoricals(schema: Mapping[str, Any]) -> dict[str, int]:
    """``{name: level count}`` for the documented columns of type ``categorical`` with a ``levels``
    list: the only columns a record program reads by level (and never by value)."""

    out: dict[str, int] = {}

    def add(value: Any) -> None:
        if not isinstance(value, list):
            return
        for c in value:
            if (isinstance(c, Mapping) and c.get("type") == "categorical" and isinstance(c.get("levels"), list)
                    and c["levels"] and "name" in c):
                name = str(c["name"])
                out[name] = max(out.get(name, 0), len(c["levels"]))

    generators = schema.get("generators")
    if isinstance(generators, Mapping):
        for entry in generators.values():
            add(entry.get("columns") if isinstance(entry, Mapping) else entry)
        contexts = schema.get("context_columns")
        if isinstance(contexts, Mapping):
            for entry in contexts.values():
                add(entry)
    else:
        for entry in schema.values():
            add(entry)
    return out


def record_types_covering(schema: Mapping[str, Any], names: set[str], arms: Sequence[str]) -> dict[str, int]:
    """Per arm, the number of record types (generator, and context for generators with context
    columns) whose documented columns include every name in ``names`` together.

    The arm's contexts come from the schema's ``arms`` mapping; a schema without one counts
    every documented context."""

    contexts = {str(k): _column_names(v) for k, v in (schema.get("context_columns") or {}).items()} \
        if isinstance(schema.get("context_columns"), Mapping) else {}
    generators = schema.get("generators")
    if not isinstance(generators, Mapping):
        generators = {k: {"columns": v} for k, v in schema.items() if isinstance(v, list)}
    arm_info = schema.get("arms")
    out: dict[str, int] = {}
    for arm in arms:
        info = arm_info.get(arm) if isinstance(arm_info, Mapping) else None
        arm_contexts = [str(c) for c in info.get("contexts", [])] if isinstance(info, Mapping) else list(contexts)
        n = 0
        for entry in generators.values():
            base = _column_names(entry.get("columns") if isinstance(entry, Mapping) else entry)
            if isinstance(entry, Mapping) and entry.get("context_columns") is True and arm_contexts:
                n += sum(1 for c in arm_contexts if names <= base | contexts.get(c, set()))
            elif names <= base:
                n += 1
        out[arm] = n
    return out


def _submission_arms(program: Mapping[str, Any], reserve: bool) -> tuple[str, ...]:
    """The heldout_bench arms a scope's record specs may be drawn on."""

    pools = program["corpus_pools"]
    return (pools[RESERVE]["arm"],) if reserve else tuple(dict.fromkeys(pools[s]["arm"] for s in ("val", "test")))


def _col_leaves(program: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    out: list[Mapping[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if node.get("op") == "col":
                out.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for slot in ("treatment", "outcome", "effect"):
        walk(program.get(slot))
    return out


def level_reads(program: Mapping[str, Any]) -> list[tuple[str, int]]:
    """``(column, level)`` for every ``col`` leaf with a level in the program's expressions."""

    return [(str(node["name"]), int(node["level"])) for node in _col_leaves(program) if "level" in node]


def value_reads(program: Mapping[str, Any]) -> set[str]:
    """The columns of every ``col`` leaf without a level (read by value)."""

    return {str(node["name"]) for node in _col_leaves(program) if "level" not in node}


def referenced_columns(program: Mapping[str, Any]) -> set[str]:
    from causal_programs.expr import iter_refs

    names: set[str] = set()
    for slot in ("treatment", "outcome", "effect"):
        names.update(name for _, name in iter_refs(program[slot]))
    return names


def pruned_record_program(program: Mapping[str, Any]) -> dict[str, Any]:
    """A record program with ``requires`` cut to the columns its expressions read (padding
    ``requires`` cannot raise the mechanism description length)."""

    used = referenced_columns(program)
    out = copy.deepcopy(dict(program))
    out["requires"] = [r for r in program.get("requires", [])
                       if (r if isinstance(r, str) else r.get("name")) in used]
    return out


def feature_count(program: Mapping[str, Any]) -> int:
    """P: output columns of a tabular program, or the columns a record program reads."""

    if program.get("kind") == "record":
        return len(referenced_columns(program))
    total = 0
    for col in program.get("columns") or []:
        if col.get("role") == "latent":
            continue
        total += int(col.get("levels", 3)) - 1 if col.get("type") == "categorical" else 1
    return total


# ---------------------------------------------------------------------------
# Scope helpers


def _is_reserve(round_number: int | None) -> bool:
    return round_number is None


def _closed(env: RoundsEnv, round_number: int | None) -> bool:
    return state.last_event(env, CLOSE_EVENT[_is_reserve(round_number)], round_number) is not None


def submissions(env: RoundsEnv, round_number: int | None, kind: str) -> list[dict[str, Any]]:
    return [e for e in state.events(env, SUBMIT_EVENT[_is_reserve(round_number)], round_number)
            if e.get("kind") == kind]


def _targets(program: Mapping[str, Any], reserve: bool) -> Mapping[str, Any]:
    targets = dict(program["reserve_targets" if reserve else "targets"])
    targets.setdefault("small_p_max", program["targets"]["small_p_max"])
    return targets


def open_slots(env: RoundsEnv, round_number: int | None, program: Mapping[str, Any]) -> dict[str, int]:
    """Open accepted-spec slots: ``record``, ``tabular_small`` (P <= small_p_max), ``tabular_large``."""

    targets = _targets(program, _is_reserve(round_number))
    pool = state.spec_records(env, round_number, "pool")
    small_max = int(targets["small_p_max"])
    n_record = sum(1 for r in pool if r["kind"] == "record")
    n_small = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) <= small_max)
    n_large = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) > small_max)
    large_cap = int(targets["tabular"]) - int(targets["tabular_small_p_min"])
    open_tabular = max(0, int(targets["tabular"]) - n_small - n_large)
    return {
        "record": max(0, int(targets["record"]) - n_record),
        "tabular_large": min(max(0, large_cap - n_large), open_tabular),
        "tabular_small": open_tabular,
    }


def remaining(env: RoundsEnv, round_number: int | None, program: Mapping[str, Any]) -> dict[str, int]:
    reserve = _is_reserve(round_number)
    return {kind: max(0, submission_cap(program, kind, reserve=reserve) - len(submissions(env, round_number, kind)))
            for kind in KINDS}


# ---------------------------------------------------------------------------
# Submit


def _grammar_for(env: RoundsEnv, round_number: int | None):
    """Context manager yielding ``(grammar, grammar_sha, label)`` used for novelty."""

    from contextlib import contextmanager

    @contextmanager
    def frozen(n: int):
        with state.library_grammar(env, n) as (grammar, sha):
            yield grammar, sha, round_label(n)

    if round_number is not None:
        return frozen(round_number)
    latest = state.latest_frozen_round(env)
    if latest is None:
        raise RoundsError(_RESERVE_NEEDS_ROUND_ONE)
    return frozen(latest)


_RESERVE_NEEDS_ROUND_ONE = ("freeze the round_01 library before reserve submissions (library freeze --round 1); "
                            "the reserve's novelty is scored under the latest frozen library")


def submit(env: RoundsEnv, round_number: int | None, *, kind: str, tag: str, file: str | Path,
           plugins: str | Path | None = None, log: SealedLog | None = None) -> dict[str, Any]:
    """Validate, check novelty, and (if accepted) seal one held-out spec. See the module docstring."""

    import causal_programs as cp

    log = log or SealedLog(sealed=True)
    program, _ = load_program(env.program_path)
    reserve = _is_reserve(round_number)
    if kind not in KINDS:
        raise RoundsError(f"kind must be one of {KINDS}")
    if tag not in program["tag_vocabulary"]:
        raise RoundsError(f"tag {tag!r} is not in the program's tag vocabulary")
    if not reserve:
        state.frozen_library(env, round_number)
    elif state.last_event(env, "library_frozen", 1) is None:
        raise RoundsError(_RESERVE_NEEDS_ROUND_ONE)
    if _closed(env, round_number):
        raise RoundsError("submissions are closed")
    source = Path(file)
    if not source.is_file():
        raise RoundsError(f"no spec file {source}")
    try:
        spec = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RoundsError(f"the spec is not JSON: {exc}") from None
    if not isinstance(spec, Mapping) or spec.get("kind") != kind:
        raise RoundsError(f"the spec's kind is not {kind!r}")
    plugin_source = None if plugins is None else Path(plugins)
    if plugin_source is not None and not plugin_source.is_dir():
        raise RoundsError(f"no plugin directory {plugin_source}")
    schema = documented_schema(env) if kind == "record" else None
    observed = documented_union(env, schema) if schema is not None else None
    column_levels = documented_levels(schema) if schema is not None else None
    left = remaining(env, round_number, program)[kind]
    with state.plugins_loaded([plugin_source] if plugin_source else []) as plugin_ops:
        try:
            cp.validate(spec, observed_columns=observed)
            canonical = cp.canonicalize(spec)
        except cp.ProgramError as exc:
            raise RoundsError(f"invalid spec: {exc}") from None
        if canonical["cell"] != PRIMARY_CELL:
            raise RoundsError(f"invalid spec: the prior rounds take primary-cell programs only, not cell "
                              f"{canonical['cell']!r} (this submission is not counted)")
        if kind == "record":
            names = {(r if isinstance(r, str) else r["name"]) for r in canonical["requires"]}
            missing = sorted(names - observed)
            if missing:
                raise RoundsError(f"requires names undocumented columns {missing}")
            categoricals = documented_categoricals(schema)
            reads = level_reads(canonical)
            not_categorical = sorted({name for name, _ in reads if name not in categoricals})
            if not_categorical:
                raise RoundsError(f"invalid spec: level reads of {not_categorical}, which are not documented "
                                  "categorical columns; read binary, ordinal, count, and continuous columns by value")
            beyond = sorted({name for name, level in reads if level >= categoricals[name]})
            if beyond:
                raise RoundsError(f"invalid spec: level reads at or above the documented level count of {beyond}")
            by_value = sorted(value_reads(canonical) & set(categoricals))
            if by_value:
                raise RoundsError(f"invalid spec: the categorical columns {by_value} are read by value; read one "
                                  'level with {"op": "col", "name": ..., "level": k}')
            covering = record_types_covering(schema, names, _submission_arms(program, reserve))
            lacking = sorted(arm for arm, n in covering.items() if n == 0)
            if lacking:
                raise RoundsError(f"no record type of the {', '.join(lacking)} arm documents every required column "
                                  "together, so the program could never be drawn (this submission is not counted)")
        sha = cp.program_sha256(spec)
        p = feature_count(canonical)
        slots = open_slots(env, round_number, program)
        targets = _targets(program, reserve)
        slot = kind if kind == "record" else ("tabular_small" if p <= int(targets["small_p_max"]) else "tabular_large")
        if slots[slot] <= 0:
            raise RoundsError(f"no open {slot} slots (this submission is not counted)")
        if left <= 0:
            raise RoundsError(f"the {kind} submission cap is reached")
        with _grammar_for(env, round_number) as (grammar, grammar_sha, grammar_label):
            scope = None if reserve else round_number
            limits, novelty_sha = state.thresholds(env, scope, grammar, grammar_sha, program)
            from . import unified
            if isinstance(grammar, unified.UnifiedPrior):
                result = unified.score(spec, limits, kind, p)
                axis = "full" if kind == "tabular" else "mechanism"
                threshold = float(limits[axis][f"p{float(program['novelty']['dl_quantile']):g}"])
            elif kind == "tabular":
                result = cp.description_length(spec, grammar)
                threshold = float(limits["full"][f"p{float(program['novelty']['dl_quantile']):g}"])
            else:
                result = cp.mechanism_description_length(pruned_record_program(spec), grammar,
                                                         column_levels=column_levels)
                threshold = float(limits["mechanism"][f"p{float(program['novelty']['dl_quantile']):g}"])
            named = {m.sha256 for m in getattr(grammar, "macros", ()) if m.sha256}
        known = state.known_spec_hashes(env)
        if sha in named or sha in known:
            accepted, reason = False, "duplicate"
        elif result.out_of_support:
            accepted = bool(program["novelty"]["accept_out_of_support"][kind])
            reason = "out_of_support" if accepted else "out_of_support_refused"
        elif float(result.bits) >= threshold:
            accepted, reason = True, "description_length"
        else:
            accepted, reason = False, "low_description_length"
        bucket = state.dl_bucket(result, limits, kind, program)
        record = {
            "schema_version": state.SPEC_RECORD_SCHEMA,
            "spec_sha256": sha,
            "kind": kind,
            "tag": tag,
            "dl_bucket": bucket,
            "p": p,
            "p_bucket": p_bucket(p, program),
            "plugins": bool(plugin_ops),
            "plugin_ops": sorted(plugin_ops),
            "grammar": grammar_label,
            "submitted": state.now(),
            "spec": spec,
        }
        if accepted:
            if plugin_source is not None and plugin_ops:
                state.copy_tree(plugin_source, state.plugin_dir(env, round_number, sha))
            state.write_spec_record(env, round_number, "pool", record)
    entry = state.log_event(
        env, SUBMIT_EVENT[reserve], round_number, kind=kind, spec_sha256=sha, accepted=accepted, reason=reason,
        dl_bucket=bucket, p_bucket=record["p_bucket"], tag=tag, grammar=grammar_label,
        grammar_sha256=grammar_sha, novelty_sha256=novelty_sha, index=len(submissions(env, round_number, kind)) + 1,
    )
    if accepted:
        source.unlink()
        if plugin_source is not None and plugin_ops:
            for path in plugin_source.glob("*.py"):
                path.unlink()
    left -= 1
    shown = "out_of_support" if result.out_of_support else f"bits={float(result.bits):.1f}"
    print(f"submission {'accepted' if accepted else 'rejected'} spec_sha256={sha[:16]} {shown} remaining={left}",
          flush=True)
    return {"accepted": accepted, "reason": reason, "spec_sha256": sha, "dl_bucket": bucket, "remaining": left,
            "bits": None if result.out_of_support else float(result.bits), "entry": entry}


def print_remaining(env: RoundsEnv, round_number: int | None, log: SealedLog) -> dict[str, int]:
    program, _ = load_program(env.program_path)
    left = remaining(env, round_number, program)
    slots = open_slots(env, round_number, program)
    log.emit("remaining", scope=str(state.scope_key(round_number)),
             **{f"{k}_submissions": v for k, v in left.items()},
             **{f"{k}_slots": v for k, v in slots.items()})
    return left


# ---------------------------------------------------------------------------
# Close


def assign_splits(pool: list[dict[str, Any]], secret: str, round_number: int, frac_val: float,
                  small_max: int) -> dict[str, list[str]]:
    """Val and test spec hashes: within each stratum (kind, and small versus larger P for
    tabular specs), the specs sorted by keyed SHA-256 with the sealed entropy, the first
    ``round(frac_val * n)`` to val."""

    strata: dict[tuple[str, bool], list[dict[str, Any]]] = {}
    for record in pool:
        is_small = record["kind"] == "tabular" and int(record["p"]) <= small_max
        strata.setdefault((record["kind"], is_small), []).append(record)
    assignment: dict[str, list[str]] = {"val": [], "test": []}
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda r: state.keyed_hash(secret, "split", round_number, r["spec_sha256"]))
        n_val = math.floor(len(members) * frac_val + 0.5)
        for i, record in enumerate(members):
            assignment["val" if i < n_val else "test"].append(record["spec_sha256"])
    return assignment


def close(env: RoundsEnv, round_number: int | None, log: SealedLog, *, allow_short: bool = False) -> dict[str, Any]:
    program, _ = load_program(env.program_path)
    reserve = _is_reserve(round_number)
    if _closed(env, round_number):
        raise RoundsError("already closed")
    pool = state.spec_records(env, round_number, "pool")
    targets = _targets(program, reserve)
    small_max = int(targets["small_p_max"])
    counts = {"tabular": sum(r["kind"] == "tabular" for r in pool), "record": sum(r["kind"] == "record" for r in pool)}
    small = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) <= small_max)
    short = (counts["tabular"] < int(targets["tabular"]) or counts["record"] < int(targets["record"])
             or small < int(targets["tabular_small_p_min"]))
    if short and not allow_short:
        raise RoundsError(f"the pool is below its targets (tabular={counts['tabular']} small_p={small} "
                          f"record={counts['record']}); close with --allow-short to proceed")
    if not pool:
        raise RoundsError("the pool is empty")
    secret = state.entropy(env)
    assignment: dict[str, list[str]] = {}
    if reserve:
        for record in pool:
            state.move_spec(env, None, record["spec_sha256"], "pool", "closed")
        assignment["closed"] = sorted(r["spec_sha256"] for r in pool)
        split_counts = {"closed": counts}
    else:
        assignment = assign_splits(pool, secret, int(round_number), float(program["splits"]["val"]), small_max)
        kinds = {r["spec_sha256"]: r["kind"] for r in pool}
        for split, shas in assignment.items():
            for sha in shas:
                state.move_spec(env, round_number, sha, "pool", split)
        split_counts = {split: {k: sum(kinds[s] == k for s in shas) for k in KINDS}
                        for split, shas in assignment.items()}
    digest = sha256_bytes(json.dumps({k: sorted(v) for k, v in assignment.items()}, sort_keys=True).encode())
    flat = {f"{split}_{kind}": n for split, per in split_counts.items() for kind, n in per.items()}
    state.log_event(env, CLOSE_EVENT[reserve], round_number, counts=split_counts, assignment_sha256=digest,
                    short=bool(short))
    log.emit("closed", scope=str(state.scope_key(round_number)), assignment_sha256=digest, **flat)
    return {"counts": split_counts, "assignment_sha256": digest}


# ---------------------------------------------------------------------------
# Generate


def split_stage(round_number: int | None, split: str) -> str:
    return "closed" if round_number is None else split


def _scored(env: RoundsEnv, round_number: int | None, split: str) -> bool:
    if split == RESERVE:
        return bool(state.events(env, "reserve_sealed"))
    event = "val_scored" if split == "val" else "test_sealed"
    return state.last_event(env, event, round_number) is not None


def _bench_summary(result: Any) -> dict[str, int]:
    """Integer totals of ``add-draws``'s summary line (its last JSON line)."""

    lines = [line for line in str(getattr(result, "stdout", "") or "").splitlines() if line.strip()]
    try:
        summary = json.loads(lines[-1]) if lines else {}
    except json.JSONDecodeError:
        return {}
    keys = ("draws_added", "draws_present", "draws_degenerate", "cohorts_added", "programs_unused",
            "programs_degenerate", "corpora")
    return {f"heldout_{k}": int(summary[k]) for k in keys
            if isinstance(summary, Mapping) and isinstance(summary.get(k), int) and not isinstance(summary[k], bool)}


def generate(env: RoundsEnv, round_number: int | None, split: str, log: SealedLog, *,
             parts: tuple[str, ...] = PARTS) -> dict[str, Any]:
    """Tabular cohorts and heldout_bench program draws for one split (or the reserve).

    ``parts`` selects the tabular cohorts, the heldout_bench draws, or both; each part is
    generated once, so the heldout part can follow when its corpora are rendered. The heldout
    part runs again while a program had no compatible corpus or the coverage record is
    missing, stale, or does not account for the draws on the arm (:func:`coverage_stale`),
    until the split is scored (val), pinned by a pre-registration (test, reserve), or sealed."""

    from oci.rounds.tabular import generate_tabular

    program, _ = load_program(env.program_path)
    reserve = _is_reserve(round_number)
    if reserve:
        split = RESERVE
    elif split not in ("val", "test"):
        raise RoundsError("split must be val or test")
    if not set(parts) <= set(PARTS) or not parts:
        raise RoundsError(f"parts must be among {PARTS}")
    if not _closed(env, round_number):
        raise RoundsError("close the submissions first")
    previous = [e for e in state.events(env, GENERATE_EVENT[reserve], round_number) if e.get("split") == split]
    done = {part for e in previous for part in e.get("parts", PARTS)}
    retry = ({"heldout"} if "heldout" in parts and "heldout" in done
             and (_programs_uncovered(previous) or coverage_stale(env, round_number, split)) else set())
    todo = tuple(part for part in PARTS if part in parts and (part not in done or part in retry))
    if not todo:
        raise RoundsError(f"the {split} split is already generated ({', '.join(sorted(done & set(parts)))})")
    if previous and _scored(env, round_number, split):
        raise RoundsError(f"the {split} split is already scored; its cohorts are fixed")
    if retry and _pinned(env, round_number, split):
        raise RoundsError(f"the {split} split is pinned by a pre-registration; its program draws are fixed")
    if not reserve and split == "test" and int(round_number) > 1 and "heldout" in todo:
        _require_previous_sealed(env, int(round_number) - 1)
    records = state.spec_records(env, round_number, split_stage(round_number, split))
    secret = state.entropy(env)
    tabular_records = [r for r in records if r["kind"] == "tabular"]
    record_kind_records = [r for r in records if r["kind"] == "record"]
    sealed = split != "val"
    visible = env.split_dir(round_number, split)
    if sealed:
        oracle_dir = env.sealed_round(None if reserve else round_number) / "oracle" / "tabular"
    else:
        oracle_dir = visible / "tabular_oracle"
    summary: dict[str, Any] = {"split": split, "parts": list(todo), "tabular_specs": len(tabular_records),
                               "record_specs": len(record_kind_records)}

    def plugins_for(record):
        return state.plugins_loaded(state.plugin_dirs_for(env, round_number, record))

    if tabular_records and "tabular" in todo:
        result = generate_tabular(
            tabular_records, input_dir=visible / "tabular", oracle_dir=oracle_dir, entropy=secret,
            round_number=0 if reserve else int(round_number), split=split,
            draws=int(program["draws_per_spec"]), settings=program["tabular"], sealed=sealed,
            load_plugins=plugins_for,
        )
        summary.update(tabular_draws=result["draws"], tabular_cohorts=result["cohorts"],
                       tabular_skipped=result["skipped_cohorts"], tabular_manifest_sha256=result["manifest_sha256"])
    pools = program["corpus_pools"]
    arm = pools[RESERVE if reserve else split]["arm"]
    if record_kind_records and "heldout" in todo:
        prefix = RESERVE_PREFIX if reserve else draw_prefix(round_number)
        scope_dir = env.sealed_round(None if reserve else round_number)
        staging = scope_dir / "staging" / split
        plugin_staging = scope_dir / "staging" / f"{split}_plugins"
        for directory in (staging, plugin_staging):
            if directory.exists():
                shutil.rmtree(directory)
        staging.mkdir(parents=True)
        for record in record_kind_records:
            spec = copy.deepcopy(record["spec"])
            # ``meta`` is outside the canonical form; heldout_bench copies its tag into the draw metadata.
            spec["meta"] = {**(spec.get("meta") if isinstance(spec.get("meta"), Mapping) else {}), "tag": record["tag"]}
            (staging / f"{record['spec_sha256']}.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
            for directory in state.plugin_dirs_for(env, round_number, record):
                _merge_plugins(directory, plugin_staging)
        args = ["add-draws", "--arm", arm, "--specs", str(staging), "--prefix", prefix,
                "--draws-per-spec", str(int(program["draws_per_spec"])), "--input-root", str(env.heldout_root),
                "--coverage", str(coverage_path(env, round_number, split))]
        if arm not in VISIBLE_ARMS:
            args += ["--sealed-root", str(env.require_sealed_root())]
        if plugin_staging.is_dir():
            args += ["--plugins", str(plugin_staging)]
        result = env.heldout_bench(args, env.repo_root)
        if getattr(result, "returncode", 1) != 0:
            raise RoundsError(f"heldout_bench add-draws failed (exit {getattr(result, 'returncode', None)}); "
                              f"generate the tabular part alone with --part tabular until the {arm} corpora "
                              "are rendered")
        summary.update(heldout_arm=arm, heldout_prefix=prefix, **_bench_summary(result))
    manifests = {}
    for name in sorted({arm, *(pools[RESERVE]["standard_arms"] if reserve else [])}):
        path = env.heldout_root / name / "manifest.json"
        if path.is_file():
            manifests[name] = sha256_bytes(path.read_bytes())
    summary["heldout_manifest_sha256"] = manifests
    state.log_event(env, GENERATE_EVENT[reserve], round_number, **summary)
    flat = {k: (",".join(v) if isinstance(v, list) else v) for k, v in summary.items() if not isinstance(v, Mapping)}
    log.emit("generated", scope=str(state.scope_key(round_number)), **flat,
             **{f"manifest_{k}": v for k, v in manifests.items()})
    report = split_completeness(env, round_number, split)
    log.emit("completeness", scope=str(state.scope_key(round_number)), split=split, complete=report["complete"],
             **report["counts"])
    for problem in report["problems"]:
        print(f"incomplete: {problem}", flush=True)
    summary["complete"] = report["complete"]
    return summary


def _programs_uncovered(previous: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the split's last heldout generation left a program without a compatible corpus."""

    heldout_runs = [e for e in previous if "heldout" in e.get("parts", PARTS)]
    return bool(heldout_runs) and int(heldout_runs[-1].get("heldout_programs_unused") or 0) > 0


def _pinned(env: RoundsEnv, round_number: int | None, split: str) -> bool:
    """Whether a pre-registration pins the split's inputs (a round's test split, or the reserve)."""

    if split == RESERVE:
        return any(e.get("reserve") for e in state.events(env, "prereg_written"))
    return split == "test" and state.last_event(env, "prereg_written", round_number) is not None


def coverage_path(env: RoundsEnv, round_number: int | None, split: str) -> Path:
    """The per-program coverage record ``add-draws`` writes for a split (under the sealed root)."""

    return env.sealed_round(round_number) / "coverage" / f"{split}.json"


def completeness_path(env: RoundsEnv, round_number: int | None, split: str) -> Path:
    """The completeness diagnostics of a split, with spec hashes (under the sealed root)."""

    return env.sealed_round(round_number) / "completeness" / f"{split}.json"


def _tabular_completeness(env: RoundsEnv, round_number: int | None, split: str, specs: Mapping[str, Any],
                          generated: set[str], events: Sequence[Mapping[str, Any]], program: Mapping[str, Any],
                          problems: list[str], counts: dict[str, int], diagnostics: dict[str, Any]) -> None:
    path = env.split_dir(round_number, split) / "tabular" / "manifest.json"
    if not specs:
        if path.is_file():
            problems.append("tabular cohorts exist for a split with no tabular specs")
        return
    if "tabular" not in generated:
        problems.append(f"the tabular part is not generated ({len(specs)} tabular specs)")
        return
    if not path.is_file():
        problems.append("the tabular part was generated but its manifest is missing")
        return
    data = path.read_bytes()
    recorded = [e.get("tabular_manifest_sha256") for e in events if e.get("tabular_manifest_sha256")]
    if not recorded or recorded[-1] != sha256_bytes(data):
        problems.append("the tabular manifest differs from the one its generation recorded")
    manifest = json.loads(data.decode("utf-8"))
    draws = list(manifest.get("draws", []))
    per_spec = Counter(str(d["spec_sha256"]) for d in draws)
    cohorts = Counter()
    for d in draws:
        cohorts[str(d["spec_sha256"])] += len(d.get("cohorts", []))
    expected_draws = int(program["draws_per_spec"])
    grid = len(program["tabular"]["n_ctx_grid"])
    missing = sorted(sha for sha in specs if per_spec.get(sha, 0) == 0)
    wrong = sorted(sha for sha in specs if 0 < per_spec.get(sha, 0) != expected_draws)
    extra = sorted(sha for sha in per_spec if sha not in specs)
    empty = sorted(sha for sha in specs if per_spec.get(sha, 0) and cohorts.get(sha, 0) == 0)
    skipped = sum(grid - len(d.get("cohorts", [])) for d in draws)
    if missing:
        problems.append(f"{len(missing)} tabular specs have no draws in the manifest")
    if wrong:
        problems.append(f"{len(wrong)} tabular specs do not have {expected_draws} draws")
    if extra:
        problems.append(f"the tabular manifest holds draws of {len(extra)} specs not assigned to the split")
    if skipped != int(manifest.get("skipped_cohorts", -1)):
        problems.append("the tabular manifest's skipped contexts do not add up")
    counts.update(tabular_draws=len(draws), tabular_cohorts=sum(cohorts.values()), tabular_contexts_skipped=skipped,
                  tabular_specs_without_cohorts=len(empty))
    diagnostics.update(tabular_missing=missing, tabular_wrong_draws=wrong, tabular_unassigned=extra,
                       tabular_without_cohorts=empty)


def _heldout_completeness(env: RoundsEnv, round_number: int | None, split: str, specs: Mapping[str, Any],
                          generated: set[str], program: Mapping[str, Any], problems: list[str],
                          counts: dict[str, int], diagnostics: dict[str, Any]) -> None:
    from oci.evaluation.heldout_data import HeldoutInputReader

    reserve = split == RESERVE
    pools = program["corpus_pools"]
    arm = pools[RESERVE if reserve else split]["arm"]
    prefix = RESERVE_PREFIX if reserve else draw_prefix(round_number)
    allow = split != "val"
    if specs:
        manifest = env.heldout_root / arm / "manifest.json"
        if "heldout" not in generated:
            problems.append(f"the heldout part is not generated ({len(specs)} record specs)")
        elif not manifest.is_file():
            problems.append(f"the heldout part was generated but the {arm} arm has no manifest")
        else:
            reader = HeldoutInputReader(env.heldout_root, [arm], allow_sealed=allow, include_prefixes=(prefix,),
                                        include_standard=False)
            cohorts = reader.cohorts()
            drawn: dict[str, set[str]] = {}
            for c in cohorts:
                drawn.setdefault(c.dgp[len(prefix):len(prefix) + 12], set()).add(c.dgp_key)
            per_program, stale = _coverage_programs(env, round_number, split, arm, prefix, manifest, program,
                                                    problems)
            per_spec = int(program["draws_per_spec"])
            category: dict[str, list[str]] = {"covered": [], "degenerate": [], "incompatible": [], "missing": [],
                                              "inconsistent": []}
            for sha in sorted(specs):
                stats = per_program.get(sha)
                if not isinstance(stats, Mapping):
                    category["missing"].append(sha)
                    continue
                compatible = _count(stats, "compatible_corpora")
                usable = _count(stats, "draws_added") + _count(stats, "draws_present")
                if (usable + _count(stats, "draws_degenerate") != compatible * per_spec
                        or len(drawn.get(sha[:12], ())) != usable):
                    category["inconsistent"].append(sha)
                elif not compatible:
                    category["incompatible"].append(sha)
                elif not usable:
                    category["degenerate"].append(sha)
                else:
                    category["covered"].append(sha)
            unassigned = sorted(short for short in drawn if short not in {sha[:12] for sha in specs})
            if category["incompatible"]:
                problems.append(f"{len(category['incompatible'])} record specs had no compatible {arm} corpus "
                                "(render the missing corpora and generate --part heldout again)")
            if category["missing"] and not stale:
                problems.append(f"{len(category['missing'])} record specs are not in the program coverage record "
                                f"of the {arm} arm")
            if category["inconsistent"]:
                problems.append(f"{len(category['inconsistent'])} record specs' program draws on the {arm} arm do "
                                f"not add up to their coverage record ({per_spec} draws per compatible corpus, each "
                                "added, present, or degenerate); generate --part heldout again")
            if unassigned:
                problems.append(f"the {arm} arm holds {prefix} program draws of {len(unassigned)} programs not "
                                "assigned to the split")
            counts.update({f"record_specs_{k}": len(v) for k, v in category.items()})
            counts["record_coverage_stale"] = int(stale)
            counts.update(program_cohorts=len(cohorts), program_draws=len({c.dgp_key for c in cohorts}))
            diagnostics.update({f"record_{k}": v for k, v in category.items()}, record_unassigned_prefixes=unassigned)
    standard = tuple(pools[RESERVE]["standard_arms"]) if reserve else ()
    for name in standard:
        if not (env.heldout_root / name / "manifest.json").is_file():
            problems.append(f"the reserve's standard arm {name} has no manifest")
            continue
        n = len(HeldoutInputReader(env.heldout_root, [name], allow_sealed=allow).cohorts())
        counts[f"standard_cohorts_{name}"] = n
        if not n:
            problems.append(f"the reserve's standard arm {name} has no designed cohorts")


def _count(stats: Mapping[str, Any], key: str) -> int:
    value = stats.get(key, 0)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else -1


def _coverage_programs(env: RoundsEnv, round_number: int | None, split: str, arm: str, prefix: str,
                       manifest: Path, program: Mapping[str, Any], problems: list[str]
                       ) -> tuple[dict[str, Any], bool]:
    """The coverage record's per-program counts, and whether the record is missing or stale: it must
    be ``add-draws``'s record for this arm, prefix, and ``draws_per_spec``, over as many corpora as the
    arm's manifest lists as finished (a corpus rendered after the record is not covered)."""

    path = coverage_path(env, round_number, split)
    if not path.is_file():
        problems.append(f"the program coverage record of the {arm} arm is missing (generate --part heldout again)")
        return {}, True
    try:
        coverage = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        coverage = None
    if not isinstance(coverage, Mapping) or coverage.get("schema") != COVERAGE_SCHEMA:
        problems.append("the program coverage record has an unexpected schema")
        return {}, True
    finished = json.loads(manifest.read_text(encoding="utf-8")).get("corpora")
    expected = {"arm": arm, "prefix": prefix, "draws_per_spec": int(program["draws_per_spec"]),
                "corpora": len(finished) if isinstance(finished, list) else None}
    differs = [key for key, value in expected.items() if coverage.get(key) != value]
    if differs:
        problems.append(f"the program coverage record does not match the {arm} arm's {', '.join(differs)} "
                        "(a corpus rendered or a generation interrupted after it; generate --part heldout again)")
        return {}, True
    programs = coverage.get("programs")
    return (dict(programs) if isinstance(programs, Mapping) else {}), False


def coverage_stale(env: RoundsEnv, round_number: int | None, split: str) -> bool:
    """Whether the split's record-program draws need another ``add-draws`` run: a missing or stale
    coverage record, or a program whose draws do not add up to it."""

    counts = split_completeness(env, round_number, split)["counts"]
    return bool(counts.get("record_coverage_stale") or counts.get("record_specs_inconsistent"))


def split_completeness(env: RoundsEnv, round_number: int | None, split: str) -> dict[str, Any]:
    """Whether a split's generated cohorts account for every spec assigned to it.

    Expected parts come from the assigned specs (tabular specs: the tabular part; record
    specs: the heldout part) and, for the reserve, the configured standard arms (their
    designed draws never stand in for a record program). Tabular: the manifest must match
    its generation record and list ``draws_per_spec`` draws of every assigned spec and no
    other spec; contexts skipped under the pre-specified rule are counted
    (``tabular_contexts_skipped``), and a spec with no usable context in any draw is
    counted (``tabular_specs_without_cohorts``) without blocking. Record programs: the
    coverage record ``add-draws`` wrote must exist and name the split's arm, prefix, and
    ``draws_per_spec`` and as many corpora as the arm's manifest lists as finished
    (``record_coverage_stale`` otherwise); each spec is ``covered`` (program draws under the
    split's prefix), ``degenerate`` (compatible corpora but no usable draw),
    ``incompatible`` (no compatible corpus), ``missing`` (not in the coverage record), or
    ``inconsistent`` (its added, present, and degenerate draws do not make
    ``draws_per_spec`` per compatible corpus, or the draws on the arm are not its added and
    present ones); a stale record and the last three categories block, as do draws of
    unassigned programs. Writes the diagnostics, with
    spec hashes, to :func:`completeness_path` under the sealed root and returns
    ``{"split", "complete", "expected_parts", "generated_parts", "counts", "problems"}``;
    counts are integers and problems name counts only.
    """

    program, _ = load_program(env.program_path)
    reserve = _is_reserve(round_number)
    if reserve:
        split = RESERVE
    elif split not in ("val", "test"):
        raise RoundsError("split must be val or test")
    records = state.spec_records(env, round_number, split_stage(round_number, split))
    tabular = {r["spec_sha256"]: r for r in records if r["kind"] == "tabular"}
    record_specs = {r["spec_sha256"]: r for r in records if r["kind"] == "record"}
    events = [e for e in state.events(env, GENERATE_EVENT[reserve], round_number) if e.get("split") == split]
    generated = {part for e in events for part in e.get("parts", PARTS)}
    expected = [part for part, specs in (("tabular", tabular), ("heldout", record_specs)) if specs]
    if reserve and program["corpus_pools"][RESERVE]["standard_arms"] and "heldout" not in expected:
        expected.append("heldout")
    problems: list[str] = []
    counts: dict[str, int] = {"tabular_specs": len(tabular), "record_specs": len(record_specs)}
    diagnostics: dict[str, Any] = {}
    if not records and not expected:
        problems.append("no specs are assigned to the split")
    _tabular_completeness(env, round_number, split, tabular, generated, events, program, problems, counts,
                          diagnostics)
    _heldout_completeness(env, round_number, split, record_specs, generated, program, problems, counts, diagnostics)
    report = {"schema": COMPLETENESS_SCHEMA, "split": split, "complete": not problems, "expected_parts": expected,
              "generated_parts": sorted(generated), "counts": counts, "problems": problems}
    path = completeness_path(env, round_number, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**report, "diagnostics": diagnostics}, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    return report


def require_complete(env: RoundsEnv, round_number: int | None, split: str, log: SealedLog | None = None
                     ) -> dict[str, Any]:
    """:func:`split_completeness`, refusing an incomplete split (counts only on the console)."""

    report = split_completeness(env, round_number, split)
    if log is not None:
        log.emit("completeness", scope=str(state.scope_key(round_number)), split=report["split"],
                 complete=report["complete"], **report["counts"])
    if not report["complete"]:
        raise RoundsError(f"the {report['split']} split is incomplete: " + "; ".join(report["problems"]))
    return report


# ---------------------------------------------------------------------------
# Reset


def reset(env: RoundsEnv, round_number: int | None, log: SealedLog, *, confirm: bool = False) -> dict[str, Any]:
    """Discard a round's (or the reserve's) held-out pool so it can be authored again.

    Moves the scope's sealed ``specs/``, ``plugins/``, ``oracle/``, ``staging/``, ``coverage/``, and
    ``completeness/`` and its
    visible split directories to ``discarded/reset_KK/`` under the scope's sealed directory,
    keeps the novelty thresholds and the entropy, and logs ``heldout_reset`` /
    ``reserve_reset``; :func:`oci.rounds.state.events` then ignores the scope's earlier
    submissions, close, and generation, so the cap and targets start again. Refused without
    ``confirm``, once a split of the scope is scored, sealed, pre-registered, or folded (for
    the reserve: once any pre-registration or reserve run exists), and once the heldout part
    is generated (its draws are in the heldout_bench arms)."""

    reserve = _is_reserve(round_number)
    if not confirm:
        raise RoundsError("a reset discards every spec of the pool; pass --confirm-reset")
    if reserve:
        blockers = [event for event in ("prereg_written", "reserve_sealed", "reserve_unsealed")
                    if state.events(env, event)]
    else:
        blockers = [event for event in ("val_scored", "prereg_written", "test_sealed", "reserve_sealed", "folded")
                    if state.last_event(env, event, round_number) is not None]
    if blockers:
        raise RoundsError(f"the pool can no longer be reset ({', '.join(blockers)})")
    generated = state.events(env, GENERATE_EVENT[reserve], round_number)
    if any("heldout" in e.get("parts", PARTS) for e in generated):
        raise RoundsError("the heldout part is generated; its program draws cannot be discarded")
    n_submissions = sum(len(submissions(env, round_number, kind)) for kind in KINDS)
    closed = _closed(env, round_number)
    if not n_submissions and not closed:
        raise RoundsError("nothing to reset")
    label = f"reset_{len(state.events(env, RESET_EVENT[reserve], round_number)) + 1:02d}"
    scope_dir = env.sealed_round(round_number)
    target = scope_dir / "discarded" / label
    if target.exists():
        raise RoundsError(f"{label} already exists in the sealed scope")
    target.mkdir(parents=True)
    n_specs = sum(1 for _ in (scope_dir / "specs").glob("*/*.json")) if (scope_dir / "specs").is_dir() else 0
    moved = []
    for name in ("specs", "plugins", "oracle", "staging", "coverage", "completeness"):
        if (scope_dir / name).exists():
            shutil.move(str(scope_dir / name), str(target / name))
            moved.append(name)
    for split in ([RESERVE] if reserve else ["val", "test"]):
        source = env.split_dir(round_number, split)
        if source.exists():
            (target / "visible").mkdir(exist_ok=True)
            shutil.move(str(source), str(target / "visible" / split))
            moved.append(f"visible_{split}")
    entry = state.log_event(env, RESET_EVENT[reserve], round_number, discarded=label, specs=n_specs,
                            submissions=n_submissions, closed=bool(closed), generated=len(generated), moved=moved)
    log.emit("reset", scope=str(state.scope_key(round_number)), discarded=label, specs=n_specs,
             submissions=n_submissions, closed=bool(closed), generated=len(generated))
    return entry


def _merge_plugins(source: Path, target: Path) -> None:
    """Copy a spec's plugin modules into the directory handed to heldout_bench (same-named
    modules must be identical)."""

    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(source).glob("*.py")):
        dest = target / path.name
        if dest.exists() and dest.read_bytes() != path.read_bytes():
            raise RoundsError(f"two specs ship different plugin modules named {path.name}")
        shutil.copy2(path, dest)


def _require_previous_sealed(env: RoundsEnv, previous: int) -> None:
    """Round N's test draws re-finalize the arm manifests that round N-1's sealed runs pin."""

    if state.last_event(env, "prereg_written", previous) is None:
        return
    if state.last_event(env, "test_sealed", previous) is None:
        raise RoundsError(f"seal {round_label(previous)}'s test split before generating this round's test split")
    pinned_reserve = state.last_event(env, "prereg_written", previous).get("reserve")
    if pinned_reserve and state.last_event(env, "reserve_sealed", previous) is None:
        raise RoundsError(f"seal {round_label(previous)}'s reserve run before generating this round's test split")


def count_split(env: RoundsEnv, round_number: int | None, split: str) -> dict[str, int]:
    records = state.spec_records(env, round_number, split_stage(round_number, split))
    return {kind: sum(r["kind"] == kind for r in records) for kind in KINDS}


def spec_index(env: RoundsEnv) -> dict[str, dict[str, Any]]:
    """Spec hash -> tag, DL bucket, P bucket, kind (from accepted submissions in the ledger)."""

    out: dict[str, dict[str, Any]] = {}
    for event in ("heldout_submitted", "reserve_submitted"):
        for entry in state.events(env, event):
            if entry.get("accepted"):
                out[entry["spec_sha256"]] = {"tag": entry.get("tag"), "dl_bucket": entry.get("dl_bucket"),
                                             "p_bucket": entry.get("p_bucket"), "kind": entry.get("kind")}
    return out


__all__ = [
    "assign_splits",
    "close",
    "count_split",
    "documented_categoricals",
    "documented_levels",
    "documented_schema",
    "documented_union",
    "feature_count",
    "generate",
    "level_reads",
    "open_slots",
    "print_remaining",
    "pruned_record_program",
    "remaining",
    "record_types_covering",
    "require_complete",
    "reset",
    "spec_index",
    "split_completeness",
    "submissions",
    "submit",
    "value_reads",
]
