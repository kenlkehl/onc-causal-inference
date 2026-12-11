"""Held-out spec submission, closing, and generation for a round or the reserve.

Submission (:func:`submit`), for a round whose library is frozen (the reserve uses the
latest frozen library, or ``causal_programs``' default grammar before any freeze):

1. the spec must be a valid ``causal_program_v1`` of the requested kind with a tag from
   the program's vocabulary; a table program may require only documented world-table
   columns (``python -m heldout_bench.cli schema --json``, the union over generators);
2. open slots: at most ``targets.tabular`` tabular specs, of which at least
   ``targets.tabular_small_p_min`` have ``P <= targets.small_p_max``, and
   ``targets.table`` table specs (a submission with no open slot is refused without
   being counted);
3. the cap: at most ``submission_cap_multiplier`` times the target submissions per kind;
4. novelty: a spec whose canonical hash equals a named library program, a burned spec,
   or any other round's or the reserve's spec is rejected; a tabular spec is accepted
   when it is out of support under the frozen grammar or its description length is at
   least the grammar's ``novelty.dl_quantile`` percentile; a table spec when its
   mechanism description length (``requires`` pruned to the columns its expressions
   read) is at least the mechanism percentile (out of support only when
   ``novelty.accept_out_of_support.table`` is set);
5. an accepted spec (and its plugins) moves into the sealed pool and the source file is
   deleted; every counted submission is logged (hash, accepted, reason, DL bucket, P
   bucket, tag). The console shows only the decision, the bits (or ``out_of_support``),
   and the submissions remaining.

Closing assigns the pool to val and test by keyed SHA-256 with the sealed entropy
(stratified by kind and, for tabular specs, small versus larger P); the reserve pool is
simply closed. Generation writes the tabular cohorts (:mod:`oci.rounds.tabular`) and
hands the table specs (``meta.tag`` set to the submitted tag) to ``python -m
heldout_bench.cli add-draws`` on the split's arm, with the round's draw prefix (``r01_``,
``reserve_``); either part can run first (``parts``).
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from oci.evaluation.sealed import SealedLog
from oci.rounds import state
from oci.rounds.config import (
    KIND_LABELS,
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


# ---------------------------------------------------------------------------
# heldout_bench (by subprocess: oci never imports it)


def documented_schema(env: RoundsEnv) -> Mapping[str, Any]:
    """``heldout_bench.cli schema --json``: the documented (model-observable) world columns."""

    result = env.heldout_bench(["schema", "--json"], env.repo_root)
    if getattr(result, "returncode", 1) != 0:
        raise RoundsError("heldout_bench schema --json failed; table programs need the documented columns")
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


def level_reads(program: Mapping[str, Any]) -> list[tuple[str, int]]:
    """``(column, level)`` for every ``col`` leaf with a level in the program's expressions."""

    out: list[tuple[str, int]] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if node.get("op") == "col" and "level" in node:
                out.append((str(node["name"]), int(node["level"])))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for slot in ("treatment", "outcome", "effect"):
        walk(program.get(slot))
    return out


def referenced_columns(program: Mapping[str, Any]) -> set[str]:
    from causal_programs.expr import iter_refs

    names: set[str] = set()
    for slot in ("treatment", "outcome", "effect"):
        names.update(name for _, name in iter_refs(program[slot]))
    return names


def pruned_table_program(program: Mapping[str, Any]) -> dict[str, Any]:
    """A table program with ``requires`` cut to the columns its expressions read (padding
    ``requires`` cannot raise the mechanism description length)."""

    used = referenced_columns(program)
    out = copy.deepcopy(dict(program))
    out["requires"] = [r for r in program.get("requires", [])
                       if (r if isinstance(r, str) else r.get("name")) in used]
    return out


def feature_count(program: Mapping[str, Any]) -> int:
    """P: output columns of a tabular program, or the columns a table program reads."""

    if program.get("kind") == "table":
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
    """Open accepted-spec slots: ``table``, ``tabular_small`` (P <= small_p_max), ``tabular_large``."""

    targets = _targets(program, _is_reserve(round_number))
    pool = state.spec_records(env, round_number, "pool")
    small_max = int(targets["small_p_max"])
    n_table = sum(1 for r in pool if r["kind"] == "table")
    n_small = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) <= small_max)
    n_large = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) > small_max)
    large_cap = int(targets["tabular"]) - int(targets["tabular_small_p_min"])
    open_tabular = max(0, int(targets["tabular"]) - n_small - n_large)
    return {
        "table": max(0, int(targets["table"]) - n_table),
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

    import causal_programs as cp

    @contextmanager
    def default():
        grammar = cp.Grammar.from_json(cp.DEFAULT_GRAMMAR_PATH)
        yield grammar, cp.grammar_sha256(grammar), "causal_programs_default"

    @contextmanager
    def frozen(n: int):
        with state.library_grammar(env, n) as (grammar, sha):
            yield grammar, sha, round_label(n)

    if round_number is not None:
        return frozen(round_number)
    latest = state.latest_frozen_round(env)
    return default() if latest is None else frozen(latest)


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
    schema = documented_schema(env) if kind == "table" else None
    observed = documented_union(env, schema) if schema is not None else None
    column_levels = documented_levels(schema) if schema is not None else None
    left = remaining(env, round_number, program)[kind]
    with state.plugins_loaded([plugin_source] if plugin_source else []) as plugin_ops:
        try:
            cp.validate(spec, observed_columns=observed)
            canonical = cp.canonicalize(spec)
        except cp.ProgramError as exc:
            raise RoundsError(f"invalid spec: {exc}") from None
        if kind == "table":
            names = {(r if isinstance(r, str) else r["name"]) for r in canonical["requires"]}
            missing = sorted(names - observed)
            if missing:
                raise RoundsError(f"requires names undocumented columns {missing}")
            beyond = sorted({name for name, level in level_reads(canonical)
                             if name in column_levels and level >= column_levels[name]})
            if beyond:
                raise RoundsError(f"invalid spec: level reads at or above the documented level count of {beyond}")
        sha = cp.program_sha256(spec)
        p = feature_count(canonical)
        slots = open_slots(env, round_number, program)
        targets = _targets(program, reserve)
        slot = kind if kind == "table" else ("tabular_small" if p <= int(targets["small_p_max"]) else "tabular_large")
        if slots[slot] <= 0:
            raise RoundsError(f"no open {slot} slots (this submission is not counted)")
        if left <= 0:
            raise RoundsError(f"the {kind} submission cap is reached")
        with _grammar_for(env, round_number) as (grammar, grammar_sha, grammar_label):
            scope = None if reserve else round_number
            limits, novelty_sha = state.thresholds(env, scope, grammar, grammar_sha, program)
            if kind == "tabular":
                result = cp.description_length(spec, grammar)
                threshold = float(limits["full"][f"p{float(program['novelty']['dl_quantile']):g}"])
            else:
                result = cp.mechanism_description_length(pruned_table_program(spec), grammar,
                                                         column_levels=column_levels)
                threshold = float(limits["mechanism"][f"p{float(program['novelty']['dl_quantile']):g}"])
            named = {m.sha256 for m in grammar.macros if m.sha256}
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
             **{f"{KIND_LABELS.get(k, k)}_submissions": v for k, v in left.items()},
             **{f"{KIND_LABELS.get(k, k)}_slots": v for k, v in slots.items()})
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
    counts = {"tabular": sum(r["kind"] == "tabular" for r in pool), "table": sum(r["kind"] == "table" for r in pool)}
    small = sum(1 for r in pool if r["kind"] == "tabular" and int(r["p"]) <= small_max)
    short = (counts["tabular"] < int(targets["tabular"]) or counts["table"] < int(targets["table"])
             or small < int(targets["tabular_small_p_min"]))
    if short and not allow_short:
        raise RoundsError(f"the pool is below its targets (tabular={counts['tabular']} small_p={small} "
                          f"record={counts['table']}); close with --allow-short to proceed")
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
    keys = ("draws_added", "draws_present", "draws_degenerate", "cohorts_added", "programs_unused", "corpora")
    return {f"heldout_{k}": int(summary[k]) for k in keys
            if isinstance(summary, Mapping) and isinstance(summary.get(k), int) and not isinstance(summary[k], bool)}


def generate(env: RoundsEnv, round_number: int | None, split: str, log: SealedLog, *,
             parts: tuple[str, ...] = PARTS) -> dict[str, Any]:
    """Tabular cohorts and heldout_bench program draws for one split (or the reserve).

    ``parts`` selects the tabular cohorts, the heldout_bench draws, or both; each part is
    generated once, so the heldout part can follow when its corpora are rendered, until
    the split is scored (val), sealed (test), or a reserve run is sealed."""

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
    todo = tuple(part for part in PARTS if part in parts and part not in done)
    if not todo:
        raise RoundsError(f"the {split} split is already generated ({', '.join(sorted(done & set(parts)))})")
    if previous and _scored(env, round_number, split):
        raise RoundsError(f"the {split} split is already scored; its cohorts are fixed")
    if not reserve and split == "test" and int(round_number) > 1 and "heldout" in todo:
        _require_previous_sealed(env, int(round_number) - 1)
    records = state.spec_records(env, round_number, split_stage(round_number, split))
    secret = state.entropy(env)
    tabular_records = [r for r in records if r["kind"] == "tabular"]
    table_records = [r for r in records if r["kind"] == "table"]
    sealed = split != "val"
    visible = env.split_dir(round_number, split)
    if sealed:
        oracle_dir = env.sealed_round(None if reserve else round_number) / "oracle" / "tabular"
    else:
        oracle_dir = visible / "tabular_oracle"
    summary: dict[str, Any] = {"split": split, "parts": list(todo), "tabular_specs": len(tabular_records),
                               "table_specs": len(table_records)}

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
    if table_records and "heldout" in todo:
        prefix = RESERVE_PREFIX if reserve else draw_prefix(round_number)
        scope_dir = env.sealed_round(None if reserve else round_number)
        staging = scope_dir / "staging" / split
        plugin_staging = scope_dir / "staging" / f"{split}_plugins"
        for directory in (staging, plugin_staging):
            if directory.exists():
                shutil.rmtree(directory)
        staging.mkdir(parents=True)
        for record in table_records:
            spec = copy.deepcopy(record["spec"])
            # ``meta`` is outside the canonical form; heldout_bench copies its tag into the draw metadata.
            spec["meta"] = {**(spec.get("meta") if isinstance(spec.get("meta"), Mapping) else {}), "tag": record["tag"]}
            (staging / f"{record['spec_sha256']}.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
            for directory in state.plugin_dirs_for(env, round_number, record):
                _merge_plugins(directory, plugin_staging)
        args = ["add-draws", "--arm", arm, "--specs", str(staging), "--prefix", prefix,
                "--draws-per-spec", str(int(program["draws_per_spec"])), "--input-root", str(env.heldout_root)]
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
    return summary


# ---------------------------------------------------------------------------
# Reset


def reset(env: RoundsEnv, round_number: int | None, log: SealedLog, *, confirm: bool = False) -> dict[str, Any]:
    """Discard a round's (or the reserve's) held-out pool so it can be authored again.

    Moves the scope's sealed ``specs/``, ``plugins/``, ``oracle/``, and ``staging/`` and its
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
    for name in ("specs", "plugins", "oracle", "staging"):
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
    "documented_levels",
    "documented_schema",
    "documented_union",
    "feature_count",
    "generate",
    "level_reads",
    "open_slots",
    "print_remaining",
    "pruned_table_program",
    "remaining",
    "reset",
    "spec_index",
    "submissions",
    "submit",
]
