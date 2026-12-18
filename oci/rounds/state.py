"""Rounds state: the float-free ledger, the sealed layout, entropy, libraries, and specs.

Ledger (``benchmarks/rounds_ledger.jsonl``, append-only, float-free; written with
:func:`oci.evaluation.sealed.append_ledger`). Events carry ``round`` (an integer, or
``"reserve"``): ``library_frozen``, ``heldout_submitted`` / ``reserve_submitted``
(spec hash, accepted, reason, DL bucket, P bucket, tag), ``heldout_closed`` /
``reserve_closed``, ``heldout_generated`` / ``reserve_generated``, ``heldout_reset`` /
``reserve_reset``, ``library_reset``, ``checkpoints_registered``, ``val_scored``,
``prereg_written``, ``test_sealed``, ``reserve_sealed``, ``test_unsealed``, ``reserve_unsealed``,
``folded``. A reset discards its scope's pool: :func:`events` ignores the scope's pool events
(:data:`POOL_EVENTS`) logged before its last reset, and they stay in the ledger. A library
reset likewise discards a round's ``library_frozen`` entries logged before it.

Sealed layout (``$OCI_HELDOUT_ORACLE_ROOT/prior_rounds``, marked ``SEALED``)::

    entropy.json
    round_NN/novelty.json                      # DL quantiles of the frozen library
    round_NN/specs/{pool,val,test}/{sha}.json  # spec records (spec, tag, DL bucket, P)
    round_NN/plugins/{sha}/*.py
    round_NN/oracle/tabular/...                # test oracles
    round_NN/staging/{split}/                  # record specs handed to heldout_bench
    round_NN/sealed_runs/, sealed_results/, unsealed/
    round_NN/discarded/reset_KK/{specs,plugins,oracle,staging,visible}/   # pools discarded by a reset
    round_NN/discarded/library_reset_KK/novelty.json   # thresholds of a library discarded by a library reset
    reserve/{novelty_*.json, specs/{pool,closed}, plugins, oracle, staging, sealed_runs, sealed_results, unsealed,
             discarded}
"""

from __future__ import annotations

import io
import itertools
import json
import math
import os
import secrets
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from oci.evaluation.sealed import append_ledger, assert_float_free, read_ledger
from oci.rounds.config import (
    LIBRARY_SCHEMA,
    RESERVE,
    RoundsEnv,
    RoundsError,
    round_label,
    sha256_bytes,
    sha256_file,
)

ENTROPY_SCHEMA = "oci_prior_rounds_entropy_v1"
NOVELTY_SCHEMA = "oci_prior_rounds_novelty_v1"
SPEC_RECORD_SCHEMA = "oci_prior_rounds_spec_v1"
OUT_OF_SUPPORT = "out_of_support"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Ledger


def scope_key(round_number: int | None) -> int | str:
    return RESERVE if round_number is None else int(round_number)


POOL_EVENTS = frozenset({"heldout_submitted", "reserve_submitted", "heldout_closed", "reserve_closed",
                         "heldout_generated", "reserve_generated"})
RESET_EVENTS = frozenset({"heldout_reset", "reserve_reset"})
LIBRARY_RESET_EVENT = "library_reset"
LIBRARY_EVENTS = frozenset({"library_frozen"})


def ledger(env: RoundsEnv) -> list[dict[str, Any]]:
    """Every ledger entry, as written."""

    return read_ledger(env.ledger)


def effective_ledger(env: RoundsEnv) -> list[dict[str, Any]]:
    """The ledger without the pool events a later reset of their scope discarded, and without
    the library freezes a later library reset of their round discarded."""

    entries = ledger(env)
    last_reset: dict[Any, int] = {}
    last_library_reset: dict[Any, int] = {}
    for i, entry in enumerate(entries):
        if entry.get("event") in RESET_EVENTS:
            last_reset[entry.get("round")] = i
        elif entry.get("event") == LIBRARY_RESET_EVENT:
            last_library_reset[entry.get("round")] = i
    return [e for i, e in enumerate(entries)
            if not (e.get("event") in POOL_EVENTS and i < last_reset.get(e.get("round"), -1))
            and not (e.get("event") in LIBRARY_EVENTS and i < last_library_reset.get(e.get("round"), -1))]


def log_event(env: RoundsEnv, event: str, round_number: int | None, **fields: Any) -> dict[str, Any]:
    entry = {"event": event, "round": scope_key(round_number), "timestamp": now(), **fields}
    assert_float_free(entry, "rounds ledger entry")
    append_ledger(env.ledger, entry)
    return entry


def events(env: RoundsEnv, event: str, round_number: int | None | str = "any") -> list[dict[str, Any]]:
    out = [e for e in effective_ledger(env) if e.get("event") == event]
    if round_number != "any":
        out = [e for e in out if e.get("round") == scope_key(round_number)]
    return out


def last_event(env: RoundsEnv, event: str, round_number: int | None) -> dict[str, Any] | None:
    found = events(env, event, round_number)
    return found[-1] if found else None


def frozen_library(env: RoundsEnv, round_number: int) -> dict[str, Any]:
    entry = last_event(env, "library_frozen", round_number)
    if entry is None:
        raise RoundsError(f"the {round_label(round_number)} library is not frozen "
                          f"(library freeze --round {round_number})")
    return entry


def latest_frozen_round(env: RoundsEnv) -> int | None:
    rounds = [int(e["round"]) for e in events(env, "library_frozen") if isinstance(e.get("round"), int)]
    return max(rounds) if rounds else None


# ---------------------------------------------------------------------------
# Entropy


def entropy(env: RoundsEnv, *, create: bool = True) -> str:
    """The sealed entropy (hex); created once, on first use."""

    path = env.sealed_base / "entropy.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != ENTROPY_SCHEMA or not isinstance(data.get("entropy"), str):
            raise RoundsError("the sealed entropy file is malformed")
        return data["entropy"]
    if not create:
        raise RoundsError("no sealed entropy yet")
    value = secrets.token_hex(32)
    tmp = path.with_name("entropy.json.tmp")
    tmp.write_text(json.dumps({"schema_version": ENTROPY_SCHEMA, "entropy": value, "created": now()}),
                   encoding="utf-8")
    os.replace(tmp, path)
    return value


def keyed_hash(secret: str, *parts: Any) -> str:
    import hashlib

    message = "\x00".join([secret, *(str(p) for p in parts)]).encode("utf-8")
    return hashlib.sha256(message).hexdigest()


# ---------------------------------------------------------------------------
# Plugins


@contextmanager
def quiet() -> Iterator[None]:
    """Swallow stdout and stderr (plugin imports, heldout_bench chatter)."""

    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        yield


@contextmanager
def plugins_loaded(directories: Sequence[Path]) -> Iterator[list[str]]:
    """Register the plugin operators of ``directories`` (output suppressed), then remove them."""

    import causal_programs as cp

    names: list[str] = []
    try:
        for directory in directories:
            if Path(directory).is_dir() and any(Path(directory).glob("*.py")):
                with quiet():
                    names.extend(cp.load_plugins(directory))
        yield names
    finally:
        if names:
            cp.unload_plugins(names)


def burned_plugin_dirs(env: RoundsEnv) -> list[Path]:
    if not env.burned_dir.is_dir():
        return []
    return sorted(p for p in env.burned_dir.glob("round_*/plugins/*") if p.is_dir())


# ---------------------------------------------------------------------------
# Libraries and novelty thresholds


def read_library(env: RoundsEnv, round_number: int) -> tuple[dict[str, Any], str, Path]:
    """``(library, sha256 of the file bytes, path)`` with the schema checked."""

    path = env.library_path(round_number)
    if not path.is_file():
        raise RoundsError(f"no library file {path}")
    raw = path.read_bytes()
    try:
        library = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RoundsError(f"{path.name} is not JSON: {exc}") from None
    from .unified import is_unified, UnifiedPrior
    if not isinstance(library, dict):
        raise RoundsError(f"{path.name} must be a JSON object")
    if is_unified(library):
        try:
            UnifiedPrior.parse(library, path, sha256_bytes(raw))
        except (TypeError, ValueError) as exc:
            raise RoundsError(f"invalid unified library: {exc}") from exc
    elif library.get("schema") != LIBRARY_SCHEMA:
        raise RoundsError(f"{path.name}: schema must be {LIBRARY_SCHEMA!r}")
    elif not isinstance(library.get("grammar"), Mapping):
        raise RoundsError(f"{path.name}: the library has no grammar")
    if "round" in library and library["round"] != int(round_number):
        raise RoundsError(f"{path.name} is the library of round {library['round']}")
    return library, sha256_bytes(raw), path


def library_plugin_dirs(library: Mapping[str, Any], path: Path) -> list[Path]:
    """The plugin directories a library declares (``plugins``: ``{"dir", "sha256"}`` entries, ``dir``
    relative to the library file's directory), each holding exactly the listed ``.py`` files with the
    listed SHA-256s, as training checks them (``oci.tabular_pfn.program_prior``)."""

    raw = library.get("plugins")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise RoundsError(f"{path.name}: plugins must be a list of {{'dir', 'sha256'}} entries")
    out: list[Path] = []
    for i, entry in enumerate(raw):
        where = f"{path.name}: plugins[{i}]"
        if not isinstance(entry, Mapping) or sorted(entry) != ["dir", "sha256"]:
            raise RoundsError(f"{where} must be {{'dir': PATH, 'sha256': {{FILE: HEX}}}}")
        rel, hashes = entry["dir"], entry["sha256"]
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            raise RoundsError(f"{where}: dir must be a path relative to the library file's directory")
        if not isinstance(hashes, Mapping) or not hashes:
            raise RoundsError(f"{where}: sha256 must map each file name to its SHA-256")
        directory = (path.parent / rel).resolve()
        if not directory.is_dir():
            raise RoundsError(f"{where}: no plugin directory {rel}")
        present = sorted(f.name for f in directory.glob("*.py"))
        if present != sorted(hashes):
            raise RoundsError(f"{where}: the directory's .py files {present} differ from the listed files")
        for name in present:
            if sha256_file(directory / name) != hashes[name]:
                raise RoundsError(f"{where}: {name} does not have its listed SHA-256")
        out.append(directory)
    return out


@contextmanager
def library_grammar(env: RoundsEnv, round_number: int, *, frozen: bool = True) -> Iterator[tuple[Any, str]]:
    """The library's grammar (the plugins the library declares registered while it is used) and its hash.

    With ``frozen``, the file must still hash to the ``library_frozen`` ledger entry.
    """

    import causal_programs as cp

    library, sha, path = read_library(env, round_number)
    if frozen:
        entry = frozen_library(env, round_number)
        if entry["library_sha256"] != sha:
            raise RoundsError(f"the {round_label(round_number)} library changed after it was frozen")
    from .unified import UnifiedPrior, digest, is_unified
    if is_unified(library):
        prior = UnifiedPrior.parse(library, path, sha)
        if frozen and entry.get("grammar_sha256") != digest(prior):
            raise RoundsError("unified generator or novelty rule changed after freeze")
        yield prior, sha
        return
    with plugins_loaded(library_plugin_dirs(library, path)):
        try:
            grammar = cp.Grammar.from_json(library["grammar"])
        except (cp.GrammarError, cp.ProgramError) as exc:
            raise RoundsError(f"the library grammar is invalid: {exc}") from None
        yield grammar, sha


def dl_bucket(result: Any, thresholds: Mapping[str, Any], kind: str, program: Mapping[str, Any]) -> str:
    """``out_of_support`` or the quantile bucket of the bits (``lt_p50``, ``p50_p95``, ...)."""

    if result.out_of_support:
        return OUT_OF_SUPPORT
    measure = "full" if kind == "tabular" else "mechanism"
    quantiles = thresholds[measure]
    edges = [float(b) for b in program["novelty"]["dl_buckets"]]
    bits = float(result.bits)
    labels = [f"lt_p{edges[0]:g}"] + [f"p{a:g}_p{b:g}" for a, b in itertools.pairwise(edges)] + [f"ge_p{edges[-1]:g}"]
    for i, edge in enumerate(edges):
        if bits < float(quantiles[f"p{edge:g}"]):
            return labels[i]
    return labels[-1]


def compute_thresholds(grammar: Any, program: Mapping[str, Any], grammar_label: str) -> dict[str, Any]:
    """Full- and mechanism-DL percentiles of programs sampled from the grammar branch.

    The full-DL percentiles are :func:`causal_programs.dl_quantiles`; the mechanism
    percentiles come from the same sampled programs (same seed and count).
    """

    import causal_programs as cp

    novelty = program["novelty"]
    pcts = sorted({float(novelty["dl_quantile"]), *map(float, novelty["dl_buckets"])})
    n, seed = int(novelty["quantile_samples"]), int(novelty["quantile_seed"])
    from . import unified
    if isinstance(grammar, unified.UnifiedPrior):
        return dict(unified.thresholds(grammar,program,grammar_label), schema_version=NOVELTY_SCHEMA)
    full = cp.dl_quantiles(grammar, seed, n=n, percentiles=pcts)
    rng = np.random.default_rng(seed)
    bits = []
    for _ in range(n):
        result = cp.mechanism_description_length(cp.sample_program(grammar, rng), grammar)
        bits.append(math.inf if result.out_of_support else float(result.bits))
    arr = np.asarray(bits, dtype=float)
    mech: dict[str, Any] = {"n": n, "mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max())}
    for p in pcts:
        mech[f"p{p:g}"] = float(np.percentile(arr, p))
    return {"schema_version": NOVELTY_SCHEMA, "grammar": grammar_label, "full": full, "mechanism": mech,
            "dl_quantile": float(novelty["dl_quantile"]), "samples": n, "seed": seed}


def thresholds(env: RoundsEnv, round_number: int | None, grammar: Any, grammar_sha: str,
               program: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """The sealed novelty thresholds for a grammar (computed once and stored sealed)."""

    base = env.sealed_round(round_number)
    base.mkdir(parents=True, exist_ok=True)
    name = "novelty.json" if round_number is not None else f"novelty_{grammar_sha[:16]}.json"
    path = base / name
    if path.is_file():
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        same = (data.get("grammar") == grammar_sha and data.get("samples") == program["novelty"]["quantile_samples"]
                and data.get("seed") == program["novelty"]["quantile_seed"]
                and data.get("dl_quantile") == float(program["novelty"]["dl_quantile"]))
        from . import unified
        if isinstance(grammar, unified.UnifiedPrior):
            same = same and data.get("identity") == unified.digest(grammar)
        if same:
            return data, sha256_bytes(raw)
    data = compute_thresholds(grammar, program, grammar_sha)
    raw = json.dumps(data, indent=1, sort_keys=True).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return data, sha256_bytes(raw)


# ---------------------------------------------------------------------------
# Spec store


def spec_dir(env: RoundsEnv, round_number: int | None, stage: str) -> Path:
    return env.sealed_round(round_number) / "specs" / stage


def plugin_dir(env: RoundsEnv, round_number: int | None, sha: str) -> Path:
    return env.sealed_round(round_number) / "plugins" / sha


def spec_records(env: RoundsEnv, round_number: int | None, stage: str) -> list[dict[str, Any]]:
    directory = spec_dir(env, round_number, stage)
    if not directory.is_dir():
        return []
    out = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema_version") != SPEC_RECORD_SCHEMA:
            raise RoundsError(f"malformed spec record {path.name}")
        out.append(record)
    return out


def write_spec_record(env: RoundsEnv, round_number: int | None, stage: str, record: Mapping[str, Any]) -> Path:
    directory = spec_dir(env, round_number, stage)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['spec_sha256']}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(dict(record), indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return path


def move_spec(env: RoundsEnv, round_number: int | None, sha: str, source: str, target: str) -> None:
    src = spec_dir(env, round_number, source) / f"{sha}.json"
    dst_dir = spec_dir(env, round_number, target)
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst_dir / f"{sha}.json")


def plugin_dirs_for(env: RoundsEnv, round_number: int | None, record: Mapping[str, Any]) -> list[Path]:
    if not record.get("plugins"):
        return []
    return [plugin_dir(env, round_number, record["spec_sha256"])]


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.py")):
        shutil.copy2(path, dst / path.name)


def all_round_numbers(env: RoundsEnv) -> list[int]:
    if not env.sealed_root:
        return []
    base = env.sealed_base
    return sorted(int(p.name.split("_")[1]) for p in base.glob("round_*") if p.name.split("_")[1].isdigit())


def known_spec_hashes(env: RoundsEnv) -> dict[str, str]:
    """Every spec hash already used (burned, any round's pool/val/test, the reserve) -> where."""

    out: dict[str, str] = {}
    if env.burned_dir.is_dir():
        for path in env.burned_dir.glob("round_*/specs/*.json"):
            out[path.stem] = f"burned/{path.parent.parent.name}"
    for n in all_round_numbers(env):
        for stage in ("pool", "val", "test"):
            directory = spec_dir(env, n, stage)
            if directory.is_dir():
                for path in directory.glob("*.json"):
                    out.setdefault(path.stem, f"{round_label(n)}/{stage}")
    for stage in ("pool", "closed"):
        directory = spec_dir(env, None, stage)
        if directory.is_dir():
            for path in directory.glob("*.json"):
                out.setdefault(path.stem, f"reserve/{stage}")
    return out
