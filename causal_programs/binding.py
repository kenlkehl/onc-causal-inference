"""Bind a ``kind: "tabular"`` program to the documented columns of existing patient records.

:func:`bind_to_records` turns a tabular program, whose columns it would otherwise
generate itself, into a ``kind: "record"`` program over columns that already exist
(the documented columns of patient records, for example the modality-identifiable features of a
simulated longitudinal cohort), so
that :func:`causal_programs.simulate_on_records` evaluates the program's mechanism on
them.

Record columns are described by ``{"type": t, "heavy_tailed": bool}`` with ``t`` one of
:data:`RECORD_COLUMN_TYPES`. A program column binds only to a compatible record column
(:data:`COMPATIBLE_RECORD_TYPES`): ``binary`` to ``binary``; every continuous, ordinal,
and count type to ``continuous``, ``ordinal``, or ``count``. A ``categorical`` column
contributes one binary binding per level its expressions read (``col(name, level=j)``
becomes the bound binary column); one read only through ``missing`` binds one binary
column. Bindings are distinct and drawn uniformly with the caller's generator.

Only the columns the mechanism reads are bound by default (the other record columns
already play the part of noise columns); ``bind_unreferenced=True`` binds every
declared observed column, listing the unread ones in ``requires`` too. A
``requires`` entry is flagged ``heavy_tailed`` (read on the ``log1p`` scale) when its
record column is. Programs that read latent columns cannot be bound.

The module imports only the standard library, numpy, and this package.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .program import _normalize, program_sha256, validate
from .schema import COLUMN_TYPES, PROGRAM_SCHEMA, SLOTS, ProgramError

__all__ = [
    "COMPATIBLE_RECORD_TYPES",
    "RECORD_COLUMN_TYPES",
    "BindingError",
    "bind_to_records",
    "compatible_record_types",
    "record_requires",
]

#: Types a record column may declare.
RECORD_COLUMN_TYPES = ("continuous", "binary", "ordinal", "count")
_NUMERIC_RECORD_TYPES = ("continuous", "count", "ordinal")
#: Program column type -> record column types it may bind to.
COMPATIBLE_RECORD_TYPES: dict[str, tuple[str, ...]] = {
    name: (("binary",) if name in ("binary", "categorical") else _NUMERIC_RECORD_TYPES)
    for name in COLUMN_TYPES
}


class BindingError(ProgramError):
    """The program cannot be bound to the given record columns (for example too few compatible
    columns, or a latent column read by the mechanism); callers typically redraw."""


def compatible_record_types(program_type: str) -> tuple[str, ...]:
    """Record column types a program column of ``program_type`` may bind to."""
    try:
        return COMPATIBLE_RECORD_TYPES[program_type]
    except KeyError:
        raise ProgramError(f"unknown program column type {program_type!r}") from None


def _norm_record_columns(columns: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    if not isinstance(columns, Mapping):
        raise ProgramError("columns must map record column names to {'type', 'heavy_tailed'} dicts")
    out: dict[str, dict[str, Any]] = {}
    for name, spec in columns.items():
        if not isinstance(name, str):
            raise ProgramError(f"record column names must be strings, got {name!r}")
        if not isinstance(spec, Mapping):
            raise ProgramError(f"record column {name!r}: spec must be a dict")
        unknown = sorted(set(spec) - {"type", "heavy_tailed"})
        if unknown:
            raise ProgramError(f"record column {name!r}: unknown key(s) {unknown}")
        ctype = spec.get("type")
        if ctype not in RECORD_COLUMN_TYPES:
            raise ProgramError(f"record column {name!r}: type must be one of {RECORD_COLUMN_TYPES}, "
                               f"got {ctype!r}")
        heavy = spec.get("heavy_tailed", False)
        if not isinstance(heavy, (bool, np.bool_)):
            raise ProgramError(f"record column {name!r}: heavy_tailed must be true or false")
        out[name] = {"type": ctype, "heavy_tailed": bool(heavy)}
    return out


def _collect_reads(e: Any, out: dict[str, set[Any]]) -> None:
    """Record, per column, the categorical levels read (``None`` for a plain or ``missing`` read)."""
    if not isinstance(e, Mapping):
        return
    op = e.get("op")
    if op == "col":
        out.setdefault(e["name"], set()).add(e.get("level"))
        return
    if op == "missing":
        out.setdefault(e["name"], set())
        return
    for key in ("arg", "cond", "then", "else"):
        if key in e:
            _collect_reads(e[key], out)
    for a in e.get("args", ()) or ():
        _collect_reads(a, out)
    for term in e.get("terms", ()) or ():
        _collect_reads(term.get("e"), out)


def _rewrite(e: Any, col_map: Mapping[tuple[str, Any], str], missing_map: Mapping[str, str]) -> Any:
    out = dict(e)
    op = out["op"]
    if op == "col":
        key = (out["name"], out.get("level"))
        out.pop("level", None)
        out["name"] = col_map[key]
        return out
    if op == "missing":
        out["name"] = missing_map[out["name"]]
        return out
    for key in ("arg", "cond", "then", "else"):
        if key in out:
            out[key] = _rewrite(out[key], col_map, missing_map)
    if "args" in out:
        out["args"] = [_rewrite(a, col_map, missing_map) for a in out["args"]]
    if "terms" in out:
        out["terms"] = [{"w": t["w"], "e": _rewrite(t["e"], col_map, missing_map)} for t in out["terms"]]
    return out


def bind_to_records(program: Mapping[str, Any], columns: Mapping[str, Mapping[str, Any]],
                    rng: np.random.Generator, *, bind_unreferenced: bool = False) -> dict[str, Any]:
    """Rewrite a tabular program as a validated ``kind: "record"`` program over ``columns``.

    ``columns`` maps available record column names to ``{"type": "continuous" | "binary" |
    "ordinal" | "count", "heavy_tailed": bool}``. Each program column the mechanism reads
    (every declared observed column with ``bind_unreferenced``) maps to a distinct
    compatible record column chosen with ``rng`` (see the module docstring); the treatment,
    outcome, and effect expressions are rewritten to read the bound names, ``requires``
    lists them (``heavy_tailed`` when the record column is), and the link, targets, and
    cell are kept. ``meta`` keeps the program's own meta and adds
    ``source_program_sha256`` and ``binding`` (one ``{"source", "level", "column",
    "declared_role", "declared_type"}`` record per bound unit, in program column order).

    Raises :class:`BindingError` when the program reads a latent column or the records
    lack enough compatible columns, and :class:`ProgramError` for an invalid program or
    record column description. The same inputs and generator state give the same result.
    """
    available = _norm_record_columns(columns)
    prog = _normalize(program)
    if prog["kind"] != "tabular":
        raise ProgramError(f"bind_to_records needs a program of kind 'tabular', got {prog['kind']!r}")
    reads: dict[str, set[Any]] = {}
    for slot in SLOTS:
        _collect_reads(prog[slot], reads)
    by_name = {c["name"]: c for c in prog["columns"]}
    latent = sorted(name for name in reads if by_name[name]["role"] == "latent")
    if latent:
        raise BindingError(f"the mechanism reads latent column(s) {latent}; only observed columns "
                           f"can be bound to record columns")

    # Binding units, in program column order: (source name, level or None).
    units: list[tuple[str, Any]] = []
    for col in prog["columns"]:
        name = col["name"]
        if col["role"] == "latent" or (name not in reads and not bind_unreferenced):
            continue
        levels = sorted(lv for lv in reads.get(name, set()) if lv is not None)
        if col["type"] == "categorical" and levels:
            units.extend((name, lv) for lv in levels)
        else:
            units.append((name, None))

    pools: dict[tuple[str, ...], list[str]] = {}
    for name in sorted(available):
        ttype = available[name]["type"]
        group = ("binary",) if ttype == "binary" else _NUMERIC_RECORD_TYPES
        pools.setdefault(group, []).append(name)
    wanted: dict[tuple[str, ...], list[int]] = {}
    for i, (name, _) in enumerate(units):
        wanted.setdefault(compatible_record_types(by_name[name]["type"]), []).append(i)
    short = {"/".join(group): (len(idx), len(pools.get(group, ())))
             for group, idx in wanted.items() if len(idx) > len(pools.get(group, ()))}
    if short:
        detail = ", ".join(f"{g}: need {need}, have {have}" for g, (need, have) in sorted(short.items()))
        raise BindingError(f"not enough compatible record columns ({detail})")

    bound: list[str | None] = [None] * len(units)
    for group in sorted(wanted):
        idx = wanted[group]
        pool = pools[group]
        pick = rng.choice(len(pool), size=len(idx), replace=False)
        for i, j in zip(idx, pick):
            bound[i] = pool[int(j)]

    col_map: dict[tuple[str, Any], str] = {}
    missing_map: dict[str, str] = {}
    binding: list[dict[str, Any]] = []
    for (name, level), target in zip(units, bound):
        assert target is not None
        col_map[(name, level)] = target
        missing_map.setdefault(name, target)
        col = by_name[name]
        binding.append({"source": name, "level": level, "column": target,
                        "declared_role": col["role"], "declared_type": col["type"]})
    requires = [({"name": t, "heavy_tailed": True} if available[t]["heavy_tailed"] else t)
                for t in sorted(set(col_map.values()))]
    out: dict[str, Any] = {
        "schema": PROGRAM_SCHEMA,
        "kind": "record",
        "cell": prog["cell"],
        "requires": requires,
        **{slot: _rewrite(prog[slot], col_map, missing_map) for slot in SLOTS},
        "link": prog["link"],
        "targets": dict(prog["targets"]),
        "meta": {**dict(prog.get("meta") or {}),
                 "source_program_sha256": program_sha256(program),
                 "binding": binding},
    }
    validate(out, observed_columns=list(available))
    return out


def record_requires(program: Mapping[str, Any]) -> list[str]:
    """Names a ``kind: "record"`` program reads (its ``requires`` entries)."""
    reqs = program.get("requires") or []
    return [r if isinstance(r, str) else r["name"] for r in reqs]
