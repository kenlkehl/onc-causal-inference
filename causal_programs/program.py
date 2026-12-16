"""Causal programs (schema ``causal_program_v1``): validation, canonical form, simulation.

A program is a JSON dict::

    {"schema": "causal_program_v1",
     "kind": "tabular" | "record",
     "cell": "primary" | "secondary_latent" | "secondary_positivity",
     "columns": [...],            # tabular only (causal_programs.covariates)
     "factors": {...},            # tabular only: {"factors": r, "loading_scale": s}
     "requires": [...],           # record only: documented record columns the mechanism reads
     "treatment": E, "outcome": E, "effect": E,      # expressions (causal_programs.expr)
     "link": "logit" | "cloglog" | "probit" | "rd",
     "targets": {"treat_rate": x, "control_risk": x,
                 "regime": "benefit" | "harm" | "crossover" | "null",
                 "effect_size": x, "treat_strength": x, "outcome_strength": x, "hte_ratio": x},
     "meta": {"tag": ..., "author": ..., "notes": ...}}

Mechanism (``s_T``, ``s_Y``, ``s_E`` are the standardized slot values, mean 0 and SD 1
in the sample, or 0 when a slot is constant)::

    propensity  e   = clip(expit(a * s_T + alpha), 0.03, 0.97)   # no clip in secondary_positivity
    control     lp0 = b * s_Y + beta
                p0  = inv_link(lp0)                    # rd: p0 = clip(expit(lp0), 0.01, 0.99)
    effect      tau = effect_size * (delta0 + delta1 * s_E)
                p1  = inv_link(lp0 + tau)              # rd: p1 = clip(p0 + tau, 0.01, 0.99)
    true_ite = p1 - p0;  T ~ Bernoulli(e);  Y ~ Bernoulli(p_T)

with ``a = treat_strength`` and ``b = outcome_strength`` (default 1.0), ``alpha`` and
``beta`` calibrated in sample so that ``mean(e) = treat_rate`` and
``mean(p0) = control_risk``, and ``(delta0, delta1)`` set by the regime
(``r = hte_ratio``, default 0.5): benefit ``(-1, -r)``, harm ``(+1, +r)``, crossover
``(0, 1)``, null ``(0, 0)``. The outcome is an adverse event, so benefit lowers risk
(``mean tau = -effect_size``), harm raises it, crossover has mean ``tau = 0`` on the
link scale with sign-changing heterogeneity, and null has ``tau = 0`` exactly
(``p1 = p0``, ``true_ite = 0``).
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from .covariates import generate_columns, uses_log1p
from .expr import OPS, evaluate, iter_refs
from .numeric import expit, inverse_link, rd_base, solve_intercept
from .schema import (
    BINARY_LINKS,
    CELLS,
    COLUMN_TYPES,
    CONST_PARAM,
    FACTOR_PARAMS,
    KINDS,
    LEVEL_PARAM,
    LINKS,
    MAX_COLUMNS,
    MAX_DEPTH,
    MAX_NODES,
    MISSING_MECHANISMS,
    MISSING_PARAMS,
    NAME_PATTERN,
    PROGRAM_SCHEMA,
    PROPENSITY_CLIP,
    QUANTILE_PARAM,
    RD_CLIP,
    RD_MAX_EFFECT_SIZE,
    REGIMES,
    ROLE_CODES,
    ROLES,
    SLOT_ELIGIBLE_ROLES,
    SLOTS,
    TARGET_PARAMS,
    WEIGHT_PARAM,
    ProgramError,
    link_outcome_type,
)

_TOP_KEYS = frozenset({"schema", "kind", "cell", "columns", "factors", "requires", "treatment",
                       "outcome", "effect", "link", "targets", "meta"})
_CONST_ZERO = {"op": "const", "value": 0.0}

__all__ = [
    "ROLE_CODES",
    "ProgramError",
    "canonical_json",
    "canonicalize",
    "program_sha256",
    "regime_deltas",
    "simulate",
    "simulate_on_records",
    "validate",
]


# --------------------------------------------------------------------------
# Validation and normalization
# --------------------------------------------------------------------------


def _check_keys(d: Mapping[str, Any], required: Collection[str], optional: Collection[str],
                where: str) -> None:
    missing = [k for k in required if k not in d]
    if missing:
        raise ProgramError(f"{where}: missing key(s) {missing}")
    unknown = sorted(set(d) - set(required) - set(optional))
    if unknown:
        raise ProgramError(f"{where}: unknown key(s) {unknown}")


class _Context:
    def __init__(self, kind: str, cell: str):
        self.kind = kind
        self.cell = cell
        self.columns: dict[str, dict[str, Any]] = {}
        self.requires: dict[str, bool] = {}
        self.nodes = 0

    def resolve(self, name: Any, slot: str, where: str) -> dict[str, Any] | None:
        if not isinstance(name, str):
            raise ProgramError(f"{where}: column name must be a string, got {name!r}")
        if self.kind == "record":
            if name not in self.requires:
                raise ProgramError(f"{where}: column {name!r} is not listed in requires")
            return None
        if name not in self.columns:
            raise ProgramError(f"{where}: unknown column {name!r}")
        col = self.columns[name]
        role = col["role"]
        if role == "latent":
            if self.cell == "primary":
                raise ProgramError(f"{where}: latent column {name!r} referenced in a primary cell")
            return col
        if role not in SLOT_ELIGIBLE_ROLES[slot]:
            allowed = "/".join(SLOT_ELIGIBLE_ROLES[slot])
            raise ProgramError(f"{where}: column {name!r} has role {role!r}; the {slot} slot reads "
                               f"only {allowed} columns")
        return col


def _norm_missing(spec: Any, col: Mapping[str, Any], observed_names: Collection[str],
                  where: str) -> dict[str, Any]:
    if spec is None:
        return {"mechanism": "none"}
    if not isinstance(spec, Mapping):
        raise ProgramError(f"{where}: missing must be a dict")
    mech = spec.get("mechanism")
    if mech not in MISSING_MECHANISMS:
        raise ProgramError(f"{where}: missing.mechanism must be one of {MISSING_MECHANISMS}, got {mech!r}")
    if col["role"] == "latent" and mech != "none":
        raise ProgramError(f"{where}: latent columns cannot have missingness")
    if mech == "none":
        _check_keys(spec, ("mechanism",), (), f"{where}.missing")
        return {"mechanism": "none"}
    out: dict[str, Any] = {"mechanism": mech}
    if mech == "mcar":
        _check_keys(spec, ("mechanism", "rate"), (), f"{where}.missing")
    elif mech == "mar":
        _check_keys(spec, ("mechanism", "rate", "driver"), ("strength",), f"{where}.missing")
        driver = spec["driver"]
        if driver == col["name"]:
            raise ProgramError(f"{where}: a mar driver must be another column (use mnar for self)")
        if driver not in observed_names:
            raise ProgramError(f"{where}: mar driver {driver!r} is not an observed (non-latent) column")
        out["driver"] = driver
    else:
        _check_keys(spec, ("mechanism", "rate"), ("strength",), f"{where}.missing")
    out["rate"] = MISSING_PARAMS["rate"].quantize(spec["rate"], f"{where}.missing")
    if mech in ("mar", "mnar"):
        strength = MISSING_PARAMS["strength"]
        out["strength"] = strength.quantize(spec.get("strength", strength.default), f"{where}.missing")
    return out


def _norm_columns(columns: Any, cell: str) -> list[dict[str, Any]]:
    if not isinstance(columns, list) or not columns:
        raise ProgramError("columns: a tabular program needs a non-empty list of columns")
    if len(columns) > MAX_COLUMNS:
        raise ProgramError(f"columns: at most {MAX_COLUMNS} columns")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, col in enumerate(columns):
        where = f"columns[{i}]"
        if not isinstance(col, Mapping):
            raise ProgramError(f"{where}: each column must be a dict")
        name = col.get("name")
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            raise ProgramError(f"{where}: name must match {NAME_PATTERN.pattern}, got {name!r}")
        where = f"column {name!r}"
        if name in seen:
            raise ProgramError(f"{where}: duplicate column name")
        seen.add(name)
        ctype = COLUMN_TYPES.get(col.get("type"))
        if ctype is None:
            raise ProgramError(f"{where}: type must be one of {tuple(COLUMN_TYPES)}, got {col.get('type')!r}")
        role = col.get("role")
        if role not in ROLES:
            raise ProgramError(f"{where}: role must be one of {ROLES}, got {role!r}")
        if role == "latent" and cell == "primary":
            raise ProgramError(f"{where}: latent columns are allowed only in secondary cells")
        _check_keys(col, ("name", "type", "role"),
                    ("heavy_tailed", "missing", *(p.name for p in ctype.params)), where)
        norm: dict[str, Any] = {"name": name, "type": ctype.name, "role": role}
        for p in ctype.params:
            norm[p.name] = p.quantize(col.get(p.name, p.default), where)
        heavy = col.get("heavy_tailed", False)
        if not isinstance(heavy, bool):
            raise ProgramError(f"{where}: heavy_tailed must be true or false")
        if heavy and ctype.heavy_eligible:
            norm["heavy_tailed"] = True
        out.append(norm)
    observed = [c["name"] for c in out if c["role"] != "latent"]
    if not observed:
        raise ProgramError("columns: at least one column must be observed (non-latent)")
    for raw, norm in zip(columns, out):
        norm["missing"] = _norm_missing(raw.get("missing"), norm, observed, f"column {norm['name']!r}")
    return out


def _norm_factors(factors: Any) -> dict[str, Any]:
    if factors is None:
        return {"factors": 0}
    if not isinstance(factors, Mapping):
        raise ProgramError("factors must be a dict")
    _check_keys(factors, (), ("factors", "loading_scale"), "factors")
    r = FACTOR_PARAMS["factors"].quantize(factors.get("factors", 0), "factors")
    scale = FACTOR_PARAMS["loading_scale"]
    s = scale.quantize(factors.get("loading_scale", scale.default), "factors")
    return {"factors": r, "loading_scale": s} if r > 0 else {"factors": 0}


def _norm_requires(requires: Any, cell: str, observed_columns: Collection[str] | None) -> list[Any]:
    if requires is None:
        requires = []
    if not isinstance(requires, list):
        raise ProgramError("requires must be a list of column names")
    entries: dict[str, bool] = {}
    for i, item in enumerate(requires):
        where = f"requires[{i}]"
        if isinstance(item, str):
            name, heavy = item, False
        elif isinstance(item, Mapping):
            _check_keys(item, ("name",), ("heavy_tailed",), where)
            name, heavy = item["name"], item.get("heavy_tailed", False)
            if not isinstance(heavy, bool):
                raise ProgramError(f"{where}: heavy_tailed must be true or false")
        else:
            raise ProgramError(f"{where}: entries are names or {{'name', 'heavy_tailed'}} dicts")
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            raise ProgramError(f"{where}: name must match {NAME_PATTERN.pattern}, got {name!r}")
        if name in entries:
            raise ProgramError(f"{where}: duplicate requires entry {name!r}")
        entries[name] = heavy
    if cell == "primary" and observed_columns is not None:
        observed = set(observed_columns)
        unobserved = sorted(set(entries) - observed)
        if unobserved:
            raise ProgramError(f"requires: primary-cell programs may read only observed columns; "
                               f"not observed: {unobserved}")
    return [({"name": k, "heavy_tailed": True} if entries[k] else k) for k in sorted(entries)]


def _norm_cond(c: Any, ctx: _Context, slot: str, depth: int) -> dict[str, Any]:
    if not isinstance(c, Mapping) or not isinstance(c.get("op"), str):
        raise ProgramError(f"{slot}: a condition must be a dict with an 'op'")
    ctx.nodes += 1
    if ctx.nodes > MAX_NODES:
        raise ProgramError(f"program has more than {MAX_NODES} expression nodes")
    op = c["op"]
    where = f"{slot}: {op}"
    if op in ("gt", "lt"):
        _check_keys(c, ("op", "arg", "q"), (), where)
        return {"op": op, "arg": _norm_expr(c["arg"], ctx, slot, depth + 1, False),
                "q": QUANTILE_PARAM.quantize(c["q"], where)}
    if op in ("and", "or"):
        _check_keys(c, ("op", "args"), (), where)
        args = c["args"]
        if not isinstance(args, list) or len(args) < 2:
            raise ProgramError(f"{where}: args must list at least two conditions")
        return {"op": op, "args": [_norm_cond(a, ctx, slot, depth) for a in args]}
    raise ProgramError(f"{where}: unknown condition op (expected gt, lt, and, or)")


def _norm_expr(e: Any, ctx: _Context, slot: str, depth: int, branch: bool) -> dict[str, Any]:
    if not isinstance(e, Mapping) or not isinstance(e.get("op"), str):
        raise ProgramError(f"{slot}: an expression node must be a dict with an 'op', got {e!r}")
    ctx.nodes += 1
    if ctx.nodes > MAX_NODES:
        raise ProgramError(f"program has more than {MAX_NODES} expression nodes")
    if depth > MAX_DEPTH:
        raise ProgramError(f"{slot}: expression deeper than {MAX_DEPTH}")
    op = e["op"]
    where = f"{slot}: {op}"
    if op == "col":
        _check_keys(e, ("op", "name"), ("level",), where)
        col = ctx.resolve(e["name"], slot, where)
        out: dict[str, Any] = {"op": "col", "name": e["name"]}
        level = e.get("level")
        if col is not None and col["type"] == "categorical":
            if level is None:
                raise ProgramError(f"{where}: categorical column {e['name']!r} needs a level")
            level = LEVEL_PARAM.quantize(level, where)
            if level >= col["levels"]:
                raise ProgramError(f"{where}: level {level} >= levels {col['levels']}")
            out["level"] = level
        elif level is not None:
            if col is not None:
                raise ProgramError(f"{where}: level is allowed only for categorical columns")
            out["level"] = LEVEL_PARAM.quantize(level, where)
        return out
    if op == "missing":
        _check_keys(e, ("op", "name"), (), where)
        ctx.resolve(e["name"], slot, where)
        return {"op": "missing", "name": e["name"]}
    if op == "const":
        _check_keys(e, ("op", "value"), (), where)
        value = CONST_PARAM.quantize(e["value"], where)
        return {"op": "const", "value": value if branch else 0.0}
    if op == "wsum":
        _check_keys(e, ("op", "terms"), (), where)
        terms = e["terms"]
        if not isinstance(terms, list) or not terms:
            raise ProgramError(f"{where}: terms must be a non-empty list")
        out_terms = []
        for term in terms:
            if not isinstance(term, Mapping):
                raise ProgramError(f"{where}: each term is a {{'w', 'e'}} dict")
            _check_keys(term, ("w", "e"), (), f"{where} term")
            out_terms.append({"w": WEIGHT_PARAM.quantize(term["w"], where),
                              "e": _norm_expr(term["e"], ctx, slot, depth + 1, False)})
        return {"op": "wsum", "terms": out_terms}
    if op == "if":
        _check_keys(e, ("op", "cond", "then", "else"), (), where)
        return {"op": "if", "cond": _norm_cond(e["cond"], ctx, slot, depth),
                "then": _norm_expr(e["then"], ctx, slot, depth + 1, True),
                "else": _norm_expr(e["else"], ctx, slot, depth + 1, True)}
    spec = OPS.get(op)
    if spec is None:
        raise ProgramError(f"{where}: unknown op {op!r}")
    params = [p.name for p in spec.params]
    out = {"op": op}
    if spec.arity == 1:
        _check_keys(e, ("op", "arg", *params), (), where)
    else:
        _check_keys(e, ("op", "args", *params), (), where)
    for p in spec.params:
        out[p.name] = p.quantize(e[p.name], where)
    if spec.check is not None:
        message = spec.check(out)
        if message:
            raise ProgramError(f"{where}: {message}")
    if spec.arity == 1:
        out["arg"] = _norm_expr(e["arg"], ctx, slot, depth + 1, False)
    else:
        args = e["args"]
        if not isinstance(args, list) or len(args) != spec.arity:
            raise ProgramError(f"{where}: args must be a list of {spec.arity} expressions")
        out["args"] = [_norm_expr(a, ctx, slot, depth + 1, False) for a in args]
    return out


def effect_size_relevant(regime: str, effect_root_const: bool) -> bool:
    return regime in ("benefit", "harm") or (regime == "crossover" and not effect_root_const)


def _norm_targets(targets: Any, link: str, exprs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if not isinstance(targets, Mapping):
        raise ProgramError("targets must be a dict")
    if link in BINARY_LINKS:
        _check_keys(targets, ("treat_rate", "control_risk", "regime"),
                    ("effect_size", "treat_strength", "outcome_strength", "hte_ratio"), "targets")
        regime = targets["regime"]
        if regime not in REGIMES:
            raise ProgramError(f"targets: regime must be one of {REGIMES}, got {regime!r}")
        out: dict[str, Any] = {"regime": regime}
        for key in ("treat_rate", "control_risk"):
            out[key] = TARGET_PARAMS[key].quantize(targets[key], "targets")
    elif link == "identity":
        _check_keys(targets, ("treat_rate", "regime"),
                    ("control_mean", "noise_sd", "effect_size", "treat_strength",
                     "outcome_strength", "hte_ratio"), "targets")
        regime = targets["regime"]
        if regime not in REGIMES:
            raise ProgramError(f"targets: regime must be one of {REGIMES}, got {regime!r}")
        out = {"regime": regime, "treat_rate": TARGET_PARAMS["treat_rate"].quantize(targets["treat_rate"], "targets")}
        for key in ("control_mean", "noise_sd"):
            spec = TARGET_PARAMS[key]
            out[key] = spec.quantize(targets.get(key, spec.default), "targets")
    else:  # link == "cox"
        _check_keys(targets, ("treat_rate", "regime"),
                    ("event_rate", "weibull_shape", "censor_dependence", "effect_size",
                     "treat_strength", "outcome_strength", "hte_ratio"), "targets")
        regime = targets["regime"]
        if regime not in REGIMES:
            raise ProgramError(f"targets: regime must be one of {REGIMES}, got {regime!r}")
        out = {"regime": regime, "treat_rate": TARGET_PARAMS["treat_rate"].quantize(targets["treat_rate"], "targets")}
        for key in ("event_rate", "weibull_shape", "censor_dependence"):
            spec = TARGET_PARAMS[key]
            out[key] = spec.quantize(targets.get(key, spec.default), "targets")
    effect_const = exprs["effect"]["op"] == "const"
    relevant = {
        "treat_strength": exprs["treatment"]["op"] != "const",
        "outcome_strength": exprs["outcome"]["op"] != "const",
        "effect_size": effect_size_relevant(regime, effect_const),
        "hte_ratio": regime in ("benefit", "harm") and not effect_const,
    }
    for key, keep in relevant.items():
        spec = TARGET_PARAMS[key]
        value = targets.get(key, spec.default)
        if value is None:
            if keep:
                raise ProgramError(f"targets: {key} is required for regime {regime!r}")
            continue
        value = spec.quantize(value, "targets")
        if key == "effect_size" and link == "rd" and value > RD_MAX_EFFECT_SIZE:
            raise ProgramError(f"targets: effect_size is a probability on the rd link (at most "
                               f"{RD_MAX_EFFECT_SIZE:g})")
        if keep:
            out[key] = value
    return out


def _normalize(program: Any, *, observed_columns: Collection[str] | None = None) -> dict[str, Any]:
    if not isinstance(program, Mapping):
        raise ProgramError("a program must be a JSON object")
    unknown = sorted(set(program) - _TOP_KEYS)
    if unknown:
        raise ProgramError(f"unknown top-level key(s) {unknown}")
    if program.get("schema") != PROGRAM_SCHEMA:
        raise ProgramError(f"schema must be {PROGRAM_SCHEMA!r}, got {program.get('schema')!r}")
    kind, cell = program.get("kind"), program.get("cell")
    if kind not in KINDS:
        raise ProgramError(f"kind must be one of {KINDS}, got {kind!r}")
    if cell not in CELLS:
        raise ProgramError(f"cell must be one of {CELLS}, got {cell!r}")
    for key in (*SLOTS, "link", "targets"):
        if key not in program:
            raise ProgramError(f"missing key {key!r}")
    link = program["link"]
    if link not in LINKS:
        raise ProgramError(f"link must be one of {LINKS}, got {link!r}")
    ctx = _Context(kind, cell)
    out: dict[str, Any] = {"schema": PROGRAM_SCHEMA, "kind": kind, "cell": cell}
    if kind == "tabular":
        if "requires" in program:
            raise ProgramError("requires is only for kind 'record'")
        out["columns"] = _norm_columns(program.get("columns"), cell)
        out["factors"] = _norm_factors(program.get("factors"))
        ctx.columns = {c["name"]: c for c in out["columns"]}
    else:
        for key in ("columns", "factors"):
            if key in program:
                raise ProgramError(f"{key} is only for kind 'tabular'")
        out["requires"] = _norm_requires(program.get("requires"), cell, observed_columns)
        ctx.requires = {(r if isinstance(r, str) else r["name"]): not isinstance(r, str)
                        for r in out["requires"]}
    exprs = {slot: _norm_expr(program[slot], ctx, slot, 0, False) for slot in SLOTS}
    out["link"] = link
    out["targets"] = _norm_targets(program["targets"], link, exprs)
    if out["targets"]["regime"] == "null":
        exprs["effect"] = dict(_CONST_ZERO)
    out.update(exprs)
    if "meta" in program:
        meta = program["meta"]
        if not isinstance(meta, Mapping):
            raise ProgramError("meta must be a dict")
        try:
            json.dumps(meta, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ProgramError(f"meta must be JSON-serializable: {exc}") from exc
        out["meta"] = copy.deepcopy(dict(meta))
    return out


def validate(program: Mapping[str, Any], *, observed_columns: Collection[str] | None = None) -> None:
    """Raise :class:`ProgramError` unless ``program`` is a valid ``causal_program_v1``.

    Checks the schema and keys; op names, arities, and parameters (range and
    quantization); that every ``col``/``missing`` leaf names an existing column (tabular)
    or a ``requires`` entry (record) whose declared role the slot may read; that primary
    cells declare and read no latent column; and, for a primary-cell record program when
    ``observed_columns`` is given, that ``requires`` is a subset of it.
    """
    _normalize(program, observed_columns=observed_columns)


# --------------------------------------------------------------------------
# Canonical form
# --------------------------------------------------------------------------


def _rename_expr(e: Mapping[str, Any], mapping: Mapping[str, str]) -> dict[str, Any]:
    out = dict(e)
    if out["op"] in ("col", "missing"):
        out["name"] = mapping[out["name"]]
        return out
    for key in ("arg", "then", "else"):
        if key in out:
            out[key] = _rename_expr(out[key], mapping)
    if "cond" in out:
        out["cond"] = _rename_expr(out["cond"], mapping)
    if "args" in out:
        out["args"] = [_rename_expr(a, mapping) for a in out["args"]]
    if "terms" in out:
        out["terms"] = [{"w": t["w"], "e": _rename_expr(t["e"], mapping)} for t in out["terms"]]
    return out


def canonicalize(program: Mapping[str, Any], *, keep_meta: bool = False) -> dict[str, Any]:
    """Validated canonical form of a program.

    Defaults are filled in, floats are normalized to their quantization grid, target
    parameters that cannot affect the data are dropped (``treat_strength`` when the
    treatment slot is a bare ``const``, likewise ``outcome_strength``; ``effect_size``
    and ``hte_ratio`` when the regime or a constant effect slot makes them unused), a
    ``const`` that is not a ``then``/``else`` branch stores 0, a null regime's effect slot
    becomes ``const 0``, and ``requires`` is sorted. Tabular columns are stably sorted by
    declared role (confounder, dual, modifier, prognostic, instrument, noise, latent) and
    renamed ``x1..xP`` with every reference rewritten, so the canonical form does not
    depend on column names. ``meta`` is descriptive and is dropped unless ``keep_meta``.
    """
    norm = _normalize(program)
    meta = norm.pop("meta", None)
    if norm["kind"] == "tabular":
        cols = norm["columns"]
        order = sorted(range(len(cols)), key=lambda i: (ROLES.index(cols[i]["role"]), i))
        mapping = {cols[i]["name"]: f"x{k + 1}" for k, i in enumerate(order)}
        new_cols = []
        for i in order:
            col = dict(cols[i])
            col["name"] = mapping[col["name"]]
            miss = dict(col["missing"])
            if "driver" in miss:
                miss["driver"] = mapping[miss["driver"]]
            col["missing"] = miss
            new_cols.append(col)
        norm["columns"] = new_cols
        for slot in SLOTS:
            norm[slot] = _rename_expr(norm[slot], mapping)
    if keep_meta and meta is not None:
        norm["meta"] = meta
    return norm


def canonical_json(program: Mapping[str, Any]) -> str:
    """Canonical JSON text (sorted keys, compact separators) of :func:`canonicalize`."""
    return json.dumps(canonicalize(program), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def program_sha256(program: Mapping[str, Any]) -> str:
    """SHA-256 of :func:`canonical_json`; invariant to key order, float noise, column
    names, and the order of columns across different roles."""
    return hashlib.sha256(canonical_json(program).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


def regime_deltas(regime: str, hte_ratio: float) -> tuple[float, float]:
    """``(delta0, delta1)`` of ``tau = effect_size * (delta0 + delta1 * s_E)``."""
    if regime == "benefit":
        return -1.0, -float(hte_ratio)
    if regime == "harm":
        return 1.0, float(hte_ratio)
    if regime == "crossover":
        return 0.0, 1.0
    if regime == "null":
        return 0.0, 0.0
    raise ValueError(f"unknown regime {regime!r}")


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _mechanism(prog: Mapping[str, Any], columns: Mapping[str, np.ndarray], n: int,
               rng: np.random.Generator, log1p_columns: Collection[str]) -> dict[str, Any]:
    s = {slot: evaluate(prog[slot], columns, n=n, log1p_columns=log1p_columns) for slot in SLOTS}
    tg = prog["targets"]
    lo, hi = (0.0, 1.0) if prog["cell"] == "secondary_positivity" else PROPENSITY_CLIP
    lin_t = float(tg.get("treat_strength", 1.0)) * s["treatment"]

    def propensity(b: float) -> np.ndarray:
        return np.clip(expit(lin_t + b), lo, hi)

    alpha = solve_intercept(lambda b: float(propensity(b).mean()), float(tg["treat_rate"]))
    e = propensity(alpha)
    link = prog["link"]
    lin_y = float(tg.get("outcome_strength", 1.0)) * s["outcome"]
    regime = tg["regime"]
    if regime == "null":
        tau = np.zeros(n)
    else:
        d0, d1 = regime_deltas(regime, float(tg.get("hte_ratio", 0.0)))
        tau = float(tg.get("effect_size", 0.0)) * (d0 + d1 * s["effect"])

    if link in BINARY_LINKS:
        def control(b: float) -> np.ndarray:
            return rd_base(lin_y + b) if link == "rd" else inverse_link(link, lin_y + b)

        beta = solve_intercept(lambda b: float(control(b).mean()), float(tg["control_risk"]))
        p0 = control(beta)
        if link == "rd":
            p1 = np.clip(p0 + tau, *RD_CLIP)
        else:
            p1 = inverse_link(link, lin_y + beta + tau)
        t = rng.random(n) < e
        y = rng.random(n) < np.where(t, p1, p0)
        return {"s": s, "e": e, "p0": p0, "p1": p1, "tau": tau, "t": t, "y": y,
                "alpha": float(alpha), "beta": float(beta), "outcome_type": "binary"}

    if link == "identity":
        c_mean = float(tg.get("control_mean", 0.0))
        noise_sd = float(tg.get("noise_sd", 1.0))
        p0 = c_mean + lin_y
        p1 = p0 + tau
        t = rng.random(n) < e
        y = np.where(t, p1, p0) + noise_sd * rng.standard_normal(n)
        return {"s": s, "e": e, "p0": p0, "p1": p1, "tau": tau, "t": t, "y": y,
                "alpha": float(alpha), "beta": float(c_mean), "outcome_type": "continuous"}

    # link == "cox": Weibull proportional hazards with single absorbing event and
    # conditionally independent right-censoring (C _|_ T_event | X, A).
    k_shape = float(tg.get("weibull_shape", 1.2))
    ev_target = float(tg.get("event_rate", 0.55))
    c_dep = float(tg.get("censor_dependence", 0.0))
    t = rng.random(n) < e
    eta0_raw = lin_y
    eta1_raw = lin_y + tau
    eta_obs_raw = np.where(t, eta1_raw, eta0_raw)
    shift = float(np.mean(eta_obs_raw))
    eta0 = eta0_raw - shift
    eta1 = eta1_raw - shift
    eta_obs = eta_obs_raw - shift
    c_lin = np.clip(c_dep * (0.6 * s["outcome"] - 0.4 * s["treatment"]), -6.0, 6.0)
    b_cens = solve_intercept(
        lambda b: float(expit(eta_obs - c_lin + k_shape * b).mean()),
        ev_target,
    )
    u_ev = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
    u_c = np.clip(rng.random(n), 1e-12, 1.0 - 1e-12)
    t_ev = (-np.log(u_ev) / np.exp(np.clip(eta_obs, -15.0, 15.0))) ** (1.0 / k_shape)
    t_c = np.exp(b_cens) * ((-np.log(u_c) / np.exp(c_lin)) ** (1.0 / k_shape))
    obs_time = np.maximum(np.minimum(t_ev, t_c), 1e-6)
    obs_event = (t_ev <= t_c).astype(np.float64)
    return {"s": s, "e": e, "p0": eta0, "p1": eta1, "tau": tau, "t": t, "y": obs_time,
            "time": obs_time, "event": obs_event,
            "alpha": float(alpha), "beta": float(-shift), "outcome_type": "survival"}


def _is_null_hte(prog: Mapping[str, Any], s_effect: np.ndarray) -> bool:
    tg = prog["targets"]
    _, slope = regime_deltas(tg["regime"], float(tg.get("hte_ratio", 0.0)))
    return slope == 0.0 or float(tg.get("effect_size", 0.0)) == 0.0 or not np.any(s_effect)


def _conversion_effect(link, tau):
    """Treatment coefficient in logit-sized units for secondary outcome generators.

    Use a fixed derivative at control risk 1/2 to avoid introducing prognostic
    variables into the treatment coefficient through the inverse link or clipping.
    """
    factor = {"rd": 4., "probit": np.sqrt(8. / np.pi), "cloglog": 2. * np.log(2.)}.get(link, 1.)
    return np.asarray(tau, dtype=np.float64) * factor


def record_role_names(program: Mapping[str, Any], *, is_null_hte: bool) -> dict[str, set[str]]:
    """Names read by a bound record program. Preserve namespaces and missingness reads."""
    return {
        "t": {name for _, name in iter_refs(program["treatment"])},
        "y": {name for _, name in iter_refs(program["outcome"])},
        "tau": set() if is_null_hte else {name for _, name in iter_refs(program["effect"])},
    }


def _structural_role(name: str, refs: Mapping[str, set[str]]) -> str:
    t, y, e = (name in refs["treatment"]), (name in refs["outcome"]), (name in refs["effect"])
    if e:
        return "dual" if t else "modifier"
    if t and y:
        return "confounder"
    if y:
        return "prognostic"
    if t:
        return "instrument"
    return "noise"


def simulate(program: Mapping[str, Any], n: int, rng: np.random.Generator | int | None = None, *,
             permute_columns: bool = True, include_conversion_effect: bool = False) -> dict[str, Any]:
    """Simulate one study from a tabular program, in the PFN prior's study format.

    Returns ``X`` (n, P) float32 with NaN where missing (categorical columns expand to
    ``k - 1`` indicators ``name=1..name=k-1``), ``M`` (n, P) float32 missingness mask,
    float32 ``t``, ``y``, ``true_propensity``, ``true_y0``, ``true_y1``,
    ``true_ite = true_y1 - true_y0``, int64 ``roles`` (P,), and ``meta``.

    ``roles`` are structural: a column read by the effect slot is ``dual`` (5) if the
    treatment slot also reads it, else ``modifier`` (4); otherwise read by treatment and
    outcome ``confounder`` (3), outcome only ``prognostic`` (2), treatment only
    ``instrument`` (1), and unread ``noise`` (0). A slot whose value is constant (for
    example any effect slot under the null regime) reads nothing. Indicator columns of a
    categorical column share its role. ``meta`` holds ``family="program"``,
    ``program_sha256``, ``p``, ``n_active`` (roles >= 2), ``is_null_hte`` (``tau`` constant
    on the link scale), ``tag``, the role counts, ``column_names`` and ``declared_roles``
    (in output order), the link, regime, cell, and the calibrated intercepts.
    baseline_roles preserves treatment and prognosis membership with the
    effect slot disabled. include_conversion_effect adds the internal
    pre-clipping treatment coefficient used to simulate secondary endpoints.

    Columns are randomly permuted (recorded in ``meta["column_names"]``) unless
    ``permute_columns`` is False. The same program, ``n``, and seed give identical output.
    """
    prog = _normalize(program)
    if prog["kind"] != "tabular":
        raise ProgramError("simulate needs a tabular program; use simulate_on_records for kind 'record'")
    n = int(n)
    if n < 2:
        raise ProgramError("simulate needs n >= 2")
    rng = _as_rng(rng)
    cols = prog["columns"]
    gen = generate_columns(cols, prog["factors"], n, rng)
    eval_cols: dict[str, np.ndarray] = dict(gen.observed)
    for c in cols:
        if c["role"] == "latent":
            eval_cols[c["name"]] = gen.complete[c["name"]]
    log1p_cols = {c["name"] for c in cols if uses_log1p(c)}
    mech = _mechanism(prog, eval_cols, n, rng, log1p_cols)

    refs = {slot: ({name for _, name in iter_refs(prog[slot])} if np.any(mech["s"][slot]) else set())
            for slot in SLOTS}
    if _is_null_hte(prog, mech["s"]["effect"]):
        refs["effect"] = set()
    baseline_refs = {**refs, "effect": set()}
    x_blocks, m_blocks, names, declared, codes, baseline_codes = [], [], [], [], [], []
    for c in cols:
        if c["role"] == "latent":
            continue
        name, miss = c["name"], gen.missing[c["name"]]
        role = ROLE_CODES[_structural_role(name, refs)]
        width = int(c["levels"]) - 1 if c["type"] == "categorical" else 1
        baseline_codes.extend([ROLE_CODES[_structural_role(name, baseline_refs)]] * width)
        if c["type"] == "categorical":
            code = gen.complete[name]
            for j in range(1, int(c["levels"])):
                x_blocks.append(np.where(miss, np.nan, (code == j).astype(np.float64)))
                m_blocks.append(miss)
                names.append(f"{name}={j}")
                declared.append(c["role"])
                codes.append(role)
        else:
            x_blocks.append(gen.observed[name])
            m_blocks.append(miss)
            names.append(name)
            declared.append(c["role"])
            codes.append(role)
    X = np.column_stack(x_blocks).astype(np.float32)
    M = np.column_stack(m_blocks).astype(np.float32)
    roles = np.asarray(codes, dtype=np.int64)
    perm = rng.permutation(X.shape[1]) if permute_columns else np.arange(X.shape[1])
    X, M, roles = X[:, perm], M[:, perm], roles[perm]
    names = [names[i] for i in perm]
    declared = [declared[i] for i in perm]

    y0 = mech["p0"].astype(np.float32)
    y1 = mech["p1"].astype(np.float32)
    used = sorted({c["missing"]["mechanism"] for c in cols if c["role"] != "latent"} - {"none"})
    outcome_type = mech["outcome_type"]
    meta = {
        "family": "program",
        "program_sha256": program_sha256(program),
        "tag": str((prog.get("meta") or {}).get("tag", "")),
        "p": int(X.shape[1]),
        "n_active": int((roles >= 2).sum()),
        "n_conf": int((roles == ROLE_CODES["confounder"]).sum()),
        "n_prog": int((roles == ROLE_CODES["prognostic"]).sum()),
        "n_mod": int((roles == ROLE_CODES["modifier"]).sum()),
        "n_dual": int((roles == ROLE_CODES["dual"]).sum()),
        "n_inst": int((roles == ROLE_CODES["instrument"]).sum()),
        "n_latent": int(sum(1 for c in cols if c["role"] == "latent")),
        "n_hidden_common_causes": sum(
            1 for c in cols if c["role"] == "latent" and c["name"] in refs["treatment"]
            and c["name"] in (refs["outcome"] | refs["effect"])
        ),
        "is_null_hte": bool(_is_null_hte(prog, mech["s"]["effect"])),
        "link": prog["link"],
        "scale": {"logit": "logOR", "rd": "RD", "identity": "continuous", "cox": "logHR"}.get(
            prog["link"], prog["link"]
        ),
        "regime": prog["targets"]["regime"],
        "cell": prog["cell"],
        "missingness": ",".join(used) if used else "none",
        "column_names": names,
        "declared_roles": declared,
        "baseline_roles": [baseline_codes[i] for i in perm],
        "intercepts": {"treatment": mech["alpha"], "outcome": mech["beta"]},
    }
    if outcome_type != "binary":
        meta["outcome_type"] = outcome_type
    if outcome_type == "survival":
        meta["event_rate_realized"] = float(mech["event"].mean())
    out = {
        "X": X,
        "M": M,
        "t": mech["t"].astype(np.float32),
        "y": mech["y"].astype(np.float32),
        "true_propensity": mech["e"].astype(np.float32),
        "true_y0": y0,
        "true_y1": y1,
        "true_ite": (y1 - y0).astype(np.float32),
        "roles": roles,
        "meta": meta,
    }
    if include_conversion_effect:
        out["_conversion_effect"] = _conversion_effect(prog["link"], mech["tau"])
    if outcome_type == "survival":
        out["time"] = mech["time"].astype(np.float32)
        out["event"] = mech["event"].astype(np.float32)
    return out


def simulate_on_records(program: Mapping[str, Any], records: Mapping[str, Any],
                        rng: np.random.Generator | int | None = None, *,
                        observed_columns: Collection[str] | None = None,
                        include_conversion_effect: bool = False) -> dict[str, Any]:
    """Evaluate a ``kind: "record"`` program's mechanism over patient records.

    ``records`` maps documented column names to equal-length numeric arrays (NaN where missing;
    a pandas DataFrame works). Every ``requires`` column must be present; heavy-tailed
    ``requires`` entries are read on the ``log1p`` scale. Returns float64
    ``true_propensity``, ``true_y0``, ``true_y1``, ``true_ite = true_y1 - true_y0``,
    int8 ``t`` and ``y``, and ``meta`` (``program_sha256``, intercepts, achieved means).
    Intercepts are calibrated on these records.
    """
    prog = _normalize(program, observed_columns=observed_columns)
    if prog["kind"] != "record":
        raise ProgramError("simulate_on_records needs a program of kind 'record'")
    rng = _as_rng(rng)
    names = [r if isinstance(r, str) else r["name"] for r in prog["requires"]]
    log1p_cols = {r["name"] for r in prog["requires"] if not isinstance(r, str)}
    missing = [name for name in names if name not in records]
    if missing:
        raise ProgramError(f"records lack required column(s) {missing}")
    columns: dict[str, np.ndarray] = {}
    for name in names:
        try:
            columns[name] = np.asarray(records[name], dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ProgramError(f"record column {name!r} must be numeric") from exc
    if columns:
        n = next(iter(columns.values())).shape[0]
        if any(v.shape[0] != n for v in columns.values()):
            raise ProgramError("record columns must have equal length")
    elif hasattr(records, "shape"):
        n = int(records.shape[0])
    elif records:
        n = len(np.asarray(next(iter(records.values()))).reshape(-1))
    else:
        raise ProgramError("cannot infer the number of rows from empty records")
    if n < 2:
        raise ProgramError("simulate_on_records needs at least 2 rows")
    mech = _mechanism(prog, columns, n, rng, log1p_cols)
    outcome_type = mech["outcome_type"]
    y_arr = mech["y"].astype(np.int8) if outcome_type == "binary" else mech["y"].astype(np.float64)
    meta: dict[str, Any] = {
        "program_sha256": program_sha256(program),
        "tag": str((prog.get("meta") or {}).get("tag", "")),
        "intercepts": {"treatment": mech["alpha"], "outcome": mech["beta"]},
        "achieved": {"treat_rate": float(mech["e"].mean()), "control_risk": float(mech["p0"].mean()),
                     "ate": float((mech["p1"] - mech["p0"]).mean())},
        "is_null_hte": bool(_is_null_hte(prog, mech["s"]["effect"])),
    }
    if outcome_type != "binary":
        meta["outcome_type"] = outcome_type
    out = {
        "t": mech["t"].astype(np.int8),
        "y": y_arr,
        "true_propensity": mech["e"],
        "true_y0": mech["p0"],
        "true_y1": mech["p1"],
        "true_ite": mech["p1"] - mech["p0"],
        "meta": meta,
    }
    if include_conversion_effect:
        out["_conversion_effect"] = _conversion_effect(prog["link"], mech["tau"])
    if outcome_type == "survival":
        out["time"] = mech["time"].astype(np.float64)
        out["event"] = mech["event"].astype(np.int8)
        meta["achieved"]["event_rate"] = float(mech["event"].mean())
    return out
