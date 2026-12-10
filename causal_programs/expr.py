"""Typed expression trees over named columns.

Expressions are JSON dicts. Node forms:

* ``{"op": "col", "name": "x1"}`` reads a column, robustly scaled
  (:func:`causal_programs.numeric.robust_scale`): missing values take the observed
  median, counts and flagged heavy-tailed columns go through ``log1p``, values are
  winsorized at the 5th/95th percentiles and standardized. ``"level": j`` reads the
  indicator of level ``j`` of a categorical column instead.
* ``{"op": "missing", "name": "x1"}`` is the column's missingness indicator (0/1).
* ``{"op": "const", "value": v}``.
* unary ``{"op": <unary>, "arg": E, ...params}`` and binary
  ``{"op": <binary>, "args": [E, E], ...params}`` (see :data:`OPS`).
* ``{"op": "wsum", "terms": [{"w": w, "e": E}, ...]}``.
* ``{"op": "if", "cond": C, "then": E, "else": E}`` where ``C`` is a threshold
  ``{"op": "gt" | "lt", "arg": E, "q": quantile}`` or ``{"op": "and" | "or", "args": [C, ...]}``.

Semantics: every operator (unary, binary, ``wsum``) standardizes each argument to
mean 0 and SD 1 over the sample before applying its function (a constant argument
becomes 0); ``if`` uses its branches as they are, so constants matter only as
``then``/``else`` branches. Thresholds, knots, and centers are quantiles of the
argument's empirical distribution in the sample, so programs are scale-free.
:func:`evaluate` standardizes the final output of a mechanism slot.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .numeric import robust_scale, standardize
from .schema import ParamSpec, ProgramError, quantile_param

LEAF_OPS = ("col", "missing", "const")
STRUCTURAL_OPS = ("wsum", "if")
CONDITION_OPS = ("gt", "lt", "and", "or")


@dataclass(frozen=True)
class OpSpec:
    """A function operator: ``fn(*standardized_args, **params) -> ndarray``.

    ``arity`` is 1 (unary, node key ``arg``) or 2 (binary, node key ``args``).
    ``check`` optionally returns an error message for an invalid parameter combination.
    """

    name: str
    arity: int
    params: tuple[ParamSpec, ...]
    fn: Callable[..., np.ndarray]
    description: str
    formula: str = ""
    check: Callable[[Mapping[str, Any]], str | None] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arity": self.arity,
            "form": ('{"op": "%s", "arg": E%s}' if self.arity == 1 else '{"op": "%s", "args": [E, E]%s}')
            % (self.name, "".join(f', "{p.name}": ...' for p in self.params)),
            "params": [p.describe() for p in self.params],
            "formula": self.formula,
            "description": self.description,
        }


def _q(z: np.ndarray, q: float) -> float:
    return float(np.quantile(z, q))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la = np.log(np.logaddexp(0.0, np.clip(a, -50.0, 50.0)))
    lb = np.log(np.logaddexp(0.0, np.clip(b, -50.0, 50.0)))
    return np.tanh(la - lb)


def _band_check(params: Mapping[str, Any]) -> str | None:
    if not params["q_lo"] < params["q_hi"]:
        return "band needs q_lo < q_hi"
    return None


_Q = quantile_param("q")
_BUILTIN_OPS = (
    OpSpec("linear", 1, (), lambda z: z, "identity of the standardized argument", "z"),
    OpSpec("quad", 1, (), lambda z: z * z - float(np.mean(z * z)), "centered square (U shape)",
           "z^2 - mean(z^2)"),
    OpSpec("tanh", 1, (), np.tanh, "symmetric saturation", "tanh(z)"),
    OpSpec("hinge_pos", 1, (_Q,), lambda z, q: np.maximum(z - _q(z, q), 0.0),
           "zero below the knot, linear above", "max(z - Q_z(q), 0)"),
    OpSpec("hinge_neg", 1, (_Q,), lambda z, q: np.maximum(_q(z, q) - z, 0.0),
           "linear below the knot, zero above", "max(Q_z(q) - z, 0)"),
    OpSpec("step", 1, (_Q,), lambda z, q: (z > _q(z, q)).astype(np.float64),
           "threshold indicator", "[z > Q_z(q)]"),
    OpSpec("band", 1, (quantile_param("q_lo"), quantile_param("q_hi")),
           lambda z, q_lo, q_hi: ((z >= _q(z, q_lo)) & (z <= _q(z, q_hi))).astype(np.float64),
           "indicator of a quantile band (reference range)", "[Q_z(q_lo) <= z <= Q_z(q_hi)]",
           check=_band_check),
    OpSpec("saturating", 1,
           (ParamSpec("rate", "float", 0.1, 5.0, 0.05, description="saturation rate per SD"),),
           lambda z, rate: 1.0 - np.exp(-rate * np.maximum(z - _q(z, 0.05), 0.0)),
           "concave rise that saturates", "1 - exp(-rate * max(z - Q_z(0.05), 0))"),
    OpSpec("log1p", 1, (), lambda z: np.log1p(np.maximum(z, 0.0)),
           "log1p of the nonnegative part", "log1p(max(z, 0))"),
    OpSpec("abs", 1, (), np.abs, "absolute value (V shape)", "|z|"),
    OpSpec("rbf", 1,
           (_Q, ParamSpec("width", "float", 0.1, 4.0, 0.05, description="width in SD units")),
           lambda z, q, width: np.exp(-0.5 * ((z - _q(z, q)) / width) ** 2),
           "Gaussian bump around a quantile center", "exp(-0.5 * ((z - Q_z(q)) / width)^2)"),
    OpSpec("add", 2, (), lambda a, b: a + b, "sum of standardized arguments", "a + b"),
    OpSpec("mul", 2, (), lambda a, b: a * b, "product of standardized arguments (interaction)", "a * b"),
    OpSpec("min", 2, (), np.minimum, "elementwise minimum", "min(a, b)"),
    OpSpec("max", 2, (), np.maximum, "elementwise maximum", "max(a, b)"),
    OpSpec("ratio", 2, (), _ratio, "bounded log-ratio of positive parts",
           "tanh(log softplus(a) - log softplus(b))"),
)

#: Function operators by name (unary and binary). Plugins add ``plugin.<file>.<name>`` entries.
OPS: dict[str, OpSpec] = {spec.name: spec for spec in _BUILTIN_OPS}
BUILTIN_OP_NAMES = tuple(spec.name for spec in _BUILTIN_OPS)

#: Structural node forms, documented for the catalog.
STRUCTURAL_DOCS = {
    "col": ('{"op": "col", "name": NAME} or {"op": "col", "name": NAME, "level": j}',
            ("robustly scaled column (median-imputed, log1p for counts and heavy-tailed columns, "
             "winsorized at the 5th/95th percentiles, standardized); with level, the indicator of "
             "categorical level j (required for categorical columns, not allowed otherwise)")),
    "missing": ('{"op": "missing", "name": NAME}', "1 where the column is missing, else 0"),
    "const": ('{"op": "const", "value": v}',
              ("constant; its value matters only as a then/else branch of if (anywhere else an "
               "operator standardizes it to 0, and the canonical form stores 0)")),
    "wsum": ('{"op": "wsum", "terms": [{"w": w, "e": E}, ...]}',
             "sum of w_i * standardized(E_i); at least one term"),
    "if": ('{"op": "if", "cond": C, "then": E, "else": E}',
           "then where C holds, else elsewhere; branches are used unstandardized"),
    "gt": ('{"op": "gt", "arg": E, "q": quantile}', "condition E > Q_E(q)"),
    "lt": ('{"op": "lt", "arg": E, "q": quantile}', "condition E < Q_E(q)"),
    "and": ('{"op": "and", "args": [C, C, ...]}', "all conditions hold (two or more)"),
    "or": ('{"op": "or", "args": [C, C, ...]}', "any condition holds (two or more)"),
}


class _Evaluator:
    def __init__(self, columns: Mapping[str, Any], n: int, log1p_columns: Collection[str]):
        self.columns = columns
        self.n = n
        self.log1p = frozenset(log1p_columns)
        self._cache: dict[tuple[str, Any], np.ndarray] = {}

    def raw(self, name: str) -> np.ndarray:
        key = (name, "__raw__")
        if key not in self._cache:
            if name not in self.columns:
                raise ProgramError(f"expression reads unknown column {name!r}")
            try:
                arr = np.asarray(self.columns[name], dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise ProgramError(f"column {name!r} must be numeric") from exc
            if arr.shape != (self.n,):
                raise ProgramError(f"column {name!r} has {arr.shape[0]} rows, expected {self.n}")
            self._cache[key] = arr
        return self._cache[key]

    def col(self, name: str, level: int | None) -> np.ndarray:
        key = (name, level)
        if key not in self._cache:
            raw = self.raw(name)
            if level is None:
                self._cache[key] = robust_scale(raw, log1p=name in self.log1p)
            else:
                ind = np.where(np.isfinite(raw), (raw == level).astype(np.float64), np.nan)
                self._cache[key] = robust_scale(ind)
        return self._cache[key]

    def missing(self, name: str) -> np.ndarray:
        return (~np.isfinite(self.raw(name))).astype(np.float64)

    def node(self, e: Any) -> np.ndarray:
        if not isinstance(e, Mapping) or not isinstance(e.get("op"), str):
            raise ProgramError(f"expression node must be a dict with an 'op', got {e!r}")
        op = e["op"]
        if op == "col":
            level = e.get("level")
            return self.col(e["name"], None if level is None else int(level))
        if op == "missing":
            return self.missing(e["name"])
        if op == "const":
            return np.full(self.n, float(e["value"]))
        if op == "wsum":
            out = np.zeros(self.n)
            for term in e["terms"]:
                out = out + float(term["w"]) * standardize(self.node(term["e"]))
            return out
        if op == "if":
            mask = self.cond(e["cond"])
            return np.where(mask, self.node(e["then"]), self.node(e["else"]))
        spec = OPS.get(op)
        if spec is None:
            raise ProgramError(f"unknown op {op!r}")
        params = {p.name: e[p.name] for p in spec.params}
        if spec.arity == 1:
            args = [standardize(self.node(e["arg"]))]
        else:
            args = [standardize(self.node(a)) for a in e["args"]]
        out = np.asarray(spec.fn(*args, **params), dtype=np.float64)
        if out.shape != (self.n,):
            raise ProgramError(f"op {op!r} returned shape {out.shape}, expected ({self.n},)")
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def cond(self, c: Any) -> np.ndarray:
        if not isinstance(c, Mapping):
            raise ProgramError(f"condition must be a dict, got {c!r}")
        op = c.get("op")
        if op in ("gt", "lt"):
            v = self.node(c["arg"])
            thr = float(np.quantile(v, float(c["q"])))
            return v > thr if op == "gt" else v < thr
        if op in ("and", "or"):
            parts = [self.cond(a) for a in c["args"]]
            return np.logical_and.reduce(parts) if op == "and" else np.logical_or.reduce(parts)
        raise ProgramError(f"unknown condition op {op!r}")


def evaluate(expr: Mapping[str, Any], columns: Mapping[str, Any], *, n: int | None = None,
             log1p_columns: Collection[str] = (), standardize_output: bool = True) -> np.ndarray:
    """Evaluate an expression over ``columns`` (name -> 1-D array, NaN where missing).

    ``log1p_columns`` names the sources read on the ``log1p`` scale (count types and
    flagged heavy-tailed columns). Categorical columns are passed as level codes.
    ``n`` is needed only when ``columns`` is empty. The result is a float64 array,
    standardized (mean 0, SD 1, or zeros if constant) unless ``standardize_output`` is
    False. The expression is assumed valid; see :func:`causal_programs.program.validate`.
    """
    if n is None:
        if not columns:
            raise ProgramError("evaluate needs n when no columns are given")
        n = int(np.asarray(next(iter(columns.values()))).reshape(-1).shape[0])
    out = _Evaluator(columns, int(n), log1p_columns).node(expr)
    return standardize(out) if standardize_output else out


def iter_refs(e: Any):
    """Yield ``(op, name)`` for every ``col`` and ``missing`` leaf of an expression."""
    if not isinstance(e, Mapping):
        return
    op = e.get("op")
    if op in ("col", "missing"):
        yield op, e.get("name")
        return
    for key in ("arg", "cond", "then", "else"):
        if key in e:
            yield from iter_refs(e[key])
    for a in e.get("args", ()) or ():
        yield from iter_refs(a)
    for term in e.get("terms", ()) or ():
        if isinstance(term, Mapping):
            yield from iter_refs(term.get("e"))
