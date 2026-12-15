"""A hierarchical, simplicity-weighted grammar over causal programs with exact description length.

Manifest (schema ``causal_grammar_v1``)::

    {"schema": "causal_grammar_v1", "name": "...",
     "grammar_weight": 1.0,                    # top-level weight of the grammar branch
     "macros": [{"name": "sparse_oci", "weight": 0.2},                  # external generator
                {"name": "burned_7", "weight": 0.05, "program": {...}}], # named program
     "base": {<hyperparameters>},
     "regimes": [{"name": "simple", "weight": 0.5, <hyperparameter overrides>}, ...]}

Each regime's hyperparameters are ``base`` deep-merged with the regime's overrides (a
``null`` override deletes a key). Hyperparameter blocks:

* ``roles``: for each of confounder, dual, modifier, prognostic, instrument, noise a
  beta-geometric ``{"a", "b", "max"}``: ``P(K = k) = B(a + 1, b + k) / B(a, b)`` (a
  geometric count whose success probability is Beta(a, b)), renormalized over
  ``0..max`` when ``max`` is set (``max`` may be null for role counts). Counts are drawn
  independently and conditioned on at least one non-noise column.
* ``types``: ``{"alpha": {type: a}, "params": {type: {param: GRID}}, "heavy_tailed_prob": p}``.
  Column types form a Dirichlet-multinomial sequence over the columns (in canonical
  role order); each type parameter is drawn from its grid; for types where the flag
  matters, ``heavy_tailed`` is Bernoulli(p).
* ``factors``: ``{"rank": BG, "loading_scale": GRID}`` (loading scale only when rank > 0).
* ``missingness``: ``{"alpha": {mechanism: a}, "rate": GRID, "strength": GRID}``; the
  mechanisms form a Dirichlet-multinomial sequence (``mar`` is excluded, exactly, when
  there is a single column); rates for non-``none``, strengths for ``mar``/``mnar``,
  and a ``mar`` driver uniform over the other columns.
* ``link``, ``effect_regime``: fixed categorical probabilities.
* ``targets``: GRIDs ``treat_rate``, ``control_risk``, ``treat_strength``,
  ``outcome_strength``, ``effect_size`` (logit/cloglog/probit), ``effect_size_rd``,
  ``hte_ratio``; a target is drawn only when the canonical form keeps it.
* ``expressions``: ``max_depth``; ``leaf_alpha`` over ``col``/``missing``/``const``;
  ``op_alpha`` over enabled function ops, ``wsum``, and ``if`` (plugin ops only when
  named here); optional ``leaf_prior {"a", "b"}``; ``params`` ``{op: {param: GRID}}``;
  ``wsum {"min_terms", "extra_terms": BG, "weight": GRID}``; ``const`` GRID (values of
  ``if`` branches); ``cond {"alpha": {threshold, and, or}, "direction_alpha": {gt, lt},
  "q": GRID, "extra_children": BG}``.

A GRID is ``{"grid": [values], "probs": [optional probabilities]}`` (uniform without
``probs``); values must be on the language's quantization. When a program is scored, a
value off a grid but within the grid's range (its smallest to largest value) is scored as
the nearest grid value (the lower one on a tie); a value outside the range is out of
support.

Expression process. For each slot (treatment, outcome, effect) whose eligible columns
(treatment: confounder/dual/instrument; outcome: confounder/dual/prognostic; effect:
modifier/dual) are non-empty, and except the effect slot under the null regime (both
forced to ``const 0``), a tree is grown from depth 0. At depth < ``max_depth`` a node is
a leaf with probability ``rho`` (``rho ~ Beta(leaf_prior)``, default
``Beta(sum leaf_alpha, sum op_alpha)``, which makes the two-stage choice identical to a
single Dirichlet over all productions); at ``max_depth`` it is a leaf. Leaf kinds share
``theta_leaf ~ Dirichlet(leaf_alpha)`` and internal productions share
``theta_op ~ Dirichlet(op_alpha)`` across all nodes of the program, so their counts are
Dirichlet-multinomial. A leaf picks a column uniformly among the slot's eligible
columns (and a categorical level uniformly); a ``const`` draws a value only as an
``if`` branch (else 0). ``wsum`` has ``min_terms + K`` terms (K beta-geometric) with
grid weights. ``if`` draws a condition: a kind from a shared Dirichlet over
threshold/and/or, ``and``/``or`` having ``2 + K`` threshold children; each threshold's
direction from a shared Dirichlet over gt/lt and its quantile from the grid. Operator
parameters are independent grid draws, renormalized over valid combinations when the
operator constrains them (``band``: ``q_lo < q_hi``).

:func:`description_length` is the exact ``-log2`` probability of the canonical program
under this process: the log-sum-exp over regimes of ``pi_c * P(program | c)``, times the
grammar branch's top-level weight, plus the mass of any named program with the same
canonical hash. :func:`sample_program` runs the process literally (it draws the Dirichlet
production, type, mechanism, and condition probabilities and the Beta leaf probability,
then the choices given them; truncated counts come from their exact renormalized
beta-geometric pmfs), so its sampling distribution matches ``2^-(DL - top bits)``.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import lgamma
from pathlib import Path
from typing import Any

import numpy as np

from .expr import LEAF_OPS, OPS, OpSpec
from .program import canonicalize, effect_size_relevant
from .schema import (
    BINARY_LINKS,
    COLUMN_TYPES,
    CONST_PARAM,
    FACTOR_PARAMS,
    GRAMMAR_ROLES,
    GRAMMAR_SCHEMA,
    LEVEL_PARAM,
    LINKS,
    MAX_COLUMNS,
    MAX_DEPTH,
    MAX_NODES,
    MISSING_MECHANISMS,
    MISSING_PARAMS,
    PROGRAM_SCHEMA,
    QUANTILE_PARAM,
    RD_MAX_EFFECT_SIZE,
    REGIMES,
    SLOT_ELIGIBLE_ROLES,
    SLOTS,
    TARGET_PARAMS,
    WEIGHT_PARAM,
    ParamSpec,
    ProgramError,
    is_number,
)

LN2 = math.log(2.0)
COMPONENTS = ("top", "regime", "roles", "types", "factors", "missingness", "link", "effect_regime",
              "expressions", "params", "named")
#: Breakdown keys of :func:`mechanism_description_length`.
MECHANISM_COMPONENTS = ("regime", "link", "effect_regime", "expressions", "params")
_REGIME_COMPONENTS = ("roles", "types", "factors", "missingness", "link", "effect_regime",
                      "expressions", "params")
_HYPER_KEYS = ("roles", "types", "factors", "missingness", "link", "effect_regime", "targets",
               "expressions")
_CONST_ZERO = {"op": "const", "value": 0.0}
_MAX_SAMPLED_COUNT = MAX_COLUMNS

__all__ = [
    "COMPONENTS",
    "MECHANISM_COMPONENTS",
    "DLResult",
    "Grammar",
    "GrammarError",
    "description_length",
    "dl_quantiles",
    "grammar_sha256",
    "mechanism_description_length",
    "sample",
    "sample_program",
]


class GrammarError(ValueError):
    """A grammar manifest is not valid."""


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------


def _lbeta(a: float, b: float) -> float:
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _logsumexp(values: Sequence[float]) -> float:
    m = max(values)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in values))


def _dm_logp(counts: Mapping[str, int], alpha: Mapping[str, float]) -> float:
    """Log probability of one ordered sequence with these counts under a Dirichlet-multinomial."""
    n = sum(counts.values())
    if n == 0:
        return 0.0
    total = sum(alpha.values())
    lp = lgamma(total) - lgamma(total + n)
    for key, c in counts.items():
        if c:
            lp += lgamma(alpha[key] + c) - lgamma(alpha[key])
    return lp


def _dirichlet(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dirichlet draw (numpy's generator handles small concentrations)."""
    if len(alpha) == 1:
        return np.ones(1)
    return rng.dirichlet(alpha)


def _categorical(p: np.ndarray, rng: np.random.Generator) -> int:
    c = np.cumsum(p)
    idx = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
    return min(idx, len(p) - 1)


def _num(spec: Mapping[str, Any], key: str, where: str, *, positive: bool = True) -> float:
    value = spec.get(key)
    if not is_number(value) or not math.isfinite(float(value)) or (positive and value <= 0):
        raise GrammarError(f"{where}: {key} must be a positive finite number, got {value!r}")
    return float(value)


def _keys(spec: Any, required: Sequence[str], optional: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise GrammarError(f"{where}: expected an object")
    missing = [k for k in required if k not in spec]
    if missing:
        raise GrammarError(f"{where}: missing key(s) {missing}")
    unknown = sorted(set(spec) - set(required) - set(optional))
    if unknown:
        raise GrammarError(f"{where}: unknown key(s) {unknown}")
    return spec


def _weights(spec: Any, allowed: Sequence[str], where: str, *, probabilities: bool) -> dict[str, float]:
    """Positive weights keyed by allowed names, in ``allowed`` order (zero weights dropped
    for fixed categorical probabilities)."""
    _keys(spec, (), allowed, where)
    out: dict[str, float] = {}
    for key in allowed:
        if key not in spec:
            continue
        value = spec[key]
        if not is_number(value) or not math.isfinite(float(value)) or value < 0 or (
                not probabilities and value == 0):
            raise GrammarError(f"{where}: {key} must be a {'nonnegative' if probabilities else 'positive'} "
                               f"finite number, got {value!r}")
        if value > 0:
            out[key] = float(value)
    if not out:
        raise GrammarError(f"{where}: needs at least one positive entry")
    if probabilities:
        total = sum(out.values())
        out = {k: v / total for k, v in out.items()}
    return out


class _Grid:
    """A finite distribution over quantized parameter values."""

    def __init__(self, spec: Any, param: ParamSpec, where: str):
        _keys(spec, ("grid",), ("probs",), where)
        raw = spec["grid"]
        if not isinstance(raw, list) or not raw:
            raise GrammarError(f"{where}: grid must be a non-empty list")
        try:
            values = [param.quantize(v, where) for v in raw]
        except ProgramError as exc:
            raise GrammarError(str(exc)) from exc
        if len(set(values)) != len(values):
            raise GrammarError(f"{where}: grid values must be distinct")
        probs = spec.get("probs")
        if probs is None:
            p = np.full(len(values), 1.0 / len(values))
        else:
            if not isinstance(probs, list) or len(probs) != len(values) or not all(
                    is_number(x) and math.isfinite(float(x)) and x > 0 for x in probs):
                raise GrammarError(f"{where}: probs must list one positive number per grid value")
            p = np.asarray(probs, dtype=np.float64)
            p = p / p.sum()
        self.values = values
        self.probs = p
        self._logp = {v: math.log(float(pi)) for v, pi in zip(values, p)}
        self._sorted = sorted(values)

    def snap(self, value: Any) -> int | float | None:
        """The grid value that scores ``value``: ``value`` itself when it is on the grid, the
        nearest grid value (the lower one on a tie) when it lies within the grid's range,
        else None."""
        if not is_number(value) or not math.isfinite(float(value)):
            return None
        if value in self._logp:
            return value
        lo, hi = self._sorted[0], self._sorted[-1]
        if value < lo or value > hi:
            return None
        i = bisect.bisect_left(self._sorted, value)
        below, above = self._sorted[i - 1], self._sorted[i]
        return below if float(value) - below <= above - float(value) + 1e-12 else above

    def logp(self, value: Any) -> float | None:
        v = self.snap(value)
        return None if v is None else self._logp[v]

    def sample(self, rng: np.random.Generator) -> Any:
        return self.values[_categorical(self.probs, rng)]


class _BetaGeom:
    """Beta-geometric count: ``P(K = k) = B(a + 1, b + k) / B(a, b)``, optionally truncated."""

    def __init__(self, spec: Any, where: str, *, require_max: bool = False, max_cap: int | None = None):
        _keys(spec, ("a", "b"), ("max",), where)
        self.a = _num(spec, "a", where)
        self.b = _num(spec, "b", where)
        mx = spec.get("max")
        if mx is None:
            if require_max:
                raise GrammarError(f"{where}: max is required")
            self.max = None
            self._table = None
        else:
            if not isinstance(mx, int) or isinstance(mx, bool) or mx < 0:
                raise GrammarError(f"{where}: max must be a nonnegative integer")
            if max_cap is not None and mx > max_cap:
                raise GrammarError(f"{where}: max must be at most {max_cap}")
            self.max = mx
            raw = [_lbeta(self.a + 1.0, self.b + k) - _lbeta(self.a, self.b) for k in range(mx + 1)]
            z = _logsumexp(raw)
            self._table = [v - z for v in raw]
            self._probs = np.exp(np.asarray(self._table))

    def logp(self, k: Any) -> float | None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            return None
        if self._table is not None:
            return self._table[k] if k <= self.max else None
        return _lbeta(self.a + 1.0, self.b + k) - _lbeta(self.a, self.b)

    def sample(self, rng: np.random.Generator) -> int:
        """Truncated counts come from the exact renormalized pmf; unbounded counts from the
        hierarchical draw ``p ~ Beta(a, b)``, ``K ~ Geometric(p)`` (failures before success)."""
        if self._table is not None:
            return _categorical(self._probs, rng)
        p = float(rng.beta(self.a, self.b))
        if p >= 1.0:
            return 0
        k = math.floor(math.log1p(-rng.random()) / math.log1p(-p)) if p > 0.0 else math.inf
        if k > _MAX_SAMPLED_COUNT:
            raise GrammarError("an unbounded beta-geometric count exceeded the language limit; set max")
        return int(k)


class _ParamJoint:
    """Joint distribution of one operator's parameters: independent grids, renormalized over
    the combinations the operator's ``check`` accepts."""

    def __init__(self, spec: OpSpec, grids: Mapping[str, _Grid], where: str):
        self.names = [p.name for p in spec.params]
        self.grids = grids
        self._combos: dict[tuple, float] | None = None
        if spec.check is not None and self.names:
            pools = [grids[name].values for name in self.names]
            size = math.prod(len(p) for p in pools)
            if size > 200000:
                raise GrammarError(f"{where}: too many parameter combinations ({size})")
            combos, lps = [], []
            for vals in itertools.product(*pools):
                if spec.check(dict(zip(self.names, vals))) is None:
                    combos.append(vals)
                    lps.append(sum(grids[nm].logp(v) for nm, v in zip(self.names, vals)))
            if not combos:
                raise GrammarError(f"{where}: no valid parameter combination on the grids")
            z = _logsumexp(lps)
            self._combos = {c: lp - z for c, lp in zip(combos, lps)}
            self._list = combos
            self._probs = np.exp(np.asarray(lps) - z)

    def logp(self, node: Mapping[str, Any]) -> float | None:
        """Each parameter is scored at its grid's snapped value (:meth:`_Grid.snap`); None when a
        value is outside its grid's range or the snapped combination is not a valid one."""
        vals = tuple(self.grids[name].snap(node.get(name)) for name in self.names)
        if any(v is None for v in vals):
            return None
        if self._combos is not None:
            return self._combos.get(vals)
        return sum(self.grids[name].logp(v) for name, v in zip(self.names, vals))

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        if self._combos is not None:
            return dict(zip(self.names, self._list[_categorical(self._probs, rng)]))
        return {name: self.grids[name].sample(rng) for name in self.names}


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


# --------------------------------------------------------------------------
# One regime: sampler and exact log probability, side by side
# --------------------------------------------------------------------------


@dataclass
class _Counts:
    leaf_dec: int = 0
    op_dec: int = 0
    leaf: Counter = field(default_factory=Counter)
    op: Counter = field(default_factory=Counter)
    cond: Counter = field(default_factory=Counter)
    dirs: Counter = field(default_factory=Counter)
    struct: float = 0.0
    params: float = 0.0


@dataclass
class _Draws:
    rho: float
    leaf: np.ndarray
    op: np.ndarray | None
    cond: np.ndarray | None
    dirs: np.ndarray | None


class _Regime:
    def __init__(self, name: str, weight: float, spec: Mapping[str, Any]):
        self.name = name
        self.weight = weight
        where = f"regime {name!r}"
        _keys(spec, _HYPER_KEYS, (), where)
        self._init_roles(spec["roles"], f"{where}.roles")
        self._init_types(spec["types"], f"{where}.types")
        fs = _keys(spec["factors"], ("rank",), ("loading_scale",), f"{where}.factors")
        self.rank = _BetaGeom(fs["rank"], f"{where}.factors.rank", require_max=True,
                              max_cap=int(FACTOR_PARAMS["factors"].hi))
        self.loading = None
        if self.rank.max > 0:
            if "loading_scale" not in fs:
                raise GrammarError(f"{where}.factors: loading_scale is required when rank can exceed 0")
            self.loading = _Grid(fs["loading_scale"], FACTOR_PARAMS["loading_scale"],
                                 f"{where}.factors.loading_scale")
        self._init_missing(spec["missingness"], f"{where}.missingness")
        self.link = _weights(spec["link"], LINKS, f"{where}.link", probabilities=True)
        self.effect_regime = _weights(spec["effect_regime"], REGIMES, f"{where}.effect_regime",
                                      probabilities=True)
        self._init_targets(spec["targets"], f"{where}.targets")
        self._init_expressions(spec["expressions"], f"{where}.expressions")

    # ---- construction ---------------------------------------------------

    def _init_roles(self, spec: Any, where: str) -> None:
        _keys(spec, GRAMMAR_ROLES, (), where)
        self.roles = {r: _BetaGeom(spec[r], f"{where}.{r}") for r in GRAMMAR_ROLES}
        p_none = math.prod(math.exp(self.roles[r].logp(0)) for r in GRAMMAR_ROLES if r != "noise")
        if p_none >= 1.0 - 1e-15:
            raise GrammarError(f"{where}: at least one non-noise role must allow a positive count")
        self.log_active = math.log1p(-p_none)

    def _init_types(self, spec: Any, where: str) -> None:
        _keys(spec, ("alpha",), ("params", "heavy_tailed_prob"), where)
        self.type_alpha = _weights(spec["alpha"], tuple(COLUMN_TYPES), f"{where}.alpha", probabilities=False)
        self.type_names = list(self.type_alpha)
        self.type_alpha_arr = np.array([self.type_alpha[t] for t in self.type_names])
        params = spec.get("params", {})
        _keys(params, (), tuple(COLUMN_TYPES), f"{where}.params")
        self.type_params: dict[str, dict[str, _Grid]] = {}
        for t in self.type_names:
            ctype = COLUMN_TYPES[t]
            if not ctype.params:
                continue
            tspec = _keys(params.get(t, {}), tuple(p.name for p in ctype.params), (), f"{where}.params.{t}")
            self.type_params[t] = {p.name: _Grid(tspec[p.name], p, f"{where}.params.{t}.{p.name}")
                                   for p in ctype.params}
        hp = spec.get("heavy_tailed_prob", 0.0)
        if not is_number(hp) or not 0.0 <= hp <= 1.0:
            raise GrammarError(f"{where}: heavy_tailed_prob must be in [0, 1]")
        self.heavy_prob = float(hp)

    def _init_missing(self, spec: Any, where: str) -> None:
        _keys(spec, ("alpha",), ("rate", "strength"), where)
        self.miss_alpha = _weights(spec["alpha"], MISSING_MECHANISMS, f"{where}.alpha", probabilities=False)
        if all(m == "mar" for m in self.miss_alpha):
            raise GrammarError(f"{where}: a mechanism other than mar must be enabled")
        self.miss_names = list(self.miss_alpha)
        self.miss_alpha_arr = np.array([self.miss_alpha[m] for m in self.miss_names])
        self.miss_rate = self.miss_strength = None
        if set(self.miss_alpha) - {"none"}:
            if "rate" not in spec:
                raise GrammarError(f"{where}: rate grid is required")
            self.miss_rate = _Grid(spec["rate"], MISSING_PARAMS["rate"], f"{where}.rate")
        if set(self.miss_alpha) & {"mar", "mnar"}:
            if "strength" not in spec:
                raise GrammarError(f"{where}: strength grid is required")
            self.miss_strength = _Grid(spec["strength"], MISSING_PARAMS["strength"], f"{where}.strength")

    def _init_targets(self, spec: Any, where: str) -> None:
        keys = ("treat_rate", "control_risk", "control_mean", "noise_sd", "event_rate",
                "weibull_shape", "censor_dependence", "treat_strength", "outcome_strength",
                "effect_size", "effect_size_rd", "hte_ratio")
        req = ["treat_rate", "treat_strength", "outcome_strength"]
        if set(self.link) & set(BINARY_LINKS):
            req.append("control_risk")
        _keys(spec, tuple(req), keys, where)
        need: set[str] = set()
        if "identity" in self.link:
            need.update(("control_mean", "noise_sd"))
        if "cox" in self.link:
            need.update(("event_rate", "weibull_shape", "censor_dependence"))
        effect_regimes = set(self.effect_regime) - {"null"}
        if effect_regimes and set(self.link) - {"rd"}:
            need.add("effect_size")
        if effect_regimes and "rd" in self.link:
            need.add("effect_size_rd")
        if set(self.effect_regime) & {"benefit", "harm"}:
            need.add("hte_ratio")
        missing = sorted(need - set(spec))
        if missing:
            raise GrammarError(f"{where}: missing grid(s) {missing}")
        self.targets: dict[str, _Grid] = {}
        for key in keys:
            if key in spec:
                param = TARGET_PARAMS["effect_size" if key == "effect_size_rd" else key]
                self.targets[key] = _Grid(spec[key], param, f"{where}.{key}")
        if "effect_size_rd" in self.targets and max(self.targets["effect_size_rd"].values) > RD_MAX_EFFECT_SIZE:
            raise GrammarError(f"{where}: effect_size_rd values must be at most {RD_MAX_EFFECT_SIZE:g}")

    def _init_expressions(self, spec: Any, where: str) -> None:
        _keys(spec, ("max_depth", "leaf_alpha"),
              ("op_alpha", "leaf_prior", "params", "wsum", "const", "cond"), where)
        depth = spec["max_depth"]
        if not isinstance(depth, int) or isinstance(depth, bool) or not 0 <= depth <= MAX_DEPTH:
            raise GrammarError(f"{where}: max_depth must be an integer in [0, {MAX_DEPTH}]")
        self.max_depth = depth
        self.leaf_alpha = _weights(spec["leaf_alpha"], LEAF_OPS, f"{where}.leaf_alpha", probabilities=False)
        self.leaf_names = list(self.leaf_alpha)
        self.leaf_alpha_arr = np.array([self.leaf_alpha[k] for k in self.leaf_names])
        op_spec = spec.get("op_alpha") or {}
        if not isinstance(op_spec, Mapping):
            raise GrammarError(f"{where}.op_alpha: expected an object")
        unknown = sorted(k for k in op_spec if k not in OPS and k not in ("wsum", "if"))
        if unknown:
            raise GrammarError(f"{where}.op_alpha: unknown op(s) {unknown} (load plugins first)")
        allowed = tuple(op_spec)
        self.op_alpha = _weights(op_spec, allowed, f"{where}.op_alpha", probabilities=False) if op_spec else {}
        self.op_names = list(self.op_alpha)
        self.op_alpha_arr = np.array([self.op_alpha[k] for k in self.op_names])
        self.has_ops = bool(self.op_alpha)
        lp = spec.get("leaf_prior")
        if lp is None:
            self.leaf_beta = (sum(self.leaf_alpha.values()), sum(self.op_alpha.values()) or 1.0)
        else:
            lp = _keys(lp, ("a", "b"), (), f"{where}.leaf_prior")
            self.leaf_beta = (_num(lp, "a", where), _num(lp, "b", where))
        params = spec.get("params") or {}
        _keys(params, (), tuple(OPS), f"{where}.params")
        self.op_params: dict[str, _ParamJoint] = {}
        for op in self.op_names:
            if op in ("wsum", "if"):
                continue
            ospec = OPS[op]
            pspec = _keys(params.get(op, {}), tuple(p.name for p in ospec.params), (), f"{where}.params.{op}")
            grids = {p.name: _Grid(pspec[p.name], p, f"{where}.params.{op}.{p.name}") for p in ospec.params}
            self.op_params[op] = _ParamJoint(ospec, grids, f"{where}.params.{op}")
        self.wsum_min = 0
        self.wsum_extra = self.wsum_weight = None
        if "wsum" in self.op_alpha:
            ws = _keys(spec.get("wsum"), ("min_terms", "extra_terms", "weight"), (), f"{where}.wsum")
            if not isinstance(ws["min_terms"], int) or ws["min_terms"] < 1:
                raise GrammarError(f"{where}.wsum: min_terms must be a positive integer")
            self.wsum_min = ws["min_terms"]
            self.wsum_extra = _BetaGeom(ws["extra_terms"], f"{where}.wsum.extra_terms", require_max=True)
            self.wsum_weight = _Grid(ws["weight"], WEIGHT_PARAM, f"{where}.wsum.weight")
        self.const_grid = None
        self.cond_alpha: dict[str, float] = {}
        self.dir_alpha: dict[str, float] = {}
        self.cond_q = self.cond_extra = None
        if "if" in self.op_alpha:
            if "const" in self.leaf_alpha:
                if "const" not in spec:
                    raise GrammarError(f"{where}: a const grid is required when if and const are enabled")
                self.const_grid = _Grid(spec["const"], CONST_PARAM, f"{where}.const")
            cs = _keys(spec.get("cond"), ("alpha", "direction_alpha", "q"), ("extra_children",), f"{where}.cond")
            self.cond_alpha = _weights(cs["alpha"], ("threshold", "and", "or"), f"{where}.cond.alpha",
                                       probabilities=False)
            self.dir_alpha = _weights(cs["direction_alpha"], ("gt", "lt"), f"{where}.cond.direction_alpha",
                                      probabilities=False)
            self.cond_q = _Grid(cs["q"], QUANTILE_PARAM, f"{where}.cond.q")
            if set(self.cond_alpha) & {"and", "or"}:
                if "extra_children" not in cs:
                    raise GrammarError(f"{where}.cond: extra_children is required with and/or")
                self.cond_extra = _BetaGeom(cs["extra_children"], f"{where}.cond.extra_children",
                                            require_max=True)
        self.cond_names = list(self.cond_alpha)
        self.cond_alpha_arr = np.array([self.cond_alpha[k] for k in self.cond_names]) if self.cond_names else None
        self.dir_names = list(self.dir_alpha)
        self.dir_alpha_arr = np.array([self.dir_alpha[k] for k in self.dir_names]) if self.dir_names else None
        worst = 3 * self._worst_nodes()
        if worst > MAX_NODES:
            raise GrammarError(f"{where}: programs could reach {worst} expression nodes (language limit "
                               f"{MAX_NODES}); lower max_depth or the wsum/cond maxima")

    def _worst_nodes(self) -> int:
        f = 1
        for _ in range(self.max_depth):
            best = 1
            for op in self.op_names:
                if op == "wsum":
                    best = max(best, 1 + (self.wsum_min + self.wsum_extra.max) * f)
                elif op == "if":
                    cond = 0
                    for kind in self.cond_names:
                        cond = max(cond, 1 + f if kind == "threshold" else 1 + (2 + self.cond_extra.max) * (1 + f))
                    best = max(best, 1 + cond + 2 * f)
                else:
                    best = max(best, 1 + OPS[op].arity * f)
            f = best
        return f

    # ---- sampling ---------------------------------------------------------

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        active = [r for r in GRAMMAR_ROLES if r != "noise"]
        while True:
            counts = {r: self.roles[r].sample(rng) for r in active}
            if sum(counts.values()) >= 1:
                break
        counts["noise"] = self.roles["noise"].sample(rng)
        if sum(counts.values()) > MAX_COLUMNS:
            raise GrammarError(f"sampled more than {MAX_COLUMNS} columns; set role maxima")
        theta_type = _dirichlet(self.type_alpha_arr, rng)
        columns: list[dict[str, Any]] = []
        for role in GRAMMAR_ROLES:
            for _ in range(counts[role]):
                t = self.type_names[_categorical(theta_type, rng)]
                col: dict[str, Any] = {"name": f"x{len(columns) + 1}", "type": t, "role": role}
                for pname, grid in self.type_params.get(t, {}).items():
                    col[pname] = grid.sample(rng)
                if COLUMN_TYPES[t].heavy_eligible and rng.random() < self.heavy_prob:
                    col["heavy_tailed"] = True
                columns.append(col)
        rank = self.rank.sample(rng)
        factors = {"factors": rank} if rank == 0 else {"factors": rank, "loading_scale": self.loading.sample(rng)}
        n_cols = len(columns)
        if n_cols == 1:
            while True:
                mech = self.miss_names[_categorical(_dirichlet(self.miss_alpha_arr, rng), rng)]
                if mech != "mar":
                    break
            mechs = [mech]
        else:
            theta_m = _dirichlet(self.miss_alpha_arr, rng)
            mechs = [self.miss_names[_categorical(theta_m, rng)] for _ in range(n_cols)]
        for j, (col, mech) in enumerate(zip(columns, mechs)):
            miss: dict[str, Any] = {"mechanism": mech}
            if mech != "none":
                miss["rate"] = self.miss_rate.sample(rng)
            if mech in ("mar", "mnar"):
                miss["strength"] = self.miss_strength.sample(rng)
            if mech == "mar":
                others = [c["name"] for k, c in enumerate(columns) if k != j]
                miss["driver"] = others[int(rng.integers(len(others)))]
            col["missing"] = miss
        link = list(self.link)[_categorical(np.array(list(self.link.values())), rng)]
        regime = list(self.effect_regime)[_categorical(np.array(list(self.effect_regime.values())), rng)]
        draws = _Draws(
            rho=float(rng.beta(*self.leaf_beta)) if self.has_ops and self.max_depth > 0 else 1.0,
            leaf=_dirichlet(self.leaf_alpha_arr, rng),
            op=_dirichlet(self.op_alpha_arr, rng) if self.has_ops else None,
            cond=_dirichlet(self.cond_alpha_arr, rng) if self.cond_names else None,
            dirs=_dirichlet(self.dir_alpha_arr, rng) if self.dir_names else None,
        )
        exprs: dict[str, Any] = {}
        for slot in SLOTS:
            eligible = [c for c in columns if c["role"] in SLOT_ELIGIBLE_ROLES[slot]]
            if not eligible or (slot == "effect" and regime == "null"):
                exprs[slot] = dict(_CONST_ZERO)
            else:
                exprs[slot] = self._sample_expr(draws, eligible, 0, False, rng)
        targets: dict[str, Any] = {"regime": regime,
                                   "treat_rate": self.targets["treat_rate"].sample(rng)}
        if link in BINARY_LINKS:
            targets["control_risk"] = self.targets["control_risk"].sample(rng)
        elif link == "identity":
            targets["control_mean"] = self.targets["control_mean"].sample(rng)
            targets["noise_sd"] = self.targets["noise_sd"].sample(rng)
        else:  # cox
            targets["event_rate"] = self.targets["event_rate"].sample(rng)
            targets["weibull_shape"] = self.targets["weibull_shape"].sample(rng)
            targets["censor_dependence"] = self.targets["censor_dependence"].sample(rng)
        if exprs["treatment"]["op"] != "const":
            targets["treat_strength"] = self.targets["treat_strength"].sample(rng)
        if exprs["outcome"]["op"] != "const":
            targets["outcome_strength"] = self.targets["outcome_strength"].sample(rng)
        effect_const = exprs["effect"]["op"] == "const"
        if effect_size_relevant(regime, effect_const):
            targets["effect_size"] = self.targets["effect_size_rd" if link == "rd" else "effect_size"].sample(rng)
        if regime in ("benefit", "harm") and not effect_const:
            targets["hte_ratio"] = self.targets["hte_ratio"].sample(rng)
        return {"schema": PROGRAM_SCHEMA, "kind": "tabular", "cell": "primary", "columns": columns,
                "factors": factors, **exprs, "link": link, "targets": targets}

    def _sample_expr(self, d: _Draws, eligible: list[dict[str, Any]], depth: int, branch: bool,
                     rng: np.random.Generator) -> dict[str, Any]:
        leaf = True
        if depth < self.max_depth and self.has_ops:
            leaf = rng.random() < d.rho
        if leaf:
            kind = self.leaf_names[_categorical(d.leaf, rng)]
            if kind == "const":
                return {"op": "const", "value": self.const_grid.sample(rng) if branch else 0.0}
            col = eligible[int(rng.integers(len(eligible)))]
            node: dict[str, Any] = {"op": kind, "name": col["name"]}
            if kind == "col" and col["type"] == "categorical":
                node["level"] = int(rng.integers(col["levels"]))
            return node
        op = self.op_names[_categorical(d.op, rng)]
        if op == "wsum":
            k = self.wsum_min + self.wsum_extra.sample(rng)
            terms = []
            for _ in range(k):
                w = self.wsum_weight.sample(rng)
                terms.append({"w": w, "e": self._sample_expr(d, eligible, depth + 1, False, rng)})
            return {"op": "wsum", "terms": terms}
        if op == "if":
            cond = self._sample_cond(d, eligible, depth, rng)
            then = self._sample_expr(d, eligible, depth + 1, True, rng)
            other = self._sample_expr(d, eligible, depth + 1, True, rng)
            return {"op": "if", "cond": cond, "then": then, "else": other}
        node = {"op": op, **self.op_params[op].sample(rng)}
        if OPS[op].arity == 1:
            node["arg"] = self._sample_expr(d, eligible, depth + 1, False, rng)
        else:
            node["args"] = [self._sample_expr(d, eligible, depth + 1, False, rng) for _ in range(OPS[op].arity)]
        return node

    def _sample_threshold(self, d: _Draws, eligible: list[dict[str, Any]], depth: int,
                          rng: np.random.Generator) -> dict[str, Any]:
        direction = self.dir_names[_categorical(d.dirs, rng)]
        arg = self._sample_expr(d, eligible, depth + 1, False, rng)
        return {"op": direction, "arg": arg, "q": self.cond_q.sample(rng)}

    def _sample_cond(self, d: _Draws, eligible: list[dict[str, Any]], depth: int,
                     rng: np.random.Generator) -> dict[str, Any]:
        kind = self.cond_names[_categorical(d.cond, rng)]
        if kind == "threshold":
            return self._sample_threshold(d, eligible, depth, rng)
        n = 2 + self.cond_extra.sample(rng)
        return {"op": kind, "args": [self._sample_threshold(d, eligible, depth, rng) for _ in range(n)]}

    # ---- exact log probability ---------------------------------------------

    def logp(self, prog: Mapping[str, Any]) -> tuple[dict[str, float] | None, list[str]]:
        """Natural-log probability components of a canonical program (None if outside support)."""
        reasons: list[str] = []
        if prog["kind"] != "tabular":
            return None, ["kind 'record' programs are outside the grammar"]
        if prog["cell"] != "primary":
            return None, [f"cell {prog['cell']!r} is outside the grammar (primary only)"]
        comp = dict.fromkeys(_REGIME_COMPONENTS, 0.0)
        cols = prog["columns"]
        counts = Counter(c["role"] for c in cols)
        if counts.get("latent"):
            reasons.append("latent columns are outside the grammar")
        for role in GRAMMAR_ROLES:
            lp = self.roles[role].logp(counts.get(role, 0))
            if lp is None:
                reasons.append(f"{counts.get(role, 0)} {role} columns exceed max {self.roles[role].max}")
            else:
                comp["roles"] += lp
        comp["roles"] -= self.log_active
        tcounts = Counter(c["type"] for c in cols)
        disabled = sorted(t for t in tcounts if t not in self.type_alpha)
        if disabled:
            reasons.append(f"column type(s) {disabled} not enabled")
        else:
            comp["types"] += _dm_logp(tcounts, self.type_alpha)
        for c in cols:
            for pname, grid in self.type_params.get(c["type"], {}).items():
                lp = grid.logp(c[pname])
                if lp is None:
                    reasons.append(f"column {c['name']}: {pname}={c[pname]!r} is outside the grammar grid's range")
                else:
                    comp["params"] += lp
            if COLUMN_TYPES[c["type"]].heavy_eligible:
                p = self.heavy_prob if c.get("heavy_tailed", False) else 1.0 - self.heavy_prob
                if p <= 0.0:
                    reasons.append(f"column {c['name']}: heavy_tailed={c.get('heavy_tailed', False)} has "
                                   f"probability 0")
                else:
                    comp["types"] += math.log(p)
        rank = prog["factors"]["factors"]
        lp = self.rank.logp(rank)
        if lp is None:
            reasons.append(f"factor rank {rank} exceeds max {self.rank.max}")
        else:
            comp["factors"] += lp
            if rank > 0:
                lp = self.loading.logp(prog["factors"]["loading_scale"])
                if lp is None:
                    reasons.append(f"loading_scale={prog['factors']['loading_scale']!r} is outside the grammar grid's range")
                else:
                    comp["params"] += lp
        self._logp_missing(cols, comp, reasons)
        if prog["link"] not in self.link:
            reasons.append(f"link {prog['link']!r} not enabled")
        else:
            comp["link"] += math.log(self.link[prog["link"]])
        regime = prog["targets"]["regime"]
        if regime not in self.effect_regime:
            reasons.append(f"effect regime {regime!r} not enabled")
        else:
            comp["effect_regime"] += math.log(self.effect_regime[regime])
        st = _Counts()
        for slot in SLOTS:
            eligible = {c["name"]: c for c in cols if c["role"] in SLOT_ELIGIBLE_ROLES[slot]}
            e = prog[slot]
            if not eligible or (slot == "effect" and regime == "null"):
                if e != _CONST_ZERO:
                    reasons.append(f"{slot}: with no eligible columns the grammar fixes the slot to const 0")
                continue
            self._walk(e, st, eligible, 0, False, reasons, slot)
        if self.has_ops and self.max_depth > 0:
            a, b = self.leaf_beta
            comp["expressions"] += _lbeta(a + st.leaf_dec, b + st.op_dec) - _lbeta(a, b)
        comp["expressions"] += _dm_logp(st.leaf, self.leaf_alpha) + st.struct
        if self.has_ops:
            comp["expressions"] += _dm_logp(st.op, self.op_alpha)
        if st.cond:
            comp["expressions"] += _dm_logp(st.cond, self.cond_alpha)
        if st.dirs:
            comp["expressions"] += _dm_logp(st.dirs, self.dir_alpha)
        comp["params"] += st.params
        tg = prog["targets"]
        for key in ("treat_rate", "control_risk", "control_mean", "noise_sd", "event_rate",
                    "weibull_shape", "censor_dependence", "treat_strength", "outcome_strength",
                    "effect_size", "hte_ratio"):
            if key not in tg:
                continue
            gkey = "effect_size_rd" if key == "effect_size" and prog["link"] == "rd" else key
            grid = self.targets.get(gkey)
            lp = None if grid is None else grid.logp(tg[key])
            if lp is None:
                reasons.append(f"targets: {key}={tg[key]!r} is outside the grammar grid's range")
            else:
                comp["params"] += lp
        if reasons:
            return None, reasons
        return comp, []

    def mechanism_logp(self, prog: Mapping[str, Any], column_levels: Mapping[str, int] | None = None
                       ) -> tuple[dict[str, float] | None, list[str]]:
        """Natural-log probability components of a canonical program's mechanism only.

        Link, effect regime, the three expression trees, and the target parameters, as in
        :meth:`logp`, with no role, column-type, factor, or missingness terms. Leaves choose
        among the slot's eligible columns: for tabular programs the declared columns whose
        role the slot reads (as in :meth:`logp`); for record programs every ``requires``
        entry, in every slot. A record program's level read costs ``log`` of the column's
        level count from ``column_levels`` (a level at or above it is out of support), or
        ``log(64)``, the range of the level parameter, for a column it does not list.
        """
        reasons: list[str] = []
        if prog["cell"] != "primary":
            return None, [f"cell {prog['cell']!r} is outside the grammar (primary only)"]
        comp = dict.fromkeys(("link", "effect_regime", "expressions", "params"), 0.0)
        if prog["link"] not in self.link:
            reasons.append(f"link {prog['link']!r} not enabled")
        else:
            comp["link"] += math.log(self.link[prog["link"]])
        regime = prog["targets"]["regime"]
        if regime not in self.effect_regime:
            reasons.append(f"effect regime {regime!r} not enabled")
        else:
            comp["effect_regime"] += math.log(self.effect_regime[regime])
        if prog["kind"] == "tabular":
            cols = [c for c in prog["columns"] if c["role"] != "latent"]

            def eligible_for(slot: str) -> dict[str, Mapping[str, Any]]:
                return {c["name"]: c for c in cols if c["role"] in SLOT_ELIGIBLE_ROLES[slot]}
        else:
            level_choices = int(LEVEL_PARAM.hi - LEVEL_PARAM.lo + 1)
            known = dict(column_levels or {})
            record_cols = {}
            for r in prog["requires"]:
                name = r if isinstance(r, str) else r["name"]
                record_cols[name] = {"levels": int(known.get(name, level_choices))}

            def eligible_for(slot: str) -> dict[str, Mapping[str, Any]]:
                return record_cols
        st = _Counts()
        for slot in SLOTS:
            eligible = eligible_for(slot)
            e = prog[slot]
            if not eligible or (slot == "effect" and regime == "null"):
                if e != _CONST_ZERO:
                    reasons.append(f"{slot}: with no eligible columns the grammar fixes the slot to const 0")
                continue
            self._walk(e, st, eligible, 0, False, reasons, slot)
        if self.has_ops and self.max_depth > 0:
            a, b = self.leaf_beta
            comp["expressions"] += _lbeta(a + st.leaf_dec, b + st.op_dec) - _lbeta(a, b)
        comp["expressions"] += _dm_logp(st.leaf, self.leaf_alpha) + st.struct
        if self.has_ops:
            comp["expressions"] += _dm_logp(st.op, self.op_alpha)
        if st.cond:
            comp["expressions"] += _dm_logp(st.cond, self.cond_alpha)
        if st.dirs:
            comp["expressions"] += _dm_logp(st.dirs, self.dir_alpha)
        comp["params"] += st.params
        tg = prog["targets"]
        for key in ("treat_rate", "control_risk", "control_mean", "noise_sd", "event_rate",
                    "weibull_shape", "censor_dependence", "treat_strength", "outcome_strength",
                    "effect_size", "hte_ratio"):
            if key not in tg:
                continue
            gkey = "effect_size_rd" if key == "effect_size" and prog["link"] == "rd" else key
            grid = self.targets.get(gkey)
            lp = None if grid is None else grid.logp(tg[key])
            if lp is None:
                reasons.append(f"targets: {key}={tg[key]!r} is outside the grammar grid's range")
            else:
                comp["params"] += lp
        if reasons:
            return None, reasons
        return comp, []

    def _logp_missing(self, cols: list[Mapping[str, Any]], comp: dict[str, float], reasons: list[str]) -> None:
        mechs = [c["missing"]["mechanism"] for c in cols]
        disabled = sorted(set(mechs) - set(self.miss_alpha))
        if disabled:
            reasons.append(f"missingness mechanism(s) {disabled} not enabled")
            return
        if len(cols) == 1:
            if mechs[0] == "mar":
                reasons.append("mar needs a second column")
                return
            total = sum(self.miss_alpha.values()) - self.miss_alpha.get("mar", 0.0)
            comp["missingness"] += math.log(self.miss_alpha[mechs[0]] / total)
        else:
            comp["missingness"] += _dm_logp(Counter(mechs), self.miss_alpha)
        for c in cols:
            miss = c["missing"]
            mech = miss["mechanism"]
            if mech == "none":
                continue
            lp = self.miss_rate.logp(miss["rate"])
            if lp is None:
                reasons.append(f"column {c['name']}: missing rate={miss['rate']!r} is outside the grammar grid's range")
            else:
                comp["params"] += lp
            if mech in ("mar", "mnar"):
                lp = self.miss_strength.logp(miss["strength"])
                if lp is None:
                    reasons.append(f"column {c['name']}: missing strength={miss['strength']!r} is outside the grammar grid's range")
                else:
                    comp["params"] += lp
            if mech == "mar":
                comp["missingness"] -= math.log(len(cols) - 1)

    def _walk(self, e: Mapping[str, Any], st: _Counts, eligible: Mapping[str, Mapping[str, Any]], depth: int,
              branch: bool, reasons: list[str], slot: str) -> None:
        op = e["op"]
        is_leaf = op in LEAF_OPS
        if depth < self.max_depth and self.has_ops:
            if is_leaf:
                st.leaf_dec += 1
            else:
                st.op_dec += 1
        elif not is_leaf:
            reasons.append(f"{slot}: {op} at depth {depth} exceeds max_depth {self.max_depth}"
                           if self.has_ops else f"{slot}: {op} but no internal productions are enabled")
            return
        if is_leaf:
            if op not in self.leaf_alpha:
                reasons.append(f"{slot}: leaf {op!r} not enabled")
                return
            st.leaf[op] += 1
            if op == "const":
                if branch:
                    lp = self.const_grid.logp(e["value"]) if self.const_grid is not None else None
                    if lp is None:
                        reasons.append(f"{slot}: const value {e['value']!r} is outside the grammar grid's range")
                    else:
                        st.params += lp
                elif e["value"] != 0.0:
                    reasons.append(f"{slot}: a non-branch const must be 0")
                return
            st.struct -= math.log(len(eligible))
            if op == "col" and "level" in e:
                levels = eligible[e["name"]]["levels"]
                if e["level"] >= levels:
                    reasons.append(f"{slot}: level {e['level']} of {e['name']} is not below its {levels} levels")
                    return
                st.struct -= math.log(levels)
            return
        if op not in self.op_alpha:
            if op.startswith("plugin."):
                reasons.append(f"{slot}: plugin op {op!r} is not enabled by this grammar")
            else:
                reasons.append(f"{slot}: op {op!r} not enabled")
            return
        st.op[op] += 1
        if op == "wsum":
            lp = self.wsum_extra.logp(len(e["terms"]) - self.wsum_min)
            if lp is None:
                reasons.append(f"{slot}: wsum with {len(e['terms'])} terms is outside "
                               f"[{self.wsum_min}, {self.wsum_min + self.wsum_extra.max}]")
            else:
                st.struct += lp
            for term in e["terms"]:
                lp = self.wsum_weight.logp(term["w"])
                if lp is None:
                    reasons.append(f"{slot}: wsum weight {term['w']!r} is outside the grammar grid's range")
                else:
                    st.params += lp
                self._walk(term["e"], st, eligible, depth + 1, False, reasons, slot)
            return
        if op == "if":
            self._walk_cond(e["cond"], st, eligible, depth, reasons, slot)
            self._walk(e["then"], st, eligible, depth + 1, True, reasons, slot)
            self._walk(e["else"], st, eligible, depth + 1, True, reasons, slot)
            return
        lp = self.op_params[op].logp(e)
        if lp is None:
            reasons.append(f"{slot}: {op} parameters "
                           f"{ {p.name: e[p.name] for p in OPS[op].params} } are outside the grammar grids' ranges or snap to an invalid combination")
        else:
            st.params += lp
        children = [e["arg"]] if OPS[op].arity == 1 else e["args"]
        for child in children:
            self._walk(child, st, eligible, depth + 1, False, reasons, slot)

    def _walk_threshold(self, c: Mapping[str, Any], st: _Counts, eligible: Mapping[str, Mapping[str, Any]],
                        depth: int, reasons: list[str], slot: str) -> None:
        if c["op"] not in self.dir_alpha:
            reasons.append(f"{slot}: condition {c['op']!r} not enabled")
            return
        st.dirs[c["op"]] += 1
        lp = self.cond_q.logp(c["q"])
        if lp is None:
            reasons.append(f"{slot}: condition quantile {c['q']!r} is outside the grammar grid's range")
        else:
            st.params += lp
        self._walk(c["arg"], st, eligible, depth + 1, False, reasons, slot)

    def _walk_cond(self, c: Mapping[str, Any], st: _Counts, eligible: Mapping[str, Mapping[str, Any]],
                   depth: int, reasons: list[str], slot: str) -> None:
        kind = "threshold" if c["op"] in ("gt", "lt") else c["op"]
        if kind not in self.cond_alpha:
            reasons.append(f"{slot}: condition {kind!r} not enabled")
            return
        st.cond[kind] += 1
        if kind == "threshold":
            self._walk_threshold(c, st, eligible, depth, reasons, slot)
            return
        lp = self.cond_extra.logp(len(c["args"]) - 2)
        if lp is None:
            reasons.append(f"{slot}: {kind} with {len(c['args'])} conditions exceeds the grammar maximum")
        else:
            st.struct += lp
        for child in c["args"]:
            if child["op"] not in ("gt", "lt"):
                reasons.append(f"{slot}: nested {child['op']!r} conditions are outside the grammar")
                continue
            self._walk_threshold(child, st, eligible, depth, reasons, slot)


# --------------------------------------------------------------------------
# Grammar
# --------------------------------------------------------------------------


@dataclass
class _Macro:
    name: str
    weight: float
    program: dict[str, Any] | None = None
    canonical: dict[str, Any] | None = None
    sha256: str | None = None


class Grammar:
    """A validated ``causal_grammar_v1`` manifest (see the module docstring)."""

    def __init__(self, manifest: Mapping[str, Any]):
        _keys(manifest, ("schema", "regimes"), ("name", "description", "base", "grammar_weight", "macros"),
              "grammar")
        if manifest["schema"] != GRAMMAR_SCHEMA:
            raise GrammarError(f"grammar: schema must be {GRAMMAR_SCHEMA!r}")
        self._manifest = copy.deepcopy(dict(manifest))
        self.name = str(manifest.get("name", ""))
        base = manifest.get("base", {})
        if not isinstance(base, Mapping):
            raise GrammarError("grammar: base must be an object")
        regimes = manifest["regimes"]
        if not isinstance(regimes, list) or not regimes:
            raise GrammarError("grammar: regimes must be a non-empty list")
        self.regimes: list[_Regime] = []
        seen: set[str] = set()
        for i, r in enumerate(regimes):
            _keys(r, ("name", "weight"), _HYPER_KEYS, f"regimes[{i}]")
            name = r["name"]
            if not isinstance(name, str) or not name or name in seen:
                raise GrammarError(f"regimes[{i}]: name must be a unique non-empty string")
            seen.add(name)
            weight = _num(r, "weight", f"regime {name!r}")
            spec = _merge(base, {k: v for k, v in r.items() if k in _HYPER_KEYS})
            self.regimes.append(_Regime(name, weight, spec))
        total = sum(r.weight for r in self.regimes)
        self.regime_logw = [math.log(r.weight / total) for r in self.regimes]
        self.grammar_weight = _num(manifest, "grammar_weight", "grammar") if "grammar_weight" in manifest else 1.0
        self.macros: list[_Macro] = []
        names: set[str] = set()
        for i, m in enumerate(manifest.get("macros") or []):
            _keys(m, ("name", "weight"), ("program", "description"), f"macros[{i}]")
            if not isinstance(m["name"], str) or not m["name"] or m["name"] in names:
                raise GrammarError(f"macros[{i}]: name must be a unique non-empty string")
            names.add(m["name"])
            macro = _Macro(m["name"], _num(m, "weight", f"macro {m['name']!r}"))
            if "program" in m:
                try:
                    macro.canonical = canonicalize(m["program"])
                except ProgramError as exc:
                    raise GrammarError(f"macro {m['name']!r}: invalid program: {exc}") from exc
                macro.program = copy.deepcopy(m["program"])
                macro.sha256 = hashlib.sha256(_dumps(macro.canonical).encode("utf-8")).hexdigest()
            self.macros.append(macro)
        self.total_weight = self.grammar_weight + sum(m.weight for m in self.macros)

    @classmethod
    def from_json(cls, source: Mapping[str, Any] | str | Path) -> Grammar:
        """Build from a manifest dict or a path to a JSON file."""
        if isinstance(source, Mapping):
            return cls(source)
        with open(source, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def to_json(self) -> dict[str, Any]:
        """The manifest as given (a deep copy)."""
        return copy.deepcopy(self._manifest)

    @property
    def sha256(self) -> str:
        return grammar_sha256(self)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def grammar_sha256(grammar: Grammar | Mapping[str, Any]) -> str:
    """SHA-256 of the manifest's canonical JSON (sorted keys, compact separators)."""
    manifest = grammar.to_json() if isinstance(grammar, Grammar) else grammar
    return hashlib.sha256(_dumps(manifest).encode("utf-8")).hexdigest()


def _as_grammar(grammar: Grammar | Mapping[str, Any] | str | Path) -> Grammar:
    return grammar if isinstance(grammar, Grammar) else Grammar.from_json(grammar)


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def sample_program(grammar: Grammar | Mapping[str, Any], rng: np.random.Generator | int | None = None
                   ) -> dict[str, Any]:
    """Sample one canonical program (kind tabular, cell primary) from the grammar branch.

    Chooses a regime by weight, then runs the hierarchical process. The program equals
    its own :func:`canonicalize` and has probability ``2^-(DL - breakdown["top"])``.
    """
    g = _as_grammar(grammar)
    rng = _as_rng(rng)
    weights = np.array([r.weight for r in g.regimes])
    regime = g.regimes[_categorical(weights / weights.sum(), rng)]
    return regime.sample(rng)


def sample(grammar: Grammar | Mapping[str, Any], rng: np.random.Generator | int | None = None
           ) -> tuple[str, Any]:
    """Top-level draw: ``("program", program)`` from the grammar branch or a named-program
    macro (returned as written in the manifest, with its meta), or ``("macro", name)`` for an
    external generator, in proportion to ``grammar_weight`` and the macro weights."""
    g = _as_grammar(grammar)
    rng = _as_rng(rng)
    weights = np.array([g.grammar_weight] + [m.weight for m in g.macros])
    idx = _categorical(weights / weights.sum(), rng)
    if idx == 0:
        return "program", sample_program(g, rng)
    macro = g.macros[idx - 1]
    if macro.program is not None:
        return "program", copy.deepcopy(macro.program)
    return "macro", macro.name


@dataclass
class DLResult:
    """Exact description length in bits (None when out of support).

    ``breakdown`` maps every name in :data:`COMPONENTS` to bits and sums to ``bits``:
    ``top`` (grammar branch weight), ``regime`` (``-log2 pi_c* + log2 posterior(c*)`` for
    the most probable regime ``c*``; negative when other regimes add mass), the
    per-part costs under ``c*`` (``roles``, ``types``, ``factors``, ``missingness``,
    ``link``, ``effect_regime``, ``expressions`` for structure and column choices,
    ``params`` for every quantized value), and ``named`` (the saving from a named
    program with the same canonical hash, <= 0). ``details`` holds per-regime bits,
    the regime posterior, the matched macros, and the program hash.
    """

    bits: float | None
    out_of_support: bool
    reasons: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def description_length(program: Mapping[str, Any], grammar: Grammar | Mapping[str, Any]) -> DLResult:
    """Exact ``-log2 P(program)`` under the grammar's marginal hierarchical prior.

    The program is canonicalized first (an invalid program raises
    :class:`~causal_programs.schema.ProgramError`). It is out of support when every regime
    gives it probability 0 (a disabled op, production, column type, link, or regime; a
    plugin op the grammar does not enable; a value outside a grammar grid's range; a count
    above a maximum; a kind or cell the grammar does not generate) and no named program
    matches; ``reasons`` then lists why, per regime. A numeric value off a grid but within
    the grid's range is scored as the nearest grid value (the lower one on a tie), so its
    bits are those of the nearest program the grammar generates.
    """
    g = _as_grammar(grammar)
    canon = canonicalize(program)
    sha = hashlib.sha256(_dumps(canon).encode("utf-8")).hexdigest()
    log_top = math.log(g.grammar_weight / g.total_weight)
    per_regime: list[tuple[float, dict[str, float]] | None] = []
    reasons: list[str] = []
    for reg, logw in zip(g.regimes, g.regime_logw):
        comp, why = reg.logp(canon)
        if comp is None:
            per_regime.append(None)
            reasons.extend(f"{reg.name}: {r}" for r in why)
        else:
            per_regime.append((logw + sum(comp.values()), comp))
    named = [m for m in g.macros if m.sha256 is not None and m.sha256 == sha]
    details: dict[str, Any] = {
        "program_sha256": sha,
        "regime_bits": {reg.name: (None if v is None else -v[0] / LN2) for reg, v in zip(g.regimes, per_regime)},
        "named_matches": [m.name for m in named],
    }
    terms = [v[0] for v in per_regime if v is not None]
    named_terms = [math.log(m.weight / g.total_weight) for m in named]
    if not terms and not named_terms:
        return DLResult(None, True, reasons, {}, details)
    breakdown = dict.fromkeys(COMPONENTS, 0.0)
    if terms:
        mix = _logsumexp(terms)
        grammar_lp = log_top + mix
        best = max((v for v in per_regime if v is not None), key=lambda v: v[0])
        best_idx = per_regime.index(best)
        details["mode_regime"] = g.regimes[best_idx].name
        details["regime_posterior"] = {reg.name: (0.0 if v is None else math.exp(v[0] - mix))
                                       for reg, v in zip(g.regimes, per_regime)}
        breakdown["top"] = -log_top / LN2 + 0.0
        best_l = sum(best[1].values())
        breakdown["regime"] = (best_l - mix) / LN2
        for key, lp in best[1].items():
            breakdown[key] = -lp / LN2
        all_terms = [grammar_lp, *named_terms]
    else:
        grammar_lp = None
        all_terms = named_terms
    total = _logsumexp(all_terms)
    breakdown["named"] = ((grammar_lp - total) / LN2) if grammar_lp is not None else -total / LN2
    bits = -total / LN2
    return DLResult(bits, False, reasons, breakdown, details)


def mechanism_description_length(program: Mapping[str, Any], grammar: Grammar | Mapping[str, Any], *,
                                 column_levels: Mapping[str, int] | None = None) -> DLResult:
    """Description length in bits of a program's mechanism alone under the grammar.

    The mechanism is the link, the effect regime, the treatment/outcome/effect
    expressions (structure, operators, column choices), and every quantized expression
    and target parameter, coded exactly as :func:`description_length` codes them, but
    without the top-level grammar weight, the covariate parts (role counts, column
    types and their parameters, factors, missingness), and named-program matches. A
    leaf costs ``log2`` of the number of eligible columns: for tabular programs the
    declared columns whose role the slot reads, for record programs every ``requires``
    entry in every slot. A record program's categorical level read costs ``log2`` of the
    column's level count in ``column_levels`` (``{name: count}``, for example from the
    documented record schema), or ``log2 64``, the range of the level parameter, for a
    column the mapping does not list; ``column_levels`` is ignored for tabular programs,
    which declare their level counts. ``bits`` is ``-log2 sum_c pi_c P_c(mechanism)`` over the
    regimes ``c``; ``breakdown`` maps :data:`MECHANISM_COMPONENTS` to bits under the
    most probable regime (``regime`` as in :class:`DLResult`) and sums to ``bits``.

    This is the novelty measure for record programs (always out of support under
    :func:`description_length`) and a secondary measure for tabular ones, whose full
    description length is at least this value when the grammar names no program with
    the same hash. Out of support when every regime gives the mechanism probability 0
    (a disabled op, production, link, or regime; a plugin op the grammar does not
    enable; a value outside a grammar grid's range; a level at or above its column's
    count; a cell other than primary). Values off a grid but within its range are scored
    at the nearest grid value, as in :func:`description_length`.
    """
    g = _as_grammar(grammar)
    canon = canonicalize(program)
    sha = hashlib.sha256(_dumps(canon).encode("utf-8")).hexdigest()
    per_regime: list[tuple[float, dict[str, float]] | None] = []
    reasons: list[str] = []
    for reg, logw in zip(g.regimes, g.regime_logw):
        comp, why = reg.mechanism_logp(canon, column_levels if canon["kind"] == "record" else None)
        if comp is None:
            per_regime.append(None)
            reasons.extend(f"{reg.name}: {r}" for r in why)
        else:
            per_regime.append((logw + sum(comp.values()), comp))
    details: dict[str, Any] = {
        "program_sha256": sha,
        "kind": canon["kind"],
        "regime_bits": {reg.name: (None if v is None else -v[0] / LN2) for reg, v in zip(g.regimes, per_regime)},
    }
    terms = [v[0] for v in per_regime if v is not None]
    if not terms:
        return DLResult(None, True, reasons, {}, details)
    mix = _logsumexp(terms)
    best = max((v for v in per_regime if v is not None), key=lambda v: v[0])
    details["mode_regime"] = g.regimes[per_regime.index(best)].name
    details["regime_posterior"] = {reg.name: (0.0 if v is None else math.exp(v[0] - mix))
                                   for reg, v in zip(g.regimes, per_regime)}
    breakdown = dict.fromkeys(MECHANISM_COMPONENTS, 0.0)
    breakdown["regime"] = (sum(best[1].values()) - mix) / LN2
    for key, lp in best[1].items():
        breakdown[key] = -lp / LN2
    return DLResult(-mix / LN2, False, reasons, breakdown, details)


def dl_quantiles(grammar: Grammar | Mapping[str, Any], rng: np.random.Generator | int | None = None,
                 n: int = 2000, *, percentiles: Sequence[float] = (1, 5, 10, 25, 50, 75, 90, 95, 99)
                 ) -> dict[str, float]:
    """Percentiles of the description length (bits) over ``n`` programs from
    :func:`sample_program`: keys ``p1``, ``p5``, ..., plus ``mean``, ``min``, ``max``, ``n``."""
    g = _as_grammar(grammar)
    rng = _as_rng(rng)
    bits = np.array([description_length(sample_program(g, rng), g).bits for _ in range(int(n))], dtype=float)
    out: dict[str, float] = {"n": int(n), "mean": float(bits.mean()), "min": float(bits.min()),
                             "max": float(bits.max())}
    for p in percentiles:
        out[f"p{p:g}"] = float(np.percentile(bits, p))
    return out
