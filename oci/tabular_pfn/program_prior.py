"""Frozen training distributions for SparseTabularCausalPFN.

The ``unified_prior_v1`` schema uses :mod:`causal_programs.unified` for every
study. The grammar, macro and padding options below apply to program libraries.

A *library* (JSON, schema ``prior_library_v1``, normally
``benchmarks/prior_rounds/library/round_NN.json``) freezes one round's training prior::

    {"schema": "prior_library_v1", "round": 1, "name": "programs_round01",
     "grammar": {<causal_grammar_v1>},
     "padding": {"none_prob": 0.45, "max_features": 3500, ...},
     "small_p": {"p_le_5": 0.15, "p_le_10": 0.30},
     "stream_b": {"library_prob": 0.5},
     "stream_c": {"record_program_prob": 0.25, "record_programs": [{"name": ..., "weight": 1.0,
                                                                   "program": {<record program>}}]},
     "plugins": [{"dir": "../burned/round_01/plugins/<sha>", "sha256": {"ops.py": "<hex>"}}],
     "notes": "..."}

The grammar (:mod:`causal_programs.grammar`) is a simplicity-weighted hierarchy whose
top level mixes three kinds of draws in proportion to their weights:

* the grammar branch (``grammar_weight``): a program sampled from the complexity regimes;
* named programs (macros with an inline ``program``): fixed programs, each with its own
  mass;
* external macros named ``legacy:<family>``, one per family of
  :data:`oci.tabular_pfn.prior.DGP_FAMILIES`: that legacy family sampler, run with the
  training run's :class:`~oci.tabular_pfn.prior.PriorConfig` (feature count drawn as in
  the legacy prior, floored at 6).

Program and named studies are simulated by :func:`causal_programs.simulate` at their own
size (one column is allowed) and then padded with extra noise columns under the
library's ``padding`` policy (:class:`PaddingPolicy`), so the library covers both very
small and very large P. The library hash is the SHA-256 of the file bytes; checkpoints
and ``train_args.json`` record it, and a resumed run refuses a library whose bytes
changed.

``small_p`` holds the calibration targets for the fraction of whole-library studies
with P <= 5 and P <= 10 (checked by :func:`library_small_p_fractions`), and
``stream_b.library_prob`` is the probability that a multimodal Stream-B episode takes
its mechanism from the library (:func:`sample_library_program`).

``stream_c`` (optional; default ``{"record_program_prob": 0.0, "record_programs": []}``)
holds the record programs (``kind: "record"``) that train only through Stage 3's Stream C
(:mod:`oci.longitudinal.rich_cache`): each entry ``{"name", "weight", "program"}`` with a
``meta.tag`` and a distinct canonical program, and ``record_program_prob``, the probability
that a Stream-C episode takes its mechanism from one of them (by weight) rather than from a
grammar or named program bound to the episode's documented columns. Record programs never
enter the grammar, so tabular draws (:func:`sample_library_study`,
:func:`sample_library_program`) are the same with or without them, and a named macro may
not hold a record program.

``plugins`` (optional) lists the plugin directories whose operators the grammar or the
named programs use (burned held-out programs can carry plugins): each ``dir`` relative to
the library file's directory, with the SHA-256 of every ``*.py`` file in it. Loading the
library checks the hashes and registers the operators (:func:`causal_programs.load_plugins`)
for the life of the process, before the grammar and named programs are parsed, so every
training process and prior worker that loads the library has them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

import causal_programs as cp
from causal_programs.covariates import generate_columns
from causal_programs.schema import COLUMN_TYPES
from causal_programs.unified import SCHEMA as UNIFIED_SCHEMA
from causal_programs.unified import UnifiedPrior

from .prior import (
    DGP_FAMILIES,
    ROLE_TO_ID,
    PriorConfig,
    _generate_factor_latents,
    _realize_column_types,
    legacy_feature_count,
    sample_legacy_family,
)

LIBRARY_SCHEMA = "prior_library_v1"
LEGACY_PREFIX = "legacy:"
NAMED_PREFIX = "named:"
REPO_ROOT = Path(__file__).resolve().parents[2]
#: ``family`` value that makes the training monitor draw small-P monitor studies.
SMALL_P_MONITOR_FAMILY = "small_p_monitor"
_TOP_KEYS = {"schema", "round", "name", "grammar", "padding", "small_p", "stream_b", "stream_c", "notes",
             "description", "plugins"}
_LIBRARY_CACHE: dict[str, Library | UnifiedPrior] = {}

__all__ = [
    "LEGACY_PREFIX",
    "LIBRARY_SCHEMA",
    "NAMED_PREFIX",
    "SMALL_P_MONITOR_FAMILY",
    "Library",
    "LibraryError",
    "PaddingPolicy",
    "library_record_programs",
    "library_small_p_fractions",
    "load_library",
    "record_sampler",
    "program_feature_count",
    "resolve_library_path",
    "sample_library_program",
    "sample_library_study",
    "sample_small_p_monitor_study",
]


class LibraryError(ValueError):
    """A program library file is not valid."""


@dataclass(frozen=True)
class PaddingPolicy:
    """How program and named studies receive extra noise columns.

    With probability ``none_prob`` a study gets none; otherwise the count is log-uniform
    over ``[min_extra, max_features - P_program]`` (rounded), so P has a heavy right tail
    up to ``max_features``. Extra columns are factor-correlated latent normals turned into
    the legacy prior's mixed clinical types (binary, ordinal, Gaussian, log-normal,
    heavy-tailed, zero-inflated counts). With probability ``proxy_prob`` (when at least
    two extra columns are added) up to ``max_proxies`` of them (and at most half) are noisy
    proxies of program columns (correlation 0.55-0.94). With probability
    ``grammar_type_prob`` a study's extra columns instead use the library grammar's column
    types and parameter grids (``grammar.base.types``: a per-study Dirichlet draw over the
    type weights, then a type per column; categorical columns expand to indicators), drawn
    by :func:`causal_programs.covariates.generate_columns` with shared latent factors, so
    neither type family marks a column as noise. With probability
    ``missing_study_prob`` each extra column independently receives missingness with
    probability ``missing_col_prob``, at a rate uniform on ``[0.02, max_missing_rate]``,
    self-dependent (MNAR on the column's own value) with probability ``mnar_prob`` and
    MCAR otherwise. Every extra column has role ``noise`` (0): none is read by the
    mechanism.
    """

    none_prob: float = 0.45
    min_extra: int = 1
    max_features: int = 3500
    factor_rank: int = 12
    grammar_type_prob: float = 0.5
    proxy_prob: float = 0.25
    max_proxies: int = 24
    missing_study_prob: float = 0.5
    missing_col_prob: float = 0.5
    max_missing_rate: float = 0.6
    mnar_prob: float = 0.3

    def __post_init__(self):
        for name in ("none_prob", "grammar_type_prob", "proxy_prob", "missing_study_prob", "missing_col_prob",
                     "mnar_prob"):
            value = getattr(self, name)
            if not 0.0 <= float(value) <= 1.0:
                raise LibraryError(f"padding.{name} must be in [0, 1], got {value!r}")
        if int(self.min_extra) < 1 or int(self.max_features) < 1 or int(self.factor_rank) < 1:
            raise LibraryError("padding.min_extra, max_features, and factor_rank must be >= 1")
        if int(self.max_proxies) < 0:
            raise LibraryError("padding.max_proxies must be >= 0")
        if not 0.02 < float(self.max_missing_rate) < 1.0:
            raise LibraryError("padding.max_missing_rate must be in (0.02, 1)")

    @classmethod
    def from_json(cls, spec: Mapping[str, Any] | None) -> PaddingPolicy:
        spec = dict(spec or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(spec) - known)
        if unknown:
            raise LibraryError(f"padding: unknown key(s) {unknown}")
        return cls(**spec)

    def extra_count(self, p_program: int, rng: np.random.Generator) -> int:
        """Number of extra noise columns for a program study with ``p_program`` columns."""
        if rng.random() < self.none_prob:
            return 0
        hi = int(self.max_features) - int(p_program)
        if hi < int(self.min_extra):
            return 0
        log_k = rng.uniform(math.log(self.min_extra), math.log(hi))
        return int(min(hi, max(self.min_extra, round(math.exp(log_k)))))


@dataclass(frozen=True)
class Library:
    """A validated ``prior_library_v1`` file.

    ``sha256`` is the SHA-256 of the file bytes. ``named_programs`` maps each named macro
    to its inline program (as written, with its ``meta``) and ``legacy_macros`` maps each
    ``legacy:<family>`` macro to its family.
    """

    path: Path
    sha256: str
    round: int
    name: str
    grammar: cp.Grammar
    padding: PaddingPolicy
    small_p: dict[str, float]
    stream_b: dict[str, float]
    raw: dict[str, Any]
    named_programs: dict[str, dict[str, Any]] = field(default_factory=dict)
    legacy_macros: dict[str, str] = field(default_factory=dict)
    macro_weights: dict[str, float] = field(default_factory=dict)
    pad_types: _PadTypes | None = None
    plugin_ops: tuple[str, ...] = ()
    stream_c: dict[str, Any] = field(default_factory=lambda: {"record_program_prob": 0.0, "record_programs": []})

    def named_label(self, program: Mapping[str, Any]) -> str | None:
        """The named macro whose inline program is ``program`` (identity of the drawn dict)."""
        for name, prog in self.named_programs.items():
            if program == prog:
                return name
        return None

    def top_level_probabilities(self) -> dict[str, float]:
        """Top-level draw probabilities: ``"grammar"`` and every macro name."""
        total = self.grammar.total_weight
        out = {"grammar": self.grammar.grammar_weight / total}
        out.update({name: w / total for name, w in self.macro_weights.items()})
        return out


@dataclass(frozen=True)
class _PadTypes:
    """Column-type distribution for grammar-type padding (from ``grammar.base.types``)."""

    names: tuple[str, ...]
    alpha: np.ndarray
    grids: dict[str, dict[str, tuple[tuple[Any, ...], np.ndarray | None]]]
    heavy_prob: float

    @classmethod
    def from_grammar(cls, grammar: Mapping[str, Any]) -> _PadTypes:
        spec = ((grammar.get("base") or {}).get("types") or {})
        alpha = {k: float(v) for k, v in (spec.get("alpha") or {}).items() if float(v) > 0}
        if not alpha:
            alpha = {name: 1.0 for name in COLUMN_TYPES}
        grids: dict[str, dict[str, tuple[tuple[Any, ...], np.ndarray | None]]] = {}
        for tname in alpha:
            if tname not in COLUMN_TYPES:
                raise LibraryError(f"grammar.base.types: unknown column type {tname!r}")
            per: dict[str, tuple[tuple[Any, ...], np.ndarray | None]] = {}
            for param in COLUMN_TYPES[tname].params:
                g = ((spec.get("params") or {}).get(tname) or {}).get(param.name)
                if g is None:
                    per[param.name] = ((param.default,), None)
                else:
                    probs = None if g.get("probs") is None else np.asarray(g["probs"], dtype=np.float64)
                    per[param.name] = (tuple(g["grid"]), None if probs is None else probs / probs.sum())
            grids[tname] = per
        return cls(tuple(alpha), np.asarray(list(alpha.values()), dtype=np.float64), grids,
                   float(spec.get("heavy_tailed_prob", 0.0)))


def resolve_library_path(path: str | Path) -> Path:
    """Absolute path of a library file: absolute paths as given; relative paths against the
    current directory when the file exists there, else against the repository root."""
    p = Path(path)
    if p.is_absolute():
        candidates = [p]
    else:
        candidates = [Path.cwd() / p, REPO_ROOT / p]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"prior library {str(path)!r} not found (tried {[str(c) for c in candidates]})")


def _read_bytes(path: Path) -> bytes:
    # The /data1 mount occasionally fails a read with a transient PermissionError.
    for attempt in range(4):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


def library_sha256(path: str | Path) -> str:
    """SHA-256 of a library file's bytes."""
    return hashlib.sha256(_read_bytes(resolve_library_path(path))).hexdigest()


def _fraction(spec: Mapping[str, Any], key: str, where: str) -> float:
    value = spec.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.0 <= float(value) <= 1.0:
        raise LibraryError(f"{where}.{key} must be a number in [0, 1], got {value!r}")
    return float(value)


_HEX64 = frozenset("0123456789abcdef")
# Plugin directories this process registered for libraries: (resolved dir, file hashes) -> ops.
_LIBRARY_PLUGINS: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[str, ...]] = {}


def _register_library_plugins(raw: Any, path: Path) -> tuple[str, ...]:
    """Check and register a library's ``plugins`` (kept for the life of the process)."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise LibraryError("library: plugins must be a list of {'dir', 'sha256'} entries")
    ops: list[str] = []
    for i, entry in enumerate(raw):
        where = f"library: plugins[{i}]"
        if not isinstance(entry, Mapping) or sorted(entry) != ["dir", "sha256"]:
            raise LibraryError(f"{where} must be {{'dir': PATH, 'sha256': {{FILE: HEX}}}}")
        rel, hashes = entry["dir"], entry["sha256"]
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            raise LibraryError(f"{where}: dir must be a path relative to the library file's directory")
        if not isinstance(hashes, Mapping) or not hashes or not all(
                isinstance(k, str) and isinstance(v, str) and len(v) == 64 and set(v) <= _HEX64
                for k, v in hashes.items()):
            raise LibraryError(f"{where}: sha256 must map each file name to a lowercase hex SHA-256")
        directory = (path.parent / rel).resolve()
        if not directory.is_dir():
            raise LibraryError(f"{where}: no plugin directory {directory}")
        present = sorted(f.name for f in directory.glob("*.py"))
        if present != sorted(hashes):
            raise LibraryError(f"{where}: the directory's .py files {present} differ from the listed files")
        for name in present:
            actual = hashlib.sha256(_read_bytes(directory / name)).hexdigest()
            if actual != hashes[name]:
                raise LibraryError(f"{where}: {name} has SHA-256 {actual}, expected {hashes[name]}")
        key = (str(directory), tuple(sorted(hashes.items())))
        if key not in _LIBRARY_PLUGINS:
            try:
                _LIBRARY_PLUGINS[key] = tuple(cp.load_plugins(directory))
            except (ValueError, TypeError) as exc:
                raise LibraryError(f"{where}: {exc}") from exc
        ops.extend(_LIBRARY_PLUGINS[key])
    return tuple(ops)


def _parse_library(raw: Mapping[str, Any], path: Path, sha: str) -> Library:
    if not isinstance(raw, Mapping):
        raise LibraryError("library: expected a JSON object")
    unknown = sorted(set(raw) - _TOP_KEYS)
    if unknown:
        raise LibraryError(f"library: unknown key(s) {unknown}")
    if raw.get("schema") != LIBRARY_SCHEMA:
        raise LibraryError(f"library: schema must be {LIBRARY_SCHEMA!r}")
    rnd = raw.get("round")
    if not isinstance(rnd, int) or isinstance(rnd, bool) or rnd < 1:
        raise LibraryError("library: round must be a positive integer")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise LibraryError("library: name must be a non-empty string")
    if "grammar" not in raw:
        raise LibraryError("library: missing grammar")
    plugin_ops = _register_library_plugins(raw.get("plugins"), path)
    try:
        grammar = cp.Grammar.from_json(raw["grammar"])
    except (cp.GrammarError, cp.ProgramError) as exc:
        raise LibraryError(f"library grammar: {exc}") from exc
    named: dict[str, dict[str, Any]] = {}
    legacy: dict[str, str] = {}
    weights: dict[str, float] = {}
    hashes: dict[str, str] = {}
    for macro in raw["grammar"].get("macros") or []:
        mname = macro["name"]
        weights[mname] = float(macro["weight"])
        if "program" in macro:
            if mname.startswith(LEGACY_PREFIX):
                raise LibraryError(f"macro {mname!r}: a named program cannot use the {LEGACY_PREFIX!r} prefix")
            prog = macro["program"]
            if prog.get("kind") == "record":
                raise LibraryError(
                    f"macro {mname!r}: a record program cannot be a named program; record mechanisms "
                    "train only through Stage 3's Stream C (rich-records corpora): list it under "
                    "stream_c.record_programs, never relabeled as a tabular program"
                )
            if prog.get("kind") != "tabular":
                raise LibraryError(f"macro {mname!r}: named programs must be kind 'tabular'")
            if not isinstance(prog.get("meta"), Mapping) or not prog["meta"].get("tag"):
                raise LibraryError(f"macro {mname!r}: named programs need a meta.tag")
            sha_p = cp.program_sha256(prog)
            if sha_p in hashes:
                raise LibraryError(f"macros {hashes[sha_p]!r} and {mname!r} have the same canonical program")
            hashes[sha_p] = mname
            named[mname] = copy.deepcopy(prog)
        else:
            family = mname[len(LEGACY_PREFIX):] if mname.startswith(LEGACY_PREFIX) else None
            if family not in DGP_FAMILIES:
                raise LibraryError(
                    f"macro {mname!r}: external macros must be '{LEGACY_PREFIX}<family>' for a family in "
                    f"{DGP_FAMILIES}"
                )
            legacy[mname] = family
    padding = PaddingPolicy.from_json(raw.get("padding"))
    small_p_raw = raw.get("small_p") or {}
    if not isinstance(small_p_raw, Mapping) or sorted(small_p_raw) != ["p_le_10", "p_le_5"]:
        raise LibraryError("library: small_p must be {'p_le_5': x, 'p_le_10': y}")
    small_p = {k: _fraction(small_p_raw, k, "small_p") for k in ("p_le_5", "p_le_10")}
    if small_p["p_le_5"] > small_p["p_le_10"]:
        raise LibraryError("library: small_p.p_le_5 cannot exceed small_p.p_le_10")
    stream_b_raw = raw.get("stream_b") or {"library_prob": 0.0}
    if not isinstance(stream_b_raw, Mapping) or sorted(stream_b_raw) != ["library_prob"]:
        raise LibraryError("library: stream_b must be {'library_prob': x}")
    stream_b = {"library_prob": _fraction(stream_b_raw, "library_prob", "stream_b")}
    if "notes" in raw and not isinstance(raw["notes"], str):
        raise LibraryError("library: notes must be a string")
    stream_c = _parse_stream_c(raw.get("stream_c"))
    return Library(
        path=path, sha256=sha, round=rnd, name=name, grammar=grammar, padding=padding,
        small_p=small_p, stream_b=stream_b, raw=copy.deepcopy(dict(raw)), named_programs=named,
        legacy_macros=legacy, macro_weights=weights, pad_types=_PadTypes.from_grammar(raw["grammar"]),
        plugin_ops=plugin_ops, stream_c=stream_c,
    )


def _parse_stream_c(raw: Any) -> dict[str, Any]:
    """Validate a library's ``stream_c`` section (record programs for Stage 3's Stream C)."""
    if raw is None:
        return {"record_program_prob": 0.0, "record_programs": []}
    if not isinstance(raw, Mapping) or sorted(raw) != ["record_program_prob", "record_programs"]:
        raise LibraryError("library: stream_c must be {'record_program_prob': x, 'record_programs': [...]}")
    prob = _fraction(raw, "record_program_prob", "stream_c")
    entries = raw["record_programs"]
    if not isinstance(entries, list):
        raise LibraryError("library: stream_c.record_programs must be a list")
    if prob > 0.0 and not entries:
        raise LibraryError("library: stream_c.record_program_prob > 0 needs at least one record program")
    names: set[str] = set()
    hashes: dict[str, str] = {}
    out = []
    for i, entry in enumerate(entries):
        where = f"stream_c.record_programs[{i}]"
        if not isinstance(entry, Mapping) or sorted(entry) != ["name", "program", "weight"]:
            raise LibraryError(f"{where} must be {{'name', 'weight', 'program'}}")
        name, weight, prog = entry["name"], entry["weight"], entry["program"]
        if not isinstance(name, str) or not name or name in names:
            raise LibraryError(f"{where}: name must be a non-empty string not used by another entry")
        names.add(name)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not float(weight) > 0.0 \
                or not math.isfinite(float(weight)):
            raise LibraryError(f"{where}: weight must be a positive number")
        if not isinstance(prog, Mapping) or prog.get("kind") != "record":
            raise LibraryError(f"{where}: program must be a causal program of kind 'record'")
        if not isinstance(prog.get("meta"), Mapping) or not prog["meta"].get("tag"):
            raise LibraryError(f"{where}: record programs need a meta.tag")
        try:
            cp.validate(prog)
        except cp.ProgramError as exc:
            raise LibraryError(f"{where}: {exc}") from exc
        sha_p = cp.program_sha256(prog)
        if sha_p in hashes:
            raise LibraryError(f"{where}: same canonical program as {hashes[sha_p]!r}")
        hashes[sha_p] = name
        out.append({"name": name, "weight": float(weight), "program": copy.deepcopy(dict(prog)),
                    "program_sha256": sha_p})
    return {"record_program_prob": prob, "record_programs": out}


def library_record_programs(library: Library | UnifiedPrior) -> list[dict[str, Any]]:
    """The library's Stream-C record programs (``name``, ``weight``, ``program``, ``program_sha256``)."""
    if isinstance(library, UnifiedPrior):
        return []
    return [dict(e) for e in library.stream_c.get("record_programs") or []]


def load_library(path: str | Path, *, use_cache: bool = True) -> Library | UnifiedPrior:
    """Load a frozen unified or program-library prior (cached per resolved path, size, and mtime).

    Every external macro must be ``legacy:<family>`` for a family in
    :data:`~oci.tabular_pfn.prior.DGP_FAMILIES`; named programs must be distinct tabular
    programs. Raises :class:`LibraryError` for an invalid file.
    """
    resolved = resolve_library_path(path)
    stat = resolved.stat()
    key = f"{resolved}|{stat.st_mtime_ns}|{stat.st_size}"
    if use_cache and key in _LIBRARY_CACHE:
        return _LIBRARY_CACHE[key]
    data = _read_bytes(resolved)
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LibraryError(f"{resolved}: not valid JSON: {exc}") from exc
    sha = hashlib.sha256(data).hexdigest()
    if isinstance(raw, dict) and raw.get("schema") == UNIFIED_SCHEMA:
        try:
            lib = UnifiedPrior.parse(raw, resolved, sha)
        except ValueError as exc:
            raise LibraryError(f"{resolved}: {exc}") from exc
    else:
        lib = _parse_library(raw, resolved, sha)
    if use_cache:
        _LIBRARY_CACHE[key] = lib
    return lib


def program_feature_count(program: Mapping[str, Any]) -> int:
    """Number of output columns ``simulate`` gives a tabular program (a categorical column
    with k levels gives k - 1 indicators; latent columns give none)."""
    total = 0
    for col in program.get("columns") or []:
        if col.get("role") == "latent":
            continue
        total += int(col.get("levels", 3)) - 1 if col.get("type") == "categorical" else 1
    return total


# --------------------------------------------------------------------------
# Padding
# --------------------------------------------------------------------------


def _padding_block(
    X_prog: np.ndarray, n_extra: int, policy: PaddingPolicy, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, int]:
    """``n_extra`` noise columns ``(X, M, n_proxies)`` for a study whose program columns are ``X_prog``."""
    n, p0 = X_prog.shape
    Z = _generate_factor_latents(n, n_extra, int(policy.factor_rank), rng)
    n_proxy = 0
    if n_extra >= 2 and p0 >= 1 and policy.max_proxies > 0 and rng.random() < policy.proxy_prob:
        n_proxy = int(rng.integers(1, min(int(policy.max_proxies), n_extra // 2) + 1))
        parents = rng.integers(0, p0, size=n_proxy)
        X_par = X_prog[:, parents].astype(np.float64)
        fin = np.isfinite(X_par)
        mu = np.where(fin, X_par, 0.0).sum(axis=0) / np.maximum(fin.sum(axis=0), 1)
        X_fill = np.where(fin, X_par, mu[None, :])
        sd = X_fill.std(axis=0)
        X_std = (X_fill - X_fill.mean(axis=0)) / np.where(sd > 1e-6, sd, 1.0)
        rho = rng.uniform(0.55, 0.94, size=n_proxy)
        eps = rng.standard_normal((n, n_proxy))
        Z[:, :n_proxy] = (rho[None, :] * X_std + np.sqrt(1.0 - rho * rho)[None, :] * eps).astype(np.float32)
    X_pad, _ = _realize_column_types(Z, rng)
    M_pad = np.zeros_like(X_pad, dtype=np.float32)
    if rng.random() < policy.missing_study_prob:
        has = rng.random(n_extra) < policy.missing_col_prob
        rates = rng.uniform(0.02, float(policy.max_missing_rate), size=n_extra)
        mnar = rng.random(n_extra) < policy.mnar_prob
        slopes = rng.uniform(0.3, 1.1, size=n_extra) * rng.choice([-1.0, 1.0], size=n_extra)
        cols = np.flatnonzero(has)
        if len(cols):
            logit = np.log(rates[cols] / (1.0 - rates[cols]))
            X_sub = X_pad[:, cols].astype(np.float64)
            sd = X_sub.std(axis=0)
            Z_sub = np.clip((X_sub - X_sub.mean(axis=0)) / np.where(sd > 1e-6, sd, 1.0), -4.0, 4.0)
            lin = logit[None, :] + np.where(mnar[cols], slopes[cols], 0.0)[None, :] * Z_sub
            mask = rng.random((n, len(cols))) < 1.0 / (1.0 + np.exp(-lin))
            min_obs = min(6, max(2, n // 20))
            mask[:, mask.sum(axis=0) > n - min_obs] = False
            sub = X_pad[:, cols]
            sub[mask] = np.nan
            X_pad[:, cols] = sub
            M_pad[:, cols] = mask.astype(np.float32)
    return X_pad.astype(np.float32), M_pad, n_proxy


def _grammar_type_padding(
    n: int, n_extra: int, library: Library, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``n_extra`` noise columns ``(X, M)`` with the library grammar's column types."""
    pt = library.pad_types
    policy = library.padding
    theta = rng.dirichlet(pt.alpha) if len(pt.alpha) > 1 else np.ones(1)
    with_missing = rng.random() < policy.missing_study_prob
    specs: list[dict[str, Any]] = []
    width = 0
    while width < n_extra:
        tname = pt.names[int(min(np.searchsorted(np.cumsum(theta), rng.random()), len(theta) - 1))]
        col: dict[str, Any] = {"name": f"pad{len(specs) + 1}", "type": tname, "role": "noise"}
        for pname, (grid, probs) in pt.grids[tname].items():
            col[pname] = grid[int(rng.choice(len(grid), p=probs))]
        if tname == "categorical" and width + int(col["levels"]) - 1 > n_extra:
            col = {"name": col["name"], "type": "binary", "role": "noise",
                   "prevalence": float(rng.choice([0.1, 0.2, 0.3, 0.5]))}
        if COLUMN_TYPES[col["type"]].heavy_eligible and rng.random() < pt.heavy_prob:
            col["heavy_tailed"] = True
        miss: dict[str, Any] = {"mechanism": "none"}
        if with_missing and rng.random() < policy.missing_col_prob:
            rate = float(rng.uniform(0.02, float(policy.max_missing_rate)))
            if rng.random() < policy.mnar_prob:
                miss = {"mechanism": "mnar", "rate": rate,
                        "strength": float(rng.uniform(0.3, 1.5) * rng.choice([-1.0, 1.0]))}
            else:
                miss = {"mechanism": "mcar", "rate": rate}
        col["missing"] = miss
        specs.append(col)
        width += int(col["levels"]) - 1 if col["type"] == "categorical" else 1
    rank = int(rng.integers(0, 5))
    factors = {"factors": rank, "loading_scale": float(rng.choice([0.5, 1.0, 1.5]))}
    gen = generate_columns(specs, factors, n, rng)
    min_obs = min(6, max(2, n // 20))
    xs, ms = [], []
    for col in specs:
        name = col["name"]
        miss = gen.missing[name]
        if int(miss.sum()) > n - min_obs:  # keep at least min_obs observed rows
            miss = np.zeros_like(miss)
        code = gen.complete[name]
        if col["type"] == "categorical":
            for j in range(1, int(col["levels"])):
                xs.append(np.where(miss, np.nan, (code == j).astype(np.float64)))
                ms.append(miss)
        else:
            xs.append(np.where(miss, np.nan, code))
            ms.append(miss)
    return np.column_stack(xs).astype(np.float32), np.column_stack(ms).astype(np.float32)


def _simulate_program_study(
    program: Mapping[str, Any],
    n_total: int,
    rng: np.random.Generator,
    library: Library,
    *,
    num_features: int | None,
    pad: bool = True,
) -> dict:
    study = cp.simulate(program, n_total, rng, permute_columns=False, include_conversion_effect=True)
    X, M, roles = study["X"], study["M"], study["roles"]
    meta = dict(study["meta"])
    p0 = X.shape[1]
    if num_features is not None:
        n_extra = max(0, int(num_features) - p0)
    elif pad:
        n_extra = library.padding.extra_count(p0, rng)
    else:
        n_extra = 0
    n_proxy = 0
    names = list(meta.get("column_names", [f"c{j}" for j in range(p0)]))
    declared = list(meta.get("declared_roles", ["?"] * p0))
    baseline = meta["baseline_roles"] + [0] * n_extra
    pad_types = "none"
    if n_extra > 0:
        if library.pad_types is not None and rng.random() < library.padding.grammar_type_prob:
            X_pad, M_pad = _grammar_type_padding(X.shape[0], n_extra, library, rng)
            pad_types = "grammar"
        else:
            X_pad, M_pad, n_proxy = _padding_block(X, n_extra, library.padding, rng)
            pad_types = "legacy"
        X = np.concatenate([X, X_pad], axis=1)
        M = np.concatenate([M, M_pad], axis=1)
        roles = np.concatenate([roles, np.full(n_extra, ROLE_TO_ID["noise"], dtype=np.int64)])
        names += [f"pad{j + 1}" for j in range(n_extra)]
        declared += ["padding"] * n_extra
    perm = rng.permutation(X.shape[1])
    meta.update(
        p=int(X.shape[1]),
        p_program=int(p0),
        n_padding=int(n_extra),
        n_proxies=int(n_proxy),
        padding_types=pad_types,
        column_names=[names[i] for i in perm],
        declared_roles=[declared[i] for i in perm],
        baseline_roles=[baseline[i] for i in perm],
    )
    return {
        **study,
        "X": np.ascontiguousarray(X[:, perm], dtype=np.float32),
        "M": np.ascontiguousarray(M[:, perm], dtype=np.float32),
        "roles": roles[perm].astype(np.int64),
        "meta": meta,
    }


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def sample_library_study(
    seed: int,
    n_total: int,
    *,
    library: Library | UnifiedPrior,
    prior: PriorConfig,
    num_features: int | None = None,
    include_conversion_effect: bool = False,
) -> dict:
    """One study from the library's hierarchy, in ``sample_tabular_study``'s format.

    The top-level draw is :func:`causal_programs.sample`: a ``legacy:<family>`` macro runs
    that family's sampler with ``prior`` (P from ``num_features`` or drawn as in the legacy
    prior, at least 6); a grammar or named program is simulated at its own size and padded
    with noise columns (:class:`PaddingPolicy`; to exactly ``num_features`` columns when
    given, keeping every program column when the program has more). Columns are randomly
    permuted. ``meta`` carries ``family`` (``"program"``, ``"named:<macro>"``, or the legacy
    family), ``source`` (``"grammar"``, ``"named"``, ``"legacy"``), ``macro``,
    ``library_sha256``, ``program_sha256`` (program studies), ``p``, and ``is_null_hte``.
    The same seed, size, library, and config give identical output.
    """
    if isinstance(library, UnifiedPrior):
        from .unified_prior import sample_unified_study

        return sample_unified_study(seed, n_total, library=library, prior=prior, num_features=num_features,
                                    include_conversion_effect=include_conversion_effect)
    rng = np.random.default_rng(seed)
    kind, obj = cp.sample(library.grammar, rng)
    if kind == "macro":
        family = library.legacy_macros[obj]
        p = legacy_feature_count(rng, num_features, prior)
        study = sample_legacy_family(family, n_total, p, prior, rng,
                                     include_conversion_effect=include_conversion_effect)
        meta = dict(study["meta"])
        meta.update(source="legacy", macro=obj, library_sha256=library.sha256)
        meta.setdefault("p", int(study["X"].shape[1]))
        return {**study, "meta": meta}
    label = library.named_label(obj)
    study = _simulate_program_study(obj, n_total, rng, library, num_features=num_features)
    meta = study["meta"]
    if label is None:
        meta.update(family="program", source="grammar", macro="grammar")
    else:
        meta.update(family=f"{NAMED_PREFIX}{label}", source="named", macro=label)
    meta["library_sha256"] = library.sha256
    if meta.get("outcome_type", "binary") == "binary":
        from .prior import convert_study_outcome, sample_outcome_type

        otype = sample_outcome_type(prior, rng)
        study = convert_study_outcome(study, otype, rng)
    elif meta.get("outcome_type") == "survival" and str(prior.survival_estimand) == "rmst":
        from .prior import convert_study_outcome

        study = convert_study_outcome(study, "rmst", rng)
    if not include_conversion_effect:
        study.pop("_conversion_effect", None)
    return study


def record_sampler(library: Library | UnifiedPrior):
    """Record adapters use a unified prior directly or a legacy program callable."""
    from functools import partial

    return library if isinstance(library, UnifiedPrior) else partial(sample_library_program, library)


def sample_library_program(library: Library, rng: np.random.Generator, *, max_tries: int = 50) -> dict:
    """A grammar or named program from the library's top-level distribution conditioned on
    not being a legacy macro (rejection sampling with :func:`causal_programs.sample`)."""
    if isinstance(library, UnifiedPrior):
        raise LibraryError("unified priors generate studies directly, use record_sampler for records")
    for _ in range(int(max_tries)):
        kind, obj = cp.sample(library.grammar, rng)
        if kind == "program":
            return obj
    raise LibraryError(f"no program drawn in {max_tries} tries; the library's program mass is too small")


def sample_small_p_monitor_study(seed: int, n_total: int, *, library: Library | UnifiedPrior, max_p: int = 5,
                                 max_tries: int = 500, prior: PriorConfig | None = None) -> dict:
    """A small-P monitor study: a named program with at most ``max_p`` columns (half of the
    draws, uniformly over such programs) or a grammar program with at most ``max_p`` columns
    (rejection sampled), simulated without padding. ``meta["family"]`` is ``"named:<macro>"``
    or ``"program"``; ``meta["monitor"]`` is ``"small_p"``."""
    rng = np.random.default_rng(seed)
    if isinstance(library, UnifiedPrior):
        p = int(rng.integers(1, max_p + 1))
        study = sample_library_study(seed, n_total, library=library, prior=prior or PriorConfig(), num_features=p)
        study["meta"]["monitor"] = "small_p"
        return study
    small_named = sorted(n for n, prog in library.named_programs.items() if program_feature_count(prog) <= max_p)
    if small_named and rng.random() < 0.5:
        label = small_named[int(rng.integers(len(small_named)))]
        program = library.named_programs[label]
    else:
        label = None
        for _ in range(int(max_tries)):
            program = cp.sample_program(library.grammar, rng)
            if program_feature_count(program) <= max_p:
                break
        else:
            raise LibraryError(f"no grammar program with P <= {max_p} in {max_tries} tries")
    study = _simulate_program_study(program, n_total, rng, library, num_features=None, pad=False)
    meta = study["meta"]
    if label is None:
        meta.update(family="program", source="grammar", macro="grammar")
    else:
        meta.update(family=f"{NAMED_PREFIX}{label}", source="named", macro=label)
    meta.update(library_sha256=library.sha256, monitor="small_p")
    if prior is not None and (prior.continuous_outcome_prob > 0.0 or prior.survival_outcome_prob > 0.0):
        if meta.get("outcome_type", "binary") == "binary":
            from .prior import convert_study_outcome, sample_outcome_type

            otype = sample_outcome_type(prior, rng)
            study = convert_study_outcome(study, otype, rng)
        elif meta.get("outcome_type") == "survival" and str(prior.survival_estimand) == "rmst":
            from .prior import convert_study_outcome

            study = convert_study_outcome(study, "rmst", rng)
    study.pop("_conversion_effect", None)
    return study


def library_small_p_fractions(
    library: Library, prior: PriorConfig, n: int = 2000, seed: int = 0, *, n_rows: int = 48
) -> dict:
    """Empirical fractions of whole-library studies with P <= 5 and P <= 10.

    Draws ``n`` studies with :func:`sample_library_study` (padding policy included) on seeds
    ``seed .. seed + n - 1`` with ``n_rows`` rows each (P does not depend on the row count).
    Returns ``p_le_5``, ``p_le_10``, the targets, ``n``, P quantiles, and the fraction of
    draws per source.
    """
    ps = np.empty(int(n), dtype=np.int64)
    sources: dict[str, int] = {}
    for i in range(int(n)):
        st = sample_library_study(int(seed) + i, int(n_rows), library=library, prior=prior)
        ps[i] = st["X"].shape[1]
        src = str(st["meta"].get("source"))
        sources[src] = sources.get(src, 0) + 1
    return {
        "n": int(n),
        "p_le_5": float(np.mean(ps <= 5)),
        "p_le_10": float(np.mean(ps <= 10)),
        "targets": {} if isinstance(library, UnifiedPrior) else dict(library.small_p),
        "p_quantiles": {f"p{q}": float(np.percentile(ps, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
        "source_fractions": {k: v / float(n) for k, v in sorted(sources.items())},
    }
