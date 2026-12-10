"""Tabular column generator for ``kind: "tabular"`` programs.

A column spec is ``{"name", "type", "role", <type params>, "heavy_tailed"?, "missing"?}``
(types and parameters: :data:`causal_programs.schema.COLUMN_TYPES`).

Generation, for ``B`` base columns (latent columns included; a categorical column is
one base column):

1. Latent normals. With ``r = factors`` and ``s = loading_scale``, draw factors
   ``F ~ N(0, 1)^(n x r)``, loadings ``L ~ N(0, s^2)^(r x B)``, and noise
   ``E ~ N(0, 1)^(n x B)``; column ``j`` is ``z_j = (F L_j + E_j) / sqrt(1 + |L_j|^2)``,
   so every ``z_j`` is marginally N(0, 1) and columns sharing factors are correlated.
   Loadings are drawn per dataset, so a program is a distribution over datasets.
2. Types turn ``z_j`` into values (``ColumnType.generation``).
3. Missingness, per non-latent column ``{"mechanism", "rate", "strength", "driver"}``:
   ``mcar`` masks each row with probability ``rate``; ``mar`` with probability
   ``expit(b + strength * d)`` where ``d`` is the robustly scaled complete value of the
   ``driver`` column; ``mnar`` likewise with the column's own complete value. The
   intercept ``b`` is calibrated in sample so the mean probability equals ``rate``.
   A categorical column's indicators are missing together.

Mechanisms then read the observed values (missing -> observed median) and, through
``missing`` leaves, the missingness indicators, so they depend only on observed data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .numeric import expit, norm_ppf, robust_scale, solve_intercept
from .schema import COLUMN_TYPES

_COUNT_CAP = 1000.0
_COUNT_SHIFT = 0.18  # E[exp(0.6 z)] = exp(0.18)


@dataclass
class GeneratedColumns:
    """``complete``: every column's values (categorical as level codes 0..k-1);
    ``observed``: non-latent columns with NaN where missing; ``missing``: their masks;
    ``levels``: level counts of categorical columns."""

    complete: dict[str, np.ndarray] = field(default_factory=dict)
    observed: dict[str, np.ndarray] = field(default_factory=dict)
    missing: dict[str, np.ndarray] = field(default_factory=dict)
    levels: dict[str, int] = field(default_factory=dict)


def uses_log1p(column: Mapping[str, Any]) -> bool:
    """Whether expressions read this column on the ``log1p`` scale."""
    ctype = COLUMN_TYPES[column["type"]]
    return ctype.log1p or (ctype.heavy_eligible and bool(column.get("heavy_tailed", False)))


def latent_normals(n: int, n_cols: int, factors: Mapping[str, Any] | None,
                   rng: np.random.Generator) -> np.ndarray:
    factors = factors or {}
    r = int(factors.get("factors", 0))
    s = float(factors.get("loading_scale", 1.0))
    if r <= 0:
        return rng.standard_normal((n, n_cols))
    f = rng.standard_normal((n, r))
    loadings = rng.normal(0.0, s, size=(r, n_cols))
    noise = rng.standard_normal((n, n_cols))
    scale = np.sqrt(1.0 + np.sum(loadings * loadings, axis=0))
    return (f @ loadings + noise) / scale[None, :]


def _cut_codes(z: np.ndarray, probs: np.ndarray) -> np.ndarray:
    cuts = np.array([norm_ppf(p) for p in np.cumsum(probs)[:-1]])
    return np.searchsorted(cuts, z).astype(np.float64)


def _poisson_counts(z: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    lam = rate * np.exp(np.clip(0.6 * z - _COUNT_SHIFT, -20.0, 8.0))
    return np.minimum(rng.poisson(lam).astype(np.float64), _COUNT_CAP)


def realize_column(column: Mapping[str, Any], z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turn one latent normal column into the column's values (see ``ColumnType.generation``)."""
    t = column["type"]
    n = z.shape[0]
    if t == "continuous_gaussian":
        return z.astype(np.float64, copy=True)
    if t == "continuous_lognormal":
        return np.exp(float(column["sigma"]) * z)
    if t == "continuous_t":
        df = int(column["df"])
        chi = rng.chisquare(df, size=n)
        return z * np.sqrt(df / np.maximum(chi, 1e-8))
    if t == "bimodal":
        thr = norm_ppf(1.0 - float(column["weight"]))
        return 0.6 * z + float(column["sep"]) * (z > thr)
    if t == "binary":
        return (z > norm_ppf(1.0 - float(column["prevalence"]))).astype(np.float64)
    if t == "ordinal":
        k = int(column["levels"])
        probs = 0.6 ** np.arange(k)
        return _cut_codes(z, probs / probs.sum())
    if t == "categorical":
        k = int(column["levels"])
        probs = rng.dirichlet(np.full(k, 2.0))
        probs = np.clip(probs, 0.04, 0.90)
        return _cut_codes(z, probs / probs.sum())
    if t == "count":
        return _poisson_counts(z, float(column["rate"]), rng)
    if t == "zero_inflated_count":
        counts = _poisson_counts(z, float(column["rate"]), rng)
        return np.where(z < norm_ppf(float(column["zero_frac"])), 0.0, counts)
    raise ValueError(f"unknown column type {t!r}")


def missing_mask(column: Mapping[str, Any], complete: Mapping[str, np.ndarray],
                 log1p: Mapping[str, bool], rng: np.random.Generator) -> np.ndarray:
    """Missingness mask of one non-latent column (True where missing)."""
    spec = column.get("missing") or {"mechanism": "none"}
    mech = spec.get("mechanism", "none")
    n = complete[column["name"]].shape[0]
    if mech == "none":
        return np.zeros(n, dtype=bool)
    rate = float(spec["rate"])
    if mech == "mcar":
        return rng.random(n) < rate
    source = spec["driver"] if mech == "mar" else column["name"]
    d = robust_scale(complete[source], log1p=log1p[source])
    lin = float(spec.get("strength", 1.0)) * d
    b = solve_intercept(lambda c: float(expit(lin + c).mean()), rate)
    return rng.random(n) < expit(lin + b)


def generate_columns(columns: Sequence[Mapping[str, Any]], factors: Mapping[str, Any] | None,
                     n: int, rng: np.random.Generator) -> GeneratedColumns:
    """Generate complete values, missingness masks, and observed values for normalized
    column specs (as produced by :func:`causal_programs.program.validate`'s normalization).

    Random draws happen in a fixed order: latent normals, then each column's type
    randomness in column order, then each non-latent column's missingness in column order.
    """
    n = int(n)
    out = GeneratedColumns()
    z = latent_normals(n, len(columns), factors, rng)
    for j, col in enumerate(columns):
        out.complete[col["name"]] = realize_column(col, z[:, j], rng)
        if col["type"] == "categorical":
            out.levels[col["name"]] = int(col["levels"])
    log1p = {col["name"]: uses_log1p(col) for col in columns}
    for col in columns:
        if col["role"] == "latent":
            continue
        mask = missing_mask(col, out.complete, log1p, rng)
        out.missing[col["name"]] = mask
        values = out.complete[col["name"]].copy()
        values[mask] = math.nan
        out.observed[col["name"]] = values
    return out
