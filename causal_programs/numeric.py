"""Numerical helpers shared by the evaluator, the column generator, and the simulator.

All functions are deterministic and use only numpy and the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist

import numpy as np

from .schema import RD_CLIP, WINSOR_PERCENTILES

_NORMAL = NormalDist()
_erfc = np.frompyfunc(math.erfc, 1, 1)


def norm_ppf(p: float) -> float:
    """Standard normal quantile of a scalar probability in (0, 1)."""
    return float(_NORMAL.inv_cdf(min(max(float(p), 1e-12), 1.0 - 1e-12)))


def norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF, ``0.5 * erfc(-x / sqrt(2))``, evaluated with ``math.erfc``."""
    x = np.asarray(x, dtype=np.float64)
    return (0.5 * _erfc(-x / math.sqrt(2.0))).astype(np.float64)


def expit(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def standardize(v: np.ndarray) -> np.ndarray:
    """``(v - mean) / sd`` over the sample (population SD); a constant input gives zeros."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v.copy()
    centered = v - float(v.mean())
    sd = float(np.sqrt(np.mean(centered * centered)))
    if not math.isfinite(sd) or sd <= 1e-10:
        return np.zeros_like(v)
    return centered / sd


def robust_scale(x: np.ndarray, *, log1p: bool = False) -> np.ndarray:
    """Scale one column source the way every expression leaf reads it.

    1. Missing (non-finite) values are replaced by the median of the observed values.
    2. With ``log1p``, values become ``sign(x) * log1p(|x|)`` (counts, ratios, flagged
       heavy-tailed columns).
    3. Values are winsorized at the 5th and 95th percentiles of the observed
       (transformed) values; when those percentiles coincide (for example a rare
       binary column) the column is left unclipped.
    4. The result is standardized to mean 0 and SD 1 (zeros if constant).
    """
    v = np.array(x, dtype=np.float64, copy=True).reshape(-1)
    obs = np.isfinite(v)
    if not obs.any():
        return np.zeros_like(v)
    v[~obs] = float(np.median(v[obs]))
    if log1p:
        v = np.sign(v) * np.log1p(np.abs(v))
    lo, hi = np.percentile(v[obs], WINSOR_PERCENTILES)
    if hi > lo:
        v = np.clip(v, lo, hi)
    return standardize(v)


def inverse_link(link: str, eta: np.ndarray) -> np.ndarray:
    """Inverse link for ``logit``, ``cloglog``, ``probit`` (``rd`` uses ``logit`` for p0)."""
    if link in ("logit", "rd"):
        return expit(eta)
    if link == "cloglog":
        return -np.expm1(-np.exp(np.minimum(np.asarray(eta, dtype=np.float64), 30.0)))
    if link == "probit":
        return norm_cdf(eta)
    raise ValueError(f"unknown link {link!r}")


def rd_base(eta: np.ndarray) -> np.ndarray:
    """Control risk on the ``rd`` link: ``clip(expit(eta), 0.01, 0.99)``."""
    return np.clip(expit(eta), *RD_CLIP)


def solve_intercept(mean_at: Callable[[float], float], target: float,
                    lo: float = -40.0, hi: float = 40.0) -> float:
    """Intercept ``b`` with ``mean_at(b) == target`` for a nondecreasing ``mean_at``.

    Safeguarded regula falsi (Illinois variant) inside a bracket that bisection keeps
    valid; it stops when ``|mean_at(b) - target| < 1e-12`` or the bracket is narrower
    than 1e-12. A target outside the attainable range returns the nearer bracket end.
    """
    f_lo = mean_at(lo) - target
    f_hi = mean_at(hi) - target
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    side = 0
    x = 0.5 * (lo + hi)
    for it in range(400):
        if it % 4 == 3 or f_hi == f_lo:
            x = 0.5 * (lo + hi)
        else:
            x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
            if not lo < x < hi:
                x = 0.5 * (lo + hi)
        fx = mean_at(x) - target
        if abs(fx) < 1e-12 or hi - lo < 1e-12:
            return x
        if fx < 0.0:
            lo, f_lo = x, fx
            if side == -1:
                f_hi *= 0.5
            side = -1
        else:
            hi, f_hi = x, fx
            if side == 1:
                f_lo *= 0.5
            side = 1
    return x
