"""Sealed Round 8 synthetic studies. See docs/swarm/round8/design.md.

Each distribution is a census of *recorded* clinical summaries followed by a
conditional distribution of full charts. The summaries have to round-trip
through the factual records before assignment, outcomes or follow-up are drawn.
No fitting, source inspection, data loading or run-dependent calibration.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from numbers import Integral
from typing import Any

import numpy as np

from benchmarks.swarm_bench_v1.schema import OracleTruth
from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)

__all__ = [
    "compute_r8_sealed_eval_manifest",
    "get_adversarial_healthcare_r8_sealed_eval_laws",
]

_DRAWS = tuple(range(8))
_ROOT = (1459930127, 3022121981, 1606921144, 228358117)
_PHASES = ("census", "manual", "specialty", "background", "assignment", "outcome", "followup", "id")
_SPLITS = ("context", "query", "study")
_ASSESS = (42, 126, 252)
_CENSOR = (84, 196)
_HORIZON = 364
_STUDENT_DF = 7
_WIDTH = 24
_WIDE = 216
_AGE, _BMI, _SMOKING, _URGENT, _ALBUMIN = 9, 14, 72, 119, 193
_TERNARY = (-1, 0, 1)
_BINARY = (0, 1)


@dataclass(frozen=True)
class _Law:
    law_id: str
    family_id: str
    evaluation_group: str
    outcome_type: OutcomeType
    stream: int
    n_ctx: int = 1024
    n_q: int = 256

    @property
    def modality(self) -> ModalityType:
        return "tabular_only" if self.family_id == "primary" else "multimodal"

    @property
    def active_manual_cols(self) -> tuple[int, ...]:
        if self.family_id == "primary":
            return (_AGE, _SMOKING, _URGENT, _ALBUMIN)
        return (_BMI,) if self.family_id == "knee" else (_AGE,)

    def sample_draw(self, i: int) -> tuple[FactualStudy, OracleTruth]:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i not in _DRAWS:
            raise ValueError("draw must be an integer from 0 through 7")
        return _draw(self, int(i))


_LAWS = (
    _Law("r8_winter_window", "pulmonary", "null", "binary", 55),
    _Law("r8_home_register", "cardiac", "null", "rmst", 23),
    _Law("r8_daily_function", "function", "null", "continuous", 107),
    _Law("r8_knee_course", "knee", "powered", "continuous", 49),
    _Law("r8_sugar_chart", "metabolic", "powered", "binary", 81),
    _Law("r8_clinic_link", "renal", "powered", "continuous", 34),
    _Law("r8_balance_training", "gait", "powered", "rmst", 96),
    _Law("r8_knee_margin", "knee", "weak", "continuous", 114),
    _Law("r8_winter_policy", "pulmonary", "structural", "binary", 38),
    _Law("r8_home_transfer", "cardiac", "structural", "rmst", 17),
    _Law("r8_primary_events", "primary", "control", "binary", 74),
    _Law("r8_primary_score", "primary", "control", "continuous", 62),
)


def get_adversarial_healthcare_r8_sealed_eval_laws() -> tuple[_Law, ...]:
    return _LAWS


def _rng(law: _Law, i: int, split: str, phase: str) -> np.random.Generator:
    key = (law.stream, i, _SPLITS.index(split), _PHASES.index(phase))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(_ROOT, spawn_key=key)))


def _renderer(law: _Law, i: int, split: str, phase: str) -> random.Random:
    return random.Random(int.from_bytes(_rng(law, i, split, phase).bytes(16), "little"))


# Exact population laws. Each coordinate of x is a discrete, clinically defined
# function of the final, available baseline as implemented in _read_record.


@dataclass(frozen=True)
class _Arm:
    mu: np.ndarray
    variance: np.ndarray  # Restricted or ordinary response, before loss to follow-up.
    residual: np.ndarray  # Variance of the efficient observed-response residual.
    hazard: np.ndarray | None = None
    follow: np.ndarray | None = None  # P(available at visit j | X, arm), cumulative.


@dataclass(frozen=True)
class _Table:
    x: np.ndarray
    mass: np.ndarray
    prop: np.ndarray
    a0: _Arm
    a1: _Arm

    @property
    def tau(self) -> np.ndarray:
        return self.a1.mu - self.a0.mu

    @property
    def unsupported(self) -> np.ndarray:
        return (self.prop == 0) | (self.prop == 1) | ~np.isfinite(self.a1.residual)


def _grid(*axes: Any) -> np.ndarray:
    return np.asarray(list(itertools.product(*axes)), dtype=np.int64)


def _binomial(n: int | np.ndarray, k: np.ndarray, p: float | np.ndarray) -> np.ndarray:
    choose = np.array([math.comb(int(a), int(b)) for a, b in zip(np.broadcast_to(n, k.shape), k)])
    return choose * np.power(p, k) * np.power(1 - p, n - k)


def _three(z: np.ndarray, negative: Any, positive: Any) -> np.ndarray:
    return np.where(z == -1, negative, np.where(z == 1, positive, 1 - negative - positive))


def _binary(mu: np.ndarray) -> _Arm:
    v = mu * (1 - mu)
    return _Arm(mu, v, v)


def _score(mu: np.ndarray, sd: np.ndarray) -> _Arm:
    return _Arm(mu, sd**2, sd**2)


def _survival(
    h1: np.ndarray, h2: np.ndarray, h3: np.ndarray, keep2: np.ndarray, keep3: np.ndarray
) -> _Arm:
    hazard = np.column_stack((h1, h2, h3))
    follow = np.column_stack((np.ones_like(h1), keep2, keep2 * keep3))
    survival = np.column_stack((np.ones_like(h1), 1 - h1, (1 - h1) * (1 - h2)))
    # Law of total variance along the failure tree. Each innovation is seen
    # with probability G_j, so its observed-data variance is inflated by 1/G_j.
    mean = np.full_like(h1, float(_HORIZON))
    variance = np.zeros_like(mean)
    residual = np.zeros_like(mean)
    for j in reversed(range(len(_ASSESS))):
        h, g = hazard[:, j], follow[:, j]
        innovation = survival[:, j] * h * (1 - h) * (_ASSESS[j] - mean) ** 2
        variance += innovation
        residual += np.divide(innovation, g, where=g > 0, out=np.full_like(g, np.inf))
        mean = h * _ASSESS[j] + (1 - h) * mean
    return _Arm(mean, variance, residual, hazard, follow)


def _pulmonary(law: _Law) -> _Table:
    # All recorded exacerbations, then the subset in the last 90 days.
    x = _grid(_BINARY, _TERNARY, range(5), range(5))
    x = x[x[:, 3] <= x[:, 2]]
    o, d, k, r = x.T
    severe, missing, recurrent = d == 1, d == 0, r >= 2
    mass = np.where(o, 0.43, 0.57) * _three(d, 0.42 - 0.12 * o, 0.36 + 0.12 * o)
    mass *= _binomial(4, k, 0.27 + 0.18 * severe + 0.06 * o) * _binomial(k, r, 0.48 + 0.10 * severe)
    structural = law.evaluation_group == "structural"
    e = 0.78 - 0.18 * o - 0.19 * severe - 0.08 * missing - 0.065 * k - 0.08 * r
    e = np.where(recurrent, 0.0 if structural else 0.022, e)
    p0 = (
        0.095 + 0.09 * o + 0.12 * severe + 0.04 * missing + 0.048 * k + 0.085 * r + 0.06 * recurrent
    )
    p1 = p0 - 0.14 + 0.095 * (d == -1) + 0.16 * recurrent - 0.04 * o + 0.025 * missing
    return _Table(x, mass, e, _binary(p0), _binary(p1 if structural else p0))


def _cardiac(law: _Law) -> _Table:
    # Older adults with recurrent home services can leave the follow-up network.
    x = _grid(_BINARY, _TERNARY, range(4))
    o, n, k = x.T
    edema, missing = n == 1, n == 0
    mass = np.where(o, 0.55, 0.45) * _three(n, 0.46 - 0.12 * o, 0.33 + 0.12 * o)
    mass *= _binomial(3, k, 0.31 + 0.22 * o + 0.11 * edema)
    e = 0.16 + 0.12 * o + 0.10 * k + 0.21 * edema + 0.08 * missing
    structural = law.evaluation_group == "structural"

    def arm(a: int) -> _Arm:
        h1 = 0.035 + 0.11 * o + 0.04 * k + 0.08 * edema + 0.03 * missing
        h2 = 0.09 + 0.08 * o + 0.05 * k + 0.15 * edema + 0.05 * missing
        h3 = 0.095 + 0.15 * o + 0.04 * k + 0.10 * edema + 0.04 * missing
        if a and structural:
            h1 *= 0.86
            h2 += 0.05 - 0.07 * k + 0.06 * edema
            h3 += 0.09 - 0.17 * o - 0.07 * edema
        keep2 = 0.90 - 0.06 * o - 0.09 * edema - 0.07 * a - 0.03 * k
        if a:
            keep2 = np.where((o == 1) & (k >= 2), 0.0 if structural else 0.065, keep2)
        return _survival(h1, h2, h3, keep2, 0.86 - 0.12 * a + 0.04 * (k == 0))

    return _Table(x, mass, e, arm(0), arm(1))


def _function(law: _Law) -> _Table:
    # Lab change and narrative ability to run errands. Claims add nothing.
    x = _grid(_BINARY, _TERNARY, _TERNARY)
    o, n, z = x.T
    mass = np.where(o, 0.47, 0.53) * _three(n, 0.43 - 0.12 * o, 0.33 + 0.12 * o)
    mass *= _three(z, 0.32 - 0.06 * n, 0.30 + 0.10 * n)
    e = 0.46 + 0.19 * n + 0.14 * z + 0.08 * o - 0.035 * n * z
    arm = _score(42 - 4 * o - 5 * n - 4.2 * z - 2.1 * n * z, 5.2 + 0.9 * (n == 0) + 0.5 * o)
    return _Table(x, mass, e, arm, arm)


def _knee(law: _Law) -> _Table:
    # Most recent injection vs exercise, with the entire bag balanced by construction.
    x = _grid(_BINARY, _TERNARY, _TERNARY)
    b, v, q = x.T
    mass = np.where(b, 0.46, 0.54) * _three(v, 0.38 - 0.11 * b, 0.36 + 0.11 * b)
    mass *= _three(q, 0.39, 0.39)
    e = 0.47 + 0.13 * q + 0.08 * v + 0.105 * b - 0.105 * q * v
    y = 47 - 4 * b - 4.5 * v - 5 * q - 1.8 * q * v
    sd = 4.4 + 0.6 * b + 0.9 * (v == 0) + 0.35 * q
    amplitude = 6.2 if law.evaluation_group == "powered" else 0.55
    tau = 0.65 + amplitude * (q * (1 - 0.55 * b) + 0.48 * v + 0.45 * q * v)
    return _Table(x, mass, e, _score(y, sd), _score(y + tau, sd + 0.65 * (v == 1)))


def _metabolic(law: _Law) -> _Table:
    # Sum out poor control W *before* rendering the chart. Given the retained
    # evidence, W cannot influence any residual detail of the chart.
    x = _grid(_BINARY, range(5), range(5), _TERNARY, _TERNARY)
    x = x[x[:, 2] <= x[:, 1]]
    o, k, a, g, n = x.T

    def likelihood(w: int) -> np.ndarray:
        lab, symptom = 0.84 - 0.32 * w, 0.57 + 0.25 * w
        high, thirsty = 0.14 + 0.64 * w, 0.23 + 0.47 * w
        z = _binomial(4, k, 0.29 + 0.35 * w) * _binomial(k, a, 0.19 + 0.47 * w)
        z *= _three(g, lab * (1 - high), lab * high)
        z *= _three(n, symptom * (1 - thirsty), symptom * thirsty)
        return z

    prior = 0.29 + 0.26 * o
    healthy, poor = (1 - prior) * likelihood(0), prior * likelihood(1)
    mass = np.where(o, 0.45, 0.55) * (healthy + poor)
    post = poor / (healthy + poor)
    e = 0.15 + 0.44 * post + 0.12 * o + 0.13 * (k >= 3) - 0.06 * (g == 0)
    p0 = 0.29 + 0.41 * post + 0.07 * o
    p1 = 0.61 - 0.33 * post + 0.03 * o
    return _Table(x, mass, e, _binary(p0), _binary(p1))


def _renal(law: _Law) -> _Table:
    # Index and billing feeds are separate. Even a visit with no codes is a visit.
    x = _grid(_BINARY, _TERNARY, range(11), range(11))
    x = x[x[:, 3] <= x[:, 2]]
    o, m, k, lags = x.T
    mass = np.where(o, 0.42, 0.58) * _three(m, 0.48 - 0.13 * o, 0.31 + 0.13 * o)
    mass *= _binomial(10, k, 0.26 + 0.23 * o + 0.08 * (m == 1)) * _binomial(
        k, lags, 0.18 + 0.18 * o
    )
    density, late = (k - 4.5) / 3, 2 * lags > k
    e = 0.49 + 0.17 * density + 0.08 * m - 0.16 * late + 0.045 * o
    y = 18 + 2.3 * density + 2.5 * m + 3.4 * late + 1.2 * o
    tau = 0.6 + 4.9 * density - 3.3 * late + 2.4 * density * m
    sd = 2.9 + 0.65 * (m == 0) + 0.35 * (k >= 7)
    return _Table(x, mass, e, _score(y, sd), _score(y + tau, sd + 0.25))


def _gait(law: _Law) -> _Table:
    # Pairing between a diagnosis and a therapy on the same service, not totals.
    x = _grid(_BINARY, _TERNARY, _TERNARY)
    o, f, j = x.T
    mass = np.where(o, 0.61, 0.39) * _three(f, 0.44 - 0.13 * o, 0.32 + 0.13 * o)
    mass *= _three(j, 0.39, 0.39)
    e = 0.43 + 0.14 * j + 0.13 * f + 0.11 * o - 0.075 * f * j
    r = 0.74 * j + 0.26 * f

    def arm(a: int) -> _Arm:
        contrast = (1 - 2 * a) * r
        h1 = 0.31 + 0.05 * o + 0.03 * f + 0.235 * contrast + 0.02 * a
        h2 = 0.32 + 0.04 * o + 0.04 * f + 0.21 * contrast - 0.03 * a
        h3 = 0.20 + 0.07 * o + 0.025 * f - 0.10 * contrast
        keep2 = 0.86 - 0.11 * o - 0.06 * a + 0.04 * f
        return _survival(h1, h2, h3, keep2, 0.78 + 0.08 * j - 0.03 * f + 0.05 * a)

    return _Table(x, mass, e, arm(0), arm(1))


def _primary(law: _Law) -> _Table:
    x = _grid(range(40, 87), _BINARY, range(6), _TERNARY)
    age, smoke, k, b = x.T
    mass = (24 - np.abs(age - 63)) / 576
    smoker = 0.35 - 0.005 * (age - 45)
    mass *= np.where(smoke, smoker, 1 - smoker)
    mass *= _binomial(5, k, 0.15 + 0.20 * smoke + 0.003 * (age - 40))
    tested, low = 0.88 - 0.08 * (k == 0), 0.14 + 0.20 * smoke + 0.04 * k
    mass *= _three(b, tested * (1 - low), tested * low)
    t, u = (age - 63) / 23, k / 2 - 1
    e = 0.44 + 0.09 * t + 0.18 * smoke + 0.14 * u + 0.09 * b - 0.12 * smoke * (k >= 3)
    if law.outcome_type == "binary":
        p = 0.15 + 0.085 * t + 0.22 * smoke + 0.05 * k + 0.14 * (b == 1) + 0.055 * (b == 0)
        arm = _binary(p + 0.1 * smoke * (k > 2))
        return _Table(x, mass, e, arm, arm)
    y = 38 + 5.2 * t + 4 * smoke + 2.8 * k + 4 * b + 2.8 * t * smoke
    tau = -1.3 + 4.2 * smoke - 2.4 * b + 3.8 * t + 1.9 * u * b - 3.1 * smoke * b
    sd = 4.8 + 0.6 * k + 0.7 * (b == 0)
    return _Table(x, mass, e, _score(y, sd), _score(y + tau, sd * (0.9 + 0.35 * smoke)))


@lru_cache(maxsize=32)
def _population(law: _Law) -> _Table:
    table = {
        "pulmonary": _pulmonary,
        "cardiac": _cardiac,
        "function": _function,
        "knee": _knee,
        "metabolic": _metabolic,
        "renal": _renal,
        "gait": _gait,
        "primary": _primary,
    }[law.family_id](law)
    if not (np.all(table.mass > 0) and abs(table.mass.sum() - 1) < 1e-12):
        raise ValueError("invalid census")
    if not np.all((table.prop >= 0) & (table.prop < 1)):
        raise ValueError("invalid assignment law")
    for arm in (table.a0, table.a1):
        if not np.all(np.isfinite(arm.mu) & np.isfinite(arm.variance) & (arm.variance > 0)):
            raise ValueError("invalid outcome law")
        if arm.hazard is not None:
            g = arm.follow
            if not np.all((0 < arm.hazard) & (arm.hazard < 1)):
                raise ValueError("invalid event hazards")
            if not (np.all((g >= 0) & (g <= 1)) and np.all(np.diff(g, axis=1) <= 0)):
                raise ValueError("invalid follow-up")
    if bool(np.any(table.unsupported)) != (law.evaluation_group == "structural"):
        raise ValueError("inconsistent support")
    return table


@dataclass(frozen=True)
class _Reference:
    ate: float
    cate_sd: float
    randomized_sd: float
    naive_bias: float
    kappa: float
    eif_variance: float
    z: float | None
    bounds: tuple[float, float] | None


def _bounds(law: _Law, t: _Table) -> tuple[float, float]:
    # In both structural studies only the treated response can be missing.
    if law.outcome_type == "binary":
        lower, upper = 0.0, 1.0
    else:
        h1 = t.a1.hazard[:, 0]
        lower = _ASSESS[0] * h1 + _ASSESS[1] * (1 - h1)
        upper = _ASSESS[0] * h1 + _HORIZON * (1 - h1)
    lo = np.where(t.unsupported, lower - t.a0.mu, t.tau)
    hi = np.where(t.unsupported, upper - t.a0.mu, t.tau)
    return float(np.sum(t.mass * lo)), float(np.sum(t.mass * hi))


@lru_cache(maxsize=32)
def _reference(law: _Law) -> _Reference:
    t = _population(law)
    e, tau = t.prop, t.tau
    w = e * (1 - e)

    def avg(value: np.ndarray) -> float:
        return float(np.sum(t.mass * value))

    ate = avg(tau)
    cate_var = avg((tau - ate) ** 2)
    center = avg(0.5 * (t.a0.mu + t.a1.mu))
    scale = math.sqrt(0.5 * sum(avg(a.variance + (a.mu - center) ** 2) for a in (t.a0, t.a1)))
    bias = avg(e * t.a1.mu) / avg(e) - avg((1 - e) * t.a0.mu) / avg(1 - e) - ate
    kappa = 0.0 if np.any(w == 0) else 4.0 / avg(1 / w)
    if np.any(t.unsupported):
        return _Reference(
            ate, math.sqrt(cate_var), scale, bias, kappa, math.inf, None, _bounds(law, t)
        )
    r0, r1 = t.a0.residual, t.a1.residual
    eif = cate_var + avg(r1 / e + r0 / (1 - e))
    # Oracle centered Robinson score. Include the random signal term in the
    # variance under the actual alternative, including allocation variability.
    d = tau - avg(w * tau) / avg(w)
    signal = avg(w * d**2)
    noise = avg(w * d**2 * ((1 - e) * r1 + e * r0))
    random_signal = avg(w * (e**3 + (1 - e) ** 3) * d**4) - signal**2
    z = 0.0 if cate_var == 0 else math.sqrt(law.n_ctx) * signal / math.sqrt(noise + random_signal)
    return _Reference(ate, math.sqrt(cate_var), scale, bias, kappa, eif, z, None)


# Rendering given recorded evidence. Core assessment times and values are
# plausible synthetic observations. All other details have their own randomness.

_HOME = ("99348", "99349", "99350")
_OFFICE = ("99213", "99214", "99215")
_EMERGENCY = ("99283", "99284", "99285")
_BILLING = (
    ("office", ("I10", "E78.5", "M54.50", "J30.9", "K21.9", "M25.511"), _OFFICE),
    ("emergency", ("R07.9", "R42", "R53.1", "R10.9", "R51.9"), _EMERGENCY),
    ("laboratory", ("E78.5", "Z13.1", "R73.03", "R53.83"), ("80053", "80048", "85025", "36415")),
    ("imaging", ("R06.02", "R05.9", "R07.9"), ("71045", "71046")),
)
_VISIT_WEIGHTS = (0.55, 0.12, 0.22, 0.11)
_ROUTINE = {
    "pulmonary": ("J44.9", "R06.02", "R05.9"),
    "cardiac": ("I50.9", "I25.10", "I10"),
    "function": ("D64.9", "R53.83", "R42"),
    "knee": ("M17.11", "M25.561", "M25.562"),
    "metabolic": ("E11.9", "Z79.4", "E78.5"),
    "renal": ("N18.31", "N18.32", "I12.9"),
    "gait": ("Z91.81", "R26.89", "M25.561"),
}
_EXTRA_DX = ("I10", "E78.5", "Z79.899", "E66.9", "Z87.891")
_EXTRA_PROC = {
    "therapy": ("97530", "97140"),
    "office": ("36415", "85025"),
    "emergency": ("80048", "85025"),
    "laboratory": ("36415", "85025"),
}
_NOTES = (
    ("telephone", "Reviewed the medication list by phone."),
    ("progress", "No new allergies reported."),
    ("progress", "Discussed return precautions with the patient."),
    ("intake", "Patient arrived with a family member."),
    ("telephone", "Patient called to confirm the next visit."),
    ("clinic", "Prior outside records reviewed."),
    ("intake", "Interpreter available for this visit."),
)
_DETAILS = (
    "Preferred pharmacy confirmed.",
    "Instructions provided in writing.",
    "Transportation arranged.",
    "Contact information updated.",
    "Questions addressed.",
)
# Each of the first and second phrase lists gives interchangeable negative and
# positive observations. Absence of the specialist report has its own meaning.
_PHRASES = {
    "cardiac": (
        "cardiology",
        ("No ankle edema on exam.", "Leg swelling has resolved.", "No edema of the lower legs."),
        ("Ankle edema persists.", "Both legs are swollen today.", "Exam shows pitting edema."),
    ),
    "function": (
        "occupational therapy",
        ("Runs errands independently.", "Shops without help.", "No assistance needed for errands."),
        ("Needs help with errands.", "Cannot shop independently.", "Requires assistance to shop."),
    ),
    "metabolic": (
        "endocrinology",
        ("Denies excessive thirst.", "No recent increase in thirst.", "No polydipsia reported."),
        ("Reports excessive thirst.", "Often thirsty at night.", "Polydipsia continues."),
    ),
}
_MRC = "mMRC"
_HGB = "hemoglobin_g_dL"
_PAIN = "knee_pain_0_10"
_HBA = "HbA1c_percent"
_SBP = "systolic_mmHg"
_FEAR = "fear_of_falling_0_10"


@dataclass(frozen=True)
class _ManualSettings:
    common_loading: float = 0.72
    private_loading: float = 0.70
    # Location, scale, clipping limits and decimal precision.
    pulse: tuple = (78, 12, 40, 150, 0)
    sodium: tuple = (140, 3, 125, 154, 1)
    log_count_slope: float = 0.5
    screen_cut: float = 0.45
    lab: tuple = (4.6, 1.1, 0.3, 14, 2)
    score: tuple = (6, 2, 0, 12, 0)
    missing: float = 0.075
    extra_missing: float = 0.12
    panel_cut: float = -0.9
    # Inclusive minimum, cut and maximum, in integer measurement ticks.
    age: tuple = (45, 70, 89)
    bmi_tenths: tuple = (185, 300, 430)
    albumin_tenths: tuple = (22, 35, 50)
    older_rate: float = 0.42
    obesity_rate: float = 0.41


@dataclass(frozen=True)
class _CaptureSettings:
    ordinary: float = 0.82
    higher: float = 0.89
    lower: float = 0.16
    network_cut: int = 4
    unavailable: float = 0.25
    empty_system: float = 0.12
    secondary_code: float = 0.23
    found_setting: float = 0.91
    same_day: float = 0.36
    explicit_same_day: float = 0.4
    max_delay: int = 18
    routine_count: tuple = (0, 7)
    local_office: float = 0.55
    lookback: int = 480
    chart_count: tuple = (1, 6)
    note: float = 0.48
    measurement: float = 0.67
    within_sd: float = 0.75


@dataclass(frozen=True)
class _SpecialtySettings:
    note_lookback: int = 75
    # Single readings use integer ticks (tenths for HbA1c), cut and lookback.
    mrc: tuple = (0, 2, 4, 90)
    hba1c: tuple = (52, 80, 121, 120)
    systolic: tuple = (97, 140, 189, 45)
    fear: tuple = (0, 6, 10, 60)
    flare_windows: tuple = (90, 450)
    flare_settings: tuple = ("office", "emergency", "emergency")
    home_window: int = 120
    home_dx: tuple = ("I50.9", "I50.32")
    glucose_check_window: int = 365
    renal_service_days: tuple = (35, 365)
    renal_delay_cut: int = 7
    renal_max_delay: int = 32
    incomplete_single: float = 0.5
    hemoglobin_baseline_tenths: tuple = (100, 149)
    hemoglobin_days: tuple = (81, 260)
    hemoglobin_recent: int = 65
    hemoglobin_change_tenths: tuple = (10, 26)
    hemoglobin_stable_both: float = 0.44
    pain_baseline: tuple = (3, 7)
    pain_days: tuple = (90, 265)
    pain_recent: int = 60
    pain_change: tuple = (1, 3)
    pain_stable_both: float = 0.38
    injections: tuple = (1, 2)
    exercises: tuple = (1, 5)
    knee_service_days: tuple = (3, 360)
    knee_dx: tuple = ("M17.11", "M25.561")
    gait_pairs: tuple = (1, 3)
    minority_pair: float = 0.6
    gait_lookback: int = 320


_PANEL = _ManualSettings()
_CAPTURE = _CaptureSettings()
_CARE = _SpecialtySettings()
_ROUTINE_SERIES = (
    ("sodium_mmol_L", 139, 3.1, 125, 153, 0),
    ("creatinine_mg_dL", 1.1, 0.35, 0.4, 5, 2),
    ("pulse_bpm", 77, 10, 42, 145, 0),
    ("temperature_C", 36.8, 0.35, 35, 40, 1),
    ("fatigue_0_10", 4, 2, 0, 10, 0),
    ("sleep_quality_0_10", 6, 2, 0, 10, 0),
)


def _manual(law: _Law, cells: np.ndarray, r: np.random.Generator) -> np.ndarray:
    wide, n = law.family_id == "primary", len(cells)
    d = _WIDE if wide else _WIDTH
    # Correlated panels of vital signs, lab measurements, visit counts,
    # medications and screening indicators, with partly recorded panels.
    groups = r.standard_normal((n, d // 6))
    panel = np.repeat(groups, 6, axis=1)
    z = _PANEL.common_loading * panel + _PANEL.private_loading * r.standard_normal((n, d))

    def measured(j: int, spec: tuple) -> np.ndarray:
        center, scale, lo, hi, digits = spec
        return (center + scale * z[:, j::6]).clip(lo, hi).round(digits)

    x = np.empty_like(z)
    x[:, 0::6] = measured(0, _PANEL.pulse)
    x[:, 1::6] = measured(1, _PANEL.sodium)
    x[:, 2::6] = r.poisson(np.exp(_PANEL.log_count_slope * z[:, 2::6]))
    x[:, 3::6] = z[:, 3::6] > _PANEL.screen_cut
    x[:, 4::6] = measured(4, _PANEL.lab)
    x[:, 5::6] = measured(5, _PANEL.score)
    missing = _PANEL.missing + _PANEL.extra_missing * (panel < _PANEL.panel_cut)
    x[r.random(x.shape) < missing] = np.nan
    if wide:
        age, smoke, visits, albumin = cells.T
        x[:, _AGE], x[:, _SMOKING], x[:, _URGENT] = age, smoke, visits
        lo, cut, hi = _PANEL.albumin_tenths
        values = np.where(albumin == 1, r.integers(lo, cut, n), r.integers(cut, hi + 1, n))
        x[:, _ALBUMIN] = np.where(albumin == 0, np.nan, values / 10)
    else:
        older = cells[:, 0] if law.family_id != "knee" else r.random(n) < _PANEL.older_rate
        lo, cut, hi = _PANEL.age
        x[:, _AGE] = np.where(older, r.integers(cut, hi + 1, n), r.integers(lo, cut, n))
        obese = cells[:, 0] if law.family_id == "knee" else r.random(n) < _PANEL.obesity_rate
        lo, cut, hi = _PANEL.bmi_tenths
        x[:, _BMI] = np.where(obese, r.integers(cut, hi + 1, n), r.integers(lo, cut, n)) / 10
    return x


def _visit(
    r: random.Random,
    day: int,
    setting: str,
    dx: str,
    proc: str,
    *,
    need_dx: bool = False,
    need_proc: bool = False,
    quality: float = _CAPTURE.ordinary,
    delay: int | None = None,
) -> PatientEncounter:
    def field(first: str, pool: tuple[str, ...], needed: bool) -> tuple[str, ...] | None:
        if not needed:
            if r.random() >= quality:
                return None
            if r.random() < _CAPTURE.empty_system:
                return ()
        codes = [first]
        if pool and r.random() < _CAPTURE.secondary_code:
            second = r.choice(pool)
            if second != first:
                codes.insert(r.randrange(2), second)
        return tuple(codes)

    if delay is None:
        delay = 0 if r.random() < _CAPTURE.same_day else min(-day, r.randint(1, _CAPTURE.max_delay))
    available = day + delay if delay or r.random() < _CAPTURE.explicit_same_day else None
    return PatientEncounter(
        day,
        setting if r.random() < _CAPTURE.found_setting else None,
        field(dx, _EXTRA_DX, need_dx),
        field(proc, _EXTRA_PROC.get(setting, ()), need_proc),
        available,
    )


def _incidental(
    family: str, r: random.Random, quality: float = _CAPTURE.ordinary, delay: int | None = None
) -> PatientEncounter:
    setting, dx, proc = r.choices(_BILLING, _VISIT_WEIGHTS, k=1)[0]
    if setting == "office" and r.random() < _CAPTURE.local_office:
        dx = _ROUTINE[family]
    day = (
        -r.randint(0, _CAPTURE.lookback) if delay is None else -r.randint(*_CARE.renal_service_days)
    )
    return _visit(r, day, setting, r.choice(dx), r.choice(proc), quality=quality, delay=delay)


def _background(r: random.Random, quality: float) -> tuple[list[PatientNote], dict, dict, dict]:
    # This separate clinical chart need not have a corresponding claim.
    days = sorted(r.sample(range(-_CAPTURE.lookback, 1), r.randint(*_CAPTURE.chart_count)))
    notes = []
    for day in days:
        if r.random() < _CAPTURE.note * quality:
            kind, text = r.choice(_NOTES)
            notes.append(PatientNote(day, kind, text + " " + r.choice(_DETAILS)))

    def series(center: float, scale: float, lo: float, hi: float, digits: int = 0) -> tuple:
        baseline = r.gauss(center, scale)
        return tuple(
            (d, round(max(lo, min(hi, r.gauss(baseline, _CAPTURE.within_sd * scale))), digits))
            for d in days
            if r.random() < _CAPTURE.measurement * quality
        )

    labs = {name: series(*params) for name, *params in _ROUTINE_SERIES[:2]}
    vitals = {name: series(*params) for name, *params in _ROUTINE_SERIES[2:4]}
    pros = {name: series(*params) for name, *params in _ROUTINE_SERIES[4:]}
    return notes, labs, vitals, pros


def _knee_events(r: random.Random, order: int) -> list[PatientEncounter]:
    injection, exercise = r.randint(*_CARE.injections), r.randint(*_CARE.exercises)
    if order == 0:
        injection, exercise = r.choice(((0, 0), (injection, 0), (0, exercise)))
    codes = ["20610"] * injection + ["97110"] * exercise
    first, last_day = _CARE.knee_service_days
    days = r.sample(range(-last_day, 1 - first), len(codes))
    if order:
        last = max(days)
        days.remove(last)
        # Assign the latest date to one member of the chosen class. Preserve
        # the number and content of records in each class exactly.
        days.insert(0 if order == 1 else injection, last)
    return [
        _visit(
            r,
            day,
            "office" if code == "20610" else "therapy",
            r.choice(_CARE.knee_dx),
            code,
            need_proc=True,
        )
        for day, code in zip(days, codes)
    ]


def _gait_events(r: random.Random, j: int) -> list[PatientEncounter]:
    if j == 0:
        orientations = r.choice(([], [1, -1]))
    else:
        orientations = [j] * r.randint(*_CARE.gait_pairs)
        if len(orientations) == 3 and r.random() < _CARE.minority_pair:
            orientations[-1] = -j
    days = r.sample(range(-_CARE.gait_lookback, 0), 2 * len(orientations))
    events = []
    for sign in orientations:
        for dx, d in (("R26.81", 1), ("M62.81", -1)):
            code = "97112" if sign == d else "97110"
            events.append(_visit(r, days.pop(), "therapy", dx, code, need_dx=True, need_proc=True))
    return events


def _history(
    family: str,
    row: tuple[int, ...],
    r: random.Random,
    bg: random.Random,
    query: bool,
) -> PatientHistory:
    def reading(spec: tuple, sign: int) -> int:
        lo, cut, hi, _ = spec
        return r.randint(cut, hi) if sign == 1 else r.randint(lo, cut - 1)

    quality = _CAPTURE.ordinary
    if family == "renal":
        # In the new billing network the more complete sites change. The
        # encounter index, availability times and independent BP feed persist.
        quality = _CAPTURE.higher if (row[2] >= _CAPTURE.network_cut) != query else _CAPTURE.lower
    notes, labs, vitals, pros = _background(bg, quality)
    core: list[PatientEncounter] = []
    if family in _PHRASES:
        symptom = row[-1] if family == "metabolic" else row[1]
        if symptom:
            kind, negative, positive = _PHRASES[family]
            text = r.choice(positive if symptom == 1 else negative)
            notes.append(
                PatientNote(
                    -r.randint(0, _CARE.note_lookback), kind, text + " " + r.choice(_DETAILS)
                )
            )

    if family == "pulmonary":
        _, d, k, recent = row
        if d:
            pros[_MRC] = ((-r.randint(0, _CARE.mrc[-1]), reading(_CARE.mrc, d)),)
        cut, window = _CARE.flare_windows
        for a in range(k):
            day = -r.randint(0, cut - 1) if a < recent else -r.randint(cut, window - 1)
            setting = r.choice(_CARE.flare_settings)
            code = r.choice(_OFFICE if setting == "office" else _EMERGENCY)
            core.append(_visit(r, day, setting, "J44.1", code, need_dx=True))
    elif family == "cardiac":
        for _ in range(row[2]):
            core.append(
                _visit(
                    r,
                    -r.randint(0, _CARE.home_window - 1),
                    "home",
                    r.choice(_CARE.home_dx),
                    r.choice(_HOME),
                    need_proc=True,
                )
            )
    elif family == "function":
        z = row[2]
        base = r.randint(*_CARE.hemoglobin_baseline_tenths)
        prior = (-r.randint(*_CARE.hemoglobin_days), base / 10)
        if z or r.random() < _CARE.hemoglobin_stable_both:
            low, high = _CARE.hemoglobin_change_tenths
            change = -z * r.randint(low, high) if z else r.randint(1 - low, low - 1)
            labs[_HGB] = (prior, (-r.randint(0, _CARE.hemoglobin_recent), (base + change) / 10))
        elif r.random() < _CARE.incomplete_single:
            labs[_HGB] = (prior,)
    elif family == "knee":
        _, v, q = row
        first = r.randint(*_CARE.pain_baseline)
        prior = (-r.randint(*_CARE.pain_days), first)
        if v or r.random() < _CARE.pain_stable_both:
            pros[_PAIN] = (
                prior,
                (-r.randint(0, _CARE.pain_recent), first + v * r.randint(*_CARE.pain_change)),
            )
        elif r.random() < _CARE.incomplete_single:
            pros[_PAIN] = (prior,)
        core = _knee_events(r, q)
    elif family == "metabolic":
        _, k, a, g, _ = row
        if g:
            value = reading(_CARE.hba1c, g)
            labs[_HBA] = ((-r.randint(0, _CARE.hba1c[-1]), value / 10),)
        for j in range(k):
            dx = "E11.65" if j < a else "E11.9"
            core.append(
                _visit(
                    r,
                    -r.randint(0, _CARE.glucose_check_window - 1),
                    "office",
                    dx,
                    "82962",
                    need_dx=True,
                    need_proc=True,
                )
            )
    elif family == "renal":
        _, m, k, lags = row
        if m:
            value = reading(_CARE.systolic, m)
            vitals[_SBP] = ((-r.randint(0, _CARE.systolic[-1]), value),)
        for j in range(k):
            cut = _CARE.renal_delay_cut
            delay = r.randint(cut + 1, _CARE.renal_max_delay) if j < lags else r.randint(0, cut)
            core.append(_incidental(family, r, quality, delay))
    elif family == "gait":
        _, f, j = row
        if f:
            pros[_FEAR] = ((-r.randint(0, _CARE.fear[-1]), reading(_CARE.fear, f)),)
        core = _gait_events(r, j)

    # A missing complete feed can only present zero recorded target encounters.
    # In renal, even headers with neither code system observed count toward k.
    missing_feed = not core and bg.random() < _CAPTURE.unavailable
    if not missing_feed and family != "renal":
        core.extend(_incidental(family, bg) for _ in range(bg.randint(*_CAPTURE.routine_count)))
    bg.shuffle(core)
    visits = None if missing_feed else tuple(sorted(core, key=lambda event: event.day))
    return PatientHistory(
        tuple(sorted(notes, key=lambda note: note.day)),
        {k: v for k, v in labs.items() if v},
        {k: v for k, v in vitals.items() if v},
        {k: v for k, v in pros.items() if v},
        visits,
    )


def _read_record(family: str, manual: np.ndarray, h: PatientHistory | None) -> tuple[int, ...]:
    """Recover the sufficient observations using only available baseline data."""
    if family == "primary":
        value = manual[_ALBUMIN]
        b = 0 if np.isnan(value) else (1 if value < _PANEL.albumin_tenths[1] / 10 else -1)
        return int(manual[_AGE]), int(manual[_SMOKING]), int(manual[_URGENT]), b
    assert h is not None
    o = int(manual[_AGE] >= _PANEL.age[1])
    visits = h.encounters or ()

    def above(source: Any, key: str, cut: float) -> int:
        if not source.get(key):
            return 0
        return 1 if max(source[key], key=lambda point: point[0])[1] >= cut else -1

    def symptom() -> int:
        kind, negative, positive = _PHRASES[family]
        for note in h.notes:
            if note.note_type == kind:
                if note.text.startswith(negative):
                    return -1
                if note.text.startswith(positive):
                    return 1
                raise ValueError("unknown symptom report")
        return 0

    def trend(source: Any, key: str) -> int:
        points = sorted(source.get(key, ()))
        if len(points) < 2:
            return 0
        # Both scales are recorded to at most one decimal place.
        change = round(points[-1][1] - points[0][1], 1)
        return int(change >= 1) - int(change <= -1)

    if family == "pulmonary":
        cut, window = _CARE.flare_windows
        days = [v.day for v in visits if v.day > -window and "J44.1" in (v.icd10cm or ())]
        return o, above(h.pros, _MRC, _CARE.mrc[1]), len(days), sum(day > -cut for day in days)
    if family == "cardiac":
        k = sum(
            v.day > -_CARE.home_window and bool(set(v.cpt or ()).intersection(_HOME))
            for v in visits
        )
        return o, symptom(), k
    if family == "function":
        return o, symptom(), -trend(h.labs, _HGB)
    if family == "knee":
        inj = [v.day for v in visits if "20610" in (v.cpt or ())]
        exercise = [v.day for v in visits if "97110" in (v.cpt or ())]
        q = 0
        if inj and exercise:
            q = int(max(inj) > max(exercise)) - int(max(inj) < max(exercise))
        return int(manual[_BMI] >= _PANEL.bmi_tenths[1] / 10), trend(h.pros, _PAIN), q
    if family == "metabolic":
        checks = [v for v in visits if "82962" in (v.cpt or ())]
        abnormal = sum("E11.65" in (v.icd10cm or ()) for v in checks)
        return o, len(checks), abnormal, above(h.labs, _HBA, _CARE.hba1c[1] / 10), symptom()
    if family == "renal":
        delayed = sum(
            v.available_day is not None and v.available_day - v.day > _CARE.renal_delay_cut
            for v in visits
        )
        return o, above(h.vitals, _SBP, _CARE.systolic[1]), len(visits), delayed
    if family == "gait":
        concordance = 0
        for v in visits:
            dx, proc = v.icd10cm or (), v.cpt or ()
            d = int("R26.81" in dx) - int("M62.81" in dx)
            c = int("97112" in proc) - int("97110" in proc)
            concordance += d * c
        return o, above(h.pros, _FEAR, _CARE.fear[1]), int(np.sign(concordance))
    raise ValueError(f"Unknown family {family}")


def _split(
    law: _Law, i: int, split: str
) -> tuple[np.ndarray, np.ndarray, tuple[PatientHistory, ...] | None]:
    t = _population(law)
    n = law.n_ctx if split == "context" else law.n_q
    index = _rng(law, i, split, "census").choice(len(t.mass), n, p=t.mass)
    cells = t.x[index]
    x = _manual(law, cells, _rng(law, i, split, "manual"))
    histories = None
    if law.modality == "multimodal":
        special, bg = (_renderer(law, i, split, phase) for phase in ("specialty", "background"))
        histories = tuple(
            _history(law.family_id, tuple(row), special, bg, split == "query")
            for row in cells.tolist()
        )
    decoded = np.array(
        [
            _read_record(law.family_id, fields, None if histories is None else histories[j])
            for j, fields in enumerate(x)
        ]
    )
    if not np.array_equal(cells, decoded):
        raise RuntimeError("recording did not preserve the specified observed evidence")
    return index, x, histories


def _observations(
    law: _Law, i: int, index: np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    t = _population(law)
    r = _rng(law, i, "context", "outcome")
    n = len(index)
    mu = np.where(a, t.a1.mu[index], t.a0.mu[index])
    if law.outcome_type == "binary":
        return (r.random(n) < mu).astype(float), None
    if law.outcome_type == "continuous":
        v = np.where(a, t.a1.variance[index], t.a0.variance[index])
        noise = r.standard_t(_STUDENT_DF, n) * math.sqrt((_STUDENT_DF - 2) / _STUDENT_DF)
        return mu + np.sqrt(v) * noise, None
    hazard = np.where(a[:, None], t.a1.hazard[index], t.a0.hazard[index])
    g = np.where(a[:, None], t.a1.follow[index], t.a0.follow[index])
    failures = r.random(hazard.shape) < hazard
    first = np.min(np.where(failures, _ASSESS, _HORIZON + 1), axis=1)
    u = _rng(law, i, "context", "followup").random(n)
    end = np.where(u >= g[:, 1], _CENSOR[0], np.where(u >= g[:, 2], _CENSOR[1], _HORIZON))
    return np.minimum(first, end).astype(float), (first <= end).astype(np.int8)


def _draw(law: _Law, i: int) -> tuple[FactualStudy, OracleTruth]:
    t, ref = _population(law), _reference(law)
    ctx, x_ctx, h_ctx = _split(law, i, "context")
    q, x_q, h_q = _split(law, i, "query")
    a = (_rng(law, i, "context", "assignment").random(law.n_ctx) < t.prop[ctx]).astype(np.int8)
    y, event = _observations(law, i, ctx, a)
    identifier = _rng(law, i, "study", "id").bytes(12).hex()
    horizon = float(_HORIZON) if event is not None else None
    study = FactualStudy(
        study_id=identifier,
        outcome_type=law.outcome_type,
        modality=law.modality,
        A_ctx=a,
        Y_ctx=y,
        n_q=law.n_q,
        X_manual_ctx=x_ctx,
        X_manual_q=x_q,
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_indicator_ctx=event,
        rmst_horizon=horizon,
    )
    study.validate()

    missing_arm = bool(np.any(t.prop == 0))
    missing_follow = bool(np.any(~np.isfinite(t.a1.residual)))
    meta = {
        "law_id": law.law_id,
        "family_id": law.family_id,
        "split": "sealed_eval",
        "evaluation_group": law.evaluation_group,
        "identifiable": not (missing_arm or missing_follow),
        "structural_positivity_violation": missing_arm,
        "structural_followup_violation": missing_follow,
        "unsupported_q_mask": t.unsupported[q],
        "true_prop_ctx": t.prop[ctx],
        "true_y0_ctx": t.a0.mu[ctx],
        "true_y1_ctx": t.a1.mu[ctx],
        "true_cate_sd_ref": ref.cate_sd,
        "z_robinson_1d_ref": ref.z,
        "naive_bias_pop": ref.naive_bias,
    }
    if ref.bounds is not None:
        meta["manski_ate_bounds"] = ref.bounds
    lost = None if event is None else float(np.mean((y < _HORIZON) & (event == 0)))
    exact_null = bool(np.all(t.tau == 0))
    truth = OracleTruth(
        study_id=identifier,
        tier="adv_r8_sealed",
        regime=law.evaluation_group,
        outcome_type=law.outcome_type,
        modality=law.modality,
        n_ctx=law.n_ctx,
        n_q=law.n_q,
        mu0_q=t.a0.mu[q],
        mu1_q=t.a1.mu[q],
        cate_q=t.tau[q],
        prop_q=t.prop[q],
        sigma0_sq_q=t.a0.variance[q],
        sigma1_sq_q=t.a1.variance[q],
        ate_pop=ref.ate,
        ate_query=float(np.mean(t.tau[q])),
        eif_var_pop=ref.eif_variance,
        eif_se_n=math.sqrt(ref.eif_variance / law.n_ctx),
        kappa_ess=ref.kappa,
        ess_n=law.n_ctx * ref.kappa,
        outcome_scale=ref.randomized_sd,
        horizon=horizon,
        censor_rate_ctx=lost,
        is_null_cate=exact_null,
        is_exact_zero_effect=exact_null,
        active_manual_cols=law.active_manual_cols,
        metadata=meta,
    )
    return study, truth


def _sha(value: Any) -> str:
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode("utf-8")).hexdigest()


def _census_sha(law: _Law) -> str:
    t = _population(law)
    arrays = [t.x, t.mass, t.prop]
    for arm in (t.a0, t.a1):
        arrays.extend((arm.mu, arm.variance))
        if arm.hazard is not None:
            arrays.extend((arm.hazard, arm.follow))
    # Version- and endian-independent number strings for this numerical census.
    return _sha([(a.shape, [format(float(x), ".12g") for x in a.flat]) for a in arrays])


def compute_r8_sealed_eval_manifest() -> dict[str, Any]:
    """Commit all supported populations and generator settings, without sampling."""
    manifest = {
        "version": "round8-recorded-evidence-v1",
        "draws": _DRAWS,
        "tier": "adv_r8_sealed",
        "split": "sealed_eval",
        "laws": [
            {
                **asdict(law),
                "active_manual_cols": law.active_manual_cols,
                "census_sha256": _census_sha(law),
            }
            for law in _LAWS
        ],
        "generator": {
            "engine": "SeedSequence/PCG64, 128 little-endian bits to Random for chart streams",
            "root": _ROOT,
            "split_keys": _SPLITS,
            "phase_keys": _PHASES,
            "manual_widths": (_WIDTH, _WIDE),
            "standardized_student_df": _STUDENT_DF,
            "assessment_days": _ASSESS,
            "loss_days": _CENSOR,
            "horizon": _HORIZON,
            "precision": "discrete event innovations, inverse censor survival",
            "signal": "centered Robinson score, alternative variance",
            "scale": "marginal SD under fair independent treatment",
            "rendering": {
                "revision": "independent-charts-v1",
                "panels": asdict(_PANEL),
                "capture": asdict(_CAPTURE),
                "routine_series": _ROUTINE_SERIES,
                "clinical": asdict(_CARE),
                "transition": "renal, high volume billing network reverses at query",
                "clinical_keys": (_MRC, _HGB, _PAIN, _HBA, _SBP, _FEAR),
                "specialty": (
                    _HOME,
                    "J44.1",
                    "20610",
                    "97110",
                    "82962",
                    "E11.65",
                    "E11.9",
                    "R26.81",
                    "M62.81",
                    "97112",
                ),
                "vocabulary_sha256": _sha(
                    (
                        _OFFICE,
                        _BILLING,
                        _VISIT_WEIGHTS,
                        _ROUTINE,
                        _EXTRA_DX,
                        _EXTRA_PROC,
                        _NOTES,
                        _DETAILS,
                        _PHRASES,
                    )
                ),
            },
        },
    }
    return {**manifest, "manifest_sha256": _sha(manifest)}
