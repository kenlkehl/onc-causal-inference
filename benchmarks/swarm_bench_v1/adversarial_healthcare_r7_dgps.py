"""Sealed synthetic Round 7 studies. Generator and truth are evaluator-only.

Each population integrates over the observable chart. There is no reference
sample or fitted normalizer. The rendering and measurement streams are separate
from assignment, potential outcomes and censoring. See docs/swarm/round7/design.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, softmax

from .repeated_draw_eval import RepeatedDrawLaw
from .schema import FactualStudy, OracleTruth, OutcomeType, PatientHistory, PatientNote

_SEED = 0x88A7E1F19823DEF8CC55E18A437D310E
_REPS = 5
_TIER = "adversarial_healthcare_r7_sealed_eval"
_TOKENIZER_SHA = "9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748"
_EDGES = np.array([0.0, 28.0, 84.0, 140.0, 210.0, 270.0])
_H = float(_EDGES[-1])


@dataclass(frozen=True)
class _Spec:
    law_id: str
    family: str
    kind: OutcomeType
    group: str
    null: bool = False
    n: int = 1200
    n_q: int = 300

    @property
    def partial(self) -> bool:
        return self.group == "structural"

    @property
    def multi(self) -> bool:
        return self.group != "control"


_SPECS = (
    _Spec("r7_dexterity", "dexterity", "binary", "null", null=True),
    _Spec("r7_repletion", "repletion", "continuous", "null", null=True),
    _Spec("r7_endurance", "endurance", "continuous", "powered"),
    _Spec("r7_jaw", "jaw", "binary", "weak"),
    _Spec("r7_transfers_shared", "transfers", "binary", "powered"),
    _Spec("r7_transfers_policy", "transfers", "binary", "structural"),
    _Spec("r7_swallow_extended", "swallow", "rmst", "powered"),
    _Spec("r7_swallow_limited", "swallow", "rmst", "structural"),
    _Spec("r7_panel_burden", "burden", "continuous", "control", null=True),
    _Spec("r7_panel_pattern", "pattern", "binary", "control"),
)
ADVERSARIAL_R7_LAW_IDS = tuple(s.law_id for s in _SPECS)


@dataclass(frozen=True)
class _Chart:
    first: str
    first_levels: tuple[int, ...]
    second: str
    second_levels: tuple[int, ...]
    series: str
    note_levels: tuple[int, ...]  # increasing impairment, in the printed units


_CHARTS = {
    "dexterity": _Chart(
        "keyboard_hours_daily",
        (1, 4, 7),
        "neuropathy_grade",
        (0, 1, 2),
        "hand_pain",
        (52, 42, 32, 22),
    ),
    "repletion": _Chart(
        "age_years",
        (45, 60, 75),
        "days_since_discharge",
        (7, 14, 21),
        "nausea_rating",
        (15, 25, 35, 45),
    ),
    "endurance": _Chart(
        "training_load_watts",
        (30, 50, 70),
        "travel_minutes",
        (15, 35, 55),
        "leg_fatigue",
        (14, 18, 22, 26),
    ),
    "jaw": _Chart(
        "rescue_doses_week",
        (0, 3, 6),
        "symptom_weeks",
        (2, 6, 10),
        "chewing_pain",
        (44, 36, 28, 20),
    ),
    "transfers": _Chart(
        "home_care_hours_week",
        (0, 3, 6, 9, 12),
        "prior_admissions",
        (0, 1, 2),
        "transfer_difficulty",
        (10, 16, 22, 28),
    ),
    "swallow": _Chart(
        "referral_network",
        (0, 1, 2, 3),
        "prior_dose_gy",
        (40, 55, 70),
        "oral_pain",
        (25, 20, 15, 10),
    ),
}


@dataclass(frozen=True)
class _Mixture:
    """Distribution of the older symptom value conditional on the visible chart."""

    weights: np.ndarray  # rows x 3
    means: np.ndarray  # rows x arms x 3
    noise_sd: np.ndarray  # rows


@dataclass(frozen=True)
class _Population:
    rows: np.ndarray
    mass: np.ndarray
    e: np.ndarray
    mu: np.ndarray  # rows x arms
    var: np.ndarray
    eif_var: np.ndarray  # censoring-adjusted conditional residual variance
    lower: np.ndarray  # compatible conditional means in the nonparametric model
    upper: np.ndarray
    scale: float
    hazard: np.ndarray | None = None  # integrated hazards, rows x arms x periods
    dropout: np.ndarray | None = None  # censoring hazards at interval starts
    mixture: _Mixture | None = None

    @property
    def unsupported(self) -> np.ndarray:
        return (self.upper > self.lower).any(axis=1)


def _grid(*axes) -> np.ndarray:
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes)).astype(float)


def _mass(log_weight: np.ndarray) -> np.ndarray:
    return softmax(log_weight)


def _charts(s: _Spec) -> tuple[np.ndarray, ...]:
    """Observed sufficient statistics in natural units and their fixed codings.

    The final four columns are adverse findings in two domains at each visit.
    -1 is an internal absent-measurement sentinel, never a recorded value.
    """
    c = _CHARTS[s.family]
    ratings = (1, 4, 7)
    early = (-1, *ratings) if s.family == "repletion" else ratings
    rows = _grid(
        c.first_levels,
        c.second_levels,
        early,
        ratings,
        c.note_levels,
        c.note_levels,
        (0, 1),
        (0, 1),
        (0, 1),
        (0, 1),
    )
    g, b, u, v = rows[:, :4].T
    first = (g - c.first_levels[0]) * 2 / (c.first_levels[-1] - c.first_levels[0]) - 1
    second = (b - c.second_levels[1]) / (c.second_levels[2] - c.second_levels[1])
    earlier = np.where(u == -1, 0, (u - 4) / 3)
    recent = (v - 4) / 3
    x, y = ((rows[:, 4:6] - c.note_levels[0]) * 2 / (c.note_levels[-1] - c.note_levels[0]) - 1).T
    p, q, r, t = (2 * rows[:, 6:] - 1).T
    return rows, first, second, earlier, recent, x, y, p, q, r, t


def _binary(rows, mass, e, mu) -> _Population:
    var = mu * (1 - mu)
    absent = np.column_stack((e == 1, e == 0))
    return _Population(
        rows, mass, e, mu, var, var, np.where(absent, 0, mu), np.where(absent, 1, mu), 1.0
    )


def _continuous(rows, mass, e, mu, var, mixture=None) -> _Population:
    # Common scale = marginal SD under a fair coin intervention.
    center = mass @ mu.mean(axis=1)
    scale = float(np.sqrt(mass @ (var + (mu - center) ** 2).mean(axis=1)))
    return _Population(rows, mass, e, mu, var, var, mu, mu, scale, mixture=mixture)


def _dexterity(s: _Spec) -> _Population:
    """Hand therapy referral and persistent task difficulty. Heavy keyboard use modifies triage."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    mass = _mass(
        -0.34 * (b**2 + v**2 + u**2)
        - 0.2 * g**2
        + 0.63 * u * v
        + 0.86 * x * y
        + 0.47 * p * q
        + 0.34 * r * t
        + 0.22 * b * v
        + 0.26 * b * y
        + 0.23 * q * y
        + 0.14 * t * v
        - 0.18 * r
    )
    triage = (
        -0.12
        + 0.2 * g
        + 0.38 * b
        + 0.62 * v
        + 0.37 * (v - u)
        + 0.7 * t
        + 0.35 * r
        + 1.05 * q
        + 1.23 * g * q
        + 0.35 * p
        + 0.5 * y
        + 0.48 * (y - x)
    )
    e = 0.11 + 0.78 * expit(triage)
    risk = expit(
        -0.55
        + 0.24 * g
        + 0.5 * b
        + 0.64 * v
        + 0.2 * u
        + 0.76 * t
        + 0.27 * r
        + 0.9 * q
        + 0.8 * g * q
        + 0.3 * p
        + 0.57 * y
        + 0.25 * (y - x)
    )
    return _binary(rows, mass, e, np.column_stack((risk, risk)))


def _repletion(s: _Spec) -> _Population:
    """Dietitian referral and weight loss, sometimes without the older nausea score."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    # Factorization P(other fields) P(U | V,B) P(missing | G,B,V).
    # The first factor is normalized after summing out recording status.
    base = (
        -0.3 * (g**2 + b**2 + v**2)
        + 0.28 * g * v
        - 0.25 * b * v
        + 0.95 * x * y
        + 0.54 * p * q
        + 0.25 * r * t
        + 0.18 * p * x
        + 0.2 * q * y
        + 0.24 * v * t
        + 0.16 * p * r
        - 0.08 * q
    )
    levels = np.array([-1.0, 0.0, 1.0])
    prior = softmax((0.9 * v - 0.3 * b)[:, None] * levels - 0.42 * levels**2, axis=1)
    missing = rows[:, 2] == -1
    pm = expit(-0.55 + 0.6 * b - 0.5 * v + 0.25 * g)
    point = (u[:, None] == levels).astype(float)
    recorded_mass = np.sum(point * prior, axis=1)
    mass = _mass(base + np.log(np.where(missing, pm, (1 - pm) * recorded_mass)))
    weights = np.where(missing[:, None], prior, point)
    # No hidden score enters treatment. All terms are additive on the logit scale.
    e = expit(
        -0.12
        + 0.09 * g
        - 0.09 * b
        + 0.16 * u
        + 0.27 * v
        + 0.23 * missing
        + 0.12 * x
        + 0.34 * y
        + 0.24 * p
        + 0.58 * q
        + 0.14 * r
        + 0.38 * t
    )
    shift = (
        1.2
        + 0.27 * g
        - 0.2 * b
        + 0.42 * v
        + 0.12 * x
        + 0.51 * y
        + 0.36 * p
        + 0.94 * q
        + 0.22 * r
        + 0.5 * t
    )
    component = shift[:, None] + 0.92 * levels
    sd = 1.34 + 0.10 * (v + 1)
    mean = np.sum(weights * component, axis=1)
    variance = sd**2 + np.sum(weights * (component - mean[:, None]) ** 2, axis=1)
    mixture = _Mixture(weights, np.stack((component, component), axis=1), sd)
    return _continuous(
        rows, mass, e, np.column_stack((mean, mean)), np.column_stack((variance, variance)), mixture
    )


def _endurance(s: _Spec) -> _Population:
    """Supervised conditioning and change in walking distance, with load-dependent response."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    mass = _mass(
        -0.24 * (b**2 + u**2 + v**2)
        + 0.56 * u * v
        + 0.7 * x * y
        + 0.46 * p * q
        + 0.62 * r * t
        - 0.25 * g * u
        - 0.31 * g * x
        + 0.17 * y * q
        + 0.16 * t * v
        - 0.14 * r
    )
    e = 0.13 + 0.74 * expit(
        -0.17
        + 0.38 * g
        - 0.64 * b
        + 0.8 * v
        + 0.4 * (v - u)
        + 0.25 * p
        + 0.85 * q
        + 1.25 * g * q
        + 0.41 * t
        + 0.5 * y
        + 0.48 * (y - x)
    )
    base = (
        8
        + 6 * g
        - 5 * b
        - 13 * v
        - 5 * u
        - 11 * y
        - 8 * (y - x)
        - 6 * p
        - 15 * q
        - 6 * r
        - 8 * t
        - 12 * g * q
    )
    tau = 8 + 12 * g - 11 * q - 29 * g * q - 9 * t - 12 * (y - x) - 8 * v
    mu = np.column_stack((base, base + tau))
    sd = 32 + 3 * v + 2 * t
    return _continuous(rows, mass, e, mu, np.column_stack((sd**2, (sd + 4) ** 2)))


def _jaw(s: _Spec) -> _Population:
    """Preventive oral care and a pain flare. New swelling changes referral priority."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    mass = _mass(
        -0.29 * (g**2 + v**2 + u**2)
        + 0.33 * g * v
        + 0.42 * u * v
        + 1.12 * x * y
        + 0.3 * p * q
        + 0.45 * r * t
        + 0.21 * y * v
        + 0.19 * y * q
        + 0.19 * r * u
        - 0.23 * p
        - 0.16 * q
    )
    onset = (p < q).astype(float)
    decline = np.maximum(y - x, 0.0)
    e = 0.14 + 0.72 * expit(
        -0.65
        + 0.5 * g
        + 0.18 * b
        + 0.7 * v
        + 0.32 * t
        + 0.48 * q
        + 1.3 * onset
        + 0.85 * decline
        + 0.55 * y
    )
    base = 0.08 + 0.78 * expit(
        -0.6
        + 0.51 * g
        + 0.22 * b
        + 0.42 * u
        + 0.53 * v
        + 0.33 * r
        + 0.51 * t
        + 0.44 * q
        + 0.53 * onset
        + 0.65 * decline
        + 0.36 * y
    )
    tau = -0.012 - 0.039 * np.tanh(0.8 * q + 0.4 * (v - u) - 0.8 * y - 0.65 * t + 0.5 * g * t)
    return _binary(rows, mass, e, np.column_stack((base, base + tau)))


def _transfers(s: _Spec) -> _Population:
    """Home versus clinic rehabilitation and readmission, with two levels of program access."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    mass = _mass(
        -1.05 * g**2
        - 0.3 * b
        - 0.39 * (u**2 + v**2)
        + 0.65 * u * v
        + 0.98 * x * y
        + 0.46 * p * q
        + 0.31 * r * t
        + 0.21 * b * u
        + 0.2 * y * q
        + 0.21 * v * t
        + 0.19 * g * y
        + 0.09 * g * b
    )
    inner = 0.13 + 0.74 * expit(
        0.85 * g + 0.33 * b + 0.51 * v + 0.4 * (y - x) + 0.45 * q + 0.33 * t + 0.4 * g * q
    )
    edge = 0.0 if s.partial else 0.18
    e = np.where(g == -1, edge, np.where(g == 1, 1 - edge, inner))
    # Home assistance can be most useful to someone needing help with balance.
    center = (
        -0.64
        + 0.35 * b
        + 0.19 * u
        + 0.36 * v
        + 0.27 * y
        + 0.25 * (y - x)
        + 0.13 * p
        + 0.31 * q
        + 0.12 * r
        + 0.26 * t
    )
    diff = -0.01 - 1.3 * g - 0.63 * q - 0.92 * g * q + 0.47 * (y - x) - 0.38 * v
    mu = expit(np.column_stack((center - diff / 2, center + diff / 2)))
    return _binary(rows, mass, e, mu)


def _rmst(hazard: np.ndarray, dropout: np.ndarray) -> tuple[np.ndarray, ...]:
    """Backward survival recursion. Each period has a constant event rate.

    M is remaining restricted time given entry. The first and second moments
    of min(exponential waiting time, duration) are analytic. The innovation
    variance is Var(E[remaining time | what happened in this period]). Its
    contribution to the observed-data EIF variance is divided by G at entry.
    """
    g = np.cumprod(1 - dropout, axis=2)
    mean = np.zeros(hazard.shape[:2])
    var, adj = mean.copy(), mean.copy()
    lo, hi = mean.copy(), mean.copy()
    for j in reversed(range(len(_EDGES) - 1)):
        width = _EDGES[j + 1] - _EDGES[j]
        h, gj = hazard[:, :, j], g[:, :, j]
        surv = np.exp(-h)
        m1 = width * (-np.expm1(-h)) / h
        m2 = 2 * width**2 * (-np.expm1(-h) - h * surv) / h**2
        updated = m1 + surv * mean
        inc = m2 + surv * (2 * width * mean + mean**2) - updated**2
        var = inc + surv * var
        adj = inc / np.where(gj > 0, gj, np.nan) + surv * adj
        mean = updated
        lo = np.where(gj > 0, m1 + surv * lo, 0)
        hi = np.where(gj > 0, m1 + surv * hi, _H - _EDGES[j])
    return mean, var, adj, lo, hi


def _swallow(s: _Spec) -> _Population:
    """Swallow rehabilitation and time to feeding support, with network-specific follow-up."""
    rows, g, b, u, v, x, y, p, q, r, t = _charts(s)
    network = rows[:, 0]
    mass = _mass(
        np.log([0.36, 0.13, 0.12, 0.39])[network.astype(int)]
        - 0.29 * (b**2 + u**2 + v**2)
        + 0.5 * u * v
        + 0.82 * x * y
        + 0.52 * p * q
        + 0.35 * r * t
        + 0.21 * r * x
        + 0.14 * q * y
        + 0.19 * b * v
        + 0.09 * g * b
        - 0.12 * p
    )
    e = 0.16 + 0.68 * expit(
        -0.08
        + 0.4 * g
        + 0.34 * b
        + 0.44 * v
        + 0.6 * q
        + 0.24 * p
        + 0.28 * t
        + 0.4 * y
        + 0.36 * (y - x)
    )
    risk = (
        0.12 * g
        + 0.24 * b
        + 0.12 * u
        + 0.23 * v
        + 0.2 * y
        + 0.17 * (y - x)
        + 0.12 * p
        + 0.21 * q
        + 0.08 * r
        + 0.16 * t
    )
    # Early procedural risk competes with later benefit. Integrated hazards
    # correspond to unequal intervals, not a common probability per visit.
    slope = -0.98 * q - 0.48 * v - 0.47 * y + 0.55 * b * q
    effect = np.array([0.61, 0.27, -0.33, -0.57, -0.74]) + slope[:, None]
    sign = np.array([-0.5, 0.5])[None, :, None]
    base = np.array([0.097, 0.183, 0.19, 0.2, 0.13])
    hazard = base * np.exp(risk[:, None, None] + sign * effect[:, None, :])
    dropout = expit(
        np.array([-5.0, -3.25, -3.1, -2.98, -2.82]) + 0.46 * risk[:, None, None] + 0.34 * sign
    )
    dropout[:, :, 0] = 0
    for region, arm, j in ((1, 0, 2), (2, 1, 3)):
        dropout[network == region, arm, j] = 1.0 if s.partial else 0.29
    return _Population(rows, mass, e, *_rmst(hazard, dropout), _H, hazard, dropout)


# Ordinal lab panels. The other 120 measurements are drawn conditionally
# independently of (A, Y(0), Y(1)) given these eight visible indices.
_PANEL_WIDTH = 128
_PANEL_COLS = (101, 19, 8, 53, 122, 70, 94, 32)


def _panel() -> np.ndarray:
    return _grid(*[(-1, 0, 1)] * len(_PANEL_COLS))


def _burden(s: _Spec) -> _Population:
    """Follow-up symptom burden with nonlinear confounding by an ordinal panel."""
    rows = _panel()
    a, b, c, d, f, g, h, k = rows.T
    mass = _mass(-0.32 * (rows**2).sum(axis=1) + 0.64 * a * b + 0.42 * c * d + 0.53 * f * h)
    high = np.maximum(a + b, 0)
    cluster = (c * d > 0).astype(float)
    e = 0.11 + 0.78 * expit(
        -0.25 + 0.89 * high - 1.05 * cluster + 0.5 * f + 0.66 * g * h - 0.36 * k
    )
    m = 48 + 5.4 * high - 6.2 * cluster + 2.6 * f + 4.4 * g * h - 2.3 * k + 1.8 * c
    var = (6.8 + 0.8 * h + 0.5 * b) ** 2
    return _continuous(rows, mass, e, np.column_stack((m, m)), np.column_stack((var, var)))


def _pattern(s: _Spec) -> _Population:
    """Unplanned admission with opposing responses across two baseline panel patterns."""
    rows = _panel()
    a, b, c, d, f, g, h, k = rows.T
    mass = _mass(
        -0.4 * (rows**2).sum(axis=1) + 0.46 * a * c + 0.32 * b * k - 0.54 * h * d + 0.15 * f
    )
    e = 0.15 + 0.7 * expit(0.8 * a - 0.48 * b + 0.65 * c + 0.63 * d + 0.45 * f - 0.25 * h)
    center = -0.52 + 0.41 * a - 0.29 * b + 0.36 * c + 0.29 * d + 0.32 * f + 0.23 * k
    diff = -0.27 + 1.21 * a - 0.98 * b + 0.98 * h * g + 0.54 * f * k
    mu = expit(np.column_stack((center - diff / 2, center + diff / 2)))
    return _binary(rows, mass, e, mu)


_BUILDERS = {
    "dexterity": _dexterity,
    "repletion": _repletion,
    "endurance": _endurance,
    "jaw": _jaw,
    "transfers": _transfers,
    "swallow": _swallow,
    "burden": _burden,
    "pattern": _pattern,
}


def _paired(a: tuple[str, str], b: tuple[str, str], *sentences: str):
    """Matched clinical contrasts. Both versions of a chosen sentence share its surface."""
    return tuple(
        tuple(template.format(word) for word in (a, b)[i % 2])
        for i, template in enumerate(sentences)
    )


# Each visit documents two findings and one quantitative assessment. Slots
# 0..3 are shared, 4..5 local to context and 6..7 local to query. The same
# clinical terms occur at both sites. This is not a zero-shot vocabulary test.
R7_SEALED_LEXICON = {
    "dexterity": (
        _paired(
            ("firm", "weak"),
            ("firm", "weak"),
            "The patient kept a {} grip on the handle.",
            "Hand testing showed a {} grasp on the bottle.",
            "The examiner noted a {} grip with the dominant hand.",
            "When asked to squeeze, the patient gave a {} grip.",
            "The grip around the pen felt {} during testing.",
            "The therapist described hand grip as {} on the right.",
            "Grasp on the wooden block was {} on exam.",
            "The hand closed around the tool with a {} grip.",
        ),
        _paired(
            ("slight", "marked"),
            ("minor", "major"),
            "Finger tremor was {} during the reach.",
            "The patient described a {} tremor when writing.",
            "Spiral tracing showed a {} tremor at the wrist.",
            "A {} tremor was visible while holding the cup.",
            "The examiner observed {} shaking of the fingers.",
            "The tremor was a {} concern during fine movements.",
            "The drawing task brought out a {} tremor.",
            "The patient noticed a {} tremor while signing forms.",
        ),
        (
            "The finger test yielded {} taps in half a minute.",
            "Tap count over thirty seconds was {} on the right.",
            "The timer recorded {} finger taps in thirty seconds.",
            "During the timed trial the patient completed {} taps.",
            "A half minute of tapping produced {} contacts.",
            "The index finger tap count reached {} on testing.",
            "The counter logged {} taps in the timed exercise.",
            "We counted {} finger taps during the standard interval.",
        ),
    ),
    "repletion": (
        _paired(
            ("strong", "absent"),
            ("robust", "absent"),
            "The patient describes appetite as {} at midday.",
            "Appetite was {} when the meal tray arrived.",
            "Hunger before lunch has been {} this week.",
            "On interview, appetite at home was {}.",
            "The diet history indicates {} hunger before meals.",
            "The patient rated recent appetite as {}.",
            "The urge to eat was {} on waking.",
            "The family describes appetite as {} at dinner.",
        ),
        _paired(
            ("slight", "severe"),
            ("minor", "major"),
            "Food has a {} metallic taste in the morning.",
            "The patient reports a {} change in the taste of meat.",
            "There is a {} bitter taste with hot drinks.",
            "Distortion of familiar flavors is a {} issue at meals.",
            "The patient describes a {} change in taste after breakfast.",
            "The food diary records a {} change in flavor.",
            "Taste disturbance was {} on direct questioning.",
            "Eating bread brings a {} change in taste.",
        ),
        (
            "A typical lunch takes {} minutes to finish.",
            "The family reports a meal duration of {} minutes.",
            "The diet record shows {} minutes spent at lunch.",
            "The patient took {} minutes to finish the noon meal.",
            "Time at the table for lunch averaged {} min.",
            "Lunch lasted {} min according to the food log.",
            "The usual midday meal lasts {} minutes.",
            "Reported time to complete lunch was {} min.",
        ),
    ),
    "endurance": (
        _paired(
            ("slight", "severe"),
            ("minor", "major"),
            "The patient noted {} breathlessness on the ramp.",
            "Shortness of breath was a {} issue during warmup.",
            "A short walk produced {} dyspnea on exertion.",
            "The effort of climbing stairs caused {} breathing difficulty.",
            "Breathlessness in the hall was {} on questioning.",
            "The patient described a {} struggle to catch a breath outside.",
            "The walk from the entrance caused {} shortness of breath.",
            "Breathing difficulty was a {} concern on the incline.",
        ),
        _paired(
            ("absent", "marked"),
            ("absent", "marked"),
            "Swelling around the ankles was {} on inspection.",
            "Ankle edema appeared {} on examination.",
            "Dependent swelling was {} at both ankles.",
            "Pitting around the lower legs was {} today.",
            "Ankle swelling after activity was {} by report.",
            "Edema above the sock line was {} this morning.",
            "On standing, swelling at the ankles was {}.",
            "The patient described leg swelling as {} after walking.",
        ),
        (
            "Resting respiratory rate was {} breaths per minute.",
            "At rest the nurse counted {} breaths per minute.",
            "The breathing rate before exercise was {} per minute.",
            "Respirations at rest measured {} per minute.",
            "The seated respiratory count reached {} breaths per minute.",
            "Before walking, the rate was {} breaths per minute.",
            "The resting count was {} respirations per minute.",
            "Respiratory rate on arrival measured {} per minute.",
        ),
    ),
    "jaw": (
        _paired(
            ("absent", "marked"),
            ("absent", "marked"),
            "Swelling at the angle of the jaw was {}.",
            "Facial fullness was {} near the side of concern.",
            "Soft tissue swelling over the jaw was {} on inspection.",
            "Cheek swelling was {} on examination.",
            "Puffiness over the lower cheek was {} this morning.",
            "The nurse found swelling below the jaw to be {}.",
            "Fullness along the jawline appeared {} on review.",
            "Swelling beneath the cheek was {} when examined.",
        ),
        _paired(
            ("slight", "severe"),
            ("minor", "major"),
            "There was {} sensitivity to cold water.",
            "The patient noted a {} reaction to an iced drink.",
            "Cold sensitivity at the molars was {} by report.",
            "A cool rinse caused {} discomfort in the teeth.",
            "Cold air on the teeth produced {} discomfort.",
            "Sensitivity to cold food was a {} concern at home.",
            "The patient reported {} sensitivity to chilled foods.",
            "An iced beverage caused {} dental discomfort.",
        ),
        (
            "The maximum jaw opening was {} mm.",
            "Interincisal distance reached {} millimeters on opening.",
            "The mouth opened to {} mm between the incisors.",
            "The caliper measured a jaw opening of {} mm.",
            "On full opening, the gap was {} millimeters.",
            "Dental review found {} mm of mouth opening.",
            "Active mouth opening measured {} millimeters today.",
            "The gap between the incisors was {} mm on testing.",
        ),
    ),
    "transfers": (
        _paired(
            ("steady", "uneven"),
            ("stable", "uneven"),
            "The gait pattern was {} on level ground.",
            "The walking pattern in the hall was {} per the therapist.",
            "Gait after standing appeared {} during the walk.",
            "Foot placement was {} while turning the corner.",
            "The first steps from the chair appeared {}.",
            "Gait was {} on the way to the exam room.",
            "The observed walking pace was {} across the room.",
            "Steps across the threshold appeared {} during the visit.",
        ),
        _paired(
            ("slight", "severe"),
            ("minor", "major"),
            "The patient reported {} fear of falling during transfers.",
            "Fear of falling was a {} concern on the stairs.",
            "The patient described {} anxiety about getting out of bed.",
            "Getting into the shower caused {} concern about falling.",
            "Worry about falling was {} while using the rails.",
            "The patient noted a {} concern about losing balance.",
            "Anxiety about falling was {} at the bedside.",
            "Moving to a chair prompted {} worry about falls.",
        ),
        (
            "The timed rise and walk took {} seconds.",
            "The patient completed the chair and walking test in {} seconds.",
            "The get up and go time was {} seconds.",
            "The timer showed {} sec for the mobility circuit.",
            "The patient rose, walked and sat down in {} seconds.",
            "The timed chair to door circuit took {} sec.",
            "The standard mobility test lasted {} seconds.",
            "The rise and return task took {} sec on the clock.",
        ),
    ),
    "swallow": (
        _paired(
            ("passed", "failed"),
            ("passed", "failed"),
            "The patient {} the bedside swallow screen.",
            "The patient {} a supervised water challenge.",
            "The patient {} the liquid swallow check today.",
            "On review, the patient {} the swallowing test.",
            "The patient {} the trial with thin liquids.",
            "The patient {} the supervised sip test.",
            "At the bedside the patient {} the water screen.",
            "The patient {} a liquid challenge under observation.",
        ),
        _paired(
            ("faint", "harsh"),
            ("soft", "loud"),
            "The cough after breakfast was {} by report.",
            "The family described a {} cough after meals.",
            "A {} cough was audible during the interview.",
            "The patient had a {} cough on arrival.",
            "A {} cough followed the morning snack.",
            "The cough heard in clinic was {}.",
            "The cough sounded {} when the patient spoke.",
            "A {} cough was heard after the meal.",
        ),
        (
            "A typical sip measured {} mL in the cup.",
            "Usual volume per sip was {} mL.",
            "The patient took {} mL in a single sip.",
            "The measured amount per swallow was {} mL.",
            "The cup showed a sip volume of {} mL.",
            "The patient usually takes {} mL at a time.",
            "The therapist measured {} mL per sip.",
            "A sip from the marked cup held {} mL.",
        ),
    ),
}

_PULSE = (
    "Resting pulse was {} bpm.",
    "Pulse on arrival measured {} beats per minute.",
    "The recorded heart rate was {} bpm.",
    "Pulse after sitting was {} beats per minute.",
    "The nurse counted a pulse of {} bpm.",
    "Seated heart rate measured {} bpm.",
    "The monitor read {} beats per minute at rest.",
    "The radial pulse measured {} bpm today.",
)

_FILLER = (
    "The patient reviewed the medication list with the nurse.",
    "Contact information was checked at the desk.",
    "The patient brought a copy of the referral.",
    "The visit began after the routine intake questions.",
    "Outside records were available for review.",
    "The patient asked for a printed summary.",
    "The clinic pharmacist reviewed the allergy list.",
    "The patient prefers reminders by telephone.",
    "The nurse reviewed the parking arrangements.",
    "The intake questionnaire was completed on paper.",
    "The care team confirmed the name of the local pharmacy.",
    "The patient brought a list of questions from home.",
    "A clinic map was provided on request.",
    "The referring office sent the latest progress note.",
    "The patient agreed to a chart review.",
    "A family member joined the visit by phone.",
    "The patient read the handout in the waiting room.",
    "The clinician reviewed the primary care summary.",
    "A copy of the insurance card was scanned.",
    "The patient confirmed a preferred mailing address.",
    "The intake nurse reviewed the referral letter.",
    "The patient had questions about the appointment calendar.",
    "The office gave directions to the laboratory.",
    "The appointment desk checked the referral date.",
)
_NOTE_TYPES = ("ambulatory_exam", "therapy_visit", "nursing_review", "clinic_check")


def _histories(
    rows: np.ndarray, s: _Spec, rng: np.random.Generator, query: bool
) -> tuple[PatientHistory, ...]:
    """Render only pre-index fields with ancillary choices independent of the patient state."""
    c = _CHARTS[s.family]
    one, two, numeric = R7_SEALED_LEXICON[s.family]
    site = np.array([0, 1, 2, 3, 6, 7] if query else [0, 1, 2, 3, 4, 5])
    # One block per patient also preserves prefixes if the query size changes.
    z = rng.random((len(rows), 32 + len(_FILLER)))
    first = (6 * z[:, :4]).astype(int)
    second = (first + 1 + (5 * z[:, 4:8]).astype(int)) % 6
    slots = site[np.stack((first, second), axis=1)]
    filler = np.argsort(z[:, 32:], axis=1)[:, :6]
    out = []
    for row, code, pair, extras in zip(rows, z, slots, filler):
        notes, scores = [], []
        base = 62 + int(26 * code[8])
        days = (-60 + int(30 * code[9]), -12 + int(12 * code[10]))
        for j, day in enumerate(days):
            a, b, m, k = pair[j]
            pulse = base + int(11 * code[11 + j]) - 5
            sentences = [
                one[a][int(row[6 + j])],
                two[b][int(row[8 + j])],
                numeric[m].format(int(row[4 + j])),
                _PULSE[k].format(pulse),
            ]
            count = int(4 * code[13 + j])
            sentences.extend(_FILLER[i] for i in extras[3 * j : 3 * j + count])
            start = 17 + 7 * j
            order = np.argsort(code[start : start + len(sentences)])
            text = " ".join(sentences[i] for i in order)
            kind = _NOTE_TYPES[int(len(_NOTE_TYPES) * code[15 + j])]
            notes.append(PatientNote(float(day), kind, text))
            if row[2 + j] != -1:
                scores.append((float(day), float(row[2 + j])))
        out.append(PatientHistory(notes=tuple(notes), pros={c.series: tuple(scores)}))
    return tuple(out)


def _manual(rows: np.ndarray, s: _Spec, rng: np.random.Generator) -> np.ndarray:
    if s.multi:
        # Four ancillary fields use fixed natural ranges and no patient identifier.
        z = rng.random((len(rows), 4))
        return np.column_stack(
            (
                150 + np.floor(41 * z[:, 0]),
                rows[:, 1],
                8 + np.floor(10 * z[:, 1]),
                65 + np.floor(26 * z[:, 2]),
                rows[:, 0],
                135 + np.floor(11 * z[:, 3]),
            )
        )
    # Sixteen correlated groups of ordinal measurements. No hidden group
    # factor enters treatment or response after conditioning on the measured panel.
    n_blocks = _PANEL_WIDTH // 8
    z = rng.random((len(rows), 2 * (n_blocks + _PANEL_WIDTH)))
    values, shared = np.split(z, 2, axis=1)
    grades = (values > 0.29).astype(float) + (values > 0.71).astype(float) - 1
    centers, innovations = np.split(grades, [n_blocks], axis=1)
    keep, use_center = np.split(shared, [n_blocks], axis=1)
    for j, col in enumerate(_PANEL_COLS):
        block = col // 8
        centers[:, block] = np.where(keep[:, block] < 0.54, rows[:, j], centers[:, block])
    panel = np.where(use_center < 0.47, centers.repeat(8, axis=1), innovations)
    panel[:, _PANEL_COLS] = rows
    return panel


def _names(s: _Spec) -> tuple[str, ...]:
    if not s.multi:
        return tuple(f"assay_{i:03d}" for i in range(_PANEL_WIDTH))
    c = _CHARTS[s.family]
    return ("height_cm", c.second, "visit_hour", "diastolic_mmhg", c.first, "sodium_mmol_l")


def _reference(s: _Spec, p: _Population) -> dict[str, Any]:
    mass, e = p.mass, p.e
    tau = p.mu[:, 1] - p.mu[:, 0]
    ate = float(mass @ tau)
    w = e * (1 - e)
    naive = mass @ (e * p.mu[:, 1]) / (mass @ e) - mass @ ((1 - e) * p.mu[:, 0]) / (mass @ (1 - e))
    kappa = float(mass @ (0.25 / w)) if np.all(w > 0) else np.inf
    if s.partial:
        # No regular point-ATE influence function exists in the unrestricted model.
        variance, z, regime = np.nan, None, "partial_id_stress"
    else:
        v = p.eif_var
        variance = float(mass @ (v[:, 1] / e + v[:, 0] / (1 - e) + (tau - ate) ** 2))
        # One known direction, centered with overlap weights. This is an oracle
        # signal measure and does not assert power for a learned direction.
        d2 = (tau - mass @ (w * tau) / (mass @ w)) ** 2
        score_noise = mass @ (d2 * w * ((1 - e) * v[:, 1] + e * v[:, 0]))
        z = 0.0 if s.null else float(np.sqrt(s.n) * (mass @ (w * d2)) / np.sqrt(score_noise))
        regime = (
            "null"
            if s.null
            else "adequately_powered_hte"
            if z >= 4
            else "underpowered_hte"
            if z <= 2
            else "heterogeneous"
        )
    return {
        "ate_pop": ate,
        "eif_var_pop": variance,
        "eif_se_n": float(np.sqrt(variance / s.n)),
        "kappa_ess": kappa,
        "ess_n": s.n / kappa,
        "metadata": {
            "law_id": s.law_id,
            "family_id": s.family,
            "pair_id": s.family,
            "evaluation_group": s.group,
            "round": 7,
            "split": "sealed_eval",
            "identifiable": not s.partial,
            "hte_power_regime": regime,
            "z_robinson_1d_ref": z,
            "naive_bias_pop": float(naive - ate),
            "true_cate_sd_ref": float(np.sqrt(mass @ (tau - ate) ** 2)),
            "target_unsupported_mass": float(mass @ p.unsupported),
            "unsupported_arm_mass": (mass @ (p.upper > p.lower)).tolist(),
            "structural_positivity_violation": s.partial and s.kind == "binary",
            "structural_followup_violation": s.partial and s.kind == "rmst",
            "oracle_scope": "observed_pre_index_chart",
        },
    }


def _bounds(p: _Population, idx: np.ndarray | None = None) -> list[float]:
    lo, hi = p.lower[:, 1] - p.upper[:, 0], p.upper[:, 1] - p.lower[:, 0]
    if idx is None:
        return [float(p.mass @ lo), float(p.mass @ hi)]
    return [float(lo[idx].mean()), float(hi[idx].mean())]


def _survival(
    p: _Population,
    idx: np.ndarray,
    a: np.ndarray,
    event_rng: np.random.Generator,
    censor_rng: np.random.Generator,
) -> tuple[dict[str, Any], np.ndarray]:
    assert p.hazard is not None and p.dropout is not None
    h, d = p.hazard[idx, a], p.dropout[idx, a]
    wait = event_rng.exponential(size=h.shape) / h
    times = _EDGES[:-1] + wait * np.diff(_EDGES)
    event = np.where(wait < 1, times, np.inf).min(axis=1)
    censor = np.where(censor_rng.random(d.shape) < d, _EDGES[:-1], _H).min(axis=1)
    observed = np.minimum(event, censor)
    # G(t) = P(C >= t). Observations censored at an endpoint are still at risk there.
    g = np.prod(np.where(_EDGES[:-1] < observed[:, None], 1 - d, 1), axis=1)
    return {
        "Y_ctx": observed.copy(),
        "event_time_ctx": observed,
        "event_indicator_ctx": event <= censor,
        "rmst_horizon": _H,
    }, g


def _continuous_factual(
    p: _Population,
    idx: np.ndarray,
    a: np.ndarray,
    noise: np.random.Generator,
    latent: np.random.Generator,
) -> np.ndarray:
    eps = noise.standard_normal(len(idx))
    m = p.mixture
    if m is None:
        return p.mu[idx, a] + np.sqrt(p.var[idx, a]) * eps
    cut = np.cumsum(m.weights[idx, :-1], axis=1)
    component = (latent.random((len(idx), 1)) >= cut).sum(axis=1)
    return m.means[idx, a, component] + m.noise_sd[idx] * eps


def _stream(s: _Spec, d: int, channel: int) -> np.random.Generator:
    return np.random.default_rng([_SEED, ADVERSARIAL_R7_LAW_IDS.index(s.law_id), d, channel])


def _sample(
    draw_idx: int, *, s: _Spec, p: _Population, n_q: int | None = None
) -> tuple[FactualStudy, OracleTruth]:
    if not 0 <= draw_idx < _REPS:
        raise ValueError("Outside sealed draw bank")
    n_q = s.n_q if n_q is None else n_q
    if n_q < 1:
        raise ValueError("Expected a positive query size")
    rng = partial(_stream, s, draw_idx)
    ctx = rng(0).choice(len(p.mass), size=s.n, p=p.mass)
    query = rng(1).choice(len(p.mass), size=n_q, p=p.mass)
    a = (rng(2).random(s.n) < p.e[ctx]).astype(np.int8)
    study_id = hashlib.sha256(f"{_SEED}/{s.law_id}/{draw_idx}".encode()).hexdigest()[:32]
    ref = _reference(s, p)
    md = ref.pop("metadata")
    md.update(
        true_prop_ctx=p.e[ctx],
        true_y0_ctx=p.mu[ctx, 0],
        true_y1_ctx=p.mu[ctx, 1],
        true_ite_ctx=p.mu[ctx, 1] - p.mu[ctx, 0],
        unsupported_ctx_mask=p.unsupported[ctx],
        unsupported_q_mask=p.unsupported[query],
        unsupported_ctx_frac=float(p.unsupported[ctx].mean()),
        unsupported_query_share=float(p.unsupported[query].mean()),
        unsupported_arm_ctx_mask=p.upper[ctx] > p.lower[ctx],
        unsupported_arm_q_mask=p.upper[query] > p.lower[query],
    )
    if s.kind in ("rmst", "binary"):
        md.update(outcome_domain_bounds=[0.0, p.scale], outcome_domain_known_to_estimator=True)
    if s.partial:
        md.update(
            manski_ate_bounds=_bounds(p),
            manski_query_bounds=_bounds(p, query),
            compatible_mu_lower_q=p.lower[query],
            compatible_mu_upper_q=p.upper[query],
        )
    censor_rate = None
    if s.kind == "rmst":
        assert p.dropout is not None
        outcomes, md["true_g_obs_ctx"] = _survival(p, ctx, a, rng(3), rng(4))
        md["true_g_horizon_ctx"] = np.prod(1 - p.dropout[ctx], axis=2)
        md["true_g_horizon_q"] = np.prod(1 - p.dropout[query], axis=2)
        censor_rate = float(
            np.mean((~outcomes["event_indicator_ctx"]) & (outcomes["event_time_ctx"] < _H))
        )
    elif s.kind == "binary":
        outcomes = {"Y_ctx": rng(3).random(s.n) < p.mu[ctx, a]}
    else:
        outcomes = {"Y_ctx": _continuous_factual(p, ctx, a, rng(3), rng(4))}
    ctx_rows, q_rows = p.rows[ctx], p.rows[query]
    study = FactualStudy(
        study_id=study_id,
        outcome_type=s.kind,
        modality="multimodal" if s.multi else "tabular_only",
        A_ctx=a,
        n_q=n_q,
        manual_feature_names=_names(s),
        X_manual_ctx=_manual(ctx_rows, s, rng(5)),
        X_manual_q=_manual(q_rows, s, rng(6)),
        histories_ctx=_histories(ctx_rows, s, rng(7), False) if s.multi else None,
        histories_q=_histories(q_rows, s, rng(8), True) if s.multi else None,
        **outcomes,
    )
    tau = p.mu[query, 1] - p.mu[query, 0]
    truth = OracleTruth(
        study_id=study_id,
        tier=_TIER,
        regime=s.law_id,
        outcome_type=s.kind,
        modality=study.modality,
        n_ctx=s.n,
        n_q=n_q,
        mu0_q=p.mu[query, 0],
        mu1_q=p.mu[query, 1],
        cate_q=tau,
        prop_q=p.e[query],
        sigma0_sq_q=p.var[query, 0],
        sigma1_sq_q=p.var[query, 1],
        ate_query=float(tau.mean()),
        outcome_scale=p.scale,
        horizon=study.horizon,
        censor_rate_ctx=censor_rate,
        is_null_cate=s.null,
        is_exact_zero_effect=s.null,
        active_manual_cols=(4, 1) if s.multi else _PANEL_COLS,
        metadata=md,
        **ref,
    )
    return study, truth


def _law(s: _Spec) -> RepeatedDrawLaw:
    make = _BUILDERS[s.family]
    p = make(s)
    return RepeatedDrawLaw(
        law_id=s.law_id,
        concealed_prefix="",
        description=make.__doc__ or "",
        identification_stratum="partial_id_stress" if s.partial else "identifiable",
        outcome_type=s.kind,
        modality="multimodal" if s.multi else "tabular_only",
        n_ctx=s.n,
        n_q=s.n_q,
        default_reps=_REPS,
        is_null_cate=s.null,
        is_exact_zero_effect=s.null,
        target_population="Common baseline distribution, standardized over observed charts",
        adjustment_assumption="Exchangeability given all observed pre-index measurements and text",
        censoring_assumption=(
            "Independent given arm and observed chart, subject to network observation limits"
            if s.kind == "rmst"
            else "Uncensored"
        ),
        sampler=partial(_sample, s=s, p=p),
        metadata=_reference(s, p)["metadata"],
    )


def get_adversarial_healthcare_r7_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the sealed laws. Calling this function does not sample a cohort."""
    return [_law(s) for s in _SPECS]


def compute_r7_sealed_eval_manifest() -> dict[str, Any]:
    """Bind the law bank, seeds, generator source, schemas and benchmark dependencies."""
    here = Path(__file__).resolve()
    deps = (
        "schema.py",
        "oracles.py",
        "metrics.py",
        "repeated_draw_eval.py",
        "content_free_text_controls.py",
        "tokenizer_surface_controls.py",
        "assertion_lexical_controls.py",
    )
    hashes = {f: hashlib.sha256((here.parent / f).read_bytes()).hexdigest() for f in deps}
    key = "oci/swarm_pipeline/schema.py"
    hashes[key] = hashlib.sha256((here.parents[2] / key).read_bytes()).hexdigest()
    payload = {
        "suite": _TIER,
        "version": 1,
        "round": 7,
        "law_ids": list(ADVERSARIAL_R7_LAW_IDS),
        "n_laws": len(_SPECS),
        "default_reps": _REPS,
        "generator_source_sha256": hashlib.sha256(here.read_bytes()).hexdigest(),
        "dependency_sha256": hashes,
        "tokenizer_sha256": _TOKENIZER_SHA,
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**payload, "manifest_sha256": hashlib.sha256(data).hexdigest()}
