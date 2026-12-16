"""Treatment and outcome mechanisms (spec section 4, 2026-12-09).

A :class:`Draw` fixes one mechanism over a corpus: standardized (optionally
nonlinearly shaped) treatment and outcome terms, pairwise interaction terms,
a modifier function ``g`` (linear, threshold, U-shaped quadratic, saturating,
band, conjunction, or nonlinear interaction), the effect ``tau = delta0 + delta1 * g``
on the link scale, and the intercepts found by root-finding. Every center,
scale, and knot is stored on the draw so it applies identically to the corpus
table and to simulated tables in ``projection.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from heldout_bench.contexts import CONTEXTS, ContextSpec
from heldout_bench.world import COMORBIDITIES, DEFICITS, INSURANCE_LEVELS, LABS, SES_BINARY

PROPENSITY_CLIP = (0.03, 0.97)
TREAT_RATE = (0.35, 0.65)
CONTROL_RISK = (0.20, 0.45)
ITE_SD = (0.04, 0.12)
MAX_ABS_ATE = 0.15
NULL_MIN_BIAS = 0.04
RARE = (0.05, 0.12)
COMMON = (0.25, 0.50)
TREATMENT_COEF = (0.4, 0.9)
OUTCOME_COEF = (0.3, 0.8)
INTERACTION_COEF = (0.25, 0.55)
#: Largest link-scale effect scale the effect solver may use (``|delta1|``); with modifiers in
#: ``[0, 1]`` and effect ratios at most 1, ``|tau| <= 2 * MAX_EFFECT_SCALE``.
MAX_EFFECT_SCALE = 6.0

LOG_COLUMNS = frozenset({"creatinine", "platelets", "anc", "ldh", "bilirubin", "alt",
                         "marrow_blasts", "ki67", "tumor_size_cm", "lab_cadence_ratio"})
#: Nonnegative count and day sources that continuous modifier forms read on the ``log1p`` scale
#: (sources in ``LOG_COLUMNS`` use ``log``, as their terms do).
LOG1P_MODIFIER_SOURCES = frozenset({"lab_burst_14d", "cross_modal_burst_7d", "note_burst_14d",
                                    "note_count_180", "pro_burst_14d", "pro_count_180",
                                    "pro_recency_days", "ed_visits_90"})
#: Continuous modifier forms winsorize their (transformed) source, and interaction forms their
#: product, at these corpus percentiles and map the winsorized range onto ``[0, 1]``, so a
#: handful of patients in a heavy tail cannot dominate the ITE.
MODIFIER_WINSOR_PERCENTILES = (5.0, 95.0)
CORE_NUMERIC = ("age", "weight_kg", "ecog", "medication_count", "neuropathy_grade", *LABS)
CORE_BINARY = ("male", *(c.name for c in COMORBIDITIES), *(d.name for d in DEFICITS), "polypharmacy")
SES_CANDIDATES = ("insurance_tier", *(s.name for s in SES_BINARY))
PRO_ONLY_CANDIDATES = (
    "pro_fatigue",
    "pro_pain_mean",
    "pro_dyspnea_mean",
    "pro_appetite_mean",
    "pro_fatigue_slope",
    "pro_dropoff_60d",
    "pro_burst_14d",
    "has_pro_modality",
    "pro_count_180",
    "pro_recency_days",
)
NONLINEAR_SHAPES = ("linear", "quadratic", "tanh", "hinge_pos", "hinge_neg", "step", "band")

MNAR_BY_GENERATOR = {
    "notes_only": ("pack_years", "alcohol_per_week", "weight_loss_pct"),
    "longitudinal": ("pack_years", "alcohol_per_week"),
    "longitudinal_no_pros": ("pack_years", "alcohol_per_week"),
    "pros_only": (),
}

#: Columns each class reads (beyond confounders); the table must provide them.
CLASS_SOURCES = {
    "V1": ("crcl",),
    "V2": ("platelet_band", "bilirubin_band", "ecog_band"),
    "V3": ("albumin", "hemoglobin", "ecog"),
    "V4": ("frailty_count",),
    "V5": ("log_ldh_ratio",),
    "L1": ("crcl_slope_180",),
    "L2": ("albumin", "ed_visits_90"),
    "L3": ("hemoglobin", "pro_fatigue", "weight_change_180"),
    "L4": ("ldh_jump_60",),
    "L5": ("platelet_nadir_180", "anc_cv_180"),
    "L6": ("days_since_discharge",),
    "S1": ("crcl", "ecog", "hearing_loss", "neuropathy_grade", "anc"),
    "S2": ("crcl",),
    "S3": (),
    "E1": ("ses_barrier_score", "insurance_tier", "transport_barrier",
           "financial_distress", "outside_fragmented_care"),
    "E2": ("ses_barrier_score", "insurance_tier", "transport_barrier",
           "financial_distress", "outside_fragmented_care"),
    "P1_burst": ("lab_burst_14d", "lab_cadence_ratio"),
    "P2_dropout": ("pro_dropoff_60d", "pro_completion_rate", "has_pro_modality"),
    "P2_pro_only": ("pro_dropoff_60d", "pro_burst_14d", "has_pro_modality", "pro_count_180"),
    "P3_cross": ("note_burst_14d", "note_count_180"),
    "mnar": (),
    "latent": ("latent_frailty",),
}

S1_CRITERIA = (
    ("crcl", ">=", 60.0),
    ("ecog", "<=", 1.0),
    ("hearing_loss", "==", 0.0),
    ("neuropathy_grade", "<", 2.0),
    ("anc", ">=", 1.5),
)
POSITIVITY_STRATA = (
    ("ecog", ">=", 3.0),
    ("crcl", "<", 30.0),
    ("bilirubin_band", "==", 2.0),
    ("platelet_band", "==", 2.0),
)
POSITIVITY_RANGE = (0.02, 0.15)
S1_PREVALENCE = (0.30, 0.70)


class MechanismError(ValueError):
    """A table cannot support the requested mechanism."""


# --------------------------------------------------------------------------
# Terms, interactions, and nonlinear modifiers
# --------------------------------------------------------------------------


def _apply_shape(z: np.ndarray, shape: str, knot: float) -> np.ndarray:
    if shape == "linear":
        return z
    if shape == "quadratic":
        return (z - knot) ** 2
    if shape == "tanh":
        return np.tanh(1.25 * (z - knot))
    if shape == "hinge_pos":
        return np.maximum(0.0, z - knot)
    if shape == "hinge_neg":
        return np.maximum(0.0, knot - z)
    if shape == "step":
        return (z >= knot).astype(float)
    if shape == "band":
        return (np.abs(z - knot) <= 0.85).astype(float)
    raise ValueError(f"unknown term shape {shape!r}")


@dataclass
class Term:
    """``coef * (shape((transform(column) - center) / scale) - out_center) / out_scale``."""

    name: str
    transform: str  # identity | log | level
    center: float
    scale: float
    coef: float
    shape: str = "linear"
    knot: float = 0.0
    out_center: float = 0.0
    out_scale: float = 1.0

    def raw(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        if self.transform == "level":
            if self.name == "insurance_tier":
                lookup = {level: i for i, level in enumerate(INSURANCE_LEVELS)}
            else:
                spec = context.feature(self.name)
                lookup = {level: i for i, level in enumerate(spec.levels)}
            return table[self.name].map(lookup).to_numpy(dtype=float)
        values = table[self.name].to_numpy(dtype=float)
        if self.transform == "log":
            with np.errstate(invalid="ignore"):
                return np.where(np.isfinite(values), np.log(np.maximum(values, 1e-3)), np.nan)
        return values

    def unit_value(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        raw = self.raw(table, context)
        filled = np.where(np.isfinite(raw), raw, self.center)
        z = (filled - self.center) / self.scale
        if self.shape == "linear":
            return z
        shaped = _apply_shape(z, self.shape, self.knot)
        return (shaped - self.out_center) / self.out_scale

    def value(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        return self.coef * self.unit_value(table, context)


@dataclass
class InteractionTerm:
    """``coef * (a.unit_value * b.unit_value - out_center) / out_scale``."""

    a: Term
    b: Term
    out_center: float
    out_scale: float
    coef: float

    def value(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        prod = self.a.unit_value(table, context) * self.b.unit_value(table, context)
        return self.coef * (prod - self.out_center) / self.out_scale

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "InteractionTerm":
        return cls(
            a=Term(**record["a"]),
            b=Term(**record["b"]),
            out_center=float(record["out_center"]),
            out_scale=float(record["out_scale"]),
            coef=float(record["coef"]),
        )


def _transform_for(name: str, context: ContextSpec) -> str:
    if name == "insurance_tier":
        return "level"
    if any(spec.name == name and spec.kind == "categorical" for spec in context.features):
        return "level"
    return "log" if name in LOG_COLUMNS else "identity"


def make_term(
    table: pd.DataFrame,
    context: ContextSpec,
    name: str,
    coef: float,
    *,
    shape: str = "linear",
    knot: float = 0.0,
) -> Term | None:
    term = Term(name, _transform_for(name, context), 0.0, 1.0, coef)
    raw = term.raw(table, context)
    finite = raw[np.isfinite(raw)]
    if finite.size < 2:
        return None
    scale = float(np.std(finite))
    if not np.isfinite(scale) or scale < 1e-9:
        return None
    center = float(np.mean(finite))
    term.center = center
    term.scale = scale
    # Only apply nonlinear transforms when the variable has >= 4 distinct observed levels.
    if shape != "linear" and np.unique(finite).size >= 4:
        z = (np.where(np.isfinite(raw), raw, center) - center) / scale
        shaped = _apply_shape(z, shape, knot)
        out_scale = float(np.std(shaped))
        if np.isfinite(out_scale) and out_scale >= 1e-4:
            term.shape = shape
            term.knot = float(knot)
            term.out_center = float(np.mean(shaped))
            term.out_scale = out_scale
    return term


def make_interaction(
    table: pd.DataFrame,
    context: ContextSpec,
    a: Term,
    b: Term,
    coef: float,
) -> InteractionTerm | None:
    ua = Term(a.name, a.transform, a.center, a.scale, 1.0, a.shape, a.knot, a.out_center, a.out_scale)
    ub = Term(b.name, b.transform, b.center, b.scale, 1.0, b.shape, b.knot, b.out_center, b.out_scale)
    prod = ua.unit_value(table, context) * ub.unit_value(table, context)
    out_scale = float(np.std(prod))
    if not np.isfinite(out_scale) or out_scale < 1e-5:
        return None
    return InteractionTerm(a=ua, b=ub, out_center=float(np.mean(prod)), out_scale=out_scale, coef=float(coef))


def _sample_shape(rng: np.random.Generator, *, nl_prob: float = 0.55) -> tuple[str, float]:
    if rng.random() >= nl_prob:
        return "linear", 0.0
    shape = str(rng.choice(["quadratic", "tanh", "hinge_pos", "hinge_neg", "step", "band"]))
    knot = float(rng.uniform(-0.5, 0.5)) if shape in ("quadratic", "hinge_pos", "hinge_neg", "step", "band") else 0.0
    return shape, knot


def candidate_columns(context: ContextSpec, generator: str = "notes_only") -> list[str]:
    """Variables written for every patient (confounder and prognostic candidates)."""

    if generator == "pros_only":
        return list(PRO_ONLY_CANDIDATES)
    return [*CORE_NUMERIC, *CORE_BINARY, *SES_CANDIDATES, *(spec.name for spec in context.features)]


def _compare(values: np.ndarray, op: str, threshold: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        if op == ">=":
            return values >= threshold
        if op == "<=":
            return values <= threshold
        if op == "<":
            return values < threshold
        if op == ">":
            return values > threshold
        if op == "==":
            return values == threshold
    raise ValueError(f"unknown comparison {op!r}")


def _column(table: pd.DataFrame, name: str) -> np.ndarray:
    if name not in table.columns:
        raise MechanismError(f"the table has no column {name!r}")
    if name == "insurance_tier":
        lookup = {level: i for i, level in enumerate(INSURANCE_LEVELS)}
        return table[name].map(lookup).to_numpy(dtype=float)
    return table[name].to_numpy(dtype=float)


def modifier_source(table: pd.DataFrame, context: ContextSpec, spec: dict[str, Any]) -> np.ndarray:
    source = spec["source"]
    if source == "calvert":
        return np.minimum(_column(table, "crcl"), 125.0) + 25.0
    if source == "albumin_x_ed":
        return (4.5 - _column(table, "albumin")) * _column(table, "ed_visits_90")
    if source == "exp_discharge":
        days = _column(table, "days_since_discharge")
        return np.where(np.isfinite(days), np.exp(-np.abs(days) / 60.0), 0.0)
    if source == "index":
        total = np.zeros(len(table))
        for name, center, scale, sign in spec["components"]:
            vals = _column(table, name)
            filled = np.where(np.isfinite(vals), vals, center)
            total += sign * (filled - center) / scale
        return total
    if source == "conjunction":
        ok = np.ones(len(table), dtype=bool)
        for name, op, threshold in spec["criteria"]:
            ok &= _compare(_column(table, name), op, threshold)
        return ok.astype(float)
    if source == "stratum":
        name, level = spec["feature"], spec["level"]
        values = table[name]
        if context.feature(name).kind == "binary":
            return values.to_numpy(dtype=bool).astype(float) if level == "present" else (~values.to_numpy(dtype=bool)).astype(float)
        return (values == level).to_numpy(dtype=float)
    if source == "bands":
        band = _column(table, spec["band"])
        weights = spec["weights"]
        return np.select([band == 1, band == 2], [weights[0], weights[1]], 0.0)
    return _column(table, source)


def _modifier_transform(source: str) -> str:
    if source in LOG_COLUMNS:
        return "log"
    if source in LOG1P_MODIFIER_SOURCES:
        return "log1p"
    return "identity"


def _transform_source(x: np.ndarray, transform: str) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        if transform == "log":
            return np.where(np.isfinite(x), np.log(np.maximum(x, 1e-3)), np.nan)
        if transform == "log1p":
            return np.where(np.isfinite(x), np.log1p(np.maximum(x, 0.0)), np.nan)
    if transform == "identity":
        return x
    raise ValueError(f"unknown modifier transform {transform!r}")


def apply_robust(x: np.ndarray, robust: dict[str, Any] | None) -> np.ndarray:
    """Transform and winsorize a modifier source as stored on the spec (unchanged without one)."""

    if not robust:
        return x
    tx = _transform_source(np.asarray(x, dtype=float), str(robust["transform"]))
    lo, hi = (float(v) for v in robust["clip"])
    return np.where(np.isfinite(tx), np.clip(tx, lo, hi), np.nan)


def _robustify(
    x: np.ndarray,
    source_spec: dict[str, Any],
    *,
    percentiles: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The robust source (log/log1p for counts and ratios, winsorized) and its stored constants."""

    transform = _modifier_transform(str(source_spec.get("source", "")))
    tx = _transform_source(np.asarray(x, dtype=float), transform)
    finite = tx[np.isfinite(tx)]
    if finite.size == 0:
        return tx, source_spec
    pct = MODIFIER_WINSOR_PERCENTILES if percentiles is None else percentiles
    lo, hi = (float(v) for v in np.percentile(finite, pct))
    robust = {"transform": transform, "clip": [lo, hi]}
    return apply_robust(x, robust), {**source_spec, "robust": robust}


def _winsor_limits(raw: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(raw, MODIFIER_WINSOR_PERCENTILES)]


def modifier_value(table: pd.DataFrame, context: ContextSpec, spec: dict[str, Any]) -> np.ndarray:
    form = spec["form"]
    if form == "interact":
        g_l = modifier_value(table, context, spec["left"])
        g_r = modifier_value(table, context, spec["right"])
        if spec.get("centered", False):
            raw = (g_l - float(spec["left_mean"])) * (g_r - float(spec["right_mean"]))
        else:
            raw = g_l * g_r
        if "clip" in spec:
            raw = np.clip(raw, *(float(v) for v in spec["clip"]))
        lo, hi = float(spec["lo"]), float(spec["hi"])
        g = (raw - lo) / (hi - lo)
        return np.where(np.isfinite(g), g, 0.0)
    x = modifier_source(table, context, spec)
    if form in ("scaled", "quadratic", "saturating"):
        x = apply_robust(x, spec.get("robust"))
    if form == "identity":
        return np.where(np.isfinite(x), x, 0.0)
    if form == "threshold":
        op = "<=" if spec["direction"] == "below" else ">="
        return _compare(x, op, spec["cut"]).astype(float)
    if form == "scaled":
        lo, hi = spec["lo"], spec["hi"]
        g = (x - lo) / (hi - lo)
        g = 1.0 - g if spec["direction"] == "descending" else g
        return np.where(np.isfinite(g), g, 0.0)
    if form == "quadratic":
        center, scale, knot = float(spec["center"]), float(spec["scale"]), float(spec["knot"])
        filled = np.where(np.isfinite(x), x, center)
        raw = ((filled - center) / scale - knot) ** 2
        lo, hi = float(spec["lo"]), float(spec["hi"])
        g = (raw - lo) / (hi - lo)
        if "robust" in spec:
            g = np.clip(g, 0.0, 1.0)
        return np.where(np.isfinite(g), g, 0.0)
    if form == "saturating":
        center, scale = float(spec["center"]), float(spec["scale"])
        filled = np.where(np.isfinite(x), x, center)
        raw = np.tanh(1.5 * (filled - center) / scale)
        lo, hi = float(spec["lo"]), float(spec["hi"])
        g = (raw - lo) / (hi - lo)
        g = 1.0 - g if spec.get("direction") == "descending" else g
        return np.where(np.isfinite(g), g, 0.0)
    if form == "band":
        with np.errstate(invalid="ignore"):
            in_band = (x >= float(spec["cut_lo"])) & (x <= float(spec["cut_hi"]))
        return in_band.astype(float)
    raise ValueError(f"unknown modifier form {form!r}")


def _prevalence_target(rng: np.random.Generator) -> tuple[str, float]:
    if rng.random() < 0.5:
        return "rare", float(rng.uniform(*RARE))
    return "common", float(rng.uniform(*COMMON))


def choose_cut(x: np.ndarray, direction: str, target: float) -> tuple[float, float]:
    """The observed value whose threshold gives the prevalence nearest ``target``."""

    finite = np.sort(x[np.isfinite(x)])
    if finite.size == 0:
        raise MechanismError("no finite values to threshold")
    values = np.unique(finite)
    n = len(x)
    if direction == "below":
        prevalence = np.searchsorted(finite, values, side="right") / n
    else:
        prevalence = (finite.size - np.searchsorted(finite, values, side="left")) / n
    i = int(np.argmin(np.abs(prevalence - target)))
    return float(values[i]), float(prevalence[i])


def _threshold(x: np.ndarray, source_spec: dict[str, Any], direction: str,
               rng: np.random.Generator) -> dict[str, Any]:
    label, target = _prevalence_target(rng)
    cut, achieved = choose_cut(x, direction, target)
    return {**source_spec, "form": "threshold", "direction": direction, "cut": cut,
            "prevalence_class": label, "prevalence_target": target, "prevalence": achieved}


def _scaled(x: np.ndarray, source_spec: dict[str, Any], direction: str) -> dict[str, Any]:
    """Linear map of the winsorized (and log-transformed) source onto ``[0, 1]``."""

    rx, spec = _robustify(x, source_spec)
    finite = rx[np.isfinite(rx)]
    if finite.size == 0:
        raise MechanismError("no finite values to scale")
    lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-9:
        # Nearly constant after winsorizing: keep the transformed source's full range.
        rx, spec = _robustify(x, source_spec, percentiles=(0.0, 100.0))
        finite = rx[np.isfinite(rx)]
        lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-9:
        raise MechanismError(f"modifier source {source_spec['source']!r} is constant")
    return {**spec, "form": "scaled", "direction": direction, "lo": lo, "hi": hi}


def _quadratic(x: np.ndarray, source_spec: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    rx, spec = _robustify(x, source_spec)
    finite = rx[np.isfinite(rx)]
    if finite.size < 2 or np.unique(finite).size < 3:
        return _scaled(x, source_spec, "ascending")
    center = float(np.mean(finite))
    scale = float(np.std(finite))
    if scale < 1e-9:
        return _scaled(x, source_spec, "ascending")
    knot = float(rng.uniform(-0.35, 0.35))
    raw = ((np.where(np.isfinite(rx), rx, center) - center) / scale - knot) ** 2
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 1e-9:
        return _scaled(x, source_spec, "ascending")
    return {**spec, "form": "quadratic", "center": center, "scale": scale, "knot": knot, "lo": lo, "hi": hi}


def _saturating(x: np.ndarray, source_spec: dict[str, Any], direction: str) -> dict[str, Any]:
    rx, spec = _robustify(x, source_spec)
    finite = rx[np.isfinite(rx)]
    if finite.size < 2:
        return _scaled(x, source_spec, direction)
    center = float(np.mean(finite))
    scale = float(np.std(finite))
    if scale < 1e-9:
        return _scaled(x, source_spec, direction)
    raw = np.tanh(1.5 * (np.where(np.isfinite(rx), rx, center) - center) / scale)
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo < 1e-9:
        return _scaled(x, source_spec, direction)
    return {**spec, "form": "saturating", "direction": direction,
            "center": center, "scale": scale, "lo": lo, "hi": hi}


def _band(x: np.ndarray, source_spec: dict[str, Any]) -> dict[str, Any]:
    finite = x[np.isfinite(x)]
    if finite.size < 4 or np.unique(finite).size < 3:
        return _scaled(x, source_spec, "ascending")
    q_lo, q_hi = (float(v) for v in np.percentile(finite, [25, 75]))
    prev = float(np.mean((x >= q_lo) & (x <= q_hi)))
    if prev < 0.05 or prev > 0.92:
        return _scaled(x, source_spec, "ascending")
    return {**source_spec, "form": "band", "cut_lo": q_lo, "cut_hi": q_hi, "prevalence": prev}


def _interact_modifiers(
    table: pd.DataFrame,
    context: ContextSpec,
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    centered: bool = True,
) -> dict[str, Any]:
    g_l = modifier_value(table, context, left)
    g_r = modifier_value(table, context, right)
    m_l, m_r = float(np.mean(g_l)), float(np.mean(g_r))
    raw = (g_l - m_l) * (g_r - m_r) if centered else g_l * g_r
    # Winsorize the product and map the winsorized range onto [0, 1].
    clip: list[float] | None = _winsor_limits(raw)
    if clip[1] - clip[0] < 1e-9:
        clip = None
        lo, hi = float(raw.min()), float(raw.max())
    else:
        lo, hi = clip
    if hi - lo < 1e-9:
        return left
    spec = {
        "source": f"{left.get('source', 'a')}_x_{right.get('source', 'b')}",
        "form": "interact",
        "left": left,
        "right": right,
        "centered": centered,
        "left_mean": m_l,
        "right_mean": m_r,
        "lo": lo,
        "hi": hi,
    }
    if clip is not None:
        spec["clip"] = clip
    return spec


def _diverse_single_modifier(
    x: np.ndarray,
    spec: dict[str, Any],
    direction: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Randomly pick among threshold, quadratic (U-shaped), saturating, band, or scaled forms."""
    choice = str(rng.choice(["threshold", "quadratic", "saturating", "band", "scaled"],
                            p=[0.28, 0.22, 0.22, 0.14, 0.14]))
    if choice == "threshold":
        return _threshold(x, spec, direction, rng)
    if choice == "quadratic":
        return _quadratic(x, spec, rng)
    if choice == "saturating":
        return _saturating(x, spec, direction)
    if choice == "band":
        return _band(x, spec)
    return _scaled(x, spec, direction)


def build_modifier(cls: str, table: pd.DataFrame, context: ContextSpec, rng: np.random.Generator,
                   generator: str) -> dict[str, Any]:
    """The modifier spec of one class, fitted to the corpus table."""

    def src(source: str, **extra: Any) -> tuple[np.ndarray, dict[str, Any]]:
        spec = {"source": source, **extra}
        return modifier_source(table, context, spec), spec

    if cls == "V1":
        x, spec = src("crcl")
        return _threshold(x, spec, "below", rng)
    if cls == "V2":
        options = []
        for band in CLASS_SOURCES["V2"]:
            values = _column(table, band)
            top = float(np.mean(values == 2))
            if 0.005 <= top <= 0.12 and np.mean(values >= 1) <= 0.5:
                options.append(band)
        band = str(rng.choice(options)) if options else "ecog_band"
        if rng.random() < 0.5:
            weights = (1.0, 1.0 + float(rng.uniform(1.0, 2.0)))
        else:
            weights = (1.0, -float(rng.uniform(0.5, 1.5)))
        values = _column(table, band)
        return {"source": "bands", "band": band, "weights": list(weights), "form": "identity",
                "prevalence": float(np.mean(values >= 1)), "top_prevalence": float(np.mean(values == 2))}
    if cls == "V3":
        source = str(rng.choice(["albumin", "hemoglobin", "ecog"]))
        x, spec = src(source)
        return _threshold(x, spec, "above" if source == "ecog" else "below", rng)
    if cls == "V4":
        x, spec = src("frailty_count")
        return _scaled(x, spec, "ascending")
    if cls == "V5":
        x, spec = src("log_ldh_ratio")
        return _scaled(x, spec, "ascending")
    if cls == "L1":
        x, spec = src("crcl_slope_180")
        return _scaled(x, spec, "descending")
    if cls == "L2":
        x, spec = src("albumin_x_ed")
        return _scaled(x, spec, "ascending")
    if cls == "L3":
        components = []
        for name, sign in (("hemoglobin", 1.0), ("pro_fatigue", -1.0), ("weight_change_180", 1.0)):
            values = _column(table, name)
            finite = values[np.isfinite(values)]
            scale = float(np.std(finite)) if finite.size >= 2 else 1.0
            scale = scale if scale > 1e-6 else 1.0
            mean = float(np.mean(finite)) if finite.size >= 1 else 0.0
            components.append([name, mean, scale, sign])
        x, spec = src("index", components=components)
        return _scaled(x, spec, "ascending")
    if cls == "L4":
        x, spec = src("ldh_jump_60")
        return _threshold(x, spec, "above", rng)
    if cls == "L5":
        if rng.random() < 0.5:
            x, spec = src("platelet_nadir_180")
            return _scaled(x, spec, "descending")
        x, spec = src("anc_cv_180")
        return _scaled(x, spec, "ascending")
    if cls == "L6":
        x, spec = src("exp_discharge")
        return _scaled(x, spec, "ascending")
    if cls == "S1":
        target = float(rng.uniform(*S1_PREVALENCE))
        best = None
        for _ in range(40):
            k = int(rng.integers(2, 5))
            picks = sorted(int(i) for i in rng.choice(len(S1_CRITERIA), size=k, replace=False))
            criteria = [list(S1_CRITERIA[i]) for i in picks]
            x, spec = src("conjunction", criteria=criteria)
            gap = abs(float(np.mean(x)) - target)
            if best is None or gap < best[0]:
                best = (gap, spec, float(np.mean(x)))
        _, spec, prevalence = best
        return {**spec, "form": "identity", "prevalence_target": target, "prevalence": prevalence}
    if cls == "S2":
        x, spec = src("calvert")
        return _scaled(x, spec, "ascending")
    if cls == "S3":
        feature, level = context.rare_stratum
        x, spec = src("stratum", feature=feature, level=level)
        return {**spec, "form": "identity", "prevalence": float(np.mean(x))}
    if cls == "E1":
        # SES confounds T and Y0 only; tau is a purely clinical function on the link scale (SES still
        # moves the risk-difference ITE through baseline risk).
        clin_pool = ["V1", "V3", "V4", "V5"]
        if generator in ("longitudinal", "longitudinal_no_pros") and "crcl_slope_180" in table.columns:
            clin_pool.extend(["L1", "L4"])
        clin_cls = str(rng.choice(clin_pool))
        return build_modifier(clin_cls, table, context, rng, generator)
    if cls == "E2":
        # SES/access barriers act as both confounder AND legitimate nonlinear/interacting modifier.
        mode = str(rng.choice(["threshold", "interact", "conjunction", "nonlinear"], p=[0.25, 0.35, 0.20, 0.20]))
        if mode == "threshold":
            x, spec = src("ses_barrier_score")
            cut = 2.0 if float(np.mean(x >= 2.0)) >= 0.08 else 1.0
            return {**spec, "form": "threshold", "direction": "above", "cut": cut,
                    "prevalence": float(np.mean(x >= cut))}
        if mode == "interact":
            x_s, s_spec = src("ses_barrier_score")
            partner = str(rng.choice(["ecog", "frailty_count", "albumin", "age"]))
            x_p, p_spec = src(partner)
            left = _saturating(x_s, s_spec, "ascending")
            right = _scaled(x_p, p_spec, "descending" if partner == "albumin" else "ascending")
            return _interact_modifiers(table, context, left, right, centered=bool(rng.random() < 0.5))
        if mode == "conjunction":
            cands = [
                [["transport_barrier", ">=", 1.0], ["ecog", ">=", 1.0]],
                [["financial_distress", ">=", 1.0], ["insurance_tier", ">=", 1.0]],
                [["outside_fragmented_care", ">=", 1.0], ["frailty_count", ">=", 2.0]],
            ]
            for criteria in [cands[i] for i in rng.permutation(len(cands))]:
                x, spec = src("conjunction", criteria=criteria)
                prev = float(np.mean(x))
                if 0.05 <= prev <= 0.70:
                    return {**spec, "form": "identity", "prevalence": prev}
            x, spec = src("ses_barrier_score")
            return _threshold(x, spec, "above", rng)
        x, spec = src("ses_barrier_score")
        return _quadratic(x, spec, rng) if rng.random() < 0.5 else _saturating(x, spec, "ascending")
    if cls == "P1_burst":
        # Within-modality lab burstiness / cadence with nonlinear & interacting forms.
        mode = str(rng.choice(["pure_nl", "interact", "conjunction"], p=[0.45, 0.40, 0.15]))
        col = str(rng.choice(["lab_burst_14d", "lab_cadence_ratio"]))
        x, spec = src(col)
        if mode == "pure_nl":
            return _diverse_single_modifier(x, spec, "above", rng)
        if mode == "interact":
            partner = str(rng.choice(["albumin", "log_ldh_ratio", "ecog", "hemoglobin"]))
            x_p, p_spec = src(partner)
            left = _diverse_single_modifier(x, spec, "above", rng)
            right = _scaled(x_p, p_spec, "descending" if partner in ("albumin", "hemoglobin") else "ascending")
            return _interact_modifiers(table, context, left, right, centered=bool(rng.random() < 0.5))
        cut, _ = choose_cut(x, "above", 0.30)
        x_c, c_spec = src("conjunction", criteria=[[col, ">=", cut], ["ecog", ">=", 1.0]])
        prev = float(np.mean(x_c))
        if 0.04 <= prev <= 0.85:
            return {**c_spec, "form": "identity", "prevalence": prev}
        return _diverse_single_modifier(x, spec, "above", rng)
    if cls == "P2_dropout":
        # Informative PRO drop-off / completion rate with nonlinear & clinical interactions.
        mode = str(rng.choice(["pure_nl", "interact", "conjunction"], p=[0.40, 0.45, 0.15]))
        col = str(rng.choice(["pro_dropoff_60d", "pro_completion_rate"]))
        x, spec = src(col)
        if mode == "pure_nl":
            return _diverse_single_modifier(x, spec, "below", rng)
        if mode == "interact":
            partner = str(rng.choice(["pro_fatigue", "albumin", "ecog", "weight_change_180"]))
            x_p, p_spec = src(partner)
            left = _diverse_single_modifier(x, spec, "below", rng)
            right = _scaled(x_p, p_spec, "descending" if partner in ("albumin", "weight_change_180") else "ascending")
            return _interact_modifiers(table, context, left, right, centered=bool(rng.random() < 0.5))
        cut, _ = choose_cut(x, "below", 0.35)
        x_c, c_spec = src("conjunction", criteria=[[col, "<=", cut], ["ecog", ">=", 1.0]])
        prev = float(np.mean(x_c))
        if 0.04 <= prev <= 0.85:
            return {**c_spec, "form": "identity", "prevalence": prev}
        return _diverse_single_modifier(x, spec, "below", rng)
    if cls == "P2_pro_only":
        # 100% identifiable strictly from the PRO modality alone (clinical PRO + PRO presence/dropout).
        mode = str(rng.choice(["dropout_nl", "presence_nl", "interact_pres_clin", "interact_clin", "conjunction"],
                              p=[0.25, 0.20, 0.25, 0.15, 0.15]))
        if mode == "dropout_nl":
            x, spec = src("pro_dropoff_60d")
            return _diverse_single_modifier(x, spec, "below", rng)
        if mode == "presence_nl":
            col = str(rng.choice(["pro_count_180", "pro_burst_14d", "pro_recency_days"]))
            x, spec = src(col)
            return _diverse_single_modifier(x, spec, "above", rng)
        if mode == "interact_pres_clin":
            p_col = str(rng.choice(["pro_dropoff_60d", "pro_count_180", "pro_burst_14d"]))
            c_col = str(rng.choice(["pro_fatigue", "pro_pain_mean", "pro_dyspnea_mean"]))
            x_p, p_spec = src(p_col)
            x_c, c_spec = src(c_col)
            left = _diverse_single_modifier(x_p, p_spec, "below" if p_col == "pro_dropoff_60d" else "above", rng)
            right = _saturating(x_c, c_spec, "ascending")
            return _interact_modifiers(table, context, left, right, centered=bool(rng.random() < 0.5))
        if mode == "interact_clin":
            x_a, a_spec = src("pro_fatigue_slope")
            x_b, b_spec = src("pro_pain_mean")
            return _interact_modifiers(
                table, context, _saturating(x_a, a_spec, "ascending"),
                _scaled(x_b, b_spec, "ascending"), centered=bool(rng.random() < 0.5)
            )
        x_d, _ = src("pro_dropoff_60d")
        x_f, _ = src("pro_fatigue")
        c_d, _ = choose_cut(x_d, "below", 0.45)
        c_f, _ = choose_cut(x_f, "above", 0.45)
        x_c, c_spec = src("conjunction", criteria=[["pro_dropoff_60d", "<=", c_d], ["pro_fatigue", ">=", c_f]])
        prev = float(np.mean(x_c))
        if 0.05 <= prev <= 0.85:
            return {**c_spec, "form": "identity", "prevalence": prev}
        x, spec = src("pro_dropoff_60d")
        return _diverse_single_modifier(x, spec, "below", rng)
    if cls == "P3_cross":
        if generator in ("longitudinal", "longitudinal_no_pros") and "cross_modal_burst_7d" in table.columns:
            mode = str(rng.choice(["xm_nl", "lab_x_note", "xm_x_clin"], p=[0.35, 0.35, 0.30]))
            if mode == "xm_nl":
                x, spec = src("cross_modal_burst_7d")
                return _diverse_single_modifier(x, spec, "above", rng)
            if mode == "lab_x_note":
                x_l, l_spec = src("lab_burst_14d")
                x_n, n_spec = src("note_burst_14d")
                return _interact_modifiers(
                    table, context,
                    _saturating(x_l, l_spec, "ascending"),
                    _scaled(x_n, n_spec, "ascending"),
                    centered=bool(rng.random() < 0.5),
                )
            x_xm, xm_spec = src("cross_modal_burst_7d")
            partner = str(rng.choice(["ecog", "log_ldh_ratio", "ses_barrier_score"]))
            x_p, p_spec = src(partner)
            return _interact_modifiers(
                table, context,
                _diverse_single_modifier(x_xm, xm_spec, "above", rng),
                _scaled(x_p, p_spec, "ascending"),
                centered=bool(rng.random() < 0.5),
            )
        # Notes-only note cadence & burstiness (nonlinear + interactions with clinical/SES).
        mode = str(rng.choice(["note_nl", "note_x_clin", "note_x_ses"], p=[0.40, 0.35, 0.25]))
        col = str(rng.choice(["note_burst_14d", "note_count_180"]))
        x, spec = src(col)
        if mode == "note_nl":
            return _diverse_single_modifier(x, spec, "above", rng)
        partner = str(rng.choice(["ecog", "albumin", "frailty_count"])) if mode == "note_x_clin" else "ses_barrier_score"
        x_p, p_spec = src(partner)
        return _interact_modifiers(
            table, context,
            _diverse_single_modifier(x, spec, "above", rng),
            _scaled(x_p, p_spec, "descending" if partner == "albumin" else "ascending"),
            centered=bool(rng.random() < 0.5),
        )
    if cls == "mnar":
        source = str(rng.choice(MNAR_BY_GENERATOR[generator]))
        x, spec = src(source)
        return _threshold(x, spec, "above", rng)
    if cls == "latent":
        x, spec = src("latent_frailty")
        return _scaled(x, spec, "ascending")
    raise ValueError(f"unknown mechanism class {cls!r}")


# --------------------------------------------------------------------------
# Draws
# --------------------------------------------------------------------------


def inverse_link(link: str, eta: np.ndarray) -> np.ndarray:
    if link == "logit":
        return expit(eta)
    if link == "cloglog":
        return -np.expm1(-np.exp(np.minimum(eta, 30.0)))
    if link in ("identity", "cox"):
        return np.asarray(eta, dtype=float)
    raise ValueError(f"unknown link {link!r}")


@dataclass
class Draw:
    """One mechanism over one corpus (JSON round-trips through ``to_json``)."""

    dgp: str
    context: str
    mechanism: str
    cell: str
    regime: str
    link: str
    treatment_terms: list[Term]
    alpha: float
    outcome_terms: list[Term]
    intercept: float
    modifier: dict[str, Any]
    delta0: float
    delta1: float
    treatment_interactions: list[InteractionTerm] = field(default_factory=list)
    outcome_interactions: list[InteractionTerm] = field(default_factory=list)
    positivity: dict[str, Any] | None = None
    targets: dict[str, float] = field(default_factory=dict)
    achieved: dict[str, float] = field(default_factory=dict)
    outcome_type: str = "binary"
    outcome_params: dict[str, Any] = field(default_factory=dict)

    @property
    def context_spec(self) -> ContextSpec:
        return CONTEXTS[self.context]

    def positivity_mask(self, table: pd.DataFrame) -> np.ndarray:
        if self.positivity is None:
            return np.zeros(len(table), dtype=bool)
        name, op, threshold = self.positivity["stratum"]
        return _compare(_column(table, name), op, threshold)

    def propensity(self, table: pd.DataFrame) -> np.ndarray:
        context = self.context_spec
        lin = self.alpha + sum((t.value(table, context) for t in self.treatment_terms), np.zeros(len(table)))
        if self.treatment_interactions:
            lin = lin + sum((it.value(table, context) for it in self.treatment_interactions), np.zeros(len(table)))
        e = np.clip(expit(lin), *PROPENSITY_CLIP)
        if self.positivity is not None:
            e = np.where(self.positivity_mask(table), float(self.positivity["treatment"]), e)
        return e

    def tau(self, table: pd.DataFrame) -> np.ndarray:
        g = modifier_value(table, self.context_spec, self.modifier)
        return self.delta0 + self.delta1 * g

    def outcome_linear_predictor(self, table: pd.DataFrame) -> np.ndarray:
        context = self.context_spec
        eta = self.intercept + sum((t.value(table, context) for t in self.outcome_terms), np.zeros(len(table)))
        if self.outcome_interactions:
            eta = eta + sum((it.value(table, context) for it in self.outcome_interactions), np.zeros(len(table)))
        return eta

    def risks(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        eta = self.outcome_linear_predictor(table)
        tau = self.tau(table)
        if self.outcome_type == "rmst":
            from causal_programs.rmst import arm_mean

            return arm_mean(eta, 0., self.outcome_params), arm_mean(eta, tau, self.outcome_params)
        return inverse_link(self.link, eta), inverse_link(self.link, eta + tau)

    def evaluate(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        e = self.propensity(table)
        mu0, mu1 = self.risks(table)
        return {"true_prop": e, "true_y0": mu0, "true_y1": mu1, "true_ite": mu1 - mu0,
                "true_in_overlap": ~self.positivity_mask(table)}

    def sample(self, table: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """Oracle frame for the corpus: truths plus factual treatment and outcome."""

        out = self.evaluate(table)
        u_t = rng.random(len(table))
        u_y = rng.random(len(table))
        treatment = (u_t < out["true_prop"]).astype(np.int8)
        if self.outcome_type == "binary":
            risk = np.where(treatment == 1, out["true_y1"], out["true_y0"])
            outcome = (u_y < risk).astype(np.int8)
            return pd.DataFrame({**out, "treatment": treatment, "outcome": outcome})
        if self.outcome_type == "continuous":
            mu_obs = np.where(treatment == 1, out["true_y1"], out["true_y0"])
            noise_sd = float(self.outcome_params.get("noise_sd", 1.0))
            if "noise" in self.outcome_params:
                from causal_programs.continuous import sample_outcome

                score = (out["true_y0"] - self.outcome_params["control_mean"]) / self.outcome_params["unit"]
                outcome = sample_outcome(out["true_y0"], out["true_y1"], treatment, score, self.outcome_params, rng)
            else:
                outcome = mu_obs + rng.normal(0.0, noise_sd, size=len(table))
            return pd.DataFrame({**out, "treatment": treatment, "outcome": outcome.astype(np.float64)})
        if self.outcome_type == "rmst":
            from causal_programs.rmst import sample_followup

            eta = self.outcome_linear_predictor(table)
            censor_score = None
            if self.outcome_params["censoring"] == "covariate":
                # Only use information documented in the corresponding record view.
                # A latent modifier or an incompletely documented term in eta cannot
                # drive this censoring regime, even in the sensitivity cells.
                cov = self.outcome_params.get("censor_covariate")
                if cov is None:
                    raise ValueError("Regenerate the RMST draw to specify an observed censoring covariate")
                censor_score = np.nan_to_num(table[cov].to_numpy(dtype=np.float64) - 1.5, nan=0.)
            y, event = sample_followup(
                eta,
                self.tau(table),
                treatment,
                self.outcome_params,
                rng,
                censor_score=censor_score,
            )
            return pd.DataFrame({**out, "treatment": treatment, "outcome": y, "event": event})
        if self.outcome_type == "survival":
            eta_obs = np.where(treatment == 1, out["true_y1"], out["true_y0"])
            shape = float(self.outcome_params.get("weibull_shape", 1.2))
            base_scale = float(self.outcome_params.get("base_scale", 1.0))
            censor_rate = float(self.outcome_params.get("censor_rate", 0.5))
            censor_dep = float(self.outcome_params.get("censor_dependence", 0.0))
            u_ev = np.clip(u_y, 1e-12, 1.0 - 1e-12)
            haz_mult = np.exp(np.clip(eta_obs, -8.0, 8.0))
            t_ev = base_scale * ((-np.log(u_ev)) / haz_mult) ** (1.0 / max(shape, 0.25))
            u_c = np.clip(rng.random(len(table)), 1e-12, 1.0 - 1e-12)
            c_rate = censor_rate * np.exp(
                np.clip(censor_dep * (eta_obs - float(eta_obs.mean())), -4.0, 4.0)
            )
            t_c = -np.log(u_c) / np.maximum(c_rate, 1e-8)
            obs_time = np.maximum(np.minimum(t_ev, t_c), 1e-4).astype(np.float64)
            event = (t_ev <= t_c).astype(np.int8)
            return pd.DataFrame({**out, "treatment": treatment, "outcome": obs_time, "event": event})
        raise ValueError(f"unsupported outcome_type {self.outcome_type!r}")

    def to_json(self) -> dict[str, Any]:
        record = asdict(self)
        if self.outcome_type == "binary" and not self.outcome_params:
            record.pop("outcome_type", None)
            record.pop("outcome_params", None)
        record["prevalence_class"] = self.modifier.get("prevalence_class")
        record["modifier_form"] = self.modifier.get("form")
        record["modifier_source"] = self.modifier.get("source")
        return record

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "Draw":
        # Exported oracle metadata adds provenance and the reference-pool
        # scoring denominator. Neither is a parameter of the structural draw.
        extras = {"prevalence_class", "modifier_form", "modifier_source",
                  "corpus", "arm", "generator", "outcome_scale"}
        data = {k: v for k, v in record.items() if k not in extras}
        data.setdefault("outcome_type", "binary")
        data.setdefault("outcome_params", {})
        data["treatment_terms"] = [Term(**t) for t in data["treatment_terms"]]
        data["outcome_terms"] = [Term(**t) for t in data["outcome_terms"]]
        data["treatment_interactions"] = [
            InteractionTerm.from_json(it) for it in data.get("treatment_interactions") or ()
        ]
        data["outcome_interactions"] = [
            InteractionTerm.from_json(it) for it in data.get("outcome_interactions") or ()
        ]
        return cls(**data)


def _signed(rng: np.random.Generator, bounds: tuple[float, float], k: int) -> np.ndarray:
    return rng.uniform(*bounds, size=k) * rng.choice([-1.0, 1.0], size=k)


def _root(fn, lo: float = -20.0, hi: float = 20.0) -> float:
    f_lo, f_hi = fn(lo), fn(hi)
    if f_lo > 0:
        return lo
    if f_hi < 0:
        return hi
    return float(brentq(fn, lo, hi, xtol=1e-10))


def _solve_alpha(draw: Draw, table: pd.DataFrame, target: float) -> None:
    def gap(alpha: float) -> float:
        draw.alpha = alpha
        return float(np.mean(draw.propensity(table))) - target

    draw.alpha = _root(gap)


def _solve_intercept(draw: Draw, table: pd.DataFrame, target: float) -> None:
    def gap(b: float) -> float:
        draw.intercept = b
        return float(np.mean(draw.risks(table)[0])) - target

    draw.intercept = _root(gap)


def _propensity_clip_fraction(propensity: np.ndarray, in_overlap: np.ndarray) -> float:
    """Share at a probability bound outside deliberately deterministic strata."""
    p = propensity[in_overlap]
    lo, hi = PROPENSITY_CLIP
    return float(np.mean((p <= lo) | (p >= hi))) if p.size else 0.0


def _strengthen_null_confounding(
    draw: Draw,
    table: pd.DataFrame,
    treat_rate_target: float,
    min_bias: float,
    target_mean: float,
) -> None:
    """Increase confounding on non-binary null draws, preserving baseline centering."""
    def recenter_fn():
        draw.intercept += target_mean - float(draw.outcome_linear_predictor(table).mean())

    if abs(naive_bias(draw, table)) >= min_bias:
        return
    y_by_name = {t.name: t for t in draw.outcome_terms}
    shared = [(t_term, y_by_name[t_term.name]) for t_term in draw.treatment_terms if t_term.name in y_by_name]
    if not shared:
        return
    for t_term, y_term in shared:
        y_term.shape = t_term.shape
        y_term.knot = t_term.knot
        y_term.out_center = t_term.out_center
        y_term.out_scale = t_term.out_scale
        y_term.coef = abs(y_term.coef) * np.sign(t_term.coef)
    # Interactions snapshot unit transforms. Recenter each product on the
    # design population after aligning the main effects. A product can turn
    # constant, in which case there is no interaction left to include.
    draw.outcome_interactions = [
        rebuilt for it in draw.outcome_interactions
        if (rebuilt := make_interaction(table, draw.context_spec,
                                        y_by_name[it.a.name], y_by_name[it.b.name], it.coef)) is not None
    ]
    recenter_fn()
    # Limit amplification to 1.18**4 (<2). Do not sacrifice overlap to
    # hit a confounding target, including when the initial draw clips >5%.
    in_overlap = ~draw.positivity_mask(table)
    max_clipped = max(.05, _propensity_clip_fraction(draw.propensity(table), in_overlap))
    for _ in range(4):
        if abs(naive_bias(draw, table)) >= min_bias:
            break
        before = draw.alpha, [(t.coef, y.coef) for t, y in shared]
        for t_term, y_term in shared:
            t_term.coef *= 1.18
            y_term.coef *= 1.18
        _solve_alpha(draw, table, treat_rate_target)
        if _propensity_clip_fraction(draw.propensity(table), in_overlap) > max_clipped:
            draw.alpha, old_coefs = before
            for (t_term, y_term), (beta, gamma) in zip(shared, old_coefs, strict=True):
                t_term.coef, y_term.coef = beta, gamma
            break
        recenter_fn()


def naive_bias(draw: Draw, table: pd.DataFrame) -> float:
    """Expected arm-mean difference minus the ATE (confounding bias)."""

    out = draw.evaluate(table)
    e, mu0, mu1 = out["true_prop"], out["true_y0"], out["true_y1"]
    treated = np.sum(e * mu1) / np.sum(e)
    control = np.sum((1 - e) * mu0) / np.sum(1 - e)
    return float(treated - control - np.mean(mu1 - mu0))


def _deltas(regime: str, scale: float, ratio: float) -> tuple[float, float]:
    if regime == "null":
        return 0.0, 0.0
    if regime == "benefit":
        return -ratio * scale, -scale
    if regime == "harm":
        return ratio * scale, scale
    if regime == "crossover":
        return -ratio * scale, scale
    if regime == "reverse_crossover":
        return ratio * scale, -scale
    raise ValueError(f"unknown regime {regime!r}")


def _ite_sd_at(draw: Draw, table: pd.DataFrame, regime: str, ratio: float, scale: float) -> float:
    draw.delta0, draw.delta1 = _deltas(regime, scale, ratio)
    mu0, mu1 = draw.risks(table)
    return float(np.std(mu1 - mu0))


def _solve_effect(draw: Draw, table: pd.DataFrame, regime: str, ratio: float, target_sd: float) -> float:
    """Set ``delta0``/``delta1`` so the RD ITE has standard deviation ``target_sd``; returns it."""

    grid = np.geomspace(0.01, MAX_EFFECT_SCALE, 60)
    sds = np.array([_ite_sd_at(draw, table, regime, ratio, s) for s in grid])
    above = np.nonzero(sds >= target_sd)[0]
    if above.size == 0:
        best = grid[int(np.argmax(sds))]
        _ite_sd_at(draw, table, regime, ratio, best)
        return float(sds.max())
    i = int(above[0])
    if i == 0:
        _ite_sd_at(draw, table, regime, ratio, grid[0])
        return float(sds[0])
    scale = brentq(lambda s: _ite_sd_at(draw, table, regime, ratio, s) - target_sd, grid[i - 1], grid[i],
                   xtol=1e-8)
    return _ite_sd_at(draw, table, regime, ratio, scale)


def resolve_class(mechanism: str, cell: str, rng: np.random.Generator) -> str:
    if cell == "secondary_mnar":
        return "mnar"
    if cell == "secondary_latent":
        return "latent"
    if cell == "secondary_positivity":
        return str(rng.choice(["V1", "V2", "V3", "V4", "V5"]))
    return mechanism


def _positivity(table: pd.DataFrame, rng: np.random.Generator) -> dict[str, Any]:
    options = []
    for name, op, threshold in POSITIVITY_STRATA:
        prevalence = float(np.mean(_compare(_column(table, name), op, threshold)))
        if POSITIVITY_RANGE[0] <= prevalence <= POSITIVITY_RANGE[1]:
            options.append(([name, op, threshold], prevalence))
    if options:
        stratum, prevalence = options[int(rng.integers(len(options)))]
    else:
        cut, prevalence = choose_cut(_column(table, "age"), "above", 0.06)
        stratum = ["age", ">=", cut]
    return {"stratum": stratum, "treatment": int(rng.integers(2)), "prevalence": prevalence}


def _forced_nuisance_columns(cls: str, generator: str, table: pd.DataFrame,
                             rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Extra class-specific confounders/prognostic columns (SES & informative presence)."""
    t_force: list[str] = []
    y_force: list[str] = []
    if cls in ("E1", "E2"):
        # SES barriers confound T and Y0. A note/lab cadence column (a descendant of latent burden
        # and the documented SES barrier score) always enters T and, in 70% of draws, Y0; otherwise
        # it is a treatment-only cause.
        ses_opts = [c for c in ("ses_barrier_score", "insurance_tier", "transport_barrier",
                                "financial_distress", "outside_fragmented_care") if c in table.columns]
        if ses_opts:
            k_ses = min(len(ses_opts), int(rng.integers(2, 4)))
            picks = [ses_opts[i] for i in rng.choice(len(ses_opts), size=k_ses, replace=False)]
            t_force.extend(picks)
            y_force.extend(picks)
        cadence_opts = [c for c in ("note_count_180", "note_burst_14d", "lab_cadence_ratio")
                         if c in table.columns]
        if cadence_opts:
            c_col = str(rng.choice(cadence_opts))
            t_force.append(c_col)
            if rng.random() < 0.7:
                y_force.append(c_col)
    elif cls == "P1_burst":
        opts = [c for c in ("lab_burst_14d", "lab_cadence_ratio") if c in table.columns]
        if opts:
            col = str(rng.choice(opts))
            role = str(rng.choice(["confounder", "prognostic", "instrument"], p=[0.55, 0.25, 0.20]))
            if role in ("confounder", "instrument"):
                t_force.append(col)
            if role in ("confounder", "prognostic"):
                y_force.append(col)
    elif cls == "P2_dropout":
        opts = [c for c in ("pro_dropoff_60d", "pro_completion_rate", "has_pro_modality") if c in table.columns]
        if opts:
            col = str(rng.choice(opts))
            role = str(rng.choice(["confounder", "prognostic", "instrument"], p=[0.55, 0.25, 0.20]))
            if role in ("confounder", "instrument"):
                t_force.append(col)
            if role in ("confounder", "prognostic"):
                y_force.append(col)
    elif cls == "P2_pro_only":
        opts = [c for c in ("pro_dropoff_60d", "pro_burst_14d", "pro_count_180", "has_pro_modality")
                if c in table.columns]
        if opts:
            col = str(rng.choice(opts))
            t_force.append(col)
            if rng.random() < 0.75:
                y_force.append(col)
    elif cls == "P3_cross":
        opts = ([c for c in ("cross_modal_burst_7d", "lab_burst_14d", "note_burst_14d") if c in table.columns]
                if generator in ("longitudinal", "longitudinal_no_pros")
                else [c for c in ("note_burst_14d", "note_count_180") if c in table.columns])
        if opts:
            col = str(rng.choice(opts))
            t_force.append(col)
            if rng.random() < 0.75:
                y_force.append(col)
    return t_force, y_force


def build_draw(
    table: pd.DataFrame,
    context: ContextSpec,
    *,
    dgp: str,
    mechanism: str,
    cell: str,
    regime: str,
    generator: str,
    rng: np.random.Generator,
    outcome_type: str = "binary",
    rmst_design: dict | None = None,
    continuous_design: dict | None = None,
) -> Draw:
    """Fit one draw to a corpus table (spec section 4, 2026-12-09).

    With ``outcome_type == "binary"`` (the default), the sampling sequence and
    fitted draw are bit-for-bit identical to the frozen v1 benchmark. With
    ``"continuous"`` or ``"survival"`` (single-absorbing-event Cox PH), the
    outcome link and effect scale are calibrated on the corresponding target
    scale using a separate RNG step only when non-binary.
    """
    if outcome_type not in ("binary", "continuous", "survival", "rmst"):
        raise ValueError(f"unsupported outcome_type {outcome_type!r}")

    cls = resolve_class(mechanism, cell, rng)
    modifier = build_modifier(cls, table, context, rng, generator)
    if cls == "S3" and regime in {"benefit", "harm"}:
        # The rare stratum reverses the effect: benefit outside and harm inside, or the reverse.
        regime = "crossover" if regime == "benefit" else "reverse_crossover"
    if outcome_type == "continuous":
        link = "identity"
    elif outcome_type == "rmst":
        link = "rmst"
    elif outcome_type == "survival":
        link = "cox"
    else:
        link = "cloglog" if cls == "V5" else "logit"

    candidates = []
    for name in candidate_columns(context, generator=generator):
        if name in table.columns and make_term(table, context, name, 1.0) is not None:
            candidates.append(name)
    t_force, y_force = _forced_nuisance_columns(cls, generator, table, rng)
    t_force = [c for c in dict.fromkeys(t_force) if make_term(table, context, c, 1.0) is not None]
    y_force = [c for c in dict.fromkeys(y_force) if make_term(table, context, c, 1.0) is not None]

    rem = [c for c in candidates if c not in set(t_force) | set(y_force)]
    order = [rem[i] for i in rng.permutation(len(rem))]
    k_t_extra = max(1, int(rng.integers(3, 6)) - len(t_force))
    k_p_extra = max(1, int(rng.integers(2, 5)) - len(set(y_force) - set(t_force)))
    base_conf = order[:k_t_extra]
    base_prog = order[k_t_extra : k_t_extra + k_p_extra]
    confounders = list(dict.fromkeys([*t_force, *base_conf]))
    # Forced treatment columns that are not also forced outcome columns are treatment-only
    # causes (instrument roles) and stay out of the outcome equation.
    y_set = set(y_force)
    outcome_names = list(dict.fromkeys([*(c for c in t_force if c in y_set), *y_force, *base_conf, *base_prog]))

    beta = _signed(rng, TREATMENT_COEF, len(confounders))
    gamma = _signed(rng, OUTCOME_COEF, len(outcome_names))
    targets = {
        "treat_rate": float(rng.uniform(*TREAT_RATE)),
        "control_risk": float(rng.uniform(*CONTROL_RISK)),
        "ite_sd": float(rng.uniform(*ITE_SD)) if regime != "null" else 0.0,
    }
    ratio = {"benefit": rng.uniform(0.2, 1.0), "harm": rng.uniform(0.0, 0.6),
             "crossover": rng.uniform(0.2, 0.8), "reverse_crossover": rng.uniform(0.2, 0.8),
             "null": 0.0}[regime]
    positivity = _positivity(table, rng) if cell == "secondary_positivity" else None

    is_presence_or_ses = cls in ("E1", "E2", "P1_burst", "P2_dropout", "P2_pro_only", "P3_cross")
    nl_prob = 0.65 if is_presence_or_ses else 0.35

    def build_terms(names: list[str], coefs: np.ndarray) -> list[Term]:
        out_t = []
        for n, c in zip(names, coefs):
            shape, knot = _sample_shape(rng, nl_prob=nl_prob)
            t = make_term(table, context, n, float(c), shape=shape, knot=knot)
            if t is not None:
                out_t.append(t)
        return out_t

    t_terms = build_terms(confounders, beta)
    y_terms = build_terms(outcome_names, gamma)

    # Add pairwise nonlinear/clinical interactions in T and Y0 (always >= 1 on SES/presence classes).
    t_inter: list[InteractionTerm] = []
    y_inter: list[InteractionTerm] = []
    if len(t_terms) >= 2 and (is_presence_or_ses or rng.random() < 0.65):
        n_it = int(rng.integers(1, min(3, len(t_terms)) + 1))
        for _ in range(n_it):
            idx_a, idx_b = rng.choice(len(t_terms), size=2, replace=False)
            it = make_interaction(table, context, t_terms[int(idx_a)], t_terms[int(idx_b)],
                                  float(_signed(rng, INTERACTION_COEF, 1)[0]))
            if it is not None:
                t_inter.append(it)
    if len(y_terms) >= 2 and (is_presence_or_ses or rng.random() < 0.70):
        n_iy = int(rng.integers(1, min(4, len(y_terms)) + 1))
        for _ in range(n_iy):
            idx_a, idx_b = rng.choice(len(y_terms), size=2, replace=False)
            it = make_interaction(table, context, y_terms[int(idx_a)], y_terms[int(idx_b)],
                                  float(_signed(rng, INTERACTION_COEF, 1)[0]))
            if it is not None:
                y_inter.append(it)

    draw = Draw(dgp=dgp, context=context.key, mechanism=cls, cell=cell, regime=regime, link=link,
                treatment_terms=t_terms, alpha=0.0,
                outcome_terms=y_terms, intercept=0.0,
                modifier=modifier, delta0=0.0, delta1=0.0,
                treatment_interactions=t_inter, outcome_interactions=y_inter,
                positivity=positivity, targets=targets, outcome_type=outcome_type)
    _solve_alpha(draw, table, targets["treat_rate"])

    if outcome_type == "continuous":
        # Calibrate continuous outcome on a realistic clinical scale (e.g. biomarker / lab / QoL units).
        outcome_scale = float(np.exp(rng.uniform(np.log(1.5), np.log(25.0))))
        control_mean = float(rng.choice([-10.0, 0.0, 5.0, 20.0, 50.0]) + rng.uniform(-2.0, 2.0))
        noise_sd = float(outcome_scale * rng.uniform(0.45, 1.15))
        raw_eta0 = draw.outcome_linear_predictor(table)
        eta_sd = float(np.std(raw_eta0))
        prog_scale = (0.75 * outcome_scale / eta_sd) if eta_sd > 1e-6 else 1.0
        for t_obj in draw.outcome_terms:
            t_obj.coef *= prog_scale
        for it_obj in draw.outcome_interactions:
            it_obj.coef *= prog_scale
        draw.intercept = control_mean - float(np.mean(draw.outcome_linear_predictor(table)))
        if regime == "null":
            draw.delta0 = 0.0
            draw.delta1 = 0.0
            _strengthen_null_confounding(
                draw,
                table,
                targets["treat_rate"],
                NULL_MIN_BIAS * outcome_scale,
                control_mean,
            )
            achieved_sd = 0.0
        else:
            target_sd = float(outcome_scale * rng.uniform(0.18, 0.50))
            g = modifier_value(table, context, modifier)
            g_sd = float(np.std(g))
            if g_sd > 1e-8:
                scale_eff = target_sd / g_sd
                draw.delta0, draw.delta1 = _deltas(regime, scale_eff, ratio)
                ate = float(np.mean(draw.tau(table)))
                max_ate = 0.85 * outcome_scale
                if abs(ate) > max_ate:
                    draw.delta0 -= ate - np.sign(ate) * max_ate
                achieved_sd = float(np.std(draw.tau(table)))
            else:
                achieved_sd = 0.0
        out = draw.evaluate(table)
        draw.targets = {"treat_rate": targets["treat_rate"], "control_mean": control_mean}
        draw.outcome_params = {"control_mean": control_mean, "noise_sd": noise_sd}
        sd0 = sd1 = noise_sd
        if continuous_design is not None:
            from causal_programs.continuous import NOISE, VARIANCE, noise_sd as conditional_sd

            noise, variance = continuous_design["noise"], continuous_design["variance"]
            if noise not in NOISE or variance not in VARIANCE:
                raise ValueError("Unknown continuous validation design")
            draw.outcome_params.update(noise=noise, variance=variance, unit=outcome_scale, version=1)
            score = (out["true_y0"] - control_mean) / outcome_scale
            sd0 = conditional_sd(draw.outcome_params, score, 0.)
            sd1 = conditional_sd(draw.outcome_params, score, 1.)
        # Marginal SD of factual outcomes before drawing treatment and noise.
        # Observed treatment depends on X, so use each patient's propensity.
        e, m0, m1 = out["true_prop"], out["true_y0"], out["true_y1"]
        mean = np.mean((1 - e) * m0 + e * m1)
        variance = (1 - e) * (sd0 ** 2 + (m0 - mean) ** 2) + e * (sd1 ** 2 + (m1 - mean) ** 2)
        y_total_sd = float(np.sqrt(np.mean(variance)))
        draw.outcome_params.update(population_outcome_sd=y_total_sd, outcome_scale=y_total_sd)
        draw.achieved = {
            "treat_rate": float(np.mean(out["true_prop"])),
            "control_mean": float(np.mean(out["true_y0"])),
            "outcome_scale": y_total_sd,
            "population_outcome_sd": y_total_sd,
            "noise_sd": noise_sd,
            "ite_sd": float(np.std(out["true_ite"])),
            "ate": float(np.mean(out["true_ite"])),
            "naive_bias": naive_bias(draw, table),
            "effect_ratio": float(ratio),
            "solved_ite_sd": float(achieved_sd),
        }
        return draw

    if outcome_type in ("survival", "rmst"):
        # Shared prognostic scores and log-hazard modifiers.
        raw_eta0 = draw.outcome_linear_predictor(table)
        eta_sd = float(np.std(raw_eta0))
        target_prog_sd = float(rng.uniform(0.45, 0.90))
        prog_scale = (target_prog_sd / eta_sd) if eta_sd > 1e-6 else 1.0
        for t_obj in draw.outcome_terms:
            t_obj.coef *= prog_scale
        for it_obj in draw.outcome_interactions:
            it_obj.coef *= prog_scale
        draw.intercept = -float(np.mean(draw.outcome_linear_predictor(table)))
        if regime == "null":
            draw.delta0 = 0.0
            draw.delta1 = 0.0
            achieved_sd = 0.0
        else:
            target_sd = float(rng.uniform(0.20, 0.55))
            g = modifier_value(table, context, modifier)
            g_sd = float(np.std(g))
            if g_sd > 1e-8:
                scale_eff = target_sd / g_sd
                draw.delta0, draw.delta1 = _deltas(regime, scale_eff, ratio)
                ate = float(np.mean(draw.tau(table)))
                if abs(ate) > 0.65:
                    draw.delta0 -= ate - np.sign(ate) * 0.65
                achieved_sd = float(np.std(draw.tau(table)))
            else:
                achieved_sd = 0.0
        if outcome_type == "rmst":
            from causal_programs.rmst import draw_parameters

            params = draw_parameters(rng, held_out=True, **(rmst_design or {}))
            effect = draw.tau(table)
            draw.outcome_params = {
                **params, "outcome_scale": params["horizon_days"],
                "effect_structure": ("zero" if not np.any(effect) else
                                     "homogeneous" if np.ptp(effect) < 1e-7 else "heterogeneous"),
            }
            # Held-out treatment effects come from the independent draw above.
            draw.outcome_params.pop("homogeneous_log_hr", None)
            if params["censoring"] == "covariate":
                draw.outcome_params["censor_covariate"] = "pro_fatigue" if generator == "pros_only" else "ecog"
            draw.targets = {"treat_rate": targets["treat_rate"], "horizon_days": params["horizon_days"]}
            if regime == "null":
                h = params["horizon_days"]
                m0 = draw.risks(table)[0]
                min_bias = min(NULL_MIN_BIAS * h, .15 * float(np.std(m0)),
                               .25 * max(0., h - float(np.mean(m0))))
                draw.targets["min_abs_naive_bias"] = min_bias
                _strengthen_null_confounding(draw, table, targets["treat_rate"], min_bias, 0.0)
            out = draw.evaluate(table)
            draw.achieved = {
                "treat_rate": float(np.mean(out["true_prop"])),
                "ite_sd": float(np.std(out["true_ite"])),
                "ate": float(np.mean(out["true_ite"])),
                "naive_bias": naive_bias(draw, table),
                "outcome_scale": params["horizon_days"],
                "propensity_clip_fraction": _propensity_clip_fraction(out["true_prop"], out["true_in_overlap"]),
            }
            return draw
        if regime == "null":
            _strengthen_null_confounding(
                draw,
                table,
                targets["treat_rate"],
                0.15,
                0.0,
            )
        draw.targets = {"treat_rate": targets["treat_rate"]}
        out = draw.evaluate(table)
        shape = float(rng.uniform(0.85, 1.75))
        target_event_rate = float(rng.uniform(0.40, 0.80))
        censor_dep = float(rng.uniform(0.0, 0.45))
        # Calibrate exponential censoring rate on a fixed probe grid so E[T_ev <= T_c] ~= target_event_rate.
        e_prob = out["true_prop"]
        eta_mix = np.where(e_prob >= 0.5, out["true_y1"], out["true_y0"])
        eta_shift = eta_mix - float(eta_mix.mean())
        cal_rng = np.random.default_rng(int(rng.integers(2**31 - 1)))
        u_ev_cal = np.clip(cal_rng.random(len(table)), 1e-12, 1.0 - 1e-12)
        t_ev_cal = ((-np.log(u_ev_cal)) / np.exp(np.clip(eta_mix, -8.0, 8.0))) ** (1.0 / shape)
        dep_mult = np.exp(np.clip(censor_dep * eta_shift, -4.0, 4.0))

        def _event_rate_gap(log_c: float) -> float:
            cr = float(np.exp(log_c)) * dep_mult
            # P(T_c >= t_ev_cal) = exp(-cr * t_ev_cal)
            return float(np.mean(np.exp(-cr * t_ev_cal))) - target_event_rate

        censor_rate = float(np.exp(_root(lambda lc: -_event_rate_gap(lc), lo=-12.0, hi=12.0)))
        draw.outcome_params = {
            "weibull_shape": shape,
            "base_scale": 1.0,
            "censor_rate": censor_rate,
            "censor_dependence": censor_dep,
            "target_event_rate": target_event_rate,
            "outcome_scale": 1.0,
        }
        draw.achieved = {
            "treat_rate": float(np.mean(out["true_prop"])),
            "target_event_rate": target_event_rate,
            "weibull_shape": shape,
            "outcome_scale": 1.0,
            "ite_sd": float(np.std(out["true_ite"])),
            "ate": float(np.mean(out["true_ite"])),
            "naive_bias": naive_bias(draw, table),
            "effect_ratio": float(ratio),
            "solved_ite_sd": float(achieved_sd),
        }
        return draw

    _solve_intercept(draw, table, targets["control_risk"])

    if regime == "null":
        bias = naive_bias(draw, table)
        if abs(bias) < NULL_MIN_BIAS:
            # Align shared confounder signs between treatment and outcome, then strengthen confounding.
            y_by_name = {t.name: t for t in draw.outcome_terms}
            shared = [(t_term, y_by_name[t_term.name]) for t_term in draw.treatment_terms if t_term.name in y_by_name]
            for t_term, y_term in shared:
                y_term.shape = t_term.shape
                y_term.knot = t_term.knot
                y_term.out_center = t_term.out_center
                y_term.out_scale = t_term.out_scale
                y_term.coef = abs(y_term.coef) * np.sign(t_term.coef)
            for _ in range(20):
                _solve_intercept(draw, table, targets["control_risk"])
                bias = naive_bias(draw, table)
                if abs(bias) >= NULL_MIN_BIAS:
                    break
                for t_term, y_term in shared:
                    t_term.coef *= 1.2
                    y_term.coef *= 1.2
                _solve_alpha(draw, table, targets["treat_rate"])
        achieved_sd = 0.0
    else:
        target_sd = targets["ite_sd"]
        achieved_sd = _solve_effect(draw, table, regime, ratio, target_sd)
        for _ in range(30):
            ate = float(np.mean(np.subtract(*draw.risks(table)[::-1])))
            if abs(ate) <= MAX_ABS_ATE:
                break
            if regime in {"benefit", "harm"} and ratio > 0.02:
                ratio *= 0.7
            elif regime in {"crossover", "reverse_crossover"}:
                too_negative = ate < 0
                lower = regime == "crossover"
                ratio = ratio * 0.8 if too_negative == lower else 1.0 - (1.0 - ratio) * 0.8
            else:
                target_sd *= 0.85
            achieved_sd = _solve_effect(draw, table, regime, ratio, target_sd)

    out = draw.evaluate(table)
    draw.achieved = {
        "treat_rate": float(np.mean(out["true_prop"])),
        "control_risk": float(np.mean(out["true_y0"])),
        "ite_sd": float(np.std(out["true_ite"])),
        "ate": float(np.mean(out["true_ite"])),
        "naive_bias": naive_bias(draw, table),
        "effect_ratio": float(ratio),
        "solved_ite_sd": float(achieved_sd),
    }
    return draw


def corpus_regimes(n_draws: int, rng: np.random.Generator) -> list[str]:
    """Regimes cycle benefit, harm, crossover, null from a random offset."""

    regimes = ("benefit", "harm", "crossover", "null")
    offset = int(rng.integers(len(regimes)))
    return [regimes[(offset + i) % len(regimes)] for i in range(n_draws)]
