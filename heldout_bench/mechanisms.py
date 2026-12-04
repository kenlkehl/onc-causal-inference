"""Treatment and outcome mechanisms (spec section 4).

A :class:`Draw` fixes one mechanism over a corpus: standardized treatment and
outcome terms (their centers and scales come from the corpus and are stored,
so the same draw can be applied to any table of the same context, such as the
simulated tables of ``projection.py``), a modifier function ``g``, the effect
``tau = delta0 + delta1 * g`` on the link scale, and the intercepts found by
root-finding. ``Draw.evaluate`` gives ``e``, ``mu0``, ``mu1`` for a table, and
``Draw.sample`` draws every patient's factual treatment and outcome.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from heldout_bench.contexts import CONTEXTS, ContextSpec
from heldout_bench.world import COMORBIDITIES, DEFICITS, LABS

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

LOG_COLUMNS = frozenset({"creatinine", "platelets", "anc", "ldh", "bilirubin", "alt",
                         "marrow_blasts", "ki67", "tumor_size_cm"})
CORE_NUMERIC = ("age", "weight_kg", "ecog", "medication_count", "neuropathy_grade", *LABS)
CORE_BINARY = ("male", *(c.name for c in COMORBIDITIES), *(d.name for d in DEFICITS), "polypharmacy")
MNAR_BY_GENERATOR = {
    "notes_only": ("pack_years", "alcohol_per_week", "weight_loss_pct"),
    "longitudinal": ("pack_years", "alcohol_per_week"),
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
# Terms and modifiers
# --------------------------------------------------------------------------


@dataclass
class Term:
    """``coef * (transform(column) - center) / scale``."""

    name: str
    transform: str  # identity | log | level
    center: float
    scale: float
    coef: float

    def raw(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        if self.transform == "level":
            spec = context.feature(self.name)
            lookup = {level: i for i, level in enumerate(spec.levels)}
            return table[self.name].map(lookup).to_numpy(dtype=float)
        values = table[self.name].to_numpy(dtype=float)
        if self.transform == "log":
            return np.log(np.maximum(values, 1e-3))
        return values

    def value(self, table: pd.DataFrame, context: ContextSpec) -> np.ndarray:
        return self.coef * (self.raw(table, context) - self.center) / self.scale


def _transform_for(name: str, context: ContextSpec) -> str:
    if any(spec.name == name and spec.kind == "categorical" for spec in context.features):
        return "level"
    return "log" if name in LOG_COLUMNS else "identity"


def make_term(table: pd.DataFrame, context: ContextSpec, name: str, coef: float) -> Term | None:
    term = Term(name, _transform_for(name, context), 0.0, 1.0, coef)
    raw = term.raw(table, context)
    scale = float(np.nanstd(raw))
    if not np.isfinite(scale) or scale < 1e-9:
        return None
    term.center = float(np.nanmean(raw))
    term.scale = scale
    return term


def candidate_columns(context: ContextSpec) -> list[str]:
    """Variables written for every patient (confounder and prognostic candidates)."""

    return [*CORE_NUMERIC, *CORE_BINARY, *(spec.name for spec in context.features)]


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
            total += sign * (_column(table, name) - center) / scale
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


def modifier_value(table: pd.DataFrame, context: ContextSpec, spec: dict[str, Any]) -> np.ndarray:
    x = modifier_source(table, context, spec)
    form = spec["form"]
    if form == "identity":
        return x
    if form == "threshold":
        op = "<=" if spec["direction"] == "below" else ">="
        return _compare(x, op, spec["cut"]).astype(float)
    if form == "scaled":
        lo, hi = spec["lo"], spec["hi"]
        g = (x - lo) / (hi - lo)
        g = 1.0 - g if spec["direction"] == "descending" else g
        return np.where(np.isfinite(g), g, 0.0)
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
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        raise MechanismError("no finite values to scale")
    lo, hi = (float(v) for v in np.percentile(finite, [5, 95]))
    if hi - lo < 1e-9:
        lo, hi = float(finite.min()), float(finite.max())
    if hi - lo < 1e-9:
        raise MechanismError(f"modifier source {source_spec['source']!r} is constant")
    return {**source_spec, "form": "scaled", "direction": direction, "lo": lo, "hi": hi}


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
            scale = float(np.nanstd(values)) or 1.0
            components.append([name, float(np.nanmean(values)), scale, sign])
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
        # Among random 2-4 criterion subsets, the one whose eligible share is nearest the target.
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
    positivity: dict[str, Any] | None = None
    targets: dict[str, float] = field(default_factory=dict)
    achieved: dict[str, float] = field(default_factory=dict)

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
        e = np.clip(expit(lin), *PROPENSITY_CLIP)
        if self.positivity is not None:
            e = np.where(self.positivity_mask(table), float(self.positivity["treatment"]), e)
        return e

    def tau(self, table: pd.DataFrame) -> np.ndarray:
        g = modifier_value(table, self.context_spec, self.modifier)
        return self.delta0 + self.delta1 * g

    def risks(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        context = self.context_spec
        eta = self.intercept + sum((t.value(table, context) for t in self.outcome_terms), np.zeros(len(table)))
        tau = self.tau(table)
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
        risk = np.where(treatment == 1, out["true_y1"], out["true_y0"])
        outcome = (u_y < risk).astype(np.int8)
        return pd.DataFrame({**out, "treatment": treatment, "outcome": outcome})

    def to_json(self) -> dict[str, Any]:
        record = asdict(self)
        record["prevalence_class"] = self.modifier.get("prevalence_class")
        record["modifier_form"] = self.modifier.get("form")
        record["modifier_source"] = self.modifier.get("source")
        return record

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "Draw":
        data = {k: v for k, v in record.items()
                if k not in {"prevalence_class", "modifier_form", "modifier_source"}}
        data["treatment_terms"] = [Term(**t) for t in data["treatment_terms"]]
        data["outcome_terms"] = [Term(**t) for t in data["outcome_terms"]]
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

    grid = np.geomspace(0.01, 12.0, 60)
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
) -> Draw:
    """Fit one draw to a corpus table (spec section 4)."""

    cls = resolve_class(mechanism, cell, rng)
    modifier = build_modifier(cls, table, context, rng, generator)
    if cls == "S3" and regime in {"benefit", "harm"}:
        # The rare stratum reverses the effect: benefit outside and harm inside, or the reverse.
        regime = "crossover" if regime == "benefit" else "reverse_crossover"
    link = "cloglog" if cls == "V5" else "logit"

    candidates = []
    for name in candidate_columns(context):
        if name in table.columns and make_term(table, context, name, 1.0) is not None:
            candidates.append(name)
    order = [candidates[i] for i in rng.permutation(len(candidates))]
    k_t = int(rng.integers(3, 6))
    k_p = int(rng.integers(2, 5))
    confounders, prognostic = order[:k_t], order[k_t:k_t + k_p]
    beta = _signed(rng, TREATMENT_COEF, k_t)
    gamma = _signed(rng, OUTCOME_COEF, k_t + k_p)
    targets = {
        "treat_rate": float(rng.uniform(*TREAT_RATE)),
        "control_risk": float(rng.uniform(*CONTROL_RISK)),
        "ite_sd": float(rng.uniform(*ITE_SD)) if regime != "null" else 0.0,
    }
    ratio = {"benefit": rng.uniform(0.2, 1.0), "harm": rng.uniform(0.0, 0.6),
             "crossover": rng.uniform(0.2, 0.8), "reverse_crossover": rng.uniform(0.2, 0.8),
             "null": 0.0}[regime]
    positivity = _positivity(table, rng) if cell == "secondary_positivity" else None

    def terms(names: list[str], coefs: np.ndarray) -> list[Term]:
        return [make_term(table, context, n, float(c)) for n, c in zip(names, coefs)]

    draw = Draw(dgp=dgp, context=context.key, mechanism=cls, cell=cell, regime=regime, link=link,
                treatment_terms=terms(confounders, beta), alpha=0.0,
                outcome_terms=terms(confounders + prognostic, gamma), intercept=0.0,
                modifier=modifier, delta0=0.0, delta1=0.0, positivity=positivity, targets=targets)
    _solve_alpha(draw, table, targets["treat_rate"])
    _solve_intercept(draw, table, targets["control_risk"])

    if regime == "null":
        bias = naive_bias(draw, table)
        if abs(bias) < NULL_MIN_BIAS:
            # Align outcome signs with treatment signs, then strengthen confounding.
            for t_term, y_term in zip(draw.treatment_terms, draw.outcome_terms[:k_t]):
                y_term.coef = abs(y_term.coef) * np.sign(t_term.coef)
            for _ in range(20):
                _solve_intercept(draw, table, targets["control_risk"])
                bias = naive_bias(draw, table)
                if abs(bias) >= NULL_MIN_BIAS:
                    break
                for t_term, y_term in zip(draw.treatment_terms, draw.outcome_terms[:k_t]):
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
                # Move the crossing point toward balance between the two signs.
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
