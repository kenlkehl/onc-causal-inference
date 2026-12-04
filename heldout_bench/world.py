"""Raw-unit patient simulator (spec section 3).

Every patient gets three latent factors (frailty ``F``, disease burden ``B``,
renal reserve ``R``), demographics, dated labs and ECOG assessments at 3–6
pre-index visits, comorbidities, eight frailty deficits, three partially
documented (MNAR) variables, and the context's disease features. Values are
rounded to their written precision when sampled, so every mechanism is a
function of exactly what the notes can state. Derived quantities (creatinine
clearance, frailty index, Calvert term, bands) exist only in the table, never
in text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from heldout_bench.contexts import ContextSpec, FeatureSpec


@dataclass(frozen=True)
class LabSpec:
    unit: str
    decimals: int
    terms: tuple[str, ...]
    component: str


LABS: dict[str, LabSpec] = {
    "creatinine": LabSpec("mg/dL", 2, ("creatinine", "creat", "cr", "scr"), "creatinine"),
    "albumin": LabSpec("g/dL", 1, ("albumin", "alb"), "albumin"),
    "hemoglobin": LabSpec("g/dL", 1, ("hemoglobin", "haemoglobin", "hgb", "hb"), "hemoglobin"),
    "platelets": LabSpec("k/uL", 0, ("platelet", "platelets", "plt", "plts"), "platelets"),
    "anc": LabSpec("k/uL", 1, ("anc", "absolute neutrophil", "neutrophil", "neutrophils"), "neutrophils_abs"),
    "ldh": LabSpec("U/L", 0, ("ldh", "lactate dehydrogenase"), "ldh"),
    "bilirubin": LabSpec("mg/dL", 1, ("bilirubin", "bili", "tbili"), "bilirubin"),
    "alt": LabSpec("U/L", 0, ("alt", "sgpt", "alanine aminotransferase"), "alt"),
}
BILIRUBIN_ULN = 1.2
LDH_ULN = 250.0


@dataclass(frozen=True)
class BinaryItem:
    """A finding written as present or explicitly absent."""

    name: str
    terms: tuple[str, ...]
    present_text: str
    absent_text: str
    present_patterns: tuple[str, ...] = ()
    absent_patterns: tuple[str, ...] = ()


COMORBIDITIES: tuple[BinaryItem, ...] = (
    BinaryItem("diabetes", ("diabetes", "dm", "t2dm"), "type 2 diabetes mellitus", "no diabetes"),
    BinaryItem("heart_failure", ("heart failure", "chf", "hf", "hfref", "hfpef"), "heart failure",
               "no heart failure"),
    BinaryItem("copd", ("copd", "chronic obstructive"), "COPD", "no COPD"),
    BinaryItem("ckd", ("chronic kidney disease", "ckd"), "chronic kidney disease",
               "no chronic kidney disease"),
    BinaryItem("prior_mi", ("myocardial infarction", "mi", "heart attack", "nstemi", "stemi"),
               "prior myocardial infarction", "no prior myocardial infarction"),
    BinaryItem("hearing_loss", ("hearing loss", "hearing impairment", "hard of hearing", "hoh", "hearing aid"),
               "bilateral hearing loss, uses hearing aids", "no hearing loss",
               absent_patterns=(r"hearing (?:is )?(?:intact|normal|grossly intact)",)),
)
DEFICITS: tuple[BinaryItem, ...] = (
    BinaryItem("falls", ("fall", "falls"), "two falls in the past six months",
               "no falls in the past six months"),
    BinaryItem("weight_loss", ("weight loss", "wt loss", "lost weight"),
               "unintentional weight loss of more than 5% over six months",
               "no unintentional weight loss of more than 5% over six months"),
    BinaryItem("adl_help", ("activities of daily living", "adls", "adl", "bathing", "dressing"),
               "needs help with bathing and dressing",
               "does not need help with activities of daily living",
               present_patterns=(r"(?:needs|requires) (?:help|assistance)",),
               absent_patterns=(r"independent (?:in|with|for) (?:all )?(?:adls|activities of daily living|basic adls)",)),
    BinaryItem("cognitive", ("cognitive", "memory", "dementia"),
               "mild cognitive impairment reported by family", "no cognitive impairment",
               absent_patterns=(r"(?:alert and oriented|a&o ?x ?[34]|cognition (?:is )?intact)",)),
    BinaryItem("incontinence", ("incontinence", "incontinent"), "urinary incontinence",
               "no urinary incontinence", absent_patterns=(r"\bcontinent\b",)),
    BinaryItem("slow_gait", ("gait", "cane", "walker"), "slow gait, walks with a cane",
               "normal gait without an assistive device",
               present_patterns=(r"slow(?:ed)? gait", r"(?:uses|with) a (?:cane|walker)", r"gait (?:is )?slow"),
               absent_patterns=(r"normal gait", r"gait (?:is )?(?:normal|steady)",
                                r"without (?:an )?assistive device")),
    BinaryItem("limited_support", ("lives alone", "live alone"), "lives alone with limited social support",
               "lives with family who provide daily support",
               present_patterns=(r"lives alone", r"limited (?:social |family |home )?support"),
               absent_patterns=(r"lives with (?:(?:his|her|their|a|an|the) )?(?:wife|husband|spouse|partner|family|"
                                r"daughter|son|children|relatives|sister|brother|niece|nephew)",
                                r"(?:good|strong|adequate) (?:social |family |home )?support",
                                r"support (?:is )?(?:good|strong|adequate)")),
)
#: Deficits beyond the binaries: polypharmacy is ``medication_count >= 5``.
DEFICIT_COLUMNS = tuple(d.name for d in DEFICITS) + ("polypharmacy",)
MNAR_VARIABLES = ("pack_years", "alcohol_per_week", "weight_loss_pct")


@dataclass
class World:
    """One corpus's patients: a covariate table plus dated histories."""

    context: ContextSpec
    table: pd.DataFrame
    histories: list[dict[str, Any]]


def _rounded(values: np.ndarray, decimals: int) -> np.ndarray:
    return np.round(values, decimals)


def _sample_feature(spec: FeatureSpec, n: int, burden: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if spec.kind == "categorical":
        probs = np.asarray(spec.probs, dtype=float)
        probs = probs / probs.sum()
        if spec.burden_shift:
            cuts = norm.ppf(np.cumsum(probs)[:-1])
            latent = spec.burden_shift * burden + np.sqrt(1 - spec.burden_shift**2) * rng.normal(size=n)
            index = np.searchsorted(cuts, latent)
        else:
            index = rng.choice(len(probs), size=n, p=probs)
        return np.asarray(spec.levels, dtype=object)[index]
    if spec.kind == "binary":
        return rng.random(n) < spec.prob
    if spec.kind == "numeric":
        if spec.log_normal:
            values = np.exp(np.log(spec.mean) + 0.3 * burden * spec.sd + spec.sd * rng.normal(size=n))
        else:
            values = spec.mean + 0.5 * burden + spec.sd * rng.normal(size=n)
        return _rounded(np.clip(values, spec.lo, spec.hi), spec.decimals)
    raise ValueError(f"unknown feature kind {spec.kind!r}")


def creatinine_clearance(age, weight, scr, male) -> np.ndarray:
    """Cockcroft–Gault creatinine clearance (mL/min)."""

    age = np.asarray(age, dtype=float)
    crcl = (140.0 - age) * np.asarray(weight, dtype=float) / (72.0 * np.asarray(scr, dtype=float))
    return np.where(np.asarray(male, dtype=bool), crcl, 0.85 * crcl)


def _visit_days(rng: np.random.Generator) -> list[int]:
    n = int(rng.choice([3, 4, 5, 6], p=[0.25, 0.35, 0.25, 0.15]))
    last = -int(rng.integers(1, 11))
    earlier = rng.choice(np.arange(-120, last - 2), size=n - 1, replace=False)
    return sorted(int(d) for d in earlier) + [last]


def _measurement_visits(n_visits: int, rng: np.random.Generator) -> list[int]:
    m = int(min(n_visits, rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25])))
    last = n_visits - 1 if rng.random() < 0.7 else n_visits - 2
    others = rng.choice(np.arange(last), size=min(m - 1, last), replace=False) if last > 0 else []
    return sorted(int(v) for v in others) + [int(last)]


def sample_world(context: ContextSpec, n: int, rng: np.random.Generator, *, with_visits: bool = True) -> World:
    """Sample ``n`` patients of a context (visits and histories when ``with_visits``)."""

    cov = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 1.0]])
    F, B, R = rng.multivariate_normal(np.zeros(3), cov, size=n).T
    male = rng.random(n) < context.male_fraction
    age = np.clip(np.round(rng.normal(context.age_mean + 1.5 * F, context.age_sd)), context.age_lo,
                  context.age_hi)
    height = np.round(np.where(male, rng.normal(176, 7, n), rng.normal(163, 6.5, n)))
    bmi = np.clip(rng.normal(26.5 - 1.1 * B - 0.8 * F, 4.0), 16, 45)
    weight = _rounded(bmi * (height / 100.0) ** 2, 1)

    table: dict[str, Any] = {
        "patient_index": np.arange(n),
        "latent_frailty": F,
        "latent_burden": B,
        "latent_renal": R,
        "age": age.astype(int),
        "male": male,
        "height_cm": height.astype(int),
        "weight_kg": weight,
    }

    # Lab baselines (the value at the latest measurement before rounding noise).
    shift_t = context.thrombocytopenia_shift
    shift_n = context.neutropenia_shift
    cholestatic = rng.random(n) < (0.035 + 0.02 * (B > 1.0))
    low_plt = rng.random(n) < 0.03
    baselines = {
        "creatinine": np.exp(np.log(np.where(male, 0.93, 0.74)) + 0.010 * (age - 60) - 0.22 * R
                             + rng.normal(0, 0.10, n)),
        "albumin": 4.0 - 0.28 * F - 0.22 * B + rng.normal(0, 0.22, n),
        "hemoglobin": np.where(male, 14.0, 12.8) - 0.6 * B - 0.35 * F - 1.5 * shift_t + rng.normal(0, 0.8, n),
        "platelets": np.exp(np.log(245) - 1.4 * shift_t - 0.10 * B
                            + rng.normal(0, 0.30 + 0.25 * shift_t, n)) * np.where(low_plt, rng.uniform(0.1, 0.35, n), 1.0),
        "anc": np.exp(np.log(4.0) - 1.0 * shift_n + 0.10 * B + rng.normal(0, 0.35 + 0.4 * shift_n, n)),
        "ldh": np.exp(np.log(205) + 0.35 * B + rng.normal(0, 0.20, n)),
        "bilirubin": np.exp(np.log(0.6) + 0.2 * B + rng.normal(0, 0.42, n))
        * np.where(cholestatic, rng.uniform(3.5, 8.0, n), 1.0),
        "alt": np.exp(np.log(24) + rng.normal(0, 0.40, n)),
    }
    noise = {"creatinine": ("mult", 0.07), "albumin": ("add", 0.25), "hemoglobin": ("add", 0.5),
             "platelets": ("mult", 0.12), "anc": ("mult", 0.15), "ldh": ("mult", 0.08),
             "bilirubin": ("mult", 0.12), "alt": ("mult", 0.15)}
    clips = {"creatinine": (0.4, 6.0), "albumin": (1.8, 5.2), "hemoglobin": (6.5, 17.5),
             "platelets": (5, 900), "anc": (0.1, 25), "ldh": (90, 3000), "bilirubin": (0.1, 15),
             "alt": (5, 400)}

    ecog_latent = 0.7 + 0.75 * F + 0.35 * B + rng.normal(0, 0.45, n)
    histories: list[dict[str, Any]] = []
    latest = {lab: np.empty(n) for lab in LABS}
    ecog_latest = np.empty(n, dtype=int)
    if not with_visits:
        # Same distribution of latest values as the dated path, without histories.
        for lab, spec in LABS.items():
            kind, scale = noise[lab]
            base = baselines[lab]
            value = base * np.exp(rng.normal(0, scale, n)) if kind == "mult" else base + rng.normal(0, scale, n)
            latest[lab] = np.round(np.clip(value, *clips[lab]), spec.decimals)
        ecog_latest = np.clip(np.round(ecog_latent), 0, 4).astype(int)
    for i in range(n if with_visits else 0):
        record: dict[str, Any] = {"labs": {}, "ecog": []}
        visits = _visit_days(rng)
        record["visits"] = visits
        for lab, spec in LABS.items():
            idx = _measurement_visits(len(visits), rng)
            series = []
            for k, v in enumerate(idx):
                kind, scale = noise[lab]
                base = baselines[lab][i]
                value = base * np.exp(rng.normal(0, scale)) if kind == "mult" else base + rng.normal(0, scale)
                if k < len(idx) - 1 and lab == "albumin":
                    value += 0.15 * max(B[i], 0.0)
                value = float(np.round(np.clip(value, *clips[lab]), spec.decimals))
                series.append((int(v), int(visits[v]), value))
            record["labs"][lab] = series
            latest[lab][i] = series[-1][2]
        idx = _measurement_visits(len(visits), rng)
        series = []
        for k, v in enumerate(idx):
            drift = 0.35 * (len(idx) - 1 - k)
            value = int(np.clip(np.round(ecog_latent[i] - drift + rng.normal(0, 0.4 if k < len(idx) - 1 else 0)), 0, 4))
            series.append((int(v), int(visits[v]), value))
        record["ecog"] = series
        ecog_latest[i] = series[-1][2]
        histories.append(record)

    for lab in LABS:
        table[lab] = latest[lab]
    table["ecog"] = ecog_latest

    # Partially documented (MNAR) variables.
    smoker = rng.random(n) < 0.65
    pack_years = np.where(smoker, np.round(rng.gamma(2.0, 15.0, n)), 0).astype(int)
    pack_years = np.where(smoker & (pack_years == 0), 1, pack_years)
    alcohol = np.where(rng.random(n) < 0.6, np.round(np.exp(np.log(5) + rng.normal(0, 0.8, n))), 0).astype(int)
    weight_loss_pct = _rounded(np.clip(rng.normal(2.0 + 2.0 * B + 1.5 * F, 3.0), 0, 30), 1)
    table["pack_years"] = pack_years
    table["alcohol_per_week"] = alcohol
    table["weight_loss_pct"] = weight_loss_pct
    table["doc_pack_years"] = rng.random(n) < np.where(pack_years >= 20, 0.95, 0.45)
    table["doc_alcohol_per_week"] = rng.random(n) < np.where(alcohol >= 14, 0.90, 0.40)
    table["doc_weight_loss_pct"] = rng.random(n) < np.where(weight_loss_pct >= 10, 0.90, 0.35)

    # Comorbidities (always documented as present or absent).
    def bern(logit):
        return rng.random(n) < 1.0 / (1.0 + np.exp(-logit))

    crcl_now = creatinine_clearance(age, weight, table["creatinine"], male)
    table["diabetes"] = bern(-1.6 + 0.02 * (age - 60) + 0.25 * F)
    table["heart_failure"] = bern(-2.7 + 0.03 * (age - 60) + 0.4 * F)
    table["copd"] = bern(-2.4 + 0.03 * pack_years)
    table["ckd"] = bern(-2.5 + 0.06 * np.clip(60 - crcl_now, 0, None))
    table["prior_mi"] = bern(-2.7 + 0.03 * (age - 60))
    table["hearing_loss"] = bern(-2.1 + 0.05 * (age - 60))
    table["neuropathy_grade"] = np.searchsorted(norm.ppf([0.75, 0.90, 0.98]),
                                                0.3 * F + np.sqrt(0.91) * rng.normal(size=n))
    table["medication_count"] = rng.poisson(np.exp(np.log(3.2) + 0.3 * F + 0.012 * (age - 60)))

    # Frailty deficits (always documented as present or absent).
    deficit_intercepts = {"falls": -1.6, "adl_help": -1.8, "cognitive": -2.0,
                          "incontinence": -1.9, "slow_gait": -1.4, "limited_support": -1.2}
    for name, a in deficit_intercepts.items():
        table[name] = bern(a + 1.2 * F)
    table["weight_loss"] = weight_loss_pct > 5.0
    table["polypharmacy"] = table["medication_count"] >= 5

    for spec in context.features:
        table[spec.name] = _sample_feature(spec, n, B, rng)

    frame = pd.DataFrame(table)
    add_derived(frame)
    return World(context=context, table=frame, histories=histories)


def add_derived(frame: pd.DataFrame) -> None:
    """Oracle-only derived quantities (never written in notes)."""

    frame["crcl"] = creatinine_clearance(frame["age"], frame["weight_kg"], frame["creatinine"], frame["male"])
    frame["frailty_count"] = frame[list(DEFICIT_COLUMNS)].astype(int).sum(axis=1)
    frame["frailty_index"] = frame["frailty_count"] / len(DEFICIT_COLUMNS)
    frame["calvert_term"] = np.minimum(frame["crcl"], 125.0) + 25.0
    frame["bilirubin_band"] = np.select(
        [frame["bilirubin"] > 3 * BILIRUBIN_ULN, frame["bilirubin"] > 1.5 * BILIRUBIN_ULN], [2, 1], 0
    )
    frame["platelet_band"] = np.select([frame["platelets"] < 50, frame["platelets"] < 100], [2, 1], 0)
    frame["ecog_band"] = np.select([frame["ecog"] >= 3, frame["ecog"] == 2], [2, 1], 0)
    frame["log_ldh_ratio"] = np.log(frame["ldh"] / LDH_ULN)


def ordinal_code(frame: pd.DataFrame, context: ContextSpec, name: str) -> np.ndarray:
    """Numeric coding of a context feature (level index, 0/1, or the value)."""

    spec = context.feature(name)
    if spec.kind == "categorical":
        lookup = {level: i for i, level in enumerate(spec.levels)}
        return frame[name].map(lookup).to_numpy(dtype=float)
    return frame[name].to_numpy(dtype=float)


def documented_view(frame: pd.DataFrame, context: ContextSpec) -> pd.DataFrame:
    """What the notes can state about each patient (for the identified-ITE projection)."""

    cols: dict[str, Any] = {}
    for name in ("age", "male", "weight_kg", "height_cm", "ecog", "medication_count",
                 "neuropathy_grade", *LABS, *(c.name for c in COMORBIDITIES),
                 *(d.name for d in DEFICITS)):
        cols[name] = frame[name].to_numpy(dtype=float)
    for name in MNAR_VARIABLES:
        documented = frame[f"doc_{name}"].to_numpy(dtype=bool)
        cols[name] = np.where(documented, frame[name].to_numpy(dtype=float), np.nan)
        cols[f"documented_{name}"] = documented.astype(float)
    for spec in context.features:
        cols[spec.name] = ordinal_code(frame, context, spec.name)
    return pd.DataFrame(cols)
