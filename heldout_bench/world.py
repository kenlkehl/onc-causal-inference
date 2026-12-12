"""Static patient traits (spec section 3, 2026-12-10).

Every patient gets four latent factors (frailty ``F``, disease burden ``B``,
renal reserve ``R``, healthcare access ``A``), demographics, the latest lab and
ECOG values that anchor the daily latent paths at index, comorbidities, eight
frailty deficits, four note-documented SES/access indicators, three partially
documented (MNAR) variables, and the context's disease features. Latent access
``A`` reaches the data only through the documented SES indicators. Values are
rounded to their written precision when sampled. The dated record (encounters,
labs, vitals, PROs, and one note per note-bearing encounter) is simulated in
``modalities.py``, which replaces the lab, ECOG, and weight columns with what the
record documents and computes the note-cadence features
(``NOTE_CADENCE_COLUMNS``) from the delivered notes. Derived
quantities (creatinine clearance, frailty index, SES barrier count, Calvert
term, bands) exist only in the table, never in text.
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
#: Physiological LDH floor (U/L): documented values approach it smoothly instead of piling up at a clip.
LDH_FLOOR = 100.0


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

INSURANCE_LEVELS: tuple[str, ...] = ("commercial", "medicare", "medicaid_uninsured")
#: Insurance tier from latent access ``A`` and age, with ``a = clip((age - 65) / 5, -4, 4)``:
#: Medicaid/uninsured with probability ``expit(-1.45 - 1.10 A - 0.08 a)``, otherwise Medicare with
#: probability ``expit(-0.30 + 0.90 a - 0.25 A)``, otherwise commercial.
INSURANCE_MEDICAID = (-1.45, -1.10, -0.08)  # intercept, A, age term
INSURANCE_MEDICARE = (-0.30, -0.25, 0.90)  # intercept, A, age term
INSURANCE_TEXT: dict[str, str] = {
    "commercial": "commercial health insurance",
    "medicare": "Medicare insurance",
    "medicaid_uninsured": "Medicaid or uninsured coverage",
}
INSURANCE_PATTERNS: dict[str, tuple[str, ...]] = {
    "commercial": (r"\bcommercial (?:health )?(?:insurance|plan|coverage)\b", r"\bprivately insured\b"),
    "medicare": (r"\bmedicare\b",),
    "medicaid_uninsured": (r"\bmedicaid\b", r"\buninsured\b", r"\bself[- ]pay\b"),
}

SES_BINARY: tuple[BinaryItem, ...] = (
    BinaryItem(
        "transport_barrier",
        ("transportation barrier", "transportation barriers", "transport barrier",
         "transport barriers", "transportation difficulty", "transportation difficulties",
         "transportation issues", "transportation challenges", "lack of transportation",
         "limited transportation", "unreliable transportation", "difficulty getting rides",
         "difficulty with transportation"),
        "has transportation barriers to clinic appointments",
        "no transportation barriers to clinic appointments",
        absent_patterns=(
            r"(?:reliable|adequate|stable|own|independent) transport(?:ation)?",
            r"(?:no|denies|without|free of)\s+(?:any\s+|known\s+|reported\s+)?transport(?:ation)? (?:barrier|issue|problem|difficult|challeng)",
        ),
    ),
    BinaryItem(
        "financial_distress",
        ("financial distress", "financial hardship", "financial strain",
         "financial burden", "financial barrier", "financial barriers",
         "financial concerns", "financial difficulty", "financial difficulties",
         "difficulty affording", "trouble affording", "unable to afford",
         "cost barrier", "cost barriers"),
        "reports financial distress and difficulty affording copays",
        "no financial distress or difficulty affording care",
        absent_patterns=(
            r"(?:denies|no|without|free of)\s+(?:any\s+|known\s+|reported\s+)?financial (?:distress|hardship|strain|burden|barrier|concern|difficult)",
            r"financially stable",
            r"(?:no|denies|without)\s+(?:any\s+)?(?:difficulty|trouble) affording",
        ),
    ),
    BinaryItem(
        "outside_fragmented_care",
        ("outside hospital", "outside facility", "outside facilities",
         "outside clinic", "outside clinics", "outside provider",
         "outside records", "fragmented care", "split care",
         "incomplete records", "incomplete outside records"),
        "receives fragmented care at an outside hospital with incomplete records",
        "receives all oncology care within this health system without outside hospital records",
        absent_patterns=(
            r"(?:all|entire|continuity of)\s+(?:oncology\s+|cancer\s+|medical\s+)?care\s+(?:is\s+)?(?:within|at|inside) this (?:health )?(?:system|center|institution)",
            r"(?:no|without|denies)\s+(?:any\s+)?outside (?:community )?(?:hospital|facility|facilities|clinic|records|care)",
        ),
    ),
)

#: Deficits beyond the binaries: polypharmacy is ``medication_count >= 5``.
DEFICIT_COLUMNS = tuple(d.name for d in DEFICITS) + ("polypharmacy",)
SES_COLUMNS = ("insurance_tier", *(s.name for s in SES_BINARY))
MNAR_VARIABLES = ("pack_years", "alcohol_per_week", "weight_loss_pct")
#: Six-month weight loss (percent of body weight) above which the weight-loss deficit is present.
WEIGHT_LOSS_THRESHOLD = 5.0


def weight_loss_pct_on(weight_loss_pct: float, day: int) -> float:
    """Percent of body weight lost over the 180 days before ``day`` (one decimal).

    The cachexia path (``modalities``) loses ``weight_loss_pct``, the six-month
    loss at the index, linearly over days -180..0 from a stable earlier weight,
    so the six-month loss on day ``d`` is that percentage times
    ``(d + 180) / 180`` (none before day -180). At the index it is
    ``weight_loss_pct`` itself, which the documented ``weight_loss`` reads.
    """

    return round(float(weight_loss_pct) * min(max((day + 180) / 180.0, 0.0), 1.0), 1)


def weight_loss_onset_day(weight_loss_pct: float) -> int | None:
    """First day the six-month loss exceeds ``WEIGHT_LOSS_THRESHOLD`` (None when it does not by the index)."""

    return next((day for day in range(-180, 1)
                 if weight_loss_pct_on(weight_loss_pct, day) > WEIGHT_LOSS_THRESHOLD), None)
#: Note-cadence columns every record with notes documents (``modalities.note_cadence`` and
#: ``modalities.contact_features``); missing in a trait table until the record is simulated.
NOTE_CADENCE_COLUMNS = (
    "note_count_180",
    "note_burst_14d",
    "phone_contact_count_180",
    "triage_call_count_90",
    "portal_message_count_180",
    "nursing_contact_count_180",
    "social_work_note_count_180",
    "days_since_triage_call",
)


@dataclass
class World:
    """One corpus's patients: the covariate table (records are added by ``modalities.py``)."""

    context: ContextSpec
    table: pd.DataFrame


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


def max_window_count(days: list[int] | list[float], window: float) -> int:
    """Maximum number of events falling within any inclusive ``window``-day span."""
    if not days:
        return 0
    sdays = sorted(float(d) for d in days)
    best = 0
    left = 0
    for right, d_r in enumerate(sdays):
        while d_r - sdays[left] > window:
            left += 1
        span = right - left + 1
        if span > best:
            best = span
    return best


def report_note_days(context: ContextSpec, first_day: int, rng: np.random.Generator) -> dict[str, int]:
    """Days of the context's pathology and imaging reports, before the first clinic note.

    The pathology report falls 5–21 days before ``first_day``; the imaging
    report falls after the pathology report and before ``first_day``, or 2–14
    days before ``first_day`` when the context has no pathology report. Only
    report types that carry a context feature are written.
    """

    kinds = {spec.note_type for spec in context.features}
    out: dict[str, int] = {}
    if "pathology" in kinds:
        out["pathology"] = int(first_day - int(rng.integers(5, 22)))
    if "imaging" in kinds:
        if "pathology" in out:
            out["imaging"] = int(rng.integers(out["pathology"] + 1, first_day))
        else:
            out["imaging"] = int(first_day - int(rng.integers(2, 15)))
    return out


def note_cadence(note_days: list[int] | list[float]) -> tuple[float, float]:
    """``(note_count_180, note_burst_14d)`` over the days of every delivered note.

    ``note_count_180`` is the number of notes dated on days ``-180..-1``;
    ``note_burst_14d`` is the largest number of notes whose days lie within 14
    days of each other (any window ``[d, d + 14]``, ``max_window_count``).
    """

    days = [float(d) for d in note_days]
    return float(sum(d >= -180 for d in days)), float(max_window_count(days, 14.0))


def _insurance_tier(access: np.ndarray, age: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Insurance tiers from latent access and age (``INSURANCE_MEDICAID``, ``INSURANCE_MEDICARE``)."""

    age_term = np.clip((np.asarray(age, dtype=float) - 65.0) / 5.0, -4.0, 4.0)
    p_medicaid = 1.0 / (1.0 + np.exp(-(INSURANCE_MEDICAID[0] + INSURANCE_MEDICAID[1] * access
                                       + INSURANCE_MEDICAID[2] * age_term)))
    p_medicare = 1.0 / (1.0 + np.exp(-(INSURANCE_MEDICARE[0] + INSURANCE_MEDICARE[1] * access
                                       + INSURANCE_MEDICARE[2] * age_term)))
    u = rng.random(len(age_term))
    index = np.where(u < p_medicaid, 2, np.where(u < p_medicaid + (1.0 - p_medicaid) * p_medicare, 1, 0))
    return np.asarray(INSURANCE_LEVELS, dtype=object)[index]


def sample_traits(context: ContextSpec, n: int, rng: np.random.Generator) -> World:
    """Sample the static traits of ``n`` patients of a context.

    Latest lab and ECOG values are sampled directly here and anchor the daily
    latent paths at index; the record simulation (``modalities.py``) replaces them
    with what each record documents and fills in the note-cadence columns,
    which stay missing here (``NOTE_CADENCE_COLUMNS``).
    """

    cov = np.array([
        [1.0,  0.3, 0.0, -0.2],
        [0.3,  1.0, 0.0, -0.2],
        [0.0,  0.0, 1.0,  0.0],
        [-0.2, -0.2, 0.0,  1.0],
    ])
    F, B, R, A = rng.multivariate_normal(np.zeros(4), cov, size=n).T
    male = rng.random(n) < context.male_fraction
    age = np.clip(np.round(rng.normal(context.age_mean + 1.5 * F, context.age_sd)), context.age_lo,
                  context.age_hi)
    height = np.round(np.where(male, rng.normal(176, 7, n), rng.normal(163, 6.5, n)))
    bmi = np.clip(rng.normal(26.5 - 1.1 * B - 0.8 * F, 4.0), 16, 45)
    weight = _rounded(bmi * (height / 100.0) ** 2, 1)

    def bern(logit):
        return rng.random(n) < 1.0 / (1.0 + np.exp(-logit))

    # Explicit note-documented SES & healthcare access barriers (driven by latent access A).
    # Insurance tier depends on -A and age (Medicare mostly from 65; Medicaid/uninsured with low
    # access, slightly more often when younger). Age is written in every record, so no
    # undocumented path is added.
    insurance_tier = _insurance_tier(A, age, rng)
    transport_barrier = bern(-1.35 - 1.10 * A + 0.25 * F)
    financial_distress = bern(-1.25 - 1.20 * A + 0.20 * B)
    outside_fragmented_care = bern(-1.20 - 1.00 * A)
    ses_score = (
        (insurance_tier == "medicaid_uninsured").astype(int)
        + transport_barrier.astype(int)
        + financial_distress.astype(int)
        + outside_fragmented_care.astype(int)
    )

    table: dict[str, Any] = {
        "patient_index": np.arange(n),
        "latent_frailty": F,
        "latent_burden": B,
        "latent_renal": R,
        "latent_access": A,
        "age": age.astype(int),
        "male": male,
        "height_cm": height.astype(int),
        "weight_kg": weight,
        "insurance_tier": insurance_tier,
        "transport_barrier": transport_barrier,
        "financial_distress": financial_distress,
        "outside_fragmented_care": outside_fragmented_care,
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
    latest = {}
    for lab, spec in LABS.items():
        kind, scale = noise[lab]
        base = baselines[lab]
        value = base * np.exp(rng.normal(0, scale, n)) if kind == "mult" else base + rng.normal(0, scale, n)
        if lab == "ldh":
            # Smooth maximum with the floor: unchanged (within 0.5%) above 150 U/L, never below 100 U/L.
            value = (value ** 6 + LDH_FLOOR ** 6) ** (1.0 / 6.0)
        latest[lab] = np.round(np.clip(value, *clips[lab]), spec.decimals)
    ecog_latest = np.clip(np.round(ecog_latent), 0, 4).astype(int)

    for lab in LABS:
        table[lab] = latest[lab]
    table["ecog"] = ecog_latest
    for name in NOTE_CADENCE_COLUMNS:
        table[name] = np.full(n, np.nan)

    # Partially documented (MNAR) variables, gently coupled to SES access barriers.
    smoker = rng.random(n) < 0.65
    pack_years = np.where(smoker, np.round(rng.gamma(2.0, 15.0, n)), 0).astype(int)
    pack_years = np.where(smoker & (pack_years == 0), 1, pack_years)
    alcohol = np.where(rng.random(n) < 0.6, np.round(np.exp(np.log(5) + rng.normal(0, 0.8, n))), 0).astype(int)
    weight_loss_pct = _rounded(np.clip(rng.normal(2.0 + 2.0 * B + 1.5 * F, 3.0), 0, 30), 1)
    table["pack_years"] = pack_years
    table["alcohol_per_week"] = alcohol
    table["weight_loss_pct"] = weight_loss_pct
    ses_pen = 0.07 * ses_score
    table["doc_pack_years"] = rng.random(n) < np.clip(np.where(pack_years >= 20, 0.95, 0.45) - ses_pen, 0.15, 0.97)
    table["doc_alcohol_per_week"] = rng.random(n) < np.clip(np.where(alcohol >= 14, 0.90, 0.40) - ses_pen, 0.12, 0.95)
    table["doc_weight_loss_pct"] = rng.random(n) < np.clip(np.where(weight_loss_pct >= 10, 0.90, 0.35) - ses_pen, 0.12, 0.95)

    # Comorbidities (always documented as present or absent).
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
    table["weight_loss"] = weight_loss_pct > WEIGHT_LOSS_THRESHOLD  # at the index (``weight_loss_pct_on``)
    table["polypharmacy"] = table["medication_count"] >= 5

    for spec in context.features:
        table[spec.name] = _sample_feature(spec, n, B, rng)

    frame = pd.DataFrame(table)
    add_derived(frame)
    return World(context=context, table=frame)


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
    if "insurance_tier" in frame.columns:
        frame["ses_barrier_score"] = (
            (frame["insurance_tier"] == "medicaid_uninsured").astype(int)
            + frame["transport_barrier"].astype(int)
            + frame["financial_distress"].astype(int)
            + frame["outside_fragmented_care"].astype(int)
        )


def ordinal_code(frame: pd.DataFrame, context: ContextSpec, name: str) -> np.ndarray:
    """Numeric coding of a context feature (level index, 0/1, or the value)."""

    if name == "insurance_tier":
        lookup = {level: i for i, level in enumerate(INSURANCE_LEVELS)}
        return frame[name].map(lookup).to_numpy(dtype=float)
    spec = context.feature(name)
    if spec.kind == "categorical":
        lookup = {level: i for i, level in enumerate(spec.levels)}
        return frame[name].map(lookup).to_numpy(dtype=float)
    return frame[name].to_numpy(dtype=float)


def documented_view(frame: pd.DataFrame, context: ContextSpec) -> pd.DataFrame:
    """What the notes (and structured modalities when present) document for each patient."""

    cols: dict[str, Any] = {}
    for name in ("age", "male", "weight_kg", "height_cm", "ecog", "medication_count",
                 "neuropathy_grade", *LABS, *(c.name for c in COMORBIDITIES),
                 *(d.name for d in DEFICITS), *(s.name for s in SES_BINARY)):
        if name in frame.columns:
            cols[name] = frame[name].to_numpy(dtype=float)
    if "insurance_tier" in frame.columns:
        cols["insurance_tier"] = ordinal_code(frame, context, "insurance_tier")
    for name in (
        *NOTE_CADENCE_COLUMNS,
        "crcl_slope_180",
        "ed_visits_90",
        "pro_fatigue",
        "weight_change_180",
        "ldh_jump_60",
        "platelet_nadir_180",
        "anc_cv_180",
        "days_since_discharge",
        "lab_burst_14d",
        "lab_cadence_ratio",
        "pro_dropoff_60d",
        "pro_burst_14d",
        "pro_completion_rate",
        "has_pro_modality",
        "cross_modal_burst_7d",
        "pro_pain_mean",
        "pro_dyspnea_mean",
        "pro_appetite_mean",
        "pro_fatigue_slope",
        "pro_count_180",
        "pro_recency_days",
    ):
        if name in frame.columns:
            cols[name] = frame[name].to_numpy(dtype=float)
    for name in MNAR_VARIABLES:
        documented = frame[f"doc_{name}"].to_numpy(dtype=bool)
        cols[name] = np.where(documented, frame[name].to_numpy(dtype=float), np.nan)
        cols[f"documented_{name}"] = documented.astype(float)
    for spec in context.features:
        cols[spec.name] = ordinal_code(frame, context, spec.name)
    return pd.DataFrame(cols)
