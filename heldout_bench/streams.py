"""Event-driven patient records (spec section 3, 2026-12-10).

Both rendered generators share one simulation. Static traits come from
``world.sample_traits``. Over days -365 to 0 a daily latent state evolves:
Gompertz tumor burden with an optional change point (and an LDH step at it),
creatinine drift with acute kidney injury episodes, marrow (hemoglobin,
platelets, neutrophils), cachexia (weight, albumin), performance status, and
Ornstein-Uhlenbeck inflammation.

Each record is a timeline of encounters, and every note-bearing encounter gets
one note (``NoteEvent``):

* Outpatient visits follow an inhomogeneous Poisson process coupled to tumor
  burden (+), SES/access barriers (-), fragmented outside care (-), and MCAR
  scheduling variation, with occasional short monitoring bursts. Visits before
  the first oncology visit (the consultation) are primary care visits; later
  visits are oncology clinic visits. About one in six visits other than the
  consultation and the final visit is a lab-and-nurse visit with labs and vital
  signs but no provider note.
* Emergency visits follow a self-exciting process, each with a presenting
  complaint chosen from that day's values. Some lead to an admission (3-7 days)
  with daily inpatient ``CBC_DIFF``, ``BMP``, and vital signs; an admission
  writes the emergency note and an admission history and physical on its first
  day, an inpatient progress note on each later hospital day, and a discharge
  summary on the discharge day. Admissions never span the consultation or the
  final visit, and outpatient and emergency visits never fall inside a stay.
* Telephone and portal contacts follow a Poisson process that is sparse before
  the cancer diagnosis and denser after it (and near index), coupled to frailty
  and burden (+), SES barriers (-), and MCAR variation.
* A nursing intake note accompanies the consultation in 60% of records, and a
  social-work assessment (more likely with more SES barriers) one later
  oncology visit.
* The pathology and imaging reports that establish the diagnosis precede the
  consultation; notes dated before the diagnosis do not mention the cancer.

Notes on lab days state that day's core lab results, oncology clinic notes
state that day's ECOG performance status, and the final oncology note states
the body weight. The ``longitudinal`` corpora also deliver the structured
streams (labs, encounters, vitals, PRO-CTCAE forms with informative and MCAR
completion and dropout, including 0-PRO patients); the ``notes_only`` corpora
deliver the notes alone, and their documented lab, ECOG, and weight columns are
the values the notes state. Note cadence (``note_count_180``,
``note_burst_14d``) and ``cross_modal_burst_7d`` count every delivered note.
Every mechanism input is a function of what the record documents, so primary
cells stay causally identified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from heldout_bench.contexts import ContextSpec
from heldout_bench.schema import LAB_UNITS, PRO_INSTRUMENT, PRO_ITEMS, RECALL_DAYS
from heldout_bench.world import (
    LABS,
    World,
    add_derived,
    creatinine_clearance,
    max_window_count,
    note_cadence,
    report_note_days,
    sample_traits,
)

DAYS = np.arange(-365, 1)
DAYS_PER_YEAR = 365.25
CBC_DIFF = ("wbc", "hemoglobin", "hematocrit", "platelets", "neutrophils_abs", "lymphocytes_abs")
BMP = ("sodium", "potassium", "chloride", "co2", "bun", "creatinine", "glucose", "calcium")
CMP = BMP + ("albumin", "bilirubin", "ast", "alt", "alp")
LDH_PANEL = "LDH"
COMPONENT_DECIMALS = {
    "wbc": 1, "hemoglobin": 1, "hematocrit": 1, "platelets": 0, "neutrophils_abs": 1, "lymphocytes_abs": 1,
    "sodium": 0, "potassium": 1, "chloride": 0, "co2": 0, "bun": 0, "creatinine": 2, "glucose": 0,
    "calcium": 1, "albumin": 1, "bilirubin": 1, "ast": 0, "alt": 0, "alp": 0, "ldh": 0,
}
COMPONENT_CLIPS = {"albumin": (1.8, 5.2), "hemoglobin": (6.5, 17.5), "creatinine": (0.4, 6.0),
                   "platelets": (5, 900), "neutrophils_abs": (0.1, 25), "bilirubin": (0.1, 15), "alt": (5, 400),
                   "ldh": (90, 3000)}
#: The eight core labs by stream component.
CORE_COMPONENTS = {spec.component: lab for lab, spec in LABS.items()}
COMORBIDITY_ICD = {"diabetes": "E11.9", "heart_failure": "I50.9", "copd": "J44.9", "ckd": "N18.30",
                   "prior_mi": "I25.2", "hearing_loss": "H91.93"}
#: Emergency presenting complaints (ICD-10-CM code, text), chosen from that day's values.
ED_REASONS = (("R50.9", "fever"), ("R06.02", "shortness of breath"), ("R10.9", "abdominal pain"),
              ("R05.9", "cough"), ("N17.9", "acute kidney injury"), ("R53.83", "fatigue"),
              ("D70.9", "neutropenia"), ("R11.2", "nausea and vomiting"))
PRIMARY_CARE_REASONS = ("routine follow-up visit", "annual wellness examination", "visit for a sinus infection",
                        "visit for low back pain", "visit for a cough", "visit for fatigue",
                        "visit for a skin rash", "visit for knee pain")
#: Telephone and portal contacts (never symptoms, results, or anything a note may not mention).
TELEPHONE_REASONS = ("question about the time of an upcoming appointment", "request to reschedule a clinic visit",
                     "question about where to go for a blood draw", "question about parking and directions to "
                     "the clinic", "request for a copy of recent visit notes", "question about a seasonal "
                     "influenza vaccine", "question about a mild cold with a runny nose", "follow-up call after a "
                     "recent visit; the patient says they are doing about the same", "question about how to use "
                     "the patient portal", "request to update a phone number and mailing address")
TELEPHONE_PRE_REASONS = ("request to schedule a routine visit", "question about a seasonal influenza vaccine",
                         "question about a mild cold with a runny nose", "request to reschedule an appointment",
                         "question about a referral for a routine eye examination",
                         "question about how to use the patient portal")
#: Probability that a visit other than the consultation and the final visit is a lab-and-nurse visit.
LAB_ONLY_PROB = 0.17
NURSING_INTAKE_PROB = 0.6
#: Telephone and portal contacts per 30 days before and after the diagnosis (before the patient multiplier).
TELEPHONE_RATE_PRE = 0.25
TELEPHONE_RATE_POST = 2.0
#: Note types that state the day's core labs when labs were drawn, and the oncology clinic note types.
LAB_NOTE_TYPES = ("primary_care", "consult", "progress", "ed", "admission", "inpatient_progress", "discharge")
ONCOLOGY_NOTE_TYPES = ("consult", "progress")
#: Order of notes written on the same day.
SAME_DAY_ORDER = {"pathology": 0, "imaging": 1, "ed": 2, "admission": 3, "primary_care": 4, "consult": 4,
                  "progress": 4, "inpatient_progress": 4, "nursing": 5, "social_work": 6, "telephone": 7,
                  "discharge": 8}
LONGITUDINAL_FEATURES = ("crcl_slope_180", "ed_visits_90", "pro_fatigue", "weight_change_180",
                         "ldh_jump_60", "platelet_nadir_180", "anc_cv_180", "days_since_discharge")
PRESENCE_FEATURES = (
    "lab_burst_14d",
    "lab_cadence_ratio",
    "pro_dropoff_60d",
    "pro_completion_rate",
    "has_pro_stream",
    "cross_modal_burst_7d",
    "note_burst_14d",
    "note_count_180",
)
PRO_ONLY_FEATURES = (
    "pro_fatigue",
    "pro_pain_mean",
    "pro_dyspnea_mean",
    "pro_appetite_mean",
    "pro_fatigue_slope",
    "pro_dropoff_60d",
    "pro_burst_14d",
    "has_pro_stream",
    "pro_count_180",
    "pro_recency_days",
)


@dataclass
class NoteEvent:
    """One note-bearing encounter: what its note states (values come from the record that day)."""

    day: int
    note_type: str
    reason: str = ""
    #: States that day's core lab results.
    labs: bool = False
    #: States that day's ECOG performance status (oncology clinic notes).
    ecog: bool = False
    #: States the body weight (the final oncology note).
    weight: bool = False
    #: Lists that day's vital signs other than weight as encounter details.
    vitals: bool = False
    hospital_day: int = 0
    admitted: bool = False
    pre_diagnosis: bool = False


@dataclass
class PatientRecord:
    """One patient's observed record (days relative to index, all <= -1)."""

    labs: list[dict[str, Any]] = field(default_factory=list)
    vitals: list[dict[str, Any]] = field(default_factory=list)
    pros: list[dict[str, Any]] = field(default_factory=list)
    encounters: list[dict[str, Any]] = field(default_factory=list)
    outpatient_days: list[int] = field(default_factory=list)
    notes: list[NoteEvent] = field(default_factory=list)
    ecog_by_day: dict[int, int] = field(default_factory=dict)
    first_oncology: int = 0
    final_visit: int = 0
    diagnosis_day: int = 0

    def delivered_note_days(self) -> list[int]:
        """Days of every note the corpus delivers (one per note event)."""

        return sorted(note.day for note in self.notes)

    def lab_series(self, component: str) -> list[tuple[int, float]]:
        out = []
        for event in self.labs:
            for item in event["results"]:
                if item["component"] == component:
                    out.append((event["day_from_index"], item["value"]))
        return sorted(out, key=lambda pair: pair[0])

    def labs_on(self, day: int) -> dict[str, float]:
        values: dict[str, float] = {}
        for event in self.labs:
            if event["day_from_index"] == day:
                for item in event["results"]:
                    values.setdefault(item["component"], item["value"])
        return values

    def vital_on(self, day: int) -> dict[str, Any] | None:
        for event in self.vitals:
            if event["day_from_index"] == day:
                return event
        return None


@dataclass
class RecordWorld(World):
    """A corpus's patients with their simulated records."""

    generator: str = "longitudinal"
    patients: list[PatientRecord] = field(default_factory=list)


def _ou(rng: np.random.Generator, n: int, theta: float, sigma: float) -> np.ndarray:
    """Stationary Ornstein-Uhlenbeck paths (standard deviation ``sigma``) on the daily grid."""

    x = np.empty((n, DAYS.size))
    x[:, 0] = rng.normal(0, sigma, n)
    step = sigma * np.sqrt(1 - (1 - theta) ** 2)
    noise = rng.normal(0, 1, (n, DAYS.size))
    for t in range(1, DAYS.size):
        x[:, t] = x[:, t - 1] * (1 - theta) + step * noise[:, t]
    return x


def _latent_paths(table: pd.DataFrame, context: ContextSpec, rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = len(table)
    F = table["latent_frailty"].to_numpy()
    B = table["latent_burden"].to_numpy()
    t_years = (DAYS + 365) / 365.0

    # Gompertz burden in (0, 1): log b(t) = log b0 * exp(-integral of the growth rate).
    b0 = expit(-3.0 + 0.8 * B + rng.normal(0, 0.3, n))
    rate = rng.uniform(0.002, 0.007, n) * np.exp(0.2 * B)
    change = rng.random(n) < 0.35
    change_day = rng.integers(-120, -9, n)
    after = change[:, None] & (DAYS[None, :] >= change_day[:, None])
    growth = rate[:, None] * np.where(after, rng.uniform(3.0, 6.0, n)[:, None], 1.0)
    burden = np.exp(np.log(b0)[:, None] * np.exp(-np.cumsum(growth, axis=1)))
    rel_burden = burden - burden[:, -1:]
    inflammation = _ou(rng, n, 1 / 14, 1.0) + 0.5 * burden

    # Renal: log-creatinine drift plus decaying acute kidney injury episodes.
    drift = rng.normal(0.05, 0.08, n) + 0.10 * np.maximum(-table["latent_renal"].to_numpy(), 0)
    aki = np.zeros((n, DAYS.size))
    episodes = rng.poisson(0.25 * np.exp(0.4 * F))
    for i in np.nonzero(episodes)[0]:
        for day in rng.integers(-365, -5, episodes[i]):
            k = np.searchsorted(DAYS, day)
            aki[i, k:] += rng.uniform(0.3, 0.8) * np.exp(-(DAYS[k:] - day) / 10.0)
    log_cr = (np.log(table["creatinine"].to_numpy())[:, None] + drift[:, None] * (t_years - 1.0)[None, :]
              + aki - aki[:, -1:] + _ou(rng, n, 1 / 20, 0.05))

    # Cachexia: linear loss of the six-month percentage over days -180..0.
    w_index = table["weight_kg"].to_numpy()
    loss = table["weight_loss_pct"].to_numpy() / 100.0
    w_start = w_index / (1.0 - loss)
    frac = np.clip((DAYS[None, :] + 180) / 180.0, 0.0, 1.0)
    weight = w_start[:, None] + (w_index - w_start)[:, None] * frac
    loss_pct_t = 100.0 * (1.0 - weight / w_start[:, None])

    alb_index = table["albumin"].to_numpy()
    albumin = (alb_index[:, None] - 0.6 * rel_burden - 0.02 * (loss_pct_t - loss_pct_t[:, -1:])
               + _ou(rng, n, 1 / 20, 0.15))
    hemoglobin = table["hemoglobin"].to_numpy()[:, None] - 1.5 * rel_burden + _ou(rng, n, 1 / 30, 0.4)
    platelets = table["platelets"].to_numpy()[:, None] * np.exp(-0.5 * rel_burden + _ou(rng, n, 1 / 15, 0.15))
    anc = table["anc"].to_numpy()[:, None] * np.exp(0.25 * (inflammation - inflammation[:, -1:])
                                                    + _ou(rng, n, 1 / 7, 0.2))
    jump = np.where(change, rng.uniform(0.4, 0.9, n), 0.0)
    ldh = table["ldh"].to_numpy()[:, None] * np.exp(1.0 * rel_burden + jump[:, None] * (after - 1.0)
                                                    + _ou(rng, n, 1 / 10, 0.10))
    bilirubin = table["bilirubin"].to_numpy()[:, None] * np.exp(_ou(rng, n, 1 / 20, 0.15))
    alt = table["alt"].to_numpy()[:, None] * np.exp(_ou(rng, n, 1 / 20, 0.2))
    ecog = (0.7 + 0.75 * F + 0.35 * B)[:, None] + 1.2 * rel_burden + _ou(rng, n, 1 / 30, 0.3)
    fatigue = (0.8 * F)[:, None] + 1.5 * burden - 0.35 * (hemoglobin - 12.0) + _ou(rng, n, 1 / 10, 0.6)
    return {
        "burden": burden, "inflammation": inflammation, "creatinine": np.exp(log_cr), "weight": weight,
        "albumin": albumin, "hemoglobin": hemoglobin, "platelets": platelets, "anc": anc, "ldh": ldh,
        "bilirubin": bilirubin, "alt": alt, "ecog": ecog, "fatigue": fatigue,
    }


def _visit_days(
    burden: float,
    ses_score: int,
    outside_care: bool,
    rng: np.random.Generator,
) -> list[int]:
    """Outpatient visit days coupled to burden (+), access barriers (-), and MCAR noise."""
    mult = float(
        np.clip(
            np.exp(0.30 * burden - 0.24 * ses_score - 0.20 * float(outside_care) + rng.normal(0.0, 0.35)),
            0.25,
            3.2,
        )
    )
    intensity = np.minimum(0.45, mult * (6 / 365) * (1 + 4 * np.exp(DAYS / 45.0)))
    hits = rng.random(DAYS.size) < intensity
    days = [int(d) for d in DAYS[hits] if d <= -1]
    # Occasional outpatient close-monitoring burst (burden-driven or MCAR)
    burst_p = float(np.clip(0.15 + 0.14 * max(burden, 0.0) - 0.03 * ses_score, 0.04, 0.55))
    if rng.random() < burst_p:
        anchor = int(rng.integers(-45, -4))
        n_b = int(rng.integers(2, 4))
        for off in rng.choice(np.arange(0, 12), size=n_b, replace=False):
            d = min(-1, anchor + int(off))
            days.append(d)
    if not any(-10 <= d <= -1 for d in days):
        days.append(-int(rng.integers(1, 11)))
    if not any(-180 <= d <= -61 for d in days):
        days.append(int(rng.integers(-180, -60)))
    if sum(-180 <= d <= -1 for d in days) < 3:
        days.append(int(rng.integers(-60, -10)))
    return sorted(set(days))


def _ed_days(mu: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Self-exciting ED process on the daily grid (branching 0.4, decay 20 days)."""

    events = []
    excitation = 0.0
    decay = math.exp(-1 / 20.0)
    u = rng.random(DAYS.size - 1)
    for t in range(DAYS.size - 1):
        excitation *= decay
        if u[t] < min(0.5, mu[t] + excitation):
            events.append(int(DAYS[t]))
            excitation += 0.4 / 20.0
    return events


def _round(value: float, decimals: int, lo: float = 0.0, hi: float = 1e6) -> float:
    return float(round(min(max(value, lo), hi), decimals))


class _Patient:
    """Per-patient path and trait lookups (plain floats, for speed)."""

    def __init__(self, paths: dict[str, np.ndarray], table: pd.DataFrame, i: int):
        self.paths = {name: values[i] for name, values in paths.items()}
        row = table.iloc[i]
        self.F = float(row["latent_frailty"])
        self.B = float(row["latent_burden"])
        self.ses = int(row["ses_barrier_score"])
        self.outside_care = bool(row["outside_fragmented_care"])
        self.diabetes = float(bool(row["diabetes"]))
        self.copd = float(bool(row["copd"]))
        self.heart_failure = float(bool(row["heart_failure"]))
        self.weight_loss_pct = float(row["weight_loss_pct"])
        self.comorbidity_codes = [code for name, code in COMORBIDITY_ICD.items() if bool(row[name])]
        self.creatinine_baseline = float(np.median(self.paths["creatinine"]))

    def value(self, name: str, day: int) -> float:
        return float(self.paths[name][day + 365])


def _panel_values(p: _Patient, day: int, rng: np.random.Generator) -> dict[str, float]:
    """Observed values of every component on one day."""

    z = rng.normal(0.0, 1.0, 20)
    infl = p.value("inflammation", day)
    anc = p.value("anc", day) * math.exp(0.08 * z[0])
    lymph = 1.6 * math.exp(-0.3 * infl + 0.2 * z[1])
    hgb = p.value("hemoglobin", day) + 0.25 * z[2]
    creat = p.value("creatinine", day) * math.exp(0.05 * z[3])
    alt = p.value("alt", day) * math.exp(0.10 * z[4])
    values = {
        "neutrophils_abs": anc, "lymphocytes_abs": lymph, "wbc": anc + lymph + 0.8 + 0.2 * z[5],
        "hemoglobin": hgb, "hematocrit": 3.0 * hgb + 1.0 * z[6],
        "platelets": p.value("platelets", day) * math.exp(0.06 * z[7]),
        "sodium": 139 + 2.5 * z[8], "potassium": 4.2 + 0.35 * z[9],
        "chloride": 103 + 2.5 * z[10], "co2": 25 + 2.0 * z[11],
        "bun": 15.0 * creat / 0.9 * math.exp(0.15 * z[12]), "creatinine": creat,
        "glucose": 100 + 30 * p.diabetes + 18 * z[13],
        "calcium": 9.3 + 0.35 * z[14], "albumin": p.value("albumin", day) + 0.12 * z[15],
        "bilirubin": p.value("bilirubin", day) * math.exp(0.08 * z[16]), "alt": alt,
        "ldh": p.value("ldh", day) * math.exp(0.05 * z[17]),
        "alp": 90 * math.exp(0.3 * p.value("burden", day) + 0.2 * z[18]),
        "ast": alt * math.exp(0.05 + 0.15 * z[19]),
    }
    return {name: _round(value, COMPONENT_DECIMALS[name], *COMPONENT_CLIPS.get(name, (0.0, 1e6)))
            for name, value in values.items()}


def _lab_event(day: int, panel: str, components: tuple[str, ...], values: dict[str, float]) -> dict[str, Any]:
    results = [{"component": c, "value": values[c], "unit": "U/L" if c == "ldh" else LAB_UNITS[c]}
               for c in components]
    return {"day_from_index": int(day), "panel": panel, "results": results}


def _vitals(p: _Patient, day: int, rng: np.random.Generator, setting: str) -> dict[str, Any]:
    z = rng.normal(0.0, 1.0, 7)
    infl = p.value("inflammation", day)
    acute = setting in ("emergency", "inpatient")
    return {
        "day_from_index": int(day),
        "weight_kg": float(round(p.value("weight", day) + 0.3 * float(z[0]), 1)),
        "temperature_c": float(round(36.8 + 0.15 * infl + (0.8 if acute else 0) * rng.random() + 0.2 * float(z[1]), 1)),
        "systolic_mmhg": int(round(124 + 14 * z[2])),
        "diastolic_mmhg": int(round(76 + 9 * z[3])),
        "pulse_bpm": int(round(78 + 4 * infl + (10 if acute else 0) + 9 * z[4])),
        "respirations_per_min": int(round(16 + 2 * z[5])),
        "spo2_pct": int(min(max(round(97 - (2 if acute else 0) + 1.5 * z[6]), 85), 100)),
    }


def _pro_form(p: _Patient, day: int, rng: np.random.Generator) -> dict[str, Any]:
    burden = p.value("burden", day)
    fatigue = p.value("fatigue", day)
    copd = p.copd
    latents = {
        ("fatigue", "severity"): fatigue,
        ("fatigue", "interference"): fatigue - 0.3,
        ("shortness_of_breath", "severity"): 0.8 * copd + 0.8 * burden - 0.2,
        ("shortness_of_breath", "interference"): 0.6 * copd + 0.6 * burden - 0.5,
        ("nausea", "frequency"): 0.5 * burden - 0.6,
        ("nausea", "severity"): 0.5 * burden - 0.8,
        ("general_pain", "frequency"): 1.5 * burden - 0.2,
        ("general_pain", "severity"): 1.4 * burden - 0.3,
        ("general_pain", "interference"): 1.3 * burden - 0.5,
        ("decreased_appetite", "severity"): 1.2 * burden + 0.02 * p.weight_loss_pct - 0.4,
        ("decreased_appetite", "interference"): 1.0 * burden - 0.6,
    }
    z = rng.normal(0.0, 0.5, len(PRO_ITEMS))
    responses = []
    for k, (symptom, attribute) in enumerate(PRO_ITEMS):
        score = int(min(max(round(latents[(symptom, attribute)] + 1.0 + z[k]), 0), 4))
        responses.append({"symptom": symptom, "attribute": attribute, "score": score})
    return {"day_from_index": int(day), "instrument": PRO_INSTRUMENT, "recall_days": RECALL_DAYS,
            "responses": responses}


def _ed_reason(p: _Patient, values: dict[str, float], vitals: dict[str, Any],
               rng: np.random.Generator) -> tuple[str, str]:
    """A presenting complaint weighted by that day's values (``ED_REASONS`` order)."""

    weights = np.array([
        1.0 + 4.0 * (vitals["temperature_c"] >= 38.0),
        1.0 + 1.5 * p.copd + 1.5 * p.heart_failure,
        1.0,
        0.8 + 1.0 * p.copd,
        0.2 + 5.0 * (values["creatinine"] >= 1.5 * p.creatinine_baseline),
        0.8 + 2.0 * (values["hemoglobin"] < 9.0),
        0.05 + 6.0 * (values["neutrophils_abs"] < 1.0),
        1.0,
    ])
    return ED_REASONS[int(rng.choice(len(ED_REASONS), p=weights / weights.sum()))]


def _telephone_days(p: _Patient, diagnosis_day: int, blocked: set[int], rng: np.random.Generator) -> list[int]:
    """Telephone and portal contact days: sparse before the diagnosis, denser after it and near index."""

    mult = float(np.clip(math.exp(0.30 * p.F + 0.30 * p.B - 0.15 * p.ses + rng.normal(0.0, 0.45)), 0.2, 4.0))
    days = DAYS[:-1]
    post = days >= diagnosis_day
    rate = np.where(post, TELEPHONE_RATE_POST * (1.0 + np.exp(days / 30.0)), TELEPHONE_RATE_PRE) / 30.0
    hits = rng.random(days.size) < np.minimum(0.5, mult * rate)
    return [int(d) for d in days[hits] if int(d) not in blocked]


def _patient_record(p: _Patient, context: ContextSpec, rng: np.random.Generator, *,
                    with_pros: bool) -> PatientRecord:
    out = PatientRecord()
    visits = _visit_days(p.B, p.ses, p.outside_care, rng)
    final = visits[-1]
    first_oncology = next((d for d in visits if d >= -150), visits[0])
    out.first_oncology, out.final_visit = first_oncology, final

    # Acute ED rate increases with frailty, burden, and access barriers (poor outpatient control).
    mu = 0.55 / 365 * np.exp(0.45 * p.F + 0.45 * p.B + 0.20 * p.ses + 0.8 * p.paths["burden"])
    visit_set = set(visits)
    ed_candidates = [d for d in _ed_days(mu, rng) if d not in visit_set]

    # Admissions from the ED; later ED and outpatient visits inside a stay do not happen.
    ed_days: list[int] = []
    stays: dict[int, int] = {}  # admission day -> discharge day
    inpatient_days: set[int] = set()
    for d in ed_candidates:
        if d in inpatient_days or any(a <= d <= b for a, b in stays.items()):
            continue
        ed_days.append(d)
        if d <= -10 and rng.random() < min(0.75, 0.38 + 0.12 * p.F + 0.08 * p.B):
            los = int(rng.integers(3, 8))
            discharge = min(-2, d + los)
            if discharge > d and not (d <= first_oncology <= discharge) and not (d <= final <= discharge):
                stays[d] = discharge
                inpatient_days.update(range(d + 1, discharge + 1))
    visits = [d for d in visits if d not in inpatient_days]
    lab_only = {d for d in visits if d not in (first_oncology, final) and rng.random() < LAB_ONLY_PROB}

    report_days = report_note_days(context, first_oncology, rng)
    diagnosis_day = min(report_days.values()) if report_days else first_oncology
    out.diagnosis_day = diagnosis_day

    def cancer_codes(day: int) -> list[str]:
        return [context.icd10] if day >= diagnosis_day else []

    notes: list[NoteEvent] = []
    lab_days: set[int] = set()

    # Outpatient visits: labs, vitals, an encounter, and (unless lab-and-nurse only) a note.
    for day in visits:
        values = _panel_values(p, day, rng)
        is_final = day == final
        drew = False
        if is_final or rng.random() < 0.9:
            out.labs.append(_lab_event(day, "CBC_DIFF", CBC_DIFF, values))
            drew = True
        if is_final or rng.random() < 0.7:
            out.labs.append(_lab_event(day, "CMP", CMP, values))
            drew = True
        elif rng.random() < 0.25:
            out.labs.append(_lab_event(day, "BMP", BMP, values))
            drew = True
        if is_final or rng.random() < 0.6:
            out.labs.append(_lab_event(day, LDH_PANEL, ("ldh",), values))
            drew = True
        if drew:
            lab_days.add(day)
        out.vitals.append(_vitals(p, day, rng, "outpatient"))
        if day in lab_only:
            cpt = "99211"
        elif day == first_oncology:
            cpt = "99205"
        elif day < first_oncology:
            cpt = str(rng.choice(["99213", "99214"]))
        else:
            cpt = str(rng.choice(["99214", "99215"]))
        out.encounters.append({"day_from_index": int(day), "setting": "outpatient",
                               "icd10cm": [*cancer_codes(day), *p.comorbidity_codes], "cpt": [cpt]})
        out.outpatient_days.append(day)
        if day in lab_only:
            continue
        if day < first_oncology:
            notes.append(NoteEvent(day, "primary_care", reason=str(rng.choice(PRIMARY_CARE_REASONS)),
                                   labs=drew, vitals=True))
        else:
            notes.append(NoteEvent(day, "consult" if day == first_oncology else "progress", labs=drew,
                                   ecog=True, weight=is_final, vitals=True))
            out.ecog_by_day[day] = int(min(max(round(p.value("ecog", day)), 0), 4))

    # Emergency visits, and admissions with daily inpatient labs and vitals.
    for day in ed_days:
        values = _panel_values(p, day, rng)
        out.labs.append(_lab_event(day, "CBC_DIFF", CBC_DIFF, values))
        out.labs.append(_lab_event(day, "BMP", BMP, values))
        lab_days.add(day)
        vitals = _vitals(p, day, rng, "emergency")
        out.vitals.append(vitals)
        code, reason = _ed_reason(p, values, vitals, rng)
        out.encounters.append({"day_from_index": int(day), "setting": "emergency",
                               "icd10cm": [code, *cancer_codes(day)], "cpt": [str(rng.choice(["99284", "99285"]))]})
        admitted = day in stays
        notes.append(NoteEvent(day, "ed", reason=reason, labs=True, vitals=True, admitted=admitted))
        if not admitted:
            continue
        discharge = stays[day]
        notes.append(NoteEvent(day, "admission", reason=reason, labs=True, vitals=True, hospital_day=1))
        for h_day in range(day + 1, discharge + 1):
            values = _panel_values(p, h_day, rng)
            out.labs.append(_lab_event(h_day, "CBC_DIFF", CBC_DIFF, values))
            out.labs.append(_lab_event(h_day, "BMP", BMP, values))
            lab_days.add(h_day)
            out.vitals.append(_vitals(p, h_day, rng, "inpatient"))
            kind = "discharge" if h_day == discharge else "inpatient_progress"
            notes.append(NoteEvent(h_day, kind, reason=reason, labs=True, vitals=kind == "inpatient_progress",
                                   hospital_day=h_day - day + 1))
        out.encounters.append({"day_from_index": int(discharge), "setting": "inpatient",
                               "icd10cm": [code, *cancer_codes(discharge)], "cpt": ["99238"]})

    # Nursing intake with the consultation; a social-work assessment at one later oncology visit.
    if rng.random() < NURSING_INTAKE_PROB:
        notes.append(NoteEvent(first_oncology, "nursing"))
    if rng.random() < float(expit(-1.0 + 0.6 * p.ses)):
        later = [n.day for n in notes if n.note_type == "progress"]
        day = int(rng.choice(later)) if later else first_oncology
        notes.append(NoteEvent(day, "social_work"))

    # Telephone and portal contacts on days with no other note and no hospital stay.
    blocked = {n.day for n in notes} | inpatient_days | set(ed_days) | set(visits)
    for day in _telephone_days(p, diagnosis_day, blocked, rng):
        pool = TELEPHONE_REASONS if day >= diagnosis_day else TELEPHONE_PRE_REASONS
        notes.append(NoteEvent(day, "telephone", reason=str(rng.choice(pool))))

    for kind, day in report_days.items():
        notes.append(NoteEvent(int(day), kind))
    for note in notes:
        note.pre_diagnosis = note.day < diagnosis_day
        note.labs = note.labs and note.day in lab_days
    out.notes = sorted(notes, key=lambda n: (n.day, SAME_DAY_ORDER[n.note_type]))

    out.labs.sort(key=lambda e: e["day_from_index"])
    out.vitals.sort(key=lambda e: e["day_from_index"])
    out.encounters.sort(key=lambda e: e["day_from_index"])
    out.outpatient_days.sort()

    if with_pros:
        _add_pros(out, p, visits, rng)
    return out


def _add_pros(out: PatientRecord, p: _Patient, visits: list[int], rng: np.random.Generator) -> None:
    """Informative + MCAR PRO-CTCAE completion and drop-off (including 0-PRO patients)."""

    p_no_pro_info = float(expit(-2.45 + 0.55 * p.ses + 0.25 * p.F))
    mcar_no_pro = rng.random() < 0.08
    if mcar_no_pro or rng.random() < p_no_pro_info:
        return
    pat_mcar = float(rng.normal(0.0, 0.70))
    visit_set = set(visits)
    # Candidate PRO days: outpatient visits plus biweekly home portal check-ins in [-175, -1].
    portal_days = [int(d) for d in range(-175, 0, 14) if d not in visit_set]
    for day in sorted(visit_set | set(portal_days)):
        fat_d = p.value("fatigue", day)
        if day < -60:
            p_comp = float(expit(0.65 - 0.22 * p.ses + pat_mcar))
        else:
            p_comp = float(expit(0.45 - 0.55 * p.F - 0.45 * p.B - 0.28 * p.ses - 0.60 * float(fat_d > 2.2)
                                 + pat_mcar))
        if rng.random() < p_comp:
            out.pros.append(_pro_form(p, day, rng))
    out.pros.sort(key=lambda e: e["day_from_index"])


def _window(series: list[tuple[int, float]], lo: int, hi: int) -> list[tuple[int, float]]:
    return [(d, v) for d, v in series if lo <= d <= hi]


def _pro_item_series(pros: list[dict[str, Any]], symptom: str, attribute: str) -> list[tuple[int, float]]:
    out = []
    for form in pros:
        for resp in form["responses"]:
            if (resp["symptom"], resp["attribute"]) == (symptom, attribute):
                out.append((int(form["day_from_index"]), float(resp["score"])))
                break
    return out


def latest_lab_days(record: PatientRecord) -> dict[str, int]:
    """Day of each core lab's latest result; every one falls on a lab-reporting note's day."""

    out = {}
    noted = {n.day for n in record.notes if n.labs}
    for component, lab in CORE_COMPONENTS.items():
        day = record.lab_series(component)[-1][0]
        if day not in noted:
            raise AssertionError(f"the latest {lab} result (day {day}) is not on a lab-reporting note's day")
        out[lab] = day
    return out


def documented_note_values(record: PatientRecord) -> dict[str, float]:
    """What a notes-only record documents: latest note-stated labs, ECOG, weight, and note cadence."""

    row: dict[str, float] = {}
    for lab, day in latest_lab_days(record).items():
        row[lab] = record.labs_on(day)[LABS[lab].component]
    row["ecog"] = float(record.ecog_by_day[record.final_visit])
    row["weight_kg"] = float(record.vital_on(record.final_visit)["weight_kg"])
    row["note_count_180"], row["note_burst_14d"] = note_cadence(record.delivered_note_days())
    return row


def observed_features(table: pd.DataFrame, patients: list[PatientRecord]) -> pd.DataFrame:
    """Latest observed clinical values, L-class features, presence/burst features, and PRO-only features."""

    rows = []
    for i, streams in enumerate(patients):
        row: dict[str, float] = {}
        for lab, day in latest_lab_days(streams).items():
            row[lab] = streams.labs_on(day)[LABS[lab].component]
        weights = [(e["day_from_index"], e["weight_kg"]) for e in streams.vitals]
        row["weight_kg"] = weights[-1][1]
        row["ecog"] = float(streams.ecog_by_day[streams.final_visit])

        age, male = float(table["age"].iat[i]), bool(table["male"].iat[i])
        weight_by_day = dict(weights)
        creat = _window(streams.lab_series("creatinine"), -180, -1)
        points = [(d, float(creatinine_clearance(age, weight_by_day[d], v, male))) for d, v in creat
                  if d in weight_by_day]
        if len(points) >= 2 and points[-1][0] > points[0][0]:
            days, crcl = np.array(points).T
            row["crcl_slope_180"] = float(np.polyfit(days / 30.0, crcl, 1)[0])
        else:
            row["crcl_slope_180"] = 0.0
        row["ed_visits_90"] = float(sum(e["setting"] == "emergency" and e["day_from_index"] >= -90
                                        for e in streams.encounters))

        # PRO-CTCAE clinical & informative-dropout features (gracefully handling 0-PRO patients).
        fat_s = _pro_item_series(streams.pros, "fatigue", "severity")
        pain_s = _pro_item_series(streams.pros, "general_pain", "severity")
        dysp_s = _pro_item_series(streams.pros, "shortness_of_breath", "severity")
        app_s = _pro_item_series(streams.pros, "decreased_appetite", "severity")
        if fat_s:
            row["pro_fatigue"] = float(fat_s[-1][1])
            row["pro_pain_mean"] = float(np.mean([v for _, v in pain_s])) if pain_s else np.nan
            row["pro_dyspnea_mean"] = float(np.mean([v for _, v in dysp_s])) if dysp_s else np.nan
            row["pro_appetite_mean"] = float(np.mean([v for _, v in app_s])) if app_s else np.nan
            if len(fat_s) >= 2 and fat_s[-1][0] > fat_s[0][0]:
                fd, fv = np.array(fat_s).T
                row["pro_fatigue_slope"] = float(np.polyfit(fd / 30.0, fv, 1)[0])
            else:
                row["pro_fatigue_slope"] = 0.0
        else:
            row["pro_fatigue"] = np.nan
            row["pro_pain_mean"] = np.nan
            row["pro_dyspnea_mean"] = np.nan
            row["pro_appetite_mean"] = np.nan
            row["pro_fatigue_slope"] = 0.0

        pro_days = sorted({int(e["day_from_index"]) for e in streams.pros})
        pro_last_60 = sum(1 for d in pro_days if -60 <= d <= -1)
        pro_prev_120 = sum(1 for d in pro_days if -180 <= d < -60)
        row["pro_dropoff_60d"] = float(pro_last_60 - pro_prev_120 / 2.0)
        row["pro_burst_14d"] = float(max_window_count(pro_days, 14.0))
        row["pro_completion_rate"] = float(
            min(2.0, len(pro_days) / float(max(len(streams.outpatient_days) + 4, 1)))
        )
        row["has_pro_stream"] = 1.0 if pro_days else 0.0
        row["pro_count_180"] = float(sum(1 for d in pro_days if d >= -180))
        row["pro_recency_days"] = float(-pro_days[-1]) if pro_days else 180.0

        recent = _window(weights, -180, -1)
        row["weight_change_180"] = 100.0 * (recent[-1][1] - recent[0][1]) / recent[0][1] if len(recent) >= 2 else 0.0
        ldh = streams.lab_series("ldh")
        late, early = _window(ldh, -60, -1), _window(ldh, -180, -61)
        row["ldh_jump_60"] = (float(np.log(np.mean([v for _, v in late])) - np.log(np.mean([v for _, v in early])))
                              if late and early else 0.0)
        plt = _window(streams.lab_series("platelets"), -180, -1)
        row["platelet_nadir_180"] = float(min(v for _, v in plt)) if plt else row["platelets"]
        anc = [v for _, v in _window(streams.lab_series("neutrophils_abs"), -180, -1)]
        row["anc_cv_180"] = float(np.std(anc) / np.mean(anc)) if len(anc) >= 2 else 0.0
        inpatient = [e["day_from_index"] for e in streams.encounters if e["setting"] == "inpatient"]
        row["days_since_discharge"] = float(-max(inpatient)) if inpatient else np.nan

        # Within-stream lab burstiness & cadence acceleration
        lab_days = sorted({int(e["day_from_index"]) for e in streams.labs})
        row["lab_burst_14d"] = float(max_window_count(lab_days, 14.0))
        lab_30 = sum(1 for d in lab_days if -30 <= d <= -1)
        lab_prev_150 = sum(1 for d in lab_days if -180 <= d < -30)
        row["lab_cadence_ratio"] = float((lab_30 + 0.5) / (lab_prev_150 / 5.0 + 0.5))

        # Note cadence & cross-modal co-bursting over every delivered note and {labs, vitals,
        # encounters}, excluding PROs so P3_cross is the same on longitudinal and longitudinal_no_pros.
        vit_days = sorted({int(e["day_from_index"]) for e in streams.vitals})
        enc_days = sorted({int(e["day_from_index"]) for e in streams.encounters})
        note_days = streams.delivered_note_days()
        row["note_count_180"], row["note_burst_14d"] = note_cadence(note_days)
        xm_days = [*lab_days, *vit_days, *enc_days, *sorted(set(note_days))]
        row["cross_modal_burst_7d"] = float(max_window_count(xm_days, 7.0))
        rows.append(row)
    return pd.DataFrame(rows, index=table.index)


def _simulate(context: ContextSpec, n: int, rng: np.random.Generator, *,
              with_pros: bool) -> tuple[pd.DataFrame, list[PatientRecord]]:
    table = sample_traits(context, n, rng).table
    paths = _latent_paths(table, context, rng)
    patients = [_patient_record(_Patient(paths, table, i), context, rng, with_pros=with_pros) for i in range(n)]
    return table, patients


def sample_longitudinal(context: ContextSpec, n: int, rng: np.random.Generator) -> RecordWorld:
    """Records of a ``longitudinal`` corpus: notes plus the four structured streams."""

    table, patients = _simulate(context, n, rng, with_pros=True)
    observed = observed_features(table, patients)
    for column in observed.columns:
        table[column] = observed[column].to_numpy()
    add_derived(table)
    return RecordWorld(context=context, table=table, generator="longitudinal", patients=patients)


def sample_notes_only(context: ContextSpec, n: int, rng: np.random.Generator) -> RecordWorld:
    """Records of a ``notes_only`` corpus: the same encounters, documented by the notes alone.

    The table's labs, ECOG, and weight are the values the notes state, and its
    note-cadence columns count the delivered notes; no stream summary exists.
    """

    table, patients = _simulate(context, n, rng, with_pros=False)
    documented = pd.DataFrame([documented_note_values(record) for record in patients], index=table.index)
    for column in documented.columns:
        table[column] = documented[column].to_numpy()
    add_derived(table)
    return RecordWorld(context=context, table=table, generator="notes_only", patients=patients)


def sample_records(generator: str, context: ContextSpec, n: int, rng: np.random.Generator) -> RecordWorld:
    """Records of a rendered generator's corpus (``notes_only`` or ``longitudinal``)."""

    if generator == "notes_only":
        return sample_notes_only(context, n, rng)
    if generator == "longitudinal":
        return sample_longitudinal(context, n, rng)
    raise ValueError(f"{generator!r} is not a rendered generator")


def _with_deltas(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    previous = None
    for event in sorted(events, key=lambda e: e["day_from_index"]):
        day = int(event["day_from_index"])
        out.append({**event, "day_from_index": day,
                    "delta_years": None if previous is None else (day - previous) / DAYS_PER_YEAR})
        previous = day
    return out


def stream_columns(world: RecordWorld, i: int) -> dict[str, list[dict[str, Any]]]:
    """The structured stream columns of patient ``i`` (``notes`` is added after rendering)."""

    streams = world.patients[i]
    return {
        "labs": _with_deltas(streams.labs),
        "encounters": _with_deltas(streams.encounters),
        "vitals": _with_deltas(streams.vitals),
        "pros": _with_deltas(streams.pros),
    }
