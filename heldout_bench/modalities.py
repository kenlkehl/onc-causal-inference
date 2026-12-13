"""Event-driven patient records (spec section 3; realism targets ``record_realism_v1``).

One simulation gives every corpus its records: the ``longitudinal`` corpora
deliver the notes and the four structured modalities, and the ``notes_only``
corpora deliver the same patients' notes alone (``notes_only_table``). Static
traits come from ``world.sample_traits``. Over days -365 to 0 a daily latent
state evolves: Gompertz tumor burden with an optional change point, LDH as a
healthy baseline plus a tumor-driven excess that grows with burden and steps up
at the change point (so earlier values never fall below the baseline),
creatinine drift with acute kidney injury episodes, marrow (hemoglobin,
platelets, neutrophils), cachexia (weight, albumin), performance status, a
fatigue path, and Ornstein-Uhlenbeck inflammation.

Each record is a timeline of encounters, and every note-bearing encounter gets
one note (``NoteEvent``):

* Outpatient visits follow an inhomogeneous Poisson process coupled to tumor
  burden (+), SES/access barriers (-), fragmented outside care (-), and MCAR
  scheduling variation, with occasional short monitoring bursts. Visits before
  the first oncology visit (the consultation) are primary care visits; later
  visits are oncology clinic visits. Primary care orders a blood count or a
  metabolic panel now and then and never an LDH. About one in six visits other
  than the consultation and the final visit is a lab-and-nurse visit with labs
  and vital signs but no provider note; after the consultation, some of them
  carry a nursing symptom-visit note.
* Telephone and portal encounters (``telephone`` and ``portal`` notes) follow
  a daily rate of 0.3 per 30 days before the diagnosis and 3.5 per 30 days
  after it, scaled by burden, frailty, the SES barrier count, and MCAR noise,
  never on an outpatient visit day, an emergency visit day, or inside a hospital
  stay. Each has a typed
  reason: symptom triage (the symptom drawn from that day's fatigue, burden,
  inflammation, and cardiopulmonary state), a refill request, scheduling (more
  often with a transport barrier), financial or insurance questions (more often
  with financial distress or Medicaid/uninsured coverage), or a patient-written
  portal message (less often with more SES barriers and at older ages). Result
  notification calls follow outpatient lab days and interval imaging. A triage
  call raises the odds of an emergency visit on the next day, and that visit's
  complaint more often matches the call's symptom.
* Emergency visits follow a self-exciting process. Each presenting complaint is
  drawn from that day's latent state and labs (acute kidney injury only with a
  creatinine at least 1.5 times the patient's baseline, neutropenia only with an
  absolute neutrophil count below 1.0), and that day's vital signs follow the
  complaint (fever: a temperature of at least 38.1 C; shortness of breath: a
  faster respiratory rate and a lower oxygen saturation; and so on). Some lead
  to an admission (3-7 days) with daily inpatient ``CBC_DIFF``, ``BMP``, and
  vital signs whose complaint-driven changes resolve over the stay; an admission
  writes the emergency note and an admission history and physical on its first
  day, an inpatient progress note on each later hospital day, and a discharge
  summary on the discharge day. Admissions never span the consultation, the
  final visit, the diagnosis day, or a diagnostic report's day, and outpatient
  and emergency visits never fall inside a stay. Telephone, portal, social-work
  follow-up, and interval imaging events never fall on an emergency or
  hospital day.
* Nursing: an intake note with the consultation, a distress screen at the first
  oncology follow-up (half of records), and symptom-visit notes at later
  lab-and-nurse visits (at most five nursing notes). Social work: a
  psychosocial assessment (more likely with more SES barriers or limited
  support) and up to three barrier follow-ups or resource referrals after it.
* The pathology and imaging reports that establish the diagnosis precede the
  consultation, and up to three interval imaging reports follow it; notes dated
  before the diagnosis do not mention the cancer.

Notes on lab days state that day's core lab results, oncology clinic notes
state that day's ECOG performance status, and the final oncology note states
the body weight. The ``longitudinal`` corpora also deliver the structured
modalities (labs, encounters, vitals, PRO-CTCAE forms with informative and MCAR
completion and dropout, including 0-PRO patients); the ``notes_only`` corpora
deliver the notes alone, and their documented lab, ECOG, and weight columns are
the values the notes state. The encounter modality has one outpatient encounter
per visit day (primary care, oncology, and lab-and-nurse visits), one emergency
encounter per emergency visit, and one inpatient encounter per stay, dated on
its discharge day. Note cadence (``note_count_180``,
``note_burst_14d``), the contact columns (``CONTACT_FEATURES``), and
``cross_modal_burst_7d`` count delivered notes. Every mechanism input is a
function of what the record documents, so primary cells stay causally
identified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from heldout_bench.contexts import ContextSpec
from heldout_bench.documentation import Documentation, apply_source, draw as draw_documentation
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
    WEIGHT_LOSS_THRESHOLD,
    weight_loss_pct_on,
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
#: The eight core labs by structured-record component.
CORE_COMPONENTS = {spec.component: lab for lab, spec in LABS.items()}
COMORBIDITY_ICD = {"diabetes": "E11.9", "heart_failure": "I50.9", "copd": "J44.9", "ckd": "N18.30",
                   "prior_mi": "I25.2", "hearing_loss": "H91.93"}
#: Emergency presenting complaints (ICD-10-CM code, text), drawn from that day's latent state and labs.
ED_REASONS = (("R50.9", "fever"), ("R06.02", "shortness of breath"), ("R10.9", "abdominal pain"),
              ("R05.9", "cough"), ("N17.9", "acute kidney injury"), ("R53.83", "fatigue"),
              ("D70.9", "neutropenia"), ("R11.2", "nausea and vomiting"))
PRIMARY_CARE_REASONS = ("routine follow-up visit", "annual wellness examination", "visit for a sinus infection",
                        "visit for low back pain", "visit for a cough", "visit for fatigue",
                        "visit for a skin rash", "visit for knee pain")
#: Probability that a visit other than the consultation and the final visit is a lab-and-nurse visit.
LAB_ONLY_PROB = 0.17
#: Nursing: a distress screen at the first oncology follow-up, a symptom-visit note at a later lab-and-nurse
#: visit, and the most nursing notes a record has.
NURSING_DISTRESS_PROB = 0.5
NURSING_SYMPTOM_VISIT_PROB = 0.6
MAX_NURSING_NOTES = 5
#: Social work: assessment ``expit(a + b ses_barrier_score + c limited_support)``; follow-ups
#: ``min(MAX_SW_FOLLOWUPS, Poisson(d + e ses_barrier_score))`` after it.
SW_ASSESSMENT = (-0.6, 0.7, 0.4)
SW_FOLLOWUPS = (0.25, 0.45)
MAX_SW_FOLLOWUPS = 3
#: Telephone and portal encounters per day before and after the diagnosis day (times the patient multiplier,
#: ``exp(0.25 B + 0.20 F + 0.10 ses + N(0, 0.35))`` clipped to ``PHONE_MULT_CLIP``).
PHONE_RATE_PRE = 0.3 / 30
PHONE_RATE_POST = 3.5 / 30
PHONE_MULT_CLIP = (0.55, 1.75)
#: Telephone reasons (``NoteEvent.reason`` of a ``telephone`` note); a ``portal`` note is a patient message.
PHONE_REASONS = ("triage", "refill", "result", "scheduling", "financial")
TRIAGE_SYMPTOMS = ("fatigue", "pain", "nausea", "fever", "shortness of breath")
#: Topics of portal messages that are not about a symptom.
PORTAL_TOPICS = ("appointment question", "test results question", "medication question", "general update")
#: Emergency complaint favored on the day after a triage call about each symptom, and the added weight.
TRIAGE_ED_COMPLAINT = {"fatigue": "fatigue", "pain": "abdominal pain", "nausea": "nausea and vomiting",
                       "fever": "fever", "shortness of breath": "shortness of breath"}
TRIAGE_COMPLAINT_WEIGHT = 4.0
#: Added daily emergency-visit probability on the day after a triage call.
TRIAGE_ED_BUMP = 0.06
#: Result notification calls: probability after an outpatient lab day (before and after the consultation) and
#: after an interval imaging report; the call follows 1-3 days later.
RESULT_CALL_PROBS = (0.10, 0.22, 0.70)
#: Interval imaging reports after the consultation: ``min(3, Poisson(0.8 exp(0.3 B)))``.
INTERVAL_IMAGING_MEAN = 0.8
MAX_INTERVAL_IMAGING = 3
#: Primary care visits: probability of a blood count, of a metabolic panel, and (without one) of a basic panel.
PRIMARY_CARE_LAB_PROBS = (0.45, 0.35, 0.30)
#: Healthy LDH baseline (U/L): log-normal median and log standard deviation.
LDH_HEALTHY_MEDIAN, LDH_HEALTHY_SD = 165.0, 0.12
#: Vital-sign changes on the day of an emergency presentation, by complaint: temperature floor range (C, or
#: None), then additions to temperature (C), pulse, respiratory rate, oxygen saturation (%), and systolic
#: pressure. Over an admission they decay by exp(-(hospital day - 1) / VITALS_RESOLUTION_DAYS).
COMPLAINT_VITALS = {
    "fever": ((38.1, 39.4), 0.0, 14, 2, -1, -6),
    "shortness of breath": (None, 0.0, 12, 7, -6, 0),
    "cough": (None, 0.3, 6, 3, -2, 0),
    "abdominal pain": (None, 0.0, 10, 1, 0, 4),
    "acute kidney injury": (None, 0.0, 8, 0, 0, -12),
    "fatigue": (None, 0.0, 6, 0, 0, -4),
    "neutropenia": (None, 0.3, 8, 0, 0, 0),
    "nausea and vomiting": (None, 0.0, 12, 1, 0, -10),
}
VITALS_RESOLUTION_DAYS = 1.5
#: Note types that state the day's core labs when labs were drawn, and the oncology clinic note types.
LAB_NOTE_TYPES = ("primary_care", "consult", "progress", "ed", "admission", "inpatient_progress", "discharge")
ONCOLOGY_NOTE_TYPES = ("consult", "progress")
PHONE_NOTE_TYPES = ("telephone", "portal")
#: Order of notes written on the same day.
SAME_DAY_ORDER = {"pathology": 0, "imaging": 1, "interval_imaging": 1, "ed": 2, "admission": 3,
                  "primary_care": 4, "consult": 4, "progress": 4, "inpatient_progress": 4, "nursing": 5,
                  "social_work": 6, "discharge": 7, "telephone": 8, "portal": 9}
LONGITUDINAL_FEATURES = ("crcl_slope_180", "ed_visits_90", "pro_fatigue", "weight_change_180",
                         "ldh_jump_60", "platelet_nadir_180", "anc_cv_180", "days_since_discharge")
PRESENCE_FEATURES = (
    "lab_burst_14d",
    "lab_cadence_ratio",
    "pro_dropoff_60d",
    "pro_completion_rate",
    "has_pro_modality",
    "cross_modal_burst_7d",
    "note_burst_14d",
    "note_count_180",
)
#: Telephone, portal, nursing, and social-work cadence (documented in every generator with notes).
CONTACT_FEATURES = (
    "phone_contact_count_180",
    "triage_call_count_90",
    "portal_message_count_180",
    "nursing_contact_count_180",
    "social_work_note_count_180",
    "days_since_triage_call",
)
PRO_ONLY_FEATURES = (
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


@dataclass
class NoteEvent:
    """One note-bearing encounter: what its note states (values come from the record that day)."""

    day: int
    note_type: str
    #: ED and hospital notes: the presenting complaint; telephone: a ``PHONE_REASONS`` entry; portal:
    #: ``"portal message"``; nursing: intake, distress screen, or symptom visit; social work: psychosocial
    #: assessment, barrier follow-up, or resource referral.
    reason: str = ""
    #: Triage or nursing symptom-visit symptom, portal topic, result type (``labs`` or ``imaging``), or
    #: scheduling or financial topic.
    detail: str = ""
    #: Day of the encounter a result notification reports.
    ref_day: int | None = None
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
    #: Six-month weight loss at the index (percent; the cachexia path's endpoint). A note states the loss on
    #: its own day (``world.weight_loss_pct_on``).
    weight_loss_pct: float = 0.0
    documentation: Documentation | None = None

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

    # Cachexia: linear loss of the six-month percentage over days -180..0 (the six-month loss on a day is
    # ``world.weight_loss_pct_on``).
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
    # LDH: a healthy baseline plus a tumor-driven excess that ends at the documented value, grows with
    # burden, and steps up at a growth change, so earlier values never fall below the baseline.
    ldh_index = table["ldh"].to_numpy()
    healthy = np.minimum(ldh_index, np.exp(rng.normal(np.log(LDH_HEALTHY_MEDIAN), LDH_HEALTHY_SD, n)))
    jump = np.where(change, rng.uniform(0.8, 1.8, n), 0.0)
    share = np.exp(2.5 * rel_burden + jump[:, None] * (after - 1.0))
    ldh = ((healthy[:, None] + (ldh_index - healthy)[:, None] * share)
           * np.exp(_ou(rng, n, 1 / 10, 0.06)))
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
        self.age = float(row["age"])
        self.medication_count = int(row["medication_count"])
        self.transport = float(bool(row["transport_barrier"]))
        self.financial = float(bool(row["financial_distress"]))
        self.medicaid = float(row["insurance_tier"] == "medicaid_uninsured")
        self.limited_support = float(bool(row["limited_support"]))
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


def _vitals(p: _Patient, day: int, rng: np.random.Generator, setting: str, complaint: str | None = None,
            hospital_day: int = 1) -> dict[str, Any]:
    """One day's vital signs; acute visits carry their complaint's changes (``COMPLAINT_VITALS``)."""

    z = rng.normal(0.0, 1.0, 7)
    infl = p.value("inflammation", day)
    acute = setting in ("emergency", "inpatient")
    temp = 36.8 + 0.15 * infl + 0.2 * float(z[1])
    pulse = 78 + 4 * infl + (6 if acute else 0) + 9 * z[4]
    resp, spo2 = 16 + 2 * z[5], 97 - (1 if acute else 0) + 1.5 * z[6]
    systolic = 124 + 14 * z[2]
    if complaint is not None:
        floor, d_temp, d_pulse, d_resp, d_spo2, d_sys = COMPLAINT_VITALS[complaint]
        weight = math.exp(-(hospital_day - 1) / VITALS_RESOLUTION_DAYS)
        temp += weight * d_temp
        if floor is not None:
            temp = max(temp, 37.0 + weight * (float(rng.uniform(*floor)) - 37.0))
        pulse, resp = pulse + weight * d_pulse, resp + weight * d_resp
        spo2, systolic = spo2 + weight * d_spo2, systolic + weight * d_sys
    return {
        "day_from_index": int(day),
        "weight_kg": float(round(p.value("weight", day) + 0.3 * float(z[0]), 1)),
        "temperature_c": float(round(temp, 1)),
        "systolic_mmhg": int(round(systolic)),
        "diastolic_mmhg": int(round(76 + 9 * z[3])),
        "pulse_bpm": int(round(pulse)),
        "respirations_per_min": int(round(resp)),
        "spo2_pct": int(min(max(round(spo2), 85), 100)),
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


def _ed_reason(p: _Patient, day: int, values: dict[str, float], rng: np.random.Generator,
               triage: str | None = None) -> tuple[str, str]:
    """A presenting complaint drawn from that day's latent state and labs (``ED_REASONS`` order).

    Acute kidney injury needs a creatinine at least 1.5 times the patient's baseline and neutropenia an
    absolute neutrophil count below 1.0; the vital signs then follow the complaint. After a triage call the
    day before, the complaint matching its symptom gets ``TRIAGE_COMPLAINT_WEIGHT`` more weight.
    """

    inflamed = p.value("inflammation", day) > 1.0
    anemic = values["hemoglobin"] < 9.0
    neutropenic = values["neutrophils_abs"] < 1.0
    weights = np.array([
        1.0 + 3.0 * inflamed + 4.0 * neutropenic,
        0.6 + 1.5 * p.copd + 1.5 * p.heart_failure + 1.0 * anemic,
        1.0,
        0.6 + 1.0 * p.copd + 0.5 * inflamed,
        5.0 * (values["creatinine"] >= 1.5 * p.creatinine_baseline),
        0.6 + 2.0 * anemic,
        3.0 * neutropenic,
        1.0,
    ])
    if triage is not None:
        complaint = TRIAGE_ED_COMPLAINT[triage]
        weights[[text for _, text in ED_REASONS].index(complaint)] += TRIAGE_COMPLAINT_WEIGHT
    return ED_REASONS[int(rng.choice(len(ED_REASONS), p=weights / weights.sum()))]


def _symptom_weights(p: _Patient, day: int) -> np.ndarray:
    """Triage symptom weights (``TRIAGE_SYMPTOMS`` order) from that day's latent state."""

    burden = p.value("burden", day)
    return np.array([
        0.6 * max(p.value("fatigue", day) - 1.0, 0.0),
        1.2 * burden,
        0.5 * burden + 0.1,
        1.5 * float(p.value("inflammation", day) > 1.0) + 0.05,
        0.5 * p.copd + 0.4 * p.heart_failure + 0.6 * burden,
    ])


def _phone_events(p: _Patient, diagnosis_day: int, excluded: set[int],
                  rng: np.random.Generator) -> list[NoteEvent]:
    """Telephone and portal encounters other than result calls (never on an ``excluded`` day)."""

    lo, hi = PHONE_MULT_CLIP
    mult = float(np.clip(np.exp(0.25 * p.B + 0.20 * p.F + 0.10 * p.ses + rng.normal(0.0, 0.35)), lo, hi))
    rate = np.where(DAYS < diagnosis_day, PHONE_RATE_PRE, PHONE_RATE_POST) * mult
    hits = rng.random(DAYS.size) < rate
    portal = 1.3 * math.exp(-0.35 * p.ses - 0.03 * (p.age - 65.0))
    out = []
    for day in (int(d) for d in DAYS[hits]):
        if day > -1 or day in excluded:
            continue
        symptoms = _symptom_weights(p, day)
        after = day >= diagnosis_day
        weights = np.array([
            0.5 + 0.8 * float(symptoms.sum()),                                      # triage
            0.9 * float(p.medication_count > 0),                                     # refill
            0.7 + 1.5 * p.transport,                                                 # scheduling
            (0.15 + 1.2 * p.financial + 0.6 * p.medicaid) * (1.0 if after else 0.4),  # financial
            portal,                                                                  # portal message
        ])
        kind = ("triage", "refill", "scheduling", "financial", "portal")[
            int(rng.choice(5, p=weights / weights.sum()))]
        if kind == "portal":
            # A symptom from that day's latent state, or an everyday question.
            share = float(symptoms.sum())
            if rng.random() < share / (share + 1.5):
                topic = TRIAGE_SYMPTOMS[int(rng.choice(len(TRIAGE_SYMPTOMS), p=symptoms / share))]
            else:
                topic = str(rng.choice(PORTAL_TOPICS))
            out.append(NoteEvent(day, "portal", reason="portal message", detail=topic))
            continue
        detail = ""
        if kind == "triage":
            detail = TRIAGE_SYMPTOMS[int(rng.choice(len(TRIAGE_SYMPTOMS), p=symptoms / symptoms.sum()))]
        elif kind == "scheduling":
            detail = ("transportation" if p.transport and rng.random() < 0.6
                      else str(rng.choice(["reschedule", "confirmation", "missed visit"])))
        elif kind == "financial":
            detail = ("copay" if p.financial and rng.random() < 0.6
                      else str(rng.choice(["prior authorization", "coverage question"])))
        out.append(NoteEvent(day, "telephone", reason=kind, detail=detail))
    return out


def _free_days(lo: int, hi: int, taken: set[int]) -> list[int]:
    return [d for d in range(lo, hi + 1) if d not in taken]


def _patient_record(p: _Patient, context: ContextSpec, rng: np.random.Generator, *,
                    with_pros: bool) -> PatientRecord:
    out = PatientRecord(weight_loss_pct=p.weight_loss_pct)
    visits = _visit_days(p.B, p.ses, p.outside_care, rng)
    final = visits[-1]
    first_oncology = next((d for d in visits if d >= -150), visits[0])
    out.first_oncology, out.final_visit = first_oncology, final
    report_days = report_note_days(context, first_oncology, rng)
    diagnosis_day = min(report_days.values()) if report_days else first_oncology
    out.diagnosis_day = diagnosis_day

    # Telephone and portal encounters; a triage call raises the next day's emergency-visit odds.
    visit_set = set(visits)
    phone = _phone_events(p, diagnosis_day, visit_set, rng)
    triage_on = {e.day: e.detail for e in phone if e.reason == "triage"}

    # Acute ED rate increases with frailty, burden, and access barriers (poor outpatient control).
    mu = 0.55 / 365 * np.exp(0.45 * p.F + 0.45 * p.B + 0.20 * p.ses + 0.8 * p.paths["burden"])
    for day in triage_on:
        if day + 1 <= -1:
            mu[day + 1 + 365] += TRIAGE_ED_BUMP
    ed_candidates = [d for d in _ed_days(mu, rng) if d not in visit_set]

    # Admissions from the ED; later ED and outpatient visits inside a stay do not happen. A stay never spans
    # the consultation, the final visit, the diagnosis day, or a diagnostic report's day.
    ed_days: list[int] = []
    stays: dict[int, int] = {}  # admission day -> discharge day
    inpatient_days: set[int] = set()
    anchors = {first_oncology, final, diagnosis_day, *(int(d) for d in report_days.values())}
    for d in ed_candidates:
        if d in inpatient_days or any(a <= d <= b for a, b in stays.items()):
            continue
        ed_days.append(d)
        if d <= -10 and rng.random() < min(0.75, 0.38 + 0.12 * p.F + 0.08 * p.B):
            los = int(rng.integers(3, 8))
            discharge = min(-2, d + los)
            if discharge > d and not any(d <= a <= discharge for a in anchors):
                stays[d] = discharge
                inpatient_days.update(range(d + 1, discharge + 1))
    visits = [d for d in visits if d not in inpatient_days]
    lab_only = {d for d in visits if d not in (first_oncology, final) and rng.random() < LAB_ONLY_PROB}
    # Emergency and hospital days carry no telephone, portal, social-work follow-up, or interval imaging event.
    acute_days = inpatient_days | set(ed_days)
    phone = [e for e in phone if e.day not in acute_days]

    def cancer_codes(day: int) -> list[str]:
        return [context.icd10] if day >= diagnosis_day else []

    notes: list[NoteEvent] = []
    lab_days: set[int] = set()
    outpatient_lab_days: list[int] = []

    # Outpatient visits: labs, vitals, an encounter, and (unless lab-and-nurse only) a note.
    for day in visits:
        values = _panel_values(p, day, rng)
        is_final = day == final
        drew = False
        if day < first_oncology:
            # Primary care: a blood count or a metabolic panel now and then, never an LDH.
            p_cbc, p_cmp, p_bmp = PRIMARY_CARE_LAB_PROBS
            panels = [("CBC_DIFF", CBC_DIFF)] if rng.random() < p_cbc else []
            if rng.random() < p_cmp:
                panels.append(("CMP", CMP))
            elif rng.random() < p_bmp:
                panels.append(("BMP", BMP))
        else:
            panels = [("CBC_DIFF", CBC_DIFF)] if is_final or rng.random() < 0.9 else []
            if is_final or rng.random() < 0.7:
                panels.append(("CMP", CMP))
            elif rng.random() < 0.25:
                panels.append(("BMP", BMP))
            if is_final or rng.random() < 0.6:
                panels.append((LDH_PANEL, ("ldh",)))
        for panel, components in panels:
            out.labs.append(_lab_event(day, panel, components, values))
            drew = True
        if drew:
            lab_days.add(day)
            outpatient_lab_days.append(day)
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
        code, reason = _ed_reason(p, day, values, rng, triage_on.get(day - 1))
        out.vitals.append(_vitals(p, day, rng, "emergency", reason))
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
            out.vitals.append(_vitals(p, h_day, rng, "inpatient", reason, hospital_day=h_day - day + 1))
            kind = "discharge" if h_day == discharge else "inpatient_progress"
            notes.append(NoteEvent(h_day, kind, reason=reason, labs=True, vitals=kind == "inpatient_progress",
                                   hospital_day=h_day - day + 1))
        out.encounters.append({"day_from_index": int(discharge), "setting": "inpatient",
                               "icd10cm": [code, *cancer_codes(discharge)], "cpt": ["99238"]})

    # Nursing: intake with the consultation, a distress screen at the first follow-up, symptom visits at
    # later lab-and-nurse visits.
    notes.append(NoteEvent(first_oncology, "nursing", reason="intake"))
    follow_ups = sorted(n.day for n in notes if n.note_type == "progress")
    if follow_ups and rng.random() < NURSING_DISTRESS_PROB:
        notes.append(NoteEvent(follow_ups[0], "nursing", reason="distress screen"))
    for day in sorted(d for d in lab_only if d > first_oncology):
        nursing = sum(n.note_type == "nursing" for n in notes)
        if nursing < MAX_NURSING_NOTES and rng.random() < NURSING_SYMPTOM_VISIT_PROB:
            weights = _symptom_weights(p, day)
            symptom = TRIAGE_SYMPTOMS[int(rng.choice(len(TRIAGE_SYMPTOMS), p=weights / weights.sum()))]
            notes.append(NoteEvent(day, "nursing", reason="symptom visit", detail=symptom, vitals=True))

    # Social work: an assessment at an oncology visit, then follow-ups on later days.
    a, b, c = SW_ASSESSMENT
    if rng.random() < float(expit(a + b * p.ses + c * p.limited_support)):
        oncology_days = [first_oncology, *follow_ups]
        assessed = int(rng.choice(oncology_days))
        notes.append(NoteEvent(assessed, "social_work", reason="psychosocial assessment"))
        d0, d1 = SW_FOLLOWUPS
        k = min(MAX_SW_FOLLOWUPS, int(rng.poisson(d0 + d1 * p.ses)))
        free = _free_days(assessed + 1, -1, acute_days)
        for day in sorted(int(d) for d in rng.choice(free, size=min(k, len(free)), replace=False)) if free else []:
            topic = "barrier follow-up" if p.ses > 0 and rng.random() < 0.6 else "resource referral"
            notes.append(NoteEvent(day, "social_work", reason=topic))

    # Interval imaging after the consultation.
    k = min(MAX_INTERVAL_IMAGING, int(rng.poisson(INTERVAL_IMAGING_MEAN * math.exp(0.3 * p.B))))
    free = _free_days(first_oncology + 10, -2, acute_days)
    imaging_days = sorted(int(d) for d in rng.choice(free, size=min(k, len(free)), replace=False)) if free else []
    for day in imaging_days:
        notes.append(NoteEvent(day, "interval_imaging"))

    # Result notification calls after outpatient lab days and interval imaging.
    phone_days = {e.day for e in phone}
    p_pre, p_post, p_img = RESULT_CALL_PROBS
    sources = [(d, "labs", p_pre if d < first_oncology else p_post) for d in outpatient_lab_days]
    sources += [(d, "imaging", p_img) for d in imaging_days]
    for source_day, kind, prob in sorted(sources):
        if rng.random() >= prob:
            continue
        day = source_day + int(rng.integers(1, 4))
        if day > -1 or day in acute_days or day in phone_days or day in visit_set:
            continue
        phone.append(NoteEvent(day, "telephone", reason="result", detail=kind, ref_day=int(source_day)))
        phone_days.add(day)
    notes.extend(phone)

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


def contact_features(record: PatientRecord) -> dict[str, float]:
    """``CONTACT_FEATURES`` of a record: telephone, portal, nursing, and social-work cadence."""

    def days(match) -> list[int]:
        return [n.day for n in record.notes if match(n)]

    phone = days(lambda n: n.note_type in PHONE_NOTE_TYPES)
    triage = days(lambda n: n.note_type == "telephone" and n.reason == "triage")
    portal = days(lambda n: n.note_type == "portal")
    nursing = days(lambda n: n.note_type == "nursing")
    social = days(lambda n: n.note_type == "social_work")
    recent_triage = [d for d in triage if d >= -180]
    return {
        "phone_contact_count_180": float(sum(d >= -180 for d in phone)),
        "triage_call_count_90": float(sum(d >= -90 for d in triage)),
        "portal_message_count_180": float(sum(d >= -180 for d in portal)),
        "nursing_contact_count_180": float(sum(d >= -180 for d in nursing)),
        "social_work_note_count_180": float(sum(d >= -180 for d in social)),
        "days_since_triage_call": float(-max(recent_triage)) if recent_triage else 180.0,
    }


def documented_note_values(record: PatientRecord) -> dict[str, float]:
    """What a notes-only record documents: latest note-stated labs, ECOG, weight, and note cadence."""

    row: dict[str, float] = {}
    for lab, day in latest_lab_days(record).items():
        row[lab] = record.labs_on(day)[LABS[lab].component]
    row["ecog"] = float(record.ecog_by_day[record.final_visit])
    row["weight_kg"] = float(record.vital_on(record.final_visit)["weight_kg"])
    row["note_count_180"], row["note_burst_14d"] = note_cadence(record.delivered_note_days())
    row.update(contact_features(record))
    return row


def observed_features(table: pd.DataFrame, patients: list[PatientRecord]) -> pd.DataFrame:
    """Latest observed clinical values, L-class features, presence/burst features, and PRO-only features."""

    rows = []
    for i, rec in enumerate(patients):
        row: dict[str, float] = {}
        for lab, day in latest_lab_days(rec).items():
            row[lab] = rec.labs_on(day)[LABS[lab].component]
        weights = [(e["day_from_index"], e["weight_kg"]) for e in rec.vitals]
        row["weight_kg"] = weights[-1][1]
        row["weight_loss_pct"] = weight_loss_pct_on(rec.weight_loss_pct, rec.final_visit)
        row["weight_loss"] = row["weight_loss_pct"] > WEIGHT_LOSS_THRESHOLD
        row["ecog"] = float(rec.ecog_by_day[rec.final_visit])

        age, male = float(table["age"].iat[i]), bool(table["male"].iat[i])
        weight_by_day = dict(weights)
        creat = _window(rec.lab_series("creatinine"), -180, -1)
        points = [(d, float(creatinine_clearance(age, weight_by_day[d], v, male))) for d, v in creat
                  if d in weight_by_day]
        if len(points) >= 2 and points[-1][0] > points[0][0]:
            days, crcl = np.array(points).T
            row["crcl_slope_180"] = float(np.polyfit(days / 30.0, crcl, 1)[0])
        else:
            row["crcl_slope_180"] = 0.0
        row["ed_visits_90"] = float(sum(e["setting"] == "emergency" and e["day_from_index"] >= -90
                                        for e in rec.encounters))

        # PRO-CTCAE clinical & informative-dropout features (gracefully handling 0-PRO patients).
        fat_s = _pro_item_series(rec.pros, "fatigue", "severity")
        pain_s = _pro_item_series(rec.pros, "general_pain", "severity")
        dysp_s = _pro_item_series(rec.pros, "shortness_of_breath", "severity")
        app_s = _pro_item_series(rec.pros, "decreased_appetite", "severity")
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

        pro_days = sorted({int(e["day_from_index"]) for e in rec.pros})
        pro_last_60 = sum(1 for d in pro_days if -60 <= d <= -1)
        pro_prev_120 = sum(1 for d in pro_days if -180 <= d < -60)
        row["pro_dropoff_60d"] = float(pro_last_60 - pro_prev_120 / 2.0)
        row["pro_burst_14d"] = float(max_window_count(pro_days, 14.0))
        outpatient_days = {int(e["day_from_index"]) for e in rec.encounters if e["setting"] == "outpatient"}
        row["pro_completion_rate"] = float(min(2.0, len(pro_days) / float(len(outpatient_days) + 4)))
        row["has_pro_modality"] = 1.0 if pro_days else 0.0
        recent_pros = [d for d in pro_days if -180 <= d <= -1]
        row["pro_count_180"] = float(len(recent_pros))
        row["pro_recency_days"] = float(-recent_pros[-1]) if recent_pros else 180.0

        recent = _window(weights, -180, -1)
        row["weight_change_180"] = 100.0 * (recent[-1][1] - recent[0][1]) / recent[0][1] if len(recent) >= 2 else 0.0
        ldh = rec.lab_series("ldh")
        late, early = _window(ldh, -60, -1), _window(ldh, -180, -61)
        row["ldh_jump_60"] = (float(np.log(np.mean([v for _, v in late])) - np.log(np.mean([v for _, v in early])))
                              if late and early else 0.0)
        plt = _window(rec.lab_series("platelets"), -180, -1)
        row["platelet_nadir_180"] = float(min(v for _, v in plt)) if plt else row["platelets"]
        anc = [v for _, v in _window(rec.lab_series("neutrophils_abs"), -180, -1)]
        row["anc_cv_180"] = float(np.std(anc) / np.mean(anc)) if len(anc) >= 2 else 0.0
        inpatient = [e["day_from_index"] for e in rec.encounters if e["setting"] == "inpatient"]
        row["days_since_discharge"] = float(-max(inpatient)) if inpatient else np.nan

        # Within-modality lab burstiness & cadence acceleration
        lab_days = sorted({int(e["day_from_index"]) for e in rec.labs})
        row["lab_burst_14d"] = float(max_window_count(lab_days, 14.0))
        lab_30 = sum(1 for d in lab_days if -30 <= d <= -1)
        lab_prev_150 = sum(1 for d in lab_days if -180 <= d < -30)
        row["lab_cadence_ratio"] = float((lab_30 + 0.5) / (lab_prev_150 / 5.0 + 0.5))

        # Note cadence & cross-modal co-bursting over every delivered note and {labs, vitals,
        # encounters}, excluding PROs so P3_cross is the same on longitudinal and longitudinal_no_pros.
        vit_days = sorted({int(e["day_from_index"]) for e in rec.vitals})
        enc_days = sorted({int(e["day_from_index"]) for e in rec.encounters})
        note_days = rec.delivered_note_days()
        row["note_count_180"], row["note_burst_14d"] = note_cadence(note_days)
        row.update(contact_features(rec))
        xm_days = [*lab_days, *vit_days, *enc_days, *sorted(set(note_days))]
        row["cross_modal_burst_7d"] = float(max_window_count(xm_days, 7.0))
        rows.append(row)
    return pd.DataFrame(rows, index=table.index)


def _simulate(context: ContextSpec, n: int, rng: np.random.Generator, *,
              with_pros: bool, documentation_rng: np.random.Generator | None) -> tuple[pd.DataFrame, list[PatientRecord]]:
    table = sample_traits(context, n, rng).table
    paths = _latent_paths(table, context, rng)
    patients = [_patient_record(_Patient(paths, table, i), context, rng, with_pros=with_pros) for i in range(n)]
    # The raw process remains available for calibration of the core event simulator.
    if documentation_rng is not None:
        for patient in patients:
            apply_source(patient, draw_documentation(documentation_rng), documentation_rng)
    return table, patients


def sample_longitudinal(context: ContextSpec, n: int, rng: np.random.Generator, *,
                        documentation_rng: np.random.Generator | None = None) -> RecordWorld:
    """Records of a ``longitudinal`` corpus: notes plus the four structured modalities."""

    table, patients = _simulate(context, n, rng, with_pros=True, documentation_rng=documentation_rng)
    observed = observed_features(table, patients)
    for column in observed.columns:
        table[column] = observed[column].to_numpy()
    add_derived(table)
    return RecordWorld(context=context, table=table, generator="longitudinal", patients=patients)


#: Columns only the structured modalities document (a ``notes_only`` table has none of them).
STRUCTURED_ONLY_COLUMNS = tuple(dict.fromkeys(
    c for c in (*LONGITUDINAL_FEATURES, *PRESENCE_FEATURES, *PRO_ONLY_FEATURES)
    if c not in ("note_count_180", "note_burst_14d")))


def notes_only_table(table: pd.DataFrame, patients: list[PatientRecord]) -> pd.DataFrame:
    """The ``notes_only`` table of simulated patients: what their notes state.

    ``table`` is a ``longitudinal`` table (or a trait table) of the same
    patients in order. Labs, ECOG, weight, and the six-month weight-loss
    percentage become the values the notes state (the final oncology note
    states the weight and, when documented, the percentage on its day), the
    note-cadence and contact columns count the notes, structured-only summaries
    are dropped, and the derived columns are recomputed. The weight-loss
    deficit is the one the final oncology note states (the loss on its day
    above 5%), consistent with the percentage.
    """

    if len(table) != len(patients):
        raise ValueError(f"{len(table)} rows for {len(patients)} records")
    out = table.drop(columns=[c for c in STRUCTURED_ONLY_COLUMNS if c in table.columns]).copy()
    documented = pd.DataFrame([documented_note_values(record) for record in patients], index=out.index)
    for column in documented.columns:
        out[column] = documented[column].to_numpy()
    out["weight_loss_pct"] = [weight_loss_pct_on(record.weight_loss_pct, record.final_visit) for record in patients]
    out["weight_loss"] = out["weight_loss_pct"].to_numpy() > WEIGHT_LOSS_THRESHOLD
    add_derived(out)
    return out


def sample_notes_only(context: ContextSpec, n: int, rng: np.random.Generator, *,
                      documentation_rng: np.random.Generator | None = None) -> RecordWorld:
    """Records of a ``notes_only`` corpus: the same record simulation, documented by the notes alone.

    The table's labs, ECOG, and weight are the values the notes state, and its
    note-cadence and contact columns count the delivered notes; no structured-modality
    summary exists. A ``notes_only`` corpus is derived from a ``longitudinal``
    one (``notes_only_table``); this sampler simulates without PRO forms, which
    no notes-only column reads.
    """

    table, patients = _simulate(context, n, rng, with_pros=False, documentation_rng=documentation_rng)
    return RecordWorld(context=context, table=notes_only_table(table, patients), generator="notes_only",
                       patients=patients)


def sample_records(generator: str, context: ContextSpec, n: int, rng: np.random.Generator, *,
                   documentation_rng: np.random.Generator) -> RecordWorld:
    """Simulated records of a generator with notes (``longitudinal`` corpora are rendered from them)."""

    if generator == "notes_only":
        return sample_notes_only(context, n, rng, documentation_rng=documentation_rng)
    if generator == "longitudinal":
        return sample_longitudinal(context, n, rng, documentation_rng=documentation_rng)
    raise ValueError(f"{generator!r} has no simulated note records")


def _with_deltas(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    previous = None
    for event in sorted(events, key=lambda e: e["day_from_index"]):
        day = int(event["day_from_index"])
        out.append({**event, "day_from_index": day,
                    "delta_years": None if previous is None else (day - previous) / DAYS_PER_YEAR})
        previous = day
    return out


def modality_columns(world: RecordWorld, i: int) -> dict[str, list[dict[str, Any]]]:
    """The structured modality columns of patient ``i`` (``notes`` is added after rendering)."""

    rec = world.patients[i]
    return {
        "labs": _with_deltas(rec.labs),
        "encounters": _with_deltas(rec.encounters),
        "vitals": _with_deltas(rec.vitals),
        "pros": _with_deltas(rec.pros),
    }
