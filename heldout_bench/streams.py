"""Longitudinal five-stream generator (spec section 3, 2026-12-09).

Static traits (demographics, comorbidities, deficits, SES/access barriers,
partially documented history, disease features, latent factors) come from
``world.sample_world``. Over days -365 to 0 a daily latent state evolves:
Gompertz tumor burden with an optional change point (and an LDH step at it),
creatinine drift with acute kidney injury episodes, marrow (hemoglobin,
platelets, neutrophils), cachexia (weight, albumin), and Ornstein-Uhlenbeck
inflammation.

Observation cadence reflects both clinical severity and access barriers plus
independent MCAR variation:
* Outpatient visits follow an inhomogeneous Poisson process coupled to tumor
  burden (+), SES/access barriers (-), fragmented outside care (-), and MCAR
  scheduling variation, with occasional short monitoring bursts.
* ED visits follow a self-exciting process; admissions emit daily inpatient
  ``CBC_DIFF``, ``BMP``, and ``vitals`` across the hospital stay (3–7 days),
  generating true ``delta_days = 1`` bursts and cross-modal co-bursting.
* PRO-CTCAE completion reflects frailty (-), burden (-), fatigue (-), SES
  barriers (-), and independent MCAR dropout, including 0-PRO patients and
  informative recent drop-off.
* Notes fall on the first oncology visit, a burden/access/MCAR subset of later
  visits, and the final visit, plus pathology and imaging reports before the
  first note; note cadence (``note_count_180``, ``note_burst_14d``) and
  ``cross_modal_burst_7d`` count every one of these delivered notes.

Every mechanism input is a function of the observed streams and notes only, so
primary cells (including partial-stream ``longitudinal_no_pros`` and
``pros_only`` views) stay causally identified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from heldout_bench.contexts import ContextSpec
from heldout_bench.scaffold import (
    AGE_TERMS,
    ECOG_TERMS,
    FEMALE_PATTERNS,
    LAB_LABELS,
    MALE_PATTERNS,
    NEUROPATHY_TERMS,
    Fact,
    NotePlan,
    NoteSpec,
    _distractors,
    _style,
    binary_facts,
    feature_fact,
    fmt,
    insurance_fact,
    medication_text,
    mnar_fact,
    numeric_check,
)
from heldout_bench.schema import LAB_UNITS, PRO_INSTRUMENT, PRO_ITEMS, RECALL_DAYS
from heldout_bench.world import (
    COMORBIDITIES,
    DEFICITS,
    LABS,
    SES_BINARY,
    World,
    add_derived,
    creatinine_clearance,
    max_window_count,
    note_cadence,
    report_note_days,
    sample_world,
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
#: The eight core labs by stream component.
CORE_COMPONENTS = {spec.component: lab for lab, spec in LABS.items()}
COMORBIDITY_ICD = {"diabetes": "E11.9", "heart_failure": "I50.9", "copd": "J44.9", "ckd": "N18.30",
                   "prior_mi": "I25.2", "hearing_loss": "H91.93"}
ED_REASONS = (("R50.9", "fever"), ("R06.02", "shortness of breath"), ("R10.9", "abdominal pain"),
              ("R55", "syncope"), ("N17.9", "acute kidney injury"), ("R53.83", "fatigue"),
              ("D70.9", "neutropenia"), ("R11.2", "nausea and vomiting"))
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
class PatientStreams:
    """One patient's observed events (days relative to index, all <= -1)."""

    labs: list[dict[str, Any]] = field(default_factory=list)
    vitals: list[dict[str, Any]] = field(default_factory=list)
    pros: list[dict[str, Any]] = field(default_factory=list)
    encounters: list[dict[str, Any]] = field(default_factory=list)
    outpatient_days: list[int] = field(default_factory=list)
    #: Days of the clinical (consult, progress, nursing) notes.
    note_days: list[int] = field(default_factory=list)
    #: Days of the pathology and imaging reports (before the first clinical note).
    report_days: dict[str, int] = field(default_factory=dict)
    ecog_by_day: dict[int, int] = field(default_factory=dict)

    def delivered_note_days(self) -> list[int]:
        """Days of every note the corpus delivers (clinical notes and reports)."""

        return sorted([*self.note_days, *self.report_days.values()])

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
class LongitudinalWorld(World):
    patients: list[PatientStreams] = field(default_factory=list)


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

    # Cachexia: linear loss of the documented six-month percentage over days -180..0.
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
    days = [int(d) for d, u in zip(DAYS, rng.random(DAYS.size)) if u < intensity[d + 365] and d <= -1]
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
    decay = np.exp(-1 / 20.0)
    for t, day in enumerate(DAYS[:-1]):
        excitation *= decay
        if rng.random() < min(0.5, mu[t] + excitation):
            events.append(int(day))
            excitation += 0.4 / 20.0
    return events


def _value(paths: dict[str, np.ndarray], name: str, i: int, day: int) -> float:
    return float(paths[name][i, day + 365])


def _panel_values(paths: dict[str, np.ndarray], table: pd.DataFrame, i: int, day: int,
                  rng: np.random.Generator) -> dict[str, float]:
    """Observed values of every component on one day."""

    def noisy(name: str, scale: float, mult: bool = True) -> float:
        base = _value(paths, name, i, day)
        return base * np.exp(rng.normal(0, scale)) if mult else base + rng.normal(0, scale)

    infl = _value(paths, "inflammation", i, day)
    anc = noisy("anc", 0.08)
    lymph = 1.6 * np.exp(-0.3 * infl + rng.normal(0, 0.2))
    hgb = noisy("hemoglobin", 0.25, mult=False)
    creat = noisy("creatinine", 0.05)
    values = {
        "neutrophils_abs": anc, "lymphocytes_abs": lymph, "wbc": anc + lymph + 0.8 + rng.normal(0, 0.2),
        "hemoglobin": hgb, "hematocrit": 3.0 * hgb + rng.normal(0, 1.0), "platelets": noisy("platelets", 0.06),
        "sodium": 139 + rng.normal(0, 2.5), "potassium": 4.2 + rng.normal(0, 0.35),
        "chloride": 103 + rng.normal(0, 2.5), "co2": 25 + rng.normal(0, 2.0),
        "bun": 15.0 * creat / 0.9 * np.exp(rng.normal(0, 0.15)), "creatinine": creat,
        "glucose": 100 + 30 * float(table["diabetes"].iat[i]) + rng.normal(0, 18),
        "calcium": 9.3 + rng.normal(0, 0.35), "albumin": noisy("albumin", 0.12, mult=False),
        "bilirubin": noisy("bilirubin", 0.08), "alt": noisy("alt", 0.10),
        "ldh": noisy("ldh", 0.05), "alp": 90 * np.exp(0.3 * _value(paths, "burden", i, day) + rng.normal(0, 0.2)),
    }
    values["ast"] = values["alt"] * np.exp(rng.normal(0.05, 0.15))
    clips = {"albumin": (1.8, 5.2), "hemoglobin": (6.5, 17.5), "creatinine": (0.4, 6.0),
             "platelets": (5, 900), "neutrophils_abs": (0.1, 25), "bilirubin": (0.1, 15), "alt": (5, 400),
             "ldh": (90, 3000)}
    out = {}
    for name, value in values.items():
        lo, hi = clips.get(name, (0.0, 1e6))
        out[name] = float(np.round(np.clip(value, lo, hi), COMPONENT_DECIMALS[name]))
    return out


def _lab_event(day: int, panel: str, components: tuple[str, ...], values: dict[str, float]) -> dict[str, Any]:
    results = [{"component": c, "value": values[c], "unit": "U/L" if c == "ldh" else LAB_UNITS[c]}
               for c in components]
    return {"day_from_index": int(day), "panel": panel, "results": results}


def _vitals(paths: dict[str, np.ndarray], i: int, day: int, rng: np.random.Generator,
            setting: str) -> dict[str, Any]:
    infl = _value(paths, "inflammation", i, day)
    acute = setting in ("emergency", "inpatient")
    return {
        "day_from_index": int(day),
        "weight_kg": float(np.round(_value(paths, "weight", i, day) + rng.normal(0, 0.3), 1)),
        "temperature_c": float(np.round(36.8 + 0.15 * infl + (0.8 if acute else 0) * rng.random()
                                        + rng.normal(0, 0.2), 1)),
        "systolic_mmhg": int(np.round(124 + rng.normal(0, 14))),
        "diastolic_mmhg": int(np.round(76 + rng.normal(0, 9))),
        "pulse_bpm": int(np.round(78 + 4 * infl + (10 if acute else 0) + rng.normal(0, 9))),
        "respirations_per_min": int(np.round(16 + rng.normal(0, 2))),
        "spo2_pct": int(np.clip(np.round(97 - (2 if acute else 0) + rng.normal(0, 1.5)), 85, 100)),
    }


def _pro_form(paths: dict[str, np.ndarray], table: pd.DataFrame, i: int, day: int,
              rng: np.random.Generator) -> dict[str, Any]:
    burden = _value(paths, "burden", i, day)
    fatigue = _value(paths, "fatigue", i, day)
    copd = float(table["copd"].iat[i])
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
        ("decreased_appetite", "severity"): 1.2 * burden + 0.02 * float(table["weight_loss_pct"].iat[i]) - 0.4,
        ("decreased_appetite", "interference"): 1.0 * burden - 0.6,
    }
    responses = []
    for symptom, attribute in PRO_ITEMS:
        score = int(np.clip(np.round(latents[(symptom, attribute)] + 1.0 + rng.normal(0, 0.5)), 0, 4))
        responses.append({"symptom": symptom, "attribute": attribute, "score": score})
    return {"day_from_index": int(day), "instrument": PRO_INSTRUMENT, "recall_days": RECALL_DAYS,
            "responses": responses}


def _patient_streams(paths: dict[str, np.ndarray], table: pd.DataFrame, context: ContextSpec, i: int,
                     rng: np.random.Generator) -> PatientStreams:
    out = PatientStreams()
    F = float(table["latent_frailty"].iat[i])
    B = float(table["latent_burden"].iat[i])
    ses_score = int(table["ses_barrier_score"].iat[i]) if "ses_barrier_score" in table.columns else 0
    outside_care = bool(table["outside_fragmented_care"].iat[i]) if "outside_fragmented_care" in table.columns else False

    visits = _visit_days(B, ses_score, outside_care, rng)
    visit_set = set(visits)
    final = visits[-1]
    # Acute ED rate increases with frailty, burden, and access barriers (poor outpatient control).
    mu = 0.55 / 365 * np.exp(0.45 * F + 0.45 * B + 0.20 * ses_score + 0.8 * paths["burden"][i])
    ed = [d for d in _ed_days(mu, rng) if d not in visit_set]
    comorbidity_codes = [code for name, code in COMORBIDITY_ICD.items() if bool(table[name].iat[i])]

    events: list[tuple[int, int, str]] = [(d, 0, "outpatient") for d in visits]
    events += [(d, 1, "emergency") for d in ed]
    inpatient_stay_days: set[int] = set()
    discharge_days_seen: set[int] = set()
    for d in ed:
        if d <= -10 and rng.random() < min(0.75, 0.38 + 0.12 * F + 0.08 * B):
            los = int(rng.integers(3, 8))
            discharge = min(-2, d + los)
            if discharge > d and discharge not in visit_set and discharge not in discharge_days_seen:
                discharge_days_seen.add(discharge)
                events.append((discharge, 2, "inpatient"))
                for h_day in range(d + 1, discharge + 1):
                    if h_day not in visit_set:
                        inpatient_stay_days.add(h_day)

    first_oncology = next((d for d in visits if d >= -150), visits[0])
    lab_vital_days_seen: set[int] = set()

    for day, _, setting in sorted(events):
        values = _panel_values(paths, table, i, day, rng)
        if setting == "outpatient":
            is_final = day == final
            if is_final or rng.random() < 0.9:
                out.labs.append(_lab_event(day, "CBC_DIFF", CBC_DIFF, values))
            if is_final or rng.random() < 0.7:
                out.labs.append(_lab_event(day, "CMP", CMP, values))
            elif rng.random() < 0.25:
                out.labs.append(_lab_event(day, "BMP", BMP, values))
            if is_final or rng.random() < 0.6:
                out.labs.append(_lab_event(day, LDH_PANEL, ("ldh",), values))
            out.vitals.append(_vitals(paths, i, day, rng, setting))
            lab_vital_days_seen.add(day)
            cpt = "99205" if day == first_oncology else str(rng.choice(["99214", "99215"]))
            out.encounters.append({"day_from_index": int(day), "setting": "outpatient",
                                   "icd10cm": [context.icd10, *comorbidity_codes], "cpt": [cpt]})
            out.outpatient_days.append(day)
        elif setting == "emergency":
            out.labs.append(_lab_event(day, "CBC_DIFF", CBC_DIFF, values))
            out.labs.append(_lab_event(day, "BMP", BMP, values))
            out.vitals.append(_vitals(paths, i, day, rng, setting))
            lab_vital_days_seen.add(day)
            code, _ = ED_REASONS[int(rng.integers(len(ED_REASONS)))]
            out.encounters.append({"day_from_index": int(day), "setting": "emergency",
                                   "icd10cm": [code, context.icd10], "cpt": [str(rng.choice(["99284", "99285"]))]})
        else:
            code, _ = ED_REASONS[int(rng.integers(len(ED_REASONS)))]
            out.encounters.append({"day_from_index": int(day), "setting": "inpatient",
                                   "icd10cm": [code, context.icd10], "cpt": ["99238"]})

    # Emit daily inpatient CBC_DIFF + BMP + vitals across hospital stays (true delta=1 bursts).
    for h_day in sorted(inpatient_stay_days):
        if h_day in lab_vital_days_seen:
            continue
        values = _panel_values(paths, table, i, h_day, rng)
        out.labs.append(_lab_event(h_day, "CBC_DIFF", CBC_DIFF, values))
        out.labs.append(_lab_event(h_day, "BMP", BMP, values))
        out.vitals.append(_vitals(paths, i, h_day, rng, "inpatient"))
        lab_vital_days_seen.add(h_day)

    out.labs.sort(key=lambda e: e["day_from_index"])
    out.vitals.sort(key=lambda e: e["day_from_index"])
    out.encounters.sort(key=lambda e: e["day_from_index"])

    # Informative + MCAR PRO-CTCAE completion & drop-off (including 0-PRO patients).
    p_no_pro_info = float(expit(-2.45 + 0.55 * ses_score + 0.25 * F))
    mcar_no_pro = rng.random() < 0.08
    if (not mcar_no_pro) and (rng.random() >= p_no_pro_info):
        pat_mcar = float(rng.normal(0.0, 0.70))
        # Candidate PRO days: outpatient visits plus biweekly home portal check-ins in [-175, -1].
        portal_days = [int(d) for d in range(-175, 0, 14) if d not in visit_set]
        cand_days = sorted(set(visits) | set(portal_days))
        for day in cand_days:
            fat_d = _value(paths, "fatigue", i, day)
            if day < -60:
                p_comp = float(expit(0.65 - 0.22 * ses_score + pat_mcar))
            else:
                p_comp = float(
                    expit(0.45 - 0.55 * F - 0.45 * B - 0.28 * ses_score - 0.60 * float(fat_d > 2.2) + pat_mcar)
                )
            if rng.random() < p_comp:
                out.pros.append(_pro_form(paths, table, i, day, rng))
        out.pros.sort(key=lambda e: e["day_from_index"])

    # Notes: first oncology visit (consult), a burden/access/MCAR subset of intermediate visits, and final visit.
    later = [d for d in visits if first_oncology < d < final]
    if later:
        keep_prob = float(np.clip(0.50 + 0.14 * B - 0.10 * ses_score + rng.normal(0.0, 0.15), 0.10, 0.92))
        picks = [int(d) for d in later if rng.random() < keep_prob]
        if len(picks) > 5:
            picks = sorted(int(d) for d in rng.choice(picks, size=5, replace=False))
    else:
        picks = []
    out.note_days = sorted({first_oncology, *picks, final})
    for day in out.note_days:
        out.ecog_by_day[day] = int(np.clip(np.round(_value(paths, "ecog", i, day)), 0, 4))
    out.report_days = report_note_days(context, out.note_days[0], rng)
    return out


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


def observed_features(table: pd.DataFrame, patients: list[PatientStreams]) -> pd.DataFrame:
    """Latest observed clinical values, L-class features, presence/burst features, and PRO-only features."""

    rows = []
    for i, streams in enumerate(patients):
        row: dict[str, float] = {}
        for component, lab in CORE_COMPONENTS.items():
            row[lab] = streams.lab_series(component)[-1][1]
        weights = [(e["day_from_index"], e["weight_kg"]) for e in streams.vitals]
        row["weight_kg"] = weights[-1][1]
        row["ecog"] = streams.ecog_by_day[streams.note_days[-1]]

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

        # Note cadence & cross-modal co-bursting over every delivered note (clinical notes and
        # reports) and {labs, vitals, encounters}, excluding PROs so P3_cross is the same on
        # longitudinal and longitudinal_no_pros.
        vit_days = sorted({int(e["day_from_index"]) for e in streams.vitals})
        enc_days = sorted({int(e["day_from_index"]) for e in streams.encounters})
        note_days = streams.delivered_note_days()
        row["note_count_180"], row["note_burst_14d"] = note_cadence(note_days)
        xm_days = [*lab_days, *vit_days, *enc_days, *sorted(set(note_days))]
        row["cross_modal_burst_7d"] = float(max_window_count(xm_days, 7.0))
        rows.append(row)
    return pd.DataFrame(rows, index=table.index)


def sample_longitudinal(context: ContextSpec, n: int, rng: np.random.Generator) -> LongitudinalWorld:
    static = sample_world(context, n, rng, with_visits=False)
    table = static.table
    paths = _latent_paths(table, context, rng)
    patients = [_patient_streams(paths, table, context, i, rng) for i in range(n)]
    observed = observed_features(table, patients)
    for column in observed.columns:
        table[column] = observed[column].to_numpy()
    add_derived(table)
    return LongitudinalWorld(context=context, table=table, histories=[{} for _ in range(n)], patients=patients)


def _with_deltas(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    previous = None
    for event in sorted(events, key=lambda e: e["day_from_index"]):
        day = int(event["day_from_index"])
        out.append({**event, "day_from_index": day,
                    "delta_years": None if previous is None else (day - previous) / DAYS_PER_YEAR})
        previous = day
    return out


def stream_columns(world: LongitudinalWorld, i: int) -> dict[str, list[dict[str, Any]]]:
    """The structured stream columns of patient ``i`` (``notes`` is added after rendering)."""

    streams = world.patients[i]
    return {
        "labs": _with_deltas(streams.labs),
        "encounters": _with_deltas(streams.encounters),
        "vitals": _with_deltas(streams.vitals),
        "pros": _with_deltas(streams.pros),
    }


def build_longitudinal_plan(world: LongitudinalWorld, i: int, patient_id: str,
                            rng: np.random.Generator) -> NotePlan:
    """Notes on a subset of outpatient visits; every number equals the stream value that day."""

    context = world.context
    row = world.table.iloc[i]
    streams = world.patients[i]
    days = streams.note_days
    types = ["consult"] + ["progress"] * (len(days) - 1)
    if len(days) >= 3 and rng.random() < 0.4:
        types[int(rng.integers(1, len(days) - 1))] = "nursing"
    notes = [NoteSpec(index=-1, day=int(d), note_type=t, style=_style(rng))
             for d, t in zip(days, types)]
    consult, final = notes[0], notes[-1]

    consult.facts.append(Fact("demographics:age", "causal", "age", f"{int(row['age'])}-year-old",
                              numeric_check(row["age"], 0, AGE_TERMS)))
    consult.facts.append(Fact("demographics:sex", "causal", "male", "man" if row["male"] else "woman",
                              {"type": "pattern", "patterns": list(MALE_PATTERNS if row["male"] else FEMALE_PATTERNS)}))
    consult.facts.append(Fact("vitals:height", "causal", "height_cm", f"Height {int(row['height_cm'])} cm",
                              numeric_check(row["height_cm"], 0, ("height", "ht", "cm"))))

    latest_day = {lab: streams.lab_series(spec.component)[-1][0] for lab, spec in LABS.items()}
    last_weight_day = streams.vitals[-1]["day_from_index"]
    for note in notes:
        values = streams.labs_on(note.day)
        for lab, spec in LABS.items():
            if spec.component in values:
                value = values[spec.component]
                kind = "causal" if note.day == latest_day[lab] else "superseded"
                note.facts.append(Fact(f"lab:{lab}:{note.day}", kind, lab,
                                       f"{LAB_LABELS[lab]} {fmt(value, spec.decimals)} {spec.unit}",
                                       numeric_check(value, spec.decimals, spec.terms, unit=spec.unit, strict=True)))
        ecog = streams.ecog_by_day[note.day]
        note.facts.append(Fact(f"ecog:{note.day}", "causal" if note is final else "superseded", "ecog",
                               f"ECOG performance status {ecog}", numeric_check(ecog, 0, ECOG_TERMS, strict=True)))
    vital = streams.vital_on(final.day)
    final.facts.append(Fact("vitals:weight", "causal" if final.day == last_weight_day else "superseded",
                            "weight_kg", f"Weight {fmt(vital['weight_kg'], 1)} kg",
                            numeric_check(vital["weight_kg"], 1, ("weight", "wt", "kg"))))

    for item in COMORBIDITIES:
        consult.facts.append(binary_facts(item, bool(row[item.name]), "comorbidity"))
    grade = int(row["neuropathy_grade"])
    if grade == 0:
        consult.facts.append(Fact("comorbidity:neuropathy", "negation", "neuropathy_grade", "no peripheral neuropathy",
                                  {"type": "negated", "terms": list(NEUROPATHY_TERMS), "patterns": []}))
    else:
        roman = {1: "I", 2: "II", 3: "III"}[grade]
        consult.facts.append(Fact("comorbidity:neuropathy", "causal", "neuropathy_grade",
                                  f"grade {grade} peripheral neuropathy",
                                  {"type": "pattern",
                                   "patterns": [rf"grade\s*(?:{grade}|{roman})\b[^.\n]{{0,40}}neuropath",
                                                rf"neuropath[^.\n]{{0,40}}grade\s*(?:{grade}|{roman})\b"]}))
    consult.facts.append(Fact("history:medication_count", "causal", "medication_count",
                              medication_text(int(row['medication_count'])),
                              numeric_check(row["medication_count"], 0, ("medication", "medications", "meds",
                                                                          "prescription", "prescriptions"))))
    nursing = [n for n in notes if n.note_type == "nursing"]
    for item in DEFICITS:
        target = nursing[0] if nursing else notes[int(rng.integers(len(notes)))]
        target.facts.append(binary_facts(item, bool(row[item.name]), "deficit"))

    ses_target = nursing[0] if nursing else consult
    ses_target.facts.append(insurance_fact(str(row["insurance_tier"])))
    for item in SES_BINARY:
        ses_target.facts.append(binary_facts(item, bool(row[item.name]), "ses"))

    for name in ("pack_years", "alcohol_per_week", "weight_loss_pct"):
        if bool(row[f"doc_{name}"]):
            target = consult if name != "weight_loss_pct" else final
            target.facts.append(mnar_fact(name, float(row[name])))

    # Report days were sampled with the streams, so the note-cadence features count these notes.
    reports = {kind: NoteSpec(index=-1, day=int(day), note_type=kind, style=_style(rng))
               for kind, day in streams.report_days.items()}
    for spec in context.features:
        reports.get(spec.note_type, consult).facts.append(feature_fact(spec, row[spec.name]))

    all_notes = sorted([*notes, *reports.values()], key=lambda n: n.day)
    for index, note in enumerate(all_notes):
        note.index = index
        note.facts.extend(_distractors(note.note_type, rng))
    return NotePlan(patient_id=patient_id, cancer=context.cancer, setting=context.setting, notes=all_notes)
