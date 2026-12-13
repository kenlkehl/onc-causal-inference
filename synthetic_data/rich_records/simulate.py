"""Patient simulation: latent state, documented facts, the event timeline, and structured modalities.

Everything here is deterministic given the corpus seed, the cohort, and the patient index. Latent
quantities (burden, frailty, access, reserves, symptom paths, noise multipliers) stay in
:class:`Latent` and reach the record only through documented facts, structured values, and cadence.
Latent access acts only through the four documented access barriers.

The tissue diagnosis (the pathology report) is the diagnosis day: malignant ICD-10-CM coding and
the cancer in the problem lists start there. An initial workup study ordered by primary care may
precede it and names no diagnosis; the staging study follows it before the consultation. Weight
loss (more than 5% of body weight over six months) is evaluated on each note's day from the latent
weight path, and the documented column on the index day.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from . import vocab
from .cohorts import CohortSpec
from .contract import LAB_DECIMALS, PANEL_COMPONENTS, PRO_ATTRIBUTES, WINDOW_END, WINDOW_START

SYMPTOMS = ("fatigue", "pain", "nausea", "dyspnea", "appetite")
PRO_SYMPTOM = {
    "fatigue": "fatigue", "general_pain": "pain", "nausea": "nausea",
    "shortness_of_breath": "dyspnea", "decreased_appetite": "appetite",
}
DAYS = np.arange(WINDOW_START, WINDOW_END + 1)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def seed_entropy(*parts) -> list[int]:
    """Four 32-bit words from the SHA-256 of the parts, for ``numpy.random.SeedSequence``."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


@dataclass
class Latent:
    """Latent truth of one patient (written only to the oracle directory)."""

    burden: float
    frailty: float
    access: float
    renal_reserve: float
    marrow_reserve: float
    hepatic_involvement: int
    marrow_involvement: int
    portal_engagement: float
    pro_engagement: float
    early_diagnosis: int
    onset_day: int
    course_slope: float
    course_dip: float
    symptom_base: dict
    symptom_load: dict
    weight_loss_rate: float
    bmi: float
    mcar: dict
    weight_loss_pct_6mo: float = 0.0
    pro_enrolled: int = 0
    pro_home: int = 0
    pro_dropout_day: int | None = None


@dataclass
class Static:
    """Documented patient facts that hold over the whole record."""

    age: int
    male: int
    height_cm: int
    comorbidities: dict
    deficits: dict
    neuropathy_grade: int
    background: list
    medications: list
    allergies: list
    surgeries: list
    family_history: list
    occupation: str
    insurance: str
    insurance_tier: int
    barriers: dict
    smoking: str
    pack_years: int
    alcohol: str
    documentation: dict

    @property
    def ses_barrier_score(self) -> int:
        return int(self.insurance_tier == 2) + sum(self.barriers.values())

    @property
    def medication_count(self) -> int:
        return len(self.medications)


@dataclass
class Visit:
    """One dated event that may carry a note."""

    day: int
    kind: str
    subtype: str = ""
    stay: int = -1
    detail: dict = field(default_factory=dict)


@dataclass
class Stay:
    admit: int
    discharge: int
    complaint: str


@dataclass
class PatientSim:
    """A simulated patient before composition: facts, timeline, modalities, and latent truth."""

    cohort: CohortSpec
    index: int
    patient_id: int
    latent: Latent
    static: Static
    features: dict
    diagnosis_day: int
    consult_day: int
    visits: list
    stays: list
    labs: dict          # day -> {panel: {component: value}}
    vitals: dict        # day -> {field: value}
    encounters: list    # dicts in the row schema without delta_years
    pros: list          # (day, responses)
    symptoms: np.ndarray  # (len(SYMPTOMS), history_days) daily levels
    fever_days: set
    weights: np.ndarray   # daily latent weight (kg)

    @property
    def window_start(self) -> int:
        return -len(self.weights)

    def weight_loss_pct(self, day: int) -> float:
        """Percent loss of latent body weight over the 180 days before ``day``."""
        return weight_loss_pct_on(self.latent, self.static.height_cm, day)

    def weight_loss_on(self, day: int) -> int:
        """1 when the patient has lost more than 5% of body weight over the six months before ``day``."""
        return int(self.weight_loss_pct(day) > 5)


def weight_loss_pct_on(latent: Latent, height_cm: int, day: int) -> float:
    """Percent loss of latent body weight over the 180 days before ``day``."""
    ref = latent_weight(latent, height_cm, day - 180)
    return float(100 * (ref - latent_weight(latent, height_cm, day)) / ref)


def latent_weight(latent: Latent, height_cm: int, day) -> np.ndarray | float:
    """Latent body weight (kg) on ``day`` (array or scalar): loss accelerates after the disease onset."""
    w0 = latent.bmi * (height_cm / 100) ** 2
    since_onset = np.clip(np.asarray(day) - latent.onset_day, 0, None)
    out = w0 * (1 - np.clip(latent.weight_loss_rate * since_onset / 180, 0, 0.3))
    return out if np.ndim(out) else float(out)


# ---------------------------------------------------------------- static facts and latent state


def _sample_static(rng: np.random.Generator, cohort: CohortSpec, forbidden) -> tuple[Static, Latent]:
    p = cohort.profile
    if p.sex == "male":
        male = 1
    elif p.sex == "female":
        male = 0
    elif p.sex == "mostly_female":
        male = int(rng.random() < 0.01)
    else:
        male = int(rng.random() < 0.52)
    age = int(np.clip(round(rng.normal(*p.age)), 18, 94))
    age_z = (age - 65) / 10
    burden = float(rng.normal())
    frailty = float(0.45 * age_z + 0.9 * rng.normal())
    access = float(rng.normal())
    renal = float(-0.35 * age_z + rng.normal())
    marrow = float(rng.normal())
    height = int(round(rng.normal(176, 7) if male else rng.normal(162, 6.5)))
    bmi = float(np.clip(rng.normal(27.2, 4.6), 17.5, 47))

    smoke_r = rng.random()
    smoking = "current" if smoke_r < p.ever_smoker * 0.3 else ("former" if smoke_r < p.ever_smoker else "never")
    pack_years = 0 if smoking == "never" else int(np.clip(round(rng.lognormal(math.log(25), 0.5) / 5) * 5, 5, 80))

    def bern(x: float) -> int:
        return int(rng.random() < _sigmoid(x))

    comorbidities = {
        "diabetes": bern(-1.5 + 0.3 * age_z + 0.4 * frailty + 0.04 * (bmi - 27)),
        "heart_failure": bern(-2.9 + 0.6 * age_z + 0.6 * frailty),
        "copd": bern(-3.0 + 0.3 * age_z + 0.35 * frailty + (1.6 if smoking != "never" else 0.0)),
        "ckd": bern(-2.4 + 0.5 * age_z + 0.3 * frailty - 0.7 * renal),
        "prior_mi": bern(-2.7 + 0.5 * age_z + 0.3 * frailty + 0.4 * male),
        "hearing_loss": bern(-2.5 + 0.9 * age_z),
    }
    deficits = {
        "falls": bern(-2.4 + 0.9 * frailty + 0.3 * age_z),
        "adl_help": bern(-2.9 + 1.1 * frailty + 0.3 * age_z),
        "cognitive": bern(-3.1 + 0.6 * frailty + 0.9 * age_z),
        "incontinence": bern(-2.5 + 0.6 * frailty + 0.4 * age_z + 0.3 * (1 - male)),
        "slow_gait": bern(-2.3 + 1.0 * frailty + 0.5 * age_z),
        "limited_support": bern(-1.5 + 0.25 * frailty + 0.15 * age_z),
    }
    neuropathy = 0
    if rng.random() < _sigmoid(-2.4 + 1.3 * comorbidities["diabetes"] + 0.3 * age_z):
        neuropathy = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))

    # Insurance and access barriers: the only path from latent access to the record.
    if age >= 65:
        tier = 2 if rng.random() < _sigmoid(-2.6 - 1.0 * access) else (1 if rng.random() < 0.9 else 0)
    else:
        tier = 2 if rng.random() < _sigmoid(-1.5 - 1.2 * access) else (1 if rng.random() < 0.04 else 0)
    insurance = {0: "commercial", 1: "Medicare"}.get(tier) or ("Medicaid" if rng.random() < 0.72 else "uninsured")
    barriers = {
        "transport_barrier": bern(-1.7 - 1.1 * access + 0.3 * frailty),
        "financial_distress": bern(-1.5 - 1.2 * access + 0.6 * (tier == 2)),
        "outside_fragmented_care": bern(-1.9 - 0.7 * access),
    }

    background = []
    for key, (_label, _icd, prevalence) in vocab.BACKGROUND_CONDITIONS.items():
        prev = prevalence if key != "bph" else (0.3 if male and age > 50 else 0.0)
        if key == "osteoporosis" and male:
            prev *= 0.3
        if rng.random() < prev * (1 + 0.3 * max(age_z, -1)):
            background.append(key)

    target = int(
        np.clip(
            rng.negative_binomial(
                3, 3 / (3 + max(0.3, 0.6 + 0.9 * sum(comorbidities.values()) + 0.45 * len(background)
                                 + 0.5 * frailty + 0.25 * age_z))
            ),
            0, 18,
        )
    )
    medications = _choose_medications(rng, comorbidities, background, neuropathy, deficits, male, target, forbidden)
    deficits_full = dict(deficits)
    allergies = [vocab.ALLERGIES[i] for i in sorted(rng.choice(len(vocab.ALLERGIES), size=min(
        len(vocab.ALLERGIES), int(rng.choice([0, 0, 0, 1, 1, 2]))), replace=False))]
    surgeries = [s for s in vocab.SURGERIES if rng.random() < 0.12 and not (male and s == "cesarean delivery")]
    family = [vocab.FAMILY_HISTORY[i] for i in sorted(rng.choice(len(vocab.FAMILY_HISTORY) - 1,
                                                                  size=int(rng.integers(0, 3)), replace=False))]
    if not family:
        family = [vocab.FAMILY_HISTORY[-1]]
    occupation = vocab.OCCUPATIONS[int(rng.integers(len(vocab.OCCUPATIONS)))]
    if age >= 67 and not occupation.startswith(("retired", "homemaker")):
        occupation = "retired; previously " + occupation.replace("works as", "worked as").replace(
            "works in", "worked in")
    alcohol = str(rng.choice(["none", "social", "moderate", "heavy"], p=[0.45, 0.33, 0.16, 0.06]))
    documentation = {
        "smoking": bool(rng.random() < 0.78),
        "pack_years": bool(smoking != "never" and rng.random() < 0.5),
        "alcohol": bool(rng.random() < 0.62),
        "weight_loss_pct": bool(rng.random() < 0.5),
    }
    static = Static(
        age=age, male=male, height_cm=height, comorbidities=comorbidities, deficits=deficits_full,
        neuropathy_grade=neuropathy, background=background, medications=medications, allergies=allergies,
        surgeries=surgeries, family_history=family, occupation=occupation, insurance=insurance,
        insurance_tier=tier, barriers=barriers, smoking=smoking, pack_years=pack_years, alcohol=alcohol,
        documentation=documentation,
    )
    load = {k: float(max(0.0, rng.normal(v, 0.15))) for k, v in p.symptoms.items()}
    latent = Latent(
        burden=burden, frailty=frailty, access=access, renal_reserve=renal, marrow_reserve=marrow,
        hepatic_involvement=int(rng.random() < p.hepatic), marrow_involvement=int(rng.random() < p.marrow),
        portal_engagement=float(-0.035 * (age - 60) - 0.9 * deficits["cognitive"] + rng.normal(0, 0.6)),
        pro_engagement=float(1.1 - 0.03 * (age - 62) - 0.9 * deficits["cognitive"] + rng.normal(0, 0.7)),
        early_diagnosis=0, onset_day=0, course_slope=float(rng.normal(0.35, 0.35)),
        course_dip=float(rng.normal(0.35, 0.15)),
        symptom_base={k: float(rng.normal(-0.2, 0.45)) for k in SYMPTOMS},
        symptom_load=load,
        weight_loss_rate=float(abs(rng.normal(0.025 + 0.02 * burden + 0.03 * load["appetite"], 0.025))),
        bmi=bmi,
        mcar={
            "phone": float(rng.lognormal(0, 0.5)),
            "visits": float(rng.lognormal(0, 0.15)),
            "ed": float(rng.normal(0, 0.35)),
            "labs": float(rng.lognormal(0, 0.3)),
        },
    )
    return static, latent


def _choose_medications(rng, comorbidities, background, neuropathy, deficits, male, target, forbidden):
    forbidden = [t.lower() for t in forbidden]

    def allowed(name: str) -> bool:
        low = name.lower()
        return not any(t in low for t in forbidden)

    pools = []
    for key in ("diabetes", "heart_failure", "copd", "ckd", "prior_mi"):
        if comorbidities[key]:
            pools.append(key)
    pools += background
    if neuropathy:
        pools.append("neuropathy")
    if deficits["incontinence"]:
        pools.append("incontinence")
    chosen: list[tuple[str, str, str, str]] = []
    names: set[str] = set()
    # One drug per indicated condition first, then further drugs per condition, then general drugs.
    for depth in range(5):
        for key in pools:
            options = [m for m in vocab.MEDICATIONS[key] if m[0] not in names and allowed(m[0])]
            if depth < len(vocab.MEDICATIONS[key]) and options and len(chosen) < target:
                if depth == 0 or rng.random() < 0.6:
                    drug = options[int(rng.integers(len(options)))]
                    chosen.append((*drug, key))
                    names.add(drug[0])
    general = [m for m in vocab.MEDICATIONS["general"] if allowed(m[0]) and (male or m[0] != "finasteride")]
    order = rng.permutation(len(general))
    for i in order:
        if len(chosen) >= target:
            break
        if general[i][0] not in names:
            chosen.append((*general[i], "general"))
            names.add(general[i][0])
    extra_keys = [k for k in vocab.MEDICATIONS if k not in pools and k not in ("general", "bph", "neuropathy",
                                                                               "incontinence")]
    for key in extra_keys:
        if len(chosen) >= target:
            break
        for drug in vocab.MEDICATIONS[key]:
            if drug[0] not in names and allowed(drug[0]) and key in vocab.BACKGROUND_CONDITIONS:
                chosen.append((*drug, key))
                names.add(drug[0])
                if key not in background:
                    background.append(key)
                break
    return chosen[:target]


# ---------------------------------------------------------------- disease course and symptoms


def _activity(day: np.ndarray, latent: Latent, diagnosis: int) -> np.ndarray:
    """Disease activity over days: ramps from onset to diagnosis, then follows the course."""
    onset = latent.onset_day
    pre = np.clip((day - onset) / max(1, diagnosis - onset), 0, 1)
    span = max(1, -diagnosis)
    u = np.clip((day - diagnosis) / span, 0, 1)
    dip = latent.course_dip * np.sin(math.pi * u) if latent.early_diagnosis else 0.0
    post = 1 + latent.course_slope * u - dip
    act = np.where(day < diagnosis, pre, post)
    return np.clip(act, 0, None) * math.exp(0.45 * latent.burden)


def _symptom_paths(rng, latent: Latent, activity: np.ndarray) -> np.ndarray:
    days = np.arange(-len(activity), WINDOW_END + 1)
    weeks = np.arange(days[0], WINDOW_END + 7, 7)
    out = np.zeros((len(SYMPTOMS), len(days)))
    for i, s in enumerate(SYMPTOMS):
        noise = np.zeros(len(weeks))
        for w in range(len(weeks)):
            noise[w] = (0.75 * noise[w - 1] if w else 0.0) + rng.normal(0, 0.32)
        daily = np.interp(days, weeks, noise)
        out[i] = latent.symptom_base[s] + 0.3 * latent.frailty + 1.25 * latent.symptom_load[s] * activity + daily
    return out


# ---------------------------------------------------------------- timeline


def _free(day: int, stays: list[Stay]) -> bool:
    return all(not (s.admit <= day <= s.discharge) for s in stays)


def _place(rng, candidates: np.ndarray, weights: np.ndarray, n: int, taken: set, min_gap: int) -> list[int]:
    chosen: list[int] = []
    w = np.asarray(weights, dtype=float).copy()
    cand = np.asarray(candidates)
    for _ in range(n):
        mask = np.ones(len(cand), bool)
        for d in chosen + sorted(taken):
            mask &= np.abs(cand - d) >= (min_gap if d in chosen else 1)
        ww = w * mask
        if ww.sum() <= 0:
            break
        pick = int(rng.choice(cand, p=ww / ww.sum()))
        chosen.append(pick)
    return sorted(chosen)


def _ed_complaint(rng, sim_sym: np.ndarray, day: int, fever: bool, deficits: dict, pre: bool) -> str:
    idx = day + sim_sym.shape[1]
    levels = {s: sim_sym[i, idx] for i, s in enumerate(SYMPTOMS)}
    options = {
        "fever": 3.0 if fever else 0.05,
        "pain": math.exp(levels["pain"]),
        "dyspnea": math.exp(levels["dyspnea"]),
        "nausea": math.exp(levels["nausea"]) * 0.8,
        "weakness": math.exp(levels["fatigue"]) * 0.5,
        "fall": 1.2 if deficits["falls"] else 0.1,
        "chest_pain": 0.35 if pre else 0.2,
        "dizziness": 0.3,
    }
    keys = sorted(options)
    w = np.array([options[k] for k in keys])
    return str(keys[int(rng.choice(len(keys), p=w / w.sum()))])


def simulate_patient(cohort: CohortSpec, index: int, seed: int, *, history_days: int = 365) -> PatientSim:
    """Simulate one patient of a cohort (deterministic in seed, cohort, and index)."""
    if not 365 <= history_days <= 1825:
        raise ValueError("source history must span 365 to 1825 days")
    window_start = -history_days
    history = np.arange(window_start, WINDOW_END + 1)
    ss = np.random.SeedSequence(seed_entropy("rich_records_patient", seed, cohort.id, index))
    r_static, r_course, r_time, r_labs, r_pro, r_feat = (np.random.default_rng(s) for s in ss.spawn(6))
    forbidden = cohort.treatment_terms + cohort.outcome_terms
    static, latent = _sample_static(r_static, cohort, forbidden)
    patient_id = 10_000_000 * (cohort.ordinal + 1) + index

    # Diagnosis anchors.
    early = int(r_course.random() < cohort.established_share)
    if early:
        diagnosis = -int(r_course.integers(150, 336))
    else:
        diagnosis = -int(np.clip(round(r_course.lognormal(math.log(92), 0.4)), 45, 190))
    # The tissue diagnosis is the diagnosis day; a workup study may precede it, the staging study follows.
    pathology_day = diagnosis
    workup_day = diagnosis - int(r_course.integers(3, 15)) if cohort.profile.workup else None
    staging_day = diagnosis + int(r_course.integers(1, 11))
    consult = min(staging_day + int(r_course.integers(4, 22)), -22)
    staging_day = min(staging_day, consult - 1)
    latent.early_diagnosis = early
    latent.onset_day = int(max(window_start - 60, diagnosis - r_course.integers(30, 150)))
    activity = _activity(history, latent, diagnosis)
    symptoms = _symptom_paths(r_course, latent, activity)
    fever_days: set[int] = set()
    fever_hazard = 0.0012 + 0.003 * np.clip(activity, 0, 3) * (history >= diagnosis)
    for d, h in zip(history, fever_hazard, strict=True):
        if r_course.random() < h and int(d) not in fever_days:
            for k in range(int(r_course.integers(1, 3))):
                if d + k <= WINDOW_END:
                    fever_days.add(int(d + k))

    # Daily weight: loss accelerates after onset. The latent loss is the one at the index; the documented
    # deficit is set once the visits are known (the last oncology clinic note's day).
    weights = latent_weight(latent, static.height_cm, history)
    latent.weight_loss_pct_6mo = weight_loss_pct_on(latent, static.height_cm, 0)

    features = {}
    for f in cohort.features:
        loading = feature_loading(cohort.id, f.name)
        logit = math.log(f.prevalence / (1 - f.prevalence)) + loading * latent.burden
        features[f.column] = int(r_feat.random() < _sigmoid(logit))

    visits: list[Visit] = [
        Visit(pathology_day, "pathology", "diagnostic"),
        Visit(staging_day, "imaging", "staging"),
        Visit(consult, "oncology_consult"),
    ]
    if workup_day is not None:
        visits.append(Visit(workup_day, "imaging", "workup"))
    anchors = {pathology_day, staging_day, consult} | ({workup_day} if workup_day is not None else set())
    m_vis = latent.mcar["visits"]

    # Primary care: 2-6 visits before the consultation, one ordering the workup study (or the biopsy).
    n_pc = 2 + int(r_time.binomial(4, min(0.9, 0.22 * m_vis + 0.12 * max(latent.frailty, 0)
                                         + 0.05 * sum(static.comorbidities.values()))))
    first_test = workup_day if workup_day is not None else pathology_day
    order_day = max(window_start, first_test - int(r_time.integers(2, 25)))
    pc_days = [order_day]
    cand = np.arange(-365, consult)
    pc_weight = 1 + 2.5 * ((cand >= latent.onset_day) & (cand < diagnosis))
    pc_days += _place(r_time, cand, pc_weight, n_pc - 1, set(pc_days) | anchors, 12)
    # Preserve the recent visit schedule. Older records are sparser, with
    # at most two routine visits and two calls per additional year.
    for end in range(-365, window_start, -365):
        older = np.arange(max(window_start, end - 365), end)
        count = int(r_time.binomial(2, 0.4 * len(older) / 365))
        pc_days += _place(r_time, older, np.ones(len(older)), count, set(pc_days) | anchors, 12)
    for d in sorted(set(pc_days)):
        visits.append(Visit(d, "primary_care", "orders_workup" if d == order_day else "visit"))
    anchors |= set(pc_days)

    # Telephone and portal contacts (result notifications are added after the labs are known).
    span = -diagnosis
    post_rate = 2.65 / 30 * math.exp(0.45 * latent.burden + 0.2 * latent.frailty
                                    + 0.12 * (static.ses_barrier_score - 1)) * latent.mcar["phone"]
    post_rate = float(np.clip(post_rate, 2.0 / 30, 8.5 / 30))
    pre_rate = 0.26 / 30 * latent.mcar["phone"] * math.exp(0.15 * latent.frailty)
    u = np.clip((history - diagnosis) / max(span, 1), 0, 1)
    rate = np.where(history < diagnosis, pre_rate, post_rate * (0.65 + 0.7 * u)) * 0.85
    call_days = []
    for end in range(0, window_start, -365):
        year = (history >= end - 365) & (history < end)
        intensity = rate[year] * (0.25 if end else 1.0)
        n_calls = min(int(r_time.poisson(intensity.sum())), len(intensity) if not end else min(2, len(intensity)))
        call_days.extend(int(d) for d in r_time.choice(history[year], size=n_calls,
                                                      p=intensity / intensity.sum(), replace=False))
    call_days.sort()
    sym_max = symptoms.max(axis=0)
    phone_visits: list[Visit] = []
    for d in call_days:
        idx = d - window_start
        pre = d < diagnosis
        weights_r = {
            "symptom_triage": (0.12 if pre else 0.27) * math.exp(0.8 * (sym_max[idx] - 1.5))
            * (4.0 if d in fever_days else 1.0),
            "refill": 0.14 * (0.4 + static.medication_count / 5) if static.medication_count else 0.0,
            "scheduling": 0.17 * (1 + 1.6 * static.barriers["transport_barrier"]),
            "financial": (0.02 if pre else 0.07) * (1 + 2.0 * static.barriers["financial_distress"]
                                                     + 1.3 * (static.insurance_tier == 2)),
            "portal_message": 0.22 * math.exp(latent.portal_engagement),
        }
        keys = sorted(weights_r)
        wv = np.array([weights_r[k] for k in keys])
        reason = keys[int(r_time.choice(len(keys), p=wv / wv.sum()))]
        detail = {}
        if reason == "symptom_triage":
            levels = symptoms[:, idx]
            sym = SYMPTOMS[int(np.argmax(levels))]
            detail = {"symptom": "fever" if d in fever_days else sym, "severity": float(sym_max[idx])}
        elif reason == "refill":
            detail = {"medication": int(r_time.integers(static.medication_count))}
        elif reason == "portal_message":
            levels = symptoms[:, idx]
            detail = {"topic": str(r_time.choice(["symptom", "question", "appointment", "form"],
                                                 p=[0.35, 0.3, 0.2, 0.15])),
                      "symptom": SYMPTOMS[int(np.argmax(levels))]}
        elif reason == "scheduling":
            detail = {"topic": str(r_time.choice(["reschedule", "missed", "transport"], p=(
                [0.3, 0.3, 0.4] if static.barriers["transport_barrier"] else [0.6, 0.3, 0.1])))}
        elif reason == "financial":
            detail = {"topic": str(r_time.choice(["prior_authorization", "copay", "coverage"]))}
        phone_visits.append(Visit(d, "phone", reason, detail=detail))

    # Oncology progress visits from the consultation to the index (anchors: stays end before them).
    post_span = WINDOW_END - consult
    n_prog = int(np.clip(round(post_span / 27 * r_time.uniform(0.75, 1.3) * m_vis), 3, 10))
    cand = np.arange(consult + 4, WINDOW_END + 1)
    taken = {v.day for v in visits if v.kind in ("oncology_consult", "imaging", "pathology")}
    last = [d for d in cand if d >= WINDOW_END - 10]
    progress_days = [int(r_time.choice(last))] if last else []
    w_prog = np.exp(1.0 * (cand - consult) / max(post_span, 1))
    progress_days += _place(r_time, cand, w_prog, n_prog - len(progress_days), taken | set(progress_days),
                            max(4, min(14, post_span // (n_prog + 2))))
    for d in sorted(set(progress_days)):
        visits.append(Visit(d, "oncology_progress"))
    anchors |= set(progress_days)

    # Emergency visits and admissions.
    triage_next = {v.day + 1: v.detail.get("severity", 1.5) for v in phone_visits if v.subtype == "symptom_triage"}
    stays: list[Stay] = []
    ed_visits: list[Visit] = []
    ed_counts = {}
    hazard = np.exp(-6.7 + 0.45 * latent.frailty + 0.45 * np.clip(activity, 0, 3) + 0.45 * np.clip(sym_max - 2, 0, None)
                    + 0.3 * static.barriers["transport_barrier"] + 0.3 * (static.insurance_tier == 2)
                    + latent.mcar["ed"])
    draws = r_time.random(len(history))
    for i, d in enumerate(history):
        d = int(d)
        year = (-d - 1) // 365
        if d > WINDOW_END - 1 or d in anchors or not _free(d, stays) or ed_counts.get(year, 0) >= 9:
            continue
        recent = stays and 0 < d - stays[-1].discharge <= 30
        p_ed = hazard[i] * (3.5 if recent else 1.0) + (0.15 if d in fever_days else 0.0)
        if d in triage_next:
            p_ed += 0.06 + 0.05 * max(0.0, triage_next[d] - 1.5)
        if draws[i] >= p_ed:
            continue
        pre = d < diagnosis
        complaint = _ed_complaint(r_time, symptoms, d, d in fever_days, static.deficits, pre)
        severe = complaint in ("fever", "dyspnea") or sym_max[i] > 2.5
        admit = r_time.random() < _sigmoid(-1.3 + 0.55 * latent.frailty + 0.35 * (activity[i] - 1)
                                           + 0.7 * severe + 0.2 * (static.age - 65) / 10)
        visit = Visit(d, "emergency", complaint, detail={"complaint": complaint, "admitted": False})
        if admit:
            mean_los = 2.8 * math.exp(0.3 * latent.frailty + 0.25 * min(activity[i], 3))
            los = 1 + int(r_time.negative_binomial(1.6, 1.6 / (1.6 + mean_los)))
            los = min(los, 24)
            later = [a for a in anchors if a > d]
            limit = min([WINDOW_END, *[a - 1 for a in later]])
            los = min(los, limit - d)
            if los >= 1:
                visit.detail["admitted"] = True
                visit.stay = len(stays)
                stays.append(Stay(d, d + los, complaint))
        ed_visits.append(visit)
        ed_counts[year] = ed_counts.get(year, 0) + 1
    visits += ed_visits
    fever_days |= {v.day for v in ed_visits if v.subtype == "fever"}
    ed_days = {v.day for v in ed_visits}
    stay_days = {d for st in stays for d in range(st.admit, st.discharge + 1)}
    clinic_days = sorted({consult, *progress_days})
    # Days ancillary events (calls, nursing and social-work follow-ups, interval imaging, lab draws) avoid.
    blocked = ed_days | stay_days | anchors
    for k, stay in enumerate(stays):
        visits.append(Visit(stay.admit, "admission", stay=k, detail={"complaint": stay.complaint}))
        for d in range(stay.admit + 1, stay.discharge):
            visits.append(Visit(d, "inpatient_day", stay=k, detail={"hospital_day": d - stay.admit + 1}))
        visits.append(Visit(stay.discharge, "discharge", stay=k))
    visits += [v for v in phone_visits if v.day not in blocked]


    # Nursing: intake, then distress screens and symptom visits. A symptom visit is a lab-and-nurse visit
    # (its labs, vital signs, and encounter belong to the lab draw that day).
    intake = consult if r_time.random() < 0.6 else min(consult + int(r_time.integers(1, 8)), WINDOW_END)
    if intake in blocked and intake != consult:
        intake = consult
    visits.append(Visit(intake, "nursing", "intake"))
    p_n = _sigmoid(-1.3 + 0.5 * latent.burden + 0.4 * latent.frailty + 0.3 * float(symptoms.mean()))
    n_more = int(r_time.binomial(4, p_n))
    post_cand = np.array([d for d in range(consult + 1, WINDOW_END + 1) if d not in blocked])
    lab_nurse_days: set[int] = set()
    if n_more and len(post_cand):
        distress = r_time.random() < 0.6
        later_clinic = [d for d in clinic_days if d > consult]
        if distress and later_clinic:
            visits.append(Visit(int(r_time.choice(later_clinic)), "nursing", "distress_screen"))
            n_more -= 1
        nurse_cand = post_cand[post_cand < max(clinic_days)]  # lab draws precede the final oncology note
        w_sym = np.exp(1.1 * sym_max[nurse_cand - window_start])
        for d in _place(r_time, nurse_cand, w_sym, n_more, set(), 5):
            visits.append(Visit(d, "nursing", "symptom_visit"))
            visits.append(Visit(d, "lab_only"))
            lab_nurse_days.add(d)

    # Social work: more with documented access barriers and limited support.
    lam = 0.22 + 0.65 * static.ses_barrier_score + 0.45 * static.deficits["limited_support"] \
        + 0.2 * static.deficits["adl_help"]
    n_sw = int(min(4, r_time.poisson(lam)))
    if n_sw and len(post_cand):
        first = int(min(consult + r_time.integers(0, 22), WINDOW_END))
        first = first if first not in blocked else consult
        visits.append(Visit(first, "social_work", "psychosocial_assessment"))
        rest_cand = np.array([d for d in post_cand if d > first])
        if len(rest_cand) and n_sw > 1:
            for d in _place(r_time, rest_cand, np.ones(len(rest_cand)), n_sw - 1, set(), 7):
                followup = static.ses_barrier_score and r_time.random() < 0.6
                sub = "barrier_followup" if followup else "resource_referral"
                visits.append(Visit(d, "social_work", sub))

    # Interval imaging, 0-3 after the consultation.
    img_cand = np.array([d for d in range(consult + 21, WINDOW_END + 1) if d not in blocked])
    n_img = int(r_time.binomial(3, min(0.85, post_span / 260))) if len(img_cand) else 0
    for d in _place(r_time, img_cand, np.ones(len(img_cand)), n_img, set(), 30):
        visits.append(Visit(d, "imaging", "interval"))

    # Lab-only draws between visits, before the final oncology note (whose labs the notes then state).
    final_clinic = max(clinic_days)
    lab_cand = np.array([d for d in range(diagnosis + 1, final_clinic)
                         if d not in blocked and d not in lab_nurse_days])
    n_lab = int(r_time.poisson(post_span / 30 * 0.4 * latent.mcar["labs"])) if len(lab_cand) else 0
    for d in _place(r_time, lab_cand, np.ones(len(lab_cand)), n_lab, set(), 3):
        visits.append(Visit(d, "lab_only"))

    labs = _lab_orders(r_labs, visits, stays)
    lab_values = _lab_values(r_labs, labs, static, latent, activity, stays, fever_days, diagnosis)

    # Result notifications after outpatient lab draws and imaging reports.
    result_calls = []
    outpatient_lab_days = sorted(
        d for d in lab_values if _free(d, stays) and any(
            v.day == d and v.kind in ("primary_care", "oncology_consult", "oncology_progress", "lab_only")
            for v in visits))
    call_blocked = blocked | {v.day for v in visits if v.kind == "phone"}
    for d in outpatient_lab_days:
        if r_time.random() < 0.24 * latent.mcar["phone"]:
            call = d + int(r_time.integers(1, 4))
            if call <= WINDOW_END and call not in call_blocked:
                result_calls.append(Visit(call, "phone", "result_notification", detail={"lab_day": d}))
                call_blocked.add(call)
    for v in [v for v in visits if v.kind == "imaging"]:
        if r_time.random() < 0.55:
            call = v.day + int(r_time.integers(1, 4))
            if call <= WINDOW_END and call not in call_blocked:
                result_calls.append(Visit(call, "phone", "result_notification", detail={"imaging_day": v.day}))
                call_blocked.add(call)
    visits += result_calls

    vitals = _vitals(r_labs, visits, stays, static, latent, weights, symptoms, fever_days, lab_values)
    encounters = _encounters(visits, stays, static, cohort, diagnosis, lab_values)
    pros = _pros(r_pro, latent, static, symptoms, clinic_days, consult, stays)

    visits.sort(key=lambda v: (v.day, _KIND_ORDER[v.kind], v.subtype))
    # The documented weight-loss deficit is the one the last oncology clinic note states (the day the documented
    # ECOG comes from); notes end before the index, so the index-day loss is never written.
    last_onc = max(v.day for v in visits if v.kind in ("oncology_consult", "oncology_progress"))
    static.deficits["weight_loss"] = int(weight_loss_pct_on(latent, static.height_cm, last_onc) > 5)
    return PatientSim(
        cohort=cohort, index=index, patient_id=patient_id, latent=latent, static=static, features=features,
        diagnosis_day=diagnosis, consult_day=consult, visits=visits, stays=stays, labs=lab_values,
        vitals=vitals, encounters=encounters, pros=pros, symptoms=symptoms, fever_days=fever_days,
        weights=weights,
    )


_KIND_ORDER = {
    "lab_only": 0, "primary_care": 1, "imaging": 2, "pathology": 3, "emergency": 4, "admission": 5,
    "inpatient_day": 6, "discharge": 7, "oncology_consult": 8, "oncology_progress": 9, "nursing": 10,
    "social_work": 11, "phone": 12,
}


def feature_loading(question_id: str, name: str) -> float:
    digest = hashlib.sha256(f"rich_records_loading:{question_id}:{name}".encode()).digest()
    return (int.from_bytes(digest[:4], "little") / 2**32 - 0.5) * 1.4


# ---------------------------------------------------------------- labs, vitals, encounters, PROs


def _lab_orders(rng, visits: list[Visit], stays: list[Stay]) -> dict[int, set]:
    orders: dict[int, set] = {}

    def add(day: int, *panels: str):
        orders.setdefault(day, set()).update(panels)

    for v in visits:
        if v.kind == "primary_care":
            if rng.random() < (0.85 if v.subtype == "orders_workup" else 0.5):
                add(v.day, "CBC_DIFF", "CMP" if rng.random() < 0.6 else "BMP")
        elif v.kind == "oncology_consult":
            add(v.day, "CBC_DIFF", "CMP", "LDH")
        elif v.kind == "oncology_progress":
            if rng.random() < 0.95:
                add(v.day, "CBC_DIFF")
            if rng.random() < 0.9:
                add(v.day, "CMP")
            if rng.random() < 0.35:
                add(v.day, "LDH")
        elif v.kind == "emergency":
            add(v.day, "CBC_DIFF", "CMP" if v.subtype in ("pain", "nausea") and rng.random() < 0.6 else "BMP")
            if rng.random() < 0.1:
                add(v.day, "LDH")
        elif v.kind == "admission":
            add(v.day, "CBC_DIFF", "CMP")
            if rng.random() < 0.25:
                add(v.day, "LDH")
        elif v.kind == "inpatient_day":
            if rng.random() < 0.9:
                add(v.day, "CBC_DIFF")
            if rng.random() < 0.85:
                add(v.day, "CMP" if rng.random() < 0.15 else "BMP")
        elif v.kind == "discharge":
            if rng.random() < 0.7:
                add(v.day, "CBC_DIFF", "BMP")
        elif v.kind == "lab_only":
            add(v.day, "CBC_DIFF", "CMP" if rng.random() < 0.7 else "BMP")
            if rng.random() < 0.2:
                add(v.day, "LDH")
    for panels in orders.values():
        if "CMP" in panels:
            panels.discard("BMP")
    return orders


def _round(component: str, value: float) -> float:
    d = LAB_DECIMALS[component]
    return float(round(value, d)) if d else float(round(value))


def _lab_values(rng, orders, static: Static, latent: Latent, activity, stays, fever_days, diagnosis):
    """Lab values per draw day: patient baselines, the disease course, acute illness, AR(1) noise."""
    male = static.male
    ckd = static.comorbidities["ckd"]
    hep = latent.hepatic_involvement
    mar = latent.marrow_involvement
    base = {
        "hemoglobin": (14.6 if male else 13.3) + 0.5 * latent.marrow_reserve - 0.6 * ckd,
        "wbc": math.exp(rng.normal(math.log(7.0), 0.22)),
        "platelets": math.exp(rng.normal(math.log(245), 0.22)),
        "sodium": rng.normal(139.5, 1.6),
        "potassium": rng.normal(4.2, 0.25) + 0.35 * ckd,
        "co2": rng.normal(25.5, 1.6) - 1.8 * ckd,
        "bun": math.exp(rng.normal(math.log(15), 0.22)) * (1 + 0.9 * ckd),
        "creatinine": math.exp(rng.normal(math.log(0.95 if male else 0.76), 0.13))
        * (1 + 0.85 * ckd + 0.6 * ckd * max(0.0, -latent.renal_reserve)) * math.exp(-0.08 * latent.renal_reserve)
        * (1 + 0.004 * max(0, static.age - 55)),
        "glucose": rng.normal(152, 30) if static.comorbidities["diabetes"] else rng.normal(97, 9),
        "calcium": rng.normal(9.4, 0.3),
        "albumin": rng.normal(4.15, 0.25) - 0.12 * latent.frailty,
        "bilirubin": math.exp(rng.normal(math.log(0.6), 0.3)),
        "ast": math.exp(rng.normal(math.log(23), 0.25)),
        "alt": math.exp(rng.normal(math.log(22), 0.32)),
        "alp": math.exp(rng.normal(math.log(80), 0.22)),
        "ldh": math.exp(rng.normal(math.log(185), 0.15)),
        "neut_frac": float(np.clip(rng.normal(0.6, 0.06), 0.4, 0.8)),
        "lymph_frac": float(np.clip(rng.normal(0.27, 0.05), 0.1, 0.45)),
    }
    ldh_sens = math.exp(rng.normal(0, 0.5))
    # Chronic renal drift: creatinine rises over the year, faster with a low renal reserve.
    cr_drift = float(rng.normal(0.04, 0.06) + 0.08 * max(-latent.renal_reserve, 0.0))
    ar = {k: 0.0 for k in base}
    last_day = None
    values: dict[int, dict] = {}
    for day in sorted(orders):
        idx = day + len(activity)
        act = float(np.clip(activity[idx], 0, 4))
        gap = 30 if last_day is None else day - last_day
        rho = math.exp(-gap / 20)
        for k in ar:
            ar[k] = rho * ar[k] + math.sqrt(1 - rho * rho) * rng.normal()
        last_day = day
        stay = next((s for s in stays if s.admit <= day <= s.discharge), None)
        acute = 0.0 if stay is None else math.exp(-(day - stay.admit) / 3)
        # Infection markers on fever days, and decaying over a stay admitted for fever.
        infection = 1.0 if day in fever_days else (acute if stay is not None and stay.complaint == "fever" else 0.0)
        hgb = base["hemoglobin"] - 0.35 * act - 1.3 * mar * act / 2 - 0.5 * acute + 0.35 * ar["hemoglobin"]
        wbc = base["wbc"] * math.exp(0.08 * act - 0.25 * mar * act / 2 + 0.45 * infection + 0.1 * ar["wbc"])
        plt = base["platelets"] * math.exp(0.06 * act - 0.55 * mar * act / 2 - 0.3 * hep * act / 2
                                           + 0.09 * ar["platelets"])
        nfrac = float(np.clip(base["neut_frac"] + 0.1 * infection + 0.02 * ar["neut_frac"], 0.3, 0.92))
        lfrac = float(np.clip(base["lymph_frac"] - 0.03 * act - 0.08 * infection + 0.02 * ar["lymph_frac"],
                              0.04, 0.5))
        cr = base["creatinine"] * math.exp(cr_drift * (max(day, -365) + 365) / 365 + 0.25 * acute
                                           + 0.07 * ar["creatinine"])
        bili = base["bilirubin"] * math.exp(0.9 * hep * act + 0.15 * ar["bilirubin"])
        out = {
            "wbc": wbc, "hemoglobin": hgb, "hematocrit": hgb * 3.0 + 0.6 * ar["hemoglobin"],
            "platelets": plt, "neutrophils_abs": wbc * nfrac, "lymphocytes_abs": wbc * lfrac,
            "sodium": base["sodium"] - 0.9 * act - 1.0 * acute + 1.1 * ar["sodium"],
            "potassium": base["potassium"] + 0.15 * acute + 0.18 * ar["potassium"],
            "co2": base["co2"] - 1.0 * acute + 1.1 * ar["co2"],
            "bun": base["bun"] * math.exp(0.35 * acute + 0.12 * ar["bun"]),
            "creatinine": cr,
            "glucose": base["glucose"] + 12 * acute + 9 * ar["glucose"],
            "calcium": base["calcium"] + 0.35 * mar * act / 2 + 0.18 * ar["calcium"],
            "albumin": base["albumin"] - 0.22 * act - 0.35 * acute + 0.12 * ar["albumin"],
            "bilirubin": bili,
            "ast": base["ast"] * math.exp(0.75 * hep * act + 0.15 * ar["ast"]),
            "alt": base["alt"] * math.exp(0.7 * hep * act + 0.18 * ar["alt"]),
            "alp": base["alp"] * math.exp(0.45 * (hep + mar) * act / 2 + 0.1 * ar["alp"]),
            "ldh": base["ldh"] * math.exp(0.18 * ldh_sens * act * (1 if day >= diagnosis - 30 else 0.6)
                                         + 0.08 * ar["ldh"]),
        }
        out["chloride"] = out["sodium"] - 36 + 1.2 * ar["co2"] * -0.5
        limits = {
            "wbc": (0.8, 40), "hemoglobin": (5.5, 19), "hematocrit": (17, 57), "platelets": (8, 900),
            "neutrophils_abs": (0.1, 35), "lymphocytes_abs": (0.1, 8), "sodium": (122, 150),
            "potassium": (2.6, 6.4), "chloride": (88, 115), "co2": (14, 34), "bun": (4, 110),
            "creatinine": (0.35, 7.5), "glucose": (55, 420), "calcium": (7.2, 13.5), "albumin": (1.6, 5.3),
            "bilirubin": (0.1, 22), "ast": (8, 900), "alt": (5, 900), "alp": (30, 1500), "ldh": (100, 4000),
        }
        day_values: dict[str, dict] = {}
        for panel in sorted(orders[day]):
            comps = {}
            for c in PANEL_COMPONENTS[panel]:
                lo, hi = limits[c]
                comps[c] = _round(c, float(np.clip(out[c], lo, hi)))
            day_values[panel] = comps
        values[day] = day_values
    return values


def _vitals(rng, visits, stays, static: Static, latent: Latent, weights, symptoms, fever_days, labs):
    days_with: dict[int, str] = {}
    for v in visits:
        if v.kind in ("primary_care", "oncology_consult", "oncology_progress", "emergency", "admission",
                      "inpatient_day", "discharge") or (v.kind == "nursing" and v.subtype == "symptom_visit"):
            days_with.setdefault(v.day, v.kind if v.kind != "emergency" else f"emergency:{v.subtype}")
    htn = "hypertension" in static.background
    out = {}
    base_sys = rng.normal(121 + 0.35 * (static.age - 60) + 7 * htn, 7)
    base_pulse = rng.normal(76, 7)
    for day in sorted(days_with):
        idx = day + len(weights)
        kind = days_with[day]
        # The presenting complaint drives the emergency visit's vital signs, and its effect decays over a stay.
        complaint, effect = (kind.split(":", 1)[1], 1.0) if kind.startswith("emergency") else ("", 0.0)
        stay = next((s for s in stays if s.admit <= day <= s.discharge), None)
        if stay is not None and not complaint:
            complaint, effect = stay.complaint, math.exp(-(day - stay.admit) / 1.5)
        acute = kind.startswith("emergency") or stay is not None
        fever = 1.0 if day in fever_days else (effect if complaint == "fever" else 0.0)
        dysp = max(float(symptoms[3, idx] > 2.6), effect if complaint == "dyspnea" else 0.0)
        pain = max(float(symptoms[1, idx] > 2.8), effect if complaint == "pain" else 0.0)
        hgb = None
        for panel in labs.get(day, {}).values():
            hgb = panel.get("hemoglobin", hgb)
        temp = rng.normal(36.75 + 1.85 * fever, 0.22 + 0.18 * fever)
        sys_bp = base_sys + rng.normal(0, 7) + 9 * pain - 10 * fever * acute
        pulse = base_pulse + rng.normal(0, 6) + 14 * fever + 9 * dysp + 5 * pain + (
            3 * max(0.0, 12 - hgb) if hgb is not None else 0.0)
        rr = rng.normal(16, 1.2) + 5 * dysp + 2 * fever
        spo2 = rng.normal(97.3, 1.0) - 2.5 * static.comorbidities["copd"] - 4 * dysp
        out[day] = {
            "weight_kg": round(float(weights[idx] + rng.normal(0, 0.45)), 1),
            "temperature_c": round(float(np.clip(temp, 35.6, 40.5)), 1),
            "systolic_mmhg": int(round(float(np.clip(sys_bp, 82, 198)))),
            "diastolic_mmhg": int(round(float(np.clip(0.55 * sys_bp + rng.normal(8, 5), 45, 118)))),
            "pulse_bpm": int(round(float(np.clip(pulse, 48, 148)))),
            "respirations_per_min": int(round(float(np.clip(rr, 10, 34)))),
            "spo2_pct": int(round(float(np.clip(spo2, 82, 100)))),
        }
    return out


_COMPLAINT_ICD = {
    "fever": "R50.9", "pain": "R52", "dyspnea": "R06.02", "nausea": "R11.2", "weakness": "R53.1",
    "fall": "W19.XXXA", "chest_pain": "R07.9", "dizziness": "R42",
}
_SYMPTOM_ICD = {"fatigue": "R53.83", "pain": "R52", "nausea": "R11.0", "dyspnea": "R06.02", "appetite": "R63.0"}
_LAB_CPT = {"CBC_DIFF": "85025", "BMP": "80048", "CMP": "80053", "LDH": "83615"}


#: Visits that make the day an outpatient encounter (record realism contract, "Encounter modality").
OUTPATIENT_VISITS = ("primary_care", "oncology_consult", "oncology_progress", "lab_only")


def _encounters(visits, stays, static: Static, cohort: CohortSpec, diagnosis: int, labs) -> list[dict]:
    """One outpatient encounter per day with a clinic visit or lab draw, one emergency encounter per
    emergency visit, and one inpatient encounter per stay, dated on its discharge day. Imaging,
    pathology, nursing, social-work, and telephone or portal events add no encounter."""
    chronic = [vocab.COMORBIDITIES[k][2] for k, v in static.comorbidities.items() if v]
    chronic += [vocab.BACKGROUND_CONDITIONS[k][1] for k in static.background]
    if static.neuropathy_grade:
        chronic.append("G62.9")
    social = [vocab.BARRIERS[k][2] for k, v in static.barriers.items() if v and vocab.BARRIERS[k][2]]
    if static.insurance == "uninsured":
        social.append("Z59.7")
    out = []
    outpatient: dict[int, tuple[list, list]] = {}  # day -> (ICD-10-CM codes, CPT codes)
    for v in sorted(visits, key=lambda v: (v.day, _KIND_ORDER[v.kind])):
        cancer = [cohort.question["icd10cm"]] if v.day >= diagnosis else []
        lab_cpt = [_LAB_CPT[p] for p in sorted(labs.get(v.day, {}))]
        if v.kind in OUTPATIENT_VISITS:
            icd, cpt = outpatient.setdefault(v.day, ([], []))
            if v.kind == "primary_care":
                reason = ["Z00.00"] if v.subtype == "visit" and v.day < diagnosis - 60 else ["R53.83"]
                icd += cancer + reason + chronic[:4]
                cpt += ["99214"]
            elif v.kind == "oncology_consult":
                icd += cancer + chronic[:3] + social
                cpt += ["99205"]
            elif v.kind == "oncology_progress":
                icd += cancer + chronic[:2]
                cpt += ["99215" if len(lab_cpt) > 2 else "99214"]
            else:
                nurse = any(w.day == v.day and w.kind == "nursing" and w.subtype == "symptom_visit" for w in visits)
                icd += cancer + (["R53.83"] if nurse else [])
                cpt += ["99211"] if nurse else ["36415"]
            cpt += lab_cpt
        elif v.kind == "emergency":
            out.append(_enc(v.day, "emergency", cancer + [_COMPLAINT_ICD[v.subtype]] + chronic[:2],
                            ["99285" if v.detail.get("admitted") else "99284"] + lab_cpt))
        elif v.kind == "discharge":
            stay = stays[v.stay]
            out.append(_enc(v.day, "inpatient", cancer + [_COMPLAINT_ICD[stay.complaint]] + chronic[:3],
                            ["99239"] + lab_cpt))
    out += [_enc(day, "outpatient", icd, cpt) for day, (icd, cpt) in outpatient.items()]
    return sorted(out, key=lambda e: (e["day_from_index"], e["setting"]))


def _enc(day, setting, icd, cpt) -> dict:
    return {"day_from_index": int(day), "setting": setting, "icd10cm": list(dict.fromkeys(icd)),
            "cpt": list(dict.fromkeys(cpt))}


def _pros(rng, latent: Latent, static: Static, symptoms, clinic_days, consult, stays) -> list:
    """PRO-CTCAE forms: clinic forms and weekly home forms with informative and MCAR dropout."""
    latent.pro_enrolled = int(rng.random() < _sigmoid(latent.pro_engagement - 0.3 * static.ses_barrier_score))
    if not latent.pro_enrolled:
        return []
    latent.pro_home = int(rng.random() < 0.45)
    days: set[int] = set()
    dropped_at = None
    if latent.pro_home:
        for d in range(consult + 7, WINDOW_END + 1, 7):
            idx = d + symptoms.shape[1]
            if rng.random() < _sigmoid(-3.6 + 0.75 * float(symptoms[:, idx].max()) + 0.4 * latent.frailty):
                dropped_at = d
                break
            if rng.random() < 0.8 and _free(d, stays):
                days.add(d)
    latent.pro_dropout_day = dropped_at
    for d in clinic_days:
        if dropped_at is not None and d > dropped_at and rng.random() < 0.5:
            continue
        idx = d + symptoms.shape[1]
        p = 0.78 * math.exp(-0.2 * max(0.0, float(symptoms[0, idx]) - 2))
        if rng.random() < p:
            days.add(d)
    forms = []
    for d in sorted(days):
        idx = d + symptoms.shape[1]
        responses = []
        for symptom, attributes in PRO_ATTRIBUTES.items():
            level = float(symptoms[SYMPTOMS.index(PRO_SYMPTOM[symptom]), idx])
            first = None
            for i, attribute in enumerate(attributes):
                if i and first == 0:
                    score = 0
                else:
                    shift = -0.35 if attribute == "interference" else (0.1 if attribute == "frequency" else 0.0)
                    score = int(np.clip(round(level + shift + rng.normal(0, 0.5)), 0, 4))
                if i == 0:
                    first = score
                responses.append({"symptom": symptom, "attribute": attribute, "score": score})
        forms.append((d, responses))
    return forms
