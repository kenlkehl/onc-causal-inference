"""Pretreatment oncology visits and patient-reported symptom histories."""

import math

import numpy as np

from .pro_ctcae import weekly_assessments
from .structured_data import LAB_REFERENCE_RANGES


def _expit(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

DAYS_PER_YEAR = 365.25
LEGACY_MODALITIES = ("notes", "labs", "encounters", "vitals")
MODALITIES = (*LEGACY_MODALITIES, "pros")
DIFFERENTIAL = ("neutrophils", "lymphocytes", "monocytes", "eosinophils", "basophils")
LAB_UNITS = {name: info[0] for name, info in LAB_REFERENCE_RANGES.items()}
LAB_UNITS.update(mcv="fL", mch="pg", mchc="g/dL", rdw="%", total_protein="g/dL")
LAB_UNITS.update({f"{cell}_abs": "k/uL" for cell in DIFFERENTIAL})
LAB_UNITS.update({f"{cell}_pct": "%" for cell in DIFFERENTIAL})

# Each entry is an alternative narration of the same performance limitation.
FUNCTION = (
    ("Keeping up with work and all usual activities.", "Remains fully active."),
    (
        "Independent at home but avoids strenuous chores.",
        "Light housework is manageable; heavy tasks are tiring.",
    ),
    (
        "Up for most of the day and manages self-care, but unable to work.",
        "Ambulatory and independent with dressing, though unable to resume usual work.",
    ),
    (
        "Needs help with dressing and spends most waking hours in a chair.",
        "Limited self-care; in bed or a chair for much of the day.",
    ),
)


def _append(events, day, **observation):
    previous = events[-1]["day_from_index"] if events else None
    events.append(
        dict(
            day_from_index=day,
            delta_years=None if previous is None else (day - previous) / DAYS_PER_YEAR,
            **observation,
        )
    )


def _cbc(rng, burden):
    wbc = round(_clip(float(rng.normal(7.2 + 1.1 * burden, 0.9)), 2.5, 22.0), 2)
    # Correlated, compositional five-part differential. Each draw totals 100%.
    fractions = np.array([3.8 * math.exp(0.34 * burden), 1.8, 0.53, 0.18, 0.05])
    fractions = rng.dirichlet(20 * fractions)
    hgb = _clip(float(rng.normal(12.9 - 0.8 * burden, 0.55)), 7.0, 18.0)
    mcv = _clip(float(rng.normal(89.0, 3.0)), 72.0, 108.0)
    hct = hgb * float(rng.normal(3.0, 0.05))
    rbc = hct * 10.0 / mcv
    values = dict(
        wbc=wbc,
        hemoglobin=round(hgb, 1),
        hematocrit=round(hct, 1),
        rbc=round(rbc, 2),
        mcv=round(mcv, 1),
        mch=round(10.0 * hgb / rbc, 1),
        mchc=round(100.0 * hgb / hct, 1),
        rdw=round(float(rng.normal(14.0, 0.8)), 1),
        platelets=round(_clip(float(rng.normal(250.0 + 15.0 * burden, 30.0)), 80.0, 650.0)),
    )
    for cell, fraction in zip(DIFFERENTIAL, fractions):
        f = float(fraction)
        values[f"{cell}_abs"] = round(wbc * f, 3)
        values[f"{cell}_pct"] = round(100.0 * f, 2)
    return values


def _chemistry(rng, burden, creatinine, comprehensive):
    values = dict(
        sodium=float(rng.normal(139.0 - 0.6 * burden, 1.8)),
        potassium=float(rng.normal(4.2, 0.26)),
        chloride=float(rng.normal(103.0, 2.1)),
        co2=float(rng.normal(25.0, 1.6)),
        bun=max(4.0, float(rng.normal(8.0 + 9.0 * creatinine, 2.0))),
        creatinine=creatinine,
        glucose=max(55.0, float(rng.normal(99.0, 13.0))),
        calcium=float(rng.normal(9.3, 0.35)),
    )
    if comprehensive:
        albumin = _clip(float(rng.normal(3.9 - 0.22 * burden, 0.2)), 2.0, 5.4)
        values.update(
            albumin=albumin,
            total_protein=albumin + float(rng.normal(2.9, 0.2)),
            bilirubin=float(rng.lognormal(-0.45, 0.28)),
            alp=float(rng.lognormal(4.45, 0.23)),
            ast=float(rng.lognormal(3.23, 0.24)),
            alt=float(rng.lognormal(3.19, 0.29)),
        )
    return {name: round(value, 2) for name, value in values.items()}


def _panel(events, day, panel, values):
    results = [
        {"component": key, "value": float(value), "unit": LAB_UNITS[key]}
        for key, value in values.items()
    ]
    _append(events, day, panel=panel, results=results)


def _vitals(rng, weight, burden, baseline_bp):
    diastolic = round(float(rng.normal(baseline_bp, 3.0)))
    return dict(
        weight_kg=round(weight, 1),
        systolic_mmhg=diastolic + round(float(rng.normal(47.0, 5.0))),
        diastolic_mmhg=diastolic,
        pulse_bpm=round(float(rng.normal(78.0 + 4.0 * burden, 5.0))),
        respirations_per_min=round(_clip(float(rng.normal(16.0 + burden, 1.1)), 10.0, 30.0)),
        temperature_c=round(float(rng.normal(36.8, 0.25)), 1),
        spo2_pct=round(_clip(float(rng.normal(96.7 - burden, 1.0)), 85.0, 100.0)),
    )


def _note(rng, age, performance, previous_performance, emergency, hemoglobin, population, clinic):
    setting = "Emergency department" if emergency else clinic
    activity = rng.choice(FUNCTION[performance])
    common = rng.choice(
        (
            "Appetite varies from day to day.",
            "Sleep has been interrupted.",
            "Discussed home support.",
            "No new pain reported.",
        )
    )
    text = f"{setting} visit. {age}-year-old with {population}. {activity} {common}"
    if previous_performance is not None:
        if performance > previous_performance:
            text += " Activity tolerance has declined since the previous assessment."
        elif performance < previous_performance:
            text += " Daily activity has improved since the last assessment."
    if hemoglobin is not None and rng.random() < 0.45:
        text += f" Hemoglobin today {hemoglobin:.1f} g/dL."
    return text


# Realistic baseline oncology comorbidities / metastatic codes paired with
# baseline log-odds and frailty coupling so encounter embeddings train broadly.
_COMORBIDITY_CODES = (
    ("I10", -0.1, 0.35),      # Essential hypertension
    ("E11.9", -1.4, 0.35),    # Type 2 diabetes mellitus
    ("E78.5", -0.6, 0.20),    # Hyperlipidemia
    ("J44.9", -1.7, 0.55),    # COPD
    ("N18.3", -2.1, 0.50),    # Chronic kidney disease stage 3
    ("I48.91", -2.2, 0.45),   # Atrial fibrillation
    ("I50.9", -2.5, 0.65),    # Heart failure
    ("F32.9", -1.5, 0.30),    # Depressive disorder
    ("K21.9", -1.0, 0.15),    # GERD
    ("G62.9", -1.8, 0.35),    # Peripheral neuropathy
    ("I82.409", -2.3, 0.45),  # Deep vein thrombosis
    ("C79.51", -1.6, 0.55),   # Secondary malignant neoplasm of bone
    ("C78.7", -1.8, 0.55),    # Secondary malignant neoplasm of liver
    ("C78.00", -1.7, 0.50),   # Secondary malignant neoplasm of lung
    ("C79.31", -2.4, 0.60),   # Secondary malignant neoplasm of brain
    ("C78.6", -2.3, 0.55),    # Secondary malignant neoplasm of retroperitoneum/peritoneum
)


def simulate_history(seed, patient_id, *, include_pros=True, question=None):
    """Return observations up to the treatment decision for one synthetic patient."""
    rng = np.random.default_rng([seed, patient_id, 1])
    population = question["population"] if question else "lung cancer"
    diagnosis = question["icd10cm"] if question else "C34.90"
    clinic = "Medical oncology" if question else "Thoracic oncology"
    age_at_index = float(rng.uniform(40, 86))
    frailty, renal, drift = rng.normal(size=3)
    # Sicker patients have modestly more frequent pretreatment visits.
    mean_visits = _clip(7.5 + 1.1 * frailty, 4.5, 11.5)
    n_visits = int(_clip(round(float(rng.normal(mean_visits, 2.0))), 4, 12))
    gap_scale = _clip(1.0 - 0.12 * frailty, 0.65, 1.35)
    gaps = np.clip(np.rint(rng.integers(10, 85, n_visits - 1) * gap_scale), 7, 110).astype(int)
    days = -int(rng.integers(1, 22)) - np.r_[np.cumsum(gaps)[::-1], 0]
    record = {name: [] for name in (MODALITIES if include_pros else LEGACY_MODALITIES)}
    visit_burden = []
    base_weight = float(rng.uniform(52, 112))
    weight_slope = float(rng.normal(-2.5 - 1.7 * drift, 3.0))
    baseline_bp = float(rng.normal(77.0, 7.0))
    comorbidities = [
        code
        for code, base_logit, slope in _COMORBIDITY_CODES
        if rng.random() < _expit(base_logit + slope * frailty + 0.015 * (age_at_index - 63.0))
    ]
    fluctuation = 0.0
    previous_performance = None
    first_day = int(days[0])
    for i, visit_day in enumerate(days):
        day = int(visit_day)
        years = (day - first_day) / DAYS_PER_YEAR
        fluctuation = 0.65 * fluctuation + float(rng.normal(0.0, 0.32))
        burden = _clip(frailty + drift * years + fluctuation, -3.0, 3.0)
        visit_burden.append(burden)
        creatinine = _clip(
            1.02 + 0.22 * renal + (0.03 + 0.13 * drift) * years + float(rng.normal(0.0, 0.045)),
            0.35,
            4.5,
        )
        weight = _clip(base_weight + weight_slope * years + float(rng.normal(0.0, 0.7)), 38.0, 155.0)
        performance = int(_clip(round(1.1 + 0.75 * burden), 0, 3))
        emergency = rng.random() < _expit(-1.85 + 0.8 * burden)
        inpatient = (not emergency) and (rng.random() < _expit(-3.1 + 0.9 * burden))
        if emergency:
            setting = "emergency"
        elif inpatient:
            setting = "inpatient"
        elif rng.random() < 0.16:
            setting = "infusion"
        elif rng.random() < 0.10:
            setting = "telehealth"
        else:
            setting = "outpatient"

        # The endpoints anchor change over time; intermediate visits have
        # severity-informed documentation and ordering patterns.
        anchor = i == 0 or i == n_visits - 1
        cbc_prob = _expit(0.95 + 0.35 * burden)
        chem_prob = _expit(0.65 + 0.35 * burden)
        vital_prob = _expit(1.65 + 0.25 * burden) if setting != "telehealth" else 0.15
        note_prob = _expit(1.10 + 0.25 * burden)
        hemoglobin = None
        cbc = None
        chem = None
        comprehensive = False
        if anchor or rng.random() < cbc_prob:
            cbc = _cbc(rng, burden)
            _panel(record["labs"], day, "CBC_DIFF", cbc)
            hemoglobin = cbc["hemoglobin"]
        if anchor or rng.random() < chem_prob:
            comprehensive = rng.random() < 0.55
            chem = _chemistry(rng, burden, creatinine, comprehensive)
            _panel(record["labs"], day, "CMP" if comprehensive else "BMP", chem)
        if anchor or rng.random() < vital_prob:
            _append(record["vitals"], day, **_vitals(rng, weight, burden, baseline_bp))
        if anchor or rng.random() < note_prob:
            text = _note(
                rng,
                int(age_at_index + day / DAYS_PER_YEAR),
                performance,
                previous_performance,
                emergency,
                hemoglobin,
                population,
                clinic,
            )
            _append(record["notes"], day, text=f"{text} ECOG performance status: {performance}.")
            previous_performance = performance

        diagnoses = [diagnosis]
        if emergency or inpatient:
            diagnoses.append("R06.02" if burden > 0 else "R53.83")
        if burden > 0.6 and rng.random() < 0.45:
            diagnoses.append(str(rng.choice(["R53.83", "G89.3", "R11.0", "R63.4"])))
        if cbc is not None:
            if cbc["hemoglobin"] < 11.2:
                diagnoses.append("D64.9")
            if cbc["neutrophils_abs"] < 1.5:
                diagnoses.append("D70.9")
            if cbc["platelets"] < 140:
                diagnoses.append("D69.6")
        if chem is not None:
            if chem["creatinine"] > 1.5:
                diagnoses.append("N17.9" if burden > 0.8 else "N18.3")
            if chem["sodium"] < 135:
                diagnoses.append("E87.1")
        for code in comorbidities:
            if rng.random() < (0.65 if anchor or inpatient else 0.30):
                diagnoses.append(code)
        diagnoses = list(dict.fromkeys(diagnoses))

        if emergency:
            cpts = ["99284"]
            if burden > 0.8:
                cpts.append("99285")
        elif inpatient:
            cpts = ["99223"]
        elif setting == "infusion":
            cpts = ["96413", "96365"]
        elif setting == "telehealth":
            cpts = ["99213"]
        else:
            cpts = ["99215" if burden > 0.9 else ("99214" if burden > -0.6 else "99213")]
        if cbc is not None:
            cpts.extend(["36415", "85025"])
        if chem is not None:
            cpts.append("80053" if comprehensive else "80048")
        if (anchor or emergency or inpatient) and rng.random() < 0.35:
            cpts.append(str(rng.choice(["71260", "74177", "70553", "78815"])))
        cpts = list(dict.fromkeys(cpts))

        _append(
            record["encounters"],
            day,
            setting=setting,
            icd10cm=diagnoses,
            cpt=cpts,
        )
    if include_pros:
        survey_rng = np.random.default_rng([seed, patient_id, 3])
        for day, form in weekly_assessments(survey_rng, days, visit_burden):
            _append(record["pros"], day, **form)
    return record


def history_features(record):
    """Summaries read by the treatment and potential-outcome equations."""
    labs = record["labs"]
    creatinine = [
        (panel["day_from_index"], item["value"])
        for panel in labs
        for item in panel["results"]
        if item["component"] == "creatinine"
    ]
    last_cbc = next(panel for panel in reversed(labs) if panel["panel"] == "CBC_DIFF")
    diff = {r["component"]: r["value"] for r in last_cbc["results"]}
    first, last = record["vitals"][0], record["vitals"][-1]
    span = (last["day_from_index"] - first["day_from_index"]) / DAYS_PER_YEAR
    (d0, cr0), (d1, cr1) = creatinine[0], creatinine[-1]
    recorded_ecog = record["notes"][-1]["text"].rsplit(" ECOG performance status: ", 1)[1]
    features = dict(
        latest_ecog=float(recorded_ecog.rstrip(".")),
        log_nlr=float(np.log(diff["neutrophils_abs"] / diff["lymphocytes_abs"])),
        creatinine_slope=(cr1 - cr0) * DAYS_PER_YEAR / (d1 - d0),
        weight_loss_per_year=100
        * (first["weight_kg"] - last["weight_kg"])
        / first["weight_kg"]
        / span,
        recent_ed_visits=float(
            sum(
                e["setting"] == "emergency" and e["day_from_index"] >= -180
                for e in record["encounters"]
            )
        ),
    )
    if "pros" in record:
        # The simulator collects fatigue at the final assessment for every enrollee.
        scores = [
            item["score"]
            for form in record["pros"]
            for item in form["responses"]
            if item["symptom"] == "fatigue"
            and item["attribute"] == "interference"
            and item["score"] is not None
        ]
        features["mean_fatigue_interference"] = float(np.mean(scores)) if scores else 0.0
    return features


PRESENCE_REGIMES = ("mcar", "severity_burst", "pro_dropout", "access_collider", "mixed")

_ACCESS_BARRIER_NOTES = (
    "Social work notes unreliable transportation and >90-minute travel to clinic with intermittent outside lab follow-up.",
    "Reports financial distress with copays and fragmented primary care at outside community clinics.",
    "Medicaid coverage; reports transportation barriers causing missed routine clinic and laboratory visits.",
)
_ACCESS_STABLE_NOTES = (
    "Reliable transportation to clinic; all oncology and primary care consolidated within this health system.",
    "Commercial insurance with strong caregiver support and no reported financial or travel barriers.",
)


def _max_window(sorted_days: list[float], width: float) -> int:
    if not sorted_days:
        return 0
    best = 1
    left = 0
    for right in range(len(sorted_days)):
        while sorted_days[right] - sorted_days[left] > width:
            left += 1
        span = right - left + 1
        if span > best:
            best = span
    return best


def _presence_stats_for_days(days: list[float]) -> tuple[int, float, float, float]:
    """Return ``(burst_14d, median_gap, dropoff_60d, count_180)`` from sorted event days."""
    if not days:
        return 0, 0.0, 0.0, 0.0
    sdays = sorted(days)
    burst14 = _max_window(sdays, 14.0)
    if len(sdays) >= 2:
        gaps = sorted(max(0.0, sdays[i] - sdays[i - 1]) for i in range(1, len(sdays)))
        mid = len(gaps) // 2
        med_gap = gaps[mid] if len(gaps) % 2 == 1 else 0.5 * (gaps[mid - 1] + gaps[mid])
    else:
        med_gap = 0.0
    c0_60 = sum(1 for d in sdays if d >= -60.0)
    c61_180 = sum(1 for d in sdays if -180.0 <= d < -60.0)
    dropoff = math.log((c0_60 + 0.5) / (c61_180 + 0.5))
    c180 = float(sum(1 for d in sdays if d >= -180.0))
    return burst14, med_gap, dropoff, c180


def simulate_informative_presence_history(
    seed,
    patient_id,
    *,
    include_pros=True,
    question=None,
    presence_regime: str = "mixed",
    active_modalities: tuple[str, ...] | None = None,
):
    """Simulate a 5-modality pretreatment history with realistic bursts, dropout, and access colliders.

    Supports both non-informative (``presence_regime="mcar"``) and informative
    (``"severity_burst"``, ``"pro_dropout"``, ``"access_collider"``, ``"mixed"``)
    within-modality and patient-level missingness patterns:
      * Sub-weekly and daily inpatient CBC/BMP/vital bursts (no 7-day gap floor or 12-visit cap)
      * Hawkes self-exciting ED clusters coupled to frailty and acute burden
      * Informative within-modality PRO-CTCAE drop-off and patient-level 0-PRO absence
      * Healthcare access / SES factor creating ``Severity -> Density <- Access`` colliders
        plus natural plain-text access/SES documentation inside notes
      * Pure MCAR random scheduling/panel/PRO omissions so not all sparsity is informative
    """
    rng = np.random.default_rng([seed, patient_id, 11])
    population = question["population"] if question else "lung cancer"
    diagnosis = question["icd10cm"] if question else "C34.90"
    clinic = "Medical oncology" if question else "Thoracic oncology"

    age_at_index = float(rng.uniform(40, 86))
    frailty, renal, drift = rng.normal(size=3)
    rho_fa = -0.25 if presence_regime in ("access_collider", "mixed") else 0.0
    access = float(rho_fa * frailty + math.sqrt(1.0 - rho_fa * rho_fa) * rng.normal())
    acute_factor = float(0.45 * frailty + rng.normal())
    workflow_noise = float(rng.normal())

    is_mcar = presence_regime == "mcar"
    # Outpatient visits over days [-360, -1] (no >=7d gap clamp or 12-visit cap)
    if is_mcar:
        n_outpt = int(_clip(round(float(rng.normal(7.0 + 2.0 * workflow_noise, 3.0))), 2, 18))
    elif presence_regime == "access_collider":
        n_outpt = int(_clip(round(float(rng.normal(7.5 + 1.4 * frailty + 2.2 * access, 2.5))), 1, 20))
    else:
        n_outpt = int(_clip(round(float(rng.normal(7.5 + 1.5 * frailty + 1.6 * access + 0.8 * workflow_noise, 2.6))), 1, 20))

    raw_days = sorted({int(d) for d in rng.integers(-350, -1, size=max(n_outpt, 1))})
    if not raw_days or raw_days[-1] < -21:
        raw_days.append(-int(rng.integers(1, 18)))
    raw_days = sorted(set(raw_days))

    # Hawkes-like self-exciting ED clusters + inpatient admissions with daily lab/vital bursts
    ed_days: list[int] = []
    inpt_burst_days: set[int] = set()
    inpt_discharge_days: list[int] = []
    if is_mcar:
        ed_base = 0.004 * math.exp(0.35 * workflow_noise)
    else:
        ed_base = 0.003 * math.exp(_clip(0.55 * frailty + 0.65 * acute_factor, -2.5, 2.5))
    exc = 0.0
    decay = math.exp(-1.0 / 12.0)
    for d in range(-240, -1):
        exc *= decay
        if rng.random() < min(0.45, ed_base + exc):
            ed_days.append(d)
            exc += 0.035
            admit_p = 0.30 if is_mcar else _clip(0.32 + 0.14 * frailty + 0.10 * acute_factor, 0.08, 0.78)
            if d <= -8 and rng.random() < admit_p:
                los = int(rng.integers(2, 8))  # 2..7 daily inpatient lab/vital days
                discharge = min(-2, d + los)
                for bd in range(d + 1, discharge + 1):
                    inpt_burst_days.add(bd)
                inpt_discharge_days.append(discharge)

    # Combine chronological day events cleanly
    day_setting: dict[int, str] = {}
    for d in raw_days:
        day_setting[d] = "outpatient"
    for d in sorted(inpt_burst_days):
        day_setting[d] = "inpatient"
    for d in ed_days:
        day_setting[d] = "emergency"
    all_days = sorted(day_setting.keys())

    record = {name: [] for name in (MODALITIES if include_pros else LEGACY_MODALITIES)}
    base_weight = float(rng.uniform(52, 112))
    weight_slope = float(rng.normal(-2.5 - 1.7 * drift, 3.0))
    baseline_bp = float(rng.normal(77.0, 7.0))
    comorbidities = [
        code
        for code, base_logit, slope in _COMORBIDITY_CODES
        if rng.random() < _expit(base_logit + slope * frailty + 0.015 * (age_at_index - 63.0))
    ]

    fluctuation = 0.0
    previous_performance = None
    first_day = all_days[0]
    visit_burden: list[float] = []
    outpt_days_list: list[int] = []
    access_text_written = False

    # Patient-level occasional modality omission (both MCAR and informative access/severity)
    # Kept modest so cohort-level active modalities retain rich variation across patients.
    p_drop_pro_pat = (
        0.18 if is_mcar else _expit(-1.5 + 0.65 * frailty - 0.85 * access)
    )
    drop_pro_patient = bool(
        include_pros
        and presence_regime in ("pro_dropout", "access_collider", "mixed", "mcar")
        and (rng.random() < p_drop_pro_pat)
    )
    # Never drop the ONLY active modality for every patient, but patient-level 0-PROs in PRO-only
    # cohorts (up to ~20%) legitimately tests informative absence within PRO-only cohorts too!

    for i, day in enumerate(all_days):
        setting = day_setting[day]
        years = (day - first_day) / DAYS_PER_YEAR
        fluctuation = 0.65 * fluctuation + float(rng.normal(0.0, 0.30))
        acute_bump = 0.45 if setting in ("emergency", "inpatient") else 0.0
        burden = _clip(frailty + drift * years + fluctuation + acute_bump, -3.0, 3.0)
        if setting == "outpatient":
            outpt_days_list.append(day)
            visit_burden.append(burden)

        creatinine = _clip(
            1.02 + 0.22 * renal + (0.03 + 0.13 * drift) * years + 0.12 * acute_bump + float(rng.normal(0.0, 0.045)),
            0.35,
            4.8,
        )
        weight = _clip(base_weight + weight_slope * years + float(rng.normal(0.0, 0.7)), 38.0, 155.0)
        performance = int(_clip(round(1.1 + 0.75 * burden), 0, 3))
        is_last = i == len(all_days) - 1

        if setting == "inpatient":
            cbc_prob, chem_prob, vital_prob = 0.95, 0.85, 0.95
            note_prob = 0.70 if (day in inpt_discharge_days or i == 0) else 0.35
        elif setting == "emergency":
            cbc_prob, chem_prob, vital_prob, note_prob = 0.95, 0.90, 0.98, 0.60
        elif is_mcar:
            cbc_prob = 0.78
            chem_prob = 0.65
            vital_prob = 0.85
            note_prob = 0.75
        else:
            cbc_prob = _expit(0.85 + 0.35 * burden + 0.45 * access)
            chem_prob = _expit(0.55 + 0.35 * burden + 0.40 * access)
            vital_prob = _expit(1.40 + 0.25 * burden + 0.35 * access)
            note_prob = _expit(0.95 + 0.25 * burden + 0.55 * access)

        cbc = chem = None
        hemoglobin = None
        comprehensive = False
        if is_last or rng.random() < cbc_prob:
            cbc = _cbc(rng, burden)
            _panel(record["labs"], day, "CBC_DIFF", cbc)
            hemoglobin = cbc["hemoglobin"]
        if is_last or rng.random() < chem_prob:
            comprehensive = rng.random() < 0.55
            chem = _chemistry(rng, burden, creatinine, comprehensive)
            _panel(record["labs"], day, "CMP" if comprehensive else "BMP", chem)
        if is_last or rng.random() < vital_prob:
            _append(record["vitals"], day, **_vitals(rng, weight, burden, baseline_bp))
        if is_last or rng.random() < note_prob:
            text = _note(
                rng,
                int(age_at_index + day / DAYS_PER_YEAR),
                performance,
                previous_performance,
                setting == "emergency",
                hemoglobin,
                population,
                clinic,
            )
            if not access_text_written and (is_last or i == 0):
                if access < -0.75:
                    text += " " + str(rng.choice(_ACCESS_BARRIER_NOTES))
                elif access > 0.45:
                    text += " " + str(rng.choice(_ACCESS_STABLE_NOTES))
                access_text_written = True
            _append(record["notes"], day, text=f"{text} ECOG performance status: {performance}.")
            previous_performance = performance

        diagnoses = [diagnosis]
        if setting in ("emergency", "inpatient"):
            diagnoses.append("R06.02" if burden > 0 else "R53.83")
        if cbc is not None and cbc["hemoglobin"] < 11.2:
            diagnoses.append("D64.9")
        if chem is not None and chem["creatinine"] > 1.5:
            diagnoses.append("N17.9" if burden > 0.8 else "N18.3")
        for code in comorbidities:
            if rng.random() < (0.65 if is_last or setting == "inpatient" else 0.30):
                diagnoses.append(code)
        diagnoses = list(dict.fromkeys(diagnoses))
        if setting == "emergency":
            cpts = ["99284", "99285"] if burden > 0.8 else ["99284"]
        elif setting == "inpatient":
            cpts = ["99238" if day in inpt_discharge_days else "99232"]
        else:
            cpts = ["99215" if burden > 0.9 else ("99214" if burden > -0.6 else "99213")]
        _append(record["encounters"], day, setting=setting, icd10cm=diagnoses, cpt=cpts)

    # PRO-CTCAE surveys with informative within-modality dropout (and MCAR omissions)
    if include_pros and not drop_pro_patient:
        survey_rng = np.random.default_rng([seed, patient_id, 13])
        if not outpt_days_list:
            outpt_days_list = [all_days[0], all_days[-1]] if len(all_days) >= 2 else [all_days[-1]]
            visit_burden = [float(frailty)] * len(outpt_days_list)
        raw_pros = weekly_assessments(
            survey_rng,
            np.asarray(outpt_days_list, dtype=int),
            np.asarray(visit_burden, dtype=float),
        )
        for day, form in raw_pros:
            if is_mcar:
                keep_p = 0.72
            elif presence_regime in ("pro_dropout", "mixed"):
                # Informative dropout: sicker & lower-access patients stop answering in last 60 days!
                late_penalty = 1.15 if day >= -60 else 0.0
                keep_p = _expit(1.25 - 0.70 * frailty - 0.45 * max(drift, 0.0) + 0.65 * access - late_penalty * max(0.0, frailty + 0.3 - 0.5 * access))
            else:
                keep_p = _expit(1.0 + 0.65 * access - 0.35 * frailty)
            if survey_rng.random() < keep_p:
                _append(record["pros"], day, **form)

    if active_modalities is not None:
        keep_set = set(active_modalities)
        for name in list(record.keys()):
            if name not in keep_set:
                record[name] = []

    return record, {
        "latent_frailty": float(frailty),
        "latent_access": float(access),
        "latent_acute": float(acute_factor),
        "ses_barrier": float(1.0 if access < -0.75 else 0.0),
    }


def presence_feature_dict(record: dict) -> dict[str, float]:
    """Observed within-modality and cross-modal presence/burstiness/dropout features for causal DGPs."""
    lab_days = [float(e["day_from_index"]) for e in record.get("labs") or ()]
    vit_days = [float(e["day_from_index"]) for e in record.get("vitals") or ()]
    pro_days = [float(e["day_from_index"]) for e in record.get("pros") or ()]
    enc_events = record.get("encounters") or ()
    enc_days = [float(e["day_from_index"]) for e in enc_events]
    note_days = [float(e["day_from_index"]) for e in record.get("notes") or ()]

    lab_b14, lab_mgap, lab_drop, lab_c180 = _presence_stats_for_days(lab_days)
    vit_b14, vit_mgap, vit_drop, vit_c180 = _presence_stats_for_days(vit_days)
    pro_b14, pro_mgap, pro_drop, pro_c180 = _presence_stats_for_days(pro_days)
    enc_b14, enc_mgap, enc_drop, enc_c180 = _presence_stats_for_days(enc_days)
    note_b14, note_mgap, note_drop, note_c180 = _presence_stats_for_days(note_days)

    ed_90 = float(sum(1 for e in enc_events if e.get("setting") == "emergency" and float(e["day_from_index"]) >= -90))
    inpt_days = [float(e["day_from_index"]) for e in enc_events if e.get("setting") == "inpatient"]
    inpt_rec = math.exp(-max(0.0, -max(inpt_days)) / 60.0) if inpt_days else 0.0
    n_outpt = sum(1 for e in enc_events if e.get("setting") == "outpatient")
    pro_per_outpt = min(5.0, float(len(pro_days)) / float(max(n_outpt, 1))) if (pro_days or n_outpt > 0) else 0.0

    all_days = sorted([*lab_days, *vit_days, *pro_days, *enc_days, *note_days])
    xm_b7 = float(_max_window(all_days, 7.0))
    xm_b14 = float(_max_window(all_days, 14.0))
    n_modalities_present = float(sum(1 for d in (lab_days, vit_days, pro_days, enc_days, note_days) if d))

    return {
        "pres.lab_burst_14d": float(lab_b14),
        "pres.lab_median_gap": float(math.log1p(lab_mgap)),
        "pres.lab_dropoff_60d": float(lab_drop),
        "pres.lab_count_180": float(math.log1p(lab_c180)),
        "pres.vital_burst_14d": float(vit_b14),
        "pres.vital_dropoff_60d": float(vit_drop),
        "pres.vital_count_180": float(math.log1p(vit_c180)),
        "pres.pro_burst_14d": float(pro_b14),
        "pres.pro_median_gap": float(math.log1p(pro_mgap)),
        "pres.pro_dropoff_60d": float(pro_drop),
        "pres.pro_count_180": float(math.log1p(pro_c180)),
        "pres.has_pro_modality": 1.0 if pro_days else 0.0,
        "pres.enc_burst_14d": float(enc_b14),
        "pres.enc_dropoff_60d": float(enc_drop),
        "pres.ed_count_90d": ed_90,
        "pres.inpatient_recency": inpt_rec,
        "pres.note_burst_14d": float(note_b14),
        "pres.note_median_gap": float(math.log1p(note_mgap)),
        "pres.note_dropoff_60d": float(note_drop),
        "pres.note_count_180": float(math.log1p(note_c180)),
        "pres.cross_modal_burst_7d": xm_b7,
        "pres.cross_modal_burst_14d": xm_b14,
        "pres.pro_per_outpt_ratio": pro_per_outpt,
        "pres.n_modalities_present": n_modalities_present,
    }
