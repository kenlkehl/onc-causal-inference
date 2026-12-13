"""Documented columns computed from a patient's record (modalities, note metadata, documented facts).

Each value follows its definition in the record realism contract. Lab values are the latest
result in the lab modality; cadence columns count dated notes by type; longitudinal, presence,
and PRO-CTCAE columns read the corresponding modalities. Latent state never enters.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .contract import DOCUMENTED_COLUMNS, NULLABLE_COLUMNS

_LAB_COLUMN = {
    "creatinine": "creatinine", "albumin": "albumin", "hemoglobin": "hemoglobin", "platelets": "platelets",
    "anc": "neutrophils_abs", "ldh": "ldh", "bilirubin": "bilirubin", "alt": "alt",
}
_FRAILTY = ("falls", "weight_loss", "adl_help", "cognitive", "incontinence", "slow_gait", "limited_support")
_COMORBIDITIES = ("diabetes", "heart_failure", "copd", "ckd", "prior_mi", "hearing_loss")


def _lab_series(labs: list[dict], component: str) -> list[tuple[int, float]]:
    out = []
    for event in labs:
        for r in event["results"]:
            if r["component"] == component:
                out.append((int(event["day_from_index"]), float(r["value"])))
    return out


def _burst(days, width: int) -> int:
    """Largest number of the given days within one window [d, d + width]."""
    days = sorted(days)
    best, lo = 0, 0
    for hi, d in enumerate(days):
        while days[lo] < d - width:
            lo += 1
        best = max(best, hi - lo + 1)
    return best


def _slope(xs, ys) -> float:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    dx = x - x.mean()
    return float((dx * (y - y.mean())).sum() / (dx * dx).sum())


def _crcl(age: int, male: int, weight: float, creatinine: float) -> float:
    return (140 - age) * weight / (72 * creatinine) * (1.0 if male else 0.85)


def documented_row(record: dict, static, notes_meta: list[dict], features: dict) -> dict:
    """The documented columns of one patient.

    ``notes_meta`` lists every note in order with ``day``, ``note_type``, ``subtype``, and ``ecog``
    (the ECOG value an oncology clinic note states, else None).
    """
    row: dict = {"patient_id": int(record["patient_id"])}
    labs, vitals, encounters, pros = record["labs"], record["vitals"], record["encounters"], record["pros"]
    weights = [(int(v["day_from_index"]), float(v["weight_kg"])) for v in vitals]
    row["age"] = int(static.age)
    row["male"] = int(static.male)
    row["height_cm"] = int(static.height_cm)
    row["weight_kg"] = round(weights[-1][1], 1)
    onc = [n for n in notes_meta if n["note_type"] in ("oncology_consult", "oncology_progress")]
    row["ecog"] = int(onc[-1]["ecog"])
    row["neuropathy_grade"] = int(static.neuropathy_grade)
    row["medication_count"] = int(static.medication_count)
    row["polypharmacy"] = int(static.medication_count >= 5)
    series = {col: _lab_series(labs, comp) for col, comp in _LAB_COLUMN.items()}
    for col in _LAB_COLUMN:
        row[col] = series[col][-1][1]
    for k in _COMORBIDITIES:
        row[k] = int(static.comorbidities[k])
    for k in _FRAILTY:
        row[k] = int(static.deficits[k])
    row["frailty_count"] = sum(row[k] for k in _FRAILTY) + row["polypharmacy"]
    crcl = _crcl(row["age"], row["male"], row["weight_kg"], row["creatinine"])
    row["crcl"] = crcl
    row["calvert_term"] = min(crcl, 125.0) + 25.0
    row["log_ldh_ratio"] = math.log(row["ldh"] / 250.0)
    row["ecog_band"] = 0 if row["ecog"] <= 1 else (1 if row["ecog"] == 2 else 2)
    row["platelet_band"] = 0 if row["platelets"] >= 100 else (1 if row["platelets"] >= 50 else 2)
    row["bilirubin_band"] = 0 if row["bilirubin"] <= 1.8 else (1 if row["bilirubin"] <= 3.6 else 2)
    row["insurance_tier"] = int(static.insurance_tier)
    for k in ("transport_barrier", "financial_distress", "outside_fragmented_care"):
        row[k] = int(static.barriers[k])
    row["ses_barrier_score"] = int(row["insurance_tier"] == 2) + row["transport_barrier"] \
        + row["financial_distress"] + row["outside_fragmented_care"]

    # Note cadence.
    def count(days_back: int, pred) -> int:
        return sum(1 for n in notes_meta if n["day"] >= -days_back and pred(n))

    note_days = [n["day"] for n in notes_meta if -365 <= n["day"] < 0]
    row["note_count_180"] = count(180, lambda n: True)
    row["note_burst_14d"] = _burst(note_days, 14)
    row["phone_contact_count_180"] = count(180, lambda n: n["note_type"] == "phone_portal")
    row["triage_call_count_90"] = count(90, lambda n: n["subtype"] == "symptom_triage")
    row["portal_message_count_180"] = count(180, lambda n: n["subtype"] == "portal_message")
    row["nursing_contact_count_180"] = count(180, lambda n: n["note_type"] == "nursing")
    row["social_work_note_count_180"] = count(180, lambda n: n["note_type"] == "social_work")
    triage = [n["day"] for n in notes_meta if n["subtype"] == "symptom_triage" and n["day"] >= -180]
    row["days_since_triage_call"] = -max(triage) if triage else 180

    # Longitudinal summaries.
    weight_by_day = dict(weights)
    cr_days = [(d, v) for d, v in series["creatinine"] if d >= -180 and d in weight_by_day]
    if len({d for d, _ in cr_days}) >= 2:
        values = [_crcl(row["age"], row["male"], weight_by_day[d], v) for d, v in cr_days]
        row["crcl_slope_180"] = _slope([d for d, _ in cr_days], values) * 30
    else:
        row["crcl_slope_180"] = 0.0
    row["ed_visits_90"] = sum(1 for e in encounters if e["setting"] == "emergency" and e["day_from_index"] >= -90)
    w180 = [(d, w) for d, w in weights if d >= -180]
    row["weight_change_180"] = 100.0 * (w180[-1][1] - w180[0][1]) / w180[0][1] if len(w180) >= 2 else 0.0
    recent = [v for d, v in series["ldh"] if d >= -60]
    before = [v for d, v in series["ldh"] if -180 <= d <= -61]
    row["ldh_jump_60"] = (math.log(np.mean(recent)) - math.log(np.mean(before))) if recent and before else 0.0
    plt180 = [v for d, v in series["platelets"] if d >= -180]
    row["platelet_nadir_180"] = min(plt180) if plt180 else row["platelets"]
    anc180 = [v for d, v in series["anc"] if d >= -180]
    row["anc_cv_180"] = float(np.std(anc180) / np.mean(anc180)) if len(anc180) >= 2 else 0.0
    discharges = [e["day_from_index"] for e in encounters if e["setting"] == "inpatient"
                  and -365 <= e["day_from_index"] < 0]
    row["days_since_discharge"] = float(-max(discharges)) if discharges else float("nan")

    # Observation presence.
    lab_days = sorted({int(e["day_from_index"]) for e in labs if -365 <= e["day_from_index"] < 0})
    row["lab_burst_14d"] = _burst(lab_days, 14)
    recent_labs = sum(1 for d in lab_days if d >= -30)
    earlier_labs = sum(1 for d in lab_days if -180 <= d <= -31)
    row["lab_cadence_ratio"] = (recent_labs + 0.5) / (earlier_labs / 5 + 0.5)
    events = []
    for modality_events in (labs, vitals, encounters, record["notes"]):
        events += sorted({int(e["day_from_index"]) for e in modality_events if -365 <= e["day_from_index"] < 0})
    row["cross_modal_burst_7d"] = _burst(events, 7)

    # PRO-CTCAE.
    forms = [(int(p["day_from_index"]), {(r["symptom"], r["attribute"]): r["score"] for r in p["responses"]})
             for p in pros if -365 <= p["day_from_index"] < 0]
    form_days = sorted({d for d, _ in forms})
    if forms:
        row["pro_fatigue"] = float(forms[-1][1][("fatigue", "severity")])
        row["pro_pain_mean"] = float(np.mean([f[("general_pain", "severity")] for _, f in forms]))
        row["pro_dyspnea_mean"] = float(np.mean([f[("shortness_of_breath", "severity")] for _, f in forms]))
        row["pro_appetite_mean"] = float(np.mean([f[("decreased_appetite", "severity")] for _, f in forms]))
    else:
        for k in ("pro_fatigue", "pro_pain_mean", "pro_dyspnea_mean", "pro_appetite_mean"):
            row[k] = float("nan")
    if len(form_days) >= 2:
        row["pro_fatigue_slope"] = _slope([d for d, _ in forms], [f[("fatigue", "severity")] for _, f in forms]) * 30
    else:
        row["pro_fatigue_slope"] = 0.0
    row["pro_dropoff_60d"] = sum(1 for d, _ in forms if d >= -60) - 0.5 * sum(1 for d, _ in forms if -180 <= d <= -61)
    row["pro_burst_14d"] = _burst(form_days, 14)
    outpatient_days = {int(e["day_from_index"]) for e in encounters if e["setting"] == "outpatient"
                       and -365 <= e["day_from_index"] < 0}
    row["pro_completion_rate"] = min(2.0, len(form_days) / (len(outpatient_days) + 4))
    row["has_pro_modality"] = int(bool(forms))
    recent_forms = [d for d in form_days if -180 <= d <= -1]
    row["pro_count_180"] = len(recent_forms)
    row["pro_recency_days"] = -recent_forms[-1] if recent_forms else 180
    for column, value in features.items():
        row[column] = int(value)
    return row


def documented_frame(rows: list[dict], feature_columns: list[str]) -> pd.DataFrame:
    """Typed table: integers for binary, ordinal, and count columns; floats for continuous and nullable ones."""
    frame = pd.DataFrame(rows, columns=["patient_id", *(c.name for c in DOCUMENTED_COLUMNS), *feature_columns])
    frame["patient_id"] = frame["patient_id"].astype("int64")
    for c in DOCUMENTED_COLUMNS:
        if c.type == "continuous" or c.name in NULLABLE_COLUMNS:
            frame[c.name] = frame[c.name].astype("float64").round(6)
        else:
            frame[c.name] = frame[c.name].astype("int64")
    for name in feature_columns:
        frame[name] = frame[name].astype("int64")
    return frame


def notes_meta(plans) -> list[dict]:
    out = []
    for p in plans:
        ecog = None
        for s in p.narrative_sections:
            for f in s.facts:
                if f.kind == "ecog":
                    ecog = int(f.value)
        out.append({"day": p.day, "note_type": p.note_type, "subtype": p.subtype, "ecog": ecog})
    return out


__all__ = ["documented_frame", "documented_row", "notes_meta"]
