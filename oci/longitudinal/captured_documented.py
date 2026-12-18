"""Structured covariates that a practice can recover from a captured Stream C chart.

Only retained events and canonical note types enter this projection. The reference
table is used upstream to define the causal study. A missing key here means that
the value cannot be established from the visible chart.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from synthetic_data.rich_records.documented import _LAB_COLUMN, _burst, _slope
from synthetic_data.rich_records.vocab import BARRIERS, COMORBIDITIES

from .note_types import NOTE_TYPES

_BY_COMPONENT = {component: name for name, component in _LAB_COLUMN.items()}
_POSITIVE_CODES = {code: name for name, (_, _, code) in {**COMORBIDITIES, **BARRIERS}.items() if code}
CODE_PRESENCE_COLUMNS = frozenset(_POSITIVE_CODES.values())
_SEVERITY = {
    "fatigue": "pro_fatigue",
    "general_pain": "pro_pain_mean",
    "shortness_of_breath": "pro_dyspnea_mean",
    "decreased_appetite": "pro_appetite_mean",
}


def _note_counts(notes: list[dict], types: Sequence[int]) -> dict:
    days = []
    recent = []
    for note, kind in zip(notes, types, strict=True):
        day = note["day_from_index"]
        if -365 <= day < 0:
            days.append(day)
            if day >= -180:
                recent.append(NOTE_TYPES[kind] if 0 <= kind < len(NOTE_TYPES) else None)
    result = {"note_count_180": len(recent), "note_burst_14d": _burst(days, 14)}
    if None not in recent:
        result.update(
            phone_contact_count_180=recent.count("telephone") + recent.count("portal"),
            portal_message_count_180=recent.count("portal"),
            nursing_contact_count_180=recent.count("nursing"),
            social_work_note_count_180=recent.count("social_work"),
        )
    # The cache distinguishes telephone from portal but has no telephone reason.
    return result


def _lab_values(labs: list[dict]) -> dict:
    series = {name: [] for name in _LAB_COLUMN}
    for event in labs:
        for test in event["results"]:
            name = _BY_COMPONENT.get(test["component"])
            if name is not None:
                series[name].append((event["day_from_index"], float(test["value"])))
    values = {name: seq[-1][1] for name, seq in series.items() if seq}
    if "platelets" in values:
        p = values["platelets"]
        values["platelet_band"] = 0 if p >= 100 else (1 if p >= 50 else 2)
    if "bilirubin" in values:
        b = values["bilirubin"]
        values["bilirubin_band"] = 0 if b <= 1.8 else (1 if b <= 3.6 else 2)
    if values.get("ldh", 0) > 0:
        values["log_ldh_ratio"] = math.log(values["ldh"] / 250.0)
    recent = [v for d, v in series["ldh"] if d >= -60]
    earlier = [v for d, v in series["ldh"] if -180 <= d < -60]
    # These summaries have neutral values for sparse windows in the documented
    # contract. A disabled feed is handled separately by the caller.
    values.update(ldh_jump_60=0.0, anc_cv_180=0.0)
    if recent and earlier and min(recent) > 0 and min(earlier) > 0:
        values["ldh_jump_60"] = math.log(np.mean(recent)) - math.log(np.mean(earlier))
    platelets = [v for d, v in series["platelets"] if d >= -180]
    if "platelets" in values:
        values["platelet_nadir_180"] = min(platelets, default=values["platelets"])
    counts = [v for d, v in series["anc"] if d >= -180]
    if len(counts) >= 2 and np.mean(counts) > 0:
        values["anc_cv_180"] = np.std(counts) / np.mean(counts)
    return values


def _pro_values(pros: list[dict], encounters: list[dict], *, outpatient_available: bool) -> dict:
    forms = [p for p in pros if -365 <= p["day_from_index"] < 0]
    days = [p["day_from_index"] for p in forms]
    unique = sorted(set(days))
    recent = [d for d in unique if d >= -180]
    outpatient = {e["day_from_index"] for e in encounters
                  if e["setting"] == "outpatient" and -365 <= e["day_from_index"] < 0}
    values = {
        "pro_count_180": len(recent),
        "has_pro_modality": int(bool(forms)),
        "pro_dropoff_60d": sum(d >= -60 for d in days) - 0.5 * sum(-180 <= d < -60 for d in days),
        "pro_burst_14d": _burst(unique, 14),
        "pro_fatigue_slope": 0.0,
        "pro_recency_days": -recent[-1] if recent else 180,
    }
    if outpatient_available:
        values["pro_completion_rate"] = min(2.0, len(unique) / (len(outpatient) + 4))
    if forms:
        scores = [{r["symptom"]: r["score"] for r in p["responses"] if r["attribute"] == "severity"}
                  for p in forms]
        for symptom, name in _SEVERITY.items():
            series = [s.get(symptom, np.nan) for s in scores]
            valid = np.isfinite(series)
            if not valid.any():
                continue
            observed = np.asarray(series)[valid]
            if symptom == "fatigue":
                values[name] = observed[-1]
                when = np.asarray(days)[valid]
                if np.ptp(when) > 0:
                    values["pro_fatigue_slope"] = _slope(when, observed) * 30
            else:
                values[name] = observed.mean()
    return values


def captured_documented_row(
    row: dict, note_types: Sequence[int], *, unavailable_feeds: Sequence[str] = ()
) -> dict:
    """Recompute measurements from visible history. Counts describe retained events."""
    def history(feed):
        if feed in unavailable_feeds:
            return []
        return sorted((e for e in row[feed] if e["day_from_index"] < 0),
                      key=lambda e: e["day_from_index"])

    out = _note_counts(row["notes"], note_types)
    labs, vitals, encounters = history("labs"), history("vitals"), history("encounters")
    if "labs" not in unavailable_feeds:
        out.update(_lab_values(labs))
    if "pros" not in unavailable_feeds:
        # A complete feed with zero encounters has a defined denominator of four.
        available = not {"outpatient", "encounters"}.intersection(unavailable_feeds)
        out.update(_pro_values(history("pros"), encounters, outpatient_available=available))
    if "vitals" not in unavailable_feeds:
        out["weight_change_180"] = 0.0
    if vitals:
        out["weight_kg"] = round(vitals[-1]["weight_kg"], 1)
        weights = [(v["day_from_index"], v["weight_kg"]) for v in vitals if v["day_from_index"] >= -180]
        if len(weights) >= 2 and weights[0][1] > 0:
            out["weight_change_180"] = 100 * (weights[-1][1] - weights[0][1]) / weights[0][1]

    if "encounters" not in unavailable_feeds:
        out["ed_visits_90"] = sum(e["setting"] == "emergency" and e["day_from_index"] >= -90 for e in encounters)
    discharges = [e["day_from_index"] for e in encounters
                  if e["setting"] == "inpatient" and -365 <= e["day_from_index"] < 0]
    if discharges:
        out["days_since_discharge"] = -max(discharges)
    # Encounters contain only a subset of diagnoses. Absence of a code cannot rule one out.
    for encounter in encounters:
        for code in encounter.get("icd10cm", ()):
            if code in _POSITIVE_CODES:
                out[_POSITIVE_CODES[code]] = 1

    def days(events):
        return {e["day_from_index"] for e in events if -365 <= e["day_from_index"] < 0}

    lab_days = days(labs)
    if "labs" not in unavailable_feeds:
        out["lab_burst_14d"] = _burst(lab_days, 14)
        recent = sum(d >= -30 for d in lab_days)
        earlier = sum(-180 <= d < -30 for d in lab_days)
        out["lab_cadence_ratio"] = (recent + 0.5) / (earlier / 5 + 0.5)
    if not {"labs", "vitals", "encounters"}.intersection(unavailable_feeds):
        out["cross_modal_burst_7d"] = _burst(
            [*lab_days, *days(vitals), *days(encounters), *days(row["notes"])], 7
        )
    return out
