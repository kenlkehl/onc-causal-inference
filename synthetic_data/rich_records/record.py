"""The canonical patient row: ``patient_id, clinical_text, notes, labs, encounters, vitals, pros``.

Every modality event carries an integer ``day_from_index`` (at most -1) and ``delta_years``, the gap
to the modality's previous event in years (None for the first event), and each modality is sorted by
day. The Arrow schema matches the longitudinal featurizer's reader.
"""

from __future__ import annotations

import pyarrow as pa

from .contract import (
    DAYS_PER_YEAR,
    LAB_UNITS,
    NOTE_SEPARATOR,
    PANEL_COMPONENTS,
    PANELS,
    PRO_INSTRUMENT,
    RECALL_DAYS,
    VITAL_FIELDS,
)

_CLOCK = [("day_from_index", pa.int32()), ("delta_years", pa.float64())]


def _events(*fields) -> pa.DataType:
    return pa.list_(pa.struct([*_CLOCK, *fields]))


_RESULT = pa.struct([("component", pa.string()), ("value", pa.float64()), ("unit", pa.string())])
_RESPONSE = pa.struct([("symptom", pa.string()), ("attribute", pa.string()), ("score", pa.int8())])
RECORD_SCHEMA = pa.schema([
    ("patient_id", pa.int64()),
    ("clinical_text", pa.string()),
    ("notes", _events(("text", pa.string()))),
    ("labs", _events(("panel", pa.string()), ("results", pa.list_(_RESULT)))),
    ("encounters", _events(("setting", pa.string()), ("icd10cm", pa.list_(pa.string())),
                           ("cpt", pa.list_(pa.string())))),
    ("vitals", _events(("weight_kg", pa.float64()), ("temperature_c", pa.float64()),
                       *((name, pa.int16()) for name in VITAL_FIELDS[2:]))),
    ("pros", _events(("instrument", pa.string()), ("recall_days", pa.int8()), ("responses", pa.list_(_RESPONSE)))),
])


def with_clock(events: list[dict]) -> list[dict]:
    """Add ``delta_years`` to day-sorted events (None for the first)."""
    out = []
    previous = None
    for event in events:
        day = int(event["day_from_index"])
        if day > -1 or (previous is not None and day < previous):
            raise ValueError("modality events must be sorted by day and end by day -1")
        gap = None if previous is None else (day - previous) / DAYS_PER_YEAR
        out.append({"day_from_index": day, "delta_years": gap, **{k: v for k, v in event.items()
                                                                  if k != "day_from_index"}})
        previous = day
    return out


def build_record(sim, notes: list[tuple[int, str]]) -> dict:
    """One patient's row from the simulated modalities and the rendered notes (day, text) in note order."""
    note_events = [{"day_from_index": day, "text": text} for day, text in notes]
    labs = []
    for day in sorted(sim.labs):
        for panel in PANELS:
            comps = sim.labs[day].get(panel)
            if not comps:
                continue
            labs.append({"day_from_index": day, "panel": panel, "results": [
                {"component": c, "value": float(comps[c]), "unit": LAB_UNITS[c]}
                for c in PANEL_COMPONENTS[panel] if c in comps]})
    vitals = [{"day_from_index": day, **{f: sim.vitals[day][f] for f in VITAL_FIELDS}} for day in sorted(sim.vitals)]
    encounters = sorted(sim.encounters, key=lambda e: e["day_from_index"])
    pros = [{"day_from_index": day, "instrument": PRO_INSTRUMENT, "recall_days": RECALL_DAYS,
             "responses": [dict(r) for r in responses]} for day, responses in sim.pros]
    return {
        "patient_id": int(sim.patient_id),
        "clinical_text": NOTE_SEPARATOR.join(text for _day, text in notes),
        "notes": with_clock(note_events),
        "labs": with_clock(labs),
        "encounters": with_clock([dict(e) for e in encounters]),
        "vitals": with_clock(vitals),
        "pros": with_clock(pros),
    }


def records_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=RECORD_SCHEMA)


__all__ = ["RECORD_SCHEMA", "build_record", "records_table", "with_clock"]
