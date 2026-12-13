"""Paired documentation stress tests for the existing held-out prediction interface.

These are projections of *inputs*. They never import a simulator, read truth, select
patients or draw new labels. The estimand used for comparison is the original
full-information effect. It need not be identifiable from the exported view.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import pandas as pd

from oci.longitudinal.events import DAYS_PER_YEAR, MODALITIES
from oci.longitudinal.note_types import NOTE_TYPE_TO_ID, note_type_index

from .heldout_data import INPUT_COLUMNS, CohortInputs
from .sealed_fm_methods import MultimodalTabularPFNMethod, cohort_rows

VIEWS = ("reference", "delayed_export", "referral_packet", "incomplete_documentation")
_PACKET = {NOTE_TYPE_TO_ID[t] for t in ("oncology_consult", "oncology_progress", "pathology", "imaging")}
# Remove whole lines rather than individual negations or numbers. These are lexical
# perturbations, not claims that the clinical concept has disappeared from the chart.
_STATUS = re.compile(r"\b(?:ECOG|Karnofsky|performance status|falls?|financial|transportation|insurance)\b", re.IGNORECASE)
_ECOG = re.compile(r"\bECOG(?: performance status)?\s*[:=]?\s*[0-4]\b", re.IGNORECASE)


def _clock(events):
    out = []
    prev = None
    for e in events:
        day = e["day_from_index"]
        if day >= 0 or (prev is not None and day < prev):
            raise ValueError("documentation views require sorted pre-index events")
        out.append({**e, "delta_years": None if prev is None else (day - prev) / DAYS_PER_YEAR})
        prev = day
    return out


def _incomplete(notes):
    """Remove explicit lines, occasionally retaining an older score in a copied history."""
    previous = None
    for note in notes:
        text = note["text"]
        lines = [line for line in text.splitlines() if not _STATUS.search(line)]
        if previous and note_type_index(note) == NOTE_TYPE_TO_ID["oncology_progress"]:
            lines.append(f"Prior assessment (copied forward): {previous}.")
        if match := _ECOG.search(text):
            previous = match.group()
        if text := "\n".join(lines).strip():
            yield {**note, "text": text}


def documentation_view(inputs: CohortInputs, view: str) -> CohortInputs:
    """Deterministic across context sizes, DGP draws and row orders for the same patient."""
    if view not in VIEWS:
        raise ValueError(f"unknown documentation view: {view}")
    if view == "reference":
        return inputs
    rows = cohort_rows(inputs)
    for row in rows:
        if view == "delayed_export":
            # Clinic feed lags 21 days, the billed encounter feed 45, other feeds 7.
            for key in MODALITIES:
                delay = {"notes": 21, "encounters": 45}.get(key, 7)
                row[key] = [e for e in row[key] if e["day_from_index"] < -delay]
        elif view == "referral_packet":
            row["notes"] = [e for e in row["notes"] if note_type_index(e) in _PACKET][-3:]
            row["encounters"] = []
            for key in ("labs", "pros", "vitals"):
                row[key] = row[key][-1:]
        else:
            row["notes"] = list(_incomplete(row["notes"]))
            # A migration gap takes out a block of all structured history.
            for key in MODALITIES:
                if key != "notes":
                    row[key] = [e for e in row[key] if not -120 <= e["day_from_index"] <= -31]
        for key in MODALITIES:
            row[key] = _clock(row[key])
        row["clinical_text"] = "\n\n<new_note>\n\n".join(n["text"] for n in row["notes"])
    return replace(inputs, patients=pd.DataFrame(rows, columns=INPUT_COLUMNS))


class DocumentationShiftMethod(MultimodalTabularPFNMethod):
    """Use one private patient encoding cache per view, with the usual cohort IDs and seeds."""

    def __init__(self, *, name: str, view: str, **kwargs):
        if view not in VIEWS:
            raise ValueError(f"unknown documentation view: {view}")
        self.view = view
        super().__init__(name=name, **kwargs)

    def identity(self):
        return {**super().identity(), "documentation_view": self.view,
                "view_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "comparison_target": "original_full_information"}

    def features(self, inputs: CohortInputs):
        return super().features(documentation_view(inputs, self.view))
