"""Source records for the independent benchmark, before measuring any causal features.

The three draws are independent. A chart keeps one documentation convention across
visits. Neither the convention nor the source window is a patient covariate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from heldout_bench.modalities import PatientRecord


VERSION = "heldout_documentation_v1"
# Equal-weight feeds. Omissions affect documentation, not the occurrence of a visit.
OMITTED = {
    "integrated": (),
    "no_messages": ("telephone", "portal"),
    "provider_only": ("nursing", "social_work", "portal"),
    "partial_interfaces": ("social_work", "interval_imaging"),
}


@dataclass(frozen=True)
class Convention:
    instruction: str
    abbreviation: str
    upper_probability: float
    length_scale: float
    table_probability: float
    rewrite_scale: float
    carry_pathology: float


STYLES = {
    "dictated": Convention("Use connected sentences with a chronological account.", "minimal",
                           0.20, 1.10, 0.45, 1.7, 0.25),
    "problem_oriented": Convention("Use short problem-oriented phrases and concise clinical shorthand.", "heavy",
                                   0.85, 0.80, 0.90, 0.5, 0.75),
    "standard": Convention("Use concise clinical paragraphs.", "moderate", 0.50, 1.0, 0.70, 1.0, 0.50),
}


@dataclass(frozen=True)
class Documentation:
    history: str
    days: int
    feed: str
    style: str

    @property
    def convention(self) -> Convention:
        return STYLES[self.style]


def draw(rng: np.random.Generator) -> Documentation:
    history = str(rng.choice(("recent", "year", "archive"), p=(0.4, 0.35, 0.25)))
    if history == "recent":
        days = int(rng.integers(60, 241))
    elif history == "archive":
        days = int(rng.integers(540, 1096))
    else:
        days = 365
    return Documentation(history, days, str(rng.choice(tuple(OMITTED))), str(rng.choice(tuple(STYLES))))


def apply_source(record: PatientRecord, source: Documentation, rng: np.random.Generator) -> None:
    """Select whole events, including the diagnostic workup and any stay crossing the boundary."""
    from heldout_bench.modalities import NoteEvent, PRIMARY_CARE_REASONS

    record.documentation = source
    start = min(-source.days, record.diagnosis_day)
    for event in record.notes:
        if event.hospital_day and event.day == start:
            start -= event.hospital_day - 1
            break
    for stream in (record.labs, record.vitals, record.encounters, record.pros):
        stream[:] = [e for e in stream if e["day_from_index"] >= start]
    record.outpatient_days = [d for d in record.outpatient_days if d >= start]
    record.ecog_by_day = {d: v for d, v in record.ecog_by_day.items() if d >= start}

    omitted = OMITTED[source.feed]
    record.notes = [n for n in record.notes
                    if n.day >= start and n.note_type not in omitted
                    and (n.ref_day is None or n.ref_day >= start)
                    and not (n.ref_day is not None and n.detail == "imaging" and "interval_imaging" in omitted)]

    # Imported primary-care documents predate the linked data feeds. They have
    # neither invented historical lab/vital values nor a cancer diagnosis.
    if start < -365:
        archive = []
        day = -366 - int(rng.integers(0, 150))
        while day >= start:
            archive.append(NoteEvent(day, "primary_care", reason=str(rng.choice(PRIMARY_CARE_REASONS)),
                                     pre_diagnosis=True))
            day -= int(rng.integers(90, 271))
        record.notes[:0] = reversed(archive)
