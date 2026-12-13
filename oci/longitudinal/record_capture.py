"""Stream C. Sample a practice's capture policy after the full-chart study has been drawn.

No label, query outcome, latent state or fitted cohort statistic enters these rules.
The primary unit is a study. Within it, a patient's available history and propensity
to be documented can vary, including zero retained notes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .events import DAYS_PER_YEAR
from .note_types import NOTE_TYPES

CAPTURE_VERSION = "practice_v1"
PROFILES = ("referral", "ambulatory", "fragmented", "limited_feeds")
_FEEDS = ("labs", "vitals", "encounters", "pros")


@dataclass
class Capture:
    profile: str
    days: np.ndarray
    notes: list[list[int]]
    feeds: dict[str, np.ndarray]

    def structured(self, rows: list[dict], rng: np.random.Generator) -> None:
        """Filter newly decoded event rows in place and remove timing traces of lost events."""
        for i, row in enumerate(rows):
            for feed in _FEEDS:
                events = row[feed]
                keep = rng.random(len(events)) < self.feeds[feed][i]
                visible = []
                previous = None
                for event, observed in zip(events, keep, strict=True):
                    day = event["day_from_index"]
                    if observed and -self.days[i] <= day < 0:
                        gap = None if previous is None else (day - previous) / DAYS_PER_YEAR
                        visible.append({**event, "delta_years": gap})
                        previous = day
                row[feed] = visible


def draw_capture(store, sel, kept, rng: np.random.Generator, profile: str | None = None) -> Capture:
    """Use a shared practice, stochastic patient capture, and optional informative missingness."""
    name = profile or str(rng.choice(PROFILES))
    if name not in PROFILES:
        raise ValueError(f"unknown capture profile {name}")
    n = len(sel)
    # All rows of a given study share data feeds, note-type availability and window ceiling.
    ceiling = int(rng.choice([90, 180, 365, 730, 1825]))
    rates = dict.fromkeys(_FEEDS, 1.0)
    omitted = set()
    retention = rng.uniform(0.72, 1.0)
    if name == "referral":
        ceiling = int(rng.integers(30, 151))
        omitted.update(("primary_care", "social_work", "portal", "inpatient_progress"))
        rates.update(labs=0.5, encounters=0.4, pros=0.0)
    elif name == "ambulatory":
        omitted.update(("emergency", "admission_hp", "discharge_summary", "inpatient_progress"))
        rates.update(labs=0.8, vitals=0.9)
    elif name == "limited_feeds":
        omitted.update(("nursing", "telephone", "portal"))
        for feed in rng.choice(_FEEDS, size=int(rng.integers(1, 4)), replace=False):
            rates[feed] = 0.0
    else:
        retention = rng.uniform(0.35, 0.8)
    days = np.maximum(30, np.rint(ceiling * rng.uniform(0.45, 1.0, n))).astype(int)
    availability = rng.uniform(0.65, 1.0, n)
    if name == "fragmented":
        # Selection on documented access and functional status, independent of T and Y given the chart.
        j = store.documented_columns.index
        barriers = np.nan_to_num(store.documented[sel, j("ses_barrier_score")])
        ecog = np.nan_to_num(store.documented[sel, j("ecog")])
        availability *= 0.15 + 0.85 / (1 + np.exp(0.9 * barriers - 0.5 * ecog - 1))
    type_allowed = np.array([t not in omitted for t in NOTE_TYPES] + [True])  # -1: unclassified
    notes = []
    for i, patient in enumerate(sel):
        start, end = store.note_offsets[patient:patient + 2]
        local = np.arange(end - start) if kept is None else np.asarray(kept[i], dtype=int)
        idx = start + local
        day = store.note_days[idx]
        ok = (day >= -days[i]) & (day < 0) & type_allowed[store.note_parts[idx, 0]]
        ok &= rng.random(len(local)) < retention * availability[i]
        notes.append(local[ok].tolist())
    return Capture(name, days, notes, {k: v * availability for k, v in rates.items()})
