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

CAPTURE_VERSION = "practice_v2"
PROFILES = ("referral", "ambulatory", "fragmented", "limited_feeds")
_FEEDS = ("labs", "vitals", "encounters", "pros")


def utilization_censor_score(log_notes, n_ctx, *, rows=None, feeds=_FEEDS):
    """Choose one visible utilization measure and fit its scale on context only.

    A zero is an observed count. When context note counts are constant or notes
    are disabled, use visible structured events for the entire study if supplied.
    No variation in either measure gives neutral dropout scores.
    """
    values = np.asarray(log_notes, dtype=np.float64)
    if values.ndim != 1 or not 0 < n_ctx <= values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite log note counts with a nonempty context")
    if np.ptp(values[:n_ctx]) == 0 and rows is not None:
        if len(rows) != len(values):
            raise ValueError("Expected one visible record per patient")
        keys = tuple(k for k in _FEEDS if k in feeds)
        values = np.log1p([sum(len(r.get(k) or ()) for k in keys) for r in rows])
    ref = values[:n_ctx]
    if np.ptp(ref) == 0:
        return np.zeros_like(values)
    return (values - ref.mean()) / ref.std()


@dataclass
class Capture:
    profile: str
    days: np.ndarray
    notes: list[list[int]]
    feeds: dict[str, np.ndarray]
    acute_days: list[set[int]] | None = None

    def structured(self, rows: list[dict], rng: np.random.Generator) -> None:
        """Filter newly decoded event rows in place and remove timing traces of lost events."""
        for i, row in enumerate(rows):
            excluded = set()
            if self.profile == "ambulatory":
                # Billing dates can omit the middle of a hospital stay.
                excluded.update(e["day_from_index"] for e in row["encounters"]
                                if e.get("setting") in ("emergency", "inpatient"))
                if self.acute_days is not None:
                    excluded.update(self.acute_days[i])
            for feed in _FEEDS:
                events = row[feed]
                if feed == "labs":
                    # A blood draw can contain several panels.
                    days = dict.fromkeys(e["day_from_index"] for e in events)
                    draws = dict(zip(days, rng.random(len(days)) < self.feeds[feed][i], strict=True))
                    keep = [draws[e["day_from_index"]] for e in events]
                else:
                    keep = rng.random(len(events)) < self.feeds[feed][i]
                visible = []
                previous = None
                for event, observed in zip(events, keep, strict=True):
                    day = event["day_from_index"]
                    if day in excluded and feed in ("encounters", "labs", "vitals"):
                        continue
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
        # Fixed units avoid using query statistics. Which factors increase or
        # decrease availability varies by practice, independently of T and Y.
        drivers = (("ses_barrier_score", 1, 1), ("ecog", 1, 1), ("frailty_count", 2, 2),
                   ("ed_visits_90", 1, 2), ("age", 65, 15))
        logit = np.full(n, rng.uniform(-1, 1))
        for k in rng.choice(len(drivers), size=int(rng.integers(1, 4)), replace=False):
            column, center, scale = drivers[k]
            values = store.documented[sel, store.documented_columns.index(column)]
            effect = rng.choice([-1, 1]) * rng.uniform(0.25, 1.25)
            logit += effect * np.clip(np.nan_to_num((values - center) / scale), -3, 3)
        availability *= 0.15 + 0.85 / (1 + np.exp(-logit))
    type_allowed = np.array([t not in omitted for t in NOTE_TYPES] + [True])  # -1: unclassified
    notes = []
    acute_days = [] if name == "ambulatory" else None
    for i, patient in enumerate(sel):
        start, end = store.note_offsets[patient:patient + 2]
        local = np.arange(end - start) if kept is None else np.asarray(kept[i], dtype=int)
        idx = start + local
        day = store.note_days[idx]
        allowed = type_allowed[store.note_parts[idx, 0]]
        if acute_days is not None:
            acute_days.append(set(day[~allowed].tolist()))
        ok = (day >= -days[i]) & (day < 0) & allowed
        ok &= rng.random(len(local)) < retention * availability[i]
        notes.append(local[ok].tolist())
    return Capture(name, days, notes, {k: v * availability for k, v in rates.items()}, acute_days)
