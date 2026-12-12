"""Note days for the note encoders: fail closed on notes without a usable day."""

from __future__ import annotations

import math
import random
from datetime import datetime

import pytest

from oci.longitudinal.note_numbers import (
    UNDATED_NOTE_DAY_POLICIES,
    compute_note_days,
    note_clauses_with_notes,
)


def _legacy_compute_note_days(notes):
    """The function before the undated policy (30-day fill for undated notes), copied verbatim."""

    def parse(date_val):
        if not date_val:
            return None
        s = str(date_val).strip()[:10]
        try:
            return float(datetime.strptime(s, "%Y-%m-%d").toordinal())  # noqa: DTZ007 (verbatim copy)
        except Exception:  # noqa: BLE001 (verbatim copy)
            return None

    valid_notes = [n for n in (notes or ()) if (n.get("text") if isinstance(n, dict) else n)]
    n_notes = len(valid_notes)
    if n_notes == 0:
        return []
    explicit = []
    for n in valid_notes:
        if isinstance(n, dict) and n.get("day_from_index") is not None:
            try:
                v = float(n["day_from_index"])
                explicit.append(v if math.isfinite(v) else None)
            except Exception:  # noqa: BLE001 (verbatim copy)
                explicit.append(None)
        else:
            explicit.append(None)
    if all(v is not None for v in explicit):
        days = [min(0.0, float(v)) for v in explicit]
    else:
        ords = [parse(n.get("date")) if isinstance(n, dict) else None for n in valid_notes]
        finite_ords = [o for o in ords if o is not None]
        if finite_ords:
            max_ord = max(finite_ords)
            days = []
            for idx, o in enumerate(ords):
                if o is not None:
                    days.append(min(0.0, float(o - max_ord)))
                else:
                    days.append(float(-30.0 * (n_notes - 1 - idx)))
        else:
            days = [float(-30.0 * (n_notes - 1 - idx)) for idx in range(n_notes)]
    out = [min(0.0, days[0])]
    for d in days[1:]:
        out.append(min(0.0, max(out[-1], d)))
    return out


def test_day_from_index_and_dates_are_used_as_before():
    rel = [{"text": "a", "day_from_index": -40}, {"text": "b", "day_from_index": -3.5}, {"text": ""}]
    assert compute_note_days(rel) == [-40.0, -3.5]
    dated = [{"text": "a", "date": "2025-01-01"}, {"text": "b", "date": "2025-01-31T09:00"}]
    assert compute_note_days(dated) == [-30.0, 0.0]
    # Every note dated, some also with day_from_index: the dates decide, as before.
    both = [{"text": "a", "date": "2025-01-01", "day_from_index": -5}, {"text": "b", "date": "2025-01-11"}]
    assert compute_note_days(both) == [-10.0, 0.0]
    assert compute_note_days([]) == [] and compute_note_days([{"text": ""}]) == []


@pytest.mark.parametrize(
    "notes, message",
    [
        ([{"text": "a"}, {"text": "b"}], r"2 of 2 non-empty notes \(positions \[0, 1\]\)"),
        (["a", "b"], r"2 of 2 non-empty notes"),
        ([{"text": "a", "date": "2025-01-01"}, {"text": "b", "date": "not a date"}],
         r"1 of 2 non-empty notes \(positions \[1\]\)"),
        ([{"text": "a", "day_from_index": float("nan")}, {"text": "b", "day_from_index": -1}],
         r"positions \[0\]"),
        ([{"text": "a", "day_from_index": -9}, {"text": "b", "date": "2025-01-01"}], r"mix day_from_index"),
    ],
)
def test_notes_without_a_usable_day_are_refused(notes, message):
    with pytest.raises(ValueError, match=message):
        compute_note_days(notes)
    with pytest.raises(ValueError, match=message):
        note_clauses_with_notes(notes)


def test_error_names_positions_but_never_note_text():
    secret = "Patient Jane Roe reports chest pain"
    with pytest.raises(ValueError) as err:
        compute_note_days([{"text": secret, "date": "2025-01-01"}, {"text": secret + " again"}])
    assert "Jane" not in str(err.value) and "chest" not in str(err.value)


def test_synthetic_spacing_reproduces_the_earlier_fill():
    assert compute_note_days([{"text": "a"}, {"text": "b"}, {"text": "c"}], undated="synthetic_spacing") == [
        -60.0, -30.0, 0.0]
    clauses, days = note_clauses_with_notes(
        [{"text": "Hemoglobin 9.8 g/dL today."}, {"text": "ECOG performance status 1."}],
        undated_note_days="synthetic_spacing",
    )
    assert days == [-30.0, 0.0] and clauses


def test_synthetic_spacing_matches_the_legacy_function_on_random_records():
    rng = random.Random(20261211)
    for _ in range(2000):
        notes = []
        for _ in range(rng.randint(0, 8)):
            kind = rng.random()
            note = {"text": rng.choice(["", "note text"])} if rng.random() < 0.9 else rng.choice(["", "plain"])
            if isinstance(note, dict):
                if kind < 0.35:
                    note["day_from_index"] = rng.choice([rng.uniform(-400, 5), None, float("inf"), "x"])
                if 0.25 < kind < 0.8:
                    note["date"] = rng.choice([f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                                               "", None, "13/45/2025"])
            notes.append(note)
        assert compute_note_days(notes, undated="synthetic_spacing") == _legacy_compute_note_days(notes)
        try:
            strict = compute_note_days(notes)
        except ValueError:
            continue
        assert strict == _legacy_compute_note_days(notes)  # fail-closed never changes a usable record


def test_unknown_policy_is_refused():
    assert UNDATED_NOTE_DAY_POLICIES == ("error", "synthetic_spacing")
    with pytest.raises(ValueError, match="undated must be one of"):
        compute_note_days([{"text": "a", "day_from_index": 0}], undated="ignore")
