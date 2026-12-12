"""Note-type vocabulary shared by the training and evaluation corpora, and the rich note timeline.

Neither the ``rich_records_v1`` training corpus nor the ``heldout_bench`` evaluation corpora
store a note's type as a field: each note's first line is its title (``rich_records``: an
upper-case title line such as ``TELEPHONE ENCOUNTER``; ``heldout_bench``: ``[Day N] Title``,
for example ``[Day -12] Telephone encounter``). MMAI v23 notes carry an ``event_type``
instead. :func:`note_type_index` maps all three onto one canonical vocabulary
(:data:`NOTE_TYPES`, the record realism contract's note types with telephone and portal
contacts, and pathology and imaging reports, kept apart, plus molecular reports and
unclassified clinic notes); ``-1`` marks a note whose type it cannot tell.

The ``heldout_bench`` constants below are copies (``oci`` never imports ``heldout_bench``);
``tests/test_heldout_bench.py`` checks them against ``heldout_bench.scaffold``. The
``rich_records`` titles are checked against ``synthetic_data.rich_records.compose`` by
``tests/test_rich_stream_c.py``.

:func:`rich_timeline_features_from_parts` is the note timeline of the
``multimodal_presence_chunks64_rich_2026-12-11`` feature preset (``note_type_vocab =
"contract_2026-12-11"``): :data:`RICH_TIMELINE_GENERIC_DIM` generic columns plus a log-count
and a share per canonical type. Like the legacy 16 timeline columns it uses only day
differences, so any common day origin gives the same values.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

#: ``ExplicitFeatureConfig.note_type_vocab`` value selecting this vocabulary.
NOTE_TYPE_VOCAB = "contract_2026-12-11"
#: Accepted ``note_type_vocab`` values (``""``: the legacy four MMAI v23 event types).
NOTE_TYPE_VOCABS = ("", NOTE_TYPE_VOCAB)

#: Canonical note types (index = position).
NOTE_TYPES: tuple[str, ...] = (
    "primary_care",
    "oncology_consult",
    "oncology_progress",
    "nursing",
    "social_work",
    "telephone",
    "portal",
    "emergency",
    "admission_hp",
    "inpatient_progress",
    "discharge_summary",
    "pathology",
    "imaging",
    "molecular",
    "clinical_other",
)
NOTE_TYPE_TO_ID = {name: i for i, name in enumerate(NOTE_TYPES)}
UNKNOWN_NOTE_TYPE = -1

#: Copy of ``heldout_bench.scaffold.NOTE_TYPES`` (checked by ``tests/test_heldout_bench.py``).
HELDOUT_NOTE_TYPES = {
    "primary_care": "primary care clinic note",
    "consult": "oncology consultation (history and physical)",
    "progress": "oncology clinic progress note",
    "nursing": "oncology nursing note",
    "social_work": "oncology social work note",
    "telephone": "telephone encounter note",
    "portal": "patient portal message",
    "ed": "emergency department provider note",
    "admission": "hospital admission history and physical",
    "inpatient_progress": "inpatient progress note",
    "discharge": "hospital discharge summary",
    "pathology": "pathology report",
    "imaging": "imaging report",
    "interval_imaging": "interval imaging report",
}
#: Titles ``heldout_bench.scaffold._encounter`` gives a note (``NOTE_TYPES[kind].capitalize()``
#: unless an encounter overrides it), mapped to the ``heldout_bench`` note type.
HELDOUT_NOTE_TITLES = {
    **{desc.capitalize(): kind for kind, desc in HELDOUT_NOTE_TYPES.items()},
    "Oncology nursing intake assessment": "nursing",
    "Oncology nursing distress screening": "nursing",
    "Oncology nursing visit": "nursing",
    "Oncology social work psychosocial assessment": "social_work",
    "Oncology social work follow-up": "social_work",
    "Telephone encounter": "telephone",
    "Patient portal message": "portal",
    "Imaging report": "imaging",
}
HELDOUT_TO_CANONICAL = {
    "primary_care": "primary_care",
    "consult": "oncology_consult",
    "progress": "oncology_progress",
    "nursing": "nursing",
    "social_work": "social_work",
    "telephone": "telephone",
    "portal": "portal",
    "ed": "emergency",
    "admission": "admission_hp",
    "inpatient_progress": "inpatient_progress",
    "discharge": "discharge_summary",
    "pathology": "pathology",
    "imaging": "imaging",
    "interval_imaging": "imaging",
}

#: Title lines ``synthetic_data.rich_records.compose`` writes, mapped to canonical types.
RICH_NOTE_TITLES = {
    "PRIMARY CARE OFFICE VISIT": "primary_care",
    "MEDICAL ONCOLOGY CONSULTATION": "oncology_consult",
    "ONCOLOGY CLINIC PROGRESS NOTE": "oncology_progress",
    "ONCOLOGY NURSING INTAKE": "nursing",
    "DISTRESS SCREENING": "nursing",
    "NURSE VISIT: SYMPTOM ASSESSMENT": "nursing",
    "SOCIAL WORK PSYCHOSOCIAL ASSESSMENT": "social_work",
    "SOCIAL WORK FOLLOW-UP": "social_work",
    "SOCIAL WORK RESOURCE REFERRAL": "social_work",
    "TELEPHONE ENCOUNTER": "telephone",
    "PATIENT PORTAL MESSAGE": "portal",
    "EMERGENCY DEPARTMENT PROVIDER NOTE": "emergency",
    "HOSPITAL ADMISSION HISTORY AND PHYSICAL": "admission_hp",
    "HOSPITAL PROGRESS NOTE": "inpatient_progress",
    "DISCHARGE SUMMARY": "discharge_summary",
    "SURGICAL PATHOLOGY REPORT": "pathology",
}
#: Title prefixes (``RADIOLOGY REPORT: <modality>``) mapped to canonical types.
RICH_NOTE_TITLE_PREFIXES = (("RADIOLOGY REPORT:", "imaging"),)
#: Contract note type (``rich_records`` ``notes_index.note_type``) to the canonical types its
#: titles can map to (telephone and portal contacts, and diagnostic reports, are split).
CONTRACT_TO_CANONICAL = {
    "primary_care": ("primary_care",),
    "oncology_consult": ("oncology_consult",),
    "oncology_progress": ("oncology_progress",),
    "nursing": ("nursing",),
    "social_work": ("social_work",),
    "phone_portal": ("telephone", "portal"),
    "emergency": ("emergency",),
    "admission_hp": ("admission_hp",),
    "inpatient_progress": ("inpatient_progress",),
    "discharge_summary": ("discharge_summary",),
    "diagnostic_report": ("pathology", "imaging"),
}
#: MMAI v23 ``event_type`` values (``mmai_v23._EVENT_TYPES_ORDER``) to canonical types.
V23_EVENT_TYPE_TO_CANONICAL = {
    "clinical_note": "clinical_other",
    "imaging_report": "imaging",
    "pathology_report": "pathology",
    "ngs_report": "molecular",
}

_DAY_PREFIX_RE = re.compile(r"^\s*\[Day\s+[-+]?\d+(?:\.\d+)?\]\s*", re.IGNORECASE)
_TITLE_TO_ID: dict[str, int] = {}
for _title, _kind in HELDOUT_NOTE_TITLES.items():
    _TITLE_TO_ID[_title.casefold()] = NOTE_TYPE_TO_ID[HELDOUT_TO_CANONICAL[_kind]]
for _title, _canon in RICH_NOTE_TITLES.items():
    _TITLE_TO_ID[_title.casefold()] = NOTE_TYPE_TO_ID[_canon]
#: Keyword fallback for titles of other sources (first match wins).
_KEYWORD_RULES: tuple[tuple[str, str], ...] = (
    ("pathology", "pathology"),
    ("molecular", "molecular"),
    ("genomic", "molecular"),
    ("radiology", "imaging"),
    ("imaging", "imaging"),
    ("portal", "portal"),
    ("telephone", "telephone"),
    ("phone", "telephone"),
    ("emergency", "emergency"),
    ("discharge", "discharge_summary"),
    ("admission", "admission_hp"),
    ("history and physical", "admission_hp"),
    ("hospital progress", "inpatient_progress"),
    ("inpatient", "inpatient_progress"),
    ("social work", "social_work"),
    ("nurs", "nursing"),
    ("primary care", "primary_care"),
    ("consult", "oncology_consult"),
    ("progress", "oncology_progress"),
)


def note_title(text: Any) -> str:
    """A note's title: its first non-empty line, without a leading ``[Day N]`` marker."""
    if not text:
        return ""
    for line in str(text).splitlines():
        line = line.strip()
        if line:
            return _DAY_PREFIX_RE.sub("", line, count=1).strip()
    return ""


def classify_note_title(title: str) -> int:
    """Canonical type index of a title (exact title tables, then keywords; ``-1`` unknown)."""
    key = title.strip().casefold()
    if not key:
        return UNKNOWN_NOTE_TYPE
    hit = _TITLE_TO_ID.get(key)
    if hit is not None:
        return hit
    upper = title.strip().upper()
    for prefix, canon in RICH_NOTE_TITLE_PREFIXES:
        if upper.startswith(prefix):
            return NOTE_TYPE_TO_ID[canon]
    for word, canon in _KEYWORD_RULES:
        if word in key:
            return NOTE_TYPE_TO_ID[canon]
    return UNKNOWN_NOTE_TYPE


def note_type_index(note: Any) -> int:
    """Canonical type index of one note (a dict or a text).

    A note's ``event_type`` decides when it is an MMAI v23 event type or a canonical type name;
    otherwise (no ``event_type``, or one of neither kind) its title does.
    """
    if isinstance(note, dict):
        et = str(note.get("event_type") or "").strip().lower()
        if et:
            canon = V23_EVENT_TYPE_TO_CANONICAL.get(et)
            if canon is not None:
                return NOTE_TYPE_TO_ID[canon]
            if et in NOTE_TYPE_TO_ID:
                return NOTE_TYPE_TO_ID[et]
        text = note.get("text")
    else:
        text = note
    return classify_note_title(note_title(text))


def strip_day_marker(text: Any) -> Any:
    """A note text without a leading ``[Day N]`` marker (``heldout_bench`` headers; the
    training corpora carry the day in ``day_from_index`` only). Other values pass unchanged."""
    if not isinstance(text, str) or _DAY_PREFIX_RE.match(text) is None:
        return text
    return _DAY_PREFIX_RE.sub("", text, count=1)


def strip_note_day_markers(rows: Sequence[dict]) -> list[dict]:
    """Shallow copies of patient rows whose notes' texts have no leading ``[Day N]`` marker
    (rows and notes without one are returned as they are)."""
    out = []
    for row in rows:
        notes = row.get("notes")
        if not notes:
            out.append(row)
            continue
        new_notes = []
        changed = False
        for n in notes:
            if isinstance(n, dict) and isinstance(n.get("text"), str):
                text = strip_day_marker(n["text"])
                if text is not n["text"]:
                    n = {**n, "text": text}
                    changed = True
            new_notes.append(n)
        out.append({**row, "notes": new_notes} if changed else row)
    return out


def v23_type_to_canonical(v23_index: int) -> int:
    """Canonical index of an MMAI v23 event-type index (``mmai_v23._EVENT_TYPES_ORDER``)."""
    order = tuple(V23_EVENT_TYPE_TO_CANONICAL)
    if 0 <= int(v23_index) < len(order):
        return NOTE_TYPE_TO_ID[V23_EVENT_TYPE_TO_CANONICAL[order[int(v23_index)]]]
    return UNKNOWN_NOTE_TYPE


# --------------------------------------------------------------------------
# Rich note timeline
# --------------------------------------------------------------------------

RICH_TIMELINE_GENERIC_DIM = 8
RICH_TIMELINE_DIM = RICH_TIMELINE_GENERIC_DIM + 2 * len(NOTE_TYPES)  # 38


def rich_timeline_feature_names() -> list[str]:
    """Column names of :func:`rich_timeline_features_from_parts`."""
    generic = ["n_notes", "span", "n_last_90", "n_last_180", "words_mean", "words_std", "words_max", "words_sum"]
    return (
        [f"note_tl_{g}" for g in generic]
        + [f"note_tl_count_{t}" for t in NOTE_TYPES]
        + [f"note_tl_share_{t}" for t in NOTE_TYPES]
    )


def rich_timeline_features_from_parts(
    type_index: Sequence[int], words: Sequence[int], days: Sequence[float]
) -> np.ndarray:
    """Rich note timeline (:data:`RICH_TIMELINE_DIM` columns) from per-note canonical types,
    word counts, and the days of the dated notes (any common origin)."""
    n_notes = len(type_index)
    out = np.zeros(RICH_TIMELINE_DIM, dtype=np.float32)
    if n_notes == 0:
        return out
    counts = np.zeros(len(NOTE_TYPES), dtype=np.float64)
    for t in type_index:
        if 0 <= int(t) < len(NOTE_TYPES):
            counts[int(t)] += 1.0
    w_arr = np.asarray(words, dtype=np.float64)
    if len(days):
        max_d = max(days)
        span = max(0.0, max_d - min(days))
        n90 = sum(1 for d in days if (max_d - d) <= 90.0)
        n180 = sum(1 for d in days if (max_d - d) <= 180.0)
    else:
        span, n90, n180 = 0.0, 0, 0
    generic = [
        math.log1p(n_notes),
        math.log1p(span),
        math.log1p(n90),
        math.log1p(n180),
        math.log1p(float(w_arr.mean())),
        math.log1p(float(w_arr.std())),
        math.log1p(float(w_arr.max())),
        math.log1p(float(w_arr.sum())),
    ]
    out[:RICH_TIMELINE_GENERIC_DIM] = generic
    out[RICH_TIMELINE_GENERIC_DIM : RICH_TIMELINE_GENERIC_DIM + len(NOTE_TYPES)] = np.log1p(counts)
    out[RICH_TIMELINE_GENERIC_DIM + len(NOTE_TYPES) :] = counts / float(n_notes)
    return out


def note_words(note: Any) -> int:
    """Whitespace word count of a note's text (as the legacy timeline counts words)."""
    text = note.get("text") if isinstance(note, dict) else note
    return len(str(text or "").split())


def extract_rich_note_timeline(notes: Sequence[Any], *, undated_note_days: str = "error") -> np.ndarray:
    """Rich note timeline of one patient's notes (days of ``note_numbers.note_relative_days``:
    every note's ``day_from_index``, or every note's ISO date; ``undated_note_days`` is its
    ``undated`` policy)."""
    from .note_numbers import note_relative_days, note_text

    # Notes without text are not notes (as the note encoder and the rich cache read them)
    notes = [n for n in (notes or ()) if note_text(n)]
    if not notes:
        return np.zeros(RICH_TIMELINE_DIM, dtype=np.float32)
    return rich_timeline_features_from_parts(
        [note_type_index(n) for n in notes],
        [note_words(n) for n in notes],
        note_relative_days(notes, undated=undated_note_days),
    )


def extract_rich_note_timeline_and_cadence(
    notes: Sequence[Any], numeric_mention_count: int = 0, *, undated_note_days: str = "error"
) -> np.ndarray:
    """Rich note timeline plus the 10 note-cadence columns (``events.note_cadence_stats``)."""
    from .events import note_cadence_stats
    from .note_numbers import note_relative_days, note_text

    notes = [n for n in (notes or ()) if note_text(n)]
    base = extract_rich_note_timeline(notes, undated_note_days=undated_note_days)
    cad = np.asarray(
        note_cadence_stats(
            note_relative_days(notes, undated=undated_note_days),
            numeric_mention_count=numeric_mention_count,
        ),
        dtype=np.float32,
    )
    return np.concatenate([base, cad], axis=0)


__all__ = [
    "CONTRACT_TO_CANONICAL",
    "HELDOUT_NOTE_TITLES",
    "HELDOUT_NOTE_TYPES",
    "HELDOUT_TO_CANONICAL",
    "NOTE_TYPES",
    "NOTE_TYPE_TO_ID",
    "NOTE_TYPE_VOCAB",
    "NOTE_TYPE_VOCABS",
    "RICH_NOTE_TITLES",
    "RICH_NOTE_TITLE_PREFIXES",
    "RICH_TIMELINE_DIM",
    "RICH_TIMELINE_GENERIC_DIM",
    "UNKNOWN_NOTE_TYPE",
    "V23_EVENT_TYPE_TO_CANONICAL",
    "classify_note_title",
    "extract_rich_note_timeline",
    "extract_rich_note_timeline_and_cadence",
    "note_title",
    "note_type_index",
    "note_words",
    "rich_timeline_feature_names",
    "rich_timeline_features_from_parts",
    "strip_day_marker",
    "strip_note_day_markers",
    "v23_type_to_canonical",
]
