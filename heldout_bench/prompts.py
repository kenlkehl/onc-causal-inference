"""Note-writing prompts (spec section 5).

A request carries one note's type, the patient's age and sex, the note's day,
its encounter details (presenting complaint, hospital day, vital signs), a
timeline of the earlier notes in the record (type and reason only, never a
value), its style card, and its facts. Prompts never mention treatment, plans,
arms, outcomes, drug or brand names of the comparison, or derived-index names;
``tests/test_heldout_bench.py`` checks the rendered prompts against the
forbidden patterns of ``qc.py``. Nothing in a prompt names the model that
writes the notes.
"""

from __future__ import annotations

from heldout_bench.scaffold import NOTE_TYPES, REPORT_NOTE_TYPES, NoteSpec, NotePlan

SYSTEM_PROMPT = """You are an experienced clinician writing realistic clinical documentation for a medical record.

Rules:
- Write only the body of the note. Do not write a title line, a date, or the patient's name; the header is added separately.
- Write plain text as it appears in an electronic health record: no Markdown (no asterisks, pound signs, or tables).
- Write a finished note. Do not leave placeholders, bracketed reminders, or notes to confirm or document something later.
- Include every listed fact. Keep every number and unit exactly as written; you may rephrase the words around it and use common clinical abbreviations.
- A fact that says a finding is absent must be stated as explicitly absent.
- Do not add medical conditions, diagnoses, or past history beyond the patient's cancer and what is listed for this note, and do not name medications the patient takes.
- Do not write anything about weight or weight change, falls, memory or thinking, continence, walking, help with daily activities, living situation and social support, insurance status, transportation, financial distress, or outside-hospital care unless it is listed for this note.
- Write a laboratory value, a performance status score, or a body weight only where this note's facts list it, exactly as listed. Do not add any other laboratory value, performance status score, or weight. Write vital signs only as listed for this encounter.
- Do not state a cancer stage, grade, subtype, or biomarker result unless it is listed for this note.
- Do not mention any cancer treatment, planned therapy, medication for the cancer, research study, or expected course of the illness.
- Do not say what any finding or test result implies for risk or outcome (do not call a marker favorable, adverse, high-risk, or low-risk), and name tests by what they measure, not by what they are used for. In a pathology or imaging report, the clinical history gives only the diagnosis, not the reason for testing.
- Do not calculate or mention derived scores such as kidney function estimates, dosing calculations, or composite indices.
- Earlier notes listed in the request are background: you may refer to those encounters briefly, but do not invent findings, test results, or values for them.
- Do not mention calendar dates."""

#: Earlier notes listed in a request's record timeline (the most recent ones).
TIMELINE_LIMIT = 40


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def _style_lines(note: NoteSpec) -> list[str]:
    style = note.style
    lo, hi = style["words"]
    return [
        f"- Abbreviation use: {style['abbreviation']}",
        f"- Format: {style['format']}",
        f"- Length: about {lo} to {hi} words",
    ]


def timeline_lines(plan: NotePlan, note: NoteSpec) -> list[str]:
    """Earlier notes of the record (day and summary), oldest first, at most ``TIMELINE_LIMIT``."""

    earlier = [n for n in plan.notes if n.index < note.index]
    lines = []
    if len(earlier) > TIMELINE_LIMIT:
        lines.append(f"- ({len(earlier) - TIMELINE_LIMIT} earlier notes not listed)")
        earlier = earlier[-TIMELINE_LIMIT:]
    for n in earlier:
        lines.append(f"- Day {n.day}: {n.encounter.get('summary') or NOTE_TYPES[n.note_type]}")
    return lines


def note_messages(plan: NotePlan, note: NoteSpec) -> list[dict[str, str]]:
    """Chat messages that request one note."""

    required = [f for f in note.facts if f.kind in {"causal", "superseded", "negation"}]
    optional = [f for f in note.facts if f.kind in {"distractor", "carried"}]
    encounter = note.encounter or {}
    if encounter.get("pre_diagnosis"):
        diagnosis = ("This note was written before the patient's cancer was diagnosed: do not mention cancer, a "
                     "tumor, or any cancer evaluation.")
    else:
        diagnosis = f"The patient has {plan.cancer} ({plan.setting})."
    lines = [f"Write {_article(NOTE_TYPES[note.note_type])} {NOTE_TYPES[note.note_type]}.", diagnosis]
    if plan.demographics:
        lines.append(f"The patient is a {plan.demographics}.")
    lines.append(f"This note is written {abs(note.day)} days before the reference date.")
    if encounter.get("details"):
        lines += ["", "This encounter:", *(f"- {d}" for d in encounter["details"])]
    timeline = timeline_lines(plan, note) if note.note_type not in REPORT_NOTE_TYPES else []
    if timeline:
        lines += ["", "Earlier notes in this patient's record (oldest first):", *timeline]
    lines += [
        "",
        "Style:",
        *_style_lines(note),
        "",
        "Facts that must appear (keep numbers and units exactly):",
        *(f"{i}. {f.text}" for i, f in enumerate(required, start=1)),
    ]
    if not required:
        lines.append("(none for this note)")
    if optional:
        lines += ["", "Other details you may include naturally:", *(f"- {f.text}" for f in optional)]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def repair_messages(plan: NotePlan, note: NoteSpec, previous: str, problems: list[str]) -> list[dict[str, str]]:
    """Messages asking for a corrected note, listing the problems QC found."""

    messages = note_messages(plan, note)
    messages += [
        {"role": "assistant", "content": previous},
        {"role": "user", "content": "\n".join(
            ["The note has these problems:", *(f"- {p}" for p in problems), "",
             "Rewrite the complete note body so that it follows every rule and includes every listed fact "
             "exactly. Return only the note body."])},
    ]
    return messages
