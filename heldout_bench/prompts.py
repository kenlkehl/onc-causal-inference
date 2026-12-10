"""Note-writing prompts (spec section 5).

Prompts carry one note's facts and style card. They never mention treatment,
plans, arms, outcomes, drug or brand names of the comparison, or derived-index
names; ``tests/test_heldout_bench_text.py`` checks the rendered prompts
against the forbidden patterns of ``qc.py``.
"""

from __future__ import annotations

from heldout_bench.scaffold import NOTE_TYPES, NoteSpec, NotePlan

SYSTEM_PROMPT = """You are an experienced oncology clinician writing realistic clinical documentation for a medical record.

Rules:
- Write only the body of the note. Do not write a title line, a date, or the patient's name; the header is added separately.
- Write plain text as it appears in an electronic health record: no Markdown (no asterisks, pound signs, or tables).
- Write a finished note. Do not leave placeholders, bracketed reminders, or notes to confirm or document something later.
- Include every listed fact. Keep every number and unit exactly as written; you may rephrase the words around it and use common clinical abbreviations.
- A fact that says a finding is absent must be stated as explicitly absent.
- Do not write anything about weight change, falls, memory or thinking, continence, walking, help with daily activities, living situation and social support, insurance status, transportation, financial distress, or outside-hospital care unless it is listed for this note.
- Write a laboratory value or a performance status score only where this note's facts list it, exactly as listed. Do not add any other laboratory value or performance status score.
- Do not mention any cancer treatment, planned therapy, medication for the cancer, research study, or expected course of the illness.
- Do not say what any finding or test result implies for risk or outcome (do not call a marker favorable, adverse, high-risk, or low-risk), and name tests by what they measure, not by what they are used for. In a pathology or imaging report, the clinical history gives only the diagnosis, not the reason for testing.
- Do not calculate or mention derived scores such as kidney function estimates, dosing calculations, or composite indices.
- Do not mention calendar dates."""


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def _style_lines(note: NoteSpec) -> list[str]:
    style = note.style
    lo, hi = style["words"]
    lines = [
        f"- Abbreviation use: {style['abbreviation']}",
        f"- Format: {style['format']}",
        f"- Length: about {lo} to {hi} words",
    ]
    if note.note_type in {"pathology", "imaging"}:
        lines[1] = "- Format: a standard report with findings and an impression"
    return lines


def note_messages(plan: NotePlan, note: NoteSpec) -> list[dict[str, str]]:
    """Chat messages that request one note."""

    required = [f for f in note.facts if f.kind in {"causal", "superseded", "negation"}]
    optional = [f for f in note.facts if f.kind in {"distractor", "carried"}]
    lines = [
        f"Write {_article(NOTE_TYPES[note.note_type])} {NOTE_TYPES[note.note_type]}.",
        f"The patient has {plan.cancer} ({plan.setting}).",
        f"This note is written {abs(note.day)} days before the reference date.",
        "",
        "Style:",
        *_style_lines(note),
        "",
        "Facts that must appear (keep numbers and units exactly):",
        *(f"{i}. {f.text}" for i, f in enumerate(required, start=1)),
    ]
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
