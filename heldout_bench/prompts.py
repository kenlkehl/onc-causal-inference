"""Note-writing prompts (spec section 5; ``record_realism_v1``).

One request per note. The writer writes only the note's narrative sections,
each under a ``[[Section name]]`` header line; the record system adds the
imported and copied sections when it assembles the note (``render.py``).

A request's user message is laid out so that a patient's sequential requests
share a prefix (prefix caching on the serving side):

1. the patient line (age and sex only: no diagnosis, which pre-diagnosis notes
   must not see);
2. the record so far: day and summary of every earlier note, oldest first,
   append-only; past ``TIMELINE_LIMIT`` notes the oldest are dropped in blocks
   of ``TIMELINE_BLOCK``, so the prefix changes once per block;
3. then the parts that change with every note: the previous note of the same
   family (its narrative sections, for continuity), the note to write, its
   encounter details, its style, the sections to write with their word targets,
   facts, and details, and the names of the sections the record system adds.

The word target a request states is the plan's section words times the
writer's length scale for the note type (``requested_words``; 1 states the
plan's words unchanged). The scale calibrates a writer that writes longer or
shorter than asked; it changes no plan, fact, or QC check.

Prompts never mention treatment, plans, arms, outcomes, drug or brand names of
the comparison, or derived-index names; ``tests/test_heldout_bench.py`` checks
rendered prompts against the forbidden patterns of ``qc.py``. Nothing in a
prompt names the model that writes the notes.
"""

from __future__ import annotations

from heldout_bench.scaffold import NO_TIMELINE_TYPES, NOTE_TYPES, Fact, NoteSpec, NotePlan, Section

SYSTEM_PROMPT = """You are an experienced clinician writing realistic clinical documentation for a medical record.

Rules:
- Write only the sections you are asked to write, in the order given. Start each section with its header line exactly as shown, in double square brackets on a line by itself (for example [[History of present illness]]), and write nothing before the first header. The record system adds the note's title, date, and every other section (vital signs, medication lists, laboratory tables, examination templates, and history copied from earlier notes), so do not write those.
- Write plain text as it appears in an electronic health record: no Markdown (no asterisks, pound signs, or tables).
- Write a finished note. Do not leave placeholders, bracketed reminders, or notes to confirm or document something later.
- Include every listed fact in the section it is listed under. Keep every number and unit exactly as written; you may rephrase the words around it and use common clinical abbreviations.
- A fact that says a finding is absent must be stated as explicitly absent.
- Do not add medical conditions, diagnoses, or past history beyond the patient's cancer and what is listed for this note, and do not name medications the patient takes.
- Do not write anything about weight or weight change, falls, memory or thinking, continence, walking, help with daily activities, living situation and social support, insurance status, transportation, financial distress, outside-hospital care, smoking, or alcohol unless it is listed for this note.
- Write a laboratory value, a performance status score, or a body weight only where this note's facts list it, exactly as listed. Do not add any other laboratory value, performance status score, or weight. Do not write vital-sign values; they are recorded separately (in a telephone or portal note, a patient may report a home reading).
- A section marked as a history section must contain no laboratory value, performance status, body weight, or vital sign: later notes copy it forward unchanged.
- Do not state a cancer stage, grade, subtype, or biomarker result unless it is listed for this note.
- Do not mention any cancer treatment, planned therapy, medication for the cancer, research study, or expected course of the illness.
- Do not say what any finding or test result implies for risk or outcome (do not call a marker favorable, adverse, high-risk, or low-risk), and name tests by what they measure, not by what they are used for. In a pathology or imaging report, give findings, not the reason for testing.
- Do not calculate or mention derived scores such as kidney function estimates, dosing calculations, or composite indices.
- The record so far and the previous note are background. Keep the patient's story consistent with them and you may refer to earlier encounters briefly, but do not copy their sentences, do not repeat their laboratory values, performance status, or weight, and do not invent findings, test results, or values for them.
- A patient portal message is written by the patient in the first person, in plain language without medical abbreviations; the nurse reply is brief and professional. A telephone encounter is documented by the nurse who took or made the call.
- Do not mention calendar dates."""

#: How a social history section names an undocumented history item it must not mention.
UNDOCUMENTED_LABELS = {"pack_years": "smoking or tobacco", "alcohol_per_week": "alcohol use"}
#: Earlier notes listed in a request's record timeline, and the block in which the oldest are dropped.
TIMELINE_LIMIT = 60
TIMELINE_BLOCK = 20


def timeline_lines(plan: NotePlan, note: NoteSpec) -> list[str]:
    """Earlier notes of the record (day and summary), oldest first, block-truncated past ``TIMELINE_LIMIT``."""

    earlier = [n for n in plan.notes if n.index < note.index]
    lines = []
    if len(earlier) > TIMELINE_LIMIT:
        drop = -(-(len(earlier) - TIMELINE_LIMIT) // TIMELINE_BLOCK) * TIMELINE_BLOCK
        lines.append(f"- ({drop} earlier notes not listed)")
        earlier = earlier[drop:]
    for n in earlier:
        lines.append(f"- Day {n.day}: {n.encounter.get('summary') or NOTE_TYPES[n.note_type]}")
    return lines


def prefix_lines(plan: NotePlan, note: NoteSpec) -> list[str]:
    """The part of a request that a patient's later requests share."""

    lines = [f"PATIENT: {plan.demographics}." if plan.demographics else "PATIENT"]
    if note.note_type in NO_TIMELINE_TYPES:
        return lines
    timeline = timeline_lines(plan, note)
    lines += ["", "RECORD SO FAR (oldest first; days are relative to the reference date):", *(timeline or ["- none"])]
    return lines


def section_header(name: str) -> str:
    return f"[[{name}]]"


def _diagnosis_line(plan: NotePlan, note: NoteSpec) -> str:
    if note.encounter.get("pre_diagnosis"):
        return ("This note is written before the patient's cancer was diagnosed: do not mention cancer, a tumor, "
                "malignancy, or any cancer evaluation.")
    return f"Diagnosis: {plan.cancer} ({plan.setting})."


def section_facts(note: NoteSpec) -> list[tuple[Section, list[Fact]]]:
    """Each narrative section with the narrative facts it states (a fact naming no narrative section of the
    note goes to the first one)."""

    sections = note.narrative_sections()
    names = {s.name for s in sections}
    out = []
    for k, section in enumerate(sections):
        facts = [f for f in note.facts if f.placement == "narrative"
                 and (f.section == section.name or (k == 0 and f.section not in names))]
        out.append((section, facts))
    return out


def requested_words(words: int, length_scale: float = 1.0) -> int:
    """The word target a request states for a section planned at ``words`` words."""

    return words if length_scale == 1.0 else max(1, round(words * length_scale))


def note_messages(plan: NotePlan, note: NoteSpec, rendered: dict[int, dict[str, str]] | None = None,
                  length_scale: float = 1.0) -> list[dict[str, str]]:
    """Chat messages that request one note's narrative sections.

    ``rendered`` maps earlier note indices to their narrative sections' text
    (for the continuity block); ``length_scale`` multiplies the stated word targets
    (``requested_words``).
    """

    lines = prefix_lines(plan, note)
    previous = (rendered or {}).get(note.continuity_from) if note.continuity_from is not None else None
    if previous:
        source = plan.notes[note.continuity_from]
        lines += ["", f"PREVIOUS NOTE FOR CONTINUITY (Day {source.day}, {source.encounter.get('summary', '')}):"]
        for name, text in previous.items():
            lines += [section_header(name), text.strip()]
    title = note.encounter.get("title") or NOTE_TYPES[note.note_type].capitalize()
    lines += ["", f"NOTE TO WRITE: {title}, Day {note.day}.", _diagnosis_line(plan, note)]
    if note.encounter.get("details"):
        lines += ["This encounter:", *(f"- {d}" for d in note.encounter["details"])]
    if "instruction" in note.style:
        lines.append(note.style["instruction"])
    lines.append(f"Abbreviation use: {note.style['abbreviation']}.")
    lines += ["", "Write these sections, in this order. Start each with its header line exactly as shown."]
    number = 0
    for section, facts in section_facts(note):
        head = f"{section_header(section.name)} About {requested_words(section.words, length_scale)} words."
        if section.value_free:
            head += " History section: no laboratory value, performance status, weight, or vital sign."
        if section.name == "Social history":
            unmentioned = [UNDOCUMENTED_LABELS[v] for v in plan.undocumented]
            if unmentioned:
                head += f" Do not mention {' or '.join(unmentioned)}."
        lines += ["", head]
        if facts:
            lines.append("Facts to include (keep numbers and units exactly):")
            for fact in facts:
                number += 1
                lines.append(f"{number}. {fact.text}")
        if section.details:
            lines += ["Details you may use:", *(f"- {d}" for d in section.details)]
    added = [s.name for s in note.sections if s.source != "narrative"]
    if added:
        lines += ["", "Added by the record system (do not write these): " + "; ".join(added) + "."]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def repair_messages(plan: NotePlan, note: NoteSpec, rendered: dict[int, dict[str, str]] | None, previous: str,
                    problems: list[str], length_scale: float = 1.0) -> list[dict[str, str]]:
    """Messages asking for corrected sections, listing the problems QC found."""

    messages = note_messages(plan, note, rendered, length_scale)
    messages += [
        {"role": "assistant", "content": previous},
        {"role": "user", "content": "\n".join(
            ["The sections have these problems:", *(f"- {p}" for p in problems), "",
             "Rewrite every requested section so that it follows every rule and includes every listed fact "
             "exactly. Start each section with its header line in double square brackets, and return only "
             "the sections."])},
    ]
    return messages
