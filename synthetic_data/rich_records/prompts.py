"""Writer prompts: one request per note with a stable per-patient prefix.

The user message starts with the patient header and the append-only record timeline (the
summaries of every earlier note), so consecutive requests of one patient share a prefix. The
previous narrative of the same note family and this note's section list follow. Code-built
sections are never sent; the writer sees only the narrative sections it must write.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import vocab
from .compose import NotePlan, Section, _number_words
from .qc import END_KEY

PROMPT_VERSION = "rich_records_prompt_v2"

SYSTEM_PROMPT = """You write the free-text sections of notes in a synthetic electronic health record. \
Other parts of each note (lab tables, vital signs, medication lists, histories, templates) are produced \
separately; you write only the sections you are asked for.

Output format:
- Start each requested section with its marker alone on a line, for example <<<hpi>>>, then the section \
text on the following lines.
- Write the sections in the order given, each exactly once.
- After the last section, write <<<end>>> alone on a line. Write nothing before the first marker or after \
<<<end>>>: no titles, headings, markdown, or comments.

Content rules:
1. Write in the voice of the stated author, at about each section's word target.
2. State every item listed under "Must state" in that section. Copy quoted sentences word for word; \
write values exactly as given, with their units.
3. Never write a lab result, ECOG performance status, body weight, or weight-loss percentage that is not \
listed under "Must state" for that section.
4. Never write vital-sign values (blood pressure, pulse, temperature, respiratory rate, oxygen saturation). \
The only exception is a home reading listed under "Must state" for a telephone note.
5. A section marked value-free contains no measurement values at all.
6. Never mention a cancer stage, grade, histologic subtype, or biomarker unless it is listed for the note.
7. Never name a cancer treatment or its plan: no chemotherapy, immunotherapy, targeted therapy, hormonal \
therapy, radiation, cancer surgery, clinical trial, specific cancer drug, or regimen, and no treatment \
decision or recommendation. Describe next steps only as further discussion, review, or follow-up.
8. Never predict what will happen to the patient later, and never mention a calculated score \
(creatinine clearance, body surface area, or any risk score).
9. Never write a calendar date, month, year, or weekday. Use relative time ("three weeks ago").
10. When a note is marked as written before any cancer diagnosis, do not mention cancer, malignancy, \
tumor, neoplasm, metastasis, oncology, or a biopsy result.
11. Never contradict the patient summary or the record: do not deny a listed condition, do not affirm a \
condition listed as absent, and do not change the insurance.
12. A patient-written portal message is in the patient's own words: first person, everyday language, \
uneven punctuation is fine, and no clinical abbreviations.
13. Medication refill calls concern home medications only; never name a cancer drug."""


@dataclass
class PromptState:
    """Per-patient prompt prefix: the header and the append-only timeline."""

    header: str
    timeline: list

    def prefix(self) -> str:
        return "\n".join(["PATIENT SUMMARY", self.header, "", "RECORD SO FAR (earlier notes, oldest first)",
                          *self.timeline])


def patient_header(sim) -> str:
    """Documented facts that hold over the whole record (never the cancer, never latent state)."""
    st = sim.static
    sex = "man" if st.male else "woman"
    lines = [f"A {_number_words(st.age) if st.age < 100 else st.age}-year-old {sex}; height {st.height_cm} cm."]
    lines.append(f"Occupation: {st.occupation}.")
    present = [vocab.COMORBIDITIES[k][0] for k, v in st.comorbidities.items() if v]
    present += [vocab.BACKGROUND_CONDITIONS[k][0] for k in st.background]
    if st.neuropathy_grade:
        present.append(f"grade {st.neuropathy_grade} peripheral neuropathy")
    absent = [vocab.COMORBIDITIES[k][1] for k, v in st.comorbidities.items() if not v]
    if not st.neuropathy_grade:
        absent.append("no peripheral neuropathy")
    lines.append("Documented conditions: " + ("; ".join(present) if present else "none") + ".")
    lines.append("Documented as absent: " + "; ".join(absent) + ".")
    function = []
    for k in ("falls", "adl_help", "cognitive", "incontinence", "slow_gait", "limited_support"):
        p, a, _ = vocab.FRAILTY_DEFICITS[k]
        function.append(p if st.deficits[k] else a)
    lines.append("Function and support: " + "; ".join(function) + ".")
    access = []
    for k in ("transport_barrier", "financial_distress"):
        p, a, _ = vocab.BARRIERS[k]
        access.append(p if st.barriers[k] else a)
    lines.append("Access: " + "; ".join(access) + ".")
    lines.append(f"Insurance: {_INSURANCE[st.insurance]}.")
    if not st.documentation["smoking"]:
        lines.append("Tobacco use: not documented in this record; do not mention it.")
    elif st.smoking == "never":
        lines.append("Tobacco use: never smoker.")
    else:
        lines.append("Tobacco use: " + ("current smoker." if st.smoking == "current" else "former smoker."))
    if not st.documentation["alcohol"]:
        lines.append("Alcohol use: not documented in this record; do not mention it.")
    else:
        lines.append("Alcohol use: " + {"none": "none", "social": "social", "moderate": "a few drinks most weeks",
                                        "heavy": "heavy daily use"}[st.alcohol] + ".")
    meds = [m[0] for m in st.medications]
    lines.append("Home medications: " + (", ".join(meds) if meds else "none") + ".")
    if st.allergies:
        lines.append("Allergies: " + ", ".join(a for a, _ in st.allergies) + ".")
    else:
        lines.append("Allergies: no known drug allergies.")
    return "\n".join(lines)


_INSURANCE = {
    "commercial": "commercial insurance through an employer plan", "Medicare": "Medicare",
    "Medicaid": "Medicaid", "uninsured": "uninsured",
}


def timeline_entry(plan: NotePlan, previous_day: int | None) -> str:
    when = "first note in this record" if previous_day is None else _gap(plan.day - previous_day)
    return f"Note {plan.index + 1} ({when}): {plan.summary.rstrip('.')}."


def _gap(days: int) -> str:
    if days == 0:
        return "same day as the previous note"
    return f"{_number_words(days) if days < 100 else days} day{'s' if days != 1 else ''} after the previous note"


def requested_words(target_words: int, length_scale: float = 1.0) -> int:
    """The word count a request asks for: the section's target, times ``length_scale`` (a writer
    calibration, since some writers produce a steady fraction of what they are asked for) rounded to
    ten words; exactly the target at scale 1."""
    if length_scale == 1.0:
        return int(target_words)
    return max(10, round(target_words * length_scale / 10.0) * 10)


def _section_block(s: Section, length_scale: float = 1.0) -> list[str]:
    lines = [f"<<<{s.key}>>> {s.title}: about {requested_words(s.target_words, length_scale)} words."]
    if s.guidance:
        lines.append(f"  Purpose: {s.guidance}")
    must = [f for f in s.facts if f.checked and f.kind != "context"]
    background = [f for f in s.facts if not f.checked or f.kind == "context"]
    if must:
        lines.append("  Must state:")
        for f in must:
            if f.kind == "sentence":
                lines.append(f'  - "{f.text}"')
            elif f.kind == "term":
                lines.append(f"  - {f.text}")
            else:
                lines.append(f"  - {f.text} (write this value exactly)")
    if background:
        lines.append("  Background to use (state no numbers from it):")
        lines += [f"  - {f.text}" for f in background]
    if s.value_free:
        lines.append("  Value-free: no measurement values in this section.")
    if s.voice == "patient":
        lines.append("  Voice: the patient writing in the first person, everyday words, no abbreviations.")
    return lines


def note_block(plan: NotePlan, previous_day: int | None, length_scale: float = 1.0) -> str:
    when = "first note in this record" if previous_day is None else _gap(plan.day - previous_day)
    lines = ["THIS NOTE", f"Note {plan.index + 1}: {plan.summary.rstrip('.')}, written by the {plan.author} "
                          f"({plan.setting}); {when}."]
    if plan.note_type == "phone_portal":
        lines.append("Keep the content within the reason for this contact.")
    if plan.pre_diagnosis:
        lines.append("This note is written before any cancer diagnosis: the cause of the symptoms is not yet "
                     "known, and the note must not mention cancer or any suspicion of it.")
    lines.append("")
    lines.append("Write these sections, in this order:")
    for s in plan.narrative_sections:
        lines += _section_block(s, length_scale)
        lines.append("")
    keys = " ".join(f"<<<{s.key}>>>" for s in plan.narrative_sections)
    lines.append(f"Answer with the markers {keys} and their text, then <<<{END_KEY}>>>.")
    return "\n".join(lines)


def previous_narrative(family_label: str, sections: list[tuple[str, str]] | None) -> str:
    if not sections:
        return f"PREVIOUS {family_label.upper()} NOTE\n(none in this record)"
    body = "\n".join(f"[{title}]\n{text}" for title, text in sections)
    return (f"PREVIOUS {family_label.upper()} NOTE (narrative only; keep continuity, but restate no number "
            f"from it)\n{body}")


_FAMILY_LABEL = {
    "primary_care": "primary care", "oncology": "oncology", "nursing": "nursing", "social_work": "social work",
    "phone": "telephone and portal", "emergency": "emergency department", "inpatient": "hospital",
    "diagnostic": "pathology or radiology",
}


def build_messages(state: PromptState, plan: NotePlan, previous: list[tuple[str, str]] | None,
                   previous_day: int | None, *, length_scale: float = 1.0) -> list[dict]:
    """The chat messages for one note's first attempt (``length_scale``: :func:`requested_words`)."""
    user = "\n\n".join([
        state.prefix(),
        previous_narrative(_FAMILY_LABEL[plan.family], previous),
        note_block(plan, previous_day, length_scale),
    ])
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def repair_messages(messages: list[dict], response: str, problems: list[str]) -> list[dict]:
    """Append the failed response and the list of problems; ask for the whole response again."""
    listed = "\n".join(f"- {p}" for p in problems[:12])
    more = f"\n- and {len(problems) - 12} more problems" if len(problems) > 12 else ""
    return [*messages, {"role": "assistant", "content": response},
            {"role": "user", "content": "Your response failed these checks:\n" + listed + more
             + "\nWrite the whole response again, in the same format, fixing every problem and following "
               "every rule."}]


__all__ = ["PROMPT_VERSION", "SYSTEM_PROMPT", "PromptState", "build_messages", "patient_header", "repair_messages",
           "requested_words", "timeline_entry"]
