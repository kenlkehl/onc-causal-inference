"""Note plans (spec section 5).

``build_plan`` turns one simulated record (``streams.RecordWorld``) into a
:class:`NotePlan`: one dated note per note-bearing encounter of the record
(primary care, oncology consultation and progress notes, nursing intake and
social work, telephone and portal contacts, emergency notes, admission
histories and physicals, daily inpatient progress notes, discharge summaries,
and the pathology and imaging reports), each holding typed :class:`Fact`
objects and unchecked encounter details:

* ``causal``: the current value of every documented variable, placed so the
  latest value of each lab and of ECOG is in the most recent note reporting it;
* ``superseded``: earlier lab and ECOG values in earlier notes;
* ``negation``: explicit absence of each absent comorbidity, deficit, or
  binary disease feature;
* ``carried``: history restated from an earlier note (never checked);
* ``distractor``: unrelated details (never checked).

Every non-distractor, non-carried fact carries a deterministic ``check`` that
``qc.py`` evaluates on the rendered note. Every encounter, note day, and stated
value is fixed when the record is simulated; the plan's random generator only
picks styles, distractors, carried history, and where the static facts go.
Plans are JSON-serializable and are built before any treatment or outcome
exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from heldout_bench.contexts import ContextSpec, FeatureSpec
from heldout_bench.streams import ONCOLOGY_NOTE_TYPES, NoteEvent, PatientRecord, RecordWorld, latest_lab_days
from heldout_bench.world import (
    COMORBIDITIES,
    DEFICITS,
    INSURANCE_PATTERNS,
    INSURANCE_TEXT,
    LABS,
    SES_BINARY,
    BinaryItem,
)

NOTE_TYPES = {
    "primary_care": "primary care clinic note",
    "consult": "oncology consultation (history and physical)",
    "progress": "oncology clinic progress note",
    "nursing": "oncology nursing intake assessment",
    "social_work": "oncology social work assessment",
    "telephone": "telephone or patient portal encounter note",
    "ed": "emergency department provider note",
    "admission": "hospital admission history and physical",
    "inpatient_progress": "inpatient progress note",
    "discharge": "hospital discharge summary",
    "pathology": "pathology report",
    "imaging": "imaging report",
}
REPORT_NOTE_TYPES = ("pathology", "imaging")
#: Note types whose distractors may include symptoms and examination findings.
CLINIC_NOTE_TYPES = ("primary_care", "consult", "progress")
#: Words per note type: (short, long) ranges.
NOTE_LENGTHS = {
    "primary_care": ((120, 200), (200, 280)),
    "consult": ((250, 350), (350, 480)),
    "progress": ((150, 220), (220, 320)),
    "nursing": ((100, 160), (160, 240)),
    "social_work": ((100, 160), (160, 240)),
    "telephone": ((40, 80), (80, 130)),
    "ed": ((150, 230), (230, 320)),
    "admission": ((250, 350), (350, 450)),
    "inpatient_progress": ((90, 150), (150, 230)),
    "discharge": ((150, 230), (230, 320)),
    "pathology": ((120, 180), (180, 260)),
    "imaging": ((120, 180), (180, 260)),
}
LAB_LABELS = {
    "creatinine": "Serum creatinine",
    "albumin": "Albumin",
    "hemoglobin": "Hemoglobin",
    "platelets": "Platelets",
    "anc": "Absolute neutrophil count",
    "ldh": "LDH",
    "bilirubin": "Total bilirubin",
    "alt": "ALT",
}
UNIT_FACTORS = {"k/uL": [1.0, 1000.0]}
AGE_TERMS = ("year-old", "year old", "yo", "y/o", "y.o.", "age", "aged", "years old")
ECOG_TERMS = ("ecog", "performance status", "ps")
MALE_PATTERNS = (r"\b(?:male|man|gentleman|mr\.?)\b", r"\b\d{2}\s*(?:yo|y/o|y\.o\.)?\s*(?-i:M)\b")
FEMALE_PATTERNS = (r"\b(?:female|woman|lady|mrs\.?|ms\.?)\b", r"\b\d{2}\s*(?:yo|y/o|y\.o\.)?\s*(?-i:F)\b")
NEUROPATHY_TERMS = ("neuropathy",)
NEVER_SMOKER = (r"never[\s-]*smok", r"non-?smoker", r"no (?:history of )?(?:tobacco|smoking)",
                r"denies (?:any )?(?:tobacco|smoking)", r"never used tobacco")
NO_ALCOHOL = (r"(?:does not|doesn't|denies|no|never) (?:drink|alcohol|etoh|use alcohol)",
              r"non-?drinker", r"abstains? from alcohol", r"no alcohol")

DISTRACTORS = {
    "history": (
        "seasonal allergies treated with an over-the-counter antihistamine",
        "remote appendectomy in early adulthood",
        "penicillin allergy (rash)",
        "up to date on influenza vaccination",
        "retired from work in accounting",
        "enjoys gardening and crossword puzzles",
        "volunteers at a local library once a week",
        "cataract surgery in both eyes several years ago",
        "mild seasonal rhinitis",
        "dental cleaning last month without issues",
        "brother with hypertension",
        "mother with osteoarthritis",
        "prefers to be called by a nickname",
        "enjoys listening to classical music",
        "owns a dog",
        "former high school teacher",
        "speaks English and Spanish",
    ),
    "exam": (
        "reports a good appetite this week",
        "sleeping about seven hours per night",
        "denies chest pain or palpitations",
        "no nausea or vomiting",
        "lungs clear to auscultation bilaterally",
        "abdomen soft and non-tender",
        "no lower extremity edema",
        "skin without rash",
    ),
    "pathology": (
        "specimen received in formalin, labeled with two identifiers",
        "adequate tissue for ancillary studies",
        "margins not assessable on this sample",
        "immunohistochemical controls performed appropriately",
    ),
    "imaging": (
        "comparison with no prior studies available",
        "no acute fracture identified",
        "incidental small hepatic cyst, likely benign",
        "mild degenerative changes of the spine",
    ),
}
STYLE_ABBREVIATION = ("minimal", "moderate", "heavy")
STYLE_FORMAT = ("SOAP-style headings", "narrative paragraphs", "terse bullet points")
STYLE_FORMATS = {
    "telephone": ("brief narrative", "terse bullet points"),
    "nursing": ("narrative paragraphs", "terse bullet points", "structured assessment headings"),
    "social_work": ("narrative paragraphs", "structured assessment headings"),
    "ed": ("standard emergency note headings", "narrative paragraphs", "terse bullet points"),
    "admission": ("standard history and physical headings", "terse bullet points"),
    "inpatient_progress": ("SOAP-style headings", "terse bullet points"),
    "discharge": ("standard discharge summary headings", "narrative paragraphs"),
    "pathology": ("a standard report with findings and an impression",),
    "imaging": ("a standard report with findings and an impression",),
}


@dataclass
class Fact:
    fact_id: str
    kind: str  # causal | superseded | negation | distractor | carried
    variable: str
    text: str
    check: dict[str, Any] | None = None


@dataclass
class NoteSpec:
    index: int
    day: int
    note_type: str
    facts: list[Fact] = field(default_factory=list)
    style: dict[str, Any] = field(default_factory=dict)
    #: Unchecked encounter context: ``details`` (lines for this note), ``summary`` (its line in later
    #: notes' record timelines), and ``pre_diagnosis`` (written before the cancer diagnosis).
    encounter: dict[str, Any] = field(default_factory=dict)

    @property
    def header(self) -> str:
        return f"[Day {self.day}] {NOTE_TYPES[self.note_type].capitalize()}"


@dataclass
class NotePlan:
    patient_id: str
    cancer: str
    setting: str
    notes: list[NoteSpec]
    #: "72-year-old man": given to every note's request.
    demographics: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "NotePlan":
        notes = []
        for note in record["notes"]:
            facts = [Fact(**f) for f in note["facts"]]
            notes.append(NoteSpec(index=note["index"], day=note["day"], note_type=note["note_type"],
                                  facts=facts, style=note["style"], encounter=note.get("encounter", {})))
        return cls(patient_id=record["patient_id"], cancer=record["cancer"], setting=record["setting"],
                   notes=notes, demographics=record.get("demographics", ""))

    def checked_facts(self) -> list[tuple[NoteSpec, Fact]]:
        return [(n, f) for n in self.notes for f in n.facts if f.check is not None]


def fmt(value: float, decimals: int) -> str:
    return f"{float(value):.{decimals}f}"


def numeric_check(value: float, decimals: int, terms: tuple[str, ...], *, unit: str = "",
                  strict: bool = False) -> dict[str, Any]:
    return {"type": "numeric", "value": float(value), "decimals": int(decimals), "terms": list(terms),
            "factors": UNIT_FACTORS.get(unit, [1.0]), "strict": strict}


def medication_text(count: int) -> str:
    return f"takes {count} prescription medication{'' if count == 1 else 's'} daily"


def binary_facts(item: BinaryItem, present: bool, prefix: str) -> Fact:
    if present:
        return Fact(f"{prefix}:{item.name}", "causal", item.name, item.present_text,
                    {"type": "affirmed", "terms": list(item.terms), "patterns": list(item.present_patterns)})
    return Fact(f"{prefix}:{item.name}", "negation", item.name, item.absent_text,
                {"type": "negated", "terms": list(item.terms), "patterns": list(item.absent_patterns)})


def insurance_fact(tier: str) -> Fact:
    """Explicitly documented insurance tier fact."""
    return Fact(
        "ses:insurance_tier",
        "causal",
        "insurance_tier",
        f"covered by {INSURANCE_TEXT[tier]}",
        {"type": "pattern", "patterns": list(INSURANCE_PATTERNS[tier])},
    )


def feature_fact(spec: FeatureSpec, value: Any) -> Fact:
    fid = f"feature:{spec.name}"
    if spec.kind == "categorical":
        return Fact(fid, "causal", spec.name, f"{spec.label} {value}",
                    {"type": "pattern", "patterns": list(spec.level_patterns[str(value)])})
    if spec.kind == "binary":
        if bool(value):
            return Fact(fid, "causal", spec.name, spec.present_text,
                        {"type": "affirmed", "terms": list(spec.terms), "patterns": []})
        return Fact(fid, "negation", spec.name, spec.absent_text,
                    {"type": "negated", "terms": list(spec.terms), "patterns": []})
    if spec.kind == "numeric":
        text = f"{spec.label} {fmt(value, spec.decimals)}{spec.unit}" if spec.unit == "%" else \
            f"{spec.label} {fmt(value, spec.decimals)} {spec.unit}".rstrip()
        return Fact(fid, "causal", spec.name, text,
                    numeric_check(value, spec.decimals, (*spec.terms, spec.label)))
    raise ValueError(spec.kind)


def mnar_fact(name: str, value: float) -> Fact:
    fid = f"history:{name}"
    if name == "pack_years":
        if value == 0:
            return Fact(fid, "causal", name, "never smoker", {"type": "pattern", "patterns": list(NEVER_SMOKER)})
        return Fact(fid, "causal", name, f"{int(value)} pack-year smoking history",
                    numeric_check(value, 0, ("pack-year", "pack year", "pack-years", "pack years", "pky", "py")))
    if name == "alcohol_per_week":
        if value == 0:
            return Fact(fid, "causal", name, "does not drink alcohol", {"type": "pattern", "patterns": list(NO_ALCOHOL)})
        return Fact(fid, "causal", name, f"drinks about {int(value)} alcoholic drinks per week",
                    numeric_check(value, 0, ("drink", "drinks", "alcohol", "etoh", "beers", "glasses")))
    if name == "weight_loss_pct":
        return Fact(fid, "causal", name, f"has lost {fmt(value, 1)}% of body weight over the past six months",
                    numeric_check(value, 1, ("weight", "body weight", "%")))
    raise ValueError(name)




def _style(note_type: str, rng: np.random.Generator) -> dict[str, Any]:
    length = "short" if rng.random() < 0.5 else "long"
    lo, hi = NOTE_LENGTHS[note_type][0 if length == "short" else 1]
    return {"abbreviation": str(rng.choice(STYLE_ABBREVIATION)),
            "format": str(rng.choice(STYLE_FORMATS.get(note_type, STYLE_FORMAT))),
            "length": length, "words": [lo, hi],
            "copy_forward": bool(note_type == "progress" and rng.random() < 0.3)}


#: (pools, fewest, most) distractors per note type.
DISTRACTOR_COUNTS = {
    "primary_care": (("history", "exam"), 2, 4), "consult": (("history", "exam"), 2, 4),
    "progress": (("history", "exam"), 2, 4), "nursing": (("history",), 1, 3), "social_work": (("history",), 1, 3),
    "telephone": (("history",), 0, 1), "ed": (("history",), 1, 3), "admission": (("history",), 1, 3),
    "inpatient_progress": (("history",), 0, 1), "discharge": (("history",), 1, 2),
    "pathology": (("pathology",), 2, 4), "imaging": (("imaging",), 2, 4),
}


def _distractors(note_type: str, rng: np.random.Generator) -> list[Fact]:
    pools, lo, hi = DISTRACTOR_COUNTS[note_type]
    pool = [text for name in pools for text in DISTRACTORS[name]]
    k = min(len(pool), int(rng.integers(lo, hi + 1)))
    picks = rng.choice(len(pool), size=k, replace=False) if k else []
    return [Fact(f"distractor:{note_type}:{int(i)}", "distractor", "distractor", pool[int(i)]) for i in picks]


def vitals_text(vital: dict[str, Any]) -> str:
    """Vital signs other than weight, as an unchecked encounter detail."""

    return (f"Vital signs: temperature {vital['temperature_c']:.1f} C, heart rate {vital['pulse_bpm']}, "
            f"blood pressure {vital['systolic_mmhg']}/{vital['diastolic_mmhg']}, respiratory rate "
            f"{vital['respirations_per_min']}, oxygen saturation {vital['spo2_pct']}% on room air")


def _encounter(event: NoteEvent, record: PatientRecord) -> dict[str, Any]:
    """Unchecked details of one note's encounter and its line in later notes' record timelines."""

    kind, reason = event.note_type, event.reason
    details: list[str] = []
    if kind == "primary_care":
        details.append(f"Reason for visit: {reason}")
        summary = f"primary care visit ({reason})"
    elif kind == "consult":
        details.append("Reason for visit: initial oncology consultation")
        summary = "initial oncology consultation"
    elif kind == "progress":
        details.append("Reason for visit: oncology clinic follow-up")
        summary = "oncology clinic visit"
    elif kind == "nursing":
        details.append("Nursing intake at the initial oncology visit")
        summary = "oncology nursing intake"
    elif kind == "social_work":
        details.append("Social work assessment during an oncology clinic visit")
        summary = "oncology social work assessment"
    elif kind == "telephone":
        details.append(f"Reason for contact: {reason}")
        summary = f"telephone or portal contact ({reason})"
    elif kind == "ed":
        details.append(f"Presenting complaint: {reason}")
        details.append("Disposition: admitted to the hospital" if event.admitted
                       else "Disposition: discharged home from the emergency department")
        summary = f"emergency department visit for {reason}"
    elif kind == "admission":
        details.append(f"Admitted from the emergency department for {reason}")
        summary = f"hospital admission for {reason}"
    elif kind == "inpatient_progress":
        details.append(f"Hospital day {event.hospital_day} of an admission for {reason}")
        summary = f"inpatient progress note, hospital day {event.hospital_day}"
    elif kind == "discharge":
        details.append(f"Discharged home on hospital day {event.hospital_day} after an admission for {reason}")
        summary = f"hospital discharge on hospital day {event.hospital_day}"
    else:
        summary = NOTE_TYPES[kind]
    if event.vitals:
        details.append(vitals_text(record.vital_on(event.day)))
    return {"details": details, "summary": summary, "pre_diagnosis": bool(event.pre_diagnosis)}


def _neuropathy_fact(grade: int) -> Fact:
    if grade == 0:
        return Fact("comorbidity:neuropathy", "negation", "neuropathy_grade", "no peripheral neuropathy",
                    {"type": "negated", "terms": list(NEUROPATHY_TERMS), "patterns": []})
    roman = {1: "I", 2: "II", 3: "III"}[grade]
    return Fact("comorbidity:neuropathy", "causal", "neuropathy_grade", f"grade {grade} peripheral neuropathy",
                {"type": "pattern",
                 "patterns": [rf"grade\s*(?:{grade}|{roman})\b[^.\n]{{0,40}}neuropath",
                              rf"neuropath[^.\n]{{0,40}}grade\s*(?:{grade}|{roman})\b"]})


def _carried(facts: list[Fact], prefixes: tuple[str, ...], limit: int | None = None) -> list[Fact]:
    chosen = [f for f in facts if f.fact_id.startswith(prefixes)]
    return [Fact(f"carried:{f.fact_id}", "carried", f.variable, f.text) for f in chosen[:limit]]


def build_plan(world: RecordWorld, i: int, patient_id: str, rng: np.random.Generator) -> NotePlan:
    """The note plan of patient ``i``: one note per note event of the record."""

    context: ContextSpec = world.context
    row: pd.Series = world.table.iloc[i]
    record: PatientRecord = world.patients[i]
    events = record.notes
    notes = [NoteSpec(index=k, day=int(e.day), note_type=e.note_type, style=_style(e.note_type, rng),
                      encounter=_encounter(e, record)) for k, e in enumerate(events)]
    pairs = list(zip(notes, events))
    consult = next(n for n in notes if n.note_type == "consult")
    oncology = [n for n in notes if n.note_type in ONCOLOGY_NOTE_TYPES]
    nursing = [n for n in notes if n.note_type == "nursing"]
    social = [n for n in notes if n.note_type == "social_work"]
    sex = "man" if bool(row["male"]) else "woman"

    consult.facts.append(Fact("demographics:age", "causal", "age", f"{int(row['age'])}-year-old",
                              numeric_check(row["age"], 0, AGE_TERMS)))
    consult.facts.append(Fact("demographics:sex", "causal", "male", sex,
                              {"type": "pattern", "patterns": list(MALE_PATTERNS if row["male"] else FEMALE_PATTERNS)}))
    consult.facts.append(Fact("vitals:height", "causal", "height_cm", f"Height {int(row['height_cm'])} cm",
                              numeric_check(row["height_cm"], 0, ("height", "ht", "cm"))))

    # Labs, ECOG, and weight as the record states them that day; the latest value is causal.
    latest = latest_lab_days(record)
    last_weight_day = record.vitals[-1]["day_from_index"]
    for note, event in pairs:
        if event.labs:
            values = record.labs_on(event.day)
            for lab, spec in LABS.items():
                if spec.component in values:
                    value = values[spec.component]
                    kind = "causal" if event.day == latest[lab] else "superseded"
                    note.facts.append(Fact(f"lab:{lab}:{note.index}", kind, lab,
                                           f"{LAB_LABELS[lab]} {fmt(value, spec.decimals)} {spec.unit}",
                                           numeric_check(value, spec.decimals, spec.terms, unit=spec.unit,
                                                         strict=True)))
        if event.ecog:
            ecog = record.ecog_by_day[event.day]
            kind = "causal" if event.day == record.final_visit else "superseded"
            note.facts.append(Fact(f"ecog:{note.index}", kind, "ecog", f"ECOG performance status {ecog}",
                                   numeric_check(ecog, 0, ECOG_TERMS, strict=True)))
        if event.weight:
            weight = record.vital_on(event.day)["weight_kg"]
            causal = world.generator == "notes_only" or event.day == last_weight_day
            note.facts.append(Fact("vitals:weight", "causal" if causal else "superseded", "weight_kg",
                                   f"Weight {fmt(weight, 1)} kg", numeric_check(weight, 1, ("weight", "wt", "kg"))))

    for item in COMORBIDITIES:
        consult.facts.append(binary_facts(item, bool(row[item.name]), "comorbidity"))
    consult.facts.append(_neuropathy_fact(int(row["neuropathy_grade"])))
    consult.facts.append(Fact("history:medication_count", "causal", "medication_count",
                              medication_text(int(row['medication_count'])),
                              numeric_check(row["medication_count"], 0, ("medication", "medications", "meds",
                                                                          "prescription", "prescriptions"))))
    for item in DEFICITS:
        target = nursing[0] if nursing else oncology[int(rng.integers(len(oncology)))]
        target.facts.append(binary_facts(item, bool(row[item.name]), "deficit"))
    ses_target = (social or nursing or [consult])[0]
    ses_target.facts.append(insurance_fact(str(row["insurance_tier"])))
    for item in SES_BINARY:
        ses_target.facts.append(binary_facts(item, bool(row[item.name]), "ses"))
    for name in ("pack_years", "alcohol_per_week", "weight_loss_pct"):
        if bool(row[f"doc_{name}"]):
            target = consult if name != "weight_loss_pct" else oncology[int(rng.integers(len(oncology)))]
            target.facts.append(mnar_fact(name, float(row[name])))
    reports = {n.note_type: n for n in notes if n.note_type in REPORT_NOTE_TYPES}
    for spec in context.features:
        reports.get(spec.note_type, consult).facts.append(feature_fact(spec, row[spec.name]))

    # Carried history (never checked) and distractors.
    history = [f for f in consult.facts if f.fact_id.startswith(("comorbidity:", "history:"))]
    for note in notes:
        if note.note_type == "progress" and note.style["copy_forward"]:
            note.facts.extend(_carried(history, ("comorbidity:", "history:"), 4))
        elif note.note_type == "admission" and rng.random() < 0.5:
            note.facts.extend(_carried(history, ("comorbidity:",)))
        elif note.note_type == "primary_care" and rng.random() < 0.6:
            note.facts.extend(_carried(history, ("comorbidity:",)))
        note.facts.extend(_distractors(note.note_type, rng))
    return NotePlan(patient_id=patient_id, cancer=context.cancer, setting=context.setting, notes=notes,
                    demographics=f"{int(row['age'])}-year-old {sex}")
