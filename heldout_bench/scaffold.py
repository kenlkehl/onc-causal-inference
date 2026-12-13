"""Note plans (spec section 5; realism targets ``record_realism_v1``).

``build_plan`` turns one simulated record (``modalities.RecordWorld``) into a
:class:`NotePlan`: one dated note per note event of the record. A note is a
list of :class:`Section` objects, each with one source:

* ``narrative``: written by the note writer (history of present illness,
  interval history, assessment, triage narrative, nursing and social-work
  narrative, portal messages, report findings). The writer sees only these
  sections' requests, never the code-built ones.
* ``copied``: a history section (past medical, surgical, family, social)
  copied verbatim from the patient's latest earlier note that wrote it. A
  written history section is a copy source and must be value-free.
* ``imported``: deterministic text built here from the record: lab tables with
  reference ranges and flags, vital-sign blocks, the problem list, allergies, a
  home medication list of non-oncologic drugs whose length is
  ``medication_count``, review-of-systems and examination templates consistent
  with the documented findings, and report and encounter boilerplate.

Every note holds typed :class:`Fact` objects:

* ``causal``: the current value of every documented variable, placed so the
  latest value of each lab and of ECOG is in the most recent note reporting it;
* ``superseded``: earlier lab and ECOG values in earlier notes;
* ``negation``: explicit absence of each absent comorbidity, deficit, or
  binary disease feature.

A fact's ``placement`` says which section states it: ``narrative`` facts are
requested from the writer (in the named ``section``), ``imported`` facts are
stated by an imported section (a lab table, the vital signs, the medication
list, the social-work screening block). Every checked fact carries a
deterministic ``check`` that ``qc.py`` evaluates on the assembled note. Every
encounter, note day, and stated value is fixed when the record is simulated;
the plan's random generator only picks styles, lengths, section layouts,
copy-forward, the patient's background (allergies, surgeries, family history,
occupation, home medications), and where the static facts go. Plans are
JSON-serializable and are built before any treatment or outcome exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from heldout_bench.contexts import ContextSpec, FeatureSpec
from heldout_bench.schema import LAB_UNITS
from heldout_bench.modalities import (
    BMP,
    CBC_DIFF,
    CMP,
    COMPONENT_DECIMALS,
    NoteEvent,
    PatientRecord,
    RecordWorld,
    latest_lab_days,
)
from heldout_bench.world import (
    COMORBIDITIES,
    DEFICITS,
    INSURANCE_PATTERNS,
    INSURANCE_TEXT,
    LABS,
    SES_BINARY,
    WEIGHT_LOSS_THRESHOLD,
    BinaryItem,
    weight_loss_onset_day,
    weight_loss_pct_on,
)

NOTE_TYPES = {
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
#: Report types that carry context features; report-like types get no record timeline.
REPORT_NOTE_TYPES = ("pathology", "imaging")
NO_TIMELINE_TYPES = ("pathology", "imaging", "interval_imaging")
#: Words of the whole note (all sections): median, lowest, highest, and the target share the writer writes.
NOTE_TARGETS = {
    "primary_care": (550, 300, 900, 0.40),
    "consult": (1000, 700, 1500, 0.45),
    "progress": (650, 400, 1000, 0.35),
    "nursing": (300, 150, 500, 0.60),
    "social_work": (450, 250, 700, 0.70),
    "telephone": (90, 30, 250, 0.90),
    "portal": (90, 30, 250, 0.90),
    "ed": (900, 600, 1300, 0.40),
    "admission": (1200, 900, 1600, 0.40),
    "inpatient_progress": (800, 500, 1100, 0.30),
    "discharge": (900, 600, 1300, 0.45),
    "pathology": (350, 200, 500, 0.60),
    "imaging": (350, 200, 500, 0.60),
    "interval_imaging": (350, 200, 500, 0.60),
}
#: The writer's words for a note are ``W - code-built words``, kept within these multiples of
#: ``share x W`` (``W`` drawn log-normal around the median, clipped to the type's range).
NARRATIVE_BOUNDS = (0.6, 1.4)
#: Fewest words requested for one narrative section.
MIN_SECTION_WORDS = 20
#: Share of lab-day notes whose labs are an imported table (the rest state them in the narrative).
IMPORTED_LAB_SHARE = 0.7
#: History sections and the note types that carry them.
HISTORY_SECTIONS = ("Past medical history", "Past surgical history", "Family history", "Social history")
HISTORY_LAYOUT = {
    "primary_care": HISTORY_SECTIONS,
    "consult": HISTORY_SECTIONS,
    "progress": ("Past medical history", "Social history"),
    "ed": HISTORY_SECTIONS,
    "admission": HISTORY_SECTIONS,
}
#: Probability that a note rewrites a history section instead of copying the latest one forward. The
#: consultation always writes its past medical and social history (they carry the static history facts).
REWRITE_PROB = {"primary_care": 0.25, "consult": 0.4, "progress": 0.05, "ed": 0.15, "admission": 0.15}
CONSULT_FRESH = ("Past medical history", "Social history")
#: Words requested for a written history section (past medical: base plus per listed condition).
HISTORY_WORDS = {"Past medical history": (30, 8), "Past surgical history": (20, 0), "Family history": (25, 0),
                 "Social history": (40, 0)}
#: Narrative sections that share the rest of the writer's words, with their weights.
MAIN_SECTIONS: dict[str, tuple[tuple[str, float], ...]] = {
    "primary_care": (("History of present illness", 0.6), ("Assessment and plan", 0.4)),
    "consult": (("History of present illness", 0.6), ("Assessment", 0.4)),
    "progress": (("Interval history", 0.6), ("Assessment", 0.4)),
    "nursing:intake": (("Nursing assessment", 1.0),),
    "nursing:distress screen": (("Distress screening", 1.0),),
    "nursing:symptom visit": (("Nursing visit", 1.0),),
    "social_work:psychosocial assessment": (("Psychosocial assessment", 0.7), ("Interventions", 0.3)),
    "social_work": (("Social work follow-up", 1.0),),
    "telephone": (("Telephone encounter", 1.0),),
    "portal": (("Patient message", 0.65), ("Nurse reply", 0.35)),
    "ed": (("History of present illness", 0.55), ("Emergency department course and medical decision making", 0.45)),
    "admission": (("History of present illness", 0.6), ("Assessment and plan", 0.4)),
    "inpatient_progress": (("Subjective and overnight events", 0.4), ("Assessment and plan", 0.6)),
    "discharge": (("Hospital course", 1.0),),
    "pathology": (("Microscopic description", 0.55), ("Diagnosis", 0.45)),
    "imaging": (("Findings", 0.7), ("Impression", 0.3)),
    "interval_imaging": (("Findings", 0.7), ("Impression", 0.3)),
}
#: Narrative section that states a note's lab values when they are not an imported table, and its ECOG.
DATA_SECTION = {"primary_care": "Assessment and plan", "consult": "Assessment", "progress": "Assessment",
                "ed": "Emergency department course and medical decision making",
                "admission": "Assessment and plan", "inpatient_progress": "Assessment and plan",
                "discharge": "Hospital course"}
#: Earlier same-family note whose narrative a request shows for continuity (family, most days back).
CONTINUITY = {"primary_care": ("primary_care", 365), "consult": ("oncology", 365), "progress": ("oncology", 365),
              "nursing": ("nursing", 365), "social_work": ("social_work", 365), "ed": ("hospital", 14),
              "admission": ("hospital", 14), "inpatient_progress": ("hospital", 14),
              "discharge": ("hospital", 14)}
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
#: Mentions a note may not make of a partially documented history item the record does not document.
UNDOCUMENTED_PATTERNS = {
    "pack_years": (r"smok", r"tobacco", r"cigar", r"pack[\s-]?years?", r"\bpky\b"),
    "alcohol_per_week": (r"alcohol", r"\betoh\b", r"\bbeers?\b", r"\bwine\b", r"liquor",
                         r"drinks? (?:per|a|each) (?:week|day|night)", r"(?:social|heavy|binge)(?:ly)? drink"),
}

# --------------------------------------------------------------------------
# Patient background (fixed once per patient; never checked)
# --------------------------------------------------------------------------

ALLERGY_OPTIONS = (("penicillin", "rash"), ("sulfa drugs", "hives"), ("codeine", "nausea"),
                   ("latex", "contact dermatitis"), ("iodinated contrast", "hives"), ("shellfish", "hives"))
SURGERY_OPTIONS = ("appendectomy in early adulthood", "laparoscopic cholecystectomy", "right knee arthroscopy",
                   "cataract surgery in both eyes", "inguinal hernia repair", "tonsillectomy in childhood",
                   "carpal tunnel release", "repair of a fractured wrist", "left total hip replacement")
FEMALE_SURGERIES = ("hysterectomy", "cesarean delivery")
FAMILY_OPTIONS = ("mother with hypertension", "father with hypertension", "brother with hypertension",
                  "mother with osteoarthritis", "father with glaucoma", "sister with hypothyroidism",
                  "mother with osteoporosis", "father with a stroke in his seventies", "brother with asthma",
                  "sister with migraines")
WORKING_OCCUPATIONS = ("works as an electrician", "works in retail", "works as an office manager",
                       "works as a librarian", "works in construction", "works as a bus driver",
                       "works as a bookkeeper")
RETIRED_OCCUPATIONS = ("retired accountant", "retired high school teacher", "retired nurse", "retired truck driver",
                       "retired machinist", "retired postal worker", "retired factory worker")
LEISURE_OPTIONS = ("enjoys gardening", "enjoys crossword puzzles", "volunteers at a local library once a week",
                   "enjoys fishing", "attends church weekly", "plays cards with friends", "enjoys cooking",
                   "enjoys listening to music")
#: Home medications by documented condition (never an oncologic drug).
CONDITION_MEDICATIONS = {
    "diabetes": ("metformin 1,000 mg twice daily", "glipizide 5 mg daily", "insulin glargine 20 units at bedtime",
                 "sitagliptin 100 mg daily"),
    "heart_failure": ("carvedilol 12.5 mg twice daily", "furosemide 40 mg daily", "spironolactone 25 mg daily"),
    "copd": ("tiotropium inhaler once daily", "fluticasone-salmeterol inhaler twice daily",
             "albuterol inhaler as needed"),
    "ckd": ("calcitriol 0.25 mcg daily", "sevelamer 800 mg with meals"),
    "prior_mi": ("aspirin 81 mg daily", "atorvastatin 80 mg nightly", "metoprolol succinate 50 mg daily",
                 "clopidogrel 75 mg daily"),
    "neuropathy": ("gabapentin 300 mg three times daily", "duloxetine 30 mg daily"),
}
#: Other home medications with the condition each implies (``None``: no condition).
GENERIC_MEDICATIONS = (
    ("lisinopril 20 mg daily", "hypertension"), ("amlodipine 5 mg daily", "hypertension"),
    ("hydrochlorothiazide 25 mg daily", "hypertension"), ("atorvastatin 20 mg nightly", "hyperlipidemia"),
    ("rosuvastatin 10 mg daily", "hyperlipidemia"), ("omeprazole 20 mg daily", "gastroesophageal reflux disease"),
    ("pantoprazole 40 mg daily", "gastroesophageal reflux disease"), ("levothyroxine 75 mcg daily", "hypothyroidism"),
    ("sertraline 50 mg daily", "depression"), ("escitalopram 10 mg daily", "anxiety"),
    ("cholecalciferol 1,000 units daily", None), ("loratadine 10 mg daily", "seasonal allergies"),
    ("alendronate 70 mg weekly", "osteoporosis"), ("meloxicam 7.5 mg daily", "osteoarthritis"),
    ("trazodone 50 mg at bedtime", "insomnia"), ("fluticasone nasal spray daily", "allergic rhinitis"),
)
MALE_MEDICATIONS = (("tamsulosin 0.4 mg nightly", "benign prostatic hyperplasia"),
                    ("finasteride 5 mg daily", "benign prostatic hyperplasia"))
#: Lifestyle details a clinic history may mention (never checked).
LIFESTYLE_DETAILS = ("sleeping about seven hours per night", "walking most days of the week",
                     "eating three meals a day", "keeping a symptom diary")


@dataclass
class Background:
    """A patient's unchecked background, fixed once per patient."""

    allergies: list[tuple[str, str]]
    surgeries: list[str]
    family: list[str]
    occupation: str
    leisure: str
    medications: list[str]
    conditions: list[str]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def sample_background(row: pd.Series, rng: np.random.Generator) -> Background:
    male = bool(row["male"])
    age = int(row["age"])
    allergies = ([] if rng.random() < 0.6 else
                 [ALLERGY_OPTIONS[int(i)] for i in rng.choice(len(ALLERGY_OPTIONS), size=int(rng.integers(1, 3)),
                                                              replace=False)])
    surgeries_pool = SURGERY_OPTIONS + (() if male else FEMALE_SURGERIES)
    surgeries = [surgeries_pool[int(i)] for i in sorted(rng.choice(len(surgeries_pool), size=int(rng.integers(0, 4)),
                                                                   replace=False))]
    family = [FAMILY_OPTIONS[int(i)] for i in sorted(rng.choice(len(FAMILY_OPTIONS), size=int(rng.integers(1, 4)),
                                                                replace=False))]
    working = age < 62 or (age < 67 and rng.random() < 0.4)
    occupation = str(rng.choice(WORKING_OCCUPATIONS if working else RETIRED_OCCUPATIONS))
    leisure = str(rng.choice(LEISURE_OPTIONS))
    medications, conditions = _medications(row, rng)
    return Background(allergies, surgeries, family, occupation, leisure, medications, conditions)


def _medications(row: pd.Series, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """``medication_count`` home medications: one per documented condition first, then others."""

    count = int(row["medication_count"])
    present = [name for name in CONDITION_MEDICATIONS if name != "neuropathy" and bool(row[name])]
    if int(row["neuropathy_grade"]) > 0:
        present.append("neuropathy")
    first = [str(rng.choice(CONDITION_MEDICATIONS[name])) for name in present]
    extra_condition = [m for name in present for m in CONDITION_MEDICATIONS[name] if m not in first]
    generic = list(GENERIC_MEDICATIONS) + (list(MALE_MEDICATIONS) if bool(row["male"]) else [])
    order = [generic[int(i)] for i in rng.permutation(len(generic))]
    chosen = first[:count]
    conditions: list[str] = []
    names = {m.split()[0] for m in chosen}
    for med in [m for m in rng.permutation(extra_condition)] + [m for m, _ in order]:
        if len(chosen) >= count:
            break
        if med.split()[0] in names:
            continue
        chosen.append(str(med))
        names.add(med.split()[0])
    implied = dict(order)
    for med in chosen:
        condition = implied.get(med)
        if condition and condition not in conditions:
            conditions.append(condition)
    return chosen, conditions


# --------------------------------------------------------------------------
# Plan objects
# --------------------------------------------------------------------------


@dataclass
class Fact:
    fact_id: str
    kind: str  # causal | superseded | negation
    variable: str
    text: str
    check: dict[str, Any] | None = None
    #: ``narrative`` (the writer states it in ``section``) or ``imported`` (an imported section states it).
    placement: str = "narrative"
    section: str = ""


@dataclass
class Section:
    name: str
    source: str  # narrative | copied | imported
    #: Narrative: words requested; imported: words of ``text``; copied: planned words of its source.
    words: int = 0
    #: Imported: the text. Copied and narrative: filled when the note is rendered.
    text: str = ""
    #: Copied: the note index whose section this copies, and that section's name when it differs.
    copy_from: int | None = None
    copy_section: str = ""
    #: Narrative history sections are copy sources and must state no lab, ECOG, weight, or vital-sign value.
    value_free: bool = False
    #: Narrative: unchecked details the writer may use.
    details: list[str] = field(default_factory=list)


@dataclass
class NoteSpec:
    index: int
    day: int
    note_type: str
    facts: list[Fact] = field(default_factory=list)
    style: dict[str, Any] = field(default_factory=dict)
    #: Unchecked encounter context: ``details`` (lines for the writer), ``summary`` (its line in later
    #: notes' record timelines), ``pre_diagnosis`` (written before the cancer diagnosis), ``title``.
    encounter: dict[str, Any] = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)
    #: Note index whose narrative the request shows for continuity.
    continuity_from: int | None = None

    @property
    def header(self) -> str:
        title = self.encounter.get("title") or NOTE_TYPES[self.note_type].capitalize()
        return f"[Day {self.day}] {title}"

    def narrative_sections(self) -> list[Section]:
        return [s for s in self.sections if s.source == "narrative"]


@dataclass
class NotePlan:
    patient_id: str
    cancer: str
    setting: str
    notes: list[NoteSpec]
    #: "72-year-old man": given to every note's request.
    demographics: str = ""
    #: Section header style of this patient's notes (``upper`` or ``title``).
    header_style: str = "upper"
    #: Partially documented history items the record does not document (no note may mention them).
    undocumented: list[str] = field(default_factory=list)
    #: First day the six-month weight loss exceeds 5% (None when it does not by the index): notes dated on
    #: or after it must not deny the weight loss, and no earlier note states it.
    weight_loss_since: int | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "NotePlan":
        notes = []
        for note in record["notes"]:
            facts = [Fact(**f) for f in note["facts"]]
            sections = [Section(**s) for s in note.get("sections", [])]
            notes.append(NoteSpec(index=note["index"], day=note["day"], note_type=note["note_type"],
                                  facts=facts, style=note["style"], encounter=note.get("encounter", {}),
                                  sections=sections, continuity_from=note.get("continuity_from")))
        return cls(patient_id=record["patient_id"], cancer=record["cancer"], setting=record["setting"],
                   notes=notes, demographics=record.get("demographics", ""),
                   header_style=record.get("header_style", "upper"), undocumented=record.get("undocumented", []),
                   weight_loss_since=record.get("weight_loss_since"))

    def checked_facts(self) -> list[tuple[NoteSpec, Fact]]:
        return [(n, f) for n in self.notes for f in n.facts if f.check is not None]


# --------------------------------------------------------------------------
# Facts
# --------------------------------------------------------------------------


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


def _neuropathy_fact(grade: int) -> Fact:
    if grade == 0:
        return Fact("comorbidity:neuropathy", "negation", "neuropathy_grade", "no peripheral neuropathy",
                    {"type": "negated", "terms": list(NEUROPATHY_TERMS), "patterns": []})
    roman = {1: "I", 2: "II", 3: "III"}[grade]
    return Fact("comorbidity:neuropathy", "causal", "neuropathy_grade", f"grade {grade} peripheral neuropathy",
                {"type": "pattern",
                 "patterns": [rf"grade\s*(?:{grade}|{roman})\b[^.\n]{{0,40}}neuropath",
                              rf"neuropath[^.\n]{{0,40}}grade\s*(?:{grade}|{roman})\b"]})


def _copy(fact: Fact, **changes: Any) -> Fact:
    return Fact(**{**asdict(fact), **changes})


# --------------------------------------------------------------------------
# Imported sections
# --------------------------------------------------------------------------

#: Lab table rows: label and reference range (``(lo, hi)``, or by sex ``{"M": ..., "F": ...}``).
LAB_TABLE = {
    "wbc": ("WBC", (4.0, 11.0)),
    "hemoglobin": ("Hemoglobin", {"M": (13.5, 17.5), "F": (12.0, 15.5)}),
    "hematocrit": ("Hematocrit", {"M": (41.0, 53.0), "F": (36.0, 46.0)}),
    "platelets": ("Platelets", (150, 400)),
    "neutrophils_abs": ("Absolute neutrophil count", (1.8, 7.7)),
    "lymphocytes_abs": ("Absolute lymphocyte count", (1.0, 4.8)),
    "sodium": ("Sodium", (135, 145)),
    "potassium": ("Potassium", (3.5, 5.1)),
    "chloride": ("Chloride", (98, 107)),
    "co2": ("CO2", (22, 29)),
    "bun": ("BUN", (7, 20)),
    "creatinine": ("Creatinine", {"M": (0.70, 1.30), "F": (0.50, 1.10)}),
    "glucose": ("Glucose", (70, 99)),
    "calcium": ("Calcium", (8.5, 10.5)),
    "albumin": ("Albumin", (3.5, 5.0)),
    "bilirubin": ("Total bilirubin", (0.2, 1.2)),
    "ast": ("AST", (10, 40)),
    "alt": ("ALT", (7, 56)),
    "alp": ("Alkaline phosphatase", (44, 147)),
    "ldh": ("LDH", (120, 250)),
}
LAB_ORDER = tuple(dict.fromkeys((*CBC_DIFF, *CMP, *BMP, "ldh")))
#: Core lab components flagged in a request's summary of an imported table (no values).
FLAG_NAMES = {"hemoglobin": "hemoglobin", "platelets": "platelets", "neutrophils_abs": "neutrophils",
              "creatinine": "creatinine", "albumin": "albumin", "bilirubin": "bilirubin", "alt": "ALT",
              "ldh": "LDH"}


def _reference(component: str, male: bool) -> tuple[float, float]:
    ref = LAB_TABLE[component][1]
    return ref["M" if male else "F"] if isinstance(ref, dict) else ref


def lab_flags(values: dict[str, float], male: bool) -> dict[str, str]:
    out = {}
    for component, value in values.items():
        lo, hi = _reference(component, male)
        if value > hi:
            out[component] = "H"
        elif value < lo:
            out[component] = "L"
    return out


def lab_table_text(values: dict[str, float], male: bool, prior: list[dict[str, float]] | None = None) -> str:
    """One row per component drawn that day: value, unit, reference range, flag, and earlier results."""

    flags = lab_flags(values, male)
    rows = []
    for component in LAB_ORDER:
        if component not in values:
            continue
        decimals = COMPONENT_DECIMALS[component]
        label = LAB_TABLE[component][0]
        unit = "U/L" if component == "ldh" else LAB_UNITS[component]
        lo, hi = _reference(component, male)
        row = f"{label} {fmt(values[component], decimals)} {unit} (ref {fmt(lo, decimals)}-{fmt(hi, decimals)})"
        if component in flags:
            row += f" {flags[component]}"
        earlier = [fmt(p[component], decimals) for p in (prior or []) if component in p]
        if earlier:
            row += f"; previous {', '.join(earlier)}"
        rows.append(row)
    return "\n".join(rows)


def vitals_text(vital: dict[str, Any], *, weight: bool = False, height: int | None = None) -> str:
    """A vital-sign block (weight only for the note that states it)."""

    parts = [f"Temperature {vital['temperature_c']:.1f} C", f"heart rate {vital['pulse_bpm']}",
             f"blood pressure {vital['systolic_mmhg']}/{vital['diastolic_mmhg']}",
             f"respiratory rate {vital['respirations_per_min']}",
             f"oxygen saturation {vital['spo2_pct']}% on room air"]
    if weight:
        parts.append(f"weight {fmt(vital['weight_kg'], 1)} kg")
    if height is not None:
        parts.append(f"height {int(height)} cm")
    return ", ".join(parts) + "."


def allergies_text(background: Background) -> str:
    if not background.allergies:
        return "No known drug allergies."
    return "; ".join(f"{a.capitalize()} ({r})" for a, r in background.allergies) + "."


_SIG = re.compile(r"^(.*?\b(?:mg|mcg|units|inhaler|spray))\s+(.*)$")


def medication_sig(medication: str) -> str:
    """``metformin 1,000 mg twice daily`` -> ``metformin 1,000 mg tablet: take by mouth twice daily``."""

    match = _SIG.match(medication)
    if match is None:
        return medication
    name, when = match.groups()
    if "inhaler" in name:
        return f"{name}: inhale {when}"
    if "spray" in name:
        return f"{name}: use in each nostril {when}"
    if name.endswith("units"):
        return f"{name}: inject under the skin {when}"
    return f"{name} tablet: take by mouth {when}"


def medications_text(background: Background, *, reconciled: bool = False) -> str:
    count = len(background.medications)
    head = f"Current prescription medications ({count}):"
    if not count:
        return head + " none."
    lines = [f"- {medication_sig(m)}" for m in background.medications]
    if reconciled:
        lines.append("Medication list reconciled with the patient; no changes reported since the last visit.")
    return head + "\n" + "\n".join(lines)


def problem_list_text(row: pd.Series, background: Background, cancer: str | None) -> str:
    items = [cancer[0].upper() + cancer[1:]] if cancer else []
    for item in COMORBIDITIES:
        if bool(row[item.name]):
            items.append(item.present_text[0].upper() + item.present_text[1:])
    grade = int(row["neuropathy_grade"])
    if grade:
        # Severity words, not "grade N", which disease-grade patterns (sarcoma, NET) would also match.
        items.append(f"Peripheral neuropathy, {('mild', 'moderate', 'severe')[grade - 1]}")
    items += [c[0].upper() + c[1:] for c in background.conditions]
    return "\n".join(f"- {i}" for i in items) if items else "No chronic problems listed."


#: Review-of-systems lines: (system, negative statement).
ROS_SYSTEMS = (
    ("Constitutional", "No fevers or chills."),
    ("Eyes", "No vision changes."),
    ("Ears, nose, and throat", "No sore throat or nasal congestion."),
    ("Cardiovascular", "No chest pain or palpitations."),
    ("Respiratory", "No cough or wheezing."),
    ("Gastrointestinal", "No nausea, vomiting, diarrhea, or abdominal pain."),
    ("Genitourinary", "No dysuria or hematuria."),
    ("Musculoskeletal", "No joint swelling."),
    ("Skin", "No rash."),
    ("Neurological", "No headaches."),
    ("Hematologic", "No easy bruising or bleeding."),
    ("Psychiatric", "No depressed mood."),
)
#: Positive review-of-systems statements by encounter complaint or reason.
ROS_POSITIVE = {
    "fever": ("Constitutional", "Positive for fevers and chills."),
    "shortness of breath": ("Respiratory", "Positive for shortness of breath."),
    "cough": ("Respiratory", "Positive for cough."),
    "abdominal pain": ("Gastrointestinal", "Positive for abdominal pain. No vomiting."),
    "nausea and vomiting": ("Gastrointestinal", "Positive for nausea and vomiting."),
    "fatigue": ("Constitutional", "Positive for fatigue. No fevers."),
    "acute kidney injury": ("Genitourinary", "Positive for decreased urine output."),
    "neutropenia": ("Constitutional", "Positive for malaise. No chills."),
    "visit for a sinus infection": ("Ears, nose, and throat", "Positive for sinus pressure and congestion."),
    "visit for low back pain": ("Musculoskeletal", "Positive for low back pain."),
    "visit for a cough": ("Respiratory", "Positive for cough."),
    "visit for fatigue": ("Constitutional", "Positive for fatigue. No fevers."),
    "visit for a skin rash": ("Skin", "Positive for a rash."),
    "visit for knee pain": ("Musculoskeletal", "Positive for knee pain."),
}
ROS_COUNTS = {"primary_care": 10, "consult": 12, "progress": 7, "ed": 9, "admission": 12}


def _mentions(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<![a-z]){re.escape(t.lower())}(?![a-z])", text.lower()) for t in terms)


def disease_terms(context: ContextSpec) -> tuple[str, ...]:
    """Terms of the context's binary disease findings, which template text never mentions (``B symptoms``
    are fevers and night sweats, so a templated "No fevers" would deny them)."""

    return tuple(t for spec in context.features if spec.kind == "binary" for t in spec.terms)


def ros_text(note_type: str, reason: str, row: pd.Series, avoid: tuple[str, ...] = ()) -> str:
    positive = dict([ROS_POSITIVE[reason]]) if reason in ROS_POSITIVE else {}
    if int(row["neuropathy_grade"]) > 0:
        positive.setdefault("Neurological", "Positive for numbness and tingling in the feet.")
    systems = ROS_SYSTEMS[:ROS_COUNTS[note_type]]
    lines = [f"{system}: {positive.get(system, negative)}" for system, negative in systems]
    lines += [f"{system}: {text}" for system, text in positive.items() if system not in dict(systems)]
    return "\n".join(line for line in lines if not _mentions(line, avoid))


def exam_text(note_type: str, reason: str, row: pd.Series, vital: dict[str, Any] | None, *,
              ecog: int | None = None, short: bool = False, avoid: tuple[str, ...] = ()) -> str:
    acute = note_type in ("ed", "admission", "inpatient_progress")
    if ecog is not None and ecog >= 3:
        general = "Chronically ill-appearing, resting in a chair."
    elif acute and reason in ("abdominal pain", "nausea and vomiting", "shortness of breath", "fever"):
        general = "Appears uncomfortable, in mild distress."
    else:
        general = "Well-appearing, in no acute distress."
    lungs = "Clear to auscultation bilaterally."
    if reason in ("shortness of breath", "cough", "visit for a cough"):
        lungs = "Scattered rhonchi bilaterally, no accessory muscle use."
    elif bool(row["copd"]):
        lungs = "Mildly prolonged expiratory phase, no wheezes."
    heart = "Tachycardic, regular rhythm." if vital and vital["pulse_bpm"] > 100 else \
        "Regular rate and rhythm, no murmurs."
    abdomen = ("Tender to palpation in the epigastrium, no rebound or guarding." if reason == "abdominal pain"
               else "Soft, non-tender, non-distended.")
    mucosa = "Mucous membranes dry." if reason == "nausea and vomiting" else "Mucous membranes moist."
    extremities = ("Trace bilateral lower extremity edema." if bool(row["heart_failure"])
                   else "No clubbing or cyanosis.")
    neuro = "No focal deficits." if bool(row["cognitive"]) else "Alert and oriented, no focal deficits."
    lines = [("General", general), ("Head, eyes, ears, nose, throat", f"Normocephalic, atraumatic. {mucosa}"),
             ("Neck", "Supple."), ("Lungs", lungs), ("Cardiovascular", heart), ("Abdomen", abdomen),
             ("Extremities", extremities), ("Skin", "Warm and dry, no rash."), ("Neurological", neuro),
             ("Psychiatric", "Normal mood and affect.")]
    if short:
        lines = [lines[0], lines[3], lines[4], lines[5], lines[6]]
    return "\n".join(f"{name}: {text}" for name, text in lines if not _mentions(text, avoid))


#: Imaging examinations and techniques by context (diagnostic and interval imaging).
IMAGING_EXAMS = {
    "hnscc": ("CT neck and chest with intravenous contrast", "CT"),
    "dlbcl": ("PET/CT from the skull base to the mid-thigh", "PET"),
    "hodgkin": ("PET/CT from the skull base to the mid-thigh", "PET"),
    "mesothelioma": ("CT chest with intravenous contrast", "CT"),
    "aml_older": ("CT chest without contrast", "CT"),
    "anal_scc": ("MRI pelvis with and without contrast", "MRI"),
    "sarcoma": ("MRI of the involved extremity with and without contrast", "MRI"),
    "net": ("CT abdomen and pelvis with intravenous contrast", "CT"),
}
DEFAULT_EXAM = ("CT chest, abdomen, and pelvis with intravenous contrast", "CT")
TECHNIQUE = {
    "CT": ("Axial images were acquired through the region of interest. Coronal and sagittal reformatted images "
           "were reviewed. One or more dose reduction techniques were used, including automated exposure "
           "control, adjustment of the tube current and voltage for patient size, and iterative "
           "reconstruction. Intravenous contrast was administered without immediate complication."),
    "PET": ("Whole-body images were acquired after intravenous administration of the radiotracer and an uptake "
            "period. A low-dose CT was performed for attenuation correction and anatomic localization. Images "
            "were reviewed in the axial, coronal, and sagittal planes, with fused and maximum intensity "
            "projection displays. Fasting status and blood glucose were confirmed before injection."),
    "MRI": ("Multiplanar, multisequence images were obtained before and after intravenous gadolinium, "
            "including fat-suppressed fluid-sensitive, diffusion-weighted, and post-contrast sequences. The "
            "study was reviewed on a dedicated workstation with subtraction images. Gadolinium was administered "
            "without immediate complication."),
}
PATHOLOGY_SPECIMEN = "Tissue biopsy, submitted for histologic evaluation."
PATHOLOGY_GROSS = ("Received in formalin, labeled with two patient identifiers, are multiple tan-white soft tissue "
                   "fragments. The specimen is entirely submitted in labeled cassettes for routine processing.")
PATHOLOGY_ANCILLARY = ("Immunohistochemical and other ancillary studies were performed on formalin-fixed, "
                       "paraffin-embedded tissue with appropriate positive and negative controls. These tests "
                       "were developed and their performance characteristics determined by this laboratory.")
ATTESTATION = ("I personally saw and examined the patient. I reviewed the available records, laboratory "
               "results, and vital signs.")
DISCHARGE_INSTRUCTIONS = {
    "fever": "Return to the emergency department for fever, shaking chills, confusion, or lightheadedness.",
    "shortness of breath": "Return for worsening shortness of breath, chest pain, or lips turning blue.",
    "cough": "Return for worsening cough, shortness of breath, or fever.",
    "abdominal pain": "Return for worsening abdominal pain, vomiting, or blood in the stool.",
    "acute kidney injury": "Drink fluids as directed. Return for decreased urination or lightheadedness.",
    "fatigue": "Rest as needed. Return for fainting, chest pain, or new shortness of breath.",
    "neutropenia": "Wash hands often and avoid sick contacts. Return for fever or chills.",
    "nausea and vomiting": "Take small sips of fluids often. Return if unable to keep fluids down.",
}
HEALTH_MAINTENANCE = ("Influenza vaccine: received this season. Pneumococcal vaccine: up to date. Shingles "
                      "vaccine: completed. Tetanus booster: within the past ten years. Eye examination: within "
                      "the past two years. Dental care: routine cleanings.")
IMAGING_OTHER = {
    "CT": ("Thyroid: unremarkable. Heart: normal in size. Pericardium: unremarkable. Gallbladder: unremarkable. "
           "Kidneys: no hydronephrosis. Bladder: unremarkable. Osseous structures: mild degenerative changes "
           "of the spine. Lines and tubes: none. Soft tissues: unremarkable."),
    "PET": ("Physiologic radiotracer distribution in the brain, myocardium, and urinary tract. Thyroid: "
            "unremarkable. Kidneys: no hydronephrosis. Bowel: physiologic activity without a focal abnormality. "
            "Osseous structures: mild degenerative changes of the spine without focal uptake."),
    "MRI": ("Visualized vasculature: patent. Subcutaneous tissues: "
            "unremarkable apart from the region described above. Joint fluid: physiologic. Regional lymph nodes: "
            "assessed in the field of view. Adjacent osseous structures: no fracture."),
}
IMAGING_SIGNATURE = ("This report was electronically signed by the attending radiologist after review of all "
                     "images. Preliminary findings were communicated to the ordering clinician.")
PATHOLOGY_ADEQUACY = "Specimen adequacy: adequate for evaluation. Intraoperative consultation: not performed."
PATHOLOGY_DISCLAIMER = ("Some ancillary tests were developed and their performance characteristics determined by "
                        "this laboratory. They have not been cleared or approved by the Food and Drug "
                        "Administration, which has determined that such clearance or approval is not necessary. "
                        "The laboratory is certified to perform high-complexity clinical testing.")
NURSING_EDUCATION = ("Education provided: clinic hours and the after-hours telephone line, hand hygiene and "
                     "infection precautions, when to call the clinic, and how to use the patient portal. "
                     "Preferred learning method: verbal and written. Interpreter needed: no. The patient "
                     "verbalized understanding.")
ED_INTERVENTIONS = {
    "fever": "Blood cultures drawn. Acetaminophen given by mouth. Intravenous fluids started.",
    "shortness of breath": "Supplemental oxygen by nasal cannula. Chest radiograph obtained.",
    "cough": "Chest radiograph obtained. Respiratory viral panel sent.",
    "abdominal pain": "Intravenous fluids started. Abdominal imaging obtained.",
    "acute kidney injury": "Intravenous fluids started. Urinalysis sent. Bladder scan performed.",
    "fatigue": "Intravenous fluids started. Electrocardiogram obtained.",
    "neutropenia": "Blood cultures drawn. Intravenous fluids started. Neutropenic precautions ordered.",
    "nausea and vomiting": "Intravenous fluids and an antiemetic given.",
}
ED_REVIEW = ("Results reviewed: laboratory studies, imaging obtained in the department, the electrocardiogram "
             "when performed, and nursing documentation.")
ADMISSION_ORDERS = ("Code status: full code. Venous thromboembolism prophylaxis: subcutaneous heparin. Diet: "
                    "regular as tolerated. Activity: as tolerated with assistance as needed.")
DISCHARGE_GENERAL = ("Condition at discharge: stable. Diet: regular. Activity: as tolerated. Pending results at "
                     "discharge: none. The patient was given written instructions and verbalized understanding.")
#: Supportive inpatient medications by admission reason (never oncologic).
INPATIENT_MEDICATIONS = {
    "fever": ("{antibiotic}", "acetaminophen 650 mg by mouth every 6 hours as needed for fever"),
    "neutropenia": ("{antibiotic}", "acetaminophen 650 mg by mouth every 6 hours as needed for fever"),
    "shortness of breath": ("albuterol nebulizer every 4 hours as needed for wheezing",
                            "guaifenesin 600 mg by mouth twice daily"),
    "cough": ("albuterol nebulizer every 4 hours as needed for wheezing",
              "benzonatate 100 mg by mouth three times daily as needed for cough"),
    "abdominal pain": ("oxycodone 5 mg by mouth every 4 hours as needed for moderate pain",
                       "polyethylene glycol 17 g by mouth daily"),
    "acute kidney injury": ("lactated Ringer's solution intravenous at 100 mL per hour",
                            "home nephrotoxic medications held"),
    "fatigue": ("normal saline intravenous at 75 mL per hour",
                "acetaminophen 650 mg by mouth every 6 hours as needed"),
    "nausea and vomiting": ("ondansetron 4 mg intravenous every 8 hours as needed for nausea",
                            "normal saline intravenous at 100 mL per hour"),
}
INPATIENT_COMMON = ("heparin 5,000 units subcutaneous every 8 hours",
                    "senna 8.6 mg by mouth nightly as needed for constipation",
                    "melatonin 3 mg by mouth nightly as needed for sleep")
LINES_TEXT = "Peripheral intravenous catheter, placed in the emergency department, site clean and without redness."
#: Note types that carry the code-built oncologic history after the diagnosis.
ONCOLOGIC_HISTORY_TYPES = ("progress", "ed", "admission", "inpatient_progress")
#: Diagnostic report sections that consultation and progress notes copy forward (section, source section).
REPORT_COPIES = (("Pathology", "pathology", "Diagnosis"), ("Imaging", "imaging", "Impression"))
#: Share of patients whose oncology progress notes also carry the copied pathology diagnosis.
PROGRESS_REPORT_COPY_PROB = 0.5
#: Share of patients whose inpatient progress notes carry the admission's history of present illness, and
#: whose discharge summaries do.
INPATIENT_HPI_COPY_PROB = 0.6
DISCHARGE_HPI_COPY_PROB = 0.9
#: Earlier encounters an emergency department or admission note lists.
RECENT_ENCOUNTERS = 6
IMMUNIZATIONS = ("Immunizations on file: influenza vaccine this season; pneumococcal vaccine; COVID-19 vaccine "
                 "series with boosters; tetanus, diphtheria, and pertussis booster within ten years.")
NURSING_ADMISSION = ("Nursing admission screening completed: skin integrity intact, no pressure injury; isolation "
                     "precautions not required; belongings and eyeglasses with the patient; orientation to the "
                     "room and call light completed.")
ED_DISCHARGE = ("Discharge instructions reviewed with the patient, who verbalized understanding. Follow up with the "
                "treating clinic within two to three days. {instructions}")
IMAGING_PROTOCOL = ("Protocol: departmental oncology protocol. Patient preparation: per departmental protocol. "
                    "Image quality: diagnostic. Report status: final.")
PHONE_TITLES = {"triage": "symptom triage", "refill": "medication refill request", "result": "result notification",
                "scheduling": "scheduling", "financial": "financial or insurance question"}


def _sw_screening(row: pd.Series) -> tuple[str, list[Fact]]:
    """The social-work screening block and the SES facts it states."""

    tier = str(row["insurance_tier"])
    by_name = {item.name: item for item in (*SES_BINARY, *DEFICITS)}
    lines = [f"Insurance: {INSURANCE_TEXT[tier]}."]
    facts = [_copy(insurance_fact(tier), placement="imported")]
    for label, name in (("Transportation", "transport_barrier"), ("Finances", "financial_distress"),
                        ("Care coordination", "outside_fragmented_care")):
        item = by_name[name]
        present = bool(row[name])
        lines.append(f"{label}: {item.present_text if present else item.absent_text}.")
        facts.append(_copy(binary_facts(item, present, "ses"), placement="imported"))
    support = by_name["limited_support"]
    lines.append(f"Living situation: {support.present_text if bool(row['limited_support']) else support.absent_text}.")
    lines += ["Housing: stable housing.", "Food security: no food insecurity reported."]
    return "\n".join(lines), facts


def _sw_resources(row: pd.Series) -> str:
    items = [("the cancer center's patient and family resource guide, which lists support groups, individual "
              "counseling, and wellness programs"),
             "information about the caregiver support program and its monthly meetings"]
    if bool(row["transport_barrier"]):
        items.append("the transportation assistance program, including ride scheduling and parking vouchers")
    if bool(row["financial_distress"]):
        items.append("a referral to financial counseling and information about copay assistance foundations")
    if str(row["insurance_tier"]) == "medicaid_uninsured":
        items.append("help with benefits enrollment and the hospital's financial assistance application")
    items.append("the social work office telephone number and hours, and the after-hours clinic line")
    return "Provided:\n" + "\n".join(f"- {item}" for item in items)


SW_REFERRAL = ("Referral source: the oncology team, as part of routine psychosocial screening for new patients. "
               "The patient agreed to meet with social work. The role of oncology social work and the limits of "
               "confidentiality were explained.")
SW_PLAN = ("Social work remains available to the patient and the oncology team and will follow up as needed. The "
           "patient knows how to reach the social work office.")


# --------------------------------------------------------------------------
# Encounters
# --------------------------------------------------------------------------


def _encounter(event: NoteEvent, refill: str | None) -> dict[str, Any]:
    """Unchecked details of one note's encounter, its title, and its line in later notes' timelines."""

    kind, reason = event.note_type, event.reason
    details: list[str] = []
    title = NOTE_TYPES[kind].capitalize()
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
        title = {"intake": "Oncology nursing intake assessment", "distress screen": "Oncology nursing distress "
                 "screening", "symptom visit": "Oncology nursing visit"}[reason]
        if reason == "intake":
            details.append("Nursing intake at the initial oncology visit")
        elif reason == "distress screen":
            details.append("Distress screening at an oncology follow-up visit")
        else:
            details.append("Nurse visit for a laboratory draw and a symptom check; the patient mentions "
                           f"{event.detail}")
        summary = f"oncology nursing {reason}"
    elif kind == "social_work":
        if reason == "psychosocial assessment":
            title = "Oncology social work psychosocial assessment"
            details.append("Social work psychosocial assessment during an oncology visit")
        else:
            title = "Oncology social work follow-up"
            details.append(f"Social work {reason} by telephone")
        summary = f"social work {reason}"
    elif kind == "telephone":
        title = "Telephone encounter"
        if reason == "triage":
            details.append(f"The patient calls the clinic about {event.detail}")
            summary = f"telephone call about {event.detail}"
        elif reason == "refill":
            details.append(f"The patient requests a refill of {refill}")
            summary = "telephone refill request"
        elif reason == "result":
            what = ("laboratory tests drawn" if event.detail == "labs" else "the imaging study done")
            details.append(f"A nurse calls the patient about the results of {what} on day {event.ref_day}")
            summary = f"telephone call about {'laboratory' if event.detail == 'labs' else 'imaging'} results"
        elif reason == "scheduling":
            details.append({"transportation": "Call about transportation to upcoming appointments",
                            "reschedule": "Call to reschedule an upcoming appointment",
                            "confirmation": "Call to confirm an upcoming appointment",
                            "missed visit": "Call after a missed appointment"}[event.detail])
            summary = "telephone scheduling call"
        else:
            details.append({"copay": "Call about copays and the cost of care",
                            "prior authorization": "Call about an insurance prior authorization for an upcoming test",
                            "coverage question": "Call about insurance coverage questions"}[event.detail])
            summary = "telephone call about insurance or costs"
    elif kind == "portal":
        title = "Patient portal message"
        topic = event.detail
        details.append(f"The patient writes about {topic}" if topic in ("fatigue", "pain", "nausea", "fever",
                                                                       "shortness of breath")
                       else f"The patient sends a {topic}")
        summary = "patient portal message"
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
    elif kind == "interval_imaging":
        title = "Imaging report"
        details.append("Interval imaging during oncology care")
        summary = "imaging report"
    else:
        summary = NOTE_TYPES[kind]
    return {"details": details, "summary": summary, "pre_diagnosis": bool(event.pre_diagnosis), "title": title}


# --------------------------------------------------------------------------
# Plan building
# --------------------------------------------------------------------------

STYLE_ABBREVIATION = ("minimal", "moderate", "heavy")


def _target_words(note_type: str, rng: np.random.Generator) -> int:
    median, lo, hi, _ = NOTE_TARGETS[note_type]
    sigma = (math.log(hi) - math.log(lo)) / 3.29
    return int(round(min(max(median * math.exp(sigma * rng.normal()), lo), hi)))


def _words(text: str) -> int:
    return len(text.split())


def _main_key(event: NoteEvent) -> str:
    if event.note_type == "nursing":
        return f"nursing:{event.reason}"
    if event.note_type == "social_work" and event.reason == "psychosocial assessment":
        return "social_work:psychosocial assessment"
    return event.note_type


def _lab_values(record: PatientRecord, day: int) -> dict[str, float]:
    """Every component drawn on ``day`` (first value of each)."""

    return record.labs_on(day)


#: Earlier lab days a lab table shows beside each result (a flowsheet).
PRIOR_LAB_DAYS = 2


def _prior_labs(record: PatientRecord, day: int) -> list[dict[str, float]]:
    """Results of the ``PRIOR_LAB_DAYS`` most recent earlier lab days, most recent first."""

    days = sorted({int(e["day_from_index"]) for e in record.labs if e["day_from_index"] < day}, reverse=True)
    return [record.labs_on(d) for d in days[:PRIOR_LAB_DAYS]]


def _imported(name: str, text: str) -> Section:
    return Section(name, "imported", words=_words(text), text=text)


def build_plan(world: RecordWorld, i: int, patient_id: str, rng: np.random.Generator) -> NotePlan:
    """The note plan of patient ``i``: one note per note event of the record."""

    context: ContextSpec = world.context
    row: pd.Series = world.table.iloc[i]
    record: PatientRecord = world.patients[i]
    events = record.notes
    male = bool(row["male"])
    sex = "man" if male else "woman"
    background = sample_background(row, rng)
    convention = record.documentation.convention if record.documentation else None
    header_style = "upper" if rng.random() < (convention.upper_probability if convention else 0.5) else "title"
    refills = {k: str(rng.choice(background.medications)) for k, e in enumerate(events)
               if e.note_type == "telephone" and e.reason == "refill" and background.medications}
    notes = [NoteSpec(index=k, day=int(e.day), note_type=e.note_type,
                      style={"abbreviation": str(rng.choice(STYLE_ABBREVIATION)),
                             "words": _target_words(e.note_type, rng)},
                      encounter=_encounter(e, refills.get(k))) for k, e in enumerate(events)]
    if convention:
        for note in notes:
            if note.note_type == "portal":  # Preserve the patient voice.
                continue
            note.style.update(instruction=convention.instruction, rewrite_scale=convention.rewrite_scale)
            note.style["words"] = round(note.style["words"] * convention.length_scale)
            if rng.random() < 0.8:
                note.style["abbreviation"] = convention.abbreviation
    pairs = list(zip(notes, events))
    consult = next(n for n in notes if n.note_type == "consult")
    intake = next((n for n, e in pairs if e.note_type == "nursing" and e.reason == "intake"), consult)
    assessment = next((n for n, e in pairs if e.note_type == "social_work"
                       and e.reason == "psychosocial assessment"), None)
    main_name = {n.index: MAIN_SECTIONS[_main_key(e)][0][0] for n, e in pairs}

    # Static facts placed once (history facts are added to every note that writes the history).
    consult.facts.append(Fact("demographics:age", "causal", "age", f"{int(row['age'])}-year-old",
                              numeric_check(row["age"], 0, AGE_TERMS), section=main_name[consult.index]))
    consult.facts.append(Fact("demographics:sex", "causal", "male", sex,
                              {"type": "pattern", "patterns": list(MALE_PATTERNS if male else FEMALE_PATTERNS)},
                              section=main_name[consult.index]))
    consult.facts.append(Fact("vitals:height", "causal", "height_cm", f"Height {int(row['height_cm'])} cm",
                              numeric_check(row["height_cm"], 0, ("height", "ht", "cm")), placement="imported"))
    consult.facts.append(Fact("history:medication_count", "causal", "medication_count",
                              medication_text(int(row["medication_count"])),
                              numeric_check(row["medication_count"], 0, ("medication", "medications", "meds",
                                                                          "prescription", "prescriptions")),
                              placement="imported"))
    # Weight loss is stated as it stands on the note's day (the weight path), the other deficits as recorded.
    weight_loss_pct = record.weight_loss_pct
    final = next(n for n, e in pairs if e.weight)  # the final oncology note, which states the body weight
    for item in DEFICITS:
        present = (weight_loss_pct_on(weight_loss_pct, intake.day) > WEIGHT_LOSS_THRESHOLD
                   if item.name == "weight_loss" else bool(row[item.name]))
        intake.facts.append(_copy(binary_facts(item, present, "deficit"), section=main_name[intake.index]))
    # Loss that has passed 5% by the final oncology note is stated there too (an absence is the intake's).
    if weight_loss_pct_on(weight_loss_pct, final.day) > WEIGHT_LOSS_THRESHOLD:
        weight_item = next(item for item in DEFICITS if item.name == "weight_loss")
        final.facts.append(_copy(binary_facts(weight_item, True, "weight"), section=main_name[final.index]))
    screening = None
    if assessment is not None:
        screening, ses_facts = _sw_screening(row)
        assessment.facts.extend(ses_facts)
    else:
        intake.facts.append(_copy(insurance_fact(str(row["insurance_tier"])), section=main_name[intake.index]))
        for item in SES_BINARY:
            intake.facts.append(_copy(binary_facts(item, bool(row[item.name]), "ses"),
                                      section=main_name[intake.index]))
    if bool(row["doc_weight_loss_pct"]):
        final.facts.append(_copy(mnar_fact("weight_loss_pct", weight_loss_pct_on(weight_loss_pct, final.day)),
                                 section=main_name[final.index]))
    reports = {n.note_type: n for n in notes if n.note_type in REPORT_NOTE_TYPES}
    for spec in context.features:
        home = reports.get(spec.note_type, consult)
        section = "Diagnosis" if home.note_type == "pathology" else (
            "Findings" if home.note_type == "imaging" else main_name[consult.index])
        home.facts.append(_copy(feature_fact(spec, row[spec.name]), section=section))

    # Labs, ECOG, and weight as the record states them that day; the latest value is causal.
    latest = latest_lab_days(record)
    last_weight_day = record.vitals[-1]["day_from_index"]
    tables: dict[int, bool] = {}
    for note, event in pairs:
        if event.labs:
            table_share = convention.table_probability if convention else IMPORTED_LAB_SHARE
            tables[note.index] = bool(rng.random() < table_share)
            values = record.labs_on(event.day)
            for lab, spec in LABS.items():
                if spec.component in values:
                    value = values[spec.component]
                    kind = "causal" if event.day == latest[lab] else "superseded"
                    note.facts.append(Fact(f"lab:{lab}:{note.index}", kind, lab,
                                           f"{LAB_LABELS[lab]} {fmt(value, spec.decimals)} {spec.unit}",
                                           numeric_check(value, spec.decimals, spec.terms, unit=spec.unit,
                                                         strict=True),
                                           placement="imported" if tables[note.index] else "narrative",
                                           section="" if tables[note.index] else DATA_SECTION[note.note_type]))
        if event.ecog:
            ecog = record.ecog_by_day[event.day]
            kind = "causal" if event.day == record.final_visit else "superseded"
            note.facts.append(Fact(f"ecog:{note.index}", kind, "ecog", f"ECOG performance status {ecog}",
                                   numeric_check(ecog, 0, ECOG_TERMS, strict=True),
                                   section=DATA_SECTION[note.note_type]))
        if event.weight:
            weight = record.vital_on(event.day)["weight_kg"]
            causal = world.generator == "notes_only" or event.day == last_weight_day
            note.facts.append(Fact("vitals:weight", "causal" if causal else "superseded", "weight_kg",
                                   f"Weight {fmt(weight, 1)} kg", numeric_check(weight, 1, ("weight", "wt", "kg")),
                                   placement="imported"))
        if event.note_type == "telephone":
            _telephone_facts(note, event, row, refills.get(note.index))

    # Sections, copy-forward, continuity, and word targets.
    sources: dict[str, int] = {}
    last_in_family: dict[str, tuple[int, int]] = {}
    penicillin = any(drug == "penicillin" for drug, _ in background.allergies)
    carry = convention.carry_pathology if convention else PROGRESS_REPORT_COPY_PROB
    links = _Links(reports={name: (reports[kind].index, source) for name, kind, source in REPORT_COPIES
                            if kind in reports},
                   carry_reports=bool(rng.random() < carry),
                   copy_inpatient_hpi=bool(rng.random() < INPATIENT_HPI_COPY_PROB),
                   copy_discharge_hpi=bool(rng.random() < DISCHARGE_HPI_COPY_PROB),
                   assessment=assessment.index if assessment is not None else None, screening=screening,
                   antibiotic=("aztreonam 2 g intravenous every 8 hours" if penicillin
                               else "cefepime 2 g intravenous every 8 hours"))
    admissions: dict[int, int] = {}
    admitting_ed: dict[int, int] = {}
    for note, event in pairs:
        if event.note_type == "admission":
            admissions[event.day] = note.index
        if event.note_type == "ed" and event.admitted:
            admitting_ed[event.day] = note.index
        links.admitting_ed = admitting_ed.get(event.day) if event.note_type == "admission" else None
        stay = event.day - event.hospital_day + 1 if event.hospital_day else None
        links.admission = admissions.get(stay) if event.note_type in ("inpatient_progress", "discharge") else None
        links.admission_day = stay if links.admission is not None else None
        links.oncologic_history = (oncologic_history_text(events, event.day, context)
                                   if event.note_type in ONCOLOGIC_HISTORY_TYPES else None)
        links.recent = (recent_encounters_text(notes, note.index)
                        if event.note_type in ("ed", "admission", "consult") else "")
        note.sections = _layout(note, event, row, record, background, context, tables.get(note.index, False),
                                links)
        if note.note_type in ("admission", "ed"):
            next(s for s in note.sections if s.name == "History of present illness").value_free = True
        if note.note_type in ("primary_care", "consult", "progress") and rng.random() < 0.5:
            note.sections[0].details = [str(rng.choice(LIFESTYLE_DETAILS))]
        _history(note, event, row, background, sources, notes, rng)
        _resolve_copies(note, notes)
        family = CONTINUITY.get(note.note_type)
        if family is not None:
            name, days = family
            previous = last_in_family.get(name)
            if previous is not None and note.day - previous[1] <= days:
                note.continuity_from = previous[0]
            last_in_family[name] = (note.index, note.day)
        _word_targets(note, event, notes)
    return NotePlan(patient_id=patient_id, cancer=context.cancer, setting=context.setting, notes=notes,
                    demographics=f"{int(row['age'])}-year-old {sex}", header_style=header_style,
                    undocumented=[v for v in UNDOCUMENTED_PATTERNS if not bool(row[f"doc_{v}"])],
                    weight_loss_since=weight_loss_onset_day(weight_loss_pct))


def _telephone_facts(note: NoteSpec, event: NoteEvent, row: pd.Series, refill: str | None) -> None:
    main = "Telephone encounter"
    if event.reason == "refill" and refill:
        drug = refill.split()[0]
        note.facts.append(Fact("refill:medication", "causal", "refill", f"refill of {drug}",
                               {"type": "pattern", "patterns": [rf"(?<![a-z]){re.escape(drug.lower())}(?![a-z])"]},
                               section=main))
    if event.reason == "scheduling" and event.detail == "transportation":
        item = next(s for s in SES_BINARY if s.name == "transport_barrier")
        note.facts.append(_copy(binary_facts(item, True, "ses"), section=main))
    if event.reason == "financial":
        note.facts.append(_copy(insurance_fact(str(row["insurance_tier"])), section=main))
        if event.detail == "copay":
            item = next(s for s in SES_BINARY if s.name == "financial_distress")
            note.facts.append(_copy(binary_facts(item, True, "ses"), section=main))


@dataclass
class _Links:
    """Earlier notes and record text a note's layout draws on."""

    #: Diagnostic report copies (section name -> (note index, source section)).
    reports: dict[str, tuple[int, str]] = field(default_factory=dict)
    carry_reports: bool = False
    #: Code-built oncologic history up to the note (post-diagnosis notes only).
    oncologic_history: str | None = None
    #: The emergency department note that admitted the patient (for an admission note).
    admitting_ed: int | None = None
    #: The current stay's admission note and its day.
    admission: int | None = None
    admission_day: int | None = None
    #: The social work psychosocial assessment note and its screening text.
    assessment: int | None = None
    screening: str | None = None
    antibiotic: str = ""
    #: Code-built list of the most recent earlier encounters.
    recent: str = ""
    copy_inpatient_hpi: bool = False
    copy_discharge_hpi: bool = False


def recent_encounters_text(notes: list[NoteSpec], index: int) -> str:
    """The ``RECENT_ENCOUNTERS`` most recent earlier encounters, one per day and summary."""

    seen: list[str] = []
    for note in reversed(notes[:index]):
        line = f"Day {note.day}: {note.encounter['summary']}"
        if line not in seen and note.day < notes[index].day:
            seen.append(line)
        if len(seen) == RECENT_ENCOUNTERS:
            break
    if not seen:
        return "Recent encounters: none at this institution."
    return "Recent encounters:\n" + "\n".join(f"- {line}" for line in seen)


def _copied(name: str, index: int | None, source: str = "") -> list[Section]:
    if index is None:
        return []
    return [Section(name, "copied", copy_from=index, copy_section=source if source != name else "")]


def oncologic_history_text(events: list[NoteEvent], day: int, context: ContextSpec) -> str | None:
    """Dated list of the oncologic events before ``day`` (diagnostic reports, consultation, imaging, stays)."""

    exam = IMAGING_EXAMS.get(context.key, DEFAULT_EXAM)[0]
    lines = []
    for event in events:
        if event.day >= day:
            break
        if event.note_type == "imaging":
            lines.append(f"Day {event.day}: {exam}, diagnostic imaging.")
        elif event.note_type == "pathology":
            lines.append(f"Day {event.day}: tissue biopsy; pathology diagnostic of {context.cancer}.")
        elif event.note_type == "consult":
            lines.append(f"Day {event.day}: initial oncology consultation.")
        elif event.note_type == "interval_imaging":
            lines.append(f"Day {event.day}: {exam}, interval imaging.")
        elif event.note_type == "admission" and not event.pre_diagnosis:
            lines.append(f"Day {event.day}: hospital admission for {event.reason}.")
    if not any("consultation" in line for line in lines):
        return None
    return "\n".join(f"- {line}" for line in lines)


def inpatient_medications_text(reason: str, antibiotic: str) -> str:
    meds = [m.format(antibiotic=antibiotic) for m in INPATIENT_MEDICATIONS[reason]] + list(INPATIENT_COMMON)
    return "Scheduled and as-needed inpatient medications:\n" + "\n".join(f"- {m}" for m in meds)


def _layout(note: NoteSpec, event: NoteEvent, row: pd.Series, record: PatientRecord, background: Background,
            context: ContextSpec, table: bool, links: _Links) -> list[Section]:
    """The note's sections in order (history sections are placeholders until ``_history``)."""

    kind, reason = event.note_type, event.reason
    pre = event.pre_diagnosis
    vital = record.vital_on(event.day) if event.vitals else None
    main = [Section(name, "narrative") for name, _ in MAIN_SECTIONS[_main_key(event)]]
    history = [Section(name, "copied") for name in HISTORY_LAYOUT.get(kind, ())]
    labs: list[Section] = []
    if event.labs and table:
        labs = [_imported("Laboratory results", lab_table_text(record.labs_on(event.day), bool(row["male"]),
                                                               _prior_labs(record, event.day)))]
    cancer = None if pre else context.cancer

    def vitals(**kwargs: Any) -> list[Section]:
        return [_imported("Vital signs", vitals_text(vital, **kwargs))] if vital is not None else []

    ecog = record.ecog_by_day.get(event.day)
    avoid = disease_terms(context)
    history_list = ([_imported("Oncologic history", links.oncologic_history)]
                    if links.oncologic_history and not pre else [])
    reports: list[Section] = []
    if kind == "consult" or (kind == "progress" and links.carry_reports):
        for name, (index, source) in links.reports.items():
            if kind == "consult" or name == "Pathology":
                reports += _copied(name, index, source)
    if kind in ("primary_care", "consult", "progress"):
        sections = [main[0], *history_list, *reports, *history,
                    _imported("Allergies", allergies_text(background)),
                    _imported("Medications", medications_text(background)),
                    _imported("Review of systems", ros_text(kind, reason, row, avoid)),
                    *vitals(weight=event.weight, height=int(row["height_cm"]) if kind == "consult" else None),
                    _imported("Physical examination", exam_text(kind, reason, row, vital, ecog=ecog, avoid=avoid)),
                    *labs]
        if kind in ("primary_care", "consult"):
            sections.append(_imported("Problem list", problem_list_text(row, background, cancer)))
        if kind == "primary_care":
            sections.append(_imported("Health maintenance", HEALTH_MAINTENANCE))
        if kind == "consult":
            sections += [_imported("Recent encounters", links.recent), _imported("Immunizations", IMMUNIZATIONS)]
        sections += [main[1], _imported("Attestation", ATTESTATION)]
        return sections
    if kind == "nursing":
        sections = [*vitals(), main[0]]
        if reason == "intake":
            sections = [*vitals(), _imported("Allergies", allergies_text(background)),
                        _imported("Medications", medications_text(background, reconciled=True)), main[0],
                        _imported("Screening", "Safety, pain, and nutrition screening completed with the patient. "
                                               "Advance directive status reviewed. Clinic and after-hours "
                                               "telephone numbers provided."),
                        _imported("Education", NURSING_EDUCATION)]
        elif reason == "distress screen":
            sections = [_imported("Screening instrument", "Distress thermometer and problem checklist completed "
                                                          "by the patient in clinic and reviewed with the nurse."),
                        main[0], _imported("Education", NURSING_EDUCATION)]
        else:
            sections = [*vitals(), _imported("Medications", medications_text(background, reconciled=True)), main[0],
                        _imported("Procedure", "Peripheral venipuncture for laboratory studies; tolerated well."),
                        _imported("Education", NURSING_EDUCATION)]
        return sections
    if kind == "social_work":
        if reason == "psychosocial assessment":
            return [_imported("Referral", SW_REFERRAL), main[0], _imported("Screening", links.screening or ""),
                    main[1], _imported("Resources", _sw_resources(row)), _imported("Plan", SW_PLAN),
                    _imported("Time", "Face-to-face time with the patient: about 45 minutes.")]
        return [_imported("Contact", "Telephone follow-up with the patient by the oncology social worker."),
                *_copied("Screening (from the psychosocial assessment)", links.assessment, "Screening"), main[0],
                _imported("Resources", _sw_resources(row)), _imported("Plan", SW_PLAN)]
    if kind == "telephone":
        caller = "Caller: the patient." if reason != "result" else "Call placed by the clinic nurse to the patient."
        return [_imported("Call details", f"Call type: {PHONE_TITLES[reason]}. {caller}"), main[0]]
    if kind == "portal":
        return [_imported("Message details", "Message received through the patient portal."), *main]
    if kind == "ed":
        arrival = "ambulance" if reason in ("shortness of breath", "acute kidney injury") else "private vehicle"
        triage = f"Arrival by {arrival}. Chief complaint: {reason}."
        disposition = ("Admitted to the hospital medicine service." if event.admitted
                       else "Discharged home with return precautions.")
        after = ([_imported("Handoff", "Discussed with the admitting hospitalist, who accepts the patient.")]
                 if event.admitted else
                 [_imported("Discharge instructions",
                            ED_DISCHARGE.format(instructions=DISCHARGE_INSTRUCTIONS[reason]))])
        return [_imported("Triage", triage), _imported("Recent encounters", links.recent), main[0], *history_list,
                *history,
                _imported("Allergies", allergies_text(background)),
                _imported("Medications", medications_text(background)),
                _imported("Review of systems", ros_text(kind, reason, row, avoid)), *vitals(),
                _imported("Physical examination", exam_text(kind, reason, row, vital, avoid=avoid)), *labs,
                _imported("Emergency department interventions", ED_INTERVENTIONS[reason]),
                _imported("Results reviewed", ED_REVIEW), main[1],
                _imported("Problem list", problem_list_text(row, background, cancer)),
                _imported("Disposition", disposition), *after, _imported("Attestation", ATTESTATION)]
    if kind == "admission":
        return [main[0], *_copied("Emergency department history (from the emergency department note)",
                                  links.admitting_ed, "History of present illness"),
                *history_list, _imported("Recent encounters", links.recent), *history,
                _imported("Immunizations", IMMUNIZATIONS), _imported("Allergies", allergies_text(background)),
                _imported("Home medications", medications_text(background)),
                _imported("Review of systems", ros_text(kind, reason, row, avoid)), *vitals(),
                _imported("Physical examination", exam_text(kind, reason, row, vital, avoid=avoid)), *labs,
                _imported("Problem list", problem_list_text(row, background, cancer)),
                _imported("Admission orders", ADMISSION_ORDERS), _imported("Lines and access", LINES_TEXT),
                _imported("Nursing admission screening", NURSING_ADMISSION), main[1],
                _imported("Attestation", ATTESTATION)]
    if kind == "inpatient_progress":
        orders = ("Diet: regular as tolerated. Activity: out of bed as tolerated. Venous thromboembolism "
                  "prophylaxis: subcutaneous heparin. Lines: peripheral intravenous catheter.")
        brief = links.admission if links.copy_inpatient_hpi else None
        return [*_copied("Brief history (from the admission)", brief, "History of present illness"),
                *history_list, main[0], *vitals(),
                _imported("Physical examination", exam_text(kind, reason, row, vital, avoid=avoid)),
                *labs, _imported("Inpatient medications", inpatient_medications_text(reason, links.antibiotic)),
                _imported("Lines and access", LINES_TEXT), _imported("Inpatient orders", orders),
                _imported("Home medications (held or continued per the team)", medications_text(background)),
                _imported("Intake and output", "Oral intake fair. Voiding without difficulty."), main[1],
                _imported("Attestation", ATTESTATION)]
    if kind == "discharge":
        follow = ("Follow up with the primary care clinic within one week." if pre
                  else "Keep the scheduled oncology consultation." if event.day < record.first_oncology
                  else "Follow up in the oncology clinic at the next scheduled visit.")
        admission_labs = (record.labs_on(links.admission_day) if links.admission_day is not None else {})
        pertinent = ([_imported("Admission laboratory results", lab_table_text(admission_labs, bool(row["male"])))]
                     if admission_labs and links.admission_day != event.day else [])
        consults = "Hematology/oncology." if not pre else "None."
        return [_imported("Discharge diagnosis", reason[0].upper() + reason[1:] + "."),
                *_copied("History of present illness", links.admission if links.copy_discharge_hpi else None),
                main[0],
                _imported("Procedures", "None."), _imported("Consultations", consults), *pertinent,
                *[_imported("Discharge laboratory results", s.text) for s in labs],
                _imported("Discharge medications", medications_text(background)),
                _imported("Discharge instructions", DISCHARGE_INSTRUCTIONS[reason] + " " + DISCHARGE_GENERAL),
                _imported("Follow-up", follow), _imported("Code status", "Full code.")]
    if kind == "pathology":
        return [_imported("Clinical history", f"{context.cancer[0].upper()}{context.cancer[1:]} evaluation."),
                _imported("Specimen", PATHOLOGY_SPECIMEN), _imported("Specimen adequacy", PATHOLOGY_ADEQUACY),
                _imported("Gross description", PATHOLOGY_GROSS), main[0],
                _imported("Ancillary studies", PATHOLOGY_ANCILLARY), main[1],
                _imported("Disclaimer", PATHOLOGY_DISCLAIMER)]
    if kind in ("imaging", "interval_imaging"):
        exam, modality = IMAGING_EXAMS.get(context.key, DEFAULT_EXAM)
        comparison = "None available." if kind == "imaging" else "Prior imaging at this institution."
        history_line = (f"{context.cancer[0].upper()}{context.cancer[1:]}."
                        if kind == "imaging" else f"{context.cancer[0].upper()}{context.cancer[1:]}, interval "
                        "evaluation.")
        return [_imported("Examination", exam), _imported("Clinical history", history_line),
                _imported("Technique", TECHNIQUE[modality]), _imported("Protocol", IMAGING_PROTOCOL),
                _imported("Comparison", comparison), main[0],
                _imported("Other findings", IMAGING_OTHER[modality]), main[1],
                _imported("Signature", IMAGING_SIGNATURE)]
    raise ValueError(f"no layout for {kind!r}")


def _history_facts(note: NoteSpec, name: str, row: pd.Series) -> list[Fact]:
    """Facts a written history section states (the consultation also states every absence)."""

    full = note.note_type == "consult"
    out: list[Fact] = []
    if name == "Past medical history":
        for item in COMORBIDITIES:
            present = bool(row[item.name])
            if present or full:
                out.append(_copy(binary_facts(item, present, "comorbidity"), section=name))
        grade = int(row["neuropathy_grade"])
        if grade or full:
            out.append(_copy(_neuropathy_fact(grade), section=name))
    elif name == "Social history":
        for variable in ("pack_years", "alcohol_per_week"):
            if bool(row[f"doc_{variable}"]):
                out.append(_copy(mnar_fact(variable, float(row[variable])), section=name))
    return out


def _history(note: NoteSpec, event: NoteEvent, row: pd.Series, background: Background,
             sources: dict[str, int], notes: list[NoteSpec], rng: np.random.Generator) -> None:
    """Write or copy forward each history section of the note."""

    for section in note.sections:
        if section.source != "copied" or section.copy_from is not None or section.name not in HISTORY_SECTIONS:
            continue
        name = section.name
        rewrite = REWRITE_PROB[note.note_type] * note.style.get("rewrite_scale", 1.0)
        fresh = (name not in sources or rng.random() < rewrite
                 or (note.note_type == "consult" and name in CONSULT_FRESH))
        if not fresh:
            section.copy_from = sources[name]
            source = next(s for s in notes[sources[name]].sections if s.name == name)
            section.words = source.words
            continue
        section.source = "narrative"
        section.value_free = True
        facts = _history_facts(note, name, row)
        existing = {f.fact_id for f in note.facts}
        note.facts.extend(f for f in facts if f.fact_id not in existing)
        if name == "Past medical history":
            section.details = list(background.conditions)
            base, per = HISTORY_WORDS[name]
            section.words = base + per * (len(facts) + len(background.conditions))
        elif name == "Past surgical history":
            section.details = list(background.surgeries) or ["no prior surgeries"]
            section.words = HISTORY_WORDS[name][0]
        elif name == "Family history":
            section.details = list(background.family)
            section.words = HISTORY_WORDS[name][0]
        else:
            section.details = [background.occupation, background.leisure]
            section.words = HISTORY_WORDS[name][0]
        sources[name] = note.index


def _resolve_copies(note: NoteSpec, notes: list[NoteSpec]) -> None:
    """Planned words of each copied section: those of its source section."""

    for section in note.sections:
        if section.source == "copied" and section.copy_from is not None:
            name = section.copy_section or section.name
            source = next(s for s in notes[section.copy_from].sections if s.name == name)
            section.words = source.words


def _word_targets(note: NoteSpec, event: NoteEvent, notes: list[NoteSpec]) -> None:
    """Split the writer's words among the main narrative sections."""

    _, _, _, share = NOTE_TARGETS[note.note_type]
    total = note.style["words"]
    main = MAIN_SECTIONS[_main_key(event)]
    main_names = {name for name, _ in main}
    fixed = sum(s.words for s in note.sections if s.name not in main_names)
    history_words = sum(s.words for s in note.sections if s.source == "narrative" and s.name not in main_names)
    lo, hi = NARRATIVE_BOUNDS
    narrative = min(max(total - fixed + history_words, lo * share * total), hi * share * total)
    free = max(narrative - history_words, MIN_SECTION_WORDS * len(main))
    for section in note.sections:
        if section.name in main_names and section.source == "narrative":
            weight = dict(main)[section.name]
            section.words = max(MIN_SECTION_WORDS, int(round(free * weight)))


def planned_words(plan: NotePlan) -> list[dict[str, Any]]:
    """Planned words of every note (narrative targets, copied sources, imported text)."""

    out = []
    for note in plan.notes:
        narrative = sum(s.words for s in note.sections if s.source == "narrative")
        code = sum(s.words for s in note.sections if s.source != "narrative")
        out.append({"note_type": note.note_type, "words": narrative + code, "narrative": narrative})
    return out
