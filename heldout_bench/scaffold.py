"""Note plans (spec section 5).

``build_plan`` turns one simulated patient into a :class:`NotePlan`: dated
notes (a consult on the first clinic visit, progress or nursing notes on later
visits, and pathology and imaging reports before the first visit when the
context has report features), each holding typed :class:`Fact` objects:

* ``causal``: the current value of every documented variable, placed so the
  latest value of each lab and of ECOG is in the most recent note reporting it;
* ``superseded``: earlier lab and ECOG values in earlier notes;
* ``negation``: explicit absence of each absent comorbidity, deficit, or
  binary disease feature;
* ``distractor``: unrelated details (never checked).

Every non-distractor fact carries a deterministic ``check`` that ``qc.py``
evaluates on the rendered note. Plans are JSON-serializable and are built
before any treatment or outcome exists.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from heldout_bench.contexts import ContextSpec, FeatureSpec
from heldout_bench.world import (
    COMORBIDITIES,
    DEFICITS,
    INSURANCE_PATTERNS,
    INSURANCE_TEXT,
    LABS,
    SES_BINARY,
    BinaryItem,
    World,
)

NOTE_TYPES = {
    "consult": "oncology consultation (history and physical)",
    "progress": "oncology clinic progress note",
    "nursing": "oncology nursing and social work assessment",
    "pathology": "pathology report",
    "imaging": "imaging report",
}
CLINICAL_NOTE_TYPES = ("consult", "progress", "nursing")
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
    "any": (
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
        "reports a good appetite this week",
        "sleeping about seven hours per night",
        "denies chest pain or palpitations",
        "no nausea or vomiting",
        "lungs clear to auscultation bilaterally",
        "abdomen soft and non-tender",
        "no lower extremity edema",
        "skin without rash",
        "mother with osteoarthritis",
        "prefers to be called by a nickname",
        "enjoys listening to classical music",
        "owns a dog",
        "former high school teacher",
        "speaks English and Spanish",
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
STYLE_LENGTH = {"short": (120, 180), "medium": (200, 300), "long": (300, 420)}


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

    @property
    def header(self) -> str:
        return f"[Day {self.day}] {NOTE_TYPES[self.note_type].capitalize()}"


@dataclass
class NotePlan:
    patient_id: str
    cancer: str
    setting: str
    notes: list[NoteSpec]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> "NotePlan":
        notes = []
        for note in record["notes"]:
            facts = [Fact(**f) for f in note["facts"]]
            notes.append(NoteSpec(index=note["index"], day=note["day"], note_type=note["note_type"],
                                  facts=facts, style=note["style"]))
        return cls(patient_id=record["patient_id"], cancer=record["cancer"], setting=record["setting"],
                   notes=notes)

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


def _style(rng: np.random.Generator) -> dict[str, Any]:
    length = str(rng.choice(list(STYLE_LENGTH)))
    lo, hi = STYLE_LENGTH[length]
    return {"abbreviation": str(rng.choice(STYLE_ABBREVIATION)), "format": str(rng.choice(STYLE_FORMAT)),
            "length": length, "words": [lo, hi], "copy_forward": bool(rng.random() < 0.3)}


def _distractors(note_type: str, rng: np.random.Generator) -> list[Fact]:
    pool = list(DISTRACTORS["any"]) if note_type in CLINICAL_NOTE_TYPES else []
    pool += list(DISTRACTORS.get(note_type, ()))
    k = min(len(pool), int(rng.integers(2, 5)))
    picks = rng.choice(len(pool), size=k, replace=False)
    return [Fact(f"distractor:{note_type}:{int(i)}", "distractor", "distractor", pool[int(i)]) for i in picks]


def build_plan(world: World, i: int, patient_id: str, rng: np.random.Generator) -> NotePlan:
    """The note plan of patient ``i`` of a notes-only world."""

    context: ContextSpec = world.context
    row: pd.Series = world.table.iloc[i]
    history = world.histories[i]
    visits: list[int] = history["visits"]

    # Clinical notes on visit days; one middle visit may be a nursing/social-work note.
    types = ["consult"] + ["progress"] * (len(visits) - 1)
    if len(visits) >= 3 and rng.random() < 0.4:
        types[int(rng.integers(1, len(visits) - 1))] = "nursing"
    notes = [NoteSpec(index=-1, day=int(day), note_type=t, style=_style(rng)) for day, t in zip(visits, types)]
    by_visit = {v: notes[v] for v in range(len(visits))}

    report_types = sorted({spec.note_type for spec in context.features} & {"pathology", "imaging"})
    reports: dict[str, NoteSpec] = {}
    first = visits[0]
    if "pathology" in report_types:
        day = first - int(rng.integers(5, 22))
        reports["pathology"] = NoteSpec(index=-1, day=day, note_type="pathology", style=_style(rng))
    if "imaging" in report_types:
        if "pathology" in reports:
            day = int(rng.integers(reports["pathology"].day + 1, first))
        else:
            day = first - int(rng.integers(2, 15))
        reports["imaging"] = NoteSpec(index=-1, day=day, note_type="imaging", style=_style(rng))

    consult = notes[0]
    latest_clinical = notes[-1]
    sex = "man" if bool(row["male"]) else "woman"
    consult.facts.append(Fact("demographics:age", "causal", "age", f"{int(row['age'])}-year-old",
                              numeric_check(row["age"], 0, AGE_TERMS)))
    consult.facts.append(Fact("demographics:sex", "causal", "male", sex,
                              {"type": "pattern", "patterns": list(MALE_PATTERNS if row["male"] else FEMALE_PATTERNS)}))
    consult.facts.append(Fact("vitals:height", "causal", "height_cm", f"Height {int(row['height_cm'])} cm",
                              numeric_check(row["height_cm"], 0, ("height", "ht", "cm"))))
    latest_clinical.facts.append(Fact("vitals:weight", "causal", "weight_kg", f"Weight {fmt(row['weight_kg'], 1)} kg",
                                      numeric_check(row["weight_kg"], 1, ("weight", "wt", "kg"))))

    # Labs and ECOG: the latest measurement is causal, earlier ones superseded.
    for lab, spec in LABS.items():
        series = history["labs"][lab]
        for k, (visit, _day, value) in enumerate(series):
            kind = "causal" if k == len(series) - 1 else "superseded"
            text = f"{LAB_LABELS[lab]} {fmt(value, spec.decimals)} {spec.unit}"
            by_visit[visit].facts.append(Fact(f"lab:{lab}:{k}", kind, lab, text,
                                              numeric_check(value, spec.decimals, spec.terms, unit=spec.unit,
                                                            strict=True)))
    series = history["ecog"]
    for k, (visit, _day, value) in enumerate(series):
        kind = "causal" if k == len(series) - 1 else "superseded"
        by_visit[visit].facts.append(Fact(f"ecog:{k}", kind, "ecog", f"ECOG performance status {int(value)}",
                                          numeric_check(value, 0, ECOG_TERMS, strict=True)))

    for item in COMORBIDITIES:
        consult.facts.append(binary_facts(item, bool(row[item.name]), "comorbidity"))
    grade = int(row["neuropathy_grade"])
    if grade == 0:
        consult.facts.append(Fact("comorbidity:neuropathy", "negation", "neuropathy_grade", "no peripheral neuropathy",
                                  {"type": "negated", "terms": list(NEUROPATHY_TERMS), "patterns": []}))
    else:
        roman = {1: "I", 2: "II", 3: "III"}[grade]
        consult.facts.append(Fact("comorbidity:neuropathy", "causal", "neuropathy_grade",
                                  f"grade {grade} peripheral neuropathy",
                                  {"type": "pattern",
                                   "patterns": [rf"grade\s*(?:{grade}|{roman})\b[^.\n]{{0,40}}neuropath",
                                                rf"neuropath[^.\n]{{0,40}}grade\s*(?:{grade}|{roman})\b"]}))
    consult.facts.append(Fact("history:medication_count", "causal", "medication_count",
                              medication_text(int(row['medication_count'])),
                              numeric_check(row["medication_count"], 0, ("medication", "medications", "meds",
                                                                          "prescription", "prescriptions"))))

    nursing = [n for n in notes if n.note_type == "nursing"]
    clinical = [n for n in notes]
    for item in DEFICITS:
        target = nursing[0] if nursing else clinical[int(rng.integers(len(clinical)))]
        target.facts.append(binary_facts(item, bool(row[item.name]), "deficit"))

    ses_target = nursing[0] if nursing else consult
    ses_target.facts.append(insurance_fact(str(row["insurance_tier"])))
    for item in SES_BINARY:
        ses_target.facts.append(binary_facts(item, bool(row[item.name]), "ses"))

    for name in ("pack_years", "alcohol_per_week", "weight_loss_pct"):
        if bool(row[f"doc_{name}"]):
            target = consult if name != "weight_loss_pct" else clinical[int(rng.integers(len(clinical)))]
            target.facts.append(mnar_fact(name, float(row[name])))

    for spec in context.features:
        target = reports.get(spec.note_type, consult)
        target.facts.append(feature_fact(spec, row[spec.name]))

    all_notes = sorted([*notes, *reports.values()], key=lambda n: n.day)
    for index, note in enumerate(all_notes):
        note.index = index
        note.facts.extend(_distractors(note.note_type, rng))
        if note.style["copy_forward"] and note.note_type == "progress" and index > 0:
            # Copy-forward: restate earlier history (never labs or ECOG) from the consult.
            carried = [f for f in consult.facts if f.fact_id.startswith(("comorbidity:", "history:"))]
            for fact in carried[:4]:
                note.facts.append(Fact(f"carried:{fact.fact_id}", "carried", fact.variable, fact.text))
    return NotePlan(patient_id=patient_id, cancer=context.cancer, setting=context.setting, notes=all_notes)
