"""Note composition: every note is a list of narrative, copied-forward, and imported sections.

Imported sections are built here from the record (lab tables with reference ranges and flags,
vital-sign blocks, problem and medication lists, allergies, review-of-systems and examination
templates, boilerplate). Copied sections repeat a value-free section of the latest earlier note
of the same family verbatim. Narrative sections are left for the writer with a word target and
the facts they must state. Section sizes follow per-type whole-note lengths and LLM shares.

Code-built text (imported and copied sections and header lines) never names the cohort's study
treatment or outcome terms: ``scrub_terms`` removes a matching list item, else its sentence, and
drops a row or boilerplate variant left empty. QC's ``code_study_terms`` check confirms it, and a
hit there is a programming error that stops generation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import vocab
from .contract import LAB_DECIMALS, LAB_RANGES, LAB_UNITS, NOTE_TYPES
from .simulate import SYMPTOMS, PatientSim, Visit, seed_entropy

NARRATIVE, COPIED, IMPORTED = "narrative", "copied", "imported"
KEY_LABS = (
    "hemoglobin", "platelets", "neutrophils_abs", "wbc", "creatinine", "albumin", "bilirubin", "alt", "ast",
    "ldh", "sodium", "potassium", "calcium",
)
LAB_LABELS = {
    "wbc": "WBC", "hemoglobin": "Hemoglobin", "hematocrit": "Hematocrit", "platelets": "Platelets",
    "neutrophils_abs": "Absolute neutrophils", "lymphocytes_abs": "Absolute lymphocytes", "sodium": "Sodium",
    "potassium": "Potassium", "chloride": "Chloride", "co2": "CO2", "bun": "BUN", "creatinine": "Creatinine",
    "glucose": "Glucose", "calcium": "Calcium", "albumin": "Albumin", "bilirubin": "Total bilirubin",
    "ast": "AST", "alt": "ALT", "alp": "Alkaline phosphatase", "ldh": "LDH",
}
LAB_SPOKEN = {
    "wbc": "white blood cell count", "hemoglobin": "hemoglobin", "hematocrit": "hematocrit",
    "platelets": "platelet count", "neutrophils_abs": "absolute neutrophil count",
    "lymphocytes_abs": "absolute lymphocyte count", "sodium": "sodium", "potassium": "potassium",
    "chloride": "chloride", "co2": "bicarbonate", "bun": "BUN", "creatinine": "creatinine",
    "glucose": "glucose", "calcium": "calcium", "albumin": "albumin", "bilirubin": "total bilirubin",
    "ast": "AST", "alt": "ALT", "alp": "alkaline phosphatase", "ldh": "LDH",
}
PANEL_LABELS = {
    "CBC_DIFF": "CBC with differential", "BMP": "Basic metabolic panel", "CMP": "Comprehensive metabolic panel",
    "LDH": "Lactate dehydrogenase",
}
PAIN_SITE = {
    "lung": "chest wall discomfort", "colon": "abdominal pain", "rectum": "pelvic and rectal discomfort",
    "pancreas": "upper abdominal pain radiating to the back", "ovary": "lower abdominal pain",
    "prostate": "low back pain", "skin": "generalized aches", "kidney": "flank pain",
    "esophagus": "pain with swallowing", "liver": "right upper abdominal pain", "thyroid": "neck discomfort",
    "testis": "scrotal discomfort", "breast": "chest discomfort", "cervix": "pelvic pain", "brain": "headaches",
    "bone marrow": "bone pain in the back and ribs",
}
SYMPTOM_WORDS = {
    "fatigue": "fatigue", "nausea": "nausea", "dyspnea": "shortness of breath", "appetite": "decreased appetite",
}
SYMPTOM_TERMS = {
    "fatigue": ("fatigue", "tired", "exhaust", "energy", "weak"),
    "pain": ("pain", "ache", "aching", "discomfort", "hurt", "sore"),
    "nausea": ("nausea", "nauseated", "queasy", "vomit", "sick to"),
    "dyspnea": ("short of breath", "shortness of breath", "breath", "breathing", "winded"),
    "appetite": ("appetite", "eating", "eat ", "hungry", "food"),
    "fever": ("fever", "temperature", "chills", "febrile"),
}
#: Disease features that describe cervical or supraclavicular lymph nodes.
NECK_NODES = re.compile(r"\b(?:supraclavicular|cervical|neck)\b[^.]*\b(?:lymph|nod)|"
                        r"\b(?:lymph|nod)[^.]*\b(?:supraclavicular|cervical|neck)\b", re.IGNORECASE)
SEVERITY = ((0.8, ""), (1.8, "mild"), (2.8, "moderate"), (99, "severe"))
COMPLAINT_TEXT = {
    "fever": "fever and chills", "pain": "worsening pain", "dyspnea": "shortness of breath",
    "nausea": "nausea and vomiting", "weakness": "generalized weakness", "fall": "a fall at home",
    "chest_pain": "chest pain", "dizziness": "dizziness",
}
REASON_LABEL = {
    "symptom_triage": "symptom call", "refill": "medication refill request",
    "result_notification": "result notification", "scheduling": "scheduling",
    "financial": "financial and insurance question", "portal_message": "patient portal message",
}


def words(text: str) -> int:
    return len(text.split())


def terms_regex(terms, case_sensitive=False) -> re.Pattern | None:
    """One regex matching any of ``terms`` as whole words (longest first)."""
    terms = sorted({t for t in terms if t}, key=len, reverse=True)
    if not terms:
        return None
    body = "|".join(re.escape(t) for t in terms)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + body + r")(?![A-Za-z0-9])", 0 if case_sensitive else re.IGNORECASE)


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LIST_SEP = re.compile(r"(,\s+(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)")
_ROW_LABEL = re.compile(r"^(\s*(?:[-*]\s+|\d+\.\s+)?[A-Z][A-Za-z0-9 ,/()-]{0,40}:\s+)(.*)$")


def _drop_list_items(sentence: str, regex: re.Pattern) -> str:
    """``sentence`` without the list items that match ``regex``; empty when the sentence cannot keep them out.

    Items are separated by commas and ``or``/``and``. The first item carries the lead-in ("Denies chest
    pain or palpitations."): when its tail matches, the next item takes its place after the lead-in
    ("Denies palpitations."); otherwise a match there drops the sentence.
    """
    end = len(sentence.rstrip(".!?;"))
    body, stop = sentence[:end], sentence[end:]
    parts = _LIST_SEP.split(body)
    items, seps = parts[0::2], parts[1::2]
    hit = regex.search(items[0])
    if hit and len(items) > 1 and hit.start() > 0 and not items[0][hit.end():].strip():
        items, seps = [items[0][:hit.start()] + items[1], *items[2:]], seps[1:]
        hit = regex.search(items[0])
    if hit:
        return ""
    keep_items, keep_seps = [items[0]], []
    for i in range(1, len(items)):
        if regex.search(items[i]):
            if i == len(items) - 1 and keep_seps:
                keep_seps[-1] = seps[i - 1]  # the removed last item's conjunction moves to the new last item
            continue
        keep_items.append(items[i])
        keep_seps.append(seps[i - 1])
    if len(keep_items) == 2:
        keep_seps = [re.sub(r"^,\s+(?=(?:or|and)\s)", " ", keep_seps[0])]
    out = keep_items[0] + "".join(sep + item for sep, item in zip(keep_seps, keep_items[1:])) + stop
    return "" if regex.search(out) else out


def scrub_terms(text: str, regex: re.Pattern | None) -> str:
    """Code-built ``text`` with every mention of a ``regex`` term removed.

    Per line and sentence: matching list items are removed, else the sentence; a labelled row
    ("Cardiovascular: ...") or line left empty is dropped. Text without a match is returned unchanged.
    """
    if regex is None or not regex.search(text):
        return text
    lines = []
    for line in text.split("\n"):
        if not regex.search(line):
            lines.append(line)
            continue
        label = _ROW_LABEL.match(line)
        prefix, rest = (label.group(1), label.group(2)) if label and not regex.search(label.group(1)) else ("", line)
        if label and regex.search(label.group(1)):
            continue
        sentences = [x if not regex.search(x) else _drop_list_items(x, regex) for x in _SENTENCE_END.split(rest)]
        kept = " ".join(x for x in sentences if x)
        if kept.strip():
            lines.append(prefix + kept)
    return "\n".join(lines)


def fmt_lab(component: str, value: float) -> str:
    return f"{value:.{LAB_DECIMALS[component]}f}"


@dataclass
class Fact:
    """A fact a narrative section is given; checked facts must appear in that section."""

    kind: str  # lab | ecog | weight | weight_loss_pct | home_vital | sentence | term | context
    text: str
    checked: bool = True
    component: str = ""
    value: float | None = None
    terms: tuple = ()


@dataclass
class Section:
    key: str
    title: str
    source: str
    text: str = ""
    target_words: int = 0
    facts: list = field(default_factory=list)
    value_free: bool = False
    copied_from: int = -1
    guidance: str = ""
    voice: str = "clinician"
    weight: float = 0.0
    kind: str = ""  # imported content kind: labs | vitals | ros | exam | meds | history | list | boilerplate

    def block(self, body: str | None = None) -> str:
        body = self.text if body is None else body
        return f"{self.title}:\n{body}".rstrip()


@dataclass
class NotePlan:
    """One planned note: header, sections, word target, and timeline summary."""

    index: int
    day: int
    note_type: str
    subtype: str
    family: str
    title: str
    header: list
    sections: list
    target_words: int
    pre_diagnosis: bool
    author: str
    setting: str
    summary: str
    lab_day: int | None = None
    home_reading_allowed: bool = False

    @property
    def narrative_sections(self) -> list[Section]:
        return [s for s in self.sections if s.source == NARRATIVE]

    def render(self, narratives: dict | None = None) -> str:
        parts = ["\n".join([self.title, *self.header])]
        for s in self.sections:
            body = (narratives or {}).get(s.key, s.text) if s.source == NARRATIVE else s.text
            parts.append(s.block(body))
        return "\n\n".join(parts)

    def code_words(self) -> int:
        return words(self.render({s.key: "" for s in self.narrative_sections}))

    def planned_narrative_words(self) -> int:
        return sum(s.target_words for s in self.narrative_sections)

    def listed(self) -> dict:
        """(kind, component) -> set of values the narrative may state."""
        out: dict = {}
        for s in self.narrative_sections:
            for f in s.facts:
                if f.value is not None and f.kind in ("lab", "ecog", "weight", "weight_loss_pct", "home_vital"):
                    out.setdefault((f.kind, f.component), set()).add(float(f.value))
        return out


def _sev(level: float) -> str:
    for cut, label in SEVERITY:
        if level < cut:
            return label
    return "severe"


class Composer:
    """Builds the note plans of one simulated patient in chronological order."""

    def __init__(self, sim: PatientSim, seed: int, imported_lab_share: float = 0.75):
        self.sim = sim
        self.static = sim.static
        self.cohort = sim.cohort
        self.profile = sim.cohort.profile
        self.rng = np.random.default_rng(np.random.SeedSequence(
            seed_entropy("rich_records_compose", seed, sim.cohort.id, sim.index)))
        self.imported_lab_share = imported_lab_share
        self.style = {fam: int(self.rng.integers(3)) for fam in (
            "primary_care", "oncology", "nursing", "social_work", "phone", "emergency", "inpatient", "diagnostic")}
        self.last: dict = {}
        self.notes: list[NotePlan] = []
        self.pain_site = PAIN_SITE.get(self.profile.organ, "pain")
        self.forbidden = terms_regex(sim.cohort.treatment_terms + sim.cohort.outcome_terms)
        self.features = [(f, sim.features[f.column]) for f in sim.cohort.features]
        #: A present disease feature with palpable neck nodes (the examination's neck row follows it).
        self.neck_nodes = any(state and NECK_NODES.search(f.present) for f, state in self.features)

    # ------------------------------------------------------------------ helpers

    def levels(self, day: int) -> dict:
        idx = day - self.sim.window_start
        return {s: float(self.sim.symptoms[i, idx]) for i, s in enumerate(SYMPTOMS)}

    def symptom_phrase(self, s: str) -> str:
        return self.pain_site if s == "pain" else SYMPTOM_WORDS[s]

    def symptom_facts(self, day: int, limit: int = 3) -> list[Fact]:
        lv = self.levels(day)
        ranked = sorted(lv.items(), key=lambda kv: -kv[1])
        out = []
        for s, level in ranked[:limit]:
            sev = _sev(level)
            if sev:
                out.append(Fact("context", f"{sev} {self.symptom_phrase(s)}", checked=False))
        if day in self.sim.fever_days:
            out.append(Fact("context", "fever on this day", checked=False))
        if not out:
            out.append(Fact("context", "no significant new symptoms", checked=False))
        return out

    def cancer_name(self) -> str:
        return self.cohort.question["cancer"]

    def _safe(self, text: str) -> bool:
        return self.forbidden is None or not self.forbidden.search(text)

    def clean(self, text: str) -> str:
        """Code-built text without the cohort's treatment and outcome terms (``scrub_terms``)."""
        return scrub_terms(text, self.forbidden)

    def _history(self, family: str, key: str, title: str, text: str, kind: str = "history") -> Section | None:
        """An imported section, or a verbatim copy when the family's latest copy has the same text.

        None (the section is left out) when cleaning leaves nothing, as for an allergy list whose only
        reaction is a study term.
        """
        text = self.clean(text)
        if not text.strip():
            return None
        prev = self.last.get((family, key))
        if prev is not None and prev[1] == text:
            return Section(key, title, COPIED, text=text, copied_from=prev[0], value_free=True, kind=kind)
        return Section(key, title, IMPORTED, text=text, value_free=True, kind=kind)

    def _narr(self, key, title, weight, guidance, facts=None, value_free=False, voice="clinician") -> Section:
        return Section(key, title, NARRATIVE, facts=list(facts or []), value_free=value_free, guidance=guidance,
                       voice=voice, weight=weight)

    def _imp(self, key, title, text, kind="boilerplate") -> Section | None:
        """An imported section; None (an unavailable variant) when cleaning leaves nothing."""
        text = self.clean(text)
        return Section(key, title, IMPORTED, text=text, kind=kind) if text.strip() else None

    # ------------------------------------------------------------------ imported content

    def pmh_text(self, day: int, family: str) -> str:
        st = self.static
        lines = []
        if day >= self.sim.diagnosis_day:
            lines.append(f"{self.cancer_name().capitalize()}, diagnosed this year")
        for k, v in st.comorbidities.items():
            if v:
                lines.append(vocab.COMORBIDITIES[k][0][0].upper() + vocab.COMORBIDITIES[k][0][1:])
        for k in st.background:
            label = vocab.BACKGROUND_CONDITIONS[k][0]
            lines.append(label[0].upper() + label[1:])
        if st.neuropathy_grade:
            lines.append(f"Peripheral neuropathy, grade {st.neuropathy_grade}")
        negatives = [vocab.COMORBIDITIES[k][1] for k, v in st.comorbidities.items() if not v]
        if not st.neuropathy_grade:
            negatives.append("no peripheral neuropathy")
        style = self.style[family]
        body = "\n".join(("- " if style != 1 else "") + line for line in lines) or "No chronic medical problems."
        if negatives:
            neg = "; ".join(negatives)
            body += ("\nPertinent negatives: " if style != 2 else "\nDocumented as absent: ") + neg + "."
        return body

    def psh_text(self) -> str:
        if not self.static.surgeries:
            return "No prior surgeries."
        return "\n".join("- " + s[0].upper() + s[1:] for s in self.static.surgeries)

    def fhx_text(self) -> str:
        return "\n".join("- " + s[0].upper() + s[1:] for s in self.static.family_history)

    def shx_text(self, day: int, family: str) -> str:
        st = self.static
        lines = [f"Occupation: {st.occupation}."]
        support = vocab.FRAILTY_DEFICITS["limited_support"]
        lines.append("Living situation: " + (support[0] if st.deficits["limited_support"] else support[1]) + ".")
        if st.documentation["smoking"]:
            if st.smoking == "never":
                lines.append("Tobacco: never smoker.")
            else:
                when = "currently smokes" if st.smoking == "current" else "former smoker, quit in the past"
                if st.documentation["pack_years"]:
                    lines.append(f"Tobacco: {when}; about {_number_words(st.pack_years)} pack-years.")
                else:
                    lines.append(f"Tobacco: {when}.")
        if st.documentation["alcohol"]:
            lines.append("Alcohol: " + {
                "none": "does not drink alcohol.", "social": "drinks alcohol socially.",
                "moderate": "drinks a few alcoholic drinks most weeks.",
                "heavy": "reports heavy daily alcohol use.",
            }[st.alcohol])
        lines.append(f"Insurance: {self.insurance_phrase()}.")
        for key in ("transport_barrier", "financial_distress"):
            present, absent, _ = vocab.BARRIERS[key]
            lines.append(("Patient " + present if st.barriers[key] else "Patient reports " + absent) + ".")
        if day >= self.sim.consult_day and family in ("oncology", "social_work", "inpatient", "nursing"):
            present, absent, _ = vocab.BARRIERS["outside_fragmented_care"]
            lines.append("Care setting: " + (present if st.barriers["outside_fragmented_care"] else absent) + ".")
        return "\n".join(lines)

    def insurance_phrase(self) -> str:
        return {
            "commercial": "commercial insurance through an employer plan", "Medicare": "Medicare",
            "Medicaid": "Medicaid", "uninsured": "uninsured",
        }[self.static.insurance]

    def functional_text(self, day: int, family: str) -> str:
        st = self.static
        keys = ["falls", "adl_help", "cognitive", "incontinence", "slow_gait", "limited_support"]
        if day >= self.sim.consult_day:
            keys.insert(1, "weight_loss")
        lines = []
        for k in keys:
            present, absent, _ = vocab.FRAILTY_DEFICITS[k]
            state = self.sim.weight_loss_on(day) if k == "weight_loss" else st.deficits[k]
            text = present if state else absent
            lines.append(text[0].upper() + text[1:] + ".")
        style = self.style[family]
        return "\n".join(("- " if style == 0 else "") + line for line in lines)

    def allergies_text(self) -> str:
        if not self.static.allergies:
            return "No known drug allergies."
        return "\n".join(f"- {a} ({r})" for a, r in self.static.allergies)

    def meds_text(self, family: str, inpatient: bool = False) -> str:
        st = self.static
        if not st.medications:
            return "No current prescription medications."
        lines = []
        for name, form, sig, _ in st.medications:
            line = f"{name} {form}, {sig}"
            if inpatient:
                line += "; held" if name in ("metformin", "glipizide", "empagliflozin", "meloxicam") else "; continued"
            lines.append(("- " if self.style[family] != 2 else "* ") + line)
        return "\n".join(lines)

    def problem_list(self, day: int) -> str:
        st = self.static
        items = []
        if day >= self.sim.diagnosis_day:
            items.append(self.cancer_name().capitalize())
        items += [vocab.COMORBIDITIES[k][0] for k, v in st.comorbidities.items() if v]
        items += [vocab.BACKGROUND_CONDITIONS[k][0] for k in st.background]
        if st.neuropathy_grade:
            items.append(f"peripheral neuropathy, grade {st.neuropathy_grade}")
        for k, v in st.barriers.items():
            if v and k != "outside_fragmented_care":
                items.append(vocab.BARRIERS[k][0].replace("has ", "").replace("reports ", ""))
        return "\n".join(f"{i + 1}. {it[0].upper() + it[1:]}" for i, it in enumerate(items)) or "None."

    def lab_table(self, day: int, panels: dict) -> str:
        out = []
        for panel in sorted(panels):
            comps = panels[panel]
            if not comps:
                continue
            out.append(PANEL_LABELS[panel] + ":")
            for c, v in comps.items():
                unit, lo, hi = LAB_RANGES[c]
                flag = " H" if v > hi else (" L" if v < lo else "")
                d = LAB_DECIMALS[c]
                out.append(f"  {LAB_LABELS[c]} {fmt_lab(c, v)} {unit} (ref {lo:.{d}f}-{hi:.{d}f}){flag}")
        return "\n".join(out)

    def vitals_text(self, day: int, family: str) -> str:
        v = self.sim.vitals[day]
        st = self.style[family]
        parts = [
            f"BP {v['systolic_mmhg']}/{v['diastolic_mmhg']} mmHg", f"Pulse {v['pulse_bpm']} bpm",
            f"Temp {v['temperature_c']:.1f} C", f"Resp {v['respirations_per_min']}/min",
            f"SpO2 {v['spo2_pct']}% on room air", f"Weight {v['weight_kg']:.1f} kg",
            f"Height {self.static.height_cm} cm",
        ]
        return ("\n".join(parts) if st == 1 else " | ".join(parts))

    def ros_text(self, day: int, full: bool) -> str:
        lv = self.levels(day)
        st = self.static
        fever = day in self.sim.fever_days

        def pos(s: str) -> str:
            sev = _sev(lv[s])
            return f"{sev} {self.symptom_phrase(s)}" if sev else ""

        const = [p for p in (pos("fatigue"), "fevers and chills" if fever else "", pos("appetite")) if p]
        rows = [
            ("Constitutional", "Reports " + ", ".join(const) + "." if const else "Denies fevers, chills, or fatigue."),
            ("Respiratory", f"Reports {pos('dyspnea')}." if pos("dyspnea") else "Denies cough or shortness of breath."),
            ("Gastrointestinal", f"Reports {pos('nausea')}." if pos("nausea")
             else "Denies nausea, vomiting, or diarrhea."),
            ("Pain", f"Reports {pos('pain')}." if pos("pain") else "Denies new pain."),
            ("Neurologic", f"Numbness and tingling in both feet consistent with grade {st.neuropathy_grade} "
                           "peripheral neuropathy." if st.neuropathy_grade else "Denies numbness or tingling."),
        ]
        if full:
            rows += [
                ("Eyes", "Denies vision changes."),
                ("Ears, nose, throat", "Bilateral hearing loss, uses hearing aids." if st.comorbidities["hearing_loss"]
                 else "Denies hearing changes or sore throat."),
                ("Cardiovascular", "Reports ankle swelling at the end of the day." if st.comorbidities["heart_failure"]
                 else "Denies chest pain or palpitations."),
                ("Genitourinary", "Urinary incontinence." if st.deficits["incontinence"] else "Denies dysuria."),
                ("Musculoskeletal", "Two falls in the past six months." if st.deficits["falls"]
                 else "No falls in the past six months."),
                ("Psychiatric", "Family reports mild cognitive impairment." if st.deficits["cognitive"]
                 else "Denies depressed mood; no cognitive impairment."),
                ("Skin", "Denies rash."),
                ("Hematologic", "Denies easy bruising or bleeding."),
            ]
        return "\n".join(f"{name}: {text}" for name, text in rows)

    def exam_text(self, day: int, full: bool) -> str:
        lv = self.levels(day)
        st = self.static
        ill = max(lv.values())
        general = ("Well-appearing, in no acute distress." if ill < 1.5 else
                   "Tired-appearing, in no acute distress." if ill < 2.6 else "Chronically ill-appearing.")
        lungs = ("Scattered expiratory wheezes, no crackles." if st.comorbidities["copd"] and lv["dyspnea"] > 1.5
                 else "Clear to auscultation bilaterally.")
        gait_p, gait_a, _ = vocab.FRAILTY_DEFICITS["slow_gait"]
        rows = [
            ("General", general),
            ("Lungs", lungs),
            ("Cardiovascular", "Regular rate and rhythm, no murmur."),
            ("Abdomen", "Soft, mildly tender, no guarding." if lv["pain"] > 1.8 and self.profile.organ in (
                "colon", "pancreas", "liver", "ovary", "kidney", "rectum") else "Soft, nontender, nondistended."),
            ("Neurologic", "Alert and oriented. " + (
                "Decreased sensation to light touch in both feet. " if st.neuropathy_grade else "Sensation intact. ")
             + (gait_p[0].upper() + gait_p[1:] if st.deficits["slow_gait"] else gait_a[0].upper() + gait_a[1:]) + "."),
        ]
        if full:
            rows += [
                ("HEENT", "Hearing aids in place bilaterally." if st.comorbidities["hearing_loss"]
                 else "Normocephalic, oropharynx clear."),
                ("Neck", "Supple, with palpable lymphadenopathy." if self.neck_nodes else
                 "Supple, no lymphadenopathy."),
                ("Extremities", "Trace bilateral ankle edema." if st.comorbidities["heart_failure"]
                 else "No edema."),
                ("Skin", "Warm and dry, no rash."),
                ("Psychiatric", "Pleasant; family reports mild cognitive impairment." if st.deficits["cognitive"]
                 else "Normal mood and affect."),
            ]
        return "\n".join(f"{name}: {text}" for name, text in rows)

    # ------------------------------------------------------------------ labs and facts

    def route_labs(self, day: int, narrative_allowed: bool = True) -> tuple[dict, list[Fact]]:
        panels = self.sim.labs.get(day, {})
        imported: dict = {}
        facts: list[Fact] = []
        for panel in sorted(panels):
            imported[panel] = {}
            for c, v in panels[panel].items():
                to_narrative = (narrative_allowed and c in KEY_LABS
                                and self.rng.random() >= self.imported_lab_share)
                if to_narrative and not any(f.component == c for f in facts):
                    facts.append(lab_fact(c, v))
                else:
                    imported[panel][c] = v
        return imported, facts

    def feature_sentences(self, categories) -> list[str]:
        return [f.present if state else f.absent for f, state in self.features if f.category in categories]

    def ecog(self, day: int) -> int:
        sim = self.sim
        lv = self.levels(day)
        idx = day - self.sim.window_start
        act = float(np.clip(_activity_at(sim, idx), 0, 4))
        z = (0.35 + 0.55 * sim.latent.frailty + 0.45 * (act - 1) + 0.25 * max(lv["fatigue"] - 1, 0)
             + 0.15 * (self.static.age - 65) / 10 + self.rng.normal(0, 0.3))
        return int(np.clip(round(z), 0, 4))

    # ------------------------------------------------------------------ assembly

    def assemble(self, visit: Visit, note_type: str, subtype: str, title: str, header: list, slots: list,
                 author: str, setting: str, summary: str, scale: float = 1.0, **extra) -> NotePlan:
        """Choose section variants toward the type's word target and split the narrative target."""
        target = NOTE_TYPES[note_type]
        header = [line for line in (self.clean(h) for h in header) if line.strip()]
        sigma = 0.55 * min(math.log(target.max_words / target.median_words),
                           math.log(target.median_words / target.min_words)) / 1.2816
        total = float(np.clip(target.median_words * scale * math.exp(self.rng.normal(0, sigma)),
                              target.min_words * 1.05, target.max_words * 0.95))
        narrative_total = int(round(target.llm_share * total * self.rng.uniform(0.95, 1.05)))
        code_budget = total - narrative_total
        chosen: list = []
        for slot in slots:
            chosen.append(slot[0] if isinstance(slot, list) else slot)
        plan = NotePlan(index=len(self.notes), day=visit.day, note_type=note_type, subtype=subtype,
                        family=target.family, title=title, header=header,
                        sections=[s for s in chosen if s is not None], target_words=0,
                        pre_diagnosis=visit.day < self.sim.diagnosis_day, author=author, setting=setting,
                        summary=summary, **extra)
        current = plan.code_words()
        for i, slot in enumerate(slots):
            if not isinstance(slot, list) or len(slot) < 2:
                continue
            base = 0 if chosen[i] is None else words(chosen[i].block())
            best = chosen[i]
            for variant in slot[1:]:
                if variant is None:
                    continue
                delta = words(variant.block()) - base
                if current + delta <= code_budget * 1.02:
                    best = variant
            if best is not chosen[i]:
                current += (words(best.block()) if best is not None else 0) - base
                chosen[i] = best
        plan.sections = [s for s in chosen if s is not None]
        for s in plan.sections:
            if s.source != NARRATIVE and s.value_free:
                self.last[(plan.family, s.key)] = (plan.index, s.text)
        narr = plan.narrative_sections
        total_weight = sum(s.weight for s in narr) or 1.0
        floor = 8 if note_type != "phone_portal" else 6
        for s in narr:
            s.target_words = max(floor, int(round(narrative_total * s.weight / total_weight)))
        plan.target_words = plan.code_words() + plan.planned_narrative_words()
        return plan

    # ------------------------------------------------------------------ per-type builders

    def build(self) -> list[NotePlan]:
        builders = {
            "primary_care": self.primary_care, "imaging": self.imaging, "pathology": self.pathology,
            "oncology_consult": self.consult, "oncology_progress": self.progress, "nursing": self.nursing,
            "social_work": self.social_work, "phone": self.phone, "emergency": self.emergency,
            "admission": self.admission, "inpatient_day": self.inpatient_day, "discharge": self.discharge,
        }
        for visit in self.sim.visits:
            builder = builders.get(visit.kind)
            if builder is None:
                continue
            plan = builder(visit)
            self.notes.append(plan)
        return self.notes

    def _fillers(self, family: str, kinds: tuple) -> list:
        """Optional boilerplate slots: [None, short, long] variants."""
        out = []
        for kind in kinds:
            texts = BOILERPLATE[kind]
            variants = [None] + [self._imp(kind, texts[0], t) for t in texts[1:]]
            out.append(variants)
        return out

    def primary_care(self, v: Visit) -> NotePlan:
        fam = "primary_care"
        imported, lab_facts = self.route_labs(v.day)
        sym = self.symptom_facts(v.day)
        ordering = v.subtype == "orders_workup"
        assessment_facts = list(lab_facts)
        chronic = [vocab.COMORBIDITIES[k][0] for k, x in self.static.comorbidities.items() if x]
        chronic += [vocab.BACKGROUND_CONDITIONS[k][0] for k in self.static.background]
        if chronic:
            assessment_facts.append(Fact("context", "chronic conditions to address: " + ", ".join(chronic[:4]),
                                         checked=False))
        if ordering:
            order = (f"orders {self.profile.workup[0]} to evaluate the symptoms" if self.profile.workup else
                     f"refers for {self.profile.biopsy[0]} of the abnormal {self.profile.organ} lesion")
            assessment_facts.append(Fact("context", order, checked=False))
        slots = [
            self._narr("concern", "Reason for visit", 0.08, "One or two sentences on why the patient came in.",
                       sym[:1], value_free=True),
            self._narr("hpi", "History of present illness", 0.52,
                       "The patient's account of current symptoms and recent course.", sym),
            self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam)),
            self._history(fam, "psh", "Past surgical history", self.psh_text()),
            [None, self._history(fam, "fhx", "Family history", self.fhx_text())],
            self._history(fam, "shx", "Social history", self.shx_text(v.day, fam)),
            [None, self._history(fam, "functional", "Functional status", self.functional_text(v.day, fam))],
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Current outpatient medications", self.meds_text(fam), "meds"),
            [self._imp("ros", "Review of systems", self.ros_text(v.day, False), "ros"),
             self._imp("ros", "Review of systems", self.ros_text(v.day, True), "ros")],
            self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
            [self._imp("exam", "Physical examination", self.exam_text(v.day, False), "exam"),
             self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam")],
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Results", self.lab_table(v.day, imported), "labs"))
        slots.append(self._narr("assessment", "Assessment and plan", 0.40,
                                "Problem-oriented assessment and plan for today's concerns and chronic conditions.",
                                assessment_facts))
        slots += self._fillers(fam, ("maintenance", "education", "pc_attestation"))
        concern = sym[0].text if sym else "follow-up"
        return self.assemble(v, "primary_care", v.subtype, "PRIMARY CARE OFFICE VISIT",
                             ["Internal medicine clinic, established patient", "Author: primary care physician"],
                             slots, "primary care physician", "outpatient clinic",
                             f"primary care visit ({concern})" + (("; workup imaging ordered" if self.profile.workup
                                                                   else "; biopsy referral") if ordering else ""))

    def imaging(self, v: Visit) -> NotePlan:
        """Workup (before the tissue diagnosis, naming none), staging (documents the imaging features), or
        interval imaging."""
        fam = "diagnostic"
        diagnostic = v.subtype == "staging"
        modality = {"workup": self.profile.workup, "staging": self.profile.staging}.get(
            v.subtype, self.profile.interval_imaging)[0]
        sentences = self.feature_sentences(("imaging",))
        findings = []
        impression = "summarize; do not recommend treatment"
        if v.subtype == "workup":
            findings = [Fact("context", f"describe an abnormality of the {self.profile.organ} that needs further "
                                        "evaluation, without naming a diagnosis or adding measurements",
                             checked=False)]
            impression = "summarize; recommend tissue sampling; name no diagnosis"
            indication = "Evaluation of persistent symptoms reported by the primary care physician."
        elif diagnostic:
            findings = [Fact("sentence", s) for s in sentences]
            findings.append(Fact("context", f"describe the primary abnormality of the {self.profile.organ} "
                                            "without adding measurements", checked=False))
            findings.append(Fact("context", f"known {self.cancer_name()}; staging study", checked=False))
            indication = f"Known {self.cancer_name()}, staging."
        else:
            findings = [Fact("context", s, checked=False) for s in sentences]
            findings.append(Fact("context", "comparison with the prior study; describe interval appearance "
                                            "in words without measurements", checked=False))
            indication = f"Known {self.cancer_name()}, interval assessment."
        prior = [n for n in self.notes if n.note_type == "diagnostic_report" and n.subtype.startswith("imaging")]
        comparison = "Prior study from this record available for comparison." if prior else "None available."
        slots = [
            self._imp("indication", "Clinical indication", indication),
            [self._imp("technique", "Technique", BOILERPLATE["technique"][1]),
             self._imp("technique", "Technique", BOILERPLATE["technique"][2])],
            self._imp("comparison", "Comparison", comparison),
            self._narr("findings", "Findings", 0.7,
                       "Radiology findings, region by region in this order, a sentence or two each: "
                       + "; ".join(imaging_regions(modality))
                       + ". Describe every region; a region without a listed finding is described in words as "
                         "normal or unremarkable. Add no other abnormality and no measurements.", findings),
            self._narr("impression", "Impression", 0.3, "Numbered impression summarizing the key findings, "
                       "then a line on comparison with prior imaging.",
                       [Fact("context", impression, checked=False)]),
        ]
        slots += self._fillers(fam, ("radiology_dose", "radiology_communication", "radiology_attestation"))
        return self.assemble(v, "diagnostic_report", "imaging_" + v.subtype, f"RADIOLOGY REPORT: {modality.upper()}",
                             [f"Examination: {modality}"], slots, "radiologist", "radiology",
                             f"{modality} report ({v.subtype} study)"
                             + ("; documented: " + " ".join(sentences) if diagnostic and sentences else ""))

    def pathology(self, v: Visit) -> NotePlan:
        procedure, _cpt, specimen = self.profile.biopsy
        sentences = self.feature_sentences(("pathology",))
        micro = [Fact("sentence", s) for s in sentences]
        diag = self.profile.diagnosis_line
        slots = [
            self._imp("specimen", "Specimen", f"{specimen[0].upper() + specimen[1:]} ({procedure})."),
            self._imp("clinical", "Clinical information", "Abnormality identified on recent evaluation; "
                                                          "tissue diagnosis requested."),
            self._narr("gross", "Gross description", 0.25, "Gross description: how the specimen was received "
                       "(container labelled with the patient's name and the site, fixative), the number of tissue "
                       "fragments or cores in words, their color and consistency, and how they were submitted for "
                       "processing; no measurements.", [Fact("context", f"specimen: {specimen}", checked=False)]),
            self._narr("microscopic", "Microscopic description", 0.45, "Microscopic description: architecture, "
                       "cytologic features, mitotic activity and necrosis in words, the background non-neoplastic "
                       "tissue, and adequacy for diagnosis; report no stain or biomarker result beyond the listed "
                       "findings.", micro),
            self._narr("final_diagnosis", "Final diagnosis", 0.30, "Final diagnosis line, then a comment on the "
                       "morphologic basis of the diagnosis and its correlation with the clinical and imaging "
                       "findings.", [Fact("term", f"state the diagnosis as: {diag}", terms=(diag,))]),
        ]
        slots += self._fillers("diagnostic", ("pathology_processing", "pathology_adequacy", "pathology_disclaimer"))
        return self.assemble(v, "diagnostic_report", "pathology", "SURGICAL PATHOLOGY REPORT",
                             [f"Procedure: {procedure}"], slots, "pathologist", "pathology",
                             f"pathology report ({procedure}): {diag}"
                             + ("; documented: " + " ".join(sentences) if sentences else ""))

    def onc_history_text(self) -> str:
        p = self.profile
        lines = [f"Initial imaging: {p.workup[0]}."] if p.workup else []
        lines += [
            f"Tissue diagnosis: {p.biopsy[0]}, showing {p.diagnosis_line}.",
            f"Staging imaging: {p.staging[0]}.",
        ]
        sentences = self.feature_sentences(("pathology", "imaging", "consultation"))
        if sentences:
            lines.append("Documented findings: " + " ".join(sentences))
        return "\n".join(lines)

    def consult(self, v: Visit) -> NotePlan:
        fam = "oncology"
        imported, lab_facts = self.route_labs(v.day)
        st = self.static
        hpi_facts = [Fact("sentence", s) for s in self.feature_sentences(("consultation",))]
        hpi_facts += self.symptom_facts(v.day)
        hpi_facts.append(Fact("context", f"referred after the diagnosis of {self.cancer_name()} "
                                         f"({self.profile.diagnosis_line})", checked=False))
        pct = round(self.sim.weight_loss_pct(v.day))
        if st.documentation["weight_loss_pct"] and pct >= 2:
            hpi_facts.append(Fact("weight_loss_pct", f"weight loss of about {pct}% over six months",
                                  component="weight_loss_pct", value=float(pct)))
        ecog = self.ecog(v.day)
        assess = [Fact("ecog", f"ECOG performance status {ecog}", component="ecog", value=float(ecog)), *lab_facts]
        if self.rng.random() < 0.5:
            w = self.sim.vitals[v.day]["weight_kg"]
            assess.append(Fact("weight", f"weight {w:.1f} kg", component="weight", value=float(w)))
        outside = st.barriers["outside_fragmented_care"]
        discussion = [Fact("context", "the diagnosis and the general goals of care were discussed; no specific "
                                      "treatment is named", checked=False)]
        if outside:
            discussion.append(Fact("context", "some records are at an outside hospital and are incomplete",
                                   checked=False))
        slots = [
            self._narr("referral", "Reason for consultation", 0.06, "One sentence stating the referral.",
                       value_free=True),
            self._narr("hpi", "History of present illness", 0.44, "The oncologic presentation and symptoms.",
                       hpi_facts),
            self._history(fam, "onc_history", "Oncologic history", self.onc_history_text()),
            self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam)),
            [None, self._history(fam, "psh", "Past surgical history", self.psh_text())],
            [None, self._history(fam, "fhx", "Family history", self.fhx_text())],
            self._history(fam, "shx", "Social history", self.shx_text(v.day, fam)),
            self._history(fam, "functional", "Functional and geriatric screen", self.functional_text(v.day, fam)),
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Medications", self.meds_text(fam), "meds"),
            [self._imp("ros", "Review of systems", self.ros_text(v.day, False), "ros"),
             self._imp("ros", "Review of systems", self.ros_text(v.day, True), "ros")],
            self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
            [self._imp("exam", "Physical examination", self.exam_text(v.day, False), "exam"),
             self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam")],
            self._imp("problems", "Problem list", self.problem_list(v.day), "list"),
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results", self.lab_table(v.day, imported), "labs"))
        slots += [
            self._narr("assessment", "Assessment", 0.34, "Oncologic assessment of the patient today.", assess),
            self._narr("discussion", "Discussion", 0.16, "Summary of the conversation with the patient and "
                       "family about the diagnosis and what comes next, with no treatment named.", discussion,
                       value_free=True),
        ]
        slots += self._fillers(fam, ("records_reviewed", "acp", "onc_attestation", "visit_time"))
        return self.assemble(v, "oncology_consult", "", "MEDICAL ONCOLOGY CONSULTATION",
                             ["Outpatient oncology clinic, new patient", "Author: medical oncologist"],
                             slots, "medical oncologist", "outpatient oncology clinic", "oncology consultation")

    def progress(self, v: Visit) -> NotePlan:
        fam = "oncology"
        imported, lab_facts = self.route_labs(v.day)
        interval = self.symptom_facts(v.day)
        recent = [n for n in self.notes if n.day > self._last_day("oncology") and n.note_type in (
            "emergency", "admission_hp", "phone_portal")]
        if any(n.note_type == "admission_hp" for n in recent):
            interval.append(Fact("context", "hospitalized since the last clinic visit", checked=False))
        elif any(n.note_type == "emergency" for n in recent):
            interval.append(Fact("context", "seen in the emergency department since the last clinic visit",
                                 checked=False))
        ecog = self.ecog(v.day)
        assess = [Fact("ecog", f"ECOG performance status {ecog}", component="ecog", value=float(ecog)), *lab_facts]
        if self.rng.random() < 0.5:
            w = self.sim.vitals[v.day]["weight_kg"]
            interval.append(Fact("weight", f"weight {w:.1f} kg", component="weight", value=float(w)))
        slots = [
            self._narr("interval", "Interval history", 0.55, "Symptoms and events since the last oncology visit.",
                       interval),
            self._history(fam, "onc_history", "Oncologic history", self.onc_history_text()),
            [None, self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam))],
            [None, self._history(fam, "shx", "Social history", self.shx_text(v.day, fam))],
            [None, self._history(fam, "functional", "Functional and geriatric screen",
                                 self.functional_text(v.day, fam))],
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Medications", self.meds_text(fam), "meds"),
            [self._imp("ros", "Review of systems", self.ros_text(v.day, False), "ros"),
             self._imp("ros", "Review of systems", self.ros_text(v.day, True), "ros")],
            self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
            [self._imp("exam", "Physical examination", self.exam_text(v.day, False), "exam"),
             self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam")],
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results", self.lab_table(v.day, imported), "labs"))
        slots.append(self._narr("assessment", "Assessment and plan", 0.45,
                                "Assessment of today's status, without naming any cancer treatment.", assess))
        slots += self._fillers(fam, ("onc_attestation", "acp", "visit_time"))
        return self.assemble(v, "oncology_progress", "", "ONCOLOGY CLINIC PROGRESS NOTE",
                             ["Outpatient oncology clinic, return visit", "Author: medical oncologist"],
                             slots, "medical oncologist", "outpatient oncology clinic", "oncology clinic visit")

    def _last_day(self, family: str) -> int:
        days = [n.day for n in self.notes if n.family == family]
        return max(days) if days else -10_000

    def nursing(self, v: Visit) -> NotePlan:
        fam = "nursing"
        sym = self.symptom_facts(v.day)
        st = self.static
        if v.subtype == "intake":
            slots = [
                self._narr("nursing_assessment", "Nursing assessment", 0.6,
                           "Intake assessment: understanding of the visit, symptoms, home situation, and needs.",
                           sym + [Fact("context", "living situation: " + (
                               vocab.FRAILTY_DEFICITS["limited_support"][0] if st.deficits["limited_support"]
                               else vocab.FRAILTY_DEFICITS["limited_support"][1]), checked=False)]),
                self._history(fam, "allergies", "Allergies", self.allergies_text()),
                self._imp("meds", "Medication reconciliation", self.meds_text(fam), "meds"),
                [None, self._history(fam, "functional", "Functional screen", self.functional_text(v.day, fam))],
                self._narr("education", "Education", 0.4, "Education given and the patient's response.",
                           [Fact("context", "how to reach the clinic after hours", checked=False)], value_free=True),
            ]
            slots += self._fillers(fam, ("fall_risk", "nursing_learning", "nursing_attestation"))
            title, summary = "ONCOLOGY NURSING INTAKE", "oncology nursing intake"
        elif v.subtype == "distress_screen":
            concerns = []
            if st.barriers["financial_distress"]:
                concerns.append("financial worries")
            if st.barriers["transport_barrier"]:
                concerns.append("getting to appointments")
            if st.deficits["limited_support"]:
                concerns.append("limited help at home")
            concerns += [self.symptom_phrase(s) for s, lv in self.levels(v.day).items() if lv > 1.8][:2]
            checklist = "\n".join(f"[{'x' if any(k in c for c in concerns) else ' '}] {label}" for k, label in (
                ("financial", "Financial concerns"), ("appointments", "Transportation"),
                ("help", "Help at home"), ("fatigue", "Fatigue"), ("pain", "Pain"), ("breath", "Breathing"),
                ("nausea", "Nausea"), ("appetite", "Appetite")))
            slots = [
                self._imp("screen", "Distress screening checklist", checklist, "list"),
                self._narr("nursing_assessment", "Nursing assessment", 0.55,
                           "Review of the screen with the patient: main concerns and coping.",
                           [Fact("context", "concerns: " + (", ".join(concerns) or "none reported"),
                                 checked=False)], value_free=True),
                self._narr("nursing_plan", "Plan", 0.45, "Nursing follow-up and referrals offered.",
                           [Fact("context", "offer social work referral" if concerns else "routine follow-up",
                                 checked=False)], value_free=True),
            ]
            slots += self._fillers(fam, ("nursing_learning", "nursing_attestation"))
            title, summary = "DISTRESS SCREENING", "nursing distress screening"
        else:
            imported, lab_facts = self.route_labs(v.day)
            slots = [
                self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
                self._narr("nursing_assessment", "Nursing assessment", 0.6, "Symptom assessment at this nurse visit.",
                           sym + lab_facts),
            ]
            if any(imported.values()):
                slots.append(self._imp("results", "Results", self.lab_table(v.day, imported), "labs"))
            slots.append(self._narr("nursing_plan", "Interventions and follow-up", 0.4,
                                    "Nursing interventions, teaching, and follow-up.",
                                    [Fact("context", "call the clinic if symptoms worsen", checked=False)],
                                    value_free=True))
            slots += self._fillers(fam, ("nursing_triage_protocol", "nursing_attestation"))
            title, summary = "NURSE VISIT: SYMPTOM ASSESSMENT", "oncology nurse symptom visit"
        return self.assemble(v, "nursing", v.subtype, title, ["Author: oncology nurse"], slots,
                             "oncology nurse", "outpatient oncology clinic", summary)

    def barrier_facts(self) -> list[Fact]:
        st = self.static
        out = []
        for key in ("transport_barrier", "financial_distress", "outside_fragmented_care"):
            present, absent, _ = vocab.BARRIERS[key]
            out.append(Fact("context", "the patient " + (present if st.barriers[key] else absent), checked=False))
        support = vocab.FRAILTY_DEFICITS["limited_support"]
        out.append(Fact("context", "the patient " + (support[0] if st.deficits["limited_support"] else support[1]),
                        checked=False))
        return out

    def social_work(self, v: Visit) -> NotePlan:
        fam = "social_work"
        st = self.static
        insurance = Fact("term", f"insurance: {self.insurance_label()}", terms=vocab.INSURANCE_MENTIONS[st.insurance])
        screen = "\n".join(
            f"{label}: {'positive' if st.barriers[k] else 'negative'}" for k, label in (
                ("transport_barrier", "Transportation"), ("financial_distress", "Financial strain"),
                ("outside_fragmented_care", "Care outside this health system"))
        ) + f"\nLiving alone: {'yes' if st.deficits['limited_support'] else 'no'}"
        if v.subtype == "psychosocial_assessment":
            slots = [
                self._narr("psychosocial", "Psychosocial assessment", 0.62,
                           "Psychosocial history: household members and caregivers, daily routine, coping and emotional "
                           "response to the illness, communication and decision-making preferences, practical needs "
                           "(transportation, finances, work, insurance), and the patient's goals for support. "
                           "Add no medical diagnosis.",
                           self.barrier_facts() + [insurance,
                                                   Fact("context", f"occupation: {st.occupation}", checked=False)],
                           value_free=True),
                self._imp("coverage", "Coverage", f"Insurance: {self.insurance_phrase()}."),
                self._history(fam, "screen", "Social needs screen", screen, kind="list"),
                self._narr("sw_plan", "Interventions and plan", 0.38, "Social work interventions today, the resources "
                           "offered and the patient's response, and the follow-up plan.",
                           [Fact("context", "resources matched to the needs identified", checked=False)],
                           value_free=True),
            ]
            title = "SOCIAL WORK PSYCHOSOCIAL ASSESSMENT"
        elif v.subtype == "barrier_followup":
            slots = [
                self._narr("followup", "Follow-up", 0.65, "Follow-up on previously identified barriers: what was "
                           "tried since the last contact, the patient's current situation for each barrier, and the "
                           "needs that remain. Add no medical diagnosis.",
                           self.barrier_facts(), value_free=True),
                self._history(fam, "screen", "Social needs screen", screen, kind="list"),
                self._narr("sw_plan", "Plan", 0.35, "Next steps: who will act on each remaining need, and when the "
                           "next contact is.", value_free=True),
            ]
            title = "SOCIAL WORK FOLLOW-UP"
        else:
            slots = [
                self._narr("referral_note", "Referral", 0.62, "Resource referral made today: the need, the program or "
                           "resource, how the patient will access it, and eligibility considerations. Add no medical "
                           "diagnosis.",
                           self.barrier_facts()[:2] + [insurance], value_free=True),
                self._imp("resources", "Resources provided", BOILERPLATE["resources"][1]),
                self._narr("sw_plan", "Plan", 0.38, "Follow-up plan: confirming the referral was received, the "
                           "patient's next steps, and when the next contact is.", value_free=True),
            ]
            title = "SOCIAL WORK RESOURCE REFERRAL"
        slots += self._fillers(fam, ("sw_distress_review", "sw_advance_directive", "sw_benefits", "sw_attestation"))
        return self.assemble(v, "social_work", v.subtype, title, ["Author: oncology social worker"], slots,
                             "oncology social worker", "outpatient oncology clinic",
                             "social work " + v.subtype.replace("_", " "))

    def insurance_label(self) -> str:
        return {"commercial": "commercial insurance", "Medicare": "Medicare", "Medicaid": "Medicaid",
                "uninsured": "uninsured"}[self.static.insurance]

    def phone(self, v: Visit) -> NotePlan:
        reason = v.subtype
        lab_day = None
        reading = False
        scale = {"symptom_triage": 1.2, "refill": 0.72, "result_notification": 0.95, "scheduling": 0.8,
                 "financial": 1.05, "portal_message": 1.25}[reason]
        if reason == "portal_message":
            topic = v.detail.get("topic", "question")
            sym = v.detail.get("symptom", "fatigue")
            facts = [Fact("context", {
                "symptom": f"the patient writes about {self.symptom_phrase(sym)}",
                "question": "the patient asks a question about an upcoming visit",
                "appointment": "the patient asks to move an appointment",
                "form": "the patient asks for a work or disability form",
            }[topic], checked=False)]
            slots = [
                self._narr("message", "Message from patient", 0.65, "The patient's own message.", facts,
                           value_free=True, voice="patient"),
                self._narr("reply", "Staff reply", 0.35, "Brief reply from the clinic nurse.", value_free=True),
            ]
            title, header = "PATIENT PORTAL MESSAGE", ["Sent through the patient portal"]
        else:
            header = [f"Reason: {REASON_LABEL[reason]}"]
            title = "TELEPHONE ENCOUNTER"
            facts: list[Fact] = []
            disposition = None
            if reason == "symptom_triage":
                s = v.detail.get("symptom", "fatigue")
                phrase = "fever" if s == "fever" else self.symptom_phrase(s)
                facts.append(Fact("term", f"the call is about {phrase}", terms=SYMPTOM_TERMS[s]))
                facts.append(Fact("context", f"severity: {_sev(v.detail.get('severity', 1.5)) or 'mild'}",
                                  checked=False))
                if s == "fever":
                    temp = round(float(self.rng.uniform(38.1, 39.2)), 1)
                    facts.append(Fact("home_vital", f"home temperature reading {temp:.1f} C",
                                      component="temperature_c", value=temp))
                    reading = True
                disposition = self._narr("disposition", "Disposition", 0.3,
                                         "Advice given and when to seek emergency care.", value_free=True)
            elif reason == "refill":
                name = self.static.medications[v.detail["medication"]][0]
                facts.append(Fact("term", f"refill of {name}", terms=(name,)))
                facts.append(Fact("term", "say that this is a refill request", terms=("refill",)))
            elif reason == "result_notification":
                facts.append(Fact("term", "say that results are being reported", terms=("result",)))
                if "lab_day" in v.detail:
                    lab_day = v.detail["lab_day"]
                    panels = self.sim.labs[lab_day]
                    comps = [(c, val) for p in sorted(panels) for c, val in panels[p].items() if c in KEY_LABS]
                    picks = self.rng.choice(len(comps), size=min(len(comps), int(self.rng.integers(1, 4))),
                                            replace=False)
                    for i in sorted(picks):
                        facts.append(lab_fact(*comps[i], note="from the blood draw being reported"))
                    gap = v.day - lab_day
                    facts.append(Fact("context", f"results of blood work drawn {_number_words(gap)} "
                                                 f"day{'s' if gap > 1 else ''} earlier", checked=False))
                else:
                    facts.append(Fact("context", "the clinician reviewed the recent imaging report with the "
                                                 "patient in general terms and confirmed follow-up", checked=False))
            elif reason == "scheduling":
                facts.append(Fact("term", "mention the appointment", terms=("appointment",)))
                facts.append(Fact("context", {
                    "reschedule": "the patient asks to reschedule an appointment",
                    "missed": "follow-up on a missed appointment",
                    "transport": "arranging transportation to an upcoming appointment",
                }[v.detail.get("topic", "reschedule")], checked=False))
            elif reason == "financial":
                facts.append(Fact("term", f"insurance: {self.insurance_label()}",
                                  terms=vocab.INSURANCE_MENTIONS[self.static.insurance]))
                facts.append(Fact("context", {
                    "prior_authorization": "a prior authorization question",
                    "copay": "a copay assistance question", "coverage": "a coverage question",
                }[v.detail.get("topic", "coverage")], checked=False))
            slots = [self._narr("call", "Call summary", 0.7 if disposition else 1.0,
                                "What the caller reported and what was done.", facts)]
            if disposition:
                slots.append(disposition)
        return self.assemble(v, "phone_portal", reason, title, header, slots,
                             "clinic nurse" if reason != "financial" else "financial counselor", "telephone",
                             "patient portal message" if reason == "portal_message"
                             else f"telephone encounter ({REASON_LABEL[reason]})",
                             scale=scale, lab_day=lab_day, home_reading_allowed=reading)

    def emergency(self, v: Visit) -> NotePlan:
        fam = "emergency"
        imported, lab_facts = self.route_labs(v.day)
        complaint = v.detail["complaint"]
        text = COMPLAINT_TEXT[complaint]
        if not self._safe(text):
            text = "acute symptoms"
        sym = self.symptom_facts(v.day)
        course = list(lab_facts) + [Fact("context", "admitted to the hospital" if v.detail.get("admitted")
                                         else "discharged home from the emergency department", checked=False)]
        slots = [
            self._narr("chief_complaint", "Chief complaint", 0.05, "A few words.", value_free=True),
            self._narr("ed_hpi", "History of present illness", 0.45, "Emergency department history.",
                       [Fact("context", f"presents with {text}", checked=False), *sym]),
            self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam)),
            [None, self._history(fam, "shx", "Social history", self.shx_text(v.day, fam))],
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Home medications", self.meds_text(fam), "meds"),
            [self._imp("ros", "Review of systems", self.ros_text(v.day, False), "ros"),
             self._imp("ros", "Review of systems", self.ros_text(v.day, True), "ros")],
            self._imp("vitals", "Triage vital signs", self.vitals_text(v.day, fam), "vitals"),
            [self._imp("exam", "Physical examination", self.exam_text(v.day, False), "exam"),
             self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam")],
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results", self.lab_table(v.day, imported), "labs"))
        slots += [
            self._narr("ed_course", "Emergency department course and medical decision making", 0.36,
                       "Differential diagnosis, workup, and response in the department.", course),
            self._narr("disposition", "Disposition", 0.14, "Disposition and return precautions.", value_free=True),
        ]
        slots += self._fillers(fam, ("ed_triage", "ed_orders", "ed_mdm", "ed_reassessment", "ed_attestation"))
        return self.assemble(v, "emergency", complaint, "EMERGENCY DEPARTMENT PROVIDER NOTE",
                             ["Emergency department", "Author: emergency physician"], slots,
                             "emergency physician", "emergency department",
                             f"emergency department visit for {text}"
                             + ("; admitted" if v.detail.get("admitted") else "; discharged home"))

    def admission(self, v: Visit) -> NotePlan:
        fam = "inpatient"
        imported, lab_facts = self.route_labs(v.day)
        text = COMPLAINT_TEXT[v.detail["complaint"]]
        if not self._safe(text):
            text = "acute symptoms"
        sym = self.symptom_facts(v.day)
        slots = [
            self._narr("hp_hpi", "History of present illness", 0.45, "Admission history.",
                       [Fact("context", f"admitted from the emergency department for {text}", checked=False), *sym]),
            self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam)),
            self._history(fam, "psh", "Past surgical history", self.psh_text()),
            self._history(fam, "fhx", "Family history", self.fhx_text()),
            self._history(fam, "shx", "Social history", self.shx_text(v.day, fam)),
            [None, self._history(fam, "functional", "Functional status", self.functional_text(v.day, fam))],
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Home medications", self.meds_text(fam), "meds"),
            self._imp("ros", "Review of systems", self.ros_text(v.day, True), "ros"),
            self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
            self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam"),
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results", self.lab_table(v.day, imported), "labs"))
        slots += [
            self._narr("hp_assessment", "Assessment and plan", 0.55, "Problem-based assessment and hospital plan, "
                       "without naming any cancer treatment.", lab_facts),
            self._history(fam, "orders", "Prophylaxis, diet, and code status", BOILERPLATE["orders"][1], kind="list"),
        ]
        slots += self._fillers(fam, ("admission_orders", "admission_med_rec", "admission_care_team",
                                     "admission_criteria", "admission_risk", "inpatient_goals",
                                     "hospitalist_attestation"))
        return self.assemble(v, "admission_hp", "", "HOSPITAL ADMISSION HISTORY AND PHYSICAL",
                             ["Inpatient medicine service", "Author: hospitalist"], slots, "hospitalist",
                             "inpatient ward", f"admission history and physical ({text})")

    def inpatient_day(self, v: Visit) -> NotePlan:
        fam = "inpatient"
        imported, lab_facts = self.route_labs(v.day)
        hd = v.detail["hospital_day"]
        sym = self.symptom_facts(v.day, limit=2)
        slots = [
            self._narr("overnight", "Subjective and overnight events", 0.4, "Events overnight and how the patient "
                       "feels today.", [Fact("context", f"hospital day {_number_words(hd)}", checked=False), *sym]),
            [None, self._history(fam, "pmh", "Past medical history", self.pmh_text(v.day, fam))],
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
            self._imp("meds", "Home medications on admission", self.meds_text(fam, inpatient=True), "meds"),
            self._imp("vitals", "Vital signs", self.vitals_text(v.day, fam), "vitals"),
            [self._imp("exam", "Physical examination", self.exam_text(v.day, False), "exam"),
             self._imp("exam", "Physical examination", self.exam_text(v.day, True), "exam")],
        ]
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results", self.lab_table(v.day, imported), "labs"))
        slots += [
            self._narr("daily_assessment", "Assessment and plan", 0.6, "Problem-based daily assessment and plan, "
                       "without naming any cancer treatment.", lab_facts),
            self._history(fam, "orders", "Prophylaxis, diet, and code status", BOILERPLATE["orders"][1], kind="list"),
        ]
        slots.insert(4, self._imp("inpatient_meds", "Scheduled inpatient medications", INPATIENT_MEDS, "meds"))
        slots += self._fillers(fam, ("nursing_summary", "inpatient_monitoring", "inpatient_nutrition",
                                     "discharge_planning", "inpatient_safety", "inpatient_goals",
                                     "hospitalist_attestation"))
        return self.assemble(v, "inpatient_progress", "", "HOSPITAL PROGRESS NOTE",
                             ["Inpatient medicine service", "Author: hospitalist"], slots, "hospitalist",
                             "inpatient ward", f"inpatient progress note, hospital day {hd}")

    def discharge(self, v: Visit) -> NotePlan:
        fam = "inpatient"
        stay = self.sim.stays[v.stay]
        los = stay.discharge - stay.admit
        imported, lab_facts = self.route_labs(v.day)
        text = COMPLAINT_TEXT[stay.complaint]
        if not self._safe(text):
            text = "acute symptoms"
        slots = [
            self._imp("stay", "Hospital stay", f"Reason for admission: {text}.\nLength of stay: "
                      f"{_number_words(los)} day{'s' if los != 1 else ''}."),
            self._narr("hospital_course", "Hospital course", 0.65, "Narrative hospital course by problem, without "
                       "naming any cancer treatment.", [*lab_facts, Fact("context", f"admitted for {text}",
                                                                         checked=False)]),
            self._imp("diagnoses", "Discharge diagnoses", self.problem_list(v.day), "list"),
            self._imp("meds", "Discharge medications", self.meds_text(fam), "meds"),
            self._history(fam, "allergies", "Allergies", self.allergies_text()),
        ]
        if v.day in self.sim.vitals:
            slots.append(self._imp("vitals", "Vital signs at discharge", self.vitals_text(v.day, fam), "vitals"))
        if any(imported.values()):
            slots.append(self._imp("results", "Laboratory results on the day of discharge",
                                   self.lab_table(v.day, imported), "labs"))
        slots += [
            self._narr("instructions", "Follow-up and instructions", 0.35, "Follow-up and return precautions.",
                       value_free=True),
            [self._imp("condition", "Condition at discharge", BOILERPLATE["condition"][1]),
             self._imp("condition", "Condition at discharge", BOILERPLATE["condition"][2])],
        ]
        slots += self._fillers(fam, ("discharge_med_changes", "discharge_procedures", "discharge_pending",
                                     "discharge_followup", "discharge_diet_activity", "discharge_services",
                                     "discharge_warning_signs", "discharge_education", "discharge_attestation"))
        return self.assemble(v, "discharge_summary", "", "DISCHARGE SUMMARY",
                             ["Inpatient medicine service", "Author: hospitalist"], slots, "hospitalist",
                             "inpatient ward", f"discharge summary after a {los}-day stay for {text}")


_REGIONS = {
    "brain": ("brain parenchyma", "ventricles and extra-axial spaces", "posterior fossa", "vascular flow voids",
              "skull base, calvarium, and scalp"),
    "prostate": ("prostate gland by zone", "seminal vesicles", "neurovascular bundles and capsule",
                 "pelvic lymph nodes", "bladder and rectum", "visualized bones"),
    "pet": ("head and neck", "chest", "abdomen and pelvis", "bones and soft tissues",
            "physiologic tracer distribution, described in words"),
    "chest": ("lungs and airways", "pleura", "mediastinum and hila", "heart and pericardium",
              "chest wall and axillae"),
    "abdomen": ("liver", "gallbladder and bile ducts", "pancreas", "spleen", "adrenal glands", "kidneys",
                "bowel and mesentery", "abdominal lymph nodes and vessels"),
    "pelvis": ("bladder", "pelvic organs", "pelvic lymph nodes", "pelvic bowel", "free fluid"),
}


def imaging_regions(modality: str) -> tuple[str, ...]:
    """The anatomic regions a report on ``modality`` describes, in reading order."""
    m = modality.lower()
    for key in ("brain", "prostate"):
        if key in m:
            return _REGIONS[key]
    if "pet" in m:
        return _REGIONS["pet"]
    regions = tuple(r for key in ("chest", "abdomen", "pelvis") if key in m for r in _REGIONS[key])
    return (regions or _REGIONS["chest"]) + ("bones and soft tissues",)


def lab_fact(component: str, value: float, note: str = "") -> Fact:
    unit = LAB_UNITS[component]
    text = f"{LAB_SPOKEN[component]} {fmt_lab(component, value)} {unit}" + (f" ({note})" if note else "")
    return Fact("lab", text, component=component, value=float(value))


def _activity_at(sim: PatientSim, idx: int) -> float:
    from .simulate import _activity

    return float(_activity(np.array([sim.window_start + idx]), sim.latent, sim.diagnosis_day)[0])


_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    return str(n)


BOILERPLATE = {
    "maintenance": (
        "Health maintenance",
        "Influenza vaccine offered. Immunizations reviewed.",
        "Influenza vaccine offered this season. Pneumococcal and shingles vaccination status reviewed. Routine "
        "screening reminders updated in the chart. Advance directive discussed and the form was provided. Depression "
        "screening questionnaire reviewed with the patient.",
    ),
    "education": (
        "Patient education",
        "Discussed the plan; the patient verbalized understanding.",
        "Discussed the plan of care, warning signs, and when to call the office. Written instructions were provided "
        "in the after-visit summary. The patient verbalized understanding and agreed with the plan. Questions were "
        "answered to the patient's satisfaction.",
    ),
    "pc_attestation": (
        "Attestation",
        "I personally saw and examined the patient.",
        "I personally saw and examined the patient, reviewed the history, medications, and available results, and "
        "formulated the assessment and plan documented above. Care was coordinated with the clinic team.",
    ),
    "technique": (
        "Technique",
        "Standard institutional protocol.",
        "Images were acquired according to the standard institutional protocol with multiplanar reformatted images. "
        "Contrast was administered without immediate complication when indicated. Dose reduction techniques were "
        "used, including automated exposure control and iterative reconstruction.",
    ),
    "radiology_attestation": (
        "Attestation",
        "Report electronically signed by the interpreting radiologist.",
        "I have personally reviewed the images and agree with the findings as stated in this report. Report "
        "electronically signed by the interpreting radiologist.",
    ),
    "pathology_disclaimer": (
        "Comment on methods",
        "Appropriate controls were reviewed.",
        "Ancillary studies were performed on formalin-fixed, paraffin-embedded tissue with appropriate positive "
        "and negative controls, which reacted as expected. Some tests were developed and their performance "
        "characteristics determined by the laboratory. The final diagnosis was reviewed by a second pathologist.",
    ),
    "records_reviewed": (
        "Records reviewed",
        "Outside and internal records were reviewed.",
        "I reviewed the referral documents, the available imaging and pathology reports, the laboratory results, "
        "and the primary care records in our electronic record before the visit.",
    ),
    "acp": (
        "Advance care planning",
        "Health care proxy discussed.",
        "The patient was asked about a health care proxy and advance directives. The patient was encouraged to "
        "discuss wishes with family, and written materials were provided. The discussion will continue at future "
        "visits.",
    ),
    "onc_attestation": (
        "Attestation",
        "I personally saw and examined the patient.",
        "I personally saw and examined the patient, reviewed the interval history, medications, laboratory data, "
        "and imaging, and discussed the findings with the patient and family, who agree with the documented plan.",
    ),
    "visit_time": (
        "Visit time",
        "Over half of the visit was spent in counseling.",
        "More than half of the total time on the day of the encounter was spent counseling the patient and family "
        "and coordinating care, including review of records and documentation.",
    ),
    "fall_risk": (
        "Fall risk and safety",
        "Fall precautions reviewed.",
        "Fall risk screening completed. Home safety reviewed, including lighting, rugs, and bathroom grab bars. "
        "The patient was given written fall prevention information.",
    ),
    "nursing_attestation": (
        "Nursing note",
        "Note reviewed with the treating physician.",
        "Note reviewed with the treating physician. The patient was given the clinic telephone number and the "
        "after-hours line and was instructed to call with new or worsening symptoms.",
    ),
    "resources": (
        "Resources provided",
        "Community resource list for transportation, meals, financial counseling, caregiver support, and "
        "medication assistance programs. Contact information for the social work office.",
    ),
    "sw_attestation": (
        "Social work note",
        "Patient given direct contact information.",
        "The patient was given the social worker's direct contact information and encouraged to call with "
        "questions or new needs before the next visit.",
    ),
    "ed_attestation": (
        "Attestation",
        "I personally evaluated the patient.",
        "I personally evaluated the patient, reviewed the nursing triage note, the laboratory results, and the "
        "prior records available in our system, and discussed the disposition with the patient.",
    ),
    "ed_mdm": (
        "Medical decision making",
        "Moderate complexity.",
        "Medical decision making of high complexity: multiple diagnoses considered, data from several sources "
        "reviewed, and the risk of morbidity from additional diagnostic testing or treatment weighed with the "
        "patient. Independent interpretation of the laboratory results was performed.",
    ),
    "orders": (
        "Prophylaxis, diet, and code status",
        "Venous thromboembolism prophylaxis: subcutaneous heparin unless contraindicated.\nDiet: regular as "
        "tolerated.\nActivity: out of bed with assistance.\nCode status: full code, confirmed with the patient.\n"
        "Lines: peripheral intravenous catheter.",
    ),
    "hospitalist_attestation": (
        "Attestation",
        "Patient seen and examined today.",
        "I saw and examined the patient today, reviewed the overnight events, nursing documentation, medications, "
        "and new results, and discussed the plan with the nursing staff and the patient.",
    ),
    "admission_criteria": (
        "Admission status",
        "Inpatient status is appropriate.",
        "Inpatient status is appropriate because the patient requires hospital-level monitoring and care that is "
        "expected to span at least two midnights. Case management has been notified.",
    ),
    "nursing_summary": (
        "Nursing documentation summary",
        "Nursing documentation reviewed.",
        "Nursing documentation reviewed: fall precautions in place, skin intact on assessment, ambulating in the "
        "hallway with assistance, tolerating diet, and pain reassessed after each intervention.",
    ),
    "discharge_planning": (
        "Discharge planning",
        "Case management following.",
        "Case management is following for discharge planning, including home needs, equipment, and follow-up "
        "appointments. Anticipated discharge destination is home once clinically stable.",
    ),
    "condition": (
        "Condition at discharge",
        "Stable.",
        "Stable. Alert and oriented, ambulating at baseline, tolerating a regular diet, and able to perform self-"
        "care with the level of assistance documented in the functional status.",
    ),
    "discharge_attestation": (
        "Attestation",
        "More than thirty minutes spent on discharge.",
        "More than thirty minutes were spent on discharge-day management, including examination, medication "
        "reconciliation, patient education, and coordination of follow-up care.",
    ),
}

BOILERPLATE.update({
    "radiology_dose": (
        "Dose and contrast",
        "Radiation dose was optimized for the clinical question.",
        "Radiation dose was optimized for the clinical question in accordance with departmental practice. "
        "Contrast screening questions were reviewed with the patient before the study, kidney function was "
        "checked when required, and no adverse reaction was reported by the technologist.",
    ),
    "radiology_communication": (
        "Communication",
        "Results routed to the ordering clinician.",
        "The results were routed to the ordering clinician through the electronic record, and the report is "
        "available to the patient through the portal. Significant findings were communicated directly to the "
        "ordering team by the interpreting radiologist.",
    ),
    "pathology_processing": (
        "Processing",
        "Entirely submitted for histologic examination.",
        "The specimen was received in formalin labeled with the patient's name and medical record identifier. It "
        "was entirely submitted for histologic examination, and representative levels were prepared and "
        "reviewed. Additional unstained slides were held for ancillary testing.",
    ),
    "pathology_adequacy": (
        "Specimen adequacy",
        "Adequate for diagnosis.",
        "The material is adequate for diagnosis and for the ancillary studies reported. Tissue quality is "
        "satisfactory, with no significant crush or cautery artifact limiting interpretation.",
    ),
    "sw_distress_review": (
        "Distress screening review",
        "Nursing distress screen reviewed.",
        "The nursing distress screen and the referral question were reviewed before the visit. The patient was "
        "seen in clinic and was agreeable to the social work assessment. The role of the oncology social worker "
        "was explained, including support with practical, emotional, and family concerns.",
    ),
    "sw_advance_directive": (
        "Advance directives",
        "Advance directive information provided.",
        "Advance directive and health care proxy information was provided and explained. The patient was "
        "encouraged to identify a decision maker and to share copies with the care team and family.",
    ),
    "sw_benefits": (
        "Benefits and programs reviewed",
        "Benefits reviewed with the patient.",
        "Benefits reviewed with the patient: insurance coverage questions, pharmacy assistance programs, "
        "transportation programs, disability and leave paperwork, community meal programs, utility assistance, "
        "and caregiver support groups. Eligibility depends on household circumstances and will be confirmed.",
    ),
    "ed_triage": (
        "Triage",
        "Triage acuity: urgent. Arrived by private vehicle.",
        "Triage acuity: urgent. Arrived by private vehicle accompanied by family. Triage nursing assessment, "
        "allergy review, and medication history were completed on arrival, and the patient was placed in a "
        "treatment room for physician evaluation.",
    ),
    "ed_orders": (
        "Orders placed",
        "Laboratory studies and monitoring ordered.",
        "Laboratory studies, peripheral intravenous access, cardiac monitoring, continuous pulse oximetry, and "
        "imaging as clinically indicated were ordered. Intravenous fluids and symptomatic medications were given "
        "as documented in the medication administration record.",
    ),
    "ed_reassessment": (
        "Reassessment",
        "Patient reassessed before disposition.",
        "The patient was reassessed before disposition, with improvement in comfort. Results were discussed with "
        "the patient and family, and questions were answered. The plan was discussed with the accepting or "
        "follow-up clinician as appropriate.",
    ),
    "admission_med_rec": (
        "Medication reconciliation",
        "Home medications reconciled.",
        "Home medications were reconciled with the patient, the pharmacy fill history, and the outpatient "
        "medication list. Medications that are not appropriate during the acute illness are held, as noted in "
        "the home medication list, and will be readdressed daily.",
    ),
    "admission_care_team": (
        "Care team",
        "Primary team notified.",
        "The outpatient physicians were notified of the admission through the electronic record. Nursing, "
        "pharmacy, physical therapy, and case management were asked to see the patient, and the plan was "
        "discussed with the patient and family at the bedside.",
    ),
    "admission_risk": (
        "Risk assessment",
        "Fall and pressure injury risk assessed.",
        "Fall risk, pressure injury risk, delirium risk, and venous thromboembolism risk were assessed on "
        "admission with standard nursing tools, and the corresponding precautions were ordered.",
    ),
    "inpatient_monitoring": (
        "Monitoring",
        "Vital signs every shift.",
        "Vital signs every shift with continuous pulse oximetry while symptomatic. Daily weights and strict "
        "intake and output recording ordered. Telemetry not required. Laboratory studies each morning.",
    ),
    "inpatient_safety": (
        "Safety",
        "Fall precautions in place.",
        "Fall precautions, bed alarm when indicated, aspiration precautions with meals, and a delirium "
        "prevention bundle including sleep hygiene, glasses and hearing aids at the bedside, and daily orientation.",
    ),
    "discharge_procedures": (
        "Procedures and consultations",
        "No procedures this admission.",
        "No invasive procedures were performed this admission. Physical therapy and case management saw the "
        "patient. Nutrition evaluated the patient and provided dietary recommendations.",
    ),
    "discharge_pending": (
        "Pending at discharge",
        "No results pending.",
        "No laboratory or microbiology results are pending at discharge. Any results that finalize after "
        "discharge will be routed to the outpatient physician for follow-up.",
    ),
    "discharge_diet_activity": (
        "Diet and activity",
        "Regular diet; activity as tolerated.",
        "Diet: regular as tolerated, with attention to fluid intake. Activity: walk several times a day as "
        "tolerated, increasing gradually, and use the assistive device documented in the functional status. "
        "No driving while taking sedating medications.",
    ),
    "discharge_services": (
        "Services after discharge",
        "No home services needed.",
        "Home services were reviewed with case management. Equipment needs were assessed by physical therapy. "
        "The patient and family were given contact numbers for the clinic and the after-hours line.",
    ),
    "discharge_education": (
        "Patient education",
        "Discharge instructions reviewed.",
        "Discharge instructions, warning signs that require a call or a return visit, and the medication list "
        "were reviewed with the patient and family using teach-back. A printed copy was provided and the "
        "instructions are available in the patient portal.",
    ),
    "nursing_learning": (
        "Learning assessment",
        "Prefers verbal and written instruction.",
        "Learning assessment: prefers verbal and written instruction in English. No barriers to learning "
        "identified other than those documented. Family member present and included in teaching when available.",
    ),
    "nursing_triage_protocol": (
        "Protocol",
        "Assessed using the symptom management protocol.",
        "Assessed using the oncology nursing symptom management protocol. Findings reviewed with the treating "
        "physician, and instructions were given according to the protocol for the reported symptoms.",
    ),
})

INPATIENT_MEDS = (
    "- heparin subcutaneous injection every eight hours for thromboprophylaxis\n"
    "- acetaminophen tablet every six hours as needed for pain or fever\n"
    "- pantoprazole tablet daily\n"
    "- senna tablet nightly and polyethylene glycol powder daily as needed\n"
    "- sodium chloride intravenous fluid at a maintenance rate while oral intake is poor\n"
    "- melatonin tablet nightly as needed for sleep"
)
BOILERPLATE.update({
    "inpatient_nutrition": (
        "Nutrition",
        "Diet as tolerated; nutrition following.",
        "Diet as tolerated with oral nutritional supplements offered with meals. Nutrition services following "
        "for intake and weight trends. Swallow screen passed on admission.",
    ),
    "inpatient_goals": (
        "Goals for today",
        "Symptom control and mobility.",
        "Goals for today: symptom control, mobility with physical therapy, review of new results with the "
        "patient and family, and progress toward the discharge criteria discussed on rounds.",
    ),
    "admission_orders": (
        "Admission orders",
        "Admit to the medicine service.",
        "Admit to the inpatient medicine service under the attending hospitalist. Condition: guarded. Nursing "
        "assessments per unit routine, vital signs every four hours, laboratory studies each morning, and "
        "physical therapy and occupational therapy evaluations.",
    ),
    "discharge_med_changes": (
        "Medication changes",
        "No changes to home medications.",
        "No new prescriptions. Home medications were resumed as listed in the discharge medication list, "
        "including any medication held during the stay. The pharmacy fill history was reviewed with the patient.",
    ),
    "discharge_followup": (
        "Follow-up appointments",
        "Follow up with the outpatient physicians.",
        "Follow up with the outpatient physicians within one to two weeks. The clinic will call to confirm the "
        "appointment. The primary care office was notified of the hospitalization through the electronic record.",
    ),
    "discharge_warning_signs": (
        "When to seek care",
        "Return for worsening symptoms.",
        "Call the clinic or return to the emergency department for fever or chills, worsening shortness of "
        "breath, chest pain, uncontrolled pain, inability to keep down fluids or medications, confusion, new "
        "weakness, fainting, or any other concern.",
    ),
})
