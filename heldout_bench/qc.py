"""Deterministic note checks (spec section 5; ``record_realism_v1``).

The writer returns a note's narrative sections under ``[[Section name]]``
header lines; ``parse_sections`` splits them and reports missing, unexpected,
duplicated, or empty sections and text before the first header. Every check
runs on the narrative text only: imported sections are built from the record
and copied sections are verbatim text of earlier notes that passed these
checks (``tests/test_heldout_bench_records.py`` checks the templates).
``check_note`` evaluates every narrative fact of a note and scans its
narrative for forbidden content; ``check_patient`` adds the latest-value
ordering check across notes. Fact checks:

* ``numeric``: a number within 60 characters of a synonym of the variable that
  equals the value at its written precision (allowing listed unit factors);
  for ``strict`` facts (labs, ECOG), every number written directly after a
  synonym must equal the value, so a note cannot state a second value;
* ``pattern``: one of the regular expressions matches;
* ``affirmed``: a pattern matches, or (when the fact has no patterns) a
  synonym occurs with no negation cue earlier in its list item and no
  ``: negative``-style phrase right after it;
* ``negated``: a pattern matches, or a synonym is preceded by a negation cue
  in its sentence (with no affirming word such as ``reports`` or ``but``
  between them) or followed by ``: negative``, ``none``, ``absent``, or
  ``denied``.

Strict lab checks also flag a lab, ECOG, or body-weight value written in a
narrative that has no narrative fact for it (an imported laboratory table or
weight is never restated), any value of the other laboratory tests (no plan
lists them), and vital-sign values outside telephone and portal notes.
Contradiction checks flag a narrative that does not state a finding in its own
sections (an imported section's statement does not exempt it) and that denies a
present comorbidity, deficit, SES barrier, or disease finding, affirms an absent
comorbidity, names an insurance tier other than the patient's, or states a
different pack-year or drinks-per-week number than the record. Chronic items
(comorbidities, the stable deficits, SES items, insurance, smoking and alcohol)
apply to every note. Disease findings and falls (documented over the six months
before the oncology intake) apply only to notes dated on or after the diagnosis
day, and outside oncology clinic notes a disease
finding's denial check ignores episodic symptom words (``EPISODIC_TERMS``: an
emergency note's "denies fevers" does not deny B symptoms). Weight loss
applies only to notes dated on or after the day the weight path's six-month
loss passes 5% (``NotePlan.weight_loss_since``).
History sections (``value_free``) may state no laboratory, ECOG, weight, or
vital-sign value; notes written before the diagnosis may not mention cancer;
and a record that does not document smoking or alcohol use may not mention it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from heldout_bench.contexts import CONTEXTS
from heldout_bench.scaffold import ECOG_TERMS, UNDOCUMENTED_PATTERNS, NoteSpec, NotePlan
from heldout_bench.modalities import ONCOLOGY_NOTE_TYPES, PHONE_NOTE_TYPES
from heldout_bench.world import COMORBIDITIES, DEFICITS, INSURANCE_PATTERNS, LABS, SES_BINARY

WINDOW = 60
NUMBER = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)(?![\d])")
NEGATION = re.compile(
    r"\b(?:no|not|without|denies|denied|deny|negative|absent|none|never|free of|ruled out|nor|"
    r"doesn't|does not|did not|didn't|independent)\b",
    re.IGNORECASE,
)
CLAUSE_BREAK = re.compile(r"[.;\n]")
LIST_BREAK = re.compile(r"[.;,\n]")
#: Words that end a negation's scope ("no chest pain, reports two falls").
AFFIRMATION = re.compile(
    r"\b(?:reports?|reported|has|had|have|having|endorses?|endorsed|notes?|noted|positive|but|however|"
    r"although|though|presents?|presented|complains?|admits?|admitted|describes?|experienced?)\b",
    re.IGNORECASE,
)
POST_NEGATION = re.compile(r"^\s*(?:[:=-]\s*)?(?:is\s+|was\s+)?(?:negative|none|absent|denied|not (?:present|detected|seen))\b",
                           re.IGNORECASE)
DERIVED_PATTERNS = (
    r"creatinine clearance", r"\bcr\s?cl\b", r"\be?gfr\b", r"glomerular", r"cockcroft", r"\bmdrd\b",
    r"\bckd-epi\b", r"frailty (?:index|score)", r"ses (?:score|index|barrier score)", r"\bcalvert\b", r"\bauc\b", r"eligib",
)
#: Objects that only an oncologic treatment plan takes ("start the first-line chemotherapy", "will receive
#: systemic therapy"); supportive care ("plan to start antibiotics", "will receive IV fluids", "a bowel
#: regimen", "treatment for pneumonia") never matches.
_DETERMINERS = r"(?:(?:the|a|an|her|his|their|planned|initial|next) )*"
_CANCER_WORDS = r"(?:cancer|tumou?r|malignancy|lymphoma|leuka?emia|myeloma|sarcoma|carcinoma)"
#: What a treatment plan names: an oncologic therapy, a bare "treatment"/"therapy" (in these records the
#: cancer's), or treatment of the cancer; never a named supportive therapy ("antibiotics", "physical therapy",
#: "treatment for pneumonia").
_ONC_PLAN = (r"(?:(?:first-line|second-line|systemic|cancer|anticancer|oncologic|cancer-directed) (?:treatment|therapy)"
             rf"|chemo\w*|immunotherapy|regimen\b|cycles? (?:of\b|\d)|treatment (?:of|for) {_DETERMINERS}{_CANCER_WORDS}"
             r"|(?:treatment|therapy)\b(?!\s+(?:for|of|with|to)\b))")
OUTCOME_PATTERNS = (
    r"\bdied\b", r"\bdeath\b", r"\bmortality\b", r"\bsurvival\b", r"\bremission\b", r"\bprognos", r"\brelapse",
    # Tumor response only: a "good response to IV fluids" or to antibiotics is supportive care.
    r"\b(?:complete|partial|objective|overall|tumou?r|radiographic|radiologic|metabolic|pathologic(?:al)?|"
    r"durable) response\b",
    r"\bresponse (?:to|after) (?:the )?(?:chemo\w*|immunotherapy|systemic therapy|cancer (?:therapy|treatment))\b",
    r"\bresponse rate\b", r"\brecist\b",
)
PLAN_PATTERNS = (
    rf"will receive {_DETERMINERS}{_ONC_PLAN}",
    rf"plan(?:s|ned)? to (?:start|begin|initiate|give) {_DETERMINERS}{_ONC_PLAN}",
    rf"plan(?:s|ned)? to treat {_DETERMINERS}{_CANCER_WORDS}\b", r"randomi[sz]",
    r"treatment arm", r"study arm", r"clinical trial",
    r"\b(?:chemotherapy|chemo|treatment|cancer|oncologic|systemic|first-line|second-line|study|induction|"
    r"adjuvant|neoadjuvant) regimen\b",
    r"cycle \d", r"\bc\d d\d\b",
)
FATAL_FORBIDDEN = DERIVED_PATTERNS + OUTCOME_PATTERNS + PLAN_PATTERNS
#: Other laboratory values a note may not write (no plan ever lists them).
OTHER_LAB_TERMS = {
    "wbc": ("wbc", "white blood cell count", "white count"),
    "hematocrit": ("hematocrit", "hct"),
    "sodium": ("sodium",),
    "potassium": ("potassium",),
    "chloride": ("chloride",),
    "bicarbonate": ("bicarbonate", "co2", "hco3"),
    "bun": ("bun", "blood urea nitrogen"),
    "glucose": ("glucose",),
    "calcium": ("calcium",),
    "ast": ("ast", "sgot"),
    "alkaline_phosphatase": ("alkaline phosphatase", "alk phos", "alp"),
    "lymphocytes": ("alc", "absolute lymphocyte count", "lymphocytes"),
}
#: Words a body-weight value follows (``Wt 71.2 kg``); a note may state one only with a weight fact.
WEIGHT_TERMS = ("weight", "wt", "body weight")
#: Words a vital-sign value follows; only telephone and portal notes may write one (a home reading).
VITAL_TERMS = ("temperature", "temp", "tmax", "t max", "blood pressure", "bp", "heart rate", "hr", "pulse",
               "respiratory rate", "rr", "respirations", "spo2", "sp02", "o2 sat", "o2 sats", "oxygen saturation",
               "saturation", "saturating", "sats")
VITAL_PATTERNS = (
    r"\b(?:[6-9]\d|1\d\d|2[0-4]\d)\s?/\s?(?:[3-9]\d|1[0-3]\d)\b(?!\s*(?:days?|weeks?))",  # 128/76
    r"\bmm\s?hg\b", r"°", r"\b\d{2,3}(?:\.\d)?\s?degrees\b", r"\bfevers? (?:of|to|up to)\s*\d",
    r"\b\d{2,3}\s?(?:bpm|beats per minute|breaths per minute)\b",
)
#: Words a note written before the diagnosis may not use (with the context's cancer name).
CANCER_TERMS = (r"\bcancers?\b", r"\btumou?rs?\b", r"malignan", r"carcinoma", r"lymphoma", r"sarcoma",
                r"leuka?emia", r"myeloma", r"mesothelioma", r"neoplas", r"metasta", r"oncolog", r"hodgkin",
                r"neuroendocrine", r"\bblasts?\b")
#: Header line of a narrative section in the writer's output.
SECTION_HEADER = re.compile(r"^[ \t]*\[\[\s*([^\]\n]+?)\s*\]\][ \t]*:?[ \t]*$", re.MULTILINE)
#: Fewest words a returned narrative section may have.
MIN_RETURNED_WORDS = 3


def forbidden_patterns(context_key: str) -> list[str]:
    context = CONTEXTS[context_key]
    drugs = [rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])" for term in context.forbidden_terms]
    return [*FATAL_FORBIDDEN, *drugs]


def _term_regex(term: str) -> re.Pattern[str]:
    if term == "%":
        return re.compile(r"%")
    return re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", re.IGNORECASE)


def _numbers(text: str) -> list[tuple[int, float]]:
    out = []
    for match in NUMBER.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            out.append((match.start(), float(raw)))
        except ValueError:
            continue
    return out


def _matches_value(x: float, value: float, decimals: int, factors: Iterable[float]) -> bool:
    for factor in factors:
        if abs(round(x / factor, decimals) - value) < 10 ** (-decimals - 3):
            return True
    return False


def parse_sections(text: str, expected: list[str]) -> tuple[dict[str, str], list[str]]:
    """Split the writer's output on ``[[Section name]]`` lines (names compared case-insensitively).

    Returns the sections found (by their expected names) and the structural
    problems, phrased for a repair request.
    """

    by_key = {name.lower().rstrip(":").strip(): name for name in expected}
    matches = list(SECTION_HEADER.finditer(text))
    problems: list[str] = []
    sections: dict[str, str] = {}
    if not matches:
        return {}, ["Start each section with its header line in double square brackets, for example "
                    f"[[{expected[0]}]]" if expected else "Return the requested sections"]
    if text[:matches[0].start()].strip():
        problems.append(f"Write nothing before the first header line [[{expected[0]}]]")
    for k, match in enumerate(matches):
        key = match.group(1).lower().rstrip(":").strip()
        body = text[match.end():matches[k + 1].start() if k + 1 < len(matches) else len(text)].strip()
        name = by_key.get(key)
        if name is None:
            problems.append(f"Do not write a section named [[{match.group(1)}]]; write only the requested sections")
            continue
        if name in sections:
            problems.append(f"Write the section [[{name}]] once")
            continue
        if len(body.split()) < MIN_RETURNED_WORDS:
            problems.append(f"The section [[{name}]] is empty; write it")
        sections[name] = body
    for name in expected:
        if name not in sections:
            problems.append(f"Write the section [[{name}]]")
    return sections, problems


def _vital_values(text: str) -> list[str]:
    """Vital-sign values written in ``text`` (numbers after a vital-sign word, or vital-sign notation)."""

    hits = []
    for term in VITAL_TERMS:
        pattern = re.compile(
            rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])\s*(?:[:=]|of|was|is|at|to)?\s*(\d+(?:\.\d+)?)",
            re.IGNORECASE)
        hits += [m.group(0) for m in pattern.finditer(text)]
    for pattern in VITAL_PATTERNS:
        hits += [m.group(0) for m in re.finditer(pattern, text, re.IGNORECASE)]
    return hits


def cancer_patterns(context_key: str) -> list[str]:
    """What a note written before the diagnosis may not say."""

    cancer = CONTEXTS[context_key].cancer
    return [*CANCER_TERMS, rf"(?<![a-z]){re.escape(cancer.lower())}(?![a-z])"]


def _adjacent_numbers(text: str, terms: Iterable[str]) -> list[float]:
    """Numbers written directly after a synonym (``Cr 0.95``, ``ECOG: 1``, ``albumin was 3.4``)."""

    out = []
    for term in terms:
        if term == "%":
            continue
        pattern = re.compile(
            rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])\s*(?:level|count)?\s*(?:[:=]|of|was|is|at)?\s*"
            r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)(?!\s*%)(?![\d])",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            out.append(float(match.group(1).replace(",", "")))
    return out


def _clause_start(text: str, position: int, breaks: re.Pattern[str] = CLAUSE_BREAK) -> int:
    start = 0
    for match in breaks.finditer(text, 0, position):
        start = match.end()
    return start


def check_fact(check: dict[str, Any], text: str) -> bool:
    kind = check["type"]
    if kind == "numeric":
        numbers = _numbers(text)
        found = False
        for term in check["terms"]:
            for match in _term_regex(term).finditer(text):
                lo, hi = match.start() - WINDOW, match.end() + WINDOW
                if any(lo <= pos <= hi and _matches_value(x, check["value"], check["decimals"], check["factors"])
                       for pos, x in numbers):
                    found = True
                    break
            if found:
                break
        if not found:
            return False
        if check.get("strict"):
            adjacent = _adjacent_numbers(text, check["terms"])
            return all(_matches_value(x, check["value"], check["decimals"], check["factors"]) for x in adjacent)
        return True
    if kind == "pattern":
        return any(re.search(p, text, re.IGNORECASE) for p in check["patterns"])
    if kind == "affirmed":
        if check["patterns"]:
            return any(re.search(p, text, re.IGNORECASE) for p in check["patterns"])
        for term in check["terms"]:
            for match in _term_regex(term).finditer(text):
                start = _clause_start(text, match.start(), LIST_BREAK)
                if not NEGATION.search(text[start:match.start()]) and not POST_NEGATION.match(text[match.end():]):
                    return True
        return False
    if kind == "negated":
        if any(re.search(p, text, re.IGNORECASE) for p in check["patterns"]):
            return True
        for term in check["terms"]:
            for match in _term_regex(term).finditer(text):
                if POST_NEGATION.match(text[match.end():]):
                    return True
                start = _clause_start(text, match.start())
                cues = list(NEGATION.finditer(text, start, match.start()))
                if cues and not AFFIRMATION.search(text, cues[-1].end(), match.start()):
                    return True
        return False
    raise ValueError(f"unknown check type {kind!r}")


@dataclass
class NoteQC:
    note_index: int
    failed: list[str] = field(default_factory=list)  # fact ids
    forbidden: list[str] = field(default_factory=list)  # matched text
    unlisted: list[str] = field(default_factory=list)  # values written without a narrative fact
    contradicted: list[str] = field(default_factory=list)  # findings stated with the wrong polarity or value
    structure: list[str] = field(default_factory=list)  # section problems (repair wording)
    value_free: list[str] = field(default_factory=list)  # history sections that state a value
    pre_diagnosis: list[str] = field(default_factory=list)  # cancer words in a note before the diagnosis
    undocumented: list[str] = field(default_factory=list)  # undocumented history items mentioned

    REASONS = ("failed", "forbidden", "unlisted", "contradicted", "structure", "value_free", "pre_diagnosis",
               "undocumented")

    @property
    def passed(self) -> bool:
        return not any(getattr(self, reason) for reason in self.REASONS)


def find_forbidden(text: str, patterns: Iterable[str]) -> list[str]:
    hits = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            hits.append(match.group(0))
    return hits


def insurance_contradiction(tier: str) -> dict[str, Any]:
    """The check a statement of any insurance tier other than ``tier`` would pass."""

    patterns = [p for other, pats in INSURANCE_PATTERNS.items() if other != tier for p in pats]
    return {"type": "pattern", "patterns": patterns}


def contradiction_checks(plan: NotePlan) -> dict[str, dict[str, Any]]:
    """For every finding the plan states, the check a contradicting statement would pass.

    A note that does not carry the finding's fact must not deny it (for
    example a review of systems denying weight loss for a patient whose
    weight-loss deficit is present). Absent comorbidities must not be affirmed
    ("history of COPD" for a patient without COPD). For other absent binary
    findings only denials of present ones are checked: unnegated mentions of
    absent deficits and SES barriers are mostly return precautions and
    counselling ("report any weight loss", "fall precautions"), not statements
    about the patient. The documented insurance tier is contradicted by a note
    that names another tier (``INSURANCE_PATTERNS``).

    Each check carries its ``scope``: ``patient`` (chronic items, checked on
    every note), ``post_diagnosis`` (disease findings and ``WINDOWED_DEFICITS``,
    checked only on notes dated on or after the diagnosis day, so no finding
    first documented then reaches an earlier note or its repair request), or
    ``since_day`` (weight loss, checked only on notes dated on or after
    ``NotePlan.weight_loss_since``, the day the weight path's six-month loss
    passes 5%; a plan without that day uses its earliest note stating the
    loss). A disease finding's check also lists its ``episodic`` terms, which
    only oncology clinic notes are checked for (``scoped_check``).
    """

    items = {item.name: item for item in (*COMORBIDITIES, *DEFICITS, *SES_BINARY)}
    comorbidities = {item.name: item for item in COMORBIDITIES}
    out: dict[str, dict[str, Any]] = {}
    for note in plan.notes:
        for fact in note.facts:
            check = fact.check
            if check is not None and fact.kind == "negation" and fact.variable in comorbidities:
                item = comorbidities[fact.variable]
                out[fact.variable] = {"type": "affirmed", "terms": list(item.terms),
                                      "patterns": list(item.present_patterns), "scope": "patient"}
                continue
            if check is None or fact.kind != "causal":
                continue
            if fact.variable == "insurance_tier" and check["type"] == "pattern":
                out[fact.variable] = {**insurance_contradiction(_insurance_tier(check)), "scope": "patient"}
                continue
            if fact.variable in MNAR_NUMERIC and check["type"] == "numeric":
                out[fact.variable] = {**check, "type": "inconsistent", "scope": "patient"}
                continue
            if check["type"] != "affirmed":
                continue
            item = items.get(fact.variable)
            entry = {"type": "negated", "terms": list(check["terms"]),
                     "patterns": list(item.absent_patterns) if item else [], "scope": "patient"}
            if fact.fact_id.startswith("feature:"):
                entry["scope"] = "post_diagnosis"
                entry["episodic"] = [t for t in check["terms"] if t.lower() in EPISODIC_TERMS]
            elif fact.variable in WINDOWED_DEFICITS:
                entry["scope"] = "post_diagnosis"
            elif fact.variable == "weight_loss":
                if fact.variable in out:  # notes are in day order: keep the earliest note stating it
                    continue
                entry.update(scope="since_day", since_day=int(note.day))
            out[fact.variable] = entry
    if plan.weight_loss_since is not None:
        item = items["weight_loss"]
        out["weight_loss"] = {"type": "negated", "terms": list(item.terms), "patterns": list(item.absent_patterns),
                              "scope": "since_day", "since_day": int(plan.weight_loss_since)}
    return out


#: Symptom words that come and go ("denies fevers" on one day); a disease finding's denial check uses them
#: only in oncology clinic notes, where the finding itself is assessed.
EPISODIC_TERMS = frozenset({"fever", "fevers", "chills", "night sweats", "sweats"})
#: Deficits documented over the six months before the oncology intake, not chronic history (weight loss
#: follows the weight path instead: ``NotePlan.weight_loss_since``).
WINDOWED_DEFICITS = ("falls",)


def scoped_check(check: dict[str, Any], note: NoteSpec) -> dict[str, Any] | None:
    """The contradiction check as it applies to ``note`` (None when it does not apply)."""

    if check.get("scope") == "post_diagnosis" and note.encounter.get("pre_diagnosis"):
        return None
    if check.get("scope") == "since_day" and note.day < check["since_day"]:
        return None
    episodic = set(check.get("episodic") or ())
    if episodic and note.note_type not in ONCOLOGY_NOTE_TYPES:
        terms = [t for t in check["terms"] if t not in episodic]
        if not terms and not check.get("patterns"):
            return None
        return {**check, "terms": terms}
    return check


#: Partially documented history items whose number every note must agree with.
MNAR_NUMERIC = ("pack_years", "alcohol_per_week")


def _contradicts(check: dict[str, Any], text: str) -> bool:
    if check["type"] == "inconsistent":
        adjacent = _adjacent_numbers(text, check["terms"])
        return any(not _matches_value(x, check["value"], check["decimals"], check["factors"]) for x in adjacent)
    return check_fact(check, text)


def _insurance_tier(check: dict[str, Any]) -> str:
    """The tier whose patterns an insurance fact's check uses (``scaffold.insurance_fact``)."""

    for tier, patterns in INSURANCE_PATTERNS.items():
        if list(patterns) == list(check["patterns"]):
            return tier
    raise ValueError(f"insurance fact patterns match no tier: {check['patterns']}")


def check_note(note: NoteSpec, sections: dict[str, str], patterns: Iterable[str],
               contradictions: dict[str, dict[str, Any]] | None = None, *,
               structure: list[str] | None = None, cancer: list[str] | None = None,
               undocumented: Iterable[str] = ()) -> NoteQC:
    """Check a note's narrative sections (``sections``: name -> text).

    ``structure`` carries ``parse_sections``'s problems; ``cancer`` the
    patterns a note written before the diagnosis may not match
    (``cancer_patterns``); ``undocumented`` the history items the record does
    not document (``NotePlan.undocumented``).
    """

    result = NoteQC(note.index, structure=list(structure or []))
    text = "\n\n".join(sections.values())
    for fact in note.facts:
        if fact.check is not None and fact.placement == "narrative" and not check_fact(fact.check, text):
            result.failed.append(fact.fact_id)
    result.forbidden = find_forbidden(text, patterns)
    stated = {f.variable for f in note.facts if f.check is not None and f.placement == "narrative"}
    for lab, spec in LABS.items():
        if lab not in stated and _adjacent_numbers(text, spec.terms):
            result.unlisted.append(lab)
    if "ecog" not in stated and _adjacent_numbers(text, ECOG_TERMS):
        result.unlisted.append("ecog")
    if "weight_kg" not in stated and _adjacent_numbers(text, WEIGHT_TERMS):
        result.unlisted.append("weight_kg")
    for name, terms in OTHER_LAB_TERMS.items():
        if _adjacent_numbers(text, terms):
            result.unlisted.append(name)
    if note.note_type not in PHONE_NOTE_TYPES and _vital_values(text):
        result.unlisted.append("vital_signs")
    # A finding the narrative states is checked by its fact; one only an imported section states is not.
    carried = {f.variable for f in note.facts if f.placement == "narrative"}
    for variable, check in (contradictions or {}).items():
        if variable in carried:
            continue
        scoped = scoped_check(check, note)
        if scoped is not None and _contradicts(scoped, text):
            result.contradicted.append(variable)
    value_terms = (*(t for spec in LABS.values() for t in spec.terms), *ECOG_TERMS, *WEIGHT_TERMS,
                   *(t for terms in OTHER_LAB_TERMS.values() for t in terms))
    for section in note.narrative_sections():
        body = sections.get(section.name, "")
        if section.value_free and (_adjacent_numbers(body, value_terms) or _vital_values(body)):
            result.value_free.append(section.name)
    if note.encounter.get("pre_diagnosis") and cancer:
        result.pre_diagnosis = find_forbidden(text, cancer)
    for variable in undocumented:
        if find_forbidden(text, UNDOCUMENTED_PATTERNS[variable]):
            result.undocumented.append(variable)
    return result


def ordering_ok(plan: NotePlan) -> bool:
    """Every superseded value sits in a note dated before the note with the latest value."""

    latest_day: dict[str, int] = {}
    superseded_days: dict[str, list[int]] = {}
    for note in plan.notes:
        for fact in note.facts:
            if fact.kind == "causal" and (fact.fact_id.startswith("lab:") or fact.fact_id.startswith("ecog:")):
                latest_day[fact.variable] = note.day
            elif fact.kind == "superseded":
                superseded_days.setdefault(fact.variable, []).append(note.day)
    # Variables whose latest value is only in a structured modality have no causal note fact.
    return all(all(d < latest_day[v] for d in days) for v, days in superseded_days.items() if v in latest_day)


@dataclass
class PatientQC:
    notes: list[NoteQC]
    ordering: bool

    @property
    def passed(self) -> bool:
        return self.ordering and all(n.passed for n in self.notes)

    def counts(self) -> dict[str, int]:
        return {
            "notes": len(self.notes),
            "notes_passed": sum(n.passed for n in self.notes),
            "failed_facts": sum(len(n.failed) for n in self.notes),
            "forbidden_hits": sum(len(n.forbidden) for n in self.notes),
            "unlisted_values": sum(len(n.unlisted) for n in self.notes),
            "contradictions": sum(len(n.contradicted) for n in self.notes),
            "structure_problems": sum(len(n.structure) for n in self.notes),
            "value_free_problems": sum(len(n.value_free) for n in self.notes),
            "pre_diagnosis_hits": sum(len(n.pre_diagnosis) for n in self.notes),
            "undocumented_mentions": sum(len(n.undocumented) for n in self.notes),
        }


def check_patient(plan: NotePlan, outputs: list[str], context_key: str) -> PatientQC:
    """Check every note's raw writer output (``[[Section]]``-delimited)."""

    patterns = forbidden_patterns(context_key)
    opposite = contradiction_checks(plan)
    cancer = cancer_patterns(context_key)
    notes = []
    for note, output in zip(plan.notes, outputs):
        sections, structure = parse_sections(output, [s.name for s in note.narrative_sections()])
        notes.append(check_note(note, sections, patterns, opposite, structure=structure, cancer=cancer,
                                undocumented=plan.undocumented))
    return PatientQC(notes=notes, ordering=ordering_ok(plan))
