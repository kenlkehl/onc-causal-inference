"""Deterministic note checks (spec section 5).

``check_note`` evaluates every checked fact of a note on its rendered text and
scans it for forbidden content; ``check_patient`` adds the latest-value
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
note that has no fact for it, and any value of the other laboratory tests (no
plan lists them). Contradiction checks flag a note without a finding's fact
that denies a present comorbidity, deficit, or SES barrier, that affirms an
absent comorbidity, or that names an insurance tier other than the patient's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from heldout_bench.contexts import CONTEXTS
from heldout_bench.scaffold import ECOG_TERMS, NoteSpec, NotePlan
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
OUTCOME_PATTERNS = (
    r"\bdied\b", r"\bdeath\b", r"\bmortality\b", r"\bsurvival\b", r"\bresponse\b", r"\bremission\b",
    r"\bprognos", r"\brelapse",
)
PLAN_PATTERNS = (
    r"will receive(?! (?:a |an )?(?:call|message|reply|letter|copy|reminder|text))", r"plan(?:s|ned)? to (?:start|begin|initiate|treat|give)", r"randomi[sz]",
    r"treatment arm", r"study arm", r"clinical trial", r"regimen", r"cycle \d", r"\bc\d d\d\b",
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
    unlisted: list[str] = field(default_factory=list)  # labs written without a fact
    contradicted: list[str] = field(default_factory=list)  # findings stated with the wrong polarity

    @property
    def passed(self) -> bool:
        return not (self.failed or self.forbidden or self.unlisted or self.contradicted)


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
                                      "patterns": list(item.present_patterns)}
                continue
            if check is None or fact.kind != "causal":
                continue
            if fact.variable == "insurance_tier" and check["type"] == "pattern":
                out[fact.variable] = insurance_contradiction(_insurance_tier(check))
                continue
            if check["type"] != "affirmed":
                continue
            item = items.get(fact.variable)
            out[fact.variable] = {"type": "negated", "terms": list(check["terms"]),
                                  "patterns": list(item.absent_patterns) if item else []}
    return out


def _insurance_tier(check: dict[str, Any]) -> str:
    """The tier whose patterns an insurance fact's check uses (``scaffold.insurance_fact``)."""

    for tier, patterns in INSURANCE_PATTERNS.items():
        if list(patterns) == list(check["patterns"]):
            return tier
    raise ValueError(f"insurance fact patterns match no tier: {check['patterns']}")


def check_note(note: NoteSpec, text: str, patterns: Iterable[str],
               contradictions: dict[str, dict[str, Any]] | None = None) -> NoteQC:
    result = NoteQC(note.index)
    for fact in note.facts:
        if fact.check is not None and not check_fact(fact.check, text):
            result.failed.append(fact.fact_id)
    result.forbidden = find_forbidden(text, patterns)
    stated = {f.variable for f in note.facts if f.check is not None}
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
    carried = {f.variable for f in note.facts}
    for variable, check in (contradictions or {}).items():
        if variable not in carried and check_fact(check, text):
            result.contradicted.append(variable)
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
    # Variables whose latest value is only in a structured stream have no causal note fact.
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
        }


def check_patient(plan: NotePlan, texts: list[str], context_key: str) -> PatientQC:
    patterns = forbidden_patterns(context_key)
    opposite = contradiction_checks(plan)
    notes = [check_note(note, text, patterns, opposite) for note, text in zip(plan.notes, texts)]
    return PatientQC(notes=notes, ordering=ordering_ok(plan))
