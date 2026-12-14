"""Deterministic QC of rendered notes: structure, facts, values, cancer timing, treatment terms, contradictions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import vocab
from .compose import COPIED, IMPORTED, LAB_LABELS, NARRATIVE, NotePlan, terms_regex
from .contract import LAB_UNITS, WINDOW_END

CHECKS = (
    "structure", "facts_present", "unlisted_values", "vital_values", "value_free_sections",
    "pre_diagnosis_cancer", "cancer_treatment", "outcome_terms", "oncologic_refill", "calendar_dates",
    "derived_scores", "contradiction_findings", "contradiction_conditions", "contradiction_insurance",
    "phone_reason", "portal_voice", "copied_verbatim", "imported_exact", "code_study_terms",
)
#: Checks of the code-built text alone (sections, titles, header): a failure is a programming error.
CODE_CHECKS = ("copied_verbatim", "imported_exact", "code_study_terms")
#: A section marker at the start of a line: ``<<<key>>>``, or ``<<<key>>`` (some writers drop the last bracket),
#: optionally followed by the start of the section's text on the same line.
MARKER = re.compile(r"^[ \t]*<<<\s*([a-z_]+)\s*>>>?[ \t]*", re.MULTILINE)
# Gemma sometimes joins a full marker to the previous sentence. Restore only
# the missing line break. Never manufacture a marker or infer an ending.
_JOINED_MARKER = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’]))(?=<<<[a-z_]+>>>?[ \t]*(?:\r?\n|\Z))")
END_KEY = "end"
_REASONING = re.compile(r"<(think|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def _alias_regex(aliases, case_sensitive) -> list[tuple[re.Pattern, str]]:
    pats = []
    for label, names in aliases.items():
        for name in names:
            pats.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", re.IGNORECASE), label))
    for label, names in case_sensitive.items():
        for name in names:
            pats.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"), label))
    return pats


_LAB_PATS = _alias_regex(vocab.LAB_ALIASES, vocab.LAB_CASE_SENSITIVE_ALIASES)
_VITAL_PATS = _alias_regex(vocab.VITAL_ALIASES, vocab.VITAL_CASE_SENSITIVE_ALIASES)
_ECOG_PATS = _alias_regex({"ecog": vocab.ECOG_ALIASES}, {"ecog": ("PS",)})
_WEIGHT_PATS = _alias_regex({"weight": vocab.WEIGHT_ALIASES}, {})
#: A number, with thousands separators read as one value ("1,250" is 1250), or a blood-pressure pair.
_NUMBER = re.compile(r"(?<![A-Za-z0-9.,/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
                     r"(?:\s*/\s*(\d{2,3})(?![\d/]))?(?![\d])")
_DOSE_UNIT = re.compile(r"^\s*(?:mg|mcg|meq|units?|tablets?|capsules?|ml|puffs?|drops?)\b(?!\s*/)", re.IGNORECASE)
_LAB_UNIT = re.compile(r"^\s*(?:" + "|".join(vocab.LAB_UNIT_PATTERNS) + r")", re.IGNORECASE)
_VITAL_UNIT = re.compile(r"^\s*(?:" + "|".join(vocab.VITAL_UNIT_PATTERNS) + r")", re.IGNORECASE)
_WEIGHT_UNIT = re.compile(r"^\s*(?:" + "|".join(vocab.WEIGHT_UNIT_PATTERNS) + r")", re.IGNORECASE)
_PERCENT = re.compile(r"^\s*(?:%|percent\b)", re.IGNORECASE)
_TIME_UNIT = re.compile(
    r"^\s*(?:(?:-|to|or)\s*\d+(?:\.\d+)?\s*)?(?:days?|weeks?|months?|years?|hours?|minutes?|times?|nights?|"
    r"mornings?|evenings?|days?\s+ago|x\b|-year-old|-year|year-old|yo\b|cycles?)", re.IGNORECASE)
_AGE_BEFORE = re.compile(r"(?:\bage[sd]?|\baged)\s*$", re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"(?:[;|\n]|\.\s|:\s(?=[A-Z]))")
_LENGTH_UNIT = re.compile(r"^\s*(?:cm|centimeters?|mm|millimeters?|inches|in\b|ft\b|feet|meters?\b|m\b)", re.I)
_DATE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


# Telephone reasons: a cue the call must contain, and content outside the reason.
_REASON_CUES = {
    "refill": re.compile(r"\b(?:refill|refills|prescription|pharmacy|renew)", re.I),
    "result_notification": re.compile(r"\b(?:result|results|blood work|bloodwork|labs?|scan|imaging|report)\b", re.I),
    "scheduling": re.compile(r"\b(?:appointment|schedul|reschedul|visit|ride|transport)", re.I),
    "financial": re.compile(r"\b(?:insurance|insured|uninsured|coverage|copay|co-pay|authorization|bill|cost|"
                           r"medicare|medicaid)", re.I),
}
_EMERGENCY_ADVICE = re.compile(
    r"\b(?:emergency (?:department|room)|911|go to the (?:er|ed|emergency)|urgent care)\b", re.I)
_RESULT_TALK = re.compile(r"\b(?:lab results?|blood (?:work|test) results?|scan results?|imaging results?)\b", re.I)


@dataclass
class Mention:
    kind: str  # lab | vital | ecog | weight | weight_loss_pct | lab_unit
    component: str
    value: float
    start: int
    end: int


def _closest(pats, window: str):
    best = None
    for pat, label in pats:
        for m in pat.finditer(window):
            if best is None or m.end() > best[0]:
                best = (m.end(), label)
    return best


def value_mentions(text: str, masked: list[tuple[int, int]] = ()) -> list[Mention]:
    """Numbers stated as lab, vital-sign, ECOG, or weight values (aliases before, units after)."""
    out = []
    for m in _NUMBER.finditer(text):
        if any(a <= m.start() < b for a, b in masked):
            continue
        start = m.start()
        before = text[max(0, start - 48):start]
        cut = list(_CLAUSE_BREAK.finditer(before))
        if cut:
            before = before[cut[-1].end():]
        before_words = before.split()
        if len(before_words) > 6:
            before = " ".join(before_words[-6:]) + " "
        after = text[m.end():m.end() + 24]
        value = float(m.group(1).replace(",", ""))
        if m.group(2) is not None and 60 <= value <= 260 and 30 <= float(m.group(2)) <= 160:
            out.append(Mention("vital", "blood_pressure", value, start, m.end()))
            continue
        if m.group(2) is not None:
            continue
        if _TIME_UNIT.match(after) or _AGE_BEFORE.search(before) or _DOSE_UNIT.match(after) \
                or _LENGTH_UNIT.match(after):
            continue
        lab = _closest(_LAB_PATS, before)
        vital = _closest(_VITAL_PATS, before)
        ecog = _closest(_ECOG_PATS, before)
        weight = _closest(_WEIGHT_PATS, before)
        if _PERCENT.match(after):
            if vital and vital[1] == "spo2_pct":
                out.append(Mention("vital", "spo2_pct", value, start, m.end()))
            elif weight or re.search(r"\b(?:lost|loss|losing)\b", before, re.I):
                out.append(Mention("weight_loss_pct", "weight_loss_pct", value, start, m.end()))
            elif lab and lab[1] == "hematocrit":
                out.append(Mention("lab", "hematocrit", value, start, m.end()))
            continue
        if _VITAL_UNIT.match(after):
            out.append(Mention("vital", vital[1] if vital else "vital", value, start, m.end()))
            continue
        if _WEIGHT_UNIT.match(after):
            out.append(Mention("weight", "weight", value, start, m.end()))
            continue
        candidates = [c for c in (lab, vital, ecog, weight) if c]
        if candidates:
            end, label = max(candidates, key=lambda c: c[0])
            if lab and (end, label) == lab:
                out.append(Mention("lab", label, value, start, m.end()))
            elif vital and (end, label) == vital:
                out.append(Mention("vital", label, value, start, m.end()))
            elif ecog and (end, label) == ecog:
                out.append(Mention("ecog", "ecog", value, start, m.end()))
            else:
                out.append(Mention("weight", "weight", value, start, m.end()))
            continue
        if _LAB_UNIT.match(after):
            out.append(Mention("lab", "lab_unit", value, start, m.end()))
    return out


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def _norm_sentence(text: str) -> str:
    return _norm(text).rstrip(".")


_terms_regex = terms_regex


@dataclass
class PatientTruth:
    """Patient-level facts the narrative must not contradict."""

    diagnosis_day: int
    features: list  # (present sentence, absent sentence, state)
    conditions: dict  # concept -> 0/1
    insurance: str
    cancer_terms: tuple
    treatment_terms: tuple
    outcome_terms: tuple
    medications: tuple
    labs: dict  # day -> {panel: {component: value}}
    vitals: dict
    height_cm: int
    #: Days on which the patient has lost more than 5% of body weight over six months (the
    #: ``weight_loss`` condition holds per note day, as the imported weights show it).
    weight_loss_days: frozenset = frozenset()
    #: First documentation of the presenting symptom, independent of baseline cognition.
    memory_loss_from_day: int | None = None

    def __post_init__(self):
        self._cancer = _terms_regex([*vocab.CANCER_GENERIC_TERMS, *vocab.BIOMARKER_TERMS, *self.cancer_terms])
        self._cancer_cs = _terms_regex(vocab.CASE_SENSITIVE_BIOMARKERS, case_sensitive=True)
        self._stage = re.compile("|".join(vocab.STAGE_PATTERNS), re.IGNORECASE)
        self._treat = _terms_regex([*vocab.ONCOLOGIC_DRUGS, *vocab.CANCER_TREATMENT_TERMS, *self.treatment_terms])
        self._outcome = _terms_regex(self.outcome_terms)
        self._study = _terms_regex([*self.treatment_terms, *self.outcome_terms])
        self._drugs = _terms_regex(vocab.ONCOLOGIC_DRUGS)
        self._derived = _terms_regex(vocab.DERIVED_SCORE_TERMS)
        self._abbrev = _terms_regex(vocab.CLINICAL_ABBREVIATIONS)
        self._insurance = {
            label: _terms_regex(mentions) for label, mentions in vocab.INSURANCE_MENTIONS.items()
        }
        self._conditions = {
            k: ([re.compile(p, re.I) for p in aff], [re.compile(p, re.I) for p in den])
            for k, (aff, den) in vocab.CONDITION_PATTERNS.items()
        }


@dataclass
class QCResult:
    checks: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)
    sections: dict | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def fail(self, check: str, message: str):
        self.checks[check] = False
        self.problems.append((check, message))


def _drop_title_heading(body: str, title: str | None) -> str:
    """``body`` without a leading heading that repeats the section's own title (``Impression:``,
    ``**Impression:**``, or the title alone on its first line); the note already prints the title."""
    if not title:
        return body
    m = re.match(rf"[ \t]*(?:\*\*|#+[ \t]*)?{re.escape(title.strip())}(?:\*\*)?[ \t]*(?::(?:\*\*)?|(?=\n)|$)",
                 body, flags=re.IGNORECASE)
    return body[m.end():].strip() if m else body


def parse_sections(raw: str, keys: list[str], titles: dict | None = None) -> tuple[dict | None, list[str]]:
    """Split a writer response at ``<<<key>>>`` markers (:data:`MARKER`: ``<<<key>>`` and text after
    the marker on its line are accepted). A complete marker ending a line may immediately
    follow sentence punctuation. Require every key once in order, then ``<<<end>>>``. With ``titles``
    (key to section title), a leading heading that repeats a section's title is dropped."""
    text = _REASONING.sub("", raw or "").strip()
    fence = _FENCE.match(text)
    if fence:
        text = fence.group(1).strip()
    text = _JOINED_MARKER.sub("\n", text)
    marks = list(MARKER.finditer(text))
    problems = []
    if not marks:
        return None, ["no section markers found"]
    if text[:marks[0].start()].strip():
        problems.append("text before the first section marker")
    found: dict[str, str] = {}
    order = []
    for i, m in enumerate(marks):
        key = m.group(1)
        body_end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = _drop_title_heading(text[m.end():body_end].strip(), (titles or {}).get(key))
        if key == END_KEY:
            if text[m.end():].strip():
                problems.append("text after the end marker")
            if i != len(marks) - 1:
                problems.append("markers after the end marker")
            order.append(key)
            break
        if key in found:
            problems.append(f"section {key} appears twice")
        found[key] = body
        order.append(key)
    if END_KEY not in order:
        problems.append("missing the <<<end>>> marker (the output may be truncated)")
    for key in keys:
        if key not in found:
            problems.append(f"missing section {key}")
        elif not found[key]:
            problems.append(f"section {key} is empty")
    for key in found:
        if key not in keys:
            problems.append(f"unexpected section {key}")
    for key, body in found.items():
        if "<<<" in body or ">>>" in body:
            problems.append(f"section {key} contains a marker fragment")
    if not problems and order != [*keys, END_KEY]:
        problems.append("sections are out of order")
    return (found if not problems else None), problems


def _fact_spans(text: str, plan_section) -> list[tuple[int, int]]:
    spans = []
    low = text.lower()
    for f in plan_section.facts:
        if f.kind in ("sentence", "term"):
            needles = [f.text] if f.kind == "sentence" else list(f.terms)
            for needle in needles:
                n = needle.lower().rstrip(".")
                start = 0
                while n and (i := low.find(n, start)) >= 0:
                    spans.append((i, i + len(n)))
                    start = i + len(n)
    return spans


def _sentence_in(sentence: str, text: str) -> bool:
    return _norm_sentence(sentence) in _norm(text)


def check_note(plan: NotePlan, raw: str | None, truth: PatientTruth) -> QCResult:
    """Run every check on one note's writer output (``raw``) and its code-built sections."""
    result = QCResult(checks={c: True for c in CHECKS})
    narr = plan.narrative_sections
    keys = [s.key for s in narr]
    sections, problems = parse_sections(raw or "", keys, {s.key: s.title for s in narr}) if narr else ({}, [])
    if sections is None:
        for p in problems:
            result.fail("structure", p)
        return result
    result.sections = sections
    listed = plan.listed()

    def is_listed(kind, component, value) -> bool:
        if component == "lab_unit":
            return any(abs(value - v) < 1e-9 for (k, _c), vals in listed.items() if k == "lab" for v in vals)
        if kind == "vital":
            vals = set()
            for (k, c), vs in listed.items():
                if k == "home_vital" and (component in (c, "vital")):
                    vals |= vs
            return any(abs(value - v) < 1e-9 for v in vals)
        return any(abs(value - v) < 1e-9 for v in listed.get((kind, component), ()))

    for s in narr:
        text = sections[s.key]
        masked = _fact_spans(text, s)
        mentions = value_mentions(text, masked)
        # Every checked fact appears in its own section.
        for f in s.facts:
            if not f.checked or f.kind == "context":
                continue
            if f.kind == "sentence":
                ok = _sentence_in(f.text, text)
            elif f.kind == "term":
                ok = any(t.lower() in text.lower() for t in f.terms)
            else:
                kind = "vital" if f.kind == "home_vital" else f.kind
                ok = any(m.kind == kind and m.component in (f.component, "vital") and abs(m.value - f.value) < 1e-9
                         for m in mentions)
            if not ok:
                result.fail("facts_present", f"section {s.key} must state: {f.text}")
        for m in mentions:
            if m.kind == "vital":
                if not plan.home_reading_allowed or not is_listed("vital", m.component, m.value):
                    result.fail("vital_values", f"section {s.key} states a vital-sign value "
                                                f"({text[m.start:m.end]}) that is not allowed")
            elif not is_listed(m.kind, m.component, m.value):
                label = LAB_LABELS.get(m.component, m.component)
                result.fail("unlisted_values", f"section {s.key} states {label} {text[m.start:m.end]}, "
                                               "which is not a listed value")
        if s.value_free:
            for m in mentions:
                if m.kind != "vital":
                    result.fail("value_free_sections", f"section {s.key} must not contain measurement values")
            for m in re.finditer(r"\d+\.\d+", text):
                if not any(a <= m.start() < b for a, b in masked):
                    result.fail("value_free_sections", f"section {s.key} must not contain the number {m.group(0)}")
        if s.voice == "patient":
            if truth._abbrev and (ab := truth._abbrev.search(text)):
                result.fail("portal_voice", f"the patient's message uses the clinical abbreviation {ab.group(0)!r}")
            if not re.search(r"\b(?:I|I'm|I've|my|me)\b", text):
                result.fail("portal_voice", "the patient's message must be written in the first person")

    narrative_text = "\n".join(sections[k] for k in keys)
    full_text = plan.render(sections)
    if plan.pre_diagnosis:
        for regex in (truth._cancer, truth._cancer_cs, truth._stage):
            if regex is not None and (hit := regex.search(full_text)):
                result.fail("pre_diagnosis_cancer", f"the note predates the diagnosis but mentions {hit.group(0)!r}")
    if truth._treat is not None and (hit := truth._treat.search(narrative_text)):
        result.fail("cancer_treatment", f"the narrative names a cancer treatment or study arm: {hit.group(0)!r}")
    if truth._outcome is not None and (hit := truth._outcome.search(narrative_text)):
        result.fail("outcome_terms", f"the narrative names the study outcome: {hit.group(0)!r}")
    if plan.subtype == "refill" and truth._drugs is not None and (hit := truth._drugs.search(narrative_text)):
        result.fail("oncologic_refill", f"the refill request names an oncologic drug: {hit.group(0)!r}")
    if hit := _DATE.search(narrative_text):
        result.fail("calendar_dates", f"the narrative contains a calendar date or year: {hit.group(0)!r}")
    if truth._derived is not None and (hit := truth._derived.search(narrative_text)):
        result.fail("derived_scores", f"the narrative names a derived score: {hit.group(0)!r}")

    if plan.note_type == "phone_portal" and plan.subtype != "portal_message":
        cue = _REASON_CUES.get(plan.subtype)
        if cue is not None and not cue.search(narrative_text):
            result.fail("phone_reason", f"the {plan.subtype.replace('_', ' ')} call does not address its reason")
        if plan.subtype != "symptom_triage" and (hit := _EMERGENCY_ADVICE.search(narrative_text)):
            result.fail("phone_reason", f"a {plan.subtype.replace('_', ' ')} call gives emergency advice "
                                        f"({hit.group(0)!r}), which is outside its reason")
        if plan.subtype in ("refill", "scheduling", "financial") and (hit := _RESULT_TALK.search(narrative_text)):
            result.fail("phone_reason", f"a {plan.subtype} call discusses results ({hit.group(0)!r})")

    # Cross-note contradictions against the patient's documented truth.
    norm_full = _norm(full_text)
    for present, absent, state in truth.features:
        keep, opposite = (present, absent) if state else (absent, present)
        cleaned = norm_full.replace(_norm_sentence(keep), " ")
        if _norm_sentence(opposite) in cleaned:
            result.fail("contradiction_findings", f"the note states {opposite!r}, contradicting the record")
    conditions = {**truth.conditions, "weight_loss": int(plan.day in truth.weight_loss_days)}
    for concept, state in conditions.items():
        aff, den = truth._conditions[concept]
        for sentence in re.split(r"(?<=[.!?;\n])\s+", narrative_text):
            if state:
                for pat in den:
                    if pat.search(sentence):
                        result.fail("contradiction_conditions",
                                    f"the narrative denies {concept.replace('_', ' ')}, which the record documents")
            else:
                if re.search(vocab.FAMILY_CUES, sentence, re.I):
                    continue
                for pat in aff:
                    for hit in pat.finditer(sentence):
                        # Once documented, the symptom may recur without the word
                        # "new". Still check claims of baseline loss and separate
                        # diagnoses such as dementia, even in the same sentence.
                        if (concept == "cognitive" and truth.memory_loss_from_day is not None
                                and plan.day >= truth.memory_loss_from_day
                                and hit.group().lower() == "memory loss"
                                and not re.search(r"\b(?:chronic|long[- ]?standing|pre[- ]?existing|baseline|"
                                                  r"prior|history of)\s+$", sentence[:hit.start()], re.I)
                                and not re.match(r"\s+(?:at baseline|for years|since childhood)\b",
                                                 sentence[hit.end():], re.I)):
                            continue
                        if not negated(sentence, hit.start()) and not any(d.search(sentence) for d in den):
                            result.fail("contradiction_conditions",
                                        f"the narrative affirms {concept.replace('_', ' ')}, documented as absent")
    for label, regex in truth._insurance.items():
        if label != truth.insurance and regex is not None and (hit := regex.search(narrative_text)):
            result.fail("contradiction_insurance", f"the narrative mentions {hit.group(0)!r}, but the patient's "
                                                   "insurance is documented differently")

    for check, message in code_problems(plan, truth):
        result.fail(check, message)
    # Deduplicate problem messages while keeping their order.
    seen = set()
    result.problems = [p for p in result.problems if not (p in seen or seen.add(p))]
    return result


#: Ends a negation cue's own clause in ``negated`` (``value_mentions`` uses ``_CLAUSE_BREAK``).
_NEG_CLAUSE_BREAK = re.compile(r"[,:]|\bbut\b|\bhowever\b", re.I)
_LIST_LEAD = frozenset(("and", "or", "nor", "a", "an", "the", "any", "prior", "previous", "past", "known",
                        "history", "of", "chronic", "other"))
_NOT_A_LIST_ITEM = re.compile(r"\b(?:he|she|they|i|we|patient|has|have|had|is|was|are|were|reports?|endorses?|"
                              r"describes?|notes?|with|but|however)\b|:", re.I)
#: A clause, not a list item: a subject or verb ("lives alone", "walks with a cane", "COPD is mild").
_CLAUSE_ITEM = re.compile(r"\b(?:he|she|they|i|we|patient|has|have|had|is|was|are|were|reports?|endorses?|"
                          r"describes?|notes?|with|but|however|lives?|walks?|uses?|needs?|requires?|fell|fallen|"
                          r"smokes?|smoked|drinks?|cannot|can't|can|ambulates?)\b|:", re.I)
#: "not" or "never" heads a list only before a verb of having or reporting ("does not have diabetes, ...").
_LIST_HEAD_NOT = re.compile(r"(?:not|never)\s+(?:(?:any|a|an|ever|previously|been)\s+)?(?:have|has|had|having|"
                            r"reports?|reported|reporting|endorsed?|endorses|endorsing|experienced?|experiences|"
                            r"experiencing|developed?|develops|noted?|notes|diagnosed|history)\b", re.I)
#: A predicate closing a whole list ("No diabetes, heart failure, or prior MI is documented").
_LIST_PREDICATE = re.compile(r"\s+(?:is|are|was|were)\s+(?:(?:not\s+)?(?:documented|noted|reported|present|seen|"
                             r"identified|known|recorded|endorsed|mentioned))\b.*$", re.I | re.S)


_CLOSED_NEGATION = re.compile(
    r"no\s+(?:(?:known\s+)?(?:drug\s+)?allergies|acute\s+distress|"
    r"(?:tobacco|alcohol|drug|substance)\s+use|prior\s+(?:surgeries|surgery))\s*$", re.IGNORECASE
)


def _heads_list(segment: str) -> bool:
    """Whether the last negation cue in ``segment`` can govern the comma-separated items after it."""
    hits = list(re.finditer(vocab.NEGATION_CUES, segment, re.I))
    if not hits:
        return False
    hit = hits[-1]
    word = hit.group(0).lower()
    if word in ("not", "never"):
        return bool(_LIST_HEAD_NOT.match(segment, hit.start()))
    if _CLOSED_NEGATION.match(segment, hit.start()):
        return False
    return not (word == "no" and re.search(r"\bin\s+$", segment[:hit.start()], re.I))


def negated(sentence: str, start: int) -> bool:
    """Whether a negation cue governs the mention starting at ``start`` in ``sentence``.

    A cue governs it within its own clause (the 60 characters before it, up to a comma, colon, "but", or
    "however"), or from the head of a comma-separated list the mention closes or continues: "does not have
    diabetes, heart failure, or a prior myocardial infarction". A list item is at most four words before the
    mention, and the mention's own item (to the next comma, less a predicate closing the whole list such as
    "is documented") at most six words per conjunct, with no cue, subject, or verb. The head is the
    sentence's first segment holding a cue, or an item that starts with one ("no falls, no cognitive
    impairment, ..."); "not" or "never" heads a list only before a verb of having or reporting, and "in no
    acute distress" heads none. Anything else ends the list, and the mention counts as affirmed ("Patient
    is not married, lives alone").
    """
    cue = vocab.NEGATION_CUES
    prefix = sentence[max(0, start - 60):start]
    if re.search(cue, _NEG_CLAUSE_BREAK.split(prefix)[-1], re.I):
        return True
    segments = sentence[:start].split(",")
    if len(segments) < 2:
        return False
    own = segments[-1].split()
    if len(own) > 3 or any(w.lower() not in _LIST_LEAD for w in own):
        return False
    item = re.sub(r"^(?:and|or|nor)\s+", "", (segments[-1] + sentence[start:].split(",")[0]).strip(), flags=re.I)
    item = _LIST_PREDICATE.sub("", item)
    if _CLAUSE_ITEM.search(item) or any(len(p.split()) > 6 for p in re.split(r"\b(?:and|or|nor)\b", item, flags=re.I)):
        return False
    for i in range(len(segments) - 2, -1, -1):
        item = segments[i].strip()
        item = re.sub(r"^(?:and|or|nor)\s+", "", item, flags=re.I)
        if re.match(cue, item, re.I) or (i == 0 and re.search(cue, item, re.I)):
            return _heads_list(item)
        if not item or len(item.split()) > 4 or re.search(cue, item, re.I) or _NOT_A_LIST_ITEM.search(item):
            return False
    return False


def code_problems(plan: NotePlan, truth: PatientTruth) -> list[tuple[str, str]]:
    """The ``CODE_CHECKS`` on a note's code-built text, which needs no writer output.

    Copies are verbatim and value-free; imported values equal the structured modalities; no title, header
    line, or imported or copied section names a study treatment or outcome term.
    """
    problems = []
    for s in plan.sections:
        if s.source == COPIED and not s.text:
            problems.append(("copied_verbatim", f"copied section {s.key} is empty"))
        if s.source in (COPIED, IMPORTED) and s.value_free:
            if any(m.kind in ("lab", "vital", "ecog", "weight") for m in value_mentions(s.text)):
                problems.append(("copied_verbatim", f"section {s.key} must be value-free"))
        if s.source == IMPORTED and s.kind in ("labs", "vitals"):
            problems += [("imported_exact", message) for message in verify_imported(plan, s, truth)]
    if truth._study is not None:
        code_text = [("title", plan.title), *(("header", h) for h in plan.header)]
        code_text += [(f"section {s.key} title", s.title) for s in plan.sections]
        code_text += [(f"section {s.key}", s.text) for s in plan.sections if s.source != NARRATIVE]
        for where, text in code_text:
            if hit := truth._study.search(text):
                problems.append(("code_study_terms", f"code-built {where} names a study term: {hit.group(0)!r}"))
    return problems


_LAB_ROW = re.compile(r"^\s+(?P<name>[A-Za-z0-9 ]+?) (?P<value>\d+(?:\.\d+)?) (?P<unit>\S+) \(ref ", re.MULTILINE)
_VITAL_ITEMS = {
    "BP": re.compile(r"BP (\d+)/(\d+) mmHg"), "Pulse": re.compile(r"Pulse (\d+) bpm"),
    "Temp": re.compile(r"Temp (\d+\.\d) C"), "Resp": re.compile(r"Resp (\d+)/min"),
    "SpO2": re.compile(r"SpO2 (\d+)%"), "Weight": re.compile(r"Weight (\d+\.\d) kg"),
    "Height": re.compile(r"Height (\d+) cm"),
}
_LABEL_TO_COMPONENT = {v: k for k, v in LAB_LABELS.items()}


def verify_imported(plan: NotePlan, section, truth: PatientTruth) -> list[str]:
    """Imported lab tables and vital-sign blocks restate the structured values of the note's day."""
    problems = []
    if section.kind == "labs":
        day_values = {}
        for panel in truth.labs.get(plan.day, {}).values():
            day_values.update(panel)
        rows = list(_LAB_ROW.finditer(section.text))
        if not rows:
            problems.append(f"imported section {section.key} has no lab rows")
        for row in rows:
            comp = _LABEL_TO_COMPONENT.get(row.group("name"))
            if comp is None or comp not in day_values:
                problems.append(f"imported lab {row.group('name')} has no result on the note's day")
            elif abs(float(row.group("value")) - day_values[comp]) > 1e-9 or row.group("unit") != LAB_UNITS[comp]:
                problems.append(f"imported lab {row.group('name')} differs from the lab modality")
    elif section.kind == "vitals":
        v = truth.vitals.get(plan.day)
        if v is None:
            return [f"imported vitals in {section.key} have no vital-sign event on the note's day"]
        expect = {
            "BP": (v["systolic_mmhg"], v["diastolic_mmhg"]), "Pulse": (v["pulse_bpm"],),
            "Temp": (v["temperature_c"],), "Resp": (v["respirations_per_min"],), "SpO2": (v["spo2_pct"],),
            "Weight": (v["weight_kg"],), "Height": (truth.height_cm,),
        }
        for name, pat in _VITAL_ITEMS.items():
            m = pat.search(section.text)
            if m is None or tuple(float(g) for g in m.groups()) != tuple(float(x) for x in expect[name]):
                problems.append(f"imported vital {name} differs from the vital-sign modality")
    return problems


def truth_for(sim, cohort) -> PatientTruth:
    """The patient-level truth QC compares every note against."""
    st = sim.static
    conditions = dict(st.comorbidities)
    conditions.update({k: st.deficits[k] for k in ("falls", "adl_help", "incontinence", "slow_gait", "cognitive",
                                                   "limited_support")})
    conditions.update({k: st.barriers[k] for k in ("transport_barrier", "financial_distress",
                                                   "outside_fragmented_care")})
    cancer = cohort.question["cancer"]
    cancer_terms = [cancer, *cancer.split()[-1:], cohort.profile.diagnosis_line]
    cancer_terms += [f.name.replace("_", " ") for f in cohort.features if f.category == "pathology"]
    return PatientTruth(
        diagnosis_day=sim.diagnosis_day,
        features=[(f.present, f.absent, sim.features[f.column]) for f in cohort.features],
        memory_loss_from_day=sim.consult_day if any(
            f.name == "new_memory_loss" and sim.features[f.column] for f in cohort.features
        ) else None,
        conditions=conditions,
        insurance=st.insurance,
        cancer_terms=tuple(t for t in cancer_terms if t not in ("cancer",)),
        treatment_terms=cohort.treatment_terms,
        outcome_terms=cohort.outcome_terms,
        medications=tuple(m[0] for m in st.medications),
        labs=sim.labs,
        vitals=sim.vitals,
        height_cm=st.height_cm,
        weight_loss_days=frozenset(int(d) for d in range(sim.window_start, WINDOW_END + 1) if sim.weight_loss_on(int(d))),
    )


__all__ = ["CHECKS", "CODE_CHECKS", "NARRATIVE", "check_note", "code_problems", "parse_sections", "truth_for",
           "value_mentions", "PatientTruth"]
