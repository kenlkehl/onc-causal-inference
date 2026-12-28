"""T2: one faithful prose core per patient, reused unchanged at every length."""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from synthetic_data.prompts import (
    FAITHFUL_PROSE_AUDIT_PROMPT,
    FAITHFUL_PROSE_PROMPT,
    FAITHFUL_PROSE_REPAIR,
)

from .evaluate import concepts_named
from .llm import LanguageModel
from .texts import PROSE_FACTS, T1_SENTENCES

NOTE_STYLES = (
    "part of an oncology consultation note", "part of a clinic progress note",
    "a nurse's intake summary", "part of a referral letter between physicians",
    "a dictated pretreatment assessment", "part of a multidisciplinary conference summary",
    "a brief pre-visit chart review", "part of a clinical pharmacist's baseline review",
)
_BANNED = re.compile(
    r"\b(he|she|his|her|him|hers|mr|mrs|ms|male|female|man|woman|years?|age[ds]?|elderly|stage|metasta\w*|lung|"
    r"node|nodal|smok\w*|diabet\w*|hypertens\w*|pain|fatigue|cough|dyspnea|nausea|vinorelbine|gemcitabine|"
    r"chemotherap\w*|immunotherap\w*|radiation|surg\w*|disease|failure|insufficien\w*|impair\w*|toxicit\w*|"
    r"prognos\w*|surviv\w*|respon[ds]\w*|suggest\w*|indicat\w*|impl(?:y|ies|ying)|eligib\w*|candidate|weight|kg|"
    # Glosses of a value. The model adds these mostly for one value of a fact
    # ("fully active" for ECOG 0), which would repeat that fact's signal.
    r"activ\w*|independen\w*|function\w*|limit\w*|restrict\w*|normal\w*|abnormal\w*|capab\w*|able|unable|"
    r"ambulat\w*|self-care|assist\w*|renal|kidneys?|mean\w*|reflect\w*|support\w*|influenc\w*|consider\w*|"
    r"manag\w*|treat\w*|therap\w*|plan\w*|stable|preserved|reduced|decreas\w*|increas\w*|elevated|low|high|"
    r"good|poor|optimal|adequate|significant|additional|findings?|symptom\w*|perform|performing|work\w*)\b", re.I)
_ONE_MENTION = {"ECOG": r"\becog\b", "creatinine clearance": r"\bcreatinine\b", "histology": r"carcinoma\b",
                "handedness": r"\b(?:left|right)\b", "living arrangement": r"\b(?:alone|family)\b"}


def validate_core(text: str, row: Mapping[str, Any]) -> list[str]:
    """Rule-based fidelity check against the five supplied facts; returns the problems."""

    problems, lowered = [], text.lower()
    ecog, clearance = ("0" if row["C1"] > 0 else "2"), ("90" if row["C2"] > 0 else "40")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if sorted(numbers) != sorted([ecog, clearance]):
        problems.append(f"the only numbers must be the ECOG value {ecog} and the creatinine clearance {clearance}, "
                        f"each written once in digits; found {numbers}")
    if "ecog" not in lowered:
        problems.append("ECOG performance status is not stated")
    if "creatinine clearance" not in lowered or not re.search(r"ml\s*/\s*min|ml per min|milliliters? per min", lowered):
        problems.append("creatinine clearance in mL/min is not stated")
    right, wrong = ("adenocarcinoma", "squamous") if row["M"] > 0 else ("squamous", "adenocarcinoma")
    if right not in lowered or wrong in lowered:
        problems.append(f"histology must be stated as {right} only")
    side, other = ("right", "left") if row["D1"] > 0 else ("left", "right")
    if not re.search(rf"\b{side}\b", lowered) or re.search(rf"\b{other}\b", lowered) or "hand" not in lowered:
        problems.append(f"handedness must be stated as {side}-handed only")
    alone, family = bool(re.search(r"\balone\b", lowered)), bool(re.search(r"\bfamily\b", lowered))
    if (family, alone) != ((True, False) if row["D2"] > 0 else (False, True)):
        problems.append("the living arrangement must be stated as "
                        + ("living with family" if row["D2"] > 0 else "living alone"))
    repeated = [name for name, pattern in _ONE_MENTION.items() if len(re.findall(pattern, lowered)) > 1]
    if repeated:
        problems.append(f"state each fact only once; repeated: {', '.join(repeated)}")
    banned = sorted({match.group(0).lower() for match in _BANNED.finditer(text)})
    if banned:
        problems.append(f"remove added or interpretive content: {', '.join(banned)}")
    return problems


def generate_cores(cohort: pd.DataFrame, seed: int, model: LanguageModel, *, max_tokens_allowed: int,
                   count_tokens: Any, attempts: int = 8) -> pd.DataFrame:
    """One validated prose core per patient, with its attempts and rejected drafts.

    A patient whose drafts all fail keeps the same values and receives plain
    sentences of the facts, flagged ``fallback``; nobody is dropped or resampled.
    """

    names = list(PROSE_FACTS)
    rows = cohort.to_dict("records")

    def one(item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
        index, row = item
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7200, index]))
        order = [names[i] for i in rng.permutation(len(names))]
        prompt = FAITHFUL_PROSE_PROMPT.format(
            patient_facts="\n".join(f"- {PROSE_FACTS[name][int(row[name] > 0)]}" for name in order),
            note_style=NOTE_STYLES[int(rng.integers(len(NOTE_STYLES)))])
        request, rejected = prompt, []
        for attempt in range(attempts):
            text = " ".join(model.text([{"role": "user", "content": request}], temperature=0.8,
                                       max_tokens=300).split())
            problems = validate_core(text, row)
            if count_tokens(text) > max_tokens_allowed:
                problems.append("too long: use fewer words")
            if not problems:
                return {"patient_id": row["patient_id"], "core": text, "prompt": prompt, "attempts": attempt + 1,
                        "fallback": False, "rejected": rejected, "fact_order": order}
            rejected.append({"text": text, "problems": problems})
            # Repairs see the latest draft; every third attempt starts afresh.
            request = prompt if attempt % 3 == 2 else prompt + FAITHFUL_PROSE_REPAIR.format(
                previous_text=text, problems="; ".join(problems))
        plain = " ".join(T1_SENTENCES[name][int(row[name] > 0)] for name in order)
        return {"patient_id": row["patient_id"], "core": plain, "prompt": prompt, "attempts": attempts,
                "fallback": True, "rejected": rejected, "fact_order": order}

    return pd.DataFrame(model.map(one, list(enumerate(rows))))


_AUDIT_TRUTH = {
    "C1": ("ecog", (2, 0)), "C2": ("creatinine_clearance", (40, 90)),
    "M": ("histology", ("squamous", "adenocarcinoma")), "D1": ("handedness", ("left", "right")),
    "D2": ("living_arrangement", ("alone", "with_family")),
}


def audit_texts(texts: pd.DataFrame, cohort: pd.DataFrame, seed: int, model: LanguageModel, *,
                sample: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Model reading of a random sample of finished documents, compared with the supplied facts."""

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7300]))
    chosen = np.sort(rng.choice(len(texts), size=min(sample, len(texts)), replace=False))
    keys = {key for key, _ in _AUDIT_TRUTH.values()} | {"contradictions", "additional_patient_facts"}

    def check(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict) or not keys <= set(value):
            raise ValueError(f"the object needs exactly the keys {sorted(keys)}")
        return value

    def one(index: int) -> dict[str, Any]:
        row, text = cohort.iloc[index], texts.iloc[index]
        reply, _ = model.validated([{"role": "user", "content": FAITHFUL_PROSE_AUDIT_PROMPT.format(text=text["text"])}],
                                   check, max_tokens=600, repairs=2)
        result = {"patient_id": row["patient_id"], "text": text["text"], "audited": reply is not None}
        for name, (key, values) in _AUDIT_TRUTH.items():
            read = None if reply is None else reply[key]
            truth = values[int(row[name] > 0)]
            same = str(read).strip().lower() == str(truth) or (
                isinstance(truth, int) and str(read).replace(".0", "").strip() == str(truth))
            result[name] = "match" if same else ("omitted" if read is None else "contradicted")
        for key in ("contradictions", "additional_patient_facts"):
            result[key] = [] if reply is None else [str(item) for item in (reply[key] or [])]
        return result

    frame = pd.DataFrame(model.map(one, chosen.tolist()))
    read = frame[frame["audited"]]
    return frame, {
        "sampled": len(frame), "audited": len(read),
        "omission_rate": {name: float((read[name] == "omitted").mean()) for name in _AUDIT_TRUTH},
        "contradiction_rate": {name: float((read[name] == "contradicted").mean()) for name in _AUDIT_TRUTH},
        "internal_contradiction_rate": float(read["contradictions"].map(len).gt(0).mean()),
        # The reader often lists a supplied fact here; those are not additions.
        "additional_fact_rate": float(read["additional_patient_facts"].map(
            lambda items: any(not concepts_named(item) or _BANNED.search(item) for item in items)).mean()),
    }
