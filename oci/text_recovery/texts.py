"""T1 serialization, neutral filler, and exact-length document assembly.

Every random choice here uses a stream keyed by (seed, condition, patient
index), never by the patient's values, treatment, or outcome.
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Mapping, Sequence

import numpy as np

# value -1, value +1
T1_SENTENCES = {
    "C1": ("Baseline ECOG performance status: 2.", "Baseline ECOG performance status: 0."),
    "C2": ("Creatinine clearance: 40 mL/min.", "Creatinine clearance: 90 mL/min."),
    "M": ("Histology: squamous carcinoma.", "Histology: adenocarcinoma."),
    "D1": ("Handedness: left.", "Handedness: right."),
    "D2": ("Living arrangement: lives alone.", "Living arrangement: lives with family."),
}
PROSE_FACTS = {
    "C1": ("ECOG performance status is 2", "ECOG performance status is 0"),
    "C2": ("creatinine clearance is 40 mL/min", "creatinine clearance is 90 mL/min"),
    "M": ("tumor histology is squamous cell carcinoma", "tumor histology is adenocarcinoma"),
    "D1": ("the patient is left-handed", "the patient is right-handed"),
    "D2": ("the patient lives alone", "the patient lives with family"),
}

# Administrative prose about the office and the record, never about the patient's
# health, treatment, household, or outcome.
_SLOTS = {
    "staff": ("front desk staff", "the clinic coordinator", "the records team", "the scheduling office",
              "the unit secretary", "the registration desk"),
    "document": ("intake packet", "privacy notice", "visit summary", "consent-to-contact form",
                 "document index", "cover sheet"),
    "system": ("electronic record", "shared folder", "document system", "scanning queue", "clinic portal"),
    "when": ("this morning", "earlier in the week", "before the visit", "at check-in",
             "during regular office hours", "at the end of the day"),
}
_TEMPLATES = (
    "The {document} was filed in the {system}.",
    "The {document} was reviewed for completeness {when}.",
    "A copy of the {document} was placed in the {system} {when}.",
    "{staff} confirmed that the {document} was legible.",
    "{staff} updated the page numbering of the {document} {when}.",
    "{staff} forwarded the {document} to the {system}.",
    "The {system} was available without interruption {when}.",
    "{staff} noted that the {system} used the current template.",
    "The template for the {document} was last revised by {staff}.",
    "Printed copies of the {document} are kept by {staff}.",
    "The header of the {document} was checked by {staff} {when}.",
    "Questions about the {document} should be directed to {staff}.",
    "{staff} archived the previous version of the {document}.",
    "The {document} follows the standard office format.",
    "Routine maintenance of the {system} was completed {when}.",
    "The {system} was synchronized {when}.",
    "{staff} verified the barcode on the {document}.",
    "This section of the {document} was formatted by {staff}.",
    "The {document} was scanned {when} and indexed by {staff}.",
    "{staff} restocked blank copies of the {document} {when}.",
)


def filler_sentences() -> list[str]:
    """Every distinct filler sentence, in a fixed order."""

    result: dict[str, None] = {}
    for template in _TEMPLATES:
        names = re.findall(r"{(\w+)}", template)
        for values in itertools.product(*(_SLOTS[name] for name in names)):
            sentence = template.format(**dict(zip(names, values)))
            result[sentence[0].upper() + sentence[1:]] = None
    return list(result)


def split_sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(text.split())) if part]


class Assembler:
    """Interleave fact segments with filler to reach a target token length."""

    def __init__(self, tokenizer: Any, tolerance: float):
        self.tokenizer, self.tolerance = tokenizer, tolerance
        self.filler = filler_sentences()
        self.filler_tokens = np.array(self.lengths([" " + sentence for sentence in self.filler]))

    def lengths(self, texts: Sequence[str]) -> list[int]:
        encoded = self.tokenizer(list(texts), add_special_tokens=False, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def bounds(self, target: int) -> tuple[int, int]:
        return int(np.ceil(target * (1 - self.tolerance))), int(np.floor(target * (1 + self.tolerance)))

    def assemble(self, segments: Sequence[str], target: int, rng: np.random.Generator, attempts: int = 50) -> str:
        """Keep the segments' order; add filler at uniformly random gaps. Never truncates.

        Per-sentence token counts can be off by a token at the joins, so the
        finished document is recounted and its filler redrawn when it misses
        the window.
        """

        low, high = self.bounds(target)
        base = sum(self.lengths([" " + segment for segment in segments]))
        if self.lengths([" ".join(segments)])[0] > high:
            raise ValueError(f"fact text has {base} tokens, more than the {target}-token target allows")
        for _ in range(attempts):
            total, chosen, aim = base, [], int(rng.integers(low, high + 1))
            for index in rng.permutation(len(self.filler)):
                if total >= max(low, aim - 4):
                    break
                size = int(self.filler_tokens[index])
                if total + size <= high:
                    chosen.append(index)
                    total += size
            gaps = np.sort(rng.integers(0, len(chosen) + 1, size=len(segments)))
            pieces, position = [], 0
            for segment, gap in zip(segments, gaps):
                pieces += [self.filler[i] for i in chosen[position:gap]] + [segment]
                position = int(gap)
            text = " ".join(pieces + [self.filler[i] for i in chosen[position:]])
            if low <= self.lengths([text])[0] <= high:
                return text
        raise ValueError(f"no filler draw reached the {target}-token target")


def patient_rng(seed: int, condition_code: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), 7100, int(condition_code), int(index)]))


def t1_segments(row: Mapping[str, Any], rng: np.random.Generator) -> list[str]:
    names = list(T1_SENTENCES)
    return [T1_SENTENCES[names[i]][int(row[names[i]] > 0)] for i in rng.permutation(len(names))]
