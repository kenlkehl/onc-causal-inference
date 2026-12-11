"""Arms, corpora, draw schedules, and seeds (spec sections 1, 4, 7, 9, 2026-12-09)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import secrets

import numpy as np

ARM_CODES = {"pilot": 9, "validation": 1, "test_iid": 2, "test_shift": 3}
GENERATOR_CODES = {
    "notes_only": 1,
    "longitudinal": 2,
    "longitudinal_no_pros": 3,
    "pros_only": 4,
}
PURPOSE_CODES = {
    "world": 1,
    "mechanism": 2,
    "scaffold": 3,
    "render": 4,
    "context_draw": 5,
    "labels": 6,
    "projection": 7,
    "split": 8,
    # Program draws (``program_draws.py``) add the prefix, program hash, and draw index.
    "program_labels": 9,
    "program_context": 10,
}
PUBLISHED_ENTROPY = {
    "validation": 271828182845904523536028747135266249775,
    "pilot": 141421356237309504880168872420969807856,
}
SEALED_ARMS = ("test_iid", "test_shift")
#: The one rendered generator; the others are derived from its corpora at no LLM cost (``notes_only`` keeps
#: the notes and drops the structured modalities, and shares the longitudinal corpus's bootstrap cluster).
RENDERED_GENERATORS = ("longitudinal",)
DERIVED_GENERATORS = ("notes_only", "longitudinal_no_pros", "pros_only")
GENERATORS = ("notes_only", "longitudinal", "longitudinal_no_pros", "pros_only")

VALIDATION_CONTEXTS = ("hnscc", "dlbcl", "mesothelioma", "aml_older")
SHIFT_CONTEXTS = ("anal_scc", "sarcoma", "net", "hodgkin")

PRIMARY_V = ("V1", "V2", "V3", "V4", "V5")
LONGITUDINAL_IID = ("L1", "L2", "L3")
SHIFT_NOTES = ("S1", "S2", "S3")
SHIFT_LONGITUDINAL = ("S1", "S2", "S3", "L4", "L5", "L6")
EQUITY_CLASSES = ("E1", "E2")
PRESENCE_CLASSES = ("P1_burst", "P2_dropout", "P2_pro_only", "P3_cross")
SECONDARY_CELLS = ("secondary_mnar", "secondary_latent", "secondary_positivity")
REGIMES = ("benefit", "harm", "crossover", "null")

QUERY_SIZE = 200
POOL_SIZE = 5000
CONTEXT_SIZES = (100, 200, 400, 800, 2000, 5000)
BLOCK_SIZE = 1100
ORACLE_SUBDIR = "heldout_2026-12-09"


@dataclass(frozen=True)
class ArmConfig:
    arm: str
    contexts: tuple[str, ...]
    corpora_per_context: int
    block_size: int
    query_size: int = QUERY_SIZE
    pool_size: int = POOL_SIZE
    context_sizes: tuple[int, ...] = CONTEXT_SIZES

    @property
    def sealed(self) -> bool:
        return self.arm in SEALED_ARMS

    def corpora(self) -> list[tuple[int, str, str]]:
        """``(corpus_index, context, corpus_id)`` for every corpus of the arm."""

        out = []
        index = 0
        for context in self.contexts:
            for k in range(self.corpora_per_context):
                out.append((index, context, f"{context}_{k + 1:02d}"))
                index += 1
        return out


ARMS: dict[str, ArmConfig] = {
    "pilot": ArmConfig("pilot", ("cll",), 2, 60, query_size=20, pool_size=40,
                       context_sizes=(20, 40)),
    "validation": ArmConfig("validation", VALIDATION_CONTEXTS, 2, BLOCK_SIZE),
    "test_iid": ArmConfig("test_iid", VALIDATION_CONTEXTS, 3, BLOCK_SIZE),
    "test_shift": ArmConfig("test_shift", SHIFT_CONTEXTS, 3, BLOCK_SIZE),
}


def draw_schedule(arm: str, generator: str) -> list[tuple[str, str]]:
    """Unshuffled ``(mechanism, cell)`` list for one corpus (spec section 4, 2026-12-09)."""

    p = "primary"
    if arm == "pilot":
        return {
            "notes_only": [("V1", p), ("E1", p), ("E2", p), ("P3_cross", p)],
            "longitudinal": [("V1", p), ("L1", p), ("P1_burst", p), ("P2_dropout", p)],
            "longitudinal_no_pros": [("V1", p), ("E1", p), ("P1_burst", p), ("P3_cross", p)],
            "pros_only": [("P2_pro_only", p)] * 4,
        }[generator]

    if generator == "notes_only":
        if arm == "validation":
            # 16 draws/corpus: 5 V + 2 S + 3 E1 + 1 E2 + 2 P3_cross + 3 secondary
            return [
                *((m, p) for m in PRIMARY_V),
                ("S1", p), ("S2", p),
                ("E1", p), ("E1", p), ("E1", p), ("E2", p),
                ("P3_cross", p), ("P3_cross", p),
                ("V", "secondary_mnar"), ("V", "secondary_latent"), ("V", "secondary_positivity"),
            ]
        if arm == "test_iid":
            # 20 draws/corpus: 5 V + 3 S + 4 E1 + 2 E2 + 3 P3_cross + 3 secondary
            return [
                *((m, p) for m in PRIMARY_V),
                ("S1", p), ("S2", p), ("S3", p),
                ("E1", p), ("E1", p), ("E1", p), ("E1", p),
                ("E2", p), ("E2", p),
                ("P3_cross", p), ("P3_cross", p), ("P3_cross", p),
                ("V", "secondary_mnar"), ("V", "secondary_latent"), ("V", "secondary_positivity"),
            ]
        if arm == "test_shift":
            # 20 draws/corpus: 4 V + 6 S + 3 E1 + 2 E2 + 3 P3_cross + 2 secondary
            return [
                ("V1", p), ("V2", p), ("V4", p), ("V5", p),
                ("S1", p), ("S1", p), ("S2", p), ("S2", p), ("S3", p), ("S3", p),
                ("E1", p), ("E1", p), ("E1", p),
                ("E2", p), ("E2", p),
                ("P3_cross", p), ("P3_cross", p), ("P3_cross", p),
                ("V", "secondary_mnar"), ("V", "secondary_latent"),
            ]

    if generator == "longitudinal":
        if arm == "validation":
            # 16 draws/corpus: 5 V + 3 L + 2 E1 + 1 E2 + 2 P1_burst + 1 P2_dropout + 1 P3_cross + 1 secondary_mnar
            return [
                *((m, p) for m in PRIMARY_V),
                ("L1", p), ("L2", p), ("L3", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P1_burst", p),
                ("P2_dropout", p), ("P3_cross", p),
                ("V", "secondary_mnar"),
            ]
        if arm == "test_iid":
            # 20 draws/corpus: 4 V + 6 L + 1 S1 + 2 E1 + 1 E2 + 2 P1_burst + 2 P2_dropout + 1 P3_cross + 1 secondary_mnar
            return [
                ("V1", p), ("V2", p), ("V3", p), ("V4", p),
                ("L1", p), ("L2", p), ("L3", p), ("L4", p), ("L5", p), ("L6", p),
                ("S1", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P1_burst", p),
                ("P2_dropout", p), ("P2_dropout", p),
                ("P3_cross", p),
                ("V", "secondary_mnar"),
            ]
        if arm == "test_shift":
            # 20 draws/corpus: 2 V + 3 S + 6 L + 2 E1 + 1 E2 + 2 P1_burst + 2 P2_dropout + 2 P3_cross
            return [
                ("V1", p), ("V4", p),
                ("S1", p), ("S2", p), ("S3", p),
                ("L1", p), ("L2", p), ("L3", p), ("L4", p), ("L5", p), ("L6", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P1_burst", p),
                ("P2_dropout", p), ("P2_dropout", p),
                ("P3_cross", p), ("P3_cross", p),
            ]

    if generator == "longitudinal_no_pros":
        if arm == "validation":
            # 12 draws/corpus: zero PRO-dependent mechanisms!
            return [
                ("V1", p), ("V3", p), ("V4", p),
                ("L1", p), ("L2", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P1_burst", p),
                ("P3_cross", p), ("P3_cross", p),
            ]
        if arm == "test_iid":
            return [
                ("V1", p), ("V4", p), ("S1", p),
                ("L1", p), ("L2", p), ("L5", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P1_burst", p),
                ("P3_cross", p),
            ]
        if arm == "test_shift":
            return [
                ("V1", p), ("S1", p), ("S2", p),
                ("L1", p), ("L4", p), ("L5", p), ("L6", p),
                ("E1", p), ("E1", p), ("E2", p),
                ("P1_burst", p), ("P3_cross", p),
            ]

    if generator == "pros_only":
        if arm in ("validation", "test_iid", "test_shift"):
            # 8 draws/corpus: 100% identifiable strictly from the PRO modality alone.
            return [("P2_pro_only", p)] * 8

    raise ValueError(f"unknown arm/generator combination ({arm!r}, {generator!r})")


#: No legacy supplement draws are needed; all secondary cells live in ``draw_schedule``.
SUPPLEMENT_DRAWS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}


def supplement_schedule(arm: str, generator: str) -> list[tuple[str, str]]:
    """``(mechanism, cell)`` of any draws appended after the shuffled schedule."""

    return list(SUPPLEMENT_DRAWS.get((arm, generator), ()))


def supplement_regime(corpus_index: int, position: int) -> str:
    """Supplement regimes cycle benefit, harm, crossover, null over an arm's corpora."""

    return REGIMES[(corpus_index + position) % len(REGIMES)]


def seed_sequence(
    entropy: int,
    arm: str,
    generator: str,
    corpus_index: int,
    purpose: str,
    draw: int = 0,
) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        [int(entropy), ARM_CODES[arm], GENERATOR_CODES[generator], int(corpus_index),
         PURPOSE_CODES[purpose], int(draw)]
    )


def rng(entropy: int, arm: str, generator: str, corpus_index: int, purpose: str,
        draw: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed_sequence(entropy, arm, generator, corpus_index, purpose, draw))


def entropy_for(arm: str, sealed_root: str | Path | None = None, *, create: bool = False) -> int:
    """Published entropy for pilot/validation; the secret test entropy from the sealed root."""

    if arm in PUBLISHED_ENTROPY:
        return PUBLISHED_ENTROPY[arm]
    if sealed_root is None:
        raise ValueError(f"the {arm} arm needs the sealed root for its entropy")
    path = Path(sealed_root) / ORACLE_SUBDIR / "test_entropy.json"
    if path.is_file():
        return int(json.loads(path.read_text(encoding="utf-8"))["entropy"])
    if not create:
        raise FileNotFoundError(f"no test entropy at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.randbits(128)
    path.write_text(json.dumps({"entropy": str(value)}) + "\n", encoding="utf-8")
    return value
