"""Arms, corpora, draw schedules, and seeds (spec sections 1, 4, 7, 9)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import secrets

import numpy as np

ARM_CODES = {"pilot": 9, "validation": 1, "test_iid": 2, "test_shift": 3}
GENERATOR_CODES = {"notes_only": 1, "longitudinal": 2}
PURPOSE_CODES = {
    "world": 1,
    "mechanism": 2,
    "scaffold": 3,
    "render": 4,
    "context_draw": 5,
    "labels": 6,
    "projection": 7,
    "split": 8,
}
PUBLISHED_ENTROPY = {
    "validation": 271828182845904523536028747135266249775,
    "pilot": 141421356237309504880168872420969807856,
}
SEALED_ARMS = ("test_iid", "test_shift")
GENERATORS = ("notes_only", "longitudinal")

VALIDATION_CONTEXTS = ("hnscc", "dlbcl", "mesothelioma", "aml_older")
SHIFT_CONTEXTS = ("anal_scc", "sarcoma", "net", "hodgkin")

PRIMARY_V = ("V1", "V2", "V3", "V4", "V5")
LONGITUDINAL_IID = ("L1", "L2", "L3")
SHIFT_NOTES = ("S1", "S2", "S3")
SHIFT_LONGITUDINAL = ("S1", "S2", "S3", "L4", "L5", "L6")
SECONDARY_CELLS = ("secondary_mnar", "secondary_latent", "secondary_positivity")
REGIMES = ("benefit", "harm", "crossover", "null")

QUERY_SIZE = 200
POOL_SIZE = 5000
CONTEXT_SIZES = (100, 200, 400, 800, 2000, 5000)
BLOCK_SIZE = 1100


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


def _cycle(items: tuple[str, ...], n: int) -> list[str]:
    return [items[i % len(items)] for i in range(n)]


def draw_schedule(arm: str, generator: str) -> list[tuple[str, str]]:
    """Unshuffled ``(mechanism, cell)`` list for one corpus (spec section 4)."""

    primary = "primary"
    if arm == "pilot":
        return [("V1", primary), ("V4", primary)]
    if generator == "notes_only":
        plan = {
            "validation": (10, 2, ()),
            "test_iid": (9, 3, SHIFT_NOTES + SHIFT_NOTES[:1]),
            "test_shift": (6, 2, _cycle(SHIFT_NOTES, 8)),
        }[arm]
        n_primary, n_secondary, shift = plan
        out = [(m, primary) for m in _cycle(PRIMARY_V, n_primary)]
        out += [("V", cell) for cell in _cycle(SECONDARY_CELLS, n_secondary)]
        out += [(m, primary) for m in shift]
        return out
    if generator == "longitudinal":
        plan = {
            "validation": (6, 0, 6, ()),
            "test_iid": (5, 1, 6, ("S1", "L4", "L5", "L6")),
            "test_shift": (4, 0, 4, _cycle(SHIFT_LONGITUDINAL, 8)),
        }[arm]
        n_v, n_secondary, n_l, shift = plan
        out = [(m, primary) for m in _cycle(PRIMARY_V, n_v)]
        out += [("V", "secondary_mnar") for _ in range(n_secondary)]
        out += [(m, primary) for m in _cycle(LONGITUDINAL_IID, n_l)]
        out += [(m, primary) for m in shift]
        return out
    raise ValueError(f"unknown generator {generator!r}")


#: Draws appended after a corpus's shuffled schedule, at the next draw indices,
#: so the scheduled draws are unchanged: the validation arm's only
#: structural-positivity and longitudinal MNAR draws, which exercise those
#: cells' scoring and projection before any test arm exists.
SUPPLEMENT_DRAWS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("validation", "notes_only"): (("V", "secondary_positivity"),),
    ("validation", "longitudinal"): (("V", "secondary_mnar"),),
}


def supplement_schedule(arm: str, generator: str) -> list[tuple[str, str]]:
    """``(mechanism, cell)`` of the draws appended after the shuffled schedule."""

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
    path = Path(sealed_root) / "heldout_v1" / "test_entropy.json"
    if path.is_file():
        return int(json.loads(path.read_text(encoding="utf-8"))["entropy"])
    if not create:
        raise FileNotFoundError(f"no test entropy at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.randbits(128)
    path.write_text(json.dumps({"entropy": str(value)}) + "\n", encoding="utf-8")
    return value
