"""Arms, corpora, draw schedules, and seeds (spec sections 1, 4, 7, 9, 2026-12-09)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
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
    "documentation": 11,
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
#: Context-pool size of every corpus of an arm configured with one size (``pool_range`` unset).
POOL_SIZE = 5000
#: Smallest and largest context pool of the validation and test arms' corpora (``pool_range``).
POOL_RANGE = (2000, 20000)
#: Context-size grid: a corpus's cohorts are the grid sizes below its pool, plus the whole pool.
CONTEXT_SIZES = (100, 200, 400, 800, 2000, 5000, 10000)
BLOCK_SIZE = 1100
ORACLE_SUBDIR = "heldout_2026-12-09"


def geometric_pool_sizes(count: int, smallest: int, largest: int) -> list[int]:
    """``count`` pool sizes spaced geometrically from ``smallest`` to ``largest`` inclusive, rounded to tens
    (the ends exactly)."""

    if count < 1 or smallest < 1 or largest < smallest:
        raise ValueError("pool sizes need count >= 1 and 1 <= smallest <= largest")
    if count == 1:
        return [int(largest)]
    ratio = math.log(largest / smallest) / (count - 1)
    sizes = [round(smallest * math.exp(i * ratio) / 10.0) * 10 for i in range(count)]
    sizes[0], sizes[-1] = int(smallest), int(largest)
    return sizes


def cohort_sizes_for_pool(grid: tuple[int, ...], pool: int) -> tuple[int, ...]:
    """Cohort sizes of a pool of ``pool`` patients: the ``grid`` sizes below it, then the whole pool."""

    pool = int(pool)
    if pool < 1:
        raise ValueError("a context pool needs at least one patient")
    return tuple(sorted({int(n) for n in grid if 0 < int(n) < pool} | {pool}))


def _arm_rng(arm: str) -> np.random.Generator:
    """Public, entropy-free generator for an arm's pool-size layout (counts only; never seeds data)."""

    digest = hashlib.sha256(f"heldout_2026-12-09:pool_sizes:{arm}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


@dataclass(frozen=True)
class ArmConfig:
    """An arm's corpora and sizes.

    With ``pool_range`` set, the arm's corpora have different context pools:
    ``geometric_pool_sizes`` over the range across all its corpora, dealt in
    rank tiers of one size per context (each context gets one size from every
    tier, so every context spans small to large pools), with the context order
    within a tier and the replicate order within a context permuted by a public
    generator keyed by the arm name (``_arm_rng``). Without it every corpus has
    ``pool_size``. A corpus's cohorts are the ``context_sizes`` grid sizes below
    its pool plus the whole pool (``cohort_sizes``).
    """

    arm: str
    contexts: tuple[str, ...]
    corpora_per_context: int
    block_size: int
    query_size: int = QUERY_SIZE
    pool_size: int = POOL_SIZE
    context_sizes: tuple[int, ...] = CONTEXT_SIZES
    pool_range: tuple[int, int] | None = None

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

    def pool_sizes(self) -> dict[str, int]:
        """Context-pool size of every corpus, keyed by corpus ID."""

        corpora = self.corpora()
        if self.pool_range is None:
            return {corpus: int(self.pool_size) for _, _, corpus in corpora}
        sizes = geometric_pool_sizes(len(corpora), *self.pool_range)
        n_ctx = len(self.contexts)
        rng = _arm_rng(self.arm)
        dealt: dict[str, list[int]] = {context: [] for context in self.contexts}
        for tier in range(self.corpora_per_context):
            tier_sizes = sizes[tier * n_ctx:(tier + 1) * n_ctx]
            for j, c in enumerate(rng.permutation(n_ctx)):
                dealt[self.contexts[int(c)]].append(tier_sizes[j])
        out = {}
        for context in self.contexts:
            order = rng.permutation(self.corpora_per_context)
            for k in range(self.corpora_per_context):
                out[f"{context}_{k + 1:02d}"] = int(dealt[context][int(order[k])])
        return out

    def pool_size_of(self, corpus: str) -> int:
        sizes = self.pool_sizes()
        if corpus not in sizes:
            raise KeyError(f"{corpus!r} is not a corpus of the {self.arm} arm")
        return sizes[corpus]

    def cohort_sizes(self, corpus: str) -> tuple[int, ...]:
        """The corpus's cohort sizes: the grid sizes below its pool, then the whole pool."""

        return cohort_sizes_for_pool(self.context_sizes, self.pool_size_of(corpus))

    def needed(self, corpus: str) -> int:
        """Kept patients the corpus needs: its query rows plus its pool."""

        return int(self.query_size) + self.pool_size_of(corpus)

    def layout(self) -> list[dict[str, object]]:
        """Per corpus: index, context, ID, pool, query rows, and cohort sizes (counts only)."""

        return [{"corpus_index": index, "context": context, "corpus": corpus,
                 "pool": self.pool_size_of(corpus), "query": int(self.query_size),
                 "cohort_sizes": list(self.cohort_sizes(corpus))}
                for index, context, corpus in self.corpora()]


ARMS: dict[str, ArmConfig] = {
    "pilot": ArmConfig("pilot", ("cll",), 2, 60, query_size=20, pool_size=40,
                       context_sizes=(20, 40)),
    "validation": ArmConfig("validation", VALIDATION_CONTEXTS, 2, BLOCK_SIZE, pool_range=POOL_RANGE),
    "test_iid": ArmConfig("test_iid", VALIDATION_CONTEXTS, 3, BLOCK_SIZE, pool_range=POOL_RANGE),
    "test_shift": ArmConfig("test_shift", SHIFT_CONTEXTS, 3, BLOCK_SIZE, pool_range=POOL_RANGE),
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
