"""Seed and design-split registry for foundation-model selection, validation, and sealed tests.

``benchmarks/pfn_tiers.json`` assigns every evaluation purpose its own seed
range (and, for the Nemotron design bank, its own subset of held-out designs):

* ``selection``: mid-training monitors that choose checkpoints;
* ``validation_final``: post-training in-repo evaluations;
* the heldout_bench ``test_iid`` and ``test_shift`` arms, which are scored only
  by ``python -m oci.evaluation.sealed``;
* the prior rounds (``prior_rounds``): each round's visible ``val`` split and
  sealed ``test`` split, and the sealed ``reserve``, scored by
  ``python -m oci.rounds``; their tabular cohort seeds
  (:func:`prior_round_seed`) derive from sealed entropy and are always odd.

:meth:`TierRegistry.assert_disjoint` checks that no two purposes share a seed
and that none collides with a training stream, so the episodes that pick a
checkpoint are never the episodes that report its performance.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "pfn_tiers.json"
#: File placed at the root of every sealed (test-tier) directory.
SEALED_MARKER = "SEALED"
PURPOSES = ("selection", "validation_final")
#: Splits of a prior round's held-out specs (``reserve`` is shared by all rounds).
PRIOR_ROUND_SPLITS = ("val", "test", "reserve")


class TierViolation(RuntimeError):
    """Raised when a seed, design, or path would cross a tier boundary."""


@dataclass(frozen=True)
class TrainingStream:
    """The integer seed stream of one training run, for overlap checks."""

    generator: str
    seed: int
    steps: int
    grad_accum: int = 1
    micro_steps: int = 100

    def seed_range(self) -> tuple[int, int, int | None]:
        """Inclusive (low, high, parity) of the stream; parity ``None`` means mixed."""

        if self.generator == "tabular_prior":
            low = self.seed * 100_000
            high = low + 2 * (self.steps * self.grad_accum)
            return low, high, low % 2
        if self.generator in ("mmai_v23", "rich_records"):
            # Stage-3 Stream A and Stream C episodes: 2 * (seed * 100000 + step * 100 + micro + 1)
            low = 2 * (self.seed * 100_000 + 1)
            high = 2 * (self.seed * 100_000 + self.steps * 100 + self.micro_steps + 1)
            return low, high, 0
        raise ValueError(f"no integer training stream is defined for {self.generator!r}")


def _odd_seed(base: int, index: int) -> int:
    return 2 * (int(base) + int(index)) + 1


@dataclass(frozen=True)
class TierRegistry:
    """Parsed ``pfn_tiers.json`` with its SHA-256."""

    data: Mapping[str, Any]
    sha256: str
    path: str | None = None

    @classmethod
    def load(cls, path: str | Path = DEFAULT_REGISTRY_PATH) -> "TierRegistry":
        raw = Path(path).read_bytes()
        return cls(json.loads(raw), hashlib.sha256(raw).hexdigest(), str(path))

    def _purpose(self, generator: str, purpose: str) -> Mapping[str, Any]:
        try:
            return self.data["generators"][generator]["purposes"][purpose]
        except KeyError as exc:
            raise KeyError(f"no {purpose!r} purpose for generator {generator!r}") from exc

    def base_seed(self, generator: str, purpose: str) -> int:
        return int(self._purpose(generator, purpose)["base"])

    def max_studies(self, generator: str, purpose: str) -> int | None:
        value = self._purpose(generator, purpose).get("max_studies")
        return None if value is None else int(value)

    def episode_seeds(self, generator: str, purpose: str, studies: int) -> list[int]:
        """Integer episode seeds ``2 * (base + i) + 1`` for ``i < studies`` (always odd)."""

        limit = self.max_studies(generator, purpose)
        if limit is not None and studies > limit:
            raise TierViolation(
                f"{studies} {purpose} studies requested for {generator}; the registry allows {limit}"
            )
        base = self.base_seed(generator, purpose)
        return [_odd_seed(base, i) for i in range(studies)]

    def seed_range(self, generator: str, purpose: str) -> tuple[int, int]:
        """Inclusive integer range of a purpose's episode seeds."""

        base = self.base_seed(generator, purpose)
        limit = self.max_studies(generator, purpose)
        if limit is None:
            raise TierViolation(f"{generator}/{purpose} has no integer seed range")
        return _odd_seed(base, 0), _odd_seed(base, limit - 1)

    def design_split(self, design_ids: Iterable[str], purpose: str) -> list[str]:
        """The held-out Nemotron designs a purpose may use (a stable hash split).

        ``selection`` receives about ``selection_fraction`` of the designs and
        ``validation_final`` the rest; the two subsets never overlap.
        """

        if purpose not in PURPOSES:
            raise KeyError(f"unknown purpose {purpose!r}")
        spec = self.data["generators"]["nemotron_longitudinal"]
        fraction = float(spec["selection_fraction"])
        salt = str(self.data["design_split_salt"])
        chosen = []
        for design in design_ids:
            digest = hashlib.sha256(f"{salt}\x00{design}".encode()).digest()
            in_selection = int.from_bytes(digest[:8], "big") / 2**64 < fraction
            if (purpose == "selection") == in_selection:
                chosen.append(str(design))
        return chosen

    def assert_disjoint(self, training: Sequence[TrainingStream] = ()) -> None:
        """Fail if two purposes share seeds or any purpose overlaps a training stream."""

        ranges: list[tuple[str, str, int, int, int | None]] = []
        for generator, spec in self.data["generators"].items():
            purposes = spec.get("purposes", {})
            bases = [int(p["base"]) for p in purposes.values()]
            if len(set(bases)) != len(bases):
                raise TierViolation(f"{generator}: two purposes share a base seed")
            for purpose, entry in purposes.items():
                if entry.get("max_studies") is not None:
                    low, high = self.seed_range(generator, purpose)
                    ranges.append((generator, f"{generator}/{purpose}", low, high, 1))
        for stream in training:
            low, high, parity = stream.seed_range()
            label = f"training:{stream.generator}:seed={stream.seed}"
            ranges.append((stream.generator, label, low, high, parity))
        for i, (gen_a, label_a, low_a, high_a, par_a) in enumerate(ranges):
            for gen_b, label_b, low_b, high_b, par_b in ranges[i + 1:]:
                if gen_a != gen_b:
                    continue
                overlap = low_a <= high_b and low_b <= high_a
                different_parity = par_a is not None and par_b is not None and par_a != par_b
                if overlap and not different_parity:
                    raise TierViolation(f"{label_a} overlaps {label_b}")

    def assert_eval_seed_allowed(self, generator: str, purpose: str, seeds: Iterable[int]) -> None:
        """Fail if any seed lies in a different purpose's range of the same generator."""

        seeds = list(seeds)
        for other, entry in self.data["generators"][generator].get("purposes", {}).items():
            if other == purpose or entry.get("max_studies") is None:
                continue
            low, high = self.seed_range(generator, other)
            clash = [s for s in seeds if low <= s <= high and s % 2 == 1]
            if clash:
                raise TierViolation(
                    f"{generator}: {purpose} seeds {clash[:3]} fall in the {other} range"
                )

    @property
    def sealed_tiers(self) -> frozenset[str]:
        return frozenset(self.data.get("heldout_bench", {}).get("sealed_tiers", ()))

    @property
    def prior_round_sealed_splits(self) -> frozenset[str]:
        """Prior-round splits that are scored only by sealed runs (``test``, ``reserve``)."""

        splits = self.data.get("prior_rounds", {}).get("splits", {})
        return frozenset(name for name, entry in splits.items() if entry.get("sealed"))


def prior_round_seed(entropy: str, round_number: int, split: str, spec_sha256: str, draw: int) -> int:
    """The odd 63-bit seed of one tabular draw of a prior round (``prior_rounds.seed_formula``).

    ``entropy`` is the sealed entropy (hex) of ``$OCI_HELDOUT_ORACLE_ROOT/prior_rounds``;
    the seed is a keyed hash of the round, split, spec, and draw, so the challenger who
    wrote the spec cannot choose it, and it is odd, so it never equals an (even)
    training-episode seed.
    """

    if split not in PRIOR_ROUND_SPLITS:
        raise ValueError(f"unknown prior-round split {split!r}")
    message = f"{entropy}\x00{int(round_number)}\x00{split}\x00{spec_sha256}\x00{int(draw)}".encode()
    value = int.from_bytes(hashlib.sha256(message).digest()[:8], "big") >> 1
    return value | 1


def is_sealed_path(path: str | Path) -> bool:
    """True when ``path`` or any parent directory holds a ``SEALED`` marker file."""

    current = Path(path).resolve()
    for candidate in (current, *current.parents):
        if (candidate / SEALED_MARKER).is_file():
            return True
    return False


def assert_not_test_tier(path: str | Path, *, allow_sealed: bool = False) -> None:
    """Refuse to read sealed test-tier data outside the sealed evaluator."""

    if not allow_sealed and is_sealed_path(path):
        raise TierViolation(
            f"{path} is sealed test-tier data; only `python -m oci.evaluation.sealed` may read it"
        )
