"""Paths, the rounds program (``benchmarks/prior_rounds/program.json``), and the environment.

:class:`RoundsEnv` gathers every location the rounds commands read or write (the
repository files, the visible artifacts, the sealed root, the heldout_bench export
roots) and the injectable git and heldout_bench hooks, so the whole workflow runs in
temporary roots in tests. :func:`load_program` validates the program file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_ENV = "OCI_HELDOUT_ORACLE_ROOT"
PROGRAM_SCHEMA = "oci_prior_rounds_program_v1"
LIBRARY_SCHEMA = "prior_library_v1"
SPEC_SCHEMA = "causal_program_v1"
#: Program kinds: a ``tabular`` program simulates its own patients; a ``record`` program
#: assigns treatment and outcome to rendered heldout_bench patient records.
KINDS = ("tabular", "record")
SPLITS = ("val", "test")
#: The reserve is a split of its own, shared by every round.
RESERVE = "reserve"
SEALED_MARKER = "SEALED"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RoundsError(RuntimeError):
    """A rounds command was refused (a precondition, the protocol, or the cap)."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def round_label(round_number: int) -> str:
    """``round_01`` (directories, files)."""

    return f"round_{int(round_number):02d}"


def draw_prefix(round_number: int) -> str:
    """Name prefix of a round's heldout_bench program draws (``r01_``)."""

    return f"r{int(round_number):02d}_"


RESERVE_PREFIX = "reserve_"


def test_run_kind(round_number: int) -> str:
    return f"prior_round_{int(round_number):02d}_test"


def reserve_run_kind(round_number: int) -> str:
    return f"prior_reserve_round_{int(round_number):02d}"


def repo_relative(path: Path, root: Path) -> str:
    """``path`` relative to ``root`` when inside it, else absolute (POSIX)."""

    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)


def resolve_in(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


# ---------------------------------------------------------------------------
# Program file

_PROGRAM_KEYS = {
    "schema_version", "rule", "splits", "targets", "submission_cap_multiplier", "novelty",
    "draws_per_spec", "tabular", "corpus_pools", "reserve_targets", "rebuild_every_rounds", "n_boot",
    "p_buckets", "tag_vocabulary", "feedback_n_boot",
}


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RoundsError(f"program.json: {message}")


def validate_program(program: Mapping[str, Any]) -> dict[str, Any]:
    """Check the rounds program file's structure; returns it as a dict."""

    _require(program.get("schema_version") == PROGRAM_SCHEMA, f"schema_version must be {PROGRAM_SCHEMA!r}")
    unknown = sorted(set(program) - _PROGRAM_KEYS)
    _require(not unknown, f"unknown keys {unknown}")
    splits = program.get("splits", {})
    _require(set(splits) == set(SPLITS), "splits must give val and test fractions")
    _require(all(0.0 < float(v) < 1.0 for v in splits.values()) and abs(sum(map(float, splits.values())) - 1.0) < 1e-9,
             "split fractions must be in (0, 1) and sum to 1")
    targets = program.get("targets", {})
    for key in ("tabular", "record", "tabular_small_p_min", "small_p_max"):
        _require(isinstance(targets.get(key), int) and targets[key] >= 0,
                 f"targets.{key} must be a nonnegative integer")
    _require(targets["tabular_small_p_min"] <= targets["tabular"],
             "targets.tabular_small_p_min exceeds targets.tabular")
    for key in ("tabular", "record", "tabular_small_p_min"):
        _require(isinstance(program.get("reserve_targets", {}).get(key), int),
                 f"reserve_targets.{key} must be an integer")
    _require(isinstance(program.get("submission_cap_multiplier"), int) and program["submission_cap_multiplier"] >= 1,
             "submission_cap_multiplier must be a positive integer")
    novelty = program.get("novelty", {})
    _require(0 < float(novelty.get("dl_quantile", 0)) < 100, "novelty.dl_quantile must be a percentile")
    _require(isinstance(novelty.get("quantile_samples"), int) and novelty["quantile_samples"] >= 100,
             "novelty.quantile_samples must be an integer >= 100")
    _require(isinstance(novelty.get("quantile_seed"), int), "novelty.quantile_seed must be an integer")
    buckets = novelty.get("dl_buckets", [])
    _require(bool(buckets) and buckets == sorted(buckets) and all(0 < float(b) < 100 for b in buckets),
             "novelty.dl_buckets must be sorted percentiles")
    accept = novelty.get("accept_out_of_support", {})
    _require(set(accept) == set(KINDS) and all(isinstance(v, bool) for v in accept.values()),
             "novelty.accept_out_of_support must give a boolean per kind")
    _require(isinstance(program.get("draws_per_spec"), int) and program["draws_per_spec"] >= 1,
             "draws_per_spec must be a positive integer")
    tab = program.get("tabular", {})
    for key in ("query_rows", "context_pool", "min_arm_rows"):
        _require(isinstance(tab.get(key), int) and tab[key] >= 1, f"tabular.{key} must be a positive integer")
    grid = tab.get("n_ctx_grid", [])
    _require(bool(grid) and all(isinstance(n, int) and 4 <= n <= tab["context_pool"] for n in grid)
             and grid == sorted(set(grid)), "tabular.n_ctx_grid must be sorted distinct sizes within the context pool")
    pools = program.get("corpus_pools", {})
    for split in (*SPLITS, RESERVE):
        _require(isinstance(pools.get(split), Mapping) and isinstance(pools[split].get("arm"), str),
                 f"corpus_pools.{split}.arm must be a heldout_bench arm")
    _require(isinstance(pools[RESERVE].get("standard_arms"), list), "corpus_pools.reserve.standard_arms must be a list")
    for key in ("n_boot", "feedback_n_boot"):
        _require(isinstance(program.get(key), int) and program[key] >= 1, f"{key} must be a positive integer")
    pb = program.get("p_buckets", [])
    _require(bool(pb) and all(isinstance(b, list) and len(b) == 2 for b in pb), "p_buckets must list [low, high] pairs")
    tags = program.get("tag_vocabulary", [])
    _require(bool(tags) and all(isinstance(t, str) and re.match(r"^[a-z][a-z0-9-]{0,40}$", t) for t in tags)
             and len(set(tags)) == len(tags), "tag_vocabulary must list distinct lower-case tags")
    return dict(program)


def load_program(path: str | Path) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    return validate_program(json.loads(raw.decode("utf-8"))), sha256_bytes(raw)


def p_bucket(p: int, program: Mapping[str, Any]) -> str:
    """Label of the P bucket holding ``p`` (``p1``, ``p3-5``, ``p101+``)."""

    for low, high in program["p_buckets"]:
        if p >= int(low) and (high is None or p <= int(high)):
            if high is None:
                return f"p{int(low)}+"
            return f"p{int(low)}" if int(low) == int(high) else f"p{int(low)}-{int(high)}"
    return "p_other"


def submission_cap(program: Mapping[str, Any], kind: str, *, reserve: bool = False) -> int:
    targets = program["reserve_targets" if reserve else "targets"]
    return int(program["submission_cap_multiplier"]) * int(targets[kind])


# ---------------------------------------------------------------------------
# Environment


def default_git_state(root: Path, ignore: Sequence[Path]) -> dict[str, Any]:
    from oci.evaluation.sealed import git_state

    return git_state(root, ignore=tuple(ignore))


def default_tracked(root: Path, path: Path) -> bool:
    try:
        subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", str(path)],
                       capture_output=True, check=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def default_heldout_bench(args: Sequence[str], cwd: Path) -> subprocess.CompletedProcess:
    """Run ``python -m heldout_bench.cli ARGS`` (oci never imports heldout_bench)."""

    return subprocess.run([sys.executable, "-m", "heldout_bench.cli", *args], cwd=str(cwd),
                          capture_output=True, text=True, timeout=None, check=False)


@dataclass
class RoundsEnv:
    """Every location and hook the rounds commands use."""

    repo_root: Path = REPO_ROOT
    sealed_root: Path | None = None
    #: heldout_bench export root (inputs; validation oracles beside them).
    heldout_input_root: Path | None = None
    git: Callable[[], dict[str, Any]] | None = None
    tracked: Callable[[Path], bool] | None = None
    heldout_bench: Callable[[Sequence[str], Path], Any] = default_heldout_bench
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_environment(cls, *, sealed_root: str | Path | None = None,
                         heldout_input_root: str | Path | None = None) -> RoundsEnv:
        raw = sealed_root or os.environ.get(ORACLE_ENV)
        return cls(sealed_root=None if not raw else Path(raw),
                   heldout_input_root=None if heldout_input_root is None else Path(heldout_input_root))

    # -- repository files

    @property
    def program_path(self) -> Path:
        return self.repo_root / "benchmarks" / "prior_rounds" / "program.json"

    @property
    def library_dir(self) -> Path:
        return self.repo_root / "benchmarks" / "prior_rounds" / "library"

    def library_path(self, round_number: int) -> Path:
        return self.library_dir / f"{round_label(round_number)}.json"

    @property
    def burned_dir(self) -> Path:
        return self.repo_root / "benchmarks" / "prior_rounds" / "burned"

    @property
    def ledger(self) -> Path:
        return self.repo_root / "benchmarks" / "rounds_ledger.jsonl"

    @property
    def sealed_ledger(self) -> Path:
        return self.repo_root / "benchmarks" / "sealed_ledger.jsonl"

    def methods_path(self, round_number: int) -> Path:
        return self.repo_root / "benchmarks" / "prior_rounds" / f"methods_{round_label(round_number)}.json"

    @property
    def raw_x_baselines_path(self) -> Path:
        """The interim raw-X settings (``interim_untuned``), scored on a visible val split until the
        round's own file exists."""
        return self.repo_root / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json"

    def raw_x_round_baselines_path(self, round_number: int) -> Path:
        """Round N's raw-X settings, tuned on round N's visible val tabular cohorts."""
        return self.repo_root / "benchmarks" / "prior_rounds" / f"baseline_hparams_raw_x_{round_label(round_number)}.json"

    def preregistration_path(self, round_number: int) -> Path:
        return (self.repo_root / "docs" / "design_notes" / "prior_rounds"
                / f"{round_label(round_number)}_preregistration.md")

    # -- visible artifacts

    @property
    def artifacts(self) -> Path:
        return self.repo_root / "artifacts" / "prior_rounds"

    def split_dir(self, round_number: int | None, split: str) -> Path:
        """Visible directory of a split (the reserve has one for all rounds)."""

        if split == RESERVE:
            return self.artifacts / RESERVE
        return self.artifacts / round_label(round_number) / split

    @property
    def feedback_dir(self) -> Path:
        return self.artifacts / "feedback"

    @property
    def heldout_root(self) -> Path:
        return self.heldout_input_root or (self.repo_root / "artifacts" / "heldout_2026-12-09")

    # -- sealed root

    def require_sealed_root(self) -> Path:
        if self.sealed_root is None:
            raise RoundsError(f"set {ORACLE_ENV} (or --sealed-root)")
        root = Path(self.sealed_root).resolve()
        if root == self.repo_root.resolve() or self.repo_root.resolve() in root.parents:
            raise RoundsError("the sealed root must be outside the repository")
        if not (root / SEALED_MARKER).is_file():
            raise RoundsError(f"{root} has no {SEALED_MARKER} marker")
        base = root / "prior_rounds"
        base.mkdir(parents=True, exist_ok=True)
        if not (base / SEALED_MARKER).is_file():
            (base / SEALED_MARKER).write_text("sealed\n", encoding="utf-8")
        return root

    @property
    def sealed_base(self) -> Path:
        return self.require_sealed_root() / "prior_rounds"

    def sealed_round(self, round_number: int | None) -> Path:
        """``$SEALED/prior_rounds/round_NN`` (or ``reserve`` for ``None``)."""

        return self.sealed_base / (RESERVE if round_number is None else round_label(round_number))

    def heldout_oracle_root(self, arm: str) -> Path:
        """Oracle root of a heldout_bench arm: beside the inputs for visible arms, under the
        sealed root (``heldout_2026-12-09``) for the test arms."""

        if arm in ("validation", "pilot"):
            return self.heldout_root
        return self.require_sealed_root() / "heldout_2026-12-09"

    # -- hooks

    def git_state(self) -> dict[str, Any]:
        if self.git is not None:
            return self.git()
        return default_git_state(self.repo_root, (self.ledger, self.sealed_ledger))

    def is_tracked(self, path: Path) -> bool:
        if self.tracked is not None:
            return self.tracked(path)
        return default_tracked(self.repo_root, path)
