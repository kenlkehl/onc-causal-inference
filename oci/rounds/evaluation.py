"""Scoring of a round's val split, sealed test and reserve runs, unsealing, and folding.

A round's cohorts come from two sources read by one :class:`CompositeReader`: the
tabular cohorts (:class:`oci.rounds.tabular.TabularCohortReader`) and the heldout_bench
program draws of the split's arm (:class:`oci.evaluation.heldout_data.HeldoutInputReader`
with the round's draw prefix; the reserve adds the designed draws of ``test_iid`` and
``test_shift``). Each method predicts only the cohorts of its ``source``. ``evaluate`` and
``seal-run`` first refuse an incomplete split (:func:`oci.rounds.heldout.require_complete`).
Scoring goes
through :func:`oci.evaluation.sealed.seal` with a :class:`RoundRunKind`
(``prior_round_NN_test``, ``prior_reserve_round_NN``), so freezing, the oracle barrier,
the console discipline, and the ledger entry are those of the single-run evaluation;
the protocol check is the round's pre-registration (:mod:`oci.rounds.prereg`).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation import sealed
from oci.evaluation.heldout_data import HeldoutInputReader, load_truths
from oci.evaluation.tiers import TierRegistry
from oci.rounds import heldout, report, state
from oci.rounds.config import (
    RESERVE,
    RESERVE_PREFIX,
    RoundsEnv,
    RoundsError,
    draw_prefix,
    load_program,
    repo_relative,
    reserve_run_kind,
    round_label,
    sha256_bytes,
    test_run_kind,
)
from oci.rounds.tabular import (
    TabularCohortReader,
    TabularOracleBundle,
    load_tabular_truths,
)

#: Rounds modules whose SHA-256 enters a round's sealed ledger entry with the methods' code.
ROUNDS_CODE_FILES = tuple(f"oci/rounds/{name}" for name in (
    "config.py", "evaluation.py", "heldout.py", "methods.py", "prereg.py", "provenance.py", "report.py", "state.py",
    "tabular.py", "unified.py",
))
TIER = {"val": "round_val", "test": "round_test", RESERVE: "round_reserve"}


# ---------------------------------------------------------------------------
# Composite reader and truth


class CompositeReader:
    """Several readers behind the sealed evaluator's reader interface (sources by name)."""

    def __init__(self, parts: Mapping[str, Any]) -> None:
        self.parts = dict(parts)
        self._owner: dict[str, str] = {}
        self._specs: list[Any] | None = None
        arms: list[str] = []
        for reader in self.parts.values():
            arms.extend(reader.arms)
        self.arms = tuple(arms)

    def cohorts(self) -> list[Any]:
        if self._specs is None:
            specs = []
            for name, reader in self.parts.items():
                for spec in reader.cohorts():
                    if spec.cohort_id in self._owner:
                        raise RoundsError(f"cohort {spec.cohort_id} appears in two sources")
                    self._owner[spec.cohort_id] = name
                    specs.append(spec)
            self._specs = specs
        return list(self._specs)

    def part_of(self, spec: Any) -> str:
        self.cohorts()
        return self._owner[spec.cohort_id]

    def inputs(self, spec: Any) -> Any:
        return self.parts[self.part_of(spec)].inputs(spec)

    def manifest(self, arm: str) -> Mapping[str, Any]:
        for reader in self.parts.values():
            if arm in reader.arms:
                return reader.manifest(arm)
        raise KeyError(arm)

    def manifest_sha256(self) -> dict[str, str]:
        return {f"{name}:{key}": value for name, reader in self.parts.items()
                for key, value in reader.manifest_sha256().items()}

    def freeze(self) -> dict[str, str]:
        return {f"{name}:{key}": value for name, reader in self.parts.items()
                for key, value in reader.freeze().items()}

    @property
    def frozen(self) -> bool:
        return all(reader.frozen for reader in self.parts.values())

    def worker_args(self):
        raise RuntimeError("predict each source with its own reader")


def merge_bundles(bundles: Mapping[str, Any]) -> TabularOracleBundle:
    truths, identified, metadata, hashes, overlap, strata = {}, {}, {}, {}, {}, {}
    for name, bundle in bundles.items():
        truths.update(bundle.truths)
        identified.update(bundle.identified)
        metadata.update(bundle.metadata)
        hashes.update({f"{name}:{k}": v for k, v in bundle.hashes.items()})
        overlap.update(getattr(bundle, "overlap", {}) or {})
        for stratum, masks in (getattr(bundle, "equity_strata", {}) or {}).items():
            strata.setdefault(stratum, {}).update(masks)
    return TabularOracleBundle(truths=truths, identified=identified, metadata=metadata, hashes=hashes,
                               overlap=overlap, equity_strata=strata)


# ---------------------------------------------------------------------------
# Run kind


def split_arms(program: Mapping[str, Any], split: str) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """``(arms, program-draw prefixes, include designed draws)`` of a split's heldout part."""

    pools = program["corpus_pools"]
    if split == RESERVE:
        arms = tuple(sorted({pools[RESERVE]["arm"], *pools[RESERVE]["standard_arms"]}))
        return arms, (RESERVE_PREFIX,), bool(pools[RESERVE]["standard_arms"])
    return (pools[split]["arm"],), (), False


class RoundRunKind(sealed.RunKind):
    """One split of one round (``val``, ``test``) or the reserve scored with round N's models."""

    sealed_tiers = frozenset({TIER["test"], TIER[RESERVE]})
    method_code_files = (*sealed.METHOD_CODE_FILES, *ROUNDS_CODE_FILES)

    def __init__(self, env: RoundsEnv, round_number: int, split: str) -> None:
        if split not in TIER:
            raise RoundsError(f"unknown split {split!r}")
        name = {"val": f"prior_round_{int(round_number):02d}_val", "test": test_run_kind(round_number),
                RESERVE: reserve_run_kind(round_number)}[split]
        super().__init__(name)
        self.env = env
        self.round_number = int(round_number)
        self.split = split
        self.seal_event = {"val": "val_sealed", "test": "test_sealed", RESERVE: "reserve_sealed"}[split]
        self.unseal_event = {"val": "val_unsealed", "test": "test_unsealed", RESERVE: "reserve_unsealed"}[split]
        self.unseal_tier = TIER[split]
        self.default_preregistration = env.preregistration_path(round_number)
        self.program, self.program_sha = load_program(env.program_path)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RoundRunKind) and (other.name, other.env.repo_root) == (self.name, self.env.repo_root)

    def __hash__(self) -> int:
        return hash(self.name)

    # -- where things live

    def _scope(self) -> Path:
        return self.env.sealed_round(None if self.split == RESERVE else self.round_number)

    def oracle_data(self, sealed_root: Path) -> Path:
        return self._scope() / "oracle"

    def store_dir(self, sealed_root: Path) -> Path:
        return self._scope() / "sealed_runs" / self.name / "predictions"

    def results_path(self, sealed_root: Path) -> Path:
        return self._scope() / "sealed_results" / f"{self.name}.json"

    def unsealed_dir(self, sealed_root: Path) -> Path:
        return self._scope() / "unsealed" / self.name

    def visible_dir(self) -> Path:
        return self.env.split_dir(None if self.split == RESERVE else self.round_number, self.split)

    def tabular_oracle_root(self) -> Path:
        if self.split == "val":
            return self.visible_dir() / "tabular_oracle"
        return self._scope() / "oracle" / "tabular"

    def paths(self) -> sealed.RunPaths:
        if self.split == "val":
            out = self.visible_dir()
            return sealed.RunPaths(tier=TIER["val"], run_kind=self.name, input_root=out,
                                   oracle_data=self.tabular_oracle_root(), store=out / "predictions",
                                   results=out / "results.json", sealed_root=None, blinded=False)
        root = self.env.require_sealed_root()
        return sealed.RunPaths(tier=TIER[self.split], run_kind=self.name, input_root=self.visible_dir(),
                               oracle_data=self.oracle_data(root), store=self.store_dir(root),
                               results=self.results_path(root), sealed_root=root, blinded=True)

    # -- inputs

    def sources(self) -> dict[str, Any]:
        """The readers of the split's sources that have cohorts to score."""

        sealed_split = self.split != "val"
        parts: dict[str, Any] = {}
        tab = self.visible_dir() / "tabular"
        if (tab / "manifest.json").is_file():
            parts["tabular"] = TabularCohortReader(tab, allow_sealed=sealed_split)
        arms, prefixes, standard = split_arms(self.program, self.split)
        if self.split != RESERVE:
            prefixes = (draw_prefix(self.round_number),)
            counts = heldout.count_split(self.env, self.round_number, self.split)
            wanted = counts["record"] > 0
        else:
            wanted = standard or heldout.count_split(self.env, None, RESERVE)["record"] > 0
        present = tuple(arm for arm in arms if (self.env.heldout_root / arm / "manifest.json").is_file())
        if wanted and present:
            reader = HeldoutInputReader(self.env.heldout_root, present, allow_sealed=sealed_split,
                                        include_prefixes=prefixes, include_standard=standard)
            if reader.cohorts():
                parts["heldout"] = reader
        return parts

    def reader(self, paths: sealed.RunPaths | None = None) -> CompositeReader:
        parts = self.sources()
        if not parts:
            raise RoundsError(f"{self.name}: no generated cohorts to score")
        return CompositeReader(parts)

    def method_specs(self, name: str, specs: Sequence[Any], methods_spec: Mapping[str, Any]) -> Sequence[Any]:
        source = {e["name"]: e.get("source", "heldout") for e in methods_spec.get("methods", [])}.get(name)
        return [s for s in specs if ("tabular" if s.generator == "tabular" else "heldout") == source]

    def load_truths(self, paths: sealed.RunPaths, specs: Sequence[Any], *, frozen_digest: str,
                    verified_digest: str, reader: Any) -> Any:
        bundles: dict[str, Any] = {}
        allow = self.split != "val"
        tab_specs = [s for s in specs if s.generator == "tabular"]
        if tab_specs:
            bundles["tabular"] = load_tabular_truths(self.tabular_oracle_root(), tab_specs,
                                                     frozen_digest=frozen_digest, verified_digest=verified_digest,
                                                     reader=reader, allow_sealed=allow)
        held = [s for s in specs if s.generator != "tabular"]
        by_root: dict[Path, list[Any]] = {}
        for spec in held:
            by_root.setdefault(self.env.heldout_oracle_root(spec.arm), []).append(spec)
        for i, (root, group) in enumerate(sorted(by_root.items(), key=lambda kv: str(kv[0]))):
            bundles[f"heldout{i}" if i else "heldout"] = load_truths(
                root, group, frozen_digest=frozen_digest, verified_digest=verified_digest, reader=reader,
                allow_sealed=allow)
        return merge_bundles(bundles)

    # -- protocol and reports

    def verify_protocol(self, paths, ctx, identities, *, n_boot, arm_manifests):
        from oci.rounds.prereg import verify_round_preregistration

        return verify_round_preregistration(self.env, self.round_number, self.split, ctx, identities,
                                            n_boot=n_boot, arm_manifests=arm_manifests)

    def ledger_fields(self, verified: Mapping[str, Any]) -> dict[str, Any]:
        return {"part_b_sha256": verified["part_b_sha256"], "round": self.round_number, "split": self.split,
                "library_sha256": verified["library_sha256"], "program_sha256": verified["program_sha256"],
                "freeze_sha256": verified["freeze_sha256"]}

    def summarize(self, records, methods_spec, *, n_boot):
        # The designer's paired differences come from the val and test splits only, never the reserve.
        return report.summarize_round(records, methods_spec, n_boot=n_boot, spec_index=heldout.spec_index(self.env),
                                      repo_root=self.env.repo_root, label=self.name,
                                      paired_differences=self.split != RESERVE)

    def markdown(self, summary, *, title):
        return report.markdown_round(summary, title=title)

    def unsealed_report(self, payload, *, n_boot):
        return report.unsealed_report(payload, n_boot=n_boot)


def make_kind(env: RoundsEnv, round_number: int, split: str) -> RoundRunKind:
    kind = RoundRunKind(env, round_number, split)
    return sealed.register_run_kind(kind, replace_existing=True)


# ---------------------------------------------------------------------------
# Prediction


def _source_of(spec: Any) -> str:
    return "tabular" if spec.generator == "tabular" else "heldout"


def scored_method_names(methods_spec: Mapping[str, Any], sources: Sequence[str]) -> list[str]:
    return [e["name"] for e in methods_spec["methods"] if e.get("source", "heldout") in set(sources)]


def predict_sources(env: RoundsEnv, reader: CompositeReader, methods_spec: Mapping[str, Any], store: Path,
                    log: sealed.SealedLog, *, jobs: int = 1, quiet: bool = False) -> list[str]:
    """Predict and freeze every method of every source that has cohorts; returns the method names."""

    from oci.evaluation.sealed_methods import build_method

    names: list[str] = []
    for source, part in reader.parts.items():
        entries = [e for e in methods_spec["methods"] if e.get("source", "heldout") == source]
        if not entries:
            continue
        with sealed._silenced(quiet):
            methods = [build_method(e, repo_root=env.repo_root) for e in entries]
            sealed.predict_methods(part, methods, store, log, entries={e["name"]: e for e in entries}, jobs=jobs)
        names.extend(e["name"] for e in entries)
    return names


def _context(env: RoundsEnv, methods_spec, methods_sha, *, preregistration: Path | None, n_boot: int | None):
    return sealed.SealContext(
        methods_spec=methods_spec, methods_sha256=methods_sha, registry=TierRegistry.load(),
        preregistration=preregistration, ledger=env.ledger, git=env.git_state, tracked=env.is_tracked,
        repo_root=env.repo_root, required_n_boot=n_boot,
    )


def load_round_methods(env: RoundsEnv, round_number: int) -> tuple[dict[str, Any], str]:
    path = env.methods_path(round_number)
    if not path.is_file():
        raise RoundsError(f"no methods file for {round_label(round_number)}; run register first")
    return sealed.load_methods_file(path)


def evaluate_val(env: RoundsEnv, round_number: int, log: sealed.SealedLog, *, jobs: int = 1,
                 n_boot: int | None = None) -> dict[str, Any]:
    program, _ = load_program(env.program_path)
    if not [e for e in state.events(env, "heldout_generated", round_number) if e.get("split") == "val"]:
        raise RoundsError("generate the val split first")
    heldout.require_complete(env, round_number, "val", log)
    methods_spec, methods_sha = load_round_methods(env, round_number)
    from oci.rounds.methods import with_interim_raw_x
    from oci.rounds.prereg import tuning_hint, untuned_baseline_settings

    methods_spec, interim = with_interim_raw_x(env, round_number, methods_spec)
    if interim:
        print(f"note: {repo_relative(env.raw_x_round_baselines_path(round_number), env.repo_root)} does not exist; "
              f"{', '.join(interim)} scores the visible val split with the interim "
              f"{repo_relative(env.raw_x_baselines_path, env.repo_root)}", flush=True)
    untuned = untuned_baseline_settings(env, methods_spec)
    if untuned:  # visible val is scored with interim settings; prereg and seal-run refuse them
        print("note: baseline settings not tuned on validation data (prereg and seal-run refuse them; "
              f"{tuning_hint()}):\n  " + "\n  ".join(untuned), flush=True)
    kind = make_kind(env, round_number, "val")
    paths = kind.paths()
    reader = kind.reader(paths)
    names = predict_sources(env, reader, methods_spec, paths.store, log, jobs=jobs)
    ctx = _context(env, methods_spec, methods_sha, preregistration=None, n_boot=None)
    n_boot = int(n_boot or program["feedback_n_boot"])
    result = sealed.seal(paths, reader, names, ctx, log, n_boot=n_boot, kind=kind)
    state.log_event(env, "val_scored", round_number, results_sha256=result["results_sha256"],
                    prediction_digest=result["prediction_digest"], methods_sha256=methods_sha)
    return result


def seal_run(env: RoundsEnv, round_number: int, split: str, *, jobs: int = 1,
             log: sealed.SealedLog | None = None) -> dict[str, Any]:
    """Sealed scoring of a round's test split or of the reserve with round N's models."""

    if split not in ("test", RESERVE):
        raise RoundsError("seal-run scores the test split or the reserve")
    program, _ = load_program(env.program_path)
    log = log or sealed.SealedLog(sealed=True)
    if split == "test" and not [e for e in state.events(env, "heldout_generated", round_number)
                                if e.get("split") == "test"]:
        raise RoundsError("generate the test split first")
    if split == RESERVE and not state.events(env, "reserve_generated", None):
        raise RoundsError("generate the reserve first")
    prereg = env.preregistration_path(round_number)
    if not prereg.is_file():
        raise RoundsError(f"write and commit the pre-registration first (prereg --round {round_number})")
    if not (env.repo_root / sealed.FREEZE_FILE).is_file():
        raise RoundsError(f"{sealed.FREEZE_FILE} is missing: run `python -m heldout_bench.cli freeze`, commit it, "
                          "and write the pre-registration again before a sealed round run")
    methods_spec, methods_sha = load_round_methods(env, round_number)
    from oci.rounds import provenance
    from oci.rounds.prereg import baseline_settings_note, require_tuned_baseline_settings

    require_tuned_baseline_settings(env, methods_spec, f"a sealed {split} run")
    provenance.evidence(env, round_number, methods_spec)  # before any prediction; Part B is checked when sealing
    heldout.require_complete(env, None if split == RESERVE else round_number, split, log)
    note = baseline_settings_note(env, round_number)
    if note:
        print(note, flush=True)
    kind = make_kind(env, round_number, split)
    paths = kind.paths()
    reader = kind.reader(paths)
    log.emit("cohorts", run_kind=kind.name, cohorts=len(reader.cohorts()), sources=",".join(reader.parts),
             methods_sha256=methods_sha)
    names = predict_sources(env, reader, methods_spec, paths.store, log, jobs=jobs, quiet=True)
    ctx = _context(env, methods_spec, methods_sha, preregistration=prereg, n_boot=int(program["n_boot"]))
    return sealed.seal(paths, reader, names, ctx, log, n_boot=int(program["n_boot"]), kind=kind)


def unseal_round(env: RoundsEnv, round_number: int, log: sealed.SealedLog | None = None) -> Path:
    """Unseal a round's test split (refused unless its sealed run and pre-registration verify)."""

    root = env.require_sealed_root()
    kind = make_kind(env, round_number, "test")
    report_path = sealed.unseal(root, env.ledger, log or sealed.SealedLog(sealed=False), kind=kind)
    visible = env.split_dir(round_number, "test") / "unsealed"
    visible.mkdir(parents=True, exist_ok=True)
    for name in ("report.md", "report.json"):
        shutil.copy2(report_path.parent / name, visible / name)
    return report_path


def unseal_reserve(env: RoundsEnv, *, confirm: bool, log: sealed.SealedLog | None = None) -> Path:
    """Unseal every round's reserve results (only on the user's explicit request)."""

    if not confirm:
        raise RoundsError("the reserve stays sealed until the user asks; pass --confirm-reserve-unseal")
    root = env.require_sealed_root()
    print("WARNING: unsealing the reserve ends its use as an unbiased progress measure; it is unsealed "
          "only on the user's explicit request.", flush=True)
    entries = [e for e in state.ledger(env) if e.get("event") == "reserve_sealed"]
    if not entries:
        raise RoundsError("no sealed reserve runs")
    rounds: list[tuple[int, Mapping[str, Any]]] = []
    verified: dict[str, str] = {}
    for entry in sorted(entries, key=lambda e: int(e["round"])):
        kind = make_kind(env, int(entry["round"]), RESERVE)
        _, payload, _ = sealed.verify_sealed_results(root, env.ledger, kind=kind)
        rounds.append((int(entry["round"]), payload["summary"]))
        verified[kind.name] = entry["sealed_results_sha256"]
    text = report.reserve_trajectory(rounds)
    out = env.sealed_round(None) / "unsealed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    state.log_event(env, "reserve_unsealed", None, runs=verified,
                    report_sha256=sha256_bytes((out / "report.md").read_bytes()))
    print(text, flush=True)
    return out / "report.md"


def unsealed(env: RoundsEnv, round_number: int) -> bool:
    return any(e.get("event") == "test_unsealed" and e.get("run_kind") == test_run_kind(round_number)
               for e in state.ledger(env))


def fold(env: RoundsEnv, round_number: int, log: sealed.SealedLog) -> dict[str, Any]:
    """Copy round N's val and test specs and plugins to ``benchmarks/prior_rounds/burned/round_NN``."""

    if not unsealed(env, round_number):
        raise RoundsError(f"unseal {round_label(round_number)} before folding it")
    target = env.burned_dir / round_label(round_number)
    if target.exists():
        raise RoundsError(f"{repo_relative(target, env.repo_root)} already exists")
    index = []
    for split in ("val", "test"):
        for record in state.spec_records(env, round_number, split):
            sha = record["spec_sha256"]
            specs = target / "specs"
            specs.mkdir(parents=True, exist_ok=True)
            (specs / f"{sha}.json").write_text(json.dumps(record["spec"], indent=1, sort_keys=True) + "\n",
                                               encoding="utf-8")
            if record.get("plugins"):
                state.copy_tree(state.plugin_dir(env, round_number, sha), target / "plugins" / sha)
            index.append({"spec_sha256": sha, "split": split, "kind": record["kind"], "tag": record["tag"],
                          "dl_bucket": record["dl_bucket"], "p_bucket": record["p_bucket"],
                          "plugin_ops": record.get("plugin_ops", [])})
    target.mkdir(parents=True, exist_ok=True)
    data = (json.dumps({"round": int(round_number), "specs": index}, indent=1, sort_keys=True) + "\n").encode()
    (target / "index.json").write_bytes(data)
    state.log_event(env, "folded", round_number, specs=len(index), index_sha256=sha256_bytes(data))
    log.emit("folded", round=int(round_number), specs=len(index), index_sha256=sha256_bytes(data))
    return {"specs": len(index), "path": target}
