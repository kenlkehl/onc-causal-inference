"""A round's pre-registration (``docs/design_notes/prior_rounds/round_NN_preregistration.md``).

``prereg --round N`` writes the file after the test split is generated and the
checkpoints are registered; it must be committed before ``seal-run``. Part A states the
protocol in words; Part B holds one fenced ``json`` block (schema
``oci_prior_round_part_b_v1``)::

    round, n_boot, library_sha256, program_json_sha256, methods_sha256
    primary_interval  "program_level": every endpoint's primary inference uses the
                      program-level interval (oci.rounds.report.PRIMARY_INTERVAL)
    spec_set_sha256   {val, test}: SHA-256 of the sorted spec hashes of each split
    spec_counts       {val_tabular, val_record, test_tabular, test_record}
    checkpoint_sha256 {method: checkpoint} of the methods scored on the test split
    manifest_sha256   {source:arm: manifest.json} of the test split's inputs
    file_sha256       {path: file}: program.json, the library, the methods file, every
                      baseline-settings file, and heldout_bench/FREEZE.json when it exists
    reserve           null, or {spec_set_sha256, spec_counts, checkpoint_sha256,
                      manifest_sha256, context_sizes} of the reserve as generated at writing time
    completeness      {test, reserve}: the counts of :func:`oci.rounds.heldout.split_completeness`
                      (the reserve's null when it is not generated)
    baseline_settings {context_sizes: {source: sizes}, files: {path: {status, infeasible_splits}}}:
                      each referenced baseline-settings file's tuning status and the
                      ``baseline:stage:nN`` cells whose tree stages cannot split at the sizes scored
                      (:func:`oci.evaluation.cate_baselines.split_feasibility`)
    baseline_provenance {schema_version, grid, grid_sha256, files: {path: {suite, source,
                      provenance, provenance_sha256, settings_sha256, report_sha256, and the
                      inputs: round, split, manifest_sha256 (tabular suites) or
                      designed_inputs_sha256 (heldout suites)}}}: the verified tuning provenance of
                      every referenced baseline-settings file (:func:`oci.rounds.provenance.evidence`)

``prereg`` refuses a registration whose checkpoints were not trained on the frozen round
library (the ledger's ``library_matches``), an incomplete test split, a generated but
incomplete reserve, and baseline settings that are not tuned: every baseline-settings file the methods file
references must have ``"status": "validation_tuned"`` (:func:`require_tuned_baseline_settings`,
as the single sealed run requires; ``scripts/tune_cate_baselines.py`` with
:data:`TUNING_GRID` on visible validation data writes such files), and an installed
provenance record that ties the file to this round's visible val tabular manifest (the
raw-X suite) or to the validation arm's designed draws (the heldout suites), the approved
grid at its current SHA-256, and the installed file's SHA-256
(:mod:`oci.rounds.provenance`). :func:`verify_round_preregistration` is the sealed
evaluator's protocol check for the round kinds: it refuses unless every hash matches the
run, the registration records checkpoints trained on the frozen round library, the split's completeness counts match Part B, Part B names the program-level interval
as primary, every baseline-settings file is ``validation_tuned``, and the provenance
evidence recomputed now equals Part B's ``baseline_provenance`` (a sealed run also needs
``heldout_bench/FREEZE.json``, and every scored heldout_bench arm's manifest must carry
it). Tree stages that cannot split at the scored context sizes are not refused:
``prereg`` and ``seal-run`` print a note, and Part A lists them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation import sealed
from oci.rounds import heldout, provenance, state
from oci.rounds.config import (
    KINDS,
    RESERVE,
    RoundsEnv,
    RoundsError,
    load_program,
    repo_relative,
    round_label,
    sha256_bytes,
    sha256_file,
)
from oci.rounds.provenance import TUNING_GRID
from oci.rounds.report import PRIMARY_INTERVAL

PART_B_SCHEMA = "oci_prior_round_part_b_v1"
PART_B_SECTIONS = ("checkpoint_sha256", "file_sha256", "manifest_sha256")
SPLIT_KEYS = ("spec_set_sha256", "spec_counts", "checkpoint_sha256", "manifest_sha256")


def _spec_hashes(env: RoundsEnv, round_number: int | None, split: str) -> list[dict[str, Any]]:
    return state.spec_records(env, round_number, heldout.split_stage(round_number, split))


def spec_set(env: RoundsEnv, round_number: int | None, split: str) -> tuple[str, dict[str, int]]:
    """``(SHA-256 of the sorted spec hashes, counts per kind)`` of a split (or the reserve)."""

    records = _spec_hashes(env, round_number, split)
    digest = sha256_bytes("\n".join(sorted(r["spec_sha256"] for r in records)).encode("utf-8"))
    return digest, {kind: sum(r["kind"] == kind for r in records) for kind in KINDS}


def _scored_checkpoints(methods_spec: Mapping[str, Any], sources: Sequence[str]) -> dict[str, str]:
    return {str(e["name"]): str(e["checkpoint_sha256"]) for e in methods_spec.get("methods", [])
            if e.get("source", "heldout") in set(sources) and e.get("checkpoint_sha256")}


def _split_block(env: RoundsEnv, round_number: int, split: str, methods_spec: Mapping[str, Any]) -> dict[str, Any]:
    from oci.rounds.evaluation import CompositeReader, make_kind

    kind = make_kind(env, round_number, split)
    parts = kind.sources()
    if not parts:
        raise RoundsError(f"{kind.name}: no generated cohorts")
    digest, counts = spec_set(env, None if split == RESERVE else round_number, split)
    return {
        "spec_set_sha256": digest,
        "spec_counts": counts,
        "checkpoint_sha256": _scored_checkpoints(methods_spec, list(parts)),
        "manifest_sha256": CompositeReader(parts).manifest_sha256(),
        "context_sizes": {source: sorted({int(spec.n_ctx) for spec in reader.cohorts()})
                          for source, reader in parts.items()},
    }


def baseline_settings_report(env: RoundsEnv, methods_spec: Mapping[str, Any],
                             context_sizes: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """Each baseline-settings file's tuning status and the tree stages that cannot split at the
    context sizes of the sources whose baseline suites use it (``baseline:stage:nN``)."""

    from oci.evaluation.cate_baselines import infeasible_splits, load_baseline_spec

    root = env.repo_root
    files: dict[str, dict[str, Any]] = {}
    for entry in methods_spec.get("methods", []):
        if entry.get("kind") != "baselines" or not entry.get("spec"):
            continue
        sizes = context_sizes.get(str(entry.get("source", "heldout")))
        if not sizes:
            continue
        path = Path(entry["spec"]) if Path(entry["spec"]).is_absolute() else root / entry["spec"]
        spec, _ = load_baseline_spec(path)
        rel = repo_relative(path, root)
        record = files.setdefault(rel, {"status": str(spec.get("status", "unspecified")), "infeasible_splits": []})
        record["infeasible_splits"] = sorted(set(record["infeasible_splits"]) | set(infeasible_splits(spec, sizes)))
    sizes_out = {str(k): sorted({int(n) for n in v}) for k, v in context_sizes.items() if v}
    return {"context_sizes": dict(sorted(sizes_out.items())), "files": dict(sorted(files.items()))}


def untuned_baseline_settings(env: RoundsEnv, methods_spec: Mapping[str, Any]) -> list[str]:
    """``method: path has status S`` for every baseline-settings file the methods file references
    whose ``status`` is not ``validation_tuned`` (all sources, as the single sealed run checks)."""

    lines = []
    for name, path in sealed._referenced_spec_files(methods_spec, env.repo_root).items():
        rel = repo_relative(Path(path), env.repo_root)
        if not Path(path).is_file():
            lines.append(f"{name}: {rel} does not exist")
            continue
        status = json.loads(Path(path).read_text(encoding="utf-8")).get("status")
        if status != sealed.TUNED_SETTINGS_STATUS:
            lines.append(f"{name}: {rel} has status {status!r}")
    return lines


def tuning_hint() -> str:
    return (f"tune them on visible validation data with `python scripts/tune_cate_baselines.py run --grid "
            f"{TUNING_GRID}` (docs/prior_rounds.md, \"Baseline settings\") and install the selected files "
            "with their provenance records")


def require_tuned_baseline_settings(env: RoundsEnv, methods_spec: Mapping[str, Any], what: str) -> None:
    """Refuse unless every referenced baseline-settings file is ``validation_tuned``."""

    lines = untuned_baseline_settings(env, methods_spec)
    if lines:
        raise RoundsError(f"{what} needs baseline settings with status {sealed.TUNED_SETTINGS_STATUS!r}: "
                          + "; ".join(lines) + f"; {tuning_hint()}")


def unresolved_baseline_settings(report: Mapping[str, Any] | None) -> list[str]:
    """One line per baseline-settings file that is not ``validation_tuned`` or has stages that cannot split."""

    lines = []
    for rel, record in ((report or {}).get("files") or {}).items():
        issues = []
        if record.get("status") != "validation_tuned":
            issues.append(f"status {record.get('status')}")
        cells = list(record.get("infeasible_splits") or [])
        if cells:
            issues.append(f"{len(cells)} stage/context-size cells cannot split ({', '.join(cells)})")
        if issues:
            lines.append(f"{rel}: " + "; ".join(issues))
    return lines


UNRESOLVED_NOTE = "note: baseline settings with tree stages that cannot split at the scored context sizes:"


def baseline_settings_note(env: RoundsEnv, round_number: int) -> str | None:
    """The console note of unresolved baseline settings, from round N's committed Part B."""

    path = env.preregistration_path(round_number)
    if not path.is_file():
        return None
    try:
        block = read_part_b(path)
    except RoundsError:
        return None
    lines = unresolved_baseline_settings(block.get("baseline_settings"))
    if not lines:
        return None
    return f"{UNRESOLVED_NOTE}\n  " + "\n  ".join(lines)


def _file_hashes(env: RoundsEnv, round_number: int, methods_spec: Mapping[str, Any]) -> dict[str, str]:
    root = env.repo_root
    paths = [env.program_path, env.library_path(round_number), env.methods_path(round_number)]
    paths += list(sealed._referenced_spec_files(methods_spec, root).values())
    freeze = root / sealed.FREEZE_FILE
    if freeze.is_file():
        paths.append(freeze)
    out: dict[str, str] = {}
    for path in paths:
        rel = repo_relative(Path(path), root)
        if Path(rel).is_absolute():
            raise RoundsError(f"{path} is outside the repository")
        out[rel] = sha256_file(path)
    return dict(sorted(out.items()))


def _registered_methods(env: RoundsEnv, round_number: int) -> tuple[dict[str, Any], str]:
    from oci.rounds.evaluation import load_round_methods

    methods_spec, methods_sha = load_round_methods(env, round_number)
    entry = state.last_event(env, "checkpoints_registered", round_number)
    if entry is None or entry.get("methods_sha256") != methods_sha:
        raise RoundsError(f"the {round_label(round_number)} methods file differs from its registration; "
                          f"run register --round {round_number} again")
    return methods_spec, methods_sha


def registration_matches_library(env: RoundsEnv, round_number: int) -> bool:
    """Whether round N's last registration recorded checkpoints trained on the frozen round library."""

    entry = state.last_event(env, "checkpoints_registered", round_number)
    return entry is not None and entry.get("library_matches") is True


def part_b(env: RoundsEnv, round_number: int) -> dict[str, Any]:
    """The Part B block of round N as the repository and the sealed root stand now."""

    program, program_sha = load_program(env.program_path)
    _, library_sha, _ = state.read_library(env, round_number)
    if state.frozen_library(env, round_number)["library_sha256"] != library_sha:
        raise RoundsError(f"the {round_label(round_number)} library changed after it was frozen")
    methods_spec, methods_sha = _registered_methods(env, round_number)
    if not registration_matches_library(env, round_number):
        raise RoundsError(f"the {round_label(round_number)} registration does not record checkpoints trained on "
                          f"the frozen round library; register --round {round_number} with such checkpoints")
    require_tuned_baseline_settings(env, methods_spec, "a pre-registration")
    tuning_provenance = provenance.evidence(env, round_number, methods_spec)
    generated = {e.get("split") for e in state.events(env, "heldout_generated", round_number)}
    if "test" not in generated:
        raise RoundsError("generate the test split first")
    test_complete = heldout.require_complete(env, round_number, "test")
    val_digest, val_counts = spec_set(env, round_number, "val")
    test = _split_block(env, round_number, "test", methods_spec)
    reserve = reserve_complete = None
    if state.events(env, "reserve_generated", None):
        reserve_complete = heldout.require_complete(env, None, RESERVE)
        reserve = _split_block(env, round_number, RESERVE, methods_spec)
    sizes: dict[str, set[int]] = {}
    for block in (test, reserve or {}):
        for source, values in (block.get("context_sizes") or {}).items():
            sizes.setdefault(source, set()).update(values)
    return {
        "schema_version": PART_B_SCHEMA,
        "round": int(round_number),
        "n_boot": int(program["n_boot"]),
        "library_sha256": library_sha,
        "program_json_sha256": program_sha,
        "methods_sha256": methods_sha,
        "primary_interval": PRIMARY_INTERVAL,
        "spec_set_sha256": {"val": val_digest, "test": test["spec_set_sha256"]},
        "spec_counts": {**{f"val_{k}": v for k, v in val_counts.items()},
                        **{f"test_{k}": v for k, v in test["spec_counts"].items()}},
        "checkpoint_sha256": test["checkpoint_sha256"],
        "manifest_sha256": test["manifest_sha256"],
        "file_sha256": _file_hashes(env, round_number, methods_spec),
        "reserve": reserve,
        "completeness": {"test": test_complete["counts"],
                         "reserve": None if reserve_complete is None else reserve_complete["counts"]},
        "baseline_settings": baseline_settings_report(env, methods_spec, sizes),
        "baseline_provenance": tuning_provenance,
    }


def _part_a(round_number: int, program: Mapping[str, Any], methods_spec: Mapping[str, Any],
            block: Mapping[str, Any]) -> list[str]:
    from oci.rounds.report import round_models

    models = round_models(methods_spec)
    comparators = methods_spec.get("comparators") or {}
    lines = [
        f"# Prior rounds: {round_label(round_number)} pre-registration",
        "",
        ("Written by `python -m oci.rounds prereg`; the protocol is "
         "`docs/design_notes/prior_rounds_protocol.md`. Commit this file before "
         f"`python -m oci.rounds seal-run --round {int(round_number)} --split test`."),
        "",
        "## Part A: endpoints",
        "",
        (f"Each source's cohorts are scored on the true ITE of primary cells with {int(program['n_boot'])} "
         "bootstrap replicates. Primary inference for every endpoint below (its interval, p-value, and "
         "Holm adjustment) uses the program-level interval (Part B `primary_interval`: "
         f"`{PRIMARY_INTERVAL}`), which resamples programs and then the patient worlds within each: a "
         "record program's cohorts on every heldout_bench world count as one program, and tabular specs "
         "keep their spec cluster. Every p-value is two-sided: twice the smaller share of bootstrap "
         "replicates on either side of the null value. The program-level p-values of the endpoints below are "
         "Holm-adjusted together, and an endpoint with fewer than two programs has no interval or p-value and "
         "stays out of the adjustment. The two-stage cluster-bootstrap interval (cluster: the spec for tabular cohorts, the "
         "patient world for heldout_bench cohorts) is reported as a secondary interval, conditional on the "
         "split's programs, with its own Holm family."),
        "",
    ]
    for source, entry in models.items():
        if not entry["current"]:
            continue
        lines.append(f"- `{source}` cohorts (comparator `{comparators.get(source)}`):")
        for model in entry["current"]:
            lines.append(f"  - `E1:{model}`: `pooled_het_skill` against 0; `E2:{model}`: paired "
                         "`pooled_het_skill` minus the comparator's, against 0.")
        for current, previous in entry["pairs"]:
            lines.append(f"  - `G1:{current}-{previous}`: paired `pooled_het_skill` difference; "
                         f"`G2:{current}-{previous}`: paired `cate_rmse` difference.")
    lines += [
        "",
        ("Secondary breakdowns per source by tag, description-length bucket, P bucket, and context size, "
         "and the in-prior versus held-out CATE RMSE gap, are reported without adjustment."),
        "",
        f"The test split holds {block['spec_counts']['test_tabular']} tabular and "
        f"{block['spec_counts']['test_record']} record specs; the reserve is "
        + ("pinned below." if block.get("reserve") else "not generated, so this round scores no reserve run."),
        "",
        ("Each sealed run refuses a split whose generated cohorts do not account for every assigned spec "
         "(Part B `completeness`). Specs whose every context is unusable under the pre-specified rule are "
         "counted as degenerate and not scored."),
        "",
        (f"Every baseline-settings file is tuned on visible validation data (status "
         f"`{sealed.TUNED_SETTINGS_STATUS}`; `prereg` and `seal-run` refuse other settings); Part B "
         "pins each file's SHA-256. Part B `baseline_provenance` pins each file's tuning provenance: the raw-X "
         "settings were selected on this round's visible val tabular cohorts and the heldout suites' settings on "
         f"the validation arm's designed draws, with `{TUNING_GRID}` at the recorded SHA-256; the sealed runs "
         "refuse when the recomputed evidence differs."),
        "",
        ("The paired differences by group in the prior designer's feedback (each current model minus the "
         "source's comparator forest, and minus the previous round's model) are exploratory and are not "
         "endpoints."),
        "",
    ]
    unresolved = unresolved_baseline_settings(block.get("baseline_settings"))
    if unresolved:
        lines += ["Baseline settings with tree stages that cannot split at the scored context sizes "
                  "(at writing time; these stages fit no split there):", ""]
        lines += [f"- {line}" for line in unresolved] + [""]
    return lines


def write_prereg(env: RoundsEnv, round_number: int, log: sealed.SealedLog | None = None) -> Path:
    """Write round N's pre-registration (refused once any of its sealed runs exists)."""

    log = log or sealed.SealedLog(sealed=True)
    for event in ("test_sealed", "reserve_sealed"):
        if any(e.get("round") == int(round_number) for e in state.events(env, event)):
            raise RoundsError(f"{round_label(round_number)} already has a sealed run; its pre-registration is fixed")
    program, _ = load_program(env.program_path)
    block = part_b(env, round_number)
    methods_spec, _ = _registered_methods(env, round_number)
    lines = _part_a(round_number, program, methods_spec, block)
    lines += ["## Part B: pinned hashes", "", "```json", json.dumps(block, indent=1, sort_keys=True), "```", ""]
    path = env.preregistration_path(round_number)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    part_b_sha = sealed._sha256_json(block)
    state.log_event(env, "prereg_written", round_number, part_b_sha256=part_b_sha,
                    preregistration_sha256=sha256_file(path), reserve=block["reserve"] is not None,
                    freeze_recorded=sealed.FREEZE_FILE in block["file_sha256"])
    log.emit("preregistration written", path=repo_relative(path, env.repo_root), part_b_sha256=part_b_sha,
             reserve=block["reserve"] is not None)
    unresolved = unresolved_baseline_settings(block.get("baseline_settings"))
    if unresolved:
        print(f"{UNRESOLVED_NOTE}\n  " + "\n  ".join(unresolved), flush=True)
    if sealed.FREEZE_FILE not in block["file_sha256"]:
        print(f"note: {sealed.FREEZE_FILE} is missing; sealed runs refuse until `python -m heldout_bench.cli "
              "freeze` is run and committed, and the pre-registration is written again.", flush=True)
    return path


def read_part_b(path: Path) -> dict[str, Any]:
    try:
        block = sealed.parse_part_b(Path(path).read_text(encoding="utf-8"), schema=PART_B_SCHEMA,
                                    sections=PART_B_SECTIONS)
    except sealed.SealedRunError as exc:
        raise RoundsError(str(exc)) from None
    reserve = block.get("reserve")
    if reserve is not None and not (isinstance(reserve, Mapping) and set(SPLIT_KEYS) <= set(reserve)):
        raise RoundsError("Part B reserve must be null or give " + ", ".join(SPLIT_KEYS))
    return block


def _refuse(message: str) -> None:
    raise sealed.SealedRunError(message)


def verify_round_preregistration(
    env: RoundsEnv,
    round_number: int,
    split: str,
    ctx: sealed.SealContext,
    identities: Mapping[str, Mapping[str, Any]],
    *,
    n_boot: int,
    arm_manifests: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Refuse unless round N's committed Part B matches this sealed run (``test`` or the reserve)."""

    if ctx.preregistration is None:
        _refuse("a sealed round run needs its pre-registration")
    try:
        block = read_part_b(Path(ctx.preregistration))
    except RoundsError as exc:
        _refuse(str(exc))
    root = env.repo_root
    freeze_path = root / sealed.FREEZE_FILE
    if not freeze_path.is_file():
        _refuse(f"{sealed.FREEZE_FILE} is missing: run `python -m heldout_bench.cli freeze`, commit it, and write "
                "the pre-registration again before a sealed round run")
    if block.get("round") != int(round_number):
        _refuse(f"the pre-registration is for round {block.get('round')}, not {int(round_number)}")
    if block.get("n_boot") != int(n_boot):
        _refuse(f"the pre-registration fixes n_boot={block.get('n_boot')}; got {int(n_boot)}")
    _, library_sha, _ = state.read_library(env, round_number)
    entry = state.frozen_library(env, round_number)
    if not (block.get("library_sha256") == library_sha == entry["library_sha256"]):
        _refuse("the library differs from the frozen library or from Part B")
    _, program_sha = load_program(env.program_path)
    if block.get("program_json_sha256") != program_sha:
        _refuse("program.json differs from Part B")
    if block.get("methods_sha256") != ctx.methods_sha256:
        _refuse("the methods file differs from Part B")
    if not registration_matches_library(env, round_number):
        _refuse("the registration does not record checkpoints trained on the frozen round library")
    if block.get("primary_interval") != PRIMARY_INTERVAL:
        _refuse(f"Part B names primary interval {block.get('primary_interval')!r}, not {PRIMARY_INTERVAL!r}; "
                "write the pre-registration again")

    files = dict(block["file_sha256"])
    if sealed.FREEZE_FILE not in files:
        _refuse(f"Part B does not record {sealed.FREEZE_FILE}; write the pre-registration again after the freeze")
    required = [env.program_path, env.library_path(round_number), env.methods_path(round_number)]
    required += list(sealed._referenced_spec_files(ctx.methods_spec, root).values())
    missing = sorted(rel for rel in (repo_relative(Path(p), root) for p in required) if rel not in files)
    if missing:
        _refuse(f"Part B does not record {missing}")
    for rel, sha in sorted(files.items()):
        path = root / rel
        if not path.is_file():
            _refuse(f"Part B records {rel}, which does not exist")
        if sha256_file(path) != sha:
            _refuse(f"{rel} differs from its Part B SHA-256")
    untuned = untuned_baseline_settings(env, ctx.methods_spec)
    if untuned:
        _refuse(f"baseline settings must have status {sealed.TUNED_SETTINGS_STATUS!r}: " + "; ".join(untuned))
    pinned_provenance = block.get("baseline_provenance")
    if not isinstance(pinned_provenance, Mapping):
        _refuse("Part B records no baseline_provenance; write the pre-registration again")
    try:
        current_provenance = provenance.evidence(env, round_number, ctx.methods_spec)
    except RoundsError as exc:
        _refuse(str(exc))
    if current_provenance != dict(pinned_provenance):
        pinned_files = dict(pinned_provenance.get("files") or {})
        changed = sorted(k for k in set(pinned_files) | set(current_provenance["files"])
                         if pinned_files.get(k) != current_provenance["files"].get(k))
        _refuse(f"the baseline settings' tuning provenance differs from Part B ({changed or 'grid'}); "
                "write the pre-registration again")

    if split == RESERVE:
        pinned = block.get("reserve")
        if pinned is None:
            _refuse("the pre-registration pins no reserve; the reserve was generated after it was written")
        scope: int | None = None
    else:
        pinned = {"spec_set_sha256": block["spec_set_sha256"].get("test"),
                  "checkpoint_sha256": block["checkpoint_sha256"], "manifest_sha256": block["manifest_sha256"]}
        scope = int(round_number)
        if spec_set(env, scope, "val")[0] != block["spec_set_sha256"].get("val"):
            _refuse("the val specs differ from Part B")
    if spec_set(env, scope, split)[0] != pinned["spec_set_sha256"]:
        _refuse(f"the {split} specs differ from Part B")
    pinned_complete = (block.get("completeness") or {}).get("reserve" if split == RESERVE else "test")
    if pinned_complete is None:
        _refuse(f"Part B records no completeness counts for the {split} split; write the pre-registration again")
    current_complete = heldout.split_completeness(env, scope, split)
    if not current_complete["complete"] or current_complete["counts"] != dict(pinned_complete):
        _refuse(f"the {split} split's completeness differs from Part B")

    from oci.rounds.evaluation import CompositeReader, make_kind

    parts = make_kind(env, round_number, split).sources()
    current = CompositeReader(parts).manifest_sha256() if parts else {}
    if current != dict(pinned["manifest_sha256"]):
        changed = sorted(set(current) ^ set(pinned["manifest_sha256"])
                         | {k for k in current if pinned["manifest_sha256"].get(k) != current[k]})
        _refuse(f"input manifests differ from Part B: {changed} (later draws re-finalize an arm's manifest; "
                "seal a round's runs before generating the next round's test split)")

    scored = {name: str(i["checkpoint_sha256"]) for name, i in identities.items() if i.get("checkpoint_sha256")}
    recorded = dict(pinned["checkpoint_sha256"])
    if set(scored) != set(recorded):
        _refuse(f"Part B records checkpoints for {sorted(recorded)} but the run scores {sorted(scored)}")
    wrong = sorted(name for name, sha in scored.items() if recorded[name] != sha)
    if wrong:
        _refuse(f"checkpoint SHA-256 differs from Part B for {wrong}")

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    heldout_arms = set(parts["heldout"].arms) if "heldout" in parts else set()
    unfrozen = sorted(arm for arm, manifest in (arm_manifests or {}).items()
                      if arm in heldout_arms and manifest.get("freeze") != freeze)
    if unfrozen:
        _refuse(f"heldout_bench arms {unfrozen} were not generated under {sealed.FREEZE_FILE}")
    return {"part_b_sha256": sealed._sha256_json(dict(block)), "library_sha256": library_sha,
            "program_sha256": program_sha, "freeze_sha256": files[sealed.FREEZE_FILE]}


__all__ = [
    "PART_B_SCHEMA",
    "PART_B_SECTIONS",
    "TUNING_GRID",
    "baseline_settings_note",
    "baseline_settings_report",
    "part_b",
    "read_part_b",
    "require_tuned_baseline_settings",
    "spec_set",
    "unresolved_baseline_settings",
    "untuned_baseline_settings",
    "verify_round_preregistration",
    "write_prereg",
]
