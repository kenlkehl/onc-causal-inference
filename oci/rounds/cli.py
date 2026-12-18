"""``python -m oci.rounds``: the prior rounds (library freeze, held-out specs, sealed scoring).

Commands (protocol: ``docs/design_notes/prior_rounds_protocol.md``)::

    status
    library check --round N            library freeze --round N
    library profile --round N [--library [LABEL=]PATH ...] [--against M] [--rich-cache-dir DIR] [--jobs J]
    library optimize --round N [--jobs J] [--verify] [--fresh]
    library reset --round N --confirm-reset
    heldout submit --round N --kind tabular|record --tag TAG FILE [--plugins DIR]
    heldout remaining --round N        heldout close --round N [--allow-short]
    heldout reset --round N --confirm-reset
    generate --round N --split val|test [--part all|tabular|heldout]
    register --round N --tabular RUN [--multimodal RUN]
    evaluate --round N [--split val]
    prereg --round N
    seal-run --round N --split test|reserve
    unseal --round N                   unseal --reserve --confirm-reserve-unseal
    fold --round N
    reserve submit|remaining|close|generate [--part all|tabular|heldout]
    reserve reset --confirm-reset
    report [--audience user|designer|challenger] [--round N]
    barrier selftest [--model M]
    barrier run --role heldout-challenger|reserve-author|prior-designer [--round N] [--model M]
    barrier apply --round N            barrier clean --role ROLE [--round N]

Everything that touches sealed material prints counts and hashes only. ``library profile``
(:mod:`oci.rounds.profile`) prints aggregates, hashes, and paths; its JSON and Markdown files hold
expression structures and are designer material. ``library optimize`` exports an input bundle and
runs the deterministic library update (:mod:`oci.rounds.optimizer`) as a subprocess without the
sealed root or the barrier workspace in its environment; it prints aggregates, hashes, and
paths, and its decision and proposal files are designer material. The barrier commands
run the prior designer, held-out challenger, and reserve author as clean-room Claude Code
sessions (:mod:`oci.rounds.barriers`); ``barrier exec`` is the clean rooms' ``./run`` wrapper.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from oci.evaluation.sealed import SealedLog, SealedOutputError, SealedRunError
from oci.rounds import heldout, state
from oci.rounds.config import (
    KINDS,
    RESERVE,
    RoundsEnv,
    RoundsError,
    load_program,
    repo_relative,
    round_label,
    sha256_bytes,
)

# ---------------------------------------------------------------------------
# status


def _rounds_in_ledger(entries: Sequence[dict[str, Any]]) -> list[int]:
    return sorted({int(e["round"]) for e in entries if isinstance(e.get("round"), int)})


def status(env: RoundsEnv, log: SealedLog) -> None:
    raw = state.ledger(env)
    entries = state.effective_ledger(env)
    program_sha = sha256_bytes(env.program_path.read_bytes()) if env.program_path.is_file() else "-"
    log.emit("program", sha256=program_sha[:16], ledger_entries=len(raw))

    def resets(event: str, scope: int | str) -> int:
        return sum(1 for e in raw if e.get("event") == event and e.get("round") == scope)

    def has(event: str, scope: int | str, **match: Any) -> bool:
        return any(e.get("event") == event and e.get("round") == scope and all(e.get(k) == v for k, v in match.items())
                   for e in entries)

    def submitted(event: str, scope: int | str, kind: str) -> tuple[int, int]:
        rows = [e for e in entries if e.get("event") == event and e.get("round") == scope and e.get("kind") == kind]
        return len(rows), sum(1 for e in rows if e.get("accepted"))

    for n in _rounds_in_ledger(entries):
        frozen = [e for e in entries if e.get("event") == "library_frozen" and e.get("round") == n]
        tab, tab_ok = submitted("heldout_submitted", n, "tabular")
        rec, rec_ok = submitted("heldout_submitted", n, "record")
        generated = sorted({e.get("split") for e in entries if e.get("event") == "heldout_generated"
                            and e.get("round") == n})
        log.emit(
            round_label(n),
            library=frozen[-1]["library_sha256"][:16] if frozen else "-",
            tabular_submitted=tab, tabular_accepted=tab_ok, record_submitted=rec, record_accepted=rec_ok,
            closed=has("heldout_closed", n), generated=",".join(generated) or "-",
            resets=resets("heldout_reset", n), library_resets=resets(state.LIBRARY_RESET_EVENT, n),
            registered=has("checkpoints_registered", n), val_scored=has("val_scored", n),
            prereg=has("prereg_written", n), test_sealed=has("test_sealed", n),
            reserve_sealed=has("reserve_sealed", n),
            test_unsealed=any(e.get("event") == "test_unsealed" and e.get("run_kind") == f"prior_round_{n:02d}_test"
                              for e in entries),
            folded=has("folded", n),
        )
    tab, tab_ok = submitted("reserve_submitted", RESERVE, "tabular")
    rec, rec_ok = submitted("reserve_submitted", RESERVE, "record")
    log.emit(
        "reserve",
        tabular_submitted=tab, tabular_accepted=tab_ok, record_submitted=rec, record_accepted=rec_ok,
        closed=has("reserve_closed", RESERVE), generated=has("reserve_generated", RESERVE),
        resets=resets("reserve_reset", RESERVE),
        sealed_runs=sum(1 for e in entries if e.get("event") == "reserve_sealed"),
        unsealed=has("reserve_unsealed", RESERVE),
    )


# ---------------------------------------------------------------------------
# library


def training_library(path: Path) -> Any:
    """The library as the training prior loads it (only the plugins it declares registered)."""

    from oci.tabular_pfn.program_prior import LibraryError, load_library

    try:
        return load_library(path, use_cache=False)
    except LibraryError as exc:
        raise RoundsError(f"the training prior rejects the library: {exc}") from None


def library_check(env: RoundsEnv, round_number: int, *, quantile_samples: int | None, small_p_draws: int) -> None:
    """Validate a library file and print its hashes, DL percentiles, and small-P fractions
    (the library is visible; nothing here is sealed)."""

    import causal_programs as cp

    log = SealedLog(sealed=False)
    program, _ = load_program(env.program_path)
    _, sha, path = state.read_library(env, round_number)
    frozen = state.last_event(env, "library_frozen", round_number)
    from . import unified
    with state.library_grammar(env, round_number, frozen=False) as (grammar, _):
        log.emit("library ok", path=repo_relative(path, env.repo_root), sha256=sha,
                 grammar_sha256=unified.digest(grammar) if isinstance(grammar, unified.UnifiedPrior) else cp.grammar_sha256(grammar),
                 regimes=len(getattr(grammar,"regimes",())), macros=len(getattr(grammar,"macros",())),
                 frozen="-" if frozen is None else ("matches" if frozen["library_sha256"] == sha else "CHANGED"))
        settings = json.loads(json.dumps(program))
        if quantile_samples:
            settings["novelty"]["quantile_samples"] = int(quantile_samples)
        limits = state.compute_thresholds(grammar, settings, sha)
    for measure in ("full", "mechanism"):
        values = {k: v for k, v in limits[measure].items() if k.startswith("p")}
        log.emit(f"dl_{measure}_bits", samples=limits["samples"],
                 **{k: f"{float(v):.1f}" for k, v in sorted(values.items(), key=lambda kv: float(kv[0][1:]))})
    library = training_library(path)
    log.emit("training prior ok", plugin_ops=len(getattr(library,"plugin_ops",())))
    _emit_profile_status(env, round_number, path, log)
    if small_p_draws <= 0:
        return
    from oci.tabular_pfn.presets import PRESETS
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.program_prior import library_small_p_fractions

    preset = f"SparseTabularCausalPFN_programs_round{int(round_number):02d}"
    if isinstance(library, unified.UnifiedPrior):
        preset = "SparseTabularCausalPFN"
    prior = (PriorConfig(**{**PRESETS[preset]["prior"], "library_path": str(path)}) if preset in PRESETS
             else PriorConfig(library_path=str(path)))
    fractions = library_small_p_fractions(library, prior, n=int(small_p_draws),
                                          seed=int(program["novelty"]["quantile_seed"]))
    log.emit("small_p", prior=preset if preset in PRESETS else "PriorConfig_defaults", draws=fractions["n"],
             p_le_5=f"{fractions['p_le_5']:.3f}",
             p_le_10=f"{fractions['p_le_10']:.3f}",
             targets=",".join(f"{k}={v}" for k, v in sorted(fractions["targets"].items())))


def profile_dir(env: RoundsEnv, round_number: int) -> Path:
    from oci.rounds.profile import PROFILE_DIR

    return env.repo_root / PROFILE_DIR / round_label(round_number)


def _emit_profile_status(env: RoundsEnv, round_number: int, path: Path, log: SealedLog) -> None:
    """Whether the saved profile of the round's library still describes it (hashes only)."""

    from oci.rounds import profile as prof

    saved = profile_dir(env, round_number) / f"{round_label(round_number)}.json"
    from . import unified
    lib = training_library(path)
    if isinstance(lib, unified.UnifiedPrior):
        try:
            problems = unified.check_profile(json.loads(saved.read_text()), lib) if saved.exists() else ["missing"]
        except (OSError, ValueError, RoundsError, prof.ProfileError) as exc:
            problems = [f"unreadable unified profile ({exc})"]
        log.emit("profile",status=", ".join(problems) or "current")
        return
    if not saved.is_file():
        log.emit("profile", status="missing", path=repo_relative(saved, env.repo_root))
        return
    try:
        policy, policy_sha = prof.load_policy(env.repo_root / prof.POLICY_PATH)
    except (prof.ProfileError, OSError, ValueError):
        policy, policy_sha = None, None
    try:
        data = json.loads(saved.read_text(encoding="utf-8"))
        reasons = prof.profile_status(data, path, round_number=round_number, policy_sha256=policy_sha)
        audit = prof.audit_problems(data, policy)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        reasons, audit = ["unreadable"], []
    log.emit("profile", status="stale" if reasons else "current", reasons=",".join(reasons) or "-",
             audit=";".join(audit) or "complete", path=repo_relative(saved, env.repo_root))


_PROFILE_OVERRIDES = (
    ("seed", "seed"), ("grammar_draws", "grammar_draws"), ("rows", "rows"), ("effective_draws", "effective_draws"),
    ("permutations", "permutations"), ("mixture_seed", "mixture_seed"), ("mixture_draws", "mixture_draws"),
    ("realized_seed", "realized_seed"), ("realized_draws", "realized_draws"),
    ("stream_b_episodes", "stream_b_episodes"),
    ("stream_b_max_patients", "stream_b_max_patients"),
    ("stream_c_episodes", "stream_c_episodes"),
    ("stream_c_effective_episodes", "stream_c_effective_episodes"),
    ("stream_c_max_patients", "stream_c_max_patients"),
)


def _profile_settings(args: argparse.Namespace, policy: dict[str, Any] | None) -> Any:
    """Profile settings: the defaults, then the update policy's definitions and seed set, then the
    flags given."""

    from dataclasses import replace

    from oci.rounds.profile import ProfileSettings

    settings = ProfileSettings().with_policy(policy, seed_set=args.seed_set)
    over: dict[str, Any] = {field: int(getattr(args, attr)) for attr, field in _PROFILE_OVERRIDES
                            if getattr(args, attr, None) is not None}
    if args.context_sizes:
        over["context_sizes"] = tuple(int(x) for x in args.context_sizes.split(",") if x.strip())
    return replace(settings, **over)


def _profile_inputs(env: RoundsEnv, round_number: int, libraries: Sequence[str]) -> list[tuple[str, Path]]:
    """``(label, path)`` of each library to profile: the ``--library`` files, else the round's."""

    import re

    if not libraries:
        _, _, path = state.read_library(env, round_number)
        return [(round_label(round_number), path)]
    out: list[tuple[str, Path]] = []
    for item in libraries:
        label, sep, value = item.partition("=")
        if not sep:
            label, value = Path(item).stem, item
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", label):
            raise RoundsError(f"profile label {label!r}: use letters, digits, '.', '_', '-'")
        path = Path(value).expanduser()
        if not path.is_absolute() and not path.is_file():
            path = env.repo_root / path
        if not path.is_file():
            raise RoundsError(f"no library file {value}")
        if label in {lab for lab, _ in out}:
            raise RoundsError(f"profile label {label!r} given twice")
        out.append((label, path.resolve()))
    return out


def _reusable_profile(saved: Path, library: Path, settings: dict[str, Any], preset: dict[str, Any],
                      mm_preset: dict[str, Any], skip: Sequence[str],
                      rich_cache: tuple[str | None, str] | None = None) -> dict[str, Any] | None:
    """A saved profile computed for these bytes, settings, presets, rich cache (``(directory,
    source)`` of its Stream C layer), and code, or None."""

    from oci.rounds import profile as prof

    if not saved.is_file():
        return None
    try:
        data = json.loads(saved.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (data.get("schema") != prof.PROFILE_SCHEMA or data.get("settings") != settings
            or data.get("skipped") != sorted(skip)):
        return None
    for key, want in (("preset", preset), ("multimodal_preset", mm_preset)):
        have = data.get(key) or {}
        if (have.get("name"), have.get("sha256")) != (want["name"], want["sha256"]):
            return None
    if rich_cache is not None and "stream_c" not in skip:
        cache = (data.get("stream_c") or {}).get("cache") or {}
        if (cache.get("dir"), cache.get("source")) != rich_cache:
            return None
    try:
        return None if prof.profile_status(data, library) else data
    except (OSError, KeyError, TypeError):
        return None


def library_profile(env: RoundsEnv, args: argparse.Namespace) -> dict[str, Any]:
    """Profile libraries as training samples them (``oci.rounds.profile``); write the private JSON
    and Markdown results and print aggregates, hashes, and paths only."""

    from dataclasses import asdict

    from oci.rounds import profile as prof

    round_number = int(args.round)
    program, _ = load_program(env.program_path)
    policy_path = None if args.policy == "none" else (Path(args.policy) if args.policy else
                                                     env.repo_root / prof.POLICY_PATH)
    if args.policy not in (None, "none") and not Path(args.policy).is_file():
        raise RoundsError(f"no update policy file {args.policy}")
    try:
        policy, policy_sha = prof.load_policy(policy_path)
        settings = _profile_settings(args, policy)
        preset = prof.tabular_preset(round_number, explicit=args.preset)
        mm_name = getattr(args, "multimodal_preset", None)
        if mm_name is None and args.preset == "SparseTabularCausalPFN":
            mm_name = "MultimodalTabularPFN"
        mm_preset = prof.multimodal_preset(round_number, explicit=mm_name)
    except prof.ProfileError as exc:
        raise RoundsError(str(exc)) from None
    cache_dir, cache_source = prof.stream_c_cache_dir(mm_preset, args.rich_cache_dir)
    rich_cache = (None if cache_dir is None else str(cache_dir), cache_source)
    skip = sorted(set(args.skip or ()))
    out_dir = Path(args.out) if args.out else profile_dir(env, round_number)
    settings_json = prof._jsonable(asdict(settings))
    targets = _profile_inputs(env, round_number, args.library or ())
    from . import unified
    if args.against is not None:
        _, _, base_path = state.read_library(env, int(args.against))
        base_label = f"baseline_{round_label(int(args.against))}"
        if args.library:
            # Explicit candidates are all kept, the previous library under its own label included.
            if base_label in {lab for lab, _ in targets}:
                raise RoundsError(f"profile label {base_label!r} is reserved for the --against library")
            targets = [(base_label, base_path.resolve())] + targets
        else:
            targets = [(base_label, base_path.resolve())] + [t for t in targets if t[1] != base_path.resolve()]
    families = {isinstance(training_library(path), unified.UnifiedPrior) for _, path in targets}
    if len(families) > 1:
        raise RoundsError("Use the matched outcome panel to compare different generator families")
    if True in families:
        if args.preset not in (None, "SparseTabularCausalPFN", "SparseTabularCausalPFN_unified") or getattr(
            args, "multimodal_preset", None
        ) not in (None, "MultimodalTabularPFN", "MultimodalTabularPFN_unified"):
            raise RoundsError("Unified profiles use the mixed tabular and multimodal presets")
        profiles = []
        for label,path in targets:
            library = training_library(path)
            if not isinstance(library, unified.UnifiedPrior):
                raise RoundsError("Use the matched outcome panel to compare different generator families")
            result = unified.profile(library,label,settings,library.round,policy_sha, skip=skip,
                                     rich_cache_dir=args.rich_cache_dir, jobs=args.jobs)
            unified.save(result, out_dir)
            profiles.append(result)
        return {"profiles": profiles, "comparison": unified.compare_profiles(profiles, out_dir)}

    results: list[dict[str, Any]] = []
    computed: dict[Path, dict[str, Any]] = {}
    for label, path in targets:
        saved = out_dir / f"{label}.json"
        data = None if args.fresh else _reusable_profile(saved, path, settings_json, preset, mm_preset, skip,
                                                         rich_cache)
        reused = data is not None
        if data is None and path in computed:
            # The same file under another label (``unchanged=`` the --against library): one computation.
            data = json.loads(json.dumps(computed[path]))
        if data is None:
            try:
                data = prof.profile_library(path, round_number=round_number, label=label, settings=settings,
                                            p_buckets=program["p_buckets"], preset=preset, mm_preset=mm_preset,
                                            policy=policy, policy_sha256=policy_sha, skip=skip, jobs=args.jobs,
                                            rich_cache_dir=args.rich_cache_dir)
            except prof.ProfileError as exc:
                raise RoundsError(str(exc)) from None
        else:
            data["label"] = label
            data["targets"] = prof.evaluate_targets(data["metrics"], policy, None)
            data["policy"] = {"sha256": policy_sha} if policy_sha else None
        computed.setdefault(path, data)
        json_path, md_path = prof.save_profile(data, out_dir)
        frozen = _frozen_status(env, path, data["library"]["sha256"])
        for line in prof.console_lines(data):
            print(line, flush=True)
        print(f"profile written label={label} reused={'yes' if reused else 'no'} frozen={frozen} "
              f"json={repo_relative(json_path, env.repo_root)} md={repo_relative(md_path, env.repo_root)}", flush=True)
        results.append(data)
    comparison = None
    if args.against is not None and len(results) > 1:
        try:
            comparison = prof.compare(results[0], results[1:], policy)
        except prof.ProfileError as exc:
            raise RoundsError(str(exc)) from None
        comparison["policy_sha256"] = policy_sha
        prof.write_json(out_dir / "comparison.json", prof._clean(comparison))
        prof.write_text(out_dir / "comparison.md", prof.comparison_markdown(comparison))
        for line in prof.comparison_console(comparison):
            print(line, flush=True)
        print(f"comparison written json={repo_relative(out_dir / 'comparison.json', env.repo_root)} "
              f"md={repo_relative(out_dir / 'comparison.md', env.repo_root)}", flush=True)
    return {"profiles": results, "comparison": comparison}


def _frozen_status(env: RoundsEnv, path: Path, sha: str) -> str:
    """``matches`` or ``CHANGED`` when ``path`` is a round's library file that is frozen, else ``-``."""

    status = "-"
    for entry in state.events(env, "library_frozen"):
        if entry.get("library_path") and (env.repo_root / str(entry["library_path"])).resolve() == path.resolve():
            status = "matches" if entry.get("library_sha256") == sha else "CHANGED"
    return status


def profile_readiness(env: RoundsEnv, round_number: int, path: Path, sha: str) -> list[str]:
    """Why round N's library (N >= 2) is not audited for its freeze (empty when it is).

    Its saved profile (``library profile --round N``) must still describe it (library and plugin
    bytes, profiler code, and the round's tabular and multimodal presets) and must be complete:
    every layer measured, under the round's own (definitive) tabular preset, at the update
    policy's standard settings, and evaluated under the current ``update_policy.json``
    (SHA-256). The saved comparison must set it against round N-1's frozen library under the
    same policy, settings, presets, and code, and must not reject it. From the policy optimizer's
    ``applies_from_round``, the library must also be the verified decision of ``library optimize``
    or carry an override (:func:`optimizer_readiness`)."""

    from oci.rounds import profile as prof

    from . import unified
    library = training_library(path)
    if isinstance(library, unified.UnifiedPrior):
        profile_file = profile_dir(env, round_number) / f"{round_label(round_number)}.json"
        if not profile_file.exists():
            return ["missing unified profile"]
        try:
            saved = json.loads(profile_file.read_text())
            problems = unified.check_profile(saved, library)
            if problems:
                return problems
            policy, policy_sha = prof.load_policy(env.repo_root / prof.POLICY_PATH)
            from dataclasses import asdict
            expected = prof.ProfileSettings().with_policy(policy)
            if (policy is None or saved.get("policy_sha256") != policy_sha or
                saved.get("settings") != json.loads(json.dumps(asdict(expected)))):
                return ["unified profile requires default policy settings"]
            ref = (unified.ROUND_ONE_CONTROL if round_number == 1 else
                   state.frozen_library(env, round_number-1)["library_sha256"])
            result = unified.optimize(candidates_dir(env, round_number), [], ref, verify=True)
            if result["winner"] != sha:
                problems.append("library is not a verified matched winner")
            return problems
        except (OSError, ValueError, RoundsError, prof.ProfileError, TypeError, KeyError) as exc:
            return [f"unified profile or matched decision unavailable ({exc})"]
    folder = profile_dir(env, round_number)
    problems: list[str] = []
    try:
        policy, policy_sha = prof.load_policy(env.repo_root / prof.POLICY_PATH)
    except (prof.ProfileError, OSError, ValueError) as exc:
        policy, policy_sha = None, None
        problems.append(f"update policy unreadable ({exc})")
    else:
        if policy is None:
            problems.append(f"update policy missing ({prof.POLICY_PATH})")
    saved = folder / f"{round_label(round_number)}.json"
    profile: dict[str, Any] | None = None
    if not saved.is_file():
        problems.append("profile missing")
    else:
        try:
            profile = json.loads(saved.read_text(encoding="utf-8"))
            reasons = prof.profile_status(profile, path, round_number=round_number, policy_sha256=policy_sha)
            audit = prof.audit_problems(profile, policy)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            profile, reasons, audit = None, ["unreadable"], []
        if reasons:
            problems.append(f"profile stale ({','.join(reasons)})")
        if audit:
            problems.append(f"profile incomplete ({'; '.join(audit)})")
    previous = state.last_event(env, "library_frozen", round_number - 1)
    comparison = folder / "comparison.json"
    if not comparison.is_file():
        problems.append("comparison missing")
    else:
        try:
            result = json.loads(comparison.read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                raise ValueError("not an object")
            base = (result.get("baseline") or {}).get("sha256")
            found = prof.comparison_problems(result, library_sha256=sha, profile=profile, policy=policy,
                                             policy_sha256=policy_sha)
        except (OSError, ValueError, AttributeError, TypeError):
            base, found = None, ["comparison unreadable"]
        if previous is None or base != previous.get("library_sha256"):
            problems.append(f"comparison baseline is not the frozen {round_label(round_number - 1)} library")
        problems.extend(found)
    if optimizer_applies(policy, round_number):
        problems.extend(optimizer_readiness(env, round_number, path, sha))
    return problems


def library_freeze(env: RoundsEnv, round_number: int, log: SealedLog) -> dict[str, Any]:
    """Freeze round N's library: committed and clean, round N-1 folded, and for N >= 2 audited
    (:func:`profile_readiness`); logs the hashes and, where the policy's optimizer governs the
    round, whether the library is the optimizer's ``decision`` or an ``override``."""

    import causal_programs as cp

    program, program_sha = load_program(env.program_path)
    if state.last_event(env, "library_frozen", round_number) is not None:
        raise RoundsError(f"the {round_label(round_number)} library is already frozen")
    if round_number > 1 and state.last_event(env, "folded", round_number - 1) is None:
        raise RoundsError(f"fold {round_label(round_number - 1)} before freezing the next library")
    _, sha, path = state.read_library(env, round_number)
    if not env.is_tracked(path):
        raise RoundsError(f"{repo_relative(path, env.repo_root)} is not committed")
    git = env.git_state()
    if git.get("dirty") is not False:
        raise RoundsError("the working tree is not clean; commit before freezing the library")
    from . import unified
    is_unified = isinstance(training_library(path), unified.UnifiedPrior)
    if round_number > 1 or is_unified:
        problems = profile_readiness(env, round_number, path, sha)
        if problems:
            if is_unified:
                raise RoundsError(
                    f"the {round_label(round_number)} library is not audited: {'; '.join(problems)}. "
                    f"Run library profile --round {round_number} and verify library optimize "
                    f"--round {round_number} --matched-report REPORT on the committed library.")
            raise RoundsError(
                f"the {round_label(round_number)} library is not audited: {'; '.join(problems)}; run "
                f"`python -m oci.rounds library profile --round {int(round_number)} --against "
                f"{int(round_number) - 1}` on the committed library first")
    env.require_sealed_root()
    with state.library_grammar(env, round_number, frozen=False) as (grammar, _):
        grammar_sha = unified.digest(grammar) if isinstance(grammar, unified.UnifiedPrior) else cp.grammar_sha256(grammar)
        _, novelty_sha = state.thresholds(env, round_number, grammar, sha, program)
    import hashlib

    from oci.rounds import profile as prof

    policy_path = env.repo_root / prof.POLICY_PATH
    policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest() if policy_path.is_file() else None
    entry = state.log_event(env, "library_frozen", round_number, library_sha256=sha, grammar_sha256=grammar_sha,
                            novelty_sha256=novelty_sha, program_sha256=program_sha,
                            **({"unified_identity": unified.identity(grammar)} if isinstance(grammar, unified.UnifiedPrior) else {}),
                            update_policy_sha256=policy_sha,
                            library_path=repo_relative(path, env.repo_root), commit=git.get("commit"),
                            **(({"matched_decision_sha256": sha256_bytes((candidates_dir(env,round_number)/"unified_decision.json").read_bytes())}
                               if isinstance(grammar,unified.UnifiedPrior) else _optimizer_freeze_record(env, round_number))
                               if round_number > 1 or is_unified else {}))
    log.emit("library frozen", round=int(round_number), library_sha256=sha, grammar_sha256=grammar_sha,
             novelty_sha256=novelty_sha)
    return entry


LIBRARY_RESET_KEEPS = frozenset({"library_frozen", "heldout_reset", state.LIBRARY_RESET_EVENT})


def library_reset(env: RoundsEnv, round_number: int, log: SealedLog, *, confirm: bool = False) -> dict[str, Any]:
    """Discard round N's library freeze so a revised library can be frozen in its place.

    Refused without ``confirm``; when the library is not frozen; when a later round's library
    is frozen; when round N has any ledger event left besides its freezes and resets (an
    undiscarded held-out submission, close, or generation, registered checkpoints, scoring,
    pre-registration, sealing, unsealing, or folding); and, for the latest frozen round (whose
    grammar scores the reserve's novelty), while the reserve has an undiscarded pool or any
    other event. Moves the round's sealed novelty thresholds to
    ``discarded/library_reset_KK/`` and logs ``library_reset`` with the discarded hashes;
    :func:`oci.rounds.state.events` then ignores the round's earlier ``library_frozen``
    entries. The ledger does not track training runs: runs trained on the discarded library
    must be moved aside by hand (``register`` refuses a checkpoint whose library hash is not
    the frozen one)."""

    if not confirm:
        raise RoundsError("a library reset discards the round's freeze and novelty thresholds; pass --confirm-reset")
    frozen = state.last_event(env, "library_frozen", round_number)
    if frozen is None:
        raise RoundsError(f"the {round_label(round_number)} library is not frozen")
    entries = state.effective_ledger(env)
    later = sorted({int(e["round"]) for e in entries if e.get("event") == "library_frozen"
                    and isinstance(e.get("round"), int) and int(e["round"]) > int(round_number)})
    if later:
        raise RoundsError(f"a later library is frozen ({', '.join(round_label(n) for n in later)})")
    blockers = sorted({str(e.get("event")) for e in entries
                       if e.get("round") == int(round_number) and e.get("event") not in LIBRARY_RESET_KEEPS})
    if blockers:
        raise RoundsError(f"the {round_label(round_number)} library can no longer be reset "
                          f"({', '.join(blockers)}); reset the held-out pool first if it is only submitted")
    if state.latest_frozen_round(env) == int(round_number):
        reserve_events = sorted({str(e.get("event")) for e in entries
                                 if e.get("round") == RESERVE and e.get("event") != "reserve_reset"})
        if reserve_events:
            raise RoundsError(f"the reserve's novelty was scored under this library ({', '.join(reserve_events)}); "
                              "reset the reserve pool first")
    env.require_sealed_root()
    label = f"library_reset_{len(state.events(env, state.LIBRARY_RESET_EVENT, round_number)) + 1:02d}"
    scope_dir = env.sealed_round(round_number)
    target = scope_dir / "discarded" / label
    if target.exists():
        raise RoundsError(f"{label} already exists in the sealed scope")
    moved = []
    novelty = scope_dir / "novelty.json"
    if novelty.is_file():
        target.mkdir(parents=True)
        novelty.replace(target / "novelty.json")
        moved.append("novelty.json")
    entry = state.log_event(env, state.LIBRARY_RESET_EVENT, round_number, discarded=label,
                            library_sha256=frozen.get("library_sha256"), grammar_sha256=frozen.get("grammar_sha256"),
                            novelty_sha256=frozen.get("novelty_sha256"), commit=frozen.get("commit"), moved=moved)
    log.emit("library reset", round=int(round_number), discarded=label,
             library_sha256=frozen.get("library_sha256"), grammar_sha256=frozen.get("grammar_sha256"))
    return entry


# ---------------------------------------------------------------------------
# library optimize (the trusted side; the worker is oci.rounds.optimizer)

#: The probe results a round's update may use (``oci_prior_probe_results_v1``), by round N-1.
PROBES_DIR = "artifacts/prior_rounds/probes"
CODE_ROOT = Path(__file__).resolve().parents[2]


def candidates_dir(env: RoundsEnv, round_number: int) -> Path:
    from oci.rounds.optimizer import CANDIDATES_DIR

    return env.repo_root / CANDIDATES_DIR / round_label(round_number)


def feedback_json_path(env: RoundsEnv, round_number: int) -> Path:
    """The typed test feedback of round N (``oci_prior_feedback_v1``), beside the designer report."""

    return env.feedback_dir / f"{round_label(round_number)}_designer_feedback.json"


def probes_path(env: RoundsEnv, round_number: int) -> Path:
    return env.repo_root / PROBES_DIR / f"{round_label(round_number)}.json"


def optimizer_applies(policy: dict[str, Any] | None, round_number: int) -> bool:
    """Whether the update policy's ``optimizer`` block governs round N's library."""

    opt = (policy or {}).get("optimizer")
    return isinstance(opt, dict) and int(round_number) >= int(opt.get("applies_from_round", 2))


def _load_policy_for_optimizer(env: RoundsEnv, round_number: int) -> tuple[dict[str, Any], str, bytes]:
    from oci.rounds import profile as prof

    path = env.repo_root / prof.POLICY_PATH
    if not path.is_file():
        raise RoundsError(f"no update policy ({prof.POLICY_PATH})")
    try:
        policy, policy_sha = prof.load_policy(path)
    except (prof.ProfileError, OSError, ValueError) as exc:
        raise RoundsError(f"the update policy is invalid: {exc}") from None
    if not optimizer_applies(policy, round_number):
        raise RoundsError(f"the update policy's optimizer does not apply to {round_label(round_number)}")
    return policy, policy_sha, path.read_bytes()


def _dir_hashes(directory: Path) -> dict[str, str]:
    return {f.name: sha256_bytes(f.read_bytes()) for f in sorted(directory.glob("*.py"))}


def export_optimizer_inputs(env: RoundsEnv, round_number: int, out: Path, *,
                            allow_frozen: bool = False) -> dict[str, Any]:
    """Check the round's state and write ``library optimize``'s input bundle to the new directory
    ``out`` (:func:`oci.rounds.optimizer.write_bundle`): round N-1 frozen (its file unchanged),
    unsealed, and folded (the folded index matching the ledger), round N not frozen (unless
    ``allow_frozen``: verifying a run after its freeze), the policy's optimizer applying to round
    N, the designer feedback export present and current, optional probe results valid, and, when
    the round's multimodal preset trains on rich records, the rich cache's manifest present (the
    preset's relative ``rich_cache_dir`` resolved under the code root, as training, ``library
    profile``, and the worker resolve it). Raises :class:`RoundsError` on any missing, stale, or
    malformed input."""

    from oci.rounds import evaluation, optimizer
    from oci.rounds import profile as prof
    from oci.rounds import report as reports

    n = int(round_number)
    if n < 2:
        raise RoundsError("library optimize starts at round 2 (round 1's library has no earlier round)")
    policy, _, policy_bytes = _load_policy_for_optimizer(env, n)
    if not allow_frozen and state.last_event(env, "library_frozen", n) is not None:
        raise RoundsError(f"the {round_label(n)} library is already frozen")
    previous = state.last_event(env, "library_frozen", n - 1)
    if previous is None:
        raise RoundsError(f"the {round_label(n - 1)} library is not frozen")
    _, prev_sha, prev_path = state.read_library(env, n - 1)
    if prev_sha != previous.get("library_sha256"):
        raise RoundsError(f"{repo_relative(prev_path, env.repo_root)} changed after its freeze")
    if not evaluation.unsealed(env, n - 1):
        raise RoundsError(f"{round_label(n - 1)} is not unsealed")
    folded = state.last_event(env, "folded", n - 1)
    if folded is None:
        raise RoundsError(f"{round_label(n - 1)} is not folded")
    burned = env.burned_dir / round_label(n - 1)
    index_path = burned / "index.json"
    if not index_path.is_file():
        raise RoundsError(f"no folded index {repo_relative(index_path, env.repo_root)}")
    index_bytes = index_path.read_bytes()
    if sha256_bytes(index_bytes) != folded.get("index_sha256"):
        raise RoundsError(f"{repo_relative(index_path, env.repo_root)} differs from the folded index in the ledger")
    try:
        index = json.loads(index_bytes.decode("utf-8"))
        entries = list(index["specs"])
    except (ValueError, KeyError, TypeError):
        raise RoundsError("the folded index is malformed") from None
    specs: dict[str, bytes] = {}
    plugins: list[dict[str, Any]] = []
    for entry in entries:
        sha = str(entry.get("spec_sha256", ""))
        if len(sha) != 64 or set(sha) - set("0123456789abcdef"):
            raise RoundsError("the folded index has a malformed spec hash")
        spec_file = burned / "specs" / f"{sha}.json"
        if spec_file.is_file():
            specs[sha] = spec_file.read_bytes()
        plugin_dir = burned / "plugins" / sha
        if plugin_dir.is_dir():
            plugins.append({"canonical_dir": f"../burned/{round_label(n - 1)}/plugins/{sha}",
                            "source_dir": plugin_dir, "source": "folded", "spec_sha256": sha})
    prev_bytes = prev_path.read_bytes()
    prev_lib = json.loads(prev_bytes.decode("utf-8"))
    for i, entry in enumerate(prev_lib.get("plugins") or []):
        directory = (prev_path.parent / str(entry.get("dir", ""))).resolve()
        if not directory.is_dir() or _dir_hashes(directory) != dict(entry.get("sha256") or {}):
            raise RoundsError(f"the {round_label(n - 1)} library's plugins[{i}] directory differs from its "
                              "declared hashes")
        plugins.append({"canonical_dir": str(entry["dir"]), "source_dir": directory, "source": "previous_library",
                        "spec_sha256": None})
    # The typed test feedback: written by `report --audience designer`, current with the unsealed summary.
    fb_path = feedback_json_path(env, n - 1)
    hint = f"run `python -m oci.rounds report --audience designer --round {n - 1}`"
    if not fb_path.is_file():
        raise RoundsError(f"no feedback export {repo_relative(fb_path, env.repo_root)}; {hint}")
    try:
        feedback = reports.validate_feedback(json.loads(fb_path.read_text(encoding="utf-8")))
    except (ValueError, reports.FeedbackError) as exc:
        raise RoundsError(f"the feedback export is malformed ({exc}); {hint}") from None
    summary = _summary(env.split_dir(n - 1, "test") / "unsealed" / "report.json")
    if summary is None:
        raise RoundsError(f"{round_label(n - 1)} has no unsealed test report")
    methods_spec, _ = evaluation.load_round_methods(env, n - 1)
    if reports.feedback_json(n - 1, summary, methods_spec) != feedback:
        raise RoundsError(f"the feedback export is stale; {hint}")
    probes = None
    probe_file = probes_path(env, n - 1)
    if probe_file.is_file():
        try:
            probes = optimizer.validate_probes(json.loads(probe_file.read_text(encoding="utf-8")))
        except (ValueError, optimizer.OptimizerInputError) as exc:
            raise RoundsError(f"the probe results are malformed ({exc})") from None
        if probes["round"] != n - 1:
            raise RoundsError(f"the probe results are for round {probes['round']}, not {round_label(n - 1)}")
    try:
        preset = prof.tabular_preset(n)
        mm_preset = prof.multimodal_preset(n)
    except prof.ProfileError as exc:
        raise RoundsError(str(exc)) from None
    rich_cache = None
    if float(mm_preset.get("rich_prob") or 0.0) > 0.0:
        cache_dir, _ = prof.stream_c_cache_dir(mm_preset, None)
        manifest = None if cache_dir is None else cache_dir / "manifest.json"
        if manifest is None or not manifest.is_file():
            raise RoundsError(f"the {mm_preset['name']} preset trains on rich records but its rich cache has no "
                              "manifest")
        try:
            documented = json.loads(manifest.read_text(encoding="utf-8"))["documented_columns"]
        except (ValueError, KeyError, TypeError):
            raise RoundsError("the rich cache's manifest lists no documented columns") from None
        rich_cache = {"manifest_sha256": sha256_bytes(manifest.read_bytes()),
                      "documented_columns": sorted(str(c) for c in documented)}
    program, _ = load_program(env.program_path)
    try:
        return optimizer.write_bundle(
            out, round_number=n, previous_bytes=prev_bytes, previous_frozen_sha256=prev_sha,
            previous_path=repo_relative(prev_path, env.repo_root), policy_bytes=policy_bytes, feedback=feedback,
            folded_index_bytes=index_bytes, folded_specs=specs, folded_ledger_sha256=folded.get("index_sha256"),
            plugins=plugins, probes=probes, presets={"tabular": preset, "multimodal": mm_preset},
            rich_cache=rich_cache, p_buckets=program["p_buckets"], settings=prof.standard_settings(policy))
    except optimizer.OptimizerError as exc:
        raise RoundsError(str(exc)) from None


def _stale_inputs(env: RoundsEnv, round_number: int, inputs: Path, *, allow_frozen: bool = False) -> list[str]:
    """Why the saved input bundle is not what an export would write now (empty when current).
    Raises :class:`RoundsError` when an export is refused."""

    import tempfile

    if not (inputs / "inputs.json").is_file():
        return ["the input bundle is missing"]
    with tempfile.TemporaryDirectory(prefix="oci_optimize_inputs_") as tmp:
        export_optimizer_inputs(env, round_number, Path(tmp) / "inputs", allow_frozen=allow_frozen)
        fresh = json.loads((Path(tmp) / "inputs" / "inputs.json").read_text(encoding="utf-8"))
    try:
        saved = json.loads((inputs / "inputs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["the saved inputs.json is unreadable"]
    if saved == fresh:
        return []
    changed = sorted(k for k in set(saved) | set(fresh) if saved.get(k) != fresh.get(k))
    return [f"the input bundle is stale ({','.join(changed)})"]


def _worker_env() -> dict[str, str]:
    import os

    from oci.rounds.optimizer import SCRUBBED_ENV

    child = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV}
    child["PYTHONPATH"] = os.pathsep.join([str(CODE_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    return child


def _run_optimizer_worker(env: RoundsEnv, argv: Sequence[str]) -> int:
    """``python -m oci.rounds.optimizer ARGV`` in a subprocess without the sealed root or the
    barrier workspace in its environment; its output is streamed to the console. Tests may set
    ``env.extra["optimizer_runner"]`` (a callable taking ``argv`` and returning the exit code)."""

    import subprocess

    runner = env.extra.get("optimizer_runner")
    if runner is not None:
        return int(runner(list(argv)))
    proc = subprocess.Popen([sys.executable, "-m", "oci.rounds.optimizer", *argv], cwd=str(CODE_ROOT),
                            env=_worker_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def optimizer_verification(env: RoundsEnv, round_number: int, library_path: Path | None) -> list[str]:
    """Why round N's optimizer run does not verify (empty when it does): the saved inputs must be
    what an export would write now, and :func:`oci.rounds.optimizer.verify` must recompute the
    decision, finalists, lock order, and proposal from the saved profiles (read-only), and, with
    ``library_path``, find that library's normalized content to be the winner's."""

    from oci.rounds import optimizer

    folder = candidates_dir(env, round_number)
    inputs = folder / "inputs"
    try:
        # A frozen round's run stays verifiable (the freeze itself verified it).
        problems = _stale_inputs(env, round_number, inputs, allow_frozen=True)
    except RoundsError as exc:
        return [f"optimizer: an export is refused now ({exc})"]
    if problems:
        return [f"optimizer: {p}" for p in problems]
    return [f"optimizer verify: {p}" for p in optimizer.verify(inputs, folder, library=library_path)]


def optimizer_readiness(env: RoundsEnv, round_number: int, path: Path, sha: str) -> list[str]:
    """Why round N's library is not the optimizer's decision (empty when it is): an
    ``override.json`` (``oci_prior_optimizer_override_v1``) naming the library's file SHA-256, or
    a decision that verifies (:func:`optimizer_verification`), does not require review, has no
    freeze blockers, and whose winner is the committed library."""

    from oci.rounds import optimizer

    folder = candidates_dir(env, round_number)
    override = folder / "override.json"
    if override.is_file():
        try:
            data = json.loads(override.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ["optimizer override unreadable"]
        return [f"optimizer override: {p}" for p in optimizer.check_override(data, sha)]
    decision_path = folder / "decision.json"
    if not decision_path.is_file():
        return [f"optimizer decision missing (run `python -m oci.rounds library optimize --round {int(round_number)}`)"]
    problems = optimizer_verification(env, round_number, path)
    try:
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return problems + ["optimizer decision unreadable"]
    if decision.get("outcome") == "review_required":
        problems.append("optimizer decision requires review (freeze another library only with an override.json)")
    if decision.get("freeze_blockers"):
        problems.append(f"optimizer decision not freeze-ready ({'; '.join(map(str, decision['freeze_blockers']))})")
    return problems


def _optimizer_freeze_record(env: RoundsEnv, round_number: int) -> dict[str, Any]:
    """The freeze ledger's ``optimizer`` fields (``decision`` or ``override`` and its file's SHA-256)
    when the policy's optimizer governs the round, else nothing (earlier rounds unchanged)."""

    from oci.rounds import profile as prof

    try:
        policy, _ = prof.load_policy(env.repo_root / prof.POLICY_PATH)
    except (prof.ProfileError, OSError, ValueError):
        return {}
    if not optimizer_applies(policy, round_number):
        return {}
    folder = candidates_dir(env, round_number)
    for kind, name in (("override", "override.json"), ("decision", "decision.json")):
        if (folder / name).is_file():
            return {"optimizer": kind, "optimizer_sha256": sha256_bytes((folder / name).read_bytes())}
    return {"optimizer": None, "optimizer_sha256": None}


def library_optimize(env: RoundsEnv, args: argparse.Namespace) -> dict[str, Any]:
    """``library optimize --round N``: export the input bundle (or check that the saved one is
    current), run the worker, and print aggregates, hashes, and paths; ``--verify`` recomputes the
    saved run read-only (and checks the round's library file against the winner when it exists);
    ``--fresh`` discards an earlier run (``override.json`` kept)."""

    import shutil

    n = int(args.round)
    folder = candidates_dir(env, n)
    from . import unified
    paths = getattr(args,"matched_report",None)
    lib_path = env.library_path(n)
    if (paths or (not args.fresh and (folder/"unified_decision.json").exists())
            or lib_path.is_file() and isinstance(training_library(lib_path), unified.UnifiedPrior)):
        if n < 2:
            ref = unified.ROUND_ONE_CONTROL
        else:
            ref = state.frozen_library(env,n-1)["library_sha256"]
        if not args.verify and state.last_event(env,"library_frozen",n):
            raise RoundsError("cannot optimize an already frozen round")
        return unified.optimize(folder,paths,ref,verify=args.verify,fresh=args.fresh)
    inputs = folder / "inputs"
    if args.verify:
        if not (folder / "decision.json").is_file():
            raise RoundsError(f"no optimizer run in {repo_relative(folder, env.repo_root)}")
        library = env.library_path(n)
        problems = optimizer_verification(env, n, library if library.is_file() else None)
        for problem in problems:
            print(f"verify problem: {problem}", flush=True)
        decision_sha = sha256_bytes((folder / "decision.json").read_bytes())
        print(f"optimize verify {'ok' if not problems else 'FAILED'} problems={len(problems)} "
              f"decision_sha256={decision_sha[:16]} library={'checked' if library.is_file() else 'absent'}",
              flush=True)
        if problems:
            raise RoundsError(f"the {round_label(n)} optimizer run does not verify")
        return {"problems": problems}
    if args.fresh and folder.exists():
        for child in sorted(folder.iterdir()):
            if child.name == "override.json":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    if (inputs / "inputs.json").is_file():
        stale = _stale_inputs(env, n, inputs)
        if stale:
            raise RoundsError(f"{'; '.join(stale)}; rerun with --fresh")
    else:
        if inputs.exists():
            shutil.rmtree(inputs)
        export_optimizer_inputs(env, n, inputs)
    inputs_sha = sha256_bytes((inputs / "inputs.json").read_bytes())
    print(f"optimize inputs round={n} inputs_sha256={inputs_sha[:16]} "
          f"path={repo_relative(inputs, env.repo_root)}", flush=True)
    code = _run_optimizer_worker(env, ["run", "--bundle", str(inputs), "--out", str(folder),
                                       "--jobs", str(int(args.jobs))])
    if code != 0:
        raise RoundsError(f"the optimizer worker failed (exit {code})")
    decision = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    proposal = folder / "proposal"
    files = [p for p in (proposal / f"{round_label(n)}.{s}" for s in ("json", "md", "patch")) if p.is_file()]
    print(f"optimize written decision={repo_relative(folder / 'decision.json', env.repo_root)} "
          + " ".join(f"{p.suffix[1:]}={repo_relative(p, env.repo_root)}" for p in files), flush=True)
    return decision


# ---------------------------------------------------------------------------
# report


def _summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("summary")


def _round_summaries(env: RoundsEnv, round_number: int) -> list[tuple[str, dict[str, Any]]]:
    out = []
    val = _summary(env.split_dir(round_number, "val") / "results.json")
    if val is not None:
        out.append(("val", val))
    test = _summary(env.split_dir(round_number, "test") / "unsealed" / "report.json")
    if test is not None:
        out.append(("test (unsealed)", test))
    return out


def _submission_counts(env: RoundsEnv, round_number: int) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for entry in state.events(env, "heldout_submitted", round_number):
        per = counts.setdefault(str(entry.get("kind")), {})
        per[str(entry.get("reason"))] = per.get(str(entry.get("reason")), 0) + 1
    return counts


def report(env: RoundsEnv, audience: str, round_number: int | None) -> Path | None:
    from oci.rounds import evaluation
    from oci.rounds import report as reports

    rounds = _rounds_in_ledger(state.ledger(env))
    if audience == "user":
        rows = []
        for n in rounds if round_number is None else [round_number]:
            for split, summary in _round_summaries(env, n):
                rows.append((n, split, summary))
        text = reports.progress_markdown(rows)
        sealed_reserve = len(state.events(env, "reserve_sealed"))
        unsealed_reserve = state.events(env, "reserve_unsealed", None)
        text += ("\n\nReserve: " + (f"unsealed ({len(unsealed_reserve[-1].get('runs', {}))} runs)"
                                    if unsealed_reserve else f"sealed ({sealed_reserve} runs)") + ".")
        print(text, flush=True)
        return None
    if round_number is None:
        unsealed = [n for n in rounds if evaluation.unsealed(env, n)]
        if not unsealed:
            raise RoundsError("no unsealed round to report")
        round_number = unsealed[-1]
    if not evaluation.unsealed(env, round_number):
        raise RoundsError(f"{audience} feedback waits for {round_label(round_number)}'s unseal")
    methods_spec, _ = evaluation.load_round_methods(env, round_number)
    text = reports.feedback_markdown(round_number, _round_summaries(env, round_number), methods_spec,
                                     audience=audience,
                                     submission_counts=_submission_counts(env, round_number)
                                     if audience == "challenger" else None)
    out = env.feedback_dir / f"{round_label(round_number)}_{audience}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text, end="", flush=True)
    if audience == "designer":
        test = _summary(env.split_dir(round_number, "test") / "unsealed" / "report.json")
        if test is not None:
            # The typed input of `library optimize` (the unsealed test section's paired differences only).
            data = reports.feedback_json(round_number, test, methods_spec)
            path = feedback_json_path(env, round_number)
            path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            print(f"feedback json written path={repo_relative(path, env.repo_root)} entries={len(data['entries'])} "
                  f"summary_sha256={data['summary_sha256'][:16]}", flush=True)
    return out


# ---------------------------------------------------------------------------
# parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m oci.rounds", description=__doc__.split("\n")[0])
    parser.add_argument("--sealed-root", default=None, help="sealed root (default $OCI_HELDOUT_ORACLE_ROOT)")
    parser.add_argument("--heldout-root", default=None,
                        help="heldout_bench export root (default artifacts/heldout_2026-12-09)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="what is frozen, closed, generated, sealed (counts and hashes)")

    library = sub.add_parser("library", help="check or freeze a round's library")
    lsub = library.add_subparsers(dest="action", required=True)
    check = lsub.add_parser("check")
    check.add_argument("--round", type=int, required=True)
    check.add_argument("--quantile-samples", type=int, default=None, help="override novelty.quantile_samples")
    check.add_argument("--small-p-draws", type=int, default=500, help="0 skips the small-P fractions")
    freeze = lsub.add_parser("freeze")
    freeze.add_argument("--round", type=int, required=True)
    lreset = lsub.add_parser("reset", help="discard a round's library freeze so a revised library can be frozen "
                                           "(nothing of the round may be submitted, trained, or scored)")
    lreset.add_argument("--round", type=int, required=True)
    lreset.add_argument("--confirm-reset", action="store_true",
                        help="required: the freeze and its novelty thresholds are discarded")
    prof = lsub.add_parser("profile", help="what a library's training draws contain (private JSON and Markdown; "
                                           "the console prints aggregates and hashes only)")
    prof.add_argument("--round", type=int, required=True,
                      help="the round whose training preset is used (and whose library is profiled by default)")
    prof.add_argument("--library", action="append", default=[], metavar="[LABEL=]PATH",
                      help="profile this draft or candidate file instead of the round's library (repeatable; "
                           "with --against every file is a candidate, the previous round's own file included)")
    prof.add_argument("--against", type=int, default=None, metavar="M",
                      help="also profile round M's library under the same settings and preset and compare")
    prof.add_argument("--multimodal-preset", default=None, help="Streams B and C preset. SparseTabularCausalPFN "
                      "selects MultimodalTabularPFN by default. Other tabular choices use the round preset.")
    prof.add_argument("--preset", default=None, help="tabular training preset (default: the round's, else a "
                                                     "labelled fallback that is not definitive)")
    prof.add_argument("--policy", default=None,
                      help="update policy file (default benchmarks/prior_rounds/update_policy.json; 'none' skips)")
    for flag, kind, text in (("--seed", int, "grammar-draw seed (default 81256, or the policy's exploration seed)"),
                             ("--grammar-draws", int, "grammar draws (default 5000)"),
                             ("--rows", int, "rows per grammar draw (default 928)"),
                             ("--effective-draws", int, "grammar draws with permutation sensitivity (default 500)"),
                             ("--permutations", int, "permutations per column (default 1)"),
                             ("--mixture-seed", int, "first whole-library P seed (default 0)"),
                             ("--mixture-draws", int, "whole-library P draws (default 2000)"),
                             ("--realized-seed", int, "first realized-behavior seed (default 817165200, step 2)"),
                             ("--realized-draws", int, "whole-library draws per context size (default 500)"),
                             ("--stream-b-episodes", int, "Stream B episodes (default 100)"),
                             ("--stream-b-max-patients", int, "cap on Stream B patients per episode (0: preset)"),
                             ("--stream-c-episodes", int, "Stream C episodes (default 100)"),
                             ("--stream-c-effective-episodes", int,
                              "first Stream C episodes whose bound draws get permutation sensitivity (default 50)"),
                             ("--stream-c-max-patients", int,
                              "cap on Stream C context patients per episode (0: the preset's rich_max_context)")):
        prof.add_argument(flag, type=kind, default=None, help=text)
    prof.add_argument("--rich-cache-dir", default=None,
                      help="rich-records cache for the Stream C layer (default: the round's multimodal preset's "
                           "rich_cache_dir; a profile on another cache is not a freeze audit)")
    prof.add_argument("--seed-set", default="exploration",
                      help="the policy's seed set: exploration (default) or confirmation:K")
    prof.add_argument("--context-sizes", default=None,
                      help="comma-separated training context sizes (default: preset minimum, geometric middle, maximum)")
    prof.add_argument("--skip", action="append", choices=("effective", "mixture", "realized", "stream_b", "stream_c"),
                      help="skip a layer (repeatable)")
    prof.add_argument("--out", default=None, help="output directory (default artifacts/prior_rounds/"
                                                  "library_profiles/round_NN)")
    prof.add_argument("--fresh", action="store_true", help="recompute saved profiles that are still current")
    prof.add_argument("--jobs", type=int, default=1, help="worker processes for the mixture, Stream B, and Stream C "
                                                          "layers")
    opt = lsub.add_parser("optimize", help="deterministic library update for round N >= 2 (export the inputs, run "
                                           "the worker; the console prints aggregates, hashes, and paths)")
    opt.add_argument("--round", type=int, required=True)
    opt.add_argument("--matched-report", type=Path, action="append", help="Repeat for matched unified clinical panels")
    opt.add_argument("--jobs", type=int, default=1, help="profile worker processes (the decision does not depend "
                                                         "on it)")
    opt.add_argument("--verify", action="store_true", help="recompute the saved run read-only (and check the round's "
                                                           "library file against the winner when it exists)")
    opt.add_argument("--fresh", action="store_true", help="discard the earlier run (override.json kept) and start "
                                                          "from a new export")

    for name in ("heldout", "reserve"):
        group = sub.add_parser(name, help=f"{'round' if name == 'heldout' else 'reserve'} held-out specs")
        gsub = group.add_subparsers(dest="action", required=True)
        submit = gsub.add_parser("submit")
        remaining = gsub.add_parser("remaining")
        close = gsub.add_parser("close")
        close.add_argument("--allow-short", action="store_true", help="close below the targets")
        reset = gsub.add_parser("reset", help="discard the pool so it can be authored again")
        reset.add_argument("--confirm-reset", action="store_true", help="required: the pool's specs are discarded")
        if name == "heldout":
            for p in (submit, remaining, close, reset):
                p.add_argument("--round", type=int, required=True)
        else:
            rgen = gsub.add_parser("generate")
            rgen.add_argument("--part", default="all", choices=("all", *heldout.PARTS))
        submit.add_argument("--kind", required=True, choices=KINDS,
                            help=("tabular (simulates its own patients) or record (assigns treatment and outcome "
                                  "to rendered heldout_bench patient records)"))
        submit.add_argument("--tag", required=True)
        submit.add_argument("--plugins", default=None, help="directory of causal_programs operator plugins")
        submit.add_argument("file", help="causal_program_v1 spec (deleted when accepted)")

    gen = sub.add_parser("generate", help="tabular cohorts and heldout_bench program draws of a split")
    gen.add_argument("--round", type=int, required=True)
    gen.add_argument("--split", required=True, choices=("val", "test"))
    gen.add_argument("--part", default="all", choices=("all", *heldout.PARTS),
                     help="tabular cohorts, heldout_bench draws (once their corpora are rendered), or both")
    reg = sub.add_parser("register", help="log final checkpoints and write the round's methods file")
    reg.add_argument("--round", type=int, required=True)
    reg.add_argument("--tabular", required=True, help="SparseTabularCausalPFN run directory")
    reg.add_argument("--multimodal", default=None, help="MultimodalTabularPFN run directory")
    ev = sub.add_parser("evaluate", help="visible scoring of the val split")
    ev.add_argument("--round", type=int, required=True)
    ev.add_argument("--split", default="val", choices=("val",))
    ev.add_argument("--jobs", type=int, default=1)
    pr = sub.add_parser("prereg", help="write the round's pre-registration (commit it before seal-run)")
    pr.add_argument("--round", type=int, required=True)
    sr = sub.add_parser("seal-run", help="sealed scoring of the test split or the reserve")
    sr.add_argument("--round", type=int, required=True)
    sr.add_argument("--split", required=True, choices=("test", RESERVE))
    sr.add_argument("--jobs", type=int, default=1)
    un = sub.add_parser("unseal", help="a round's test results, or (on the user's request) the reserve")
    which = un.add_mutually_exclusive_group(required=True)
    which.add_argument("--round", type=int)
    which.add_argument("--reserve", action="store_true")
    un.add_argument("--confirm-reserve-unseal", action="store_true")
    fo = sub.add_parser("fold", help="copy an unsealed round's specs to benchmarks/prior_rounds/burned")
    fo.add_argument("--round", type=int, required=True)
    rp = sub.add_parser("report", help="progress table (user) or aggregate feedback (designer, challenger)")
    rp.add_argument("--audience", default="user", choices=("user", "designer", "challenger"))
    rp.add_argument("--round", type=int, default=None)

    from oci.rounds import barriers

    br = sub.add_parser("barrier", help="clean-room Claude Code sessions for the barrier roles")
    bsub = br.add_subparsers(dest="action", required=True)
    st = bsub.add_parser("selftest", help="probe every role's barrier with test sessions; record the outcome")
    st.add_argument("--model", default=barriers.SELFTEST_MODEL)
    brun = bsub.add_parser("run", help="launch one barrier role (needs a passing self-test)")
    brun.add_argument("--role", required=True, choices=barriers.ROLES)
    brun.add_argument("--round", type=int, default=None, help="the round (challenger and prior designer)")
    brun.add_argument("--model", default=barriers.RUN_MODEL)
    brun.add_argument("--effort", default=None, choices=("low", "medium", "high", "xhigh", "max"))
    brun.add_argument("--max-budget-usd", type=float, default=None)
    bapply = bsub.add_parser("apply", help="apply the prior designer's patch to the working tree (no commit)")
    bapply.add_argument("--round", type=int, required=True)
    bclean = bsub.add_parser("clean", help="delete a role's room or clone (read-only inputs included) unlisted")
    bclean.add_argument("--role", required=True, choices=barriers.ROLES)
    bclean.add_argument("--round", type=int, default=None)
    return parser


def _parts(value: str) -> tuple[str, ...]:
    return heldout.PARTS if value == "all" else (value,)


def run(args: argparse.Namespace, env: RoundsEnv) -> int:
    from oci.rounds import evaluation, methods, prereg

    log = SealedLog(sealed=True)
    command = args.command
    if command == "status":
        status(env, log)
    elif command == "library":
        if args.action == "check":
            library_check(env, args.round, quantile_samples=args.quantile_samples, small_p_draws=args.small_p_draws)
        elif args.action == "profile":
            library_profile(env, args)
        elif args.action == "optimize":
            library_optimize(env, args)
        elif args.action == "reset":
            library_reset(env, args.round, log, confirm=args.confirm_reset)
        else:
            library_freeze(env, args.round, log)
    elif command in ("heldout", "reserve"):
        scope = args.round if command == "heldout" else None
        if args.action == "submit":
            heldout.submit(env, scope, kind=args.kind, tag=args.tag, file=args.file,
                           plugins=args.plugins, log=log)
        elif args.action == "remaining":
            heldout.print_remaining(env, scope, log)
        elif args.action == "close":
            heldout.close(env, scope, log, allow_short=args.allow_short)
        elif args.action == "reset":
            heldout.reset(env, scope, log, confirm=args.confirm_reset)
        else:
            heldout.generate(env, None, RESERVE, log, parts=_parts(args.part))
    elif command == "generate":
        heldout.generate(env, args.round, args.split, log, parts=_parts(args.part))
    elif command == "register":
        methods.register(env, args.round, tabular=args.tabular, multimodal=args.multimodal, log=log)
    elif command == "evaluate":
        evaluation.evaluate_val(env, args.round, SealedLog(sealed=False), jobs=args.jobs)
    elif command == "prereg":
        prereg.write_prereg(env, args.round, log)
    elif command == "seal-run":
        evaluation.seal_run(env, args.round, args.split, jobs=args.jobs, log=log)
    elif command == "unseal":
        if args.reserve:
            evaluation.unseal_reserve(env, confirm=args.confirm_reserve_unseal)
        else:
            evaluation.unseal_round(env, args.round)
    elif command == "fold":
        evaluation.fold(env, args.round, log)
    elif command == "report":
        report(env, args.audience, args.round)
    elif command == "barrier":
        from oci.rounds import barriers

        if args.action == "selftest":
            record = barriers.selftest(env, model=args.model)
            barriers.print_selftest(record)
            return 0 if record["passed"] else 1
        if args.action == "run":
            return barriers.run_role(env, args.role, args.round, model=args.model,
                                     max_budget_usd=args.max_budget_usd, effort=args.effort)
        if args.action == "apply":
            barriers.apply_designer(env, args.round)
        else:
            barriers.clean_role(env, args.role, args.round)
    return 0


def main(argv: Sequence[str] | None = None, *, env: RoundsEnv | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ["barrier", "exec"]:
        from oci.rounds.barriers import exec_main

        return exec_main(argv[2:])
    args = build_parser().parse_args(argv)
    if env is None:
        env = RoundsEnv.from_environment(sealed_root=args.sealed_root, heldout_input_root=args.heldout_root)
    try:
        return run(args, env)
    except (RoundsError, SealedRunError, SealedOutputError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2


__all__ = [
    "build_parser",
    "candidates_dir",
    "export_optimizer_inputs",
    "feedback_json_path",
    "library_check",
    "library_freeze",
    "library_optimize",
    "library_profile",
    "main",
    "optimizer_applies",
    "optimizer_readiness",
    "optimizer_verification",
    "report",
    "run",
    "status",
]
