"""``python -m oci.rounds``: the prior rounds (library freeze, held-out specs, sealed scoring).

Commands (protocol: ``docs/design_notes/prior_rounds_protocol.md``)::

    status
    library check --round N            library freeze --round N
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

Everything that touches sealed material prints counts and hashes only. The barrier commands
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
    RESERVE,
    RoundsEnv,
    RoundsError,
    load_program,
    repo_relative,
    round_label,
    sha256_bytes,
)

#: ``--kind`` values: ``record`` (stored as ``table``; also ``table`` and ``multimodal``).
KIND_ALIASES = {"tabular": "tabular", "record": "table", "table": "table", "multimodal": "table"}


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
        tbl, tbl_ok = submitted("heldout_submitted", n, "table")
        generated = sorted({e.get("split") for e in entries if e.get("event") == "heldout_generated"
                            and e.get("round") == n})
        log.emit(
            round_label(n),
            library=frozen[-1]["library_sha256"][:16] if frozen else "-",
            tabular_submitted=tab, tabular_accepted=tab_ok, record_submitted=tbl, record_accepted=tbl_ok,
            closed=has("heldout_closed", n), generated=",".join(generated) or "-",
            resets=resets("heldout_reset", n),
            registered=has("checkpoints_registered", n), val_scored=has("val_scored", n),
            prereg=has("prereg_written", n), test_sealed=has("test_sealed", n),
            reserve_sealed=has("reserve_sealed", n),
            test_unsealed=any(e.get("event") == "test_unsealed" and e.get("run_kind") == f"prior_round_{n:02d}_test"
                              for e in entries),
            folded=has("folded", n),
        )
    tab, tab_ok = submitted("reserve_submitted", RESERVE, "tabular")
    tbl, tbl_ok = submitted("reserve_submitted", RESERVE, "table")
    log.emit(
        "reserve",
        tabular_submitted=tab, tabular_accepted=tab_ok, record_submitted=tbl, record_accepted=tbl_ok,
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
    with state.library_grammar(env, round_number, frozen=False) as (grammar, _):
        log.emit("library ok", path=repo_relative(path, env.repo_root), sha256=sha,
                 grammar_sha256=cp.grammar_sha256(grammar), regimes=len(grammar.regimes), macros=len(grammar.macros),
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
    log.emit("training prior ok", plugin_ops=len(library.plugin_ops))
    if small_p_draws <= 0:
        return
    from oci.tabular_pfn.presets import PRESETS
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.program_prior import library_small_p_fractions

    preset = f"SparseTabularCausalPFN_programs_round{int(round_number):02d}"
    prior = (PriorConfig(**{**PRESETS[preset]["prior"], "library_path": str(path)}) if preset in PRESETS
             else PriorConfig(library_path=str(path)))
    fractions = library_small_p_fractions(library, prior, n=int(small_p_draws),
                                          seed=int(program["novelty"]["quantile_seed"]))
    log.emit("small_p", prior=preset if preset in PRESETS else "PriorConfig_defaults", draws=fractions["n"],
             p_le_5=f"{fractions['p_le_5']:.3f}",
             p_le_10=f"{fractions['p_le_10']:.3f}",
             targets=",".join(f"{k}={v}" for k, v in sorted(fractions["targets"].items())))


def library_freeze(env: RoundsEnv, round_number: int, log: SealedLog) -> dict[str, Any]:
    """Freeze round N's library: committed and clean, round N-1 folded; logs the hashes."""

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
    env.require_sealed_root()
    training_library(path)
    with state.library_grammar(env, round_number, frozen=False) as (grammar, _):
        grammar_sha = cp.grammar_sha256(grammar)
        _, novelty_sha = state.thresholds(env, round_number, grammar, sha, program)
    entry = state.log_event(env, "library_frozen", round_number, library_sha256=sha, grammar_sha256=grammar_sha,
                            novelty_sha256=novelty_sha, program_sha256=program_sha,
                            library_path=repo_relative(path, env.repo_root), commit=git.get("commit"))
    log.emit("library frozen", round=int(round_number), library_sha256=sha, grammar_sha256=grammar_sha,
             novelty_sha256=novelty_sha)
    return entry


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
        submit.add_argument("--kind", required=True, choices=sorted(KIND_ALIASES),
                            help=("tabular (simulates its own patients), or record (stored as table; also table, "
                                  "multimodal): assigns treatment and outcome to rendered heldout_bench records"))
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
        else:
            library_freeze(env, args.round, log)
    elif command in ("heldout", "reserve"):
        scope = args.round if command == "heldout" else None
        if args.action == "submit":
            heldout.submit(env, scope, kind=KIND_ALIASES[args.kind], tag=args.tag, file=args.file,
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


__all__ = ["build_parser", "library_check", "library_freeze", "main", "report", "run", "status"]
