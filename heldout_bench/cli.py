"""``python -m heldout_bench.cli``: freeze, generate, supplement, finalize, verify, report, layout, schema,
add-draws.

Test arms (``test_iid``, ``test_shift``) need the sealed root
(``$OCI_HELDOUT_ORACLE_ROOT`` or ``--sealed-root``) and, to generate, a
matching ``heldout_bench/FREEZE.json``; their output is counts and hashes only.
``layout`` prints an arm's per-corpus pools, query rows, and cohort sizes;
``schema`` prints the documented columns that record causal programs may read;
``add-draws`` adds ``program`` draws from such programs to finished corpora
(no rendering) and prints counts and hashes only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

from heldout_bench import registry
from heldout_bench.export import (
    DEFAULT_INPUT_ROOT,
    ExportError,
    add_supplement_draws,
    arm_paths,
    derive_partial_modality_corpora,
    finalize_arm,
    generate_corpus,
    max_blocks,
    verify_arm,
    verify_freeze,
    write_freeze,
)
from heldout_bench.render import RenderSettings
from heldout_bench.scaffold import NOTE_TYPES
from heldout_bench.transport import DatabricksGatewayClient, FakeChatClient, GatewayError, OpenAIChatClient, echo_note
from heldout_bench.writer_guard import WriterRefused, check_writer

ORACLE_ENV = "OCI_HELDOUT_ORACLE_ROOT"
# max_tokens covers a reasoning model's thinking as well as the note; billing follows the tokens produced.
DEFAULT_MAX_TOKENS = {"openai": 3072, "databricks": 4000}


def _sealed_root(args) -> str | None:
    return args.sealed_root or os.environ.get(ORACLE_ENV)


def _print(obj) -> None:
    print(json.dumps(obj, sort_keys=True))


def _client(args, paths):
    if args.fake_writer:
        if args.arm in registry.SEALED_ARMS:
            raise ExportError("the fake writer is refused for test arms")
        if Path(args.input_root or DEFAULT_INPUT_ROOT).resolve() == DEFAULT_INPUT_ROOT.resolve():
            raise ExportError("the fake writer needs an --input-root other than the default")
        client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
        return client, {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}
    if args.writer == "databricks":
        if args.request_extra or args.skip_reasoning:
            raise ExportError("--request-extra and --skip-reasoning apply to --writer openai only")
        if not args.model:
            raise ExportError("--model (the full gateway endpoint name) is required with --writer databricks")
        try:
            client = DatabricksGatewayClient(args.model, profile=args.databricks_profile, host=args.databricks_host,
                                             effort=args.effort, cache_dir=paths.request_cache)
        except GatewayError as exc:
            raise ExportError(str(exc)) from None
    else:
        if not args.base_url or not args.model:
            raise ExportError("--base-url and --model are required (or --writer databricks, or --fake-writer)")
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        try:
            extra = json.loads(args.request_extra) if args.request_extra else None
        except ValueError as exc:
            raise ExportError(f"--request-extra is not valid JSON: {exc}") from None
        if extra is not None and not isinstance(extra, dict):
            raise ExportError("--request-extra must be a JSON object")
        try:
            client = OpenAIChatClient(args.base_url, args.model, api_key=api_key, cache_dir=paths.request_cache,
                                      extra_body=extra, skip_reasoning=args.skip_reasoning)
        except ValueError as exc:
            raise ExportError(str(exc)) from None
    try:
        return client, check_writer(client, allow_other=args.allow_other_writer)
    except (GatewayError, WriterRefused) as exc:
        raise ExportError(str(exc)) from None


def _length_scales(args) -> tuple[float, tuple[tuple[str, float], ...]]:
    """``--narrative-length-scale`` and the per-type ``--narrative-length-scale-type TYPE=SCALE`` values."""

    def positive(text: str, flag: str) -> float:
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value <= 0:
            raise ExportError(f"{flag} must be a positive number (got {text!r})")
        return value

    overall = positive(str(args.narrative_length_scale), "--narrative-length-scale")
    by_type: dict[str, float] = {}
    for item in args.narrative_length_scale_type or ():
        note_type, sep, value = item.partition("=")
        note_type = note_type.strip()
        if not sep or note_type not in NOTE_TYPES:
            raise ExportError(f"--narrative-length-scale-type takes TYPE=SCALE with TYPE one of "
                              f"{', '.join(sorted(NOTE_TYPES))} (got {item!r})")
        if note_type in by_type:
            raise ExportError(f"--narrative-length-scale-type gives {note_type} twice")
        by_type[note_type] = positive(value.strip(), "--narrative-length-scale-type")
    return overall, tuple(sorted(by_type.items()))


def cmd_freeze(args) -> int:
    record = write_freeze()
    _print(record)
    return 0


def cmd_generate(args) -> int:
    arm = args.arm
    sealed = arm in registry.SEALED_ARMS
    if sealed:
        verify_freeze()
    paths = arm_paths(arm, args.input_root, _sealed_root(args))
    entropy = registry.entropy_for(arm, paths.sealed_root, create=sealed)
    requested = (
        registry.GENERATORS
        if args.generator in ("all", "both")
        else (args.generator,)
    )
    rendered_gens = [g for g in requested if g in registry.RENDERED_GENERATORS]
    derived_gens = tuple(g for g in requested if g in registry.DERIVED_GENERATORS)
    selected = set(args.corpus or [])
    progress = (lambda msg: print(msg, file=sys.stderr, flush=True)) if not args.quiet else None
    keys = ("arm", "generator", "corpus", "draws", "patients_rendered", "patients_kept",
            "patients_dropped", "drop_rule_met", "requests", "repairs")

    if rendered_gens:
        client, writer = _client(args, paths)
        writer_kind = "fake" if args.fake_writer else args.writer
        max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS.get(writer_kind, RenderSettings.max_tokens)
        length_scale, length_scale_type = _length_scales(args)
        settings = RenderSettings(temperature=args.temperature, top_p=args.top_p, max_tokens=max_tokens,
                                  max_repairs=args.max_repairs, max_restarts=args.max_restarts,
                                  workers=args.workers, narrative_length_scale=length_scale,
                                  narrative_length_scale_type=length_scale_type)
        for generator in rendered_gens:
            for index, context, corpus in registry.ARMS[arm].corpora():
                if selected and corpus not in selected:
                    continue
                summary = generate_corpus(arm, generator, index, context, corpus, entropy=entropy, client=client,
                                          writer=writer, paths=paths, settings=settings,
                                          n_simulated=args.n_simulated, progress=progress)
                _print({k: summary[k] for k in keys})

    if derived_gens:
        for index, context, corpus in registry.ARMS[arm].corpora():
            if selected and corpus not in selected:
                continue
            for summary in derive_partial_modality_corpora(
                arm, index, context, corpus, entropy=entropy, paths=paths,
                n_simulated=args.n_simulated, derived_generators=derived_gens,
            ):
                _print({k: summary[k] for k in keys})
    return 0


def _supplement_one(task) -> dict:
    arm, generator, index, context, corpus, input_root, n_simulated = task
    paths = arm_paths(arm, input_root, None)
    entropy = registry.entropy_for(arm)
    return add_supplement_draws(arm, generator, index, context, corpus, entropy=entropy, paths=paths,
                                n_simulated=n_simulated)


def cmd_supplement(args) -> int:
    """Append the supplement draws to finished corpora of an unsealed arm (no writer; resumable)."""

    if args.arm in registry.SEALED_ARMS:
        raise ExportError("supplement draws are for unsealed arms; test arms generate theirs with the corpus")
    generators = registry.GENERATORS if args.generator == "both" else (args.generator,)
    selected = set(args.corpus or [])
    tasks = [(args.arm, generator, index, context, corpus, args.input_root, args.n_simulated)
             for generator in generators if registry.supplement_schedule(args.arm, generator)
             for index, context, corpus in registry.ARMS[args.arm].corpora()
             if not selected or corpus in selected]
    if args.jobs > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            summaries = list(pool.map(_supplement_one, tasks))
    else:
        summaries = [_supplement_one(task) for task in tasks]
    for summary in summaries:
        _print({k: summary.get(k) for k in ("arm", "generator", "corpus", "draws", "supplement_draws")})
    return 0


def cmd_finalize(args) -> int:
    paths = arm_paths(args.arm, args.input_root, _sealed_root(args))
    manifest = finalize_arm(paths)
    _print({"arm": args.arm, "corpora": len(manifest["corpora"]), "files": len(manifest["files"])})
    return 0


def cmd_verify(args) -> int:
    paths = arm_paths(args.arm, args.input_root, _sealed_root(args))
    _print(verify_arm(paths))
    return 0


def cmd_report(args) -> int:
    """Throughput and QC for pilot and validation corpora (refused for test arms)."""

    if args.arm in registry.SEALED_ARMS:
        raise ExportError("test arms report counts only (see `verify`)")
    paths = arm_paths(args.arm, args.input_root, None)
    for done in sorted(paths.input_dir.glob("*/*/corpus.json")):
        summary = json.loads(done.read_text())
        if summary.get("derived_from"):
            continue  # derived corpora reuse their parent's rendering
        words = summary.get("words", {})
        detail_path = paths.corpus_cache(summary["generator"], summary["corpus"]) / "qc_detail.json"
        detail = json.loads(detail_path.read_text()) if detail_path.is_file() else {}
        hours = detail.get("wall_seconds", 0.0) / 3600.0
        kept = summary["patients_kept"]
        _print({
            "corpus": f"{summary['generator']}/{summary['corpus']}",
            "pool": summary.get("pool"), "cohort_sizes": summary.get("cohort_sizes"),
            "rendered": summary["patients_rendered"], "kept": kept,
            "notes": summary["notes"], "notes_per_kept_patient": round(summary["notes"] / max(1, kept), 1),
            "planned_notes_per_patient": round(summary.get("planned_notes", 0)
                                               / max(1, summary["patients_rendered"]), 1),
            "requests": summary["requests"], "repairs": summary["repairs"],
            "restarts": summary.get("restarts", 0), "truncated": summary["truncated"],
            "reasoning_dropped": summary.get("reasoning_dropped", 0),
            "reasoning_rejected": summary.get("reasoning_rejected", 0),
            "first_pass_fact_rate": round(1 - summary["first_attempt_failed"] / max(1, summary["checked_facts"]), 4),
            "drop_rate": round(summary["patients_dropped"] / max(1, summary["patients_rendered"]), 4),
            "completion_tokens_per_note": round(summary["completion_tokens"] / max(1, summary["notes"]), 1),
            "prompt_tokens_per_request": round(summary["prompt_tokens"] / max(1, summary["requests"]), 1),
            "patients_per_hour": round(summary["patients_rendered"] / hours, 1) if hours > 0 else None,
            "notes_per_kept_patient_quantiles": words.get("notes_per_patient", {}),
            "words_per_kept_patient": words.get("words_per_patient", {}),
            "llm_word_share": round(words["llm_share"], 3) if "llm_share" in words else None,
            "words_by_note_type": words.get("by_note_type", {}),
            "kept_by_planned_notes": detail.get("by_planned_notes", {}),
            "failures_by_fact": detail.get("failures_by_fact", {}),
            "repairs_by_reason": dict(sorted(detail.get("repairs_by_reason", {}).items(), key=lambda kv: -kv[1])),
        })
    return 0


def cmd_layout(args) -> int:
    """Each corpus's pool, query rows, and cohort sizes, and the arm's patient totals (counts only)."""

    cfg = registry.ARMS[args.arm]
    layout = cfg.layout()
    for entry in layout:
        _print({"arm": args.arm, **entry})
    _print({"arm": args.arm, "corpora": len(layout), "pool_patients": sum(e["pool"] for e in layout),
            "kept_patients_needed": sum(e["pool"] + e["query"] for e in layout),
            "max_blocks": {e["corpus"]: max_blocks(e["pool"] + e["query"], cfg.block_size) for e in layout}})
    return 0


def cmd_schema(args) -> int:
    from heldout_bench.program_schema import schema_json, schema_markdown

    if args.json:
        print(json.dumps(schema_json(args.generator), indent=1, sort_keys=True))
    else:
        sys.stdout.write(schema_markdown(args.generator))
    return 0


def cmd_add_draws(args) -> int:
    from heldout_bench.program_draws import add_program_draws

    generators = tuple(g.strip() for g in args.generators.split(",") if g.strip())
    summary, per_corpus = add_program_draws(
        args.arm, specs_dir=args.specs, prefix=args.prefix, draws_per_spec=args.draws_per_spec,
        generators=generators, input_root=args.input_root, oracle_root=_sealed_root(args), plugins=args.plugins,
        coverage=args.coverage)
    for counts in per_corpus:
        _print(counts)
    _print(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m heldout_bench.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze", help="record the spec and code hashes in heldout_bench/FREEZE.json")

    def common(p):
        p.add_argument("--arm", required=True, choices=sorted(registry.ARMS))
        p.add_argument("--input-root", default=None, help=f"default {DEFAULT_INPUT_ROOT}")
        p.add_argument("--sealed-root", default=None, help=f"default ${ORACLE_ENV}")

    gen = sub.add_parser("generate", help="generate corpora (resumable)")
    common(gen)
    gen.add_argument("--generator", default="all", choices=["all", "both", *registry.GENERATORS])
    gen.add_argument("--corpus", action="append", help="only these corpus IDs (repeatable)")
    gen.add_argument("--writer", default="openai", choices=["openai", "databricks"],
                     help="openai: any OpenAI-compatible server (--base-url), e.g. vLLM serving an open-weights "
                          "model; databricks: a Claude endpoint of the Databricks AI Gateway through the "
                          "Databricks CLI login")
    gen.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://host:8000/v1 (--writer openai)")
    gen.add_argument("--model", help="served model ID (openai) or full gateway endpoint name (databricks)")
    gen.add_argument("--api-key-env", default=None, help="environment variable holding the API key (openai)")
    gen.add_argument("--request-extra", default=None,
                     help="JSON object of extra request fields for every request (openai), e.g. "
                          "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'; part of the cache key")
    gen.add_argument("--skip-reasoning", action="store_true",
                     help="end every request with an empty assistant message the server continues "
                          "(continue_final_message), so a reasoning model writes its answer without a hidden "
                          "reasoning segment (openai; part of the cache key)")
    gen.add_argument("--temperature", type=float, default=RenderSettings.temperature,
                     help=f"sampling temperature (openai; default {RenderSettings.temperature})")
    gen.add_argument("--top-p", type=float, default=RenderSettings.top_p,
                     help=f"nucleus sampling (openai; default {RenderSettings.top_p})")
    gen.add_argument("--databricks-profile", default="unity-gateway", help="Databricks CLI profile (databricks)")
    gen.add_argument("--databricks-host", default=None, help="workspace URL (default: the profile's host)")
    gen.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                     help="Claude effort (databricks; default low)")
    gen.add_argument("--max-tokens", type=int, default=None,
                     help="per-request cap (default "
                          + ", ".join(f"{n} for {k}" for k, n in DEFAULT_MAX_TOKENS.items()) + ")")
    gen.add_argument("--max-repairs", type=int, default=RenderSettings.max_repairs,
                     help=f"repair requests per attempt at a failing note (default {RenderSettings.max_repairs})")
    gen.add_argument("--max-restarts", type=int, default=RenderSettings.max_restarts,
                     help="fresh attempts at a note whose repairs are exhausted "
                          f"(default {RenderSettings.max_restarts})")
    gen.add_argument("--narrative-length-scale", type=float, default=RenderSettings.narrative_length_scale,
                     help="writer length calibration: multiply the word targets requested for narrative sections "
                          "(default 1: the plan's words)")
    gen.add_argument("--narrative-length-scale-type", action="append", default=[], metavar="TYPE=SCALE",
                     help="per-note-type length calibration, overriding --narrative-length-scale for TYPE "
                          "(repeatable)")
    gen.add_argument("--workers", type=int, default=32, help="concurrent patients")
    gen.add_argument("--allow-other-writer", "--allow-fallback-writer", dest="allow_other_writer",
                     action="store_true",
                     help="declare a writer family other than claude or inkling that is not denied")
    gen.add_argument("--fake-writer", action="store_true", help="echo writer for dry runs (non-default root)")
    gen.add_argument("--n-simulated", type=int, default=200_000, help="simulated patients per projection")
    gen.add_argument("--quiet", action="store_true")
    sup = sub.add_parser("supplement", help="append the supplement draws to finished corpora (no writer)")
    sup.add_argument("--arm", required=True, choices=sorted(set(registry.ARMS) - set(registry.SEALED_ARMS)))
    sup.add_argument("--input-root", default=None, help=f"default {DEFAULT_INPUT_ROOT}")
    sup.add_argument("--generator", default="both", choices=["both", *registry.GENERATORS])
    sup.add_argument("--corpus", action="append", help="only these corpus IDs (repeatable)")
    sup.add_argument("--n-simulated", type=int, default=200_000, help="simulated patients per projection")
    sup.add_argument("--jobs", type=int, default=1, help="corpora in parallel")
    for name in ("finalize", "verify", "report"):
        common(sub.add_parser(name))
    lay = sub.add_parser("layout", help="per-corpus pools, query rows, and cohort sizes of an arm (counts only)")
    lay.add_argument("--arm", required=True, choices=sorted(registry.ARMS))
    sch = sub.add_parser("schema", help="documented columns that record causal programs may read")
    sch.add_argument("--generator", default=None, choices=list(registry.GENERATORS),
                     help="one generator (default: all four)")
    fmt = sch.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="machine-readable JSON")
    fmt.add_argument("--markdown", action="store_true", help="markdown for a mechanism author (default)")
    add = sub.add_parser("add-draws", help="add program draws from record causal programs to finished corpora")
    add.add_argument("--arm", required=True, choices=sorted(registry.ARMS))
    add.add_argument("--specs", required=True, help="directory of causal program JSON files (*.json)")
    add.add_argument("--prefix", required=True, help="draw-name prefix, e.g. r01v_")
    add.add_argument("--draws-per-spec", type=int, default=2, help="draws per program and corpus (default 2)")
    add.add_argument("--generators", default=",".join(registry.GENERATORS),
                     help="comma-separated generators (default: all four)")
    add.add_argument("--input-root", default=None, help=f"default {DEFAULT_INPUT_ROOT}")
    add.add_argument("--oracle-root", "--sealed-root", dest="sealed_root", default=None,
                     help=f"sealed root for test arms (default ${ORACLE_ENV})")
    add.add_argument("--plugins", default=None, help="directory of causal_programs operator plugins")
    add.add_argument("--coverage", default=None,
                     help="write the per-program coverage record (compatible corpora, draws, cohorts) to this "
                          "file; for a test arm keep it under the sealed root (it names program hashes)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"freeze": cmd_freeze, "generate": cmd_generate, "supplement": cmd_supplement,
                "finalize": cmd_finalize, "verify": cmd_verify, "report": cmd_report, "layout": cmd_layout,
                "schema": cmd_schema,
                "add-draws": cmd_add_draws}
    try:
        return handlers[args.command](args)
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
