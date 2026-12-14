"""``python -m synthetic_data.cli rich-records {plan,generate,report}``."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from .corpus import GenerateConfig, generate, plan_profile
from .stats import KEPT_BUCKETS, format_profile

DEFAULT_SEED = 20261211


def _cohort_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cohorts", default=None,
                   help="Comma-separated training question IDs (default: every training question)")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N selected cohorts")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--imported-lab-share", type=float, default=0.75,
                   help="Share of a note's key lab results placed in imported tables rather than the narrative")
    p.add_argument("--features-per-cohort", type=int, default=8, help="Disease features per cohort")
    p.add_argument("--bank", default=None, help="Design bank (default: the bundled Nemotron bank)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m synthetic_data.cli rich-records",
        description="Rich multi-note synthetic oncology records for training (record_realism_v1).")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Simulate and compose without rendering; print the profile")
    _cohort_args(plan)
    plan.add_argument("--patients-per-cohort", type=int, default=200)
    plan.add_argument("--vary-documentation", action="store_true")
    plan.add_argument("--json", action="store_true", help="Print the profile as JSON")

    gen = sub.add_parser("generate", help="Render a corpus (resumable at shard granularity)")
    _cohort_args(gen)
    gen.add_argument("--output", required=True, help="Output directory")
    sizes = gen.add_mutually_exclusive_group()
    sizes.add_argument("--patients-per-cohort", type=int, default=500, help="Patients in every cohort")
    sizes.add_argument("--cohort-size-range", type=int, nargs=2, metavar=("SMALLEST", "LARGEST"), default=None,
                       help="Cohort sizes log-spaced from SMALLEST to LARGEST over the run's cohorts, assigned to "
                            "them by the seed")
    sizes.add_argument("--cohort-sizes", default=None, metavar="JSON",
                       help="JSON file mapping every cohort ID of the run to its number of patients")
    gen.add_argument("--vary-documentation", action="store_true",
                     help="Vary source history, clinical prose style and imported lab share across patients")
    gen.add_argument("--shard-size", type=int, default=50, help="Patients per shard")
    gen.add_argument("--workers", type=int, default=8, help="Patients rendered concurrently")
    gen.add_argument("--processes", type=int, default=1, help="Split the total patient workers across this many processes")
    gen.add_argument("--narrative-length-scale", type=float, default=1.0,
                     help="Multiply each narrative section's requested words (a writer calibration from a pilot; "
                          "the contract's targets and measurements are unchanged)")
    gen.add_argument("--narrative-length-scale-type", action="append", default=[], metavar="TYPE=SCALE",
                     help="Length scale for one note type's narrative sections, replacing "
                          "--narrative-length-scale for that type (repeat for several types)")
    gen.add_argument("--max-repairs", type=int, default=3, help="Repair requests per attempt")
    gen.add_argument("--max-restarts", type=int, default=2, help="Fresh attempts after the first")
    gen.add_argument("--cache-dir", default=None, help="Writer response cache (default: OUTPUT/cache)")
    writer = gen.add_argument_group("writer")
    writer.add_argument("--fake-writer", action="store_true", help="Offline echo writer (tests and dry runs)")
    writer.add_argument("--base-url", action="append", default=[],
                        help="OpenAI-compatible base URL ending in /v1 (repeat for several servers)")
    writer.add_argument("--model", default=None, help="Served model ID (default: the server's only model)")
    writer.add_argument("--gemma-base-url", action="append", default=[],
                        help="Gemma endpoint(s) for a patient-level mixture with Nemotron --base-url")
    writer.add_argument("--gemma-model", help="Served ID on the Gemma endpoints")
    writer.add_argument("--gemma-share", type=float, help="Patient fraction assigned to Gemma (default 0.5)")
    writer.add_argument("--gemma-api-key-env", default=None, help="Defaults to --api-key-env")
    writer.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable with the API key")
    writer.add_argument("--temperature", type=float,
                        help="Gemma 4 defaults to 1.0 with top-k 64. Nemotron 3.5 uses 1.0. Other writers default to 0.7.")
    writer.add_argument("--top-p", type=float, default=0.95)
    writer.add_argument("--max-tokens", type=int, default=3072)
    writer.add_argument("--request-extra", default=None,
                        help="JSON object merged last into every request body")
    writer.add_argument("--enable-thinking", action="store_true",
                        help="Leave reasoning on (off by default: Nemotron and Qwen chat-template switch, "
                             "low reasoning effort for gpt-oss)")
    writer.add_argument("--timeout", type=float, default=600.0, help="Seconds per request")

    rep = sub.add_parser("report", help="Summarize a corpus manifest")
    rep.add_argument("path", help="Corpus directory or its manifest.json")
    rep.add_argument("--json", action="store_true")
    return parser


def _ids(text):
    return [t.strip() for t in text.split(",") if t.strip()] if text else None


def make_writer(args):
    from .writer import CachedWriter, FakeWriter, HTTPWriter, MixedWriter, WriterSettings

    cache = Path(args.cache_dir) if args.cache_dir else Path(args.output) / "cache"
    if not args.gemma_base_url and (args.gemma_model or args.gemma_share is not None or args.gemma_api_key_env):
        raise ValueError("Gemma mixture settings require --gemma-base-url")
    if args.fake_writer:
        if args.base_url or args.gemma_base_url:
            raise SystemExit("--fake-writer and --base-url are mutually exclusive")
        writer = FakeWriter()
    else:
        if not args.base_url:
            raise SystemExit("generate needs --base-url (one or more) or --fake-writer")
        extra = json.loads(args.request_extra) if args.request_extra else {}
        if not isinstance(extra, dict):
            raise SystemExit("--request-extra must be a JSON object")
        settings = WriterSettings(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                                  request_extra=extra, enable_thinking=args.enable_thinking)
        writer = HTTPWriter(args.base_url, args.model, settings, api_key=os.environ.get(args.api_key_env),
                            timeout=args.timeout)
        if args.gemma_base_url:
            gemma = HTTPWriter(args.gemma_base_url, args.gemma_model, settings,
                               api_key=os.environ.get(args.gemma_api_key_env or args.api_key_env), timeout=args.timeout)
            writer = MixedWriter(writer, gemma, 0.5 if args.gemma_share is None else args.gemma_share, args.seed)
    writer.connect()
    return CachedWriter(writer, cache)


def _report(path: Path, as_json: bool) -> int:
    manifest_path = path / "manifest.json" if path.is_dir() else path
    m = json.loads(manifest_path.read_text())
    if as_json:
        print(json.dumps(m["measurement"], indent=2))
        return 0
    c = m["counts"]
    members = m["writer"].get("members", {"single": m["writer"]})
    writers = ", ".join(f"{w['family']}/{w['model']}" for w in members.values())
    print(f"{m['schema_version']} ({m['contract_version']}), seed {m['seed']}, writer {writers}")
    print(f"cohorts {c['cohorts']}; patients kept {c['patients_kept']}/{c['patients_planned']} "
          f"({c['kept_fraction']}); notes kept {c['notes_kept']}; writer requests {c['writer_requests']}")
    meas = m["measurement"]
    print(format_profile(meas["rendered"], "Rendered notes of kept patients"))
    print("Composition share of words:", meas["composition_share_of_words"])
    print("QC pass rate (first response / final):")
    for check, rate in meas["qc_pass_rate_first_response"].items():
        print(f"  {check:<26}{rate}  /  {meas['qc_pass_rate_final'][check]}")
    print("Kept fraction by planned note count:")
    by_bucket = meas["kept_fraction_by_planned_notes"]
    for lo, hi in KEPT_BUCKETS:
        bucket = f"{lo}-{hi}" if hi is not None else f"{lo}+"
        row = by_bucket[bucket]
        print(f"  {bucket:<8} {row['kept']}/{row['patients']}  {row['kept_fraction']}")
    return 0


def _type_scales(items) -> dict:
    """``TYPE=SCALE`` arguments as a note-type -> scale mapping (each type once, positive scales)."""
    out = {}
    for item in items or ():
        name, sep, value = item.partition("=")
        name = name.strip()
        try:
            scale = float(value)
        except ValueError:
            scale = None
        if not sep or not name or scale is None:
            raise ValueError(f"--narrative-length-scale-type {item!r}: use TYPE=SCALE")
        if name in out:
            raise ValueError(f"--narrative-length-scale-type: {name} given twice")
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"--narrative-length-scale-type {item!r}: the scale must be a positive finite number")
        out[name] = scale
    return out


def rich_records_main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except ValueError as exc:
        print(f"rich-records: {exc}", file=sys.stderr)
        return 2


def _run(args) -> int:
    if args.command == "plan":
        prof, rates = plan_profile(question_ids=_ids(args.cohorts), limit=args.limit,
                                   patients_per_cohort=args.patients_per_cohort, seed=args.seed,
                                   imported_lab_share=args.imported_lab_share,
                                   feature_count=args.features_per_cohort, bank_path=args.bank,
                                   vary_documentation=args.vary_documentation)
        if args.json:
            print(json.dumps({"profile": prof, "rates": rates}, indent=2))
        else:
            print(format_profile(prof, "Planned notes (simulated, not rendered)"))
            for key in ("phone_per_30d_before_diagnosis", "phone_per_30d_after_diagnosis"):
                q = rates[key]
                print(f"{key.replace('_', ' ')}: median {q['median']}, p10 {q['p10']}, p90 {q['p90']}")
        return 0
    if args.command == "generate":
        if not (math.isfinite(args.narrative_length_scale) and args.narrative_length_scale > 0):
            raise ValueError("--narrative-length-scale must be a positive finite number")
        by_type = _type_scales(args.narrative_length_scale_type)
        explicit = json.loads(Path(args.cohort_sizes).read_text()) if args.cohort_sizes else {}
        if not isinstance(explicit, dict):
            raise ValueError("--cohort-sizes must name a JSON object of cohort ID -> patients")
        writer = make_writer(args)
        cfg = GenerateConfig(
            output=Path(args.output), question_ids=_ids(args.cohorts), limit=args.limit,
            patients_per_cohort=args.patients_per_cohort, seed=args.seed, shard_size=args.shard_size,
            workers=args.workers, imported_lab_share=args.imported_lab_share,
            feature_count=args.features_per_cohort, narrative_length_scale=args.narrative_length_scale,
            narrative_length_scale_by_type=by_type,
            max_repairs=args.max_repairs, max_restarts=args.max_restarts,
            bank_path=Path(args.bank) if args.bank else None,
            cohort_size_range=tuple(args.cohort_size_range) if args.cohort_size_range else None,
            cohort_sizes=explicit, vary_documentation=args.vary_documentation,
        )
        manifest = generate(cfg, writer, log=lambda msg: print(msg, file=sys.stderr), processes=args.processes)
        c = manifest["counts"]
        print(f"kept {c['patients_kept']}/{c['patients_planned']} patients; manifest at "
              f"{Path(args.output) / 'manifest.json'}")
        return 0
    return _report(Path(args.path), args.json)


if __name__ == "__main__":
    raise SystemExit(rich_records_main())
