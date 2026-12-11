"""Command line: ``python -m causal_programs {catalog,validate,dl}``.

* ``catalog [--json]``: the language reference (no grammar content).
* ``validate FILE [--observed-columns a,b,...] [--plugins DIR]``: exit 0 and print the
  canonical hash when valid, exit 1 with the reason otherwise.
* ``dl FILE --grammar GRAMMAR.json [--plugins DIR] [--json]``: the exact description
  length in bits (or out of support with reasons) and its breakdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .catalog import catalog, render_text
from .grammar import Grammar, GrammarError, description_length
from .plugins import load_plugins
from .program import canonicalize, program_sha256, validate
from .schema import ProgramError


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m causal_programs", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cat = sub.add_parser("catalog", help="print the language reference")
    cat.add_argument("--json", action="store_true", help="print JSON instead of text")
    val = sub.add_parser("validate", help="validate a program file")
    val.add_argument("file")
    val.add_argument("--observed-columns", default=None,
                     help="comma-separated observed columns (checks requires of primary record programs)")
    val.add_argument("--plugins", default=None, help="directory of operator plugins to load first")
    dl = sub.add_parser("dl", help="exact description length of a program under a grammar")
    dl.add_argument("file")
    dl.add_argument("--grammar", required=True)
    dl.add_argument("--plugins", default=None, help="directory of operator plugins to load first")
    dl.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "catalog":
        if args.json:
            print(json.dumps(catalog(), indent=2))
        else:
            sys.stdout.write(render_text())
        return 0
    if getattr(args, "plugins", None):
        load_plugins(args.plugins)
    try:
        program = _load(args.file)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    if args.command == "validate":
        observed = None if args.observed_columns is None else [
            c.strip() for c in args.observed_columns.split(",") if c.strip()]
        try:
            validate(program, observed_columns=observed)
        except ProgramError as exc:
            print(f"invalid: {exc}")
            return 1
        print(f"valid: sha256 {program_sha256(program)}")
        return 0
    try:
        grammar = Grammar.from_json(args.grammar)
        result = description_length(program, grammar)
    except (ProgramError, GrammarError) as exc:
        print(f"invalid: {exc}")
        return 1
    if args.json:
        print(json.dumps({"bits": result.bits, "out_of_support": result.out_of_support,
                          "reasons": result.reasons, "breakdown": result.breakdown,
                          "details": result.details,
                          "canonical": canonicalize(program)}, indent=2))
        return 0
    if result.out_of_support:
        print("out_of_support")
        for reason in result.reasons:
            print(f"  - {reason}")
        return 0
    print(f"bits: {result.bits:.4f}")
    for key, value in result.breakdown.items():
        print(f"  {key}: {value:.4f}")
    if result.reasons:
        print("notes:")
        for reason in result.reasons:
            print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
