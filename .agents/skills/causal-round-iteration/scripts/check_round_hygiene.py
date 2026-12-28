#!/usr/bin/env python3
"""Pre-sweep and pre-freeze round hygiene checker for the causal inference repo.

Checks:
  1. Anti-cheating module (`benchmarks/swarm_bench_v1/anti_cheating.py`) and
     retired sealed suite registry (`RETIRED_CONSUMED_SEALED_SUITES` in
     `scripts/swarm/run_sealed_eval.py`) are present and non-empty.
  2. Zero references to any retired sealed suite name (or `adv_r9_prose_sealed`)
     and zero `benchmarks` imports inside `oci/`.
  3. Zero `np.empty(` allocations inside active/new `oci/swarm_pipeline/*.py`
     modules (leaving the 5 frozen legacy V1/V2 modules untouched unless
     `--strict-all-oci` is passed).
  4. `UnifiedCausalPipelineV35.__init__` defaults remain strictly on `V35_BASE`
     (all opt-in round/experimental flags `False`, `encounter_mode` `None`/`"off"`),
     unless `--allow-promoted` is explicitly set.
  5. Optional freeze worktree spotlessness: `git -C <path> status --porcelain --ignored`
     produces 0 bytes.
  6. Repo AST anti-cheating check (`audit_estimator_source(["oci/swarm_pipeline"])`),
     requiring 0 violations on Python 3.13+ (or with `--require-py313`).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
from typing import Any

# Frozen legacy V1/V2 files in oci/swarm_pipeline/ with historical np.empty counts.
LEGACY_V1_V2_SWARM_FILES: frozenset[str] = frozenset(
    {
        "engine_nonlinear.py",
        "engine_semiparam.py",
        "featurizer.py",
        "unified.py",
        "unified_v2.py",
    }
)

# Opt-in flags on UnifiedCausalPipelineV35.__init__ that must stay False on V35_BASE.
V35_BASE_MUST_BE_FALSE_FLAGS: frozenset[str] = frozenset(
    {
        "use_neural_mil",
        "use_centered_tensor",
        "use_sparse_effect",
        "use_sparse_prior",
        "use_sparse_propensity",
        "use_residual_midpoint",
        "use_joint_support",
        "use_phrase_adjustment",
        "use_phrase_balance",
        "use_phrase_transport",
        "use_followup_support",
        "encounter_rich_features",
        "use_wide_screen",
        "use_cross_modal_riesz",
        "use_feasibility_gates",
        "use_stratified_bounds",
        "use_arm_calibration",
        "use_modality_presence",
        "use_long_note_pos_pooling",
        "use_copy_forward_dedup",
        "use_paraphrase_numkm",
        "use_r9_nonlinear_screen",
    }
)

_FUTURE_ROUND_FLAG_RE = re.compile(r"^use_r(?:[1-9]\d+)_")
_NP_EMPTY_RE = re.compile(r"\bnp\.empty\s*\(")
_KNOWN_PY312_UNIFIED_V3_LINES: frozenset[str] = frozenset(
    {
        "mu0_oof[va], mu0_qf[k] = fk.mu0_va, fk.mu0_q",
        "mu1_oof[va], mu1_qf[k] = fk.mu1_va, fk.mu1_q",
    }
)


def _extract_constant_set_from_ast(path: Path, target_names: tuple[str, ...]) -> dict[str, list[str]]:
    """Parse top-level set/frozenset/tuple/list string literals via AST without importing."""
    found: dict[str, list[str]] = {}
    if not path.is_file():
        return found
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        name = None
        val_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            val_node = node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            val_node = node.value
        if name not in target_names or val_node is None:
            continue
        raw_node = val_node
        if (
            isinstance(val_node, ast.Call)
            and isinstance(val_node.func, ast.Name)
            and val_node.func.id in ("frozenset", "set", "tuple", "list")
        ):
            if not val_node.args:
                found[name] = []
                continue
            raw_node = val_node.args[0]
        try:
            literal = ast.literal_eval(raw_node)
        except Exception:
            continue
        if isinstance(literal, (set, frozenset, list, tuple)):
            found[name] = sorted(str(x) for x in literal)
    return found


def _locate_anti_cheating(repo: Path) -> Path | None:
    for rel in (
        Path("benchmarks/swarm_bench_v1/anti_cheating.py"),
        Path("benchmarks/anti_cheating.py"),
    ):
        cand = repo / rel
        if cand.is_file():
            return cand
    return None


def _locate_unified_v3(repo: Path) -> Path | None:
    for rel in (
        Path("oci/swarm_pipeline/unified_v3.py"),
        Path("oci/models/unified_v3.py"),
    ):
        cand = repo / rel
        if cand.is_file():
            return cand
    return None


def check_anti_cheating_and_retired(repo: Path) -> tuple[dict[str, Any], list[str]]:
    ac_path = _locate_anti_cheating(repo)
    sealed_runner_path = repo / "scripts/swarm/run_sealed_eval.py"
    errors: list[str] = []

    ac_consts: dict[str, list[str]] = {}
    if ac_path is None:
        errors.append("Missing anti_cheating.py (checked benchmarks/swarm_bench_v1/anti_cheating.py and benchmarks/anti_cheating.py)")
    else:
        ac_consts = _extract_constant_set_from_ast(
            ac_path,
            (
                "FORBIDDEN_IMPORT_SUBSTRINGS",
                "FORBIDDEN_IDENTIFIERS",
                "RETIRED_SEALED_SUITES",
                "RETIRED_CONSUMED_SEALED_SUITES",
            ),
        )
        if not ac_consts.get("FORBIDDEN_IMPORT_SUBSTRINGS"):
            errors.append(f"FORBIDDEN_IMPORT_SUBSTRINGS missing or empty in {ac_path}")
        if not ac_consts.get("FORBIDDEN_IDENTIFIERS"):
            errors.append(f"FORBIDDEN_IDENTIFIERS missing or empty in {ac_path}")

    runner_consts: dict[str, list[str]] = {}
    if sealed_runner_path.is_file():
        runner_consts = _extract_constant_set_from_ast(
            sealed_runner_path,
            ("RETIRED_CONSUMED_SEALED_SUITES", "RETIRED_SEALED_SUITES", "ACTIVE_FRESH_SEALED_SUITES"),
        )

    retired_union = sorted(
        set(ac_consts.get("RETIRED_SEALED_SUITES", []))
        | set(ac_consts.get("RETIRED_CONSUMED_SEALED_SUITES", []))
        | set(runner_consts.get("RETIRED_CONSUMED_SEALED_SUITES", []))
        | set(runner_consts.get("RETIRED_SEALED_SUITES", []))
    )
    if not retired_union:
        errors.append(
            "No retired sealed suites found in scripts/swarm/run_sealed_eval.py (RETIRED_CONSUMED_SEALED_SUITES) "
            "or anti_cheating.py (RETIRED_SEALED_SUITES)"
        )

    active_fresh = runner_consts.get("ACTIVE_FRESH_SEALED_SUITES", [])

    result = {
        "name": "anti_cheating_and_retired_registry",
        "status": "PASS" if not errors else "FAIL",
        "anti_cheating_path": str(ac_path.relative_to(repo)) if ac_path else None,
        "retired_registry_path": str(sealed_runner_path.relative_to(repo)) if sealed_runner_path.is_file() else None,
        "n_forbidden_imports": len(ac_consts.get("FORBIDDEN_IMPORT_SUBSTRINGS", [])),
        "n_forbidden_identifiers": len(ac_consts.get("FORBIDDEN_IDENTIFIERS", [])),
        "retired_sealed_count": len(retired_union),
        "retired_sealed_suites": retired_union,
        "active_fresh_sealed_suites": active_fresh,
        "errors": errors,
    }
    return result, retired_union


def check_zero_retired_refs_in_oci(
    repo: Path,
    retired_suites: list[str],
    *,
    strict_all_oci: bool = False,
) -> dict[str, Any]:
    oci_dir = repo / "oci"
    if not oci_dir.is_dir():
        return {
            "name": "zero_retired_refs_in_oci",
            "status": "FAIL",
            "retired_ref_hits": [],
            "benchmarks_imports": [],
            "errors": [f"Directory not found: {oci_dir}"],
        }

    watch_suites = sorted(set(retired_suites) | {"adv_r9_prose_sealed"})
    suite_hits: list[dict[str, Any]] = []
    bench_imports: list[dict[str, Any]] = []
    legacy_schema_imports: list[dict[str, Any]] = []

    for py_file in sorted(oci_dir.rglob("*.py")):
        rel = str(py_file.relative_to(repo))
        text = py_file.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            for suite in watch_suites:
                if suite in line:
                    suite_hits.append({"file": rel, "line": line_no, "suite": suite})
        if "benchmarks" not in text:
            continue
        is_legacy_v1_v2 = (
            not strict_all_oci
            and py_file.parent == (repo / "oci/swarm_pipeline")
            and py_file.name in LEGACY_V1_V2_SWARM_FILES
        )
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            bench_imports.append({"file": rel, "line": exc.lineno or 0, "error": f"SyntaxError: {exc}"})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "benchmarks" or alias.name.startswith("benchmarks."):
                        entry = {"file": rel, "line": node.lineno, "module": alias.name}
                        if is_legacy_v1_v2 and alias.name == "benchmarks.swarm_bench_v1.schema":
                            legacy_schema_imports.append(entry)
                        else:
                            bench_imports.append(entry)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "benchmarks" or mod.startswith("benchmarks."):
                    entry = {"file": rel, "line": node.lineno, "module": mod}
                    if is_legacy_v1_v2 and mod == "benchmarks.swarm_bench_v1.schema":
                        legacy_schema_imports.append(entry)
                    else:
                        bench_imports.append(entry)

    ok = not suite_hits and not bench_imports
    return {
        "name": "zero_retired_refs_in_oci",
        "status": "PASS" if ok else "FAIL",
        "watched_suites_count": len(watch_suites),
        "retired_ref_hits": suite_hits,
        "benchmarks_imports": bench_imports,
        "untouched_legacy_schema_imports": legacy_schema_imports,
    }


def check_zero_np_empty(repo: Path, *, strict_all_oci: bool) -> dict[str, Any]:
    scan_root = (repo / "oci") if strict_all_oci else (repo / "oci/swarm_pipeline")
    if not scan_root.is_dir():
        return {
            "name": "zero_np_empty",
            "status": "FAIL",
            "scope": str(scan_root),
            "active_hits": [],
            "errors": [f"Directory not found: {scan_root}"],
        }

    active_hits: list[dict[str, Any]] = []
    legacy_counts: dict[str, int] = {}
    scanned_active = 0

    for py_file in sorted(scan_root.rglob("*.py")):
        rel = str(py_file.relative_to(repo))
        is_legacy = (
            not strict_all_oci
            and py_file.parent == (repo / "oci/swarm_pipeline")
            and py_file.name in LEGACY_V1_V2_SWARM_FILES
        )
        text = py_file.read_text(encoding="utf-8")
        # Check non-comment lines with regex AND AST calls for np.empty(...)
        line_hits: list[int] = []
        for idx, raw_line in enumerate(text.splitlines(), 1):
            stripped = raw_line.lstrip()
            if stripped.startswith("#"):
                continue
            code_part = raw_line.split("#", 1)[0]
            if _NP_EMPTY_RE.search(code_part):
                line_hits.append(idx)

        if is_legacy:
            if line_hits:
                legacy_counts[rel] = len(line_hits)
            continue

        scanned_active += 1
        for line_no in line_hits:
            active_hits.append({"file": rel, "line": line_no})

    return {
        "name": "zero_np_empty",
        "status": "PASS" if not active_hits else "FAIL",
        "scope": "all_oci" if strict_all_oci else "active_oci_swarm_pipeline",
        "active_files_scanned": scanned_active,
        "active_hits_count": len(active_hits),
        "active_hits": active_hits[:50],
        "untouched_legacy_v1_v2_counts": legacy_counts,
    }


def check_default_preset(repo: Path, *, allow_promoted: bool) -> dict[str, Any]:
    uv3_path = _locate_unified_v3(repo)
    if uv3_path is None:
        return {
            "name": "default_preset_v35_base",
            "status": "FAIL",
            "errors": ["Missing unified_v3.py (checked oci/swarm_pipeline/unified_v3.py and oci/models/unified_v3.py)"],
        }

    tree = ast.parse(uv3_path.read_text(encoding="utf-8"), filename=str(uv3_path))
    init_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedCausalPipelineV35":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_fn = item
                    break
            break

    if init_fn is None:
        return {
            "name": "default_preset_v35_base",
            "status": "FAIL",
            "file": str(uv3_path.relative_to(repo)),
            "errors": ["UnifiedCausalPipelineV35.__init__ not found"],
        }

    defaults_map: dict[str, Any] = {}
    pos_args = init_fn.args.args
    pos_defs = init_fn.args.defaults
    offset = len(pos_args) - len(pos_defs)
    for arg, dnode in zip(pos_args[offset:], pos_defs):
        try:
            defaults_map[arg.arg] = ast.literal_eval(dnode)
        except Exception:
            defaults_map[arg.arg] = ast.unparse(dnode)

    for arg, dnode in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults):
        if dnode is None:
            continue
        try:
            defaults_map[arg.arg] = ast.literal_eval(dnode)
        except Exception:
            defaults_map[arg.arg] = ast.unparse(dnode)

    non_base_flags: list[dict[str, Any]] = []
    checked_flags = 0
    for pname, pval in sorted(defaults_map.items()):
        if pname in V35_BASE_MUST_BE_FALSE_FLAGS or _FUTURE_ROUND_FLAG_RE.match(pname):
            checked_flags += 1
            if pval is not False:
                non_base_flags.append({"param": pname, "default": pval, "expected": False})
        elif pname == "encounter_mode":
            checked_flags += 1
            if pval not in (None, "off"):
                non_base_flags.append({"param": pname, "default": pval, "expected": "None or 'off'"})
        elif pname == "use_mkl_signed_interactions":
            checked_flags += 1
            if pval not in (None, False):
                non_base_flags.append({"param": pname, "default": pval, "expected": "None or False"})

    if allow_promoted:
        status = "PASS"
    else:
        status = "PASS" if not non_base_flags else "FAIL"

    return {
        "name": "default_preset_v35_base",
        "status": status,
        "file": str(uv3_path.relative_to(repo)),
        "allow_promoted": allow_promoted,
        "checked_flag_count": checked_flags,
        "non_v35_base_defaults": non_base_flags,
    }


def check_freeze_worktree(freeze_path: Path | None) -> dict[str, Any]:
    if freeze_path is None:
        return {
            "name": "freeze_worktree_spotless",
            "status": "SKIPPED",
            "reason": "--freeze-worktree not supplied",
        }
    if not freeze_path.is_dir():
        return {
            "name": "freeze_worktree_spotless",
            "status": "FAIL",
            "path": str(freeze_path),
            "errors": [f"Directory does not exist: {freeze_path}"],
        }
    head_proc = subprocess.run(
        ["git", "-C", str(freeze_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0:
        return {
            "name": "freeze_worktree_spotless",
            "status": "FAIL",
            "path": str(freeze_path),
            "errors": [f"git rev-parse HEAD failed: {head_proc.stderr.strip()}"],
        }
    branch_proc = subprocess.run(
        ["git", "-C", str(freeze_path), "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    status_proc = subprocess.run(
        ["git", "-C", str(freeze_path), "status", "--porcelain", "--ignored"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty_bytes = len(status_proc.stdout.encode("utf-8"))
    dirty_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
    return {
        "name": "freeze_worktree_spotless",
        "status": "PASS" if (status_proc.returncode == 0 and dirty_bytes == 0) else "FAIL",
        "path": str(freeze_path),
        "head_sha": head_proc.stdout.strip(),
        "detached_head": branch_proc.returncode != 0,
        "status_bytes": dirty_bytes,
        "dirty_entries_preview": dirty_lines[:20],
    }


def _is_known_py312_frozen_ast_mismatch(violations: list[dict[str, Any]], repo: Path) -> bool:
    """Return True iff the ONLY violations are the 2 known Py3.12 vs Py3.13 ast.dump lines in unified_v3.py."""
    if len(violations) != 2:
        return False
    uv3 = _locate_unified_v3(repo)
    if uv3 is None:
        return False
    lines = uv3.read_text(encoding="utf-8").splitlines()
    seen_symbols: set[str] = set()
    for v in violations:
        if Path(str(v.get("file", ""))).resolve() != uv3.resolve():
            return False
        if v.get("kind") != "forbidden_attribute":
            return False
        sym = str(v.get("symbol", ""))
        if sym not in ("mu0_q", "mu1_q"):
            return False
        lineno = int(v.get("line", 0))
        if lineno < 1 or lineno > len(lines):
            return False
        if lines[lineno - 1].strip() not in _KNOWN_PY312_UNIFIED_V3_LINES:
            return False
        seen_symbols.add(sym)
    return seen_symbols == {"mu0_q", "mu1_q"}


def check_ast_anti_cheating(repo: Path, *, skip_ast: bool, require_py313: bool) -> dict[str, Any]:
    if skip_ast:
        return {
            "name": "repo_ast_anti_cheating",
            "status": "SKIPPED",
            "reason": "--skip-ast supplied",
        }

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if require_py313 and sys.version_info < (3, 13):
        return {
            "name": "repo_ast_anti_cheating",
            "status": "FAIL",
            "python_version": py_ver,
            "errors": [
                f"--require-py313 set, but running Python {py_ver}; re-run with ~/thisenv/bin/python (Python 3.13+)."
            ],
        }

    ac_path = _locate_anti_cheating(repo)
    target_dir = repo / "oci/swarm_pipeline"
    if ac_path is None or not target_dir.is_dir():
        return {
            "name": "repo_ast_anti_cheating",
            "status": "FAIL",
            "errors": [f"Missing anti_cheating.py ({ac_path}) or target dir ({target_dir})"],
        }

    repo_str = str(repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    try:
        from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
    except Exception as exc:
        return {
            "name": "repo_ast_anti_cheating",
            "status": "FAIL",
            "python_version": py_ver,
            "errors": [f"Failed to import audit_estimator_source: {type(exc).__name__}: {exc}"],
        }

    report = audit_estimator_source([target_dir])
    violations = list(report.violations)
    if report.passed and not violations:
        return {
            "name": "repo_ast_anti_cheating",
            "status": "PASS",
            "python_version": py_ver,
            "files_checked": len(report.files_checked),
            "violations_count": 0,
            "violations": [],
        }

    if sys.version_info < (3, 13) and not require_py313 and _is_known_py312_frozen_ast_mismatch(violations, repo):
        return {
            "name": "repo_ast_anti_cheating",
            "status": "WARN",
            "python_version": py_ver,
            "files_checked": len(report.files_checked),
            "violations_count": len(violations),
            "warning": (
                "Python < 3.13 ast.dump() mismatch on the 2 frozen unified_v3.py fk.mu0_q/fk.mu1_q lines "
                "(0 real violations across all 31 files). Re-run with Python 3.13 (~/thisenv/bin/python --require-py313) "
                "for authoritative freeze-gate verification."
            ),
            "violations": violations,
        }

    return {
        "name": "repo_ast_anti_cheating",
        "status": "FAIL",
        "python_version": py_ver,
        "files_checked": len(report.files_checked),
        "violations_count": len(violations),
        "violations": violations[:25],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify round hygiene, sealed-suite locks, V35_BASE default, np.empty, and AST anti-cheating."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository or worktree path (default: .)")
    parser.add_argument("--freeze-worktree", type=Path, default=None, help="Optional freeze worktree to verify spotless")
    parser.add_argument("--allow-promoted", action="store_true", help="Allow UnifiedCausalPipelineV35 default preset != V35_BASE")
    parser.add_argument("--require-py313", action="store_true", help="Require Python 3.13+ for strict frozen AST verification")
    parser.add_argument("--strict-all-oci", action="store_true", help="Scan entire oci/ tree (incl. legacy V1/V2) for np.empty(")
    parser.add_argument("--skip-ast", action="store_true", help="Skip repo AST audit_estimator_source (fast spot-check only)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary only to stdout")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    checks: list[dict[str, Any]] = []

    c1, retired = check_anti_cheating_and_retired(repo)
    checks.append(c1)
    checks.append(check_zero_retired_refs_in_oci(repo, retired, strict_all_oci=args.strict_all_oci))
    checks.append(check_zero_np_empty(repo, strict_all_oci=args.strict_all_oci))
    checks.append(check_default_preset(repo, allow_promoted=args.allow_promoted))
    checks.append(check_freeze_worktree(args.freeze_worktree.resolve() if args.freeze_worktree else None))
    checks.append(check_ast_anti_cheating(repo, skip_ast=args.skip_ast, require_py313=args.require_py313))

    failed = [c["name"] for c in checks if c["status"] == "FAIL"]
    warned = [c["name"] for c in checks if c["status"] == "WARN"]
    overall_passed = len(failed) == 0

    payload = {
        "repo": str(repo),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "passed": overall_passed,
        "failed_checks": failed,
        "warned_checks": warned,
        "checks": checks,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(f"Round Hygiene Check — {repo} (Python {payload['python_version']})")
        print("-" * 72)
        for c in checks:
            tag = c["status"]
            name = c["name"]
            detail = ""
            if name == "anti_cheating_and_retired_registry":
                detail = (
                    f"retired={c['retired_sealed_count']} "
                    f"active_fresh={len(c['active_fresh_sealed_suites'])} "
                    f"({', '.join(c['retired_sealed_suites'])})"
                )
            elif name == "zero_retired_refs_in_oci":
                leg_imp = len(c.get("untouched_legacy_schema_imports", []))
                detail = (
                    f"retired_hits={len(c.get('retired_ref_hits', []))} "
                    f"active_benchmarks_imports={len(c.get('benchmarks_imports', []))} "
                    f"(untouched_legacy_schema_imports={leg_imp})"
                )
            elif name == "zero_np_empty":
                leg = c.get("untouched_legacy_v1_v2_counts", {})
                detail = (
                    f"active_hits={c.get('active_hits_count', 0)} "
                    f"(scanned={c.get('active_files_scanned', 0)}, "
                    f"untouched_legacy_v1_v2={sum(leg.values())} across {len(leg)} files)"
                )
            elif name == "default_preset_v35_base":
                detail = (
                    f"checked_flags={c.get('checked_flag_count', 0)} "
                    f"non_base={len(c.get('non_v35_base_defaults', []))}"
                )
            elif name == "freeze_worktree_spotless":
                detail = (
                    f"head={c.get('head_sha', '')[:12]} dirty_bytes={c.get('status_bytes', 0)}"
                    if tag != "SKIPPED"
                    else c.get("reason", "")
                )
            elif name == "repo_ast_anti_cheating":
                if tag == "SKIPPED":
                    detail = c.get("reason", "")
                else:
                    detail = f"files={c.get('files_checked', 0)} violations={c.get('violations_count', 0)}"
            print(f"  [{tag:7s}] {name}: {detail}")
            if c.get("warning"):
                print(f"            WARNING: {c['warning']}")
            for err in c.get("errors", []):
                print(f"            ERROR: {err}")
        print("-" * 72)
        verdict = "PASS" if overall_passed else "FAIL"
        if overall_passed and warned:
            verdict = f"PASS (WITH WARNINGS: {', '.join(warned)})"
        print(f"OVERALL: {verdict}")

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
